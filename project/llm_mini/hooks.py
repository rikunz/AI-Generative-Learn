r"""Hook PyTorch untuk menangkap, mengablasi, dan menambal aktivasi GPT kursus.

Pemilik: M41 Interpretability I (modules/m41-interp-dasar/) · rancangan: research/R41-interp-dasar.md §4.9 dan §11.3.
Antarmuka publik stub orchestrator (Fase 0B, 24 Des 2026) dipertahankan: capture, run_with_ablation, run_with_patch,
logit_lens (dipakai M42 sae.py). Isi ditulis builder M41 (26 Des 2026), ditambah fungsi gaya TransformerLens:
hook_points, hooks, run_with_cache, run_with_hooks, ablate_head, patch_from, attention_pattern, induction_scores,
direct_logit_attribution.

Tingkat verifikasi: [dijalankan] modules/m41-interp-dasar/code/test_hooks.py (< 10 detik CPU, stories260K):
tanpa hook logit identik (torch.equal); ablasi, patching, pola attention, DLA, dan lens cocok dengan angka R41.
Dependensi inti hanya torch (+ llm_mini.rng untuk induction_scores). Model tidak diubah: semua lewat hook modul.

Dua cara menamai titik yang sama:
  gaya LM JavaScript (capture, run_with_patch):  resid_pre, attn_out, mlp_out, resid_post, z, attn_pattern
  gaya TransformerLens (hooks, run_with_cache):  blocks.{l}.hook_resid_pre, blocks.{l}.hook_attn_out,
      blocks.{l}.hook_mlp_out, blocks.{l}.hook_resid_post, blocks.{l}.attn.hook_z, blocks.{l}.attn.hook_qkv,
      ln_final.hook_normalized
Bentuk: residual dan keluaran sublayer (B, T, d); z (B, T, H, hd) = keluaran per head sebelum W_O (c_proj);
attn_pattern (B, H, T, T) dihitung ulang dari keluaran c_attn karena model memakai SDPA (bobot tidak tersimpan).

Contoh:
    >>> from llm_mini.model import GPT
    >>> from llm_mini import hooks
    >>> m = GPT.from_llama2c("stories260K.bin")
    >>> with hooks.capture(m, ["resid_post"]) as acts:
    ...     m(idx)
    >>> acts["resid_post"][4].shape          # (B, T, 64)
    >>> logits = hooks.run_with_ablation(m, idx, [{"type": "head", "layer": 4, "head": 2, "mode": "zero"}])
"""
from __future__ import annotations

import math
from contextlib import contextmanager

import torch

# ---------------------------------------------------------------------------------------------------------------
# Peta titik: nama gaya TransformerLens → (modul, jenis). "out" = forward hook pada keluaran modul,
# "in" = forward pre-hook pada argumen pertama modul. Hanya fungsi ini yang perlu disesuaikan bila M13 mengganti nama.
# ---------------------------------------------------------------------------------------------------------------
_LM_KE_TL = {"resid_pre": "hook_resid_pre", "attn_out": "hook_attn_out", "mlp_out": "hook_mlp_out",
             "resid_post": "hook_resid_post", "z": "attn.hook_z", "qkv": "attn.hook_qkv"}


def _targets(model) -> dict:
    t = {}
    for l, blk in enumerate(model.transformer.h):
        p = f"blocks.{l}."
        t[p + "hook_resid_pre"] = (blk, "in")                  # x yang masuk blok l (= keluaran blok l-1)
        t[p + "attn.hook_qkv"] = (blk.attn.c_attn, "out")       # (B, T, (H + 2·H_kv)·hd), sebelum RoPE
        t[p + "attn.hook_z"] = (blk.attn.c_proj, "in")          # gabungan semua head sebelum W_O
        t[p + "hook_attn_out"] = (blk.attn, "out")              # W_O · z (+ bias)
        t[p + "hook_mlp_out"] = (blk.mlp, "out")
        t[p + "hook_resid_post"] = (blk, "out")
    t["ln_final.hook_normalized"] = (model.transformer.ln_f, "out")
    return t


def hook_points(model) -> list[str]:
    """Semua nama titik (gaya TransformerLens). stories260K: 6 per blok × 5 + norm akhir = 31."""
    return list(_targets(model))


def _dims(model):
    c = model.config
    return c.n_layer, c.n_head, c.n_embd // c.n_head


# ---------------------------------------------------------------------------------------------------------------
# Mesin hook umum
# ---------------------------------------------------------------------------------------------------------------
@contextmanager
def hooks(model, fwd: dict | None = None, cache: dict | None = None, names=None):
    """Pasang hook selama blok `with`, lalu lepas semuanya (juga bila terjadi error).

    fwd:   {nama: f(t, nama) -> tensor baru | None}. None = tidak diubah. hook_z diberikan ke f sebagai
           (B, T, H, hd) dan dikembalikan ke bentuk asli (B, T, H·hd) sesudahnya.
    cache: dict yang diisi salinan aktivasi (detach + clone). names: batasi titik yang disimpan (None = semua).
    """
    fwd = fwd or {}
    tg = _targets(model)
    want = set(fwd) | (set(names) if names is not None else (set(tg) if cache is not None else set()))
    unknown = want - set(tg)
    if unknown:
        raise KeyError(f"titik hook tidak dikenal: {sorted(unknown)}")
    _, H, hd = _dims(model)
    handles = []

    def process(name, t):
        is_z = name.endswith("attn.hook_z")
        x = t.view(*t.shape[:-1], H, hd) if is_z else t
        if name in fwd:
            r = fwd[name](x, name)
            if r is not None:
                x = r
        if cache is not None and (names is None or name in names):
            cache[name] = x.detach().clone()
        return x.reshape(t.shape) if is_z else x

    try:
        for name in want:
            mod, kind = tg[name]
            if kind == "out":
                handles.append(mod.register_forward_hook(lambda m, a, o, name=name: process(name, o)))
            else:
                handles.append(mod.register_forward_pre_hook(
                    lambda m, a, name=name: (process(name, a[0]),) + tuple(a[1:])))
        yield cache
    finally:
        for h in handles:                                      # hook yang lupa dilepas = bug paling umum
            h.remove()


@torch.no_grad()
def run_with_cache(model, idx: torch.Tensor, names=None):
    """→ (logits (B, T, V), cache {nama TL: tensor}). names membatasi titik yang disimpan (hemat memori)."""
    cache = {}
    with hooks(model, cache=cache, names=names):
        logits, _ = model(idx)
    return logits, cache


@torch.no_grad()
def run_with_hooks(model, idx: torch.Tensor, fwd: dict) -> torch.Tensor:
    """→ logits (B, T, V) dengan fungsi hook fwd terpasang selama satu forward."""
    with hooks(model, fwd=fwd):
        logits, _ = model(idx)
    return logits


# ---------------------------------------------------------------------------------------------------------------
# Antarmuka stub (gaya LM JavaScript)
# ---------------------------------------------------------------------------------------------------------------
@contextmanager
def capture(model, points: list[str], layers: list[int] | None = None):
    """with capture(model, ["resid_post"]) as acts: model(idx)  → acts["resid_post"][l] (B, T, d).

    points: resid_pre, attn_out, mlp_out, resid_post, z (B, T, H, hd), attn_pattern (B, H, T, T).
    layers: daftar lapis (None = semua). Forward dijalankan di dalam blok `with`; acts terisi saat blok selesai
    (baca acts sesudah blok, bukan di dalamnya). Hook selalu dilepas, juga bila forward gagal.
    """
    L = model.config.n_layer
    layers = list(range(L)) if layers is None else list(layers)
    bad = set(points) - set(_LM_KE_TL) - {"attn_pattern"}
    if bad:
        raise KeyError(f"titik tangkap tidak dikenal: {sorted(bad)}")
    names, peta = [], {}
    for p in points:
        for l in layers:
            nm = f"blocks.{l}." + _LM_KE_TL["qkv" if p == "attn_pattern" else p]
            names.append(nm)
            peta[nm] = (p, l)
    acts: dict = {p: {} for p in points}
    raw: dict = {}
    with hooks(model, cache=raw, names=names):
        yield acts
    for nm, t in raw.items():
        p, l = peta[nm]
        if p == "attn_pattern":
            acts[p][l] = attention_pattern(model, t, l)
    for nm, (p, l) in peta.items():                            # titik biasa: salin dari cache mentah
        if p != "attn_pattern" and nm in raw:
            acts[p][l] = raw[nm]


def _ganti(t: torch.Tensor, nilai, pos, head=None) -> torch.Tensor:
    """Salinan t dengan t[:, pos(, head)] = nilai (broadcast). pos None = semua posisi."""
    t = t.clone()
    sl = slice(None) if pos is None else pos
    v = torch.as_tensor(nilai, dtype=t.dtype, device=t.device)
    if head is None:
        t[:, sl] = v
    else:
        t[:, sl, head] = v
    return t


@torch.no_grad()
def run_with_ablation(model, idx: torch.Tensor, ablate: list[dict]) -> torch.Tensor:
    """ablate: [{"type": "head"|"attn"|"mlp", "layer": l, "head": h, "mode": "zero"|"mean"}] → logits.

    Tambahan (opsional): "mean" = tensor pengganti untuk mode "mean" (head: (hd,), sublayer: (d,)). Bila tidak
    diberikan, rata-rata diambil dari run bersih idx yang sama atas semua batch dan posisi (sama dengan opsi
    `ablate` LM JavaScript). Mode "resample" memakai "source": aktivasi run lain berbentuk sama dengan titiknya
    (head: (B, T, H, hd) atau (T, H, hd); sublayer: (B, T, d)); posisi p diambil dari p mod panjang sumber.
    Selalu tulis pembanding mana yang dipakai: hasilnya (dan peringkat komponen) berubah menurut pembanding.
    """
    butuh_rata = [a for a in ablate if a.get("mode") == "mean" and a.get("mean") is None]
    bersih = {}
    if butuh_rata:
        nm = sorted({_nama_ablasi(a) for a in butuh_rata})
        _, bersih = run_with_cache(model, idx, names=nm)
    per_titik: dict[str, list] = {}
    for a in ablate:
        per_titik.setdefault(_nama_ablasi(a), []).append(a)

    def buat(daftar):
        def f(t, name):
            t = t.clone()
            for a in daftar:
                mode, h = a.get("mode", "zero"), a.get("head")
                is_head = a["type"] == "head"
                if mode == "zero":
                    nilai = 0.0
                elif mode == "mean":
                    m = a.get("mean")
                    if m is None:
                        src = bersih[name]
                        m = src[:, :, h].mean(dim=(0, 1)) if is_head else src.mean(dim=(0, 1))
                    nilai = m
                elif mode == "resample":
                    src = torch.as_tensor(a["source"], dtype=t.dtype)
                    if src.dim() == t.dim() - 1:
                        src = src.unsqueeze(0).expand(t.shape[0], *src.shape)
                    idx_pos = torch.arange(t.shape[1]) % src.shape[1]
                    nilai = src[:, idx_pos, h] if is_head else src[:, idx_pos]
                else:
                    raise ValueError(f"mode ablasi tidak dikenal: {mode!r}")
                if is_head:
                    t[:, :, h] = nilai
                else:
                    t[:] = nilai
            return t
        return f

    return run_with_hooks(model, idx, {nm: buat(d) for nm, d in per_titik.items()})


def _nama_ablasi(a: dict) -> str:
    kind = {"head": "attn.hook_z", "attn": "hook_attn_out", "mlp": "hook_mlp_out"}[a["type"]]
    return f"blocks.{a['layer']}.{kind}"


@torch.no_grad()
def run_with_patch(model, idx: torch.Tensor, patches: list[dict]) -> torch.Tensor:
    """patches: [{"point", "layer", "pos", "value"}] → logits (activation patching).

    point: resid_pre | resid_post | attn_out | mlp_out | z. pos: int (boleh negatif) atau None (semua posisi).
    value: tensor yang di-broadcast ke t[:, pos]; untuk z berbentuk (H, hd) atau, bila kunci opsional "head"
    diisi, (hd,) untuk satu head saja. Nilai biasanya diambil dari run_with_cache pada prompt lain (bersih/rusak).
    """
    per: dict[str, list] = {}
    for p in patches:
        nm = f"blocks.{p['layer']}." + _LM_KE_TL[p["point"]]
        per.setdefault(nm, []).append(p)

    def buat(daftar):
        def f(t, name):
            for p in daftar:
                t = _ganti(t, p["value"], p.get("pos"), p.get("head"))
            return t
        return f

    return run_with_hooks(model, idx, {nm: buat(d) for nm, d in per.items()})


@torch.no_grad()
def logit_lens(model, resid: torch.Tensor) -> torch.Tensor:
    """Norm akhir + lm_head atas vektor residual (..., d) → logits (..., V).

    Skala norm dihitung dari resid itu sendiri. Di lapis terakhir hasilnya sama dengan logit model. Pada model
    ber-weight tying (stories260K), lens di titik embedding hampir selalu menebak token masukan itu sendiri.
    """
    return model.lm_head(model.transformer.ln_f(resid))


# ---------------------------------------------------------------------------------------------------------------
# Pembuat fungsi hook untuk hooks()/run_with_hooks()
# ---------------------------------------------------------------------------------------------------------------
def ablate_head(head: int, mode: str = "zero", mean: torch.Tensor | None = None, source: torch.Tensor | None = None):
    """Untuk titik blocks.L.attn.hook_z (B, T, H, hd). mode: 'zero' | 'mean' (mean: (hd,)) |
    'resample' (source: (B, T_src, H, hd); posisi p diambil dari p mod T_src)."""
    def f(z, name):
        z = z.clone()
        if mode == "zero":
            z[:, :, head] = 0.0
        elif mode == "mean":
            z[:, :, head] = mean
        elif mode == "resample":
            idx = torch.arange(z.shape[1]) % source.shape[1]
            z[:, :, head] = source[:, idx, head]
        else:
            raise ValueError(f"mode ablasi tidak dikenal: {mode!r}")
        return z
    return f


def patch_from(src_cache: dict, pos=None, head=None):
    """Ganti aktivasi dengan aktivasi run sumber di posisi pos (None = semua) dan head (hanya untuk hook_z)."""
    def f(t, name):
        t = t.clone()
        s = src_cache[name]
        sl = slice(None) if pos is None else pos
        if head is None:
            t[:, sl] = s[:, sl]
        else:
            t[:, sl, head] = s[:, sl, head]
        return t
    return f


# ---------------------------------------------------------------------------------------------------------------
# Analisis
# ---------------------------------------------------------------------------------------------------------------
@torch.no_grad()
def attention_pattern(model, qkv: torch.Tensor, layer: int) -> torch.Tensor:
    """Hitung ulang pola attention (B, H, T, T) dari keluaran c_attn (B, T, (H + 2·H_kv)·hd).

    Perlu karena attention model memakai SDPA (bobot tidak disimpan). RoPE pasangan bertetangga seperti
    llama2.c (rope.apply_rope gaya "pairs"); GQA: query head h memakai KV head ⌊h / (H / H_kv)⌋.
    """
    cfg = model.config
    H, K = cfg.n_head, cfg.n_kv_head
    hd = cfg.n_embd // H
    B, T, _ = qkv.shape
    q, k, _v = qkv.split([H * hd, K * hd, K * hd], dim=-1)
    q = q.reshape(B, T, H, hd).transpose(1, 2)
    k = k.reshape(B, T, K, hd).transpose(1, 2)
    if cfg.style == "llama":
        from .rope import apply_rope
        cos, sin = model.rope_cos[:T], model.rope_sin[:T]
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
    k = k.repeat_interleave(H // K, dim=1)
    att = q @ k.transpose(-2, -1) / math.sqrt(hd)
    mask = torch.ones(T, T, dtype=torch.bool, device=qkv.device).tril()
    return att.masked_fill(~mask, float("-inf")).softmax(-1)


@torch.no_grad()
def induction_scores(model, seq_len: int = 50, n_seq: int = 8, seed: int = 1948, lo: int | None = None,
                     hi: int | None = None, bos: int = 1) -> dict:
    """Skor pola per head pada BOS + seq_len token acak (mulberry32 = IMG.rng/LM.rng) yang diulang dua kali.

    induction[l, h]: rata-rata attention dari posisi q di ulangan kedua (q = n+1 … 2n) ke q − n + 1;
    duplicate: ke q − n; prev: dari q = 2 … 2n ke q − 1. Juga loss rata-rata ulangan pertama dan kedua (nat).
    → {"induction", "duplicate", "prev": tensor (L, H), "loss_rep1", "loss_rep2": float, "seqs": list}
    """
    from .rng import Rng
    r = Rng(seed)
    V = model.config.vocab_size
    lo = 0 if lo is None else lo
    hi = V - 1 if hi is None else hi
    n = seq_len
    seqs = []
    for _ in range(n_seq):
        s = [r.int(lo, hi) for _ in range(n)]
        seqs.append([bos] + s + s)
    idx = torch.tensor(seqs)
    L = model.config.n_layer
    names = [f"blocks.{l}.attn.hook_qkv" for l in range(L)]
    logits, cache = run_with_cache(model, idx, names=names)
    q = torch.arange(n + 1, 2 * n + 1)
    pq = torch.arange(2, 2 * n + 1)
    H = model.config.n_head
    ind, dup, prev = torch.zeros(L, H), torch.zeros(L, H), torch.zeros(L, H)
    for l in range(L):
        A = attention_pattern(model, cache[names[l]], l)          # (B, H, T, T)
        ind[l] = A[:, :, q, q - n + 1].mean(dim=(0, 2))
        dup[l] = A[:, :, q, q - n].mean(dim=(0, 2))
        prev[l] = A[:, :, pq, pq - 1].mean(dim=(0, 2))
    lp = torch.log_softmax(logits[:, :-1].float(), -1)
    nll = -lp.gather(2, idx[:, 1:, None])[..., 0]                 # nll[:, i] = loss memprediksi token i+1
    return {"induction": ind, "duplicate": dup, "prev": prev, "seqs": seqs,
            "loss_rep1": float(nll[:, 1:n].mean()), "loss_rep2": float(nll[:, n:2 * n].mean())}


@torch.no_grad()
def direct_logit_attribution(model, cache: dict, tok_a: int, tok_b: int, pos: int = -1, batch: int = 0) -> dict:
    """Pecah logit[a] − logit[b] di posisi pos menjadi kontribusi langsung tiap komponen residual.

    Skala norm akhir dibekukan dari residual akhir di posisi itu, sehingga untuk RMSNorm jumlah semua komponen
    sama persis dengan selisih logit (eksak). LayerNorm (GPT-2): tiap komponen juga dipusatkan; bias LayerNorm
    menjadi konstanta tersendiri ("ln_bias"). cache dari run_with_cache (butuh resid_pre[0], attn_out, mlp_out,
    resid_post lapis terakhir, dan attn.hook_z untuk rincian per head).
    → {"embed", "attn{l}", "mlp{l}", ("ln_bias"), "heads": {"l.h": nilai}, "scale": s, "total": jumlah}
    """
    cfg = model.config
    L, H, hd = _dims(model)
    ln = model.transformer.ln_f
    xL = cache[f"blocks.{L - 1}.hook_resid_post"][batch, pos]
    arah = model.lm_head.weight[tok_a] - model.lm_head.weight[tok_b]
    if cfg.style == "llama":
        s = torch.sqrt((xL * xL).mean() + ln.eps)
        f = lambda v: float(((ln.weight * v / s) * arah).sum())                            # noqa: E731
    else:
        s = torch.sqrt(xL.var(unbiased=False) + ln.eps)
        f = lambda v: float(((ln.weight * (v - v.mean()) / s) * arah).sum())               # noqa: E731
    out = {"embed": f(cache["blocks.0.hook_resid_pre"][batch, pos])}
    heads = {}
    for l in range(L):
        out[f"attn{l}"] = f(cache[f"blocks.{l}.hook_attn_out"][batch, pos])
        out[f"mlp{l}"] = f(cache[f"blocks.{l}.hook_mlp_out"][batch, pos])
        nm = f"blocks.{l}.attn.hook_z"
        if nm in cache:
            z = cache[nm][batch, pos]                                                      # (H, hd)
            Wo = model.transformer.h[l].attn.c_proj.weight.view(cfg.n_embd, H, hd)          # (d, H, hd)
            for h in range(H):
                heads[f"{l}.{h}"] = f(Wo[:, h] @ z[h])
    if cfg.style != "llama" and getattr(ln, "bias", None) is not None:
        out["ln_bias"] = float((ln.bias * arah).sum())
    total = sum(v for k, v in out.items())
    out["heads"], out["scale"], out["total"] = heads, float(s), total
    return out
