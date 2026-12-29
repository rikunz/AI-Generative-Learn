r"""Kuantisasi bobot GPT kursus (sym/asym/ternary; tensor/channel/blok) dan analisis galat.

Pemilik: M38 Kuantisasi & distilasi · rancangan: research/R38-kuantisasi-distilasi.md §7.0, §11.2.
Antarmuka publik dari stub orchestrator (Fase 0B, 24 Des 2026); isi ditulis builder M38 (26 Des 2026). Nama dan
signature publik stub (quantize_tensor, dequantize, quantize_model, perplexity) tidak diubah karena dipakai M39, M46.
Tambahan publik: kl_to_reference, top1_agreement, evaluate, sensitivity_scan, logical_tensors, fake_quant_ste.

Tingkat verifikasi: [dijalankan] pada stories260K (modules/m38-kuantisasi-distilasi/code/ukur_260k.py) dan
[smoke] lewat modules/m38-kuantisasi-distilasi/code/test_quantize.py (< 60 detik CPU).
Dependensi inti hanya torch (FOUNDATION-SPEC §3.4).

Konvensi (sama dengan lab JavaScript M38 dan riset R38 §7.0):
  - Semua hitungan dalam float64; pembulatan round-half-to-even (torch.round), sehingga kode q identik dengan
    implementasi JavaScript modul yang memakai fungsi rne yang sama.
  - sym:     qmax = 2^(b-1) - 1; s = max|W_grup| / qmax (s = 1 bila 0); q = clip(round(W/s), -qmax, qmax); W^ = s q
  - asym:    qmax = 2^b - 1; lo = min(min W, 0); hi = max(max W, 0); s = (hi - lo)/qmax;
             z = clip(round(-lo/s), 0, qmax); q = clip(round(W/s) + z, 0, qmax); W^ = s (q - z)
  - ternary: g = mean|W_grup|; q = clip(round(W/(g + 1e-8)), -1, 1); W^ = g q   (absmean BitNet b1.58)
  - grup: 'tensor' = seluruh matriks; 'channel' = tiap baris keluaran pada layout nn.Linear (out, in);
          'block' = blok berurutan sepanjang dimensi masukan (baris diberi padding nol ke kelipatan block).
  - Tensor logis mengikuti llama2.c: 'emb' (= lm_head, weight tying), 'wq{l}', 'wk{l}', 'wv{l}' (potongan baris
    c_attn yang digabung), 'wo{l}', 'w1{l}', 'w2{l}', 'w3{l}' (preset gpt2: 'fc{l}', 'proj{l}'). Norm, bias, dan
    embedding posisi (gpt2) tidak pernah dikuantisasi. Per tensor berarti per tensor logis: q, k, v diskalakan
    terpisah walau disimpan dalam satu c_attn.

Contoh:
    >>> import torch
    >>> w = torch.tensor([[-1.30, -0.45, 0.07, 0.38, 0.91, 2.40]])
    >>> w_hat, info = quantize_tensor(w, 4, "asym", "tensor")
    >>> info["q"].tolist(), int(info["zero_point"])
    ([[0, 3, 5, 7, 9, 15]], 5)
"""
from __future__ import annotations

import copy
import math
import re

import torch

__all__ = ["quantize_tensor", "dequantize", "quantize_model", "perplexity", "kl_to_reference", "top1_agreement",
           "evaluate", "sensitivity_scan", "logical_tensors", "fake_quant_ste"]


# ------------------------------------------------------------------------------------------------------------
# Kuantisasi satu matriks
# ------------------------------------------------------------------------------------------------------------
def _grup(X: torch.Tensor, granularity: str, block: int) -> tuple[torch.Tensor, dict]:
    """Bentuk ulang X (out, in) float64 menjadi tampilan yang direduksi per grup. Kembalikan (Xg, kw)."""
    if granularity == "tensor":
        return X, dict(dim=None)
    if granularity == "channel":
        return X, dict(dim=1)
    if granularity == "block":
        o, i = X.shape
        pad = (-i) % block
        Xp = torch.nn.functional.pad(X, (0, pad)) if pad else X
        return Xp.reshape(o, -1, block), dict(dim=2)
    raise ValueError(f"granularity tidak dikenal: {granularity!r} (pakai 'tensor', 'channel', atau 'block')")


def _reduksi(X: torch.Tensor, fn: str, dim) -> torch.Tensor:
    if dim is None:
        return getattr(X, fn)()
    return getattr(X, fn)(dim=dim, keepdim=True)


def quantize_tensor(w: torch.Tensor, bits: int, scheme: str = "sym", granularity: str = "channel", block: int = 32) -> tuple[torch.Tensor, dict]:
    """Kuantisasi seragam satu matriks w berbentuk (out, in).

    Kembalikan (w_hat, info). w_hat bertipe sama dengan w (hasil dekuantisasi, siap dipakai forward).
    info = {'scale': Tensor float64, 'zero_point': Tensor float64 | None, 'q': Tensor int64,
            'bits_per_weight': float, 'scheme', 'granularity'}.
    Untuk granularity='block', q dan scale berbentuk (out, n_blok, block) dan (out, n_blok, 1) termasuk padding.
    bits_per_weight menghitung kode + skala fp16 per grup (+ titik nol 8 bit per grup untuk asym);
    ternary dihitung 1,6 bit per kode (5 trit per byte, seperti TQ1_0).
    """
    if w.dim() != 2:
        raise ValueError("quantize_tensor butuh matriks 2D (out, in)")
    X = w.detach().to(torch.float64)
    Xg, kw = _grup(X, granularity, block)
    dim = kw["dim"]
    z = None
    if scheme == "sym":
        qmax = 2 ** (bits - 1) - 1
        s = _reduksi(Xg.abs(), "amax", dim) / qmax
        s = torch.where(s == 0, torch.ones_like(s), s)
        q = torch.clamp(torch.round(Xg / s), -qmax, qmax)
        Y = s * q
        kode = float(bits)
    elif scheme == "asym":
        qmax = 2 ** bits - 1
        lo = torch.clamp(_reduksi(Xg, "amin", dim), max=0.0)              # rentang wajib memuat 0
        hi = torch.clamp(_reduksi(Xg, "amax", dim), min=0.0)
        s = (hi - lo) / qmax
        s = torch.where(s == 0, torch.ones_like(s), s)
        z = torch.clamp(torch.round(-lo / s), 0, qmax)
        q = torch.clamp(torch.round(Xg / s) + z, 0, qmax)
        Y = s * (q - z)
        kode = float(bits)
    elif scheme == "ternary":
        s = _reduksi(Xg.abs(), "mean", dim)                               # gamma absmean
        q = torch.clamp(torch.round(Xg / (s + 1e-8)), -1, 1)
        Y = s * q
        kode = 1.6
    else:
        raise ValueError(f"scheme tidak dikenal: {scheme!r} (pakai 'sym', 'asym', atau 'ternary')")
    if granularity == "block":
        o, i = X.shape
        Y = Y.reshape(o, -1)[:, :i]
    n_grup = s.numel()
    bpw = kode + 16.0 * n_grup / X.numel() + (8.0 * n_grup / X.numel() if z is not None else 0.0)
    info = dict(scale=s, zero_point=z, q=q.to(torch.int64), bits_per_weight=bpw, scheme=scheme, granularity=granularity)
    return Y.to(w.dtype), info


def dequantize(q: torch.Tensor, scale: torch.Tensor, zero_point: torch.Tensor | None = None) -> torch.Tensor:
    """x^ = s (q - z) dalam float64 (z = 0 bila None). Bentuk mengikuti broadcasting q dan scale dari info."""
    q = q.to(torch.float64)
    if zero_point is not None:
        q = q - zero_point.to(torch.float64)
    return scale.to(torch.float64) * q


# ------------------------------------------------------------------------------------------------------------
# Peta tensor logis model GPT kursus
# ------------------------------------------------------------------------------------------------------------
def logical_tensors(model) -> list[tuple[str, torch.nn.Parameter, slice]]:
    """Daftar (nama logis, parameter, potongan baris) berurutan seperti llama2.c: emb, lalu per layer q, k, v, o, MLP.
    Potongan baris dipakai karena q|k|v disimpan berdampingan di attn.c_attn."""
    cfg = model.config
    hd = cfg.n_embd // cfg.n_head
    dq, dkv = cfg.n_head * hd, cfg.n_kv_head * hd
    out = [("emb", model.transformer.wte.weight, slice(None))]
    for l, blk in enumerate(model.transformer.h):
        ca = blk.attn.c_attn.weight
        out += [(f"wq{l}", ca, slice(0, dq)), (f"wk{l}", ca, slice(dq, dq + dkv)), (f"wv{l}", ca, slice(dq + dkv, dq + 2 * dkv)),
                (f"wo{l}", blk.attn.c_proj.weight, slice(None))]
        if hasattr(blk.mlp, "w1"):
            out += [(f"w1{l}", blk.mlp.w1.weight, slice(None)), (f"w2{l}", blk.mlp.w2.weight, slice(None)),
                    (f"w3{l}", blk.mlp.w3.weight, slice(None))]
        else:
            out += [(f"fc{l}", blk.mlp.c_fc.weight, slice(None)), (f"proj{l}", blk.mlp.c_proj.weight, slice(None))]
    return out


def _dilewati(nama: str, skip: tuple[str, ...]) -> bool:
    """skip berisi nama logis persis ('wk1') atau jenis ('wk' = semua layer)."""
    return any(nama == s or re.fullmatch(rf"{re.escape(s)}\d+", nama) for s in skip)


@torch.no_grad()
def quantize_model(model, bits: int, scheme: str = "sym", granularity: str = "channel", include_embedding: bool = True,
                   skip: tuple[str, ...] = ()):
    """Salinan model (deepcopy, mode eval) dengan bobot linear (dan embedding bila diminta) diganti hasil dekuantisasi.

    skip: nama logis yang dibiarkan fp32, mis. ('emb',), ('wk',) untuk semua wk, atau ('wk1', 'w20').
    Embedding berbagi bobot dengan lm_head (weight tying), jadi mengkuantisasi 'emb' mengubah masukan dan keluaran.
    Atribut tambahan pada model hasil: _kuantisasi = {'bits', 'scheme', 'granularity', 'tensor': {nama: bpw}}.
    """
    q = copy.deepcopy(model).eval()
    laporan = {}
    for nama, p, rows in logical_tensors(q):
        if (nama == "emb" and not include_embedding) or _dilewati(nama, skip):
            continue
        w_hat, info = quantize_tensor(p.data[rows], bits, scheme, granularity)
        p.data[rows] = w_hat
        laporan[nama] = info["bits_per_weight"]
    q._kuantisasi = dict(bits=bits, scheme=scheme, granularity=granularity, tensor=laporan)
    return q


# ------------------------------------------------------------------------------------------------------------
# Metrik: perplexity, KL terhadap model asli, kesepakatan top-1
# ------------------------------------------------------------------------------------------------------------
def _batch(ids):
    """Terima LongTensor (T,) atau (B, T), atau list deret ID; kembalikan list tensor (1, T)."""
    if isinstance(ids, torch.Tensor):
        return [ids.view(1, -1)] if ids.dim() == 1 else [r.view(1, -1) for r in ids]
    return [torch.tensor(r, dtype=torch.long).view(1, -1) for r in ids]


@torch.no_grad()
def _logprobs(model, x: torch.Tensor) -> torch.Tensor:
    logits, _ = model(x)
    return torch.log_softmax(logits.to(torch.float64), dim=-1)[0, :-1]      # posisi 0 … T−2 memprediksi x[1:]


@torch.no_grad()
def perplexity(model, ids: torch.Tensor) -> float:
    """exp(rata-rata negatif log-peluang token berikutnya), dihitung pada semua posisi 0 … T−2 semua deret."""
    nll, n = 0.0, 0
    for x in _batch(ids):
        lp = _logprobs(model, x)
        t = x[0, 1:]
        nll -= lp[torch.arange(len(t)), t].sum().item()
        n += len(t)
    return math.exp(nll / n)


@torch.no_grad()
def kl_to_reference(ref, quant, ids: torch.Tensor) -> float:
    """KL(P_ref ‖ P_quant) rata-rata per posisi (nats), log-softmax dalam float64."""
    kl, n = 0.0, 0
    for x in _batch(ids):
        lr, lq = _logprobs(ref, x), _logprobs(quant, x)
        kl += (lr.exp() * (lr - lq)).sum().item()
        n += lr.shape[0]
    return kl / n


@torch.no_grad()
def top1_agreement(ref, quant, ids: torch.Tensor) -> float:
    """Proporsi posisi yang token teratasnya sama (setara "Same top p" llama.cpp)."""
    sama, n = 0, 0
    for x in _batch(ids):
        lr, lq = _logprobs(ref, x), _logprobs(quant, x)
        sama += int((lr.argmax(-1) == lq.argmax(-1)).sum())
        n += lr.shape[0]
    return sama / n


@torch.no_grad()
def evaluate(ref, quant, ids: torch.Tensor) -> dict:
    """{'kl', 'ppl', 'top1'} sekaligus (satu forward per model per deret)."""
    kl = nll = 0.0
    sama = n = 0
    for x in _batch(ids):
        lr, lq = _logprobs(ref, x), _logprobs(quant, x)
        t = x[0, 1:]
        kl += (lr.exp() * (lr - lq)).sum().item()
        nll -= lq[torch.arange(len(t)), t].sum().item()
        sama += int((lr.argmax(-1) == lq.argmax(-1)).sum())
        n += len(t)
    return dict(kl=kl / n, ppl=math.exp(nll / n), top1=sama / n)


@torch.no_grad()
def sensitivity_scan(model, ids: torch.Tensor, bits: int = 3, granularity: str = "tensor", scheme: str = "sym") -> list[dict]:
    """Satu tensor logis dikuantisasi pada satu waktu (sisanya fp32); kembalikan [{'name', 'numel', 'kl'}] menurun.
    Ini versi kecil "degrade-one delta-KL" yang dikumpulkan llama-imatrix --dkl-probe."""
    semua = [nama for nama, _, _ in logical_tensors(model)]
    hasil = []
    for nama in semua:
        q = quantize_model(model, bits, scheme, granularity, skip=tuple(n for n in semua if n != nama))
        p, rows = next((p, r) for n, p, r in logical_tensors(model) if n == nama)
        hasil.append(dict(name=nama, numel=int(p.data[rows].numel()), kl=kl_to_reference(model, q, ids)))
    return sorted(hasil, key=lambda d: -d["kl"])


# ------------------------------------------------------------------------------------------------------------
# QAT: fake quantization dengan straight-through estimator
# ------------------------------------------------------------------------------------------------------------
def fake_quant_ste(w: torch.Tensor, bits: int = 4) -> torch.Tensor:
    """w + (Q(w) − w).detach(): forward memakai bobot terkuantisasi simetris per kanal, backward meneruskan
    gradien identitas ke bobot laten (straight-through estimator). Untuk demo QAT; tidak melatih apa pun."""
    qmax = 2 ** (bits - 1) - 1
    s = w.detach().abs().amax(dim=1, keepdim=True) / qmax
    s = torch.where(s == 0, torch.ones_like(s), s)
    w_hat = torch.clamp(torch.round(w / s), -qmax, qmax) * s
    return w + (w_hat - w).detach()
