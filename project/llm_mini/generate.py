r"""Generasi dengan KV cache, sampler normatif kursus, kekangan automaton, dan speculative decoding.

Pemilik: M26 Decoding & sampling (modules/m26-decoding-sampling/) · rancangan: research/R26-decoding-sampling.md §7.0, §11.
Antarmuka publik dari stub orchestrator (Fase 0B, 24 Des 2026); isi ditulis builder M26 (25–26 Des 2026). Nama dan
signature publik `process_logits(...)` dan `generate(...)` tidak diubah karena dipakai: M24 (grpo boleh beralih ke sini),
M39 (serve), M46. Fungsi tambahan M26: pick, DFAConstraint (+ pembangun dfa_*), token_strings_llama2c,
speculative_step_distribution, speculative_generate.

Tingkat verifikasi: [dijalankan] — modules/m26-decoding-sampling/code/test_generate.py (< 60 detik CPU):
  process_logits = warper transformers (selisih < 1e-6); vektor 8 token → [0,6961; 0,3039]; enam vektor paritas
  R26 §7.1 (sama persis dengan LM JavaScript di browser); kekangan K1/K2/K3 → " green." / 30-05-2000 / {"nama": …};
  greedy speculative = greedy; distribusi keluaran speculative satu posisi = p (selisih < 1e-12).
Dependensi inti hanya torch dan numpy (FOUNDATION-SPEC §3.4).

Urutan normatif (sama dengan LM.sample di assets/js/lib/lm.js dan transformers 5.27.1 untuk prosesor yang sama):
  bias → repetition → frequency/presence → mask → (T = 0 → argmax) → temperature → top-k (seri disimpan)
  → top-p (kumulatif menaik, simpan ≥ 1) → min-p (argmax selalu disimpan) → softmax → pick (c > u·S, satu uniform per token).
Konteks penalti = semua ID prompt (termasuk BOS) + token yang dihasilkan.

Contoh (model 260K, dari folder project/):
    >>> from llm_mini.model import GPT
    >>> from llm_mini.generate import generate
    >>> from llm_mini.rng import Rng
    >>> m = GPT.from_llama2c("stories260K.bin")
    >>> out = generate(m, torch.tensor([[1, 403, 407, 261, 378]]), max_new_tokens=40, rng=Rng(1948), stop_ids=(1,),
    ...                temperature=1.0)
    >>> out["ids"][5:15]          # [432, 383, 286, 261, 268, 420, 327, 416, 280, 294] = vektor uji R26 §7.1 nomor 1
"""
from __future__ import annotations

import math
from collections import Counter
from typing import Callable, Iterable, Sequence

import numpy as np
import torch

NEG = float("-inf")


# ------------------------------------------------------------------------------------------------------------------
# Sampler normatif
# ------------------------------------------------------------------------------------------------------------------
def _softmax64(z: torch.Tensor) -> torch.Tensor:
    """softmax float64 yang aman untuk -inf: kurangi logit hingga terbesar, exp(-inf) = 0."""
    finite = torch.isfinite(z)
    if not bool(finite.any()):
        raise ValueError("semua token termask: tidak ada token yang bisa dipilih")
    m = z[finite].max()
    e = torch.where(finite, torch.exp(z - m), torch.zeros_like(z))
    return e / e.sum()


def _argmax_first(z: torch.Tensor) -> int:
    """argmax dengan seri → indeks terkecil (sama dengan np.argmax dan LM.sample di browser)."""
    return int(torch.nonzero(z == z.max())[0, 0])


def process_logits(logits: torch.Tensor, context: list[int], temperature: float = 1.0, top_k: int | None = None,
                   top_p: float | None = None, min_p: float | None = None, repetition_penalty: float = 1.0,
                   frequency_penalty: float = 0.0, presence_penalty: float = 0.0, bias: dict[int, float] | None = None,
                   mask: list[int] | None = None) -> torch.Tensor:
    """Logit (V,) → peluang (V,) float64 menurut urutan normatif R26 §7.0.

    context : ID konteks untuk penalti (prompt termasuk BOS + token yang sudah dihasilkan).
    mask    : urutan 0/1 (atau bool) sepanjang V; 1 = token boleh. None = tanpa kekangan.
    top_k   : 0 atau None = mati. top_p: None atau 1.0 = mati. min_p: None atau 0 = mati.
    temperature 0 = cabang greedy (one-hot argmax), bukan pembagian dengan nol.
    """
    z = logits.detach().to(torch.float64).flatten().clone()
    V = z.numel()
    if bias:
        for t, b in bias.items():
            z[int(t)] += float(b)
    if repetition_penalty != 1.0:                           # multiplikatif, tidak menghitung frekuensi
        for t in set(int(x) for x in context):
            z[t] = z[t] * repetition_penalty if z[t] < 0 else z[t] / repetition_penalty
    if frequency_penalty or presence_penalty:               # aditif: c·α_freq + 1[c > 0]·α_pres
        for t, c in Counter(int(x) for x in context).items():
            z[t] -= c * frequency_penalty + presence_penalty
    if mask is not None:
        allow = torch.as_tensor(np.asarray(mask, dtype=bool)).flatten()
        if allow.numel() != V:
            raise ValueError(f"mask harus sepanjang V = {V}, bukan {allow.numel()}")
        z[~allow] = NEG
    if temperature == 0:                                    # greedy
        out = torch.zeros(V, dtype=torch.float64)
        out[_argmax_first(z)] = 1.0
        return out
    if temperature != 1.0:
        z = z / temperature
    if top_k and 0 < top_k < V:                             # ambang = nilai terbesar ke-k; seri ikut disimpan
        thr = torch.sort(z, descending=True).values[top_k - 1]
        z[z < thr] = NEG
    if top_p is not None and top_p < 1.0:                   # semantik TopPLogitsWarper: kumulatif menaik
        order = torch.argsort(z, stable=True)
        cum = torch.cumsum(_softmax64(z[order]), 0)
        buang = cum <= (1.0 - top_p)
        buang[-1] = False                                   # token terbesar selalu disimpan
        z[order[buang]] = NEG
    if min_p:                                               # ambang relatif terhadap peluang tertinggi
        p = _softmax64(z)
        a = _argmax_first(p)
        buang = p < min_p * p[a]
        buang[a] = False
        z[buang] = NEG
    return _softmax64(z)


def pick(probs: torch.Tensor | np.ndarray, u: float) -> int:
    """Indeks pertama dengan kumulatif > u·S (setara searchsorted side='right'); tepat satu uniform per token.
    Tidak pernah memilih token berpeluang nol, termasuk saat u = 0."""
    p = np.asarray(probs.detach().cpu().numpy() if isinstance(probs, torch.Tensor) else probs, dtype=np.float64)
    c = np.cumsum(p)                                        # penjumlahan berurutan, sama dengan JavaScript
    i = int(np.searchsorted(c, u * c[-1], side="right"))
    if i >= len(p):
        i = int(np.nonzero(p > 0)[0][-1])
    return i


# ------------------------------------------------------------------------------------------------------------------
# Kekangan automaton (constrained decoding)
# ------------------------------------------------------------------------------------------------------------------
class DFAConstraint:
    """DFA karakter → mask token. transitions[q] = [(himpunan_karakter, q_berikut), …]; keadaan final tanpa transisi keluar.

    token_strings[t] = string token t apa adanya (spasi depan ikut; token byte <0xNN> → chr(NN)); string kosong = tidak
    pernah sah (token khusus, token non-ASCII). allowed(q)[t] = True bila seluruh string token bisa dibaca dari q.
    Indeks "keadaan → token sah" dihitung malas dan di-cache (Willard & Louf 2023: ≤ |Q|·V pengecekan)."""

    def __init__(self, transitions: dict[int, list[tuple[str, int]]], finals: Iterable[int], token_strings: Sequence[str]):
        self.transitions = {int(q): list(v) for q, v in transitions.items()}
        self.finals = set(int(q) for q in finals)
        self.token_strings = list(token_strings)
        self._cache: dict[int, torch.Tensor] = {}

    def step(self, q: int | None, ch: str) -> int | None:
        if q is None:
            return None
        for cls, nx in self.transitions.get(q, []):
            if ch in cls:
                return nx
        return None

    def run(self, q: int | None, s: str) -> int | None:
        for ch in s:
            q = self.step(q, ch)
            if q is None:
                return None
        return q

    def allowed(self, state: int) -> torch.Tensor:
        """BoolTensor[V]: token yang tidak membuat automaton mati dari keadaan ini (kosong di keadaan final)."""
        if state not in self._cache:
            ok = torch.zeros(len(self.token_strings), dtype=torch.bool)
            if state not in self.finals:
                for t, s in enumerate(self.token_strings):
                    if s and self.run(state, s) is not None:
                        ok[t] = True
            self._cache[state] = ok
        return self._cache[state]

    def advance(self, state: int, tok: int) -> int | None:
        return self.run(state, self.token_strings[tok])

    def is_final(self, state: int | None) -> bool:
        return state in self.finals


def token_strings_llama2c(vocab: Sequence[str]) -> list[str]:
    """String token tok512 untuk kekangan: <0xNN> → chr(NN); token 0–2 dan token bernon-ASCII → '' (tidak pernah sah)."""
    out = []
    for t, s in enumerate(vocab):
        if s.startswith("<0x") and s.endswith(">") and len(s) == 6:
            s = chr(int(s[3:5], 16))
        out.append("" if t < 3 or not s or any(ord(ch) > 127 for ch in s) else s)
    return out


_DIG, _AZ = "0123456789", "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"


def dfa_pilihan(words: Sequence[str] = (" red", " blue", " green", " pink"), end: str = ".") -> tuple[dict, set]:
    """K1: trie karakter atas pilihan lalu karakter penutup → final (19 keadaan untuk pilihan bawaan)."""
    tr: dict[int, list[tuple[str, int]]] = {}
    nid, ends = 1, []
    for w in words:
        q = 0
        for ch in w:
            nx = next((n for c, n in tr.get(q, []) if c == ch), None)
            if nx is None:
                nx = nid
                nid += 1
                tr.setdefault(q, []).append((ch, nx))
            q = nx
        ends.append(q)
    fin = nid
    for e in ends:
        tr.setdefault(e, []).append((end, fin))
    return tr, {fin}


def dfa_tanggal() -> tuple[dict, set]:
    """K2: regex (0[1-9]|[12][0-9]|3[01])-(0[1-9]|1[0-2])-20[0-9]{2}, 14 keadaan."""
    tr = {0: [("0", 1), ("12", 2), ("3", 3)], 1: [("123456789", 4)], 2: [(_DIG, 4)], 3: [("01", 4)], 4: [("-", 5)],
          5: [("0", 6), ("1", 7)], 6: [("123456789", 8)], 7: [("012", 8)], 8: [("-", 9)], 9: [("2", 10)], 10: [("0", 11)],
          11: [(_DIG, 12)], 12: [(_DIG, 13)]}
    return tr, {13}


def dfa_struktur() -> tuple[dict, set]:
    """K3: {"nama": "<huruf 1–8>", "umur": <1–99>}, 33 keadaan."""
    tr: dict[int, list[tuple[str, int]]] = {}

    def lit(text: str, start: int) -> int:
        q = start
        for ch in text:
            tr[q] = [(ch, q + 1)]
            q += 1
        return q

    s = lit('{"nama": "', 0)
    tr[s] = [(_AZ, 11)]
    for i in range(8):
        tr[11 + i] = [('"', 19)] + ([(_AZ, 12 + i)] if i < 7 else [])
    s2 = lit(', "umur": ', 19)
    tr[s2] = [("123456789", 30)]
    tr[30] = [("}", 32), (_DIG, 31)]
    tr[31] = [("}", 32)]
    return tr, {32}


# ------------------------------------------------------------------------------------------------------------------
# Loop generasi
# ------------------------------------------------------------------------------------------------------------------
_PROC_KEYS = ("temperature", "top_k", "top_p", "min_p", "repetition_penalty", "frequency_penalty", "presence_penalty", "bias")


def _forward_last(model, ids_new: torch.Tensor, cache: dict | None, all_ids: list[int]) -> torch.Tensor:
    """Logit posisi terakhir. Dengan cache: hanya token baru; tanpa cache: seluruh konteks dihitung ulang."""
    with torch.no_grad():
        if cache is not None:
            logits, _ = model(ids_new, cache=cache)
        else:
            logits, _ = model(torch.tensor([all_ids], dtype=torch.long))
    return logits[0, -1]


@torch.no_grad()
def generate(model, idx: torch.Tensor, max_new_tokens: int = 64, seed: int | None = None, rng=None, stop_ids: tuple[int, ...] = (),
             **opts) -> dict:
    """Kembalikan {"ids", "steps": [{"id", "p", "entropy"}]}; rng = llm_mini.rng.Rng (satu uniform per token).

    model : GPT kursus (forward(idx, cache=…) → (logits, loss)) atau objek lain dengan antarmuka sama.
    idx   : LongTensor (1, T) atau list ID prompt.
    rng   : bila diberikan, pemilih = pick(probs, rng.uniform()) → identik dengan LM.generate di browser.
            Bila tidak, seed → torch.Generator().manual_seed(seed) dan torch.multinomial (tidak identik dengan browser).
    stop_ids : token yang menghentikan generasi (tidak ditempel ke ids). stories260K: (1,) = BOS.
    opts  : temperature, top_k, top_p, min_p, repetition_penalty, frequency_penalty, presence_penalty, bias (lihat
            process_logits); constraint=DFAConstraint (berhenti saat keadaan final); use_cache=True.
    Keluaran tambahan: "new_ids", "state" (keadaan automaton terakhir), dan per langkah "p_raw", "logprob" (terhadap
    distribusi ASLI model), "kept" (token berpeluang > 0 sesudah prosesor), "mass" (massa sah bila ada kekangan).
    """
    ids = [int(t) for t in (idx[0].tolist() if isinstance(idx, torch.Tensor) else idx)]
    n0 = len(ids)
    constraint: DFAConstraint | None = opts.pop("constraint", None)
    use_cache = opts.pop("use_cache", True)
    unknown = set(opts) - set(_PROC_KEYS)
    if unknown:
        raise TypeError(f"opsi tidak dikenal: {sorted(unknown)}")
    gen = None if rng is not None or seed is None else torch.Generator().manual_seed(seed)
    block = getattr(getattr(model, "config", None), "block_size", 10 ** 9)
    model.eval()
    cache = model.new_cache(1) if use_cache and hasattr(model, "new_cache") else None
    logits = _forward_last(model, torch.tensor([ids], dtype=torch.long), cache, ids)
    state = 0 if constraint is not None else None
    steps: list[dict] = []
    for _ in range(max_new_tokens):
        if len(ids) >= block or (constraint is not None and constraint.is_final(state)):
            break
        raw = _softmax64(logits.to(torch.float64))
        mask = constraint.allowed(state) if constraint is not None else None
        pr = process_logits(logits, ids, mask=mask, **opts)
        if rng is not None:
            nxt = pick(pr, rng.uniform())
        else:
            nxt = int(torch.multinomial(pr.to(torch.float32), 1, generator=gen))
        ent = float(-(raw[raw > 0] * torch.log(raw[raw > 0])).sum())
        st = {"id": nxt, "p": float(pr[nxt]), "p_raw": float(raw[nxt]), "logprob": math.log(max(float(raw[nxt]), 1e-300)),
              "entropy": ent, "kept": int((pr > 0).sum())}
        if mask is not None:
            st["mass"] = float(raw[mask].sum())
        steps.append(st)
        if nxt in stop_ids:
            break
        ids.append(nxt)
        if constraint is not None:
            state = constraint.advance(state, nxt)
        logits = _forward_last(model, torch.tensor([[nxt]], dtype=torch.long), cache, ids)
    return {"ids": ids, "new_ids": ids[n0:], "steps": steps, "state": state}


# ------------------------------------------------------------------------------------------------------------------
# Speculative decoding (Leviathan dkk. 2022; Chen dkk. 2023)
# ------------------------------------------------------------------------------------------------------------------
def speculative_step_distribution(p, q) -> torch.Tensor:
    """Distribusi keluaran EKSAK satu posisi: q·min(1, p/q) + (1 − β)·(p − q)₊ / Σ(p − q)₊, dengan β = Σ min(p, q).
    Hasilnya sama dengan p (bukti di halaman M26 #s-speculative)."""
    p = torch.as_tensor(p, dtype=torch.float64)
    q = torch.as_tensor(q, dtype=torch.float64)
    terima = torch.where(q > 0, q * torch.clamp(p / torch.where(q > 0, q, torch.ones_like(q)), max=1.0), torch.zeros_like(q))
    sisa = torch.clamp(p - q, min=0.0)
    beta = torch.minimum(p, q).sum()
    if float(sisa.sum()) == 0.0:
        return terima
    return terima + (1 - beta) * sisa / sisa.sum()


@torch.no_grad()
def speculative_generate(target, draft_q: Callable[[int], np.ndarray], idx, k: int = 4, temperature: float = 1.0,
                         rng=None, max_new_tokens: int = 60, greedy: bool = False) -> tuple[list[int], dict]:
    """Speculative decoding dengan draft q(x | token sebelumnya) dan target GPT ber-KV cache.

    draft_q(prev) → array peluang (V,) untuk token berikutnya (mis. tabel bigram). greedy=True: draft = argmax q, terima
    bila argmax target = token draft (tanpa RNG). Sampling: urutan RNG normatif R26 §7.5 — k uniform untuk draft, satu
    uniform per token draft yang dievaluasi, satu uniform untuk pengganti dari (p − q)₊ atau token bonus.
    Verifikasi = SATU forward target atas k token draft (logit (1, k, V)); cache dimundurkan ke token terakhir yang diterima.
    Kembali: (ids, {"alpha": diterima/dievaluasi, "tokens_per_verify": token/forward target, "calls", "accepted", "evaluated"}).
    """
    if not greedy and rng is None:
        raise ValueError("mode sampling butuh rng (llm_mini.rng.Rng)")
    ids = [int(t) for t in (idx[0].tolist() if isinstance(idx, torch.Tensor) else idx)]
    n0 = len(ids)
    target.eval()
    cache = target.new_cache(1)
    lg, _ = target(torch.tensor([ids], dtype=torch.long), cache=cache)
    z = lg[0, -1].to(torch.float64)
    produced = calls = acc = evald = 0
    while produced < max_new_tokens and cache["pos"] + k + 1 < target.config.block_size:
        base = cache["pos"]
        d, qs, prev = [], [], ids[-1]
        for _ in range(k):
            q = np.asarray(draft_q(prev), dtype=np.float64)
            x = int(np.argmax(q)) if greedy else pick(q, rng.uniform())
            d.append(x)
            qs.append(q)
            prev = x
        lgk, _ = target(torch.tensor([d], dtype=torch.long), cache=cache)      # satu forward paralel atas k token
        zs = [z] + [lgk[0, j].to(torch.float64) for j in range(k)]
        calls += 1
        n_ok, y = 0, None
        for j, x in enumerate(d):
            evald += 1
            if greedy:
                a = _argmax_first(zs[j])
                if a == x:
                    n_ok += 1
                    continue
                y = a
                break
            pt = process_logits(zs[j], [], temperature=temperature).numpy()
            if rng.uniform() < min(1.0, pt[x] / max(qs[j][x], 1e-300)):
                n_ok += 1
                continue
            rr = np.maximum(pt - qs[j], 0.0)
            y = pick(rr / rr.sum(), rng.uniform())
            break
        if y is None:                                                           # semua diterima: token bonus
            y = _argmax_first(zs[k]) if greedy else pick(process_logits(zs[k], [], temperature=temperature), rng.uniform())
        acc += n_ok
        new = d[:n_ok] + [y]
        ids.extend(new)
        produced += len(new)
        cache["pos"] = base + n_ok                                              # buang K/V token draft yang ditolak
        lg, _ = target(torch.tensor([[y]], dtype=torch.long), cache=cache)
        z = lg[0, -1].to(torch.float64)
    stats = {"alpha": acc / max(evald, 1), "tokens_per_verify": produced / max(calls, 1), "calls": calls, "accepted": acc,
             "evaluated": evald, "produced": produced}
    return ids, stats
