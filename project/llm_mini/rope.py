r"""Rotary position embedding (RoPE) untuk llm_mini.

Pemilik: M11 Informasi posisi & RoPE (modules/m11-posisi/) · rancangan: research/R11-posisi.md §11.3;
konvensi dikunci FOUNDATION-SPEC §3.4. Antarmuka publik (nama dan signature) berasal dari stub orchestrator
Fase 0B dan tidak diubah, karena dipakai M13 (preset Llama), M17 (KV cache), dan M38/M39.

Tingkat verifikasi: [dijalankan]. Fungsi murni tanpa training. Uji: modules/m11-posisi/code/uji_rope_proyek.py
(paritas dengan transformers 5.27.1 untuk kedua style, sifat relatif, norma, dan frekuensi linear/dynamic/yarn/llama3
terhadap ROPE_INIT_FUNCTIONS). Dependensi: hanya torch.

KONVENSI KURSUS: style="pairs" (pasangan bertetangga 2i dan 2i+1, seperti llama2.c run.c) adalah default, karena
hanya konvensi ini yang membuat bobot stories260K benar di Python dan di JavaScript (LM). Style "half" (pasangan i dan
i + rot_dim/2, rotate_half gaya Hugging Face/GPT-NeoX) tersedia untuk membandingkan dan untuk memuat bobot HF.
Kedua style setara bila baris W_q dan W_k dipermutasi (genap → separuh pertama, ganjil → separuh kedua); mencampur
keduanya tanpa permutasi tidak memicu error, hanya skor attention yang salah.

Tabel cos/sin berbentuk (seq_len, rot_dim // 2) dan dipakai kedua style. Sudut m·θ_i dihitung dalam float32 seperti
LlamaRotaryEmbedding di transformers; jangan pernah menghitungnya dalam bfloat16.

Contoh:
    >>> cos, sin = build_rope_cache(seq_len=16, head_dim=8)          # θ = 1; 0,1; 0,01; 0,001 (model 260K)
    >>> q = torch.randn(1, 2, 16, 8)                                 # (B, H, T, head_dim)
    >>> q_rot = apply_rope(q, cos, sin)                              # norma tiap pasangan tidak berubah
"""
from __future__ import annotations

import math

import torch

__all__ = ["rope_inv_freq", "build_rope_cache", "apply_rope", "RotaryEmbedding"]

_TIPE = ("default", "linear", "dynamic", "yarn", "llama3")


def _rot_dim(head_dim: int, partial_rotary_factor: float) -> int:
    """Jumlah dimensi yang diputar: int(head_dim * partial_rotary_factor), harus genap dan ≥ 2 (sama dengan transformers)."""
    rot = int(head_dim * partial_rotary_factor)
    if rot < 2 or rot % 2:
        raise ValueError(f"rot_dim = int({head_dim} * {partial_rotary_factor}) = {rot}; harus genap dan >= 2")
    return rot


def _tipe(scaling: dict | None) -> str:
    """Nama tipe skala; kunci lama "type" diterima seperti standardize_rope_params di transformers."""
    if not scaling:
        return "default"
    t = scaling.get("rope_type", scaling.get("type", "default"))
    if t not in _TIPE:
        raise ValueError(f"rope_type {t!r} tidak didukung llm_mini (didukung: {', '.join(_TIPE)})")
    return t


def _attention_factor(scaling: dict | None) -> float:
    """Faktor pengali cos/sin. Hanya YaRN yang memakainya: sqrt(1/t) = 0,1·ln(s) + 1 (Peng dkk. 2023, pers. 22),
    atau attention_factor eksplisit, atau rasio mscale/mscale_all_dim gaya DeepSeek (logika _compute_yarn_parameters)."""
    if _tipe(scaling) != "yarn":
        return 1.0
    if scaling.get("attention_factor") is not None:
        return float(scaling["attention_factor"])
    s = float(scaling["factor"])

    def ms(scale: float, m: float = 1.0) -> float:
        return 1.0 if scale <= 1 else 0.1 * m * math.log(scale) + 1.0

    m, m_all = scaling.get("mscale"), scaling.get("mscale_all_dim")
    if m and m_all:
        return float(ms(s, m) / ms(s, m_all))
    return ms(s)


def _yarn_inv_freq(expo: torch.Tensor, rot: int, base: float, scaling: dict) -> torch.Tensor:
    """NTK-by-parts versi kode (ramp linear terhadap INDEKS pasangan, bukan terhadap r = L/λ seperti paper).
    beta_fast (bawaan 32) = β paper: pasangan yang berputar lebih dari β kali tidak disentuh;
    beta_slow (bawaan 1) = α paper: pasangan yang berputar kurang dari α kali diinterpolasi penuh (θ/s)."""
    s = float(scaling["factor"])
    pos_freqs = base ** expo                         # urutan hitung persis _compute_yarn_parameters
    inv, inv_interp = 1.0 / pos_freqs, 1.0 / (s * pos_freqs)
    L = float(scaling["original_max_position_embeddings"])
    beta_fast = scaling.get("beta_fast") or 32
    beta_slow = scaling.get("beta_slow") or 1

    def corr_dim(n_rot: float) -> float:            # invers dari r(d) = L / λ_d
        return (rot * math.log(L / (n_rot * 2 * math.pi))) / (2 * math.log(base))

    low, high = corr_dim(beta_fast), corr_dim(beta_slow)
    if scaling.get("truncate", True):
        low, high = math.floor(low), math.ceil(high)
    low, high = max(low, 0), min(high, rot - 1)
    if low == high:
        high += 0.001                                # cegah pembagian nol (linear_ramp_factor)
    ramp = ((torch.arange(rot // 2, dtype=torch.float32) - low) / (high - low)).clamp(0, 1)
    gamma = 1 - ramp                                 # 1 = biarkan (ekstrapolasi), 0 = interpolasi penuh
    return inv_interp * (1 - gamma) + inv * gamma


def _llama3_inv_freq(inv: torch.Tensor, scaling: dict) -> torch.Tensor:
    """Tiga zona Llama 3.1: λ < L/high_freq_factor tetap; λ > L/low_freq_factor dibagi factor; di antaranya dihaluskan."""
    f = float(scaling["factor"])
    lo, hi = float(scaling.get("low_freq_factor", 1.0)), float(scaling.get("high_freq_factor", 4.0))
    L = float(scaling["original_max_position_embeddings"])
    wavelen = 2 * math.pi / inv
    out = torch.where(wavelen > L / lo, inv / f, inv)
    smooth = (L / wavelen - lo) / (hi - lo)
    smoothed = (1 - smooth) * out / f + smooth * out
    medium = ~(wavelen < L / hi) & ~(wavelen > L / lo)
    return torch.where(medium, smoothed, out)


def rope_inv_freq(head_dim: int, base: float = 10000.0, partial_rotary_factor: float = 1.0,
                  scaling: dict | None = None) -> torch.Tensor:
    """(rot_dim // 2,) frekuensi θ_i = base^(−2i/rot_dim), float32. scaling meniru kunci rope_parameters transformers
    ({"rope_type": "linear"|"dynamic"|"yarn"|"llama3", "factor": …, "original_max_position_embeddings": …}).

    - "linear" (position interpolation, Chen dkk. 2023): θ_i / factor.
    - "dynamic" (Dynamic NTK): base' = base·((factor·seq_len/L) − (factor − 1))^(rot/(rot−2)) dengan
      L = original_max_position_embeddings dan seq_len = scaling["seq_len"] (diisi build_rope_cache); tanpa seq_len,
      atau seq_len ≤ L, frekuensi tidak berubah.
    - "yarn": NTK-by-parts versi kode (lihat _yarn_inv_freq); suhu diterapkan di build_rope_cache.
    - "llama3": tiga zona (low_freq_factor 1, high_freq_factor 4 bila tidak diisi).
    """
    rot = _rot_dim(head_dim, partial_rotary_factor)
    expo = torch.arange(0, rot, 2, dtype=torch.int64).to(torch.float32) / rot   # urutan hitung sama dengan transformers
    inv = 1.0 / (base ** expo)
    t = _tipe(scaling)
    if t == "default":
        return inv
    if t == "linear":
        return inv / float(scaling["factor"])
    if t == "dynamic":
        f, L = float(scaling["factor"]), int(scaling["original_max_position_embeddings"])
        seq_len = max(int(scaling.get("seq_len") or L), L)
        base2 = base * ((f * seq_len / L) - (f - 1)) ** (rot / (rot - 2))
        return 1.0 / (base2 ** expo)
    if t == "yarn":
        return _yarn_inv_freq(expo, rot, base, scaling)
    return _llama3_inv_freq(inv, scaling)


def build_rope_cache(seq_len: int, head_dim: int, base: float = 10000.0, partial_rotary_factor: float = 1.0,
                     scaling: dict | None = None, device=None) -> tuple[torch.Tensor, torch.Tensor]:
    """(cos, sin), masing-masing (seq_len, rot_dim // 2), dihitung dalam float32.
    Baris m kolom i berisi cos(m·θ_i) dan sin(m·θ_i). Untuk YaRN keduanya sudah dikalikan faktor suhu
    0,1·ln(s) + 1, sehingga q dan k sama-sama terskala dan logit terkalikan kuadratnya (seperti transformers)."""
    sc = dict(scaling) if scaling else None
    if sc is not None and _tipe(sc) == "dynamic":
        sc.setdefault("seq_len", seq_len)
    inv = rope_inv_freq(head_dim, base, partial_rotary_factor, sc).to(device=device)
    pos = torch.arange(seq_len, device=device, dtype=torch.float32)
    ang = torch.outer(pos, inv)                      # (seq_len, rot_dim // 2): sudut m·θ_i, float32
    af = _attention_factor(sc)
    return torch.cos(ang) * af, torch.sin(ang) * af


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, positions: torch.Tensor | None = None,
               rot_dim: int | None = None, style: str = "pairs") -> torch.Tensor:
    """x: (B, H, T, head_dim). Memutar x[..., :rot_dim], meneruskan sisanya. positions (B, T) atau None (= arange(T)).
    style "pairs": (x[2i], x[2i+1]) diputar bersama; style "half": (x[i], x[i + rot_dim/2]).

    Dengan KV cache, positions = offset + arange(T_baru): key disimpan sesudah diputar dengan posisinya sendiri,
    jadi skor tetap hanya bergantung pada selisih posisi. Hanya query dan key yang diputar; value tidak."""
    half = cos.shape[-1]
    rot = 2 * half if rot_dim is None else int(rot_dim)
    if rot != 2 * half:
        raise ValueError(f"rot_dim {rot} tidak cocok dengan tabel cos/sin (rot_dim // 2 = {half})")
    if rot > x.shape[-1]:
        raise ValueError(f"rot_dim {rot} > head_dim {x.shape[-1]}")
    T = x.shape[-2]
    if positions is None:
        if T > cos.shape[0]:
            raise ValueError(f"T = {T} melebihi panjang tabel cos/sin ({cos.shape[0]}); bangun cache lebih panjang")
        c, s = cos[:T], sin[:T]                      # (T, half) → broadcast ke (..., T, half)
    else:
        c, s = cos[positions], sin[positions]        # (B, T, half) atau (T, half)
        if positions.dim() == 2 and x.dim() == 4:
            c, s = c.unsqueeze(1), s.unsqueeze(1)    # (B, 1, T, half): sama untuk semua head
    c, s = c.to(x.dtype), s.to(x.dtype)
    xr, xp = x[..., :rot], x[..., rot:]
    if style == "pairs":
        x1, x2 = xr[..., 0::2], xr[..., 1::2]
        out = torch.stack((x1 * c - x2 * s, x1 * s + x2 * c), dim=-1).flatten(-2)
    elif style == "half":
        x1, x2 = xr[..., :half], xr[..., half:]
        out = torch.cat((x1 * c - x2 * s, x2 * c + x1 * s), dim=-1)
    else:
        raise ValueError(f"style harus 'pairs' atau 'half', bukan {style!r}")
    return out if xp.shape[-1] == 0 else torch.cat((out, xp), dim=-1)


def _perm_pairs_to_half(rot_dim: int) -> torch.Tensor:
    """Indeks P sehingga x[..., P] memindahkan dimensi genap ke separuh pertama dan ganjil ke separuh kedua.
    Berlaku: apply_rope(x[..., P], style="half") == apply_rope(x, style="pairs")[..., P]. Untuk bobot: W_q[P, :]
    per head mengubah checkpoint konvensi pairs (Meta/llama2.c) menjadi konvensi half (transformers)."""
    return torch.cat((torch.arange(0, rot_dim, 2), torch.arange(1, rot_dim, 2)))


class RotaryEmbedding(torch.nn.Module):
    """Pembungkus: menyimpan cache cos/sin sebagai buffer dan memutar q, k sekaligus."""

    def __init__(self, head_dim: int, max_seq_len: int, base: float = 10000.0, partial_rotary_factor: float = 1.0,
                 scaling: dict | None = None, style: str = "pairs"):
        super().__init__()
        self.style = style
        cos, sin = build_rope_cache(max_seq_len, head_dim, base, partial_rotary_factor, scaling)
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)

    def forward(self, q: torch.Tensor, k: torch.Tensor, positions: torch.Tensor | None = None):
        return apply_rope(q, self.cos, self.sin, positions, style=self.style), apply_rope(k, self.cos, self.sin, positions, style=self.style)


if __name__ == "__main__":
    # Uji cepat bawaan (uji lengkap: modules/m11-posisi/code/uji_rope_proyek.py).
    torch.manual_seed(0)
    cos, sin = build_rope_cache(64, 8)
    print("θ head 8 (model 260K):", [round(v, 6) for v in rope_inv_freq(8).tolist()])
    q = torch.randn(1, 2, 64, 8, dtype=torch.float64)
    qr = apply_rope(q, cos.double(), sin.double())
    print("perubahan norma maks:", (qr.norm(dim=-1) - q.norm(dim=-1)).abs().max().item())
