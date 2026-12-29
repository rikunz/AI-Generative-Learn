"""flash_blok.py — softmax daring per blok (inti FlashAttention) = softmax biasa (M17, bagian FlashAttention).

Tingkat verifikasi: [dijalankan]. Hitungan numpy + panggilan SDPA PyTorch di CPU; tanpa training, < 30 detik.
Ini versi pendidikan: urutan hitung FlashAttention-2 (blok baris di luar) ditulis dengan numpy. Kernel aslinya
ditulis untuk GPU (CUDA, CuTe-DSL); di sini yang dibuktikan hanya bahwa urutan hitung per blok memberi hasil yang sama.

Jalankan dari folder modul (modules/m17-efisiensi-attention/):
    ..\\..\\.work\\venv\\Scripts\\python.exe code\\flash_blok.py
    ..\\..\\.work\\venv\\Scripts\\python.exe code\\flash_blok.py --T 8 --d 4 --Br 4 --Bc 4 --seed 1 --causal
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "project"))
from llm_mini.rng import Rng          # noqa: E402  (RNG identik bit demi bit dengan IMG.rng di lab)


def contoh_dua_blok():
    """Satu baris skor [1, 3, 2, 5] dipecah [1, 3] | [2, 5]; value 2 dimensi."""
    s = np.array([1.0, 3.0, 2.0, 5.0]); V = np.array([[1, 0], [0, 1], [1, 1], [2, 0]], float)
    m, l, o = -np.inf, 0.0, np.zeros(2)
    print("== 1. Softmax daring, satu baris, dua blok ==")
    for a, b in ((0, 2), (2, 4)):
        sb, vb = s[a:b], V[a:b]
        m_baru = max(m, sb.max())
        alpha = math.exp(m - m_baru) if np.isfinite(m) else 0.0  # koreksi statistik lama ke maksimum baru
        p = np.exp(sb - m_baru)
        l = alpha * l + p.sum()
        o = alpha * o + p @ vb
        m = m_baru
        print(f"blok {s[a:b].tolist()}: m = {m:g}, alpha = {alpha:.6f}, e^(s-m) = {np.round(p, 6).tolist()},"
              f" l = {l:.6f}, o = {np.round(o, 6).tolist()}")
    p_full = np.exp(s - s.max()); p_full /= p_full.sum()
    print("keluaran daring o / l   :", np.round(o / l, 6).tolist())
    print("softmax penuh           :", np.round(p_full, 6).tolist(), "-> p @ V =", np.round(p_full @ V, 6).tolist())


def naif(Q, K, V, causal):
    """Attention standar: matriks skor T x T penuh ditulis, softmax per baris, lalu kali V."""
    S = Q @ K.T / np.sqrt(Q.shape[1])
    if causal:
        S = np.where(np.tril(np.ones_like(S)) > 0, S, -np.inf)
    P = np.exp(S - S.max(1, keepdims=True)); P /= P.sum(1, keepdims=True)
    return P @ V


def flash(Q, K, V, Br, Bc, causal):
    """Gaya FlashAttention-2: tiap blok baris Q_i menyapu blok kolom K_j, V_j dengan statistik m dan l per baris."""
    T, d = Q.shape; O = np.zeros_like(Q); dihitung = dilewati = 0
    for i0 in range(0, T, Br):
        q = Q[i0:i0 + Br]; br = q.shape[0]
        m = np.full(br, -np.inf, dtype=Q.dtype); l = np.zeros(br, Q.dtype); acc = np.zeros((br, d), Q.dtype)
        for j0 in range(0, T, Bc):
            if causal and j0 > i0 + br - 1:                       # blok seluruhnya di kanan diagonal: lewati
                dilewati += 1; continue
            S = q @ K[j0:j0 + Bc].T / np.sqrt(d).astype(Q.dtype)  # ubin Br x Bc: hanya ini yang "ada di SRAM"
            if causal:
                ii = np.arange(i0, i0 + br)[:, None]; jj = np.arange(j0, j0 + S.shape[1])[None, :]
                S = np.where(jj <= ii, S, -np.inf)
            m_baru = np.maximum(m, S.max(1))
            alpha = np.where(np.isfinite(m), np.exp(m - m_baru), 0.0).astype(Q.dtype)
            P = np.exp(S - m_baru[:, None])
            l = alpha * l + P.sum(1); acc = alpha[:, None] * acc + P @ V[j0:j0 + Bc]; m = m_baru
            dihitung += 1
        O[i0:i0 + Br] = acc / l[:, None]                          # normalisasi sekali di akhir blok baris
    return O, dihitung, dilewati


def buat(seed, T, d):
    r = Rng(seed)                                                  # Q dulu, lalu K, lalu V, baris demi baris
    return r.randn((T, d)), r.randn((T, d)), r.randn((T, d))


def vektor_uji(kasus):
    print("\n== 2. Flash per blok vs naif (Q, K, V dari Rng(seed)) ==")
    for seed, T, d, Br, Bc, causal in kasus:
        Q, K, V = buat(seed, T, d)
        On = naif(Q, K, V, causal); Of, nb, sk = flash(Q, K, V, Br, Bc, causal)
        Of32, _, _ = flash(Q.astype(np.float32), K.astype(np.float32), V.astype(np.float32), Br, Bc, causal)
        mem_flash = Br * Bc + 2 * Br                               # ubin skor + statistik m dan l (di luar Q, K, V, O)
        print(f"seed {seed}, T {T}, d {d}, Br {Br}, Bc {Bc}, causal {causal}: Q[0][0] = {Q[0, 0]:.6f}")
        print(f"   O baris 0     = {np.round(On[0], 6).tolist()}")
        print(f"   O baris akhir = {np.round(On[-1], 6).tolist()}")
        print(f"   max|naif - flash| float64 = {np.abs(On - Of).max():.2e}, float32 = {np.abs(On - Of32).max():.2e};"
              f" memori kerja naif {T * T} sel vs flash {mem_flash}; blok dihitung {nb}, dilewati {sk}")


def sdpa_cpu():
    import torch
    import torch.nn.attention as A
    import torch.nn.functional as F
    from torch.nn.attention import SDPBackend, sdpa_kernel
    torch.set_num_threads(4); torch.manual_seed(0)
    print("\n== 3. Backend SDPA di PyTorch", torch.__version__, "(CPU, 4 thread) ==")
    q, k, v = (torch.randn(1, 8, 64, 64) for _ in range(3))
    ref = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    for nama in ("MATH", "FLASH_ATTENTION", "EFFICIENT_ATTENTION", "CUDNN_ATTENTION", "OVERRIDEABLE"):
        try:
            with sdpa_kernel(getattr(SDPBackend, nama)):
                y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            print(f"{nama:<20} jalan, max|selisih vs default| = {(y - ref).abs().max().item():.1e}")
        except RuntimeError as e:
            print(f"{nama:<20} gagal: {str(e).splitlines()[0][:70]}")
    T = 2048
    q, k, v = (torch.randn(1, 8, T, 64) for _ in range(3))
    hasil = {}
    for nama in ("MATH", "FLASH_ATTENTION"):
        with sdpa_kernel(getattr(SDPBackend, nama)):
            F.scaled_dot_product_attention(q, k, v, is_causal=True)          # pemanasan
            ts = []
            for _ in range(5):
                t0 = time.perf_counter(); y = F.scaled_dot_product_attention(q, k, v, is_causal=True); ts.append(time.perf_counter() - t0)
        hasil[nama] = (sorted(ts)[2] * 1000, y)
    print(f"T = {T}, d = 64, 8 head, causal, median 5 panggilan: MATH {hasil['MATH'][0]:.1f} ms,"
          f" FLASH_ATTENTION {hasil['FLASH_ATTENTION'][0]:.1f} ms;"
          f" max|selisih| = {(hasil['MATH'][1] - hasil['FLASH_ATTENTION'][1]).abs().max().item():.1e}")
    if hasattr(A, "list_flash_attention_impls"):
        print("torch.nn.attention.list_flash_attention_impls() =", A.list_flash_attention_impls())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int); ap.add_argument("--T", type=int, default=8); ap.add_argument("--d", type=int, default=4)
    ap.add_argument("--Br", type=int, default=4); ap.add_argument("--Bc", type=int, default=4)
    ap.add_argument("--causal", action="store_true"); ap.add_argument("--tanpa-sdpa", action="store_true")
    a = ap.parse_args()
    contoh_dua_blok()
    if a.seed is not None:
        vektor_uji([(a.seed, a.T, a.d, a.Br, a.Bc, a.causal)])
    else:
        vektor_uji([(1, 8, 4, 4, 4, False), (1, 8, 4, 2, 2, False), (7, 8, 4, 3, 3, True), (42, 12, 4, 4, 4, True),
                    (42, 12, 4, 12, 12, True), (2026, 16, 8, 4, 8, False)])
    if not a.tanpa_sdpa:
        sdpa_cpu()


if __name__ == "__main__":
    main()
