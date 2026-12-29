"""M36 · Gambar menjadi token diskret (tokenizer gambar mainan).

[dijalankan] CPU, < 1 detik. Tidak ada training neural: codebook dibuat dengan k-means
(hitungan non-neural, diizinkan CURRICULUM §5).

Alur (sama dengan lab-vq-gambar di halaman M36):
  gambar sintetis 32x32 -> potong menjadi patch p x p -> codebook K entri lewat k-means
  -> tiap patch diganti INDEKS entri terdekat (token diskret) -> rekonstruksi = entri codebook.

Pemakaian:
  python vq_gambar_mainan.py                 # p = 4, K = 16
  python vq_gambar_mainan.py --p 2 --K 64
  python vq_gambar_mainan.py --semua         # tabel 8 konfigurasi (vektor uji riset R36 §7.2)

RNG: llm_mini.rng.Rng (mulberry32), replika bit-per-bit IMG.rng di browser, sehingga gambar,
token, dan MSE di sini identik dengan readout lab.
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "project"))
from llm_mini.rng import Rng  # noqa: E402


def gambar_sintetis(H: int = 32, W: int = 32, seed: int = 36, amp: float = 0.06) -> np.ndarray:
    """Rumah di bukit + matahari. Aturan warna berurutan (yang belakangan menimpa),
    lalu tekstur: 3 bilangan uniform per piksel, urutan y -> x -> kanal. Nilai di [0, 1]."""
    img = np.zeros((H, W, 3))
    r = Rng(seed)
    for y in range(H):
        for x in range(W):
            t = y / (H - 1); u = x / (W - 1)
            c = (0.35 + 0.25 * t, 0.55 + 0.20 * t - 0.10 * u, 0.95 - 0.15 * t)   # langit
            if (x - 23) ** 2 + (y - 8) ** 2 <= 25:            c = (1.00, 0.85, 0.25)  # matahari
            if y >= 22 + abs(x - 16) // 8:                    c = (0.30, 0.62, 0.28)  # bukit
            if 10 <= y <= 14 and abs(2 * x - 19) <= 2 * y - 19: c = (0.45, 0.20, 0.18)  # atap
            if 6 <= x <= 13 and 15 <= y <= 23:                c = (0.80, 0.35, 0.30)  # dinding
            if 9 <= x <= 10 and 19 <= y <= 23:                c = (0.35, 0.22, 0.15)  # pintu
            for ch in range(3):
                img[y, x, ch] = min(1.0, max(0.0, c[ch] + amp * (r.uniform() - 0.5)))
    return img


def patches(img: np.ndarray, p: int) -> np.ndarray:
    """(H, W, 3) -> (N, 3p^2): patch dalam urutan raster blok, isi tiap patch diratakan (y, x, kanal)."""
    H, W, _ = img.shape
    return np.array([img[by * p:(by + 1) * p, bx * p:(bx + 1) * p, :].reshape(-1)
                     for by in range(H // p) for bx in range(W // p)])


def unpatch(P: np.ndarray, H: int, W: int, p: int) -> np.ndarray:
    """Kebalikan patches(): (N, 3p^2) -> (H, W, 3)."""
    img = np.zeros((H, W, 3)); i = 0
    for by in range(H // p):
        for bx in range(W // p):
            img[by * p:(by + 1) * p, bx * p:(bx + 1) * p, :] = P[i].reshape(p, p, 3); i += 1
    return img


def kmeans_det(X: np.ndarray, K: int, iters: int = 50):
    """k-means deterministik. Init farthest-first dari patch 0 (seri -> indeks terkecil), lalu Lloyd.
    Seri penugasan -> centroid berindeks terkecil; klaster kosong -> centroid lama.
    Return (codebook (K, 3p^2), token (N,), iterasi_sampai_stabil)."""
    C = [X[0].copy()]
    d2 = ((X - C[0]) ** 2).sum(1)
    while len(C) < K:
        j = int(np.argmax(d2))                     # titik terjauh dari semua entri yang sudah ada
        C.append(X[j].copy())
        d2 = np.minimum(d2, ((X - X[j]) ** 2).sum(1))
    C = np.array(C); assign = None
    for it in range(1, iters + 1):
        a = ((X[:, None, :] - C[None, :, :]) ** 2).sum(2).argmin(1)   # kuantisasi: entri terdekat
        if assign is not None and np.array_equal(a, assign):
            return C, a, it - 1
        assign = a
        for k in range(K):                          # langkah update: rata-rata anggota klaster
            if (a == k).any():
                C[k] = X[a == k].mean(0)
    return C, assign, iters


def bit_gambar(N: int, K: int) -> float:
    """Bit indeks per gambar: N token x log2 K bit."""
    return N * math.log2(K)


def jalankan(img: np.ndarray, p: int, K: int) -> dict:
    X = patches(img, p)
    N = len(X)
    if K > N:
        raise ValueError(f"K = {K} > N = {N}: codebook lebih besar dari jumlah patch")
    C, a, it = kmeans_det(X, K)
    rek = unpatch(C[a], *img.shape[:2], p)
    mse = float(((rek - img) ** 2).mean())          # rata-rata atas 32*32*3 = 3.072 nilai
    psnr = 10 * math.log10(1 / mse) if mse > 0 else float("inf")
    return dict(p=p, K=K, N=N, it=it, kode=len(set(a.tolist())), mse=mse, psnr=psnr,
                bit=bit_gambar(N, K), angka=K * 3 * p * p, token=a)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--p", type=int, default=4, help="ukuran patch (2, 4, 8)")
    ap.add_argument("--K", type=int, default=16, help="ukuran codebook")
    ap.add_argument("--seed", type=int, default=36)
    ap.add_argument("--semua", action="store_true", help="cetak tabel 8 konfigurasi")
    a = ap.parse_args()

    img = gambar_sintetis(seed=a.seed)
    raw = img.size * 8
    print(f"gambar 32x32x3, bit mentah (8 bit per nilai): {raw}")
    print("piksel (0,0):", np.round(img[0, 0], 6).tolist(), " rata-rata kanal:", np.round(img.mean((0, 1)), 6).tolist())
    if a.semua:
        print(f"{'p':>2} {'K':>3} {'token':>5} {'iter':>4} {'kode':>4} {'MSE':>12} {'PSNR(dB)':>9} {'bit/gambar':>10} {'rasio':>6} {'angka di codebook':>17}")
        for p, K in [(4, 4), (4, 8), (4, 16), (4, 32), (2, 16), (2, 64), (8, 8), (8, 16)]:
            r = jalankan(img, p, K)
            ps = "inf" if math.isinf(r["psnr"]) else f"{r['psnr']:.4f}"
            print(f"{p:>2} {K:>3} {r['N']:>5} {r['it']:>4} {r['kode']:>4} {r['mse']:>12.6g} {ps:>9} {r['bit']:>10.0f} {raw / r['bit']:>6.1f} {r['angka']:>17}")
        return
    r = jalankan(img, a.p, a.K)
    ps = "inf" if math.isinf(r["psnr"]) else f"{r['psnr']:.4f}"
    print(f"p = {r['p']}, K = {r['K']}: N = {r['N']} token, iterasi Lloyd = {r['it']}, kode terpakai = {r['kode']}")
    print(f"MSE = {r['mse']:.6g}, PSNR = {ps} dB, bit/token = {math.log2(r['K']):g}, "
          f"bit/gambar = {r['bit']:.0f}, rasio = {raw / r['bit']:.1f}x")
    print("16 token pertama (urutan raster):", r["token"][:16].tolist())


if __name__ == "__main__":
    main()
