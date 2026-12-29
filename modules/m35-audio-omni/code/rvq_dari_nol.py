"""rvq_dari_nol.py — Residual Vector Quantization dari nol dengan k-means (M35).

Algoritma persis lab-rvq (dan VEC.kmeans/VEC.rvq di assets/js/lib/vec.js):
- data dari Rng kursus (mulberry32 + Box-Muller, replika IMG.rng di project/llm_mini/rng.py);
- init centroid = titik indeks floor(j*N/k); T = 20 iterasi Lloyd tetap;
- seri jarak -> indeks terkecil ('<' ketat); klaster kosong -> centroid lama;
- penjumlahan memakai loop naif berurutan supaya angka identik dengan JavaScript.

Jalankan dari folder modul:  ..\\..\\.work\\venv\\Scripts\\python.exe code\\rvq_dari_nol.py
Tingkat verifikasi: [dijalankan] (numpy, ±1-3 detik CPU).
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]           # root kursus (code -> m35 -> modules -> root)
sys.path.insert(0, str(ROOT / "project" / "llm_mini"))
from rng import Rng                                    # noqa: E402  (replika IMG.rng / VEC.rng)


def buat_data(seed=35, n=300, sigma=0.7, pusat=((-2.0, -1.0), (2.0, -1.0), (0.0, 2.0))):
    """Tiga awan Gauss 2D; pusat bergiliran i % 3; dua panggilan normal() berurutan: x lalu y."""
    r = Rng(seed)
    X = np.zeros((n, 2))
    for i in range(n):
        cx, cy = pusat[i % len(pusat)]
        X[i, 0] = cx + sigma * r.normal()
        X[i, 1] = cy + sigma * r.normal()
    return X


def kmeans(X, k, iters=20):
    n = len(X)
    C = np.array([X[(j * n) // k] for j in range(k)], dtype=np.float64)
    idx = np.zeros(n, dtype=int)
    for _ in range(iters):
        for i in range(n):                              # penugasan: jarak kuadrat terkecil, seri -> indeks kecil
            best, bd = 0, math.inf
            for j in range(k):
                d = (X[i, 0] - C[j, 0]) ** 2 + (X[i, 1] - C[j, 1]) ** 2
                if d < bd:
                    best, bd = j, d
            idx[i] = best
        for j in range(k):                              # update: rata-rata anggota, dijumlah urut indeks
            sx = sy = 0.0
            c = 0
            for i in range(n):
                if idx[i] == j:
                    sx += X[i, 0]
                    sy += X[i, 1]
                    c += 1
            if c > 0:
                C[j, 0] = sx / c
                C[j, 1] = sy / c
    return C, idx


def mse(R):
    """Rata-rata ||r||^2 per vektor (loop naif, sama dengan JavaScript)."""
    s = 0.0
    for i in range(len(R)):
        s += R[i, 0] ** 2 + R[i, 1] ** 2
    return s / len(R)


def rvq(X, k, tahap, iters=20):
    R = X.copy()
    hasil = []
    for s in range(1, tahap + 1):
        C, idx = kmeans(R, k, iters)                    # codebook tahap s dilatih pada RESIDUAL
        R = R - C[idx]                                  # sisa kesalahan diteruskan ke tahap berikutnya
        hasil.append(dict(tahap=s, bit=s * math.log2(k), mse=mse(R), codebook=C.copy(), idx=idx.copy()))
    return hasil


def fmt(c):
    return [[round(float(v), 6) + 0.0 for v in row] for row in c]


if __name__ == "__main__":
    X8 = np.array([[0, 0], [1, 0], [0, 1], [1, 1], [4, 4], [5, 4], [4, 5], [5, 5]], dtype=float)
    print("== Data kecil 8 titik, k=2, 3 tahap ==")
    print("MSE tahap 0 (rekonstruksi nol):", mse(X8))
    for h in rvq(X8, 2, 3):
        print(f"tahap {h['tahap']}: codebook={fmt(h['codebook'])} idx={h['idx'].tolist()} mse={h['mse']:.6f}")
    X = buat_data()
    print("== Data lab: 5 titik pertama ==", [[round(float(v), 9) for v in X[i]] for i in range(5)])
    mu = X.mean(axis=0)
    print(f"MSE tahap 0: {mse(X):.6f} | varians total di sekitar rata-rata: {mse(X - mu):.6f}")
    for k in (2, 4, 8, 16):
        print(f"k={k:2d}: " + "  ".join(f"s{h['tahap']}={h['mse']:.6f}" for h in rvq(X, k, 6)))
    h4 = rvq(X, 4, 3)
    print("k=4 tahap 1 codebook:", fmt(h4[0]["codebook"]))
    print("k=4 tahap 2 codebook:", fmt(h4[1]["codebook"]))
    print("k=4 idx 5 titik pertama per tahap:", [h["idx"][:5].tolist() for h in h4])
    print(f"tahap 1 menghapus {100 * (1 - h4[0]['mse'] / mse(X)):.1f}% error (k=4)")
    for bit, kv in ((4, 16), (6, 64)):
        C, idx = kmeans(X, kv)
        r = rvq(X, 4, bit // 2)[-1]["mse"]
        print(f"VQ penuh {kv:3d} centroid ({bit} bit): mse={mse(X - C[idx]):.6f}  vs RVQ {bit // 2}x4: mse={r:.6f}  "
              f"| entri codebook {kv} vs {4 * (bit // 2)}")
