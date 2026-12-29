"""M11 · Positional encoding sinusoidal: tabel PE, matriks geser M_k, dan kernel jarak.

Tingkat verifikasi: [dijalankan] — numpy saja, < 1 detik di CPU.
Rumus: Vaswani dkk. (2017) §3.5, PE(pos, 2i) = sin(pos / 10000^(2i/d)), PE(pos, 2i+1) = cos(pos / 10000^(2i/d)).
Jalankan dari folder modules/m11-posisi/:  python code/pe_sinusoidal.py
"""
import math

import numpy as np


def omegas(d: int, base: float = 10000.0) -> np.ndarray:
    """(d/2,) frekuensi ω_i = base^(−2i/d), i = 0 … d/2 − 1."""
    if d % 2:
        raise ValueError("d harus genap")
    return base ** (-np.arange(0, d, 2) / d)


def pe_table(L: int, d: int, base: float = 10000.0) -> np.ndarray:
    """(L, d) tabel PE; kolom genap sin, kolom ganjil cos (urutan komponen sin, cos per pasangan)."""
    ang = np.outer(np.arange(L), omegas(d, base))      # (L, d/2): sudut pos·ω_i
    pe = np.empty((L, d))
    pe[:, 0::2], pe[:, 1::2] = np.sin(ang), np.cos(ang)
    return pe


def shift_matrix(k: int, d: int, base: float = 10000.0) -> np.ndarray:
    """(d, d) matriks blok-diagonal M_k dengan PE(pos + k) = M_k @ PE(pos). Tidak bergantung pada pos."""
    M = np.zeros((d, d))
    for i, w in enumerate(omegas(d, base)):
        c, s = math.cos(k * w), math.sin(k * w)
        M[2 * i:2 * i + 2, 2 * i:2 * i + 2] = [[c, s], [-s, c]]
    return M


def kernel(delta: float, d: int, base: float = 10000.0) -> float:
    """PE(m)·PE(n) dengan delta = m − n, yaitu Σ_i cos(ω_i·delta). Nilai maksimum d/2 pada delta = 0."""
    return float(np.cos(delta * omegas(d, base)).sum())


def main() -> None:
    np.set_printoptions(precision=6, suppress=True, linewidth=120)
    T8 = pe_table(51, 8)
    print("ω, d = 8:", omegas(8))
    for p in (0, 1, 2, 5, 50):
        print(f"PE({p}), d = 8:".ljust(16), T8[p])
    # 50·ω_1 = 50·0,1 = 5 = 5·ω_0, jadi pasangan 1 di pos 50 sama dengan pasangan 0 di pos 5
    print("pasangan 1 di pos 50 = pasangan 0 di pos 5:", np.allclose(T8[50, 2:4], T8[5, 0:2]),
          "| pasangan 0 di pos 50 = pasangan 1 di pos 5:", np.allclose(T8[50, 0:2], T8[5, 2:4]))

    T16 = pe_table(300, 16)
    err = max(np.abs(shift_matrix(k, 16) @ T16[p] - T16[p + k]).max()
              for p in range(0, 200, 7) for k in [1, 3, 10, 77])
    print("galat maks PE(p+k) - M_k PE(p), d = 16:", err)

    lam = 2 * math.pi / omegas(512)
    print("panjang gelombang d = 512: i=0 %.4f | i=1 %.4f | i=128 %.4f | i=255 %.4f | batas 10000*2pi = %.2f"
          % (lam[0], lam[1], lam[128], lam[255], 10000 * 2 * math.pi))

    ks = [0, 1, 2, 4, 8, 16, 32, 64, 128]
    print("PE(0)·PE(k), d = 64:", " | ".join(f"{k}: {kernel(k, 64):.4f}" for k in ks))
    T64 = pe_table(200, 64)
    print("cek langsung PE(37)·PE(37+16) =", round(float(T64[37] @ T64[53]), 4), "= kernel(16)")
    print("simetris: PE(5)·PE(2) - PE(2)·PE(5) =", float(T64[5] @ T64[2] - T64[2] @ T64[5]))


if __name__ == "__main__":
    main()
