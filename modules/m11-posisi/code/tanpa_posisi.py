"""M11 · Attention tanpa posisi memperlakukan kalimat sebagai kantong kata.

Tingkat verifikasi: [dijalankan] — numpy saja, < 1 detik. Sama persis dengan lab-tanpa-posisi di halaman.
Embedding 4 dimensi buatan (ilustratif) dan W_Q = W_K = W_V = I supaya bisa diikuti dengan tangan.
Jalankan dari folder modules/m11-posisi/:  python code/tanpa_posisi.py
"""
import numpy as np

E = {"anjing": [1, 0, 1, 0], "menggigit": [0, 1, 0, 1], "orang": [1, 1, 0, 0]}


def pe_sin(n: int, d: int = 4, base: float = 1e4) -> np.ndarray:
    w = base ** (-np.arange(0, d, 2) / d)
    ang = np.outer(np.arange(n), w)
    pe = np.empty((n, d))
    pe[:, 0::2], pe[:, 1::2] = np.sin(ang), np.cos(ang)
    return pe


def rope(x: np.ndarray, pos: int, base: float = 1e4) -> np.ndarray:
    """Putar pasangan (2i, 2i+1) sebesar pos·θ_i (konvensi pasangan bertetangga, seperti model 260K)."""
    d = len(x)
    th = base ** (-np.arange(0, d, 2) / d)
    c, s = np.cos(pos * th), np.sin(pos * th)
    out = np.empty(d)
    out[0::2] = x[0::2] * c - x[1::2] * s
    out[1::2] = x[0::2] * s + x[1::2] * c
    return out


def attn(tokens, posisi="tidak ada", causal=False):
    X = np.array([E[t] for t in tokens], dtype=float)
    n, d = X.shape
    if posisi == "sinusoidal":
        X = X + pe_sin(n)                          # posisi DITAMBAHKAN ke input (dan ikut ke V)
    if posisi == "rope":
        R = np.array([rope(X[i], i) for i in range(n)])
        S = R @ R.T / np.sqrt(d)                   # hanya Q dan K yang diputar; V = X apa adanya
    else:
        S = X @ X.T / np.sqrt(d)
    if causal:
        S = np.where(np.tril(np.ones((n, n))) > 0, S, -np.inf)
    A = np.exp(S - S.max(1, keepdims=True))
    A /= A.sum(1, keepdims=True)
    return A, A @ X


def main() -> None:
    np.set_printoptions(precision=5, suppress=True)
    s1, s2 = ["anjing", "menggigit", "orang"], ["orang", "menggigit", "anjing"]
    for posisi, causal in [("tidak ada", False), ("sinusoidal", False), ("rope", False), ("tidak ada", True)]:
        A1, Y1 = attn(s1, posisi, causal)
        A2, Y2 = attn(s2, posisi, causal)
        g1, g2 = Y1[1], Y2[1]                      # "menggigit" ada di posisi 1 pada kedua kalimat
        print(f"--- posisi = {posisi}, causal = {causal}")
        print("  Y kalimat 1 (anjing, menggigit, orang):\n", Y1)
        print("  'menggigit' kalimat 1:", g1, "| kalimat 2:", g2)
        print("  selisih maks 'menggigit':", float(np.abs(g1 - g2).max()),
              "| selisih maks rata-rata Y:", float(np.abs(Y1.mean(0) - Y2.mean(0)).max()))
    A1, _ = attn(s1, "tidak ada", True)
    print("A causal kalimat 1, baris 2 (menggigit):", A1[1])


if __name__ == "__main__":
    main()
