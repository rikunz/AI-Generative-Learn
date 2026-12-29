"""Embedding tanpa neural network: co-occurrence → PPMI → SVD.  [dijalankan]

Dua bagian:
  1. tabel 5×5 hitungan tangan (N = 76) dari halaman M07: PMI, PPMI, nilai singular, cosine antarbaris;
  2. korpus Bahasa Mini v1 (project/llm_mini/bahasa_mini.py): matriks co-occurrence dengan jendela simetris di dalam
     kalimat, PPMI, tetangga cosine, dan peta 2D (PCA dari baris PPMI yang dinormalkan, atau LSA polos U_2 Σ_2).

Pemakaian (dari folder modul):
  python code/pmi_svd.py                         # n 500, seed 1, jendela 2, peta pca
  python code/pmi_svd.py --window 1 --map lsa
  python code/pmi_svd.py --window 4 --alpha 0.75
Butuh numpy saja. Selesai < 2 detik di CPU.
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "project")))
from llm_mini.bahasa_mini import ANGKA, BENDA, HEWAN, MAKANAN, NAMA, SIFAT, SUARA, TEMPAT, VI, VT, corpus  # noqa: E402

# kategori Bahasa Mini untuk skor kemurnian (kata pertama menang: "ikan" = hewan)
CAT: dict[str, str] = {}
for nama, daftar in (("nama", NAMA), ("hewan", HEWAN), ("benda", BENDA), ("makanan", MAKANAN), ("tempat", TEMPAT),
                     ("sifat", SIFAT), ("angka", ANGKA), ("kerja-transitif", VT), ("kerja-intransitif", VI),
                     ("suara", list(SUARA.values()))):
    for w in daftar:
        CAT.setdefault(w, nama)


def ppmi(X: np.ndarray, alpha: float = 1.0) -> np.ndarray:
    """PPMI log2 dari matriks hitungan; alpha < 1 menghaluskan P(c) (Levy dkk. 2015)."""
    N = X.sum()
    pw = X.sum(1) / N
    cc = X.sum(0) ** alpha
    pc = cc / cc.sum()
    with np.errstate(divide="ignore", invalid="ignore"):
        P = np.log2((X / N) / np.outer(pw, pc))       # sel nol → −inf
    P[~np.isfinite(P)] = 0.0                          # PPMI: −inf dan nilai negatif → 0
    return np.maximum(P, 0.0)


def bakukan_tanda(E: np.ndarray) -> np.ndarray:
    """Tanda vektor singular arbitrer: entri |terbesar| tiap kolom dibuat positif agar peta tidak 'melompat'."""
    for j in range(E.shape[1]):
        i = np.argmax(np.abs(E[:, j]))
        if E[i, j] < 0:
            E[:, j] *= -1
    return E


def kemurnian(Y: np.ndarray, kata: list[str], vid: dict, k: int = 3, cos: bool = False) -> float:
    """Fraksi k tetangga terdekat (di antara kata berkategori) yang kategorinya sama."""
    lab = [CAT[w] for w in kata]
    Z = Y[[vid[w] for w in kata]]
    if cos:
        Zn = Z / np.maximum(np.linalg.norm(Z, axis=1, keepdims=True), 1e-12)
        D = -(Zn @ Zn.T)
    else:
        D = ((Z[:, None] - Z[None]) ** 2).sum(-1)
    np.fill_diagonal(D, np.inf)
    nn = np.argsort(D, axis=1, kind="stable")[:, :k]
    return float(np.mean([[lab[j] == lab[i] for j in row] for i, row in enumerate(nn)]))


def contoh_5x5():
    W = ["kucing", "anjing", "nasi", "roti", "buku"]
    C = ["mengejar", "makan", "membaca", "membeli", "melihat"]
    X = np.array([[8, 1, 0, 0, 4], [7, 2, 0, 1, 4], [0, 9, 0, 3, 1], [0, 8, 0, 5, 1], [0, 0, 10, 6, 6]], float)
    N = X.sum()
    with np.errstate(divide="ignore"):
        PMI = np.log2(X * N / np.outer(X.sum(1), X.sum(0)))
    P = np.maximum(PMI, 0)
    U, S, Vh = np.linalg.svd(P, full_matrices=False)             # numpy 2.x: SVDResult(U, S, Vh)
    E2 = bakukan_tanda(U[:, :2] * S[:2])                          # W_k = U_k Σ_k (p = 1, LSA klasik)
    cos = lambda a, b: float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))
    print(f"N = {N:.0f}; PMI(kucing, mengejar) = {PMI[0, 0]:.4f}; PMI(kucing, makan) = {PMI[0, 1]:.4f}; PMI(buku, membaca) = {PMI[4, 2]:.4f}")
    print("PPMI:\n" + "\n".join(f"  {w:7s} " + " ".join(f"{v:6.4f}" for v in row) for w, row in zip(W, P)))
    print(f"nilai singular: {np.round(S, 4).tolist()}; energi k=2 {(S[:2] ** 2).sum() / (S ** 2).sum():.3f}, k=3 {(S[:3] ** 2).sum() / (S ** 2).sum():.3f}")
    print(f"koordinat k=2: " + ", ".join(f"{w} ({x:.3f}; {y:.3f})" for w, (x, y) in zip(W, E2)))
    for a, b in ((0, 1), (2, 3), (0, 2), (3, 4)):
        print(f"  cos({W[a]}, {W[b]}): hitungan {cos(X[a], X[b]):.4f} · PPMI {cos(P[a], P[b]):.4f} · SVD k=2 {cos(E2[a], E2[b]):.4f}")
    Pa = ppmi(X, 0.75)
    print(f"dengan alpha 0,75: PPMI(buku, membaca) {P[4, 2]:.4f} -> {Pa[4, 2]:.4f}; PPMI(nasi, makan) {P[2, 1]:.4f} -> {Pa[2, 1]:.4f}")


def bahasa_mini(n: int, seed: int, win: int, alpha: float, peta: str):
    sents = [[t for t in s if t not in (".", "</s>")] for s in corpus(n, seed)]   # satu unsur corpus() = satu "kalimat"
    freq: dict[str, int] = {}
    for s in sents:
        for t in s:
            freq[t] = freq.get(t, 0) + 1
    vocab = sorted(freq, key=lambda w: (-freq[w], w))
    vid = {w: i for i, w in enumerate(vocab)}
    X = np.zeros((len(vocab), len(vocab)))
    for s in sents:                                               # jendela simetris, tidak melintasi batas kalimat
        for i, w in enumerate(s):
            for j in range(max(0, i - win), min(len(s), i + win + 1)):
                if j != i:
                    X[vid[w], vid[s[j]]] += 1
    P = ppmi(X, alpha)
    if peta == "pca":                                             # PCA atas vektor baris PPMI yang dinormalkan
        R = P / np.maximum(np.linalg.norm(P, axis=1, keepdims=True), 1e-12)
        U, S, _ = np.linalg.svd(R - R.mean(0), full_matrices=False)
    else:                                                         # LSA polos: U_2 Σ_2 dari PPMI tanpa pemusatan
        U, S, _ = np.linalg.svd(P, full_matrices=False)
    E = bakukan_tanda(U[:, :2] * S[:2])
    Pn = P / np.maximum(np.linalg.norm(P, axis=1, keepdims=True), 1e-12)
    def nb(w, k=4):
        s = Pn @ Pn[vid[w]]
        s[vid[w]] = -9
        return [vocab[i] for i in np.argsort(-s, kind="stable")[:k]]
    kat = [w for w in vocab if w in CAT]
    print(f"\nBahasa Mini corpus({n}, seed {seed}), jendela {win}, alpha {alpha}: V = {len(vocab)}, pasangan = {X.sum():.0f}, "
          f"sel tak nol = {(X > 0).sum()} ({(X > 0).mean():.1%})")
    for w in ("kucing", "nasi", "pasar", "satu", "budi"):
        print(f"  tetangga PPMI {w!r}: {nb(w)}")
    print(f"  kemurnian kNN-3 ({len(kat)} kata berkategori): peta 2D {peta} {kemurnian(E, kat, vid):.3f}; "
          f"PPMI penuh (cosine) {kemurnian(P, kat, vid, cos=True):.3f}")
    print(f"  koordinat peta: kucing {np.round(E[vid['kucing']], 4).tolist()}, satu {np.round(E[vid['satu']], 4).tolist()}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--window", type=int, default=2)
    ap.add_argument("--alpha", type=float, default=1.0)
    ap.add_argument("--map", choices=["pca", "lsa"], default="pca")
    a = ap.parse_args()
    contoh_5x5()
    bahasa_mini(a.n, a.seed, a.window, a.alpha, a.map)
