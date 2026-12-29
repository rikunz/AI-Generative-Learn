"""delta_rule.py — delta rule sebagai memori asosiatif: contoh dua pasangan, menimpa, beta, gating, dan kapasitas.

Tingkat verifikasi: [dijalankan] (numpy saja, < 2 detik). Angka sama dengan research/R18 §2.4 dan lab "Linear Attention
sebagai Memori Berukuran Tetap" (generator Rng = project/llm_mini/rng.py = VEC.rng/NN.rng di browser).
Jalankan dari folder modul (modules/m18-attention-sejuta-token/):
    ..\\..\\.work\\venv\\Scripts\\python.exe code\\delta_rule.py                 (d = 16, seed 18)
    ..\\..\\.work\\venv\\Scripts\\python.exe code\\delta_rule.py --d 8           (Latihan 18.2: kapasitas d = 8)

Konvensi state paper Gated DeltaNet: S berbentuk (d_v, d_k);  S_t = S_{t-1} (alpha (I - beta k kᵀ)) + beta v kᵀ;  baca = S k.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "project"))
from llm_mini.rng import Rng  # noqa: E402

np.set_printoptions(precision=4, suppress=True)


def delta_step(S, k, v, beta=1.0, alpha=1.0):
    """Satu langkah gated delta rule: lupa (alpha), lalu tulis koreksi beta (v - S k) kᵀ."""
    return S @ (alpha * (np.eye(len(k)) - beta * np.outer(k, k))) + beta * np.outer(v, k)


def gen_pairs(seed, N, d, dv):
    """N pasangan (k_i, v_i) berselang dari satu Rng: k = d normal lalu dinormalisasi, v = dv normal.
    Menambah N tidak mengubah pasangan lama (urutan pembangkitan tetap)."""
    r = Rng(seed)
    K, V = [], []
    for _ in range(N):
        k = np.array([r.normal() for _ in range(d)])
        K.append(k / np.linalg.norm(k))
        V.append(np.array([r.normal() for _ in range(dv)]))
    return np.array(K), np.array(V)


def orthogonalize(K, d):
    """Gram–Schmidt berurutan atas d key pertama; key ke-(d+1) dst. tetap acak (tidak mungkin ortogonal lagi)."""
    K = K.copy()
    for i in range(min(len(K), d)):
        for j in range(i):
            K[i] -= (K[i] @ K[j]) * K[j]
        K[i] /= np.linalg.norm(K[i])
    return K


def store(K, V, mode, beta=1.0, alpha=1.0):
    """Simpan semua pasangan berurutan ke satu state (d_v, d_k). mode: 'linear' (tambah buta) atau 'delta'."""
    S = np.zeros((V.shape[1], K.shape[1]))
    for k, v in zip(K, V):
        S = alpha * S + np.outer(v, k) if mode == "linear" else delta_step(S, k, v, beta, alpha)
    return S


def rel_err(R, V):
    """Galat relatif rata-rata: mean_i ||R_i - v_i||² / ||v_i||²."""
    return float(np.mean(np.sum((R - V) ** 2, 1) / np.sum(V ** 2, 1)))


def softmax_read(K, V, s):
    """Attention softmax yang MENYIMPAN semua N pasangan: R_i = sum_j softmax_j(s k_i·k_j) v_j."""
    sc = s * (K @ K.T)
    P = np.exp(sc - sc.max(1, keepdims=True))
    return (P / P.sum(1, keepdims=True)) @ V


def recog(R, V):
    """Fraksi pasangan yang 'dikenali': argmax_j cos(R_i, v_j) = i."""
    Rn = R / np.linalg.norm(R, axis=1, keepdims=True)
    Vn = V / np.linalg.norm(V, axis=1, keepdims=True)
    return float(np.mean(np.argmax(Rn @ Vn.T, axis=1) == np.arange(len(V))))


def contoh_dua_pasangan():
    k1, v1 = np.array([1.0, 0.0]), np.array([1.0, 2.0])
    k2, v2 = np.array([0.0, 1.0]), np.array([3.0, -1.0])
    S1 = delta_step(np.zeros((2, 2)), k1, v1)
    S2 = delta_step(S1, k2, v2)
    print("== Contoh dua pasangan (beta = 1)")
    print("S1 =", S1.tolist(), " S2 =", S2.tolist(), " S2 k1 =", S2 @ k1, " S2 k2 =", S2 @ k2)
    k2b = np.array([0.6, 0.8])                                              # key tidak ortogonal: k1·k2b = 0,6
    S_lin = np.outer(v1, k1) + np.outer(v2, k2b)
    S_del = delta_step(S1, k2b, v2)
    print("key2 = [0.6, 0.8]: linear S =", S_lin.tolist(), "ambil k1 =", S_lin @ k1, "k2 =", S_lin @ k2b)
    print("                   delta  S =", np.round(S_del, 4).tolist(), "ambil k1 =", S_del @ k1, "k2 =", S_del @ k2b)
    v1b = np.array([-2.0, 5.0])
    print("timpa k1 -> [-2, 5]: delta ambil k1 =", delta_step(S2, k1, v1b) @ k1, "k2 =", delta_step(S2, k1, v1b) @ k2,
          "| linear ambil k1 =", (S2 + np.outer(v1b, k1)) @ k1)
    print("beta = 0.5 saat menimpa: ambil k1 =", delta_step(S2, k1, v1b, beta=0.5) @ k1)
    Sg = delta_step(S1, k2, v2, beta=1.0, alpha=0.5)
    print("alpha = 0.5 saat menulis k2: ambil k1 =", Sg @ k1, " ambil k2 =", Sg @ k2)


def kapasitas(d, seed):
    print(f"\n== Kapasitas d = d_v = {d}, seed {seed}: galat relatif rata-rata")
    print("  N | linear | delta  | delta-orto | gated a=0.95 | softmax s=8 | dikenali: linear delta delta-orto gated softmax")
    for N in [1, 2, 4, 8, 12, 16, 20, 24, 32, 48, 64]:
        K, V = gen_pairs(seed, N, d, d)
        Ko = orthogonalize(K, d)
        R = {"linear": K @ store(K, V, "linear").T, "delta": K @ store(K, V, "delta").T,
             "orto": Ko @ store(Ko, V, "delta").T, "gated": K @ store(K, V, "delta", 1.0, 0.95).T, "softmax": softmax_read(K, V, 8.0)}
        e = {m: rel_err(R[m], V) for m in R}
        a = {m: recog(R[m], V) for m in R}
        print(f"{N:3d} | {e['linear']:.4f} | {e['delta']:.4f} | {e['orto']:.4f}     | {e['gated']:.4f}       | {e['softmax']:.4f}      |"
              f" {a['linear']:.4f} {a['delta']:.4f} {a['orto']:.4f} {a['gated']:.4f} {a['softmax']:.4f}")
    K, V = gen_pairs(seed, 24, d, d)
    S = store(K, V, "delta")
    per = np.sum((K @ S.T - V) ** 2, 1) / np.sum(V ** 2, 1)
    print("N = 24, galat delta per posisi (0 = paling lama):", np.round(per, 3).tolist())
    K, V = gen_pairs(seed, 16, d, d)
    print("N = 16, galat delta untuk beta 0.25 / 0.5 / 1:",
          [round(rel_err(K @ store(K, V, "delta", b).T, V), 4) for b in (0.25, 0.5, 1.0)])
    for N in (d, d + 1):
        K, V = gen_pairs(seed, N, d, d)
        Ko = orthogonalize(K, d)
        print(f"key ortogonal, N = {N}: galat delta = {rel_err(Ko @ store(Ko, V, 'delta').T, V):.4f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--d", type=int, default=16)
    ap.add_argument("--seed", type=int, default=18)
    args = ap.parse_args()
    contoh_dua_pasangan()
    kapasitas(args.d, args.seed)
    r = Rng(18)
    print("\nRng(18): 4 normal pertama =", [round(r.normal(), 12) for _ in range(4)])
