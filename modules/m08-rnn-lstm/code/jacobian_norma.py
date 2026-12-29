"""jacobian_norma.py — norma hasil kali Jacobian ||dh_T/dh_t||_2 untuk RNN tanh dan ||dc_T/dc_t||_2 untuk LSTM.

[dijalankan] numpy float64 + torch 2.16.0+cpu di .work/venv, ±5 detik. Tidak ada training: bobot acak tetap.
Angka yang sama dihitung lab-gradien-memudar di browser (resep R08 §7.3):
  RNN  n = 16, d = 4, T = 60. Rng(8): W0 (16x16, normal), Wx (16x4, normal/2), X (60x4, normal).
       Mode ortogonal: Q = Gram-Schmidt termodifikasi pada kolom W0, W_hh = s * Q.
  LSTM n = 16, d = 4, T = 60. Rng(18): W_ih (64x4, normal/2), W_hh (64x16, normal/4), X (60x4, normal);
       semua bias 0 kecuali blok forget = b_f; urutan gate i, f, g, o.
Cek silang: torch.autograd.functional.jacobian pada fungsi yang sama.

Jalankan dari folder modul:
    ../../.work/venv/Scripts/python.exe code/jacobian_norma.py
"""
import pathlib
import sys

import numpy as np
import torch

ROOT = pathlib.Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "project"))
from llm_mini.rng import Rng  # noqa: E402

torch.set_num_threads(4)
N, D, T = 16, 4, 60


def draw(r, rows, cols):
    return np.array([[r.normal() for _ in range(cols)] for _ in range(rows)])


def mgs(A):
    """Gram-Schmidt termodifikasi pada kolom A (urutan j = 0..n-1)."""
    Q = A.copy()
    for j in range(Q.shape[1]):
        for k in range(j):
            Q[:, j] -= (Q[:, k] @ Q[:, j]) * Q[:, k]
        Q[:, j] /= np.linalg.norm(Q[:, j])
    return Q


r = Rng(8)
W0 = draw(r, N, N)
Wx = draw(r, N, D) / 2
X = draw(r, T, D)
Q = mgs(W0)
print(f"W0[0,:2] = {W0[0, :2].round(7)}, sigma_max(W0) = {np.linalg.svd(W0, compute_uv=False)[0]:.7f}, Q[0,:2] = {Q[0, :2].round(7)}")


def rnn_norms(s, linear=False, xs=1.0):
    W = s * Q                                         # Q ortogonal: semua nilai singular W = s
    h = np.zeros(N)
    H = [h]
    for t in range(T):
        a = W @ h + Wx @ (xs * X[t])
        h = a if linear else np.tanh(a)
        H.append(h)
    G = np.eye(N)
    out = []
    for k in range(T, 0, -1):                         # faktor k = T paling kiri
        Dk = np.ones(N) if linear else 1 - H[k] ** 2
        G = G @ (Dk[:, None] * W)                     # G = dh_T / dh_{k-1}
        out.append(np.linalg.norm(G, 2))              # norma spektral = nilai singular terbesar
    return np.array(out), np.mean(np.abs(H[1:]))


jarak = [1, 2, 5, 10, 30, 60]
for s, lin, xs in [(0.9, False, 1.0), (1.0, False, 1.0), (1.5, False, 1.0), (1.1, True, 1.0), (1.5, False, 0.1)]:
    nr, mh = rnn_norms(s, lin, xs)
    label = f"s={s}{' linear' if lin else ' tanh'}{' x0.1' if xs != 1 else ''}"
    print(f"RNN {label:17s} |h| rata2 {mh:.4f}  " + "  ".join(f"d{d}: {nr[d - 1]:.6g}" for d in jarak))

# cek autograd: s = 0,9, jarak 10
W = torch.tensor(0.9 * Q)
Wxt, Xt = torch.tensor(Wx), torch.tensor(X)
h = torch.zeros(N, dtype=torch.float64)
hs = [h]
for t in range(T):
    h = torch.tanh(W @ h + Wxt @ Xt[t])
    hs.append(h)


def jalan(h0, t0):
    h = h0
    for t in range(t0, T):
        h = torch.tanh(W @ h + Wxt @ Xt[t])
    return h


J = torch.autograd.functional.jacobian(lambda hh: jalan(hh, T - 10), hs[T - 10])
print(f"cek autograd RNN s=0.9 jarak 10: {torch.linalg.svdvals(J)[0].item():.6g} (manual {rnn_norms(0.9)[0][9]:.6g})")

r = Rng(18)
Wih = draw(r, 4 * N, D) / 2
Whh = draw(r, 4 * N, N) / 4
XL = draw(r, T, D)
sig = lambda z: 1 / (1 + np.exp(-z))  # noqa: E731


def lstm_norms(bf):
    b = np.zeros(4 * N)
    b[N:2 * N] = bf
    h, c = np.zeros(N), np.zeros(N)
    S = [None]
    for t in range(T):
        a = Wih @ XL[t] + Whh @ h + b
        i, f, g, o = sig(a[:N]), sig(a[N:2 * N]), np.tanh(a[2 * N:3 * N]), sig(a[3 * N:])
        cn = f * c + i * g
        S.append((i, f, g, o, c, cn))
        h, c = o * np.tanh(cn), cn
    Wi, Wf, Wg, Wo = Whh[:N], Whh[N:2 * N], Whh[2 * N:3 * N], Whh[3 * N:]
    P = np.eye(2 * N)                                 # state s = [h; c]
    F = np.ones(N)
    full, prodf = [], []
    for k in range(T, 0, -1):
        i, f, g, o, cp, ck = S[k]
        tc = np.tanh(ck)
        dc_dh = (cp * f * (1 - f))[:, None] * Wf + (g * i * (1 - i))[:, None] * Wi + (i * (1 - g ** 2))[:, None] * Wg
        A = np.zeros((2 * N, 2 * N))
        A[:N, :N] = (tc * o * (1 - o))[:, None] * Wo + (o * (1 - tc ** 2))[:, None] * dc_dh
        A[:N, N:] = np.diag(o * (1 - tc ** 2) * f)
        A[N:, :N] = dc_dh
        A[N:, N:] = np.diag(f)                        # dc_k/dc_{k-1} = diag(f_k)
        P = P @ A
        F = F * f
        full.append(np.linalg.norm(P[N:, N:], 2))
        prodf.append(F.max())
    meanf = np.mean([S[k][1].mean() for k in range(1, T + 1)])
    return np.array(full), np.array(prodf), meanf


print(f"LSTM W_ih[0,0] = {Wih[0, 0]:.7f}, W_hh[0,0] = {Whh[0, 0]:.7f}")
for bf in [0, 3, 5]:
    full, prodf, mf = lstm_norms(bf)
    print(f"LSTM b_f={bf}: f rata2 {mf:.3f}  ||dc_T/dc_t||: " + "  ".join(f"d{d}: {full[d - 1]:.6g}" for d in [1, 10, 30, 60])
          + "   max prod f: " + "  ".join(f"d{d}: {prodf[d - 1]:.4g}" for d in [10, 60]))
