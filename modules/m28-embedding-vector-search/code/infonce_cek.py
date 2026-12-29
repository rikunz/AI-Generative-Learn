"""InfoNCE: contoh 3 pasangan, cek gradien, hard negative pada vektor nyata, dan acuan lab kontrastif 2D. [dijalankan]

Tanpa torch (numpy saja). Vektor nyata = aset kalimat-id-emb (granite-311m, int8) dari sidecar riset R28.
Jalankan dari folder modul:  python code/infonce_cek.py
"""
import base64
import json
import math
import os
import sys

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "project"))
from llm_mini.rng import Rng  # noqa: E402  (mulberry32, identik VEC.rng di browser)


def infonce(S, tau):
    """L = -(1/N) sum_i log softmax(S_i / tau)[i]; kembalikan juga P (softmax baris)."""
    Z = S / tau
    Z = Z - Z.max(axis=1, keepdims=True)          # stabil numerik: geser per baris
    P = np.exp(Z) / np.exp(Z).sum(axis=1, keepdims=True)
    return float(-np.mean(np.log(np.diag(P)))), P


S = np.array([[0.9, 0.2, 0.1], [0.3, 0.8, 0.4], [0.0, 0.5, 0.7]])
for tau in (1.0, 0.1, 0.05):
    L, P = infonce(S, tau)
    G = (P - np.eye(3)) / (3 * tau)                # dL/ds_ij analitik
    eps = 1e-6
    Sp = S.copy(); Sp[0, 1] += eps
    num = (infonce(Sp, tau)[0] - L) / eps          # beda hingga
    print(f"tau {tau:<4}  p_ii {np.round(np.diag(P), 4)}  loss {L:.4f}  dL/ds12 analitik {G[0, 1]:.6f} numerik {num:.6f}")
print("ln N:", {n: round(math.log(n), 4) for n in (2, 3, 8, 64, 1024)})

# --- hard negative pada vektor nyata: 16 pasangan (asli, parafrasa) + 16 negasi sebagai kolom tambahan ---
K = json.load(open(os.path.join(ROOT, "research", "data", "R28-embedding-vector-search.json"), encoding="utf-8"))["kalimat_id_emb"]
q8 = np.frombuffer(base64.b64decode(K["emb_int8_b64"]), dtype=np.int8).reshape(400, 768)
X = q8.astype(np.float32) * (np.array(K["emb_skala"], np.float32)[:, None] / 127.0)
X /= np.linalg.norm(X, axis=1, keepdims=True)
pos = {k["id"]: i for i, k in enumerate(K["kalimat"])}
grp = [f"{t}-{g:02d}" for t in ("kuliner", "cuaca", "transportasi", "kesehatan", "teknologi", "pendidikan", "olahraga", "ekonomi") for g in (0, 3)]
A, Pp, Ng = (X[[pos[g + v] for g in grp]] for v in ("-asli", "-parafrasa", "-negasi"))
for tau in (0.05, 0.1):
    l_batch, _ = infonce(A @ Pp.T, tau)
    Sh = np.concatenate([A @ Pp.T, A @ Ng.T], axis=1)             # 16 x 32: positif di diagonal kiri
    Z = Sh / tau; Z -= Z.max(axis=1, keepdims=True)
    Ph = np.exp(Z) / np.exp(Z).sum(axis=1, keepdims=True)
    l_hard = float(-np.mean(np.log(Ph[np.arange(16), np.arange(16)])))
    print(f"16 pasangan nyata, tau {tau}: negatif dalam batch {l_batch:.4f} -> + negasi sebagai hard negative {l_hard:.4f}")


# --- acuan lab kontrastif 2D: N pasangan sudut di lingkaran, GD penuh ---
def kontrastif(N=8, tau=0.5, lr=0.5, seed=1, langkah=200):
    r = Rng(seed)
    phi, psi = np.zeros(N), np.zeros(N)
    for i in range(N):                              # urutan RNG: phi_0, psi_0, phi_1, psi_1, ...
        phi[i] = 2 * math.pi * r.uniform(); psi[i] = 2 * math.pi * r.uniform()
    jejak = {}
    for t in range(langkah + 1):
        D = phi[:, None] - psi[None, :]
        L, P = infonce(np.cos(D), tau)
        G = (P - np.eye(N)) / (N * tau)
        g_phi = (G * -np.sin(D)).sum(axis=1)        # ds_ij/dphi_i = -sin(phi_i - psi_j)
        g_psi = (G * np.sin(D)).sum(axis=0)         # ds_ij/dpsi_j = +sin(phi_i - psi_j)
        if t in (0, 1, 10, 50, 100, 200):
            jejak[t] = round(L, 6)
        if t == 0:
            g0 = g_phi[0]
        phi -= lr * g_phi; psi -= lr * g_psi
    return jejak, g0


for cfg in ({}, {"tau": 0.1}, {"tau": 1.0}, {"N": 32}):
    jejak, g0 = kontrastif(**cfg)
    print("kontrastif", cfg or "N 8, tau 0.5, lr 0.5, seed 1", "loss per langkah:", jejak, f"dL/dphi0 awal {g0:.6f}")
