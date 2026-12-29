"""Satu langkah SGNS dengan angka + cek gradien numerik.  [dijalankan]

Masukan contoh R07 §2.5: d = 3, k = 2 negatif, η = 0,5. Gradien analitik dibandingkan dengan beda hingga pusat.
Pemakaian (dari folder modul):  python code/cek_gradien_sgns.py
"""
import math

import numpy as np

sig = lambda z: 1 / (1 + math.exp(-z))


def loss(vc, uo, Un):
    """L = −[log σ(u_o·v_c) + Σ_k log σ(−u_k·v_c)]"""
    return -(math.log(sig(uo @ vc)) + sum(math.log(sig(-(u @ vc))) for u in Un))


vc, uo = np.array([.2, -.1, .4]), np.array([.3, .5, -.2])
Un = np.array([[-.4, .1, .3], [.1, -.3, -.5]])
so, sk = sig(uo @ vc), np.array([sig(u @ vc) for u in Un])
g_vc = (so - 1) * uo + (sk[:, None] * Un).sum(0)        # ∂L/∂v_c
g_uo = (so - 1) * vc                                     # ∂L/∂u_o
g_un = sk[:, None] * vc                                  # ∂L/∂u_k (satu baris per negatif)


def num(f, x, e=1e-6):
    g = np.zeros_like(x)
    for i in np.ndindex(x.shape):
        a, b = x.copy(), x.copy()
        a[i] += e
        b[i] -= e
        g[i] = (f(a) - f(b)) / (2 * e)
    return g


n_vc = num(lambda z: loss(z, uo, Un), vc)
rel = np.linalg.norm(g_vc - n_vc) / (np.linalg.norm(g_vc) + np.linalg.norm(n_vc))
print(f"skor {uo @ vc:.2f} {Un[0] @ vc:.2f} {Un[1] @ vc:.2f}; sigma {so:.6f} {sk[0]:.6f} {sk[1]:.6f}")
print(f"L0 = {loss(vc, uo, Un):.6f}; grad v_c = {np.round(g_vc, 6).tolist()}; galat relatif {rel:.1e}")
vc1, uo1, Un1 = vc - .5 * g_vc, uo - .5 * g_uo, Un - .5 * g_un  # serentak, η = 0,5
print(f"L1 = {loss(vc1, uo1, Un1):.6f}; skor positif {uo1 @ vc1:.6f}; sigma positif {sig(uo1 @ vc1):.4f}; "
      f"sigma negatif {sig(Un1[0] @ vc1):.4f} {sig(Un1[1] @ vc1):.4f}")
