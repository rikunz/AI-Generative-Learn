"""Satu head attention belajar mencari (acuan Lab 10.7): gradien manual numpy, dicek terhadap autograd PyTorch.

[smoke] < 5 detik di CPU (model mainan 492 / 414 parameter). Jalankan dari folder modules/m10-self-attention/:
    ..\\..\\.work\\venv\\Scripts\\python.exe code\\belajar_attention.py

Dua tugas (R10 §7.7):
  A "ambil label": konteks 6 pasangan (kunci, label) + 1 posisi query berisi kunci yang dicari → keluarkan labelnya.
  B "sebut posisi": konteks 6 kunci + query → keluarkan POSISI kunci yang cocok (mode kejutan).
RNG = Rng (mulberry32 + Box–Muller, replika IMG.rng di browser), jadi angka di sini sama dengan Lab 10.7.
Ini training model mainan sebatas uji smoke (CURRICULUM §5), bukan training sungguhan.
"""
from __future__ import annotations

import math
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "project"))
from llm_mini.rng import Rng  # noqa: E402

V, NL, L, DH = 8, 4, 6, 8          # kosakata kunci, jumlah label, panjang konteks, d_head
T = L + 1                          # 6 posisi konteks + 1 posisi query


def contoh(r, tugas):
    """Urutan tarikan RNG persis seperti lab: Fisher–Yates parsial (6 kunci beda), label (A saja), posisi target m."""
    pool = list(range(V))
    for i in range(L):
        j = r.int(i, V - 1)
        pool[i], pool[j] = pool[j], pool[i]
    kunci = pool[:L]
    label = [r.int(0, NL - 1) for _ in range(L)] if tugas == "A" else None
    m = r.int(0, L - 1)
    return kunci, label, m


def embed(kunci, label, m, tugas):
    """x_t = [onehot kunci (8); onehot label (4, tugas A); onehot posisi (7)]; posisi query: kunci k_m + posisinya saja."""
    nl = NL if tugas == "A" else 0
    d = V + nl + T
    X = np.zeros((T, d))
    for t in range(L):
        X[t, kunci[t]] = 1
        if tugas == "A":
            X[t, V + label[t]] = 1
        X[t, V + nl + t] = 1
    X[L, kunci[m]] = 1
    X[L, V + nl + L] = 1
    return X


def batch(r, n, tugas):
    ex = [contoh(r, tugas) for _ in range(n)]
    X = np.stack([embed(k, lb, m, tugas) for k, lb, m in ex])
    y = np.array([lb[m] if tugas == "A" else m for k, lb, m in ex])
    return X, y, np.array([m for _, _, m in ex])


def init(d, n_out, seed=7, s=0.3):
    ri = Rng(seed)
    mat = lambda a, b: np.array([[ri.normal() * s for _ in range(b)] for _ in range(a)])
    return {"WQ": mat(d, DH), "WK": mat(d, DH), "WV": mat(d, DH), "Wout": mat(DH, n_out), "bout": np.zeros(n_out)}


def forward(P, X, y):
    B = X.shape[0]
    xq = X[:, -1]                                            # query = posisi terakhir
    q, K, Vv = xq @ P["WQ"], X @ P["WK"], X @ P["WV"]        # (B, dh), (B, T, dh), (B, T, dh)
    s = np.einsum("btd,bd->bt", K, q) / math.sqrt(DH)        # skor ke 7 posisi (query boleh melihat dirinya)
    a = np.exp(s - s.max(1, keepdims=True))
    a /= a.sum(1, keepdims=True)                             # bobot attention
    o = np.einsum("bt,btd->bd", a, Vv)                       # campuran value
    z = o @ P["Wout"] + P["bout"]                            # logit
    pz = np.exp(z - z.max(1, keepdims=True))
    pz /= pz.sum(1, keepdims=True)
    return -np.log(pz[np.arange(B), y]).mean(), dict(xq=xq, q=q, K=K, Vv=Vv, a=a, o=o, pz=pz)


def backward(P, X, y, c):
    """Gradien manual (rumus yang sama dipakai labs.js)."""
    B = X.shape[0]
    dz = c["pz"].copy()
    dz[np.arange(B), y] -= 1
    dz /= B
    g = {"Wout": c["o"].T @ dz, "bout": dz.sum(0)}
    do = dz @ P["Wout"].T
    da = np.einsum("btd,bd->bt", c["Vv"], do)
    dVv = np.einsum("bt,bd->btd", c["a"], do)
    ds = c["a"] * (da - (c["a"] * da).sum(1, keepdims=True))          # Jacobian softmax: a ⊙ (da − Σ a·da)
    dq = np.einsum("bt,btd->bd", ds, c["K"]) / math.sqrt(DH)
    dK = np.einsum("bt,bd->btd", ds, c["q"]) / math.sqrt(DH)
    g["WQ"] = c["xq"].T @ dq
    g["WK"] = np.einsum("btx,btd->xd", X, dK)
    g["WV"] = np.einsum("btx,btd->xd", X, dVv)
    return g


def cek_autograd(P, X, y):
    import torch
    _, c = forward(P, X, y)
    g = backward(P, X, y, c)
    Pt = {k: torch.tensor(v, requires_grad=True) for k, v in P.items()}
    Xt = torch.tensor(X)
    q, K, Vt = Xt[:, -1] @ Pt["WQ"], Xt @ Pt["WK"], Xt @ Pt["WV"]
    a = torch.softmax(torch.einsum("btd,bd->bt", K, q) / math.sqrt(DH), 1)
    z = torch.einsum("bt,btd->bd", a, Vt) @ Pt["Wout"] + Pt["bout"]
    torch.nn.functional.cross_entropy(z, torch.tensor(y)).backward()
    return max(float(np.abs(g[k] - Pt[k].grad.numpy()).max()) for k in g)


def latih(tugas, langkah, lr=0.05, B=32):
    d = V + (NL if tugas == "A" else 0) + T
    P = init(d, NL if tugas == "A" else L)
    n_param = sum(v.size for v in P.values())
    mom = {k: np.zeros_like(v) for k, v in P.items()}
    vel = {k: np.zeros_like(v) for k, v in P.items()}
    Xp, yp, mp = batch(Rng(9), 4, tugas)                     # 4 contoh probe tetap
    rd, catat = Rng(8), {}
    for step in range(1, langkah + 1):
        X, y, _ = batch(rd, B, tugas)
        if step == 1:
            catat["selisih_grad_autograd"] = cek_autograd(P, X, y)
        loss, c = forward(P, X, y)
        g = backward(P, X, y, c)
        for k in P:                                          # Adam dengan koreksi bias
            mom[k] = 0.9 * mom[k] + 0.1 * g[k]
            vel[k] = 0.999 * vel[k] + 0.001 * g[k] ** 2
            P[k] -= lr * (mom[k] / (1 - 0.9 ** step)) / (np.sqrt(vel[k] / (1 - 0.999 ** step)) + 1e-8)
        if step in (1, 20, 50, 100, langkah):
            _, cp = forward(P, Xp, yp)
            catat[step] = (float(loss), int((cp["pz"].argmax(1) == yp).sum()), np.round(cp["a"][0], 3).tolist())
    Xe, ye, me = batch(Rng(123), 1000, tugas)
    le, ce = forward(P, Xe, ye)
    return n_param, catat, dict(loss=le, acc=float((ce["pz"].argmax(1) == ye).mean()),
                                cocok=float(ce["a"][np.arange(1000), me].mean()), diri=float(ce["a"][:, -1].mean())), mp


if __name__ == "__main__":
    t0 = time.time()
    k, lb, m = contoh(Rng(8), "A")
    print(f"paritas data Rng(8), contoh pertama A: kunci {k}, label {lb}, m = {m} (target label {lb[m]})")
    P0 = init(V + NL + T, NL)
    print("paritas init Rng(7): W_Q[0][0..2] =", [round(float(v), 9) for v in P0["WQ"][0, :3]])
    for tugas, langkah in (("A", 400), ("B", 300)):
        n, catat, ev, mp = latih(tugas, langkah)
        print(f"== Tugas {tugas}: {n} parameter, {langkah} langkah, Adam lr 0,05, batch 32")
        print(f"   selisih gradien manual vs autograd: {catat['selisih_grad_autograd']:.1e}")
        for s in (1, 20, 50, 100, langkah):
            loss, acc, a0 = catat[s]
            print(f"   langkah {s:3d}: loss {loss:.4f}  probe benar {acc}/4  bobot probe 0 = {a0}")
        print(f"   probe 0: posisi target m = {mp[0]}")
        print(f"   evaluasi 1.000 contoh: loss {ev['loss']:.4f}, akurasi {ev['acc']:.3f}, "
              f"bobot rata-rata ke posisi cocok {ev['cocok']:.4f}, ke dirinya {ev['diri']:.4f}")
    print(f"selesai {time.time() - t0:.2f} s")
