"""moe_dari_nol.py — semua contoh angka modul M19, dihitung dengan numpy dari rumus.

Tingkat verifikasi: [dijalankan] (aritmetika, < 1 detik). Tidak ada training.
Jalankan dari folder modul (modules/m19-mixture-of-experts/):
    ..\\..\\.work\\venv\\Scripts\\python.exe code\\moe_dari_nol.py

Isi (research/R19-mixture-of-experts.md §2.2, §2.4, §11):
  1. satu token melewati layer MoE 4 expert top-2: logit → softmax → top-2 → bobot → jumlah berbobot
  2. varian: softmax hanya atas k logit (gpt-oss), tanpa normalisasi (OLMoE), sigmoid (DeepSeek-V3), bias penyeimbang
  3. aux loss Switch α·N·Σ f_i·P_i (top-1 dan versi transformers yang nilai seimbangnya = k)
  4. router z-loss ST-MoE, satu langkah bias tanpa aux loss (Wang dkk. 2024), MaxVio
  5. kombinatorik expert kecil-kecil dan perkiraan expert yang terbangun dalam satu batch
"""
from __future__ import annotations

import math
import sys

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
np.set_printoptions(precision=4, suppress=True)


def router(x, Wr, k, skor="softmax", bias=None):
    """Kembalikan (indeks expert terpilih, bobot gating). Bias hanya ikut MEMILIH, tidak ikut membobot."""
    z = Wr @ x                                            # logit router, satu per expert
    if skor == "softmax":
        s = np.exp(z - z.max()); s /= s.sum()             # softmax stabil
    elif skor == "sigmoid":
        s = 1.0 / (1.0 + np.exp(-z))                       # skor tiap expert berdiri sendiri
    else:
        raise ValueError(skor)
    pilih = s + (0.0 if bias is None else bias)
    idx = np.argsort(-pilih, kind="stable")[:k]            # top-k pada skor (+ bias)
    g = s[idx] / s[idx].sum()                              # bobot dari skor ASLI, dinormalisasi
    return idx, g, z, s


def moe_forward(x, Wr, experts, k, **kw):
    """y = Σ_{i ∈ top-k} g_i · E_i(x). Expert yang tidak terpilih tidak dihitung sama sekali."""
    idx, g, _, _ = router(x, Wr, k, **kw)
    return sum(gi * (experts[i] @ x) for gi, i in zip(g, idx)), idx, g


def switch_aux(probs, k=1, alpha=1.0):
    """Aux loss Switch (Fedus dkk. 2021, Eq. 4–6): α·N·Σ f_i·P_i; f = porsi penugasan (dibagi T·k, jumlah 1)."""
    probs = np.asarray(probs, float); T, N = probs.shape
    f = np.zeros(N)
    for row in np.argsort(-probs, axis=1, kind="stable")[:, :k]:
        f[row] += 1
    f /= T * k
    P = probs.mean(0)
    return alpha * N * float(f @ P), f, P


def hf_aux(probs, k):
    """Konvensi transformers load_balancing_loss_func: f dibagi T saja (Σf = k), jadi nilai seimbang = k."""
    probs = np.asarray(probs, float); T, N = probs.shape
    f = np.zeros(N)
    for row in np.argsort(-probs, axis=1, kind="stable")[:, :k]:
        f[row] += 1
    return N * float((f / T) @ probs.mean(0))


def z_loss(logits):
    """Router z-loss ST-MoE: (1/B)·Σ_j (log Σ_i e^{x_ji})²."""
    X = np.asarray(logits, float); m = X.max(1, keepdims=True)
    lse = m[:, 0] + np.log(np.exp(X - m).sum(1))
    return float((lse ** 2).mean())


def lossfree_update(bias, load, u):
    """Satu langkah penyeimbang tanpa aux loss: b_i ← b_i + u·sign(c̄ − c_i)."""
    load = np.asarray(load, float)
    return np.asarray(bias, float) + u * np.sign(load.mean() - load)


def maxvio(load):
    load = np.asarray(load, float)
    return float((load.max() - load.mean()) / load.mean())


if __name__ == "__main__":
    x = np.array([1.0, 2.0])
    Wr = np.array([[0.5, 0.1], [-0.3, 0.4], [0.2, -0.1], [0.0, 0.3]])        # router: baris = expert e0..e3
    We = [np.eye(2), np.array([[0, 1], [1, 0]]), np.array([[2, 0], [0, 0]]), np.array([[0, 0], [1, 1]])]   # expert linear (mainan)

    print("== 1. Satu token, 4 expert, top-2 (softmax, dinormalisasi ulang) ==")
    idx, g, z, p = router(x, Wr, 2)
    y, _, _ = moe_forward(x, Wr, We, 2)
    print("logit z      :", z)
    print("softmax p    :", p, " jumlah", round(p.sum(), 6))
    print("top-2        :", idx, " bobot g:", g)
    print("E_i(x)       :", [list(map(float, W @ x)) for W in We])
    print("y = Σ g·E(x) :", y)

    print("\n== 2. Varian bobot ==")
    zz = z[idx]; go = np.exp(zz - zz.max()); go /= go.sum()
    print("softmax hanya atas 2 logit terpilih (gpt-oss):", go)
    print("tanpa normalisasi (norm_topk_prob false, OLMoE):", p[idx], " jumlah", round(float(p[idx].sum()), 4))
    i_s, g_s, _, s = router(x, Wr, 2, skor="sigmoid")
    print("sigmoid      :", s, " top-2", i_s, " bobot", g_s)
    b = np.array([0.0, 0.0, 0.2, 0.0])
    yb, i_b, g_b = moe_forward(x, Wr, We, 2, skor="sigmoid", bias=b)
    print("sigmoid + bias", b, "→ skor pemilihan", s + b, " top-2", i_b, " bobot (skor asli)", g_b, " y", yb)

    print("\n== 3. Aux loss Switch (α = 1, N = 4, 4 token) ==")
    kasus = {
        "seimbang": [[0.7, 0.1, 0.1, 0.1], [0.1, 0.7, 0.1, 0.1], [0.1, 0.1, 0.7, 0.1], [0.1, 0.1, 0.1, 0.7]],
        "setengah": [[0.6, 0.3, 0.05, 0.05], [0.3, 0.6, 0.05, 0.05], [0.6, 0.3, 0.05, 0.05], [0.3, 0.6, 0.05, 0.05]],
        "runtuh": [[0.7, 0.1, 0.1, 0.1]] * 4,
        "P seragam persis": [[0.25] * 4] * 4,
    }
    for nama, pr in kasus.items():
        L1, f, P = switch_aux(pr, k=1)
        L2, _, _ = switch_aux(pr, k=2)
        print(f"{nama:17s} f={f} P={P}  top-1: {L1:.4f}  top-2 (Σf=1): {L2:.4f}  transformers top-2 (Σf=k): {hf_aux(pr, 2):.4f}")

    print("\n== 4. Router z-loss, bias tanpa aux loss, MaxVio ==")
    for X in ([[1, 0, 0, 0], [0, 1, 0, 0]], [[10, 0, 0, 0], [0, 10, 0, 0]], [[11, 1, 1, 1], [1, 11, 1, 1]]):
        sm = np.exp(np.array(X[0]) - max(X[0])); sm /= sm.sum()
        print(f"logit {X}: L_z = {z_loss(X):.4f}   softmax baris 0 = {sm}")
    beban = [50, 30, 15, 5]
    print("beban", beban, "→ bias baru", lossfree_update(np.zeros(4), beban, 0.001), " MaxVio", maxvio(beban))

    print("\n== 5. Kombinatorik dan expert yang terbangun per batch ==")
    print("C(16,2) =", math.comb(16, 2), "  C(64,8) =", f"{math.comb(64, 8):,}", "  C(896,16) ≈", f"{math.comb(896, 16):.2e}")
    for B in (1, 16, 64):
        print(f"Qwen3-30B-A3B (E 128, k 8), batch {B:>2} token: ≈ {128 * (1 - (1 - 8 / 128) ** B):.1f} expert terpakai (routing acak seragam)")

    print("\n== Latihan 19.1: x = [2, -1] ==")
    x2 = np.array([2.0, -1.0])
    i1, g1, z1, p1 = router(x2, Wr, 2)
    print("logit", z1, " softmax", p1, " top-2", i1, " bobot", g1)
    i2, g2, _, s2 = router(x2, Wr, 2, skor="sigmoid")
    i3, g3, _, _ = router(x2, Wr, 2, skor="sigmoid", bias=np.array([0.0, 0.3, 0.0, 0.0]))
    print("sigmoid", s2, " top-2", i2, " bobot", g2, " | + bias e1 0,3 → skor pilih", s2 + [0, 0.3, 0, 0], " top-2", i3, " bobot", g3)
