"""[dijalankan] M40 · Bradley–Terry: MLE (algoritma MM), SE Fisher, bootstrap, Elo online, simulasi suara.

Acuan: research/R40-evaluasi.md §2.8, §4.6, §7.2. RNG = mulberry32 dari project/llm_mini/rng.py, identik dengan
SIM.rng di browser, sehingga vektor uji lab-arena bisa dicocokkan angka demi angka (paritas JS ↔ Python).
Hanya pustaka standar + numpy (untuk invers matriks informasi Fisher).

Jalankan dari modules/m40-evaluasi/:  ../../.work/venv/Scripts/python.exe -I code/bradley_terry.py
Waktu: ±3–8 detik (dua bootstrap B = 100 atas 2.000 suara).
"""
import math
import sys
from pathlib import Path

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")   # -I mengabaikan PYTHONIOENCODING; teks memuat θ, ±, →
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "project"))
from llm_mini.rng import Rng  # noqa: E402

S = 400 / math.log(10)                      # 1 satuan θ = 173,7178 poin Elo


def sig(t):
    return 1 / (1 + math.exp(-t))


def fit_bt(votes, K, iters=300):
    """votes = [(pemenang, kalah), ...] → θ (rata-rata 0). MM Hunter (2004): p_i ← W_i / Σ_j n_ij/(p_i + p_j)."""
    W = [0.0] * K
    N = [[0.0] * K for _ in range(K)]
    for w, l in votes:
        W[w] += 1
        N[w][l] += 1
        N[l][w] += 1
    W = [x if x > 0 else 0.5 for x in W]           # aturan: model tanpa kemenangan → 0,5
    p = [1.0] * K
    for _ in range(iters):
        newp = []
        for i in range(K):
            den = sum(N[i][j] / (p[i] + p[j]) for j in range(K) if j != i and N[i][j] > 0)
            newp.append(W[i] / den if den > 0 else p[i])
        g = math.exp(sum(math.log(x) for x in newp) / K)   # normalisasi geometris: rata-rata log p = 0
        p = [x / g for x in newp]
    return [math.log(x) for x in p]


def fisher_se(N, theta, ref):
    """SE θ dari invers informasi Fisher; baris/kolom model jangkar `ref` dibuang (matriks penuh singular)."""
    K = len(theta)
    I = np.zeros((K, K))
    for i in range(K):
        for j in range(i + 1, K):
            if N[i][j] == 0:
                continue
            pij = sig(theta[i] - theta[j])
            w = N[i][j] * pij * (1 - pij)
            I[i, i] += w
            I[j, j] += w
            I[i, j] -= w
            I[j, i] -= w
    keep = [k for k in range(K) if k != ref]
    C = np.linalg.inv(I[np.ix_(keep, keep)])
    return {keep[a]: math.sqrt(C[a, a]) for a in range(len(keep))}


def simulate_votes(theta, N, seed, bpos=0.0):
    """i = ⌊u·K⌋ (kiri), j = ⌊u·(K−1)⌋ dilewati i; kiri menang bila u < σ(θ_i − θ_j + b_pos)."""
    r = Rng(seed)
    K = len(theta)
    votes = []
    for _ in range(N):
        i = math.floor(r.uniform() * K)
        j = math.floor(r.uniform() * (K - 1))
        if j >= i:
            j += 1
        votes.append((i, j) if r.uniform() < sig(theta[i] - theta[j] + bpos) else (j, i))
    return votes


def bootstrap(votes, K, B, seed):
    """Ambil ulang suara dengan pengembalian, fit ulang; CI = urut[⌊0,025(B−1)⌋], urut[⌈0,975(B−1)⌉]."""
    r = Rng(seed)
    n = len(votes)
    TH, RK = [], []
    for _ in range(B):
        th = fit_bt([votes[math.floor(r.uniform() * n)] for _ in range(n)], K)
        TH.append(th)
        RK.append([1 + sum(1 for k in range(K) if th[k] > th[i]) for i in range(K)])
    lo, hi = math.floor(0.025 * (B - 1)), math.ceil(0.975 * (B - 1))
    ci = [(sorted(t[i] for t in TH)[lo], sorted(t[i] for t in TH)[hi]) for i in range(K)]
    rci = [(sorted(rk[i] for rk in RK)[lo], sorted(rk[i] for rk in RK)[hi]) for i in range(K)]
    return ci, rci


def online_elo(votes, K, k=32, init=1000.0):
    """Elo online: E = 1/(1 + 10^((R_l − R_w)/400)); R_w += k(1 − E); R_l −= k(1 − E). Bergantung urutan."""
    R = [init] * K
    for w, l in votes:
        e = 1 / (1 + 10 ** ((R[l] - R[w]) / 400))
        R[w] += k * (1 - e)
        R[l] -= k * (1 - e)
    return R


if __name__ == "__main__":
    print("== 1. tiga model: θ = (A 0,8; B 0,5; C 0)")
    th = [0.8, 0.5, 0.0]
    for i, j in [(0, 1), (0, 2), (1, 2)]:
        print(f" P({'ABC'[i]} > {'ABC'[j]}) = {sig(th[i] - th[j]):.4f}")
    print(f" skala Elo per satuan θ: {S:.4f} | Elo (C = 1000): A {1000 + S * th[0]:.2f}, B {1000 + S * th[1]:.2f}")
    for dE in (10, 20, 30, 50, 100, 200, 400):
        print(f"  selisih Elo {dE:3d} → peluang menang {1 / (1 + 10 ** (-dE / 400)):.4f}")

    print("== 2. MLE dari hitungan menang A–B 60–40, A–C 70–30, B–C 62–38")
    pairs = [(0, 1, 60, 40), (0, 2, 70, 30), (1, 2, 62, 38)]
    votes = []
    for a, b, wa, wb in pairs:
        votes += [(a, b)] * wa + [(b, a)] * wb
    t = fit_bt(votes, 3, iters=2000)
    t = [x - t[2] for x in t]
    print(f" θ MLE (C = 0): {[round(x, 4) for x in t]} | Elo: {[round(1000 + S * x, 1) for x in t]}")
    for a, b, wa, wb in pairs:
        print(f"  {'ABC'[a]} vs {'ABC'[b]}: empiris {wa / (wa + wb):.3f} | model {sig(t[a] - t[b]):.3f}")
    W = [sum(1 for w, l in votes if w == i) for i in range(3)]
    Nm = [[0] * 3 for _ in range(3)]
    for w, l in votes:
        Nm[w][l] += 1
        Nm[l][w] += 1
    pred = [sum(Nm[i][j] * sig(t[i] - t[j]) for j in range(3) if j != i) for i in range(3)]
    print(f"  menang diamati {W} | menang diprediksi {[round(x, 3) for x in pred]} (sama di titik MLE)")
    se = fisher_se(Nm, t, 2)
    print(f" SE Fisher (C jangkar): A {se[0]:.4f}, B {se[1]:.4f} → ±{1.96 * S * se[0]:.1f} dan ±{1.96 * S * se[1]:.1f} Elo")
    f1, f2 = online_elo(votes, 3), online_elo(votes[::-1], 3)
    print(f" Elo online K=32 urutan per pasangan: {[round(x, 1) for x in f1]} | dibalik: {[round(x, 1) for x in f2]}")

    print("== 3. lab-arena: θ tersembunyi [1,0; 0,9; 0,8; 0,4; 0,0], suara mulberry32")
    r = Rng(42)
    print(f" mulberry32(42) tiga uniform pertama: {[round(r.uniform(), 10) for _ in range(3)]}")
    theta = [1.0, 0.9, 0.8, 0.4, 0.0]
    for (N, bpos) in [(200, 0.0), (2000, 0.0), (20000, 0.0), (2000, 0.8)]:
        v = simulate_votes(theta, N, 42, bpos)
        th = fit_bt(v, 5)
        line = (f" N={N:5d} b_pos={bpos}: menang {[sum(1 for w, _ in v if w == i) for i in range(5)]} | "
                f"θ {[round(x, 4) for x in th]} | Elo(E=1000) {[round(1000 + S * (x - th[4]), 1) for x in th]}")
        print(line)
        if N <= 2000:
            ci, rci = bootstrap(v, 5, 100, 43)
            print(f"    bootstrap B=100 (seed 43): CI θ {[(round(a, 4), round(b, 4)) for a, b in ci]}")
            print(f"    CI peringkat {rci}")
    v = simulate_votes(theta, 2000, 42)
    print(f" Elo online K=4 urutan simulasi: {[round(x, 1) for x in online_elo(v, 5, 4)]}")
    print(f" Elo online K=4 urutan dibalik:  {[round(x, 1) for x in online_elo(v[::-1], 5, 4)]}")
