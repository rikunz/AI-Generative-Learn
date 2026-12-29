"""[dijalankan] Policy gradient dari nol dengan numpy: contoh tiga aksi, baseline dan varians, bandit REINFORCE.

Semua angka bisa dicocokkan dengan R24 §2.2, §7.1 dan dengan lab-bandit-pg (RNG mulberry32 yang sama:
llm_mini.rng.Rng ↔ SIM.rng di browser). Tidak ada model neural; ini hitungan, bukan training.
Jalankan dari folder modul (opsi --r untuk latihan 24.1, misalnya --r 0.2,1,2.0):
    ..\\..\\.work\\venv\\Scripts\\python.exe code\\reinforce_dari_nol.py
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "..", "project"))
from llm_mini.rng import Rng                             # mulberry32, kembar SIM.rng di browser

np.set_printoptions(precision=6, suppress=True)


def softmax(z):
    e = np.exp(z - z.max())
    return e / e.sum()


ap = argparse.ArgumentParser()
ap.add_argument("--r", default="0.2,1.0,0.5", help="reward tiga aksi, dipisah koma")
r = np.array([float(v) for v in ap.parse_args().r.split(",")])

# ---------------------------------------------------------------- 1. contoh tiga aksi
theta = np.array([1.0, 0.0, -1.0])
pi = softmax(theta)
ER = pi @ r
g_exact = pi * (r - ER)                                   # ∇θ E[R] = π ⊙ (r − E[R])
# definisi trik log-derivative: Σ_a π_a r_a ∇log π_a, dengan ∇log π_a = e_a − π
g_logtrick = sum(pi[a] * r[a] * (np.eye(3)[a] - pi) for a in range(3))
h = 1e-6
g_fd = np.array([(softmax(theta + h * np.eye(3)[k]) @ r - softmax(theta - h * np.eye(3)[k]) @ r) / (2 * h) for k in range(3)])
print("== contoh tiga aksi: theta =", theta, " r =", r)
print("pi                 ", pi)
print("E[R]               ", round(ER, 6))
print("gradien eksak      ", g_exact)
print("E[R grad log pi]   ", g_logtrick)
print("beda hingga        ", g_fd)


def per_sample(b):
    """gradien satu sampel bila aksi a terpilih: (r_a − b)(e_a − π)."""
    return np.array([(r[a] - b) * (np.eye(3)[a] - pi) for a in range(3)])


def trace_var(b):
    G = per_sample(b)
    mean = pi @ G                                           # = gradien eksak untuk b berapa pun
    return float(pi @ ((G - mean) ** 2).sum(1)), mean


for name, b in (("tanpa baseline", 0.0), ("baseline b = E[R]", ER)):
    v, m = trace_var(b)
    print(f"\n{name}: gradien per sampel (baris = aksi terpilih)\n{per_sample(b)}")
    print(f"  rata-rata berbobot pi = {m}   trace varians = {v:.6f}")

print("\n== ascent dengan gradien eksak, lr 1")
th = theta.copy()
for step in range(1, 51):
    th = th + softmax(th) * (r - softmax(th) @ r)
    if step in (1, 5, 50):
        print(f"langkah {step:2d}: pi = {softmax(th)}  E[R] = {softmax(th) @ r:.6f}")

# ---------------------------------------------------------------- 2. bandit REINFORCE (lab-bandit-pg)
p = np.array([0.2, 0.9, 0.5, 0.4])                       # reward tersembunyi Bernoulli
theta0 = np.array([1.0, 0.0, -1.0, 0.5])                 # kebijakan awal condong ke jawaban A yang buruk
pi0 = softmax(theta0)


def var_bernoulli(th, b):
    """trace Var[(r − b)(e_a − π)] eksak, r ~ Bernoulli(p_a): Σ π_a E[(r−b)²|a] ‖e_a − π‖² − ‖E g‖²."""
    q = softmax(th)
    E2 = sum(q[a] * (p[a] * (1 - b) ** 2 + (1 - p[a]) * b ** 2) * ((np.eye(4)[a] - q) ** 2).sum() for a in range(4))
    Eg = q * (p - q @ p)
    return E2 - (Eg ** 2).sum()


print("\n== bandit empat jawaban: p =", p, " theta0 =", theta0)
print("pi0 =", pi0, " E[R] =", round(pi0 @ p, 6))
print(f"trace varians eksak di theta0: tanpa baseline {var_bernoulli(theta0, 0):.6f}, b = E[R] {var_bernoulli(theta0, pi0 @ p):.6f}")


def reinforce(seed=24, lr=0.5, steps=400, baseline=False):
    rng, th, b, log, R = Rng(seed), theta0.copy(), 0.0, [], []
    for t in range(steps):
        q = softmax(th)
        u1 = rng.uniform()
        a = int(np.searchsorted(np.cumsum(q), u1, side="right"))   # rollout: indeks pertama dengan u1 < cumsum
        u2 = rng.uniform()
        rew = 1.0 if u2 < p[a] else 0.0                            # penilai: hanya ia yang tahu p
        bb = b if baseline else 0.0
        th = th + lr * (rew - bb) * (np.eye(4)[a] - q)             # (r − b) · ∇ log π(a)
        if baseline:
            b = 0.9 * b + 0.1 * rew                            # rata-rata bergerak, awal 0
        if t < 5:
            log.append((t, round(u1, 6), "ABCD"[a], round(u2, 6), int(rew), round(bb, 3)))
        R.append(rew)
    return th, log, np.mean(R[-100:])


for bl in (False, True):
    th, log, mr = reinforce(baseline=bl)
    print(f"\nREINFORCE seed 24, lr 0,5, {'baseline EMA 0,9' if bl else 'tanpa baseline'}")
    print("  lima langkah pertama (langkah, u1, jawaban, u2, reward, b):", log)
    print("  pi sesudah 400 langkah:", softmax(th), " reward rata-rata 100 langkah terakhir:", mr)
