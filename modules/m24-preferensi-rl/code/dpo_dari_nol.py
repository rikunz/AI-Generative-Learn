"""[dijalankan] Reward model Bradley–Terry dan DPO dari nol dengan numpy, termasuk cek "DPO mendarat di optimum RLHF".

Angka dicocokkan dengan R24 §2.3–§2.4, §7.2 dan dengan lab-dpo (SIM.dpo di browser memakai algoritma yang sama).
Tidak ada model neural; kebijakan kategorikal lima jawaban, gradient descent pada loss DPO harapan.
Jalankan dari folder modul:
    ..\\..\\.work\\venv\\Scripts\\python.exe code\\dpo_dari_nol.py
"""
import numpy as np

np.set_printoptions(precision=6, suppress=True)
sig = lambda z: 1.0 / (1.0 + np.exp(-z))                    # noqa: E731
logsig = lambda z: -np.logaddexp(0.0, -z)                    # noqa: E731  log σ(z) yang stabil


def softmax(z):
    e = np.exp(z - z.max())
    return e / e.sum()


# ---------------------------------------------------------------- 1. loss reward model Bradley–Terry
print("== Bradley-Terry")
for rw, rl in ((1.2, 0.4), (0.8, 0.8), (0.4, 1.2)):
    print(f"r_w {rw}, r_l {rl}: P(w menang) = {sig(rw - rl):.6f}  loss = {-logsig(rw - rl):.6f}  "
          f"dL/dr_w = {-(1 - sig(rw - rl)):.6f}")

# ---------------------------------------------------------------- 2. DPO satu pasangan
print("\n== DPO satu pasangan: log pi_ref (w, l) = (-12; -11), log pi_theta = (-11,5; -11,8)")
lr_w, lr_l = -11.5 - (-12.0), -11.8 - (-11.0)
for beta in (0.1, 0.01, 0.5, 1.0):
    z = beta * (lr_w - lr_l)
    print(f"beta {beta}: z = {z:.4f}  loss = {-logsig(z):.6f}  reward implisit = ({beta * lr_w:.4f}; {beta * lr_l:.4f})  "
          f"bobot gradien sigma(-z) = {sig(-z):.6f}")

# ---------------------------------------------------------------- 3. solusi optimal objektif ber-KL
theta_ref = np.array([1.0, 0.5, 0.0, -0.5, -1.0])
pi_ref = softmax(theta_ref)
r_star = np.array([0.0, 1.0, 0.5, -0.5, 1.5])               # reward tersembunyi; jawaban terbaik E paling jarang
print("\n== kebijakan acuan dan reward tersembunyi")
print("pi_ref =", pi_ref, " r* =", r_star)


def J(pi, beta):
    return pi @ r_star - beta * (pi * np.log(pi / pi_ref)).sum()


rng = np.random.default_rng(0)
for beta in (0.5,):
    w = pi_ref * np.exp(r_star / beta)
    pi_star = w / w.sum()
    best = max(J(softmax(np.log(pi_star) + 0.3 * rng.standard_normal(5)), beta) for _ in range(2000))
    print(f"beta {beta}: J(pi*) = {J(pi_star, beta):.6f} = beta log Z = {beta * np.log(w.sum()):.6f}; "
          f"terbaik dari 2000 gangguan acak = {best:.6f}")

# ---------------------------------------------------------------- 4. GD pada loss DPO harapan → optimum RLHF
pairs = [(i, j) for i in range(5) for j in range(i + 1, 5)]


def run(beta, hard=False, steps=3000, eta=1.0):
    th = np.log(pi_ref).copy()
    lab = [(1.0 if r_star[i] > r_star[j] else 0.0 if r_star[i] < r_star[j] else 0.5) if hard else sig(r_star[i] - r_star[j])
           for i, j in pairs]
    for _ in range(steps):
        g = np.zeros(5)
        for (i, j), p in zip(pairs, lab):
            d = (th[i] - np.log(pi_ref[i])) - (th[j] - np.log(pi_ref[j]))       # selisih log-rasio
            dLdd = -beta * (p * sig(-beta * d) - (1 - p) * sig(beta * d))
            g[i] += dLdd
            g[j] -= dLdd
        th -= (eta / beta) * g / len(pairs)                                     # lr = η/β
    pi = softmax(th)
    L = 0.0
    for (i, j), p in zip(pairs, lab):
        d = (th[i] - np.log(pi_ref[i])) - (th[j] - np.log(pi_ref[j]))
        L += -(p * logsig(beta * d) + (1 - p) * logsig(-beta * d))
    return pi, L / len(pairs), (pi * np.log(np.maximum(pi, 1e-300) / pi_ref)).sum()


print("\n== label lunak p_ij = sigma(r*_i - r*_j), 3.000 langkah, lr = 1/beta")
for beta in (0.1, 0.5, 1.0):
    pi, L, kl = run(beta)
    w = pi_ref * np.exp(r_star / beta)
    opt = w / w.sum()
    implicit = beta * np.log(pi / pi_ref) - r_star
    print(f"beta {beta}: pi = {pi}  max|pi - pi_ref e^(r/beta)/Z| = {np.abs(pi - opt).max():.1e}  KL = {kl:.6f}  "
          f"loss = {L:.6f}  reward implisit - r* = {implicit.mean():.6f} (sebaran {implicit.std():.1e})")
print("\n== label keras (deterministik)")
for beta in (0.1, 1.0):
    pi, L, kl = run(beta, hard=True)
    print(f"beta {beta}: pi = {pi}  KL = {kl:.6f}  loss = {L:.6f}")
print("\noptimum per pasangan dengan label lunak p = 0,7: beta * Delta* = logit(0,7) =", round(np.log(0.7 / 0.3), 4))
for beta in (0.1, 0.5, 1.0):
    d = np.log(0.7 / 0.3) / beta
    print(f"  beta {beta}: Delta* = {d:.4f} (rasio peluang relatif x{np.exp(d):,.0f})")
