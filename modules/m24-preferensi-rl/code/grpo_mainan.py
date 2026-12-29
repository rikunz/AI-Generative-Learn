"""[dijalankan] GRPO tabular, advantage kelompok, peluang kelompok seragam, clip PPO, dan estimator KL k3 (numpy).

Satu kebijakan softmax per soal atas token jawaban 0..9, pemeriksa otomatis, RNG mulberry32 (llm_mini.rng.Rng)
dengan urutan pengambilan sama seperti lab-grpo (SIM.grpo di browser), jadi angkanya cocok sampai digit terakhir.
Tidak ada model neural. Jalankan dari folder modul:
    ..\\..\\.work\\venv\\Scripts\\python.exe code\\grpo_mainan.py
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "..", "project"))
from llm_mini.rng import Rng  # noqa: E402

np.set_printoptions(precision=6, suppress=True)


def softmax(z):
    e = np.exp(z - z.max())
    return e / e.sum()


def advantage(r, mode="trl"):
    """'trl' = (r − mean)/(std n−1 + 1e−4); 'pop' = std populasi; 'none' = r − mean. Kelompok seragam → 0."""
    r = np.asarray(r, float)
    a = r - r.mean()
    if mode == "none":
        return a
    if mode == "pop":
        sd = r.std()
        return a / sd if sd > 0 else np.zeros_like(r)
    sd = r.std(ddof=1) if len(r) > 1 else 0.0
    return a / (sd + 1e-4)


print("== advantage kelompok (trl | populasi | tanpa skala)")
for r in ([1, 0, 0, 1, 0, 0, 0, 0], [1, 1, 1, 1], [0, 0.5, 1], [1, 0], [0.2, 0.9, 0.4, 0.9, 0.1, 0.5]):
    print(r, "\n   ", advantage(r), "|", advantage(r, "pop"), "|", advantage(r, "none"))

print("\n== P(kelompok seragam) = p^G + (1 - p)^G")
for p in (0.1, 0.3, 0.5):
    print(f"p = {p}:", "  ".join(f"G={G}: {p ** G + (1 - p) ** G:.6f}" for G in (2, 4, 8, 16, 64)))

print("\n== objektif ter-clip min(rho*A, clip(rho, 0,8; 1,2)*A)")
for rho, A in ((1.3, 1), (0.7, 1), (0.7, -1), (1.3, -1), (1.1, 1)):
    a, b = rho * A, np.clip(rho, 0.8, 1.2) * A
    print(f"rho {rho}, A {A:+d}: nilai {min(a, b):+.2f}  gradien mengalir: {'ya' if a <= b else 'tidak (cabang clip konstan)'}")

print("\n== estimator KL k3 = q - log q - 1, q = pi_ref/pi")
print("  ".join(f"q={q}: {q - np.log(q) - 1:.6f}" for q in (0.5, 0.9, 1.0, 1.1, 2.0)))

# ---------------------------------------------------------------- GRPO tabular (lab-grpo)
SOAL = [(1, 2), (3, 4), (2, 5), (4, 4), (6, 3), (0, 7)]
JAWAB = [a + b for a, b in SOAL]


def grpo(G=8, lr=0.5, seed=24, steps=60, mode="trl"):
    rng, th, no_sig, first, acc = Rng(seed), np.zeros((6, 10)), 0, None, {}
    for step in range(1, steps + 1):
        for q in range(6):
            pi = softmax(th[q])
            outs = [int(np.searchsorted(np.cumsum(pi), rng.uniform(), side="right")) for _ in range(G)]
            r = np.array([1.0 if o == JAWAB[q] else 0.0 for o in outs])
            flat = bool(np.all(r == r[0]))
            no_sig += flat
            A = np.zeros(G) if flat else advantage(r, mode)
            grad = sum(A[i] * (np.eye(10)[outs[i]] - pi) for i in range(G)) / G      # on-policy: rasio = 1
            th[q] += lr * grad
            if step == 1 and q == 1:
                first = (outs, r, A, grad)
        if step in (1, 5, 10, 20, 40, 60):
            acc[step] = np.mean([softmax(th[k])[JAWAB[k]] for k in range(6)])
    return acc, no_sig, first


print("\n== GRPO tabular, lr 0,5, seed 24, 60 langkah x 6 soal")
for G in (2, 8, 16):
    acc, ns, first = grpo(G)
    print(f"G = {G:2d}: akurasi harapan sesudah langkah 1/5/10/20/40/60 =",
          " ".join(f"{acc[s]:.4f}" for s in (1, 5, 10, 20, 40, 60)), f"| kelompok tanpa sinyal {ns}/360")
    if G == 8:
        outs, r, A, grad = first
        print("   langkah 0, soal 3 + 4: jawaban", outs, "reward", r.astype(int).tolist())
        print("   advantage", A, "\n   gradien theta", grad)
