"""angka_m37.py — semua angka turunan yang dikutip prosa M37, dihitung ulang dari rumus.

[dijalankan] Python 3.12 + numpy 2.5.5. Bukan training. Bagian:
  1. galat bertumpuk e_n = eps·(lam^n - 1)/(lam - 1) vs simulasi rekursi e_{k+1} = lam·e_k + eps
  2. 867 parameter controller World Models (Ha & Schmidhuber 2018)
  3. hitungan token aksi (D·f, D·H, log2 B) dan contoh kecepatan OpenVLA
  4. flow matching mainan: kecepatan optimal analitik, 1 vs 2 vs 10 langkah Euler pada data dua mode
  5. skala data robot dibanding token pretraining LLM (asumsi dinyatakan)

Jalankan dari folder modul:
  ..\\..\\.work\\venv\\Scripts\\python.exe code\\angka_m37.py
"""
from __future__ import annotations

import math

import numpy as np


def galat_tertutup(eps: float, lam: float, n: int) -> float:
    return eps * n if lam == 1 else eps * (lam ** n - 1) / (lam - 1)


def galat_simulasi(eps: float, lam: float, n: int) -> float:
    e = 0.0
    for _ in range(n):
        e = lam * e + eps
    return e


def v_star(x: float, tau: float, modes=(-0.5, 0.5)) -> float:
    """Kecepatan optimal flow matching E[A - eps | A_tau = x] untuk data dua mode berpeluang sama.
    A_tau = tau·A + (1 - tau)·eps, eps ~ N(0, 1)  ->  A_tau | A ~ N(tau·A, (1 - tau)^2)."""
    m = np.array(modes)
    s = 1.0 - tau
    w = np.exp(-(x - tau * m) ** 2 / (2 * s ** 2))
    w /= w.sum()
    return float(np.sum(w * (m - (x - tau * m) / s)))       # E[eps | x, A] = (x - tau·A)/s


def euler(x0: float, steps: int) -> float:
    x, d = x0, 1.0 / steps
    for k in range(steps):
        x += d * v_star(x, k * d)
    return x


def main() -> None:
    print("1) galat bertumpuk (rumus = simulasi sampai 1e-9):")
    for eps, lam in [(0.01, 1.1), (0.01, 1.0), (0.01, 0.9), (0.01, 1.2), (0.02, 1.05)]:
        row = []
        for n in [1, 5, 10, 20, 50]:
            c, s = galat_tertutup(eps, lam, n), galat_simulasi(eps, lam, n)
            assert abs(c - s) < 1e-9 * max(1.0, abs(c))
            row.append(f"n={n}: {c:.6g}")
        print(f"   eps={eps} lam={lam}: " + "; ".join(row))
    n = 0
    while galat_tertutup(0.01, 1.1, n) <= 0.1:
        n += 1
    print(f"   lam=1.1, eps=0.01: galat pertama > 0.1 pada n = {n} (e = {galat_tertutup(0.01, 1.1, n):.6f});",
          f"1.1**10 = {1.1 ** 10:.6f}; batas lam=0.9: {0.01 / (1 - 0.9):.6f}")
    lam, eps, s_nyata, s_model = 1.1, 0.01, 0.5, 0.5        # sistem linear nyata vs model berbias +eps
    for t in range(10):
        a = 0.1 * math.sin(t)
        s_nyata = lam * s_nyata + a
        s_model = lam * s_model + a + eps
    print(f"   cek sistem linear s' = 1.1 s + a, model berbias +0.01, n=10: selisih {s_model - s_nyata:.6f}")

    print("2) controller World Models: (32 + 256)·3 + 3 =", (32 + 256) * 3 + 3)

    print("3) token aksi: D=7 f=50 ->", 7 * 50, "token/detik; D=14 f=50 ->", 14 * 50,
          "| OpenVLA ~6 Hz x 7 token =", 6 * 7, "token/detik | log2(256) =", math.log2(256),
          "bit | galat maks B=256 [-1,1] =", 2 / (2 * 256), "| D·H untuk D=7, H=50 =", 7 * 50)

    print("4) flow matching mainan, data A in {-0.5, +0.5}:")
    A, e0 = 0.8, -1.2
    x = e0
    for _ in range(10):
        x += 0.1 * (A - e0)                                  # target tunggal: kecepatan konstan A - eps = 2
    print(f"   target tunggal A=0.8, eps=-1.2: kecepatan {A - e0:.1f}, 10 langkah Euler -> {x:.6f}")
    x0s = [-1.0, -0.2, 0.3, 1.5]
    for steps in [1, 2, 10]:
        print(f"   {steps:2d} langkah Euler dari x0={x0s} ->", [round(euler(v, steps), 4) + 0.0 for v in x0s])

    print("5) skala data (asumsi 50 Hz, 14 token naif per langkah):")
    for nama, jam in [("DROID 350 jam", 350), ("pi0 ±10.000 jam", 10_000), ("GR00T 2 teleop 23.500 jam", 23_500),
                      ("GEN-0 270.000 jam", 270_000)]:
        langkah = jam * 3600 * 50
        print(f"   {nama}: {langkah:.3e} langkah, {langkah * 14:.3e} token")
    print(f"   36T / token pi0 = {36e12 / (10_000 * 3600 * 50 * 14):.1f}x")


if __name__ == "__main__":
    main()
