"""[dijalankan] M40 · Statistik evaluasi: rumus vs simulasi.

Galat baku akurasi, CI Wald vs Wilson, uji tak berpasangan vs berpasangan (korelasi dan hitungan diskordan),
McNemar eksak, ukuran sampel, MDE, banyak perbandingan, dan dua simulasi Monte Carlo (cakupan interval dan
korelasi soal). Angka acuan: research/R40-evaluasi.md §2.6 dan §7.1. Setiap hasil scipy dicocokkan dengan
project/llm_mini/eval.py (tanpa scipy) supaya rumus di proyek terbukti sama.

Jalankan dari modules/m40-evaluasi/:  ../../.work/venv/Scripts/python.exe -I code/statistik_eval.py
Waktu: ±2–6 detik (simulasi 20.000 + 4.000 ulangan). numpy 2.5.5, scipy 1.18.1.
"""
import math
import sys
from pathlib import Path

import numpy as np
from scipy import stats

sys.stdout.reconfigure(encoding="utf-8")   # -I mengabaikan PYTHONIOENCODING; teks memuat θ, ±, →
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "project"))
from llm_mini import eval as ev  # noqa: E402  (pemilik M40; tanpa scipy)

Z = stats.norm.ppf(0.975)


def wald(p, n, conf=0.95):
    se = math.sqrt(p * (1 - p) / n)
    h = stats.norm.ppf(1 - (1 - conf) / 2) * se
    return se, p - h, p + h


def wilson(k, n, conf=0.95):
    z = stats.norm.ppf(1 - (1 - conf) / 2)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def paired(n, b, c):
    """b = A-saja benar, c = B-saja benar; sisanya seri (sama-sama benar atau sama-sama salah)."""
    d = np.array([1] * b + [-1] * c + [0] * (n - b - c), float)
    m, se = d.mean(), d.std(ddof=1) / math.sqrt(n)
    return m, se, 2 * (1 - stats.norm.cdf(abs(m / se))), stats.binomtest(b, b + c, 0.5).pvalue


print("== A. galat baku dan CI 95% pada p = 0,70")
for n in (100, 500, 2000):
    se, lo, hi = wald(0.70, n)
    wl, wh = wilson(round(0.7 * n), n)
    assert abs(ev.wilson(round(0.7 * n), n)[0] - wl) < 1e-12
    print(f" n={n:5d}  SE {se:.6f}  Wald [{lo:.4f}, {hi:.4f}] (±{Z * se * 100:.2f} poin)  Wilson [{wl:.4f}, {wh:.4f}]")
for n in (100, 500, 2000):
    print(f" p=0,5 (terlebar): n={n:5d}  ±{Z * math.sqrt(.25 / n) * 100:.2f} poin")
se, lo, hi = wald(0.968, 198)
print(f" GPQA Diamond n=198 p=0,968: SE {se:.4f}  ±{Z * se * 100:.2f} poin")
k = 5
print(f" n kecil (20 soal, 5 benar = 25%): Wald [{wald(.25, 20)[1]:.3f}, {wald(.25, 20)[2]:.3f}]  "
      f"Wilson [{wilson(5, 20)[0]:.3f}, {wilson(5, 20)[1]:.3f}]  stderr lm-eval {ev.stderr_lm_eval([1] * 5 + [0] * 15):.4f}")

print("== B. simulasi cakupan (berapa persen interval 95% memuat p sebenarnya)")
r = np.random.default_rng(0)
ph = r.binomial(100, 0.7, 20000) / 100
cov = np.mean(np.abs(ph - 0.7) <= Z * np.sqrt(ph * (1 - ph) / 100))
print(f" Wald n=100 p=0,7: {cov:.4f}")
k20 = r.binomial(20, 0.9, 20000)
ph20 = k20 / 20
cov_w = np.mean(np.abs(ph20 - 0.9) <= Z * np.sqrt(ph20 * (1 - ph20) / 20))
wl = np.array([wilson(int(kk), 20) for kk in k20])
cov_wi = np.mean((wl[:, 0] <= 0.9) & (0.9 <= wl[:, 1]))
print(f" n=20 p=0,9: Wald {cov_w:.4f} vs Wilson {cov_wi:.4f}")

print("== C. pertanyaan pemandu: A 71,2 vs B 70,4")
for n in (500, 2000):
    sa, sb = math.sqrt(.712 * .288 / n), math.sqrt(.704 * .296 / n)
    sd = math.hypot(sa, sb)
    zz = 0.008 / sd
    p = 2 * (1 - stats.norm.cdf(zz))
    dc = ev.diff_ci(.712, .704, n)
    assert abs(dc["se"] - sd) < 1e-12
    print(f" n={n}: SE_A {sa:.5f} SE_B {sb:.5f} SE_selisih {sd:.5f} z {zz:.3f} p {p:.3f} "
          f"CI [{(0.008 - Z * sd) * 100:+.2f}; {(0.008 + Z * sd) * 100:+.2f}] poin")
sa, sb = math.sqrt(.712 * .288 / 500), math.sqrt(.704 * .296 / 500)
for rho in (0.0, 0.5, 0.8):
    se = math.sqrt(sa * sa + sb * sb - 2 * rho * sa * sb)
    zz = 0.008 / se
    print(f" n=500 berpasangan rho={rho}: SE {se:.6f} z {zz:.3f} p {2 * (1 - stats.norm.cdf(zz)):.3f} "
          f"CI [{(0.008 - Z * se) * 100:+.2f}; {(0.008 + Z * se) * 100:+.2f}] poin")
print(f" ambang selisih n=500: cek tumpang-tindih 1,96(SE_A+SE_B) = {Z * (sa + sb) * 100:.2f} poin | "
      f"tak berpasangan {Z * math.hypot(sa, sb) * 100:.2f} | berpasangan rho 0,5 "
      f"{Z * math.sqrt(sa * sa + sb * sb - sa * sb) * 100:.2f}")

print("== D. berpasangan dari hitungan diskordan + McNemar eksak")
for (n, b, c) in [(500, 22, 18), (2000, 88, 72), (2000, 60, 44), (10000, 440, 360), (2000, 15, 5)]:
    m, se, p, pm = paired(n, b, c)
    a = [1] * b + [0] * c + [1] * (n - b - c)
    bb = [0] * b + [1] * c + [1] * (n - b - c)
    pd = ev.paired_diff(a, bb)
    assert abs(pd["se"] - se) < 1e-12 and abs(pd["p_mcnemar"] - pm) < 1e-12
    print(f" n={n:5d} b={b:3d} c={c:3d}: selisih {m:.4f} SE {se:.5f} CI [{m - Z * se:+.4f}; {m + Z * se:+.4f}] "
          f"p normal {p:.3f} McNemar {pm:.3f}")

print("== E. simulasi dua model yang berbagi 'kemudahan' soal (n = 500, 4.000 ulangan)")
r = np.random.default_rng(1)
n, reps = 500, 4000
diffs, se_pair, se_unp = [], [], []
for _ in range(reps):
    x = r.uniform(0, 1, n)
    a = r.uniform(size=n) < np.clip(x + 0.21, 0, 1)
    b = r.uniform(size=n) < np.clip(x + 0.20, 0, 1)
    d = a.astype(float) - b.astype(float)
    diffs.append(d.mean())
    se_pair.append(d.std(ddof=1) / math.sqrt(n))
    se_unp.append(math.sqrt(a.mean() * (1 - a.mean()) / n + b.mean() * (1 - b.mean()) / n))
print(f" SD empiris selisih {np.std(diffs):.5f} | rata-rata SE berpasangan {np.mean(se_pair):.5f} | "
      f"rata-rata SE tak berpasangan {np.mean(se_unp):.5f}")

print("== F. ukuran sampel untuk selisih 1 poin (alfa 0,05 dua sisi, power 0,80)")
zs = stats.norm.ppf(0.975) + stats.norm.ppf(0.80)
print(f" (z_0,025 + z_0,20)^2 = {zs ** 2:.4f}")
for d in (0.01, 0.02, 0.05):
    row = [ev.sample_size(0.70, d, rho) for rho in (0.0, 0.3, 0.5, 0.7)]
    print(f" delta {d * 100:.0f} poin: tak berpasangan {row[0]} | rho 0,3 {row[1]} | rho 0,5 {row[2]} | rho 0,7 {row[3]}")
print(f" cek contoh Miller (varians 1/9, delta 0,03): {zs ** 2 * (1 / 9) / 0.03 ** 2:.1f}")
for n in (200, 500, 2000, 10000):
    print(f" MDE n={n:5d}: tak berpasangan {ev.mde(.7, n) * 100:.2f} poin | berpasangan rho 0,5 {ev.mde(.7, n, .5) * 100:.2f} poin")

print("== G. banyak perbandingan dan resampling")
for m in (1, 5, 10, 20):
    print(f" m={m:2d}: peluang minimal satu positif palsu 1-0,95^m = {1 - 0.95 ** m:.3f} | Bonferroni alfa/m = {0.05 / m:.4f}")
for K in (1, 2, 4, 16):
    print(f" resampling K={K:2d}: Var relatif (1 + 2/K)/3 = {(1 + 2 / K) / 3:.3f}")

print("== H. pass@k (penaksir tak bias Chen dkk. 2021)")
for (nn, c, kk) in [(10, 3, 1), (10, 3, 5), (10, 3, 10)]:
    print(f" n={nn} c={c} k={kk}: 1 - C({nn - c},{kk})/C({nn},{kk}) = {1 - math.comb(nn - c, kk) / math.comb(nn, kk):.4f}")
