"""statistik_gerbang.py — semua hitungan wajib M46 dalam satu skrip:
  A. ambang tertandai dan MDE gerbang regresi (tak berpasangan vs berpasangan);
  B. peluang GAGAL eksak empat aturan gerbang + simulasi mulberry32 (seed 46, sama dengan lab);
  C. gerbang tiga hasil (GAGAL / RAGU / LOLOS) dan n* = 4 z² d / m²;
  D. gagal palsu yang menumpuk 1 − (1 − α)^k;
  E. ukuran kanari untuk mendeteksi kenaikan laju keluhan a → b, aturan tiga;
  F. anggaran bulanan dengan dan tanpa routing / cache;
  G. estimasi compute capstone (6ND / F).

Modul M46 · tingkat verifikasi: [dijalankan] (numpy 2.5.5, scipy 1.18.1; ±5–15 detik di CPU).
Jalankan dari folder modul:  python code/statistik_gerbang.py
Rancangan dan angka acuan: research/R46-llmops-capstone.md §2.3, §2.5, §2.7, §7.2, §7.5.
"""
import math
import sys
from pathlib import Path

import numpy as np
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "project"))
from llm_mini.rng import Rng  # noqa: E402

Z = 1.959964                     # z dua sisi 95% (dibulatkan seperti di lab dan test_eval_gate.py)
Z80 = stats.norm.ppf(0.80)       # 0,841621: power 80%
RULES = ["naif", "toleransi", "ci", "noninf"]


def cells(pB, delta, d):
    """Peluang empat sel berpasangan: p11 (keduanya benar), p10 (hanya dasar), p01 (hanya kandidat), p00."""
    p10, p01 = (d - delta) / 2, (d + delta) / 2
    p11 = pB - p10
    p00 = 1 - p11 - p10 - p01
    assert min(p10, p01, p11, p00) >= -1e-12, "kombinasi pB, delta, d tidak valid"
    return p11, p10, p01, p00


def decide_vec(rule, n, b, c, tau=0.02, m=0.03, z=Z):
    """Keputusan gerbang untuk array b, c (selisih = (c − b)/n, SE berpasangan dengan pembagi n − 1)."""
    diff = (c - b) / n
    var = ((b + c) - n * diff * diff) / (n - 1)
    se = np.sqrt(np.maximum(var, 0.0) / n)
    lo, hi = diff - z * se, diff + z * se
    if rule == "naif":
        return np.where(c < b, "GAGAL", "LOLOS")
    if rule == "toleransi":
        return np.where(diff < -tau, "GAGAL", "LOLOS")
    if rule == "ci":
        return np.where(hi < 0, "GAGAL", "LOLOS")
    if rule == "noninf":
        return np.where(lo > -m, "LOLOS", "GAGAL")
    if rule == "tiga":
        return np.where(hi < 0, "GAGAL", np.where(lo > -m, "LOLOS", "RAGU"))
    raise ValueError(rule)


def exact(n, pB, delta, d, rule):
    """Peluang setiap keputusan, eksak: K = b + c ~ Bin(n, d), lalu b | K ~ Bin(K, p10/d)."""
    _, p10, _, _ = cells(pB, delta, d)
    pk = stats.binom.pmf(np.arange(n + 1), n, d)
    out = {}
    for K in range(n + 1):
        if pk[K] < 1e-15:
            continue
        b = np.arange(K + 1)
        w = pk[K] * stats.binom.pmf(b, K, p10 / d)
        keps = decide_vec(rule, n, b, K - b)
        for kep in np.unique(keps):
            out[str(kep)] = out.get(str(kep), 0.0) + float(w[keps == kep].sum())
    return out


def simulate(n, pB, delta, d, R=1000, seed=46):
    """Satu aliran Rng(seed) untuk semua run (urut run lalu soal); satu uniform per soal."""
    p11, p10, p01, _ = cells(pB, delta, d)
    t1, t2 = p11, p11 + p10
    t3 = t2 + p01
    rng, bs, cs, run1 = Rng(seed), [], [], None
    for _ in range(R):
        b = c = keduanya = 0
        for _ in range(n):
            u = rng.uniform()
            if u < t1:
                keduanya += 1
            elif u < t2:
                b += 1
            elif u < t3:
                c += 1
        if run1 is None:
            run1 = (keduanya, b, c, n - keduanya - b - c)
        bs.append(b); cs.append(c)
    return np.array(bs), np.array(cs), run1


print("A. Ambang tertandai dan MDE80 (poin persentase), p = 0,8")
print("     n   ambang_tb  mde80_tb  ambang_b(d=0,10)  mde80_b(d=0,10)")
for n in (50, 100, 200, 500, 1000, 2000):
    se_u, se_b = math.sqrt(2 * 0.8 * 0.2 / n), math.sqrt(0.10 / n)
    print(f"  {n:5d}   {100 * Z * se_u:7.2f}   {100 * (Z + Z80) * se_u:7.2f}   {100 * Z * se_b:12.2f}   {100 * (Z + Z80) * se_b:13.2f}")

print("\nB. P(GAGAL) eksak dan simulasi (seed 46, R 1.000), tau 0,02, m 0,03")
for n, pB, delta, d in [(200, .8, 0, .1), (200, .8, -.03, .1), (200, .8, -.05, .1), (1000, .8, 0, .1), (1000, .8, -.03, .1), (500, .7, .02, .2)]:
    ex = {r: exact(n, pB, delta, d, r).get("GAGAL", 0.0) for r in RULES}
    bs, cs, run1 = simulate(n, pB, delta, d)
    sim = {r: int((decide_vec(r, n, bs, cs) == "GAGAL").sum()) for r in RULES}
    print(f"  n {n:4d} pB {pB} delta {delta:+.2f} d {d}: eksak " + " / ".join(f"{ex[r]:.4f}" for r in RULES)
          + "  sim " + " / ".join(str(sim[r]) for r in RULES) + f"  run1 {run1}")

print("\n   Kurva OC n 200 (P GAGAL naif / toleransi / ci / noninf):")
for delta in (-0.05, -0.03, -0.01, 0.0, 0.01, 0.02):
    print(f"   delta {delta:+.2f}: " + " / ".join(f"{exact(200, .8, delta, .1, r).get('GAGAL', 0.0):.4f}" for r in RULES))

print("\nC. Gerbang tiga hasil (m 0,03): eksak GAGAL / RAGU / LOLOS dan simulasi seed 46")
for n, delta in [(200, 0), (200, -0.03), (1000, 0), (1000, -0.03), (2000, 0), (2000, -0.03)]:
    ex = exact(n, .8, delta, .1, "tiga")
    bs, cs, _ = simulate(n, .8, delta, .1)
    k = decide_vec("tiga", n, bs, cs)
    print(f"  n {n:4d} delta {delta:+.2f}: eksak {ex.get('GAGAL', 0):.4f} / {ex.get('RAGU', 0):.4f} / {ex.get('LOLOS', 0):.4f}"
          f"  sim {int((k == 'GAGAL').sum())} / {int((k == 'RAGU').sum())} / {int((k == 'LOLOS').sum())}")
print(f"  n* = 4 z^2 d / m^2 = {4 * Z ** 2 * 0.10 / 0.03 ** 2:.1f}  (d 0,10, m 0,03)")

print("\nD. Gagal palsu menumpuk 1 - (1 - a)^k")
for k in (10, 20, 52):
    print(f"  a 0,05, k {k}: {1 - 0.95 ** k:.4f}")
a_naif = exact(200, .8, 0, .1, "naif")["GAGAL"]
print(f"  gerbang naif a = {a_naif:.4f}, k 20: {1 - (1 - a_naif) ** 20:.6f}")


def n_kanari(a, b, k, alpha=0.05, power=0.8, satu_sisi=True):
    """Kanari n_t dengan kontrol n_c = k·n_t; uji dua proporsi (rumus §2.7)."""
    za = stats.norm.ppf(1 - alpha) if satu_sisi else stats.norm.ppf(1 - alpha / 2)
    zb = stats.norm.ppf(power)
    pbar = (b + k * a) / (1 + k)
    return (za * math.sqrt(pbar * (1 - pbar) * (1 + 1 / k)) + zb * math.sqrt(b * (1 - b) + a * (1 - a) / k)) ** 2 / (b - a) ** 2


print("\nE. Ukuran kanari (alpha 0,05 satu sisi, power 80%)")
for a, b in [(0.005, 0.010), (0.010, 0.015), (0.020, 0.030), (0.010, 0.012), (0.050, 0.060)]:
    print(f"  {a:.3f} -> {b:.3f}: sama {math.ceil(n_kanari(a, b, 1))}, 2-sisi {math.ceil(n_kanari(a, b, 1, satu_sisi=False))}, "
          f"kanari 5% {math.ceil(n_kanari(a, b, 19))}, kanari 1% {math.ceil(n_kanari(a, b, 99))}")
for f, k in ((0.05, 19), (0.01, 99)):
    nt = n_kanari(0.005, 0.010, k)
    print(f"  100.000 permintaan/hari, kanari {f:.0%}: {math.ceil(nt)} permintaan -> {nt / (f * 100_000):.2f} hari")
for n in (300, 1000):
    print(f"  aturan tiga n {n}: 3/n = {3 / n:.4f}, eksak 1 - 0,05^(1/n) = {1 - 0.05 ** (1 / n):.4f}")

print("\nF. Anggaran bulanan: 1 juta permintaan, 3.000 token masuk, 500 keluar (harga daftar 24 Des 2026)")
HARGA = {"opus-5-6": (4.00, 20.00, 0.05), "sonnet-5-6": (2.00, 10.00, 0.05), "haiku-5-5": (0.10, 0.50, 0.10)}


def per_req(m, tin, tout, cached=0):
    pin, pout, baca = HARGA[m]
    return ((tin - cached) * pin + cached * pin * baca + tout * pout) / 1e6


V = 1_000_000
opus, haiku = per_req("opus-5-6", 3000, 500), per_req("haiku-5-5", 3000, 500)
route = 0.7 * haiku + 0.3 * opus + 0.7 * 0.1 * opus
opus_c, haiku_c = per_req("opus-5-6", 3000, 500, 2000), per_req("haiku-5-5", 3000, 500, 2000)
route_c = 0.7 * haiku_c + 0.3 * opus_c + 0.7 * 0.1 * opus_c
for nama, c in [("semua Opus 5.6", opus), ("semua Sonnet 5.6", per_req("sonnet-5-6", 3000, 500)), ("semua Haiku 5.5", haiku),
                ("routing 70% Haiku, eskalasi 10%", route), ("Opus + cache prefiks 2.000", opus_c), ("routing + cache", route_c),
                ("Opus, batas keluaran 300", per_req("opus-5-6", 3000, 300)), ("Opus via Batch (-50%)", opus * 0.5)]:
    print(f"  {nama:34s} ${c:.6f}/permintaan  ${V * c:>9,.0f}/bulan")
print(f"  hemat routing vs Opus: {1 - route / opus:.1%}")
# cek silang dengan kalkulator M45 (project/llm_mini/cost.py + aset harga-snapshot, dibaca 24 Des 2026)
try:
    from llm_mini.cost import biaya_permintaan, muat_tabel
    T = muat_tabel(Path(__file__).resolve().parents[3] / "assets" / "models" / "harga-snapshot.js")
    c45 = lambda k, nb, nc: biaya_permintaan(T[k], nb, n_cache=nc, n_jawab=500).total
    o45, h45, oc45, hc45 = c45("claude-opus-5-6", 3000, 0), c45("claude-haiku-5-5", 3000, 0), c45("claude-opus-5-6", 1000, 2000), c45("claude-haiku-5-5", 1000, 2000)
    r45, rc45 = 0.7 * h45 + 0.3 * o45 + 0.07 * o45, 0.7 * hc45 + 0.3 * oc45 + 0.07 * oc45
    sama = all(abs(a - b) < 1e-12 for a, b in [(o45, opus), (h45, haiku), (r45, route), (rc45, route_c)])
    print(f"  cek silang cost.py M45: Opus {o45:.6f}, routing {r45:.6f}, routing + cache {rc45:.6f} -> sama: {sama}")
except Exception as e:  # cost.py atau aset belum ada
    print("  cek silang cost.py M45 dilewati:", e)

print("\nG. Estimasi compute capstone: jam = 6 N D / F")
for N, D, F, ket in [(1_874_688, 4e7, 52.7e9, "CPU kursus 52,7 GFLOP/s"), (124_439_808, 2.5e9, 989e12 * 0.4, "1x H100, MFU 0,40"),
                     (124_439_808, 2.5e9, 312e12 * 0.4, "1x A100, MFU 0,40"), (6_901_760, 3e7, 69.9e9, "CPU kursus 69,9 GFLOP/s")]:
    jam = 6 * N * D / F / 3600
    tambah = f"  biaya ${jam * 4.29:.2f}-${jam * 4.79:.2f}" if "H100" in ket else ""
    print(f"  N {N:>11,} D {D:.1e} ({ket}): {jam:.2f} jam{tambah}")
per_soal = 4.09 + 150 * 0.0277
print(f"  Capstone B CPU: {per_soal:.2f} dtk/soal -> 200 soal {200 * per_soal / 60:.1f} menit")
sae = 6 * (2 * 768 * 24576) * 1e8 + 2 * 124_439_808 * 1e8
print(f"  Capstone C SAE GPU: {sae:.3e} FLOP -> 1x A100 MFU 0,30: {sae / (312e12 * 0.30) / 60:.1f} menit")
