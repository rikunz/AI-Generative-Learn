"""Rumus harness M33 dicocokkan dengan simulasi/Monte Carlo (kode pendamping).  [dijalankan]

Jalankan dari folder ini:  python rumus_harness.py
Semua angka di halaman bagian checkpoint, anggaran, verifikasi, dan biaya berasal dari skrip ini.
Hanya stdlib + llm_mini.rng (replika mulberry32 yang sama dengan SIM.rng di browser).
"""
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "project"))
from llm_mini.rng import Rng  # noqa: E402


def judul(t):
    print("\n== " + t)


# ------------------------------------------------------------------ 1. kerja hilang per gangguan
judul("kerja hilang harapan (gangguan seragam di [0, D))")
D, k, L = 55.0, 16, 4
print(f"satu jalur : tulis di akhir {D / 2:g} mnt, bertahap k={k} {D / (2 * k):g} mnt")
print(f"{L} jalur    : tulis di akhir {L * D / 2:g} menit-agent, bertahap {L * D / (2 * k):g} menit-agent")


# ------------------------------------------------------------------ 2. waktu harapan dengan interupsi Poisson
def E_ulang(delta, lam):
    """Waktu harapan menyelesaikan segmen delta yang harus diulang dari awal bila terputus."""
    return (math.exp(lam * delta) - 1) / lam


def mc(D, lam, k, trials, seed=7):
    """Monte Carlo: k segmen, tiap segmen diulang sampai lolos tanpa interupsi (mulai ulang seketika)."""
    r = Rng(seed).uniform
    seg, tot = D / k, 0.0
    for _ in range(trials):
        t = 0.0
        for _s in range(k):
            while True:
                x = -math.log(1 - r()) / lam      # waktu sampai interupsi berikutnya
                if x >= seg:
                    t += seg
                    break
                t += x                           # kerja segmen ini hilang; ulang segmen
        tot += t
    return tot / trials


judul("E = k (e^(lambda D/k) - 1) / lambda, D = 32 mnt, lambda = 1/60 per mnt")
for kk in (1, 4, 16):
    print(f"k={kk:>2}: rumus {kk * E_ulang(32 / kk, 1 / 60):.3f}  Monte Carlo (100.000 percobaan) {mc(32.0, 1 / 60, kk, 100_000):.3f}")

lam, D = 1 / 60, 32.0
print(f"pendekatan lambda kecil: tambahan tanpa checkpoint ~ lambda D^2/2 = {lam * D * D / 2:.2f} mnt "
      f"(eksak {E_ulang(D, lam) - D:.2f}); k=16 ~ {lam * D * D / 32:.3f} (eksak {16 * E_ulang(D / 16, lam) - D:.3f})")

# ------------------------------------------------------------------ 3. interval checkpoint optimum (Young 1974)
judul("Young: delta* = sqrt(2 C M)")
for C, M in [(0.5, 120), (0.5, 30), (0.05, 120), (2, 100)]:
    print(f"C={C:g} M={M:g} -> {math.sqrt(2 * C * M):.2f} mnt")

# ------------------------------------------------------------------ 4. jam-dinding N tugas di L jalur
judul("T = ceil(N/L)(d + d2), idle = L*T - N(d + d2)")
for N, L, d, d2 in [(8, 4, 30, 25), (6, 4, 30, 25), (10, 4, 30, 25), (8, 2, 140, 40), (47, 2, 140, 40), (47, 4, 140, 40)]:
    T = math.ceil(N / L) * (d + d2)
    print(f"N={N:>2} L={L} d={d} d2={d2}: T = {T:g} mnt ({T / 60:g} jam), idle {L * T - N * (d + d2):g} menit-jalur")
print(f"varian kolam verifikator terpisah: ceil(8/4)*30 + 25 = {math.ceil(8 / 4) * 30 + 25}")
print(f"batas Graham N=8 tugas 55 mnt, L=4: W/L + (1 - 1/L) p_max = {8 * 55 / 4 + (1 - 1 / 4) * 55:g}")

# bootstrap makespan dari 13 durasi riset AI Voice (+ verifikasi 25 mnt), penjadwalan daftar
riset_av = [35, 30, 27, 27, 30, 30, 25, 25, 31, 31, 29, 27, 39]
rnd = Rng(2026).uniform
for N in (4, 8):
    acc = []
    for _ in range(20_000):
        lanes = [0.0] * 4
        for _ in range(N):
            j = min(range(4), key=lambda i: (lanes[i], i))
            lanes[j] += riset_av[int(rnd() * len(riset_av))] + 25
        acc.append(max(lanes))
    acc.sort()
    mean = sum(acc) / len(acc)
    print(f"bootstrap N={N} L=4: rata-rata {mean:.1f}, p90 {acc[int(0.9 * len(acc))]:.1f}, "
          f"rumus dengan rata-rata {math.ceil(N / 4) * (sum(riset_av) / 13 + 25):.1f}")

# ------------------------------------------------------------------ 5. batas pemakaian
judul("limit: t* = B/(L rho), P(selesai) = max(0, 1 - L rho D / B)  [ilustrasi berlabel]")
rho, B, Drun = 11_000, 16 * 11_000 * 46, 55
print(f"kalibrasi kasar B = 16 x 11.000 x 46 = {B}")
for Lx in (1, 4, 8, 16):
    p = max(0.0, 1 - Lx * rho * Drun / B)
    print(f"L={Lx:>2}: t* = {B / (Lx * rho):.1f} mnt, P(seragam) = {p:.3f}, P(eksponensial) = {math.exp(-Lx * rho * Drun / B):.3f}")
print(f"soal kuis: t* = 600.000/(4 x 10.000) = {600_000 / (4 * 10_000):g} mnt; "
      f"P = 1 - 4 x 10.000 x 30 / 2.000.000 = {1 - 4 * 10_000 * 30 / 2_000_000:g}")

# ------------------------------------------------------------------ 6. derau pengukuran skor benchmark
judul("galat baku binomial")
se = math.sqrt(0.7 * 0.3 / 500)
print(f"SWE-bench Verified, 500 tugas, p=0,7: SE = {100 * se:.2f} poin")
s1, s2 = math.sqrt(0.528 * 0.472 / 89), math.sqrt(0.665 * 0.335 / 89)
print(f"Terminal Bench 2.0, 89 tugas: SE {100 * s1:.2f} dan {100 * s2:.2f} poin; "
      f"selisih 13,7 = {13.7 / (100 * math.hypot(s1, s2)):.2f} SE selisih")

# ------------------------------------------------------------------ 7. biaya per tugas
judul("biaya: C = sum n [I((1-h-w) + c h + 1,25 w) p_in + O p_out] / 1e6 + 0,08 jam + 0,01 search")
PRICE = {  # USD per 1 juta token (masuk, keluar, pengali baca cache); harga daftar 24 Des 2026
    "Fable 5.2": (8, 40, 0.025), "Opus 5.6": (4, 20, 0.05), "Sonnet 5.6": (2, 10, 0.05),
    "Haiku 5.5 (<=100K)": (0.10, 0.50, 0.10), "Haiku 5.5 (>100K)": (0.50, 2.50, 0.10),
    "GPT-6.3 Astra": (8, 40, 0.05), "GPT-6 Luna": (0.10, 0.50, 0.10),
}


def agent_cost(model, I, O, h=0.0, w=0.0):
    p_in, p_out, c = PRICE[model]
    assert h + w <= 1
    return (I * ((1 - h - w) + c * h + 1.25 * w) * p_in + O * p_out) / 1e6


def task_cost(roles, jam=0.0, search=0):
    return sum(n * agent_cost(*a) for n, a in roles) + 0.08 * jam + 0.01 * search


orch = ("Opus 5.6", 600_000, 20_000, 0.85, 0.05)


def sub(m):
    return (m, 900_000, 25_000, 0.80, 0.08)


kasus = [
    ("resmi: Opus 5.6 50k/15k + 1 jam", [(1, ("Opus 5.6", 50_000, 15_000))], 1, 0),
    ("resmi: idem, 40k cache read", [(1, ("Opus 5.6", 50_000, 15_000, 0.8))], 1, 0),
    ("soal kuis: 100k masuk (60k cache read), 20k keluar, 1 jam", [(1, ("Opus 5.6", 100_000, 20_000, 0.6))], 1, 0),
    ("satu Fable 5.2", [(1, ("Fable 5.2", 3_000_000, 60_000, 0.85, 0.05))], 0, 0),
    ("satu Opus 5.6", [(1, ("Opus 5.6", 3_000_000, 60_000, 0.85, 0.05))], 0, 0),
    ("Opus + 4 Opus", [(1, orch), (4, sub("Opus 5.6"))], 0, 0),
    ("Opus + 4 Sonnet 5.6", [(1, orch), (4, sub("Sonnet 5.6"))], 0, 0),
    ("Opus + 4 Haiku 5.5 (<=100K)", [(1, orch), (4, sub("Haiku 5.5 (<=100K)"))], 0, 0),
    ("Opus + 4 Haiku 5.5 (>100K)", [(1, orch), (4, sub("Haiku 5.5 (>100K)"))], 0, 0),
    ("Opus + 4 Opus tanpa cache", [(1, orch[:3]), (4, sub("Opus 5.6")[:3])], 0, 0),
    ("GPT-6.3 Astra + 4 GPT-6 Luna", [(1, ("GPT-6.3 Astra",) + orch[1:]), (4, sub("GPT-6 Luna"))], 0, 0),
    ("Opus + 4 Sonnet + 2 jam runtime + 200 search", [(1, orch), (4, sub("Sonnet 5.6"))], 2, 200),
]
for nama, roles, jam, srch in kasus:
    print(f"{nama:<58} ${task_cost(roles, jam, srch):.4f}")

n, S, g = 50, 20_000, 3_000
print(f"\ntoken masuk kumulatif I = nS + g n(n-1)/2 (n={n}, S={S}, g={g}) = {n * S + g * n * (n - 1) // 2}")
print(f"review sepadan bila biaya per klaim salah > 0,4R/3 = {0.4 / 3:.3f} R")
