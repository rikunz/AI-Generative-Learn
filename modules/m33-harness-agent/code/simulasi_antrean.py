"""Simulasi antrean jalur vs rumus (kode pendamping M33).  [dijalankan]

Jalankan dari folder ini:  python simulasi_antrean.py
Mengimpor project/llm_mini/harness.py (pemilik: M33). Hanya stdlib + llm_mini.rng (numpy).
"""
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "project"))
from llm_mini.harness import Stage, UsageLimit, run_lanes, make_fake_agent  # noqa: E402


def rumus_T(N, L, d, d2):                      # deterministik, tanpa limit
    return math.ceil(N / L) * (d + d2)


def rumus_T_limit(N, L, d, d2, rho, B, W):      # kebijakan "tunggu reset"; berlaku bila B/(L*rho) < W
    U = N * (d + d2) * rho                      # total pemakaian seluruh kerja
    if B / (L * rho) >= W:                      # limit tidak pernah mengikat
        return None
    n_w = math.floor(U / B) if U % B else U // B - 1   # jumlah jendela yang habis
    return n_w * W + (U - n_w * B) / (L * rho)


R = [Stage("riset", 30), Stage("verifikasi", 25)]
print(f"{'N':>3} {'L':>3} {'rumus':>7} {'simulasi':>9} {'idle':>6}")
for N, L in [(8, 1), (8, 2), (8, 4), (8, 8), (6, 4), (47, 4)]:
    rep = run_lanes([f"M{i:02d}" for i in range(N)], L, R, make_fake_agent(R))
    print(f"{N:>3} {L:>3} {rumus_T(N, L, 30, 25):>7g} {rep.makespan:>9g} {rep.idle:>6g}")

print("\nDengan batas pemakaian (B=400 unit per W=300 menit, rho=1, kebijakan tunggu), N=16:")
print(f"{'L':>3} {'rumus':>7} {'simulasi':>9}  limit tercapai pada")
for L in (1, 2, 4, 8, 16):
    rep = run_lanes([f"M{i:02d}" for i in range(16)], L, R, make_fake_agent(R), limit=UsageLimit(400, 300, "wait"))
    f = rumus_T_limit(16, L, 30, 25, 1.0, 400, 300)
    f_txt = f"{f:g}" if f is not None else f"{rumus_T(16, L, 30, 25):g}*"
    print(f"{L:>3} {f_txt:>7} {rep.makespan:>9g}  {rep.limit_hits}")
print("* limit tidak pernah mengikat: rumus tanpa limit")
