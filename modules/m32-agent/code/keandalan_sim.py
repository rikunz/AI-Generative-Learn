"""Keandalan berantai: rumus tertutup vs simulasi Monte Carlo (R32 §2.5, §4.3, §7.3).

[dijalankan] Pustaka standar + project/llm_mini/rng.py (replika mulberry32 kursus, sama dengan SIM.rng di browser).
Jalankan dari folder modul:
    ../../.work/venv/Scripts/python.exe code/keandalan_sim.py
Model: tugas n langkah; tiap percobaan langkah benar dengan peluang p. Bila salah, verifier mendeteksinya dengan
peluang d; kesalahan yang terdeteksi diulang (paling banyak r kali), kesalahan yang lolos tidak disadari sehingga
agent jalan terus ("salah diam-diam"). Bila ulangan habis, agent berhenti dan minta bantuan.
Urutan undian Monte Carlo sama persis dengan lab-keandalan-berantai: uniform() untuk "langkah benar?", lalu,
hanya bila gagal, uniform() untuk "terdeteksi?". Satu Rng(seed) baru per konfigurasi.
"""
from __future__ import annotations

import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "project"))
from llm_mini.rng import Rng  # noqa: E402


def rumus(p: float, n: int, d: float, r: int, v: float = 0.0) -> dict:
    """q = (1-p)d; S = sum_{k<=r} q^k; c = pS (benar), e = (1-p)(1-d)S (salah lolos), h = q^(r+1) (berhenti)."""
    q = (1 - p) * d
    S = sum(q ** k for k in range(r + 1))
    c, h = p * S, q ** (r + 1)
    berhasil = c ** n
    E_panggilan = S * (n if h == 0 else (1 - (1 - h) ** n) / h)
    return dict(P_berhasil=berhasil, P_salah_diam=(1 - h) ** n - berhasil, P_berhenti=1 - (1 - h) ** n,
                E_panggilan=E_panggilan, E_biaya=E_panggilan * (1 + (v if d > 0 else 0)))


def monte_carlo(p: float, n: int, d: float, r: int, trials: int, seed: int) -> tuple[dict, float]:
    g = Rng(seed)
    hitung = {"berhasil": 0, "salah-diam": 0, "berhenti": 0}
    total = 0
    for _ in range(trials):
        calls, diam, stop = 0, False, False
        for _ in range(n):
            ulang = 0
            while True:
                calls += 1
                if g.uniform() < p:                 # undian 1: langkah benar?
                    break
                if not (g.uniform() < d):           # undian 2: kesalahan terdeteksi?
                    diam = True
                    break
                if ulang == r:                      # terdeteksi, tetapi ulangan habis
                    stop = True
                    break
                ulang += 1
            if stop:
                break
        hitung["berhenti" if stop else ("salah-diam" if diam else "berhasil")] += 1
        total += calls
    return {k: v / trials for k, v in hitung.items()}, total / trials


KASUS = [  # (p, n, d, r, v, trials) — tabel R32 §7.3, seed 32
    (0.99, 100, 0.0, 0, 0.0, 20000),
    (0.99, 100, 0.9, 1, 0.2, 20000),
    (0.95, 20, 0.8, 2, 0.2, 20000),
    (0.90, 10, 1.0, 3, 0.2, 20000),
    (0.999, 1000, 0.5, 1, 0.2, 2000),
    (0.80, 5, 0.0, 2, 0.0, 20000),
]


def main() -> None:
    t0 = time.perf_counter()
    print(f"{'p':>6} {'n':>5} {'d':>4} {'r':>2} | {'berhasil':>9} {'salah':>8} {'berhenti':>9} {'E[pgl]':>9} {'E[biaya]':>9} | "
          f"{'MC berhasil':>11} {'MC salah':>8} {'MC henti':>8} {'MC pgl':>9} | maks |z|")
    for p, n, d, r, v, trials in KASUS:
        f = rumus(p, n, d, r, v)
        mc, calls = monte_carlo(p, n, d, r, trials, seed=32)
        zs = []
        for key, fk in (("berhasil", "P_berhasil"), ("salah-diam", "P_salah_diam"), ("berhenti", "P_berhenti")):
            se = math.sqrt(max(f[fk] * (1 - f[fk]), 1e-12) / trials)
            zs.append(abs(mc[key] - f[fk]) / se)
        z = max(zs)
        assert z < 4, (p, n, d, r, z)
        print(f"{p:>6} {n:>5} {d:>4} {r:>2} | {f['P_berhasil']:>9.6f} {f['P_salah_diam']:>8.6f} {f['P_berhenti']:>9.6f} "
              f"{f['E_panggilan']:>9.3f} {f['E_biaya']:>9.3f} | {mc['berhasil']:>11.4f} {mc['salah-diam']:>8.4f} "
              f"{mc['berhenti']:>8.4f} {calls:>9.3f} | {z:.2f}")
    print("p untuk 50%:", ", ".join(f"n={n}: {0.5 ** (1 / n):.6f}" for n in (10, 100, 1000)))
    print(f"p' satu ulangan (p=0,99; d=0,9) = {0.99 + 0.01 * 0.9 * 0.99:.5f}")
    print(f"semua selisih MC - rumus < 4 galat baku; waktu {time.perf_counter() - t0:.1f} dtk")


if __name__ == "__main__":
    main()
