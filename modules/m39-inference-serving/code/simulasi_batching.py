r"""Simulator batch statis vs continuous batching (port Python dari Lab 39.2 / SIM.batching). [dijalankan]

Hitungan non-neural yang deterministik: permintaan acak dari mulberry32 (project/llm_mini/rng.py, identik dengan SIM.rng
di browser), waktu iterasi ILUSTRATIF 8,0 + 0,1·n_seq + 0,03·token_prefill ms (asumsi orde besaran GPU kelas H100 untuk
model ±8B, bukan pengukuran). Aturan penjadwalan = research/R39-inference-serving.md §7.2.

    cd modules/m39-inference-serving
    ..\..\.work\venv\Scripts\python.exe code\simulasi_batching.py --seed 7 --lam 20 --bmax 32 --n 200
    ..\..\.work\venv\Scripts\python.exe code\simulasi_batching.py --semua      # semua vektor uji riset + kasus tepi
"""
from __future__ import annotations

import sys

if hasattr(sys.stdout, "reconfigure"):  # Windows: pipa/berkas memakai cp1252, sehingga λ, ×, → gagal dicetak
    sys.stdout.reconfigure(encoding="utf-8")

import argparse
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "project"))
from llm_mini.rng import Rng  # noqa: E402

A_MS, B_MS, C_MS = 8.0, 0.1, 0.03          # waktu iterasi = A + B·n_seq + C·token_prefill (ms), ILUSTRATIF


def iter_ms(n_seq: int, prefill_tokens: int) -> float:
    return A_MS + B_MS * n_seq + C_MS * prefill_tokens


def gen_requests(seed: int, lam: float, n: int, p_short: float = 0.7) -> list[dict]:
    """Kedatangan Poisson λ/dtk; prompt 16–128 token; 70% keluaran pendek 8–32, 30% panjang 128–256 (urutan RNG wajib)."""
    r, t, reqs = Rng(seed), 0.0, []
    for i in range(n):
        u = r.uniform()
        t += -math.log(1 - u) / lam                       # detik
        arr = math.floor(t * 1000)                        # ms bulat
        p = r.int(16, 128)
        o = r.int(8, 32) if r.uniform() < p_short else r.int(128, 256)
        reqs.append({"id": i, "arr": arr, "p": p, "o": o})
    return reqs


def pct(vals: list[float], q: float) -> float:
    """Persentil nearest-rank: urutkan, ambil indeks ceil(q·n) − 1."""
    s = sorted(vals)
    return s[max(0, math.ceil(q * len(s)) - 1)]


def summarize(reqs: list[dict], t_end: float) -> dict:
    ttft = [x["first"] - x["arr"] for x in reqs]
    lat = [x["last"] - x["arr"] for x in reqs]
    return {"throughput": sum(x["o"] for x in reqs) / (t_end / 1000), "ttft_mean": sum(ttft) / len(ttft),
            "ttft_p95": pct(ttft, 0.95), "lat_mean": sum(lat) / len(lat), "lat_p95": pct(lat, 0.95), "t_end": t_end}


def sim_static(reqs: list[dict], bmax: int) -> dict:
    """Batch statis: ambil ≤ Bmax yang sudah tiba, jalankan sampai SEMUA selesai (slot selesai tetap dihitung = padding)."""
    reqs = [dict(x) for x in reqs]
    q, t, n = 0, 0.0, len(reqs)
    while q < n:
        if reqs[q]["arr"] > t:
            t = float(reqs[q]["arr"])                     # mesin idle: lompat ke kedatangan berikutnya
        batch = []
        while q < n and len(batch) < bmax and reqs[q]["arr"] <= t:
            batch.append(reqs[q]); q += 1
        t += iter_ms(len(batch), sum(x["p"] for x in batch))         # prefill semua → token pertama
        for x in batch:
            x["first"], x["g"] = t, 1
            if x["o"] == 1:
                x["last"] = t
        for _ in range(max(x["o"] for x in batch) - 1):
            t += iter_ms(len(batch), 0)                   # |batch| tetap, termasuk slot yang sudah selesai
            for x in batch:
                if x["g"] < x["o"]:
                    x["g"] += 1
                    if x["g"] == x["o"]:
                        x["last"] = t
    return summarize(reqs, t)


def sim_continuous(reqs: list[dict], bmax: int) -> dict:
    """Continuous batching: keputusan setiap iterasi; yang selesai keluar, slot diisi permintaan antre."""
    reqs = [dict(x) for x in reqs]
    q, t, n, run, done = 0, 0.0, len(reqs), [], 0
    while done < n:
        if not run and q < n and reqs[q]["arr"] > t:
            t = float(reqs[q]["arr"])
        new = []
        while q < n and len(run) + len(new) < bmax and reqs[q]["arr"] <= t:
            new.append(reqs[q]); q += 1
        t += iter_ms(len(run) + len(new), sum(x["p"] for x in new))
        for x in run:
            x["g"] += 1
            if x["g"] == x["o"]:
                x["last"] = t; done += 1
        for x in new:
            x["first"], x["g"] = t, 1
            if x["o"] == 1:
                x["last"] = t; done += 1
        run = [x for x in run + new if x["g"] < x["o"]]
    return summarize(reqs, t)


def fmt(r: dict) -> str:
    return (f"throughput {r['throughput']:9.2f} tok/dtk | TTFT rata-rata {r['ttft_mean']:9.2f} ms | TTFT p95 {r['ttft_p95']:9.2f} ms"
            f" | latensi p95 {r['lat_p95']:9.2f} ms | selesai {r['t_end'] / 1000:6.2f} dtk")


def main() -> int:
    ap = argparse.ArgumentParser(description="batch statis vs continuous batching (Lab 39.2)")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--lam", type=float, default=20.0, help="laju kedatangan (permintaan/dtk)")
    ap.add_argument("--bmax", type=int, default=32)
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--pshort", type=float, default=0.7, help="porsi permintaan berkeluaran pendek")
    ap.add_argument("--semua", action="store_true", help="cetak semua vektor uji riset R39 §7.2")
    a = ap.parse_args()
    print(f"Rng(7).uniform() pertama = {Rng(7).uniform():.12f}")
    print("8 permintaan pertama (seed 7, λ 20):", [(x["arr"], x["p"], x["o"]) for x in gen_requests(7, 20, 8)])
    cases = [(7, 20, 8), (7, 20, 32), (7, 60, 32), (7, 120, 32), (7, 120, 64), (11, 5, 16)] if a.semua else [(a.seed, a.lam, a.bmax)]
    for seed, lam, bmax in cases:
        reqs = gen_requests(seed, lam, a.n, a.pshort)
        s, c = sim_static(reqs, bmax), sim_continuous(reqs, bmax)
        print(f"\nseed {seed}, λ {lam:g}/dtk, Bmax {bmax}, n {a.n}")
        print("  statis     :", fmt(s))
        print("  continuous :", fmt(c))
        print(f"  rasio throughput {c['throughput'] / s['throughput']:.2f}×, TTFT rata-rata {s['ttft_mean'] / c['ttft_mean']:.1f}× lebih kecil")
    if a.semua:
        reqs = gen_requests(7, 20, 200)
        print("\nkasus tepi Bmax 1 (identik):", f"{sim_static(reqs, 1)['throughput']:.2f}", f"{sim_continuous(reqs, 1)['throughput']:.2f}",
              f"TTFT rata-rata {sim_continuous(reqs, 1)['ttft_mean']:.2f} ms")
        short = gen_requests(7, 20, 200, p_short=1.0)
        s, c = sim_static(short, 32), sim_continuous(short, 32)
        print(f"kasus tepi semua pendek (λ 20, Bmax 32): throughput {s['throughput']:.2f} vs {c['throughput']:.2f}; TTFT rata-rata {s['ttft_mean']:.2f} vs {c['ttft_mean']:.2f} ms")
        g2 = [{"id": i, "arr": arr, "p": 0, "o": o} for i, (arr, o) in enumerate([(0, 3), (0, 9), (0, 4), (0, 2), (2, 7), (3, 5)])]
        global A_MS, B_MS, C_MS
        A_MS, B_MS, C_MS = 1.0, 0.0, 0.0                  # Gambar 39.2: 1 iterasi = 1 langkah, tanpa biaya prefill
        s, c = sim_static(g2, 4), sim_continuous(g2, 4)
        print(f"Gambar 39.2: selesai statis {s['t_end']:.0f} vs continuous {c['t_end']:.0f} langkah; rata-rata selesai {s['lat_mean']:.2f} vs {c['lat_mean']:.2f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
