r"""Simulasi Monte Carlo routing dengan router tak sempurna, dibanding selalu-mahal dan selalu-murah.  [dijalankan]

Pemakaian (dari root proyek), < 2 detik di CPU:
    .work\venv\Scripts\python.exe -I modules\m45-ekonomi-model\code\simulasi_routing.py

Parameter default mengikuti R45 §2.8: 100.000 tugas, porsi tugas mudah 0,7, biaya tier atas 0,20 per tugas dan tier
hemat 20× lebih murah, akurasi tier hemat 0,95 (mudah) / 0,40 (sulit), tier atas 0,98 / 0,85. Router menebak
"mudah/sulit" dengan benar pada peluang ``akurasi_router``. Angka analitik dari project/llm_mini/cost.py
(``routing_tak_sempurna``) dicetak di sampingnya sebagai pemeriksaan.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "project"))
from llm_mini.cost import routing_tak_sempurna  # noqa: E402


def simulasi(n=100_000, p_mudah=0.7, c_mahal=0.20, r=20, acc_murah=(0.95, 0.40), acc_mahal=(0.98, 0.85),
             akurasi_router=0.9, seed=0):
    rng = np.random.default_rng(seed)
    mudah = rng.random(n) < p_mudah                       # jenis tugas
    benar = rng.random(n) < akurasi_router                # apakah router menebak jenisnya dengan benar
    tebak_mudah = np.where(benar, mudah, ~mudah)          # mudah → tier hemat, sulit → tier atas
    pa = np.where(mudah, acc_murah[0], acc_murah[1])      # peluang benar di tier hemat
    pb = np.where(mudah, acc_mahal[0], acc_mahal[1])      # peluang benar di tier atas
    u = rng.random(n)                                     # satu undian per tugas dipakai bersama → perbandingan berpasangan
    ok_route = np.where(tebak_mudah, u < pa, u < pb)
    biaya_route = np.where(tebak_mudah, c_mahal / r, c_mahal)
    return {
        "mutu_selalu_mahal": float((u < pb).mean()), "biaya_selalu_mahal": c_mahal,
        "mutu_selalu_murah": float((u < pa).mean()), "biaya_selalu_murah": c_mahal / r,
        "mutu_routing": float(ok_route.mean()), "biaya_routing": float(biaya_route.mean()),
    }


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    for ar in (1.0, 0.9, 0.7):
        h = simulasi(akurasi_router=ar)
        a = routing_tak_sempurna(0.7, 20, ar)
        print(f"akurasi router {ar}: " + ", ".join(f"{k}={v:.4f}" for k, v in h.items()))
        print(f"   analitik: mutu_routing={a['mutu']:.4f}, biaya_routing={0.20 * a['biaya_relatif']:.4f}, "
              f"biaya relatif thd selalu-mahal={a['biaya_relatif']:.3f}")
