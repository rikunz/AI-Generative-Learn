"""dua_sistem.py — simulasi waktu perencana lambat + pengendali cepat (modul M37, acuan Lab 37.4).

[dijalankan] Python 3.12, pustaka standar. Satuan waktu internal: tick pengendali (1/f2 detik).
Model lab sengaja sederhana: perencana diminta tiap 1/f1 detik (boleh tumpang-tindih), hasilnya tiba L detik
kemudian, dan berisi potongan H aksi yang bercap waktu sejak pengamatannya. Ini bukan model sistem nyata mana pun:
preset hanya meminjam angka frekuensi dan latensi yang dilaporkan.

Jalankan dari folder modul:
  ..\\..\\.work\\venv\\Scripts\\python.exe code\\dua_sistem.py
"""
from __future__ import annotations

import math


def chunk_mode(f1: float, L: float, f2: float, H: int, T: float = 10.0) -> dict:
    """Rencana ke-k: diminta di t_k = k/f1 dari pengamatan tick obs_k = round(k·f2/f1); tiba di tick
    ceil((t_k + L)·f2 - 1e-9); berlaku untuk obs_k <= j < obs_k + H. Tick j kosong bila tak ada rencana berlaku."""
    n = int(round(T * f2))
    plans, k = [], 0
    while k / f1 < T:
        obs = int(round(k * f2 / f1))                      # round() Python: setengah ke genap
        arr = math.ceil((k / f1 + L) * f2 - 1e-9)          # toleransi galat floating point
        plans.append((obs, arr, obs + H))
        k += 1
    starved = [not any(arr <= j < end for (_, arr, end) in plans) for j in range(n)]
    first_arr = plans[0][1]
    steady = starved[first_arr:]                            # startup selalu kosong: tidak dihitung
    first = next((j for j in range(first_arr, n) if starved[j]), None)
    return dict(startup_ticks=first_arr,
                fraksi_kosong=round(sum(steady) / len(steady), 4) if steady else None,
                kosong_pertama_s=None if first is None else round(first / f2, 4),
                syarat=f"1/f1+L = {1 / f1 + L:.4f} s vs H/f2 = {H / f2:.4f} s")


def latent_mode(f1: float, L: float, f2: float) -> dict:
    """Antarmuka laten: perencana tunggal, periode efektif P = max(1/f1, L)."""
    P = max(1.0 / f1, L)
    return dict(langkah_per_keputusan=round(f2 * P, 3), umur_min_s=round(L, 4), umur_maks_s=round(P + L, 4))


def main() -> None:
    print("rasio f2/f1: Helix 200/9 =", round(200 / 9, 2), "| 200/7 =", round(200 / 7, 2),
          "| GR00T N1 120/10 =", 120 / 10, "| pi0 latensi 73 ms @50 Hz =", round(0.073 * 50, 2), "tick",
          "| Gemini Robotics 250 ms @50 Hz =", 0.25 * 50, "tick")
    for c in [(2, 0.073, 50, 50), (2, 0.086, 50, 50), (0.8, 0.073, 50, 50), (1.0, 0.073, 50, 50),
              (5, 0.25, 50, 50), (2, 0.6, 50, 50), (10, 0.0639, 120, 16), (8, 0.15, 200, 50)]:
        print("potongan f1=%-4s L=%-6s f2=%-3s H=%-3s ->" % c, chunk_mode(*c))
    for c in [(8, 0.0, 200), (8, 0.15, 200), (10, 0.0639, 120), (2, 0.6, 50)]:
        print("laten    f1=%-4s L=%-6s f2=%-3s ->" % c, latent_mode(*c))


if __name__ == "__main__":
    main()
