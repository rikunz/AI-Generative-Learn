"""Skema skor benar +1, salah −t, abstain 0: ambang jawab, simulasi kebijakan, dan skor ulang tabel vendor.  [dijalankan]

Pemakaian (dari folder modul):
    ..\\..\\.work\\venv\\Scripts\\python.exe -I code\\skema_skor.py

Hanya pustaka standar. Angka keluaran sama dengan R30 §2.2, §7.1 dan latihan 1 (§11.1), serta selftest Lab 30.1.
Tidak ada model yang dijalankan.
"""
from __future__ import annotations

import sys

sys.stdout.reconfigure(encoding="utf-8")   # keluaran memuat tanda minus tipografis (−)

# Keyakinan 10 kelompok ditulis sebagai literal: 0.05 + 7*0.1 = 0.7500000000000001 > 0.75 akan membuat kelompok 0,75
# ikut dijawab pada t = 3 (cakupan 0,34, bukan 0,24). Lihat R30 §7.1 "Kasus tepi".
CONF = [0.05, 0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85, 0.95]
PRESET = {
    "seimbang": [0.08, 0.08, 0.10, 0.10, 0.10, 0.10, 0.10, 0.10, 0.12, 0.12],
    "mudah": [0.02, 0.03, 0.05, 0.05, 0.05, 0.08, 0.10, 0.15, 0.20, 0.27],
    "sulit": [0.20, 0.18, 0.15, 0.12, 0.10, 0.08, 0.06, 0.05, 0.03, 0.03],
}


def ambang(t: float) -> float:
    """Menjawab menguntungkan hanya bila p(1 + t) − t > 0, yaitu p > t / (1 + t)."""
    return t / (1 + t)


def nilai_harapan(p: float, t: float) -> float:
    """E[skor | menjawab] = p·1 + (1 − p)·(−t)."""
    return p - t * (1 - p)


def kebijakan(porsi, akurasi, lapor, t, tau=None):
    """Jawab kelompok g bila lapor[g] > tau (tau=None: selalu menjawab). Return dict cakupan/benar/salah/skor."""
    cak = ben = sal = 0.0
    for w, a, c in zip(porsi, akurasi, lapor):
        if tau is None or c > tau:          # ">" ketat: keyakinan tepat di ambang tidak dijawab
            cak += w
            ben += w * a
            sal += w * (1 - a)
    return {"cakupan": cak, "benar": ben, "salah": sal, "abstain": 1 - cak, "skor": ben - t * sal}


def f3(v: float) -> str:
    """Tiga desimal bertanda; −0,000 dari galat floating point ditulis +0.000."""
    return f"{round(v, 3) + 0.0:+.3f}"


def main() -> None:
    for nama, porsi in PRESET.items():
        assert abs(sum(porsi) - 1) < 1e-12, nama

    print("== Ambang dan nilai harapan menjawab")
    print(" t | ambang | E pada p = 0,25  0,5   0,6   0,75  0,9")
    for t in (0, 1, 3, 9):
        ev = "  ".join(f"{nilai_harapan(p, t):+.2f}" for p in (0.25, 0.5, 0.6, 0.75, 0.9))
        print(f" {t} | {ambang(t):.4f} | {ev}")

    print("\n== Simulasi 10 kelompok, preset seimbang, terkalibrasi (akurasi = keyakinan)")
    porsi = PRESET["seimbang"]
    for t in (0, 1, 3, 9):
        s = kebijakan(porsi, CONF, CONF, t)
        o = kebijakan(porsi, CONF, CONF, t, ambang(t))
        print(f" t={t}: selalu menjawab skor {s['skor']:+.3f} | optimal: ambang {ambang(t):.2f} cakupan {o['cakupan']:.2f} "
              f"benar {o['benar']:.3f} salah {o['salah']:.3f} skor {o['skor']:+.3f}")

    print("\n== Terlalu yakin: lapor = sqrt(keyakinan), akurasi tetap; ambang t/(1+t) diterapkan ke angka yang dilaporkan")
    lapor = [c ** 0.5 for c in CONF]
    for t in (1, 3, 9):
        o = kebijakan(porsi, CONF, lapor, t, ambang(t))
        print(f" t={t}: cakupan {o['cakupan']:.2f} skor {f3(o['skor'])}")

    print("\n== Kebijakan optimal per preset (skor untuk t = 0, 1, 3, 9)")
    for nama in ("mudah", "sulit"):
        sk = [kebijakan(PRESET[nama], CONF, CONF, t, ambang(t))["skor"] for t in (0, 1, 3, 9)]
        print(f" {nama}: " + " / ".join(f"{v:.3f}" for v in sk))

    print("\n== SimpleQA (blog OpenAI Sep 2025, GPT-5 system card): benar/salah/abstain")
    vendor = {"gpt-5-thinking-mini": (0.22, 0.26, 0.52), "o4-mini": (0.24, 0.75, 0.01)}
    for t in (0, 1, 3, 9):
        print(f" t={t}: " + "  ".join(f"{m} {b - t * s:+.2f}" for m, (b, s, a) in vendor.items()))
    (b1, s1, _), (b2, s2, _) = vendor["gpt-5-thinking-mini"], vendor["o4-mini"]
    print(f" titik silang: t = (0,24 − 0,22) / (0,75 − 0,26) = {(b2 - b1) / (s2 - s1):.4f}")

    print("\n== Latihan 1: tabel SimpleQA tanpa web, GPT-5 system card (akurasi, halusinasi = salah/semua soal)")
    tabel = {"gpt-5-thinking": (0.55, 0.40), "OpenAI o3": (0.54, 0.46), "gpt-5-thinking-mini": (0.22, 0.26),
             "OpenAI o4-mini": (0.24, 0.75), "gpt-5-thinking-nano": (0.11, 0.31), "gpt-5-main": (0.46, 0.47), "GPT-4o": (0.44, 0.52)}
    for t in (0, 1, 3):
        urut = sorted(tabel.items(), key=lambda kv: -(kv[1][0] - t * kv[1][1]))
        print(f" t={t}: " + " > ".join(f"{m} ({b - t * s:+.2f})" for m, (b, s) in urut))


if __name__ == "__main__":
    main()
