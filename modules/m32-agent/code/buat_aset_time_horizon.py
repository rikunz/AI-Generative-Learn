"""Kemas data time horizon METR dari sidecar riset R32 menjadi aset kursus assets/models/time-horizon-data.js.

[dijalankan] Hanya pustaka standar. Jalankan dari folder modul:
    ../../.work/venv/Scripts/python.exe code/buat_aset_time_horizon.py
Masukan : research/data/R32-agent.json (kunci time_horizon_th11 dan time_horizon_q4_2026, diunduh riset 24 Des 2026).
Keluaran: assets/models/time-horizon-data.js (mengisi VAI.assets['time-horizon-data']).
Sebelum menulis, skrip memeriksa tiga vektor uji riset §7.4: 26 model, satu titik di atas 16 jam,
dan fit OLS log2(p50) pada 14 titik frontier sejak 2023 (p50 <= 960 menit) = 128,7 hari.
"""
from __future__ import annotations

import json
import math
import statistics
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SRC = ROOT / "research" / "data" / "R32-agent.json"
OUT = ROOT / "assets" / "models" / "time-horizon-data.js"

side = json.loads(SRC.read_text(encoding="utf-8"))
th, q4 = side["time_horizon_th11"], side["time_horizon_q4_2026"]

# ---- pemeriksaan sebelum mengemas (vektor uji R32 §7.4) ----
rows = th["rows"]
assert len(rows) == 26, len(rows)
over = [r["model"] for r in rows if r["p50_menit"] > 960]
assert over == ["Claude Mythos Preview (early)"], over
pts = [r for r in rows if r["frontier"] and r["rilis"] >= "2023-01-01" and r["p50_menit"] <= 960]
d0 = date.fromisoformat(pts[0]["rilis"])
xs = [(date.fromisoformat(r["rilis"]) - d0).days for r in pts]
ys = [math.log2(r["p50_menit"]) for r in pts]
mx, my = statistics.fmean(xs), statistics.fmean(ys)
slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs)
assert len(pts) == 14 and abs(1 / slope - 128.744) < 0.05, (len(pts), 1 / slope)
assert len(q4["rows"]) == 15

KEEP_TH = ("model", "rilis", "frontier", "p50_menit", "p50_ci95", "p80_menit", "p80_ci95", "di_atas_16_jam")
asset = {
    "format": "time-horizon-v1",
    "meta": {
        "dibuat": "2026-12-26",
        "skrip": "modules/m32-agent/code/buat_aset_time_horizon.py",
        "sumber_sidecar": "research/data/R32-agent.json (riset R32, 24 Des 2026)",
        "catatan": "satuan menit waktu ahli manusia; CI 95% dari METR. Seri TH1.1 dan seri Q4 2026 memakai suite berbeda: jangan disambung.",
    },
    "th11": {
        "suite": "METR-Horizon-v1.1 (TH1.1)",
        "sumber": th["_sumber"],
        "url_data": "https://metr.org/assets/benchmark_results_1_1.yaml",
        "url_halaman": "https://metr.org/time-horizons/",
        "tanggal": th["_tanggal"],
        "lisensi": th["_lisensi"],
        "atribusi": "METR",
        "peringatan": "Measurements above 16 hrs are unreliable with our current task suite (METR, ditambahkan 8 Mei 2026)",
        "status_halaman": "This page is no longer actively updated (METR, 8 Sep 2026)",
        "doubling_hari": th["doubling_hari"],
        "rows": [{k: r[k] for k in KEEP_TH} for r in rows],
    },
    "q4_2026": {
        "suite": "TH1.1 + TH2 (gabungan)",
        "sumber": q4["_sumber"],
        "url_halaman": "https://metr.org/blog/2026-11-20-q4-2026-capability-update/",
        "tanggal": q4["_tanggal"],
        "lisensi": "tidak dinyatakan di halaman blog METR; ditampilkan sebagai kutipan fakta bersumber, overlay opsional (spesifikasi M32)",
        "catatan_suite": q4["_suite"],
        "tren": q4["tren"],
        "rows": [{k: r[k] for k in ("model", "rilis", "frontier", "p50_menit", "ci95")} for r in q4["rows"]],
    },
}

body = json.dumps(asset, ensure_ascii=False, separators=(",", ":"))
js = (
    "/* time-horizon-data — time horizon 50%/80% METR per model terhadap tanggal rilis.\n"
    "   Seri utama: suite TH1.1 (CC BY 4.0, atribusi METR; halaman dibekukan 8 Sep 2026). Seri tambahan: laporan METR Q4 2026\n"
    "   (suite TH1.1 + TH2, lisensi data tidak dinyatakan). Dikemas builder M32 dari sidecar R32. Rincian: time-horizon-data.NOTICE.md. */\n"
    "(function () { var V = (window.VAI = window.VAI || {}); V.assets = V.assets || {};\n"
    f"V.assets['time-horizon-data'] = {body};\n"
    "})();\n"
)
OUT.write_text(js, encoding="utf-8")
print(f"OLS 14 titik frontier sejak 2023: doubling {1 / slope:.3f} hari (METR from_2023_on {th['doubling_hari']['from_2023_on']})")
print(f"TH1.1: {len(rows)} model, {rows[0]['rilis']} s.d. {rows[-1]['rilis']}; di atas 16 jam: {over}")
print(f"Q4 2026: {len(q4['rows'])} model; tren {q4['tren']['from']} -> {q4['tren']['to']}")
print(f"ditulis {OUT.relative_to(ROOT).as_posix()} ({OUT.stat().st_size:,} byte)")
