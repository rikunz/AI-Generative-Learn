"""[dijalankan] M40 · Pembuat aset `benchmark-data` dan `leaderboard-snapshot` (pemilik M40, FOUNDATION-SPEC §5).

Masukan (semua bertanggal 24 Des 2026):
  1. research/data/R40-evaluasi.json  — sidecar riset terverifikasi: deret_kejenuhan, umur_benchmark,
     snapshot_kapabilitas_biaya (ECI + harga daftar resmi), snapshot_arena_teks.
  2. eci_scores.csv dari benchmark_data.zip Epoch AI (CC BY 4.0, https://epoch.ai/data/benchmark_data.zip), salinan
     unduhan riset di .work/scratch/riset-M40/epoch_x/epoch_capabilities_index/ (atau path argumen pertama).
     Dipakai untuk riwayat ECI 2023–2026 (tanpa harga) di lab-kapabilitas-biaya-3d.

Aturan lisensi yang ditegakkan skrip ini:
  - Seri yang di data Epoch berasal dari berkas *_external.csv dengan sumber ARC Prize (ARC-AGI-1, ARC-AGI-2) TIDAK
    dibundel: Legal Terms ARC Prize hanya mengizinkan pemakaian pribadi tanpa reproduksi (FACTS §4, R40 §5.1).
  - Seri HLE berasal dari hle_external.csv tanpa kolom sumber (lisensi tidak jelas): TIDAK dibundel.
  - Seri run Epoch sendiri (GPQA Diamond, MATH level 5, OTIS Mock AIME, SWE-bench Verified, dua versi FrontierMath)
    berlisensi CC BY 4.0. Seri MMLU, GSM8K, HellaSwag berisi skor yang dikutip Epoch dari laporan teknis dan HELM;
    tiap titik membawa atribusi sumbernya (dikutip sebagai fakta, R40 §7.3).
  - Angka Artificial Analysis tidak dibundel sama sekali (ToS: pemakaian pribadi tanpa reproduksi).

Jalankan dari modules/m40-evaluasi/:
    ../../.work/venv/Scripts/python.exe -I code/buat_aset.py [path_eci_scores.csv]
Hanya pustaka standar. Keluaran: assets/models/benchmark-data.js dan assets/models/leaderboard-snapshot.js.
"""
import csv
import json
import math
import sys
from datetime import date
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(__file__).resolve().parents[3]
SIDE = json.loads((ROOT / "research/data/R40-evaluasi.json").read_text(encoding="utf-8"))
ECI_CSV = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / ".work/scratch/riset-M40/epoch_x/epoch_capabilities_index/eci_scores.csv"
TGL_DATA, TGL_KEMAS = "2026-12-24", "2026-12-26"

# ----------------------------------------------------------------------------- benchmark-data
DIKECUALIKAN = {
    "ARC-AGI-1": "titik dari arc_agi_external.csv (sumber ARC Prize Leaderboard); Legal Terms ARC Prize melarang reproduksi",
    "ARC-AGI-2": "titik dari arc_agi_2_external.csv (data papan ARC Prize, ada kolom biaya per tugas); Legal Terms ARC Prize melarang reproduksi",
    "HLE": "titik dari hle_external.csv tanpa kolom sumber; lisensi sumber aslinya tidak jelas",
}
ID = {"HellaSwag": "hellaswag", "MMLU": "mmlu", "GSM8K": "gsm8k", "MATH level 5": "math5", "GPQA diamond": "gpqa",
      "SWE-bench Verified": "swebv", "OTIS Mock AIME": "otis", "FrontierMath 2025-02-28": "fm1", "FrontierMath T1-3 v2": "fm2"}
NAMA = {"GPQA diamond": "GPQA Diamond", "FrontierMath 2025-02-28": "FrontierMath (versi 2025-02-28)",
        "FrontierMath T1-3 v2": "FrontierMath Tier 1–3 v2"}
JENIS = {"hellaswag": "kutipan", "mmlu": "kutipan", "gsm8k": "kutipan"}          # lainnya: run Epoch (CC BY 4.0)
URL_SUMBER = {
    "epoch": "https://epoch.ai/data/benchmark_data.zip",
    "GPT-4 Technical Report": "https://arxiv.org/abs/2303.08774",
    "Stanford HELM": "https://crfm.stanford.edu/helm/classic/latest/",
    "Stanford CRFM Leaderboard": "https://crfm.stanford.edu/helm/lite/latest/",
}
PERISTIWA = [   # penanda di lab (tanggal dan teks dari R40 §2.3–§2.4 dan §6)
    {"tanggal": "2025-04-03", "seri": None, "teks": "HLE final 2.500 soal", "url": "https://lastexam.ai/"},
    {"tanggal": "2026-02-23", "seri": "swebv", "teks": "OpenAI berhenti melaporkan SWE-bench Verified",
     "url": "https://openai.com/index/why-we-no-longer-evaluate-swe-bench-verified/"},
    {"tanggal": "2026-06-12", "seri": "fm2", "teks": "FrontierMath v2: galat diperbaiki di 42% soal",
     "url": "https://epoch.ai/benchmarks/frontiermath-tier-4-v2"},
    {"tanggal": "2026-09-01", "seri": "gpqa", "teks": "GPQA Diamond keluar dari Indeks AA (v4.2, Sep 2026)",
     "url": "https://artificialanalysis.ai/methodology/intelligence-benchmarking", "tanggal_kira": "bulan saja"},
    {"tanggal": "2026-09-22", "seri": None, "teks": "HLE-Diamond dirilis", "url": "https://lastexam.ai/"},
]


def tahun(a: str, b: str) -> float:
    return (date.fromisoformat(b) - date.fromisoformat(a)).days / 365.25


def capai(seri, ambang):
    """Titik running-max pertama dengan skor ternormalisasi ≥ ambang → (tanggal, skor, model, umur tahun ≥ 0)."""
    acak, plafon = seri["acak"], seri["plafon"]
    best = -1.0
    for t, s, m, _ in seri["titik"]:
        best = max(best, s)
        if (best - acak) / (plafon - acak) >= ambang - 1e-12:
            return t, s, m, max(0.0, round(tahun(seri["rilis"], t), 2))
    return None


sumber, seri_out = [], []
for s in SIDE["deret_kejenuhan"]["seri"]:
    nama = s["benchmark"]
    if nama in DIKECUALIKAN:
        continue
    pts = []
    for p in s["titik"]:
        src = p["sumber"]
        if src not in sumber:
            sumber.append(src)
        pts.append([p["tanggal_rilis_model"], p["skor"], p["model"], sumber.index(src)])
    sid = ID[nama]
    seri_out.append({"id": sid, "nama": NAMA.get(nama, nama), "nama_epoch": nama, "rilis": s["rilis_benchmark"],
                     "acak": s["baseline_acak"], "plafon": s["plafon_epoch"], "digantikan_oleh": s["digantikan_oleh"],
                     "data": JENIS.get(sid, "epoch"), "titik": pts})
seri_out.sort(key=lambda x: x["rilis"])

for s in seri_out:
    s["umur"] = {str(a): capai(s, a) for a in (0.5, 0.8, 0.9)}

benchmark = {
    "format": "benchmark-data-v1",
    "meta": {
        "judul": "Skor teratas (running max menurut tanggal rilis model) per benchmark, dari rilis benchmark sampai jenuh atau diganti",
        "sumber": "Epoch AI, 'Capabilities & benchmarking', benchmark_data.zip (CSV bertanggal 2026-12-24) lewat sidecar riset research/data/R40-evaluasi.json (deret_kejenuhan)",
        "lisensi": "Seri run Epoch: CC BY 4.0 (atribusi: Epoch AI). Seri bertanda data='kutipan' berisi skor yang dikutip Epoch dari laporan teknis dan HELM; tiap titik membawa atribusi sumber aslinya.",
        "tanggal_data": TGL_DATA, "dikemas": TGL_KEMAS, "skrip": "modules/m40-evaluasi/code/buat_aset.py",
        "catatan": [
            "Tanggal titik = tanggal rilis model, bukan tanggal evaluasi; skor dari sumber berbeda memakai protokol berbeda (jumlah shot, harness).",
            "Normalisasi: (skor - acak) / (plafon - acak); plafon = score_ceiling Epoch (plafon derau).",
            "Seri ARC-AGI-1, ARC-AGI-2, dan HLE sengaja tidak dibundel (lihat 'dikecualikan').",
        ],
        "dikecualikan": DIKECUALIKAN,
    },
    "sumber": [{"nama": n, "url": URL_SUMBER.get(n)} for n in sumber],
    "seri": seri_out,
    "peristiwa": PERISTIWA,
}

# ----------------------------------------------------------------------------- leaderboard-snapshot
snap = SIDE["snapshot_kapabilitas_biaya"]
harga = {m["model"]: m for m in snap["model"]}
eci = []
with open(ECI_CSV, encoding="utf-8", newline="") as f:
    for r in csv.DictReader(f):
        m = r["Model"].strip()
        row = {"model": r["Display name"].strip() or m, "org": r["Organization"].strip(), "rilis": r["date"].strip(),
               "eci": float(r["eci"]), "ci": [float(r["eci_ci_low"]), float(r["eci_ci_high"])] if r["eci_ci_low"] else None,
               "akses": r["Model accessibility"].strip(), "kelompok": r["Accessibility group"].strip(), "snapshot": False}
        if m in harga:
            h = harga[m]
            assert abs(h["eci"] - row["eci"]) < 1e-9 and h["tanggal_rilis"] == row["rilis"] and h["kelompok"] == row["kelompok"], m
            if h["eci_ci95"]:
                assert [round(x, 2) for x in row["ci"]] == h["eci_ci95"], m
            row["snapshot"] = True
            if h["harga_campuran_3_1"] is not None:
                row["harga"] = {"in": h["harga_input_per_1M"], "out": h["harga_output_per_1M"],
                                "campuran": h["harga_campuran_3_1"], "url": h["url_harga"], "catatan": h["catatan"]}
            if h.get("catatan_verifikator"):
                row["catatan"] = h["catatan_verifikator"]
            elif h["harga_campuran_3_1"] is None:
                row["catatan"] = h["catatan"]
        eci.append(row)
assert sum(r["snapshot"] for r in eci) == len(harga), "semua 22 model sidecar harus ada di eci_scores.csv"
eci.sort(key=lambda r: (r["rilis"], -r["eci"]))

arena_src = SIDE["snapshot_arena_teks"]
arena = [{"peringkat": b["peringkat"], "model": b["model"], "org": b["organisasi"], "lisensi": b["lisensi"],
          "rating": b["rating"], "ci": b["ci95"], "suara": b["suara"], "rank_ub": b["rank_ub"]} for b in arena_src["baris"]]

board = {
    "format": "leaderboard-snapshot-v1",
    "meta": {
        "judul": "Snapshot papan publik berlisensi terbuka: Epoch Capabilities Index (+ harga daftar resmi) dan Arena teks",
        "tanggal_data": TGL_DATA, "dikemas": TGL_KEMAS, "skrip": "modules/m40-evaluasi/code/buat_aset.py",
        "catatan": "Harga = harga daftar per 1 juta token dari halaman resmi vendor; harga campuran (3·input + output)/4 adalah konvensi, BUKAN biaya per tugas. Angka Artificial Analysis dan ARC Prize tidak dibundel (ToS).",
    },
    "eci": {
        "sumber": "Epoch AI, Epoch Capabilities Index, eci_scores.csv di benchmark_data.zip (https://epoch.ai/eci)",
        "lisensi": "CC BY 4.0 (atribusi: Epoch AI)", "tanggal": TGL_DATA,
        "skala": "Claude 3.5 Sonnet = 130, GPT-5 = 150 (jangkar; tanpa CI)",
        "harga_sumber": "halaman harga resmi OpenAI, Anthropic, Google, DeepSeek (dibaca 2026-12-24; sidecar R40 snapshot_kapabilitas_biaya)",
        "model": eci,
    },
    "arena": {
        "sumber": "huggingface.co/datasets/lmarena-ai/leaderboard-dataset, konfigurasi text_style_control, split latest, kategori overall",
        "lisensi": "CC BY 4.0 (atribusi: Arena, dulu LMArena)", "terbit": "2026-12-23", "dibaca": TGL_DATA,
        "jumlah_model": 434, "ci": "rating ± 1,96·√variance",
        "rank_ub": "1 + jumlah model yang batas bawah CI-nya di atas batas atas CI model ini",
        "baris": arena,
    },
}


def write_asset(aid: str, obj: dict, judul: str) -> int:
    js = (f"/* {aid} — {judul}\n   Dikemas builder M40 ({TGL_KEMAS}) oleh modules/m40-evaluasi/code/buat_aset.py. "
          f"Sumber dan lisensi: {aid}.NOTICE.md. */\n"
          "(function () { var V = (window.VAI = window.VAI || {}); V.assets = V.assets || {};\n"
          f"V.assets['{aid}'] = " + json.dumps(obj, ensure_ascii=False, separators=(",", ":")) + ";\n})();\n")
    p = ROOT / "assets/models" / f"{aid}.js"
    p.write_text(js, encoding="utf-8", newline="\n")
    return p.stat().st_size


kb1 = write_asset("benchmark-data", benchmark, "skor teratas per benchmark terhadap waktu (Epoch AI, 24 Des 2026)")
kb2 = write_asset("leaderboard-snapshot", board, "ECI Epoch + harga daftar resmi + Arena teks (24 Des 2026)")

# ----------------------------------------------------------------------------- pemeriksaan (dicetak ke README)
print(f"benchmark-data.js {kb1 / 1000:.1f} kB | {len(seri_out)} seri, {sum(len(s['titik']) for s in seri_out)} titik, "
      f"{len(sumber)} sumber | dikecualikan: {', '.join(DIKECUALIKAN)}")
riset = {b["benchmark"]: b for b in SIDE["umur_benchmark"]["baris"]}
print("umur ke ambang (tahun) | 50% / 80% / 90% | cek vs sidecar umur_benchmark:")
for s in seri_out:
    u = [s["umur"][k][3] if s["umur"][k] else None for k in ("0.5", "0.8", "0.9")]
    ref = riset.get(s["nama_epoch"])
    cek = "-"
    if ref:
        r = [ref["capai"][k][3] if ref["capai"][k] else None for k in ("0.5", "0.8", "0.9")]
        cek = "cocok" if r == u else f"BEDA {r}"
    top = max(p[1] for p in s["titik"])
    print(f"  {s['nama']:34s} rilis {s['rilis']} | {u} | teratas {top:.4f} (norm {(top - s['acak']) / (s['plafon'] - s['acak']):.4f}) | {cek}")
g = next(s for s in seri_out if s["id"] == "gpqa")
print(f"GPQA Diamond: ambang 80% = {g['acak'] + 0.8 * (g['plafon'] - g['acak']):.3f} → {g['umur']['0.8']}")

print(f"\nleaderboard-snapshot.js {kb2 / 1000:.1f} kB | ECI {len(eci)} model ({eci[0]['rilis']} … {eci[-1]['rilis']}), "
      f"snapshot {sum(r['snapshot'] for r in eci)}, berharga {sum('harga' in r for r in eci)} | Arena {len(arena)} baris")
pr = [r for r in eci if "harga" in r]
for r in pr:
    assert abs(r["harga"]["campuran"] - (3 * r["harga"]["in"] + r["harga"]["out"]) / 4) < 1e-9, r["model"]
dom = lambda i, j: (j["eci"] >= i["eci"] and j["harga"]["campuran"] <= i["harga"]["campuran"]
                    and (j["eci"] > i["eci"] or j["harga"]["campuran"] < i["harga"]["campuran"]))
pareto = [r for r in pr if not any(dom(r, o) for o in pr if o is not r)]
print("garis depan Pareto (ECI maks, harga campuran min):",
      "; ".join(f"{r['model']} ({r['eci']:.2f}; ${r['harga']['campuran']:g})" for r in sorted(pareto, key=lambda r: r["harga"]["campuran"])))
for r in pr:
    if r not in pareto:
        by = max((o for o in pr if dom(r, o)), key=lambda o: o["eci"])
        print(f"  didominasi: {r['model']} ({r['eci']:.2f}; ${r['harga']['campuran']:g}) oleh {by['model']} ({by['eci']:.2f}; ${by['harga']['campuran']:g})")
ub = [1 + sum(1 for o in arena if o["ci"][0] > a["ci"][1]) for a in arena]
print("rank UB dihitung ulang dari CI = kolom dataset:", ub == [a["rank_ub"] for a in arena], ub[:12])
a0 = arena[0]
print(f"Arena #1 {a0['model']} {a0['rating']} [{a0['ci'][0]}; {a0['ci'][1]}] ±{(a0['ci'][1] - a0['ci'][0]) / 2:.2f} ({a0['suara']} suara)")
anchor = [r for r in eci if r["ci"] is None]
print("jangkar skala ECI (tanpa CI):", "; ".join(f"{r['model']} = {r['eci']:g} ({r['rilis']})" for r in anchor))
