"""M25 · pembuat aset `reasoning-data` dan `scratchpad-kurva` (assets/models/*.js).

[dijalankan] Python 3.12, pustaka standar (+ PyYAML hanya untuk --yaml). Tanpa jaringan.

Sumber:
- Aider Polyglot leaderboard (github.com/Aider-AI/aider, berkas aider/website/_data/polyglot_leaderboard.yml,
  lisensi Apache-2.0): run yang sama modelnya dengan level reasoning berbeda. Subset tersimpan di
  code/data/aider_polyglot_effort.json; buat ulang dari YAML mentah dengan --yaml <berkas>.
- System card GPT-6.3 Astra §3.4 (11 Des 2026) lewat sidecar riset R25 (`systemcard_error`).
- Harga per 1 juta token (24 Des 2026): sidecar R45 `harga_snapshot` (halaman harga resmi, terverifikasi)
  dan sidecar R25 `harga_snapshot` (tarif off-peak DeepSeek).
- Pengukuran scratchpad Qwen2.5-0.5B: sidecar R25 `scratchpad_kurva` (+ ringkasan uji ulang builder bila ada).

Angka ARC Prize sengaja TIDAK dibundel: Legal Terms ARC Prize hanya mengizinkan pemakaian pribadi/non-komersial
tanpa reproduksi (FACTS.md §4, FOUNDATION-SPEC §5). Halaman modul hanya mengutipnya di prosa dengan tautan.

Pemakaian (dari folder modul):
  ..\\..\\.work\\venv\\Scripts\\python.exe code\\buat_aset.py
  ..\\..\\.work\\venv\\Scripts\\python.exe code\\buat_aset.py --yaml ..\\..\\.work\\scratch\\build-M25\\aider_raw.txt
"""
import argparse
import hashlib
import json
import math
import os
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, "..", "..", ".."))
R25 = os.path.join(ROOT, "research", "data", "R25-reasoning.json")
R45 = os.path.join(ROOT, "research", "data", "R45-ekonomi-model.json")
AIDER_JSON = os.path.join(HERE, "data", "aider_polyglot_effort.json")
RERUN = os.path.join(HERE, "out", "scratchpad_rerun.jsonl")
OUT_DIR = os.path.join(ROOT, "assets", "models")
DIBUAT = "2026-12-25"
AIDER_URL = "https://raw.githubusercontent.com/Aider-AI/aider/main/aider/website/_data/polyglot_leaderboard.yml"

# Seri "model sama, reasoning berbeda" dari papan Aider. Pasangan Grok 3 Mini (low/high) sengaja dikeluarkan:
# kedua run memakai penyedia berbeda (OpenRouter vs API xAI) dan versi aider berbeda, jadi biayanya tidak sebanding.
SERIES = [
    ("gpt-5", "GPT-5", "OpenAI", "reasoning_effort", [("low", "gpt-5 (low)"), ("medium", "gpt-5 (medium)"), ("high", "gpt-5 (high)")]),
    ("o3", "o3", "OpenAI", "reasoning_effort", [("default", "o3"), ("high", "o3 (high)"), ("o3-pro high", "o3-pro (high)")]),
    ("o3-mini", "o3-mini", "OpenAI", "reasoning_effort", [("medium", "o3-mini (medium)"), ("high", "o3-mini (high)")]),
    ("claude-3-7-sonnet", "Claude 3.7 Sonnet", "Anthropic", "anggaran thinking", [("tanpa thinking", "claude-3-7-sonnet-20250219 (no thinking)"), ("32k thinking", "claude-3-7-sonnet-20250219 (32k thinking tokens)")]),
    ("claude-sonnet-4", "Claude Sonnet 4", "Anthropic", "anggaran thinking", [("tanpa thinking", "claude-sonnet-4-20250514 (no thinking)"), ("32k thinking", "claude-sonnet-4-20250514 (32k thinking)")]),
    ("claude-opus-4", "Claude Opus 4", "Anthropic", "anggaran thinking", [("tanpa thinking", "claude-opus-4-20250514 (no think)"), ("32k thinking", "claude-opus-4-20250514 (32k thinking)")]),
    ("gemini-2.5-flash", "Gemini 2.5 Flash", "Google", "anggaran thinking", [("tanpa thinking", "gemini-2.5-flash-preview-05-20 (no think)"), ("24k thinking", "gemini-2.5-flash-preview-05-20 (24k think)")]),
    ("gemini-2.5-pro", "Gemini 2.5 Pro", "Google", "anggaran thinking", [("thinking default", "gemini-2.5-pro-preview-06-05 (default think)"), ("32k thinking", "gemini-2.5-pro-preview-06-05 (32k think)")]),
    ("deepseek-v3.2", "DeepSeek-V3.2-Exp", "DeepSeek", "mode chat/reasoner", [("chat", "DeepSeek-V3.2-Exp (Chat)"), ("reasoner", "DeepSeek-V3.2-Exp (Reasoner)")]),
]
CATATAN_TITIK = {
    "o3": "perintah tanpa --reasoning-effort (nilai default API saat run)",
    "o3-pro (high)": "model terpisah (o3-pro) dengan harga sendiri; harness Aider sama",
}


def extract_from_yaml(path):
    """Ambil field yang dipakai lab dari YAML papan Aider (berkas mentah boleh berawalan header fetch-text)."""
    import yaml
    txt = open(path, encoding="utf-8").read()
    rows = yaml.safe_load(txt[txt.index("- dirname"):])
    by_model = {r["model"]: r for r in rows}
    out = []
    for sid, label, vendor, ctrl, pts in SERIES:
        for lvl, m in pts:
            r = by_model[m]
            out.append({
                "model": m, "dirname": r["dirname"], "date": str(r["date"]), "test_cases": r["test_cases"],
                "pass_rate_1": r["pass_rate_1"], "pass_rate_2": r["pass_rate_2"], "pass_num_2": r["pass_num_2"], "total_cost": r["total_cost"],
                "seconds_per_case": r["seconds_per_case"], "prompt_tokens": r.get("prompt_tokens"),
                "completion_tokens": r.get("completion_tokens"), "reasoning_effort": r.get("reasoning_effort"),
                "thinking_tokens": r.get("thinking_tokens"), "edit_format": r["edit_format"],
                "command": r["command"], "versions": r["versions"], "commit_hash": r["commit_hash"],
            })
    os.makedirs(os.path.dirname(AIDER_JSON), exist_ok=True)
    meta = {"_sumber": AIDER_URL, "_lisensi": "Apache-2.0 (github.com/Aider-AI/aider)", "_diunduh": DIBUAT,
            "_catatan": "subset run Aider Polyglot untuk seri effort M25; field disalin apa adanya dari YAML", "runs": out}
    json.dump(meta, open(AIDER_JSON, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"subset Aider: {len(out)} run → {os.path.relpath(AIDER_JSON, ROOT)}")


def g_per_doubling(x0, y0, x1, y1):
    """Poin skor per penggandaan biaya; None bila rasio biaya < 1,1 (tak stabil, aturan lab R25 §7.1)."""
    r = x1 / x0
    return None if r < 1.1 else (y1 - y0) / math.log2(r)


def build_aider():
    src = json.load(open(AIDER_JSON, encoding="utf-8"))
    runs = {r["model"]: r for r in src["runs"]}
    seri = []
    for sid, label, vendor, ctrl, pts in SERIES:
        titik = []
        for lvl, m in pts:
            r = runs[m]
            n = r["test_cases"]
            titik.append({
                "level": lvl, "model": m, "tanggal": r["date"], "n": n,
                "lulus": r["pass_rate_2"], "lulus1": r["pass_rate_1"], "lulus_n": r["pass_num_2"],
                "usd": round(r["total_cost"] / n, 6), "detik": r["seconds_per_case"],
                "tok_out": round(r["completion_tokens"] / n, 1) if r.get("completion_tokens") else None,
                "tok_in": round(r["prompt_tokens"] / n, 1) if r.get("prompt_tokens") else None,
                "perintah": r["command"].strip('"'), "catatan": CATATAN_TITIK.get(m),
            })
        seri.append({"id": sid, "label": label, "vendor": vendor, "kontrol": ctrl, "titik": titik})
    return {
        "sumber": "Aider LLM Leaderboards — Polyglot (225 latihan Exercism dalam C++, Go, Java, JavaScript, Python, Rust)",
        "url": "https://aider.chat/docs/leaderboards/", "url_data": AIDER_URL, "lisensi": "Apache-2.0",
        "diunduh": DIBUAT,
        "catatan": ("lulus = pass_rate_2 (lulus unit test setelah satu kesempatan memperbaiki); lulus1 = pass_rate_1; lulus_n = pass_num_2 (jumlah latihan lulus); "
                    "usd = total_cost / test_cases; detik = seconds_per_case; tok_out / tok_in = completion_tokens / "
                    "prompt_tokens dibagi test_cases (dua percobaan ikut terhitung; null bila run tidak mencatatnya). "
                    "Tanggal = tanggal run 2025; papan berhenti diperbarui 2025-10-03. Biaya mengikuti harga API saat run."),
        "seri": seri,
    }


def build_harga(r25, r45):
    """Gabungkan snapshot harga: R45 (lengkap dengan cache & ambang) + tarif off-peak DeepSeek dari R25."""
    pick = ["gpt-6.3-astra", "gpt-6.2-sol", "gpt-6.1-terra", "gpt-6-luna", "claude-fable-5-2", "claude-opus-5-6",
            "claude-sonnet-5-6", "claude-haiku-5-5", "gemini-4-carbon", "gemini-4-neon", "gemini-helium",
            "deepseek-flash", "deepseek-v4-pro", "grok-4.7"]
    rows45 = {m["id"]: m for m in r45["harga_snapshot"]["model"]}
    r25rows = {m["model"]: m for m in r25["harga_snapshot"]["rows"]}
    baris = []
    for mid in pick:
        m = rows45[mid]
        row = {"id": mid, "nama": m["nama"], "vendor": m["vendor"], "in": m["p_in"], "cache": m["p_cache"], "out": m["p_out"],
               "ambang": m["ambang"], "ambang_inklusif": m["ambang_inklusif"],
               "long": ({k: m["long"][k] for k in ("p_in", "p_cache", "p_out")} if m.get("long") else None),
               "url": m["url"], "sumber": "R45 harga_snapshot (halaman harga resmi)"}
        if mid.startswith("deepseek"):
            key = "deepseek-flash (V4.1-Flash-1214)" if mid == "deepseek-flash" else "deepseek-v4-pro (V4-Pro-0813)"
            off = r25rows[key + " off-peak"]
            row["nama"] = m["nama"] + " · peak"
            baris.append(row)
            baris.append(dict(row, id=mid + "-offpeak", nama=m["nama"] + " · off-peak", **{"in": off["in"], "cache": off["cached"], "out": off["out"]},
                              sumber="R25 harga_snapshot (api-docs.deepseek.com/quick_start/pricing)"))
            continue
        baris.append(row)
    return {"sumber": "halaman harga resmi OpenAI, Anthropic, Google, DeepSeek, xAI (dibaca riset R45/R25)",
            "tanggal": "2026-12-24", "satuan": "USD per 1 juta token",
            "catatan": ("ambang = input di atas nilai ini memakai tarif 'long' untuk semua token permintaan "
                        "(OpenAI > 272.000, Haiku 5.5 > 100.000, xAI ≥ 200.000)."),
            "preset_effort_ilustratif": r25["harga_snapshot"]["preset_effort_ilustratif"],
            "baris": baris}


def rerun_summary():
    """Ringkas uji ulang builder (code/out/scratchpad_rerun.jsonl) per sel."""
    if not os.path.exists(RERUN):
        return None
    agg = defaultdict(lambda: {"benar": 0, "soal": 0, "starts": set()})
    for line in open(RERUN, encoding="utf-8"):
        r = json.loads(line)
        a = agg[(r["format"], r["n_digits"])]
        if r["start"] in a["starts"]:
            continue
        a["starts"].add(r["start"])
        a["benar"] += r["correct"]
        a["soal"] += r["trials"]
    return [{"format": f, "n_digits": n, "benar": a["benar"], "soal": a["soal"]} for (f, n), a in sorted(agg.items())]


def write_asset(name, comment, obj):
    js = json.dumps(obj, ensure_ascii=False, separators=(",", ":"))
    body = (f"/* {name} — {comment}\n   Dibuat oleh modules/m25-reasoning/code/buat_aset.py ({DIBUAT}). Sumber dan lisensi: {name}.NOTICE.md */\n"
            "(function () { var V = (window.VAI = window.VAI || {}); V.assets = V.assets || {};\n"
            f"V.assets['{name}'] = {js};\n}})();\n")
    path = os.path.join(OUT_DIR, name + ".js")
    open(path, "w", encoding="utf-8", newline="\n").write(body)
    print(f"{name}.js: {len(body.encode('utf-8')):,} byte · sha256(json) {hashlib.sha256(js.encode('utf-8')).hexdigest()[:16]}…")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--yaml", help="berkas YAML papan Aider (mentah) untuk membuat ulang subset")
    args = ap.parse_args()
    if args.yaml:
        extract_from_yaml(args.yaml)
    r25 = json.load(open(R25, encoding="utf-8"))
    r45 = json.load(open(R45, encoding="utf-8"))

    aider = build_aider()
    harga = build_harga(r25, r45)
    sc = r25["systemcard_error"]
    reasoning = {
        "format": "reasoning-data-v1",
        "meta": {"dibuat": DIBUAT, "skrip": "modules/m25-reasoning/code/buat_aset.py",
                 "catatan": "ARC Prize tidak dibundel (ToS melarang reproduksi); dikutip di prosa modul dengan tautan."},
        "aider": aider,
        "systemcard": {"sumber": sc["_sumber"], "tanggal": sc["_tanggal"], "kondisi": sc["kondisi"], "seri": sc["seri"]},
        "harga": harga,
    }
    write_asset("reasoning-data", "data bersumber untuk lab-error-vs-effort dan lab-ekonomi-thinking (M25)", reasoning)

    sk = r25["scratchpad_kurva"]
    scratch = {
        "format": "scratchpad-kurva-v1",
        "meta": {"sumber": sk["_sumber"], "tanggal": sk["_tanggal"], "presisi": sk["presisi"],
                 "model": "Qwen/Qwen2.5-0.5B", "revisi": "060db6499f32faf8b98477b0a26969ef7d8b9987",
                 "lisensi_model": "Apache-2.0", "layer": 24, "parameter": 494032768,
                 "skrip": "modules/m25-reasoning/code/scratchpad_cpu.py (protokol sama dengan skrip riset)",
                 "dibuat": DIBUAT, "uji_ulang_builder": rerun_summary()},
        "cells": sk["cells"],
    }
    write_asset("scratchpad-kurva", "akurasi penjumlahan n digit Qwen2.5-0.5B, langsung vs coretan (pengukuran CPU)", scratch)

    # ---- ringkasan + vektor uji (dipakai selftest lab) ----
    print("\nSeri Aider (lulus % · USD/latihan · detik · token keluaran/latihan):")
    for s in aider["seri"]:
        print(f"  {s['label']}")
        prev = None
        for t in s["titik"]:
            g = g_per_doubling(prev["usd"], prev["lulus"], t["usd"], t["lulus"]) if prev else None
            gs = "" if prev is None else ("  g = —" if g is None else f"  g = {g:.4f} poin/penggandaan")
            print(f"    {t['level']:18s} {t['lulus']:5.1f}%  ${t['usd']:.6f}  {t['detik']:6.1f} s  tok {t['tok_out']}{gs}")
            prev = t
    print("\nHarga (in/cache/out per 1M):")
    for b in harga["baris"]:
        print(f"  {b['nama']:36s} {b['in']}/{b['cache']}/{b['out']}  ambang {b['ambang']}")
    rs = scratch["meta"]["uji_ulang_builder"]
    if rs:
        ref = {(c["format"], c["n_digits"]): c for c in sk["cells"]}
        print("\nUji ulang scratchpad (builder) vs riset:")
        for r in rs:
            c = ref[(r["format"], r["n_digits"])]
            print(f"  {r['format']:6s} n={r['n_digits']:2d}: {r['benar']}/{r['soal']} vs riset {c['benar']}/{c['soal']}"
                  f"{' (sebagian)' if r['soal'] < c['soal'] else ''}")


if __name__ == "__main__":
    main()
