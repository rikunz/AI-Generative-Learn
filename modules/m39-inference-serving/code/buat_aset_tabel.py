r"""Pembuat aset assets/models/tabel-mesin-inferensi.js dari sidecar riset R39 (tabel_mesin_inferensi).

Pemilik aset: M39 Inference Engine & Serving. Tingkat verifikasi: [dijalankan] (pustaka standar saja, < 1 detik).

    cd modules/m39-inference-serving
    ..\..\.work\venv\Scripts\python.exe code\buat_aset_tabel.py

Yang dilakukan: menyalin 18 baris tabel apa adanya, memecah kolom `sumber` menjadi daftar URL, lalu menambah tiga
kolom turunan untuk filter tabel di halaman: `zona` (tempat jalan, pemetaan eksplisit per mesin di ZONA), `os`
(dibaca dari teks kolom `platform`) dan `windows_status` (dibaca dari teks kolom `windows`). Aturan turunan juga
dicatat di assets/models/tabel-mesin-inferensi.NOTICE.md.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SIDECAR = ROOT / "research" / "data" / "R39-inference-serving.json"
OUT = ROOT / "assets" / "models" / "tabel-mesin-inferensi.js"

# zona = tempat mesin biasa dijalankan (dasar Gambar 39.4); pemetaan eksplisit agar bisa diperiksa
ZONA = {
    "vLLM": "pusat-data", "SGLang": "pusat-data", "TensorRT-LLM": "pusat-data", "LMDeploy": "pusat-data", "TokenSpeed": "pusat-data",
    "llama.cpp (llama-server)": "laptop", "Ollama": "laptop", "MLX / mlx-lm": "laptop", "ONNX Runtime GenAI": "laptop",
    "OpenVINO GenAI": "laptop", "ExecuTorch": "tepi",
    "transformers.js (@huggingface/transformers)": "browser", "WebLLM (@mlc-ai/web-llm)": "browser", "wllama (@wllama/wllama)": "browser",
    "TGI (text-generation-inference)": "diarsipkan",
    "NVIDIA Dynamo (orkestrasi)": "orkestrasi", "llm-d (orkestrasi)": "orkestrasi", "LMCache (lapisan KV)": "orkestrasi",
}
OS_RE = {
    "linux": r"linux|ubuntu|manylinux",
    "windows": r"windows|win_amd64|win_arm64",
    "macos": r"macos|apple silicon",
    "android": r"android",
    "browser": r"browser",
}


def windows_status(teks: str) -> str:
    """Kategori dari kolom `windows` sidecar."""
    t = teks.strip().lower()
    if "dijalankan di mesin" in t:
        return "diuji"
    if t.startswith("ya (browser"):
        return "browser"
    if t.startswith("ya") or re.search(r"wheel\b.*\bada", t):
        return "tersedia"
    if t.startswith("tidak dicek"):
        return "tidak dicek"
    if t.startswith("tidak"):
        return "tidak"
    return "—"


def main() -> int:
    src = json.loads(SIDECAR.read_text(encoding="utf-8"))["tabel_mesin_inferensi"]
    rows = []
    for b in src["baris"]:
        r = dict(b)
        r["sumber"] = [u.strip() for u in b["sumber"].split(";") if u.strip()]
        r["zona"] = ZONA[b["mesin"]]
        plat = b["platform"].lower()
        r["os"] = [k for k, pat in OS_RE.items() if re.search(pat, plat)]
        r["windows_status"] = windows_status(b["windows"])
        rows.append(r)
    kolom = list(src["baris"][0].keys()) + ["zona", "os", "windows_status"]
    meta = {
        "sumber": src["_sumber"],
        "tanggal": src["_tanggal"],
        "dibuat": "2026-12-26",
        "skrip": "modules/m39-inference-serving/code/buat_aset_tabel.py",
        "catatan": "Status per 24 Des 2026. Kolom zona, os, windows_status diturunkan builder M39 (aturan di NOTICE). "
                   "'tidak dicek' = riset tidak membuka sumbernya; jangan dibaca sebagai 'tidak ada'.",
    }
    data = {"format": "tabel-mesin-inferensi-v1", "meta": meta, "kolom": kolom, "baris": rows}
    js = ("/* tabel-mesin-inferensi — mesin inferensi LLM: versi, lisensi, platform, fitur kunci, status (per 24 Des 2026).\n"
          "   Dikemas builder M39 (26 Des 2026) dari sidecar riset R39 (tabel_mesin_inferensi). Sumber dan lisensi: tabel-mesin-inferensi.NOTICE.md. */\n"
          "(function () { var V = (window.VAI = window.VAI || {}); V.assets = V.assets || {};\n"
          "V.assets['tabel-mesin-inferensi'] = " + json.dumps(data, ensure_ascii=False, separators=(",", ":")) + ";\n})();\n")
    OUT.write_text(js, encoding="utf-8")
    zona = {}
    for r in rows:
        zona[r["zona"]] = zona.get(r["zona"], 0) + 1
    win = {}
    for r in rows:
        win[r["windows_status"]] = win.get(r["windows_status"], 0) + 1
    print(f"{len(rows)} baris -> {OUT.relative_to(ROOT)} ({OUT.stat().st_size:,} byte)")
    print("zona:", zona)
    print("windows:", win)
    for r in rows:
        print(f"  {r['mesin'][:34]:34s} {r['versi'][:28]:28s} zona={r['zona']:11s} os={','.join(r['os']) or '-':22s} windows={r['windows_status']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
