"""buat_aset_tabel.py — kemas tabel status arsitektur alternatif menjadi aset browser (modul M21).

[dijalankan] Python 3.12, pustaka standar saja. Membaca sidecar riset research/data/R21-arsitektur-alternatif.json
(kunci tabel_status, 16 baris, dibaca agen riset 24 Des 2026) dan menulis assets/models/tabel-alternatif.js yang
mengisi VAI.assets['tabel-alternatif']. Nilai disalin apa adanya; hanya metadata pengemasan yang ditambahkan, kecuali satu
klarifikasi di KOREKSI (orchestrator 25 Des 2026, review M21: Gemini Diffusion tertutup, metodenya tidak dicek).

Jalankan dari folder modul:
  ..\\..\\.work\\venv\\Scripts\\python.exe code\\buat_aset_tabel.py
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SRC = ROOT / "research" / "data" / "R21-arsitektur-alternatif.json"
OUT = ROOT / "assets" / "models" / "tabel-alternatif.js"

KOREKSI = {"diffusion-lab-besar": {"gagasan": "Fine-tune atau desain ulang model AR besar menjadi diffusion per blok untuk decoding cepat (DiffusionGemma, Nemotron-Labs-Diffusion). Gemini Diffusion tertutup dan metodenya tidak dicek di kursus ini."}}

STATUS = ["riset", "bobot-terbuka-riset", "dikirim-hibrida", "dikirim-api", "dikirim-bobot-terbuka",
          "eksperimental", "tidak-diketahui"]


def main():
    side = json.loads(SRC.read_text(encoding="utf-8"))["tabel_status"]
    baris = side["baris"]
    for b in baris:                                   # pemeriksaan bentuk: setiap baris bersumber dan bertanggal
        assert b["status"] in STATUS, b["id"]
        assert b["dicek"] == "2026-12-24", b["id"]
        assert b["url"] or b["status"] == "tidak-diketahui", b["id"]
        b.update(KOREKSI.get(b["id"], {}))
    aset = {
        "format": "tabel-alternatif-v1",
        "meta": {
            "sumber": side["_sumber"],
            "tanggal": side["_tanggal"],
            "catatan": side["_catatan"],
            "dibuat": "2026-12-25",
            "skrip": "modules/m21-arsitektur-alternatif/code/buat_aset_tabel.py",
            "status": STATUS,
        },
        "baris": baris,
    }
    js = ("/* tabel-alternatif — status keluarga arsitektur di luar Transformer autoregresif (16 baris, per 24 Des 2026).\n"
          "   Dikemas builder M21 (25 Des 2026) dari sidecar riset R21 (tabel_status). Sumber dan lisensi: "
          "tabel-alternatif.NOTICE.md. */\n"
          "(function () { var V = (window.VAI = window.VAI || {}); V.assets = V.assets || {};\n"
          "V.assets['tabel-alternatif'] = " + json.dumps(aset, ensure_ascii=False, separators=(",", ":")) + ";\n"
          "})();\n")
    OUT.write_text(js, encoding="utf-8")
    st = Counter(b["status"] for b in baris)
    sb = Counter(b["sumbu"] for b in baris)
    loop = [b["id"] for b in baris if any("loop" in b[k].lower() for k in ("keluarga", "gagasan", "bukti"))]
    print(f"baris: {len(baris)}")
    print("per status:", dict(sorted(st.items(), key=lambda x: -x[1])))
    print("per sumbu:", dict(sb))
    print("cari 'loop' (keluarga/gagasan/bukti):", loop)
    print(f"ditulis {OUT.relative_to(ROOT)}: {OUT.stat().st_size} byte")


if __name__ == "__main__":
    main()
