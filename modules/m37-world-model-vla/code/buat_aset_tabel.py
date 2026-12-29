"""buat_aset_tabel.py — kemas tabel world model, VLA, dan WAM menjadi aset browser (modul M37).

[dijalankan] Python 3.12, pustaka standar saja. Membaca sidecar riset research/data/R37-world-model-vla.json
(kunci tabel_embodied, 30 baris; setiap baris dibuka ulang agen riset dan dicek verifikator pada 24 Des 2026) lalu
menulis assets/models/tabel-embodied.js yang mengisi VAI.assets['tabel-embodied']. Nilai baris disalin apa adanya;
yang ditambahkan hanya metadata pengemasan dan kolom `format`.

Jalankan dari folder modul:
  ..\\..\\.work\\venv\\Scripts\\python.exe code\\buat_aset_tabel.py
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SRC = ROOT / "research" / "data" / "R37-world-model-vla.json"
OUT = ROOT / "assets" / "models" / "tabel-embodied.js"
KOLOM = ["nama", "organisasi", "tanggal", "jenis", "keluaran", "ukuran", "lisensi", "bobot", "url", "dicek"]


def main() -> None:
    side = json.loads(SRC.read_text(encoding="utf-8"))["tabel_embodied"]
    rows = side["rows"]
    sah = set(side["_nilai_bobot"])
    for r in rows:                                   # pemeriksaan bentuk: kolom lengkap, bersumber, bertanggal
        assert list(r.keys()) == KOLOM, r["nama"]
        assert r["bobot"] in sah, r["nama"]
        assert r["url"].startswith("https://"), r["nama"]
        assert r["dicek"] == "2026-12-24", r["nama"]
        assert len(r["tanggal"]) in (7, 10), r["nama"]   # "2026-11" (bulan saja) atau "2025-06-02"
    aset = {
        "format": "tabel-embodied-v1",
        "meta": {
            "sumber": side["_sumber"],
            "tanggal": side["_tanggal"],
            "kolom": KOLOM,
            "nilai_bobot": side["_nilai_bobot"],
            "catatan": "Status per 24 Des 2026. Ukuran: angka paper/blog resmi atau metadata safetensors Hugging Face; "
                       "'tidak diungkap' = vendor tidak menyebutkan, '—' = tidak dinyatakan sumber. Tanggal bulan saja "
                       "('2026-11') diurutkan sebagai tanggal 1.",
            "dibuat": "2026-12-26",
            "skrip": "modules/m37-world-model-vla/code/buat_aset_tabel.py",
        },
        "rows": rows,
    }
    js = ("/* tabel-embodied — world model, VLA, dan WAM penting sampai 24 Des 2026 (30 baris).\n"
          "   Dikemas builder M37 (26 Des 2026) dari sidecar riset R37 (tabel_embodied). Sumber dan lisensi: "
          "tabel-embodied.NOTICE.md. */\n"
          "(function () { var V = (window.VAI = window.VAI || {}); V.assets = V.assets || {};\n"
          "V.assets['tabel-embodied'] = " + json.dumps(aset, ensure_ascii=False, separators=(",", ":")) + ";\n"
          "})();\n")
    OUT.write_text(js, encoding="utf-8")

    bobot = Counter(r["bobot"] for r in rows)
    def mengandung(s: str) -> int:
        return sum(1 for r in rows if s.lower() in r["jenis"].lower())
    print(f"baris: {len(rows)}  ukuran berkas: {OUT.stat().st_size} byte")
    print("per bobot:", dict(sorted(bobot.items(), key=lambda x: -x[1])))
    print("jenis mengandung 'VLA':", mengandung("VLA"), "| 'world model':", mengandung("world model"),
          "| tepat 'WAM':", sum(1 for r in rows if r["jenis"] == "WAM"))
    print("tanggal 2026:", sum(1 for r in rows if r["tanggal"].startswith("2026")),
          "| terbuka dan >= 2025:", sum(1 for r in rows if r["bobot"] == "terbuka" and r["tanggal"] >= "2025"))
    vu = side["vektor_uji"]
    assert (len(rows), bobot["terbuka"], bobot["tertutup"], bobot["terbatas"]) == (
        vu["jumlah_baris"], vu["bobot_terbuka"], vu["bobot_tertutup"], vu["bobot_terbatas"])
    assert (mengandung("VLA"), mengandung("world model")) == (vu["jenis_mengandung_VLA"], vu["jenis_mengandung_world_model"])
    print("cocok dengan vektor uji R37 §7.5: ya")


if __name__ == "__main__":
    main()
