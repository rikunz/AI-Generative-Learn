"""buat_aset_tabel_omni.py — mengemas tabel model suara & omni dari sidecar riset menjadi aset kursus (M35).

Masukan : research/data/R35-audio-omni.json -> tabel_omni (17 baris, dibuka riset R35 pada 24 Des 2026)
Keluaran: assets/models/tabel-omni.js  (mengisi VAI.assets['tabel-omni'])
Perubahan terhadap sidecar: kolom `sumber` dipecah menjadi daftar URL; ditambah dua kolom turunan untuk filter
lab (`akses` dan `pola`), diturunkan dari kolom `bobot`, `lisensi`, dan `desain` sidecar (aturan di bawah).
Nilai lain disalin apa adanya.
Jalankan dari folder modul:  ..\\..\\.work\\venv\\Scripts\\python.exe code\\buat_aset_tabel_omni.py
Tingkat verifikasi: [dijalankan] (pustaka standar saja).
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SRC = ROOT / "research" / "data" / "R35-audio-omni.json"
OUT = ROOT / "assets" / "models" / "tabel-omni.js"


def akses(row: dict) -> str:
    """bobot-tersedia | api-tertutup | belum-ada (laporan teknis saja / belum dicek)."""
    if row["lisensi"] == "syarat layanan API":
        return "api-tertutup"
    return "bobot-tersedia" if row["bobot"].startswith("ada") else "belum-ada"


def pola(row: dict) -> str:
    """Pola desain utama, dibaca dari kolom desain sidecar (urutan aturan penting)."""
    d = row["desain"].lower()
    if "thinker–talker" in d or "thinker-talker" in d:
        return "thinker-talker"
    if d.startswith("full-duplex") or "full-duplex" in d.split(";")[0] or "interaction layer" in d:
        return "full-duplex"
    if "turn-based" in d:
        return "turn-based"
    if "speech-to-speech" in d:
        return "speech-to-speech"
    if "masukan audio" in d or "audio→teks" in d:
        return "audio-masuk"
    return "lainnya"


def main() -> None:
    data = json.loads(SRC.read_text(encoding="utf-8"))["tabel_omni"]
    kolom = data["kolom"]
    baris = []
    for r in data["baris"]:
        row = dict(zip(kolom, r))
        row["sumber"] = [u.strip() for u in row["sumber"].split(";") if u.strip()]
        row["akses"] = akses(row)
        row["pola"] = pola(row)
        baris.append(row)
    aset = {
        "format": "tabel-omni-v1",
        "meta": {
            "sumber": data["_sumber"], "tanggal": data["_tanggal"], "dibuat": "2026-12-26",
            "skrip": "modules/m35-audio-omni/code/buat_aset_tabel_omni.py",
            "catatan": ("Status per 24 Des 2026. akses: bobot-tersedia (lisensi di kolom lisensi), api-tertutup "
                        "(syarat layanan; arsitektur tidak diungkap vendor), belum-ada (laporan teknis saja atau belum dicek). "
                        "pola diturunkan dari kolom desain: full-duplex, thinker-talker, speech-to-speech, turn-based, "
                        "audio-masuk, lainnya."),
        },
        "kolom": kolom + ["akses", "pola"],
        "baris": baris,
    }
    js = ("/* tabel-omni — tabel model suara & omni: organisasi, tanggal, desain, lisensi, ketersediaan bobot (per 24 Des 2026).\n"
          "   Dikemas builder M35 (26 Des 2026) dari sidecar riset R35 (tabel_omni). Sumber dan lisensi: tabel-omni.NOTICE.md. */\n"
          "(function () { var V = (window.VAI = window.VAI || {}); V.assets = V.assets || {};\n"
          "V.assets['tabel-omni'] = " + json.dumps(aset, ensure_ascii=False, separators=(",", ":")) + ";\n})();\n")
    OUT.write_text(js, encoding="utf-8")
    from collections import Counter
    print(f"{OUT.relative_to(ROOT)}: {len(baris)} baris, {OUT.stat().st_size / 1024:.1f} KB")
    print("akses:", dict(Counter(b["akses"] for b in baris)))
    print("pola :", dict(Counter(b["pola"] for b in baris)))
    for b in baris:
        print(f"  {b['model'][:42]:42s} {b['akses']:15s} {b['pola']}")


if __name__ == "__main__":
    main()
