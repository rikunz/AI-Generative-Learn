"""M36 · Pembuat aset tabel-generasi (assets/models/tabel-generasi.js).

[dijalankan] instan. Aset ini tabel bersumber: isinya diambil apa adanya dari sidecar riset
research/data/R36-generasi-multimodal.json (kunci "tabel_generasi"); builder hanya mengemasnya
menjadi skrip klasik yang mengisi VAI.assets['tabel-generasi'] (halaman file:// tidak bisa fetch).

Pemakaian (dari folder mana pun):  python buat_tabel_generasi.py
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SRC = ROOT / "research" / "data" / "R36-generasi-multimodal.json"
OUT = ROOT / "assets" / "models" / "tabel-generasi.js"

data = json.loads(SRC.read_text(encoding="utf-8"))["tabel_generasi"]
baris = data["baris"]
kolom = ["nama", "organisasi", "tanggal", "jenis", "pola", "terbuka", "ukuran", "lisensi", "inti", "sumber", "keyakinan"]
for b in baris:
    hilang = [k for k in kolom if k not in b]
    assert not hilang, (b.get("nama"), hilang)
aset = {
    "format": "tabel-generasi-v1",
    "meta": {"sumber": data["_sumber"], "tanggal": data["_tanggal"], "pola": data["_pola"],
             "kolom": kolom, "dikemas": "builder M36, 26 Des 2026"},
    "baris": baris,
}
js = ("/* tabel-generasi — model generasi gambar dan video (terbuka dan tertutup) dengan pola, ukuran, lisensi, dan sumber per baris.\n"
      "   Dikemas builder M36 (26 Des 2026) oleh code/buat_tabel_generasi.py dari sidecar riset R36. Sumber dan lisensi: tabel-generasi.NOTICE.md. */\n"
      "(function () { var V = (window.VAI = window.VAI || {}); V.assets = V.assets || {};\n"
      "V.assets['tabel-generasi'] = " + json.dumps(aset, ensure_ascii=False, separators=(",", ":")) + ";\n})();\n")
OUT.write_text(js, encoding="utf-8")
n_buka = sum(1 for b in baris if b["terbuka"])
per_pola = {}
for b in baris:
    k = b["pola"].split(" ")[0]
    per_pola[k] = per_pola.get(k, 0) + 1
print(f"{OUT.relative_to(ROOT)}: {len(baris)} baris ({n_buka} terbuka, {len(baris) - n_buka} tertutup), {OUT.stat().st_size} byte")
print("per pola (kata pertama):", per_pola)
