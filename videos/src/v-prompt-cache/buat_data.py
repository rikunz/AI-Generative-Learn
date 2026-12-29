"""Potongan token untuk v-prompt-cache: teks, tokenizer, dan ketiga versi prompt sama dengan modules/m27-prompting-konteks/code/awalan_rusak.py.

Jalankan dari akar proyek:  .work/venv/Scripts/python.exe -X utf8 videos/src/v-prompt-cache/buat_data.py
"""
import json
from pathlib import Path

import tiktoken

enc = tiktoken.get_encoding("o200k_base")
INTI = ("Kamu adalah asisten layanan pelanggan Toko Buku Nusantara. Jawab dalam Bahasa Indonesia yang sopan dan ringkas. "
        "Ikuti kebijakan pengembalian: barang dapat dikembalikan dalam 7 hari dengan struk. "
        "Jangan menjanjikan diskon yang tidak tercantum di katalog.")
JAM = "Waktu sekarang: 2026-12-24 10:{:02d}."


def potong(teks):
    return [enc.decode([t]) for t in enc.encode(teks)]


def sama(a, b):
    """Banyaknya token di depan yang persis sama."""
    x, y, i = enc.encode(a), enc.encode(b), 0
    while i < min(len(x), len(y)) and x[i] == y[i]:
        i += 1
    return i


awal = [JAM.format(m) + "\n" + INTI for m in (15, 16)]
akhir = [INTI + "\n" + JAM.format(m) for m in (15, 16)]
D = {"tokenizer": "o200k_base", "awal": [potong(v) for v in awal], "akhir": [potong(v) for v in akhir], "samaAwal": sama(*awal), "samaAkhir": sama(*akhir),
     "bedaKarakter": sum(a != b for a, b in zip(*awal))}
Path(__file__).with_name("data.js").write_text("// Dibuat buat_data.py (tiktoken, o200k_base). Jangan diedit manual.\nwindow.DATA = " + json.dumps(D, ensure_ascii=False) + ";\n", encoding="utf-8", newline="\n")
print(len(D["awal"][0]), "token; sama di depan:", D["samaAwal"], "| jam di akhir:", D["samaAkhir"], "| karakter berbeda:", D["bedaKarakter"])
print("|".join(D["awal"][0]).replace("\n", "\\n"))
