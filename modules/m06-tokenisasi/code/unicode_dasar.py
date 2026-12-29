r"""Teks adalah byte: code point, UTF-8, normalisasi, dan akibatnya pada token.  [dijalankan]

  .work/venv/Scripts/python.exe -I modules/m06-tokenisasi/code/unicode_dasar.py
"""
import os
import sys
import unicodedata
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")            # konsol Windows (cp1252) tidak bisa mencetak emoji
os.environ.setdefault("TIKTOKEN_CACHE_DIR", str(Path(__file__).resolve().parents[3] / ".work" / "cache" / "tiktoken"))
import tiktoken                                      # noqa: E402

for s in ["A", "é", "e\u0301", "€", "ꦲ", "😀", "👍🏽", "🇮🇩"]:
    b = s.encode("utf-8")                            # str → bytes, 1–4 byte per code point
    cps = " ".join(f"U+{ord(c):04X}" for c in s)
    print(f"{s!r:12} code point: {cps:20} len={len(s)}  byte={len(b)}  {b.hex(' ').upper()}")

nfc = unicodedata.normalize("NFC", "kafe\u0301")     # menyusun: e + ◌́ → é
nfd = unicodedata.normalize("NFD", "kafé")           # mengurai: é → e + ◌́
print(nfc == nfd, len(nfc), len(nfd), unicodedata.normalize("NFKC", "ﬁ²Ａ"))
enc = tiktoken.get_encoding("o200k_base")
print("o200k NFC:", enc.encode(nfc), " NFD:", enc.encode(nfd))
try:
    "é".encode("ascii")
except UnicodeEncodeError as e:
    print("UnicodeEncodeError:", e)
print(b"\xf0\x9f\x98".decode("utf-8", errors="replace"))   # 3 dari 4 byte 😀 → U+FFFD
