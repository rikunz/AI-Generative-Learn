"""Periksa apakah jawaban mengikuti pola Bahasa Mini. Contoh: python cek_jawaban.py "hewan dewi adalah kucing ." """
import re
import sys

POLA = [
    r"^hewan [a-z]+ adalah [a-z]+ \.$",
    r"^[a-z]+ tinggal di [a-z]+ \.$",
    r"^[a-z]+ [a-z]+ berwarna [a-z]+ \.$",
]

def cek(teks: str) -> bool:
    return any(re.match(p, teks.strip()) for p in POLA)

if __name__ == "__main__":
    teks = " ".join(sys.argv[1:])
    ok = cek(teks)
    print("sah" if ok else "tidak sah: " + teks)
    sys.exit(0 if ok else 1)
