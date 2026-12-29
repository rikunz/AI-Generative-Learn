"""Satu karakter yang berubah di depan prompt membuang cache untuk semua token sesudahnya.

M27 · Prompting & Context Engineering · tingkat verifikasi [dijalankan] (tiktoken 0.14.0, encoding o200k_base).
Prompt caching memakai ulang KV state AWALAN token yang identik. Skrip ini mencari indeks token pertama yang
berbeda antara dua versi system prompt: hanya token sebelum indeks itu yang bisa dipakai ulang.

Jalankan:  python code/awalan_rusak.py   (di Windows: set PYTHONIOENCODING=utf-8)
"""
import tiktoken

enc = tiktoken.get_encoding("o200k_base")
INTI = ("Kamu adalah asisten layanan pelanggan Toko Buku Nusantara. Jawab dalam Bahasa Indonesia yang sopan dan ringkas. "
        "Ikuti kebijakan pengembalian: barang dapat dikembalikan dalam 7 hari dengan struk. "
        "Jangan menjanjikan diskon yang tidak tercantum di katalog.")
JAM = "Waktu sekarang: 2026-12-24 10:{:02d}."


def first_diff(x: str, y: str):
    """(jumlah token versi 1, jumlah token versi 2, indeks token pertama yang berbeda)."""
    ex, ey = enc.encode(x), enc.encode(y)
    i = 0
    while i < min(len(ex), len(ey)) and ex[i] == ey[i]:
        i += 1
    return len(ex), len(ey), i


skenario = {
    "jam_di_awal": (JAM.format(15) + "\n" + INTI, JAM.format(16) + "\n" + INTI),
    "jam_di_akhir": (INTI + "\n" + JAM.format(15), INTI + "\n" + JAM.format(16)),
    "spasi_ganda": (INTI, INTI.replace("7 hari", "7  hari")),
}
print("token inti:", len(enc.encode(INTI)))
for nama, (v1, v2) in skenario.items():
    n1, n2, i = first_diff(v1, v2)
    print(f"{nama:13s} token {n1} vs {n2}; token pertama berbeda di indeks {i} -> {i} token awalan dipakai ulang")
ids = enc.encode(skenario["jam_di_awal"][0])
print("14 token pertama (jam di awal):", "|".join(enc.decode([t]) for t in ids[:14]))
print("token ke-15 versi 1 vs 2:", repr(enc.decode([ids[14]])), "vs", repr(enc.decode([enc.encode(skenario["jam_di_awal"][1])[14]])))
# Dampak pada prompt nyata: awalan 50.000 token dengan jam di baris pertama -> hampir semuanya ditulis ulang tiap menit.
P = 50_000
print(f"awalan {P} token, jam di awal : {P - 14} token ditulis ulang tiap menit")
print(f"awalan {P} token, jam di akhir: {77 - 75} token terakhir ditulis ulang, {P - (77 - 75)} token tetap dibaca dari cache")
