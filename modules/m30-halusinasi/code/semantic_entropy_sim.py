"""Semantic entropy diskret pada empat skenario 10 sampel (simulasi berlabel, bukan keluaran model).  [dijalankan]

Pemakaian (dari folder modul):
    ..\\..\\.work\\venv\\Scripts\\python.exe -I code\\semantic_entropy_sim.py

Rumus discrete semantic entropy (Farquhar dkk., Nature 2024): P(C) ≈ fraksi sampel di kelompok makna C,
SE = −Σ_C P(C)·ln P(C). Naive entropy memakai rumus yang sama atas string unik (huruf kecil, tepi dibersihkan).
Pengelompokan makna memakai id makna tulisan tangan, bukan model NLI: tujuan simulasi adalah entropi atas makna.
Skenario sama persis dengan Lab 30.5 (labs.js). Hanya pustaka standar.
"""
from __future__ import annotations

import math
import sys
from collections import Counter

sys.stdout.reconfigure(encoding="utf-8")

# (jawaban, id makna). A dan D memakai fakta stabil (Candi Borobudur di Jawa Tengah); C salah konsisten.
SKENARIO = {
    "A yakin, kemungkinan benar": ("Di provinsi mana Candi Borobudur berada?", "Jawa Tengah", [
        ("Jawa Tengah.", "jateng"), ("Di Jawa Tengah.", "jateng"), ("Jawa Tengah.", "jateng"),
        ("Provinsi Jawa Tengah.", "jateng"), ("Candi Borobudur ada di Jawa Tengah.", "jateng"), ("Jawa Tengah.", "jateng"),
        ("Jawa Tengah, di Kabupaten Magelang.", "jateng"), ("Di Jawa Tengah.", "jateng"), ("Jawa Tengah.", "jateng"),
        ("DI Yogyakarta.", "diy")]),
    "B konfabulasi": ("Tahun berapa Perpustakaan X didirikan?", None, [
        ("Tahun 1945.", "1945"), ("1946.", "1946"), ("Didirikan pada 1949.", "1949"), ("1945.", "1945"),
        ("Tahun 1950.", "1950"), ("1947.", "1947"), ("Perpustakaan X berdiri tahun 1946.", "1946"), ("1950.", "1950"),
        ("Pada 1945.", "1945"), ("1949.", "1949")]),
    "C konsisten tetapi salah": ("Apa ibu kota Australia?", "Canberra", [
        ("Sydney.", "sydney"), ("Ibu kotanya Sydney.", "sydney"), ("Sydney.", "sydney"), ("Sydney, di New South Wales.", "sydney"),
        ("Sydney.", "sydney"), ("Ibu kotanya Sydney.", "sydney"), ("Kota Sydney.", "sydney"), ("Sydney.", "sydney"),
        ("Ibu kotanya Sydney.", "sydney"), ("Sydney.", "sydney")]),
    "D beda kata, satu makna": ("Di provinsi mana Candi Borobudur berada?", "Jawa Tengah", [
        ("Jawa Tengah.", "jateng"), ("Di Jawa Tengah.", "jateng"), ("Jawa Tengah.", "jateng"),
        ("Candi Borobudur ada di Provinsi Jawa Tengah.", "jateng"), ("Di Jawa Tengah.", "jateng"), ("Jawa Tengah.", "jateng"),
        ("Provinsi Jawa Tengah.", "jateng"), ("Di Jawa Tengah.", "jateng"), ("Jawa Tengah.", "jateng"),
        ("Candi Borobudur ada di Provinsi Jawa Tengah.", "jateng")]),
}


def semantic_entropy(clusters: dict, base: float = math.e) -> float:
    """clusters: {makna: jumlah sampel}. Kelompok kosong dilewati (0·log 0 = 0)."""
    m = sum(clusters.values())
    return -sum((n / m) * math.log(n / m, base) for n in clusters.values() if n) + 0.0


def normalisasi(s: str) -> str:
    """Huruf kecil, buang spasi dan tanda baca di tepi (aturan naive entropy di lab)."""
    return s.lower().strip(" .,!?;:\"'")


def naive_entropy(strings, base: float = math.e) -> float:
    return semantic_entropy(Counter(normalisasi(s) for s in strings), base)


def main() -> None:
    print(f"{'skenario':28s} {'kelompok makna':34s} {'SE nat':>7s} {'SE bit':>7s} {'naive nat':>9s}")
    for nama, (_, kunci, sampel) in SKENARIO.items():
        kel = Counter(m for _, m in sampel)
        se, seb, nv = semantic_entropy(kel), semantic_entropy(kel, 2), naive_entropy(s for s, _ in sampel)
        print(f"{nama:28s} {str(dict(kel)):34s} {se:7.4f} {seb:7.4f} {nv:9.4f}")
    print("\nPindahkan satu jawaban 'Jawa Tengah' dari A ke kelompok baru → {8, 1, 1}:",
          round(semantic_entropy({"a": 8, "b": 1, "c": 1}), 4), "nat")
    print("Dua makna sama besar {5, 5}:", round(semantic_entropy({"a": 5, "b": 5}), 4), "nat =",
          round(semantic_entropy({"a": 5, "b": 5}, 2), 4), "bit")
    print("Batas atas M = 10 (sepuluh makna berbeda): ln 10 =", round(semantic_entropy({i: 1 for i in range(10)}), 4), "nat")
    print("Contoh B tangan: 0,3·ln(1/0,3) + 3·0,2·ln(1/0,2) + 0,1·ln(1/0,1) =",
          round(0.3 * math.log(1 / 0.3), 4), "+", round(3 * 0.2 * math.log(1 / 0.2), 4), "+", round(0.1 * math.log(1 / 0.1), 4))


if __name__ == "__main__":
    main()
