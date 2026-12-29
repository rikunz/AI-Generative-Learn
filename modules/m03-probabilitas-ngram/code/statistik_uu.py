"""statistik_uu.py — hukum Zipf, ledakan konteks, dan sampel n-gram pada teks UU 28/2014 (M03).

[dijalankan] Python 3.12.10 + numpy 2.5.5 di .work/venv, 24 Des 2026 (±3 detik). Hitungan frekuensi, bukan training.

Membaca teks dari aset kursus assets/models/teks-uu28-2014.js (dibuat code/buat_aset_uu28.py).
Tokenisasi (R03 §2.9, §7.4):
- kata: regex [a-z]+(-[a-z]+)* pada teks huruf kecil;
- karakter: huruf kecil, akhir baris → spasi, hapus semua selain a–z dan spasi TANPA diganti spasi, rapatkan spasi (V = 27).
Teks diperlakukan sebagai satu aliran (tanpa <s>/</s>), seperti tabel R03.

Jalankan dari folder modul:
    ../../.work/venv/Scripts/python.exe code/statistik_uu.py
"""
from __future__ import annotations

import collections
import json
import math
import pathlib
import re

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[3]
js = (ROOT / "assets" / "models" / "teks-uu28-2014.js").read_text(encoding="utf-8")
teks = json.loads(re.search(r"\n  text: (\".*\")\n\}; \}\)\(\);", js, re.S).group(1))
kata = re.findall(r"[a-z]+(?:-[a-z]+)*", teks.lower())
karakter = list(re.sub(r" +", " ", re.sub(r"[^a-z ]", "", teks.lower().replace("\n", " "))))
print(f"teks: {len(teks.encode('utf-8'))} byte, {len(teks)} code point; {len(kata)} token kata; {len(karakter)} karakter (V = {len(set(karakter))})")


def zipf(tokens, label):
    c = collections.Counter(tokens)
    N, V = sum(c.values()), len(c)
    f = np.array(sorted(c.values(), reverse=True), float)
    r = np.arange(1, V + 1)

    def slope(lo, hi):
        s = slice(lo - 1, min(hi, V))
        b, a = np.polyfit(np.log10(r[s]), np.log10(f[s]), 1)
        return round(float(b), 4)

    hap = sum(1 for v in c.values() if v == 1)
    print(f"\n# Zipf — {label}")
    print(f"N = {N}, V = {V}; kemiringan semua {slope(1, V)}, 1–1.000 {slope(1, 1000)}, 10–1.000 {slope(10, 1000)}")
    print(f"cakupan 10/100/1.000 teratas = {f[:10].sum() / N:.4f} / {f[:100].sum() / N:.4f} / {f[:1000].sum() / N:.4f}")
    print(f"hapax = {hap} ({hap / V:.4f} tipe, {hap / N:.4f} token); frekuensi peringkat 1/2/3/10/100 = {[int(f[i - 1]) for i in (1, 2, 3, 10, 100)]}")
    print("teratas:", c.most_common(12))


zipf(kata, "UU 28/2014, kata huruf kecil")
for nama, fr in [("sintetis 120, 60, 40, 30", [120, 60, 40, 30]), ("sintetis 8, 4, 2, 1", [8, 4, 2, 1])]:
    x, y = np.log10(np.arange(1, len(fr) + 1)), np.log10(fr)
    print(f"{nama}: kemiringan {np.polyfit(x, y, 1)[0]:.4f}; cakupan 1 = {fr[0] / sum(fr):.4f}, cakupan 2 = {sum(fr[:2]) / sum(fr):.4f}")


def ledakan(seq, nmax, V, label):
    print(f"\n# konteks mungkin V^(n−1) vs konteks unik yang muncul — {label} (V = {V})")
    for n in range(1, nmax + 1):
        ctx, ng = set(), set()
        for i in range(len(seq) - n + 1):
            g = tuple(seq[i:i + n])
            ng.add(g)
            ctx.add(g[:-1])
        print(f"n = {n}: konteks mungkin {V ** (n - 1):>22,d} | konteks unik {len(ctx):>6d} | n-gram unik {len(ng):>6d}")


ledakan(kata, 5, len(set(kata)), "UU kata")
ledakan(karakter, 6, len(set(karakter)), "UU karakter")

print("\n# F_n empiris karakter (MLE in-sample: dihitung pada data latih sendiri, jadi terlalu optimistis)")
for n in range(1, 7):
    cnt = collections.Counter(tuple(karakter[i:i + n]) for i in range(len(karakter) - n + 1))
    cctx = collections.Counter()
    for g, v in cnt.items():
        cctx[g[:-1]] += v
    Nn = sum(cnt.values())
    print(f"orde {n}: {-sum(v / Nn * math.log2(v / cctx[g[:-1]]) for g, v in cnt.items()):.3f} bit/karakter")
