"""selisih_eci.py — selisih waktu garis depan bobot terbuka vs tertutup dari CSV ECI Epoch AI.

Tingkat verifikasi: [dijalankan] (Python 3.12, hanya pustaka standar).

Data: https://epoch.ai/data/eci_scores.csv (CC BY 4.0, atribusi Epoch AI). Snapshot kursus diunduh
riset R44 pada 24 Des 2026 (292 baris). Unduh ulang untuk melihat keadaan hari ini.

Pemakaian:
    python code/selisih_eci.py <path/eci_scores.csv> [--sejak 2024-01-01]

Algoritma (R44 §2.6):
1. urutkan model menurut tanggal rilis;
2. garis depan = running maximum ECI per kelompok akses ("Closed weights" vs "Open weights");
3. untuk tiap titik baru garis depan terbuka (tanggal t, skor s), cari model tertutup PERTAMA
   dengan ECI >= s (tanggal t'); selisih = t - t'.
Model berakses "Limited access" atau "Unknown" masuk kelompok "Other" di CSV dan tidak ikut.
"""
import csv
import statistics
import sys
from datetime import date


def baca(path):
    rows = []
    with open(path, encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            if r["eci"] and r["date"]:
                rows.append({"nama": r["Display name"], "eci": float(r["eci"]),
                             "tgl": date.fromisoformat(r["date"]), "grup": r["Accessibility group"]})
    rows.sort(key=lambda r: r["tgl"])   # sort stabil: urutan CSV dipertahankan untuk tanggal sama
    return rows


def garis_depan(rows, grup):
    best, out = float("-inf"), []
    for r in rows:
        if r["grup"] == grup and r["eci"] > best:
            best = r["eci"]
            out.append(r)
    return out


def selisih(rows, sejak):
    tertutup, terbuka = garis_depan(rows, "Closed weights"), garis_depan(rows, "Open weights")
    hasil = []
    for o in terbuka:
        if o["tgl"] < sejak:
            continue
        c = next((c for c in tertutup if c["eci"] >= o["eci"]), None)
        if c is None:          # belum ada model tertutup setinggi ini: terbuka memimpin
            continue
        hari = (o["tgl"] - c["tgl"]).days
        hasil.append((o, c, hari, round(hari / 30.44, 1)))
    return tertutup, terbuka, hasil


if __name__ == "__main__":
    path = sys.argv[1]
    sejak = date.fromisoformat(sys.argv[sys.argv.index("--sejak") + 1]) if "--sejak" in sys.argv else date(2024, 1, 1)
    rows = baca(path)
    tertutup, terbuka, hasil = selisih(rows, sejak)
    print(f"{len(rows)} model ber-ECI; titik garis depan: tertutup {len(tertutup)}, terbuka {len(terbuka)} (seluruh CSV)")
    for o, c, hari, bln in hasil:
        print(f"{o['nama']:<36} {o['eci']:7.2f} {o['tgl']}  <- {c['nama']:<26} {c['tgl']}  {hari:4d} hari = {bln} bulan")
    b25 = [bln for o, c, hari, bln in hasil if o["tgl"] >= date(2025, 1, 1)]
    print(f"sejak 2025: {len(b25)} titik, selisih {min(b25)}-{max(b25)} bulan, median {statistics.median(b25)}")
    bt = max((r for r in rows if r["grup"] == "Closed weights"), key=lambda r: r["eci"])
    bo = max((r for r in rows if r["grup"] == "Open weights"), key=lambda r: r["eci"])
    print(f"teratas: tertutup {bt['nama']} {bt['eci']} | terbuka {bo['nama']} {bo['eci']} | selisih {bt['eci'] - bo['eci']:.2f} poin")
