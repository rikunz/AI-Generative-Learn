"""kontaminasi_mini.py — detektor kontaminasi n-gram pada Bahasa Mini (kembar Python lab-kontaminasi, M15). [dijalankan]

"Benchmark" = 24 soal tanya-jawab dari tabel dunia Bahasa Mini dan penjumlahan. "Korpus training" = corpus(20000, 1).
Bocoran preset: soal 0–5 bocor persis, soal 6–11 bocor sebagai parafrase (kalimat lain, jawaban sama).

Aturan deteksi (gaya GPT-3): soal tertandai bila ada n-gram kata soal yang juga ada di korpus; soal yang lebih pendek
dari n tertandai bila seluruh soal muncul berurutan di satu baris korpus. Varian "cakupan": fraksi token soal yang
tertutup n-gram cocok ≥ τ (gaya aturan "dirty" > 80% token).
Model skor ILUSTRATIF: akurasi 1,0 untuk soal bocor persis, q untuk parafrase, p (kemampuan jujur) untuk soal bersih.

Jalankan dari folder modul:  ..\\..\\.work\\venv\\Scripts\\python.exe code\\kontaminasi_mini.py
"""
from __future__ import annotations

import hashlib
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "project"))

from llm_mini.bahasa_mini import ANGKA, NAMA_DUNIA, STOI, WORLD, corpus   # noqa: E402

PASANGAN = [(1, 2), (3, 4), (2, 5), (4, 4), (0, 7), (6, 3)]
CANARY = "KANARI-BAHASA-MINI v1 " + hashlib.sha256(b"kanari-bahasa-mini-v1").hexdigest()[:16]


def soal_dan_parafrase() -> tuple[list[str], list[str]]:
    items, para = [], []
    for nm in NAMA_DUNIA:
        w = WORLD[nm]
        items += [f"apa hewan {nm} ? {w['hewan']} .", f"hewan {nm} berwarna apa ? {w['warna']} .", f"{nm} tinggal di mana ? {w['tempat']} ."]
        para += [f"hewan {nm} adalah apa ? {w['hewan']} .", f"berwarna apa hewan {nm} ? {w['warna']} .", f"di mana {nm} tinggal ? {w['tempat']} ."]
    for a, b in PASANGAN:
        items.append(f"{ANGKA[a]} tambah {ANGKA[b]} sama dengan apa ? {ANGKA[a + b]} .")
        para.append(f"apa {ANGKA[a]} tambah {ANGKA[b]} ? {ANGKA[a + b]} .")
    for s in items + para:
        assert all(t in STOI for t in s.split()), s          # semua token ada di vocab Bahasa Mini v1
    return items, para


def grams(lines: list[str], n: int) -> set[tuple]:
    S = set()
    for l in lines:
        w = (l + " </s>").split()
        for i in range(len(w) - n + 1):
            S.add(tuple(w[i:i + n]))
    return S


def cakupan(item: str, lines: list[str], S: set, n: int) -> float:
    """Fraksi token soal yang tertutup n-gram cocok (soal pendek: 1 bila muncul utuh di satu baris, selain itu 0)."""
    w = item.split()
    if len(w) < n:
        pad = " " + " ".join(w) + " "
        return 1.0 if any(pad in " " + l + " </s> " for l in lines) else 0.0
    cov = [False] * len(w)
    for i in range(len(w) - n + 1):
        if tuple(w[i:i + n]) in S:
            for j in range(i, i + n):
                cov[j] = True
    return sum(cov) / len(w)


def deteksi(items: list[str], lines: list[str], n: int, tau: float | None = None) -> list[int]:
    S = grams(lines, n)
    out = []
    for i, it in enumerate(items):
        c = cakupan(it, lines, S, n)
        if (c > 0 if tau is None else c >= tau):
            out.append(i)
    return out


def skor(status: list[str], terdeteksi: list[int], p: float = 0.40, q: float = 0.85) -> tuple[float, float | None, float]:
    acc = [1.0 if s == "persis" else q if s == "parafrase" else p for s in status]
    bersih = [a for i, a in enumerate(acc) if i not in set(terdeteksi)]
    return sum(acc) / len(acc), (sum(bersih) / len(bersih) if bersih else None), p


def main() -> None:
    t0 = time.perf_counter()
    items, para = soal_dan_parafrase()
    train = [" ".join(s) for s in corpus(20000, 1)]
    print(f"korpus: {len(train)} kalimat, {sum(len(l.split()) + 1 for l in train)} token (termasuk </s>)")
    print("contoh soal:", items[0], "|", items[1], "|", items[2], "|", items[18])
    print("contoh parafrase:", para[0], "|", para[1], "|", para[2], "|", para[18])
    print("canary kursus:", CANARY)
    print("ada '?' di korpus?", any("?" in l for l in train))

    print("\nTanpa bocoran (aturan >= 1 n-gram):")
    for n in (3, 4, 5, 6, 8, 13):
        d = deteksi(items, train, n)
        print(f"  n = {n:2d}: {len(d):2d}/24 → {d}")
    status = ["persis"] * 6 + ["parafrase"] * 6 + ["bersih"] * 12
    bocor = train + items[:6] + para[6:12]
    print("\nPreset bocoran (0–5 persis, 6–11 parafrase), aturan >= 1 n-gram:")
    for n in (3, 4, 5, 6, 8, 13):
        d = deteksi(items, bocor, n)
        print(f"  n = {n:2d}: {len(d):2d}/24 → {d}")
    print("\nPreset bocoran, aturan cakupan >= τ:")
    for n in (3, 4, 5, 8):
        for tau in (0.5, 0.8):
            d = deteksi(items, bocor, n, tau)
            print(f"  n = {n:2d}, τ = {tau}: {len(d):2d}/24 → {d}")
    S8 = grams(bocor, 8)
    print("\nCakupan per soal (n = 4, preset):", [round(cakupan(it, bocor, grams(bocor, 4), 4), 3) for it in items])
    print("Cakupan soal 7 dan 13 (n = 5):", [round(cakupan(items[i], bocor, grams(bocor, 5), 5), 3) for i in (7, 13)])
    tampak, bersih, jujur = skor(status, deteksi(items, bocor, 8))
    print(f"\nSkor (p = 0,40, q = 0,85, n = 8): tampak {tampak:.4f} | bersih (buang yang terdeteksi) {bersih:.4f} | jujur {jujur:.2f}")
    tampak3, bersih3, _ = skor(status, deteksi(items, bocor, 3))
    print(f"Skor n = 3: tampak {tampak3:.4f} | bersih {bersih3:.4f} (hanya {24 - len(deteksi(items, bocor, 3))} soal tersisa)")
    print(f"\nwaktu {time.perf_counter() - t0:.2f} s")


if __name__ == "__main__":
    main()
