"""Simulator compaction deterministik: fakta mana yang selamat dan berapa token input per giliran.

M27 · Prompting & Context Engineering · tingkat verifikasi [dijalankan] (Python 3.12, tanpa dependensi).
Kembar Python dari simulator di labs.js (lab-compaction). Data SINTETIS berlabel: percakapan 30 giliran
"asisten perjalanan Bu Sari" dengan 10 fakta bertanda. Semua aritmetika integer, jadi angka di halaman bisa
dicocokkan persis. Simulator memodelkan KAPASITAS ringkasan, bukan kualitasnya: ringkasan LLM nyata juga bisa salah.

Jalankan:  python code/compaction_sim.py
"""
from __future__ import annotations

T, S = 30, 600                               # 30 giliran; system prompt + definisi tool 600 token (tidak dipangkas)


def u(t): return 60 + (37 * t) % 90          # token pesan user giliran t
def a(t): return 180 + (53 * t) % 240        # token jawaban asisten
def r(t): return 900 if t % 4 == 0 else 0    # hasil tool tiap giliran ke-4
def turn_tokens(t): return u(t) + a(t) + r(t)


# (id, giliran muncul, teks, penting 1..3, ukuran token, giliran ditanya)
FACTS = [
    ("F1", 1, "Nama pengguna: Sari", 3, 8, 29), ("F2", 2, "Anggaran total Rp12 juta", 3, 10, 25),
    ("F3", 3, "Alergi kacang", 3, 6, 27), ("F4", 5, "Lebih suka kereta daripada pesawat", 2, 10, 22),
    ("F5", 7, "Berangkat 14 Februari", 3, 8, 28), ("F6", 9, "Hotel dekat Malioboro", 2, 8, 24),
    ("F7", 12, "Kode booking KA-7731", 2, 9, 30), ("F8", 15, "Tidak suka tempat ramai", 1, 8, 26),
    ("F9", 18, "Ingin mencoba gudeg", 1, 7, 23), ("F10", 20, "Dua anak ikut", 2, 6, 29),
]


def facts_of(t): return [f for f in FACTS if f[1] == t]


def simulate(strategy, L=4000, k=3, cap=40, sum_overhead=60, notes_overhead=30, min_imp_note=2):
    """penuh: tanpa compaction. potong: buang giliran tertua sampai riwayat <= L.
    ringkas: bila riwayat > L, semua kecuali k giliran terakhir diganti ringkasan berkapasitas cap token
             (fakta diurutkan penting turun, lalu giliran naik). catatan: simpan k giliran terakhir + berkas catatan
             berisi fakta dengan penting >= min_imp_note."""
    window, summary, notes, log, survived = [], [], [], [], {}
    for t in range(1, T + 1):
        extra = 0
        if strategy == "ringkas" and summary:
            extra = sum_overhead + sum(f[4] for f in summary)
        if strategy == "catatan" and notes:
            extra = notes_overhead + sum(f[4] for f in notes)
        log.append(S + extra + sum(turn_tokens(j) for j in window) + u(t))
        for f in FACTS:
            if f[5] == t:
                survived[f[0]] = (f[1] in window) or (f in summary) or (f in notes)
        window.append(t)
        if strategy == "catatan":
            notes += [f for f in facts_of(t) if f[3] >= min_imp_note]
            window = window[-k:]
        elif strategy == "potong":
            while sum(turn_tokens(j) for j in window) > L:
                window.pop(0)
        elif strategy == "ringkas" and sum(turn_tokens(j) for j in window) > L:
            old, window = window[:-k], window[-k:]
            cand = sorted(summary + [f for j in old for f in facts_of(j)], key=lambda f: (-f[3], f[1]))
            summary, used = [], 0
            for f in cand:
                if used + f[4] <= cap:
                    summary.append(f)
                    used += f[4]
            summary.sort(key=lambda f: f[1])
    return {"total": sum(log), "maks": max(log), "selamat": sum(survived.values()),
            "hilang": [fid for fid, ok in survived.items() if not ok], "input": log}


if __name__ == "__main__":
    print("u(1..5) =", [u(t) for t in range(1, 6)], " a(1..5) =", [a(t) for t in range(1, 6)])
    print("token giliran 1..8 =", [turn_tokens(t) for t in range(1, 9)], " total riwayat 30 giliran =",
          sum(turn_tokens(t) for t in range(1, T + 1)))
    runs = [("penuh", {}), ("potong", {}), ("ringkas", {}), ("catatan", {}),
            ("ringkas", {"cap": 80}), ("potong", {"L": 8000}), ("catatan", {"min_imp_note": 1}), ("ringkas", {"cap": 0})]
    for name, kw in runs:
        res = simulate(name, **kw)
        label = name + (" " + " ".join(f"{k_}={v}" for k_, v in kw.items()) if kw else "")
        print(f"{label:22s} total {res['total']:>7d}  maks {res['maks']:>6d}  selamat {res['selamat']:>2d}/10  hilang {res['hilang']}")
