"""N-gram karakter dan hashing FNV-1a ala fastText.  [dijalankan]

Replika Dictionary::hash dan computeSubwords (facebookresearch/fastText, src/dictionary.cc): kata diapit '<' dan '>',
semua n-gram karakter dengan minn ≤ n ≤ maxn diambil, lalu tiap n-gram dipetakan ke salah satu dari 2.000.000 bucket.
Vektor kata fastText = jumlah vektor n-gram + vektor kata itu sendiri. cc.id.300 memakai n = 5 saja; paper 2017 3–6.

Pemakaian (dari folder modul):
  python code/ngram_fasttext.py
  python code/ngram_fasttext.py --kata dibacakannya --minn 3 --maxn 6
"""
from __future__ import annotations

import argparse

BUCKET = 2_000_000


def fnv1a_ft(s: str) -> int:
    """FNV-1a 32-bit seperti kode fastText: tiap byte UTF-8 dicast ke int8_t dulu (byte ≥ 0x80 diperluas tandanya)."""
    h = 2166136261
    for byte in s.encode("utf8"):
        b = byte - 256 if byte >= 128 else byte
        h = ((h ^ (b & 0xFFFFFFFF)) * 16777619) & 0xFFFFFFFF
    return h


def subwords(word: str, minn: int, maxn: int) -> list[str]:
    """n-gram per karakter dari '<kata>'; n-gram panjang 1 di batas ('<' atau '>') tidak diambil."""
    w = "<" + word + ">"
    out = []
    for i in range(len(w)):
        for n in range(1, maxn + 1):
            if i + n > len(w):
                break
            if n >= minn and not (n == 1 and (i == 0 or i + n == len(w))):
                out.append(w[i:i + n])
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--kata", nargs="*", default=["membaca", "pembaca", "dibaca"])
    ap.add_argument("--minn", type=int, default=5)
    ap.add_argument("--maxn", type=int, default=5)
    a = ap.parse_args()
    print(f'fnv1a_ft("abc") = {fnv1a_ft("abc")}')
    sets = {}
    for w in a.kata:
        ng = subwords(w, a.minn, a.maxn)
        sets[w] = set(ng)
        print(f"{w:12s} n={a.minn}-{a.maxn}: " + "  ".join(f"{g}:{fnv1a_ft(g) % BUCKET}" for g in ng))
    if len(a.kata) >= 2:
        x, y = a.kata[0], a.kata[1]
        print(f"n-gram bersama {x!r} dan {y!r}: {sorted(sets[x] & sets[y])}")
    m36, p36 = set(subwords("membaca", 3, 6)), set(subwords("pembaca", 3, 6))
    print(f"dengan n = 3-6 (paper): membaca {len(m36)} n-gram, {len(m36 & p36)} juga dimiliki pembaca")
