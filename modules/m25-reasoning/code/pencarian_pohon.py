"""M25 · pencarian_pohon.py — Game of 24 dengan penilai eksak: satu jalur (CoT), k jalur, beam, dan DFS.

[dijalankan] Python 3.12, pustaka standar, < 5 detik. Non-neural dan deterministik (seed tetap).

Teka-teki (dipakai Tree of Thoughts, Yao dkk. 2023): empat bilangan; tiap langkah memilih dua bilangan dan satu
operasi, menggantinya dengan hasil; sesudah tiga langkah tersisa satu bilangan; benar bila = 24.
Aritmetika memakai fractions.Fraction supaya 8/(3 − 8/3) tepat 24, tanpa galat float.
"Model" di sini bukan LLM: kebijakan acak berparameter eps yang memilih langkah seragam dengan peluang eps,
dan selain itu seragam di antara langkah yang masih bisa mencapai 24.
"""
import random
from fractions import Fraction as Fr
from functools import lru_cache
from itertools import combinations

OPS = ["+", "a-b", "b-a", "*", "a/b", "b/a"]


def apply(op, a, b):
    if op == "+":
        return a + b
    if op == "a-b":
        return a - b
    if op == "b-a":
        return b - a
    if op == "*":
        return a * b
    if op == "a/b":
        return a / b if b != 0 else None
    return b / a if a != 0 else None


def moves(state):
    """state: tuple Fraction terurut naik. Urutan kanonik: pasangan (i < j) leksikografis, lalu OPS."""
    out = []
    for i, j in combinations(range(len(state)), 2):
        rest = [state[k] for k in range(len(state)) if k not in (i, j)]
        for op in OPS:
            v = apply(op, state[i], state[j])
            if v is not None:
                out.append(((i, j, op), tuple(sorted(rest + [v]))))
    return out


@lru_cache(maxsize=None)
def solvable(state):
    """Penilai eksak: masih adakah urutan langkah yang berakhir di 24?"""
    if len(state) == 1:
        return state[0] == 24
    return any(solvable(child) for _, child in moves(state))


@lru_cache(maxsize=None)
def p_cot(state, eps):
    """Peluang eksak satu jalur berhasil: Σ_langkah P(langkah) · p_cot(anak)."""
    if len(state) == 1:
        return 1.0 if state[0] == 24 else 0.0
    ms = moves(state)
    good = [ch for _, ch in ms if solvable(ch)]
    total = 0.0
    for _, ch in ms:
        if good:
            w = eps / len(ms) + ((1 - eps) / len(good) if solvable(ch) else 0.0)
        else:
            w = 1.0 / len(ms)
        total += w * p_cot(ch, eps)
    return total


def start(nums):
    return tuple(sorted(Fr(x) for x in nums))


def tree_stats(nums):
    """Ukuran pohon penuh per level, jumlah daun = 24, dan langkah pertama yang masih bisa menang."""
    level, sizes = [start(nums)], [1]
    for _ in range(3):
        level = [ch for st in level for _, ch in moves(st)]
        sizes.append(len(level))
    first = moves(start(nums))
    return {"simpul_per_level": sizes, "total": sum(sizes), "daun_solusi": sum(1 for st in level if st[0] == 24),
            "langkah_pertama_baik": sum(1 for _, ch in first if solvable(ch)), "langkah_pertama": len(first)}


def beam(nums, B, delta, rng):
    """Beam lebar B: evaluasi semua anak frontier; penilai = solvable dibalik dengan peluang delta;
    simpan B pertama (urutan kanonik) yang dinilai 'masih bisa'; daun dicek eksak (= 24)."""
    frontier, evaluated = [start(nums)], 0
    for level in (1, 2, 3):
        kids = [ch for st in frontier for _, ch in moves(st)]
        evaluated += len(kids)
        if level == 3:
            return any(ch[0] == 24 for ch in kids), evaluated
        judged = [ch for ch in kids if solvable(ch) != (delta > 0 and rng.random() < delta)]
        frontier = judged[:B]
        if not frontier:
            return False, evaluated
    return False, evaluated


def dfs(nums, prune):
    """DFS urutan kanonik sampai solusi pertama; prune=True memangkas anak yang dinilai buntu (penilai eksak)."""
    visited = evaluated = 0

    def rec(st):
        nonlocal visited, evaluated
        visited += 1
        if len(st) == 1:
            return st[0] == 24
        for _, ch in moves(st):
            evaluated += 1
            if prune and not solvable(ch):
                continue
            if rec(ch):
                return True
        return False
    return rec(start(nums)), visited, evaluated


if __name__ == "__main__":
    print("8/(3 - 8/3) =", Fr(8) / (3 - Fr(8, 3)))
    for nums in ([4, 9, 10, 13], [1, 1, 4, 6], [3, 3, 8, 8], [1, 2, 3, 4], [5, 5, 5, 1], [1, 1, 1, 1]):
        print(nums, tree_stats(nums))
    print("\nP_CoT (eksak)      eps=0,3   k=5       k=20      eps=0,6   eps=1")
    for nums in ([4, 9, 10, 13], [1, 1, 4, 6], [3, 3, 8, 8], [1, 2, 3, 4]):
        p3, p6, p1 = p_cot(start(nums), 0.3), p_cot(start(nums), 0.6), p_cot(start(nums), 1.0)
        print(f"{str(nums):17s} {p3:.6f}  {1 - (1 - p3) ** 5:.6f}  {1 - (1 - p3) ** 20:.6f}  {p6:.6f}  {p1:.6f}")
    print("\nDFS [4, 9, 10, 13] tanpa penilai (ok, simpul, anak dievaluasi):", dfs([4, 9, 10, 13], False))
    print("DFS [4, 9, 10, 13] + penilai eksak:", dfs([4, 9, 10, 13], True))
    rng = random.Random(0)
    for nums in ([4, 9, 10, 13], [1, 1, 4, 6], [1, 1, 1, 1]):
        print(f"beam {nums} delta=0: B=1 -> {beam(nums, 1, 0, rng)}, B=3 -> {beam(nums, 3, 0, rng)}")
    for delta in (0.1, 0.3):
        rng = random.Random(42)
        runs = [beam([4, 9, 10, 13], 3, delta, rng) for _ in range(2000)]
        print(f"beam [4, 9, 10, 13] B=3 delta={delta}: berhasil {sum(ok for ok, _ in runs) / 2000:.3f} "
              f"(2.000 run, seed 42), rata-rata evaluasi {sum(e for _, e in runs) / 2000:.1f}")
