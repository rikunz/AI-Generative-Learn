"""world_model_tabular.py — world model tabular di dunia kotak 6×6 (modul M37, acuan Lab 37.1).

[dijalankan] Python 3.12, pustaka standar + RNG kursus (project/llm_mini/rng.py, mulberry32) supaya urutan acak
identik dengan lab di browser (SIM.rng). Tidak ada jaringan saraf dan tidak ada training: "model" hanyalah tabel
hitungan transisi (s, a) -> s' yang dibangun dari pengamatan, lalu dipakai merencanakan dengan BFS.

Jalankan dari folder modul:
  ..\\..\\.work\\venv\\Scripts\\python.exe code\\world_model_tabular.py
"""
from __future__ import annotations

import sys
from collections import deque
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "project"))
from llm_mini.rng import Rng  # noqa: E402  (replika mulberry32 = SIM.rng di browser)

MAP = ["....#G",
       ".#....",
       ".#.A#.",
       "..IA..",
       ".#IA#.",
       "S..A.."]                        # baris y=0 di atas; '#' dinding, 'I' es, 'A' angin
H_, W_ = len(MAP), len(MAP[0])
ACT = [(0, -1), (1, 0), (0, 1), (-1, 0)]   # 0 atas, 1 kanan, 2 bawah, 3 kiri
NAMA = "^>v<"
START, GOAL = (0, 5), (5, 0)


def cell(x: int, y: int) -> str:
    return MAP[y][x]


def bebas(x: int, y: int) -> bool:
    return 0 <= x < W_ and 0 <= y < H_ and cell(x, y) != "#"


FREE = [(x, y) for y in range(H_) for x in range(W_) if bebas(x, y) and (x, y) != GOAL]   # urut baris, lalu kolom


def real_step(s, a):
    """Dinamika dunia sebenarnya (disembunyikan dari model)."""
    if s == GOAL:
        return s                                       # G menyerap
    x, y = s
    dx, dy = ACT[a]
    moved = False
    if bebas(x + dx, y + dy):
        x, y, moved = x + dx, y + dy, True
    if moved and cell(x, y) == "I" and bebas(x + dx, y + dy):
        x, y = x + dx, y + dy                          # es: tergelincir satu kotak lagi
    if (x, y) != GOAL and cell(x, y) == "A" and bebas(x, y - 1):
        y -= 1                                         # angin: terdorong naik satu kotak
    return (x, y)


def naive_step(s, a):
    """Prior "fisika naif": tahu dinding, tidak tahu es dan angin."""
    if s == GOAL:
        return s
    x, y = s
    dx, dy = ACT[a]
    return (x + dx, y + dy) if bebas(x + dx, y + dy) else (x, y)


def collect(n: int, seed: int, slip: float = 0.0):
    """n transisi acak. Selalu 4 tarikan RNG per sampel (s, a, u, v) agar urutannya sama dengan JavaScript.
    slip: dengan peluang slip, aksi yang terjadi diganti salah satu aksi tegak lurus (derau data)."""
    r = Rng(seed)
    data = []
    for _ in range(n):
        s = FREE[r.int(0, len(FREE) - 1)]
        a = r.int(0, 3)
        u, v = r.uniform(), r.uniform()
        a_real = (((a + 1) % 4) if v < 0.5 else ((a + 3) % 4)) if u < slip else a
        data.append((s, a, real_step(s, a_real)))
    return data


class TabularModel:
    """World model tabular: hitung transisi, tanpa jaringan saraf."""

    def __init__(self, data):
        self.c: dict = {}
        for s, a, s2 in data:
            d = self.c.setdefault((s, a), {})
            d[s2] = d.get(s2, 0) + 1

    def predict(self, s, a):
        """argmax hitungan; seri -> tuple (x, y) terkecil; pasangan belum teramati -> prior naif."""
        if s == GOAL:
            return s
        d = self.c.get((s, a))
        if not d:
            return naive_step(s, a)
        best = max(d.values())
        return min(k for k, v in d.items() if v == best)

    def coverage(self) -> int:
        return sum(1 for s in FREE for a in range(4) if (s, a) in self.c)

    def accuracy(self) -> int:
        """Jumlah dari 116 pasangan (s, a) yang diprediksi sama dengan dinamika nyata deterministik."""
        return sum(1 for s in FREE for a in range(4) if self.predict(s, a) == real_step(s, a))


def bfs_plan(model, start):
    """Rencana terpendek DI DALAM model (BFS, ekspansi aksi 0..3). None bila G tidak terjangkau di model."""
    prev = {start: None}
    q = deque([start])
    while q:
        s = q.popleft()
        if s == GOAL:
            break
        for a in range(4):
            s2 = model.predict(s, a)
            if s2 not in prev:
                prev[s2] = (s, a)
                q.append(s2)
    if GOAL not in prev:
        return None
    plan, s = [], GOAL
    while prev[s] is not None:
        s, a = prev[s]
        plan.append(a)
    return plan[::-1]


def rollout(stepfn, s, plan):
    traj = [s]
    for a in plan:
        s = stepfn(s, a)
        traj.append(s)
    return traj


def manhattan(p, q) -> int:
    return abs(p[0] - q[0]) + abs(p[1] - q[1])


def error_curve(model, K: int = 12, M: int = 300, seed: int = 2024):
    """Galat Manhattan rata-rata antara rollout model dan rollout nyata setelah k = 1..K langkah (M urutan acak)."""
    r = Rng(seed)
    tot = [0.0] * (K + 1)
    for _ in range(M):
        s0 = FREE[r.int(0, len(FREE) - 1)]
        seq = [r.int(0, 3) for _ in range(K)]
        pm = pr = s0
        for k, a in enumerate(seq, 1):
            pm, pr = model.predict(pm, a), real_step(pr, a)
            tot[k] += manhattan(pm, pr)
    return [round(t / M, 4) for t in tot[1:]]


def mpc(model, start, max_steps: int = 30):
    """Kendali loop tertutup: rencanakan ulang dari keadaan NYATA, jalankan aksi pertama saja, ulangi."""
    s, path = start, [start]
    for _ in range(max_steps):
        if s == GOAL:
            break
        plan = bfs_plan(model, s)
        if not plan:
            break
        s = real_step(s, plan[0])
        path.append(s)
    return path


def main() -> None:
    print("FREE cells:", len(FREE), "pasangan (s,a):", 4 * len(FREE), "START", START, "GOAL", GOAL)
    print("lima sampel pertama seed 7:", collect(5, 7))
    for n in [0, 10, 25, 50, 100, 200, 400]:
        m = TabularModel(collect(n, seed=7))
        plan = bfs_plan(m, START)
        pred = rollout(m.predict, START, plan)
        real = rollout(real_step, START, plan)
        div = next((k for k, (p, q) in enumerate(zip(pred, real)) if p != q), None)
        mp = mpc(m, START)
        print(f"n={n:3d} teramati={m.coverage():3d}/116 benar={m.accuracy():3d}/116 "
              f"rencana={''.join(NAMA[a] for a in plan):<10s} pred_end={pred[-1]} real_end={real[-1]} "
              f"div_step={div} mpc_steps={len(mp) - 1} mpc_end={mp[-1]}")
        print("      kurva galat k=1..12:", error_curve(m))
    m0 = TabularModel([])
    plan0 = bfs_plan(m0, START)
    print("lintasan nyata n=0 :", rollout(real_step, START, plan0))
    print("lintasan model n=0 :", rollout(m0.predict, START, plan0))
    for n in [50, 200]:
        ms = TabularModel(collect(n, seed=7, slip=0.2))
        ps = bfs_plan(ms, START)
        print(f"slip 0.2 n={n}: benar={ms.accuracy()}/116 rencana={''.join(NAMA[a] for a in ps)}")


if __name__ == "__main__":
    main()
