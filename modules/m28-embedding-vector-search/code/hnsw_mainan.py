"""HNSW dari nol untuk ratusan titik 3D, dibandingkan dengan brute force dan faiss. [dijalankan]

Algoritma 1, 2, 4, 5 paper Malkov & Yashunin (arXiv 1603.09320); seleksi tetangga heuristik = Alg. 4 tanpa
extendCandidates/keepPruned. Jarak = Euclid kuadrat. RNG mulberry32 (llm_mini.rng) identik dengan VEC.rng di browser,
jadi angka di sini sama dengan Lab 28.4 dan VEC.hnsw. Jalankan dari folder modul:  python code/hnsw_mainan.py
"""
import heapq
import math
import os
import sys
import time

sys.stdout.reconfigure(encoding="utf-8")
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "project"))
from llm_mini.rng import Rng  # noqa: E402


def d2(a, b):
    return (a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2


class HNSW:
    def __init__(self, M=4, ef_construction=32, seed=7, seleksi="heuristik"):
        self.M, self.M0, self.efc, self.seleksi = M, 2 * M, ef_construction, seleksi   # lapis 0 memakai 2M
        self.mL = 1.0 / math.log(M)
        self.rng = Rng(seed)
        self.X, self.level, self.nb = [], [], []          # nb[i][lc] = tetangga simpul i di lapis lc
        self.ep, self.L, self.visited = None, -1, 0

    def search_layer(self, q, eps, ef, lc, trace=None):
        """Beam search di satu lapis (Alg. 2): C = kandidat (min-heap), W = hasil terbaik (max-heap, ukuran <= ef)."""
        vis = set(eps)
        C = [(d2(q, self.X[e]), e) for e in eps]
        W = [(-dd, -e) for dd, e in C]
        heapq.heapify(C); heapq.heapify(W)
        while C:
            dc, c = heapq.heappop(C)
            if trace is not None:
                trace.append(c)
            if dc > -W[0][0]:                              # kandidat terdekat lebih jauh dari hasil terjauh: berhenti
                break
            for e in self.nb[c][lc]:
                if e in vis:
                    continue
                vis.add(e)
                de = d2(q, self.X[e])
                if len(W) < ef or de < -W[0][0]:
                    heapq.heappush(C, (de, e)); heapq.heappush(W, (-de, -e))
                    if len(W) > ef:
                        heapq.heappop(W)
        self.visited += len(vis)
        return sorted((-nd, -ne) for nd, ne in W)          # (jarak, id) naik

    def select(self, base, cand, m):
        """Pilih m tetangga dari kandidat (jarak ke base, id) yang urut naik."""
        if self.seleksi == "sederhana":
            return [e for _, e in cand[:m]]
        out = []                                           # heuristik: terima e bila e lebih dekat ke base daripada ke semua yang terpilih
        for de, e in cand:
            if len(out) >= m:
                break
            if all(d2(self.X[e], self.X[r]) >= de for r in out):
                out.append(e)
        return out

    def insert(self, x):
        i = len(self.X); self.X.append(x)
        u = self.rng.uniform()
        l = int(math.floor(-math.log(1.0 - u) * self.mL))   # P(l >= k) = M^-k
        self.level.append(l); self.nb.append([[] for _ in range(l + 1)])
        if self.ep is None:
            self.ep, self.L = i, l
            return
        self.visited = 0
        ep = [self.ep]
        for lc in range(self.L, l, -1):                    # lapis di atas l: turun rakus dengan ef = 1
            ep = [self.search_layer(x, ep, 1, lc)[0][1]]
        for lc in range(min(self.L, l), -1, -1):
            W = self.search_layer(x, ep, self.efc, lc)
            self.nb[i][lc] = self.select(x, W, self.M)
            mmax = self.M0 if lc == 0 else self.M
            for e in self.nb[i][lc]:                       # sambungan dua arah + pangkas bila melebihi mmax
                self.nb[e][lc].append(i)
                if len(self.nb[e][lc]) > mmax:
                    xe = self.X[e]
                    self.nb[e][lc] = self.select(xe, sorted((d2(xe, self.X[t]), t) for t in self.nb[e][lc]), mmax)
            ep = [e for _, e in W]
        if l > self.L:
            self.ep, self.L = i, l

    def knn(self, q, k, ef, trace=None):
        """Alg. 5: turun rakus sampai lapis 1, lalu beam max(ef, k) di lapis 0. -> (k id terdekat, simpul dikunjungi)."""
        self.visited = 0
        ep = [self.ep]
        for lc in range(self.L, 0, -1):
            t = []; W = self.search_layer(q, ep, 1, lc, t); ep = [W[0][1]]
            if trace is not None:
                trace.append((lc, t))
        t = []; W = self.search_layer(q, ep, max(ef, k), 0, t)
        if trace is not None:
            trace.append((0, t))
        return [e for _, e in W[:k]], self.visited


def data3d(N=300, nq=20, seed=2028, ncl=6):
    """6 pusat ~ 3·N(0,1); titik ke-i = pusat (i mod 6) + 0,8·N(0,1); lalu nq query dengan sebaran 1,0 (urutan RNG dikunci)."""
    r = Rng(seed)
    cen = [(3 * r.normal(), 3 * r.normal(), 3 * r.normal()) for _ in range(ncl)]
    X = [tuple(c + 0.8 * r.normal() for c in cen[i % ncl]) for i in range(N)]
    Q = [tuple(c + 1.0 * r.normal() for c in cen[j % ncl]) for j in range(nq)]
    return X, Q


def brute(X, q, k):
    return [i for _, i in sorted((d2(q, x), i) for i, x in enumerate(X))[:k]]


X, Q = data3d()
h = HNSW(M=4, ef_construction=32, seed=7)
for x in X:
    h.insert(x)
hist = {}
for l in h.level:
    hist[l] = hist.get(l, 0) + 1
print("titik 0:", [round(v, 6) for v in X[0]], "| query 0:", [round(v, 6) for v in Q[0]])
print("lapis 10 titik pertama:", h.level[:10], "| histogram lapis:", dict(sorted(hist.items())), "| entry", h.ep, "L =", h.L)
print("tetangga lapis 0 titik 0:", h.nb[0][0])
tr = []
ids, vis = h.knn(Q[0], 5, 16, tr)
print("query 0, ef 16: top-5", ids, "dikunjungi", vis, "| brute force", brute(X, Q[0], 5))
for lc, t in tr:
    print(f"  jejak lapis {lc}: {t[:12]}")
for sel in ("heuristik", "sederhana"):
    hh = HNSW(M=4, ef_construction=32, seed=7, seleksi=sel)
    for x in X:
        hh.insert(x)
    rec = vis = 0
    for q in Q:
        got, v = hh.knn(q, 5, 16); rec += len(set(got) & set(brute(X, q, 5))) / 5; vis += v
    print(f"20 query, M 4, ef 16, seleksi {sel:9s}: recall@5 {rec / len(Q):.2f}, dikunjungi rata-rata {vis / len(Q):.1f}")
for N in (300, 1000, 3000):
    Xn, Qn = data3d(N=N, nq=50)
    t0 = time.time(); hh = HNSW(M=8, ef_construction=32, seed=7)
    for x in Xn:
        hh.insert(x)
    tb = time.time() - t0
    rec = vis = 0
    for q in Qn:
        got, v = hh.knn(q, 10, 16); rec += len(set(got) & set(brute(Xn, q, 10))) / 10; vis += v
    print(f"N {N:5d} (M 8, efC 32, ef 16, k 10): recall@10 {rec / 50:.3f}, dikunjungi {vis / 50:.1f} = {vis / 50 / N:.1%} dari N, L = {hh.L}, bangun {tb:.1f} s")

import faiss  # noqa: E402
import numpy as np  # noqa: E402

xb, xq = np.array(X, dtype=np.float32), np.array(Q, dtype=np.float32)
gt = [brute(X, q, 5) for q in Q]
for M in (4, 16):
    ix = faiss.IndexHNSWFlat(3, M); ix.hnsw.efConstruction = 32; ix.add(xb)
    for ef in (1, 16):
        ix.hnsw.efSearch = ef
        _, I = ix.search(xq, 5)
        rec = np.mean([len(set(I[i]) & set(gt[i])) / 5 for i in range(len(Q))])
        print(f"faiss IndexHNSWFlat M {M}, efSearch {ef}: recall@5 {rec:.2f}")
