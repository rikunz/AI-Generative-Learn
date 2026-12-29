r"""BM25 dari nol, pencarian cosine eksak, RRF, dan metrik retrieval.

Pemilik: M28 Embedding & vector search · rancangan: research/R28-embedding-vector-search.md §2.9, §4.3, §11.
Antarmuka stub orchestrator (Fase 0B, 24 Des 2026) dipertahankan persis karena dipakai M29 (rag.py) dan M46:
``tokenize``, ``BM25(docs, k1, b).scores / .search``, ``cosine_search``, ``rrf``. Tambahan M28: ``rrf_scores``
(RRF beserta skornya) dan ``evaluate`` (recall@k, MRR@10, nDCG@10, hit@5).

Tingkat verifikasi: [dijalankan] — modules/m28-embedding-vector-search/code/retrieval_korpus.py (korpus mini Arunika:
selisih skor dengan bm25s 0.3.17 < 1e-6, metrik = R28 §7.6) dan code/uji_retrieval.py (uji pytest < 5 detik).
Dependensi: pustaka standar + numpy (FOUNDATION-SPEC §3.4).

BM25 varian Lucene persis bm25s 0.3.17 (``method='lucene'``):
    skor(D, Q) = Σ_{t ∈ Q} idf(t) · f(t, D) / (f(t, D) + k1 · (1 − b + b · |D| / avgdl))
    idf(t)     = ln(1 + (N − df(t) + 0,5) / (df(t) + 0,5))
tanpa faktor (k1 + 1) seperti rumus Robertson klasik (peringkat sama, skor 0,4× pada k1 = 1,5); k1 = 1,5, b = 0,75;
token query yang berulang dihitung berulang (seperti bm25s). Tokenizer sama dengan lab JS (``TXT.words``) dan dengan
default bm25s: huruf kecil, deret huruf/angka/garis bawah minimal 2 karakter, regex ``(?u)\b\w\w+\b``, TANPA stopword.
Akibatnya token satu karakter dibuang: "F-2.01" menjadi ["01"].
"""
from __future__ import annotations

import math
import re
from typing import Hashable, Iterable, Sequence

import numpy as np

_TOKEN = re.compile(r"(?u)\b\w\w+\b")   # sama dengan token_pattern default bm25s.tokenize


def tokenize(text: str) -> list[str]:
    """Huruf kecil lalu ambil deret \\w minimal 2 karakter. 'Perda Nomor 5 Tahun 2023' -> ['perda', 'nomor', 'tahun', '2023']."""
    return _TOKEN.findall(text.lower())


class BM25:
    """BM25 Lucene dari nol. ``docs`` = daftar teks mentah; tokenisasi memakai :func:`tokenize`."""

    def __init__(self, docs: list[str], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = float(k1), float(b)
        self.docs = [tokenize(d) for d in docs]
        self.N = len(self.docs)
        self.avgdl = sum(len(d) for d in self.docs) / max(self.N, 1)
        self.tf: list[dict[str, int]] = []      # frekuensi kata per dokumen
        self.df: dict[str, int] = {}            # banyak dokumen yang memuat kata
        for d in self.docs:
            c: dict[str, int] = {}
            for w in d:
                c[w] = c.get(w, 0) + 1
            self.tf.append(c)
            for w in c:
                self.df[w] = self.df.get(w, 0) + 1

    def idf(self, w: str) -> float:
        """ln(1 + (N − df + 0,5)/(df + 0,5)); 0 untuk kata yang tidak ada di korpus."""
        n = self.df.get(w, 0)
        return math.log(1.0 + (self.N - n + 0.5) / (n + 0.5)) if n else 0.0

    def scores(self, query: str) -> list[float]:
        """Skor BM25 query terhadap setiap dokumen, urutan sama dengan ``docs``."""
        q = tokenize(query)
        out = []
        for d, c in zip(self.docs, self.tf):
            norm = self.k1 * (1.0 - self.b + self.b * len(d) / self.avgdl)   # normalisasi panjang dokumen
            s = 0.0
            for w in q:                                                      # token berulang dihitung berulang
                f = c.get(w, 0)
                if f:
                    s += self.idf(w) * f / (f + norm)
            out.append(s)
        return out

    def search(self, query: str, k: int = 10) -> list[tuple[int, float]]:
        """k dokumen teratas sebagai (indeks, skor), urut skor turun (seri -> indeks kecil).

        Hanya dokumen berskor > 0 yang dikembalikan: dokumen tanpa satu pun token query tidak punya peringkat
        (aturan daftar BM25 untuk RRF di R28 §7.6), jadi hasil bisa lebih pendek dari k.
        """
        sc = self.scores(query)
        order = sorted(range(self.N), key=lambda i: (-sc[i], i))
        return [(i, sc[i]) for i in order[:k] if sc[i] > 0.0]


def cosine_search(Q: np.ndarray, X: np.ndarray, k: int = 10) -> tuple[np.ndarray, np.ndarray]:
    """Q (nq, d), X (n, d) → (indeks (nq, k), skor (nq, k)); seri → indeks kecil (argsort stabil).

    Baris Q dan X dinormalisasi L2 di dalam, jadi skor = cosine. Q satu dimensi (d,) diperlakukan sebagai (1, d).
    """
    Q = np.atleast_2d(np.asarray(Q, dtype=np.float64))
    X = np.asarray(X, dtype=np.float64)
    Qn = Q / np.maximum(np.linalg.norm(Q, axis=1, keepdims=True), 1e-12)
    Xn = X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)
    S = Qn @ Xn.T
    k = min(int(k), X.shape[0])
    idx = np.argsort(-S, axis=1, kind="stable")[:, :k]
    return idx, np.take_along_axis(S, idx, axis=1)


def rrf_scores(rank_lists: Iterable[Sequence[Hashable]], k: int = 60) -> list[tuple[Hashable, float]]:
    """RRF beserta skornya: [(id, Σ 1/(k + peringkat)), …], urut skor turun; seri → id terkecil."""
    sc: dict = {}
    for lst in rank_lists:
        for r, d in enumerate(lst):              # peringkat mulai 1
            sc[d] = sc.get(d, 0.0) + 1.0 / (k + r + 1)
    return sorted(sc.items(), key=lambda t: (-t[1], t[0]))


def rrf(rank_lists: list[list], k: int = 60) -> list:
    """Reciprocal Rank Fusion: skor Σ 1/(k + peringkat), peringkat mulai 1; seri → id terkecil.

    Mengembalikan daftar id terurut (tanpa skor; pakai :func:`rrf_scores` bila skornya dibutuhkan).
    Contoh R28: rrf([['d3','d1','d2'], ['d1','d4','d3']]) → ['d1', 'd3', 'd4', 'd2'].
    """
    return [d for d, _ in rrf_scores(rank_lists, k)]


def evaluate(rank_lists: Sequence[Sequence[Hashable]], relevan: Sequence[Iterable[Hashable]],
             ks: Sequence[int] = (1, 5, 10)) -> dict[str, float]:
    """Metrik retrieval rata-rata atas query yang punya dokumen relevan (query tanpa relevan dilewati).

    rank_lists[i] = daftar hasil terurut untuk query i; relevan[i] = id dokumen relevannya (relevansi biner).
    recall@k = |R ∩ top-k| / |R|; hit@5 = 1 bila ada relevan di top-5; MRR@10 = 1/peringkat relevan pertama
    (0 bila tidak ada di top-10); nDCG@10 = DCG/IDCG dengan DCG = Σ rel_i / log2(i + 1).
    """
    acc: dict[str, list[float]] = {f"recall@{k}": [] for k in ks}
    acc.update({"hit@5": [], "mrr@10": [], "ndcg@10": []})
    for lst, rel in zip(rank_lists, relevan):
        R = set(rel)
        if not R:
            continue
        lst = list(lst)
        for k in ks:
            acc[f"recall@{k}"].append(len(R & set(lst[:k])) / len(R))
        acc["hit@5"].append(1.0 if R & set(lst[:5]) else 0.0)
        acc["mrr@10"].append(next((1.0 / (i + 1) for i, d in enumerate(lst[:10]) if d in R), 0.0))
        dcg = sum(1.0 / math.log2(i + 2) for i, d in enumerate(lst[:10]) if d in R)
        idcg = sum(1.0 / math.log2(i + 2) for i in range(min(len(R), 10)))
        acc["ndcg@10"].append(dcg / idcg)
    return {name: float(np.mean(v)) if v else float("nan") for name, v in acc.items()}
