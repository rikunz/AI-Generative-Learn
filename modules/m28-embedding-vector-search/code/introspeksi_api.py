"""Introspeksi API embedding dan indeks vektor yang dipakai M28. [introspeksi]

Hanya impor, signature, dan atribut default yang dicek; tidak ada model yang dimuat.
Jalankan dari folder modul:  python code/introspeksi_api.py
"""
import importlib.metadata as md
import inspect
import sys

sys.stdout.reconfigure(encoding="utf-8")

for paket in ["sentence-transformers", "transformers", "torch", "faiss-cpu", "bm25s", "numpy"]:
    print(f"{paket:22s} {md.version(paket)}")

from sentence_transformers import SentenceTransformer, SentenceTransformerTrainer  # noqa: E402
from sentence_transformers.sentence_transformer import losses  # noqa: E402

print("\n# sentence-transformers")
print("SentenceTransformer", inspect.signature(SentenceTransformer.__init__))
for nama in ["encode", "encode_query", "encode_document", "similarity"]:
    print(f"SentenceTransformer.{nama}", inspect.signature(getattr(SentenceTransformer, nama)))
print("kelas asli:", SentenceTransformer.__module__ + "." + SentenceTransformer.__qualname__)
print("MultipleNegativesRankingLoss", inspect.signature(losses.MultipleNegativesRankingLoss.__init__))
print("MatryoshkaLoss", inspect.signature(losses.MatryoshkaLoss.__init__))
print("SentenceTransformerTrainer", inspect.signature(SentenceTransformerTrainer.__init__))

import faiss  # noqa: E402

print("\n# faiss (SWIG: signature dibaca dari objek yang dibangun)")
d = 64
flat = faiss.IndexFlatIP(d)
print("IndexFlatIP: d =", flat.d, "metric_type =", flat.metric_type, "(METRIC_INNER_PRODUCT =", faiss.METRIC_INNER_PRODUCT, ")")
h = faiss.IndexHNSWFlat(d, 32)
print("IndexHNSWFlat(d, 32): efConstruction =", h.hnsw.efConstruction, "efSearch =", h.hnsw.efSearch,
      "metric_type =", h.metric_type, "(METRIC_L2 =", faiss.METRIC_L2, ")")
ivf = faiss.IndexIVFPQ(faiss.IndexFlatIP(d), d, 16, 8, 8, faiss.METRIC_INNER_PRODUCT)
print("IndexIVFPQ(q, d, nlist=16, M=8, nbits=8, IP): nprobe =", ivf.nprobe, "code_size =", ivf.code_size,
      "by_residual =", ivf.by_residual, "is_trained =", ivf.is_trained)
print("Index.search", inspect.signature(faiss.Index.search))

import bm25s  # noqa: E402

print("\n# bm25s")
print("BM25", inspect.signature(bm25s.BM25.__init__))
for nama in ["index", "retrieve", "get_scores"]:
    print(f"BM25.{nama}", inspect.signature(getattr(bm25s.BM25, nama)))
print("tokenize", inspect.signature(bm25s.tokenize))
