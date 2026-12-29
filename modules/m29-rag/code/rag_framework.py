# -*- coding: utf-8 -*-
"""[introspeksi] + [smoke] RAG dengan satu framework yang aktif: llama-index-core 0.14.26, tanpa jaringan.

- Introspeksi: versi paket, signature, dan default chunking (Settings.chunk_size / chunk_overlap).
- Jebakan Bahasa Indonesia: pemecah kalimat sekunder memotong "08.00" bila kalimat melebihi jatah chunk (R29 §2.3).
- Smoke: indeks korpus Arunika dengan MockEmbedding/MockLLM. Embedding tiruan memberi vektor konstan, jadi skor semua
  node sama dan urutan hasil TIDAK bermakna; yang diuji hanya bahwa pipeline berjalan dan mengembalikan node sumber.
  Untuk pemakaian sungguhan, ganti dua baris Settings (lihat komentar) dengan embedding dan LLM nyata.

Jalankan dari folder modul:  ../../.work/venv/Scripts/python.exe code/rag_framework.py   (±5-20 detik)
"""
from __future__ import annotations

import importlib.metadata as md
import inspect
import json
from pathlib import Path

from llama_index.core import Document, MockEmbedding, Settings, VectorStoreIndex
from llama_index.core.llms import MockLLM
from llama_index.core.node_parser import SentenceSplitter, TokenTextSplitter

ROOT = Path(__file__).resolve().parents[3]

# ---- 1. introspeksi ----
print("llama-index-core", md.version("llama-index-core"))
print("SentenceSplitter", inspect.signature(SentenceSplitter.__init__))
print("TokenTextSplitter", inspect.signature(TokenTextSplitter.__init__))
print("Settings default:", Settings.chunk_size, Settings.chunk_overlap)

# ---- 2. jebakan titik pada jam/ribuan Indonesia ----
kalimat = "Perpustakaan buka pukul 08.00 sampai 20.00 setiap Senin sampai Jumat."
for cs in (32, 24, 16):
    print(f"chunk_size={cs}:", SentenceSplitter(chunk_size=cs, chunk_overlap=min(8, cs // 2)).split_text(kalimat))

# ---- 3. smoke: indeks + retriever + query engine dengan model tiruan ----
Settings.embed_model = MockEmbedding(embed_dim=8)   # ganti: HuggingFaceEmbedding(...) atau embedding API sungguhan
Settings.llm = MockLLM(max_tokens=16)              # ganti: LLM sungguhan (paket integrasi vendor)
S = json.loads((ROOT / "research" / "data" / "R29-rag.json").read_text(encoding="utf-8"))
docs = [Document(text=d["teks"], metadata={"judul": d["judul"], "tanggal": d["tanggal"]}) for d in S["korpus_arunika"]["dokumen"]]
nodes = SentenceSplitter(chunk_size=256, chunk_overlap=32).get_nodes_from_documents(docs)
index = VectorStoreIndex(nodes)
hasil = index.as_retriever(similarity_top_k=3).retrieve("Jam berapa perpustakaan buka pada hari Sabtu?")
jawab = index.as_query_engine(similarity_top_k=3).query("Jam berapa perpustakaan buka pada hari Sabtu?")
print("node:", len(nodes), "· hasil retriever:", len(hasil), "· skor:", sorted({round(h.score, 4) for h in hasil}))
print("query engine:", type(jawab).__name__, "· node sumber:", len(jawab.source_nodes), "· teks MockLLM:", repr(str(jawab)[:40]))
assert len(hasil) == 3 and len(jawab.source_nodes) == 3
print("smoke OK")
