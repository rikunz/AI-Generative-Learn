r"""Uji project/llm_mini/retrieval.py (milik M28).  [dijalankan] — CPU, < 5 detik, tanpa torch.

Pembungkus pytest untuk modules/m28-embedding-vector-search/code/uji_retrieval.py. Skrip itu tetap sumber kebenaran;
berkas ini memuat kelima fungsi test_* darinya agar ikut `pytest project/tests`. Ditambahkan orchestrator 26 Des 2026
(OWNERSHIP tidak memberi M28 berkas tes proyek).

Yang diuji (lihat skrip): tokenize() sama dengan bm25s, skor BM25 tiga dokumen terhadap vektor uji R28, rrf() dan
rrf_scores(), cosine_search(), evaluate() pada contoh tangan, dan metrik global korpus-mini-id (MRR@10, nDCG@10,
recall@5 untuk BM25, dense int8, dan RRF k = 60) dengan toleransi 5e-5.
"""
import importlib.util
from pathlib import Path

import pytest

SKRIP = Path(__file__).resolve().parents[2] / "modules" / "m28-embedding-vector-search" / "code" / "uji_retrieval.py"

if not SKRIP.exists():
    pytest.skip(f"skrip uji M28 tidak ditemukan: {SKRIP}", allow_module_level=True)

_spec = importlib.util.spec_from_file_location("uji_retrieval_m28", SKRIP)
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)
globals().update({nama: fn for nama, fn in vars(_mod).items() if nama.startswith("test_")})
