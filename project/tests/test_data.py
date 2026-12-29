r"""Uji project/llm_mini/data.py (milik M15).  [dijalankan] — CPU, ±1 detik.

Pembungkus pytest untuk modules/m15-data-llm/code/uji_data.py. Skrip itu tetap sumber kebenaran; berkas ini hanya
menjalankannya dari folder proyek. Ditambahkan orchestrator 25 Des 2026 (OWNERSHIP tidak memberi M15 berkas tes proyek).

Yang diuji (lihat docstring skrip): shard Bahasa Mini dan sha256-nya terhadap vektor uji R15, verify() menunjuk shard
yang bitnya dibalik, lebar ID uint16/uint32, minhash_signature identik dengan datasketch (paritas dilewati bila
datasketch tidak terpasang), dan jebakan memmap di Windows.
"""
import importlib.util
from pathlib import Path

import pytest

SKRIP = Path(__file__).resolve().parents[2] / "modules" / "m15-data-llm" / "code" / "uji_data.py"


def test_data_pipeline():
    if not SKRIP.exists():
        pytest.skip(f"skrip uji M15 tidak ditemukan: {SKRIP}")
    spec = importlib.util.spec_from_file_location("uji_data", SKRIP)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.main() == 0  # main() mengembalikan 0 bila semua pemeriksaan lolos, 1 bila ada yang gagal
