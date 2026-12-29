r"""Uji project/llm_mini/quantize.py (milik M38).  [smoke] — CPU, ±5 detik, inferensi stories260K saja (tanpa training).

Pembungkus pytest untuk modules/m38-kuantisasi-distilasi/code/test_quantize.py. Skrip itu tetap sumber kebenaran;
berkas ini memuat fungsi test_* darinya (termasuk yang berparameter) dan menjalankan doctest di quantize.py agar ikut
`pytest project/tests`. Ditambahkan orchestrator 26 Des 2026 atas permintaan builder M38 (OWNERSHIP tidak memberi M38
berkas tes proyek).

Yang diuji (lihat skrip): angka contoh R38 §2.2 persis, galat <= s/2, pembulatan ke genap, per tensor vs per kanal,
ternary absmean, dekuantisasi, STE, dan pada stories260K: KL/PPL dekat acuan numpy R38, model asli tidak berubah,
weight tying tetap, embedding teratas pada pemindaian kepekaan 3 bit per tensor.
"""
import doctest
import importlib.util
from pathlib import Path

import pytest

from llm_mini import quantize

SKRIP = Path(__file__).resolve().parents[2] / "modules" / "m38-kuantisasi-distilasi" / "code" / "test_quantize.py"

if not SKRIP.exists():
    pytest.skip(f"skrip uji M38 tidak ditemukan: {SKRIP}", allow_module_level=True)

_spec = importlib.util.spec_from_file_location("uji_quantize_m38", SKRIP)
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)
# test_* beserta fixture yang dipakainya (ref_ids, scope module)
globals().update({nama: fn for nama, fn in vars(_mod).items() if nama.startswith("test_") or nama == "ref_ids"})


def test_doctest_quantize():
    hasil = doctest.testmod(quantize)
    assert hasil.failed == 0 and hasil.attempted >= 4
