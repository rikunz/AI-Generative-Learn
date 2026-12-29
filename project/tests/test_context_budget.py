r"""Uji project/llm_mini/context_budget.py (milik M27).  [dijalankan] — CPU, < 1 menit.

Pembungkus pytest untuk modules/m27-prompting-konteks/code/test_context_budget.py. Skrip itu tetap sumber kebenaran;
berkas ini memuat keempat fungsi test_* darinya dan menjalankan doctest di context_budget.py agar ikut
`pytest project/tests`. Ditambahkan orchestrator 26 Des 2026 (OWNERSHIP tidak memberi M27 berkas tes proyek).

Yang diuji (lihat skrip): budget() (komponen + cadangan = used, free, over), truncate_history() (batas, pesan pinned,
urutan), compact() (trigger, pinned + ringkasan + keep_last), chatml_overhead() lebih besar daripada angka praktis
4 token (tokenizer proyek M06 dilatih di tempat; o200k_base dari cache tiktoken bila ada), dan 5 doctest modul.
"""
import doctest
import importlib.util
from pathlib import Path

import pytest

from llm_mini import context_budget

SKRIP = Path(__file__).resolve().parents[2] / "modules" / "m27-prompting-konteks" / "code" / "test_context_budget.py"

if not SKRIP.exists():
    pytest.skip(f"skrip uji M27 tidak ditemukan: {SKRIP}", allow_module_level=True)

_spec = importlib.util.spec_from_file_location("uji_context_budget_m27", SKRIP)
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)
globals().update({nama: fn for nama, fn in vars(_mod).items() if nama.startswith("test_")})


def test_doctest_context_budget():
    hasil = doctest.testmod(context_budget)
    assert hasil.failed == 0 and hasil.attempted >= 5
