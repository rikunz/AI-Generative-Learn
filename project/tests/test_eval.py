r"""Uji project/llm_mini/eval.py (milik M40).  [dijalankan] + [smoke] — CPU, < 10 detik, tanpa unduhan.

Pembungkus pytest untuk modules/m40-evaluasi/code/test_eval.py. Skrip itu tetap sumber kebenaran; berkas ini memuat
fungsi test_* darinya dan menjalankan doctest di eval.py (dengan ELLIPSIS, karena contohnya menulis angka terpotong
"0.2163...") agar ikut `pytest project/tests`. Ditambahkan orchestrator 26 Des 2026 atas permintaan builder M40
(OWNERSHIP tidak memberi M40 berkas tes proyek).

Yang diuji (lihat skrip): interval satu skor (Wilson, termasuk batas eksak k = 0 dan k = n), selisih berpasangan dan
McNemar, ukuran sampel dan MDE, bootstrap deterministik, n-gram Bahasa Mini vs oracle, kartu hasil evaluate, dan smoke
GPT mini acak (PPL 88,65).
"""
import doctest
import importlib.util
from pathlib import Path

import pytest

from llm_mini import eval as ev

SKRIP = Path(__file__).resolve().parents[2] / "modules" / "m40-evaluasi" / "code" / "test_eval.py"

if not SKRIP.exists():
    pytest.skip(f"skrip uji M40 tidak ditemukan: {SKRIP}", allow_module_level=True)

_spec = importlib.util.spec_from_file_location("uji_eval_m40", SKRIP)
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)
globals().update({nama: fn for nama, fn in vars(_mod).items() if nama.startswith("test_")})


def test_doctest_eval():
    hasil = doctest.testmod(ev, optionflags=doctest.ELLIPSIS)
    assert hasil.failed == 0 and hasil.attempted >= 3
