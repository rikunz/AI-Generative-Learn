r"""Uji project/llm_mini/calibration.py (milik M30).  [dijalankan] — CPU, ±1 detik, tanpa model.

Pembungkus pytest untuk modules/m30-halusinasi/code/test_calibration.py. Skrip itu tetap sumber kebenaran; berkas ini
memuat ketujuh fungsi test_* darinya dan menjalankan doctest di calibration.py agar ikut `pytest project/tests`.
Ditambahkan orchestrator 26 Des 2026 (OWNERSHIP tidak memberi M30 berkas tes proyek).

Yang diuji (lihat skrip): ECE contoh 20 soal, tepi bin, kurva risiko–cakupan, ambang abstain dan skor, softmax dan
temperature, T* pada data sintetis (1,80), dan seri Qwen2.5-0.5B dari sidecar R30 (ECE, AURC, T* 1,68).
"""
import doctest
import importlib.util
from pathlib import Path

import pytest

from llm_mini import calibration

SKRIP = Path(__file__).resolve().parents[2] / "modules" / "m30-halusinasi" / "code" / "test_calibration.py"

if not SKRIP.exists():
    pytest.skip(f"skrip uji M30 tidak ditemukan: {SKRIP}", allow_module_level=True)

_spec = importlib.util.spec_from_file_location("uji_calibration_m30", SKRIP)
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)
globals().update({nama: fn for nama, fn in vars(_mod).items() if nama.startswith("test_")})


def test_doctest_calibration():
    hasil = doctest.testmod(calibration)
    assert hasil.failed == 0 and hasil.attempted >= 3
