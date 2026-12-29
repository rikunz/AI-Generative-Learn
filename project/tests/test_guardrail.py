r"""Uji project/llm_mini/guardrail.py (milik M43).  [dijalankan] — CPU, < 1 detik, tanpa model.

Pembungkus pytest untuk modules/m43-safety-regulasi/code/test_guardrail.py. Skrip itu tetap sumber kebenaran; berkas
ini memuat fungsi test_* darinya agar ikut `pytest project/tests`. Ditambahkan orchestrator 26 Des 2026 atas permintaan
builder M43 (OWNERSHIP tidak memberi M43 berkas tes proyek).

Yang diuji (lihat skrip): delapan kasus demo, injeksi ditandai tetapi gerbang yang memutus, persetujuan terikat
argumen, log alasan tanpa teks, antarmuka stub tetap, pembungkus tool fungsi biasa, dan gerbang pada loop agent M32.
"""
import importlib.util
from pathlib import Path

import pytest

SKRIP = Path(__file__).resolve().parents[2] / "modules" / "m43-safety-regulasi" / "code" / "test_guardrail.py"

if not SKRIP.exists():
    pytest.skip(f"skrip uji M43 tidak ditemukan: {SKRIP}", allow_module_level=True)

_spec = importlib.util.spec_from_file_location("uji_guardrail_m43", SKRIP)
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)
globals().update({nama: fn for nama, fn in vars(_mod).items() if nama.startswith("test_")})
