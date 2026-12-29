r"""Uji project/llm_mini/hooks.py (milik M41).  [smoke] — CPU, ±5 detik, inferensi stories260K saja (tanpa training).

Pembungkus pytest untuk modules/m41-interp-dasar/code/test_hooks.py. Skrip itu tetap sumber kebenaran; berkas ini
memuat fungsi test_* darinya agar ikut `pytest project/tests`. Folder kode M41 ditambahkan ke sys.path karena skrip
mengimpor `m41_umum`. Ditambahkan orchestrator 26 Des 2026 atas permintaan builder M41 (OWNERSHIP tidak memberi M41
berkas tes proyek).

Doctest hooks.py sengaja tidak dijalankan: contoh di docstring modul memuat stories260K lewat path relatif dan
dimaksudkan sebagai sketsa pemakaian.

Yang diuji (lihat skrip): tanpa hook keluaran identik, ablasi nol head 4.2, patch residual dan per head, pola
attention dihitung ulang, DLA eksak dan logit lens, capture stub, dan stories260K tanpa induction head.
"""
import importlib.util
import sys
from pathlib import Path

import pytest

KODE = Path(__file__).resolve().parents[2] / "modules" / "m41-interp-dasar" / "code"
SKRIP = KODE / "test_hooks.py"

if not SKRIP.exists():
    pytest.skip(f"skrip uji M41 tidak ditemukan: {SKRIP}", allow_module_level=True)

if str(KODE) not in sys.path:
    sys.path.insert(0, str(KODE))

_spec = importlib.util.spec_from_file_location("uji_hooks_m41", SKRIP)
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)
globals().update({nama: fn for nama, fn in vars(_mod).items() if nama.startswith("test_")})
