r"""Uji project/llm_mini/cost.py (milik M45).  [dijalankan] — CPU, < 1 detik, tanpa jaringan.

Pembungkus pytest untuk modules/m45-ekonomi-model/code/test_cost.py. Skrip itu tetap sumber kebenaran; berkas ini
memuat fungsi test_* darinya (termasuk yang berparameter) agar ikut `pytest project/tests`. Ditambahkan orchestrator
26 Des 2026 atas permintaan builder M45 (OWNERSHIP tidak memberi M45 berkas tes proyek).

Yang diuji (lihat skrip): 27 vektor sidecar R45 (biaya per permintaan, biaya harapan, routing, titik impas), lab
penjelajah dan pengubah, tulis cache tanpa tarif terpisah ditagih sebagai input, ambang eksklusif vs inklusif, grid
permukaan biaya dan pangkas ke bawah tebing, serta mode tidak tersedia dan masukan salah. Data dibaca dari aset
assets/models/harga-snapshot.js, bukan dari research/.
"""
import importlib.util
from pathlib import Path

import pytest

SKRIP = Path(__file__).resolve().parents[2] / "modules" / "m45-ekonomi-model" / "code" / "test_cost.py"

if not SKRIP.exists():
    pytest.skip(f"skrip uji M45 tidak ditemukan: {SKRIP}", allow_module_level=True)

_spec = importlib.util.spec_from_file_location("uji_cost_m45", SKRIP)
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)
globals().update({nama: fn for nama, fn in vars(_mod).items() if nama.startswith("test_")})
