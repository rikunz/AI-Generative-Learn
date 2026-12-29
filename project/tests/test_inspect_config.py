r"""Uji project/llm_mini/inspect_config.py (milik M20).  [dijalankan] — tanpa jaringan, < 1 detik.

Pembungkus pytest untuk modules/m20-bedah-model-terbuka/code/uji_inspect_config.py. Skrip itu tetap sumber kebenaran dan
memakai assert di tingkat modul (gagal = AssertionError). Ditambahkan orchestrator 25 Des 2026 (OWNERSHIP tidak memberi
M20 berkas tes proyek).

Yang diuji (lihat skrip): total parameter model acuan terhadap safetensors.total API Hub (config resmi di code/konfig/),
stories260K = 260.032 parameter, dan pola layer lima model hibrida 2026 (jumlah mixer dan FFN per jenis).
"""
import runpy
from pathlib import Path

import pytest

SKRIP = Path(__file__).resolve().parents[2] / "modules" / "m20-bedah-model-terbuka" / "code" / "uji_inspect_config.py"


def test_inspect_config():
    if not SKRIP.exists():
        pytest.skip(f"skrip uji M20 tidak ditemukan: {SKRIP}")
    runpy.run_path(str(SKRIP), run_name="__main__")
