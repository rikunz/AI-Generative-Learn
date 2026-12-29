r"""Uji project/llm_mini/linear_attention.py (milik M18).  [dijalankan] + [smoke] — CPU, ±25 detik.

Pembungkus pytest untuk modules/m18-attention-sejuta-token/code/uji_linear_attention.py. Skrip itu tetap sumber
kebenaran; berkas ini hanya menjalankannya dari folder proyek. Ditambahkan orchestrator 25 Des 2026 (OWNERSHIP tidak
memberi M18 berkas tes proyek).

Yang diuji (lihat docstring skrip): bentuk rekuren = bentuk paralel gated delta rule, paritas dengan fungsi acuan
transformers (dilewati skrip bila transformers tidak ada), tiga mode linear_attention(), contoh dua pasangan R18 §2.4,
GatedDeltaNet paralel = rekuren, dan smoke TinyLM 600 langkah (loss harus turun di bawah ln 15, batas 60 detik).
Skrip berjalan di tingkat modul dan selalu memanggil sys.exit(0 bila lolos, 1 bila gagal).
"""
import runpy
from pathlib import Path

import pytest

SKRIP = Path(__file__).resolve().parents[2] / "modules" / "m18-attention-sejuta-token" / "code" / "uji_linear_attention.py"


def test_linear_attention():
    if not SKRIP.exists():
        pytest.skip(f"skrip uji M18 tidak ditemukan: {SKRIP}")
    with pytest.raises(SystemExit) as keluar:
        runpy.run_path(str(SKRIP), run_name="__main__")
    assert keluar.value.code == 0
