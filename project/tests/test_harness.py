r"""Uji project/llm_mini/harness.py (milik M33).  [dijalankan] — CPU, < 1 detik, simulasi discrete-event.

Pembungkus pytest untuk modules/m33-harness-agent/code/test_harness.py. Skrip itu tetap sumber kebenaran; berkas ini
memuat fungsi test_* darinya (termasuk yang ber-parametrize) agar ikut `pytest project/tests`. Ditambahkan
orchestrator 26 Des 2026 (OWNERSHIP tidak memberi M33 berkas tes proyek).

Yang diuji (lihat skrip): selftest rumus, makespan tanpa limit = rumus ⌈N/L⌉(d + d₂), limit "fail" menghentikan
antrean, limit "wait" tidak kehilangan kerja, sapuan jalur saat limit mengikat, gagal acak dan percobaan ulang, serta
rencana tertulis dan hitungan gagal beruntun.
"""
import importlib.util
from pathlib import Path

import pytest

SKRIP = Path(__file__).resolve().parents[2] / "modules" / "m33-harness-agent" / "code" / "test_harness.py"

if not SKRIP.exists():
    pytest.skip(f"skrip uji M33 tidak ditemukan: {SKRIP}", allow_module_level=True)

_spec = importlib.util.spec_from_file_location("uji_harness_m33", SKRIP)
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)
globals().update({nama: fn for nama, fn in vars(_mod).items() if nama.startswith("test_")})
