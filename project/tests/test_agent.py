r"""Uji project/llm_mini/agent.py (milik M32).  [dijalankan] — CPU, < 1 detik, model tiruan.

Pembungkus pytest untuk modules/m32-agent/code/test_agent.py. Skrip itu tetap sumber kebenaran; berkas ini memuat
fungsi test_* darinya agar ikut `pytest project/tests`. Ditambahkan orchestrator 26 Des 2026 (OWNERSHIP tidak memberi
M32 berkas tes proyek). agent.py memakai ToolRegistry dan pesan_user dari tools.py (M31).

Yang diuji (lihat skrip): tugas berhasil dalam tiga langkah, pengulangan identik berhenti di putaran ketiga, argumen
yang terus berganti berhenti di batas putaran, error tool menjadi observasi, tool tak dikenal dan argumen tidak sah,
anggaran token, konteks tumbuh tiap putaran, jejak disimpan sebagai JSONL, model M31 lewat loop agent, dan kamus
fungsi dibungkus menjadi registri.
"""
import importlib.util
from pathlib import Path

import pytest

SKRIP = Path(__file__).resolve().parents[2] / "modules" / "m32-agent" / "code" / "test_agent.py"

if not SKRIP.exists():
    pytest.skip(f"skrip uji M32 tidak ditemukan: {SKRIP}", allow_module_level=True)

_spec = importlib.util.spec_from_file_location("uji_agent_m32", SKRIP)
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)
globals().update({nama: fn for nama, fn in vars(_mod).items() if nama.startswith("test_")})
