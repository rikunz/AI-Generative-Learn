r"""Uji project/llm_mini/tools.py (milik M31).  [dijalankan] — CPU, < 1 detik, pustaka standar + model tiruan.

Pembungkus pytest untuk modules/m31-tool-use-mcp/code/test_tools.py. Skrip itu tetap sumber kebenaran; berkas ini
memuat fungsi test_* darinya agar ikut `pytest project/tests`. Ditambahkan orchestrator 26 Des 2026 (OWNERSHIP tidak
memberi M31 berkas tes proyek).

Yang diuji (lihat skrip): validate_args mengumpulkan semua error seperti jsonschema 4.26.0 (enum tetap diperiksa walau
type gagal), pesan error, execute() tidak pernah melempar, integer dari float bulat, run_loop pada skenario model
tiruan, hasil tool yang disunting aplikasi, dan konversi ke format OpenAI.
"""
import importlib.util
from pathlib import Path

import pytest

SKRIP = Path(__file__).resolve().parents[2] / "modules" / "m31-tool-use-mcp" / "code" / "test_tools.py"

if not SKRIP.exists():
    pytest.skip(f"skrip uji M31 tidak ditemukan: {SKRIP}", allow_module_level=True)

_spec = importlib.util.spec_from_file_location("uji_tools_m31", SKRIP)
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)
globals().update({nama: fn for nama, fn in vars(_mod).items() if nama.startswith("test_")})
