r"""Uji project/llm_mini/generate.py (milik M26) pada model stories260K.  [dijalankan] — CPU, ±5–20 detik.

Pembungkus pytest untuk modules/m26-decoding-sampling/code/test_generate.py. Skrip itu tetap sumber kebenaran;
berkas ini menaruh folder kode M26 di sys.path (skrip memuat model dan tokenizer lewat m26_util.py, yang mencari
path dari lokasinya sendiri), lalu memuat ketujuh fungsi test_* agar ikut `pytest project/tests`. Ditambahkan
orchestrator 26 Des 2026 (OWNERSHIP tidak memberi M26 berkas tes proyek).

Yang diuji (lihat skrip): process_logits() = warper transformers pada logit nyata, vektor 8 token, enam vektor paritas
R26 §7.1 (identik dengan LM JavaScript di browser), kekangan K1/K2/K3, distribusi keluaran speculative = p, greedy
speculative = greedy, dan kasus tepi (T = 0, semua token termask).
"""
import importlib.util
import sys
from pathlib import Path

import pytest

KODE = Path(__file__).resolve().parents[2] / "modules" / "m26-decoding-sampling" / "code"
SKRIP = KODE / "test_generate.py"

if not SKRIP.exists():
    pytest.skip(f"skrip uji M26 tidak ditemukan: {SKRIP}", allow_module_level=True)
pytest.importorskip("torch")
pytest.importorskip("transformers")

if str(KODE) not in sys.path:
    sys.path.insert(0, str(KODE))
_spec = importlib.util.spec_from_file_location("uji_generate_m26", SKRIP)
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)


def _tanpa_nilai_kembali(fn):
    """Fungsi uji M26 mengembalikan angka untuk runner __main__-nya; pytest cukup tahu lolos atau gagal."""
    def uji():
        fn()
    uji.__doc__ = fn.__doc__
    return uji


globals().update({nama: _tanpa_nilai_kembali(fn) for nama, fn in vars(_mod).items() if nama.startswith("test_")})
