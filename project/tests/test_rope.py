r"""Uji project/llm_mini/rope.py (milik M11).  [dijalankan] — fungsi murni, CPU, ±5 detik termasuk impor transformers.

Pembungkus pytest untuk modules/m11-posisi/code/uji_rope_proyek.py. Skrip itu tetap sumber kebenaran; berkas ini hanya
menjalankannya dari folder proyek. Ditambahkan orchestrator 25 Des 2026 atas usul builder M11 (OWNERSHIP tidak memberi
M11 berkas tes proyek).

Yang diuji (lihat docstring skrip): frekuensi linear/dynamic/yarn/llama3 vs ROPE_INIT_FUNCTIONS transformers 5.27.1,
faktor suhu YaRN, partial rotary, posisi KV cache (offset), sifat relatif di float32, dan modul RotaryEmbedding.
Dilewati bila transformers tidak terpasang.
"""
import importlib.util
from pathlib import Path

import pytest

SKRIP = Path(__file__).resolve().parents[2] / "modules" / "m11-posisi" / "code" / "uji_rope_proyek.py"


def test_rope_vs_transformers():
    pytest.importorskip("transformers")
    if not SKRIP.exists():
        pytest.skip(f"skrip uji M11 tidak ditemukan: {SKRIP}")
    spec = importlib.util.spec_from_file_location("uji_rope_proyek", SKRIP)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    with pytest.raises(SystemExit) as keluar:  # skrip selalu memanggil sys.exit(0 bila lolos, 1 bila gagal)
        mod.main()
    assert keluar.value.code == 0, f"gagal: {mod.GAGAL}"
    assert not mod.GAGAL
