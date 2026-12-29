r"""Uji project/llm_mini/attention_variants.py (milik M17).  [smoke] — forward saja, tanpa training, < 10 detik CPU.

Pembungkus pytest untuk modules/m17-efisiensi-attention/code/uji_attention_variants.py. Skrip itu tetap sumber
kebenaran; berkas ini hanya menjalankannya dari folder proyek. Ditambahkan orchestrator 25 Des 2026 (OWNERSHIP tidak
memberi M17 berkas tes proyek).

Yang diuji (lihat docstring skrip): GQA dengan n_kv_head = n_head identik dengan MHA M10, elemen cache per token untuk
8/4/2/1 KV head, sliding window W >= T = causal penuh, rolling buffer saat decode, MLA naif = absorb, cache laten MLA,
SDPA enable_gqa = repeat_interleave, dan kv_cache_bytes Llama 3.1 8B pada 131.072 token = 16 GiB.
"""
import importlib.util
from pathlib import Path

import pytest

SKRIP = Path(__file__).resolve().parents[2] / "modules" / "m17-efisiensi-attention" / "code" / "uji_attention_variants.py"


def test_attention_variants():
    if not SKRIP.exists():
        pytest.skip(f"skrip uji M17 tidak ditemukan: {SKRIP}")
    spec = importlib.util.spec_from_file_location("uji_attention_variants", SKRIP)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.main() == 0, f"gagal: {mod.GAGAL}"
