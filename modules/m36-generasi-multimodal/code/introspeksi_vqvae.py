"""M36 · Tokenizer gambar model terpadu terbuka di transformers: baca nilai default config.

[introspeksi] Hanya impor kelas dan membaca nilai default config (bukan dari checkpoint).
Bobot tidak diunduh: model 1-7B di luar anggaran mesin pembuat.

Cara membaca: panjang channel_multiplier = jumlah tingkat resolusi encoder; tiap tingkat
selain yang terakhir melakukan satu downsample 2x, jadi f = 2^(tingkat - 1).

Pemakaian:  python introspeksi_vqvae.py
"""
from __future__ import annotations

import inspect

import transformers
from transformers import ChameleonVQVAEConfig, Emu3VQVAEConfig, JanusVQVAEConfig

print("transformers", transformers.__version__)
for cls, kode, K_attr in [(JanusVQVAEConfig, "Janus", "num_embeddings"), (Emu3VQVAEConfig, "Emu3", "codebook_size"),
                          (ChameleonVQVAEConfig, "Chameleon", "num_embeddings")]:
    c = cls()
    lv = len(c.channel_multiplier)
    extra = f", temporal_downsample_factor={c.temporal_downsample_factor}" if hasattr(c, "temporal_downsample_factor") else ""
    res = f", resolution={c.resolution}" if hasattr(c, "resolution") else ""
    print(f"{kode:<10} K = {K_attr}={getattr(c, K_attr)}, embed_dim={c.embed_dim}, "
          f"channel_multiplier={c.channel_multiplier} -> f = 2^{lv - 1} = {2 ** (lv - 1)}{extra}{res}")

from transformers import ChameleonForConditionalGeneration, Emu3ForConditionalGeneration, JanusForConditionalGeneration  # noqa: E402

print("kelas model bisa diimpor:", ChameleonForConditionalGeneration.__name__, Emu3ForConditionalGeneration.__name__,
      JanusForConditionalGeneration.__name__)
src = inspect.getsource(JanusForConditionalGeneration.generate)
print("JanusForConditionalGeneration.generate memuat 'generation_mode':", "generation_mode" in src)
print("parameter keyword-only (argumen umum PreTrainedConfig tidak dicetak):")
for cls in (JanusVQVAEConfig, Emu3VQVAEConfig, ChameleonVQVAEConfig):
    ps = [str(p) for p in inspect.signature(cls.__init__).parameters.values() if p.kind == p.KEYWORD_ONLY]
    print(f"  {cls.__name__}(*, " + ", ".join(ps) + ")")
