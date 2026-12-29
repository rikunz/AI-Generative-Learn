"""Hitung parameter GPT-2 small dengan tangan, lalu cocokkan dengan implementasi transformers — M00 §3.

Tingkat verifikasi: [dijalankan] di venv kursus (.work/venv, CPU), 24 Des 2026.
Model dibuat dari GPT2Config() bawaan (bobot ACAK, tanpa unduhan): yang dihitung hanya jumlah
parameter, bukan kemampuan model. Rincian penurunan per layer milik M12.

Jalankan dari folder ini:  python hitung_param_gpt2.py
"""
import torch
from transformers import GPT2Config, GPT2LMHeadModel

torch.set_num_threads(4)

d, L, V, T_max = 768, 12, 50257, 1024   # n_embd, n_layer, vocab_size, n_positions (config.json resmi)
d_ff = 4 * d                            # GPT-2 memakai FFN 4d

per_blok = {
    "ln_1 (gamma, beta)": 2 * d,
    "attn.c_attn (Q,K,V)": d * 3 * d + 3 * d,
    "attn.c_proj": d * d + d,
    "ln_2 (gamma, beta)": 2 * d,
    "mlp.c_fc": d * d_ff + d_ff,
    "mlp.c_proj": d_ff * d + d,
}
blok = sum(per_blok.values())
embed_tok, embed_pos, ln_f = V * d, T_max * d, 2 * d
total = embed_tok + embed_pos + L * blok + ln_f   # lm_head diikat ke wte: 0 parameter tambahan

for nama, n in per_blok.items():
    print(f"{nama:<22}{n:>12,}")
print(f"{'per blok':<22}{blok:>12,}   x {L} = {L * blok:,}")
print(f"{'wte + wpe + ln_f':<22}{embed_tok + embed_pos + ln_f:>12,}")
print(f"{'total (tangan)':<22}{total:>12,}")
print(f"porsi embedding (wte+wpe): {(embed_tok + embed_pos) / total:.2%}")

cfg = GPT2Config()  # bawaan = GPT-2 small
assert (cfg.n_embd, cfg.n_layer, cfg.vocab_size, cfg.n_positions) == (d, L, V, T_max)
model = GPT2LMHeadModel(cfg)
n_impl = sum(p.numel() for p in model.parameters())   # parameter unik (bobot terikat dihitung sekali)
print(f"{'total (transformers)':<22}{n_impl:>12,}   cocok: {n_impl == total}")
