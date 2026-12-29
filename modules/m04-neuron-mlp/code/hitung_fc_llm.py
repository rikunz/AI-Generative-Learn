"""hitung_fc_llm.py — berapa porsi parameter LLM yang berupa matriks fully connected? (M04)

Bagian 1 (default): hitungan dari config.json resmi, tanpa unduhan dan tanpa torch.
  - GPT-2 small (openai-community/gpt2): n_embd 768, n_layer 12, n_positions 1024, vocab_size 50257,
    n_inner kosong = 4 * 768.
  - FFN gaya SwiGLU (3 matriks tanpa bias): Qwen3-0.6B, Qwen3.8-27B, stories260K.
Bagian 2 (opsi --hf): introspeksi transformers 5.27.1 dengan bobot ACAK (tanpa unduhan):
  shape Conv1D GPT-2 (in, out) dan jumlah parameter GPT2LMHeadModel(GPT2Config()).
Jalankan:  python hitung_fc_llm.py   atau   python hitung_fc_llm.py --hf
"""
import sys

d, L, T, V = 768, 12, 1024, 50257
ff = 4 * d


def fc(i, o, bias=True):
    return i * o + (o if bias else 0)


ffn = fc(d, ff) + fc(ff, d)                       # c_fc + mlp.c_proj
attn = fc(d, 3 * d) + fc(d, d)                    # c_attn (Q,K,V digabung) + attn.c_proj
ln = 2 * (d + d)                                  # ln_1 + ln_2 (bobot + bias)
blok = ffn + attn + ln
wte, wpe, lnf = V * d, T * d, 2 * d               # wte dipakai ulang sebagai unembedding
total = L * blok + wte + wpe + lnf
fc_semua = L * (ffn + attn) + wte
print(f"FFN satu blok       : {d}*{ff} + {ff} + {ff}*{d} + {d} = {ffn:,}")
print(f"attention linear    : {fc(d, 3 * d):,} (QKV) + {fc(d, d):,} (O) = {attn:,}")
print(f"satu blok           : {blok:,}")
print(f"unembedding (= wte) : {d}*{V} = {wte:,}")
print(f"total GPT-2 small   : {total:,}")
for nama, n in [("FFN 12 blok", L * ffn), ("attention linear 12 blok", L * attn), ("wte = unembedding", wte),
                ("wpe (posisi)", wpe), ("LayerNorm (25 buah)", L * ln + lnf), ("SEMUA matriks FC termasuk wte", fc_semua)]:
    print(f"  {nama:30s} {n:>12,}  {100 * n / total:6.2f}%")
mac_tok = L * (d * 3 * d + d * d + d * ff + ff * d) + d * V
print(f"MAC per token (bobot FC saja): {mac_tok:,}  ~ {2 * mac_tok:.3e} FLOP")

print("\nFFN SwiGLU (gate, up: d -> d_ff; down: d_ff -> d; tanpa bias)")
for nama, dm, dff, nl in [("Qwen3-0.6B", 1024, 3072, 28), ("Qwen3.8-27B", 5120, 17408, 64), ("stories260K", 64, 172, 5)]:
    per = 3 * dm * dff
    print(f"  {nama:12s} d={dm:5d} d_ff={dff:5d} rasio={dff / dm:.2f}  per lapis {per:>13,}  x{nl} = {per * nl:>15,}")
print(f"  unembedding Qwen3.8-27B: 5120*248320 = {5120 * 248320:,}  (= {5120 * 248320 / (3 * 5120 * 17408):.2f} lapis FFN)")

if "--hf" in sys.argv:
    import torch
    from transformers import GPT2Config, GPT2LMHeadModel

    torch.manual_seed(0)
    m = GPT2LMHeadModel(GPT2Config(n_layer=1))    # bobot acak, satu blok saja
    b0 = m.transformer.h[0]
    for nama, mod in [("attn.c_attn", b0.attn.c_attn), ("attn.c_proj", b0.attn.c_proj),
                      ("mlp.c_fc", b0.mlp.c_fc), ("mlp.c_proj", b0.mlp.c_proj), ("lm_head", m.lm_head)]:
        bias = None if getattr(mod, "bias", None) is None else tuple(mod.bias.shape)
        print(f"{nama:12s} {type(mod).__name__:7s} weight {tuple(mod.weight.shape)}  bias {bias}")
    print("mlp.act:", type(b0.mlp.act).__name__)
    print("lm_head berbagi bobot dengan wte:", m.lm_head.weight.data_ptr() == m.transformer.wte.weight.data_ptr())
    full = GPT2LMHeadModel(GPT2Config())
    print("parameter GPT2LMHeadModel(GPT2Config()):", f"{sum(p.numel() for p in full.parameters()):,}")
