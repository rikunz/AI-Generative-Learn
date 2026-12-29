r"""Rumus inti gaya Llama dan GPT-2 dari config.json, dicocokkan dengan safetensors.total API Hub.

Modul M20 · tingkat verifikasi: [dijalankan] · butuh konfig/*.json (python unduh_config.py).
"""
from _bedah import muat


def count_llama(c: dict, qk_norm: bool = False) -> tuple[int, int]:
    d, L, H = c["hidden_size"], c["num_hidden_layers"], c["num_attention_heads"]
    K = c.get("num_key_value_heads", H)
    hd = c.get("head_dim") or d // H                      # head_dim tidak ada → d/H
    f, V = c["intermediate_size"], c["vocab_size"]
    attn = d * H * hd + 2 * d * K * hd + H * hd * d + (2 * hd if qk_norm else 0)
    per_layer = attn + 3 * d * f + 2 * d                   # attention + SwiGLU + dua RMSNorm
    total = V * d + L * per_layer + d + (0 if c.get("tie_word_embeddings") else V * d)
    return per_layer, total


def count_gpt2(c: dict) -> tuple[int, int]:
    V, T, d, L = c["vocab_size"], c["n_positions"], c["n_embd"], c["n_layer"]
    f = c.get("n_inner") or 4 * d                          # tidak ada di berkas → 4d dari kode
    block = (d * 3 * d + 3 * d) + (d * d + d) + (d * f + f) + (f * d + d) + 4 * d
    return V * d + T * d + L * block + 2 * d, L * T * T    # (parameter, buffer mask)


for pid, qk in [("smollm2-135m", False), ("llama-3.1-8b", False), ("mistral-7b-v0.3", False), ("qwen3-0.6b", True)]:
    r = muat(pid)
    per_layer, total = count_llama(r["config"], qk_norm=qk)
    api = r["safetensors_total"]
    print(f"{pid:16s} per layer {per_layer:>13,}  total {total:>15,}  API {api:>15,}  selisih {api - total:,}")

r = muat("gpt2-small")
params, buf = count_gpt2(r["config"])
print(f"{'gpt2-small':16s} parameter {params:,} + buffer {buf:,} = {params + buf:,}  API {r['safetensors_total']:,}")
