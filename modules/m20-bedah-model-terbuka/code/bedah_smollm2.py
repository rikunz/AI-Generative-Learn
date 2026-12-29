r"""Model kecil gaya Llama (SmolLM2-135M), lalu pasangan Llama 3.1 8B vs Mistral 7B v0.3.

Modul M20 · tingkat verifikasi: [dijalankan] · butuh konfig/{smollm2-135m,llama-3.1-8b,mistral-7b-v0.3}.json.
"""
from _bedah import cek, muat


def llama(c: dict) -> dict:
    d, L, H = c["hidden_size"], c["num_hidden_layers"], c["num_attention_heads"]
    K, hd = c.get("num_key_value_heads", H), c.get("head_dim") or c["hidden_size"] // c["num_attention_heads"]
    f, V = c["intermediate_size"], c["vocab_size"]
    q, kv, o = d * H * hd, 2 * d * K * hd, H * hd * d
    per = q + kv + o + 3 * d * f + 2 * d
    emb, head = V * d, 0 if c.get("tie_word_embeddings") else V * d
    return {"q": q, "kv": kv, "o": o, "ffn": 3 * d * f, "per_layer": per, "embed": emb, "head": head,
            "total": emb + L * per + d + head}


r = muat("smollm2-135m")
c, s = r["config"], llama(r["config"])
print(f"SmolLM2-135M: d={c['hidden_size']} L={c['num_hidden_layers']} H={c['num_attention_heads']} "
      f"K={c['num_key_value_heads']} d_ff={c['intermediate_size']} V={c['vocab_size']:,} tied={c['tie_word_embeddings']}")
print(f"  P_attn = {s['q']:,} + {s['kv']:,} + {s['o']:,} = {s['q'] + s['kv'] + s['o']:,}")
cek("per layer", s["per_layer"], 3_540_096)
cek("total = safetensors.total API", s["total"], r["safetensors_total"])

print("\nLlama 3.1 8B vs Mistral 7B v0.3")
A, B = muat("llama-3.1-8b"), muat("mistral-7b-v0.3")
ca, cb = A["config"], B["config"]
sa, sb = llama(ca), llama(cb)
for k in ["hidden_size", "num_hidden_layers", "num_attention_heads", "num_key_value_heads", "intermediate_size"]:
    assert ca[k] == cb[k], k
print("  blok identik: hidden_size, num_hidden_layers, num_attention_heads, num_key_value_heads, intermediate_size sama")
cek("per layer (keduanya)", sa["per_layer"], sb["per_layer"])
cek("Llama 3.1 8B total = API", sa["total"], A["safetensors_total"])
cek("Mistral 7B v0.3 total = API", sb["total"], B["safetensors_total"])
cek("selisih = (V_a - V_b) x d x 2", sa["total"] - sb["total"], (ca["vocab_size"] - cb["vocab_size"]) * ca["hidden_size"] * 2)

ADMIN = {"transformers_version", "_name_or_path", "torch_dtype", "dtype", "unsloth_fixed"}
beda = sorted(k for k in set(ca) | set(cb) if k not in ADMIN and ca.get(k, "<tidak ada>") != cb.get(k, "<tidak ada>"))
for k in beda:
    print(f"  beda {k:24s} {str(ca.get(k, '<tidak ada>')):42.42s} | {cb.get(k, '<tidak ada>')}")
print(f"  config Llama dibaca dari mirror {A['config_repo']} (unsloth_fixed={ca.get('unsloth_fixed')}); total & lisensi dari {A['repo']} (gated={A['gated']})")
