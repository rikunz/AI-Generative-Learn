"""kv_cache_hitung.py — rumus memori KV cache vs ukuran tensor cache nyata (M17 Efisiensi Attention).

Tingkat verifikasi: [dijalankan]. Model mini berbobot ACAK dibangun dari konfigurasi (tanpa unduhan bobot); yang diukur
hanya ukuran tensor cache, jadi bobot acak tidak masalah. Selesai < 30 detik di CPU. Tidak ada training.

Jalankan dari folder modul (modules/m17-efisiensi-attention/):
    ..\\..\\.work\\venv\\Scripts\\python.exe code\\kv_cache_hitung.py
    ..\\..\\.work\\venv\\Scripts\\python.exe code\\kv_cache_hitung.py --model gptoss-20b --T 131072 --dtype bf16 --batch 1

Bagian 1  Llama mini (d 64, L 5, 8 query head, d_head 8, T 100): DynamicCache untuk 8 / 4 / 1 KV head vs rumus.
Bagian 2  StaticCache memesan memori penuh sejak awal.
Bagian 3  Layer berjendela: DynamicCache dengan dan tanpa config (Mistral mini, sliding_window 16).
Bagian 4  MLA: cache DeepSeek-V3 mini berisi laten + kunci RoPE, bukan K dan V.
Bagian 5  Rumus untuk model nyata (angka config.json resmi, dibaca 24 Des 2026; sumber: research/R17 §2.2).
"""
from __future__ import annotations

import argparse

import torch
from transformers import (DeepseekV3Config, DeepseekV3ForCausalLM, DynamicCache, LlamaConfig, LlamaForCausalLM,
                          MistralConfig, MistralForCausalLM, StaticCache)

torch.set_num_threads(4)
torch.manual_seed(0)

BYTES = {"fp32": 4, "bf16": 2, "fp8": 1, "int4": 0.5}   # byte per elemen cache
GIB = 2 ** 30

# groups = [(jumlah_layer, n_kv, d_k, d_v, jendela atau None)];  mla = (L, d_c, d_R)
# param = jumlah parameter (bobot bf16 = param x 2 byte); None = tidak dihitung di sini.
PRESET = {
    "stories260k": dict(nama="stories260K", groups=[(5, 4, 8, 8, None)], param=260_032, ctx=512),
    "gpt2": dict(nama="GPT-2 small", groups=[(12, 12, 64, 64, None)], param=124_439_808, ctx=1024),
    "llama2-7b": dict(nama="Llama 2 7B", groups=[(32, 32, 128, 128, None)], param=6_738_415_616, ctx=4096),
    "llama31-8b": dict(nama="Llama 3.1 8B", groups=[(32, 8, 128, 128, None)], param=8_030_261_248, ctx=131072),
    "qwen3-8b": dict(nama="Qwen3-8B", groups=[(36, 8, 128, 128, None)], param=8_190_735_360, ctx=40960),
    "mistral7b-v01": dict(nama="Mistral 7B v0.1", groups=[(32, 8, 128, 128, 4096)], param=None, ctx=32768),
    "mistral7b-v03": dict(nama="Mistral 7B v0.3", groups=[(32, 8, 128, 128, None)], param=7_248_023_552, ctx=32768),
    "smollm2-135m": dict(nama="SmolLM2-135M", groups=[(30, 3, 64, 64, None)], param=134_515_008, ctx=8192),
    "gemma3-27b": dict(nama="Gemma 3 27B", groups=[(52, 16, 128, 128, 1024), (10, 16, 128, 128, None)], param=None, ctx=131072),
    "gemma4-31b": dict(nama="Gemma 4 31B", groups=[(50, 16, 256, 256, 1024), (10, 4, 512, 512, None)], param=31_273_088_876, ctx=262144),
    "gemma4-e2b": dict(nama="Gemma 4 E2B", groups=[(12, 1, 256, 256, 512), (3, 1, 512, 512, None)], param=None, ctx=131072),
    "gptoss-20b": dict(nama="gpt-oss-20b", groups=[(12, 8, 64, 64, 128), (12, 8, 64, 64, None)], param=20_914_757_184, ctx=131072),
    "deepseek-v3": dict(nama="DeepSeek-V3", mla=(61, 512, 64), param=671_000_000_000, ctx=163840),
}


def cache_bytes(p: dict, T: int, dtype: str = "bf16", B: int = 1, abaikan_jendela: bool = False) -> float:
    """Byte KV cache: MLA = B*T*L*(d_c + d_R)*b; lainnya = B*b*Σ n_layer*n_kv*(d_k + d_v)*min(T, W)."""
    b = BYTES[dtype]
    if "mla" in p:
        L, dc, dr = p["mla"]
        return B * T * L * (dc + dr) * b
    tot = 0
    for n, kv, dk, dv, W in p["groups"]:
        t = T if (W is None or abaikan_jendela) else min(T, W)
        tot += n * kv * (dk + dv) * t
    return B * tot * b


def t_impas(p: dict, bobot: float, dtype: str = "bf16", B: int = 1) -> float | None:
    """Panjang konteks saat cache = bobot (pencarian biner, jendela ikut dihitung, lalu interpolasi linear di antara
    dua bilangan bulat karena cache linear di sana). None = tidak pernah (semua layer berjendela)."""
    if cache_bytes(p, 10 ** 12, dtype, B) < bobot:
        return None                                               # semua layer berjendela: cache berhenti tumbuh
    lo, hi = 1, 10 ** 12
    while lo < hi:
        mid = (lo + hi) // 2
        if cache_bytes(p, mid, dtype, B) >= bobot:
            hi = mid
        else:
            lo = mid + 1
    c0, c1 = cache_bytes(p, lo - 1, dtype, B), cache_bytes(p, lo, dtype, B)
    return lo - 1 + (bobot - c0) / (c1 - c0)


def ukur(cache) -> tuple[int, list]:
    """Jumlahkan byte tensor keys + values di semua layer cache; kembalikan juga (kelas layer, shape keys, shape values)."""
    total, baris = 0, []
    for lay in cache.layers:
        k, v = getattr(lay, "keys", None), getattr(lay, "values", None)
        nb = sum(t.numel() * t.element_size() for t in (k, v) if t is not None)
        baris.append((type(lay).__name__, tuple(k.shape) if k is not None else None, tuple(v.shape) if v is not None else None, nb))
        total += nb
    return total, baris


def bagian_1_dan_2(ids: torch.Tensor) -> None:
    T = ids.shape[1]
    print("== 1. Llama mini: d 64, L 5, 8 query head, d_head 8, T =", T, "==")
    print("n_kv | shape layers[0].keys | byte terukur | rumus 2*L*n_kv*d_h*T*b")
    for nkv, dt in ((8, torch.float32), (4, torch.float32), (1, torch.float32), (4, torch.bfloat16)):
        cfg = LlamaConfig(vocab_size=512, hidden_size=64, intermediate_size=172, num_hidden_layers=5,
                          num_attention_heads=8, num_key_value_heads=nkv, max_position_embeddings=512)
        model = LlamaForCausalLM(cfg).to(dt).eval()           # bobot acak: yang diukur hanya ukuran
        with torch.no_grad():
            out = model(ids, cache=DynamicCache(config=cfg), use_cache=True)   # transformers 5.x: argumen `cache`
        nbytes, baris = ukur(out.cache)
        b = 2 if dt == torch.bfloat16 else 4
        print(f"{nkv:>4} | {str(baris[0][1]):<20} | {nbytes:>12,} | {2 * 5 * nkv * 8 * T * b:>12,}  ({str(dt).replace('torch.', '')})")
    print("\n== 2. StaticCache: memori dipesan penuh untuk max_cache_len ==")
    cfg = LlamaConfig(vocab_size=512, hidden_size=64, intermediate_size=172, num_hidden_layers=5,
                      num_attention_heads=8, num_key_value_heads=4, max_position_embeddings=512)
    model = LlamaForCausalLM(cfg).to(torch.bfloat16).eval()
    cache = StaticCache(config=cfg, max_cache_len=512)
    with torch.no_grad():
        out = model(ids, cache=cache, use_cache=True)
    nbytes, baris = ukur(out.cache)
    print(f"StaticCache(max_cache_len=512), T = {T}, bf16: {nbytes:,} byte; layer 0 {baris[0][0]} keys {baris[0][1]};"
          f" get_seq_length() = {int(out.cache.get_seq_length())}")
    print(f"  rumus untuk 512 token: 2*5*4*8*512*2 = {2 * 5 * 4 * 8 * 512 * 2:,} byte; untuk {T} token saja: {2 * 5 * 4 * 8 * T * 2:,} byte")


def bagian_3(ids: torch.Tensor) -> None:
    print("\n== 3. Layer berjendela: Mistral mini, sliding_window 16, 2 KV head, d_head 8 ==")
    cfg = MistralConfig(vocab_size=512, hidden_size=64, intermediate_size=172, num_hidden_layers=4, num_attention_heads=8,
                        num_key_value_heads=2, sliding_window=16, max_position_embeddings=512)
    model = MistralForCausalLM(cfg).eval()
    with torch.no_grad():
        dengan = model(ids, cache=DynamicCache(config=cfg), use_cache=True)
        tanpa = model(ids, cache=DynamicCache(), use_cache=True)          # jebakan: tanpa config
    nb1, b1 = ukur(dengan.cache)
    nb2, b2 = ukur(tanpa.cache)
    print(f"DynamicCache(config=cfg): {b1[0][0]} keys {b1[0][1]}  total {nb1:,} byte   (menyimpan W-1 = 15 token)")
    print(f"DynamicCache()          : {b2[0][0]} keys {b2[0][1]}  total {nb2:,} byte   (menyimpan semua {ids.shape[1]} token)")
    print(f"logit sama? max|selisih| = {(dengan.logits - tanpa.logits).abs().max().item():.2e}  (mask jendela tetap dipakai)")


def bagian_4(ids: torch.Tensor) -> None:
    print("\n== 4. MLA: DeepSeek-V3 mini (kv_lora_rank 16, qk_rope_head_dim 8, 4 head, d_nope 16, d_v 16) ==")
    cfg = DeepseekV3Config(vocab_size=512, hidden_size=64, intermediate_size=128, moe_intermediate_size=32, num_hidden_layers=3,
                           num_attention_heads=4, num_key_value_heads=4, n_routed_experts=4, num_experts_per_tok=2,
                           n_shared_experts=1, n_group=1, topk_group=1, first_k_dense_replace=1, kv_lora_rank=16,
                           q_lora_rank=32, qk_rope_head_dim=8, qk_nope_head_dim=16, v_head_dim=16, max_position_embeddings=512)
    model = DeepseekV3ForCausalLM(cfg).eval()
    with torch.no_grad():
        out = model(ids, cache=DynamicCache(config=cfg), use_cache=True)
    nbytes, baris = ukur(out.cache)
    T, L = ids.shape[1], cfg.num_hidden_layers
    print(f"layer 0: {baris[0][0]} 'keys' {baris[0][1]} (laten) 'values' {baris[0][2]} (kunci RoPE bersama)")
    print(f"elemen per token per layer: {nbytes // 4 // T // L} = kv_lora_rank + qk_rope_head_dim = {16 + 8}")
    print(f"MHA berdimensi sama: 4 head x (K 16+8 + V 16) = {4 * (16 + 8) + 4 * 16} elemen per token per layer")


def bagian_5(args) -> None:
    print("\n== 5. Rumus untuk model nyata (config.json resmi, 24 Des 2026) ==")
    T, dt, B = args.T, args.dtype, args.batch
    print(f"T = {T:,} token, cache {dt}, batch {B}")
    print(f"{'model':<17}{'B/token':>10}{'cache GiB':>11}{'bobot bf16 GiB':>16}{'T* (impas)':>13}  catatan")
    for key in ([args.model] if args.model else PRESET):
        p = PRESET[key]
        per_tok = cache_bytes(p, 1, dt, 1, abaikan_jendela=True)        # token baru masuk ke semua layer
        tot = cache_bytes(p, T, dt, B)
        w = p["param"] * 2 if p["param"] else None                      # bobot bf16 (asumsi, bukan format rilis)
        if w is None:
            t_star = "-"
        else:
            ts = t_impas(p, w, dt, B)
            t_star = "tidak pernah" if ts is None else f"{ts:,.0f}"
        cat = "melewati konteks resmi" if T > p["ctx"] else ""
        print(f"{p['nama']:<17}{per_tok:>10,.0f}{tot / GIB:>11.3f}{(w / GIB if w else float('nan')):>16.2f}{t_star:>13}  {cat}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=sorted(PRESET), default=None, help="satu preset saja (default: semua)")
    ap.add_argument("--T", type=int, default=131072)
    ap.add_argument("--dtype", choices=sorted(BYTES), default="bf16")
    ap.add_argument("--batch", type=int, default=1)
    args = ap.parse_args()
    ids = torch.randint(0, 512, (1, 100))
    bagian_1_dan_2(ids)
    bagian_3(ids)
    bagian_4(ids)
    bagian_5(args)


if __name__ == "__main__":
    main()
