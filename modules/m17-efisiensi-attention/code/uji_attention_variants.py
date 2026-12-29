"""uji_attention_variants.py — uji kesetaraan project/llm_mini/attention_variants.py (M17).

Tingkat verifikasi: [smoke] uji forward saja, tanpa training, < 10 detik CPU. Keluar dengan kode 1 bila ada uji gagal.
Jalankan dari folder modul (modules/m17-efisiensi-attention/):
    ..\\..\\.work\\venv\\Scripts\\python.exe code\\uji_attention_variants.py

Yang diuji (research/R17 §4.5, ditambah jalur RoPE dan cache):
 1. GQA dengan n_kv_head = n_head (bobot disalin dari CausalSelfAttention M10) identik dengan MHA: selisih 0.
 2. Elemen cache per token per layer untuk 8 / 4 / 2 / 1 KV head: 128 / 64 / 32 / 16; kind "mqa" memaksa 1 KV head.
 3. Sliding window dengan W >= T identik dengan causal penuh.
 4. Decode token demi token dengan rolling buffer W slot = forward penuh berjendela (pembulatan float32 saja).
 5. MLA: jalur naif (K, V dibangun ulang dari laten) = jalur "absorb" (skor langsung terhadap laten).
 6. MLA dengan cache laten: decode token demi token = forward penuh; cache hanya d_c + d_rope angka per token.
 7. GQA lewat SDPA enable_gqa = jalur eksplisit repeat_interleave.
 8. kv_cache_bytes untuk Llama 3.1 8B pada 131.072 token = 17.179.869.184 byte (16 GiB).
"""
from __future__ import annotations

import sys
import time
from pathlib import Path
from types import SimpleNamespace

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "project"))
from llm_mini.attention import CausalSelfAttention            # noqa: E402  (M10)
from llm_mini.attention_variants import VariantAttention, kv_cache_bytes, sliding_window_mask  # noqa: E402
from llm_mini.rope import build_rope_cache                     # noqa: E402  (M11)

torch.set_num_threads(4)
torch.manual_seed(0)
GAGAL = []


def cek(nama: str, nilai: float, batas: float) -> None:
    ok = nilai <= batas
    print(f"{'OK  ' if ok else 'GAGAL'} {nama}: {nilai:.3g} (batas {batas:g})")
    if not ok:
        GAGAL.append(nama)


def main() -> int:
    t0 = time.perf_counter()
    d, H, T = 64, 8, 12
    x = torch.randn(2, T, d)
    cos, sin = build_rope_cache(64, d // H)

    # 1. GQA(n_kv = H) = MHA milik M10, dengan dan tanpa RoPE
    cfg = SimpleNamespace(n_embd=d, n_head=H, n_kv_head=H, bias=False, dropout=0.0)
    mha = CausalSelfAttention(cfg).eval()
    var = VariantAttention(d, H, H, kind="gqa").eval()
    var.load_state_dict(mha.state_dict())
    with torch.no_grad():
        cek("uji 1  GQA(n_kv=H) vs CausalSelfAttention, tanpa RoPE: max|selisih|", (var(x) - mha(x)).abs().max().item(), 0.0)
        r = (cos[:T], sin[:T])
        cek("uji 1b GQA(n_kv=H) vs CausalSelfAttention, dengan RoPE: max|selisih|", (var(x, rope=r) - mha(x, rope=r)).abs().max().item(), 0.0)

    # 2. ukuran cache per token per layer
    for kv in (8, 4, 2, 1):
        e = VariantAttention(d, H, kv, kind="gqa").cache_elements_per_token()
        print(f"     uji 2  n_kv={kv}: elemen cache/token/layer = {e}")
        cek(f"uji 2  n_kv={kv} sesuai 2*n_kv*hd", abs(e - 2 * kv * (d // H)), 0)
    cek("uji 2b kind='mqa' memaksa n_kv_head = 1", abs(VariantAttention(d, H, 8, kind="mqa").n_kv_head - 1), 0)

    # 3. jendela >= T = causal penuh
    full = VariantAttention(d, H, 4, kind="gqa").eval()
    swa = VariantAttention(d, H, 4, kind="swa", window=T).eval()
    swa.load_state_dict(full.state_dict())
    with torch.no_grad():
        cek("uji 3  SWA(W=T) vs penuh: max|selisih|", (swa(x) - full(x)).abs().max().item(), 0.0)

    # 4. rolling buffer W slot: decode token demi token = forward penuh berjendela (dengan RoPE)
    W = 4
    swa4 = VariantAttention(d, H, 2, kind="swa", window=W).eval()
    with torch.no_grad():
        y_full = swa4(x[:1], rope=(cos[:T], sin[:T]))
        cache = swa4.new_cache(1)                                   # (1, 2, W, hd): rolling buffer
        outs = [swa4(x[:1, t:t + 1], rope=(cos[t:t + 1], sin[t:t + 1]), cache=cache, start_pos=t) for t in range(T)]
        y_dec = torch.cat(outs, 1)
        cek(f"uji 4  SWA decode bergulir (W={W}, buffer {cache[0].shape[2]} slot) vs forward penuh: max|selisih|",
            (y_dec - y_full).abs().max().item(), 1e-6)
        cache2 = swa4.new_cache(1)                                  # prefill 5 token lalu decode sisanya
        y_a = swa4(x[:1, :5], rope=(cos[:5], sin[:5]), cache=cache2, start_pos=0)
        y_b = torch.cat([swa4(x[:1, t:t + 1], rope=(cos[t:t + 1], sin[t:t + 1]), cache=cache2, start_pos=t) for t in range(5, T)], 1)
        cek("uji 4b SWA prefill 5 + decode vs forward penuh: max|selisih|", (torch.cat([y_a, y_b], 1) - y_full).abs().max().item(), 1e-6)
    m = sliding_window_mask(5, 5, 3).int().tolist()
    print("     mask jendela W=3, T=5 (baris = query):", m)

    # 5. MLA naif vs absorb (dengan RoPE pada jalur posisi d_rope)
    mla = VariantAttention(d, H, kind="mla", latent_dim=16).eval()
    cr, sr = build_rope_cache(64, mla.d_rope)
    with torch.no_grad():
        y_naif = mla(x, rope=(cr[:T], sr[:T]))
        mla.absorb = True
        y_abs = mla(x, rope=(cr[:T], sr[:T]))
        mla.absorb = False
        cek("uji 5  MLA naif vs absorb: max|selisih|", (y_naif - y_abs).abs().max().item(), 1e-6)
    print(f"     uji 5  cache MLA/token/layer = {mla.cache_elements_per_token()} (d_c 16 + d_rope {mla.d_rope})"
          f" vs MHA {VariantAttention(d, H, H, kind='mha').cache_elements_per_token()}")

    # 6. MLA dengan cache laten: decode token demi token = forward penuh
    with torch.no_grad():
        cache = mla.new_cache(2, T)
        y_dec = torch.cat([mla(x[:, t:t + 1], rope=(cr[t:t + 1], sr[t:t + 1]), cache=cache, start_pos=t) for t in range(T)], 1)
        cek("uji 6  MLA decode dengan cache laten vs forward penuh: max|selisih|", (y_dec - y_naif).abs().max().item(), 1e-6)
        print(f"     uji 6  isi cache: laten {tuple(cache[0].shape)} + kunci RoPE {tuple(cache[1].shape)}")

    # 7. SDPA enable_gqa = jalur eksplisit
    g = VariantAttention(d, H, 2, kind="gqa").eval()
    with torch.no_grad():
        y1 = g(x); y2, att = g(x, return_attn=True)
        cek("uji 7  GQA SDPA(enable_gqa) vs repeat_interleave eksplisit: max|selisih|", (y1 - y2).abs().max().item(), 1e-6)
        print(f"     uji 7  bobot attention: {tuple(att.shape)} = 8 pola berbeda walau hanya 2 KV head")

    # 8. rumus memori
    nb = kv_cache_bytes(32, 8, 128, 131072)
    print(f"     uji 8  Llama 3.1 8B, 131.072 token, bf16: {nb:,} byte = {nb / 2**30:g} GiB")
    cek("uji 8  kv_cache_bytes Llama 3.1 8B = 17.179.869.184", abs(nb - 17_179_869_184), 0)

    print(f"\n{'SEMUA LOLOS' if not GAGAL else 'GAGAL: ' + ', '.join(GAGAL)} ({time.perf_counter() - t0:.2f} s)")
    return 1 if GAGAL else 0


if __name__ == "__main__":
    sys.exit(main())
