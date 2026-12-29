r"""Bedah gpt-oss-20b (Apache-2.0): MoE kecil dengan bias, attention sink, dan bobot expert MXFP4.

Modul M20 · tingkat verifikasi: [dijalankan] · butuh konfig/gpt-oss-20b.json dan .header.json.
"""
from _bedah import baris, cek, fisik, muat, muat_header, per_dtype

r = muat("gpt-oss-20b")
c = r["config"]
d, L, H, K, hd = c["hidden_size"], c["num_hidden_layers"], c["num_attention_heads"], c["num_key_value_heads"], c["head_dim"]
E, k, fe, V = c["num_local_experts"], c["num_experts_per_tok"], c["intermediate_size"], c["vocab_size"]
print(f"gpt-oss-20b: d={d} L={L} H={H} K={K} d_h={hd} E={E} top-{k} d_e={fe} V={V:,}  (sha {r['sha'][:7]})")
print(f"  layer_types: {c['layer_types'][:4]} ... sliding_window={c['sliding_window']}")

attn = (d * H * hd + H * hd) + 2 * (d * K * hd + K * hd) + (H * hd * d + d)   # q,k,v,o semuanya berbias
sink, norms, router = H, 2 * d, E * d + E
expert = (d * 2 * fe + 2 * fe) + (fe * d + d)                                   # gate_up (2 x d_e) + down, berbias
per_layer = attn + sink + norms + router + E * expert
cek("attention + bias per layer", attn, 26_550_080)
cek("satu expert (gate_up + down + bias)", expert, 24_891_840)
cek("per layer", per_layer, 823_186_976)
total = L * per_layer + 2 * V * d + d
cek("total = safetensors.total API", total, r["safetensors_total"])
aktif = L * (attn + sink + norms + router + k * expert) + V * d + d
cek("aktif (tanpa embedding masukan)", aktif, 3_608_307_264)
print(f"  aktif dengan embedding masukan: {aktif + V * d:,}")

tanpa_bias = total - L * ((H * hd + 2 * K * hd + d) + E + E * (2 * fe + d)) - L * sink
print(f"  rumus tanpa bias dan sink: {tanpa_bias:,}  (kurang {total - tanpa_bias:,})")

# header fisik: blok MXFP4 (U8) + skala (U8, *_scales) + BF16 sisanya
h = muat_header("gpt-oss-20b")
fis = per_dtype(h)
nilai_fp4 = L * E * (d * 2 * fe + fe * d)
print(baris("nilai FP4 logis (bobot expert)", nilai_fp4))
blok = sum(fisik(s) * n for name, dt, s, n in h["grup"] if name.endswith("_blocks"))
skala = sum(fisik(s) * n for name, dt, s, n in h["grup"] if name.endswith("_scales"))
cek("byte blok = nilai / 2 (dua nilai 4-bit per byte)", blok, nilai_fp4 // 2)
cek("byte skala = nilai / 32 (1 skala per blok 32)", skala, nilai_fp4 // 32)
cek("U8 header = blok + skala", fis["U8"], blok + skala)
cek("BF16 header = BF16 API", fis["BF16"], r["safetensors_parameters"]["BF16"])
bias_sink = sum(fisik(s) * n for name, dt, s, n in h["grup"] if name.endswith("_bias") or name.endswith("bias") or name.endswith("sinks"))
cek("tensor *bias + sinks di header", bias_sink, 6_829_824)
print(f"  header fisik total {sum(fis.values()):,} vs API logis {r['safetensors_total']:,}")
mem = nilai_fp4 * 0.53125 + fis["BF16"] * 2
print(f"  memori bobot ~ {nilai_fp4:,} x 0,53125 B + {fis['BF16']:,} x 2 B = {mem / 1e9:.2f} GB")
