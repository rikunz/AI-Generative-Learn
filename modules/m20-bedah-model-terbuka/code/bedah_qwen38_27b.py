r"""Bedah lengkap Qwen3.8-27B (Apache-2.0): model padat hibrida 2026, rumus dari config dicocokkan dengan header.

Modul M20 · tingkat verifikasi: [dijalankan] · butuh konfig/qwen3.8-27b.json dan .header.json.
Model ini dijanjikan M04 (contoh FFN dan unembedding) untuk dibedah di M20.
"""
from _bedah import baris, cek, kelompok, muat, muat_header, teks

r = muat("qwen3.8-27b")
t = teks(r["config"])
d, L, V, f = t["hidden_size"], t["num_hidden_layers"], t["vocab_size"], t["intermediate_size"]
H, K, hd = t["num_attention_heads"], t["num_key_value_heads"], t["head_dim"]
nk, nv, dk, dv, ck = t["linear_num_key_heads"], t["linear_num_value_heads"], t["linear_key_head_dim"], t["linear_value_head_dim"], t["linear_conv_kernel_dim"]
lt = t["layer_types"]
nfull, nlin = lt.count("full_attention"), lt.count("linear_attention")
print(f"Qwen3.8-27B (sha {r['sha'][:7]}): d={d} L={L} ({nlin} linear + {nfull} full) V={V:,} d_ff={f:,} tied={t['tie_word_embeddings']}")

# attention penuh dengan gerbang keluaran: q_proj selebar 2 x H x d_h (attn_output_gate = true)
full = (2 * H * hd) * d + 2 * (K * hd) * d + d * (H * hd) + 2 * hd
# Gated DeltaNet: qkv (2 x kepala kunci x d_k + kepala nilai x d_v), z, a, b, conv, A_log, dt_bias, norm, out
qkv = 2 * nk * dk + nv * dv
lin = qkv * d + (nv * dv) * d + 2 * nv * d + qkv * ck + 2 * nv + dv + d * (nv * dv)
mlp = 3 * d * f
rumus = {
    "embedding token": V * d, "lm_head (untied)": V * d,
    f"attention penuh ({nfull} layer)": nfull * full, f"Gated DeltaNet ({nlin} layer)": nlin * lin,
    f"FFN SwiGLU ({L} layer)": L * mlp, "norm": L * 2 * d + d,
    "MTP (1 layer)": 2 * d * d + full + mlp + 2 * d + 3 * d,      # fc (d x 2d) + 1 layer penuh + norm
}
ATURAN = [(r"^lm_head", "lm_head (untied)"), (r"embed_tokens", "embedding token"), (r"^mtp\.", "MTP (1 layer)"),
          (r"\.visual\.", "vision encoder"), (r"self_attn\.", f"attention penuh ({nfull} layer)"),
          (r"linear_attn\.", f"Gated DeltaNet ({nlin} layer)"), (r"\.mlp\.", f"FFN SwiGLU ({L} layer)"), (r"norm\.weight$", "norm")]
h = muat_header("qwen3.8-27b")
komp, sisa = kelompok(h, ATURAN)
assert not sisa, sisa[:3]
total = sum(komp.values())
for nama, v in sorted(komp.items(), key=lambda kv: -kv[1]):
    tanda = "" if nama not in rumus else ("  = rumus" if rumus[nama] == v else f"  rumus {rumus[nama]:,}")
    print(baris(nama, v, total) + tanda)
for nama, v in rumus.items():
    cek(f"rumus {nama} = header", v, komp[nama])
cek("total = safetensors.total API", total, r["safetensors_total"])
print(f"  per layer: attention penuh {full:,}; Gated DeltaNet {lin:,}; FFN {mlp:,}")
print(f"  unembedding = {komp['lm_head (untied)']:,} = {komp['lm_head (untied)'] / mlp:.2f} x satu FFN")
print(f"  porsi FFN {100 * komp[f'FFN SwiGLU ({L} layer)'] / total:.1f}% dari total (total termasuk vision encoder)")
