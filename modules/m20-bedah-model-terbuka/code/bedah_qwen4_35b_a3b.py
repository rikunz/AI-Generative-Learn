r"""Bedah Qwen4-35B-A3B (Apache-2.0) dari header safetensors: hibrida 2026 + tabel n-gram + MTP + vision.

Modul M20 · tingkat verifikasi: [dijalankan] · butuh konfig/qwen4-35b-a3b.json dan .header.json.
Rumus "gaya Llama" tidak berlaku di sini (Gated DeltaNet, sparse attention ber-indexer, residual bergerbang,
tabel n-gram), jadi komponen dijumlahkan langsung dari shape tensor resmi.
"""
import math

from _bedah import baris, cek, kelompok, muat, muat_header, teks

r = muat("qwen4-35b-a3b")
t = teks(r["config"])
print(f"Qwen4-35B-A3B (sha {r['sha'][:7]}): d={t['hidden_size']} L={t['num_hidden_layers']} "
      f"E={t['num_experts']} top-{t['num_experts_per_tok']} V={t['vocab_size']:,}")

# urutan aturan penting: pola yang lebih khusus dulu
ATURAN = [
    (r"^lm_head", "lm_head (untied)"),
    (r"embed_tokens", "embedding token"),
    (r"^mtp\.", "MTP (1 layer)"),
    (r"\.visual\.", "vision encoder"),
    (r"ple_embedding\.(layer_multipliers|ngram_heads_)", "BUFFER konstanta hash n-gram (I64)"),
    (r"ngram_embedding\.shard_", "tabel n-gram"),
    (r"\.ple\.", "proyeksi & gerbang n-gram"),
    (r"mlp\.experts\.", "expert routed"),
    (r"shared_expert", "shared expert (+ gerbang)"),
    (r"mlp\.gate\.weight", "router"),
    (r"hyper_connection", "residual bergerbang (4 cabang)"),
    (r"self_attn\.indexer", "indexer sparse attention"),
    (r"self_attn\.", "Qwen Sparse Attention (10 layer)"),
    (r"linear_attn\.", "Gated DeltaNet (30 layer)"),
]
h = muat_header("qwen4-35b-a3b")
komp, sisa = kelompok(h, ATURAN)
assert not sisa, f"tensor tanpa komponen: {sisa[:3]}"
total = sum(komp.values())
for nama, v in sorted(komp.items(), key=lambda kv: -kv[1]):
    print(baris(nama, v, total))
cek("jumlah komponen = safetensors.total API", total, r["safetensors_total"])

# tabel n-gram: 16 kepala berukuran bilangan prima berurutan sesudah ngram_vocab_size_base - 1
def prima(n: int) -> bool:
    return n > 1 and all(n % p for p in range(2, math.isqrt(n) + 1))

base, kepala = t["ngram_vocab_size_base"], 2 * t["heads_per_ngram"]   # bigram + trigram
ukuran, x = [], base - 1
while len(ukuran) < kepala:
    x += 1
    if prima(x):
        ukuran.append(x)
div = t["make_ngram_vocab_size_divisible_by"]
baris_pad = math.ceil(sum(ukuran) / div) * div
dim = t["ple_embed_dim"] // kepala
print(f"  {kepala} kepala prima: {ukuran[0]:,} ... {ukuran[-1]:,}; jumlah {sum(ukuran):,} baris -> dipad ke kelipatan {div}: {baris_pad:,}")
print(f"  {t['split_ngram_parts']} shard x {baris_pad // t['split_ngram_parts']:,} baris x {dim} dimensi; disuntikkan di layer {t['ple_layer_ids']}")
cek("tabel n-gram = baris x dimensi", komp["tabel n-gram"], baris_pad * dim)

backbone = total - komp["tabel n-gram"] - komp["proyeksi & gerbang n-gram"] - komp["BUFFER konstanta hash n-gram (I64)"] \
    - komp["MTP (1 layer)"] - komp["vision encoder"]
cek("backbone teks (tanpa n-gram, MTP, vision) ~ '35B'", backbone, 35_016_578_176)
aktif = (backbone - komp["expert routed"] - komp["embedding token"]) \
    + komp["expert routed"] * t["num_experts_per_tok"] // t["num_experts"] + komp["proyeksi & gerbang n-gram"]
cek("aktif per token (tanpa lookup embedding/n-gram, MTP, vision) ~ '3B'", aktif, 3_323_425_920)
print(f"  porsi tabel n-gram: {100 * komp['tabel n-gram'] / total:.2f}% dari total tersimpan")
