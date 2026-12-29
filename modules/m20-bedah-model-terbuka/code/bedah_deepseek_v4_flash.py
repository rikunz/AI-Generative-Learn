r"""Bedah DeepSeek-V4-Flash (MIT) dari header safetensors dengan aturan hitung logis API Hub.

Modul M20 · tingkat verifikasi: [dijalankan] · butuh konfig/deepseek-v4-flash.json dan .header.json.
Expert disimpan FP4 (dtype I8, dua nilai per byte) + skala F8_E8M0; sisanya FP8/BF16/F32.
"""
from _bedah import baris, cek, fisik, kelompok, logis, muat, muat_header, per_dtype

r = muat("deepseek-v4-flash")
c = r["config"]
print(f"DeepSeek-V4-Flash (sha {r['sha'][:7]}): d={c['hidden_size']} L={c['num_hidden_layers']} "
      f"E={c['n_routed_experts']}+{c['n_shared_experts']} top-{c['num_experts_per_tok']} hash={c['num_hash_layers']}")
cr = c["compress_ratios"]
print(f"  compress_ratios: {len(cr)} entri untuk {c['num_hidden_layers']} layer -> "
      f"rasio 0: {cr[:c['num_hidden_layers']].count(0)}, 4: {cr.count(4)}, 128: {cr.count(128)}; entri terakhir (MTP) = {cr[-1]}")

ATURAN = [
    (r"^embed\.weight", "embedding token"),
    (r"^head\.weight", "lm_head (untied)"),
    (r"^mtp\.", "MTP (1 layer)"),
    (r"\.ffn\.experts\.", "expert routed (FP4)"),
    (r"\.ffn\.shared_experts\.", "shared expert"),
    (r"\.ffn\.gate\.tid2eid", "BUFFER tabel hash token->expert (I64)"),
    (r"\.ffn\.gate\.", "router (+ bias koreksi)"),
    (r"\.attn\.indexer\.", "indexer (layer CSA)"),
    (r"\.attn\.compressor\.", "kompresor KV (CSA/HCA)"),
    (r"\.attn\.", "attention (1 KV head laten)"),
    (r"hc_", "mHC (hyper-connection)"),
    (r"norm\.weight$", "norm"),
]
h = muat_header("deepseek-v4-flash")
fis = per_dtype(h)
print(f"  header fisik per dtype: {fis}")
komp, sisa = kelompok(h, ATURAN)
assert not sisa, f"tensor tanpa komponen: {sisa[:3]}"
total = sum(komp.values())
for nama, v in sorted(komp.items(), key=lambda kv: -kv[1]):
    print(baris(nama, v, total))
cek("total logis = safetensors.total API", total, r["safetensors_total"])
skala = sum(fisik(s) * n for name, dt, s, n in h["grup"] if dt == "F8_E8M0")
print(f"  skala kuantisasi F8_E8M0 (tidak dihitung API): {skala:,}")
cek("I8 logis = 2 x I8 header", 2 * fis["I8"], r["safetensors_parameters"]["I8"])
cek("buffer tid2eid = 3 x 129.280 x 6", komp["BUFFER tabel hash token->expert (I64)"], 3 * 129_280 * 6)
cek("MTP", komp["MTP (1 layer)"], 6_610_048_891)
main = total - komp["MTP (1 layer)"]
cek("model utama (vendor: '284B')", main, 284_334_567_511)
k, E = c["num_experts_per_tok"], c["n_routed_experts"]
aktif = main - komp["embedding token"] - komp["BUFFER tabel hash token->expert (I64)"] - komp["expert routed (FP4)"] * (E - k) // E
cek("aktif (tanpa lookup embedding/hash, tanpa MTP; vendor: '13B')", aktif, 13_270_101_591)
byte = sum(fisik(s) * n * {"F32": 4, "BF16": 2, "I64": 8}.get(dt, 1) for name, dt, s, n in h["grup"])
print(f"  byte fisik dari header: {byte:,}")
