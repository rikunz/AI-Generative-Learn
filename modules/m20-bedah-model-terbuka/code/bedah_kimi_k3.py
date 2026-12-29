r"""Bedah Kimi K3 dengan informasi terbatas: config + dtype API (header tidak diambil).

Modul M20 · tingkat verifikasi: [dijalankan] · butuh konfig/kimi-k3.json.
AutoConfig gagal untuk repo ini (butuh trust_remote_code; kebijakan kursus: tidak dipakai), jadi JSON dibaca mentah.
"""
from _bedah import cek, muat, teks

r = muat("kimi-k3")
t = teks(r["config"])
lac = t["linear_attn_config"]
L = t["num_hidden_layers"]
print(f"Kimi K3 (sha {r['sha'][:7]}, lisensi {r['license']}/{r['license_name']}): L={L} d={t['hidden_size']} "
      f"H={t['num_attention_heads']} V={t['vocab_size']:,}")
print(f"  mixer: {len(lac['kda_layers'])} KDA + {len(lac['full_attn_layers'])} attention penuh (MLA, kv_lora_rank={t['kv_lora_rank']})")
nm = L - t["first_k_dense_replace"]
print(f"  FFN: {t['first_k_dense_replace']} dense (intermediate {t['intermediate_size']:,}) + {nm} MoE: "
      f"{t['num_experts']} expert top-{t['num_experts_per_token']} + {t['num_shared_experts']} shared, "
      f"d_e={t['moe_intermediate_size']:,}, dimensi laten {t['routed_expert_hidden_size']:,}, aktivasi '{t['hidden_act']}'")
print(f"  num_nextn_predict_layers = {t['num_nextn_predict_layers']} (tidak ada MTP di checkpoint)")

p = r["safetensors_parameters"]
cek("jumlah dtype API = safetensors.total", sum(p.values()), r["safetensors_total"])
satu_expert = 3 * t["routed_expert_hidden_size"] * t["moe_intermediate_size"]
massa = nm * t["num_experts"] * satu_expert
cek(f"{nm} x {t['num_experts']} x 3 x {t['routed_expert_hidden_size']} x {t['moe_intermediate_size']} = U8 API", massa, p["U8"])
print("  -> seluruh bobot 4-bit (U8 logis) adalah expert routed")

emb = t["vocab_size"] * t["hidden_size"]
vision_kartu = 401_000_000          # kartu model: vision encoder 401M (angka bulat dari kartu, bukan dari header)
aktif = t["num_experts_per_token"] * nm * satu_expert + p["BF16"] + p["F32"] - emb - vision_kartu
print(f"  PERKIRAAN aktif: 16 x {nm} x {satu_expert:,} + (BF16 + F32 - embedding {emb:,} - vision ~401M) = {aktif:,}")
print("  asumsi: semua bobot BF16/F32 selain embedding masukan dan vision aktif per token (kartu: 104B)")
print("  TIDAK bisa dipastikan tanpa header: pembagian", f"{p['BF16']:,}", "BF16 antara KDA, MLA, shared expert,")
print("  proyeksi laten, router, dan vision encoder.")
