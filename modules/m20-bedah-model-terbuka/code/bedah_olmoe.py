r"""Latihan terpandu: OLMoE-1B-7B-0924 (Apache-2.0, AI2) dari config sampai 6.919.161.856.

Modul M20 · tingkat verifikasi: [dijalankan] · butuh konfig/olmoe-1b-7b.json.
"""
from _bedah import cek, muat

r = muat("olmoe-1b-7b")
c = r["config"]
d, L, H, K = c["hidden_size"], c["num_hidden_layers"], c["num_attention_heads"], c["num_key_value_heads"]
E, k, fe, V = c["num_experts"], c["num_experts_per_tok"], c["intermediate_size"], c["vocab_size"]
hd = d // H
print(f"(b) field: d={d} L={L} H={H} K={K} (MHA) E={E} top-{k} d_e={fe} V={V:,} tied={c['tie_word_embeddings']}")
print(f"(c) menara: {L} x [attention penuh MHA + MoE {E}/{k}]")
attn = d * H * hd + 2 * d * K * hd + H * hd * d
qk = H * hd + K * hd                       # QK-norm atas seluruh proyeksi (bukan per head)
router, expert, norms = E * d, 3 * d * fe, 2 * d
per = attn + qk + router + E * expert + norms
print(f"(d) per layer: attention {attn:,} + QK-norm {qk:,} + router {router:,} + {E} expert x {expert:,} + norm {norms:,}")
cek("per layer", per, 419_569_664)
total = L * per + 2 * V * d + d
cek("(e) total = safetensors.total API", total, r["safetensors_total"])
aktif = L * (attn + qk + router + k * expert + norms) + V * d + d
cek("(f) aktif tanpa embedding masukan", aktif, 1_178_994_688)
print(f"    aktif dengan embedding masukan: {aktif + V * d:,}")
cek("jebakan: tanpa QK-norm hitungan kurang", total - L * qk, total - 65_536)
