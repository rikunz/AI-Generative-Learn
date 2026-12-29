r"""Bedah GPT-2 small langkah demi langkah: dari config.json ke 124.439.808, lalu ke 137.022.720 di metadata.

Modul M20 · tingkat verifikasi: [dijalankan] · butuh konfig/gpt2-small.json dan .header.json.
"""
from _bedah import baris, cek, fisik, muat, muat_header

r = muat("gpt2-small")
c = r["config"]
V, T, d, L = c["vocab_size"], c["n_positions"], c["n_embd"], c["n_layer"]
f = c.get("n_inner") or 4 * d      # field n_inner tidak ada di berkas (GPT2Config: None) → 4d dari kode GPT-2
print(f"GPT-2 small: V={V:,} T={T:,} d={d} L={L} n_inner={c.get('n_inner', '<tidak ada di berkas>')} -> d_ff={f:,}  (sha {r['sha'][:7]})")

attn = (d * 3 * d + 3 * d) + (d * d + d)        # c_attn (Q,K,V sekaligus) + c_proj, semua berbias
ffn = (d * f + f) + (f * d + d)                 # c_fc + c_proj
ln = 2 * (d + d)                                # ln_1, ln_2: bobot + bias
blok = attn + ffn + ln
cek("attention per blok = 4d^2 + 4d", attn, 4 * d * d + 4 * d)
cek("FFN per blok = 8d^2 + 5d", ffn, 8 * d * d + 5 * d)
cek("satu blok = 12d^2 + 13d", blok, 7_087_872)

wte, wpe, ln_f = V * d, T * d, 2 * d
total = wte + wpe + L * blok + ln_f
print(baris("wte (embedding token, tied dengan lm_head)", wte, total))
print(baris("wpe (embedding posisi)", wpe, total))
print(baris(f"{L} blok", L * blok, total))
print(baris("ln_f", ln_f, total))
cek("total parameter", total, 124_439_808)

# header resmi: cari tensor yang bukan parameter
h = muat_header("gpt2-small")
buf = sum(fisik(s) * n for name, dt, s, n in h["grup"] if name == "h.N.attn.bias")
shp = [s for name, dt, s, n in h["grup"] if name == "h.N.attn.bias"][0]
print(f"  buffer h.N.attn.bias: {L} tensor berbentuk {shp} (mask causal)")
cek("buffer = L x T x T", buf, L * T * T)
cek("parameter + buffer = header = API", total + buf, r["safetensors_total"])
