r"""Inti hash n-gram Qwen4-35B-A3B dengan fungsi dari kode resmi (potongan yang tampil di Bagian 20.4).

Modul M20 · tingkat verifikasi: [dijalankan] · tanpa unduhan. Uji paritas lengkap: hash_ngram_qwen4.py.
"""
import math, torch
from transformers.models.qwen4_moe.modeling_qwen4_moe import _build_layer_multipliers, _find_nth_prime_after

V, NGRAM, SEED, BASE, HEADS = 248_320, 3, 1234, 10_000_000, 8          # dari config + default kelas (seed)
sizes = [_find_nth_prime_after(BASE - 1, i + 1) for i in range(2 * HEADS)]   # 8 kepala bigram + 8 kepala trigram
offs = [sum(sizes[:i]) for i in range(2 * HEADS)]
m = _build_layer_multipliers(V, NGRAM, 0, SEED)                                # pengali ganjil untuk t, t-1, t-2

a, b, c = (torch.tensor([x]) for x in (1000, 2000, 3000))
bi = a * m[0] ^ b * m[1]                    # bigram: (t, t-1)
tri = bi ^ c * m[2]                         # trigram: (t, t-1, t-2)
rows = [int(torch.remainder(bi, s)) + o for s, o in zip(sizes[:HEADS], offs[:HEADS])]
rows += [int(torch.remainder(tri, s)) + o for s, o in zip(sizes[HEADS:], offs[HEADS:])]
print(sizes[0], sizes[-1], math.ceil(sum(sizes) / 512) * 512, m.tolist())
print(int(bi), int(tri), rows[:3], rows[8:11])
