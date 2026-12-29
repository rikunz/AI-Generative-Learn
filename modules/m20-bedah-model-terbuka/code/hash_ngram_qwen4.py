r"""Hash n-gram Qwen4-35B-A3B: kode resmi transformers 5.27.1 vs replika Python murni (acuan lab hash di browser).

Modul M20 · tingkat verifikasi: [dijalankan] · tanpa unduhan bobot; memakai modeling_qwen4_moe.py terpasang dan
config resmi di konfig/qwen4-35b-a3b.json. Dua tingkat uji:
  (1) fungsi bantu resmi (_build_layer_multipliers, _find_nth_prime_after) + komposisi hash, 2.000 triple acak;
  (2) forward kelas resmi Qwen4MoeTextNGramEmbedding, dengan tabel 160.003.584 × 128 diganti modul yang
      mengembalikan indeks baris (tidak ada tabel 20,5 miliar parameter yang dialokasikan).
"""
import json
import math
import random
from pathlib import Path

import torch

torch.set_num_threads(4)
from transformers.models.qwen4_moe.modeling_qwen4_moe import _build_layer_multipliers, _find_nth_prime_after

V, NGRAM, SEED, BASE, HEADS = 248_320, 3, 1234, 10_000_000, 8          # dari config + default kelas (seed)
sizes = [_find_nth_prime_after(BASE - 1, i + 1) for i in range(2 * HEADS)]   # 8 kepala bigram + 8 kepala trigram
offs = [sum(sizes[:i]) for i in range(2 * HEADS)]
m = _build_layer_multipliers(V, NGRAM, 0, SEED)                                # pengali ganjil untuk t, t-1, t-2
print("ukuran kepala:", sizes[0], "...", sizes[-1], "| total", sum(sizes), "-> dipad", math.ceil(sum(sizes) / 512) * 512)
print("pengali:", m.tolist())


def resmi(t0: int, t1: int, t2: int) -> tuple[int, int, list[int]]:
    a, b, c = (torch.tensor([x]) for x in (t0, t1, t2))
    bi = a * m[0] ^ b * m[1]                    # bigram: (t, t-1)
    tri = bi ^ c * m[2]                         # trigram: (t, t-1, t-2)
    rows = [int(torch.remainder(bi, s)) + o for s, o in zip(sizes[:HEADS], offs[:HEADS])]
    rows += [int(torch.remainder(tri, s)) + o for s, o in zip(sizes[HEADS:], offs[HEADS:])]
    return int(bi), int(tri), rows


M = [int(x) for x in m]


def replika(t0: int, t1: int, t2: int) -> tuple[int, int, list[int]]:
    # Untuk token < V, pengali dibatasi (2^63 - 1) // V sehingga t * a < 2^63: tidak ada luapan int64.
    bi = (t0 * M[0]) ^ (t1 * M[1])
    tri = bi ^ (t2 * M[2])
    rows = [bi % s + o for s, o in zip(sizes[:HEADS], offs[:HEADS])] + [tri % s + o for s, o in zip(sizes[HEADS:], offs[HEADS:])]
    return bi, tri, rows


bi, tri, rows = resmi(1000, 2000, 3000)
print("token (t, t-1, t-2) = (1000, 2000, 3000)")
print("  campuran bigram :", bi)
print("  campuran trigram:", tri)
print("  baris kepala 0-2 (bigram) :", rows[:3])
print("  baris kepala 8-10 (trigram):", rows[8:11])
assert replika(1000, 2000, 3000) == (bi, tri, rows)
print("  maks t * a untuk t = V - 1:", max((V - 1) * a for a in M), "< 2^63 =", 2 ** 63)
rng = random.Random(0)
for _ in range(2000):
    toks = [rng.randrange(V) for _ in range(3)]
    assert resmi(*toks) == replika(*toks), toks
print("replika Python = kode resmi untuk 2.000 triple token acak: OK")

# (2) forward kelas resmi. nn.Embedding diganti sementara agar tabel raksasa tidak dialokasikan.
from torch import nn  # noqa: E402
from transformers.models.qwen4_moe import modeling_qwen4_moe as mq  # noqa: E402
from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeTextConfig  # noqa: E402

tc = json.loads((Path(__file__).resolve().parent / "konfig" / "qwen4-35b-a3b.json").read_text(encoding="utf-8"))["config"]["text_config"]
cfg = Qwen4MoeTextConfig(**tc)          # seed tidak ada di config.json → default kelas


class Indeks(nn.Module):
    """Pengganti nn.Embedding: forward mengembalikan indeks baris yang akan dibaca, bukan vektornya."""

    def __init__(self, num_embeddings: int, embedding_dim: int, *a, **k):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(1))      # forward resmi membaca weight.device
        self.num_embeddings, self.embedding_dim = num_embeddings, embedding_dim

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        return ids.unsqueeze(-1)


asli = nn.Embedding
nn.Embedding = Indeks
try:
    ng = mq.Qwen4MoeTextNGramEmbedding(cfg, embedding_dim=cfg.ple_embed_dim, layer_idx=2)
finally:
    nn.Embedding = asli
EOS = cfg.eos_token_id
print(f"kelas resmi: seed {cfg.seed} (default kelas), EOS {EOS}, baris terpad {ng.ngram_embedding.num_embeddings:,} x {ng.ngram_embedding.embedding_dim}")
assert ng.ngram_embedding.num_embeddings == math.ceil(sum(sizes) / 512) * 512
out = ng(torch.tensor([[3000, 2000, 1000]]), cache=None)[0]      # urutan waktu: t-2, t-1, t
assert out[-1].tolist() == rows, out[-1].tolist()
assert out[0].tolist() == replika(3000, EOS, EOS)[2]                # token pertama: konteks sebelumnya = EOS
print("  forward resmi, posisi terakhir = vektor uji; posisi pertama memakai EOS sebagai t-1 dan t-2: OK")
n_pos = 0
for _ in range(200):
    seq = [rng.randrange(V) for _ in range(16)]
    seq = [x if x != EOS else 0 for x in seq]                       # tanpa EOS di tengah agar segmen tidak terpotong
    got = ng(torch.tensor([seq]), cache=None)[0].tolist()
    for i in range(16):
        t1 = seq[i - 1] if i >= 1 else EOS
        t2 = seq[i - 2] if i >= 2 else EOS
        assert got[i] == replika(seq[i], t1, t2)[2], (seq, i)
        n_pos += 1
print(f"replika Python = forward kelas resmi untuk {n_pos:,} posisi (200 urutan acak x 16 token): OK")
