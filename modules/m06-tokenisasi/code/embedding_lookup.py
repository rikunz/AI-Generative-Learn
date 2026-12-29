r"""Token ID → baris tabel embedding: lookup = one-hot × W.  [dijalankan] (tanpa training, < 1 detik)

  .work/venv/Scripts/python.exe -I modules/m06-tokenisasi/code/embedding_lookup.py
"""
import sys

import torch
import torch.nn.functional as F

sys.stdout.reconfigure(encoding="utf-8")
torch.set_num_threads(4)
V, d = 6, 4
W = torch.tensor([[round((i * d + j) / 10 - 1, 1) for j in range(d)] for i in range(V)])   # W_ij = (i·d + j)/10 − 1
ids = torch.tensor([3, 0, 3])
oh = F.one_hot(ids, num_classes=V).float()          # (3, 6): satu angka 1 per baris
print(oh.tolist())
print([[round(x, 1) for x in r] for r in W[ids].tolist()])   # lookup: ambil baris 3, 0, 3
print(torch.equal(oh @ W, W[ids]))                   # one-hot × W = lookup, persis

emb = torch.nn.Embedding(V, d)                       # tabel yang bisa dilatih (rinci di M07)
with torch.no_grad():
    emb.weight.copy_(W)
print(emb(ids).shape, torch.equal(emb(ids), W[ids]), sum(p.numel() for p in emb.parameters()))
try:
    emb(torch.tensor([6]))                           # ID ≥ V
except IndexError as e:
    print("IndexError:", e)
for nama, V_, d_ in [("GPT-2 small", 50257, 768), ("Qwen3-0.6B", 151936, 1024), ("Gemma 4 31B", 262144, 5376)]:
    print(f"{nama:12} V×d = {V_ * d_:,}  · FLOP one-hot×W per token = 2·V·d = {2 * V_ * d_:,}")
