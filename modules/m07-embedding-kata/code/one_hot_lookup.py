"""One-hot × W = mengambil satu baris: nn.Embedding adalah lookup table yang dilatih.  [dijalankan]

Pemakaian (dari folder modul):  python code/one_hot_lookup.py
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(0)
emb = nn.Embedding(6, 3)                       # V = 6 kata, d = 3; bobot awal N(0, 1)
idx = torch.tensor([2, 5, 2])                  # indeks token (harus bilangan bulat)
one_hot = F.one_hot(idx, num_classes=6).float()            # (3, 6): satu angka 1 per baris
print(torch.allclose(one_hot @ emb.weight, emb(idx)))      # perkalian = lookup baris
print(emb(idx).shape, one_hot[0].tolist())

W = torch.tensor([[0.2, -0.1, 0.4], [0.3, 0.5, -0.2]])     # mis. 2 baris vektor pretrained
beku = nn.Embedding.from_pretrained(W)                      # freeze=True bawaan
latih = nn.Embedding.from_pretrained(W, freeze=False)
print(beku.weight.requires_grad, latih.weight.requires_grad)
