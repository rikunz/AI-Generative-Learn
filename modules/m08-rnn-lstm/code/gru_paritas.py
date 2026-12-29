"""gru_paritas.py — vektor uji paritas untuk mesin GRU JavaScript di lab-char-rnn (VAI.m08.selftest).

[dijalankan] Python 3.12 + torch 2.16.0+cpu di .work/venv, ±3 detik. Tidak ada training: satu forward/backward dan
satu langkah Adam pada batch tetap, float64.
Library lab kursus belum punya NN.rnn, jadi labs.js M08 memuat GRU + BPTT sendiri. Skrip ini membangun nn.GRU + nn.Linear
dengan bobot yang dibangkitkan PERSIS seperti di browser, lalu mencetak angka yang harus direproduksi JavaScript:
  bobot  U(-1/sqrt(H), 1/sqrt(H)) = (2u - 1)/sqrt(H) dari Rng(8) (mulberry32), urutan:
         weight_ih (3H x V), weight_hh (3H x H), bias_ih (3H), bias_hh (3H), Linear.weight (V x H), Linear.bias (V)
  batch  dua potongan teks latih: posisi 0 dan 1000, T = 8 karakter (+1 target)

Jalankan dari folder modul:
    ../../.work/venv/Scripts/python.exe code/gru_paritas.py
"""
import json
import math
import pathlib
import re
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = pathlib.Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "project"))
from llm_mini.rng import Rng  # noqa: E402

torch.set_num_threads(4)
DT = torch.float64
js = (ROOT / "assets" / "models" / "teks-uu28-2014.js").read_text(encoding="utf-8")
teks = json.loads(re.search(r'^\s*text:\s*(".*")\s*$', js, re.M).group(1)).lower().replace("\n", " ").replace('"', "”")
chars = sorted(set(teks))
stoi = {c: i for i, c in enumerate(chars)}
data = torch.tensor([stoi[c] for c in teks])
ntr = int(0.9 * len(data))
V, H, T = len(chars), 48, 8

gru, lin = nn.GRU(V, H, batch_first=True, dtype=DT), nn.Linear(H, V, dtype=DT)
r, k = Rng(8), 1 / math.sqrt(H)
with torch.no_grad():
    for p in [gru.weight_ih_l0, gru.weight_hh_l0, gru.bias_ih_l0, gru.bias_hh_l0, lin.weight, lin.bias]:
        flat = torch.tensor([(2 * r.uniform() - 1) * k for _ in range(p.numel())], dtype=DT)
        p.copy_(flat.view_as(p))
params = [gru.weight_ih_l0, gru.weight_hh_l0, gru.bias_ih_l0, gru.bias_hh_l0, lin.weight, lin.bias]
print("W_ih[0, 0..1] =", [round(v, 9) for v in gru.weight_ih_l0[0, :2].tolist()], " b_o[47] =", round(lin.bias[47].item(), 9))

seqs = torch.stack([data[0:T + 1], data[1000:1000 + T + 1]])
x, y = seqs[:, :T], seqs[:, 1:]


def loss_of():
    o, _ = gru(F.one_hot(x, V).to(DT))
    return F.cross_entropy(lin(o).reshape(-1, V), y.reshape(-1))


L = loss_of()
L.backward()
gn = math.sqrt(sum((p.grad ** 2).sum().item() for p in params))
out = {"loss": L.item(), "grad_norm": gn, "dWhh_00": gru.weight_hh_l0.grad[0, 0].item(),
       "dWih_0_x0": gru.weight_ih_l0.grad[0, x[0, 0]].item(), "dbo_0": lin.bias.grad[0].item()}
nn.utils.clip_grad_norm_(params, 1.0)
opt = torch.optim.Adam(params, lr=0.01)
opt.step()
opt.zero_grad()
with torch.no_grad():
    out["loss_sesudah_1_adam"] = loss_of().item()
    val = data[ntr:ntr + 2049]
    tot, n, h = 0.0, 0, None
    for i in range(0, len(val) - 1 - 256, 256):
        o, h = gru(F.one_hot(val[i:i + 256][None], V).to(DT), h)
        tot += F.cross_entropy(lin(o)[0], val[i + 1:i + 257], reduction="sum").item()
        n += 256
    out["bpc_val2049_sesudah_1_adam"] = tot / n / math.log(2)
for kk, v in out.items():
    print(f"{kk}: {v:.12g}")
