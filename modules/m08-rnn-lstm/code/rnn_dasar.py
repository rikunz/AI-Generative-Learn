"""rnn_dasar.py — nn.RNN: jumlah parameter, nama bobot, bentuk keluaran, dan RNN kecil lab-rnn-unroll-3d.

[dijalankan] Python 3.12 + torch 2.16.0+cpu di .work/venv, ±3 detik. Tanpa training.
Bagian kedua memasang bobot lab (Rng(80): W_xh 6×88 = 0,8·normal, lalu W_hh 6×6 = 0,9/√6·normal, bias 0)
ke nn.RNN dan membaca kalimat Bahasa Mini; h_t yang dicetak sama dengan angka di lab dan selftest.

Jalankan dari folder modul:
    ../../.work/venv/Scripts/python.exe code/rnn_dasar.py
"""
import math
import pathlib
import sys

import torch
import torch.nn as nn

ROOT = pathlib.Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "project"))
from llm_mini import bahasa_mini as bm  # noqa: E402
from llm_mini.rng import Rng  # noqa: E402

torch.set_num_threads(4)
torch.manual_seed(0)

rnn = nn.RNN(10, 20)
print("parameter nn.RNN(10, 20):", sum(p.numel() for p in rnn.parameters()))
print([(k, tuple(v.shape)) for k, v in rnn.named_parameters()])
out, h_n = rnn(torch.randn(7, 3, 10))                   # (L, N, d), batch_first=False
print("output", tuple(out.shape), "h_n", tuple(h_n.shape), "| output[-1] == h_n[0]?", torch.allclose(out[-1], h_n[0]))

# RNN lab: h = 6, input one-hot 88 token Bahasa Mini
V, n = len(bm.VOCAB), 6
r = Rng(80)
Wxh = torch.tensor([[0.8 * r.normal() for _ in range(V)] for _ in range(n)], dtype=torch.float64)
Whh = torch.tensor([[0.9 / math.sqrt(n) * r.normal() for _ in range(n)] for _ in range(n)], dtype=torch.float64)
lab = nn.RNN(V, n, dtype=torch.float64)
with torch.no_grad():
    lab.weight_ih_l0.copy_(Wxh)
    lab.weight_hh_l0.copy_(Whh)
    lab.bias_ih_l0.zero_()
    lab.bias_hh_l0.zero_()
print("parameter RNN lab (PyTorch, dua bias):", sum(p.numel() for p in lab.parameters()))
print(f"sigma_max(W_hh) = {torch.linalg.svdvals(Whh)[0].item():.4f}")


def baca(kalimat):
    ids = torch.tensor([bm.VOCAB.index(w) for w in kalimat.split()])
    x = torch.nn.functional.one_hot(ids, V).to(torch.float64)[:, None, :]   # (T, 1, 88)
    with torch.no_grad():
        o, _ = lab(x)
    return o[:, 0, :]                                    # (T, 6): h_1..h_T


H1 = baca("kucing yang makan nasi itu mengeong .")
H2 = baca("anjing yang makan nasi itu menggonggong .")
print("h_1 (kucing):", [round(v, 4) for v in H1[0].tolist()])
print("h_2 (yang)  :", [round(v, 4) for v in H1[1].tolist()])
print("||h_t - h'_t|| kucing vs anjing:", [round(v, 4) for v in (H1 - H2).norm(dim=1).tolist()])
