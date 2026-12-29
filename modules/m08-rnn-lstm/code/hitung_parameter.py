"""hitung_parameter.py — rumus jumlah parameter RNN, GRU, LSTM (PyTorch, dua bias) dicocokkan dengan sum(p.numel()).

[dijalankan] Python 3.12 + torch 2.16.0+cpu di .work/venv, ±3 detik. Hanya membuat modul berbobot acak, tanpa training.
Juga: rumus parameter NPLM Bengio dkk. (2003) untuk konfigurasi AP News dan untuk lab-nplm.

Jalankan dari folder modul:
    ../../.work/venv/Scripts/python.exe code/hitung_parameter.py
"""
import warnings

import torch
import torch.nn as nn

torch.set_num_threads(4)
warnings.filterwarnings("ignore", message="LSTM with projections")   # peringatan oneDNN di CPU (lihat teks)


def numel(m):
    return sum(p.numel() for p in m.parameters())


def rumus(d, h, gate, L=1, D=1, p=0):
    """gate = 1 (RNN), 3 (GRU), 4 (LSTM). Layer >= 2 menerima D*h (atau D*p bila proyeksi) sebagai input."""
    tot = 0
    for l in range(L):
        din = d if l == 0 else D * (p or h)
        hout = p or h
        tot += D * (gate * h * din + gate * h * hout + 2 * gate * h + (p * h if p else 0))
    return tot


for d, h in [(10, 20), (88, 64), (300, 512)]:
    for nama, cls, g in [("RNN", nn.RNN, 1), ("GRU", nn.GRU, 3), ("LSTM", nn.LSTM, 4)]:
        m = cls(d, h)
        print(f"{nama:4s}(d={d:3d}, h={h:3d}): numel {numel(m):>9,}  rumus {rumus(d, h, g):>9,}")
print(f"LSTM(10, 20, proj_size=5): numel {numel(nn.LSTM(10, 20, proj_size=5)):,}  rumus {rumus(10, 20, 4, p=5):,}")
for nama, cls, g in [("RNN", nn.RNN, 1), ("GRU", nn.GRU, 3), ("LSTM", nn.LSTM, 4)]:
    m = cls(10, 20, num_layers=2, bidirectional=True)
    print(f"{nama:4s}(10, 20, num_layers=2, bidirectional): numel {numel(m):,}  rumus {rumus(10, 20, g, L=2, D=2):,}")
print("nama dan bentuk LSTM(10, 20, proj_size=5):", [(k, tuple(v.shape)) for k, v in nn.LSTM(10, 20, proj_size=5).named_parameters()])
try:
    nn.LSTM(10, 20, proj_size=20)
except ValueError as e:
    print("proj_size = hidden_size ->", type(e).__name__ + ":", e)

# NPLM Bengio dkk. (2003): |V|(1 + nm + h) + h(1 + (n-1)m), n = panjang n-gram (konteks n-1), dengan direct connections
V, n, m, H = 17964, 6, 100, 60
print(f"NPLM AP News (|V|={V}, n={n}, m={m}, h={H}, direct): {V * (1 + n * m + H) + H * (1 + (n - 1) * m):,} parameter")
# NPLM lab (tanpa direct connections): Vm + (n-1)mH + H + HV + V
for ctx, m, H in [(3, 8, 64), (6, 8, 64), (6, 16, 64), (1, 2, 64)]:
    V = 88
    print(f"NPLM lab konteks {ctx}, m={m:2d}, H={H}: {V * m + ctx * m * H + H + H * V + V:,} parameter")
