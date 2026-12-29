"""api_rnn.py — perilaku API RNN PyTorch yang sering menjebak, diukur langsung.

[dijalankan] Python 3.12 + torch 2.16.0+cpu di .work/venv, ±3 detik. Tidak ada training.
  1. persamaan LSTM dokumentasi (chunk(4) urutan i, f, g, o) = nn.LSTM;
  2. contoh satu langkah LSTM skalar dengan nn.LSTMCell (angka di Gambar 8.4);
  3. GRU PyTorch vs GRU Cho dkk. 2014 (reset sebelum matriks);
  4. bentuk output, h_n, c_n: batch_first, dua arah, tanpa batch, proj_size;
  5. dropout dengan num_layers = 1;
  6. pad_sequence, pack_padded_sequence, pad_packed_sequence;
  7. inisialisasi U(-1/sqrt(h), 1/sqrt(h)) dan cara memasang bias forget 1;
  8. truncated BPTT tanpa .detach().

Jalankan dari folder modul:
    ../../.work/venv/Scripts/python.exe code/api_rnn.py
"""
import math
import warnings

import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence, pad_sequence

torch.set_num_threads(4)
F64 = torch.float64

print("== 1. Persamaan LSTM dokumentasi vs nn.LSTM ==")
torch.manual_seed(1)
lstm = nn.LSTM(3, 2, dtype=F64)
x = torch.randn(4, 1, 3, dtype=F64)
out, (hn, cn) = lstm(x)
W_ih, W_hh, b = lstm.weight_ih_l0, lstm.weight_hh_l0, lstm.bias_ih_l0 + lstm.bias_hh_l0
h = torch.zeros(2, dtype=F64)
c = torch.zeros(2, dtype=F64)
with torch.no_grad():
    for t in range(4):
        i, f, g, o = (W_ih @ x[t, 0] + W_hh @ h + b).chunk(4)          # urutan blok i, f, g, o
        i, f, g, o = i.sigmoid(), f.sigmoid(), g.tanh(), o.sigmoid()
        c = f * c + i * g
        h = o * c.tanh()
print(f"maks |manual - nn.LSTM|: h {(h - hn[0, 0]).abs().max().item():.1e}, c {(c - cn[0, 0]).abs().max().item():.1e}")

print("\n== 2. Satu langkah LSTM skalar (nn.LSTMCell) ==")
cell = nn.LSTMCell(1, 1, dtype=F64)
with torch.no_grad():
    cell.weight_ih.copy_(torch.tensor([[1.0], [1.0], [1.0], [1.0]]))    # (i, f, g, o)
    cell.weight_hh.copy_(torch.tensor([[-2.0], [2.0], [0.0], [-2.0]]))
    cell.bias_ih.zero_()
    cell.bias_hh.zero_()
    h1, c1 = cell(torch.tensor([[1.0]], dtype=F64), (torch.tensor([[0.5]], dtype=F64), torch.tensor([[0.8]], dtype=F64)))
print(f"x = 1, h0 = 0,5, c0 = 0,8 -> c1 = {c1.item():.6f}, h1 = {h1.item():.6f}")

print("\n== 3. GRU PyTorch vs GRU Cho dkk. 2014 ==")
torch.manual_seed(2)
gru = nn.GRU(3, 4, dtype=F64)
x = torch.randn(6, 1, 3, dtype=F64)
out, hn = gru(x)
Wir, Wiz, Win = gru.weight_ih_l0.chunk(3)                           # urutan blok r, z, n
Whr, Whz, Whn = gru.weight_hh_l0.chunk(3)
bir, biz, bin_ = gru.bias_ih_l0.chunk(3)
bhr, bhz, bhn = gru.bias_hh_l0.chunk(3)
with torch.no_grad():
    hp = torch.zeros(4, dtype=F64)       # rumus dokumentasi PyTorch: r * (W_hn h + b_hn)
    hc = torch.zeros(4, dtype=F64)       # varian Cho 2014: W_hn (r * h)
    for t in range(6):
        xt = x[t, 0]
        r = torch.sigmoid(Wir @ xt + bir + Whr @ hp + bhr)
        z = torch.sigmoid(Wiz @ xt + biz + Whz @ hp + bhz)
        n = torch.tanh(Win @ xt + bin_ + r * (Whn @ hp + bhn))
        hp = (1 - z) * n + z * hp
        r2 = torch.sigmoid(Wir @ xt + bir + Whr @ hc + bhr)
        z2 = torch.sigmoid(Wiz @ xt + biz + Whz @ hc + bhz)
        n2 = torch.tanh(Win @ xt + bin_ + Whn @ (r2 * hc) + bhn)
        hc = (1 - z2) * n2 + z2 * hc
print(f"maks |rumus dokumentasi - nn.GRU| = {(hp - hn[0, 0]).abs().max().item():.1e}")
print(f"maks |varian Cho 2014 - nn.GRU| pada h_6 = {(hc - hn[0, 0]).abs().max().item():.3f}")

print("\n== 4. Bentuk keluaran ==")
torch.manual_seed(0)
x = torch.randn(3, 11, 5)                                           # (N, L, d)
lstm = nn.LSTM(5, 7, num_layers=2, batch_first=True)
out, (hn, cn) = lstm(x)
print("LSTM(5, 7, num_layers=2, batch_first=True), input", tuple(x.shape), "-> output", tuple(out.shape), "h_n", tuple(hn.shape), "c_n", tuple(cn.shape))
print("satu arah: output[:, -1] == h_n[-1]?", torch.allclose(out[:, -1], hn[-1]))
bl = nn.LSTM(5, 7, batch_first=True, bidirectional=True)
out, (hn, cn) = bl(x)
print("dua arah: output", tuple(out.shape), "h_n", tuple(hn.shape))
print("  output[:, -1, 7:] == h_n[1]?", torch.allclose(out[:, -1, 7:], hn[1]), "| output[:, 0, 7:] == h_n[1]?", torch.allclose(out[:, 0, 7:], hn[1]))
o_u, h_u = nn.GRU(5, 7)(torch.randn(11, 5))
print("GRU tanpa batch, input (11, 5) -> output", tuple(o_u.shape), "h_n", tuple(h_u.shape))
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    pl = nn.LSTM(5, 7, proj_size=3, batch_first=True)
    out, (hn, cn) = pl(x)
print("proj_size=3: output", tuple(out.shape), "h_n", tuple(hn.shape), "c_n", tuple(cn.shape))

print("\n== 5. dropout dengan num_layers = 1 ==")
with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter("always")
    nn.LSTM(5, 7, dropout=0.5)
    print("peringatan:", str(w[0].message)[:110], "...")

print("\n== 6. pad / pack ==")
seqs = [torch.tensor([1, 2, 3]), torch.tensor([4, 5]), torch.tensor([6])]
print("pad_sequence (default, T x B):", pad_sequence(seqs).tolist())
print("pad_sequence(batch_first=True, padding_side='left'):", pad_sequence(seqs, batch_first=True, padding_side="left").tolist())
x = pad_sequence([torch.tensor([[1.0], [2.0]]), torch.tensor([[3.0], [4.0], [5.0]])], batch_first=True)   # (2, 3, 1), panjang 2 dan 3
try:
    pack_padded_sequence(x, [2, 3], batch_first=True)
except RuntimeError as e:
    print("enforce_sorted=True, panjang [2, 3] ->", "RuntimeError:", str(e)[:60], "...")
p = pack_padded_sequence(x, torch.tensor([2, 3]), batch_first=True, enforce_sorted=False)
print("PackedSequence: data", p.data.flatten().tolist(), "batch_sizes", p.batch_sizes.tolist(), "sorted_indices", p.sorted_indices.tolist())
torch.manual_seed(3)
rnn = nn.GRU(1, 2, batch_first=True)
out_p, hn_p = rnn(p)
padded, lens = pad_packed_sequence(out_p, batch_first=True)
out_u, hn_u = rnn(x)
print("pad_packed_sequence: lengths", lens.tolist(), "| isi posisi padding", padded[0, 2].tolist())
print("h_n dengan packing == output tanpa packing di token sah terakhir (t=1)?", torch.allclose(hn_p[0, 0], out_u[0, 1]))
print("h_n tanpa packing == output di posisi padding (t=2)?", torch.allclose(hn_u[0, 0], out_u[0, 2]))

print("\n== 7. Inisialisasi dan bias forget ==")
torch.manual_seed(0)
m = nn.LSTM(10, 64)
w = torch.cat([q.flatten() for q in m.parameters()])
print(f"h = 64: batas 1/sqrt(h) = {1 / math.sqrt(64):.3f}, min {w.min().item():.4f}, maks {w.max().item():.4f}, "
      f"varians {w.var().item():.5f} (teori {(1 / 64) / 3:.5f})")
h = m.hidden_size
with torch.no_grad():
    m.bias_ih_l0[h:2 * h].fill_(1.0)                                 # blok forget = baris h..2h-1
    m.bias_hh_l0[h:2 * h].zero_()
print("bias forget efektif (rata-rata) sesudah dipasang:", (m.bias_ih_l0[h:2 * h] + m.bias_hh_l0[h:2 * h]).mean().item())

print("\n== 8. Truncated BPTT tanpa detach ==")
torch.manual_seed(0)
rnn = nn.RNN(4, 8)
h = None
for seg in range(2):
    x = torch.randn(5, 1, 4)
    out, h = rnn(x, h)                     # h dari segmen sebelumnya masih tersambung ke graf lama
    loss = out.pow(2).mean()
    try:
        loss.backward()
        print(f"segmen {seg}: backward OK")
    except RuntimeError as e:
        print(f"segmen {seg}: RuntimeError: {str(e)[:70]}...")
h = None
for seg in range(2):
    x = torch.randn(5, 1, 4)
    out, h = rnn(x, h)
    out.pow(2).mean().backward()
    h = h.detach()                         # state diteruskan, gradien diputus
    print(f"dengan h.detach(): segmen {seg} backward OK")
