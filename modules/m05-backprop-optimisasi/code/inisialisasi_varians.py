"""inisialisasi_varians.py — Var(z) = n_in Var(w) Var(x) dicek dengan sampel, plus fungsi init PyTorch.

Tingkat verifikasi: [dijalankan] (sampling acak dan satu perkalian matriks; tanpa training).
Jalankan dari folder modul:
    ../../.work/venv/Scripts/python.exe code/inisialisasi_varians.py
"""
import inspect
import math
import torch
import torch.nn as nn

torch.set_num_threads(4)
torch.manual_seed(0)

z = torch.randn(1_000_000)
print(f"E[relu(z)^2] untuk z ~ N(0,1), 10^6 sampel = {torch.relu(z).pow(2).mean().item():.4f} (teori 0,5)")

n = 512
x = torch.randn(2048, n)                                  # 2048 contoh, Var(x) = 1
for nama, std in (("std 1", 1.0), ("Xavier", math.sqrt(2 / (n + n))), ("He", math.sqrt(2 / n)), ("std 0,01", 0.01)):
    W = torch.randn(n, n) * std                           # [out, in]
    zz = x @ W.T
    extra = f" | sesudah ReLU E[a^2] = {torch.relu(zz).pow(2).mean().item():.4f}" if nama == "He" else ""
    print(f"{nama:8s}: Var(z) = {zz.var().item():.4f} (teori {n * std ** 2:.4f}){extra}")

m = 256
w = torch.empty(m, m)
nn.init.xavier_uniform_(w)
print(f"xavier_uniform_  n=256: var = {w.var().item():.4e} (teori 2/(n+n) = {2 / (2 * m):.4e})")
nn.init.kaiming_normal_(w, nonlinearity="relu")
print(f"kaiming_normal_  n=256: var = {w.var().item():.4e} (teori 2/n = {2 / m:.4e})")
lin = nn.Linear(m, m)
print(f"nn.Linear default n=256: var = {lin.weight.var().item():.4e} (teori 1/(3n) = {1 / (3 * m):.4e})")
src = inspect.getsource(nn.Linear.reset_parameters)
print("nn.Linear.reset_parameters memanggil kaiming_uniform_(a=sqrt(5)):", "kaiming_uniform_(self.weight, a=math.sqrt(5))" in src)
g = nn.init.calculate_gain
print(f"calculate_gain: relu {g('relu'):.4f} | tanh {g('tanh'):.4f} | linear {g('linear')} | leaky_relu(0) {g('leaky_relu', 0):.4f}")
print(f"batas Xavier uniform n_in=64, n_out=32: a = sqrt(6/96) = {math.sqrt(6 / 96):.4f}")
