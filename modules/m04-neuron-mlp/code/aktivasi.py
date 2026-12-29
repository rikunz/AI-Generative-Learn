"""aktivasi.py — nilai dan turunan tujuh fungsi aktivasi lewat autograd float64 (M04).

Mencetak tabel yang dipakai halaman (dan selftest lab-aktivasi), lalu beberapa angka khas:
minimum GELU/SiLU, selisih GELU eksak vs aproksimasi tanh, dan ambang "jenuh"
(turunan < 5% turunan maksimum). Tidak ada training. Jalankan:  python aktivasi.py
"""
import math

import torch
import torch.nn.functional as F

torch.set_num_threads(4)
Z = [-3.0, -1.0, -0.5, 0.0, 0.5, 1.0, 3.0]
FUNGSI = {
    "sigmoid": torch.sigmoid,
    "tanh": torch.tanh,
    "ReLU": F.relu,
    "LeakyReLU(0,01)": lambda z: F.leaky_relu(z, 0.01),
    "GELU eksak": F.gelu,                                  # approximate='none'
    "GELU tanh": lambda z: F.gelu(z, approximate="tanh"),
    "SiLU": F.silu,
}


def nilai_dan_turunan(f, zs):
    z = torch.tensor(zs, dtype=torch.float64, requires_grad=True)
    y = f(z)
    (g,) = torch.autograd.grad(y.sum(), z)                 # turunan elemen demi elemen
    return y.detach(), g


print("z".ljust(18) + "".join(f"{v:>11}" for v in Z))
for nama, f in FUNGSI.items():
    y, g = nilai_dan_turunan(f, Z)
    print(nama.ljust(18) + "".join(f"{v:11.6f}" for v in y.tolist()))
    print((nama + "'").ljust(18) + "".join(f"{v:11.6f}" for v in g.tolist()))

# angka khas pada grid halus
grid = torch.arange(-8.0, 8.0 + 1e-9, 1e-4, dtype=torch.float64)
for nama in ("GELU eksak", "SiLU"):
    y, g = nilai_dan_turunan(FUNGSI[nama], grid.tolist())
    i, k = int(y.argmin()), int(g.argmin())
    print(f"min {nama:10s} = {y[i].item():.6f} di z = {grid[i].item():.4f} | min turunan = {g[k].item():.6f} di z = {grid[k].item():.4f}")
selisih = F.gelu(grid) - F.gelu(grid, approximate="tanh")
j = int(selisih.abs().argmax())
print(f"maks |GELU - GELU_tanh| = {selisih.abs().max().item():.6f} di z = {grid[j].item():.4f} (nilai selisih {selisih[j].item():+.6f})")
print(f"selisih di z = -2,7 dan +2,7: {(F.gelu(torch.tensor([-2.7, 2.7], dtype=torch.float64)) - F.gelu(torch.tensor([-2.7, 2.7], dtype=torch.float64), approximate='tanh')).tolist()}")
a = math.atanh(math.sqrt(0.95))
print(f"ambang jenuh (turunan < 5% maks): tanh |z| > {a:.6f}, sigmoid |z| > {2 * a:.6f}")
