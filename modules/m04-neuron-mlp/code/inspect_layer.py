"""inspect_layer.py — melihat isi layer: named_parameters, forward hook, torchinfo (M04).

Tidak ada training. Jalankan:  python inspect_layer.py
(Di Windows, bila tabel torchinfo tampil rusak: set PYTHONIOENCODING=utf-8.)
"""
import torch
import torch.nn as nn
from torchinfo import summary

torch.manual_seed(0)
model = nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 8), nn.GELU(), nn.Linear(8, 3))

print("== named_parameters (nama, shape, jumlah)")
for nama, p in model.named_parameters():
    print(f"{nama:10s} {str(tuple(p.shape)):8s} {p.numel():4d}  mean={p.mean().item():+.4f} std={p.std().item():.4f}")
print("total:", sum(p.numel() for p in model.parameters()))

rekaman = {}


def buat_hook(nama):
    def hook(modul, args, output):          # signature: hook(module, args, output)
        rekaman[nama] = output.detach().clone()
    return hook


handles = [m.register_forward_hook(buat_hook(n)) for n, m in model.named_children()]

x = torch.randn(256, 4)
y = model(x)                                # memanggil model(x), bukan model.forward(x): hook ikut jalan
for n, a in rekaman.items():
    nol = (a == 0).float().mean().item()
    print(f"modul {n} {type(model[int(n)]).__name__:6s} keluaran {tuple(a.shape)} fraksi nol={nol:.3f}")
mati = (rekaman["1"] == 0).all(dim=0)       # neuron ReLU yang nol untuk semua 256 input
print("neuron ReLU lapis 1 yang mati di batch ini:", mati.nonzero().ravel().tolist())
print("fraksi aktif per neuron ReLU:", [round(v, 2) for v in (rekaman["1"] > 0).float().mean(0).tolist()])
for h in handles:
    h.remove()                              # selalu lepas hook sesudah dipakai

print(summary(model, input_size=(16, 4), col_names=("input_size", "output_size", "num_params", "mult_adds"), verbose=0))
