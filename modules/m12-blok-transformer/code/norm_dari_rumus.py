r"""LayerNorm dan RMSNorm dari rumus, dicocokkan dengan torch.nn.LayerNorm / torch.nn.RMSNorm.

Modul M12 · bagian s-normalisasi · vektor uji yang sama dengan lab-norm.
Tingkat verifikasi: [dijalankan] (< 5 detik CPU).

Pemakaian (dari folder modul):  python code/norm_dari_rumus.py
"""
import torch

torch.set_printoptions(precision=6)


def layer_norm(x, g=1.0, b=0.0, eps=1e-5):
    mu = x.mean(-1, keepdim=True)
    var = ((x - mu) ** 2).mean(-1, keepdim=True)          # penaksir bias (pembagi d), bukan d − 1
    return g * (x - mu) / torch.sqrt(var + eps) + b       # eps DI DALAM akar


def rms_norm(x, g=1.0, eps=1e-5):
    return g * x / torch.sqrt((x * x).mean(-1, keepdim=True) + eps)


x = torch.tensor([1.0, 2.0, 3.0, 4.0], dtype=torch.float64)
ln = torch.nn.LayerNorm(4, eps=1e-5, dtype=torch.float64)
rn = torch.nn.RMSNorm(4, eps=1e-5, dtype=torch.float64)
print("LayerNorm [1,2,3,4]:", layer_norm(x))
print("RMSNorm   [1,2,3,4]:", rms_norm(x))
print("selisih vs nn.LayerNorm / nn.RMSNorm:", (layer_norm(x) - ln(x)).abs().max().item(), (rms_norm(x) - rn(x)).abs().max().item())
print("keluaran LN: rata-rata", round(layer_norm(x).mean().item(), 9), "| rata-rata kuadrat", round((layer_norm(x) ** 2).mean().item(), 6))

for nama, v in [("×10 ", x * 10), ("+10 ", x + 10), ("konstan", torch.full((4,), 3.0, dtype=torch.float64))]:
    print(f"{nama}: LN {layer_norm(v).numpy().round(6)}  RMS {rms_norm(v).numpy().round(6)}")

g, b = torch.tensor([1.0, 2.0, 0.5, 1.0], dtype=torch.float64), torch.tensor([0.0, 0.0, 1.0, -1.0], dtype=torch.float64)
print("dengan γ, β: LN", layer_norm(x, g, b).numpy().round(6), "| RMS (tanpa β)", rms_norm(x, g).numpy().round(6))

# ε mengubah hasil pada vektor kecil; nn.RMSNorm(eps=None) TIDAK memakai 1e-5/1e-6 dari config
kecil = torch.tensor([1e-4, -2e-4, 3e-4, 0.0])
for eps in (1e-5, 1e-6, None):
    print(f"RMSNorm float32 eps={eps}: komponen pertama {torch.nn.RMSNorm(4, eps=eps)(kecil)[0].item():.4f}")
print("torch.finfo(torch.float32).eps =", torch.finfo(torch.float32).eps)
print("parameter: LayerNorm(768) =", sum(p.numel() for p in torch.nn.LayerNorm(768).parameters()),
      "| LayerNorm(768, bias=False) =", sum(p.numel() for p in torch.nn.LayerNorm(768, bias=False).parameters()),
      "| RMSNorm(768) =", sum(p.numel() for p in torch.nn.RMSNorm(768).parameters()))
