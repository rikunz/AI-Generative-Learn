"""M36 · Kepala diffusion per token gaya MAR di PyTorch (pola b1).

[introspeksi] Model berbobot acak: satu forward + satu backward untuk mengecek shape dan bahwa
gradien loss diffusion MENGALIR KE z (kondisi dari backbone). TIDAK ADA training: melatih kepala
sungguhan butuh backbone besar, data gambar, dan GPU (CURRICULUM §5).

Struktur mengikuti kode resmi MAR (github.com/LTH14/mar, models/diffloss.py, kelas SimpleMLPAdaLN,
dibaca 26 Des 2026): embedding waktu sinusoidal 256 -> MLP, z diproyeksikan lalu DITAMBAHKAN ke
embedding waktu, d blok residual (LN -> modulasi AdaLN -> Linear -> SiLU -> Linear, dikali gate),
lapis akhir AdaLN, keluaran 2C (C derau + C untuk varians terlatih).
Disederhanakan di sini: loss hanya MSE derau (kode resmi menambah suku VLB untuk varians), dan
schedule cosine 1.000 langkah ditulis langsung (kode resmi memakai create_diffusion(noise_schedule="cosine")).

Pemakaian:  python kepala_diffusion_torch.py
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn

torch.set_num_threads(4)


def sinus(t: torch.Tensor, dim: int = 256) -> torch.Tensor:
    """Embedding waktu sinusoidal (B,) -> (B, dim)."""
    half = dim // 2
    f = torch.exp(-math.log(10000) * torch.arange(half, dtype=torch.float32) / half)
    a = t.float()[:, None] * f[None, :]
    return torch.cat([torch.cos(a), torch.sin(a)], dim=-1)


class BlokAdaLN(nn.Module):
    """x + gate * MLP(modulasi(LN(x)))  dengan shift, scale, gate dihitung dari kondisi y."""
    def __init__(self, w: int):
        super().__init__()
        self.ln = nn.LayerNorm(w, eps=1e-6)
        self.mlp = nn.Sequential(nn.Linear(w, w), nn.SiLU(), nn.Linear(w, w))
        self.ada = nn.Sequential(nn.SiLU(), nn.Linear(w, 3 * w))

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        shift, scale, gate = self.ada(y).chunk(3, dim=-1)
        return x + gate * self.mlp(self.ln(x) * (1 + scale) + shift)


class KepalaDiffusion(nn.Module):
    """eps_theta(x_t | t, z) untuk SATU token kontinu berdimensi C (laten VAE 16 kanal pada MAR)."""
    def __init__(self, C: int = 16, d_z: int = 1024, w: int = 1024, blok: int = 3):
        super().__init__()
        self.C = C
        self.t_emb = nn.Sequential(nn.Linear(256, w), nn.SiLU(), nn.Linear(w, w))
        self.z_emb = nn.Linear(d_z, w)
        self.inp = nn.Linear(C, w)
        self.blok = nn.ModuleList(BlokAdaLN(w) for _ in range(blok))
        self.ln_akhir = nn.LayerNorm(w, elementwise_affine=False, eps=1e-6)
        self.ada_akhir = nn.Sequential(nn.SiLU(), nn.Linear(w, 2 * w))
        self.out = nn.Linear(w, 2 * C)

    def forward(self, x_t: torch.Tensor, t: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        y = self.t_emb(sinus(t)) + self.z_emb(z)          # z DITAMBAHKAN ke embedding waktu
        h = self.inp(x_t)
        for b in self.blok:
            h = b(h, y)
        shift, scale = self.ada_akhir(y).chunk(2, dim=-1)
        return self.out(self.ln_akhir(h) * (1 + scale) + shift)   # (B, 2C): [derau | varians]


def acp_cosine(T: int = 1000, s: float = 0.008) -> torch.Tensor:
    """alfa-bar schedule cosine (Nichol & Dhariwal), beta dijepit 0,999."""
    f = lambda u: math.cos((u / T + s) / (1 + s) * math.pi / 2) ** 2
    betas = torch.tensor([min(1 - f(i + 1) / f(i), 0.999) for i in range(T)], dtype=torch.float64)
    return torch.cumprod(1 - betas, dim=0).float()


def loss_diffusion(kepala: KepalaDiffusion, z: torch.Tensor, x0: torch.Tensor, acp: torch.Tensor) -> torch.Tensor:
    """Loss diffusion per token: t acak, tambah derau, prediksi derau. Gradien mengalir ke z."""
    t = torch.randint(0, len(acp), (x0.shape[0],))
    eps = torch.randn_like(x0)
    a, b = acp[t].sqrt()[:, None], (1 - acp[t]).sqrt()[:, None]
    x_t = a * x0 + b * eps
    eps_hat = kepala(x_t, t, z)[:, :kepala.C]
    return ((eps - eps_hat) ** 2).mean()


def n_param(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())


if __name__ == "__main__":
    torch.manual_seed(0)
    acp = acp_cosine()
    # konfigurasi MINI untuk cek shape: 32 posisi, token kontinu 16 kanal, kondisi z 64-d, lebar 128
    backbone = nn.Linear(48, 64)                       # pengganti Transformer: keluaran z_i per posisi
    kepala = KepalaDiffusion(C=16, d_z=64, w=128, blok=3)
    z = backbone(torch.randn(32, 48))                  # (32, 64) kondisi per token
    x0 = torch.randn(32, 16)                           # nilai token kontinu sasaran (laten VAE)
    loss = loss_diffusion(kepala, z, x0, acp)
    loss.backward()
    g = backbone.weight.grad
    print("z:", tuple(z.shape), " x0:", tuple(x0.shape), " keluaran kepala:", tuple(kepala(x0, torch.zeros(32, dtype=torch.long), z).shape))
    print(f"loss awal (bobot acak) = {loss.item():.4f}")
    print(f"gradien sampai ke backbone: {g is not None}, norma = {g.norm().item():.4f}")
    print(f"parameter kepala mini (lebar 128, 3 blok): {n_param(kepala):,}")
    # ukuran kepala pada konfigurasi resmi (z = decoder_embed_dim: B 768, L 1024, H 1280; README LTH14/mar)
    for nama, dz, w, d in [("default paper/skrip (MAR-L)", 1024, 1024, 3), ("MAR-B rilis", 768, 1024, 6),
                           ("MAR-L rilis", 1024, 1280, 8), ("MAR-H rilis", 1280, 1536, 12)]:
        print(f"{nama:<28} z {dz:>4}, lebar {w:>4}, {d:>2} blok: {n_param(KepalaDiffusion(16, dz, w, d)):>12,} parameter")
