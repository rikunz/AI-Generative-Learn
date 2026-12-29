"""flow_matching_smoke.py — loop training flow matching gaya π0 pada data aksi mainan 1 dimensi (modul M37).

[smoke] torch 2.16.0+cpu, ≤ 60 detik. Hanya untuk membuktikan kode berjalan dan loss turun; BUKAN training sungguhan
dan angkanya bukan hasil riset. Resep mengikuti rumus π0 versi arXiv v4:
    A^tau = tau·A + (1 - tau)·eps,   target u = A - eps,   L = || v_theta(A^tau, tau) - u ||^2
    tau ~ s·(1 - w), w ~ Beta(1.5, 1), s = 0.999   (menekankan tau kecil = lebih berisik)
    sampling: Euler dari tau = 0 (noise) ke tau = 1 dengan delta = 1/langkah
Data: aksi "gripper" dua mode A ∈ {-0.5, +0.5} berpeluang sama (dua cara benar). Model: MLP kecil v_theta(x, tau)
tanpa pengamatan (versi π0 juga dikondisikan gambar, bahasa, dan keadaan robot).

Jalankan dari folder modul:
  ..\\..\\.work\\venv\\Scripts\\python.exe code\\flow_matching_smoke.py
"""
from __future__ import annotations

import time

import torch
import torch.nn as nn

torch.set_num_threads(4)
torch.manual_seed(37)
S = 0.999                                   # batas atas tau (π0: s = 0.999)
beta = torch.distributions.Beta(torch.tensor(1.5), torch.tensor(1.0))


def sample_actions(n: int) -> torch.Tensor:
    """Aksi demonstrasi: -0,5 atau +0,5 dengan peluang sama."""
    return (torch.randint(0, 2, (n, 1)).float() - 0.5)


class Velocity(nn.Module):
    """v_theta(x, tau): kecepatan di titik x pada waktu tau (masukan 2, keluaran 1)."""

    def __init__(self, width: int = 64):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(2, width), nn.SiLU(), nn.Linear(width, width), nn.SiLU(), nn.Linear(width, 1))

    def forward(self, x: torch.Tensor, tau: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([x, tau], dim=1))


def flow_loss(model: nn.Module, n: int = 512) -> torch.Tensor:
    A = sample_actions(n)                                   # data
    eps = torch.randn_like(A)                               # noise
    tau = S * (1 - beta.sample((n, 1)))                     # waktu, condong ke tau kecil
    A_tau = tau * A + (1 - tau) * eps                       # titik di garis lurus noise -> data
    u = A - eps                                             # target kecepatan (turunan A_tau terhadap tau)
    return ((model(A_tau, tau) - u) ** 2).mean()


@torch.no_grad()
def euler_sample(model: nn.Module, x0: torch.Tensor, steps: int) -> torch.Tensor:
    x, d = x0.clone(), 1.0 / steps
    for k in range(steps):
        tau = torch.full_like(x, k * d)
        x = x + d * model(x, tau)                           # A^{tau+d} = A^tau + d·v_theta
    return x


def main() -> None:
    t0 = time.perf_counter()
    model = Velocity()
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    print("parameter:", sum(p.numel() for p in model.parameters()))
    with torch.no_grad():
        loss0 = sum(flow_loss(model).item() for _ in range(20)) / 20
    print(f"loss awal (rata-rata 20 batch): {loss0:.4f}")
    for step in range(1, 1501):
        loss = flow_loss(model)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % 500 == 0:
            with torch.no_grad():
                avg = sum(flow_loss(model).item() for _ in range(20)) / 20
            print(f"langkah {step:4d}: loss {avg:.4f}")
    x0 = torch.randn(4000, 1, generator=torch.Generator().manual_seed(1))
    for steps in [1, 2, 10]:
        x = euler_sample(model, x0, steps)
        dekat_mode = ((x - 0.5).abs() < 0.15) | ((x + 0.5).abs() < 0.15)
        print(f"{steps:2d} langkah Euler: rata-rata |x| = {x.abs().mean().item():.3f}, "
              f"|x| < 0,15 (di tengah): {(x.abs() < 0.15).float().mean().item():.1%}, "
              f"dekat ±0,5: {dekat_mode.float().mean().item():.1%}")
    assert avg < loss0, "loss tidak turun"
    print(f"waktu: {time.perf_counter() - t0:.1f} s")


if __name__ == "__main__":
    main()
