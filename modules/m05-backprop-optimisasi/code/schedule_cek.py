"""schedule_cek.py — warmup + cosine dengan dua cara di torch, plus tiga jebakan scheduler.

Tingkat verifikasi: [dijalankan] (hanya membaca lr; optimizer tidak melatih apa pun).
Jalankan dari folder modul:
    ../../.work/venv/Scripts/python.exe code/schedule_cek.py
"""
import math
import warnings
import torch
from torch.optim.lr_scheduler import LambdaLR, LinearLR, CosineAnnealingLR, SequentialLR, OneCycleLR

torch.set_num_threads(4)
T, W, lr_max, lr_min = 1000, 100, 1e-3, 1e-4


def lam(t):                                   # faktor pengali lr awal
    if t < W:
        return t / W                          # lam(0) = 0 -> langkah pertama ber-lr 0
    return (lr_min + 0.5 * (lr_max - lr_min) * (1 + math.cos(math.pi * (t - W) / (T - W)))) / lr_max


def lr_seq(make, steps, lr=lr_max, **opt_kw):
    p = torch.zeros(1, requires_grad=True)
    opt = torch.optim.SGD([p], lr=lr, **opt_kw)
    sched = make(opt)
    out, mom = [], []
    for _ in range(steps):
        out.append(opt.param_groups[0]["lr"])
        mom.append(opt.param_groups[0].get("momentum"))
        opt.step()                            # urutan benar: opt.step() lalu sched.step()
        sched.step()
    return out, mom


A, _ = lr_seq(lambda o: LambdaLR(o, lam), T)
with warnings.catch_warnings(record=True) as ws:
    warnings.simplefilter("always")
    B, _ = lr_seq(lambda o: SequentialLR(o, [LinearLR(o, start_factor=0.01, total_iters=W),
                                             CosineAnnealingLR(o, T_max=T - W, eta_min=lr_min)], milestones=[W]), T)
for t in (0, 50, 100, 101, 550, 999):
    print(f"t={t}: LambdaLR={A[t]:.6e}  SequentialLR={B[t]:.6e}")
print(f"luas (jumlah lr): warmup+cosine={sum(A):.5f} | konstan={T * lr_max:.1f} | "
      f"linear ke 0={sum(lr_max * (1 - t / T) for t in range(T)):.4f} | peringatan SequentialLR: {len(ws)}")

try:                                          # jebakan 1: LinearLR menolak start_factor=0
    LinearLR(torch.optim.SGD([torch.zeros(1, requires_grad=True)], lr=1.0), start_factor=0.0)
except ValueError as e:
    print("LinearLR(start_factor=0) ->", e)

C, _ = lr_seq(lambda o: CosineAnnealingLR(o, T_max=10), 25, lr=1.0)   # jebakan 2: naik lagi sesudah T_max
print("CosineAnnealingLR T_max=10, t=0..24:", " ".join(f"{v:.4f}" for v in C))

O, M = lr_seq(lambda o: OneCycleLR(o, max_lr=1e-2, total_steps=100), 100, momentum=0.9)
print("OneCycleLR max_lr=1e-2, 100 langkah: lr t0/t29/t30/t50/t99 =",
      " ".join(f"{O[t]:.6e}" for t in (0, 29, 30, 50, 99)),
      f"| momentum t0/t30/t99 = {M[0]:.4f} {M[30]:.4f} {M[99]:.4f} | luas = {sum(O):.6f}")
