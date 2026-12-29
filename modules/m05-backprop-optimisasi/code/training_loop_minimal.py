"""training_loop_minimal.py — loop training lengkap MLP pada data spiral mainan + daftar periksa debugging.

Tingkat verifikasi: [smoke] — model mainan 4.612 parameter, < 60 detik di CPU. Ini BUKAN training sungguhan;
tujuannya membuktikan bahwa loop berjalan, loss awal ≈ ln K, dan loss turun.
Jalankan dari folder modul:
    ../../.work/venv/Scripts/python.exe code/training_loop_minimal.py          # loop + uji smoke
    ../../.work/venv/Scripts/python.exe code/training_loop_minimal.py --cek    # + 6 pemeriksaan debugging

Alur satu langkah (sama di semua kode modul ini):
  model.train() -> forward -> loss -> zero_grad -> backward -> clip -> opt.step() -> sched.step() -> log (.item())
"""
import math
import sys
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_num_threads(4)
K = 4                                            # jumlah kelas; pada language model: K = V (vocabulary)


def spiral(n_per_class=100, K=K, noise=0.2, seed=0):
    """Spiral K lengan: kelas k memutar sejauh 1,75 pi; 320 contoh latih, 80 validasi."""
    g = torch.Generator().manual_seed(seed)
    X, Y = [], []
    for k in range(K):
        r = torch.linspace(0.05, 1, n_per_class)
        t0 = 2 * math.pi * k / K
        t = torch.linspace(t0, t0 + 1.75 * math.pi, n_per_class) + noise * torch.randn(n_per_class, generator=g)
        X.append(torch.stack([r * torch.sin(t), r * torch.cos(t)], dim=1))
        Y.append(torch.full((n_per_class,), k))
    X, Y = torch.cat(X), torch.cat(Y)
    perm = torch.randperm(len(Y), generator=g)
    X, Y = X[perm], Y[perm]
    return X[:320], Y[:320], X[320:], Y[320:]


def make_model(seed=0, last_scale=1.0):
    torch.manual_seed(seed)                      # seed SEBELUM membuat model
    model = nn.Sequential(nn.Linear(2, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, K))
    with torch.no_grad():                        # skala lapisan akhir: alat uji "loss awal ≈ ln K"
        model[-1].weight.mul_(last_scale)
        model[-1].bias.mul_(last_scale)
    return model


def train(seed=0, steps=600, lr=3e-3, wd=0.01, warm=30, clip=1.0, bs=64, log=True, data=None):
    Xtr, Ytr, Xva, Yva = data or spiral()
    model = make_model(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    # warmup linear (t+1)/warm lalu cosine; lambda(0) > 0 supaya langkah pertama tidak ber-lr 0
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda t: min(1.0, (t + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(t, steps) / steps)))
    g = torch.Generator().manual_seed(seed)      # urutan mini-batch juga diseed
    losses = []
    for it in range(steps):
        model.train()
        idx = torch.randint(0, len(Ytr), (bs,), generator=g)
        loss = F.cross_entropy(model(Xtr[idx]), Ytr[idx])
        if not torch.isfinite(loss):             # cek NaN/Inf SEBELUM backward
            raise RuntimeError(f"loss tidak finite di langkah {it}")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), clip)   # norma SEBELUM dipotong
        lr_now = opt.param_groups[0]["lr"]
        opt.step()
        sched.step()                             # sesudah opt.step()
        losses.append(loss.item())               # .item() hanya untuk logging
        if log and it % 150 == 0:
            model.eval()
            with torch.no_grad():
                acc = (model(Xva).argmax(1) == Yva).float().mean().item()
            print(f"   it={it:3d}: loss={loss.item():.4f} grad_norm={gn.item():.3f} lr={lr_now:.2e} val_acc={acc:.3f}")
    model.eval()
    with torch.no_grad():
        acc = (model(Xva).argmax(1) == Yva).float().mean().item()
    return model, losses, acc


def cek_debug(data):
    Xtr, Ytr, Xva, Yva = data
    print("1) loss awal vs ln K =", f"{math.log(K):.4f}", end=" |")
    for s in (1.0, 0.0, 10.0, 100.0):
        with torch.no_grad():
            print(f" last_scale={s}: {F.cross_entropy(make_model(0, s)(Xtr), Ytr).item():.4f}", end=" |")
    print()

    model = make_model(0)                         # 2) overfit satu batch (16 contoh)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2, weight_decay=0.0)
    xb, yb, log = Xtr[:16], Ytr[:16], []
    for it in range(301):
        loss = F.cross_entropy(model(xb), yb)
        if it in (0, 50, 100, 300):
            log.append(f"it={it} {loss.item():.5f}")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    print("2) overfit satu batch:", " | ".join(log))

    _, l_a, _ = train(seed=0, log=False, data=data)   # 4) reproduksibilitas
    _, l_b, _ = train(seed=0, log=False, data=data)
    _, l_c, _ = train(seed=1, log=False, data=data)
    print(f"4) seed sama -> identik bit-per-bit = {l_a == l_b} | loss akhir seed 0 = {l_a[-1]:.4f}, seed 1 = {l_c[-1]:.4f}")

    model = make_model(0)                         # 5) lr terlalu besar
    opt = torch.optim.SGD(model.parameters(), lr=50.0)
    vals = []
    for it in range(3):
        loss = F.cross_entropy(model(Xtr), Ytr)
        vals.append(f"it={it} {loss.item():.4g}")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    print("5) SGD lr=50:", " | ".join(vals))

    model = make_model(0)                         # 6) lupa zero_grad
    F.cross_entropy(model(Xtr), Ytr).backward()
    n1 = torch.cat([p.grad.flatten() for p in model.parameters()]).norm().item()
    F.cross_entropy(model(Xtr), Ytr).backward()
    n2 = torch.cat([p.grad.flatten() for p in model.parameters()]).norm().item()
    print(f"6) lupa zero_grad: norma grad {n1:.5f} -> {n2:.5f} (rasio {n2 / n1:.3f})")


if __name__ == "__main__":
    t0 = time.time()
    data = spiral()
    n_par = sum(p.numel() for p in make_model(0).parameters())
    with torch.no_grad():
        l0 = F.cross_entropy(make_model(0)(data[0]), data[1]).item()
    print(f"parameter={n_par} | loss awal={l0:.4f} vs ln K={math.log(K):.4f}")
    print("3) training 600 langkah (AdamW 3e-3, warmup 30 + cosine, clip 1.0, batch 64):")
    model, losses, acc = train(data=data)
    print(f"   akhir: loss={losses[-1]:.4f} val_acc={acc:.3f}")
    # uji smoke: hal yang bermakna, bukan angka persis
    assert abs(l0 - math.log(K)) < 0.05, "loss awal jauh dari ln K: cek init lapisan akhir"
    assert sum(losses[-50:]) / 50 < 0.5 * sum(losses[:50]) / 50, "loss tidak turun"
    assert acc > 0.8, "akurasi validasi terlalu rendah untuk data mainan ini"
    if "--cek" in sys.argv:
        cek_debug(data)
    print(f"SMOKE LOLOS dalam {time.time() - t0:.1f} s (termasuk semua pemeriksaan yang diminta)")
