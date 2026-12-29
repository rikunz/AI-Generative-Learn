"""optimizer_dari_nol.py — SGD, momentum, Nesterov, Adam, AdamW, dan Muon ditulis ulang dari source torch.optim.

Tingkat verifikasi: [dijalankan] (tiga langkah pada fungsi kuadrat; tanpa training).
Jalankan dari folder modul:
    ../../.work/venv/Scripts/python.exe code/optimizer_dari_nol.py

Aturan disalin dari torch/optim/{sgd,adam,adamw,_muon}.py versi terpasang (torch 2.16.0).
Uji: f(theta) = 0.5 * (theta1^2 + 10 * theta2^2) dari [1, -2]; gradien = [theta1, 10 * theta2].
"""
import math
import torch

torch.set_num_threads(4)
D = torch.float64


def sgd_step(th, g, buf, lr, momentum=0.0, dampening=0.0, weight_decay=0.0, nesterov=False):
    if weight_decay:
        g = g + weight_decay * th                     # SGD: weight_decay = L2 yang masuk ke gradien
    if momentum:
        buf = g.clone() if buf is None else momentum * buf + (1 - dampening) * g   # langkah 1: buf = g
        g = g + momentum * buf if nesterov else buf
    return th - lr * g, buf


def adam_step(th, g, m, v, t, lr, b1=0.9, b2=0.999, eps=1e-8, weight_decay=0.0, decoupled=False):
    if weight_decay:
        if decoupled:
            th = th * (1 - lr * weight_decay)         # AdamW: decay terpisah, sebelum update
        else:
            g = g + weight_decay * th                 # Adam: L2 masuk gradien, ikut dinormalkan
    m = b1 * m + (1 - b1) * g
    v = b2 * v + (1 - b2) * g * g
    denom = v.sqrt() / math.sqrt(1 - b2 ** t) + eps   # eps SESUDAH koreksi bias (seperti torch)
    return th - (lr / (1 - b1 ** t)) * m / denom, m, v


def newton_schulz5(G, abc=(3.4445, -4.7750, 2.0315), steps=5, eps=1e-7):
    a, b, c = abc
    X = G.to(dtype=torch.bfloat16, copy=True)         # torch menghitung NS dalam bfloat16
    tr = G.size(0) > G.size(1)
    if tr:
        X = X.T
    X.div_(X.norm().clamp(min=eps))                   # semua nilai singular <= 1
    for _ in range(steps):
        S = X @ X.T
        X = torch.addmm(X, torch.addmm(S, S, S, beta=b, alpha=c), X, beta=a)   # aX + (bS + cS^2)X
    return X.T if tr else X


def muon_step(W, G, buf, lr=0.02, weight_decay=0.1, momentum=0.95, nesterov=True):
    buf.lerp_(G, 1 - momentum)                        # buf = mu*buf + (1-mu)*G
    U = G.lerp(buf, momentum) if nesterov else buf    # Nesterov: (1-mu)*G + mu*buf
    O = newton_schulz5(U)
    A, B = W.shape
    W.mul_(1 - lr * weight_decay)                     # decay terpisah memakai lr sebelum penyesuaian
    W.add_(O, alpha=-lr * math.sqrt(max(1, A / B)))   # adjust_lr_fn=None ("original")
    return W, buf


def run_torch(cls, steps=3, **kw):
    th = torch.tensor([1.0, -2.0], dtype=D, requires_grad=True)
    opt = cls([th], **kw)
    out = []
    for _ in range(steps):
        opt.zero_grad()
        (0.5 * (th[0] ** 2 + 10 * th[1] ** 2)).backward()
        opt.step()
        out.append([round(q, 10) for q in th.detach().tolist()])
    return out


def run_manual(kind, steps=3, **kw):
    th = torch.tensor([1.0, -2.0], dtype=D)
    buf, m, v, out = None, torch.zeros(2, dtype=D), torch.zeros(2, dtype=D), []
    for t in range(1, steps + 1):
        g = torch.stack([th[0], 10 * th[1]])
        if kind == "sgd":
            th, buf = sgd_step(th, g, buf, **kw)
        else:
            th, m, v = adam_step(th, g, m, v, t, **kw)
        out.append([round(q, 10) for q in th.tolist()])
    return out


def main():
    S, A, AW = torch.optim.SGD, torch.optim.Adam, torch.optim.AdamW
    kasus = [
        ("SGD lr=0.1", S, dict(lr=0.1), ("sgd", dict(lr=0.1))),
        ("SGD lr=0.1 momentum=0.9", S, dict(lr=0.1, momentum=0.9), ("sgd", dict(lr=0.1, momentum=0.9))),
        ("SGD lr=0.1 momentum=0.9 nesterov", S, dict(lr=0.1, momentum=0.9, nesterov=True),
         ("sgd", dict(lr=0.1, momentum=0.9, nesterov=True))),
        ("SGD lr=0.1 weight_decay=0.1", S, dict(lr=0.1, weight_decay=0.1), ("sgd", dict(lr=0.1, weight_decay=0.1))),
        ("Adam lr=0.1", A, dict(lr=0.1), ("adam", dict(lr=0.1))),
        ("Adam lr=0.1 weight_decay=0.1 (L2)", A, dict(lr=0.1, weight_decay=0.1), ("adam", dict(lr=0.1, weight_decay=0.1))),
        ("AdamW lr=0.1 weight_decay=0.1", AW, dict(lr=0.1, weight_decay=0.1),
         ("adam", dict(lr=0.1, weight_decay=0.1, decoupled=True))),
        ("Adam(decoupled_weight_decay=True)", A, dict(lr=0.1, weight_decay=0.1, decoupled_weight_decay=True),
         ("adam", dict(lr=0.1, weight_decay=0.1, decoupled=True))),
    ]
    print("== tiga langkah, float64: torch.optim vs manual")
    for nama, cls, kw, (kind, mkw) in kasus:
        tt, mm = run_torch(cls, **kw), run_manual(kind, **mkw)
        ok = all(abs(x - y) < 1e-9 for r1, r2 in zip(tt, mm) for x, y in zip(r1, r2))
        print(f"{nama}: {tt} | manual cocok={ok}")

    print("== satu langkah dari theta=2, lr=0.1, lambda=0.1: Adam + L2 vs AdamW")
    for g in (0.5, -0.5, 0.0):
        th0, z = torch.tensor([2.0], dtype=D), torch.zeros(1, dtype=D)
        l2, _, _ = adam_step(th0, torch.tensor([g], dtype=D), z, z, 1, lr=0.1, weight_decay=0.1)
        aw, _, _ = adam_step(th0, torch.tensor([g], dtype=D), z, z, 1, lr=0.1, weight_decay=0.1, decoupled=True)
        print(f"g={g:+.1f}: Adam+L2 -> {l2.item():.4f} | AdamW -> {aw.item():.4f}")

    print("== langkah pertama Adam dibagi lr (koreksi bias aktif)")
    for g in (0.05, 3.0, -1e-4, 1e-9):
        z = torch.zeros(1, dtype=D)
        th1, _, _ = adam_step(torch.zeros(1, dtype=D), torch.tensor([g], dtype=D), z, z, 1, lr=1.0)
        print(f"g={g:g}: langkah/lr = {-th1.item():.6f}")
    print(f"tanpa koreksi bias: (1-b1)/sqrt(1-b2) = {(1 - 0.9) / math.sqrt(1 - 0.999):.4f}")

    print("== Muon: manual (addmm bf16) vs torch.optim.Muon, f(W) = 0.5*||W||^2")
    for nama, W0 in (("2x3", torch.tensor([[1.0, 0.5, -0.5], [0.2, -1.0, 0.3]])),
                     ("3x2", torch.tensor([[1.0, 0.2], [0.5, -1.0], [-0.5, 0.3]]))):
        W, buf = W0.clone(), torch.zeros_like(W0)
        Wt = W0.clone().requires_grad_(True)
        opt = torch.optim.Muon([Wt], lr=0.02, weight_decay=0.1, momentum=0.95)
        err = 0.0
        for k in range(3):
            muon_step(W, W.clone(), buf)
            opt.zero_grad()
            (0.5 * (Wt ** 2).sum()).backward()
            opt.step()
            err = max(err, (W - Wt.detach()).abs().max().item())
            if k == 0 and nama == "2x3":
                print("2x3 langkah 1:", [[round(q, 6) for q in row] for row in Wt.detach().tolist()])
        print(f"{nama}: selisih maks manual vs torch selama 3 langkah = {err:.3e}")
    try:
        torch.optim.Muon([torch.zeros(3, requires_grad=True)])
    except ValueError as e:
        print("Muon parameter 1D ->", str(e)[:44] + "...")

    print("== peta skalar Newton-Schulz phi(s) = a s + b s^3 + c s^5")
    a, b, c = 3.4445, -4.7750, 2.0315
    phi = lambda s: a * s + b * s ** 3 + c * s ** 5
    print(f"phi(1) = {phi(1.0):.4f}")
    for s0 in (0.1, 0.001):
        s, seq = s0, []
        for _ in range(5):
            s = phi(s)
            seq.append(round(s, 4))
        print(f"s0={s0}: {seq}")


if __name__ == "__main__":
    main()
