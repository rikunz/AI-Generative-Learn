r"""Lupa katastrofik pada model mainan: base beku (tugas A) + LoRA dilatih pada tugas B, untuk beberapa rank.

Modul M23 · rancangan: research/R23-peft-lora.md §2.8, §7.5. Kembaran Python dari lab-lora-live di halaman.
Tingkat verifikasi: [smoke] — MLP 2–32–32–2 (1.218 parameter), 5 seed, ±20–40 detik CPU. Ini model mainan untuk
melihat dinamika belajar dan lupa, bukan training model sungguhan.

Tugas A: x1 ~ U(−3; −0,5), x2 ~ U(−2; 2), label = [x2 > sin(2·x1)].
Tugas B: x1 ~ U(0,5; 3),   x2 ~ U(−2; 2), label = [x2 > 1 − 0,6·x1].
Base: dilatih pada A (1.500 langkah Adam lr 0,01, batch 128), lalu dibekukan. Adaptasi: 300 langkah pada B
(LoRA di ketiga lapis linear, α = 2r, Adam lr 0,01) atau full fine-tuning; mode campuran: 102 contoh B + 26 contoh A per batch.

Pemakaian:  python lora_lupa_mainan.py [--seeds 5]
"""
from __future__ import annotations

import argparse
import math
import sys
import time

import numpy as np
import torch
import torch.nn as nn

torch.set_num_threads(4)
MODES = ["r1", "r2", "r4", "r8", "r16", "full", "r4+mix20"]


def data(task, n, rng):
    x2 = rng.uniform(-2, 2, n)
    if task == "A":
        x1 = rng.uniform(-3, -0.5, n); y = (x2 > np.sin(2 * x1)).astype(np.int64)
    else:
        x1 = rng.uniform(0.5, 3, n); y = (x2 > 1 - 0.6 * x1).astype(np.int64)
    return torch.tensor(np.stack([x1, x2], 1), dtype=torch.float32), torch.tensor(y)


class LoRALin(nn.Module):
    """Versi ringkas LoRALinear (project/llm_mini/lora.py): W, b beku; A kaiming-uniform; B = 0; skala α/r."""

    def __init__(self, base: nn.Linear, r: int, alpha: float):
        super().__init__()
        self.base = base
        for p in base.parameters():
            p.requires_grad_(False)
        self.A = nn.Parameter(torch.empty(r, base.in_features)); nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        self.B = nn.Parameter(torch.zeros(base.out_features, r)); self.s = alpha / r

    def forward(self, x):
        return self.base(x) + self.s * (x @ self.A.t() @ self.B.t())


def mlp(seed, H=32):
    torch.manual_seed(seed)
    return nn.Sequential(nn.Linear(2, H), nn.Tanh(), nn.Linear(H, H), nn.Tanh(), nn.Linear(H, 2))


@torch.no_grad()
def acc(m, X, Y):
    return (m(X).argmax(1) == Y).float().mean().item()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--seeds", type=int, default=5)
    a = ap.parse_args()
    t0 = time.time()
    res = {m: [] for m in MODES}
    base_acc = []
    for seed in range(a.seeds):
        rng = np.random.default_rng(100 + seed)
        XA, YA = data("A", 2000, rng); XB, YB = data("B", 2000, rng); XAt, YAt = data("A", 1000, rng); XBt, YBt = data("B", 1000, rng)
        base = mlp(seed); opt = torch.optim.Adam(base.parameters(), lr=0.01)
        for _ in range(1500):                                      # pretraining mainan pada tugas A
            i = torch.randint(0, 2000, (128,))
            loss = nn.functional.cross_entropy(base(XA[i]), YA[i]); opt.zero_grad(); loss.backward(); opt.step()
        base_acc.append((acc(base, XAt, YAt), acc(base, XBt, YBt)))
        for mode in MODES:
            m = mlp(seed); m.load_state_dict(base.state_dict())
            if mode == "full":
                params = list(m.parameters())
            else:
                r = int(mode.split("+")[0][1:])
                for k in (0, 2, 4):
                    m[k] = LoRALin(m[k], r, alpha=2 * r)
                params = [p for p in m.parameters() if p.requires_grad]
            opt = torch.optim.Adam(params, lr=0.01); curve = []
            for step in range(301):
                if step % 25 == 0:
                    curve.append((acc(m, XAt, YAt), acc(m, XBt, YBt)))
                if step == 300:
                    break
                if mode.endswith("mix20"):
                    ib, ia = torch.randint(0, 2000, (102,)), torch.randint(0, 2000, (26,))
                    X, Y = torch.cat([XB[ib], XA[ia]]), torch.cat([YB[ib], YA[ia]])
                else:
                    ib = torch.randint(0, 2000, (128,)); X, Y = XB[ib], YB[ib]
                loss = nn.functional.cross_entropy(m(X), Y); opt.zero_grad(); loss.backward(); opt.step()
            res[mode].append(dict(n=sum(p.numel() for p in params), curve=curve))
    bA, bB = np.mean([b[0] for b in base_acc]), np.mean([b[1] for b in base_acc])
    print(f"base (rata-rata {a.seeds} seed): acc A {bA:.3f} · acc B {bB:.3f}")
    print("mode       terlatih  accB@25  accA@25  accB@300  accA@300  (sd accA@300)")
    for mode in MODES:
        rs = res[mode]
        c = lambda i, j: float(np.mean([r["curve"][i][j] for r in rs]))
        sd = float(np.std([r["curve"][-1][0] for r in rs]))
        print(f"{mode:9s} {rs[0]['n']:9d}  {c(1, 1):7.3f}  {c(1, 0):7.3f}  {c(-1, 1):8.3f}  {c(-1, 0):8.3f}  ({sd:.3f})")
    print(f"total {time.time() - t0:.1f} detik")
    return 0


if __name__ == "__main__":
    sys.exit(main())
