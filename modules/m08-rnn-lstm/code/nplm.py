"""nplm.py — neural language model jendela tetap (Bengio dkk. 2003, tanpa direct connections) pada Bahasa Mini v1.

[smoke] Python 3.12 + torch 2.16.0+cpu di .work/venv. Model mainan 8.024 parameter. Mode --smoke = 300 langkah
(±5–15 detik termasuk impor torch dan pembuatan korpus): membuktikan loss awal ≈ ln 88 dan perplexity uji turun.
Run penuh 1.500 langkah dijalankan di browser oleh pembaca (lab-nplm); angkanya dicatat riset R08 §2.1.

Data dan RNG sama persis dengan lab-nplm di halaman modul:
  korpus latih  bahasa_mini.corpus(20000, 1), korpus uji bahasa_mini.corpus(2000, 2);
  embedding C   Rng(seed).normal() * 0,5 (baris-utama 88 × m);
  MLP           xavier normal Rng(seed + 1), bias 0 (urutan NN.mlp di browser);
  batch         Rng(seed + 2): indeks = floor(u * N_latih), 128 per langkah; Adam lr 0,01.

Jalankan dari folder modul:
    ../../.work/venv/Scripts/python.exe code/nplm.py --smoke
    ../../.work/venv/Scripts/python.exe code/nplm.py --ctx 6 --m 8 --steps 1500     (tidak dijalankan builder)
"""
import argparse
import math
import pathlib
import sys
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = pathlib.Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "project"))
from llm_mini import bahasa_mini as bm  # noqa: E402
from llm_mini.rng import Rng  # noqa: E402

torch.set_num_threads(4)
V = len(bm.VOCAB)                              # 88 token Bahasa Mini v1
IDX = {w: i for i, w in enumerate(bm.VOCAB)}


def contoh(kalimat, ctx):
    """Setiap posisi prediksi → (ctx token sebelumnya, token target). Awal kalimat dipad <s>; target termasuk </s>."""
    X, Y = [], []
    for s in kalimat:
        t = ["<s>"] * ctx + s + ["</s>"]
        for i in range(ctx, len(t)):
            X.append([IDX[w] for w in t[i - ctx:i]])
            Y.append(IDX[t[i]])
    return torch.tensor(X), torch.tensor(Y)


class NPLM(nn.Module):
    """y = b + U tanh(d + H x), x = gabungan embedding ctx kata (Bengio dkk. 2003 pers. 1 dengan W = 0)."""

    def __init__(self, V, ctx, m, H):
        super().__init__()
        self.C = nn.Embedding(V, m)            # tabel C: satu baris per kata, dipakai untuk semua posisi
        self.hid = nn.Linear(ctx * m, H)       # H dan d
        self.out = nn.Linear(H, V)             # U dan b

    def forward(self, X):                      # X: (B, ctx) indeks token
        x = self.C(X).flatten(1)               # (B, ctx*m)
        return self.out(torch.tanh(self.hid(x)))   # logit (B, V)


def init_seperti_lab(model, seed):
    """Inisialisasi identik dengan lab-nplm (IMG.rng / NN.mlp init 'xavier' di browser)."""
    r0, r1 = Rng(seed), Rng(seed + 1)
    with torch.no_grad():
        E = model.C.weight
        E.copy_(torch.tensor([[r0.normal() * 0.5 for _ in range(E.shape[1])] for _ in range(E.shape[0])]))
        for lin in (model.hid, model.out):
            o, i = lin.weight.shape
            s = math.sqrt(2 / (i + o))
            lin.weight.copy_(torch.tensor([[s * r1.normal() for _ in range(i)] for _ in range(o)]))
            lin.bias.zero_()


def train(ctx=3, m=8, H=64, steps=1500, bs=128, lr=0.01, seed=8, n_latih=20000, log_every=100):
    Xtr, Ytr = contoh(bm.corpus(n_latih, 1), ctx)
    Xte, Yte = contoh(bm.corpus(2000, 2), ctx)
    model = NPLM(V, ctx, m, H)
    init_seperti_lab(model, seed)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    rb, n = Rng(seed + 2), len(Ytr)
    kurva = []
    with torch.no_grad():
        kurva.append((0, F.cross_entropy(model(Xte), Yte).item()))
    for st in range(1, steps + 1):
        idx = torch.tensor([math.floor(rb.uniform() * n) for _ in range(bs)])
        loss = F.cross_entropy(model(Xtr[idx]), Ytr[idx])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if st % log_every == 0 or st == steps:
            with torch.no_grad():
                kurva.append((st, F.cross_entropy(model(Xte), Yte).item()))
    return model, kurva


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="300 langkah, pemeriksaan sehat")
    ap.add_argument("--ctx", type=int, default=3)
    ap.add_argument("--m", type=int, default=8)
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--latih", type=int, default=20000)
    a = ap.parse_args()
    steps = 300 if a.smoke else a.steps
    t0 = time.time()
    model, kurva = train(ctx=a.ctx, m=a.m, steps=steps, n_latih=a.latih)
    nparam = sum(p.numel() for p in model.parameters())
    print(f"NPLM konteks {a.ctx}, m = {a.m}, H = 64: {nparam:,} parameter")
    print(f"loss uji awal {kurva[0][1]:.4f} (ln {V} = {math.log(V):.4f}), PPL {math.exp(kurva[0][1]):.3f}")
    for st, l in kurva[1:]:
        print(f"langkah {st:5d}: PPL uji {math.exp(l):.3f}")
    print(f"lantai eksak Bahasa Mini v1: {math.exp(bm.entropy_rate()['nats']):.3f}")
    if a.smoke:
        assert abs(kurva[0][1] - math.log(V)) < 0.1, "loss awal harus ≈ ln V"
        assert math.exp(kurva[-1][1]) < 4.5, "PPL uji harus < 4,5 sesudah 300 langkah"
        print("smoke OK")
    print(f"waktu {time.time() - t0:.1f} s")
