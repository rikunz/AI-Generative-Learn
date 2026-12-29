"""latih_mdlm_smoke.py — uji asap objektif masked diffusion (bentuk Pers. 3 LLaDA) pada model mainan (modul M21).

[smoke] torch 2.16.0+cpu, ≤ 60 detik. BUKAN training sungguhan: Transformer dua arah 2 layer (d = 64, ±0,1 juta
parameter) dilatih 300 langkah pada kalimat Bahasa Mini sepanjang 5 token, hanya untuk membuktikan bahwa
(1) loss awal ≈ L·ln V (karena E[#token ter-mask / t] = L), dan (2) loss turun. Angka kualitas model tidak dilaporkan.

Jalankan dari folder modul:
  ..\\..\\.work\\venv\\Scripts\\python.exe code\\latih_mdlm_smoke.py
"""
from __future__ import annotations

import math
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "project"))
from llm_mini import bahasa_mini as bm               # noqa: E402
from llm_mini.rng import Rng                         # noqa: E402

torch.set_num_threads(4)
L = 5
V = len(bm.VOCAB)                                    # 88 token Bahasa Mini
MASK = V                                             # id [MASK] = 88 → ukuran embedding 89


def llada_loss(model, x0, mask_id: int = MASK):
    """Objektif masked diffusion: −E_t [ (1/t) Σ_i 1[x_t^i = M] log p(x_0^i | x_t) ], dirata-rata atas batch."""
    B, n = x0.shape
    t = 1.0 - torch.rand(B, 1)                       # t ∈ (0, 1]: hindari t = 0 (bobot 1/t)
    masked = torch.rand(B, n) < t                    # tiap token di-mask INDEPENDEN dengan peluang t
    xt = torch.where(masked, torch.full_like(x0, mask_id), x0)
    logits = model(xt)                               # (B, n, V): Transformer tanpa causal mask
    ce = F.cross_entropy(logits.transpose(1, 2), x0, reduction="none")   # (B, n)
    return ((ce * masked) / t).sum() / B             # hanya posisi ter-mask, bobot 1/t


class Denoiser(nn.Module):
    """Transformer encoder dua arah mainan: embedding token + posisi, 2 layer, kepala ke V token."""

    def __init__(self, d=64):
        super().__init__()
        self.tok = nn.Embedding(V + 1, d)
        self.pos = nn.Parameter(torch.zeros(L, d))
        layer = nn.TransformerEncoderLayer(d, nhead=4, dim_feedforward=128, dropout=0.0, batch_first=True)
        self.enc = nn.TransformerEncoder(layer, num_layers=2, enable_nested_tensor=False)
        self.head = nn.Linear(d, V)

    def forward(self, x):
        return self.head(self.enc(self.tok(x) + self.pos))


def data(n, seed):
    """n kalimat dari p(x | L = 5), diambil dengan Rng (mulberry32) lewat CDF kumulatif."""
    lang, _ = bm.language()
    items = sorted((s, p) for s, p in lang.items() if len(s) == L)
    Z = sum(p for _, p in items)
    cdf, acc = [], 0.0
    for _, p in items:
        acc += p / Z
        cdf.append(acc)
    r, out = Rng(seed), []
    for _ in range(n):
        u, lo, hi = r.uniform(), 0, len(cdf) - 1
        while lo < hi:
            mid = (lo + hi) // 2
            if cdf[mid] < u:
                lo = mid + 1
            else:
                hi = mid
        out.append([bm.VOCAB.index(w) for w in items[lo][0]])
    return torch.tensor(out)


def main():
    t0 = time.time()
    torch.manual_seed(0)
    X = data(4096, 21)
    model = Denoiser()
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    npar = sum(p.numel() for p in model.parameters())
    with torch.no_grad():
        l0 = sum(llada_loss(model, X[:512]).item() for _ in range(20)) / 20
    print(f"parameter: {npar} | loss awal (rata-rata 20 undian t) = {l0:.3f} | L·ln V = {L * math.log(V):.3f}")
    hist = []
    for step in range(300):
        idx = torch.randint(0, len(X), (64,))
        loss = llada_loss(model, X[idx])
        opt.zero_grad()
        loss.backward()
        opt.step()
        hist.append(loss.item())
    first, last = sum(hist[:30]) / 30, sum(hist[-30:]) / 30
    print(f"rata-rata loss 30 langkah pertama = {first:.3f} | 30 langkah terakhir = {last:.3f}")
    # lantai: dengan denoiser eksak, harapan objektif = E_x[−log p(x | L)] = entropi gabungan H(X_1..X_5)
    lang, _ = bm.language()
    ps = [p for s, p in lang.items() if len(s) == L]
    Z = sum(ps)
    print(f"lantai teoretis (denoiser eksak) = H(X | L = 5) = {-sum(p / Z * math.log(p / Z) for p in ps):.4f} nat")
    assert abs(l0 - L * math.log(V)) < 0.15 * L * math.log(V), "loss awal jauh dari L·ln V"
    assert last < 0.7 * first, "loss tidak turun"
    print(f"LOLOS (loss awal ≈ L·ln V, loss turun) dalam {time.time() - t0:.1f} detik")


if __name__ == "__main__":
    main()
