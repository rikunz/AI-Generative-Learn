"""Smoke test project/llm_mini/sae.py (pemilik: M42 Interpretability II).  [smoke] — CPU, < 10 detik, data mainan.

Yang diuji (R42 §11): rekonstruksi membaik (loss turun > 30% dalam 100 langkah pada fitur jarang sintetis 16 fitur
dalam 8 dimensi), kolom decoder tetap bernorma 1, mode TopK benar-benar membatasi L0, dead_latents mengembalikan
tensor 1D, jumlah parameter = 2·d·k + d + k, dan collect_activations menangkap resid_pre lewat hooks.py M41 pada GPT
mini berbobot acak. Tidak ada training sungguhan (CURRICULUM §5).
"""
import doctest

import torch

from llm_mini import sae as sae_mod
from llm_mini.sae import SAE, collect_activations, dead_latents, fvu


def _data_jarang(n=16, d=8, N=4096, p=0.1, seed=0):
    """x = Σ_i f_i d_i dengan 16 arah acak di 8 dimensi; tiap fitur aktif dengan peluang p (superposition mainan)."""
    g = torch.Generator().manual_seed(seed)
    D = torch.randn(n, d, generator=g)
    D = D / D.norm(dim=1, keepdim=True)
    F = torch.rand(N, n, generator=g) * (torch.rand(N, n, generator=g) < p)
    return F @ D


def _latih(sae, X, steps=100, lr=1e-2, seed=0):
    torch.manual_seed(seed)
    opt = torch.optim.Adam(sae.parameters(), lr=lr)
    hist = []
    for _ in range(steps):
        xb = X[torch.randint(0, X.shape[0], (128,))]
        _, _, loss, info = sae(xb)
        opt.zero_grad()
        loss.backward()
        opt.step()
        sae.normalize_decoder()
        hist.append(loss.item())
    return hist


def test_parameter_dan_bentuk():
    s = SAE(64, 256, mode="topk", topk=8)
    assert sum(p.numel() for p in s.parameters()) == 2 * 64 * 256 + 64 + 256 == 33088
    x_hat, f, loss, info = s(torch.randn(10, 64))
    assert x_hat.shape == (10, 64) and f.shape == (10, 256) and loss.ndim == 0
    assert int((f > 0).sum(-1).max()) <= 8 and info["l0"] <= 8


def test_rekonstruksi_membaik_topk_dan_l1():
    torch.set_num_threads(4)
    X = _data_jarang()
    for s in (SAE(8, 32, mode="topk", topk=2, seed=1), SAE(8, 32, l1=0.05, mode="l1", seed=1)):
        s.b_d.data = X.mean(0)
        f0 = fvu(s, X)
        hist = _latih(s, X)
        awal, akhir = sum(hist[:5]) / 5, sum(hist[-5:]) / 5
        assert akhir < 0.7 * awal, (s.mode, awal, akhir)              # loss turun > 30%
        assert fvu(s, X) < f0
        norma = s.W_d.norm(dim=0)
        assert torch.allclose(norma, torch.ones_like(norma), atol=1e-6)


def test_dead_latents_1d():
    X = _data_jarang(N=512)
    s = SAE(8, 64, mode="topk", topk=1, seed=2)
    mati = dead_latents(s, X, batch=100)
    assert mati.ndim == 1 and mati.dtype == torch.long
    assert 0 <= mati.numel() <= 64
    with torch.no_grad():
        s.b_e[:] = -1e6                                              # semua pra-aktivasi negatif → semua latent mati
    assert dead_latents(s, X).numel() == 64


def test_collect_activations_hooks_m41():
    from llm_mini.model import CONFIGS, GPT
    torch.manual_seed(0)
    m = GPT(CONFIGS["mini"]).eval()
    idx = [torch.randint(0, 88, (2, 9)), torch.randint(0, 88, (3, 9))]
    X = collect_activations(m, idx, layer=1)
    assert X.shape == ((2 + 3) * 8, 32) and X.dtype == torch.float32
    X0 = collect_activations(m, idx[:1], layer=0, drop_bos=False)
    assert X0.shape == (2 * 9, 32)


def test_doctest_sae():
    hasil = doctest.testmod(sae_mod)
    assert hasil.failed == 0 and hasil.attempted >= 3


def test_latih_pada_aktivasi_model_mini():
    """Beberapa langkah SAE pada resid_pre[1] GPT mini (berbobot acak, tanpa training model): loss turun, L0 terjaga."""
    from llm_mini.model import CONFIGS, GPT
    torch.manual_seed(0)
    m = GPT(CONFIGS["mini"]).eval()
    X = collect_activations(m, [torch.randint(0, 88, (16, 32)) for _ in range(4)], layer=1)   # (4·16·31, 32)
    X = X / X.norm(dim=1).mean() * 32 ** 0.5
    s = SAE(32, 128, mode="topk", topk=4, seed=3)
    s.b_d.data = X.mean(0)
    hist = _latih(s, X, steps=60, lr=3e-3)
    assert sum(hist[-5:]) / 5 < 0.8 * sum(hist[:5]) / 5
    _, f, _, info = s(X[:256])
    assert info["l0"] <= 4 and f.shape == (256, 128)
