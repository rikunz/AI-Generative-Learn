"""Smoke test LoRA dari nol (llm_mini/lora.py): keluaran awal = base, hanya adapter yang belajar, merge = unmerge terbalik.

Pemilik: M23 LoRA & fine-tuning efisien (modules/m23-peft-lora/) · rancangan: research/R23-peft-lora.md §4.2, §11.
Tingkat verifikasi: [smoke]. Batas: ≤ 60 detik di CPU (nyatanya ±5 detik), model mainan saja (CURRICULUM §5).
Jalankan dari folder project/:  python -m pytest -q tests/test_smoke_lora.py   (atau langsung: python tests/test_smoke_lora.py)

Yang dibuktikan: rumus LoRA terpasang benar (B = 0 → logit identik bit per bit), gradien hanya mengalir ke A dan B
(dan pada langkah pertama hanya ke B), beberapa langkah AdamW menurunkan loss, merge/unmerge/merge_lora konsisten,
jumlah parameter = Σ r(d_in + d_out), skala rsLoRA = α/√r, statistik spektrum benar pada matriks berrank diketahui.
Yang TIDAK dibuktikan: LoRA mencapai kualitas tertentu, atau hyperparameter yang dipakai bagus.
"""
import copy
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # project/ (bila dijalankan langsung)

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402

from llm_mini.lora import (LoRALinear, apply_lora, count_params, load_lora_state_dict, lora_parameters,  # noqa: E402
                           lora_state_dict, merge_lora, spectrum_stats)
from llm_mini.model import CONFIGS, GPT, GPTConfig  # noqa: E402

torch.set_num_threads(min(4, torch.get_num_threads()))
LLAMA_MINI = GPTConfig(vocab_size=88, block_size=32, n_layer=2, n_head=2, n_embd=32, style="llama", bias=False)


def _setup(cfg=None, r=4, alpha=8.0, seed=0):
    torch.manual_seed(seed)                                   # seed SEBELUM membuat model dan memasang adapter
    base = GPT(cfg or CONFIGS["mini"]).eval()
    g = torch.Generator().manual_seed(seed)
    idx = torch.randint(0, 88, (4, 32), generator=g)
    tgt = torch.randint(0, 88, (4, 32), generator=g)
    m = apply_lora(copy.deepcopy(base), r=r, alpha=alpha)
    return base, m, idx, tgt


def test_init_equals_base():
    for cfg in (CONFIGS["mini"], LLAMA_MINI):
        base, m, idx, tgt = _setup(cfg)
        with torch.no_grad():
            d = (m(idx)[0] - base(idx)[0]).abs().max().item()
        assert d == 0.0, f"B = 0 harus membuat logit identik, dapat max|Δ| = {d}"


def test_only_adapter_grads():
    base, m, idx, tgt = _setup()
    m.train()
    _, loss = m(idx, tgt)
    loss.backward()
    frozen_with_grad = [n for n, p in m.named_parameters() if not p.requires_grad and p.grad is not None]
    assert frozen_with_grad == [], frozen_with_grad
    lora = [mod for mod in m.modules() if isinstance(mod, LoRALinear)]
    assert len(lora) == 8                                    # 2 blok × (c_attn, c_proj attn, c_fc, c_proj MLP)
    # langkah pertama: B = 0 → ∂L/∂A = s·Bᵀ g xᵀ = 0, sedangkan ∂L/∂B ≠ 0 (A acak)
    assert all(mod.A.grad.abs().max().item() == 0.0 for mod in lora)
    assert all(mod.B.grad.abs().max().item() > 0.0 for mod in lora)
    opt = torch.optim.AdamW(lora_parameters(m), lr=1e-2, weight_decay=0.0)
    opt.step(); opt.zero_grad()
    _, loss = m(idx, tgt)
    loss.backward()
    assert all(mod.A.grad.abs().max().item() > 0.0 for mod in lora)   # langkah kedua: A ikut bergerak


def test_few_steps_loss_decreases():
    base, m, idx, tgt = _setup()
    snap = {n: p.detach().clone() for n, p in m.named_parameters() if not p.requires_grad}
    opt = torch.optim.AdamW(lora_parameters(m), lr=1e-2, weight_decay=0.0)
    m.train()
    losses = []
    for _ in range(20):
        _, loss = m(idx, tgt)
        opt.zero_grad(); loss.backward(); opt.step()
        losses.append(loss.item())
    assert losses[-1] < losses[0], losses
    assert abs(losses[0] - math.log(88)) < 0.3                # model acak: loss awal ≈ ln V = 4,477
    assert all(torch.equal(p, snap[n]) for n, p in m.named_parameters() if n in snap), "bobot base berubah"


def test_merge_unmerge_roundtrip():
    base, m, idx, tgt = _setup(LLAMA_MINI)
    opt = torch.optim.AdamW(lora_parameters(m), lr=1e-2, weight_decay=0.0)
    m.train()
    for _ in range(10):                                      # latih sebentar supaya B ≠ 0
        _, loss = m(idx, tgt); opt.zero_grad(); loss.backward(); opt.step()
    m.eval()
    lora = [mod for mod in m.modules() if isinstance(mod, LoRALinear)]
    W0 = [mod.base.weight.detach().clone() for mod in lora]
    with torch.no_grad():
        la = m(idx)[0]
        for mod in lora: mod.merge()
        lb = m(idx)[0]
        for mod in lora: mod.unmerge()
        lc = m(idx)[0]
    assert (lb - la).abs().max().item() <= 1e-5
    assert (lc - la).abs().max().item() <= 1e-5
    assert max((mod.base.weight - w).abs().max().item() for mod, w in zip(lora, W0)) <= 1e-6
    merged = merge_lora(copy.deepcopy(m))
    assert not any(isinstance(mod, LoRALinear) for mod in merged.modules())
    with torch.no_grad():
        assert (merged(idx)[0] - la).abs().max().item() <= 1e-5


def test_param_count_formula():
    for cfg, r in ((CONFIGS["mini"], 1), (CONFIGS["mini"], 4), (LLAMA_MINI, 4), (LLAMA_MINI, 8)):
        torch.manual_seed(0)
        base = GPT(cfg)
        n_base = sum(p.numel() for p in base.parameters())
        expect = sum(r * (mod.in_features + mod.out_features) for name, mod in base.named_modules()
                     if isinstance(mod, nn.Linear) and name.split(".")[-1] in ("c_attn", "c_proj", "c_fc", "w1", "w2", "w3"))
        tr, tot = count_params(apply_lora(base, r=r, alpha=2.0 * r))
        assert tr == expect and tot == n_base + expect, (tr, expect, tot)
    torch.manual_seed(0)
    assert count_params(apply_lora(GPT(CONFIGS["mini"]), r=1, alpha=2.0)) == (1024, 30336)   # angka riset R23 §4.2


def test_rslora_scaling():
    lin = nn.Linear(16, 8)
    assert LoRALinear(lin, r=64, alpha=16.0).scaling == 0.25            # α/r
    assert LoRALinear(nn.Linear(16, 8), r=64, alpha=16.0, rslora=True).scaling == 2.0   # α/√r


def test_state_dict_roundtrip():
    base, m, idx, tgt = _setup(r=2, alpha=4.0)
    with torch.no_grad():
        for mod in m.modules():
            if isinstance(mod, LoRALinear):
                mod.B.normal_(0, 0.1)
    sd = lora_state_dict(m)
    assert len(sd) == 16 and all(k.endswith((".A", ".B")) for k in sd)
    torch.manual_seed(123)
    m2 = apply_lora(copy.deepcopy(base), r=2, alpha=4.0)
    load_lora_state_dict(m2, sd)
    with torch.no_grad():
        assert torch.equal(m(idx)[0], m2(idx)[0])


def test_spectrum_stats():
    g = np.random.default_rng(0)
    Wb = g.standard_normal((40, 30))
    D = g.standard_normal((40, 3)) @ g.standard_normal((3, 30))         # ΔW berrank tepat 3
    st = spectrum_stats(torch.tensor(Wb), torch.tensor(Wb + D))
    assert st["err"][4] < 1e-6 and st["r99"] <= 3 and st["err"][1] > 0.1
    s = np.array([3.0, 4.0])                                            # cek rumus energi: σ² = 16, 9 → E(1) = 0,64
    st2 = spectrum_stats(np.zeros((2, 2)), np.diag(s))
    assert abs(st2["err"][1] - math.sqrt(1 - 16 / 25)) < 1e-12 and st2["r50"] == 1 and st2["r90"] == 2


if __name__ == "__main__":
    import time
    t0 = time.time()
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn(); print("lulus", name)
    print(f"semua lulus · {time.time() - t0:.1f} detik")
