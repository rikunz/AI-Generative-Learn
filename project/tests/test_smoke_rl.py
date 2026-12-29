"""Smoke test RL (loss DPO, advantage GRPO, reward naik) pada GPT kursus preset 'smoke' (8.256 parameter).

Pemilik: M24 RLHF, DPO & GRPO (modules/m24-preferensi-rl/). Ditulis builder M24, 25 Des 2026.
Batas: ≤ 60 detik di CPU, model mainan saja (CURRICULUM §5). Di mesin pembuat seluruh berkas ±15–25 detik
(satu mesin, beban paralel). Jalankan dari folder project/:

    ..\\.work\\venv\\Scripts\\python.exe -m pytest tests/test_smoke_rl.py -q -s

Yang diperiksa (R24 §11.2):
  - test_dpo_loss_angka: contoh angka 0,630258; π_θ = π_ref → ln 2; bobot gradien σ(−z) = 0,467546.
  - test_grpo_advantage_angka: vektor uji R24 §7.4 (trl, populasi, tanpa skala); kelompok seragam → 0.
  - test_grpo_reward_naik: SFT pemanasan 100 langkah lalu GRPO 150 langkah (G 8, β 0, lr 3e-3): P(benar) naik ≥ 0,15.
  - test_dpo_margin_naik: DPO dari bobot acak (β 0,1, lr 1e-2): margin log-rasio > 0, akurasi pasangan > 0,5,
    dan P(benar) naik.
"""
import copy
import math
import time

import pytest
import torch

from llm_mini.dpo import dpo_loss, make_preference_pairs, train_dpo
from llm_mini.grpo import group_advantage, grpo_advantages, p_benar, sft_pemanasan_t6, train_grpo
from llm_mini.model import CONFIGS, GPT
from llm_mini.rng import Rng

torch.set_num_threads(4)


def test_dpo_loss_angka():
    loss, info = dpo_loss(torch.tensor([-11.5]), torch.tensor([-11.8]), torch.tensor([-12.0]), torch.tensor([-11.0]),
                          beta=0.1)
    assert abs(loss.item() - 0.630258) < 1e-6
    assert abs(info["reward_w"].item() - 0.05) < 1e-6 and abs(info["reward_l"].item() + 0.08) < 1e-6
    assert abs(info["weight"].item() - 0.467546) < 1e-6
    # π_θ = π_ref → z = 0 → loss = ln 2 untuk β berapa pun
    x = torch.tensor([-3.0, -7.5])
    for beta in (0.01, 0.1, 1.0):
        l0, _ = dpo_loss(x, x + 1, x, x + 1, beta=beta)
        assert abs(l0.item() - math.log(2)) < 1e-6
    # gradien autograd terhadap log π_w = −β σ(−z) (bobot dinamis paper DPO §4)
    lw = torch.tensor([-11.5], requires_grad=True)
    l, _ = dpo_loss(lw, torch.tensor([-11.8]), torch.tensor([-12.0]), torch.tensor([-11.0]), beta=0.1)
    l.backward()
    assert abs(lw.grad.item() + 0.1 * 0.467546) < 1e-6


def test_grpo_advantage_angka():
    r = torch.tensor([1.0, 0, 0, 1, 0, 0, 0, 0])
    a = group_advantage(r, "trl")
    assert torch.allclose(a, torch.tensor([1.619835, -0.539945, -0.539945, 1.619835] + [-0.539945] * 4), atol=1e-5)
    assert torch.allclose(group_advantage(r, "pop")[:2], torch.tensor([1.732051, -0.577350]), atol=1e-5)
    assert torch.allclose(group_advantage(r, "none")[:2], torch.tensor([0.75, -0.25]), atol=1e-6)
    assert torch.allclose(group_advantage(torch.tensor([0.0, 0.5, 1.0])), torch.tensor([-0.9998, 0.0, 0.9998]), atol=1e-4)
    assert abs(float(a.sum())) < 1e-5                                    # jumlah advantage satu kelompok = 0
    for mode in ("trl", "pop", "none"):                                  # kelompok seragam → tidak ada sinyal
        assert torch.equal(group_advantage(torch.ones(4), mode), torch.zeros(4))
        assert torch.equal(group_advantage(torch.zeros(8), mode), torch.zeros(8))
    batch = group_advantage(torch.tensor([[1.0, 0, 0, 1, 0, 0, 0, 0], [1, 1, 1, 1, 1, 1, 1, 1]]))
    assert torch.allclose(batch.reshape(-1), grpo_advantages(torch.tensor([1.0, 0, 0, 1, 0, 0, 0, 0] + [1.0] * 8), 8))


def test_grpo_reward_naik():
    t0 = time.time()
    torch.manual_seed(0)
    pol = GPT(CONFIGS["smoke"])
    assert pol.num_params() == 8256
    p_acak = p_benar(pol)
    p0 = sft_pemanasan_t6(pol, steps=100, lr=1e-2)                      # SFT dulu, lalu RL
    log = train_grpo(pol, G=8, steps=150, lr=3e-3, beta=0.0, seed=1)
    print(f"\nGRPO: P(benar) acak {p_acak:.4f}, sesudah SFT {p0:.4f} ->",
          [(r["step"], round(r["p_benar"], 4), r.get("frac_reward_zero_std")) for r in log],
          f"{time.time() - t0:.1f}s")
    assert log[0]["p_benar"] == pytest.approx(p0)
    assert log[-1]["p_benar"] >= p0 + 0.15


def test_dpo_margin_naik():
    t0 = time.time()
    torch.manual_seed(0)
    pol = GPT(CONFIGS["smoke"])
    ref = copy.deepcopy(pol)
    pairs = make_preference_pairs(256, Rng(2))
    log = train_dpo(pol, ref, pairs, beta=0.1, steps=100, lr=1e-2, log_every=25)
    print("\nDPO (step, margin, log-rasio disukai, log-rasio ditolak, akurasi pasangan, P(benar)):",
          [(r["step"], round(r["margin"], 3), round(r["logratio_w"], 3), round(r["logratio_l"], 3), round(r["acc"], 3),
            round(r["p_benar"], 4)) for r in log], f"{time.time() - t0:.1f}s")
    assert log[0]["margin"] == pytest.approx(0.0, abs=1e-6)             # π_θ = π_ref di langkah 0
    assert log[-1]["margin"] > 0 and log[-1]["acc"] > 0.5
    assert log[-1]["p_benar"] > log[0]["p_benar"]
