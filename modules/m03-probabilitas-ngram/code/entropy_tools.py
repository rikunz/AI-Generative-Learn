"""entropy_tools.py — surprisal, entropy, cross-entropy, KL, perplexity, softmax, log-sum-exp (M03).

[dijalankan] Python 3.12.10, numpy 2.5.5, torch 2.16.0+cpu di .work/venv, 24 Des 2026. Hitungan biasa, bukan training.

Fungsi murni Python (list float masuk, float keluar) supaya setiap langkah bisa dibaca dan dicek
dengan tangan. Bagian demo_torch() mencocokkan hasilnya dengan fungsi PyTorch yang dipakai saat
training sungguhan.

Jalankan dari folder modul:
    ../../.work/venv/Scripts/python.exe code/entropy_tools.py
"""
from __future__ import annotations

import math


def _cek(p, nama="p"):
    assert all(x >= 0 for x in p), f"{nama} memuat nilai negatif"
    assert abs(sum(p) - 1) < 1e-9, f"{nama} tidak berjumlah 1"


def surprisal(px: float, base: float = 2.0) -> float:
    """Kejutan satu kejadian: -log p. Basis 2 → bit, basis e → nat."""
    return math.inf if px == 0 else -math.log(px, base)


def entropy(p, base: float = 2.0) -> float:
    """H(p) = -Σ p log p, dengan 0·log 0 = 0."""
    _cek(p)
    return -sum(x * math.log(x, base) for x in p if x > 0)


def cross_entropy(p, q, base: float = 2.0) -> float:
    """H(p, q) = -Σ p log q: biaya rata-rata bila data dari p dikodekan dengan model q."""
    _cek(p)
    _cek(q, "q")
    h = 0.0
    for pi, qi in zip(p, q):
        if pi == 0:
            continue
        if qi == 0:
            return math.inf  # model memberi peluang 0 pada kejadian yang nyata terjadi
        h -= pi * math.log(qi, base)
    return h


def kl(p, q, base: float = 2.0) -> float:
    """D_KL(p || q) = H(p, q) - H(p) ≥ 0 (ketaksamaan Gibbs)."""
    return cross_entropy(p, q, base) - entropy(p, base)


def perplexity(p, q=None, base: float = 2.0) -> float:
    """PPL = base^H. Tanpa q: perplexity sumber; dengan q: perplexity model q pada data dari p."""
    h = entropy(p, base) if q is None else cross_entropy(p, q, base)
    return base ** h


def softmax(logits, T: float = 1.0):
    """softmax stabil dengan temperature: kurangi maksimum sebelum exp."""
    assert T > 0, "temperature harus > 0"
    z = [x / T for x in logits]
    m = max(z)
    e = [math.exp(x - m) for x in z]
    s = sum(e)
    return [x / s for x in e]


def logsumexp(z) -> float:
    """log Σ exp(z_i) = m + log Σ exp(z_i - m), m = max z."""
    m = max(z)
    if m == -math.inf:
        return -math.inf
    return m + math.log(sum(math.exp(x - m) for x in z))


def _uji():
    p, q, u = [0.5, 0.25, 0.125, 0.125], [0.7, 0.1, 0.1, 0.1], [0.25] * 4
    assert abs(entropy(p) - 1.75) < 1e-12
    assert abs(cross_entropy(p, u) - 2.0) < 1e-12
    assert abs(cross_entropy(p, q) - 1.918251) < 1e-6
    assert abs(kl(p, q) - 0.168251) < 1e-6 and abs(kl(q, p) - 0.143220) < 1e-6  # tidak simetris
    assert cross_entropy(p, q) >= entropy(p)  # Gibbs
    assert abs(perplexity(p) - 2 ** 1.75) < 1e-12 and abs(perplexity(u) - 4) < 1e-12
    assert abs(entropy(p, math.e) - 1.213008) < 1e-6  # nat
    assert cross_entropy([1, 0], [0, 1]) == math.inf
    assert abs(logsumexp([1000, 1001, 1002]) - 1002.4076059644) < 1e-9
    assert abs(logsumexp([-1000, -1001, -1002]) - (-999.5923940356)) < 1e-9
    assert abs(logsumexp([3, 3, 3, 3]) - (3 + math.log(4))) < 1e-12
    for T, H in [(0.5, 0.453668), (1.0, 0.846738), (2.0, 1.026244)]:
        assert abs(entropy(softmax([2.0, 1.0, 0.1], T), math.e) - H) < 1e-6
    a, b, c = [0.9, 0.1], [0.5, 0.5], [0.1, 0.9]
    assert kl(a, c) > kl(a, b) + kl(b, c)  # melanggar ketaksamaan segitiga: KL bukan jarak
    print("entropy_tools: semua assert lolos")


def demo_angka():
    p, q, u = [0.5, 0.25, 0.125, 0.125], [0.7, 0.1, 0.1, 0.1], [0.25] * 4
    print("\n# contoh 4 simbol (nasi, roti, sate, ikan)")
    print("surprisal p (bit):", [round(surprisal(x), 4) for x in p])
    print("surprisal q (bit):", [round(surprisal(x), 4) for x in q])
    for nama, v in [("H(p)", entropy(p)), ("H(q)", entropy(q)), ("H(p,q)", cross_entropy(p, q)), ("H(q,p)", cross_entropy(q, p)),
                    ("KL(p||q)", kl(p, q)), ("KL(q||p)", kl(q, p)), ("H(p,u)", cross_entropy(p, u)), ("KL(p||u)", kl(p, u)), ("KL(u||p)", kl(u, p))]:
        print(f"{nama:9s} = {v:.6f} bit = {v * math.log(2):.6f} nat")
    print(f"PPL(p) = {perplexity(p):.6f}   PPL model q pada data p = {perplexity(p, q):.6f}")
    a, b, c = [0.9, 0.1], [0.5, 0.5], [0.1, 0.9]
    print(f"segitiga: KL(A||C) = {kl(a, c):.4f} > KL(A||B) + KL(B||C) = {kl(a, b):.4f} + {kl(b, c):.4f} = {kl(a, b) + kl(b, c):.4f}")

    print("\n# MLE: setelah 'makan' teramati nasi 4, roti 3, sate 2, ikan 1")
    cnt = [4, 3, 2, 1]
    for nama, th in [("MLE (0,4 0,3 0,2 0,1)", [0.4, 0.3, 0.2, 0.1]), ("seragam", [0.25] * 4), ("(0,3 0,3 0,2 0,2)", [0.3, 0.3, 0.2, 0.2])]:
        nll = -sum(c * math.log(t) for c, t in zip(cnt, th))
        print(f"NLL {nama:22s} = {nll:.4f} nat ({nll / sum(cnt):.4f} per token)")

    print("\n# softmax logit [2, 1, 0,1] pada beberapa temperature")
    for T in [0.1, 0.5, 1.0, 2.0, 10.0]:
        pr = softmax([2.0, 1.0, 0.1], T)
        H = entropy(pr, math.e)
        print(f"T = {T:4}: p = {[round(x, 6) for x in pr]}  H = {H:.6f} nat  PPL = {math.exp(H):.4f}")

    print("\n# log-sum-exp dan batas overflow")
    import numpy as np

    print("ambang exp float32 = ln(max float32) =", round(float(np.log(np.finfo(np.float32).max)), 4))
    print("ambang exp float64 = ln(max float64) =", round(float(np.log(np.finfo(np.float64).max)), 4))
    with np.errstate(over="ignore", invalid="ignore"):
        z = np.array([1000.0, 1001.0, 1002.0])
        e = np.exp(z)
        print("naif: exp(z) =", e, " softmax naif =", e / e.sum())
    print("stabil: lse =", f"{logsumexp([1000, 1001, 1002]):.10f}", " softmax =", [round(x, 6) for x in softmax([1000, 1001, 1002])])
    print("lse([-1000, -1001, -1002]) =", f"{logsumexp([-1000, -1001, -1002]):.10f}")
    print("lse([88, 89]) =", f"{logsumexp([88, 89]):.10f}")

    print("\n# loss awal model seragam = ln V")
    for V in [4, 27, 87, 512, 50257]:
        print(f"V = {V:6d}: ln V = {math.log(V):.4f} nat (PPL = V)")


def demo_torch():
    import torch
    import torch.nn.functional as F

    torch.set_num_threads(4)
    print("\n# PyTorch", torch.__version__)
    logits = torch.tensor([[2.0, 1.0, 0.1], [0.5, 2.5, 0.3], [1.2, 0.2, 3.0]])
    target = torch.tensor([0, 1, 2])
    print("cross_entropy none :", F.cross_entropy(logits, target, reduction="none"))
    print("cross_entropy mean :", round(F.cross_entropy(logits, target).item(), 6))
    print("cross_entropy sum  :", round(F.cross_entropy(logits, target, reduction="sum").item(), 6))
    print("nll(log_softmax)   :", round(F.nll_loss(torch.log_softmax(logits, -1), target).item(), 6))
    print("ignore_index -100  :", round(F.cross_entropy(logits, torch.tensor([0, -100, 2])).item(), 6))
    print("label_smoothing 0,1:", round(F.cross_entropy(logits, target, label_smoothing=0.1).item(), 6))
    print("JEBAKAN softmax dulu:", round(F.cross_entropy(torch.softmax(logits, -1), target).item(), 6))
    z = torch.tensor([2.0, 1.0, 0.1], requires_grad=True)
    F.cross_entropy(z.unsqueeze(0), torch.tensor([0])).backward()
    print("grad logit         :", [round(v, 6) for v in z.grad.tolist()], " softmax - onehot:", [round(v, 6) for v in (torch.softmax(z.detach(), -1) - torch.tensor([1.0, 0, 0])).tolist()])
    print("logsumexp [1000..] :", torch.logsumexp(torch.tensor([1000.0, 1001.0, 1002.0]), 0).item())
    print("exp(89) float32    :", torch.exp(torch.tensor(89.0)).item())
    print("log(softmax([0,120])):", torch.log(torch.softmax(torch.tensor([0.0, 120.0]), -1)).tolist())
    print("log_softmax([0,120]) :", torch.log_softmax(torch.tensor([0.0, 120.0]), -1).tolist())
    g = torch.Generator().manual_seed(42)
    s = torch.multinomial(torch.tensor([0.5, 0.25, 0.125, 0.125]), 10000, replacement=True, generator=g)
    print("multinomial 10.000 :", [round(v, 4) for v in (torch.bincount(s, minlength=4).float() / 10000).tolist()])
    c = torch.distributions.Categorical(probs=torch.tensor([0.5, 0.25, 0.125, 0.125]))
    print("Categorical        : entropy", round(c.entropy().item(), 6), "nat, perplexity", round(c.perplexity().item(), 6), ", log_prob(0)", round(c.log_prob(torch.tensor(0)).item(), 6))


if __name__ == "__main__":
    _uji()
    demo_angka()
    try:
        demo_torch()
    except ImportError:
        print("torch tidak terpasang: demo_torch dilewati")
