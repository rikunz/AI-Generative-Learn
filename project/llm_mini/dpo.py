r"""DPO untuk GPT kursus (loss pasangan, reward implisit).

Pemilik: M24 RLHF, DPO & GRPO (modules/m24-preferensi-rl/) · rancangan: research/R24-preferensi-rl.md §2.4, §4.2, §11.2.
Antarmuka publik `dpo_loss` berasal dari stub orchestrator (Fase 0B, 24 Des 2026) dan tidak diubah karena dipakai M46.
Isi fungsi dan fungsi tambahan (sequence_logprobs, make_preference_pairs, train_dpo, p_benar) ditulis builder M24
(25 Des 2026). Dependensi: torch (+ llm_mini.bahasa_mini dan llm_mini.rng untuk data mainan).

Tingkat verifikasi: [smoke] tests/test_smoke_rl.py (< 60 detik CPU): loss pasangan dengan π_θ = π_ref tepat ln 2,
contoh angka R24 = 0,630258, dan margin log-rasio naik pada GPT preset 'smoke' (8.256 parameter).

Rumus (R24 §2.4):
    z = β[(log π_θ(y_w|x) − log π_ref(y_w|x)) − (log π_θ(y_l|x) − log π_ref(y_l|x))]
    L = −log σ(z)
    label_smoothing ε > 0: L = −(1−ε) log σ(z) − ε log σ(−z)   (cDPO: label lunak p = 1 − ε; optimum berhingga
                                                                  βΔ* = logit(1 − ε). Ini BUKAN loss 'robust' trl,
                                                                  yang membagi selisih kedua suku dengan 1 − 2ε.)
    reward implisit r̂(x, y) = β·log π_θ(y|x)/π_ref(y|x)

Contoh:
    >>> import torch
    >>> loss, info = dpo_loss(torch.tensor([-11.5]), torch.tensor([-11.8]), torch.tensor([-12.0]), torch.tensor([-11.0]))
    >>> round(loss.item(), 6), round(info["reward_w"].item(), 6), round(info["reward_l"].item(), 6)
    (0.630258, 0.05, -0.08)
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from .bahasa_mini import ANGKA, PAIRS, encode
from .rng import Rng


def sequence_logprobs(model, ids: torch.Tensor, comp_mask: torch.Tensor) -> torch.Tensor:
    """Jumlah log-peluang token completion per baris.

    ids (B, T) long; comp_mask (B, T) float, 1 pada token completion (token prompt dan padding 0).
    Token ke-t diprediksi dari posisi t−1, jadi logit diambil dari ids[:, :-1] dan label dari ids[:, 1:].
    Return (B,) = log π(y | x).
    """
    logits, _ = model(ids[:, :-1])                                        # (B, T−1, V)
    logp = F.log_softmax(logits.float(), dim=-1)                          # stabil: jangan log(softmax(·))
    tok = torch.gather(logp, 2, ids[:, 1:].unsqueeze(-1)).squeeze(-1)     # (B, T−1) log-peluang token sungguhan
    return (tok * comp_mask[:, 1:]).sum(-1)                               # (B,)


def dpo_loss(logp_w: torch.Tensor, logp_l: torch.Tensor, ref_logp_w: torch.Tensor, ref_logp_l: torch.Tensor,
             beta: float = 0.1, label_smoothing: float = 0.0) -> tuple[torch.Tensor, dict]:
    """−log σ(β[(log π_w − log π_ref,w) − (log π_l − log π_ref,l)]); info: reward implisit, akurasi pasangan.

    Semua masukan (B,) log-peluang sequence. Return (loss skalar, info) dengan info berisi tensor terlepas dari graf:
    z (B,), reward_w (B,), reward_l (B,), margin (skalar, rata-rata reward_w − reward_l), acc (skalar, porsi z > 0),
    weight (B,) = σ(−z), bobot gradien per pasangan (besar bila model masih salah mengurutkan).
    """
    if not 0.0 <= label_smoothing < 0.5:
        raise ValueError("label_smoothing harus di [0, 0,5)")
    rw = beta * (logp_w - ref_logp_w)                                     # reward implisit jawaban disukai
    rl = beta * (logp_l - ref_logp_l)                                     # reward implisit jawaban ditolak
    z = rw - rl
    loss = -F.logsigmoid(z)                                               # F.logsigmoid stabil untuk z sangat negatif
    if label_smoothing > 0:
        loss = (1 - label_smoothing) * loss - label_smoothing * F.logsigmoid(-z)
    info = {"z": z.detach(), "reward_w": rw.detach(), "reward_l": rl.detach(), "margin": (rw - rl).detach().mean(),
            "acc": (z.detach() > 0).float().mean(), "weight": torch.sigmoid(-z.detach())}
    return loss.mean(), info


def _t6_ids(a: int, b: int, c: int) -> list[int]:
    """Prompt + jawaban templat T6 Bahasa Mini v1: 'a tambah b sama dengan c' (tanpa <s>, tanpa titik penutup)."""
    return encode([ANGKA[a], "tambah", ANGKA[b], "sama", "dengan", ANGKA[c]])


def make_preference_pairs(n: int, rng: Rng, task: str = "bahasa_mini_t6") -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """n pasangan preferensi T6: disukai = jumlah benar, ditolak = kata angka lain (seragam atas 9 sisanya).

    Satu rng.uniform() untuk pasangan (a, b) dari 55 pasangan a + b ≤ 9, satu lagi untuk jawaban salah.
    Return ids_w (n, 6), ids_l (n, 6), comp_mask (n, 6): 1 hanya pada kata jawaban (posisi 5), 0 pada prompt.
    """
    if task != "bahasa_mini_t6":
        raise ValueError(f"task tidak dikenal: {task}")
    W, L = [], []
    for _ in range(n):
        a, b = PAIRS[int(rng.uniform() * len(PAIRS))]
        c = a + b
        k = int(rng.uniform() * 9)
        salah = k if k < c else k + 1                                      # 0..9 kecuali c
        W.append(_t6_ids(a, b, c))
        L.append(_t6_ids(a, b, salah))
    ids_w, ids_l = torch.tensor(W), torch.tensor(L)
    comp_mask = torch.zeros_like(ids_w, dtype=torch.float)
    comp_mask[:, 5] = 1.0                                                 # hanya kata jawaban
    return ids_w, ids_l, comp_mask


@torch.no_grad()
def p_benar(policy) -> float:
    """Rata-rata P(kata jawaban benar | 'a tambah b sama dengan') atas 55 soal T6, dihitung eksak dari softmax."""
    X = torch.tensor([_t6_ids(a, b, a + b)[:5] for a, b in PAIRS])
    y = torch.tensor([encode([ANGKA[a + b]])[0] for a, b in PAIRS])
    logits, _ = policy(X)
    p = F.softmax(logits[:, -1].float(), dim=-1)
    return float(p[torch.arange(len(PAIRS)), y].mean())


def train_dpo(policy, ref, pairs, beta: float = 0.1, steps: int = 100, lr: float = 1e-2, log_every: int = 25,
              batch: int = 64, seed: int = 0, label_smoothing: float = 0.0) -> list[dict]:
    """Loop DPO minimal: Adam pada policy, ref beku; log-peluang acuan dihitung sekali (seperti precompute_ref_log_probs).

    pairs = (ids_w, ids_l, comp_mask) dari make_preference_pairs. Tiap langkah mengambil minibatch acak (torch.Generator
    ber-seed). Log tiap log_every langkah (dan langkah 0): loss minibatch, margin log-rasio rata-rata seluruh data,
    log-rasio disukai/ditolak, akurasi pasangan, P(benar) T6. Learning rate 1e-2 hanya untuk model mainan; LLM
    sungguhan memakai orde 1e-6 (paper DPO dan default trl 1.20.0).
    """
    ids_w, ids_l, mask = pairs
    ref.eval()
    for p in ref.parameters():
        p.requires_grad_(False)
    with torch.no_grad():                                                 # π_ref dihitung sekali
        ref_w, ref_l = sequence_logprobs(ref, ids_w, mask), sequence_logprobs(ref, ids_l, mask)
    opt = torch.optim.Adam(policy.parameters(), lr=lr)
    gen = torch.Generator().manual_seed(seed)
    n = ids_w.shape[0]

    def snapshot(step: int, loss: float | None) -> dict:
        with torch.no_grad():
            lw = sequence_logprobs(policy, ids_w, mask) - ref_w           # log-rasio disukai
            ll = sequence_logprobs(policy, ids_l, mask) - ref_l           # log-rasio ditolak
        rec = {"step": step, "margin": float((lw - ll).mean()), "logratio_w": float(lw.mean()),
               "logratio_l": float(ll.mean()), "acc": float(((lw - ll) > 0).float().mean()), "p_benar": p_benar(policy)}
        if loss is not None:
            rec["loss"] = loss
        return rec

    log = [snapshot(0, None)]
    for step in range(1, steps + 1):
        idx = torch.randint(0, n, (min(batch, n),), generator=gen)
        pw = sequence_logprobs(policy, ids_w[idx], mask[idx])
        pl = sequence_logprobs(policy, ids_l[idx], mask[idx])
        loss, _ = dpo_loss(pw, pl, ref_w[idx], ref_l[idx], beta=beta, label_smoothing=label_smoothing)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step % log_every == 0:
            log.append(snapshot(step, float(loss.detach())))
    return log
