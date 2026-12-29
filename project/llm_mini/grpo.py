r"""GRPO untuk GPT kursus (advantage kelompok, rasio, clip, KL k3).

Pemilik: M24 RLHF, DPO & GRPO (modules/m24-preferensi-rl/) · rancangan: research/R24-preferensi-rl.md §2.5, §3.2,
§4.2, §11.2; FOUNDATION-SPEC §3.4 (loop sampling sendiri, karena generate.py milik M26 dibangun sesudah gelombang 4).
Antarmuka publik `group_advantage` dan `grpo_step` berasal dari stub orchestrator (Fase 0B, 24 Des 2026) dan tidak
diubah karena dipakai M46. Isi dan fungsi tambahan ditulis builder M24 (25 Des 2026). Dependensi: torch
(+ llm_mini.bahasa_mini untuk tugas mainan T6).

Tingkat verifikasi: [smoke] tests/test_smoke_rl.py (< 60 detik CPU): advantage = vektor uji R24 §7.4, kelompok
seragam → 0, dan P(benar) T6 naik pada GPT preset 'smoke'.

Konfigurasi selalu eksplisit (R24 §2.5): default di sini mengikuti trl 1.20.0 (beta = 0.0 → tanpa KL dan tanpa
model acuan; agregasi 'dapo'; advantage dibagi std sampel n−1 ditambah 1e-4), BUKAN "KL 0,04, loss per sequence"
dari paper DeepSeekMath. loss_type='grpo' memberi agregasi paper (rata-rata per sequence lalu per batch).

    A_i  = (r_i − mean(r)) / (std_{n−1}(r) + 1e-4)            satu kelompok = G jawaban untuk prompt yang sama
    ρ    = π_θ(o_t | ·) / π_θ_old(o_t | ·)
    obj  = min(ρ·A, clip(ρ, 1−ε, 1+ε)·A) − β·k3,   k3 = π_ref/π_θ − log(π_ref/π_θ) − 1 ≥ 0
    loss = −obj, dirata-rata atas token completion ('dapo': semua token aktif di batch; 'grpo': per sequence dulu)

Contoh:
    >>> group_advantage(torch.tensor([1., 0, 0, 1, 0, 0, 0, 0]))
    tensor([ 1.6198, -0.5399, -0.5399,  1.6198, -0.5399, -0.5399, -0.5399, -0.5399])
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from .bahasa_mini import ANGKA, PAIRS, STOI, VOCAB_CHAT, encode

DEFAULT_MAX_NEW = 2          # panjang completion bawaan grpo_step; override lewat atribut reward_fn.max_new


def group_advantage(rewards: torch.Tensor, mode: str = "trl") -> torch.Tensor:
    """'trl' = (r − mean)/(std_ddof1 + 1e−4); 'pop'; 'none'. Kelompok seragam → 0 (sama dengan SIM.grpo).

    rewards (G,) satu kelompok, atau (B, G) B kelompok; return bentuk yang sama.
    'pop' = (r − mean)/std populasi (n), seperti rumus paper bila std dibaca sebagai std populasi;
    'none' = r − mean (Dr. GRPO, trl scale_rewards="none"). G = 1 → std tak terdefinisi → advantage 0.
    """
    r = rewards.float()
    one = r.dim() == 1
    if one:
        r = r.unsqueeze(0)
    a = r - r.mean(-1, keepdim=True)
    if mode == "none":
        out = a
    elif mode == "pop":
        sd = r.std(-1, keepdim=True, correction=0)
        out = torch.where(sd > 0, a / sd.clamp_min(1e-12), torch.zeros_like(a))
    elif mode == "trl":
        sd = r.std(-1, keepdim=True, correction=1) if r.shape[-1] > 1 else torch.zeros_like(a[..., :1])
        out = a / (sd + 1e-4)                                             # seragam: a = 0 persis → 0
    else:
        raise ValueError(f"mode tidak dikenal: {mode}")
    return out.squeeze(0) if one else out


@torch.no_grad()
def sample_group(policy, prompt_ids: torch.Tensor, G: int, max_new: int, temperature: float = 1.0,
                 generator: torch.Generator | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """Rollout: G jawaban per prompt dengan sampling multinomial dari softmax(logit/T), tanpa KV cache.

    prompt_ids (B, Tp) long (semua prompt sepanjang Tp). Return ids (B·G, Tp + max_new) dengan urutan per kelompok
    (baris 0..G−1 = prompt 0) dan comp_mask (B·G, Tp + max_new) float, 1 pada token hasil sampling.
    Loop minimal ini setara langkah sampling generate() M26 tanpa top-k/top-p.
    """
    ids = prompt_ids.repeat_interleave(G, dim=0)                          # (B·G, Tp)
    for _ in range(max_new):
        logits, _ = policy(ids)
        probs = F.softmax(logits[:, -1].float() / temperature, dim=-1)
        nxt = torch.multinomial(probs, 1, generator=generator)            # (B·G, 1)
        ids = torch.cat([ids, nxt], dim=1)
    comp_mask = torch.zeros_like(ids, dtype=torch.float)
    comp_mask[:, prompt_ids.shape[1]:] = 1.0
    return ids, comp_mask


def token_logprobs(policy, ids: torch.Tensor, comp_mask: torch.Tensor | None = None) -> torch.Tensor:
    """Log-peluang tiap token ids[:, 1:] di bawah policy: (B·G, T−1). comp_mask diabaikan di sini (dipakai di loss)."""
    logits, _ = policy(ids[:, :-1])
    logp = F.log_softmax(logits.float(), dim=-1)
    return torch.gather(logp, 2, ids[:, 1:].unsqueeze(-1)).squeeze(-1)


def grpo_advantages(rewards: torch.Tensor, G: int, scale: str = "group", eps: float = 1e-4) -> torch.Tensor:
    """Bentuk rata (B·G,) → (B·G,), nama skala mengikuti trl: 'group' (std per kelompok), 'batch', 'none'."""
    r = rewards.float().view(-1, G)
    a = r - r.mean(1, keepdim=True)
    if scale == "group":
        sd = r.std(1, keepdim=True) if G > 1 else torch.zeros_like(a[:, :1])
        a = a / (sd + eps)
    elif scale == "batch":
        a = a / (rewards.float().std() + eps)
    elif scale != "none":
        raise ValueError(f"scale tidak dikenal: {scale}")
    return a.view(-1)


def grpo_loss(logp_new: torch.Tensor, logp_old: torch.Tensor, adv: torch.Tensor, mask: torch.Tensor, eps: float = 0.2,
              beta: float = 0.0, logp_ref: torch.Tensor | None = None, loss_type: str = "dapo") -> torch.Tensor:
    """Objektif ter-clip + KL k3 (opsional). logp_* (B·G, Tc) per token, adv (B·G,), mask (B·G, Tc)."""
    ratio = torch.exp(logp_new - logp_old)                                # = 1 pada iterasi pertama (on-policy)
    a = adv.unsqueeze(1)
    obj = torch.min(ratio * a, torch.clamp(ratio, 1 - eps, 1 + eps) * a)
    if beta and logp_ref is not None:
        d = logp_ref - logp_new
        obj = obj - beta * (torch.exp(d) - d - 1)                         # estimator k3, selalu ≥ 0
    if loss_type == "grpo":                                               # DeepSeekMath: 1/|o_i| per sequence lalu rata-rata
        return -((obj * mask).sum(1) / mask.sum(1).clamp(min=1)).mean()
    if loss_type == "dapo":                                               # default trl 1.20.0: rata-rata token aktif
        return -(obj * mask).sum() / mask.sum().clamp(min=1)
    raise ValueError(f"loss_type tidak dikenal: {loss_type}")


# ---------------------------------------------------------------- tugas mainan: T6 Bahasa Mini v1
def t6_prompts() -> torch.Tensor:
    """55 prompt 'a tambah b sama dengan' (a + b ≤ 9), bentuk (55, 5) long, urutan bahasa_mini.PAIRS."""
    return torch.tensor([encode([ANGKA[a], "tambah", ANGKA[b], "sama", "dengan"]) for a, b in PAIRS])


def reward_tambah(prompt_tokens, completion_tokens, vocab=VOCAB_CHAT) -> float:
    """Pemeriksa T6: 1,0 bila kata pertama completion = kata angka a + b, selain itu 0,0 (token lain diabaikan)."""
    w = [vocab[int(t)] for t in prompt_tokens]
    if len(w) < 3 or w[1] != "tambah" or w[0] not in ANGKA or w[2] not in ANGKA or not len(completion_tokens):
        return 0.0
    c = ANGKA.index(w[0]) + ANGKA.index(w[2])
    return 1.0 if c <= 9 and vocab[int(completion_tokens[0])] == ANGKA[c] else 0.0


reward_tambah.max_new = 1    # tugas T6 cukup satu token jawaban; grpo_step membaca atribut ini


@torch.no_grad()
def p_benar(policy, prompts: torch.Tensor | None = None) -> float:
    """Rata-rata P(kata jawaban benar sebagai token pertama completion) atas prompt T6, eksak dari softmax."""
    X = t6_prompts() if prompts is None else prompts
    words = [VOCAB_CHAT[int(t)] for t in X[:, 0]], [VOCAB_CHAT[int(t)] for t in X[:, 2]]
    y = torch.tensor([STOI[ANGKA[ANGKA.index(a) + ANGKA.index(b)]] for a, b in zip(*words)])
    logits, _ = policy(X)
    p = F.softmax(logits[:, -1].float(), dim=-1)
    return float(p[torch.arange(len(y)), y].mean())


def _state(model, lr: float, seed: int) -> dict:
    """Optimizer Adam dan generator sampling per model, dibuat sekali lalu dipakai ulang antar panggilan grpo_step."""
    st = getattr(model, "_grpo_state", None)
    if st is None or st["lr"] != lr or st["seed"] != seed:
        st = {"opt": torch.optim.Adam(model.parameters(), lr=lr), "gen": torch.Generator().manual_seed(seed),
              "lr": lr, "seed": seed}
        model._grpo_state = st                                            # atribut biasa, bukan parameter/buffer
    return st


def grpo_step(model, ref_model, prompts, reward_fn, G: int = 8, lr: float = 1e-4, clip: float = 0.2, beta: float = 0.0,
              seed: int = 1) -> dict:
    """Satu langkah GRPO on-policy (num_iterations = 1, jadi ρ = 1 dan clip belum aktif; gradien = REINFORCE
    dengan baseline rata-rata kelompok yang diskalakan std).

    prompts (B, Tp) long atau list of list int sama panjang; reward_fn(prompt_tokens, completion_tokens) → float.
    ref_model dipakai hanya bila beta > 0 (KL k3 masuk loss, bukan reward). Adam dan generator disimpan di
    model._grpo_state agar panggilan berurutan melanjutkan state yang sama. Panjang completion = reward_fn.max_new
    bila atribut itu ada, selain itu DEFAULT_MAX_NEW.
    Return dict: loss, reward_mean, reward_std (rata-rata std kelompok), frac_reward_zero_std, kl, adv_abs_mean.
    """
    if G < 2:
        raise ValueError("GRPO butuh G ≥ 2 jawaban per prompt (trl 1.20.0 juga menolak num_generations < 2)")
    st = _state(model, lr, seed)
    P = prompts if torch.is_tensor(prompts) else torch.tensor(prompts)
    B, Tp = P.shape
    max_new = int(getattr(reward_fn, "max_new", DEFAULT_MAX_NEW))
    model.train()
    ids, comp = sample_group(model, P, G, max_new, generator=st["gen"])  # rollout (tanpa gradien)
    rewards = torch.tensor([float(reward_fn(ids[i, :Tp].tolist(), ids[i, Tp:].tolist())) for i in range(B * G)])
    groups = rewards.view(B, G)
    adv = group_advantage(groups, "trl").reshape(-1)
    mask = comp[:, 1:]
    with torch.no_grad():
        logp_old = token_logprobs(model, ids)                             # π_θ_old = π_θ saat rollout
        logp_ref = token_logprobs(ref_model, ids) if (beta and ref_model is not None) else None
    logp_new = token_logprobs(model, ids)
    loss = grpo_loss(logp_new, logp_old, adv, mask, eps=clip, beta=beta, logp_ref=logp_ref, loss_type="dapo")
    st["opt"].zero_grad(set_to_none=True)
    loss.backward()
    st["opt"].step()
    kl = float("nan")
    if logp_ref is not None:
        d = (logp_ref - logp_new.detach())
        kl = float(((torch.exp(d) - d - 1) * mask).sum() / mask.sum())
    sd = groups.std(1, correction=1) if G > 1 else torch.zeros(B)
    return {"loss": float(loss.detach()), "reward_mean": float(rewards.mean()), "reward_std": float(sd.mean()),
            "frac_reward_zero_std": float((sd == 0).float().mean()), "kl": kl, "adv_abs_mean": float(adv.abs().mean())}


def sft_pemanasan_t6(policy, steps: int = 100, lr: float = 1e-2) -> float:
    """Pemanasan SFT mainan (pengganti tahap SFT M22 untuk tugas T6): cross-entropy kata jawaban, 55 soal sekaligus.

    RL dimulai dari kebijakan yang kadang sudah benar. Dari bobot acak (P(benar) ≈ 1/88) hampir semua kelompok
    GRPO seragam salah, sehingga advantage nol (lihat modul M24 §GRPO). Return P(benar) sesudah pemanasan.
    """
    X = t6_prompts()
    y = torch.tensor([STOI[ANGKA[a + b]] for a, b in PAIRS])
    opt = torch.optim.Adam(policy.parameters(), lr=lr)
    for _ in range(steps):
        logits, _ = policy(X)
        loss = F.cross_entropy(logits[:, -1], y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    return p_benar(policy, X)


def train_grpo(policy, prompts: torch.Tensor | None = None, G: int = 8, steps: int = 150, lr: float = 3e-3,
               beta: float = 0.0, ref=None, batch: int = 16, log_every: int = 25, seed: int = 1) -> list[dict]:
    """Loop GRPO minimal di tugas T6: tiap langkah B prompt acak × G jawaban, reward dari reward_tambah.

    Log tiap log_every langkah (dan langkah 0): P(benar) eksak atas 55 soal, reward rata-rata batch, porsi kelompok
    seragam (frac_reward_zero_std seperti log trl). lr 3e-3 hanya untuk model mainan; pada GPT 'smoke' lr 1e-2 sudah
    tidak stabil. LLM sungguhan memakai orde 1e-6 (paper DeepSeekMath dan default trl 1.20.0).
    """
    X = t6_prompts() if prompts is None else prompts
    policy.__dict__.pop("_grpo_state", None)                              # mulai dengan Adam dan generator baru
    gen = torch.Generator().manual_seed(seed + 1000)
    log = [{"step": 0, "p_benar": p_benar(policy, X)}]
    for step in range(1, steps + 1):
        idx = torch.randint(0, X.shape[0], (batch,), generator=gen)
        info = grpo_step(policy, ref, X[idx], reward_tambah, G=G, lr=lr, beta=beta, seed=seed)
        if step % log_every == 0:
            log.append({"step": step, "p_benar": p_benar(policy, X), "reward_mean": info["reward_mean"],
                        "frac_reward_zero_std": info["frac_reward_zero_std"], "kl": info["kl"]})
    return log
