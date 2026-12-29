r"""Supervised fine-tuning GPT mainan dengan label mask −100 (kode lengkap; training sungguhan TIDAK dijalankan).

Pemilik: M22 Instruction tuning & chat (modules/m22-instruction-tuning/) · rancangan: research/R22-instruction-tuning.md §2.4,
§4.3, §11.2. Antarmuka publik sft(...) berasal dari stub orchestrator (Fase 0B, 24 Des 2026); isi ditulis builder M22
(25 Des 2026). Nama dan signature publik tidak diubah karena dipakai: M24, M46. Fungsi tambahan (resize_vocab, collate,
sft_loss, evaluate, run) adalah rancangan R22 §11.2.
Tingkat verifikasi: [smoke] ≤ 60 detik (tests/test_smoke_sft.py; satu run lengkap 300 + 300 langkah ±10 detik di CPU).
Dependensi inti hanya torch.

Inti gagasan: SFT memakai loop, loss, dan optimizer yang SAMA dengan pretraining (train.py, M13). Yang berbeda hanya
(1) data: percakapan yang dirender template (chat_template.render_mini), (2) label: −100 di luar jawaban asisten,
(3) vocab: tiga special token baru sehingga tabel embedding 88 → 91 baris. GPT.forward (M13) memakai
F.cross_entropy(..., ignore_index=-100), jadi label −100 bisa dipakai langsung (FOUNDATION-SPEC §3.4).

Hyperparameter lanjutan adalah variabel modul (gaya train.py). Pemakaian (dari folder project/):
    python -m llm_mini.sft                         # tiga varian: asisten saja, latih semua, <|akhir|> tidak dilatih
    python -m llm_mini.sft --ckpt out/mini/ckpt.pt # mulai dari checkpoint train.py (kunci "model", "model_args")
"""
from __future__ import annotations

import dataclasses
import time

import torch
import torch.nn as nn

from . import bahasa_mini as bm
from .chat_template import AKHIR, IGNORE_INDEX, VOCAB_CHAT, labels_from, qa_messages, render_mini
from .model import CONFIGS, GPT, GPTConfig

# ---- hyperparameter lanjutan (variabel modul) ------------------------------------------------------------------
batch_size = 32           # percakapan per langkah
grad_clip = 1.0           # potong norma gradien total; 0 = mati
weight_decay = 0.0        # AdamW tanpa weight decay (model mainan, data kecil)
train_on_all = False      # True = "latih juga pada masukan" (instruction modelling, Shi dkk. 2024)
train_end_token = True    # False = <|akhir|> dikeluarkan dari mask (sengaja salah: model tidak belajar berhenti)
PAD = bm.EOS              # token pengisi masukan (labelnya selalu −100)


def resize_vocab(model: GPT, new_V: int) -> GPT:
    """Perbesar tabel embedding (dan lm_head yang diikat) ke new_V baris. Baris lama tidak berubah; baris baru = rata-rata
    baris lama (versi sederhana mean_resizing Hugging Face). Tambah k token → +k·d parameter karena embedding terikat."""
    old = model.transformer.wte.weight.data
    V, d = old.shape
    if new_V < V:
        raise ValueError(f"resize_vocab tidak memangkas tabel ({V} → {new_V}); jebakan resize_token_embeddings di HF")
    new = torch.empty(new_V, d, dtype=old.dtype)
    new[:V] = old
    new[V:] = old.mean(dim=0, keepdim=True)
    model.lm_head = nn.Linear(d, new_V, bias=False)
    model.lm_head.weight.data.copy_(new)
    model.transformer.wte = nn.Embedding(new_V, d)
    model.transformer.wte.weight = model.lm_head.weight              # ikat ulang (weight tying, arah sama dengan M13)
    model.config = dataclasses.replace(model.config, vocab_size=new_V)   # salinan: jangan ubah CONFIGS["mini"] bersama
    return model


def collate(convs: list[list[dict]], T: int, train_on_all: bool = False, train_end_token: bool = True):
    """Percakapan → (x, y, n_potong) berbentuk (N, T). y = label tergeser satu posisi: x[:, t] memprediksi y[:, t].
    Label −100 pada token yang tidak dilatih dan pada padding; percakapan yang lebih panjang dari T + 1 dipotong kanan."""
    xs, ys, n_trunc = [], [], 0
    for c in convs:
        ids, _, mask = render_mini(c, train_end_token=train_end_token)
        if train_on_all:
            mask = [1] * len(ids)                                    # posisi 0 tetap tidak pernah menjadi target
        lab = labels_from(ids, mask, IGNORE_INDEX)
        if len(ids) > T + 1:
            ids, lab, n_trunc = ids[:T + 1], lab[:T + 1], n_trunc + 1
        pad = T + 1 - len(ids)
        ids, lab = ids + [PAD] * pad, lab + [IGNORE_INDEX] * pad
        xs.append(ids[:-1])                                          # masukan: token 0 … T−1
        ys.append(lab[1:])                                           # target: label token 1 … T (pergeseran satu posisi)
    return torch.tensor(xs), torch.tensor(ys), n_trunc


def sft_loss(model: GPT, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Cross-entropy rata-rata hanya atas posisi berlabel (ignore_index=-100 di GPT.forward)."""
    _, loss = model(x, y)
    return loss


@torch.no_grad()
def answer(model: GPT, prompt_ids: list[int], max_new: int = 12) -> list[int]:
    """Greedy sampai <|akhir|> atau max_new token."""
    model.eval()
    idx, out = torch.tensor([prompt_ids]), []
    for _ in range(max_new):
        logits, _ = model(idx[:, -model.config.block_size:])
        nxt = int(logits[0, -1].argmax())
        out.append(nxt)
        if nxt == AKHIR:
            break
        idx = torch.cat([idx, torch.tensor([[nxt]])], dim=1)
    model.train()
    return out


@torch.no_grad()
def evaluate(model: GPT, convs: list[list[dict]], n_em: int = 100) -> dict:
    """Loss asisten (rata-rata per token jawaban + <|akhir|>), exact match greedy, isi benar, dan porsi yang berhenti sendiri."""
    model.eval()
    x, y, _ = collate(convs, model.config.block_size)
    loss = sft_loss(model, x, y).item()
    em = isi = stop = 0
    for c in convs[:n_em]:
        prompt, _, _ = render_mini(c[:1], add_generation_prompt=True)
        want = [VOCAB_CHAT.index(w) for w in c[1]["content"].split()]
        got = answer(model, prompt, len(want) + 3)
        em += int(got == want + [AKHIR])
        isi += int(got[:len(want)] == want)
        stop += int(AKHIR in got)
    n = min(n_em, len(convs))
    model.train()
    return {"loss_asisten": loss, "exact_match": em / n, "isi_benar": isi / n, "berhenti": stop / n}


def sft(model, conversations, steps: int = 200, lr: float = 1e-3, seed: int = 1) -> dict:
    """SFT di atas GPT mainan. conversations: daftar percakapan pesan {'role','content'} Bahasa Mini.
    Bila vocab model < 91, tabel embedding diperbesar dulu (3 special token). Loop = loop pretraining: batch → loss → backward
    → clip → AdamW. Variabel modul train_on_all / train_end_token memilih label. → ringkasan dict."""
    g = torch.Generator().manual_seed(seed)
    p_pre = model.num_params()
    if model.config.vocab_size < len(VOCAB_CHAT):
        resize_vocab(model, len(VOCAB_CHAT))
    X, Y, n_trunc = collate(conversations, model.config.block_size, train_on_all, train_end_token)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)   # dibuat SESUDAH resize
    hist, t0 = [], time.time()
    model.train()
    for it in range(steps):
        ix = torch.randint(len(X), (batch_size,), generator=g)
        loss = sft_loss(model, X[ix], Y[ix])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        if grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        opt.step()
        if it % 50 == 0 or it == steps - 1:
            hist.append((it, round(loss.item(), 4)))
    return {"steps": steps, "params_pre": p_pre, "params_post": model.num_params(), "truncated": n_trunc,
            "loss_first": hist[0][1], "loss_last": hist[-1][1], "hist": hist, "seconds": round(time.time() - t0, 2)}


def pretrain_smoke(seed: int = 0, iters: int = 300, lr: float = 3e-3) -> tuple[GPT, float]:
    """Pretraining asap preset mini (29.312 parameter) pada aliran Bahasa Mini '… </s>' (pengganti checkpoint train.py)."""
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed)
    cfg = dataclasses.replace(CONFIGS["mini"])
    model = GPT(cfg)
    data = torch.tensor(bm.stream(bm.corpus(5000, 1)), dtype=torch.long)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
    T = cfg.block_size
    for _ in range(iters):
        ix = torch.randint(len(data) - T - 1, (batch_size,), generator=g)
        xb = torch.stack([data[i:i + T] for i in ix])
        yb = torch.stack([data[i + 1:i + 1 + T] for i in ix])
        _, loss = model(xb, yb)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    return model, loss.item()


def run(seed: int = 0, pre_iters: int = 300, sft_iters: int = 300, lr: float = 3e-3, ckpt: str | None = None) -> dict:
    """Alur lengkap R22 §2.4: model dasar → tambah 3 special token → SFT pada qa(3000, 7) → evaluasi pada qa(200, 99)."""
    t0 = time.time()
    if ckpt:
        ck = torch.load(ckpt, map_location="cpu")
        model = GPT(GPTConfig(**ck["model_args"]))
        model.load_state_dict(ck["model"])
        pre_loss = float(ck.get("best_val_loss", float("nan")))
    else:
        model, pre_loss = pretrain_smoke(seed, pre_iters, lr)
    p_pre = model.num_params()
    old_rows = model.transformer.wte.weight.data.clone()
    resize_vocab(model, len(VOCAB_CHAT))
    assert torch.equal(model.transformer.wte.weight.data[:old_rows.shape[0]], old_rows)   # baris lama utuh
    test = [c[:2] for c in qa_messages(200, 99)]                     # satu pasang per percakapan uji
    before = evaluate(model, test)
    res = sft(model, qa_messages(3000, 7), steps=sft_iters, lr=lr, seed=seed)
    after = evaluate(model, test)
    return {"params_pre": p_pre, "params_post": model.num_params(), "pre_loss": round(pre_loss, 4), "truncated": res["truncated"],
            "before": {k: round(v, 4) for k, v in before.items()}, "after": {k: round(v, 4) for k, v in after.items()},
            "hist": res["hist"], "seconds": round(time.time() - t0, 1), "model": model}


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="SFT GPT mainan Bahasa Mini (smoke test di CPU; bukan training sungguhan)")
    ap.add_argument("--ckpt", default=None, help="checkpoint train.py (opsional)")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    torch.set_num_threads(min(4, torch.get_num_threads()))
    for name, toa, end in (("asisten_saja", False, True), ("latih_semua", True, True), ("tanpa_akhir", False, False)):
        train_on_all, train_end_token = toa, end
        r = run(seed=a.seed, ckpt=a.ckpt)
        b, f = r["before"], r["after"]
        print(f"{name}: param {r['params_pre']} -> {r['params_post']} | loss pretrain {r['pre_loss']} | "
              f"loss asisten uji {b['loss_asisten']} -> {f['loss_asisten']} | exact match {b['exact_match']:.2f} -> {f['exact_match']:.2f} | "
              f"isi benar {f['isi_benar']:.2f} | berhenti {b['berhenti']:.2f} -> {f['berhenti']:.2f} | {r['seconds']} dtk", flush=True)
        print("   loss training per 50 langkah:", r["hist"], flush=True)
