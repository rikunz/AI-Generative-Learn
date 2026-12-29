r"""Sampling sederhana dari checkpoint GPT mainan, dengan dan tanpa KV cache.

Pemilik: M13 GPT dari nol · rancangan: research/R13-gpt-dari-nol.md §2.11–§2.12, §4.4, §11.
Antarmuka dari stub orchestrator; isi ditulis builder M13 (25 Des 2026). Nama dan signature publik sample(...) tidak
diubah karena dipakai: M13 (lab dan kode). sample_kv dan sample_next adalah tambahan M13 dengan pola yang sama.
Tingkat verifikasi: [dijalankan] (tests/test_smoke_pretrain.py: greedy dengan dan tanpa cache identik;
modules/m13-gpt-dari-nol/code/kv_cache_uji.py pada stories260K). Dependensi inti hanya torch.

Loop sampling minimal milik M13 (temperature dan top-k); generasi lengkap (top-p, min-p, penalti) milik generate.py
(M26). Model tidak menyimpan apa pun di antara langkah: setiap langkah membaca ulang konteks (tanpa cache) atau
membaca K, V yang sudah dihitung untuk konteks yang sama (dengan cache). Keluarannya sama; biayanya berbeda.

Pemakaian (dari folder project/, sesudah train.py menulis out/mini/ckpt.pt):
    python -m llm_mini.sample --out_dir out/mini --start "</s>" --max_new_tokens 30 --temperature 0.8 --top_k 20 --kv_cache
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


def _generator(seed: int | None) -> torch.Generator | None:
    return None if seed is None else torch.Generator().manual_seed(seed)


def sample_next(logits: torch.Tensor, temperature: float = 1.0, top_k: int | None = None,
                generator: torch.Generator | None = None) -> torch.Tensor:
    """logits (B, V) posisi terakhir → token berikutnya (B, 1). temperature 0 = argmax (greedy)."""
    if temperature == 0:
        return logits.argmax(dim=-1, keepdim=True)
    logits = logits / temperature
    if top_k is not None and top_k > 0:
        v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
        logits = logits.masked_fill(logits < v[:, [-1]], float("-inf"))     # di bawah peringkat k → −∞
    return torch.multinomial(F.softmax(logits, dim=-1), num_samples=1, generator=generator)


@torch.no_grad()
def sample(model, idx: torch.Tensor, max_new_tokens: int, temperature: float = 1.0, top_k: int | None = None,
           seed: int | None = None) -> torch.Tensor:
    """Tanpa cache (pola generate nanoGPT): tiap langkah forward penuh atas konteks yang dipotong ke block_size."""
    g, T = _generator(seed), model.config.block_size
    model.eval()
    for _ in range(max_new_tokens):
        idx_cond = idx if idx.size(1) <= T else idx[:, -T:]      # token di luar jendela benar-benar hilang
        logits, _ = model(idx_cond)                               # (B, t, V): semua posisi dihitung ulang
        idx = torch.cat([idx, sample_next(logits[:, -1, :], temperature, top_k, g)], dim=1)
    return idx


@torch.no_grad()
def sample_kv(model, idx: torch.Tensor, max_new_tokens: int, temperature: float = 1.0, top_k: int | None = None,
              seed: int | None = None) -> torch.Tensor:
    """Dengan KV cache: prefill prompt sekali, lalu satu token per langkah. Posisi tidak bisa digeser melewati block_size."""
    if idx.size(1) + max_new_tokens > model.config.block_size + 1:
        raise ValueError("prompt + token baru melebihi block_size; versi tanpa cache (sample) memotong konteks")
    g = _generator(seed)
    model.eval()
    cache = model.new_cache(idx.size(0))
    logits, _ = model(idx, cache=cache)                           # prefill: seluruh prompt dalam satu forward
    for i in range(max_new_tokens):
        nxt = sample_next(logits[:, -1, :], temperature, top_k, g)
        idx = torch.cat([idx, nxt], dim=1)
        if i < max_new_tokens - 1:
            logits, _ = model(nxt, cache=cache)                   # decode: hanya token baru, K/V lama dibaca dari cache
    return idx


if __name__ == "__main__":
    import argparse
    import os
    import time

    from . import bahasa_mini as bm
    from .model import GPT, GPTConfig

    ap = argparse.ArgumentParser(description="Bangkitkan teks Bahasa Mini dari ckpt.pt")
    ap.add_argument("--out_dir", default="out/mini")
    ap.add_argument("--start", default="</s>")
    ap.add_argument("--max_new_tokens", type=int, default=30)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top_k", type=int, default=None)
    ap.add_argument("--seed", type=int, default=1948)
    ap.add_argument("--kv_cache", action="store_true")
    a = ap.parse_args()
    ck = torch.load(os.path.join(a.out_dir, "ckpt.pt"), map_location="cpu")   # default weights_only=True
    model = GPT(GPTConfig(**ck["model_args"]))
    model.load_state_dict(ck["model"])
    idx = torch.tensor([[bm.STOI[w] for w in a.start.split()]])
    fn = sample_kv if a.kv_cache else sample
    t0 = time.perf_counter()
    out = fn(model, idx, a.max_new_tokens, a.temperature, a.top_k, a.seed)
    dt = time.perf_counter() - t0
    print(" ".join(bm.VOCAB[i] for i in out[0].tolist()))
    print(f"{a.max_new_tokens / dt:.0f} token/detik | KV cache {'ya' if a.kv_cache else 'tidak'} | "
          f"iter ckpt {ck['iter_num']} | val {ck['best_val_loss']:.4f}")
