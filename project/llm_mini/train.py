r"""Loop training GPT mainan (kode lengkap; training sungguhan TIDAK dijalankan).

Pemilik: M13 GPT dari nol · rancangan: research/R13-gpt-dari-nol.md §2.7, §4.3, §11 (pola train.py nanoGPT, API torch 2.16).
Antarmuka dari stub orchestrator; isi ditulis builder M13 (25 Des 2026). Nama dan signature publik train(...) tidak
diubah karena dipakai: M16 (konfigurasi skala), M46.
Tingkat verifikasi: [smoke] ≤ 60 detik (tests/test_smoke_pretrain.py; 20 iterasi konfigurasi smoke ±0,5 detik).
Cabang GPU (autocast bf16/fp16, GradScaler aktif, AdamW fused, torch.compile): [tidak dijalankan: mesin tanpa GPU].
Dependensi inti hanya torch dan numpy.

Hyperparameter lanjutan adalah variabel modul (gaya nanoGPT, yang menimpanya lewat configurator.py); CLI di bawah
boleh mengubahnya. Pemakaian smoke (dari folder project/):
    python -m llm_mini.train --config smoke --max_iters 20 --batch_size 16 --learning_rate 1e-2 --warmup_iters 2 --eval_interval 10
"""
from __future__ import annotations

import dataclasses
import math
import os
import time
from contextlib import nullcontext

import numpy as np
import torch

from .model import CONFIGS, GPT

# ---- hyperparameter lanjutan (variabel modul, gaya nanoGPT) ---------------------------------------------------
warmup_iters = 50          # lr naik linear selama sekian iterasi pertama
min_lr_ratio = 0.1         # lr akhir cosine = learning_rate × rasio ini (nanoGPT: 6e-4 → 6e-5)
grad_accum = 1             # K micro-batch per langkah optimizer
grad_clip = 1.0            # potong norma gradien total; 0 = mati
eval_iters = 20            # batch per split saat estimate_loss
dtype = "bfloat16" if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else "float32"
compile_model = False      # torch.compile (inductor) butuh compiler C++; di Windows tanpa MSVC gagal
log_interval = 10


def get_lr(it: int, max_iters: int, learning_rate: float) -> float:
    """Warmup linear lalu cosine ke min_lr (get_lr nanoGPT; di sini lr_decay_iters = max_iters)."""
    min_lr = learning_rate * min_lr_ratio
    if it < warmup_iters:                                   # 1) warmup: (it+1)/(w+1), tidak pernah tepat 0
        return learning_rate * (it + 1) / (warmup_iters + 1)
    if it > max_iters:                                      # 3) sesudah jadwal: lantai
        return min_lr
    r = (it - warmup_iters) / max(1, max_iters - warmup_iters)
    return min_lr + 0.5 * (1.0 + math.cos(math.pi * r)) * (learning_rate - min_lr)   # 2) cosine


def get_batch(split: str, data_dir: str, batch_size: int, block_size: int, device: str = "cpu",
              generator: torch.Generator | None = None):
    """B jendela acak dari train.bin/val.bin; y = x digeser satu token. memmap dibuat ulang tiap batch (pola nanoGPT)."""
    data = np.memmap(os.path.join(data_dir, f"{split}.bin"), dtype=np.uint16, mode="r")
    ix = torch.randint(len(data) - block_size, (batch_size,), generator=generator)
    x = torch.stack([torch.from_numpy(data[i:i + block_size].astype(np.int64)) for i in ix])
    y = torch.stack([torch.from_numpy(data[i + 1:i + 1 + block_size].astype(np.int64)) for i in ix])
    return x.to(device), y.to(device)


def train(config_name: str = "mini", data_dir: str = "data/mini", out_dir: str = "out/mini", max_iters: int = 2000,
          batch_size: int = 32, learning_rate: float = 1e-3, weight_decay: float = 0.1, eval_interval: int = 200,
          seed: int = 1337, device: str = "cpu") -> dict:
    """Kembalikan ringkasan {"iters", "train_loss", "val_loss", "ckpt"}."""
    # [1] lingkungan: seed, presisi matmul, konteks autocast, GradScaler -------------------------------------
    torch.manual_seed(seed)
    torch.set_float32_matmul_precision("high")                       # izinkan TF32 untuk matmul float32 di GPU
    device_type = "cuda" if "cuda" in device else "cpu"
    ptdtype = {"float32": torch.float32, "bfloat16": torch.bfloat16, "float16": torch.float16}[dtype]
    ctx = nullcontext() if device_type == "cpu" or dtype == "float32" else torch.amp.autocast(device_type=device_type, dtype=ptdtype)
    scaler = torch.amp.GradScaler(device_type, enabled=(dtype == "float16"))   # bukan torch.cuda.amp (deprecated)
    if not os.path.exists(os.path.join(data_dir, "train.bin")):
        from .prepare_mini import prepare
        print("train.bin belum ada -> prepare_mini:", prepare(data_dir))
    # [2] model + optimizer dengan dua kelompok parameter ---------------------------------------------------
    cfg = dataclasses.replace(CONFIGS[config_name])
    model = GPT(cfg).to(device)
    optimizer = model.configure_optimizers(weight_decay, learning_rate, betas=(0.9, 0.95))
    raw_model = model                                                # simpan bobot dari sini, bukan modul ter-compile
    if compile_model:
        model = torch.compile(model)                                 # state_dict-nya berawalan "_orig_mod."
    print(f"parameter: {raw_model.num_params():,} | token per iterasi: {batch_size * cfg.block_size * grad_accum:,}")

    def batch(split):
        return get_batch(split, data_dir, batch_size, cfg.block_size, device)

    @torch.no_grad()
    def estimate_loss():                                             # [3] evaluasi: rata-rata eval_iters batch
        out = {}
        model.eval()                                                 # matikan dropout
        for split in ("train", "val"):
            losses = torch.zeros(eval_iters)
            for k in range(eval_iters):
                X, Y = batch(split)
                with ctx:
                    _, loss = model(X, Y)
                losses[k] = loss.item()
            out[split] = losses.mean().item()
        model.train()
        return out

    # [4] loop utama -----------------------------------------------------------------------------------------
    os.makedirs(out_dir, exist_ok=True)
    ckpt_path = os.path.join(out_dir, "ckpt.pt")
    best_val, ev, t0 = float("inf"), {}, time.time()
    X, Y = batch("train")                                            # batch pertama
    for it in range(max_iters + 1):
        lr = get_lr(it, max_iters, learning_rate)
        for g in optimizer.param_groups:
            g["lr"] = lr
        if it % eval_interval == 0 or it == max_iters:
            ev = estimate_loss()
            print(f"iter {it}: train {ev['train']:.4f} | val {ev['val']:.4f}")
            if ev["val"] < best_val and it > 0:                      # checkpoint hanya bila val membaik
                best_val = ev["val"]
                torch.save({"model": raw_model.state_dict(), "optimizer": optimizer.state_dict(),
                            "model_args": dataclasses.asdict(cfg),   # dict, bukan objek dataclass (weights_only)
                            "iter_num": it, "best_val_loss": best_val}, ckpt_path)
        if it == max_iters:
            break
        for micro in range(grad_accum):                              # akumulasi gradien: K micro-batch
            with ctx:
                _, loss = model(X, Y)
                loss = loss / grad_accum                             # .backward() menjumlahkan → bagi K
            X, Y = batch("train")                                    # ambil batch berikutnya selagi model bekerja
            scaler.scale(loss).backward()
        norm = float("nan")
        if grad_clip > 0:
            scaler.unscale_(optimizer)                               # wajib sebelum clipping bila fp16
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip).item()   # norma SEBELUM dipotong
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)
        if it % log_interval == 0:                                   # [5] logging
            dt = time.time() - t0
            t0 = time.time()
            per_it = dt / (log_interval if it else 1)
            tok_s = batch_size * cfg.block_size * grad_accum / max(per_it, 1e-9)
            print(f"iter {it}: loss {loss.item() * grad_accum:.4f} | lr {lr:.2e} | norm {norm:.3f} | "
                  f"{per_it * 1000:.1f} ms/iter | {tok_s:,.0f} token/detik")
    return {"iters": max_iters, "train_loss": ev.get("train"), "val_loss": ev.get("val"),
            "ckpt": ckpt_path if os.path.exists(ckpt_path) else None}


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Training GPT mainan (smoke test di CPU; jangan dipakai sebagai training sungguhan)")
    ap.add_argument("--config", default="mini", choices=sorted(CONFIGS))
    ap.add_argument("--data_dir", default="data/mini")
    ap.add_argument("--out_dir", default="out/mini")
    ap.add_argument("--max_iters", type=int, default=2000)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--learning_rate", type=float, default=1e-3)
    ap.add_argument("--weight_decay", type=float, default=0.1)
    ap.add_argument("--eval_interval", type=int, default=200)
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--warmup_iters", type=int, default=warmup_iters)
    ap.add_argument("--grad_accum", type=int, default=grad_accum)
    ap.add_argument("--eval_iters", type=int, default=eval_iters)
    ap.add_argument("--compile", action="store_true")
    a = ap.parse_args()
    torch.set_num_threads(min(4, torch.get_num_threads()))
    warmup_iters, grad_accum, eval_iters, compile_model = a.warmup_iters, a.grad_accum, a.eval_iters, a.compile
    print(train(a.config, a.data_dir, a.out_dir, a.max_iters, a.batch_size, a.learning_rate, a.weight_decay,
                a.eval_interval, a.seed, a.device))
