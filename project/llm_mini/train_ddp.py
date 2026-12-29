r"""Training terdistribusi (DDP) untuk GPT kursus: versi banyak-proses dari train.py (M13).

Pemilik: M16 Training skala besar (modules/m16-training-skala/) · rancangan: research/R16-training-skala.md §4.4, §11.2.
Antarmuka dari stub orchestrator (Fase 0B, 24 Des 2026): nama dan signature publik main(config_path) tidak diubah
karena dipakai: M46. Isi ditulis builder M16 (25 Des 2026).

Tingkat verifikasi:
  [smoke] 2 proses CPU, backend gloo, Windows: modules/m16-training-skala/code/smoke_train_ddp.py (±30–60 detik
          termasuk antrean slot torch mesin pembuat): kesetaraan gradien DDP = gradien batch gabungan, loss turun,
          checksum bobot kedua rank identik.
  [tidak dijalankan: mesin pembuat tanpa GPU] cabang NCCL/CUDA (device cuda:LOCAL_RANK, autocast bf16).
Dependensi inti hanya torch dan numpy.

Apa yang berbeda dari train.py:
  1. torchrun mengisi RANK, LOCAL_RANK, WORLD_SIZE; setiap proses memanggil init_process_group.
  2. model dibungkus DistributedDataParallel: bobot rank 0 disiarkan saat dibungkus (init_sync), gradien dirata-rata
     dengan all-reduce di backward.
  3. token per langkah optimizer dihitung GLOBAL: grad_accum = total_batch_tokens / (batch_size · block_size · world).
  4. all-reduce hanya pada micro-batch terakhir (model.no_sync() untuk yang lain).
  5. data berbeda per rank (seed 1948 + rank); simpan/clip dari model.module; log dan checkpoint hanya rank 0.

Pemakaian (dari folder project/):
    python -m torch.distributed.run --standalone --nproc_per_node=2 -m llm_mini.train_ddp --config smoke --max_iters 20 --check_equivalence
    (torchrun sama dengan python -m torch.distributed.run)
    python -m llm_mini.train_ddp --config smoke --max_iters 20          # tanpa torchrun: satu proses, seperti train.py
Dari Python: main("konfigurasi.json")  — kunci JSON = nama argumen CLI (mis. {"config": "smoke", "max_iters": 20}).
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import math
import os
import time
from contextlib import nullcontext

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

from .model import CONFIGS, GPT
from .train import get_batch                      # M13: B jendela acak dari train.bin/val.bin, y = x digeser 1

DEFAULTS = dict(config="mini", data_dir="data/mini", out_dir="out/ddp", max_iters=2000, batch_size=8,
                total_batch_tokens=512, learning_rate=1e-2, min_lr_ratio=0.1, warmup_iters=2, weight_decay=0.1,
                grad_clip=1.0, eval_interval=10, eval_iters=10, seed=1948, check_equivalence=False)


def get_lr(it: int, max_iters: int, lr: float, warmup: int, min_ratio: float) -> float:
    """Warmup linear lalu cosine ke lr·min_ratio (rumus sama dengan get_lr di train.py M13)."""
    if it < warmup:
        return lr * (it + 1) / (warmup + 1)
    r = min(1.0, (it - warmup) / max(1, max_iters - warmup))
    return lr * min_ratio + 0.5 * (1.0 + math.cos(math.pi * r)) * (lr - lr * min_ratio)


def run(c: dict) -> dict:
    """Jalankan training dari dict konfigurasi (kunci = DEFAULTS). Kembalikan ringkasan (rank 0 lengkap)."""
    c = {**DEFAULTS, **c}
    # [1] siapa saya? torchrun mengisi RANK / LOCAL_RANK / WORLD_SIZE / MASTER_ADDR / MASTER_PORT ----------------
    ddp = int(os.environ.get("RANK", -1)) != -1
    if ddp:
        backend = "nccl" if torch.cuda.is_available() else "gloo"     # Windows/CPU: hanya gloo
        dist.init_process_group(backend=backend)
        rank, local_rank, world = dist.get_rank(), int(os.environ["LOCAL_RANK"]), dist.get_world_size()
        device = f"cuda:{local_rank}" if backend == "nccl" else "cpu"
        if backend == "nccl":                                         # [tidak dijalankan: tanpa GPU]
            torch.cuda.set_device(device)
    else:
        backend, rank, local_rank, world, device = "-", 0, 0, 1, "cpu"
    master = rank == 0
    cfg = dataclasses.replace(CONFIGS[c["config"]])
    tok_micro = c["batch_size"] * cfg.block_size
    if c["total_batch_tokens"] % (tok_micro * world):
        raise ValueError("total_batch_tokens harus kelipatan batch_size · block_size · world")
    grad_accum = c["total_batch_tokens"] // (tok_micro * world)        # micro-batch per proses per langkah
    gen = torch.Generator().manual_seed(c["seed"] + rank)             # data BERBEDA per rank
    ctx = torch.amp.autocast("cuda", dtype=torch.bfloat16) if device.startswith("cuda") else nullcontext()
    if master and not os.path.exists(os.path.join(c["data_dir"], "train.bin")):
        from .prepare_mini import prepare
        print("train.bin belum ada -> prepare_mini:", prepare(c["data_dir"]))
    if ddp:
        dist.barrier()                                                # tunggu rank 0 selesai menyiapkan data
    if master:
        print(f"world {world} | backend {backend} | micro-batch {c['batch_size']}x{cfg.block_size} | "
              f"grad_accum {grad_accum} | token/langkah {c['total_batch_tokens']}")

    def batch(split):
        return get_batch(split, c["data_dir"], c["batch_size"], cfg.block_size, device, generator=gen)

    # [2] model di semua rank; DDP menyiarkan bobot rank 0 saat dibungkus (init_sync=True) ----------------------
    torch.manual_seed(c["seed"])
    model = GPT(cfg).to(device)
    raw_model = model
    if ddp:
        model = DDP(model, device_ids=[local_rank] if device.startswith("cuda") else None)
        raw_model = model.module                                      # simpan, clip, dan hitung dari sini
    optimizer = raw_model.configure_optimizers(c["weight_decay"], c["learning_rate"], betas=(0.9, 0.95))

    @torch.no_grad()
    def estimate_loss():                                              # rata-rata lintas rank lewat all_reduce
        out = {}
        model.eval()
        for split in ("train", "val"):
            t = torch.zeros(1, device=device)
            for _ in range(c["eval_iters"]):
                X, Y = batch(split)
                with ctx:
                    _, loss = model(X, Y)
                t += loss.float()
            t /= c["eval_iters"]
            if ddp:
                dist.all_reduce(t, op=dist.ReduceOp.AVG)
            out[split] = t.item()
        model.train()
        return out

    # [3] uji kesetaraan: gradien DDP (rata-rata antar rank) = gradien satu proses atas batch gabungan -----------
    if c["check_equivalence"] and ddp:
        X, Y = batch("train")
        model.zero_grad(set_to_none=True)
        _, loss = model(X, Y)
        loss.backward()                                               # DDP: all-reduce (rata-rata) terjadi di sini
        g_ddp = torch.cat([p.grad.flatten() for p in raw_model.parameters()])
        Xs, Ys = [torch.zeros_like(X) for _ in range(world)], [torch.zeros_like(Y) for _ in range(world)]
        dist.all_gather(Xs, X)
        dist.all_gather(Ys, Y)
        ref = GPT(cfg).to(device)
        ref.load_state_dict(raw_model.state_dict())
        _, l2 = ref(torch.cat(Xs), torch.cat(Ys))
        l2.backward()
        g_ref = torch.cat([p.grad.flatten() for p in ref.parameters()])
        if master:
            print(f"kesetaraan gradien DDP vs batch gabungan: max|selisih| = {(g_ddp - g_ref).abs().max().item():.2e} "
                  f"(norma {g_ref.norm().item():.4f})")
        model.zero_grad(set_to_none=True)

    # [4] loop utama ------------------------------------------------------------------------------------------
    os.makedirs(c["out_dir"], exist_ok=True)
    ckpt_path = os.path.join(c["out_dir"], "ckpt.pt")
    best_val, ev, t0 = float("inf"), {}, time.time()
    X, Y = batch("train")
    for it in range(c["max_iters"] + 1):
        lr = get_lr(it, c["max_iters"], c["learning_rate"], c["warmup_iters"], c["min_lr_ratio"])
        for g in optimizer.param_groups:
            g["lr"] = lr
        if it % c["eval_interval"] == 0 or it == c["max_iters"]:
            ev = estimate_loss()                                      # semua rank ikut (all_reduce)
            if master:
                print(f"iter {it}: train {ev['train']:.4f} | val {ev['val']:.4f}")
                if ev["val"] < best_val and it > 0:                   # checkpoint hanya dari rank 0
                    best_val = ev["val"]
                    torch.save({"model": raw_model.state_dict(), "optimizer": optimizer.state_dict(),
                                "model_args": dataclasses.asdict(cfg), "iter_num": it, "best_val_loss": best_val,
                                "world_size": world}, ckpt_path)
        if it == c["max_iters"]:
            break
        for micro in range(grad_accum):
            last = micro == grad_accum - 1
            sync = model.no_sync() if (ddp and not last) else nullcontext()   # all-reduce hanya micro terakhir
            with sync:
                with ctx:
                    _, loss = model(X, Y)
                    loss = loss / grad_accum                          # rata-rata atas micro-batch
                X, Y = batch("train")                                 # batch berikutnya selagi gradien dihitung
                loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(raw_model.parameters(), c["grad_clip"]).item()
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        if master and it % 10 == 0:
            dt, t0 = time.time() - t0, time.time()
            n_it = 1 if it == 0 else 10
            print(f"iter {it}: loss {loss.item() * grad_accum:.4f} | lr {lr:.2e} | norm {norm:.3f} | "
                  f"{c['total_batch_tokens'] * n_it / max(dt, 1e-9):,.0f} token/detik (termasuk evaluasi)")

    # [5] bukti sinkron: checksum bobot setiap rank harus sama persis ------------------------------------------
    cs = torch.tensor([sum(p.double().sum().item() for p in raw_model.parameters())], dtype=torch.float64)
    sinkron = True
    if ddp:
        allc = [torch.zeros_like(cs) for _ in range(world)]
        dist.all_gather(allc, cs)
        sinkron = len({x.item() for x in allc}) == 1
        if master:
            print("checksum bobot per rank:", [f"{x.item():.10f}" for x in allc], "| sinkron:", sinkron)
        dist.barrier()
        dist.destroy_process_group()
    return {"iters": c["max_iters"], "world_size": world, "train_loss": ev.get("train"), "val_loss": ev.get("val"),
            "sinkron": sinkron, "ckpt": ckpt_path if master and os.path.exists(ckpt_path) else None}


def main(config_path: str) -> None:
    """Jalankan training DDP dari berkas JSON (kunci = nama argumen CLI, mis. {"config": "smoke", "max_iters": 20}).
    Dipanggil sama di setiap proses yang diluncurkan torchrun."""
    with open(config_path, encoding="utf-8") as f:
        run(json.load(f))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Training DDP GPT mainan (smoke di CPU; jangan dipakai sebagai training sungguhan)")
    ap.add_argument("--config_path", help="berkas JSON; argumen CLI lain menimpa isinya")
    ap.add_argument("--config", choices=sorted(CONFIGS))
    for k in ("data_dir", "out_dir"):
        ap.add_argument(f"--{k}")
    for k in ("max_iters", "batch_size", "total_batch_tokens", "warmup_iters", "eval_interval", "eval_iters", "seed"):
        ap.add_argument(f"--{k}", type=int)
    for k in ("learning_rate", "min_lr_ratio", "weight_decay", "grad_clip"):
        ap.add_argument(f"--{k}", type=float)
    ap.add_argument("--check_equivalence", action="store_true", default=None)
    a = vars(ap.parse_args())
    torch.set_num_threads(min(2, torch.get_num_threads()))           # 2 proses × 2 thread di mesin 4-thread kursus
    path, conf = a.pop("config_path"), {}
    if path:
        with open(path, encoding="utf-8") as f:
            conf = json.load(f)
    conf.update({k: v for k, v in a.items() if v is not None})
    run(conf)
