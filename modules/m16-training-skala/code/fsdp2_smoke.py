r"""Smoke FSDP2 (torch.distributed.fsdp.fully_shard) di CPU: 2 proses gloo, GPT kursus preset smoke, 5 langkah.

Yang dibuktikan: fully_shard mengubah parameter menjadi DTensor ter-shard (Shard(dim=0)), tiap rank hanya memegang
separuh elemen, dan optimizer yang dibuat SESUDAH sharding tetap menurunkan loss. Bukan uji kecepatan.
Tingkat verifikasi: [smoke] — ±20–40 detik termasuk antrean slot torch mesin pembuat.

Jalankan dari folder modul (skrip meluncurkan dirinya sendiri lewat torchrun bila belum di dalam torchrun):
    ..\..\.work\venv\Scripts\python.exe code\fsdp2_smoke.py
"""
import os
import subprocess
import sys
import time

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
PROJECT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "project"))

if "RANK" not in os.environ:                       # peluncur: jalankan ulang skrip ini di 2 proses
    t0 = time.time()
    p = subprocess.run([sys.executable, "-m", "torch.distributed.run", "--standalone", "--nproc_per_node=2",
                        os.path.abspath(__file__)], capture_output=True, text=True, encoding="utf-8", errors="replace",
                       timeout=170, env={**os.environ, "PYTHONIOENCODING": "utf-8", "AIGEN_SLOT_WAIT": "15"})
    print(p.stdout.strip())
    print(f"exit {p.returncode} | waktu dinding {time.time() - t0:.1f} s (termasuk antrean slot torch)")
    if p.returncode:
        print(p.stderr[-3000:])
    sys.exit(p.returncode)

sys.path.insert(0, PROJECT)
import torch                                        # noqa: E402
import torch.distributed as dist                    # noqa: E402
from torch.distributed.device_mesh import init_device_mesh   # noqa: E402
from torch.distributed.fsdp import FSDPModule, fully_shard   # noqa: E402

from llm_mini.model import CONFIGS, GPT             # noqa: E402

torch.set_num_threads(2)
dist.init_process_group("gloo")                     # GPU: "nccl"
rank = dist.get_rank()
mesh = init_device_mesh("cpu", (dist.get_world_size(),))   # GPU: init_device_mesh("cuda", (n,))
torch.manual_seed(0)
model = GPT(CONFIGS["smoke"])
n_full = sum(p.numel() for p in model.parameters())
for blk in model.transformer.h:
    fully_shard(blk, mesh=mesh)                     # tiap blok = satu unit all-gather / reduce-scatter
fully_shard(model, mesh=mesh)                       # root terakhir: embedding, norm akhir, head
p0 = next(model.parameters())
n_local = sum(p.to_local().numel() for p in model.parameters())
if rank == 0:
    print(f"isinstance FSDPModule: {isinstance(model, FSDPModule)} | tipe parameter: {type(p0).__name__} | "
          f"placements: {p0.placements} | elemen lokal rank0: {n_local} dari {n_full}")
opt = torch.optim.AdamW(model.parameters(), lr=1e-2)    # dibuat SESUDAH fully_shard
g = torch.Generator().manual_seed(1 + rank)             # data berbeda per rank
for it in range(5):
    x = torch.randint(0, 88, (4, 16), generator=g)
    _, loss = model(x, x)
    loss.backward()                                 # reduce-scatter gradien per unit
    opt.step()
    opt.zero_grad()
    if rank == 0:
        print(f"iter {it}: loss rank0 {loss.item():.4f}")
dist.destroy_process_group()
