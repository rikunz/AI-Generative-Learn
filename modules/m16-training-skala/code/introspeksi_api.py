r"""Introspeksi API training skala besar di venv kursus (M16 · kartu fungsi).

Tingkat verifikasi: [introspeksi] — impor, signature (inspect.signature), default, dan beberapa perilaku kecil
dicek; tidak ada training. Semua kartu fungsi M16 di data.js disalin dari keluaran skrip ini.

Jalankan dari folder modul:
    ..\..\.work\venv\Scripts\python.exe code\introspeksi_api.py
"""
import dataclasses
import inspect
import sys
import warnings

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import torch

torch.set_num_threads(4)


def sig(f) -> str:
    try:
        return str(inspect.signature(f))
    except (TypeError, ValueError) as e:
        return f"(tidak terbaca: {e})"


print("torch", torch.__version__)

# 1) FSDP2 — fully_shard dan kelas pendukung --------------------------------------------------------------
from torch.distributed.fsdp import fully_shard, FSDPModule, MixedPrecisionPolicy, CPUOffloadPolicy

print("\n== torch.distributed.fsdp.fully_shard\n", sig(fully_shard))
print("MixedPrecisionPolicy fields:", [f.name for f in dataclasses.fields(MixedPrecisionPolicy)])
print("FSDPModule metode:", [n for n in ("unshard", "reshard", "set_requires_gradient_sync", "set_reshard_after_backward",
                                        "set_is_last_backward", "set_modules_to_backward_prefetch") if hasattr(FSDPModule, n)])
print("CPUOffloadPolicy ada:", CPUOffloadPolicy is not None)

# 2) DDP --------------------------------------------------------------------------------------------------
from torch.nn.parallel import DistributedDataParallel as DDP

print("\n== torch.nn.parallel.DistributedDataParallel.__init__\n", sig(DDP.__init__))
print("DDP metode:", [n for n in ("no_sync", "join", "register_comm_hook") if hasattr(DDP, n)])
import torch.nn.parallel.distributed as ddp_mod

print("_DEFAULT_BUCKET_CAP_MB =", getattr(ddp_mod, "_DEFAULT_BUCKET_CAP_MB", "tidak ada"))
doc = DDP.__doc__ or ""
j = doc.find("deprecated")
print("DDP doc 'deprecated':", doc[max(0, j - 160):j + 120].replace("\n", " ") if j >= 0 else "-")

# 3) gradient checkpointing ------------------------------------------------------------------------------
import torch.utils.checkpoint as ckpt

print("\n== torch.utils.checkpoint.checkpoint\n", sig(ckpt.checkpoint))
with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter("always")
    x = torch.randn(3, requires_grad=True)
    ckpt.checkpoint(torch.sin, x)                      # sengaja tanpa use_reentrant
    print("peringatan tanpa use_reentrant:", [str(i.message)[:150] for i in w])

# 4) GradScaler dan autocast -----------------------------------------------------------------------------
from torch.amp import GradScaler

print("\n== torch.amp.GradScaler.__init__\n", sig(GradScaler.__init__))
with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter("always")
    s = GradScaler()
    print("GradScaler() aktif:", s.is_enabled(), "| peringatan:", [str(i.message)[:90] for i in w])
print("GradScaler('cpu') aktif:", GradScaler("cpu").is_enabled(), "| skala awal:", GradScaler("cpu").get_scale())

# 5) state optimizer dan hook autograd yang dipakai memori_training.py --------------------------------------
print("\n== torch.optim.Muon.__init__\n", sig(torch.optim.Muon.__init__))
print("== torch.optim.Adafactor.__init__\n", sig(torch.optim.Adafactor.__init__))
print("== torch.autograd.graph.saved_tensors_hooks.__init__\n", sig(torch.autograd.graph.saved_tensors_hooks.__init__))
print("== torch.finfo: kelas; contoh torch.finfo(torch.bfloat16).eps =", torch.finfo(torch.bfloat16).eps)

# 6) torch.distributed dasar + device mesh -----------------------------------------------------------------
import torch.distributed as dist
from torch.distributed.device_mesh import init_device_mesh

print("\n== torch.distributed.init_process_group\n", sig(dist.init_process_group))
print("== torch.distributed.device_mesh.init_device_mesh\n", sig(init_device_mesh))
print("== torch.distributed.all_reduce\n", sig(dist.all_reduce))
print("backend gloo tersedia:", dist.is_gloo_available(), "| nccl tersedia:", dist.is_nccl_available())

# 7) torchrun -------------------------------------------------------------------------------------------
from torch.distributed import run as trun

p = trun.get_args_parser()
want = ("--nnodes", "--nproc-per-node", "--standalone", "--rdzv-backend", "--rdzv-endpoint", "--node-rank",
        "--master-addr", "--master-port", "--max-restarts", "--start-method", "--module", "--log-dir")
print("\n== torchrun (python -m torch.distributed.run) opsi:")
for a in p._actions:
    if any(o in want for o in a.option_strings):
        print("  ", a.option_strings, "default =", repr(a.default))

# 8) Accelerate -----------------------------------------------------------------------------------------
import accelerate
from accelerate import Accelerator

print("\naccelerate", accelerate.__version__)
print("== accelerate.Accelerator.__init__\n", sig(Accelerator.__init__))
acc = Accelerator(cpu=True, gradient_accumulation_steps=2)
print("Accelerator(cpu=True): device", acc.device, "| num_processes", acc.num_processes, "| mixed_precision",
      acc.mixed_precision, "|", acc.distributed_type)

# 9) transformers TrainingArguments dan Trainer ----------------------------------------------------------
import transformers
from transformers import Trainer, TrainingArguments

print("\ntransformers", transformers.__version__)
flds = {f.name: f for f in dataclasses.fields(TrainingArguments)}
print("TrainingArguments: jumlah field =", len(flds))
dihapus = ["evaluation_strategy", "warmup_ratio", "no_cuda", "overwrite_output_dir", "logging_dir", "group_by_length",
           "fp8", "half_precision_backend", "fp16_backend", "per_gpu_train_batch_size", "use_mps_device", "torchdynamo",
           "save_safetensors", "include_tokens_per_second", "tpu_num_cores", "jit_mode_eval", "use_ipex",
           "fp16_opt_level", "ray_scope", "push_to_hub_token", "dispatch_batches", "split_batches",
           "include_inputs_for_metrics"]
print("nama lama yang TIDAK ada lagi:", [n for n in dihapus if n not in flds])
print("nama lama yang ternyata MASIH ada:", [n for n in dihapus if n in flds])
ada = ["eval_strategy", "warmup_steps", "use_cpu", "bf16", "fp16", "tf32", "gradient_checkpointing",
       "gradient_checkpointing_kwargs", "fsdp", "fsdp_config", "deepspeed", "ddp_backend", "torch_compile",
       "accelerator_config", "parallelism_config", "average_tokens_across_devices"]
print("ada:", [n for n in ada if n in flds])
print("default:", {k: flds[k].default for k in ("per_device_train_batch_size", "learning_rate", "lr_scheduler_type",
                                                 "warmup_steps", "optim", "weight_decay", "adam_beta2",
                                                 "max_grad_norm", "gradient_accumulation_steps", "bf16",
                                                 "report_to", "seed")})
try:
    TrainingArguments(output_dir="tmp", warmup_ratio=0.1)
except TypeError as e:
    print("warmup_ratio →", type(e).__name__ + ":", str(e)[:90])
print("== transformers.Trainer.__init__\n", sig(Trainer.__init__))
print("== Trainer.train\n", sig(Trainer.train))

# 10) pemuatan checkpoint publik (evaluasi_checkpoint.py) ------------------------------------------------
from transformers import GPTNeoXForCausalLM

print("\n== transformers.GPTNeoXForCausalLM.from_pretrained\n", sig(GPTNeoXForCausalLM.from_pretrained))
