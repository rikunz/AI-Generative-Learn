"""Bukti perubahan API yang mematahkan tutorial lama — M00 §5 (s-toolchain).

Tingkat verifikasi: [dijalankan] di venv kursus (torch 2.16.0+cpu, transformers 5.27.1,
huggingface_hub 2.8.0, datasets 5.2.0), 24 Des 2026. Tidak ada unduhan dan tidak ada training.

Jalankan dari folder ini:  python bukti_api.py
"""
import inspect
import io

import datasets
import huggingface_hub
import torch
import transformers
from transformers import PreTrainedTokenizerBase, TrainingArguments


def cek(label, nilai):
    print(f"{label:<52} {nilai}")


# torch 2.16: frontend torch.jit hilang; torch.load menolak objek Python sembarang secara default
cek("hasattr(torch.jit, 'script')", hasattr(torch.jit, "script"))
cek("hasattr(torch.jit, 'trace')", hasattr(torch.jit, "trace"))


class Wadah:  # objek Python biasa yang ikut di-pickle
    pass


buf = io.BytesIO()
torch.save({"w": torch.ones(2), "obj": Wadah()}, buf)
buf.seek(0)
try:
    torch.load(buf)
    cek("torch.load(berkas berisi objek kustom)", "berhasil")
except Exception as e:  # noqa: BLE001
    cek("torch.load(berkas berisi objek kustom)", f"{type(e).__name__}: {str(e).splitlines()[0][:40]}...")
buf.seek(0)
cek("torch.load(..., weights_only=False)", type(torch.load(buf, weights_only=False)).__name__)

# transformers v5
cek("hasattr(transformers, 'AdamW')", hasattr(transformers, "AdamW"))
cek("hasattr(transformers, 'AutoModelWithLMHead')", hasattr(transformers, "AutoModelWithLMHead"))
cek("hasattr(PreTrainedTokenizerBase, 'encode_plus')", hasattr(PreTrainedTokenizerBase, "encode_plus"))
par = inspect.signature(TrainingArguments.__init__).parameters
cek("'evaluation_strategy' di TrainingArguments", "evaluation_strategy" in par)
cek("'eval_strategy' di TrainingArguments", "eval_strategy" in par)
cek("'no_cuda' / 'use_cpu' di TrainingArguments", ("no_cuda" in par, "use_cpu" in par))

# huggingface_hub 2.x dan datasets 5.x
cek("hasattr(huggingface_hub, 'HfFolder')", hasattr(huggingface_hub, "HfFolder"))
cek("hasattr(datasets, 'load_metric')", hasattr(datasets, "load_metric"))
cek("'trust_remote_code' di load_dataset", "trust_remote_code" in inspect.signature(datasets.load_dataset).parameters)
