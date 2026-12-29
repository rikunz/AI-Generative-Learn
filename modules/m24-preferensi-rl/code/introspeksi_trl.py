"""[introspeksi] Trainer RL di trl terpasang: daftar trainer, signature, default konfigurasi yang sering disalahpahami.

Tidak ada training. Jalankan dari folder modul:
    ..\\..\\.work\\venv\\Scripts\\python.exe code\\introspeksi_trl.py
"""
import dataclasses
import inspect
import os
import warnings

os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
warnings.filterwarnings("ignore")

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
import transformers  # noqa: E402
import trl  # noqa: E402

print("trl", trl.__version__, "| torch", torch.__version__, "| transformers", transformers.__version__)
trainers = sorted(n for n in dir(trl) if n.endswith("Trainer"))
configs = sorted(n for n in dir(trl) if n.endswith("Config"))
print("trainer level atas:", trainers)
print("config level atas :", configs)
print("ada PPOTrainer?   :", hasattr(trl, "PPOTrainer"))


def fields(cls):
    return {f.name: f for f in dataclasses.fields(cls)}


base = set(fields(transformers.TrainingArguments))
for name in ("DPOConfig", "GRPOConfig", "RewardConfig"):
    cls = getattr(trl, name)
    fs = fields(cls)
    own = [k for k in fs if k not in base]
    print(f"\n{name}: {len(fs)} field, {len(own)} di luar TrainingArguments")
    obj = cls(output_dir="tmp_introspeksi", report_to="none", bf16=False)   # default bf16=None → True: di CPU tanpa use_cpu → ValueError
    keys = {
        "DPOConfig": ["beta", "loss_type", "label_smoothing", "learning_rate", "max_length", "precompute_ref_log_probs",
                      "disable_dropout", "logging_steps"],
        "GRPOConfig": ["num_generations", "max_completion_length", "beta", "epsilon", "epsilon_high", "num_iterations",
                       "loss_type", "scale_rewards", "importance_sampling_level", "temperature", "learning_rate",
                       "remove_unused_columns", "mask_truncated_completions", "use_bias_correction_kl", "use_vllm",
                       "num_generations_eval"],
        "RewardConfig": ["learning_rate", "max_length", "center_rewards_coefficient", "disable_dropout"],
    }[name]
    for k in keys:
        print(f"  {k} = {getattr(obj, k)!r}")

for name in ("DPOTrainer", "GRPOTrainer", "RewardTrainer"):
    sig = inspect.signature(getattr(trl, name).__init__)
    params = [p for p in sig.parameters if p != "self"]
    print(f"\n{name}({', '.join(params)})")
print("\nlogsigmoid", inspect.signature(F.logsigmoid) if hasattr(F.logsigmoid, "__signature__") else F.logsigmoid.__doc__.strip().splitlines()[0])
x = torch.tensor([0.13, 0.0, -30.0, -200.0, 50.0])          # float32, seperti logit model
print("F.logsigmoid     :", F.logsigmoid(x).tolist())
print("log(sigmoid(x))  :", torch.log(torch.sigmoid(x)).tolist())
