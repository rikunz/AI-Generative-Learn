"""[smoke] GRPOTrainer dan RewardTrainer trl 1.20.0 pada Llama mini BERBOBOT ACAK + tokenizer SmolLM2-135M-Instruct.

Tujuan: membuktikan resep berjalan di CPU dan membaca log yang penting, bukan melatih model.
  - Fungsi reward Python menerima kolom tambahan dataset (di sini `answer`) sebagai argumen kata kunci.
  - Model acak tidak pernah menjawab benar → semua kelompok seragam → frac_reward_zero_std = 1, loss 0, gradien 0.
    Itu bukan bug: advantage kelompok seragam memang nol.
  - Default GRPOConfig 1.20.0: beta=0.0 (tanpa KL, acuan tidak dimuat), loss_type="dapo". Versi kedua menulis
    konfigurasi gaya paper (beta=0.04, loss_type="grpo") secara eksplisit sehingga metrik kl muncul. GRPOTrainer
    tidak punya argumen ref_model: dengan beta > 0 acuan dimuat ulang dari model.config._name_or_path, jadi model
    dari config harus disimpan ke folder dulu dan diberikan sebagai path.
  - RewardTrainer: model berkepala skalar (num_labels=1), loss −log σ(r_w − r_l).
Tidak mengunduh apa pun (HF_HUB_OFFLINE=1). Jalankan dari folder modul:
    ..\\..\\.work\\venv\\Scripts\\python.exe code\\grpo_trl.py
"""
import os
import tempfile
import time
import warnings

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
warnings.filterwarnings("ignore")
T0 = time.time()

import torch  # noqa: E402
from datasets import Dataset  # noqa: E402
from transformers import AutoTokenizer, LlamaConfig, LlamaForCausalLM, LlamaForSequenceClassification, PrinterCallback  # noqa: E402
from trl import GRPOConfig, GRPOTrainer, RewardConfig, RewardTrainer  # noqa: E402

torch.set_num_threads(4)
torch.manual_seed(0)
tok = AutoTokenizer.from_pretrained("HuggingFaceTB/SmolLM2-135M-Instruct")


def cfg(num_labels=None):
    c = LlamaConfig(vocab_size=len(tok), hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                    num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=256,
                    pad_token_id=tok.pad_token_id)
    if num_labels:
        c.num_labels = num_labels
    return c


def reward_benar(prompts, completions, answer, **kwargs):
    """Pemeriksa: 1,0 bila completion diawali kunci jawaban. Kolom `answer` datang dari dataset."""
    return [1.0 if c.strip().startswith(a) else 0.0 for c, a in zip(completions, answer)]


ds = Dataset.from_list([{"prompt": f"{a}+{b}=", "answer": str(a + b)} for a in range(3) for b in range(3)])
KEYS = ("loss", "reward", "reward_std", "frac_reward_zero_std", "kl", "completions/mean_length",
        "completions/clipped_ratio")

with tempfile.TemporaryDirectory() as out:
    # Varian 1: default 1.20.0 (beta 0.0) → model acuan tidak dimuat; objek model dari config langsung diterima.
    torch.manual_seed(0)
    args = GRPOConfig(output_dir=out, max_steps=3, per_device_train_batch_size=4, num_generations=4,
                      max_completion_length=8, logging_steps=1, report_to="none", save_strategy="no",
                      bf16=False, disable_tqdm=True)
    t = time.time()
    tr = GRPOTrainer(model=LlamaForCausalLM(cfg()), reward_funcs=reward_benar, args=args, train_dataset=ds,
                     processing_class=tok)
    tr.remove_callback(PrinterCallback)
    tr.train()
    print(f"\nGRPO default: beta={args.beta} loss_type={args.loss_type!r} scale_rewards={args.scale_rewards!r} "
          f"acuan dimuat={tr.ref_model is not None} ({time.time() - t:.1f} dtk)")
    for h in tr.state.log_history[:3]:
        print("  langkah", h["step"], {k: round(float(h[k]), 4) for k in KEYS if k in h})

    # Varian 2: konfigurasi gaya paper ditulis eksplisit (beta 0.04, loss_type "grpo"). GRPOTrainer TIDAK punya
    # argumen ref_model: dengan beta > 0 acuan dimuat ulang dari model.config._name_or_path. Objek model dari config
    # (path kosong) gagal dengan OSError yang sama seperti DPOTrainer, jadi simpan dulu ke folder lalu beri path-nya.
    args2 = GRPOConfig(output_dir=out, max_steps=3, per_device_train_batch_size=4, num_generations=4,
                       max_completion_length=8, logging_steps=1, report_to="none", save_strategy="no",
                       bf16=False, disable_tqdm=True, beta=0.04, loss_type="grpo")
    torch.manual_seed(0)
    try:
        GRPOTrainer(model=LlamaForCausalLM(cfg()), reward_funcs=reward_benar, args=args2, train_dataset=ds,
                    processing_class=tok)
        print("\nbeta 0.04 + objek model dari config: berhasil (tidak terduga)")
    except Exception as e:
        print("\nbeta 0.04 + objek model dari config:", type(e).__name__, "-", str(e).splitlines()[0][:70], "...")
    path = os.path.join(out, "llama_mini_acak")
    torch.manual_seed(0)
    LlamaForCausalLM(cfg()).save_pretrained(path)
    t = time.time()
    tr = GRPOTrainer(model=path, reward_funcs=reward_benar, args=args2, train_dataset=ds, processing_class=tok)
    tr.remove_callback(PrinterCallback)
    tr.train()
    print(f"GRPO eksplisit (model = path folder): beta={args2.beta} loss_type={args2.loss_type!r} "
          f"acuan dimuat={tr.ref_model is not None} ({time.time() - t:.1f} dtk)")
    for h in tr.state.log_history[:3]:
        print("  langkah", h["step"], {k: round(float(h[k]), 4) for k in KEYS if k in h})

    # RewardTrainer: kepala skalar (num_labels=1), data chosen/rejected (prompt opsional), loss −log σ(r_w − r_l).
    # Satu batch = 9 pasangan, 15 langkah. lr default 1e-4 lalu 1e-3 (yang kedua hanya untuk smoke test mainan).
    pairs = [{"prompt": f"{a}+{b}=", "chosen": str(a + b), "rejected": str(a + b + 1)} for a in range(3) for b in range(3)]
    for lr in (1e-4, 1e-3):
        torch.manual_seed(0)
        rargs = RewardConfig(output_dir=out, max_steps=15, per_device_train_batch_size=9, logging_steps=1,
                             report_to="none", save_strategy="no", bf16=False, max_length=32, disable_tqdm=True,
                             learning_rate=lr)
        t = time.time()
        tr = RewardTrainer(model=LlamaForSequenceClassification(cfg(num_labels=1)), args=rargs,
                           train_dataset=Dataset.from_list(pairs), processing_class=tok)
        tr.remove_callback(PrinterCallback)
        tr.train()
        print(f"\nRewardTrainer learning_rate={lr:g}, 15 langkah ({time.time() - t:.1f} dtk)")
        for h in tr.state.log_history:
            if h.get("step") in (1, 5, 10, 15) and "loss" in h:
                print("  langkah", h["step"], {k: round(float(h[k]), 4) for k in ("loss", "accuracy", "margin") if k in h})
print(f"\nTOTAL {time.time() - T0:.1f} dtk")
