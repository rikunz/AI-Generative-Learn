"""[smoke] DPOTrainer trl 1.20.0 pada Llama mini BERBOBOT ACAK (3,16 juta parameter) + tokenizer SmolLM2-135M-Instruct.

Tujuan: membuktikan resep berjalan di CPU dan memperlihatkan tiga jebakan, bukan melatih model.
  1. Tanpa ref_model, DPOTrainer memuat ulang acuan dari model.config._name_or_path, yang kosong untuk model dari config.
  2. Loss langkah pertama = ln 2 = 0,6931 persis (π_θ = π_ref).
  3. learning_rate default 1e-6 nyaris tidak menggerakkan model mainan; lr 5e-3 (15 langkah) hanya untuk smoke test.
Tidak mengunduh apa pun: HF_HUB_OFFLINE=1, tokenizer sudah ada di cache HF_HOME (.work/cache/hf).
Jalankan dari folder modul:
    ..\\..\\.work\\venv\\Scripts\\python.exe code\\dpo_trl.py
"""
import copy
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
from transformers import AutoTokenizer, LlamaConfig, LlamaForCausalLM, PrinterCallback  # noqa: E402
from trl import DPOConfig, DPOTrainer  # noqa: E402

torch.set_num_threads(4)
torch.manual_seed(0)

tok = AutoTokenizer.from_pretrained("HuggingFaceTB/SmolLM2-135M-Instruct")
cfg = LlamaConfig(vocab_size=len(tok), hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                  num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=256,
                  pad_token_id=tok.pad_token_id)
model = LlamaForCausalLM(cfg)                                   # bobot acak, bukan model terlatih
print(f"impor + tokenizer {time.time() - T0:.1f} dtk | vocab {len(tok)} | parameter {sum(p.numel() for p in model.parameters()):,}")

# Format standar preferensi: prompt, chosen, rejected (teks biasa; format percakapan juga diterima)
pairs = [{"prompt": f"{a}+{b}=", "chosen": str(a + b), "rejected": str(a + b + 1)} for a in range(3) for b in range(3)]
ds = Dataset.from_list(pairs)


def args(out, lr=1e-6, steps=3, bs=4):
    return DPOConfig(output_dir=out, max_steps=steps, per_device_train_batch_size=bs, logging_steps=1, report_to="none",
                     save_strategy="no", bf16=False, max_length=32, disable_tqdm=True, learning_rate=lr,
                     beta=0.1, loss_type=["sigmoid"])                # ditulis eksplisit walau sama dengan default


KEYS = ("loss", "rewards/chosen", "rewards/rejected", "rewards/margins", "rewards/accuracies", "logps/chosen")
with tempfile.TemporaryDirectory() as out:
    # 1) tanpa ref_model
    try:
        DPOTrainer(model=model, args=args(out), train_dataset=ds, processing_class=tok)
        print("tanpa ref_model: berhasil (tidak terduga)")
    except Exception as e:                                       # OSError repo id kosong
        print("tanpa ref_model:", type(e).__name__, "-", str(e).splitlines()[0][:110])

    # 2) ref_model eksplisit (objek berbeda). lr default 1e-6, 3 langkah, batch 4
    torch.manual_seed(0)
    m = LlamaForCausalLM(cfg)
    t = time.time()
    tr = DPOTrainer(model=m, ref_model=copy.deepcopy(m), args=args(out), train_dataset=ds, processing_class=tok)
    tr.remove_callback(PrinterCallback)                          # log dicetak rapi di bawah, bukan oleh Trainer
    tr.train()
    print(f"\nlearning_rate=1e-06, 3 langkah ({time.time() - t:.1f} dtk)")
    for h in tr.state.log_history[:3]:
        print("  langkah", h["step"], {k: round(float(h[k]), 4) for k in KEYS if k in h})

    # 3) lr dinaikkan ke 5e-3 (HANYA untuk smoke test mainan), 15 langkah, satu batch = 9 pasangan
    torch.manual_seed(0)
    m = LlamaForCausalLM(cfg)
    t = time.time()
    tr = DPOTrainer(model=m, ref_model=copy.deepcopy(m), args=args(out, 5e-3, 15, 9), train_dataset=ds, processing_class=tok)
    tr.remove_callback(PrinterCallback)
    tr.train()
    print(f"\nlearning_rate=0.005, 15 langkah ({time.time() - t:.1f} dtk)")
    for h in tr.state.log_history[:15]:
        if h["step"] in (1, 5, 10, 15):
            print("  langkah", h["step"], {k: round(float(h[k]), 4) for k in KEYS if k in h})
print(f"\nTOTAL {time.time() - T0:.1f} dtk")
