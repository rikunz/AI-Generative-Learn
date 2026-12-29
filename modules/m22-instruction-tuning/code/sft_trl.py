r"""SFT dengan trl.SFTTrainer + loss asisten saja, pada model Llama MUNGIL ACAK (bukan training sungguhan).  [smoke]

Pemilik: M22 Instruction tuning & chat. Rancangan: research/R22-instruction-tuning.md §4.2, §4.6–§4.8, §11.2.
Pustaka: trl 1.20.0, transformers 5.27.1, datasets 5.2.0, torch 2.16.0 (CPU). Tokenizer + template: SmolLM2-135M-Instruct
(Apache-2.0, dari cache). Model: LlamaConfig hidden 32, 2 layer → ±1,59 juta parameter (hampir semuanya embedding 49.152 × 32).

Pemakaian (dari folder modul ini):
    python code/sft_trl.py --steps 8          # [smoke] 8 langkah, beberapa detik sesudah impor
    python code/sft_trl.py --introspeksi      # [introspeksi] signature dan default yang dipakai halaman
Versi model nyata (SmolLM2-135M + SmolTalk, ribuan langkah) [tidak dijalankan: butuh GPU dan berjam-jam]: lihat blok di halaman.
"""
from __future__ import annotations

import argparse
import dataclasses
import inspect
import os
import sys
import time

os.environ.setdefault("HF_HUB_OFFLINE", "1")
sys.stdout.reconfigure(encoding="utf-8")


def introspeksi():
    import trl
    import transformers
    from transformers import PreTrainedTokenizerBase
    print("trl", trl.__version__, "· transformers", transformers.__version__)
    print("apply_chat_template", inspect.signature(PreTrainedTokenizerBase.apply_chat_template))
    print("SFTTrainer.__init__ punya 'tokenizer'?", "tokenizer" in inspect.signature(trl.SFTTrainer.__init__).parameters,
          "· punya 'processing_class'?", "processing_class" in inspect.signature(trl.SFTTrainer.__init__).parameters)
    print("clone_chat_template", inspect.signature(trl.clone_chat_template))
    f = {x.name: x.default for x in dataclasses.fields(trl.SFTConfig)}
    print("SFTConfig:", len(f), "field;", {k: f[k] for k in ("max_length", "assistant_only_loss", "completion_only_loss", "packing",
                                                          "packing_strategy", "learning_rate", "num_train_epochs", "loss_type")})
    print("max_seq_length ada?", "max_seq_length" in f, "· DataCollatorForCompletionOnlyLM ada?", hasattr(trl, "DataCollatorForCompletionOnlyLM"))


def smoke(steps: int):
    import torch
    from datasets import Dataset
    from transformers import AutoTokenizer, LlamaConfig, LlamaForCausalLM
    from trl import SFTConfig, SFTTrainer

    torch.set_num_threads(4)
    torch.manual_seed(0)
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained("HuggingFaceTB/SmolLM2-135M-Instruct")
    cfg = LlamaConfig(vocab_size=len(tok), hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=2,
                      num_key_value_heads=1, max_position_embeddings=256, tie_word_embeddings=True,
                      bos_token_id=tok.bos_token_id, eos_token_id=tok.eos_token_id, pad_token_id=tok.pad_token_id)
    model = LlamaForCausalLM(cfg)                                          # bobot acak: loss awal ≈ ln 49.152
    print("parameter:", sum(p.numel() for p in model.parameters()))
    qa = [("Apa warna bendera Indonesia?", "Merah dan putih."), ("Berapa 2 + 3?", "2 + 3 = 5."),
          ("Sebutkan satu buah berwarna kuning.", "Pisang."), ("Halo!", "Halo! Ada yang bisa saya bantu?")]
    rows = [{"messages": [{"role": "user", "content": q}, {"role": "assistant", "content": a}]} for q, a in (qa[i % 4] for i in range(32))]
    ds = Dataset.from_list(rows)                                           # format percakapan: kolom "messages"
    args = SFTConfig(output_dir=".work/scratch/build-M22/out-trl", max_steps=steps, per_device_train_batch_size=4,
                     learning_rate=1e-3, logging_steps=2, assistant_only_loss=True, max_length=128,
                     use_cpu=True, bf16=False, report_to="none", save_strategy="no")
    trainer = SFTTrainer(model=model, args=args, train_dataset=ds, processing_class=tok)   # bukan tokenizer=
    print("template diganti trl (template training)?", trainer.chat_template is not None)
    print("kolom dataset terproses:", list(trainer.train_dataset[0].keys()))
    batch = trainer.data_collator([trainer.train_dataset[0]])
    ids, lab = batch["input_ids"][0].tolist(), batch["labels"][0].tolist()
    print("n token:", len(ids), "dilatih:", sum(x != -100 for x in lab))
    print("token dilatih:", tok.convert_ids_to_tokens([t for t, x in zip(ids, lab) if x != -100]))
    trainer.train()
    logs = [h for h in trainer.state.log_history if "loss" in h]
    print("log loss:", [(h["step"], round(h["loss"], 3)) for h in logs])
    print("eos generasi:", trainer.model.generation_config.eos_token_id)
    print(f"selesai {time.time() - t0:.1f} dtk")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=8)
    ap.add_argument("--introspeksi", action="store_true")
    a = ap.parse_args()
    introspeksi() if a.introspeksi else smoke(a.steps)
