"""BERT-base dan GPT-2 small: blok Transformer yang sama, mask dan objektif yang berbeda.

[dijalankan] Memuat bobot resmi dari cache Hugging Face (CPU, float32), hanya menghitung parameter dan membaca
konfigurasi; tidak ada forward pass dan tidak ada training. Satu model dimuat sekali jalan lalu dilepas.

Pemakaian (dari folder modul):  python code/param_blok.py
"""
from __future__ import annotations

import gc
import os

os.environ.setdefault("HF_HUB_OFFLINE", "1")
import torch                                        # noqa: E402
from transformers import AutoModelForCausalLM, AutoModelForMaskedLM  # noqa: E402

torch.set_num_threads(4)
n = lambda m: sum(p.numel() for p in m.parameters())   # noqa: E731  (bobot berbagi dihitung sekali)

bert = AutoModelForMaskedLM.from_pretrained("google-bert/bert-base-uncased")   # BertForMaskedLM (encoder)
blk_b = bert.bert.encoder.layer
print(f"BERT-base   per blok {n(blk_b[0]):,} | 12 blok {n(blk_b):,} | total {type(bert).__name__} {n(bert):,}")
print(f"            vocab {bert.config.vocab_size}, posisi {bert.config.max_position_embeddings}, "
      f"is_decoder={bert.config.is_decoder} (mask penuh, dua arah)")
del bert; gc.collect()

gpt = AutoModelForCausalLM.from_pretrained("openai-community/gpt2")          # GPT2LMHeadModel (decoder)
blk_g = gpt.transformer.h
print(f"GPT-2 small per blok {n(blk_g[0]):,} | 12 blok {n(blk_g):,} | total {type(gpt).__name__} {n(gpt):,}")
print(f"            vocab {gpt.config.vocab_size}, posisi {gpt.config.n_positions} (mask kausal, segitiga bawah)")
del gpt; gc.collect()

# Bobot BERT yang sama bisa dimuat sebagai decoder kausal: transformers memetakan tipe 'bert' ke BertLMHeadModel.
dec = AutoModelForCausalLM.from_pretrained("google-bert/bert-base-uncased", is_decoder=True)
print(f"AutoModelForCausalLM + bobot BERT → {type(dec).__name__}, is_decoder={dec.config.is_decoder}, "
      f"12 blok {n(dec.bert.encoder.layer):,}")
del dec; gc.collect()

mm = AutoModelForMaskedLM.from_pretrained("jhu-clsp/mmBERT-small")              # encoder modern 2025
emb, tot = n(mm.model.embeddings), n(mm)
print(f"mmBERT-small total {tot:,} | embedding {emb:,} = {100 * emb / tot:.1f} % (vocab {mm.config.vocab_size:,})")
