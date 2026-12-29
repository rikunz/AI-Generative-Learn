"""Loss masked LM hanya di posisi ter-mask, dan jumlah target acak DataCollatorForLanguageModeling.

[dijalankan] CPU, tanpa training: (1) contoh angka loss dengan ignore_index=-100 vs (keliru) semua posisi;
(2) DataCollatorForLanguageModeling (transformers 5.27.1) memilih token secara Bernoulli(0,15), jadi jumlah target
berubah tiap panggilan; (3) hitungan harapan aturan 80/10/10 untuk T = 512.

Pemakaian (dari folder modul):  python code/mlm_loss.py
"""
from __future__ import annotations

import math
import os

os.environ.setdefault("HF_HUB_OFFLINE", "1")
import torch                                        # noqa: E402
import torch.nn.functional as F                     # noqa: E402
from transformers import AutoTokenizer, DataCollatorForLanguageModeling  # noqa: E402

# (1) vocab mainan 5 kata, 3 posisi; hanya posisi kedua yang di-mask (token benar = indeks 1)
logits = torch.tensor([[2.0, 0.5, 0.1, -1.0, 0.0],      # posisi 0: terlihat di input
                       [0.2, 1.5, 0.3, 0.0, -0.5],      # posisi 1: [MASK]
                       [0.1, 0.2, 3.0, 0.4, 0.0]])      # posisi 2: terlihat di input
benar = F.cross_entropy(logits, torch.tensor([-100, 1, -100]), ignore_index=-100)
keliru = F.cross_entropy(logits, torch.tensor([0, 1, 2]))   # semua posisi ikut dinilai
print("softmax posisi 1:", [round(v, 4) for v in torch.softmax(logits[1], -1).tolist()])
print(f"loss MLM (hanya posisi ter-mask) = {benar.item():.5f}  (−ln 0,5175 = {-math.log(0.5175):.4f})")
print(f"loss bila semua posisi dihitung  = {keliru.item():.5f}  ← lebih kecil, tetapi salah ukur")

# (2) jumlah target per panggilan collator (seed generator sendiri)
tok = AutoTokenizer.from_pretrained("google-bert/bert-base-uncased")
enc = tok(["the cat sat on the mat because it was tired and wanted to sleep all afternoon"],
          return_special_tokens_mask=True)
col = DataCollatorForLanguageModeling(tokenizer=tok, mlm=True, mlm_probability=0.15, seed=0)
contoh = [{"input_ids": enc["input_ids"][0], "special_tokens_mask": enc["special_tokens_mask"][0]}]
print(f"\n{len(enc['input_ids'][0])} token ({sum(1 - m for m in enc['special_tokens_mask'][0])} non-spesial)")
for t in range(3):
    b = col(contoh)
    lab = b["labels"][0]
    print(f"panggilan {t}: {int((lab != -100).sum())} posisi berlabel |",
          " ".join(tok.convert_ids_to_tokens(b["input_ids"][0].tolist())))

# (3) harapan aturan 80/10/10 (kode asli BERT memilih round(0,15·T) posisi)
T = 512
num = math.floor(0.15 * T + 0.5)
print(f"\nT = {T}: target {num} → [MASK] {0.8 * num:.1f}, acak {0.1 * num:.1f}, tetap {0.1 * num:.1f}")
print(f"Bernoulli (collator): rata-rata {0.15 * T:.1f}, simpangan baku {math.sqrt(T * 0.15 * 0.85):.2f}")
