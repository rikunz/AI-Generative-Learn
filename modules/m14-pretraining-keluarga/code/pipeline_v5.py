"""pipeline di transformers v5: fill-mask masih ada, task seq2seq lama sudah dihapus.

[dijalankan] CPU, tanpa training. Memuat google-bert/bert-base-uncased dari cache untuk satu contoh fill-mask,
lalu memanggil nama task lama yang di tutorial 2020–2024 masih umum.

Pemakaian (dari folder modul):  python code/pipeline_v5.py
"""
from __future__ import annotations

import os

os.environ.setdefault("HF_HUB_OFFLINE", "1")
import transformers                                 # noqa: E402
from transformers import pipeline                   # noqa: E402
from transformers.pipelines import SUPPORTED_TASKS  # noqa: E402

print("transformers", transformers.__version__, "|", len(SUPPORTED_TASKS), "task tersedia")
isi = pipeline("fill-mask", model="google-bert/bert-base-uncased", device="cpu")
for r in isi("Paris is the capital of [MASK].", top_k=3):
    print(f"  {r['token_str']:<8} {r['score']:.4f}   {r['sequence']}")

for task in ["summarization", "translation", "text2text-generation", "question-answering", "conversational"]:
    try:
        pipeline(task)
    except KeyError as e:
        print(f"{task:<21} KeyError: {str(e)[:96]}…")
