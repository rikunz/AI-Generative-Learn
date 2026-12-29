"""Introspeksi kartu fungsi M09 [introspeksi].

Mencetak versi library dan signature fungsi yang dipakai modul ini, langsung dari venv kursus.
Tidak memuat bobot model apa pun (hanya kelas dan fungsi).

Jalankan dari folder modul:
    ..\\..\\.work\\venv\\Scripts\\python.exe code\\introspeksi_fns.py
"""
import inspect

import sacrebleu
import torch
import transformers
from transformers import MarianMTModel, MarianTokenizer

print("torch", torch.__version__, "| transformers", transformers.__version__, "| sacrebleu", sacrebleu.__version__)

# torch.bmm dan torch.topk adalah fungsi C++: signature dibaca dari baris pertama docstring
for fn in (torch.bmm, torch.topk):
    print(fn.__doc__.strip().splitlines()[0])

print("MarianMTModel.from_pretrained", inspect.signature(MarianMTModel.from_pretrained))
print("MarianMTModel.forward", inspect.signature(MarianMTModel.forward))
print("MarianTokenizer", inspect.signature(MarianTokenizer.__init__))
print("MRO tokenizer:", " -> ".join(c.__name__ for c in MarianTokenizer.__mro__[:3]))
print("sacrebleu.corpus_bleu", inspect.signature(sacrebleu.corpus_bleu))
print("sacrebleu.sentence_bleu", inspect.signature(sacrebleu.sentence_bleu))
from sacrebleu.metrics import BLEU
print("sacrebleu.metrics.BLEU", inspect.signature(BLEU.__init__))
print("BLEU.corpus_score", inspect.signature(BLEU.corpus_score))
print("BLEU.sentence_score", inspect.signature(BLEU.sentence_score))
try:
    BLEU().get_signature()                       # sebelum evaluasi: jumlah referensi belum diketahui
except ValueError as e:
    print("get_signature() sebelum evaluasi ->", type(e).__name__ + ":", e)
