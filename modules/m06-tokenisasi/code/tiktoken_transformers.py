r"""tiktoken dan transformers v5: encode/decode, special token, padding kiri vs kanan, mask, truncation.  [dijalankan]

Tidak ada training. Berkas tokenizer diambil dari cache kursus (HF_HUB_OFFLINE=1); `len(tok)` dicek karena
transformers 5.27.1 offline bisa diam-diam mengembalikan tokenizer kosong bila berkasnya belum terunduh (R06 §4.4).

  .work/venv/Scripts/python.exe -I modules/m06-tokenisasi/code/tiktoken_transformers.py
"""
import os
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(__file__).resolve().parents[3]
os.environ.setdefault("TIKTOKEN_CACHE_DIR", str(ROOT / ".work" / "cache" / "tiktoken"))
os.environ.setdefault("HF_HOME", str(ROOT / ".work" / "cache" / "hf"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import tiktoken                                        # noqa: E402

enc = tiktoken.get_encoding("o200k_base")
ids = enc.encode("Selamat pagi, Indonesia!")
print(ids, repr(enc.decode(ids)))
print([enc.decode_single_token_bytes(i) for i in ids[:3]])
print(tiktoken.encoding_for_model("gpt-5").name)
try:
    tiktoken.encoding_for_model("gpt-6.3-astra")
except KeyError as e:
    print("KeyError:", str(e)[:60], "…")
try:
    enc.encode("<|endoftext|>")                        # default: special token di teks = error
except ValueError as e:
    print("ValueError:", str(e)[:75], "…")
print(enc.encode("<|endoftext|>", allowed_special="all"), len(enc.encode_ordinary("<|endoftext|>")))
r50k = tiktoken.get_encoding("r50k_base")
print(r50k.decode([47249]), r50k.decode([47249, 222]))  # separuh 😀 → '�'; lengkap → 😀

from transformers import AutoTokenizer                  # noqa: E402

tok = AutoTokenizer.from_pretrained("openai-community/gpt2")
assert len(tok) > 1000, "tokenizer kosong: berkas tokenizer belum ada di cache"
print(type(tok).__name__, len(tok), tok.pad_token)
tok.pad_token = tok.eos_token                          # GPT-2 tidak punya PAD
for side in ("right", "left"):
    b = tok(["Halo", "Selamat pagi semua"], padding=True, padding_side=side, return_tensors="pt")
    print(side, tuple(b["input_ids"].shape), b["input_ids"][0].tolist(), b["attention_mask"][0].tolist())
print(tok.convert_ids_to_tokens([16256, 220, 50256]))
print(tok.decode([[16256], [15496, 995]]))
t = tok("Selamat pagi semua orang di Indonesia", truncation=True, max_length=4)
print(tok.convert_ids_to_tokens(t["input_ids"]))
