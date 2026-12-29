r"""Memakai tokenizer proyek llm_mini (project/llm_mini/tokenizer.py, milik M06).  [dijalankan] < 1 detik

  .work/venv/Scripts/python.exe -I modules/m06-tokenisasi/code/pakai_tokenizer_llm_mini.py
"""
import sys
import tempfile
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "project"))
from llm_mini.bahasa_mini import corpus          # noqa: E402
from llm_mini.tokenizer import Tokenizer         # noqa: E402

teks = " ".join(" ".join(s) for s in corpus(300, seed=1))       # Bahasa Mini, 9.423 byte
tok = Tokenizer()                                               # regex GPT-2, ID byte = nilai byte
tok.train(teks, vocab_size=256 + 30 + 1, special_tokens=("<|endoftext|>",))
print(len(tok), tok.special_tokens, [tok.vocab[i] for i in range(256, 262)])
ids = tok.encode("budi membaca buku .<|endoftext|>", allowed_special="all")
print(ids, [tok.vocab.get(i, b"<special>") for i in ids])
print(repr(tok.decode(ids)))
with tempfile.TemporaryDirectory() as d:
    tok.save(f"{d}/tok.json")
    print(Tokenizer.load(f"{d}/tok.json").encode("budi membaca buku .") == tok.encode("budi membaca buku ."))
