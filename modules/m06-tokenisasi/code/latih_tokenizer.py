r"""Melatih tokenizer BPE byte-level sendiri dengan pipeline `tokenizers` 0.23.3 pada teks UU 28/2014.  [dijalankan]

Pipeline: normalizer (NFC) → pre-tokenizer (ByteLevel, regex GPT-2) → model (BPE) → post-processor (template BOS/EOS)
→ decoder (ByteLevel). Training tokenizer = hitungan pasangan, bukan training neural; selesai < 1 detik.

  .work/venv/Scripts/python.exe -I modules/m06-tokenisasi/code/latih_tokenizer.py
Catatan versi: tokenizers 1.0.0 (15 Des 2026) tidak punya `tokenizers.trainers`; kursus memakai 0.23.3.
"""
import json
import sys
import tempfile
import time
from pathlib import Path

from tokenizers import Tokenizer, decoders, models, normalizers, pre_tokenizers, processors, trainers

sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(__file__).resolve().parents[3]
src = (ROOT / "assets" / "models" / "teks-uu28-2014.js").read_text(encoding="utf-8")
teks = json.loads(src[src.index('text: "') + 6: src.rindex('"') + 1])          # ambil string teks dari aset kursus

tok = Tokenizer(models.BPE())                                                 # model kosong, siap dilatih
tok.normalizer = normalizers.NFC()
tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
tok.decoder = decoders.ByteLevel()
trainer = trainers.BpeTrainer(vocab_size=2000, show_progress=False,
                              special_tokens=["<|pad|>", "<|bos|>", "<|eos|>"],
                              initial_alphabet=pre_tokenizers.ByteLevel.alphabet())
t0 = time.time()
tok.train_from_iterator([teks], trainer=trainer)
print(f"vocab {tok.get_vocab_size()} · {time.time() - t0:.2f} s · ID <|bos|> = {tok.token_to_id('<|bos|>')}")
tok.post_processor = processors.TemplateProcessing(
    single="<|bos|> $A <|eos|>", special_tokens=[("<|bos|>", 1), ("<|eos|>", 2)])
e = tok.encode("Hak Cipta adalah hak eksklusif pencipta.")
print(e.tokens)
print(e.ids)
print(repr(tok.decode(e.ids)))
with tempfile.TemporaryDirectory() as d:
    p = Path(d) / "tok_uu.json"
    tok.save(str(p))
    j = json.loads(p.read_text(encoding="utf-8"))
    print(p.stat().st_size, "byte;", list(j.keys()), "; merge pertama:", j["model"]["merges"][:3])
