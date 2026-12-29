r"""Unigram LM dengan SentencePiece: training kecil, n-best, sampling, dan Viterbi pada model XLM-R.  [dijalankan]

Training SentencePiece di sini = EM + pemangkasan vocabulary pada ±1.000 kalimat (non-neural, < 5 detik).
Teks UU dipecah per kalimat dulu: baris > 4.192 byte (max_sentence_length) dilewati trainer.
Tiga baris sampel (enable_sampling=True) berbeda di setiap jalan: di mesin kursus, spm.set_random_generator_seed
tidak membuat sampel ini bisa diulang (dicek builder M06, 25 Des 2026), jadi keluaran di README hanya satu contoh jalan.

  .work/venv/Scripts/python.exe -I modules/m06-tokenisasi/code/sentencepiece_unigram.py
"""
import json
import os
import sys
import tempfile
from pathlib import Path

import regex as re
import sentencepiece as spm

sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(__file__).resolve().parents[3]
os.environ.setdefault("HF_HOME", str(ROOT / ".work" / "cache" / "hf"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
src = (ROOT / "assets" / "models" / "teks-uu28-2014.js").read_text(encoding="utf-8")
teks = json.loads(src[src.index('text: "') + 6: src.rindex('"') + 1])
kalimat = [k.strip() for k in re.split(r"(?<=[.;:])\s+", teks) if k.strip()]
print(len(kalimat), "kalimat; terpanjang", max(len(k.encode()) for k in kalimat), "byte")

with tempfile.TemporaryDirectory() as d:
    prefix = os.path.join(d, "sp_unigram")
    log = open(os.path.join(d, "log.txt"), "w", encoding="utf-8")     # logstream harus berkas sungguhan
    spm.SentencePieceTrainer.train(sentence_iterator=iter(kalimat), model_prefix=prefix, vocab_size=1000,
                                   model_type="unigram", character_coverage=1.0, byte_fallback=True, logstream=log)
    log.close()
    sp = spm.SentencePieceProcessor(model_file=prefix + ".model")
    print(sp.get_piece_size(), [sp.id_to_piece(i) for i in range(3)])
    print(sp.encode("ketidakadilan pencipta", out_type=str))
    print(sp.nbest_encode_as_pieces("penciptaan", 3))
    print(sp.encode("ꦲ", out_type=str))                                     # byte fallback: <0xNN>
    for _ in range(3):                                                      # subword regularization: segmentasi disampel
        print(sp.encode("penciptaan", out_type=str, enable_sampling=True, alpha=0.1, nbest_size=-1))

from huggingface_hub import hf_hub_download                                  # noqa: E402

xlmr = spm.SentencePieceProcessor(model_file=hf_hub_download("FacebookAI/xlm-roberta-base", "sentencepiece.bpe.model"))
for pieces in xlmr.nbest_encode_as_pieces("membacakan", 4):                  # Viterbi n-best, model Unigram XLM-R
    skor = [xlmr.get_score(xlmr.piece_to_id(p)) for p in pieces]
    print(pieces, [round(s, 4) for s in skor], round(sum(skor), 4))
