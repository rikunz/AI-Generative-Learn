r"""Uji project/llm_mini/tokenizer.py (milik M06).  [dijalankan] — selesai dalam beberapa detik di CPU.

Jalankan dari folder modul atau root proyek:
  .work/venv/Scripts/python.exe -I modules/m06-tokenisasi/code/test_tokenizer.py        (tanpa pytest)
  .work/venv/Scripts/python.exe -m pytest -q modules/m06-tokenisasi/code/test_tokenizer.py

Yang diuji (R06 §11.3):
  1. korpus mini 10 merge → 10 merge yang sama dengan jejak riset (dalam bentuk byte) dan ID ' dimainkannya';
  2. Bahasa Mini 120 merge → daftar merge identik dengan tokenizers 0.23.3 BpeTrainer (dalam bentuk byte);
  3. encode → decode identitas untuk 200 string acak Unicode (Rng seed 1948), termasuk emoji dan aksara Jawa;
  4. save lalu load → ID sama; special token: "none" vs "all" vs "none_raise";
  5. from_gpt2 → ID sama dengan tiktoken r50k_base untuk 16 string uji R06 §4.2.
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]  # project/tests/ -> root kursus (salinan dari modules/m06-tokenisasi/code/)
sys.path.insert(0, str(ROOT / "project"))
os.environ.setdefault("HF_HOME", str(ROOT / ".work" / "cache" / "hf"))
os.environ.setdefault("TIKTOKEN_CACHE_DIR", str(ROOT / ".work" / "cache" / "tiktoken"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")

from llm_mini.bahasa_mini import corpus               # noqa: E402
from llm_mini.rng import Rng                          # noqa: E402
from llm_mini.tokenizer import B2U, Tokenizer         # noqa: E402

SIDECAR = json.loads((ROOT / "research" / "data" / "R06-tokenisasi.json").read_text(encoding="utf-8"))
KORPUS = SIDECAR["korpus_mini_bpe"]["teks"]
U2B = {c: b for b, c in B2U.items()}


def as_bytes(tok_str: str) -> bytes:
    """String byte-level gaya GPT-2 ('Ġm') → byte (b' m')."""
    return bytes(U2B[c] for c in tok_str)


def merges_bytes(tok: Tokenizer) -> list[tuple[bytes, bytes]]:
    return [(tok.vocab[a], tok.vocab[b]) for a, b in tok.merges]


def test_korpus_mini_10_merge():
    tok = Tokenizer()
    tok.train(KORPUS, vocab_size=256 + 10)
    harap = [(as_bytes(a), as_bytes(b)) for a, b in SIDECAR["korpus_mini_bpe"]["merges"]]
    assert merges_bytes(tok) == harap, merges_bytes(tok)
    ids = tok.encode(" dimainkannya")
    assert [tok.vocab[i] for i in ids] == [b" ", b"di", b"m", b"ain", b"kan", b"nya"]
    assert ids == [32, 263, 109, 262, 257, 265]          # ID byte = nilai byte; ID gabungan = 256 + peringkat
    assert tok.decode(ids) == " dimainkannya"


def test_bahasa_mini_120_merge_sama_dengan_tokenizers():
    from tokenizers import Tokenizer as HFTokenizer, decoders, models, pre_tokenizers, trainers
    teks = " ".join(" ".join(s) for s in corpus(300, seed=1))
    assert len(teks) == 9423
    tok = Tokenizer()
    tok.train(teks, vocab_size=256 + 120)
    hf = HFTokenizer(models.BPE())
    hf.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=True)
    hf.decoder = decoders.ByteLevel()
    hf.train_from_iterator([teks], trainer=trainers.BpeTrainer(
        vocab_size=256 + 120, min_frequency=0, show_progress=False,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), special_tokens=[]))
    hf_merges = json.loads(hf.to_str())["model"]["merges"]
    hf_bytes = [(as_bytes(a), as_bytes(b)) for a, b in (m.split(" ") if isinstance(m, str) else m for m in hf_merges)]
    assert merges_bytes(tok) == hf_bytes


def _string_acak(r: Rng) -> str:
    pool = list("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 .,!?'-\n\t") + [
        "me", "kan", "nya", "di", "ber", " ", "  ", "é", "e\u0301", "ñ", "€", "😀", "👍🏽", "🇮🇩", "👨\u200d👩\u200d👧",
        "ꦲ", "ꦤ", "ꦕ", "你", "好", "م", "ر", "ﬁ", "²", "\u00a0", "<|endoftext|>"]
    return "".join(pool[int(r.uniform() * len(pool))] for _ in range(1 + int(r.uniform() * 40)))


def test_round_trip_200_string_acak():
    tok = Tokenizer()
    tok.train(KORPUS + " " + " ".join(" ".join(s) for s in corpus(100, seed=2)), vocab_size=256 + 60, special_tokens=("<|endoftext|>",))
    r = Rng(1948)
    for _ in range(200):
        s = _string_acak(r)
        assert tok.decode(tok.encode(s)) == s, repr(s)
        assert tok.decode(tok.encode(s, allowed_special="all")) == s, repr(s)


def test_save_load_dan_special_token():
    tok = Tokenizer()
    tok.train(KORPUS, vocab_size=256 + 10 + 1, special_tokens=("<|endoftext|>",))
    assert tok.special_tokens == {"<|endoftext|>": 266} and len(tok) == 267
    s = "cerita itu dibacakan.<|endoftext|>"
    assert tok.encode(s, allowed_special="all")[-1] == 266
    assert 266 not in tok.encode(s)                       # "none": special token di teks = teks biasa
    try:
        tok.encode(s, allowed_special="none_raise")
        raise AssertionError("seharusnya ValueError")
    except ValueError:
        pass
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "tok.json")
        tok.save(p)
        tok2 = Tokenizer.load(p)
    teks = "ibu membacakan cerita dimainkannya 🇮🇩"
    assert tok2.encode(teks) == tok.encode(teks) and tok2.merges == tok.merges and tok2.special_tokens == tok.special_tokens


def test_from_gpt2_sama_dengan_tiktoken():
    import tiktoken
    from huggingface_hub import hf_hub_download
    rev = "607a30d783dfa663caf39e06633721c8d4cfcd7e"
    tok = Tokenizer.from_gpt2(hf_hub_download("openai-community/gpt2", "vocab.json", revision=rev),
                              hf_hub_download("openai-community/gpt2", "merges.txt", revision=rev))
    assert len(tok) == 50257 and tok.special_tokens == {"<|endoftext|>": 50256}
    enc = tiktoken.get_encoding("r50k_base")
    for v in SIDECAR["gpt2_vektor_uji"]["vektor"]:
        s = v["text"]
        assert tok.encode(s) == enc.encode_ordinary(s) == v["ids"], s
        assert tok.decode(tok.encode(s)) == s
    assert tok.encode("<|endoftext|>", allowed_special="all") == [50256]


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    t0 = time.time()
    tests = [(k, f) for k, f in sorted(globals().items()) if k.startswith("test_") and callable(f)]
    gagal = 0
    for nama, f in tests:
        t1 = time.time()
        try:
            f()
            print(f"lolos  {nama}  ({time.time() - t1:.2f} s)")
        except Exception as e:                          # noqa: BLE001
            gagal += 1
            print(f"GAGAL  {nama}: {type(e).__name__}: {e}")
    print(f"{len(tests) - gagal}/{len(tests)} uji lolos dalam {time.time() - t0:.1f} s")
    raise SystemExit(1 if gagal else 0)
