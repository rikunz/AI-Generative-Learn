r"""Membuat aset tokenizer nyata untuk lab M06: tok-gpt2 (r50k_base) dan tok-modern (o200k_base).  [dijalankan]

Sumber berlisensi jelas (riset R06 §7.3):
  - tok-gpt2   = vocab.json  openai-community/gpt2  (MIT)        → 50.256 token reguler + <|endoftext|> (ID 50256)
  - tok-modern = tokenizer.json openai/gpt-oss-20b (Apache-2.0)  → 199.998 token reguler (ID 0..199.997)
Keduanya dicocokkan byte demi byte dengan tiktoken 0.14.0 (r50k_base, o200k_base) sebelum ditulis.

Format payload (dibaca TXT.tok.load di assets/js/lib/txt.js):
  n byte panjang token (uint8, urut peringkat = ID)  +  byte semua token bersambung  → gzip level 9 (mtime 0) → base64.

Jalankan dari root proyek:
  .work/venv/Scripts/python.exe -I modules/m06-tokenisasi/code/buat_aset_tokenizer.py
Keluaran: assets/models/tok-gpt2.js, assets/models/tok-modern.js (NOTICE ditulis terpisah dengan tangan).
"""
from __future__ import annotations

import base64
import gzip
import hashlib
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
os.environ.setdefault("HF_HOME", str(ROOT / ".work" / "cache" / "hf"))
os.environ.setdefault("TIKTOKEN_CACHE_DIR", str(ROOT / ".work" / "cache" / "tiktoken"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")          # berkas sudah ada di cache kursus; jangan unduh ulang

import tiktoken                                        # noqa: E402
import tokenizers                                      # noqa: E402  (hanya untuk mencatat versi)
from huggingface_hub import hf_hub_download            # noqa: E402

REV_GPT2 = "607a30d783dfa663caf39e06633721c8d4cfcd7e"  # snapshot openai-community/gpt2 di cache kursus
REV_OSS = "6cee5e81ee83917806bbde320786a8fb61efebee"   # snapshot openai/gpt-oss-20b di cache kursus

# Regex pra-tokenisasi versi JavaScript (sama dengan TXT.tok.PAT di txt.js; diuji riset M06 pada 1.513 baris).
PAT_JS = {
    "r50k_base": r"""'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+""",
    "o200k_base": "|".join([
        r"""[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])?""",
        r"""[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])?""",
        r"""\p{N}{1,3}""", r""" ?[^\s\p{L}\p{N}]+[\r\n/]*""", r"""\s*[\r\n]+""", r"""\s+(?!\S)""", r"""\s+""",
    ]),
}


def bytes_to_unicode() -> dict[int, str]:
    """Pemetaan GPT-2: 188 byte 'terlihat' ke dirinya, 68 byte lain ke U+0100 + n (spasi → 'Ġ')."""
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, map(chr, cs)))


U2B = {c: b for b, c in bytes_to_unicode().items()}


def tokens_from_vocab(vocab: dict[str, int], n: int) -> list[bytes]:
    """vocab string byte-level → daftar byte token urut ID 0..n−1 (ID ≥ n = special/added token, dilewati)."""
    out: list[bytes | None] = [None] * n
    for s, i in vocab.items():
        if i < n:
            out[i] = bytes(U2B[c] for c in s)
    hilang = [i for i, t in enumerate(out) if t is None]
    assert not hilang, f"ID tanpa token: {hilang[:5]}"
    return out  # type: ignore[return-value]


def cocokkan(tokens: list[bytes], enc_name: str) -> int:
    """Jumlah selisih terhadap peringkat tiktoken (harus 0)."""
    ranks = tiktoken.get_encoding(enc_name)._mergeable_ranks
    assert len(ranks) == len(tokens), (len(ranks), len(tokens))
    return sum(1 for b, r in ranks.items() if tokens[r] != b)


def tulis_aset(aset_id: str, enc_name: str, tokens: list[bytes], special: dict[str, int], n_vocab: int, meta: dict) -> dict:
    assert max(len(t) for t in tokens) < 256
    payload = bytes(len(t) for t in tokens) + b"".join(tokens)
    gz = gzip.compress(payload, 9, mtime=0)
    b64 = base64.b64encode(gz).decode("ascii")
    info = {"n_ranks": len(tokens), "raw_bytes": len(payload), "gzip_bytes": len(gz), "b64_bytes": len(b64),
            "sha256_gzip": hashlib.sha256(gz).hexdigest(), "max_len": max(len(t) for t in tokens)}
    meta = dict(meta, **info)
    head = (
        f"/* {aset_id} — {meta['judul']}\n"
        f"   Sumber: {meta['sumber']} (lisensi {meta['lisensi']}); identik dengan tiktoken {enc_name}. Rincian: {aset_id}.NOTICE.md.\n"
        "   Dibuat oleh modules/m06-tokenisasi/code/buat_aset_tokenizer.py. Dibaca TXT.tok.load(VAI.assets['" + aset_id + "']).\n"
        "   Format b64: base64(gzip(n × uint8 panjang token, lalu byte token bersambung urut peringkat)). */\n"
    )
    obj = {"name": enc_name, "nVocab": n_vocab, "nRanks": len(tokens), "special": special, "pat": PAT_JS[enc_name], "meta": meta}
    js = (head + "(function () { var V = (window.VAI = window.VAI || {}); V.assets = V.assets || {};\n"
          + f"var A = {json.dumps(obj, ensure_ascii=False)};\n"
          + f"A.b64 = '{b64}';\n"
          + f"V.assets['{aset_id}'] = A; }})();\n")
    out = ROOT / "assets" / "models" / f"{aset_id}.js"
    out.write_text(js, encoding="utf-8", newline="\n")
    info["file_bytes"] = out.stat().st_size
    return info


def main() -> int:
    t0 = time.time()
    print("python", sys.version.split()[0], "| tiktoken", tiktoken.__version__, "| tokenizers", tokenizers.__version__)

    # ---- GPT-2: vocab.json (MIT) ----
    p = hf_hub_download("openai-community/gpt2", "vocab.json", revision=REV_GPT2)
    vocab = json.loads(Path(p).read_text(encoding="utf-8"))
    print("gpt2 vocab.json entri:", len(vocab), "| ID <|endoftext|>:", vocab["<|endoftext|>"])
    tok_gpt2 = tokens_from_vocab(vocab, 50256)
    print("selisih vs tiktoken r50k_base:", cocokkan(tok_gpt2, "r50k_base"))
    enc = tiktoken.get_encoding("r50k_base")
    info = tulis_aset("tok-gpt2", "r50k_base", tok_gpt2, {"<|endoftext|>": 50256}, 50257, {
        "judul": "vocabulary GPT-2 (r50k_base), 50.256 token reguler + <|endoftext|>",
        "sumber": "huggingface.co/openai-community/gpt2 vocab.json (revisi " + REV_GPT2[:12] + ")", "lisensi": "MIT",
        "tanggal": "2026-12-25", "tiktoken": tiktoken.__version__, "pat_tiktoken": enc._pat_str,
        "atribusi": "Vocabulary GPT-2 (OpenAI, 2019), dari openai-community/gpt2, lisensi MIT; identik dengan tiktoken r50k_base."})
    print("tok-gpt2:", info)
    del vocab

    # ---- o200k: tokenizer.json gpt-oss-20b (Apache-2.0) ----
    p = hf_hub_download("openai/gpt-oss-20b", "tokenizer.json", revision=REV_OSS)
    j = json.loads(Path(p).read_text(encoding="utf-8"))
    vocab = j["model"]["vocab"]
    added = {a["content"]: a["id"] for a in j.get("added_tokens", [])}
    del j
    print("gpt-oss vocab:", len(vocab), "| added token:", len(added), "| ID terkecil added:", min(added.values()))
    tok_o200k = tokens_from_vocab(vocab, 199998)
    print("selisih vs tiktoken o200k_base:", cocokkan(tok_o200k, "o200k_base"))
    enc = tiktoken.get_encoding("o200k_base")
    info = tulis_aset("tok-modern", "o200k_base", tok_o200k, {"<|endoftext|>": 199999, "<|endofprompt|>": 200018}, 200019, {
        "judul": "vocabulary o200k_base (GPT-4o sampai GPT-5 menurut pemetaan tiktoken; gpt-oss memakai varian o200k_harmony)",
        "sumber": "huggingface.co/openai/gpt-oss-20b tokenizer.json (revisi " + REV_OSS[:12] + ")", "lisensi": "Apache-2.0",
        "tanggal": "2026-12-25", "tiktoken": tiktoken.__version__, "pat_tiktoken": enc._pat_str,
        "atribusi": "Vocabulary o200k (OpenAI), dari tokenizer.json openai/gpt-oss-20b, lisensi Apache-2.0; identik dengan tiktoken o200k_base."})
    print("tok-modern:", info)

    # ---- uji cepat: encode dengan tiktoken (acuan vektor uji R06 §7.3) ----
    for nm in ("r50k_base", "o200k_base"):
        e = tiktoken.get_encoding(nm)
        print(nm, "Selamat pagi, Indonesia! ->", e.encode_ordinary("Selamat pagi, Indonesia!"))
    print(f"selesai {time.time() - t0:.1f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
