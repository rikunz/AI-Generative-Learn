r"""Token per kata, token per karakter, dan premium lintas bahasa × tokenizer (NTREX-128).  [dijalankan]

Pengukuran ulang tabel R06 §5.1 (sumber aset tabel-token-bahasa). Bukan training: hanya menghitung token.
Setiap kalimat di-encode terpisah tanpa special token, lalu dijumlah. Premium = token bahasa X / token Inggris
dengan tokenizer yang sama (definisi Petrov dkk. 2023). ±30–60 detik setelah semua berkas ada di cache.

Pemakaian (dari root proyek):
  .work/venv/Scripts/python.exe -I modules/m06-tokenisasi/code/bandingkan_tokenizer.py            # unduh NTREX (±3,7 MB) bila perlu
  .work/venv/Scripts/python.exe -I modules/m06-tokenisasi/code/bandingkan_tokenizer.py --ntrex <folder berkas newstest2019-*.txt>
  .work/venv/Scripts/python.exe -I modules/m06-tokenisasi/code/bandingkan_tokenizer.py --paralel id.txt en.txt --tokenizer o200k,qwen3.5
  ... --csv hasil.csv
NTREX-128 berlisensi CC BY-SA 4.0 dan tidak dibundel di kursus; skrip ini mengunduhnya dari repo resmi Microsoft.
Tokenizer diunduh dari repo resmi ke HF_HOME / TIKTOKEN_CACHE_DIR kursus (±60 MB pada jalan pertama).
"""
from __future__ import annotations

import argparse
import csv
import gc
import os
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
os.environ.setdefault("HF_HOME", str(ROOT / ".work" / "cache" / "hf"))
os.environ.setdefault("TIKTOKEN_CACHE_DIR", str(ROOT / ".work" / "cache" / "tiktoken"))

LANGS = {"eng": "newstest2019-src.eng.txt", "ind": "newstest2019-ref.ind.txt", "msa": "newstest2019-ref.msa.txt",
         "fil": "newstest2019-ref.fil.txt", "vie": "newstest2019-ref.vie.txt", "hin": "newstest2019-ref.hin.txt",
         "arb": "newstest2019-ref.arb.txt", "tha": "newstest2019-ref.tha.txt", "zho": "newstest2019-ref.zho-CN.txt",
         "jpn": "newstest2019-ref.jpn.txt"}
NTREX_URL = "https://raw.githubusercontent.com/MicrosoftTranslator/NTREX/main/NTREX-128/"
SEMUA = ["gpt2_r50k", "cl100k", "o200k", "qwen3.5", "gemma4", "deepseek_v4", "xlmr", "indobert"]


def muat(nama: str):
    """Kembalikan (fungsi hitung token, fungsi ID UNK atau None). Tokenizer dimuat satu per satu agar RAM kecil."""
    if nama in ("gpt2_r50k", "cl100k", "o200k"):
        import tiktoken
        e = tiktoken.get_encoding({"gpt2_r50k": "r50k_base", "cl100k": "cl100k_base", "o200k": "o200k_base"}[nama])
        return (lambda s: len(e.encode_ordinary(s))), None
    from huggingface_hub import hf_hub_download
    from tokenizers import Tokenizer, models, normalizers, pre_tokenizers
    if nama in ("qwen3.5", "gemma4", "deepseek_v4"):
        repo = {"qwen3.5": "Qwen/Qwen3.5-0.8B", "gemma4": "google/gemma-4-E2B-it", "deepseek_v4": "deepseek-ai/DeepSeek-V4-Flash"}[nama]
        t = Tokenizer.from_file(hf_hub_download(repo, "tokenizer.json"))
        assert t.get_vocab_size() > 1000, f"tokenizer {repo} kosong?"
        return (lambda s: len(t.encode(s, add_special_tokens=False).ids)), None
    if nama == "xlmr":
        import sentencepiece as spm
        sp = spm.SentencePieceProcessor(model_file=hf_hub_download("FacebookAI/xlm-roberta-base", "sentencepiece.bpe.model"))
        return (lambda s: len(sp.encode(s))), None
    if nama == "indobert":                       # WordPiece tanpa byte fallback: kata tak dikenal → [UNK]
        t = Tokenizer(models.WordPiece.from_file(hf_hub_download("indobenchmark/indobert-base-p1", "vocab.txt"), unk_token="[UNK]"))
        t.normalizer = normalizers.BertNormalizer(lowercase=True)
        t.pre_tokenizer = pre_tokenizers.BertPreTokenizer()
        unk = t.token_to_id("[UNK]")
        return (lambda s: len(t.encode(s, add_special_tokens=False).ids)), (lambda s: t.encode(s, add_special_tokens=False).ids.count(unk))
    raise SystemExit(f"tokenizer tidak dikenal: {nama}")


def baca_ntrex(folder: Path | None) -> dict[str, list[str]]:
    if folder is None:
        folder = ROOT / ".work" / "cache" / "ntrex"
        folder.mkdir(parents=True, exist_ok=True)
        for fn in LANGS.values():
            if not (folder / fn).exists():
                print("unduh", fn)
                urllib.request.urlretrieve(NTREX_URL + fn, folder / fn)
    return {k: (folder / fn).read_text(encoding="utf-8").rstrip("\n").split("\n") for k, fn in LANGS.items()}


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--ntrex", type=Path, default=None, help="folder berisi berkas newstest2019-*.txt NTREX-128")
    ap.add_argument("--paralel", nargs="+", default=None, help="berkas paralel; berkas TERAKHIR = acuan (mis. teks Inggris)")
    ap.add_argument("--tokenizer", default=",".join(SEMUA))
    ap.add_argument("--csv", default=None)
    a = ap.parse_args()
    t0 = time.time()
    if a.paralel:
        data = {Path(p).stem: Path(p).read_text(encoding="utf-8").rstrip("\n").split("\n") for p in a.paralel}
        acuan = Path(a.paralel[-1]).stem
    else:
        data = baca_ntrex(a.ntrex)
        acuan = "eng"
    n = {len(v) for v in data.values()}
    assert len(n) == 1, f"jumlah baris tidak sama: { {k: len(v) for k, v in data.items()} }"
    kata = {k: sum(len(l.split()) for l in v) for k, v in data.items()}
    kar = {k: sum(len(l) for l in v) for k, v in data.items()}
    print(f"{n.pop()} kalimat per bahasa · kata (spasi): {kata} · karakter: {kar}")
    tok_names = [t.strip() for t in a.tokenizer.split(",") if t.strip()]
    hasil: dict[str, dict[str, int]] = {}
    unk: dict[str, int] = {}
    for nm in tok_names:
        t1 = time.time()
        f, f_unk = muat(nm)
        hasil[nm] = {k: sum(f(l) for l in v) for k, v in data.items()}
        if f_unk:
            unk = {k: sum(f_unk(l) for l in v) for k, v in data.items()}
        del f, f_unk
        gc.collect()
        print(f"  {nm:12s} {time.time() - t1:5.1f} s  {hasil[nm]}")
    langs = list(data)
    head = "bahasa ".ljust(8) + "".join(f"{t:>12}" for t in tok_names)
    print("\nPremium terhadap", acuan, "(token bahasa / token acuan, tokenizer sama)\n" + head)
    for k in langs:
        print(k.ljust(8) + "".join(f"{hasil[t][k] / hasil[t][acuan]:12.3f}" for t in tok_names))
    print("\nToken per kata (dipisah spasi; tidak bermakna untuk tha/zho/jpn)\n" + head)
    for k in langs:
        print(k.ljust(8) + "".join(f"{hasil[t][k] / kata[k]:12.3f}" for t in tok_names))
    print("\nToken per karakter\n" + head)
    for k in langs:
        print(k.ljust(8) + "".join(f"{hasil[t][k] / kar[k]:12.4f}" for t in tok_names))
    if unk:
        print("\nTingkat [UNK] IndoBERT:", {k: f"{unk[k]}/{hasil['indobert'][k]} = {unk[k] / hasil['indobert'][k]:.2%}" for k in langs})
    if a.csv:
        with open(a.csv, "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["tokenizer", "bahasa", "token", "kata", "karakter", "premium", "token_per_kata", "token_per_karakter"])
            for t in tok_names:
                for k in langs:
                    w.writerow([t, k, hasil[t][k], kata[k], kar[k], round(hasil[t][k] / hasil[t][acuan], 5),
                                round(hasil[t][k] / kata[k], 5), round(hasil[t][k] / kar[k], 5)])
        print("CSV ditulis:", a.csv)
    print(f"selesai {time.time() - t0:.1f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
