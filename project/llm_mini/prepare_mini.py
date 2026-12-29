r"""Siapkan train.bin/val.bin Bahasa Mini untuk training mainan.

Pemilik: M13 GPT dari nol · rancangan: research/R13-gpt-dari-nol.md §2.6, §4.2, §11; format aliran FOUNDATION-SPEC §4.
Antarmuka dari stub orchestrator (Fase 0B, 24 Des 2026); isi ditulis builder M13 (25 Des 2026). Nama dan signature
publik tidak diubah karena dipakai: M15 (paritas sha256 shard), M16.
Tingkat verifikasi: [dijalankan] (±0,3 detik). Dependensi inti hanya numpy.

Aliran training: kalimat disambung '… </s> … </s>' tanpa <s> (bahasa_mini.stream). Train = corpus(20000, 1)
→ 142.615 token uint16; val = corpus(2000, 2). sha256 aliran train (R15): 5e971c97ce8247d871d6356af938318a6e0baaaff6b8a0433740f8f91de26ba8.

Mengapa tanpa <s>: sesudah </s> kalimat berikutnya selalu dimulai, jadi </s> sekaligus menjadi penanda awal (peran
<|endoftext|> pada GPT-2). Bila <s> ikut di aliran, token itu selalu tertebak sesudah </s> (loss 0) dan rata-rata loss
turun di bawah lantai entropy secara semu.

Pemakaian (dari folder project/):
    python -m llm_mini.prepare_mini                      # → data/mini/train.bin, val.bin, meta.json
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import numpy as np

from . import bahasa_mini as bm


def prepare(out_dir: str | Path = "data/mini", n_train: int = 20000, n_val: int = 2000, seed_train: int = 1,
            seed_val: int = 2) -> dict:
    """Tulis train.bin dan val.bin (uint16) + meta.json; kembalikan {"train_tokens", "val_tokens", "sha256_train", "vocab_size"}."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    train = np.array(bm.stream(bm.corpus(n_train, seed_train)), dtype=np.uint16)   # uint16 cukup bila V < 65.536
    val = np.array(bm.stream(bm.corpus(n_val, seed_val)), dtype=np.uint16)
    train.tofile(out / "train.bin")                                                  # 2 byte per token, tanpa header
    val.tofile(out / "val.bin")
    sha = hashlib.sha256(train.tobytes()).hexdigest()
    meta = {"vocab_size": len(bm.VOCAB), "vocab": bm.VOCAB, "eos_id": bm.EOS, "dtype": "uint16",
            "versi_bahasa_mini": bm.VERSION, "n_train": n_train, "n_val": n_val, "seed_train": seed_train,
            "seed_val": seed_val, "train_tokens": int(train.size), "val_tokens": int(val.size), "sha256_train": sha}
    (out / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    return {"train_tokens": int(train.size), "val_tokens": int(val.size), "sha256_train": sha, "vocab_size": len(bm.VOCAB)}


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Bahasa Mini → train.bin / val.bin (uint16)")
    ap.add_argument("--out", default="data/mini")
    ap.add_argument("--n_train", type=int, default=20000)
    ap.add_argument("--n_val", type=int, default=2000)
    a = ap.parse_args()
    t0 = time.perf_counter()
    info = prepare(a.out, a.n_train, a.n_val)
    dt = time.perf_counter() - t0
    data = np.memmap(Path(a.out) / "train.bin", dtype=np.uint16, mode="r")         # baca balik: dtype harus sama
    print(f"train_tokens {info['train_tokens']} | val_tokens {info['val_tokens']} | "
          f"train.bin {(Path(a.out) / 'train.bin').stat().st_size} byte | {dt:.2f} detik")
    print("sha256 train:", info["sha256_train"])
    print("20 token pertama:", " ".join(bm.VOCAB[i] for i in data[:20]))
    print("ID:", [int(i) for i in data[:20]])
