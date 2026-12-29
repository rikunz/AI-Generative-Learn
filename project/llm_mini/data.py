r"""Pipeline data mini: teks → token → shard biner + manifest berhash, plus MinHash dari nol.

Pemilik: M15 Data untuk LLM · rancangan: research/R15-data-llm.md §3.3, §4.3, §11.
Antarmuka dari stub orchestrator (Fase 0B, 24 Des 2026); isi ditulis builder M15 (25 Des 2026). Nama dan signature
publik dari stub (`write_shards`, `minhash_signature`) tidak diubah karena dipakai: M16. Fungsi lain di bawah adalah
tambahan builder (antarmuka yang direkomendasikan R15 §4.3).
Tingkat verifikasi: [dijalankan] (±0,3 detik). Dependensi inti hanya numpy + pustaka standar (hashlib, json).

Format berkas (sama dengan train.bin M13, R15 §3.3):
- tiap shard = deret ID token **tanpa header**, little-endian; '<u2' bila vocab ≤ 65.536, selain itu '<u4';
- dokumen boleh terbelah antar shard; pembatas dokumen = EOS ('</s>' id 1 di Bahasa Mini);
- manifest.json mencatat dtype, token per shard, n_tokens, n_bytes, dan sha256 tiap shard (pola datasheet mini).

Bahasa Mini v1: train = corpus(20000, 1) → 142.615 token → 3 shard (50.000/50.000/42.615); sha256 gabungan
shard = sha256 train.bin M13 = 5e971c97ce8247d871d6356af938318a6e0baaaff6b8a0433740f8f91de26ba8 (R15).

Jebakan Windows (R15 §4.3): np.memmap yang masih terbuka mengunci berkas. Menulis ulang shard yang sedang di-memmap
gagal dengan `OSError: [Errno 22] Invalid argument`. Hapus referensinya (`del mm`) sebelum menulis.

Pemakaian (dari folder project/):
    python -m llm_mini.data --out data/bahasa_mini_shards --shard_tokens 50000
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from functools import lru_cache
from typing import Callable, Iterable, Iterator, Mapping, Sequence

import numpy as np

FORMAT_VERSION = 1
UINT16_MAX_VOCAB = 65_536          # ID 0..65.535 muat di uint16
_M32 = 0xFFFFFFFF


# ---------------------------------------------------------------------------------------------------------------
# Lebar ID, hash, dan encode dokumen
# ---------------------------------------------------------------------------------------------------------------
def dtype_for_vocab(vocab_size: int) -> np.dtype:
    """'<u2' (2 byte) bila semua ID < 65.536, selain itu '<u4' (4 byte). Vocab 65.537 sudah butuh 4 byte."""
    return np.dtype("<u2") if vocab_size <= UINT16_MAX_VOCAB else np.dtype("<u4")


def sha256_bytes(b: bytes) -> str:
    """sha256 heksadesimal (64 karakter) dari bytes."""
    return hashlib.sha256(b).hexdigest()


def vocab_hash(vocab: Sequence[str]) -> str:
    """Sidik vocabulary: sha256 dari token yang digabung '\n'. Shard tanpa vocab yang sama tidak bermakna."""
    return sha256_bytes("\n".join(vocab).encode("utf-8"))


def encode_docs(docs: Iterable, encode: Callable, eos_id: int) -> Iterator[list[int]]:
    """Satu dokumen → ID token + EOS di akhir (pemisah dokumen, peran <|endoftext|> pada GPT-2)."""
    for d in docs:
        yield list(encode(d)) + [eos_id]


# ---------------------------------------------------------------------------------------------------------------
# Menulis shard dan manifest
# ---------------------------------------------------------------------------------------------------------------
def write_split(token_lists: Iterable[Sequence[int]], out_dir: str, prefix: str, tokens_per_shard: int,
                dtype: np.dtype) -> list[dict]:
    """Isi shard sampai tepat `tokens_per_shard` token (shard terakhir boleh lebih pendek).

    Mengembalikan daftar {"file", "n_tokens", "n_bytes", "sha256"} per shard, siap dimasukkan ke manifest.
    """
    if tokens_per_shard <= 0:
        raise ValueError("tokens_per_shard harus > 0")
    dtype = np.dtype(dtype)
    limit = np.iinfo(dtype).max
    os.makedirs(out_dir, exist_ok=True)
    shards: list[dict] = []
    buf: list[int] = []

    def flush(tokens: list[int]) -> None:
        arr = np.asarray(tokens, dtype=np.int64)
        if arr.size and (arr.min() < 0 or arr.max() > limit):      # astype diam-diam membungkus ID > 65.535
            raise ValueError(f"ID token di luar rentang {dtype}: min {arr.min()}, max {arr.max()}")
        raw = arr.astype(dtype).tobytes()
        name = f"{prefix}_{len(shards):05d}.bin"
        with open(os.path.join(out_dir, name), "wb") as f:
            f.write(raw)
        shards.append({"file": name, "n_tokens": int(arr.size), "n_bytes": len(raw), "sha256": sha256_bytes(raw)})

    for toks in token_lists:
        buf.extend(int(t) for t in toks)
        while len(buf) >= tokens_per_shard:
            flush(buf[:tokens_per_shard])
            buf = buf[tokens_per_shard:]
    if buf:
        flush(buf)
    return shards


def write_manifest(out_dir: str, meta: Mapping, splits: Mapping[str, list[dict]]) -> dict:
    """Tulis manifest.json: meta + per split {n_tokens, shards}. Tanpa timestamp supaya sha256 manifest deterministik."""
    man = {"format_version": FORMAT_VERSION, **meta,
           "splits": {k: {"n_tokens": sum(s["n_tokens"] for s in v), "shards": list(v)} for k, v in splits.items()}}
    with open(os.path.join(out_dir, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(man, f, indent=2, ensure_ascii=False)
    return man


def write_shards(tokens, out_dir: str, shard_size: int = 50_000) -> dict:
    """Tulis shard <u2 + manifest sha256; kembalikan manifest.

    `tokens` boleh berupa deret ID 1D (list atau array; disimpan sebagai split "train") atau dict
    {nama_split: deret ID}. Lebar ID dipilih dari ID terbesar ('<u2' bila < 65.536, selain itu '<u4');
    pakai `write_split` + `write_manifest` bila lebar harus mengikuti ukuran vocabulary.
    """
    splits_in = dict(tokens) if isinstance(tokens, Mapping) else {"train": tokens}
    arrays = {k: np.asarray(v, dtype=np.int64).ravel() for k, v in splits_in.items()}
    max_id = max((int(a.max()) for a in arrays.values() if a.size), default=0)
    dt = dtype_for_vocab(max_id + 1)
    splits = {k: write_split([a], out_dir, k, shard_size, dt) for k, a in arrays.items()}
    meta = {"dataset": "write_shards", "dtype": dt.str, "tokens_per_shard": int(shard_size), "max_id": max_id,
            "stream_format": "deret ID apa adanya (pemanggil menaruh EOS sendiri)"}
    return write_manifest(out_dir, meta, splits)


# ---------------------------------------------------------------------------------------------------------------
# Membaca dan memverifikasi
# ---------------------------------------------------------------------------------------------------------------
def read_manifest(out_dir: str) -> dict:
    with open(os.path.join(out_dir, "manifest.json"), encoding="utf-8") as f:
        return json.load(f)


def verify(out_dir: str) -> list[str]:
    """Hitung ulang ukuran dan sha256 tiap shard; kembalikan daftar masalah (kosong = sehat)."""
    man = read_manifest(out_dir)
    item = np.dtype(man["dtype"]).itemsize
    problems: list[str] = []
    for info in man["splits"].values():
        for s in info["shards"]:
            p = os.path.join(out_dir, s["file"])
            if not os.path.exists(p):
                problems.append(f"{s['file']}: hilang")
                continue
            with open(p, "rb") as f:
                raw = f.read()
            if len(raw) != s["n_tokens"] * item:
                problems.append(f"{s['file']}: ukuran {len(raw)} != {s['n_tokens']}*{item}")
            if sha256_bytes(raw) != s["sha256"]:
                problems.append(f"{s['file']}: sha256 berbeda")
    return problems


def load_split(out_dir: str, split: str = "train") -> list[np.memmap]:
    """Satu np.memmap read-only per shard, dengan dtype dari manifest (jangan pakai default uint8)."""
    man = read_manifest(out_dir)
    dt = np.dtype(man["dtype"])
    return [np.memmap(os.path.join(out_dir, s["file"]), dtype=dt, mode="r") for s in man["splits"][split]["shards"]]


def read_split(out_dir: str, split: str = "train") -> np.ndarray:
    """Gabungan semua shard satu split sebagai array biasa (salinan di RAM; memmap langsung dilepas)."""
    mms = load_split(out_dir, split)
    out = np.concatenate([np.asarray(m) for m in mms]) if mms else np.zeros(0, dtype=np.uint16)
    del mms
    return out


# ---------------------------------------------------------------------------------------------------------------
# Bahasa Mini → shard
# ---------------------------------------------------------------------------------------------------------------
def prepare_bahasa_mini(out_dir: str, n_train: int = 20_000, seed_train: int = 1, n_val: int = 2_000,
                        seed_val: int = 2, tokens_per_shard: int = 50_000) -> dict:
    """Train corpus(n_train, seed_train) dan val corpus(n_val, seed_val) → shard + manifest; kembalikan manifest.

    Aliran sama dengan M13: 'kata … . </s>' tanpa <s>. Dengan nilai bawaan: train 142.615 token (3 shard), val 14.229.
    """
    from .bahasa_mini import EOS, STOI, VERSION, VOCAB, corpus

    dt = dtype_for_vocab(len(VOCAB))
    enc = lambda sent: [STOI[w] for w in sent]  # noqa: E731
    splits = {"train": write_split(encode_docs(corpus(n_train, seed_train), enc, EOS), out_dir, "train", tokens_per_shard, dt),
              "val": write_split(encode_docs(corpus(n_val, seed_val), enc, EOS), out_dir, "val", tokens_per_shard, dt)}
    meta = {"dataset": f"bahasa_mini {VERSION}",
            "source": {"train": {"n": n_train, "seed": seed_train}, "val": {"n": n_val, "seed": seed_val}},
            "tokenizer": "kata (VOCAB bahasa_mini)", "vocab_size": len(VOCAB), "vocab_sha256": vocab_hash(VOCAB),
            "eos_id": EOS, "dtype": dt.str, "tokens_per_shard": tokens_per_shard,
            "stream_format": "kata ... . </s> (tanpa <s>)"}
    return write_manifest(out_dir, meta, splits)


# ---------------------------------------------------------------------------------------------------------------
# Shingle, Jaccard, MinHash (identik dengan datasketch 2.x skema 'affine32')
# ---------------------------------------------------------------------------------------------------------------
def shingles(text: str, k: int = 5, mode: str = "word") -> set[str]:
    """Himpunan shingle: n-gram k kata (mode 'word', spasi dirapikan, huruf kecil) atau k karakter (mode 'char')."""
    t = " ".join(text.lower().split())
    if mode == "char":
        return {t[i:i + k] for i in range(len(t) - k + 1)}
    w = t.split()
    return {" ".join(w[i:i + k]) for i in range(len(w) - k + 1)}


def jaccard(a: set, b: set) -> float:
    """|A ∩ B| / |A ∪ B|; dua himpunan kosong dianggap identik (1,0)."""
    u = len(a | b)
    return len(a & b) / u if u else 1.0


def _sha1_hash32(b: bytes) -> int:
    """4 byte pertama SHA-1, little-endian (= datasketch.hashfunc.sha1_hash32)."""
    return int.from_bytes(hashlib.sha1(b).digest()[:4], "little")


def _fmix32(h: int) -> int:
    """Finalizer MurmurHash3: bijeksi 32 bit yang mengaduk bit (dipakai datasketch >= 2.0)."""
    h ^= h >> 16
    h = (h * 0x85EBCA6B) & _M32
    h ^= h >> 13
    h = (h * 0xC2B2AE35) & _M32
    return h ^ (h >> 16)


@lru_cache(maxsize=16)
def _perms_affine32(num_perm: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Parameter permutasi a (ganjil) dan b dari np.random.RandomState(seed), urutan sama dengan datasketch."""
    g = np.random.RandomState(seed)
    a = g.randint(0, 1 << 31, num_perm, dtype=np.uint32) * np.uint32(2) + np.uint32(1)
    b = g.randint(0, 1 << 32, num_perm, dtype=np.uint32)
    return a.astype(np.uint64), b.astype(np.uint64)


def minhash_signature(shingles: set[str], num_perm: int = 128, seed: int = 1):
    """Tanda tangan MinHash (np.ndarray uint32, shape (num_perm,)), identik bit demi bit dengan
    `datasketch.MinHash(num_perm, seed)` versi 2.x (skema bawaan 'affine32') setelah `update(s.encode())` per shingle.

    Rumus: h = fmix32(sha1_32(shingle)); sig[k] = min atas shingle dari (a_k·h + b_k) mod 2³².
    Himpunan kosong → semua 2³² − 1 (sama dengan datasketch).
    """
    a, b = _perms_affine32(int(num_perm), int(seed))
    sig = np.full(int(num_perm), _M32, dtype=np.uint64)
    m32 = np.uint64(_M32)
    for s in shingles:
        h = np.uint64(_fmix32(_sha1_hash32(s.encode("utf-8"))))
        np.minimum(sig, (a * h + b) & m32, out=sig)   # perkalian uint64 boleh meluap: mod 2³² tetap benar
    return sig.astype(np.uint32)


def jaccard_estimate(sig_a, sig_b) -> float:
    """Penduga MinHash: fraksi posisi tanda tangan yang sama (tak bias untuk Jaccard)."""
    sa, sb = np.asarray(sig_a), np.asarray(sig_b)
    if sa.shape != sb.shape:
        raise ValueError("panjang tanda tangan berbeda")
    return float(np.mean(sa == sb))


# ---------------------------------------------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------------------------------------------
def _main() -> None:
    ap = argparse.ArgumentParser(description="Bahasa Mini → shard biner + manifest (M15)")
    ap.add_argument("--out", default="data/bahasa_mini_shards")
    ap.add_argument("--shard_tokens", type=int, default=50_000)
    ap.add_argument("--n_train", type=int, default=20_000)
    ap.add_argument("--n_val", type=int, default=2_000)
    a = ap.parse_args()
    t0 = time.perf_counter()
    man = prepare_bahasa_mini(a.out, a.n_train, 1, a.n_val, 2, a.shard_tokens)
    dt = time.perf_counter() - t0
    for split, info in man["splits"].items():
        print(split, info["n_tokens"], [(s["file"], s["n_tokens"], s["n_bytes"], s["sha256"][:16]) for s in info["shards"]])
    stream = read_split(a.out, "train")
    print("dtype", man["dtype"], "| vocab", man["vocab_size"], "| eos", man["eos_id"], "| vocab_sha256", man["vocab_sha256"][:16])
    print("aliran train:", stream.nbytes, "byte | sha256", sha256_bytes(stream.tobytes()))
    print("verify:", verify(a.out) or "OK", f"| waktu {dt:.2f} s")


if __name__ == "__main__":
    _main()
