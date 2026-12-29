"""uji_data.py — uji project/llm_mini/data.py (M15). [dijalankan] ±1 detik di CPU.

Memeriksa hal yang bermakna, bukan sekadar "tidak error":
  1. Bahasa Mini → 3 shard train (50.000/50.000/42.615) + 1 shard val (14.229), dtype '<u2';
  2. sha256 aliran train = train.bin M13 (5e971c97…) dan sha256 per shard = vektor uji R15;
  3. verify() kosong; satu bit dibalik → verify() menunjuk shard yang rusak;
  4. lebar ID: vocab 65.536 → 2 byte, 65.537 → 4 byte; write_shards memilih '<u4' bila ID > 65.535;
  5. minhash_signature identik bit demi bit dengan datasketch 2.x (skema 'affine32');
  6. jebakan Windows: menulis ulang shard yang masih di-memmap gagal; setelah `del` berhasil.

Jalankan dari folder modul:  ..\\..\\.work\\venv\\Scripts\\python.exe code\\uji_data.py
"""
from __future__ import annotations

import os
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]          # root kursus
sys.path.insert(0, str(ROOT / "project"))

import numpy as np                                   # noqa: E402

from llm_mini import data                            # noqa: E402
from llm_mini import prepare_mini                    # noqa: E402

R15_SHA_STREAM = "5e971c97ce8247d871d6356af938318a6e0baaaff6b8a0433740f8f91de26ba8"
R15_SHA_SHARD = ["c62786c08ec19956ac34d203cd09b2aa610b9775ac266ca9a909ae574eac691b",
                 "cedeec10744c1175ad7ba7cae4c5057b5f817b8f398066735d107847b0283e24",
                 "0eebcfd960415b2d500b18c8265de6617e4df1c831f7ec52c32fc6bfcf8b57cd"]
R15_SHA_VAL = "c9cce9595c699d830c103e6b55f8309e2378a54d19e6e98e5458880b39cda2da"
DOCS = {"D1": "budi membeli buku baru di pasar lalu dia membaca buku itu di rumah",
        "D2": "budi membeli buku baru di pasar lalu dia membaca buku itu di taman",
        "D3": "sari membeli buku baru di pasar lalu dia membaca buku itu di rumah",
        "D4": "kucing hitam itu mengejar bola merah di taman sekolah"}

hasil: list[tuple[str, bool, str]] = []


def cek(nama: str, ok: bool, info: str = "") -> None:
    hasil.append((nama, bool(ok), info))
    print(f"[{'OK ' if ok else 'GAGAL'}] {nama}" + (f"  ({info})" if info else ""))


def main() -> int:
    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory() as tmp:
        out = os.path.join(tmp, "shards")
        man = data.prepare_bahasa_mini(out)
        tr, va = man["splits"]["train"], man["splits"]["val"]
        cek("train 142.615 token dalam 3 shard", tr["n_tokens"] == 142_615 and [s["n_tokens"] for s in tr["shards"]] == [50_000, 50_000, 42_615],
            f"{tr['n_tokens']} token, shard {[s['n_tokens'] for s in tr['shards']]}")
        cek("val 14.229 token", va["n_tokens"] == 14_229, str(va["n_tokens"]))
        cek("dtype '<u2' untuk vocab 88", man["dtype"] == "<u2" and man["vocab_size"] == 88, f"{man['dtype']}, vocab {man['vocab_size']}")
        cek("ukuran berkas = n_tokens × 2", all(s["n_bytes"] == 2 * s["n_tokens"] for s in tr["shards"]), str([s["n_bytes"] for s in tr["shards"]]))
        cek("sha256 per shard = vektor uji R15", [s["sha256"] for s in tr["shards"]] == R15_SHA_SHARD and va["shards"][0]["sha256"] == R15_SHA_VAL)
        stream = data.read_split(out, "train")
        sha = data.sha256_bytes(stream.tobytes())
        cek("sha256 aliran train = train.bin M13 (R15)", sha == R15_SHA_STREAM, sha[:16] + "…")
        m13 = prepare_mini.prepare(os.path.join(tmp, "m13"))
        cek("gabungan shard identik byte demi byte dengan prepare_mini (M13)", m13["sha256_train"] == sha)
        cek("10 ID pertama [4, 55, 22, 2, 75, 58, 22, 69, 2, 1]", stream[:10].tolist() == [4, 55, 22, 2, 75, 58, 22, 69, 2, 1], str(stream[:10].tolist()))
        cek("verify() kosong", data.verify(out) == [])

        # satu bit dibalik → sha256 berubah
        p1 = os.path.join(out, "train_00001.bin")
        raw = bytearray(Path(p1).read_bytes()); raw[1234] ^= 0x01; Path(p1).write_bytes(bytes(raw))
        rusak = data.verify(out)
        cek("verify() menangkap 1 bit yang dibalik", rusak == ["train_00001.bin: sha256 berbeda"], str(rusak))
        raw[1234] ^= 0x01; Path(p1).write_bytes(bytes(raw))

        # jebakan Windows: memmap terbuka mengunci berkas
        mms = data.load_split(out, "train")
        try:
            data.prepare_bahasa_mini(out)                         # menulis ulang dengan open(..., "wb")
            terkunci = False
        except OSError as e:
            terkunci = True; pesan = f"{type(e).__name__}: [Errno {e.errno}] {e.strerror}"
        if sys.platform == "win32":
            cek("Windows: menulis ulang shard yang masih di-memmap gagal", terkunci, pesan if terkunci else "tidak terkunci")
        else:
            cek("non-Windows: berkas tidak terkunci (perilaku POSIX)", not terkunci)
        del mms
        man2 = data.prepare_bahasa_mini(out)                     # sesudah `del`, menulis ulang berhasil
        cek("sesudah del memmap: tulis ulang + verify OK", data.verify(out) == [] and man2["splits"]["train"]["n_tokens"] == 142_615)

        # lebar ID
        cek("dtype_for_vocab(65.536) = 2 byte, (65.537) = 4 byte",
            data.dtype_for_vocab(65_536).itemsize == 2 and data.dtype_for_vocab(65_537).itemsize == 4)
        m_small = data.write_shards(list(range(100)) * 3, os.path.join(tmp, "kecil"), shard_size=128)
        m_big = data.write_shards({"train": [1, 70_000, 5], "val": [65_535]}, os.path.join(tmp, "besar"), shard_size=2)
        cek("write_shards: ID ≤ 99 → '<u2', 300 token / 128 = 3 shard", m_small["dtype"] == "<u2" and len(m_small["splits"]["train"]["shards"]) == 3)
        cek("write_shards: ID 70.000 → '<u4', split train + val", m_big["dtype"] == "<u4" and set(m_big["splits"]) == {"train", "val"}
            and data.verify(os.path.join(tmp, "besar")) == [])
        try:
            data.write_split([[70_000]], os.path.join(tmp, "salah"), "x", 10, np.uint16)
            cek("ID 70.000 ke uint16 ditolak (bukan dibungkus diam-diam)", False)
        except ValueError:
            cek("ID 70.000 ke uint16 ditolak (bukan dibungkus diam-diam)", True)

    # MinHash dari nol vs datasketch
    try:
        from datasketch import MinHash
        ok = True
        for k in (128, 256):
            for d in DOCS.values():
                S = data.shingles(d, 3, "word")
                m = MinHash(num_perm=k, seed=1)
                for s in S:
                    m.update(s.encode("utf-8"))
                ok &= np.array_equal(m.hashvalues, data.minhash_signature(S, k, 1))
        s1, s2 = (data.minhash_signature(data.shingles(DOCS[x], 3, "word"), 128, 1) for x in ("D1", "D2"))
        cek("minhash_signature == datasketch MinHash (affine32, K = 128 dan 256)", ok,
            f"Ĵ(D1, D2) = {data.jaccard_estimate(s1, s2):.4f}, J = {data.jaccard(data.shingles(DOCS['D1'], 3), data.shingles(DOCS['D2'], 3)):.4f}")
    except ImportError:
        cek("datasketch tidak terpasang: paritas dilewati", True)
    print(f"\n{sum(o for _, o, _ in hasil)}/{len(hasil)} lolos · {time.perf_counter() - t0:.2f} s")
    return 0 if all(o for _, o, _ in hasil) else 1


if __name__ == "__main__":
    sys.exit(main())
