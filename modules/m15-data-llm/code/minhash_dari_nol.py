"""minhash_dari_nol.py — MinHash dan LSH dari nol, dicocokkan bit demi bit dengan datasketch (M15). [dijalankan]

Tiga skema tanda tangan:
  'affine32' : skema bawaan datasketch >= 2.0 (5 Jul 2026): SHA-1 32 bit → fmix32 → (a·h + b) mod 2³², a ganjil.
  'legacy'   : skema datasketch < 2.0: SHA-1 32 bit → ((a·h + b) mod (2⁶¹ − 1)) mod 2³²; a·h meluap uint64 dulu.
  'kursus'   : skema lab browser (lab-minhash): FNV-1a 32 bit → fmix32 → (a·h + b) mod 2³², a dan b dari mulberry32.
Tanda tangan lama (legacy) dan baru (affine32) TIDAK bisa dibandingkan: indeks LSH yang disimpan harus dibangun ulang.

Lingkungan acuan: Python 3.12.10, datasketch 2.1.0 (Python >= 3.11), numpy 2.5.5. Waktu ±1 detik.
Jalankan dari folder modul:  ..\\..\\.work\\venv\\Scripts\\python.exe code\\minhash_dari_nol.py
"""
from __future__ import annotations

import hashlib
import math
import time
from collections import defaultdict

import numpy as np

M32 = 0xFFFFFFFF
M64 = (1 << 64) - 1
MERSENNE = (1 << 61) - 1

DOCS = {
    "D1": "budi membeli buku baru di pasar lalu dia membaca buku itu di rumah",
    "D2": "budi membeli buku baru di pasar lalu dia membaca buku itu di taman",
    "D3": "sari membeli buku baru di pasar lalu dia membaca buku itu di rumah",
    "D4": "kucing hitam itu mengejar bola merah di taman sekolah",
}
PAIRS = [("D1", "D2"), ("D1", "D3"), ("D2", "D3"), ("D1", "D4"), ("D2", "D4")]


# ------------------------------------------------------------------ shingle dan Jaccard
def shingles(text: str, k: int = 3, mode: str = "word") -> set[str]:
    """n-gram k kata (mode 'word') atau k karakter (mode 'char'); huruf kecil, spasi dirapikan."""
    t = " ".join(text.lower().split())
    if mode == "char":
        return {t[i:i + k] for i in range(len(t) - k + 1)}
    w = t.split()
    return {" ".join(w[i:i + k]) for i in range(len(w) - k + 1)}


def jaccard(a: set, b: set) -> float:
    return len(a & b) / len(a | b) if (a | b) else 1.0


# ------------------------------------------------------------------ hash dasar
def sha1_hash32(b: bytes) -> int:
    """= datasketch.hashfunc.sha1_hash32: 4 byte pertama SHA-1, little-endian."""
    return int.from_bytes(hashlib.sha1(b).digest()[:4], "little")


def fmix32(h: int) -> int:
    """Finalizer MurmurHash3 (bijeksi 32 bit)."""
    h ^= h >> 16; h = (h * 0x85EBCA6B) & M32
    h ^= h >> 13; h = (h * 0xC2B2AE35) & M32
    return h ^ (h >> 16)


def fnv1a32(s: str) -> int:
    """FNV-1a 32 bit atas byte UTF-8 (skema kursus; mudah ditulis ulang di JavaScript dengan Math.imul)."""
    h = 0x811C9DC5
    for byte in s.encode("utf-8"):
        h ^= byte
        h = (h * 0x01000193) & M32
    return h


def mulberry32_u32(seed: int):
    """mulberry32 versi uint32 (sebelum dibagi 2³²); identik dengan TXT.rng / project/llm_mini/rng.py."""
    s = (seed & M32) or 0x9E3779B9
    while True:
        s = (s + 0x6D2B79F5) & M32
        t = ((s ^ (s >> 15)) * (1 | s)) & M32
        t = ((t + (((t ^ (t >> 7)) * (61 | t)) & M32)) & M32) ^ t
        yield (t ^ (t >> 14)) & M32


# ------------------------------------------------------------------ parameter permutasi
def perms_affine32(K: int, seed: int = 1):
    g = np.random.RandomState(seed)
    a = g.randint(0, 1 << 31, K, dtype=np.uint32) * np.uint32(2) + np.uint32(1)   # a ganjil → bijeksi mod 2³²
    b = g.randint(0, 1 << 32, K, dtype=np.uint32)
    return [int(x) for x in a], [int(x) for x in b]


def perms_legacy(K: int, seed: int = 1):
    g = np.random.RandomState(seed)
    ab = [(int(g.randint(1, MERSENNE, dtype=np.uint64)), int(g.randint(0, MERSENNE, dtype=np.uint64))) for _ in range(K)]
    return [x for x, _ in ab], [y for _, y in ab]


def perms_kursus(K: int, seed: int = 1948):
    g = mulberry32_u32(seed)
    A, B = [], []
    for _ in range(K):                 # urutan a0, b0, a1, b1, … (sama dengan labs.js)
        A.append(next(g) | 1)
        B.append(next(g))
    return A, B


def signature_affine32(sh: set[str], K: int = 128, seed: int = 1) -> list[int]:
    A, B = perms_affine32(K, seed)
    sig = [M32] * K                                      # himpunan kosong → semua 2³² − 1
    for s in sh:
        h = fmix32(sha1_hash32(s.encode("utf-8")))
        for k in range(K):
            v = (A[k] * h + B[k]) & M32                  # (a·h + b) mod 2³²
            if v < sig[k]:
                sig[k] = v
    return sig


def signature_legacy(sh: set[str], K: int = 128, seed: int = 1) -> list[int]:
    A, B = perms_legacy(K, seed)
    sig = [M32] * K
    for s in sh:
        h = sha1_hash32(s.encode("utf-8"))
        for k in range(K):
            v = (((A[k] * h + B[k]) & M64) % MERSENNE) & M32   # a·h meluap uint64 dulu, persis numpy
            if v < sig[k]:
                sig[k] = v
    return sig


def signature_kursus(sh: set[str], K: int = 128, seed: int = 1948) -> list[int]:
    A, B = perms_kursus(K, seed)
    sig = [M32] * K
    for s in sh:
        h = fmix32(fnv1a32(s))
        for k in range(K):
            v = (A[k] * h + B[k]) & M32
            if v < sig[k]:
                sig[k] = v
    return sig


def signature(sh: set[str], K: int = 128, seed: int = 1, scheme: str = "affine32") -> list[int]:
    fn = {"affine32": signature_affine32, "legacy": signature_legacy, "kursus": signature_kursus}[scheme]
    return fn(sh, K, seed)


def jaccard_est(s1, s2) -> float:
    return sum(x == y for x, y in zip(s1, s2)) / len(s1)


# ------------------------------------------------------------------ LSH
def lsh_candidates(sigs: dict, b: int, r: int) -> set[tuple]:
    """sigs: id → tanda tangan (panjang ≥ b·r). Pasangan kandidat = berbagi ember di ≥ 1 pita."""
    cand = set()
    for band in range(b):
        table = defaultdict(list)
        for doc, s in sigs.items():
            table[tuple(s[band * r:(band + 1) * r])].append(doc)
        for docs in table.values():
            for i in range(len(docs)):
                for j in range(i + 1, len(docs)):
                    cand.add(tuple(sorted((docs[i], docs[j]))))
    return cand


def bands_equal(s1, s2, b: int, r: int) -> int:
    return sum(s1[i * r:(i + 1) * r] == s2[i * r:(i + 1) * r] for i in range(b))


def s_curve(s: float, b: int, r: int) -> float:
    return 1 - (1 - s ** r) ** b


def main() -> None:
    t0 = time.perf_counter()
    SH = {k: shingles(v, 3, "word") for k, v in DOCS.items()}
    SC = {k: shingles(v, 5, "char") for k, v in DOCS.items()}
    print("1) Shingle: kata-3", {k: len(v) for k, v in SH.items()}, "| karakter-5", {k: len(v) for k, v in SC.items()})
    print("   Jaccard eksak (kata-3 | karakter-5):")
    for a, b in PAIRS:
        print(f"   {a}-{b}: {len(SH[a] & SH[b])}/{len(SH[a] | SH[b])} = {jaccard(SH[a], SH[b]):.4f}"
              f" | {len(SC[a] & SC[b])}/{len(SC[a] | SC[b])} = {jaccard(SC[a], SC[b]):.4f}")

    from datasketch import MinHash, MinHashLSH
    import datasketch
    from importlib.metadata import version

    def ds(sh, K, scheme=None):
        m = MinHash(num_perm=K, seed=1) if scheme is None else MinHash(num_perm=K, seed=1, scheme=scheme)
        for s in sh:
            m.update(s.encode("utf-8"))
        return m

    print(f"\n2) Paritas dengan datasketch {version('datasketch')} (skema bawaan: {ds(SH['D1'], 8).scheme})")
    for scheme in ("affine32", "legacy"):
        ok = all([int(x) for x in ds(SH[k], 128, None if scheme == "affine32" else "legacy").hashvalues]
                 == signature(SH[k], 128, 1, scheme) for k in SH)
        print(f"   dari-nol == datasketch ({scheme}, K = 128, 4 dokumen): {ok}")
    try:
        ds(SH["D1"], 128).jaccard(ds(SH["D1"], 128, "legacy"))
    except ValueError as e:
        print("   affine32 vs legacy →", type(e).__name__ + ":", e)
    print("   sha1_hash32('budi membeli buku') =", sha1_hash32(b"budi membeli buku"),
          "→ fmix32 =", fmix32(sha1_hash32(b"budi membeli buku")))

    print("\n3) Estimasi datasketch (affine32, seed 1), kata-3:")
    for K in (16, 32, 64, 128, 256):
        print(f"   K = {K:3d}: " + " | ".join(f"{a}-{b} {ds(SH[a], K).jaccard(ds(SH[b], K)):.4f}" for a, b in PAIRS[:3]))

    print("\n4) Skema kursus (FNV-1a + fmix32 + mulberry32 seed 1948) = lab-minhash:")
    print("   fnv1a32('') =", fnv1a32(""), "| fnv1a32('a') =", fnv1a32("a"), "| fnv1a32('budi membeli buku') =",
          fnv1a32("budi membeli buku"), "→ fmix32 =", fmix32(fnv1a32("budi membeli buku")))
    A, B = perms_kursus(4)
    print("   A[0..3] =", A, "| B[0..3] =", B)
    s8 = {k: signature(SH[k], 8, 1948, "kursus") for k in ("D1", "D2", "D3")}
    for k, v in s8.items():
        print(f"   tanda tangan {k}, K = 8: {v}")
    print("   posisi sama K = 8: D1-D2", sum(x == y for x, y in zip(s8["D1"], s8["D2"])), "| D1-D3",
          sum(x == y for x, y in zip(s8["D1"], s8["D3"])))
    s256 = {k: signature(SH[k], 256, 1948, "kursus") for k in SH}
    pref = all(signature(SH[k], 16, 1948, "kursus") == s256[k][:16] for k in SH)
    print("   tanda tangan K kecil = awalan tanda tangan K = 256:", pref)
    for K in (16, 32, 64, 128, 256):
        print(f"   K = {K:3d}: " + " | ".join(f"{a}-{b} {jaccard_est(s256[a][:K], s256[b][:K]):.4f}" for a, b in PAIRS))
    for b, r in ((16, 8), (32, 4), (8, 16)):
        print(f"   pita cocok b = {b}, r = {r}: " + "; ".join(f"{a}-{c} {bands_equal(s256[a], s256[c], b, r)}" for a, c in PAIRS)
              + f" → kandidat {sorted(lsh_candidates({k: v[:b * r] for k, v in s256.items()}, b, r))}")

    print("\n5) datasketch MinHashLSH: (b, r) dari threshold (bobot galat 0,5/0,5), K = 128")
    for t in (0.5, 0.7, 0.8, 0.9):
        lsh = MinHashLSH(threshold=t, num_perm=128)
        for k in SH:
            lsh.insert(k, ds(SH[k], 128))
        print(f"   threshold {t}: (b, r) = ({lsh.b}, {lsh.r}) | query D1 → {sorted(lsh.query(ds(SH['D1'], 128)))}"
              f" | P(10/12) = {s_curve(10 / 12, lsh.b, lsh.r):.4f}")

    print("\n6) Kurva S P(s) = 1 − (1 − s^r)^b dan ambang ≈ (1/b)^(1/r):")
    for b, r, nama in ((20, 5, "contoh"), (16, 8, "kursus"), (9, 13, "t = 0,8"), (14, 8, "FineWeb"), (450, 20, "RefinedWeb")):
        print(f"   {nama:10s} b = {b:3d}, r = {r:2d}: ambang {(1 / b) ** (1 / r):.4f} | "
              + " ".join(f"P({s:.2f}) = {s_curve(s, b, r):.4f}" for s in (0.5, 0.6, 0.7, 0.75, 0.8, 0.9)))
    print(f"   RefinedWeb dibaca harfiah 20 pita × 450 baris: P(0,8) = {s_curve(0.8, 20, 450):.2e}")

    J = 10 / 12
    print("\n7) Simpangan baku penduga √(J(1−J)/K), J = 10/12:", ", ".join(f"K = {K}: {math.sqrt(J * (1 - J) / K):.4f}" for K in (16, 64, 128, 256)))
    n = 1_000_000_000
    print(f"   1 miliar dokumen: {n * (n - 1) // 2:.3e} pasangan brute force; LSH 16 × 8: 16 lookup per dokumen")
    print(f"\nwaktu {time.perf_counter() - t0:.2f} s")


if __name__ == "__main__":
    main()
