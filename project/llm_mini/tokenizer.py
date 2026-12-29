r"""Tokenizer BPE byte-level gaya GPT-2 untuk llm_mini.

Pemilik: M06 Tokenisasi · rancangan: research/R06-tokenisasi.md §11.3 · halaman: modules/m06-tokenisasi/index.html#s-bpe
Tingkat verifikasi: [dijalankan] + uji modules/m06-tokenisasi/code/test_tokenizer.py (pytest atau `python test_tokenizer.py`).
Dependensi inti: hanya `regex` (modul `re` bawaan tidak mendukung kelas Unicode \p{L} dan \p{N}).

Training tokenizer = hitungan pasangan (non-neural), jadi boleh dijalankan sungguhan.

Skema ID (beda dengan library `tokenizers`, sengaja):
  * ID 0–255 = nilai byte (b"A" → 65, spasi → 32), seperti minbpe. Encode/decode jadi sederhana.
  * Merge ke-i (urut peringkat) melahirkan token ID 256 + i.
  * Special token mendapat ID sesudah semua merge: 256 + jumlah_merge, 256 + jumlah_merge + 1, …
  * `from_gpt2()` memakai urutan byte GPT-2 (ID 0–255 = karakter `bytes_to_unicode` urut code point, spasi = 220),
    sehingga ID-nya identik dengan GPT-2 / tiktoken r50k_base.

Aturan seri (wajib sama dengan `tokenizers` 0.23.3 `BpeTrainer`, R06 §2.3):
  pasangan dengan hitungan terbesar; bila seri, pasangan (kunci kiri, kunci kanan) terkecil, dengan kunci = ID token
  menurut `tokenizers` (byte diurutkan menurut code point karakter `bytes_to_unicode`; token gabungan 256 + i).
  Karena itu daftar merge (dalam bentuk byte) identik dengan library walau ID byte di sini memakai nilai byte.
Penggantian pasangan: kiri ke kanan tanpa tumpang-tindih ("aaaa" dengan merge a+a → "aa aa").

Contoh:
    >>> tok = Tokenizer()
    >>> tok.train("ibu membacakan cerita. ayah memainkan musik.", vocab_size=256 + 3)
    >>> tok.decode(tok.encode("ibu membacakan")) == "ibu membacakan"
    True
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import regex as re

GPT2_PATTERN = r"""'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""

# Regex o200k_base (tiktoken 0.14.0) — boleh dipilih lewat Tokenizer(pattern=O200K_PATTERN).
O200K_PATTERN = "|".join([
    r"""[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?""",
    r"""[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?""",
    r"""\p{N}{1,3}""", r""" ?[^\s\p{L}\p{N}]+[\r\n/]*""", r"""\s*[\r\n]+""", r"""\s+(?!\S)""", r"""\s+""",
])


def bytes_to_unicode() -> dict[int, str]:
    """Pemetaan byte → karakter 'terlihat' GPT-2 (spasi → 'Ġ' U+0120, newline → 'Ċ' U+010A)."""
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, map(chr, cs)))


B2U = bytes_to_unicode()
U2B = {c: b for b, c in B2U.items()}
# ID byte menurut `tokenizers`/GPT-2: 256 karakter B2U diurutkan menurut code point ('!' = 0, 'Ġ' = 220).
HF_BYTE_ID = [0] * 256
for _i, _c in enumerate(sorted(B2U.values(), key=ord)):
    HF_BYTE_ID[U2B[_c]] = _i


class Tokenizer:
    """BPE byte-level. merges[i] = (id_kiri, id_kanan) → ID baru 256 + i; special_tokens: nama → ID."""

    def __init__(self, pattern: str = GPT2_PATTERN):
        self.pattern = pattern
        self.merges: list[tuple[int, int]] = []
        self.special_tokens: dict[str, int] = {}
        self.byte_ids: list[int] = list(range(256))   # byte → ID dasar (default: ID = nilai byte)
        self._rebuild()

    # ------------------------------------------------------------------ bagian dalam
    def _rebuild(self) -> None:
        """Bangun ulang tabel turunan: byte per ID, peringkat merge, regex, cache."""
        self._re = re.compile(self.pattern)
        self._byte_of = {i: b for b, i in enumerate(self.byte_ids)}           # ID dasar → nilai byte
        self.vocab: dict[int, bytes] = {i: bytes([b]) for i, b in self._byte_of.items()}
        for k, (a, b) in enumerate(self.merges):
            self.vocab[256 + k] = self.vocab[a] + self.vocab[b]
        self._rank = {pair: k for k, pair in enumerate(self.merges)}
        self._inv_special = {i: s for s, i in self.special_tokens.items()}
        self._cache: dict[bytes, list[int]] = {}

    def _key(self, t: int) -> int:
        """Kunci aturan seri: ID token menurut `tokenizers` (byte urut code point B2U; token gabungan = ID-nya)."""
        return HF_BYTE_ID[self._byte_of[t]] if t < 256 else t

    def _encode_chunk(self, chunk: bytes) -> list[int]:
        """Satu potongan pra-token: gabung berulang pasangan bersebelahan dengan peringkat merge terendah."""
        if chunk in self._cache:
            return self._cache[chunk]
        ids = [self.byte_ids[b] for b in chunk]
        while len(ids) > 1:
            best = min(((self._rank.get(p, 1 << 62), i) for i, p in enumerate(zip(ids, ids[1:]))))[0]
            if best == 1 << 62:
                break
            a, b = self.merges[best]
            new, out, i = 256 + best, [], 0
            while i < len(ids):                       # ganti semua kemunculan, kiri ke kanan
                if i + 1 < len(ids) and ids[i] == a and ids[i + 1] == b:
                    out.append(new)
                    i += 2
                else:
                    out.append(ids[i])
                    i += 1
            ids = out
        if len(self._cache) < 100_000:
            self._cache[chunk] = ids
        return ids

    def _encode_ordinary(self, text: str) -> list[int]:
        out: list[int] = []
        for piece in self._re.findall(text):
            out.extend(self._encode_chunk(piece.encode("utf-8")))
        return out

    # ------------------------------------------------------------------ API publik
    def train(self, text: str, vocab_size: int, special_tokens: tuple[str, ...] = (), verbose: bool = False) -> None:
        """Latih merge dari nol pada `text`. vocab_size = 256 + jumlah merge + jumlah special token.

        Berhenti lebih awal (seperti `tokenizers`) bila tidak ada pasangan tersisa.
        """
        n_merges = vocab_size - 256 - len(special_tokens)
        if n_merges < 0:
            raise ValueError(f"vocab_size minimal {256 + len(special_tokens)} (256 byte + special token)")
        self.merges = []
        self._rebuild()
        words = Counter(tuple(self.byte_ids[b] for b in piece.encode("utf-8")) for piece in self._re.findall(text))
        segs = [list(w) for w in words]
        freq = list(words.values())
        for k in range(n_merges):
            counts: Counter = Counter()
            for s, f in zip(segs, freq):
                for p in zip(s, s[1:]):
                    counts[p] += f
            if not counts:
                if verbose:
                    print(f"berhenti: tidak ada pasangan tersisa sesudah {k} merge")
                break
            top = max(counts.values())
            a, b = min((p for p, c in counts.items() if c == top), key=lambda p: (self._key(p[0]), self._key(p[1])))
            new = 256 + k
            self.merges.append((a, b))
            self.vocab[new] = self.vocab[a] + self.vocab[b]
            for j, s in enumerate(segs):
                if len(s) < 2:
                    continue
                out, i = [], 0
                while i < len(s):
                    if i + 1 < len(s) and s[i] == a and s[i + 1] == b:
                        out.append(new)
                        i += 2
                    else:
                        out.append(s[i])
                        i += 1
                segs[j] = out
            if verbose:
                print(f"merge {k + 1}: {self.vocab[a]!r} + {self.vocab[b]!r} -> {self.vocab[new]!r} ({top})")
        base = 256 + len(self.merges)
        self.special_tokens = {s: base + i for i, s in enumerate(special_tokens)}
        self._rebuild()

    def encode(self, text: str, allowed_special: str | set[str] = "none") -> list[int]:
        """Teks → daftar ID.

        allowed_special: "none" = special token di teks diperlakukan sebagai teks biasa (setara tiktoken encode_ordinary);
        "all" = semua special token dikenali; set = hanya yang disebut; "none_raise" = ValueError bila teks memuat
        special token (perilaku bawaan tiktoken — berguna untuk teks pengguna, lihat M06 s-special-token).
        """
        if allowed_special == "none" or not self.special_tokens:
            return self._encode_ordinary(text)
        if allowed_special == "none_raise":
            hit = [s for s in self.special_tokens if s in text]
            if hit:
                raise ValueError(f"teks memuat special token yang tidak diizinkan: {hit[0]!r}")
            return self._encode_ordinary(text)
        allowed = set(self.special_tokens) if allowed_special == "all" else set(allowed_special)
        unknown = allowed - set(self.special_tokens)
        if unknown:
            raise ValueError(f"special token tidak dikenal: {sorted(unknown)}")
        if not allowed:
            return self._encode_ordinary(text)
        pat = "(" + "|".join(re.escape(s) for s in sorted(allowed, key=len, reverse=True)) + ")"
        out: list[int] = []
        for part in re.split(pat, text):
            if part in allowed:
                out.append(self.special_tokens[part])
            elif part:
                out.extend(self._encode_ordinary(part))
        return out

    def decode(self, ids: list[int]) -> str:
        """Potongan UTF-8 tak lengkap didekode dengan errors="replace"."""
        parts = []
        for i in ids:
            if i in self.vocab:
                parts.append(self.vocab[i])
            elif i in self._inv_special:
                parts.append(self._inv_special[i].encode("utf-8"))
            else:
                raise ValueError(f"ID {i} di luar vocabulary (ukuran {len(self)})")
        return b"".join(parts).decode("utf-8", errors="replace")

    def __len__(self) -> int:
        return 256 + len(self.merges) + len(self.special_tokens)

    def save(self, path: str) -> None:
        """JSON: {"version": 1, "pattern", "merges", "special_tokens"} (+ "byte_order": "byte" | "gpt2")."""
        order = "byte" if self.byte_ids == list(range(256)) else "gpt2"
        data = {"version": 1, "pattern": self.pattern, "merges": [list(m) for m in self.merges],
                "special_tokens": self.special_tokens, "byte_order": order}
        Path(path).write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, path: str) -> "Tokenizer":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if data.get("version") != 1:
            raise ValueError(f"versi berkas tokenizer tidak dikenal: {data.get('version')}")
        tok = cls(data["pattern"])
        if data.get("byte_order", "byte") == "gpt2":
            tok.byte_ids = list(HF_BYTE_ID)
        tok.merges = [tuple(m) for m in data["merges"]]
        tok.special_tokens = {s: int(i) for s, i in data["special_tokens"].items()}
        tok._rebuild()
        return tok

    @classmethod
    def from_gpt2(cls, vocab_json: str, merges_txt: str) -> "Tokenizer":
        """Opsional: memuat vocabulary GPT-2 (dipakai M13 saat memuat bobot GPT-2). ID identik dengan tiktoken r50k_base."""
        vocab = json.loads(Path(vocab_json).read_text(encoding="utf-8"))
        lines = Path(merges_txt).read_text(encoding="utf-8").split("\n")
        tok = cls(GPT2_PATTERN)
        tok.byte_ids = [vocab[B2U[b]] for b in range(256)]
        merges = []
        for k, line in enumerate(ln for ln in lines if ln and not ln.startswith("#version")):
            a, b = line.split(" ")
            if vocab[a + b] != 256 + k:
                raise ValueError(f"merges.txt tidak cocok dengan vocab.json pada baris {k}: {line!r}")
            merges.append((vocab[a], vocab[b]))
        tok.merges = merges
        tok.special_tokens = {s: i for s, i in vocab.items() if i >= 256 + len(merges)}
        tok._rebuild()
        return tok
