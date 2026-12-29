r"""BPE byte-level gaya GPT-2 dari nol, dicocokkan dengan library `tokenizers` 0.23.3.  [dijalankan]

Bukan training neural: hanya menghitung pasangan dan menggabungkan. Selesai < 2 detik di CPU.

Pemakaian (dari root proyek atau folder modul):
  .work/venv/Scripts/python.exe -I modules/m06-tokenisasi/code/bpe_dari_nol.py
  .work/venv/Scripts/python.exe -I modules/m06-tokenisasi/code/bpe_dari_nol.py --korpus bahasa-mini --merges 120
  .work/venv/Scripts/python.exe -I modules/m06-tokenisasi/code/bpe_dari_nol.py --korpus teks.txt --merges 50 --encode " kata"

Skema ID sama dengan `tokenizers`/GPT-2: ID 0–255 = 256 karakter bytes_to_unicode diurutkan menurut code point
('!' = 0, 'a' = 64, 'k' = 74, 'Ġ' = 220), token hasil merge mendapat ID 256, 257, … sesuai urutan lahir.
Aturan seri BpeTrainer: hitungan terbesar; bila seri, pasangan (ID kiri, ID kanan) terkecil.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

import regex as re

GPT2_PAT = r"""'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
KORPUS_MINI = ("ibu membacakan cerita. ayah memainkan musik. kakak meminjamkan bukunya. adik memasukkan mainannya. "
               "cerita itu dibacakan. musik itu dimainkan. bukunya dipinjamkan. mainannya dimasukkan. "
               "bacaan itu menyenangkan. permainannya menyenangkan.")


def bytes_to_unicode() -> dict[int, str]:
    """188 byte 'terlihat' dipetakan ke dirinya, 68 byte lain ke U+0100 + n (spasi → 'Ġ', newline → 'Ċ')."""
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
U2B = {v: k for k, v in B2U.items()}


def pretokenize(text: str) -> list[str]:
    """Regex GPT-2 lalu pemetaan byte → karakter: ' membacakan' → 'Ġmembacakan'."""
    return ["".join(B2U[b] for b in piece.encode("utf-8")) for piece in re.findall(GPT2_PAT, text)]


def train(text: str, num_merges: int, show: int = 0):
    """Kembalikan (merges, tid, jejak). show = jumlah baris tabel pasangan yang dicetak per langkah."""
    alphabet = sorted(B2U.values(), key=ord)                  # ID 0..255 menurut code point
    tid = {c: i for i, c in enumerate(alphabet)}
    words = Counter(tuple(w) for w in pretokenize(text))      # kata (tuple simbol) → frekuensi
    n_bytes = sum(len(w) * c for w, c in words.items())
    merges, jejak = [], []
    for step in range(1, num_merges + 1):
        pairs: Counter = Counter()
        for w, c in words.items():
            for a, b in zip(w, w[1:]):
                pairs[(a, b)] += c
        if not pairs:
            print(f"berhenti: tidak ada pasangan tersisa sesudah {step - 1} merge")
            break
        ranked = sorted(pairs.items(), key=lambda kv: (-kv[1], tid[kv[0][0]], tid[kv[0][1]]))   # aturan seri HF
        (a, b), cnt = ranked[0]
        seri = sum(1 for _, k in ranked if k == cnt)
        if show:
            print("   pasangan teratas: " + ", ".join(f"{x}+{y} {k}" for (x, y), k in ranked[:show]))
        tid[a + b] = len(tid)
        merges.append((a, b))
        new = {}
        for w, c in words.items():                            # ganti a b → ab, kiri ke kanan, tanpa tumpang-tindih
            out, i = [], 0
            while i < len(w):
                if i + 1 < len(w) and w[i] == a and w[i + 1] == b:
                    out.append(a + b)
                    i += 2
                else:
                    out.append(w[i])
                    i += 1
            new[tuple(out)] = new.get(tuple(out), 0) + c
        words = new
        n_tok = sum(len(w) * c for w, c in words.items())
        jejak.append({"step": step, "pair": (a, b), "count": cnt, "ties": seri, "id": tid[a + b], "tokens": n_tok, "ratio": n_bytes / n_tok})
        if show or num_merges <= 20 or step % 20 == 0:
            print(f"merge {step}: {a} + {b} -> {a + b!r} ({cnt})  seri {seri}  ID {tid[a + b]}  token {n_tok}  byte/token {n_bytes / n_tok:.4f}")
    return merges, tid, jejak


def encode(text: str, merges, tid) -> list[int]:
    """Per potongan pra-token: gabung berulang pasangan dengan peringkat merge terendah (semua kemunculannya)."""
    rank = {p: i for i, p in enumerate(merges)}
    ids: list[int] = []
    for w in pretokenize(text):
        sym = list(w)
        while len(sym) > 1:
            r = min((rank.get((sym[i], sym[i + 1]), 1 << 30) for i in range(len(sym) - 1)))
            if r == 1 << 30:
                break
            a, b = merges[r]
            out, i = [], 0
            while i < len(sym):
                if i + 1 < len(sym) and sym[i] == a and sym[i + 1] == b:
                    out.append(a + b)
                    i += 2
                else:
                    out.append(sym[i])
                    i += 1
            sym = out
        ids += [tid[s] for s in sym]
    return ids


def decode(ids: list[int], tid) -> str:
    inv = {i: s for s, i in tid.items()}
    return bytes(U2B[c] for c in "".join(inv[i] for i in ids)).decode("utf-8", errors="replace")


def latih_tokenizers(text: str, num_merges: int):
    """Pembanding: BpeTrainer tokenizers 0.23.3 dengan konfigurasi byte-level GPT-2 tanpa special token."""
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=True)
    tok.decoder = decoders.ByteLevel()
    tok.train_from_iterator([text], trainer=trainers.BpeTrainer(
        vocab_size=256 + num_merges, min_frequency=0, show_progress=False,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), special_tokens=[]))
    m = json.loads(tok.to_str())["model"]["merges"]
    return tok, [tuple(x.split(" ")) if isinstance(x, str) else tuple(x) for x in m]


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description="BPE byte-level dari nol vs tokenizers 0.23.3")
    ap.add_argument("--korpus", default="mini", help="mini | bahasa-mini | <berkas.txt>")
    ap.add_argument("--merges", type=int, default=10)
    ap.add_argument("--encode", default=" dimainkannya")
    ap.add_argument("--tabel", type=int, default=0, help="cetak N pasangan teratas di setiap langkah")
    a = ap.parse_args()
    if a.korpus == "mini":
        text = KORPUS_MINI
    elif a.korpus == "bahasa-mini":
        sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "project"))
        from llm_mini.bahasa_mini import corpus
        text = " ".join(" ".join(s) for s in corpus(300, seed=1))
    else:
        text = Path(a.korpus).read_text(encoding="utf-8")
    print(f"korpus: {len(text.encode('utf-8'))} byte, {len(re.findall(GPT2_PAT, text))} pra-token, "
          f"{len(set(pretokenize(text)))} pra-token unik")
    t0 = time.time()
    merges, tid, jejak = train(text, a.merges, show=a.tabel)
    t1 = time.time()
    if jejak:
        print(f"rasio akhir {jejak[-1]['ratio']:.4f} byte/token · vocab {len(tid)} · {t1 - t0:.3f} s")
    ids = encode(a.encode, merges, tid)
    inv = {i: s for s, i in tid.items()}
    print(f"encode {a.encode!r} -> {ids}  {[inv[i] for i in ids]}")
    print(f"decode -> {decode(ids, tid)!r}")
    hf, hf_merges = latih_tokenizers(text, a.merges)
    sama = hf_merges == merges and hf.encode(a.encode).ids == ids
    print(f"cocok dengan tokenizers: {sama}  (merge {len(hf_merges)}, ID {hf.encode(a.encode).ids})")
    return 0 if sama else 1


if __name__ == "__main__":
    raise SystemExit(main())
