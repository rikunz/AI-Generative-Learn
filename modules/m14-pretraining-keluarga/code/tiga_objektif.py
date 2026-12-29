"""Tiga objektif pretraining pada satu kalimat: causal LM, masked LM (aturan BERT 80/10/10), span corruption T5.

[dijalankan] Tanpa torch, tanpa unduhan. RNG mulberry32 dari project/llm_mini/rng.py, jadi setiap keputusan acak
identik dengan lab `lab-tiga-objektif` (JavaScript, TXT.rng). Algoritma mengikuti dua kode acuan:
  - masked LM : create_pretraining_data.py (github.com/google-research/bert): jumlah target PASTI round(0,15 T)
  - span T5   : random_spans_noise_mask di t5/data/preprocessors.py (text-to-text-transfer-transformer), random_roll=False
Pembulatan kursus: floor(x + 0,5) dalam float64. Python 3 `round(4.5)` = 4 (ke genap), jadi untuk T = 30 kode asli
BERT memilih 4 posisi sedangkan rumus di sini memilih 5. Aturan ini ditulis eksplisit agar Python dan JS sama.

Pemakaian (dari folder modul, venv kursus):
    python code/tiga_objektif.py                               # vektor uji, tabel target, matriks visibilitas
    python code/tiga_objektif.py "Kucing hitam itu tidur ." --seed 42 [--p 0.15] [--d 0.15] [--m 3]
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]          # code → m14 → modules → root proyek
sys.path.insert(0, str(ROOT / "project"))
from llm_mini.rng import Rng                        # noqa: E402  (mulberry32, sama dengan TXT.rng di browser)

# 24 kata pengganti "acak" (aturan 10 % BERT memakai seluruh vocab; di sini vocab mainan agar terbaca)
VOCAB = ["rumah", "buku", "air", "jalan", "merah", "besar", "makan", "tidur", "pohon", "kota", "hujan", "kucing",
         "the", "dog", "river", "green", "small", "run", "book", "city", "rain", "table", "happy", "blue"]


def tokenize(text: str) -> list[str]:
    """Token = rangkaian huruf/angka/_ atau satu tanda baca (JS: /[\\p{L}\\p{N}_]+|[^\\s\\p{L}\\p{N}_]/gu)."""
    return re.findall(r"\w+|[^\w\s]", text)


def rnd(x: float) -> int:
    """Pembulatan setengah ke atas, sama dengan Math.floor(x + 0.5) di JavaScript."""
    return math.floor(x + 0.5)


def causal(tokens: list[str]) -> list[dict]:
    """Causal LM: setiap posisi t menjadi target dengan konteks <bos> + token sebelum t → T pasangan."""
    return [{"konteks": ["<bos>"] + tokens[:t], "target": tokens[t]} for t in range(len(tokens))]


def shuffle(arr: list, rng: Rng) -> list:
    """Fisher–Yates: i dari n−1 turun ke 1, j = rng.int(0, i). Mengubah arr di tempat."""
    for i in range(len(arr) - 1, 0, -1):
        j = rng.int(0, i)
        arr[i], arr[j] = arr[j], arr[i]
    return arr


def mlm_bert(tokens: list[str], seed: int, p: float = 0.15, max_pred: int = 20, vocab=VOCAB) -> dict:
    """Masked LM gaya kode asli BERT: jumlah target pasti, lalu 80 % [MASK] / 10 % tetap / 10 % kata acak."""
    rng, n = Rng(seed), len(tokens)
    num = min(max_pred, max(1, rnd(n * p)))
    cand = shuffle(list(range(n)), rng)              # urutan acak semua posisi
    out, dec = list(tokens), {}
    for idx in cand[:num]:                           # keputusan diambil dalam urutan acak, seperti kode BERT
        if rng.uniform() < 0.8:
            out[idx] = "[MASK]"; dec[idx] = "MASK"
        elif rng.uniform() < 0.5:                    # sisa 20 %: separuh tetap, separuh diganti
            dec[idx] = "tetap"
        else:
            w = vocab[rng.int(0, len(vocab) - 1)]
            out[idx] = w; dec[idx] = "acak:" + w
    label = [tokens[i] if i in dec else -100 for i in range(n)]   # -100 = tidak ada loss (ignore_index PyTorch)
    return {"jumlah_target": num, "keputusan": {str(k): dec[k] for k in sorted(dec)}, "masukan": out, "label": label}


def segment(num_items: int, num_segs: int, rng: Rng) -> list[int]:
    """Partisi acak num_items menjadi num_segs segmen tak kosong (setara _random_segmentation T5)."""
    marks = shuffle([1 if i < num_segs - 1 else 0 for i in range(num_items - 1)], rng)
    lens = [1]
    for m in marks:                                  # 1 = mulai segmen baru
        if m:
            lens.append(1)
        else:
            lens[-1] += 1
    return lens + [0] * (num_segs - len(lens))      # kasus tepi (span > token bersih): segmen kosong di akhir, seperti T5


def span_t5(tokens: list[str], seed: int, density: float = 0.15, mean_span: float = 3.0) -> dict:
    """Span corruption T5: span noise diganti sentinel di input; target = sentinel + isi span, diakhiri </s>."""
    rng, n = Rng(seed), len(tokens)
    if n < 2:
        return {"galat": "butuh minimal 2 token"}
    n_noise = min(max(rnd(n * density), 1), n - 1)
    n_span = max(rnd(n_noise / mean_span), 1)
    noise = segment(n_noise, n_span, rng)            # urutan pemanggilan RNG: noise dulu, lalu non-noise
    keep = segment(n - n_noise, n_span, rng)
    inp, tgt, i = [], [], 0
    for s in range(n_span):                          # berselang: non-noise, lalu noise (mulai dari non-noise)
        inp += tokens[i:i + keep[s]]; i += keep[s]
        inp.append(f"<extra_id_{s}>"); tgt.append(f"<extra_id_{s}>")
        tgt += tokens[i:i + noise[s]]; i += noise[s]
    inp.append("</s>"); tgt.append("</s>")
    return {"n_noise": n_noise, "n_span": n_span, "span_noise": noise, "span_bersih": keep,
            "masukan": inp, "target": tgt, "panjang_masukan": len(inp), "panjang_target": len(tgt)}


def counts(T: int, p: float = 0.15, max_pred: int | None = None) -> dict:
    """Jumlah target belajar per sekuens sepanjang T untuk tiap objektif (tanpa RNG: hanya jumlah)."""
    mlm = max(1, rnd(T * p)) if max_pred is None else min(max_pred, max(1, rnd(T * p)))
    nn_ = min(max(rnd(T * 0.15), 1), T - 1)
    ns = max(rnd(nn_ / 3.0), 1)
    return {"T": T, "causal": T, "mlm": mlm, "t5_noise": nn_, "t5_span": ns,
            "t5_target": nn_ + ns + 1, "t5_input": T - nn_ + ns + 1}


def visibilitas(jenis: str, T: int, S: int | None = None, P: int = 0):
    """Matriks 0/1 (baris = query, kolom = key) dan jumlah tautan. jenis: encoder | decoder | prefix | encdec."""
    if jenis == "encoder":
        M = [[1] * T for _ in range(T)]
    elif jenis == "decoder":
        M = [[1 if j <= i else 0 for j in range(T)] for i in range(T)]
    elif jenis == "prefix":
        M = [[1 if (j < P or j <= i) else 0 for j in range(T)] for i in range(T)]
    elif jenis == "encdec":
        S = T if S is None else S
        enc = [[1] * S for _ in range(S)]
        dec = [[1 if j <= i else 0 for j in range(T)] for i in range(T)]
        cross = [[1] * S for _ in range(T)]           # baris = posisi decoder, kolom = posisi encoder
        return {"self_encoder": enc, "self_decoder": dec, "cross": cross}, S * S + T * (T + 1) // 2 + T * S
    else:
        raise ValueError(jenis)
    return M, sum(map(sum, M))


def tampil(kalimat: str, seed: int, p: float, d: float, m: float) -> None:
    toks = tokenize(kalimat)
    T = len(toks)
    print(f"T = {T}  token: {toks}")
    c = causal(toks)
    print(f"CLM  : {len(c)} target; tiga pertama: " + "; ".join(f"{' '.join(x['konteks'])} → {x['target']}" for x in c[:3]))
    r = mlm_bert(toks, seed, p=p)
    print(f"MLM  : {r['jumlah_target']} target {r['keputusan']}")
    print("       masukan:", " ".join(r["masukan"]))
    s = span_t5(toks, seed, density=d, mean_span=m)
    if "galat" in s:
        print("T5   :", s["galat"])
    else:
        print(f"T5   : noise {s['n_noise']}, span {s['n_span']} (noise {s['span_noise']}, bersih {s['span_bersih']}); "
              f"target total {s['panjang_target']}, input {s['panjang_masukan']}")
        print("       input :", " ".join(s["masukan"]))
        print("       target:", " ".join(s["target"]))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("kalimat", nargs="?")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--p", type=float, default=0.15, help="peluang terpilih MLM")
    ap.add_argument("--d", type=float, default=0.15, help="densitas noise T5")
    ap.add_argument("--m", type=float, default=3.0, help="rata-rata panjang span T5")
    a = ap.parse_args()
    if a.kalimat:
        tampil(a.kalimat, a.seed, a.p, a.d, a.m)
        return

    kucing = "Kucing hitam itu tidur di atas kursi kayu yang sudah tua ."
    thank = "Thank you for inviting me to your party last week ."
    model = ("Model bahasa belajar menebak kata berikutnya dari jutaan kalimat , lalu kemampuan itu dipakai untuk "
             "menerjemahkan , meringkas , dan menjawab pertanyaan .")
    paragraf = ("Pada tahun 2018 para peneliti menemukan bahwa model yang dilatih menebak kata yang hilang dari jutaan "
                "kalimat bisa disesuaikan untuk hampir semua tugas bahasa . Sejak itu , pretraining menjadi langkah "
                "pertama hampir setiap model bahasa modern , dari BERT sampai model terbuka terbaru .")
    hasil = {"vektor_uji": [], "tabel": [], "visibilitas_T6": {}}
    print("== Vektor uji (sama dengan selftest lab) ==")
    for kal, seed in [(kucing, 1), (kucing, 42), (kucing, 2026), (thank, 1), (thank, 42), (model, 2026), (paragraf, 7)]:
        toks = tokenize(kal)
        r, s = mlm_bert(toks, seed), span_t5(toks, seed)
        hasil["vektor_uji"].append({"kalimat": kal, "seed": seed, "T": len(toks), "mlm": r, "span": s})
        print(f"T={len(toks):>2} seed={seed:<4} MLM {r['jumlah_target']} {r['keputusan']}")
        print(f"         T5 noise {s['n_noise']} span {s['n_span']} {s['span_noise']}/{s['span_bersih']} target: {' '.join(s['target'])}")
    s3 = span_t5(tokenize(kucing), 3, density=0.5, mean_span=2)
    hasil["vektor_uji"].append({"kalimat": kucing, "seed": 3, "density": 0.5, "mean_span": 2, "span": s3})
    print(f"kucing seed 3, d=0,5, m=2 → input : {' '.join(s3['masukan'])}")
    print(f"                           target: {' '.join(s3['target'])}")
    print("kasus tepi: T=1 MLM", mlm_bert(["halo"], 1)["keputusan"], "| T=1 span", span_t5(["halo"], 1),
          "| T=2 span", " ".join(span_t5(["halo", "dunia"], 1)["target"]))
    print(f"pembulatan T=30: floor(4,5 + 0,5) = {rnd(30 * 0.15)}  vs  Python round(4.5) = {round(30 * 0.15)}")

    print("\n== Target belajar per sekuens (p = d = 0,15; m = 3) ==")
    print(f"{'T':>5} {'CLM':>5} {'MLM':>4} {'noise':>5} {'span':>4} {'T5 tgt':>6} {'T5 in':>5}")
    for T in (6, 12, 30, 128, 512, 568, 1024):
        r = counts(T)
        hasil["tabel"].append(r)
        print(f"{T:>5} {r['causal']:>5} {r['mlm']:>4} {r['t5_noise']:>5} {r['t5_span']:>4} {r['t5_target']:>6} {r['t5_input']:>5}")
    print("BERT dengan max_predictions_per_seq=20 pada T=128 →", counts(128, max_pred=20)["mlm"], "target")

    print("\n== Matriks visibilitas T = 6 (jumlah sel bernilai 1) ==")
    for jenis, kw in [("encoder", {}), ("decoder", {}), ("encdec", {}), ("prefix", {"P": 3})]:
        M, n = visibilitas(jenis, 6, **kw)
        hasil["visibilitas_T6"][jenis] = n
        print(f"{jenis:<8} {n}", "baris 0 =" if jenis == "prefix" else "", M[0] if jenis == "prefix" else "")
    print("decoder T=12 →", visibilitas("decoder", 12)[1], "| prefix P=T=6 →", visibilitas("prefix", 6, P=6)[1],
          "| encdec S=10, T=4 → cross", 4 * 10)

    out = Path(__file__).resolve().parent / "out" / "tiga_objektif.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(hasil, ensure_ascii=False, indent=1), encoding="utf-8")
    print("\nditulis:", out.relative_to(ROOT).as_posix())


if __name__ == "__main__":
    main()
