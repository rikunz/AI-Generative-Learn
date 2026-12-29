"""pipeline_mini.py — pipeline kurasi mainan end-to-end pada 210 dokumen HTML buatan (M15). [dijalankan] < 1 detik.

Tahap: ekstrak teks → deteksi bahasa → dedup persis (sha256) → dedup hampir (MinHash + LSH + verifikasi Jaccard)
→ filter kualitas → hapus PII → token (byte UTF-8 + EOS) → shard (llm_mini.data).

Angka penyusutan di sini ILUSTRATIF: komposisi korpus ditentukan generator di bawah (110 artikel baik, 15 ber-PII,
20 salinan persis, 20 hampir-duplikat, 20 dokumen Inggris, 15 spam, 10 dokumen pendek; seed 1948).
Kalimat artikel diambil dari Bahasa Mini corpus(3000, 7). Diadaptasi dari prototipe riset R15 §4.4.

Keluaran tambahan: out/pipeline_trace.json = tahap tempat tiap dokumen dibuang, untuk ambang dedup 0,5…0,9.
Berkas itu sumber data lab-pabrik-data-3d (dipadatkan ke labs.js).

Jalankan dari folder modul:  ..\\..\\.work\\venv\\Scripts\\python.exe code\\pipeline_mini.py [--threshold 0.7]
"""
from __future__ import annotations

import argparse
import hashlib
import html
import json
import os
import random
import re
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "project"))

from datasketch import MinHash, MinHashLSH      # noqa: E402

from llm_mini import data                       # noqa: E402
from llm_mini.bahasa_mini import corpus          # noqa: E402

LABELS = ["baik", "pii", "duplikat", "hampir", "inggris", "spam", "pendek"]
EN = ["the cat sat on the mat .", "this is a great product and you should buy it .", "the weather is nice today .",
      "we went to the market and bought some bread .", "click here to read more about our services ."]
NAV = ["Beranda | Berita | Kontak", "Bagikan ke: Facebook Twitter", "© 2026 situs contoh"]
SPAM = "PROMO MURAH!!! klik di sini >>> diskon 90% ### "


def make_corpus(seed: int = 1948) -> list[tuple[str, str]]:
    """210 pasangan (label, html). Label hanya untuk laporan; pipeline tidak melihatnya."""
    rng = random.Random(seed)
    sents = [" ".join(s) for s in corpus(3000, 7)]
    docs: list[tuple[str, str]] = []

    def artikel():
        return [sents[rng.randrange(len(sents))] for _ in range(rng.randint(5, 9))]

    def html_of(lines, nav=True):
        body = "".join(f"<p>{html.escape(l)}</p>" for l in lines)
        navs = "".join(f"<div class='nav'>{n}</div>" for n in NAV) if nav else ""
        return f"<html><head><script>var x=1;</script></head><body>{navs}{body}</body></html>"

    good = [artikel() for _ in range(125)]
    for g in good[:110]:
        docs.append(("baik", html_of(g)))
    for g in good[110:]:                                           # 15 artikel baik berisi PII buatan
        g = g + [f"hubungi budi di budi.santoso{rng.randint(10, 99)}@contoh.id atau 0812-{rng.randint(1000, 9999)}-{rng.randint(1000, 9999)} .",
                 f"nik {''.join(str(rng.randint(0, 9)) for _ in range(16))} ."]
        docs.append(("pii", html_of(g)))
    for _ in range(20):
        docs.append(("duplikat", html_of(good[rng.randrange(110)], nav=rng.random() < 0.5)))
    for _ in range(20):                                            # hampir-duplikat: satu kalimat diganti
        g = list(good[rng.randrange(110)]); g[rng.randrange(len(g))] = sents[rng.randrange(len(sents))]
        docs.append(("hampir", html_of(g)))
    for _ in range(20):
        docs.append(("inggris", html_of([EN[rng.randrange(5)] for _ in range(rng.randint(5, 9))])))
    for _ in range(15):
        docs.append(("spam", html_of([SPAM] * rng.randint(6, 10))))
    for _ in range(10):
        docs.append(("pendek", html_of([sents[rng.randrange(len(sents))]])))
    rng.shuffle(docs)
    return docs


def ekstrak(h: str) -> str:
    """HTML → teks: buang <script>/<style>, tag blok jadi baris baru, tag lain dibuang."""
    h = re.sub(r"(?is)<(script|style).*?</\1>", " ", h)
    h = re.sub(r"(?i)</?(p|div|br|li|h[1-6])[^>]*>", "\n", h)
    return "\n".join(l.strip() for l in html.unescape(re.sub(r"<[^>]+>", " ", h)).splitlines() if l.strip())


ID_SW = {"yang", "di", "ke", "itu", "dan", "dia", "adalah", "dengan", "tinggal", "berwarna"}
EN_SW = {"the", "is", "and", "to", "a", "on", "this", "we", "you", "it", "of", "our"}


def bahasa(t: str) -> str:
    """Deteksi bahasa mainan: rasio stopword Indonesia vs Inggris (produksi memakai classifier fastText)."""
    w = t.lower().split(); n = max(len(w), 1)
    i, e = sum(x in ID_SW for x in w) / n, sum(x in EN_SW for x in w) / n
    return "id" if i > e and i >= 0.05 else ("en" if e > i else "lain")


def norm(t: str) -> str:
    return " ".join(t.lower().split())


def shingles(t: str, k: int = 3) -> set[str]:
    w = norm(t).split()
    return {" ".join(w[i:i + k]) for i in range(max(len(w) - k + 1, 1))}


def jaccard(a: set, b: set) -> float:
    return len(a & b) / len(a | b)


def kualitas(t: str) -> tuple[bool, str]:
    """Heuristik gaya C4/Gopher (versi mainan)."""
    lines = t.splitlines(); w = t.split(); n = len(w)
    if not (20 <= n <= 100_000):
        return False, "jumlah kata"
    if not (3 <= sum(map(len, w)) / n <= 10):
        return False, "panjang kata"
    if sum(t.count(s) for s in ["#", "...", "!"]) / n > 0.1:
        return False, "rasio simbol"
    if 1 - len(set(lines)) / len(lines) > 0.3:
        return False, "baris berulang"
    if sum(l.rstrip().endswith((".", "?", "!", '"')) for l in lines) / len(lines) < 0.5:
        return False, "tanda baca akhir"
    return True, "lolos"


PII = [("<EMAIL>", re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+")),
       ("<TELEPON>", re.compile(r"(\+62|0)8\d{1,3}[- ]?\d{3,4}[- ]?\d{3,4}")),
       ("<NIK>", re.compile(r"\b\d{16}\b"))]


def hapus_pii(t: str) -> tuple[str, int]:
    n = 0
    for tag, rx in PII:
        t, k = rx.subn(tag, t); n += k
    return t, n


def run(out_dir: str, threshold: float = 0.7, num_perm: int = 128, verbose: bool = True) -> dict:
    docs = make_corpus()
    report, labels = [], []
    mati: list[str | None] = [None] * len(docs)            # tahap tempat dokumen dibuang (indeks urutan korpus)
    alasan_dok: list[str | None] = [None] * len(docs)

    def log(nama, items):
        report.append((nama, len(items), sum(len(t.encode("utf-8")) for _, _, t in items)))
        labels.append({k: sum(1 for _, kk, _ in items if kk == k) for k in LABELS})

    raw = [(i, k, h) for i, (k, h) in enumerate(docs)]; log("0 mentah (HTML)", raw)
    s1 = [(i, k, ekstrak(h)) for i, k, h in raw]; log("1 ekstrak teks", s1)
    s2 = []
    for i, k, t in s1:
        if bahasa(t) == "id":
            s2.append((i, k, t))
        else:
            mati[i] = "bahasa"
    log("2 deteksi bahasa (id)", s2)
    seen, s3 = set(), []
    for i, k, t in s2:
        hsh = hashlib.sha256(norm(t).encode("utf-8")).hexdigest()
        if hsh in seen:
            mati[i] = "dedup_persis"
        else:
            seen.add(hsh); s3.append((i, k, t))
    log("3 dedup persis (sha256)", s3)
    lsh, sh, s4, ditolak = MinHashLSH(threshold=threshold, num_perm=num_perm), {}, [], 0
    for i, k, t in s3:
        S = shingles(t); m = MinHash(num_perm=num_perm)
        for s in S:
            m.update(s.encode("utf-8"))
        dup = False
        for c in lsh.query(m):                              # kandidat LSH → verifikasi Jaccard eksak
            if jaccard(S, sh[c]) >= threshold:
                dup = True; break
            ditolak += 1
        if dup:
            mati[i] = "dedup_hampir"
        else:
            lsh.insert(i, m); sh[i] = S; s4.append((i, k, t))
    log("4 dedup hampir (MinHash+LSH)", s4)
    s5, alasan = [], {}
    for i, k, t in s4:
        ok, why = kualitas(t); alasan[why] = alasan.get(why, 0) + 1
        if ok:
            s5.append((i, k, t))
        else:
            mati[i] = "kualitas"; alasan_dok[i] = why
    log("5 filter kualitas", s5)
    s6, n_pii = [], 0
    for i, k, t in s5:
        t2, n = hapus_pii(t); n_pii += n; s6.append((i, k, t2))
    log("6 hapus PII", s6)
    EOS = 256
    toks = [list(t.encode("utf-8")) + [EOS] for _, _, t in s6]      # tokenizer byte: 257 ID → uint16
    dt = data.dtype_for_vocab(257)
    shards = data.write_split(toks, out_dir, "train", 4096, dt)
    man = data.write_manifest(out_dir, {"dataset": "pipeline_mini", "tokenizer": "byte UTF-8 + EOS 256", "vocab_size": 257,
                                        "eos_id": EOS, "dtype": dt.str, "tokens_per_shard": 4096}, {"train": shards})
    if verbose:
        print(f"ambang dedup hampir = {threshold}, num_perm = {num_perm}, (b, r) = ({lsh.b}, {lsh.r})")
        print(f"{'tahap':32s} {'dok':>4s} {'%dok':>6s} {'byte':>8s} {'%byte':>6s}")
        for nama, n, b in report:
            print(f"{nama:32s} {n:4d} {100 * n / report[0][1]:6.1f} {b:8d} {100 * b / report[0][2]:6.1f}")
        print("token (byte+EOS):", man["splits"]["train"]["n_tokens"], "| shard:", len(shards), "| PII diganti:", n_pii,
              "| kandidat LSH yang ditolak verifikasi Jaccard:", ditolak)
        print("alasan filter kualitas:", alasan)
        for (nama, _, _), lab in zip(report, labels):
            print(f"  {nama:32s}", lab)
        print("verify:", data.verify(out_dir) or "OK")
    return {"threshold": threshold, "b": lsh.b, "r": lsh.r,
            "tahap": [{"tahap": n, "dok": d, "byte": by, "label": lab} for (n, d, by), lab in zip(report, labels)],
            "token": man["splits"]["train"]["n_tokens"], "shard": len(shards), "pii_diganti": n_pii, "alasan_filter": alasan,
            "lsh_ditolak": ditolak, "label_dok": [k for k, _ in docs], "mati": mati, "alasan_dok": alasan_dok}


def main() -> None:
    ap = argparse.ArgumentParser(description="Pipeline kurasi mainan (M15)")
    ap.add_argument("--threshold", type=float, default=0.7)
    ap.add_argument("--out", default=None, help="folder shard (bawaan: folder sementara)")
    a = ap.parse_args()
    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory() as tmp:
        res = run(a.out or os.path.join(tmp, "shards"), a.threshold)
        t1 = time.perf_counter()
        print(f"waktu {t1 - t0:.2f} s")
        # jejak untuk lab 3D: semua ambang
        trace = {"_sumber": "modules/m15-data-llm/code/pipeline_mini.py (ILUSTRATIF; seed 1948, corpus(3000, 7))",
                 "label_dok": res["label_dok"], "ambang": {}}
        print("\nambang lain (dokumen per tahap 0–6):")
        for t in (0.5, 0.6, 0.7, 0.8, 0.9):
            r = run(os.path.join(tmp, f"t{t}"), t, verbose=False)
            trace["ambang"][str(t)] = {k: r[k] for k in ("b", "r", "tahap", "token", "shard", "pii_diganti", "alasan_filter", "lsh_ditolak", "mati", "alasan_dok")}
            print(f"  {t}: (b, r) = ({r['b']}, {r['r']}) | " + "/".join(str(x["dok"]) for x in r["tahap"])
                  + f" | byte akhir {r['tahap'][-1]['byte']} | token {r['token']} | shard {r['shard']} | ditolak verifikasi {r['lsh_ditolak']}")
    out = Path(__file__).resolve().parent / "out"
    out.mkdir(exist_ok=True)
    (out / "pipeline_trace.json").write_text(json.dumps(trace, ensure_ascii=False), encoding="utf-8")
    print("jejak per dokumen →", (out / "pipeline_trace.json").relative_to(Path(__file__).resolve().parents[1]))


if __name__ == "__main__":
    main()
