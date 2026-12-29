# -*- coding: utf-8 -*-
"""[dijalankan] Skor dense (granite r2) + RRF + rerank cross-encoder di CPU untuk korpus fiktif Arunika (M29).

Menghasilkan code/out/rerank_cpu.json, bahan aset rag-praterhitung (lihat buat_aset.py):
  - BM25 dan cosine untuk 50 pertanyaan x 46 chunk acuan,
  - RRF(BM25, dense) k = 60 -> 20 kandidat per pertanyaan -> logit cross-encoder (logit mentah, bukan peluang);
    logit juga dihitung untuk 20 teratas BM25 dan 20 teratas dense (gabungan) agar lab bisa mengurutkan ulang
    kandidat dari retriever mana pun,
  - cosine kalimat jawaban contoh terhadap 46 chunk (dipakai lab-cek-dukungan).

Jalankan dari folder modul (±1-3 menit CPU; model sudah ada di cache .work/cache/hf):
  ../../.work/venv/Scripts/python.exe code/rerank_cpu.py            # float32 (disarankan di CPU)
  ../../.work/venv/Scripts/python.exe code/rerank_cpu.py --dtype bf16   # bobot bawaan bf16 = kondisi run riset R29

Resep (R29 §4.3): torch.set_num_threads(4); embedder dimuat float32 lewat model_kwargs (bawaannya bf16 dan lambat di
CPU); CrossEncoder(..., max_length=512).predict(pairs, batch_size=32, activation_fn=torch.nn.Identity()).
BM25 di skrip ini = resep pengukuran R29 §7 (faktor k1+1, token [0-9a-zà-ÿ]+, suku query unik) agar identik dengan
lab; BM25 resmi kursus (Lucene, token TXT.words) ada di project/llm_mini/retrieval.py milik M28.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import time
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]                       # modules/m29-rag/code -> root kursus
sys.path.insert(0, str(ROOT / "project"))
from llm_mini.rag import chunks_korpus, pecah_kalimat  # noqa: E402  (chunking & pemecah kalimat yang sama dengan lab)

EMB = "ibm-granite/granite-embedding-97m-multilingual-r2"
RERANK = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"
SIDECAR = ROOT / "research" / "data" / "R29-rag.json"
OUT = HERE / "out" / "rerank_cpu.json"

TOK = re.compile(r"[0-9a-zà-ÿ]+")
CITE = re.compile(r"\s*\[([A-Z]\d\d-\d\d)\]")


def tok(s: str) -> list[str]:
    return TOK.findall(s.lower())


class BM25R29:
    """BM25 Robertson (dengan faktor k1+1), idf = ln(1 + (N - df + 0,5)/(df + 0,5)), suku query unik."""

    def __init__(self, texts: list[str], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.docs = [Counter(tok(t)) for t in texts]
        self.len = [sum(c.values()) for c in self.docs]
        self.N = len(texts)
        self.avg = sum(self.len) / self.N
        df = Counter()
        for c in self.docs:
            df.update(c.keys())
        self.idf = {t: math.log(1 + (self.N - n + 0.5) / (n + 0.5)) for t, n in df.items()}

    def scores(self, query: str) -> list[float]:
        qt = set(tok(query))
        out = []
        for c, L in zip(self.docs, self.len):
            s = 0.0
            for t in qt:
                f = c.get(t, 0)
                if f:
                    s += self.idf[t] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * L / self.avg))
            out.append(s)
        return out


def urut(scores: list[float]) -> list[int]:
    """Skor menurun; seri -> indeks chunk lebih kecil dulu (aturan R29 §7)."""
    return sorted(range(len(scores)), key=lambda i: (-scores[i], i))


def rrf(lists: list[list[int]], k: int = 60) -> tuple[list[int], dict[int, float]]:
    s: dict[int, float] = {}
    for L in lists:
        for r, i in enumerate(L):
            s[i] = s.get(i, 0.0) + 1.0 / (k + r + 1)       # peringkat mulai 1
    return sorted(s, key=lambda i: (-s[i], i)), s


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dtype", choices=["float32", "bf16"], default="float32")
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args()
    t0 = time.time()
    S = json.loads(SIDECAR.read_text(encoding="utf-8"))
    docs = S["korpus_arunika"]["dokumen"]
    Q = S["pertanyaan_uji"]["pertanyaan"]
    ch = chunks_korpus(docs, c=64, judul=True)          # 46 chunk acuan: struktur, c = 64 kata, judul di depan
    texts = [c["text"] for c in ch]
    ids = [c["id"] for c in ch]
    rel = [[int(any(b in t for b in q["bukti"])) for t in texts] for q in Q]   # relevan = memuat >= 1 span bukti utuh
    bm = BM25R29(texts)
    B = [bm.scores(q["q"]) for q in Q]

    import torch
    torch.set_num_threads(4)
    from sentence_transformers import CrossEncoder, SentenceTransformer

    # ---- dense: bi-encoder granite r2 (pooling CLS, dinormalisasi) ----
    t1 = time.time()
    kw = {"model_kwargs": {"dtype": torch.float32}} if a.dtype == "float32" else {}
    emb = SentenceTransformer(EMB, device="cpu", **kw)
    dt_emb = str(next(emb.parameters()).dtype)
    E = emb.encode(texts, normalize_embeddings=True, batch_size=32, convert_to_numpy=True)       # (46, 384)
    Qe = emb.encode([q["q"] for q in Q], normalize_embeddings=True, batch_size=32, convert_to_numpy=True)  # (50, 384)
    Dn = (Qe @ E.T).astype(float)                                                                    # cosine (50, 46)
    # kalimat jawaban contoh (model nyata + rancangan) vs semua chunk
    J = S["jawaban_contoh"]
    kal = []
    for qid, g in J["jawaban_model"].items():
        for k in pecah_kalimat(g["jawaban_model"]):
            kal.append({"sumber": "model", "q": qid, "kalimat": k})
    for r in J["jawaban_rancang"]:
        for x in r["kalimat"]:
            kal.append({"sumber": "rancang", "q": r["q"], "nama": r["nama"], "kalimat": x["kalimat"]})
    Ke = emb.encode([CITE.sub("", x["kalimat"]).strip() for x in kal], normalize_embeddings=True, batch_size=32, convert_to_numpy=True)
    Kc = (Ke @ E.T).astype(float)
    dense_detik = round(time.time() - t1, 1)
    del emb

    # ---- RRF atas top-50 tiap daftar (korpus hanya 46 chunk: semua ikut) -> 20 kandidat ----
    per_q = []
    for qi, q in enumerate(Q):
        rb, rd = urut(B[qi]), urut(list(Dn[qi]))
        fused, fs = rrf([rb[:50], rd[:50]])
        per_q.append({"rb": rb, "rd": rd, "rf": fused, "fs": fs, "cand": fused[:20]})

    # ---- rerank: cross-encoder membaca pasangan (pertanyaan, chunk) sekaligus ----
    # Yang dinilai: gabungan 20 teratas BM25, dense, dan RRF per pertanyaan, supaya lab bisa mengurutkan ulang
    # kandidat dari retriever mana pun. Metrik resmi tetap memakai 20 kandidat RRF.
    t2 = time.time()
    ce = CrossEncoder(RERANK, device="cpu", max_length=512)
    dt_ce = str(next(ce.model.parameters()).dtype)
    pairs, idx = [], []
    for qi, p in enumerate(per_q):
        p["pool"] = sorted(set(p["rb"][:20]) | set(p["rd"][:20]) | set(p["cand"]))
        for i in p["pool"]:
            pairs.append((Q[qi]["q"], texts[i]))
            idx.append((qi, i))
    logit = ce.predict(pairs, batch_size=32, activation_fn=torch.nn.Identity(), show_progress_bar=False)
    rr = [dict() for _ in Q]
    for (qi, i), s in zip(idx, logit):
        rr[qi][i] = float(s)
    rerank_detik = round(time.time() - t2, 1)

    # ---- metrik ranking pada 44 pertanyaan terjawab ----
    def metrik(order_fn, nama):
        h1 = h3 = h5 = 0
        mrr = 0.0
        n = 0
        for qi, q in enumerate(Q):
            if not q["bukti"]:
                continue
            n += 1
            o = order_fn(qi)[:20]
            r = [rel[qi][i] for i in o]
            h1 += r[:1] == [1]
            h3 += 1 in r[:3]
            h5 += 1 in r[:5]
            mrr += 1.0 / (r.index(1) + 1) if 1 in r else 0.0
        return {"metode": nama, "hit@1": round(h1 / n, 4), "hit@3": round(h3 / n, 4), "hit@5": round(h5 / n, 4), "mrr@20": round(mrr / n, 4)}

    after = [sorted(p["cand"], key=lambda i, qi=qi: (-rr[qi][i], i)) for qi, p in enumerate(per_q)]
    M = [metrik(lambda qi: per_q[qi]["rb"], "BM25"), metrik(lambda qi: per_q[qi]["rd"], "dense granite-r2"),
         metrik(lambda qi: per_q[qi]["rf"], "RRF(BM25,dense) k=60"), metrik(lambda qi: after[qi], "RRF top-20 + rerank mmarco")]

    out = {
        "_sumber": f"code/rerank_cpu.py --dtype {a.dtype}; BM25 R29 (Robertson, token [0-9a-zà-ÿ]+, query unik); "
                   f"{EMB} ({dt_emb}); RRF k=60; {RERANK} ({dt_ce}, logit mentah)",
        "dtype_embedder": dt_emb, "dtype_reranker": dt_ce, "detik_dense": dense_detik, "detik_rerank": rerank_detik,
        "pasangan_rerank": len(pairs),
        "chunks": ids,
        "bm25": [[round(x, 4) for x in row] for row in B],
        "dense": [[round(x, 8) for x in row] for row in Dn],   # 8 desimal (presisi float32): pembulatan 4 desimal menciptakan seri palsu di urutan dense
        "pertanyaan": [{
            "id": q["id"], "chunk_relevan": [ids[i] for i in range(len(ids)) if rel[qi][i]],
            "kandidat": [{"chunk": ids[i], "bm25": round(B[qi][i], 4), "dense": round(float(Dn[qi][i]), 4),
                          "rrf": round(per_q[qi]["fs"][i], 6), "rerank": round(rr[qi][i], 4), "rel": rel[qi][i]} for i in per_q[qi]["cand"]],
            "urutan_rerank": [ids[i] for i in after[qi]],
            "logit": {ids[i]: round(rr[qi][i], 4) for i in per_q[qi]["pool"]},
        } for qi, q in enumerate(Q)],
        "metrik": M,
        "kalimat_cos": [dict(x, cos=[round(v, 4) for v in Kc[n]]) for n, x in enumerate(kal)],
    }
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")

    # ---- ringkasan + perbandingan dengan sidecar riset (run riset: bobot bawaan bf16) ----
    print(f"chunk {len(ch)} · pertanyaan {len(Q)} · pasangan rerank {len(pairs)} (gabungan 20 teratas BM25/dense/RRF)")
    print(f"embedder {dt_emb}: {dense_detik} dtk · reranker {dt_ce}: {rerank_detik} dtk (satu mesin, beban paralel)")
    print("metode                         hit@1   hit@3   hit@5   MRR@20")
    for m in M:
        print(f"{m['metode']:<30} {m['hit@1']:.4f}  {m['hit@3']:.4f}  {m['hit@5']:.4f}  {m['mrr@20']:.4f}")
    ref = {p["id"]: p for p in S["kandidat_rerank"]["pertanyaan"]}
    same_cand = sum({k["chunk"] for k in ref[q["id"]]["kandidat"]} == {ids[i] for i in per_q[qi]["cand"]} for qi, q in enumerate(Q))
    same_top3 = sum(ref[q["id"]]["urutan_rerank"][:3] == [ids[i] for i in after[qi][:3]] for qi, q in enumerate(Q))
    d_dense = max(abs(k["dense"] - float(Dn[qi][ids.index(k["chunk"])])) for qi, q in enumerate(Q) for k in ref[q["id"]]["kandidat"])
    d_rr = max(abs(k["rerank"] - rr[qi][ids.index(k["chunk"])]) for qi, q in enumerate(Q) for k in ref[q["id"]]["kandidat"]
               if ids.index(k["chunk"]) in rr[qi])
    d_bm = max(abs(k["bm25"] - B[qi][ids.index(k["chunk"])]) for qi, q in enumerate(Q) for k in ref[q["id"]]["kandidat"])
    print(f"vs sidecar R29: kandidat sama {same_cand}/50 · 3 teratas sesudah rerank sama {same_top3}/50 · "
          f"selisih maks BM25 {d_bm:.4f}, dense {d_dense:.4f}, logit {d_rr:.4f}")
    q17 = Q.index(next(q for q in Q if q["id"] == "Q17"))
    print("Q17 sesudah rerank:", [(ids[i], round(rr[q17][i], 4)) for i in after[q17][:3]])
    mx = [max(rr[qi][i] for i in per_q[qi]["cand"]) for qi in range(len(Q))]       # atas 20 kandidat RRF
    print("max logit (20 kandidat RRF) tak terjawab:", {Q[qi]["id"]: round(mx[qi], 3) for qi in range(len(Q)) if not Q[qi]["bukti"]})
    print(f"total {round(time.time() - t0, 1)} dtk · tulis {os.path.relpath(a.out, HERE.parent)}")


if __name__ == "__main__":
    main()
