"""BM25 dari nol, dense, dan RRF pada korpus mini Arunika memakai project/llm_mini/retrieval.py. [dijalankan]

Data = aset assets/models/korpus-mini-id.js (300 paragraf fiktif, 60 pertanyaan, 10 query kata kunci, embedding int8
granite-311m). Tanpa torch. Hasil harus sama dengan Lab 28.6 dan riset R28 §7.6.
Jalankan dari folder modul:  python code/retrieval_korpus.py
"""
import base64
import json
import os
import sys
import time

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "project"))
from llm_mini.retrieval import BM25, cosine_search, evaluate, rrf, rrf_scores, tokenize  # noqa: E402

# --- contoh tiga dokumen (R28 §2.9) dan pembanding bm25s ---
docs = ["Kucing hitam tidur di atas kasur.", "Anjing dan kucing bermain di taman kota.", "Harga kasur baru di toko itu sangat mahal."]
bm = BM25(docs)
print("tiga dokumen: panjang", [len(d) for d in bm.docs], "avgdl", bm.avgdl, "idf(kucing)", round(bm.idf("kucing"), 6))
print("skor 'kucing kasur':", [round(s, 6) for s in bm.scores("kucing kasur")])
import bm25s  # noqa: E402

ret = bm25s.BM25()                                   # default method='lucene', k1=1.5, b=0.75
ret.index(bm25s.tokenize(docs, stopwords=None, show_progress=False), show_progress=False)
print("bm25s get_scores     :", [round(float(s), 6) for s in ret.get_scores(["kucing", "kasur"])])
print("rrf contoh:", rrf([["d3", "d1", "d2"], ["d1", "d4", "d3"]]), [(d, round(s, 6)) for d, s in rrf_scores([["d3", "d1", "d2"], ["d1", "d4", "d3"]])])
print("token 'F-2.01':", tokenize("Formulir F-2.01"), "| bm25s:", bm25s.tokenize(["Formulir F-2.01"], stopwords=None, return_ids=False, show_progress=False))

# --- korpus mini dari aset JS ---
js = open(os.path.join(ROOT, "assets", "models", "korpus-mini-id.js"), encoding="utf-8").read()
A = json.loads(js[js.index("= {") + 2: js.rindex("};") + 1])


def dekode(v):
    q = np.frombuffer(base64.b64decode(v["q"]), dtype=np.int8).reshape(v["n"], v["d"])
    X = q.astype(np.float32) * (np.array(v["scale"], np.float32)[:, None] / v["scaleDiv"])
    return X / np.linalg.norm(X, axis=1, keepdims=True)


par = [p for d in A["dokumen"] for p in d["paragraf"]]
P, Q, KQ = dekode(A["par"]), dekode(A["q"]), dekode(A["kq"])
pidx = {p: i for i, p in enumerate(A["paragraf_id"])}
t0 = time.time()
bm = BM25(par)
ret = bm25s.BM25(); ret.index(bm25s.tokenize(par, stopwords=None, show_progress=False), show_progress=False)
maks = 0.0
for q in A["pertanyaan"]:
    toks = [w for w in tokenize(q["teks"]) if w in ret.vocab_dict]
    s1 = ret.get_scores(toks) if toks else np.zeros(len(par))
    maks = max(maks, float(np.abs(np.array(bm.scores(q["teks"])) - s1).max()))
print(f"\nkorpus: {len(par)} paragraf, avgdl {bm.avgdl:.2f} token; selisih maks skor BM25 dari nol vs bm25s pada 60 pertanyaan: {maks:.1e}")


def daftar(teks, qv, k_rrf=60):
    lb = [i for i, _ in bm.search(teks, k=100)]                      # hanya skor > 0
    ld = cosine_search(qv, P, k=100)[0][0].tolist()
    return lb, ld, rrf([lb, ld], k=k_rrf)[:100]


L = [daftar(q["teks"], Q[i]) for i, q in enumerate(A["pertanyaan"])]
rel = [[pidx[r] for r in q["relevan"]] for q in A["pertanyaan"]]
print(f"waktu BM25 + dense + RRF untuk 60 pertanyaan: {time.time() - t0:.2f} s")
print(f"{'':6s} {'recall@1':>8s} {'recall@5':>8s} {'recall@10':>9s} {'MRR@10':>7s} {'nDCG@10':>7s}   MRR@10 leksikal/semantik/campuran")
for j, nama in enumerate(("BM25", "dense", "RRF")):
    m = evaluate([l[j] for l in L], rel)
    per = [evaluate([L[i][j] for i, q in enumerate(A["pertanyaan"]) if q["tipe"] == t], [rel[i] for i, q in enumerate(A["pertanyaan"]) if q["tipe"] == t])["mrr@10"]
           for t in ("leksikal", "semantik", "campuran")]
    print(f"{nama:6s} {m['recall@1']:8.4f} {m['recall@5']:8.4f} {m['recall@10']:9.4f} {m['mrr@10']:7.4f} {m['ndcg@10']:7.4f}   " + " / ".join(f"{v:.4f}" for v in per))
print("RRF dengan k lain (MRR@10):", {k: round(evaluate([daftar(q["teks"], Q[i], k)[2] for i, q in enumerate(A["pertanyaan"])], rel)["mrr@10"], 4)
                                      for k in (1, 10, 60, 200)})


def peringkat(lst, R):
    return next((r + 1 for r, d in enumerate(lst) if d in R), None)


for qid in ("q04", "q16", "q27", "q52"):
    i = next(n for n, q in enumerate(A["pertanyaan"]) if q["id"] == qid)
    print(qid, "peringkat paragraf relevan BM25 / dense / RRF:", [peringkat(l, set(rel[i])) for l in L[i]])
for kid in ("k09", "k04", "k01"):
    i = next(n for n, q in enumerate(A["query_kata_kunci"]) if q["id"] == kid)
    q = A["query_kata_kunci"][i]
    print(kid, repr(q["query"]), "token", tokenize(q["query"]), "-> BM25 / dense / RRF:", [peringkat(l, {pidx[q["relevan"]]}) for l in daftar(q["query"], KQ[i])])
top1 = {q["id"]: float(cosine_search(Q[i], P, k=1)[1][0, 0]) for i, q in enumerate(A["pertanyaan"])}
jawab = [top1[q["id"]] for q in A["pertanyaan"] if q["relevan"]]
print(f"cosine top-1 dense: terjawab rata-rata {np.mean(jawab):.4f}, minimum {min(jawab):.4f} | tak terjawab:",
      {q["id"]: round(top1[q["id"]], 4) for q in A["pertanyaan"] if not q["relevan"]})
