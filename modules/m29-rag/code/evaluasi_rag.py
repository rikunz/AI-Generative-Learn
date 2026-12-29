# -*- coding: utf-8 -*-
"""[dijalankan] Evaluasi retrieval berbasis label pada 50 pertanyaan uji korpus Arunika (M29, tanpa model, < 1 detik).

Masukan: code/out/rerank_cpu.json (hasil rerank_cpu.py). Bila belum ada, skor dibaca dari aset
assets/models/rag-praterhitung.js (isi yang sama). Pertanyaan dan span bukti: sidecar research/data/R29-rag.json.
Keluaran: tabel metrik (hit@k, recall span, MRR@20, context precision@k berbasis label) untuk BM25, dense, RRF,
RRF + rerank; pertanyaan yang naik/turun karena rerank; tabel ambang abstain dari logit reranker; contoh metrik Ragas.

Jalankan dari folder modul:  ../../.work/venv/Scripts/python.exe code/evaluasi_rag.py
"""
from __future__ import annotations

import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]


def muat() -> tuple[dict, list[dict]]:
    src = HERE / "out" / "rerank_cpu.json"
    if src.exists():
        R = json.loads(src.read_text(encoding="utf-8"))
    else:  # aset browser: VAI.assets['rag-praterhitung'] = {...};
        txt = (ROOT / "assets" / "models" / "rag-praterhitung.js").read_text(encoding="utf-8")
        A = json.loads(re.search(r"=\s*(\{.*\});\s*\}\)\(\);?\s*$", txt, re.S).group(1))
        R = {"chunks": [c["id"] for c in A["chunks"]], "bm25": A["bm25"], "dense": A["dense"], "pertanyaan": A["kandidat"]}
    S = json.loads((ROOT / "research" / "data" / "R29-rag.json").read_text(encoding="utf-8"))
    return R, S["pertanyaan_uji"]["pertanyaan"]


# ---------- metrik (definisi: Ragas untuk context precision; hit/MRR/recall milik M28) ----------
def context_precision(rel: list[int]) -> float:
    """Ragas: sum_k (Precision@k * v_k) / jumlah item relevan di top-K; 0 bila tidak ada yang relevan."""
    hits = 0
    acc = 0.0
    for k, r in enumerate(rel, 1):
        if r:
            hits += 1
            acc += hits / k
    return acc / hits if hits else 0.0


def context_recall(n_klaim_didukung: int, n_klaim_acuan: int) -> float:
    return n_klaim_didukung / n_klaim_acuan


def peringkat_relevan(order: list[str], relevan: set[str]) -> int | None:
    for r, cid in enumerate(order, 1):
        if cid in relevan:
            return r
    return None


def main() -> None:
    R, Q = muat()
    ids = R["chunks"]
    teks_q = {q["id"]: q for q in Q}
    per = {p["id"]: p for p in R["pertanyaan"]}

    # teks chunk dibutuhkan untuk recall span; bangun ulang dengan fungsi proyek yang sama
    import sys
    sys.path.insert(0, str(ROOT / "project"))
    from llm_mini.rag import chunks_korpus
    S = json.loads((ROOT / "research" / "data" / "R29-rag.json").read_text(encoding="utf-8"))
    teks = {c["id"]: c["text"] for c in chunks_korpus(S["korpus_arunika"]["dokumen"], 64, True)}
    assert list(teks) == ids

    def urut_global(skor_baris):  # skor menurun, seri -> indeks chunk kecil
        return [ids[i] for i in sorted(range(len(ids)), key=lambda i: (-skor_baris[i], i))]

    metode = {
        "BM25": lambda qi, p: urut_global(R["bm25"][qi]),
        "dense granite-r2": lambda qi, p: urut_global(R["dense"][qi]),
        "RRF(BM25,dense) k=60": lambda qi, p: [k["chunk"] for k in p["kandidat"]],
        "RRF top-20 + rerank": lambda qi, p: p["urutan_rerank"],
    }
    terjawab = [q for q in Q if q["bukti"]]
    print(f"Korpus: {len(ids)} chunk acuan · {len(Q)} pertanyaan ({len(terjawab)} terjawab, {len(Q) - len(terjawab)} tak terjawab)\n")
    print("metode                  hit@1   hit@3   hit@5   MRR@20  span@3  CP@3    CP@5")
    order_of = {}
    for nama, fn in metode.items():
        h = {1: 0, 3: 0, 5: 0}
        mrr = span3 = cp3 = cp5 = 0.0
        for qi, q in enumerate(Q):
            if not q["bukti"]:
                continue
            p = per[q["id"]]
            order = fn(qi, p)
            order_of[(nama, q["id"])] = order
            relevan = set(p["chunk_relevan"])
            r = peringkat_relevan(order[:20], relevan)
            for k in h:
                h[k] += r is not None and r <= k
            mrr += 1 / r if r else 0.0
            span3 += sum(any(b in teks[c] for c in order[:3]) for b in q["bukti"]) / len(q["bukti"])
            cp3 += context_precision([int(c in relevan) for c in order[:3]])
            cp5 += context_precision([int(c in relevan) for c in order[:5]])
        n = len(terjawab)
        print(f"{nama:<22} {h[1]/n:.4f}  {h[3]/n:.4f}  {h[5]/n:.4f}  {mrr/n:.4f}  {span3/n:.4f}  {cp3/n:.4f}  {cp5/n:.4f}")

    # ---------- dampak rerank per pertanyaan ----------
    naik, turun = [], []
    for q in terjawab:
        p = per[q["id"]]
        rel = set(p["chunk_relevan"])
        a = peringkat_relevan([k["chunk"] for k in p["kandidat"]], rel)
        b = peringkat_relevan(p["urutan_rerank"], rel)
        if a and b and b < a:
            naik.append(f"{q['id']} {a}→{b}")
        if a and b and b > a:
            turun.append(f"{q['id']} {a}→{b}")
    print(f"\nRerank menaikkan chunk relevan pertama: {len(naik)} pertanyaan ({', '.join(naik)})")
    print(f"Rerank menurunkannya: {len(turun)} pertanyaan ({', '.join(turun)})")
    multi = [q for q in terjawab if len(q["bukti"]) > 1]
    for q in multi:
        p = per[q["id"]]
        top = p["urutan_rerank"][:3]
        cov = [any(b in teks[c] for c in top) for b in q["bukti"]]
        print(f"  multi-bukti {q['id']}: top-3 sesudah rerank {top} → span tercakup {sum(cov)}/{len(cov)}")

    # ---------- ambang abstain dari logit reranker ----------
    mx = {p["id"]: max(k["rerank"] for k in p["kandidat"]) for p in R["pertanyaan"]}
    print("\nAmbang t (abstain bila logit maks < t) · salah-abstain (dari 44 terjawab) · benar-abstain (dari 6 tak terjawab)")
    for t in (-4, -2, 0, 2, 4):
        sa = sum(mx[q["id"]] < t for q in terjawab)
        ba = sum(mx[q["id"]] < t for q in Q if not q["bukti"])
        print(f"  t = {t:>2}: {sa:>2}/44 · {ba}/6")
    tt = sorted(mx[q["id"]] for q in terjawab)
    print("  logit maks terjawab: min %.3f, median %.3f; tak terjawab: %s" % (
        tt[0], tt[len(tt) // 2], ", ".join(f"{q['id']} {mx[q['id']]:.3f}" for q in Q if not q["bukti"])))

    # ---------- contoh metrik Ragas (wajib di halaman) ----------
    print("\nContext precision (Ragas):")
    for v in ([1, 0, 1, 0, 0], [0, 0, 1, 0, 1], [1, 1, 0, 0, 0], [0, 1, 0, 0, 0], [0, 1, 0, 1, 0], [0, 0, 0, 0, 0]):
        print(f"  {v} -> {context_precision(v):.4f}")
    print("Context recall: 3 klaim, 2 didukung -> %.4f; 4 klaim, 1 didukung -> %.4f; 3 klaim, 3 didukung -> %.4f"
          % (context_recall(2, 3), context_recall(1, 4), context_recall(3, 3)))
    q17 = per["Q17"]
    print("Q17 lima chunk teratas sesudah rerank:", q17["urutan_rerank"][:5],
          "→ relevansi", [int(c in q17["chunk_relevan"]) for c in q17["urutan_rerank"][:5]],
          "→ CP@5 %.4f" % context_precision([int(c in q17["chunk_relevan"]) for c in q17["urutan_rerank"][:5]]))


if __name__ == "__main__":
    main()
