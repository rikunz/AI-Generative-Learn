"""Uji project/llm_mini/retrieval.py terhadap vektor uji riset R28. [dijalankan] (< 5 detik, tanpa torch)

Jalankan dari folder modul:  python -m pytest -q code/uji_retrieval.py   (atau: python code/uji_retrieval.py)
"""
import base64
import json
import math
import os
import sys

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "project"))
from llm_mini import retrieval as R  # noqa: E402


def test_tokenize_sama_dengan_bm25s():
    assert R.tokenize("Formulir F-2.01 di Kantor") == ["formulir", "01", "di", "kantor"]
    assert R.tokenize("biaya penjemputan sepeda Rp25.000") == ["biaya", "penjemputan", "sepeda", "rp25", "000"]


def test_bm25_tiga_dokumen():
    bm = R.BM25(["Kucing hitam tidur di atas kasur.", "Anjing dan kucing bermain di taman kota.", "Harga kasur baru di toko itu sangat mahal."])
    assert bm.avgdl == 7 and math.isclose(bm.idf("kucing"), math.log(1.6), rel_tol=1e-12)
    for got, exp in zip(bm.scores("kucing kasur"), [0.401835, 0.188001, 0.176646]):
        assert abs(got - exp) < 5e-7
    assert [i for i, _ in bm.search("kucing kasur", k=3)] == [0, 1, 2]
    assert bm.search("zebra", k=3) == []                              # tanpa token cocok: tidak ada peringkat


def test_rrf_dan_cosine():
    assert R.rrf([["d3", "d1", "d2"], ["d1", "d4", "d3"]]) == ["d1", "d3", "d4", "d2"]
    s = dict(R.rrf_scores([["d3", "d1", "d2"], ["d1", "d4", "d3"]]))
    assert abs(s["d1"] - (1 / 62 + 1 / 61)) < 1e-12 and abs(s["d3"] - (1 / 61 + 1 / 63)) < 1e-12
    idx, sk = R.cosine_search(np.array([1.0, 0.0]), np.array([[0.0, 2.0], [3.0, 0.0], [1.0, 1.0]]), k=2)
    assert idx.tolist() == [[1, 2]] and abs(sk[0, 1] - 1 / math.sqrt(2)) < 1e-12


def test_evaluate_contoh():
    m = R.evaluate([["d2", "d7", "d5", "d9", "d1"]], [{"d7", "d9"}], ks=(5,))
    assert m["recall@5"] == 1.0 and m["mrr@10"] == 0.5 and abs(m["ndcg@10"] - 0.6509) < 1e-4


def test_metrik_korpus_mini():
    js = open(os.path.join(ROOT, "assets", "models", "korpus-mini-id.js"), encoding="utf-8").read()
    A = json.loads(js[js.index("= {") + 2: js.rindex("};") + 1])

    def dek(v):
        q = np.frombuffer(base64.b64decode(v["q"]), dtype=np.int8).reshape(v["n"], v["d"])
        X = q.astype(np.float32) * (np.array(v["scale"], np.float32)[:, None] / v["scaleDiv"])
        return X / np.linalg.norm(X, axis=1, keepdims=True)

    P, Q = dek(A["par"]), dek(A["q"])
    bm = R.BM25([p for d in A["dokumen"] for p in d["paragraf"]])
    pidx = {p: i for i, p in enumerate(A["paragraf_id"])}
    lb = [[i for i, _ in bm.search(q["teks"], k=100)] for q in A["pertanyaan"]]
    ld = R.cosine_search(Q, P, k=100)[0].tolist()
    lr = [R.rrf([a, b])[:100] for a, b in zip(lb, ld)]
    rel = [[pidx[r] for r in q["relevan"]] for q in A["pertanyaan"]]
    exp = {"mrr@10": (0.7071, 0.8394, 0.8806), "ndcg@10": (0.7564, 0.8672, 0.9002), "recall@5": (0.8864, 0.9227, 0.9500)}
    for j, lists in enumerate((lb, ld, lr)):
        m = R.evaluate(lists, rel)
        for name, vals in exp.items():
            assert abs(m[name] - vals[j]) < 5e-5, (name, j, m[name])


if __name__ == "__main__":
    for nama, fn in list(globals().items()):
        if nama.startswith("test_"):
            fn(); print("lolos", nama)
