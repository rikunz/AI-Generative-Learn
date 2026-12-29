"""Matryoshka vs bukan: potong d dimensi pertama vs PCA, untuk granite-311m (MRL) dan granite-97m (bukan MRL). [dijalankan]

311m: vektor aset (sidecar riset R28, int8). 97m: keluaran code/embed_korpus_cpu.py --model ...97m... (float32 -> int8 -> dekode,
format yang sama dengan aset). Metrik: nDCG@10 pada 55 pertanyaan terjawab (300 paragraf) dan overlap 10 tetangga 400 kalimat
terhadap hasil dimensi penuh. PCA = sklearn PCA dipasang pada himpunan yang sama (paragraf untuk korpus, kalimat untuk
kalimat), lalu vektor mentah diproyeksikan ke d sumbu pertama dan dinormalisasi.
Jalankan dari folder modul (sesudah embed_korpus_cpu.py untuk 97m):  python code/matryoshka_cek.py
"""
import base64
import json
import math
import os
import sys

import numpy as np
from sklearn.decomposition import PCA

sys.stdout.reconfigure(encoding="utf-8")
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
EMB = os.path.join(ROOT, ".work", "scratch", "build-M28", "emb")
S = json.load(open(os.path.join(ROOT, "research", "data", "R28-embedding-vector-search.json"), encoding="utf-8"))
K, KL = S["korpus_mini_id"], S["kalimat_id_emb"]


def dq(b64, sk):
    q = np.frombuffer(base64.b64decode(b64), dtype=np.int8).reshape(len(sk), -1)
    X = q.astype(np.float32) * (np.array(sk, np.float32)[:, None] / 127.0)
    return X / np.linalg.norm(X, axis=1, keepdims=True)


def via_int8(X):                                    # kuantisasi format aset lalu dekode
    s = np.abs(X).max(axis=1, keepdims=True)
    q = np.round(X / s * 127).astype(np.int8)
    Y = q.astype(np.float32) * (s.astype(np.float32) / 127.0)
    return Y / np.linalg.norm(Y, axis=1, keepdims=True)


pidx = {p: i for i, p in enumerate(K["paragraf_id"])}
qa = [i for i, q in enumerate(K["pertanyaan"]) if q["relevan"]]
rel = [{pidx[r] for r in K["pertanyaan"][i]["relevan"]} for i in qa]


def ndcg10(P, Q):
    out = []
    for qi, R in zip(Q, rel):
        order = np.argsort(-(P @ qi), kind="stable")[:10]
        dcg = sum(1 / math.log2(r + 2) for r, d in enumerate(order) if d in R)
        out.append(dcg / sum(1 / math.log2(r + 2) for r in range(min(len(R), 10))))
    return float(np.mean(out))


def knn10(A):
    Sx = A @ A.T; np.fill_diagonal(Sx, -np.inf)
    return np.argsort(-Sx, axis=1, kind="stable")[:, :10]


norm = lambda Y: Y / np.linalg.norm(Y, axis=1, keepdims=True)
model = {
    "311m": (dq(K["par_emb_int8_b64"], K["par_emb_skala"]), dq(K["q_emb_int8_b64"], K["q_emb_skala"])[qa], dq(KL["emb_int8_b64"], KL["emb_skala"]),
             [32, 64, 128, 256, 384, 512, 768]),
    "97m": (via_int8(np.load(os.path.join(EMB, "emb_97m_par.npy"))), via_int8(np.load(os.path.join(EMB, "emb_97m_q.npy")))[qa],
            via_int8(np.load(os.path.join(EMB, "emb_97m_kal.npy"))), [32, 64, 128, 192, 256, 384]),
}
for nama, (P, Q, Kx, dims) in model.items():
    pp, pk, ex = PCA(random_state=0).fit(P), PCA(random_state=0).fit(Kx), knn10(Kx)
    print(f"granite-{nama}: d | potong nDCG@10 overlap@10 | PCA nDCG@10 overlap@10")
    for d in dims:
        row = []
        for mode in ("potong", "pca"):
            if mode == "potong":
                A, B, C = norm(P[:, :d]), norm(Q[:, :d]), norm(Kx[:, :d])
            else:
                A, B, C = norm(P @ pp.components_[:d].T), norm(Q @ pp.components_[:d].T), norm(Kx @ pk.components_[:d].T)
            ov = np.mean([len(set(a) & set(b)) / 10 for a, b in zip(knn10(C), ex)])
            row.append(f"{ndcg10(A, B):.4f} {ov:.4f}")
        print(f"  {d:4d} | {row[0]} | {row[1]}")
