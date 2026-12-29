"""Embed 400 kalimat lab, 300 paragraf korpus mini, 60 pertanyaan, 10 query kata kunci, dan 10 query lab di CPU. [dijalankan]

Teks dibaca dari sidecar riset R28 (research/data/R28-embedding-vector-search.json). Keluaran ke --out:
  emb_<nama>_<set>.npy  (float32, ternormalisasi)  dan  emb_<nama>_int8.json (format aset: int8 per vektor + skala).
Dengan model 311m, skrip membandingkan hasilnya dengan embedding int8 sidecar riset (cosine per vektor) dan
menghitung ulang dua angka kunci: tetangga-1 kalimat asli dan MRR@10 dense pada korpus mini.

Pemakaian (dari folder modul):
  python code/embed_korpus_cpu.py
  python code/embed_korpus_cpu.py --model ibm-granite/granite-embedding-97m-multilingual-r2 \
         --revision d0638e6c9b1f30388df3fd3187951b547c422883
"""
import argparse
import base64
import json
import os
import sys
import time

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
ap = argparse.ArgumentParser()
ap.add_argument("--model", default="ibm-granite/granite-embedding-311m-multilingual-r2")
ap.add_argument("--revision", default="44399559930365213510b1ee2eb15ded83374f0e")
ap.add_argument("--out", default=os.path.join(ROOT, ".work", "scratch", "build-M28", "emb"))
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import torch  # noqa: E402  (impor sesudah argumen: antrean slot torch venv kursus)
from sentence_transformers import SentenceTransformer  # noqa: E402

torch.set_num_threads(4)
S = json.load(open(os.path.join(ROOT, "research", "data", "R28-embedding-vector-search.json"), encoding="utf-8"))
K, KL = S["korpus_mini_id"], S["kalimat_id_emb"]
teks = {
    "kal": [k["teks"] for k in KL["kalimat"]],
    "qlab": KL["query_lab"],
    "par": [p for d in K["dokumen"] for p in d["paragraf"]],
    "q": [q["teks"] for q in K["pertanyaan"]],
    "kq": [q["query"] for q in K["query_kata_kunci"]],
}
print({k: len(v) for k, v in teks.items()})

t0 = time.time()
m = SentenceTransformer(a.model, revision=a.revision, device="cpu", local_files_only=True,
                        model_kwargs={"dtype": torch.float32})
nama = a.model.split("granite-embedding-")[-1].split("-")[0]           # "311m" atau "97m"
n_param = sum(p.numel() for p in m.parameters())
print(f"model {a.model} ({nama}) · {n_param:,} parameter · dimensi {m.get_embedding_dimension()} · muat {time.time() - t0:.1f} s")
ntok = [len(m.tokenizer(t)["input_ids"]) for t in teks["par"]]
print(f"token per paragraf: rata-rata {np.mean(ntok):.1f}, maks {max(ntok)}")

E, int8 = {}, {}
for s, tx in teks.items():
    t = time.time()
    fn = m.encode_document if s in ("kal", "par") else m.encode_query    # prompt granite kosong: keduanya identik
    E[s] = fn(tx, batch_size=32, normalize_embeddings=True).astype(np.float32)
    np.save(os.path.join(a.out, f"emb_{nama}_{s}.npy"), E[s])
    sk = np.abs(E[s]).max(axis=1)                                       # format aset: q = round(127 x / s)
    q8 = np.round(E[s] / sk[:, None] * 127).astype(np.int8)
    int8[s] = {"b64": base64.b64encode(q8.tobytes()).decode(), "skala": [round(float(v), 7) for v in sk]}
    print(f"{s:5s} {E[s].shape} {time.time() - t:6.1f} s")
json.dump({"model": a.model, "revisi": a.revision, **int8}, open(os.path.join(a.out, f"emb_{nama}_int8.json"), "w"))
print(f"total {time.time() - t0:.1f} s")

if nama == "311m":
    def dq(b64, sk):
        q = np.frombuffer(base64.b64decode(b64), dtype=np.int8).reshape(len(sk), -1)
        X = q.astype(np.float32) * (np.array(sk, np.float32)[:, None] / 127.0)
        return X / np.linalg.norm(X, axis=1, keepdims=True)
    lama = {"kal": dq(KL["emb_int8_b64"], KL["emb_skala"]), "qlab": dq(KL["query_lab_emb_int8_b64"], KL["query_lab_emb_skala"]),
            "par": dq(K["par_emb_int8_b64"], K["par_emb_skala"]), "q": dq(K["q_emb_int8_b64"], K["q_emb_skala"]),
            "kq": dq(K["kq_emb_int8_b64"], K["kq_emb_skala"])}
    for s in teks:
        c = (E[s] * lama[s]).sum(1)
        print(f"cek {s:5s}: cosine(baru float32, sidecar int8) min {c.min():.5f} rata-rata {c.mean():.5f}")
    X = E["kal"]; Sx = X @ X.T; np.fill_diagonal(Sx, -np.inf); kal = KL["kalimat"]
    nn1 = {}
    for i, k in enumerate(kal):
        if k["varian"] == "asli":
            j = int(np.argmax(Sx[i])); key = kal[j]["varian"] if kal[j]["kelompok"] == k["kelompok"] else "lain"
            nn1[key] = nn1.get(key, 0) + 1
    print("tetangga-1 dari 80 kalimat asli (float32 baru):", nn1)
    pidx = {p: i for i, p in enumerate(K["paragraf_id"])}; rr = []
    for qi, q in enumerate(K["pertanyaan"]):
        if not q["relevan"]:
            continue
        rel = {pidx[r] for r in q["relevan"]}; order = np.argsort(-(E["par"] @ E["q"][qi]), kind="stable")[:10]
        rr.append(next((1 / (i + 1) for i, d in enumerate(order) if d in rel), 0.0))
    print(f"MRR@10 dense pada 55 pertanyaan terjawab (float32 baru): {np.mean(rr):.4f}")
