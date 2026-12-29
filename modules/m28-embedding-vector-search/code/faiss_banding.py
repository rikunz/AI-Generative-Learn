"""Banding indeks faiss pada vektor nyata: IndexFlatIP (eksak), IndexHNSWFlat, IndexIVFPQ. [dijalankan]

Vektor = baris tabel embedding token granite-embedding-97m-multilingual-r2 (180.000 × 384, Apache-2.0), dibaca langsung dari
model.safetensors di cache Hugging Face (bf16 -> float32, tanpa torch), lalu dinormalisasi. 100.000 baris = basis data,
1.000 baris lain = query. Ukur recall@10 terhadap pencarian eksak, ms per query (batch 1.000, 4 thread), dan ukuran indeks.
Catatan jujur: baris tabel token adalah data "sulit" bagi ANN (struktur kelompok lemah).
Jalankan dari folder modul:  python code/faiss_banding.py
"""
import glob
import json
import os
import struct
import sys
import time

import faiss
import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
faiss.omp_set_num_threads(4)
HF = os.environ.get("HF_HOME", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", ".work", "cache", "hf"))
path = glob.glob(os.path.join(HF, "hub", "models--ibm-granite--granite-embedding-97m-multilingual-r2", "snapshots", "*", "model.safetensors"))[0]
with open(path, "rb") as f:                         # format safetensors: 8 byte panjang header + header JSON + data
    n = struct.unpack("<Q", f.read(8))[0]
    hdr = json.loads(f.read(n))
    meta = hdr["embeddings.tok_embeddings.weight"]
    s, e = meta["data_offsets"]
    f.seek(8 + n + s)
    raw = np.frombuffer(f.read(e - s), dtype=np.uint16)
assert meta["dtype"] == "BF16"
X = (raw.astype(np.uint32) << 16).view(np.float32).reshape(meta["shape"])   # bf16 = 16 bit atas float32
X = X / np.linalg.norm(X, axis=1, keepdims=True)
perm = np.random.default_rng(0).permutation(len(X))
xb, xq = np.ascontiguousarray(X[perm[:100_000]]), np.ascontiguousarray(X[perm[100_000:101_000]])
d = xb.shape[1]
print("tabel embedding token", tuple(meta["shape"]), "-> basis", xb.shape, "query", xq.shape)


def ukuran(ix):
    return int(faiss.serialize_index(ix).nbytes)


def ukur(ix, nama, GT):
    t = time.time(); _, I = ix.search(xq, 10); ms = (time.time() - t) / len(xq) * 1000
    rec = np.mean([len(set(I[i]) & set(GT[i])) / 10 for i in range(len(xq))])
    return nama, rec, ms


flat = faiss.IndexFlatIP(d); flat.add(xb)
t = time.time(); _, GT = flat.search(xq, 10); ms_flat = (time.time() - t) / len(xq) * 1000
baris = [("IndexFlatIP (eksak)", 1.0, ms_flat, ukuran(flat), 0.0)]
t = time.time()
h = faiss.IndexHNSWFlat(d, 32, faiss.METRIC_INNER_PRODUCT)   # tanpa argumen metrik = L2
h.hnsw.efConstruction = 40; h.add(xb); tb = time.time() - t
for ef in (16, 64, 256):
    h.hnsw.efSearch = ef
    baris.append(ukur(h, f"IndexHNSWFlat M 32, efSearch {ef}", GT) + (ukuran(h), tb))
t = time.time()
ivf = faiss.IndexIVFPQ(faiss.IndexFlatIP(d), d, 1024, 48, 8, faiss.METRIC_INNER_PRODUCT)
ivf.train(xb); ivf.add(xb); tb = time.time() - t                 # wajib train sebelum add
for npb in (1, 8, 32, 128):
    ivf.nprobe = npb                                                 # default 1
    baris.append(ukur(ivf, f"IndexIVFPQ nlist 1024, m 48, nprobe {npb}", GT) + (ukuran(ivf), tb))
print(f"{'indeks':42s} {'recall@10':>9s} {'ms/query':>9s} {'MB':>7s} {'bangun s':>8s}")
for nama, rec, ms, by, tb in baris:
    print(f"{nama:42s} {rec:9.3f} {ms:9.3f} {by / 1e6:7.1f} {tb:8.1f}")
print("byte per vektor: flat", round(baris[0][3] / len(xb), 1), "| hnsw", round(baris[1][3] / len(xb), 1), "| ivfpq", round(baris[4][3] / len(xb), 1))
