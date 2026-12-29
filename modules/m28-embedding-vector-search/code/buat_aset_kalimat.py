"""Kemas aset kalimat-id-emb dari sidecar riset R28 (tanpa model, tanpa torch). [dijalankan]

Masukan : research/data/R28-embedding-vector-search.json -> kalimat_id_emb
          (400 kalimat tulisan sendiri, embedding int8 granite-311m, koordinat UMAP-3D dan PCA-3D, 10 query lab).
Keluaran: assets/models/kalimat-id-emb.js  (VAI.assets['kalimat-id-emb'], format vec-int8-v1 untuk VEC.unpack)
Pemeriksaan: dekode int8 -> float, normalisasi L2, lalu tetangga 'kuliner-00-asli' dan agregat tetangga-1
harus sama dengan vektor uji riset §7.1.
Jalankan dari folder modul:  python code/buat_aset_kalimat.py
"""
import base64
import json
import os
import sys

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
SIDE = os.path.join(ROOT, "research", "data", "R28-embedding-vector-search.json")
OUT = os.path.join(ROOT, "assets", "models", "kalimat-id-emb.js")

S = json.load(open(SIDE, encoding="utf-8"))["kalimat_id_emb"]
kal = S["kalimat"]
n, d = len(kal), S["model"]["dimensi"]


def dekode(b64, skala):
    """x = q * s / 127 (float32), lalu normalisasi L2 — resep format aset (R28 §7)."""
    q = np.frombuffer(base64.b64decode(b64), dtype=np.int8).reshape(len(skala), d)
    X = q.astype(np.float32) * (np.array(skala, dtype=np.float32)[:, None] / 127.0)
    return X / np.linalg.norm(X, axis=1, keepdims=True)


X = dekode(S["emb_int8_b64"], S["emb_skala"])
Q = dekode(S["query_lab_emb_int8_b64"], S["query_lab_emb_skala"])
assert X.shape == (400, 768) and Q.shape == (10, 768)

# --- cek vektor uji riset §7.1 ---
pos = {k["id"]: i for i, k in enumerate(kal)}
Sx = X @ X.T
np.fill_diagonal(Sx, -np.inf)
i0 = pos["kuliner-00-asli"]
top = np.argsort(-Sx[i0], kind="stable")[:4]
print("kuliner-00-asli ->", [(kal[j]["varian"], round(float(Sx[i0, j]), 4)) for j in top])
nn1 = {}
for k in kal:
    if k["varian"] != "asli":
        continue
    j = int(np.argmax(Sx[pos[k["id"]]]))
    kunci = kal[j]["varian"] if kal[j]["kelompok"] == k["kelompok"] else "lain"
    nn1[kunci] = nn1.get(kunci, 0) + 1
print("tetangga-1 dari 80 kalimat asli:", nn1)
assert nn1 == {"negasi": 60, "ganti": 18, "parafrasa": 1, "inggris": 1}, nn1

ringkas = lambda arr, nd: [round(float(v), nd) for r in arr for v in r]
aset = {
    "format": "kalimat-id-emb-v1",
    "meta": {
        "sumber": S["_sumber"], "tanggal": S["_tanggal"], "lisensi_teks": S["_lisensi_teks"],
        "model": S["model"], "format_embedding": S["format_embedding"], "struktur": S["struktur"],
        "umap_param": S["umap_param"], "pca_var_3": S["pca_var_3"], "tetangga10_bertahan": S["tetangga10_bertahan"],
        "dikemas": "builder M28, modules/m28-embedding-vector-search/code/buat_aset_kalimat.py, 2026-12-25",
    },
    "kalimat": kal,
    "emb": {"format": "vec-int8-v1", "n": n, "d": d, "q": S["emb_int8_b64"], "scale": S["emb_skala"], "scaleDiv": 127,
            "words": [k["id"] for k in kal]},
    "umap3": ringkas(S["koord_umap3"], 3),
    "pca3": ringkas(S["koord_pca3"], 4),
    "query_lab": S["query_lab"],
    "qemb": {"format": "vec-int8-v1", "n": len(S["query_lab"]), "d": d, "q": S["query_lab_emb_int8_b64"],
             "scale": S["query_lab_emb_skala"], "scaleDiv": 127, "words": S["query_lab"]},
}
kepala = ("/* kalimat-id-emb — 400 kalimat Indonesia tulisan sendiri (8 topik + polisemi; varian asli, parafrasa, negasi, Inggris, ganti)\n"
          "   + embedding int8 granite-embedding-311m-multilingual-r2 + koordinat UMAP-3D dan PCA-3D + 10 query lab.\n"
          "   Dikemas builder M28 dari sidecar riset R28 (code/buat_aset_kalimat.py), 25 Des 2026. Rincian: kalimat-id-emb.NOTICE.md.\n"
          "   Baca embedding: VEC.unpack(asset.emb), VEC.unpack(asset.qemb). */\n")
isi = json.dumps(aset, ensure_ascii=False, separators=(",", ":"))
with open(OUT, "w", encoding="utf-8", newline="\n") as f:
    f.write(kepala)
    f.write("(function () { var V = (window.VAI = window.VAI || {}); V.assets = V.assets || {};\n")
    f.write("V.assets['kalimat-id-emb'] = " + isi + ";\n})();\n")
print("tulis", os.path.relpath(OUT, ROOT), f"{os.path.getsize(OUT) / 1000:.1f} kB")
