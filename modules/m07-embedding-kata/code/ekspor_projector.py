"""Ekspor vektor kata ke TensorBoard Embedding Projector.  [dijalankan]

Menulis dua bentuk:
  1. log TensorBoard lewat SummaryWriter.add_embedding → buka dengan `tensorboard --logdir <out>` lalu tab "Projector";
  2. dua berkas TSV polos (vektor dan metadata) untuk diunggah ke https://projector.tensorflow.org/ (tombol "Load").
Sumber vektor: aset kursus (6.000 kata, 100 dimensi) lewat eksplorasi_vektor.muat_aset.

Pemakaian (dari folder modul):
  python code/ekspor_projector.py --lang en --out runs/m07
"""
from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eksplorasi_vektor import muat_aset  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--lang", choices=["en", "id"], default="en")
    ap.add_argument("--out", default="runs/m07")
    ap.add_argument("--n", type=int, default=6000, help="jumlah kata (urut frekuensi)")
    a = ap.parse_args()
    import torch
    from torch.utils.tensorboard import SummaryWriter
    torch.set_num_threads(4)
    asset, words, ix, X, E = muat_aset(a.lang)
    cat = ["-"] * len(words)
    for c, ids in asset["cat"].items():                 # kategori pertama menang, sama dengan lab
        for i in ids:
            if cat[i] == "-":
                cat[i] = c
    n = min(a.n, len(words))
    meta = [[words[i], cat[i]] for i in range(n)]
    w = SummaryWriter(a.out)
    w.add_embedding(torch.from_numpy(X[:n].copy()), metadata=meta, metadata_header=["kata", "kategori"], tag=f"wordvec_{a.lang}")
    w.close()
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, f"tensors_{a.lang}.tsv"), "w", encoding="utf8") as f:
        for i in range(n):
            f.write("\t".join(f"{v:.5f}" for v in X[i]) + "\n")
    with open(os.path.join(a.out, f"metadata_{a.lang}.tsv"), "w", encoding="utf8") as f:
        f.write("kata\tkategori\n" + "".join(f"{x}\t{y}\n" for x, y in meta))
    files = sorted(os.path.relpath(os.path.join(r, x), a.out).replace("\\", "/") for r, _, fs in os.walk(a.out) for x in fs if not x.startswith("events"))
    print(f"{n} vektor x {X.shape[1]} dimensi ditulis ke {a.out}:")
    for x in files:
        print("  " + x)
    print(open(os.path.join(a.out, "projector_config.pbtxt"), encoding="utf8").read().strip())
