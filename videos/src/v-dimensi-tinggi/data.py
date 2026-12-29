"""Hitungan untuk video v-dimensi-tinggi -> data.js (window.DATA). Jalankan ulang hanya bila isinya diubah (beberapa detik, ±250 MB):

  .work/venv/Scripts/python.exe -X utf8 videos/src/v-dimensi-tinggi/data.py

Simulasinya sama persis dengan tabel "Hasil simulasi" di M02 (modules/m02-vektor-ruang/code/vektor_dasar.py, simulasi_cos):
2.000 vektor Gaussian dari default_rng(20261224 + d), lalu cosine semua 1.999.000 pasangannya.
"""
import json
import math
from pathlib import Path

import numpy as np

N, BIN, KIPAS = 2000, 100, 240
out = {"N": N, "pasangan": N * (N - 1) // 2, "bin": BIN, "d": {}}
for d in (2, 3, 10, 100, 768):
    X = np.random.default_rng(20261224 + d).standard_normal((N, d))
    U = X / np.sqrt((X * X).sum(1))[:, None]
    G = U @ U.T
    c = G[np.triu_indices(N, 1)]
    a = np.abs(c)
    sudut0 = np.degrees(np.arccos(np.clip(G[0, 1:], -1, 1)))  # sudut panah ke-0 terhadap panah 1, 2, ...
    r = {
        "sd": round(float(c.std()), 6),
        "dekat": round(float((a < 0.1).mean()), 6),  # bagian pasangan dengan |cos| < 0,1 (sudut 84,3-95,7 derajat)
        "lewat02": int((a >= 0.2).sum()),
        "maks": round(float(a.max()), 6),
        "sudutMin": round(math.degrees(math.acos(min(1.0, float(a.max())))), 2),
        "hist": [round(float(v), 6) for v in np.histogram(np.clip(c, -1, 1), bins=BIN, range=(-1, 1))[0] / c.size],
        "kipas": [round(float(v), 1) for v in np.sort(sudut0[:KIPAS])],
    }
    if d == 2:
        r["lempar"] = [round(float(v), 1) for v in sudut0[:12]]
    if d == 768:  # dua panah pertama (untuk "768 angka"), dan panah acak pertama yang angka pertamanya seukuran wajar 1/akar(d)
        k = int(np.argmax(np.abs(U[:, 0] * math.sqrt(d) - 1) < 0.02))
        r |= {"u0": [round(float(v), 3) for v in U[0]], "u1": [round(float(v), 3) for v in U[1]], "cos01": round(float(G[0, 1]), 4), "wakil": k, "uw": [round(float(v), 4) for v in U[k]]}
    out["d"][str(d)] = r
    print(d, {k: v for k, v in r.items() if not isinstance(v, list)}, r.get("lempar", ""), r["uw"][:8] if "uw" in r else "")
f = Path(__file__).with_name("data.js")
f.write_text("// Dibuat data.py. Jangan diedit manual.\nwindow.DATA = " + json.dumps(out, separators=(",", ":")) + ";\n", encoding="utf-8", newline="\n")
print(f, f.stat().st_size, "byte")
