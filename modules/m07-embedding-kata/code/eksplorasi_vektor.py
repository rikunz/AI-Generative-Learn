"""Tetangga, analogi, bias, dan polisemi pada vektor kata siap pakai.  [dijalankan]

Membaca aset kursus langsung (assets/models/wordvec-en.js dan assets/models/sa/wordvec-id.js), jadi data tidak
diduplikasi: 6.000 kata, 100 dimensi hasil PCA dari GloVe 6B 300d / fastText cc.id.300, int8 per vektor.
Semua hitungan memakai numpy saja dan selesai dalam beberapa detik di CPU.

Pemakaian (dari folder modul atau root kursus):
  python code/eksplorasi_vektor.py                    # ringkasan EN dan ID
  python code/eksplorasi_vektor.py --lang id --kata kucing --analogi raja pria wanita
  python code/eksplorasi_vektor.py --full             # GloVe 100d utuh via gensim.downloader (unduh 134 MB sekali; set GENSIM_DATA_DIR)
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import sys

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
ASET = {"en": os.path.join(ROOT, "assets", "models", "wordvec-en.js"),
        "id": os.path.join(ROOT, "assets", "models", "sa", "wordvec-id.js")}


def muat_aset(lang: str):
    """Ambil objek JSON dari pembungkus skrip klasik, lalu dekuantisasi: x = q · s (s per vektor)."""
    src = open(ASET[lang], encoding="utf8").read()
    a = json.loads(src[src.index("] = ") + 4: src.rindex(";\n})();")])
    q = np.frombuffer(base64.b64decode(a["q"]), dtype=np.int8).reshape(a["n"], a["d"]).astype(np.float32)
    s = np.frombuffer(base64.b64decode(a["scale"]), dtype=np.float32)
    X = q * s[:, None] / a.get("scaleDiv", 1)
    E = X / np.linalg.norm(X, axis=1, keepdims=True)           # baris satuan: cosine = dot product
    words = a["words"].split("\n")
    return a, words, {w: i for i, w in enumerate(words)}, X, E


def tetangga(E, words, ix, w, k=10):
    s = E @ E[ix[w]]
    s[ix[w]] = -np.inf                                         # kecualikan kata itu sendiri
    top = np.argsort(-s)[:k]
    return [(words[i], round(float(s[i]), 4)) for i in top]


def analogi(E, words, ix, a, b, c, metode="add", k=5, kecualikan=True):
    """a : b :: c : ?  →  target b − a + c. 3CosAdd = cosine ke target; 3CosMul = Levy & Goldberg (2014)."""
    va, vb, vc = E[ix[a]], E[ix[b]], E[ix[c]]
    if metode == "add":
        t = vb - va + vc
        s = E @ (t / np.linalg.norm(t))
    else:
        s = ((E @ vb + 1) / 2) * ((E @ vc + 1) / 2) / ((E @ va + 1) / 2 + 1e-3)
    if kecualikan:
        s[[ix[a], ix[b], ix[c]]] = -np.inf
    top = np.argsort(-s)[:k]
    return [(words[i], round(float(s[i]), 4)) for i in top], s


def peringkat(s, ix, w):
    return int((s > s[ix[w]]).sum()) + 1


def arah_gender(E, ix, pasangan):
    D = np.array([E[ix[m]] - E[ix[f]] for m, f in pasangan])
    g = D.mean(0)
    C = []
    for m, f in pasangan:                                       # komponen utama selisih terpusat (Bolukbasi dkk. 2016)
        mid = (E[ix[m]] + E[ix[f]]) / 2
        C += [E[ix[m]] - mid, E[ix[f]] - mid]
    S = np.linalg.svd(np.array(C), compute_uv=False)
    return g / np.linalg.norm(g), (S ** 2 / (S ** 2).sum())[:3]


def weat(E, ix, X, Y, A, B):
    sfn = lambda w: np.mean([E[ix[w]] @ E[ix[a]] for a in A]) - np.mean([E[ix[w]] @ E[ix[b]] for b in B])
    sx, sy = np.array([sfn(w) for w in X]), np.array([sfn(w) for w in Y])
    return float((sx.mean() - sy.mean()) / np.concatenate([sx, sy]).std(ddof=1))


PASANGAN = {
    "en": [("he", "she"), ("man", "woman"), ("his", "her"), ("king", "queen"), ("father", "mother"), ("boy", "girl"),
           ("brother", "sister"), ("son", "daughter"), ("male", "female"), ("himself", "herself")],
    "id": [("pria", "wanita"), ("laki-laki", "perempuan"), ("bapak", "ibu"), ("putra", "putri"), ("raja", "ratu"),
           ("suami", "istri"), ("kakek", "nenek"), ("paman", "bibi"), ("cowok", "cewek")],
}
DEMO = {
    "en": dict(kata=["king", "frog", "computer"], analogi=[("man", "king", "woman", "queen"), ("japan", "tokyo", "germany", "berlin"),
               ("hot", "cold", "tall", "short"), ("man", "doctor", "woman", None)],
               bias=["nurse", "homemaker", "receptionist", "engineer", "captain", "actress"],
               polisemi=[("java", "sumatra", "javascript"), ("mouse", "rat", "keyboard"), ("apple", "banana", "iphone")]),
    "id": dict(kata=["kucing", "raja", "Indonesia"], analogi=[("pria", "raja", "wanita", "ratu"), ("baca", "membaca", "tulis", "menulis"),
               ("Thailand", "Bangkok", "Malaysia", "Kuala"), ("pria", "dokter", "wanita", None)],
               bias=["perawat", "bidan", "insinyur", "sopir", "dokter", "pramugari"],
               polisemi=[("tahu", "mengetahui", "tempe"), ("bisa", "dapat", "racun"), ("genting", "gawat", "atap")]),
}


def ringkas(lang, kata=None, an=None):
    a, words, ix, X, E = muat_aset(lang)
    m = a["meta"]
    print(f"== {lang.upper()}: {m['sumber']}")
    print(f"   {a['n']} kata x {a['d']} dimensi; varians 3 komponen PCA {m['evr3']:.4f}, 100 komponen {m['evr100']:.4f}; lisensi {m['lisensi']}")
    for w in ([kata] if kata else DEMO[lang]["kata"]):
        print(f"   tetangga {w!r}: {[x for x, _ in tetangga(E, words, ix, w, 5)]}  cos#1 {tetangga(E, words, ix, w, 1)[0][1]}")
    for (p, q_, r, d) in ([tuple(an) + (None,)] if an else DEMO[lang]["analogi"]):
        top, s = analogi(E, words, ix, p, q_, r, "add")
        mul, _ = analogi(E, words, ix, p, q_, r, "mul")
        nox, _ = analogi(E, words, ix, p, q_, r, "add", kecualikan=False)
        rk = f", peringkat {d!r} = {peringkat(s, ix, d)}" if d else ""
        print(f"   {q_} - {p} + {r}: 3CosAdd {top[:3]} | 3CosMul {[x for x, _ in mul[:3]]} | tanpa pengecualian {[x for x, _ in nox[:3]]}{rk}")
    if an or kata:
        return
    g, evr = arah_gender(E, ix, PASANGAN[lang])
    print(f"   arah gender ({len(PASANGAN[lang])} pasangan): komponen pertama menjelaskan {evr[0]:.4f}; "
          + ", ".join(f"{w} {E[ix[w]] @ g:+.4f}" for w in DEMO[lang]["bias"]))
    if lang == "en":
        Xm, Yf = "john paul mike kevin steve greg jeff bill".split(), "amy joan lisa sarah diana kate ann donna".split()
        A_, B_ = "executive management professional corporation salary office business career".split(), "home parents children family cousins marriage wedding relatives".split()
        print(f"   WEAT 6 (nama laki-laki/perempuan x karier/keluarga): d = {weat(E, ix, Xm, Yf, A_, B_):.4f}")
    for w, m1, m2 in DEMO[lang]["polisemi"]:
        nb = tetangga(E, words, ix, w, 10)
        c1, c2 = E[ix[w]] @ E[ix[m1]], E[ix[w]] @ E[ix[m2]]
        kutub = sum(1 for x, _ in nb if E[ix[x]] @ E[ix[m1]] > E[ix[x]] @ E[ix[m2]])
        print(f"   polisemi {w!r}: {[x for x, _ in nb[:6]]}; cos ke {m1!r} {c1:.3f}, ke {m2!r} {c2:.3f}; {kutub}/10 tetangga lebih dekat ke {m1!r}")
    rng = np.random.default_rng(1)
    i, j = rng.integers(0, len(E), 20000), rng.integers(0, len(E), 20000)
    ok = i != j
    print(f"   rata-rata cosine 20.000 pasangan acak: {float((E[i[ok]] * E[j[ok]]).sum(1).mean()):.4f} (aset sudah terpusat oleh PCA)")


def full_glove():
    # vektor utuh 400.000 kata, 100d, dari katalog gensim-data (PDDL); unduhan 134.300.434 byte ke GENSIM_DATA_DIR
    import gensim.downloader as api
    kv = api.load("glove-wiki-gigaword-100")
    r = lambda xs: [(w, round(s, 3)) for w, s in xs]
    print(len(kv), kv.vector_size)
    print(r(kv.most_similar("king", topn=5)))
    print(r(kv.most_similar(positive=["king", "woman"], negative=["man"], topn=3)))   # kata input selalu dibuang
    print(r(kv.most_similar(positive=["doctor", "woman"], negative=["man"], topn=3)))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--lang", choices=["en", "id"])
    ap.add_argument("--kata")
    ap.add_argument("--analogi", nargs=3, metavar=("A", "B", "C"), help="a : b :: c : ?")
    ap.add_argument("--full", action="store_true")
    o = ap.parse_args()
    if o.full:
        full_glove()
        sys.exit(0)
    for L in ([o.lang] if o.lang else ["en", "id"]):
        ringkas(L, o.kata, o.analogi)
