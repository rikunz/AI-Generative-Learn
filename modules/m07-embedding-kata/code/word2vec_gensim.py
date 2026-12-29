"""word2vec dengan gensim pada Bahasa Mini.  [smoke ≤ 60 detik]

Model mainan (76 kata, 16 dimensi, ±1 detik), bukan training sungguhan. Perhatikan argumen yang WAJIB diubah dari
default gensim untuk korpus kecil: sg=1 (default 0 = CBOW) dan min_count=1 (default 5 membuang kata jarang).
Pemakaian (dari folder modul):  python code/word2vec_gensim.py
"""
import os
import sys
import time

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "project")))
from gensim.models import Word2Vec  # noqa: E402

from llm_mini.bahasa_mini import corpus  # noqa: E402

sents = [[t for t in s if t not in (".", "</s>")] for s in corpus(20000, 1)]
t0 = time.time()
m = Word2Vec(sentences=sents, vector_size=16, window=2, min_count=1, sg=1,
             negative=5, sample=1e-3, epochs=5, seed=1, workers=1)
print(f"{time.time() - t0:.2f} s; {len(m.wv)} kata; parameter {2 * len(m.wv) * 16}")
print([(w, round(s, 3)) for w, s in m.wv.most_similar("kucing", topn=5)])
print([(w, round(s, 3)) for w, s in m.wv.most_similar(positive=["mengeong", "anjing"], negative=["kucing"], topn=3)])
