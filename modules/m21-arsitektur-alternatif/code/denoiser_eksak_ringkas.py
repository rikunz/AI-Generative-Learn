"""denoiser_eksak_ringkas.py — inti denoiser eksak Bahasa Mini dalam 25 baris (cuplikan halaman M21).
[dijalankan] Python 3.12 + numpy 2.5.5, < 3 detik. Versi lengkap (semua k, urutan, sampler EB, NELBO): masked_diffusion_mini.py.
Jalankan dari folder modul: ..\\..\\.work\\venv\\Scripts\\python.exe code\\denoiser_eksak_ringkas.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "project"))
from llm_mini import bahasa_mini as bm                       # noqa: E402

lang, _ = bm.language()                                      # 120.377 kalimat Bahasa Mini v1 → peluang
L = 5
items = sorted((s, q) for s, q in lang.items() if len(s) == L)
idx = {w: i for i, w in enumerate(bm.VOCAB)}
S = np.array([[idx[w] for w in s] for s, _ in items])        # (4116, 5) id token
p = np.array([q for _, q in items])
p /= p.sum()                                                 # p(x | L = 5)


def marg(rev):                                               # denoiser eksak: marginal tiap posisi tertutup
    m = np.ones(len(p), bool)
    for i, w in rev.items():
        m &= S[:, i] == idx[w]
    Z = p[m].sum()
    return {i: np.bincount(S[m, i], weights=p[m], minlength=len(bm.VOCAB)) / Z
            for i in range(L) if i not in rev}


mg = marg({})
print(S.shape, [round(float(mg[i].max()), 4) for i in range(L)])     # keyakinan tiap posisi
print({bm.VOCAB[j]: round(float(mg[0][j]), 4) for j in np.argsort(-mg[0], kind="stable")[:3]})
# buka kelima posisi dalam SATU langkah, saling bebas: P(sah) = Σ_s Π_i m_i(s_i)
print(round(float(sum(np.prod([mg[i][s[i]] for i in range(L)]) for s in S)), 6))
print({i: round(float(m.max()), 4) for i, m in marg({0: "hewan"}).items()})
