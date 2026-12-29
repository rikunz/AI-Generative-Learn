"""bahasa_mini_angka.py — angka eksak Bahasa Mini v1 yang dipakai halaman M03.

[dijalankan] Python 3.12.10 di .work/venv, 24 Des 2026 (±15 detik). Enumerasi dan hitungan, bukan training.

Memakai project/llm_mini/bahasa_mini.py (kembar TXT.mini di browser) dan code/ngram_lm.py:
1. chain rule: peluang bersyarat token demi token untuk kalimat contoh;
2. ukuran bahasa, entropy rate eksak, lantai perplexity per token dan per karakter;
3. jumlah prefiks berbeda per kedalaman (ledakan jalur pohon);
4. F_n: entropy bersyarat n-gram ideal (data tak hingga);
5. KL(kebenaran || KN orde n) untuk beberapa awalan (lab-prediksi-berikutnya).

Jalankan dari folder modul:
    ../../.work/venv/Scripts/python.exe code/bahasa_mini_angka.py
"""
from __future__ import annotations

import math
import pathlib
import sys
import time
from collections import defaultdict

ROOT = pathlib.Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "project"))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from llm_mini import bahasa_mini as bm  # noqa: E402
from ngram_lm import NGramLM  # noqa: E402

t0 = time.time()
LANG, _ = bm.language()  # dict: tuple(token…) → peluang kalimat (tanpa </s>)
L2 = math.log(2)


def jalur(kalimat: str):
    toks = kalimat.split() + ["</s>"]
    pre, langkah = [], []
    for t in toks:
        p = bm.next_dist(pre).get(t, 0.0)
        langkah.append((t, p))
        pre.append(t)
    P = math.prod(p for _, p in langkah)
    return langkah, P


print("# 1. chain rule (peluang eksak token demi token)")
for k in ["budi makan nasi .", "kucing yang makan nasi itu mengeong .", "dua tambah tiga sama dengan lima .",
          "hewan budi adalah anjing .", "budi membeli buku . dia membaca buku itu ."]:
    langkah, P = jalur(k)
    print(f"{k:42s} P = {P:.9f}  ln P = {math.log(P):.6f}  log2 P = {math.log2(P):.6f}")
    print("   ", "; ".join(f"{t} {p:.6f}" for t, p in langkah))
d = bm.next_dist(["budi", "membeli"])
print("P(· | budi membeli):", {w: round(p, 4) for w, p in sorted(d.items(), key=lambda x: -x[1])})

print("\n# 2. ukuran bahasa dan entropy rate eksak")
H = -sum(p * math.log(p) for p in LANG.values())
EL = sum(p * (len(s) + 1) for s, p in LANG.items())
EC = sum(p * (len(" ".join(s)) + 1) for s, p in LANG.items())  # karakter + satu akhir baris
print(f"kalimat berbeda = {len(LANG)}; Σp = {sum(LANG.values()):.12f}")
print(f"H(kalimat) = {H:.6f} nat = {H / L2:.6f} bit; setara {2 ** (H / L2):.1f} kalimat seragam")
print(f"E[token terprediksi] = {EL:.6f}; entropy rate = {H / EL:.6f} nat = {H / EL / L2:.6f} bit/token; PPL lantai = {math.exp(H / EL):.6f}")
print(f"E[karakter] = {EC:.6f}; lantai = {H / L2 / EC:.6f} bit/karakter; PPL per karakter = {2 ** (H / L2 / EC):.4f}")
print("entropy_rate() di bahasa_mini.py:", bm.entropy_rate())
for n, seed in [(20000, 1), (2000, 2), (20000, 2)]:  # estimasi Monte Carlo: rata-rata surprisal sampel
    sam = bm.corpus(n, seed)
    mc = sum(-math.log(LANG[tuple(s)]) for s in sam) / sum(len(s) + 1 for s in sam)
    print(f"MC corpus({n}, {seed}): {mc:.6f} nat/token ({100 * (mc / (H / EL) - 1):+.3f}% dari nilai eksak)")

print("\n# 3. jumlah prefiks berbeda per kedalaman t (token sesudah <s>, termasuk </s>)")
pref = [set() for _ in range(12)]
for s in LANG:
    t = list(s) + ["</s>"]
    for k in range(1, len(t) + 1):
        pref[k].add(tuple(t[:k]))
print([len(pref[k]) for k in range(1, 12)])

print("\n# 4. F_n ideal (entropy bersyarat token berikutnya diberi n−1 token sebelumnya, data tak hingga)")
for n in range(1, 9):
    m = defaultdict(float)
    for s, p in LANG.items():
        t = ["<s>"] * (n - 1) + list(s) + ["</s>"]
        for i in range(n - 1, len(t)):
            m[(tuple(t[i - n + 1:i]), t[i])] += p
    mh = defaultdict(float)
    for (h, w), v in m.items():
        mh[h] += v
    F = -sum(v * math.log(v / mh[h]) for (h, w), v in m.items()) / EL
    print(f"n = {n}: F_n = {F:.6f} nat = {F / L2:.4f} bit, PPL {math.exp(F):.3f}, konteks mungkin di bahasa {len(mh)}")

print("\n# 5. KL(kebenaran || KN orde n), bit; latih corpus(20000, 1), d = 0,75, V = 87")
train = bm.corpus(20000, 1)
lms = {n: NGramLM(n, "kn").fit(train, bm.VOCAB) for n in range(1, 6)}
for awal in ["", "kucing yang makan nasi itu", "budi membeli buku . dia", "budi membeli buku . dia melihat",
             "tiga tambah empat sama dengan", "hewan budi adalah", "sari tinggal di", "budi pergi"]:
    pre = awal.split()
    truth = bm.next_dist(pre)
    kls = []
    for n, lm in lms.items():
        kls.append(sum(p * math.log2(p / lm.prob(w, pre)) for w, p in truth.items() if p > 0))
    top4 = max(truth, key=truth.get)
    print(f"<s> {awal:34s} KL1..5 = {[round(x, 4) for x in kls]}  benar: {top4} {truth[top4]:.4f}  KN-4: {lms[4].prob(top4, pre):.4f}")
print(f"\nwaktu {time.time() - t0:.1f} s")
