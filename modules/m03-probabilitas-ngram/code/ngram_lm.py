"""ngram_lm.py — language model n-gram: hitung, MLE, add-k, Kneser–Ney terinterpolasi, perplexity, sampling (M03).

[dijalankan] Python 3.12.10 di .work/venv, 24 Des 2026. Menghitung frekuensi, bukan melatih jaringan saraf.

Konvensi (sama dengan TXT.ngram di assets/js/lib/txt.js dan SLP3 Lampiran C):
- padding: n−1 token <s> di depan, satu </s> di belakang; <s> tidak pernah diprediksi, </s> diprediksi;
- KN terinterpolasi: orde tertinggi memakai hitungan biasa, orde lebih rendah memakai continuation count,
  dasar rekursi (unigram) diinterpolasi dengan seragam 1/V (persamaan C.11); diskon d = 0,75;
- perplexity menghitung </s> dalam N, tidak menghitung <s>.

Jalankan dari folder modul:
    ../../.work/venv/Scripts/python.exe code/ngram_lm.py                 # korpus mini + assert
    ../../.work/venv/Scripts/python.exe code/ngram_lm.py --bahasa-mini   # tabel PPL Bahasa Mini (±20 detik)
    ../../.work/venv/Scripts/python.exe code/ngram_lm.py --sampel        # sampel MLE: valid dan salinan
    ../../.work/venv/Scripts/python.exe code/ngram_lm.py --nltk-check    # paritas dengan nltk KneserNeyInterpolated
"""
from __future__ import annotations

import math
import pathlib
import sys
import time
from collections import Counter

BOS, EOS = "<s>", "</s>"


class NGramLM:
    def __init__(self, n: int, smoothing: str = "kn", k: float = 1.0, d: float = 0.75):
        assert n >= 1 and smoothing in ("mle", "addk", "kn")
        self.n, self.smoothing, self.k, self.d = n, smoothing, k, d

    def _pad(self, sent):
        return [BOS] * (self.n - 1) + list(sent) + [EOS]

    def fit(self, sents, vocab=None):
        n = self.n
        self.c = [None] + [Counter() for _ in range(n)]  # c[k][k-gram] = hitungan
        for s in sents:
            t = self._pad(s)
            for k in range(1, n + 1):
                for i in range(len(t) - k + 1):
                    g = tuple(t[i:i + k])
                    if g[-1] != BOS:  # <s> tidak pernah diprediksi
                        self.c[k][g] += 1
        seen = {g[0] for g in self.c[1]}
        self.vocab = sorted((seen | set(vocab or ())) - {BOS})  # token yang bisa diprediksi
        self.V = len(self.vocab)
        self.tot, self.typ = self._totals(self.c, range(1, n + 1))
        self.cc = [None] + [Counter() for _ in range(n)]  # cc[k][g] = N1+(• g): banyak konteks kiri berbeda
        for k in range(2, n + 1):
            for g in self.c[k]:
                self.cc[k - 1][g[1:]] += 1
        self.ctot, self.ctyp = self._totals(self.cc, range(1, n))
        return self

    def _totals(self, table, orders):
        tot = [None] + [Counter() for _ in range(self.n)]
        typ = [None] + [Counter() for _ in range(self.n)]
        for k in orders:
            for g, v in table[k].items():
                tot[k][g[:-1]] += v  # Σ_w C(h w)
                typ[k][g[:-1]] += 1  # |{w : C(h w) > 0}|
        return tot, typ

    def prob(self, w, ctx):
        ctx = tuple(([BOS] * (self.n - 1) + list(ctx))[-(self.n - 1):]) if self.n > 1 else ()
        if self.smoothing == "mle":
            t = self.tot[self.n][ctx]
            return self.c[self.n][ctx + (w,)] / t if t else 0.0
        if self.smoothing == "addk":
            return (self.c[self.n][ctx + (w,)] + self.k) / (self.tot[self.n][ctx] + self.k * self.V)
        return self._kn(w, ctx, top=True)

    def _kn(self, w, ctx, top):
        k = len(ctx) + 1
        if top:
            c, tot, typ = self.c[k][ctx + (w,)], self.tot[k][ctx], self.typ[k][ctx]
        else:
            c, tot, typ = self.cc[k][ctx + (w,)], self.ctot[k][ctx], self.ctyp[k][ctx]
        if k == 1:  # SLP3 Lampiran C (C.11): interpolasi dengan seragam 1/V
            return max(c - self.d, 0) / tot + self.d * typ / tot / self.V
        if tot == 0:  # konteks belum pernah terlihat: turun orde
            return self._kn(w, ctx[1:], top=False)
        lam = self.d * typ / tot  # massa yang didiskon, dibagi ke orde lebih rendah
        return max(c - self.d, 0) / tot + lam * self._kn(w, ctx[1:], top=False)

    def perplexity(self, sents):
        nll, N = 0.0, 0
        for s in sents:
            t = self._pad(s)
            for i in range(self.n - 1, len(t)):  # </s> dihitung, <s> tidak
                p = self.prob(t[i], t[i - self.n + 1:i] if self.n > 1 else ())
                if p == 0.0:
                    return math.inf
                nll -= math.log(p)
                N += 1
        return math.exp(nll / N)

    def zero_fraction(self, sents):
        """Proporsi token uji yang berpeluang 0 menurut model (untuk MLE)."""
        nol = N = 0
        for s in sents:
            t = self._pad(s)
            for i in range(self.n - 1, len(t)):
                nol += self.prob(t[i], t[i - self.n + 1:i] if self.n > 1 else ()) == 0.0
                N += 1
        return nol / N

    def sample(self, rng, max_len=30):
        """Sampling berulang dari P(· | konteks) sampai </s>. rng: objek dengan uniform() (mulberry32 kursus).
        Aturan pilih sama dengan TXT.ngram.sample: kumulatif menurut urutan vocab, ambil indeks pertama dengan acc > u·S."""
        hist, out = [BOS] * (self.n - 1), []
        for _ in range(max_len):
            ctx = tuple(hist[-(self.n - 1):]) if self.n > 1 else ()
            ps = [self.prob(w, ctx) for w in self.vocab]
            x, acc, j = rng.uniform() * sum(ps), 0.0, 0
            for j, pv in enumerate(ps):
                acc += pv
                if acc > x:
                    break
            w = self.vocab[j]
            if w == EOS:
                break
            out.append(w)
            hist.append(w)
        return out

    def stats(self):
        return {"orde": self.n, "konteks_unik": len(self.tot[self.n]), "ngram_unik": len(self.c[self.n]),
                "konteks_mungkin": self.V ** (self.n - 1), "V": self.V}


def demo_korpus_mini():
    korpus = [s.split() for s in ["budi makan sate ayam", "sari makan sate ayam", "dewi makan sate ayam",
                                  "budi melihat kucing", "kucing tidur"]]
    kn2 = NGramLM(2, "kn").fit(korpus)
    assert abs(kn2.prob("kucing", ["melihat"]) - 0.35) < 1e-12
    assert abs(kn2.prob("ayam", ["melihat"]) - 0.05) < 1e-12
    assert abs(kn2.prob("makan", ["melihat"]) - 0.15) < 1e-12 and abs(kn2.prob(EOS, ["melihat"]) - 0.15) < 1e-12
    assert abs(sum(kn2.prob(w, ["melihat"]) for w in kn2.vocab) - 1) < 1e-12
    add1 = NGramLM(2, "addk", k=1).fit(korpus)
    assert abs(add1.prob("kucing", ["melihat"]) - 2 / 11) < 1e-12
    kn3 = NGramLM(3, "kn").fit(korpus)
    assert abs(kn3.prob("ayam", ["makan", "sate"]) - 0.825) < 1e-12
    assert abs(kn3.prob("kucing", ["budi", "melihat"]) - 0.5125) < 1e-12
    assert abs(kn3.prob("tidur", ["<s>", "kucing"]) - 0.38125) < 1e-12
    assert abs(kn3.prob(EOS, ["melihat", "kucing"]) - 0.45625) < 1e-12
    mle = NGramLM(2, "mle").fit(korpus)
    print("P(w | melihat):", {w: round(kn2.prob(w, ["melihat"]), 4) for w in kn2.vocab})
    print("continuation N1+(• w):", dict(sorted(kn2.cc[1].items())))
    uji = [s.split() for s in ["sari melihat kucing", "dewi makan sate ayam"]]
    print("PPL uji  MLE:", mle.perplexity(uji), " add-1:", round(add1.perplexity(uji), 4), " KN:", round(kn2.perplexity(uji), 4))
    print("statistik trigram:", kn3.stats())
    print("ngram_lm: semua assert lolos")


def _bahasa_mini():
    root = pathlib.Path(__file__).resolve().parents[3]
    sys.path.insert(0, str(root / "project"))
    from llm_mini import bahasa_mini as bm

    return bm


def tabel_bahasa_mini():
    bm = _bahasa_mini()
    t0 = time.time()
    train, test = bm.corpus(20000, 1), bm.corpus(2000, 2)
    vocab = bm.VOCAB  # 88 token; tanpa <s> → V = 87
    print(f"latih corpus(20000, 1): {sum(len(s) + 1 for s in train)} token terprediksi; uji corpus(2000, 2): {sum(len(s) + 1 for s in test)}")
    print("orde | KN d=0,75 | add-1 | add-0,1 | add-0,01 | token uji MLE=0 | PPL latih KN | konteks unik | n-gram unik")
    for n in range(1, 6):
        lm = NGramLM(n, "kn").fit(train, vocab)
        row = [lm.perplexity(test)]
        for k in (1.0, 0.1, 0.01):
            lm.smoothing, lm.k = "addk", k
            row.append(lm.perplexity(test))
        lm.smoothing = "mle"
        nol = lm.zero_fraction(test)
        lm.smoothing = "kn"
        latih = lm.perplexity(train[:2000])
        st = lm.stats()
        print(f"{n:4d} | {row[0]:9.3f} | {row[1]:5.3f} | {row[2]:7.3f} | {row[3]:8.3f} | {100 * nol:14.2f}% | {latih:12.3f} | {st['konteks_unik']:12d} | {st['ngram_unik']:11d}")
    print(f"lantai (entropy rate eksak v1): PPL {math.exp(bm.ENTROPY_RATE_NATS):.4f}; V = {lm.V}; waktu {time.time() - t0:.1f} s")


def sampel_bahasa_mini(per_orde=1000, seed=7):
    bm = _bahasa_mini()
    from llm_mini.rng import Rng

    train = bm.corpus(20000, 1)
    ada = {" ".join(s) for s in train}
    print(f"sampel MLE {per_orde} kalimat per orde, rng mulberry32 seed {seed} (satu rng per orde)")
    for n in range(1, 6):
        lm = NGramLM(n, "mle").fit(train, bm.VOCAB)
        rng = Rng(seed)
        valid = salin = 0
        contoh = []
        for i in range(per_orde):
            s = lm.sample(rng, 30)
            valid += bm.logprob(s + [EOS]) > -math.inf
            salin += " ".join(s) in ada
            if i < 3:
                contoh.append(" ".join(s))
        print(f"orde {n}: valid {100 * valid / per_orde:.1f}%  salinan persis korpus latih {100 * salin / per_orde:.1f}%  contoh {contoh}")


def nltk_check():
    from nltk.lm import KneserNeyInterpolated
    from nltk.lm.preprocessing import padded_everygram_pipeline
    from nltk.util import everygrams

    korpus = [s.split() for s in ["budi makan sate ayam", "sari makan sate ayam", "dewi makan sate ayam",
                                  "budi melihat kucing", "kucing tidur"]]
    for n, kasus in [(2, [("kucing", ["melihat"]), ("ayam", ["melihat"]), ("makan", ["melihat"]), (EOS, ["melihat"])]),
                     (3, [("ayam", ["makan", "sate"]), ("kucing", ["budi", "melihat"]), ("tidur", [BOS, "kucing"]), (EOS, ["melihat", "kucing"])])]:
        # everygram buatan sendiri: padding n−1 <s> + satu </s>, dan seperti NGramLM tanpa gram yang berakhir <s>
        # (unigram '<s>', bigram '<s> <s>'); bukan padded_everygram_pipeline
        data = [[g for g in everygrams([BOS] * (n - 1) + s + [EOS], max_len=n) if g[-1] != BOS] for s in korpus]
        vocab = sorted({w for s in korpus for w in s} | {BOS, EOS})
        ref = KneserNeyInterpolated(order=n, discount=0.75)
        ref.fit(data, vocab)
        ours = NGramLM(n, "kn").fit(korpus)
        for w, ctx in kasus:
            print(f"n={n} P({w} | {' '.join(ctx)}): NGramLM {ours.prob(w, ctx):.6f}  nltk {ref.score(w, ctx):.6f}")
    tr, vb = padded_everygram_pipeline(3, korpus)
    lm = KneserNeyInterpolated(order=3, discount=0.75)
    lm.fit(tr, vb)
    print(f"padded_everygram_pipeline(3): P(</s> | melihat kucing) = {lm.score(EOS, ['melihat', 'kucing']):.6f} (menambah n−1 </s>)")
    print("default discount nltk:", KneserNeyInterpolated(order=2).estimator.discount, "· len(vocab) =", len(lm.vocab))


if __name__ == "__main__":
    demo_korpus_mini()
    if "--bahasa-mini" in sys.argv:
        tabel_bahasa_mini()
    if "--sampel" in sys.argv:
        sampel_bahasa_mini()
    if "--nltk-check" in sys.argv:
        nltk_check()
