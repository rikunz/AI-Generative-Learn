r"""Harness evaluasi mini: perplexity, akurasi pilihan ganda lewat logprob, interval kepercayaan, uji berpasangan.

Pemilik: M40 Evaluasi · rancangan: research/R40-evaluasi.md §2.6, §3.5, §4.7, §11.2.
Diisi builder M40 (26 Des 2026) dari stub orchestrator. Nama dan signature publik stub (``wilson``, ``evaluate``)
tidak diubah karena dipakai M46 (gerbang evaluasi). Tambahan publik: ``z_value``, ``wald``, ``stderr_lm_eval``,
``mcnemar_p``, ``diff_ci``, ``paired_diff``, ``sample_size``, ``mde``, ``bootstrap_ci``, ``perplexity``,
``mc_accuracy``, adaptor logprob (``NGram``, ``oracle_logprob_fn``, ``gpt_logprob_fn``) dan ``soal_bahasa_mini``.

Tingkat verifikasi:
  [dijalankan] ``python -m llm_mini.eval`` pada oracle + n-gram Bahasa Mini (non-neural, ±2 detik).
  [smoke]      modules/m40-evaluasi/code/test_eval.py: GPT mini berbobot ACAK (tidak dilatih) → PPL di kisaran
               ukuran vocab, akurasi pilihan ganda di sekitar tebakan acak.
Dependensi: pustaka standar + numpy; torch hanya di dalam ``gpt_logprob_fn``. Tanpa scipy (FOUNDATION-SPEC §3.4):
kuantil normal dari ``statistics.NormalDist``, binomial eksak dari ``math.comb``. Rumus interval sama dengan SIM.ci
di JavaScript (assets/js/lib/sim.js); ECE memakai calibration.py milik M30.

Kontrak ``logprob_fn`` (sama dengan permintaan ``loglikelihood`` di lm-eval):
    logprob_fn(context: list[int], continuation: list[int]) -> float   # Σ log p(continuation | context), nat

Contoh::

    >>> wilson(24, 78)
    (0.2163..., 0.4171...)
    >>> paired_diff([1, 0, 1, 1], [1, 1, 0, 0])["b"], paired_diff([1, 0, 1, 1], [1, 1, 0, 0])["c"]
    (2, 1)
    >>> sample_size(0.70, 0.01)            # selisih 1 poin, α 0,05, power 0,8, tak berpasangan
    32644
"""
from __future__ import annotations

import math
from collections import defaultdict
from statistics import NormalDist

from .rng import Rng

_N = NormalDist()


# ---------------------------------------------------------------- distribusi dan interval satu skor
def z_value(conf: float = 0.95) -> float:
    """Kuantil normal dua sisi: z = Φ⁻¹(1 − (1 − conf)/2). conf 0,95 → 1,959964."""
    return _N.inv_cdf(1 - (1 - conf) / 2)


def wald(k: int, n: int, conf: float = 0.95) -> tuple[float, float]:
    """Interval Wald p̂ ± z·√(p̂(1−p̂)/n). Terlalu sempit untuk n kecil atau p̂ dekat 0/1 (pakai ``wilson``)."""
    p = k / n
    h = z_value(conf) * math.sqrt(p * (1 - p) / n)
    return p - h, p + h


def wilson(k: int, n: int, conf: float = 0.95) -> tuple[float, float]:
    """Interval skor Wilson untuk proporsi k/n (stub M40; dipakai M46).

    (p̂ + z²/2n ± z·√(p̂(1−p̂)/n + z²/4n²)) / (1 + z²/n), dijepit ke [0, 1].
    Tetap bermakna pada p̂ = 0 atau 1 dan pada n kecil, tempat Wald gagal.
    """
    if n <= 0:
        raise ValueError("n harus > 0")
    z = z_value(conf)
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    # k = 0 atau k = n: batas eksak 0 atau 1 (c − h bisa tersisa ±1e-17 karena pembulatan float)
    return (0.0 if k == 0 else max(0.0, c - h)), (1.0 if k == n else min(1.0, c + h))


def stderr_lm_eval(values) -> float:
    """Galat baku gaya lm-eval untuk agregasi mean: simpangan baku sampel (pembagi n−1) dibagi √n.

    Untuk skor 0/1 nilainya √(p(1−p)/(n−1)), sedikit lebih besar dari √(p(1−p)/n). Ini SE, bukan CI.
    """
    v = [float(x) for x in values]
    n = len(v)
    if n < 2:
        return float("nan")
    m = sum(v) / n
    return math.sqrt(sum((x - m) ** 2 for x in v) / (n - 1)) / math.sqrt(n)


# ---------------------------------------------------------------- dua model
def _binom_cdf_half(k: int, n: int) -> float:
    """P(X ≤ k) untuk X ~ Binomial(n, ½), eksak."""
    if k < 0:
        return 0.0
    if k >= n:
        return 1.0
    return sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n


def mcnemar_p(b: int, c: int) -> float:
    """Uji McNemar eksak dua sisi: di bawah H0, b ~ Binomial(b + c, ½). p = min(1, 2·min(CDF(min(b, c)), ½))."""
    if b + c == 0:
        return 1.0
    return min(1.0, 2 * min(_binom_cdf_half(min(b, c), b + c), 0.5))


def diff_ci(pa: float, pb: float, n: int, rho: float = 0.0, conf: float = 0.95) -> dict:
    """Selisih dua akurasi dari skor ringkas saja (tanpa data per soal).

    SE = √(SE_A² + SE_B² − 2ρ·SE_A·SE_B); ρ = 0 → "terpisah"/tak berpasangan, ρ > 0 → berpasangan dengan
    korelasi skor per soal ρ (Miller 2024). Kembalian: diff, se, z, p (dua sisi, normal), ci.
    """
    sa = math.sqrt(pa * (1 - pa) / n)
    sb = math.sqrt(pb * (1 - pb) / n)
    se = math.sqrt(max(0.0, sa * sa + sb * sb - 2 * rho * sa * sb))
    d = pa - pb
    zs = d / se if se > 0 else 0.0
    h = z_value(conf) * se
    return {"diff": d, "se": se, "z": zs, "p": 2 * (1 - _N.cdf(abs(zs))) if se > 0 else 1.0, "ci": (d - h, d + h)}


def paired_diff(a, b, conf: float = 0.95) -> dict:
    """Uji berpasangan dari skor per soal dua model pada soal yang SAMA (0/1 atau skor kontinu 0..1).

    d_i = a_i − b_i; selisih = mean(d); SE = sd(d, pembagi n−1)/√n; CI = selisih ± z·SE.
    Untuk skor 0/1 juga dihitung soal diskordan b (A benar, B salah), c (A salah, B benar) dan McNemar eksak.
    """
    if len(a) != len(b):
        raise ValueError("a dan b harus sepanjang (soal yang sama, urutan yang sama)")
    n = len(a)
    d = [float(x) - float(y) for x, y in zip(a, b)]
    m = sum(d) / n
    sd = math.sqrt(sum((x - m) ** 2 for x in d) / (n - 1)) if n > 1 else 0.0
    se = sd / math.sqrt(n)
    zs = m / se if se > 0 else 0.0
    h = z_value(conf) * se
    nb = sum(1 for x, y in zip(a, b) if x > y)
    nc = sum(1 for x, y in zip(a, b) if x < y)
    return {"diff": m, "se": se, "ci": (m - h, m + h), "z": zs,
            "p_norm": 2 * (1 - _N.cdf(abs(zs))) if se > 0 else 1.0,
            "b": nb, "c": nc, "p_mcnemar": mcnemar_p(nb, nc), "n": n}


def sample_size(p: float, delta: float, rho: float = 0.0, alpha: float = 0.05, power: float = 0.8) -> int:
    """Jumlah soal per model untuk mendeteksi selisih δ (q = p + δ) dengan uji dua sisi α dan power tertentu.

    n = ⌈(z_{α/2} + z_power)² · [p(1−p) + q(1−q) − 2ρ√(p(1−p)q(1−q))] / δ²⌉  (sama dengan SIM.ci.nNeeded).
    """
    z = z_value(1 - alpha) + _N.inv_cdf(power)
    q = p + delta
    v = p * (1 - p) + q * (1 - q) - 2 * rho * math.sqrt(p * (1 - p) * q * (1 - q))
    return math.ceil(z * z * v / (delta * delta))


def mde(p: float, n: int, rho: float = 0.0, alpha: float = 0.05, power: float = 0.8) -> float:
    """Minimum detectable effect untuk n soal: (z_{α/2} + z_power)·√(2p(1−p)(1 − ρ)/n), dalam proporsi."""
    z = z_value(1 - alpha) + _N.inv_cdf(power)
    return z * math.sqrt(2 * p * (1 - p) * (1 - rho) / n)


def bootstrap_ci(values, B: int = 1000, seed: int = 0, stat=None, conf: float = 0.95) -> tuple[float, float]:
    """CI persentil bootstrap: ambil ulang n nilai dengan pengembalian B kali (Rng mulberry32, sama dengan SIM.rng).

    Indeks persentil sama dengan SIM.bt.bootstrap: urut[⌊a·(B−1)⌋] dan urut[⌈(1−a)·(B−1)⌉], a = (1 − conf)/2.
    """
    v = list(values)
    n = len(v)
    f = stat or (lambda xs: sum(xs) / len(xs))
    r = Rng(seed)
    reps = sorted(f([v[math.floor(r.uniform() * n)] for _ in range(n)]) for _ in range(B))
    a = (1 - conf) / 2
    return reps[math.floor(a * (B - 1))], reps[math.ceil((1 - a) * (B - 1))]


# ---------------------------------------------------------------- metrik model: perplexity dan pilihan ganda
def perplexity(logprob_fn, docs, start=(1,), context_len: int = 31) -> float:
    """Perplexity atas satu ALIRAN token yang tersusun dari ``docs`` (tiap doc = id kalimat diakhiri </s>).

    Format sama dengan training (FOUNDATION-SPEC §4): kalimat disambung tanpa <s>, dan setiap doc dinilai
    dengan konteks ``context_len`` token aliran sebelumnya (doc pertama: ``start`` = (</s>,)).
    PPL = exp(−Σ log p / Σ token). Perplexity hanya sebanding antarmodel dengan tokenizer yang sama (M03).
    """
    hist, total, n = list(start), 0.0, 0
    for doc in docs:
        ctx = hist[-context_len:] if context_len > 0 else []
        total += logprob_fn(ctx, list(doc))
        n += len(doc)
        hist.extend(doc)
    return math.exp(-total / n)


def _benar(s, target: int) -> int:
    """1 bila skor target lebih besar dari SEMUA opsi lain; seri dihitung salah (orchestrator 26 Des 2026, laporan M46:
    soal Bahasa Mini selalu menaruh jawaban di indeks 0, jadi argmax "indeks pertama menang" membuat setiap seri benar)."""
    return int(all(s[target] > x for i, x in enumerate(s) if i != target))


def mc_accuracy(logprob_fn, items, context=(1,)) -> tuple[float, list[int]]:
    """Akurasi pilihan ganda lewat logprob (gaya lm-eval ``acc``): pilih opsi dengan Σ log p terbesar; seri = salah.

    item = {"opsi": [[ids], ...], "target": int, ("konteks": [ids])}; skor opsi = log p(seluruh opsi | konteks).
    Kembalian (akurasi, per_item 0/1). Simpan per_item: semua statistik berpasangan dihitung darinya.
    """
    per = []
    for it in items:
        ctx = list(it.get("konteks", context))
        s = [logprob_fn(ctx, list(o)) for o in it["opsi"]]
        per.append(_benar(s, it["target"]))
    return sum(per) / len(per), per


def _mc_scores(logprob_fn, items, context=(1,)):
    return [[logprob_fn(list(it.get("konteks", context)), list(o)) for o in it["opsi"]] for it in items]


# ---------------------------------------------------------------- adaptor logprob
class NGram:
    """Model n-gram add-k pada id token. ``fit`` membaca aliran training (format </s> tanpa <s>)."""

    def __init__(self, n: int, V: int = 88, k: float = 0.01, pad: int = 1):
        self.n, self.V, self.k, self.pad = n, V, k, pad
        self.c = defaultdict(lambda: defaultdict(int))
        self.t = defaultdict(int)

    def fit(self, stream_ids):
        seq = [self.pad] * (self.n - 1) + list(stream_ids)
        for i in range(self.n - 1, len(seq)):
            ctx = tuple(seq[i - self.n + 1:i])
            self.c[ctx][seq[i]] += 1
            self.t[ctx] += 1
        return self

    def logp(self, ctx, w) -> float:
        ctx = tuple(ctx[len(ctx) - (self.n - 1):]) if self.n > 1 else ()
        return math.log((self.c[ctx][w] + self.k) / (self.t[ctx] + self.k * self.V))

    def logprob_fn(self, context, continuation) -> float:
        hist = [self.pad] * (self.n - 1) + list(context)
        lp = 0.0
        for w in continuation:
            lp += self.logp(hist, w)
            hist.append(w)
        return lp


def oracle_logprob_fn():
    """Oracle Bahasa Mini: log peluang eksak sebuah kalimat. Kalimat saling independen, jadi konteks diabaikan."""
    from . import bahasa_mini as bm
    lang = bm.language()[0]
    eos = bm.EOS

    def fn(context, continuation) -> float:
        cont = list(continuation)
        if not cont or cont[-1] != eos or eos in cont[:-1]:
            raise ValueError("oracle menilai satu kalimat lengkap yang diakhiri </s>")
        p = lang.get(tuple(bm.decode(cont[:-1])), 0.0)
        return math.log(p) if p > 0 else -1e9
    return fn


def gpt_logprob_fn(model, device: str = "cpu"):
    """Adaptor untuk ``llm_mini.model.GPT`` (M13): Σ log softmax(logit) token lanjutan, konteks dipotong dari kiri
    agar konteks + lanjutan ≤ block_size. Model dipakai apa adanya (eval mode, tanpa gradien)."""
    import torch
    import torch.nn.functional as F

    T = model.config.block_size
    model.eval()

    @torch.no_grad()
    def fn(context, continuation) -> float:
        cont = list(continuation)
        ctx = list(context)[-max(1, T - len(cont)):]
        ids = torch.tensor([ctx + cont[:-1]], dtype=torch.long, device=device)
        logits, _ = model(ids)
        lp = F.log_softmax(logits[0, len(ctx) - 1:].float(), dim=-1)
        tgt = torch.tensor(cont, dtype=torch.long, device=device)
        return float(lp.gather(1, tgt[:, None]).sum())
    return fn


# ---------------------------------------------------------------- soal Bahasa Mini dan evaluate()
def soal_bahasa_mini() -> list[dict]:
    """78 soal pilihan ganda Bahasa Mini v1 (R40 §4.7): 18 fakta dunia (T5), 30 salin (T4), 30 aturan (T6).
    Opsi = kalimat lengkap + </s>; target selalu indeks 0. Karena itu seri dihitung salah (lihat ``_benar``): dengan
    argmax "indeks pertama menang", model yang memberi skor sama ke semua opsi akan tampak selalu benar."""
    from . import bahasa_mini as bm
    E = lambda toks: bm.encode(toks) + [bm.EOS]
    Q = []
    for nm in bm.NAMA_DUNIA:
        w = bm.WORLD[nm]
        hc = [w["hewan"]] + [h for h in bm.HEWAN if h != w["hewan"]][:3]
        Q.append(("dunia-hewan", [["hewan", nm, "adalah", c, "."] for c in hc]))
        Q.append(("dunia-warna", [[w["hewan"], nm, "berwarna", c, "."] for c in [w["warna"]] + [x for x in bm.WARNA if x != w["warna"]]]))
        tc = [w["tempat"]] + [t for t in bm.TEMPAT if t != w["tempat"]][:3]
        Q.append(("dunia-tempat", [[nm, "tinggal", "di", c, "."] for c in tc]))
    r = Rng(5)
    for _ in range(30):
        nm = bm.NAMA[math.floor(r.uniform() * 8)]
        b = bm.BENDA[math.floor(r.uniform() * 8)]
        cands = [b] + [x for x in bm.BENDA if x != b][:3]
        Q.append(("salin", [[nm, "membeli", b, ".", "dia", "melihat", c, "itu", "."] for c in cands]))
    r = Rng(6)
    for _ in range(30):
        a, b2 = bm.PAIRS[math.floor(r.uniform() * len(bm.PAIRS))]
        s = a + b2
        cands = [s] + [(s + k) % 10 for k in (1, 2, 3)]
        Q.append(("aturan", [[bm.ANGKA[a], "tambah", bm.ANGKA[b2], "sama", "dengan", bm.ANGKA[c], "."] for c in cands]))
    return [{"id": f"bm-{i:02d}", "kategori": kind, "opsi": [E(o) for o in opts], "target": 0}
            for i, (kind, opts) in enumerate(Q)]


def evaluate(model, tasks, seed: int = 1) -> dict:
    """Jalankan daftar tugas pada satu model dan kembalikan kartu hasil per tugas (stub M40; dipakai M46).

    model: fungsi ``logprob_fn(context, continuation) -> float``, atau objek yang punya method ``logprob_fn``.
    tasks: list dict, salah satu dari
        {"nama": str, "jenis": "ppl", "docs": [[ids], ...]}                      → {"ppl", "n_token"}
        {"nama": str, "jenis": "mc",  "items": [{"opsi", "target", "kategori"?}]} → {"acc", "k", "n", "wilson",
            "wald", "stderr", "bootstrap", "per_item", "per_kategori", "ece"}
    seed: benih bootstrap CI akurasi (Rng mulberry32, B = 1000).
    ECE dihitung dengan calibration.ece (M30) dari softmax skor opsi: keyakinan = peluang opsi terpilih.
    """
    from .calibration import ece

    fn = model if callable(model) and not hasattr(model, "logprob_fn") else model.logprob_fn
    out = {}
    for t in tasks:
        nama = t["nama"]
        if t["jenis"] == "ppl":
            docs = t["docs"]
            out[nama] = {"ppl": perplexity(fn, docs), "n_token": sum(len(d) for d in docs)}
        elif t["jenis"] == "mc":
            items = t["items"]
            scores = _mc_scores(fn, items)
            per, conf = [], []
            for it, s in zip(items, scores):
                j = max(range(len(s)), key=lambda i: s[i])
                per.append(_benar(s, it["target"]))
                m = max(s)
                e = [math.exp(x - m) for x in s]
                conf.append(e[j] / sum(e))
            k, n = sum(per), len(per)
            kat = defaultdict(lambda: [0, 0])
            for it, c in zip(items, per):
                kat[it.get("kategori", "-")][0] += c
                kat[it.get("kategori", "-")][1] += 1
            out[nama] = {"acc": k / n, "k": k, "n": n, "wilson": wilson(k, n), "wald": wald(k, n),
                         "stderr": stderr_lm_eval(per), "bootstrap": bootstrap_ci(per, 1000, seed),
                         "per_item": per, "per_kategori": {a: tuple(v) for a, v in kat.items()},
                         "ece": float(ece(conf, per))}
        else:
            raise ValueError(f"jenis tugas tidak dikenal: {t['jenis']!r}")
    return out


# ---------------------------------------------------------------- demo [dijalankan]
def _demo():
    import time
    from . import bahasa_mini as bm
    t0 = time.time()
    train = bm.stream(bm.corpus(20000, 1))                      # aliran training: … </s> … </s>
    test = [bm.encode(s) + [bm.EOS] for s in bm.corpus(2000, 2)]  # 2.000 kalimat uji = 14.229 token
    models = {f"{n}-gram": NGram(n).fit(train).logprob_fn for n in (2, 3, 4)}
    models["oracle"] = oracle_logprob_fn()
    ntok = sum(len(d) for d in test)
    floor = math.exp(bm.entropy_rate()["nats"])
    print(f"token uji {ntok} | lantai eksak (exp entropy rate) {floor:.6f} | PPL uniform {len(bm.VOCAB)}")
    print("PPL aliran: " + " | ".join(f"{k} {perplexity(f, test):.4f}" for k, f in models.items()))
    items = soal_bahasa_mini()
    res = evaluate(models["3-gram"], [{"nama": "ppl", "jenis": "ppl", "docs": test}, {"nama": "mc", "jenis": "mc", "items": items}], seed=1)
    per = {}
    for k, f in models.items():
        acc, per[k] = mc_accuracy(f, items)
        lo, hi = wilson(sum(per[k]), len(items))
        print(f"{k}: {sum(per[k])}/{len(items)} = {acc:.4f} Wilson95 ({lo:.4f}, {hi:.4f})")
    pd = paired_diff(per["4-gram"], per["3-gram"])
    print(f"berpasangan 4-gram vs 3-gram: 4-saja {pd['b']}, 3-saja {pd['c']}, selisih {pd['diff']:+.4f} "
          f"CI ({pd['ci'][0]:+.4f}, {pd['ci'][1]:+.4f}), McNemar eksak p = {pd['p_mcnemar']:.4f}")
    r3 = res["mc"]
    print(f"evaluate(3-gram): acc {r3['acc']:.4f} stderr {r3['stderr']:.4f} bootstrap95 {tuple(round(x, 4) for x in r3['bootstrap'])} "
          f"ECE {r3['ece']:.4f} | per kategori {r3['per_kategori']}")
    print(f"sample_size(0.70, 0.01) = {sample_size(0.70, 0.01)} | rho 0,5 = {sample_size(0.70, 0.01, rho=0.5)} | "
          f"MDE n=500 {mde(0.7, 500) * 100:.2f} poin")
    print(f"detik {time.time() - t0:.1f}")


if __name__ == "__main__":
    _demo()
