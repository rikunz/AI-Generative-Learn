"""M25 · self_consistency_sim.py — akurasi voting mayoritas (self-consistency) dari n sampel.

[dijalankan] Python 3.12, pustaka standar saja, < 1 detik. Non-neural dan deterministik.

Tiga model:
- binomial   : n sampel independen, tiap sampel benar dengan peluang p; jawaban salah semuanya sama
               (kasus terburuk untuk voting biner); seri pada n genap dihitung setengah.
- beta-binomial : peluang benar per SOAL q ~ Beta(a, b) dengan rata-rata p dan korelasi antar-sampel
               rho = 1 / (a + b + 1). Diberi q, sampel independen; secara marginal tiap sampel tetap benar
               dengan peluang p, tetapi kesalahannya berkorelasi. Untuk n → ∞ akurasi mentok di Pr(q > 1/2).
- campuran   : dengan peluang rho semua sampel kembar (satu jawaban disalin n kali), selain itu independen.
Ditambah simulasi Monte Carlo sebagai pemeriksa silang rumus beta-binomial.
"""
import math
import random


def binom_major(n, p):
    """Akurasi voting mayoritas biner dari n sampel independen; seri (n genap) dihitung 1/2."""
    acc = 0.0
    for k in range(n + 1):
        pk = math.comb(n, k) * p ** k * (1 - p) ** (n - k)
        if 2 * k > n:
            acc += pk
        elif 2 * k == n:
            acc += 0.5 * pk
    return acc


def betabinom_pmf(n, a, b):
    """pmf beta-binomial lewat rekursi di ruang log (tanpa lgamma), aman sampai n ribuan.
    log P(0) = Σ_{i<n} log((b+i)/(a+b+i));  P(k+1)/P(k) = (n-k)/(k+1) · (k+a)/(n-k-1+b)."""
    lp = sum(math.log((b + i) / (a + b + i)) for i in range(n))
    out = [math.exp(lp)]
    for k in range(n):
        lp += math.log((n - k) / (k + 1)) + math.log((k + a) / (n - k - 1 + b))
        out.append(math.exp(lp))
    return out


def vote_acc(n, p, rho):
    """Akurasi voting bila korelasi antar-sampel = rho (model beta-binomial, rata-rata tetap p)."""
    if rho <= 0:
        return binom_major(n, p)
    if rho >= 1:
        return p
    s = 1 / rho - 1                       # a + b
    pm = betabinom_pmf(n, p * s, (1 - p) * s)
    return sum(pk if 2 * k > n else (0.5 * pk if 2 * k == n else 0.0) for k, pk in enumerate(pm))


def vote_acc_mixture(n, p, rho):
    """Model campuran: dengan peluang rho semua sampel kembar, selain itu independen."""
    return rho * p + (1 - rho) * binom_major(n, p)


def simulate(n, p, rho, trials=200_000, seed=0):
    """Monte Carlo beta-binomial: q ~ Beta(a, b) per soal, lalu n sampel Bernoulli(q)."""
    rng = random.Random(seed)
    s = 1 / rho - 1
    a, b = p * s, (1 - p) * s
    win = 0.0
    for _ in range(trials):
        q = rng.betavariate(a, b)
        k = sum(rng.random() < q for _ in range(n))
        win += 1.0 if 2 * k > n else (0.5 if 2 * k == n else 0.0)
    return win / trials


if __name__ == "__main__":
    print("n    p     rho   beta-binom  campuran")
    for n, p, rho in [(1, .6, 0), (5, .6, 0), (4, .6, 0), (15, .6, 0), (41, .6, 0), (15, .4, 0),
                      (15, .6, .3), (15, .6, .9), (101, .55, 0), (101, .55, .2)]:
        print(f"{n:<4d} {p:<5} {rho:<5} {vote_acc(n, p, rho):.6f}    {vote_acc_mixture(n, p, rho):.6f}")
    print("tangan n = 5, p = 0,6:", [round(math.comb(5, k) * .6 ** k * .4 ** (5 - k), 5) for k in (3, 4, 5)])
    print("n genap tidak menambah akurasi: P(3) =", round(binom_major(3, .6), 6), " P(4) =", round(binom_major(4, .6), 6))
    print("plafon (n = 1001): p=0,6 rho=0,3 ->", round(vote_acc(1001, .6, .3), 6), "; p=0,55 rho=0,2 ->", round(vote_acc(1001, .55, .2), 6))
    n_min = next(n for n in range(1, 200, 2) if binom_major(n, .6) >= 0.9)
    print("n ganjil terkecil agar p = 0,6 mencapai 0,9 (independen):", n_min, "->", round(binom_major(n_min, .6), 6))
    print("Monte Carlo n=15 p=0,6 rho=0,3 (200.000 soal, seed 0):", round(simulate(15, .6, .3), 4))
    print("biaya n = 15 × 2.000 token × $40/1M =", 15 * 2000 * 40 / 1e6, "USD")
