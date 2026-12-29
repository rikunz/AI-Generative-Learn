# [dijalankan] cuplikan halaman M03 bagian entropy: inti code/entropy_tools.py
import math

def entropy(p, base=2.0):
    return -sum(x * math.log(x, base) for x in p if x > 0)     # 0 log 0 = 0

def cross_entropy(p, q, base=2.0):
    h = 0.0
    for pi, qi in zip(p, q):
        if pi == 0:
            continue
        if qi == 0:
            return math.inf                 # model memberi 0 pada kejadian nyata
        h -= pi * math.log(qi, base)
    return h

def kl(p, q, base=2.0):
    return cross_entropy(p, q, base) - entropy(p, base)          # H(p,q) = H(p) + KL

p, q = [0.5, 0.25, 0.125, 0.125], [0.7, 0.1, 0.1, 0.1]
print(entropy(p), cross_entropy(p, q), kl(p, q), kl(q, p))
assert cross_entropy(p, q) >= entropy(p)                         # Gibbs
a, b, c = [0.9, 0.1], [0.5, 0.5], [0.1, 0.9]
print(kl(a, c), kl(a, b) + kl(b, c))                             # KL bukan jarak
