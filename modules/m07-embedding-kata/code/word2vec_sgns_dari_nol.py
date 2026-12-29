"""Skip-gram dengan negative sampling (SGNS) dari nol, dua cara.  [smoke ≤ 60 detik]

--mode numpy : loop persis lab-word2vec-live (satu pasangan per langkah, float64, RNG mulberry32 llm_mini.rng.Rng).
               Konfigurasi acuan R07: d = 2, jendela 2, K = 5, lr0 0,05 menurun linear, 5 epoch, seed 42,
               corpus(2000, seed 1). Angkanya sama dengan VEC.sgns di browser (selisih kurva ≤ 0,02).
--mode torch : dua tabel nn.Embedding (v = kata tengah, u = konteks), batch 512, SGD; --steps langkah (batas keras 60 detik).

Ini smoke test pada model mainan (ratusan sampai ribuan parameter), bukan training sungguhan: angka hanya
membuktikan kode berjalan, loss awal sesuai teori, dan loss turun.

Pemakaian (dari folder modul):
  python code/word2vec_sgns_dari_nol.py --mode numpy
  python code/word2vec_sgns_dari_nol.py --mode numpy --k 0          # tanpa negatif: loss → 0, ruang runtuh
  python code/word2vec_sgns_dari_nol.py --mode torch --steps 1600
  python code/word2vec_sgns_dari_nol.py --uji                       # kedua mode singkat + assert
"""
from __future__ import annotations

import argparse
import math
import os
import sys
import time

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "project")))
from llm_mini.bahasa_mini import (ANGKA, BENDA, HEWAN, MAKANAN, NAMA, SIFAT, SUARA, TEMPAT, VI, VOCAB, VT,  # noqa: E402
                                  corpus)
from llm_mini.rng import Rng  # noqa: E402

CAT: dict[str, str] = {}
for nama, daftar in (("nama", NAMA), ("hewan", HEWAN), ("benda", BENDA), ("makanan", MAKANAN), ("tempat", TEMPAT),
                     ("sifat", SIFAT), ("angka", ANGKA), ("kerja-transitif", VT), ("kerja-intransitif", VI),
                     ("suara", list(SUARA.values()))):
    for w in daftar:
        CAT.setdefault(w, nama)


def kalimat(n: int, seed: int) -> list[list[str]]:
    return [[t for t in s if t not in (".", "</s>", "<s>")] for s in corpus(n, seed)]


def sig(z: float) -> float:
    """sigmoid stabil: tidak meluap untuk z sangat negatif"""
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    e = math.exp(z)
    return e / (1.0 + e)


def kemurnian(V: dict, k: int = 3) -> float:
    """kNN-3 cosine di antara kata berkategori; seri dipecah ke kata yang lebih besar secara leksikografis (acuan R07)."""
    cos = lambda a, b: sum(x * y for x, y in zip(a, b)) / (math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b)) + 1e-12)
    ws = [w for w in V if w in CAT]
    hit = 0
    for w in ws:
        sims = sorted(((cos(V[w], V[x]), x) for x in ws if x != w), reverse=True)[:k]
        hit += sum(CAT[x] == CAT[w] for _, x in sims)
    return hit / (k * len(ws))


def sgns_numpy(n_sent=2000, seed=42, dim=2, W=2, K=5, lr0=0.05, epochs=5, detik=60.0, log_every=0.05):
    sents = kalimat(n_sent, 1)
    cnt: dict[str, int] = {}
    for s in sents:
        for t in s:
            cnt[t] = cnt.get(t, 0) + 1
    vocab = [w for w in VOCAB if w in cnt]                       # urutan VOCAB Bahasa Mini, hanya kata yang muncul
    vid = {w: i for i, w in enumerate(vocab)}
    total = sum(cnt.values())
    r = Rng(seed)
    V = [[(r.uniform() - 0.5) / dim for _ in range(dim)] for _ in vocab]   # vektor input kecil acak
    U = [[0.0] * dim for _ in vocab]                                       # vektor output nol (seperti gensim)
    pw = [cnt[w] ** 0.75 for w in vocab]                                   # noise ∝ count^0,75
    Z = sum(pw)
    cdf, acc = [], 0.0
    for p in pw:
        acc += p / Z
        cdf.append(acc)

    def noise() -> int:                                                    # satu uniform() per pilihan, pencarian biner
        u, lo, hi = r.uniform(), 0, len(cdf) - 1
        while lo < hi:
            mid = (lo + hi) // 2
            if u < cdf[mid]:
                hi = mid
            else:
                lo = mid + 1
        return lo

    n_tot, done, curve, L_acc, L_n, nxt, t0 = epochs * total, 0, [], 0.0, 0, log_every, time.time()
    for _ in range(epochs):
        for s in sents:
            toks = [vid[t] for t in s]
            for i, c in enumerate(toks):
                lr = lr0 * max(1e-4, 1.0 - done / n_tot)
                done += 1
                w_eff = W - math.floor(r.uniform() * W)                    # jendela dinamis 1..W
                for j in range(max(0, i - w_eff), min(len(toks), i + w_eff + 1)):
                    if j == i:
                        continue
                    o, vc, gv = toks[j], V[c], [0.0] * dim
                    uo = U[o]
                    s1 = sig(sum(a * b for a, b in zip(uo, vc)))
                    loss = -math.log(max(s1, 1e-300))
                    for d in range(dim):
                        gv[d] += (s1 - 1.0) * uo[d]                        # ∂L/∂v_c dari pasangan positif (pakai U lama)
                        uo[d] -= lr * (s1 - 1.0) * vc[d]                   # u_o ditarik ke v_c
                    for _k in range(K):
                        nn = noise()
                        if nn == o:
                            continue
                        un = U[nn]
                        s1 = sig(sum(a * b for a, b in zip(un, vc)))
                        loss += -math.log(max(1.0 - s1, 1e-300))
                        for d in range(dim):
                            gv[d] += s1 * un[d]
                            un[d] -= lr * s1 * vc[d]                       # u_neg didorong menjauh
                    for d in range(dim):
                        vc[d] -= lr * gv[d]                                # v_c diperbarui terakhir
                    L_acc += loss
                    L_n += 1
                if done / n_tot >= nxt:
                    curve.append((round(done / n_tot, 3), L_acc / max(1, L_n)))
                    L_acc, L_n, nxt = 0.0, 0, nxt + log_every
                if time.time() - t0 > detik:
                    raise TimeoutError("melebihi batas smoke test")
    Vd = {w: V[vid[w]] for w in vocab}
    return dict(vocab=len(vocab), tokens=total, curve=curve, purity=kemurnian(Vd), V=Vd, detik=time.time() - t0)


def sgns_torch(langkah=1600, detik=60.0, dim=16, W=2, K=5, B=512, lr=0.5, seed=0):
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    torch.set_num_threads(4)
    torch.manual_seed(seed)
    sents = kalimat(20000, 1)
    vocab = sorted({t for s in sents for t in s})
    vid = {w: i for i, w in enumerate(vocab)}
    cnt = torch.zeros(len(vocab))
    for s in sents:
        for t in s:
            cnt[vid[t]] += 1
    noise = cnt ** 0.75 / (cnt ** 0.75).sum()
    pairs = torch.tensor([(vid[s[i]], vid[s[j]]) for s in sents for i in range(len(s))
                          for j in range(max(0, i - W), min(len(s), i + W + 1)) if j != i])

    class SGNS(nn.Module):
        def __init__(self, V: int, d: int):
            super().__init__()
            self.v = nn.Embedding(V, d)                                     # tabel input (kata tengah)
            self.u = nn.Embedding(V, d)                                     # tabel output (konteks)
            nn.init.uniform_(self.v.weight, -0.5 / d, 0.5 / d)
            nn.init.zeros_(self.u.weight)

        def forward(self, c, o, neg):                                       # c, o: (B,)  neg: (B, K)
            vc, uo, un = self.v(c), self.u(o), self.u(neg)                  # (B, d) (B, d) (B, K, d)
            pos = F.logsigmoid((uo * vc).sum(-1))                           # (B,)
            ngs = F.logsigmoid(-(un @ vc.unsqueeze(-1)).squeeze(-1)).sum(-1)  # (B,)
            return -(pos + ngs).mean()

    model = SGNS(len(vocab), dim)
    opt = torch.optim.SGD(model.parameters(), lr=lr)
    t0, step, log = time.time(), 0, []
    while step < langkah:
        if time.time() - t0 > detik:
            raise TimeoutError("melebihi batas smoke test")
        idx = torch.randint(0, len(pairs), (B,))
        c, o = pairs[idx, 0], pairs[idx, 1]
        neg = torch.multinomial(noise, B * K, replacement=True).view(B, K)
        loss = model(c, o, neg)
        opt.zero_grad()
        loss.backward()
        opt.step()
        step += 1
        if step == 1 or step % 400 == 0:
            log.append((step, round(loss.item(), 4)))
    E = F.normalize(model.v.weight.detach(), dim=1)

    def nb(w):
        s = E @ E[vid[w]]
        s[vid[w]] = -1
        return [vocab[i] for i in s.topk(5).indices.tolist()]
    n_param = sum(p.numel() for p in model.parameters())
    return dict(pairs=len(pairs), steps=step, log=log, nb_kucing=nb("kucing"), nb_nasi=nb("nasi"), params=n_param, detik=time.time() - t0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["numpy", "torch"], default="numpy")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--window", type=int, default=2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--steps", type=int, default=1600)
    ap.add_argument("--uji", action="store_true")
    a = ap.parse_args()
    if a.uji:                                                               # smoke test: dua mode, < 30 detik
        r = sgns_numpy(epochs=1, detik=40)
        assert r["vocab"] == 76 and r["tokens"] == 9880, r
        assert r["curve"][0][1] > r["curve"][-1][1], "loss numpy harus turun"
        t = sgns_torch(langkah=800)
        assert abs(t["log"][0][1] - 6 * math.log(2)) < 1e-3, "loss awal torch = 6 ln 2 karena u = 0"
        assert t["log"][-1][1] < t["log"][0][1] - 1.0, "loss torch harus turun"
        print(f"UJI LOLOS: numpy 1 epoch loss {r['curve'][0][1]:.3f} -> {r['curve'][-1][1]:.3f} ({r['detik']:.1f} s); "
              f"torch {t['steps']} langkah loss {t['log'][0][1]} -> {t['log'][-1][1]}")
        return
    if a.mode == "numpy":
        r = sgns_numpy(seed=a.seed, W=a.window, K=a.k, lr0=a.lr or 0.05, epochs=a.epochs)
        pick = {p: v for p, v in r["curve"] if p in (0.05, 0.1, 0.25, 0.5, 0.95)}
        print(f"numpy: {r['vocab']} kata, {r['tokens']} token, {r['detik']:.1f} s; parameter {2 * 2 * r['vocab']}")
        print("  kurva loss (rata-rata per pasangan): " + ", ".join(f"{int(p * 100)}%: {v:.5f}" for p, v in pick.items()))
        print(f"  kemurnian kNN-3 cosine: {r['purity']:.4f}")
        print("  koordinat akhir: " + ", ".join(f"{w} ({r['V'][w][0]:.3f}; {r['V'][w][1]:.3f})" for w in ("kucing", "satu", "tambah", "pasar", "dia", "buku")))
    else:
        t = sgns_torch(langkah=a.steps, lr=a.lr or 0.5, K=a.k, W=a.window)
        print(f"torch: {t['pairs']:,} pasangan, {t['steps']} langkah, {t['params']:,} parameter, {t['detik']:.1f} s; loss {t['log'][:3]} ... {t['log'][-2:]}")
        print(f"  tetangga cosine kucing: {t['nb_kucing']}; nasi: {t['nb_nasi']}")


if __name__ == "__main__":
    main()
