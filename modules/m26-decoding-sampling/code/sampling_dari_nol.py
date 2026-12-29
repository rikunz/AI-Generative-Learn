"""sampling_dari_nol.py — rantai prosesor logit dan pemilih token dengan numpy murni, dibandingkan dengan warper
transformers pada logit model stories260K yang sama, lalu enam vektor paritas JavaScript ↔ Python (R26 §7.1).

Tingkat verifikasi: [dijalankan] (inferensi CPU model 260K, ±5–15 detik). Modul M26, bagian s-sampling dan s-determinisme.
Jalankan dari folder modules/m26-decoding-sampling/code/:
    python sampling_dari_nol.py
Urutan normatif (sama dengan LM.sample di browser): bias → repetition → frequency/presence → mask → (T = 0 → argmax)
→ temperature → top-k (seri disimpan) → top-p (kumulatif menaik, simpan ≥ 1) → min-p (argmax disimpan) → softmax → pick.
"""
import time

import numpy as np

import m26_util as U

NEG = -np.inf


def softmax(z):
    z = np.asarray(z, np.float64)
    fin = np.isfinite(z)
    e = np.where(fin, np.exp(z - z[fin].max()), 0.0)
    return e / e.sum()


def rep_penalty(z, ctx, theta):                     # multiplikatif, buta frekuensi
    z = z.copy()
    for t in set(ctx):
        z[t] = z[t] * theta if z[t] < 0 else z[t] / theta
    return z


def top_p(z, p):                                    # semantik TopPLogitsWarper
    order = np.argsort(z, kind="stable")            # urut MENAIK
    cum = np.cumsum(softmax(z[order]))
    buang = cum <= (1 - p)
    buang[-1] = False                               # token terbesar selalu disimpan
    out = z.copy(); out[order[buang]] = NEG
    return out


def min_p(z, mp):
    pr = softmax(z)
    a = int(np.argmax(pr))
    buang = pr < mp * pr[a]
    buang[a] = False                                # argmax selalu disimpan
    return np.where(buang, NEG, z)


def process(z, ctx=(), T=1.0, k=0, p=1.0, mp=0.0, rep=1.0):
    z = np.asarray(z, np.float64).copy()
    if rep != 1.0: z = rep_penalty(z, ctx, rep)
    if T == 0:                                      # cabang greedy, bukan z / 0
        out = np.zeros_like(z); out[np.argmax(z)] = 1.0; return out
    if T != 1.0: z = z / T
    if 0 < k < len(z): z = np.where(z < np.sort(z)[-k], NEG, z)   # seri ikut disimpan
    if p < 1.0: z = top_p(z, p)
    if mp > 0: z = min_p(z, mp)
    return softmax(z)


def pick(probs, u):                                 # satu uniform per token, aturan c > u·S
    c = np.cumsum(probs)
    return int(np.searchsorted(c, u * c[-1], side="right"))


def main():
    import torch
    from transformers import (LogitsProcessorList, MinPLogitsWarper, RepetitionPenaltyLogitsProcessor,
                              TemperatureLogitsWarper, TopKLogitsWarper, TopPLogitsWarper)
    from llm_mini.rng import Rng

    t0 = time.time()
    vocab, scores = U.muat_tok()
    m = U.muat_gpt()

    # ---- 1. contoh 8 token (logit top-8 "Lily and Ben were", dibulatkan 2 desimal)
    z8 = np.array([14.06, 13.48, 12.52, 12.41, 11.99, 11.38, 11.34, 10.97])
    mine = process(z8, T=0.7, k=5, p=0.8)
    chain = LogitsProcessorList([TemperatureLogitsWarper(0.7), TopKLogitsWarper(5), TopPLogitsWarper(0.8)])
    tf = torch.softmax(chain(torch.zeros(1, 1, dtype=torch.long), torch.tensor(z8, dtype=torch.float32)[None]), -1)[0].double().numpy()
    print("8 token, T 0,7 → top-k 5 → top-p 0,8 :", np.round(mine, 4).tolist())
    print("  transformers                         :", np.round(tf, 4).tolist(), f"| selisih maks {np.abs(mine - tf).max():.1e}")
    alt = softmax(top_p(z8, 0.8) / 0.7)
    print("  urutan dibalik (top-p dulu, lalu T)  :", np.round(alt[alt > 0], 4).tolist(), f"→ {int((alt > 0).sum())} token")

    # ---- 2. paritas penuh 512 logit: numpy vs warper transformers, 3 prompt × 4 setelan
    print("\nparitas dengan transformers (512 logit 260K):")
    print(f"  {'prompt':<20}{'T':>5}{'k':>4}{'p':>6}{'min-p':>7}{'rep':>5}{'tersisa np/tf':>15}{'selisih maks':>14}")
    worst = 0.0
    for prompt in ["Once upon a time", "Lily and Ben were", "Tom had a red ball"]:
        ids = U.encode(prompt, vocab, scores)
        z = U.logit_akhir(m, ids)
        for (T, k, p, mp, rep) in [(0.7, 50, 0.9, 0.0, 1.0), (1.3, 0, 0.95, 0.05, 1.3), (1.0, 20, 1.0, 0.1, 1.0), (0.5, 0, 0.5, 0.0, 1.1)]:
            a = process(z, ids, T=T, k=k, p=p, mp=mp, rep=rep)
            L = ([RepetitionPenaltyLogitsProcessor(rep)] if rep != 1.0 else []) + ([TemperatureLogitsWarper(T)] if T != 1.0 else []) \
                + ([TopKLogitsWarper(k)] if k else []) + ([TopPLogitsWarper(p)] if p < 1.0 else []) + ([MinPLogitsWarper(mp)] if mp else [])
            b = torch.softmax(LogitsProcessorList(L)(torch.tensor([ids]), torch.tensor(z, dtype=torch.float32)[None]), -1)[0].double().numpy()
            worst = max(worst, float(np.abs(a - b).max()))
            print(f"  {prompt:<20}{T:>5}{k:>4}{p:>6}{mp:>7}{rep:>5}{int((a > 0).sum()):>8}/{int((b > 0).sum()):<6}{np.abs(a - b).max():>14.1e}")
    print(f"  selisih maks seluruhnya {worst:.1e} (float64 numpy vs float32 transformers)")

    # ---- 3. enam vektor paritas JS ↔ Python: mulberry32, satu uniform per token, 40 langkah
    print("\nvektor paritas R26 §7.1 (sama persis dengan LM.generate di browser):")
    V26 = [("Once upon a time", 1948, dict(T=1.0)), ("Once upon a time", 1948, dict(T=0.8, k=20)), ("Once upon a time", 7, dict(T=1.0, p=0.9)),
           ("Lily and Ben were", 42, dict(T=1.2, mp=0.1)), ("Lily and Ben were", 1, dict(T=0)),
           ("Tom had a red ball", 3, dict(T=0.7, k=40, p=0.95, mp=0.05, rep=1.1))]
    for prompt, seed, kw in V26:
        ids = U.encode(prompt, vocab, scores)
        r, ctx, out, us = Rng(seed), list(ids), [], []
        cache = m.new_cache(1)
        with torch.no_grad():
            z = m(torch.tensor([ids]), cache=cache)[0][0, -1].double().numpy()
            for _ in range(40):
                pr = process(z, ctx, **kw)
                u = r.uniform(); us.append(u)
                nxt = pick(pr, u)
                if nxt == 1:
                    break
                out.append(nxt); ctx.append(nxt)
                z = m(torch.tensor([[nxt]]), cache=cache)[0][0, -1].double().numpy()
        print(f"  {prompt!r:<22} seed {seed:<5} {kw}  u0 {us[0]:.10f}  ids {out[:10]}")
        print(f"      {U.decode(vocab, out, prev=ids[-1])[:88]!r}")
    print(f"\nselesai dalam {time.time() - t0:.1f} s")


if __name__ == "__main__":
    main()
