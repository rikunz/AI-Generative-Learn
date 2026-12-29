"""speculative_sim.py — bukti numerik bahwa speculative decoding tidak mengubah distribusi, lalu pengukuran pada model
stories260K dengan draft bigram (tabel draft_bigram_penuh dari sidecar R26: 100 cerita buatan model 260K sendiri,
mulberry32 seed 10001–10100, T = 1, 19.997 token).

Tingkat verifikasi: [dijalankan] (CPU, ±10–40 detik). Modul M26, bagian s-speculative.
Jalankan dari folder modules/m26-decoding-sampling/code/:
    python speculative_sim.py                 # bukti eksak + Monte Carlo + tabel 5 prompt × k ∈ {1, 2, 4}
    python speculative_sim.py --bangun-korpus # opsional: bangkitkan ulang korpus draft dan cocokkan dengan sidecar (±1 menit)
Urutan RNG normatif (sama dengan lab-speculative di browser): k uniform untuk draft → satu uniform per token draft yang
dievaluasi → satu uniform untuk pengganti dari (p − q)₊ atau token bonus. Mode greedy tanpa RNG.
"""
import argparse
import json
import time

import numpy as np

import m26_util as U


def muat_draft():
    """q(x | prev) dari sidecar: baris hitungan dinormalkan; konteks tak dikenal → unigram (hitungan + 1e-9)."""
    side = json.load(open(U.SIDE, encoding="utf-8"))["draft_bigram_penuh"]
    rows = {}
    for prev, arr in side["baris"].items():
        q = np.zeros(512)
        for t, c in arr:
            q[t] = c
        rows[int(prev)] = q / q.sum()
    uni = np.full(512, 1e-9)
    for t, c in side["unigram"]:
        uni[t] += c
    uni /= uni.sum()
    return (lambda prev: rows.get(prev, uni)), rows, side


def bukti_eksak():
    from llm_mini.generate import speculative_step_distribution
    rng = np.random.default_rng(3)
    p, q = rng.dirichlet(np.ones(5)), rng.dirichlet(np.ones(5))
    out = speculative_step_distribution(p, q).numpy()
    print(f"V = 5 acak: β = Σ min(p, q) = {np.minimum(p, q).sum():.4f} · selisih maks |keluaran − p| = {np.abs(out - p).max():.1e}")
    p3, q3 = np.array([0.5, 0.3, 0.2]), np.array([0.2, 0.6, 0.2])
    print(f"contoh tangan: terima {np.minimum(1, p3 / q3).tolist()} · β {np.minimum(p3, q3).sum():.1f} · "
          f"keluaran {np.round(speculative_step_distribution(p3, q3).numpy(), 12).tolist()}")
    return rng


def monte_carlo(rng):
    """Rantai Markov 4 keadaan, draft Q ≠ target P, k = 3, 200.000 token: transisi empiris ≈ P."""
    V = 4
    P, Q = rng.dirichlet(np.ones(V), size=V), rng.dirichlet(np.ones(V) * 0.7, size=V)
    rs, toks, cur = np.random.default_rng(11), [], 0
    while len(toks) < 200000:
        d, c = [], cur
        for _ in range(3):
            x = int(rs.choice(V, p=Q[c])); d.append(x); c = x
        c, ok = cur, True
        for x in d:
            if rs.random() < min(1, P[c][x] / Q[c][x]):
                toks.append(x); c = x
            else:
                rr = np.maximum(P[c] - Q[c], 0); rr /= rr.sum(); y = int(rs.choice(V, p=rr)); toks.append(y); c = y; ok = False
                break
        if ok:
            y = int(rs.choice(V, p=P[c])); toks.append(y); c = y
        cur = c
    pairs = np.zeros((V, V))
    for a, b in zip(toks[:-1], toks[1:]):
        pairs[a, b] += 1
    emp = pairs / pairs.sum(1, keepdims=True)
    print(f"Monte Carlo {len(toks):,} token (k = 3): selisih maks transisi empiris vs P = {np.abs(emp - P).max():.4f}")


def ukur_260k(draft_q, vocab, scores):
    import torch

    from llm_mini.generate import _softmax64, generate, pick, speculative_generate
    from llm_mini.rng import Rng
    m = U.muat_gpt()
    prompts = ["Once upon a time", "Lily and Ben were", "Tom had a red ball", "One day, a little bird", "The sun was shining"]
    print("\n260K + draft bigram, rata-rata 5 prompt (seed 100–104, 60 token):")
    print(f"  {'mode':<14}{'k':>3}{'token/verifikasi':>18}{'α diterima/dievaluasi':>24}")
    for greedy in (True, False):
        for k in (1, 2, 4):
            st = [speculative_generate(m, draft_q, [*U.encode(p, vocab, scores)], k=k, temperature=1.0, rng=None if greedy else Rng(100 + i),
                                       max_new_tokens=60, greedy=greedy)[1] for i, p in enumerate(prompts)]
            print(f"  {'greedy' if greedy else 'sampling T 1':<14}{k:>3}{np.mean([s['tokens_per_verify'] for s in st]):>18.3f}"
                  f"{np.mean([s['alpha'] for s in st]):>24.3f}")
    ids = U.encode("Once upon a time", vocab, scores)
    a, _ = speculative_generate(m, draft_q, ids, k=4, greedy=True, max_new_tokens=60)
    b = generate(m, torch.tensor([ids]), max_new_tokens=64, temperature=0)["ids"]
    print(f"  greedy speculative (k 4) = greedy biasa untuk 60 token: {a[len(ids):len(ids) + 60] == b[len(ids):len(ids) + 60]}")
    s, st = speculative_generate(m, draft_q, ids, k=4, rng=Rng(100), max_new_tokens=60)
    print(f"  sampling T 1, k 4, seed 100: {st['calls']} verifikasi, {st['produced']} token → {U.decode(vocab, s[len(ids):len(ids) + 60], prev=ids[-1])[:70]!r}…")
    al = []                                                       # α teoretis = E[Σ min(p, q)] di sepanjang lintasan sampling
    for i, p in enumerate(prompts):
        ctx, r, cache = U.encode(p, vocab, scores), Rng(200 + i), m.new_cache(1)
        with torch.no_grad():
            z = m(torch.tensor([ctx]), cache=cache)[0][0, -1]
            for _ in range(60):
                pt = _softmax64(z.double()).numpy()
                al.append(float(np.minimum(pt, draft_q(ctx[-1])).sum()))
                x = pick(pt, r.uniform()); ctx.append(x)
                z = m(torch.tensor([[x]]), cache=cache)[0][0, -1]
    print(f"  α teoretis E[Σ min(p, q)] (T 1, 5 × 60 token): {np.mean(al):.3f} → batas 1/(1 − α) = {1 / (1 - np.mean(al)):.3f}")


def bangun_korpus(rows, vocab):
    import torch

    from llm_mini.generate import pick, process_logits
    from llm_mini.rng import Rng
    m = U.muat_gpt()
    big = np.zeros((512, 512))
    t0 = time.time()
    for sd in range(10001, 10101):
        r, cache, tok, prev = Rng(sd), m.new_cache(1), 1, 1
        with torch.no_grad():
            for pos in range(200):
                z = m(torch.tensor([[tok]]), cache=cache)[0][0, -1]
                nxt = pick(process_logits(z, [], temperature=1.0), r.uniform())
                if nxt == 1:
                    break
                big[prev, nxt] += 1; prev = tok = nxt
    cocok = all(np.allclose(big[p] / big[p].sum(), q) for p, q in rows.items())
    print(f"\nkorpus dibangkitkan ulang: {int(big.sum()):,} token, {int((big.sum(1) > 0).sum())} konteks, sama dengan sidecar: {cocok} ({time.time() - t0:.0f} s)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bangun-korpus", action="store_true")
    a = ap.parse_args()
    t0 = time.time()
    rng = bukti_eksak()
    monte_carlo(rng)
    vocab, scores = U.muat_tok()
    draft_q, rows, side = muat_draft()
    print(f"draft: {len(side['baris'])} konteks, {sum(len(v) for v in side['baris'].values()):,} entri, "
          f"{sum(c for _, c in side['unigram']):,} token korpus")
    ukur_260k(draft_q, vocab, scores)
    if a.bangun_korpus:
        bangun_korpus(rows, vocab)
    print(f"selesai dalam {time.time() - t0:.1f} s")


if __name__ == "__main__":
    main()
