"""sparse_attention_mini.py — indexer murah + top-k blok + attention penuh di dalam blok terpilih, pada tugas jarum sintetis.

Tingkat verifikasi: [dijalankan] (numpy saja). Vektor uji ± 3 detik; kurva peluang kena (100 seed) ± 30–60 detik.
Generator wajib identik dengan lab "Indexer Memilih Blok" (Rng = project/llm_mini/rng.py = VEC.rng di browser).
Jalankan dari folder modul (modules/m18-attention-sejuta-token/):
    ..\\..\\.work\\venv\\Scripts\\python.exe code\\sparse_attention_mini.py              (vektor uji + kurva)
    ..\\..\\.work\\venv\\Scripts\\python.exe code\\sparse_attention_mini.py --cepat      (vektor uji saja)
    ..\\..\\.work\\venv\\Scripts\\python.exe code\\sparse_attention_mini.py --pool mean  (Latihan 18.3)

Tugas: satu query q, T key acak berdimensi D = 32. Satu "jarum" di posisi p = floor(0,3 T) punya key dekat q dan value
[3, 0, …, 0]. Attention penuh (skala s = 16) memberi bobot ± 0,93–0,98 pada jarum. Indexer hanya melihat proyeksi
d_I dimensi (P q, P k); makin kecil d_I, makin kasar skornya. Indexer nyata (DSA, MSA) dilatih dengan KL agar meniru
attention utama; di sini kualitasnya diwakili d_I.
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "project"))
from llm_mini.rng import Rng  # noqa: E402

D, DV, DIMAX = 32, 8, 32


def make_task(seed, T, needle_frac=0.3, noise=0.35):
    """Urutan pembangkitan (JavaScript wajib sama): 1) q: D normal → normalisasi; 2) j = 0..T−1: k_j (D normal → normalisasi),
    v_j (DV normal); 3) z: D normal, k_p = normalisasi(q + noise·z/√D), v_p = [3, 0, …, 0]; 4) P: DIMAX baris × D normal, /√D."""
    r = Rng(seed)
    q = np.array([r.normal() for _ in range(D)])
    q /= np.linalg.norm(q)
    K, V = np.zeros((T, D)), np.zeros((T, DV))
    for j in range(T):
        k = np.array([r.normal() for _ in range(D)])
        K[j] = k / np.linalg.norm(k)
        V[j] = [r.normal() for _ in range(DV)]
    p = int(math.floor(needle_frac * T))
    z = np.array([r.normal() for _ in range(D)])
    kp = q + noise * z / math.sqrt(D)
    K[p] = kp / np.linalg.norm(kp)
    V[p] = 0.0
    V[p, 0] = 3.0
    P = np.array([[r.normal() for _ in range(D)] for _ in range(DIMAX)]) / math.sqrt(D)
    return dict(q=q, K=K, V=V, p=p, P=P, T=T)


def attend(q, K, V, idx, s=16.0):
    """Attention softmax satu query atas key terpilih idx: w = softmax(s · K[idx] q), o = Σ w v."""
    sc = s * (K[idx] @ q)
    w = np.exp(sc - sc.max())
    w /= w.sum()
    return w @ V[idx], w


def run(task, B=64, k=4, dI=4, pool="max", local=True, s=16.0):
    q, K, V, p, T = task["q"], task["K"], task["V"], task["p"], task["T"]
    P = task["P"][:dI]                                     # indexer murah: proyeksi d_I dimensi
    o_full, w_full = attend(q, K, V, np.arange(T), s)      # acuan: attention penuh atas semua T key
    sc = (K @ P.T) @ (P @ q)                               # skor indexer per token: (P k_j)·(P q)
    nb = math.ceil(T / B)
    blocks = [sc[b * B:(b + 1) * B] for b in range(nb)]
    bs = np.array([blk.max() if pool == "max" else blk.mean() for blk in blocks])   # skor blok (MSA: max)
    if local:
        bs[nb - 1] = np.inf                                # blok berisi query selalu dipilih
    sel = np.argsort(-bs, kind="stable")[:k]               # top-k blok (urut stabil)
    idx = np.concatenate([np.arange(b * B, min((b + 1) * B, T)) for b in sorted(sel)])
    o_sp, _ = attend(q, K, V, idx, s)                      # attention penuh hanya di dalam blok terpilih
    return dict(needle_block=p // B, selected=sorted(int(b) for b in sel), hit=bool(p // B in set(sel.tolist())),
                rel_err=float(np.linalg.norm(o_sp - o_full) / np.linalg.norm(o_full)), w_needle_full=float(w_full[p]),
                keys=int(len(idx)), frac=len(idx) / T, o_full=o_full, o_sparse=o_sp)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cepat", action="store_true")
    ap.add_argument("--pool", default="max", choices=["max", "mean"])
    args = ap.parse_args()
    t0 = time.time()
    cache = {}

    def task(seed, T):
        if (seed, T) not in cache:
            cache[(seed, T)] = make_task(seed, T)
        return cache[(seed, T)]

    t7 = task(7, 4096)
    print("cek generator seed 7, T 4096: q[:3] =", np.round(t7["q"][:3], 6), " K[0,:3] =", np.round(t7["K"][0, :3], 6),
          " P[0,:3] =", np.round(t7["P"][0, :3], 6))
    kasus = [(7, 4096, 64, 4, 4, "max"), (7, 4096, 64, 4, 16, "max"), (7, 4096, 64, 1, 4, "max"), (7, 4096, 64, 64, 4, "max"),
             (11, 4096, 128, 16, 2, "max"), (11, 4096, 128, 16, 8, "mean"), (3, 2048, 32, 8, 4, "max")]
    print("seed    T    B   k  dI pool | blok jarum | terpilih                         | kena | galat relatif | bobot jarum (penuh) | kunci (fraksi)")
    for sd, T, B, k, dI, pool in kasus:
        r = run(task(sd, T), B=B, k=k, dI=dI, pool=pool)
        sel = r["selected"] if len(r["selected"]) <= 8 else f"{len(r['selected'])} blok"
        print(f"{sd:4d} {T:5d} {B:4d} {k:3d} {dI:3d} {pool:4s} | {r['needle_block']:10d} | {str(sel):32s} | {'ya' if r['hit'] else 'tidak':4s} |"
              f" {r['rel_err']:.6f}      | {r['w_needle_full']:.6f}            | {r['keys']} ({r['frac']:.4f})")
    r = run(t7, B=64, k=4, dI=16)
    print("o_full[:3] seed 7 =", np.round(r["o_full"][:3], 6), " o_sparse[:3] (dI 16) =", np.round(r["o_sparse"][:3], 6))
    print(f"({time.time() - t0:.1f} s)")
    if not args.cepat:
        print(f"\nPeluang blok jarum terpilih (100 seed 1000..1099, T 2048, B 64, skor blok {args.pool}, blok lokal dipaksa):")
        seeds = range(1000, 1100)
        for dI in [1, 2, 4, 8, 16, 32]:
            row = [sum(run(task(sd, 2048), B=64, k=k, dI=dI, pool=args.pool)["hit"] for sd in seeds) / 100 for k in (1, 2, 4, 8, 16)]
            print(f"  dI {dI:2d}: k 1 / 2 / 4 / 8 / 16 = " + " / ".join(f"{x:.2f}" for x in row), flush=True)
        print(f"selesai {time.time() - t0:.1f} s")
