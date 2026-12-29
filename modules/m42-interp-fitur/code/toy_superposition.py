r"""Toy model of superposition (Elhage dkk. 2022) dengan gradien manual + AdamW (semantik torch), NumPy murni.

Tingkat verifikasi: [dijalankan] — model mainan 15–32 parameter, ±1–4 dtk per konfigurasi di CPU. Ini hitungan
non-neural berskala mainan, bukan training model sungguhan (CURRICULUM §5). Algoritma = lab-toy-superposition dan
lab-fitur-3d (labs.js), yang memakai urutan RNG mulberry32 kursus; skrip ini memakai numpy default_rng, jadi angkanya
berbeda di digit akhir. Geometrinya sama pada kepadatan yang jauh dari transisi (mis. p = 0,05 → pentagon); di wilayah
transisi (p = 0,5) skrip ini memberi 4 fitur, sedangkan sapuan lab memberi 3 (1 pasang antipodal + 1 fitur di arah sendiri).

Model: h = W x,  x' = ReLU(Wᵀ W x + b),  W ∈ R^{m×n} (kolom i = arah fitur i),  loss = mean_{b,i} I_i (x_i − x'_i)².
Data: x_i = U[0,1] dengan peluang p (kepadatan), selain itu 0.

    python code/toy_superposition.py                       # sapuan n=5, m=2 + konfigurasi 3D (tabel di README)
    python code/toy_superposition.py --n 8 --m 3 --p 0.1 --imp 1
    python code/toy_superposition.py --n 2 --m 1 --imp-list 1,0.5 --sapu 0.2,0.3,0.4,0.5,0.6,0.7   # Latihan 42.1
    python code/toy_superposition.py --dua-fitur            # cek Monte Carlo ambang p* = 4·I2/(2 + 5·I2)
"""
from __future__ import annotations

import argparse
import json
import sys
import time

import numpy as np


def latih_toy(n=5, m=2, p=0.05, imp=None, steps=2000, B=256, lr=3e-3, wd=0.01, K=4, seed=0, relu=True):
    """Latih K restart sekaligus (tervektorisasi). Kembalikan W (K, m, n) dan b (K, n)."""
    rng = np.random.default_rng(seed)
    imp = np.ones(n) if imp is None else np.asarray(imp, dtype=float)
    W = rng.normal(0, np.sqrt(2 / (n + m)), (K, m, n))
    b = np.zeros((K, n))
    mW, vW, mb, vb = np.zeros_like(W), np.zeros_like(W), np.zeros_like(b), np.zeros_like(b)
    for t in range(1, steps + 1):
        v, g = rng.random((K, B, n)), rng.random((K, B, n))
        x = np.where(g < p, v, 0.0)
        h = np.einsum('kmn,kbn->kbm', W, x)
        z = np.einsum('kmn,kbm->kbn', W, h) + b[:, None]
        y = np.maximum(z, 0) if relu else z
        gz = 2 * imp * (y - x) / (B * n) * ((z > 0) if relu else 1.0)    # dL/dz untuk loss = mean_{b,i} I_i r²
        gW = np.einsum('kbm,kbn->kmn', h, gz) + np.einsum('kbm,kbn->kmn', np.einsum('kmn,kbn->kbm', W, gz), x)
        gb = gz.sum(1)
        bc1, bc2 = 1 - 0.9 ** t, 1 - 0.999 ** t
        for P, G, M, V in ((W, gW, mW, vW), (b, gb, mb, vb)):            # AdamW persis torch
            P *= 1 - lr * wd
            M[:] = 0.9 * M + 0.1 * G
            V[:] = 0.999 * V + 0.001 * G * G
            P -= lr / bc1 * M / (np.sqrt(V) / np.sqrt(bc2) + 1e-8)
    return W, b


def evaluasi(W, b, p, imp, relu=True, N=20000, seed=123):
    """Loss pada N sampel segar (set evaluasi tetap untuk semua restart)."""
    rng = np.random.default_rng(seed)
    n = W.shape[1]
    x = np.where(rng.random((N, n)) < p, rng.random((N, n)), 0.0)
    z = x @ W.T @ W + b
    y = np.maximum(z, 0) if relu else z
    return float((np.asarray(imp) * (y - x) ** 2).mean())


def geometri(W):
    """Norma kolom, dimensionalitas fitur D_i = ‖W_i‖² / Σ_j (Ŵ_i·W_j)², dan kosinus berpasangan."""
    nrm = np.linalg.norm(W, axis=0)
    Wh = W / np.maximum(nrm, 1e-12)
    D = nrm ** 2 / np.maximum(((Wh.T @ W) ** 2).sum(1), 1e-12)
    cos = Wh.T @ Wh
    return nrm, D, cos


def satu(n, m, p, imp, steps, K, seed, relu=True, cetak=True):
    t0 = time.time()
    W, b = latih_toy(n, m, p, imp, steps=steps, K=K, seed=seed, relu=relu)
    L = [evaluasi(W[k], b[k], p, imp, relu) for k in range(K)]
    k = int(np.argmin(L))
    nrm, D, cos = geometri(W[k])
    rep = nrm > 0.5
    iu = np.triu_indices(n, 1)
    cs = np.sort(np.round(cos[iu][rep[iu[0]] & rep[iu[1]]], 2))
    if cetak:
        print(f"n{n} m{m} p{p:g}{'' if relu else ' (linear)'}: L={L[k]:.5f} terwakili={int(rep.sum())} "
              f"norma={np.round(nrm, 2).tolist()} D={np.round(D, 3).tolist()} ΣD={D.sum():.3f} "
              f"b={np.round(b[k], 2).tolist()} | kos berpasangan (fitur terwakili) = {cs.tolist()} | {time.time() - t0:.1f} dtk")
    return {"W": np.round(W[k], 4).tolist(), "b": np.round(b[k], 4).tolist(), "loss": L[k], "D": np.round(D, 3).tolist()}


def dua_fitur(I2_list=(1.0, 0.5, 0.1), N=2_000_000, seed=0):
    """Hitungan tangan 2 fitur, 1 dimensi: 'abaikan fitur 2' vs 'antipodal', teori dan Monte Carlo."""
    rng = np.random.default_rng(seed)
    print("ambang p* = 4·I2/(2 + 5·I2):", {I2: round(4 * I2 / (2 + 5 * I2), 4) for I2 in I2_list})
    for p in (0.5, 0.6):
        x = np.where(rng.random((N, 2)) < p, rng.random((N, 2)), 0.0)
        abaikan = ((x[:, 1] - p / 2) ** 2).mean()                        # W=[1,0], b=(0, p/2): fitur 1 sempurna
        h = x[:, 0] - x[:, 1]                                             # W=[1,−1], b=0
        antipodal = ((np.maximum(h, 0) - x[:, 0]) ** 2 + (np.maximum(-h, 0) - x[:, 1]) ** 2).mean()
        print(f"p = {p}: abaikan {abaikan:.5f} (teori {p / 3 - p * p / 4:.5f}) | antipodal {antipodal:.5f} "
              f"(teori {p * p * 2 / 6:.5f}) → {'antipodal' if antipodal < abaikan else 'abaikan'} menang")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--n", type=int)
    ap.add_argument("--m", type=int)
    ap.add_argument("--p", type=float)
    ap.add_argument("--imp", type=float, default=0.9, help="dasar kepentingan r: I_i = r^i")
    ap.add_argument("--imp-list", type=str, default=None, help="kepentingan eksplisit, mis. 1,0.5")
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--restarts", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--linear", action="store_true", help="tanpa ReLU (model linear)")
    ap.add_argument("--sapu", type=str, default=None, help="daftar p dipisah koma")
    ap.add_argument("--dua-fitur", action="store_true")
    ap.add_argument("--json", type=str, default=None, help="simpan W, b terbaik per konfigurasi")
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    if a.dua_fitur:
        dua_fitur()
        return
    hasil = {}
    if a.n is None:                                                      # tabel bawaan (README dan halaman M42)
        imp5 = 0.9 ** np.arange(5)
        for p in (1.0, 0.5, 0.3, 0.2, 0.1, 0.05):
            hasil[f"n5_m2_p{p:g}"] = satu(5, 2, p, imp5, a.steps, a.restarts, a.seed)
        hasil["n5_m2_p0.05_linear"] = satu(5, 2, 0.05, imp5, a.steps, a.restarts, a.seed, relu=False)
        for n, p in ((8, 1.0), (8, 0.3), (8, 0.1), (6, 0.1), (4, 0.1)):
            hasil[f"n{n}_m3_p{p:g}"] = satu(n, 3, p, np.ones(n), a.steps, a.restarts, a.seed)
    else:
        imp = np.array([float(s) for s in a.imp_list.split(",")]) if a.imp_list else a.imp ** np.arange(a.n)
        for p in ([float(s) for s in a.sapu.split(",")] if a.sapu else [a.p]):
            hasil[f"n{a.n}_m{a.m}_p{p:g}"] = satu(a.n, a.m, p, imp, a.steps, a.restarts, a.seed, relu=not a.linear)
    if a.json:
        with open(a.json, "w", encoding="utf-8") as fh:
            json.dump(hasil, fh, indent=1)
        print("JSON:", a.json)


if __name__ == "__main__":
    main()
