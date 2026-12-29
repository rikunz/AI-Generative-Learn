"""kuantisasi_dari_nol.py — semua contoh angka M38 dari rumus, tanpa model dan tanpa training.

Tingkat verifikasi: [dijalankan] (numpy 2.5.5, CPU, < 1 detik). Modul: M38 Kuantisasi, Distilasi & Model Kecil.
Jalankan dari folder modules/m38-kuantisasi-distilasi/code/:
    python kuantisasi_dari_nol.py                      # contoh modul (vektor 6 angka, 8/4/3 bit)
    python kuantisasi_dari_nol.py --x 0.12,-0.80,0.33,1.45,-0.07,0.60 --bits 4    # Latihan 38.1
Mencetak: (1) kuantisasi seragam asimetris dan simetris, (2) per tensor vs per kanal pada matriks 2×4,
(3) ternary absmean BitNet b1.58, (4) memori Llama 3.1 8B pada lima format, (5) loss distilasi T = 1, 2, 4.
Angka harus sama dengan sidecar research/data/R38-kuantisasi-distilasi.json (bagian vektor_uji, memori_8b).
"""
import argparse
import math

import numpy as np


def kuantisasi(x, bits, skema="asym"):
    x = np.asarray(x, dtype=np.float64)                # hitung dalam float64
    if skema == "asym":
        qmax = 2**bits - 1                              # kode 0 … 2^b − 1
        lo, hi = min(x.min(), 0.0), max(x.max(), 0.0)   # rentang wajib memuat 0
        s = (hi - lo) / qmax                            # skala
        z = int(np.clip(np.round(-lo / s), 0, qmax))    # titik nol
        q = np.clip(np.round(x / s) + z, 0, qmax).astype(int)
        return s, z, q, s * (q - z)                     # x̂ = s (q − z)
    qmax = 2**(bits - 1) - 1                            # simetris: kode −qmax … qmax
    s = np.abs(x).max() / qmax
    q = np.clip(np.round(x / s), -qmax, qmax).astype(int)
    return s, 0, q, s * q


def bagian_seragam(x, daftar_bits):
    print("== 1. Kuantisasi seragam ==")
    for skema in ("asym", "sym"):
        for bits in daftar_bits:
            s, z, q, xh = kuantisasi(x, bits, skema)
            galat = np.abs(xh - np.asarray(x)).max()
            print(f"{skema} {bits} bit s={s:.6f} z={z} q={q.tolist()} galat={galat:.6f} s/2={s/2:.6f}")
            print(f"    x_hat = {[round(float(v), 6) for v in xh]}")
    print(np.round([2.5, -2.5, 3.5]))                  # pembulatan ke genap


def per_tensor_vs_kanal():
    print("\n== 2. Per tensor vs per kanal (4 bit simetris) ==")
    W = np.array([[0.02, -0.05, 0.03, 0.01], [1.2, -0.4, 0.8, -2.0]])
    qmax = 7
    for nama, s in (("per tensor", np.abs(W).max() / qmax), ("per kanal", np.abs(W).max(axis=1, keepdims=True) / qmax)):
        q = np.clip(np.round(W / s), -qmax, qmax)
        Wh = s * q
        galat = [float(np.linalg.norm(Wh[i] - W[i]) / np.linalg.norm(W[i])) for i in range(2)]
        print(f"{nama}: s={np.round(np.ravel(s), 7).tolist()} q={q.astype(int).tolist()}")
        print(f"    galat relatif per baris = {[round(g, 4) for g in galat]}")


def ternary_absmean():
    print("\n== 3. Ternary absmean (BitNet b1.58) ==")
    w = np.array([0.31, -0.02, -0.47, 0.08, 0.15, -0.26])
    g = np.abs(w).mean()                                # gamma = rata-rata |W|
    q = np.clip(np.round(w / (g + 1e-8)), -1, 1).astype(int)
    print(f"gamma={g:.6f} q={q.tolist()} w_hat={[round(float(v), 6) for v in g * q]}")
    print(f"log2(3) = {math.log2(3):.6f} bit; 5 trit per byte (3^5 = {3**5}) -> {8 / 5} bit per bobot")


def memori_8b():
    print("\n== 4. Memori bobot Llama 3.1 8B (8.030.261.248 parameter) ==")
    P = 8_030_261_248
    for nama, bpw in (("FP32", 32), ("BF16", 16), ("Q8_0", 8.5), ("Q4_K_M (rata-rata berkas)", 4.8944), ("TQ1_0", 1.6875)):
        b = P * bpw / 8
        print(f"{nama:26s} bpw={bpw:<7} byte={b:,.0f}  {b / 1e9:.2f} GB  {b / 2**30:.2f} GiB")
    print(f"rasio BF16 / Q4_K_M = {16 / 4.8944:.2f}x")


def softmax(z, T):
    z = np.asarray(z, dtype=np.float64) / T
    e = np.exp(z - z.max())
    return e / e.sum()


def loss_distilasi():
    print("\n== 5. Loss distilasi T^2 * KL(guru || murid) ==")
    zg, zm = [4.0, 2.5, 0.5, -1.0], [3.0, 1.0, 1.0, 0.0]
    for T in (1, 2, 4):
        pg, pm = softmax(zg, T), softmax(zm, T)
        kl = float((pg * np.log(pg / pm)).sum())
        grad = T * (pm - pg)                            # turunan T^2*KL terhadap logit murid
        print(f"T={T}: p_guru={np.round(pg, 4).tolist()} p_murid={np.round(pm, 4).tolist()}")
        print(f"    KL={kl:.5f}  T^2*KL={T * T * kl:.5f}  grad={np.round(grad, 4).tolist()}")
    print(f"CE label keras (kelas 0, T=1) = {-math.log(softmax(zm, 1)[0]):.5f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--x", default="-1.30,-0.45,0.07,0.38,0.91,2.40", help="daftar angka dipisah koma")
    ap.add_argument("--bits", default="8,4,3", help="daftar bit dipisah koma")
    a = ap.parse_args()
    x = [float(v) for v in a.x.split(",")]
    bits = [int(v) for v in a.bits.split(",")]
    bagian_seragam(x, bits)
    if a.x == ap.get_default("x"):                      # contoh modul lengkap hanya untuk vektor bawaan
        per_tensor_vs_kanal()
        ternary_absmean()
        memori_8b()
        loss_distilasi()
