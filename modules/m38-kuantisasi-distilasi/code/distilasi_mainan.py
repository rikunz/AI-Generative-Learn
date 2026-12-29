"""distilasi_mainan.py — distilasi mainan: murid softmax linear dari label keras vs soft label guru Bayes.

Tingkat verifikasi: [smoke] (training mainan 18 parameter, < 1 detik CPU; numpy saja). Modul: M38, lab-distilasi.
Jalankan dari folder modules/m38-kuantisasi-distilasi/code/:
    python distilasi_mainan.py            # 4 titik per kelas (24 titik, sama dengan lab dan sidecar R38)
    python distilasi_mainan.py --n 40     # Latihan 38.3: 240 titik latih
Data: 6 kelas Gaussian isotropik di lingkaran jari-jari 1, sigma 0,55. Guru = posterior Bayes eksak
z_c(x) = -||x - mu_c||^2 / (2 sigma^2). Murid: W (6x2), b (6), mulai nol, GD batch penuh lr 0,5, 400 langkah.
Gradien per contoh terhadap logit: keras softmax(z) - onehot(y); soft T (softmax(z/T) - softmax(z_guru/T));
campuran alpha*soft + (1-alpha)*keras; dibagi jumlah titik. Metrik pada grid 51x51 di [-2,5; 2,5]^2 berbobot densitas.
"""
import argparse
import math

import numpy as np

C, R, SIG = 6, 1.0, 0.55
MU = np.array([[R * math.cos(2 * math.pi * c / C), R * math.sin(2 * math.pi * c / C)] for c in range(C)])


def logit_guru(X):
    return -((X[:, None, :] - MU[None]) ** 2).sum(-1) / (2 * SIG ** 2)


def softmax(Z):
    Z = Z - Z.max(-1, keepdims=True)
    E = np.exp(Z)
    return E / E.sum(-1, keepdims=True)


def data(n_per_kelas):
    rng = np.random.default_rng(38)
    y = np.repeat(np.arange(C), n_per_kelas)
    X = np.round(MU[y] + SIG * rng.standard_normal((len(y), 2)), 3)
    return X, y


g = np.linspace(-2.5, 2.5, 51)
GX = np.array([[a, b] for b in g for a in g])
DENS = np.exp(logit_guru(GX)).sum(1)
DENS /= DENS.sum()
PG = softmax(logit_guru(GX))
BAYES = float((DENS * PG.max(1)).sum())


def latih(X, y, mode, T=1.0, alpha=1.0, langkah=400, lr=0.5, catat=(10, 50, 100, 200, 400)):
    W, b = np.zeros((C, 2)), np.zeros(C)
    Y = np.eye(C)[y]
    Pt = softmax(logit_guru(X) / T)
    hist = []
    for s in range(langkah + 1):
        if s in catat:
            P = softmax(GX @ W.T + b)
            acc = float((DENS * (PG * (P.argmax(1)[:, None] == np.arange(C))).sum(1)).sum())
            kl = float((DENS * (PG * (np.log(PG + 1e-300) - np.log(P + 1e-300))).sum(1)).sum())
            hist.append((s, acc, kl, float(np.linalg.norm(W))))
        if s == langkah:
            break
        Z = X @ W.T + b
        if mode == "keras":
            G = softmax(Z) - Y
        else:
            G = alpha * T * (softmax(Z / T) - Pt)                 # turunan T^2 KL terhadap logit murid
            if alpha < 1:
                G = G + (1 - alpha) * (softmax(Z) - Y)
        G /= len(y)
        W -= lr * G.T @ X
        b -= lr * G.sum(0)
    return hist


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=4, help="titik latih per kelas")
    a = ap.parse_args()
    X, y = data(a.n)
    print(f"{len(y)} titik latih; titik pertama {X[0].tolist()} kelas {y[0]}; batas Bayes {BAYES:.5f}")
    print("soft label titik pertama: T=1", np.round(softmax(logit_guru(X[:1]))[0], 6).tolist())
    print("                          T=4", np.round(softmax(logit_guru(X[:1]) / 4)[0], 6).tolist())
    for nama, kw in [("label keras", dict(mode="keras")), ("soft T=1", dict(mode="soft", T=1)),
                     ("soft T=4", dict(mode="soft", T=4)), ("campuran T=4 a=0.5", dict(mode="soft", T=4, alpha=0.5))]:
        h = latih(X, y, **kw)
        print(f"{nama:20s}", "  ".join(f"[{s}] acc {acc:.4f} kl {kl:.4f}" for s, acc, kl, _ in h), f"  |W|={h[-1][3]:.2f}")
