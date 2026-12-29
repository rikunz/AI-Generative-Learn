"""probe_kontrol.py — linear probe "token di dalam kutipan" + tugas kontrol (Hewitt & Liang 2019) + uji kausal arah.

Tingkat verifikasi: [dijalankan] CPU, < 60 detik (opsi --mlp memakai scikit-learn, ±20–40 detik tambahan).
Modul M41, bagian s-probing. Jalankan dari folder modules/m41-interp-dasar/code/:
    python probe_kontrol.py                          # probe linear GD penuh, 6 titik baca, asli vs kontrol + uji arah
    python probe_kontrol.py --mlp 256                # tambah probe MLP 256 unit (kapasitas besar: menghafal tugas kontrol)
    python probe_kontrol.py --epochs 500 --lr 1.0 --l2 1e-3 --json out/probe.json
Data: residual stories260K di 6 titik (embedding, sesudah blok 0..4) untuk 1.281 token korpus uji (BOS dibuang).
Fitur = residual dibagi RMS-nya sendiri (float64). Label asli: jumlah karakter '"' pada token sebelum posisi t ganjil.
Label kontrol: tiap ID token 0..511 diberi 1 bila Rng(41).uniform() < fraksi positif data latih (berurutan, tetap per tipe).
Latih = cerita 0–5, uji = cerita 6–7 (dipisah per dokumen). Probe dan pembagian data sama dengan lab-probing di browser.
"""
import argparse
import json
import time

import numpy as np
import torch

from m41_umum import KORPUS, muat, nll
from llm_mini import hooks
from llm_mini.rng import Rng

TITIK = ["embed", "b0", "b1", "b2", "b3", "b4"]


def data(M, tok):
    L = M.config.n_layer
    fitur = {p: [] for p in TITIK}
    y, tipe, cerita, penutup = [], [], [], []
    for si, teks in enumerate(KORPUS):
        ids = tok.encode(teks)
        _, cache = hooks.run_with_cache(M, torch.tensor([ids]))
        R = [cache["blocks.0.hook_resid_pre"][0]] + [cache[f"blocks.{l}.hook_resid_post"][0] for l in range(L)]
        q = 0                                                     # jumlah '"' pada token sebelum posisi t
        for t, i in enumerate(ids):
            pc = tok.piece(i)
            if t >= 1:                                            # BOS dibuang
                y.append(q % 2)
                tipe.append(i)
                cerita.append(si)
                penutup.append(int(q % 2 == 1 and '"' in pc))
                for p, r in zip(TITIK, R):
                    v = r[t].double()
                    fitur[p].append((v / torch.sqrt((v * v).mean() + 1e-5)).numpy())
            q += pc.count('"')
    X = {p: np.stack(v) for p, v in fitur.items()}
    return X, np.array(y), np.array(tipe), np.array(cerita)


def sig(z):
    return 1.0 / (1.0 + np.exp(-z))


def gd_probe(X, y, lr=1.0, epochs=500, lam=1e-3):
    """Regresi logistik, gradient descent penuh, w = 0 dan b = 0 di awal: deterministik (sama dengan lab)."""
    n, d = X.shape
    w, b = np.zeros(d), 0.0
    for _ in range(epochs):
        g = sig(X @ w + b) - y
        w -= lr * (X.T @ g / n + lam * w)
        b -= lr * g.mean()
    return w, b


def akurasi(X, y, w, b):
    return float(((sig(X @ w + b) > 0.5).astype(int) == y).mean())


@torch.no_grad()
def uji_arah(M, tok, X, y, tr):
    """Hapus arah beda-rata-rata (di dalam − di luar kutipan) dari residual sesudah blok 2 di semua posisi, lalu ukur
    loss token penutup kutipan; pembanding: arah acak (Rng(5).normal). Versi sederhana amnesic probing."""
    u = X["b2"][(y == 1) & tr].mean(0) - X["b2"][(y == 0) & tr].mean(0)
    u /= np.linalg.norm(u)
    rr = Rng(5)
    acak = np.array([rr.normal() for _ in range(M.config.n_embd)])
    acak /= np.linalg.norm(acak)

    def loss(arah):
        tot = n = tc = nc = 0.0
        for teks in KORPUS:
            ids = tok.encode(teks)
            fwd = {}
            if arah is not None:
                dv = torch.tensor(arah, dtype=torch.float32)
                fwd = {"blocks.2.hook_resid_post": lambda t, _: t - (t @ dv)[..., None] * dv}
            lg = hooks.run_with_hooks(M, torch.tensor([ids]), fwd)
            nl = nll(lg, ids).numpy()
            q, tutup = 0, []
            for i in ids:
                pc = tok.piece(i)
                tutup.append(int(q % 2 == 1 and '"' in pc))
                q += pc.count('"')
            cf = np.array(tutup[1:])                              # target posisi t+1 adalah penutup kutipan?
            tot += nl.sum(); n += len(nl); tc += nl[cf == 1].sum(); nc += cf.sum()
        return round(float(tot / n), 4), round(float(tc / nc), 4), int(nc)
    return dict(dasar=loss(None), hapus_arah_probe=loss(u), hapus_arah_acak=loss(acak))


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--epochs", type=int, default=500)
    ap.add_argument("--lr", type=float, default=1.0)
    ap.add_argument("--l2", type=float, default=1e-3)
    ap.add_argument("--mlp", type=int, default=0, help="unit tersembunyi probe MLP scikit-learn (0 = tidak)")
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    t0 = time.time()
    M, tok = muat()
    X, y, tipe, cerita = data(M, tok)
    tr, te = cerita <= 5, cerita > 5
    p_pos = float(y[tr].mean())                                   # pecahan persis, bukan 0,2523 yang dibulatkan
    rc = Rng(41)
    ctrl = np.array([1 if rc.uniform() < p_pos else 0 for _ in range(512)])
    yc = ctrl[tipe]
    mayor = max(y[te].mean(), 1 - y[te].mean())
    print(f"DATA n {len(y)} | latih {tr.sum()} (positif {p_pos:.4f}) | uji {te.sum()} (positif {y[te].mean():.4f}, "
          f"baseline mayoritas {mayor:.4f}) | kontrol: positif latih {yc[tr].mean():.4f}, mayoritas uji "
          f"{max(yc[te].mean(), 1 - yc[te].mean()):.4f} | label kontrol ID 0–19 {ctrl[:20].tolist()}")
    hasil = {}
    print(f"{'titik':>6} | asli latih  uji | kontrol latih  uji | selektivitas | ‖w‖ asli, b")
    for p in TITIK:
        w, b = gd_probe(X[p][tr], y[tr], a.lr, a.epochs, a.l2)
        wc, bc = gd_probe(X[p][tr], yc[tr], a.lr, a.epochs, a.l2)
        r = dict(asli_latih=akurasi(X[p][tr], y[tr], w, b), asli_uji=akurasi(X[p][te], y[te], w, b),
                 kontrol_latih=akurasi(X[p][tr], yc[tr], wc, bc), kontrol_uji=akurasi(X[p][te], yc[te], wc, bc),
                 w_norm=float(np.linalg.norm(w)), b=float(b))
        r["selektivitas"] = r["asli_uji"] - r["kontrol_uji"]
        hasil[p] = {k: round(v, 4) for k, v in r.items()}
        print(f"{p:>6} | {r['asli_latih']:.4f} {r['asli_uji']:.4f} | {r['kontrol_latih']:.4f} {r['kontrol_uji']:.4f} | "
              f"{r['selektivitas']:+.4f} | {r['w_norm']:.4f}, {r['b']:.4f}")
    if a.mlp:
        from sklearn.neural_network import MLPClassifier
        print(f"MLP probe ({a.mlp} unit, scikit-learn MLPClassifier, random_state=0, alpha=1e-4):")
        for p in TITIK:
            m1 = MLPClassifier(hidden_layer_sizes=(a.mlp,), max_iter=3000, random_state=0, alpha=1e-4).fit(X[p][tr], y[tr])
            m2 = MLPClassifier(hidden_layer_sizes=(a.mlp,), max_iter=3000, random_state=0, alpha=1e-4).fit(X[p][tr], yc[tr])
            ra, rk = m1.score(X[p][te], y[te]), m2.score(X[p][te], yc[te])
            hasil[p].update(mlp_asli_uji=round(ra, 4), mlp_kontrol_uji=round(rk, 4), mlp_selektivitas=round(ra - rk, 4))
            print(f"{p:>6} | asli uji {ra:.4f} | kontrol uji {rk:.4f} | selektivitas {ra - rk:+.4f}")
    ua = uji_arah(M, tok, X, y, tr)
    print("UJI ARAH (loss semua token, loss token penutup kutipan, jumlah penutup):", ua)
    if a.json:
        json.dump(dict(hasil=hasil, uji_arah=ua, label_kontrol_20=ctrl[:20].tolist(), p_pos=p_pos), open(a.json, "w"), indent=1)
        print("tersimpan:", a.json)
    print(f"waktu {time.time() - t0:.1f} detik (CPU, satu mesin, beban paralel)")


if __name__ == "__main__":
    main()
