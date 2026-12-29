r"""Statistik "FFN sebagai memori" untuk SEMUA 860 neuron FFN stories260K (5 lapis × 172).

Modul M12 · bagian s-ffn · data histogram untuk lab-ffn-memori.
Tingkat verifikasi: [dijalankan] (inferensi CPU model publik kecil; bukan training).

Langkah:
 1. Bangkitkan ulang korpus 300 cerita dengan resep R01 §4.4 (prompt kosong = BOS, suhu 1,0, satu
    numpy.random.default_rng(1948), maks. 200 langkah, berhenti di BOS). Id token hasil sampling dipakai apa adanya,
    karena encode ulang teks tidak selalu memberi id yang sama (sampling bisa memilih pemotongan non-kanonik).
    Teksnya dicek terhadap aset kursus korpus260k (SHA-256 gabungan teks).
 2. Forward PyTorch seluruh cerita, tangkap mlp_act[l] = silu(w1·x̂) * (w3·x̂) di setiap posisi yang punya token berikutnya.
 3. Per neuron j di lapis l: proyeksi value ke vocabulary  E · (g_final ⊙ w2[:, j])  (E = embedding = unembedding, tied);
    agree10 = fraksi 50 posisi teraktif yang token BERIKUTNYA masuk 10 besar proyeksi itu (peluang acak 10/512 = 0,0195).

Pemakaian (dari folder modul):  python code/statistik_neuron_ffn.py [--json keluaran.json] [--persis]
  --persis : pakai loop per head persis seperti skrip M01 (lebih lambat) bila hash korpus tidak cocok.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from stories260k import Model260K, muat  # noqa: E402

torch.set_num_threads(4)
ASET_KORPUS = Path(__file__).resolve().parents[3] / "assets" / "models" / "korpus260k.js"
# 24 neuron yang dipilih riset R12 (sidecar ffn_neuron_260k): lapis 0–3 lima neuron, lapis 4 empat
NEURON_RISET = [(0, 132), (0, 66), (0, 79), (0, 157), (0, 140), (1, 23), (1, 22), (1, 41), (1, 162), (1, 114),
                (2, 121), (2, 16), (2, 171), (2, 10), (2, 160), (3, 73), (3, 75), (3, 133), (3, 14), (3, 71),
                (4, 53), (4, 98), (4, 16), (4, 97)]


class Runner:
    """Forward satu token dengan KV cache (numpy float32), semantik run.c. vektor=True: head digabung dalam einsum."""

    def __init__(self, cfg, W, vektor=True):
        self.c, self.W, self.vektor = cfg, W, vektor
        self.kc = np.zeros((cfg["L"], cfg["T"], cfg["kvd"]), np.float32)
        self.vc = np.zeros_like(self.kc)
        hd = (np.arange(0, cfg["dim"], 2) % cfg["hs"]).astype(np.float32)
        self.freq = (1.0 / np.power(np.float32(10000.0), hd / np.float32(cfg["hs"]))).astype(np.float32)

    @staticmethod
    def rms(x, w):
        return w * (x / np.sqrt(np.mean(x * x) + np.float32(1e-5)))

    def rope(self, v, pos):
        n = v.shape[0] // 2
        ang = np.float32(pos) * self.freq[:n]
        c, s = np.cos(ang), np.sin(ang)
        v0, v1 = v[0::2].copy(), v[1::2].copy()
        out = np.empty_like(v)
        out[0::2], out[1::2] = v0 * c - v1 * s, v0 * s + v1 * c
        return out

    def forward(self, tok, pos):
        c, W = self.c, self.W
        H, KV, hs = c["H"], c["KV"], c["hs"]
        kvm = H // KV
        x = W["emb"][tok].copy()
        for l in range(c["L"]):
            xb = self.rms(x, W["rms_att"][l])
            q = self.rope(W["wq"][l] @ xb, pos)
            k = self.rope(W["wk"][l] @ xb, pos)
            self.kc[l, pos], self.vc[l, pos] = k, W["wv"][l] @ xb
            out = np.empty(c["dim"], np.float32)
            if self.vektor:                                    # semua head sekaligus
                K = self.kc[l, :pos + 1].reshape(pos + 1, KV, hs)
                Vv = self.vc[l, :pos + 1].reshape(pos + 1, KV, hs)
                sc = np.einsum("grd,tgd->grt", q.reshape(KV, kvm, hs), K) / np.sqrt(np.float32(hs))
                sc = np.exp(sc - sc.max(-1, keepdims=True))
                sc /= sc.sum(-1, keepdims=True)
                out[:] = np.einsum("grt,tgd->grd", sc, Vv).reshape(-1)
            else:                                              # loop per head (aritmetika skrip M01)
                for h in range(H):
                    g = h // kvm
                    kh = self.kc[l, :pos + 1, g * hs:(g + 1) * hs]
                    vh = self.vc[l, :pos + 1, g * hs:(g + 1) * hs]
                    sc = kh @ q[h * hs:(h + 1) * hs] / np.sqrt(np.float32(hs))
                    sc = np.exp(sc - sc.max())
                    sc /= sc.sum()
                    out[h * hs:(h + 1) * hs] = sc @ vh
            x = x + W["wo"][l] @ out
            xb = self.rms(x, W["rms_ffn"][l])
            h1, h3 = W["w1"][l] @ xb, W["w3"][l] @ xb
            x = x + W["w2"][l] @ ((h1 / (1 + np.exp(-h1))) * h3)
        return W["cls"] @ self.rms(x, W["rms_final"])


def bangkitkan(cfg, W, tok, vektor=True, n_cerita=300, maks=200, suhu=1.0):
    rng, cerita, ids_all = np.random.default_rng(1948), [], []
    for _ in range(n_cerita):
        r, t, pos, keping, ids = Runner(cfg, W, vektor), 1, 0, [], [1]
        while pos < maks:
            lg = r.forward(t, pos)
            p = np.exp((lg - lg.max()) / suhu)
            p /= p.sum()
            nxt = min(int(np.searchsorted(np.cumsum(p.astype(np.float64)), rng.random() * p.sum(dtype=np.float64))), len(p) - 1)
            pos += 1
            if nxt == 1:                                       # BOS = akhir cerita
                break
            keping.append(tok.piece(nxt, t))
            ids.append(nxt)
            t = nxt
        cerita.append("".join(keping).strip())
        ids_all.append(ids)
    return cerita, ids_all


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", default=None, help="tulis hasil (agree10 per neuron) ke berkas JSON")
    ap.add_argument("--persis", action="store_true", help="loop per head persis seperti skrip M01")
    a = ap.parse_args()
    t0 = time.time()
    cfg, W, tok = muat("aset")
    acuan = re.search(r'"sha256":\s*"([0-9a-f]{64})"', ASET_KORPUS.read_text(encoding="utf-8").split('"cerita": [')[0])
    cerita, K = bangkitkan(cfg, W, tok, vektor=not a.persis)
    h = hashlib.sha256("\n\n".join(cerita).encode("utf-8")).hexdigest()
    n_tok = sum(len(s) - 1 for s in K)
    print(f"korpus: {len(K)} cerita, {n_tok:,} token model, sha256 {h[:16]}… "
          f"{'= aset korpus260k' if acuan and h == acuan.group(1) else 'BEDA dengan aset (ulangi dengan --persis)'}"
          f" | {time.time() - t0:.1f} s")
    m = Model260K(cfg, W)
    L, Hd = cfg["L"], cfg["hidden"]
    acts, nxt = [[] for _ in range(L)], []
    for s in K:
        _, cap = m.run(s)
        for l in range(L):
            acts[l].append(cap["mlp_act"][l][1:-1].numpy())  # posisi 1..n-2: lewati BOS, wajib ada token berikutnya
        nxt.extend(s[2:])
    acts, nxt = [np.concatenate(x, 0) for x in acts], np.array(nxt)
    Eg = W["cls"] * W["rms_final"]                              # (512, 64): unembedding dengan skala norm akhir
    agree = np.zeros((L, Hd))
    for l in range(L):
        proj = Eg @ W["w2"][l]                                  # (512, 172) proyeksi value tiap neuron
        rank = np.argsort(np.argsort(-proj, 0), 0)              # peringkat token per neuron (0 = paling didorong)
        for j in range(Hd):
            top = np.argpartition(-acts[l][:, j], 50)[:50]
            agree[l, j] = (rank[nxt[top], j] < 10).mean()
    flat = agree.reshape(-1)
    med = [round(float(np.median(agree[l])), 3) for l in range(L)]
    print(f"posisi: {len(nxt):,} | neuron: {flat.size}")
    print(f"agree10 semua neuron: median {np.median(flat):.2f} · rata-rata {flat.mean():.4f} · persentil 90 {np.quantile(flat, .9):.2f} · peluang acak {10 / 512:.4f}")
    print("median per lapis:", med)
    print("neuron agree10 ≥ 0,5 per lapis:", [int((agree[l] >= 0.5).sum()) for l in range(L)])

    # 24 neuron contoh (pilihan riset R12: per lapis neuron beraktivasi maks ≥ median lapisnya, agree10 tertinggi)
    where = [(si, p) for si, s in enumerate(K) for p in range(1, len(s) - 1)]
    cur = np.array([K[si][p] for si, p in where])
    distinct = np.zeros((L, Hd), int)
    for l in range(L):
        for j in range(Hd):
            distinct[l, j] = len(set(cur[np.argpartition(-acts[l][:, j], 50)[:50]].tolist()))
    print("median jumlah token pemicu berbeda di 50 posisi teraktif, per lapis:", [float(np.median(distinct[l])) for l in range(L)])
    pilih = []                                                   # ulangi aturan seleksi riset di korpus kanonik
    for l, k in zip(range(L), (5, 5, 5, 5, 4)):
        mx = acts[l].max(0)
        ok = [j for j in range(Hd) if mx[j] >= np.median(mx)]
        pilih.append(sorted(ok, key=lambda j: -agree[l, j])[:k])
    print("aturan seleksi di korpus kanonik:", [[f"L{l} n{j}" for j in js] for l, js in enumerate(pilih)])

    def tampil(i, prev=-1):                                     # potongan token untuk ditampilkan
        p = tok.vocab[i]
        if len(p) == 6 and p.startswith(b"<0x"):
            b = int(p[3:5], 16)
            return "\n" if b == 10 else chr(b) if 32 <= b < 127 else p.decode()
        return tok.piece(i, prev)

    neurons = []
    for l, j in NEURON_RISET:
        A = acts[l][:, j]
        order, tops, seen = np.argsort(-A, kind="stable"), [], set()
        for idx in order:
            si, p = where[idx]
            s0 = max(1, p - 8)
            c = {"left": "".join(tampil(t) for t in K[si][s0:p]), "tok": tampil(K[si][p]), "next": tampil(K[si][p + 1]),
                 "act": round(float(A[idx]), 3)}
            key = (c["left"][-10:], c["tok"])
            if key in seen:
                continue
            seen.add(key)
            tops.append(c)
            if len(tops) == 8:
                break
        proj = Eg @ W["w2"][l][:, j]
        up, dn = np.argsort(-proj)[:8], np.argsort(proj)[:5]
        neurons.append({"layer": l, "neuron": j, "agree10": round(float(agree[l, j]), 2), "distinct50": int(distinct[l, j]),
                        "max": round(float(A.max()), 3), "frac_pos": round(float((A > 0).mean()), 4), "top": tops,
                        "up": [[tampil(int(i)), round(float(proj[i]), 3)] for i in up],
                        "down": [[tampil(int(i)), round(float(proj[i]), 3)] for i in dn]})
        print(f"  L{l} n{j}: agree10 {agree[l, j]:.2f} · maks {A.max():.3f} · konteks teratas {tops[0]['left'][-12:]!r}+[{tops[0]['tok']}]→{tops[0]['next']!r}"
              f" · value ↑ {[tampil(int(i)) for i in up[:4]]}")
    print(f"selesai {time.time() - t0:.1f} s (satu mesin, beban paralel)")
    if a.json:
        Path(a.json).write_text(json.dumps({"agree10_x50": [[int(round(v * 50)) for v in agree[l]] for l in range(L)],
                                            "median_by_layer": med, "positions": int(len(nxt)), "sha256_korpus": h,
                                            "mean": round(float(flat.mean()), 4), "median": round(float(np.median(flat)), 3),
                                            "p90": round(float(np.quantile(flat, .9)), 3),
                                            "distinct50_median_by_layer": [float(np.median(distinct[l])) for l in range(L)],
                                            "neurons": neurons}, ensure_ascii=False), encoding="utf-8")
        print("ditulis:", a.json)


if __name__ == "__main__":
    main()
