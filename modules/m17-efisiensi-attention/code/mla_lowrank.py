"""mla_lowrank.py — seberapa "low-rank" key dan value model kecil sungguhan? (M17, bagian MLA)

Tingkat verifikasi: [dijalankan]. Inferensi numpy float64 model publik stories260K (karpathy/tinyllamas, MIT),
tanpa training, < 30 detik CPU. Bobot dibaca dari aset kursus assets/models/stories260k.js (berkas .bin asli yang
dikodekan base64, tanpa perubahan) atau dari berkas .bin yang kamu unduh sendiri (--bin).

Jalankan dari folder modul (modules/m17-efisiensi-attention/):
    ..\\..\\.work\\venv\\Scripts\\python.exe code\\mla_lowrank.py
    ..\\..\\.work\\venv\\Scripts\\python.exe code\\mla_lowrank.py --layer 2 --rank 16

Langkah:
 1. Muat header llama2.c (7 int32) + bobot float32; forward semantik run.c: RMSNorm, RoPE pasangan bertetangga,
    GQA (query head h memakai KV head h // 2), SwiGLU.
 2. Cek kewarasan: logit terbesar untuk ids [1, 403, 407, 261, 378] harus 17,7994 di token 432 (p 0,9688).
 3. Greedy 251 langkah dari prompt itu → 256 token (sama dengan sidecar R17 kv_lowrank_260k.ids).
 4. Per layer: SVD tanpa centering untuk K pra-RoPE, K pasca-RoPE, V, dan [K pra | V]; rank untuk 90% / 99% energi.
 5. Galat relatif keluaran attention layer itu, ||O_r − O||_F / ||O||_F, bila hanya K (pra/pasca-RoPE), hanya V,
    atau keduanya dimampatkan ke rank r. Ini kompresi SESUDAH training; MLA sungguhan melatih proyeksinya dari awal.
"""
from __future__ import annotations

import argparse
import base64
import re
import struct
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]          # root kursus
ASET = ROOT / "assets" / "models" / "stories260k.js"


def baca_bin(path: str | None) -> bytes:
    if path:
        return Path(path).read_bytes()
    teks = ASET.read_text(encoding="utf-8")
    m = re.search(r"bin:\s*'([A-Za-z0-9+/=]+)'", teks) or re.search(r'"bin":\s*"([A-Za-z0-9+/=]+)"', teks)
    return base64.b64decode(m.group(1))


class Stories260K:
    """Forward numpy float64 dengan semantik llama2.c run.c (bobot baris-utama: keluaran x masukan)."""

    def __init__(self, raw: bytes):
        self.hdr = struct.unpack("7i", raw[:28])
        dim, hid, L, H, KV, V, T = self.hdr
        self.dim, self.hid, self.L, self.H, self.KV, self.V, self.T = dim, hid, L, H, KV, abs(V), T
        self.hs, self.kvd = dim // H, KV * (dim // H)
        w = np.frombuffer(raw[28:], dtype=np.float32)
        o = 0

        def take(*shape):
            nonlocal o
            n = int(np.prod(shape)); a = w[o:o + n].reshape(shape).astype(np.float64); o += n
            return a
        self.emb = take(self.V, dim); self.rms_att = take(L, dim)
        self.wq = take(L, dim, dim); self.wk = take(L, self.kvd, dim); self.wv = take(L, self.kvd, dim); self.wo = take(L, dim, dim)
        self.rms_ffn = take(L, dim); self.w1 = take(L, hid, dim); self.w2 = take(L, dim, hid); self.w3 = take(L, hid, dim)
        self.rms_f = take(dim)
        self.n_param = o                                      # 260.032; sisanya tabel freq_cis lama (tidak dipakai)

    @staticmethod
    def rms(x, g):
        return x / np.sqrt((x * x).mean(-1, keepdims=True) + 1e-5) * g

    def rope(self, x, pos):
        """x (T, n·hs): pasangan (2i, 2i+1) diputar sudut pos·10000^(−(2i mod hs)/hs) (konvensi llama2.c)."""
        i = np.arange(0, x.shape[1], 2); f = 1.0 / 10000 ** ((i % self.hs) / self.hs)
        ang = pos[:, None] * f[None, :]; c, s = np.cos(ang), np.sin(ang)
        y = x.copy(); x0, x1 = x[:, 0::2], x[:, 1::2]
        y[:, 0::2] = x0 * c - x1 * s; y[:, 1::2] = x0 * s + x1 * c
        return y

    def attend(self, q, k, v):
        """Attention causal per head; query head h memakai KV head h // (H/KV). Masukan sudah ber-RoPE."""
        T, hs, g = q.shape[0], self.hs, self.H // self.KV
        out = np.zeros((T, self.dim)); mask = np.tril(np.ones((T, T), bool))
        for h in range(self.H):
            kv = h // g
            sc = q[:, h * hs:(h + 1) * hs] @ k[:, kv * hs:(kv + 1) * hs].T / np.sqrt(hs)
            sc = np.where(mask, sc, -np.inf); a = np.exp(sc - sc.max(1, keepdims=True)); a /= a.sum(1, keepdims=True)
            out[:, h * hs:(h + 1) * hs] = a @ v[:, kv * hs:(kv + 1) * hs]
        return out

    def forward(self, ids, capture=False):
        T = len(ids); x = self.emb[ids].copy(); pos = np.arange(T, dtype=np.float64); caps = []
        for l in range(self.L):
            xb = self.rms(x, self.rms_att[l])
            q, k, v = xb @ self.wq[l].T, xb @ self.wk[l].T, xb @ self.wv[l].T
            qr, kr = self.rope(q, pos), self.rope(k, pos)
            o = self.attend(qr, kr, v)
            if capture:
                caps.append(dict(q=qr, kpre=k, kpost=kr, v=v, out=o, pos=pos))
            x = x + o @ self.wo[l].T
            xb = self.rms(x, self.rms_ffn[l]); h1 = xb @ self.w1[l].T
            x = x + (h1 / (1 + np.exp(-h1)) * (xb @ self.w3[l].T)) @ self.w2[l].T
        return self.rms(x, self.rms_f) @ self.emb.T, caps    # unembedding = embedding (shared)


def rank_energi(M, frac):
    s = np.linalg.svd(M, compute_uv=False); e = np.cumsum(s ** 2) / np.sum(s ** 2)
    return int(np.searchsorted(e, frac - 1e-12)) + 1


def lowrank(M, r):
    U, s, Vt = np.linalg.svd(M, full_matrices=False)
    return (U[:, :r] * s[:r]) @ Vt[:r]


def galat_keluaran(model, c, mode, r):
    """Galat relatif keluaran attention satu layer bila matriks tertentu dimampatkan ke rank r."""
    q, k, v = c["q"], c["kpost"], c["v"]
    if mode == "kpre":
        k = model.rope(lowrank(c["kpre"], r), c["pos"])        # mampatkan dulu, baru diputar (gaya MLA)
    elif mode == "kpost":
        k = lowrank(c["kpost"], r)                              # mampatkan K yang sudah diputar
    elif mode == "v":
        v = lowrank(c["v"], r)
    elif mode == "pisah":
        k = model.rope(lowrank(c["kpre"], r), c["pos"]); v = lowrank(c["v"], r)
    elif mode == "gabung":                                       # [K pra | V] dimampatkan bersama (laten gabungan)
        C = lowrank(np.concatenate([c["kpre"], c["v"]], 1), r)
        k = model.rope(C[:, :model.kvd], c["pos"]); v = C[:, model.kvd:]
    O = c["out"]; Or = model.attend(q, k, v)
    return float(np.linalg.norm(Or - O) / np.linalg.norm(O))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", default=None, help="path stories260K.bin (default: aset kursus)")
    ap.add_argument("--layer", type=int, default=None, help="cetak rinci satu layer")
    ap.add_argument("--rank", type=int, default=8)
    args = ap.parse_args()
    m = Stories260K(baca_bin(args.bin))
    print("header (dim, hidden, L, H, KV, V, T):", m.hdr, "| parameter:", m.n_param)
    lg, _ = m.forward([1, 403, 407, 261, 378])
    z = lg[-1]; p = np.exp(z - z.max()); p /= p.sum()
    print(f"kewarasan: logit maks {z.max():.4f} di token {int(z.argmax())}, p = {p.max():.4f}  (acuan 17,7994 / 432 / 0,9688)")

    ids = [1, 403, 407, 261, 378]
    for _ in range(251):                                         # greedy; forward penuh tiap langkah (cukup cepat)
        lg, _ = m.forward(ids); ids.append(int(lg[-1].argmax()))
    print("token greedy:", len(ids), "| 12 id awal:", ids[:12])
    _, caps = m.forward(ids, capture=True)

    print("\nrank untuk 90% / 99% energi (dari 32 kolom; [K|V] dari 64; acak = Gauss 256 x 64, numpy default_rng(0))")
    G = np.random.default_rng(0).standard_normal((len(ids), 64))
    print("layer | K pra-RoPE | K pasca-RoPE |    V    | [K pra|V] | acak")
    for l, c in enumerate(caps):
        KV = np.concatenate([c["kpre"], c["v"]], 1)
        cols = [f"{rank_energi(M, .9)} / {rank_energi(M, .99)}" for M in (c["kpre"], c["kpost"], c["v"], KV, G)]
        print(f"  {l}   | {cols[0]:^10} | {cols[1]:^12} | {cols[2]:^7} | {cols[3]:^9} | {cols[4]}")

    rs = [2, 4, 8, 16, 24, 32]
    print("\ngalat relatif keluaran attention ||O_r - O|| / ||O|| per rank r =", rs)
    for nama, mode in (("K pra-RoPE", "kpre"), ("K pasca-RoPE", "kpost"), ("V", "v"), ("K pra + V terpisah", "pisah")):
        for l in (0, 2, 4):
            print(f"  {nama:<18} layer {l}: " + "  ".join(f"{galat_keluaran(m, caps[l], mode, r):.4f}" for r in rs))
    print("  [K pra|V] gabung (r = 2, 4, 8, 16, 32, 64):")
    for l in range(m.L):
        print(f"    layer {l}: " + "  ".join(f"{galat_keluaran(m, caps[l], 'gabung', r):.4f}" for r in (2, 4, 8, 16, 32, 64)))

    if args.layer is not None:
        c, r = caps[args.layer], args.rank
        print(f"\nlayer {args.layer}, rank {r}: galat rekonstruksi K pra {np.linalg.norm(c['kpre'] - lowrank(c['kpre'], r)) / np.linalg.norm(c['kpre']):.4f},"
              f" V {np.linalg.norm(c['v'] - lowrank(c['v'], r)) / np.linalg.norm(c['v']):.4f}")
    print(f"\nmemori: rank r menyimpan r angka per token per layer; K dan V penuh = 2 x {m.KV} x {m.hs} = {2 * m.kvd} angka")


if __name__ == "__main__":
    main()
