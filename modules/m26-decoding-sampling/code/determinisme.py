"""determinisme.py — empat sumber ketidakdeterministikan yang bisa diukur di CPU: float tidak asosiatif, urutan
penjumlahan, batch variance pada matmul, dan perbedaan implementasi (numpy run.c vs GPT kursus) untuk model 260K;
plus satu hal yang memang deterministik: RNG ber-seed.

Tingkat verifikasi: [dijalankan] (CPU, < 10 detik). Modul M26, bagian s-determinisme.
Jalankan dari folder modules/m26-decoding-sampling/code/:
    python determinisme.py
Angka batch variance bergantung pada CPU, versi torch, dan jumlah thread; di mesin pembuat kursus (i7-12700H,
torch 2.16.0+cpu, 4 thread) hasilnya seperti di README.
"""
import struct

import numpy as np

import m26_util as U


def logit_runc(path, ids):
    """Forward numpy semantik llama2.c run.c (independen dari kelas GPT kursus)."""
    raw = open(path, "rb").read()
    dim, hid, L, H, KV, V, T = struct.unpack("7i", raw[:28])
    V = abs(V)
    f = np.frombuffer(raw[28:], dtype=np.float32)
    o = 0

    def take(*s):
        nonlocal o
        n = int(np.prod(s)); a = f[o:o + n].reshape(s); o += n; return a

    hs, kvd = dim // H, dim * KV // H
    emb, ra, wq, wk, wv = take(V, dim), take(L, dim), take(L, dim, dim), take(L, kvd, dim), take(L, kvd, dim)
    wo, rf, w1, w2, w3, rfin = take(L, dim, dim), take(L, dim), take(L, hid, dim), take(L, dim, hid), take(L, hid, dim), take(dim)
    kc, vc = np.zeros((L, T, kvd), np.float32), np.zeros((L, T, kvd), np.float32)
    fr = (1.0 / np.power(np.float32(10000.0), (np.arange(0, dim, 2) % hs).astype(np.float32) / np.float32(hs))).astype(np.float32)
    rms = lambda x, w: w * (x / np.sqrt(np.mean(x * x) + np.float32(1e-5)))

    def rope(v, pos):
        n = v.shape[0] // 2; ang = np.float32(pos) * fr[:n]; c, s = np.cos(ang), np.sin(ang)
        out = np.empty_like(v); out[0::2] = v[0::2] * c - v[1::2] * s; out[1::2] = v[0::2] * s + v[1::2] * c
        return out

    for pos, tok in enumerate(ids):
        x = emb[tok].copy()
        for l in range(L):
            xb = rms(x, ra[l]); q = rope(wq[l] @ xb, pos); kc[l, pos] = rope(wk[l] @ xb, pos); vc[l, pos] = wv[l] @ xb
            out = np.empty(dim, np.float32)
            for h in range(H):
                g = h // (H // KV)
                sc = kc[l, :pos + 1, g * hs:(g + 1) * hs] @ q[h * hs:(h + 1) * hs] / np.sqrt(np.float32(hs))
                sc = np.exp(sc - sc.max()); sc /= sc.sum()
                out[h * hs:(h + 1) * hs] = sc @ vc[l, :pos + 1, g * hs:(g + 1) * hs]
            x = x + wo[l] @ out
            xb = rms(x, rf[l]); h1, h3 = w1[l] @ xb, w3[l] @ xb
            x = x + w2[l] @ ((h1 / (1 + np.exp(-h1))) * h3)
    return emb @ rms(x, rfin)


def main():
    import torch
    torch.set_num_threads(4)
    a = np.array([1e8, 1.0, -1e8, 1.0], np.float32)
    print("1. float32 tidak asosiatif:")
    print(f"   ((1e8 + 1) − 1e8) + 1 = {float(((a[0] + a[1]) + a[2]) + a[3])}   ·   ((1e8 − 1e8) + 1) + 1 = {float(((a[0] + a[2]) + a[1]) + a[3])}")
    x = torch.randn(64, 4096, generator=torch.Generator().manual_seed(0))
    w = torch.randn(4096, 512, generator=torch.Generator().manual_seed(1))
    s1, s2 = torch.sum(x[0]), torch.sum(x[0].flip(0))
    print(f"2. jumlah 4.096 angka, urutan terbalik: selisih {float((s1 - s2).abs()):.2e} (identik: {bool(torch.equal(s1, s2))})")
    r1, r64 = (x[:1] @ w)[0], (x @ w)[0]
    print(f"3. batch variance: baris 0 dari x[:1] @ w vs x @ w (64 × 4.096 · 4.096 × 512): selisih maks {float((r1 - r64).abs().max()):.2e} "
          f"(identik: {bool(torch.equal(r1, r64))})")
    vocab, scores = U.muat_tok()
    ids = U.encode("Once upon a time", vocab, scores)
    zn = logit_runc(U.ambil("stories260K.bin"), ids).astype(np.float64)
    zt = U.logit_akhir(U.muat_gpt(), ids)
    print(f"4. logit 260K \"Once upon a time\": numpy run.c vs GPT kursus (torch) selisih maks {np.abs(zn - zt).max():.2e}; "
          f"argmax sama: {int(zn.argmax()) == int(zt.argmax())}")
    g1, g2 = torch.Generator().manual_seed(1948), torch.Generator().manual_seed(1948)
    pp = torch.tensor([0.5, 0.3, 0.2])
    m1 = torch.multinomial(pp, 10, replacement=True, generator=g1).tolist()
    m2 = torch.multinomial(pp, 10, replacement=True, generator=g2).tolist()
    print(f"5. RNG ber-seed: dua Generator seed 1948 → {m1} dan {m2} (identik: {m1 == m2})")
    print(f"   torch.use_deterministic_algorithms tersedia: {hasattr(torch, 'use_deterministic_algorithms')} (torch {torch.__version__})")


if __name__ == "__main__":
    main()
