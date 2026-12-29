"""Scaled dot-product attention dari nol: loop, matriks, dan F.scaled_dot_product_attention memberi angka yang sama.

[dijalankan] < 2 detik di CPU (torch 2.16.0+cpu). Jalankan dari folder modules/m10-self-attention/:
    ..\\..\\.work\\venv\\Scripts\\python.exe code\\attention_dari_nol.py

Isi:
  1. contoh 3 token "budi makan nasi", d = 4 (hitungan tangan di halaman M10, Lab 10.1), dengan dan tanpa causal mask;
  2. uji kesetaraan tiga implementasi (float32 dan float64, dengan dan tanpa mask);
  3. baris yang ter-mask penuh: softmax manual → NaN, SDPA → 0;
  4. is_causal=True untuk L ≠ S (rata kiri atas) vs causal_lower_right (rata kanan bawah);
  5. ekuivarian permutasi self-attention tanpa posisi;
  6. varians dot product q·k untuk d_k = 4, 64, 1.024 (alasan pembagi √d_k).
"""
from __future__ import annotations

import math
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.nn.attention.bias import causal_lower_right

torch.set_num_threads(4)


def attn_loop(Q, K, V, causal=False):
    """Versi paling eksplisit: dua loop (query i, key j). Q, K: (T, d_k), V: (T, d_v)."""
    T, dk = Q.shape
    out = torch.zeros(T, V.shape[1], dtype=Q.dtype)
    for i in range(T):
        skor = []
        for j in range(T):
            s = sum(Q[i, a] * K[j, a] for a in range(dk)) / math.sqrt(dk)      # dot product berskala
            skor.append(float("-inf") if (causal and j > i) else float(s))      # mask sebelum softmax
        m = max(skor)
        ex = [math.exp(s - m) for s in skor]                                    # softmax stabil: kurangi maksimum
        Z = sum(ex)
        for j in range(T):
            out[i] += (ex[j] / Z) * V[j]                                        # rata-rata berbobot value
    return out


def attn_mat(Q, K, V, causal=False):
    """Versi matriks: tiga baris inti."""
    S = Q @ K.T / math.sqrt(Q.shape[-1])                                        # (T, T)
    if causal:
        T = S.shape[0]
        S = S.masked_fill(~torch.tril(torch.ones(T, T, dtype=torch.bool)), float("-inf"))
    return torch.softmax(S, dim=-1) @ V


def attn_sdpa(Q, K, V, causal=False):
    """Versi PyTorch: satu panggilan (butuh dimensi batch di depan)."""
    return F.scaled_dot_product_attention(Q[None], K[None], V[None], is_causal=causal)[0]


def fmt(t, d=4):
    return np.array2string(t.numpy() if hasattr(t, "numpy") else np.asarray(t), precision=d, suppress_small=True,
                           floatmode="fixed", separator=", ")


def contoh_budi():
    print("== 1. Contoh 'budi makan nasi' (d = 4)")
    Q = torch.tensor([[1, 0, 1, 0], [0, 1, 0, 1], [1, 1, 0, 0]], dtype=torch.float64)
    K = torch.tensor([[1, 0, 0, 0], [0, 1, 0, 1], [1, 0, 1, 0]], dtype=torch.float64)
    V = torch.tensor([[2, 0, 0, 1], [0, 2, 0, 1], [0, 0, 2, 1]], dtype=torch.float64)
    S = Q @ K.T
    print("skor QK^T        :", fmt(S, 0).replace("\n", ""))
    print("skor / sqrt(4)   :", fmt(S / 2, 2).replace("\n", ""))
    for causal in (False, True):
        Sm = S / 2
        if causal:
            Sm = Sm.masked_fill(~torch.tril(torch.ones(3, 3, dtype=torch.bool)), float("-inf"))
        A = torch.softmax(Sm, dim=-1)
        O = A @ V
        selisih = (O - attn_sdpa(Q, K, V, causal)).abs().max().item()
        print(f"causal={causal}:")
        print("  bobot A   :", fmt(A).replace("\n", "\n              "))
        print("  keluaran O:", fmt(O).replace("\n", "\n              "))
        print(f"  selisih dengan F.scaled_dot_product_attention: {selisih:.1e}")


def uji_kesetaraan():
    print("== 2. Kesetaraan loop / matriks / SDPA (T = 5, d = 8, seed 0)")
    torch.manual_seed(0)
    for dt in (torch.float32, torch.float64):
        Q, K, V = (torch.randn(5, 8, dtype=dt) for _ in range(3))
        for c in (False, True):
            a, b, s = attn_loop(Q, K, V, c), attn_mat(Q, K, V, c), attn_sdpa(Q, K, V, c)
            print(f"  {str(dt):14s} causal={c!s:5s}  |loop - matriks| = {(a - b).abs().max().item():.2e}   "
                  f"|matriks - SDPA| = {(b - s).abs().max().item():.2e}")


def baris_tertutup():
    print("== 3. Baris yang ter-mask penuh (semua key dilarang)")
    torch.manual_seed(1)
    q = torch.randn(1, 1, 3, 4, requires_grad=True)
    k, v = torch.randn(1, 1, 3, 4), torch.randn(1, 1, 3, 4)
    boleh = torch.tensor([[False, False, False], [True, True, False], [True, True, True]])   # baris 0 kosong
    S = (q @ k.transpose(-2, -1)) / 2
    manual = torch.softmax(S.masked_fill(~boleh, float("-inf")), dim=-1)
    print("  softmax manual, baris 0      :", manual[0, 0, 0].detach().tolist())
    y = F.scaled_dot_product_attention(q, k, v, attn_mask=boleh)                 # SDPA: True = boleh dilihat
    print("  SDPA keluaran, baris 0       :", y[0, 0, 0].detach().tolist())
    y.sum().backward()
    print("  SDPA gradien q untuk baris 0 :", q.grad[0, 0, 0].tolist())
    try:
        F.scaled_dot_product_attention(q, k, v, attn_mask=boleh, is_causal=True)
    except RuntimeError as e:
        print("  attn_mask + is_causal        : RuntimeError:", str(e).split("\n")[0])


def kausal_L_ne_S():
    print("== 4. is_causal untuk L = 2 query, S = 5 key (V = identitas → keluaran = bobot)")
    q = torch.zeros(1, 1, 2, 4)                         # skor semua 0 → bobot rata di posisi yang boleh
    k = torch.zeros(1, 1, 5, 4)
    v = torch.eye(5)[None, None]
    kiri_atas = F.scaled_dot_product_attention(q, k, v, is_causal=True)[0, 0]
    kanan_bawah = F.scaled_dot_product_attention(q, k, v, attn_mask=causal_lower_right(2, 5))[0, 0]
    print("  is_causal=True (rata kiri atas)  :", fmt(kiri_atas).replace("\n", "\n" + " " * 38))
    print("  causal_lower_right(2, 5)         :", fmt(kanan_bawah).replace("\n", "\n" + " " * 38))


def ekuivarian():
    print("== 5. Ekuivarian permutasi (T = 5, d = 8, perm [2, 0, 4, 1, 3], float64)")
    g = torch.Generator().manual_seed(0)
    X = torch.randn(5, 8, dtype=torch.float64, generator=g)
    Wq, Wk, Wv = (torch.randn(8, 8, dtype=torch.float64, generator=g) for _ in range(3))
    P = torch.eye(5, dtype=torch.float64)[[2, 0, 4, 1, 3]]                       # matriks permutasi
    sa = lambda Z, c: attn_mat(Z @ Wq, Z @ Wk, Z @ Wv, c)
    for c in (False, True):
        d = (sa(P @ X, c) - P @ sa(X, c)).abs().max().item()
        print(f"  causal={c!s:5s}  max |SA(PX) - P SA(X)| = {d:.2e}")


def varians():
    print("== 6. Varians q·k, komponen bebas N(0, 1), 20.000 pasangan (numpy default_rng(0))")
    g = np.random.default_rng(0)
    for dk in (4, 64, 1024):
        q = g.standard_normal((20000, dk))
        k = g.standard_normal((20000, dk))
        s = (q * k).sum(1)
        print(f"  d_k = {dk:4d}: Var(q·k) = {s.var():8.2f} (teori {dk:4d}); sd = {s.std():6.2f}; "
              f"Var(q·k / sqrt(d_k)) = {(s / math.sqrt(dk)).var():.4f}")


if __name__ == "__main__":
    t0 = time.time()
    contoh_budi()
    uji_kesetaraan()
    baris_tertutup()
    kausal_L_ne_S()
    ekuivarian()
    varians()
    print(f"selesai {time.time() - t0:.2f} s")
