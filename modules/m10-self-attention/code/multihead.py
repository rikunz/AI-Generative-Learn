"""Multi-head attention buatan sendiri = nn.MultiheadAttention, plus jebakan mask dan bobot rancangan tangan Lab 10.4.

[dijalankan] < 3 detik di CPU (torch 2.16.0+cpu). Jalankan dari folder modules/m10-self-attention/:
    ..\\..\\.work\\venv\\Scripts\\python.exe code\\multihead.py

Isi:
  1. MyMHA (qkv gabungan + SDPA + proyeksi keluaran) identik dengan nn.MultiheadAttention bila bobot disalin;
  2. jumlah parameter = 4d² + 4d, tidak bergantung pada jumlah head;
  3. jebakan: is_causal=True tanpa attn_mask, mask gaya SDPA yang dioper ke MHA, key_padding_mask penuh;
  4. bobot rancangan tangan Lab 10.4 (d = 10, h = 2): head "token sebelumnya" dan head "salinan paling awal".
"""
from __future__ import annotations

import math
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_num_threads(4)


def r(t, n=4):
    """Bulatkan tensor/array ke list float Python (cetakan rapi)."""
    return [round(float(v), n) for v in (t.tolist() if hasattr(t, "tolist") else t)]


class MyMHA(nn.Module):
    """Multi-head self-attention gaya nanoGPT: satu Linear untuk Q|K|V, SDPA, satu Linear untuk W_O."""

    def __init__(self, d: int, h: int):
        super().__init__()
        assert d % h == 0, "d harus habis dibagi h"
        self.d, self.h, self.dh = d, h, d // h
        self.qkv = nn.Linear(d, 3 * d)       # baris 0..d-1 = W_Q, d..2d-1 = W_K, 2d.. = W_V (konvensi (out, in))
        self.proj = nn.Linear(d, d)          # W_O

    def forward(self, x, causal=False):
        B, T, d = x.shape
        q, k, v = self.qkv(x).split(d, dim=-1)                                   # 3 × (B, T, d)
        q, k, v = (t.view(B, T, self.h, self.dh).transpose(1, 2) for t in (q, k, v))   # (B, h, T, d_head)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=causal)            # (B, h, T, d_head)
        return self.proj(y.transpose(1, 2).contiguous().view(B, T, d))           # gabung head → (B, T, d)


def paritas():
    print("== 1. MyMHA vs nn.MultiheadAttention (d = 16, h = 4, B = 2, T = 5)")
    torch.manual_seed(0)
    d, h, B, T = 16, 4, 2, 5
    ref, mine = nn.MultiheadAttention(d, h, batch_first=True).eval(), MyMHA(d, h).eval()
    with torch.no_grad():
        mine.qkv.weight.copy_(ref.in_proj_weight)
        mine.qkv.bias.copy_(ref.in_proj_bias)
        mine.proj.weight.copy_(ref.out_proj.weight)
        mine.proj.bias.copy_(ref.out_proj.bias)
        x = torch.randn(B, T, d)
        cm = torch.triu(torch.ones(T, T, dtype=torch.bool), diagonal=1)          # MHA: True = DILARANG
        y0, _ = ref(x, x, x)
        y1, w = ref(x, x, x, attn_mask=cm, need_weights=True, average_attn_weights=False)
        print(f"  tanpa mask : selisih maks = {(y0 - mine(x)).abs().max().item():.2e}")
        print(f"  kausal     : selisih maks = {(y1 - mine(x, causal=True)).abs().max().item():.2e}; "
              f"bobot per head {tuple(w.shape)}")
        fm = torch.zeros(T, T).masked_fill(cm, float("-inf"))                     # mask float setara
        y2, _ = ref(x, x, x, attn_mask=fm)
        print(f"  mask float (-inf) vs mask boolean: selisih = {(y2 - y1).abs().max().item():.2e}")
        y3, w3 = ref(x, x, x, attn_mask=cm, need_weights=False)
        print(f"  need_weights=False: bobot = {w3}, selisih keluaran = {(y3 - y1).abs().max().item():.2e}")


def tabel_parameter():
    print("== 2. Parameter nn.MultiheadAttention(d, h) = 4d² + 4d")
    for d, h in [(16, 1), (16, 4), (16, 16), (512, 8), (768, 1), (768, 12), (1024, 16)]:
        n = sum(p.numel() for p in nn.MultiheadAttention(d, h).parameters())
        print(f"  d = {d:4d}, h = {h:2d}, d_head = {d // h:4d}: {n:>9,} parameter   (4d²+4d = {4 * d * d + 4 * d:,})")


def jebakan():
    print("== 3. Jebakan mask")
    torch.manual_seed(0)
    d, h, T = 16, 4, 5
    mha = nn.MultiheadAttention(d, h, batch_first=True)
    x = torch.randn(1, T, d)
    cm = torch.triu(torch.ones(T, T, dtype=torch.bool), diagonal=1)
    mha.eval()
    with torch.no_grad():
        y_hint, _ = mha(x, x, x, is_causal=True, need_weights=False)            # hint TANPA attn_mask
        y_none, _ = mha(x, x, x, need_weights=False)
        y_caus, _ = mha(x, x, x, attn_mask=cm, need_weights=False)
    print(f"  (a) eval + no_grad, is_causal=True tanpa attn_mask: selisih vs tanpa mask = {(y_hint - y_none).abs().max().item():.2e}; "
          f"vs kausal sungguhan = {(y_hint - y_caus).abs().max().item():.2f}  → diabaikan diam-diam")
    mha.train()
    try:
        mha(x, x, x, is_causal=True)
        print("  (b) training: tidak ada error")
    except RuntimeError as e:
        print("  (b) training: RuntimeError:", str(e).split(". ")[0])
    mha.eval()
    with torch.no_grad():
        salah = torch.tril(torch.ones(T, T, dtype=torch.bool))                  # konvensi SDPA (True = boleh)
        _, w = mha(x, x, x, attn_mask=salah[:, :], need_weights=True)            # dioper ke MHA: artinya terbalik
    print("  (c) mask gaya SDPA dioper ke MHA, baris 0 (rata-rata head):", r(w[0, 0], 3))
    print("      baris terakhir:", r(w[0, -1], 3), "(ter-mask penuh)")
    kpm = torch.tensor([[True] * T])                                              # semua key contoh ini = padding
    with torch.no_grad():
        y_fast, _ = mha(x, x, x, key_padding_mask=kpm)
    mha.train()
    y_tw, _ = mha(x, x, x, key_padding_mask=kpm, need_weights=True)
    y_tn, _ = mha(x, x, x, key_padding_mask=kpm, need_weights=False)
    print(f"  (d) key_padding_mask penuh True: eval+no_grad → NaN? {bool(torch.isnan(y_fast).any())}; "
          f"training need_weights=True → NaN? {bool(torch.isnan(y_tw).any())}; "
          f"training need_weights=False → NaN? {bool(torch.isnan(y_tn).any())}")


def rancangan_tangan(b1=16.0, b2=48.0, g=8.0):
    """Bobot Lab 10.4. x_t = [onehot token A–D (4); onehot posisi 0–5 (6)], d = 10; W berbentuk (in, out); Q = X @ W_Q."""
    d = 10
    WQ, WK, WV = np.zeros((d, d)), np.zeros((d, d)), np.zeros((d, d))
    for t in range(1, 6):                 # head 1 (kolom 0–4): "token sebelumnya"
        WQ[4 + t, t - 1] = b1             #   query posisi t menyalakan dimensi t−1
    for j in range(5):
        WK[4 + j, j] = 1.0                #   key posisi j menyalakan dimensi j  → skor = b1·[j = t−1]
    for a in range(4):
        WV[a, a] = 1.0                    #   value = token (one-hot)
    for a in range(4):                    # head 2 (kolom 5–9): "salinan paling awal dari token yang sama"
        WQ[a, 5 + a] = b2
        WQ[a, 9] = 1.0                    #   dimensi 9 query = 1 untuk semua token
        WK[a, 5 + a] = 1.0
    for j in range(6):
        WK[4 + j, 9] = -g * j             #   dimensi 9 key = −γ·j  → skor = b2·[token sama] − γ·j
    for j in range(5):
        WV[4 + j, 5 + j] = 1.0            #   value = posisi (one-hot)
    return WQ, WK, WV


def lab_multihead():
    print("== 4. Bobot rancangan tangan Lab 10.4 disalin ke nn.MultiheadAttention(10, 2, bias=False)")
    WQ, WK, WV = rancangan_tangan()
    mha = nn.MultiheadAttention(10, 2, bias=False, batch_first=True).eval()
    with torch.no_grad():                 # PyTorch menyimpan (out, in) → transpose
        mha.in_proj_weight.copy_(torch.tensor(np.concatenate([WQ.T, WK.T, WV.T]), dtype=torch.float32))
        mha.out_proj.weight.copy_(torch.eye(10))
    print(f"  parameter = {sum(p.numel() for p in mha.parameters())} (= 4d² = {4 * 10 * 10})")

    def jalankan(seq):
        X = torch.zeros(1, len(seq), 10)
        for t, c in enumerate(seq):
            X[0, t, "ABCD".index(c)] = 1
            X[0, t, 4 + t] = 1
        T = len(seq)
        cm = torch.triu(torch.ones(T, T, dtype=torch.bool), diagonal=1)
        with torch.no_grad():
            Y, W = mha(X, X, X, attn_mask=cm, average_attn_weights=False)
        return Y[0], W[0]

    Y, W = jalankan("ABCABD")
    X = np.zeros((6, 10))
    for t, c in enumerate("ABCABD"):
        X[t, "ABCD".index(c)] = 1
        X[t, 4 + t] = 1
    Q, K = X @ WQ, X @ WK
    print("  ABCABD head 1, baris 3, skor/√5:", r(Q[3, :5] @ K[:4, :5].T / math.sqrt(5)))
    print("  ABCABD head 1, baris 3, bobot  :", r(W[0, 3]))
    print("  ABCABD head 2, baris 3, skor mentah:", r(Q[3, 5:] @ K[:4, 5:].T, 1),
          "/√5:", r(Q[3, 5:] @ K[:4, 5:].T / math.sqrt(5)))
    print("  ABCABD head 2, baris 3, bobot  :", r(W[1, 3]))
    print("  ABCABD head 2, baris 5, bobot  :", r(W[1, 5]))
    print("  ABCABD keluaran head 1 (token sebelumnya, dimensi 0–3) baris 5:", r(Y[5, :4], 3))
    print("  ABCABD keluaran head 2 (posisi salinan, dimensi 5–9) baris 4:", r(Y[4, 5:], 3))
    _, W = jalankan("AABB")
    print("  AABB head 2, baris 1:", r(W[1, 1]), "baris 3:", r(W[1, 3]))
    _, W = jalankan("DCBAD")
    print("  DCBAD head 2, baris 4:", r(W[1, 4]))


if __name__ == "__main__":
    t0 = time.time()
    paritas()
    tabel_parameter()
    jebakan()
    lab_multihead()
    print(f"selesai {time.time() - t0:.2f} s")
