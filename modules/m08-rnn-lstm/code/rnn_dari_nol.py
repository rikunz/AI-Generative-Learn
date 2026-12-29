"""rnn_dari_nol.py — sel RNN tanh dan backprop through time (BPTT) yang ditulis tangan, dicek dengan autograd.

[dijalankan] Python 3.12 + torch 2.16.0+cpu di .work/venv, < 10 detik. Bukan training: satu forward dan satu backward
pada RNN kecil berbobot acak (float64), lalu:
  1. gradien BPTT manual dibandingkan dengan autograd PyTorch;
  2. torch.autograd.gradcheck (beda hingga numerik) pada fungsi loss yang sama;
  3. nn.RNN dengan bobot yang sama memberi h_T yang sama;
  4. contoh skalar 3 langkah (h_t = tanh(w h_{t-1} + u x_t)) untuk Gambar 8.3.

Jalankan dari folder modul:
    ../../.work/venv/Scripts/python.exe code/rnn_dari_nol.py
"""
import math

import torch

torch.set_num_threads(4)
torch.manual_seed(0)
DT = torch.float64


def rnn_forward(X, h0, Wxh, Whh, b):
    """X: (T, d); h0: (n,); Wxh: (n, d); Whh: (n, n); b: (n,). Kembalikan list h_0..h_T."""
    hs = [h0]
    for t in range(X.shape[0]):
        hs.append(torch.tanh(Wxh @ X[t] + Whh @ hs[-1] + b))
    return hs


def loss_fn(hs, Wy, targets):
    """Loss = jumlah cross-entropy prediksi token berikutnya dari setiap h_t (t = 1..T)."""
    L = 0.0
    for t, y in enumerate(targets, start=1):
        logits = Wy @ hs[t]
        L = L + torch.logsumexp(logits, 0) - logits[y]
    return L


def bptt_manual(X, h0, Wxh, Whh, b, Wy, targets):
    """BPTT ditulis tangan. Kembalikan gradien (dWxh, dWhh, db, dWy, dh0)."""
    hs = rnn_forward(X, h0, Wxh, Whh, b)                  # list h_0..h_T
    dWxh, dWhh, db, dWy = [torch.zeros_like(W) for W in (Wxh, Whh, b, Wy)]
    dh_next = torch.zeros_like(h0)                         # gradien yang datang dari langkah t+1
    for t in range(len(targets), 0, -1):
        p = torch.softmax(Wy @ hs[t], 0)
        dlogits = p.clone()
        dlogits[targets[t - 1]] -= 1.0                     # p - y
        dWy += torch.outer(dlogits, hs[t])
        dh = Wy.T @ dlogits + dh_next                      # dua jalur bertemu di h_t: keluaran + masa depan
        da = (1 - hs[t] ** 2) * dh                         # turunan tanh
        dWxh += torch.outer(da, X[t - 1])
        dWhh += torch.outer(da, hs[t - 1])                 # dijumlah atas semua langkah
        db += da
        dh_next = Whh.T @ da                               # diteruskan ke h_{t-1}: kali W_hh^T diag(1 - h^2)
    return dWxh, dWhh, db, dWy, dh_next


if __name__ == "__main__":
    T, d, n, V = 6, 3, 4, 5
    X = torch.randn(T, d, dtype=DT)
    h0 = torch.zeros(n, dtype=DT)
    Wxh = (0.5 * torch.randn(n, d, dtype=DT)).requires_grad_()
    Whh = (0.5 * torch.randn(n, n, dtype=DT)).requires_grad_()
    b = torch.zeros(n, dtype=DT, requires_grad=True)
    Wy = (0.5 * torch.randn(V, n, dtype=DT)).requires_grad_()
    targets = [1, 3, 0, 2, 4, 1]

    L = loss_fn(rnn_forward(X, h0, Wxh, Whh, b), Wy, targets)
    L.backward()
    man = bptt_manual(X, h0, Wxh.detach(), Whh.detach(), b.detach(), Wy.detach(), targets)
    for name, g_auto, g_man in zip(["Wxh", "Whh", "b", "Wy"], [Wxh.grad, Whh.grad, b.grad, Wy.grad], man[:4]):
        print(f"{name}: maks |manual - autograd| = {(g_auto - g_man).abs().max().item():.2e}")

    args = tuple(t.detach().requires_grad_() for t in (Wxh, Whh, b, Wy))
    ok = torch.autograd.gradcheck(lambda a, c, e, f: loss_fn(rnn_forward(X, h0, a, c, e), f, targets), args)
    print("gradcheck:", ok)
    print("loss:", L.item())

    rnn = torch.nn.RNN(d, n, dtype=DT)                     # nn.RNN dengan bobot yang sama
    with torch.no_grad():
        rnn.weight_ih_l0.copy_(Wxh)
        rnn.weight_hh_l0.copy_(Whh)
        rnn.bias_ih_l0.copy_(b)
        rnn.bias_hh_l0.zero_()
        out, hn = rnn(X[:, None, :])                       # (T, N=1, d)
    hs = rnn_forward(X, h0, Wxh.detach(), Whh.detach(), b.detach())
    print("nn.RNN vs manual h_T:", (hn[0, 0] - hs[-1]).abs().max().item())

    # contoh skalar 3 langkah: w = 0,9, u = 1, x = (1; 0,5; -1)
    w, u, xs = 0.9, 1.0, [1.0, 0.5, -1.0]
    h = [0.0]
    for x in xs:
        h.append(math.tanh(w * h[-1] + u * x))
    fak = [w * (1 - h[k] ** 2) for k in (1, 2, 3)]
    print("skalar h_1..h_3:", [round(v, 6) for v in h[1:]])
    print("faktor w(1 - h_k^2):", [round(f, 6) for f in fak])
    print("dh3/dh1 =", round(fak[1] * fak[2], 6), " dh3/dh0 =", round(fak[0] * fak[1] * fak[2], 6))
