"""qat_ste.py — fake quantization dan straight-through estimator (STE), inti quantization-aware training.

Tingkat verifikasi: [dijalankan] (torch 2.16.0+cpu, < 1 detik; tidak ada training). Modul: M38, bagian s-qat.
Jalankan dari folder modules/m38-kuantisasi-distilasi/code/:
    python qat_ste.py
Menunjukkan bahwa w + (Q(w) - w).detach() memakai bobot terkuantisasi saat forward tetapi meneruskan gradien
identitas saat backward, sedangkan round murni memberi gradien nol.
"""
import torch

torch.set_num_threads(4)


def fake_quant(w, bits=4):
    qmax = 2 ** (bits - 1) - 1
    s = w.detach().abs().amax(dim=1, keepdim=True) / qmax     # skala per kanal, tanpa gradien
    w_hat = torch.clamp(torch.round(w / s), -qmax, qmax) * s
    return w + (w_hat - w).detach()                            # maju: w_hat; mundur: identitas


w = torch.tensor([[0.31, -0.02, -0.47, 0.08], [1.20, -0.40, 0.80, -2.00]], requires_grad=True)
x = torch.tensor([1.0, 2.0, 3.0, 4.0])
(fake_quant(w) @ x).sum().backward()
print("w_hat =", [[round(v, 6) for v in r] for r in fake_quant(w).tolist()])
print("grad dengan STE =", w.grad.tolist())

w.grad = None
s = w.detach().abs().amax(dim=1, keepdim=True) / 7
((torch.clamp(torch.round(w / s), -7, 7) * s) @ x).sum().backward()   # round murni
print("grad tanpa STE  =", w.grad.tolist())
print("torch.round([2.5, -2.5, 3.5]) =", torch.round(torch.tensor([2.5, -2.5, 3.5])).tolist())
