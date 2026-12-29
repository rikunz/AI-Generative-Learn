"""distilasi_loss.py — loss distilasi T^2 * KL(guru || murid) dan gradiennya, dengan PyTorch.

Tingkat verifikasi: [dijalankan] (torch 2.16.0+cpu, < 1 detik; tidak ada training). Modul: M38, bagian s-distilasi.
Jalankan dari folder modules/m38-kuantisasi-distilasi/code/:
    python distilasi_loss.py
Angka harus sama dengan kuantisasi_dari_nol.py bagian 5 dan sidecar R38 (vektor_uji.distilasi):
T = 1: 0,08871; T = 2: 0,28282; T = 4: 0,43036; gradien terhadap logit murid = T (p_murid - p_guru).
"""
import torch
import torch.nn.functional as F

torch.set_num_threads(4)

zg = torch.tensor([[4.0, 2.5, 0.5, -1.0]])                       # logit guru (1 contoh, 4 kelas)
zm = torch.tensor([[3.0, 1.0, 1.0, 0.0]], requires_grad=True)    # logit murid
for T in (1.0, 2.0, 4.0):
    zm.grad = None
    kd = F.kl_div(torch.log_softmax(zm / T, dim=-1), torch.log_softmax(zg / T, dim=-1),
                  reduction="batchmean", log_target=True) * T * T   # KL(guru || murid) × T²
    kd.backward()
    print(f"T={T:g}  T^2*KL={kd.item():.5f}  grad={[round(v, 4) for v in zm.grad[0].tolist()]}")
ce = F.cross_entropy(zm, torch.tensor([0]))                       # label keras: kelas 0
print(f"CE label keras = {ce.item():.5f}")
