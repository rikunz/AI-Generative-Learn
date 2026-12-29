# [dijalankan] cuplikan halaman M03: loss awal model acak ≈ ln V, dan bentuk (B, T, V) untuk cross_entropy
import math
import torch
import torch.nn.functional as F

torch.manual_seed(0)
B, T, V = 4, 32, 87                                  # 87 token terprediksi di Bahasa Mini
logits = 0.02 * torch.randn(B, T, V)                 # logit acak kecil: hampir seragam
target = torch.randint(0, V, (B, T))
loss = F.cross_entropy(logits.view(B * T, V), target.view(B * T))
print(round(loss.item(), 4), round(math.log(V), 4))  # loss ≈ ln V
loss2 = F.cross_entropy(logits.permute(0, 2, 1), target)   # alternatif: (B, V, T)
print(torch.allclose(loss, loss2))
print(round(math.exp(loss.item()), 2))               # perplexity ≈ V
