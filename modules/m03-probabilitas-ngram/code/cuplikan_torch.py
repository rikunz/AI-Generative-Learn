# [dijalankan] cuplikan halaman M03 bagian softmax: fungsi PyTorch untuk loss dan peluang
import torch
import torch.nn.functional as F

logits = torch.tensor([[2.0, 1.0, 0.1], [0.5, 2.5, 0.3], [1.2, 0.2, 3.0]])
target = torch.tensor([0, 1, 2])
print(F.cross_entropy(logits, target, reduction="none"))
print(F.cross_entropy(logits, target))                              # rata-rata (nat)
print(F.cross_entropy(logits, torch.tensor([0, -100, 2])))          # baris 2 diabaikan
print(F.cross_entropy(logits, target, label_smoothing=0.1))
print(F.cross_entropy(torch.softmax(logits, -1), target))          # JEBAKAN: input probabilitas

z = torch.tensor([2.0, 1.0, 0.1], requires_grad=True)
F.cross_entropy(z.unsqueeze(0), torch.tensor([0])).backward()
print(z.grad)                                                       # = softmax(z) - onehot
print(torch.logsumexp(torch.tensor([1000.0, 1001.0, 1002.0]), 0))
print(torch.log(torch.softmax(torch.tensor([0.0, 120.0]), -1)))     # -inf: jangan
print(torch.log_softmax(torch.tensor([0.0, 120.0]), -1))            # stabil
