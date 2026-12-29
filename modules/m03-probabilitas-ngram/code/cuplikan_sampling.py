# [dijalankan] cuplikan halaman M03: argmax vs sampling dari distribusi token berikutnya
import torch

torch.manual_seed(7)
token = ["membaca", "melihat", "membuka", "mengejar"]
logit = torch.tensor([2.0, 2.0, -4.0, -4.0])          # setelah "budi membeli buku . dia"
p = torch.softmax(logit, dim=-1)
print([round(v, 4) for v in p.tolist()])
print(token[int(torch.argmax(p))])                    # greedy: selalu indeks pertama yang maksimum
idx = torch.multinomial(p, num_samples=10, replacement=True)
print([token[i] for i in idx.tolist()])
dist = torch.distributions.Categorical(logits=logit)
print(round(dist.entropy().item() / torch.log(torch.tensor(2.0)).item(), 4), "bit")
