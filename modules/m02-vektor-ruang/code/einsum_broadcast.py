import torch

print(torch.broadcast_shapes((2, 5, 64), (64,)))        # bias per fitur
print(torch.broadcast_shapes((8, 1, 6, 1), (7, 1, 5)))
try:
    torch.broadcast_shapes((2, 3), (3, 2))
except RuntimeError as e:
    print("gagal:", e)

x = torch.arange(40.).reshape(2, 5, 4)                   # (B, T, d) dengan T != d
print((x - x.mean(-1, keepdim=True)).shape)             # benar: mean (2, 5, 1)
try:
    x - x.mean(-1)                                      # mean (2, 5) disejajarkan dengan (5, 4)
except RuntimeError as e:
    print("tanpa keepdim:", e)

q = torch.arange(320.).reshape(2, 4, 5, 8) / 100        # (b, h, t, d)
k = torch.arange(320.).reshape(2, 4, 5, 8).flip(-2) / 100
s = torch.einsum("bhtd,bhsd->bhts", q, k)               # skor QK^T per head
print(s.shape, torch.allclose(s, q @ k.transpose(-2, -1)))
W = torch.arange(1024.).reshape(4, 8, 32) / 1000        # (h, d, e)
print(torch.einsum("bhtd,hde->bte", q, W).shape)        # gabung head + proyeksi keluaran
print(torch.einsum("ba", torch.tensor([[1., 2., 3.]])).tolist())   # implisit: keluaran 'ab'
try:
    torch.einsum("ij,jk->ik", torch.arange(6.).reshape(2, 3), torch.arange(20.).reshape(4, 5))
except RuntimeError as e:
    print(e)
