import torch
import torch.nn.functional as F

a = torch.tensor([2., 1.])
b = torch.tensor([1., 3.])
print(torch.dot(a, b), a @ b)                   # dot product, dua cara
print(torch.linalg.norm(a), torch.linalg.norm(b))
print(F.cosine_similarity(a, b, dim=0))         # cos 45° = 0,7071
t = (a @ b) / (b @ b)                           # koefisien proyeksi
proj = t * b
perp = a - proj
print(proj, perp, perp @ b)                     # sisa tegak lurus b

q = torch.tensor([3., 1.])                      # query
C = torch.tensor([[1.5, .5], [6., 2.5], [2.8, 1.4]])   # kandidat A, B, C: (3, 2)
print(C @ q)                                    # dot ke semua kandidat sekaligus
print(F.cosine_similarity(C, q[None, :], dim=-1))
print(torch.linalg.norm(C - q, dim=-1))         # jarak Euclidean (broadcasting)
