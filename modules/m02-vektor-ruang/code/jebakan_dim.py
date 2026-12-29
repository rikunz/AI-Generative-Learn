import torch
import torch.nn.functional as F


def coba(label, f):
    try:
        print(label, "->", f())
    except Exception as e:                                  # cetak baris pertama pesan error
        print(label, "->", type(e).__name__ + ":", str(e).splitlines()[0])


a, b = torch.tensor([2., 1.]), torch.tensor([1., 3.])
coba("dot pada matriks", lambda: torch.dot(torch.tensor([[1., 2.]]), torch.tensor([[3., 4.]])))
coba("dot beda dtype ", lambda: torch.dot(torch.tensor([1, 2]), torch.tensor([1., 2.])))
coba("cosine tanpa dim", lambda: F.cosine_similarity(a, b))
X = torch.tensor([[[3., 4.], [6., 8.]]])                    # (B=1, T=2, d=2)
coba("normalize tanpa dim", lambda: F.normalize(X))          # default dim=1 = sumbu T!
coba("normalize dim=-1  ", lambda: F.normalize(X, dim=-1))
coba("norm tensor int    ", lambda: torch.linalg.norm(torch.tensor([3, 4])))
coba("norm tanpa dim     ", lambda: torch.linalg.norm(X))   # satu skalar untuk seluruh tensor
coba("norm per token     ", lambda: torch.linalg.norm(X, dim=-1))
