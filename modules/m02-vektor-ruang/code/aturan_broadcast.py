import random

import torch


def broadcast(sa, sb):
    """Aturan broadcasting PyTorch/NumPy: sejajarkan dari kanan; sama, salah satunya 1, atau tidak ada."""
    n = max(len(sa), len(sb))
    sa = [1] * (n - len(sa)) + list(sa)               # sumbu yang tidak ada dianggap 1
    sb = [1] * (n - len(sb)) + list(sb)
    hasil = []
    for i in reversed(range(n)):                      # dari sumbu paling kanan, seperti PyTorch
        if sa[i] == sb[i] or sb[i] == 1:
            hasil.insert(0, sa[i])
        elif sa[i] == 1:
            hasil.insert(0, sb[i])
        else:
            raise ValueError(f"gagal di sumbu {i - n}: {sa[i]} vs {sb[i]}")
    return tuple(hasil)


for sa, sb in [((2, 5, 64), (64,)), ((8, 1, 6, 1), (7, 1, 5)), ((15, 3, 5), (3, 1)), ((), (3,)), ((2, 3), (3, 2))]:
    try:
        print(sa, "+", sb, "->", broadcast(sa, sb))
    except ValueError as e:
        print(sa, "+", sb, "->", e)

random.seed(0)
cocok = 0
for _ in range(500):                                  # bandingkan dengan torch.broadcast_shapes
    sa = tuple(random.choice([1, 2, 3]) for _ in range(random.randint(0, 4)))
    sb = tuple(random.choice([1, 2, 3]) for _ in range(random.randint(0, 4)))
    try:
        kita = broadcast(sa, sb)
    except ValueError:
        kita = None
    try:
        acuan = tuple(torch.broadcast_shapes(sa, sb))
    except RuntimeError:
        acuan = None
    cocok += kita == acuan
print("cocok dengan torch.broadcast_shapes:", cocok, "dari 500 pasangan acak")
