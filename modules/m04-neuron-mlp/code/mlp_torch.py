"""mlp_torch.py — layer dan MLP yang sama dengan mlp_dari_nol.py, ditulis dengan nn.Linear (M04).

Isi:
  1. nn.Linear(3, 2) diberi bobot contoh: shape weight = (out, in), keluaran sama dengan
     F.linear dan dengan X @ W.T + b; tiga pesan error yang paling sering muncul;
  2. MLP [4, 8, 8, 3] dengan bobot dari mlp_bobot.npz: keluaran dicocokkan dengan NumPy.

Tidak ada training. Jalankan sesudah mlp_dari_nol.py:  python mlp_torch.py
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import mlp_dari_nol as ref

AKT = {"relu": nn.ReLU, "gelu": nn.GELU, "silu": nn.SiLU}


def buat_mlp(sizes, act="relu"):
    """Linear -> aktivasi -> ... -> Linear (layer terakhir tanpa aktivasi)."""
    mods = []
    for j, (i, o) in enumerate(zip(sizes[:-1], sizes[1:])):
        mods.append(nn.Linear(i, o))                 # weight: (o, i), bias: (o,)
        if j < len(sizes) - 2:
            mods.append(AKT[act]())
    return nn.Sequential(*mods)


if __name__ == "__main__":
    torch.set_printoptions(precision=4)

    # ---- 1) satu layer 3 -> 2
    lin = nn.Linear(3, 2)
    print("weight.shape:", tuple(lin.weight.shape), "| bias.shape:", tuple(lin.bias.shape))
    with torch.no_grad():
        lin.weight.copy_(torch.tensor([[0.5, -1.0, 2.0], [1.5, 0.0, -0.5]]))
        lin.bias.copy_(torch.tensor([0.1, -0.2]))
        X = torch.tensor([[1.0, 2.0, -1.0], [0.0, 1.0, 3.0]])
        Y = lin(X)
        print("Y =", Y)
        print("sama dengan F.linear     :", torch.equal(Y, F.linear(X, lin.weight, lin.bias)))
        print("sama dengan X @ W.T + b  :", torch.allclose(Y, X @ lin.weight.T + lin.bias))
        for nama, x in [("shape (4, 5)", torch.randn(4, 5)),
                        ("dtype long", torch.ones(4, 3, dtype=torch.long)),
                        ("dtype float64", torch.ones(4, 3, dtype=torch.float64))]:
            try:
                lin(x)
            except RuntimeError as e:
                print(f"{nama:13s} -> RuntimeError: {e}")

    # ---- 2) MLP [4, 8, 8, 3], bobot dari NumPy
    d = np.load("mlp_bobot.npz")
    sizes = [4, 8, 8, 3]
    layers_np = [(d[f"W{i}"], d[f"b{i}"]) for i in range(3)]
    Xb = torch.tensor(d["X"], dtype=torch.float64)
    for act in ("relu", "gelu", "silu"):
        model = buat_mlp(sizes, act).double()
        lin_mods = [m for m in model if isinstance(m, nn.Linear)]
        with torch.no_grad():
            for m, (W, b) in zip(lin_mods, layers_np):
                assert tuple(m.weight.shape) == W.shape   # (out, in), bukan (in, out)
                m.weight.copy_(torch.from_numpy(W))
                m.bias.copy_(torch.from_numpy(b))
            y_t = model(Xb).numpy()
        y_n = ref.mlp_forward(d["X"], layers_np, act=act)
        print(f"{act:4s} selisih maks |torch - numpy| = {np.abs(y_t - y_n).max():.2e}")
    model = buat_mlp(sizes, "relu")
    n_par = sum(p.numel() for p in model.parameters())
    print("parameter:", n_par, "| sama dengan hitungan NumPy:", n_par == ref.jumlah_parameter(layers_np))
    print(model)
