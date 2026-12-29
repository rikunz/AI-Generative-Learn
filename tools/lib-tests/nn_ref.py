"""Acuan PyTorch untuk tools/lib-tests/nn_check.cjs: membaca dump JSON dari stdin (bobot, X, T, mask dropout dari NN.mlp),
menghitung keluaran, gradien MSE, dan satu langkah AdamW dengan torch, lalu menulis JSON ke stdout."""
from __future__ import annotations

import json
import sys

import torch
import torch.nn.functional as F

torch.set_num_threads(2)
D = json.load(sys.stdin)
ACT = {"silu": F.silu, "tanh": torch.tanh, "relu": F.relu, "gelu": F.gelu, "lrelu": None, "sigmoid": torch.sigmoid}
out = []
for c in D["cases"]:
    sizes = c["sizes"]
    Ws = [torch.tensor(w, dtype=torch.float32).reshape(sizes[i + 1], sizes[i]).requires_grad_() for i, w in enumerate(c["W"])]
    bs = [torch.tensor(b, dtype=torch.float32).requires_grad_() for b in c["b"]]
    X = torch.tensor(c["X"], dtype=torch.float32).reshape(-1, sizes[0])
    T = torch.tensor(c["T"], dtype=torch.float32).reshape(-1, sizes[-1])
    a = X
    for l in range(len(Ws)):
        z = a @ Ws[l].T + bs[l]
        if l < len(Ws) - 1:
            a = F.leaky_relu(z, c["slope"]) if c["act"] == "lrelu" else ACT[c["act"]](z)
            if c.get("masks"):
                a = a * torch.tensor(c["masks"][l], dtype=torch.float32).reshape(a.shape)
        else:
            a = z
    loss = F.mse_loss(a, T)
    loss.backward()
    res = {"Y": a.detach().reshape(-1).tolist(), "loss": float(loss.detach()), "gW": [w.grad.reshape(-1).tolist() for w in Ws], "gb": [b.grad.tolist() for b in bs]}
    if c.get("adamw"):
        opt = torch.optim.AdamW(Ws + bs, **c["adamw"])
        opt.step()
        res["W1"] = [w.detach().reshape(-1).tolist() for w in Ws]
    out.append(res)
json.dump(out, sys.stdout)
