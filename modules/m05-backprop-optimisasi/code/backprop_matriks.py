"""backprop_matriks.py — backprop MLP 2-2-2 bentuk matriks dengan tangan, dicek dengan autograd dan beda-tengah.

Tingkat verifikasi: [dijalankan] (hitungan float64 pada satu dan dua contoh; tanpa training).
Jalankan dari folder modul:
    ../../.work/venv/Scripts/python.exe code/backprop_matriks.py

Konvensi nn.Linear (M04): W ber-shape [out, in], y = W x + b.
Forward:  a1 = W1 x + b1, h = tanh(a1), z = W2 h + b2, p = softmax(z), L = -ln p_y
"""
import torch

torch.set_num_threads(4)
D = torch.float64
f6 = lambda t: [round(v, 6) for v in t.flatten().tolist()]

x = torch.tensor([0.5, -1.0], dtype=D)
W1 = torch.tensor([[0.1, 0.4], [-0.3, 0.2]], dtype=D)
b1 = torch.tensor([0.0, 0.1], dtype=D)
W2 = torch.tensor([[0.7, -0.5], [0.2, 0.6]], dtype=D)
b2 = torch.zeros(2, dtype=D)
y = torch.tensor([1.0, 0.0], dtype=D)          # one-hot, kelas target 0


def loss_fn(W1, b1, W2, b2, x=x, y=y):
    h = torch.tanh(W1 @ x + b1)
    z = W2 @ h + b2
    return -(y * torch.log_softmax(z, dim=0)).sum()


# ---------- forward (nilai disimpan untuk backward) ----------
a1 = W1 @ x + b1                 # (2,)
h = torch.tanh(a1)               # (2,)
z = W2 @ h + b2                  # (2,)
p = torch.softmax(z, dim=0)      # (2,)
L = -torch.log(p[0])
print("forward  a1 =", f6(a1), "| h =", f6(h), "| z =", f6(z), "| p =", f6(p), "| L =", round(L.item(), 6))

# ---------- backward manual, shape di setiap langkah ----------
dz = p - y                       # (2,)   gradien softmax + cross-entropy
dW2 = torch.outer(dz, h)         # (2, 2) = dz h^T
db2 = dz                         # (2,)
dh = W2.T @ dz                   # (2,)   percabangan: h_j memengaruhi semua z_i
da1 = dh * (1 - h ** 2)          # (2,)   tanh' memakai h yang disimpan forward
dW1 = torch.outer(da1, x)        # (2, 2) = da1 x^T
db1 = da1                        # (2,)
dx = W1.T @ da1                  # (2,)   hanya perlu bila ada layer sebelumnya
print("backward dz =", f6(dz), "| dW2 =", f6(dW2), "| dh =", f6(dh))
print("         da1 =", f6(da1), "| dW1 =", f6(dW1), "| dx =", f6(dx))

# ---------- cek 1: autograd PyTorch ----------
P = [t.clone().requires_grad_(True) for t in (W1, b1, W2, b2)]
loss_fn(*P).backward()
manual = [dW1, db1, dW2, db2]
print("autograd sama dengan manual:", all(torch.allclose(m, q.grad, atol=1e-12) for m, q in zip(manual, P)))

# ---------- cek 2: gradien numerik beda-tengah (h = 1e-6, float64) ----------
eps, maks = 1e-6, 0.0
for i, (T, G) in enumerate(zip((W1, b1, W2, b2), manual)):
    for idx in range(T.numel()):
        Tp, Tm = T.clone(), T.clone()
        Tp.view(-1)[idx] += eps
        Tm.view(-1)[idx] -= eps
        args_p = [Tp if j == i else S for j, S in enumerate((W1, b1, W2, b2))]
        args_m = [Tm if j == i else S for j, S in enumerate((W1, b1, W2, b2))]
        num = (loss_fn(*args_p) - loss_fn(*args_m)) / (2 * eps)
        maks = max(maks, abs(num.item() - G.view(-1)[idx].item()))
print(f"selisih maks backprop vs beda-tengah: {maks:.2e}")

# ---------- satu langkah gradient descent, lr 0.5 ----------
lr = 0.5
L1 = loss_fn(W1 - lr * dW1, b1 - lr * db1, W2 - lr * dW2, b2 - lr * db2)
print("loss sebelum/sesudah satu langkah GD lr 0.5:", round(L.item(), 6), "->", round(L1.item(), 6))

# ---------- versi batch (B = 2, reduction='mean') ----------
X = torch.tensor([[0.5, -1.0], [1.0, 2.0]], dtype=D)     # (B, 2)
Y = torch.tensor([[1.0, 0.0], [0.0, 1.0]], dtype=D)      # kelas 0 dan 1
H = torch.tanh(X @ W1.T + b1)                             # (B, 2)
Z = H @ W2.T + b2                                         # (B, 2)
PB = torch.softmax(Z, dim=1)
LB = -(Y * torch.log(PB)).sum(1).mean()
dZ = (PB - Y) / X.shape[0]                                # pembagian B berasal dari rata-rata
dW1b = ((dZ @ W2) * (1 - H ** 2)).T @ X
P2 = [t.clone().requires_grad_(True) for t in (W1, b1, W2, b2)]
logits = torch.tanh(X @ P2[0].T + P2[1]) @ P2[2].T + P2[3]
torch.nn.functional.cross_entropy(logits, torch.tensor([0, 1])).backward()   # reduction='mean'
print("batch B=2: L =", round(LB.item(), 6), "| dW1 =", f6(dW1b), "| sama dengan autograd:",
      torch.allclose(dW1b, P2[0].grad, atol=1e-12))

# ---------- softmax + cross-entropy: Jacobian dan p - y ----------
zz = torch.tensor([2.0, 1.0, 0.1], dtype=D, requires_grad=True)
pp = torch.softmax(zz, dim=0)
J = torch.diag(pp) - torch.outer(pp, pp)
Lc = -torch.log(pp[0])
Lc.backward()
print("softmax z=[2, 1, 0.1]: p =", f6(pp.detach()), "| L =", round(Lc.item(), 6), "| dL/dz =", f6(zz.grad))
Jauto = torch.autograd.functional.jacobian(lambda t: torch.softmax(t, 0), zz.detach())
print("Jacobian diag(p) - p p^T =", f6(J.detach()), "| sama dengan autograd:", torch.allclose(J.detach(), Jauto, atol=1e-12))

# ---------- MLP 2-2-1 untuk lab stepper (loss 0.5 (o - t)^2) ----------
xs = torch.tensor([1.0, -2.0], dtype=D)
V1 = torch.tensor([[0.5, -0.3], [0.8, 0.2]], dtype=D, requires_grad=True)
c1 = torch.tensor([0.1, -0.1], dtype=D, requires_grad=True)
V2 = torch.tensor([[1.0, -1.5]], dtype=D, requires_grad=True)
c2 = torch.tensor([0.2], dtype=D, requires_grad=True)
u = V1 @ xs + c1
hh = torch.tanh(u)
o = V2 @ hh + c2
Ls = 0.5 * (o - 1.0) ** 2
Ls.sum().backward()
print("MLP 2-2-1: u =", f6(u.detach()), "| h =", f6(hh.detach()), "| o =", f6(o.detach()), "| L =", round(Ls.item(), 6))
print("          dV1 =", f6(V1.grad), "| dc1 =", f6(c1.grad), "| dV2 =", f6(V2.grad), "| dc2 =", f6(c2.grad))
