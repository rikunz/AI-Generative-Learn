"""graf_pytorch.py — melihat graf komputasi yang direkam PyTorch, dan backward sebagai vector-Jacobian product.

Tingkat verifikasi: [dijalankan] (tensor skalar dan vektor kecil; tanpa training).
Jalankan dari folder modul:
    ../../.work/venv/Scripts/python.exe code/graf_pytorch.py
"""
import torch

torch.set_num_threads(4)

a = torch.tensor(2.0, requires_grad=True)
b = torch.tensor(-3.0, requires_grad=True)
c = torch.tensor(10.0, requires_grad=True)
f = torch.tensor(-2.0, requires_grad=True)
e = a * b
d = e + c
L = d * f                        # graf dibangun saat baris ini dieksekusi (define-by-run)
print("L =", L.item(), "| L.grad_fn =", type(L.grad_fn).__name__)


def tampil(fn, depth=1):
    """Telusuri graf mundur lewat next_functions, seperti urutan backward."""
    for nxt, _ in fn.next_functions:
        if nxt is None:
            continue
        nama = type(nxt).__name__
        info = f" -> daun bernilai {nxt.variable.item()}" if nama == "AccumulateGrad" else ""
        print("  " * depth + nama + info)
        tampil(nxt, depth + 1)


tampil(L.grad_fn)
print("e.is_leaf:", e.is_leaf, "| e.requires_grad:", e.requires_grad, "| a.is_leaf:", a.is_leaf)

# backward untuk keluaran vektor = vector-Jacobian product v^T J (J tidak pernah dibentuk)
x = torch.tensor([1.0, 2.0, 3.0], requires_grad=True)
y = x ** 2                       # Jacobian = diag(2x)
y.backward(gradient=torch.tensor([1.0, 0.1, 0.01]))
print("v = [1, 0.1, 0.01], J = diag(2x) -> x.grad = v^T J =", [round(v, 6) for v in x.grad.tolist()])
try:
    (torch.tensor([1.0, 2.0], requires_grad=True) * 3).backward()
except RuntimeError as err:
    print("backward() pada keluaran non-skalar tanpa gradient ->", str(err)[:52] + "...")
