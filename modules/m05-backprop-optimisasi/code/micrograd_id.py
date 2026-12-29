"""micrograd_id.py — mesin autograd skalar gaya micrograd (Karpathy) + uji terhadap PyTorch.

Tingkat verifikasi: [dijalankan] (tanpa training; hanya hitungan skalar).
Jalankan dari folder modul:
    ../../.work/venv/Scripts/python.exe code/micrograd_id.py

Setiap Value menyimpan:
  data      angka hasil forward
  grad      dL/d(simpul ini), diisi saat backward
  _prev     simpul anak (input operasi yang membuat simpul ini)
  _backward closure kecil yang mendorong grad ke anak dengan "+="
"""
import math


class Value:
    """Satu angka skalar yang mengingat dari operasi apa ia dibuat."""

    def __init__(self, data, _anak=(), _op="", label=""):
        self.data = float(data)
        self.grad = 0.0                  # dL/d(simpul ini)
        self._backward = lambda: None    # aturan lokal: dorong grad ke anak
        self._prev = set(_anak)
        self._op, self.label = _op, label

    # ---------- operasi dasar ----------
    def __add__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data + other.data, (self, other), "+")

        def _backward():
            self.grad += out.grad        # "+=" bukan "=": simpul bisa dipakai berkali-kali
            other.grad += out.grad
        out._backward = _backward
        return out

    def __mul__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data * other.data, (self, other), "*")

        def _backward():
            self.grad += other.data * out.grad   # kali = penukar: pakai nilai input LAIN
            other.grad += self.data * out.grad
        out._backward = _backward
        return out

    def __pow__(self, k):                # k konstanta (int/float)
        out = Value(self.data ** k, (self,), f"**{k}")

        def _backward():
            self.grad += k * self.data ** (k - 1) * out.grad
        out._backward = _backward
        return out

    # ---------- fungsi satu input: grad lokal memakai nilai yang disimpan forward ----------
    def tanh(self):
        t = math.tanh(self.data)
        out = Value(t, (self,), "tanh")

        def _backward():
            self.grad += (1 - t * t) * out.grad
        out._backward = _backward
        return out

    def exp(self):
        e = math.exp(self.data)
        out = Value(e, (self,), "exp")

        def _backward():
            self.grad += e * out.grad
        out._backward = _backward
        return out

    def log(self):
        out = Value(math.log(self.data), (self,), "log")

        def _backward():
            self.grad += (1.0 / self.data) * out.grad
        out._backward = _backward
        return out

    def relu(self):
        out = Value(max(0.0, self.data), (self,), "relu")

        def _backward():
            self.grad += (1.0 if self.data > 0 else 0.0) * out.grad   # di 0: gradien 0, sama dengan PyTorch
        out._backward = _backward
        return out

    # ---------- backward: urutan topologis lalu sapu mundur ----------
    def backward(self):
        urut, dikunjungi = [], set()

        def bangun(v):                   # DFS: semua anak masuk daftar sebelum induknya
            if v not in dikunjungi:
                dikunjungi.add(v)
                for a in v._prev:
                    bangun(a)
                urut.append(v)
        bangun(self)
        self.grad = 1.0                  # dL/dL = 1
        for v in reversed(urut):         # dari L ke daun: grad simpul sudah lengkap saat dipakai
            v._backward()

    # ---------- operasi turunan (disusun dari operasi di atas) ----------
    __radd__ = __add__
    __rmul__ = __mul__

    def __neg__(self):
        return self * -1

    def __sub__(self, o):
        return self + (-o)

    def __rsub__(self, o):
        return (-self) + o

    def __truediv__(self, o):
        return self * (o if isinstance(o, Value) else Value(o)) ** -1

    def __rtruediv__(self, o):
        return Value(o) * self ** -1

    def __repr__(self):
        return f"Value(data={self.data:.6g}, grad={self.grad:.6g})"


KASUS = [
    ("a*b + c", dict(a=2.0, b=-3.0, c=10.0), lambda v: v["a"] * v["b"] + v["c"]),
    ("(a*b + c) * f", dict(a=2.0, b=-3.0, c=10.0, f=-2.0), lambda v: (v["a"] * v["b"] + v["c"]) * v["f"]),
    ("tanh(x1*w1 + x2*w2 + b)", dict(x1=2.0, x2=0.0, w1=-3.0, w2=1.0, b=6.8813735870195432),
     lambda v: (v["x1"] * v["w1"] + v["x2"] * v["w2"] + v["b"]).tanh()),
    ("a*a + a", dict(a=3.0), lambda v: v["a"] * v["a"] + v["a"]),
    ("exp(a) / (exp(a) + exp(b))", dict(a=1.0, b=2.0), lambda v: v["a"].exp() / (v["a"].exp() + v["b"].exp())),
    ("relu(a*b) + a**2", dict(a=-2.0, b=3.0), lambda v: (v["a"] * v["b"]).relu() + v["a"] ** 2),
    ("log(a) * b - c / a", dict(a=2.0, b=0.5, c=4.0), lambda v: v["a"].log() * v["b"] - v["c"] / v["a"]),
]

if __name__ == "__main__":
    import torch
    torch.set_num_threads(4)
    semua_cocok = True
    for nama, nilai, fungsi in KASUS:
        vs = {k: Value(x, label=k) for k, x in nilai.items()}
        out = fungsi(vs)
        out.backward()
        # fungsi yang sama dijalankan dengan tensor PyTorch float64 (operator Python identik)
        ts = {k: torch.tensor(x, dtype=torch.float64, requires_grad=True) for k, x in nilai.items()}
        to = fungsi(ts)
        to.backward()
        cocok = abs(out.data - to.item()) < 1e-12 and all(abs(vs[k].grad - ts[k].grad.item()) < 1e-12 for k in nilai)
        semua_cocok &= cocok
        print(f"{nama:28s} = {out.data:.6f} | grad: " + ", ".join(f"{k}={vs[k].grad:.6f}" for k in nilai)
              + f" | cocok PyTorch: {cocok}")
    print("SEMUA COCOK:", semua_cocok)
