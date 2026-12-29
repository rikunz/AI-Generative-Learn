"""autograd_pytorch.py — perilaku autograd PyTorch yang paling sering menjebak, diukur langsung.

Tingkat verifikasi: [dijalankan] (tensor kecil; tanpa training).
Jalankan dari folder modul:
    ../../.work/venv/Scripts/python.exe code/autograd_pytorch.py
"""
import warnings
import torch

torch.set_num_threads(4)

# 1) Hanya leaf yang .grad-nya diisi; tensor antara butuh retain_grad()
a = torch.tensor(2.0, requires_grad=True)
b = torch.tensor(-3.0, requires_grad=True)
e = a * b                        # tensor antara (bukan leaf)
e.retain_grad()
L = (e + 10.0) * -2.0
print("1) sebelum backward: a.grad =", a.grad)
L.backward()
print("   sesudah backward: a.grad =", a.grad.item(), "b.grad =", b.grad.item(), "e.grad (retain_grad) =", e.grad.item())

# 2) .grad DIJUMLAHKAN: backward kedua tanpa zero_grad menggandakan gradien
w = torch.tensor([1.0, -2.0, 0.5], requires_grad=True)
x = torch.tensor([0.3, 0.1, -0.7])
(w * x).sum().backward()
g1 = w.grad.norm().item()
(w * x).sum().backward()         # lupa zero_grad
print(f"2) norma grad: {g1:.5f} -> {w.grad.norm().item():.5f} (rasio {w.grad.norm().item() / g1:.3f})")

# 3) zero_grad() default set_to_none=True: .grad menjadi None, bukan tensor nol
opt = torch.optim.SGD([w], lr=0.1)
opt.zero_grad()
print("3) sesudah opt.zero_grad():", w.grad)

# 4) no_grad: tidak membangun graf; dipakai untuk update manual dan evaluasi
(w * x).sum().backward()
with torch.no_grad():
    w -= 0.1 * w.grad            # update manual wajib di dalam no_grad
    y = w * 2
print("4) di dalam no_grad: y.requires_grad =", y.requires_grad, "| w masih leaf:", w.is_leaf)

# 5) detach berbagi storage: ubah in-place hasil detach = ubah tensor asal
d = w.detach()
d[0] = 100.0
print("5) w[0] sesudah d[0] = 100 ->", w[0].item(), "| salinan aman: w.detach().clone()")

# 6) torch.autograd.grad mengembalikan gradien tanpa menyentuh .grad
p = torch.tensor(3.0, requires_grad=True)
(gp,) = torch.autograd.grad(p * p + p, p)
print("6) autograd.grad(a*a + a) =", gp.item(), "| p.grad tetap", p.grad)

# 7) gradcheck: float64 lolos; float32 tidak ditolak tetapi memicu peringatan dan gagal
t64 = torch.randn(4, dtype=torch.float64, requires_grad=True)
print("7) gradcheck(sin, float64):", torch.autograd.gradcheck(torch.sin, (t64,)))
with warnings.catch_warnings(record=True) as ws:
    warnings.simplefilter("always")
    t32 = torch.randn(4, dtype=torch.float32, requires_grad=True)
    ok32 = torch.autograd.gradcheck(torch.sin, (t32,), raise_exception=False)
print("   gradcheck(sin, float32):", ok32, "| peringatan:", len(ws) > 0)

# 8) operasi in-place pada tensor yang dibutuhkan backward -> RuntimeError
q = torch.tensor([1.0, 2.0], requires_grad=True)
r = q.exp()                      # backward exp memakai hasilnya sendiri (r)
r.add_(1.0)                      # merusak nilai yang disimpan forward
try:
    r.sum().backward()
except RuntimeError as err:
    print("8) in-place ->", str(err).split(":")[0])

# 9) backward kedua pada graf yang sama tanpa retain_graph -> RuntimeError
s = torch.tensor(1.5, requires_grad=True)
out = s.exp() * 2
out.backward()
try:
    out.backward()
except RuntimeError as err:
    print("9) backward kedua ->", str(err)[:60] + "...")

# 10) disallow_implicit_grad_accumulation (ada di torch terpasang): menolak penjumlahan
#     kontribusi beberapa pemakaian dalam SATU graf; antar panggilan backward tetap dijumlahkan
k = torch.tensor(3.0, requires_grad=True)
try:
    (k * k + k).backward(disallow_implicit_grad_accumulation=True)
except RuntimeError as err:
    print("10) a*a + a dengan flag ->", str(err)[:56] + "...")
m = torch.tensor(3.0, requires_grad=True)
(m * 2).backward(disallow_implicit_grad_accumulation=True)
(m * 2).backward(disallow_implicit_grad_accumulation=True)
print("    dua backward terpisah dengan flag: m.grad =", m.grad.item())
print("torch", torch.__version__)
