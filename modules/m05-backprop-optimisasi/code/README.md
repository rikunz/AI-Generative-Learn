# Kode pendamping M05 · Backpropagation, Autograd & Optimisasi

Semua skrip dijalankan dari folder modul (`modules/m05-backprop-optimisasi/`) dengan Python venv kursus:

```bash
cd "modules/m05-backprop-optimisasi"
../../.work/venv/Scripts/python.exe code/<nama>.py
```

Lingkungan: Python 3.12.10, torch 2.16.0+cpu, Windows 11, CPU (tanpa GPU). Setiap skrip memanggil `torch.set_num_threads(4)`.
**Tidak ada training sungguhan.** Satu-satunya skrip yang melatih model adalah `training_loop_minimal.py`, berlabel **[smoke]**: model mainan 4.612 parameter, selesai dalam 6–14 detik (satu mesin, beban paralel), hanya untuk membuktikan kode benar.
Keluaran di bawah adalah keluaran nyata (stdout) dari run 25 Des 2026; keluaran yang sama ditempel di halaman modul.

| Berkas | Isi | Tingkat verifikasi |
|---|---|---|
| `micrograd_id.py` | mesin autograd skalar gaya micrograd + 7 uji terhadap PyTorch float64 | [dijalankan] |
| `backprop_matriks.py` | backprop MLP 2-2-2 bentuk matriks dengan tangan, dicek autograd dan beda-tengah; versi batch; Jacobian softmax; MLP 2-2-1 lab stepper | [dijalankan] |
| `graf_pytorch.py` | graf yang direkam PyTorch (`grad_fn`, `next_functions`) dan backward sebagai vector-Jacobian product | [dijalankan] |
| `autograd_pytorch.py` | 10 perilaku autograd yang menjebak, diukur langsung | [dijalankan] |
| `optimizer_dari_nol.py` | SGD, momentum, Nesterov, Adam, AdamW, Muon ditulis ulang dari source torch.optim 2.16.0; tiga langkah = torch.optim | [dijalankan] |
| `grup_parameter.py` | grup parameter Muon (matriks tersembunyi) + AdamW (embedding, head, bias, norm) pada model mainan acak, satu langkah | [dijalankan] |
| `schedule_cek.py` | warmup + cosine dengan LambdaLR dan SequentialLR, tiga jebakan scheduler, OneCycleLR | [dijalankan] |
| `inisialisasi_varians.py` | Var(z) = n_in Var(w) Var(x) dengan sampel; xavier_uniform_, kaiming_normal_, default nn.Linear | [dijalankan] |
| `training_loop_minimal.py` | loop training lengkap (MLP 2-64-64-4, spiral 4 kelas) + flag `--cek` untuk 6 pemeriksaan debugging | [smoke] |

## micrograd_id.py [dijalankan]

```text
a*b + c                      = 4.000000 | grad: a=-3.000000, b=2.000000, c=1.000000 | cocok PyTorch: True
(a*b + c) * f                = -8.000000 | grad: a=6.000000, b=-4.000000, c=-2.000000, f=4.000000 | cocok PyTorch: True
tanh(x1*w1 + x2*w2 + b)      = 0.707107 | grad: x1=-1.500000, x2=0.500000, w1=1.000000, w2=0.000000, b=0.500000 | cocok PyTorch: True
a*a + a                      = 12.000000 | grad: a=7.000000 | cocok PyTorch: True
exp(a) / (exp(a) + exp(b))   = 0.268941 | grad: a=0.196612, b=-0.196612 | cocok PyTorch: True
relu(a*b) + a**2             = 4.000000 | grad: a=-4.000000, b=0.000000 | cocok PyTorch: True
log(a) * b - c / a           = -1.653426 | grad: a=1.250000, b=0.693147, c=-0.500000 | cocok PyTorch: True
SEMUA COCOK: True
```

## backprop_matriks.py [dijalankan]

```text
forward  a1 = [-0.35, -0.25] | h = [-0.336376, -0.244919] | z = [-0.113004, -0.214226] | p = [0.525284, 0.474716] | L = 0.643816
backward dz = [-0.474716, 0.474716] | dW2 = [0.159683, 0.116267, -0.159683, -0.116267] | dh = [-0.237358, 0.522187]
         da1 = [-0.210501, 0.490864] | dW1 = [-0.105251, 0.210501, 0.245432, -0.490864] | dx = [-0.168309, 0.013972]
autograd sama dengan manual: True
selisih maks backprop vs beda-tengah: 1.07e-10
loss sebelum/sesudah satu langkah GD lr 0.5: 0.643816 -> 0.25293
batch B=2: L = 0.704983 | dW1 = [0.012524, 0.23555, -0.160177, -0.811218] | sama dengan autograd: True
softmax z=[2, 1, 0.1]: p = [0.659001, 0.242433, 0.098566] | L = 0.41703 | dL/dz = [-0.340999, 0.242433, 0.098566]
Jacobian diag(p) - p p^T = [0.224719, -0.159764, -0.064955, -0.159764, 0.183659, -0.023896, -0.064955, -0.023896, 0.088851] | sama dengan autograd: True
MLP 2-2-1: u = [1.2, 0.3] | h = [0.833655, 0.291313] | o = [0.596686] | L = 0.081331
          dV1 = [-0.123019, 0.246038, 0.553632, -1.107264] | dc1 = [-0.123019, 0.553632] | dV2 = [-0.336225, -0.117491] | dc2 = [-0.403314]
```

## graf_pytorch.py [dijalankan]

```text
L = -8.0 | L.grad_fn = MulBackward0
  AddBackward0
    MulBackward0
      AccumulateGrad -> daun bernilai 2.0
      AccumulateGrad -> daun bernilai -3.0
    AccumulateGrad -> daun bernilai 10.0
  AccumulateGrad -> daun bernilai -2.0
e.is_leaf: False | e.requires_grad: True | a.is_leaf: True
v = [1, 0.1, 0.01], J = diag(2x) -> x.grad = v^T J = [2.0, 0.4, 0.06]
backward() pada keluaran non-skalar tanpa gradient -> grad can be implicitly created only for scalar outpu...
```

## autograd_pytorch.py [dijalankan]

```text
1) sebelum backward: a.grad = None
   sesudah backward: a.grad = 6.0 b.grad = -4.0 e.grad (retain_grad) = -2.0
2) norma grad: 0.76811 -> 1.53623 (rasio 2.000)
3) sesudah opt.zero_grad(): None
4) di dalam no_grad: y.requires_grad = False | w masih leaf: True
5) w[0] sesudah d[0] = 100 -> 100.0 | salinan aman: w.detach().clone()
6) autograd.grad(a*a + a) = 7.0 | p.grad tetap None
7) gradcheck(sin, float64): True
   gradcheck(sin, float32): False | peringatan: True
8) in-place -> one of the variables needed for gradient computation has been modified by an inplace operation
9) backward kedua -> Trying to backward through the graph a second time (or direc...
10) a*a + a dengan flag -> Gradients would be summed implicitly into a leaf tensor ...
    dua backward terpisah dengan flag: m.grad = 4.0
torch 2.16.0+cpu
```

## optimizer_dari_nol.py [dijalankan]

```text
== tiga langkah, float64: torch.optim vs manual
SGD lr=0.1: [[0.9, 0.0], [0.81, -0.0], [0.729, 0.0]] | manual cocok=True
SGD lr=0.1 momentum=0.9: [[0.9, 0.0], [0.72, 1.8], [0.486, 1.62]] | manual cocok=True
SGD lr=0.1 momentum=0.9 nesterov: [[0.81, 1.8], [0.5751, -0.0], [0.327321, 0.0]] | manual cocok=True
SGD lr=0.1 weight_decay=0.1: [[0.89, 0.02], [0.7921, -0.0002], [0.704969, 2e-06]] | manual cocok=True
Adam lr=0.1: [[0.900000001, -1.9], [0.8004122297, -1.8001664857], [0.7015862745, -1.7006233914]] | manual cocok=True
Adam lr=0.1 weight_decay=0.1 (L2): [[0.9000000009, -1.9], [0.8004122295, -1.8001664857], [0.7015862742, -1.7006233914]] | manual cocok=True
AdamW lr=0.1 weight_decay=0.1: [[0.890000001, -1.88], [0.781571857, -1.7614089502], [0.6751012232, -1.644368683]] | manual cocok=True
Adam(decoupled_weight_decay=True): [[0.890000001, -1.88], [0.781571857, -1.7614089502], [0.6751012232, -1.644368683]] | manual cocok=True
== satu langkah dari theta=2, lr=0.1, lambda=0.1: Adam + L2 vs AdamW
g=+0.5: Adam+L2 -> 1.9000 | AdamW -> 1.8800
g=-0.5: Adam+L2 -> 2.1000 | AdamW -> 2.0800
g=+0.0: Adam+L2 -> 1.9000 | AdamW -> 1.9800
== langkah pertama Adam dibagi lr (koreksi bias aktif)
g=0.05: langkah/lr = 1.000000
g=3: langkah/lr = 1.000000
g=-0.0001: langkah/lr = -0.999900
g=1e-09: langkah/lr = 0.090909
tanpa koreksi bias: (1-b1)/sqrt(1-b2) = 3.1623
== Muon: manual (addmm bf16) vs torch.optim.Muon, f(W) = 0.5*||W||^2
2x3 langkah 1: [[0.98175, 0.490055, -0.490641], [0.197286, -0.981828, 0.294283]]
2x3: selisih maks manual vs torch selama 3 langkah = 0.000e+00
3x2: selisih maks manual vs torch selama 3 langkah = 0.000e+00
Muon parameter 1D -> Muon only supports 2D parameters whereas we ...
== peta skalar Newton-Schulz phi(s) = a s + b s^3 + c s^5
phi(1) = 0.7010
s0=0.1: [0.3397, 0.9921, 0.7071, 1.1066, 0.7121]
s0=0.001: [0.0034, 0.0119, 0.0409, 0.1404, 0.4705]
```

Catatan: Newton–Schulz Muon dihitung dalam bfloat16 dengan `torch.addmm`, identik bit per bit dengan torch. Bila ditulis ulang dengan `@` dan penjumlahan biasa, pembulatan bf16 berbeda (selisih sampai 9,6·10⁻⁴ menurut riset R05); pakai toleransi `atol=2e-3`.

## grup_parameter.py [dijalankan]

```text
Muon: [(64, 16), (16, 64)]
AdamW (decay 0.1): [(50, 16), (50, 16)]
AdamW (decay 0): [(64,), (16,), (16,)]
satu langkah dua optimizer: loss sebelum = 4.1376
Muon(model.parameters()) -> Muon only supports 2D parameters whereas we found a paramete...
```

## schedule_cek.py [dijalankan]

```text
t=0: LambdaLR=0.000000e+00  SequentialLR=1.000000e-05
t=50: LambdaLR=5.000000e-04  SequentialLR=5.050000e-04
t=100: LambdaLR=1.000000e-03  SequentialLR=1.000000e-03
t=101: LambdaLR=9.999973e-04  SequentialLR=9.999973e-04
t=550: LambdaLR=5.500000e-04  SequentialLR=5.500000e-04
t=999: LambdaLR=1.000027e-04  SequentialLR=1.000027e-04
luas (jumlah lr): warmup+cosine=0.54495 | konstan=1.0 | linear ke 0=0.5005 | peringatan SequentialLR: 0
LinearLR(start_factor=0) -> Starting multiplicative factor expected to be greater than 0 and less or equal to 1.
CosineAnnealingLR T_max=10, t=0..24: 1.0000 0.9755 0.9045 0.7939 0.6545 0.5000 0.3455 0.2061 0.0955 0.0245 0.0000 0.0245 0.0955 0.2061 0.3455 0.5000 0.6545 0.7939 0.9045 0.9755 1.0000 0.9755 0.9045 0.7939 0.6545
OneCycleLR max_lr=1e-2, 100 langkah: lr t0/t29/t30/t50/t99 = 4.000000e-04 1.000000e-02 9.994965e-03 7.938935e-03 4.000000e-08 | momentum t0/t30/t99 = 0.9500 0.8501 0.9500 | luas = 0.501001
```

## inisialisasi_varians.py [dijalankan]

Angka sampel bergantung pada RNG torch (seed 0); teori di dalam kurung.

```text
E[relu(z)^2] untuk z ~ N(0,1), 10^6 sampel = 0.4982 (teori 0,5)
std 1   : Var(z) = 512.3557 (teori 512.0000)
Xavier  : Var(z) = 1.0008 (teori 1.0000)
He      : Var(z) = 1.9999 (teori 2.0000) | sesudah ReLU E[a^2] = 0.9993
std 0,01: Var(z) = 0.0509 (teori 0.0512)
xavier_uniform_  n=256: var = 3.9070e-03 (teori 2/(n+n) = 3.9062e-03)
kaiming_normal_  n=256: var = 7.7794e-03 (teori 2/n = 7.8125e-03)
nn.Linear default n=256: var = 1.3055e-03 (teori 1/(3n) = 1.3021e-03)
nn.Linear.reset_parameters memanggil kaiming_uniform_(a=sqrt(5)): True
calculate_gain: relu 1.4142 | tanh 1.6667 | linear 1 | leaky_relu(0) 1.4142
batas Xavier uniform n_in=64, n_out=32: a = sqrt(6/96) = 0.2500
```

## training_loop_minimal.py [smoke]

Tanpa flag (loop + uji smoke: loss awal ≈ ln K, loss turun, akurasi validasi > 0,8):

```text
parameter=4612 | loss awal=1.3790 vs ln K=1.3863
3) training 600 langkah (AdamW 3e-3, warmup 30 + cosine, clip 1.0, batch 64):
   it=  0: loss=1.3599 grad_norm=0.419 lr=1.00e-04 val_acc=0.250
   it=150: loss=0.6426 grad_norm=0.342 lr=2.56e-03 val_acc=0.850
   it=300: loss=0.3104 grad_norm=0.447 lr=1.50e-03 val_acc=0.900
   it=450: loss=0.2015 grad_norm=0.435 lr=4.39e-04 val_acc=0.938
   akhir: loss=0.2224 val_acc=0.938
SMOKE LOLOS dalam 6.2 s (termasuk semua pemeriksaan yang diminta)
```

Dengan `--cek` (6 pemeriksaan daftar periksa debugging):

```text
parameter=4612 | loss awal=1.3790 vs ln K=1.3863
3) training 600 langkah (AdamW 3e-3, warmup 30 + cosine, clip 1.0, batch 64):
   it=  0: loss=1.3599 grad_norm=0.419 lr=1.00e-04 val_acc=0.250
   it=150: loss=0.6426 grad_norm=0.342 lr=2.56e-03 val_acc=0.850
   it=300: loss=0.3104 grad_norm=0.447 lr=1.50e-03 val_acc=0.900
   it=450: loss=0.2015 grad_norm=0.435 lr=4.39e-04 val_acc=0.938
   akhir: loss=0.2224 val_acc=0.938
1) loss awal vs ln K = 1.3863 | last_scale=1.0: 1.3790 | last_scale=0.0: 1.3863 | last_scale=10.0: 1.5400 | last_scale=100.0: 8.0145 |
2) overfit satu batch: it=0 1.41298 | it=50 0.15321 | it=100 0.00484 | it=300 0.00042
4) seed sama -> identik bit-per-bit = True | loss akhir seed 0 = 0.2224, seed 1 = 0.1952
5) SGD lr=50: it=0 1.379 | it=1 6.871 | it=2 7796
6) lupa zero_grad: norma grad 0.12535 -> 0.25070 (rasio 2.000)
SMOKE LOLOS dalam 13.3 s (termasuk semua pemeriksaan yang diminta)
```

Catatan: lr yang dicatat di `it=0` adalah lr yang benar-benar dipakai langkah itu (dibaca sebelum `opt.step()`), yaitu 3·10⁻³/30 = 1,00·10⁻⁴.
