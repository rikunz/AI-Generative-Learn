# Kode pendamping M04 — Neuron, Fully Connected Layer & MLP

Semua skrip di folder ini **tidak melatih model apa pun**. Isinya forward pass, hitungan, dan introspeksi.
Keluaran di bawah adalah keluaran nyata di mesin pembuat kursus pada 24 Des 2026:
Windows 11, CPU, Python 3.12.10, torch 2.16.0+cpu, numpy 2.5.5, torchinfo 1.8.0, onnx 1.24.0, onnxscript 0.7.2,
transformers 5.27.1, netron 9.4.1 (venv kursus `.work/venv`, `OMP_NUM_THREADS=4`).

Jalankan dari folder ini. Di Windows, set `PYTHONIOENCODING=utf-8` agar tabel torchinfo tidak rusak.
Skrip yang menulis berkas (`mlp_bobot.npz`, `mlp_m04.onnx`) menulisnya di folder kerja saat ini.

| Skrip | Isi | Tingkat verifikasi | Waktu (satu mesin, beban paralel) |
|---|---|---|---|
| `mlp_dari_nol.py` | layer, aktivasi, MLP, XOR, hitung parameter/MAC dengan NumPy | dijalankan | < 2 dtk |
| `mlp_torch.py` | `nn.Linear(3, 2)` dengan bobot contoh, tiga error umum, MLP [4, 8, 8, 3] dicocokkan dengan NumPy | dijalankan | ±5–10 dtk |
| `inspect_layer.py` | `named_parameters`, forward hook, torchinfo | dijalankan | ±5–10 dtk |
| `export_netron.py` | ekspor ONNX satu berkas untuk Netron | dijalankan | ±20–30 dtk |
| `aktivasi.py` | nilai dan turunan 7 aktivasi (autograd float64), angka khas | dijalankan | ±5–10 dtk |
| `dead_relu_init.py` | fraksi neuron ReLU mati sejak inisialisasi (forward saja) | dijalankan | ±10 dtk |
| `wilayah_linear.py` | cek numerik jumlah wilayah linear 1 + n + C(n, 2) | dijalankan | < 2 dtk |
| `hitung_fc_llm.py` | porsi matriks FC di GPT-2 small, FFN model modern; `--hf`: shape Conv1D GPT-2 | dijalankan | < 1 dtk; `--hf` ±30 dtk |

## 1. `python mlp_dari_nol.py`

```text
y = Wx + b       : [-3.4  1.8]
Y = XW^T + b     :
 [[-3.4  1.8]
 [ 5.1 -1.7]]
parameter = 8 | MAC per sampel = 6
XOR: [0. 1. 1. 0.]
ruang h (sesudah ReLU): [[0.0, 0.0], [1.0, 0.0], [1.0, 0.0], [2.0, 1.0]]
MLP [4, 8, 8, 3] relu baris 0: [0.0653 0.0764 0.2977]
MLP [4, 8, 8, 3] gelu baris 0: [0.0927 0.1259 0.3384]
MLP [4, 8, 8, 3] silu baris 0: [0.1082 0.1452 0.3504]
parameter = 139 | MAC (batch 5) = 600
bobot disimpan ke mlp_bobot.npz
```

## 2. `python mlp_torch.py` (sesudah langkah 1)

```text
weight.shape: (2, 3) | bias.shape: (2,)
Y = tensor([[-3.4000,  1.8000],
        [ 5.1000, -1.7000]])
sama dengan F.linear     : True
sama dengan X @ W.T + b  : True
shape (4, 5)  -> RuntimeError: addmm: mat1 and mat2 shapes cannot be multiplied (4x5 and 3x2)
dtype long    -> RuntimeError: mat1 and mat2 must have the same dtype, but got Long and Float
dtype float64 -> RuntimeError: mat1 and mat2 must have the same dtype, but got Double and Float
relu selisih maks |torch - numpy| = 0.00e+00
gelu selisih maks |torch - numpy| = 2.78e-17
silu selisih maks |torch - numpy| = 2.78e-17
parameter: 139 | sama dengan hitungan NumPy: True
Sequential(
  (0): Linear(in_features=4, out_features=8, bias=True)
  (1): ReLU()
  (2): Linear(in_features=8, out_features=8, bias=True)
  (3): ReLU()
  (4): Linear(in_features=8, out_features=3, bias=True)
)
```

## 3. `python inspect_layer.py`

```text
== named_parameters (nama, shape, jumlah)
0.weight   (8, 4)     32  mean=-0.0243 std=0.2794
0.bias     (8,)        8  mean=-0.0961 std=0.3389
2.weight   (8, 8)     64  mean=+0.0094 std=0.2122
2.bias     (8,)        8  mean=-0.0979 std=0.1890
4.weight   (3, 8)     24  mean=-0.0411 std=0.1838
4.bias     (3,)        3  mean=+0.0170 std=0.0514
total: 139
modul 0 Linear keluaran (256, 8) fraksi nol=0.000
modul 1 ReLU   keluaran (256, 8) fraksi nol=0.598
modul 2 Linear keluaran (256, 8) fraksi nol=0.000
modul 3 GELU   keluaran (256, 8) fraksi nol=0.000
modul 4 Linear keluaran (256, 3) fraksi nol=0.000
neuron ReLU lapis 1 yang mati di batch ini: []
fraksi aktif per neuron ReLU: [0.29, 0.32, 0.06, 0.21, 0.27, 0.73, 0.69, 0.66]
============================================================================================================================================
Layer (type:depth-idx)                   Input Shape               Output Shape              Param #                   Mult-Adds
============================================================================================================================================
Sequential                               [16, 4]                   [16, 3]                   --                        --
├─Linear: 1-1                            [16, 4]                   [16, 8]                   40                        640
├─ReLU: 1-2                              [16, 8]                   [16, 8]                   --                        --
├─Linear: 1-3                            [16, 8]                   [16, 8]                   72                        1,152
├─GELU: 1-4                              [16, 8]                   [16, 8]                   --                        --
├─Linear: 1-5                            [16, 8]                   [16, 3]                   27                        432
============================================================================================================================================
Total params: 139
Trainable params: 139
Non-trainable params: 0
Total mult-adds (Units.MEGABYTES): 0.00
============================================================================================================================================
Input size (MB): 0.00
Forward/backward pass size (MB): 0.00
Params size (MB): 0.00
Estimated Total Size (MB): 0.00
============================================================================================================================================
```

## 4. `python export_netron.py`, lalu `netron mlp_m04.onnx`

Keluaran stdout (stderr berisi peringatan `torchvision is not installed. Skipping torchvision::nms` dan sejenisnya; bukan error):

```text
[torch.onnx] Obtain model graph for `Sequential([...]` with `torch.export.export(..., strict=False)`...
[torch.onnx] Obtain model graph for `Sequential([...]` with `torch.export.export(..., strict=False)`... [OK]
[torch.onnx] Run decompositions...
[torch.onnx] Run decompositions... [OK]
[torch.onnx] Translate the graph into ONNX...
[torch.onnx] Translate the graph into ONNX... [OK]
[torch.onnx] Optimize the ONNX graph...
[torch.onnx] Optimize the ONNX graph... [OK]
berkas: mlp_m04.onnx 7258 byte
opset: [('ai.onnx', 20)]
node: ['Gemm', 'Relu', 'Gemm', 'Gelu', 'Gemm']
node pertama: Gemm ['x', '0.weight', '0.bias'] {'transA': 0, 'transB': 1, 'alpha': 1.0, 'beta': 1.0}
initializer: [('0.weight', [8, 4]), ('0.bias', [8]), ('2.weight', [8, 8]), ('2.bias', [8]), ('4.weight', [3, 8]), ('4.bias', [3])]
input: [('x', ['batch', 4])]
Buka:  netron mlp_m04.onnx   (atau seret berkas ke https://netron.app)
```

`netron --version` mencetak `9.4.1`. Perintah `netron mlp_m04.onnx` menyalakan server lokal dan mencetak alamatnya;
tambahkan `-b` untuk membuka browser otomatis, atau seret berkasnya ke https://netron.app.
Tanpa `external_data=False`, exporter menulis dua berkas (`.onnx` + `.onnx.data`) yang harus selalu dipindahkan bersama.

## 5. `python aktivasi.py`

```text
z                        -3.0       -1.0       -0.5        0.0        0.5        1.0        3.0
sigmoid              0.047426   0.268941   0.377541   0.500000   0.622459   0.731059   0.952574
sigmoid'             0.045177   0.196612   0.235004   0.250000   0.235004   0.196612   0.045177
tanh                -0.995055  -0.761594  -0.462117   0.000000   0.462117   0.761594   0.995055
tanh'                0.009866   0.419974   0.786448   1.000000   0.786448   0.419974   0.009866
ReLU                 0.000000   0.000000   0.000000   0.000000   0.500000   1.000000   3.000000
ReLU'                0.000000   0.000000   0.000000   0.000000   1.000000   1.000000   1.000000
LeakyReLU(0,01)     -0.030000  -0.010000  -0.005000   0.000000   0.500000   1.000000   3.000000
LeakyReLU(0,01)'     0.010000   0.010000   0.010000   0.010000   1.000000   1.000000   1.000000
GELU eksak          -0.004050  -0.158655  -0.154269   0.000000   0.345731   0.841345   2.995950
GELU eksak'         -0.011946  -0.083315   0.132505   0.500000   0.867495   1.083315   1.011946
GELU tanh           -0.003637  -0.158808  -0.154286   0.000000   0.345714   0.841192   2.996363
GELU tanh'          -0.011584  -0.082964   0.132630   0.500000   0.867370   1.082964   1.011584
SiLU                -0.142278  -0.268941  -0.188770   0.000000   0.311230   0.731059   2.857722
SiLU'               -0.088104   0.072329   0.260039   0.500000   0.739961   0.927671   1.088104
min GELU eksak = -0.169971 di z = -0.7518 | min turunan = -0.128904 di z = -1.4142
min SiLU       = -0.278465 di z = -1.2785 | min turunan = -0.099839 di z = -2.3994
maks |GELU - GELU_tanh| = 0.000473 di z = -2.6989 (nilai selisih -0.000473)
selisih di z = -2,7 dan +2,7: [-0.00047323462874193645, -0.0004732346287421585]
ambang jenuh (turunan < 5% maks): tanh |z| > 2.178272, sigmoid |z| > 4.356544
```

## 6. `python dead_relu_init.py`

```text
inisialisasi                    mati L4  mati L6  mati L8   <1% L8   RMS z L1 -> L8
N(0, 0,25/fan_in), b = 0          0.39%    2.34%    4.95%    12.1%   0.502 -> 0.0003
N(0, 1/fan_in), b = 0             0.39%    2.34%    4.95%    12.1%   1.004 -> 0.0815
He N(0, 2/fan_in), b = 0          0.39%    2.34%    4.95%    12.1%   1.420 -> 1.3034
N(0, 4/fan_in), b = 0             0.39%    2.34%    4.95%    12.1%   2.008 -> 20.8543
He + bias U(±1/sqrt(fan_in))      0.39%    2.34%    5.21%    12.0%   1.420 -> 1.3121
N(0, 0,25/fan_in) + bias U       13.54%   46.35%   47.92%    48.0%   0.503 -> 0.0395
bawaan nn.Linear                  5.34%   41.67%   46.61%    47.8%   0.582 -> 0.0394
bias nol: himpunan neuron mati lapis 8 (seed 0) identik untuk semua skala: True
kotak 2D, nn.Linear(2, .) bawaan: mati 0.0830, selalu aktif 0.0837, teori 1/12 = 0.0833
```

Angka lapis 8 bergantung seed karena satu lapis hanya 256 neuron: catatan riset R04 mencatat 54,0% dan 47,0%
untuk inisialisasi bawaan dengan seed lain. Pola yang stabil: sekitar separuh (bawaan) vs beberapa persen (He, bias nol).

## 7. `python wilayah_linear.py`

```text
 n  rumus  hitung
 1      2       2
 2      4       4
 3      7       7
 4     11      11
 5     16      16
 6     22      22
 7     29      29
 8     37      37
 9     46      46
10     56      56
segitiga lab-ruang-dilipat: 7 wilayah
tiga garis melalui titik asal: 6 wilayah
```

## 8. `python hitung_fc_llm.py` dan `python hitung_fc_llm.py --hf`

```text
FFN satu blok       : 768*3072 + 3072 + 3072*768 + 768 = 4,722,432
attention linear    : 1,771,776 (QKV) + 590,592 (O) = 2,362,368
satu blok           : 7,087,872
unembedding (= wte) : 768*50257 = 38,597,376
total GPT-2 small   : 124,439,808
  FFN 12 blok                      56,669,184   45.54%
  attention linear 12 blok         28,348,416   22.78%
  wte = unembedding                38,597,376   31.02%
  wpe (posisi)                        786,432    0.63%
  LayerNorm (25 buah)                  38,400    0.03%
  SEMUA matriks FC termasuk wte   123,614,976   99.34%
MAC per token (bobot FC saja): 123,532,032  ~ 2.471e+08 FLOP

FFN SwiGLU (gate, up: d -> d_ff; down: d_ff -> d; tanpa bias)
  Qwen3-0.6B   d= 1024 d_ff= 3072 rasio=3.00  per lapis     9,437,184  x28 =     264,241,152
  Qwen3.8-27B  d= 5120 d_ff=17408 rasio=3.40  per lapis   267,386,880  x64 =  17,112,760,320
  stories260K  d=   64 d_ff=  172 rasio=2.69  per lapis        33,024  x5 =         165,120
  unembedding Qwen3.8-27B: 5120*248320 = 1,271,398,400  (= 4.75 lapis FFN)
```

Tambahan dari `--hf` (bobot acak dari konfigurasi, tanpa unduhan):

```text
  unembedding Qwen3.8-27B: 5120*248320 = 1,271,398,400  (= 4.75 lapis FFN)
attn.c_attn  Conv1D  weight (768, 2304)  bias (2304,)
attn.c_proj  Conv1D  weight (768, 768)  bias (768,)
mlp.c_fc     Conv1D  weight (768, 3072)  bias (3072,)
mlp.c_proj   Conv1D  weight (3072, 768)  bias (768,)
lm_head      Linear  weight (50257, 768)  bias None
mlp.act: NewGELUActivation
lm_head berbagi bobot dengan wte: True
parameter GPT2LMHeadModel(GPT2Config()): 124,439,808
```

## Catatan

- Tidak ada skrip yang menjalankan training. Training live hanya ada di lab MLP Playground di browser pembaca.
- Lab di halaman menghitung ulang angka yang sama di JavaScript; `VAI.m04.selftest()` membandingkannya dengan vektor uji riset R04.
- Ukuran berkas ONNX bisa berbeda beberapa byte antar versi exporter; yang stabil adalah daftar node dan shape initializer.
