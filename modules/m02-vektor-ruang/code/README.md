# M02 · Kode pendamping — Matematika Vektor

Semua skrip dijalankan dari folder modul (`modules/m02-vektor-ruang/`) dengan Python venv kursus. Keluaran di bawah adalah keluaran nyata dari mesin pembuat kursus (Windows 11, CPU, 24 Des 2026): Python 3.12.10, torch 2.16.0+cpu, numpy 2.5.5, einops 0.8.2, scikit-learn 1.10.0, scipy 1.18.1.

Tidak ada training. Tingkat verifikasi mengikuti `_swarm/CURRICULUM.md` §5: **[dijalankan]** = dijalankan penuh, keluaran asli; **[introspeksi]** = signature dicek; **[tidak dijalankan]** hanya ada di halaman (contoh SVD bobot Qwen3-8B, butuh unduhan ±16,4 GB).

Pada PowerShell/Windows, cetak teks non-ASCII butuh `PYTHONIOENCODING=utf-8` bila keluaran dialirkan ke pipe atau berkas.

| Skrip | Tingkat | Dipakai di halaman |
|---|---|---|
| `vektor_dasar.py` | [dijalankan] | semua angka di prosa, tabel simulasi, vektor uji selftest |
| `shape_drill.py` | [dijalankan] | latihan 2.2 |
| `dot_cosine.py` | [dijalankan] | bagian dot & cosine |
| `jebakan_dim.py` | [dijalankan] | bagian dot & cosine |
| `aturan_broadcast.py` | [dijalankan] | bagian shape |
| `pecah_head.py` | [dijalankan] | bagian shape |
| `einsum_broadcast.py` | [dijalankan] | bagian shape |
| `svd_rank_k.py` | [dijalankan] | bagian SVD |
| `cos_acak.py` | [dijalankan] | bagian dimensi tinggi |
| `introspeksi_fns.py` | [introspeksi] | kartu fungsi (data.js) |

## vektor_dasar.py · [dijalankan]

Semua contoh angka modul: norma, dot product, hukum cosinus, proyeksi, tiga peringkat kemiripan, matriks preset (Mp, det, rank), komposisi AB/BA, SVD (2×3, rating 6×5, gambar rumah 64×64, komponennya, derau Gaussian), penghematan LoRA, paritas RNG lab, simulasi cosine acak N = 2.000 untuk enam nilai d, konsentrasi jarak, volume bola, varians q·k, dan lemma JL. ±12–13 detik hitungan (±20 detik wall-clock dengan antrean torch; satu mesin, beban paralel). `--cepat` melewati d = 4.096 dan eksperimen proyeksi acak.

```text
..\..\.work\venv\Scripts\python.exe code\vektor_dasar.py
```

Keluaran:

```text

======== 1. vektor dan norma =========================================
v = (3, 4): L2 5.0  L1 7.0  Linf 4.0  unit [0.6 0.8]
a + b = [3. 1. 4.]  |a+b| = 5.09902  (|a| + |b| = 6)
a - b = [-1.  3.  0.]  |a|_1 = 5.0  |a|_inf = 2.0

======== 2. dot product, hukum cosinus, proyeksi =====================
2D: dot 5  cos 0.707107  sudut 45.0000°  hukum cosinus 5.000000 = 5.000000
    proj [0.5 1.5]  sisa [ 1.5 -0.5]  sisa·b 0.0e+00  proyeksi skalar 1.581139
3D: dot 4  cos 0.444444  sudut 63.6122°  hukum cosinus 10.000000 = 10.000000
    proj [ 0.888889 -0.444444  0.888889]  sisa [0.111111 2.444444 1.111111]  sisa·b 0.0e+00  proyeksi skalar 1.333333
dot besar = searah DAN panjang, a = (1, 2, 2):
    b = [0.5, 1, 1]    dot   4.50   cos  1.000000   |b| 1.5000
    b = [6, -3, 6]     dot  12.00   cos  0.444444   |b| 9.0000
    b = [2, 1, -2]     dot   0.00   cos  0.000000   |b| 3.0000
    b = [-1, -2, -2]   dot  -9.00   cos -1.000000   |b| 3.0000
    b = [1, 0, 0]      dot   1.00   cos  0.333333   |b| 1.0000
Q Q^T = I: True  det Q = -1.0
rotasi menjaga semua dot product: maks |selisih Gram| = 4.440892098500626e-16

======== 3. tiga ukuran kemiripan (q = (3, 1)) =======================
skala A 1.0: dot BDCHAFEG  cos ABCDHFEG  euclid CAHFDBEG   A: dot 5 cos 1.000000 euclid 1.581139
skala A 0.5: dot BDCHAFEG  cos ABCDHFEG  euclid CAHFDBEG   A: dot 2.5 cos 1.000000 euclid 2.371708
skala A 2.0: dot BDACHFEG  cos ABCDHFEG  euclid ACHFDBEG   A: dot 10 cos 1.000000 euclid 0.000000
skala A 5.0: dot ABDCHFEG  cos ABCDHFEG  euclid CHFDBEAG   A: dot 25 cos 1.000000 euclid 4.743416
normalisasi : dot ABCDHFEG  cos ABCDHFEG  euclid ABCDHFEG
    {'A': (1.0, 0.0), 'B': (0.997334, 0.073024), 'C': (0.989949, 0.141778), 'D': (0.894427, 0.459506), 'E': (0.0, 1.414214), 'F': (0.447214, 1.051462), 'G': (-1.0, 2.0), 'H': (0.645942, 0.841496)}

======== 4. matriks: Mp, det, rank (p = (1, 2, 3)) ===================
identitas                Mp = [1. 2. 3.]   det  1.000   rank 3
rotasi z 45°             Mp = [-0.707107  2.12132   3.      ]   det  1.000   rank 3
rotasi z 90°             Mp = [-2.  1.  3.]   det  1.000   rank 3
skala (2; 0,5; 1)        Mp = [2. 1. 3.]   det  1.000   rank 3
skala (2; 2; 2)          Mp = [2. 4. 6.]   det  8.000   rank 3
geser xy                 Mp = [3. 2. 3.]   det  1.000   rank 3
proyeksi xy              Mp = [1. 2. 0.]   det  0.000   rank 2
proyeksi bidang x+y+z=0  Mp = [-1.  0.  1.]   det  0.000   rank 2
refleksi z               Mp = [ 1.  2. -3.]   det -1.000   rank 3
rank-1 ke garis          Mp = [2. 2. 2.]   det  0.000   rank 1
A = rotasi z 90°, B = geser xy:  AB e2 = [-1.  1.  0.]   BA e2 = [-1.  0.  0.]
interpolasi rotasi 90° di t = 0,5: det = 0.5
P(1,1,1) = [0. 0. 0.]  P(2,2,2) = [0. 0. 0.]  P(1,0,0) = [ 0.666667 -0.333333 -0.333333]  P(2,1,1) = [ 0.666667 -0.333333 -0.333333]  P^2 = P: True
G3: (2x3)(3x4) = [[4, 5, 4, 8], [10, 11, 13, 20]]  kali-tambah 24
logit GPT-2 small per token: 38597376  untuk T = 1024: 39523713024
parameter GPT-2 small: 124439808  kali-tambah layer linear per token: 123532032

======== 5. SVD dan aproksimasi rank-k ===============================
2x3: S [5. 3.]  A_1 [[2.5, 2.5, 0.0], [2.5, 2.5, 0.0]]  err 3.0  energi 0.735294  |A|_F 5.830952
[[3,0],[4,5]]: S [6.708204 2.236068]  S1*S2 = 15.0
rating 6x5: S [14.002379 11.14301   2.068133  1.220459  0.      ]  rank 4
    k = 0: err rumus 18.055470   err langsung 18.055470   energi 0.000000
    k = 1: err rumus 11.398832   err langsung 11.398832   energi 0.601431
    k = 2: err rumus 2.401394   err langsung 2.401394   energi 0.982311
    k = 3: err rumus 1.220459   err langsung 1.220459   energi 0.995431
    k = 4: err rumus 0.000000   err langsung 0.000000   energi 1.000000
rumah 64x64: piksel (0,0) (14,48) (20,26) (45,25) (35,15) (60,10): [0.15, 0.95, 0.55, 0.35, 0.75, 0.4]  jumlah 1454.8
    |H|_F 28.544001  rank 24  S[:5] [24.723485 12.611766  3.757561  3.33165   2.937806]
    k =  1: err 14.265668  err rel 0.499778  energi 0.750222  angka disimpan 128 dari 4096
    k =  2: err 6.667281  err rel 0.233579  energi 0.945441  angka disimpan 256 dari 4096
    k =  4: err 4.385599  err rel 0.153643  energi 0.976394  angka disimpan 512 dari 4096
    k =  8: err 2.236569  err rel 0.078355  energi 0.993860  angka disimpan 1024 dari 4096
    k = 16: err 0.797622  err rel 0.027944  energi 0.999219  angka disimpan 2048 dari 4096
    komponen persegi panjang      rank 1
    komponen papan catur          rank 1
    komponen lingkaran r = 9      rank 7
    komponen segitiga bertangga   rank 16
derau Gauss 64x64 (Rng(2026)): z[0,0..2] [-0.450678  1.170476 -0.669067]  S1 15.405774  S64 0.092004  rank 64
    k =  1: energi 0.057473  err 62.387903
    k =  2: energi 0.112280  err 60.546809
    k =  8: energi 0.382594  err 50.493871
    k = 32: energi 0.890144  err 21.299322
LoRA 768x768 r = 8: 12288 angka = 2.08 % dari 589824
LoRA 4096x4096 r = 8: 65536 angka = 0.39 % dari 16777216
LoRA 4096x4096 r = 64: 524288 angka = 3.12 % dari 16777216

======== 6. geometri dimensi tinggi ==================================
paritas RNG (seed, N, d) -> x0[:3], |x0|, cos(x0,x1), sd cos, maks |cos|, rata-rata norma
      42  50    3: [-0.956162  0.32207  -0.273026] 1.045236197 -0.017501153 0.570494337 0.999536903 1.638393249
      42  50  768: [-0.956162  0.32207  -0.273026] 27.371141452 0.078286755 0.035523406 0.120496404 27.758315509
       7 100  100: [ 2.759373  1.131981 -0.068051] 9.958621230 -0.099399550 0.099724564 0.377693852 10.064164825
    2026  20 4096: [-0.450678  1.170476 -0.669067] 64.261872804 -0.002655013 0.016312752 0.046470221 64.134504130
K_d: {3: 0.5, 10: 1.164105, 100: 3.959415, 768: 11.045012, 4096: 25.527631}
P(|cos| < 0,1) eksak d = 100: 0.680252
P(|cos| < 0,1) eksak d = 768: 0.994489
d | sd cos | 1/sqrt(d) | frac |cos|<0,1 | maks |cos| | sudut min | norma rata | norma sd | jarak maks/min (titik 0) | jarak/sqrt(2d) | rms
   2 | 0.707285 | 0.707107 |   6.38 % | 1.000000 |  0.00° | 1.2605 | 0.6547 |  158.53 | 0.890 | 1.004   (|rata-rata cos| 0.00023)
   3 | 0.577158 | 0.577350 |  10.02 % | 0.999999 |  0.06° | 1.5888 | 0.6795 |   23.43 | 0.918 | 0.997   (|rata-rata cos| 0.00021)
  10 | 0.316230 | 0.316228 |  23.01 % | 0.974928 | 12.86° | 3.0853 | 0.6994 |    5.14 | 0.976 | 1.000   (|rata-rata cos| 0.00017)
 100 | 0.099988 | 0.100000 |  68.02 % | 0.494912 | 60.34° | 9.9402 | 0.7114 |    1.54 | 0.994 | 0.997   (|rata-rata cos| 0.00001)
 768 | 0.036102 | 0.036084 |  99.46 % | 0.180186 | 79.62° | 27.6834 | 0.7064 |    1.16 | 0.999 | 0.999   (|rata-rata cos| 0.00000)
4096 | 0.015631 | 0.015625 | 100.00 % | 0.077872 | 85.53° | 64.0032 | 0.6912 |    1.08 | 1.000 | 1.000   (|rata-rata cos| 0.00002)
q·k, d_k =   8: varians 8.19  sd setelah dibagi sqrt(d_k) 1.012
q·k, d_k =  64: varians 64.37  sd setelah dibagi sqrt(d_k) 1.003
q·k, d_k = 512: varians 509.39  sd setelah dibagi sqrt(d_k) 0.997
bola satuan / kubus [-1,1]^2: 7.854e-01   kulit 1 % terluar: 1.99 %
bola satuan / kubus [-1,1]^3: 5.236e-01   kulit 1 % terluar: 2.97 %
bola satuan / kubus [-1,1]^10: 2.490e-03   kulit 1 % terluar: 9.56 %
bola satuan / kubus [-1,1]^20: 2.461e-08   kulit 1 % terluar: 18.21 %
bola satuan / kubus [-1,1]^100: 1.868e-70   kulit 1 % terluar: 63.40 %
kulit 1 % terluar d = 768: 99.96 %
JL k minimum n = 2000: [6515, 1754, 364]
JL k minimum n = 1000000: [11841, 3188, 663]
JL k minimum n = 1000000000: [17762, 4782, 994]
proyeksi acak 4096 -> 1024: 97.7 % pasangan dalam ±10 %  (rentang 0.814–1.219, 1999000 pasangan)
proyeksi acak 4096 -> 256: 75.0 % pasangan dalam ±10 %  (rentang 0.624–1.507, 1999000 pasangan)

selesai dalam 12.6 s
```

## shape_drill.py · [dijalankan]

Sepuluh soal shape bergaya model 260K (B = 2, T = 5, d = 64, h = 8, V = 512), dicek `assert`, plus bonus jebakan `keepdim`. Tanpa `--jawab` (dan bila dijalankan di terminal) skrip menunggu Enter sebelum tiap jawaban.

```text
..\..\.work\venv\Scripts\python.exe code\shape_drill.py --jawab
```

Keluaran:

```text
Soal  1. (B,T,d) @ (d,V): logit
         shape = (2, 5, 512)  ✓
Soal  2. proyeksi query (B,T,d) @ (d,d)
         shape = (2, 5, 64)  ✓
Soal  3. pecah head: q.view(B,T,h,dh).transpose(1,2)
         shape = (2, 8, 5, 8)  ✓
Soal  4. skor: (B,h,T,dh) @ (B,h,dh,T)
         shape = (2, 8, 5, 5)  ✓
Soal  5. skor lewat einsum 'bhtd,bhsd->bhts'
         shape = (2, 8, 5, 5)  ✓
Soal  6. jumlah berbobot 'bhts,bhsd->bhtd'
         shape = (2, 8, 5, 8)  ✓
Soal  7. gabung head: o.transpose(1,2).reshape(B,T,d)
         shape = (2, 5, 64)  ✓
Soal  8. gabung head: rearrange(o, 'b h t d -> b t (h d)')
         shape = (2, 5, 64)  ✓
Soal  9. bias per fitur: (B,T,d) + (d,)
         shape = (2, 5, 64)  ✓
Soal 10. pusatkan per token: x - x.mean(-1, keepdim=True)
         shape = (2, 5, 64)  ✓
Soal 7 dan 8 identik isinya (torch.equal) ✓
Bonus: x - x.mean(-1) tanpa keepdim -> The size of tensor a (64) must match the size of tensor b (5) at non-singleton dimension 2
Semua 10 soal lolos assert.
```

## dot_cosine.py · [dijalankan]

Blok kode bagian dot & cosine: dot, norma, cosine, proyeksi, dan tiga ukuran untuk kandidat A, B, C.

```text
..\..\.work\venv\Scripts\python.exe code\dot_cosine.py
```

Keluaran:

```text
tensor(5.) tensor(5.)
tensor(2.2361) tensor(3.1623)
tensor(0.7071)
tensor([0.5000, 1.5000]) tensor([ 1.5000, -0.5000]) tensor(0.)
tensor([ 5.0000, 20.5000,  9.8000])
tensor([1.0000, 0.9973, 0.9899])
tensor([1.5811, 3.3541, 0.4472])
```

## jebakan_dim.py · [dijalankan]

Jebakan default `dim` dan dtype (dua di antaranya tanpa error).

```text
..\..\.work\venv\Scripts\python.exe code\jebakan_dim.py
```

Keluaran:

```text
dot pada matriks -> RuntimeError: 1D tensors expected, but got 2D and 2D tensors
dot beda dtype  -> RuntimeError: dot : expected both vectors to have same dtype, but found Long and Float
cosine tanpa dim -> IndexError: Dimension out of range (expected to be in range of [-1, 0], but got 1)
normalize tanpa dim -> tensor([[[0.4472, 0.4472],
         [0.8944, 0.8944]]])
normalize dim=-1   -> tensor([[[0.6000, 0.8000],
         [0.6000, 0.8000]]])
norm tensor int     -> NotImplementedError: linalg.vector_norm: Expected a floating point or complex tensor as input. Got Long
norm tanpa dim      -> tensor(11.1803)
norm per token      -> tensor([[ 5., 10.]])
```

## aturan_broadcast.py · [dijalankan]

Aturan broadcasting sebagai fungsi Python, diuji terhadap `torch.broadcast_shapes` pada 500 pasangan acak.

```text
..\..\.work\venv\Scripts\python.exe code\aturan_broadcast.py
```

Keluaran:

```text
(2, 5, 64) + (64,) -> (2, 5, 64)
(8, 1, 6, 1) + (7, 1, 5) -> (8, 7, 6, 5)
(15, 3, 5) + (3, 1) -> (15, 3, 5)
() + (3,) -> (3,)
(2, 3) + (3, 2) -> gagal di sumbu -1: 3 vs 2
cocok dengan torch.broadcast_shapes: 500 dari 500 pasangan acak
```

## pecah_head.py · [dijalankan]

`reshape`/`view` vs `permute`: pemecahan head yang benar dan yang diam-diam mencampur token; `view` sesudah `transpose`.

```text
..\..\.work\venv\Scripts\python.exe code\pecah_head.py
```

Keluaran:

```text
[[0, 1, 2, 3], [4, 5, 6, 7], [8, 9, 10, 11]]
torch.Size([1, 2, 3, 2]) torch.Size([1, 2, 3, 2])
head 0 benar: [[0, 1], [4, 5], [8, 9]]
head 0 salah: [[0, 1], [2, 3], [4, 5]]
True
(12, 1, 4) False
view: view size is not compatible with input tensor's size and str ...
[[0, 4, 8, 1, 5, 9, 2, 6, 10, 3, 7, 11]]
```

## einsum_broadcast.py · [dijalankan]

Broadcasting, jebakan `keepdim`, einsum dari LLM (dicocokkan dengan `@`), mode implisit, dan pesan error einsum.

```text
..\..\.work\venv\Scripts\python.exe code\einsum_broadcast.py
```

Keluaran:

```text
torch.Size([2, 5, 64])
torch.Size([8, 7, 6, 5])
gagal: Attempting to broadcast a dimension of length 2 at -1! Mismatching argument at index 1 had (3, 2); but expected shape should be broadcastable to [2, 3]
torch.Size([2, 5, 4])
tanpa keepdim: The size of tensor a (4) must match the size of tensor b (5) at non-singleton dimension 2
torch.Size([2, 4, 5, 5]) True
torch.Size([2, 5, 32])
[[1.0], [2.0], [3.0]]
einsum(): subscript j has size 4 for operand 1 which does not broadcast with previously seen size 3
```

## svd_rank_k.py · [dijalankan]

`torch.linalg.svd` penuh vs reduced, rekonstruksi rank-1, Eckart–Young, energi.

```text
..\..\.work\venv\Scripts\python.exe code\svd_rank_k.py
```

Keluaran:

```text
torch.Size([2, 2]) tensor([5.0000, 3.0000]) torch.Size([3, 3])
torch.Size([2, 3])
tensor([[2.5000e+00, 2.5000e+00, 4.6731e-08],
        [2.5000e+00, 2.5000e+00, 4.6731e-08]])
tensor(3.) tensor(3.0000)
tensor(0.7353)
tensor([[1.0000, 0.0000],
        [0.0000, 1.0000]])
```

## cos_acak.py · [dijalankan]

Baris d = 3 dan d = 768 tabel simulasi cosine acak (seed sama dengan riset).

```text
..\..\.work\venv\Scripts\python.exe code\cos_acak.py
```

Keluaran:

```text
d=   3  sd cos 0.577158  1/sqrt(d) 0.577350  |cos|<0.1 0.1002  maks |cos| 1.0000  norma 1.59 +- 0.679
d= 768  sd cos 0.036102  1/sqrt(d) 0.036084  |cos|<0.1 0.9946  maks |cos| 0.1802  norma 27.68 +- 0.706
```

## introspeksi_fns.py · [introspeksi]

Signature semua fungsi di kartu fungsi modul dari versi terpasang (sumber: `inspect.signature` atau baris pertama docstring untuk builtin C).

```text
..\..\.work\venv\Scripts\python.exe code\introspeksi_fns.py
```

Keluaran:

```text
python 3.12.10 | torch 2.16.0+cpu | numpy 2.5.5 | einops 0.8.2 | scikit-learn 1.10.0
torch.tensor                                             [docstring] tensor(data, *, dtype=None, device=None, requires_grad=False, pin_memory=False) -> Tensor
torch.dot                                                [docstring] dot(input, tensor, *, out=None) -> Tensor
torch.matmul                                             [docstring] matmul(input, other, *, out=None) -> Tensor
torch.einsum                                             [inspect  ] (*args: Any) -> torch.Tensor
torch.linalg.norm                                        [docstring] linalg.norm(input, ord=None, dim=None, keepdim=False, *, out=None, dtype=None) -> Tensor
torch.nn.functional.cosine_similarity                    [docstring] cosine_similarity(x1, x2, dim=1, eps=1e-8) -> Tensor
torch.nn.functional.normalize                            [inspect  ] (input: torch.Tensor, p: float = 2.0, dim: int = 1, eps: float = 1e-12, out: torch.Tensor | None = None) -> torch.Tensor
torch.linalg.svd                                         [docstring] linalg.svd(A, full_matrices=True, *, driver=None, out=None) -> (Tensor, Tensor, Tensor)
torch.Tensor.reshape                                     [docstring] reshape(*shape) -> Tensor
torch.Tensor.permute                                     [docstring] permute(*dims) -> Tensor
torch.broadcast_shapes                                   [inspect  ] (*shapes)
einops.rearrange                                         [inspect  ] (tensor: Union[~Tensor, List[~Tensor]], pattern: str, **axes_lengths: Any) -> ~Tensor
torch.arange                                             [docstring] arange(start=0, end, step=1, *, out=None, dtype=None, layout=torch.strided, device=None, requires_grad=False) -> Tensor
torch.Tensor.view                                        [docstring] view(*shape) -> Tensor
torch.Tensor.transpose                                   [docstring] transpose(dim0, dim1) -> Tensor
torch.Tensor.mean                                        [docstring] mean(dim=None, keepdim=False, *, dtype=None) -> Tensor
torch.allclose                                           [docstring] allclose(input: Tensor, other: Tensor, rtol: float = 1e-05, atol: float = 1e-08, equal_nan: bool = False) -> bool
torch.equal                                              [docstring] equal(input, other) -> bool
torch.diag                                               [docstring] diag(input, diagonal=0, *, out=None) -> Tensor
torch.linalg.svdvals                                     [docstring] linalg.svdvals(A, *, driver=None, out=None) -> Tensor
numpy.random.default_rng                                 [inspect  ] (seed=None)
numpy.triu_indices                                       [inspect  ] (n, k=0, m=None)
sklearn.random_projection.johnson_lindenstrauss_min_dim  [inspect  ] (n_samples, *, eps=0.1)
```

## Catatan selisih dengan catatan riset

- Varians `q·k` (20.000 pasang, seed 0 di skrip ini): 8,19 / 64,37 / 509,39 untuk d_k = 8 / 64 / 512. Riset memakai seed lain dan mendapat 8,05 / 63,8 / 517,3. Keduanya ≈ d_k; halaman memakai angka skrip ini.
- Proyeksi acak JL (semua 1.999.000 pasangan, seed skrip ini): 97,7 % pasangan dalam ±10 % untuk k = 1.024 (rentang 0,814–1,219) dan 75,0 % untuk k = 256 (0,624–1,507). Riset: 97,5 % dan 74,7 % dari ±20.000 pasangan sampel; 97,7 % dan 73,4 % untuk semua pasangan dengan seed lain. Persentase stabil; rentang min–maks bergantung pada banyak pasangan.
- Matriks Gram sebelum/sesudah rotasi ortogonal: selisih maksimum 4,44·10⁻¹⁶ (sama dengan riset).
- Semua angka lain identik dengan `research/R02-vektor-ruang.md` §2 dan §7.

## Uji kalkulator shape (lab-shape-einsum)

Logika kalkulator di `labs.js` (`VAI.m02.calc`) dicocokkan dengan 1.275 kasus nyata torch 2.16.0 (`@`, `+`, `einsum`: shape hasil atau teks pesan error persis), ditambah 22 rantai `view`/`reshape`/`transpose`/`permute` (shape, stride, dan pesan error). Hasil: 1.275/1.275 cocok. Pembangkit kasus dan harness Node ada di `.work/scratch/build-M02/` (tidak dikirim bersama kursus).
