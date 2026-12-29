# Kode pendamping M08 · Neural Language Model, RNN, LSTM & GRU

Semua skrip dijalankan dari folder modul (`modules/m08-rnn-lstm/`) dengan Python venv kursus:

```bash
cd "modules/m08-rnn-lstm"
../../.work/venv/Scripts/python.exe code/<nama>.py
```

Lingkungan: Python 3.12, torch 2.16.0+cpu, numpy 2.5.5, Windows 11, CPU tanpa GPU. Setiap skrip memanggil `torch.set_num_threads(4)`.
Skrip yang memakai Bahasa Mini atau RNG kursus mengimpor `project/llm_mini/bahasa_mini.py` dan `project/llm_mini/rng.py` (kembar `TXT.mini` dan `IMG.rng` di browser); `char_rnn.py` dan `gru_paritas.py` membaca aset `assets/models/teks-uu28-2014.js` (dibuat M03).

**Tidak ada training sungguhan.** Dua skrip berlabel **[smoke]** melatih model mainan (8.024 dan 16.464 parameter) selama 300 dan 200 langkah, 4–11 detik termasuk impor torch (satu mesin, beban paralel), hanya untuk membuktikan kode benar: loss awal ≈ ln V, perplexity/bpc turun. Run panjang (`nplm.py` 1.500 langkah, `char_rnn.py --steps 1000`) ditulis tetapi tidak dijalankan; angkanya berasal dari rekaman riset R08 dan dari lab yang dilatih di browser pembaca.

Keluaran di bawah adalah stdout nyata dari run 25 Des 2026. Baris yang sama ditempel di halaman modul (dicek otomatis: setiap baris `pre.code-out` di halaman ada di keluaran ini). Baris `ResourceWarning … slot0.lock` di stderr berasal dari kunci antrean torch bersama, bukan dari skrip, dan tidak ditampilkan.

| Berkas | Isi | Tingkat verifikasi |
|---|---|---|
| `rnn_dasar.py` | nn.RNN: jumlah parameter, nama bobot, bentuk keluaran; RNN kecil lab-rnn-unroll-3d (bobot Rng(80)) dibaca nn.RNN. | [dijalankan] |
| `rnn_dari_nol.py` | Sel RNN tanh + BPTT manual, dibandingkan dengan autograd, `gradcheck`, dan `nn.RNN`; contoh skalar 3 langkah (Gambar 8.3). | [dijalankan] |
| `hitung_parameter.py` | Rumus parameter RNN/GRU/LSTM (dua bias, `proj_size`, bertumpuk, dua arah) vs `sum(p.numel())`; rumus parameter NPLM Bengio 2003. | [dijalankan] |
| `api_rnn.py` | Perilaku API yang menjebak: urutan gate i, f, g, o; LSTMCell satu langkah; GRU PyTorch vs Cho 2014; bentuk `h_n` dengan `batch_first`/dua arah/`proj_size`; dropout; pad/pack; inisialisasi dan bias forget; truncated BPTT tanpa `detach`. | [dijalankan] |
| `jacobian_norma.py` | Norma hasil kali Jacobian ‖∂h_T/∂h_t‖₂ (RNN tanh, ortogonal × s) dan ‖∂c_T/∂c_t‖₂ (LSTM, bias forget b_f); cek dengan `torch.autograd.functional.jacobian`. Angka sama dengan lab-gradien-memudar. | [dijalankan] |
| `gru_paritas.py` | Vektor uji paritas mesin GRU JavaScript di labs.js (selftest lab-char-rnn) terhadap `nn.GRU` + `nn.Linear` PyTorch dengan bobot yang dibangkitkan sama persis. | [dijalankan] |
| `lstm_gate_inspect.py` | LSTM 2 unit berbobot rancangan tangan: jejak gate per langkah, paritas dengan `nn.LSTM`, uji acak 6.020 sekuens, kasus terburuk "A lalu k × B". | [dijalankan] |
| `nplm.py` | NPLM Bengio (tanpa direct connections) pada Bahasa Mini v1; korpus, inisialisasi, dan urutan batch identik dengan lab-nplm. Mode `--smoke` = 300 langkah. | [smoke] |
| `char_rnn.py` | char-RNN GRU 48 unit pada teks UU 28/2014; loop training lengkap, sampling bertemperatur. Mode `--smoke` = 200 langkah. Run 1.000 langkah ditulis tetapi tidak dijalankan. | [smoke] |

## `rnn_dasar.py` [dijalankan]

```bash
../../.work/venv/Scripts/python.exe code/rnn_dasar.py
```

```text
parameter nn.RNN(10, 20): 640
[('weight_ih_l0', (20, 10)), ('weight_hh_l0', (20, 20)), ('bias_ih_l0', (20,)), ('bias_hh_l0', (20,))]
output (7, 3, 20) h_n (1, 3, 20) | output[-1] == h_n[0]? True
parameter RNN lab (PyTorch, dua bias): 576
sigma_max(W_hh) = 1.5571
h_1 (kucing): [-0.2594, 0.9233, 0.7919, 0.7105, -0.2156, -0.3455]
h_2 (yang)  : [0.7222, 0.2824, -0.9795, 0.8913, 0.7145, 0.7806]
||h_t - h'_t|| kucing vs anjing: [1.8185, 1.0343, 0.4013, 0.1158, 0.0505, 1.3355, 0.6996]
```

## `rnn_dari_nol.py` [dijalankan]

```bash
../../.work/venv/Scripts/python.exe code/rnn_dari_nol.py
```

```text
Wxh: maks |manual - autograd| = 5.55e-16
Whh: maks |manual - autograd| = 1.11e-16
b: maks |manual - autograd| = 4.44e-16
Wy: maks |manual - autograd| = 1.39e-16
gradcheck: True
loss: 10.34799795881217
nn.RNN vs manual h_T: 0.0
skalar h_1..h_3: [0.761594, 0.829158, -0.248448]
faktor w(1 - h_k^2): [0.377977, 0.281248, 0.844446]
dh3/dh1 = 0.237499  dh3/dh0 = 0.089769
```

## `hitung_parameter.py` [dijalankan]

```bash
../../.work/venv/Scripts/python.exe code/hitung_parameter.py
```

```text
RNN (d= 10, h= 20): numel       640  rumus       640
GRU (d= 10, h= 20): numel     1,920  rumus     1,920
LSTM(d= 10, h= 20): numel     2,560  rumus     2,560
RNN (d= 88, h= 64): numel     9,856  rumus     9,856
GRU (d= 88, h= 64): numel    29,568  rumus    29,568
LSTM(d= 88, h= 64): numel    39,424  rumus    39,424
RNN (d=300, h=512): numel   416,768  rumus   416,768
GRU (d=300, h=512): numel 1,250,304  rumus 1,250,304
LSTM(d=300, h=512): numel 1,667,072  rumus 1,667,072
LSTM(10, 20, proj_size=5): numel 1,460  rumus 1,460
RNN (10, 20, num_layers=2, bidirectional): numel 3,760  rumus 3,760
GRU (10, 20, num_layers=2, bidirectional): numel 11,280  rumus 11,280
LSTM(10, 20, num_layers=2, bidirectional): numel 15,040  rumus 15,040
nama dan bentuk LSTM(10, 20, proj_size=5): [('weight_ih_l0', (80, 10)), ('weight_hh_l0', (80, 5)), ('bias_ih_l0', (80,)), ('bias_hh_l0', (80,)), ('weight_hr_l0', (5, 20))]
proj_size = hidden_size -> ValueError: proj_size has to be smaller than hidden_size
NPLM AP News (|V|=17964, n=6, m=100, h=60, direct): 11,904,264 parameter
NPLM lab konteks 3, m= 8, H=64: 8,024 parameter
NPLM lab konteks 6, m= 8, H=64: 9,560 parameter
NPLM lab konteks 6, m=16, H=64: 13,336 parameter
NPLM lab konteks 1, m= 2, H=64: 6,088 parameter
```

## `api_rnn.py` [dijalankan]

```bash
../../.work/venv/Scripts/python.exe code/api_rnn.py
```

```text
== 1. Persamaan LSTM dokumentasi vs nn.LSTM ==
maks |manual - nn.LSTM|: h 2.8e-17, c 2.8e-17

== 2. Satu langkah LSTM skalar (nn.LSTMCell) ==
x = 1, h0 = 0,5, c0 = 0,8 -> c1 = 1.085435, h1 = 0.397603

== 3. GRU PyTorch vs GRU Cho dkk. 2014 ==
maks |rumus dokumentasi - nn.GRU| = 2.8e-17
maks |varian Cho 2014 - nn.GRU| pada h_6 = 0.296

== 4. Bentuk keluaran ==
LSTM(5, 7, num_layers=2, batch_first=True), input (3, 11, 5) -> output (3, 11, 7) h_n (2, 3, 7) c_n (2, 3, 7)
satu arah: output[:, -1] == h_n[-1]? True
dua arah: output (3, 11, 14) h_n (2, 3, 7)
  output[:, -1, 7:] == h_n[1]? False | output[:, 0, 7:] == h_n[1]? True
GRU tanpa batch, input (11, 5) -> output (11, 7) h_n (1, 7)
proj_size=3: output (3, 11, 3) h_n (1, 3, 3) c_n (1, 3, 7)

== 5. dropout dengan num_layers = 1 ==
peringatan: dropout option adds dropout after all but last recurrent layer, so non-zero dropout expects num_layers greater ...

== 6. pad / pack ==
pad_sequence (default, T x B): [[1, 4, 6], [2, 5, 0], [3, 0, 0]]
pad_sequence(batch_first=True, padding_side='left'): [[1, 2, 3], [0, 4, 5], [0, 0, 6]]
enforce_sorted=True, panjang [2, 3] -> RuntimeError: `lengths` array must be sorted in decreasing order when `enf ...
PackedSequence: data [3.0, 1.0, 4.0, 2.0, 5.0] batch_sizes [2, 2, 1] sorted_indices [1, 0]
pad_packed_sequence: lengths [2, 3] | isi posisi padding [0.0, 0.0]
h_n dengan packing == output tanpa packing di token sah terakhir (t=1)? True
h_n tanpa packing == output di posisi padding (t=2)? True

== 7. Inisialisasi dan bias forget ==
h = 64: batas 1/sqrt(h) = 0.125, min -0.1250, maks 0.1250, varians 0.00520 (teori 0.00521)
bias forget efektif (rata-rata) sesudah dipasang: 1.0

== 8. Truncated BPTT tanpa detach ==
segmen 0: backward OK
segmen 1: RuntimeError: Trying to backward through the graph a second time (or directly access...
dengan h.detach(): segmen 0 backward OK
dengan h.detach(): segmen 1 backward OK
```

## `jacobian_norma.py` [dijalankan]

```bash
../../.work/venv/Scripts/python.exe code/jacobian_norma.py
```

```text
W0[0,:2] = [-1.3607075 -1.3639989], sigma_max(W0) = 7.1757082, Q[0,:2] = [-0.5764975 -0.2503893]
RNN s=0.9 tanh        |h| rata2 0.5933  d1: 0.898323  d2: 0.526084  d5: 0.0529929  d10: 0.0030008  d30: 5.99303e-08  d60: 7.88931e-15
RNN s=1.0 tanh        |h| rata2 0.6037  d1: 0.999951  d2: 0.612194  d5: 0.0818691  d10: 0.00693821  d30: 8.0681e-07  d60: 5.49157e-13
RNN s=1.5 tanh        |h| rata2 0.6659  d1: 1.49851  d2: 1.63378  d5: 0.862772  d10: 0.459021  d30: 0.0180494  d60: 9.90424e-05
RNN s=1.1 linear      |h| rata2 65.2463  d1: 1.1  d2: 1.21  d5: 1.61051  d10: 2.59374  d30: 17.4494  d60: 304.482
RNN s=1.5 tanh x0.1   |h| rata2 0.5025  d1: 1.49982  d2: 2.07381  d5: 3.66625  d10: 4.93643  d30: 8.79306  d60: 567.995
cek autograd RNN s=0.9 jarak 10: 0.0030008 (manual 0.0030008)
LSTM W_ih[0,0] = -0.5403275, W_hh[0,0] = -0.3621317
LSTM b_f=0: f rata2 0.507  ||dc_T/dc_t||: d1: 0.972286  d10: 0.00972354  d30: 7.2167e-06  d60: 1.36162e-10   max prod f: d10: 0.0009142  d60: 3.133e-19
LSTM b_f=3: f rata2 0.934  ||dc_T/dc_t||: d1: 0.998376  d10: 0.980698  d30: 1.05016  d60: 1.08121   max prod f: d10: 0.6839  d60: 0.07319
LSTM b_f=5: f rata2 0.989  ||dc_T/dc_t||: d1: 0.999797  d10: 1.68164  d30: 3.32609  d60: 12.2861   max prod f: d10: 0.9426  d60: 0.7324
```

## `gru_paritas.py` [dijalankan]

```bash
../../.work/venv/Scripts/python.exe code/gru_paritas.py
```

```text
W_ih[0, 0..1] = [-0.099219038, 0.036139893]  b_o[47] = -0.036356393
loss: 3.85803521144
grad_norm: 0.360624627061
dWhh_00: -1.15735520335e-05
dWih_0_x0: -1.57117060663e-05
dbo_0: -0.105116477239
loss_sesudah_1_adam: 3.74854197666
bpc_val2049_sesudah_1_adam: 5.48241724256
```

## `lstm_gate_inspect.py` [dijalankan]

```bash
../../.work/venv/Scripts/python.exe code/lstm_gate_inspect.py
```

```text
Jejak 'AxByB]' ([unit m, unit s]):
A i [0.99966, 0.99966] f [0.99995, 0.00034] g [0.99991, 1.0] o [0.00034, 0.99966] c [0.99957, 0.99966] h [0.00026, 0.7612]
x i [0.00034, 0.99966] f [0.99995, 0.00034] g [0.0, 1.0] o [0.00034, 0.99966] c [0.99953, 1.0] h [0.00026, 0.76134]
B i [0.00034, 0.99966] f [0.99995, 0.00034] g [-0.99991, 1.0] o [0.00034, 0.99966] c [0.99914, 1.0] h [0.00026, 0.76134]
y i [0.00034, 0.99966] f [0.99995, 0.00034] g [0.0, 1.0] o [0.00034, 0.99966] c [0.9991, 1.0] h [0.00026, 0.76134]
B i [0.00034, 0.99966] f [0.99995, 0.00034] g [-0.99991, 1.0] o [0.00034, 0.99966] c [0.99871, 1.0] h [0.00026, 0.76134]
] i [0.00034, 0.99966] f [0.99995, 0.00034] g [0.0, 1.0] o [0.99966, 0.99966] c [0.99867, 1.0] h [0.76078, 0.76134]
jejak manual vs nn.LSTM (float32): selisih maks 0.0e+00
jejak manual vs nn.LSTM (float64): selisih maks 0.0e+00
BAAA]  -> h_m = -0.76066 -> B
A]     -> h_m = +0.76114 -> A
B]     -> h_m = -0.76114 -> B
x]     -> h_m = +0.00000 -> tidak tahu
uji acak: 6020 sekuens (pengecoh 0..300), salah 0, |h_m| minimum 0.7509
A + 1000 x B -> h_m = +0.55333 -> A
A + 2000 x B -> h_m = +0.25797 -> A
A + 2735 x B -> h_m = +0.01007 -> A
A + 2736 x B -> h_m = +0.00973 -> tidak tahu
A + 2764 x B -> h_m = +0.00023 -> tidak tahu
A + 2765 x B -> h_m = -0.00011 -> tidak tahu
A + 2794 x B -> h_m = -0.00994 -> tidak tahu
A + 2795 x B -> h_m = -0.01028 -> B
waktu 10.4 s
```

## `nplm.py` [smoke]

```bash
../../.work/venv/Scripts/python.exe code/nplm.py --smoke
```

```text
NPLM konteks 3, m = 8, H = 64: 8,024 parameter
loss uji awal 4.4765 (ln 88 = 4.4773), PPL 87.922
langkah   100: PPL uji 4.262
langkah   200: PPL uji 3.850
langkah   300: PPL uji 3.798
lantai eksak Bahasa Mini v1: 2.921
smoke OK
waktu 3.9 s
```

## `char_rnn.py` [smoke]

```bash
../../.work/venv/Scripts/python.exe code/char_rnn.py --smoke
```

```text
109,916 karakter, V = 48, latih 98,924, validasi 10,992
langkah    0: validasi 5.600 bit/karakter | 'pasal  m9zql,“j9kh1o”-y:5ek xw41mlhx95m98lhty-0:d .lfs7 “//68pi9)8vwrq3qn0ha7pn9'
loss latih awal 3.8806 (ln 48 = 3.8712)
langkah  100: validasi 3.205 bit/karakter | 'pasal perama yankarsia kent duk mehak mertanyanga di pertana penguptan pengayan '
langkah  200: validasi 2.750 bit/karakter | 'pasal perbelurunkaronan tek dutum hakntaran yanga di pasta dalipan cipta penyang'
parameter 16,464
smoke OK
waktu 5.5 s
```

## Tidak dijalankan

```bash
# [tidak dijalankan: training melebihi batas smoke test kebijakan kursus]
../../.work/venv/Scripts/python.exe code/nplm.py --ctx 6 --m 8 --steps 1500
../../.work/venv/Scripts/python.exe code/char_rnn.py --steps 1000
```

Angka acuan untuk dua run itu (PyTorch, riset R08, 24 Des 2026): NPLM konteks 6, m = 8, 1.500 langkah → perplexity uji 3,182 (posisi berkonteks baru 1,576 vs KN orde 7 1,965); char-RNN GRU 48 unit, 1.000 langkah → 1,787 bit/karakter validasi.
