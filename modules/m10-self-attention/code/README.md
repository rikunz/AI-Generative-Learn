# M10 · Kode pendamping — Self-Attention & Multi-Head Attention

Semua skrip dijalankan dari folder `modules/m10-self-attention/` dengan venv kursus (Python 3.12, torch 2.16.0+cpu, transformers 5.27.1, bertviz 1.4.1). Di Windows:

```bat
cd "d:\Thoriq\Courses\AI Generative\modules\m10-self-attention"
set PYTHONIOENCODING=utf-8
set HF_HUB_OFFLINE=1
..\..\.work\venv\Scripts\python.exe code\<skrip>.py
```

`HF_HUB_OFFLINE=1` membuat transformers membaca GPT-2 dari cache `.work/cache/hf` (revisi `607a30d783dfa663caf39e06633721c8d4cfcd7e`, diunduh riset M10 24 Des 2026) tanpa menghubungi huggingface.co. Keluaran di bawah adalah keluaran nyata dari mesin pembuat kursus, 25 Des 2026 (satu mesin, beban paralel; waktu bisa berbeda).

| Berkas | Tingkat | Isi | Waktu |
|---|---|---|---|
| `attention_dari_nol.py` | `[dijalankan]` | loop, matriks, SDPA identik; contoh "budi makan nasi"; baris ter-mask penuh; `is_causal` untuk L ≠ S; ekuivarian permutasi; varians q·k | ±1 s |
| `multihead.py` | `[dijalankan]` | `MyMHA` = `nn.MultiheadAttention`; parameter 4d² + 4d; jebakan mask dan `is_causal`; bobot rancangan tangan Lab 10.4 | ±1 s |
| `ekstrak_attention_gpt2.py` | `[dijalankan]` | inferensi CPU GPT-2 small → aset `assets/models/gpt2-attn.js`; vektor uji; skor pola head; kontribusi langsung IOI | ±7 s |
| `jebakan_peta_attention.py` | `[dijalankan]` | peta attention kosong di transformers v5 dan tiga jalan keluarnya; BertViz butuh internet | ±5–9 s |
| `belajar_attention.py` | `[smoke]` | satu head belajar mencari (acuan Lab 10.7), gradien manual dicek terhadap autograd | ±3 s |
| `uji_attention.py` | `[smoke]` | uji `project/llm_mini/attention.py` (`CausalSelfAttention`) | ±2 s |

Tidak ada training sungguhan di sini (CURRICULUM §5). `belajar_attention.py` dan uji mainan di `uji_attention.py` melatih model berukuran ratusan sampai beberapa ribu parameter selama beberapa detik, sebatas uji smoke.

## attention_dari_nol.py

```text
== 1. Contoh 'budi makan nasi' (d = 4)
skor QK^T        : [[1., 0., 2.], [0., 2., 0.], [1., 1., 1.]]
skor / sqrt(4)   : [[0.50, 0.00, 1.00], [0.00, 1.00, 0.00], [0.50, 0.50, 0.50]]
causal=False:
  bobot A   : [[0.3072, 0.1863, 0.5065],
               [0.2119, 0.5761, 0.2119],
               [0.3333, 0.3333, 0.3333]]
  keluaran O: [[0.6144, 0.3726, 1.0130, 1.0000],
               [0.4239, 1.1522, 0.4239, 1.0000],
               [0.6667, 0.6667, 0.6667, 1.0000]]
  selisih dengan F.scaled_dot_product_attention: 0.0e+00
causal=True:
  bobot A   : [[1.0000, 0.0000, 0.0000],
               [0.2689, 0.7311, 0.0000],
               [0.3333, 0.3333, 0.3333]]
  keluaran O: [[2.0000, 0.0000, 0.0000, 1.0000],
               [0.5379, 1.4621, 0.0000, 1.0000],
               [0.6667, 0.6667, 0.6667, 1.0000]]
  selisih dengan F.scaled_dot_product_attention: 0.0e+00
== 2. Kesetaraan loop / matriks / SDPA (T = 5, d = 8, seed 0)
  torch.float32  causal=False  |loop - matriks| = 1.19e-07   |matriks - SDPA| = 2.38e-07
  torch.float32  causal=True   |loop - matriks| = 1.19e-07   |matriks - SDPA| = 2.38e-07
  torch.float64  causal=False  |loop - matriks| = 2.78e-16   |matriks - SDPA| = 2.22e-16
  torch.float64  causal=True   |loop - matriks| = 2.22e-16   |matriks - SDPA| = 2.22e-16
== 3. Baris yang ter-mask penuh (semua key dilarang)
  softmax manual, baris 0      : [nan, nan, nan]
  SDPA keluaran, baris 0       : [0.0, 0.0, 0.0, 0.0]
  SDPA gradien q untuk baris 0 : [0.0, 0.0, 0.0, 0.0]
  attn_mask + is_causal        : RuntimeError: _scaled_dot_product_attention: Explicit attn_mask should not be set when is_causal=True
== 4. is_causal untuk L = 2 query, S = 5 key (V = identitas → keluaran = bobot)
  is_causal=True (rata kiri atas)  : [[1.0000, 0.0000, 0.0000, 0.0000, 0.0000],
                                       [0.5000, 0.5000, 0.0000, 0.0000, 0.0000]]
  causal_lower_right(2, 5)         : [[0.2500, 0.2500, 0.2500, 0.2500, 0.0000],
                                       [0.2000, 0.2000, 0.2000, 0.2000, 0.2000]]
== 5. Ekuivarian permutasi (T = 5, d = 8, perm [2, 0, 4, 1, 3], float64)
  causal=False  max |SA(PX) - P SA(X)| = 8.88e-16
  causal=True   max |SA(PX) - P SA(X)| = 5.62e+00
== 6. Varians q·k, komponen bebas N(0, 1), 20.000 pasangan (numpy default_rng(0))
  d_k =    4: Var(q·k) =     4.00 (teori    4); sd =   2.00; Var(q·k / sqrt(d_k)) = 1.0010
  d_k =   64: Var(q·k) =    64.49 (teori   64); sd =   8.03; Var(q·k / sqrt(d_k)) = 1.0077
  d_k = 1024: Var(q·k) =  1023.46 (teori 1024); sd =  31.99; Var(q·k / sqrt(d_k)) = 0.9995
selesai 1.06 s
```

Halaman M10 (bagian Implementasi) menampilkan cuplikan bagian 2 sebagai blok kode mandiri dengan format cetak sedikit berbeda; angkanya sama.

## multihead.py

```text
== 1. MyMHA vs nn.MultiheadAttention (d = 16, h = 4, B = 2, T = 5)
  tanpa mask : selisih maks = 5.96e-08
  kausal     : selisih maks = 7.45e-08; bobot per head (2, 4, 5, 5)
  mask float (-inf) vs mask boolean: selisih = 5.96e-08
  need_weights=False: bobot = None, selisih keluaran = 0.00e+00
== 2. Parameter nn.MultiheadAttention(d, h) = 4d² + 4d
  d =   16, h =  1, d_head =   16:     1,088 parameter   (4d²+4d = 1,088)
  d =   16, h =  4, d_head =    4:     1,088 parameter   (4d²+4d = 1,088)
  d =   16, h = 16, d_head =    1:     1,088 parameter   (4d²+4d = 1,088)
  d =  512, h =  8, d_head =   64: 1,050,624 parameter   (4d²+4d = 1,050,624)
  d =  768, h =  1, d_head =  768: 2,362,368 parameter   (4d²+4d = 2,362,368)
  d =  768, h = 12, d_head =   64: 2,362,368 parameter   (4d²+4d = 2,362,368)
  d = 1024, h = 16, d_head =   64: 4,198,400 parameter   (4d²+4d = 4,198,400)
== 3. Jebakan mask
  (a) eval + no_grad, is_causal=True tanpa attn_mask: selisih vs tanpa mask = 0.00e+00; vs kausal sungguhan = 0.68  → diabaikan diam-diam
  (b) training: RuntimeError: Need attn_mask if specifying the is_causal hint
  (c) mask gaya SDPA dioper ke MHA, baris 0 (rata-rata head): [0.0, 0.374, 0.215, 0.182, 0.229]
      baris terakhir: [nan, nan, nan, nan, nan] (ter-mask penuh)
  (d) key_padding_mask penuh True: eval+no_grad → NaN? True; training need_weights=True → NaN? True; training need_weights=False → NaN? False
== 4. Bobot rancangan tangan Lab 10.4 disalin ke nn.MultiheadAttention(10, 2, bias=False)
  parameter = 400 (= 4d² = 400)
  ABCABD head 1, baris 3, skor/√5: [0.0, 0.0, 7.1554, 0.0]
  ABCABD head 1, baris 3, bobot  : [0.0008, 0.0008, 0.9977, 0.0008, 0.0, 0.0]
  ABCABD head 2, baris 3, skor mentah: [48.0, -8.0, -16.0, 24.0] /√5: [21.4663, -3.5777, -7.1554, 10.7331]
  ABCABD head 2, baris 3, bobot  : [1.0, 0.0, 0.0, 0.0, 0.0, 0.0]
  ABCABD head 2, baris 5, bobot  : [0.0272, 0.0008, 0.0, 0.0, 0.0, 0.9721]
  ABCABD keluaran head 1 (token sebelumnya, dimensi 0–3) baris 5: [0.002, 0.997, 0.001, 0.001]
  ABCABD keluaran head 2 (posisi salinan, dimensi 5–9) baris 4: [0.0, 1.0, 0.0, 0.0, 0.0]
  AABB head 2, baris 1: [0.9728, 0.0272, 0.0, 0.0] baris 3: [0.0, 0.0, 0.9728, 0.0272]
  DCBAD head 2, baris 4: [1.0, 0.0, 0.0, 0.0, 0.0]
selesai 0.69 s
```

Angka bagian 1 dan 3(c) berbeda dari catatan riset R10 (1,5·10⁻⁷ dan [0; 0,330; 0,230; 0,271; 0,169]) karena bobot acak dibuat dengan urutan RNG yang berbeda; sifat yang diuji sama.

## ekstrak_attention_gpt2.py

Menulis `assets/models/gpt2-attn.js` (opsi `--check` hanya mencetak verifikasi). Baris progress bar transformers dihapus dari keluaran di bawah.

```text
model dimuat 4.7 s; parameter 124,439,808; attn_implementation=eager
default sdpa: len(out.attentions) = 0
  koreferensi       T=14  byte= 15120  galat_maks=0.00196
  ioi               T=15  byte= 17280  galat_maks=0.00196
  induksi           T=16  byte= 19584  galat_maks=0.00196
  nama-berulang     T=14  byte= 15120  galat_maks=0.00196
  hari              T=10  byte=  7920  galat_maks=0.00196
  angka             T=16  byte= 19584  galat_maks=0.00196
  kesesuaian        T=13  byte= 13104  galat_maks=0.00196
  kutip             T=16  byte= 19584  galat_maks=0.00196
  kode              T=16  byte= 19584  galat_maks=0.00196
  daftar            T=15  byte= 17280  galat_maks=0.00196
  bahasa-mini       T=19  byte= 27360  galat_maks=0.00196
  indonesia         T=19  byte= 27360  galat_maks=0.00196
  ibukota           T=14  byte= 15120  galat_maks=0.00196
  fakta             T=11  byte=  9504  galat_maks=0.00196
  panjang           T=16  byte= 19584  galat_maks=0.00196
  pengulangan-acak  T=14  byte= 15120  galat_maks=0.00196
16 kalimat 0.8 s; total uint8 = 278,208 byte; galat dekuantisasi maks = 0.00196 (1/510 = 0.00196)
  uji panjang           4.11 i= 9: cocok 
  uji induksi            5.5 i=12: cocok 
  uji induksi            6.9 i=12: cocok 
  uji nama-berulang      3.0 i=10: cocok 
  uji ioi                9.9 i=14: cocok 
  uji ioi               10.7 i=14: cocok 
  uji ioi                8.6 i=14: cocok 
  uji pengulangan-acak   5.5 i=10: cocok 
  uji fakta              5.7 i= 6: cocok 
vektor uji: 9/9 identik dengan sidecar R10
head 4.3, ' it' → ' animal': tired 0.9221 | wide 0.9221 | selisih maks baris ' it' semua head = 0.0e+00
  prev      teratas: 4.11=0.983, 3.7=0.540, 6.8=0.504, 2.2=0.485
  induction teratas: 5.5=0.917, 6.9=0.887, 7.10=0.877, 5.1=0.872
  duplicate teratas: 3.0=0.637, 0.5=0.612, 0.1=0.382, 1.11=0.218
  first     teratas: 5.7=0.934, 8.4=0.889, 7.8=0.877, 6.1=0.868
  diag      teratas: 0.3=0.974, 0.4=0.833, 0.1=0.796, 1.11=0.776
skor head 0.8 s
IOI: logit(Mary) − logit(John) = 3.362; P(Mary) = 0.677; P(John) = 0.0235
  DLA   9.9 = +2.125  (R10: +2.125)
  DLA   9.6 = +2.105  (R10: +2.105)
  DLA  10.0 = +0.838  (R10: +0.838)
  DLA  10.7 = -2.248  (R10: -2.248)
  DLA 11.10 = -0.803  (R10: -0.803)
tulis D:\Thoriq\Courses\AI Generative\assets\models\gpt2-attn.js : 381,086 byte; SHA-256 JSON dc89e622b0b779647bb93a2553d14ac00ae12a72d564ad2d08f525d80545d79a
total waktu 7.2 s
```

## jebakan_peta_attention.py

Dijalankan dengan `PYTHONUNBUFFERED=1` agar urutan baris log sesuai kejadian. Baris log `[transformers] … ['output_attentions']` muncul saat `from_pretrained(..., output_attentions=True)` (langkah 2b), bukan saat forward model `sdpa` (langkah 1, yang diam saja).

```text
1. default: attn_implementation = 'sdpa', len(attentions) = 0
2a. sesudah set_attn_implementation('eager'): len(attentions) = 12
[transformers] The following generation flags are not valid and may be ignored: ['output_attentions']. Set `TRANSFORMERS_VERBOSITY=info` for more details.
2b. from_pretrained(output_attentions=True): attn_implementation = 'eager'
2c. attn_implementation='eager': 12 tensor, shape (1, 12, 15, 15); head 9.9, ' to' → ' Mary' = 0.665
3. head_view dengan tuple kosong → RuntimeError: stack expects a non-empty TensorList
4. head_view eager: 915,375 karakter HTML; pustaka dari internet:
    https://cdnjs.cloudflare.com/ajax/libs/d3/5.7.0/d3.min
    https://cdnjs.cloudflare.com/ajax/libs/jquery/2.0.0/jquery.min
    https://cdnjs.cloudflare.com/ajax/libs/require.js/2.3.6/require.min.js
selesai 8.5 s
```

## belajar_attention.py

```text
paritas data Rng(8), contoh pertama A: kunci [1, 5, 3, 6, 2, 4], label [3, 0, 2, 0, 2, 0], m = 3 (target label 0)
paritas init Rng(7): W_Q[0][0..2] = [0.827811896, 0.339594336, -0.020415407]
== Tugas A: 492 parameter, 400 langkah, Adam lr 0,05, batch 32
   selisih gradien manual vs autograd: 3.5e-17
   langkah   1: loss 1.4188  probe benar 0/4  bobot probe 0 = [0.139, 0.145, 0.155, 0.121, 0.165, 0.14, 0.135]
   langkah  20: loss 1.1845  probe benar 0/4  bobot probe 0 = [0.116, 0.183, 0.12, 0.155, 0.172, 0.108, 0.146]
   langkah  50: loss 0.0101  probe benar 4/4  bobot probe 0 = [0.003, 0.798, 0.019, 0.018, 0.095, 0.006, 0.061]
   langkah 100: loss 0.0000  probe benar 4/4  bobot probe 0 = [0.001, 0.894, 0.009, 0.007, 0.043, 0.001, 0.046]
   langkah 400: loss 0.0000  probe benar 4/4  bobot probe 0 = [0.001, 0.901, 0.008, 0.006, 0.037, 0.001, 0.046]
   probe 0: posisi target m = 1
   evaluasi 1.000 contoh: loss 0.0000, akurasi 1.000, bobot rata-rata ke posisi cocok 0.9365, ke dirinya 0.0181
== Tugas B: 414 parameter, 300 langkah, Adam lr 0,05, batch 32
   selisih gradien manual vs autograd: 4.2e-17
   langkah   1: loss 1.8073  probe benar 1/4  bobot probe 0 = [0.17, 0.132, 0.124, 0.127, 0.112, 0.167, 0.166]
   langkah  20: loss 1.7615  probe benar 1/4  bobot probe 0 = [0.208, 0.119, 0.107, 0.101, 0.241, 0.133, 0.091]
   langkah  50: loss 1.7272  probe benar 0/4  bobot probe 0 = [0.113, 0.052, 0.075, 0.048, 0.597, 0.072, 0.044]
   langkah 100: loss 0.3701  probe benar 4/4  bobot probe 0 = [0.219, 0.022, 0.2, 0.178, 0.193, 0.178, 0.01]
   langkah 300: loss 0.0017  probe benar 4/4  bobot probe 0 = [0.199, 0.003, 0.195, 0.202, 0.199, 0.201, 0.001]
   probe 0: posisi target m = 1
   evaluasi 1.000 contoh: loss 0.0017, akurasi 1.000, bobot rata-rata ke posisi cocok 0.0025, ke dirinya 0.0027
selesai 2.70 s
```

Lab 10.7 menjalankan rumus gradien yang sama di JavaScript. `VAI.m10.selftest()` memeriksa paritasnya: loss langkah 1 (1,4188 / 1,8073), loss langkah 50 tugas A (0,0101), dan hasil evaluasi (0,9365 / 0,0025).

## uji_attention.py

Bisa juga dijalankan dengan `..\..\.work\venv\Scripts\python.exe -m pytest -q code\uji_attention.py` (7 passed; pytest memberi peringatan karena fungsi uji mengembalikan teks ringkasan untuk mode skrip).

```text
LOLOS  test_shape_dan_parameter   y (2, 10, 64), att (2, 4, 10, 10), parameter MHA 16,640 (= 4C²+4C), GQA h_kv=2 12,480
LOLOS  test_cepat_sama_eksplisit  selisih jalur SDPA vs eksplisit = 1.2e-07
LOLOS  test_kausal                posisi 0–8 berubah 0.0; posisi 9 berubah 0.154
LOLOS  test_kv_cache              token demi token 3.0e-07; prefill 6 + 4 (eksplisit) 1.0e-07; (SDPA) 4.5e-08; att (2, 4, 4, 10)
LOLOS  test_gqa                   n_kv_head = 1: SDPA enable_gqa vs repeat_interleave = 6.0e-08
LOLOS  test_rope                  SDPA vs eksplisit 8.9e-08; bobot tak berubah bila semua posisi digeser +5: 4.5e-08
LOLOS  test_training_mainan       loss awal 2.092 (ln 8 = 2.079) → langkah 10 0.704 → langkah 25 0.000 → langkah 200 0.0000
7/7 lolos, 0 dilewati, 0 gagal, 2.3 s
```

`test_rope` memakai `project/llm_mini/rope.py` milik M11. Bila berkas itu masih stub, uji ini dilaporkan "LEWAT", bukan gagal.
