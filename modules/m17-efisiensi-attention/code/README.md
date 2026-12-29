# M17 · Kode pendamping — Efisiensi Attention

Semua skrip dijalankan dari folder modul `modules/m17-efisiensi-attention/` dengan Python venv kursus
(`..\..\.work\venv\Scripts\python.exe`, Python 3.12, torch 2.16.0+cpu, transformers 5.27.1, numpy 2.5.5).
Tidak ada training. Keluaran di bawah adalah keluaran nyata pada mesin pembuat kursus (i7-12700H, CPU, 4 thread),
25 Desember 2026. Waktu CPU bergantung beban mesin (satu mesin, beban paralel).

| Berkas | Tingkat verifikasi | Isi | Waktu |
|---|---|---|---|
| `kv_cache_hitung.py` | [dijalankan] | rumus KV cache vs ukuran tensor `DynamicCache`/`StaticCache` nyata (model mini acak), cache berjendela, cache MLA, tabel model nyata | ±19 s (termasuk impor) |
| `mla_lowrank.py` | [dijalankan] | SVD K pra/pasca-RoPE dan V stories260K; galat keluaran attention per rank | ±8 s |
| `flash_blok.py` | [dijalankan] | softmax daring dua blok; FlashAttention per blok (numpy) = attention naif; backend SDPA di CPU | ±5 s |
| `uji_attention_variants.py` | [smoke] uji forward, tanpa training | uji kesetaraan `project/llm_mini/attention_variants.py` | < 1 s (setelah impor torch) |

Catatan: pesan `[antrean] menunggu slot torch…` dari venv kursus bukan error; impor torch menunggu slot bila proses
lain sedang berjalan. Skrip membaca bobot stories260K dari aset kursus `assets/models/stories260k.js` (berkas `.bin` asli,
base64, tanpa perubahan), jadi tidak perlu unduhan.

## kv_cache_hitung.py

```bash
..\..\.work\venv\Scripts\python.exe code\kv_cache_hitung.py
```

```text
== 1. Llama mini: d 64, L 5, 8 query head, d_head 8, T = 100 ==
n_kv | shape layers[0].keys | byte terukur | rumus 2*L*n_kv*d_h*T*b
   8 | (1, 8, 100, 8)       |      256,000 |      256,000  (float32)
   4 | (1, 4, 100, 8)       |      128,000 |      128,000  (float32)
   1 | (1, 1, 100, 8)       |       32,000 |       32,000  (float32)
   4 | (1, 4, 100, 8)       |       64,000 |       64,000  (bfloat16)

== 2. StaticCache: memori dipesan penuh untuk max_cache_len ==
StaticCache(max_cache_len=512), T = 100, bf16: 327,680 byte; layer 0 StaticLayer keys (1, 4, 512, 8); get_seq_length() = 100
  rumus untuk 512 token: 2*5*4*8*512*2 = 327,680 byte; untuk 100 token saja: 64,000 byte

== 3. Layer berjendela: Mistral mini, sliding_window 16, 2 KV head, d_head 8 ==
DynamicCache(config=cfg): DynamicSlidingWindowLayer keys (1, 2, 15, 8)  total 7,680 byte   (menyimpan W-1 = 15 token)
DynamicCache()          : DynamicLayer keys (1, 2, 100, 8)  total 51,200 byte   (menyimpan semua 100 token)
logit sama? max|selisih| = 0.00e+00  (mask jendela tetap dipakai)

== 4. MLA: DeepSeek-V3 mini (kv_lora_rank 16, qk_rope_head_dim 8, 4 head, d_nope 16, d_v 16) ==
layer 0: DynamicLayer 'keys' (1, 1, 100, 16) (laten) 'values' (1, 1, 100, 8) (kunci RoPE bersama)
elemen per token per layer: 24 = kv_lora_rank + qk_rope_head_dim = 24
MHA berdimensi sama: 4 head x (K 16+8 + V 16) = 160 elemen per token per layer

== 5. Rumus untuk model nyata (config.json resmi, 24 Des 2026) ==
T = 131,072 token, cache bf16, batch 1
model               B/token  cache GiB  bobot bf16 GiB   T* (impas)  catatan
stories260K             640      0.078            0.00          813  melewati konteks resmi
GPT-2 small          36,864      4.500            0.23        6,751  melewati konteks resmi
Llama 2 7B          524,288     64.000           12.55       25,705  melewati konteks resmi
Llama 3.1 8B        131,072     16.000           14.96      122,532  
Qwen3-8B            147,456     18.000           15.26      111,094  melewati konteks resmi
Mistral 7B v0.1     131,072      0.500             nan            -  melewati konteks resmi
Mistral 7B v0.3     131,072     16.000           13.50      110,596  melewati konteks resmi
SmolLM2-135M         23,040      2.812            0.25       11,677  melewati konteks resmi
Gemma 3 27B         507,904     10.406             nan            -  
Gemma 4 31B         901,120     10.781           58.25      753,263  
Gemma 4 E2B          18,432      0.756             nan            -  
gpt-oss-20b          49,152      3.003           38.96    1,701,919  
DeepSeek-V3          70,272      8.578         1249.83   19,097,222  
```

Satu preset dengan panjang konteks lain (dipakai Latihan 17.1):

```bash
..\..\.work\venv\Scripts\python.exe code\kv_cache_hitung.py --model smollm2-135m --T 8192
```

```text
== 5. Rumus untuk model nyata (config.json resmi, 24 Des 2026) ==
T = 8,192 token, cache bf16, batch 1
model               B/token  cache GiB  bobot bf16 GiB   T* (impas)  catatan
SmolLM2-135M         23,040      0.176            0.25       11,677  
```

Kolom `B/token` menghitung semua layer seolah global (token baru masuk ke semua layer); kolom `cache GiB` memakai
min(T, W) untuk layer berjendela. `T* (impas)` = panjang konteks saat cache = bobot bf16, dengan jendela dihitung
(interpolasi linear di antara dua bilangan bulat). Untuk model berjendela titik impas jauh lebih besar daripada
bila semua layer global (gpt-oss-20b: 1.701.919 vs 851.024 token). Mistral 7B v0.1 dan model tanpa angka bobot
di riset ditulis `-`.

## mla_lowrank.py

```bash
..\..\.work\venv\Scripts\python.exe code\mla_lowrank.py
```

```text
header (dim, hidden, L, H, KV, V, T): (64, 172, 5, 8, 4, 512, 512) | parameter: 260032
kewarasan: logit maks 17.7994 di token 432, p = 0.9688  (acuan 17,7994 / 432 / 0,9688)
token greedy: 256 | 12 id awal: [1, 403, 407, 261, 378, 432, 383, 286, 261, 376, 298, 315]

rank untuk 90% / 99% energi (dari 32 kolom; [K|V] dari 64; acak = Gauss 256 x 64, numpy default_rng(0))
layer | K pra-RoPE | K pasca-RoPE |    V    | [K pra|V] | acak
  0   |   1 / 7    |    4 / 16    | 16 / 27 |   1 / 8   | 49 / 62
  1   |   1 / 6    |    4 / 13    | 19 / 29 |   1 / 8   | 49 / 62
  2   |   1 / 9    |    4 / 17    | 17 / 27 |  1 / 13   | 49 / 62
  3   |   1 / 6    |    4 / 13    | 17 / 28 |  1 / 10   | 49 / 62
  4   |   1 / 10   |    4 / 18    | 19 / 29 |  2 / 24   | 49 / 62

galat relatif keluaran attention ||O_r - O|| / ||O|| per rank r = [2, 4, 8, 16, 24, 32]
  K pra-RoPE         layer 0: 0.4808  0.3132  0.2280  0.1258  0.0770  0.0000
  K pra-RoPE         layer 2: 0.6171  0.5191  0.5154  0.1872  0.1283  0.0000
  K pra-RoPE         layer 4: 0.6308  0.4485  0.3383  0.1964  0.1259  0.0000
  K pasca-RoPE       layer 0: 1.0555  1.0513  0.7810  0.6350  0.5597  0.0000
  K pasca-RoPE       layer 2: 0.9612  0.9110  0.8645  0.7771  0.5814  0.0000
  K pasca-RoPE       layer 4: 0.8930  0.7960  0.7411  0.5502  0.4113  0.0000
  V                  layer 0: 0.8585  0.7413  0.5457  0.2810  0.1229  0.0000
  V                  layer 2: 0.8766  0.7887  0.6111  0.3427  0.1371  0.0000
  V                  layer 4: 0.8895  0.7734  0.6215  0.3755  0.2010  0.0000
  K pra + V terpisah layer 0: 0.8978  0.7658  0.5787  0.3074  0.1467  0.0000
  K pra + V terpisah layer 2: 0.9172  0.8523  0.7587  0.3903  0.1898  0.0000
  K pra + V terpisah layer 4: 0.9287  0.8170  0.6749  0.4185  0.2351  0.0000
  [K pra|V] gabung (r = 2, 4, 8, 16, 32, 64):
    layer 0: 0.8986  0.7835  0.6604  0.4994  0.2055  0.0000
    layer 1: 0.9456  0.8972  0.8269  0.6457  0.3131  0.0000
    layer 2: 0.9303  0.8936  0.8065  0.5422  0.2391  0.0000
    layer 3: 0.9278  0.8666  0.7498  0.4983  0.1988  0.0000
    layer 4: 0.8950  0.8554  0.7649  0.5484  0.2616  0.0000

memori: rank r menyimpan r angka per token per layer; K dan V penuh = 2 x 4 x 8 = 64 angka
```

Semua angka identik dengan sidecar `research/data/R17-efisiensi-attention.json` (`kv_lowrank_260k`). Lab
`lab-mla` menghitung ulang angka yang sama di browser (float32 dari `LM`, toleransi ±0,01; selftest).

## flash_blok.py

```bash
..\..\.work\venv\Scripts\python.exe code\flash_blok.py
```

```text
== 1. Softmax daring, satu baris, dua blok ==
blok [1.0, 3.0]: m = 3, alpha = 0.000000, e^(s-m) = [0.135335, 1.0], l = 1.135335, o = [0.135335, 1.0]
blok [2.0, 5.0]: m = 5, alpha = 0.135335, e^(s-m) = [0.049787, 1.0], l = 1.203438, o = [2.068103, 0.185122]
keluaran daring o / l   : [1.718495, 0.153828]
softmax penuh           : [0.015219, 0.112457, 0.041371, 0.830953] -> p @ V = [1.718495, 0.153828]

== 2. Flash per blok vs naif (Q, K, V dari Rng(seed)) ==
seed 1, T 8, d 4, Br 4, Bc 4, causal False: Q[0][0] = 0.965974
   O baris 0     = [-0.056908, 0.024144, 0.452111, 0.766074]
   O baris akhir = [-0.004993, -0.06243, 0.098731, 0.195265]
   max|naif - flash| float64 = 1.11e-16, float32 = 9.28e-08; memori kerja naif 64 sel vs flash 24; blok dihitung 4, dilewati 0
seed 1, T 8, d 4, Br 2, Bc 2, causal False: Q[0][0] = 0.965974
   O baris 0     = [-0.056908, 0.024144, 0.452111, 0.766074]
   O baris akhir = [-0.004993, -0.06243, 0.098731, 0.195265]
   max|naif - flash| float64 = 1.11e-16, float32 = 8.35e-08; memori kerja naif 64 sel vs flash 8; blok dihitung 16, dilewati 0
seed 7, T 8, d 4, Br 3, Bc 3, causal True: Q[0][0] = 2.759373
   O baris 0     = [0.805431, -0.443594, -2.034825, -0.387224]
   O baris akhir = [1.139225, -0.21971, -0.346876, -0.216217]
   max|naif - flash| float64 = 2.22e-16, float32 = 1.38e-07; memori kerja naif 64 sel vs flash 15; blok dihitung 6, dilewati 3
seed 42, T 12, d 4, Br 4, Bc 4, causal True: Q[0][0] = -0.956162
   O baris 0     = [0.573507, -0.390939, -2.150402, 0.335166]
   O baris akhir = [0.282537, -0.327448, -0.019211, 0.271082]
   max|naif - flash| float64 = 2.22e-16, float32 = 1.94e-07; memori kerja naif 144 sel vs flash 24; blok dihitung 6, dilewati 3
seed 42, T 12, d 4, Br 12, Bc 12, causal True: Q[0][0] = -0.956162
   O baris 0     = [0.573507, -0.390939, -2.150402, 0.335166]
   O baris akhir = [0.282537, -0.327448, -0.019211, 0.271082]
   max|naif - flash| float64 = 2.22e-16, float32 = 1.84e-07; memori kerja naif 144 sel vs flash 168; blok dihitung 1, dilewati 0
seed 2026, T 16, d 8, Br 4, Bc 8, causal False: Q[0][0] = -0.450678
   O baris 0     = [0.05309, -0.162817, -0.255312, 0.265085, -0.168188, -0.573499, 0.223923, -0.368858]
   O baris akhir = [-0.453269, -0.039018, 0.112721, 0.314842, -0.331353, 0.293041, -0.198569, -0.626091]
   max|naif - flash| float64 = 3.33e-16, float32 = 1.08e-07; memori kerja naif 256 sel vs flash 40; blok dihitung 8, dilewati 0

== 3. Backend SDPA di PyTorch 2.16.0+cpu (CPU, 4 thread) ==
MATH                 jalan, max|selisih vs default| = 7.7e-07
FLASH_ATTENTION      jalan, max|selisih vs default| = 0.0e+00
EFFICIENT_ATTENTION  gagal: No viable backend for scaled_dot_product_attention was found. This is 
CUDNN_ATTENTION      gagal: No viable backend for scaled_dot_product_attention was found. This is 
OVERRIDEABLE         gagal: No viable backend for scaled_dot_product_attention was found. This is 
T = 2048, d = 64, 8 head, causal, median 5 panggilan: MATH 117.0 ms, FLASH_ATTENTION 38.4 ms; max|selisih| = 7.2e-07
torch.nn.attention.list_flash_attention_impls() = ['FA3', 'FA4']
```

Catatan selisih float32: versi ini menjaga semua operasi tetap float32 (termasuk skala 1/√d dan faktor α), sehingga
selisihnya 8·10⁻⁸ sampai 1,9·10⁻⁷. Catatan riset R17 menulis 5·10⁻⁸ sampai 1,3·10⁻⁷: skrip riset membagi dengan
`np.sqrt(d)` bertipe float64, sehingga hitungannya naik ke float64 sesudah perkalian Q·Kᵀ. Kedua angka tetap pembulatan,
bukan pendekatan. Waktu MATH vs FLASH berbeda antar run (riset: 211,3 vs 70,7 ms dan 190,5 vs 67,4 ms; builder:
123,5 vs 50,4 ms dan 117,0 vs 38,4 ms); rasionya stabil 2,5–3×.

## uji_attention_variants.py

```bash
..\..\.work\venv\Scripts\python.exe code\uji_attention_variants.py
```

```text
OK   uji 1  GQA(n_kv=H) vs CausalSelfAttention, tanpa RoPE: max|selisih|: 0 (batas 0)
OK   uji 1b GQA(n_kv=H) vs CausalSelfAttention, dengan RoPE: max|selisih|: 0 (batas 0)
     uji 2  n_kv=8: elemen cache/token/layer = 128
OK   uji 2  n_kv=8 sesuai 2*n_kv*hd: 0 (batas 0)
     uji 2  n_kv=4: elemen cache/token/layer = 64
OK   uji 2  n_kv=4 sesuai 2*n_kv*hd: 0 (batas 0)
     uji 2  n_kv=2: elemen cache/token/layer = 32
OK   uji 2  n_kv=2 sesuai 2*n_kv*hd: 0 (batas 0)
     uji 2  n_kv=1: elemen cache/token/layer = 16
OK   uji 2  n_kv=1 sesuai 2*n_kv*hd: 0 (batas 0)
OK   uji 2b kind='mqa' memaksa n_kv_head = 1: 0 (batas 0)
OK   uji 3  SWA(W=T) vs penuh: max|selisih|: 0 (batas 0)
OK   uji 4  SWA decode bergulir (W=4, buffer 4 slot) vs forward penuh: max|selisih|: 2.38e-07 (batas 1e-06)
OK   uji 4b SWA prefill 5 + decode vs forward penuh: max|selisih|: 1.79e-07 (batas 1e-06)
     mask jendela W=3, T=5 (baris = query): [[1, 0, 0, 0, 0], [1, 1, 0, 0, 0], [1, 1, 1, 0, 0], [0, 1, 1, 1, 0], [0, 0, 1, 1, 1]]
OK   uji 5  MLA naif vs absorb: max|selisih|: 8.94e-08 (batas 1e-06)
     uji 5  cache MLA/token/layer = 20 (d_c 16 + d_rope 4) vs MHA 128
OK   uji 6  MLA decode dengan cache laten vs forward penuh: max|selisih|: 1.79e-07 (batas 1e-06)
     uji 6  isi cache: laten (2, 12, 16) + kunci RoPE (2, 12, 4)
OK   uji 7  GQA SDPA(enable_gqa) vs repeat_interleave eksplisit: max|selisih|: 1.19e-07 (batas 1e-06)
     uji 7  bobot attention: (2, 8, 12, 12) = 8 pola berbeda walau hanya 2 KV head
     uji 8  Llama 3.1 8B, 131.072 token, bf16: 17,179,869,184 byte = 16 GiB
OK   uji 8  kv_cache_bytes Llama 3.1 8B = 17.179.869.184: 0 (batas 0)

SEMUA LOLOS (0.02 s)
```

Keluar dengan kode 0 bila semua uji lolos (1 bila ada yang gagal).
