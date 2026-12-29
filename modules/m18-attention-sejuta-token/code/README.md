# Kode pendamping M18 — Attention untuk Konteks Sejuta Token

Semua skrip dijalankan dari folder modul (`modules/m18-attention-sejuta-token/`) dengan Python venv kursus
(`..\..\.work\venv\Scripts\python.exe`, Python 3.12, torch 2.16.0+cpu, transformers 5.27.1, numpy 2.5.5).
Keluaran di bawah adalah keluaran nyata dari mesin pembuat kursus pada 25 Des 2026 (Windows 11, CPU, satu mesin dengan
beban paralel; waktu bisa berbeda). Tidak ada training sungguhan: satu-satunya training adalah smoke test ≤ 60 detik.

| Berkas | Isi | Tingkat verifikasi | Waktu |
|---|---|---|---|
| `uji_linear_attention.py` | uji `project/llm_mini/linear_attention.py`: rekuren = paralel, paritas transformers, tiga mode, layer GatedDeltaNet, smoke TinyLM | [dijalankan] + [smoke] | ± 15 dtk |
| `delta_rule.py` | contoh dua pasangan, menimpa, β, α, kapasitas d = 16, metrik "dikenali" | [dijalankan] | < 2 dtk |
| `sparse_attention_mini.py` | indexer + top-k blok pada tugas jarum sintetis; kurva peluang kena 100 seed | [dijalankan] | ± 15 dtk |
| `introspeksi_arsitektur.py` | A: model mini acak dari 6 config modern (forward, bukan training); B: tafsiran transformers atas 16 config resmi; C: parameter satu layer di perangkat meta | A, C [dijalankan]; B [introspeksi] | ± 10 dtk |
| `biaya_sejuta.py` | model biaya kasar: pasangan, FLOPs, cache per skema; cek klaim vendor | [dijalankan] | < 1 dtk |
| `config_resmi/` | salinan 7 config.json resmi (sumber dan sha di `config_resmi/SUMBER.md`) | data | — |

Proyek benang merah milik M18: `project/llm_mini/linear_attention.py` (antarmuka stub `linear_attention(q, k, v, mode, alpha, beta)`
plus `gated_delta_recurrent`, `gated_delta_parallel`, `GatedDeltaNet`). Berkas tes proyek belum dimiliki M18 di OWNERSHIP,
jadi ujinya ada di sini (`uji_linear_attention.py`).

Catatan Windows: skrip mencetak ASCII saja. Bila mengubahnya dan mencetak karakter non-ASCII ke pipe, set
`PYTHONIOENCODING=utf-8`.

## 1. `uji_linear_attention.py` — [dijalankan] + [smoke]

```text
..\..\.work\venv\Scripts\python.exe code\uji_linear_attention.py
```
```text
[transformers] `fused_recurrent_gated_delta_rule` is falling back to its reference PyTorch implementation because `flash-linear-attention` is either not installed or doesn't support the device or the arguments of the inputs. This is correct but much slower.
[transformers] `chunk_gated_delta_rule` is falling back to its reference PyTorch implementation because `flash-linear-attention` is either not installed or doesn't support the device or the arguments of the inputs. This is correct but much slower.
OK    float64 max|rekuren - paralel|: 7.77e-16 (batas 1e-12)
OK    float64 max|state rekuren - state paralel|: 4.44e-16 (batas 1e-12)
OK    float32 max|rekuren - paralel|: 2.98e-07 (batas 1e-05)
      transformers 5.27.1
OK    max|kita - HF rekuren|: 5.96e-08 (batas 1e-06)
OK    max|kita - HF chunk(16)|: 7.45e-08 (batas 1e-06)
OK    max|state kita^T - state HF|: 1.19e-07 (batas 1e-05)
OK    mode plain = ((Q K^T) * M) V: 3.11e-15 (batas 1e-12)
OK    mode gated = ((Q K^T) * Gamma * M) V: 1.33e-15 (batas 1e-12)
OK    mode delta = gated_delta_recurrent: 0 (batas 1e-15)
      dua pasangan: S2 k2 = [3.0, -1.0] | S2 k1 = [1.0, 2.0]
OK    dua pasangan: ambil k1 = [1, 2]: 0 (batas 1e-15)
OK    GatedDeltaNet paralel = rekuren: 3.33e-16 (batas 1e-12)
OK    GatedDeltaNet state paralel = rekuren: 5.55e-17 (batas 1e-12)
OK    prefill paralel + decode rekuren = penuh: 4.44e-16 (batas 1e-12)
      state satu layer, 64 head x 128 x 128: 1,048,576 angka = 4 MiB fp32 (tidak bergantung T)
      TinyLM: 19,096 parameter; lantai tanpa menyalin = ln 15 = 2.708
      langkah   1: loss 2.917 (rata-rata 20 terakhir 2.917)  0.0 s
      langkah 100: loss 2.588 (rata-rata 20 terakhir 2.661)  1.2 s
      langkah 200: loss 1.792 (rata-rata 20 terakhir 1.823)  2.6 s
      langkah 300: loss 1.433 (rata-rata 20 terakhir 1.481)  4.0 s
      langkah 400: loss 1.299 (rata-rata 20 terakhir 1.313)  5.2 s
      langkah 500: loss 1.187 (rata-rata 20 terakhir 1.217)  6.5 s
      langkah 600: loss 1.100 (rata-rata 20 terakhir 1.128)  7.8 s
OK    smoke: loss akhir (rata-rata 20) < ln 15: 1.13 (batas 2.70805)
OK    smoke: loss akhir < loss awal: -1.79 (batas 0)
OK    smoke: durasi (detik): 7.81 (batas 60)
OK    smoke: max|logit paralel - rekuren| sesudah training: 3.81e-06 (batas 0.0001)
SEMUA LULUS
```
Dua baris pertama adalah peringatan normal transformers bila paket `flash-linear-attention` tidak terpasang (fungsi acuan PyTorch
dipakai; hasilnya benar). Cek cepat tanpa skrip uji: `..\..\.work\venv\Scripts\python.exe ..\..\project\llm_mini\linear_attention.py`
```text
max|rekuren - paralel| keluaran = 7.771561172376096e-16 | state = 4.440892098500626e-16
```

## 2. `delta_rule.py` — [dijalankan]

```text
..\..\.work\venv\Scripts\python.exe code\delta_rule.py
```
```text
== Contoh dua pasangan (beta = 1)
S1 = [[1.0, 0.0], [2.0, 0.0]]  S2 = [[1.0, 3.0], [2.0, -1.0]]  S2 k1 = [1. 2.]  S2 k2 = [ 3. -1.]
key2 = [0.6, 0.8]: linear S = [[2.8, 2.4000000000000004], [1.4, -0.8]] ambil k1 = [2.8 1.4] k2 = [3.6 0.2]
                   delta  S = [[2.44, 1.92], [0.68, -1.76]] ambil k1 = [2.44 0.68] k2 = [ 3. -1.]
timpa k1 -> [-2, 5]: delta ambil k1 = [-2.  5.] k2 = [ 3. -1.] | linear ambil k1 = [-1.  7.]
beta = 0.5 saat menimpa: ambil k1 = [-0.5  3.5]
alpha = 0.5 saat menulis k2: ambil k1 = [0.5 1. ]  ambil k2 = [ 3. -1.]

== Kapasitas d = d_v = 16, seed 18: galat relatif rata-rata
  N | linear | delta  | delta-orto | gated a=0.95 | softmax s=8 | dikenali: linear delta delta-orto gated softmax
  1 | 0.0000 | 0.0000 | 0.0000     | 0.0000       | 0.0000      | 1.0000 1.0000 1.0000 1.0000 1.0000
  2 | 0.0277 | 0.0093 | 0.0000     | 0.0090       | 0.0000      | 1.0000 1.0000 1.0000 1.0000 1.0000
  4 | 0.1433 | 0.0710 | 0.0000     | 0.0791       | 0.0000      | 1.0000 1.0000 1.0000 1.0000 1.0000
  8 | 0.4336 | 0.4073 | 0.0000     | 0.4228       | 0.0013      | 1.0000 1.0000 1.0000 0.8750 1.0000
 12 | 0.8634 | 0.6341 | 0.0000     | 0.6736       | 0.0033      | 0.9167 0.7500 1.0000 0.5000 1.0000
 16 | 1.1454 | 0.7334 | 0.0000     | 0.7358       | 0.0031      | 0.8750 0.7500 1.0000 0.6250 1.0000
 20 | 1.3135 | 0.7722 | 0.3814     | 0.7559       | 0.0033      | 0.7500 0.6000 0.8000 0.5000 1.0000
 24 | 1.7236 | 0.8959 | 0.6556     | 0.7938       | 0.0034      | 0.6667 0.5417 0.7083 0.4583 1.0000
 32 | 2.5234 | 1.0690 | 1.0066     | 0.8840       | 0.0056      | 0.6875 0.4375 0.5938 0.3438 1.0000
 48 | 2.8117 | 1.5653 | 1.5392     | 1.2405       | 0.0114      | 0.4583 0.1667 0.2083 0.1667 1.0000
 64 | 3.9978 | 1.7228 | 1.6588     | 1.2686       | 0.0172      | 0.3281 0.1406 0.1562 0.1094 1.0000
N = 24, galat delta per posisi (0 = paling lama): [1.205, 1.716, 1.594, 1.849, 1.904, 1.362, 1.087, 0.266, 1.174, 0.936, 0.574, 1.809, 0.637, 0.746, 0.881, 0.223, 2.302, 0.746, 0.088, 0.181, 0.046, 0.091, 0.087, 0.0]
N = 16, galat delta untuk beta 0.25 / 0.5 / 1: [0.6887, 0.5609, 0.7334]
key ortogonal, N = 16: galat delta = 0.0000
key ortogonal, N = 17: galat delta = 0.0637

Rng(18): 4 normal pertama = [-1.080655019435, -0.820961284544, 0.357349004008, 1.075249090234]
```
Latihan 18.2 (`--d 8`, baris akhir):
```text
 48 | 7.7111 | 1.8041 | 1.8266     | 1.4043       | 0.0930      | 0.1667 0.1042 0.1042 0.1042 0.9583
 64 | 10.2164 | 1.8165 | 1.8674     | 1.5089       | 0.1205      | 0.0938 0.0312 0.0312 0.0625 0.9688
N = 24, galat delta per posisi (0 = paling lama): [1.186, 1.506, 3.419, 1.357, 1.444, 1.903, 2.49, 2.523, 2.459, 1.359, 1.438, 1.077, 1.834, 2.23, 2.698, 0.268, 0.69, 0.593, 2.269, 0.236, 0.485, 0.503, 0.004, 0.0]
N = 16, galat delta untuk beta 0.25 / 0.5 / 1: [0.7269, 0.6977, 1.1404]
key ortogonal, N = 8: galat delta = 0.0000
key ortogonal, N = 9: galat delta = 0.2005

Rng(18): 4 normal pertama = [-1.080655019435, -0.820961284544, 0.357349004008, 1.075249090234]
```
Dengan `--d 32`: `key ortogonal, N = 32: galat delta = 0.0000` dan `key ortogonal, N = 33: galat delta = 0.0581`.

## 3. `sparse_attention_mini.py` — [dijalankan]

```text
..\..\.work\venv\Scripts\python.exe code\sparse_attention_mini.py
```
```text
cek generator seed 7, T 4096: q[:3] = [ 0.427028  0.17518  -0.010531]  K[0,:3] = [ 0.156251 -0.033908  0.155505]  P[0,:3] = [-0.174379 -0.056327  0.073306]
seed    T    B   k  dI pool | blok jarum | terpilih                         | kena | galat relatif | bobot jarum (penuh) | kunci (fraksi)
   7  4096   64   4   4 max  |         19 | [29, 31, 44, 63]                 | tidak | 1.302099      | 0.962406            | 256 (0.0625)
   7  4096   64   4  16 max  |         19 | [19, 23, 30, 63]                 | ya   | 0.036203      | 0.962406            | 256 (0.0625)
   7  4096   64   1   4 max  |         19 | [63]                             | tidak | 1.116242      | 0.962406            | 64 (0.0156)
   7  4096   64  64   4 max  |         19 | 64 blok                          | ya   | 0.000000      | 0.962406            | 4096 (1.0000)
  11  4096  128  16   2 max  |          9 | 16 blok                          | tidak | 1.123301      | 0.934220            | 2048 (0.5000)
  11  4096  128  16   8 mean |          9 | 16 blok                          | tidak | 1.153283      | 0.934220            | 2048 (0.5000)
   3  2048   32   8   4 max  |         19 | [13, 25, 29, 34, 37, 43, 62, 63] | tidak | 1.199027      | 0.977538            | 256 (0.1250)
o_full[:3] seed 7 = [ 2.888639e+00 -5.139000e-03 -2.813000e-03]  o_sparse[:3] (dI 16) = [ 2.993062e+00 -1.029000e-03 -6.060000e-04]
(0.6 s)

Peluang blok jarum terpilih (100 seed 1000..1099, T 2048, B 64, skor blok max, blok lokal dipaksa):
  dI  1: k 1 / 2 / 4 / 8 / 16 = 0.00 / 0.06 / 0.13 / 0.22 / 0.53
  dI  2: k 1 / 2 / 4 / 8 / 16 = 0.00 / 0.04 / 0.12 / 0.29 / 0.55
  dI  4: k 1 / 2 / 4 / 8 / 16 = 0.00 / 0.04 / 0.12 / 0.28 / 0.61
  dI  8: k 1 / 2 / 4 / 8 / 16 = 0.00 / 0.12 / 0.33 / 0.59 / 0.85
  dI 16: k 1 / 2 / 4 / 8 / 16 = 0.00 / 0.49 / 0.78 / 0.90 / 0.99
  dI 32: k 1 / 2 / 4 / 8 / 16 = 0.00 / 0.95 / 0.99 / 1.00 / 1.00
selesai 12.6 s
```
Latihan 18.3 (`--pool mean`, bagian kurva):
```text

Peluang blok jarum terpilih (100 seed 1000..1099, T 2048, B 64, skor blok mean, blok lokal dipaksa):
  dI  1: k 1 / 2 / 4 / 8 / 16 = 0.00 / 0.05 / 0.14 / 0.33 / 0.60
  dI  2: k 1 / 2 / 4 / 8 / 16 = 0.00 / 0.04 / 0.15 / 0.30 / 0.53
  dI  4: k 1 / 2 / 4 / 8 / 16 = 0.00 / 0.02 / 0.09 / 0.25 / 0.56
  dI  8: k 1 / 2 / 4 / 8 / 16 = 0.00 / 0.04 / 0.11 / 0.27 / 0.52
  dI 16: k 1 / 2 / 4 / 8 / 16 = 0.00 / 0.05 / 0.15 / 0.36 / 0.64
  dI 32: k 1 / 2 / 4 / 8 / 16 = 0.00 / 0.06 / 0.17 / 0.35 / 0.67
selesai 11.7 s
```

## 4. `introspeksi_arsitektur.py` — A, C [dijalankan]; B [introspeksi]

```text
..\..\.work\venv\Scripts\python.exe code\introspeksi_arsitektur.py
```
```text
transformers 5.27.1 | torch 2.16.0+cpu

== A. Model mini acak dari config kecil [dijalankan; satu forward, bukan training]
[gpt_oss] GptOssForCausalLM: 482,656 parameter, logits (1, 24, 256), 3.64 s
    layer_types: ['sliding_attention', 'full_attention', 'sliding_attention', 'full_attention']
    mixer per layer: ['GptOssAttention', 'GptOssAttention', 'GptOssAttention', 'GptOssAttention']
[gemma4_text] Gemma4ForCausalLM: 251,680 parameter, logits (1, 24, 256), 0.13 s
    layer_types: ['sliding_attention', 'sliding_attention', 'sliding_attention', 'sliding_attention', 'sliding_attention', 'full_attention']
    mixer per layer: ['Gemma4TextAttention', 'Gemma4TextAttention', 'Gemma4TextAttention', 'Gemma4TextAttention', 'Gemma4TextAttention', 'Gemma4TextAttention']
[qwen3_5_text] Qwen3_5ForCausalLM: 367,888 parameter, logits (1, 24, 256), 0.07 s
    layer_types: ['linear_attention', 'linear_attention', 'linear_attention', 'full_attention', 'linear_attention', 'linear_attention', 'linear_attention', 'full_attention']
    mixer per layer: ['Qwen3_5GatedDeltaNet', 'Qwen3_5GatedDeltaNet', 'Qwen3_5GatedDeltaNet', 'Qwen3_5Attention', 'Qwen3_5GatedDeltaNet', 'Qwen3_5GatedDeltaNet', 'Qwen3_5GatedDeltaNet', 'Qwen3_5Attention']
[kimi_linear] KimiLinearForCausalLM: 432,472 parameter, logits (1, 24, 256), 0.10 s
    layer_types: ['linear_attention', 'linear_attention', 'linear_attention', 'full_attention', 'linear_attention', 'linear_attention', 'linear_attention', 'full_attention']
    mixer per layer: ['KimiLinearDeltaAttention', 'KimiLinearDeltaAttention', 'KimiLinearDeltaAttention', 'KimiLinearAttention', 'KimiLinearDeltaAttention', 'KimiLinearDeltaAttention', 'KimiLinearDeltaAttention', 'KimiLinearAttention']
[deepseek_v32] DeepseekV32ForCausalLM: 211,072 parameter, logits (1, 24, 256), 0.04 s
    layer_types: ['indexed_attention', 'indexed_attention', 'indexed_attention', 'indexed_attention']
    mixer per layer: ['DeepseekV32Attention', 'DeepseekV32Attention', 'DeepseekV32Attention', 'DeepseekV32Attention']
    field lain: {'index_topk': 8}
[deepseek_v4] DeepseekV4ForCausalLM: 965,825 parameter, logits (1, 24, 256), 0.07 s
    layer_types: ['sliding_attention', 'sliding_attention', 'compressed_sparse_attention', 'heavily_compressed_attention', 'compressed_sparse_attention', 'heavily_compressed_attention']
    mixer per layer: ['DeepseekV4Attention', 'DeepseekV4Attention', 'DeepseekV4Attention', 'DeepseekV4Attention', 'DeepseekV4Attention', 'DeepseekV4Attention']
    field lain: {'compress_rates': {'compressed_sparse_attention': 4, 'heavily_compressed_attention': 128}, 'index_topk': 4}

== B. Tafsiran transformers 5.27.1 atas config.json resmi [introspeksi; tanpa membuat model]
gpt-oss-20b          [gpt_oss] 24 layer: 12x sliding_attention, 12x full_attention
Gemma 4 31B          [gemma4_text] 60 layer: 50x sliding_attention, 10x full_attention
Qwen3-Next-80B-A3B   [qwen3_next] 48 layer: 36x linear_attention, 12x full_attention
Qwen3.5-397B-A17B    [qwen3_5_moe_text] 60 layer: 45x linear_attention, 15x full_attention
Qwen4-35B-A3B        [qwen4_moe_text] 40 layer: 30x linear_attention, 10x indexed_attention
Kimi-Linear-48B-A3B  [kimi_linear] 27 layer: 20x linear_attention, 7x full_attention
Kimi K3              [kimi_linear] 93 layer: 69x linear_attention, 24x full_attention
DeepSeek-V3.2        [deepseek_v32] 61 layer: 61x indexed_attention | index_topk=2048
DeepSeek-V4-Pro      [deepseek_v4] 61 layer: 31x heavily_compressed_attention, 30x compressed_sparse_attention | compress_rates={'compressed_sparse_attention': 4, 'heavily_compressed_attention': 128}; index_topk=1024
DeepSeek-V4-Flash    [deepseek_v4] 43 layer: 2x sliding_attention, 21x compressed_sparse_attention, 20x heavily_compressed_attention | compress_rates={'compressed_sparse_attention': 4, 'heavily_compressed_attention': 128}; index_topk=512
MiniMax-M1-80k       [minimax_m1] GAGAL: ValueError: Unrecognized model identifier: minimax_m1. Should contain one of gpt-s
MiniMax-M2           [minimax_m2] tanpa layer_types (semua layer sejenis)
MiniMax-M3           [minimax_m3_vl_text] 60 layer: 3x full_attention, 57x indexed_attention | index_block_size=128; index_topk_blocks=16
Mistral-Large-4      [mistral_large4_text] 72 layer: 72x indexed_attention | index_topk=2048
GLM-5.4              [glm_loop_text] GAGAL: ValueError: Unrecognized model identifier: glm_loop_text. Should contain one of gp
Nemotron-Cascade-3   [nemotron_h] 52 layer: 23x linear_attention, 23x moe, 6x full_attention

== C. Parameter satu layer (ukuran asli) di torch.device("meta") [dijalankan; tanpa memori bobot]
Qwen3.5-397B  Gated DeltaNet (layer 0): 118,014,208 | gated attention (layer 3): 104,858,112
Kimi-Linear   KDA (layer 0): 39,514,272
DeepSeek-V3.2 indexer DSA: 13,959,424 | attention MLA + indexer: 201,066,752
MiniMax-M3    indexer MSA: 3,932,416 | attention (layer 5): 110,887,424
state Gated DeltaNet Qwen3.5-397B per layer per sekuens: 64 x 128 x 128 = 1,048,576 angka = 4 MiB (fp32), berapa pun T
```
Catatan: aset `konfig-model` dibuat lewat JSON JavaScript, yang menulis `2.0` sebagai `2`. Kelas config transformers 5.27.1
memvalidasi tipe secara ketat (`StrictDataclassFieldValidationError: … expected float, got int`), jadi skrip memakai
`for_model_toleran` yang mengubah field seperti itu ke float. Dengan config.json asli (`config_resmi/`) masalah ini tidak muncul.

## 5. `biaya_sejuta.py` — [dijalankan]

```text
..\..\.work\venv\Scripts\python.exe code\biaya_sejuta.py
```
```text
== 1. Attention penuh: pasangan dan memori satu matriks skor (satu head, satu layer)
T =    10,000: T^2 = 1.00e+08  causal = 5.00e+07  fp16 = 0.2 GB (0.2 GiB)
T =   100,000: T^2 = 1.00e+10  causal = 5.00e+09  fp16 = 20.0 GB (18.6 GiB)
T = 1,000,000: T^2 = 1.00e+12  causal = 5.00e+11  fp16 = 2,000.0 GB (1,862.6 GiB)
T = 1,048,576: T^2 = 1.10e+12  causal = 5.50e+11  fp16 = 2,199.0 GB (2,048.0 GiB)

== 2. FLOPs attention prefill vs parameter (model hipotetis: 60 layer, n_h d_h = 4096, N_aktif 17e9, non-causal)
T =    10,000: attention 9.83e+13  parameter 3.40e+14  rasio 0.29
T =   100,000: attention 9.83e+15  parameter 3.40e+15  rasio 2.89
T = 1,000,000: attention 9.83e+17  parameter 3.40e+16  rasio 28.91
rasio = 1 pada T = 2*17e9 / (4*4096*60) = 34,587 token

== 3. Attention jarang ber-indexer: FLOPs per query (dimensi MiniMax-M3: 64 head x 128; indexer 4 x 128; 2048 kunci)
t = 1e6: penuh 3.277e+10  utama 6.711e+07  indexer 1.024e+09  penuh/(utama+indexer) = 30.0x  porsi indexer 93.8%  tanpa indexer 488x
rata-rata prefill T = 1,000,000: 28.3x (klaim MiniMax 28.4x)
rata-rata prefill T = 1,048,576: 28.4x (klaim MiniMax 28.4x)
teori T*min(T, kB) vs T^2, kB = 2048, T = 10,000: 4.9x
teori T*min(T, kB) vs T^2, kB = 2048, T = 100,000: 48.8x
teori T*min(T, kB) vs T^2, kB = 2048, T = 1,000,000: 488.3x
DSA per query di 128K (MLA 128 head, absorbed): padat 3.651e+10 utama 5.704e+08 indexer 2.147e+09 -> 13.4x (indexer FP8 dihitung separuh: 22.2x)

== 4. Preset: cache satu sekuens (GiB) dan FLOPs per token di posisi T
-- T = 4,096
   llama31_8b         L=32 cache=   0.5000 GiB  mixer/token=2.147e+09  total/token=1.821e+10
   gemma4_31b         L=60 cache=   1.0938 GiB  mixer/token=4.362e+09  total/token=-
   qwen35_397b        L=60 cache=   0.2961 GiB  mixer/token=2.344e+09  total/token=3.634e+10
   qwen4_35b          L=40 cache=   0.1405 GiB  mixer/token=4.566e+08  total/token=6.457e+09
   kimi_linear_48b    L=27 cache=   0.0712 GiB  mixer/token=2.070e+09  total/token=8.070e+09
   deepseek_v32       L=61 cache=   0.2979 GiB  mixer/token=3.889e+10  total/token=1.129e+11
   deepseek_v4_pro    L=61 cache=   0.0249 GiB  mixer/token=1.086e+10  total/token=1.089e+11
   deepseek_v4_flash  L=43 cache=   0.0174 GiB  mixer/token=2.567e+09  total/token=2.857e+10
   minimax_m3         L=60 cache=   0.5244 GiB  mixer/token=4.467e+09  total/token=-
-- T = 131,072
   llama31_8b         L=32 cache=  16.0000 GiB  mixer/token=6.872e+10  total/token=8.478e+10
   gemma4_31b         L=60 cache=  10.7812 GiB  mixer/token=8.758e+10  total/token=-
   qwen35_397b        L=60 cache=   3.9289 GiB  mixer/token=6.475e+10  total/token=9.875e+10
   qwen4_35b          L=40 cache=   2.6381 GiB  mixer/token=7.817e+08  total/token=6.782e+09
   kimi_linear_48b    L=27 cache=   1.0248 GiB  mixer/token=6.396e+10  total/token=6.996e+10
   deepseek_v32       L=61 cache=   9.5312 GiB  mixer/token=1.658e+11  total/token=2.398e+11
   deepseek_v4_pro    L=61 cache=   0.6657 GiB  mixer/token=3.453e+10  total/token=1.325e+11
   deepseek_v4_flash  L=43 cache=   0.4651 GiB  mixer/token=1.609e+10  total/token=4.209e+10
   minimax_m3         L=60 cache=  16.7812 GiB  mixer/token=2.436e+10  total/token=-
-- T = 1,048,576
   llama31_8b         L=32 cache= 128.0000 GiB  mixer/token=5.498e+11  total/token=5.658e+11
   gemma4_31b         L=60 cache=  80.7812 GiB  mixer/token=6.889e+11  total/token=-
   qwen35_397b        L=60 cache=  30.1789 GiB  mixer/token=5.157e+11  total/token=5.497e+11
   qwen4_35b          L=40 cache=  20.6850 GiB  mixer/token=3.130e+09  total/token=9.130e+09
   kimi_linear_48b    L=27 cache=   7.9154 GiB  mixer/token=5.112e+11  total/token=5.172e+11
   deepseek_v32       L=61 cache=  76.2500 GiB  mixer/token=1.083e+12  total/token=1.157e+12
   deepseek_v4_pro    L=61 cache=   5.2967 GiB  mixer/token=2.055e+11  total/token=3.035e+11
   deepseek_v4_flash  L=43 cache=   3.7002 GiB  mixer/token=1.138e+11  total/token=1.398e+11
   minimax_m3         L=60 cache= 134.2500 GiB  mixer/token=1.681e+11  total/token=-

== 5. Cek klaim DeepSeek-V4 terhadap V3.2 (hitungan kasar, bukan FLOPs FP8 setara versi paper)
T =     4,096: V4-Pro/V3.2 FLOPs 0.964  cache 0.083 | V4-Flash/V3.2 FLOPs 0.253  cache 0.058
T =   131,072: V4-Pro/V3.2 FLOPs 0.553  cache 0.070 | V4-Flash/V3.2 FLOPs 0.176  cache 0.049
T = 1,048,576: V4-Pro/V3.2 FLOPs 0.262  cache 0.069 | V4-Flash/V3.2 FLOPs 0.121  cache 0.049
cache V4-Pro / V3.2 (FP8) @1M = 0.116; V4-Flash = 0.081
cache V4-Pro / GQA 8 KV x 128 bf16 (61 layer) @1M = 0.0217
Qwen3.5-397B @1M: 30.18 GiB; bila 60 layer penuh berdimensi sama: 120.0 GiB; state linear 45 layer: 180 MiB
```
Ini hitungan dari rumus dan config resmi, bukan pengukuran GPU; satuan FLOPs paper DeepSeek ("equivalent FP8 FLOPs") tidak ditiru.
