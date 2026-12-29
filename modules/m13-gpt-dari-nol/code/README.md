# Kode pendamping M13 — GPT dari Nol

Semua skrip dijalankan di mesin pembuat kursus pada 25 Des 2026: Windows 11, CPU i7-12700H, tanpa GPU,
`.work/venv` (Python 3.12, torch 2.16.0+cpu, numpy 2.5.5, transformers 5.27.1, safetensors 0.8.0), `torch.set_num_threads(4)`.
Keluaran di bawah disalin apa adanya. Angka waktu berasal dari satu mesin dengan beban paralel (agent lain berjalan
bersamaan), jadi bisa bergeser antar-run.

**Training sungguhan tidak dijalankan** (CURRICULUM §5). Yang dijalankan hanya inferensi model publik kecil
dan smoke test ≤ 60 detik pada model mainan.

Kelas model ada di proyek benang merah: `project/llm_mini/model.py` (milik M13), dengan komponen dari
`attention.py` (M10), `rope.py` (M11), dan `blocks.py` (M12). Skrip di folder ini menambahkan `project/` ke
`sys.path`, jadi cukup dijalankan dari folder `modules/m13-gpt-dari-nol/code/`. Unduhan Hugging Face masuk ke
`.work/cache/hf` bila folder itu ada (selain itu ke cache HF bawaan).

| Berkas | Isi | Tingkat |
|---|---|---|
| `kewarasan.py` | jumlah parameter, loss awal ≈ ln V + σ²/2, smoke 20 langkah (3 seed), overfit satu batch, akumulasi gradien, checkpoint | `[smoke]` < 60 dtk |
| `stories260k_torch.py` | `stories260K.pt` → preset llama; paritas logit vs numpy semantik `run.c`; tulis `out/paritas_260k.json` | `[dijalankan]` |
| `kv_cache_uji.py` | greedy dengan/tanpa KV cache: token identik, Δlogit, Σt² vs Σt, memori, waktu | `[dijalankan]` |
| `muat_gpt2.py` | bobot `openai-community/gpt2` → kelas sendiri; logit vs `GPT2LMHeadModel` | `[dijalankan]` |

## 1. `kewarasan.py` — `[smoke]`

```bash
python kewarasan.py
```

```text
parameter: {'smoke': 8256, 'mini': 29312, 'stories260k': 260032} | gpt2-small 124439808
d=16  V=88    lnV 4.4773 | std logit 0.0850 (0,02*sqrt(d) = 0.0800) | lnV+s^2/2 4.4809 | loss terukur 4.4845
d=64  V=512   lnV 6.2383 | std logit 0.1631 (0,02*sqrt(d) = 0.1600) | lnV+s^2/2 6.2516 | loss terukur 6.2558
d=768 V=50257 lnV 10.8249 | std logit 0.5545 (0,02*sqrt(d) = 0.5543) | lnV+s^2/2 10.9786 | loss terukur 11.0154
smoke seed 0: loss 4.4913 -> 3.1017 | 0.13 s
smoke seed 1: loss 4.4812 -> 3.3355 | 0.13 s
smoke seed 2: loss 4.4743 -> 3.2682 | 0.10 s
overfit satu batch: 0:4.5020 25:1.3502 50:0.1111 100:0.0047 150:0.0013 299:0.0000 | 1.03 s
akumulasi: max|g_besar - g_akum| 3.0e-08 | tanpa dibagi K: norma 4.0000x
checkpoint dict: dimuat ok | kunci state_dict 29 | wte & lm_head dua kunci: True | tying tetap: True
checkpoint dataclass: UnpicklingError: Weights only load failed. This file can still be loaded, to 
total 4.4 detik (data: 142615 token)
```

Catatan: angka loss persis bergantung pada urutan pembuatan modul (yang menentukan keadaan RNG saat inisialisasi).
`Block` M12 membuat `ln_1, ln_2, mlp` lalu `attn`, berbeda dari kelas acuan riset R13, sehingga loss langkah pertama
4,4913 (bukan 4,4855 di R13). Sifat yang diuji tetap sama: loss awal dalam ±0,1 dari ln 88 = 4,4773, turun > 1 nat
dalam 20 langkah, overfit satu batch sampai ±0, akumulasi = batch besar sampai 3·10⁻⁸.

## 2. `stories260k_torch.py` — `[dijalankan]`

```bash
python stories260k_torch.py
```

```text
DEFAULT LOAD OK; kunci: ['best_val_loss', 'config', 'iter_num', 'model', 'model_args']
model_args: {'dim': 64, 'n_layers': 5, 'n_heads': 8, 'n_kv_heads': 4, 'vocab_size': 512, 'multiple_of': 4, 'max_seq_len': 512, 'dropout': 0.05}
iter_num: 98000 | best_val_loss: 1.2968
contoh kunci: _orig_mod.tok_embeddings.weight | jumlah tensor: 48
awalan _orig_mod. True | output.weight = tok_embeddings.weight True | angka tersimpan di .pt 292800 | num_params 260032
'Once upon a time'     [1, 403, 407, 261, 378]  max|d| vs numpy run.c 1.00e-05 | .pt vs .bin 0.0e+00 | top: ',' 0.968794, ' there' 0.028729
'Tom had a red ball'   [1, 274, 287, 381, 261, 352, 266, 268, 388]  max|d| vs numpy run.c 1.00e-05 | .pt vs .bin 0.0e+00 | top: '.' 0.612654, ' named' 0.079914
'Lily and Ben were'    [1, 317, 269, 368, 302, 382, 276]  max|d| vs numpy run.c 1.05e-05 | .pt vs .bin 0.0e+00 | top: ' play' 0.359289, ' t' 0.200742
argmax per posisi 'Tom had a red ball': [' Once', 'om', ' and', ' a', ' big', 'ed', ' b', 'all', '.']
attention lapis 0 head 0, 'Once upon a time': [[1.0], [0.5692, 0.4308], [0.5274, 0.193, 0.2796], [0.1342, 0.0295, 0.0912, 0.7451], [0.0256, 0.0161, 0.0457, 0.3095, 0.6031]]
tulis out/paritas_260k.json | 0.1 detik
```

Riset R13 mengukur |Δ| 8,6·10⁻⁶ / 6,7·10⁻⁶ / 7,2·10⁻⁶ dengan kelas acuannya sendiri; kelas proyek (attention SDPA
milik M10) memberi 1,0–1,05·10⁻⁵. Keduanya jauh di bawah toleransi 10⁻⁴. Top-k, argmax, dan peta attention identik.

## 3. `kv_cache_uji.py` — `[dijalankan]`

```bash
python kv_cache_uji.py --gpt2
```

```text
Once upon a time   identik True  max|dlogit| 1.91e-05
Tom had a red ball identik True  max|dlogit| 1.34e-05
Lily and Ben were  identik True  max|dlogit| 1.74e-05
N    sum_t2     sum_t   rasio | proyeksi: token tanpa / dengan cache
64   89440      2080      43.0 | 2080 / 64
256  5625216    32896    171.0 | 32896 / 256
512  44870400   131328   341.7 | 131328 / 512
memori KV stories260K: 1280 byte/token fp32 | konteks penuh 512: 655360 byte
waktu dari BOS (Python, 4 thread):
  N=64  tanpa cache  0.122 s | dengan cache  0.094 s | rasio  1.3x
  N=256 tanpa cache  1.387 s | dengan cache  0.519 s | rasio  2.7x
  N=511 tanpa cache  4.879 s | dengan cache  0.880 s | rasio  5.5x
KV cache GPT-2 (greedy 24 token): identik True, max|dlogit| 1.83e-04
"Hello, my name is John. I'm a writer, and I'm a writer. I'm a writer. I'm a writer. I"
```

Run lain di mesin yang sama (beban berbeda) memberi N = 511: 4,33 s vs 0,94 s (4,6×). Riset R13 mencatat 11,51 s vs
2,31 s (5×). Rasio waktu tetap jauh di bawah rasio operasi 341,7: pada model 260 ribu parameter biaya per langkah
didominasi overhead pemanggilan Python dan PyTorch, bukan aritmetika.

## 4. `muat_gpt2.py` — `[dijalankan]`

```bash
python muat_gpt2.py
```

```text
safetensors: 160 tensor, 137,022,720 angka | h.0.attn.c_attn.weight (768, 2304) | h.0.attn.bias (1, 1, 1024, 1024)
own num_params 124,439,808 | lm_head berbagi dengan wte: True
muat: 148 disalin, 48 ditranspos, 12 buffer dilewati
hf num_parameters 124,439,808 | Conv1D weight (768, 2304) | attn impl: sdpa | state_dict 149 kunci
'Hello, my name is'            max|d| 4.58e-05  argmax sama: True  top-3: ' John' 0.0099, ' K' 0.0082, ' J' 0.0076
'The capital of Indonesia is'  max|d| 4.58e-05  argmax sama: True  top-3: ' the' 0.0965, ' a' 0.0541, ' now' 0.0365
'Saya suka makan nasi goreng'  max|d| 4.58e-05  argmax sama: True  top-3: '.' 0.0551, 'i' 0.0321, 'a' 0.0265
```

## 5. Proyek `llm_mini` (dari folder `project/`)

```bash
python -m llm_mini.prepare_mini --out data/mini
```

```text
train_tokens 142615 | val_tokens 14229 | train.bin 285230 byte | 0.18 detik
sha256 train: 5e971c97ce8247d871d6356af938318a6e0baaaff6b8a0433740f8f91de26ba8
20 token pertama: budi membeli pintu . dia melihat pintu itu . </s> satu tambah lima sama dengan enam . </s> agus membeli
ID: [4, 55, 22, 2, 75, 58, 22, 69, 2, 1, 44, 82, 48, 83, 84, 49, 2, 1, 9, 55]
```

Smoke test `train.py` (20 iterasi, konfigurasi `smoke`) — `[smoke]`:

```bash
python -m llm_mini.train --config smoke --max_iters 20 --batch_size 16 --learning_rate 1e-2 --warmup_iters 2 --eval_interval 10
```

```text
parameter: 8,256 | token per iterasi: 256
iter 0: train 4.4801 | val 4.4794
iter 0: loss 4.4786 | lr 3.33e-03 | norm 1.463 | 82.8 ms/iter | 3,091 token/detik
iter 10: train 3.8218 | val 3.7906
iter 10: loss 3.8611 | lr 6.28e-03 | norm 0.630 | 10.8 ms/iter | 23,661 token/detik
iter 20: train 3.5933 | val 3.5802
{'iters': 20, 'train_loss': 3.5933356285095215, 'val_loss': 3.5801544189453125, 'ckpt': 'out/mini\\ckpt.pt'}
```

(Run ini memakai `--data_dir` dan `--out_dir` di folder scratch; path `ckpt` di baris terakhir disingkat.)
Total ±4,6 detik termasuk impor torch. Cabang GPU (autocast bf16/fp16, GradScaler aktif, AdamW fused,
`--compile`) **tidak dijalankan**: mesin tanpa GPU, dan `torch.compile` bawaan (inductor) gagal di Windows tanpa
compiler MSVC (R13 §4.9).

Sampling dari checkpoint smoke (`[dijalankan]`; teks kacau sesudah 20 iterasi, sesuai harapan):

```bash
python -m llm_mini.sample --out_dir out/mini --start "</s>" --max_new_tokens 12 --temperature 0.8 --seed 1948 --kv_cache
python -m llm_mini.sample --out_dir out/mini --start "</s>" --max_new_tokens 12 --temperature 0.8 --seed 1948
```

```text
</s> nasi tambah lari dapur </s> . </s> agus </s> satu roti ucok
1823 token/detik | KV cache ya | iter ckpt 20 | val 3.5802
</s> nasi tambah lari dapur </s> . </s> agus </s> satu roti ucok
1931 token/detik | KV cache tidak | iter ckpt 20 | val 3.5802
```

Uji asap proyek (`[smoke]`, < 60 detik):

```bash
python tests/test_smoke_pretrain.py        # atau: python -m pytest -q tests/test_smoke_pretrain.py
```

```text
LULUS test_param_count
LULUS test_shift_by_one
LULUS test_initial_loss_near_lnV
LULUS test_loss_decreases_20_steps
train.bin belum ada -> prepare_mini: {'train_tokens': 142615, 'val_tokens': 14229, 'sha256_train': '5e971c97ce8247d871d6356af938318a6e0baaaff6b8a0433740f8f91de26ba8', 'vocab_size': 88}
parameter: 8,256 | token per iterasi: 256
iter 0: train 4.4827 | val 4.4829
iter 0: loss 4.4924 | lr 3.33e-03 | norm 1.531 | 54.3 ms/iter | 4,715 token/detik
iter 10: train 3.8483 | val 3.8403
iter 10: loss 3.8200 | lr 6.28e-03 | norm 0.930 | 8.8 ms/iter | 29,077 token/detik
iter 20: train 3.5740 | val 3.5792
LULUS test_train_function_smoke
LULUS test_kv_cache_identical
total 2.00 dtk
```

Dengan pytest: `6 passed in 4.63s`.
