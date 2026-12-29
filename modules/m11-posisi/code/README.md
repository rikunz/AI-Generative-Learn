# M11 · Kode pendamping — Informasi Posisi: Sinusoidal sampai RoPE

Semua skrip dijalankan dari folder `modules/m11-posisi/` dengan Python venv kursus. Tidak ada training: semua skrip
berlabel **[dijalankan]**, karena isinya fungsi murni, analisis bobot yang sudah jadi, atau model mini berbobot acak
dari konfigurasi. Keluaran di bawah adalah keluaran nyata pada 25 Des 2026.

```bash
cd "modules/m11-posisi"
set HF_HUB_OFFLINE=1                      # Windows cmd; Git Bash: export HF_HUB_OFFLINE=1
set PYTHONIOENCODING=utf-8                # karakter θ, λ, → di keluaran
..\..\.work\venv\Scripts\python.exe code\pe_sinusoidal.py
```

Lingkungan: Python 3.12, torch 2.16.0+cpu, transformers 5.27.1, numpy 2.5.5, safetensors 0.8.0 (venv `.work/venv`,
4 thread torch). Model dan config dibaca dari cache `HF_HOME=.work/cache/hf` (diunduh agen riset 24 Des 2026);
`analisis_wpe_gpt2.py` membutuhkan `openai-community/gpt2/model.safetensors` (±523 MiB) di cache, tetapi hanya
membaca tensor `wpe.weight` (3 MiB). Waktu di tabel = waktu dinding satu kali jalan, termasuk impor; satu mesin
(i7-12700H) dengan beban paralel agen lain, jadi bisa bervariasi.

| Skrip | Isi | Pustaka | Dipakai di halaman | Waktu |
|---|---|---|---|---|
| `code/pe_sinusoidal.py` | Tabel PE sinusoidal, matriks geser M_k (bukti sifat pergeseran), kernel jarak PE(m)·PE(n), panjang gelombang d = 512. | numpy | `s-sinusoidal`, Lab 11.2 | 0,3 s |
| `code/tanpa_posisi.py` | Attention tanpa posisi pada "anjing menggigit orang" vs "orang menggigit anjing"; versi sinusoidal, RoPE, dan causal mask. Rumusnya sama persis dengan Lab 11.1. | numpy | `s-buta-urutan`, Lab 11.1, Gambar 11.1 | 0,3 s |
| `code/skema_relatif.py` | Fungsi bucket T5 dan kemiringan ALiBi ditulis ulang lalu dibandingkan dengan fungsi privat transformers (`T5Attention._relative_position_bucket`, bloom `_get_alibi_slopes`). | torch, transformers | `s-relatif` | 7,6 s |
| `code/batas_wpe.py` | GPT-2 mini berbobot acak dengan `n_positions = 8`: 8 token jalan, 9 token `IndexError`. Ukuran tabel posisi GPT-2, BERT, RoBERTa dari `config.json` di cache. | torch, transformers | `s-learned` | 8,3 s |
| `code/rope.py` | RoPE versi bilangan kompleks (`torch.polar` + `torch.view_as_complex`) vs versi sin/cos dari `project/llm_mini/rope.py`; vektor uji d = 4; norma; dua konvensi (berselang vs separuh) dengan dan tanpa permutasi; paritas dengan `LlamaRotaryEmbedding` + `apply_rotary_pos_emb`; jebakan dtype. | torch, transformers, numpy | `s-rope`, Lab 11.3 | 7,9 s |
| `code/skala_konteks.py` | Pasangan yang melihat sudut baru di k × L; PI, NTK-aware (b′), YaRN paper vs kode (konfigurasi gpt-oss), LongRoPE Phi-4-mini, Gemma 4 `proportional`, panjang gelombang per θ. | numpy, llm_mini.rope | `s-ekstrapolasi`, Lab 11.4, Gambar 11.6 | 2,7 s |
| `code/uji_rope_proyek.py` | Uji `project/llm_mini/rope.py`: frekuensi linear/dynamic/yarn/llama3 vs `ROPE_INIT_FUNCTIONS`, suhu YaRN, partial rotary, posisi KV cache, sifat relatif float32, `RotaryEmbedding`. Keluar dengan kode 1 bila ada yang gagal. | torch, transformers | `s-proyek-rope` | 5,6 s |
| `code/contoh_rope_proyek.py` | Contoh pemakaian `llm_mini.rope` di dalam attention: `RotaryEmbedding` dengan GQA, posisi KV cache lewat `positions`, cache YaRN dengan suhu terlipat, partial rotary. | torch | `s-proyek-rope` | 3,2 s |
| `code/baca_config.py` | Detektif config: skema posisi 24 model dari `config.json` mentah (cache, tanpa bobot dan tanpa jaringan) + normalisasi `rope_parameters` oleh `AutoConfig`. | transformers, huggingface_hub | `s-peta-skema`, Gambar 11.7 | 4,2 s |
| `code/analisis_wpe_gpt2.py` | PCA tabel `wpe` GPT-2 (satu tensor dibaca dengan `safe_open`), norma, cosine, pembanding PE sinusoidal d = 768, lalu menulis aset `assets/models/gpt2-wpe.js`. Opsi `--check`: cetak saja, tanpa menulis aset. | numpy, safetensors, huggingface_hub | `s-posisi-nyata`, Lab 11.5, Lab 11.6 | 1,2 s |

Konvensi RoPE kursus: **pasangan bertetangga (2i, 2i+1)** seperti llama2.c, karena hanya konvensi ini yang membuat
bobot model 260K benar di Python dan JavaScript (FOUNDATION-SPEC §3.4). `code/rope.py` dan
`code/uji_rope_proyek.py` mengimpor implementasi sin/cos dari `project/llm_mini/rope.py`, jadi modul dan proyek
memakai satu kode yang sama.

## code/pe_sinusoidal.py — [dijalankan]

```text
ω, d = 8: [1.    0.1   0.01  0.001]
PE(0), d = 8:    [0. 1. 0. 1. 0. 1. 0. 1.]
PE(1), d = 8:    [0.841471 0.540302 0.099833 0.995004 0.01     0.99995  0.001    1.      ]
PE(2), d = 8:    [ 0.909297 -0.416147  0.198669  0.980067  0.019999  0.9998    0.002     0.999998]
PE(5), d = 8:    [-0.958924  0.283662  0.479426  0.877583  0.049979  0.99875   0.005     0.999988]
PE(50), d = 8:   [-0.262375  0.964966 -0.958924  0.283662  0.479426  0.877583  0.049979  0.99875 ]
pasangan 1 di pos 50 = pasangan 0 di pos 5: True | pasangan 0 di pos 50 = pasangan 1 di pos 5: False
galat maks PE(p+k) - M_k PE(p), d = 16: 6.5503158452884236e-15
panjang gelombang d = 512: i=0 6.2832 | i=1 6.5134 | i=128 628.3185 | i=255 60611.4772 | batas 10000*2pi = 62831.85
PE(0)·PE(k), d = 64: 0: 32.0000 | 1: 30.9168 | 2: 28.3039 | 4: 23.9344 | 8: 22.4139 | 16: 19.3728 | 32: 19.5540 | 64: 13.9061 | 128: 9.0833
cek langsung PE(37)·PE(37+16) = 19.3728 = kernel(16)
simetris: PE(5)·PE(2) - PE(2)·PE(5) = 0.0
```

## code/tanpa_posisi.py — [dijalankan]

```text
--- posisi = tidak ada, causal = False
  Y kalimat 1 (anjing, menggigit, orang):
 [[0.81368 0.49352 0.50648 0.18632]
 [0.49352 0.81368 0.18632 0.50648]
 [0.72593 0.72593 0.27407 0.27407]]
  'menggigit' kalimat 1: [0.49352 0.81368 0.18632 0.50648] | kalimat 2: [0.49352 0.81368 0.18632 0.50648]
  selisih maks 'menggigit': 0.0 | selisih maks rata-rata Y: 2.220446049250313e-16
--- posisi = sinusoidal, causal = False
  Y kalimat 1 (anjing, menggigit, orang):
 [[1.1733  1.11033 0.34259 1.40535]
 [1.06014 1.27686 0.17975 1.65068]
 [1.3464  1.00386 0.22364 1.34707]]
  'menggigit' kalimat 1: [1.06014 1.27686 0.17975 1.65068] | kalimat 2: [0.97527 1.54407 0.08348 1.59212]
  selisih maks 'menggigit': 0.2672050271376776 | selisih maks rata-rata Y: 0.06107702768519374
--- posisi = rope, causal = False
  Y kalimat 1 (anjing, menggigit, orang):
 [[0.83193 0.30068 0.69932 0.16807]
 [0.49352 0.87828 0.12172 0.50648]
 [0.6184  0.90143 0.09857 0.3816 ]]
  'menggigit' kalimat 1: [0.49352 0.87828 0.12172 0.50648] | kalimat 2: [0.46796 0.7004  0.2996  0.53204]
  selisih maks 'menggigit': 0.17787762784517203 | selisih maks rata-rata Y: 0.04501947130684758
--- posisi = tidak ada, causal = True
  Y kalimat 1 (anjing, menggigit, orang):
 [[1.      0.      1.      0.     ]
 [0.26894 0.73106 0.26894 0.73106]
 [0.72593 0.72593 0.27407 0.27407]]
  'menggigit' kalimat 1: [0.26894 0.73106 0.26894 0.73106] | kalimat 2: [0.37754 1.      0.      0.62246]
  selisih maks 'menggigit': 0.2689414213699951 | selisih maks rata-rata Y: 0.3455098831251794
A causal kalimat 1, baris 2 (menggigit): [0.26894 0.73106 0.     ]
```

## code/skema_relatif.py — [dijalankan]

```text
T5 dua arah: identik dengan pustaka = True
    -1000:15 -200:15 -128:15 -127:15 -100:15 -64:14 -32:12 -20:10 -16:10 -15:9 -9:8 -8:8 -7:7 -1:1 0:0 1:17 7:23 8:24 9:24 15:25 16:26 20:26 32:28 64:30 100:31 127:31 128:31 200:31 1000:31
T5 causal  : identik dengan pustaka = True
    -1000:31 -200:31 -128:31 -127:31 -100:30 -64:26 -32:21 -20:17 -16:16 -15:15 -9:9 -8:8 -7:7 -1:1 0:0 1:0 7:0 8:0 9:0 15:0 16:0 20:0 32:0 64:0 100:0 127:0 128:0 200:0 1000:0
hitung tangan dua arah (B = 16, max_exact = 8): n=16 → 10 | n=20 → 10 | n=100 → 15 | causal n=20 → 17
ALiBi  4 head: galat vs pustaka 0.0e+00 | 0.25, 0.0625, 0.015625, 0.00390625
ALiBi  8 head: galat vs pustaka 0.0e+00 | 0.5, 0.25, 0.125, 0.0625, 0.03125, 0.015625, 0.0078125, 0.00390625
ALiBi 12 head: galat vs pustaka 1.8e-08 | 0.5, 0.25, 0.125, 0.0625, 0.03125, 0.015625, 0.0078125, 0.00390625, 0.707107, 0.353553, 0.176777, 0.0883883
ALiBi 16 head: galat vs pustaka 3.0e-08 | 0.707107, 0.5, 0.353553, 0.25, 0.176777, 0.125, 0.0883883, 0.0625, 0.0441942, 0.03125, 0.0220971, 0.015625, 0.0110485, 0.0078125, 0.00552427, 0.00390625
bias causal m = 1/2, 5 token:
    [0.0, '−inf', '−inf', '−inf', '−inf']
    [-0.5, 0.0, '−inf', '−inf', '−inf']
    [-1.0, -0.5, 0.0, '−inf', '−inf']
    [-1.5, -1.0, -0.5, 0.0, '−inf']
    [-2.0, -1.5, -1.0, -0.5, 0.0]
```

## code/batas_wpe.py — [dijalankan]

```text
wpe: (8, 32) | wte: (100, 32)
8 token → logits (1, 8, 100)
9 token → IndexError: index out of range in self
openai-community/gpt2: max_position_embeddings = 1024, hidden = 768 → tabel posisi 1024 × 768 = 786.432 parameter
google-bert/bert-base-uncased: max_position_embeddings = 512, hidden = 768 → tabel posisi 512 × 768 = 393.216 parameter
FacebookAI/roberta-base: max_position_embeddings = 514, hidden = 768 → tabel posisi 514 × 768 = 394.752 parameter
```

## code/rope.py — [dijalankan]

```text
kompleks vs sin/cos: float64 2.220e-16 | float32 1.192e-07
θ d = 4: [1.0, 0.009999999776482582]
skor q_m·k_n d = 4: (1,0) 1.346446 | (3,2) 1.346446 | (13,12) 1.346446 | (103,102) 1.346446 | (5,2) 0.655893 | (2,5) 0.343657 | (0,0) 0.500000
perubahan norma maks (50 vektor, m sampai 100.000): 1.776e-15
skor (37, 5): berselang -4.676571 | separuh + permutasi -4.676571 | separuh TANPA permutasi -5.800673
RoPE_half(P x) - P RoPE_berselang(x), galat maks: 0.000e+00
transformers: cos (1, 5, 64) | galat maks q 0.000e+00 | k 0.000e+00
view_as_complex(bfloat16): NotImplementedError: view_as_complex is only supported for half, float and double tensors, but got a tensor of scalar type: BFloat16
polar(float32, float64): RuntimeError: Expected object of scalar type Float but got scalar type Double for second argument
```

## code/skala_konteks.py — [dijalankan]

```text
D=128, base=1e4, L=4096: 18 pasangan dengan λ > L, mulai i = 46; λ_63 = 54410.14
  ×2: sudut baru tanpa skala 18 | PI 0 | NTK 17
  ×4: sudut baru tanpa skala 18 | PI 0 | NTK 17
  ×8: sudut baru tanpa skala 18 | PI 0 | NTK 17
NTK s=4: b' = 40889.9424; θ'/θ di i = [0, 1, 16, 32, 48, 63]: [1.0, 0.9782, 0.7032, 0.4945, 0.3478, 0.25]
NTK s=8: b' = 82684.6226; θ'/θ di i = [0, 1, 16, 32, 48, 63]: [1.0, 0.9675, 0.5897, 0.3478, 0.2051, 0.125]
YaRN gpt-oss: batas indeks 8.0928 dan 17.3980; suhu sqrt(1/t) = 0,1·ln 32 + 1 = 1.3465736
  pasangan | r = L/λ | γ paper | γ kode
         8 |  33.125 |  1.0000 | 1.0000
         9 |  22.825 |  0.7040 | 0.9025
        12 |   7.467 |  0.2086 | 0.5801
        15 |   2.443 |  0.0465 | 0.2577
        17 |   1.160 |  0.0052 | 0.0428
        18 |   0.799 |  0.0000 | 0.0000
  θ' 4 terakhir: ['9.2421e-07', '6.3682e-07', '4.3880e-07', '3.0235e-07']
LongRoPE Phi-4-mini (s = 131072/4096 = 32): faktor attention sqrt(1 + ln 32/ln 4096) = 1.190238
Gemma 4 global (head 512, θ 1e6, proportional 0,25): 64 dari 256 pasangan diputar; λ terpanjang 188.25 token
Qwen3.5 (head 256, partial 0,25, θ 1e7): 32 pasangan; λ terpanjang 3.797e+07 token
λ terpanjang head 128 per θ: 10000: 5.441e+04 | 500000: 2.559e+06 | 1e+06: 5.063e+06 | 1e+07: 4.884e+07 | 1e+09: 4.545e+09
```

## code/uji_rope_proyek.py — [dijalankan]

```text
[lolos] linear factor 4, head 128: galat 0.000e+00 (toleransi 0)
[lolos] dynamic factor 2, seq_len 8192: galat 0.000e+00 (toleransi 1e-12)
    base efektif dynamic: 30527.7
[lolos] yarn gpt-oss θ': galat 0.000e+00 (toleransi 0)
[lolos] yarn gpt-oss attention_factor: galat 0.000e+00 (toleransi 0)
    attention_factor: 1.3465735902799727 | θ' 4 pertama: [1.0, 0.6890443, 0.474782, 0.3271459]
[lolos] yarn DeepSeek-V3 θ': galat 0.000e+00 (toleransi 0)
[lolos] yarn DeepSeek-V3 attention_factor (mscale/mscale_all_dim): galat 0.000e+00 (toleransi 0)
[lolos] llama3 Llama 3.1: galat 0.000e+00 (toleransi 0)
    llama3: tetap 29, dibagi 8 29, dihaluskan 6
    cache YaRN: (4096, 32) torch.float32 | sqrt(cos²+sin²) rata-rata 1.346574
[lolos] suhu YaRN di cos/sin = 0,1·ln 32 + 1: galat 9.523e-10 (toleransi 1e-06)
    partial 0,25: cos (32, 8) → rot_dim 16
[lolos] partial: dimensi 16..63 tidak berubah: galat 0.000e+00 (toleransi 0)
[lolos] offset KV cache (positions 7..9): galat 0.000e+00 (toleransi 0)
[lolos] relatif float32 (12,5) vs geser +1..+500: galat 7.153e-07 (toleransi 1e-05)
    RotaryEmbedding: (1, 8, 16, 8) (1, 4, 16, 8) | buffer cos (512, 4)
SEMUA LOLOS
```

## code/contoh_rope_proyek.py — [dijalankan]

```text
q_rot (1, 8, 5, 8) | k_rot (1, 4, 5, 8) | buffer cos (512, 4) | ikut state_dict: False
posisi 5 lewat positions = hasil barisan penuh: True | tanpa positions sama? False
cache YaRN (4096, 32) | |(cos, sin)| baris 0 = 1.3466
partial 0,5: tabel (32, 4) | dimensi 8..15 utuh: True
```

## code/baca_config.py — [dijalankan]

```text
openai-community/gpt2                          terlatih absolut                   max_pos 1024 | 
google-bert/bert-base-uncased                  terlatih absolut                   max_pos 512 | 
google-t5/t5-small                             bias relatif, 32 bucket            max_pos 512 | 
bigscience/bloom-560m                          ALiBi                              max_pos None | 
EleutherAI/gpt-neox-20b                        RoPE                               max_pos 2048 | theta 10000 | rot_dim 24 | lam_max 29.164 | partial 0.25
mistralai/Mistral-7B-v0.1                      RoPE                               max_pos 32768 | theta 10000.0 | rot_dim 128 | lam_max 54.410
unsloth/Meta-Llama-3.1-8B                      RoPE                               max_pos 131072 | theta 500000.0 | rot_dim 128 | lam_max 2.559.196 | skala llama3 ×8 (L_orig 8192, factor×L_orig ≠ max_pos)
Qwen/Qwen2.5-7B                                RoPE                               max_pos 131072 | theta 1000000.0 | rot_dim 128 | lam_max 5.063.256
deepseek-ai/DeepSeek-V3                        RoPE                               max_pos 163840 | theta 10000 | rot_dim 64 | lam_max 47.117 | skala yarn ×40 (L_orig 4096, factor×L_orig = max_pos)
microsoft/Phi-4-mini-instruct                  RoPE                               max_pos 131072 | theta 10000.0 | rot_dim 96 | lam_max 51.862 | partial 0.75
unsloth/Llama-4-Scout-17B-16E-Instruct         RoPE + 12/48 layer NoPE            max_pos 10485760 | theta 500000.0 | rot_dim 128 | lam_max 2.559.196 | skala llama3 ×16 (L_orig 8192, factor×L_orig ≠ max_pos)
Qwen/Qwen3-8B                                  RoPE                               max_pos 40960 | theta 1000000 | rot_dim 128 | lam_max 5.063.256
mistralai/Mistral-Small-3.2-24B-Instruct-2506  RoPE                               max_pos 131072 | theta 1000000000.0 | rot_dim 128 | lam_max 4.545.219.575
HuggingFaceTB/SmolLM3-3B                       RoPE + 9/36 layer NoPE             max_pos 65536 | theta 5000000.0 | rot_dim 128 | lam_max 24.687.577
moonshotai/Kimi-K2-Instruct                    RoPE                               max_pos 131072 | theta 50000.0 | rot_dim 64 | lam_max 224.030 | skala yarn ×32 (L_orig 4096, factor×L_orig = max_pos)
openai/gpt-oss-20b                             RoPE                               max_pos 131072 | theta 150000 | rot_dim 64 | lam_max 649.409 | skala yarn ×32 (L_orig 4096, factor×L_orig = max_pos)
Qwen/Qwen3.5-0.8B                              RoPE                               max_pos 262144 | theta 10000000 | rot_dim 64 | lam_max 37.969.062 | partial 0.25
google/gemma-4-31B-it                          RoPE                               max_pos 262144 | theta 1000000.0 | rot_dim 128 | lam_max 188 | skala proportional | partial 0.25
deepseek-ai/DeepSeek-V4-Flash                  RoPE                               max_pos 1048576 | theta 10000 | rot_dim 64 | lam_max 47.117 | skala yarn ×16 (L_orig 65536, factor×L_orig = max_pos)
MiniMaxAI/MiniMax-M3                           RoPE                               max_pos 1048576 | theta 5000000 | rot_dim 64 | lam_max 19.400.238 | partial 0.5
moonshotai/Kimi-K3                             NoPE di layer MLA (mla_use_nope)   max_pos 1048576 | 
mistralai/Mistral-Large-4-1T-A52B              RoPE + 18/72 layer NoPE            max_pos 1048576 | theta 10000.0 | rot_dim 64 | lam_max 47.117 | skala yarn ×2048 (L_orig 512, factor×L_orig = max_pos)
zai-org/GLM-5.4                                RoPE                               max_pos 1048576 | theta 8000000 | rot_dim 64 | lam_max 30.587.804
Qwen/Qwen4-35B-A3B                             RoPE                               max_pos 1048576 | theta 10000000 | rot_dim 64 | lam_max 37.969.062 | partial 0.25

AutoConfig gpt-oss-20b: GptOssConfig | rope_parameters = {'beta_fast': 32.0, 'beta_slow': 1.0, 'factor': 32.0, 'original_max_position_embeddings': 4096, 'rope_type': 'yarn', 'truncate': False, 'rope_theta': 150000}
hasattr(config, 'rope_theta') = False | rope_scaling is rope_parameters: True
```

## code/analisis_wpe_gpt2.py — [dijalankan]

```text
wpe.weight: (1024, 768) | revisi 607a30d783dfa663caf39e06633721c8d4cfcd7e
varians dijelaskan PC1–PC10: [0.33411, 0.3235, 0.24628, 0.03485, 0.01949, 0.01038, 0.00755, 0.00684, 0.00466, 0.00337]
3 PC = 0.9039 | 10 PC = 0.9910 | tanpa posisi 0, 3 PC = 0.9106
pergantian tanda PC1, PC2, PC3 sepanjang 1024 posisi: [7, 7, 1]
  koordinat pos    0: [0.4448, 0.991, 3.1319]
  koordinat pos    1: [0.1455, 0.0061, 2.4226]
  koordinat pos  100: [2.1211, 0.7713, 1.9667]
  koordinat pos  512: [1.3301, 2.831, -0.5971]
  koordinat pos  768: [0.463, -3.1413, -0.8899]
  koordinat pos 1023: [-0.0358, -0.0178, -0.0824]
norma: pos 0 9.876 | pos 1 5.192 | pos 2 4.585 | median 3.372 | pos 1020 3.887 | pos 1023 0.118 (minimum di pos 1023)
cosine: (100,101) 0.9990 | (100,110) 0.9844 | (100,200) 0.3505 | (100,500) 0.3085 | (100,1000) -0.4120 | (0,16) 0.4068 | (96,112) 0.9619 | (96,608) 0.4489
rata-rata cosine menurut jarak (pos ≥ 1): 1: 0.9978 | 10: 0.9874 | 20: 0.9608 | 50: 0.8181 | 100: 0.4712 | 200: -0.2221 | 400: -0.1703 | 800: -0.6695
pembanding PE sinusoidal d = 768: 3 PC = 0.2565 | PC1–PC3 [0.13, 0.0756, 0.0509] | komponen untuk 90% varians: 137 (GPT-2: 3)
aset ditulis: assets/models/gpt2-wpe.js | 145.998 byte | sha256 isi 2ed92e01dab8b057… | galat cos int8 maks 0.0039
```

## project/llm_mini/rope.py — [dijalankan]

Berkas proyek milik M11. Uji lengkapnya `code/uji_rope_proyek.py` (di atas). Uji cepat bawaan dari folder `project/`:

```bash
cd project
..\.work\venv\Scripts\python.exe -m llm_mini.rope
```

```text
θ head 8 (model 260K): [1.0, 0.1, 0.01, 0.001]
perubahan norma maks: 9.220743502069695e-08
```

Perubahan norma 9,2·10⁻⁸ di uji cepat ini berasal dari tabel cos/sin yang dihitung dalam float32 lalu dipakai pada
vektor float64 (cos² + sin² ≠ 1 tepat di float32). Uji norma float64 murni ada di `code/rope.py` (1,8·10⁻¹⁵).

## Catatan terhadap catatan riset R11

- R11 §2.2 menulis "komponen pasangan ke-0 untuk pos 50 sama dengan pasangan ke-1 untuk pos 5". Indeksnya terbalik:
  `pe_sinusoidal.py` menunjukkan **pasangan 1 di pos 50 = pasangan 0 di pos 5** (50 · 0,1 = 5 · 1), sedangkan
  pasangan 0 di pos 50 ≠ pasangan 1 di pos 5.
- Paritas dengan `apply_rotary_pos_emb` transformers di sini eksak (galat 0), bukan ±2·10⁻⁷ seperti di R11 §4.7,
  karena `llm_mini.rope` memakai tabel float32 dan urutan operasi yang sama dengan `LlamaRotaryEmbedding`.
- Perubahan norma float64 terukur 1,8·10⁻¹⁵ (50 vektor acak, m sampai 100.000); R11 melaporkan 8,9·10⁻¹⁶ untuk satu
  vektor dengan implementasi numpy lain. Keduanya sebatas presisi float64.
- Pembanding baru (tidak ada di R11): PCA PE sinusoidal d = 768 untuk posisi 0–1023 hanya menjelaskan 25,65% varians
  di 3 komponen dan butuh 137 komponen untuk 90% (GPT-2: 3 komponen).
