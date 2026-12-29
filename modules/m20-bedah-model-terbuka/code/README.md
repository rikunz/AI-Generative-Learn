# M20 · Kode pendamping: bedah model terbuka dari berkas resmi

Semua angka di halaman M20 berasal dari skrip di folder ini. Tidak ada training dan tidak ada bobot yang diunduh:
yang diambil hanya `config.json` (beberapa KB), metadata API Hugging Face, dan header safetensors lewat HTTP range.
Semua skrip berlabel **[dijalankan]**: hitungan non-neural dan metadata, keluaran di bawah adalah keluaran nyata.

## Lingkungan

- Python `.work/venv/Scripts/python.exe` (3.12, CPU): transformers 5.27.1, huggingface_hub 2.8.0, torch 2.16.0+cpu.
- `HF_HOME` = `.work/cache/hf` (diatur otomatis oleh venv kursus); permintaan anonim, tanpa token HF.
- Jalankan dari folder ini. Di Windows set `PYTHONIOENCODING=utf-8` bila keluaran dialirkan ke berkas.

```bash
cd "modules/m20-bedah-model-terbuka/code"
PY="../../../.work/venv/Scripts/python.exe"
```

## Daftar berkas

| Berkas | Isi | Jaringan | Label |
|---|---|---|---|
| `unduh_config.py` | config + `model_info` (+ ringkasan header dengan `--header`) untuk 23 checkpoint → `konfig/` | ya | [dijalankan] |
| `_bedah.py` | pembantu bersama: baca `konfig/`, aturan hitung logis, `cek()` (assert yang mencetak `OK`) | tidak | — |
| `info_tanpa_bobot.py` | contoh Bagian 20.1: config dan metadata SmolLM2-135M tanpa bobot | ya | [dijalankan] |
| `autoconfig_demo.py` | `AutoConfig`: field yang ditulis ulang dan tiga kegagalan | ya | [dijalankan] |
| `rumus_dasar.py` | rumus gaya Llama dan GPT-2 vs `safetensors.total` | tidak | [dijalankan] |
| `header_logis.py` | aturan hitung logis API (FP4 ×2, skala dibuang, skalar 0) pada empat repo | tidak | [dijalankan] |
| `bedah_gpt2.py` | GPT-2 small langkah demi langkah, buffer mask | tidak | [dijalankan] |
| `bedah_smollm2.py` | SmolLM2-135M; Llama 3.1 8B vs Mistral 7B v0.3 | tidak | [dijalankan] |
| `bedah_gpt_oss_20b.py` | MoE, bias, sink, MXFP4 (header fisik vs API logis) | tidak | [dijalankan] |
| `bedah_qwen4_35b_a3b.py` | hibrida 2026 dari header: tabel n-gram, MTP, vision | tidak | [dijalankan] |
| `bedah_deepseek_v4_flash.py` | flagship MIT dari header: CSA/HCA, mHC, buffer hash, MTP | tidak | [dijalankan] |
| `bedah_kimi_k3.py` | flagship dengan informasi terbatas (config + dtype API) | tidak | [dijalankan] |
| `bedah_olmoe.py` | kunci Latihan 20.1 | tidak | [dijalankan] |
| `bedah_qwen38_27b.py` | contoh bedah lengkap Qwen3.8-27B (dikutip M04) | tidak | [dijalankan] |
| `hash_ngram_inti.py` | potongan hash n-gram Qwen4 di halaman | tidak | [dijalankan] |
| `hash_ngram_qwen4.py` | uji paritas hash: replika Python vs kode resmi (dua tingkat) | tidak | [dijalankan] |
| `uji_inspect_config.py` | uji berkas proyek `project/llm_mini/inspect_config.py` | tidak | [dijalankan] |
| `konfig/*.json` | cache hasil `unduh_config.py` (25 Des 2026): config mentah, total dan dtype API, lisensi, sha | — | data |

Skrip tanpa jaringan membaca `konfig/`, jadi bisa dijalankan ulang offline. Sha commit di `konfig/` sama dengan
yang dicatat aset `konfig-model` (`assets/models/konfig-model.NOTICE.md`).

## 1. Ambil config dan metadata (`unduh_config.py`)

```bash
$PY unduh_config.py --header
```

Dijalankan 25 Des 2026 dalam dua bagian karena batas waktu 10 menit per perintah (bagian kedua:
`--ids deepseek-v4-flash,kimi-k3,minimax-m3,mistral-large-4,glm-5.4,qwen4-35b-a3b,deepseek-v4.1-flash-1214,nemotron-cascade-3-30b-a3b,qwen3.8-27b --header`,
579,7 detik). Bilah progres `Parse safetensors files` dan peringatan "unauthenticated requests" dihapus dari salinan ini.

```text
id                             safetensors.total  lisensi            gated  sha
gpt2-small                           137,022,720  mit                False  607a30d
                             header: 160 tensor, fisik per dtype {'F32': 137022720}
mixtral-8x7b                      46,702,792,704  apache-2.0         False  fc7ac94
mistral-7b-v0.3                    7,248,023,552  apache-2.0         False  caa1feb
llama-3.1-8b                       8,030,261,248  llama3.1           manual d04e592
olmoe-1b-7b                        6,919,161,856  apache-2.0         False  6d84c48
smollm2-135m                         134,515,008  apache-2.0         False  93efa2f
deepseek-v3                      684,489,845,504  None               False  e815299
qwen3-0.6b                           751,632,384  apache-2.0         False  c1899de
                             header: 311 tensor, fisik per dtype {'BF16': 751632384}
qwen3-30b-a3b                     30,532,122,624  apache-2.0         False  ad44e77
kimi-k2-instruct               1,026,408,235,864  other/modified-mit False  fd1984e
                             header: 139,644 tensor, fisik per dtype {'F32': 62518232, 'BF16': 2514970968, 'F8_E4M3': 1023893241856}
gpt-oss-20b                       20,914,757,184  apache-2.0         False  6cee5e8
                             header: 459 tensor, fisik per dtype {'BF16': 1804459584, 'U8': 10152345600}
qwen3.5-397b-a17b                403,397,928,944  apache-2.0         False  8472618
gemma-4-31b-it                    31,273,088,876  apache-2.0         False  842da37
gemma-4-e2b-it                     5,123,178,051  apache-2.0         False  4adf157
                             header: 2,011 tensor, fisik per dtype {'BF16': 5123178979}
deepseek-v4-flash                290,944,616,402  mit                False  60d8d70
                             header: 69,187 tensor, fisik per dtype {'F32': 36168018, 'BF16': 1415259264, 'F8_E8M0': 8858737664, 'F8_E4M3': 6023020544, 'I8': 141733920768, 'I64': 2327040}
kimi-k3                        2,779,931,837,184  other/kimi-k3      False  0352df4
minimax-m3                       427,040,140,160  other/minimax-community False  8f11016
mistral-large-4                             None  other/None         False  6c0166e
glm-5.4                          753,985,860,610  other/None         False  e123c58
qwen4-35b-a3b                     56,823,261,843  apache-2.0         False  c93e56b
                             header: 1,466 tensor, fisik per dtype {'BF16': 56823261808, 'I64': 35}
deepseek-v4.1-flash-1214         763,205,315,794  mit                False  1589eba
                             header: 96,085 tensor, fisik per dtype {'F32': 42307282, 'BF16': 1976441856, 'F8_E8M0': 23563015184, 'F8_E4M3': 204015223296, 'I8': 278585671680}
nemotron-cascade-3-30b-a3b        31,577,937,344  other/openmdw-1.1  False  382ac0c
qwen3.8-27b                       27,781,427,952  apache-2.0         False  3756181
                             header: 1,199 tensor, fisik per dtype {'BF16': 27781427952}
selesai 9 model dalam 579.7 detik; tanpa unduhan bobot
```

Catatan: `llama-3.1-8b` gated (`manual`), jadi config-nya dibaca dari mirror `unsloth/Meta-Llama-3.1-8B`, sedangkan
total dan lisensi dari repo resmi `meta-llama/Llama-3.1-8B`. `mistral-large-4` dirilis sebagai `consolidated.safetensors`,
sehingga API tidak memberi `safetensors`.

## 2. Metadata tanpa bobot (`info_tanpa_bobot.py`)

```bash
$PY info_tanpa_bobot.py
```

```text
str ['architectures', 'attention_bias', 'attention_dropout']
DryRunFileInfo 269060552 False
134515008 {'BF16': 134515008} apache-2.0 False 2024-10-31 00:46:04+00:00 93efa2f
```

## 3. `AutoConfig` (`autoconfig_demo.py`)

Tidak pernah memakai `trust_remote_code`. Keluaran yang dipotong 90 karakter memang dipotong oleh skrip.

```bash
$PY autoconfig_demo.py
```

```text
LlamaConfig {'rope_theta': 100000, 'rope_type': 'default'} False
GPT2Config n_inner = None | num_hidden_layers (alias n_layer) = 12
Qwen4MoeTextConfig 3 1234 ['linear_attention', 'linear_attention', 'linear_attention', 'indexed_attention']
meta-llama/Llama-3.1-8B OSError You are trying to access a gated repo. Make sure to have access to it at https://huggingfa
moonshotai/Kimi-K3 ValueError The repository moonshotai/Kimi-K3 contains custom code which must be executed to correctly
zai-org/GLM-5.4 ValueError The checkpoint you are trying to load has model type `glm_loop` but Transformers does not 
```

## 4. Rumus dasar (`rumus_dasar.py`)

```bash
$PY rumus_dasar.py
```

```text
smollm2-135m     per layer     3,540,096  total     134,515,008  API     134,515,008  selisih 0
llama-3.1-8b     per layer   218,112,000  total   8,030,261,248  API   8,030,261,248  selisih 0
mistral-7b-v0.3  per layer   218,112,000  total   7,248,023,552  API   7,248,023,552  selisih 0
qwen3-0.6b       per layer    15,730,944  total     596,049,920  API     751,632,384  selisih 155,582,464
gpt2-small       parameter 124,439,808 + buffer 12,582,912 = 137,022,720  API 137,022,720
```

## 5. Aturan hitung logis (`header_logis.py`)

```bash
$PY header_logis.py
```

```text
gpt-oss-20b        header    11,956,805,184  logis    20,914,757,184  API    20,914,757,184  cocok
deepseek-v4-flash  header   158,069,433,298  logis   290,944,616,402  API   290,944,616,402  cocok
gemma-4-e2b-it     header     5,123,178,979  logis     5,123,178,051  API     5,123,178,051  cocok  (tensor skalar: 928)
kimi-k2-instruct   header 1,026,470,731,056  logis 1,026,408,235,864  API 1,026,408,235,864  cocok
```

Aturan ini disimpulkan dari pencocokan (riset R20 §2.3), bukan dari dokumentasi resmi Hugging Face.

## 6. Skrip bedah

```bash
$PY bedah_gpt2.py
```

```text
GPT-2 small: V=50,257 T=1,024 d=768 L=12 n_inner=<tidak ada di berkas> -> d_ff=3,072  (sha 607a30d)
  OK  attention per blok = 4d^2 + 4d = 2,362,368
  OK  FFN per blok = 8d^2 + 5d = 4,722,432
  OK  satu blok = 12d^2 + 13d = 7,087,872
  wte (embedding token, tied dengan lm_head)              38,597,376   31.017%
  wpe (embedding posisi)                                     786,432    0.632%
  12 blok                                                 85,054,464   68.350%
  ln_f                                                         1,536    0.001%
  OK  total parameter = 124,439,808
  buffer h.N.attn.bias: 12 tensor berbentuk [1, 1, 1024, 1024] (mask causal)
  OK  buffer = L x T x T = 12,582,912
  OK  parameter + buffer = header = API = 137,022,720
```

```bash
$PY bedah_smollm2.py
```

```text
SmolLM2-135M: d=576 L=30 H=9 K=3 d_ff=1536 V=49,152 tied=True
  P_attn = 331,776 + 221,184 + 331,776 = 884,736
  OK  per layer = 3,540,096
  OK  total = safetensors.total API = 134,515,008

Llama 3.1 8B vs Mistral 7B v0.3
  blok identik: hidden_size, num_hidden_layers, num_attention_heads, num_key_value_heads, intermediate_size sama
  OK  per layer (keduanya) = 218,112,000
  OK  Llama 3.1 8B total = API = 8,030,261,248
  OK  Mistral 7B v0.3 total = API = 7,248,023,552
  OK  selisih = (V_a - V_b) x d x 2 = 782,237,696
  beda architectures            ['LlamaForCausalLM']                       | ['MistralForCausalLM']
  beda attention_bias           False                                      | <tidak ada>
  beda bos_token_id             128000                                     | 1
  beda eos_token_id             128001                                     | 2
  beda head_dim                 128                                        | <tidak ada>
  beda max_position_embeddings  131072                                     | 32768
  beda mlp_bias                 False                                      | <tidak ada>
  beda model_type               llama                                      | mistral
  beda pad_token_id             128004                                     | <tidak ada>
  beda pretraining_tp           1                                          | <tidak ada>
  beda rope_scaling             {'factor': 8.0, 'high_freq_factor': 4.0, ' | <tidak ada>
  beda rope_theta               500000.0                                   | 1000000.0
  beda sliding_window           <tidak ada>                                | None
  beda vocab_size               128256                                     | 32768
  config Llama dibaca dari mirror unsloth/Meta-Llama-3.1-8B (unsloth_fixed=True); total & lisensi dari meta-llama/Llama-3.1-8B (gated=manual)
```

```bash
$PY bedah_gpt_oss_20b.py
```

```text
gpt-oss-20b: d=2880 L=24 H=64 K=8 d_h=64 E=32 top-4 d_e=2880 V=201,088  (sha 6cee5e8)
  layer_types: ['sliding_attention', 'full_attention', 'sliding_attention', 'full_attention'] ... sliding_window=128
  OK  attention + bias per layer = 26,550,080
  OK  satu expert (gate_up + down + bias) = 24,891,840
  OK  per layer = 823,186,976
  OK  total = safetensors.total API = 20,914,757,184
  OK  aktif (tanpa embedding masukan) = 3,608,307,264
  aktif dengan embedding masukan: 4,187,440,704
  rumus tanpa bias dan sink: 20,907,927,360  (kurang 6,829,824)
  nilai FP4 logis (bobot expert)                      19,110,297,600
  OK  byte blok = nilai / 2 (dua nilai 4-bit per byte) = 9,555,148,800
  OK  byte skala = nilai / 32 (1 skala per blok 32) = 597,196,800
  OK  U8 header = blok + skala = 10,152,345,600
  OK  BF16 header = BF16 API = 1,804,459,584
  OK  tensor *bias + sinks di header = 6,829,824
  header fisik total 11,956,805,184 vs API logis 20,914,757,184
  memori bobot ~ 19,110,297,600 x 0,53125 B + 1,804,459,584 x 2 B = 13.76 GB
```

```bash
$PY bedah_qwen4_35b_a3b.py
```

```text
Qwen4-35B-A3B (sha c93e56b): d=2048 L=40 E=256 top-8 V=248,320
  expert routed                                       32,212,254,720   56.688%
  tabel n-gram                                        20,480,458,752   36.042%
  Gated DeltaNet (30 layer)                            1,011,553,920    1.780%
  MTP (1 layer)                                          858,624,768    1.511%
  lm_head (untied)                                       508,559,360    0.895%
  embedding token                                        508,559,360    0.895%
  vision encoder                                         446,571,248    0.786%
  residual bergerbang (4 cabang)                         343,023,616    0.604%
  Qwen Sparse Attention (10 layer)                       272,634,880    0.480%
  shared expert (+ gerbang)                              125,911,040    0.222%
  proyeksi & gerbang n-gram                               21,028,864    0.037%
  router                                                  20,971,520    0.037%
  indexer sparse attention                                13,109,760    0.023%
  BUFFER konstanta hash n-gram (I64)                              35    0.000%
  OK  jumlah komponen = safetensors.total API = 56,823,261,843
  16 kepala prima: 10,000,019 ... 10,000,339; jumlah 160,003,086 baris -> dipad ke kelipatan 512: 160,003,584
  128 shard x 1,250,028 baris x 128 dimensi; disuntikkan di layer [2]
  OK  tabel n-gram = baris x dimensi = 20,480,458,752
  OK  backbone teks (tanpa n-gram, MTP, vision) ~ '35B' = 35,016,578,176
  OK  aktif per token (tanpa lookup embedding/n-gram, MTP, vision) ~ '3B' = 3,323,425,920
  porsi tabel n-gram: 36.04% dari total tersimpan
```

```bash
$PY bedah_deepseek_v4_flash.py
```

```text
DeepSeek-V4-Flash (sha 60d8d70): d=4096 L=43 E=256+1 top-6 hash=3
  compress_ratios: 44 entri untuk 43 layer -> rasio 0: 2, 4: 21, 128: 20; entri terakhir (MTP) = 0
  header fisik per dtype: {'BF16': 1415259264, 'F32': 36168018, 'F8_E8M0': 8858737664, 'F8_E4M3': 6023020544, 'I8': 141733920768, 'I64': 2327040}
  expert routed (FP4)                                277,025,390,592   95.216%
  MTP (1 layer)                                        6,610,048,891    2.272%
  attention (1 KV head laten)                          4,599,123,136    1.581%
  shared expert                                        1,082,130,432    0.372%
  embedding token                                        529,530,880    0.182%
  lm_head (untied)                                       529,530,880    0.182%
  kompresor KV (CSA/HCA)                                 261,464,576    0.090%
  indexer (layer CSA)                                    225,730,176    0.078%
  router (+ bias koreksi)                                 45,099,008    0.016%
  mHC (hyper-connection)                                  33,884,439    0.012%
  BUFFER tabel hash token->expert (I64)                    2,327,040    0.001%
  norm                                                       356,352    0.000%
  OK  total logis = safetensors.total API = 290,944,616,402
  skala kuantisasi F8_E8M0 (tidak dihitung API): 8,858,737,664
  OK  I8 logis = 2 x I8 header = 283,467,841,536
  OK  buffer tid2eid = 3 x 129.280 x 6 = 2,327,040
  OK  MTP = 6,610,048,891
  OK  model utama (vendor: '284B') = 284,334,567,511
  OK  aktif (tanpa lookup embedding/hash, tanpa MTP; vendor: '13B') = 13,270,101,591
  byte fisik dari header: 159,609,485,896
```

```bash
$PY bedah_kimi_k3.py
```

```text
Kimi K3 (sha 0352df4, lisensi other/kimi-k3): L=93 d=7168 H=96 V=163,840
  mixer: 69 KDA + 24 attention penuh (MLA, kv_lora_rank=512)
  FFN: 1 dense (intermediate 33,792) + 92 MoE: 896 expert top-16 + 2 shared, d_e=3,072, dimensi laten 3,584, aktivasi 'situ'
  num_nextn_predict_layers = 0 (tidak ada MTP di checkpoint)
  OK  jumlah dtype API = safetensors.total = 2,779,931,837,184
  OK  92 x 896 x 3 x 3584 x 3072 = U8 API = 2,722,740,830,208
  -> seluruh bobot 4-bit (U8 logis) adalah expert routed
  PERKIRAAN aktif: 16 x 92 x 33,030,144 + (BF16 + F32 - embedding 1,174,405,120 - vision ~401M) = 104,235,973,824
  asumsi: semua bobot BF16/F32 selain embedding masukan dan vision aktif per token (kartu: 104B)
  TIDAK bisa dipastikan tanpa header: pembagian 57,179,884,544 BF16 antara KDA, MLA, shared expert,
  proyeksi laten, router, dan vision encoder.
```

```bash
$PY bedah_olmoe.py
```

```text
(b) field: d=2048 L=16 H=16 K=16 (MHA) E=64 top-8 d_e=1024 V=50,304 tied=False
(c) menara: 16 x [attention penuh MHA + MoE 64/8]
(d) per layer: attention 16,777,216 + QK-norm 4,096 + router 131,072 + 64 expert x 6,291,456 + norm 4,096
  OK  per layer = 419,569,664
  OK  (e) total = safetensors.total API = 6,919,161,856
  OK  (f) aktif tanpa embedding masukan = 1,178,994,688
    aktif dengan embedding masukan: 1,282,017,280
  OK  jebakan: tanpa QK-norm hitungan kurang = 6,919,096,320
```

```bash
$PY bedah_qwen38_27b.py
```

```text
Qwen3.8-27B (sha 3756181): d=5120 L=64 (48 linear + 16 full) V=248,320 d_ff=17,408 tied=False
  FFN SwiGLU (64 layer)                               17,112,760,320   61.598%  = rumus
  Gated DeltaNet (48 layer)                            5,562,051,072   20.021%  = rumus
  attention penuh (16 layer)                           1,677,729,792    6.039%  = rumus
  lm_head (untied)                                     1,271,398,400    4.576%  = rumus
  embedding token                                      1,271,398,400    4.576%  = rumus
  vision encoder                                         460,730,096    1.658%
  MTP (1 layer)                                          424,699,392    1.529%  = rumus
  norm                                                       660,480    0.002%  = rumus
  OK  rumus embedding token = header = 1,271,398,400
  OK  rumus lm_head (untied) = header = 1,271,398,400
  OK  rumus attention penuh (16 layer) = header = 1,677,729,792
  OK  rumus Gated DeltaNet (48 layer) = header = 5,562,051,072
  OK  rumus FFN SwiGLU (64 layer) = header = 17,112,760,320
  OK  rumus norm = header = 660,480
  OK  rumus MTP (1 layer) = header = 424,699,392
  OK  total = safetensors.total API = 27,781,427,952
  per layer: attention penuh 104,858,112; Gated DeltaNet 115,876,064; FFN 267,386,880
  unembedding = 1,271,398,400 = 4.75 x satu FFN
  porsi FFN 61.6% dari total (total termasuk vision encoder)
```

## 7. Hash n-gram Qwen4

```bash
$PY hash_ngram_inti.py
```

```text
10000019 10000339 160003584 [23703573157769, 20109073645365, 8052911324071]
61595153280803128 40251242644188208 [234253, 12936375, 27259071] [81494330, 91840552, 103052658]
```

`hash_ngram_qwen4.py` menguji replika Python murni (yang sama dengan replika `BigInt` di lab browser) terhadap kode
resmi di dua tingkat. Tingkat kedua memanggil `forward` kelas `Qwen4MoeTextNGramEmbedding` dengan `nn.Embedding`
diganti sementara oleh modul yang mengembalikan indeks baris, sehingga tabel 160.003.584 × 128 tidak pernah dialokasikan.

```bash
$PY hash_ngram_qwen4.py
```

```text
ukuran kepala: 10000019 ... 10000339 | total 160003086 -> dipad 160003584
pengali: [23703573157769, 20109073645365, 8052911324071]
token (t, t-1, t-2) = (1000, 2000, 3000)
  campuran bigram : 61595153280803128
  campuran trigram: 40251242644188208
  baris kepala 0-2 (bigram) : [234253, 12936375, 27259071]
  baris kepala 8-10 (trigram): [81494330, 91840552, 103052658]
  maks t * a untuk t = V - 1: 5886047582964040311 < 2^63 = 9223372036854775808
replika Python = kode resmi untuk 2.000 triple token acak: OK
kelas resmi: seed 1234 (default kelas), EOS 248044, baris terpad 160,003,584 x 128
  forward resmi, posisi terakhir = vektor uji; posisi pertama memakai EOS sebagai t-1 dan t-2: OK
replika Python = forward kelas resmi untuk 3,200 posisi (200 urutan acak x 16 token): OK
```

Temuan dari kode: pengali dibatasi `((1 << 63) - 1) // vocab_size`, jadi untuk token yang sah `t * a` tidak pernah
melampaui int64 (baris "maks t * a" di atas). JavaScript tetap butuh `BigInt` karena nilainya melampaui 2^53.

## 8. Berkas proyek `llm_mini.inspect_config`

```bash
$PY uji_inspect_config.py
```

```text
  OK  gpt2-small         total       124,439,808  tersimpan       137,022,720
  OK  smollm2-135m       total       134,515,008  tersimpan       134,515,008
  OK  llama-3.1-8b       total     8,030,261,248  tersimpan     8,030,261,248
  OK  mistral-7b-v0.3    total     7,248,023,552  tersimpan     7,248,023,552
  OK  qwen3-0.6b         total       596,049,920  tersimpan       596,049,920
  OK  mixtral-8x7b       total    46,702,792,704  tersimpan    46,702,792,704  aktif 12,748,853,248
  OK  olmoe-1b-7b        total     6,919,161,856  tersimpan     6,919,161,856  aktif 1,178,994,688
  OK  qwen3-30b-a3b      total    30,532,122,624  tersimpan    30,532,122,624  aktif 3,041,867,776
  OK  gpt-oss-20b        total    20,914,757,184  tersimpan    20,914,757,184  aktif 3,608,307,264
  OK  deepseek-v3        total   682,636,487,424  tersimpan   684,489,845,504  aktif 36,625,618,432
  OK  kimi-k2-instruct   total 1,026,408,232,448  tersimpan 1,026,408,232,448  aktif 31,687,095,808
  OK  deepseek-v3 model utama tanpa MTP = 671,026,419,200
  OK  stories260K total 260,032
  OK  qwen4-35b-a3b               mixer {'linear': 30, 'sparse': 10}  ffn {'moe': 40}  (total: rumus tidak tersedia)
  OK  deepseek-v4-flash           mixer {'compressed': 20, 'local': 2, 'sparse': 21}  ffn {'moe': 40, 'moe-hash': 3}  (total: rumus tidak tersedia)
  OK  kimi-k3                     mixer {'full': 24, 'linear': 69}  ffn {'dense': 1, 'moe': 92}  (total: rumus tidak tersedia)
  OK  nemotron-cascade-3-30b-a3b  mixer {'full': 6, 'linear': 23}  ffn {'moe': 23}  (total: rumus tidak tersedia)
  OK  gpt-oss-20b                 mixer {'full': 12, 'local': 12}  ffn {'moe': 24}
semua uji lolos (11 model acuan + stories260K + 5 pola) dalam 0.02 detik
```

Dua selisih yang sengaja tidak ditebak `inspect_config` karena hanya terlihat di header: `lm_head` tersimpan ganda
Qwen3-0.6B (+155.582.464, API 751.632.384) dan buffer `inv_freq` Kimi K2 (+3.416, API 1.026.408.235.864).

CLI dari folder `project/`:

```bash
cd ../../../project
../.work/venv/Scripts/python.exe -m llm_mini.inspect_config ../modules/m20-bedah-model-terbuka/code/konfig/gpt-oss-20b.json
```

```text
../modules/m20-bedah-model-terbuka/code/konfig/gpt-oss-20b.json  family=gpt_oss  model_type=gpt_oss  L=24  d=2880  V=201088  tied=False
  mixer {'full': 12, 'local': 12}  ffn {'moe': 24}
  embedding token                  579,133,440
  norm                                 141,120
  attention                        637,201,920
  sink                                   1,536
  router                             2,212,608
  experts                       19,116,933,120
  lm_head                          579,133,440
  = total parameter             20,914,757,184
  aktif per token (tanpa embedding masukan, tanpa MTP): 3,608,307,264
```

## Yang tidak dijalankan

Tidak ada. Modul ini tidak melatih apa pun dan tidak memuat bobot model; semua skrip di atas dijalankan penuh di CPU
pada 25 Des 2026.
