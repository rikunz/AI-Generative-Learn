# M19 · Kode pendamping — Mixture of Experts

Semua skrip dijalankan dari folder modul `modules/m19-mixture-of-experts/` dengan Python venv kursus
(`..\..\.work\venv\Scripts\python.exe`, Python 3.12, torch 2.16.0+cpu, transformers 5.27.1, numpy 2.5.5, safetensors 0.8.0).
**Tidak ada training sungguhan.** Keluaran di bawah adalah keluaran nyata pada mesin pembuat kursus (i7-12700H, CPU, 4 thread),
25 Desember 2026. Waktu adalah waktu dinding termasuk impor dan antrean slot torch (satu mesin, beban paralel); pesan
`[antrean] menunggu slot torch…` dari venv kursus bukan error dan dihapus dari keluaran di bawah.

| Berkas | Tingkat verifikasi | Isi | Waktu |
|---|---|---|---|
| `moe_dari_nol.py` | [dijalankan] | semua contoh angka modul: router 4 expert top-2, varian (gpt-oss, tanpa normalisasi, sigmoid, bias), aux loss Switch dan konvensi transformers, z-loss, langkah bias, kombinatorik, expert per batch, kunci Latihan 19.1 | < 1 s |
| `hitung_aktif.py` | [dijalankan] | total dan aktif 17 model dari config resmi, dicocokkan dengan `safetensors.total` (14 cocok persis); cek dtype expert routed 4 model 2026; opsi `--online` | < 1 s (online ±2 s) |
| `buat_tabel_moe.py` | [dijalankan] | mengemas aset `assets/models/tabel-moe.js` dari sidecar riset + keluaran `hitung_aktif.py` | < 1 s |
| `ekstrak_routing.py` | [dijalankan] | inferensi CPU `HuggingFaceTB/nanowhale-100m` dengan forward tulis-ulang (tanpa `trust_remote_code`), routing 20 kalimat, statistik kategori, uji permutasi; dibandingkan dengan aset `nanowhale-artefak` | ±10 s + muat bobot |
| `cek_kategori.py` | [dijalankan] | uji ketahanan: NMI dengan penanda "kata benda" yang diperbaiki | ±8 s |
| `moe_mini_introspeksi.py` | [introspeksi] | model MoE mini berbobot acak dari config (Mixtral, Qwen3-MoE, DeepSeek-V3, gpt-oss): kelas router/expert, shape, `router_logits`, `aux_loss`, signature | ±9 s |
| `uji_moe.py` | [smoke] uji + smoke training ≤ 60 dtk pada data mainan | uji `project/llm_mini/moe.py` (kesetaraan, bias, aux loss, gradien, hitung parameter) lalu smoke training tiga mode penyeimbang | ±14 s |
| `data/konfig_moe.json` | data | config.json dan metadata API Hugging Face 20 model, diunduh riset M19 24 Des 2026, disalin apa adanya (field `config`, `safetensors`, `sha`, `createdAt`, lisensi) | — |

Proyek benang merah: `project/llm_mini/moe.py` (pemilik M19) diuji `uji_moe.py`; blok `__main__`-nya menjalankan smoke yang sama
(lihat bagian terakhir).

## moe_dari_nol.py

```bash
..\..\.work\venv\Scripts\python.exe code\moe_dari_nol.py
```

```text
== 1. Satu token, 4 expert, top-2 (softmax, dinormalisasi ulang) ==
logit z      : [0.7 0.5 0.  0.6]
softmax p    : [0.3105 0.2543 0.1542 0.281 ]  jumlah 1.0
top-2        : [0 3]  bobot g: [0.525 0.475]
E_i(x)       : [[1.0, 2.0], [2.0, 1.0], [2.0, 0.0], [0.0, 3.0]]
y = Σ g·E(x) : [0.525 2.475]

== 2. Varian bobot ==
softmax hanya atas 2 logit terpilih (gpt-oss): [0.525 0.475]
tanpa normalisasi (norm_topk_prob false, OLMoE): [0.3105 0.281 ]  jumlah 0.5915
sigmoid      : [0.6682 0.6225 0.5    0.6457]  top-2 [0 3]  bobot [0.5086 0.4914]
sigmoid + bias [0.  0.  0.2 0. ] → skor pemilihan [0.6682 0.6225 0.7    0.6457]  top-2 [2 0]  bobot (skor asli) [0.428 0.572]  y [1.428 1.144]

== 3. Aux loss Switch (α = 1, N = 4, 4 token) ==
seimbang          f=[0.25 0.25 0.25 0.25] P=[0.25 0.25 0.25 0.25]  top-1: 1.0000  top-2 (Σf=1): 1.0000  transformers top-2 (Σf=k): 2.0000
setengah          f=[0.5 0.5 0.  0. ] P=[0.45 0.45 0.05 0.05]  top-1: 1.8000  top-2 (Σf=1): 1.8000  transformers top-2 (Σf=k): 3.6000
runtuh            f=[1. 0. 0. 0.] P=[0.7 0.1 0.1 0.1]  top-1: 2.8000  top-2 (Σf=1): 1.6000  transformers top-2 (Σf=k): 3.2000
P seragam persis  f=[1. 0. 0. 0.] P=[0.25 0.25 0.25 0.25]  top-1: 1.0000  top-2 (Σf=1): 1.0000  transformers top-2 (Σf=k): 2.0000

== 4. Router z-loss, bias tanpa aux loss, MaxVio ==
logit [[1, 0, 0, 0], [0, 1, 0, 0]]: L_z = 3.0404   softmax baris 0 = [0.4754 0.1749 0.1749 0.1749]
logit [[10, 0, 0, 0], [0, 10, 0, 0]]: L_z = 100.0027   softmax baris 0 = [0.9999 0.     0.     0.    ]
logit [[11, 1, 1, 1], [1, 11, 1, 1]]: L_z = 121.0030   softmax baris 0 = [0.9999 0.     0.     0.    ]
beban [50, 30, 15, 5] → bias baru [-0.001 -0.001  0.001  0.001]  MaxVio 1.0

== 5. Kombinatorik dan expert yang terbangun per batch ==
C(16,2) = 120   C(64,8) = 4,426,165,368   C(896,16) ≈ 7.21e+33
Qwen3-30B-A3B (E 128, k 8), batch  1 token: ≈ 8.0 expert terpakai (routing acak seragam)
Qwen3-30B-A3B (E 128, k 8), batch 16 token: ≈ 82.4 expert terpakai (routing acak seragam)
Qwen3-30B-A3B (E 128, k 8), batch 64 token: ≈ 125.9 expert terpakai (routing acak seragam)

== Latihan 19.1: x = [2, -1] ==
logit [ 0.9 -1.   0.5 -0.3]  softmax [0.4715 0.0705 0.316  0.142 ]  top-2 [0 2]  bobot [0.5987 0.4013]
sigmoid [0.7109 0.2689 0.6225 0.4256]  top-2 [0 2]  bobot [0.5332 0.4668]  | + bias e1 0,3 → skor pilih [0.7109 0.5689 0.6225 0.4256]  top-2 [0 2]  bobot [0.5332 0.4668]
```

Catatan: contoh bias memakai `b = [0; 0; 0,2; 0]` dari teks riset R19 §2.2 (pilihan berubah menjadi {e2, e0}). Sidecar riset
menyimpan vektor uji lain, `b = [0; 0; 0; 0,25]`, yang tidak mengubah himpunan expert terpilih (hanya urutannya), jadi tidak dipakai.

## hitung_aktif.py

```bash
..\..\.work\venv\Scripts\python.exe code\hitung_aktif.py
```

```text
sumber config: konfig_moe.json (diunduh riset M19, 2026-12-24)
model                                       E   k       total hitung  safetensors.total  selisih  aktif +emb aktif -emb     k/E aktif/total  routed
Mixtral-8x7B-v0.1                           8   2     46,702,792,704     46,702,792,704        0    12.880B   12.749B  25.00%      27.58%   96.6%
Mixtral-8x22B-v0.1                          8   2    140,620,634,112    140,620,634,112        0    39.152B   38.955B  25.00%      27.84%   96.2%
deepseek-moe-16b-base                      64   6     16,375,728,128     16,375,728,128        0     2.829B    2.619B   9.38%      17.27%   91.3%
Qwen1.5-MoE-A2.7B                          60   4     14,315,784,192     14,315,784,192        0     2.689B    2.378B   6.67%      18.78%   87.0%
DeepSeek-V2                               160   6    235,741,434,880    235,741,434,880        0    21.376B   20.852B   3.75%       9.07%   94.5%
DeepSeek-V2-Lite                           64   6     15,706,484,224     15,706,484,224        0     2.661B    2.451B   9.38%      16.94%   91.6%
OLMoE-1B-7B-0924                           64   8      6,919,161,856      6,919,161,856        0     1.282B    1.179B  12.50%      18.53%   93.1%
DeepSeek-V3                               256   8    684,489,845,504    684,489,845,504        0    37.552B   36.626B   3.12%       5.60%   97.4%
Qwen3-30B-A3B                             128   8     30,532,122,624     30,532,122,624        0     3.353B    3.042B   6.25%      10.98%   95.0%
Qwen3-235B-A22B                           128   8    235,093,634,560    235,093,634,560        0    22.191B   21.568B   6.25%       9.44%   96.6%
Llama-4-Scout-17B-16E-Instruct             16   1    107,769,861,120    108,641,793,536 -871,932,416    17.173B   16.138B   6.25%      15.93%   89.7%
Llama-4-Maverick-17B-128E-Instruct        128   1    400,711,848,960    401,583,781,376 -871,932,416    17.185B   16.150B   0.78%       4.29%   96.5%
Kimi-K2-Instruct                          384   8  1,026,408,232,448  1,026,408,235,864   -3,416    32.862B   31.687B   2.08%       3.20%   98.9%
GLM-4.5                                   160   8    358,337,791,296    358,337,791,296        0    33.632B   32.856B   5.00%       9.53%   95.2%
gpt-oss-20b                                32   4     20,914,757,184     20,914,757,184        0     4.187B    3.608B  12.50%      20.02%   91.4%
gpt-oss-120b                              128   4    116,829,156,672    116,829,156,672        0     5.712B    5.133B   3.12%       4.89%   98.2%
granite-3.1-1b-a400m-base                  32   8      1,334,625,280      1,334,625,280        0     0.429B    0.378B  25.00%      32.12%   90.5%

Cek dtype metadata (jumlah parameter ber-dtype kuantisasi vs L_moe·E·3·d_e·f):
  gpt-oss-120b           U8=  114,661,785,600  36·128·3·2880·2880=  114,661,785,600  sama=True  porsi dari total=98.1%
  DeepSeek-V4-Pro        I8=1,572,763,336,704  62·384·3·7168·3072=1,572,763,336,704  sama=True  porsi dari total=98.4%
  DeepSeek-V4-Flash      I8=  283,467,841,536  44·256·3·4096·2048=  283,467,841,536  sama=True  porsi dari total=97.4%
  Kimi-K3                U8=2,722,740,830,208  92·896·3·3584·3072=2,722,740,830,208  sama=True  porsi dari total=97.9%

17 model; selisih 0: 14; ditulis out/hitung_aktif.json
```

Selisih yang tersisa: Kimi K2 −3.416 parameter (≈ 3·10⁻⁹ relatif, tidak diselidiki); Llama 4 Scout dan Maverick sama-sama
−871.932.416 (tafsir riset: encoder vision yang tidak dihitung skrip). GLM-4.5 cocok persis bila bias koreksi (F32) dan modul MTP
(termasuk salinan embedding dan head) ikut dihitung. Kolom "aktif/total" di sini memakai hitungan termasuk embedding; angka
resmi vendor bisa memakai konvensi lain (lihat halaman modul).

Mode online mengunduh ulang config dan metadata (dicoba 25 Des 2026; ditulis ke `out/hitung_aktif_online.json` supaya data
aset tidak tertimpa). Di mesin pembuat, koneksi IPv6 Python ke huggingface.co macet tanpa error, jadi mode ini memaksa IPv4:

```bash
..\..\.work\venv\Scripts\python.exe code\hitung_aktif.py --online allenai/OLMoE-1B-7B-0924 mistralai/Mixtral-8x7B-v0.1 deepseek-ai/DeepSeek-V3
```

```text
sumber config: unduhan baru huggingface.co
model                                       E   k       total hitung  safetensors.total  selisih  aktif +emb aktif -emb     k/E aktif/total  routed
OLMoE-1B-7B-0924                           64   8      6,919,161,856      6,919,161,856        0     1.282B    1.179B  12.50%      18.53%   93.1%
Mixtral-8x7B-v0.1                           8   2     46,702,792,704     46,702,792,704        0    12.880B   12.749B  25.00%      27.58%   96.6%
DeepSeek-V3                               256   8    684,489,845,504    684,489,845,504        0    37.552B   36.626B   3.12%       5.60%   97.4%

Cek dtype metadata (jumlah parameter ber-dtype kuantisasi vs L_moe·E·3·d_e·f):

3 model; selisih 0: 3; ditulis out/hitung_aktif_online.json
```

## buat_tabel_moe.py

```bash
..\..\.work\venv\Scripts\python.exe code\buat_tabel_moe.py
```

```text
tulis assets\models\tabel-moe.js: 25,349 byte; 29 baris, 11 preset
  Mixtral 8x7B               total    46,702,792,704  aktif(+emb)   12,879,925,248  N_bersama    1,605,636,096  N_expert  176,160,768
  OLMoE-1B-7B                total     6,919,161,856  aktif(+emb)    1,282,017,280  N_bersama      476,710,912  N_expert    6,291,456
  DeepSeek-V2                total   235,741,434,880  aktif(+emb)   21,375,800,320  N_bersama   13,023,892,480  N_expert   23,592,960
  DeepSeek-V3 (tanpa MTP)    total   671,026,419,200  aktif(+emb)   37,552,297,472  N_bersama   17,117,648,384  N_expert   44,040,192
  Qwen3-30B-A3B              total    30,532,122,624  aktif(+emb)    3,353,032,704  N_bersama    1,541,093,376  N_expert    4,718,592
  Qwen3-235B-A22B            total   235,093,634,560  aktif(+emb)   22,190,763,520  N_bersama    7,997,238,784  N_expert   18,874,368
  Kimi K2                    total 1,026,408,232,448  aktif(+emb)   32,861,500,928  N_bersama   11,722,208,768  N_expert   44,040,192
  gpt-oss-20b                total    20,914,757,184  aktif(+emb)    4,187,440,704  N_bersama    1,797,824,064  N_expert   24,891,840
  gpt-oss-120b               total   116,829,156,672  aktif(+emb)    5,711,982,912  N_bersama    2,127,557,952  N_expert   24,891,840
  DeepSeek-V4-Pro            total 1,598,839,674,782  aktif(+emb)   50,650,765,214  N_bersama   26,076,338,078  N_expert   66,060,288
  Kimi K3                    total 2,779,931,837,184  aktif(+emb)  105,811,378,944  N_bersama   57,191,006,976  N_expert   33,030,144
```

Dua baris terakhir adalah preset "sebagian dari kartu model": aktif hasil rumus (50,7B dan 105,8B) sengaja diberi label kasar di
lab karena bagian tersimpan yang tidak aktif per token tidak dirinci; angka resmi 49B dan 104B.

## ekstrak_routing.py

Bobot `model.safetensors` (441.507.028 byte) harus sudah ada di cache kursus
`.work/cache/hf/hub/models--HuggingFaceTB--nanowhale-100m/snapshots/6a3bed5ff8f3ffa23238e146caa003191e6f3c0a/`; skrip berjalan dengan
`HF_HUB_OFFLINE=1`.

```bash
..\..\.work\venv\Scripts\python.exe code\ekstrak_routing.py
```

```text
bobot: 110,369,621 parameter; loss teks contoh 2.9495 (T=33, ppl 19.1); acuan R19 2,9495
greedy: 'Water is made of a variety of materials, including paper, paper, paper,'
greedy: 'def add(a, b):\n    return (1, 2)\n```\n\nThe function should return the'
selesai 4.1 s; 419 token, 20 kalimat; artefak 57,761 byte
bias router per layer: [[0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]]
layer 0: beban [0.2661, 0.2971, 0.1862, 0.2506]  NMI 0.032 (MI 0.063; null p95 0.014)  | bobot acak: beban [0.2339, 0.2363, 0.2733, 0.2566] NMI 0.019
layer 1: beban [0.3795, 0.4153, 0.1098, 0.0955]  NMI 0.022 (MI 0.044; null p95 0.014)  | bobot acak: beban [0.2184, 0.2291, 0.2924, 0.2601] NMI 0.006
layer 2: beban [0.2315, 0.4976, 0.0, 0.2709]  NMI 0.059 (MI 0.116; null p95 0.009)  | bobot acak: beban [0.2136, 0.2017, 0.2792, 0.3055] NMI 0.022
layer 3: beban [0.4582, 0.2136, 0.1778, 0.1504]  NMI 0.089 (MI 0.176; null p95 0.013)  | bobot acak: beban [0.2255, 0.2327, 0.3079, 0.2339] NMI 0.011
layer 4: beban [0.2589, 0.136, 0.1611, 0.4439]  NMI 0.112 (MI 0.221; null p95 0.015)  | bobot acak: beban [0.278, 0.2792, 0.2172, 0.2255] NMI 0.011
layer 5: beban [0.1957, 0.0979, 0.2458, 0.4606]  NMI 0.096 (MI 0.189; null p95 0.015)  | bobot acak: beban [0.3043, 0.2124, 0.2112, 0.2721] NMI 0.015
layer 6: beban [0.1372, 0.3926, 0.395, 0.0752]  NMI 0.092 (MI 0.182; null p95 0.014)  | bobot acak: beban [0.2279, 0.1957, 0.3031, 0.2733] NMI 0.009
layer 7: beban [0.0585, 0.0131, 0.4368, 0.4916]  NMI 0.030 (MI 0.059; null p95 0.015)  | bobot acak: beban [0.3473, 0.148, 0.2279, 0.2768] NMI 0.008
uji layer 0 token 'The': idx [0, 3] w [0.9263, 0.5737] skor [1.2126, 0.3552, 0.2966, 0.751]
uji layer 0 token 'Ġcat': idx [1, 2] w [1.0743, 0.4257] skor [0.5266, 1.6197, 0.6419, 0.5356]
uji layer 3 token 'Ġcat': idx [3, 0] w [1.1122, 0.3878] skor [0.8972, 0.0578, 0.0103, 2.5734]
uji layer 7 token 'Ġsat': idx [2, 3] w [0.9768, 0.5232] skor [0.1685, 0.0706, 1.3427, 0.7192]
cocok dengan aset nanowhale-artefak: indeks expert True, matriks kategori True, uji permutasi True
```

Keluaran ditulis ke `code/out/routing_nanowhale.json` (57.761 byte) dan identik dengan `routing` di aset `nanowhale-artefak`.
Korpus berisi 20 kalimat buatan sendiri (catatan riset menulis 22; jumlah token 419 sama).

## cek_kategori.py

```bash
..\..\.work\venv\Scripts\python.exe code\cek_kategori.py
```

```text
token per kategori (diperbaiki): {'kata Inggris (lain)': 47, 'kata benda': 97, 'tanda baca/simbol': 87, 'spasi/indentasi': 40, 'angka': 49, 'kata Indonesia (lain)': 39, 'kode': 52, 'kata campuran (lain)': 8}
layer 0: NMI 0.033  MI 0.064  null p95 0.014
layer 1: NMI 0.022  MI 0.043  null p95 0.013
layer 2: NMI 0.061  MI 0.118  null p95 0.008
layer 3: NMI 0.101  MI 0.196  null p95 0.014
layer 4: NMI 0.125  MI 0.243  null p95 0.014
layer 5: NMI 0.096  MI 0.186  null p95 0.014
layer 6: NMI 0.068  MI 0.132  null p95 0.014
layer 7: NMI 0.037  MI 0.072  null p95 0.015
  L4 angka                    [0.5, 0.0, 0.0, 0.5]
  L4 kata Indonesia (lain)    [0.077, 0.128, 0.295, 0.5]
  L4 kata Inggris (lain)      [0.351, 0.128, 0.085, 0.436]
  L4 kata benda               [0.072, 0.031, 0.397, 0.5]
  L4 kata campuran (lain)     [0.312, 0.0, 0.188, 0.5]
  L4 kode                     [0.231, 0.038, 0.231, 0.5]
  L4 spasi/indentasi          [0.462, 0.088, 0.0, 0.45]
  L4 tanda baca/simbol        [0.282, 0.431, 0.0, 0.287]
```

Bandingkan dengan kategori asli (`ekstrak_routing.py`): kata benda 47 token, NMI 0,022–0,112. Dengan penanda yang diperbaiki
kesimpulannya sama: keterkaitan nyata (di atas batas acak) tetapi lemah, terkuat pada angka dan tanda baca.

## moe_mini_introspeksi.py

```bash
..\..\.work\venv\Scripts\python.exe code\moe_mini_introspeksi.py
```

```text
[transformers] The explicitly set RoPE scaling factor (config.rope_parameters['factor'] = 32.0) does not match the ratio implicitly set by other parameters (implicit factor = post-yarn context length / pre-yarn context length = config.max_position_embeddings / config.rope_parameters['original_max_position_embeddings'] = 0.015625). Using the explicit factor (32.0) in YaRN. This may cause unexpected behaviour in model usage, please correct the 'original_max_position_embeddings' fields in the model config.
torch 2.16.0+cpu · transformers 5.27.1

## mixtral: MixtralForCausalLM, 63,904 parameter acak, 0.01 s
   blok MoE : MixtralSparseMoeBlock
   router   : MixtralTopKRouter  parameter [('weight', (4, 32))]  buffer []
   expert   : MixtralExperts  [('gate_up_proj', (4, 128, 32)), ('down_proj', (4, 32, 64))]
   router_logits: [(7, 4), (7, 4)]   aux_loss: 2.0817

## qwen3_moe: Qwen3MoeForCausalLM, 39,616 parameter acak, 0.02 s
   blok MoE : Qwen3MoeSparseMoeBlock
   router   : Qwen3MoeTopKRouter  parameter [('weight', (8, 32))]  buffer []
   expert   : Qwen3MoeExperts  [('gate_up_proj', (8, 32, 32)), ('down_proj', (8, 32, 16))]
   router_logits: [(7, 8), (7, 8)]   aux_loss: 2.0278

## deepseek_v3: DeepseekV3ForCausalLM, 35,024 parameter acak, 0.02 s
   blok MoE : DeepseekV3MoE
   router   : DeepseekV3TopkRouter  parameter [('weight', (8, 32))]  buffer [('e_score_correction_bias', (8,))]
   expert   : DeepseekV3Experts  [('gate_up_proj', (8, 32, 32)), ('down_proj', (8, 32, 16))]
   router_logits: [(7, 8)]   aux_loss: None

## gpt_oss: GptOssForCausalLM, 65,392 parameter acak, 0.01 s
   blok MoE : GptOssMLP
   router   : GptOssTopKRouter  parameter [('weight', (4, 32)), ('bias', (4,))]  buffer []
   expert   : GptOssExperts  [('gate_up_proj', (4, 32, 128)), ('gate_up_proj_bias', (4, 128)), ('down_proj', (4, 64, 32)), ('down_proj_bias', (4, 32))]
   router_logits: [(7, 4), (7, 4)]   aux_loss: 2.0076

signature:
   MixtralTopKRouter.forward (self, hidden_states)
   load_balancing_loss_func (gate_logits: torch.Tensor | tuple[torch.Tensor] | None, num_experts: int | None = None, top_k=2, attention_mask: torch.Tensor | None = None) -> torch.Tensor | int

sumber MixtralTopKRouter.forward (transformers terpasang):
    def forward(self, hidden_states):
        hidden_states = hidden_states.reshape(-1, self.hidden_dim)
        router_logits = F.linear(hidden_states, self.weight)  # (seq_len, num_experts)
        router_probs = torch.nn.functional.softmax(router_logits.float(), dim=-1)
        router_top_value, router_indices = torch.topk(router_probs, self.top_k, dim=-1)  # (seq_len, top_k)
        router_top_value /= router_top_value.sum(dim=-1, keepdim=True)
        router_scores = router_top_value
        return router_logits, router_scores, router_indices
```

Peringatan `[transformers] … RoPE scaling factor …` muncul karena config mini DeepSeek-V3 memakai nilai bawaan kelas (YaRN untuk
konteks panjang) dengan `max_position_embeddings` 64; tidak memengaruhi struktur yang dibaca.

## uji_moe.py

```bash
..\..\.work\venv\Scripts\python.exe code\uji_moe.py
```

```text
OK    bentuk keluaran (2, 5, 16): (2, 5, 16)
OK    forward = loop naif per token (top-2 + shared): max|selisih| = 4.77e-07
OK    bobot top-2 ternormalisasi berjumlah 1
OK    top-1 default tanpa normalisasi (norm_topk False)
OK    tanpa bias memilih {e0, e3}: [0, 3]
OK    bias [0, 0, 0,2, 0] memilih {e2, e0}: [2, 0]
OK    bobot dari skor asli: e2 0,4280 dan e0 0,5720: [0.428, 0.572]
OK    update_bias [50, 30, 15, 5] → [−0,001, −0,001, 0,001, 0,001]: [-0.001, -0.001, 0.001, 0.001]
OK    aux_loss = α saat skor seragam: 0.010000
OK    gradien loss tugas sampai ke router (lewat bobot top-2): Σ|grad| = 1.346e+00
OK    gradien aux loss sampai ke router: Σ|grad| = 8.551e-02
OK    n_params total = jumlah parameter modul: 55,552 vs 55,552
OK    n_params aktif = 2·3·32·64 + shared 3·32·64 + router 32·8: 18,688
(uji 1–7 selesai dalam 0.0 s)

Smoke training (d 32, E 8, top-2, data klaster mainan, Adam 3e-3; dibatasi waktu, bukan training sungguhan):
  none  langkah 600  MSE 8.704 → 0.054  beban [0.0, 0.113, 0.131, 0.238, 0.212, 0.125, 0.07, 0.11]  MaxVio 0.906  mati 1
OK    mode none: loss turun
  aux   langkah 600  MSE 8.704 → 0.059  beban [0.113, 0.11, 0.13, 0.122, 0.137, 0.125, 0.1, 0.163]  MaxVio 0.305  mati 0
OK    mode aux: loss turun
  bias  langkah 600  MSE 8.707 → 0.058  beban [0.108, 0.113, 0.132, 0.136, 0.136, 0.146, 0.119, 0.11]  MaxVio 0.164  mati 0  bias [-0.03, -0.09, -0.09, -0.01, 0.02, -0.21, 0.08, -0.08]
OK    mode bias: loss turun
  total 10.4 s

SEMUA UJI LOLOS
```

## project/llm_mini/moe.py (blok `__main__`)

```bash
cd project
..\.work\venv\Scripts\python.exe -m llm_mini.moe
```

```text
{'mode': 'none', 'steps': 600, 'loss0': 8.70372200012207, 'loss1': 0.054429955780506134, 'load': [0.0, 0.113, 0.131, 0.238, 0.212, 0.125, 0.07, 0.11], 'maxvio': 0.906, 'dead': 1, 'bias': [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]}
{'mode': 'aux', 'steps': 600, 'loss0': 8.70372200012207, 'loss1': 0.058763742446899414, 'load': [0.113, 0.11, 0.13, 0.122, 0.137, 0.125, 0.1, 0.163], 'maxvio': 0.305, 'dead': 0, 'bias': [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]}
{'mode': 'bias', 'steps': 600, 'loss0': 8.707447052001953, 'loss1': 0.05814984440803528, 'load': [0.108, 0.113, 0.132, 0.136, 0.136, 0.146, 0.119, 0.11], 'maxvio': 0.164, 'dead': 0, 'bias': [-0.03, -0.09, -0.09, -0.01, 0.02, -0.21, 0.08, -0.08]}
{'detik': 8.7}
```

Smoke dibatasi waktu (±15 detik per mode, paling banyak 600 langkah); pada mesin yang lebih lambat jumlah langkah bisa lebih
sedikit dan angkanya bergeser. Ini bukti bahwa kode berjalan dan loss turun, bukan hasil training.
