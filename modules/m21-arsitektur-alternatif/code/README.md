# M21 · Kode pendamping — Di Luar Transformer Autoregresif

Semua skrip dijalankan dari folder modul dengan Python venv kursus (Python 3.12, torch 2.16.0+cpu,
transformers 5.27.1, numpy 2.5.5) pada **25 Des 2026**. Tidak ada training sungguhan: satu-satunya kode training
adalah uji asap 300 langkah pada model mainan (±79 ribu parameter, ±4–11 detik). Waktu di bawah adalah satu mesin
dengan beban paralel (empat agent berjalan bersamaan), jadi bisa berbeda di mesinmu.

```powershell
cd "d:\Thoriq\Courses\AI Generative\modules\m21-arsitektur-alternatif"
$env:PYTHONIOENCODING = "utf-8"
..\..\.work\venv\Scripts\python.exe code\<nama>.py
```

| Berkas | Label | Isi | Waktu |
|---|---|---|---|
| `masked_diffusion_mini.py` | `[dijalankan]` | denoiser eksak Bahasa Mini, jadwal LLaDA, P(sah) eksak untuk semua (L, k, urutan), sampler entropy-bound, total correlation, NELBO berbobot 1/t | ±7–10 dtk |
| `denoiser_eksak_ringkas.py` | `[dijalankan]` | inti denoiser eksak dalam ±25 baris (cuplikan yang tampil di halaman, identik) | ±1 dtk |
| `ssm_rekurensi.py` | `[dijalankan]` | rekurensi SSM selektif (ZOH untuk A, Euler untuk B), bobot token, waktu paruh, scan paralel, memori, contoh mainan memori Titans | < 1 dtk |
| `introspeksi_alternatif.py` | `[introspeksi]` + `[dijalankan]` | daftar `model_type` alternatif di transformers 5.27.1 (introspeksi); model mini **bobot acak** + satu forward untuk mengukur cache (dijalankan, bukan training) | ±9 dtk (termasuk impor) |
| `latih_mdlm_smoke.py` | `[smoke]` | objektif masked diffusion (bentuk Pers. 3 LLaDA) pada Transformer dua arah mainan: loss awal ≈ L·ln V dan loss turun | ±4–11 dtk |
| `buat_aset_tabel.py` | `[dijalankan]` | kemas sidecar R21 `tabel_status` menjadi `assets/models/tabel-alternatif.js` | < 1 dtk |

Bahasa Mini dibaca dari `project/llm_mini/bahasa_mini.py` (enumerator v1, milik Fase 0B; tidak diubah). Lab di halaman
menghitung hal yang sama di browser dari `TXT.mini.language()`; jumlah kalimat per panjang cocok persis
(L3 42, L4 546, L5 4.116, L6 9.648), dan selftest halaman (`VAI.m21.selftest()`, 43 baris) memeriksa angka-angka di bawah.

## masked_diffusion_mini.py `[dijalankan]`

```text
kalimat per panjang: {3: 42, 4: 546, 5: 4116, 6: 9648}
keyakinan L=5, semua tertutup: [0.1548, 0.1548, 0.315, 0.1272, 1.0]
keyakinan L=5 {0: hewan}: {1: 0.1667, 2: 1.0, 3: 0.3333, 4: 1.0}

P(kalimat sah), token per langkah diambil saling bebas dari marginal eksak:
  L=3 k=1 jadwal=[3]: acak=1.000000  kiri-kanan=1.000000  yakin=1.000000
  L=3 k=2 jadwal=[2, 1]: acak=1.000000  kiri-kanan=1.000000  yakin=1.000000
  L=3 k=3 jadwal=[1, 1, 1]: acak=1.000000  kiri-kanan=1.000000  yakin=1.000000
  L=4 k=1 jadwal=[4]: acak=0.369880  kiri-kanan=0.369880  yakin=0.369880
  L=4 k=2 jadwal=[2, 2]: acak=0.767884  kiri-kanan=0.847164  yakin=0.984369
  L=4 k=3 jadwal=[2, 1, 1]: acak=0.854083  kiri-kanan=0.847164  yakin=1.000000
  L=4 k=4 jadwal=[1, 1, 1, 1]: acak=1.000000  kiri-kanan=1.000000  yakin=1.000000
  L=5 k=1 jadwal=[5]: acak=0.040827  kiri-kanan=0.040827  yakin=0.040827
  L=5 k=2 jadwal=[3, 2]: acak=0.305552  kiri-kanan=0.119010  yakin=0.540929
  L=5 k=3 jadwal=[2, 2, 1]: acak=0.565558  kiri-kanan=0.532878  yakin=0.883240
  L=5 k=4 jadwal=[2, 1, 1, 1]: acak=0.680966  kiri-kanan=0.534150  yakin=1.000000
  L=5 k=5 jadwal=[1, 1, 1, 1, 1]: acak=1.000000  kiri-kanan=1.000000  yakin=1.000000
  L=6 k=1 jadwal=[6]: acak=0.117640  kiri-kanan=0.117640  yakin=0.117640
  L=6 k=2 jadwal=[3, 3]: acak=0.512795  kiri-kanan=0.145168  yakin=0.261073
  L=6 k=3 jadwal=[2, 2, 2]: acak=0.732600  kiri-kanan=0.573101  yakin=0.987824
  L=6 k=4 jadwal=[2, 2, 1, 1]: acak=0.771948  kiri-kanan=0.573101  yakin=1.000000
  L=6 k=5 jadwal=[2, 1, 1, 1, 1]: acak=0.845006  kiri-kanan=0.616755  yakin=1.000000
  L=6 k=6 jadwal=[1, 1, 1, 1, 1, 1]: acak=1.000000  kiri-kanan=1.000000  yakin=1.000000

sampler entropy-bound (P(sah), E[langkah]):
  L=3: γ=0.01: 1.000000/2.0000  γ=0.1: 1.000000/2.0000  γ=0.5: 1.000000/2.0000  γ=1.0: 1.000000/2.0000  γ=2.0: 1.000000/1.0000  γ=3.0: 1.000000/1.0000
  L=4: γ=0.01: 1.000000/2.6808  γ=0.1: 1.000000/2.6808  γ=0.5: 1.000000/2.6808  γ=1.0: 1.000000/2.6808  γ=2.0: 1.000000/2.3192  γ=3.0: 0.847164/1.8472
  L=5: γ=0.01: 1.000000/3.7678  γ=0.1: 1.000000/3.7678  γ=0.5: 1.000000/3.6810  γ=1.0: 1.000000/3.4342  γ=2.0: 0.771437/2.7284  γ=3.0: 0.540929/1.5920
  L=6: γ=0.01: 1.000000/4.5752  γ=0.1: 1.000000/4.5752  γ=0.5: 1.000000/4.5752  γ=1.0: 1.000000/4.4611  γ=2.0: 0.704636/2.5696  γ=3.0: 0.530090/2.1371

total correlation (nat): H gabungan, Σ H marginal, TC
  L=3: 3.7002  3.7002  0.0000
  L=4: 5.6385  7.1745  1.5360
  L=5: 5.9285  10.3563  4.4279
  L=6: 8.2447  11.2029  2.9582

NELBO eksak (bobot 1/t) vs −log p(x|L):
  hewan budi adalah anjing .   L=5  NELBO=3.657357  NLL=3.657357  selisih=2.3e-14
  budi tidur di pasar .        L=5  NELBO=6.969759  NLL=6.969759  selisih=2.4e-14
  kucing besar itu tidur .     L=5  NELBO=10.342786  NLL=10.342786  selisih=2.3e-14
  budi makan nasi .            L=4  NELBO=5.523931  NLL=5.523931  selisih=2.7e-15

proses maju, 'hewan budi adalah anjing .' dengan t = 0,5 (Rng(7)): [M] [M] adalah anjing .

waktu total: 9.0 detik
```

Semua angka di catatan riset R21 §7.2 (P(sah) L = 3–6 untuk k = 1–3, sampler EB L = 4–5, TC, NELBO) tereproduksi
sampai 6 desimal. Baris L = 5 k = 4, L = 6 k = 4–5, dan sampler EB L = 3 dan 6 **tidak ada di riset**; nilainya sama dengan
implementasi JavaScript independen di `labs.js` (objek `DM`) sampai 6 desimal.

Mode satu lintasan (sampel, bukan hitungan eksak):

```text
> ..\..\.work\venv\Scripts\python.exe code\masked_diffusion_mini.py --L 5 --k 2 --order yakin --seed 1948
kalimat per panjang: {3: 42, 4: 546, 5: 4116, 6: 9648}
lintasan L=5 k=2 urutan=yakin seed=1948:
  langkah 1: buka {0: 'ucok', 2: 'adalah', 4: '.'}
  hasil: ucok [M] adalah [M] . | TIDAK sah
```

"adalah" di posisi 2 hanya muncul pada kalimat "hewan NAMA adalah HEWAN .", jadi "ucok" di posisi 0 yang diambil
bersamaan membuat kombinasi tak sah: contoh nyata masalah independensi.

## denoiser_eksak_ringkas.py `[dijalankan]`

```text
(4116, 5) [0.1548, 0.1548, 0.315, 0.1272, 1.0]
{'hewan': 0.1548, 'budi': 0.0789, 'sari': 0.0789}
0.040827
{1: 0.1667, 2: 1.0, 3: 0.3333, 4: 1.0}
```

## ssm_rekurensi.py `[dijalankan]`

```text
1) Bobot token di h_5 (λ = 1, b_t = Δ_t):
   seragam 0,1      a_t = [0.9048, 0.9048]…  bobot = [0.0607, 0.067, 0.0741, 0.0819, 0.0905, 0.1]
   token-0 penting  a_t = [0.1353, 0.9512]…  bobot = [1.5576, 0.0409, 0.043, 0.0452, 0.0476, 0.05]
   token-4 menimpa  a_t = [0.1353, 0.9512]…  bobot = [0.0815, 0.0021, 0.0023, 0.0024, 2.8537, 0.05]
   Δ besar semua    a_t = [0.3679, 0.3679]…  bobot = [0.0067, 0.0183, 0.0498, 0.1353, 0.3679, 1.0]

2) Waktu paruh dan retensi (gerbang konstan a):
   a = 0.9: paruh = 6.58 langkah, sisa sesudah 50 langkah = 0.00515, sesudah 1.000 langkah = 0.00000
   a = 0.99: paruh = 68.97 langkah, sisa sesudah 50 langkah = 0.60501, sesudah 1.000 langkah = 0.00004
   a = 0.999: paruh = 692.80 langkah, sisa sesudah 50 langkah = 0.95121, sesudah 1.000 langkah = 0.36770

3) ZOH vs Euler untuk B̄ (skalar A = −λ, λ = 1): ZOH = (1 − e^{−Δλ})/λ, Euler = Δ
   Δ = 0.01: ZOH = 0.009950, Euler = 0.010000, rasio Euler/ZOH = 1.0050
   Δ = 0.1: ZOH = 0.095163, Euler = 0.100000, rasio Euler/ZOH = 1.0508
   Δ = 1.0: ZOH = 0.632121, Euler = 1.000000, rasio Euler/ZOH = 1.5820

4) Scan selektif acak (T = 12, E = 4 kanal, N = 3 state) dan scan paralel:
   y shape (12, 4), state akhir shape (4, 3) (tetap, tidak bergantung T)
   scan paralel 4 ronde untuk T = 12; galat maks vs berurutan = 1.11e-16
   T = 4.096: 12 ronde; galat maks = 3.55e-15

5) Memori inferensi: state SSM tetap vs KV cache tumbuh
   Mamba mini per layer: E·d·N + E·d·k_conv = 2048 + 512 = 2560 angka
   KV Llama-3.1-8B: 2·32·8·128·2 = 131072 byte/token → 16.0 GiB pada 131.072 token

6) Contoh mainan memori Titans (d = 2, θ = 0,5, η = 0, α = 0):
   token 0: kejutan ||M k − v||² sebelum tulis = 1.000; M = [[0.0, 0.0], [1.0, 0.0]]
   token 1: kejutan ||M k − v||² sebelum tulis = 2.000; M = [[0.0, 1.0], [1.0, 1.0]]
   token 2: kejutan ||M k − v||² sebelum tulis = 0.000; M = [[0.0, 1.0], [1.0, 1.0]]
   M·[1,0] = [0.0, 1.0], M·[0,1] = [1.0, 1.0]
   dengan gerbang lupa α = 0,5: M·[1,0] = [0.0, 0.75], M·[0,1] = [0.5, 0.5]
```

Bagian 6 adalah contoh mainan buatan modul ini untuk menghitung rumus Titans
\(S_t=\eta S_{t-1}-\theta\nabla\ell\), \(\mathcal M_t=(1-\alpha)\mathcal M_{t-1}+S_t\) dengan memori linear; bukan
reproduksi eksperimen paper.

## introspeksi_alternatif.py `[introspeksi]` + `[dijalankan]`

```text
transformers 5.27.1 | torch 2.16.0+cpu

[introspeksi] CONFIG_MAPPING_NAMES: 849 tipe. Keluarga alternatif yang ada:
  ['bamba', 'blt', 'blt_global_transformer', 'blt_local_decoder', 'blt_local_encoder', 'blt_patcher', 'diffusion_gemma', 'diffusion_gemma_text', 'falcon_h1', 'falcon_mamba', 'granitemoehybrid', 'inkling2_loop', 'inkling2_loop_text', 'jamba', 'kimi_linear', 'lfm2', 'lfm2_moe', 'lfm2_vl', 'lfm3', 'lfm3_vl', 'lfm3_vl_vision', 'mamba', 'mamba2', 'nemotron_h', 'nemotron_h_omni', 'qwen3_next', 'recurrent_gemma', 'rwkv', 'vibevoice_diffusion', 'xlstm', 'zamba', 'zamba2']
  tidak ada (perlu trust_remote_code atau versi lebih baru): ['llada', 'dream', 'glm_loop', 'rwkv7', 'ouro', 'huginn_raven', 'nemotron_labs_diffusion']

[dijalankan] model mini bobot acak: parameter dan elemen cache sesudah satu forward
  model     parameter  cache T=16  cache T=64
  llama        107328        2048        8192   tumbuh
  mamba         73664        5122        5122   tetap
  mamba2        72752        5378        5378   tetap
  rwkv          91776         640         640   tetap
  xlstm        132560        2185        2185   tetap
  jamba        373548        8707       11779   tumbuh

[dijalankan] parameter layer 0 Mamba mini: {'norm.weight': 64, 'mixer.A_log': 2048, 'mixer.D': 128, 'mixer.conv1d.weight': 512, 'mixer.conv1d.bias': 128, 'mixer.in_proj.weight': 16384, 'mixer.x_proj.weight': 4608, 'mixer.dt_proj.weight': 512, 'mixer.dt_proj.bias': 128, 'mixer.out_proj.weight': 8192} | jumlah 32704

[dijalankan] xLSTM qk_dim_factor=0.5 (bawaan): ValueError: matC_old has wrong shape, got torch.Size([1, 4, 16, 16])

waktu sesudah impor: 0.1 detik
```

Ke stderr transformers 5.27.1 mencetak pesan normal: `past_key_values`/`cache_params are deprecated. Use cache instead`,
dan `... is falling back to its reference PyTorch implementation` (paket `mamba_ssm`/`causal_conv1d` tidak terpasang;
hasilnya benar tetapi lambat). Tabel cache sama persis dengan R21 §3.2. Catatan: RWKV-4 menyimpan state di atribut
`out.state` (5 tensor berbentuk (1, 64, 2)); tanpa membaca atribut itu, hitungan cache-nya keliru menjadi 0.

## latih_mdlm_smoke.py `[smoke]`

```text
parameter: 78680 | loss awal (rata-rata 20 undian t) = 23.860 | L·ln V = 22.387
rata-rata loss 30 langkah pertama = 17.654 | 30 langkah terakhir = 7.463
lantai teoretis (denoiser eksak) = H(X | L = 5) = 5.9285 nat
LOLOS (loss awal ≈ L·ln V, loss turun) dalam 5.3 detik
```

Dua pemeriksaan (assert): loss awal dalam 15% dari L·ln V (V = 88 token Bahasa Mini) dan rata-rata 30 langkah terakhir
< 0,7 × 30 langkah pertama. Lantai 5,9285 nat = entropi gabungan p(x | L = 5): dengan denoiser eksak, NELBO sama dengan
−log p(x|L), jadi harapan objektif terbaik adalah entropi itu. Angka loss tidak dipakai sebagai klaim kualitas model.

## buat_aset_tabel.py `[dijalankan]`

```text
baris: 16
per status: {'bobot-terbuka-riset': 5, 'dikirim-bobot-terbuka': 3, 'riset': 3, 'dikirim-hibrida': 2, 'dikirim-api': 1, 'eksperimental': 1, 'tidak-diketahui': 1}
per sumbu: {'mixer urutan': 5, 'arah generasi': 4, 'kedalaman': 3, 'memori': 1, 'satuan masukan': 1, 'objektif': 1, 'tidak diketahui': 1}
cari 'loop' (keluarga/gagasan/bukti): ['recurrent-depth-mungil', 'loop-transformer-besar']
ditulis assets\models\tabel-alternatif.js: 11736 byte
```

Hitungan sama dengan vektor uji R21 §7.5. Sumber, lisensi, dan perubahan: `assets/models/tabel-alternatif.NOTICE.md`.
