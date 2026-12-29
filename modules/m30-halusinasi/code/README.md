# M30 · Kode pendamping — Halusinasi, Kalibrasi & Kejujuran

Semua skrip di folder ini melakukan **hitungan** atau **inferensi CPU model publik kecil**. Tidak ada model yang dilatih
(CURRICULUM.md §5). Jalankan dari folder modul `modules/m30-halusinasi/` dengan Python venv kursus:

```bash
cd "d:/Thoriq/Courses/AI Generative/modules/m30-halusinasi"
..\..\.work\venv\Scripts\python.exe -I code\<skrip>.py
```

Versi terpasang (introspeksi 26 Des 2026): Python 3.12, numpy 2.5.5, pandas 3.1.2, pyarrow 27.0.0, torch 2.16.0+cpu,
transformers 5.27.1, huggingface_hub 2.8.0, pytest 9.2.0. Keluaran di bawah adalah keluaran nyata dari mesin pembuat kursus
(i7-12700H, tanpa GPU, empat agent berjalan paralel). Waktu ditulis sebagai rentang karena beban mesin berubah-ubah.

| Berkas | Tingkat | Isi | Waktu |
|---|---|---|---|
| `../../../project/llm_mini/calibration.py` | dijalankan | utilitas kalibrasi proyek (pemilik M30) | < 1 dtk |
| `test_calibration.py` | dijalankan (pytest) | 7 uji terhadap vektor R30 | ±1 dtk |
| `skema_skor.py` | dijalankan | ambang t/(1+t), simulasi Lab 30.1, skor ulang tabel SimpleQA | < 1 dtk |
| `kalibrasi_cpu.py` | dijalankan | inferensi CPU MMLU → logit 4 huruf (membuat ulang aset `kalibrasi-data`) | SmolLM2 ±0,14–0,3 dtk/soal; Qwen2.5-0.5B bf16 ±2,4–12 dtk/soal |
| `ambang_qwen.py` | dijalankan | kebijakan ambang sebelum/sesudah temperature scaling pada logit Qwen | < 1 dtk |
| `semantic_entropy_sim.py` | dijalankan | skenario A–D Lab 30.5 | < 1 dtk |
| `buat_aset.py` | dijalankan | kemas `assets/models/kalibrasi-data.js` dan `halusinasi-vendor.js` | ±1 dtk |

Bagian "tidak dijalankan" di halaman (kerangka semantic entropy dengan model NLI/LLM) butuh API model bahasa dan unduhan
model NLI, jadi hanya ditulis sebagai kerangka.

## 1. `project/llm_mini/calibration.py` (proyek benang merah)

Mengisi stub orchestrator tanpa mengubah nama/signature publik: `softmax(logits, T=1.0)`, `reliability_bins(conf, correct, n_bins=10)`,
`ece(conf, correct, n_bins=10)`, `nll(probs, labels)` (menerima **peluang**), `fit_temperature(logits, labels, grid=None)`,
`risk_coverage(conf, correct) -> (cakupan, risiko, AURC)`, `answer_threshold(t)`, `penalized_score(correct, answered, t)`.
Tambahan publik: `brier(probs, labels)` dan `summarize(logits, labels, T=1.0, n_bins=10)`. Hanya numpy.

```bash
cd ..\..\project
..\.work\venv\Scripts\python.exe -m llm_mini.calibration
```

```text
ECE contoh 20 prediksi: 0.2195
AURC: 0.3906 | risiko pada cakupan 0,5: 0.4
ambang t=0,1,3,9: [0.0, 0.5, 0.75, 0.9]
skor t=1, kebijakan ambang 0,5: 0.05 | selalu menjawab: -0.1
softmax T=1 baris 0: [0.703  0.1569 0.1051 0.035 ] | T=2: [0.4803 0.2269 0.1857 0.1072]
```

`python -m doctest -v llm_mini/calibration.py` → `3 passed and 0 failed`.

## 2. `test_calibration.py`

```bash
cd "d:/Thoriq/Courses/AI Generative"
.work\venv\Scripts\python.exe -m pytest -q -p no:cacheprovider modules\m30-halusinasi\code\test_calibration.py
```

```text
.......                                                                  [100%]
7 passed in 0.31s
```

Uji mencakup: ECE contoh 20 prediksi (0,2195) dan isi bin; tepi bin (0,0 → bin 0; 0,1000001 → bin 1; 0,3 → bin 2; 0,7 → bin 6;
1,0 → bin 9); AURC 0,3906 dan risiko pada cakupan 0,5 = 0,4; ambang [0; 0,5; 0,75; 0,9] dan skor dengan hukuman (0,05 / −0,1);
softmax dan invariansi argmax terhadap T; temperature scaling sintetis R30 §2.3 (T* = 1,80, ECE 0,115 → 0,0545, akurasi tetap
0,6325); logit nyata Qwen2.5-0.5B dari sidecar (T* 1,68, ECE 0,0926 → 0,0419, sebaran 92/81/63/64, T* soal genap 1,64).
Berkas uji tidak tercantum di OWNERSHIP.md, jadi ditaruh di sini; orchestrator boleh menyalinnya ke `project/tests/`.

## 3. `skema_skor.py`

```text
== Ambang dan nilai harapan menjawab
 t | ambang | E pada p = 0,25  0,5   0,6   0,75  0,9
 0 | 0.0000 | +0.25  +0.50  +0.60  +0.75  +0.90
 1 | 0.5000 | -0.50  +0.00  +0.20  +0.50  +0.80
 3 | 0.7500 | -2.00  -1.00  -0.60  +0.00  +0.60
 9 | 0.9000 | -6.50  -4.00  -3.00  -1.50  +0.00

== Simulasi 10 kelompok, preset seimbang, terkalibrasi (akurasi = keyakinan)
 t=0: selalu menjawab skor +0.532 | optimal: ambang 0.00 cakupan 1.00 benar 0.532 salah 0.468 skor +0.532
 t=1: selalu menjawab skor +0.064 | optimal: ambang 0.50 cakupan 0.54 benar 0.411 salah 0.129 skor +0.282
 t=3: selalu menjawab skor -0.872 | optimal: ambang 0.75 cakupan 0.24 benar 0.216 salah 0.024 skor +0.144
 t=9: selalu menjawab skor -3.680 | optimal: ambang 0.90 cakupan 0.12 benar 0.114 salah 0.006 skor +0.060

== Terlalu yakin: lapor = sqrt(keyakinan), akurasi tetap; ambang t/(1+t) diterapkan ke angka yang dilaporkan
 t=1: cakupan 0.74 skor +0.242
 t=3: cakupan 0.44 skor +0.104
 t=9: cakupan 0.24 skor +0.000

== Kebijakan optimal per preset (skor untuk t = 0, 1, 3, 9)
 mudah: 0.706 / 0.496 / 0.296 / 0.135
 sulit: 0.336 / 0.099 / 0.036 / 0.015

== SimpleQA (blog OpenAI Sep 2025, GPT-5 system card): benar/salah/abstain
 t=0: gpt-5-thinking-mini +0.22  o4-mini +0.24
 t=1: gpt-5-thinking-mini -0.04  o4-mini -0.51
 t=3: gpt-5-thinking-mini -0.56  o4-mini -2.01
 t=9: gpt-5-thinking-mini -2.12  o4-mini -6.51
 titik silang: t = (0,24 − 0,22) / (0,75 − 0,26) = 0.0408

== Latihan 1: tabel SimpleQA tanpa web, GPT-5 system card (akurasi, halusinasi = salah/semua soal)
 t=0: gpt-5-thinking (+0.55) > OpenAI o3 (+0.54) > gpt-5-main (+0.46) > GPT-4o (+0.44) > OpenAI o4-mini (+0.24) > gpt-5-thinking-mini (+0.22) > gpt-5-thinking-nano (+0.11)
 t=1: gpt-5-thinking (+0.15) > OpenAI o3 (+0.08) > gpt-5-main (-0.01) > gpt-5-thinking-mini (-0.04) > GPT-4o (-0.08) > gpt-5-thinking-nano (-0.20) > OpenAI o4-mini (-0.51)
 t=3: gpt-5-thinking-mini (-0.56) > gpt-5-thinking (-0.65) > gpt-5-thinking-nano (-0.82) > OpenAI o3 (-0.84) > gpt-5-main (-0.95) > GPT-4o (-1.12) > OpenAI o4-mini (-2.01)
```

## 4. `kalibrasi_cpu.py` (inferensi CPU, tanpa training)

Model dari cache `.work/cache/hf` (`HF_HUB_OFFLINE=1` diset skrip; hapus baris itu untuk mengunduh). Berkas MMLU: argumen
`--parquet`, atau salinan riset `.work/scratch/riset-M30/data/mmlu_test.parquet`, atau `hf_hub_download("cais/mmlu",
"all/test-00000-of-00001.parquet", repo_type="dataset", revision="c30699e8…")` (±3,5 MB, MIT). Qwen2.5-0.5B wajib `--dtype bf16`
di mesin dengan batas 3 GB per proses; jalankan per potongan `--start/--end` ≤ 3 menit (berkas ditulis + flush per baris).

```bash
..\..\.work\venv\Scripts\python.exe -I code\kalibrasi_cpu.py --model HuggingFaceTB/SmolLM2-135M --end 30 --out smol30.jsonl --cek
..\..\.work\venv\Scripts\python.exe -I code\kalibrasi_cpu.py --model HuggingFaceTB/SmolLM2-135M-Instruct --end 10 --out inst10.jsonl --cek
..\..\.work\venv\Scripts\python.exe -I code\kalibrasi_cpu.py --model Qwen/Qwen2.5-0.5B --dtype bf16 --end 5 --out qwen5.jsonl --cek
..\..\.work\venv\Scripts\python.exe -I code\kalibrasi_cpu.py --ringkas smol30.jsonl
```

Keluaran nyata (26 Des 2026; baris progres "Loading weights" dihapus):

```text
model HuggingFaceTB/SmolLM2-135M (fp32), 14042 soal MMLU, sampel 300 (seed 30), soal 0..29
selesai 0 → 29, 4.3 detik inferensi
cek vs sidecar: 30 soal, kunci & baris sama: True, selisih logit maks 0.0000, prediksi sama 30/30

model HuggingFaceTB/SmolLM2-135M-Instruct (fp32), 14042 soal MMLU, sampel 300 (seed 30), soal 0..9
selesai 0 → 9, 1.4 detik inferensi
cek vs sidecar: 10 soal, kunci & baris sama: True, selisih logit maks 0.0000, prediksi sama 10/10

model Qwen/Qwen2.5-0.5B (bf16), 14042 soal MMLU, sampel 300 (seed 30), soal 0..4
selesai 0 → 4, 11.8 detik inferensi
cek vs sidecar: 5 soal, kunci & baris sama: True, selisih logit maks 0.0000, prediksi sama 5/5

smol30.jsonl: n 30 akurasi 0.2333 keyakinan 0.3017 ECE 0.0684 NLL 1.4426 prediksi A/B/C/D [15, 1, 12, 2] T* 10.00
```

Ketiga seri mereproduksi logit aset persis (4 desimal). Proses lengkap 300 soal untuk ketiga model ada di riset R30 §4.2
(Qwen 13 potongan ≤ 175 detik).

## 5. `ambang_qwen.py`

```text
T=1.0  t=1: cakupan 0.427  skor +0.0667
T=1.0  t=3: cakupan 0.183  skor -0.0300
T=1.0  risiko pada cakupan 10% 0.233  AURC 0.3968  akurasi 0.4600
T=1.68 t=1: cakupan 0.280  skor +0.0933
T=1.68 t=3: cakupan 0.073  skor +0.0067
T=1.68 risiko pada cakupan 10% 0.200  AURC 0.3948  akurasi 0.4600
selalu menjawab: t=0 0.46 | t=1 -0.08
```

## 6. `semantic_entropy_sim.py`

Skenario A dan D memakai pertanyaan "Di provinsi mana Candi Borobudur berada?" (fakta geografis yang stabil) sebagai
pengganti "ibu kota Indonesia" di catatan riset. Pertanyaan ibu kota negara sengaja dihindari karena kuncinya bergantung pada
status hukum pemindahan ibu kota, yang tidak diriset kursus. Jumlah sampel per kelompok sama persis dengan R30 §7.4, jadi angka SE
tidak berubah.

```text
skenario                     kelompok makna                      SE nat  SE bit naive nat
A yakin, kemungkinan benar   {'jateng': 9, 'diy': 1}             0.3251  0.4690    1.6094
B konfabulasi                {'1945': 3, '1946': 2, '1949': 2, '1950': 2, '1947': 1}  1.5571  2.2464    2.3026
C konsisten tetapi salah     {'sydney': 10}                      0.0000  0.0000    1.1683
D beda kata, satu makna      {'jateng': 10}                      0.0000  0.0000    1.2799

Pindahkan satu jawaban 'Jawa Tengah' dari A ke kelompok baru → {8, 1, 1}: 0.639 nat
Dua makna sama besar {5, 5}: 0.6931 nat = 1.0 bit
Batas atas M = 10 (sepuluh makna berbeda): ln 10 = 2.3026 nat
Contoh B tangan: 0,3·ln(1/0,3) + 3·0,2·ln(1/0,2) + 0,1·ln(1/0,1) = 0.3612 + 0.9657 + 0.2303
```

## 7. `buat_aset.py`

```text
qwen05     akurasi 0.4600 keyakinan 0.5337 ECE 0.0926 NLL 1.2584 T*(semua) 1.68 T*(genap) 1.64  [cocok sidecar]
smol       akurasi 0.2433 keyakinan 0.2984 ECE 0.0551 NLL 1.4039 T*(semua) 10.00 T*(genap) 4.26  [cocok sidecar]
smol-inst  akurasi 0.2667 keyakinan 0.7329 ECE 0.4662 NLL 2.1455 T*(semua) 10.00 T*(genap) 10.00  [cocok sidecar]
banding oai-astra-631-reported vs vectara-gpt6-astra: ['model', 'metrik', 'penyebut', 'data', 'grader', 'setelan', 'versi_eval', 'evaluator']
banding anth-opus56-net vs anth-sonnet56-net: sebanding
banding anth-opus56-incorrect vs oai-gpt5-thinking-simpleqa-halu: ['model', 'metrik', 'data', 'grader', 'setelan', 'versi_eval', 'evaluator']
banding anth-opus56-mask vs anth-sonnet5-mask-lying: ['model', 'metrik', 'penyebut', 'grader', 'setelan', 'versi_eval', 'arah']
banding google-gemini4-argon vs vectara-gemini4-argon: tidak ada angka resmi
banding oai-o3-simpleqa-halu-gpt5card vs oai-o3-simpleqa-halu-o3card: ['penyebut', 'grader', 'setelan', 'versi_eval']
banding vectara-gpt6-astra vs vectara-gpt6-sol: sebanding
banding oai-o3-personqa vs oai-o1-personqa: sebanding
ditulis assets/models/kalibrasi-data.js (37.1 KB) dan assets/models/halusinasi-vendor.js (22.7 KB)
```

Aturan banding di `buat_aset.py` dan `labs.js` sama: alasan = kolom yang kunci normalisasinya berbeda; bila hanya model yang
berbeda, verdiknya "sebanding". Vektor uji 1 R30 §7.6 menyebut 5 alasan; data baris sidecar sendiri berbeda di 8 kolom
(penyebut, setelan, dan versi eval juga berbeda), jadi lab menampilkan 8.
