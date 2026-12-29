# M25 · Reasoning Models & Test-time Compute — kode pendamping

Semua skrip dijalankan dari folder modul (`modules/m25-reasoning/`) dengan Python venv kursus:

```bash
cd "d:/Thoriq/Courses/AI Generative/modules/m25-reasoning"
..\..\.work\venv\Scripts\python.exe code\<skrip>.py
```

Di Git Bash/PowerShell Windows, set `PYTHONIOENCODING=utf-8` bila keluaran memuat karakter non-ASCII. Waktu di bawah dari
satu mesin (i7-12700H, CPU, beban paralel dari agen lain) pada 25 Des 2026; anggap sebagai rentang kasar.

| Berkas | Isi | Tingkat verifikasi | Waktu |
|---|---|---|---|
| `self_consistency_sim.py` | akurasi voting: binomial, beta-binomial (korelasi ρ), campuran, plafon, Monte Carlo pembanding | `[dijalankan]` | ±1 s |
| `pencarian_pohon.py` | Game of 24 dengan `fractions.Fraction`: ukuran pohon, peluang CoT eksak, k jalur, beam dengan penilai berderau, DFS | `[dijalankan]` | ±2,4 s |
| `biaya_reasoning.py` | biaya per tugas (input, cache, thinking, jawaban), tarif konteks panjang, loop agen | `[dijalankan]` | < 1 s |
| `scratchpad_cpu.py` | inferensi CPU Qwen2.5-0.5B: penjumlahan n digit, format langsung vs coretan, interval Wilson | `[dijalankan]` (sebagian sel diulang builder) | 12–90 s per potongan 10 soal |
| `buat_aset.py` | membuat `assets/models/reasoning-data.js` dan `assets/models/scratchpad-kurva.js` | `[dijalankan]` | < 1 s |
| `data/aider_polyglot_effort.json` | subset 20 run papan Aider Polyglot (Apache-2.0) untuk seri effort | data | — |
| `out/scratchpad_rerun.jsonl` | keluaran mentah uji ulang scratchpad oleh builder (9 potongan) | data | — |

Tidak ada training di folder ini. `scratchpad_cpu.py` hanya inferensi greedy pada model publik kecil.
Contoh API vendor di halaman modul berlabel `[tidak dijalankan: API berbayar]` dan tidak ada di sini.

---

## 1. `self_consistency_sim.py` `[dijalankan]`

```text
n    p     rho   beta-binom  campuran
1    0.6   0     0.600000    0.600000
5    0.6   0     0.682560    0.682560
4    0.6   0     0.648000    0.648000
15   0.6   0     0.786897    0.786897
41   0.6   0     0.903483    0.903483
15   0.4   0     0.213103    0.213103
15   0.6   0.3   0.636142    0.730828
15   0.6   0.9   0.600389    0.618690
101  0.55  0     0.843755    0.843755
101  0.55  0.2   0.586607    0.785004
tangan n = 5, p = 0,6: [0.3456, 0.2592, 0.07776]
n genap tidak menambah akurasi: P(3) = 0.648  P(4) = 0.648
plafon (n = 1001): p=0,6 rho=0,3 -> 0.643153 ; p=0,55 rho=0,2 -> 0.587868
n ganjil terkecil agar p = 0,6 mencapai 0,9 (independen): 41 -> 0.903483
Monte Carlo n=15 p=0,6 rho=0,3 (200.000 soal, seed 0): 0.6359
biaya n = 15 × 2.000 token × $40/1M = 1.2 USD
```

Semua baris cocok dengan vektor uji riset R25 §7.2. Plafon eksak (riset) 0,643272; pendekatan n = 1001 0,643153.

## 2. `pencarian_pohon.py` `[dijalankan]`

```text
8/(3 - 8/3) = 24
[4, 9, 10, 13] {'simpul_per_level': [1, 36, 648, 3880], 'total': 4565, 'daun_solusi': 9, 'langkah_pertama_baik': 7, 'langkah_pertama': 36}
[1, 1, 4, 6] {'simpul_per_level': [1, 36, 644, 3832], 'total': 4513, 'daun_solusi': 170, 'langkah_pertama_baik': 30, 'langkah_pertama': 36}
[3, 3, 8, 8] {'simpul_per_level': [1, 36, 640, 3776], 'total': 4453, 'daun_solusi': 4, 'langkah_pertama_baik': 4, 'langkah_pertama': 36}
[1, 2, 3, 4] {'simpul_per_level': [1, 36, 648, 3872], 'total': 4557, 'daun_solusi': 62, 'langkah_pertama_baik': 16, 'langkah_pertama': 36}
[5, 5, 5, 1] {'simpul_per_level': [1, 36, 636, 3684], 'total': 4357, 'daun_solusi': 6, 'langkah_pertama_baik': 3, 'langkah_pertama': 36}
[1, 1, 1, 1] {'simpul_per_level': [1, 36, 624, 3480], 'total': 4141, 'daun_solusi': 0, 'langkah_pertama_baik': 0, 'langkah_pertama': 36}

P_CoT (eksak)      eps=0,3   k=5       k=20      eps=0,6   eps=1
[4, 9, 10, 13]    0.410312  0.928697  0.999974  0.114405  0.002315
[1, 1, 4, 6]      0.560617  0.983624  1.000000  0.259355  0.044547
[3, 3, 8, 8]      0.394167  0.918386  0.999956  0.101111  0.001029
[1, 2, 3, 4]      0.476823  0.960804  0.999998  0.175437  0.015947

DFS [4, 9, 10, 13] tanpa penilai (ok, simpul, anak dievaluasi): (True, 985, 984)
DFS [4, 9, 10, 13] + penilai eksak: (True, 4, 26)
beam [4, 9, 10, 13] delta=0: B=1 -> (True, 60), B=3 -> (True, 108)
beam [1, 1, 4, 6] delta=0: B=1 -> (True, 58), B=3 -> (True, 104)
beam [1, 1, 1, 1] delta=0: B=1 -> (False, 36), B=3 -> (False, 36)
beam [4, 9, 10, 13] B=3 delta=0.1: berhasil 0.530 (2.000 run, seed 42), rata-rata evaluasi 107.9
beam [4, 9, 10, 13] B=3 delta=0.3: berhasil 0.011 (2.000 run, seed 42), rata-rata evaluasi 108.0
```

Ukuran pohon, peluang CoT, DFS, dan jumlah evaluasi beam (δ = 0) cocok persis dengan riset R25 §7.3. Implementasi beam
ditulis builder dari spesifikasi riset (evaluasi semua anak frontier, penilai = `solvable` dibalik dengan peluang δ, simpan
B pertama menurut urutan kanonik, daun dicek eksak) dan mereproduksi angka riset 60/108/58/104/36. Baris δ > 0 adalah
Monte Carlo builder; lab di browser memakai generator mulberry32 dengan seed lain, jadi angkanya berbeda sedikit.

## 3. `biaya_reasoning.py` `[dijalankan]`

```text
Contoh resmi Anthropic (Opus 5.5, $4/$20): 2.000 in + 3.000 thinking + 500 jawaban = 0.078 USD; porsi thinking 0.06

Biaya per tugas (input 5.000, jawaban 500, thinking per preset ILUSTRATIF):
level                gpt-6.3-astra                gpt-6-luna          claude-fable-5-2           claude-opus-5-6          claude-haiku-5-5   deepseek-flash off-peak
low                        0.14000                   0.00175                   0.14000                   0.07000                   0.00175                   0.00225
medium                     0.30000                   0.00375                   0.30000                   0.15000                   0.00375                   0.00465
high                       0.66000                   0.00825                   0.66000                   0.33000                   0.00825                   0.01005
xhigh                      1.26000                   0.01575                   1.26000                   0.63000                   0.01575                   0.01905
max                        2.46000                   0.03075                   2.46000                   1.23000                   0.03075                   0.03705
Astra max, 4.000 dari 5.000 input ter-cache: 2.4296
Astra: rasio max / low = 17.57

Loop agen Astra (30 panggilan, konteks 20.000 + 6.000/panggilan, 3.000 thinking + 300 jawaban):
  tanpa cache: 29.64 USD | 90% input ter-cache: 7.8204 USD | hemat 73.6%
  total token input dikirim: 3210000
  100 panggilan (konteks terakhir 614.000 > 272.000 → tarif long): 473.94 USD
```

Harga per 1 juta token dibaca dari halaman harga resmi pada 24 Des 2026 (riset R45 `harga_snapshot`, terverifikasi;
tarif off-peak DeepSeek dari R25). Jumlah token thinking per level adalah preset **ilustratif**: vendor tidak menerbitkan
jumlah token per level effort. Lab `lab-ekonomi-thinking` memakai fungsi yang sama dan selftest-nya memeriksa angka-angka ini.

## 4. `scratchpad_cpu.py` `[dijalankan]`

Protokol identik dengan pengukuran riset R25 (24 Des 2026): `Qwen/Qwen2.5-0.5B` base (Apache-2.0, snapshot
`060db6499f32faf8b98477b0a26969ef7d8b9987`, dari cache lokal dengan `HF_HUB_OFFLINE=1`), greedy, 4-shot, 30 soal per sel,
bobot bf16 dengan hitungan fp32 (fp32 penuh melebihi batas memori proses 3 GB mesin kursus). Satu proses = satu potongan
10 soal agar tetap di bawah ±3 menit.

Uji ulang builder (25 Des 2026), tiga sel × tiga potongan:

```bash
for cfg in "2 direct" "12 direct" "2 state"; do set -- $cfg
  for st in 0 10 20; do ../../.work/venv/Scripts/python.exe code/scratchpad_cpu.py --n $1 --fmt $2 --start $st --count 10; done
done
../../.work/venv/Scripts/python.exe code/scratchpad_cpu.py --aggregate code/out/scratchpad_rerun.jsonl
```

```text
n=2 fmt=direct start=0: 10/10 benar, token rata-rata 3.8, 12.6 s
n=2 fmt=direct start=10: 10/10 benar, token rata-rata 3.8, 13.2 s
n=2 fmt=direct start=20: 9/10 benar, token rata-rata 3.7, 13.3 s
n=12 fmt=direct start=0: 1/10 benar, token rata-rata 13.9, 32.2 s
n=12 fmt=direct start=10: 0/10 benar, token rata-rata 13.8, 33.1 s
n=12 fmt=direct start=20: 1/10 benar, token rata-rata 13.5, 34.2 s
n=2 fmt=state start=0: 1/10 benar, token rata-rata 51.3, 71.5 s
n=2 fmt=state start=10: 2/10 benar, token rata-rata 51.4, 90.2 s
n=2 fmt=state start=20: 0/10 benar, token rata-rata 51.2, 77.2 s
direct n= 2: 29/30 = 0.9667 [Wilson 0.8333; 0.9941] token 3.8 | riset: 29/30 COCOK
direct n=12: 2/30 = 0.0667 [Wilson 0.0185; 0.2132] token 13.7 | riset: 2/30 COCOK
state  n= 2: 3/30 = 0.1000 [Wilson 0.0346; 0.2562] token 51.3 langkah 0.0833 | riset: 3/30 COCOK
```

Sel lain (langsung 4–10 digit, coretan 4 dan 6 digit) berasal dari pengukuran riset 24 Des 2026 dengan skrip yang sama
(`research/data/R25-reasoning.json` → `scratchpad_kurva`); tiga sel yang diulang cocok persis, sesuai harapan untuk decoding
greedy di mesin yang sama. Hasil negatif coretan (3/30 pada 2 digit, 0/30 pada 4 dan 6 digit) ditulis apa adanya di halaman.

## 5. `buat_aset.py` `[dijalankan]`

```bash
# subset Aider dibuat ulang dari YAML mentah yang diambil dengan:
node ../../tools/fetch-text.mjs "https://raw.githubusercontent.com/Aider-AI/aider/main/aider/website/_data/polyglot_leaderboard.yml" --max 400000 > aider_raw.txt
..\..\.work\venv\Scripts\python.exe code\buat_aset.py --yaml aider_raw.txt
```

```text
reasoning-data.js: 13,342 byte · sha256(json) 561e54756bf296ba…
scratchpad-kurva.js: 10,040 byte · sha256(json) e2765c54a0b44191…
Seri Aider (lulus % · USD/latihan · detik · token keluaran/latihan):
  GPT-5
    low                 81.3%  $0.046095    62.4 s  tok 3464.7
    medium              86.7%  $0.078636   118.7 s  tok 6528.0  g = 7.0077 poin/penggandaan
    high                88.0%  $0.129257   194.0 s  tok 11659.7  g = 1.8132 poin/penggandaan
  o3
    default             76.9%  $0.061119   101.7 s  tok 5132.3
    high                81.3%  $0.094337   197.3 s  tok 9100.5  g = 7.0265 poin/penggandaan
    o3-pro high         84.9%  $0.650333   449.0 s  tok 5492.9  g = 1.2925 poin/penggandaan
  o3-mini
    medium              53.8%  $0.039377    47.2 s  tok None
    high                60.4%  $0.081064   124.6 s  tok None  g = 6.3357 poin/penggandaan
  Claude 3.7 Sonnet
    tanpa thinking      60.4%  $0.078752    28.3 s  tok None
    32k thinking        64.9%  $0.163708   105.2 s  tok None  g = 4.2624 poin/penggandaan
  Claude Sonnet 4
    tanpa thinking      56.4%  $0.070291    29.8 s  tok 1926.1
    32k thinking        61.3%  $0.118113    79.9 s  tok 5649.2  g = 6.5442 poin/penggandaan
  Claude Opus 4
    tanpa thinking      70.7%  $0.305001    42.5 s  tok 1692.1
    32k thinking        72.0%  $0.292215    44.1 s  tok 1614.0  g = —
  Gemini 2.5 Flash
    tanpa thinking      44.0%  $0.005046    12.2 s  tok 2285.1
    24k thinking        55.1%  $0.038056    53.9 s  tok 12014.1  g = 3.8080 poin/penggandaan
  Gemini 2.5 Pro
    thinking default    79.1%  $0.202649   175.2 s  tok 18409.8
    32k thinking        83.1%  $0.221699   200.3 s  tok 20658.8  g = —
  DeepSeek-V3.2-Exp
    chat                70.2%  $0.003892   104.0 s  tok 2548.8
    reasoner            74.2%  $0.005798   291.2 s  tok 7311.7  g = 6.9560 poin/penggandaan
Harga (in/cache/out per 1M):
  GPT-6.3 Astra                        8/0.4/40  ambang 272000
  GPT-6.2 Sol                          2/0.1/10  ambang 272000
  GPT-6.1 Terra                        1/0.05/5  ambang 272000
  GPT-6 Luna                           0.1/0.01/0.5  ambang 272000
  Claude Fable 5.2                     8/0.2/40  ambang None
  Claude Opus 5.6                      4/0.2/20  ambang None
  Claude Sonnet 5.6                    2/0.1/10  ambang None
  Claude Haiku 5.5                     0.1/0.01/0.5  ambang 100000
  Gemini Carbon                        4/0.2/20  ambang None
  Gemini Neon                          3/0.15/15  ambang None
  Gemini Helium                        1.5/0.075/7.5  ambang None
  DeepSeek V4.1 Flash (deepseek-flash) · peak 0.3/0.006/1.2  ambang None
  DeepSeek V4.1 Flash (deepseek-flash) · off-peak 0.15/0.003/0.6  ambang None
  DeepSeek V4 Pro · peak               1.32/0.044/3.96  ambang None
  DeepSeek V4 Pro · off-peak           0.66/0.022/1.98  ambang None
  Grok 4.7                             2.0/0.5/6.0  ambang 200000
Uji ulang scratchpad (builder) vs riset:
  direct n= 2: 29/30 vs riset 29/30
  direct n=12: 2/30 vs riset 2/30
  state  n= 2: 3/30 vs riset 3/30
```

Nilai g di atas adalah vektor uji `VAI.m25.selftest()` untuk `lab-error-vs-effort`.

**Mengapa data ARC Prize tidak dibundel.** Riset R25 mengusulkan skor ARC Prize per level effort untuk lab ini, tetapi
Legal Terms ARC Prize hanya mengizinkan pemakaian pribadi/non-komersial tanpa reproduksi (FACTS.md §4,
FOUNDATION-SPEC §5). Angka ARC hanya dikutip di prosa modul dengan tautan; lab memakai papan Aider Polyglot yang
berlisensi Apache-2.0. Pasangan Grok 3 Mini (low/high) dikeluarkan dari seri karena kedua run memakai penyedia berbeda
(OpenRouter vs API xAI) dan versi aider berbeda.
