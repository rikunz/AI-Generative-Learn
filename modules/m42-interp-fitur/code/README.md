# Kode pendamping M42 — Interpretability II

Semua skrip dijalankan dari folder `modules/m42-interp-fitur/` dengan Python venv kursus (`.work/venv/Scripts/python.exe`, Python 3.12, CPU), kecuali `ekstrak_fitur_sae.py` yang butuh venv terpisah (lihat di bawah). Keluaran di bawah adalah keluaran nyata dari mesin pembuat kursus (Windows 11, i7-12700H, tanpa GPU), 26 Des 2026. Waktu adalah satu mesin dengan beban paralel; anggap sebagai rentang kasar.

| Berkas | Isi | Tingkat verifikasi |
|---|---|---|
| `s260k.py` | stories260K dalam NumPy (semantik llama2.c run.c): tokenizer tok512, forward dengan tangkapan `resid_pre` dan steering, generasi greedy. Bobot dibaca dari `assets/models/stories260k.js` | [dijalankan] (dipakai skrip lain) |
| `toy_superposition.py` | toy model of superposition (Elhage dkk. 2022), gradien manual + AdamW semantik torch; sapuan kepadatan; cek Monte Carlo ambang dua fitur | [dijalankan] — model mainan 15–32 parameter, ±1 dtk per konfigurasi |
| `steering_cpu.py` | vektor "happy − sad" (selisih rata-rata resid_pre), probe logit, generasi greedy dengan steering | [dijalankan] — inferensi CPU, ±1 dtk |
| `graf_atribusi.py` | jaringan rancangan tangan untuk lab graf atribusi; uraian logit menjadi kontribusi jalur | [dijalankan] — hitungan non-neural |
| `sae_mini.py` | `project/llm_mini/sae.py` + `hooks.py` (M41) pada aktivasi nyata stories260K, lalu loss model yang dipulihkan | [smoke] — SAE 33.088 parameter, 300 langkah bawaan, < 30 dtk |
| `ekstrak_fitur_sae.py` | pembuat aset `assets/models/sae-fitur-publik.js` (GPT-2 small + SAE publik lapis 8) | [dijalankan] — inferensi CPU, ±65 dtk dengan cache korpus |
| `label_tafsiran.json` | label tafsiran manusia (builder) untuk 75 unit aset | data |
| `out/` | JSON keluaran skrip (`toy_geometri.json` dipakai hero, Gambar 42.2, dan run tersimpan lab) | data |

Tidak ada training model sungguhan di sini (CURRICULUM §5). Toy model dan SAE mini adalah model mainan; training SAE di halaman berjalan di browser pembaca.

## toy_superposition.py

```text
$ python code/toy_superposition.py --json code/out/toy_geometri.json
n5 m2 p1: L=0.03688 terwakili=2 norma=[0.98, 0.98, 0.29, 0.09, 0.04] D=[0.951, 0.955, 0.084, 0.008, 0.002] ΣD=2.000 b=[-0.13, -0.05, 0.26, 0.44, 0.49] | kos berpasangan (fitur terwakili) = [-0.04] | 0.9 dtk
n5 m2 p0.5: L=0.04120 terwakili=4 norma=[1.01, 0.98, 0.95, 0.02, 0.87] D=[0.575, 0.513, 0.487, 0.0, 0.424] ΣD=2.000 b=[0.08, 0.1, 0.11, 0.24, 0.15] | kos berpasangan (fitur terwakili) = [-1.0, -1.0, -0.01, 0.0, 0.0, 0.01] | 0.7 dtk
n5 m2 p0.3: L=0.02069 terwakili=4 norma=[1.01, 1.0, 1.01, 1.0, 0.01] D=[0.504, 0.496, 0.504, 0.495, 0.0] ΣD=2.000 b=[0.01, 0.02, 0.02, 0.02, 0.15] | kos berpasangan (fitur terwakili) = [-1.0, -1.0, -0.01, -0.0, -0.0, 0.01] | 0.7 dtk
n5 m2 p0.2: L=0.01260 terwakili=4 norma=[1.01, 1.01, 1.02, 0.01, 1.01] D=[0.498, 0.502, 0.506, 0.0, 0.494] ΣD=2.000 b=[0.01, 0.0, 0.0, 0.1, 0.01] | kos berpasangan (fitur terwakili) = [-1.0, -1.0, -0.01, -0.01, 0.01, 0.01] | 0.7 dtk
n5 m2 p0.1: L=0.00421 terwakili=5 norma=[1.11, 1.1, 1.1, 1.09, 1.08] D=[0.411, 0.405, 0.403, 0.392, 0.389] ΣD=2.000 b=[-0.21, -0.2, -0.2, -0.21, -0.21] | kos berpasangan (fitur terwakili) = [-0.84, -0.83, -0.81, -0.79, -0.78, 0.28, 0.29, 0.31, 0.33, 0.34] | 0.7 dtk
n5 m2 p0.05: L=0.00145 terwakili=5 norma=[1.14, 1.14, 1.13, 1.13, 1.11] D=[0.404, 0.407, 0.403, 0.397, 0.389] ΣD=2.000 b=[-0.25, -0.25, -0.24, -0.25, -0.23] | kos berpasangan (fitur terwakili) = [-0.83, -0.82, -0.82, -0.79, -0.79, 0.29, 0.3, 0.31, 0.31, 0.34] | 0.7 dtk
n5 m2 p0.05 (linear): L=0.00724 terwakili=2 norma=[1.0, 1.0, 0.03, 0.01, 0.02] D=[0.999, 1.0, 0.001, 0.0, 0.0] ΣD=2.000 b=[-0.0, 0.0, 0.03, 0.02, 0.02] | kos berpasangan (fitur terwakili) = [0.0] | 0.7 dtk
n8 m3 p1: L=0.05175 terwakili=5 norma=[0.24, 0.75, 0.44, 0.69, 0.88, 0.17, 0.58, 0.77] D=[0.057, 0.566, 0.195, 0.477, 0.761, 0.03, 0.33, 0.585] ΣD=3.000 b=[0.69, 0.05, 0.02, 0.24, -0.06, 0.42, 0.05, 0.02] | kos berpasangan (fitur terwakili) = [-0.61, -0.38, -0.12, 0.08, 0.1, 0.1, 0.21, 0.51, 0.57, 0.85] | 0.7 dtk
n8 m3 p0.3: L=0.02999 terwakili=6 norma=[1.0, 1.01, 1.0, 1.01, 0.01, 1.01, 1.02, 0.02] D=[0.497, 0.502, 0.493, 0.498, 0.0, 0.503, 0.507, 0.0] ΣD=3.000 b=[0.02, 0.02, 0.02, 0.01, 0.15, 0.02, 0.02, 0.16] | kos berpasangan (fitur terwakili) = [-1.0, -1.0, -1.0, -0.01, -0.0, 0.0, -0.0, -0.0, -0.0, 0.0, 0.0, -0.0, -0.0, 0.0, 0.01] | 0.7 dtk
n8 m3 p0.1: L=0.00613 terwakili=8 norma=[1.08, 1.09, 1.08, 1.09, 1.08, 1.09, 1.08, 1.08] D=[0.371, 0.374, 0.37, 0.376, 0.371, 0.375, 0.372, 0.37] ΣD=2.978 b=[-0.21, -0.2, -0.2, -0.2, -0.21, -0.22, -0.21, -0.2] | kos berpasangan (fitur terwakili) = [-0.8, -0.8, -0.8, -0.8, -0.79, -0.79, -0.79, -0.78, -0.44, -0.43, -0.4, -0.39, 0.2, 0.2, 0.2, 0.2, 0.21, 0.21, 0.21, 0.22, 0.28, 0.28, 0.29, 0.29, 0.3, 0.3, 0.31, 0.31] | 0.7 dtk
n6 m3 p0.1: L=0.00168 terwakili=6 norma=[1.0, 1.0, 1.01, 1.0, 1.01, 1.01] D=[0.493, 0.499, 0.507, 0.497, 0.501, 0.503] ΣD=3.000 b=[0.0, -0.0, 0.0, -0.0, 0.0, 0.0] | kos berpasangan (fitur terwakili) = [-1.0, -1.0, -1.0, -0.01, -0.01, 0.0, 0.0, 0.0, 0.0, -0.0, 0.0, 0.0, 0.01, 0.01, 0.01] | 0.8 dtk
n4 m3 p0.1: L=0.00083 terwakili=4 norma=[1.0, 1.0, 1.0, 1.01] D=[1.0, 0.495, 1.0, 0.505] ΣD=3.000 b=[-0.0, 0.0, 0.0, 0.0] | kos berpasangan (fitur terwakili) = [-1.0, -0.01, -0.0, -0.0, -0.0, -0.0] | 0.6 dtk
JSON: code/out/toy_geometri.json
```

Waktu per konfigurasi 0,6–0,9 dtk. Kesimpulan yang sama dengan R42 §2.2: p = 1 → 2 fitur (PCA); p = 0,3 → 2 pasang antipodal; p ≤ 0,1 → pentagon (cos ≈ 0,31 / −0,81, bias ≈ −0,21 … −0,25); n = 8, m = 3: oktahedron + 2 fitur dibuang pada p = 0,3, antiprisma persegi pada p = 0,1 (ΣD = 2,978); n = 4 di 3D bukan tetrahedron. Model linear hanya menyimpan 2 fitur. Pada p = 0,5 run ini membuang fitur 3, bukan fitur 4 (minimum lokal; R42 mencatat "campuran tak beraturan").

```text
$ python code/toy_superposition.py --dua-fitur
ambang p* = 4·I2/(2 + 5·I2): {1.0: 0.5714, 0.5: 0.4444, 0.1: 0.16}
p = 0.5: abaikan 0.10420 (teori 0.10417) | antipodal 0.08315 (teori 0.08333) → antipodal menang
p = 0.6: abaikan 0.10997 (teori 0.11000) | antipodal 0.11995 (teori 0.12000) → abaikan menang
```

Latihan 42.1: `python code/toy_superposition.py --n 2 --m 1 --imp-list 1,0.5 --sapu 0.2,0.3,0.4,0.5,0.6,0.7`.

## steering_cpu.py

```text
$ python code/steering_cpu.py --json code/out/steering.json
ids probe: [1, 403, 407, 261, 378, 432, 383, 286, 261, 298, 315, 421, 395, 317, 426, 338, 272, 411, 421, 413, 399]
norma residual rata-rata per lapis (probe, termasuk BOS): [2.018, 4.174, 5.838, 7.686, 10.794, 13.47]
‖v‖ per lapis 0…5: [0.335, 0.6495, 0.7972, 1.2246, 1.4566, 1.9453]
v lapis 3 [:4]: [0.1940000057220459, -0.15410000085830688, 0.0210999995470047, 0.031099999323487282]
tanpa steering top-5: [(' p', 0.1165), (' c', 0.0902), (' s', 0.0863), (' ', 0.0697), (' happy', 0.054)] | logit(happy) − logit(sa) = 0.0499
lapis 1 semua posisi [α, selisih logit, P(happy), top-1]: [[-8, -4.156, 0.0011, ' c'], [-4, -0.963, 0.0153, ' c'], [-2, -0.354, 0.0306, ' c'], [0, 0.05, 0.054, ' p'], [2, 0.355, 0.1069, ' e'], [4, 0.671, 0.078, ' e'], [8, -0.055, 0.0083, ' e'], [16, 2.724, 0.012, 'e']]
lapis 2 semua posisi [α, selisih logit, P(happy), top-1]: [[-8, -2.306, 0.0049, ' c'], [-4, -0.959, 0.0188, ' c'], [-2, -0.351, 0.0351, ' c'], [0, 0.05, 0.054, ' p'], [2, 0.405, 0.081, ' p'], [4, 0.8, 0.0825, ' e'], [8, 1.485, 0.0163, ' in'], [16, 3.524, 0.005, ',']]
lapis 3 semua posisi [α, selisih logit, P(happy), top-1]: [[-8, -3.562, 0.0023, ' c'], [-4, -2.337, 0.006, ' c'], [-2, -1.298, 0.0159, ' c'], [0, 0.05, 0.054, ' p'], [2, 1.505, 0.167, ' happy'], [4, 2.123, 0.2477, ' happy'], [8, 3.094, 0.1586, 'ce'], [16, 4.699, 0.0053, 'ce']]
lapis 4 semua posisi [α, selisih logit, P(happy), top-1]: [[-8, -3.396, 0.0028, ' c'], [-4, -2.375, 0.0053, ' c'], [-2, -1.439, 0.0124, ' c'], [0, 0.05, 0.054, ' p'], [2, 1.722, 0.1972, ' happy'], [4, 2.649, 0.2542, ' happy'], [8, 3.16, 0.1139, ' l'], [16, 3.582, 0.014, 'in']]
lapis 5 semua posisi [α, selisih logit, P(happy), top-1]: [[-8, -1.631, 0.0118, ' c'], [-4, -0.991, 0.0288, ' c'], [-2, -0.509, 0.0436, ' c'], [0, 0.05, 0.054, ' p'], [2, 0.605, 0.0511, ' p'], [4, 1.079, 0.0401, ' l'], [8, 1.699, 0.0207, ' in'], [16, 2.166, 0.0073, ' in']]
lapis 3, α = 2, top-5: [(' happy', 0.167), (' p', 0.165), (' e', 0.1144), (' l', 0.0511), (' g', 0.0499)]

generasi greedy 50 token, lapis 3, steering mulai posisi 18 (hanya teks baru):
α =  -6  |α|‖v‖/‖x‖ = 0.96  happy=0 sad=0 | ' she would caadddddddddddddddddddddddddddddddddddddddddddd'
α =  -2  |α|‖v‖/‖x‖ = 0.32  happy=0 sad=0 | ' she went to the park with her mommy. They saw a big broken toy car. Lily wanted to play with it, but her mommy said it was too big and strong'
α =   0  |α|‖v‖/‖x‖ = 0.00  happy=0 sad=0 | " she went to the park with her mommy. They saw a big, red ball. Lily wanted to play with it, but she didn't want to play with it.\nLily's mom"
α =   1  |α|‖v‖/‖x‖ = 0.16  happy=1 sad=0 | ' she went to the park with her mom. She saw a big, red ball. She was very happy and wanted to play with it.\n"Look, Mommy, can I play with it'
α =   2  |α|‖v‖/‖x‖ = 0.32  happy=2 sad=0 | ' she went to the park with her mom. She saw a big tree with a big tree. She was very happy. She was very happy and wanted to show her mom to the park.'
α =   3  |α|‖v‖/‖x‖ = 0.48  happy=1 sad=0 | ' she was playing in the park. She saw a big tree. She was very happy and wanted to show her friends.. \n"Hi, mom," said her mom. "Yes'
α =   6  |α|‖v‖/‖x‖ = 0.96  happy=0 sad=0 | ' she was deteraited her neighter. She was inceeritenthering and she was in and and laince. She was ince and and and and and and and and and and and'

steering di SEMUA posisi (termasuk prompt), prompt 'Once upon a time', 40 token:
α =   0 | 'Once upon a time, there was a little girl named Lily. She loved to play outside in the park. One day, she saw '
α =  -4 | 'Once upon a time, there was a little boy named Maan a dog named Maa a dog named Maa a dog named Maa a dog name'

selesai dalam 1.0 dtk
JSON: code\out\steering.json
```

Semua angka sama dengan R42 §4.5 dan §7.5 (‖v‖ lapis 3 = 1,2246; P(" happy") 0,054 → 0,167 pada α = 2; teks α = 0/1/6). Lab di browser (LM.js, `steer: {layer: l − 1, …}`) mereproduksi teks yang sama; dicek di `VAI.m42.selftest()`.

## graf_atribusi.py

```text
$ python code/graf_atribusi.py
P1 suara hewan budi                    argmax menggonggong  | p: menggonggong 0.7241, anjing 0.0802, mengembik 0.0326 | logit teratas: menggonggong 3.10, anjing 0.90
P1 + ablasi hewan:anjing               argmax menggonggong  | p: menggonggong 0.1486, anjing 0.1216, mengembik 0.1216 | logit teratas: menggonggong 0.20, anjing 0.00
P1 + tukar anjing->kucing              argmax mengeong      | p: mengeong 0.5839, kucing 0.1179, menggonggong 0.0585 | logit teratas: mengeong 2.50, kucing 0.90
P1 + ablasi konteks:katakan-suara      argmax menggonggong  | p: menggonggong 0.3463, anjing 0.1901, mengembik 0.0773 | logit teratas: menggonggong 1.50, anjing 0.90
P1 tanpa jalan pintas (W_SHORT = 0)    argmax menggonggong  | p: menggonggong 0.5902, anjing 0.1192, mengembik 0.0484 | logit teratas: menggonggong 2.50, anjing 0.90
P2 hewan budi adalah                   argmax anjing        | p: anjing 0.5375, menggonggong 0.1977, mengembik 0.0441 | logit teratas: anjing 2.50, menggonggong 1.50
P3 suara hewan dewi                    argmax mengeong      | p: mengeong 0.7241, kucing 0.0802, menggonggong 0.0326 | logit teratas: mengeong 3.10, kucing 0.90
P4 suara hewan ucok                    argmax berkokok      | p: berkokok 0.7241, ayam 0.0802, menggonggong 0.0326 | logit teratas: berkokok 3.10, ayam 0.90
P5 suara (tanpa nama)                  argmax menggonggong  | p: menggonggong 0.1250, anjing 0.1250, mengembik 0.1250 | logit teratas: menggonggong 0.00, anjing 0.00

aktivasi P1: {'tok:budi': 1.0, 'tok:suara': 1.0, 'hewan:anjing': 1.0, 'konteks:katakan-suara': 1.0, 'katakan:menggonggong': 1.3, 'katakan:anjing': 0.2}
uraian jalur logit 'menggonggong' (P1):
   +2.40  budi → hewan:anjing → katakan:menggonggong → logit
   +1.60  suara → konteks:katakan-suara → katakan:menggonggong → logit
   +0.60  budi → katakan:menggonggong → logit (jalan pintas)
   -2.00  bias katakan:menggonggong → logit
   +0.50  budi → hewan:anjing → logit (langsung)
   = 3.10  (logit dihitung langsung: 3.10)
```

## sae_mini.py (smoke)

```text
$ python code/sae_mini.py
aktivasi resid_pre[3]: latih (39971, 64), evaluasi (7855, 64); rata-rata ‖x‖ mentah 6.9366 → skala 1.15330 | 3.7 dtk
parameter SAE: 33,088 | awal FVU eval 0.7272 | mati 0
langkah 1: loss 38.7133 | L0 8.0
langkah 100: loss 19.4790 | L0 8.0
langkah 300: loss 12.2711 | L0 8.0
akhir FVU eval 0.2466 | mati 0 | 0.7 dtk latih
norma kolom W_d (min, maks): 0.99999988 1.00000012
CE nat/token (20 cerita evaluasi): {'bersih': 1.2794, 'sisip SAE': 2.0431, 'ablasi rata-rata': 5.4321, 'ablasi nol': 10.4477}
loss dipulihkan: 0.917 (vs ablasi nol), 0.816 (vs ablasi rata-rata) | total 6.5 dtk

$ python code/sae_mini.py --langkah 1500
aktivasi resid_pre[3]: latih (39971, 64), evaluasi (7855, 64); rata-rata ‖x‖ mentah 6.9366 → skala 1.15330 | 5.5 dtk
parameter SAE: 33,088 | awal FVU eval 0.7272 | mati 0
langkah 1: loss 38.7133 | L0 8.0
langkah 100: loss 19.4790 | L0 8.0
langkah 300: loss 12.2711 | L0 8.0
langkah 750: loss 8.4643 | L0 8.0
langkah 1500: loss 7.8617 | L0 8.0
akhir FVU eval 0.1415 | mati 0 | 4.0 dtk latih
norma kolom W_d (min, maks): 0.99999988 1.00000012
CE nat/token (20 cerita evaluasi): {'bersih': 1.2794, 'sisip SAE': 1.6642, 'ablasi rata-rata': 5.4321, 'ablasi nol': 10.4477}
loss dipulihkan: 0.958 (vs ablasi nol), 0.907 (vs ablasi rata-rata) | total 12.7 dtk
```

Angka 1.500 langkah cocok dengan R42 §2.3 (FVU 0,140; dipulihkan 95,7% vs ablasi nol). "Ablasi rata-rata" di sini memakai rata-rata data latih (CE 5,4321); R42 memakai `b_d` SAE (5,8468), jadi angka "vs rata-rata" berbeda (90,7% vs 91,3%). Lab di browser memakai definisi yang sama dengan skrip ini.

Uji proyek:

```text
$ cd project && python -m pytest tests/test_smoke_sae.py -q
......                                                                   [100%]
6 passed in 5.33s
```

## ekstrak_fitur_sae.py (aset sae-fitur-publik)

TransformerLens 4.5.0 dan sae-lens 6.59.1 meminta `transformers<5.24`, sedangkan venv kursus memakai 5.27.1. Jadi skrip ini dijalankan di venv sekali-pakai (riset M42: `uv pip install sae-lens==6.59.1 --extra-index-url https://download.pytorch.org/whl/cpu --index-strategy unsafe-best-match` → transformer-lens 4.5.0, transformers 5.23.0, torch 2.16.0+cpu). Unduhan pertama ±650 MB (GPT-2 + SAE lapis 8); sesudahnya `HF_HUB_OFFLINE=1`.

```text
$ HF_HUB_OFFLINE=1 HF_HOME=<root>/.work/cache/hf python code/ekstrak_fitur_sae.py
korpus: 144 urutan, 7698 token (tanpa BOS); dibuang: 0 5s
model + SAE dimuat 24s | d_in 768 d_sae 24576
aktivasi (7698, 768) rata-rata |mean_d(x)| (0 bila tersentral): 3.75e-08 51s
L0 rata-rata 64.4 (median 64); FVU 0.1543; latent hidup (>=1 aktif) 21734/24576; >=3 aktif 17278 58s
selesai: 75 unit; 194 KB JSON 63s
bersih: [1488, 11485, 14511, 12958, 12744, 18222, 11672, 5151, 17599, 18109, 3159, 1763, 13267, 8840, 8032] | padat: [16021, 10577, 6863, 19683, 22852]
aset ditulis: D:\Thoriq\Courses\AI Generative\assets\models\sae-fitur-publik.js 177,833 byte; 75 unit berlabel
```

Run ulang menghasilkan `sae-fitur-publik.js` yang identik byte demi byte (SHA-256 `6d6b1fca…a909801`). Rincian sumber, lisensi, dan perubahan: `assets/models/sae-fitur-publik.NOTICE.md`. Setelah menyunting `label_tafsiran.json`, kemas ulang tanpa inferensi dengan `python code/ekstrak_fitur_sae.py --kemas-saja` (venv mana pun).

Jebakan yang ditemukan: `transformer_lens.HookedTransformer` → ImportError di TL 4.x (pakai `TransformerBridge.boot_transformers("gpt2")` + `enable_compatibility_mode()`); `SAE.from_pretrained` di sae-lens 6 mengembalikan hanya objek SAE; `bridge.W_U` butuh `.detach()`; residual Hugging Face mentah harus dikurangi rata-rata per token sebelum diberikan ke SAE ini.
