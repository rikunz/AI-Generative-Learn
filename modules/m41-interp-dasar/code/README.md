# Kode pendamping M41 — Interpretability I

Semua skrip berjalan di CPU dengan venv kursus (`.work/venv`, Python 3.12, torch 2.16.0+cpu, transformers 5.27.1,
scikit-learn 1.10.0), kecuali `introspeksi_pustaka.py` yang butuh venv terpisah (TransformerLens 4.5.0 meminta
`transformers<5.24`). Tidak ada training model: yang dijalankan hanya inferensi stories260K dan GPT-2 small, serta
regresi logistik kecil (probe) di atas aktivasi beku. Keluaran lengkap tersimpan di `out/*.txt` dan `out/*.json`
(dijalankan 26 Des 2026, satu mesin dengan beban paralel; waktu adalah gambaran, bukan patokan).

Jalankan dari folder ini. Di Windows: `..\..\..\.work\venv\Scripts\python.exe <skrip>.py`.
Model stories260K (karpathy/tinyllamas, MIT) dan GPT-2 small (openai-community/gpt2, MIT) diambil dari cache
Hugging Face proyek (`.work/cache/hf`); set `HF_HUB_OFFLINE=1` bila tanpa jaringan.

| Berkas | Isi | Tingkat |
|---|---|---|
| `m41_umum.py` | pembantu bersama: muat stories260K ke kelas GPT proyek (M13), tokenizer tok512 (aturan llama2.c = `LM.tok`), korpus uji 8 cerita R41 | — |
| `test_hooks.py` | 7 uji `project/llm_mini/hooks.py` | [dijalankan] < 10 dtk |
| `logit_lens_cpu.py` | logit lens, DLA, geometri residual (PCA) | [dijalankan] < 1 dtk |
| `patching_cpu.py` | activation patching residual / komponen / head; `--gpt2-ioi` replikasi kecil IOI | [dijalankan] < 2 dtk; GPT-2 ±8 dtk |
| `ablasi_cpu.py` | ablasi 40 head × 3 pembanding × 2 metrik + kombinasi | [dijalankan] ±6 dtk |
| `induction_cpu.py` | skor induction/prev/duplicate 260K dan GPT-2, ablasi rata-rata 144 head GPT-2, penulis aset `gpt2-induction` | [dijalankan] 260K < 1 dtk; GPT-2 skor ±7 dtk; ablasi 2 × ±110 dtk |
| `probe_kontrol.py` | probe linear + tugas kontrol + probe MLP + uji arah | [dijalankan] ±35 dtk dengan `--mlp 256` |
| `introspeksi_pustaka.py` | signature TransformerLens 4.5.0 dan nnsight 0.8.4 | [introspeksi] |

Semua angka di bawah identik dengan catatan riset `research/R41-interp-dasar.md` (empat desimal), kecuali dua
pembulatan ganda yang dikoreksi di halaman: norma residual sesudah blok 1 = 5,98468 (riset menulis 5,99) dan
selektivitas probe di blok 1 = 14/322 = 0,0435 → +0,043 (riset +0,044); akurasi uji probe blok 4 = 298/322 = 0,92547
→ 0,925 (riset 0,926).

## `test_hooks.py` — uji `project/llm_mini/hooks.py`

```text
$ python test_hooks.py
LOLOS test_tanpa_hook_identik
LOLOS test_ablasi_nol_head_4_2
LOLOS test_patch_residual_dan_head
LOLOS test_pola_attention_dihitung_ulang
LOLOS test_dla_eksak_dan_lens
LOLOS test_capture_stub
LOLOS test_induction_260k_tidak_ada
7 uji lolos dalam 0.1 detik (torch 2.16.0+cpu, 4 thread)

$ python -m pytest test_hooks.py -q -p no:cacheprovider
.......                                                                  [100%]
7 passed in 3.13s
```
Waktu "0.1 detik" tidak menghitung impor dan pemuatan model (seluruh proses ±5 detik). Berkas ini sumber kebenaran;
`project/tests/` belum punya pembungkusnya karena OWNERSHIP hanya memberi M41 `project/llm_mini/hooks.py`.

## `logit_lens_cpu.py`

```text
$ python logit_lens_cpu.py --json out/logit_lens.json
LENS 'Lily was very happy because' target ' she'
   p target di posisi akhir per titik {'embed': 0.0, 'b0': 0.0, 'b1': 0.0498, 'b2': 0.2048, 'b3': 0.2591, 'b4': 0.5756}
   peringkat target [96, 9, 3, 2, 1, 1] | lens b4 vs logit model, selisih maks 0.0
   embed top-1: ['\n<s>\n', '␣Lily', '␣was', '␣very', '␣happy', '␣be', 'c', 'a', 'u', 'se']
      b0 top-1: ['␣Once', '␣Lily', '␣was', '␣very', '␣happy', '␣be', 'c', 'a', 'u', 'se']
      b1 top-1: ['␣Once', '␣Lily', '␣was', '␣so', '␣h', '␣be', 'c', 'a', 'u', '␣it']
      b2 top-1: ['␣Once', "'", '␣a', '␣so', '␣he', 'c', 'c', 'a', 'l', '␣it']
      b3 top-1: ['␣Once', '␣w', '␣a', '␣', '␣and', 'ar', 'a', 'a', 'se', '␣she']
      b4 top-1: ['␣Once', '␣and', '␣a', '␣a', '.', 'c', 'a', 'u', 'se', '␣she']
LENS 'Once upon a time, there was a little kid named Lily. One day,' target ' Lily'
   p target di posisi akhir per titik {'embed': 0.0, 'b0': 0.0, 'b1': 0.0044, 'b2': 0.074, 'b3': 0.2614, 'b4': 0.6116}
   peringkat target [57, 35, 18, 3, 1, 1] | lens b4 vs logit model, selisih maks 7.62939453125e-06
LENS 'Once upon a time' target ','
   p target di posisi akhir per titik {'embed': 0.0, 'b0': 0.0, 'b1': 0.0001, 'b2': 0.6644, 'b3': 0.8874, 'b4': 0.9688}
   peringkat target [433, 39, 3, 1, 1, 1] | lens b4 vs logit model, selisih maks 0.0
EMBED lens top-1 == token masukan pada korpus uji: 1289 / 1289
DLA 'Lily was very happy because' (' she' − ' he') skala beku s = 1.5425
    {'embed': -0.2002, 'attn0': -0.1756, 'mlp0': 0.2321, 'attn1': 0.1264, 'mlp1': 0.5717, 'attn2': 0.1635, 'mlp2': -0.5227, 'attn3': 0.4415, 'mlp3': -0.4422, 'attn4': 2.3689, 'mlp4': -1.1434}
    jumlah 1.42001 = LD asli 1.42001 | head teratas [('4.2', 1.2388), ('4.0', 0.6756), ('4.4', 0.3428), ('3.0', 0.2955), ('3.5', -0.2737), ('3.1', 0.2709)]
DLA 'Tim was very happy because' (' she' − ' he') skala beku s = 1.6303
    {'embed': -0.1895, 'attn0': -0.1656, 'mlp0': 0.2128, 'attn1': 0.1077, 'mlp1': 0.5609, 'attn2': -0.0619, 'mlp2': -0.5238, 'attn3': 0.4222, 'mlp3': -0.3145, 'attn4': -0.2872, 'mlp4': -2.677}
    jumlah -2.91582 = LD asli -2.91582 | head teratas [('4.2', -0.8702), ('4.4', 0.3334), ('3.0', 0.3059), ('3.5', -0.2571), ('3.1', 0.2501), ('4.6', 0.1856)]
DLA 'Once upon a time, there was a little kid named Lily. One day,' (' Lily' − ' Tim') skala beku s = 1.2232
    {'embed': -0.258, 'attn0': 0.1122, 'mlp0': 0.068, 'attn1': 0.1153, 'mlp1': 0.4114, 'attn2': 1.8836, 'mlp2': 0.1782, 'attn3': 0.894, 'mlp3': 1.091, 'attn4': 0.8181, 'mlp4': 1.06}
    jumlah 6.37363 = LD asli 6.37364 | head teratas [('2.6', 1.2693), ('4.4', 0.6445), ('4.0', 0.5639), ('3.0', 0.3026), ('2.2', 0.2822), ('4.3', -0.2426)]
GEOMETRI norma rata-rata per titik [1.961, 4.223, 5.985, 7.626, 10.577, 13.124] | EVR 3 PC [0.1679, 0.1119, 0.1094]
   koordinat PCA token terakhir per titik [[-3.0013, 3.573, -1.7602], [-0.2846, 1.8154, -0.9092], [1.8138, -1.2049, 0.5456], [2.3312, -1.417, 0.559], [3.0463, -0.9224, 0.8242], [3.0326, -0.6254, 1.1178]]
   kosinus g⊙x̂ (posisi akhir) ke W_E[' she'] [0.1079, 0.3039, 0.3388, 0.3556, 0.3602, 0.3872]
tersimpan: out/logit_lens.json
waktu 0.4 detik (CPU, satu mesin, beban paralel)
```

## `patching_cpu.py`

```text
$ python patching_cpu.py --pair A --json out/patching_A.json
PASANGAN A (denoise): 'Lily was very happy because' / 'Tim was very happy because', a=' she', b=' he'
   LD bersih 1.42001 | LD rusak -2.91582 | beda posisi [1] | p bersih {' she': 0.5756, ' he': 0.1391} | p rusak {' she': 0.0393, ' he': 0.7256}
   residual × posisi (baris = titik, kolom = posisi):
     blocks.0.hook_resid_pre    [0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
     blocks.1.hook_resid_pre    [0.0, 1.0005, -0.0101, -0.0008, 0.0003, 0.0003, -0.0013, 0.0002, 0.0033, -0.0016]
     blocks.2.hook_resid_pre    [0.0, 1.0007, -0.0106, 0.0004, 0.0014, 0.0016, -0.0007, -0.0009, 0.0008, 0.0004]
     blocks.3.hook_resid_pre    [0.0, 0.9572, -0.0042, -0.0004, -0.0016, 0.0015, -0.001, -0.0002, 0.0005, 0.066]
     blocks.4.hook_resid_pre    [0.0, 0.9607, -0.0015, -0.0035, -0.0002, 0.0013, 0.0001, -0.0001, 0.0003, 0.0616]
     blocks.4.hook_resid_post   [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]
   komponen di posisi akhir: {'blocks.0.hook_attn_out': -0.0016, 'blocks.0.hook_mlp_out': 0.0016, 'blocks.1.hook_attn_out': 0.0025, 'blocks.1.hook_mlp_out': -0.0016, 'blocks.2.hook_attn_out': 0.0642, 'blocks.2.hook_mlp_out': 0.0114, 'blocks.3.hook_attn_out': -0.0039, 'blocks.3.hook_mlp_out': -0.0433, 'blocks.4.hook_attn_out': 0.9584, 'blocks.4.hook_mlp_out': 0.3554}
   z per head, posisi akhir (6 terbesar): [('4.2', 0.7128), ('4.0', 0.2245), ('4.4', 0.0922), ('2.6', 0.0762), ('4.1', -0.03), ('4.3', 0.0077)]
   z per head, semua posisi (6 terbesar): [('4.2', 0.7128), ('4.0', 0.2245), ('2.6', 0.1334), ('4.4', 0.0922), ('0.5', -0.0595), ('4.1', -0.03)]
   pola dari posisi akhir (bersih), head 4.0/4.2/4.4: {'4.0': [0.7212, 0.2004], '4.2': [0.1028, 0.8716], '4.4': [0.1137, 0.7309]} (ke BOS, ke posisi 1)

$ python patching_cpu.py --pair A --dir noise
   blocks.4.hook_resid_pre    [1.0, 0.0581, 1.0017, 1.0004, 1.0012, 0.9985, 0.9999, 1.0001, 0.9998, 0.9594]
   z per head, posisi akhir (6 terkecil = paling merusak): [('4.2', 0.3446), ('4.0', 0.814), ('4.4', 0.9287), ('2.6', 0.9566), ('4.3', 0.9897), ('2.2', 0.9948)]

$ python patching_cpu.py --pair B
   LD bersih 6.37364 | LD rusak -2.71444 | beda posisi [13] | p bersih {' Lily': 0.6116, ' Tim': 0.001} | p rusak {' Lily': 0.0207, ' Tim': 0.3125}
     blocks.3.hook_resid_pre    [0.0, …, 0.0, 0.3221, 0.1235, 0.0094, -0.0005, 0.6402]
   z per head, posisi akhir (6 terbesar): [('2.6', 0.5945), ('4.0', 0.3251), ('4.4', 0.1317), ('4.2', 0.094), ('1.1', 0.0229), ('3.3', 0.0147)]
   z per head, semua posisi (6 terbesar): [('2.6', 0.7621), ('4.0', 0.3251), ('4.4', 0.1317), ('4.2', 0.094), ('1.1', 0.0302), ('1.4', 0.0298)]

$ HF_HUB_OFFLINE=1 python patching_cpu.py --gpt2-ioi
GPT-2 IOI LD bersih 2.0064 rusak -1.7889
   pemulihan bila keluaran blok l di posisi akhir ditambal: {0: 0.0009, 3: 0.0034, 6: 0.0393, 7: 0.3887, 8: 0.9946, 9: 1.0177, 10: 0.9994, 11: 1.0}
waktu 7.8 detik (CPU, satu mesin, beban paralel)
```
Angka IOI sama dengan demo nnsight 0.8.4 di riset (§4.8), kini dengan hook PyTorch murni.

## `ablasi_cpu.py`

```text
$ python ablasi_cpu.py --json out/ablasi.json
loss korpus bersih 1.41325 nat/token (1289 token, 1281 prediksi)
zmean lapis 4 head 2: [-0.137653, -0.023434, -0.223886, 0.056549, -0.026269, -0.00324, -0.077498, 0.018746]
ABLASI     zero: median 0.0076 | Δ < 0,01: 24/40 | maks 0.0474 | tiga teratas [('4.3', 0.0474), ('4.2', 0.035), ('2.6', 0.0313)]
ABLASI     mean: median 0.0067 | Δ < 0,01: 29/40 | maks 0.0464 | tiga teratas [('4.3', 0.0464), ('4.2', 0.0336), ('2.6', 0.0203)]
ABLASI resample: median 0.0174 | Δ < 0,01: 8/40 | maks 0.0648 | tiga teratas [('4.3', 0.0648), ('4.2', 0.0508), ('0.1', 0.0337)]
head 0.1 (nol, rata-rata, resample): [0.00789, 0.02015, 0.03374]
ablasi nol satu lapis penuh (Δloss): {'blocks.0.hook_attn_out': 0.2526, 'blocks.0.hook_mlp_out': 0.6763, 'blocks.1.hook_attn_out': 0.2969, 'blocks.1.hook_mlp_out': 0.729, 'blocks.2.hook_attn_out': 0.1143, 'blocks.2.hook_mlp_out': 0.4121, 'blocks.3.hook_attn_out': 0.2277, 'blocks.3.hook_mlp_out': 0.5847, 'blocks.4.hook_attn_out': 0.2079, 'blocks.4.hook_mlp_out': 0.7435}
ABLASI LINTAS LAPIS (Δloss korpus): {'rata-rata 0.1+4.2': 0.05421, 'resample 0.1+4.3': 0.09583, 'rata-rata 2.6+3.0+4.2': 0.06498}
SHE/HE bersih               LD +1.4200 | p(she) 0.5756 | p(he) 0.1391 | top-3 [(' she', 0.5756), (' he', 0.1391), (' her', 0.0686)]
SHE/HE nol 4.2              LD +0.2418 | p(she) 0.3399 | p(he) 0.2669 | top-3 [(' she', 0.3399), (' he', 0.2669), (' it', 0.0775)]
SHE/HE nol 4.2+4.0          LD -0.6058 | p(she) 0.2162 | p(he) 0.3962 | top-3 [(' he', 0.3962), (' she', 0.2162), (' it', 0.0818)]
SHE/HE nol 4.2+4.0+4.4      LD -1.2868 | p(she) 0.1264 | p(he) 0.4575 | top-3 [(' he', 0.4575), (' she', 0.1264), (' it', 0.1006)]
SHE/HE nol 8 head lapis 4   LD -1.2064 | p(she) 0.1178 | p(he) 0.3937 | top-3 [(' he', 0.3937), (' it', 0.1828), (' she', 0.1178)]
SHE/HE nol 3.1              LD +2.3575 | p(she) 0.6415 | p(he) 0.0607 | top-3 [(' she', 0.6415), (' her', 0.0996), (' it', 0.0684)]
waktu 5.8 detik (CPU, satu mesin, beban paralel)
```
Baris "lintas lapis" adalah acuan paritas untuk ablasi rata-rata/resample multi-lapis di Lab 41.4 (browser memakai
patch z bertingkat; selftest: 0,05421 dan 0,09583 identik).

## `induction_cpu.py`

```text
$ python induction_cpu.py --model 260k
260K sekuens pertama: [1, 329, 457, 491, 477, 269, 498, 320, 281, 333, 367, 364] …
260K induction teratas: [('4.0', 0.0161), ('2.6', 0.0129), ('0.5', 0.0125), ('0.1', 0.0111), ('0.6', 0.011), ('4.1', 0.0096)]
260K previous-token teratas: [('3.6', 0.739), ('1.3', 0.6269), ('1.6', 0.511), ('2.0', 0.4725)]
260K duplicate teratas: [('2.6', 0.0167), ('0.1', 0.0158), ('0.7', 0.0113)]
260K loss ulangan 1 12.0664 → ulangan 2 11.8467 nat (ln 512 = 6.2383)

$ HF_HUB_OFFLINE=1 python induction_cpu.py --model gpt2
GPT-2 induction teratas: [('5.5', 0.9408), ('6.9', 0.9313), ('7.10', 0.9213), ('5.1', 0.9166), ('7.2', 0.8512), ('10.1', 0.5137), ('9.6', 0.5062), ('9.9', 0.5035)]
GPT-2 previous-token teratas: [('4.11', 0.9886), ('3.7', 0.5334), ('6.8', 0.4941), ('2.2', 0.4847)]
GPT-2 duplicate teratas: [('3.0', 0.6771), ('0.5', 0.6466), ('0.1', 0.2527)]
GPT-2 varian diagonal gaya tutorial TL, teratas: [('5.5', 0.9197), ('6.9', 0.913), ('7.10', 0.9028)]
GPT-2 jumlah head induction > 0,4: 11 | > 0,2: 18
GPT-2 loss ulangan 1 12.3191 → ulangan 2 0.4239 nat | loss per posisi indeks 50/51/52: [9.958, 2.162, 1.611]
waktu 7.3 detik (CPU, satu mesin, beban paralel)

$ HF_HUB_OFFLINE=1 python induction_cpu.py --model gpt2 --ablate-layers 0-5      (lalu 6-11)
   lapis 0: Δloss ulangan 2 per head [-0.004, 0.041, 0.0127, 0.732, 0.0051, 0.0239, 0.0037, 0.0628, -0.0052, 0.0543, -0.0196, 0.0113] (16.3 dtk)
   lapis 1: Δloss ulangan 2 per head [0.0021, 0.0257, -0.0207, 0.0411, 0.1305, -0.0005, -0.0074, 0.0025, 0.0124, -0.0113, 0.1333, 0.0236] (16.2 dtk)
   lapis 4: Δloss ulangan 2 per head [-0.0009, 0.0014, 0.0011, -0.008, 0.0058, -0.0026, 0.0416, 0.0171, -0.0033, -0.0005, -0.0009, 0.2177] (17.6 dtk)
   lapis 5: Δloss ulangan 2 per head [0.0084, 0.6833, 0.0049, -0.0083, -0.0014, 0.0287, 0.0131, -0.0003, 0.0028, 0.0056, -0.0042, 0.0069] (18.2 dtk)
   …  (lapis 2, 3, 6–11 di out/gpt2_ablasi_*.txt)
GPT-2 loss ulangan 2 tanpa ablasi: 0.4239
waktu 112.4 detik / 108.1 detik (CPU, satu mesin, beban paralel)

$ python induction_cpu.py --asset ../../../assets/models/gpt2-induction.js
aset ditulis: ../../../assets/models/gpt2-induction.js (68.6 KB)
```

## `probe_kontrol.py`

```text
$ python probe_kontrol.py --mlp 256 --json out/probe.json
DATA n 1281 | latih 959 (positif 0.2523) | uji 322 (positif 0.1708, baseline mayoritas 0.8292) | kontrol: positif latih 0.2106, mayoritas uji 0.8354 | label kontrol ID 0–19 [0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0]
 titik | asli latih  uji | kontrol latih  uji | selektivitas | ‖w‖ asli, b
 embed | 0.8040 0.8354 | 0.9416 0.8975 | -0.0621 | 2.2522, -0.6277
    b0 | 0.7987 0.7981 | 0.9281 0.9099 | -0.1118 | 2.2972, -0.0885
    b1 | 0.8300 0.8758 | 0.9030 0.8323 | +0.0435 | 2.5416, -0.3769
    b2 | 0.8624 0.8602 | 0.8780 0.8323 | +0.0280 | 3.6386, -0.0193
    b3 | 0.9197 0.9224 | 0.8613 0.8137 | +0.1087 | 4.2803, -1.4249
    b4 | 0.9353 0.9255 | 0.8498 0.8292 | +0.0963 | 3.6405, -2.7487
MLP probe (256 unit, scikit-learn MLPClassifier, random_state=0, alpha=1e-4):
 embed | asli uji 0.8416 | kontrol uji 0.9969 | selektivitas -0.1553
    b0 | asli uji 0.8137 | kontrol uji 0.9876 | selektivitas -0.1739
    b1 | asli uji 0.8323 | kontrol uji 0.9286 | selektivitas -0.0963
    b2 | asli uji 0.8913 | kontrol uji 0.8944 | selektivitas -0.0031
    b3 | asli uji 0.9130 | kontrol uji 0.8975 | selektivitas +0.0155
    b4 | asli uji 0.9658 | kontrol uji 0.8789 | selektivitas +0.0870
UJI ARAH (loss semua token, loss token penutup kutipan, jumlah penutup): {'dasar': (1.4132, 0.8717, 25), 'hapus_arah_probe': (1.5189, 1.5723, 25), 'hapus_arah_acak': (1.443, 0.8438, 25)}
waktu 33.3 detik (CPU, satu mesin, beban paralel)
```
Probe linear yang sama dilatih di browser (Lab 41.6); selftest mencocokkan akurasi uji ±1 token uji.

## `introspeksi_pustaka.py` (venv terpisah)

```text
$ "<venv TL4>/Scripts/python.exe" introspeksi_pustaka.py
versi: {'transformer-lens': '4.5.0', 'nnsight': '0.8.4', 'transformers': '5.23.0', 'torch': '2.16.0'}
TransformerBridge.boot_transformers(model_name: 'str', hf_config_overrides: 'dict | None' = None, device: 'str | torch.device | None' = None, dtype: 'torch.dtype | None' = None, tokenizer: 'PreTrainedTokenizerBase | None' = None, load_weights: 'bool' = True, trust_remote_code: 'bool' = False, model_class: 'Any | None' = None, hf_model: 'Any | None' = None, n_ctx: 'int | None' = None, revision: 'str | None' = None, code_revision: 'str | None' = None, checkpoint_index: 'int | None' = None, checkpoint_value: 'int | None' = None, device_map: 'str | dict[str, str | int] | None' = None, n_devices: 'int | None' = None, max_memory: 'dict[str | int, str | int] | None' = None, offload_folder: 'str | None' = None) -> 'TransformerBridge'
TransformerBridge.enable_compatibility_mode(self, disable_warnings: bool = False, no_processing: bool = False, fold_ln: bool = True, center_writing_weights: bool = True, center_unembed: bool = True, fold_value_biases: bool = True, refactor_factored_attn_matrices: bool = False) -> None
TransformerBridge.run_with_cache(self, input: 'Union[str, List[str], torch.Tensor]', return_cache_object: 'bool' = True, remove_batch_dim: 'bool' = False, names_filter: 'Optional[Union[str, List[str], Callable[[str], bool]]]' = None, stop_at_layer: 'Optional[int]' = None, start_at_layer: 'Optional[int]' = None, pos_slice: 'Optional[Union[Slice, SliceInput]]' = None, incl_bwd: 'bool' = False, reset_hooks_end: 'bool' = True, clear_contexts: 'bool' = False, **kwargs) -> 'Tuple[Any, Union[ActivationCache, Dict[str, torch.Tensor]]]'
TransformerBridge.run_with_hooks(self, input: 'Any', fwd_hooks: 'List[Tuple[Union[str, Callable], Callable]]' = [], bwd_hooks: 'List[Tuple[Union[str, Callable], Callable]]' = [], reset_hooks_end: 'bool' = True, clear_contexts: 'bool' = False, return_type: 'Optional[str]' = 'logits', stop_at_layer: 'Optional[int]' = None, start_at_layer: 'Optional[int]' = None, remove_batch_dim: 'bool' = False, **kwargs: 'Any') -> 'Any'
from transformer_lens import HookedTransformer → ImportError: 'HookedTransformer' was removed in TransformerLens 4.0. Use TransformerBridge.boot_transformers(name), then enable_compatibility_mode() for HookedTransformer-equivalent numerics. See docs/source/content/migrating_to_v4.md.
utilities.get_act_name('z', 3) → blocks.3.attn.hook_z
TransformersModel.__init__ (self, repo_id: 'Any', *args: 'Any', task: 'Optional[str]' = None, tokenizer: 'Optional[Any]' = None, processor: 'Optional[Any]' = None, image_processor: 'Optional[Any]' = None, feature_extractor: 'Optional[Any]' = None, peft: 'Optional[str]' = None, autocast_adapter_dtype: 'bool' = True, **kwargs: 'Any') -> 'None'
TransformersModel.trace (self, *inputs: 'Any', fn: 'Any' = None, **kwargs: 'Any')
nnsight.save (value: 'Any', _: 'Any' = None) -> 'Any'
LanguageModel.__init__ (self, *args: 'Any', tokenizer_kwargs: 'Optional[dict]' = None, **kwargs: 'Any') -> 'None'
MRO LanguageModel: LanguageModel → TransformersModel → HuggingFaceModel → Remotable → Meta → Loadable → Envoy
```
Di mesin kursus dipakai venv riset `.work/scratch/riset-M41/venv` (dijalankan dengan `-I`, tanpa menulis bytecode).
