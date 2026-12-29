# Kode pendamping M37 — World Model & Vision-Language-Action

Semua skrip dijalankan di mesin pembuat kursus (Windows 11, Python 3.12.10, numpy 2.5.5, scipy 1.18.1, torch 2.16.0+cpu)
pada 26 Des 2026, dari folder `modules/m37-world-model-vla/`. Keluaran di bawah disalin dari terminal apa adanya; angka
yang sama dipakai di halaman modul dan dicocokkan oleh `VAI.m37.selftest()` di browser (89 baris). Label tingkat
verifikasi mengikuti `_swarm/CURRICULUM.md` §5. Satu-satunya training adalah smoke test flow matching pada model
mainan 4.417 parameter (±3 detik). Tidak ada kode yang memanggil API vendor atau memuat bobot model besar.

| Berkas | Label | Isi |
|---|---|---|
| `world_model_tabular.py` | [dijalankan] | dunia kotak 6×6, world model tabular (hitung transisi), BFS di dalam model, kurva galat, MPC (Lab 37.1) |
| `diskretisasi_aksi.py` | [dijalankan] | token aksi gaya RT-1/RT-2, roundtrip tokenizer OpenVLA (255 interval), galat zero-order hold, DCT ala FAST (Lab 37.2) |
| `kinematika_lengan.py` | [dijalankan] | kinematika maju lengan tiga sendi, sumber token vs bentuk keluaran action expert, metrik galat/jerk (Lab 37.3) |
| `dua_sistem.py` | [dijalankan] | simulasi waktu perencana lambat + pengendali cepat, mode potongan dan laten (Lab 37.4) |
| `angka_m37.py` | [dijalankan] | semua angka turunan di prosa: galat bertumpuk, 867 parameter, token/detik, flow dua mode analitik, skala data |
| `flow_matching_smoke.py` | [smoke] | loop training flow matching gaya π0 pada data aksi dua mode 1 dimensi; membuktikan kode berjalan dan loss turun |
| `buat_aset_tabel.py` | [dijalankan] | mengemas sidecar R37 menjadi `assets/models/tabel-embodied.js` (Lab 37.5) |
| `test_m37.py` | [dijalankan] + [smoke] | pytest: vektor uji keempat lab + smoke flow matching; orchestrator boleh menyalinnya ke `project/tests/` |

RNG: `world_model_tabular.py` dan `kinematika_lengan.py` memakai `project/llm_mini/rng.py` (mulberry32 + Box–Muller),
yang setara bit demi bit dengan `SIM.rng` di browser, sehingga lima sampel pertama, kurva galat, dan offset expert
sama persis di Python dan JavaScript. `dua_sistem.py` memakai `round()` Python (setengah ke genap); lab memakai
`SIM.npRound` untuk hal yang sama.

Waktu jalan di bawah adalah satu mesin dengan beban paralel (empat agent build berjalan bersamaan); ulangi bisa berbeda.

## 1. World model tabular — `world_model_tabular.py` [dijalankan]

```bash
..\..\.work\venv\Scripts\python.exe code\world_model_tabular.py
```

```text
FREE cells: 29 pasangan (s,a): 116 START (0, 5) GOAL (5, 0)
lima sampel pertama seed 7: [((0, 0), 0, (0, 0)), ((2, 3), 1, (3, 2)), ((3, 3), 2, (3, 3)), ((5, 4), 2, (5, 5)), ((5, 1), 2, (5, 2))]
n=  0 teramati=  0/116 benar= 94/116 rencana=^^>>^^>>>^ pred_end=(5, 0) real_end=(3, 0) div_step=4 mpc_steps=8 mpc_end=(5, 0)
      kurva galat k=1..12: [0.2033, 0.41, 0.54, 0.7033, 0.75, 0.7933, 0.9, 0.96, 1.03, 1.11, 1.16, 1.26]
n= 10 teramati= 10/116 benar= 96/116 rencana=^^>>>^>>^  pred_end=(5, 0) real_end=(3, 0) div_step=4 mpc_steps=8 mpc_end=(5, 0)
      kurva galat k=1..12: [0.1867, 0.3667, 0.4933, 0.6367, 0.7, 0.7333, 0.8133, 0.87, 0.9433, 0.9933, 1.01, 1.09]
n= 25 teramati= 21/116 benar=100/116 rencana=^^>>^>>>^  pred_end=(5, 0) real_end=(5, 0) div_step=4 mpc_steps=8 mpc_end=(5, 0)
      kurva galat k=1..12: [0.1633, 0.33, 0.4333, 0.56, 0.6467, 0.6867, 0.7167, 0.73, 0.77, 0.8333, 0.8733, 0.9333]
n= 50 teramati= 38/116 benar=101/116 rencana=^^>>^>>>^  pred_end=(5, 0) real_end=(5, 0) div_step=4 mpc_steps=8 mpc_end=(5, 0)
      kurva galat k=1..12: [0.1567, 0.3033, 0.3833, 0.4967, 0.5633, 0.5833, 0.5933, 0.5967, 0.6433, 0.6867, 0.73, 0.7633]
n=100 teramati= 67/116 benar=108/116 rencana=^^>>^>>^   pred_end=(5, 0) real_end=(5, 0) div_step=None mpc_steps=8 mpc_end=(5, 0)
      kurva galat k=1..12: [0.0767, 0.1267, 0.1833, 0.2333, 0.28, 0.28, 0.3, 0.3067, 0.31, 0.33, 0.3467, 0.36]
n=200 teramati= 97/116 benar=113/116 rencana=^^>>^>>^   pred_end=(5, 0) real_end=(5, 0) div_step=None mpc_steps=8 mpc_end=(5, 0)
      kurva galat k=1..12: [0.03, 0.05, 0.0667, 0.0733, 0.0833, 0.0867, 0.09, 0.11, 0.12, 0.13, 0.1467, 0.1533]
n=400 teramati=111/116 benar=116/116 rencana=^^>>^>>^   pred_end=(5, 0) real_end=(5, 0) div_step=None mpc_steps=8 mpc_end=(5, 0)
      kurva galat k=1..12: [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
lintasan nyata n=0 : [(0, 5), (0, 4), (0, 3), (1, 3), (3, 2), (3, 1), (3, 0), (3, 0), (3, 0), (3, 0), (3, 0)]
lintasan model n=0 : [(0, 5), (0, 4), (0, 3), (1, 3), (2, 3), (2, 2), (2, 1), (3, 1), (4, 1), (5, 1), (5, 0)]
slip 0.2 n=50: benar=97/116 rencana=^^>>^>>>^
slip 0.2 n=200: benar=99/116 rencana=^^>>^>>^
```

Semua baris cocok dengan vektor uji R37 §7.1. Catatan Latihan 37.1 (dihitung builder, skrip latihan di scratch): bila
sel (4, 1) diganti es (`".#..I."`), n = 0 benar 92/116 dengan MPC 7 langkah; n = 100 benar 107/116 dengan rencana
`^^>>^>^`; rencana n = 25 tetap menyimpang di langkah 4 dan tetap tiba di G.

## 2. Diskretisasi aksi — `diskretisasi_aksi.py` [dijalankan]

```bash
..\..\.work\venv\Scripts\python.exe code\diskretisasi_aksi.py
```

```text
titik uji B=8 (a, bin, decode): [(-1.0, 0, -0.875), (-0.3, 2, -0.375), (0.0, 4, 0.125), (0.26, 5, 0.375), (0.999, 7, 0.875), (1.0, 7, 0.875)]
galat maks teori (hi-lo)/(2B): {4: 0.25, 16: 0.0625, 64: 0.015625, 256: 0.00390625}
 f(Hz)   N    B     RMSE   galat_maks   batas   token/detik(D=7)  bit/detik(D=7)
    5   10    4  0.108336   0.180464   0.250000       35               70
    5   10   16  0.035586   0.056040   0.062500       35              140
    5   10   64  0.009103   0.013375   0.015625       35              210
    5   10  256  0.002408   0.003551   0.003906       35              280
   10   20    4  0.140914   0.237099   0.250000       70              140
   10   20   16  0.037518   0.056040   0.062500       70              280
   10   20   64  0.007634   0.013375   0.015625       70              420
   10   20  256  0.002003   0.003551   0.003906       70              560
   20   40    4  0.139158   0.237099   0.250000      140              280
   20   40   16  0.034408   0.058888   0.062500      140              560
   20   40   64  0.007698   0.013375   0.015625      140              840
   20   40  256  0.002097   0.003846   0.003906      140             1120
   50  100    4  0.139029   0.247943   0.250000      350              700
   50  100   16  0.034026   0.061572   0.062500      350             1400
   50  100   64  0.009002   0.015599   0.015625      350             2100
   50  100  256  0.002403   0.003881   0.003906      350             2800
Tabel I FAST, token naif = D*f*1 s: {'BridgeV2': 35, 'DROID': 105, 'Bussing': 140, 'Shirt Fold': 700} | rasio terhadap FAST: [1.75, 3.62, 5.0, 13.21]
OpenVLA roundtrip: [-0.996078, -0.501961, 0.0, 0.298039, 0.996078, 0.996078]
OpenVLA galat maks empiris: 0.0039215686274509665 | 1/255 = 0.00392156862745098
ZOH B=64, sinyal uji: {5: 0.2164, 10: 0.1113, 20: 0.0566, 50: 0.0233, 100: 0.0136}
ZOH B=64, sinus 3 Hz amp 0,8: {5: 0.864, 10: 0.5646, 20: 0.2979, 50: 0.1193, 100: 0.0577}
DCT ortonormal, skala 10: koefisien bukan nol 8 dari 50; RMSE rekonstruksi 0.014461 | 10 koefisien pertama: [31, -1, 2, 0, -7, 0, -2, 0, -1, 0]
```

Catatan: dengan `norm=None` (bawaan scipy), resep yang sama menyisakan 19 koefisien bukan nol, bukan 8 (dicek builder
saat menulis kartu fungsi `scipy.fft.dct`). Rasio FAST di tabel paper ditulis 3,6 untuk DROID; skrip memberi 3,62.

## 3. Kinematika lengan — `kinematika_lengan.py` [dijalankan]

```bash
..\..\.work\venv\Scripts\python.exe code\kinematika_lengan.py
```

```text
fk [0, 0, 0] -> [0.65, 0.0, 0.3]
fk [0.0, 1.570796, 0.0] -> [0.0, 0.0, 0.95]
fk [1.570796, 0.0, -1.570796] -> [0.0, 0.35, 0.0]
fk [0.5, 0.3, -0.8] -> [0.524481, 0.286525, 0.259604]
fk [-1.0, 1.0, -2.0] -> [0.189752, -0.295522, 0.342074]
ref (200, 3) ref[0] = [0.0, 0.6, -0.6] ref[100] = [0.0, 0.6, -1.4]
acuan vs acuan: {'err_mean_mm': 0.0, 'err_max_mm': 0.0, 'jerk_rms': 5.195, 'loncatan_maks_mm': 19.092}
token B=256 f_tok= 5 Hz: {'err_mean_mm': 54.478, 'err_max_mm': 173.8, 'jerk_rms': 11319.151, 'loncatan_maks_mm': 175.544}
token B= 16 f_tok= 5 Hz: {'err_mean_mm': 91.505, 'err_max_mm': 228.521, 'jerk_rms': 16575.849, 'loncatan_maks_mm': 294.773}
token B=256 f_tok=50 Hz: {'err_mean_mm': 4.502, 'err_max_mm': 7.749, 'jerk_rms': 2260.225, 'loncatan_maks_mm': 27.279}
token B= 64 f_tok=10 Hz: {'err_mean_mm': 30.723, 'err_max_mm': 83.814, 'jerk_rms': 8731.669, 'loncatan_maks_mm': 109.148}
token B= 16 f_tok=50 Hz: {'err_mean_mm': 71.05, 'err_max_mm': 135.478, 'jerk_rms': 16685.769, 'loncatan_maks_mm': 237.361}
expert sigma=0.0: {'err_mean_mm': 0.0, 'err_max_mm': 0.0, 'jerk_rms': 5.195, 'loncatan_maks_mm': 19.092}
expert sigma=0.02: {'err_mean_mm': 19.065, 'err_max_mm': 35.136, 'jerk_rms': 1558.807, 'loncatan_maks_mm': 31.574}
expert sigma=0.05: {'err_mean_mm': 47.639, 'err_max_mm': 87.312, 'jerk_rms': 3902.606, 'loncatan_maks_mm': 86.594}
```

Sumber "expert" bukan model flow matching: hanya bentuk keluarannya (potongan kontinu 50 Hz dengan variasi antarpotongan).

## 4. Dua sistem — `dua_sistem.py` [dijalankan]

```bash
..\..\.work\venv\Scripts\python.exe code\dua_sistem.py
```

```text
rasio f2/f1: Helix 200/9 = 22.22 | 200/7 = 28.57 | GR00T N1 120/10 = 12.0 | pi0 latensi 73 ms @50 Hz = 3.65 tick | Gemini Robotics 250 ms @50 Hz = 12.5 tick
potongan f1=2    L=0.073  f2=50  H=50  -> {'startup_ticks': 4, 'fraksi_kosong': 0.0, 'kosong_pertama_s': None, 'syarat': '1/f1+L = 0.5730 s vs H/f2 = 1.0000 s'}
potongan f1=2    L=0.086  f2=50  H=50  -> {'startup_ticks': 5, 'fraksi_kosong': 0.0, 'kosong_pertama_s': None, 'syarat': '1/f1+L = 0.5860 s vs H/f2 = 1.0000 s'}
potongan f1=0.8  L=0.073  f2=50  H=50  -> {'startup_ticks': 4, 'fraksi_kosong': 0.2621, 'kosong_pertama_s': 1.0, 'syarat': '1/f1+L = 1.3230 s vs H/f2 = 1.0000 s'}
potongan f1=1.0  L=0.073  f2=50  H=50  -> {'startup_ticks': 4, 'fraksi_kosong': 0.0726, 'kosong_pertama_s': 1.0, 'syarat': '1/f1+L = 1.0730 s vs H/f2 = 1.0000 s'}
potongan f1=5    L=0.25   f2=50  H=50  -> {'startup_ticks': 13, 'fraksi_kosong': 0.0, 'kosong_pertama_s': None, 'syarat': '1/f1+L = 0.4500 s vs H/f2 = 1.0000 s'}
potongan f1=2    L=0.6    f2=50  H=50  -> {'startup_ticks': 30, 'fraksi_kosong': 0.1915, 'kosong_pertama_s': 1.0, 'syarat': '1/f1+L = 1.1000 s vs H/f2 = 1.0000 s'}
potongan f1=10   L=0.0639 f2=120 H=16  -> {'startup_ticks': 8, 'fraksi_kosong': 0.3322, 'kosong_pertama_s': 0.1333, 'syarat': '1/f1+L = 0.1639 s vs H/f2 = 0.1333 s'}
potongan f1=8    L=0.15   f2=200 H=50  -> {'startup_ticks': 30, 'fraksi_kosong': 0.198, 'kosong_pertama_s': 0.25, 'syarat': '1/f1+L = 0.2750 s vs H/f2 = 0.2500 s'}
laten    f1=8    L=0.0    f2=200 -> {'langkah_per_keputusan': 25.0, 'umur_min_s': 0.0, 'umur_maks_s': 0.125}
laten    f1=8    L=0.15   f2=200 -> {'langkah_per_keputusan': 30.0, 'umur_min_s': 0.15, 'umur_maks_s': 0.3}
laten    f1=10   L=0.0639 f2=120 -> {'langkah_per_keputusan': 12.0, 'umur_min_s': 0.0639, 'umur_maks_s': 0.1639}
laten    f1=2    L=0.6    f2=50  -> {'langkah_per_keputusan': 30.0, 'umur_min_s': 0.6, 'umur_maks_s': 1.2}
```

Model lab sengaja sederhana. Baris GR00T N1 (33,22% kosong) bukan klaim tentang GR00T: preset hanya meminjam angka
frekuensi dan latensi yang dilaporkan. Latihan 37.3 (f₁ = 1,6 / 1,7 Hz, L = 0,18 s, f₂ = 30 Hz, H = 24) diuji di
`test_m37.py`: 3,06% dan 0% tick kosong.

## 5. Angka turunan prosa — `angka_m37.py` [dijalankan]

```bash
..\..\.work\venv\Scripts\python.exe code\angka_m37.py
```

```text
1) galat bertumpuk (rumus = simulasi sampai 1e-9):
   eps=0.01 lam=1.1: n=1: 0.01; n=5: 0.061051; n=10: 0.159374; n=20: 0.57275; n=50: 11.6391
   eps=0.01 lam=1.0: n=1: 0.01; n=5: 0.05; n=10: 0.1; n=20: 0.2; n=50: 0.5
   eps=0.01 lam=0.9: n=1: 0.01; n=5: 0.040951; n=10: 0.0651322; n=20: 0.0878423; n=50: 0.0994846
   eps=0.01 lam=1.2: n=1: 0.01; n=5: 0.074416; n=10: 0.259587; n=20: 1.86688; n=50: 454.972
   eps=0.02 lam=1.05: n=1: 0.02; n=5: 0.110513; n=10: 0.251558; n=20: 0.661319; n=50: 4.18696
   lam=1.1, eps=0.01: galat pertama > 0.1 pada n = 8 (e = 0.114359); 1.1**10 = 2.593742; batas lam=0.9: 0.100000
   cek sistem linear s' = 1.1 s + a, model berbias +0.01, n=10: selisih 0.159374
2) controller World Models: (32 + 256)·3 + 3 = 867
3) token aksi: D=7 f=50 -> 350 token/detik; D=14 f=50 -> 700 | OpenVLA ~6 Hz x 7 token = 42 token/detik | log2(256) = 8.0 bit | galat maks B=256 [-1,1] = 0.00390625 | D·H untuk D=7, H=50 = 350
4) flow matching mainan, data A in {-0.5, +0.5}:
   target tunggal A=0.8, eps=-1.2: kecepatan 2.0, 10 langkah Euler -> 0.800000
    1 langkah Euler dari x0=[-1.0, -0.2, 0.3, 1.5] -> [0.0, 0.0, 0.0, 0.0]
    2 langkah Euler dari x0=[-1.0, -0.2, 0.3, 1.5] -> [-0.2311, -0.0498, 0.0744, 0.3176]
   10 langkah Euler dari x0=[-1.0, -0.2, 0.3, 1.5] -> [-0.5, -0.5, 0.5, 0.5]
5) skala data (asumsi 50 Hz, 14 token naif per langkah):
   DROID 350 jam: 6.300e+07 langkah, 8.820e+08 token
   pi0 ±10.000 jam: 1.800e+09 langkah, 2.520e+10 token
   GR00T 2 teleop 23.500 jam: 4.230e+09 langkah, 5.922e+10 token
   GEN-0 270.000 jam: 4.860e+10 langkah, 6.804e+11 token
   36T / token pi0 = 1428.6x
```

Jalankan dengan `PYTHONIOENCODING=utf-8` di Windows agar karakter "·" dan "±" tercetak benar ke pipe.

## 6. Flow matching mainan — `flow_matching_smoke.py` [smoke]

```bash
..\..\.work\venv\Scripts\python.exe code\flow_matching_smoke.py
```

```text
parameter: 4417
loss awal (rata-rata 20 batch): 1.2023
langkah  500: loss 0.7275
langkah 1000: loss 0.6481
langkah 1500: loss 0.6066
 1 langkah Euler: rata-rata |x| = 0.070, |x| < 0,15 (di tengah): 89.5%, dekat ±0,5: 0.3%
 2 langkah Euler: rata-rata |x| = 0.204, |x| < 0,15 (di tengah): 26.6%, dekat ±0,5: 0.8%
10 langkah Euler: rata-rata |x| = 0.428, |x| < 0,15 (di tengah): 6.9%, dekat ±0,5: 76.2%
waktu: 2.9 s
```

Angka loss dan persentase berulang persis antar-jalan (seed tetap, CPU); waktu 2,9–3,0 s pada beberapa jalan saat mesin longgar, dan sampai ±5,3 s saat mesin sibuk menjalankan proses lain (diukur reviewer 26 Des 2026). Loss tidak
bisa turun ke nol karena targetnya (A − ε) acak; yang dipelajari adalah rata-rata bersyaratnya. Ini bukti bahwa loop
pelatihan benar, bukan hasil riset.

## 7. Aset `tabel-embodied` — `buat_aset_tabel.py` [dijalankan]

```bash
..\..\.work\venv\Scripts\python.exe code\buat_aset_tabel.py
```

```text
baris: 30  ukuran berkas: 10581 byte
per bobot: {'terbuka': 12, 'tertutup': 9, 'terbatas': 4, 'kode terbuka': 3, 'tidak dicek': 1, 'kode diumumkan (Des 2026)': 1}
jenis mengandung 'VLA': 15 | 'world model': 11 | tepat 'WAM': 2
tanggal 2026: 8 | terbuka dan >= 2025: 9
cocok dengan vektor uji R37 §7.5: ya
```

Sumber, lisensi, dan perubahan: `assets/models/tabel-embodied.NOTICE.md`.

## 8. Uji — `test_m37.py` [dijalankan] + [smoke]

```bash
..\..\.work\venv\Scripts\python.exe -m pytest -q code\test_m37.py -p no:cacheprovider
```

```text
.....                                                                    [100%]
5 passed in 6.20s
```

Waktu pytest 6–9 detik pada beberapa jalan (termasuk impor torch dan 1.500 langkah smoke).

## Yang tidak dijalankan

Model VLA dan world model publik (π0/π0.5 lewat openpi atau LeRobot, SmolVLA, GR00T N1.7, OpenVLA 7B, V-JEPA 2) tidak
dijalankan: bobotnya dari ±0,45 miliar (SmolVLA) sampai 7,54 miliar parameter (OpenVLA), sebagian besar butuh GPU, dan
melampaui batas mesin pembuat (≤ ±2 GB per proses). Paket LeRobot dan openpi juga tidak dipasang di venv kursus, jadi
halaman tidak menampilkan potongan kode API mereka sebagai terverifikasi (catatan riset R37 §4.7).
