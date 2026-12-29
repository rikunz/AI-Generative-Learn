# Kode pendamping M33 — Harness Engineering

Semua skrip memakai Python 3.12.10 dari venv kursus (`.work/venv`), pustaka standar + `llm_mini.rng` (numpy).
Tidak ada model yang dipanggil dan tidak ada training: semua angka adalah hitungan rumus, simulasi discrete-event
dengan agent tiruan, atau Monte Carlo dengan RNG proyek. Keluaran di bawah adalah keluaran nyata (26 Des 2026,
satu mesin, beban paralel 4 agent). Di Windows set `PYTHONIOENCODING=utf-8` agar tanda "·" tercetak benar.

| Berkas | Isi | Tingkat |
|---|---|---|
| `../../../project/llm_mini/harness.py` | penjadwal jalur proyek (pemilik M33), kembar Python dari `SIM.lanes` | `[dijalankan]` |
| `simulasi_antrean.py` | makespan simulasi vs rumus, dengan dan tanpa batas pemakaian | `[dijalankan]` |
| `rumus_harness.py` | kerja hilang, waktu harapan dengan gangguan Poisson (+ Monte Carlo), Young, Graham, bootstrap, P(selesai), galat baku, biaya per tugas | `[dijalankan]` |
| `test_harness.py` | 14 uji pytest untuk `harness.py` terhadap vektor uji riset R33 | `[dijalankan]`, < 1 detik |
| `buat_aset_log.py` | pembuat aset `assets/models/log-swarm-kursus.js` dari sidecar R33 + `_swarm/LOG.md` | `[dijalankan]` |
| `brief_contoh.md` | contoh brief subagent buruk vs baik (dokumen) | — |

## 1. Proyek: `python -m llm_mini.harness` (dari folder `project/`)

```bash
cd project
python -m llm_mini.harness
```

```text
LOLOS N=8 L=4 d=[30, 25] -> sim 110 vs rumus 110
LOLOS N=6 L=4 d=[30, 25] -> sim 110 vs rumus 110
LOLOS N=4 L=4 d=[30, 25] -> sim 55 vs rumus 55
LOLOS N=8 L=2 d=[140, 40] -> sim 720 vs rumus 720
LOLOS N=47 L=2 d=[140, 40] -> sim 4320 vs rumus 4320
LOLOS N=5 L=1 d=[10] -> sim 50 vs rumus 50
riset: makespan 110 mnt, idle 0 menit-jalur, selesai 8/8
build: makespan 720 mnt, idle 0 menit-jalur, selesai 8/8
riset + limit 150 unit/300 mnt (fail): berhenti 37.5 mnt, halted=True, selesai 0/8
[   37.5 mnt] BATAS PEMAKAIAN tercapai; jendela reset pada 300.0 mnt
[   37.5 mnt] M06: BELUM SELESAI di jalur A (1/8) · verifikasi: error: usage limit
[   37.5 mnt] M07: BELUM SELESAI di jalur B (2/8) · verifikasi: error: usage limit
[   37.5 mnt] M08: BELUM SELESAI di jalur C (3/8) · verifikasi: error: usage limit
[   37.5 mnt] 3 tugas berturut-turut gagal (kemungkinan limit pemakaian). Antrean dihentikan.
[   37.5 mnt] M09: BELUM SELESAI di jalur D (4/8) · verifikasi: error: usage limit
[   37.5 mnt] M10: riset belum final (error: usage limit); dilanjutkan sekali lagi
[   37.5 mnt] M11: riset belum final (error: usage limit); dilanjutkan sekali lagi
[   37.5 mnt] M10: BELUM SELESAI di jalur A (5/8)
[   37.5 mnt] M11: BELUM SELESAI di jalur B (6/8)
[   37.5 mnt] Berhenti: 0 selesai, 8 belum (M06, M07, M08, M09, M10, M11, M12, M13)
```

## 2. `python simulasi_antrean.py`

```text
  N   L   rumus  simulasi   idle
  8   1     440       440      0
  8   2     220       220      0
  8   4     110       110      0
  8   8      55        55      0
  6   4     110       110    110
 47   4     660       660     55

Dengan batas pemakaian (B=400 unit per W=300 menit, rho=1, kebijakan tunggu), N=16:
  L   rumus  simulasi  limit tercapai pada
  1    880*       880  []
  2     640       640  [200.0, 500.0]
  4     620       620  [100.0, 400.0]
  8     610       610  [50.0, 350.0]
 16     605       605  [25.0, 325.0]
* limit tidak pernah mengikat: rumus tanpa limit
```

## 3. `python rumus_harness.py`

Monte Carlo memakai `llm_mini.rng.Rng(7)` (100.000 percobaan per baris) dan bootstrap `Rng(2026)` (20.000 percobaan),
sehingga angkanya bisa diulang persis.

```text

== kerja hilang harapan (gangguan seragam di [0, D))
satu jalur : tulis di akhir 27.5 mnt, bertahap k=16 1.71875 mnt
4 jalur    : tulis di akhir 110 menit-agent, bertahap 6.875 menit-agent

== E = k (e^(lambda D/k) - 1) / lambda, D = 32 mnt, lambda = 1/60 per mnt
k= 1: rumus 42.276  Monte Carlo (100.000 percobaan) 42.274
k= 4: rumus 34.231  Monte Carlo (100.000 percobaan) 34.247
k=16: rumus 32.539  Monte Carlo (100.000 percobaan) 32.541
pendekatan lambda kecil: tambahan tanpa checkpoint ~ lambda D^2/2 = 8.53 mnt (eksak 10.28); k=16 ~ 0.533 (eksak 0.539)

== Young: delta* = sqrt(2 C M)
C=0.5 M=120 -> 10.95 mnt
C=0.5 M=30 -> 5.48 mnt
C=0.05 M=120 -> 3.46 mnt
C=2 M=100 -> 20.00 mnt

== T = ceil(N/L)(d + d2), idle = L*T - N(d + d2)
N= 8 L=4 d=30 d2=25: T = 110 mnt (1.83333 jam), idle 0 menit-jalur
N= 6 L=4 d=30 d2=25: T = 110 mnt (1.83333 jam), idle 110 menit-jalur
N=10 L=4 d=30 d2=25: T = 165 mnt (2.75 jam), idle 110 menit-jalur
N= 8 L=2 d=140 d2=40: T = 720 mnt (12 jam), idle 0 menit-jalur
N=47 L=2 d=140 d2=40: T = 4320 mnt (72 jam), idle 180 menit-jalur
N=47 L=4 d=140 d2=40: T = 2160 mnt (36 jam), idle 180 menit-jalur
varian kolam verifikator terpisah: ceil(8/4)*30 + 25 = 85
batas Graham N=8 tugas 55 mnt, L=4: W/L + (1 - 1/L) p_max = 151.25
bootstrap N=4 L=4: rata-rata 58.7, p90 64.0, rumus dengan rata-rata 54.7
bootstrap N=8 L=4: rata-rata 115.2, p90 120.0, rumus dengan rata-rata 109.4

== limit: t* = B/(L rho), P(selesai) = max(0, 1 - L rho D / B)  [ilustrasi berlabel]
kalibrasi kasar B = 16 x 11.000 x 46 = 8096000
L= 1: t* = 736.0 mnt, P(seragam) = 0.925, P(eksponensial) = 0.928
L= 4: t* = 184.0 mnt, P(seragam) = 0.701, P(eksponensial) = 0.742
L= 8: t* = 92.0 mnt, P(seragam) = 0.402, P(eksponensial) = 0.550
L=16: t* = 46.0 mnt, P(seragam) = 0.000, P(eksponensial) = 0.303
soal kuis: t* = 600.000/(4 x 10.000) = 15 mnt; P = 1 - 4 x 10.000 x 30 / 2.000.000 = 0.4

== galat baku binomial
SWE-bench Verified, 500 tugas, p=0,7: SE = 2.05 poin
Terminal Bench 2.0, 89 tugas: SE 5.29 dan 5.00 poin; selisih 13,7 = 1.88 SE selisih

== biaya: C = sum n [I((1-h-w) + c h + 1,25 w) p_in + O p_out] / 1e6 + 0,08 jam + 0,01 search
resmi: Opus 5.6 50k/15k + 1 jam                            $0.5800
resmi: idem, 40k cache read                                $0.4280
soal kuis: 100k masuk (60k cache read), 20k keluar, 1 jam  $0.6520
satu Fable 5.2                                             $6.8100
satu Opus 5.6                                              $3.6600
Opus + 4 Opus                                              $6.6360
Opus + 4 Sonnet 5.6                                        $3.7640
Opus + 4 Haiku 5.5 (<=100K)                                $1.0500
Opus + 4 Haiku 5.5 (>100K)                                 $1.6820
Opus + 4 Opus tanpa cache                                  $19.2000
GPT-6.3 Astra + 4 GPT-6 Luna                               $1.9420
Opus + 4 Sonnet + 2 jam runtime + 200 search               $5.9240

token masuk kumulatif I = nS + g n(n-1)/2 (n=50, S=20000, g=3000) = 4675000
review sepadan bila biaya per klaim salah > 0,4R/3 = 0.133 R
```

## 4. `python -m pytest -q test_harness.py`

```text
14 passed in 0.15s
```

Orchestrator boleh menyalin berkas ini ke `project/tests/test_harness.py` (uji proyek tidak tercantum di OWNERSHIP,
jadi builder menaruhnya di sini, mengikuti pola M27 dan M28).

## 5. `python buat_aset_log.py`

```text
ditulis assets\models\log-swarm-kursus.js: 11.9 kB
riset proyek ini (menit teramati vs rumus ceil(N/4)*55):
  gel 1: N=6 102 vs 110
  gel 2: N=8 121 vs 110
  gel 3: N=8 107 vs 110
  gel 4: N=4 69 vs 55
  gel 5: N=8 111 vs 110
  gel 6: N=6 97 vs 110
  gel 7: N=7 116 vs 110
build proyek ini: [(1, 173), (2, 183), (3, None), (4, 103), (5, None)]
insiden: 13 | jenis: {'anggaran': 6, 'kepemilikan': 3, 'lingkungan bersama': 2, 'verifikasi': 2}
```

Sumber dan lisensi aset: `assets/models/log-swarm-kursus.NOTICE.md`.
