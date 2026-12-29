# M27 · Prompting & Context Engineering — kode pendamping

Semua skrip dijalankan dari folder modul (`modules/m27-prompting-konteks/`) dengan Python venv kursus:

```bash
cd "d:/Thoriq/Courses/AI Generative/modules/m27-prompting-konteks"
../../.work/venv/Scripts/python.exe code/<skrip>.py
```

Di Git Bash/PowerShell Windows, set `PYTHONIOENCODING=utf-8` bila keluaran memuat karakter non-ASCII (opsi `-I`
mengabaikan variabel itu). Keluaran di bawah berasal dari satu mesin (i7-12700H, CPU, beban paralel dari agent lain)
pada 25–26 Des 2026. Harga dan batas konteks adalah snapshot dokumentasi resmi yang dibaca 24 Des 2026 (riset R27).

| Berkas | Isi | Tingkat verifikasi | Waktu |
|---|---|---|---|
| `anatomi_prompt.py` | menyusun prompt 5 komponen (tag XML) dan menghitung token tiap bagian, o200k_base | `[dijalankan]` | < 1 s |
| `sensitivitas_cpu.py` | inferensi CPU Qwen2.5-0.5B: 121 varian urutan/format/jumlah contoh; `--verify` mengukur ulang 8 varian dan membandingkan dengan aset | `[dijalankan]` (inferensi, tanpa training) | ±7–13 s per varian |
| `anggaran_riwayat.py` | persamaan anggaran konteks (5 vektor uji lab) dan pertumbuhan riwayat O(n²) vs ringkasan berkala | `[dijalankan]` | < 1 s |
| `caching_biaya.py` | biaya n permintaan dengan/tanpa cache, titik impas, efek TTL; tabel `HARGA_CACHE` bertanggal | `[dijalankan]` | < 1 s |
| `awalan_rusak.py` | token pertama yang berbeda antara dua versi system prompt (jam di awal/akhir, spasi ganda), o200k_base | `[dijalankan]` | < 1 s |
| `compaction_sim.py` | simulator compaction deterministik (kembar lab-compaction): penuh, potong, ringkas, catatan | `[dijalankan]` | < 1 s |
| `buat_aset.py` | membuat `assets/models/posisi-konteks-data.js` dan `sensitivitas-prompt.js` dari sidecar riset, lalu menurunkan ulang statistiknya | `[dijalankan]` | < 1 s |
| `test_context_budget.py` | uji `project/llm_mini/context_budget.py` dengan tokenizer proyek (M06); pytest atau skrip biasa | `[dijalankan]` | < 1 s |

Tidak ada training di folder ini. `sensitivitas_cpu.py` hanya menghitung log-peluang dua token label pada model publik
kecil. Contoh API vendor di halaman modul berlabel `[tidak dijalankan: API berbayar]` dan tidak ada di sini.

---

## 1. `anatomi_prompt.py` `[dijalankan]` (tiktoken 0.14.0)

```text
peran        25 token
tugas        71 token
dokumen      85 token
contoh       79 token
pertanyaan   20 token
total       280 token (bagian digabung dengan baris kosong)
awalan stabil 260 token = 92.9% prompt; hanya 20 token berubah per pertanyaan
```

## 2. `sensitivitas_cpu.py --verify` `[dijalankan]` (torch 2.16.0+cpu, transformers 5.27.1, Qwen2.5-0.5B rev 060db64)

Model dimuat dari cache HF lokal (`HF_HUB_OFFLINE=1`). Rekaman 121 varian dibuat agent riset pada 24 Des 2026 dengan
skrip yang sama (dibagi 6 proses `--part i --parts 6`, masing-masing ≤ 165 s); builder mengukur ulang 8 varian kunci:

```text
model dimuat dalam 13.1 s; torch 2.16.0+cpu, 4 thread
urutan   F1 [4, 0, 5, 1]               benar 47/48 (rekaman 47)  massa 0.8791 (rekaman 0.8791)  pred+ 0.5208  SAMA  [12.7 s]
urutan   F1 [1, 0, 5, 4]               benar 44/48 (rekaman 44)  massa 0.8717 (rekaman 0.8717)  pred+ 0.4167  SAMA  [11.6 s]
urutan   F4 [1, 4, 0, 5]               benar 48/48 (rekaman 48)  massa 0.9303 (rekaman 0.9303)  pred+ 0.5000  SAMA  [10.2 s]
urutan   F2 [0, 1, 4, 5]               benar 42/48 (rekaman 42)  massa 0.8517 (rekaman 0.8517)  pred+ 0.3750  SAMA  [11.1 s]
zeroshot F5 []                         benar 45/48 (rekaman 45)  massa 0.3047 (rekaman 0.3047)  pred+ 0.4792  SAMA  [8.0 s]
jumlah   F1 [3, 6]                     benar 48/48 (rekaman 48)  massa 0.6765 (rekaman 0.6765)  pred+ 0.5000  SAMA  [10.1 s]
jumlah   F1 [4, 5, 3, 1, 0, 2, 6, 7]   benar 43/48 (rekaman 43)  massa 0.9365 (rekaman 0.9365)  pred+ 0.3958  SAMA  [12.2 s]
jumlah   F1 [4, 6, 0, 5, 7, 3, 1, 2]   benar 48/48 (rekaman 48)  massa 0.9489 (rekaman 0.9489)  pred+ 0.5000  SAMA  [12.7 s]
8/8 varian identik dengan rekaman 24 Des 2026; total 101.7 s
```

"SAMA" berarti jumlah benar, string benar/salah 48 item, dan proporsi prediksi positif identik, serta massa label
berbeda < 0,001.

## 3. `anggaran_riwayat.py` `[dijalankan]`

```text
{'last': 54200, 'total': 1485000, 'maks': 54200, 'eff_cache': None}
{'last': 54200, 'total': 1485000, 'maks': 54200, 'eff_cache': 210830.0}
{'last': 15700, 'total': 545000, 'maks': 15700, 'eff_cache': None}
{'model': 'claude-opus-5-6', 'tools': 56568, 'history': 97500, 'input': 157068, 'terpakai': 197068, 'sisa': 802932, 'persen_tools': 5.66, 'persen_riwayat': 9.75, 'peringatan': []}
{'model': 'gpt-6.3-astra', 'tools': 54984, 'history': 97500, 'input': 275484, 'terpakai': 315484, 'sisa': 734516, 'persen_tools': 5.24, 'persen_riwayat': 9.29, 'peringatan': ['tarif konteks panjang']}
{'model': 'claude-haiku-5-5', 'tools': 5286, 'history': 30000, 'input': 97286, 'terpakai': 101286, 'sisa': 898714, 'persen_tools': 0.53, 'persen_riwayat': 3.0, 'peringatan': []}
{'model': 'claude-haiku-5-5', 'tools': 5286, 'history': 30000, 'input': 100286, 'terpakai': 104286, 'sisa': 895714, 'persen_tools': 0.53, 'persen_riwayat': 3.0, 'peringatan': ['tarif konteks panjang']}
{'model': 'qwen2.5-0.5b', 'tools': 5000, 'history': 15000, 'input': 21000, 'terpakai': 22000, 'sisa': 10768, 'persen_tools': 15.26, 'persen_riwayat': 45.78, 'peringatan': []}
{'model': 'stories260k', 'tools': 0, 'history': 0, 'input': 400, 'terpakai': 512, 'sisa': 0, 'persen_tools': 0.0, 'persen_riwayat': 0.0, 'peringatan': []}
{'model': 'stories260k', 'tools': 0, 'history': 0, 'input': 401, 'terpakai': 513, 'sisa': -1, 'persen_tools': 0.0, 'persen_riwayat': 0.0, 'peringatan': ['melebihi context window']}
{'model': 'qwen2.5-0.5b', 'tools': 54984, 'history': 97500, 'input': 155484, 'terpakai': 195484, 'sisa': -162716, 'persen_tools': 167.8, 'persen_riwayat': 297.55, 'peringatan': ['melebihi context window']}
tool + riwayat agent coding = 154068 ; rasio terhadap thinking + keluaran = 3.85
kuis4 sisa dokumen = 768000
S5000 u200 a800 n50           {'last': 54200, 'total': 1485000, 'maks': 54200, 'eff_cache': None} | rumus tertutup 1485000
  + cache c0.1 w1.25          {'last': 54200, 'total': 1485000, 'maks': 54200, 'eff_cache': 210830.0}
  ringkas m10 s1500           {'last': 15700, 'total': 545000, 'maks': 15700, 'eff_cache': None} | rumus 545000
S5000 u200 a800 n100          {'last': 104200, 'total': 5470000, 'maks': 104200, 'eff_cache': None}
  ringkas m10 s1500 n100      {'last': 15700, 'total': 1105000, 'maks': 15700, 'eff_cache': None}
kuis3: S2000 u100 a400 n10    {'last': 6600, 'total': 43500, 'maks': 6600, 'eff_cache': None}
```

Tiga baris pertama sama dengan cuplikan di halaman (bagian Compaction). Semua vektor uji lab anggaran (riset R27 §7.1)
dan hitungan pertumbuhan riwayat (§4.4) cocok.

## 4. `caching_biaya.py` `[dijalankan]`

```text
(4.36, 0.8, 81.65)
(4.36, 5.36, -22.94)
2.1111 2.5789
harga per 2026-12-24
opus56_P50k_q500_o800_n20_5m        (4.36, 0.8, 81.65)
opus56_tiap_permintaan_lewat_TTL    (4.36, 5.36, -22.94)
opus56_1h                           (4.36, 0.95, 78.21)
astra_30m                           (8.72, 1.6, 81.65)
luna_30m                            (0.109, 0.02475, 77.29)
carbon_implisit                     (4.36, 0.75, 82.8)
fable52_5m                          (8.72, 1.41, 83.83)
deepseek_flash                      (0.1611, 0.02145, 86.69)
breakeven w1.25 c0.1 = 1.2778 | w1.25 c0.05 = 1.2632 | w2 c0.1 = 2.1111 | w2.5 c0.05 = 2.5789
cek dokumen OpenAI: 1 tulis + 1 baca = 1.35 x ; 1 tulis + 9 baca = 2.15 x
kuis1 bagian awalan dengan cache = $0.4400 ; tanpa = $4.0000
system 3000 x 50 giliran: tanpa cache 150000 token; dengan cache 11100 token-setara (7.4%)
cache 100000 x 0.05 = 5000 token-setara ; ringkasan 20000 x 1.25 = 25000 token-setara
astra 280000 in + 2000 out (Long) = $4.60
optimasi gpt-6-luna: 16200 panggilan, tanpa cache $2.43
optimasi claude-opus-5-6: 16200 panggilan, tanpa cache $97.20
optimasi claude-opus-5-6 dengan cache awalan kandidat (5 menit): $48.26
```

Tiga baris pertama sama dengan cuplikan di halaman (bagian Prompt caching). Kunci Latihan 27.2 (P = 40.000, q = 500,
o = 800, n = 100, Opus 5.6) dihitung dengan fungsi yang sama:

```text
5m gap2  (17.8, 2.792, 84.31)
1h gap2  (17.8, 2.912, 83.64)
5m gap10 (17.8, 21.8, -22.47)
1h gap10 (17.8, 2.912, 83.64)
```

## 5. `awalan_rusak.py` `[dijalankan]` (tiktoken 0.14.0 o200k_base)

```text
token inti: 61
jam_di_awal   token 77 vs 77; token pertama berbeda di indeks 14 -> 14 token awalan dipakai ulang
jam_di_akhir  token 77 vs 77; token pertama berbeda di indeks 75 -> 75 token awalan dipakai ulang
spasi_ganda   token 61 vs 62; token pertama berbeda di indeks 42 -> 42 token awalan dipakai ulang
14 token pertama (jam di awal): W|aktu| sekarang|:| |202|6|-|12|-|24| |10|:
token ke-15 versi 1 vs 2: '15' vs '16'
awalan 50000 token, jam di awal : 49986 token ditulis ulang tiap menit
awalan 50000 token, jam di akhir: 2 token terakhir ditulis ulang, 49998 token tetap dibaca dari cache
```

Lab caching menokenisasi teks yang sama di browser dengan `TXT.tok` + aset `tok-modern` (o200k_base) dan memeriksa
14 / 75 / 42 di selftest.

## 6. `compaction_sim.py` `[dijalankan]`

```text
u(1..5) = [97, 134, 81, 118, 65]  a(1..5) = [233, 286, 339, 392, 205]
token giliran 1..8 = [330, 420, 420, 1410, 270, 360, 450, 1350]  total riwayat 30 giliran = 18630
penuh                  total  287385  maks  18900  selamat 10/10  hilang []
potong                 total  112935  maks   4677  selamat  1/10  hilang ['F4', 'F6', 'F2', 'F8', 'F3', 'F5', 'F1', 'F10', 'F7']
ringkas                total   97321  maks   4346  selamat  6/10  hilang ['F4', 'F8', 'F10', 'F7']
catatan                total   76093  maks   3162  selamat  8/10  hilang ['F9', 'F8']
ringkas cap=80         total   97785  maks   4346  selamat 10/10  hilang []
potong L=8000          total  197415  maks   8702  selamat  3/10  hilang ['F4', 'F6', 'F2', 'F3', 'F5', 'F1', 'F7']
catatan min_imp_note=1 total   76297  maks   3177  selamat 10/10  hilang []
ringkas cap=0          total   95145  maks   4346  selamat  1/10  hilang ['F4', 'F6', 'F2', 'F8', 'F3', 'F5', 'F1', 'F10', 'F7']
```

Enam baris pertama strategi = tabel riset R27 §7.4. Catatan: dengan `cap = 0` ringkasan kosong sehingga simulator tidak
menambah overhead 60 token (riset menulis "hanya overhead"; angka di atas mengikuti kode).

## 7. `buat_aset.py` `[dijalankan]`

```text
posisi-konteks-data.js 3.1 kB ; sensitivitas-prompt.js 16.7 kB
jumlah varian 121 | per eksperimen {'zeroshot': 5, 'urutan': 96, 'jumlah': 20}
kunci unik 121
F1: n 24 min 43 median 46.0 maks 47 mean 45.92 hist {43: 1, 44: 3, 45: 4, 46: 5, 47: 11}
F2: n 24 min 42 median 44.5 maks 46 mean 44.29 hist {42: 2, 43: 3, 44: 7, 45: 10, 46: 2}
F4: n 24 min 43 median 45.5 maks 48 mean 45.67 hist {43: 2, 44: 1, 45: 9, 46: 4, 47: 7, 48: 1}
F5: n 24 min 43 median 45.0 maks 47 mean 44.96 hist {43: 3, 44: 5, 45: 7, 46: 8, 47: 1}
semua 96: min 42 median 45.0 maks 48 mean 45.21
zero-shot: {'F1': (44, 0.2175), 'F2': (44, 0.4467), 'F3': (44, 0.0742), 'F4': (43, 0.0143), 'F5': (45, 0.3047)}
  recency F1|positif: frac_pos 0.517 akurasi 97.57%
  recency F1|negatif: frac_pos 0.438 akurasi 93.75%
  recency F2|positif: frac_pos 0.465 akurasi 93.06%
  recency F2|negatif: frac_pos 0.415 akurasi 91.49%
  recency F4|positif: frac_pos 0.495 akurasi 95.66%
  recency F4|negatif: frac_pos 0.446 akurasi 94.62%
  recency F5|positif: frac_pos 0.464 akurasi 94.62%
  recency F5|negatif: frac_pos 0.427 akurasi 92.71%
  k=1 contoh [0] (positif): benar 44, frac_pos 0.5833
  k=1 contoh [1] (positif): benar 42, frac_pos 0.625
  k=1 contoh [2] (positif): benar 43, frac_pos 0.6042
  k=1 contoh [3] (positif): benar 43, frac_pos 0.6042
  k=1 contoh [4] (negatif): benar 46, frac_pos 0.5417
  k=1 contoh [5] (negatif): benar 46, frac_pos 0.5417
  k=1 contoh [6] (negatif): benar 45, frac_pos 0.5625
  k=1 contoh [7] (negatif): benar 42, frac_pos 0.625
  k=1: n 8 min 42 median 43.5 maks 46 rata-rata 91.4%
  k=2: n 6 min 46 median 47.0 maks 48 rata-rata 97.6%
  k=4: n 24 min 43 median 46.0 maks 47 rata-rata 95.7%
  k=8: n 6 min 43 median 46.0 maks 48 rata-rata 95.1%
terbaik F4 [1, 4, 0, 5] 48 | terburuk F2 [0, 1, 4, 5] 42 | McNemar b01 6 b10 0 p eksak 0.03125
Wilson 95%: {40: (70.4, 91.3), 42: (75.3, 94.1), 43: (77.8, 95.5), 44: (80.4, 96.7), 45: (83.2, 97.9), 46: (86.0, 98.8), 47: (89.1, 99.6), 48: (92.6, 100.0)}
item paling sering salah (dari 96): [('Tasnya ringan tapi muat banyak barang.', 73), ('Sambalnya pedas pas, bikin nagih.', 72), ('Layarnya tajam, warnanya cerah sekali.', 51), ('Layarnya bergaris setelah seminggu dipakai.', 38)]
Spearman: {'F1-F2': 0.632, 'F1-F4': 0.469, 'F1-F5': 0.719, 'F2-F4': 0.343, 'F2-F5': 0.695, 'F4-F5': 0.604}
rel 20 = [0.0, 0.2105, 0.4737, 0.7368, 1.0] ; rel 30 = [0.0, 0.1379, 0.3103, 0.4828, 0.6552, 0.8276, 1.0]
GPT-3.5 16K 20 dok x=0,5 -> 54.23
GPT-3.5 16K x=0 tok 2200 -> 76.207
GPT-3.5 16K x=0,5 tok 3500 -> 52.854
kedalaman U GPT-3.5-Turbo (16K): [15.9, 21.6, 22.9] ; min 30 dok 50.5 vs closed-book 56.0
kedalaman U Claude-1.3 (100K): [4.8, 4.1, 5.1] ; min 30 dok 54.9 vs closed-book 48.2
kedalaman U LongChat-13B (16K): [13.6, 16.1, 15.6] ; min 30 dok 51.3 vs closed-book 35.0
kedalaman U MPT-30B-Instruct: [4.0, 4.5, 5.1] ; min 30 dok 49.0 vs closed-book 31.5
MiMo-v2-Flash tengah 64K (with_solutions) = 8
DeepSeek-V4-Pro tengah (with_solutions) = [98, 98, 96]
DeepSeek-V4-Pro tengah (questions_only_v2) = [68, 84, 82]
questions_only_v2: penurunan tengah vs akhir 16 sampai 56 poin
```

Koreksi kecil terhadap riset §2.2/§7.5 yang terlihat dari data mentah: contoh positif tunggal mendorong 58,3–62,5%
prediksi positif (riset: 60–62,5%), dan contoh negatif tunggal [7] "Aplikasinya sering macet, buang-buang waktu."
hanya memberi 42 benar dengan 62,5% prediksi positif (riset: negatif tunggal 45–46). Tiga contoh negatif lain 45–46.

## 8. `test_context_budget.py` `[dijalankan]` (proyek `llm_mini.context_budget`, tokenizer proyek M06)

```bash
../../.work/venv/Scripts/python.exe -I code/test_context_budget.py
../../.work/venv/Scripts/python.exe -m pytest -q code/test_context_budget.py
```

```text
tokenizer proyek: 394 token (256 byte + 138 merge), dilatih 0.0 s
anggaran: {'system': 8, 'tools': 158, 'history': 2057, 'documents': 0, 'thinking': 0} terpakai 2735 sisa 5457 melebihi False
potong ke 1.000 token: 41 -> 19 pesan; pesan pertama (pinned) tetap: Nama saya Sari, anggaran...
compact (trigger 1.000, keep_last 4): 41 -> 6 pesan; token riwayat 2057 -> 273
overhead ChatML per pesan, tokenizer proyek: 26.7 token (angka praktis: 4)
overhead ChatML per pesan, tiktoken o200k_base: 13.0 token
semua uji lolos dalam 0.6 s
```

pytest: `4 passed in 0.22s`. Doctest berkas proyek (`python -m doctest -v llm_mini/context_budget.py` dari `project/`):
`5 passed and 0 failed`.
