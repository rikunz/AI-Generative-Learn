# M15 · Kode pendamping — Data untuk LLM

Semua skrip dijalankan di mesin pembuat kursus pada **25 Desember 2026** (Windows 11, CPU, venv kursus
`.work/venv`: Python 3.12.10, datasketch 2.1.0, datasets 5.2.0, numpy 2.5.5). Keluaran di bawah adalah keluaran
asli (disalin dari terminal). Jalankan dari folder modul `modules/m15-data-llm/`:

```bash
..\..\.work\venv\Scripts\python.exe code\<skrip>.py
```

Di Windows, cetakan berisi karakter non-ASCII butuh `PYTHONIOENCODING=utf-8` bila keluaran dialihkan ke berkas.
Tidak ada skrip yang melatih model; semua tingkat verifikasinya `[dijalankan]` kecuali dicatat lain.

| Berkas | Isi | Tingkat | Waktu (satu mesin, beban paralel) |
|---|---|---|---|
| `../../../project/llm_mini/data.py` | proyek benang merah: teks → token → shard biner + manifest sha256; `minhash_signature` identik datasketch | [dijalankan] | 0,2–0,3 s |
| `uji_data.py` | 17 pemeriksaan untuk `data.py` (jumlah token, sha256 = train.bin M13, bit dibalik, lebar ID, paritas MinHash, jebakan memmap Windows) | [dijalankan] (uji, < 3 s) | 1,5–2,3 s |
| `minhash_dari_nol.py` | MinHash `affine32`, `legacy`, dan skema kursus dari nol; paritas dengan datasketch; LSH; kurva S | [dijalankan] | 1,0–1,3 s |
| `pipeline_mini.py` | pipeline kurasi mainan 210 dokumen; menulis `out/pipeline_trace.json` untuk lab 3D | [dijalankan] | 0,5–0,7 s (satu ambang) |
| `kontaminasi_mini.py` | detektor kontaminasi n-gram + model skor ilustratif (kembar lab-kontaminasi) | [dijalankan] | 1,5–3,2 s |
| `datasets_luring.py` | `load_dataset("text")`, `map(batched=True)`, streaming, `shuffle` 5.x vs 4.x | [dijalankan] | 12–132 s (impor bisa mengantre slot torch) |
| `out/pipeline_trace.json` | jejak per dokumen (label, tahap dibuang, alasan filter) untuk ambang 0,5–0,9 | keluaran `pipeline_mini.py` | — |

---

## 1. `project/llm_mini/data.py` (CLI)

Dari folder `project/`:

```bash
python -m llm_mini.data --out data/bahasa_mini_shards --shard_tokens 50000
```

```text
train 142615 [('train_00000.bin', 50000, 100000, 'c62786c08ec19956'), ('train_00001.bin', 50000, 100000, 'cedeec10744c1175'), ('train_00002.bin', 42615, 85230, '0eebcfd960415b2d')]
val 14229 [('val_00000.bin', 14229, 28458, 'c9cce9595c699d83')]
dtype <u2 | vocab 88 | eos 1 | vocab_sha256 3fe443dd809a8f5e
aliran train: 285230 byte | sha256 5e971c97ce8247d871d6356af938318a6e0baaaff6b8a0433740f8f91de26ba8
verify: OK | waktu 0.23 s
```

Gabungan tiga shard train identik byte demi byte dengan `train.bin` yang ditulis `prepare_mini.py` (M13):
sha256 aliran = `5e971c97…de26ba8` (vektor uji R15).

## 2. `uji_data.py`

```text
[OK ] train 142.615 token dalam 3 shard  (142615 token, shard [50000, 50000, 42615])
[OK ] val 14.229 token  (14229)
[OK ] dtype '<u2' untuk vocab 88  (<u2, vocab 88)
[OK ] ukuran berkas = n_tokens × 2  ([100000, 100000, 85230])
[OK ] sha256 per shard = vektor uji R15
[OK ] sha256 aliran train = train.bin M13 (R15)  (5e971c97ce8247d8…)
[OK ] gabungan shard identik byte demi byte dengan prepare_mini (M13)
[OK ] 10 ID pertama [4, 55, 22, 2, 75, 58, 22, 69, 2, 1]  ([4, 55, 22, 2, 75, 58, 22, 69, 2, 1])
[OK ] verify() kosong
[OK ] verify() menangkap 1 bit yang dibalik  (['train_00001.bin: sha256 berbeda'])
[OK ] Windows: menulis ulang shard yang masih di-memmap gagal  (OSError: [Errno 22] Invalid argument)
[OK ] sesudah del memmap: tulis ulang + verify OK
[OK ] dtype_for_vocab(65.536) = 2 byte, (65.537) = 4 byte
[OK ] write_shards: ID ≤ 99 → '<u2', 300 token / 128 = 3 shard
[OK ] write_shards: ID 70.000 → '<u4', split train + val
[OK ] ID 70.000 ke uint16 ditolak (bukan dibungkus diam-diam)
[OK ] minhash_signature == datasketch MinHash (affine32, K = 128 dan 256)  (Ĵ(D1, D2) = 0.8281, J = 0.8333)

17/17 lolos · 1.51 s
```

Catatan: pesan galat Windows bergantung cara menulis. Menulis ulang dengan `open(..., "wb")` (yang dipakai
`prepare_bahasa_mini`) memberi `OSError: [Errno 22] Invalid argument`; `open(..., "r+b").truncate(0)` memberi
`PermissionError: [Errno 13]` (diamati saat menyiapkan uji ini).

## 3. `minhash_dari_nol.py`

```text
1) Shingle: kata-3 {'D1': 11, 'D2': 11, 'D3': 11, 'D4': 7} | karakter-5 {'D1': 58, 'D2': 58, 'D3': 58, 'D4': 49}
   Jaccard eksak (kata-3 | karakter-5):
   D1-D2: 10/12 = 0.8333 | 53/63 = 0.8413
   D1-D3: 10/12 = 0.8333 | 55/61 = 0.9016
   D2-D3: 9/13 = 0.6923 | 50/66 = 0.7576
   D1-D4: 0/18 = 0.0000 | 1/106 = 0.0094
   D2-D4: 0/18 = 0.0000 | 6/101 = 0.0594

2) Paritas dengan datasketch 2.1.0 (skema bawaan: affine32)
   dari-nol == datasketch (affine32, K = 128, 4 dokumen): True
   dari-nol == datasketch (legacy, K = 128, 4 dokumen): True
   affine32 vs legacy → ValueError: Cannot compute Jaccard given MinHash with different permutation schemes
   sha1_hash32('budi membeli buku') = 4014816853 → fmix32 = 886992164

3) Estimasi datasketch (affine32, seed 1), kata-3:
   K =  16: D1-D2 0.8125 | D1-D3 0.7500 | D2-D3 0.6250
   K =  32: D1-D2 0.7812 | D1-D3 0.9375 | D2-D3 0.7500
   K =  64: D1-D2 0.7812 | D1-D3 0.7656 | D2-D3 0.5781
   K = 128: D1-D2 0.8281 | D1-D3 0.7656 | D2-D3 0.6250
   K = 256: D1-D2 0.8477 | D1-D3 0.8125 | D2-D3 0.6914

4) Skema kursus (FNV-1a + fmix32 + mulberry32 seed 1948) = lab-minhash:
   fnv1a32('') = 2166136261 | fnv1a32('a') = 3826002220 | fnv1a32('budi membeli buku') = 3047079109 → fmix32 = 3271715134
   A[0..3] = [1194717815, 3943482323, 172573997, 1041179655] | B[0..3] = [3377629906, 3715504277, 4061781834, 387457984]
   tanda tangan D1, K = 8: [483570260, 488794998, 424763241, 304545181, 54867958, 18830415, 240640050, 125195898]
   tanda tangan D2, K = 8: [483570260, 455077594, 424763241, 304545181, 54867958, 18830415, 240139523, 125195898]
   tanda tangan D3, K = 8: [483570260, 488794998, 424763241, 304545181, 54867958, 18830415, 240640050, 125195898]
   posisi sama K = 8: D1-D2 6 | D1-D3 8
   tanda tangan K kecil = awalan tanda tangan K = 256: True
   K =  16: D1-D2 0.7500 | D1-D3 0.6875 | D2-D3 0.5000 | D1-D4 0.0000 | D2-D4 0.0000
   K =  32: D1-D2 0.8125 | D1-D3 0.7812 | D2-D3 0.6250 | D1-D4 0.0000 | D2-D4 0.0000
   K =  64: D1-D2 0.7969 | D1-D3 0.8125 | D2-D3 0.6562 | D1-D4 0.0000 | D2-D4 0.0000
   K = 128: D1-D2 0.7969 | D1-D3 0.8281 | D2-D3 0.6641 | D1-D4 0.0000 | D2-D4 0.0000
   K = 256: D1-D2 0.8008 | D1-D3 0.8281 | D2-D3 0.6641 | D1-D4 0.0000 | D2-D4 0.0000
   pita cocok b = 16, r = 8: D1-D2 2; D1-D3 7; D2-D3 0; D1-D4 0; D2-D4 0 → kandidat [('D1', 'D2'), ('D1', 'D3')]
   pita cocok b = 32, r = 4: D1-D2 11; D1-D3 18; D2-D3 6; D1-D4 0; D2-D4 0 → kandidat [('D1', 'D2'), ('D1', 'D3'), ('D2', 'D3')]
   pita cocok b = 8, r = 16: D1-D2 0; D1-D3 0; D2-D3 0; D1-D4 0; D2-D4 0 → kandidat []

5) datasketch MinHashLSH: (b, r) dari threshold (bobot galat 0,5/0,5), K = 128
   threshold 0.5: (b, r) = (25, 5) | query D1 → ['D1', 'D2', 'D3'] | P(10/12) = 1.0000
   threshold 0.7: (b, r) = (14, 9) | query D1 → ['D1', 'D2', 'D3'] | P(10/12) = 0.9510
   threshold 0.8: (b, r) = (9, 13) | query D1 → ['D1', 'D2'] | P(10/12) = 0.5865
   threshold 0.9: (b, r) = (5, 25) | query D1 → ['D1'] | P(10/12) = 0.0513

6) Kurva S P(s) = 1 − (1 − s^r)^b dan ambang ≈ (1/b)^(1/r):
   contoh     b =  20, r =  5: ambang 0.5493 | P(0.50) = 0.4701 P(0.60) = 0.8019 P(0.70) = 0.9748 P(0.75) = 0.9956 P(0.80) = 0.9996 P(0.90) = 1.0000
   kursus     b =  16, r =  8: ambang 0.7071 | P(0.50) = 0.0607 P(0.60) = 0.2374 P(0.70) = 0.6133 P(0.75) = 0.8151 P(0.80) = 0.9470 P(0.90) = 0.9999
   t = 0,8    b =   9, r = 13: ambang 0.8445 | P(0.50) = 0.0011 P(0.60) = 0.0117 P(0.70) = 0.0839 P(0.75) = 0.1946 P(0.80) = 0.3988 P(0.90) = 0.9286
   FineWeb    b =  14, r =  8: ambang 0.7190 | P(0.50) = 0.0533 P(0.60) = 0.2111 P(0.70) = 0.5645 P(0.75) = 0.7716 P(0.80) = 0.9235 P(0.90) = 0.9996
   RefinedWeb b = 450, r = 20: ambang 0.7368 | P(0.50) = 0.0004 P(0.60) = 0.0163 P(0.70) = 0.3018 P(0.75) = 0.7605 P(0.80) = 0.9946 P(0.90) = 1.0000
   RefinedWeb dibaca harfiah 20 pita × 450 baris: P(0,8) = 0.00e+00

7) Simpangan baku penduga √(J(1−J)/K), J = 10/12: K = 16: 0.0932, K = 64: 0.0466, K = 128: 0.0329, K = 256: 0.0233
   1 miliar dokumen: 5.000e+17 pasangan brute force; LSH 16 × 8: 16 lookup per dokumen

waktu 1.02 s
```

## 4. `pipeline_mini.py`

```text
ambang dedup hampir = 0.7, num_perm = 128, (b, r) = (14, 9)
tahap                             dok   %dok     byte  %byte
0 mentah (HTML)                   210  100.0   101036  100.0
1 ekstrak teks                    210  100.0    64386   63.7
2 deteksi bahasa (id)             186   88.6    56852   56.3
3 dedup persis (sha256)           167   79.5    49954   49.4
4 dedup hampir (MinHash+LSH)      139   66.2    41250   40.8
5 filter kualitas                 131   62.4    40078   39.7
6 hapus PII                       131   62.4    39607   39.2
token (byte+EOS): 39738 | shard: 10 | PII diganti: 45 | kandidat LSH yang ditolak verifikasi Jaccard: 0
alasan filter kualitas: {'lolos': 131, 'tanda baca akhir': 1, 'rasio simbol': 1, 'jumlah kata': 6}
  0 mentah (HTML)                  {'baik': 110, 'pii': 15, 'duplikat': 20, 'hampir': 20, 'inggris': 20, 'spam': 15, 'pendek': 10}
  1 ekstrak teks                   {'baik': 110, 'pii': 15, 'duplikat': 20, 'hampir': 20, 'inggris': 20, 'spam': 15, 'pendek': 10}
  2 deteksi bahasa (id)            {'baik': 109, 'pii': 15, 'duplikat': 20, 'hampir': 20, 'inggris': 0, 'spam': 15, 'pendek': 7}
  3 dedup persis (sha256)          {'baik': 105, 'pii': 15, 'duplikat': 16, 'hampir': 20, 'inggris': 0, 'spam': 4, 'pendek': 7}
  4 dedup hampir (MinHash+LSH)     {'baik': 91, 'pii': 15, 'duplikat': 11, 'hampir': 14, 'inggris': 0, 'spam': 1, 'pendek': 7}
  5 filter kualitas                {'baik': 91, 'pii': 15, 'duplikat': 11, 'hampir': 14, 'inggris': 0, 'spam': 0, 'pendek': 0}
  6 hapus PII                      {'baik': 91, 'pii': 15, 'duplikat': 11, 'hampir': 14, 'inggris': 0, 'spam': 0, 'pendek': 0}
verify: OK
waktu 0.26 s

ambang lain (dokumen per tahap 0–6):
  0.5: (b, r) = (25, 5) | 210/210/186/167/131/126/126 | byte akhir 38244 | token 38370 | shard 10 | ditolak verifikasi 7
  0.6: (b, r) = (18, 7) | 210/210/186/167/136/128/128 | byte akhir 38809 | token 38937 | shard 10 | ditolak verifikasi 2
  0.7: (b, r) = (14, 9) | 210/210/186/167/139/131/131 | byte akhir 39607 | token 39738 | shard 10 | ditolak verifikasi 0
  0.8: (b, r) = (9, 13) | 210/210/186/167/160/152/152 | byte akhir 45758 | token 45910 | shard 12 | ditolak verifikasi 4
  0.9: (b, r) = (5, 25) | 210/210/186/167/164/156/156 | byte akhir 47052 | token 47208 | shard 12 | ditolak verifikasi 0
jejak per dokumen → code\out\pipeline_trace.json
```

Komposisi per label pada ambang 0,7 (dari `out/pipeline_trace.json`): deteksi bahasa membuang 20 Inggris,
3 pendek, 1 artikel baik; dedup persis 11 spam, 4 duplikat, 4 baik (dokumen asli yang salinannya muncul lebih dulu);
dedup hampir 14 baik, 6 hampir-duplikat, 5 duplikat, 3 spam; filter kualitas 7 pendek (6 jumlah kata, 1 tanda
baca akhir) dan 1 spam (rasio simbol). Pada ambang 0,5, dedup hampir juga membuang 3 dokumen pendek yang isinya
berbeda tetapi berbagi teks navigasi (Jaccard 0,52–0,57 dengan dokumen pendek lain).

## 5. `kontaminasi_mini.py`

```text
korpus: 20000 kalimat, 142615 token (termasuk </s>)
contoh soal: apa hewan budi ? anjing . | hewan budi berwarna apa ? putih . | budi tinggal di mana ? sawah . | satu tambah dua sama dengan apa ? tiga .
contoh parafrase: hewan budi adalah apa ? anjing . | berwarna apa hewan budi ? putih . | di mana budi tinggal ? sawah . | apa satu tambah dua ? tiga .
canary kursus: KANARI-BAHASA-MINI v1 036abae34c8320c7
ada '?' di korpus? False

Tanpa bocoran (aturan >= 1 n-gram):
  n =  3: 12/24 → [2, 5, 8, 11, 14, 17, 18, 19, 20, 21, 22, 23]
  n =  4:  6/24 → [18, 19, 20, 21, 22, 23]
  n =  5:  6/24 → [18, 19, 20, 21, 22, 23]
  n =  6:  0/24 → []
  n =  8:  0/24 → []
  n = 13:  0/24 → []

Preset bocoran (0–5 persis, 6–11 parafrase), aturan >= 1 n-gram:
  n =  3: 23/24 → [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23]
  n =  4: 20/24 → [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 11, 13, 14, 17, 18, 19, 20, 21, 22, 23]
  n =  5: 15/24 → [0, 1, 2, 3, 4, 5, 7, 13, 17, 18, 19, 20, 21, 22, 23]
  n =  6:  7/24 → [0, 1, 2, 3, 4, 5, 17]
  n =  8:  6/24 → [0, 1, 2, 3, 4, 5]
  n = 13:  6/24 → [0, 1, 2, 3, 4, 5]

Preset bocoran, aturan cakupan >= τ:
  n =  3, τ = 0.5: 23/24 → [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23]
  n =  3, τ = 0.8: 12/24 → [0, 1, 2, 3, 4, 5, 6, 8, 9, 11, 14, 17]
  n =  4, τ = 0.5: 20/24 → [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 11, 13, 14, 17, 18, 19, 20, 21, 22, 23]
  n =  4, τ = 0.8:  7/24 → [0, 1, 2, 3, 4, 5, 17]
  n =  5, τ = 0.5: 15/24 → [0, 1, 2, 3, 4, 5, 7, 13, 17, 18, 19, 20, 21, 22, 23]
  n =  5, τ = 0.8:  7/24 → [0, 1, 2, 3, 4, 5, 17]
  n =  8, τ = 0.5:  6/24 → [0, 1, 2, 3, 4, 5]
  n =  8, τ = 0.8:  6/24 → [0, 1, 2, 3, 4, 5]

Cakupan per soal (n = 4, preset): [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.667, 0.714, 0.571, 0.667, 0.0, 0.571, 0.0, 0.714, 0.571, 0.0, 0.0, 0.857, 0.556, 0.556, 0.556, 0.556, 0.556, 0.556]
Cakupan soal 7 dan 13 (n = 5): [0.714, 0.714]

Skor (p = 0,40, q = 0,85, n = 8): tampak 0.6625 | bersih (buang yang terdeteksi) 0.5500 | jujur 0.40
Skor n = 3: tampak 0.6625 | bersih 0.4000 (hanya 1 soal tersisa)

waktu 1.55 s
```

## 6. `datasets_luring.py`

```text
datasets 5.2.0 | import 124.9 s
load_dataset punya trust_remote_code? False

1) load_dataset('text'): Dataset 6 baris | ['text'] | baris ke-2: {'text': ''}
2) map(batched=True): ['text', 'n_kata'] | n_kata = [6, 4, 0, 5, 7, 6] | tipe ds2['n_kata']: Column

3) streaming: IterableDataset | n_shards = 4
   tanpa shuffle         : [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19]
   shuffle bawaan (5.x)  : [0, 5, 11, 16, 10, 1, 17, 12, 7, 2, 15, 6, 18, 8, 13, 3, 19, 4, 9, 14]
   max_buffer_input_shards=1: [18, 17, 10, 19, 16, 12, 13, 14, 5, 6, 15, 11, 7, 9, 8, 0, 1, 4, 3, 2]
   seed sama → urutan sama: True
   set_epoch(1)          : [0, 5, 11, 16, 10, 15, 1, 17, 6, 2, 13, 7, 12, 8, 14, 18, 19, 4, 3, 9]

waktu total 131.7 s
```

Jalan pertama (tanpa antrean slot torch) mengimpor `datasets` dalam 3,9 s dan memberi urutan yang sama persis.
Urutan `max_buffer_input_shards=1` di sini berbeda dari catatan riset R15 §4.5 karena sumbernya berbeda (riset
memakai `Dataset.from_dict(...).to_iterable_dataset(num_shards=4)`, skrip ini empat berkas teks); urutan
bawaan 5.x dan `set_epoch(1)` sama dengan riset.

---

## Kode yang tidak dijalankan

Contoh skala nyata di halaman (`fineweb_ke_shard.py`, streaming FineWeb-Edu sample-10BT ke shard 10⁸ token) diberi
label `[tidak dijalankan: unduhan ratusan GB; jaringan mesin pembuat ±290 KB/s]`.
