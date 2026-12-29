# wordvec-en

Subset 6.000 kata vektor GloVe 6B 300d untuk lab M07 (`lab-embedding-3d`, `lab-analogi`, `lab-proyeksi`,
`lab-bias-embedding`, `lab-polisemi`, hero). Dibaca dengan `VEC.unpack(VAI.assets['wordvec-en'])`.

## Sumber dan lisensi

- **Karya asal:** GloVe 6B, berkas `glove.6B.300d.txt` (Wikipedia 2014 + Gigaword 5, 6 miliar token, 400.000 kata huruf kecil).
  Pennington, J., Socher, R., Manning, C. D. (2014). *GloVe: Global Vectors for Word Representation.* EMNLP 2014.
- **URL unduhan:** <https://huggingface.co/stanfordnlp/glove/resolve/main/glove.6B.zip> (tautan utama README
  <https://github.com/stanfordnlp/GloVe>). Zip 862.182.753 byte; entri `glove.6B.300d.txt` 394.362.237 byte terkompresi /
  1.037.965.801 byte asli (central directory, dibaca 25 Des 2026).
- **Lisensi vektor:** Open Data Commons Public Domain Dedication and License (PDDL) v1.0,
  <https://opendatacommons.org/licenses/pddl/1-0/>. README resmi: "Pre-trained word vectors are made available under the
  Public Domain Dedication and License" (dicek riset R07, 24 Des 2026). Kode GloVe sendiri berlisensi Apache-2.0 (tidak dipakai).
- **Atribusi (tidak diwajibkan PDDL, tetap dicantumkan):** "Subset 6.000 kata dari GloVe 6B 300d (Pennington, Socher &
  Manning, 2014), PDDL v1.0; direduksi PCA ke 100 dimensi dan dikuantisasi int8 untuk kursus ini."

## Cara dibuat (resep R07-v1, `research/R07-embedding-kata.md` §7.0)

Perintah (dari root kursus, venv `.work/venv`, 25 Des 2026):

```bash
python modules/m07-embedding-kata/code/buat_aset_wordvec.py --lang en --cache .work/scratch/build-M07/dl --tahap unduh
python modules/m07-embedding-kata/code/buat_aset_wordvec.py --lang en --cache .work/scratch/build-M07/dl --tahap bangun
```

1. **Unduh sebagian.** Central directory zip dibaca dengan HTTP Range untuk menemukan offset entri 300d, lalu 101 MB pertama
   data deflate diambil dan didekompresi; 100.000 baris pertama (urut frekuensi) dipakai. Tidak ada berkas 862 MB yang diunduh utuh.
2. **Kata kurasi** dari 18 kategori + `geografi_id` + kata demo (494 kata, tidak ada yang hilang).
3. **Penutupan tetangga:** 10 tetangga cosine terdekat (300d, 50.000 baris pertama) untuk setiap kata polisemi, profesi, dan
   keluarga/gender, hanya token `^[a-z]+$` (+674 kata).
4. **Isi sisa** dengan token tersering yang lolos pola yang sama sampai 6.000 kata; diurutkan menurut baris asli
   (peringkat maksimum 86.646).
5. **PCA** 300 → 100 dimensi pada subset terpusat; tanda: entri |terbesar| tiap komponen positif. Varians yang dijelaskan:
   PC1–3 = 3,91% / 3,06% / 2,54%; 3 komponen 9,50%; 100 komponen 69,72%.
6. **Kuantisasi int8 simetris per vektor:** s = max|z|/127, q = round(z/s) dipotong ke [−127, 127]; dekode z ≈ q·s.
7. **Proyeksi praterhitung** (274 kata dari 11 kategori untuk `lab-proyeksi`): t-SNE scikit-learn perplexity 5/30/50
   (`init='pca', random_state=0, metric='cosine'`) dan UMAP (`n_neighbors=15, min_dist=0.1, metric='cosine', random_state=0,
   compatibility_layout=True`). Trustworthiness (k = 10): PCA 0,8672; t-SNE p30 0,9814; UMAP 0,9765.

Library: numpy 2.5.5, scikit-learn 1.10.0, umap-learn 0.6.1 (Python 3.12.10).

## Isi berkas (`format: vec-int8-v1`)

`n` 6000, `d` 100, `words` (dipisah `\n`), `q` (base64 Int8, 600.000 byte), `scale` (base64 Float32 per vektor),
`scaleDiv` 1, `cat` (indeks per kategori kurasi; satu kata bisa di beberapa kategori), `rank` (indeks baris di berkas sumber),
`evr` (varians yang dijelaskan 100 komponen), `proj` (indeks kata, kategori, metrik, koordinat `tsne5`, `tsne30`, `tsne50`, `umap`),
`meta`. Ukuran berkas JS 934.975 byte.

## Perubahan terhadap karya asal

Subset 6.000 kata; reduksi PCA ke 100 dimensi; kuantisasi int8; ditambah metadata kategori dan koordinat proyeksi 2D.

## Verifikasi

- Vektor uji resep R07 cocok persis: king (baris 691, indeks subset 642) pca3 (1,3801; 1,3038; −0,2092), s = 0,01519568…,
  q[0:8] = 91, 86, −14, −11, −1, 70, −16, 16; queen, jakarta, frog, nurse juga cocok.
- 100.000 baris pertama dari zip Hugging Face resmi **identik** (kata dan nilai float32) dengan 100.000 baris pertama mirror
  gensim-data `glove-wiki-gigaword-300` yang dipakai analisis R07. Catatan: ukuran entri 300d di zip Hugging Face
  (1.037.965.801 byte asli) berbeda dari zip server Stanford yang dicatat R07 (1.037.962.819 byte); selisihnya tidak ada di
  100.000 baris pertama.
- Selftest halaman M07 (`VAI.m07.selftest()`) memeriksa vektor uji, tetangga, analogi, bias, dan metrik proyeksi.
