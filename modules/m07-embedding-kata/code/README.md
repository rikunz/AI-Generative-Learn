# M07 — kode pendamping

Skrip Python untuk modul **Word Embedding Klasik & Geometri Ruang Vektor**. Jalankan dari folder modul
(`modules/m07-embedding-kata/`) dengan venv kursus. Semua keluaran di bawah adalah keluaran nyata di mesin pembuat
(Windows 11, i7-12700H, CPU saja, Python 3.12.10, torch 2.16.0+cpu, numpy 2.5.5, scikit-learn 1.10.0, gensim 4.4.0,
umap-learn 0.6.1, tensorboard 2.22.0), 25 Des 2026. Waktu adalah satu mesin dengan beban paralel.

Tidak ada training sungguhan di sini. Dua skrip berlabel `[smoke]` melatih model mainan (304 dan 2.432 parameter) beberapa
detik, hanya untuk membuktikan kode berjalan dan loss turun.

| Berkas | Tingkat | Isi |
|---|---|---|
| `one_hot_lookup.py` | `[dijalankan]` | one-hot × W = lookup baris; `nn.Embedding`, `from_pretrained(freeze=...)` |
| `pmi_svd.py` | `[dijalankan]` | tabel 5×5 PMI/PPMI/SVD dan Bahasa Mini: co-occurrence → PPMI → peta 2D, kemurnian |
| `cek_gradien_sgns.py` | `[dijalankan]` | satu langkah SGNS dengan angka + cek gradien numerik |
| `word2vec_sgns_dari_nol.py` | `[smoke]` | SGNS dari nol: mode numpy (persis lab live) dan mode torch (dua `nn.Embedding`) |
| `word2vec_gensim.py` | `[smoke]` | `gensim.models.Word2Vec` pada Bahasa Mini |
| `ngram_fasttext.py` | `[dijalankan]` | n-gram karakter + hash FNV-1a ala fastText |
| `eksplorasi_vektor.py` | `[dijalankan]` | tetangga, analogi, bias, WEAT, polisemi pada aset kursus; `--full` memuat GloVe 100d utuh |
| `ekspor_projector.py` | `[dijalankan]` | ekspor ke TensorBoard Embedding Projector + TSV polos |
| `buat_aset_wordvec.py` | `[dijalankan]` | pembuat aset `wordvec-en` dan `sa/wordvec-id` (skrip pemelihara, bukan latihan) |

Butuh: `numpy`; `torch` untuk `one_hot_lookup.py`, mode torch, dan `ekspor_projector.py` (+ `tensorboard`); `gensim` untuk
`word2vec_gensim.py` dan `--full`; `scikit-learn` + `umap-learn` hanya untuk pembuat aset. Bahasa Mini diimpor dari
`project/llm_mini/bahasa_mini.py` (path ditambahkan otomatis).

---

## one_hot_lookup.py `[dijalankan]`

```bash
python code/one_hot_lookup.py
```
```
True
torch.Size([3, 3]) [0.0, 0.0, 1.0, 0.0, 0.0, 0.0]
False True
```
Baris 1: `F.one_hot(idx, 6).float() @ emb.weight` sama dengan `emb(idx)`. Baris 3: `from_pretrained` membekukan bobot
(`requires_grad` False) kecuali diberi `freeze=False`.

## pmi_svd.py `[dijalankan]`

```bash
python code/pmi_svd.py
```
```
N = 76; PMI(kucing, mengejar) = 1.6406; PMI(kucing, makan) = -1.7744; PMI(buku, membaca) = 1.7885
PPMI:
  kucing  1.6406 0.0000 0.0000 0.0000 0.5475
  anjing  1.3410 0.0000 0.0000 0.0000 0.4406
  nasi    0.0000 1.3955 0.0000 0.2256 0.0000
  roti    0.0000 1.1186 0.0000 0.8556 0.0000
  buku    0.0000 0.0000 1.7885 0.4666 0.3735
nilai singular: [2.2437, 1.9996, 1.8071, 0.4728, 0.005]; energi k=2 0.721, k=3 0.982
koordinat k=2: kucing (1.705; -0.236), anjing (1.391; -0.193), nasi (0.070; 1.096), roti (0.095; 1.181), buku (0.421; 1.145)
  cos(kucing, anjing): hitungan 0.9827 · PPMI 1.0000 · SVD k=2 1.0000
  cos(nasi, roti): hitungan 0.9724 · PPMI 0.8811 · SVD k=2 0.9999
  cos(kucing, nasi): hitungan 0.1514 · PPMI 0.0000 · SVD k=2 -0.0740
  cos(roti, buku): hitungan 0.2893 · PPMI 0.1503 · SVD k=2 0.9632
dengan alpha 0,75: PPMI(buku, membaca) 1.7885 -> 1.6313; PPMI(nasi, makan) 1.3955 -> 1.4882

Bahasa Mini corpus(500, seed 1), jendela 2, alpha 1.0: V = 76, pasangan = 6788, sel tak nol = 1399 (24.2%)
  tetangga PPMI 'kucing': ['anjing', 'ayam', 'kambing', 'ikan']
  tetangga PPMI 'nasi': ['sate', 'pisang', 'anjing', 'roti']
  tetangga PPMI 'pasar': ['rumah', 'sekolah', 'taman', 'dapur']
  tetangga PPMI 'satu': ['dua', 'tiga', 'empat', 'sama']
  tetangga PPMI 'budi': ['made', 'ucok', 'dewi', 'joko']
  kemurnian kNN-3 (64 kata berkategori): peta 2D pca 0.693; PPMI penuh (cosine) 0.792
  koordinat peta: kucing [-0.1881, -0.1204], satu [0.8561, 0.0131]
```
```bash
python code/pmi_svd.py --window 1 --map lsa     # bagian Bahasa Mini saja
```
```
Bahasa Mini corpus(500, seed 1), jendela 1, alpha 1.0: V = 76, pasangan = 3894, sel tak nol = 722 (12.5%)
  tetangga PPMI 'kucing': ['kambing', 'ayam', 'anjing', 'burung']
  tetangga PPMI 'nasi': ['sate', 'pisang', 'payung', 'ikan']
  tetangga PPMI 'pasar': ['sekolah', 'taman', 'rumah', 'sawah']
  tetangga PPMI 'satu': ['empat', 'tiga', 'dua', 'lima']
  tetangga PPMI 'budi': ['made', 'ucok', 'dewi', 'agus']
  kemurnian kNN-3 (64 kata berkategori): peta 2D lsa 0.682; PPMI penuh (cosine) 0.917
  koordinat peta: kucing [3.7166, 0.1538], satu [-0.0, 0.0]
```
```bash
python code/pmi_svd.py --window 4               # bagian Bahasa Mini saja
```
```
Bahasa Mini corpus(500, seed 1), jendela 4, alpha 1.0: V = 76, pasangan = 9892, sel tak nol = 1933 (33.5%)
  tetangga PPMI 'kucing': ['kambing', 'anjing', 'ayam', 'mengeong']
  tetangga PPMI 'nasi': ['sate', 'pisang', 'tidur', 'makan']
  tetangga PPMI 'pasar': ['rumah', 'taman', 'sekolah', 'dapur']
  tetangga PPMI 'satu': ['tiga', 'tujuh', 'dua', 'enam']
  tetangga PPMI 'budi': ['made', 'ucok', 'di', 'agus']
  kemurnian kNN-3 (64 kata berkategori): peta 2D pca 0.500; PPMI penuh (cosine) 0.667
  koordinat peta: kucing [-0.2352, 0.2326], satu [0.91, -0.0283]
```
Semua angka sama dengan riset R07 (§2.3, §7.3) dan dengan readout `lab-pmi-svd` (selftest halaman).

## cek_gradien_sgns.py `[dijalankan]`

```bash
python code/cek_gradien_sgns.py
```
```
skor -0.07 0.03 -0.15; sigma 0.482507 0.507499 0.462570
L0 = 2.057976; grad v_c = [-0.311991, -0.346768, 0.024463]; galat relatif 1.8e-10
L1 = 1.874746; skor positif 0.122594; sigma positif 0.5306; sigma negatif 0.4814 0.4425
```
Galat relatif berorde 1e-10 (digit terakhir bergantung pembulatan floating point; R07 mencatat 1,7–1,8e-10).

## word2vec_sgns_dari_nol.py `[smoke]`

```bash
python code/word2vec_sgns_dari_nol.py --mode numpy
```
```
numpy: 76 kata, 9880 token, 3.2 s; parameter 304
  kurva loss (rata-rata per pasangan): 5%: 3.33892, 10%: 2.45253, 25%: 2.21799, 50%: 2.16435, 95%: 2.16122
  kemurnian kNN-3 cosine: 0.5417
  koordinat akhir: kucing (-1.384; 0.109), satu (-1.549; -3.894), tambah (-1.461; -3.760), pasar (-0.928; -0.838), dia (-4.078; 1.832), buku (-2.220; 0.839)
```
```bash
python code/word2vec_sgns_dari_nol.py --mode numpy --k 0
```
```
numpy: 76 kata, 9880 token, 0.6 s; parameter 304
  kurva loss (rata-rata per pasangan): 5%: 0.68028, 10%: 0.43919, 25%: 0.03150, 50%: 0.00850, 95%: 0.00512
  kemurnian kNN-3 cosine: 0.3698
  koordinat akhir: kucing (-2.170; -0.233), satu (1.721; 1.005), tambah (2.810; 1.196), pasar (-1.465; -0.722), dia (-2.854; 0.953), buku (-2.504; -0.581)
```
Tanpa contoh negatif loss hampir nol, tetapi kemurnian turun dari 0,54 ke 0,37: solusi trivial.

```bash
python code/word2vec_sgns_dari_nol.py --mode torch
```
```
torch: 278,216 pasangan, 1600 langkah, 2,432 parameter, 4.8 s; loss [(1, 4.1589), (400, 2.8429), (800, 2.487)] ... [(1200, 2.1529), (1600, 1.9363)]
  tetangga cosine kucing: ['kambing', 'burung', 'anjing', 'ayam', 'ikan']; nasi: ['roti', 'sate', 'pisang', 'ikan', 'kambing']
```
Loss langkah 1 = 6 ln 2 = 4,1589 karena tabel output dimulai nol.

```bash
python code/word2vec_sgns_dari_nol.py --uji      # smoke test dengan assert, ±10 detik
```
```
UJI LOLOS: numpy 1 epoch loss 4.093 -> 2.323 (0.4 s); torch 800 langkah loss 4.1589 -> 2.487
```
Yang diperiksa: kosakata 76 dan 9.880 token, loss numpy turun, loss torch langkah 1 = 6 ln 2 (± 1e-3), dan loss torch
turun lebih dari 1 nat.

## word2vec_gensim.py `[smoke]`

```bash
python code/word2vec_gensim.py
```
```
0.53 s; 76 kata; parameter 2432
[('kambing', 0.964), ('ayam', 0.904), ('anjing', 0.903), ('burung', 0.778), ('ikan', 0.739)]
[('berkicau', 0.884), ('mengembik', 0.882), ('menggonggong', 0.873)]
```
Dua run berturut-turut (tanpa `PYTHONHASHSEED`) memberi keluaran identik dengan `workers=1, seed=1`.

## ngram_fasttext.py `[dijalankan]`

```bash
python code/ngram_fasttext.py
python code/ngram_fasttext.py --kata dibacakannya
```
```
fnv1a_ft("abc") = 440920331
membaca      n=5-5: <memb:69870  memba:1896111  embac:820331  mbaca:1985121  baca>:1232030
pembaca      n=5-5: <pemb:1941715  pemba:572240  embac:820331  mbaca:1985121  baca>:1232030
dibaca       n=5-5: <diba:498353  dibac:32372  ibaca:963181  baca>:1232030
n-gram bersama 'membaca' dan 'pembaca': ['baca>', 'embac', 'mbaca']
dengan n = 3-6 (paper): membaca 22 n-gram, 14 juga dimiliki pembaca
fnv1a_ft("abc") = 440920331
dibacakannya n=5-5: <diba:498353  dibac:32372  ibaca:963181  bacak:362349  acaka:1030852  cakan:3601  akann:1943192  kanny:1784448  annya:1292822  nnya>:1632763
dengan n = 3-6 (paper): membaca 22 n-gram, 14 juga dimiliki pembaca
```

## eksplorasi_vektor.py `[dijalankan]`

```bash
python code/eksplorasi_vektor.py
```
```
== EN: GloVe 6B 300d (Wikipedia 2014 + Gigaword 5; Pennington, Socher & Manning 2014)
   6000 kata x 100 dimensi; varians 3 komponen PCA 0.0950, 100 komponen 0.6972; lisensi PDDL v1.0 (Open Data Commons Public Domain Dedication and License)
   tetangga 'king': ['prince', 'queen', 'emperor', 'throne', 'lord']  cos#1 0.7486
   tetangga 'frog': ['snake', 'parrot', 'rabbit', 'monkey', 'rodent']  cos#1 0.7146
   tetangga 'computer': ['computers', 'software', 'pc', 'technology', 'internet']  cos#1 0.83
   king - man + woman: 3CosAdd [('queen', 0.7142), ('princess', 0.6432), ('throne', 0.6396)] | 3CosMul ['queen', 'princess', 'throne'] | tanpa pengecualian ['king', 'queen', 'princess'], peringkat 'queen' = 1
   tokyo - japan + germany: 3CosAdd [('frankfurt', 0.8108), ('berlin', 0.7767), ('paris', 0.7259)] | 3CosMul ['frankfurt', 'berlin', 'paris'] | tanpa pengecualian ['frankfurt', 'berlin', 'paris'], peringkat 'berlin' = 2
   cold - hot + tall: 3CosAdd [('feet', 0.4808), ('taller', 0.4804), ('standing', 0.4395)] | 3CosMul ['standing', 'feet', 'stands'] | tanpa pengecualian ['tall', 'feet', 'taller'], peringkat 'short' = 97
   doctor - man + woman: 3CosAdd [('nurse', 0.7004), ('physician', 0.6621), ('doctors', 0.6271)] | 3CosMul ['nurse', 'physicians', 'doctors'] | tanpa pengecualian ['doctor', 'nurse', 'physician']
   arah gender (10 pasangan): komponen pertama menjelaskan 0.7474; nurse -0.3607, homemaker -0.3423, receptionist -0.3350, engineer +0.1856, captain +0.2929, actress -0.4726
   WEAT 6 (nama laki-laki/perempuan x karier/keluarga): d = 1.7596
   polisemi 'java': ['yogyakarta', 'surabaya', 'sumatra', 'sulawesi', 'bandung', 'kalimantan']; cos ke 'sumatra' 0.654, ke 'javascript' 0.602; 7/10 tetangga lebih dekat ke 'sumatra'
   polisemi 'mouse': ['mice', 'rabbit', 'cat', 'monkey', 'rat', 'rodent']; cos ke 'rat' 0.639, ke 'keyboard' 0.564; 8/10 tetangga lebih dekat ke 'rat'
   polisemi 'apple': ['iphone', 'microsoft', 'intel', 'macintosh', 'ipod', 'imac']; cos ke 'banana' 0.449, ke 'iphone' 0.683; 0/10 tetangga lebih dekat ke 'banana'
   rata-rata cosine 20.000 pasangan acak: 0.0009 (aset sudah terpusat oleh PCA)
== ID: fastText cc.id.300 (Common Crawl + Wikipedia; Grave, Bojanowski, Gupta, Joulin & Mikolov 2018)
   6000 kata x 100 dimensi; varians 3 komponen PCA 0.1587, 100 komponen 0.6937; lisensi CC BY-SA 3.0 (Creative Commons Attribution-ShareAlike 3.0 Unported)
   tetangga 'kucing': ['anjing', 'seekor', 'kelinci', 'tikus', 'monyet']  cos#1 0.756
   tetangga 'raja': ['Raja', 'ratu', 'penguasa', 'raja-raja', 'sultan']  cos#1 0.722
   tetangga 'Indonesia': ['Malaysia', 'Singapura', 'indonesia', 'Thailand', 'Australia']  cos#1 0.7791
   raja - pria + wanita: 3CosAdd [('ratu', 0.7091), ('raja-raja', 0.6848), ('kerajaan', 0.682)] | 3CosMul ['kerajaan', 'ratu', 'raja-raja'] | tanpa pengecualian ['raja', 'ratu', 'raja-raja'], peringkat 'ratu' = 1
   membaca - baca + tulis: 3CosAdd [('menulis', 0.7407), ('menuliskan', 0.6155), ('tulisan', 0.5525)] | 3CosMul ['menulis', 'menuliskan', 'menyampaikan'] | tanpa pengecualian ['menulis', 'tulis', 'membaca'], peringkat 'menulis' = 1
   Bangkok - Thailand + Malaysia: 3CosAdd [('Jakarta', 0.6821), ('Singapura', 0.6627), ('Bandung', 0.6506)] | 3CosMul ['Jakarta', 'Singapura', 'Bandung'] | tanpa pengecualian ['Bangkok', 'Malaysia', 'Jakarta'], peringkat 'Kuala' = 36
   dokter - pria + wanita: 3CosAdd [('perawat', 0.7301), ('bidan', 0.7237), ('dokternya', 0.7144)] | 3CosMul ['bidan', 'perawat', 'dokternya'] | tanpa pengecualian ['dokter', 'perawat', 'bidan']
   arah gender (9 pasangan): komponen pertama menjelaskan 0.3948; perawat -0.1988, bidan -0.2223, insinyur +0.2673, sopir +0.1979, dokter -0.0105, pramugari -0.2523
   polisemi 'tahu': ['tau', 'yakin', 'apa', 'siapa', 'pasti', 'dia']; cos ke 'mengetahui' 0.451, ke 'tempe' 0.225; 9/10 tetangga lebih dekat ke 'mengetahui'
   polisemi 'bisa': ['dapat', 'akan', 'harus', 'tidak', 'pun', 'mau']; cos ke 'dapat' 0.826, ke 'racun' 0.059; 10/10 tetangga lebih dekat ke 'dapat'
   polisemi 'genting': ['darurat', 'Genting', 'terdesak', 'genteng', 'rapuh', 'situasi']; cos ke 'gawat' 0.413, ke 'atap' 0.374; 6/10 tetangga lebih dekat ke 'gawat'
   rata-rata cosine 20.000 pasangan acak: 0.0196 (aset sudah terpusat oleh PCA)
```
(Selesai < 1 detik.) Angka ID berbeda dari R07 di desimal ketiga karena langkah 8 resep (spam) diterapkan; lihat
`assets/models/sa/wordvec-id.NOTICE.md`.

```bash
GENSIM_DATA_DIR=<folder> python code/eksplorasi_vektor.py --full     # unduh 134.300.434 byte sekali
```
```
400000 100
[('prince', 0.768), ('queen', 0.751), ('son', 0.702), ('brother', 0.699), ('monarch', 0.698)]
[('queen', 0.77), ('monarch', 0.684), ('throne', 0.676)]
[('nurse', 0.774), ('physician', 0.719), ('doctors', 0.682)]
```
Unduhan + muat pertama 1 menit 23 detik; dari cache ±25 detik.

## ekspor_projector.py `[dijalankan]`

```bash
python code/ekspor_projector.py --lang en --out runs/m07
```
```
6000 vektor x 100 dimensi ditulis ke runs/m07:
  00000/wordvec_en/metadata.tsv
  00000/wordvec_en/tensors.tsv
  metadata_en.tsv
  projector_config.pbtxt
  tensors_en.tsv
embeddings {
  tensor_name: "wordvec_en:00000"
  metadata_path: "00000/wordvec_en\\metadata.tsv"
  tensor_path: "00000/wordvec_en\\tensors.tsv"
}
```
Lalu `tensorboard --logdir runs/m07` (tab "Projector"), atau unggah `tensors_en.tsv` dan `metadata_en.tsv` ke
<https://projector.tensorflow.org/>. Path campuran `/` dan `\\` di Windows belum diuji di UI TensorBoard.

## buat_aset_wordvec.py `[dijalankan]` — pembuat aset

```bash
python code/buat_aset_wordvec.py --lang en --cache ../../.work/scratch/build-M07/dl --tahap unduh
python code/buat_aset_wordvec.py --lang en --cache ../../.work/scratch/build-M07/dl --tahap bangun
python code/buat_aset_wordvec.py --lang id --cache ../../.work/scratch/build-M07/dl --tahap unduh
python code/buat_aset_wordvec.py --lang id --cache ../../.work/scratch/build-M07/dl --tahap bangun
```
Keluaran (dipotong):
```
zip 862,182,753 byte; entri {'name': 'glove.6B.300d.txt', 'compressed': 394362237, 'uncompressed': 1037965801, 'local_header': 398637493}; data mulai 398,637,568
[en] 100,000 baris, (100000, 300), kata terakhir 'autocephalous', 31.2 s
[en] kurasi 494, penutupan 674, total 6000, peringkat maks 86646, hilang [], spam dibuang []
[en] EVR PC1-3 [0.0391, 0.0306, 0.0254], 3D 0.0950, 100D 0.6972
[en] proyeksi 274 kata: {'pca': {'trust': 0.8672, 'purity5': 0.6788}, 'tsne5': {'trust': 0.9652, 'purity5': 0.8912}, 'tsne30': {'trust': 0.9814, 'purity5': 0.9496}, 'tsne50': {'trust': 0.9834, 'purity5': 0.9547}, 'umap': {'trust': 0.9765, 'purity5': 0.9445}}
[en] tulis assets\models\wordvec-en.js (934,975 byte) dalam 33.6 s
header: b'2000000 300'
[id] 100,000 baris, (100000, 300), kata terakhir 'radiata', 26.7 s
[id] kurasi 369, penutupan 659, total 6000, peringkat maks 73555, hilang [], spam dibuang ['togel']
[id] EVR PC1-3 [0.106, 0.0288, 0.0238], 3D 0.1587, 100D 0.6937
[id] proyeksi 241 kata: {'pca': {'trust': 0.8334, 'purity5': 0.5527}, 'tsne5': {'trust': 0.9805, 'purity5': 0.9369}, 'tsne30': {'trust': 0.9872, 'purity5': 0.9726}, 'tsne50': {'trust': 0.9868, 'purity5': 0.9743}, 'umap': {'trust': 0.9821, 'purity5': 0.9693}}
[id] tulis assets\models\sa\wordvec-id.js (935,600 byte) dalam 21.1 s
```
Tahap unduh hanya mengambil 101 MB (GloVe, lewat central directory zip) dan 70 MB (fastText) dengan HTTP Range.
Rincian sumber, lisensi, dan perubahan: `assets/models/wordvec-en.NOTICE.md`, `assets/models/sa/wordvec-id.NOTICE.md`.
