# R06 — Tokenisasi: dari Karakter ke BPE
> Riset swarm • Tanggal: 2026-12-24 • Modul: modules/m06-tokenisasi/ • Status: final

## 0. Ringkasan untuk builder

1. **Pesan inti modul:** model tidak membaca huruf atau kata. Model membaca deretan bilangan bulat (token ID) yang dihasilkan tokenizer, yaitu program terpisah yang dilatih lebih dulu lalu dibekukan. Setiap keanehan "model tidak bisa menghitung huruf", "angka panjang kacau", atau "Bahasa Indonesia lebih mahal" berakar di tahap ini.
2. **Aha 1 (s-unicode):** satu huruf yang tampak bisa terdiri atas beberapa code point dan beberapa byte. "é" bisa ditulis 1 code point (U+00E9, byte `C3 A9`) atau 2 code point (`e` + U+0301, byte `65 CC 81`). Keduanya tampak sama, tetapi o200k_base memberi 2 token untuk "kafé" bentuk NFC dan 3 token untuk bentuk NFD (dijalankan, §2.1). Emoji bendera 🇮🇩 = 2 code point = 8 byte = 6 token GPT-2.
3. **Aha 2 (s-bpe):** subword muncul sendiri dari statistik. Pada korpus mini 10 kalimat berimbuhan (236 byte), sepuluh merge pertama adalah `an`, `kan`, `Ġm`, `in`, `ny`, `Ġme`, `ain`, `di`, `it`, `nya`. Imbuhan `-kan`, `me-`, `di-`, `-nya` menjadi token tanpa pernah diajarkan. Jejak ini identik dengan `tokenizers` 0.23.3 sampai ke ID (§2.3, sidecar `korpus_mini_bpe`).
4. **Aha 3:** BPE bukan analisis morfologi. Kata " dimainkannya" dipecah menjadi `Ġ | di | m | ain | kan | nya`: imbuhan tertangkap, tetapi akar "main" terbelah menjadi `m` + `ain` karena "ain" lebih sering muncul di korpus.
5. **Aha 4 (s-dampak):** biaya token tidak sama antarbahasa. Pada 1.997 kalimat paralel NTREX-128, teks Indonesia butuh 2,04× token teks Inggris dengan tokenizer GPT-2, 1,57× dengan cl100k_base, 1,27× dengan o200k_base, 1,11× dengan tokenizer Qwen3.5, dan 1,15× dengan Gemma 4 (dijalankan, §5). Pengali ini langsung menjadi pengali biaya dan pembagi kapasitas konteks.
6. **Aha 5 (s-lookup):** tabel embedding adalah fully connected layer tanpa bias yang inputnya one-hot. Token ID hanya memilih satu baris dari matriks \(V \times d\). Pada model kecil tabel ini besar: 31% parameter GPT-2 small, 21% SmolLM2-135M, 26% Qwen3-0.6B (dihitung dari `config.json`, §2.8).
7. **Lab paling bernilai:** `lab-bpe-trainer` (pembaca melihat merge lahir dari tabel hitungan) dan `lab-token-indonesia` (data terukur, bukan klaim). `lab-tokenizer-explorer` memakai tokenizer nyata di browser: implementasi acuan JS di §4.6 sudah diuji di Node 24 dan **cocok 100%** dengan tiktoken pada 1.513 baris 10 bahasa (r50k_base dan o200k_base).
8. **Aset yang direkomendasikan:** `tok-gpt2` = r50k_base (identik dengan `vocab.json` GPT-2, lisensi MIT), 268.724 byte sebagai base64 dari gzip. `tok-modern` = o200k_base (identik dengan vocab `openai/gpt-oss-20b`, Apache-2.0), 1.324.844 byte base64 dari gzip. Total ±1,59 MB, di bawah target 3 MB. Tanpa gzip o200k menjadi 2,13 MB dan melanggar batas 1,5 MB per aset, jadi builder perlu `DecompressionStream('gzip')` (§7.3).
9. **Algoritma GPT-2 persis:** regex pra-tokenisasi asli `'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+`, pemetaan `bytes_to_unicode` (spasi → `Ġ`, ID 220), lalu merge menurut peringkat. Implementasi dari nol memberi ID identik dengan tiktoken `r50k_base` dan `GPT2Tokenizer` transformers 5.27.1 pada 15 string uji (§4.2).
10. **Aturan seri BPE `tokenizers`:** pasangan dengan jumlah terbanyak; bila seri, pasangan dengan (ID kiri, ID kanan) terkecil menang. ID dasar byte-level = 256 karakter byte diurutkan menurut code point. Aturan ini wajib ditiru `TXT.bpe` agar lab cocok dengan library untuk teks apa pun (terverifikasi pada seri sampai 8 arah).
11. **Jebakan API terbesar:** `tokenizers` 1.0.0 (2026-12-15) **tidak punya** modul `trainers` dan `Tokenizer` tidak lagi bisa `encode` (harus `compile()` dulu); diintrospeksi di venv sekali-pakai. Kursus wajib pin `tokenizers==0.23.3`. Di transformers 5.27.1, `encode_plus`/`batch_encode_plus` tidak ada, dan `AutoTokenizer.from_pretrained` dalam mode offline dengan berkas tokenizer yang belum terunduh **mengembalikan tokenizer kosong (5 token) tanpa exception**; semua kata menjadi `[UNK]`.
12. **Jebakan angka:** GPT-2 memecah angka sembarang (`12345678` → `123|45|678`), o200k_base dan DeepSeek-V4 per tiga digit dari kiri (`123|456|78`), Qwen3.5 dan Gemma 4 per digit. "2026" = `20|26` (GPT-2), `202|6` (o200k), `2|0|2|6` (Qwen3.5).
13. **Jebakan spasi:** "halo", " halo", "Halo", " Halo" adalah token berbeda dengan ID berbeda (o200k: 141376, 111421, 193254, 99475). Spasi di akhir prompt menjadi token sendiri (`' '`, `Ġ`, `▁`) yang jarang mendahului kata di data latih.
14. **Glitch token bisa direproduksi:** " SolidGoldMagikarp" adalah satu token (ID 43453) di GPT-2/r50k, tetapi 5 token di cl100k_base dan o200k_base. Jelaskan dari sudut pertahanan: token yang ada di vocabulary tetapi hampir tidak pernah dilatih (Land & Bartolo 2024).
15. **Arah baru per Desember 2026:** vocabulary membesar dari 50.257 (GPT-2, 2019) ke 262.144 (Gemma 4). Semua model terbuka flagship yang dicek masih subword. Model tingkat byte dengan bobot publik ada (BLT, Bolmo, TFree-HAT, EvaByte), tetapi berstatus riset atau model menengah, bukan flagship (§6).
16. **Batas cakupan:** makna dan geometri embedding (M07), template chat (M22), token gambar/audio (M34–M36), harga per token (M45). Engram (n-gram embedding di dalam model) hanya kotak "sesudah tokenizer" yang menaut ke M20.

## 1. Urutan pengajaran yang direkomendasikan

Total 165 menit. Urutan mengikuti spesifikasi; satu tambahan kecil (subbagian "BPE dengan tangan" dipisah dari "byte-level dan tiktoken" di dalam `s-bpe`) karena jejak sepuluh merge butuh ruang sendiri.

| # | Anchor | Isi | Lab / gambar | Menit |
|---|---|---|---|---|
| 1 | `s-unicode` | Teks adalah byte: karakter (grapheme) → code point → byte UTF-8; tata letak 1–4 byte; normalisasi NFC/NFD/NFKC; "panjang string" punya tiga jawaban (grapheme, code point, byte) plus satu jebakan JavaScript (unit UTF-16) | `lab-utf8`, G6 | 20 |
| 2 | `s-granularitas` | Karakter vs kata vs subword: ukuran vocabulary, panjang sekuens, OOV; angka nyata dari teks UU 28/2014; kata berimbuhan Indonesia | `lab-granularitas`, G3 | 15 |
| 3 | `s-bpe` | (a) BPE dengan tangan: training = hitung pasangan → gabung; jejak 10 merge; encoding menurut peringkat; hubungan merge–vocab–kompresi. (b) Byte-level BPE GPT-2: `bytes_to_unicode`, regex pra-tokenisasi, berkas `merges.txt`/`vocab.json`; `tiktoken` dan regex cl100k/o200k | `lab-bpe-trainer`, G2, video `v-bpe` | 35 |
| 4 | `s-wordpiece-unigram` | WordPiece (`##`, longest-match-first), Unigram LM (EM + pruning, Viterbi, sampling), SentencePiece (`▁`, byte fallback); tabel perbandingan | G4 | 20 |
| 5 | `s-pipeline` | normalizer → pre-tokenizer → model → post-processor → decoder; membaca `tokenizer.json` nyata (GPT-2, Qwen3.5, Gemma 4, DeepSeek-V4); melatih tokenizer sendiri; perubahan API 2026 | `lab-tokenizer-explorer`, G1 | 20 |
| 6 | `s-special-token` | BOS/EOS/PAD/UNK; special token di teks pengguna; padding kiri vs kanan; attention mask; truncation; token chat hanya disebut (M22) | G5 | 15 |
| 7 | `s-dampak` | Biaya dan konteks; tabel token per kata lintas bahasa (terukur); angka, ejaan, hitung huruf, spasi, salah ketik, glitch token | `lab-token-indonesia`, `lab-jebakan-token` | 25 |
| 8 | `s-lookup` | Token ID → baris tabel embedding; one-hot × W; ukuran \(V\times d\) model nyata; tautan ke M07 | `lab-embedding-lookup-3d` | 10 |
| 9 | `s-arah-baru` | Vocabulary membesar; model tingkat byte dan tanpa tokenizer (status Desember 2026); kotak "sesudah tokenizer: Engram" → M20 | — | 5 |

Penanda peta anatomi: segmen aktif `seg-teks`, `seg-tokenizer`, `seg-id` (bagian 1–7) dan `seg-embedding` (bagian 8), sesuai id segmen R00 §8.

## 2. Penjelasan konsep inti

Semua angka di bagian ini `[dijalankan]` di venv kursus (Python 3.12.10, tiktoken 0.14.0, tokenizers 0.23.3, transformers 5.27.1, sentencepiece 0.2.3) pada 2026-12-24, kecuali yang diberi sumber lain. Skrip: `.work/scratch/riset-M06/code/part1.py` … `part7b.py`; hasil mentah di sidecar.

### 2.1 Teks adalah byte (`s-unicode`)

**Intuisi.** Komputer tidak menyimpan "huruf". Ia menyimpan bilangan. Unicode memberi setiap simbol sebuah nomor (code point), lalu UTF-8 menulis nomor itu sebagai 1–4 byte. Tokenizer modern bekerja di atas byte ini.

**Definisi.**
- **Code point**: bilangan bulat di ruang Unicode U+0000 … U+10FFFF, jadi \(17 \times 65.536 = 1.114.112\) posisi. Python 3.12 di mesin ini memakai tabel Unicode 15.0.0 (`unicodedata.unidata_version`).
- **Grapheme** (karakter yang dilihat manusia) bisa terdiri atas beberapa code point: 👍🏽 = U+1F44D + U+1F3FD; 🇮🇩 = dua regional indicator U+1F1EE + U+1F1E9.
- **UTF-8**: pengodean panjang-variabel.

| Rentang code point | Byte | Pola bit |
|---|---|---|
| U+0000–U+007F | 1 | `0xxxxxxx` |
| U+0080–U+07FF | 2 | `110xxxxx 10xxxxxx` |
| U+0800–U+FFFF | 3 | `1110xxxx 10xxxxxx 10xxxxxx` |
| U+10000–U+10FFFF | 4 | `11110xxx 10xxxxxx 10xxxxxx 10xxxxxx` |

**Contoh hitung (G6).** € = U+20AC = biner `0010 0000 1010 1100` (16 bit) → pola 3 byte: `1110·0010`, `10·000010`, `10·101100` = `E2 82 AC`. é = U+00E9 = 11 bit `00011 101001` → `110·00011`, `10·101001` = `C3 A9`. 😀 = U+1F600 = 21 bit `000 011111 011000 000000` → `F0 9F 98 80`.

**"Panjang string" punya tiga jawaban (plus satu jebakan JS).** Hasil `[dijalankan]`:

| Teks | Grapheme | Code point (`len` Python) | Byte UTF-8 | Unit UTF-16 (`.length` JS) |
|---|---|---|---|---|
| `A` | 1 | 1 | 1 (`41`) | 1 |
| `é` (NFC) | 1 | 1 | 2 (`C3 A9`) | 1 |
| `é` (NFD: e + U+0301) | 1 | 2 | 3 (`65 CC 81`) | 2 |
| `€` | 1 | 1 | 3 (`E2 82 AC`) | 1 |
| `ꦲ` (aksara Jawa HA, U+A9B2) | 1 | 1 | 3 (`EA A6 B2`) | 1 |
| `😀` | 1 | 1 | 4 (`F0 9F 98 80`) | 2 |
| `👍🏽` | 1 | 2 | 8 | 4 |
| `🇮🇩` | 1 | 2 | 8 | 4 |

**Normalisasi Unicode.** Satu tampilan bisa punya beberapa urutan code point. NFC menyusun (e + ◌́ → é), NFD mengurai (é → e + ◌́), NFKC/NFKD juga melebur bentuk "kompatibilitas": ligatur ﬁ (U+FB01) → `fi`, ² → `2`, huruf lebar Ａ (U+FF21) → `A`. Akibat ke token `[dijalankan]`: "kafé" NFC → o200k_base `[74, 103112]` (2 token), NFD → `[74, 6903, 13430]` (3 token). Gemma 4 (tanpa normalizer NFC) memberi `['ka', 'fé']` vs `['ka', 'fe', '◌́']`. Qwen3.5 memasang normalizer `NFC` di `tokenizer.json`, jadi kedua bentuk menjadi sama. Pelajaran: dua teks yang tampak identik bisa menjadi deret ID berbeda; normalisasi adalah keputusan desain tokenizer.

**Miskonsepsi.** "Satu huruf = satu byte" hanya benar untuk ASCII. "`len()` = jumlah huruf" salah untuk emoji dan aksara gabungan.

### 2.2 Tiga granularitas dan komprominya (`s-granularitas`)

**Intuisi.** Kita harus memilih satuan terkecil yang dilihat model. Satuan kecil (karakter) membuat kosakata kecil tetapi deret panjang. Satuan besar (kata) membuat deret pendek tetapi kosakata raksasa dan banyak kata tak dikenal. Subword ada di tengah.

**Angka nyata** (teks UU 28/2014, 109.916 karakter, latih 90% awal, uji 10% akhir; kata = `[\p{L}\p{N}]+|[^\s\p{L}\p{N}]` setelah huruf kecil; BPE byte-level `tokenizers` 0.23.3):

| Granularitas | Ukuran vocabulary | Panjang teks uji | Unit uji tak dikenal |
|---|---|---|---|
| Karakter (code point) | 74 | 10.992 | 0 (0%) |
| Kata | 1.598 | 2.055 | 103 (5,01%) |
| BPE 100 merge | 356 | 6.032 | 0 |
| BPE 500 merge | 756 | 3.447 | 0 |
| BPE 1.000 merge | 1.256 | 2.956 | 0 |
| BPE jenuh (3.913 merge) | 4.169 | 2.340 | 0 |

Contoh kata uji yang tidak pernah muncul di 90% awal: *pemilihan, kreasi, dimasukan, mengalihwujudkan, merubah, kegunaan, didasarkan, menikmati, dimilikinya, pemusnahan, menghindari, penambahan*. Banyak di antaranya adalah akar yang sudah dikenal dengan imbuhan baru. Tokenizer kata harus memetakan semuanya ke `<UNK>`; BPE byte-level tidak pernah gagal karena selalu bisa mundur ke byte.

**Morfologi Indonesia.** Imbuhan `me-`/`mem-`/`meng-`/`meny-`, `ber-`, `di-`, `ter-`, `pe-`/`per-`, `ke-…-an`, `-kan`, `-an`, `-nya` membuat satu akar menghasilkan puluhan bentuk. Tokenizer kata memperlakukan *baca, membaca, membacakan, dibacakan, pembacaan, bacaannya* sebagai enam simbol tanpa hubungan. Subword bisa berbagi potongan (`Ġbaca` + `annya`), walaupun potongannya tidak selalu morfem.

**Miskonsepsi.** "Satu token = satu kata." Pada teks Inggris NTREX rata-rata 1,23–1,26 token per kata (o200k, cl100k, Qwen3.5, Gemma 4), pada teks Indonesia 1,46–2,64 tergantung tokenizer (§5).

### 2.3 BPE: training, encoding, dan byte-level (`s-bpe`)

**Asal.** Gage (1994) memperkenalkan byte pair encoding sebagai algoritma kompresi. Sennrich, Haddow & Birch (2016, arXiv 1508.07909) mengadaptasinya untuk segmentasi kata pada terjemahan mesin. Kutipan kunci dari makalah itu (dibaca dari PDF v5): "The final symbol vocabulary size is equal to the size of the initial vocabulary, plus the number of merge operations – the latter is the only hyperparameter of the algorithm. For efficiency, we do not consider pairs that cross word boundaries."

**Algoritma training (definisi formal).**
1. Pra-tokenisasi korpus menjadi "kata" dan hitung frekuensinya \(f(w)\). Merge tidak pernah melintasi batas kata.
2. Tulis tiap kata sebagai deret simbol dasar (karakter, atau byte pada byte-level BPE).
3. Untuk setiap pasangan bersebelahan \((a,b)\): \(\text{count}(a,b) = \sum_w f(w)\cdot \#\{(a,b)\text{ di } w\}\).
4. Pilih \((a^*,b^*) = \arg\max \text{count}\); tambahkan simbol baru \(a^*b^*\) ke vocabulary dan catat sebagai merge peringkat \(k\).
5. Ganti setiap kemunculan \(a^*\,b^*\) dengan \(a^*b^*\) (kiri ke kanan, tidak tumpang-tindih). Ulangi sampai jumlah merge tercapai.

**Aturan seri `tokenizers` (diverifikasi empiris).** Bila beberapa pasangan berjumlah sama, `BpeTrainer` memilih pasangan dengan \((\text{ID}_a, \text{ID}_b)\) terkecil. ID dasar byte-level = 256 karakter hasil `bytes_to_unicode` diurutkan menurut code point (`!` = 0, `a` = 64, `k` = 74, `Ġ` = 220); token hasil merge mendapat ID 256, 257, … sesuai urutan lahir. Implementasi dari nol dengan aturan ini identik dengan `BpeTrainer` pada enam korpus mini, Bahasa Mini (120 merge), dan teks UU (60 merge), termasuk langkah dengan seri sampai 8 arah. minbpe Karpathy memakai `max(stats, key=stats.get)`, yang memecah seri menurut urutan kemunculan pertama, jadi hasilnya bisa berbeda dari `tokenizers` pada seri.

**Jejak sepuluh merge (G2, `lab-bpe-trainer`).** Korpus mini buatan sendiri (236 byte, 37 pra-token, 21 kata unik, 62 pasangan unik):

> ibu membacakan cerita. ayah memainkan musik. kakak meminjamkan bukunya. adik memasukkan mainannya. cerita itu dibacakan. musik itu dimainkan. bukunya dipinjamkan. mainannya dimasukkan. bacaan itu menyenangkan. permainannya menyenangkan.

Pra-tokenisasi regex GPT-2 menghasilkan `ibu`, ` membacakan`, ` cerita`, `.`, ` ayah`, …; spasi menempel di depan kata dan tampil sebagai `Ġ`. Tabel hitungan pasangan awal (12 teratas): `a+n` 16, `k+a` 12, `Ġ+m` 10, `i+n` 7, `m+a` 7, `n+y` 7, `m+e` 6, `y+a` 6, `a+i` 5, `d+i` 5, `i+t` 5, `n+a` 5.

| Langkah | Merge terpilih | Jumlah | Pasangan seri | Token baru (ID) | Total token | Byte/token | Pesaing berikutnya |
|---|---|---|---|---|---|---|---|
| 0 | — | — | — | — | 236 | 1,0000 | — |
| 1 | `a`+`n` | 16 | 1 | `an` (256) | 220 | 1,0727 | k+a 12, Ġ+m 10, i+n 7 |
| 2 | `k`+`an` | 10 | 2 (vs Ġ+m: 74 < 220) | `kan` (257) | 210 | 1,1238 | Ġ+m 10, i+n 7, m+a 7 |
| 3 | `Ġ`+`m` | 10 | 1 | `Ġm` (258) | 200 | 1,1800 | i+n 7, m+a 7, n+y 7 |
| 4 | `i`+`n` | 7 | 2 (vs n+y: 72 < 77) | `in` (259) | 193 | 1,2228 | n+y 7, y+a 6, Ġm+e 6 |
| 5 | `n`+`y` | 7 | 1 | `ny` (260) | 186 | 1,2688 | y+a 6, Ġm+e 6, a+in 5 |
| 6 | `Ġm`+`e` | 6 | 1 | `Ġme` (261) | 180 | 1,3111 | a+in 5, d+i 5, i+t 5 |
| 7 | `a`+`in` | 5 | 5 (a+in, d+i, i+t, m+a, ny+a) | `ain` (262) | 175 | 1,3486 | d+i 5, i+t 5, m+a 5 |
| 8 | `d`+`i` | 5 | 3 | `di` (263) | 170 | 1,3882 | i+t 5, ny+a 5, u+k 4 |
| 9 | `i`+`t` | 5 | 2 | `it` (264) | 165 | 1,4303 | ny+a 5, u+k 4, Ġ+di 4 |
| 10 | `ny`+`a` | 5 | 1 | `nya` (265) | 160 | 1,4750 | u+k 4, Ġ+di 4, Ġme+m 4 |

Perhatikan: total token turun tepat sebesar jumlah pasangan yang digabung (236 − 16 = 220, 220 − 10 = 210, …). Ini berlaku selama pasangan tidak tumpang-tindih. Pada deret seperti `aaaa`, hitungan (a,a) = 3 tetapi penggantian kiri-ke-kanan hanya menggabung 2 pasangan.

**Encoding: terapkan merge menurut peringkat.** Untuk satu potongan pra-token, ulangi: cari pasangan bersebelahan yang punya peringkat merge terendah, gabungkan semua kemunculannya, berhenti bila tidak ada pasangan yang tercatat. Kata baru " dimainkannya" (tidak ada di korpus) dengan 10 merge di atas:

```text
Ġ d i m a i n k a n n y a        (13 byte)
merge#0 an  → Ġ d i m a i n k an n y a
merge#1 kan → Ġ d i m a i n kan n y a
merge#3 in  → Ġ d i m a in kan n y a
merge#4 ny  → Ġ d i m a in kan ny a
merge#6 ain → Ġ d i m ain kan ny a
merge#7 di  → Ġ di m ain kan ny a
merge#9 nya → Ġ di m ain kan nya      → ID [220, 263, 76, 262, 257, 265]
```

`tokenizers` memberi ID yang sama dan decode kembali ke " dimainkannya". Imbuhan `di`, `kan`, `nya` tertangkap; akar "main" terbelah (`m` + `ain`). Inilah pohon merge G2.

**Hubungan merge, vocabulary, dan kompresi.** Untuk byte-level BPE dengan \(k\) merge dan \(s\) special token:
$$|V| = 256 + k + s.$$
GPT-2: 256 + 50.000 merge (`merges.txt` berisi tepat 50.000 baris setelah header `#version: 0.2`) + 1 (`<|endoftext|>`) = 50.257, sama dengan `vocab_size` di `config.json`. Jika merge ke-\(i\) menggabung \(c_i\) pasangan tak tumpang-tindih, panjang korpus setelah \(k\) merge adalah \(N_k = N_0 - \sum_{i\le k} c_i\) dan rasio kompresi \(N_0/N_k\) (byte per token). Karena \(c_i\) menurun (pasangan paling sering diambil lebih dulu), kurvanya cekung: merge awal sangat berguna, merge akhir hanya menghemat sedikit.

| Merge | Vocabulary | Byte/token UU latih | Byte/token UU uji | Byte/token Bahasa Mini |
|---|---|---|---|---|
| 0 | 256 | 1,000 | 1,000 | 1,000 |
| 10 | 266 | — | — | 1,292 |
| 50 | 306 | 1,598 | 1,543 | 2,040 |
| 100 | 356 | 1,924 | 1,838 | 2,876 |
| 200 | 456 | 2,373 | 2,430 | jenuh pada 224 merge: 5,158 |
| 500 | 756 | 3,314 | 3,217 | — |
| 1.000 | 1.256 | 4,227 | 3,751 | — |
| 2.000 | 2.256 | 5,143 | 4,308 | — |
| 3.913 (jenuh) | 4.169 | 5,890 | 4,739 | — |

Bahasa Mini = `' '.join(' '.join(s) for s in corpus(300, seed=1))` (9.423 byte, 1.827 kata, 77 kata unik). Setelah 224 merge setiap kata menjadi satu token, jadi BPE pada kosakata tertutup akhirnya sama dengan tokenisasi kata. Celah latih–uji pada UU (5,89 vs 4,74) menunjukkan merge akhir menghafal kata khas data latih.

**Byte-level BPE GPT-2.** Radford dkk. (2019, §2.2, dibaca dari PDF) menjelaskan alasannya: BPE berbasis code point butuh "a base vocabulary of over 130,000 before any multi-symbol tokens are added", sedangkan byte-level hanya butuh 256. Mereka juga "prevent BPE from merging across character categories for any byte sequence" dengan pengecualian untuk spasi. Implementasinya dua bagian:
1. **Regex pra-tokenisasi** (komentar di `tiktoken_ext/openai_public.py` menyebut pola asli GPT-2): `'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+`. Artinya: kontraksi Inggris; huruf berurutan dengan satu spasi opsional di depan; angka berurutan; tanda baca berurutan; spasi yang tidak diikuti non-spasi (spasi terakhir menempel ke kata berikutnya); sisa spasi. tiktoken memakai versi setara yang lebih cepat dengan quantifier posesif (`++`), yang tidak didukung JavaScript.
2. **`bytes_to_unicode`**: 188 byte "terlihat" (33–126, 161–172, 174–255) dipetakan ke dirinya; 68 byte lain (0–32, 127–160, 173) ke U+0100 + n. Spasi (byte 32) → `Ġ` (U+0120), newline → `Ċ` (U+010A). Pemetaan ini hanya trik tampilan agar berkas `vocab.json` dan `merges.txt` berisi teks yang bisa dicetak. ID 0–255 GPT-2 = 256 karakter ini menurut code point: `!` = 0, `Ā` (byte 0) = 188, `Ċ` = 198, `Ġ` = 220, `Ń` = 255; ID 256 = merge pertama `Ġt`.

**tiktoken: algoritma setara berbasis peringkat byte.** tiktoken menyimpan peta `bytes → rank`; untuk GPT-2 rank = ID (dicek: 0 selisih antara `vocab.json` dan `r50k_base`). Encoding: pecah potongan menjadi byte, berulang kali gabung pasangan bersebelahan yang hasil gabungannya punya rank terendah. Regex generasi berikutnya berbeda: cl100k_base memecah angka menjadi grup 1–3 digit (`\p{N}{1,3}`) dan kontraksi tanpa membedakan huruf besar; o200k_base memecah menurut kelas huruf besar/kecil, sehingga "SolidGoldMagikarp" sudah terbelah menjadi `Solid`, `Gold`, `Magikarp` sebelum BPE (pola lengkap di §4.6).

### 2.4 WordPiece, Unigram, SentencePiece (`s-wordpiece-unigram`)

**WordPiece.** Diperkenalkan Schuster & Nakajima (2012) untuk pencarian suara Jepang dan Korea, dipakai GNMT (Wu dkk. 2016, arXiv 1609.08144) dan BERT. Kriteria training versi asli: tambahkan unit yang paling menaikkan likelihood data latih menurut language model. Google tidak merilis kode training WordPiece; kursus LLM Hugging Face menulis hal ini secara eksplisit ("Google never open-sourced its implementation of the training algorithm of WordPiece", bab 6.6) dan menyajikan tebakan berbasis skor \( \text{freq}(ab) / (\text{freq}(a)\,\text{freq}(b)) \) (kalimat dan rumus ini dibaca ulang di halaman bab 6.6 oleh verifikator, 2026-12-24). **Encoding** WordPiece berbeda dari BPE: per kata, ambil prefiks terpanjang yang ada di vocabulary, lalu lanjutkan sisanya dengan potongan berawalan `##`; bila suatu titik tidak punya kecocokan, seluruh kata menjadi `[UNK]`.

Contoh `[dijalankan]`:
- `bert-base-uncased` (vocab 30.522): "tokenization" → `token ##ization`; "unaffordable" → `una ##ff ##ord ##able` (prefiks terpanjang `una` dipilih lebih dulu walaupun `un` + `afford` lebih "bermakna"); "ketidakadilan" → `ke ##ti ##dak ##adi ##lan`; "halo dunia" → `[CLS] halo dun ##ia [SEP]` = `[101, 17201, 24654, 2401, 102]`.
- `bert-base-multilingual-cased` (119.547): "ketidakadilan membacakan permainannya" → `ket ##ida ##kad ##ilan membaca ##kan permainan ##nya`.
- IndoBERT `indobenchmark/indobert-base-p1` (`vocab.txt` 30.521 token; `vocab_size` config 50.000, jadi sebagian baris embedding tidak pernah dipakai): "bacaannya" → `bacaan ##nya`, "berlarian" → `berlari ##an`, "kebersamaan" → satu token.

**Unigram LM** (Kudo 2018, arXiv 1804.10959). Vocabulary diperlakukan sebagai model unigram: setiap potongan \(x_i\) punya peluang \(p(x_i)\), dan peluang satu segmentasi \(\mathbf{x}=(x_1,\dots,x_M)\) dari kalimat \(X\) adalah
$$P(\mathbf{x}) = \prod_{i=1}^{M} p(x_i), \qquad \mathbf{x}^* = \arg\max_{\mathbf{x}\in S(X)} \sum_i \log p(x_i).$$
\(\mathbf{x}^*\) dicari dengan Viterbi: \(\text{best}[j] = \max_{i<j}\big(\text{best}[i] + \log p(X_{i:j})\big)\). Training: mulai dari vocabulary benih besar, estimasi \(p\) dengan EM, hitung kenaikan loss bila tiap potongan dibuang, buang sebagian yang paling tidak penting (karakter tunggal selalu dipertahankan), ulangi sampai ukuran target. Default sentencepiece 0.2.3 (dibaca dari log trainer `[dijalankan]`): `seed_sentencepiece_size` 1.000.000, `shrinking_factor` 0,75, `num_sub_iterations` 2, `max_sentencepiece_length` 16. Karena model memberi peluang ke semua segmentasi, kita bisa **mengambil sampel** segmentasi saat training (*subword regularization*).

Contoh hitung Viterbi dengan model Unigram XLM-R (`FacebookAI/xlm-roberta-base`, berkas bernama `sentencepiece.bpe.model` tetapi `trainer_spec.model_type` = 1 = UNIGRAM (dicek verifikator); skornya log-peluang kontinu dan mendukung n-best), kata "membacakan":

| Segmentasi (n-best) | log p per potongan | Jumlah |
|---|---|---|
| `▁membaca` + `kan` | −12,2611 + −8,4570 | **−20,7181** (terbaik) |
| `▁membaca` + `ka` + `n` | −12,2611 − 7,8713 − 6,0935 | −26,2259 |
| `▁membaca` + `k` + `an` | −12,2611 − 7,4716 − 7,2058 | −26,9385 |
| `▁memba` + `ca` + `kan` | −12,6548 − 8,6312 − 8,4570 | −29,7430 |

Segmentasi dengan lebih sedikit potongan cenderung menang karena setiap potongan menambah satu suku log negatif. Pada model Unigram 1.000 potongan yang dilatih dari teks UU, n-best "penciptaan" = `▁pencipta an`, `▁pencipta a n`, `▁pen c i p ta an`, …; tiga sampel (`enable_sampling=True, alpha=0.1, nbest_size=-1`) memberi segmentasi berbeda-beda.

**SentencePiece** (Kudo & Richardson 2018, arXiv 1808.06226) adalah library dan format, bukan algoritma ketiga. Ia memperlakukan input sebagai aliran mentah, mengganti spasi dengan `▁` (U+2581), dan bisa melatih Unigram atau BPE. Default 0.2.3: `add_dummy_prefix` 1 (spasi semu di awal), `split_by_whitespace` 1, `byte_fallback` 0, `character_coverage` 0,9995, `unk_id` 0, `bos_id` 1, `eos_id` 2, `pad_id` −1 (nonaktif). Dengan `byte_fallback=True`, karakter tak dikenal dipecah menjadi potongan `<0xNN>`: "ꦲ" → `▁ <0xEA> <0xA6> <0xB2>`.

**Tabel perbandingan (G4).**

| | BPE | WordPiece | Unigram (SentencePiece) |
|---|---|---|---|
| Arah training | bawah ke atas: gabung pasangan | bawah ke atas: gabung unit | atas ke bawah: pangkas vocabulary besar |
| Kriteria | frekuensi pasangan | kenaikan likelihood (asli); skor ala PMI (tebakan HF) | penurunan likelihood bila potongan dibuang (EM) |
| Encoding | terapkan merge menurut peringkat | longest-match-first per kata | Viterbi segmentasi paling mungkin |
| Penanda | `Ġ` = spasi di depan (byte-level) | `##` = lanjutan kata | `▁` = spasi di depan |
| Kata tak dikenal | tidak ada (byte-level) | `[UNK]` seluruh kata | `<unk>` atau byte fallback |
| Bisa sampling segmentasi | BPE-dropout (opsional) | tidak | ya (subword regularization) |
| Contoh model | GPT-2, GPT-4o (o200k), Qwen, DeepSeek, Llama 3 | BERT, IndoBERT | T5, XLM-R, mT5; Gemma memakai BPE format SentencePiece |

### 2.5 Pipeline library `tokenizers` (`s-pipeline`)

Docstring `tokenizers.Tokenizer` 0.23.3 menulis pipeline empat tahap: normalizer → pre-tokenizer → model → post-processor, ditambah decoder untuk arah balik. `tokenizer.json` menyimpan semuanya. Isi nyata (dibaca dari berkas resmi 2026-12-24):

| Tahap | GPT-2 | Qwen3.5 (`Qwen/Qwen3.5-0.8B`) | Gemma 4 (`google/gemma-4-E2B-it`) | DeepSeek-V4-Flash |
|---|---|---|---|---|
| normalizer | `null` | `NFC` | `Replace(" " → "▁")` | `Sequence([])` (kosong) |
| pre-tokenizer | `ByteLevel` (regex GPT-2, `add_prefix_space=false`) | `Split` regex (angka **per digit** `\p{N}`) + `ByteLevel(use_regex=false)` | `Split(" ", MergedWithPrevious)` (praktis tanpa pemecahan, karena spasi sudah menjadi `▁`) | tiga `Split`: grup 1–3 digit, deret CJK, regex huruf/tanda baca; lalu `ByteLevel` |
| model | `BPE`, 50.257 vocab, 50.000 merge | `BPE`, 248.044 vocab + 26 added | `BPE`, `byte_fallback: true`, 262.144 vocab, 514.639 merge | `BPE`, 128.000 vocab + 1.283 added (sebagian tumpang-tindih; total 129.280 ID unik = config) |
| post-processor | `ByteLevel` | `ByteLevel` | `TemplateProcessing` | `ByteLevel` |
| decoder | `ByteLevel` | `ByteLevel` | `Replace("▁"→" ")` + `ByteFallback` + `Fuse` | `ByteLevel` |

Melatih tokenizer sendiri (`[dijalankan]`, 0,15 detik untuk 2.000 token pada teks UU): `Tokenizer(BPE())` + `NFC` + `ByteLevel` + `BpeTrainer(vocab_size=2000, special_tokens=["<|pad|>","<|bos|>","<|eos|>"], initial_alphabet=ByteLevel.alphabet())` + `TemplateProcessing(single="<|bos|> $A <|eos|>")`. "Hak Cipta adalah hak eksklusif pencipta." → `<|bos|> H ak ĠCipta Ġadalah Ġhak Ġeksklusif Ġpencipta . <|eos|>`. Berkas tersimpan 123.923 byte dengan kunci `version` ("1.0"), `truncation`, `padding`, `added_tokens`, `normalizer`, `pre_tokenizer`, `post_processor`, `decoder`, `model`; `model.merges` disimpan sebagai pasangan `[["a","n"], ["Ġ","d"], …]`.

### 2.6 Special token, padding, mask, truncation (`s-special-token`)

- **BOS/EOS**: penanda awal dan akhir sekuens. GPT-2 hanya punya satu special token, `<|endoftext|>` (ID 50256), yang dipakai sebagai BOS, EOS, dan UNK sekaligus; `pad_token` = `None`.
- **PAD dan padding**: batch butuh panjang sama. Tanpa `pad_token`, `tokenizer(..., padding=True)` gagal dengan `ValueError: Asking to pad but the tokenizer does not have a padding token…` (pesan asli). Setelah `tok.pad_token = tok.eos_token`:
  - kanan: `[[39, 7335, 50256×5], [48767, 321, 265, 279, 18013, 5026, 6413]]`, mask `[[1,1,0,0,0,0,0], [1]*7]`;
  - kiri: `[[50256×5, 39, 7335], …]`, mask `[[0,0,0,0,0,1,1], …]`.
  Untuk generasi dengan model decoder-only, padding kiri dipakai agar token terakhir setiap baris adalah token asli, bukan PAD (aturan praktis).
- **Attention mask** = 1 untuk token asli, 0 untuk PAD; dipakai attention agar PAD tidak diperhatikan (mekanismenya di M10).
- **Truncation**: `truncation=True, max_length=4` memotong "Selamat pagi semua orang di Indonesia" menjadi `['Sel', 'am', 'at', 'Ġp']`. Pemotongan bisa membuang informasi penting di akhir; `truncation_side` mengatur sisi.
- **Special token di teks pengguna** (sudut pertahanan): tiktoken menolak secara default (`ValueError: Encountered text corresponding to disallowed special token '<|endoftext|>'`); `allowed_special="all"` → `[199999]`; `disallowed_special=()` → 7 token biasa. `GPT2Tokenizer` transformers mengenali `<|endoftext|>` di teks mentah → `[50256]`, kecuali `split_special_tokens=True` → 7 token. Aplikasi chat harus memastikan teks pengguna tidak bisa menyisipkan token kontrol (rinci di M22 dan M43).
- **Token chat** (`<|im_start|>`, `<|start|>`, `<|channel|>` milik o200k_harmony, dst.): hanya disebut; template milik M22.

### 2.7 Dampak tokenisasi (`s-dampak`)

1. **Biaya dan konteks.** Harga API dihitung per token, dan batas konteks juga dalam token. Bila teks Indonesia butuh \(r\) kali token teks Inggris setara, biayanya \(r\) kali dan isi yang muat di jendela konteks hanya \(1/r\). Dengan o200k_base \(r = 1{,}271\): jendela 1.000.000 token memuat ±787 ribu "token-setara Inggris". Dengan tokenizer GPT-2 \(r = 2{,}037\): hanya ±49%. Tabel lengkap di §5.
2. **Pernyataan resmi vendor tertutup.** Anthropic: "1M tokens is roughly 555k words or 2.5M Unicode characters on the current tokenizer (introduced with Claude Opus 4.7)" (dokumentasi model, 2026-12-24; FACTS). Itu ≈ 1,80 token per kata dan ≈ 0,40 token per karakter, untuk teks yang tidak dirinci. Sebagai pembanding (bukan perbandingan setara karena teksnya lain), o200k_base pada teks Inggris NTREX: 1,23 token per kata, 0,21 token per karakter. Tokenizer Claude tidak dipublikasikan; menghitung token Claude harus memakai endpoint penghitung token resmi.
3. **Angka dan aritmetika.** Pemecahan angka tidak seragam (§0 butir 12). GPT-2 memecah "12345678" menjadi `123|45|678` dan " 1234567" menjadi ` 123|45|67`; posisi digit tidak konsisten antarbilangan, jadi aritmetika per digit sulit dipelajari. Tokenizer modern memilih per digit (Qwen3.5, Gemma 4) atau grup tiga digit dari kiri (o200k, DeepSeek-V4).
4. **Ejaan dan hitung huruf.** " strawberry" adalah satu token di GPT-2, o200k, Qwen3.5, dan Gemma 4. Model menerima satu ID, bukan sepuluh huruf, sehingga "berapa huruf r?" menuntut pengetahuan ejaan yang tersimpan di bobot. Versi Indonesia: " mengerjakan" = `Ġmengerjakan` (Qwen3.5, 1 token) atau ` meng|er|jakan` (o200k).
5. **Spasi di depan dan kapitalisasi.** ` Indonesia` = 1 token di semua tokenizer yang diuji, tetapi `Indonesia` di awal teks = 3 token GPT-2 (`Ind|ones|ia`) dan ` INDONESIA` = 3 token (`IND|ONES|IA`) di o200k. Spasi di akhir prompt menjadi token `' '` tersendiri.
6. **Salah ketik.** ` pemerintah` = 1 token o200k; ` pemerinth` = `pemer|inth`; ` pmerintah` = `p|mer|intah`. Satu huruf salah mengubah seluruh deret ID.
7. **Glitch token.** Token yang ada di vocabulary tetapi (hampir) tidak pernah muncul di data training model. Rumbelow & Watkins (2023) melaporkan " SolidGoldMagikarp" memicu perilaku aneh; Land & Bartolo (2024, arXiv 2405.05417) mengembangkan metode otomatis berbasis analisis tokenizer, indikator bobot, dan prompting untuk mendeteksinya di banyak model. Di r50k: " SolidGoldMagikarp" = ID 43453, " petertodd" = 37444, " davidjl" = 23282 (masing-masing satu token). Di o200k ketiganya pecah menjadi beberapa token biasa. Akar masalahnya: tokenizer dilatih pada data berbeda dari data model.
8. **Miskonsepsi "tokenisasi hanya pra-proses".** Pilihan tokenizer menentukan panjang konteks efektif, biaya, kemampuan aritmetika dan ejaan, serta keadilan antarbahasa. Tao dkk. (2024) bahkan menurunkan bahwa ukuran vocabulary optimal ikut naik dengan compute (§5).

### 2.8 Dari ID ke baris embedding (`s-lookup`)

**Definisi.** Tabel embedding \(E \in \mathbb{R}^{V\times d}\). Token ID \(t\) dipetakan ke baris \(E_{t,:}\). Dengan vektor one-hot \(\mathbf{e}_t \in \{0,1\}^V\) (satu angka 1 di posisi \(t\)):
$$\mathbf{e}_t^\top E = \sum_{i=1}^{V} [\mathbf{e}_t]_i\, E_{i,:} = E_{t,:}.$$
Jadi lookup = perkalian one-hot dengan matriks bobot = fully connected layer tanpa bias (M04) yang inputnya one-hot. Lookup menghemat \(2Vd\) FLOP per token yang akan terbuang untuk mengalikan nol.

**Contoh angka `[dijalankan]`.** \(V=6, d=4\), \(W_{ij} = (i\cdot d + j)/10 - 1\) (dibulatkan 1 desimal). ID `[3, 0, 3]` → baris `[0.2, 0.3, 0.4, 0.5]`, `[-1.0, -0.9, -0.8, -0.7]`, `[0.2, 0.3, 0.4, 0.5]`; one-hot × W memberi hasil identik.

**Ukuran nyata** (`config.json` resmi, dibaca 2026-12-24):

| Model | V | d | \(V\times d\) | Catatan |
|---|---|---|---|---|
| stories260K (benang merah) | 512 | 64 | 32.768 | 12,6% dari 260.032 parameter (FACTS) |
| GPT-2 small | 50.257 | 768 | 38.597.376 | 31,02% dari 124.439.808; berbagi bobot dengan unembedding |
| SmolLM2-135M | 49.152 | 576 | 28.311.552 | 21,05% dari 134.515.008 (`tie_word_embeddings: true`) |
| Qwen3-0.6B | 151.936 | 1.024 | 155.582.464 | 26,10% dari 596.049.920 parameter unik (tied). Total safetensors HF 751.632.384 menghitung `lm_head` dua kali karena tensornya disimpan terpisah walau diikat (dihitung ulang dari config, verifikasi 2026-12-24) |
| Qwen3-8B | 151.936 | 4.096 | 622.329.856 | tidak tied: ×2 dengan `lm_head` |
| DeepSeek-V4-Flash | 129.280 | 4.096 | 529.530.880 | tidak tied |
| gpt-oss-120b | 201.088 | 2.880 | 579.133.440 | tidak tied |
| Kimi-K3 | 163.840 | 7.168 | 1.174.405.120 | tidak tied |
| Gemma 4 31B-it | 262.144 | 5.376 | 1.409.286.144 | 4,51% dari 31.273.088.876 (tied); bf16 ≈ 2,82 GB |

`vocab_size` di config bisa lebih besar dari jumlah token tokenizer: Qwen3.5 punya 248.044 + 26 = 248.070 token, tetapi tabelnya 248.320 baris (= 128 × 1.940). Baris sisa tidak pernah dipilih; pembulatan ke kelipatan 64 atau 128 adalah aturan praktis untuk efisiensi GPU. Geometri dan makna baris-baris ini milik M07.

### 2.9 Arah baru (`s-arah-baru`)

Ringkas (rincian dan sumber di §5–§6): vocabulary membesar (50.257 → 262.144), riset menunjukkan vocabulary optimal ikut naik dengan compute (Tao dkk. 2024) dan vocabulary input besar membantu (Over-Tokenized Transformer, 2025); SuperBPE (2025) membolehkan token melintasi spasi; parity-aware BPE (2025, ACL 2026) menyeimbangkan biaya antarbahasa dan sudah ada sebagai `ParityBpeTrainer` di `tokenizers` 0.23.3. Model tingkat byte dan tanpa tokenizer (BLT, H-Net, HAT, Bolmo) sudah punya bobot publik, tetapi semua model terbuka flagship yang dicek masih memakai tokenizer subword. Kotak "sesudah tokenizer": Engram (DeepSeek, arXiv 2601.07372) menambah memori n-gram berbasis hash di dalam model; rinciannya di M20.

## 3. Detail arsitektur & layer

Modul ini tidak punya layer neural selain tabel embedding di ujung. Padanannya adalah alur data tokenizer dari string sampai tensor (G1). Contoh berjalan: `tokenizer(["Halo", "Selamat pagi semua"], padding=True, padding_side="left", return_tensors="pt")` dengan GPT-2 (pad = EOS), B = 2.

| # | Tahap | Operasi | Hyperparameter / konfigurasi | Keluaran (shape) | Parameter terlatih |
|---|---|---|---|---|---|
| 0 | Teks mentah | string Python (code point) | — | 2 string; 4 dan 18 code point | 0 |
| 1 | Normalizer | NFC/NFKC, lowercase, ganti spasi → `▁` | GPT-2: tidak ada; Qwen3.5: NFC; Gemma 4: Replace | 2 string | 0 |
| 2 | Pre-tokenizer | regex split + pemetaan byte → Unicode | regex GPT-2/cl100k/o200k; `add_prefix_space` | daftar potongan per teks | 0 |
| 3 | Model | BPE (merge menurut peringkat) / WordPiece / Unigram | tabel merge (50.000) + vocab (50.257) | ID per teks: `[39, 7335]`, `[48767, 321, 265, 279, 18013, 5026, 6413]` | 0 (tabel hasil statistik, bukan bobot) |
| 4 | Post-processor | tambah BOS/EOS/CLS/SEP menurut template | GPT-2: tidak menambah apa-apa | sama | 0 |
| 5 | Padding & mask | pad ke panjang terpanjang; mask 1/0 | `padding_side="left"`, `pad_token_id=50256` | `input_ids` (2, 7), `attention_mask` (2, 7) | 0 |
| 6 | Tabel embedding (M07, M12) | lookup baris `E[ids]` | \(V = 50.257\), \(d = 768\) | (2, 7, 768) | 38.597.376 |
| — | Decoder (arah balik) | ID → token → byte → string | `ByteLevel` | string | 0 |

Struktur data yang harus dipahami builder:
- **`merges.txt` GPT-2**: baris pertama `#version: 0.2`, lalu 50.000 baris `kiri kanan` urut peringkat (baris pertama `Ġ t`, terakhir `Ġg azed`).
- **`vocab.json` GPT-2**: peta string → ID; 50.257 entri; ID 0–255 = karakter byte; 50256 = `<|endoftext|>`.
- **Berkas tiktoken (`*.tiktoken`)**: tiap baris `base64(byte token) rank`. r50k_base 50.256 rank + 1 special; cl100k_base 100.256 rank, special 100257–100260 dan 100276 (n_vocab 100.277); o200k_base 199.998 rank, special `<|endoftext|>` 199999 dan `<|endofprompt|>` 200018 (n_vocab 200.019); o200k_harmony menambah special 199998 dan 200000–201087 (n_vocab 201.088 = `vocab_size` gpt-oss).
- **`tokenizer.json`** (format `tokenizers` "1.0"): kunci `version`, `truncation`, `padding`, `added_tokens`, `normalizer`, `pre_tokenizer`, `post_processor`, `decoder`, `model` (`type`, `vocab`, `merges`, `byte_fallback`, `ignore_merges`, …). tokenizers 1.0.0 mengubah format menjadi "2.0" saat dimuat (catatan rilis rc.6).
- **Model SentencePiece (`.model`)**: protobuf berisi potongan + skor + `trainer_spec`; ID 0/1/2 = `<unk>`/`<s>`/`</s>` secara default.

## 4. Kode terverifikasi & referensi fungsi

Versi terpasang (introspeksi 2026-12-24): Python 3.12.10, tiktoken 0.14.0, tokenizers 0.23.3, transformers 5.27.1, sentencepiece 0.2.3, regex (dependensi tiktoken). Semua kode di bawah `[dijalankan]` kecuali diberi label lain.

### 4.1 BPE byte-level dari nol, dicocokkan dengan `tokenizers` `[dijalankan]`

```python
# inti bpe_core.py (riset M06), dasar untuk code/bpe_dari_nol.py
import regex as re
from collections import Counter
GPT2_PAT = r"""'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""

def bytes_to_unicode():
    bs = list(range(ord("!"), ord("~")+1)) + list(range(ord("¡"), ord("¬")+1)) + list(range(ord("®"), ord("ÿ")+1))
    cs = bs[:]; n = 0
    for b in range(256):
        if b not in bs: bs.append(b); cs.append(256 + n); n += 1
    return dict(zip(bs, map(chr, cs)))
B2U = bytes_to_unicode(); U2B = {v: k for k, v in B2U.items()}

def train(text, num_merges):
    alphabet = sorted(B2U.values(), key=ord)            # ID 0..255 menurut code point
    tid = {c: i for i, c in enumerate(alphabet)}; merges = []
    words = Counter(tuple(B2U[b] for b in w.encode()) for w in re.findall(GPT2_PAT, text))
    for _ in range(num_merges):
        pairs = Counter()
        for w, c in words.items():
            for a, b in zip(w, w[1:]): pairs[(a, b)] += c
        if not pairs: break
        (a, b), _ = min(pairs.items(), key=lambda kv: (-kv[1], tid[kv[0][0]], tid[kv[0][1]]))  # aturan seri HF
        tid[a + b] = len(tid); merges.append((a, b))
        new = {}
        for w, c in words.items():
            out, i = [], 0
            while i < len(w):
                if i + 1 < len(w) and w[i] == a and w[i + 1] == b: out.append(a + b); i += 2
                else: out.append(w[i]); i += 1
            new[tuple(out)] = new.get(tuple(out), 0) + c
        words = new
    return merges, tid
```

Pembanding library (tokenizers 0.23.3):

```python
from tokenizers import Tokenizer, models, trainers, pre_tokenizers, decoders
tok = Tokenizer(models.BPE())
tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=True)
tok.decoder = decoders.ByteLevel()
tok.train_from_iterator([KORPUS], trainer=trainers.BpeTrainer(
    vocab_size=256 + 10, min_frequency=0, show_progress=False,
    initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), special_tokens=[]))
print(tok.encode(" dimainkannya").ids)      # [220, 263, 76, 262, 257, 265]
```

Keluaran nyata: `match HF merges: True`; merges = `[('a','n'), ('k','an'), ('Ġ','m'), ('i','n'), ('n','y'), ('Ġm','e'), ('a','in'), ('d','i'), ('i','t'), ('ny','a')]`. Vektor uji di §7.2 dan sidecar `korpus_mini_bpe`.

### 4.2 GPT-2 persis vs tiktoken vs transformers `[dijalankan]`

Encoder GPT-2 dari nol (regex asli + `bytes_to_unicode` + merge dari `merges.txt` + ID dari `vocab.json`) dibandingkan dengan `tiktoken.get_encoding("r50k_base").encode(s, disallowed_special=())` dan `AutoTokenizer.from_pretrained("openai-community/gpt2")(s, add_special_tokens=False)`:

| Teks | ID (ketiganya sama) | Potongan |
|---|---|---|
| `Hello world` | `[15496, 995]` | `Hello`, ` world` |
| `Halo dunia!` | `[39, 7335, 12574, 544, 0]` | `H`, `alo`, ` dun`, `ia`, `!` |
| ` membacakan` | `[1066, 65, 330, 461, 272]` | ` mem`, `b`, `ac`, `ak`, `an` |
| `Selamat pagi, Indonesia.` | `[48767, 321, 265, 279, 18013, 11, 16256, 13]` | `Sel`, `am`, `at`, ` p`, `agi`, `,`, ` Indonesia`, `.` |
| `2026` | `[1238, 2075]` | `20`, `26` |
| ` 1234567` | `[17031, 2231, 3134]` | ` 123`, `45`, `67` |
| `naïve café` | `[2616, 38776, 40304]` | `na`, `ïve`, ` café` |
| `😀` | `[47249, 222]` | byte `F0 9F 98` + `80` |
| `🇮🇩` | `[8582, 229, 106, 8582, 229, 102]` | 6 potongan byte |
| `  dua  spasi` | `[220, 288, 6413, 220, 599, 17053]` | ` `, ` d`, `ua`, ` `, ` sp`, `asi` |
| `I'm can't we'll` | `[40, 1101, 460, 470, 356, 1183]` | `I`, `'m`, ` can`, `'t`, ` we`, `'ll` |
| ` SolidGoldMagikarp` | `[43453]` | satu token |

Satu-satunya beda: string `<|endoftext|>` → tiktoken (special dilarang) 7 token biasa, transformers `[50256]` (added token dikenali di teks).

### 4.3 tiktoken, transformers, sentencepiece: potongan penting `[dijalankan]`

```python
import tiktoken
enc = tiktoken.get_encoding("o200k_base")
ids = enc.encode("Selamat pagi, Indonesia!")        # [28059, 16873, 154622, 11, 24664, 0]
enc.decode(ids)                                      # 'Selamat pagi, Indonesia!'
[enc.decode_single_token_bytes(i) for i in ids]      # byte tiap token
tiktoken.encoding_for_model("gpt-5").name            # 'o200k_base'
tiktoken.encoding_for_model("gpt-6.3-astra")         # KeyError: Could not automatically map ...

from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained("openai-community/gpt2")   # GPT2Tokenizer (TokenizersBackend)
tok.pad_token = tok.eos_token
b = tok(["Halo", "Selamat pagi semua"], padding=True, padding_side="left", return_tensors="pt")
b["input_ids"].shape, b["attention_mask"][0].tolist()          # (2, 7), [0, 0, 0, 0, 0, 1, 1]
tok.convert_ids_to_tokens([16256, 220, 50256])                 # ['ĠIndonesia', 'Ġ', '<|endoftext|>']
tok.decode([[16256], [15496, 995]])                            # [' Indonesia', 'Hello world']
tok2 = tok.train_new_from_iterator([teks_uu], vocab_size=1000) # 0,49 s; ' ketidakadilan pencipta' ->
                                                               # ['Ġke','t','idak','adilan','Ġpen','cipta']

import sentencepiece as spm
spm.SentencePieceTrainer.train(sentence_iterator=iter(kalimat), model_prefix="sp_unigram",
    vocab_size=1000, model_type="unigram", character_coverage=1.0, byte_fallback=True)
sp = spm.SentencePieceProcessor(model_file="sp_unigram.model")
sp.encode("ketidakadilan pencipta", out_type=str)  # ['▁ke','ti','dak','a','d','il','an','▁pencipta']
sp.nbest_encode_as_pieces("penciptaan", 4)         # [['▁pencipta','an'], ['▁pencipta','a','n'], ...]
```

Model BPE SentencePiece pada data yang sama: `['▁ke', 't', 'idak', 'adilan', '▁pen', 'cipta']`. transformers v5: `LlamaTokenizer()` tanpa argumen membuat tokenizer kosong berisi 3 token; `train_new_from_iterator(..., vocab_size=800)` berhasil, tetapi pada uji ini menghasilkan potongan lintas kata `an▁pen` (pre-tokenizer bawaan tidak memecah di spasi). Periksa `backend_tokenizer.pre_tokenizer` sebelum memakai pola ini.

### 4.4 Kartu fungsi (`meta.fns`)

**`str.encode`** — `str.encode(self, /, encoding='utf-8', errors='strict') -> bytes` (Python 3.12.10, `inspect.signature`).

| Parameter | Tipe | Default | Arti |
|---|---|---|---|
| encoding | str | `'utf-8'` | nama codec (`'utf-8'`, `'utf-16-le'`, `'ascii'`, …) |
| errors | str | `'strict'` | `'strict'` (error), `'replace'` (`?`), `'ignore'`, `'xmlcharrefreplace'` (`&#233;`), `'backslashreplace'` |

Return: `bytes`, 1–4 byte per code point untuk UTF-8. Jebakan: `'é'.encode('ascii')` → `UnicodeEncodeError … ordinal not in range(128)`; `len(s)` ≠ `len(s.encode())`. Kebalikannya `bytes.decode(encoding='utf-8', errors='strict')`; potongan byte UTF-8 yang terpotong gagal di `'strict'`. Dok: https://docs.python.org/3/library/stdtypes.html#str.encode.

**`unicodedata.normalize`** — `unicodedata.normalize(form, unistr, /) -> str`.

| Parameter | Tipe | Default | Arti |
|---|---|---|---|
| form | str | wajib | `'NFC'`, `'NFD'`, `'NFKC'`, `'NFKD'` |
| unistr | str | wajib | teks |

Jebakan: NFKC mengubah tampilan (`²` → `2`, `ﬁ` → `fi`); tabel Unicode mengikuti versi Python (3.12: Unicode 15.0.0). Dok: https://docs.python.org/3/library/unicodedata.html.

**`tiktoken.get_encoding`** — `tiktoken.get_encoding(encoding_name: str) -> Encoding`. Nama di 0.14.0: `gpt2`, `r50k_base`, `p50k_base`, `p50k_edit`, `cl100k_base`, `o200k_base`, `o200k_harmony`. Berkas diunduh sekali dari `openaipublic.blob.core.windows.net` lalu di-cache (`TIKTOKEN_CACHE_DIR`; kursus: `.work/cache/tiktoken`). Jebakan: offline tanpa cache → gagal; `encoding_for_model` di 0.14.0 memetakan `gpt-5`, `gpt-4.1`, `gpt-4o`, `o1`/`o3`/`o4-mini` ke o200k_base dan `gpt-oss-` ke o200k_harmony; nama GPT-6 → `KeyError`. Dok: https://github.com/openai/tiktoken.

**`tiktoken.Encoding.encode`** — `encode(self, text: str, *, allowed_special: Literal['all'] | AbstractSet[str] = set(), disallowed_special: Literal['all'] | Collection[str] = 'all') -> list[int]`.

| Parameter | Tipe | Default | Arti |
|---|---|---|---|
| text | str | wajib | teks |
| allowed_special | `'all'` atau set | `set()` | special token yang boleh dikenali dari teks |
| disallowed_special | `'all'` atau koleksi | `'all'` | special token yang memicu `ValueError` bila muncul di teks; `()` = perlakukan sebagai teks biasa |

Return: `list[int]`. Jebakan: teks pengguna berisi `<|endoftext|>` → `ValueError` secara default (fitur keamanan). `encode_ordinary(text)` mengabaikan special token dan lebih cepat.

**`tiktoken.Encoding.decode`** — `decode(self, tokens: Sequence[int], errors: str = 'replace') -> str`. Jebakan: men-decode satu token yang berisi potongan karakter UTF-8 memberi `'�'` (r50k `decode([47249])`, separuh 😀); dengan `errors='strict'` → `UnicodeDecodeError`. Untuk streaming, kumpulkan byte dengan `decode_single_token_bytes`, lalu decode bila karakternya lengkap.

**`tokenizers.Tokenizer`** — `Tokenizer(model)` (0.23.3). Atribut `normalizer`, `pre_tokenizer`, `model`, `post_processor`, `decoder`. Metode terverifikasi: `encode(sequence, pair=None, is_pretokenized=False, add_special_tokens=True) -> Encoding` (`.ids`, `.tokens`, `.offsets`, `.attention_mask`, `.overflowing`), `encode_batch(input, is_pretokenized=False, add_special_tokens=True)`, `decode(ids, skip_special_tokens=True)`, `train_from_iterator(iterator, trainer=None, length=None)`, `train(files, trainer=None)`, `from_file(path)`, `from_pretrained(identifier, revision="main", token=None)`, `save(path, pretty=True)`, `enable_padding(direction='right', pad_id=0, pad_type_id=0, pad_token='[PAD]', length=None, pad_to_multiple_of=None)`, `enable_truncation(max_length, stride=0, strategy='longest_first', direction='right')`, `token_to_id`, `id_to_token`, `get_vocab_size(with_added_tokens=True)`. Jebakan besar, **tokenizers 1.0.0** (introspeksi venv sekali-pakai): `Tokenizer` hanya spesifikasi yang bisa diedit (atribut antara lain `compile`, `from_file`, `from_pretrained`, `save`, `padding`, `truncation`); tidak ada `encode` dan `train_from_iterator`, dan `import tokenizers.trainers` → `ModuleNotFoundError`. Encode harus lewat `tokenizer.compile()` → `CompiledTokenizer`. Kursus pin 0.23.3. Dok: https://huggingface.co/docs/tokenizers/api/tokenizer.

**`tokenizers.models.BPE`** — `BPE(vocab=None, merges=None, cache_capacity=None, dropout=None, unk_token=None, continuing_subword_prefix=None, end_of_word_suffix=None, fuse_unk=None, byte_fallback=False, ignore_merges=False)`.

| Parameter | Tipe | Default | Arti |
|---|---|---|---|
| vocab | dict[str,int] | None | vocabulary (kosong = untuk dilatih) |
| merges | list[tuple[str,str]] | None | daftar merge urut peringkat |
| cache_capacity | int | None | ukuran cache kata |
| dropout | float | None | BPE-dropout (lewati merge secara acak saat encode) |
| unk_token | str | None | pengganti simbol tak dikenal (byte-level tidak butuh) |
| continuing_subword_prefix | str | None | awalan potongan lanjutan (gaya `##`) |
| end_of_word_suffix | str | None | akhiran potongan akhir kata (gaya `</w>` Sennrich) |
| fuse_unk | bool | None | gabung UNK berurutan |
| byte_fallback | bool | False | trik byte fallback SentencePiece (`<0xNN>`) |
| ignore_merges | bool | False | "match tokens with the vocab before using merges" (docstring) |

Return: model untuk `Tokenizer(...)`; `BPE.from_file("vocab.json", "merges.txt")` memuat GPT-2. Jebakan: `merges` di `tokenizer.json` baru berupa pasangan list, di `merges.txt` berupa string dipisah spasi.

**`tokenizers.trainers.BpeTrainer`** — `BpeTrainer(vocab_size=30000, min_frequency=0, show_progress=True, progress_format="indicatif", special_tokens=[], limit_alphabet=None, initial_alphabet=[], continuing_subword_prefix=None, end_of_word_suffix=None, max_token_length=None)`.

| Parameter | Tipe | Default | Arti |
|---|---|---|---|
| vocab_size | int | 30000 | ukuran akhir **termasuk** alfabet dan special token |
| min_frequency | int | 0 | frekuensi minimum pasangan agar digabung |
| show_progress / progress_format | bool / str | True / `"indicatif"` | bilah progres |
| special_tokens | list | [] | mendapat ID pertama (0, 1, …), alfabet sesudahnya |
| limit_alphabet | int | None | batasi jumlah karakter dasar |
| initial_alphabet | list[str] | [] | karakter dasar wajib; byte-level: `ByteLevel.alphabet()` (256) |
| continuing_subword_prefix, end_of_word_suffix | str | None | penanda gaya WordPiece/Sennrich |
| max_token_length | int | None | cegah token sangat panjang (mis. `======`) |

Jebakan: tanpa `initial_alphabet=ByteLevel.alphabet()` byte yang tidak muncul di korpus tidak masuk vocab; special token menggeser semua ID (ID merge pertama = 256 + jumlah special). Pelatihan berhenti lebih awal bila tidak ada pasangan tersisa (UU jenuh pada 3.913 merge walau diminta 8.000). 0.23.3 juga punya `ParityBpeTrainer(num_merges=32000, variant="base", ratio=None, …)` dengan satu iterator per bahasa (§6). Dok: https://huggingface.co/docs/tokenizers/api/trainers.

**`tokenizers.pre_tokenizers.ByteLevel`** — `ByteLevel(add_prefix_space=True, trim_offsets=True, use_regex=True)`; statis `ByteLevel.alphabet()` → 256 karakter. Jebakan: default `add_prefix_space=True` (menambah spasi sebelum kata pertama), sedangkan `tokenizer.json` GPT-2 memakai `false`; tokenizer modern (Qwen3.5, DeepSeek) memakai `Split(regex)` terpisah lalu `ByteLevel(use_regex=False)`. Contoh docstring: `pre_tokenize_str("Hello my friend, how is it going?")` → `[('ĠHello', (0, 5)), ('Ġmy', (5, 8)), …]`. Dok: https://huggingface.co/docs/tokenizers/api/pre-tokenizers.

**`transformers.AutoTokenizer.from_pretrained`** — `from_pretrained(pretrained_model_name_or_path, *inputs, **kwargs) -> TokenizersBackend | SentencePieceBackend` (5.27.1). v5: satu kelas per model dengan backend `TokenizersBackend` (Rust; alias lama `PreTrainedTokenizerFast`), `SentencePieceBackend`, `PythonBackend` (alias `PreTrainedTokenizer`); `GPT2TokenizerFast` kini alias `GPT2Tokenizer`. `MistralCommonBackend` hanya dummy bila `mistral_common` tidak terpasang. Jebakan `[dijalankan]`: dengan `HF_HUB_OFFLINE=1` dan hanya `config.json` di cache, `AutoTokenizer.from_pretrained("google-bert/bert-base-multilingual-cased")` tidak melempar exception dan mengembalikan `BertTokenizer` berisi 5 token, sehingga semua kata menjadi `[UNK]`; daring: 119.547 token. Selalu cek `len(tok)` sesudah memuat. Dok: https://huggingface.co/docs/transformers/main_classes/tokenizer.

**`transformers.PreTrainedTokenizerBase.__call__`** — `__call__(self, text=None, text_pair=None, text_target=None, text_pair_target=None, add_special_tokens=True, padding=False, truncation=None, max_length=None, stride=0, is_split_into_words=False, pad_to_multiple_of=None, padding_side=None, return_tensors=None, return_token_type_ids=None, return_attention_mask=None, return_overflowing_tokens=False, return_special_tokens_mask=False, return_offsets_mapping=False, return_length=False, verbose=True, tokenizer_kwargs=None, **kwargs) -> BatchEncoding`.

| Parameter | Tipe | Default | Arti |
|---|---|---|---|
| text | str / list[str] | None | satu teks atau batch |
| add_special_tokens | bool | True | tambah BOS/EOS/CLS/SEP sesuai model |
| padding | bool / str | False | `True`/`'longest'`, `'max_length'`, `False` |
| truncation | bool / str | None | `True`/`'longest_first'`, … |
| max_length | int | None | batas panjang |
| padding_side | str | None | `'left'`/`'right'` per panggilan |
| return_tensors | str | None | `'pt'`, `'np'` |
| return_attention_mask | bool | None | default mengikuti model |
| return_offsets_mapping | bool | False | posisi karakter tiap token |

Return: `BatchEncoding` (dict `input_ids`, `attention_mask`, …); dengan `return_tensors="pt"` shape (B, T). Jebakan: `encode_plus` dan `batch_encode_plus` tidak ada lagi (`hasattr` = False); `split_special_tokens=True` lewat `**kwargs` mematikan pengenalan special token di teks; GPT-2 tanpa `pad_token` gagal saat `padding=True`.

**`transformers.PreTrainedTokenizerBase.convert_ids_to_tokens`** — `convert_ids_to_tokens(self, ids: int | list[int], skip_special_tokens: bool = False) -> str | list[str]`. Mengembalikan token mentah (`ĠIndonesia`, `▁membaca`, `##nya`), bukan teks. Jebakan: untuk teks pakai `decode`; `decode` atas list-of-list kini mengembalikan list string (`batch_decode` masih ada).

**`sentencepiece.SentencePieceTrainer.train`** — `train(arg=None, logstream=None, **kwargs)` (0.2.3; alias `Train`). kwargs penting (default dari log trainer): `input` (berkas) atau `sentence_iterator`, `model_prefix`, `vocab_size`, `model_type` (default `UNIGRAM`; juga `bpe`, `char`, `word`), `character_coverage` (0,9995), `byte_fallback` (False), `max_sentence_length` (4192 byte), `split_digits` (False), `split_by_whitespace` (True), `add_dummy_prefix` (True), `user_defined_symbols`. Return None; menulis `<prefix>.model` dan `<prefix>.vocab`. Jebakan `[dijalankan]`: baris lebih panjang dari 4192 byte dilewati; berkas UU (3 baris, terpanjang 82.866 byte) membuat training gagal dengan `RuntimeError: … [!sentences_.empty()]`; solusi: pecah per kalimat dan pakai `sentence_iterator`. `logstream` harus objek berkas sungguhan (`io.StringIO` → `io.UnsupportedOperation: fileno`). Dok: https://github.com/google/sentencepiece.

**`sentencepiece.SentencePieceProcessor`** — `SentencePieceProcessor(model_file=None, model_proto=None, out_type=None, add_bos=False, add_eos=False, reverse=False, emit_unk_piece=False, enable_sampling=False, nbest_size=-1, alpha=0.1, num_threads=-1, return_type=None)`. Metode: `encode(input, add_bos=None, add_eos=None, …, enable_sampling=None, nbest_size=None, alpha=None, out_type=None)`, `decode`, `nbest_encode_as_pieces(input, nbest_size)`, `id_to_piece`, `piece_to_id`, `get_score`, `get_piece_size`, `unk_id`/`bos_id`/`eos_id`/`pad_id`. Jebakan: metode `Init` tidak ada di 0.2.3 (`AttributeError`); `out_type=str` untuk potongan, bawaan ID; n-best dan sampling bermakna untuk model Unigram.

**`torch.nn.functional.one_hot`** — `one_hot(tensor, num_classes=-1) -> LongTensor` (docstring torch 2.16.0+cpu; fungsi C sehingga `inspect.signature` tidak tersedia; kartu ditambahkan orchestrator 25 Des 2026 setelah fungsi ini masuk `meta.fns` saat build, dicek di venv).

| Parameter | Tipe | Default | Arti |
|---|---|---|---|
| tensor | LongTensor | wajib | indeks kelas (token ID) |
| num_classes | int | `-1` | jumlah kelas; `-1` = nilai terbesar + 1 |

Return: tensor int64 berbentuk `(*tensor.shape, num_classes)`. Contoh: `one_hot(tensor([2, 0, 1]), num_classes=4)` → `[[0,0,1,0],[1,0,0,0],[0,1,0,0]]`. Jebakan: indeks ≥ `num_classes` → `RuntimeError: Class values must be smaller than num_classes.`; input float → `RuntimeError: one_hot is only applicable to index tensor of type LongTensor.`; hasil int64 perlu `.float()` sebelum dikalikan dengan matriks bobot (one-hot × W = lookup baris, §2). Dok: https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.one_hot.html.

### 4.5 Penghitung token lintas tokenizer (dasar `code/bandingkan_tokenizer.py`) `[dijalankan]`

```python
import os, tiktoken
from tokenizers import Tokenizer
from huggingface_hub import hf_hub_download
os.environ.setdefault("HF_HOME", "d:/Thoriq/Courses/AI Generative/.work/cache/hf")
def tt(name): e = tiktoken.get_encoding(name); return lambda s: len(e.encode_ordinary(s))
def hf(repo): t = Tokenizer.from_file(hf_hub_download(repo, "tokenizer.json")); return lambda s: len(t.encode(s, add_special_tokens=False).ids)
TOK = {"gpt2_r50k": tt("r50k_base"), "cl100k": tt("cl100k_base"), "o200k": tt("o200k_base"),
       "qwen3.5": hf("Qwen/Qwen3.5-0.8B"), "gemma4": hf("google/gemma-4-E2B-it"), "deepseek_v4": hf("deepseek-ai/DeepSeek-V4-Flash")}
# per bahasa: n = sum(f(baris) for baris in teks); premium = n_bahasa / n_eng (tokenizer sama)
```

Waktu nyata: memuat 8 tokenizer 7,6 s; menghitung 10 bahasa × 1.997 kalimat 0,9–6,8 s per tokenizer; total 33 s. Unduhan: tokenizer Gemma 4 32,2 MB, Qwen3.5 12,8 MB, DeepSeek-V4-Flash 6,4 MB, plus berkas tiktoken.

### 4.6 Implementasi acuan JavaScript untuk `TXT.tok` `[dijalankan di Node 24]`

Berkas acuan: `.work/scratch/riset-M06/code/tok_ref.mjs`. Format data: `uint8` panjang tiap token (n buah, maksimum 128) lalu byte token bersambung urut peringkat, di-gzip. Hasil uji: r50k_base dan o200k_base sama-sama 0 selisih dari tiktoken pada 1.513 baris (150 baris pertama dari 10 berkas NTREX + 13 kasus tepi: spasi ganda, tab, CRLF, kode, emoji, aksara Jawa, U+00A0, U+0085, U+FEFF). Muat 110 ms (r50k) dan 379 ms (o200k); encode 1.513 baris 467 ms dan 1.093 ms.

```js
const PAT_R50K = /'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+/gu;
const C = "(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])?";   // pengganti (?i:...)
const PAT_O200K = new RegExp([
  "[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]*[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]+" + C,
  "[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]+[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]*" + C,
  "\\p{N}{1,3}", " ?[^\\s\\p{L}\\p{N}]+[\\r\\n/]*", "\\s*[\\r\\n]+", "\\s+(?!\\S)", "\\s+"].join("|"), "gu");
function bpe(bytes, rank) {                 // rank: Map<string latin1, int>
  const whole = latin1(bytes); if (rank.has(whole)) return [rank.get(whole)];
  let parts = Array.from(whole);
  while (parts.length > 1) {
    let best = Infinity, bi = -1;
    for (let i = 0; i < parts.length - 1; i++) { const r = rank.get(parts[i] + parts[i+1]); if (r !== undefined && r < best) { best = r; bi = i; } }
    if (bi < 0) break;
    parts.splice(bi, 2, parts[bi] + parts[bi+1]);
  }
  return parts.map(p => rank.get(p));
}
function encode(text, tk, pat) { const out = []; for (const m of text.matchAll(pat)) out.push(...bpe(new TextEncoder().encode(m[0]), tk.rank)); return out; }
```

Di browser, ganti `zlib.gunzipSync` dengan `new Response(new Blob([u8]).stream().pipeThrough(new DecompressionStream('gzip'))).arrayBuffer()`; data datang dari skrip aset base64, tanpa `fetch` berkas lokal. Bagian browser: `[tidak dijalankan: halaman belum ada; algoritma diuji di Node]`.

## 5. Angka penting & praktik industri

### 5.1 Token lintas bahasa (deliverable 4; sumber aset `tabel-token-bahasa`) `[dijalankan]`

**Kondisi.** Korpus: NTREX-128 (Federmann, Kocmi & Xin 2022), 1.997 kalimat berita WMT19 dari bahasa Inggris yang diterjemahkan manusia; lisensi CC BY-SA 4.0 (README dan `LICENSE.md` repo resmi, dicek 2026-12-24). Inggris = berkas sumber asli `newstest2019-src.eng.txt`. Setiap baris di-encode terpisah tanpa special token lalu dijumlah. Kata = pemisahan spasi; karakter = code point tanpa newline. Tokenizer: tiktoken 0.14.0 (r50k_base = GPT-2, cl100k_base = GPT-4 dan GPT-3.5, o200k_base = GPT-4o sampai GPT-5 menurut pemetaan `tiktoken`), `tokenizer.json` resmi Qwen/Qwen3.5-0.8B, google/gemma-4-E2B-it, deepseek-ai/DeepSeek-V4-Flash, model SentencePiece XLM-R, dan WordPiece IndoBERT. Skrip `.work/scratch/riset-M06/code/part3.py`, 33 detik.

**Premium terhadap bahasa Inggris** (token bahasa X / token teks Inggris, tokenizer sama; definisi Petrov dkk. 2023):

| Bahasa | GPT-2 r50k | cl100k | o200k | Qwen3.5 | Gemma 4 | DeepSeek-V4 | XLM-R | IndoBERT* |
|---|---|---|---|---|---|---|---|---|
| Inggris | 1,000 | 1,000 | 1,000 | 1,000 | 1,000 | 1,000 | 1,000 | 1,000 |
| **Indonesia** | **2,037** | **1,570** | **1,271** | **1,109** | **1,152** | **1,376** | **0,962** | **0,750** |
| Melayu | 1,972 | 1,562 | 1,267 | 1,157 | 1,174 | 1,377 | 0,932 | 0,786 |
| Filipino | 1,977 | 1,805 | 1,493 | 1,701 | 1,580 | 1,758 | 1,281 | 1,345 |
| Vietnam | 4,450 | 2,454 | 1,490 | 1,322 | 1,353 | 2,127 | 1,183 | 1,407 |
| Hindi | 7,635 | 4,909 | 1,617 | 2,073 | 1,345 | 2,908 | 1,291 | (0,851) |
| Arab | 4,513 | 3,153 | 1,433 | 1,361 | 1,516 | 1,699 | 1,205 | (0,644) |
| Thai | 8,231 | 4,002 | 1,832 | 1,174 | 1,507 | 1,718 | 1,057 | (0,224) |
| Mandarin | 3,220 | 1,904 | 1,259 | 0,931 | 1,094 | 0,952 | 0,970 | (1,161) |
| Jepang | 2,877 | 2,294 | 1,695 | 1,186 | 1,215 | 1,468 | 1,137 | (0,850) |

\*IndoBERT (WordPiece tanpa byte fallback) memetakan kata tak dikenal ke `[UNK]`: tingkat `[UNK]` 0,02% (Inggris), 0,03% (Indonesia), 5,6% (Vietnam), 47% (Thai), 90% (Arab), 91% (Hindi), 95% (Mandarin). Angka dalam kurung tampak "murah" hanya karena informasi dibuang.

**Token per kata** (bahasa berspasi) dan **token per karakter**:

| Bahasa | r50k | cl100k | o200k | Qwen3.5 | Gemma 4 | DeepSeek-V4 |
|---|---|---|---|---|---|---|
| Inggris (42.034 kata; 247.720 kar.) | 1,240 / 0,210 | 1,243 / 0,211 | 1,234 / 0,209 | 1,257 / 0,213 | 1,262 / 0,214 | 1,249 / 0,212 |
| Indonesia (40.159; 286.972) | 2,644 / 0,370 | 2,043 / 0,286 | 1,642 / 0,230 | 1,460 / 0,204 | 1,522 / 0,213 | 1,799 / 0,252 |
| Melayu (38.884; 277.183) | 2,644 / 0,371 | 2,099 / 0,294 | 1,690 / 0,237 | 1,571 / 0,220 | 1,601 / 0,225 | 1,859 / 0,261 |
| Vietnam (59.475; 271.121) | 3,900 / 0,856 | 2,156 / 0,473 | 1,299 / 0,285 | 1,174 / 0,258 | 1,207 / 0,265 | 1,877 / 0,412 |
| Hindi (51.954; 261.575) | 7,661 / 1,522 | 4,937 / 0,981 | 1,614 / 0,321 | 2,108 / 0,419 | 1,373 / 0,273 | 2,938 / 0,584 |
| Arab (38.683; 231.181) | 6,081 / 1,018 | 4,258 / 0,713 | 1,921 / 0,321 | 1,858 / 0,311 | 2,079 / 0,348 | 2,305 / 0,386 |

Bacaan: teks Indonesia punya **lebih sedikit kata** (40.159) tetapi **lebih banyak karakter** (286.972) daripada teks Inggris setara, karena kata berimbuhan panjang. Tokenizer generasi 2019 (GPT-2, dibuat untuk model yang dilatih pada WebText yang didominasi bahasa Inggris) membayar dua kali lipat; tokenizer 2024–2026 dengan vocabulary 200–262 ribu menurunkan premium Indonesia ke 1,11–1,27. Aturan praktis untuk teks berita: **1.000 kata Indonesia ≈ 1.460–1.640 token** pada tokenizer modern, ≈ 2.640 pada GPT-2.

**Pengali biaya dan konteks** (contoh o200k_base): biaya ×1,271; isi efektif jendela konteks ÷1,271 (jendela 1.000.000 token ≈ 787 ribu token-setara Inggris). Untuk harga per token tiap vendor lihat M45; untuk model tertutup yang tokenizernya tidak dipublikasikan (Claude, GPT-6, Gemini) angka ini **tidak bisa diukur offline**: Anthropic menyediakan endpoint penghitung token resmi ("All active models support token counting"; halaman token-counting, dicek HTTP 200), sedangkan `tiktoken` 0.14.0 tidak memetakan nama GPT-6.

### 5.2 Ukuran vocabulary 2018–2026 (deliverable 3 dan 10; dibaca dari `config.json` resmi)

| Model | Tahun | `vocab_size` | Algoritma tokenizer | Catatan |
|---|---|---|---|---|
| BERT-base-uncased | 2018 | 30.522 | WordPiece | Apache-2.0 |
| mBERT cased | 2018 | 119.547 | WordPiece | |
| GPT-2 | 2019 | 50.257 | byte-level BPE | 256 + 50.000 merge + 1 |
| RoBERTa-base | 2019 | 50.265 | byte-level BPE (vocab GPT-2) | |
| T5-small | 2019 | 32.128 | SentencePiece Unigram | |
| XLM-R base | 2019 | 250.002 | SentencePiece Unigram | |
| IndoBERT base p1 | 2020 | 50.000 | WordPiece | MIT; tokenizer (`vocab.txt`) hanya 30.521 token |
| GPT-NeoX-20B | 2022 | 50.432 | byte-level BPE | = 128 × 394 |
| BLOOM-560m | 2022 | 250.880 | byte-level BPE | |
| Pythia-160m | 2023 | 50.304 | byte-level BPE | = 128 × 393 |
| Falcon-7B | 2023 | 65.024 | BPE | |
| Mistral-7B v0.1 → v0.3 | 2023 → 2024 | 32.000 → 32.768 | SentencePiece BPE | |
| Llama 3 | 2024 | 128K | tiktoken BPE: 100K + 28K token non-Inggris | makalah (repo gated); kompresi Inggris 3,17 → 3,94 karakter/token vs Llama 2 |
| Mistral-Nemo | 2024 | 131.072 | Tekken | |
| Qwen2.5-7B | 2024 | 152.064 | byte-level BPE | |
| DeepSeek-V3 | 2024 | 129.280 | byte-level BPE | |
| Qwen3-8B | 2025 | 151.936 | byte-level BPE | |
| Kimi-K2 | 2025 | 163.840 | tiktoken (`tiktoken.model`) | |
| gpt-oss-20b/120b | 2025 | 201.088 | o200k_harmony | Apache-2.0 |
| Phi-4-mini | 2025 | 200.064 | — | |
| SmolLM3-3B | 2025 | 128.256 | — | |
| Gemma 4 (E2B … 31B) | 2026 | 262.144 | BPE + byte fallback (gaya SentencePiece) | Apache-2.0 |
| Qwen3.5 (0.8B …) | 2026 | 248.320 | byte-level BPE | tokenizer 248.070 token |
| DeepSeek-V4-Flash | 2026 | 129.280 | byte-level BPE | MIT |
| Kimi-K3 | 2026 | 163.840 | tiktoken | sama dengan Kimi-K2 |
| MiniMax-M3 | 2026 | 200.064 | — | |
| Mistral-Large-4 | 2026 | 204.800 | Tekken | |
| GLM-5.4 | 2026 | 154.880 | — | |
| Qwen4-35B-A3B | 2026 | 248.320 | berkas `tiktoken.model` (+ salinan `tokenizer-compat/tokenizer.json`) | repo 2026-12-03 |

Tahun 2018–2023 dari makalah atau rilis asli; 2024–2026 = tanggal pembuatan repo Hugging Face (`created_at`). Kolom algoritma "—" berarti tidak diperiksa di riset ini. Semua flagship terbuka yang dicek (Gemma 4, Qwen3.5/Qwen4, DeepSeek-V4, Kimi-K3, Mistral-Large-4, GLM-5.4, MiniMax-M3, gpt-oss) masih memakai tokenizer subword; tidak ada yang tingkat byte.

### 5.3 Angka lain yang layak dikutip

- **Vocabulary optimal ikut naik dengan compute** (Tao dkk. 2024, arXiv 2407.13623, abstrak): vocabulary optimal Llama2-70B "should have been at least 216K, 7 times larger than its vocabulary of 32K"; menaikkan 32K → 43K memperbaiki ARC-Challenge 29,1 → 32,0 pada 2,3e21 FLOPs.
- **Ketimpangan bahasa** (Petrov dkk. 2023, arXiv 2305.15425, abstrak): panjang tokenisasi teks terjemahan bisa berbeda "up to 15 times"; model karakter dan byte pun > 4× untuk beberapa pasangan bahasa.
- **Parity-aware BPE** (Foroutan dkk., arXiv 2508.04796; ACL 2026 long paper menurut ACL Anthology): mengurangi ketimpangan (koefisien Gini biaya token per bahasa) hingga 89% dibanding BPE klasik, dengan dampak kecil pada kompresi global (angka 89% dicek verifikator di abstrak arXiv v3; status ACL 2026 dari hasil pencarian; teks penuh tidak dibaca).
- **SuperBPE** (Liu dkk. 2025, arXiv 2503.13423): pada vocabulary 200K, "up to 33% fewer tokens than BPE on average"; model 8B +4,0% rata-rata di 30 tugas (+8,2% MMLU) dengan model, vocabulary, dan compute yang sama.
- **Kompresi Llama 3** (arXiv 2407.21783): 3,17 → 3,94 karakter per token pada sampel teks Inggris dibanding tokenizer Llama 2.
- **Tokenizer Anthropic** (release notes, R01/FACTS): tokenizer sejak Opus 4.7 menghasilkan ±30% lebih banyak token untuk teks yang sama; jadi harga per token tidak sebanding lintas generasi model.
- **Pembulatan vocab** (aturan praktis, terlihat di config): 50.304, 50.432, 129.280, 151.936, 163.840, 200.064, 201.088, 204.800, 248.320 semuanya kelipatan 128; 262.144 = \(2^{18}\). GPT-2 (50.257) tidak.
- **Ukuran berkas tokenizer** (unduhan 2026-12-24): `tokenizer.json` Gemma 4 32.155.733 byte, gpt-oss 27.868.174, Mistral-Large-4 27.851.075, GLM-5.4 20.217.442, Qwen3.5 12.807.982, DeepSeek-V4-Flash 6.367.146, GPT-2 `merges.txt` + `vocab.json` (lihat repo); tiktoken o200k_base dikemas ulang 993.632 byte gzip.

## 6. Perkembangan terbaru 2025–2026

**Library dan API (berdampak langsung pada kode kursus).**
- **transformers v5** (5.0.0 rilis 2026-01-26; kursus 5.27.1): backend tokenizer disatukan (`TokenizersBackend`, `SentencePieceBackend`, `PythonBackend`), `encode_plus`/`batch_encode_plus` dihapus, `padding_side` bisa per panggilan, tokenizer kosong bisa dibuat lalu dilatih (`LlamaTokenizer()` → 3 token, lalu `train_new_from_iterator`). Diverifikasi dengan introspeksi (§4.4). Pramuka S3 §1 menulis `encode_plus` "deprecated"; kenyataannya sudah tidak ada.
- **tokenizers 0.23.x** (0.23.1 PyPI 2026-04-27; 0.23.3 2026-10-09): `ParityBpeTrainer` tersedia di 0.23.3 (docstring: "parity-aware BPE that ensures cross-lingual fairness", satu iterator per bahasa, `ratio` target kompresi per bahasa; versi kemunculan pertamanya tidak dicek). Di 0.23.3 `BpeTrainer` juga punya parameter `progress_format`, dan `Tokenizer` punya `encode_batch_fast`, `async_encode`, `from_buffer`. minbpe memecah seri dengan `max(stats, key=stats.get)` (baris 35 `minbpe/basic.py`, dicek ulang verifikator), yakni pasangan yang pertama muncul.
- **tokenizers 1.0.0** (PyPI 2026-12-15; rc1 2026-09-21 … rc6 2026-12-10): `Tokenizer` menjadi spesifikasi yang harus di-`compile()` menjadi `CompiledTokenizer` sebelum encode (README PyPI 1.0.0, catatan rc.4); `TOKENIZERS_PARALLELISM` diabaikan, diganti `set_max_threads` (rc.6); Python minimal 3.11 (rc.5); numpy bukan dependensi lagi (rc.5); format `tokenizer.json` "2.0" (rc.6); fitur training dihapus dari crate Rust dan "will be redesigned and come back after 1.0" (rc.5). Introspeksi 1.0.0 di venv sekali-pakai: modul `tokenizers.trainers` tidak ada. Klaim kecepatan "hingga 50×" hanya terbaca dari liputan sekunder; blog resmi gagal dibuka (§15). **Implikasi:** M06 wajib memakai 0.23.3.
- **tiktoken 0.14.0** (PyPI 2026-08-17; 0.13.0 2026-05-15) memuat encoding `o200k_harmony` (o200k_base + special token format harmony gpt-oss; n_vocab 201.088) dan pemetaan `gpt-5` → o200k_base; tidak ada pemetaan GPT-6 (introspeksi). Keduanya bukan fitur baru 2026: CHANGELOG tiktoken mencatat dukungan GPT-5 sejak 0.11.0 (PyPI 2025-08-08) dan pengenalan identifier `gpt-5` di 0.12.0 (2025-10-06); 0.14.0 hanya menambah pencarian model seri GPT-5 lainnya. Versi kemunculan pertama `o200k_harmony` tidak dicek.

**Tokenizer model 2025–2026.**
- OpenAI gpt-oss (repo HF 2025-08-04, Apache-2.0): `tokenizer.json` dengan 199.998 token reguler identik byte-per-byte dengan o200k_base (diverifikasi, 0 selisih) + 21 added token harmony (`<|start|>`, `<|channel|>`, `<|message|>`, `<|call|>`, `<|return|>`, …).
- Anthropic: tokenizer baru sejak Claude Opus 4.7 (tanggal 2026-04-16 menurut pramuka S1, tidak dicek ulang), ±30% lebih banyak token untuk teks yang sama (dinyatakan resmi di release notes, R01). Isi tokenizernya tidak dipublikasikan.
- Vocabulary flagship terbuka 2026: Gemma 4 262.144; Qwen3.5 dan Qwen4 248.320; Mistral-Large-4 204.800; MiniMax-M3 200.064; Kimi-K3 163.840; GLM-5.4 154.880; DeepSeek-V4 129.280 (config, §5.2). Repo Qwen4-35B-A3B (2026-12-03) mengirim `tiktoken.model` di akar repo, ditambah salinan kompatibilitas di folder `tokenizer-compat/` (`tokenizer.json`, `merges.txt`, `tokenizer_config.json`) dan `README-tokenizer.md` (daftar berkas HF API, dicek verifikator 2026-12-24; isinya tidak diperiksa).

**Riset tokenisasi.**
- SuperBPE (arXiv 2503.13423, Mar 2025): token "superword" melintasi spasi.
- Over-Tokenized Transformer (arXiv 2501.16975, Jan 2025): vocabulary input terpisah yang besar (multi-gram) memberi hubungan log-linear antara ukuran vocabulary input dan loss.
- Parity-aware BPE (arXiv 2508.04796, Agu 2025; v3 2 Jul 2026; ACL 2026): merge dipilih untuk bahasa dengan kompresi terburuk; implementasi github.com/swiss-ai/parity-aware-bpe dan `ParityBpeTrainer`.
- Engram (DeepSeek, arXiv 2601.07372, 12 Jan 2026): "conditional memory" berupa tabel n-gram embedding dengan lookup hash O(1), sumbu sparsity kedua di samping MoE. Tetap memakai tokenizer biasa; hanya kotak "sesudah tokenizer" di M06, rinci di M20.

**Model tingkat byte dan tanpa tokenizer (deliverable 7, status 24 Des 2026).**

| Pendekatan | Sumber primer | Bobot publik (repo HF) | Status |
|---|---|---|---|
| BLT (Byte Latent Transformer): patch byte dinamis berbasis entropi byte berikutnya; studi scaling sampai 8B parameter dan 4T byte | Pagnoni dkk., arXiv 2412.09871 (13 Des 2024) | `facebook/blt-1b`, `facebook/blt-7b` (2025-04-15), `facebook/blt-entropy`; lisensi "other", gated manual | riset dengan bobot |
| H-Net (dynamic chunking end-to-end) | Hwang, Wang & Gu, arXiv 2507.07955 (10 Jul 2025) | tidak dicek resmi; ada repo pihak ketiga 2026 | riset |
| HAT / TFree-HAT (encoder byte → kata → backbone → decoder byte) | arXiv 2501.10322 (Jan 2025); Aleph Alpha, arXiv 2603.15953 (16 Mar 2026): sampai 70B, konversi Llama 3.1 8B/70B, 7B dari nol ±4T kata | `Aleph-Alpha/llama-3_1-8b-tfree-hat-*` (2025-04-25), `…70b-tfree-hat-sft` (2025-07-31); lisensi "other" | model menengah terbuka |
| Bolmo ("byteifying" model subword) | arXiv 2512.15586 (17 Des 2025) | `allenai/Bolmo-1B` (2025-12-10), `allenai/Bolmo-7B` (2025-12-13), Apache-2.0 | model terbuka kecil–menengah |
| EvaByte | (makalah tidak dicek) | `EvaByte/EvaByte` (2025-01-08), Apache-2.0 | riset |
| ByT5, MambaByte | 2021, 2024 | `google/byt5-*`, `JunxiongWang/MambaByte_*` | historis |

Kesimpulan untuk halaman: pada Desember 2026 pendekatan tanpa tokenizer **sudah punya bobot terbuka sampai skala 70B**, tetapi tidak satu pun flagship terbuka yang dicek di §5.2 memakainya, dan vendor tertutup tidak menyatakan memakainya. Klaim model tertutup memakai byte-level = spekulasi.

## 7. Spesifikasi lab interaktif

Library: `TXT.utf8`, `TXT.bpe.train/step/encode/decode`, `TXT.tok.load`, `TXT.mini.corpus` (FOUNDATION-SPEC §3.2), `Plot.tokens`, `Plot.bars`, `Plot.matrix`, `V3.heatPlane`. Semua vektor uji `[dijalankan]` di Python dan tersimpan di sidecar `research/data/R06-tokenisasi.json`.

### 7.1 `lab-utf8` — Dari Huruf ke Byte (2D)

**Tujuan.** Pembaca mengetik teks dan melihat tiga lapis: grapheme → code point → byte UTF-8, plus bentuk NFC/NFD/NFKC. *Yang harus disadari:* satu huruf yang tampak bisa beberapa code point dan beberapa byte; dua teks yang tampak sama bisa berbeda byte.

**Data.** Input pengguna (maks 200 karakter) + tombol contoh: `é` (NFC), `é` (NFD), `€`, `ꦲꦤꦕꦫꦏ`, `😀`, `👍🏽`, `🇮🇩`, `👨‍👩‍👧`, `ﬁ`, `²`, `Ａ`.

**Algoritma.**
```text
graphemes = [...new Intl.Segmenter('id', {granularity: 'grapheme'}).segment(s)]
for g in graphemes:
  for cp of g (iterasi string JS = per code point):
     bytes = TextEncoder.encode(cp)        // 1–4 byte; tandai pola bit (G6)
tampilkan s.normalize('NFC'|'NFD'|'NFKC'|'NFKD') dengan daftar code point masing-masing
hitung: grapheme, code point (Array.from(s).length), byte (TextEncoder), unit UTF-16 (s.length)
```

**Kontrol.** Kotak teks; pilihan bentuk normalisasi (NFC/NFD/NFKC/NFKD); sakelar "tampilkan bit" (biner per byte, bit pola `110`/`10` diwarnai).

**Visual.** Tiga baris kotak bersarang: grapheme (kotak besar) berisi chip code point (`U+00E9`), berisi chip byte hex (`C3` `A9`). Warna byte menurut panjang pola (1/2/3/4 byte). Panel kanan: empat penghitung panjang dengan label "Python `len`" dan "JavaScript `.length`".

**Vektor uji** (input → code point; byte; grapheme/cp/byte/UTF-16):
1. `é` (U+00E9) → `U+00E9`; `C3 A9`; 1/1/2/1; NFD → `U+0065 U+0301`.
2. `e` + U+0301 → `U+0065 U+0301`; `65 CC 81`; 1/2/3/2; NFC → `U+00E9`.
3. `€` → `U+20AC`; `E2 82 AC`; 1/1/3/1.
4. `😀` → `U+1F600`; `F0 9F 98 80`; 1/1/4/2.
5. `👨‍👩‍👧` → 5 code point (U+1F468 U+200D U+1F469 U+200D U+1F467); `F0 9F 91 A8 E2 80 8D F0 9F 91 A9 E2 80 8D F0 9F 91 A7` (18 byte); 1/5/18/8.
6. `ﬁ` (U+FB01) → `EF AC 81`; NFKC → `fi` (U+0066 U+0069); `²` → NFKC `2`; `Ａ` (U+FF21, `EF BC A1`) → NFKC `A`.

**Kasus tepi.** String kosong (semua nol). Surrogate tunggal dari tempelan rusak: `TextEncoder` menggantinya dengan U+FFFD (`EF BF BD`); tampilkan peringatan. Hasil `Intl.Segmenter` untuk emoji ZWJ bergantung versi Unicode browser; tampilkan catatan bila jumlah grapheme berbeda dari vektor uji.

### 7.2 `lab-bpe-trainer` — BPE Trainer Langkah demi Langkah (2D)

**Tujuan.** Melatih BPE byte-level satu merge per klik. *Yang harus disadari:* subword muncul sendiri dari statistik; imbuhan yang sering menjadi token; kompresi naik cepat lalu melandai.

**Data.** Tiga pilihan: (a) **korpus mini imbuhan** (teks persis di §2.3 dan sidecar `korpus_mini_bpe.teks`, 236 byte); (b) **Bahasa Mini** `TXT.mini.corpus(300, 1)` dengan format `' '.join(' '.join(s) for s in kalimat)` (token dipisah spasi, kalimat disambung spasi, tanpa `<s>`/`</s>`; 9.423 byte, 1.827 kata, diawali `budi membeli pintu . dia melihat pintu itu . satu tambah lima sama dengan enam .`); (c) teks tempelan (maks 20.000 karakter).

**Algoritma** (harus identik dengan `tokenizers` 0.23.3):
```text
pre = regex GPT-2 (lihat §4.6 PAT_R50K) atas teks; kata[w] = frekuensi
simbol dasar = 256 karakter bytes_to_unicode, ID = urutan code point (! = 0 … Ġ = 220 … Ń = 255)
langkah():
  hitung count(a,b) = Σ_w freq(w) · jumlah kemunculan (a,b) bersebelahan di w   // termasuk tumpang-tindih
  pilih (a,b) dengan count terbesar; seri → (ID[a], ID[b]) terkecil (urut leksikografis)
  ID[a+b] = 256 + jumlah merge sebelumnya; ganti a b → ab kiri-ke-kanan tanpa tumpang-tindih di tiap kata
  catat: pasangan, count, jumlah seri, total token, rasio = byte / total token
encode(kata baru) = ulangi: gabung pasangan bersebelahan dengan peringkat merge terendah (semua kemunculannya)
```

**Kontrol.** Pilih korpus; tombol "1 merge", "10 merge", "otomatis" (kecepatan 1–20 merge/detik), "ulang"; slider target 0–300 merge; kotak "uji encode" (default ` dimainkannya`); sakelar "tampilkan Ġ sebagai ␣".

**Visual.** (1) Tabel 10 pasangan teratas dengan batang horizontal, baris terpilih disorot, pasangan seri diberi ikon dan tooltip aturan seri. (2) Vocabulary tumbuh: chip token baru masuk dari kanan, warna khusus bila token adalah imbuhan umum (`kan`, `nya`, `an`, `di`, `Ġme`, `Ġber`, `Ġdi`). (3) Teks korpus dengan batas token berwarna (`Plot.tokens`). (4) Grafik rasio byte/token vs jumlah merge. (5) Pohon merge kata uji (G2).

**Vektor uji.**
1. Korpus mini, 10 merge → `an, kan, Ġm, in, ny, Ġme, ain, di, it, nya`; count `16, 10, 10, 7, 7, 6, 5, 5, 5, 5`; seri `1, 2, 1, 2, 1, 1, 5, 3, 2, 1`; total token `220, 210, 200, 193, 186, 180, 175, 170, 165, 160`; rasio akhir `1,4750`.
2. Korpus mini, encode ` dimainkannya` → `Ġ di m ain kan nya` = `[220, 263, 76, 262, 257, 265]`; decode → teks asli.
3. Korpus mini, encode `ibu membacakan cerita.` → `[72, 65, 84, 261, 76, 65, 64, 66, 64, 257, 220, 66, 68, 81, 264, 64, 13]` (token `i b u Ġme m b a c a kan Ġ c e r it a .`).
4. Korpus mini, encode `Ibu memainkan musik!` → `[40, 65, 84, 261, 76, 262, 257, 258, 84, 82, 72, 74, 0]`.
5. Bahasa Mini (300, 1): 12 merge pertama `Ġ.` (347), `Ġm` (303), `ng` (272), `Ġme` (253), `Ġd` (226), `mb` (161), `tu` (160), `li` (145), `Ġb` (131), `Ġs` (129), `an` (125), `Ġi` (122); rasio pada 0/10/20/50/100/120 merge = 1,0000/1,2915/1,5106/2,0401/2,8755/3,2504; jenuh pada 224 merge (vocabulary 480) dengan 1.827 token = 1 token per kata.
6. Bahasa Mini 30 merge: `budi membaca buku .` → `[65, 84, 67, 72, 274, 64, 66, 64, 279, 74, 84, 256]` (`b u d i Ġmemb a c a Ġbu k u Ġ.`).

**Kasus tepi.** Teks kosong atau tanpa pasangan berulang → tombol nonaktif, pesan "tidak ada pasangan tersisa". Tidak ada pasangan dengan count ≥ 1 → berhenti seperti `tokenizers`. Teks tempelan besar: hitung ulang pasangan atas kamus kata (bukan teks penuh) agar 300 merge < 1 detik. Mode non-byte-level (`byteLevel: false`) tidak diuji silang dengan library; bila dibuat, beri label "mode karakter, tanpa vektor uji library".

### 7.3 `lab-tokenizer-explorer` — Tokenizer Explorer (2D, aset nyata)

**Tujuan.** Melihat teks dipecah tokenizer nyata: GPT-2 (2019) vs o200k_base (GPT-4o sampai GPT-5). *Yang harus disadari:* tokenizer berbeda memberi jumlah token, batas token, dan ID berbeda untuk teks yang sama.

**Data (aset).** `tok-gpt2` = r50k_base (50.256 token reguler + `<|endoftext|>` 50256); `tok-modern` = o200k_base (199.998 reguler; special 199999, 200018). Format: `uint8` panjang × n lalu byte token urut peringkat, gzip level 9, base64 di skrip aset yang mengisi `VAI.assets['tok-gpt2']`/`['tok-modern']` beserta `pat` (sumber regex), `special`, `nVocab`. Ukuran: r50k 201.541 byte gzip / 268.724 byte base64; o200k 993.632 / 1.324.844 byte. Lisensi dan atribusi:
- `tok-gpt2`: "Vocabulary GPT-2 (OpenAI, 2019), dari openai-community/gpt2, lisensi MIT; identik dengan tiktoken r50k_base." (`vocab.json` = r50k_base: 0 selisih).
- `tok-modern`: "Vocabulary o200k (OpenAI), dari tokenizer.json openai/gpt-oss-20b, lisensi Apache-2.0; identik dengan tiktoken o200k_base." (0 selisih pada 199.998 token). Sertakan berkas LICENSE Apache-2.0 di `NOTICE.md`.

**Algoritma.** Persis §4.6 (regex → UTF-8 → BPE peringkat). Dekompresi: `DecompressionStream('gzip')` (asinkron; tampilkan "memuat tokenizer…" ±0,4 s untuk o200k). Special token di teks pengguna diperlakukan sebagai teks biasa (setara `encode_ordinary`), dengan label.

**Kontrol.** Kotak teks; pilih tokenizer; mode banding dua kolom; sakelar "ID", "byte hex", "spasi terlihat (·, ↵)"; kolom harga "USD per 1 juta token" (bisa diedit, label "harga contoh; harga nyata di M45").

**Visual.** `Plot.tokens`: chip berwarna bergantian per token; tooltip ID + byte hex + teks; chip berisi potongan UTF-8 tak lengkap ditampilkan sebagai `⟨F0 9F 98⟩` dengan warna peringatan. Penghitung: karakter, byte, token, byte/token, perkiraan biaya.

**Vektor uji** (`encode_ordinary`):
1. `Selamat pagi, Indonesia!` → r50k `[48767, 321, 265, 279, 18013, 11, 16256, 0]` (8); o200k `[28059, 16873, 154622, 11, 24664, 0]` (6).
2. `Saya sedang belajar tokenisasi.` → r50k 11 token `[50, 11729, 10081, 648, 894, 1228, 283, 11241, 271, 17053, 13]`; o200k 6 token `[170962, 78814, 111731, 6602, 123080, 13]`.
3. `The quick brown fox jumps over the lazy dog.` → r50k `[464, 2068, 7586, 21831, 18045, 625, 262, 16931, 3290, 13]`; o200k `[976, 4853, 19705, 68347, 65613, 1072, 290, 29082, 6446, 13]` (10 vs 10).
4. `Harga: Rp150.000 (2026)` → r50k 13 token `[39, 853, 64, 25, 371, 79, 8628, 13, 830, 357, 1238, 2075, 8]`; o200k 10 token `[147664, 25, 76668, 5215, 13, 1302, 350, 1323, 21, 8]`.
5. `ꦲꦤꦕꦫꦏ` → kedua tokenizer `[166, 99, 110, 166, 99, 97, 166, 99, 243, 166, 99, 104, 166, 99, 237]` (15 token = 15 byte; tidak ada merge).
6. `🙂👍🏽` → r50k `[8582, 25081, 41840, 235, 8582, 237, 121]`; o200k `[37459, 82514, 52622, 121]`.
Vektor tambahan untuk uji paritas penuh: `.work/scratch/riset-M06/out/js/vectors.json` (1.513 baris, harapan ID kedua tokenizer).

**Kasus tepi.** Teks kosong; teks > 20.000 karakter (debounce 300 ms, encode per potongan); U+0085 dan U+FEFF (sudah diuji cocok); browser tanpa `DecompressionStream` → pesan "browser terlalu lama", lab lain tetap jalan; aset belum ada → status `aset-belum-ada`.

### 7.4 `lab-granularitas` — Karakter vs Kata vs Subword (2D)

**Tujuan.** Membandingkan tiga granularitas pada teks yang sama. *Yang harus disadari:* vocabulary kecil ↔ deret panjang; kata menghasilkan OOV; BPE berada di tengah dan tidak pernah OOV.

**Data.** Aset `teks-uu28-2014` (pemilik M03; usulan: tambahkan M06 sebagai pemakai, §15). Latih = 90% code point pertama (`Array.from(teks).slice(0, floor(0.9·n))`), uji = sisanya. Teks ini 109.916 code point, 110.164 byte.

**Algoritma.** Karakter = `Array.from` (tanpa lowercase). Kata = `teks.toLowerCase().match(/[\p{L}\p{N}]+|[^\s\p{L}\p{N}]/gu)`; vocab = himpunan kata latih; OOV = kata uji di luar vocab. BPE-k = `TXT.bpe.train(latih, {merges: k, byteLevel: true})`, lalu encode latih dan uji; vocab = 256 + merge yang benar-benar terjadi.

**Kontrol.** Slider k = 0–4.000 (langkah 50); pilihan teks (UU / Bahasa Mini / tempelan); sakelar skala log untuk sumbu panjang.

**Visual.** Tiga kolom ringkas (V, panjang uji, OOV%) + grafik "panjang teks uji vs ukuran vocabulary" dengan titik karakter, kata, dan kurva BPE-k; contoh 10 kata OOV dengan pemecahan BPE-nya.

**Vektor uji** (UU, latih 90%):
1. Karakter: V = 74; panjang latih 98.924, uji 10.992; OOV 0.
2. Kata: V = 1.598; panjang latih 16.856, uji 2.055; OOV 103 (5,012%); contoh OOV pertama: `pemilihan, kreasi, dimasukan, mengalihwujudkan, merubah`.
3. BPE k = 100: V 356; panjang latih 51.484, uji 6.032.
4. BPE k = 500: V 756; 29.900 / 3.447. k = 1.000: V 1.256; 23.441 / 2.956.
5. BPE jenuh: 3.913 merge (V 4.169); 16.821 / 2.340. Rasio byte/token latih 5,890 vs uji 4,739.

**Kasus tepi.** k melebihi jumlah merge mungkin → berhenti di titik jenuh dan tampilkan "jenuh pada N merge". Teks tempelan tanpa spasi (Thai/Mandarin) → kolom "kata" diberi catatan "pemisahan spasi tidak bermakna".

### 7.5 `lab-token-indonesia` — Biaya Token Bahasa Indonesia (2D, aset nyata)

**Tujuan.** Menunjukkan dengan data terukur bahwa jumlah token teks Indonesia ≠ teks Inggris setara, dan pengaruhnya pada biaya dan konteks. *Yang harus disadari:* pengali itu bergantung pada tokenizer; tokenizer baru jauh lebih adil daripada GPT-2.

**Data.** Aset `tabel-token-bahasa` = sidecar `tabel_token_bahasa` (token mentah per bahasa × tokenizer, jumlah kata dan karakter, tingkat `[UNK]` IndoBERT) + `morfologi_id` (26 kata, potongan dari 5 tokenizer). Atribusi: "Diukur pada NTREX-128 (Federmann dkk. 2022, CC BY-SA 4.0); angka hasil hitung riset M06, 24 Des 2026". Kalimat NTREX tidak ditampilkan (hanya angka), sehingga tidak perlu folder `sa/`.

**Algoritma.** premium = token[tok][lang] / token[tok]['eng']; token per kata = token / words_ws; biaya = (kata × token per kata) / 10⁶ × harga; isi konteks setara = jendela × token[eng] / token[lang].

**Kontrol.** Pilih metrik (premium / token per kata / token per karakter); centang tokenizer; kalkulator: jumlah kata Indonesia (default 1.000), harga per 1 juta token (default 1,00, label contoh), jendela konteks (default 1.000.000).

**Visual.** Batang berkelompok bahasa × tokenizer dengan Indonesia disorot; IndoBERT diberi arsir untuk bahasa ber-`[UNK]` tinggi; tabel morfologi berwarna (chip per token).

**Vektor uji.**
1. o200k: premium Indonesia = 65.935 / 51.860 = 1,27140; konteks 1.000.000 → setara 786.532 token Inggris (floor).
2. GPT-2: 106.189 / 52.128 = 2,03708 → 490.898. Qwen3.5: 58.613 / 52.831 = 1,10944 → 901.352. Gemma 4: 61.128 / 53.048 = 1,15231 → 867.818.
3. 1.000 kata Indonesia → token: GPT-2 2.644,2; cl100k 2.042,6; o200k 1.641,8; Qwen3.5 1.459,5; Gemma 4 1.522,1; DeepSeek-V4 1.798,9 (= 1.000 × token_ind / 40.159).
4. Morfologi ` mempertanggungjawabkan`: r50k 9 token (` mem|pert|ang|g|ung|j|aw|ab|kan`), o200k 5 (` mempert|anggung|jaw|ab|kan`), Qwen3.5 4 (`Ġmempert|anggung|jawab|kan`), Gemma 4 4 (`▁mempert|anggung|jawab|kan`), IndoBERT 2 (`mempert ##anggungjawabkan`).
5. Rata-rata token per kata berimbuhan (26 kata): r50k 4,38; o200k 2,81; Qwen3.5 1,92; Gemma 4 2,38; IndoBERT 1,35.

**Kasus tepi.** Bahasa tanpa spasi (Thai, Mandarin, Jepang): token per kata disembunyikan. Pengguna memilih IndoBERT untuk Hindi/Arab/Mandarin → tampilkan tingkat `[UNK]` di samping angka.

### 7.6 `lab-embedding-lookup-3d` — Dari ID ke Baris Embedding (3D)

**Tujuan.** Melihat matriks embedding sebagai bidang heatmap; token ID memilih satu baris; perkalian one-hot × W menghasilkan baris yang sama. *Yang harus disadari:* tabel embedding = fully connected layer tanpa bias dengan input one-hot.

**Data.** Mode A (sintetis, untuk vektor uji): \(V=6, d=4\), \(W_{ij} = \text{round}((i\cdot 4 + j)/10 - 1, 1)\). Mode B (aset nyata): `stories260k` (Fase 0B), `token_embedding_table` 512 × 64 float32 di byte 28 berkas `.bin` (urutan llama2.c), ID dari tokenizer 512 (`"Once upon a time"` → `[1, 403, 407, 261, 378]`, R01).

**Algoritma.** one-hot \(\mathbf{e}_t\) (panjang V) → animasi baris-demi-kolom \(\mathbf{e}_t^\top W\) (semua suku nol kecuali baris \(t\)) → hasil = `W[t]`. Hitung FLOP: lookup 0 perkalian vs matmul \(2Vd\) (Mode B: 65.536 per token).

**Kontrol.** Pilih mode; masukkan ID atau teks (Mode B memakai tokenizer 512); tombol "tunjukkan perkalian one-hot"; slider kecepatan animasi.

**Visual.** `V3.heatPlane` untuk W (warna divergen, nol putih), vektor one-hot sebagai pita tegak di kiri dengan satu sel menyala, baris terpilih terangkat keluar dari bidang menuju "residual stream" (panah ke M12). Label shape: (V) · (V×d) → (d).

**Vektor uji** (Mode A):
1. ID 3 → `[0.2, 0.3, 0.4, 0.5]`.
2. ID 0 → `[-1.0, -0.9, -0.8, -0.7]`.
3. Batch `[3, 0, 3]` → `[[0.2,0.3,0.4,0.5], [-1.0,-0.9,-0.8,-0.7], [0.2,0.3,0.4,0.5]]`; one-hot `[[0,0,0,1,0,0], [1,0,0,0,0,0], [0,0,0,1,0,0]]` × W memberi hasil identik.
4. ID 5 → `[1.0, 1.1, 1.2, 1.3]`.
5. Ukuran: GPT-2 50.257 × 768 = 38.597.376; Mode B 512 × 64 = 32.768.

**Kasus tepi.** ID ≥ V → pesan "ID di luar vocabulary" (PyTorch 2.16 CPU: `IndexError: index out of range in self`, dijalankan); ID PAD tetap punya baris (yang membedakan adalah mask, M10).

### 7.7 `lab-jebakan-token` — Jebakan Tokenisasi (2D, aset nyata)

**Tujuan.** Galeri kasus di mana tokenisasi menjelaskan kegagalan model. *Yang harus disadari:* model melihat ID, bukan huruf atau digit.

**Data.** Sidecar `jebakan_token` (token dan ID nyata dari r50k, cl100k, o200k, Qwen3.5, Gemma 4, DeepSeek-V4) + tokenisasi langsung dengan `tok-gpt2`/`tok-modern` untuk teks yang diedit pengguna.

**Kategori dan penjelasan singkat.** (1) Angka panjang: pemecahan digit berbeda per tokenizer. (2) Spasi di depan & kapital: `halo`/` halo`/`Halo`/` Halo` = ID berbeda. (3) Salah ketik: satu huruf mengubah deret token. (4) Hitung huruf: kata utuh = satu ID. (5) Spasi di akhir prompt: token spasi yatim. (6) Glitch token: token jarang dilatih (sudut pertahanan: deteksi dan penyaringan, Land & Bartolo 2024).

**Kontrol.** Tab kategori; pilih tokenizer; kolom "coba sendiri"; tombol "bandingkan semua tokenizer" (data praterhitung).

**Visual.** Kartu per contoh: chip token + ID per tokenizer, kalimat penjelasan, tautan ke bagian `s-dampak`.

**Vektor uji.**
1. `12345678` → r50k `123|45|678`; o200k `123|456|78`; DeepSeek-V4 `123|456|78`; Qwen3.5 dan Gemma 4 delapan digit tunggal.
2. `2026` → r50k `[1238, 2075]` (`20|26`); o200k `202|6`; Qwen3.5 `2|0|2|6`.
3. o200k ID: `halo` [141376], ` halo` [111421], `Halo` [193254], ` Halo` [99475], `HALO` [61281, 46]; r50k: `halo` [71, 7335], ` Halo` [18597].
4. o200k: ` pemerintah` 1 token; ` pemerinth` → ` pemer|inth`; ` pmerintah` → ` p|mer|intah`; ` pemerintahh` → ` pemerintah|h`.
5. ` strawberry` = 1 token di r50k, o200k, Qwen3.5, Gemma 4, DeepSeek-V4; ` mengerjakan` o200k ` meng|er|jakan`, Qwen3.5 1 token.
6. Glitch: ` SolidGoldMagikarp` r50k `[43453]`, cl100k `[22925, 26509, 34015, 1609, 8035]`, o200k `[35764, 30717, 20101, 507, 11784]`; ` petertodd` r50k `[37444]`; ` davidjl` r50k `[23282]`, cl100k `[99944]` (satu token), o200k `[134317, 42627]`.
7. Spasi akhir: `Ibu kota Indonesia adalah ` → o200k `I|bu| kota| Indonesia| adalah| ` (token terakhir spasi).

**Kasus tepi.** Pengguna memilih tokenizer yang tidak dibundel → hanya data praterhitung. Teks dengan special token → diperlakukan sebagai teks biasa, dengan label.

## 8. Spesifikasi gambar, diagram & storyboard video

Semua gambar digambar ulang sebagai SVG; warna mengikuti MEDIA-PLAN (teks/ID kuning, embedding cyan).

**G1 — Pipeline tokenisasi dari string sampai tensor ID.** Alur kiri ke kanan dengan enam kotak dan contoh nyata di bawah tiap kotak: `"Halo dunia!"` → **Normalizer** (NFC; contoh `é` NFD → NFC) → **Pre-tokenizer** (regex GPT-2: `Halo` · ` dunia` · `!`; byte → `Ġ`) → **Model BPE** (`H` `alo` `Ġdun` `ia` `!`) → **Post-processor** (tambah `<|bos|>`…`<|eos|>` bila ada template; GPT-2 tidak) → **ID** `[39, 7335, 12574, 544, 0]` → **Padding + mask** (tensor `(B, T)`; contoh batch dua baris dengan PAD 50256 dan mask 0/1). Panah balik bawah: **Decoder** ID → byte → string. Kotak kecil di ujung kanan: "Tabel embedding \(V\times d\) (M07)". Label "tidak ada bobot terlatih di kotak 1–5; hanya tabel hasil statistik". Sumber: diadaptasi dari docstring pipeline `tokenizers.Tokenizer`.

**G2 — Pohon merge BPE untuk satu kata berimbuhan.** Kata ` dimainkannya` dari korpus mini: baris daun 13 byte `Ġ d i m a i n k a n n y a`; simpul gabungan dengan label peringkat merge: `an` (#0) dari `a n`; `kan` (#1) dari `k an`; `in` (#3); `ny` (#4); `ain` (#6) dari `a in`; `di` (#7); `nya` (#9) dari `ny a`. Akar baris atas: `Ġ | di | m | ain | kan | nya` dengan ID `220, 263, 76, 262, 257, 265`. Warna: imbuhan (`di`, `kan`, `nya`) hijau, potongan bukan morfem (`ain`, `m`) abu-abu, dengan catatan "BPE ≠ morfologi". Sumber: dihitung riset M06.

**G3 — Spektrum karakter–subword–kata.** Sumbu horizontal dari "karakter" ke "kata"; tiga titik dengan angka UU: karakter (V 74, panjang uji 10.992, OOV 0%), BPE 1.000 merge (V 1.256, 2.956, 0%), kata (V 1.598, 2.055, OOV 5,0%). Di atas sumbu: panah "vocabulary membesar"; di bawah: panah "deret memendek". Kotak kompromi: karakter (tak pernah OOV, deret panjang, tiap token miskin makna), subword (kompromi, imbuhan sering jadi token), kata (deret pendek, OOV dan kosakata raksasa untuk bahasa berimbuhan). Sumber: dihitung riset M06.

**G4 — Perbandingan BPE, WordPiece, Unigram.** Tiga kolom dengan ikon arah (BPE dan WordPiece: panah bawah-ke-atas "gabung"; Unigram: panah atas-ke-bawah "pangkas"), kriteria (frekuensi; likelihood/PMI; penurunan likelihood EM), encoding (merge menurut peringkat; longest-match-first; Viterbi), penanda (`Ġ`, `##`, `▁`), satu contoh nyata tiap kolom: BPE GPT-2 ` membacakan` → ` mem|b|ac|ak|an`; WordPiece BERT "unaffordable" → `una ##ff ##ord ##able`; Unigram XLM-R "membacakan" → `▁membaca kan` (log p −20,72 vs −26,23 untuk `▁membaca ka n`). Sumber: diadaptasi dari Sennrich dkk. 2016, Schuster & Nakajima 2012, Kudo 2018.

**G5 — Special token dalam satu sekuens percakapan.** Satu pita token horizontal dengan dua baris batch: baris 1 = `<|bos|>`/BOS · token "Siapa presiden pertama?" · EOS; baris 2 lebih pendek dengan PAD di kiri (padding kiri) dan mask `0 0 0 1 1 …` di bawahnya. Kotak putus-putus berlabel "token chat (M22)" di sekitar contoh `<|start|>user<|message|>…<|end|>` (nama token dari o200k_harmony gpt-oss, hanya ilustrasi). Ikon perisai: "teks pengguna tidak boleh menyisipkan token kontrol". Sumber: susunan sendiri; nama token dari tiktoken 0.14.0.

**G6 — Tata letak byte UTF-8 untuk 1–4 byte.** Empat baris (1, 2, 3, 4 byte): kotak bit dengan bit penanda (`0`, `110`, `1110`, `11110`, `10`) berwarna dan bit payload `x` netral; contoh per baris: `A` U+0041 → `41`; `é` U+00E9 → `C3 A9` (bit 00011 101001 ditandai); `€` U+20AC → `E2 82 AC`; `😀` U+1F600 → `F0 9F 98 80`. Kolom kanan: rentang code point. Sumber: standar UTF-8 (RFC 3629), contoh dihitung.

**Video kandidat `v-bpe` — "BPE bekerja merge demi merge pada satu kalimat" (60–90 detik).** Data: korpus mini (§2.3) dan kata ` dimainkannya`. Semua angka nyata dari sidecar.

| Adegan | Durasi | Visual | Teks di layar |
|---|---|---|---|
| 1 | 0–8 s | Kalimat "cerita itu dibacakan." pecah menjadi chip byte | "Model tidak membaca huruf. Ia membaca token." |
| 2 | 8–20 s | Korpus mini 10 kalimat; chip byte, spasi menjadi `Ġ` | "Mulai dari 256 byte. Korpus: 236 byte = 236 token." |
| 3 | 20–35 s | Tabel pasangan; `a+n` = 16 menyala, digabung menjadi `an` | "Gabung pasangan paling sering: a+n (16×)." |
| 4 | 35–50 s | Merge 2–6 cepat: `kan` (10), `Ġm` (10), `in`, `ny`, `Ġme`; tooltip seri `k+an` vs `Ġ+m` | "Seri? Pasangan dengan ID terkecil menang." |
| 5 | 50–62 s | Merge 7–10: `ain`, `di`, `it`, `nya`; grafik rasio 1,00 → 1,475 | "10 merge: 236 → 160 token." |
| 6 | 62–78 s | Kata baru ` dimainkannya` dibangun naik seperti pohon G2 | "Kata baru: Ġ · di · m · ain · kan · nya" |
| 7 | 78–90 s | Kontras: GPT-2 vs o200k untuk "Selamat pagi, Indonesia!" (8 vs 6 token) | "Tokenizer nyata = 50 ribu sampai 260 ribu merge." |

## 9. Kesalahan umum, miskonsepsi & tips debugging

### 9.1 Lima miskonsepsi wajib

1. **"Satu token sama dengan satu kata."** Bukti: teks Inggris NTREX 1,23–1,26 token per kata pada tokenizer modern; teks Indonesia 1,46 (Qwen3.5) sampai 2,64 (GPT-2). ` mempertanggungjawabkan` = 9 token GPT-2, 5 token o200k. Sebaliknya ` Indonesia` atau ` strawberry` = 1 token. Token bisa lebih kecil dari huruf (potongan byte emoji) atau melintasi kata (SuperBPE).
2. **"Tokenizer dilatih bersama model."** Tokenizer dilatih lebih dulu dengan algoritma statistik (BPE/Unigram), lalu dibekukan; model belajar embedding untuk ID yang sudah tetap. Bukti tak langsung: glitch token " SolidGoldMagikarp" ada di vocabulary GPT-2 tetapi model hampir tidak pernah melihatnya saat training, yang hanya mungkin bila tokenizer dibuat terpisah dari data model (Land & Bartolo 2024: "the disconnect between tokenizer creation and model training"). Mengganti tokenizer berarti model baru (contoh: Anthropic mengganti tokenizer pada Opus 4.7).
3. **"Semua model memakai tokenizer yang sama."** ID kata yang sama berbeda total: ` Indonesia` = 16256 (r50k), 24922 (cl100k), 24664 (o200k). Vocabulary berkisar 30.522 (BERT) sampai 262.144 (Gemma 4). Bahkan di satu vendor: GPT-2 → cl100k → o200k → o200k_harmony.
4. **"Jumlah token teks Indonesia sama dengan teks Inggris setara."** Terukur: 2,04× (GPT-2), 1,57× (cl100k), 1,27× (o200k), 1,11× (Qwen3.5), 1,15× (Gemma 4), 1,38× (DeepSeek-V4). Pengecualian palsu: IndoBERT 0,75× karena tokenizernya khusus Indonesia; XLM-R 0,96×.
5. **"Tokenisasi hanya urusan pra-proses dan tidak memengaruhi kemampuan."** Tokenisasi menentukan biaya, panjang konteks efektif, kemampuan aritmetika (pemecahan digit), ejaan dan hitung huruf, ketahanan terhadap salah ketik, dan keadilan antarbahasa. Tao dkk. (2024) menunjukkan ukuran vocabulary ikut menentukan performa pada compute tetap (32K → 43K: ARC-Challenge 29,1 → 32,0).

### 9.2 Kesalahan praktis dan cara mendiagnosis

| Gejala | Penyebab | Cek / perbaikan |
|---|---|---|
| Keluaran model kacau total | tokenizer tidak cocok dengan model | muat tokenizer dari repo yang sama dengan bobot; bandingkan `len(tok)` dengan `vocab_size` config |
| Semua kata menjadi `[UNK]` | transformers v5 offline membuat tokenizer kosong bila berkas tokenizer tidak ada di cache | `assert len(tok) > 1000`; unduh `tokenizer.json`/`vocab.txt` dulu |
| `ValueError: Asking to pad but the tokenizer does not have a padding token` | GPT-2 tidak punya PAD | `tok.pad_token = tok.eos_token`, dan pastikan label PAD diabaikan saat training (M13) |
| Lanjutan generasi aneh pada batch | padding kanan pada decoder-only | `padding_side="left"` untuk generasi |
| `'�'` saat streaming | men-decode token yang berisi potongan byte UTF-8 | kumpulkan byte (`decode_single_token_bytes`) sampai karakter lengkap |
| `ValueError: Encountered text corresponding to disallowed special token` | teks pengguna memuat `<|endoftext|>` | jangan sekadar `allowed_special="all"`; putuskan kebijakan (tolak/escape) |
| Hitungan token Claude/GPT-6 meleset | memakai tiktoken untuk model lain | pakai endpoint penghitung token vendor; `encoding_for_model` GPT-6 → `KeyError` |
| Jumlah token berbeda untuk teks yang tampak sama | NFC vs NFD (mis. teks dari nama berkas macOS) | `unicodedata.normalize("NFC", s)` sebelum tokenisasi, sesuai tokenizer |
| SentencePiece gagal `[!sentences_.empty()]` | baris > `max_sentence_length` (4192 byte) dilewati | pecah per kalimat, `sentence_iterator`, atau naikkan batas |
| Kode training tokenizer patah setelah upgrade | tokenizers 1.0.0 tanpa `trainers`, `Tokenizer.encode` hilang | pin `tokenizers==0.23.3` |
| `AttributeError: … encode_plus` | transformers v5 | ganti dengan `tok(...)` |
| Hasil BPE sendiri ≠ library pada seri | aturan seri berbeda (minbpe vs tokenizers) | pakai (count, −ID kiri, −ID kanan) seperti §2.3 |
| Token pertama teks berbeda dari tengah kalimat | `ByteLevel(add_prefix_space=True)` default atau dummy prefix SentencePiece | samakan konfigurasi dengan `tokenizer.json` resmi |
| `UnicodeEncodeError` saat mencetak token di konsol Windows | konsol cp1252 | `PYTHONIOENCODING=utf-8` (FACTS) |
| Perplexity dua model tidak bisa dibandingkan | tokenizer berbeda | ubah ke bits per byte pada teks yang sama (R03) |
| `IndexError: index out of range in self` di `nn.Embedding` | ID ≥ V (mis. token tambahan tanpa memperbesar tabel) | perbesar tabel embedding setelah `add_tokens` |

## 10. Bank soal kuis

1. Berapa byte UTF-8 untuk karakter "€" (U+20AC)?
   - A) 1 · B) 2 · C) 3 · D) 4
   - Jawaban: indeks 2 (C). U+20AC ada di rentang U+0800–U+FFFF sehingga memakai pola 3 byte: `E2 82 AC`.
2. Tokenizer byte-level dengan 50.000 merge dan satu special token punya vocabulary sebesar?
   - A) 50.000 · B) 50.256 · C) 50.257 · D) 50.304
   - Jawaban: indeks 2 (C). |V| = 256 byte dasar + 50.000 merge + 1 special = 50.257, persis GPT-2. (50.304 adalah contoh ukuran yang dibulatkan ke kelipatan 128.)
3. Pada korpus mini, merge kedua adalah `k`+`an`, padahal `Ġ`+`m` juga muncul 10 kali. Mengapa `tokenizers` memilih `k`+`an`?
   - A) muncul lebih dulu di teks · B) ID `k` (74) lebih kecil dari ID `Ġ` (220) · C) dipilih acak · D) tokennya lebih panjang
   - Jawaban: indeks 1 (B). Seri dipecah dengan pasangan (ID kiri, ID kanan) terkecil; urutan kemunculan dipakai minbpe, bukan `tokenizers`.
4. Korpus 236 byte (236 token awal). Merge pertama `a`+`n` muncul 16 kali tanpa tumpang-tindih. Berapa token tersisa?
   - A) 220 · B) 218 · C) 236 · D) 204
   - Jawaban: indeks 0 (A). Setiap kemunculan menggabung dua token menjadi satu, jadi berkurang 16: 236 − 16 = 220.
5. Dengan o200k_base, teks Indonesia butuh 1,27 kali token teks Inggris setara. Jendela konteks 1.000.000 token memuat isi setara berapa token Inggris?
   - A) 1.270.000 · B) sekitar 787.000 · C) 1.000.000 · D) sekitar 500.000
   - Jawaban: indeks 1 (B). Isi efektif = 1.000.000 / 1,27 ≈ 787 ribu (dari hitungan mentah 786.532).
6. Tabel embedding Qwen3-0.6B punya V = 151.936 dan d = 1.024. Berapa parameternya?
   - A) 155.582.464 · B) 151.936 · C) 1.048.576 · D) 622.329.856
   - Jawaban: indeks 0 (A). V × d = 151.936 × 1.024 = 155.582.464, sekitar 26% dari 596.049.920 parameter unik model (embedding diikat dengan `lm_head`; angka safetensors HF 751.632.384 menghitung `lm_head` dua kali).
7. Model Unigram memberi log-peluang `▁membaca` = −12,26 dan `kan` = −8,46, sedangkan `ka` = −7,87 dan `n` = −6,09. Segmentasi mana yang dipilih Viterbi untuk "membacakan"?
   - A) `▁membaca ka n` · B) `▁membaca kan` · C) huruf per huruf · D) tidak bisa ditentukan
   - Jawaban: indeks 1 (B). Jumlah log-peluang −20,72 lebih besar daripada −26,23; segmentasi dengan potongan lebih sedikit biasanya menang.
8. BERT memecah "unaffordable" menjadi `una ##ff ##ord ##able`. Algoritma encoding apa yang menghasilkan ini?
   - A) Viterbi · B) longest-match-first dari kiri · C) merge menurut peringkat · D) BPE-dropout
   - Jawaban: indeks 1 (B). WordPiece mengambil prefiks terpanjang yang ada di vocabulary (`una`), lalu melanjutkan dengan potongan `##`.
9. Mengapa " SolidGoldMagikarp" bisa membuat GPT-2/GPT-3 berperilaku aneh?
   - A) terlalu banyak byte · B) token ada di vocabulary tetapi hampir tidak muncul di data training model · C) bukan UTF-8 sah · D) special token
   - Jawaban: indeks 1 (B). Tokenizer dibuat terpisah dari data model, sehingga embedding token itu nyaris tidak terlatih (glitch token).
10. Untuk generasi batch dengan model decoder-only, di sisi mana padding sebaiknya diletakkan?
    - A) kanan · B) kiri · C) tengah · D) tidak perlu, cukup tanpa mask
    - Jawaban: indeks 1 (B). Token berikutnya dihitung dari posisi terakhir, jadi posisi terakhir harus token asli; mask bernilai 0 untuk PAD.
11. "kafé" ditulis dalam NFC dan NFD. Pernyataan yang benar?
    - A) byte-nya sama · B) selalu menjadi token yang sama · C) bisa menjadi deret token berbeda kecuali tokenizer menormalisasi lebih dulu · D) NFD selalu lebih pendek
    - Jawaban: indeks 2 (C). o200k memberi 2 token (NFC) vs 3 token (NFD); Qwen3.5 memasang normalizer NFC sehingga keduanya sama.
12. GPT-2 memecah "12345678" menjadi `123|45|678`, sedangkan Qwen3.5 memecah per digit. Apa alasan utama tokenizer modern memecah angka secara teratur (per digit atau per tiga digit)?
    - A) memperkecil vocabulary · B) pemecahan yang konsisten memudahkan model mempelajari aritmetika posisi digit · C) supaya token lebih banyak · D) karena UTF-8
    - Jawaban: indeks 1 (B). Dengan pemecahan sembarang, digit yang sama jatuh di posisi token berbeda antarbilangan, sehingga pola aritmetika sulit dipelajari.

## 11. Latihan & rancangan kode pendamping

### 11.1 Latihan

1. **Ubah korpus, lihat merge berubah.** Jalankan `code/bpe_dari_nol.py --korpus mini --merges 10`, lalu tambahkan dua kalimat yang memuat `ber-` (mis. "adik bermain bola. kakak bersepeda."). Prediksi dulu merge mana yang akan muncul, lalu cocokkan dengan `tokenizers`. Target: pembaca menjelaskan mengapa `Ġber` muncul (atau tidak) dari tabel hitungan.
2. **Ukur premium teksmu sendiri.** Tulis 10 kalimat Indonesia dan terjemahan Inggrisnya (atau pakai bahasa daerah yang kamu kuasai), jalankan `code/bandingkan_tokenizer.py --paralel id.txt en.txt`. Bandingkan dengan tabel NTREX §5.1 dan jelaskan selisihnya (topik, panjang kata, nama diri).
3. **WordPiece longest-match-first dari nol.** Dengan `vocab.txt` IndoBERT, tulis encoder WordPiece 20 baris (prefiks terpanjang, `##`, `[UNK]` bila gagal) dan cocokkan dengan `tokenizers.models.WordPiece` pada 26 kata `morfologi_id`. Kasus uji: "bacaannya" → `bacaan ##nya`, "berlarian" → `berlari ##an`.

### 11.2 Berkas `code/` milik modul

**`code/bpe_dari_nol.py`** — BPE byte-level lengkap dari nol, dijalankan pada korpus mini dan dicocokkan dengan `tokenizers`.
- Antarmuka: `python code/bpe_dari_nol.py [--korpus mini|bahasa-mini|<berkas.txt>] [--merges 10] [--encode " dimainkannya"]`.
- Isi: `bytes_to_unicode`, regex GPT-2, `train()` dengan aturan seri HF (§4.1), `encode()` menurut peringkat, `decode()`, pencetak tabel hitungan pasangan per langkah, lalu blok `assert` yang melatih `tokenizers.BpeTrainer` (0.23.3) pada teks yang sama dan membandingkan daftar merge serta ID hasil encode.
- Tingkat verifikasi: `[dijalankan]` (bukan training neural; ≤ 2 detik).
- Keluaran yang diharapkan (korpus mini, 10 merge): baris `merge 1: a + n -> 'an' (16) …` sampai `merge 10: ny + a -> 'nya' (5)`, rasio akhir 1.4750, `encode ' dimainkannya' -> [220, 263, 76, 262, 257, 265]`, `cocok dengan tokenizers: True`. Bahasa Mini 120 merge juga harus `True`.
- Dependensi: `regex`, `tokenizers==0.23.3`. Berkas acuan: `.work/scratch/riset-M06/code/bpe_core.py`.

**`code/bandingkan_tokenizer.py`** — token per kata, per karakter, dan premium lintas bahasa dan tokenizer.
- Antarmuka: `python code/bandingkan_tokenizer.py [--ntrex <folder>] [--paralel a.txt b.txt …] [--tokenizer gpt2_r50k,cl100k,o200k,qwen3.5,gemma4,deepseek_v4,xlmr,indobert] [--csv keluar.csv]`.
- Isi: fungsi penghitung §4.5; unduh NTREX-128 saat dijalankan (tidak dibundel; CC BY-SA 4.0) dan tokenizer dari repo resmi ke `HF_HOME` dan `TIKTOKEN_CACHE_DIR`; cetak tabel premium, token/kata, token/karakter, dan tingkat `[UNK]`.
- Tingkat verifikasi: `[dijalankan]`; ±33 detik setelah unduhan (±60 MB tokenizer pada jalan pertama).
- Keluaran yang diharapkan: angka §5.1 (mis. baris `ind` o200k premium 1.271, token/kata 1.642).
- Jebakan yang ditangani: `HF_HUB_OFFLINE` + berkas hilang → cek `len(tok)`; Windows → `PYTHONIOENCODING=utf-8`.

### 11.3 Berkas `project/` milik modul: `project/llm_mini/tokenizer.py`

Tujuan: tokenizer BPE byte-level proyek `llm_mini` dengan `train`, `encode`, `decode`, `save`, `load`. Antarmuka (selaras FOUNDATION-SPEC §3.4 "Tokenizer.encode/decode"):

```python
class Tokenizer:
    """BPE byte-level gaya GPT-2. Training = hitungan pasangan (non-neural), boleh dijalankan."""
    pattern: str                       # default regex GPT-2 (atau o200k, dipilih saat train)
    merges: list[tuple[int, int]]      # pasangan ID urut peringkat; ID token baru = 256 + indeks
    special_tokens: dict[str, int]     # mis. {"<|endoftext|>": 256 + n_merges}
    def train(self, text: str, vocab_size: int, special_tokens: tuple[str, ...] = (), verbose: bool = False) -> None: ...
    def encode(self, text: str, allowed_special: str | set[str] = "none") -> list[int]: ...
    def decode(self, ids: list[int]) -> str: ...      # errors="replace" untuk potongan UTF-8
    def save(self, path: str) -> None: ...            # JSON: {"version": 1, "pattern", "merges", "special_tokens"}
    @classmethod
    def load(cls, path: str) -> "Tokenizer": ...
    @classmethod
    def from_gpt2(cls, vocab_json: str, merges_txt: str) -> "Tokenizer": ...   # opsional, untuk M13 memuat GPT-2
```

- Catatan ID: berbeda dari ID `tokenizers` (yang mengurutkan alfabet menurut code point karakter `bytes_to_unicode`), proyek boleh memakai ID = nilai byte (0–255) seperti minbpe; **aturan seri tetap** "count terbesar, lalu pasangan terkecil" agar merge identik dengan library. Tulis di docstring urutan ID mana yang dipakai, dan sediakan uji yang membandingkan **daftar merge dalam bentuk byte** dengan `tokenizers`.
- Tingkat verifikasi: `[dijalankan]` + smoke test `project/tests/test_tokenizer.py`: (1) korpus mini 10 merge → 10 merge yang sama dengan §2.3 (dalam bentuk byte); (2) encode→decode identitas untuk 200 string acak Unicode (seed tetap, `rng.py`) termasuk emoji dan aksara Jawa; (3) `save` lalu `load` → ID sama; (4) bila `from_gpt2` dibuat: ID sama dengan tiktoken r50k untuk 15 string §4.2.
- Dependensi: `regex` (untuk `\p{L}`; modul `re` bawaan tidak mendukung). Orchestrator perlu menambahkan `regex` ke `project/pyproject.toml`, karena FOUNDATION-SPEC menyebut inti hanya torch dan numpy.
- Dipakai berikutnya: M13 (`prepare_mini.py`, memuat GPT-2), M15 (statistik data).

## 12. Video YouTube terverifikasi

Semua lolos `node tools/yt-verify.mjs` pada 2026-12-24 (oEmbed 200, playability OK, embeddable). Transkrip tidak tersedia lewat alat (YouTube meminta PO token); kecocokan dinilai dari judul, deskripsi, dan chapter.

| ID | Judul persis | Kanal | Durasi | Tanggal | Bahasa | Bagian | Alasan cocok | Bukti |
|---|---|---|---|---|---|---|---|---|
| `zduSFxRajkE` | Let's build the GPT Tokenizer | Andrej Karpathy | 2:13:34 | 2024-02-20 | Inggris | `s-unicode`, `s-bpe`, `s-dampak` | membangun tokenizer GPT dari nol: Unicode, UTF-8, BPE, regex GPT-2/GPT-4, tiktoken, sentencepiece, keanehan tokenisasi | chapter "00:14:56 strings in Python, Unicode code points", "00:23:50 Byte Pair Encoding (BPE) algorithm walkthrough", "00:57:36 regex patterns to force splits across categories", "01:28:42 sentencepiece library intro", "01:51:41 revisiting and explaining the quirks of LLM tokenization" |
| `HEikzVL-lZU` | Byte Pair Encoding Tokenization | Hugging Face | 5:23 | 2021-11-15 | Inggris | `s-bpe` | ringkas: training BPE pada korpus dan cara menerapkannya | deskripsi "everything there is to know about the Byte Pair Encoding algorithm … How it's trained on a text corpus and how it's applied" (bagian kursus HF) |
| `qpv6ms_t_1A` | WordPiece Tokenization | Hugging Face | 3:50 | 2021-11-15 | Inggris | `s-wordpiece-unigram` | training dan encoding WordPiece | deskripsi "everything there is to know about the WordPiece algorithm" |
| `TGZfZVuF9Yc` | Unigram Tokenization | Hugging Face | 8:19 | 2021-11-15 | Inggris | `s-wordpiece-unigram` | Unigram LM: training dan tokenisasi | deskripsi "everything there is to know about the Unigram algorithm" |
| `SQ3fZ1sAqXI` | Stanford CS336 Language Modeling from Scratch \| Spring 2025 \| Lecture 1: Overview and Tokenization | Stanford Online | 1:18:59 | 2025-04-24 | Inggris | `s-granularitas`, `s-bpe` (pengayaan) | kuliah tingkat riset yang membahas tokenisasi | judul memuat "Tokenization"; deskripsi menautkan jadwal CS336 Spring 2025 |
| `WO2X3oZEJOA` | Glitch Tokens - Computerphile | Computerphile | 19:28 | 2023-03-07 | Inggris | `s-dampak` | glitch token (SolidGoldMagikarp) dijelaskan untuk pemula | deskripsi: Rob Miles tentang "glitch" tokens, menautkan pos Alignment Forum "solidgoldmagikarp-plus-prompt-generation" |

Opsional (sudah dipakai M00): `7xTGNNLPyMI` "Deep Dive into LLMs like ChatGPT" (Andrej Karpathy, 3:31:23, 2025-02-05), chapter "00:07:47 tokenization" dan "02:01:11 tokenization revisited: models struggle with spelling" untuk `s-dampak`.

## 13. Referensi

### Paper dan laporan
- Gage, P. (1994). "A New Algorithm for Data Compression." *The C Users Journal* 12(2). (Dirujuk Sennrich dkk.; naskah asli tidak dibuka.)
- Sennrich, R., Haddow, B., & Birch, A. (2016). "Neural Machine Translation of Rare Words with Subword Units." ACL 2016. arXiv 1508.07909, https://arxiv.org/abs/1508.07909 [dicek: abstrak + PDF v5, kutipan vocabulary = awal + merge]
- Schuster, M., & Nakajima, K. (2012). "Japanese and Korean Voice Search." ICASSP 2012. (Tidak dibuka; dirujuk lewat GNMT dan kursus HF.)
- Wu, Y., Schuster, M., Chen, Z., Le, Q. V., dkk. (2016). "Google's Neural Machine Translation System: Bridging the Gap between Human and Machine Translation." arXiv 1609.08144, https://arxiv.org/abs/1609.08144 [dicek: judul, penulis, tanggal]
- Kudo, T. (2018). "Subword Regularization: Improving Neural Network Translation Models with Multiple Subword Candidates." ACL 2018. arXiv 1804.10959, https://arxiv.org/abs/1804.10959 [dicek: judul, tanggal]
- Kudo, T., & Richardson, J. (2018). "SentencePiece: A simple and language independent subword tokenizer and detokenizer for Neural Text Processing." EMNLP 2018 demo. arXiv 1808.06226, https://arxiv.org/abs/1808.06226 [dicek]
- Radford, A., Wu, J., Child, R., Luan, D., Amodei, D., & Sutskever, I. (2019). "Language Models are Unsupervised Multitask Learners." OpenAI. https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf [dicek: §2.2 Input Representation]
- Petrov, A., La Malfa, E., Torr, P. H. S., & Bibi, A. (2023). "Language Model Tokenizers Introduce Unfairness Between Languages." NeurIPS 2023. arXiv 2305.15425, https://arxiv.org/abs/2305.15425 [dicek: abstrak]
- Ahia, O., Kumar, S., Gonen, H., Kasai, J., Mortensen, D. R., Smith, N. A., & Tsvetkov, Y. (2023). "Do All Languages Cost the Same? Tokenization in the Era of Commercial Language Models." arXiv 2305.13707, https://arxiv.org/abs/2305.13707 [dicek: judul, penulis]
- Rumbelow, J., & Watkins, M. (2023). "SolidGoldMagikarp (plus, prompt generation)." AI Alignment Forum / LessWrong. https://www.alignmentforum.org/posts/aPeJE8bSo6rAFoLqg/solidgoldmagikarp-plus-prompt-generation [dicek: judul halaman]
- Land, S., & Bartolo, M. (2024). "Fishing for Magikarp: Automatically Detecting Under-trained Tokens in Large Language Models." arXiv 2405.05417, https://arxiv.org/abs/2405.05417 [dicek: abstrak]
- Tao, C., Liu, Q., Dou, L., Muennighoff, N., dkk. (2024). "Scaling Laws with Vocabulary: Larger Models Deserve Larger Vocabularies." arXiv 2407.13623, https://arxiv.org/abs/2407.13623 [dicek: abstrak]
- Llama Team, Meta (2024). "The Llama 3 Herd of Models." arXiv 2407.21783, https://arxiv.org/html/2407.21783 [dicek: bagian tokenizer]
- Pagnoni, A., dkk. (2024). "Byte Latent Transformer: Patches Scale Better Than Tokens." arXiv 2412.09871, https://arxiv.org/abs/2412.09871 [dicek: abstrak]
- Huang, H., Zhu, D., Wu, B., dkk. (2025). "Over-Tokenized Transformer: Vocabulary is Generally Worth Scaling." arXiv 2501.16975, https://arxiv.org/abs/2501.16975 [dicek: abstrak]
- Neitemeier, P., Deiseroth, B., Eichenberg, C., & Balles, L. (2025). "Hierarchical Autoregressive Transformers: Combining Byte- and Word-Level Processing for Robust, Adaptable Language Models." arXiv 2501.10322, https://arxiv.org/abs/2501.10322 [dicek: abstrak]
- Liu, A., Hayase, J., Hofmann, V., Oh, S., Smith, N. A., & Choi, Y. (2025). "SuperBPE: Space Travel for Language Models." arXiv 2503.13423, https://arxiv.org/abs/2503.13423 [dicek: abstrak]
- Hwang, S., Wang, B., & Gu, A. (2025). "Dynamic Chunking for End-to-End Hierarchical Sequence Modeling." arXiv 2507.07955, https://arxiv.org/abs/2507.07955 [dicek: abstrak]
- Foroutan, N., Meister, C., Paul, D., Niklaus, J., Ahmadi, S., Bosselut, A., & Sennrich, R. (2025). "Parity-Aware Byte-Pair Encoding: Improving Cross-lingual Fairness in Tokenization." arXiv 2508.04796 (v3 2026-07-02), ACL 2026. https://arxiv.org/abs/2508.04796 [dicek: judul, penulis, tanggal]
- Minixhofer, B., Murray, T., Limisiewicz, T., Korhonen, A., dkk. (2025). "Bolmo: Byteifying the Next Generation of Language Models." arXiv 2512.15586, https://arxiv.org/abs/2512.15586 [dicek: abstrak]
- Cheng, X., Tian, R., Zeng, W., Dai, D., dkk. (DeepSeek-AI, 2026). "Conditional Memory via Scalable Lookup: A New Axis of Sparsity for Large Language Models" (Engram). arXiv 2601.07372 (v1 2026-01-12), https://arxiv.org/abs/2601.07372 ([dicek] verifikator: judul, penulis, tanggal, abstrak via API arXiv; repo https://github.com/deepseek-ai/Engram [dicek: HTTP 200])
- Aleph Alpha (2026). "A Family of LLMs Liberated from Static Vocabularies." arXiv 2603.15953, https://arxiv.org/abs/2603.15953 [dicek: abstrak]
- Federmann, C., Kocmi, T., & Xin, Y. (2022). "NTREX-128 – News Test References for MT Evaluation of 128 Languages." SUMEval 2022, hlm. 21–24. https://github.com/MicrosoftTranslator/NTREX [dicek: README, lisensi CC BY-SA 4.0]

**Cara membaca paper terpenting.**
- *Sennrich dkk. 2016* — baca bagian Byte Pair Encoding dan Algorithm 1 (±15 baris Python): itulah seluruh BPE. Perhatikan simbol akhir kata `</w>` (GPT-2 menggantinya dengan spasi di depan kata) dan kalimat "the only hyperparameter". Lewati detail NMT di §4–5 pada bacaan pertama.
- *Radford dkk. 2019 §2.2* — satu halaman yang menjelaskan mengapa byte-level (256 vs >130.000 simbol dasar) dan mengapa merge dilarang melintasi kategori karakter. Bandingkan langsung dengan regex di `tiktoken_ext/openai_public.py`.
- *Kudo 2018* — fokus pada bagian model unigram (EM, pemangkasan) dan rumus peluang segmentasi; lalu bagian subword regularization (sampling segmentasi). Cocokkan dengan parameter `seed_sentencepiece_size`, `shrinking_factor`, `enable_sampling`/`alpha` di sentencepiece.
- *Petrov dkk. 2023* — ambil definisi "premium" dan cara mengukurnya pada teks paralel; lab `lab-token-indonesia` memakai definisi ini.
- *Land & Bartolo 2024* — baca bagian indikator berbasis bobot model untuk memahami mengapa token yang kurang terlatih bisa dideteksi dari bobot dan analisis tokenizer, lalu dikonfirmasi dengan prompting.

### Dokumentasi dan repositori
- tiktoken (OpenAI), MIT: https://github.com/openai/tiktoken [dicek: HTTP 200; sumber terpasang `tiktoken_ext/openai_public.py` dibaca]
- Hugging Face tokenizers API: https://huggingface.co/docs/tokenizers/api/trainers [dicek: HTTP 200], https://huggingface.co/docs/tokenizers/api/pre-tokenizers [dicek: HTTP 200], https://huggingface.co/docs/tokenizers/api/tokenizer (timeout saat dicek)
- Catatan rilis tokenizers 1.0.0-rc.4/rc.5/rc.6 (GitHub API releases) dan README PyPI tokenizers 1.0.0: https://pypi.org/project/tokenizers/ [dicek: JSON PyPI]
- transformers tokenizer: https://huggingface.co/docs/transformers/main_classes/tokenizer [dicek: HTTP 200]
- sentencepiece: https://github.com/google/sentencepiece [dicek: HTTP 200]
- Kursus LLM Hugging Face bab 6 (tokenizer): https://huggingface.co/learn/llm-course/chapter6/6 [dicek: halaman WordPiece; rumus skor dibaca ulang verifikator 2026-12-24]
- minbpe (Karpathy), MIT, dibuat 2024-02-16: https://github.com/karpathy/minbpe [dicek: API GitHub]
- Tiktokenizer (playground tokenizer daring), MIT: https://tiktokenizer.vercel.app/ dan https://github.com/dqbd/tiktokenizer [dicek: HTTP 200, API GitHub]
- Parity-aware BPE: https://github.com/swiss-ai/parity-aware-bpe [dicek: HTTP 200]
- Anthropic token counting: https://platform.claude.com/docs/en/build-with-claude/token-counting [dicek]
- Python: https://docs.python.org/3/library/stdtypes.html#str.encode, https://docs.python.org/3/library/unicodedata.html [dicek: HTTP 200]
- Model dan tokenizer resmi (config/tokenizer dibaca): https://huggingface.co/openai-community/gpt2, https://huggingface.co/openai/gpt-oss-20b, https://huggingface.co/Qwen/Qwen3.5-0.8B, https://huggingface.co/google/gemma-4-E2B-it, https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash, https://huggingface.co/indobenchmark/indobert-base-p1, https://huggingface.co/FacebookAI/xlm-roberta-base [dicek]

## 14. Glosarium modul

Istilah milik M06 (`meta.terms`):
- **Token**: satuan diskret yang dilihat model; potongan teks (byte, karakter, subword, atau kata) yang dipetakan ke satu Token ID.
- **Tokenizer**: program yang mengubah teks menjadi deret Token ID (encode) dan sebaliknya (decode); dilatih terpisah dari model lalu dibekukan.
- **Vocabulary**: himpunan semua token yang dikenal tokenizer beserta ID-nya; ukurannya \(V\) menentukan jumlah baris tabel embedding.
- **Subword**: token yang lebih kecil dari kata tetapi bisa lebih besar dari karakter, mis. `kan`, `Ġme`, `##nya`.
- **BPE**: Byte Pair Encoding; training menggabung pasangan simbol bersebelahan yang paling sering secara berulang, encoding menerapkan merge menurut peringkat.
- **Byte-level BPE**: BPE yang simbol dasarnya 256 byte UTF-8 (GPT-2 dan turunannya), sehingga teks apa pun bisa di-encode tanpa token tak dikenal.
- **WordPiece**: algoritma subword BERT; encoding longest-match-first per kata dengan penanda lanjutan `##`.
- **Unigram tokenizer**: tokenizer berbasis model unigram (Kudo 2018); vocabulary dipangkas dengan EM, segmentasi dipilih dengan Viterbi dan bisa disampel.
- **SentencePiece**: library dan format tokenizer (Kudo & Richardson 2018) yang memproses teks mentah, menandai spasi dengan `▁`, dan bisa melatih Unigram atau BPE.
- **Pre-tokenization**: pemecahan teks menjadi potongan (biasanya dengan regex) sebelum BPE; merge tidak pernah melintasi batas potongan.
- **Normalisasi Unicode**: mengubah teks ke bentuk baku (NFC, NFD, NFKC, NFKD) agar urutan code point yang tampak sama menjadi identik.
- **UTF-8**: pengodean Unicode panjang-variabel 1–4 byte per code point; ASCII tetap 1 byte.
- **Code point**: nomor Unicode untuk satu simbol, ditulis U+XXXX (rentang U+0000–U+10FFFF).
- **Special token**: token dengan fungsi kontrol (awal/akhir, padding, pemisah, peran chat) yang tidak berasal dari teks biasa, mis. `<|endoftext|>`.
- **BOS/EOS**: special token penanda awal (beginning of sequence) dan akhir (end of sequence) sekuens.
- **Padding**: menambah token PAD agar semua sekuens dalam batch sama panjang; bisa di kiri atau kanan.
- **Padding mask**: vektor 1/0 (di library disebut `attention_mask`) yang menandai token asli (1) dan PAD (0) agar PAD diabaikan.
- **OOV**: out-of-vocabulary; kata atau simbol yang tidak ada di vocabulary dan biasanya menjadi `<UNK>`; byte-level BPE menghilangkan OOV.
- **Merge rule**: satu baris aturan BPE "gabungkan a dan b menjadi ab" dengan peringkat; daftar merge urut peringkat adalah isi utama tokenizer BPE.
- **Token ID**: bilangan bulat 0 … V−1 yang mewakili satu token; indeks baris di tabel embedding.
- **Glitch token**: token yang ada di vocabulary tetapi nyaris tidak muncul di data training model, sehingga embedding-nya tidak terlatih dan bisa memicu perilaku aneh (contoh: " SolidGoldMagikarp" di r50k).

Istilah tambahan (tidak dimiliki modul lain):
- **Grapheme**: satu karakter yang dilihat manusia; bisa terdiri atas beberapa code point (👍🏽, 🇮🇩).
- **Byte fallback**: memecah karakter yang tidak ada di vocabulary menjadi token byte `<0xNN>` (SentencePiece, Gemma).
- **Rasio kompresi**: byte (atau karakter) per token; naik seiring jumlah merge.
- **Premium tokenisasi**: rasio jumlah token teks bahasa X terhadap teks Inggris yang setara, dengan tokenizer yang sama.
- **Added token**: token yang ditambahkan di atas vocabulary model (umumnya special token) dan dikenali utuh di teks oleh `tokenizers`/transformers.
- **Truncation**: memotong sekuens yang melebihi `max_length`.
- **Viterbi**: pemrograman dinamis untuk mencari segmentasi dengan jumlah log-peluang terbesar pada tokenizer Unigram.

## 15. Catatan ketidakpastian & koreksi

### 15.1 Belum terverifikasi atau terbatas
- (Sudah terselesaikan) Rumus skor WordPiece versi kursus HF \( \text{freq}(ab)/(\text{freq}(a)\,\text{freq}(b)) \): verifikator membuka ulang halaman bab 6.6 pada 2026-12-24 dan membaca rumus "score = (freq_of_pair) / (freq_of_first_element × freq_of_second_element)" serta kalimat "Google never open-sourced …". Builder tetap menampilkannya sebagai "tebakan kursus HF", bukan algoritma Google.
- Klaim kecepatan tokenizers 1.0 ("hingga 50×", "99,99% ID sama") hanya dari liputan sekunder; blog resmi `huggingface.co/blog/tokenizers-v1-release` gagal dibuka. Fakta API 1.0.0 (tanpa `trainers`, wajib `compile()`) terverifikasi lewat introspeksi dan catatan rilis rc.
- Gage (1994) dan Schuster & Nakajima (2012) tidak dibuka langsung; data bibliografinya dari rujukan sekunder.
- Tanggal rilis Claude Opus 4.7 (2026-04-16) dari pramuka S1, tidak dicek ulang; fakta "±30% lebih banyak token" dari release notes (R01).
- Tahun model 2018–2023 di §5.2 berasal dari makalah/rilis yang umum diketahui, tidak semuanya dibuka ulang; `vocab_size` seluruhnya dibaca dari `config.json`.
- Status ACL 2026 untuk parity-aware BPE dari ringkasan hasil pencarian atas halaman ACL Anthology (halaman tidak dibuka). Angka "Gini turun hingga 89%" sudah terverifikasi dari abstrak arXiv 2508.04796v3 (2026-07-02).
- Isi `tiktoken.model` Qwen4 dan Kimi-K3 (regex, jumlah token) tidak diperiksa; hanya `vocab_size` config.
- ByteFlow (ICLR 2026) dan "Fast BLT" (Mei 2026) hanya muncul di hasil pencarian sekunder; tidak dicantumkan sebagai fakta.
- H-Net: bobot resmi tidak dicek; repo `AdaptiveChunking/*` (Des 2026) adalah pihak ketiga.
- Tingkat verifikasi bagian browser `TXT.tok` (DecompressionStream) belum diuji di halaman nyata; algoritmanya diuji di Node 24.

### 15.2 Koreksi terhadap spesifikasi, pramuka, dan FACTS
1. **Deliverable 9 / pramuka S3 §1:** S3 menulis `encode_plus` "deprecated → pakai tokenizer(...)". Di transformers 5.27.1, `encode_plus` dan `batch_encode_plus` **sudah tidak ada** (`hasattr` False), sejalan dengan FACTS. Tambahan baru: `AutoTokenizer.from_pretrained` offline bisa diam-diam mengembalikan tokenizer kosong (5 token).
2. **Deliverable 9 (pin versi):** pin `tokenizers==0.23.3` bukan sekadar kehati-hatian: 1.0.0 menghapus `tokenizers.trainers` dan `Tokenizer.encode`, sehingga kode BPE trainer M06 pasti patah. Usulan untuk `check_env.py` (sudah diusulkan R00): peringatan bila tokenizers ≥ 1.0.
3. **Deliverable 10 / pramuka S2 §1:** daftar S2 sebagian cocok dengan config resmi (GPT-2 50.257, Mistral 7B v0.3 32.768, SmolLM2 49.152, SmolLM3 128.256, DeepSeek V3/V4 129.280, Mistral-Nemo 131.072, Qwen3 151.936, GLM-5.4 154.880, Kimi 163.840, Phi-4-mini dan MiniMax-M3 200.064, gpt-oss 201.088, Mistral Large 4 204.800, Qwen3.5 248.320, Gemma 4 262.144). Tambahan: Qwen4-35B-A3B juga 248.320; Llama 3 = 128K dari makalah (config gated, tidak dibaca); `vocab_size` config bisa lebih besar dari jumlah token tokenizer (Qwen3.5: 248.070 token vs 248.320 baris).
4. **Spesifikasi "Aset nyata":** ukuran dan lisensi sudah diputuskan (§7.3): `tok-gpt2` = r50k (MIT, 0,27 MB base64-gzip), `tok-modern` = o200k dari `openai/gpt-oss-20b` (Apache-2.0, 1,32 MB). Konsekuensi teknis: o200k tanpa gzip 2,13 MB > batas 1,5 MB per aset, jadi `TXT.tok.load` perlu dekompresi gzip (`DecompressionStream`). Alternatif bila dekompresi ditolak: pakai cl100k (0,99 MB base64 mentah), tetapi lisensi berkas cl100k tidak jelas (hanya tersedia dari blob OpenAI), jadi **tidak direkomendasikan**.
5. **Aset tambahan:** `lab-granularitas` paling bermakna dengan teks Indonesia nyata; usulkan M06 ditambahkan sebagai pemakai aset `teks-uu28-2014` (pemilik M03) di `OWNERSHIP.md`, alih-alih aset baru.
6. **FOUNDATION-SPEC §3.4:** inti `llm_mini` "tanpa dependensi selain torch dan numpy" tidak cukup untuk `tokenizer.py` byte-level gaya GPT-2, karena regex `\p{L}` butuh paket `regex`. Usulan: tambahkan `regex` ke dependensi inti (sudah terpasang di venv sebagai dependensi tiktoken).
7. **Spesifikasi `lab-tokenizer-explorer`** menyebut "perkiraan biaya". Karena tokenizer GPT-6, Claude, dan Gemini tidak publik, perkiraan biaya hanya sah untuk model yang memakai tokenizer bundel (GPT-4o/GPT-5 menurut pemetaan tiktoken, gpt-oss). Usulan: kolom harga bebas dengan label "contoh", tanpa nama model tertutup.
8. **Tabel `lab-token-indonesia`:** IndoBERT tampak "lebih murah" untuk Thai/Hindi/Arab/Mandarin hanya karena `[UNK]` 47–95%; tampilkan tingkat `[UNK]` bersama angka.
9. **Aha 3, alasan akar "main" terbelah (27 Des 2026):** bukan karena `ain` lebih sering daripada `main`; keduanya muncul 5 kali. Sesudah `ain` terbentuk (merge ke-7), kemunculan `main` terpecah menjadi `m+ain` 3 kali dan `Ġm+ain` 2 kali karena `Ġ+m` sudah digabung di merge ke-3. Keduanya kalah dari `d+i`, `i+t`, `ny+a` (5 kali) sampai sepuluh merge habis. Dihitung dengan `TXT.bpe`; halaman M06 sudah dibetulkan.

### 15.3 Catatan teknis untuk builder (tidak masuk FACTS)
- Bahasa Mini dihitung dari salinan implementasi acuan R03 (`bahasa_mini_ref.py`, versi `v1-usulan-R03`), dicek: `corpus(20000, 1)` → 142.615 token terprediksi, sama dengan FOUNDATION-SPEC §4.
- Vektor paritas 1.513 baris untuk `TXT.tok`: `.work/scratch/riset-M06/out/js/vectors.json`; blob gzip acuan: `.work/scratch/riset-M06/out/js/{r50k_base,o200k_base}.bin.gz`.

### Log verifikasi (24 December 2026)

Verifikator independen, skrip di `.work/scratch/verifikasi-M06/check1.py` … `check3.py`. Lint sebelum perbaikan: `ok: true`, 0 error. Cakupan terhadap spesifikasi lengkap: 7 lab dengan algoritma dan ≥ 5 vektor uji, G1–G6 dan `v-bpe`, 14 kartu fungsi, 21 istilah, deliverable 1–10, empat hitungan wajib, lima miskonsepsi wajib.

| Klaim | Verdict | Sumber | Perubahan |
|---|---|---|---|
| Versi terpasang: Python 3.12.10, tiktoken 0.14.0, tokenizers 0.23.3, transformers 5.27.1, sentencepiece 0.2.3, torch 2.16.0+cpu, Unicode 15.0.0 | benar | introspeksi venv | — |
| Signature 14 fungsi `meta.fns` (termasuk `progress_format` di `BpeTrainer`, `tokenizer_kwargs` di `__call__`, `out_type=None`/`return_type` di `SentencePieceProcessor`; `Init`, `encode_plus`, `batch_encode_plus` tidak ada; signature `ParityBpeTrainer`) | benar | `inspect.signature` / `__text_signature__` | — |
| Jejak 10 merge korpus mini, ID ` dimainkannya` `[220, 263, 76, 262, 257, 265]`, vektor uji §7.2 no. 3–4; 236 byte, 37 pra-token, 21 kata unik, 62 pasangan unik, hitungan pasangan awal | benar | `BpeTrainer` 0.23.3 dijalankan ulang + hitung sendiri | — |
| 48 vektor tiktoken (kafé NFC/NFD, 🇮🇩, angka, spasi, kapital, salah ketik, ` strawberry`, glitch token, ` Indonesia` 16256/24922/24664, emoji, aksara Jawa, vektor §4.2/§7.3/§7.7) | benar (0 selisih) | tiktoken 0.14.0 | — |
| n_vocab r50k 50.257, cl100k 100.277, o200k 200.019, o200k_harmony 201.088, ID special; `encoding_for_model`: gpt-5/gpt-4.1 → o200k_base, gpt-oss → o200k_harmony, `gpt-6.3-astra` → `KeyError`; pesan `ValueError` special token | benar | introspeksi | — |
| `merges.txt` GPT-2: header `#version: 0.2`, 50.000 baris, pertama `Ġ t`, terakhir `Ġg azed` | benar | berkas cache HF | — |
| NTREX: kata, karakter, dan token r50k/cl100k/o200k/Qwen3.5/Gemma 4 untuk Inggris dan Indonesia (mis. o200k 51.860 vs 65.935; r50k 52.128 vs 106.189) | benar (sama persis) | hitung ulang dari berkas NTREX dan tokenizer resmi | — |
| Premium, isi konteks setara (786.532; 490.898; 901.352; 867.818), token per 1.000 kata (vektor uji §7.5 no. 1–3) | benar | Python | — |
| Teks UU: 109.916 code point, 110.164 byte, latih/uji 98.924/10.992, V karakter 74, V kata 1.598, OOV 103 (5,012%) | benar | Python | — |
| Ukuran aset: r50k gzip 201.541 / base64 268.724; o200k 993.632 / 1.324.844; o200k tanpa gzip 2,13 MB; cl100k mentah 0,99 MB; panjang token maksimum 128 | benar | gzip level 9 di Python | — |
| `vocab_size`, d, tie dari `config.json` (31 repo di §5.2 dan §2.8), kelipatan 128, \(2^{18}\) | benar | cache HF | — |
| Isi `tokenizer.json`: Qwen3.5 (NFC, 248.044 + 26 added), Gemma 4 E2B (Replace, 262.144 vocab, 514.639 merge, byte_fallback), DeepSeek-V4-Flash (128.000 + 1.283 → 129.280 ID unik), gpt-oss-20b (199.998 + 21); ukuran berkas | benar | cache HF | — |
| Qwen3-0.6B: embedding "20,70% dari 751.632.384 (tied)" | **salah** | config resmi (28 layer, d 1.024, FFN 3.072, 16/8 head, head_dim 128) → 596.049.920 parameter unik, cocok dengan model card (0,6B; 0,44B non-embedding). 751.632.384 adalah total safetensors HF yang menyimpan `lm_head` terpisah | dikoreksi menjadi 26,10% di §0, §2.8, soal 6, dan Fakta lintas modul |
| Gemma 4 31B-it: 31.273.088.876 parameter, tied, embedding 4,51%, bf16 ≈ 2,82 GB | benar | HF API safetensors + config | — |
| SmolLM2-135M 134.515.008 (21,05%); GPT-2 small 124.439.808 (31,02%) | benar | HF API + hitung dari config (angka safetensors GPT-2 137.022.720 memuat buffer `attn.bias`, bukan parameter) | — |
| IndoBERT base p1 "vocab 50.000" | **sebagian salah** | `vocab.txt` 30.521 baris, `len(tokenizer)` 30.521; 50.000 hanya `vocab_size` config | §2.4 dan §5.2 diberi keterangan; sidecar `vocab_model.ukuranTokenizerNyata.indobert_vocab_txt` |
| Qwen4-35B-A3B "mengirim `tiktoken.model` alih-alih `tokenizer.json`" | **sebagian salah** | HF API: repo juga memuat `tokenizer-compat/tokenizer.json`, `merges.txt`, `README-tokenizer.md` | §5.2 dan §6 dikoreksi |
| tiktoken "0.13 → 0.14.0" membawa `o200k_harmony` dan pemetaan gpt-5 | **atribusi versi salah** | PyPI (0.13.0 2026-05-15, 0.14.0 2026-08-17); CHANGELOG: dukungan GPT-5 sejak 0.11.0 (2025-08-08), identifier `gpt-5` di 0.12.0 | §6 dirumuskan ulang |
| minbpe: `max(stats, key=stats.get)` di "baris 39" `minbpe/basic.py` | **salah (nomor baris)** | raw GitHub: baris 35; repo dibuat 2024-02-16 (benar) | §6 dikoreksi |
| Tanggal PyPI tokenizers 0.23.1 (2026-04-27), 0.23.3 (2026-10-09), 1.0.0rc1 (2026-09-21), rc6 (2026-12-10), 1.0.0 (2026-12-15); `requires_python >=3.11` | benar | PyPI JSON | — |
| tokenizers 1.0.0: `Tokenizer` tanpa `encode`/`train_from_iterator`, wajib `compile()`, `tokenizers.trainers` tidak ada; rc.4 `compile()`; rc.5 tanpa numpy, Python ≥ 3.11, training "will be redesigned and come back after 1.0"; rc.6 `set_max_threads` dan format 2.0 (berkas 1.0 di-upgrade saat dimuat) | benar | introspeksi venv sekali-pakai + catatan rilis GitHub | — |
| transformers 5.0.0 rilis 2026-01-26; contoh padding kiri, `convert_ids_to_tokens`, truncation `max_length=4`, `GPT2TokenizerFast is GPT2Tokenizer` | benar | PyPI + dijalankan offline | — |
| Contoh WordPiece BERT, mBERT, IndoBERT; `halo dunia` → `[101, 17201, 24654, 2401, 102]` | benar | dijalankan | — |
| XLM-R Unigram: skor log p dan n-best "membacakan" (−20,7181 dst.) | benar | sentencepiece 0.2.3; `model_type` = UNIGRAM | §2.4 diberi keterangan `model_type` |
| Rumus skor WordPiece kursus HF dan kalimat "Google never open-sourced …" | benar (sebelumnya belum terverifikasi) | huggingface.co/learn/llm-course/chapter6/6 | §2.4, §13, §15.1 diperbarui |
| Tokenizer modern: angka per digit (Qwen3.5, Gemma 4) vs grup 3 digit (o200k, DeepSeek-V4); ` strawberry`, ` mengerjakan`, ` mempertanggungjawabkan`; kafé di Gemma 4 vs Qwen3.5 | benar | `tokenizer.json` resmi (cache) | — |
| 18 arXiv ID (judul, penulis, tanggal), termasuk 2508.04796 (v3 2026-07-02), 2512.15586 (2025-12-17), 2601.07372 (2026-01-12), 2603.15953 (2026-03-16) | benar | API arXiv | referensi Engram, HAT, dan Bolmo dilengkapi penulis |
| Angka abstrak: Tao (216K, 7×, 32K → 43K), Petrov (15×), SuperBPE (33%, 8B), BLT (8B, 4T byte), parity-aware BPE (Gini −89%), Aleph Alpha (70B; 7B dari nol ±4T kata), kutipan Land & Bartolo | benar | abstrak arXiv | §5.3 dan §15.1: angka 89% kini terverifikasi |
| Repo HF byte-level: BLT 1B/7B (2025-04-15, gated manual, lisensi other), Bolmo-1B/7B (2025-12-10/13, Apache-2.0), EvaByte (2025-01-08, Apache-2.0), TFree-HAT 8B (2025-04-25) dan 70B-sft (2025-07-31) | benar | HF API | — |
| Tanggal repo dan lisensi model 2025–2026 (gpt-oss-20b 2025-08-04 Apache-2.0, Qwen3.5, Gemma 4, DeepSeek-V4-Flash MIT, Kimi-K3, MiniMax-M3, Mistral-Large-4, GLM-5.4) | benar | HF API | — |
| Lisensi NTREX-128 CC BY-SA 4.0; `newstest2019-src.eng.txt` = sumber asli | benar | README GitHub | — |
| 7 video YouTube (ID, judul, kanal, durasi, tanggal) | benar | `tools/yt-verify.mjs` | — |
| Kutipan Anthropic "555k words / 2.5M Unicode characters" dan "±30% lebih banyak token" | tidak dicek ulang | konsisten dengan FACTS-RISET (verifikasi R00/R01) | — |
| Status ACL 2026 parity-aware BPE; tanggal Opus 4.7; klaim kecepatan tokenizers 1.0; angka Bahasa Mini dan kurva BPE UU | tidak dicek ulang | — | ACL, Opus 4.7, dan klaim kecepatan tetap di §15.1; angka Bahasa Mini dan kurva BPE UU berasal dari peneliti dan belum dihitung ulang verifikator |

### Fakta lintas modul
- tokenizers 1.0.0 (PyPI 2026-12-15) tidak punya modul `tokenizers.trainers` dan `Tokenizer` tidak punya `encode`/`train_from_iterator`; encode lewat `tokenizer.compile()` → `CompiledTokenizer`; kursus tetap pin 0.23.3 — introspeksi venv sekali-pakai + README PyPI + catatan rilis rc.4–rc.6, 2026-12-24 [mesin]
- transformers 5.27.1: dengan `HF_HUB_OFFLINE=1` dan berkas tokenizer belum terunduh, `AutoTokenizer.from_pretrained` mengembalikan tokenizer kosong (mBERT: 5 token, semua kata `[UNK]`) tanpa exception — dijalankan, 2026-12-24 [mesin]
- tiktoken 0.14.0: `encoding_for_model` memetakan gpt-5, gpt-4.1, gpt-4o, o1/o3/o4-mini → o200k_base dan gpt-oss- → o200k_harmony; nama GPT-6 (mis. `gpt-6.3-astra`) → KeyError — introspeksi, 2026-12-24 [mesin]
- n_vocab tiktoken: r50k_base 50.257, cl100k_base 100.277, o200k_base 200.019 (199.998 rank reguler), o200k_harmony 201.088 = `vocab_size` gpt-oss — tiktoken 0.14.0 + config.json, 2026-12-24 [mesin]
- `vocab.json` GPT-2 identik dengan r50k_base dan vocab `tokenizer.json` openai/gpt-oss-20b (Apache-2.0) identik dengan o200k_base (0 selisih) — dijalankan, 2026-12-24 [mesin]
- BpeTrainer tokenizers 0.23.3 memecah seri dengan pasangan (ID kiri, ID kanan) terkecil; ID dasar byte-level = 256 karakter bytes_to_unicode urut code point (Ġ = 220) — implementasi dari nol identik pada 6 korpus mini + Bahasa Mini + teks UU, 2026-12-24 [mesin]
- Premium token teks Indonesia vs Inggris (NTREX-128, 1.997 kalimat): r50k 2,037; cl100k 1,570; o200k 1,271; Qwen3.5 1,109; Gemma 4 1,152; DeepSeek-V4 1,376; XLM-R 0,962 — dijalankan, 2026-12-24 [mesin]
- Token per kata teks Indonesia NTREX: r50k 2,644; cl100k 2,043; o200k 1,642; Qwen3.5 1,460; Gemma 4 1,522; DeepSeek-V4 1,799 (Inggris 1,23–1,26) — dijalankan, 2026-12-24 [mesin]
- `vocab_size` config: Gemma 4 (E2B, 31B) 262.144; Qwen3.5-0.8B dan Qwen4-35B-A3B 248.320; Mistral-Large-4 204.800; MiniMax-M3 200.064; Kimi-K2/K3 163.840; GLM-5.4 154.880; Qwen3-8B 151.936; DeepSeek-V3/V4-Flash 129.280; SmolLM3 128.256; Mistral-Nemo 131.072 — huggingface.co config.json, 2026-12-24
- Tabel embedding sebagai porsi parameter: GPT-2 small 31,02%; SmolLM2-135M 21,05%; Qwen3-0.6B 26,10% (dari 596.049.920 parameter unik; total safetensors HF 751.632.384 menyimpan `lm_head` terpisah walau tied); Gemma 4 31B 4,51% (tied) — config.json + safetensors total, dikoreksi verifikator 2026-12-24
- Tokenizer Qwen3.5 memakai normalizer NFC dan memecah angka per digit; Gemma 4: BPE byte_fallback tanpa NFC, angka per digit; o200k dan DeepSeek-V4: grup 1–3 digit — tokenizer.json resmi + tiktoken, 2026-12-24 [mesin]
- sentencepiece 0.2.3 default: model_type UNIGRAM, character_coverage 0,9995, max_sentence_length 4192, byte_fallback 0, split_digits 0, unk/bos/eos/pad = 0/1/2/−1; baris > 4192 byte dilewati — log trainer, 2026-12-24 [mesin]
- Byte-level dengan bobot publik: BLT (`facebook/blt-1b`, `-7b`, 2025-04-15), Bolmo (`allenai/Bolmo-1B/7B`, Des 2025, Apache-2.0), TFree-HAT Aleph Alpha (sampai 70B, arXiv 2603.15953); tidak ada flagship terbuka yang tingkat byte — HF API + arXiv, 2026-12-24
- Llama 3: vocabulary 128K = 100K token tiktoken + 28K token non-Inggris; kompresi Inggris 3,17 → 3,94 karakter/token vs Llama 2 — arXiv 2407.21783, 2026-12-24
