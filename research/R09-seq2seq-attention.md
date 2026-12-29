# R09 — Seq2seq & Lahirnya Attention
> Riset swarm • Tanggal: 2026-12-24 • Modul: modules/m09-seq2seq-attention/ • Status: final

## 0. Ringkasan untuk builder

1. **Alur modul = satu cerita sebab-akibat.** Masalah (seq2seq memampatkan kalimat ke satu vektor) → bukti masalah (BLEU runtuh pada kalimat panjang) → tambalan (soft alignment Bahdanau, 1 Sep 2014) → variasi (Luong 2015) → generalisasi (query–key–value, regresi kernel) → cara membangkitkan (greedy, beam, normalisasi panjang) → cara menilai (BLEU) → penghapusan rekurensi (Transformer, 12 Jun 2017). Attention lahir **2 tahun 9 bulan** sebelum paper Transformer (tanggal submit arXiv v1 kedua paper). Semua angka di catatan ini dicek ke sumber primer atau dihitung ulang di mesin pembuat (torch 2.16.0+cpu, transformers 5.27.1, sacrebleu 2.6.0, Python 3.12.10).
2. **Aha 1 — bottleneck terlihat di data asli.** Koordinat vektor Gambar 2 Bahdanau dkk. (dibaca dari PDF arXiv v7, bukan ditebak dari piksel): RNNenc-30 punya BLEU 21,7 pada panjang 15, lalu 9,9 pada panjang 35 dan 3,3 pada panjang 50. RNNsearch-50 tetap datar: 26,3 → 26,5 → 26,2. Tabel 1 paper: RNNencdec-50 17,82; RNNsearch-50 26,75; RNNsearch-50⋆ 28,45; Moses 33,30 (semua kalimat). Nuansa wajib: Sutskever dkk. (2014) melaporkan LSTM mereka "did not suffer on very long sentences", tetapi model itu 4 layer × 1000 sel (keadaan 8.000 angka, 384 juta parameter) dan membalik kalimat sumber. Bottleneck adalah soal **kapasitas relatif terhadap panjang**, bukan hukum mutlak.
3. **Aha 2 — lab bottleneck memakai rekaman smoke test nyata** (38 detik per model, GRU H = 32, tugas menyalin): tanpa attention akurasi per token 1,00 sampai panjang 3, lalu 0,84 (panjang 6), 0,67 (8), 0,44 (12). Dengan attention 0,985 pada panjang 12. Mode kedua dihitung di browser tanpa training: "kapasitas satu vektor" d dimensi (pengikatan acak), misalnya d = 32 → akurasi 0,90 / 0,68 / 0,49 untuk T = 4 / 8 / 16.
4. **Persamaan Bahdanau persis** (Lampiran A paper): \(e_{ij} = v_a^\top \tanh(W_a s_{i-1} + U_a h_j)\), \(W_a\in\mathbb{R}^{n'\times n}\), \(U_a\in\mathbb{R}^{n'\times 2n}\), \(v_a\in\mathbb{R}^{n'}\), n = n′ = 1000. \(U_a h_j\) dihitung sekali karena tidak bergantung i. Query-nya state **sebelumnya** \(s_{i-1}\). Luong memakai state **sekarang** \(h_t\): jalur \(h_t \to a_t \to c_t \to \tilde h_t\).
5. **Hitungan tangan wajib** (tiga hidden state 2D): h = (1,0), (0,1), (1,1); s = (0,5; −1); W = I; U = diag(2, 1); v = (1, −1) → e = (1,7482; 0,4621; 0,9866), α = (0,5736; 0,1585; 0,2678), c = (0,8415; 0,4264). Modul PyTorch `AdditiveAttention` di §4 menghasilkan angka yang sama persis.
6. **Luong: dot vs general vs concat.** Pada vektor yang sama: dot → α = (0,6285; 0,1402; 0,2312), general → (0,7818; 0,0824; 0,1358). Concat dengan \(W_a = [W \mid U]\) **identik** dengan aditif: bentuk fungsinya sama, yang berbeda hanya state decoder yang dipakai. Temuan paper: dot terbaik untuk global, general untuk local; concat buruk di implementasi mereka; local-p (general) terbaik.
7. **Tiga cara pandang attention** dan kapan istilah query–key–value muncul pertama kali di kursus (`s-cara-pandang`). Regresi Nadaraya–Watson pada lima titik: σ = 0,1 → ŷ = 2,0 (lookup keras = tetangga terdekat); σ = 0,5 → 2,4362; σ = 100 → 3,0 (rata-rata biasa). Skor kuadrat \(-(q-k)^2/2\sigma^2\) = skor dot \(qk/\sigma^2\) + bias kunci; suku \(q^2\) hilang di softmax (selisih bobot terukur 5,6·10⁻¹⁶).
8. **Aha 3 — beam lebih lebar bisa lebih buruk.** Model mainan tiga langkah: greedy → "a </s>" (P = 0,18); beam 2 → "b a </s>" (0,216); beam 3 = pencarian menyeluruh → "</s>" (0,25), **keluaran kosong**. Normalisasi panjang GNMT \(lp = ((5+|Y|)/6)^\alpha\) memperbaikinya untuk α > 0,3485. Bukti nyata: Koehn & Knowles (2017) melihat kualitas turun melewati beam optimal (4 sampai ±30) karena terjemahan makin pendek; Stahlberg & Byrne (2019): untuk > 50% kalimat, skor terbaik global model jatuh pada terjemahan kosong.
9. **BLEU dari nol = sacreBLEU, digit per digit.** Delapan vektor uji dan korpus 20 kalimat cocok dengan `sacrebleu` 2.6.0 sampai 4 desimal. BLEU-2 contoh: p₁ = 7/8, p₂ = 5/7, BP = e^(1−9/8) = 0,8825 → 69,77. Default yang menjebak: `sentence_bleu` memakai `use_effective_order=True`, `corpus_bleu` `False`; tokenisasi `13a`; huruf besar-kecil dibedakan (Papineni 2002 justru melipat huruf).
10. **Aha 4 — BLEU tinggi ≠ benar.** Model publik menerjemahkan "Buku itu dibaca oleh Dewi." menjadi "It was read by a goddess." (nama dibaca sebagai kata benda) dan tetap mendapat BLEU 26,27 terhadap referensi saya. Terjemahan yang dapat diterima "My home is near school." hanya mendapat 20,55. "I don't like hot coffee." vs referensi "I do not like hot coffee." = 45,48.
11. **Aset nyata `marian-align`:** `Helsinki-NLP/opus-mt-id-en` (MarianMT, 6+6 layer, d_model 512, 8 head, vocab 54.796, **72.718.336 parameter**, berkas bobot ±291 MB). **Jebakan terbesar:** `pytorch_model.bin` di cabang `main` berformat pickle lama dan **gagal dimuat** dengan torch ≥ 2.6 (`UnpicklingError`, default `weights_only=True`). Solusi aman: `revision="refs/pr/2"` (PR terbuka SFconvertbot berisi `model.safetensors`, 291.121.808 byte). Wajib `attn_implementation="eager"` supaya `cross_attentions` terisi.
12. **Resep alignment terukur:** model ini dilatih "transformer-align" (guided alignment Marian). Kode Marian mengambil **head 0 layer decoder terakhir** untuk guided alignment. Terhadap 63 tautan emas buatan tangan: L6-head0 benar 90,5%, rata-rata 8 head L6 88,9%, L5 81,0%, L1–L3 hanya 18–24% **kecuali** baris digeser satu (97–98%). Layer bawah melihat sumber kata yang **baru saja** dihasilkan, layer atas sumber kata **berikutnya**. Pola "meleset satu posisi" seperti ini juga dilaporkan Koehn & Knowles (2017, Gambar 9).
13. **Lisensi bertentangan, tetapi sama-sama permisif:** kartu model HF menulis `apache-2.0`, sedangkan README OPUS-MT-train menyatakan model pra-latihnya CC-BY 4.0. NOTICE aset mencantumkan keduanya plus atribusi Tiedemann & Thottingal (2020).
14. **Kesalahan model adalah bahan ajar:** "Sari sedang membaca…" → "The sari is reading…", "Adik saya…" → "My sister…", "Dia menulis…" → "He wrote…". Peta attention L6-head0 tetap menautkan "goddess" ke "Dewi" (0,939): attention menunjukkan **dari mana informasi diambil**, bukan **apakah terjemahannya benar**.
15. **BLEU korpus 20 kalimat:** beam 6 = 51,40; greedy = 53,28. Pada sampel mungil ini beam lebih lebar justru lebih rendah (satu referensi buatan sendiri, jangan digeneralisasi).
16. **Lab paling bernilai:** `lab-alignment` (data nyata + pola di luar diagonal "stasiun kereta terdekat" → "nearest train station"), `lab-beam-search-3d` (keluaran kosong menang saat beam diperlebar), `lab-bleu` (sinonim dan salah makna).
17. **Jebakan lain:** massa attention ke `</s>` besar (rata-rata 0,33–0,50 per layer); konvensi baris (posisi decoder t memproduksi token t+1); `torch.bmm` hanya menerima tensor 3D (tanpa broadcasting) dan overload `out_dtype` tidak ada di CPU; indeks `torch.topk` untuk nilai kembar tidak stabil; jangan menyajikan rekaman bottleneck sebagai "batas kapasitas sejati".

## 1. Urutan pengajaran yang direkomendasikan

Urutan mengikuti outline spesifikasi. Kedelapan anchor wajib dipakai apa adanya. Total ±150 menit.

| # | Anchor | Isi | Gambar / lab / video | Menit |
|---|---|---|---|---|
| 0 | (pembuka) | Pertanyaan pemandu "masalah apa yang dipecahkan attention ketika pertama kali ditemukan?". Peta anatomi LLM dengan segmen `seg-mixer` disorot dan catatan "versi 2014: mixer = attention dari decoder RNN ke encoder RNN". Tautan balik ke M08 (RNN, GRU, teacher forcing). | video `v-attention-lahir` (90 detik) | 5 |
| 1 | `s-seq2seq` | Tugas sequence-to-sequence (terjemahan, ringkasan, tanya-jawab). Encoder–decoder Cho dkk. (Jun 2014) dan Sutskever dkk. (Sep 2014). \(p(y\mid x)=\prod_t p(y_t\mid y_{<t}, c)\). Training dengan teacher forcing (istilah milik M08, cukup ditaut), inferensi token demi token sampai `</s>`. Trik membalik kalimat sumber. | G1 | 15 |
| 2 | `s-bottleneck` | Satu vektor untuk seluruh kalimat. Data BLEU vs panjang (Bahdanau Gambar 2, Cho dkk. 2014b). Kapasitas: d angka harus memuat T kata. Nuansa Sutskever (model besar + pembalikan). | `lab-bottleneck` | 15 |
| 3 | `s-bahdanau` | Attention aditif: skor, softmax, context vector, shape tiap tensor. Hitungan tangan 3 state 2D. BiRNN sebagai pembuat anotasi. Peta attention sebagai matriks alignment (Gambar 3 paper, digambar ulang). | G2, G3, `lab-attention-aditif` (mode Bahdanau), `lab-alignment` | 25 |
| 4 | `s-luong` | Dot, general, concat (+ location). Global vs local (local-m, local-p, Gaussian σ = D/2). Input feeding. Perbedaan jalur \(s_{i-1}\) vs \(h_t\). Hasil Tabel 4 Luong. | `lab-attention-aditif` (mode Luong) | 15 |
| 5 | `s-cara-pandang` | Tiga cara pandang: soft alignment, kamus lunak yang bisa diturunkan (**pertama kali istilah query, key, value**), rata-rata berbobot (Nadaraya–Watson). Kamus keras vs lunak. Perdebatan "attention bukan penjelasan". | G4, `lab-kernel-attention` | 20 |
| 6 | `s-beam-search` | Greedy vs pencarian menyeluruh vs beam. Normalisasi panjang (GNMT). Contoh lebar 2 pada model mainan 3 langkah. Kutukan beam lebar. Exposure bias dan scheduled sampling (singkat). | G5, `lab-beam-search-3d` | 25 |
| 7 | `s-bleu` | Presisi n-gram terpotong, brevity penalty, rata-rata geometrik. BLEU-2 dengan tangan. sacreBLEU dan signature. Kelemahan: sinonim, makna, satu referensi, skor kalimat. | `lab-bleu` | 20 |
| 8 | `s-menuju-transformer` | Pointer network, Show-Attend-Tell, GNMT, attention tanpa RNN (decomposable attention, intra-attention), ConvS2S, lalu Transformer. Tabel apa yang dibuang dan apa yang dipertahankan. Jembatan ke M10. | G6, G7 | 10 |

Alasan urutan: `s-cara-pandang` diletakkan sesudah Luong karena query–key–value paling mudah dipahami setelah pembaca melihat tiga fungsi skor yang berbeda tetapi strukturnya sama (skor → softmax → jumlah berbobot). Beam search dan BLEU sesudah attention karena keduanya alat di sekitar model, bukan bagian model. Lab `lab-alignment` (data Transformer) sengaja ditaruh di `s-bahdanau` dengan label jujur "ini cross-attention Transformer 2019, bukan RNN 2014", karena pembaca perlu melihat matriks alignment nyata sedini mungkin. Penjelasan cross-attention Transformer sendiri milik M10.

## 2. Penjelasan konsep inti

### 2.1 Tugas sequence-to-sequence dan encoder–decoder (`s-seq2seq`)

**Intuisi.** Banyak tugas memetakan satu barisan ke barisan lain yang panjangnya berbeda: terjemahan ("Kucing hitam itu tidur di dapur." → "The black cat sleeps in the kitchen."), ringkasan, tanya-jawab, bahkan pengenalan suara. Model bahasa di M08 hanya memprediksi token berikutnya dari prefiks yang sama. Seq2seq menambah satu syarat: prediksi bergantung pada **seluruh kalimat sumber**.

**Definisi formal (Cho dkk. 2014a; Sutskever dkk. 2014; notasi Bahdanau dkk. §2).** Encoder RNN membaca \(x = (x_1,\dots,x_{T_x})\):
$$h_t = f(x_t, h_{t-1}), \qquad c = q(\{h_1,\dots,h_{T_x}\}).$$
Sutskever dkk. memakai LSTM sebagai \(f\) dan \(q(\{h_1,\dots,h_T\}) = h_T\) (state terakhir). Decoder RNN lain membangkitkan \(y = (y_1,\dots,y_{T_y})\):
$$p(y\mid x) = \prod_{t=1}^{T_y} p(y_t \mid y_1,\dots,y_{t-1}, c), \qquad p(y_t\mid\cdot) = g(y_{t-1}, s_t, c).$$
Vektor \(c\) adalah **satu-satunya jembatan** antara kalimat sumber dan decoder. Itulah bottleneck di `s-bottleneck`.

**Training.** Loss = jumlah cross-entropy tiap token target. Saat training, decoder diberi token target yang benar sebagai masukan langkah berikutnya (teacher forcing, istilah milik M08). Semua posisi bisa dihitung dalam satu pass bila decoder tidak bergantung pada keluarannya sendiri.

**Inferensi.** Decoder diberi `<s>`, memilih token, lalu memakai tokennya **sendiri** sebagai masukan berikutnya sampai `</s>` atau batas panjang. Cara memilih token (greedy, beam) dibahas di `s-beam-search`.

**Dua paper 2014 yang sering tertukar.**
- Cho dkk. (arXiv 1406.1078, 3 Jun 2014, EMNLP 2014): memperkenalkan "RNN Encoder–Decoder" dan unit tersembunyi baru yang kemudian disebut GRU. Paper ini **tidak** menerjemahkan kalimat utuh secara end-to-end; probabilitas frasa dari model dipakai sebagai fitur tambahan sistem terjemahan statistik.
- Sutskever, Vinyals & Le (arXiv 1409.3215, 10 Sep 2014): LSTM 4 layer, 1000 sel per layer, embedding 1000 dimensi, vocabulary masukan 160.000 dan keluaran 80.000, 384 juta parameter. Ensemble 5 LSTM dengan beam 12 mencapai BLEU 34,81 pada WMT'14 Inggris→Prancis (baseline frasa 33,30). Membalik urutan kata sumber menurunkan perplexity uji dari 5,8 ke 4,7. Beam 2 sudah memberi sebagian besar manfaat beam (Tabel 1: beam 1 = 33,00; beam 2 = 34,50; beam 12 = 34,81, semuanya ensemble 5).

**Mengapa membalik kalimat sumber membantu?** Tanpa attention, kata pertama target paling bergantung pada kata pertama sumber. Bila sumber dibalik, kata pertama sumber dibaca **terakhir**, sehingga jaraknya ke kata pertama target menjadi pendek ("minimal time lag" dalam istilah Sutskever). Rekaman lab di §7.1 memperlihatkan efek ini: tanpa attention, tugas membalik lebih mudah daripada menyalin (akurasi panjang 8: 0,82 vs 0,67).

**Contoh angka.** Kalimat "Kucing hitam itu tidur di dapur." punya 6 kata + titik. Encoder GRU dengan H = 32 menyimpan seluruh kalimat dalam 32 angka. Pada H = 1000 (Bahdanau), satu kalimat 50 kata harus muat dalam 1000 angka.

**Miskonsepsi.** "Encoder–decoder = Transformer." Tidak: encoder–decoder adalah pola umum (2014, RNN). Transformer asli (2017) juga encoder–decoder, tetapi tanpa rekurensi. LLM modern umumnya decoder saja (M13).

### 2.2 Satu vektor untuk seluruh kalimat (`s-bottleneck`)

**Intuisi.** Bayangkan merangkum novel dalam satu twit lalu meminta orang lain menulis ulang novel itu dari twit tersebut. Semakin panjang novelnya, semakin banyak yang hilang.

**Data primer.**
1. Cho dkk. (2014b, arXiv 1409.1259, SSST-8), abstrak: model encoder–decoder "performs relatively well on short sentences without unknown words, but its performance degrades rapidly as the length of the sentence and the number of unknown words increase."
2. Bahdanau dkk. (arXiv 1409.0473 v7), Gambar 2 dan Tabel 1. Tabel 1 (BLEU test WMT'14 Inggris→Prancis):

| Model | Semua kalimat | Tanpa kata tak dikenal |
|---|---|---|
| RNNencdec-30 | 13,93 | 24,19 |
| RNNsearch-30 | 21,50 | 31,44 |
| RNNencdec-50 | 17,82 | 26,71 |
| RNNsearch-50 | 26,75 | 34,16 |
| RNNsearch-50⋆ (dilatih lebih lama) | 28,45 | 36,15 |
| Moses (frasa) | 33,30 | 35,63 |

Angka "-30" dan "-50" = panjang maksimum kalimat training (30 atau 50 kata). Paper: "the performance of RNNencdec dramatically drops as the length of the sentences increases… RNNsearch-50, especially, shows no performance deterioration even with sentences of length 50 or more."

**Kurva BLEU terhadap panjang (diekstrak dari vektor Gambar 2).** Gambar 2 di PDF adalah grafik matplotlib berupa vektor. Koordinat polyline dibaca dengan `pypdf`, lalu dipetakan ke sumbu: x 63…453,6 pt = panjang 0…60 dan y 57,6…259,2 pt = BLEU 0…30. Hasilnya angka yang **digambar** paper, bukan perkiraan dari piksel, tetapi tetap bukan tabel resmi. Data lengkap 4 × 60 titik ada di sidecar `bahdanau_fig2`.

| Panjang | RNNenc-30 | RNNenc-50 | RNNsearch-30 | RNNsearch-50 |
|---|---|---|---|---|
| 5 | 19,47 | 18,59 | 21,38 | 20,79 |
| 10 | 21,37 | 21,07 | 25,23 | 24,65 |
| 15 | 21,73 | 22,42 | 26,45 | 26,26 |
| 20 | 20,67 | 22,47 | 26,99 | 26,94 |
| 30 | 14,31 | 19,04 | 23,35 | 27,48 |
| 40 | 6,49 | 13,89 | 15,44 | 26,78 |
| 50 | 3,27 | 8,96 | 9,66 | 26,18 |
| 59 | 1,57 | 6,47 | 7,63 | 26,42 |

Bacaan: puncak RNNenc ada di sekitar panjang 15–20, lalu runtuh. RNNsearch-30 juga turun setelah panjang ±25 (ia hanya dilatih pada kalimat ≤ 30 kata). Hanya RNNsearch-50 yang datar. Jadi attention menghapus bottleneck, tetapi **tidak** otomatis menggeneralisasi ke panjang yang tidak pernah dilihat saat training. Rekaman lab membalik (§7.1) memperlihatkan gejala yang sama.

**Hitungan kapasitas (aturan praktis, bukan teorema).** Vektor \(c\in\mathbb{R}^d\) harus membawa informasi T simbol dari V jenis, yaitu \(T\log_2 V\) bit bila simbolnya acak. Secara teori satu bilangan real presisi tak hingga bisa menyimpan apa saja. Dalam praktik, derau dan presisi terbatas membuat kapasitas efektif sebanding dengan d. Model kapasitas di lab (mode B) membuat hal ini terukur: \(c = \sum_t r_t\odot E[x_t]\), dibaca ulang dengan \(\arg\max_v E[v]\cdot(r_t\odot c)\). Sinyal untuk simbol yang benar bernilai 1, sedangkan derau dari T − 1 simbol lain kira-kira berdistribusi normal dengan varians \((T-1)/d\). Pada d = 32, simpangan derau \(\sqrt{(T-1)/d}\) = 0,31 / 0,47 / 0,68 untuk T = 4 / 8 / 16, dan akurasi Monte Carlo-nya 0,90 / 0,68 / 0,49 (tabel lengkap di §7.1). Kualitas merosot begitu derau mendekati besarnya sinyal.

**Nuansa wajib.** Sutskever dkk. §3.7: "We were surprised to discover that the LSTM did well on long sentences." Model mereka jauh lebih besar (4 layer, keadaan 8.000 angka) dan memakai pembalikan sumber. Pelajarannya: bottleneck adalah soal kapasitas relatif terhadap panjang dan kesulitan optimasi, bukan larangan mutlak.

**Miskonsepsi.** "Attention dibuat agar model lebih cepat." Tidak: attention RNN justru menambah biaya (skor dihitung \(T_x\times T_y\) kali, paper menyebutnya di Lampiran A.1.2). Tujuannya kualitas pada kalimat panjang.

### 2.3 Attention aditif Bahdanau (`s-bahdanau`)

**Intuisi.** Daripada memaksa encoder memampatkan semuanya, simpan **semua** hidden state encoder. Di setiap langkah, decoder bertanya "bagian mana dari kalimat sumber yang relevan untuk kata yang akan saya tulis?", lalu mengambil rata-rata berbobot. Paper menyebut bobot ini *soft alignment* dan menulis: "Intuitively, this implements a mechanism of attention in the decoder. The decoder decides parts of the source sentence to pay attention to."

**Persamaan persis (Bahdanau dkk. §3.1 dan Lampiran A.2.2).**
$$p(y_i\mid y_1,\dots,y_{i-1},x) = g(y_{i-1}, s_i, c_i), \qquad s_i = f(s_{i-1}, y_{i-1}, c_i)$$
$$c_i = \sum_{j=1}^{T_x}\alpha_{ij}h_j, \qquad \alpha_{ij} = \frac{\exp(e_{ij})}{\sum_{k=1}^{T_x}\exp(e_{ik})}, \qquad e_{ij} = a(s_{i-1}, h_j) = v_a^\top\tanh(W_a s_{i-1} + U_a h_j)$$

**Shape tiap tensor** (n = unit tersembunyi decoder dan tiap arah encoder; n′ = unit alignment model; paper: n = 1000, m = 620 embedding, l = 500 maxout, n′ = 1000):

| Simbol | Arti | Shape |
|---|---|---|
| \(\overrightarrow{h}_j, \overleftarrow{h}_j\) | state maju dan mundur BiRNN | \(\mathbb{R}^{n}\) masing-masing |
| \(h_j = [\overrightarrow{h}_j; \overleftarrow{h}_j]\) | anotasi kata ke-j | \(\mathbb{R}^{2n}\) |
| \(s_{i-1}\) | state decoder sebelum memancarkan \(y_i\) | \(\mathbb{R}^{n}\) |
| \(W_a\) | proyeksi query | \(\mathbb{R}^{n'\times n}\) |
| \(U_a\) | proyeksi anotasi | \(\mathbb{R}^{n'\times 2n}\) |
| \(v_a\) | vektor skor | \(\mathbb{R}^{n'}\) |
| \(e_{i\cdot}, \alpha_{i\cdot}\) | skor dan bobot untuk langkah i | \(\mathbb{R}^{T_x}\) |
| \(c_i\) | context vector | \(\mathbb{R}^{2n}\) |
| \(s_0 = \tanh(W_s\overleftarrow{h}_1)\) | state awal decoder | \(\mathbb{R}^{n}\), \(W_s\in\mathbb{R}^{n\times n}\) |

Dalam batch PyTorch: \(H\): (B, \(T_x\), 2n); \(U_aH\): (B, \(T_x\), n′) dihitung sekali; \(W_a s_{i-1}\): (B, n′) di-broadcast ke (B, 1, n′); \(e\): (B, \(T_x\)); \(c\) = `torch.bmm(alpha.unsqueeze(1), H)` → (B, 1, 2n).

Catatan akurasi: Lampiran A.1.2 menulis \(W_a\in\mathbb{R}^{n\times n}\), \(U_a\in\mathbb{R}^{n\times 2n}\), \(v_a\in\mathbb{R}^{n}\), sedangkan Lampiran A.2.2 memakai n′. Karena n = n′ = 1000 keduanya konsisten secara angka. Builder sebaiknya memakai bentuk n′ yang lebih umum. Paper juga menulis: "Since \(U_a h_j\) does not depend on i, we can pre-compute it in advance."

**Penafsiran probabilistik dari paper.** \(\alpha_{ij}\) = peluang bahwa \(y_i\) "aligned to, or translated from" \(x_j\). Maka \(c_i\) adalah **anotasi harapan** (expected annotation). Alignment tidak diperlakukan sebagai variabel laten. Karena lunak (soft), gradien mengalir ke alignment model sehingga semuanya dilatih bersama.

**Penurunan wajib: satu langkah dengan angka konkret.** Tiga anotasi encoder berdimensi 2 (n′ = 2):
\(h_1 = (1, 0)\) ("Kucing"), \(h_2 = (0, 1)\) ("hitam"), \(h_3 = (1, 1)\) ("itu"); \(s_{i-1} = (0{,}5;\ -1)\); \(W_a = I\); \(U_a = \mathrm{diag}(2, 1)\); \(v_a = (1, -1)\).
1. \(W_a s_{i-1} = (0{,}5;\ -1)\). Dihitung sekali per langkah.
2. \(U_a h_1 = (2, 0)\), \(U_a h_2 = (0, 1)\), \(U_a h_3 = (2, 1)\). Dihitung sekali per kalimat.
3. Jumlahkan: \(z_1 = (2{,}5;\ -1)\), \(z_2 = (0{,}5;\ 0)\), \(z_3 = (2{,}5;\ 0)\).
4. tanh: \(\tanh z_1 = (0{,}9866;\ -0{,}7616)\), \(\tanh z_2 = (0{,}4621;\ 0)\), \(\tanh z_3 = (0{,}9866;\ 0)\).
5. Skor \(e_j = v_a^\top\tanh z_j\): \(e = (1{,}7482;\ 0{,}4621;\ 0{,}9866)\).
6. Softmax: \(\exp(e) = (5{,}744;\ 1{,}587;\ 2{,}682)\), jumlah 10,013 → \(\alpha = (0{,}5736;\ 0{,}1585;\ 0{,}2678)\).
7. Context: \(c = 0{,}5736\,(1,0) + 0{,}1585\,(0,1) + 0{,}2678\,(1,1) = (0{,}8415;\ 0{,}4264)\).
`[dijalankan]` dengan numpy dan diulang dengan modul PyTorch §4.1: hasil identik.

**Peta attention sebagai matriks alignment.** Susun \(\alpha_{ij}\) untuk semua i (baris = kata target) dan j (kolom = kata sumber). Gambar 3 Bahdanau memperlihatkan pola hampir diagonal Inggris→Prancis, dengan pembalikan pada "European Economic Area" → "zone économique européenne". Pada data kita (`lab-alignment`), "stasiun kereta terdekat" → "nearest train station" adalah pembalikan tiga kata.

**Miskonsepsi.**
- "Bobot attention = alignment pasti." Koehn & Knowles (2017, §3.5): attention "does not functionally play the role of a word alignment", karena saat menerjemahkan kata kerja model bisa juga melihat subjek dan objek, dan anotasi BiRNN sudah membawa konteks seluruh kalimat.
- "Bahdanau menemukan attention dari nol." Bahdanau §6.1 sendiri menyebut pendahulu: Graves (2013) menyelaraskan simbol keluaran dan masukan untuk sintesis tulisan tangan dengan campuran kernel Gaussian (*soft window*) yang lokasinya hanya boleh maju. Bedanya, attention Bahdanau berbasis **isi** (skor dihitung dari kecocokan state) dan bisa melompat ke mana saja.

### 2.4 Varian Luong: dot, general, concat; global vs local (`s-luong`)

**Persamaan persis (Luong, Pham & Manning 2015, §3).** Dengan \(h_t\) = state decoder lapisan teratas **pada langkah t** dan \(\bar h_s\) = state encoder lapisan teratas:
$$\mathrm{score}(h_t, \bar h_s) = \begin{cases} h_t^\top \bar h_s & \textit{dot}\\ h_t^\top W_a \bar h_s & \textit{general}\\ v_a^\top\tanh\!\big(W_a[h_t;\bar h_s]\big) & \textit{concat}\end{cases}\qquad a_t = \mathrm{softmax}(W_a h_t)\ \ \textit{location}$$
$$a_t(s) = \frac{\exp(\mathrm{score}(h_t,\bar h_s))}{\sum_{s'}\exp(\mathrm{score}(h_t,\bar h_{s'}))},\qquad c_t = \sum_s a_t(s)\bar h_s,\qquad \tilde h_t = \tanh(W_c[c_t; h_t]),\qquad p(y_t\mid y_{<t},x) = \mathrm{softmax}(W_s\tilde h_t)$$

**Shape tiap tensor Luong** (diturunkan dari persamaan di atas; d = ukuran hidden state LSTM teratas, S = panjang kalimat sumber, |V| = ukuran vocabulary target):

| Simbol | Shape | Catatan |
|---|---|---|
| \(h_t\), \(\bar h_s\), \(c_t\), \(\tilde h_t\) | \(\mathbb{R}^{d}\) | skor dot mensyaratkan dimensi \(h_t\) = dimensi \(\bar h_s\) |
| \(W_a\) (general) | \(\mathbb{R}^{d\times d}\) | |
| \(W_a\) (concat), \(v_a\) | \(\mathbb{R}^{d'\times 2d}\), \(\mathbb{R}^{d'}\) | paper tidak menyebut d′ |
| \(a_t\) | \(\mathbb{R}^{S}\) (global) atau \(\mathbb{R}^{2D+1}\) (local) | |
| \(W_c\) | \(\mathbb{R}^{d\times 2d}\) | memetakan \([c_t; h_t]\) ke \(\tilde h_t\) |
| \(W_s\) | \(\mathbb{R}^{\lvert V\rvert\times d}\) | proyeksi ke logit |
| \(W_p\), \(v_p\) (local-p) | \(\mathbb{R}^{d_p\times d}\), \(\mathbb{R}^{d_p}\) | \(p_t\in[0, S]\); paper tidak menyebut \(d_p\) |

**Perbedaan dengan Bahdanau (ditulis Luong sendiri).** (1) Luong memakai state lapisan teratas encoder dan decoder bertumpuk, sedangkan Bahdanau memakai gabungan BiRNN dan decoder satu lapis. (2) Jalur Luong lebih sederhana: \(h_t \to a_t \to c_t \to \tilde h_t\). Bahdanau: \(h_{t-1}\to a_t\to c_t\to h_t\), lalu deep output + maxout. (3) Bahdanau hanya mencoba satu fungsi skor (concat). Luong menunjukkan alternatif lain lebih baik.

**Global vs local.** Global melihat semua kata sumber. Local melihat jendela \([p_t - D, p_t + D]\), sehingga \(a_t\in\mathbb{R}^{2D+1}\):
- local-m (monoton): \(p_t = t\);
- local-p (prediktif): \(p_t = S\cdot\mathrm{sigmoid}(v_p^\top\tanh(W_p h_t))\) dengan S = panjang kalimat sumber, lalu \(a_t(s) = \mathrm{align}(h_t,\bar h_s)\exp\!\big(-\frac{(s-p_t)^2}{2\sigma^2}\big)\) dengan \(\sigma = D/2\). Eksperimen memakai D = 10.

**Input feeding.** \(\tilde h_t\) digabung dengan embedding masukan langkah berikutnya, supaya decoder "ingat" keputusan alignment sebelumnya.

**Hasil (Tabel 4 Luong, WMT'14 Inggris→Jerman; perplexity | BLEU sebelum → sesudah penggantian unk).** global (location) 6,4 | 18,1 → 19,3; global (dot) 6,1 | 18,6 → 20,5; global (general) 6,1 | 17,3 → 19,1; local-m (dot) > 7,0 (gagal); local-m (general) 6,2 | 18,6 → 20,4; local-p (dot) 6,6 | 18,0 → 19,6; local-p (general) 5,9 | 19,0 → 20,9. Kesimpulan paper: "dot works well for the global attention and general is better for the local attention"; local-p terbaik; concat buruk di implementasi mereka (perplexity 6,7–7,1), kemungkinan karena bagian \(W_a\) untuk \(\bar h_s\) disederhanakan menjadi identitas. Abstrak: local attention memberi +5,0 BLEU di atas sistem tanpa attention; ensemble mencapai 25,9 BLEU pada WMT'15 Inggris→Jerman.

**Contoh angka (vektor sama dengan §2.3, q = (0,5; −1) diperlakukan sebagai \(h_t\)).**

| Skor | Parameter | Skor mentah | α | c |
|---|---|---|---|---|
| aditif Bahdanau | W = I, U = diag(2,1), v = (1,−1) | (1,7482; 0,4621; 0,9866) | (0,5736; 0,1585; 0,2678) | (0,8415; 0,4264) |
| dot | — | (0,5; −1; −0,5) | (0,6285; 0,1402; 0,2312) | (0,8598; 0,3715) |
| general | \(W_a\) = [[1; 0,5], [0; 2]] | (0,5; −1,75; −1,25) | (0,7818; 0,0824; 0,1358) | (0,9176; 0,2182) |
| concat | \(W_a = [W\mid U]\), v sama | (1,7482; 0,4621; 0,9866) | sama dengan aditif | sama dengan aditif |
| scaled dot (pratinjau M10) | ÷√2 | (0,3536; −0,7071; −0,3536) | (0,5437; 0,1882; 0,2681) | — |

**Aha.** Concat dan aditif adalah fungsi yang sama: \(W_a[h;\bar h] = W h + U\bar h\) bila \(W_a = [W\mid U]\). Yang membedakan Bahdanau dan Luong adalah **state mana yang menjadi query** (\(s_{i-1}\) atau \(h_t\)) dan apa yang dilakukan dengan \(c\) sesudahnya.

**Miskonsepsi.** "Dot product selalu lebih baik." Tabel 4 menunjukkan local-m (dot) gagal dan local-p (general) terbaik. Dot juga mensyaratkan dimensi query = dimensi key; general dan aditif tidak.

### 2.5 Tiga cara memandang attention (`s-cara-pandang`)

Ketiga cara pandang berbagi satu kerangka: **skor → softmax → jumlah berbobot**.

**(1) Soft alignment (Bahdanau 2014).** Baris matriks α = distribusi peluang "kata target ini diterjemahkan dari kata sumber mana". Soft = semua kata mendapat bobot ≥ 0 yang berjumlah 1, sehingga bisa diturunkan.

**(2) Kamus yang bisa diturunkan: query, key, value.** Di sinilah istilah **query, key, value** diperkenalkan pertama kali di kursus. Kamus keras (Python `dict`) menyimpan pasangan (key, value). Lookup dengan query q mengembalikan value yang key-nya **persis sama** dengan q. Bobotnya one-hot dan tidak bisa diturunkan: perubahan kecil pada q tidak mengubah hasil, atau malah membuat lookup gagal. Kamus lunak memberi bobot ke **semua** entri menurut kemiripan:
$$\mathrm{Attention}(q, \{(k_i, v_i)\}) = \sum_i \alpha(q, k_i)\,v_i, \qquad \alpha(q,k_i) = \frac{\exp(a(q,k_i))}{\sum_j\exp(a(q,k_j))}$$
Pada seq2seq RNN: query = state decoder, key = value = anotasi encoder \(h_j\). Key dan value baru dipisah eksplisit kemudian, misalnya pada Key-Value Memory Networks (Miller dkk. 2016, "different encodings in the addressing and output stages of the memory read operation"). Vaswani dkk. (2017, §3.2) menjadikannya definisi umum: attention memetakan query dan himpunan pasangan key–value ke keluaran berupa jumlah berbobot value. D2L edisi web saat ini (dicek 24 Des 2026) membuka bab Attention persis dengan sudut pandang ini (§10.1.1 "Attention as Differentiable Lookup"). Ada dua ekstrem: bobot one-hot = lookup persis; bobot seragam 1/m = rata-rata biasa.

**(3) Rata-rata berbobot = regresi kernel Nadaraya–Watson (1964).** Diberikan titik data \((x_i, y_i)\), prediksi di x:
$$\hat y(x) = \sum_i \frac{K(x, x_i)}{\sum_j K(x, x_j)}\,y_i, \qquad K(x,x_i) = \exp\!\Big(-\frac{(x-x_i)^2}{2\sigma^2}\Big) \;\Rightarrow\; \hat y = \sum_i \mathrm{softmax}_i\!\Big(-\frac{(x-x_i)^2}{2\sigma^2}\Big)\,y_i$$
Pemetaannya: query = x, key = \(x_i\), value = \(y_i\), skor = \(-(x - x_i)^2/2\sigma^2\). Secara umum, setiap kernel positif K memberi bentuk softmax yang sama dengan skor = log K, karena \(K_i/\sum_j K_j = \exp(\log K_i)/\sum_j \exp(\log K_j)\) (identitas aljabar). D2L membahas estimator ini di §10.1.2.1 "Kernels and the Nadaraya–Watson Estimator".

**Penurunan wajib dengan angka.** x = (1, 2, 3, 4, 5), y = (1, 3, 2, 5, 4), query 2,6:
- σ = 0,5: skor = (−5,12; −0,72; −0,32; −3,92; −11,52) → bobot (0,0048; 0,3929; 0,5862; 0,0160; 0,0000) → ŷ = 2,4362.
- σ = 1,0: bobot (0,1127; 0,3385; 0,3741; 0,1521; 0,0227) → ŷ = 2,7275.
- σ = 0,1: bobot (0, 0, 1, 0, 0) → ŷ = 2,0 (tetangga terdekat x = 3: kamus keras).
- σ = 100: bobot ±0,2 semua → ŷ = 3,0 (rata-rata semua y).
- Query 4,5, σ = 0,5: bobot (0; 0; 0,0091; 0,4955; 0,4955) → ŷ = 4,4773 (dua titik sama jauh berbagi bobot).

**Dari kernel ke dot product (jembatan ke M10).** \(-(q-k)^2/2\sigma^2 = qk/\sigma^2 - q^2/2\sigma^2 - k^2/2\sigma^2\). Suku \(q^2\) sama untuk semua i, sehingga hilang di softmax. Jadi skor Gaussian = skor dot berskala \(1/\sigma^2\) + bias \(-k^2/2\sigma^2\) per key. Bila semua key bernorma sama, keduanya identik. Dicek numerik: selisih bobot maksimum 5,6·10⁻¹⁶. **σ berperan sebagai temperature**: kecil = tajam, besar = rata.

**Miskonsepsi.** "Attention mempelajari sesuatu yang misterius." Pada Nadaraya–Watson tidak ada parameter yang dilatih selain σ. Attention neural hanya membuat fungsi skor (dan representasi key, query, value) bisa dipelajari.

**Perdebatan "attention bukan penjelasan" (deliverable 8).**
- Jain & Wallace (NAACL 2019, arXiv 1902.10186): di berbagai tugas NLP, bobot attention yang dipelajari "frequently uncorrelated with gradient-based measures of feature importance", dan "one can identify very different attention distributions that nonetheless yield equivalent predictions". Kesimpulan mereka: modul attention standar "do not provide meaningful explanations".
- Wiegreffe & Pinter (EMNLP 2019, arXiv 1908.04626): klaim itu "depends on one's definition of explanation". Mereka mengusulkan empat uji: baseline bobot seragam, kalibrasi varians antar-seed, kerangka diagnostik dengan bobot beku, dan protokol training attention adversarial end-to-end. Distribusi adversarial yang ditemukan pun berkinerja buruk pada uji diagnostik, sehingga karya sebelumnya "does not disprove the usefulness of attention mechanisms for explainability".
- Sikap kursus: bobot attention menunjukkan **aliran informasi** (dari posisi mana vektor diambil), bukan **sebab** keputusan. Contoh dari data kita: "goddess" mengambil informasi dari "Dewi" (0,939), dan alignment-nya "benar", tetapi terjemahannya salah. Interpretability kausal (patching, ablation) milik M41.

### 2.6 Greedy, beam search, dan normalisasi panjang (`s-beam-search`)

**Masalah pencarian.** Kita ingin \(\hat y = \arg\max_y \log p(y\mid x) = \arg\max_y\sum_t \log p(y_t\mid y_{<t},x)\). Jumlah kandidat dengan panjang T dari vocabulary V adalah \(V^T\). Untuk V = 30.000 dan T = 20 itu ±3,5·10⁸⁹, mustahil ditelusuri semua.

**Greedy.** Pilih token terbaik di setiap langkah. Murah, tetapi bisa melewatkan kalimat terbaik bila awal yang "kurang menarik" membuka kelanjutan yang jauh lebih pasti.

**Beam search lebar B.** Simpan B prefiks terbaik. Di setiap langkah, kembangkan semuanya ke V token, hitung skor kumulatif, lalu ambil B terbaik dari B·V kandidat. Hipotesis yang berakhir dengan `</s>` dipindah ke daftar selesai (Sutskever §3.2 memakai aturan ini). B = 1 adalah greedy. B ≥ \(V^T\) adalah pencarian menyeluruh. Biaya: O(B·V) skor per langkah, B kali forward decoder per langkah.

**Bias panjang.** Setiap token menambah suku log negatif, jadi kalimat pendek cenderung menang. GNMT §7: "Without some form of length-normalization regular beam search will favor shorter results over longer ones on average." Rumus Wu dkk. (2016, pers. 14):
$$s(Y,X) = \frac{\log P(Y\mid X)}{lp(Y)} + cp(X;Y),\qquad lp(Y) = \frac{(5+|Y|)^\alpha}{(5+1)^\alpha},\qquad cp(X;Y) = \beta\sum_{i=1}^{|X|}\log\Big(\min\Big(\sum_{j=1}^{|Y|}p_{i,j},\ 1{,}0\Big)\Big)$$
\(p_{i,j}\) = peluang attention kata target ke-j pada kata sumber ke-i. α = β = 0 berarti beam murni. Mereka lebih dulu mencoba membagi dengan \(|Y|^\alpha\) dan menemukan "α ∈ [0,6 − 0,7] was usually found to be best". Pada Tabel 2 (model ML tanpa RL, dev WMT'14 Inggris→Prancis), α = β = 0,2 menaikkan BLEU dari 30,3 ke 31,4 (+1,1). GNMT biasanya memakai 8–12 hipotesis, dan "using fewer (4 or 2) has only slight negative effects".

**Penurunan wajib: model mainan tiga langkah, lebar 2 vs menyeluruh.** Token {a, b, `</s>`}, panjang maksimum 3 token termasuk `</s>`. Tabel peluang ada di §7.5. Tujuh kalimat lengkap dan peluangnya: `</s>` 0,25; `b a </s>` 0,216; `a </s>` 0,18; `a a </s>` 0,07875; `a b </s>` 0,0675; `b </s>` 0,03; `b b </s>` 0,015.
- **Greedy (B = 1):** langkah 1 memilih a (0,45), langkah 2 memilih `</s>` (0,40) → "a `</s>`", P = 0,18.
- **Beam B = 2:** langkah 1 menyimpan {a 0,45; b 0,30}, sehingga `</s>` (0,25) terbuang. Langkah 2: kandidat b a 0,24; a `</s>` 0,18; a a 0,1575; a b 0,1125; b b 0,03; b `</s>` 0,03 → simpan b a dan a `</s>` (selesai). Langkah 3: b a `</s>` 0,216. Pemenang "b a `</s>`" (0,216 > 0,18). **Beam mengalahkan greedy.**
- **Beam B = 3:** langkah 1 menyimpan `</s>` (0,25) sebagai hipotesis selesai. Pemenang akhir = "`</s>`" = keluaran **kosong**, sama dengan hasil pencarian menyeluruh. **Beam lebih lebar memberi skor model lebih tinggi tetapi keluaran lebih buruk.**
- **Dengan normalisasi:** \(|Y|^1\): b a `</s>` = −1,5325/3 = −0,5108 menang. GNMT α = 0,6: lp(3) = 1,1884 → −1,2895, mengalahkan `</s>` (−1,3863). GNMT α = 0,2: lp(3) = 1,0592 → −1,4468, kalah dari `</s>`. Ambang: \(\alpha^* = \ln(\ln 0{,}216/\ln 0{,}25)/\ln(8/6) = 0{,}3485\).

**Bukti pada sistem nyata.** Koehn & Knowles (2017, §3.6, sistem WMT 2016 Edinburgh): "increasing the beam size does not consistently improve translation quality. In fact, in almost all cases, worse translations are found beyond an optimal beam size setting." Beam optimal 4 (Ceko→Inggris) sampai ±30 (Inggris→Rumania). Normalisasi panjang "alleviates the problem somewhat", tetapi kualitas tetap turun pada beam besar: "The main cause of deteriorating quality are shorter translations under wider beams." Stahlberg & Byrne (EMNLP 2019): dengan pencarian eksak pada Transformer base (WMT15 Inggris→Jerman), "for more than 50% of the sentences, the model in fact assigns its global best score to the empty translation."

**Exposure bias dan scheduled sampling (singkat).** Saat training, decoder hanya melihat prefiks benar (teacher forcing). Saat inferensi, ia melihat prefiks buatannya sendiri, sehingga kesalahan bisa menumpuk. Ranzato dkk. (2015, arXiv 1511.06732) menamai ketidakcocokan ini: "We refer to this discrepancy as exposure bias." Bengio dkk. (2015, arXiv 1506.03099) mengusulkan scheduled sampling: di setiap token, lempar koin. Dengan peluang \(\epsilon_i\) pakai token benar, dan dengan peluang \(1-\epsilon_i\) pakai token model. \(\epsilon_i\) diturunkan selama training: linear \(\epsilon_i = \max(\epsilon, k - ci)\), eksponensial \(\epsilon_i = k^i\) (k < 1), atau inverse sigmoid \(\epsilon_i = k/(k+\exp(i/k))\) (k ≥ 1). Mereka tidak melakukan backprop melalui token yang disampel. Metode ini dipakai di entri pemenang MSCOCO image captioning 2015. Strategi decoding modern (top-k, top-p, min-p) milik M26.

**Miskonsepsi.** "Beam lebih lebar selalu lebih baik." Contoh mainan, Koehn & Knowles, Stahlberg & Byrne, dan BLEU 20 kalimat kita (beam 6 = 51,40 < greedy 53,28) membantahnya. Beam mencari skor model tertinggi. Bila model memberi skor tinggi pada kalimat pendek, beam yang lebih baik justru menemukan kalimat pendek itu.

### 2.7 BLEU (`s-bleu`)

**Definisi (Papineni, Roukos, Ward & Zhu 2002, §2).**
1. **Presisi n-gram terpotong (modified n-gram precision).** Hitung tiap n-gram kandidat, potong dengan jumlah maksimum kemunculannya di **satu** referensi mana pun (\(\mathrm{Count_{clip}} = \min(\mathrm{Count}, \mathrm{Max\,Ref\,Count})\)), jumlahkan, lalu bagi dengan jumlah n-gram kandidat (tanpa dipotong). Contoh paper: kandidat "the the the the the the the", referensi "The cat is on the mat." dan "There is a cat on the mat." → \(p_1\) = 2/7, padahal presisi biasa 7/7.
2. **Brevity penalty**, dihitung di tingkat korpus: c = panjang total kandidat, r = jumlah "best match length" (panjang referensi terdekat untuk tiap kalimat):
$$BP = \begin{cases}1 & c > r\\ e^{(1 - r/c)} & c\le r\end{cases},\qquad \mathrm{BLEU} = BP\cdot\exp\Big(\sum_{n=1}^N w_n\log p_n\Big),\quad N = 4,\ w_n = 1/N$$
Bentuk log: \(\log\mathrm{BLEU} = \min(1 - r/c, 0) + \sum_n w_n\log p_n\). Kandidat yang terlalu panjang sudah dihukum oleh presisi, jadi BP hanya menghukum yang terlalu pendek. Paper asli hanya melakukan case folding sebagai normalisasi teks. Rentang 0–1 (sacreBLEU melaporkan ×100). "Even a human translator will not necessarily score 1." Skor naik bila jumlah referensi bertambah.

**Penurunan wajib: BLEU-2 satu pasangan kalimat.** Kandidat (keluaran model publik): "The black cat sleeps in the kitchen." Referensi (buatan sendiri): "The black cat is sleeping in the kitchen." Tokenisasi 13a memisahkan titik:
- kandidat: The | black | cat | sleeps | in | the | kitchen | . (c = 8); referensi: The | black | cat | is | sleeping | in | the | kitchen | . (r = 9).
- Unigram cocok: The, black, cat, in, the, kitchen, . = 7 (sleeps tidak ada) → \(p_1\) = 7/8 = 0,875. Huruf besar-kecil dibedakan: "The" dan "the" masing-masing cocok sekali.
- Bigram kandidat (7): The black ✓, black cat ✓, cat sleeps ✗, sleeps in ✗, in the ✓, the kitchen ✓, kitchen . ✓ → \(p_2\) = 5/7 = 0,7143.
- BP: c = 8 ≤ r = 9 → \(e^{1-9/8} = e^{-0{,}125}\) = 0,8825.
- BLEU-2 = 0,8825 × √(0,875 × 0,7143) = 0,8825 × 0,7906 = **0,6977 → 69,77**. `sacrebleu.metrics.BLEU(max_ngram_order=2)` memberi 69,7675.
- BLEU-4 untuk pasangan yang sama: presisi 7/8, 5/7, 3/6, 1/5 → 44,12. Dua terjemahan yang sama-sama benar hanya mendapat 44.

**Kelemahan (bahan miskonsepsi "BLEU tinggi = benar").**
1. **Sinonim dan parafrasa dihukum:** "Mom cooked fried rice for us." vs "Mother cooked…" = 80,91. "I don't like hot coffee." vs "I do not like…" = 45,48.
2. **Makna tidak diukur:** "It was read by a goddess." (salah, nama "Dewi" diterjemahkan) = 26,27 > "My home is near school." (dapat diterima) = 20,55.
3. **Urutan hanya dinilai lokal:** kata yang sama diacak menjadi "kitchen the in sleeps cat black The ." tetap mendapat \(p_1\) = 7/8. BLEU-4-nya 7,93 hanya karena smoothing `exp`; tanpa smoothing nilainya 0.
4. **Skor per kalimat tidak stabil**, sedangkan BLEU dirancang untuk korpus. Papineni: BP dihitung per korpus agar kalimat pendek tidak dihukum terlalu keras.
5. **Bergantung tokenisasi dan parameter.** Post (2018): perbedaan antar-konfigurasi umum "as high as 1.8", terutama karena tokenisasi dan normalisasi referensi. Solusinya sacreBLEU, yang mencetak **signature**, misalnya `nrefs:1|case:mixed|eff:no|tok:13a|smooth:exp|version:2.6.0`.
6. **Bukti historis:** Callison-Burch, Osborne & Koehn (EACL 2006) "Re-evaluating the Role of Bleu in Machine Translation Research". GNMT melaporkan bahwa fine-tuning RL untuk BLEU menaikkan skor "but … the improvement in the BLEU scores did not reflect in the human evaluation". WMT 2025 memeringkat sistem dengan evaluasi manusia (protokol ESA atau MQM); metrik otomatis modern (MetricX, COMET, juri LLM) dibahas di M40.

**sacreBLEU vs BLEU "dari nol".** Rumus sama. Rinciannya: tokenisasi 13a (regex mteval-v13a), referensi terdekat dengan tie → yang lebih pendek, smoothing `exp` untuk presisi nol (\(100/(2^k\cdot\mathrm{total})\)), dan effective order. Implementasi §4.3 cocok sampai 4 desimal untuk semua vektor uji.

### 2.8 Menuju "Attention Is All You Need" (`s-menuju-transformer`)

Urutan bertanggal (tanggal submit arXiv v1; semua dicek di halaman abstrak):
- **Graves, 4 Agu 2013** (1308.0850): *soft window* berbasis campuran Gaussian untuk sintesis tulisan tangan. Attention berbasis lokasi, monoton.
- **Cho dkk., 3 Jun 2014** (1406.1078): RNN Encoder–Decoder + GRU.
- **Bahdanau dkk., 1 Sep 2014** (1409.0473, ICLR 2015 oral): attention aditif, soft alignment.
- **Cho dkk., 3 Sep 2014** (1409.1259): analisis kemerosotan terhadap panjang kalimat.
- **Sutskever dkk., 10 Sep 2014** (1409.3215): seq2seq LSTM dalam, pembalikan sumber.
- **Graves, Wayne & Danihelka, 20 Okt 2014** (1410.5401): Neural Turing Machine, membaca dan menulis memori eksternal "by attentional processes".
- **Xu dkk., 10 Feb 2015** (1502.03044): *Show, Attend and Tell*, attention pada wilayah gambar untuk membuat keterangan. Ada varian soft (deterministik, backprop) dan hard (stokastik, batas bawah variasional).
- **Vinyals, Fortunato & Jaitly, 9 Jun 2015** (1506.03134): Pointer Network. Attention dipakai sebagai **penunjuk** posisi masukan, bukan untuk mencampur state menjadi context. Kamus keluarannya berukuran sama dengan panjang masukan (convex hull, triangulasi Delaunay, TSP), dan model "generalize beyond the maximum lengths they were trained on". Turunannya: pointer-generator See dkk. (2017) untuk menyalin kata dari sumber dalam ringkasan.
- **Luong dkk., 17 Agu 2015** (1508.04025, EMNLP 2015): global/local, dot/general/concat.
- **Cheng, Dong & Lapata, 25 Jan 2016** (1601.06733, EMNLP 2016): LSTM-Network, attention **di dalam** satu barisan (intra-attention), cikal bakal self-attention.
- **Parikh dkk., 6 Jun 2016** (1606.01933, EMNLP 2016): decomposable attention untuk NLI, "trivially parallelizable", "without relying on any word-order information". Attention **tanpa RNN**.
- **Wu dkk. (GNMT), 26 Sep 2016** (1609.08144): LSTM 8 layer encoder + 8 layer decoder dengan residual. Attention dari layer decoder terbawah ke layer encoder teratas (demi paralelisme). AttentionFunction = jaringan feed-forward satu hidden layer. Wordpiece, beam dengan lp dan cp, inferensi presisi rendah. Mengurangi kesalahan terjemahan rata-rata 60% dibanding sistem frasa produksi Google (evaluasi manusia berdampingan pada kalimat sederhana terisolasi).
- **Gehring dkk., 8 Mei 2017** (1705.03122): ConvS2S, CNN penuh + attention terpisah di setiap layer decoder. Mengalahkan LSTM dalam Wu dkk. "at an order of magnitude faster speed".
- **Vaswani dkk., 12 Jun 2017** (1706.03762): "based solely on attention mechanisms, dispensing with recurrence and convolutions entirely". 28,4 BLEU WMT 2014 Inggris→Jerman; 41,8 BLEU Inggris→Prancis setelah 3,5 hari pada delapan GPU.

**Tabel G7: apa yang dibuang dan apa yang dipertahankan (attention RNN 2014–2016 → self-attention 2017).**

| Aspek | Attention pada seq2seq RNN | Transformer 2017 | Status |
|---|---|---|---|
| Kerangka encoder–decoder | ya | ya (versi asli) | dipertahankan |
| Rekurensi (state berurutan) | ya, encoder dan decoder | tidak ada | **dibuang** |
| Attention decoder → encoder | satu per langkah, query = state RNN | cross-attention di tiap blok decoder | dipertahankan, digandakan |
| Attention di dalam satu barisan | tidak (kecuali LSTMN 2016) | self-attention di encoder dan decoder | **ditambah** |
| Fungsi skor | aditif (MLP) atau dot/general | scaled dot-product \(QK^\top/\sqrt{d_k}\) | disederhanakan (alasannya di M10) |
| Key vs value | sama (anotasi \(h_j\)) | proyeksi terpisah \(W_K, W_V\) | dipisah |
| Jumlah head | satu | banyak (multi-head) | ditambah |
| Informasi posisi | gratis dari urutan RNN | harus disuntikkan (M11) | masalah baru |
| Paralelisme training | rendah (langkah demi langkah) | tinggi (semua posisi sekaligus) | alasan utama perubahan |
| Decoding | greedy/beam token demi token | sama (autoregresif) | dipertahankan |
| Evaluasi terjemahan | BLEU | BLEU | dipertahankan (sekarang dikritik, M40) |

**Miskonsepsi "attention ditemukan oleh paper Transformer".** Bantahannya: Bahdanau 1 Sep 2014 vs Vaswani 12 Jun 2017. Abstrak Transformer sendiri menulis "The best performing models also connect the encoder and decoder through an attention mechanism". Yang baru di Transformer adalah membuang rekurensi dan konvolusi, lalu menjadikan attention satu-satunya mekanisme pencampur antar-posisi.


## 3. Detail arsitektur & layer

### 3.1 RNNsearch (Bahdanau dkk. 2014), dari Lampiran A dan B

| Komponen | Operasi | Hyperparameter | Shape keluaran (per kalimat) | Catatan |
|---|---|---|---|---|
| Embedding sumber \(\bar E\) | lookup | m = 620, \(K_x\) = 30.000 (shortlist) | \(T_x\times 620\) | dipakai bersama arah maju dan mundur |
| Encoder maju | GRU | n = 1000 | \(T_x\times 1000\) | bobot arah maju dan mundur terpisah |
| Encoder mundur | GRU | n = 1000 | \(T_x\times 1000\) | |
| Anotasi \(h_j\) | konkatenasi | — | \(T_x\times 2000\) | |
| Alignment model | \(v_a^\top\tanh(W_a s + U_a h)\) | n′ = 1000 | \(T_x\) skor per langkah | \(U_aH\) dihitung sekali |
| Decoder | GRU dengan masukan \(E y_{i-1}\) dan \(c_i\) | n = 1000 | 1000 per langkah | \(s_0 = \tanh(W_s\overleftarrow{h}_1)\) |
| Deep output | maxout (pasangan unit) | l = 500 | 500 per langkah | \(\tilde t_i = U_o s_{i-1} + V_o E y_{i-1} + C_o c_i\) |
| Softmax keluaran | \(W_o\in\mathbb{R}^{K_y\times l}\) | \(K_y\) = 30.000 | 30.000 | |

Training (Bahdanau §4 dan Lampiran B.2): WMT'14 Inggris→Prancis, korpus paralel dipangkas menjadi 348 juta kata, shortlist 30.000 kata per bahasa. SGD + Adadelta (ε = 10⁻⁶, ρ = 0,95). Norma-L2 gradien dipotong pada ambang 1. Minibatch 80 kalimat; setiap 20 update, 1.600 pasangan diurutkan menurut panjang lalu dibagi menjadi 20 minibatch. ±5 hari per model. Decoding dengan beam search. Tabel 2 paper (statistik training):

| Model | Update (×10⁵) | Epoch | Jam | GPU | NLL train | NLL dev |
|---|---|---|---|---|---|---|
| RNNenc-30 | 8,46 | 6,4 | 109 | TITAN BLACK | 28,1 | 53,0 |
| RNNenc-50 | 6,00 | 4,5 | 108 | Quadro K-6000 | 44,0 | 43,6 |
| RNNsearch-30 | 4,71 | 3,6 | 113 | TITAN BLACK | 26,7 | 47,2 |
| RNNsearch-50 | 2,88 | 2,2 | 111 | Quadro K-6000 | 40,7 | 38,1 |
| RNNsearch-50⋆ | 6,67 | 5,0 | 252 | Quadro K-6000 | 36,7 | 35,2 |

### 3.2 Seq2seq Sutskever dkk. (2014)

| Komponen | Konfigurasi |
|---|---|
| Encoder dan decoder | LSTM 4 layer, 1000 sel per layer, dua LSTM terpisah |
| Embedding | 1000 dimensi |
| Vocabulary | masukan 160.000, keluaran 80.000 (softmax naif) |
| Parameter | 384 juta (paper: 64 juta di antaranya koneksi rekuren murni) |
| "State" | 8.000 bilangan real per kalimat (paper: "the deep LSTM uses 8000 real numbers to represent a sentence") |
| Trik | membalik urutan kata sumber |
| Decoding | beam (B = 1, 2, 12 diuji) |

### 3.3 Model aset: `Helsinki-NLP/opus-mt-id-en` (MarianMT)

Config resmi (`config.json`, commit `9a7f1b0d…` di `main`, identik di `refs/pr/2`): d_model 512, encoder_layers = decoder_layers = 6, 8 attention head (head_dim 64), FFN 2048, `activation_function` "swish" (= SiLU), `static_position_embeddings` true (sinusoidal), `scale_embedding` true, `normalize_before` false (post-LN), `share_encoder_decoder_embeddings` true, vocab_size 54.796, `pad_token_id` = `decoder_start_token_id` = 54.795, `eos_token_id` 0, `num_beams` 6, `max_length` 512, `bad_words_ids` [[54795]].

| Bagian | Operasi | Shape keluaran (B = 1, \(T_x\) sumber, \(T_y\) target) | Parameter |
|---|---|---|---|
| Embedding bersama | lookup × √512 | (1, T, 512) | 54.796 × 512 = 28.055.552 |
| Posisi sinusoidal encoder | tabel tetap (ikut terhitung sebagai parameter beku) | (T, 512) | 512 × 512 = 262.144 |
| Posisi sinusoidal decoder | idem | (T, 512) | 262.144 |
| 6 × blok encoder | self-attn (4 proyeksi 512×512 + bias) + LN + FFN 512→2048→512 + LN | (1, \(T_x\), 512) | 6 × 3.152.384 = 18.914.304 |
| 6 × blok decoder | self-attn kausal + LN + **cross-attn** + LN + FFN + LN | (1, \(T_y\), 512) | 6 × 4.204.032 = 25.224.192 |
| `lm_head` | berbagi bobot dengan embedding | (1, \(T_y\), 54.796) | 0 (tied) |
| `final_logits_bias` | buffer, bukan parameter | (1, 54.796) | (54.796 buffer) |
| **Total** | | | **72.718.336** (dicek dengan `sum(p.numel())`; cocok dengan hitungan analitik) |

Cross-attention yang dibaca lab: tuple 6 tensor, masing-masing (batch, 8, \(T_y\), \(T_x\)) (dicek: `(2, 8, 11, 8)` untuk batch dua kalimat). Berkas: `pytorch_model.bin` 291.146.349 byte (format pickle lama); `model.safetensors` di `refs/pr/2` 291.121.808 byte; `source.spm` 800.687; `target.spm` 795.925; `vocab.json` 1.257.390 byte. Kartu model: data OPUS, "transformer-align", normalisasi + SentencePiece, bobot asli `opus-2019-12-18`, BLEU Tatoeba id→en 47,7 dan chr-F 0,647 (angka README resmi, test set Tatoeba).

### 3.4 Model mainan modul ini

| Model | Pemakaian | Arsitektur | Parameter |
|---|---|---|---|
| `Seq2Seq` (kode `seq2seq_attention.py`) | kode pendamping, smoke test | BiGRU encoder (E = 16, H = 32 per arah) → `AdditiveAttention` (n′ = 32) → `GRUCell` decoder (H = 32) → linear dari [s; c; e] | 26.299 |
| Rekaman lab tanpa attention | `lab-bottleneck` | GRU encoder (E 16, H 32) → GRU decoder (init = state valid terakhir) → linear | 10.315 |
| Rekaman lab dengan attention | `lab-bottleneck` | sama + attention global Luong "general" (\(W_a\) 32×32) + \(W_c\) (64→32) | 13.419 |

Alur tensor satu langkah decoder Bahdanau dalam batch (B = 64, \(T_x\) = 10, H = 32): embedding \(y_{i-1}\) (64, 16); \(W_a s_{i-1}\) (64, 32) → `unsqueeze(1)` (64, 1, 32); \(U_aH\) (64, 10, 32); tanh + \(v_a\) → e (64, 10); mask PAD → −∞; softmax → α (64, 10); `bmm(α.unsqueeze(1), H)` → (64, 1, 64) → c (64, 64); `GRUCell([e; c])` → \(s_i\) (64, 32); logits (64, 11).

## 4. Kode terverifikasi & referensi fungsi

Lingkungan: `.work/venv` (Python 3.12.10, torch 2.16.0+cpu, transformers 5.27.1, sacrebleu 2.6.0, sentencepiece 0.2.3, numpy 2.5.5). Skrip asli ada di `.work/scratch/riset-M09/`. Builder menyalin dan merapikannya ke `modules/m09-seq2seq-attention/code/`. Proses torch di mesin ini lebih cepat dengan `torch.set_num_threads(1)` untuk model sekecil ini: terukur 106 vs 48 langkah per 3 detik dibanding 4 thread (batch 64), karena overhead thread mendominasi tensor kecil.

### 4.1 Attention aditif + encoder–decoder GRU `[smoke]` (rancangan `code/seq2seq_attention.py`)

```python
class AdditiveAttention(nn.Module):
    """e_ij = v_a^T tanh(W_a s_{i-1} + U_a h_j); alpha = softmax_j; c_i = sum_j alpha_ij h_j"""
    def __init__(self, dec_dim, enc_dim, attn_dim):
        super().__init__()
        self.W_a = nn.Linear(dec_dim, attn_dim, bias=False)
        self.U_a = nn.Linear(enc_dim, attn_dim, bias=False)
        self.v_a = nn.Linear(attn_dim, 1, bias=False)
    def precompute(self, H):                 # U_a h_j tidak bergantung i (Bahdanau Lampiran A.1.2)
        return self.U_a(H)                   # (B, Tx, attn_dim)
    def forward(self, s_prev, H, UH, mask):  # s_prev (B, dec); H (B, Tx, enc); mask (B, Tx) bool
        e = self.v_a(torch.tanh(self.W_a(s_prev).unsqueeze(1) + UH)).squeeze(-1)   # (B, Tx)
        e = e.masked_fill(~mask, float("-inf"))
        alpha = F.softmax(e, dim=-1)                                               # (B, Tx)
        c = torch.bmm(alpha.unsqueeze(1), H).squeeze(1)                            # (B, enc)
        return c, alpha
# Encoder: Embedding -> nn.GRU(bidirectional=True) dengan pack_padded_sequence; s0 = tanh(W_s <-h_1)
# Decoder per langkah: c, alpha = attn(s_prev, H, UH, mask); s = GRUCell([emb(y_prev); c], s_prev);
#                      logits = Linear([s; c; emb(y_prev)])   (deep output + maxout Bahdanau disederhanakan)
```

Keluaran nyata (`NT=1 python seq2seq_attention.py 22`, tugas membalik, panjang 1–10, batch 64, Adam lr 5·10⁻³, clip 1,0):
```text
contoh tangan: alpha = [0.5736, 0.1585, 0.2678] c = [0.8415, 0.4264]
parameter: 26299
shape src (64, 10) logits (64, 11, 11) alphas (64, 11, 10) | sum alpha baris pertama = 1.0 | alpha pada PAD = 0.0
  langkah    0  loss 2.4302  (0.1 s)
  langkah  100  loss 0.1257  (3.2 s)
  langkah  300  loss 0.0152  (10.7 s)
  langkah  550  loss 0.0058  (20.9 s)
selesai: 588 langkah, 22.0 detik; loss akhir 0.0024
```
Ini smoke test, bukan training sungguhan. Yang dibuktikan: kode berjalan, shape benar, mask bekerja (bobot pada PAD = 0), loss turun, dan hitungan tangan §2.3 terulang persis.

### 4.2 Beam search Python murni `[dijalankan]` (rancangan `code/beam_search.py`)

```python
def beam(B, alpha=0.0, kind="gnmt"):
    active = [([], 0.0)]; finished = []
    for step in range(1, MAXLEN + 1):
        cand = []
        for prefix, logp in active:
            for tok, p in P[tuple(prefix)].items():
                seq = prefix + [tok]
                if tok != EOS and len(seq) >= MAXLEN: continue     # tidak boleh melewati panjang maks
                cand.append((seq, logp + math.log(p)))
        cand.sort(key=lambda t: -t[1])
        active = []
        for seq, lq in cand[:B]:                                   # B terbaik menurut log-prob mentah
            if seq[-1] == EOS: finished.append((score(lq, len(seq), alpha, kind), lq, seq))
            else: active.append((seq, lq))                         # hipotesis selesai keluar dari beam
        if not active: break
    return sorted(finished, key=lambda t: -t[0])                   # pilih dengan skor ternormalisasi
def lp_gnmt(n, alpha): return ((5 + n) / 6) ** alpha               # Wu dkk. 2016, pers. 14
```
Keluaran (dipotong):
```text
Beam B=1 (alpha=0): langkah 1: [('a', 0.45)]  langkah 2: [('a </s>', 0.18)]  -> pilih a </s>
Beam B=2 (alpha=0): langkah 1: [('a', 0.45), ('b', 0.3)]  langkah 2: [('b a', 0.24), ('a </s>', 0.18)]
                    langkah 3: [('b a </s>', 0.216)]  -> pilih b a </s>
Beam B=3 (alpha=0): selesai: [('</s>', 0.25), ('b a </s>', 0.216), ('a </s>', 0.18), ('a a </s>', 0.0787)] -> pilih </s>
Normalisasi gnmt alpha=0.6: B=1 a </s> (-1.5633) | B=2 b a </s> (-1.2895) | B=3 b a </s> (-1.2895)
Normalisasi gnmt alpha=0.2: B=3 pilih </s> (-1.3863)
ambang alpha (gnmt) b a </s> vs </s>: 0.3485
```
Versi tensor satu langkah beam dengan `torch.topk` `[dijalankan]`:
```python
beam_logp = torch.tensor([math.log(0.45), math.log(0.30)])                     # (B,) beam "a", "b"
next_logp = torch.log(torch.tensor([[0.35, 0.25, 0.40], [0.80, 0.10, 0.10]]))  # (B, V) token [a, b, </s>]
cand = (beam_logp[:, None] + next_logp).reshape(-1)                            # (B*V,)
vals, idx = torch.topk(cand, k=2)          # values [-1.4271, -1.7148] = P [0.24, 0.18]; indices [3, 2]
beam_id, tok_id = idx // 3, idx % 3        # (1, 0) = "b a",  (0, 2) = "a </s>"
```

### 4.3 BLEU dari nol `[dijalankan]` (rancangan `code/bleu_dari_nol.py`)

```python
_RE = [(re.compile(r'([\{-\~\[-\` -\&\(-\+\:-\@\/])'), r' \1 '),   # regex mteval-v13a (salinan sacrebleu 2.6.0)
       (re.compile(r'([^0-9])([\.,])'), r'\1 \2 '),
       (re.compile(r'([\.,])([^0-9])'), r' \1 \2'),
       (re.compile(r'([0-9])(-)'), r'\1 \2 ')]
def stats(hyp, refs, max_n=4):
    h = tok13a(hyp); R = [tok13a(r) for r in refs]
    ref_len = min((abs(len(r) - len(h)), len(r)) for r in R)[1]        # referensi terdekat; seri -> lebih pendek
    correct, total = [], []
    for n in range(1, max_n + 1):
        hc = ngrams(h, n); maxref = Counter()
        for r in R:
            for g, c in ngrams(r, n).items(): maxref[g] = max(maxref[g], c)
        correct.append(sum(min(c, maxref[g]) for g, c in hc.items()))  # presisi terpotong
        total.append(max(len(h) - n + 1, 0))
    return len(h), ref_len, correct, total
def bleu_from_stats(sys_len, ref_len, correct, total, smooth="exp", effective_order=False):
    bp = 1.0 if sys_len >= ref_len else (math.exp(1 - ref_len / sys_len) if sys_len > 0 else 0.0)
    if not any(correct): return 0.0
    prec, k, eff = [0.0] * len(correct), 1.0, len(correct)
    for n in range(1, len(correct) + 1):
        if total[n-1] == 0: break
        if effective_order: eff = n
        if correct[n-1] == 0:
            if smooth == "exp": k *= 2; prec[n-1] = 100.0 / (k * total[n-1])
        else: prec[n-1] = 100.0 * correct[n-1] / total[n-1]
    return bp * math.exp(sum(math.log(p) if p > 0 else -9999999999 for p in prec[:eff]) / eff)
```
Uji paritas terhadap `sacrebleu` 2.6.0 (keluaran nyata):
```text
BLEU-2 kucing        ours=69.7675 sacre=69.7675 BP=0.8825 counts=[7, 5]/[8, 7] len=8/9
BLEU-4 kucing        ours=44.1248 sacre=44.1248 BP=0.8825 counts=[7, 5, 3, 1]/[8, 7, 6, 5]
sinonim Mom/Mother   ours=80.9107 sacre=80.9107 BP=1.0000 counts=[6, 5, 4, 3]/[7, 6, 5, 4]
salah makna Dewi     ours=26.2691 sacre=26.2691 BP=1.0000 counts=[4, 2, 1, 0]/[7, 6, 5, 4]
Papineni the x7      ours=7.8098 sacre=7.8098 BP=1.0000 counts=[2, 0, 0, 0]/[7, 6, 5, 4]
pendek benar         ours=6.0230 sacre=6.0230 BP=0.2865 counts=[3, 0, 0, 0]/[4, 3, 2, 1] len=4/9
corpus 20 kalimat: ours 51.4037 sacre 51.4037 | BLEU = 51.40 81.9/64.4/49.0/37.2 (BP = 0.923 ratio = 0.926 hyp_len = 138 ref_len = 149)
  signature: nrefs:1|case:mixed|eff:no|tok:13a|smooth:exp|version:2.6.0
corpus greedy: 53.2787 ours 53.2787
```

### 4.4 Ekstraksi cross-attention Marian `[dijalankan]` (rancangan `code/ekstrak_alignment.py`)

```python
import os; os.environ.setdefault("HF_HOME", "d:/Thoriq/Courses/AI Generative/.work/cache/hf")
import torch; torch.set_num_threads(4)
from transformers import MarianMTModel, MarianTokenizer
NAME, REV = "Helsinki-NLP/opus-mt-id-en", "refs/pr/2"    # PR SFconvertbot: model.safetensors (main hanya .bin lama)
tok = MarianTokenizer.from_pretrained(NAME, revision=REV)
model = MarianMTModel.from_pretrained(NAME, revision=REV, attn_implementation="eager").eval()
for src in KALIMAT:
    b = tok([src], return_tensors="pt")
    with torch.no_grad():
        g = model.generate(**b, num_beams=6, max_new_tokens=48)          # g[0,0] = <pad> (decoder_start)
        fw = model(**b, decoder_input_ids=g, output_attentions=True)     # teacher forcing pada keluaran sendiri
    ca = torch.stack([a[0] for a in fw.cross_attentions])               # (6 layer, 8 head, Ty, Tx)
    # baris t = posisi decoder dengan masukan g[t] -> dipakai saat memproduksi g[t+1]
    # kata: token berawalan "▁" memulai kata baru; tanda baca . , ? ! : ; " berdiri sendiri; lainnya (termasuk "'") menempel
    # matriks kata: kolom = jumlah subword sumber, baris = rata-rata subword target; simpan l6h0 = ca[5,0] dan rata-rata head per layer
```
Keluaran nyata (L6-head0, kalimat 10):
```text
            Di     mana  stasiun   kereta terdekat        ?     </s>
 Where's    0.272    0.346    0.119    0.070    0.062    0.060    0.071
     the    0.008    0.024    0.810    0.092    0.038    0.008    0.020
 nearest    0.003    0.007    0.025    0.116    0.817    0.005    0.026
   train    0.000    0.000    0.054    0.923    0.017    0.003    0.002
 station    0.001    0.002    0.873    0.092    0.012    0.014    0.006
       ?    0.002    0.003    0.007    0.004    0.005    0.976    0.003
    </s>    0.137    0.147    0.129    0.144    0.164    0.135    0.145
```
Waktu: 20 kalimat (generate beam 6 + greedy + forward) 40,7 detik di CPU; memuat model 7,2 detik. Ukuran JSON (3 desimal): 56.508 byte untuk l6h0 + rata-rata 6 layer; 114.434 byte bila 8 head L6 ikut disimpan.

### 4.5 Kartu fungsi

**`torch.bmm`** (torch 2.16.0+cpu; dokumen: https://docs.pytorch.org/docs/stable/generated/torch.bmm.html)
- Signature: `torch.bmm(input, mat2, *, out=None) -> Tensor`. Overload kedua `bmm(input, mat2, out_dtype, *, out=None)` ada di docstring, tetapi **di CPU memberi `NotImplementedError`** (dicek: `aten::bmm.dtype` tidak punya kernel CPU; docstring menyebut CUDA/XPU).

| Parameter | Tipe | Default | Arti |
|---|---|---|---|
| `input` | Tensor 3D (b, n, m) | — | batch matriks kiri |
| `mat2` | Tensor 3D (b, m, p) | — | batch matriks kanan, b harus sama |
| `out` | Tensor | None | tensor keluaran opsional |
- Return: (b, n, p). Di modul ini: `bmm(alpha.unsqueeze(1) (B,1,Tx), H (B,Tx,enc)) -> (B,1,enc)` dan skor Luong `bmm(h_t (B,Ty,H), (W_a H)^T (B,H,Tx)) -> (B,Ty,Tx)`.
- Jebakan: **tidak broadcasting** (`bmm` dengan tensor 2D gagal: "batch2 must be a 3D tensor"); pakai `torch.matmul` untuk broadcasting. Lupa `unsqueeze(1)` pada α adalah bug paling umum.

**`torch.topk`** (torch 2.16.0+cpu; https://docs.pytorch.org/docs/stable/generated/torch.topk.html)
- Signature: `torch.topk(input, k, dim=None, largest=True, sorted=True, *, out=None) -> (Tensor, LongTensor)`.

| Parameter | Tipe | Default | Arti |
|---|---|---|---|
| `input` | Tensor | — | nilai, misalnya log-prob kandidat beam yang diratakan (B·V,) |
| `k` | int | — | jumlah elemen teratas |
| `dim` | int | None (= dimensi terakhir) | dimensi yang diurutkan |
| `largest` | bool | True | False = k terkecil |
| `sorted` | bool | True | urutkan hasil |
| `out` | tuple | None | buffer keluaran |
- Return: namedtuple `torch.return_types.topk(values, indices)`. Shape = input dengan `dim` diganti k.
- Jebakan: indeks elemen kembar "not guaranteed to be stable" (docstring). Untuk vektor uji beam, hindari peluang kembar. Indeks hasil perataan (B·V) harus dipecah dengan `// V` dan `% V`.

**`transformers.MarianMTModel`** (transformers 5.27.1; https://huggingface.co/docs/transformers/model_doc/marian)
- Konstruksi (nama parameter dari `inspect.signature`, transformers 5.27.1): `MarianMTModel.from_pretrained(pretrained_model_name_or_path, *model_args, config, cache_dir, ignore_mismatched_sizes, force_download, local_files_only, token, revision, use_safetensors, weights_only: bool = True, fusion_config, disable_mmap, **kwargs)`. Default selain `weights_only` tidak dicatat di sini. `attn_implementation` dan `dtype` **bukan** parameter eksplisit; keduanya diteruskan lewat `**kwargs`. Pemakaian di modul ini: `from_pretrained(NAME, revision="refs/pr/2", attn_implementation="eager")`.
- `forward(input_ids=None, attention_mask=None, decoder_input_ids=None, decoder_attention_mask=None, encoder_outputs=None, cache=None, inputs_embeds=None, decoder_inputs_embeds=None, labels=None, use_cache=None, **kwargs) -> Seq2SeqLMOutput` (signature hasil `inspect`). `output_attentions=True` diberikan lewat `**kwargs`.

| Parameter penting | Tipe | Default | Arti |
|---|---|---|---|
| `input_ids` | LongTensor (B, \(T_x\)) | None | token sumber, diakhiri `</s>` (id 0) |
| `attention_mask` | Tensor (B, \(T_x\)) | None | 1 = token, 0 = PAD |
| `decoder_input_ids` | LongTensor (B, \(T_y\)) | None | diawali `<pad>` (54.795 = `decoder_start_token_id`) |
| `labels` | LongTensor | None | bila diberikan, loss dihitung dan decoder_input_ids digeser otomatis |
| `output_attentions` (kwargs) | bool | False | mengisi `encoder_attentions`, `decoder_attentions`, `cross_attentions` |
- Return: `Seq2SeqLMOutput` dengan `logits` (B, \(T_y\), 54.796) dan `cross_attentions`: tuple 6 tensor (B, 8, \(T_y\), \(T_x\)).
- `generate(**batch)` tanpa argumen memakai `generation_config`: beam 6, `max_length` 512, `bad_words_ids` [[54795]], `renormalize_logits` true.
- Jebakan: (1) `pytorch_model.bin` di `main` gagal dimuat dengan default `weights_only=True` (`UnpicklingError`: "Cannot use weights_only=True with a checkpoint that is not in the zipfile format"). Pakai `revision="refs/pr/2"`, jangan `weights_only=False`. (2) Default attention bukan eager, sehingga peta attention kosong (FACTS §2); wajib `attn_implementation="eager"`. (3) Peringatan "Both max_new_tokens and max_length seem to have been set" tidak berbahaya. (4) Pesan symlink Windows saat unduh juga tidak berbahaya.

**`transformers.MarianTokenizer`** (transformers 5.27.1)
- Signature: `MarianTokenizer(source_spm, target_spm, vocab, target_vocab_file=None, source_lang=None, target_lang=None, unk_token='<unk>', eos_token='</s>', pad_token='<pad>', model_max_length=512, sp_model_kwargs=None, separate_vocabs=False, **kwargs)`. Biasanya dibuat dengan `from_pretrained(name, revision=...)`.

| Parameter | Tipe | Default | Arti |
|---|---|---|---|
| `source_spm`, `target_spm` | path | — | model SentencePiece sumber dan target |
| `vocab` | path | — | `vocab.json` bersama (54.796 entri) |
| `separate_vocabs` | bool | False | vocab terpisah untuk target (tidak untuk model ini) |
| `model_max_length` | int | 512 | batas panjang |
- MRO v5: `MarianTokenizer → PythonBackend → PreTrainedTokenizerBase` (nama baru untuk tokenizer "slow" berbasis sentencepiece; tidak ada versi fast).
- Pemakaian: `tok(list_kalimat, return_tensors="pt", padding=True)`; `tok.convert_ids_to_tokens(ids)` memberi subword dengan awalan "▁"; `tok.decode(ids, skip_special_tokens=True)`.
- Jebakan: peringatan "Recommended: pip install sacremoses" berarti normalisasi tanda baca Moses dilewati (fungsi identitas). Untuk kalimat ASCII sederhana tidak ada efeknya. `uv pip install --dry-run sacremoses` di venv bersama hanya menambah `sacremoses==0.2.0` tanpa mengubah paket lain, tetapi tidak wajib.

**`sacrebleu.corpus_bleu`** (sacrebleu 2.6.0, rilis 2026-01-12, Apache-2.0; https://github.com/mjpost/sacrebleu)
- Signature: `corpus_bleu(hypotheses: Sequence[str], references: Sequence[Sequence[str]], smooth_method='exp', smooth_value=None, force=False, lowercase=False, tokenize='13a', use_effective_order=False) -> BLEUScore`.

| Parameter | Tipe | Default | Arti |
|---|---|---|---|
| `hypotheses` | list[str] | — | satu string per kalimat (belum ditokenisasi) |
| `references` | list[list[str]] | — | **daftar aliran referensi**: `[[ref1_kal1, ref1_kal2, …], [ref2_kal1, …]]`, bukan per kalimat |
| `smooth_method` | str | `'exp'` | `'exp'`, `'floor'`, `'add-k'`, `'none'` |
| `lowercase` | bool | False | huruf besar-kecil dibedakan (signature `case:mixed`) |
| `tokenize` | str | `'13a'` | tokenizer WMT standar |
| `use_effective_order` | bool | False | untuk korpus biarkan False |
- Return: `BLEUScore` dengan `.score` (0–100), `.counts`, `.totals`, `.precisions`, `.bp`, `.sys_len`, `.ref_len`. `str()` mencetak "BLEU = 51.40 81.9/64.4/49.0/37.2 (BP = 0.923 …)".
- Signature reproduksibilitas: buat `bleu = sacrebleu.metrics.BLEU()`, panggil `bleu.corpus_score(hyps, [refs])`, lalu `bleu.get_signature()`. Memanggil `get_signature()` sebelum evaluasi memberi `ValueError: Number of references unknown`.
- Jebakan: format `references` (aliran, bukan per kalimat) paling sering salah. Untuk BLEU-n lain pakai kelas `BLEU(max_ngram_order=n)`.

**`sacrebleu.sentence_bleu`** (sacrebleu 2.6.0)
- Signature: `sentence_bleu(hypothesis: str, references: Sequence[str], smooth_method: str = 'exp', smooth_value: Optional[float] = None, lowercase: bool = False, tokenize='13a', use_effective_order: bool = True) -> BLEUScore`.

| Parameter | Tipe | Default | Arti |
|---|---|---|---|
| `hypothesis` | str | — | satu kalimat |
| `references` | list[str] | — | referensi untuk kalimat itu |
| `use_effective_order` | bool | **True** | berbeda dari `corpus_bleu` |
| lainnya | | sama dengan `corpus_bleu` | |
- Perilaku effective order (dibaca dari source `bleu.py` 2.6.0): orde efektif = orde n-gram tertinggi yang punya n-gram kandidat (total > 0), bukan "presisi > 0" seperti tersirat di docstring. Presisi nol diganti smoothing `exp`: \(100/(2^k\,\mathrm{total}_n)\).
- Jebakan: rata-rata `sentence_bleu` ≠ `corpus_bleu`. Memanggil `BLEU().sentence_score` tanpa `effective_order=True` memunculkan peringatan.

## 5. Angka penting & praktik industri

**Skala model NMT era 2014–2017 (sumber primer, dibuka 24 Des 2026).**

| Sistem | Tanggal arXiv | Ukuran | Hasil utama | Kondisi |
|---|---|---|---|---|
| Sutskever dkk. | Sep 2014 | LSTM 4 × 1000, 384 juta parameter | 34,81 BLEU (ensemble 5, beam 12) | WMT'14 en→fr, ntst14 |
| Bahdanau dkk. RNNsearch-50⋆ | Sep 2014 | GRU 1000, BiRNN, n′ 1000 | 28,45 BLEU (semua), 36,15 (tanpa UNK) | WMT'14 en→fr, test, model tunggal |
| Luong dkk. | Agu 2015 | LSTM bertumpuk + local-p | 25,9 BLEU (ensemble) | WMT'15 en→de |
| GNMT (Wu dkk.) | Sep 2016 | LSTM 8 + 8 layer, residual | −60% kesalahan vs sistem frasa (evaluasi manusia) | kalimat sederhana terisolasi |
| Transformer (Vaswani dkk.) | Jun 2017 | base 65 juta, big 213 juta (R01) | 28,4 (en→de), 41,8 (en→fr) | WMT 2014; 3,5 hari, 8 GPU |
| OPUS-MT id→en | rilis 2019-12-18 | 72,7 juta parameter | 47,7 BLEU, chr-F 0,647 | Tatoeba id→en (README) |

**Compute.** Bahdanau: tiap model ±108–252 jam pada satu GPU (TITAN BLACK atau Quadro K-6000, Tabel 2). Transformer big: 3,5 hari pada 8 GPU P100 (R01/FACTS-RISET).

**Lebar beam dalam praktik.**
- Sutskever: beam 2 memberi sebagian besar manfaat (34,50 vs 34,81 pada beam 12).
- GNMT: biasanya 8–12 hipotesis; 4 atau 2 "only slight negative effects".
- Koehn & Knowles: optimum tanpa normalisasi 4–30, dengan normalisasi 30–50 "in almost all cases", lalu turun lagi.
- MarianMT opus-mt-id-en: `num_beams` 6 di `generation_config`.
- Aturan praktis: untuk terjemahan, beam 4–8 dengan normalisasi panjang. Untuk chat LLM modern, sampling lebih umum (M26).

**Normalisasi panjang.** GNMT \(lp(Y) = ((5+|Y|)/6)^\alpha\): lp(1) = 1, lp(3) = 1,1884, lp(10) = 1,7329, lp(20) = 2,3544 untuk α = 0,6. Pembagi sederhana \(|Y|^\alpha\) dengan α 0,6–0,7 "usually found to be best" (GNMT §7). Pada GNMT Tabel 2, α = β = 0,2 memberi +1,1 BLEU (30,3 → 31,4) untuk model ML. Di transformers 5.27.1, `GenerationConfig()` kosong menyimpan `None` untuk `num_beams` dan `length_penalty`; nilai efektifnya ditentukan saat `generate` (rincian milik M26).

**BLEU.**
- Rentang di makalah 2014–2017 untuk en→fr: 26–42. Selisih antar-konfigurasi BLEU bisa mencapai 1,8 poin (Post 2018). Jangan membandingkan angka tanpa signature yang sama.
- Satu referensi vs banyak referensi: skor naik bila referensi bertambah (Papineni §3).
- Korpus mini kita (20 kalimat, 1 referensi buatan sendiri, opus-mt-id-en): BLEU 51,40 (beam 6), 53,28 (greedy), chrF2 72,57 (`sacrebleu.corpus_chrf`). Angka ini hanya untuk lab, bukan benchmark.
- Aturan praktis industri 2025–2026: BLEU/chrF masih dipakai sebagai uji regresi cepat dan pembanding sistem yang mirip. Keputusan kualitas memakai evaluasi manusia (ESA, MQM) atau metrik neural dan juri LLM. WMT 2025 memeringkat secara resmi dengan evaluasi manusia (§6). Selalu cantumkan signature sacreBLEU.

**Biaya inferensi aset (diukur di mesin pembuat, 24 Des 2026).** Memuat opus-mt-id-en dari cache: 7,2 detik. 20 kalimat × (generate beam 6 + greedy + forward dengan attention): 40,7 detik total dengan 4 thread saat CPU dipakai bersama agent lain, ±2 detik per kalimat. Berkas bobot safetensors 291 MB; cache HF untuk kedua revisi ±561 MB (`.bin` + `.safetensors`).

**Statistik cross-attention opus-mt-id-en (20 kalimat, 24 Des 2026).** Massa rata-rata ke `</s>` (rata-rata 8 head, tanpa baris terakhir): L1 0,496 · L2 0,368 · L3 0,245 · L4 0,344 · L5 0,334 · L6 0,422. Puncak rata-rata (max-prob) head 0 L6 = 0,741. Akurasi argmax terhadap 63 tautan emas: lihat §7.2.

## 6. Perkembangan terbaru 2025–2026

Modul ini bersifat sejarah dan fondasi, jadi bagian ini pendek. Yang relevan:

1. **WMT 2025 General MT** (Kocmi dkk., "Findings of the WMT25 General Machine Translation Shared Task: Time to Stop Evaluating on Easy Test Sets", ACL Anthology 2025.wmt-1.22, dibuka 24 Des 2026). Ada 30 pasangan bahasa; evaluasi manusia dilakukan untuk separuhnya, pada test set 4–5 domain. 60 sistem dinilai: 36 dari peserta dan 24 terjemahan yang dikumpulkan dari LLM dan layanan daring. Penilai profesional memakai protokol Error Span Annotation (ESA), kecuali dua pasangan yang memakai MQM. Test set sengaja dibuat sulit (difficulty sampling) dan berbentuk dokumen. Laporan peringkat awal otomatis (arXiv 2508.14909) memperingatkan bahwa peringkat resmi didasarkan pada evaluasi manusia. **Relevansi:** evaluasi terjemahan papan atas 2025 tidak lagi bersandar pada BLEU.
2. **WMT 2025 evaluasi otomatis** (Lavie dkk., "Findings of the WMT25 Shared Task on Automated Translation Evaluation Systems: Linguistic Diversity is Challenging and References Still Help", 2025.wmt-1.24). Task metrik dan quality estimation digabung. Detail metrik neural dan juri LLM milik M40.
3. **Toolchain.** sacrebleu 2.6.0 rilis 2026-01-12 (PyPI; sebelumnya 2.5.1, 2025-01-03). API `corpus_bleu`, `sentence_bleu`, dan kelas `BLEU` tidak berubah dibanding pola 2.x. transformers v5 (sejak 2026-01-26; venv 5.27.1) masih mendukung MarianMT. Tokenizer sentencepiece kini berkelas dasar `PythonBackend`. torch ≥ 2.6 memakai `weights_only=True` secara default, sehingga checkpoint `.bin` lama seperti opus-mt-id-en `main` tidak bisa dimuat tanpa safetensors (§4.5).
4. **Model terjemahan Indonesia→Inggris.** Pencarian 24 Des 2026 tidak menemukan rilis resmi Helsinki-NLP baru untuk id→en sesudah `opus-2019-12-18`. Yang ada adalah fine-tune komunitas tahun 2025 (misalnya repositori `dhintech/marian-tedtalks-id-en`) dengan kualitas dan lisensi yang belum diperiksa, sehingga tidak dipakai.
5. **Warisan attention 2014 di model 2026.** Pola query–key–value dan cross-attention decoder→encoder tetap hidup di model encoder–decoder (MarianMT yang dipakai lab ini) dan di modul visi–bahasa (M34). Beam search masih dipakai untuk terjemahan dan pengenalan suara, tetapi API LLM frontier 2026 umumnya tidak menyediakan beam (FACTS §4: parameter sampling dihapus; rinci di M26).

## 7. Spesifikasi lab interaktif

Semua data lab ada di sidecar `research/data/R09-seq2seq-attention.json`. RNG di browser memakai mulberry32 (`IMG.rng`, sama dengan `project/llm_mini/rng.py`). Angka Monte Carlo diberi toleransi karena urutan bilangan acak JavaScript tidak sama dengan numpy.

### 7.1 `lab-bottleneck` — Bottleneck Vektor Tetap (2D)

**Tujuan.** Pembaca melihat sendiri bahwa satu vektor berukuran tetap tidak bisa memuat sekuens yang makin panjang, sedangkan attention (membaca semua state) bisa. *Yang harus disadari:* tanpa attention akurasi runtuh begitu sekuens melebihi kapasitas vektor. Juga: attention tidak otomatis menggeneralisasi ke panjang yang tidak pernah dilatih.

**Dua mode.**
- **Mode A — "Rekaman GRU mainan" (default, label wajib: "rekaman smoke test 38 detik di CPU, bukan dilatih di browser").** Data `bottleneck_rekaman`: empat run (salin/balik × tanpa/dengan attention), GRU H = 32, E = 16, 8 simbol, panjang training 1–12, evaluasi greedy 200 sekuens per panjang 1–16. Model tanpa attention belum konvergen (loss masih 0,50 pada langkah 1000); tulis ini di bawah grafik.
- **Mode B — "Kapasitas satu vektor" (dihitung di browser, tanpa training).** Model linear yang menyimpan sekuens dalam satu vektor d dimensi.

**Algoritme Mode B (pseudo-code).**
```text
input: d (dimensi), V (jumlah simbol), Tmax, N (percobaan), seed
untuk T = 1..Tmax:
  benar = 0
  ulangi N kali:
    E[v] ~ N(0,1)^d lalu dinormalkan (v = 0..V-1)       # embedding simbol
    r_t ~ {-1,+1}^d seragam (t = 1..T)                   # kunci posisi acak
    x_t ~ seragam{0..V-1}
    c = Σ_t r_t ⊙ E[x_t]                                 # SATU vektor (bottleneck)
    untuk t: q = r_t ⊙ c ; pred = argmax_v E[v]·q ; benar += (pred == x_t)
  akurasi_tanpa[T] = benar / (N·T)
  akurasi_dengan[T] = 1                                   # decoder membaca h_t = r_t ⊙ E[x_t] satu per satu
```
Box–Muller dari `IMG.rng` untuk N(0,1). Kompleksitas O(Tmax²·N·d·V): untuk Tmax 32, N 300, d 64, V 8 sekitar 10⁸ operasi. Hitung bertahap per T dengan `requestAnimationFrame` atau Web Worker agar halaman tidak macet.

**Kontrol.** Mode (A/B). Mode A: tugas (salin | balik). Mode B: d ∈ {4, 8, 16, 32, 64} (default 16), V ∈ [2, 16] (default 8), Tmax ∈ [4, 32] (default 24), N ∈ {100, 300, 1000} (default 300), seed (default 1), tombol "hitung ulang".

**Visual.** Grafik garis 2D (`Plot`): sumbu x = panjang sekuens, sumbu y = akurasi per token 0–1. Kurva "tanpa attention" (oranye) dan "dengan attention" (biru); garis putus abu-abu = tebakan acak 1/V; bayangan vertikal = rentang panjang training (Mode A: 1–12). Panel kecil di samping memperlihatkan vektor c sebagai d batang, untuk menegaskan bahwa ukurannya tidak bertambah walaupun T bertambah. Tooltip menampilkan angka persis.

**Vektor uji (Mode A, data rekaman persis; akurasi per token).**

| Panjang | salin tanpa | salin dengan | balik tanpa | balik dengan |
|---|---|---|---|---|
| 1 | 1,0 | 1,0 | 1,0 | 1,0 |
| 4 | 0,975 | 1,0 | 0,9987 | 1,0 |
| 8 | 0,6662 | 0,9925 | 0,8206 | 0,9962 |
| 12 | 0,4437 | 0,985 | 0,5138 | 0,9808 |
| 14 | 0,3725 | 0,8979 | 0,4146 | 0,4175 |
| 16 | 0,3212 | 0,7859 | 0,3459 | 0,1978 |

Langkah training: salin tanpa 1153, salin dengan 1212, balik tanpa 1445, balik dengan 1269 (masing-masing 38 detik).

**Vektor uji (Mode B, V = 8, numpy 4000/1500 percobaan; toleransi JavaScript ±0,03 untuk N = 300).**

| d \ T | 1 | 2 | 4 | 8 | 12 | 16 | 24 | 32 |
|---|---|---|---|---|---|---|---|---|
| 8 | 1,0 | 0,792 | 0,517 | 0,368 | 0,307 | 0,279 | 0,245 | 0,227 |
| 16 | 1,0 | 0,970 | 0,720 | 0,500 | 0,412 | 0,360 | 0,306 | 0,276 |
| 32 | 1,0 | 0,999 | 0,902 | 0,682 | 0,560 | 0,488 | 0,403 | 0,358 |
| 64 | 1,0 | 1,0 | 0,987 | 0,872 | 0,750 | 0,666 | 0,553 | 0,482 |

**Kasus tepi.** T = 1 → selalu 1,0 (tanpa derau). V = 2 → batas bawah 0,5. d sangat besar (64) dan T kecil → nyaris 1,0: kapasitas cukup. Akurasi tidak pernah di bawah 1/V secara rata-rata. Pada Mode A, panjang 13–16 berada di luar training: tandai dengan arsiran dan teks "di luar panjang training".

**Opsi training live (prioritas 2, hanya bila `NN.rnn` dari FOUNDATION-SPEC §3.2 tersedia).** GRU H = 16, E = 8, 6 simbol, panjang 1–8, batch 16, Adam lr 0,01. Kecepatan di browser belum diukur. Bila lebih dari 20 detik, tetap pakai Mode A. Jangan menulis angka hasil browser di teks prosa.

### 7.2 `lab-alignment` — Matriks Alignment Terjemahan (2D, aset nyata)

**Tujuan.** Melihat matriks alignment nyata dari model terjemahan publik Indonesia→Inggris. *Yang harus disadari:* urutan kata yang berbeda antar bahasa terlihat sebagai pola di luar diagonal ("stasiun kereta terdekat" → "nearest train station", "nasi goreng" → "fried rice", "guru baru kami" → "our new teacher"). Catatan jujur wajib tampil di lab: "Ini cross-attention Transformer (MarianMT, data OPUS 2019), bukan attention RNN 2014. Bobotnya menunjukkan dari mana informasi diambil, bukan alignment pasti atau alasan model."

**Data.** Aset `marian-align` dibuat builder dengan `code/ekstrak_alignment.py` (resep §4.4). Prototipe lengkap ada di sidecar `marian_align`: 20 pasangan, masing-masing berisi `src`, `ref` (referensi Inggris buatan sendiri), `hyp` (beam 6), `hyp_greedy`, `src_words`, `tgt_words`, `l6h0` (matriks kata L6-head0), dan `layers_avg` (6 matriks rata-rata 8 head). Perkiraan ukuran aset sebagai skrip JS ±57 KB (≤ 1,5 MB). Satu dataset lagi, `marian_layer_eval`, berisi akurasi per layer untuk panel penjelasan.

**Resep (dicek).**
1. `MarianTokenizer`/`MarianMTModel.from_pretrained("Helsinki-NLP/opus-mt-id-en", revision="refs/pr/2", attn_implementation="eager")`.
2. `generate(num_beams=6, max_new_tokens=48)` → g (diawali `<pad>` = decoder start).
3. `model(**batch, decoder_input_ids=g, output_attentions=True)` → `cross_attentions` (6 × (1, 8, \(T_y\), \(T_x\))).
4. Baris posisi t dipakai untuk token g[t+1]: baris terakhir (input `</s>`) dibuang, dan matriks diberi label token keluaran g[1:].
5. Gabung subword: token berawalan "▁" memulai kata; tanda baca `. , ? ! : ; "` berdiri sendiri; token lain, termasuk `'`, menempel ke kata sebelumnya ("don" + "'" + "t" → "don't"). Kolom dijumlah per kata sumber, baris dirata-rata per kata target.
6. Simpan `l6h0 = ca[5, 0]` (head guided alignment) dan `layers_avg[l] = ca[l].mean(head)`, dibulatkan 3 desimal. Simpan `</s>` sebagai kolom terakhir dan baris terakhir.
7. NOTICE: model, commit, lisensi ganda (Apache-2.0 di kartu HF; CC-BY 4.0 menurut README OPUS-MT-train), atribusi Tiedemann & Thottingal (2020), tanggal, dan resep.

**Mengapa L6-head0.** OPUS-MT opus-mt-id-en dilatih sebagai "transformer-align". Di kode Marian (`src/models/transformer.h`), guided alignment memakai attention "of one head of the last layer" (opsi `transformer-guided-alignment-layer`, default `last`), dan fungsi `collectOneHead` mengambil head pertama ("this is arbitrary"). Bahwa model ini dilatih dengan pengaturan default itu adalah dugaan yang didukung data: L6-head0 paling tajam dan paling akurat (tabel di bawah).

**Akurasi argmax terhadap 63 tautan alignment emas buatan tangan (9 kalimat, tanpa `</s>`).**

| Pilihan | Baris → token keluaran | Baris → token masukan decoder |
|---|---|---|
| L1 rata-rata head | 0,175 | 0,984 |
| L2 | 0,206 | 0,984 |
| L3 | 0,238 | 0,968 |
| L4 | 0,762 | 0,365 |
| L5 | 0,810 | 0,222 |
| L6 | 0,889 | 0,206 |
| **L6 head 0** | **0,905** | — |
| L5 head 7 | 0,841 | — |

Layer bawah menyelaraskan kata yang **baru saja ditulis**, layer atas kata yang **akan ditulis**. Bila pengguna memilih L1–L3 di lab, polanya tampak "bergeser satu baris". Tulis penjelasan ini di panel. Koehn & Knowles (2017, Gambar 9) melaporkan alignment Jerman→Inggris yang "off by one position".

**Kontrol.** Pilih kalimat (20); sumber matriks: L6-head0 (default) | rata-rata L6 | L1…L6; kotak centang "tampilkan `</s>`" (default mati; bila mati, baris dinormalkan ulang atas kolom kata); kotak centang "tampilkan terjemahan greedy dan referensi".

**Visual.** Heatmap (`Plot.matrix`): kolom = kata sumber (atas), baris = kata keluaran (kiri), intensitas 0–1 dengan skala warna sekuensial. Mengarahkan kursor ke kata keluaran menyorot barisnya dan menggambar busur dari kata itu ke kata sumber dengan tebal ∝ bobot (tampilan dua baris kalimat di atas heatmap). Di bawah matriks: kalimat sumber, terjemahan model, referensi, dan lencana "terjemahan salah" untuk kalimat 4, 8, 12 bila builder ingin menyorot kesalahan.

**Vektor uji (L6-head0, kolom termasuk `</s>`, 3 desimal).**

| Kalimat | Baris | Kolom | Nilai |
|---|---|---|---|
| 1 "Kucing hitam itu tidur di dapur." | black | hitam | 0,956 |
| 1 | cat | Kucing | 0,969 |
| 1 | The | Kucing / hitam / itu | 0,416 / 0,204 / 0,232 |
| 10 "Di mana stasiun kereta terdekat?" | nearest | terdekat | 0,817 |
| 10 | train | kereta | 0,923 |
| 10 | station | stasiun | 0,873 |
| 8 "Buku itu dibaca oleh Dewi." | goddess | Dewi | 0,939 |
| 8 | It | Buku / itu | 0,480 / 0,353 |

Normalisasi ulang tanpa `</s>`: baris "black" kalimat 1 → 0,956 / (1 − 0,001) = 0,957.

**Kasus tepi.** Baris `</s>` hampir rata (±0,11–0,16 per kolom); sembunyikan secara default. Kata target hasil gabungan ("Where's", "don't", "dog's") adalah rata-rata baris subword-nya. Kalimat 12 "Pintu rumah itu berwarna merah." → "The door was red.": kata "rumah" hilang dari terjemahan, sehingga kolomnya redup di semua baris. Ini contoh bagus bahwa attention tidak menjamin cakupan (bandingkan coverage penalty GNMT).

### 7.3 `lab-attention-aditif` — Kalkulator Attention Bahdanau & Luong (2D)

**Tujuan.** Menghitung skor → softmax → context vector langkah demi langkah untuk empat jenis skor: aditif (Bahdanau), dot, general, concat (Luong). *Yang harus disadari:* semua jenis skor berbagi kerangka yang sama. Concat = aditif bila \(W_a = [W \mid U]\). Hanya fungsi skornya yang berbeda.

**Data.** Default = contoh tangan §2.3. Semua angka bisa diedit: 3 state encoder 2D (tombol tambah sampai 5), state decoder 2D, \(W_a\), \(U_a\) (2×2), \(v_a\) (2), \(W_{general}\) (2×2).

**Algoritme.**
```text
aditif : e_j = v·tanh(W s + U h_j)
dot    : e_j = s·h_j
general: e_j = s·(W_g h_j)
concat : e_j = v·tanh(W_c [s; h_j]),  W_c = [W | U] (default, bisa diedit 2×4)
alpha  = softmax(e) (kurangi max dulu); c = Σ alpha_j h_j
```

**Kontrol.** Jenis skor (4 tombol); sel-sel matriks dan vektor (input angka, langkah 0,1); tombol "langkah berikut" untuk membuka perhitungan satu baris demi satu baris; tombol "reset ke contoh tangan".

**Visual.** Kiri: tabel perhitungan (W s, U h_j, z_j, tanh z_j, e_j, exp, α_j). Kanan: bidang 2D dengan panah h₁…h₃ (abu-abu, tebal ∝ α), panah s (merah), dan titik c (biru) yang selalu berada di dalam selimut cembung (convex hull) h_j. Di bawah: batang α untuk keempat jenis skor berdampingan, agar perbedaannya langsung terlihat.

**Vektor uji** (h = (1,0), (0,1), (1,1); s = (0,5; −1); W = I; U = diag(2,1); v = (1,−1); \(W_g\) = [[1; 0,5], [0; 2]]):

| Skor | e | α | c |
|---|---|---|---|
| aditif | (1,7482; 0,4621; 0,9866) | (0,5736; 0,1585; 0,2678) | (0,8415; 0,4264) |
| dot | (0,5; −1; −0,5) | (0,6285; 0,1402; 0,2312) | (0,8598; 0,3715) |
| general | (0,5; −1,75; −1,25) | (0,7818; 0,0824; 0,1358) | (0,9176; 0,2182) |
| concat (\(W_c = [W\mid U]\)) | (1,7482; 0,4621; 0,9866) | (0,5736; 0,1585; 0,2678) | (0,8415; 0,4264) |

Uji tambahan: s = (0, 0) dengan dot → e = (0, 0, 0) → α = (⅓, ⅓, ⅓) → c = (0,6667; 0,6667). s = (5, −10) dengan dot → e = (5, −10, −5) → α ≈ (0,99995; 0,0000003; 0,0000454): nyaris one-hot.

**Kasus tepi.** Dimensi s ≠ dimensi h: dot tidak terdefinisi, jadi nonaktifkan tombol dot dan tampilkan pesan. Skor sangat besar: softmax harus stabil (kurangi maksimum). α selalu berjumlah 1; tampilkan jumlahnya.

### 7.4 `lab-kernel-attention` — Attention sebagai Rata-rata Berbobot (2D)

**Tujuan.** *Yang harus disadari:* attention adalah rata-rata berbobot yang bobotnya bergantung pada kemiripan query dengan key. σ (ketajaman) menggeser perilaku dari lookup keras (tetangga terdekat) ke rata-rata biasa.

**Data.** Default 5 titik (1, 1), (2, 3), (3, 2), (4, 5), (5, 4); titik bisa diseret dan ditambah (maks. 12). Preset "data berderau": 30 titik dari y = sin(x) + derau (seed tetap).

**Algoritme.** Untuk query q: skor_i = −(q − x_i)²/(2σ²); w = softmax(skor) (kurangi maks); ŷ = Σ w_i y_i. Kurva ŷ(x) dihitung pada 200 titik grid. Mode alternatif "dot + bias": skor_i = q·x_i/σ² − x_i²/(2σ²), yang harus menghasilkan bobot identik (selisih < 10⁻¹²). Mode "dot saja" (tanpa bias −x_i²/2σ²) memperlihatkan bahwa key bernorma besar menyedot bobot. Dasarnya penurunan di D2L §10.2.1 "Dot-Product Attention": \(-\tfrac12\|q-k_i\|^2 = q^\top k_i - \tfrac12\|k_i\|^2 - \tfrac12\|q\|^2\). Tanpa suku \(-\tfrac12\|k_i\|^2\), key yang lebih besar (untuk q > 0) selalu mendapat skor lebih tinggi.

**Kontrol.** Slider query q ∈ [0, 6] (default 2,6); slider σ log-skala ∈ [0,05; 5] (default 0,5) plus tombol "σ = 100"; mode skor (Gaussian | dot+bias | dot saja).

**Visual.** Scatter titik (ukuran ∝ bobot saat ini), kurva ŷ(x) (biru), garis vertikal di q, titik prediksi ŷ(q) (merah), dan di bawahnya batang bobot w_i yang berjumlah 1. Label: "query = q, key = x_i, value = y_i".

**Vektor uji.**

| q | σ | bobot | ŷ |
|---|---|---|---|
| 2,6 | 0,5 | (0,0048; 0,3929; 0,5862; 0,0160; 0,0000) | 2,4362 |
| 2,6 | 1,0 | (0,1127; 0,3385; 0,3741; 0,1521; 0,0227) | 2,7275 |
| 2,6 | 0,1 | (0; 0; 1; 0; 0) | 2,0000 |
| 2,6 | 100 | (0,2; 0,2; 0,2; 0,2; 0,2) | 3,0000 |
| 4,5 | 0,5 | (0; 0; 0,0091; 0,4955; 0,4955) | 4,4773 |

**Kasus tepi.** σ sangat kecil: tanpa pengurangan maksimum, exp(−128) underflow ke 0 dan 0/0 = NaN. Query tepat di tengah dua titik: bobot terbagi rata. Satu titik saja: ŷ = y₁ untuk semua σ.

### 7.5 `lab-beam-search-3d` — Pohon Beam Search (3D)

**Tujuan.** *Yang harus disadari:* greedy bisa melewatkan kalimat terbaik, dan beam tanpa normalisasi panjang menyukai kalimat pendek. Beam yang lebih lebar bahkan bisa menemukan keluaran kosong.

**Data.** Model mainan `beam_toy` (token a, b, `</s>`; panjang maks 3 termasuk `</s>`):

| Prefiks | P(a) | P(b) | P(`</s>`) |
|---|---|---|---|
| `<s>` | 0,45 | 0,30 | 0,25 |
| a | 0,35 | 0,25 | 0,40 |
| b | 0,80 | 0,10 | 0,10 |
| a a | 0,25 | 0,25 | 0,50 |
| a b | 0,20 | 0,20 | 0,60 |
| b a | 0,05 | 0,05 | 0,90 |
| b b | 0,25 | 0,25 | 0,50 |

Pada langkah 3 hanya `</s>` yang sah; cabang lain digambar redup dengan label "melewati panjang maks". Mode opsional "pohon acak": V = 3–4, kedalaman 4–5, logit N(0, 1,5²) dari `IMG.rng` (seed bisa diatur), softmax per simpul. Mode ini tanpa vektor uji, tetapi invarian berikut harus berlaku: B ≥ jumlah daun = hasil menyeluruh.

**Algoritme (persis §4.2).** Hipotesis aktif diurutkan menurut log-prob mentah. Ambil B teratas dari semua perluasan. Yang berakhir `</s>` dipindah ke daftar selesai sehingga beam menyusut. Pemenang = skor ternormalisasi tertinggi di daftar selesai. Normalisasi: tanpa | \(|Y|^\alpha\) | GNMT \(((5+|Y|)/6)^\alpha\); |Y| menghitung `</s>`. Pencarian menyeluruh = enumerasi semua daun sah.

**Kontrol.** Lebar beam B ∈ {1, 2, 3, 4} (default 2); jenis normalisasi (default tanpa); α ∈ [0; 1,5] langkah 0,05 (default 0,6); tombol "langkah" (animasi per kedalaman); kotak centang "tampilkan semua skor".

**Visual 3D (`V3.tree`).** Akar di atas; kedalaman = sumbu vertikal (langkah 0–3); cabang = token (a kiri, b tengah, `</s>` kanan). Tebal tabung ∝ P(token | prefiks). Label simpul = token dan peluang kumulatif. Warna: jalur greedy oranye, hipotesis di dalam beam biru, pemenang beam biru tebal bercahaya, optimum menyeluruh (menurut normalisasi terpilih) hijau, simpul terpangkas abu-abu transparan. Hipotesis selesai digambar sebagai bola di ujung cabang dengan label skor. Panel 2D di samping: tabel kandidat per langkah (seperti keluaran §4.2).

**Vektor uji.**

| Normalisasi | B = 1 | B = 2 | B = 3 | Menyeluruh |
|---|---|---|---|---|
| tanpa | a `</s>` (0,18) | b a `</s>` (0,216) | `</s>` (0,25) | `</s>` (0,25) |
| \(|Y|^1\) | a `</s>` (−0,8574) | b a `</s>` (−0,5108) | b a `</s>` (−0,5108) | b a `</s>` |
| GNMT α = 0,6 | a `</s>` (−1,5633) | b a `</s>` (−1,2895) | b a `</s>` (−1,2895) | b a `</s>` |
| GNMT α = 0,2 | a `</s>` (−1,6627) | b a `</s>` (−1,4468) | `</s>` (−1,3863) | `</s>` |
| GNMT α = 1,0 | a `</s>` (−1,4698) | b a `</s>` (−1,1494) | b a `</s>` (−1,1494) | b a `</s>` |

Ambang GNMT tempat "b a `</s>`" mulai mengalahkan "`</s>`": α* = 0,3485 (geser slider melewati 0,35 dan pemenang B = 3 berubah).

**Kasus tepi.** B = 1 = greedy. B ≥ 3 pada model ini = menyeluruh. Normalisasi tidak mengubah greedy (hanya satu kandidat selesai). Peluang kembar dihindari, karena urutan tie berbeda antar-implementasi (lihat jebakan `torch.topk`).

### 7.6 `lab-bleu` — BLEU Langkah demi Langkah (2D)

**Tujuan.** Menghitung BLEU dengan tangan dan merasakan kelemahannya: sinonim dihukum, makna tidak diukur, kalimat pendek dihukum BP.

**Data.** Preset: delapan vektor uji `bleu_uji` + 20 pasangan aset (`hyp` vs `ref`) dari `marian_align`. Pengguna bisa mengedit kandidat dan sampai 3 referensi.

**Algoritme.** `TXT.bleu(cand, refs, opts)` harus meniru sacreBLEU 2.6.0 persis: tokenisasi 13a (empat regex §4.3), presisi terpotong per n, panjang referensi terdekat (seri → yang lebih pendek), BP = 1 bila c ≥ r dan exp(1 − r/c) bila c < r (c = 0 → 0), smoothing `exp`, dan effective order untuk mode kalimat. Mode korpus menjumlahkan count, total, c, dan r sebelum menghitung.

**Kontrol.** n maks ∈ {1, 2, 3, 4} (default 4); lowercase (default mati); tokenisasi 13a | spasi saja; smoothing exp | none; mode kalimat | korpus (preset 20 kalimat).

**Visual.** Baris token kandidat dan referensi (`Plot.tokens`). n-gram yang cocok diwarnai sama, dan n-gram yang terpotong (melebihi jumlah di referensi) diberi garis coret. Tabel per n: cocok/total dan p_n. Lalu BP dengan rumusnya, rata-rata geometrik, skor akhir, dan string signature ala sacreBLEU (`nrefs:1|case:mixed|eff:yes|tok:13a|smooth:exp|version:2.6.0`, nilai `eff` mengikuti mode).

**Vektor uji (sacrebleu 2.6.0, mode kalimat, effective order).**

| Kasus | Kandidat | Referensi | count/total | BP | BLEU |
|---|---|---|---|---|---|
| BLEU-2 | The black cat sleeps in the kitchen. | The black cat is sleeping in the kitchen. | 7/8, 5/7 | 0,8825 | 69,7675 |
| BLEU-4 | (sama) | (sama) | 7/8, 5/7, 3/6, 1/5 | 0,8825 | 44,1248 |
| sinonim | Mom cooked fried rice for us. | Mother cooked fried rice for us. | 6/7, 5/6, 4/5, 3/4 | 1 | 80,9107 |
| salah makna | It was read by a goddess. | The book was read by Dewi. | 4/7, 2/6, 1/5, 0/4 | 1 | 26,2691 |
| clipping Papineni | the the the the the the the | the cat is on the mat · there is a cat on the mat | 2/7, 0/6, 0/5, 0/4 | 1 | 7,8098 |
| pendek | The cat sleeps. | The black cat is sleeping in the kitchen. | 3/4, 0/3, 0/2, 0/1 | 0,2865 | 6,0230 |
| identik | They went to the beach yesterday. | (sama) | penuh | 1 | 100 |

Mode korpus 20 kalimat: 51,4037 (beam 6), 53,2787 (greedy); presisi 81,9/64,4/49,0/37,2; BP 0,923; hyp_len 138, ref_len 149.

**Kasus tepi.** Kandidat kosong → 0. Kandidat lebih pendek dari n → orde efektif turun (mode kalimat). Tidak ada unigram yang cocok → 0 (sacreBLEU berhenti lebih awal). "don't" tidak dipecah oleh 13a (apostrof tidak termasuk kelas regex). Angka desimal "3.5" tidak dipecah, tetapi "3.5-km" menjadi "3.5 - km".

## 8. Spesifikasi gambar, diagram & storyboard video

Semua gambar digambar ulang sebagai SVG sendiri. Tidak ada gambar paper yang disalin.

**G1 — Encoder–decoder dengan satu vektor bottleneck.** Kiri: 6 kotak GRU encoder berderet, masukan di bawahnya "Kucing · hitam · itu · tidur · di · dapur", panah horizontal antarstate. State terakhir mengalir ke satu kotak sempit bertanda **c** (warna mencolok, label "32 angka untuk seluruh kalimat"). Kanan: kotak decoder dengan masukan `<s>` The black cat … dan keluaran The black cat sleeps in the kitchen `</s>`; c masuk ke state awal decoder (Sutskever) atau ke setiap langkah (Cho). Catatan kecil: "teacher forcing saat training: masukan decoder = token benar". Sitasi: "diadaptasi dari Sutskever dkk. 2014, Gambar 1, dan Cho dkk. 2014a".

**G2 — Attention Bahdanau: decoder melihat semua anotasi.** Bawah: BiRNN (panah maju dan mundur) menghasilkan h₁…h₆; tiap h_j digambar sebagai pasangan setengah kotak (→h_j | ←h_j). Atas: decoder pada langkah i dengan s_{i−1} → kotak "skor e_ij = vᵀ tanh(W s + U h_j)" → softmax → α_i1…α_i6 (garis dari tiap h_j ke titik jumlah, tebal ∝ α) → c_i → s_i → y_i. Pakai angka contoh: α untuk kata "black" diambil dari baris L6-head0 kalimat 1 (hitam 0,956), dengan label "angka contoh dari model Transformer, ilustrasi". Sitasi: "diadaptasi dari Bahdanau dkk. 2014, Gambar 1".

**G3 — Contoh matriks alignment.** Heatmap statis kalimat 10 (Di mana stasiun kereta terdekat? → Where's the nearest train station?) dari `l6h0`, kolom `</s>` disembunyikan. Panah anotasi menunjuk blok anti-diagonal "stasiun kereta terdekat ↔ nearest train station". Panel kedua opsional: kalimat 9 (nasi goreng → fried rice). Caption: "Cross-attention MarianMT opus-mt-id-en (layer 6, head 0), inferensi CPU 24 Des 2026. Bukan RNN 2014."

**G4 — Kamus keras vs kamus lunak.** Kiri: tabel `dict` dengan 4 baris key → value ("kucing" → vektor value kucing, …); query "kucing" menunjuk tepat satu baris (bobot 1, 0, 0, 0), dan query "kucin" (typo) gagal ("KeyError"). Kanan: tabel yang sama, tetapi query adalah vektor; garis ke semua key dengan bobot softmax (0,62; 0,21; 0,12; 0,05) dan keluaran = jumlah berbobot value. Label besar: query, key, value. Baris bawah: tiga cara pandang dalam satu rumus \(\sum_i \mathrm{softmax}_i(\mathrm{skor}(q,k_i))\,v_i\) dengan tiga pemetaan: alignment (q = state decoder, k = v = h_j), kamus (q, k, v), Nadaraya–Watson (q = x, k = x_i, v = y_i). Angka bobot di sisi kanan bersifat ilustratif dan diberi label demikian.

**G5 — Beam search dua langkah.** Pohon mainan §7.5 sampai kedalaman 2 (akar → a 0,45 | b 0,30 | `</s>` 0,25 → 6 cucu bernilai kumulatif). Lingkaran biru = 2 hipotesis yang dipertahankan per langkah (B = 2); jalur greedy oranye (a → `</s>`). Kotak samping: "B = 2 menemukan b a `</s>` (0,216) > greedy a `</s>` (0,18); B = 3 menemukan `</s>` (0,25): keluaran kosong". Sitasi: buatan sendiri (model mainan).

**G6 — Garis waktu 2013–2017.** Sumbu waktu bulanan dari Agu 2013 sampai Jun 2017 dengan 16 titik dari sidecar `garis_waktu` (tanggal arXiv v1). Item ke-17 di sidecar, BLEU (Papineni dkk., Jul 2002), berada di luar sumbu: tampilkan sebagai catatan kecil di tepi kiri, bukan sebagai titik. Tiga jalur warna: "seq2seq & RNN" (Cho 2014a dan 2014b, Sutskever, Bengio [scheduled sampling], Ranzato, GNMT), "attention" (Graves, Bahdanau, NTM, Xu, Vinyals, Luong, Cheng, Parikh), "tanpa rekurensi" (Parikh, ConvS2S, Transformer). Label tebal untuk empat tonggak spesifikasi: seq2seq (Sep 2014) → attention (1 Sep 2014) → GNMT (26 Sep 2016) → Transformer (12 Jun 2017). Anotasi "2 tahun 9 bulan" di antara Bahdanau dan Vaswani.

**G7 — Tabel banding attention RNN vs self-attention.** Tabel §2.8 sebagai grafik bergaya: dua kolom berikon (rantai RNN vs graf penuh), baris dengan tanda ✓/✗/↻ untuk dipertahankan/dibuang/diubah. Tautan ke M10 (scaled dot-product, multi-head) dan M11 (posisi).

**Storyboard `v-attention-lahir` — "Dari bottleneck ke soft alignment" (90 detik, tanpa suara, teks di layar bahasa Indonesia).**

| # | Durasi | Visual | Teks di layar | Data |
|---|---|---|---|---|
| 1 | 0–10 s | Kalimat "Kucing hitam itu tidur di dapur." diketik; RNN encoder menelan kata satu per satu, lalu semuanya dipadatkan menjadi satu kotak kecil c | "2014: mesin penerjemah neural meringkas kalimat menjadi satu vektor." | G1 |
| 2 | 10–25 s | Kalimat makin panjang (6 → 20 → 50 kata) masuk ke kotak c yang ukurannya tetap; kata-kata "tumpah"; grafik BLEU vs panjang menggambar diri (RNNenc-30 merosot) | "Semakin panjang kalimat, semakin banyak yang hilang." | `bahdanau_fig2` (RNNenc-30: 21,7 → 3,3) |
| 3 | 25–40 s | Kotak c pecah menjadi 6 kotak h₁…h₆ yang tetap tersimpan; decoder muncul dengan lampu sorot | "Ide Bahdanau, Cho & Bengio: simpan semua state, biarkan decoder memilih." | G2 |
| 4 | 40–55 s | Saat decoder menulis "black", sorotan menyala paling terang di "hitam"; angka α muncul (skor → softmax) | "Skor → softmax → rata-rata berbobot = context vector." | contoh tangan α = (0,57; 0,16; 0,27) |
| 5 | 55–70 s | Setiap kata keluaran menyalakan baris; baris-baris menyusun matriks alignment; blok anti-diagonal "nearest train station" berkedip | "Bobotnya membentuk peta alignment: urutan kata yang berbeda terlihat di luar diagonal." | `marian_align` kalimat 10 |
| 6 | 70–80 s | Grafik Gambar 2: kurva RNNsearch-50 tetap datar sampai panjang 59 | "Dengan attention, kalimat 50 kata tidak lagi runtuh." | RNNsearch-50: 26,3 → 26,2 |
| 7 | 80–90 s | Garis waktu: 1 Sep 2014 → 12 Jun 2017, rantai RNN memudar dan attention tersisa | "Tiga tahun kemudian: 'Attention Is All You Need' membuang rekurensinya. Attention tetap tinggal." | G6 |

## 9. Kesalahan umum, miskonsepsi & tips debugging

**Miskonsepsi wajib (dari spesifikasi) beserta bantahan berbukti.**
1. **"Attention ditemukan oleh paper Transformer."** Bahdanau dkk. submit 1 Sep 2014; Vaswani dkk. 12 Jun 2017. Abstrak Transformer sendiri menyebut model terbaik saat itu "connect the encoder and decoder through an attention mechanism". Pendahulu berbasis lokasi sudah ada sejak Graves (2013). Yang baru di 2017: membuang rekurensi dan konvolusi.
2. **"Bobot attention menjelaskan alasan model."** Bobot menunjukkan aliran informasi, bukan sebab. Jain & Wallace (2019): bobot sering tidak berkorelasi dengan ukuran kepentingan berbasis gradien, dan distribusi attention yang sangat berbeda bisa memberi prediksi setara. Wiegreffe & Pinter (2019): tergantung definisi penjelasan, dan butuh uji yang tepat. Data kita: "goddess" ↔ "Dewi" (0,939). Alignment-nya rapi, tetapi terjemahannya salah, dan bobot tidak memberi tahu *mengapa* model memilih "goddess".
3. **"Beam yang lebih lebar selalu menghasilkan terjemahan lebih baik."** Model mainan: B = 3 memilih keluaran kosong. Koehn & Knowles (2017): kualitas turun melewati beam optimal karena terjemahan memendek. Stahlberg & Byrne (2019): > 50% kalimat punya skor terbaik global pada terjemahan kosong. BLEU 20 kalimat kita: greedy 53,28 > beam 6 51,40.
4. **"BLEU tinggi berarti terjemahannya benar."** "It was read by a goddess." = 26,27 vs "My home is near school." = 20,55. Callison-Burch dkk. (2006) meninjau ulang peran BLEU. GNMT: kenaikan BLEU dari RL tidak tampak di evaluasi manusia. WMT 2025 memeringkat dengan evaluasi manusia.

**Miskonsepsi tambahan.**
5. "Attention membuat RNN lebih cepat." Justru menambah \(T_x\times T_y\) skor. Kecepatan baru datang ketika rekurensi dibuang (ConvS2S, Transformer).
6. "Context vector sama untuk semua langkah." Pada seq2seq polos ya (satu c). Pada attention, \(c_i\) berbeda di setiap langkah i. Itulah intinya.
7. "Softmax attention memilih satu kata." Ia memberi bobot ke semua kata. Hanya bila skornya sangat timpang hasilnya mendekati one-hot (σ kecil di lab kernel).
8. "Seq2seq tanpa attention tidak bisa menerjemahkan kalimat panjang sama sekali." Sutskever dkk. melakukannya dengan model besar dan pembalikan sumber. Bottleneck adalah soal kapasitas dan optimasi.
9. "Peta attention = alignment kata." Koehn & Knowles (2017 §3.5): attention punya peran lebih luas dan kadang meleset satu posisi. Data kita: layer 1–3 opus-mt-id-en selaras dengan kata masukan decoder, bukan kata keluaran.
10. "Concat Luong berbeda dari aditif Bahdanau." Bentuk fungsinya sama. Bedanya state yang dipakai (\(h_t\) vs \(s_{i-1}\)) dan arsitektur di sekitarnya.

**Tips debugging untuk builder dan pembaca.**
- **Peta attention kosong atau `None`** di transformers v5: model dimuat tanpa `attn_implementation="eager"` (FACTS §2).
- **`UnpicklingError` saat memuat opus-mt-id-en:** cabang `main` hanya punya `.bin` lama. Pakai `revision="refs/pr/2"`. Jangan memakai `weights_only=False`, karena memuat pickle berarti menjalankan kode dari berkas.
- **Bobot attention tidak berjumlah 1 atau ada bobot pada PAD:** mask belum diterapkan sebelum softmax. Isi `-inf` (atau −1e9), jangan 0.
- **Shape error di `torch.bmm`:** α harus (B, 1, \(T_x\)) (pakai `unsqueeze(1)`), H harus (B, \(T_x\), d). `bmm` tidak broadcasting.
- **Peta alignment "meleset satu baris":** salah konvensi. Baris posisi decoder t (masukan g[t]) dipakai untuk token g[t+1]. Atau memang layer bawah: periksa layer yang dipilih.
- **Kolom `</s>` menyedot bobot (0,3–0,5):** normal untuk Transformer (sink). Sembunyikan dan normalkan ulang untuk tampilan, tetapi sebutkan di teks.
- **BLEU berbeda dari makalah:** periksa tokenisasi, huruf besar-kecil, jumlah referensi, dan format `references` (`corpus_bleu` menerima daftar **aliran** referensi). Cetak signature.
- **`sentence_bleu` rata-rata ≠ `corpus_bleu`:** memang berbeda. Korpus menjumlahkan count dulu, dan defaultnya berbeda (`use_effective_order` True vs False).
- **Beam search tidak pernah berhenti:** hipotesis `</s>` tidak dikeluarkan dari beam, atau tidak ada batas panjang.
- **Beam memilih keluaran kosong atau sangat pendek:** tambahkan normalisasi panjang (α ≈ 0,6 untuk GNMT lp) atau panjang minimum.
- **Hasil `torch.topk` berbeda antar-run untuk nilai kembar:** dokumentasi menyatakan indeks untuk nilai kembar tidak stabil. Hindari nilai kembar di vektor uji, atau urutkan ulang secara deterministik.
- **Training mainan lambat di CPU:** untuk model ≤ 30 ribu parameter, `torch.set_num_threads(1)` lebih cepat (terukur 2× di mesin ini). Buat batch secara vektor, bukan loop Python per sampel.

## 10. Bank soal kuis

Format: pertanyaan · opsi A–D · indeks jawaban (0-based) · penjelasan. Soal 1–7 adalah soal hitungan.

1. Skor attention aditif untuk tiga anotasi adalah e = (1,7482; 0,4621; 0,9866). Berapa bobot α₁ setelah softmax?
   - A. 0,3333 · B. 0,5736 · C. 0,6285 · D. 0,7818
   - **Jawaban: 1 (B).** exp(e) = (5,744; 1,587; 2,682), jumlah 10,013, sehingga α₁ = 5,744/10,013 = 0,5736. Opsi C dan D adalah α₁ untuk skor dot dan general pada vektor yang sama.

2. Kandidat terjemahan punya 8 token, dan panjang referensi terdekat 10 token. Berapa brevity penalty BLEU?
   - A. 0,7788 · B. 0,8000 · C. 0,8825 · D. 1,0000
   - **Jawaban: 0 (A).** c ≤ r, sehingga BP = e^(1 − r/c) = e^(1 − 10/8) = e^(−0,25) = 0,7788. Rasio 8/10 = 0,8 bukan rumusnya, dan 0,8825 adalah BP untuk r = 9.

3. Kandidat "the the the the the the the" dengan referensi "the cat is on the mat" dan "there is a cat on the mat". Berapa presisi unigram terpotong?
   - A. 7/7 · B. 2/6 · C. 1/7 · D. 2/7
   - **Jawaban: 3 (D).** "the" muncul paling banyak 2 kali dalam satu referensi, jadi hitungannya dipotong menjadi 2. Penyebutnya tetap 7 unigram kandidat. Ini contoh asli Papineni dkk. (2002).

4. Pada model mainan §7.5 (langkah 1: a 0,45; b 0,30; `</s>` 0,25), beam search lebar 2 **tanpa** normalisasi panjang memilih kalimat apa?
   - A. a `</s>` · B. `</s>` · C. b a `</s>` · D. a a `</s>`
   - **Jawaban: 2 (C).** Beam 2 membuang `</s>` di langkah 1, lalu menyimpan "b a" (0,24) dan "a `</s>`" (0,18). Hasil akhirnya "b a `</s>`" (0,216) mengalahkan 0,18. Greedy memilih A; beam 3 dan pencarian menyeluruh memilih B (keluaran kosong, 0,25).

5. Dengan normalisasi GNMT \(lp(Y) = ((5+|Y|)/6)^\alpha\), α = 1, dan |Y| = 3 (termasuk `</s>`), berapa skor ternormalisasi kalimat dengan log P = −1,5325?
   - A. −1,5325 · B. −0,5108 · C. −1,2895 · D. −1,1494
   - **Jawaban: 3 (D).** lp = (8/6)¹ = 1,3333, sehingga skornya −1,5325/1,3333 = −1,1494. Opsi B adalah pembagi |Y| = 3, dan opsi C adalah GNMT dengan α = 0,6.

6. Regresi Nadaraya–Watson dengan dua titik (x, y) = (1, 2) dan (3, 6), query x = 2, kernel Gaussian σ = 1. Berapa ŷ?
   - A. 2 · B. 4 · C. 3 · D. 6
   - **Jawaban: 1 (B).** Kedua key berjarak sama dari query, sehingga skornya sama (−0,5) dan bobotnya 0,5 : 0,5. Hasilnya ŷ = 0,5·2 + 0,5·6 = 4, berapa pun σ-nya.

7. Kandidat "the cat sat on" dengan referensi "the cat is on the mat". Berapa BLEU-2 (n maks 2, bobot ½–½)?
   - A. 0,50 · B. 0,30 · C. 0,61 · D. 0,25
   - **Jawaban: 1 (B).** p₁ = 3/4, p₂ = 1/3, dan √(p₁p₂) = 0,5. BP = e^(1 − 6/4) = 0,6065, sehingga BLEU-2 = 0,6065 × 0,5 = 0,303 (sacreBLEU: 30,33). Opsi A lupa BP.

8. Apa perbedaan utama sumber **query** antara attention Bahdanau (2014) dan Luong (2015)?
   - A. Bahdanau memakai state decoder sebelumnya \(s_{i-1}\); Luong memakai state decoder sekarang \(h_t\) · B. Bahdanau memakai dot product, Luong memakai MLP · C. Bahdanau tidak memakai softmax · D. Luong tidak memakai encoder sama sekali
   - **Jawaban: 0 (A).** Luong menulis jalurnya \(h_t \to a_t \to c_t \to \tilde h_t\), sedangkan Bahdanau \(h_{t-1} \to a_t \to c_t \to h_t\). Opsi B terbalik: Bahdanau memakai MLP (aditif), Luong menambahkan dot dan general.

9. Mengapa Sutskever dkk. (2014) membalik urutan kata kalimat sumber?
   - A. Agar model belajar bahasa terbalik · B. Mengurangi jumlah parameter · C. Memperpendek jarak antara kata awal sumber dan kata awal target, sehingga ada lebih banyak dependensi jangka pendek · D. Agar beam search lebih cepat
   - **Jawaban: 2 (C).** Paper menyebut masalah "minimal time lag": pembalikan menurunkan perplexity dari 5,8 ke 4,7 dan sangat membantu kalimat panjang. Jumlah parameter dan kecepatan decoding tidak berubah.

10. Menurut kurva BLEU vs panjang kalimat pada Gambar 2 Bahdanau dkk., pernyataan mana yang benar?
    - A. Semua model merosot sama cepat · B. RNNenc merosot setelah panjang ±20, sedangkan RNNsearch-50 tetap ±26 BLEU sampai panjang 59 · C. RNNsearch-30 lebih baik daripada RNNsearch-50 pada kalimat 50 kata · D. Kurva itu memuat sistem Moses
    - **Jawaban: 1 (B).** RNNenc-30 turun dari 21,7 (panjang 15) ke 3,3 (panjang 50), sedangkan RNNsearch-50 datar (26,3 → 26,2). RNNsearch-30 juga merosot (9,7 pada panjang 50) karena hanya dilatih pada kalimat ≤ 30 kata. Moses tidak ada di gambar itu.

11. Ringkasan mana yang paling tepat untuk perdebatan "attention bukan penjelasan"?
    - A. Bobot attention selalu sama dengan gradien · B. Kedua paper sepakat attention tidak berguna · C. Wiegreffe & Pinter membuktikan bobot attention adalah penjelasan kausal · D. Jain & Wallace menemukan distribusi attention yang sangat berbeda dengan prediksi setara; Wiegreffe & Pinter menunjukkan kesimpulannya bergantung pada definisi penjelasan dan desain uji
    - **Jawaban: 3 (D).** Wiegreffe & Pinter tidak membuktikan kausalitas. Mereka menunjukkan karya sebelumnya tidak membantah kegunaan attention, dan mengusulkan empat uji. Sikap kursus: bobot attention menunjukkan aliran informasi, bukan sebab.

12. Apa yang membedakan pointer network (Vinyals dkk. 2015) dari attention seq2seq biasa?
    - A. Attention dipakai sebagai penunjuk untuk memilih elemen masukan sebagai keluaran, sehingga ukuran "kamus" keluaran = panjang masukan · B. Pointer network tidak memakai softmax · C. Pointer network hanya dipakai untuk terjemahan · D. Pointer network menghapus encoder
    - **Jawaban: 0 (A).** Abstrak paper: attention dipakai "as a pointer to select a member of the input sequence as the output", bukan untuk mencampur state menjadi context vector. Contoh tugasnya convex hull, triangulasi Delaunay, dan TSP.

## 11. Latihan & rancangan kode pendamping

**Latihan praktik.**
1. **Hitung tangan, lalu cek dengan kode.** Ubah \(s_{i-1}\) contoh §2.3 menjadi (−1; 1). Hitung e, α, dan c untuk skor aditif dan dot dengan kalkulator, lalu cocokkan dengan `lab-attention-aditif` dan `AdditiveAttention` di `seq2seq_attention.py`. Pertanyaan refleksi: kata mana yang sekarang paling diperhatikan, dan mengapa dot dan aditif bisa tidak sepakat?
2. **Pemburu keluaran kosong.** Pada `beam_search.py`, ubah P(`</s>` | `<s>`) = p dari 0,25 ke 0,15, lalu skalakan P(a) dan P(b) secara proporsional agar jumlahnya tetap 1 (a 0,51; b 0,34). Tentukan dengan tangan pemenang greedy, B = 2, B = 3, dan menyeluruh, lalu jalankan skripnya (jawaban: greedy "a `</s>`" 0,204; B = 2, B = 3, dan menyeluruh "b a `</s>`" 0,2448). Lalu cari p terkecil yang membuat pencarian menyeluruh tanpa normalisasi memilih keluaran kosong. Jawaban: p > 0,288/1,288 = 0,2236, karena P(b a `</s>`) = 0,288(1 − p).
3. **BLEU vs penilaian manusia.** Dengan `bleu_dari_nol.py`, beri skor ke tiga terjemahan buatanmu untuk satu kalimat dari aset (satu benar dengan sinonim, satu salah makna dengan kata-kata mirip referensi, satu benar tetapi urutannya berbeda). Urutkan menurut BLEU dan menurut penilaianmu, lalu tulis satu paragraf tentang perbedaannya.

**Rancangan berkas `code/` (milik M09).** Modul ini tidak memiliki berkas `project/` (spesifikasi `"project": []`), jadi tidak ada berkas `llm_mini` yang ditulis builder M09.

| Berkas | Tujuan | Antarmuka | Tingkat verifikasi | Keluaran yang diharapkan |
|---|---|---|---|---|
| `code/seq2seq_attention.py` | encoder–decoder GRU + attention aditif Bahdanau, kode lengkap | kelas `AdditiveAttention(dec_dim, enc_dim, attn_dim)` dengan `precompute(H)` dan `forward(s_prev, H, UH, mask) -> (c, alpha)`; `Encoder`, `AttnDecoder`, `Seq2Seq(vocab, emb=16, hid=32, attn_dim=32)`; `make_batch(n, Lmin, Lmax, nsym, g)`; CLI `python seq2seq_attention.py [detik]` | `[smoke]` ≤ 25 detik, `NT=1` | baris "contoh tangan: alpha = [0.5736, 0.1585, 0.2678]"; 26.299 parameter; loss 2,43 → < 0,05 dalam ±20 detik (angka persis berbeda antar-mesin) |
| `code/beam_search.py` | greedy, beam, menyeluruh, normalisasi panjang pada model mainan | `P` (dict prefiks → distribusi), `beam(B, alpha=0.0, kind="gnmt"|"pow", trace=False)`, `exhaustive(alpha, kind)`, `lp_gnmt(n, alpha)` | `[dijalankan]` Python murni, < 1 detik | tabel §7.5 persis; ambang α 0,3485 |
| `code/bleu_dari_nol.py` | BLEU dari nol yang hasilnya sama dengan sacreBLEU | `tok13a(line)`, `stats(hyp, refs, max_n=4)`, `bleu_from_stats(...)`, `sentence_bleu(hyp, refs, max_n=4, smooth="exp", effective_order=True)`, `corpus_bleu(hyps, refs_per_hyp, ...)`; blok `__main__` membandingkan dengan `sacrebleu` untuk 8 vektor uji dan 20 kalimat aset | `[dijalankan]` | semua selisih 0,0000; korpus 51,4037 |
| `code/ekstrak_alignment.py` | inferensi CPU opus-mt-id-en → JSON/JS aset `marian-align` | konstanta `KALIMAT` (20 pasangan §11 di bawah); `muat_model()` dengan `revision="refs/pr/2"` dan `attn_implementation="eager"`; `ekstrak(src) -> dict`; `kelompokkan(tokens)`; menulis `assets/models/marian-align.js` (`VAI.assets['marian-align'] = {...}`) dan `.NOTICE.md` | `[dijalankan]` ±50 detik termasuk memuat model; unduhan pertama ±291 MB (lebih dulu dicek di cache `.work/cache/hf`) | ±57 KB; vektor uji §7.2 cocok sampai 3 desimal |

**20 pasangan kalimat buatan sendiri (sumber Indonesia → referensi Inggris).** Ditulis untuk riset ini (24 Des 2026), bebas dipakai. Keluaran model (beam 6) dicatat di sidecar.
1. Kucing hitam itu tidur di dapur. → The black cat is sleeping in the kitchen.
2. Budi membeli buku baru di pasar. → Budi bought a new book at the market.
3. Rumah saya dekat sekolah. → My house is near the school.
4. Sari sedang membaca buku merah. → Sari is reading a red book.
5. Anjing besar itu mengejar bola. → The big dog chased the ball.
6. Saya tidak suka kopi panas. → I do not like hot coffee.
7. Mereka pergi ke pantai kemarin. → They went to the beach yesterday.
8. Buku itu dibaca oleh Dewi. → The book was read by Dewi.
9. Ibu memasak nasi goreng untuk kami. → Mother cooked fried rice for us.
10. Di mana stasiun kereta terdekat? → Where is the nearest train station?
11. Adik saya suka bermain sepak bola. → My little brother likes playing football.
12. Pintu rumah itu berwarna merah. → The door of the house is red.
13. Tiga ekor kambing makan rumput di sawah. → Three goats are eating grass in the rice field.
14. Hujan turun sejak pagi. → It has been raining since the morning.
15. Kami belajar bahasa Inggris setiap hari. → We study English every day.
16. Apakah kamu sudah makan? → Have you eaten yet?
17. Mobil merah itu milik ayah saya. → The red car belongs to my father.
18. Guru baru kami sangat ramah. → Our new teacher is very friendly.
19. Dia menulis surat panjang kepada temannya. → She wrote a long letter to her friend.
20. Burung kecil itu bernyanyi setiap pagi. → The little bird sings every morning.

Catatan untuk builder: referensi 11 ("brother") dan 19 ("She") sengaja memilih satu tafsiran gender, sedangkan model memilih "sister" dan "He". Bahasa Indonesia "adik" dan "dia" netral gender. Ini bahan diskusi BLEU (satu referensi menghukum tafsiran lain yang sah) dan bias. Tampilkan sebagai contoh, bukan kesalahan model.

## 12. Video YouTube terverifikasi

Semua diverifikasi dengan `node tools/yt-verify.mjs` pada 24 Des 2026: oEmbed 200, playability OK. Transkrip tidak tersedia ("YouTube may require PO token"), jadi bukti diambil dari judul, deskripsi, dan chapter.

| ID | Judul persis | Kanal | Durasi | Tanggal | Bahasa | Bagian | Alasan cocok | Bukti |
|---|---|---|---|---|---|---|---|---|
| PSs6nxngL6k | Attention for Neural Networks, Clearly Explained!!! | StatQuest with Josh Starmer | 15:50 | 2023-06-04 | Inggris | `s-bahdanau`, `s-luong` | menambah attention ke seq2seq dan menghitungnya langkah demi langkah dengan skor dot | deskripsi menautkan arXiv 1409.0473 dan 1508.04025; chapter "3:14 The Main Idea of Attention", "5:34 A worked out example of Attention", "10:18 The Dot Product Similarity" |
| L8HKweZIOmg | Sequence-to-Sequence (seq2seq) Encoder-Decoder Neural Networks, Clearly Explained!!! | StatQuest with Josh Starmer | 16:50 | 2023-05-07 | Inggris | `s-seq2seq` | encoder dan decoder LSTM untuk terjemahan, cara melatihnya, dan perbandingan dengan model asli | deskripsi menautkan arXiv 1409.3215; chapter "3:43 Building the Encoder", "8:27 Building the Decoder", "12:58 Training The Encoder-Decoder Model", "14:40 My model vs the model from the original manuscript" |
| XXtpJxZBa2c | Stanford CS224N: NLP with Deep Learning \| Winter 2019 \| Lecture 8 – Translation, Seq2Seq, Attention | Stanford Online | 1:16:56 | 2019-05-02 | Inggris | `s-seq2seq`, `s-beam-search`, `s-bleu`, `s-bahdanau` | kuliah lengkap: SMT → NMT, decoding menyeluruh vs beam, evaluasi, attention | chapter "17:28 What is Neural Machine Translation?", "32:05 Exhaustive search decoding", "35:14 Beam search decoding: example", "46:52 How do we evaluate Machine Translation?". **Tidak bisa di-embed** (`embeddable: false`): tampilkan sebagai tautan |
| RLWuzLLSIgw | C5W3L03 Beam Search | DeepLearningAI | 11:54 | 2018-02-05 | Inggris | `s-beam-search` | algoritme beam search dalam konteks terjemahan (seri Deep Learning Specialization) | judul (deskripsi kosong) |
| gb__z7LlN_4 | C5W3L04 Refining Beam Search | DeepLearningAI | 11:01 | 2018-02-05 | Inggris | `s-beam-search` | kelanjutan langsung video sebelumnya (penyempurnaan beam) | judul saja; isi tentang normalisasi panjang **belum dicek** dari transkrip |
| DejHQYAGb7Q | C5W3L06 Bleu Score (Optional) | DeepLearningAI | 16:26 | 2018-02-05 | Inggris | `s-bleu` | BLEU untuk evaluasi terjemahan | judul; deskripsi hanya tautan kursus |

Terverifikasi tetapi tidak dipilih: `SysgYptB198` "C5W3L07 Attention Model Intuition" (9:41) dan `quoGRI-1l0A` "C5W3L08 Attention Model" (12:23), keduanya DeepLearningAI 2018-02-05; `eMlx5fFNoYc` 3Blue1Brown "Attention in transformers, step-by-step | Deep Learning Chapter 6" (26:09, 2024-04-07); `OxCpWwDCDFQ` dan `UPtG_38Oq8o` Luis Serrano Academy (21:01 dan 36:16). Tiga yang terakhir lebih cocok untuk self-attention di M10. Riset ini tidak melakukan pencarian terpisah untuk video berbahasa Indonesia. Catatan pramuka S4 menyebut belum ada seri video teknis berbahasa Indonesia yang membedah topik ini.

## 13. Referensi

**Paper inti** ([dicek] = halaman abstrak dan/atau teks lengkap dibuka 24 Des 2026).
- Sutskever, I., Vinyals, O., Le, Q. V. (2014). *Sequence to Sequence Learning with Neural Networks*. arXiv 1409.3215 (v1 10 Sep 2014; NeurIPS 2014 per R01). https://arxiv.org/abs/1409.3215 [dicek: abstrak + HTML, Tabel 1–2, §3.3, §3.7]
- Cho, K., van Merriënboer, B., Gulcehre, C., Bahdanau, D., Bougares, F., Schwenk, H., Bengio, Y. (2014a). *Learning Phrase Representations using RNN Encoder–Decoder for Statistical Machine Translation*. EMNLP 2014. https://arxiv.org/abs/1406.1078 [dicek: abstrak]
- Cho, K., van Merriënboer, B., Bahdanau, D., Bengio, Y. (2014b). *On the Properties of Neural Machine Translation: Encoder–Decoder Approaches*. SSST-8. https://arxiv.org/abs/1409.1259 [dicek: abstrak]
- Bahdanau, D., Cho, K., Bengio, Y. (2014). *Neural Machine Translation by Jointly Learning to Align and Translate*. ICLR 2015 (oral). https://arxiv.org/abs/1409.0473 [dicek: HTML v7 lengkap + PDF v7 Gambar 2]
- Luong, M.-T., Pham, H., Manning, C. D. (2015). *Effective Approaches to Attention-based Neural Machine Translation*. EMNLP 2015. https://arxiv.org/abs/1508.04025 [dicek: HTML v5, §3, Tabel 4]
- Xu, K. dkk. (2015). *Show, Attend and Tell: Neural Image Caption Generation with Visual Attention*. https://arxiv.org/abs/1502.03044 [dicek: abstrak; venue tidak dicek]
- Vinyals, O., Fortunato, M., Jaitly, N. (2015). *Pointer Networks*. https://arxiv.org/abs/1506.03134 [dicek: abstrak; venue tidak dicek]
- Wu, Y. dkk. (2016). *Google's Neural Machine Translation System: Bridging the Gap between Human and Machine Translation*. https://arxiv.org/abs/1609.08144 [dicek: HTML, abstrak, §3, §7, Tabel 2]
- Vaswani, A. dkk. (2017). *Attention Is All You Need*. arXiv 1706.03762 (NeurIPS 2017 per R01). https://arxiv.org/abs/1706.03762 [dicek: abstrak]
- Papineni, K., Roukos, S., Ward, T., Zhu, W.-J. (2002). *BLEU: a Method for Automatic Evaluation of Machine Translation*. ACL 2002. https://aclanthology.org/P02-1040/ [dicek: PDF, §2–§3]
- Post, M. (2018). *A Call for Clarity in Reporting BLEU Scores*. WMT 2018 (ACL Anthology W18-6319). https://arxiv.org/abs/1804.08771 dan https://aclanthology.org/W18-6319/ [dicek: abstrak di kedua halaman]
- Zhang, A., Lipton, Z. C., Li, M., Smola, A. J. *Dive into Deep Learning*, bab 10 "Attention" (edisi web saat ini): §10.1 "Queries, Keys, and Values" (10.1.2.1 Nadaraya–Watson) https://d2l.ai/chapter_attention/queries-keys-values.html dan §10.2 "Attention Scoring and Masking" https://d2l.ai/chapter_attention/attention-scoring.html [dicek]

**Paper pendukung.**
- Graves, A. (2013). *Generating Sequences With Recurrent Neural Networks*. https://arxiv.org/abs/1308.0850 [dicek: PDF, §5.1 soft window]
- Graves, A., Wayne, G., Danihelka, I. (2014). *Neural Turing Machines*. https://arxiv.org/abs/1410.5401 [dicek: abstrak]
- Bengio, S., Vinyals, O., Jaitly, N., Shazeer, N. (2015). *Scheduled Sampling for Sequence Prediction with Recurrent Neural Networks*. https://arxiv.org/abs/1506.03099 [dicek: PDF §2.4]
- Ranzato, M., Chopra, S., Auli, M., Zaremba, W. (2015). *Sequence Level Training with Recurrent Neural Networks*. https://arxiv.org/abs/1511.06732 [dicek: HTML, kalimat "exposure bias"]
- Cheng, J., Dong, L., Lapata, M. (2016). *Long Short-Term Memory-Networks for Machine Reading*. EMNLP 2016. https://arxiv.org/abs/1601.06733 [dicek: abstrak]
- Parikh, A. P., Täckström, O., Das, D., Uszkoreit, J. (2016). *A Decomposable Attention Model for Natural Language Inference*. EMNLP 2016. https://arxiv.org/abs/1606.01933 [dicek: abstrak]
- Miller, A. dkk. (2016). *Key-Value Memory Networks for Directly Reading Documents*. https://arxiv.org/abs/1606.03126 [dicek: abstrak]
- Gehring, J. dkk. (2017). *Convolutional Sequence to Sequence Learning*. https://arxiv.org/abs/1705.03122 [dicek: abstrak]
- See, A., Liu, P. J., Manning, C. D. (2017). *Get To The Point: Summarization with Pointer-Generator Networks*. https://arxiv.org/abs/1704.04368 [dicek: abstrak]
- Koehn, P., Knowles, R. (2017). *Six Challenges for Neural Machine Translation*. First Workshop on NMT. https://aclanthology.org/W17-3204/ [dicek: PDF §3.5–§3.6]
- Stahlberg, F., Byrne, B. (2019). *On NMT Search Errors and Model Errors: Cat Got Your Tongue?* EMNLP 2019. https://arxiv.org/abs/1908.10090 [dicek: abstrak]
- Garg, S., Peitz, S., Nallasamy, U., Paulik, M. (2019). *Jointly Learning to Align and Translate with Transformer Models*. EMNLP 2019. https://arxiv.org/abs/1909.02074 [dicek: HTML, klaim layer kedua terakhir]
- Jain, S., Wallace, B. C. (2019). *Attention is not Explanation*. NAACL 2019. https://arxiv.org/abs/1902.10186 [dicek: abstrak]
- Wiegreffe, S., Pinter, Y. (2019). *Attention is not not Explanation*. EMNLP 2019. https://arxiv.org/abs/1908.04626 [dicek: abstrak]
- Callison-Burch, C., Osborne, M., Koehn, P. (2006). *Re-evaluating the Role of Bleu in Machine Translation Research*. EACL 2006. https://aclanthology.org/E06-1032/ [dicek: halaman anthology]
- Tiedemann, J., Thottingal, S. (2020). *OPUS-MT – Building open translation services for the World*. EAMT 2020, hlm. 479–480. https://aclanthology.org/2020.eamt-1.61/ [dicek: bibtex]
- Kocmi, T. dkk. (2025). *Findings of the WMT25 General Machine Translation Shared Task: Time to Stop Evaluating on Easy Test Sets*. https://aclanthology.org/2025.wmt-1.22/ [dicek: abstrak]
- Lavie, A. dkk. (2025). *Findings of the WMT25 Shared Task on Automated Translation Evaluation Systems: Linguistic Diversity is Challenging and References Still Help*. https://aclanthology.org/2025.wmt-1.24/ [dicek: judul]

**Dokumentasi dan repositori.**
- Model: https://huggingface.co/Helsinki-NLP/opus-mt-id-en (API, `config.json`, README, discussions PR #2) [dicek]
- OPUS-MT-train README dan lisensi model (CC-BY 4.0): https://github.com/Helsinki-NLP/OPUS-MT-train [dicek]
- Kode Marian, guided alignment `collectOneHead`: https://github.com/marian-nmt/marian-dev/blob/master/src/models/transformer.h [dicek]
- transformers MarianMT: https://huggingface.co/docs/transformers/model_doc/marian [dicek]
- PyTorch: https://docs.pytorch.org/docs/stable/generated/torch.bmm.html dan https://docs.pytorch.org/docs/stable/generated/torch.topk.html [dicek: halaman merespons; isi dibaca dari docstring terpasang]
- sacreBLEU: https://github.com/mjpost/sacrebleu, PyPI https://pypi.org/project/sacrebleu/ (2.6.0, 2026-01-12, Apache-2.0) [dicek: PyPI JSON + source terpasang]

**Cara membaca paper terpenting.**
- **Bahdanau dkk. 2014.** Baca abstrak, lalu §3.1 (persamaan 4–6 dan paragraf "mechanism of attention"), lalu Gambar 2 dan 3. Lampiran A.1.2 dan A.2.2 berisi persamaan dengan shape. Perhatikan bahwa query adalah \(s_{i-1}\), dan bahwa \(U_a h_j\) dihitung sekali. Bagian 6.1 menempatkan karya ini terhadap Graves (2013). Jangan lewatkan Tabel 1 kolom "No UNK": attention menyamai Moses hanya pada kalimat tanpa kata tak dikenal.
- **Luong dkk. 2015.** Mulai dari §3 (Gambar 2 dan 3, persamaan 5–10), lalu paragraf "Comparison to (Bahdanau et al., 2015)". Tabel 4 adalah eksperimen fungsi skor; catatan kaki tentang concat menjelaskan mengapa concat buruk di implementasi mereka. Bagian 3.3 menjelaskan input feeding. Paper ini lebih tentang rekayasa yang baik daripada ide baru, dan itulah nilainya.
- **Papineni dkk. 2002.** §2.1 (presisi terpotong, contoh "the the the"), §2.2.2 (brevity penalty dan "best match length"), §2.3 (rumus akhir). Ingat bahwa paper ini menghitung BP di tingkat korpus dan melipat huruf besar-kecil. Lalu baca Post (2018) untuk melihat mengapa angka BLEU antar-makalah sering tidak bisa dibandingkan.
- **Wu dkk. 2016 (GNMT).** Untuk modul ini cukup abstrak, §3 (arsitektur dan alasan attention dari layer decoder terbawah), dan §7 "Decoder" (persamaan 14, Tabel 2). Catat juga pengakuan bahwa kenaikan BLEU dari RL tidak terlihat di evaluasi manusia.
- **Koehn & Knowles 2017.** §3.5 (attention ≠ word alignment, kasus "off by one") dan §3.6 (beam lebih lebar memburuk karena terjemahan memendek). Pendek dan sangat jujur tentang kelemahan NMT tahun 2017.

## 14. Glosarium modul

Istilah milik M09 (`meta.terms`, ditulis persis):
- **Seq2seq**: kerangka sequence-to-sequence yang memetakan barisan masukan ke barisan keluaran yang panjangnya bisa berbeda, misalnya kalimat Indonesia ke kalimat Inggris; dipopulerkan Sutskever dkk. dan Cho dkk. pada 2014.
- **Encoder–decoder**: arsitektur dua bagian. Encoder membaca masukan menjadi representasi; decoder membangkitkan keluaran token demi token dari representasi itu. Versi 2014 memakai dua RNN; Transformer asli 2017 juga encoder–decoder, tetapi tanpa rekurensi.
- **Bottleneck seq2seq**: keterbatasan encoder–decoder tanpa attention yang memaksa seluruh kalimat sumber masuk ke satu vektor berukuran tetap, sehingga kualitas merosot pada kalimat panjang (Cho dkk. 2014b; Bahdanau dkk. 2014).
- **Attention**: mekanisme yang menghitung skor kecocokan antara sebuah query dan sekumpulan elemen, mengubahnya menjadi bobot dengan softmax, lalu mengambil rata-rata berbobot elemen-elemen itu. Lahir untuk terjemahan mesin pada 2014; bentuk self-attention dibahas di M10.
- **Alignment terjemahan**: pemetaan kata target ke kata sumber yang diterjemahkannya. Di NMT attention, baris matriks bobot dibaca sebagai alignment lunak (soft). Ini tafsiran, bukan alignment pasti.
- **Attention aditif**: fungsi skor \(v_a^\top\tanh(W_a s + U_a h)\) berupa MLP satu hidden layer (Bahdanau dkk. 2014). Disebut juga concat (Luong) bila ditulis sebagai \(v_a^\top\tanh(W_a[s;h])\).
- **Attention multiplikatif**: fungsi skor berbasis perkalian, yaitu dot \(s^\top h\) atau general \(s^\top W_a h\) (Luong dkk. 2015). Bentuk berskala \(1/\sqrt{d}\)-nya menjadi scaled dot-product attention di M10.
- **Context vector**: \(c_i = \sum_j \alpha_{ij}h_j\), rata-rata berbobot hidden state encoder yang dihitung ulang di setiap langkah decoder. Pada seq2seq tanpa attention hanya ada satu context vector untuk seluruh kalimat.
- **Beam search**: pencarian aproksimatif yang menyimpan B prefiks terbaik di setiap langkah decoding. B = 1 adalah greedy. Beam lebih lebar memberi skor model lebih tinggi, tetapi belum tentu keluaran lebih baik.
- **BLEU**: metrik terjemahan otomatis Papineni dkk. (2002): rata-rata geometrik presisi n-gram terpotong (n = 1–4) dikali brevity penalty, dihitung di tingkat korpus. Rentang 0–1, biasanya dilaporkan ×100.
- **Exposure bias**: ketidakcocokan antara training (decoder selalu melihat prefiks benar) dan inferensi (decoder melihat prefiks buatannya sendiri). Istilah dari Ranzato dkk. (2015).
- **Scheduled sampling**: teknik training (Bengio dkk. 2015) yang secara bertahap mengganti token benar dengan token buatan model sebagai masukan decoder, dengan peluang \(1-\epsilon_i\) yang naik selama training.
- **Pointer network**: arsitektur (Vinyals dkk. 2015) yang memakai distribusi attention sebagai penunjuk ke posisi masukan, sehingga keluarannya adalah elemen masukan itu sendiri. Dasar mekanisme salin (copy) pada model ringkasan.

Istilah tambahan (belum dimiliki modul lain menurut `OWNERSHIP.md`, dicek 24 Des 2026):
- **Anotasi (annotation)**: istilah Bahdanau untuk hidden state encoder \(h_j = [\overrightarrow{h}_j;\overleftarrow{h}_j]\) yang menjadi key dan value attention.
- **Soft alignment**: alignment berupa distribusi peluang atas semua kata sumber, bukan pilihan tunggal, sehingga bisa diturunkan dan dilatih bersama model.
- **Global attention / local attention**: varian Luong. Global melihat semua kata sumber; local hanya jendela \([p_t - D, p_t + D]\) dengan pembobotan Gaussian σ = D/2 (local-m: \(p_t = t\); local-p: \(p_t\) diprediksi).
- **Input feeding**: teknik Luong yang memasukkan vektor attentional \(\tilde h_t\) ke masukan langkah berikutnya, agar decoder ingat keputusan alignment sebelumnya.
- **Normalisasi panjang (length normalization)**: membagi log-prob kalimat dengan fungsi panjang, misalnya \(|Y|^\alpha\) atau GNMT \(((5+|Y|)/6)^\alpha\), supaya beam search tidak selalu memilih kalimat pendek.
- **Coverage penalty**: suku GNMT \(\beta\sum_i\log\min(\sum_j p_{i,j}, 1)\) yang menghukum terjemahan yang tidak "meliputi" semua kata sumber menurut attention.
- **Presisi n-gram terpotong (modified n-gram precision)**: jumlah n-gram kandidat yang cocok, dengan hitungan tiap n-gram dipotong sampai jumlah maksimumnya di satu referensi, dibagi jumlah n-gram kandidat.
- **Brevity penalty**: faktor BLEU \(e^{1-r/c}\) untuk kandidat yang lebih pendek dari referensi (1 bila lebih panjang).
- **sacreBLEU**: implementasi BLEU acuan (Post 2018) dengan tokenisasi baku dan signature yang dicetak, agar skor antar-makalah bisa dibandingkan.
- **Guided alignment**: training yang mengarahkan satu head attention agar mendekati alignment kata dari alat eksternal. Model OPUS-MT "transformer-align" memakainya, dan di kode Marian head-nya adalah head 0 layer decoder terakhir.
- **Regresi Nadaraya–Watson**: penaksir \(\hat y(x) = \sum_i K(x,x_i)y_i/\sum_j K(x,x_j)\) (1964). Dengan kernel Gaussian, bentuknya sama dengan softmax attention: query = x, key = \(x_i\), value = \(y_i\).

Istilah yang dipakai tetapi dimiliki modul lain (cukup ditaut): Teacher forcing, Bidirectional RNN, GRU (M08); Query, Key, Value, Cross-attention (M10); Greedy decoding (M26); Attention sink (M17).

## 15. Catatan ketidakpastian & koreksi

**Belum terverifikasi atau perlu kehati-hatian.**
1. **Kurva Gambar 2 Bahdanau** diekstrak dari koordinat vektor PDF, jadi presisinya sama dengan gambar aslinya. Caption tidak menjelaskan apakah sumbu x adalah panjang kalimat sumber atau ada pengelompokan. Ada titik pada x = 0 (panjang 0) yang artinya tidak jelas. Sajikan sebagai "diekstrak dari Gambar 2", bukan tabel resmi.
2. **Head guided alignment.** Bahwa opus-mt-id-en dilatih dengan layer guided alignment default (layer terakhir, head 0) adalah inferensi dari kode Marian dan dari pengukuran (L6-head0 paling akurat). Konfigurasi training OPUS-MT untuk model ini tidak dibaca.
3. **Kesetaraan bobot `refs/pr/2` dengan `main`.** Safetensors dari PR SFconvertbot (dibuat 2023-08-23, sesudah perubahan terakhir `main` pada 2023-08-16; commit b7a06a6a) tidak dibandingkan bit demi bit dengan `.bin` di `main`, karena memuat `.bin` berarti mengeksekusi pickle. Terjemahannya masuk akal dan config-nya identik. Bila PR ditutup atau di-merge, `revision` mungkin perlu diganti: periksa `list_repo_refs` saat build.
4. **Tautan alignment emas** (63 tautan, 9 kalimat) dibuat tangan oleh agent riset. Sampelnya kecil, jadi angka 90,5% / 88,9% adalah indikasi, bukan evaluasi AER resmi.
5. **Rekaman `lab-bottleneck`** dibatasi waktu (38 detik), bukan jumlah langkah. Mengulang di mesin lain memberi jumlah langkah dan akurasi berbeda. Data di sidecar adalah rekaman kanonik. Model tanpa attention belum konvergen, sehingga kurvanya menggambarkan "setelah 38 detik", bukan kapasitas maksimum GRU H = 32.
6. **Isi video DeepLearningAI** (`gb__z7LlN_4`, `RLWuzLLSIgw`, `DejHQYAGb7Q`) hanya terverifikasi lewat judul. Deskripsinya kosong dan transkrip tidak bisa diambil.
7. **Venue** Xu dkk. 2015, Vinyals dkk. 2015, Bengio dkk. 2015, Ranzato dkk. 2015, dan Gehring dkk. 2017 tidak dicek (halaman arXiv tanpa kolom komentar venue). Catatan ini hanya mencantumkan ID arXiv-nya.
8. **Waktu dan kecepatan** (40,7 detik per 20 kalimat; langkah per detik training mainan) diukur saat CPU dipakai bersama agent lain. Anggap sebagai perkiraan.
9. Pernyataan "beam search masih dipakai untuk terjemahan dan pengenalan suara" (§6) adalah aturan praktis umum, tidak dicek ke dokumentasi produk tertentu.

**Koreksi dan catatan terhadap spesifikasi M09.**
1. "Attention… lahir tiga tahun lebih awal": tepatnya **2 tahun 9 bulan** (arXiv 1 Sep 2014 vs 12 Jun 2017). "Tiga tahun" boleh sebagai pembulatan tahun kalender (2014 → 2017), tetapi prosa sebaiknya menyebut tanggalnya.
2. Deliverable 3 (lisensi model): **lisensi bertentangan**. Kartu HF `apache-2.0`, sedangkan README OPUS-MT-train menyebut model pra-latih CC-BY 4.0. Keduanya permisif dan tidak share-alike, jadi aset boleh disimpan di `assets/models/` (bukan `sa/`), dengan NOTICE yang mencantumkan keduanya dan atribusi.
3. Deliverable 3 ("layer dan head mana yang dirata-rata"): rekomendasinya **tidak merata-rata lintas layer**. Pakai L6-head0 (head guided alignment), dengan rata-rata 8 head L6 sebagai alternatif. Rata-rata 6 layer × 8 head hanya 44,4% akurat (72 tautan termasuk baris dan kolom `</s>`), karena layer bawah selaras dengan token masukan, bukan token keluaran.
4. Aset `marian-align` hanya bisa dibuat dengan `revision="refs/pr/2"` atau dengan `weights_only=False`. Opsi kedua tidak direkomendasikan. Tambahkan ke catatan build.
5. `lab-bottleneck` ("bisa dilatih di browser ≤ 20 detik"): tidak diverifikasi karena `NN.rnn` berprioritas 2 dan belum ada. Jalur yang direkomendasikan: Mode A (rekaman smoke test, data siap di sidecar) + Mode B (model kapasitas yang dihitung di browser, dengan vektor uji). Varian attention di rekaman memakai attention global Luong "general" (paralel, demi kecepatan), sedangkan kode pendamping memakai Bahdanau. Tulis ini di label lab.
6. `s-cara-pandang` menyebut istilah **query, key, value** pertama kali diperkenalkan di M09, padahal `OWNERSHIP.md` memberi istilah glosarium Query, Key, Value kepada M10. Usul: M09 memperkenalkan ketiganya secara informal dan menaut ke glosarium M10, atau orchestrator memindahkan kepemilikannya ke M09. Jangan sampai dua modul mendefinisikannya.
7. Paper kunci "Zhang dkk., Dive into Deep Learning, bab attention": edisi web D2L saat ini (dicek 24 Des 2026) sudah direstrukturisasi. Nadaraya–Watson ada di §10.1.2 ("Attention Pooling with Fixed Kernels") pada https://d2l.ai/chapter_attention/queries-keys-values.html, dan URL lama `chapter_attention-mechanisms-and-transformers/attention-pooling.html` dialihkan ke sana. Sitasi bab dan nomor bagian sebaiknya memakai struktur baru.
8. Outline `s-seq2seq` menyebut "Encoder–decoder (Sutskever dkk. 2014; Cho dkk. 2014)". Perlu dicatat bahwa Cho dkk. (2014a) memakai encoder–decoder untuk **menilai pasangan frasa** dalam sistem SMT, bukan menerjemahkan end-to-end. Analisis kemerosotan terhadap panjang ada di Cho dkk. (2014b).
9. FOUNDATION-SPEC `TXT.bleu(cand, refs)`: perlu opsi `{maxN, lowercase, tokenize: '13a'|'none', smooth: 'exp'|'none', effectiveOrder, corpus}` dan perilaku persis sacreBLEU 2.6.0 (§7.6), supaya vektor uji §7.6 dan paritas dengan `bleu_dari_nol.py` terjaga.
10. Deliverable 2 meminta label "perkiraan" bila data hanya ada di gambar. Data kurva berhasil diekstrak langsung dari vektor gambar, jadi labelnya "diekstrak dari Gambar 2 (koordinat vektor PDF)", lebih presisi daripada perkiraan visual.

**Catatan terhadap FACTS.** Tidak ada butir yang bertentangan. FACTS §2 ("peta attention kosong kecuali `attn_implementation="eager"`") terkonfirmasi untuk MarianMT. Butir baru di bawah layak ditambahkan, terutama jebakan `.bin` lama + `weights_only` yang akan menimpa modul lain yang memakai checkpoint Helsinki-NLP atau checkpoint 2019–2022 lainnya.

**Log verifikasi (24 Des 2026).** Diperiksa ulang sesudah penulisan: angka §2.3 vs `AdditiveAttention` (identik); tabel §7.5 vs `beam_search.py` (identik, termasuk latihan 2: 0,204 / 0,2448 / ambang 0,2236); delapan vektor uji BLEU vs sacrebleu (identik); jumlah parameter Marian, analitik vs `numel` (72.718.336 keduanya); vektor uji §7.2 dibaca langsung dari `marian_words.json`.

### Log verifikasi (24 December 2026)

Verifikasi independen oleh agent kedua. Lint awal `ok` (0 error, 0 peringatan). Cakupan spesifikasi lengkap: 6 lab dengan algoritme dan ≥ 3 vektor uji, G1–G7 + storyboard `v-attention-lahir`, 6 kartu fungsi, 13 istilah, deliverable 1–8, 4 hitungan wajib, 4 miskonsepsi wajib. Satu celah kecil ditutup: tabel shape Luong (deliverable 1, §2.4). Skrip hitung ulang: `.work/scratch/verifikasi-M09/cek_angka.py` dan `cek_api.py`.

| Klaim | Verdict | Sumber | Perubahan |
|---|---|---|---|
| Tanggal arXiv v1 16 paper garis waktu (Graves 2013-08-04 sampai Vaswani 2017-06-12); selisih Bahdanau–Vaswani 2 tahun 9 bulan | benar | arXiv API (`published`) | — |
| Venue: Bahdanau ICLR 2015 oral; Cho 2014a EMNLP 2014; Cho 2014b SSST-8; Luong EMNLP 2015; Cheng dan Parikh EMNLP 2016; Jain & Wallace NAACL 2019; Wiegreffe & Pinter, Stahlberg & Byrne, Garg dkk. EMNLP 2019; Post WMT 2018 | benar | komentar dan journal_ref arXiv | — |
| Bahdanau Tabel 1 (6 baris × 2 kolom) | benar | ar5iv 1409.0473 | — |
| Bahdanau Tabel 2 (baris RNNenc-30, sebagian RNNenc-50), 348 juta kata, minibatch 80, Adadelta | benar | ar5iv 1409.0473 | — |
| Sutskever: 384 juta parameter, state 8.000, BLEU 34,81; Tabel 1 beam 1/2/12 = 33,00/34,50/34,81; perplexity 5,8 → 4,7; softmax 80.000; "did not suffer on very long sentences" | benar | ar5iv 1409.3215 | — |
| Luong: rumus skor dot/general/concat dan location; D = 10; Tabel 4 (global-location 6,4 / 18,1 / 19,3; local-m dot > 7,0); catatan kaki concat 6,7 / 7,1 / 7,1 dan penyederhanaan \(W_a\) | benar | ar5iv 1508.04025 | tabel shape Luong ditambahkan |
| GNMT: −60% kesalahan pada kalimat sederhana terisolasi; "α ∈ [0.6 − 0.7] was usually found to be best"; Tabel 2 sel α = β = 0 → 30,3 dan α = β = 0,2 → 31,4 | benar | ar5iv 1609.08144 | — |
| Ranzato: "We refer to this discrepancy as exposure bias" | benar | ar5iv 1511.06732 | — |
| Koehn & Knowles: "does not functionally play the role of a word alignment"; subjek dan objek; Gambar 9 de–en "off by one position"; beam optimal 4 (cs–en) sampai ±30 (en–ro); 30–50 dengan normalisasi; "shorter translations under wider beams" | benar | PDF W17-3204 (pypdf) | — |
| Post 2018: "differences as high as 1.8", penyebab utama tokenisasi dan normalisasi referensi | benar | ar5iv 1804.08771 | — |
| Papineni: case folding satu-satunya normalisasi; best match length; BP di tingkat korpus; "even a human translator will not necessarily score 1"; skor naik dengan jumlah referensi | benar | PDF P02-1040 (pypdf) | — |
| opus-mt-id-en: kartu `apache-2.0`, transformer-align, opus-2019-12-18, Tatoeba BLEU 47,7 / chr-F 0,647 | benar | README HF | — |
| OPUS-MT-train: model pra-latih CC-BY 4.0 | benar | README GitHub | — |
| `main` sha 9a7f1b0d (2023-08-16); PR #2 SFconvertbot 2023-08-23 masih open; `refs/pr/2` sha b7a06a6a; `model.safetensors` 291.121.808 B; `pytorch_model.bin` 291.146.349 B | benar | HF API (model, revision, discussions, commits) | — |
| `.bin` di `main` berformat pickle lama dan gagal dimuat dengan default `weights_only=True` | benar | byte awal `\x80\x02` (bukan zip) + uji muat offline: `UnpicklingError` "Cannot use weights_only=True with a checkpoint that is not in the zipfile format…" | — |
| Config dan generation_config Marian; 72.718.336 parameter | benar | introspeksi venv (`MarianMTModel(config)` acak, jumlah `numel`) | — |
| Marian: `collectOneHead` memilih head pertama ("this is arbitrary…"); `--transformer-guided-alignment-layer` default "last" | benar | marian-dev master `transformer.h`, `config_parser.cpp` | — |
| Versi venv: Python 3.12.10, torch 2.16.0+cpu, transformers 5.27.1, sacrebleu 2.6.0, sentencepiece 0.2.3, numpy 2.5.5 | benar | Python | — |
| sacrebleu 2.6.0 rilis 2026-01-12 (Apache-2.0), 2.5.1 2025-01-03; transformers 5.0.0 2026-01-26 | benar | PyPI JSON | — |
| Signature `torch.bmm` (overload `out_dtype` di docstring, `NotImplementedError` di CPU, "batch2 must be a 3D tensor"), `torch.topk` (catatan tie tidak stabil), `MarianMTModel.forward`, `MarianTokenizer` + MRO `PythonBackend`, `corpus_bleu`, `sentence_bleu`, `GenerationConfig()` berisi None | benar | `inspect` dan docstring venv | — |
| Kartu `MarianMTModel`: bentuk `from_pretrained(name, revision=None, attn_implementation=None, dtype=..., weights_only=True, ...)` | salah sebagian: `attn_implementation` dan `dtype` bukan parameter eksplisit (lewat `**kwargs`); default `revision=None` tidak terbukti | `inspect.signature` 5.27.1 | diganti daftar parameter hasil `inspect` (§4.5) |
| WMT25 General MT: judul; 30 pasangan; evaluasi manusia untuk separuhnya; 4–5 domain; 60 sistem (36 + 24); ESA kecuali 2 pasangan MQM; arXiv 2508.14909 (Kocmi dkk., 11 Agu 2025) | benar | PDF 2025.wmt-1.22; arXiv API | — |
| WMT25 evaluasi otomatis: judul, Lavie penulis pertama | benar | PDF 2025.wmt-1.24 | — |
| D2L: 10.1 "Queries, Keys, and Values", 10.1.1 "Attention as Differentiable Lookup", 10.1.2 "Attention Pooling with Fixed Kernels" (10.1.2.1 Nadaraya–Watson), 10.2 "Attention Scoring and Masking", 10.2.1 "Dot-Product Attention"; URL lama dialihkan ke 10.1 | benar | d2l.ai | — |
| Atribusi D2L "§10.1.2 menyebut setiap kernel positif → softmax dengan skor log kernel" dan "§10.2.1: norma key bertindak sebagai prior" | tidak terverifikasi (kalimatnya tidak ditemukan) | d2l.ai | §2.5 ditulis ulang sebagai identitas aljabar; §7.4 diganti penurunan §10.2.1 yang terverifikasi |
| G6: "17 titik" pada sumbu Agu 2013–Jun 2017 | salah: 17 item sidecar `garis_waktu` termasuk BLEU Jul 2002, jadi hanya 16 titik di sumbu | sidecar | G6 diperbaiki; jalur warna dilengkapi |
| 11 ID video (6 terpilih + 5 cadangan): judul, kanal, durasi, tanggal terbit; XXtpJxZBa2c tidak bisa di-embed | benar | `tools/yt-verify.mjs` | — |
| `dhintech/marian-tedtalks-id-en` sebagai fine-tune komunitas 2025 | benar (dibuat 2025-05-27, base opus-mt-id-en, tag `apache-2.0`; kualitas tetap belum diperiksa) | HF API | — |
| Hitungan ulang: attention aditif/dot/general/scaled + uji tambahan; Nadaraya–Watson 5 vektor + kuis 6; beam mainan semua sel §7.5, latihan 2, α* = 0,3485; lp(10), lp(20); \(V^T\) ≈ 3,49·10⁸⁹; BLEU 9 kasus + kuis 2 dan 7; korpus 51,4037 / 53,2787 / chrF 72,57; Mode B (selisih maksimum 0,013 dari tabel) | benar | `cek_angka.py`, sacrebleu 2.6.0 | — |
| Sidecar: 11 sel vektor uji §7.2; `bahdanau_fig2` (21,73 / 9,91 / 3,27 dan 26,26 / 26,52 / 26,18); `bottleneck_rekaman` vs §0 dan §7.1 | benar | `cek_api.py` | — |

Tidak dicek ulang oleh verifikator: kutipan GNMT "using fewer (4 or 2) has only slight negative effects" (tidak muncul dalam batas keluaran grep), ukuran `source.spm`, `target.spm`, dan `vocab.json`, angka kecepatan mesin, serta rekaman `lab-bottleneck` (training tidak diulang, sesuai aturan).

### Fakta lintas modul
- `Helsinki-NLP/opus-mt-id-en`: MarianMT 6+6 layer, d_model 512, 8 head, FFN 2048, vocab 54.796, 72.718.336 parameter (termasuk 2 × 262.144 tabel posisi sinusoidal), `num_beams` 6 di generation_config — config.json + introspeksi venv, 2026-12-24
- `pytorch_model.bin` opus-mt-id-en (291.146.349 byte) berformat pickle lama dan gagal dimuat transformers 5.27.1 + torch 2.16 karena `weights_only=True` (`UnpicklingError`); `model.safetensors` (291.121.808 byte) tersedia di `revision="refs/pr/2"` (PR SFconvertbot 2023-08-23, commit b7a06a6a) — HF API + uji muat di mesin, 2026-12-24
- Lisensi opus-mt-id-en: kartu model HF `apache-2.0`; README OPUS-MT-train menyatakan model pra-latih OPUS-MT didistribusikan dengan CC-BY 4.0 — huggingface.co/Helsinki-NLP/opus-mt-id-en dan github.com/Helsinki-NLP/OPUS-MT-train, 2026-12-24
- Guided alignment Marian memakai head 0 layer decoder terakhir (opsi `transformer-guided-alignment-layer` default "last", fungsi `collectOneHead`) — github.com/marian-nmt/marian-dev src/models/transformer.h, 2026-12-24
- sacrebleu 2.6.0 (rilis 2026-01-12, Apache-2.0) terpasang di venv; `sentence_bleu` default `use_effective_order=True`, `corpus_bleu` default `False`; default `tokenize='13a'`, `smooth_method='exp'`, case-sensitive — PyPI JSON + inspect, 2026-12-24
- torch 2.16.0+cpu: `torch.bmm` hanya menerima tensor 3D tanpa broadcasting; overload `bmm(..., out_dtype)` memberi `NotImplementedError` di CPU — dijalankan di venv kursus, 2026-12-24
- transformers 5.27.1: `MarianTokenizer` turunan `PythonBackend` (sentencepiece, tanpa versi fast); `from_pretrained` punya parameter `weights_only` (default True); `GenerationConfig()` kosong menyimpan `None` untuk `num_beams` dan `length_penalty` — introspeksi venv, 2026-12-24
- Bahdanau dkk. submit arXiv 1409.0473 pada 1 Sep 2014; Vaswani dkk. 1706.03762 pada 12 Jun 2017 (selisih 2 tahun 9 bulan) — arxiv.org, 2026-12-24
- Bahdanau dkk. Tabel 1 (BLEU WMT'14 en→fr, semua kalimat): RNNencdec-30 13,93; RNNsearch-30 21,50; RNNencdec-50 17,82; RNNsearch-50 26,75; RNNsearch-50⋆ 28,45; Moses 33,30 — arXiv 1409.0473v7, 2026-12-24
- Sutskever dkk. 2014: LSTM 4 layer × 1000 sel, 384 juta parameter, BLEU 34,81 (ensemble 5, beam 12) WMT'14 en→fr; membalik sumber menurunkan perplexity 5,8 → 4,7 — arXiv 1409.3215, 2026-12-24
- BLEU Papineni 2002: N = 4, w_n = 1/4, BP = 1 bila c > r dan e^(1−r/c) bila c ≤ r, r = jumlah best match length di tingkat korpus; case folding satu-satunya normalisasi di paper asli — ACL Anthology P02-1040, 2026-12-24
- GNMT: lp(Y) = ((5+|Y|)/6)^α, cp = β·Σ log min(Σ_j p_ij, 1); α = β = 0,2 memberi +1,1 BLEU (30,3 → 31,4) pada dev WMT'14 en→fr (model ML) — arXiv 1609.08144 §7, 2026-12-24
- Koehn & Knowles 2017: beam optimal 4 (cs→en) sampai ±30 (en→ro); dengan normalisasi panjang 30–50; penurunan kualitas pada beam lebar terutama karena terjemahan lebih pendek — ACL Anthology W17-3204, 2026-12-24
- Stahlberg & Byrne 2019: dengan pencarian eksak, untuk > 50% kalimat test WMT15 en-de skor terbaik global Transformer base jatuh pada terjemahan kosong — arXiv 1908.10090, 2026-12-24
- D2L edisi web Desember 2026 menaruh attention di bab 10 "Attention" (10.1 Queries, Keys, and Values termasuk Nadaraya–Watson; 10.2 Attention Scoring and Masking); URL lama `chapter_attention-mechanisms-and-transformers/...` dialihkan — d2l.ai, 2026-12-24
- Training model mainan ≤ 30 ribu parameter di mesin pembuat ±2× lebih cepat dengan `torch.set_num_threads(1)` daripada 4 thread (106 vs 48 langkah per 3 detik, batch 64) — mesin, 2026-12-24
