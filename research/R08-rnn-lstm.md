# R08 — Neural Language Model, RNN, LSTM & GRU
> Riset swarm • Tanggal: 2026-12-24 • Modul: modules/m08-rnn-lstm/ • Status: final

## 0. Ringkasan untuk builder

1. **Alur cerita modul.** Tiga batas n-gram dari M03 (`s-batas-ngram`: data jarang, tidak ada generalisasi antar kata, konteks pendek) dijawab bertahap: NPLM Bengio 2003 menjawab generalisasi lewat embedding, tetapi jendelanya masih tetap. RNN membuang jendela tetap dengan satu vektor state yang dipakai ulang, tetapi gradiennya memudar. LSTM dan GRU memberi jalur aditif sehingga gradien bisa bertahan. Setelah itu: char-RNN (apa yang dipelajari neuron), ELMo (embedding kontekstual, awal era pretraining), lalu tiga batas RNN yang dijawab attention (M09–M10).
2. **Aha NPLM (dihitung R08, Bahasa Mini v1).** NPLM jendela 6 token (m = 8, H = 64, 1.500 langkah) pada posisi uji yang konteks 6-tokennya **tidak pernah muncul** di data latih (5,2% posisi): PPL 1,576 vs Kneser–Ney orde 7 1,965 (kebenaran eksak 1,475). Secara keseluruhan NPLM hanya setara KN (3,09–3,18 vs 3,095). Ajarkan apa adanya: keunggulan embedding terlihat pada konteks baru dan saat data sedikit (2.000 kalimat: NPLM 3,33 vs KN-7 3,48 pada langkah 1.000).
3. **Aha RNN.** Matriks \(W_{hh}\) yang sama dipakai di setiap langkah, jadi jumlah parameter tidak bergantung pada panjang teks: `nn.RNN(d, h)` punya \(h(d+h)+2h\) parameter. Seluruh masa lalu harus diperas ke satu vektor \(h_t\) berisi h angka.
4. **Aha BPTT dan gradien memudar.** \(\partial h_T/\partial h_t = \prod_{k=t+1}^{T}\mathrm{diag}(1-h_k^2)\,W_{hh}\). Karena \(|\tanh'| \le 1\), normanya \(\le \sigma_{\max}(W_{hh})^{T-t}\). Angka acuan (RNN tanh 16 unit, \(W_{hh}\) ortogonal × s, input acak skala 1): s = 0,9 → norma 3,0·10⁻³ pada jarak 10 dan 7,9·10⁻¹⁵ pada jarak 60. Versi linear s = 1,1 → 304 pada jarak 60 (meledak).
5. **Aha LSTM.** \(c_t = f_t\odot c_{t-1} + i_t\odot g_t\) sehingga \(\partial c_t/\partial c_{t-1} = \mathrm{diag}(f_t)\) bila gate dianggap tetap. Pada LSTM 16 unit (Jacobian penuh, dihitung sungguhan): bias forget 3 → \(\lVert\partial c_T/\partial c_t\rVert_2\) tetap 0,98–1,08 sampai jarak 60. Bias forget 0 → 1,4·10⁻¹⁰. Bias forget 5 → tumbuh ke 12,3. **LSTM mengurangi masalah, tidak menghilangkannya**, dan masih bisa meledak.
6. **LSTM rancangan tangan** (2 unit, bobot di §7.4) mengingat simbol pertama sampai tanda `]`. Diuji pada 6.020 sekuens acak dengan 0–300 pengecoh: **0 salah** (float32 dan float64). Batasnya terukur: kebocoran gate input 3,35·10⁻⁴ per langkah membuat kasus terburuk "A lalu B berulang" tidak lagi menjawab "A" mulai 2.736 pengecoh. Dengan aturan baca ambang 0,01 (§7.4), 2.736–2.794 pengecoh memberi "tidak tahu" dan jawaban salah "B" mulai 2.795. Tanda \(h_m\) sendiri baru berbalik di 2.765.
7. **Uji jarak jauh (T3 diperpanjang).** n-gram dan NPLM membentuk **fungsi tangga**: 100% selama jendela mencakup subjek, lalu turun ke peluang acak ≈ 20%. KN orde 7 pun hanya 49% pada jarak 6 karena konteks persisnya jarang muncul (masalah sparsity). RNN biasa **sangat bergantung konfigurasi**: H = 32 dengan lr 0,005 setara tebakan acak, dengan lr 0,01 ±0,6; H = 64 turun dari 0,98 (jarak 5) ke ±0,56 (jarak 20). GRU dan LSTM (H = 32) 1,00 sampai jarak 20–25.
8. **Jebakan PyTorch** (semua dicek di torch 2.16.0): urutan blok gate `i, f, g, o`; dua vektor bias; `h_n` **tidak** ikut `batch_first`; pada bidirectional `output[:, -1]` ≠ state akhir arah mundur; `lengths` untuk packing harus di CPU dan urut menurun bila `enforce_sorted=True`; `dropout` hanya di antara layer; `repr(nn.RNN(..., nonlinearity='relu'))` tidak menampilkan `relu`.
9. **GRU PyTorch ≠ GRU Cho 2014 persis.** PyTorch menerapkan reset gate **sesudah** perkalian \((W_{hn}h + b_{hn})\), sedangkan Cho 2014 mengalikan reset dengan \(h_{t-1}\) **sebelum** matriks. Dengan bobot sama, selisih \(h_6\) mencapai 0,296.
10. **Rumus parameter** (dicek `sum(p.numel())`): per layer per arah RNN \(h(d+h)+2h\), GRU 3×, LSTM 4×. Dengan `proj_size = p`: \(4h(d+p) + 8h + ph\). LSTM(10, 20) = 2.560, GRU(10, 20) = 1.920, RNN(10, 20) = 640.
11. **char-RNN (rekaman run mainan R08).** GRU 48 unit (16.464 parameter) pada teks UU 28/2014 huruf kecil: validasi 5,60 → 3,21 → 2,19 → 1,79 bit/karakter pada langkah 0/100/400/1.000. Sampel bergerak dari huruf acak → kata-kata semu → "pasal 63 (1) … ayat (2) …". Ini persis pola yang dilaporkan Karpathy (2015): spasi dulu, lalu kata pendek, lalu kata panjang.
12. **ELMo** = embedding kontekstual dari language model dua arah (2 layer biLSTM, 4.096 unit, proyeksi 512, input karakter). Satu kata mendapat vektor berbeda di kalimat berbeda. Contoh lokal: "ikan" di Bahasa Mini sengaja bermakna ganda (hewan vs makanan).
13. **Tabel perplexity PTB** (semua dari Tabel 1 AWD-LSTM, kecuali dua baris terakhir): KN-5 141,2 → RNN 124,7 → LSTM besar 78,4 → AWD-LSTM 57,3 (52,8 dengan cache) → Transformer-XL 54,5 (paper TXL) → GPT-2 zero-shot 35,76 (protokol berbeda; jangan dibandingkan langsung tanpa catatan).
14. **Batas RNN**: komputasi serial O(T) langkah, memori berukuran tetap, jalur gradien sepanjang jarak. Attention memberi jalur O(1) antara dua posisi mana pun (M09–M10). RNN tidak mati: xLSTM 7B (2025), minGRU/minLSTM (2024), dan riset 2026 tentang xLSTM; RNN berstate matriks hidup kembali sebagai linear attention hibrida (M18) dan model alternatif (M21).
15. **Lab paling bernilai:** `lab-gradien-memudar` dan `lab-lstm-gate` dihitung **eksak** di browser tanpa training, dengan vektor uji di §7. Lab `training live` (`lab-nplm`, `lab-char-rnn`) bergantung pada `NN.rnn` (prioritas 2). Bila belum ada, tampilkan rekaman run mainan R08 berlabel "rekaman".
16. **Jebakan terbesar konten:** (a) menulis "LSTM menyelesaikan vanishing gradient"; (b) menyebut teacher forcing dipakai saat generasi; (c) menyajikan "RNN gagal" sebagai hukum alam, padahal hasilnya bergantung konfigurasi; (d) menggabungkan perplexity dari tokenisasi atau protokol berbeda tanpa catatan.

## 1. Urutan pengajaran yang direkomendasikan

Total ±165 menit. Anchor wajib tidak diubah; satu bagian pembuka tanpa anchor ditambahkan untuk jembatan dari M03/M07.

| # | Anchor | Isi | Lab / gambar | Menit |
|---|---|---|---|---|
| 0 | (pembuka) | Pertanyaan pemandu "bagaimana jaringan mengingat kata-kata sebelumnya, dan mengapa ingatannya memudar?"; peta anatomi dengan segmen `seg-mixer` disorot (pada model rekuren, "mixer urutan" adalah sel rekuren); ulang singkat tiga batas n-gram (tautan M03 `s-batas-ngram`) dan embedding (tautan M07) | — | 5 |
| 1 | `s-nplm` | NPLM Bengio 2003: lookup embedding → konkatenasi → tanh → softmax; rumus \(y = b + Wx + U\tanh(d + Hx)\); jumlah parameter; hasil Brown dan AP News; mengapa konteks baru tetap bisa ditebak; batas jendela tetap | G1, `lab-nplm` | 22 |
| 2 | `s-rnn` | RNN Elman: \(h_t = \tanh(W_{ih}x_t + b_{ih} + W_{hh}h_{t-1} + b_{hh})\), bobot dipakai ulang, unrolling, hitung parameter, LM RNN, teacher forcing (latih) vs sampling (generasi) | G2, `lab-rnn-unroll-3d` | 20 |
| 3 | `s-bptt` | BPTT: loss dijumlah sepanjang waktu, gradien mengalir mundur lewat \(h\), rekursi \(\delta_t\); contoh skalar 3 langkah; truncated BPTT (Mikolov 2010 memakai τ = 1) | G3, kode `rnn_dari_nol.py` | 15 |
| 4 | `s-gradien-memudar` | Hasil kali Jacobian, batas \(\sigma_{\max}^{T-t}\), syarat Pascanu dkk. 2013, peran saturasi tanh, gradient clipping (tautan M05 `s-schedule`) | `lab-gradien-memudar` | 20 |
| 5 | `s-lstm` | LSTM gate demi gate (urutan PyTorch i, f, g, o), cell state, jalur aditif, \(\partial c_t/\partial c_{t-1} = f_t\), contoh hitung satu langkah, bias forget, sejarah forget gate (1997 vs 2000), `proj_size` | G4, `lab-lstm-gate`, video `v-lstm-gate` | 25 |
| 6 | `s-gru` | GRU (reset, update, kandidat), beda dengan Cho 2014, parameter 3× vs 4×, RNN dua arah, RNN bertumpuk, dropout antar layer, `pack_padded_sequence` | G5, uji perbandingan di `lab-ketergantungan-panjang` | 18 |
| 7 | `s-char-rnn` | char-RNN Karpathy 2015: perkembangan sampel, neuron yang bisa ditafsirkan (URL, `[[ ]]`, kutip, panjang baris), temperature saat sampling | `lab-char-rnn` | 15 |
| 8 | `s-elmo` | ELMo: dua LM (maju dan mundur), penggabungan layer \(\gamma\sum_j s_j h_{k,j}\), embedding kontekstual, awal "pretrain lalu pakai" (tautan M14) | G6 | 10 |
| 9 | `s-batas-rnn` | Tiga batas (serial, memori tetap, jalur panjang); tabel RNN vs attention; tabel perplexity historis; riset RNN 2024–2026 dua paragraf (rinci di M21) | G7, `lab-ketergantungan-panjang` | 15 |

Alasan urutan: `lab-ketergantungan-panjang` dipakai dua kali. Di `s-gru` pembaca membandingkan RNN, GRU, dan LSTM. Di `s-batas-rnn` lab itu menutup cerita: setiap generasi model memperpanjang jangkauan, tetapi tidak ada yang bebas batas.

## 2. Penjelasan konsep inti

Notasi: \(d\) = ukuran input per langkah, \(h\) = ukuran hidden state, \(V\) = ukuran vocabulary, \(T\) = panjang sekuens. Bobot ditulis seperti PyTorch: matriks berbentuk (keluaran, masukan), sehingga \(W x\) berarti kolom. Semua angka "dihitung R08" berasal dari skrip di `.work/scratch/riset-M08/` (torch 2.16.0+cpu, numpy float64) dan disimpan di sidecar.

### 2.1 Neural language model jendela tetap (`s-nplm`)

**Intuisi.** n-gram memperlakukan kata sebagai simbol atomik: hitungan untuk "kucing yang makan" tidak membantu "anjing yang makan". Bengio dkk. (2003) memberi setiap kata sebuah vektor yang dipelajari (embedding, milik M07). Konteks n−1 kata diubah menjadi deretan vektor, digabung, lalu dimasukkan ke MLP yang mengeluarkan distribusi atas seluruh vocabulary. Kata yang perannya mirip mendapat vektor mirip, sehingga konteks yang belum pernah terlihat tetap memberi prediksi masuk akal.

**Definisi formal (Bengio dkk. 2003, pers. 1).** Untuk konteks \(w_{t-n+1},\dots,w_{t-1}\):
$$x = \big(C(w_{t-1}),\, C(w_{t-2}),\, \dots,\, C(w_{t-n+1})\big) \in \mathbb{R}^{(n-1)m}$$
$$y = b + Wx + U\tanh(d + Hx), \qquad \hat P(w_t = i \mid \text{konteks}) = \frac{e^{y_i}}{\sum_j e^{y_j}}$$
\(C\) adalah tabel \(|V|\times m\) (satu baris per kata), \(H\) berukuran \(h\times(n-1)m\), \(U\) berukuran \(|V|\times h\). \(W\) adalah "direct connections" dari embedding ke keluaran (opsional; \(W = 0\) bila tidak dipakai).

**Jumlah parameter (rumus paper).** \(|V|(1 + nm + h) + h(1 + (n-1)m)\). Penurunan: \(C\) memberi \(|V|m\), \(W\) memberi \(|V|(n-1)m\), \(b\) memberi \(|V|\), \(U\) memberi \(|V|h\) → \(|V|(1 + m + (n-1)m + h) = |V|(1 + nm + h)\); \(H\) dan \(d\) memberi \(h(n-1)m + h\). Contoh konfigurasi AP News di paper (\(|V|\) = 17.964, n = 6, m = 100, h = 60, dengan direct connections): **11.904.264** parameter (dihitung dari rumus). Suku \(|V|\) mendominasi: biaya utama ada di lapisan keluaran, bukan di "otak" MLP. Ini sama dengan temuan M04 bahwa matriks keluaran besar.

Konfigurasi lab kursus (V = 88, konteks 3, m = 8, H = 64, tanpa direct connections): \(88\cdot 8 + (24\cdot 64 + 64) + (64\cdot 88 + 88) = 704 + 1.600 + 5.720 = 8.024\) parameter, cocok dengan `sum(p.numel())`.

**Hasil di paper (Tabel 1–2, perplexity uji).**
- Brown corpus (latih 800.000 kata, validasi 200.000, uji 181.041; \(|V|\) = 16.383 setelah kata berfrekuensi ≤ 3 digabung): MLP terbaik menurut validasi (MLP10: n = 5, h = 100, m = 30, tanpa direct, dicampur trigram) **252**. N-gram terbaik (class-based back-off, 500 kelas) **312**, Kneser–Ney back-off orde 5 **321**, trigram deleted interpolation **336**. Selisih 24% terhadap n-gram terbaik dan 33% terhadap trigram interpolasi.
- AP News (latih 13.994.528 kata; \(|V|\) = 17.964): MLP (n = 6, h = 60, m = 100, direct, dicampur trigram) **109** vs KN back-off orde 5 **117** (±8%). Hanya 5 epoch, "over 3 weeks using 40 CPUs".
- Paper juga mencatat jaringan bisa memanfaatkan konteks lebih panjang (Brown: dari 2 ke 4 kata konteks membantu jaringan, tidak membantu n-gram).

**Contoh angka pada Bahasa Mini v1 (dihitung R08, `[smoke]` model mainan).** Latih `corpus(20000, 1)`, uji `corpus(2000, 2)` (sama dengan R03), batch 128, Adam lr 0,01, H = 64, 1.500 langkah, inisialisasi dan pengambilan batch dengan `vai_rng.Rng(8/9/10)`:

| konteks (token) | m | parameter | PPL uji NPLM | KN orde konteks+1 (R03/R08) |
|---|---|---|---|---|
| 1 | 8 | 7.000 | 4,810 | 4,583 |
| 2 | 8 | 7.512 | 3,796 | 3,572 |
| 3 | 8 | 8.024 | 3,584 | 3,396 |
| 4 | 8 | 8.536 | 3,402 | 3,245 |
| 6 | 8 | 9.560 | 3,182 | 3,095 |
| 6 | 16 (H 128, lr 0,005, 2.000 langkah) | 25.176 | 3,091 | 3,095 |
| lantai eksak (entropy rate, R03) | — | — | 2,921 | — |

Dengan m = 2 hasilnya selalu lebih buruk (konteks 3: 3,828), tetapi embedding 2D bisa langsung digambar tanpa PCA.

**Konteks yang belum pernah muncul (aha utama).** Konteks 6, m = 8: 5,24% posisi uji (745 dari 14.229) punya konteks 6 token yang tidak pernah muncul di data latih. Pada posisi itu: NPLM **1,576**, KN orde 7 **1,965**, kebenaran eksak **1,475**. KN harus mundur (back-off) ke konteks pendek. NPLM tetap memakai seluruh konteks: kata dalam konteks baru itu punya vektor yang dekat dengan kata sekelasnya, sehingga aktivasi tersembunyinya mirip konteks yang sudah dikenal. Dengan konteks 3, hanya 16 posisi (0,11%) yang konteksnya baru, terlalu sedikit untuk dipamerkan.

**Data sedikit.** Latih hanya 2.000 kalimat (konteks 6, m = 8): NPLM 3,333 pada langkah 1.000 vs KN orde 7 3,482. Sesudah langkah 1.000 NPLM mulai overfit (3,474 pada langkah 3.000): titik bagus untuk mengingatkan early stopping (M05).

**Embedding yang terbentuk (konteks 3, m = 8).** Cosine rata-rata antar kata satu kelas: SUARA 0,956; NAMA 0,663; TEMPAT 0,653; ANGKA 0,580; HEWAN 0,513; BENDA 0,481. Pasangan HEWAN × ANGKA: −0,088. Dua komponen utama menjelaskan 48% varians. Model tidak pernah diberi tahu kelas kata; pengelompokan muncul karena kata sekelas muncul di konteks yang sama (hipotesis distribusional, M07).

**Batas jendela tetap.** (1) Kata di luar jendela tidak terlihat sama sekali. (2) Bobot \(H\) berbeda untuk tiap posisi jendela: "kucing" di posisi 1 dan posisi 2 memakai blok bobot berbeda, sehingga pola yang sama harus dipelajari ulang per posisi. (3) Memperlebar jendela menambah \(h\cdot m\) parameter per kata tambahan dan tetap terbatas.

**Miskonsepsi.** "NPLM selalu mengalahkan n-gram." Pada bahasa kecil yang padat seperti Bahasa Mini dengan 20.000 kalimat, KN setara atau sedikit lebih baik secara keseluruhan. Keunggulan NPLM terlihat pada konteks baru dan data sedikit. Pada korpus nyata (Brown, AP News) keunggulannya 8–24%.

### 2.2 RNN Elman, unrolling, dan teacher forcing (`s-rnn`)

**Intuisi.** Baca teks satu token per langkah. Simpan satu vektor memori \(h_t\). Setiap langkah, campurkan memori lama dengan token baru memakai **matriks yang sama**. Karena aturan pembaruannya sama di setiap langkah, model bisa membaca teks sepanjang apa pun tanpa menambah parameter.

**Definisi (docstring `nn.RNN`, torch 2.16.0; PyTorch menyebutnya "multi-layer Elman RNN").**
$$h_t = \tanh\big(W_{ih}x_t + b_{ih} + W_{hh}h_{t-1} + b_{hh}\big), \qquad h_0 = 0$$
Untuk language model ditambahkan lapisan keluaran: \(o_t = W_{hy}h_t + b_y\), \(p_t = \mathrm{softmax}(o_t)\), dan loss \(L = \sum_t -\ln p_t[x_{t+1}]\) (cross-entropy dari M03).

**Unrolling.** Menggambar RNN untuk T langkah menghasilkan jaringan feedforward sedalam T yang **bobotnya diikat** (semua kotak memakai \(W_{ih}, W_{hh}\) yang sama). Gambar terlipat (satu sel dengan panah melingkar) dan terbentang (rantai T sel) adalah objek yang sama.

**Jumlah parameter.** \(W_{ih}\): \(h\cdot d\); \(W_{hh}\): \(h\cdot h\); dua bias: \(2h\). Total \(h(d + h) + 2h\). Contoh: `nn.RNN(10, 20)` = 200 + 400 + 40 = **640** (dicek). Dua bias secara matematis bisa digabung menjadi satu, tetapi PyTorch menyimpan keduanya sebagai parameter terpisah, jadi keduanya ikut terhitung (2h).

**Contoh hitung (vektor uji `lab-rnn-unroll-3d`, dihitung R08).** Kalimat T3 "kucing yang makan nasi itu mengeong .", input one-hot atas 88 token Bahasa Mini, h = 6, \(W_{xh}\) dan \(W_{hh}\) dari `vai_rng.Rng(80)` (§7.2). Langkah 1: \(h_1 = \tanh(W_{xh}x_1)\) = [−0,259; 0,923; 0,792; 0,710; −0,216; −0,345]. Langkah 2 ("yang"): [0,722; 0,282; −0,980; 0,891; 0,715; 0,781]. Setiap langkah memakai \(W_{hh}\) yang sama; yang berubah hanya \(h_{t-1}\) dan \(x_t\). Bila token pertama diganti "anjing", selisih \(\lVert h_t - h_t'\rVert\) menyusut 1,82 → 1,03 → 0,40 → 0,12 → 0,05 dalam lima langkah: jejak kata pertama memudar.

**Teacher forcing.** Saat **training**, input langkah t adalah token **asli** dari data, bukan tebakan model. Semua T prediksi dihitung dalam satu lintasan, dan loss membandingkan prediksi dengan token asli berikutnya. Saat **generasi**, tidak ada token asli: token yang di-sample model dimasukkan kembali sebagai input berikutnya (autoregresif). Ketidakcocokan dua kondisi ini disebut exposure bias (milik M09). Istilah teacher forcing lazim dirujuk ke Williams & Zipser (1989).

**Language model RNN.** Mikolov dkk. (2010, Interspeech) menunjukkan RNN LM praktis untuk pengenalan suara: "around 50% reduction of perplexity by using mixture of several RNN LMs, compared to a state of the art backoff language model". Contoh tabel WSJ di paper (data latih 6,4 juta kata): KN5 PPL 221 → KN5 + RNN 250/5 PPL 156; WER 13,5 → 11,7.

**Miskonsepsi.** "Hidden state bisa menyimpan konteks sepanjang apa pun." Secara matematis \(h_t\) bergantung pada seluruh masa lalu, tetapi isinya hanya h angka: informasi lama harus bersaing dengan informasi baru, dan gradien untuk mengajarkan penyimpanan jarak jauh memudar (§2.4). Lab `lab-ketergantungan-panjang` memperlihatkan akurasi RNN H = 64 turun dari 0,98 (jarak 5) ke ±0,56 (jarak 20).

### 2.3 Backprop through time dan versi terpotongnya (`s-bptt`)

**Intuisi.** Setelah dibentangkan, RNN hanyalah jaringan dalam berbobot terikat. Backprop biasa (M05) dijalankan pada graf terbentang itu. Karena satu bobot dipakai di banyak langkah, gradiennya adalah **jumlah** kontribusi semua langkah (aturan percabangan M05: cabang dijumlahkan).

**Penurunan.** Tulis \(a_t = W_{ih}x_t + W_{hh}h_{t-1} + b\) dan \(h_t = \tanh(a_t)\). Loss \(L = \sum_{t=1}^{T} L_t\).
1. Gradien di keluaran langkah t: \(\partial L_t/\partial o_t = p_t - y_t\) (M05 §2.4).
2. Gradien total di \(h_t\) datang dari dua jalur: keluaran langkah t dan masa depan lewat \(a_{t+1}\):
$$\delta_t \equiv \frac{\partial L}{\partial h_t} = W_{hy}^\top(p_t - y_t) + W_{hh}^\top\Big(\frac{\partial L}{\partial a_{t+1}}\Big), \qquad \frac{\partial L}{\partial a_t} = (1 - h_t^2)\odot\delta_t$$
dengan \(\partial L/\partial a_{T+1} = 0\). Jadi backward berjalan dari t = T mundur ke t = 1.
3. Gradien bobot dijumlah atas waktu:
$$\frac{\partial L}{\partial W_{hh}} = \sum_{t=1}^{T}\frac{\partial L}{\partial a_t}\,h_{t-1}^\top, \quad \frac{\partial L}{\partial W_{ih}} = \sum_{t=1}^{T}\frac{\partial L}{\partial a_t}\,x_t^\top, \quad \frac{\partial L}{\partial b} = \sum_{t=1}^{T}\frac{\partial L}{\partial a_t}$$
4. Bentuk terbuka (Pascanu dkk. 2013): \(\frac{\partial L}{\partial W_{hh}} = \sum_t\sum_{k\le t}\frac{\partial L_t}{\partial h_t}\,\frac{\partial h_t}{\partial h_k}\,\frac{\partial^+ h_k}{\partial W_{hh}}\), dengan \(\partial^+\) = turunan "langsung" di langkah k. Faktor tengah \(\partial h_t/\partial h_k\) adalah hasil kali Jacobian (§2.4): di sinilah masalah muncul.

**Contoh skalar 3 langkah (dihitung R08).** \(h_t = \tanh(w h_{t-1} + u x_t)\), w = 0,9, u = 1, x = (1; 0,5; −1), \(h_0 = 0\): \(h_1\) = 0,761594; \(h_2 = \tanh(0{,}9\cdot0{,}761594 + 0{,}5)\) = 0,829158; \(h_3 = \tanh(0{,}9\cdot 0{,}829158 - 1)\) = −0,248448. Faktor lokal \(w(1-h_k^2)\) = 0,377977; 0,281248; 0,844446. Maka \(\partial h_3/\partial h_1\) = 0,281248 × 0,844446 = 0,237499 dan \(\partial h_3/\partial h_0\) = 0,089769. Setiap langkah mundur mengalikan satu faktor kurang dari 1.

**Cek kode.** BPTT manual (§4.2) vs autograd untuk RNN T = 6, d = 3, h = 4, V = 5 (float64): selisih maksimum 5,55·10⁻¹⁶; `torch.autograd.gradcheck` → `True`.

**Truncated BPTT.** Teks panjang dipotong menjadi segmen K langkah. State \(h\) dibawa ke segmen berikutnya (forward tetap kontinu), tetapi gradien hanya dirambatkan K langkah (`h = h.detach()` di PyTorch). Biaya memori menjadi O(K), bukan O(T). Akibatnya model **tidak bisa belajar** ketergantungan lebih panjang dari K lewat gradien, walau state membawa informasi lebih jauh. Contoh nyata: Zaremba dkk. (2014) membentangkan LSTM 35 langkah dan memakai state akhir minibatch sebagai state awal minibatch berikutnya; Mikolov dkk. (2010) menyebut pelatihan model statisnya sebagai "truncated backpropagation through time with τ = 1". Werbos (1990) adalah rujukan klasik BPTT.

### 2.4 Hasil kali Jacobian, nilai singular, vanishing dan exploding gradient (`s-gradien-memudar`)

Istilah vanishing/exploding gradient dan gradient clipping dimiliki M05 (`s-inisialisasi`, `s-schedule`). Di sini fenomenanya terjadi **sepanjang waktu**, bukan sepanjang kedalaman.

**Penurunan wajib.** Dari \(h_k = \tanh(W_{hh}h_{k-1} + W_{ih}x_k + b)\): \(\partial h_k/\partial h_{k-1} = \mathrm{diag}(1 - h_k^2)\,W_{hh}\) (matriks n×n). Chain rule:
$$\frac{\partial h_T}{\partial h_t} = \prod_{k=t+1}^{T}\mathrm{diag}(1 - h_k^2)\,W_{hh} \quad(\text{faktor k = T paling kiri})$$
**Batas atas.** \(\lVert AB\rVert_2 \le \lVert A\rVert_2\lVert B\rVert_2\), \(\lVert\mathrm{diag}(1-h_k^2)\rVert_2 = \max_i(1 - h_{k,i}^2) \le 1\), dan \(\lVert W_{hh}\rVert_2 = \sigma_{\max}(W_{hh})\). Jadi
$$\Big\lVert\frac{\partial h_T}{\partial h_t}\Big\rVert_2 \le \sigma_{\max}(W_{hh})^{\,T-t}$$
- \(\sigma_{\max} < 1\) → norma **pasti** turun eksponensial (syarat cukup vanishing).
- \(\sigma_{\max} > 1\) → norma **bisa** tumbuh (syarat perlu exploding, bukan cukup), karena saturasi tanh (\(1 - h^2\) kecil) ikut mengecilkan faktor.
- Pascanu dkk. (2013) menulis syarat umum dengan \(\gamma\) = batas \(|\sigma'|\): vanishing cukup bila \(\lambda_1 < 1/\gamma\), exploding perlu \(\lambda_1 > 1/\gamma\); tanh γ = 1, sigmoid γ = 1/4. Paper menyebut \(\lambda_1\) "largest eigenvalue", tetapi pembuktiannya (pers. 6) memakai norma \(\lVert W^\top\rVert\), yaitu nilai singular terbesar. Untuk matriks tak-simetris keduanya berbeda (matriks Gaussian lab: \(\rho/\sigma_{\max}\) = 0,60). Ajarkan dengan nilai singular, seperti spesifikasi.

**Eksperimen (dihitung R08, data lengkap di sidecar `jacobian`).** RNN tanh n = 16, input d = 4, T = 60, \(W_{hh} = s\cdot Q\) dengan Q ortogonal (semua nilai singular = s), input \(x_t\sim N(0,1)\), norma spektral \(\lVert\partial h_T/\partial h_t\rVert_2\):

| s | jarak 1 | 5 | 10 | 20 | 40 | 60 | catatan |
|---|---|---|---|---|---|---|---|
| 0,5 (tanh) | 0,490 | 5,5·10⁻³ | 1,7·10⁻⁵ | 1,4·10⁻¹⁰ | 1,4·10⁻¹⁹ | 7,3·10⁻²⁹ | di bawah batas 0,5ᵏ |
| 0,9 (tanh) | 0,898 | 0,053 | 3,0·10⁻³ | 1,0·10⁻⁵ | 2,1·10⁻¹⁰ | 7,9·10⁻¹⁵ | jauh di bawah 0,9ᵏ (0,9⁶⁰ = 1,8·10⁻³) |
| 1,0 (tanh) | 1,000 | 0,082 | 6,9·10⁻³ | 6,7·10⁻⁵ | 6,3·10⁻⁹ | 5,5·10⁻¹³ | s = 1 pun memudar karena saturasi |
| 1,5 (tanh) | 1,50 | 0,863 | 0,459 | 0,060 | 3,8·10⁻³ | 9,9·10⁻⁵ | s > 1 belum tentu meledak |
| 3,0 (tanh) | 2,45 | 10,5 | 21,8 | 212 | 1.721 | 8,0·10⁴ | meledak |
| 1,1 (linear) | 1,10 | 1,61 | 2,59 | 6,73 | 45,3 | 304 | tepat 1,1ᵏ |
| 0,9 (linear) | 0,900 | 0,590 | 0,349 | 0,122 | 0,015 | 1,8·10⁻³ | tepat 0,9ᵏ |

Dengan input kecil (skala 0,1) tanh hampir tidak jenuh, sehingga s = 1,5 meledak (568 pada jarak 60). Pelajaran: laju tergantung **bobot dan isi state**; nilai singular memberi batas, bukan ramalan pasti. Dua cek autograd (`torch.autograd.functional.jacobian`) cocok dengan hasil kali manual sampai 10⁻¹⁶.

**Akibat bagi belajar.** Kontribusi token berjarak k ke gradien dikalikan norma di atas. Pada jarak 20 dengan s = 0,9, sinyal dari token jauh 10⁻⁵ kali lebih lemah daripada token terdekat, sehingga tenggelam oleh kontribusi jarak pendek. Bengio, Simard & Frasconi (1994) menganalisis kesulitan ini untuk ketergantungan jangka panjang.

**Obat.** Exploding: gradient clipping norma (diusulkan untuk RNN oleh Pascanu dkk. 2013; rumus di M05). Vanishing: clipping tidak membantu. Yang membantu adalah jalur aditif (LSTM, GRU), inisialisasi yang menjaga norma (mis. ortogonal; aturan praktis), dan jalur yang lebih pendek (attention, M09).

### 2.5 LSTM: cell state, empat komponen, jalur aditif (`s-lstm`)

**Intuisi.** LSTM memisahkan dua hal: **cell state** \(c_t\) sebagai ban berjalan memori jangka panjang, dan **hidden state** \(h_t\) sebagai keluaran yang terlihat. Tiga gate berupa sakelar lunak bernilai 0–1 yang dihitung dari \(x_t\) dan \(h_{t-1}\): forget gate memilih berapa banyak memori lama dipertahankan, input gate memilih berapa banyak kandidat ditulis, output gate memilih berapa banyak memori ditampilkan.

**Persamaan persis (docstring `nn.LSTM`, torch 2.16.0; urutan blok bobot `W_ii|W_if|W_ig|W_io`).**
$$\begin{aligned}
i_t &= \sigma(W_{ii}x_t + b_{ii} + W_{hi}h_{t-1} + b_{hi}) & f_t &= \sigma(W_{if}x_t + b_{if} + W_{hf}h_{t-1} + b_{hf})\\
g_t &= \tanh(W_{ig}x_t + b_{ig} + W_{hg}h_{t-1} + b_{hg}) & o_t &= \sigma(W_{io}x_t + b_{io} + W_{ho}h_{t-1} + b_{ho})\\
c_t &= f_t\odot c_{t-1} + i_t\odot g_t & h_t &= o_t\odot\tanh(c_t)
\end{aligned}$$
\(g_t\) disebut "cell gate" di dokumentasi PyTorch; isinya kandidat memori di rentang (−1, 1). Implementasi manual dengan `chunk(4)` dalam urutan i, f, g, o cocok dengan `nn.LSTM` sampai 6,9·10⁻¹⁸ (float64).

**Penurunan wajib: \(\partial c_t/\partial c_{t-1} = f_t\).** Dalam satu langkah, \(f_t, i_t, g_t\) bergantung pada \(x_t\) dan \(h_{t-1}\), tidak langsung pada \(c_{t-1}\). Maka turunan parsial (dengan \(h_{t-1}\), jadi gate, dianggap tetap):
$$\frac{\partial c_t}{\partial c_{t-1}} = \mathrm{diag}(f_t) \quad\Rightarrow\quad \frac{\partial c_T}{\partial c_t}\Big|_{\text{jalur aditif}} = \prod_{k=t+1}^{T}\mathrm{diag}(f_k)$$
Bandingkan dengan RNN: tidak ada perkalian dengan matriks \(W_{hh}\) dan tidak ada \(\tanh'\) di jalur ini. Bila \(f_k\approx 1\), hasil kalinya ≈ 1 dan sinyal bertahan. Inilah gagasan "constant error carousel" LSTM asli (Hochreiter & Schmidhuber 1997; abstrak xLSTM menyebut constant error carousel dan gating sebagai "central ideas" LSTM). Jacobian **penuh** juga memuat jalur lewat \(h_t\) → gate langkah berikutnya, sehingga bisa lebih besar atau lebih kecil dari \(\prod f\).

**Eksperimen Jacobian penuh (dihitung R08).** LSTM n = 16, d = 4, T = 60, bobot \(N(0,1)/\sqrt{\text{fan-in}}\) dari `Rng(18)`, semua bias 0 kecuali bias forget \(b_f\). \(\lVert\partial c_T/\partial c_t\rVert_2\) (penuh) / \(\max_j\prod_k f_{k,j}\) (jalur aditif):

| \(b_f\) | rata-rata f | jarak 10 | jarak 30 | jarak 60 |
|---|---|---|---|---|
| −2 | 0,155 | 1,5·10⁻⁵ / 2,8·10⁻⁹ | 1,6·10⁻¹⁵ / 6,7·10⁻²⁷ | 1,0·10⁻²⁹ / 7,6·10⁻⁵⁴ |
| 0 | 0,507 | 9,7·10⁻³ / 9,1·10⁻⁴ | 7,2·10⁻⁶ / 1,9·10⁻⁹ | 1,4·10⁻¹⁰ / 3,1·10⁻¹⁹ |
| 1 | 0,707 | 0,198 / 0,036 | 0,012 / 9,7·10⁻⁵ | 2,0·10⁻⁴ / 4,1·10⁻⁹ |
| 3 | 0,934 | 0,981 / 0,684 | 1,050 / 0,254 | 1,081 / 0,073 |
| 5 | 0,989 | 1,682 / 0,943 | 3,326 / 0,855 | 12,29 / 0,732 |

Tiga pelajaran: (1) LSTM **bisa** menjaga gradien, tetapi hanya bila forget gate dekat 1; itu harus dipelajari atau diinisialisasi. (2) Dengan \(b_f \le 0\) LSTM memudar hampir secepat RNN. (3) Dengan \(b_f\) = 5 normanya tumbuh: LSTM masih bisa meledak, jadi clipping tetap dipakai.

**Contoh hitung satu langkah (skalar, dihitung R08 dan dicek `nn.LSTMCell`).** x = 1, \(h_{0}\) = 0,5, \(c_{0}\) = 0,8; \(W_{i\cdot}\) = [1; 1; 1; 1], \(W_{h\cdot}\) = [−2; 2; 0; −2] untuk (i, f, g, o), bias 0.
- Pra-aktivasi: \(a_i = 1 - 2(0{,}5) = 0\); \(a_f = 1 + 2(0{,}5) = 2\); \(a_g = 1 + 0 = 1\); \(a_o = 0\).
- Gate: i = σ(0) = 0,5; f = σ(2) = 0,880797; g = tanh(1) = 0,761594; o = 0,5.
- \(c_1 = 0{,}880797\cdot 0{,}8 + 0{,}5\cdot 0{,}761594 = 0{,}704638 + 0{,}380797 = 1{,}085435\).
- \(h_1 = 0{,}5\cdot\tanh(1{,}085435) = 0{,}5\cdot 0{,}795206 = 0{,}397603\).
- \(\partial c_1/\partial c_0 = f = 0{,}8808\): 88% "jejak" memori lama terbawa, apa pun isi kandidatnya.

**Sejarah yang sering keliru.** LSTM 1997 belum punya forget gate. Forget gate ditambahkan Gers, Schmidhuber & Cummins (2000), "Learning to Forget: Continual Prediction with LSTM" (Neural Computation 12(10):2451–2471). Greff dkk. (2017) menyebut "vanilla LSTM" yang umum dipakai menggabungkan perubahan Gers dkk. ke LSTM asli, termasuk peephole connections. **`nn.LSTM` PyTorch tidak punya peephole** (lihat persamaannya). Greff dkk. menjalankan 5.400 percobaan (±15 tahun CPU) dan menyimpulkan tidak ada varian yang nyata lebih baik dari LSTM standar; forget gate dan fungsi aktivasi keluaran adalah komponen paling kritis.

**Bias forget.** Jozefowicz, Zaremba & Sutskever (2015) mengevaluasi lebih dari sepuluh ribu arsitektur RNN dan menulis: "adding a bias of 1 to the LSTM's forget gate closes the gap between the LSTM and the GRU". PyTorch menginisialisasi **semua** bobot dan bias dari \(U(-1/\sqrt{h}, 1/\sqrt{h})\) (dicek: h = 64 → rentang ±0,125, varians 0,00520 vs teori 0,00521), jadi bias forget awal ≈ 0. Untuk bias forget 1, isi `bias_ih_l0[h:2h]` = 1 dan `bias_hh_l0[h:2h]` = 0 (dua bias dijumlahkan).

**Jumlah parameter dan `proj_size`.** Per layer per arah: \(4[h(d+h) + 2h]\); LSTM(10, 20) = **2.560**. Dengan `proj_size = p` (LSTMP, Sak dkk. 2014, arXiv 1402.1128 yang dirujuk dokumentasi PyTorch): \(h_t = W_{hr}h_t\) berdimensi p, `weight_hh_l0` menjadi (4h, p), dan ada `weight_hr_l0` (p, h). Total \(4h(d+p) + 8h + ph\); LSTM(10, 20, proj_size = 5) = **1.460**. `proj_size ≥ hidden_size` → `ValueError: proj_size has to be smaller than hidden_size`. Di CPU torch 2.16.0 muncul peringatan "LSTM with projections is not supported with oneDNN. Using default implementation."

**Miskonsepsi.** "LSTM menghapus masalah vanishing gradient." Ia hanya menyediakan jalur yang **bisa** menjaga gradien bila forget gate terbuka; tabel di atas menunjukkan LSTM dengan \(b_f\) = 0 tetap memudar, dan `lab-ketergantungan-panjang` menunjukkan akurasi LSTM mulai turun di luar jarak yang dilatih (0,90 pada jarak 25 setelah dilatih sampai jarak 15).

### 2.6 GRU, RNN dua arah, RNN bertumpuk (`s-gru`)

**Persamaan persis (docstring `nn.GRU`, torch 2.16.0; urutan blok `W_ir|W_iz|W_in`).**
$$\begin{aligned}
r_t &= \sigma(W_{ir}x_t + b_{ir} + W_{hr}h_{t-1} + b_{hr}) & z_t &= \sigma(W_{iz}x_t + b_{iz} + W_{hz}h_{t-1} + b_{hz})\\
n_t &= \tanh\big(W_{in}x_t + b_{in} + r_t\odot(W_{hn}h_{t-1} + b_{hn})\big) & h_t &= (1 - z_t)\odot n_t + z_t\odot h_{t-1}
\end{aligned}$$
Update gate z memainkan peran forget gate dan input gate sekaligus (keduanya dipasangkan: simpan z, tulis 1 − z). Tidak ada cell state terpisah dan tidak ada output gate. Jalur aditifnya: \(\partial h_t/\partial h_{t-1}\) memuat suku \(\mathrm{diag}(z_t)\).

**GRU asli Cho dkk. (2014), pers. (5)–(8):** \(r = \sigma(W_r x + U_r h_{t-1})\), \(z = \sigma(W_z x + U_z h_{t-1})\), \(h_t = z\odot h_{t-1} + (1-z)\odot\tilde h_t\), \(\tilde h_t = \phi\big(Wx + U(r\odot h_{t-1})\big)\), tanpa bias. Bedanya dengan PyTorch: reset dikalikan ke \(h_{t-1}\) **sebelum** matriks U, sedangkan PyTorch mengalikannya ke \((W_{hn}h_{t-1} + b_{hn})\) **sesudah** matriks. Dengan bobot yang sama, enam langkah, selisih maksimum \(h_6\) = **0,296** (dihitung R08). Rumus dokumentasi PyTorch cocok dengan `nn.GRU` sampai 2,8·10⁻¹⁷. Nama "GRU" dan perbandingan sistematis dengan LSTM berasal dari Chung dkk. (2014): unit bergerbang lebih baik dari unit tanh, dan "we found GRU to be comparable to LSTM".

**Parameter.** \(3[h(d+h) + 2h]\): GRU(10, 20) = **1.920**, 75% dari LSTM berukuran sama. Contoh lain (dicek): d = 88, h = 64 → RNN 9.856, GRU 29.568, LSTM 39.424.

**RNN dua arah** (Schuster & Paliwal 1997). Satu RNN membaca kiri→kanan, satu lagi kanan→kiri, keluarannya digabung per posisi (`output` berdimensi 2h). Model ini melihat masa depan, jadi **tidak bisa** dipakai sebagai language model kiri-ke-kanan untuk generasi; dipakai sebagai encoder (M09). Di PyTorch, `h_n` berisi state akhir arah maju dan arah mundur; untuk arah mundur, state "akhir" ada di **posisi 0** pada `output` (dicek: `output[:, 0, h:] == h_n[1]`, sedangkan `output[:, -1, h:] != h_n[1]`).

**RNN bertumpuk.** `num_layers = L`: input layer l adalah \(h^{(l-1)}_t\). Parameter layer ≥ 2 memakai d = h (atau 2h bila dua arah). `dropout = p` hanya dipasang pada keluaran setiap layer **kecuali yang terakhir**; dengan `num_layers = 1` PyTorch memberi peringatan dan dropout tidak berefek.

**Sekuens ber-padding.** Batch berisi kalimat berbeda panjang dipadatkan dengan `pad_sequence`. Tanpa packing, RNN tetap memproses token padding, sehingga `h_n` adalah state **sesudah** padding (dicek: `h_n` = `output[0, 2]` untuk kalimat sepanjang 2 yang dipad ke 3). Dengan `pack_padded_sequence`, RNN berhenti di panjang asli: `h_n` = state di token terakhir yang sah, dan `pad_packed_sequence` mengisi posisi padding dengan `padding_value`.

### 2.7 char-RNN dan neuron yang bisa ditafsirkan (`s-char-rnn`)

**Karpathy (21 Mei 2015), "The Unreasonable Effectiveness of Recurrent Neural Networks".** RNN/LSTM tingkat karakter dilatih memprediksi karakter berikutnya, lalu di-sample untuk menulis. Contoh di tulisan itu: esai Paul Graham, Shakespeare, Wikipedia (data Hutter Prize 100 MB), LaTeX geometri aljabar, kode sumber Linux. Dua pengamatan yang dipakai lab:
- **Urutan belajar:** "the model first discovers the general word-space structure and then rapidly starts to learn the words; First starting with the short words and then eventually the longer ones." Pada 300 iterasi model mulai mengenal tanda kutip dan titik.
- **Neuron:** pada model Wikipedia ada neuron yang menyala di dalam URL dan mati di luarnya; neuron yang menyala di dalam lingkungan markdown `[[ ]]` (dan baru menyala setelah "[" kedua); neuron yang nilainya berubah hampir linear sepanjang lingkup `[[ ]]`; dan neuron yang padam tepat sesudah "w" pertama di "www". Karpathy sendiri mengingatkan kesimpulan ini "slightly hand-wavy" karena representasinya sangat terdistribusi.

**Karpathy, Johnson & Fei-Fei (2015, arXiv 1506.02078)** memeriksanya secara sistematis: ada "interpretable cells that keep track of long-range dependencies such as line lengths, quotes and brackets", dan perbandingan dengan n-gram menelusuri keunggulan LSTM ke ketergantungan struktural jarak jauh.

**Rekaman run mainan R08 (GRU, teks UU 28/2014).** Teks bersih aset `teks-uu28-2014` (resep R03 §7.4), huruf kecil, V = 48 karakter, 90% awal latih / 10% akhir validasi; entropi unigram 4,239 bit/karakter. GRU 48 unit + Linear (16.464 parameter), batch 8 × 32 karakter, Adam lr 0,01, clipping 1,0:

| langkah | validasi (bit/karakter) | sampel (suhu 0,8, awalan "pasal ") |
|---|---|---|
| 0 | 5,600 | `pasal  m9zql,“j9kh1o”-y:5ek xw41mlhx95m98…` |
| 100 | 3,205 | `pasal perama yankarsia kent duk mehak mertanyanga di pertana…` |
| 200 | 2,750 | `pasal perbelurunkaronan tek dutum hakntaran yanga di pasta…` |
| 400 | 2,192 | `pasal 63 (1) harkar, ayat (2) kemehak molaktar, atas sebagai…` |
| 600 | 1,931 | `pasal 6 tampu peneronesi di putum hak toral yang dal mahi lamp pasal 13 (1)…` |
| 1.000 | 1,787 | `pasal 76 dalam pasal 66 5 (tau pelanggaran tali perluan paling dimaksud…` |

Polanya sama dengan Karpathy: spasi dan panjang kata dulu, lalu kata fungsi pendek ("di", "yang", "hak"), lalu struktur dokumen ("pasal N (1) … ayat (2)"). Neuron: korelasi terbaik dengan "di dalam kurung" r = −0,41 (unit 12), dengan "huruf vs bukan huruf" r = −0,52 (unit 9), dengan "angka" r = +0,34 (unit 47). Jujur: model sekecil ini menghasilkan neuron yang **cukup** bisa ditafsirkan, tidak setajam contoh Karpathy.

**Temperature saat sampling** (rumus milik M03, kenop decoding di M26): suhu 0,3 → teks rapi tetapi berulang ("dimaksud pada ayat (1) dilakukan pengadilan … pengadilan"); 0,8 → seimbang; 1,5 → kacau ("pasal hadalah dana rkusut menjading…").

### 2.8 ELMo dan embedding kontekstual (`s-elmo`)

**Intuisi.** Embedding statis (M07) memberi satu vektor per kata. "ikan" di "kucing mengejar ikan" (hewan) dan "budi makan ikan" (makanan) mendapat vektor sama. ELMo mengambil **state internal language model** yang sudah membaca seluruh kalimat, sehingga vektor sebuah token bergantung pada konteksnya. Bahasa Mini sengaja menaruh "ikan" di dua kelas untuk contoh ini.

**Definisi (Peters dkk. 2018).** Dua LM dilatih: maju (\(p(t_k\mid t_1..t_{k-1})\)) dan mundur (\(p(t_k\mid t_{k+1}..t_N)\)). Untuk token k, biLM berlapis L memberi 2L + 1 representasi: representasi token tanpa konteks \(h_{k,0}\) dan, untuk tiap layer j, gabungan state maju dan mundur \(h_{k,j}\). Model tugas mempelajari kombinasi berbobot (pers. 1 paper):
$$\mathrm{ELMo}_k^{task} = \gamma^{task}\sum_{j=0}^{L} s_j^{task}\, h_{k,j}^{LM}$$
dengan \(s^{task}\) bobot yang dinormalisasi softmax ("softmax-normalized weights") dan \(\gamma\) skala keseluruhan yang menurut paper penting untuk membantu optimisasi (lampiran A.2). Pengantar paper melaporkan pembagian kerja antar layer: state LSTM yang lebih tinggi menangkap makna yang bergantung konteks (bisa dipakai untuk word sense disambiguation), state yang lebih rendah memodelkan sintaks (bisa dipakai untuk part-of-speech tagging).

**Arsitektur yang dilaporkan.** L = 2 layer biLSTM dengan 4.096 unit dan proyeksi 512 dimensi, residual dari layer pertama ke kedua; representasi token tanpa konteks dari 2.048 filter konvolusi n-gram karakter, dua highway layer, dan proyeksi ke 512. Dilatih 10 epoch pada 1B Word Benchmark; rata-rata perplexity maju dan mundur 39,7 (pembanding: 30,0 untuk CNN-BIG-LSTM maju). Menambah ELMo ke model yang ada memperbaiki state of the art di enam tugas, "including up to 20% relative error reductions".

**Mengapa penting di cerita kursus.** ELMo (Feb 2018) adalah salah satu titik awal "pretrain dulu pada teks mentah, lalu pakai representasinya untuk tugas lain". Beberapa bulan kemudian GPT-1 dan BERT memakai Transformer untuk gagasan yang sama (M14). Embedding kontekstual modern untuk pencarian ada di M28.

### 2.9 Batas model rekuren dan jalan ke attention (`s-batas-rnn`)

**Tiga batas.**
1. **Serial.** \(h_t\) butuh \(h_{t-1}\). Training satu sekuens butuh T langkah berurutan; GPU tidak bisa memparalelkan sepanjang waktu. Attention menghitung semua posisi sekaligus saat training.
2. **Memori berukuran tetap.** Seluruh masa lalu diperas ke h angka. Attention menyimpan representasi setiap token (KV cache yang tumbuh, M17) dan bisa melihat ke belakang langsung.
3. **Jalur panjang.** Informasi dari token t ke T melewati T − t transformasi nonlinear, dan gradien melewati hasil kali Jacobian yang sama panjangnya. Attention memberi jalur sepanjang O(1) antara dua posisi mana pun.

**Tabel banding (Vaswani dkk. 2017, Tabel 1; n = panjang, d = dimensi).**

| lapisan | kompleksitas per lapisan | operasi berurutan minimum | panjang jalur maksimum |
|---|---|---|---|
| Self-attention | \(O(n^2\cdot d)\) | \(O(1)\) | \(O(1)\) |
| Rekuren | \(O(n\cdot d^2)\) | \(O(n)\) | \(O(n)\) |
| Konvolusi | \(O(k\cdot n\cdot d^2)\) | \(O(1)\) | \(O(\log_k n)\) |
| Self-attention terbatas (lingkungan r) | \(O(r\cdot n\cdot d)\) | \(O(1)\) | \(O(n/r)\) |

Sisi baik RNN yang harus disebut: saat **inferensi** per token, RNN hanya memperbarui state berukuran tetap (biaya dan memori konstan terhadap panjang konteks), sedangkan attention penuh membaca seluruh KV cache. Abstrak xLSTM 7B menyebut "linear compute scaling with sequence length and constant memory usage" sebagai alasan memakai arsitektur rekuren untuk inferensi cepat.

**Riset RNN 2024–2026 (dua paragraf; rincian milik M21).** Beck dkk. (2024, arXiv 2405.04517) memperkenalkan xLSTM: exponential gating dengan normalisasi dan stabilisasi, sLSTM (memori skalar dengan memory mixing baru) dan mLSTM (memori matriks dengan aturan update kovarians, sepenuhnya paralel saat training). xLSTM 7B (arXiv 2503.13427, 17 Mar 2025) mengklaim performa setara LLM 7B sejenis dengan inferensi lebih cepat dan efisien daripada model berbasis Llama dan Mamba; bobot dan kodenya terbuka. Feng dkk. (2024, arXiv 2410.01201, "Were RNNs All We Needed?") menyederhanakan LSTM dan GRU menjadi minLSTM dan minGRU: gate tidak lagi bergantung pada \(h_{t-1}\), sehingga training bisa diparalelkan, dengan parameter lebih sedikit dan klaim performa kompetitif.

Pada 2026 garis xLSTM berlanjut di riset, bukan sebagai flagship baru: Hauzenberger dkk. (arXiv 2603.15590, Mar 2026) mendistilasi LLM attention (keluarga Llama, Qwen, Olmo) ke model hibrida berbasis xLSTM dan melaporkan siswa yang memulihkan sebagian besar performa guru; Hartl dkk. (arXiv 2606.12364, Jun 2026) membandingkan xLSTM, Mamba-2, dan Gated DeltaNet pada pretraining model kode, distilasi, dan model deret waktu, dan menyimpulkan xLSTM paling kuat secara keseluruhan (klaim penulis, kelompok yang sama dengan pembuat xLSTM). Gagasan "state berukuran tetap yang diperbarui berulang" juga hidup di linear attention berbasis delta rule yang dipasang hibrida di model terbuka 2026 (M18) dan di state-space model (M21). Pencarian R08 tidak menemukan rilis xLSTM skala LLM baru pada 2026.

## 3. Detail arsitektur & layer

Semua jumlah parameter di bagian ini dicek dengan `sum(p.numel() for p in model.parameters())` di torch 2.16.0+cpu (`[dijalankan]`). B = ukuran batch, T = panjang sekuens.

### 3A. Rumus parameter per layer per arah (PyTorch, dua bias)

| modul | rumus | contoh d = 10, h = 20 | d = 88, h = 64 | d = 300, h = 512 |
|---|---|---|---|---|
| `nn.RNN` / `nn.RNNCell` | \(h(d+h) + 2h\) | 640 | 9.856 | 416.768 |
| `nn.GRU` / `nn.GRUCell` | \(3[h(d+h) + 2h]\) | 1.920 | 29.568 | 1.250.304 |
| `nn.LSTM` / `nn.LSTMCell` | \(4[h(d+h) + 2h]\) | 2.560 | 39.424 | 1.667.072 |
| `nn.LSTM(proj_size=p)` | \(4h(d+p) + 8h + ph\) | p = 5: 1.460 | — | — |

Layer ke-l ≥ 2 memakai d = h (atau 2h bila dua arah; p atau 2p bila memakai proyeksi). Contoh dicek: `num_layers=2, bidirectional=True` (d = 10, h = 20): RNN 3.760, GRU 11.280, LSTM 15.040; LSTM dengan `proj_size=5` 5.840.

### 3B. Nama dan bentuk tensor bobot `nn.LSTM(d, h, num_layers=L, bidirectional=True, proj_size=p)`

| nama | bentuk | isi |
|---|---|---|
| `weight_ih_l0` | (4h, d) | blok baris berurutan W_ii, W_if, W_ig, W_io |
| `weight_ih_l{k}`, k ≥ 1 | (4h, 2h) atau (4h, 2p) | input = keluaran dua arah layer sebelumnya |
| `weight_hh_l{k}` | (4h, h) atau (4h, p) | W_hi, W_hf, W_hg, W_ho |
| `bias_ih_l{k}`, `bias_hh_l{k}` | (4h,) | dua bias; yang efektif adalah jumlahnya |
| `weight_hr_l{k}` | (p, h) | hanya bila `proj_size > 0` |
| `…_reverse` | sama | arah mundur, hanya bila `bidirectional=True` |

`nn.GRU` sama dengan 3h baris (`W_ir | W_iz | W_in`), `nn.RNN` dengan h baris. Semua diinisialisasi \(U(-1/\sqrt{h}, 1/\sqrt{h})\).

### 3C. NPLM untuk `lab-nplm` (konteks 3, m = 8, H = 64, V = 88)

| layer | operasi | hyperparameter | shape keluaran | parameter |
|---|---|---|---|---|
| input | indeks 3 token konteks (pad `<s>`) | konteks n − 1 = 3 | (B, 3) | 0 |
| C | lookup embedding lalu konkatenasi | m = 8 | (B, 3, 8) → (B, 24) | 704 |
| H, d | Linear 24 → 64 lalu tanh | H = 64 | (B, 64) | 1.600 |
| U, b | Linear 64 → 88 (logit) | V = 88 | (B, 88) | 5.720 |
| loss | softmax + cross-entropy | — | skalar | 0 |
| **total** | | | | **8.024** |

Rumus umum tanpa direct connections: \(Vm + (n-1)mH + H + HV + V\). Konteks 6, m = 8: 9.560; konteks 6, m = 16, H = 128: 25.176.

### 3D. Language model rekuren untuk `lab-ketergantungan-panjang` (rekaman R08)

| layer | RNN | GRU | LSTM | shape keluaran |
|---|---|---|---|---|
| `nn.Embedding(88, 16)` | 1.408 | 1.408 | 1.408 | (B, T, 16) |
| sel rekuren (16 → 32, `batch_first=True`) | 1.600 | 4.800 | 6.400 | (B, T, 32) |
| `nn.Linear(32, 88)` | 2.904 | 2.904 | 2.904 | (B, T, 88) |
| **total** | **5.912** | **9.112** | **10.712** | |

Varian RNN H = 64: sel 5.248, keluaran 5.720, total 12.376 (dihitung dari rumus). NPLM pembanding: jendela 6 (m 16, H 64) 13.336; jendela 10: 17.432.

### 3E. char-RNN untuk `lab-char-rnn` (V = 48 karakter, input one-hot)

| layer | operasi | shape keluaran | parameter (H = 48) | parameter (H = 64) |
|---|---|---|---|---|
| one-hot | indeks karakter → vektor 48 | (B, T, 48) | 0 | 0 |
| `nn.GRU(48, H)` | rekurensi | (B, T, H) | 14.112 | 21.888 |
| `nn.Linear(H, 48)` | logit karakter | (B, T, 48) | 2.352 | 3.120 |
| **total** | | | **16.464** | **25.008** |

Di JavaScript, perkalian matriks dengan one-hot cukup diganti mengambil kolom: biaya per token ≈ \(3H^2\) (rekurensi) + \(48H\) (keluaran) perkalian.

### 3F. LSTM rancangan tangan untuk `lab-lstm-gate`

`nn.LSTM(input_size=5, hidden_size=2)` = \(4[2(5+2) + 4]\) = **72** parameter (kebanyakan nol). Token one-hot `[A, B, x, y, ]]`; unit 0 = m (memori), unit 1 = s (bendera "sudah mulai"). Pembacaan pada token `]` (sama dengan §7.4): tebakan "A" bila \(h_m > 0{,}01\), "B" bila \(h_m < -0{,}01\), selain itu "tidak tahu". Bobot persis di §7.4.

### 3G. Konfigurasi bersumber

| model | konfigurasi | sumber |
|---|---|---|
| NPLM Brown MLP10 | n = 5, h = 100, m = 30, tanpa direct, dicampur trigram; \(|V|\) = 16.383; PPL uji 252 | Bengio dkk. 2003, Tabel 1 |
| NPLM AP MLP10 | n = 6, h = 60, m = 100, direct, dicampur trigram; \(|V|\) = 17.964; PPL uji 109; 11.904.264 parameter (dihitung dari rumus) | Bengio dkk. 2003, §3 dan Tabel 2 |
| LSTM Zaremba medium / large | 2 layer, dibentangkan 35 langkah; 20M / 66M parameter (angka tabel AWD-LSTM); PTB uji 82,7 / 78,4 | Zaremba dkk. 2014; Merity dkk. 2017 Tabel 1 |
| AWD-LSTM | 3 layer LSTM, weight tying; PTB 24M parameter, WT2 33M | Merity dkk. 2017 Tabel 1–2 |
| ELMo biLM | 2 layer biLSTM, 4.096 unit, proyeksi 512, residual layer 1→2; CNN karakter 2.048 filter + 2 highway + proyeksi 512; 10 epoch 1B Word Benchmark | Peters dkk. 2018 |
| xLSTM 7B | 7 miliar parameter; bobot, kode model, dan kode training terbuka (abstrak menyebutnya "open-source"). Bobot di Hugging Face `NX-AI/xLSTM-7b` berlisensi NXAI Community License, yang berbasis Llama 3 Community License dengan Bagian 2 "Additional Commercial Terms" yang berbeda. | Beck dkk. 2025 (arXiv 2503.13427), abstrak; berkas LICENSE repo HF (dibuka verifikator 24 Des 2026) |

## 4. Kode terverifikasi & referensi fungsi

Versi terpasang (introspeksi 2026-12-24, `.work/venv`): **torch 2.16.0+cpu**, Python 3.12.10, numpy 2.5.5. Signature diambil dengan `inspect.signature`. Untuk `nn.RNN`, `nn.LSTM`, dan `nn.GRU`, `inspect.signature` hanya memberi `(*args, **kwargs)`, jadi signature konstruktor diambil dari baris pertama docstring dan dari `nn.RNNBase.__init__`. Dokumentasi resmi: `https://docs.pytorch.org/docs/2.16/generated/<nama>.html` (tujuh halaman fungsi modul ini dicek: HTTP 200, judul "… PyTorch 2.16 documentation").

### 4.1 `rnn_dari_nol.py` — sel RNN dan BPTT manual `[dijalankan]`

```python
import torch
torch.manual_seed(0)
DT = torch.float64

def rnn_forward(X, h0, Wxh, Whh, b):
    """X: (T, d); h0: (n,); Wxh: (n, d); Whh: (n, n); b: (n,). Kembalikan list h_0..h_T."""
    hs = [h0]
    for t in range(X.shape[0]):
        hs.append(torch.tanh(Wxh @ X[t] + Whh @ hs[-1] + b))
    return hs

def loss_fn(hs, Wy, targets):
    """Jumlah cross-entropy prediksi token berikutnya dari setiap h_t (t = 1..T)."""
    L = 0.0
    for t, y in enumerate(targets, start=1):
        logits = Wy @ hs[t]
        L = L + torch.logsumexp(logits, 0) - logits[y]
    return L

def bptt_manual(X, h0, Wxh, Whh, b, Wy, targets):
    hs = rnn_forward(X, h0, Wxh, Whh, b)
    dWxh, dWhh, db, dWy = [torch.zeros_like(W) for W in (Wxh, Whh, b, Wy)]
    dh_next = torch.zeros_like(h0)                       # gradien dari langkah t+1
    for t in range(len(targets), 0, -1):
        p = torch.softmax(Wy @ hs[t], 0)
        dlogits = p.clone(); dlogits[targets[t - 1]] -= 1.0   # p - y
        dWy += torch.outer(dlogits, hs[t])
        dh = Wy.T @ dlogits + dh_next                    # dua jalur bertemu di h_t
        da = (1 - hs[t] ** 2) * dh                       # turunan tanh
        dWxh += torch.outer(da, X[t - 1]); dWhh += torch.outer(da, hs[t - 1]); db += da
        dh_next = Whh.T @ da                             # diteruskan ke h_{t-1}
    return dWxh, dWhh, db, dWy, dh_next
```
Uji (T = 6, d = 3, n = 4, V = 5, target [1, 3, 0, 2, 4, 1]) — keluaran nyata:
```text
Wxh: maks |manual - autograd| = 5.55e-16
Whh: maks |manual - autograd| = 1.11e-16
b: maks |manual - autograd| = 4.44e-16
Wy: maks |manual - autograd| = 1.39e-16
gradcheck: True
loss: 10.34799795881217
nn.RNN vs manual h_T: 0.0
```
Jebakan yang muncul saat menjalankan: `float(L)` pada tensor ber-`requires_grad` memicu `UserWarning` di torch 2.16.0; pakai `L.item()`. `gradcheck` dijalankan dengan float64 (float32 sering gagal, lihat kartu `gradcheck` di R05). Waktu total < 10 detik termasuk impor torch.

### 4.2 `lstm_gate_inspect.py` — LSTM berbobot rancangan `[dijalankan]`

```python
import torch, torch.nn as nn
TOK = ["A", "B", "x", "y", "]"]
K1, K2, K3, K4, KS, WIS = 8.0, 10.0, 5.0, 8.0, 8.0, -21.0

def make_lstm(dtype=torch.float64):
    m = nn.LSTM(5, 2, dtype=dtype)                 # unit 0 = memori m, unit 1 = bendera s
    Wih = torch.zeros(8, 5); Whh = torch.zeros(8, 2); b = torch.zeros(8)
    # baris: 0 i_m, 1 i_s, 2 f_m, 3 f_s, 4 g_m, 5 g_s, 6 o_m, 7 o_s  (urutan blok i, f, g, o)
    b[0] = K1; Whh[0, 1] = WIS                     # i_m terbuka hanya bila bendera s masih 0
    b[1] = KS                                      # i_s selalu terbuka
    b[2] = K2                                      # f_m ~ 1: simpan
    b[3] = -KS                                     # f_s ~ 0: bendera ditulis ulang
    Wih[4, 0], Wih[4, 1] = K3, -K3                 # g_m: +1 untuk A, -1 untuk B
    b[5] = KS                                      # g_s ~ +1
    Wih[6, 4], b[6] = 2 * K4, -K4                  # o_m terbuka hanya pada ']'
    b[7] = KS                                      # o_s selalu terbuka
    with torch.no_grad():
        m.weight_ih_l0.copy_(Wih); m.weight_hh_l0.copy_(Whh); m.bias_ih_l0.copy_(b); m.bias_hh_l0.zero_()
    return m

def jejak(seq, dtype=torch.float64):
    """Cetak i, f, g, o, c, h per langkah (rumus dokumentasi; sama dengan nn.LSTM)."""
    m = make_lstm(dtype); W, U = m.weight_ih_l0, m.weight_hh_l0; bias = m.bias_ih_l0 + m.bias_hh_l0
    h = torch.zeros(2, dtype=dtype); c = torch.zeros(2, dtype=dtype)
    with torch.no_grad():
        for s in seq:
            x = torch.zeros(5, dtype=dtype); x[TOK.index(s)] = 1
            i, f, g, o = (W @ x + U @ h + bias).chunk(4)
            i, f, g, o = i.sigmoid(), f.sigmoid(), g.tanh(), o.sigmoid()
            c = f * c + i * g; h = o * c.tanh()
            print(s, *(f"{n} {[round(v, 5) for v in t.tolist()]}" for n, t in zip("ifgoch", (i, f, g, o, c, h))))
    return h

jejak(list("AxByB]"))
```
Keluaran nyata ([unit m, unit s]; spasi dirapikan):
```text
A  i [0.99966, 0.99966] f [0.99995, 0.00034] g [0.99991, 1.0] o [0.00034, 0.99966] c [0.99957, 0.99966] h [0.00026, 0.7612]
x  i [0.00034, 0.99966] f [0.99995, 0.00034] g [0.0, 1.0]     o [0.00034, 0.99966] c [0.99953, 1.0]     h [0.00026, 0.76134]
B  i [0.00034, 0.99966] f [0.99995, 0.00034] g [-0.99991, 1.0] o [0.00034, 0.99966] c [0.99914, 1.0]    h [0.00026, 0.76134]
y  i [0.00034, 0.99966] f [0.99995, 0.00034] g [0.0, 1.0]     o [0.00034, 0.99966] c [0.9991, 1.0]      h [0.00026, 0.76134]
B  i [0.00034, 0.99966] f [0.99995, 0.00034] g [-0.99991, 1.0] o [0.00034, 0.99966] c [0.99871, 1.0]    h [0.00026, 0.76134]
]  i [0.00034, 0.99966] f [0.99995, 0.00034] g [0.0, 1.0]     o [0.99966, 0.99966] c [0.99867, 1.0]     h [0.76078, 0.76134]
```
Jejak manual vs `nn.LSTM`: selisih maksimum 2,9·10⁻¹¹ (float32) dan 0,0 (float64).

### 4.3 Inti `nplm.py` dan `char_rnn.py` `[smoke]`

```python
class NPLM(nn.Module):                      # Bengio 2003 tanpa direct connections
    def __init__(self, V, ctx, m, H):
        super().__init__()
        self.C = nn.Embedding(V, m); self.hid = nn.Linear(ctx * m, H); self.out = nn.Linear(H, V)
    def forward(self, X):                   # X: (B, ctx) indeks token
        x = self.C(X).flatten(1)            # (B, ctx*m)
        return self.out(torch.tanh(self.hid(x)))   # logit (B, V)

class CharGRU(nn.Module):
    def __init__(self, V, H):
        super().__init__(); self.V = V
        self.gru = nn.GRU(V, H, batch_first=True); self.out = nn.Linear(H, V)
    def forward(self, idx, h=None):         # idx: (B, T)
        o, h = self.gru(F.one_hot(idx, self.V).float(), h)
        return self.out(o), h               # logit (B, T, V), state (1, B, H)

# satu langkah training (sama untuk keduanya; urutan langkah mengikuti R05 §2.11)
logits = model(X)                           # NPLM: (B, V); CharGRU: ambil [0]
loss = F.cross_entropy(logits.reshape(-1, V), Y.reshape(-1))
opt.zero_grad(set_to_none=True); loss.backward()
torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
```
Potongan di atas dijalankan persis (30 langkah pada satu batch acak tetap, 4 detik): NPLM 8.024 parameter, loss awal 4,476 (ln 88 = 4,477) → 0,1 (overfit satu batch, cek sehat ala R05); CharGRU 16.464 parameter, 3,887 (ln 48 = 3,871) → 2,076. Hasil smoke yang dipakai di §2 dan §7 (CPU mesin pembuat, dua proses lain berjalan): NPLM 1.500 langkah 5–15 detik per konfigurasi; GRU char 1.000 langkah 21,7 detik waktu training murni (H = 48) dan 24,9 detik (H = 64). Semua di bawah batas 60 detik.

### 4.4 Perilaku API yang dicek `[dijalankan]`

```text
LSTM(10,20,proj=5): weight_ih_l0 (80, 10), weight_hh_l0 (80, 5), bias_ih_l0 (80,), bias_hh_l0 (80,), weight_hr_l0 (5, 20) -> 1460
nn.LSTM(5,7,num_layers=2,batch_first=True), input (3, 11, 5) -> output (3, 11, 7), h_n (2, 3, 7), c_n (2, 3, 7)
bidirectional, batch_first: output (3, 11, 14), h_n (2, 3, 7); out[:, -1, 7:] == h_n[1]? False; out[:, 0, 7:] == h_n[1]? True
unbatched GRU(5,7), input (11, 5) -> output (11, 7), h_n (1, 7)
proj_size=3: output (3, 11, 3), h_n (1, 3, 3), c_n (1, 3, 7)
nn.LSTM(5, 7, dropout=0.5) -> UserWarning "... non-zero dropout expects num_layers greater than 1 ..."
pad_sequence([1,2,3],[4,5],[6]) default -> [[1,4,6],[2,5,0],[3,0,0]]   (T x B)
pad_sequence(..., batch_first=True, padding_side='left') -> [[1,2,3],[0,4,5],[0,0,6]]
pack_padded_sequence(lengths [2,3], enforce_sorted=True) -> RuntimeError "`lengths` array must be sorted in decreasing order ..."
PackedSequence(enforce_sorted=False): data [3,1,4,2,5], batch_sizes [2,2,1], sorted_indices [1,0]
lengths berisi 0 -> RuntimeError "Length of all samples has to be greater than 0 ..."
nn.RNN(3, 4, nonlinearity='sigmoid') -> ValueError "Unknown nonlinearity 'sigmoid'. Select from 'tanh' or 'relu'."
repr(nn.RNN(3, 4, nonlinearity='relu')) -> "RNN(3, 4)"   (relu tidak tampil)
```

### 4.5 Kartu fungsi

**`torch.nn.RNN`** — `RNN(input_size, hidden_size, num_layers=1, nonlinearity='tanh', bias=True, batch_first=False, dropout=0.0, bidirectional=False, device=None, dtype=None)`; `forward(input, hx=None) -> (output, h_n)`. Versi: torch 2.16.0. Dok: https://docs.pytorch.org/docs/2.16/generated/torch.nn.RNN.html

| parameter | tipe | default | arti |
|---|---|---|---|
| `input_size` | int | — | d, fitur per langkah |
| `hidden_size` | int | — | h |
| `num_layers` | int | 1 | RNN bertumpuk |
| `nonlinearity` | str | `'tanh'` | `'tanh'` atau `'relu'` saja |
| `bias` | bool | True | False menghapus `b_ih` dan `b_hh` |
| `batch_first` | bool | False | input/output (N, L, ·); **tidak** berlaku untuk `hx`/`h_n` |
| `dropout` | float | 0.0 | dropout di antara layer, bukan setelah layer terakhir |
| `bidirectional` | bool | False | D = 2 |
| `device`, `dtype` | — | None | lokasi dan tipe parameter |

Return: `output` (L, N, D·h) atau (N, L, D·h) bila `batch_first`, (L, D·h) untuk input tanpa batch; `h_n` (D·num_layers, N, h). Jebakan: `hx` default nol; `repr` tidak menampilkan `nonlinearity`; dengan `PackedSequence` keluarannya juga packed.

**`torch.nn.LSTM`** — `LSTM(input_size, hidden_size, num_layers=1, bias=True, batch_first=False, dropout=0.0, bidirectional=False, proj_size=0, device=None, dtype=None)`; `forward(input, hx=None) -> (output, (h_n, c_n))`, `hx = (h_0, c_0)`. Dok: https://docs.pytorch.org/docs/2.16/generated/torch.nn.LSTM.html

| parameter | tipe | default | arti |
|---|---|---|---|
| `input_size`, `hidden_size`, `num_layers`, `bias`, `batch_first`, `dropout`, `bidirectional`, `device`, `dtype` | | | sama dengan `nn.RNN` |
| `proj_size` | int | 0 | > 0: LSTM dengan proyeksi, \(h_t = W_{hr}h_t\); harus < `hidden_size` |

Return: `output` (L, N, D·H_out) (atau batch-first); `h_n` (D·num_layers, N, H_out); `c_n` (D·num_layers, N, H_cell), dengan H_out = `proj_size` bila > 0, selain itu `hidden_size`. Jebakan: urutan blok gate **i, f, g, o**; dua bias dijumlahkan; `h_n[-1]` = state akhir layer teratas (untuk satu arah sama dengan `output[:, -1]`); untuk dua arah, state akhir arah mundur ada di `output[:, 0, H:]`; `h_n.view(num_layers, D, N, H_out)` untuk memisahkan layer dan arah; tidak ada peephole; peringatan oneDNN untuk `proj_size` di CPU.

**`torch.nn.GRU`** — `GRU(input_size, hidden_size, num_layers=1, bias=True, batch_first=False, dropout=0.0, bidirectional=False, device=None, dtype=None)`; `forward(input, hx=None) -> (output, h_n)`. Dok: https://docs.pytorch.org/docs/2.16/generated/torch.nn.GRU.html. Parameter sama dengan `nn.RNN` tanpa `nonlinearity`. Return seperti `nn.RNN`. Jebakan: urutan blok **r, z, n**; reset gate dikalikan **sesudah** \(W_{hn}h + b_{hn}\) (beda dengan Cho 2014); konvensi \(h_t = (1-z)n + z h_{t-1}\) (z besar = simpan).

**`torch.nn.LSTMCell`** — `LSTMCell(input_size: int, hidden_size: int, bias: bool = True, device=None, dtype=None) -> None`; `forward(input: Tensor, hx: tuple[Tensor, Tensor] | None = None) -> tuple[Tensor, Tensor]`. Dok: https://docs.pytorch.org/docs/2.16/generated/torch.nn.LSTMCell.html

| parameter | tipe | default | arti |
|---|---|---|---|
| `input_size` | int | — | d |
| `hidden_size` | int | — | h |
| `bias` | bool | True | dua bias `bias_ih`, `bias_hh` berbentuk (4h,) |

Input (N, d) atau (d,); `hx = (h, c)` masing-masing (N, h) atau (h,), default nol. Return `(h_1, c_1)` berbentuk sama. Atribut `weight_ih` (4h, d), `weight_hh` (4h, h). Jebakan: hanya **satu langkah**, loop waktu ditulis sendiri (cocok untuk lab dan untuk mengubah gate); tidak punya `num_layers`, `dropout`, atau `batch_first`; nama atribut tanpa akhiran `_l0` (beda dengan `nn.LSTM`).

**`torch.nn.utils.rnn.pad_sequence`** — `pad_sequence(sequences: Tensor | list[Tensor], batch_first: bool = False, padding_value: float = 0.0, padding_side: str = 'right') -> Tensor`. Dok: https://docs.pytorch.org/docs/2.16/generated/torch.nn.utils.rnn.pad_sequence.html

| parameter | tipe | default | arti |
|---|---|---|---|
| `sequences` | list[Tensor] | — | tiap tensor (L_i, *) |
| `batch_first` | bool | False | False → (T, B, *); True → (B, T, *) |
| `padding_value` | float | 0.0 | nilai isian |
| `padding_side` | str | `'right'` | `'left'` menaruh padding di depan |

Return tensor (T, B, *) atau (B, T, *), T = panjang terpanjang. Jebakan: default **bukan** batch-first; untuk indeks token, padding 0 bisa bertabrakan dengan token ber-id 0 (pakai id padding khusus atau `ignore_index` di loss).

**`torch.nn.utils.rnn.pack_padded_sequence`** — `pack_padded_sequence(input: Tensor, lengths: Tensor | list[int], batch_first: bool = False, enforce_sorted: bool = True) -> PackedSequence`. Dok: https://docs.pytorch.org/docs/2.16/generated/torch.nn.utils.rnn.pack_padded_sequence.html

| parameter | tipe | default | arti |
|---|---|---|---|
| `input` | Tensor | — | batch ber-padding (T, B, *) atau (B, T, *) |
| `lengths` | Tensor atau list[int] | — | panjang asli tiap anggota batch; **tensor harus di CPU** |
| `batch_first` | bool | False | tata letak `input` |
| `enforce_sorted` | bool | True | True menuntut panjang urut menurun; False mengurutkan otomatis |

Return `PackedSequence(data, batch_sizes, sorted_indices, unsorted_indices)`. Jebakan: urutan tidak menurun + `enforce_sorted=True` → `RuntimeError`; panjang 0 → `RuntimeError`; menurut docstring, `enforce_sorted=True` hanya perlu untuk ekspor ONNX; elemen di luar `lengths` dipotong.

**`torch.nn.utils.rnn.pad_packed_sequence`** — `pad_packed_sequence(sequence: PackedSequence, batch_first: bool = False, padding_value: float = 0.0, total_length: int | None = None) -> tuple[Tensor, Tensor]`. Dok: https://docs.pytorch.org/docs/2.16/generated/torch.nn.utils.rnn.pad_packed_sequence.html

| parameter | tipe | default | arti |
|---|---|---|---|
| `sequence` | PackedSequence | — | keluaran RNN yang packed |
| `batch_first` | bool | False | tata letak keluaran |
| `padding_value` | float | 0.0 | isian posisi padding |
| `total_length` | int atau None | None | pad sampai panjang ini; `ValueError` bila lebih kecil dari panjang maksimum |

Return `(padded, lengths)`; urutan batch dikembalikan ke urutan asli. Jebakan: `h_n` dari RNN yang menerima `PackedSequence` sudah berupa state di token sah terakhir, tidak perlu di-unpack; tanpa packing, `h_n` adalah state sesudah token padding.

## 5. Angka penting & praktik industri

### 5.1 Tabel perplexity historis (hanya dari tabel paper; deliverable 6)

**Penn Treebank** versi praproses Mikolov (vocabulary 10.000; token latih/validasi/uji 929.590 / 73.761 / 82.431 menurut tabel statistik Merity dkk. 2016). Perplexity per kata, model tunggal. Semua baris kecuali dua terakhir disalin dari **Tabel 1 Merity, Keskar & Socher (2017, AWD-LSTM)**; tanda ‡ pada kolom parameter disalin dari tabel asli.

| tahun model | model | parameter | validasi | uji |
|---|---|---|---|---|
| 2012 (Mikolov & Zweig) | KN-5 | 2M‡ | − | 141,2 |
| 2012 | KN5 + cache | 2M‡ | − | 125,7 |
| 2012 | RNN | 6M‡ | − | 124,7 |
| 2012 | RNN-LDA | 7M‡ | − | 113,7 |
| 2012 | RNN-LDA + KN-5 + cache | 9M‡ | − | 92,0 |
| 2014 (Zaremba dkk.) | LSTM medium (2 layer, dropout) | 20M | 86,2 | 82,7 |
| 2014 | LSTM large | 66M | 82,2 | 78,4 |
| 2016 (Gal & Ghahramani) | Variational LSTM large | 66M | 77,9 ± 0,3 | 75,2 ± 0,2 |
| 2016 (Inan dkk.) | Variational LSTM (tied) + augmented loss | 51M | 71,1 | 68,5 |
| 2016 (Zilly dkk.) | Variational RHN (tied) | 23M | 67,9 | 65,4 |
| 2016 (Zoph & Le) | NAS Cell (tied) | 54M | − | 62,4 |
| 2017 (Melis dkk.) | 4-layer skip connection LSTM (tied) | 24M | 60,9 | 58,3 |
| 2017 (Merity dkk.) | AWD-LSTM 3 layer (tied) | 24M | 60,0 | 57,3 |
| 2017 | AWD-LSTM + continuous cache pointer | 24M | 53,9 | 52,8 |
| 2019 (Dai dkk.) | Transformer-XL (tanpa finetuning; abstrak paper) | — | — | 54,5 |
| 2019 (Radford dkk.) | GPT-2 1542M, **zero-shot** (Tabel 3 paper GPT-2) | 1.542M | — | 35,76 |

Catatan kondisi: (1) Dari tabel Zaremba dkk. (2014) sendiri: LSTM tanpa regularisasi 120,7 / 114,5, dan "deep RNN" Pascanu dkk. (2013) 107,5. (2) Baris "cache" memakai memori tambahan saat evaluasi, jadi bukan perbandingan arsitektur murni. (3) GPT-2 **tidak dilatih** pada PTB (dilatih di WebText, dievaluasi zero-shot dengan detokenizer yang dapat dibalik menurut paper), sehingga angkanya tidak setara dengan baris lain. Tampilkan dengan pemisah visual dan catatan.

**WikiText-2** (token latih 2.088.628; Merity dkk. 2016). AWD-LSTM 33M: validasi 68,6 / uji 65,8; dengan cache 53,8 / 52,0 (Tabel 2 AWD-LSTM). GPT-2 1542M zero-shot: 18,34.

**WikiText-103** (token latih 103.227.021). Dari tabel Transformer-XL (Dai dkk. 2019): LSTM + Neural cache (Grave dkk. 2016) 40,8; QRNN (Merity dkk. 2018, 151M) 33,0; Transformer-XL Standard (151M) 24,0; Transformer-XL Large (257M) 18,3. GPT-2 1542M zero-shot: 17,48.

**Neural LM pertama (Bengio dkk. 2003).** Brown: n-gram terbaik 312 → MLP 252. AP News: KN-5 117 → MLP 109. Paper menyebut "difference of about 24% on Brown and about 8% on AP News". Selisih itu dihitung relatif terhadap perplexity MLP ((312 − 252)/252 = 24%). Sebagai penurunan dari perplexity n-gram, besarnya 19% (Brown) dan 7% (AP News). Detail di §2.1.

**RNN LM untuk ASR (Mikolov dkk. 2010, WSJ, Tabel 1).** Data latih 200K kata: KN5 336 → KN5 + RNN 271. 1M kata: 287 → 225. 6,4M kata: 221 → 156 (WER 13,5 → 11,7).

### 5.2 Ukuran dan biaya

| hal | angka | sumber |
|---|---|---|
| Training NPLM AP News | 5 epoch ≈ 3 minggu dengan 40 CPU | Bengio dkk. 2003 §4 |
| LSTM Zaremba | 2 layer, dibentangkan 35 langkah, state akhir minibatch diteruskan | Zaremba dkk. 2014 §4.1 |
| ELMo biLM | 2 × biLSTM 4.096 unit, proyeksi 512; 10 epoch 1B Word Benchmark; PPL rata-rata 39,7 | Peters dkk. 2018 |
| Studi varian LSTM | 5.400 run (±15 tahun CPU) | Greff dkk. 2017 |
| Pencarian arsitektur RNN | > 10.000 arsitektur dievaluasi | Jozefowicz dkk. 2015 |
| xLSTM 7B | 7 miliar parameter, bobot terbuka | arXiv 2503.13427 |
| Model mainan kursus | 5.912–25.176 parameter; 5–50 detik CPU per run | dihitung R08 |

### 5.3 Praktik (bersumber dan aturan praktis)

- **Bias forget gate 1** saat inisialisasi LSTM (Jozefowicz dkk. 2015). Default PyTorch tidak melakukannya.
- **Gradient clipping norma** untuk RNN (Pascanu dkk. 2013); nilai ambangnya dipilih per tugas (aturan praktis; M05 punya resep umum).
- **GRU atau LSTM, bukan RNN biasa**, untuk ketergantungan lebih dari beberapa langkah (Chung dkk. 2014; percobaan §7.6). Pilihan GRU vs LSTM biasanya ditentukan percobaan: Chung dkk. menemukan keduanya sebanding.
- **Truncated BPTT** dengan state diteruskan antar segmen (Zaremba dkk. 2014: 35 langkah).
- **Weight tying** embedding–softmax untuk LM (AWD-LSTM memakainya; Inan dkk. 2016, Press & Wolf 2016 menurut paper AWD-LSTM).
- **Packing** untuk batch kalimat berbeda panjang supaya state akhir benar dan komputasi tidak terbuang (perilaku dicek §4.4).
- **Hindari `torch.jit`** di kode pendamping: frontend `torch.jit` dihapus di torch 2.16 (FACTS §2). Tutorial lama yang menulis LSTM kustom dengan `torch.jit.script` tidak berjalan lagi.
- *Aturan praktis:* untuk lab dan kode mainan, Adam dengan lr 0,005–0,01 dan clipping 1,0 konvergen dalam ratusan langkah (lihat §7). RNN biasa lebih sensitif terhadap lr (§7.6: lr 0,002 gagal, 0,01 berhasil sebagian).

## 6. Perkembangan terbaru 2025–2026

Modul ini fondasi; perkembangan arsitektur rekuren modern milik M18 (linear attention, delta rule) dan M21 (SSM, RNN generasi baru). Yang perlu disebut di `s-batas-rnn`:

| tanggal | rilis / riset | sumber primer | mengapa penting |
|---|---|---|---|
| 7 Mei 2024 (v2 6 Des 2024) | xLSTM: exponential gating, sLSTM, mLSTM berstate matriks | arXiv 2405.04517 | penerus langsung LSTM dari kelompok Hochreiter |
| 2 Okt 2024 (v3 Nov 2024) | minLSTM dan minGRU ("Were RNNs All We Needed?") | arXiv 2410.01201 | gate tanpa \(h_{t-1}\) → training paralel; LSTM/GRU dipangkas |
| 17 Mar 2025 | xLSTM 7B | arXiv 2503.13427 | RNN skala LLM dengan bobot terbuka; klaim inferensi lebih cepat dari Llama dan Mamba berukuran sama |
| 16 Mar 2026 (v2 6 Jul 2026) | Distilasi LLM attention ke hibrida xLSTM | arXiv 2603.15590 | jalur "ubah Transformer jadi rekuren" untuk efisiensi |
| 10 Jun 2026 | Perbandingan xLSTM, Mamba-2, Gated DeltaNet | arXiv 2606.12364 | klaim penulis: xLSTM terbaik secara keseluruhan pada tugas kode dan deret waktu |
| 2026 | Linear attention berbasis delta rule dipasang hibrida di flagship terbuka | FACTS §4, rinci di M18 | "RNN berstate matriks" kini dikirim di produk |

Pencarian R08 (24 Des 2026) tidak menemukan rilis model xLSTM skala LLM yang lebih baru dari xLSTM 7B. Di sisi perkakas, introspeksi torch 2.16.0 cocok dengan dokumentasi 2.16 untuk ketujuh fungsi modul ini; catatan rilis torch tidak diperiksa khusus untuk RNN. Perubahan yang pasti berdampak pada tutorial RNN lama adalah hilangnya frontend `torch.jit` (FACTS §2).

## 7. Spesifikasi lab interaktif

Ketentuan umum. RNG = `IMG.rng(seed)` (mulberry32 + Box–Muller) yang punya replika Python bit-per-bit (`vai_rng.Rng`); urutan pengambilan ditulis per lab. Korpus Bahasa Mini dari `TXT.mini.corpus(n, seed)` (v1). Lab berlabel `training live` memakai `NN.mlp` (sudah ada) dan `NN.rnn` (prioritas 2, FOUNDATION-SPEC §3.2). Bila `NN.rnn` belum ada, lab menampilkan **rekaman run mainan R08** dari sidecar (`char_rnn`, `ketergantungan_panjang`) dengan label "rekaman (Python, model mainan, ≤ 60 detik CPU)". Semua angka training di bawah adalah hasil `[smoke]` R08 dan hanya bisa dicocokkan secara statistik (float32 JS vs float32/64 PyTorch, urutan operasi berbeda): toleransi ditulis per vektor uji.

### 7.1 `lab-nplm` — Neural LM Jendela Tetap (2D, training live)

**Tujuan.** Melatih NPLM Bengio di browser pada Bahasa Mini dan membandingkannya dengan Kneser–Ney dan lantai eksak. *Yang harus disadari:* model menebak konteks yang belum pernah muncul karena kata serupa punya vektor serupa; peta embedding mengelompok sendiri tanpa label kelas.

**Data.** Latih `TXT.mini.corpus(20000, 1)` (142.615 token terprediksi); uji `TXT.mini.corpus(2000, 2)` (14.229 token). Opsi "data sedikit": latih `corpus(2000, 1)`. Contoh: setiap posisi prediksi diberi konteks n−1 token sebelumnya, dipad `<s>` di awal kalimat; target termasuk `</s>`. Vocabulary 88 (urutan v1).

**Model dan RNG (sama dengan uji Python R08).**
- Tabel embedding C (88 × m): `IMG.rng(seed)`, 88·m kali `normal()` baris-utama, dikali 0,5.
- MLP: `NN.mlp([ctx·m, 64, 88], {act: 'tanh', out: 'linear', init: 'xavier', seed})`. `NN.mlp` memakai `IMG.rng(seed + 1)` dan bobot \(s\cdot\mathrm{normal}()\) dengan \(s = \sqrt{2/(\text{in}+\text{out})}\), bias 0; replika Python R08 memakai urutan yang sama.
- Batch: `IMG.rng(seed + 2)`, indeks contoh = `floor(u · N_latih)`, 128 per langkah.
- Loss `NN.xent(Y, label, 88)`; gradien embedding = keluaran `net.backward(dY)` (B × ctx·m) yang dijumlahkan ke baris C yang dipakai; Adam (β 0,9/0,999, eps 10⁻⁸) untuk MLP dan C, lr 0,01. Default seed 8.

**Pseudo-code.**
```text
X_tr, Y_tr = contoh(korpus_latih, ctx); X_te, Y_te = contoh(korpus_uji, ctx)
C = randn(88, m, rng(seed)) * 0.5; net = NN.mlp([ctx*m, 64, 88], {act:'tanh', init:'xavier', seed})
untuk langkah 1..1500:
    idx = 128 indeks dari rng(seed+2)
    E = gabung(C[X_tr[idx]])                        # (128, ctx*m)
    Y = net.forward(E); {loss, grad} = NN.xent(Y, Y_tr[idx], 88)
    net.zero(); dE = net.backward(grad); net.adam({lr: 0.01})
    gC = scatter_add(dE → baris C); adam_update(C, gC)
    tiap 100 langkah: PPL_uji = exp(rata2 xent pada X_te); gambar kurva; perbarui peta embedding
```
**Kontrol.** Panjang konteks 1–6 (default 3); dimensi embedding m ∈ {2, 4, 8, 16} (default 8); data 20.000 / 2.000 kalimat; tombol "Latih 1.500 langkah", "Langkah demi langkah", "Reset"; seed.

**Visual.** (a) Kurva PPL uji vs langkah (sumbu y log) dengan garis horizontal: lantai eksak 2,921 (Bahasa Mini v1) dan KN orde ctx+1 (dihitung `TXT.ngram(ctx+1, {level:'word', smoothing:'kn'})` atau dari tabel vektor uji). (b) Peta 2D embedding: langsung bila m = 2, selain itu `VEC.pca(C, 2)`; warna per kelas (NAMA, HEWAN, BENDA, MAKANAN, TEMPAT, SIFAT, ANGKA, kerja transitif, kerja intransitif, suara, fungsi); token yang tidak pernah muncul di korpus (`?`, dan, sangat, tidak, lalu, karena, siapa, apa, mana) digambar abu-abu dengan label "tak pernah dilatih". (c) Panel "konteks baru": tiga konteks uji yang tidak ada di data latih; tampilkan top-3 NPLM, top-3 KN, dan distribusi benar `TXT.mini.nextDist`.

**Vektor uji** (`[smoke]` R08; toleransi PPL ±0,08 karena float dan urutan operasi):
1. Jumlah parameter eksak: ctx 3, m 8 → 8.024; ctx 6, m 16 → 13.336; ctx 1, m 2 → 6.088.
2. Loss uji awal ≈ ln 88 = 4,477 (PPL awal teramati 84–98 tergantung konfigurasi).
3. ctx 3, m 8, 1.500 langkah → PPL uji ≈ 3,58 (KN-4: 3,396; lantai 2,921).
4. ctx 6, m 8, 1.500 langkah → ≈ 3,18 (KN-7: 3,095; KN-6: 3,098).
5. ctx 1, m 8 → ≈ 4,81 (KN-2: 4,583).
6. ctx 6, m 8, posisi berkonteks baru (5,24% posisi uji): NPLM ≈ 1,58 vs KN-7 1,965 vs kebenaran 1,475.
7. Data 2.000 kalimat, ctx 6, m 8, 1.000 langkah → ≈ 3,33 vs KN-7 3,482 (KN-4 3,685; KN-6 3,455).

**Kasus tepi.** m = 2 memberi PPL lebih buruk (ctx 3: 3,83) tetapi peta tanpa PCA; ctx = 1 ≈ bigram; pada data 2.000 kalimat kurva uji naik lagi sesudah ±1.000 langkah (overfit) — tampilkan titik minimum. Perhitungan PPL uji penuh (14.229 contoh) cukup tiap 100 langkah supaya tidak memperlambat.

**Anggaran waktu.** ±3 juta MAC per langkah (forward + backward, B = 128) → 1.500 langkah ≈ 4,5 G MAC; dengan GEMM WASM `NN` diperkirakan beberapa detik (aturan praktis; ukur saat build).

### 7.2 `lab-rnn-unroll-3d` — RNN Dibentangkan Sepanjang Waktu (3D)

**Tujuan.** *Yang harus disadari:* matriks yang sama dipakai di setiap langkah, dan seluruh masa lalu harus muat di satu vektor.

**Data dan bobot (eksak, tanpa training).** h = 6, input one-hot atas 88 token Bahasa Mini. `IMG.rng(80)`: \(W_{xh}\) (6 × 88, baris-utama) = 0,8 · `normal()`, lalu \(W_{hh}\) (6 × 6) = (0,9/√6) · `normal()`; b = 0; \(h_0 = 0\). \(\sigma_{\max}(W_{hh})\) = 1,5571. Parameter versi PyTorch (dua bias) 6·(88 + 6) + 12 = 576. Kalimat bawaan: "kucing yang makan nasi itu mengeong ." dan kembarannya "anjing yang makan nasi itu menggonggong ."; pengguna boleh memilih kalimat `TXT.mini.sample`.

**Algoritma.** \(h_t = \tanh(W_{hh}h_{t-1} + W_{xh}[:, \text{id}(x_t)])\) — kolom \(W_{xh}\) sama dengan perkalian one-hot.

**Visual.** Rantai T sel di sepanjang sumbu waktu (`V3.box` per sel, `V3.lanes` untuk jalur waktu). Di dalam/di atas tiap sel: 6 batang `h_t` (tinggi = |nilai|, warna divergen biru–merah). Token di bawah sel. Panah \(h_{t-1}\to h_t\) semua berwarna dan berlabel sama "\(W_{hh}\) (matriks yang sama)". Tombol "Lipat/Bentangkan" menganimasikan rantai menjadi satu sel dengan panah melingkar (G2). Klik sel t → panel 2D: \(W_{hh}h_{t-1}\) (6 angka) + kolom \(W_{xh}\) (6 angka) = pra-aktivasi → tanh → \(h_t\). Mode "ganti token pertama": hitung ulang dengan kalimat kembar dan tampilkan \(\lVert h_t - h_t'\rVert\) per langkah sebagai kurva kecil.

**Kontrol.** Pilih kalimat; geser langkah aktif; skala \(W_{hh}\) (0,5–2,0; default 1 = bobot di atas) untuk mengulang pelajaran §2.4; tombol lipat.

**Vektor uji** (dihitung R08, numpy float64; toleransi 10⁻⁵):
1. \(W_{xh}[0, 0..1]\) = [−0,133785; −0,540576]; \(W_{hh}[0,0]\) = 0,317479 (memeriksa urutan RNG; dikoreksi verifikator, sebelumnya tertulis −0,0154202, lihat §15).
2. "kucing" → \(h_1\) = [−0,259391; 0,923283; 0,791887; 0,710497; −0,215635; −0,345499].
3. "yang" → \(h_2\) = [0,722214; 0,282422; −0,979522; 0,891252; 0,714527; 0,780575].
4. "mengeong" → \(h_6\) = [0,516428; −0,704580; −0,932800; 0,852352; −0,860100; 0,062467]; "." → \(h_7\) = [0,811551; −0,232960; 0,632705; 0,939586; −0,962919; 0,091738].
5. \(\lVert h_t - h_t'\rVert\) kalimat "kucing…" vs "anjing…": 1,8185; 1,0343; 0,4013; 0,1158; 0,0505; 1,3355; 0,6996. Perbedaan token pertama memudar dalam 4 langkah (0,05 di "itu"), lalu muncul lagi hanya karena token keenam memang berbeda.

**Kasus tepi.** Kalimat terpanjang Bahasa Mini 10 kata + `</s>` (11 sel); token `<s>` tidak dimasukkan; skala \(W_{hh}\) besar membuat batang jenuh di ±1 (lihat tanh).

### 7.3 `lab-gradien-memudar` — Gradien yang Memudar (2D, simulasi)

**Tujuan.** Norma \(\partial h_T/\partial h_t\) terhadap jarak, dihitung sungguhan. *Yang harus disadari:* pada RNN biasa pengaruh token lama turun eksponensial; pada LSTM bisa dijaga bila forget gate dekat 1, tetapi tidak otomatis.

**Data RNN (eksak).** n = 16, d = 4, T = 60. `IMG.rng(8)`: \(W_0\) (16 × 16, baris-utama, `normal()`), lalu \(W_x\) (16 × 4, `normal()` / 2), lalu \(X\) (60 × 4, `normal()`). Mode "ortogonal" (default): \(Q\) = Gram–Schmidt termodifikasi pada **kolom** \(W_0\) (urutan j = 0..15, kurangi proyeksi ke kolom 0..j−1, lalu normalkan); \(W_{hh} = s\cdot Q\). Mode "Gaussian": \(W_{hh} = s\cdot W_0/\sigma_{\max}(W_0)\) (σ_max lewat `IMG.la.svd` atau power iteration 200 kali). b = 0, \(h_0 = 0\), \(h_t = \tanh(W_{hh}h_{t-1} + W_x(\text{skala}_x\cdot x_t))\); mode "linear" membuang tanh.

**Algoritma Jacobian.**
```text
G = I (16x16)
untuk k = T turun ke 1:
    D = (linear ? 1 : 1 - h_k^2)          # vektor 16
    G = G · (diag(D) · W_hh)              # sekarang G = dh_T / dh_{k-1}
    jarak = T - k + 1; simpan ||G||_2 (σ_max lewat IMG.la.svd 16x16) dan ||G||_F
garis batas: s^jarak (hanya bermakna untuk mode ortogonal)
```
**Data LSTM (eksak).** n = 16, d = 4, T = 60. `IMG.rng(18)`: \(W_{ih}\) (64 × 4, `normal()`/2), \(W_{hh}\) (64 × 16, `normal()`/4), \(X\) (60 × 4). Bias 0 kecuali blok forget = \(b_f\). Urutan blok i, f, g, o. Jacobian satu langkah atas state s = [h; c] (32 × 32):
- \(\partial c_k/\partial c_{k-1} = \mathrm{diag}(f)\)
- \(\partial c_k/\partial h_{k-1} = \mathrm{diag}(c_{k-1}f(1-f))W_{hf} + \mathrm{diag}(g\,i(1-i))W_{hi} + \mathrm{diag}(i(1-g^2))W_{hg}\)
- \(\partial h_k/\partial c_{k-1} = \mathrm{diag}(o(1-\tanh^2 c_k))\,\mathrm{diag}(f)\)
- \(\partial h_k/\partial h_{k-1} = \mathrm{diag}(\tanh(c_k)\,o(1-o))W_{ho} + \mathrm{diag}(o(1-\tanh^2 c_k))\,\partial c_k/\partial h_{k-1}\)

Kalikan dari k = T mundur seperti RNN; tampilkan \(\lVert\partial c_T/\partial c_t\rVert_2\) (blok c–c hasil kali) dan, sebagai pembanding, "jalur aditif saja" \(\max_j\prod_k f_{k,j}\).

**Kontrol.** Model RNN/LSTM; s 0,5–3,0 (default 0,9); skala input 0–2 (default 1); mode ortogonal/Gaussian; tanh/linear; \(b_f\) −3…6 (default 0); sumbu y log 10⁻³⁰…10⁵.

**Visual.** Plot 2D: x = jarak 1–60, y = norma (log). Beberapa kurva bisa "disematkan" untuk perbandingan. Garis putus-putus \(s^{jarak}\). Teks pembacaan: "pada jarak 20 sinyal tersisa ×1,0·10⁻⁵". Panel kecil menampilkan σ_max dan radius spektral \(W_{hh}\) dan rata-rata |h|.

**Vektor uji** (dihitung R08, float64; toleransi relatif 10⁻⁶ untuk JS float64, 10⁻³ bila float32):
1. Cek RNG: \(W_0[0,0..1]\) = [−1,3607075; −1,3639989]; \(W_x[0,0]\) = −0,3994349; \(X[0,0..1]\) = [−0,3433278; −0,3623774]; \(\sigma_{\max}(W_0)\) = 7,1757082; \(Q[0,0..1]\) = [−0,5764975; −0,2503893]; \(\max|Q^\top Q - I|\) = 4,1·10⁻¹⁶.
2. Ortogonal, tanh, skala 1, s = 0,9: jarak 1/2/5/10/30/60 = 0,898323; 0,526084; 0,0529929; 3,000804·10⁻³; 5,993032·10⁻⁸; 7,889312·10⁻¹⁵ (rata-rata |h| 0,5933).
3. Ortogonal, tanh, s = 1,5: 1,498508; 1,633780; 0,862772; 0,459021; 0,0180494; 9,904243·10⁻⁵.
4. Ortogonal, **linear**, s = 1,1: tepat \(1{,}1^{k}\): 1,1; 1,21; 1,61051; 2,593742; 17,4494; 304,4816.
5. Ortogonal, tanh, skala input 0,1, s = 1,5: 1,499815; 2,073809; 3,666250; 4,936431; 8,793064; 567,9946 (meledak karena tanh tidak jenuh).
6. LSTM \(b_f\) = 0: \(\lVert\partial c_T/\partial c_t\rVert_2\) jarak 1/10/60 = 0,9722861; 9,723544·10⁻³; 1,361616·10⁻¹⁰; \(\max\prod f\) jarak 10/60 = 9,141719·10⁻⁴; 3,133345·10⁻¹⁹. LSTM \(b_f\) = 3: 0,9983757; 0,9806979; 1,081214; \(\prod f\): 0,6839286; 0,0731888. Cek tambahan: \(W_{ih}[0,0]\) = −0,5403275, \(W_{hh}[0,0]\) = −0,3621317.

**Kasus tepi.** Underflow di bawah ±10⁻³⁰⁰ (float64) → tampilkan "< 10⁻³⁰⁰"; mode linear dengan s ≥ 2 membuat \(h\) sendiri meledak (rata-rata |h| 10¹⁶) — beri peringatan "state meledak, bukan hanya gradien".

### 7.4 `lab-lstm-gate` — Inspektur Gate LSTM (2D)

**Tujuan.** LSTM kecil berbobot rancangan tangan untuk tugas "ingat simbol pertama sampai tanda tutup". *Yang harus disadari:* forget gate dekat 1 menahan informasi; input gate memilih kapan menulis; output gate memilih kapan memori ditampilkan.

**Tugas.** Sekuens: simbol pertama ∈ {A, B}, lalu 0–300 pengecoh dari {A, B, x, y}, lalu `]`. Pada `]`, jawaban benar = simbol pertama. Pengecoh A/B sengaja ada supaya model harus mengabaikan A/B yang datang belakangan.

**Bobot (format PyTorch `nn.LSTM(5, 2)`, token one-hot [A, B, x, y, ]], unit [m, s]).** K1 = 8, K2 = 10, K3 = 5, K4 = 8, KS = 8, W = −21. Semua entri lain 0, `bias_hh` = 0.

| baris (gate, unit) | `weight_ih` [A, B, x, y, ]] | `weight_hh` [m, s] | `bias_ih` | peran |
|---|---|---|---|---|
| i, m | 0 0 0 0 0 | 0, −21 | 8 | tulis memori hanya saat bendera s = 0 (langkah pertama) |
| i, s | 0 0 0 0 0 | 0, 0 | 8 | selalu tulis bendera |
| f, m | 0 0 0 0 0 | 0, 0 | 10 | simpan memori (f = 0,99995) |
| f, s | 0 0 0 0 0 | 0, 0 | −8 | bendera ditulis ulang tiap langkah |
| g, m | 5 −5 0 0 0 | 0, 0 | 0 | kandidat +1 (A), −1 (B), 0 (lainnya) |
| g, s | 0 0 0 0 0 | 0, 0 | 8 | kandidat bendera ≈ 1 |
| o, m | 0 0 0 0 16 | 0, 0 | −8 | tampilkan memori hanya pada `]` |
| o, s | 0 0 0 0 0 | 0, 0 | 8 | bendera selalu tampil |

Penalaran: pada t = 1, \(h_s = 0\) → \(i_m = \sigma(8)\) = 0,99966 dan memori menerima ±1. Mulai t = 2, \(h_s\) = 0,7613 → pra-aktivasi \(i_m\) = 8 − 21·0,7613 = −7,99 → \(i_m\) = 3,4·10⁻⁴: pintu tulis tertutup. \(f_m\) = σ(10) menjaga memori. Pada `]`, \(o_m\) = σ(8) membuka keluaran: \(h_m = 0{,}99966\cdot\tanh(c_m) \approx \pm 0{,}761\).

**Algoritma.** Forward LSTM persis persamaan §2.5 (urutan i, f, g, o). Pembacaan: \(h_m > 0{,}01\) → "A", \(h_m < -0{,}01\) → "B", selain itu "tidak tahu".

**Kontrol.** Tombol token A, B, x, y, `]`, hapus; "acak" dengan panjang pengecoh 0–300; "kasus terburuk" (A lalu k × B, k 1–4.000); slider K2 (bias forget memori, 0–10) dan K1 (kekuatan gerbang input, 2–12) untuk "merusak" desain.

**Visual.** Peta panas waktu × baris: \(i, f, g, o\) (skala 0–1; g skala −1..1) dan \(c, h\) (−1..1) untuk unit m dan s; token di sumbu x; kolom `]` disorot; kotak jawaban "Tebakan: A (h_m = 0,761)"; grafik kecil \(c_m\) vs waktu.

**Vektor uji** (dihitung R08, torch 2.16.0 `nn.LSTM`, float64; toleransi 10⁻⁵):
1. "AxByB]": jejak lengkap di §4.2; pada `]`: \(c\) = [0,99867; 1,0], \(h\) = [0,76078; 0,76134] → "A".
2. "BAAA]": \(c_m\) = −0,99957; −0,99919; −0,99880; −0,99842; −0,99837; pada `]` \(h_m\) = −0,76066 → "B" (A belakangan diabaikan).
3. "A]" → \(h_m\) = 0,761141; "B]" → −0,761141.
4. 6.020 sekuens acak (pengecoh 0–300, 20 per panjang, `vai_rng.Rng(808)`) → 0 salah; \(|h_m|\) minimum di `]` = 0,7509.
5. Kasus terburuk "A" + k × "B": k = 1.000 → \(h_m\) = 0,55333; k = 2.000 → 0,25797. Dengan aturan baca di atas (ambang 0,01): "A" sampai k = 2.735, "tidak tahu" untuk k = 2.736–2.794, dan "B" (salah) mulai k = 2.795. Tanda \(h_m\) berbalik di k = 2.765 (k = 2.764 → +0,00023; k = 2.765 → −0,00011). Penyebabnya kebocoran \(i_m\cdot g_m\) ≈ 3,35·10⁻⁴ per langkah.
6. Variasi K2 (A + L × x + `]`): K2 = 4 → \(h_m\) = 0,71432 (L 5), 0,15844 (L 100); K2 = 2 → 0,43541 (L 5), 0,06940 (L 20), 0,00154 (L 50, "tidak tahu"); K2 = 0 → 0,01561 (L 5).

**Kasus tepi.** Simbol pertama bukan A/B ("x]") → \(c_m\) = 0, \(h_m\) = 0 → "tidak tahu" (desain hanya menulis ±1 untuk A/B); `]` sebagai token pertama → \(h_m\) = 0; beberapa `]` berturut-turut tetap memberi jawaban yang sama.

### 7.5 `lab-char-rnn` — char-RNN Menulis (2D, training live)

**Tujuan.** GRU kecil tingkat karakter dilatih di browser pada teks Indonesia. *Yang harus disadari:* ejaan dan struktur kata muncul bertahap dari huruf acak.

**Data.** Teks UU No. 28 Tahun 2014 tentang Hak Cipta yang sudah dibersihkan (aset `teks-uu28-2014`, milik M03, resep R03 §7.4; tidak ada hak cipta atas peraturan perundang-undangan menurut Pasal 42 UU itu sendiri). Huruf kecil, `\n` → spasi, `"` → `”`; V = 48 karakter: `␠%(),-./0123456789:;abcdefghijklmnopqrstuvwxyz“”`. 90% awal latih (98.924 karakter), 10% akhir validasi (10.992).

**Model.** GRU(48 → H) + Linear(H → 48), input one-hot. Default H = 48 (16.464 parameter); opsi H = 64 (25.008). Batch 8 potongan × 32 karakter, awal potongan `floor(u·(N_latih − 33))` dari `IMG.rng(8)`; Adam lr 0,01 (H 64: 0,005), clipping norma 1,0; truncated BPTT 32 langkah, state awal nol per potongan.

**Pseudo-code.**
```text
untuk langkah 1..1000:
    8 potongan x[0..32] dari teks latih (rng)
    forward GRU 32 langkah, logit tiap langkah; loss = rata2 xent(logit_t, x_{t+1})
    backward BPTT 32 langkah; clip 1.0; adam
    tiap 100 langkah: bpc_val (potongan 256, state diteruskan), sampel 160 karakter dari "pasal " pada suhu T
```
**Kontrol.** Mulai/jeda; temperature 0,2–2,0 (default 0,8) yang langsung membangkitkan ulang sampel; H 48/64; pilih neuron 0..H−1 untuk peta panas; tombol "cari neuron" (unit dengan |korelasi| terbesar terhadap fitur: di dalam kurung / huruf / angka).

**Visual.** Kurva bit/karakter validasi dengan garis entropi unigram 4,239; daftar sampel per checkpoint (100, 200, 400, 600, 1.000); peta panas aktivasi satu neuron di atas 300 karakter teks validasi (warna per karakter seperti Karpathy).

**Vektor uji** (rekaman `[smoke]` R08, PyTorch; toleransi bpc ±0,15 karena JS ≠ PyTorch):
1. Parameter: H 48 → 16.464; H 64 → 25.008.
2. bpc validasi awal ≈ log₂ 48 = 5,585 (teramati 5,600).
3. H 48: langkah 100/200/400/600/1.000 → 3,205 / 2,750 / 2,192 / 1,931 / 1,787.
4. H 64: 3,254 / 2,852 / 2,162 / 1,898 / 1,680.
5. Sampel langkah 1.000 (suhu 0,8): `pasal 76 dalam pasal 66 5 (tau pelanggaran tali perluan paling dimaksud dala7 molohoni pidana denda antar lamu pencipta.` — kriteria lulus di JS: ≥ 50% token-spasi di sampel langkah 1.000 adalah kata yang ada di teks latih (aturan praktis; ukur saat build).
6. Neuron (H 48): |r| terbaik dalam-kurung 0,41, huruf 0,52, angka 0,34.

**Kasus tepi.** Temperature → 0 = greedy (berulang); temperature 2 = hampir acak; teks tempelan pengguna dengan karakter di luar 48 simbol dipetakan ke spasi. Anggaran: ±7 G MAC untuk 1.000 langkah H 48 (aturan praktis), jadi sediakan pilihan 600 langkah bila perangkat lambat; rekaman dipakai bila `NN.rnn` belum ada.

### 7.6 `lab-ketergantungan-panjang` — Uji Ketergantungan Jarak Jauh (2D)

**Tujuan.** Membandingkan n-gram, NPLM jendela tetap, RNN, GRU, dan LSTM pada kesesuaian subjek–kata kerja dengan jarak yang bisa diatur. *Yang harus disadari:* setiap generasi model memperpanjang jangkauan, tetapi tidak ada yang bebas dari batas.

**Tugas "T3 diperpanjang" (turunan T3 Bahasa Mini, BUKAN bagian Bahasa Mini v1).** `HEWAN yang KERJA OBJEK [SIFAT × j] itu SUARA .`, HEWAN ∈ {kucing, anjing, ayam, burung, kambing}, KERJA ∈ {makan, mengejar, melihat}, OBJEK dari daftar objek v1, j SIFAT seragam (boleh berulang). Jarak subjek→suara d = 5 + j; j = 0–1 sama dengan T3 asli. Urutan RNG per kalimat: hewan → kerja → objek → j sifat (satu `uniform()` per pilihan; untuk data latih, j sendiri diambil lebih dulu dengan satu `uniform()`). Latih: 5.000 kalimat, `rng(11)`, j seragam 0–10. Uji: 400 kalimat per j, `rng(1000 + j)`. Akurasi = argmax model di antara 5 kata suara pada posisi SUARA sama dengan suara hewan subjek; tebakan acak = 20%.

**Model.**
- n-gram KN (d = 0,75), orde 3/5/7/9: dihitung di browser dengan `TXT.ngram`.
- NPLM jendela k (m 16, H 64): live bila waktu cukup, selain itu rekaman.
- RNN tanh, GRU, LSTM (embedding 16, hidden 32; RNN juga H 64): **rekaman praterhitung R08**, diberi label.

**Kontrol.** j 0–20 (jarak 5–25); centang model yang ditampilkan; tombol "lihat contoh kalimat" (menampilkan kalimat uji dengan subjek dan suara disorot); toggle "tampilkan konfigurasi rekaman".

**Visual.** Grafik garis akurasi vs jarak per model; pita abu-abu untuk rentang jarak yang dilihat saat training (5–15); garis tebakan acak 20%; tooltip berisi konfigurasi.

**Vektor uji** (akurasi per j = 0, 1, 2, 5, 10, 15, 20; `[dijalankan]` untuk KN, `[smoke]` untuk neural):

| model | j 0 (d 5) | 1 | 2 | 5 | 10 | 15 | 20 (d 25) |
|---|---|---|---|---|---|---|---|
| KN orde 5 (konteks 4) | 0,18 | 0,22 | 0,21 | 0,20 | 0,20 | 0,22 | 0,19 |
| KN orde 7 (konteks 6) | 0,93 | 0,49 | 0,20 | 0,22 | 0,23 | 0,19 | 0,20 |
| KN orde 9 (konteks 8) | 0,93 | 0,49 | 0,21 | 0,22 | 0,23 | 0,19 | 0,20 |
| NPLM jendela 6 | 1,00 | 1,00 | 0,20 | 0,22 | 0,20 | 0,24 | 0,16 |
| NPLM jendela 10 | 1,00 | 1,00 | 1,00 | 0,97 | 0,15 | 0,20 | 0,17 |
| RNN H 32, lr 0,005 | 0,17 | 0,24 | 0,21 | 0,18 | 0,21 | 0,20 | 0,18 |
| RNN H 32, lr 0,01 (3.000 langkah) | 0,57 | 0,62 | 0,60 | 0,61 | 0,61 | 0,37 | 0,34 |
| RNN H 64, lr 0,005 (3.000 langkah) | 0,98 | 1,00 | 0,98 | 0,86 | 0,85 | 0,56 | 0,58 |
| GRU H 32 | 1,00 | 1,00 | 1,00 | 1,00 | 1,00 | 1,00 | 1,00 |
| LSTM H 32 | 1,00 | 1,00 | 1,00 | 1,00 | 1,00 | 1,00 | 0,90 |

Konfigurasi rekaman: batch 64, Adam, clipping 1,0, 2.000 langkah (kecuali ditulis lain), seed 8; GRU dan LSTM lr 0,01; parameter RNN 5.912, GRU 9.112, LSTM 10.712, NPLM-6 13.336, NPLM-10 17.432. Run tambahan: RNN H 32 (lr 0,005, 3.000 langkah) dilatih hanya j 0–2 → 1,00 / 1,00 / 1,00, lalu 0,91 (j 3), 0,76 (j 4), dan 0,02–0,10 untuk j 8–19 (0,22 di j 20): **di bawah acak** saat jarak melampaui yang pernah dilatih, tanda model memakai aturan yang salah, bukan sekadar lupa.

**Kasus tepi dan cara membaca.** KN orde 9 tidak lebih baik dari orde 7: konteks persis 6–8 token terlalu jarang di 5.000 kalimat, jadi KN mundur ke konteks pendek (sparsity, bukan hanya panjang jendela). NPLM berhenti tepat di batas jendelanya. Hasil RNN biasa bergantung lr dan ukuran; jangan ditulis "RNN tidak bisa". LSTM sempurna sampai jarak 20 lalu turun (0,99 → 0,90 pada jarak 21–25), padahal hanya dilatih sampai jarak 15.

## 8. Spesifikasi gambar, diagram & storyboard video

Semua gambar digambar ulang sebagai SVG kursus; tidak ada gambar paper atau blog yang disalin. Warna jenis layer mengikuti MEDIA-PLAN §6.

- **G1 — Arsitektur neural LM Bengio.** Bawah: tiga kata konteks "kucing yang makan" → tiga panah ke **satu** tabel C (V × m) yang digambar sekali, dengan label "tabel yang sama untuk semua posisi" → tiga vektor m digabung menjadi x (3m) → kotak "tanh(d + Hx)" (h unit) → kotak "softmax(b + Wx + U·tanh(…))" → batang distribusi atas V kata (tampilkan 5 teratas dengan "mengeong" tertinggi). Panah putus-putus x → keluaran berlabel "direct connections W (opsional)". Bentuk di setiap panah: (3) → (3, m) → (3m) → (h) → (V). Kotak kecil angka: konfigurasi lab 88/8/64 → 704 + 1.600 + 5.720 = 8.024 parameter; konfigurasi AP News paper 11.904.264 parameter. Sitasi: "diadaptasi dari Bengio dkk. 2003, Gambar 1".
- **G2 — RNN terlipat dan terbentang.** Kiri: satu sel "h" dengan panah melingkar berlabel \(W_{hh}\), panah masuk \(x_t\) (\(W_{xh}\)) dari bawah, panah keluar \(y_t\) (\(W_{hy}\)) ke atas. Tanda "=". Kanan: rantai 4 sel t = 1..4 dengan \(h_0 = 0\) di kiri; semua panah horizontal berwarna sama dan berlabel \(W_{hh}\), semua panah input berlabel \(W_{xh}\). Keterangan: "bobot sama di setiap langkah — jumlah parameter h(d+h)+2h tidak bergantung pada T".
- **G3 — Jalur gradien pada BPTT.** Rantai terbentang 4 langkah dengan loss \(L_1..L_4\) di atas tiap sel. Panah forward hitam; panah backward oranye putus-putus dari tiap \(L_t\) turun ke \(h_t\) lalu ke kiri. Setiap panah ke kiri diberi label "× \(W_{hh}^\top\)diag(1 − h²)". Ketebalan panah mengecil sesuai contoh skalar §2.3: faktor 0,844 → 0,281 → 0,378, sehingga \(\partial h_3/\partial h_0\) = 0,090. Kotak rumus: \(\partial L/\partial W_{hh} = \sum_t \frac{\partial L}{\partial a_t}h_{t-1}^\top\). Garis vertikal "potong di sini" menandai truncated BPTT.
- **G4 — Sel LSTM dengan empat komponen.** Ban berjalan horizontal di atas: \(c_{t-1}\) → (×) → (+) → \(c_t\), digambar tebal dan berwarna, dengan label "jalur aditif: \(\partial c_t/\partial c_{t-1} = f_t\)". Di bawah: \(h_{t-1}\) dan \(x_t\) bergabung lalu bercabang ke empat kotak dalam urutan PyTorch: i (σ), f (σ), g (tanh), o (σ). f masuk ke (×) pertama, i dan g ke (×) kedua lalu ke (+), \(\tanh(c_t)\) × o → \(h_t\). Angka contoh skalar di dekat tiap kotak: i = 0,5; f = 0,881; g = 0,762; o = 0,5; \(c\): 0,8 → 1,085; \(h\) = 0,398. Catatan kecil: "nn.LSTM tanpa peephole". Sitasi: "digambar ulang; diadaptasi dari Olah (2015) dan persamaan dokumentasi PyTorch 2.16".
- **G5 — Sel GRU.** \(h_{t-1}\) masuk dari kiri; dua gate r dan z (σ); kandidat n = tanh(\(W_{in}x + b_{in}\) + r ⊙ (\(W_{hn}h + b_{hn}\))) dengan r menempel **sesudah** kotak \(W_{hn}\); mixer "(1 − z)·n + z·\(h_{t-1}\)" digambar seperti penggeser. Sisipan kecil: "Cho dkk. 2014: \(U(r\odot h_{t-1})\) — reset sebelum matriks". Pojok: "3 blok bobot (GRU) vs 4 blok (LSTM): GRU(10, 20) = 1.920 vs LSTM(10, 20) = 2.560 parameter".
- **G6 — ELMo: dua language model dan penggabungan layer.** Token "budi makan ikan ." di bawah; kotak "CNN karakter (2.048 filter, 2 highway, proyeksi 512)" → \(h_{k,0}\). Dua layer LSTM maju (panah →) dan dua layer LSTM mundur (panah ←) sebagai baris terpisah; pada token "ikan" ambil \(h_{k,0}, h_{k,1}, h_{k,2}\) (state maju dan mundur digabung per layer) → bobot \(s_0, s_1, s_2\) (softmax) → Σ → × γ → "ELMo(ikan)". Panel kanan: kalimat "kucing mengejar ikan ." memberi vektor "ikan" berbeda (dua titik berbeda di bidang 2D ilustratif, diberi label "ilustrasi"). Angka: L = 2, 4.096 unit, proyeksi 512, 1B Word Benchmark, PPL 39,7. Sitasi: "diadaptasi dari Peters dkk. 2018".
- **G7 — Komputasi serial RNN vs paralel attention.** Sumbu waktu horizontal 8 token. Jalur atas (RNN): sel berurutan dengan nomor langkah 1–8 di bawahnya dan panah berantai; label "8 langkah berurutan; jalur token 1 → token 8 melewati 7 sel". Jalur bawah (attention): semua posisi menyala bersamaan di "langkah 1"; dari posisi 8 tarik garis langsung ke posisi 1–7; label "jalur 1 langkah". Tabel kecil dari Vaswani dkk. 2017 Tabel 1: operasi berurutan O(n) vs O(1), panjang jalur O(n) vs O(1), kompleksitas \(O(n\cdot d^2)\) vs \(O(n^2\cdot d)\). Opsi animasi: titik-titik bergerak serial di jalur atas dan serentak di jalur bawah.

**Storyboard video `v-lstm-gate` (90 detik).** Data: jejak "AxByB]" dari LSTM rancangan (§4.2, §7.4); visual memakai komponen peta panas `lab-lstm-gate`.

| adegan | waktu | visual | teks di layar |
|---|---|---|---|
| 1 | 0–10 dtk | Enam token A x B y B ] muncul; kotak kosong "jawaban di ]" | "Tugas: ingat simbol pertama sampai tanda tutup." |
| 2 | 10–24 dtk | t = 1 (A): batang \(i_m\) penuh (0,9997), \(g_m\) = +1, \(c_m\) naik ke 0,9996; unit bendera s menyala (\(h_s\) = 0,761) | "Langkah pertama: gerbang input terbuka, memori diisi +1." |
| 3 | 24–38 dtk | t = 2 (x): \(i_m\) menutup (0,0003); \(f_m\) = 0,99995 menahan \(c_m\) = 0,9995 | "Pintu tulis tertutup. Forget gate dekat 1 = simpan." |
| 4 | 38–52 dtk | t = 3 (B): \(g_m\) = −1 berkedip merah, tetapi \(c_m\) hanya turun ke 0,9991 | "Pengecoh B hampir tidak masuk: input gate 0,0003." |
| 5 | 52–66 dtk | t = 4–5: grafik \(c_m\) datar (0,9991 → 0,9987); \(o_m\) = 0,0003, \(h_m\) ≈ 0 | "Memori disimpan, tetapi belum ditampilkan." |
| 6 | 66–80 dtk | t = 6 (]): \(o_m\) terbuka (0,9997) → \(h_m\) = 0,761 → kotak jawaban "A" | "Output gate membuka memori: jawabannya A." |
| 7 | 80–90 dtk | Persamaan \(c_t = f_t\odot c_{t-1} + i_t\odot g_t\) dengan tiap suku disorot bergantian | "f memilih apa yang diingat, i kapan menulis, o kapan menampilkan." |

## 9. Kesalahan umum, miskonsepsi & tips debugging

**Miskonsepsi wajib.**
1. **"LSTM menghapus masalah vanishing gradient."** Salah. LSTM menyediakan jalur aditif yang **bisa** menjaga gradien bila forget gate dekat 1 (§2.5: \(b_f\) = 3 → norma ≈ 1 sampai jarak 60), tetapi dengan \(b_f\) = 0 tetap memudar (1,4·10⁻¹⁰ pada jarak 60), dan dengan \(b_f\) = 5 malah tumbuh (12,3). Di `lab-ketergantungan-panjang`, LSTM mulai salah di luar jarak yang pernah dilatih.
2. **"Hidden state bisa menyimpan konteks sepanjang apa pun."** Salah. State berukuran tetap (h angka); informasi baru menimpa yang lama. Di `lab-rnn-unroll-3d`, perbedaan token pertama "kucing"/"anjing" menyusut dari 1,82 ke 0,05 dalam 4 langkah.
3. **"Teacher forcing dipakai saat membangkitkan teks."** Salah. Teacher forcing hanya saat training (input = token asli). Saat generasi, input = token hasil sampling model sendiri. Kesenjangan ini = exposure bias (M09).
4. **"RNN sudah tidak relevan."** Salah. xLSTM 7B (2025) berbobot terbuka; minGRU/minLSTM (2024); riset xLSTM 2026; RNN berstate matriks hidup sebagai linear attention hibrida di model terbuka 2026 (M18) dan SSM (M21). Keunggulan RNN saat inferensi (state tetap, biaya per token konstan) adalah alasan kebangkitannya.

**Miskonsepsi tambahan.**
5. "Forget gate bernilai 1 berarti melupakan." Kebalikannya: f ≈ 1 = **simpan**, f ≈ 0 = hapus. Nama "forget" menyesatkan.
6. "Gradient clipping menyelesaikan vanishing gradient." Clipping hanya memotong gradien yang terlalu besar.
7. "Nilai singular > 1 pasti meledak." Hanya syarat perlu; saturasi tanh bisa tetap membuatnya memudar (s = 1,5 tanh: 9,9·10⁻⁵ pada jarak 60).
8. "RNN dua arah bisa dipakai untuk menulis teks kiri ke kanan." Tidak: arah mundur melihat masa depan. ELMo melatih dua LM terarah terpisah, lalu menggabungkan representasinya untuk tugas lain.
9. "GRU PyTorch sama persis dengan GRU Cho 2014." Beda letak reset gate (selisih 0,296 pada uji §2.6). Bobot hasil training tidak bisa dipindah begitu saja antar dua formulasi.
10. "NPLM pasti lebih baik dari n-gram." Pada Bahasa Mini 20.000 kalimat keduanya setara; keunggulan NPLM ada pada konteks baru dan data sedikit.
11. "char-RNN memahami hukum." Ia meniru pola karakter: sampel "pasal 76 dalam pasal 66 … pidana denda" terdengar legal tetapi isinya acak.

**Tips debugging (PyTorch 2.16).**
- **Loss awal ≈ ln V** (NPLM: 4,477 untuk V = 88; char: 3,871 untuk V = 48). Jauh lebih besar → inisialisasi lapisan keluaran terlalu besar (R05 §2.11).
- **Shape.** Dengan `batch_first=True`, `output` (N, L, H) tetapi `h_n` tetap (layers·D, N, H). Untuk klasifikasi pakai `h_n[-1]` (satu arah) atau gabungkan `h_n[-2]` dan `h_n[-1]` (dua arah, layer teratas).
- **Truncated BPTT tanpa `detach`.** Memakai state segmen sebelumnya tanpa `h = h.detach()` memicu `RuntimeError: Trying to backward through the graph a second time (or directly access saved tensors after they have already been freed)…` (dicek torch 2.16.0). Untuk LSTM, detach keduanya: `h, c = h.detach(), c.detach()`.
- **Padding.** Gunakan `pack_padded_sequence` (lengths di CPU) atau mask loss (`ignore_index`); tanpa itu `h_n` adalah state sesudah padding.
- **Pantau norma gradien** (nilai kembali `clip_grad_norm_`, M05). Lonjakan berkala pada RNN = exploding; kurva akurasi jarak jauh datar di 20% = vanishing atau lr terlalu kecil (§7.6: lr 0,002 gagal).
- **Bias forget.** Set ke 1 saat inisialisasi; periksa rata-rata f per layer saat debugging (lab §7.3 memperlihatkan bias 0 memberi f ≈ 0,5).
- **Evaluasi LM rekuren** pada teks panjang: teruskan state antar segmen (seperti `val_bpc` di §7.5); me-reset state tiap segmen membuat perplexity tampak lebih buruk.
- **Sampling.** Selalu coba beberapa temperature; sampel greedy berulang tidak berarti model rusak.

## 10. Bank soal kuis

1. **(hitung)** Berapa jumlah parameter `nn.LSTM(input_size=10, hidden_size=20)` satu layer satu arah (PyTorch, dua bias)?
   Opsi: (0) 1.920; (1) 2.400; (2) 2.560; (3) 2.480.
   Jawaban: 2. Penjelasan: \(4[h(d+h) + 2h] = 4[20\cdot 30 + 40] = 4\cdot 640 = 2.560\). 1.920 adalah GRU; 2.400 lupa dua vektor bias.
2. **(hitung)** Berapa jumlah parameter `nn.GRU(88, 64)`?
   Opsi: (0) 29.568; (1) 39.424; (2) 9.856; (3) 29.184.
   Jawaban: 0. Penjelasan: \(3[64(88+64) + 128] = 3\cdot 9.856 = 29.568\). 39.424 adalah LSTM, 9.856 adalah RNN biasa, 29.184 lupa bias.
3. **(hitung)** RNN skalar dengan faktor lokal \(w(1-h_k^2)\) = 0,378 (k = 1), 0,281 (k = 2), 0,844 (k = 3). Berapa \(\partial h_3/\partial h_0\)?
   Opsi: (0) ≈ 0,090; (1) ≈ 1,503; (2) ≈ 0,729; (3) ≈ 0,237.
   Jawaban: 0. Penjelasan: Jacobian berantai dikalikan, bukan dijumlahkan: 0,378 × 0,281 × 0,844 ≈ 0,090. Opsi 1,503 adalah jumlah; 0,237 hanya dua faktor terakhir (\(\partial h_3/\partial h_1\)).
4. **(hitung)** Untuk RNN tanh dengan \(\sigma_{\max}(W_{hh})\) = 0,8, berapa batas atas \(\lVert\partial h_T/\partial h_t\rVert_2\) pada jarak T − t = 10?
   Opsi: (0) ≈ 0,107; (1) 8,0; (2) 0,8; (3) ≈ 0,0107.
   Jawaban: 0. Penjelasan: \(|\tanh'| \le 1\), jadi normanya \(\le 0{,}8^{10} \approx 0{,}107\). Nilai sebenarnya bisa jauh lebih kecil karena saturasi.
5. **(hitung)** Satu langkah LSTM: \(f_t\) = 0,9, \(c_{t-1}\) = 2, \(i_t\) = 0,5, \(g_t\) = −0,4. Berapa \(c_t\)?
   Opsi: (0) 1,6; (1) 2,0; (2) 1,4; (3) 0,72.
   Jawaban: 0. Penjelasan: \(c_t = 0{,}9\cdot 2 + 0{,}5\cdot(-0{,}4) = 1{,}8 - 0{,}2 = 1{,}6\).
6. **(hitung)** Bila forget gate sebuah unit LSTM konstan 0,95 selama 20 langkah dan gate lain dianggap tetap, berapa \(\partial c_T/\partial c_t\) lewat jalur aditif?
   Opsi: (0) ≈ 0,358; (1) 0,95; (2) 0,05; (3) 19.
   Jawaban: 0. Penjelasan: \(\prod f = 0{,}95^{20} \approx 0{,}358\). Bandingkan RNN dengan faktor 0,5 per langkah: \(0{,}5^{20} \approx 10^{-6}\).
7. **(konsep)** Pernyataan mana yang benar tentang teacher forcing?
   Opsi: (0) Dipakai saat generasi supaya teks tidak menyimpang; (1) Saat training, input tiap langkah adalah token asli dari data, bukan tebakan model; (2) Teknik untuk mencegah exploding gradient; (3) Hanya berlaku untuk LSTM.
   Jawaban: 1. Penjelasan: saat generasi tidak ada token asli; model memakai token hasil sampling sendiri. Selisih kondisi latih dan generasi disebut exposure bias (M09).
8. **(PyTorch)** `lstm = nn.LSTM(5, 7, num_layers=2, batch_first=True)` diberi input (3, 11, 5). Apa shape `h_n`?
   Opsi: (0) (3, 2, 7); (1) (2, 3, 7); (2) (3, 11, 7); (3) (11, 3, 7).
   Jawaban: 1. Penjelasan: `batch_first` hanya berlaku untuk input dan `output`; `h_n` selalu (D·num_layers, N, H) = (2, 3, 7). (3, 11, 7) adalah shape `output`.
9. **(konsep)** Pada Bahasa Mini, NPLM jendela 6 memberi PPL 1,58 dan KN orde 7 memberi 1,97 pada posisi yang konteksnya tidak pernah muncul di data latih. Penjelasan terbaik?
   Opsi: (0) NPLM menghafal lebih banyak kalimat; (1) Kata yang perannya mirip punya embedding mirip, jadi konteks baru memberi aktivasi mirip konteks yang sudah dikenal, sedangkan KN harus mundur ke konteks pendek; (2) NPLM memakai smoothing yang lebih baik; (3) KN tidak bisa menghitung konteks 6 token.
   Jawaban: 1. Penjelasan: generalisasi lewat ruang vektor kontinu adalah gagasan inti Bengio dkk. (2003); KN bisa menghitung konteks panjang, tetapi konteks yang belum pernah muncul memaksanya back-off.
10. **(konsep)** Mana perbedaan GRU dan LSTM yang benar?
    Opsi: (0) GRU punya cell state terpisah dan empat gate; (1) GRU tidak punya cell state terpisah; update gate z sekaligus memilih apa yang disimpan (z) dan ditulis (1 − z), sehingga GRU punya 3 blok bobot, LSTM 4; (2) GRU tidak punya jalur aditif sama sekali; (3) GRU selalu lebih akurat dari LSTM.
    Jawaban: 1. Penjelasan: \(h_t = (1-z)\odot n + z\odot h_{t-1}\) memberi jalur aditif lewat z. Chung dkk. (2014) menemukan GRU sebanding dengan LSTM, bukan selalu lebih baik.
11. **(konsep)** Apa yang membuat ELMo disebut "embedding kontekstual"?
    Opsi: (0) Satu vektor tetap per kata seperti word2vec; (1) Vektor sebuah token adalah kombinasi berbobot state internal LM maju dan mundur yang sudah membaca kalimat, jadi "ikan" di "budi makan ikan" dan "kucing mengejar ikan" mendapat vektor berbeda; (2) Vektor dihitung dari kamus sinonim; (3) ELMo memakai attention.
    Jawaban: 1. Penjelasan: \(\mathrm{ELMo}_k = \gamma\sum_j s_j h_{k,j}\) bergantung pada seluruh kalimat. ELMo memakai biLSTM, bukan attention.
12. **(konsep)** Mana yang **bukan** batas model rekuren yang dijawab attention?
    Opsi: (0) Komputasi serial sepanjang waktu saat training; (1) Memori berukuran tetap; (2) Jalur gradien sepanjang jarak antar token; (3) Biaya inferensi per token yang konstan terhadap panjang konteks.
    Jawaban: 3. Penjelasan: biaya per token konstan adalah **keunggulan** RNN saat inferensi (alasan xLSTM 7B dan linear attention dikembangkan); attention penuh justru membaca KV cache yang tumbuh.

## 11. Latihan & rancangan kode pendamping

**Latihan praktik.**
1. *Hitung lalu verifikasi.* Tulis rumus parameter untuk RNN, GRU, LSTM, dan LSTM dengan `proj_size`, hitung untuk (d, h) = (300, 512), (88, 64), dan konfigurasi 2 layer dua arah, lalu cocokkan dengan `sum(p.numel())`. Target: 416.768 / 1.250.304 / 1.667.072 untuk (300, 512).
2. *Ukur gradien yang memudar.* Ubah `rnn_dari_nol.py` supaya menghitung \(\lVert\partial h_T/\partial h_t\rVert_2\) lewat `torch.autograd.functional.jacobian` untuk \(W_{hh} = sQ\) (Q ortogonal) dengan s ∈ {0,9; 1,0; 1,5}; bandingkan dengan batas \(s^{T-t}\) dan dengan tabel §2.4.
3. *Rancang LSTM sendiri.* Mulai dari bobot `lstm_gate_inspect.py`, ubah supaya model mengingat simbol **terakhir** sebelum `]` (petunjuk: biarkan input gate terbuka untuk A/B saja, dan tulis ulang memori dengan forget gate rendah saat A/B datang). Uji pada 1.000 sekuens acak.

**Berkas `code/` (modul `modules/m08-rnn-lstm/code/`).** Modul ini tidak punya berkas `project/` (spesifikasi: `"project": []`).

| berkas | tujuan | antarmuka | tingkat verifikasi | keluaran yang diharapkan |
|---|---|---|---|---|
| `code/nplm.py` | NPLM Bengio pada Bahasa Mini; bandingkan dengan KN | `contoh(kalimat, ctx) -> (X, Y)`; `class NPLM(V, ctx, m, H)`; `train(ctx=3, m=8, H=64, steps=1500, bs=128, lr=0.01, seed=8) -> (model, kurva)`; `--smoke` = 300 langkah | `[smoke]` (≤ 60 detik) | loss awal ≈ 4,48 (ln 88); PPL uji < 4,5 setelah 300 langkah (R08: 3,86 pada 250 langkah, ctx 3, m 8); jumlah parameter 8.024 |
| `code/rnn_dari_nol.py` | sel RNN tanh + BPTT manual | `rnn_forward`, `loss_fn`, `bptt_manual` (§4.1) | `[dijalankan]` | selisih manual vs autograd ≤ 10⁻¹⁵; `gradcheck: True`; `nn.RNN vs manual h_T: 0.0` |
| `code/char_rnn.py` | loop training GRU tingkat karakter lengkap + sampling bertemperatur + analisis neuron | `CharGRU(V, H)`; `train(H=48, B=8, T=32, lr=0.01, steps=1000)`; `sample(model, n, temp, prime="pasal ")`; `--smoke` = 200 langkah; `--text PATH` | `[smoke]` saja (200 langkah ±5 detik); run 1.000 langkah ditulis tetapi tidak dijalankan builder | bpc validasi 5,6 → < 3,0 setelah 200 langkah (R08: 2,750); sampel mulai berbentuk kata |
| `code/lstm_gate_inspect.py` | LSTM berbobot rancangan, cetak gate per langkah, uji semua panjang | `make_lstm(dtype)`, `jejak(seq)`, `uji_acak(n_per_panjang=20, maks=300)`, `kasus_terburuk(k)` | `[dijalankan]` (≤ 2 menit; uji acak 6.020 sekuens) | jejak §4.2; 0 salah dari 6.020; kasus terburuk: "A" sampai k = 2.735, tanda \(h_m\) berbalik di 2.765, "B" mulai 2.795 (§7.4) |

Catatan untuk builder:
- `nplm.py` mengambil korpus dari `project/llm_mini/bahasa_mini.py` (ditulis orchestrator di Fase 0B; acuannya implementasi R03). Jangan menyalin generator Bahasa Mini ke folder modul.
- `char_rnn.py` membaca teks UU 28/2014. Aset `teks-uu28-2014` dimiliki M03; M08 hanya memakainya (lihat koreksi spesifikasi di §15). Sediakan argumen `--text` dan pesan jelas bila aset belum ada.
- Semua skrip memanggil `torch.set_num_threads(4)` dan memakai `L.item()` (bukan `float(L)`) untuk mencetak loss.

## 12. Video YouTube terverifikasi

Semua lolos `node tools/yt-verify.mjs` pada 24 Des 2026 (oEmbed 200, playability OK). Transkrip tidak tersedia lewat alat; bukti diambil dari judul, deskripsi, dan chapter.

| ID | judul persis | kanal | durasi | tanggal | bahasa | bagian | alasan cocok | bukti |
|---|---|---|---|---|---|---|---|---|
| `TCH_1BHY58I` | Building makemore Part 2: MLP | Andrej Karpathy | 1:15:39 | 2022-09-12 | Inggris | `s-nplm` | membangun ulang NPLM Bengio 2003 (tingkat karakter) dari nol, termasuk visualisasi embedding | chapter 00:01:48 "Bengio et al. 2003 (MLP language model) paper walkthrough", 00:12:19 "implementing the embedding lookup table", 01:05:27 "visualizing the character embeddings"; deskripsi menautkan PDF JMLR |
| `AsNTP8Kwu80` | Recurrent Neural Networks (RNNs), Clearly Explained!!! | StatQuest with Josh Starmer | 16:37 | 2022-07-10 | Inggris | `s-rnn`, `s-gradien-memudar` | intuisi RNN dengan bobot dipakai ulang dan masalah gradien | chapter 10:31 "Shared weights and biases", 11:23 "The vanishing/exploding gradient problem." |
| `YCzL96nL7j0` | Long Short-Term Memory (LSTM), Clearly Explained | StatQuest with Josh Starmer | 20:45 | 2022-11-06 | Inggris | `s-lstm` | jalur memori jangka panjang dan tiga tahap gate, langkah demi langkah dengan angka | chapter 5:58 "LSTM Stage 1: The percent to remember", 9:25 "LSTM Stage 2: Update the long-term memory", 12:42 "LSTM Stage 3:Update the short-term memory" |
| `QEw0qEa0E50` | Stanford CS224N: NLP with Deep Learning \| Winter 2019 \| Lecture 7 – Vanishing Gradients, Fancy RNNs | Stanford Online | 1:13:23 | 2019-03-21 | Inggris | `s-gradien-memudar`, `s-lstm`, `s-gru` | bukti sketsa vanishing gradient, clipping, LSTM, GRU, RNN dua arah dan bertumpuk (tingkat kuliah) | chapter 6:22 "Vanishing gradient proof sketch", 22:13 "Gradient clipping: solution for exploding gradient", 40:26 "How does LSTM solve vanishing gradients?"; **tidak bisa di-embed** (tautan saja) |
| `iWea12EAu6U` | Stanford CS224N: NLP with Deep Learning \| Winter 2019 \| Lecture 6 – Language Models and RNNs | Stanford Online | 1:08:25 | 2019-04-19 | Inggris | `s-nplm`, `s-rnn`, `s-bptt` | dari masalah sparsity n-gram ke LM jendela tetap lalu RNN LM | chapter 10:12 "Sparsity Problems with n-gram Language Models", 16:03 "A fixed-window neural Language Model", 20:57 "Recurrent Neural Networks (RNN)"; **tidak bisa di-embed** |
| `8HyCNIVRbSU` | Illustrated Guide to LSTM's and GRU's: A step by step explanation | The AI Hacker | 11:18 | 2018-09-19 | Inggris | `s-lstm`, `s-gru` | ringkasan visual singkat LSTM dan GRU berdampingan | deskripsi: "a guide in plain English with helpful visuals to help you grok LSTM's and GRU's" (tanpa chapter) |

Kandidat lain yang lolos tetapi tidak dipilih: `LHXXI4-IEns` "Illustrated Guide to Recurrent Neural Networks: Understanding the Intuition" (The AI Hacker, 9:50, 2018-08-25) dan `UNmqTiOnRfg` "A friendly introduction to Recurrent Neural Networks" (Luis Serrano Academy, 22:43, 2017-08-18). Tidak ditemukan video berbahasa Indonesia yang diverifikasi dalam riset ini. Video kursus `v-lstm-gate` adalah animasi buatan sendiri (storyboard §8), bukan video YouTube.

## 13. Referensi

**Paper (urut topik).** [dicek] = dibuka dan isinya dibaca pada 24 Des 2026 (abstrak, tabel, atau bagian yang dikutip); "(DOI dicek)" = metadata Crossref atau R01.
- Bengio, Y., Ducharme, R., Vincent, P., Jauvin, C. (2003). A Neural Probabilistic Language Model. *JMLR* 3:1137–1155. https://www.jmlr.org/papers/v3/bengio03a.html [dicek] (teks PDF: pers. 1, rumus parameter, §4, Tabel 1–2)
- Elman, J. L. (1990). Finding Structure in Time. *Cognitive Science* 14(2):179–211. https://doi.org/10.1207/s15516709cog1402_1 (DOI dicek R01; isi tidak dibuka R08)
- Werbos, P. J. (1990). Backpropagation through time: what it does and how to do it. *Proceedings of the IEEE* 78(10):1550–1560. https://doi.org/10.1109/5.58337 (DOI dicek)
- Williams, R. J., Zipser, D. (1989). A Learning Algorithm for Continually Running Fully Recurrent Neural Networks. *Neural Computation* 1(2):270–280. https://doi.org/10.1162/neco.1989.1.2.270 (DOI dicek)
- Bengio, Y., Simard, P., Frasconi, P. (1994). Learning long-term dependencies with gradient descent is difficult. *IEEE Trans. Neural Networks*. https://doi.org/10.1109/72.279181 (DOI dicek R01)
- Hochreiter, S., Schmidhuber, J. (1997). Long Short-Term Memory. *Neural Computation* 9(8):1735–1780. https://doi.org/10.1162/neco.1997.9.8.1735 (DOI dicek)
- Gers, F. A., Schmidhuber, J., Cummins, F. (2000). Learning to Forget: Continual Prediction with LSTM. *Neural Computation* 12(10):2451–2471. https://doi.org/10.1162/089976600300015015 (DOI dicek)
- Schuster, M., Paliwal, K. K. (1997). Bidirectional recurrent neural networks. *IEEE Trans. Signal Processing* 45(11):2673–2681. https://doi.org/10.1109/78.650093 (DOI dicek)
- Mikolov, T., Karafiát, M., Burget, L., Černocký, J., Khudanpur, S. (2010). Recurrent neural network based language model. *Interspeech 2010*. https://www.isca-archive.org/interspeech_2010/mikolov10_interspeech.html [dicek] (PDF: abstrak, Tabel 1–3)
- Pascanu, R., Mikolov, T., Bengio, Y. (2013). On the difficulty of training Recurrent Neural Networks. *ICML 2013*. https://arxiv.org/abs/1211.5063 [dicek] (abstrak, §2.1)
- Cho, K. dkk. (2014). Learning Phrase Representations using RNN Encoder–Decoder for Statistical Machine Translation. *EMNLP 2014*. https://arxiv.org/abs/1406.1078 [dicek] (pers. 5–8)
- Chung, J., Gulcehre, C., Cho, K., Bengio, Y. (2014). Empirical Evaluation of Gated Recurrent Neural Networks on Sequence Modeling. NIPS 2014 Workshop. https://arxiv.org/abs/1412.3555 [dicek] (abstrak)
- Zaremba, W., Sutskever, I., Vinyals, O. (2014). Recurrent Neural Network Regularization. https://arxiv.org/abs/1409.2329 [dicek] (§4.1, tabel PTB)
- Jozefowicz, R., Zaremba, W., Sutskever, I. (2015). An Empirical Exploration of Recurrent Network Architectures. *ICML 2015*, PMLR 37. https://proceedings.mlr.press/v37/jozefowicz15.html [dicek] (abstrak)
- Greff, K. dkk. (2017). LSTM: A Search Space Odyssey. *IEEE TNNLS*. https://arxiv.org/abs/1503.04069 [dicek] (abstrak, §I, §III)
- Karpathy, A., Johnson, J., Fei-Fei, L. (2015). Visualizing and Understanding Recurrent Networks. https://arxiv.org/abs/1506.02078 [dicek] (abstrak)
- Merity, S., Xiong, C., Bradbury, J., Socher, R. (2016). Pointer Sentinel Mixture Models. https://arxiv.org/abs/1609.07843 [dicek] (tabel statistik dataset)
- Merity, S., Keskar, N. S., Socher, R. (2017). Regularizing and Optimizing LSTM Language Models (AWD-LSTM). https://arxiv.org/abs/1708.02182 [dicek] (Tabel 1–2, §4.4)
- Peters, M. E. dkk. (2018). Deep contextualized word representations (ELMo). *NAACL 2018*. https://arxiv.org/abs/1802.05365 [dicek] (abstrak, pengantar, paragraf arsitektur biLM)
- Vaswani, A. dkk. (2017). Attention Is All You Need. https://arxiv.org/abs/1706.03762 [dicek] (Tabel 1)
- Dai, Z. dkk. (2019). Transformer-XL. https://arxiv.org/abs/1901.02860 [dicek] (abstrak, tabel WikiText-103)
- Radford, A. dkk. (2019). Language Models are Unsupervised Multitask Learners (GPT-2). https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf [dicek] (Tabel 3)
- Sak, H., Senior, A., Beaufays, F. (2014). Long Short-Term Memory Based Recurrent Neural Network Architectures for Large Vocabulary Speech Recognition (LSTMP; arXiv 5 Feb 2014). https://arxiv.org/abs/1402.1128 [dicek] (halaman abstrak, dibuka verifikator; dirujuk dokumentasi `nn.LSTM`. Judul yang semula tertulis, "LSTM RNN architectures for large scale acoustic modeling", bukan judul arXiv 1402.1128.)
- Beck, M. dkk. (2024). xLSTM: Extended Long Short-Term Memory. https://arxiv.org/abs/2405.04517 [dicek] (abstrak)
- Beck, M. dkk. (2025). xLSTM 7B: A Recurrent LLM for Fast and Efficient Inference. https://arxiv.org/abs/2503.13427 [dicek] (abstrak)
- Feng, L. dkk. (2024). Were RNNs All We Needed? https://arxiv.org/abs/2410.01201 [dicek] (abstrak)
- Hauzenberger, L. dkk. (2026). Effective Distillation to Hybrid xLSTM Architectures. https://arxiv.org/abs/2603.15590 [dicek] (abstrak)
- Hartl, A.-R. dkk. (2026). On Subquadratic Architectures: From Applications to Principles. https://arxiv.org/abs/2606.12364 [dicek] (abstrak)

**Tulisan dan dokumentasi.**
- Karpathy, A. (2015-05-21). The Unreasonable Effectiveness of Recurrent Neural Networks. https://karpathy.github.io/2015/05/21/rnn-effectiveness/ [dicek]
- Olah, C. (2015-08-27). Understanding LSTM Networks. https://colah.github.io/posts/2015-08-Understanding-LSTMs/ [dicek] (tanggal)
- Dokumentasi PyTorch 2.16: https://docs.pytorch.org/docs/2.16/generated/torch.nn.LSTM.html [dicek], https://docs.pytorch.org/docs/2.16/generated/torch.nn.GRU.html [dicek], https://docs.pytorch.org/docs/2.16/generated/torch.nn.RNN.html [dicek], https://docs.pytorch.org/docs/2.16/generated/torch.nn.LSTMCell.html [dicek], https://docs.pytorch.org/docs/2.16/generated/torch.nn.utils.rnn.pad_sequence.html [dicek], https://docs.pytorch.org/docs/2.16/generated/torch.nn.utils.rnn.pack_padded_sequence.html [dicek], https://docs.pytorch.org/docs/2.16/generated/torch.nn.utils.rnn.pad_packed_sequence.html [dicek]
- UU No. 28 Tahun 2014 tentang Hak Cipta (teks lab char-RNN), https://peraturan.go.id/files/uu28-2014bt.pdf (dicek R03, Pasal 42)

**Cara membaca paper terpenting.**
- *Bengio dkk. 2003.* Baca pengantar (kutukan dimensi dan gagasan "word feature vector") dan bagian model (pers. 1, rumus parameter) dulu, lalu Tabel 1. Lewati bagian paralelisasi di cluster CPU kecuali tertarik sejarah komputasi. Perhatikan bahwa model terbaik di tabel dicampur dengan trigram: angka 252 bukan NPLM murni (tanpa campuran: 268 untuk MLP1 dan 276 untuk MLP9).
- *Hochreiter & Schmidhuber 1997 + Gers dkk. 2000.* Baca berpasangan: 1997 untuk constant error carousel dan gerbang input/output, 2000 untuk alasan forget gate (state yang tumbuh tanpa batas pada aliran input kontinu). Jangan mencari forget gate di paper 1997.
- *Pascanu dkk. 2013.* Fokus §2.1: penurunan hasil kali Jacobian dan syarat \(\lambda_1\) vs \(1/\gamma\); lalu bagian solusi untuk clipping norma. Perhatikan bahwa pembuktian memakai norma matriks walau teks menyebut eigenvalue.
- *Peters dkk. 2018 (ELMo).* Baca bagian biLM dan pers. 1 tentang kombinasi layer, lalu tabel hasil enam tugas dan analisis layer. Pengantar paper menyatakan state LSTM yang lebih tinggi menangkap makna yang bergantung konteks (bisa dipakai untuk word sense disambiguation), sedangkan state yang lebih rendah memodelkan sintaks (bisa dipakai untuk part-of-speech tagging). Bandingkan dengan BERT di M14.
- *Merity dkk. 2017 (AWD-LSTM).* Paling berguna sebagai **peta**: Tabel 1 merangkum lima tahun perplexity PTB. Baca §4 untuk daftar regularisasi (DropConnect pada \(W_{hh}\), variational dropout, embedding dropout, weight tying).

## 14. Glosarium modul

**Istilah milik M08.**
- **Neural language model**: language model yang memetakan konteks ke distribusi token berikutnya lewat jaringan saraf, biasanya dengan embedding kata; dimulai dari Bengio dkk. (2003).
- **RNN**: recurrent neural network; jaringan yang membaca sekuens satu langkah demi satu langkah dan memperbarui hidden state dengan bobot yang sama di setiap langkah.
- **Hidden state**: vektor \(h_t\) berukuran tetap yang merangkum masa lalu sampai langkah t dan menjadi masukan langkah berikutnya.
- **Unrolling**: menggambar atau menghitung RNN sebagai rantai T salinan sel berbobot sama sepanjang waktu.
- **BPTT**: backpropagation through time; backprop pada RNN yang dibentangkan, dengan gradien bobot dijumlah dari semua langkah.
- **Truncated BPTT**: BPTT yang hanya merambatkan gradien K langkah ke belakang sementara state diteruskan maju; hemat memori, tetapi tidak bisa mengajarkan ketergantungan lebih panjang dari K.
- **LSTM**: long short-term memory; sel rekuren dengan cell state dan tiga gate (input, forget, output) yang menyediakan jalur aditif bagi gradien.
- **Cell state**: memori jangka panjang LSTM, \(c_t = f_t\odot c_{t-1} + i_t\odot g_t\).
- **Gate**: vektor bernilai 0–1 (sigmoid) yang dikalikan elemen demi elemen untuk mengatur seberapa banyak informasi lewat.
- **GRU**: gated recurrent unit (Cho dkk. 2014); sel rekuren dengan reset dan update gate tanpa cell state terpisah.
- **Teacher forcing**: cara melatih model autoregresif dengan memberi token asli sebagai input setiap langkah, bukan tebakan model sendiri.
- **Bidirectional RNN**: dua RNN, satu membaca maju dan satu mundur, yang keluarannya digabung per posisi; dipakai sebagai encoder, bukan generator kiri-ke-kanan.
- **ELMo**: Embeddings from Language Models (Peters dkk. 2018); representasi token dari kombinasi berbobot state LM maju dan mundur.
- **Embedding kontekstual**: vektor sebuah token yang bergantung pada kalimat tempatnya muncul, sehingga kata yang sama mendapat vektor berbeda di konteks berbeda.
- **Long-range dependency**: ketergantungan antara token yang berjauhan, misalnya subjek di awal kalimat yang menentukan kata kerja di akhir.
- **char-RNN**: RNN yang memodelkan teks karakter demi karakter dan bisa di-sample untuk menulis teks baru (Karpathy 2015).

**Istilah tambahan (tidak dimiliki modul lain).**
- **Forget gate**: gate \(f_t\) LSTM; f ≈ 1 berarti menyimpan memori lama, f ≈ 0 menghapusnya; ditambahkan Gers dkk. (2000).
- **Input gate**: gate \(i_t\) yang menentukan seberapa banyak kandidat \(g_t\) ditulis ke cell state.
- **Output gate**: gate \(o_t\) yang menentukan seberapa banyak \(\tanh(c_t)\) tampil sebagai hidden state.
- **Reset gate**: gate r pada GRU yang mengatur seberapa banyak state lama dipakai saat menghitung kandidat.
- **Update gate**: gate z pada GRU yang mencampur state lama (z) dan kandidat baru (1 − z).
- **Constant error carousel**: gagasan LSTM asli berupa jalur memori dengan turunan ≈ 1 sehingga error bisa mengalir jauh ke belakang.
- **Peephole connection**: varian LSTM yang memberi gate akses langsung ke cell state; tidak ada di `nn.LSTM` PyTorch.
- **PackedSequence**: struktur PyTorch untuk batch sekuens berbeda panjang yang membuat RNN berhenti di panjang asli tiap sekuens.
- **biLM**: bidirectional language model, pasangan LM maju dan mundur yang dipakai ELMo.

## 15. Catatan ketidakpastian & koreksi

**Belum terverifikasi atau hanya terverifikasi sebagian.**
- Isi Elman (1990) tidak dibuka (PDF tidak bisa diunduh); yang dipakai hanya DOI (dicek R01) dan sebutan "Elman RNN" di docstring `nn.RNN`. Detail internal paper (context units, eksperimennya) sengaja tidak ditulis.
- Hochreiter & Schmidhuber (1997): halaman MIT Press menolak (HTTP 403) dan PDF JKU tidak terunduh. Klaim "LSTM 1997 belum punya forget gate" bersandar pada Gers dkk. (2000) (judul dan metadata Crossref) dan sejarah di Greff dkk. (2017); klaim "constant error carousel" pada abstrak xLSTM. Klaim populer "LSTM menjembatani jeda lebih dari 1.000 langkah" tidak dicantumkan karena tidak dibaca dari sumber.
- Williams & Zipser (1989) sebagai asal istilah teacher forcing: hanya metadata Crossref yang dicek; kalimat di §2.2 sengaja memakai "lazim dirujuk".
- Volume/halaman Bengio, Simard & Frasconi (1994) tidak dicek ulang (hanya DOI).
- Arti tanda ‡ pada kolom parameter Tabel 1 AWD-LSTM tidak dicek; tanda disalin apa adanya.
- Jumlah parameter Transformer-XL untuk PTB dan ukuran vocabulary WikiText-2/103 tidak dibaca dari sumber, jadi tidak dicantumkan.
- Versi PyTorch pertama yang memiliki `pad_sequence(..., padding_side=...)` tidak diverifikasi (yang pasti: ada di 2.16.0).
- Halaman poster ICML 2025 untuk xLSTM 7B hanya muncul di hasil pencarian; venue tidak dicantumkan.
- Semua angka training lab adalah run mainan `[smoke]` R08 (satu seed, CPU). Implementasi JS akan berbeda karena float32 dan urutan operasi; toleransi ditulis di §7. Hasil RNN biasa di §7.6 sangat sensitif terhadap lr dan ukuran (empat konfigurasi dicoba), jadi tampilkan sebagai contoh, bukan hukum.
- Estimasi waktu browser (MAC per langkah) adalah aturan praktis; harus diukur saat build.

**Sumber yang perlu dibaca dengan hati-hati.**
- Pascanu dkk. (2013) menyebut "largest eigenvalue" tetapi pembuktiannya memakai norma matriks (nilai singular). Untuk matriks tak-simetris keduanya berbeda; kursus memakai nilai singular (sesuai spesifikasi) dan menyebut radius spektral sebagai penentu laju jangka panjang.
- Klaim Hartl dkk. (2026) bahwa xLSTM terbaik berasal dari kelompok penulis xLSTM sendiri; tulis sebagai klaim penulis.

**Koreksi dan klarifikasi terhadap spesifikasi M08.**
1. *`lab-ketergantungan-panjang`: "tugas kesesuaian subjek–kata kerja Bahasa Mini dengan jarak yang bisa diatur".* T3 Bahasa Mini v1 hanya punya jarak subjek→suara 5 atau 6 (objek dengan/tanpa satu SIFAT). Jarak yang bisa diatur butuh tugas turunan "T3 diperpanjang" (j SIFAT tambahan) yang **bukan** bagian Bahasa Mini v1. Lab harus memberi label itu; resep RNG di §7.6.
2. *`"assets": []`.* `lab-char-rnn` butuh teks Indonesia. Usulan: pakai aset `teks-uu28-2014` milik M03 (bebas hak cipta menurut Pasal 42 UU 28/2014) dan tambahkan M08 sebagai pemakai (`"assets": ["teks-uu28-2014"]`), supaya `OWNERSHIP.md` mencatatnya dan builder M08 tidak membuat salinan aset sendiri.
3. *Deliverable 4 dan `lab-nplm`.* Konfigurasi yang konvergen sudah diuji di Python dengan korpus dan RNG yang sama (§7.1), tetapi hasilnya: NPLM **tidak** mengalahkan Kneser–Ney secara keseluruhan pada Bahasa Mini 20.000 kalimat (3,58 vs 3,40 pada konteks 3; 3,09–3,18 vs 3,10 pada konteks 6). Kalimat lab dan prosa harus menonjolkan konteks baru dan data sedikit, bukan "NPLM lebih baik dari n-gram".
4. *Penurunan wajib \(\partial c_t/\partial c_{t-1} = f_t\) "dengan gate dianggap tetap".* Untuk `nn.LSTM` (tanpa peephole) turunan parsial terhadap \(c_{t-1}\) dengan \(h_{t-1}\) tetap memang **tepat** \(\mathrm{diag}(f_t)\); asumsi "gate tetap" diperlukan untuk Jacobian penuh (jalur lewat \(h\)). Pada LSTM ber-peephole ada suku tambahan.
5. *Penurunan \(\prod_{k=t+1}^{T}\mathrm{diag}(1-h_k^2)W_{hh}\).* Benar untuk konvensi kolom (\(h = \tanh(W_{hh}h + \dots)\), setara dengan bentuk baris PyTorch \(h_{t-1}W_{hh}^\top\)); hasil kali harus ditulis berurutan dengan faktor k = T paling kiri.
6. *FOUNDATION-SPEC §3.2 `NN.rnn` "RNN/GRU kecil dengan BPTT".* Bila `lab-ketergantungan-panjang` ingin menghitung LSTM secara live, `NN.rnn` juga perlu sel LSTM; bila tidak, kurva LSTM tetap rekaman. `lab-nplm` tidak butuh `NN.rnn`: cukup `NN.mlp` (sudah ada, `backward` mengembalikan dX untuk gradien embedding).
7. *Paper kunci "Merity dkk. (2017) AWD-LSTM".* Benar sebagai tahun arXiv (7 Agu 2017); venue tidak dicek di riset ini.

Tidak ada butir `FACTS.md` yang bertentangan dengan temuan R08. Angka Bahasa Mini (lantai 2,921149; KN orde 2–5 dari R03) dipakai apa adanya.

### Log verifikasi (24 December 2026)

Verifikator independen (agent kedua). Metode: lint; cek cakupan terhadap spesifikasi; cek klaim ke sumber primer (halaman abstrak arXiv, ar5iv, PDF JMLR/ISCA/OpenAI yang diekstrak dengan pypdf, dokumentasi PyTorch 2.16, berkas LICENSE Hugging Face); dua skrip Python independen (`.work/scratch/verifikasi-M08/verify1.py`, `verify2.py`) yang menghitung ulang vektor uji dari **teks spesifikasi** §7, bukan dari skrip R08; dan `tools/yt-verify.mjs` untuk semua ID video.

| klaim | verdict | sumber | perubahan |
|---|---|---|---|
| arXiv 2603.15590: Hauzenberger dkk., 16 Mar 2026 (v2 6 Jul 2026), distilasi keluarga Llama/Qwen/Olmo ke hibrida xLSTM, siswa "recover most of the teacher's performance" | benar | halaman abstrak arXiv | — |
| arXiv 2606.12364: Hartl dkk., 10 Jun 2026, xLSTM vs Mamba-2 vs Gated DeltaNet (pretraining kode, distilasi kode, deret waktu), "strongest overall"; satu kelompok dengan penulis xLSTM (Hochreiter, Klambauer, Böck) | benar | halaman abstrak arXiv | — |
| xLSTM 7B, arXiv 2503.13427, 17 Mar 2025 | benar | halaman abstrak arXiv | — |
| xLSTM 7B "bobot terbuka" | benar, kurang lengkap | LICENSE `NX-AI/xLSTM-7b`: NXAI Community License, berbasis Llama 3 Community License | lisensi ditambahkan di §3G |
| Tidak ada model xLSTM skala LLM yang lebih baru dari xLSTM 7B per Des 2026 | konsisten (klaim negatif, tidak bisa dibuktikan penuh) | WebSearch 24 Des 2026 | — |
| xLSTM arXiv 2405.04517: 7 Mei 2024, v2 6 Des 2024 | benar | arXiv | — |
| minLSTM/minGRU arXiv 2410.01201: 2 Okt 2024, v3 Nov 2024 | benar (v3 28 Nov 2024) | arXiv | — |
| Sak dkk. arXiv 1402.1128 berjudul "LSTM RNN architectures for large scale acoustic modeling" | **salah** | arXiv: "Long Short-Term Memory Based Recurrent Neural Network Architectures for Large Vocabulary Speech Recognition" (5 Feb 2014) | §13 diperbaiki |
| Tabel 1 AWD-LSTM (KN-5 141,2 … AWD-LSTM 57,3; dengan cache 52,8; kolom parameter dan ‡) | benar | ar5iv 1708.02182 | — |
| Tabel 2 AWD-LSTM, WT2 33M: 68,6/65,8; dengan cache 53,8/52,0 | benar | ar5iv 1708.02182 | — |
| Transformer-XL: PTB 54,5 tanpa finetuning; WT103 40,8 / 33,0 (151M) / 24,0 (151M) / 18,3 (257M) | benar | ar5iv 1901.02860, abstrak dan Tabel 1 | — |
| GPT-2 1542M zero-shot: WT2 18,34; PTB 35,76; WT103 17,48; detokenizer yang dapat dibalik | benar | PDF GPT-2, Tabel 3 | — |
| Zaremba: 2 layer, 35 langkah, state diteruskan; 86,2/82,7; 82,2/78,4; tanpa regularisasi 120,7/114,5; deep RNN Pascanu 107,5 | benar | ar5iv 1409.2329 | — |
| Token PTB 929.590/73.761/82.431, WT2 2.088.628, WT103 103.227.021; vocabulary PTB 10.000 | benar | ar5iv 1609.07843 | — |
| Bengio 2003: rumus parameter; pembagian Brown; AP 13.994.528 kata; Tabel 1 (252, 268, 276, 312, 321, 336); Tabel 2 (109 vs 117); 5 epoch ±3 minggu dengan 40 CPU | benar | PDF JMLR | — |
| Bengio 2003 "(−24%)" dan "(−8%)" sebagai penurunan perplexity | **salah label** | PDF JMLR: "difference of about 24% … about 8%", dihitung relatif terhadap MLP; penurunan dari n-gram 19% dan 7% | §5.1 dan Fakta lintas modul diperbaiki |
| NPLM AP News 11.904.264 parameter | benar | dihitung ulang (Python) | — |
| Mikolov 2010: "around 50% reduction"; "truncated backpropagation through time with τ = 1"; tabel WSJ 336→271, 287→225, 221→156, WER 13,5→11,7 | benar | PDF ISCA | — |
| ELMo: 2 layer biLSTM 4.096 unit, proyeksi 512, residual; 2.048 filter + 2 highway + proyeksi 512; 10 epoch 1B Word; 39,7 vs 30,0; bobot softmax-normalized; γ; WSD/POS; "up to 20%" | benar | ar5iv 1802.05365 | — |
| Karpathy 2015: tanggal 21 Mei 2015, Hutter Prize 100 MB, kutipan "word-space structure", 300 iterasi (kutip dan titik), neuron URL / `[[ ]]` / linear / "www", "slightly hand-wavy" | benar | karpathy.github.io | — |
| Karpathy, Johnson & Fei-Fei: "line lengths, quotes and brackets" | benar | abstrak arXiv 1506.02078 | — |
| Greff: 5.400 run ≈ 15 tahun CPU; forget gate dan aktivasi keluaran paling kritis | benar | abstrak arXiv 1503.04069 | — |
| Jozefowicz: lebih dari sepuluh ribu arsitektur; kutipan bias forget 1 | benar | PMLR v37 | — |
| Chung: "we found GRU to be comparable to LSTM"; NIPS 2014 Deep Learning workshop | benar | abstrak arXiv 1412.3555 | — |
| Vaswani Tabel 1 (empat baris) | benar | ar5iv 1706.03762 | — |
| Pascanu: syarat cukup vanishing λ₁ < 1/γ dengan λ₁ disebut "largest eigenvalue"; γ = batas turunan σ | benar | ar5iv 1211.5063 | — |
| Signature tujuh fungsi `meta.fns` dan perilaku API §4.4 (h_n mengabaikan `batch_first`, arah mundur di `output[:, 0, H:]`, bentuk `proj_size`, pesan error dan peringatan, `padding_side`, packing, inisialisasi U(±1/√h), error tanpa `detach`, peringatan oneDNN) | benar | `inspect.signature` dan eksekusi, torch 2.16.0+cpu | — |
| Docstring: urutan i, f, g, o; "cell gate"; rujukan 1402.1128; rumus GRU (reset sesudah W_hn) beserta catatan varian asli W_hn(r ⊙ h); "multi-layer Elman RNN"; halaman dokumentasi 2.16 HTTP 200 | benar | docstring torch 2.16.0; docs.pytorch.org | — |
| Semua jumlah parameter §3 (640/1.920/2.560/1.460; 2 layer dua arah 3.760/11.280/15.040/5.840; 72; 576; 16.464; 25.008; 5.912/9.112/10.712; 12.376; NPLM 6.088–25.176) | benar | `sum(p.numel())` | — |
| Contoh skalar BPTT, contoh satu langkah LSTM, angka kuis (0,8¹⁰; 0,95²⁰; ln 88; log₂ 48) | benar | Python | — |
| Vektor uji `lab-gradien-memudar`: RNN s = 0,5–3,0, linear, skala input 0,1; ρ/σ_max 0,60; LSTM b_f = −2…5 termasuk ∏f | benar | dihitung ulang dari teks §7.3 dengan `vai_rng` | — |
| Vektor uji `lab-rnn-unroll-3d`: h₁, h₂, h₆, h₇, selisih per langkah, σ_max 1,5571, W_xh[0, 0..1] | benar | dihitung ulang dari teks §7.2 | — |
| `lab-rnn-unroll-3d`: W_hh[0,0] = −0,0154202 | **salah** | perhitungan ulang: 0,317479 (sama dengan sidecar `unroll_3d.Whh_00`) | §7.2 diperbaiki |
| LSTM rancangan: jejak "AxByB]", "BAAA]", "A]"/"B]", varian K2, k = 1.000/2.000; 0 salah pada uji acak | benar | implementasi numpy independen; uji acak sendiri 1.204 sekuens (pengecoh 0–300): 0 salah, nilai mutlak h_m minimum 0,750 | — |
| LSTM rancangan: "benar sampai k = 2.764, salah mulai 2.765" | **salah menurut aturan baca lab** (memakai tanda h_m, bukan ambang 0,01) | perhitungan ulang: "A" sampai 2.735, "tidak tahu" 2.736–2.794, "B" mulai 2.795; tanda berbalik di 2.765 | §0, §7.4, §11, sidecar diperbaiki |
| Enam video terpilih + dua kandidat: judul, kanal, durasi, tanggal, chapter; dua video CS224N tidak bisa di-embed | benar | `tools/yt-verify.mjs`, 24 Des 2026 | — |
| Konsistensi lintas modul: FACTS (frontend `torch.jit` dihapus di 2.16), R03 (lantai 2,921149; KN-2 4,583) | benar | `_swarm/FACTS.md`, R03 | — |

**Cakupan terhadap spesifikasi.** Semua ada: anchor wajib, enam lab (algoritma dan ≥ 3 vektor uji), G1–G7, storyboard `v-lstm-gate`, tujuh kartu fungsi, 16 istilah, empat penurunan wajib, empat miskonsepsi wajib, serta deliverable 1–3 dan 5–7.

**Deliverable 4 baru terpenuhi sebagian.** Konfigurasinya sudah diuji di Python dengan data dan RNG yang sama, tetapi target "konvergen di browser ≤ 20 detik" belum terbukti. Waktu browser di §7.1 dan §7.5 masih aturan praktis. Run char-RNN 1.000 langkah di PyTorch CPU sendiri sudah 21,7 detik (H 48). Builder wajib mengukur. Bila lewat 20 detik, turunkan default `lab-char-rnn` ke 600 langkah (rekaman 1,931 bit/karakter) atau pakai rekaman.

**Tidak diverifikasi ulang (di luar anggaran):**
- angka training mainan NPLM, char-RNN, dan uji jarak jauh (rekaman `[smoke]` R08, satu seed);
- selisih GRU PyTorch vs Cho 0,296 (bergantung bobot acak R08);
- isi paper Cho 2014, yang hanya dicek lewat catatan di docstring `nn.GRU`;
- kutipan abstrak xLSTM 7B tentang "linear compute scaling" (tanggal dan judul dicek; kutipan tidak dibaca ulang).

### Fakta lintas modul
- torch 2.16.0: `nn.LSTM` menyimpan blok gate berurutan i, f, g, o; jumlah parameter per layer per arah RNN \(h(d+h)+2h\), GRU 3×, LSTM 4×, LSTM dengan `proj_size` p \(4h(d+p)+8h+ph\); LSTM(10, 20) = 2.560, GRU(10, 20) = 1.920, RNN(10, 20) = 640 — introspeksi + `sum(p.numel())`, 2026-12-24
- torch 2.16.0: `h_n`/`c_n` tidak mengikuti `batch_first` (selalu (D·num_layers, N, H)); pada LSTM dua arah state akhir arah mundur ada di `output[:, 0, H:]`, bukan `output[:, -1, H:]` — dijalankan, 2026-12-24
- torch 2.16.0: `nn.GRU` mengalikan reset gate sesudah \(W_{hn}h+b_{hn}\), berbeda dengan Cho dkk. 2014 pers. 8 \(U(r\odot h)\); dengan bobot sama selisih \(h_6\) 0,296 — docstring + dijalankan + PDF arXiv 1406.1078, 2026-12-24
- torch 2.16.0: semua bobot dan bias RNN/LSTM/GRU diinisialisasi \(U(-1/\sqrt{h}, 1/\sqrt{h})\) (bias forget awal ≈ 0); `dropout` hanya di antara layer (peringatan bila num_layers = 1); `pack_padded_sequence` menuntut lengths di CPU dan urut menurun bila `enforce_sorted=True`; `pad_sequence` punya `padding_side` — introspeksi + dijalankan, 2026-12-24
- Bengio dkk. 2003: PPL uji Brown 252 (MLP + trigram) vs n-gram terbaik 312 (paper: selisih ±24%, dihitung relatif terhadap MLP; sebagai penurunan dari 312 = 19%); AP News 109 vs KN-5 117 (paper: ±8%; penurunan 7%); 5 epoch AP News ±3 minggu dengan 40 CPU; parameter \(|V|(1+nm+h)+h(1+(n-1)m)\) — PDF JMLR, 2026-12-24
- PTB (Tabel 1 AWD-LSTM): KN-5 141,2; RNN 124,7; LSTM large (Zaremba) 78,4; AWD-LSTM 57,3 (52,8 dengan cache pointer); WikiText-2 AWD-LSTM 65,8 (52,0 dengan cache) — arXiv 1708.02182, 2026-12-24
- GPT-2 1542M zero-shot: PTB 35,76, WikiText-2 18,34, WikiText-103 17,48; Transformer-XL: WikiText-103 18,3 (257M), PTB 54,5 tanpa finetuning — Tabel 3 paper GPT-2; arXiv 1901.02860, 2026-12-24
- Vaswani dkk. 2017 Tabel 1: self-attention O(n²·d) / O(1) operasi berurutan / O(1) jalur; rekuren O(n·d²) / O(n) / O(n) — arXiv 1706.03762, 2026-12-24
- ELMo: 2 layer biLSTM 4.096 unit, proyeksi 512, CNN karakter 2.048 filter; 10 epoch 1B Word Benchmark, PPL rata-rata maju–mundur 39,7; enam tugas, hingga 20% pengurangan galat relatif — arXiv 1802.05365, 2026-12-24
- Jozefowicz dkk. 2015: bias forget gate 1 menutup selisih LSTM–GRU; Greff dkk. 2017: 5.400 run, forget gate dan aktivasi keluaran paling kritis; forget gate dari Gers dkk. 2000 (Neural Computation 12(10):2451–2471) — PMLR v37, arXiv 1503.04069, Crossref, 2026-12-24
- xLSTM 7B (arXiv 2503.13427, 17 Mar 2025) masih model xLSTM skala LLM terbaru per 24 Des 2026; riset 2026: distilasi ke hibrida xLSTM (arXiv 2603.15590) dan perbandingan xLSTM/Mamba-2/Gated DeltaNet (arXiv 2606.12364) — arXiv + pencarian, 2026-12-24
- Bahasa Mini v1, NPLM jendela 6 (m 8, 1.500 langkah) pada posisi berkonteks baru (5,24%): PPL 1,576 vs KN orde 7 1,965 vs kebenaran 1,475; KN orde 6 dan 7 (latih 20.000 kalimat) 3,098 dan 3,095 — dihitung R08, 2026-12-24
- Teks UU 28/2014 bersih huruf kecil: 48 karakter unik, entropi unigram 4,239 bit/karakter (90% awal); GRU 48 unit (16.464 parameter) mencapai 1,79 bit/karakter validasi setelah 1.000 langkah — dihitung R08 (smoke), 2026-12-24
