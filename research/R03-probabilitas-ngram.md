# R03 — Probabilitas, Teori Informasi & Language Model N-gram
> Riset swarm • Tanggal: 2026-12-24 • Modul: modules/m03-probabilitas-ngram/ • Status: final

## 0. Ringkasan untuk builder

1. **Satu besaran untuk semua model.** Dari n-gram Shannon 1948 sampai LLM 2026, yang dioptimalkan sama: cross-entropy prediksi token berikutnya, rata-rata \(-\ln q(w_t \mid w_{<t})\) per token (PyTorch memakai log natural, jadi satuannya nat). Modul ini membangunnya dari nol: probabilitas bersyarat → chain rule → MLE → entropy/cross-entropy/KL → perplexity → softmax → n-gram → smoothing → batas n-gram.
2. **Definisi language model** = distribusi atas *seluruh* barisan token, difaktorkan autoregresif \(P(w_{1..n}) = \prod_t P(w_t \mid w_{<t})\), dengan token akhir `</s>` agar peluang semua panjang kalimat berjumlah 1.
3. **Aha 1 (lab 3D): peluang kalimat = hasil kali sepanjang jalur pohon.** Contoh eksak Bahasa Mini (parameter usulan §3): "budi makan nasi ." = 0,071726 × 0,081328 × 0,2 × 0,392 × 1 = 0,000457 (−11,09 bit). Bahasa Mini usulan punya **120.377 kalimat berbeda**; jumlah simpul pohon per kedalaman naik dari 25 (token pertama) ke puncak 95.735 di kedalaman 8. Tabel semua jalur tidak mungkin dibuat untuk bahasa nyata.
4. **Aha 2: MLE = menghitung frekuensi.** Turunkan dengan pengali Lagrange (versi singkat). Meminimalkan NLL sama dengan meminimalkan cross-entropy terhadap distribusi empiris. Gradien NLL terhadap logit = \(p - y\) (dicek autograd: logit [2, 1, 0,1], target 0 → [−0,341; 0,2424; 0,0986]). Ini pratinjau M05.
5. **Aha 3: \(H(p,q) = H(p) + D_{KL}(p\Vert q) \ge H(p)\), dan KL tidak simetris.** Contoh 4 simbol p = [1/2, 1/4, 1/8, 1/8], q = [0,7; 0,1; 0,1; 0,1]: H(p) = 1,75 bit, H(p,q) = 1,918 bit, KL(p‖q) = 0,168 bit, KL(q‖p) = 0,143 bit. KL juga melanggar ketaksamaan segitiga (Bern(0,9)→Bern(0,5)→Bern(0,1): 2,536 > 0,531 + 0,737).
6. **Aha 4: perplexity = jumlah pilihan efektif ("dadu bersisi k").** Model seragam atas V simbol punya PPL = V, jadi loss awal model acak ≈ ln V: ln 87 = 4,47 (Bahasa Mini), ln 512 = 6,24 (tokenizer model 260K), ln 50.257 = 10,82 (vocab GPT-2, dicek dari `config.json`).
7. **Aha 5: ada lantai yang tidak bisa ditembus.** Entropy rate eksak Bahasa Mini usulan = **1,0720 nat/token (1,5465 bit) → PPL lantai 2,9211**. Dilatih pada 20.000 kalimat dan diuji pada 2.000 kalimat lain: unigram 39,30; bigram KN 4,58; trigram 3,57; 4-gram 3,40; 5-gram 3,25. N-gram ideal berdata tak hingga (F_n ala Shannon) baru menyentuh lantai pada orde 7.
8. **Temperature tidak menambah pengetahuan.** Logit [2; 1; 0,1]: T = 0,5/1/2 memberi entropy 0,454/0,847/1,026 nat; urutan peringkat dan argmax tidak berubah. Detail top-k/top-p milik M26.
9. **Stabilitas numerik wajib diajarkan dengan demo nyata.** `exp` float32 meluap di atas 88,72 (float64 di atas 709,78). Softmax naif pada [1000, 1001, 1002] → `nan`; log-sum-exp stabil = 1002,4076. `log(softmax)` float32 pada [0, 120] → −inf, `log_softmax` → −120.
10. **N-gram ala Shannon**: angka persis 1948 (enam contoh aproksimasi, BSTJ 27 hlm. 388) dan 1951 (F₀ 4,70 → F₁ 4,14 → F₂ 3,56 → F₃ 3,3 → F_word 2,62 bit/huruf; batas 0,6–1,3 bit/huruf pada N = 100) ada di §2.4 dan sidecar.
11. **Smoothing**: tanpa smoothing, satu n-gram uji yang tak pernah terlihat membuat perplexity tak hingga (Bahasa Mini 5-gram: 4,2% token uji berpeluang 0). Add-1 makin buruk di orde tinggi (5-gram: 6,67 vs KN 3,25). KN memakai *continuation count*: pada korpus mini, P(kucing | melihat) = 0,35 tetapi P(ayam | melihat) = 0,05, padahal "ayam" lebih sering muncul (karena hanya muncul setelah "sate"). Hasilnya cocok persis dengan NLTK 3.10.4.
12. **Batas n-gram (jembatan ke M07/M08)**: (a) Hukum Zipf: pada UU 28/2014, 100 kata teratas menutup 61,9% token dan 40,9% tipe kata hanya muncul sekali; (b) konteks mungkin \(V^{n-1}\) meledak (UU: 1.547³ ≈ 3,7 miliar konteks 4-gram, yang muncul 9.218); (c) tidak ada generalisasi antar kata ("kucing" dan "anjing" tidak berbagi hitungan); (d) konteks pendek: T3 (suara hewan) dan T6 (penjumlahan) Bahasa Mini butuh orde 6–7.
13. **Lab paling bernilai**: `lab-prediksi-berikutnya` (kebenaran eksak vs n-gram + KL) dan `lab-shannon-ngram` (teks makin mirip bahasa, tabel meledak, model mulai menyalin: sampel 5-gram 78,5% valid, 77,5% salinan persis korpus latih).
14. **Jebakan terbesar untuk builder**: `F.cross_entropy` menerima **logit**, bukan probabilitas (memberi softmax → loss salah tanpa error: 0,723 vs 0,280); NLTK `KneserNeyInterpolated` default `discount=0.1` (bukan 0,75) dan `padded_everygram_pipeline` menambah n−1 `</s>`; perplexity hanya bisa dibandingkan pada tokenizer dan data uji yang sama; bit vs nat; `</s>` dihitung dalam N, `<s>` tidak.
15. **Bahasa Mini belum dibekukan.** FOUNDATION-SPEC §4 tidak menetapkan banyak peluang internal (lokasi, preposisi, kelas subjek, seed dunia). Riset ini mengusulkan nilai lengkap (§3) dan semua angka Bahasa Mini di catatan ini bergantung pada usulan itu. Lab wajib menghitung angka langsung dari `TXT.mini`; angka di sini adalah acuan uji paritas bila orchestrator mengadopsi usulan.
16. **Teks Indonesia berlisensi jelas**: UU No. 28 Tahun 2014 tentang Hak Cipta (batang tubuh + penjelasan, PDF resmi peraturan.go.id, 110.164 byte setelah dibersihkan). Pasal 42 huruf b UU itu sendiri: "Tidak ada Hak Cipta atas ... peraturan perundang-undangan" (dicek di PDF resmi). Teks atribusi di §7.4.
17. Semua kode diberi label `[dijalankan]` (torch 2.16.0+cpu, numpy 2.5.5, nltk 3.10.4, Python 3.12.10). Tidak ada training; seluruh modul adalah hitungan non-neural.

## 1. Urutan pengajaran yang direkomendasikan

Urutan mengikuti outline spesifikasi; semua anchor wajib dipakai. Tiap bagian dibuka dengan contoh angka kecil, lalu lab, lalu jembatan ke modul lain.

| # | Anchor | Isi | Gambar / lab / video | Menit |
|---|---|---|---|---|
| 0 | (pembuka, tanpa anchor baru) | Pertanyaan pemandu, peta anatomi dengan kotak "logit → sampling" disorot, perkenalan Bahasa Mini (versi disebut di halaman) | video `v-prediksi-token` (60–90 detik) | 5 |
| 1 | `s-probabilitas` | Distribusi diskret, gabungan, marginal, bersyarat, Bayes, independensi; tabel 2×3 kata (§2.1) | kuis cepat | 15 |
| 2 | `s-chain-rule` | Definisi kondisional → chain rule → faktorisasi autoregresif; `</s>`; kalimat sebagai jalur; log-prob dijumlah | G1, `lab-pohon-kalimat-3d` | 20 |
| 3 | `s-mle` | Likelihood, log-likelihood, NLL; MLE kategorikal = frekuensi relatif (Lagrange singkat); gradien \(p-y\) | contoh hitung (nasi/roti/sate/ikan) | 15 |
| 4 | `s-entropi` | Surprisal, entropy, bit vs nat, cross-entropy, KL, \(H(p,q)=H(p)+KL\), Gibbs, KL bukan jarak; eksperimen tebak huruf Shannon 1951 | G2, G3, `lab-entropi` | 25 |
| 5 | `s-perplexity` | PPL = jumlah pilihan efektif; model seragam → PPL = V, loss awal ≈ ln V; bits per character/byte/token; lantai = entropy rate; mengapa beda tokenizer tak bisa dibandingkan | G6, tautan maju ke `lab-prediksi-berikutnya` | 15 |
| 6 | `s-softmax` | Logit, softmax, invarian geser, temperature, argmax vs sampling, overflow dan log-sum-exp, `log_softmax`, kartu fungsi torch | `lab-softmax-temperatur` | 20 |
| 7 | `s-ngram` | Asumsi Markov, hitungan, padding `<s>`/`</s>`, generasi orde 0–5 (karakter dan kata), contoh 1948, F_n Bahasa Mini | G4, `lab-shannon-ngram` | 20 |
| 8 | `s-smoothing` | Hitungan nol; Laplace/add-k; interpolasi; backoff; absolute discounting; Kneser–Ney (continuation probability) dengan contoh tangan; konvensi NLTK | G5 | 20 |
| 9 | `s-batas-ngram` | Hukum Zipf dan ekor panjang; \(V^{n-1}\) vs konteks yang muncul; tiga batas n-gram; lantai perplexity; jembatan ke M07 (embedding) dan M08 (neural LM) | `lab-zipf`, `lab-prediksi-berikutnya` | 10 |

Alasan penempatan:
- `lab-prediksi-berikutnya` diletakkan di `s-batas-ngram` karena butuh n-gram orde 1–4 dan memperlihatkan dua batas sekaligus (lantai dan ketergantungan jauh). Di `s-perplexity` cukup kotak "coba nanti" yang menaut ke lab itu.
- Video `v-prediksi-token` dipakai di pembuka karena menjawab pertanyaan pemandu secara visual sebelum ada rumus.
- Kartu fungsi PyTorch dikumpulkan di `s-softmax` (softmax, log_softmax, logsumexp, cross_entropy, multinomial, Categorical) dan `collections.Counter` di `s-ngram`.
- Batas cakupan dijaga: tokenisasi hanya disebut (M06), sampling selain greedy/temperature hanya ditaut (M26), kalibrasi dan halusinasi (M30), benchmark (M40).

## 2. Penjelasan konsep inti

Semua angka di bagian ini dihitung ulang dengan Python (skrip `.work/scratch/riset-M03/vectors.py`, `kn_example.py`, `bm/analyze.py`). Angka Bahasa Mini memakai parameter usulan §3.

### 2.1 Probabilitas diskret, gabungan, marginal, bersyarat, Bayes (`s-probabilitas`)

**Intuisi.** Language model menjawab "kata apa yang mungkin muncul berikutnya, dan seberapa mungkin". Itu pertanyaan probabilitas bersyarat: peluang kata kedua *diketahui* kata pertama.

**Definisi.** Distribusi diskret memberi tiap hasil \(x\) bilangan \(P(x) \ge 0\) dengan \(\sum_x P(x) = 1\). Untuk dua variabel \(A, B\):
- gabungan \(P(A=a, B=b)\);
- marginal \(P(A=a) = \sum_b P(a,b)\);
- bersyarat \(P(b \mid a) = P(a,b)/P(a)\) bila \(P(a) > 0\);
- Bayes \(P(a \mid b) = P(b \mid a)\,P(a)/P(b)\);
- independen bila \(P(a,b) = P(a)P(b)\) untuk semua pasangan.

**Contoh angka (tabel kata, bukan dadu).** 20 frasa dua kata dari dunia mainan:

| kata 1 \ kata 2 | mengeong | makan | membaca | marginal |
|---|---|---|---|---|
| kucing | 6 | 3 | 0 | 9/20 = 0,45 |
| budi | 0 | 5 | 6 | 11/20 = 0,55 |
| marginal | 0,30 | 0,40 | 0,30 | 1 |

- \(P(\text{makan} \mid \text{kucing}) = 3/9 = 0{,}333\); \(P(\text{kucing} \mid \text{makan}) = 3/8 = 0{,}375\).
- Bayes: \(0{,}333 \times 0{,}45 / 0{,}40 = 0{,}375\). Cocok.
- Tidak independen: \(P(\text{kucing}, \text{makan}) = 0{,}15 \ne P(\text{kucing})P(\text{makan}) = 0{,}18\).
- \(P(\text{membaca} \mid \text{kucing}) = 0\): kejadian nol di data. Ini benih masalah smoothing di §2.8.

**Miskonsepsi.** \(P(b \mid a) \ne P(a \mid b)\). "Kucing biasanya mengeong" tidak sama dengan "yang mengeong biasanya kucing", walau di tabel ini keduanya kebetulan 1.

### 2.2 Chain rule dan faktorisasi autoregresif (`s-chain-rule`)

**Intuisi.** Kalimat dibangun kata demi kata. Peluang seluruh kalimat = peluang kata pertama × peluang kata kedua *diberi* kata pertama × … Inilah yang disebut **autoregresif**: tiap token diprediksi dari token-token sebelumnya.

**Penurunan.** Dari definisi kondisional, \(P(a,b) = P(a)\,P(b \mid a)\). Terapkan berulang:
$$P(w_1,w_2,w_3) = P(w_1)\,P(w_2,w_3 \mid w_1) = P(w_1)\,P(w_2 \mid w_1)\,P(w_3 \mid w_1,w_2)$$
dan secara umum
$$P(w_1,\dots,w_n) = \prod_{t=1}^{n} P(w_t \mid w_{<t}).$$
Tidak ada asumsi apa pun di sini: faktorisasi ini selalu benar. Asumsi baru masuk di n-gram (§2.7), saat \(w_{<t}\) dipotong.

**Mengapa `</s>` wajib.** Tanpa simbol akhir, model memberi peluang untuk "budi makan" sekaligus untuk semua perpanjangannya, sehingga jumlah peluang semua kalimat dengan panjang berbeda tidak lagi 1. Dengan `</s>` sebagai token yang juga diprediksi, setiap kalimat lengkap adalah satu jalur yang berakhir di daun, dan semua daun berjumlah 1. Awal kalimat diberi `<s>` sebagai konteks, tetapi `<s>` tidak pernah diprediksi.

**Contoh eksak (Bahasa Mini usulan, nilai dari distribusi sebenarnya):**

| langkah | token | \(P(w_t \mid w_{<t})\) | \(\log_2\) |
|---|---|---|---|
| 1 | budi | 0,071726 | −3,801 |
| 2 | makan | 0,081328 | −3,620 |
| 3 | nasi | 0,2 | −2,322 |
| 4 | . | 0,392 | −1,351 |
| 5 | `</s>` | 1 | 0 |
| | **hasil kali** | **0,000457333** | **−11,094 bit** |

Faktor pertama berasal dari empat templat yang bisa diawali nama: T1 0,28 × (5/6 × 1/8 + 1/6 × 1/14) + T2 0,17 × 1/14 + T4 0,15 × 1/8 + T5 0,15 × (1/3 × 1/6) = 0,071726. Faktor "." = 0,392 = 0,56 (tanpa sifat dan tanpa "itu") × 0,7 (tanpa lokasi).

**Mengapa log.** Hasil kali puluhan peluang kecil cepat underflow. Jumlah log tidak: \(\log P(w_{1..n}) = \sum_t \log P(w_t \mid w_{<t})\). Lab pohon menampilkan keduanya.

**Ledakan jalur.** Jumlah prefiks berbeda di Bahasa Mini usulan menurut kedalaman t (t = 1 … 11): 25; 191; 884; 5.635; 19.391; 48.179; 79.805; 95.735; 78.544; 40.660; 12.348. Bahasa Mini terbatas (maksimal 10 kata + `</s>`), jadi pohonnya menyempit lagi. Bahasa nyata tidak terbatas: dengan V = 50.257 token, kedalaman 3 saja sudah \(50.257^3 \approx 1{,}27 \times 10^{14}\) jalur.

**Miskonsepsi "language model menyimpan kalimat".** Model menyimpan *parameter distribusi bersyarat* (di n-gram: tabel hitungan; di LLM: bobot), bukan daftar kalimat. Model bisa memberi peluang pada kalimat yang tidak pernah dilihat, dan sebaliknya bisa menyalin kalimat latih bila parameternya cukup banyak (lihat §2.7, sampel 5-gram).

### 2.3 Likelihood, NLL, dan MLE (`s-mle`)

**Intuisi.** Kita punya data dan model berparameter θ. *Likelihood* bertanya: seberapa besar peluang data ini menurut θ? MLE memilih θ yang membuat data paling mungkin.

**Definisi.** Untuk data token i.i.d. \(x_1..x_N\) dari distribusi kategorikal \(\theta = (\theta_1..\theta_K)\) dengan hitungan \(c_k\):
$$\mathcal{L}(\theta) = \prod_{i=1}^{N} \theta_{x_i} = \prod_k \theta_k^{c_k},\qquad \log\mathcal{L} = \sum_k c_k \log\theta_k,\qquad \text{NLL} = -\sum_k c_k\log\theta_k .$$

**Penurunan MLE (Lagrange, versi singkat).** Maksimalkan \(\sum_k c_k\log\theta_k\) dengan kendala \(\sum_k\theta_k = 1\):
$$\Lambda = \sum_k c_k\log\theta_k - \lambda\Big(\sum_k\theta_k - 1\Big),\qquad \frac{\partial\Lambda}{\partial\theta_k} = \frac{c_k}{\theta_k} - \lambda = 0 \Rightarrow \theta_k = \frac{c_k}{\lambda}.$$
Kendala memberi \(\lambda = \sum_k c_k = N\), jadi \(\hat\theta_k = c_k/N\): **MLE = frekuensi relatif**. Untuk bigram, hal yang sama berlaku per konteks: \(\hat P(w \mid v) = C(vw)/\sum_u C(vu)\).

**Contoh angka.** Setelah "makan" teramati nasi 4, roti 3, sate 2, ikan 1 (N = 10).
- MLE θ = (0,4; 0,3; 0,2; 0,1). NLL = 12,7985 nat, atau 1,2799 nat per token (= entropy distribusi empiris).
- θ seragam (0,25 × 4): NLL = 13,8629 (1,3863 per token).
- θ = (0,3; 0,3; 0,2; 0,2): NLL = 13,2561. Semua pilihan lain lebih buruk dari MLE.

**Mengapa meminimalkan NLL, bukan memaksimalkan likelihood.** (1) Log mengubah hasil kali menjadi jumlah, stabil secara numerik. (2) Rata-rata NLL per token = cross-entropy antara distribusi empiris dan model (§2.4). Meminimalkannya = meminimalkan KL ke data. (3) Optimizer di M05 meminimalkan.

**Gradien NLL terhadap logit (pratinjau M05).** Bila \(q = \text{softmax}(z)\) dan target one-hot \(y\):
$$\ell = -\log q_y = -z_y + \log\sum_j e^{z_j},\qquad \frac{\partial\ell}{\partial z_k} = -[k=y] + \frac{e^{z_k}}{\sum_j e^{z_j}} = q_k - y_k .$$
Contoh: z = [2; 1; 0,1], y = 0 → q = [0,6590; 0,2424; 0,0986], gradien = [−0,3410; 0,2424; 0,0986]. Autograd PyTorch memberi angka yang sama (`[dijalankan]`, §4). Arti: logit target didorong naik sebesar kekurangan peluangnya, logit lain didorong turun sebesar peluang yang "salah alamat".

### 2.4 Surprisal, entropy, cross-entropy, KL (`s-entropi`)

**Intuisi.** Kejadian langka lebih "mengejutkan" dan membawa lebih banyak informasi. Entropy = kejutan rata-rata = panjang kode rata-rata minimum.

**Definisi.**
- Surprisal \(I(x) = -\log_b p(x)\). Basis 2 → bit; basis e → nat. 1 nat = 1/ln 2 = 1,4427 bit.
- Entropy \(H(p) = -\sum_x p(x)\log p(x)\), dengan \(0\log 0 = 0\).
- Cross-entropy \(H(p,q) = -\sum_x p(x)\log q(x)\): panjang kode rata-rata bila data berasal dari p tetapi kode dirancang untuk q.
- KL divergence \(D_{KL}(p\Vert q) = \sum_x p(x)\log\frac{p(x)}{q(x)}\).
- Identitas: \(H(p,q) = H(p) + D_{KL}(p\Vert q)\) (pisahkan \(\log q = \log p - \log(p/q)\)).

**Gibbs: KL ≥ 0.** Dengan \(\ln u \le u - 1\):
$$-D_{KL}(p\Vert q) = \sum_x p\ln\frac{q}{p} \le \sum_x p\Big(\frac{q}{p} - 1\Big) = \sum_{x:p>0} q - 1 \le 0 .$$
Jadi \(H(p,q) \ge H(p)\), sama dengan bila dan hanya bila q = p. Akibatnya, meminimalkan cross-entropy terhadap q (dengan p tetap) = meminimalkan KL.

**Contoh hitung lengkap 4 simbol** (wajib spesifikasi). p = [1/2, 1/4, 1/8, 1/8] (kenyataan), q = [0,7; 0,1; 0,1; 0,1] (model), u seragam.

| besaran | rumus | bit | nat |
|---|---|---|---|
| surprisal p | −log₂ p | 1; 2; 3; 3 | — |
| H(p) | ½·1 + ¼·2 + ⅛·3 + ⅛·3 | 1,75 | 1,213008 |
| H(p,q) | ½·0,5146 + ¼·3,3219 + ¼·3,3219 | 1,918251 | 1,329630 |
| KL(p‖q) | 1,918251 − 1,75 | 0,168251 | 0,116622 |
| H(q) | | 1,356780 | 0,940448 |
| H(q,p) | | 1,5 | 1,039721 |
| KL(q‖p) | | 0,143220 | 0,099273 |
| H(p,u) | log₂ 4 | 2 | 1,386294 |
| KL(p‖u) = KL(u‖p) | | 0,25 | 0,173287 |
| PPL(p) | 2^1,75 | 3,3636 | |
| PPL model q pada data p | 2^1,918251 | 3,7796 | |

Catatan: KL(p‖u) = KL(u‖p) = 0,25 hanya kebetulan; pakai pasangan p, q untuk memperlihatkan asimetri.

**KL bukan jarak.** Tidak simetris (0,168 vs 0,143), dan melanggar ketaksamaan segitiga: A = Bern(0,9), B = Bern(0,5), C = Bern(0,1) memberi KL(A‖C) = 2,5359 bit > KL(A‖B) + KL(B‖C) = 0,5310 + 0,7370 = 1,2680 bit. Arah KL punya makna: KL(p‖q) menghukum keras bila q kecil di tempat p besar (model "kaget" pada data nyata). Itulah arah yang dioptimalkan training LM.

**Entropy sebagai panjang kode (G2).** Untuk p di atas, kode prefiks 0, 10, 110, 111 punya panjang 1, 2, 3, 3; rata-rata 1,75 bit = H(p). Kode yang dirancang untuk q (panjang ideal 0,51; 3,32; 3,32; 3,32 bit) dipakai pada data p menghabiskan 1,918 bit: kelebihannya tepat KL. Pandangan "model = kompresor" ini dibahas modern oleh Delétang dkk. (2023): Chinchilla 70B mengompres patch ImageNet ke 43,4% dan LibriSpeech ke 16,4% ukuran mentah (abstrak arXiv 2309.10668, dicek).

**Eksperimen Shannon (1948, 1951).**
- 1948 (BSTJ 27, hlm. 388): enam aproksimasi bahasa Inggris dengan alfabet 27 simbol. Orde-0: "XFOML RXKHRJFFJUJ ZLPWCFWKCYJ …"; orde-1: "OCRO HLI RGWR NMIELWIS EU LL …"; orde-2: "ON IE ANTSOUTINYS ARE T INCTORE ST BE S DEAMY …"; orde-3: "IN NO IST LAT WHEY CRATICT FROURE BIRS GROCID …"; kata orde-1: "REPRESENTING AND SPEEDILY IS AN GOOD APT OR COME …"; kata orde-2: "THE HEAD AND IN FRONTAL ATTACK ON AN ENGLISH WRITER THAT THE CHARACTER OF THIS POINT …". Teks lengkap di sidecar. Shannon mencatat sampel punya struktur wajar sampai kira-kira dua kali jangkauan konstruksinya.
- 1948 hlm. 399: redundansi bahasa Inggris kira-kira 50% bila struktur statistik dibatasi sekitar delapan huruf.
- 1951 (BSTJ 30:50–64): F_N = entropy bersyarat huruf berikutnya diberi N−1 huruf sebelumnya. Alfabet 26 huruf: F₀ = log₂ 26 = 4,70; F₁ = 4,14; F₂ = 7,70 − 4,14 = 3,56; F₃ = 11,0 − 7,7 = 3,3; F_word = 2,62 bit/huruf. Alfabet 27 (dengan spasi): 4,76; 4,03; 3,32; 3,1; 2,14 (hlm. 51–54). F_word berasal dari entropy kata 11,82 bit/kata (hukum Zipf \(p_n = 0{,}1/n\) sampai peringkat 8.727) dibagi 4,5 huruf/kata (hlm. 53).
- Eksperimen menebak (hlm. 54): subjek menebak huruf demi huruf "THE ROOM WAS NOT VERY LIGHT A SMALL OBLONG …"; huruf yang tertebak benar ditulis "-". Dari distribusi jumlah tebakan, Shannon menurunkan batas atas dan bawah: N = 1: 4,03/3,19; N = 15: 2,1/1,2; N = 100: **1,3/0,6 bit/huruf** (hlm. 64). Kesimpulan abstrak: efek jarak jauh sampai 100 huruf menurunkan entropy ke orde 1 bit per huruf, redundansi kira-kira 75% (hlm. 50).

**Miskonsepsi.** "Entropy = ketidakteraturan fisik." Di sini entropy adalah sifat *distribusi*, bukan sifat satu kalimat. Satu kalimat punya surprisal; entropy adalah rata-ratanya.

### 2.5 Perplexity, bits per character, dan lantai (`s-perplexity`)

**Intuisi.** Bila model rata-rata ragu di antara k pilihan yang sama mungkin, perplexity-nya k. Perplexity = "jumlah pilihan efektif" (G6: dadu bersisi k).

**Definisi.** Untuk data uji \(w_1..w_N\) (N menghitung `</s>` tetapi tidak `<s>`, sesuai SLP3 §3.3 catatan kaki 2):
$$\text{PPL} = \exp\Big(-\frac{1}{N}\sum_{t=1}^{N}\ln q(w_t \mid w_{<t})\Big) = 2^{\,\text{cross-entropy dalam bit}} = q(w_1..w_N)^{-1/N}.$$

**Model seragam → PPL = V.** Bila \(q(w)=1/V\) untuk semua w, \(-\frac1N\sum\ln\frac1V = \ln V\), jadi PPL = V. Karena itu loss awal model berbobot acak (logit hampir sama) ≈ ln V: V = 4 → 1,386; V = 27 → 3,296; V = 87 → 4,466; V = 512 → 6,238; V = 50.257 → 10,825 nat. Ini cek kewarasan pertama saat training (M13): loss awal yang jauh di atas ln V menandakan inisialisasi salah.

**Contoh SLP3 (bab 3, draf 19 Agustus 2026).** Bahasa warna {red, blue, green}: model seragam memberi PPL 3 pada "red red red red blue"; model dengan P(red) = 0,8, P(green) = P(blue) = 0,1 memberi \(0{,}04096^{-1/5} = 1{,}89\). Model unigram/bigram/trigram yang dilatih 38 juta kata Wall Street Journal memberi PPL 962/170/109 pada data uji 1,5 juta kata.

**Satuan normalisasi.** Total informasi sama; pembaginya berbeda.
- bits per token = total bit / jumlah token; bits per character (BPC) = total bit / jumlah karakter; bits per byte (BPB) = total bit / jumlah byte UTF-8.
- Bahasa Mini usulan: 11,0074 bit per kalimat; rata-rata 7,1174 token terprediksi dan 31,76 karakter (termasuk satu karakter akhir baris). Jadi lantai = 1,5465 bit/token (PPL 2,921) **atau** 0,3466 bit/karakter (PPL per karakter 1,2715). Model sama, data sama, angka "perplexity" berbeda jauh.
- Karena itu **perplexity dua model hanya bisa dibandingkan bila tokenizer (vocab) dan data ujinya sama** (SLP3 menulis hal yang sama untuk vocabulary). Untuk membandingkan tokenizer berbeda, ubah ke BPC/BPB pada teks yang sama.

**Lantai perplexity = entropy rate sumber.** Untuk sumber dengan distribusi sebenarnya p, setiap model q memenuhi \(H(p,q) \ge H(p)\) (Gibbs), per token \(\ge\) entropy rate. Bahasa Mini memungkinkan menghitung lantai ini **eksak** dengan enumerasi seluruh bahasa (120.377 kalimat, ±1 detik di Python):
$$H(S) = -\sum_s p(s)\ln p(s) = 7{,}629720\text{ nat},\quad \mathbb{E}[|s|+1] = 7{,}117429,\quad \text{rate} = \frac{H(S)}{\mathbb{E}[|s|+1]} = 1{,}071977\text{ nat/token}.$$
PPL lantai = e^1,071977 = **2,9211**. Estimasi Monte Carlo (rata-rata surprisal) pada 20.000 kalimat seed 1: 1,072125 (selisih +0,014%); seed 2: 1,077454 (+0,51%).

**Miskonsepsi.** "Perplexity rendah berarti jawabannya benar." Perplexity hanya mengukur kecocokan dengan distribusi teks. Di Bahasa Mini, model yang selalu menulis "hewan budi adalah ayam ." (salah menurut tabel dunia) bisa saja ber-PPL rendah pada templat lain; fakta benar-salah diukur terpisah (M30, M40).

### 2.6 Logit, softmax, temperature, stabilitas (`s-softmax`)

**Intuisi.** Jaringan saraf mengeluarkan skor bebas (logit) satu per token. Softmax mengubahnya menjadi distribusi: eksponen membuat semua positif, normalisasi membuat jumlahnya 1.

**Definisi.**
$$\text{softmax}(z)_i = \frac{e^{z_i}}{\sum_j e^{z_j}},\qquad \text{softmax}_T(z)_i = \frac{e^{z_i/T}}{\sum_j e^{z_j/T}} .$$
- Invarian geser: softmax(z + c) = softmax(z) (dicek: [2; 1; 0,1] + 100 memberi hasil sama).
- Logit adalah log-peluang yang belum dinormalisasi: \(\log q_i = z_i - \log\sum_j e^{z_j}\).
- T → 0: semua massa ke argmax (greedy). T → ∞: seragam. Mengalikan logit dengan 2 sama dengan T = 0,5.
- Entropy naik monoton terhadap T (untuk logit yang tidak semua sama): dengan β = 1/T, \(dH/d\beta = -\beta\,\mathrm{Var}_{q}(z) \le 0\).

**Contoh tiga temperature** (logit [2,0; 1,0; 0,1]; NumPy dan `torch.softmax` identik):

| T | p | H (nat) | H (bit) | PPL |
|---|---|---|---|---|
| 0,5 | 0,863777; 0,116900; 0,019323 | 0,453668 | 0,654505 | 1,574 |
| 1 | 0,659001; 0,242433; 0,098566 | 0,846738 | 1,221585 | 2,332 |
| 2 | 0,501688; 0,304289; 0,194023 | 1,026244 | 1,480557 | 2,791 |
| 0,1 | 0,999955; 0,000045; ≈0 | 0,000499 | | 1,0005 |
| 10 | 0,366059; 0,331224; 0,302716 | 1,095598 | | 2,991 |

**Temperature tidak menambah pengetahuan.** T hanya membagi logit dengan satu skalar; peringkat token tidak berubah dan tidak ada informasi baru tentang dunia. T tinggi membuat token ekor lebih sering terpilih, yang *terlihat* "kreatif" padahal model hanya lebih acak. Di Bahasa Mini, menaikkan T tidak membuat model tahu hewan milik "rina" (yang memang tidak ada di tabel dunia).

**Argmax vs sampling.** Greedy memilih token berpeluang terbesar (deterministik). Sampling memilih token dengan peluang sesuai distribusi (`torch.multinomial`, `Categorical.sample`). Strategi lain (top-k, top-p, min-p, beam) milik M26.

**Stabilitas numerik dan log-sum-exp.**
$$\log\sum_j e^{z_j} = m + \log\sum_j e^{z_j - m},\qquad m = \max_j z_j .$$
Suku terbesar menjadi \(e^0 = 1\), jadi tidak ada overflow, dan jumlahnya ≥ 1 sehingga log tidak −∞.
- `exp` float32 meluap di atas ln(3,4028 × 10³⁸) = 88,7228; float64 di atas 709,7827. `torch.exp(torch.tensor(89.))` = inf.
- z = [1000; 1001; 1002]: naif → inf dan softmax naif → nan; stabil → 1002,4076059644; softmax = [0,090031; 0,244728; 0,665241] (sama dengan [0; 1; 2]).
- z = [−1000; −1001; −1002]: naif → −inf; stabil → −999,5923940356.
- z = [88; 89]: float32 naif → inf; float64 naif = stabil = 89,3132616875.
- `torch.log(torch.softmax([0, 120]))` float32 → [−inf, 0]; `torch.log_softmax` → [−120, 0]. Karena itu loss dihitung dari logit lewat `log_softmax`/`cross_entropy`, bukan `log(softmax)`.

### 2.7 Language model n-gram (`s-ngram`)

**Asumsi Markov.** Potong riwayat menjadi n−1 token terakhir:
$$P(w_t \mid w_{<t}) \approx P(w_t \mid w_{t-n+1:t-1}),\qquad \hat P_{\text{MLE}}(w \mid h) = \frac{C(h\,w)}{\sum_v C(h\,v)} .$$
Orde 1 (unigram) mengabaikan konteks; orde 2 (bigram) melihat satu token; dan seterusnya. Padding: n−1 `<s>` di depan, satu `</s>` di belakang.

**Membangkitkan teks** = sampling berulang dari \(\hat P(\cdot \mid h)\) sampai `</s>`. Shannon 1948 melakukannya dengan buku angka acak dan, untuk orde lebih tinggi, dengan "metode setara yang lebih sederhana" (membuka buku di halaman acak dan mencari kemunculan konteks berikutnya). Contoh orde karakter 0–5 dan kata 1–3 dari teks UU 28/2014 (MLE, seed 2026) di §7.4.

**N-gram ideal (F_n Bahasa Mini).** Karena distribusi Bahasa Mini diketahui, entropy bersyarat token berikutnya diberi n−1 token sebelumnya bisa dihitung **eksak** (data tak hingga, tanpa galat estimasi) — padanan F_N Shannon:

| n | F_n (nat/token) | bit/token | PPL | konteks mungkin di bahasa |
|---|---|---|---|---|
| 1 | 3,673534 | 5,2998 | 39,391 | 1 |
| 2 | 1,520405 | 2,1935 | 4,574 | 78 |
| 3 | 1,257896 | 1,8148 | 3,518 | 562 |
| 4 | 1,193386 | 1,7217 | 3,298 | 2.535 |
| 5 | 1,135238 | 1,6378 | 3,112 | 11.524 |
| 6 | 1,082153 | 1,5612 | 2,951 | 35.169 |
| 7+ | 1,071977 | 1,5465 | 2,921 | 82.185 (n = 7) |

F_n menurun monoton dan berhenti di entropy rate mulai n = 7: ketergantungan terpanjang Bahasa Mini usulan (T3, hewan di posisi 1 menentukan suara di posisi 7) butuh konteks 6 token.

**Miskonsepsi.** "Orde lebih tinggi selalu lebih baik." Benar untuk n-gram *ideal*; salah untuk n-gram *terestimasi dari data terbatas* (§2.8, §2.9).

### 2.8 Smoothing (`s-smoothing`)

**Masalah hitungan nol.** MLE memberi peluang 0 untuk n-gram yang tidak terlihat, sehingga satu token uji berpeluang 0 membuat PPL = ∞. Bahasa Mini (latih 20.000 kalimat, uji 2.000 kalimat seed berbeda): proporsi token uji berpeluang MLE 0 = 0% (orde 1–2), 0,11% (orde 3), 1,72% (orde 4), 4,17% (orde 5).

**Laplace / add-k.**
$$P_{\text{add-}k}(w \mid h) = \frac{C(hw) + k}{\sum_v C(hv) + kV}.$$
k = 1 adalah Laplace. Kelemahannya: untuk konteks jarang, terlalu banyak massa dipindah ke V kejadian yang tak terlihat. PPL uji Bahasa Mini add-1 naik di orde tinggi: 4,77 (orde 2) → 4,38 → 5,34 → 6,67 (orde 5); add-0,01 jauh lebih baik (3,77 di orde 5) tetapi tetap kalah dari KN.

**Interpolasi dan backoff.** Interpolasi mencampur semua orde: \(\hat P = \lambda_3 P_3 + \lambda_2 P_2 + \lambda_1 P_1\), \(\sum\lambda = 1\), λ dipilih pada data held-out. Backoff memakai orde tinggi bila hitungannya ada dan "turun" ke orde lebih rendah bila tidak (Katz memakai diskon agar tetap ternormalisasi).

**Absolute discounting.** Church & Gale (1991), dikutip SLP3 Lampiran C: bigram yang muncul c kali di 22 juta kata AP newswire rata-rata muncul kira-kira c − 0,75 kali di 22 juta kata berikutnya untuk c = 2…9 (contoh: 4 → 3,23). Maka kurangi setiap hitungan dengan d ≈ 0,75 dan bagikan massa itu ke orde lebih rendah.

**Kneser–Ney terinterpolasi (bigram; SLP3 Lampiran C, draf 19 Agustus 2026, persamaan C.6–C.8).**
$$P_{KN}(w_i \mid w_{i-1}) = \frac{\max(C(w_{i-1}w_i) - d,\,0)}{\sum_v C(w_{i-1}v)} + \lambda(w_{i-1})\,P_{\text{cont}}(w_i)$$
$$\lambda(w_{i-1}) = \frac{d}{\sum_v C(w_{i-1}v)}\,\big|\{w : C(w_{i-1}w) > 0\}\big|,\qquad P_{\text{cont}}(w) = \frac{|\{v : C(vw) > 0\}|}{|\{(u',w') : C(u'w') > 0\}|}.$$
Intuisi continuation probability: "seberapa mungkin w muncul sebagai lanjutan *baru*?" Hitung berapa banyak konteks berbeda yang pernah diikuti w, bukan berapa kali w muncul. Contoh SLP3: "Kong" sering, tetapi hampir selalu setelah "Hong", jadi P_cont-nya kecil.

Bentuk rekursif umum (C.9–C.11): orde tertinggi memakai hitungan biasa, orde lebih rendah memakai *continuation count*, dan unigram diinterpolasi dengan seragam: \(P_{KN}(w) = \frac{\max(c_{KN}(w)-d,0)}{\sum_{w'} c_{KN}(w')} + \lambda(\epsilon)\frac{1}{V}\). *Modified* KN (Chen & Goodman 1998) memakai tiga diskon \(d_1, d_2, d_{3+}\) untuk hitungan 1, 2, dan ≥ 3.

**Contoh korpus mini dihitung tangan** (d = 0,75). Lima kalimat:
1. `<s> budi makan sate ayam </s>`
2. `<s> sari makan sate ayam </s>`
3. `<s> dewi makan sate ayam </s>`
4. `<s> budi melihat kucing </s>`
5. `<s> kucing tidur </s>`

Hitungan: N = 22 token terprediksi; C(ayam) = 3, C(kucing) = 2. Tipe bigram = 15. Konteks kiri berbeda: N₁₊(• ayam) = 1 (hanya "sate"), N₁₊(• kucing) = 2 ("melihat", `<s>`), N₁₊(• makan) = 3, N₁₊(• `</s>`) = 3, kata lain 1. Jadi P_cont(ayam) = 1/15 = 0,0667, P_cont(kucing) = 2/15 = 0,1333, padahal frekuensi ayam lebih besar.

Konteks "melihat" muncul sekali (diikuti kucing), jadi \(\sum_v C(\text{melihat}\,v) = 1\), satu tipe lanjutan, λ(melihat) = 0,75 × 1/1 = 0,75.
- P_KN(kucing | melihat) = (1 − 0,75)/1 + 0,75 × 2/15 = 0,25 + 0,10 = **0,35**
- P_KN(ayam | melihat) = 0 + 0,75 × 1/15 = **0,05**
- P_KN(makan | melihat) = P_KN(`</s>` | melihat) = 0,75 × 3/15 = **0,15**
- kata lain (budi, dewi, sari, sate, tidur, melihat): 0,75 × 1/15 = 0,05. Jumlah = 1.

| w | MLE | add-1 (V = 10) | absolute discount + unigram MLE | KN |
|---|---|---|---|---|
| kucing | 1 | 0,1818 | 0,3182 | 0,35 |
| ayam | 0 | 0,0909 | 0,1023 | 0,05 |
| makan | 0 | 0,0909 | 0,1023 | 0,15 |
| `</s>` | 0 | 0,0909 | 0,1705 | 0,15 |
| budi | 0 | 0,0909 | 0,0682 | 0,05 |

Absolute discounting dengan unigram biasa menaruh ayam (0,102) di atas kata seperti budi; KN menurunkannya ke 0,05 karena ayam hanya pernah muncul setelah "sate". Itu aha-nya.

**Dicek dengan implementasi acuan** NLTK 3.10.4 `KneserNeyInterpolated(order=2, discount=0.75)`: P(kucing|melihat) = 0,35; P(ayam|melihat) = 0,05; P(makan|melihat) = P(`</s>`|melihat) = 0,15. Trigram dengan everygram identik juga cocok sampai 6 desimal: P(ayam | makan sate) = 0,825; P(kucing | budi melihat) = 0,5125; P(tidur | `<s>` kucing) = 0,38125; P(`</s>` | melihat kucing) = 0,45625.

**Perbedaan konvensi** (dari kode sumber NLTK 3.10.4 yang diintrospeksi):
1. Default `discount=0.1`, bukan 0,75.
2. Dasar rekursi `unigram_score` = continuation probability murni (tanpa interpolasi seragam 1/V seperti SLP3 C.11). Keduanya identik bila V = jumlah tipe yang pernah muncul sebagai lanjutan; berbeda bila vocabulary memuat kata yang tak pernah terlihat atau `<UNK>` (P NLTK = 0 → log −∞).
3. `padded_everygram_pipeline(n, …)` menambah n−1 `<s>` **dan** n−1 `</s>`. Untuk orde 3 muncul trigram ("kucing", `</s>`, `</s>`), sehingga P(`</s>` | melihat kucing) menjadi 0,476103, bukan 0,45625.
4. `len(lm.vocab)` menghitung `<s>`, `</s>`, dan `<UNK>` (12 pada korpus mini, padahal hanya 10 token yang diprediksi).
5. Konteks yang belum pernah terlihat langsung turun orde (α = 0, γ = 1).

### 2.9 Batas n-gram (`s-batas-ngram`)

**Hukum Zipf.** Frekuensi kata ke-r kira-kira sebanding \(r^{-s}\) dengan s ≈ 1 (Zipf 1949; Shannon 1951 hlm. 53 memakai \(p_n = 0{,}1/n\)). Pada plot log–log, garis lurus dengan kemiringan ≈ −s.

**Pengukuran pada UU 28/2014** (batang tubuh + penjelasan; token = kata huruf kecil, regex `[a-z]+(-[a-z]+)*`):
- N = 14.327 token, V = 1.547 tipe.
- Kemiringan fit kuadrat terkecil log₁₀ f vs log₁₀ r: −1,213 (semua peringkat); −1,169 (peringkat 1–1.000); −1,227 (peringkat 10–1.000).
- Cakupan: 100 kata teratas = 61,9% token; 1.000 teratas = 96,2%.
- Hapax legomena (muncul sekali): 633 tipe = 40,9% tipe, tetapi hanya 4,4% token.
- Teratas: hak 505, yang 487, atau 479, dan 443, pasal 348, dalam 252, ayat 249, dengan 237, ciptaan 229, dimaksud 227. Genre hukum terlihat jelas ("pasal", "ayat", "dimaksud"; frasa "cukup jelas" 189 kali di bagian penjelasan).
- Pembanding: Bahasa Mini 20.000 kalimat hanya punya 77 tipe dan kemiringan −0,76. **Bahasa Mini bukan bahasa Zipfian**; pakai teks nyata untuk lab Zipf.

**Ledakan konteks \(V^{n-1}\) vs yang muncul.**

| korpus | n | konteks mungkin \(V^{n-1}\) | konteks unik muncul | n-gram unik |
|---|---|---|---|---|
| UU kata (V = 1.547) | 2 | 1.547 | 1.547 | 6.404 |
| | 3 | 2.393.209 | 6.404 | 9.218 |
| | 4 | 3.702.294.323 | 9.218 | 10.738 |
| | 5 | 5.727.449.317.681 | 10.738 | 11.702 |
| UU karakter (V = 27) | 3 | 729 | 373 | 2.311 |
| | 5 | 531.441 | 6.681 | 12.440 |
| | 6 | 14.348.907 | 12.440 | 18.893 |
| Bahasa Mini kata (V = 88 termasuk `<s>`) | 3 | 7.744 | 562 | 2.520 |
| | 4 | 681.472 | 2.471 | 7.503 |
| | 5 | 59.969.536 | 7.210 | 12.675 |

Di UU, hampir setiap 4-gram adalah kejadian unik (10.738 tipe dari ±14 ribu posisi). Bengio dkk. (2003, JMLR 3:1137–1155) merumuskan kutukan dimensi: memodelkan 10 kata berturutan dengan vocabulary 100.000 memerlukan hingga \(100000^{10} - 1 = 10^{50} - 1\) parameter bebas.

**Tiga batas n-gram.**
1. **Sparsity**: sebagian besar kata jarang (Zipf), sehingga hitungan n-gram hampir selalu kekurangan data. Bahasa Mini 5-gram: PPL latih 3,04 vs uji 3,25 (menghafal).
2. **Tidak ada generalisasi antar kata**: hitungan "kucing yang makan …" tidak membantu "anjing yang makan …". Kata adalah simbol atomik tanpa kemiripan. Embedding (M07) memberi kata vektor sehingga kata mirip berbagi statistik.
3. **Konteks pendek**: KL(kebenaran‖KN orde 4) untuk "`<s>` kucing yang makan nasi itu ___" = 2,29 bit (benar: "mengeong" peluang 1; KN-4 memberi 0,20) dan untuk "`<s>` tiga tambah empat sama dengan ___" = 3,60 bit. Neural LM (M08) dan attention (M09–M10) memperpanjang konteks tanpa tabel eksponensial.

**Jembatan.** M07 menjawab batas 2 (kata sebagai vektor), M08 menjawab batas 1 dan 3 (fungsi kontinu atas konteks, Bengio 2003). Besaran yang dioptimalkan tetap sama: cross-entropy dari modul ini.

## 3. Detail arsitektur & layer

Modul ini tidak punya arsitektur neural. Padanannya: (A) struktur data model n-gram dan Kneser–Ney, (B) spesifikasi lengkap Bahasa Mini v1 usulan yang dipakai semua angka acuan, (C) alur hitung eksak.

### 3A. Struktur data model n-gram

| komponen | isi | kunci → nilai | ukuran (Bahasa Mini, latih 20.000 kalimat) |
|---|---|---|---|
| `c[k]` | hitungan k-gram, k = 1..n (k-gram berakhiran `<s>` dibuang) | tuple token → int | orde 1: 78 tipe; orde 3: 2.520; orde 5: 12.675 |
| `tot[k]`, `typ[k]` | total hitungan dan jumlah tipe lanjutan per konteks | konteks → int | konteks orde 5: 7.210 |
| `cc[k]` (KN, k < n) | continuation count N₁₊(• g) | tuple → int | — |
| `ctot[k]`, `ctyp[k]` | total dan tipe continuation per konteks | konteks → int | — |
| `vocab`, `V` | token yang bisa diprediksi (tanpa `<s>`) | — | 87 bila memakai kosakata penuh Bahasa Mini; 78 bila hanya tipe yang terlihat |

Parameter: n (orde), metode (`mle`, `addk` dengan k, `kn` dengan d = 0,75), padding n−1 `<s>` + satu `</s>`. Jumlah parameter n-gram = jumlah entri tabel yang tidak nol (12.675 untuk 5-gram Bahasa Mini), bukan \(V^n\).

### 3B. Bahasa Mini v1 — spesifikasi lengkap usulan R03

FOUNDATION-SPEC §4 menetapkan leksikon, batasan makna, enam templat dan bobotnya, FN, dan dunia "dari seed". Hal berikut **tidak ditetapkan** dan diusulkan riset ini (versi `v1-usulan-R03`). Implementasi acuan Python ada di `.work/scratch/riset-M03/bm/bahasa_mini_ref.py` (bukan berkas proyek; orchestrator bebas menyalin ke `project/llm_mini/bahasa_mini.py` di Fase 0B).

**Token.** 84 kata + `.` + `?` + `<s>` + `</s>` = **88 token** ("sekitar 90" di spesifikasi). Urutan vocab: `<s>`, `</s>`, `.`, `?`, lalu kata menurut urutan kelas di tabel leksikon (NAMA termasuk rina, joko; "ikan" hanya sekali). Sembilan token tidak pernah muncul di korpus T1–T6: `?`, dan, sangat, tidak, lalu, karena, siapa, apa, mana (disiapkan untuk bentuk tanya–jawab M22+).

**Parameter yang diusulkan.**

| bagian | usulan |
|---|---|
| NAMA untuk T1, T2, T4 | 8 nama (6 nama dunia + rina, joko); nama tidak diberi sifat/"itu" |
| FN benda/hewan/makanan | kata benda, lalu SIFAT dengan peluang 0,3 (seragam atas 7), lalu "itu" dengan peluang 0,2; keduanya independen (FN ∈ {N, N S, N itu, N S itu} = 0,56 / 0,24 / 0,14 / 0,06) |
| Pilihan dari gabungan kelas | seragam atas daftar gabungan (multiset); "ikan" di HEWAN + MAKANAN mendapat bobot dua kali |
| T1 | kata kerja seragam atas 6; subjek: NAMA untuk makan/membaca/membeli/membuka/melihat, NAMA ∪ HEWAN (14 entri, HEWAN ber-FN) untuk mengejar; objek: makan → MAKANAN, membaca → buku, membuka → pintu, mengejar → HEWAN + bola, membeli → BENDA + MAKANAN, melihat → HEWAN + BENDA + MAKANAN (19 entri); "di TEMPAT" dengan peluang 0,3 |
| T2 | subjek NAMA ∪ HEWAN (14 entri); kata kerja seragam atas 4; pergi → "ke TEMPAT" (1,0); tidur, duduk → "di TEMPAT" 0,6 / tanpa 0,4; lari → di 0,3 / ke 0,3 / tanpa 0,4 |
| T3 | HEWAN bersuara saja (kucing, anjing, ayam, burung, kambing; "ikan" tidak punya suara); kata kerja seragam atas {makan, mengejar, melihat}; objek ber-FN **tanpa** "itu" opsional (templat sudah memuat "itu", agar tidak muncul "itu itu") |
| T4 | NAMA (8) dan BENDA (8) seragam; kerja-yang-cocok: buku → {membaca, melihat}, pintu → {membuka, melihat}, bola → {mengejar, melihat}, lainnya → {melihat}; benda tanpa sifat |
| T5 | tiga bentuk seragam (1/3); NAMA seragam atas 6 nama dunia |
| T6 | pasangan (a, b) seragam atas 55 pasangan dengan a + b ≤ 9 |
| Dunia | `WORLD_SEED = 1948`; untuk tiap nama dunia berurutan: hewan = HEWAN[rng.int(0,5)], warna = WARNA[rng.int(0,2)], tempat = TEMPAT[rng.int(0,5)] |
| RNG | mulberry32 (replika `vai_rng.py` AI Image); **setiap pilihan memakai tepat satu `rng.uniform()`**: seragam = `opts[floor(u·n)]`, berbobot = kumulatif, Bernoulli = `u < p` |
| Urutan pengambilan | templat → (T1: kata kerja → subjek → objek → lokasi) (T2: subjek → kata kerja → preposisi → tempat) (T3: hewan → kata kerja → objek) (T4: nama → benda → kerja) (T5: bentuk → nama) (T6: pasangan) |

**Tabel dunia (seed 1948).**

| nama | hewan | warna | tempat |
|---|---|---|---|
| budi | anjing | putih | sawah |
| sari | kambing | merah | sawah |
| made | anjing | merah | sekolah |
| ucok | ayam | hitam | dapur |
| dewi | kucing | merah | dapur |
| agus | ayam | hitam | sawah |

rina dan joko tidak punya baris (untuk lab halusinasi M30). Tidak ada nama yang memelihara burung atau ikan.

**Angka acuan (semua `[dijalankan]`, 2026-12-24).**

| besaran | nilai |
|---|---|
| kalimat berbeda \(|L|\) | 120.377 (total peluang 1,000000000000; massa templat persis 0,28/0,17/0,15/0,15/0,15/0,10) |
| panjang kalimat | 3–10 kata (+ `</s>`) |
| H(S) per kalimat | 7,629720 nat = 11,007359 bit (setara ±2.058 kalimat seragam) |
| E[token terprediksi per kalimat] | 7,117429 |
| entropy rate | 1,071977 nat/token = 1,546536 bit/token |
| PPL lantai | 2,921149 |
| per karakter | 31,760855 karakter/kalimat; 0,346570 bit/karakter; PPL karakter 1,2715 |
| korpus(20000, seed 1) | 142.615 token terprediksi; 4.673 kalimat unik menutup 85,8% massa bahasa |
| korpus(2000, seed 2) | 14.229 token; 85,35% kalimatnya persis ada di korpus latih |
| MC entropy rate | latih 1,072125; uji 2.000 seed 2: 1,074170; uji 20.000 seed 2: 1,077454 nat |

**N-gram terestimasi (latih corpus(20000, 1), uji corpus(2000, 2)), PPL per token:**

| orde | KN d=0,75 | add-1 | add-0,1 | add-0,01 | token uji MLE = 0 | PPL latih KN | F_n ideal |
|---|---|---|---|---|---|---|---|
| 1 | 39,297 | 39,298 | 39,296 | 39,296 | 0% | 39,648 | 39,391 |
| 2 | 4,583 | 4,768 | 4,594 | 4,576 | 0% | 4,584 | 4,574 |
| 3 | 3,572 | 4,377 | 3,674 | 3,588 | 0,11% | 3,526 | 3,518 |
| 4 | 3,396 | 5,343 | 3,804 | 3,603 | 1,72% | 3,256 | 3,298 |
| 5 | 3,245 | 6,668 | 4,199 | 3,767 | 4,17% | 3,044 | 3,112 |
| lantai | — | — | — | — | — | — | 2,921 |

V untuk add-k = 87 (kosakata penuh tanpa `<s>`). PPL latih KN diukur pada 2.000 kalimat pertama korpus latih. Di orde 4–5, PPL latih **di bawah** F_n ideal: tanda menghafal.

**Sampel MLE 1.000 kalimat per orde (seed 7):** kalimat valid (peluang > 0 menurut tata bahasa) / salinan persis korpus latih: orde 1 0%/0%; orde 2 31,8%/25,3%; orde 3 48,9%/42,1%; orde 4 63,4%/58,5%; orde 5 78,5%/77,5%. Contoh orde 2: "budi membeli kunci itu berkokok ." (lokal benar, global salah); orde 4: "burung yang melihat anjing itu mengembik ." (T3 dengan suara salah: konteks 3 token tidak melihat "burung").

### 3C. Alur hitung eksak (untuk `TXT.mini` dan `bahasa_mini.py`)

1. **Program generatif tunggal** dipakai bersama oleh sampler dan enumerator: tiap templat adalah fungsi yang memanggil `ch.choice(opts, ws)` / `ch.bern(p)`.
2. **Enumerasi** (offline, Python ±1 detik): telusuri semua barisan pilihan secara depth-first (ulang program dengan prefiks pilihan tetap, dorong alternatif tiap titik pilihan baru), jumlahkan peluang kalimat identik (derivasi ganda karena "ikan").
3. **Massa prefiks** `pref[prefix]` = jumlah peluang kalimat yang diawali prefix (termasuk `<s>`); `nextDist(prefix)[w] = pref[prefix+w] / pref[prefix]`. Ini setara dengan algoritme forward yang disebut FOUNDATION-SPEC (himpunan keadaan aktif), tetapi lebih sederhana untuk bahasa terbatas.
4. **Entropy rate eksak** = \(-\sum_s p\ln p / \sum_s p(|s|+1)\). Rekomendasi: kirim nilai eksak praterhitung bersama versi, dan tampilkan estimasi MC 20.000 kalimat hanya sebagai ilustrasi konvergensi.
5. **F_n ideal**: untuk tiap kalimat dan posisi, akumulasi massa \(m(h,w)\) dengan h = n−1 token sebelumnya (padding `<s>`), lalu \(F_n = -\sum m(h,w)\ln\frac{m(h,w)}{m(h)} / \mathbb{E}[|s|+1]\).
6. **Ukuran untuk browser**: 120.377 kalimat terlalu besar untuk dikirim sebagai daftar, tetapi `nextDist` bisa dihitung dengan algoritme forward atas keadaan (templat, posisi, variabel terikat) seperti spesifikasi. Uji paritas JS ↔ Python memakai vektor §7.5.

## 4. Kode terverifikasi & referensi fungsi

Versi terpasang (diintrospeksi 2026-12-24 di `.work/venv`): **torch 2.16.0+cpu**, numpy 2.5.5, nltk 3.10.4, Python 3.12.10. Signature diambil dengan `inspect.signature`; untuk fungsi bawaan C (tanpa signature Python) dari baris pertama docstring.

### 4.1 Kode acuan `entropy_tools.py` — `[dijalankan]`

Berkas lengkap (dijalankan: keluaran `entropy_tools: semua assert lolos`) di `.work/scratch/riset-M03/code/entropy_tools.py`. Inti:

```python
import math

def entropy(p, base=2.0):
    return -sum(x * math.log(x, base) for x in p if x > 0)        # 0 log 0 = 0

def cross_entropy(p, q, base=2.0):
    h = 0.0
    for pi, qi in zip(p, q):
        if pi == 0: continue
        if qi == 0: return math.inf                                # model memberi 0 pada kejadian nyata
        h -= pi * math.log(qi, base)
    return h

def kl(p, q, base=2.0):
    return cross_entropy(p, q, base) - entropy(p, base)            # H(p,q) = H(p) + KL(p||q)

def softmax(logits, T=1.0):
    z = [x / T for x in logits]; m = max(z)                        # kurangi maksimum
    e = [math.exp(x - m) for x in z]; s = sum(e)
    return [x / s for x in e]

def logsumexp(z):
    m = max(z)
    return -math.inf if m == -math.inf else m + math.log(sum(math.exp(x - m) for x in z))

p, q = [0.5, 0.25, 0.125, 0.125], [0.7, 0.1, 0.1, 0.1]
assert abs(entropy(p) - 1.75) < 1e-12
assert abs(kl(p, q) - 0.168251) < 1e-6 and abs(kl(q, p) - 0.143220) < 1e-6
assert abs(logsumexp([1000, 1001, 1002]) - 1002.4076059644) < 1e-9
for T, H in [(0.5, 0.453668), (1.0, 0.846738), (2.0, 1.026244)]:
    assert abs(entropy(softmax([2.0, 1.0, 0.1], T), math.e) - H) < 1e-6
```

### 4.2 Kode acuan `ngram_lm.py` — `[dijalankan]`

Berkas lengkap (±130 baris, semua assert lolos) di `.work/scratch/riset-M03/code/ngram_lm.py`: kelas `NGramLM(n, smoothing="kn"|"addk"|"mle", k=1.0, d=0.75)` dengan `fit(sents, vocab=None)`, `prob(w, ctx)`, `perplexity(sents)`, `sample(rng)`, `stats()`. Inti KN:

```python
def _kn(self, w, ctx, top):
    k = len(ctx) + 1
    if top:   c, tot, typ = self.c[k][ctx + (w,)], self.tot[k][ctx], self.typ[k][ctx]      # hitungan biasa
    else:     c, tot, typ = self.cc[k][ctx + (w,)], self.ctot[k][ctx], self.ctyp[k][ctx]   # continuation count
    if k == 1:                                         # SLP3 App. C (C.11): interpolasi dengan seragam 1/V
        return max(c - self.d, 0) / tot + self.d * typ / tot / self.V
    if tot == 0:                                       # konteks belum pernah terlihat: turun orde
        return self._kn(w, ctx[1:], top=False)
    lam = self.d * typ / tot                           # massa yang didiskon
    return max(c - self.d, 0) / tot + lam * self._kn(w, ctx[1:], top=False)
```

Keluaran nyata demo korpus mini:
```text
PPL uji  MLE: inf  add-1: 5.3924  KN: 3.7199
statistik: {'orde': 3, 'konteks_unik': 13, 'ngram_unik': 17, 'konteks_mungkin': 121}
sampel bigram KN: ['sari makan sate ayam', 'budi melihat kucing kucing makan sate ayam', 'makan sate ayam makan sate ayam makan sate ayam makan sate ayam']
ngram_lm: semua assert lolos
```
Sampel kedua dan ketiga memperlihatkan efek smoothing: transisi yang tak pernah terlihat ("kucing kucing") dan loop ("ayam makan") mendapat massa kecil dari continuation probability.

### 4.3 Vektor PyTorch — `[dijalankan]` (torch 2.16.0+cpu)

```python
import torch, torch.nn.functional as F
logits = torch.tensor([[2.0, 1.0, 0.1], [0.5, 2.5, 0.3], [1.2, 0.2, 3.0]])
target = torch.tensor([0, 1, 2])
F.cross_entropy(logits, target, reduction='none')   # [0.41703, 0.22005, 0.20385]
F.cross_entropy(logits, target)                     # 0.280308  (mean)
F.cross_entropy(logits, target, reduction='sum')    # 0.840925
F.nll_loss(torch.log_softmax(logits, -1), target)   # 0.280308  (identik)
F.cross_entropy(logits, torch.tensor([0, -100, 2])) # 0.310438  (baris 2 diabaikan, rata-rata 2 baris)
F.cross_entropy(logits, target, label_smoothing=0.1)          # 0.410308
F.cross_entropy(torch.softmax(logits, -1), target)  # 0.722870  <- JEBAKAN: input probabilitas, tanpa error
z = torch.tensor([2.0, 1.0, 0.1], requires_grad=True)
F.cross_entropy(z.unsqueeze(0), torch.tensor([0])).backward()
z.grad                                              # [-0.340999, 0.242433, 0.098566] = softmax(z) - onehot
torch.logsumexp(torch.tensor([1000., 1001., 1002.]), 0)       # 1002.4076
torch.log(torch.softmax(torch.tensor([0., 120.]), -1))        # [-inf, 0.]
torch.log_softmax(torch.tensor([0., 120.]), -1)               # [-120., 0.]
```
Label smoothing dicek manual: \((1-\varepsilon)\,\text{NLL} + \varepsilon\cdot\text{mean}_k(-\log q_k)\) = 0,41030845 (sama). Bentuk `(B, C, T)` dengan target `(B, T)` diterima dan sama dengan versi `view(B*T, C)` (1,896113 keduanya).

### 4.4 Kartu fungsi

**`torch.softmax`** — `softmax(input, dim, *, dtype=None) -> Tensor` (docstring torch 2.16.0: "Alias for torch.nn.functional.softmax"). Dok: https://docs.pytorch.org/docs/stable/generated/torch.softmax.html [dicek: HTTP 200].

| parameter | tipe | default | arti |
|---|---|---|---|
| input | Tensor | — | logit |
| dim | int | **wajib** | sumbu yang dinormalisasi (biasanya −1, sumbu vocab) |
| dtype | torch.dtype | None | cast input sebelum dihitung (berguna untuk float16 → float32) |

Return: tensor shape sama, nilai di [0, 1], jumlah 1 sepanjang `dim`. Jebakan: `torch.softmax(x)` tanpa `dim` → `TypeError: softmax() missing 1 required positional arguments: "dim"`; versi `F.softmax(x)` tanpa `dim` hanya memberi peringatan "Implicit dimension choice for softmax has been deprecated" (signature F: `(input, dim=None, _stacklevel=3, dtype=None)`). Jangan `log(softmax(x))` untuk loss.

**`torch.log_softmax`** — fungsi bawaan C tanpa docstring sendiri di 2.16.0 (`__doc__` = None; halaman `generated/torch.log_softmax.html` → HTTP 404). Perilaku sama dengan `torch.nn.functional.log_softmax(input, dim=None, _stacklevel=3, dtype=None)`; dicek: `torch.log_softmax(x, 0, dtype=torch.float64)` bekerja. Dok yang benar: https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.log_softmax.html [dicek: HTTP 200].

| parameter | tipe | default | arti |
|---|---|---|---|
| input | Tensor | — | logit |
| dim | int | **wajib** (`torch.log_softmax(x)` → `TypeError: log_softmax() missing 1 required positional arguments: "dim"`) | sumbu vocab |
| dtype | torch.dtype | None | cast sebelum dihitung |

Return: \(z_i - \text{logsumexp}(z)\), shape sama, nilai ≤ 0. Jebakan: hasilnya log-peluang, jadi `exp` dulu sebelum dijadikan bobot sampling.

**`torch.logsumexp`** — `logsumexp(input, dim, keepdim=False, *, out=None)`; docstring: "The computation is numerically stabilized." Dok: https://docs.pytorch.org/docs/stable/generated/torch.logsumexp.html [dicek: HTTP 200].

| parameter | tipe | default | arti |
|---|---|---|---|
| input | Tensor | — | nilai (logit, log-prob) |
| dim | int atau tuple | wajib | sumbu yang dijumlah |
| keepdim | bool | False | pertahankan sumbu berukuran 1 (berguna untuk broadcasting `z - lse`) |
| out | Tensor | None | tensor keluaran |

Return: shape tanpa `dim` (kecuali `keepdim=True`). Vektor uji: [1000, 1001, 1002] → 1002,4076 (float32 1002,407593); [−1000, −1001, −1002] → −999,5924; [3, 3, 3, 3] → 3 + ln 4 = 4,3863.

**`torch.nn.functional.cross_entropy`** — signature 2.16.0:
`(input, target, weight=None, size_average=None, ignore_index=-100, reduce=None, reduction='mean', label_smoothing=0.0) -> Tensor`. Dok: https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.cross_entropy.html [dicek: HTTP 200].

| parameter | tipe | default | arti |
|---|---|---|---|
| input | Tensor `(N, C)` atau `(N, C, d1, …)` | — | **logit** (tidak dinormalisasi); log_softmax dihitung di dalam |
| target | LongTensor `(N)` / `(N, d1, …)` berisi indeks kelas, atau Tensor probabilitas shape sama dengan input | — | token benar |
| weight | Tensor `(C)` | None | bobot per kelas |
| size_average, reduce | bool | None | argumen usang; pakai `reduction` |
| ignore_index | int | −100 | target bernilai ini tidak dihitung dan tidak ikut pembagi rata-rata (untuk padding) |
| reduction | str | `'mean'` | `'none'` (per elemen), `'mean'`, `'sum'` |
| label_smoothing | float | 0.0 | campur target dengan seragam: \((1-\varepsilon)\)·one-hot + \(\varepsilon/C\) |

Return: skalar (mean/sum) atau shape target (`'none'`). Jebakan: (1) memberi probabilitas sebagai input tidak error, tetapi salah (0,723 vs 0,280); (2) untuk LM, logit `(B, T, V)` harus di-`view(B*T, V)` atau di-permute ke `(B, V, T)`; (3) dengan label smoothing, loss minimum tidak lagi 0; (4) hasil dalam nat; bagi ln 2 untuk bit.

**`torch.multinomial`** — `multinomial(input, num_samples, replacement=False, *, generator=None, out=None) -> LongTensor`. Dok: https://docs.pytorch.org/docs/stable/generated/torch.multinomial.html [dicek: HTTP 200].

| parameter | tipe | default | arti |
|---|---|---|---|
| input | Tensor 1D `(V)` atau 2D `(B, V)` | — | bobot tak negatif, berhingga, jumlah > 0 (tidak harus berjumlah 1) |
| num_samples | int | — | jumlah sampel per baris |
| replacement | bool | **False** | dengan/tanpa pengembalian |
| generator | torch.Generator | None | RNG ber-seed untuk reprodusibilitas |
| out | Tensor | None | keluaran |

Return: indeks LongTensor `(num_samples)` atau `(B, num_samples)`. Vektor uji `[dijalankan]`: 10.000 sampel dari [0,5; 0,25; 0,125; 0,125] dengan `replacement=True, generator=torch.Generator().manual_seed(42)` → frekuensi [0,4961; 0,25; 0,1267; 0,1272]. Jebakan: default **tanpa** pengembalian; dokumen meminta `num_samples` tidak melebihi jumlah elemen tak nol, tetapi di 2.16.0 CPU `torch.multinomial(torch.tensor([1., 1., 0.]), 3)` **tidak error** dan mengembalikan ketiga indeks dalam urutan acak (mis. [1, 0, 2] atau [0, 1, 2]; indeks berbobot 0 ikut terpilih). Untuk generasi token selalu `num_samples=1`.

**`torch.distributions.Categorical`** — `__init__(self, probs=None, logits=None, validate_args=None)`. Dok: https://docs.pytorch.org/docs/stable/distributions.html [dicek: HTTP 200].

| parameter | tipe | default | arti |
|---|---|---|---|
| probs | Tensor `(…, V)` | None | bobot tak negatif; **dinormalisasi otomatis** ([2, 1, 1] → [0,5; 0,25; 0,25]) |
| logits | Tensor `(…, V)` | None | log-bobot; disimpan ternormalisasi (logits [2; 1; 0,1] → [−0,4170; −1,4170; −2,3170]) |
| validate_args | bool | None (validasi default aktif) | probs negatif → `ValueError ... constraint Simplex()` |

Tepat satu dari `probs`/`logits` diisi. Metode: `sample(sample_shape)`, `log_prob(value)`, `entropy()` (nat), `perplexity()` (= `torch.exp(self.entropy())`, ada di 2.16.0), `enumerate_support()`. Vektor uji: probs [0,5; 0,25; 0,125; 0,125] → entropy 1,213008 nat = 1,75 bit, perplexity 3,363586, log_prob(0) = −0,693147. Jebakan: normalisasi diam-diam bisa menutupi bug (vektor yang seharusnya sudah berjumlah 1).

**`collections.Counter`** — `Counter(iterable=None, /, **kwds)`; `most_common(n=None)`, `update(iterable=None, /, **kwds)`, `total()` (Python ≥ 3.10). Dok: https://docs.python.org/3/library/collections.html [dicek: HTTP 200].

| metode | arti | contoh `[dijalankan]` |
|---|---|---|
| `Counter(tokens)` | hitung kemunculan | 12 token "<s> budi makan nasi . </s> <s> sari makan roti . </s>" → `total()` = 12 |
| `Counter(zip(t, t[1:]))` | hitung bigram | dari "makan": {('makan','nasi'): 1, ('makan','roti'): 1} |
| `most_common(k)` | k teratas (urutan stabil untuk seri) | [('<s>', 2), ('makan', 2), ('.', 2)] |
| `c[key]` untuk kunci tak ada | **0**, tanpa KeyError dan tanpa menambah kunci | `c['ikan']` = 0, `'ikan' in c` = False |
| `+c` | buang hitungan ≤ 0 | Counter({'a': 2, 'b': -1}) → Counter({'a': 2}) |

Jebakan: `update` menambah (bukan mengganti); `len(c)` = jumlah tipe, bukan token (pakai `total()`).

## 5. Angka penting & praktik industri

**Angka sejarah dan buku teks (bersumber).**

| angka | nilai | sumber (dicek 2026-12-24) |
|---|---|---|
| Aproksimasi Shannon 1948 | 6 contoh (huruf orde 0–3, kata orde 1–2), alfabet 27 simbol | BSTJ 27, hlm. 388 (scan archive.org bstj27-3-379) |
| Redundansi Inggris, struktur ±8 huruf | ±50% | Shannon 1948, BSTJ 27 hlm. 399 |
| F₀ … F₃, F_word (26 huruf) | 4,70; 4,14; 3,56; 3,3; 2,62 bit/huruf | Shannon 1951, BSTJ 30 hlm. 51–54 |
| F₀ … F₃, F_word (27 simbol) | 4,76; 4,03; 3,32; 3,1; 2,14 bit/huruf | Shannon 1951 hlm. 54 |
| Entropy kata (Zipf \(p_n = 0{,}1/n\), peringkat ≤ 8.727) | 11,82 bit/kata; 4,5 huruf/kata | Shannon 1951 hlm. 53 |
| Batas eksperimen tebak (27 simbol), N = 100 | atas 1,3; bawah 0,6 bit/huruf | Shannon 1951 hlm. 64 |
| PPL WSJ (latih 38 juta kata, uji 1,5 juta) | unigram 962, bigram 170, trigram 109 | SLP3 bab 3 §3.3, draf 19 Agu 2026 |
| Church & Gale: hitungan bigram di held-out | c = 1 → 0,448; 2 → 1,25; 3 → 2,24; 4 → 3,23; 5 → 4,21; 9 → 8,26 | SLP3 Lampiran C, Gambar C.1 |
| Diskon KN tipikal | d = 0,75; atau d = n₁/(n₁ + 2n₂) (Ney dkk. 1994) | SLP3 Lampiran C (C.2) |
| Modified KN | tiga diskon d₁, d₂, d₃₊ (Chen & Goodman 1998); implementasi skala besar: Heafield dkk. (2013) | SLP3 Lampiran C |
| Kutukan dimensi | 10 kata, V = 100.000 → \(10^{50}-1\) parameter bebas | Bengio dkk. 2003, JMLR 3 hlm. 1137 dst. |

**Angka modern (bersumber).**
- infini-gram: n-gram "∞-gram" dengan backoff di atas 5 triliun token, memakai suffix array, latensi milidetik; akurasi prediksi token berikutnya 47% dan bisa menurunkan perplexity LLM bila dikombinasikan (Liu dkk., arXiv 2401.17377, abstrak; v1 30 Jan 2024, v4 7 Apr 2025).
- Prediksi = kompresi: Chinchilla 70B mengompres patch ImageNet ke 43,4% dan sampel LibriSpeech ke 16,4% ukuran mentah, lebih baik dari PNG (58,5%) dan FLAC (30,3%) (Delétang dkk., arXiv 2309.10668, abstrak).
- Loss awal model acak = ln V: vocab GPT-2 = 50.257 (`config.json` openai-community/gpt2, dicek) → 10,825 nat; tokenizer model 260K = 512 (FACTS §3) → 6,238 nat.

**Praktik industri.**
- PyTorch `cross_entropy` memakai log natural, jadi loss training dilaporkan dalam **nat per token**. Bit = nat / ln 2 (1 nat = 1,4427 bit). Perplexity = e^loss.
- Aturan praktis: bandingkan model dengan tokenizer berbeda memakai bits per byte/character pada teks yang sama, bukan perplexity per token (konsekuensi langsung dari §2.5).
- Aturan praktis: cek kewarasan pertama saat training adalah loss langkah 0 ≈ ln V. Loss awal jauh di atas ln V menandakan logit awal terlalu besar.
- Aturan praktis: untuk n-gram klasik, interpolated/modified KN adalah baseline standar; add-1 hanya untuk mengajar.
- `ignore_index=-100` adalah default PyTorch dan dipakai luas untuk menutup token padding atau bagian prompt dari loss (dibahas lagi di M22).

**Angka acuan kursus (Bahasa Mini usulan, `[dijalankan]`).** Lantai 2,9211; unigram 39,30; bigram KN 4,58; 5-gram KN 3,25; loss model seragam ln 87 = 4,466 nat. Ketiganya menjadi garis horizontal di lab dan diulang di M08 dan M13 untuk membandingkan RNN dan GPT mini dengan lantai yang sama.

## 6. Perkembangan terbaru 2025–2026

Untuk modul fondasi bagian ini pendek. Yang relevan: n-gram tidak mati; ia hidup sebagai **mesin pencarian persis berskala internet** dan alat audit data.

| tanggal | rilis / riset | sumber primer (dicek) | mengapa penting untuk M03 |
|---|---|---|---|
| 9 Apr 2025 (v2 8 Jul 2025) | **OLMoTrace** — melacak keluaran LM secara verbatim ke data latih multi-triliun token secara real time, berbasis infini-gram yang diperluas; ACL 2025 demo track | arXiv 2504.07096 (Liu, Blanton, Elazar, Min, dkk.) | Menghubungkan miskonsepsi "LM menyimpan kalimat" dengan bukti: sebagian keluaran memang cocok persis dengan data latih, sebagian tidak |
| 13 Jun 2025 (v5 6 Jan 2026) | **infini-gram mini** — pencarian n-gram persis dengan FM-index; indeks hanya 44% ukuran korpus; 83 TB teks internet diindeks dalam 99 hari dengan satu node CPU 128 vCPU; menemukan kontaminasi benchmark hingga 74,2% (GSM8K) | arXiv 2506.12229 (Xu, Liu, Choi, Smith, dkk.) | Tabel hitungan n-gram berskala ekstrem: ledakan \(V^{n-1}\) diatasi dengan indeks terkompresi, bukan tabel; tautan ke M40 (kontaminasi) |
| 7 Apr 2025 (v4) | **infini-gram** revisi terakhir (v1 30 Jan 2024): ∞-gram di atas 5 triliun token | arXiv 2401.17377 | Contoh nyata backoff ke konteks terpanjang yang pernah terlihat |
| 19 Agu 2026 | **SLP3 rilis 19 Agustus 2026**: bab 3 tetap "N-gram Language Models" (draf 19 Agu 2026); Kneser–Ney berada di **Lampiran C** (hanya di web); bab 7 kini "Transformers and Pretraining" | web.stanford.edu/~jurafsky/slp3/ | Rujukan buku teks terbaru; spesifikasi menyebut "bab N-gram" untuk KN, kini lampiran |

Catatan: angka benchmark kontaminasi milik M40; di M03 cukup satu kalimat dan tautan.

## 7. Spesifikasi lab interaktif

Semua lab memakai `TXT` (FOUNDATION-SPEC §3.2): `TXT.mini`, `TXT.ngram`, `TXT.entropy`, `TXT.crossEntropy`, `TXT.kl`, `TXT.softmax`, `TXT.logsumexp`, `TXT.zipf`, dan `Plot`/`V3` untuk visual. Angka Bahasa Mini dihitung langsung di browser; vektor uji di bawah berlaku untuk implementasi acuan usulan (§3B) dan menjadi uji paritas bila diadopsi. Seluruh vektor uji juga ada di sidecar `research/data/R03-probabilitas-ngram.json`.

### 7.1 `lab-pohon-kalimat-3d` — Pohon Probabilitas Kalimat (3D)

**Tujuan / yang harus disadari.** Peluang kalimat = hasil kali peluang bersyarat sepanjang jalur; log-nya = jumlah. Jumlah jalur meledak sehingga tidak mungkin ditabelkan.

**Data.** `TXT.mini.nextDist(prefix)` eksak. Akar = `<s>`.

**Algoritme.**
```text
build(node, depth):
  if depth == maxDepth or node.token == '</s>': return
  d = TXT.mini.nextDist(node.prefix)                   # {token: p}
  kids = top-K token menurut p; sisa digabung jadi simpul "lainnya (m token)"
  for (tok, p) in kids: child.p = p; child.logp = node.logp + ln p; build(child, depth+1)
klik jalur: tampilkan tabel langkah (token, p, ln p, log2 p), hasil kali Π p, jumlah Σ ln p, dan 2^(−Σ log2 p / panjang)
```
**Kontrol.** Kedalaman 1–6 (default 4); cabang per simpul K = 2–8 (default 5); satuan log (nat/bit, default bit); tombol "ikuti jalur peluang terbesar"; kolom ketik kalimat untuk menyorot jalurnya (bila valid).

**Visual.** `V3.tree`: kedalaman = posisi token (sumbu z), ketebalan tabung ∝ p bersyarat, warna = log p kumulatif (skala sekuensial). Simpul "lainnya" abu-abu. Panel samping: penghitung "jumlah prefiks berbeda di kedalaman t" dengan grafik batang log-skala.

**Vektor uji** (nilai p bersyarat eksak; hasil kali = P kalimat):

| kalimat | langkah p (termasuk `</s>`) | P | ln P | log₂ P |
|---|---|---|---|---|
| budi makan nasi . | 0,071726; 0,081328; 0,2; 0,392; 1 | 0,000457333 | −7,690098 | −11,094466 |
| kucing yang makan nasi itu mengeong . | 0,05381; 0,557522; 0,333333; 0,2; 0,7; 1; 1; 1 | 0,0014 | −6,571283 | −9,480357 |
| dua tambah tiga sama dengan lima . | 0,014545; 1; 0,125; 1; 1; 1; 1; 1 | 0,00181818 (= 0,1/55) | −6,309918 | −9,103288 |
| hewan budi adalah anjing . | 0,05; 0,166667; 1; 1; 1; 1 | 0,008333 | −4,787492 | −6,906891 |
| budi membeli buku . dia membaca buku itu . | 0,071726; 0,342739; 0,113592; 0,902301; 0,93019; 0,5; 1; 1; 1; 1 | 0,001171875 | −6,749150 | −9,736966 |

Jumlah prefiks berbeda per kedalaman t = 1…11: 25; 191; 884; 5.635; 19.391; 48.179; 79.805; 95.735; 78.544; 40.660; 12.348. Anak akar: 25 token (8 nama, 6 hewan, 10 angka, "hewan").

**Kasus tepi.** Kalimat ketikan yang tidak valid: tandai langkah pertama dengan p = 0 ("tidak mungkin dalam Bahasa Mini") dan hentikan hasil kali. Jalur dengan banyak p = 1 (T4, T6): tampilkan bahwa token deterministik tidak menambah informasi (0 bit). Batasi jumlah simpul yang digambar (≤ ±2.000) agar tetap lancar.

### 7.2 `lab-entropi` — Entropy, Cross-Entropy & KL (2D)

**Tujuan.** KL tidak simetris; cross-entropy tidak pernah lebih kecil dari entropy; perplexity = 2^H.

**Data.** Dua distribusi batang 4–8 simbol (label boleh kata: nasi, roti, sate, ikan). Preset: p = [0,5; 0,25; 0,125; 0,125], q = [0,7; 0,1; 0,1; 0,1]; preset "seragam"; preset "Bern(0,9)/Bern(0,5)/Bern(0,1)" untuk ketaksamaan segitiga.

**Algoritme.** Seret batang → normalisasi ulang batang lain secara proporsional agar jumlah 1 (batas bawah ε = 0,001 kecuali pengguna mengaktifkan "izinkan nol"). Hitung H(p), H(q), H(p,q), H(q,p), KL dua arah (bit dan nat), PPL = 2^H. Tampilkan batang bertumpuk G3: H(p) + KL(p‖q) = H(p,q).

**Kontrol.** Jumlah simbol (2–8, default 4); satuan (bit/nat); tombol tukar p ↔ q; preset.

**Visual.** Dua grafik batang berdampingan (p biru, q oranye), batang bertumpuk untuk identitas, dan kartu angka. Surprisal tiap simbol ditulis di atas batang.

**Vektor uji** (bit):
1. p = [0,5; 0,25; 0,125; 0,125], q = [0,7; 0,1; 0,1; 0,1] → H(p) = 1,75; H(p,q) = 1,918251; KL(p‖q) = 0,168251; PPL(p) = 3,363586.
2. tukar (p ↔ q) → H(q) = 1,356780; H(q,p) = 1,5; KL(q‖p) = 0,143220.
3. p dan seragam u → H(p,u) = 2; KL(p‖u) = 0,25; KL(u‖p) = 0,25; PPL(u) = 4.
4. p = q → KL = 0; H(p,q) = H(p).
5. p = [1, 0], q = [0, 1] → H(p,q) = ∞, KL = ∞ (tampilkan "∞: model memberi peluang 0 pada kejadian nyata").
6. A = Bern(0,9), B = Bern(0,5), C = Bern(0,1) → KL(A‖C) = 2,5359 > KL(A‖B) + KL(B‖C) = 0,5310 + 0,7370.

**Kasus tepi.** p_i = 0 → suku dilewati (0 log 0 = 0). q_i = 0 dengan p_i > 0 → ∞. Semua batang nol tidak boleh terjadi (normalisasi menolak).

### 7.3 `lab-softmax-temperatur` — Softmax & Temperature (2D)

**Tujuan.** Temperature hanya meratakan atau menajamkan distribusi yang sama; implementasi naif meluap, log-sum-exp tidak.

**Data.** 3–6 logit (preset [2; 1; 0,1]); preset "logit besar" [1000; 1001; 1002]; preset "token Bahasa Mini" = log-peluang eksak `nextDist(['<s>','budi','membeli','buku','.','dia'])` (membaca 0,5; melihat 0,5) untuk menunjukkan bahwa T tidak mengubah fakta.

**Algoritme.**
```text
naif(z, T):   e_i = exp(z_i / T); return e_i / Σ e        # bisa Infinity/NaN
stabil(z, T): s_i = z_i / T; m = max s; e_i = exp(s_i - m); return e_i / Σ e
lse(z) = m + ln Σ exp(z_i - m)
mode "float32": bungkus setiap exp dengan Math.fround agar ambang 88,72 terlihat
H = -Σ p ln p; PPL = exp(H); sampling 20 token dengan RNG ber-seed untuk ilustrasi
```
**Kontrol.** Slider tiap logit (−10…10, langkah 0,1; tombol "+1000" untuk semua logit); slider T log-skala (0,05…5, default 1); toggle float32/float64; tombol "sampel 20 token".

**Visual.** Batang probabilitas (stabil) vs naif berdampingan; kartu H, PPL, argmax; kurva H(T) untuk logit saat ini dengan penanda T aktif.

**Vektor uji** (float64):
1. z = [2; 1; 0,1], T = 0,5 → p = [0,863777; 0,116900; 0,019323], H = 0,453668 nat.
2. T = 1 → p = [0,659001; 0,242433; 0,098566], H = 0,846738 nat.
3. T = 2 → p = [0,501688; 0,304289; 0,194023], H = 1,026244 nat.
4. z = [1000; 1001; 1002], T = 1 → naif: NaN; stabil: [0,090031; 0,244728; 0,665241]; lse = 1002,4076059644.
5. z = [88; 89] mode float32 → exp naif = Infinity; lse = 89,3132616875.
6. z = [3; 3; 3; 3] → p seragam 0,25; H = ln 4 = 1,386294; lse = 4,3862943611.

**Kasus tepi.** T → 0: batasi T ≥ 0,05 dan tampilkan bahwa limitnya argmax; seri argmax → bagi rata. Semua logit −∞ (tidak terjadi lewat slider). Di JavaScript `Math.exp` baru meluap di atas 709,78; demo float32 butuh `Math.fround`.

### 7.4 `lab-shannon-ngram` — Mesin Shannon: Generator N-gram (2D)

**Tujuan.** Orde naik → teks makin mirip bahasa, tetapi tabel meledak dan model mulai menyalin korpus.

**Data.**
- Bahasa Mini: `TXT.mini.corpus(20000, 1)` untuk latih, `TXT.mini.corpus(2000, 2)` untuk uji.
- Teks Indonesia bawaan: **UU No. 28 Tahun 2014 tentang Hak Cipta** (batang tubuh + penjelasan), 110.164 byte UTF-8 setelah dibersihkan. Resep: unduh `https://peraturan.go.id/files/uu28-2014bt.pdf` dan `https://peraturan.go.id/files/uu28-2014pjl.pdf`; ekstrak teks (pypdf); buang penanda halaman, footer `www.djpp.kemenkumham.go.id`, dan header "2014, No.266 n"; sambung pemenggalan "kata-\nkata"; rapatkan spasi. Pemisahan latih/uji untuk perplexity: 90% awal / 10% akhir teks (aturan praktis).
- Teks atribusi yang ditampilkan: *"Teks: Undang-Undang Republik Indonesia Nomor 28 Tahun 2014 tentang Hak Cipta beserta Penjelasannya (Lembaran Negara RI Tahun 2014 No. 266; Tambahan Lembaran Negara No. 5599), diambil dari peraturan.go.id. Menurut Pasal 42 huruf b undang-undang tersebut, tidak ada Hak Cipta atas peraturan perundang-undangan. Teks dibersihkan dari nomor halaman dan header."*
- Teks tempelan pengguna (diproses di browser, tidak disimpan).

**Algoritme.**
```text
tokenisasi: karakter (huruf kecil; hapus semua karakter selain a–z dan whitespace TANPA diganti spasi, lalu rapatkan whitespace menjadi satu spasi; V = 27) atau kata (regex [a-z]+(-[a-z]+)*; Bahasa Mini: token apa adanya)
fit(n): hitung c[n][konteks][w] (padding n−1 <s> untuk kata, n−1 spasi/awal teks untuk karakter)
generate(n): orde 0 = seragam atas vocab; orde ≥ 1 = sampel dari P_MLE(·|konteks) (seperti Shannon); bila konteks tak pernah terlihat → mundur ke orde lebih rendah dan tandai
perplexity(uji) dengan smoothing pilihan: none (∞ bila ada nol + % token nol), add-k, KN d=0,75
statistik: vocab V, konteks unik, n-gram unik, V^(n-1), % sampel yang persis ada di korpus latih (Bahasa Mini: juga % kalimat valid via TXT.mini.logprob > −∞)
```
**Kontrol.** Korpus (Bahasa Mini / UU 28/2014 / tempel); tingkat (karakter/kata); orde 0–5 (default 2); smoothing (none / add-k dengan k 0,01–1 / KN); seed; panjang keluaran.

**Visual.** Kotak teks keluaran (token yang disalin dari korpus disorot), tabel statistik, grafik batang log-skala "konteks mungkin vs muncul", kurva PPL uji vs orde untuk tiga smoothing dengan garis lantai Bahasa Mini 2,921.

**Vektor uji.**
1. Bahasa Mini kata, KN, uji corpus(2000, 2): orde 1–5 → PPL 39,297; 4,583; 3,572; 3,396; 3,245. add-1: 39,298; 4,768; 4,377; 5,343; 6,668.
2. Bahasa Mini kata, konteks unik / n-gram unik orde 1–5: 1/78; 78/562; 562/2.520; 2.471/7.503; 7.210/12.675. Token uji MLE = 0: 0; 0; 0,11%; 1,72%; 4,17%.
3. Bahasa Mini sampel MLE (1.000, seed 7): valid/salinan orde 2–5 = 31,8/25,3; 48,9/42,1; 63,4/58,5; 78,5/77,5 (%).
4. UU karakter (V = 27; normalisasi "hapus non-huruf tanpa diganti spasi" seperti algoritme di atas; bila non-huruf diganti spasi, n-gram unik orde 1–6 menjadi 27; 366; 2.294; 6.647; 12.393; 18.835): konteks unik orde 1–6 = 1; 27; 373; 2.311; 6.681; 12.440; n-gram unik = 27; 373; 2.311; 6.681; 12.440; 18.893. F_n in-sample MLE (terlalu optimistis karena dihitung pada data latih): 4,004; 3,075; 2,274; 1,480; 0,968; 0,715 bit/karakter.
5. UU kata (V = 1.547): konteks unik orde 2–5 = 1.547; 6.404; 9.218; 10.738.
6. Bahasa Mini karakter (V = 24 termasuk spasi, titik, akhir baris): konteks unik orde 1–6 = 1; 24; 167; 467; 876; 1.495.

Contoh keluaran nyata (UU 28/2014, MLE, `bm.Rng(2026)`; urutan pemanggilan memengaruhi hasil):
```text
char orde 0: 'lhqpderugaapjcdhjxo eguyytggkgqvhxbaittjzrpi zdzvgmdzpwtplmutorzj dbyyddmogyx ...'
char orde 1: 'e bpgaaaahnenncdpina aemtbdymaaaheaeg wn  us npibrnnmare  aaauuamastsiaany at n ...'
char orde 2: 'alat c manupeng sa mubkan setusun m ka a pailimbuktengkutrmup ftangandam asasing ...'
char orde 3: 'garimakupasanggait sud dan dianaimau berlain dran penyidal pendonajibahuk pelu ...'
char orde 4: 'dilan niaga hak ekonterkan dap oran dangan danatau komposial dengadilakukan b dan ...'
char orde 5: ' atau telah pasal cukup jelas pasal ayat dan ayat contoh berlakukan pengan dengani ...'
kata orde 2: 'puluh hari terhitung sejak tanggal pengumuman di bidang hukum bab i karya seni rupa ...'
kata orde 3: 'cipta dan hak moral pasal hak ekonomi untuk melakukan penangkapan penahanan penetapan ...'
```

**Kasus tepi.** Teks tempelan < 200 karakter: peringatan "terlalu sedikit data". Orde 0 tidak punya konteks. Generasi kata orde tinggi pada UU hampir selalu menyalin frasa utuh (tampilkan persentase salinan). Batasi tabel di browser (orde 5 kata UU: ±11.700 entri, aman).

### 7.5 `lab-prediksi-berikutnya` — Prediksi Berikutnya vs Kebenaran (2D)

**Tujuan.** Ada lantai perplexity yang tidak bisa ditembus; n-gram gagal pada ketergantungan jarak jauh.

**Data.** `TXT.mini.nextDist(prefix)` (kebenaran) dan `TXT.ngram(n, {level:'word', smoothing:'kn'})` orde 1–4 dilatih pada `corpus(20000, 1)`.

**Algoritme.**
```text
prefix = ['<s>'] + token yang dipilih pengguna (tombol token valid dari nextDist, plus mode bebas)
truth = nextDist(prefix)
for n in 1..4: q_n(w) = P_KN(w | n−1 token terakhir, padding <s>)
KL_n = Σ_{w: truth(w)>0} truth(w) · log2(truth(w) / q_n(w))
pita surprisal: untuk kalimat lengkap, −log2 q_n(token) per posisi vs −log2 truth(token); rata-rata vs lantai 1,5465 bit
```
**Kontrol.** Tombol token (hanya token dengan peluang > 0 bila mode "valid"); preset awalan (lihat vektor uji); toggle tampil orde 1–4 (opsi orde 5 dianjurkan, lihat §15).

**Visual.** Grafik batang berkelompok: kebenaran (hitam) vs q₁…q₄ (warna gradasi) untuk 8 token teratas; kartu KL per orde; garis lantai pada grafik rata-rata surprisal.

**Vektor uji** (KL dalam bit; KN d = 0,75, latih corpus(20000, 1)):

| awalan | kebenaran | KL₁ | KL₂ | KL₃ | KL₄ | catatan |
|---|---|---|---|---|---|---|
| `<s>` | 6 nama dunia 0,071726 masing-masing; rina, joko 0,063393 (tanpa T5); hewan, angka, "hewan" …; H = 4,2469 bit | 2,3560 | 0,0021 | 0,0018 | 0,0015 | bigram sudah cukup |
| `<s>` kucing yang makan nasi itu | mengeong 1,0 | 7,8136 | 3,5815 | 2,4746 | 2,2919 | KN-4 memberi mengeong 0,204; KN-5: KL 2,0605 |
| `<s>` budi membeli buku . dia | membaca 0,5; melihat 0,5 | 4,9963 | 1,1268 | 1,1261 | 0,0016 | KN-4 melihat "buku" |
| `<s>` budi membeli buku . dia melihat | buku 1,0 | 6,2615 | 3,9591 | 3,7076 | 3,7069 | perlu orde 5: KN-5 KL 0,0052 (buku 0,9964) |
| `<s>` tiga tambah empat sama dengan | tujuh 1,0 | 8,2986 | 3,0210 | 3,0200 | 3,5962 | perlu orde 6; KN-5 KL 3,5933 |
| `<s>` hewan budi adalah | anjing 1,0 | 6,1460 | 1,5584 | 0,0046 | 0,0035 | fakta dunia: trigram cukup |
| `<s>` sari tinggal di | sawah 1,0 | 7,0068 | 2,0587 | 1,0258 | 0,0045 | trigram memberi sawah 0,491 (3 dari 6 nama tinggal di sawah) |
| `<s>` budi pergi | ke 1,0 | 7,0517 | 0,0013 | 0,0005 | 0,0004 | aturan preposisi lokal |

Perhatikan baris penjumlahan: KL₄ (3,60) > KL₃ (3,02). Konteks lebih panjang membuat estimasi bergantung pada ±200 contoh "b = empat" (pasangan (3, 4) hanya muncul 18 kali), jadi pada data terbatas konteks lebih panjang tidak selalu lebih baik untuk satu awalan, walau rata-rata PPL tetap turun.

**Kasus tepi.** Awalan tidak valid (kebenaran tak terdefinisi): tampilkan "awalan tidak mungkin dalam Bahasa Mini", n-gram tetap memprediksi, KL disembunyikan. Awalan setelah `</s>`: kunci input. q_n(w) = 0 tidak terjadi dengan KN (interpolasi seragam), jadi KL selalu berhingga.

### 7.6 `lab-zipf` — Hukum Zipf & Ekor Panjang (2D)

**Tujuan.** Sebagian besar kata jarang, jadi hitungan n-gram hampir selalu kekurangan data.

**Data.** Teks UU 28/2014 bawaan, Bahasa Mini corpus(20000, 1), teks tempelan.

**Algoritme.**
```text
freq = TXT.zipf(tokens)  → daftar frekuensi turun; rank r = 1..V (seri diurutkan stabil)
fit: kuadrat terkecil y = a + b x, x = log10 r, y = log10 f, pada rentang peringkat [r_lo, r_hi] pilihan
cakupan(k) = Σ_{r≤k} f_r / N ; hapax = #tipe dengan f = 1
```
**Kontrol.** Sumber teks; rentang fit (default semua peringkat; preset 1–1.000 dan 10–1.000); k untuk cakupan (slider 10–1.000, default 100); toggle garis Zipf ideal \(f_1/r\).

**Visual.** Plot log–log titik (rank, frekuensi), garis fit dengan kemiringan tertulis, garis ideal kemiringan −1, kurva cakupan kumulatif, daftar 20 kata teratas; sorot hapax di ekor.

**Vektor uji.**
1. UU 28/2014: N = 14.327; V = 1.547; kemiringan −1,2131 (semua), −1,1690 (1–1.000), −1,2267 (10–1.000); cakupan 100 = 0,6192; cakupan 1.000 = 0,9618; hapax 633 (0,4092 tipe; 0,0442 token); frekuensi peringkat 1/2/3/10/100 = 505/487/479/227/29.
2. Bahasa Mini corpus(20000, 1): N = 122.615 (termasuk "."); V = 77; kemiringan −0,7582 (semua), −0,8301 (10–77); tanpa hapax.
3. Frekuensi sintetis 120, 60, 40, 30 (persis ∝ 1/r) → kemiringan −1,0000; cakupan 1 = 0,48; cakupan 2 = 0,72.
4. Frekuensi 8, 4, 2, 1 → kemiringan −1,4590 (titik tidak segaris; dihitung `numpy.polyfit`); cakupan 1 = 0,5333; cakupan 2 = 0,8.

**Kasus tepi.** Teks dengan V < 10: fit tidak bermakna (peringatan). Seri frekuensi di ekor (banyak hapax berfrekuensi sama) membentuk "anak tangga" datar: jelaskan bahwa ini wajar. Rentang fit melebihi V dipotong.

## 8. Spesifikasi gambar, diagram & storyboard video

Semua gambar digambar ulang sebagai SVG. Tidak ada gambar paper yang disalin.

**G1 — Faktorisasi chain rule satu kalimat Indonesia, token demi token.**
- Kalimat Bahasa Mini "budi makan nasi ." sebagai lima kotak token berurutan (`budi`, `makan`, `nasi`, `.`, `</s>`), dengan `<s>` abu-abu di depan.
- Di bawah tiap kotak: panah dari semua token sebelumnya (kurung kurawal "konteks \(w_{<t}\)") ke token itu, berlabel faktor \(P(w_t \mid w_{<t})\): 0,0717; 0,0813; 0,2; 0,392; 1.
- Baris bawah: hasil kali = 0,000457 dan jumlah log₂ = −3,80 − 3,62 − 2,32 − 1,35 − 0 = −11,09 bit.
- Catatan kecil: "tanpa asumsi apa pun; n-gram memotong kurung kurawal menjadi n−1 token".

**G2 — Surprisal dan entropy sebagai panjang kode rata-rata.**
- Empat simbol (nasi, roti, sate, ikan) dengan p = 1/2, 1/4, 1/8, 1/8.
- Pohon kode biner: nasi = 0, roti = 10, sate = 110, ikan = 111; panjang kode = surprisal = 1, 2, 3, 3 bit.
- Batang horizontal panjang kode dikali peluang: 0,5 + 0,5 + 0,375 + 0,375 = 1,75 bit = H(p).
- Panel kanan: kode yang dirancang untuk q = [0,7; 0,1; 0,1; 0,1] (panjang ideal 0,51; 3,32; 3,32; 3,32) dipakai pada data p → rata-rata 1,918 bit. Selisih 0,168 bit = KL.
- Diadaptasi dari ide Shannon (1948) tentang entropy sebagai laju kode minimum.

**G3 — Hubungan entropy, cross-entropy, dan KL (batang bertumpuk).**
- Dua batang bertumpuk berdampingan, satuan bit, sumbu 0–2,5.
- Batang 1 "data p, model q": bagian bawah H(p) = 1,75 (biru), bagian atas KL(p‖q) = 0,168 (oranye), total H(p,q) = 1,918.
- Batang 2 "data q, model p": H(q) = 1,357 + KL(q‖p) = 0,143 = H(q,p) = 1,5. Label "KL tidak simetris".
- Garis putus-putus "lantai = H(p)" pada batang 1.

**G4 — Jendela n-gram yang bergeser di atas teks.**
- Pita token "`<s> <s>` budi membeli buku . dia membaca buku itu . `</s>`".
- Jendela trigram (dua token konteks + satu token target) digambar di tiga posisi berurutan dengan warna berbeda: (`<s>` `<s>` → budi), (. dia → membaca), (dia membaca → buku).
- Kotak di samping: tabel hitungan untuk konteks "dia membaca" → {buku: hitungan}.
- Sorotan merah pada posisi kedua "buku": "trigram tidak melihat buku pertama (jarak 4); di sini kebetulan tertolong batasan makna 'membaca hanya buku', tetapi untuk 'dia melihat ___' perlu orde 5".

**G5 — Smoothing memindahkan massa probabilitas ke kejadian yang belum terlihat.**
- Tiga grafik batang P(w | melihat) dari korpus mini §2.8, 10 token terprediksi.
- MLE: kucing = 1, lainnya 0. Add-1: kucing 0,182, lainnya 0,091. KN d = 0,75: kucing 0,35, makan 0,15, `</s>` 0,15, lainnya 0,05.
- Panah melengkung dari puncak batang kucing (MLE) ke batang lain, berlabel "massa diskon d = 0,75 dibagi menurut continuation probability".
- Sorotan: batang "ayam" (frekuensi unigram 3) lebih rendah dari "makan" di KN karena hanya punya satu konteks kiri.

**G6 — Perplexity sebagai "dadu bersisi k".**
- Deretan dadu: dadu 4 sisi (model seragam atas 4 simbol, PPL = 4); dadu "3,36 sisi" (p 4 simbol, PPL = 2^1,75); dadu 39 sisi (unigram Bahasa Mini, 39,3); dadu "2,92 sisi" (lantai Bahasa Mini).
- Teks: "perplexity = jumlah pilihan sama-mungkin yang setara dengan keraguan model".
- Catatan kaki: dadu pecahan adalah metafora; yang tepat adalah \(2^{H}\).

**Storyboard video `v-prediksi-token` (±80 detik, data Bahasa Mini eksak).**

| adegan | durasi | visual | teks di layar | data |
|---|---|---|---|---|
| 1 | 0–10 s | Awalan diketik token demi token: "budi membeli ___" | "Language model membaca awalan…" | — |
| 2 | 10–22 s | Token menjadi kotak berwarna masuk ke peta anatomi (blok "model" disorot), keluar 88 skor | "…dan memberi skor (logit) untuk setiap token di kosakata" | vocab 88 token |
| 3 | 22–36 s | Skor → softmax → batang probabilitas | "Softmax mengubah skor menjadi distribusi: semua positif, jumlahnya 1" | P(· \| budi membeli): 8 benda masing-masing 0,1136; nasi, roti, pisang, sate, ikan masing-masing 0,0183 |
| 4 | 36–48 s | Roda undian berbobot berputar dan berhenti di "buku"; di sebelahnya panah "argmax" menunjuk seri benda | "Satu token dipilih: terbesar (argmax) atau diundi sesuai peluang (sampling)" | p(buku) = 0,1136 |
| 5 | 48–62 s | Token ditambahkan; ulangi: ". dia ___" → batang membaca 0,5 / melihat 0,5 → pilih "membaca" → "buku" 1,0 → "itu" → "." → `</s>` | "Ulangi sampai token akhir </s>" | langkah eksak §7.1 baris 5 |
| 6 | 62–80 s | Pita surprisal per token (−log₂ p) dan jumlahnya | "Seberapa bagus prediksi? Rata-rata −log₂ q(token benar) = cross-entropy. Lantai Bahasa Mini: 1,55 bit/token" | log₂ P kalimat −9,74 bit; lantai 1,5465 |

Narasi singkat untuk video ditulis builder dari kolom teks; semua angka berasal dari sidecar.

## 9. Kesalahan umum, miskonsepsi & tips debugging

**Lima miskonsepsi wajib.**
1. **"Perplexity rendah berarti jawabannya benar."** Perplexity mengukur kecocokan dengan distribusi teks uji, bukan kebenaran fakta. Model bisa ber-PPL rendah sambil menyebut hewan yang salah untuk "budi"; PPL hanya turun sedikit karena kalimat fakta adalah sebagian kecil token. Ukur fakta dengan evaluasi terpisah (M30, M40).
2. **"KL divergence adalah jarak."** Tidak simetris (0,168 vs 0,143 bit pada contoh 4 simbol) dan melanggar ketaksamaan segitiga (2,536 > 1,268 pada contoh Bernoulli).
3. **"Temperature tinggi membuat model lebih kreatif karena tahu lebih banyak."** T membagi logit dengan satu skalar; tidak ada informasi baru. T tinggi hanya memberi ekor peluang lebih besar (lebih acak); T rendah mendekati argmax.
4. **"Language model menyimpan kalimat."** Model menyimpan parameter distribusi bersyarat. N-gram berorde tinggi pada data kecil *berperilaku* seperti menyalin (sampel 5-gram Bahasa Mini 77,5% salinan persis), tetapi itu konsekuensi parameter yang terlalu spesifik, bukan daftar kalimat.
5. **"Perplexity dua model selalu bisa dibandingkan."** Hanya bila tokenizer (vocab) dan data ujinya sama. Bahasa Mini yang sama: 2,92 per token kata vs 1,27 per karakter.

**Kesalahan umum lain dan cara mendeteksinya.**
- **Basis log tercampur.** PyTorch memakai ln (nat); buku teori informasi memakai log₂ (bit). Gejala: angka berbeda faktor 1,4427. Selalu tulis satuan.
- **Menghitung `<s>` dalam N.** Membuat PPL tampak lebih rendah (transisi `<s>` hampir pasti). Hitung `</s>`, jangan `<s>` (SLP3).
- **PPL = ∞.** Ada token uji berpeluang 0 (MLE tanpa smoothing atau token di luar vocab). Tampilkan persentase token nol, jangan diam-diam membuangnya.
- **Data uji bocor ke data latih.** PPL "terlalu bagus". Di Bahasa Mini, PPL uji yang jelas di bawah 2,921 (lebih dari galat sampel; pada 2.000 kalimat uji, model sempurna pun bisa meleset ±1% karena sampel) adalah tanda bug. Gunakan seed berbeda untuk latih dan uji.
- **`F.cross_entropy` diberi probabilitas.** Tidak error; loss salah (0,723 vs 0,280). Berikan logit.
- **Shape LM salah.** Logit `(B, T, V)` langsung ke `cross_entropy` dengan target `(B, T)` membuat PyTorch menganggap T sebagai kelas. Ubah ke `(B*T, V)` atau `(B, V, T)`.
- **`ignore_index` lupa.** Token padding ikut dihitung; loss tampak lebih rendah (padding mudah ditebak). Default −100.
- **Label smoothing lalu mengharap loss 0.** Dengan ε > 0, loss minimum > 0.
- **Softmax naif.** Logit ≥ ±89 (float32) → inf/nan. Pakai `log_softmax`/`logsumexp`.
- **`torch.multinomial` default tanpa pengembalian.** Untuk banyak sampel dari satu distribusi, set `replacement=True`. Di 2.16.0 CPU, meminta lebih banyak sampel daripada elemen tak nol tidak error dan memunculkan indeks berbobot 0.
- **`Categorical(probs=...)` menormalisasi diam-diam.** Bila vektor seharusnya sudah berjumlah 1, cek sendiri dengan `assert`.
- **NLTK.** Default `discount=0.1`; `padded_everygram_pipeline` menambah n−1 `</s>`; `len(vocab)` termasuk `<UNK>`, `<s>`, `</s>`; skor bisa 0 untuk kata yang tak pernah jadi lanjutan.
- **Add-1 di orde tinggi.** PPL memburuk (6,67 pada 5-gram Bahasa Mini). Turunkan k atau pakai KN.
- **Zipf fit di seluruh ekor.** Anak tangga hapax membuat kemiringan bergantung rentang fit (UU: −1,17 sampai −1,23). Selalu sebut rentangnya.
- **`Counter` dan kunci hilang.** `c[k]` memberi 0 tanpa menambah kunci; `len(c)` = jumlah tipe, bukan token.

**Tips debugging n-gram.**
1. Jumlahkan \(\sum_w P(w \mid h)\) untuk beberapa konteks: harus 1 (dalam 1e-9). KN yang salah konvensi biasanya gagal di sini.
2. Uji pada korpus mini §2.8: P_KN(kucing | melihat) = 0,35 harus keluar persis.
3. PPL unigram harus mendekati \(e^{H}\) frekuensi kata; PPL model seragam harus V.
4. Di Bahasa Mini, nilai harapan cross-entropy setiap model orde n pada data baru ≥ F_n ≥ entropy rate. Pada data latih, model boleh di bawah F_n (menghafal: 5-gram 3,044 < 3,112). Pada data uji terbatas, galat sampel bisa membuat angka sedikit di bawah F_n (unigram uji 39,297 vs F₁ 39,391, selisih 0,24%); selisih besar berarti bug atau kebocoran data.

## 10. Bank soal kuis

1. Distribusi p = [1/2, 1/4, 1/8, 1/8]. Berapa entropy-nya?
   - Opsi: (0) 1,5 bit · (1) 1,75 bit · (2) 2 bit · (3) 2,25 bit
   - Jawaban: **1**. H = ½·1 + ¼·2 + ⅛·3 + ⅛·3 = 1,75 bit; sama dengan panjang rata-rata kode 0, 10, 110, 111.

2. Data berasal dari p = [1/2, 1/4, 1/8, 1/8], model memakai q seragam atas 4 simbol. Berapa KL(p‖q)?
   - Opsi: (0) 0 bit · (1) 0,25 bit · (2) 1,75 bit · (3) 2 bit
   - Jawaban: **1**. H(p,q) = log₂ 4 = 2 bit; KL = H(p,q) − H(p) = 2 − 1,75 = 0,25 bit.

3. Model berbobot acak dengan logit hampir sama untuk vocabulary 512 token. Loss cross-entropy awal (nat) kira-kira?
   - Opsi: (0) 0,69 · (1) 2,71 · (2) 6,24 · (3) 512
   - Jawaban: **2**. Model seragam: loss = ln V = ln 512 ≈ 6,24 nat (PPL = 512).

4. Sebuah model mencapai cross-entropy 2 bit per token pada data uji. Berapa perplexity-nya?
   - Opsi: (0) 2 · (1) 4 · (2) 7,39 · (3) 0,25
   - Jawaban: **1**. PPL = 2^2 = 4. (7,39 = e² adalah jebakan bila 2 dikira nat.)

5. Hitungan setelah "makan": nasi 4, roti 3, sate 2, ikan 1. Estimasi MLE P(sate | makan)?
   - Opsi: (0) 0,1 · (1) 0,2 · (2) 0,25 · (3) 0,3
   - Jawaban: **1**. MLE kategorikal = frekuensi relatif = 2/10 (turunan Lagrange memberi c_k/N).

6. Untuk logit [2; 1; 0,1], apa yang terjadi bila temperature dinaikkan dari 1 ke 2?
   - Opsi: (0) argmax berpindah ke token kedua · (1) entropy naik dari ±0,85 ke ±1,03 nat dan peringkat tetap · (2) entropy turun · (3) model mendapat informasi baru tentang token ekor
   - Jawaban: **1**. T membagi logit dengan skalar: distribusi lebih rata, peringkat dan argmax tidak berubah, tidak ada pengetahuan baru.

7. Berapa log-sum-exp dari [1000; 1001; 1002] (dua desimal)?
   - Opsi: (0) inf · (1) 1002,00 · (2) 1002,41 · (3) 3003,00
   - Jawaban: **2**. 1002 + ln(e⁻² + e⁻¹ + 1) = 1002 + 0,4076. Implementasi naif memberi inf.

8. Korpus mini §2.8 (d = 0,75): "melihat" muncul sekali, diikuti "kucing"; P_cont(kucing) = 2/15. Berapa P_KN(kucing | melihat)?
   - Opsi: (0) 0,10 · (1) 0,25 · (2) 0,35 · (3) 1,00
   - Jawaban: **2**. (1 − 0,75)/1 + λ·P_cont = 0,25 + 0,75 × 2/15 = 0,35.

9. Mengapa KN memberi "ayam" peluang lanjutan lebih kecil daripada "kucing" walau "ayam" lebih sering muncul?
   - Opsi: (0) ayam lebih panjang · (1) ayam hanya pernah muncul setelah satu kata ("sate"), kucing setelah dua kata berbeda · (2) KN menghukum kata benda · (3) karena diskon d lebih besar untuk ayam
   - Jawaban: **1**. Continuation probability menghitung jumlah konteks kiri berbeda, bukan jumlah kemunculan.

10. Kamu memberi `torch.softmax(logits)` ke `F.cross_entropy(…, target)`. Apa yang terjadi?
    - Opsi: (0) error tipe · (1) hasil sama · (2) loss salah tanpa error, karena fungsi itu menghitung log_softmax lagi dari input · (3) PyTorch otomatis mendeteksi probabilitas
    - Jawaban: **2**. `F.cross_entropy` mengharapkan logit; pada contoh §4.3 loss menjadi 0,723, bukan 0,280.

11. Teks UU 28/2014 punya V = 1.547 tipe kata. Berapa konteks mungkin untuk model 4-gram, dan berapa yang benar-benar muncul?
    - Opsi: (0) 1.547 dan 1.547 · (1) ±2,4 juta dan 6.404 · (2) ±3,7 miliar dan 9.218 · (3) ±5,7 triliun dan 10.738
    - Jawaban: **2**. Konteks 4-gram = 3 kata: 1.547³ ≈ 3,70 × 10⁹; yang muncul 9.218. Sparsity ekstrem.

12. Model KN orde 4 dilatih 20.000 kalimat Bahasa Mini gagal memprediksi "mengeong" setelah "`<s>` kucing yang makan nasi itu". Penyebab utamanya?
    - Opsi: (0) data kurang · (1) smoothing terlalu kuat · (2) konteks 3 token terakhir ("makan nasi itu") tidak memuat "kucing" · (3) temperature terlalu tinggi
    - Jawaban: **2**. Ketergantungan berjarak 5 token; n-gram ideal pun butuh orde ≥ 6 untuk kalimat ini. KL(kebenaran‖KN-4) = 2,29 bit.

13. Mengapa perplexity per token dua model dengan tokenizer berbeda tidak bisa dibandingkan langsung?
    - Opsi: (0) karena perplexity selalu dalam bit · (1) karena pembagi N (jumlah token) berbeda untuk teks yang sama, sehingga informasi yang sama dibagi jumlah unit berbeda · (2) karena tokenizer mengubah isi teks · (3) bisa dibandingkan asal datanya sama
    - Jawaban: **1**. Bahasa Mini: total 11,01 bit per kalimat = 1,55 bit/token (PPL 2,92) = 0,35 bit/karakter (PPL 1,27). Bandingkan dalam BPC/BPB.

## 11. Latihan & rancangan kode pendamping

**Latihan praktik.**
1. *Hitung tangan, lalu cek.* Untuk p = [0,6; 0,3; 0,1] dan q = [0,4; 0,4; 0,2], hitung H(p), H(p,q), KL(p‖q), KL(q‖p), dan PPL dalam bit, lalu cocokkan dengan `entropy_tools.py`. Pertanyaan refleksi: arah KL mana yang lebih besar dan mengapa?
2. *Kneser–Ney tangan.* Tambahkan kalimat "dewi melihat ayam" ke korpus mini §2.8. Hitung ulang N₁₊(• ayam), P_cont(ayam), dan P_KN(ayam | melihat) dengan d = 0,75; cocokkan dengan `NGramLM(2, "kn")` dan dengan NLTK `KneserNeyInterpolated(2, discount=0.75)`.
3. *Mesin Shannon.* Dengan `ngram_lm.py`, latih orde 1–5 pada Bahasa Mini corpus(20000, 1) dan ukur PPL pada corpus(2000, 2) untuk add-1, add-0,01, dan KN. Gambar PPL vs orde bersama garis lantai 2,921 dan F_n. Jelaskan mengapa add-1 memburuk di orde tinggi.

**`code/entropy_tools.py`** — `[dijalankan]` (acuan di scratch, §4.1).
- Tujuan: fungsi murni Python untuk `entropy`, `cross_entropy`, `kl`, `perplexity`, `softmax(logits, T)`, `logsumexp`, dengan blok `assert` vektor uji §7.2–7.3.
- Antarmuka: semua fungsi menerima list float; `base=2.0` default (bit); kembalikan `math.inf` untuk q = 0 di tempat p > 0.
- Keluaran yang diharapkan: `entropy_tools: semua assert lolos`.
- Tambahan untuk builder: versi PyTorch (`F.cross_entropy` vs manual) sebagai fungsi `demo_torch()` dengan keluaran §4.3.

**`code/ngram_lm.py`** — `[dijalankan]` (acuan di scratch, §4.2).
- Tujuan: menghitung n-gram, smoothing add-k dan Kneser–Ney terinterpolasi (konvensi SLP3 Lampiran C), perplexity, sampling, statistik tabel.
- Antarmuka: `NGramLM(n, smoothing="kn"|"addk"|"mle", k=1.0, d=0.75).fit(sents, vocab=None)`; `prob(w, ctx)`; `perplexity(sents)`; `sample(rng, max_len=30)`; `stats()`.
- Integrasi: bila `project/llm_mini/bahasa_mini.py` sudah ada (Fase 0B), tambahkan mode `--bahasa-mini` yang memakai `corpus(20000, 1)` / `corpus(2000, 2)` dan mencetak tabel §3B; tanpa itu, demo korpus mini dengan assert §2.8.
- Keluaran yang diharapkan (korpus mini): `PPL uji MLE: inf add-1: 5.3924 KN: 3.7199` dan "semua assert lolos". Untuk Bahasa Mini (parameter usulan): KN orde 1–5 = 39,297 / 4,583 / 3,572 / 3,396 / 3,245; waktu < 30 detik di CPU (analisis acuan lengkap 18 detik).
- Opsional: `--nltk-check` membandingkan dengan `nltk.lm.KneserNeyInterpolated` memakai everygram buatan sendiri (bukan `padded_everygram_pipeline`) agar konvensi padding sama.

**Berkas `project/`.** Spesifikasi M03 tidak memiliki berkas `project/` (`"project": []`). `project/llm_mini/bahasa_mini.py` dan `rng.py` ditulis orchestrator di Fase 0B; riset ini menyediakan implementasi acuan dan angka untuk paritas (§3B, §7).

## 12. Video YouTube terverifikasi

Semua lolos `node tools/yt-verify.mjs` pada 2026-12-24 (`ok: true`, playable, embeddable). Transkrip tidak tersedia lewat alat (YouTube meminta PO token), jadi bukti berasal dari judul, deskripsi, dan chapter.

| ID | judul persis | kanal | durasi | tanggal | bahasa | bagian | alasan cocok | bukti |
|---|---|---|---|---|---|---|---|---|
| PaCmpygFfXo | The spelled-out intro to language modeling: building makemore | Andrej Karpathy | 1:57:45 | 2022-09-07 | Inggris | `s-ngram`, `s-mle`, `s-smoothing` | bigram karakter dihitung, disampel, dinilai dengan NLL, lalu di-smoothing | chapter 09:24 counting bigrams; 24:02 sampling from the model; 50:14 loss function (the negative log likelihood…); 1:00:50 model smoothing with fake counts; 1:18:46 softmax |
| ErfnhcEV1O8 | A Short Introduction to Entropy, Cross-Entropy and KL-Divergence | Aurélien Géron | 10:40 | 2018-02-05 | Inggris | `s-entropi` | tiga besaran inti dalam 10 menit dengan sudut pandang panjang kode | deskripsi: "Entropy, Cross-Entropy and KL-Divergence are often used in Machine Learning…", merujuk Shannon 1948 |
| YtebGVx-Fxw | Entropy (for data science) Clearly Explained!!! | StatQuest with Josh Starmer | 16:34 | 2021-08-24 | Inggris | `s-entropi` | surprisal → entropy sebagai nilai harapan surprisal, pelan untuk pemula | chapter 1:28 Introduction to surprise; 4:34 Equation for surprise; 10:45 Entropy is the expected value of surprise |
| KpKog-L9veg | Neural Networks Part 5: ArgMax and SoftMax | StatQuest with Josh Starmer | 14:03 | 2021-02-07 | Inggris | `s-softmax` | softmax vs argmax dan sifat-sifatnya | chapter 2:02 ArgMax; 4:21 SoftMax; 6:36 SoftMax properties; 10:20 SoftMax derivatives |
| LPZh9BOjkQs | Large Language Models explained briefly | 3Blue1Brown | 7:58 | 2024-11-20 | Inggris (subtitle id tersedia) | pembuka / `s-chain-rule` | pengantar singkat LLM untuk pameran Computer History Museum; cocok sebagai jembatan "memprediksi token berikutnya" | deskripsi: "A light intro to LLMs, chatbots, pretraining, and transformers"; trek caption termasuk `id` (isi spesifik prediksi kata berikutnya dari ingatan, belum dicek transkrip) |
| fCn8zs912OE | The Zipf Mystery | Vsauce | 21:05 | 2015-09-15 | Inggris | `s-batas-ngram` | hukum Zipf dan ekor panjang untuk pembaca umum | judul; deskripsi tidak memuat ringkasan isi |

Cadangan yang juga lolos verifikasi: `v68zYyaEmEA` "Solving Wordle using information theory" — 3Blue1Brown (30:38, 2022-02-06; chapter 8:04 Information theory basics) dan `SxGYPqCgJWM` "Intuitively Understanding the KL Divergence" — Adian Liusie (5:12, 2021-04-13).

## 13. Referensi

**Paper dan buku.**
- Shannon, C. E. (1948). A Mathematical Theory of Communication. *Bell System Technical Journal* 27:379–423, 623–656. Scan: https://archive.org/details/bstj27-3-379 [dicek: §3 hlm. 388, redundansi hlm. 399]; cetak ulang: https://people.math.harvard.edu/~ctm/home/text/others/shannon/entropy/entropy.pdf [dicek].
- Shannon, C. E. (1951). Prediction and Entropy of Printed English. *Bell System Technical Journal* 30:50–64. https://sites.socsci.uci.edu/~rfutrell/teaching/itl-davis/readings/shannon1951prediction.pdf [dicek].
- Jurafsky, D. & Martin, J. H. (2026). *Speech and Language Processing*, edisi 3, draf rilis 19 Agustus 2026: bab 3 "N-gram Language Models" https://web.stanford.edu/~jurafsky/slp3/3.pdf [dicek] dan Lampiran C "Kneser-Ney Smoothing" https://web.stanford.edu/~jurafsky/slp3/C.pdf [dicek]; beranda https://web.stanford.edu/~jurafsky/slp3/ [dicek].
- Kneser, R. & Ney, H. (1995). Improved Backing-off for M-gram Language Modeling. ICASSP 1995, Detroit, hlm. 181–184. https://www-i6.informatik.rwth-aachen.de/publications/singlebibtex.php?id=951 [dicek: bibtex].
- Chen, S. F. & Goodman, J. (1999). An empirical study of smoothing techniques for language modeling. *Computer Speech and Language* 13(4):359–394 (DBLP: 359–393); laporan teknis TR-10-98 Harvard (1998) https://dash.harvard.edu/handle/1/25104739 (dari hasil pencarian, tidak dibuka).
- Church, K. W. & Gale, W. A. (1991). A comparison of the enhanced Good-Turing and deleted estimation methods for estimating probabilities of English bigrams. *Computer Speech and Language* 5:19–54 (dikutip dari SLP3 Lampiran C).
- Ney, H., Essen, U. & Kneser, R. (1994). On structuring probabilistic dependencies in stochastic language modelling. *Computer Speech and Language* 8:1–38 (dikutip dari SLP3 Lampiran C).
- Heafield, K., Pouzyrevsky, I., Clark, J. H. & Koehn, P. (2013). Scalable modified Kneser-Ney language model estimation. ACL (dikutip dari SLP3 Lampiran C).
- Zipf, G. K. (1949). *Human Behavior and the Principle of Least Effort*. Addison-Wesley (dikutip Shannon 1951 hlm. 53).
- Bengio, Y., Ducharme, R., Vincent, P. & Jauvin, C. (2003). A Neural Probabilistic Language Model. *JMLR* 3:1137–1155. https://www.jmlr.org/papers/volume3/bengio03a/bengio03a.pdf [dicek].
- Cover, T. M. & Thomas, J. A. (1991). *Elements of Information Theory*. Wiley, bab 2 (dikutip SLP3 bab 3; edisi lain tidak dicek).
- Delétang, G., Ruoss, A., Duquenne, P.-A., Catt, E., dkk. (2023). Language Modeling Is Compression. https://arxiv.org/abs/2309.10668 [dicek].
- Liu, J., Min, S., Zettlemoyer, L., Choi, Y., dkk. (2024). Infini-gram: Scaling Unbounded n-gram Language Models to a Trillion Tokens. https://arxiv.org/abs/2401.17377 [dicek].
- Xu, H., Liu, J., Choi, Y., Smith, N. A., dkk. (2025). Infini-gram mini: Exact n-gram Search at the Internet Scale with FM-Index. https://arxiv.org/abs/2506.12229 [dicek].
- Liu, J., Blanton, T., Elazar, Y., Min, S., dkk. (2025). OLMoTrace: Tracing Language Model Outputs Back to Trillions of Training Tokens. ACL 2025 demo. https://arxiv.org/abs/2504.07096 [dicek].

**Dokumen hukum dan data.**
- Undang-Undang RI No. 28 Tahun 2014 tentang Hak Cipta, batang tubuh https://peraturan.go.id/files/uu28-2014bt.pdf [dicek: Pasal 42] dan penjelasan https://peraturan.go.id/files/uu28-2014pjl.pdf [dicek].
- `config.json` GPT-2: https://huggingface.co/openai-community/gpt2/raw/main/config.json [dicek: vocab_size 50257].

**Dokumentasi.**
- https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.cross_entropy.html [dicek]
- https://docs.pytorch.org/docs/stable/generated/torch.softmax.html [dicek]
- https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.log_softmax.html [dicek]
- https://docs.pytorch.org/docs/stable/generated/torch.logsumexp.html [dicek]
- https://docs.pytorch.org/docs/stable/generated/torch.multinomial.html [dicek]
- https://docs.pytorch.org/docs/stable/distributions.html [dicek]
- https://docs.python.org/3/library/collections.html [dicek]
- https://www.nltk.org/api/nltk.lm.models.html [dicek; perilaku diambil dari kode sumber terpasang 3.10.4]

**Cara membaca paper terpenting.**
- *Shannon 1948, §1–§7 saja.* Baca §3 (hlm. 388) untuk contoh aproksimasi dan cara membuatnya (membuka buku di halaman acak), lalu bagian entropy dan redundansi (hlm. 399). Lewati teorema kanal kontinu di bagian belakang. Fokus: proses Markov sebagai model sumber teks dan entropy sebagai laju informasi.
- *Shannon 1951 (15 halaman).* Baca hlm. 50–54 (F_N dari tabel huruf, F_word lewat Zipf) dan contoh eksperimen tebak; tabel batas di hlm. 64. Bagian pembuktian batas bawah (hlm. 60–63) boleh dilewati pemula. Perhatikan bahwa angka F₃ = 3,3 memakai koreksi kasar trigram lintas kata.
- *SLP3 bab 3 + Lampiran C.* Bab 3 adalah bacaan utama pembaca: MLE bigram, evaluasi dan perplexity (§3.2–3.3), sampling (§3.4), smoothing/interpolasi/backoff (§3.6), hubungan perplexity–entropy (§3.7). Lampiran C (4 halaman) cukup untuk KN; cocokkan persamaan C.7–C.11 dengan contoh tangan §2.8.
- *Chen & Goodman 1999.* Rujukan lanjut: bacalah bagian ringkasan hasil untuk melihat bahwa varian KN konsisten terbaik di berbagai ukuran data dan orde; jangan mencoba mereproduksi semua eksperimen.
- *Bengio dkk. 2003, §1.* Dua halaman pendahuluan merumuskan kutukan dimensi n-gram dan ide representasi terdistribusi; ini jembatan langsung ke M07 dan M08.

## 14. Glosarium modul

- **Language model**: distribusi peluang atas barisan token; dalam praktik difaktorkan sebagai peluang token berikutnya diberi token sebelumnya.
- **Probabilitas bersyarat**: \(P(b \mid a) = P(a,b)/P(a)\); peluang b bila a diketahui terjadi.
- **Chain rule probabilitas**: \(P(w_1..w_n) = \prod_t P(w_t \mid w_{<t})\); identitas yang selalu benar, dasar faktorisasi autoregresif.
- **Likelihood**: peluang data yang teramati sebagai fungsi parameter model.
- **Negative log-likelihood**: \(-\sum\log q(\text{data})\); yang diminimalkan saat training; rata-rata per token = cross-entropy.
- **Maximum likelihood estimation**: memilih parameter yang memaksimalkan likelihood; untuk distribusi kategorikal hasilnya frekuensi relatif.
- **Entropy**: \(H(p) = -\sum p\log p\); kejutan rata-rata = panjang kode rata-rata minimum.
- **Cross-entropy**: \(H(p,q) = -\sum p\log q\); biaya rata-rata bila data dari p dikodekan dengan model q; loss standar LM.
- **KL divergence**: \(D_{KL}(p\Vert q) = H(p,q) - H(p) \ge 0\); kelebihan biaya karena memakai q; tidak simetris, bukan jarak.
- **Perplexity**: \(2^{\text{CE(bit)}} = e^{\text{CE(nat)}}\); jumlah pilihan efektif; model seragam atas V simbol memberi V.
- **Bits per character**: total bit (−log₂ peluang) dibagi jumlah karakter; ukuran yang tidak bergantung tokenizer token.
- **Logit**: skor sebelum softmax; log-peluang yang belum dinormalisasi.
- **Softmax**: \(e^{z_i}/\sum_j e^{z_j}\); mengubah logit menjadi distribusi.
- **Temperature**: pembagi logit sebelum softmax; T < 1 menajamkan, T > 1 meratakan; tidak menambah pengetahuan.
- **N-gram**: barisan n token berurutan; LM n-gram memprediksi token dari n−1 token sebelumnya.
- **Markov assumption**: anggapan bahwa token berikutnya hanya bergantung pada sejumlah terbatas token terakhir.
- **Smoothing**: memindahkan sebagian massa peluang ke kejadian yang tidak terlihat agar tidak ada peluang nol.
- **Kneser–Ney**: smoothing berbasis absolute discounting yang memakai continuation probability (jumlah konteks berbeda) untuk orde lebih rendah.
- **Hukum Zipf**: frekuensi kata berperingkat r kira-kira sebanding \(1/r^{s}\) dengan s ≈ 1; menghasilkan ekor panjang kata jarang.
- **Autoregresif**: membangkitkan atau memodelkan barisan satu token demi satu token, tiap token dikondisikan pada token sebelumnya.

Istilah tambahan (tidak dimiliki modul lain menurut `OWNERSHIP.md`, dipakai di halaman tanpa entri glosarium resmi): **surprisal** (−log p satu kejadian), **entropy rate** (entropy per token sumber; lantai perplexity), **continuation probability** (peluang kata sebagai lanjutan baru), **add-k / Laplace smoothing**, **interpolasi** dan **backoff**, **absolute discounting**, **log-sum-exp**, **hapax legomenon** (kata yang muncul sekali), **nat** dan **bit** (satuan informasi berbasis e dan 2).

## 15. Catatan ketidakpastian & koreksi

**Koreksi dan catatan terhadap spesifikasi M03.**
1. *Kneser–Ney di SLP3.* Spesifikasi merujuk "bab N-gram Language Models" untuk KN. Pada rilis 19 Agustus 2026, bab 3 tetap "N-gram Language Models" (perplexity, sampling, smoothing, interpolasi, backoff, hubungan dengan entropy), tetapi Kneser–Ney ada di **Lampiran C** (web saja). Rujuk keduanya.
2. *Bahasa Mini kurang terdefinisi di FOUNDATION-SPEC §4.* Tidak ditetapkan: peluang lokasi di T1, preposisi per kata kerja di T2, kelas subjek per kata kerja, apakah "itu" opsional FN boleh bertemu "itu" templat di T3 ("itu itu"), daftar kerja-yang-cocok di T4, bobot tiga bentuk T5, distribusi pasangan T6, apakah rina/joko muncul di templat non-fakta, seed dunia, dan urutan pengambilan RNG. Usulan lengkap di §3B. **Semua angka Bahasa Mini di catatan ini (lantai 2,9211, F_n, PPL n-gram, vektor uji lab) hanya berlaku untuk usulan itu**; bila Fase 0B memilih nilai lain, angka harus dihitung ulang dengan `bahasa_mini.py` final.
3. *Jumlah token.* "Sekitar 90 token" → persis 88 (84 kata + `.` `?` `<s>` `</s>`); sembilan token tidak pernah muncul di korpus T1–T6.
4. *`entropyRate()`.* Spesifikasi menghitungnya dari rata-rata surprisal 20.000 kalimat. Karena bahasa terbatas (120.377 kalimat), nilai eksak bisa dihitung dengan enumerasi; MC 20.000 kalimat meleset +0,014% sampai +0,51% tergantung seed. Usulan: simpan nilai eksak praterhitung, tampilkan MC sebagai ilustrasi.
5. *`lab-prediksi-berikutnya` orde 1–4.* Dengan orde 1–4, T4 (menyalin benda setelah "dia melihat") belum bisa (perlu orde 5), T6 dan T3 perlu orde 6–7. Usulan: izinkan orde 5 (opsional) agar pembaca melihat satu ketergantungan "terselesaikan" sementara dua lainnya tetap gagal.
6. *Aset teks.* JSON spesifikasi `"assets": []`, padahal `lab-shannon-ngram` dan `lab-zipf` butuh teks Indonesia bawaan. Usulan: aset satu-pemakai `teks-uu28-2014` (±110 KB, builder M03 membuat dari resep §7.4, dengan `NOTICE.md` berisi teks atribusi), atau dimasukkan ke `data.js` modul.
7. *Bahasa Mini bukan Zipfian* (77 tipe, kemiringan −0,76). Lab Zipf sebaiknya default ke teks UU, dengan Bahasa Mini sebagai pembanding.

**Yang belum bisa diverifikasi atau perlu perhatian.**
- Halaman akhir Chen & Goodman: PDF terbitan menulis 359–394, DBLP 359–393 (dari hasil pencarian; PDF tidak dibuka).
- Venue "Language Modeling Is Compression" (sering dikutip ICLR 2024) tidak dicek; dikutip sebagai arXiv saja. Venue infini-gram tidak dicek.
- Isi video 3Blue1Brown `LPZh9BOjkQs` tentang prediksi kata berikutnya berasal dari ingatan; deskripsinya hanya menyebut pengantar LLM. Transkrip tidak bisa diambil alat.
- Cover & Thomas: hanya edisi 1991 yang dicek (lewat daftar pustaka SLP3).
- Perilaku `torch.multinomial` tanpa pengembalian dengan elemen nol diamati di torch 2.16.0 CPU; bisa berbeda di versi atau backend lain.
- Distribusi pasangan T6 dalam corpus(20000, 1) bervariasi 18–51 per pasangan (harapan ±36); ini galat sampel biasa, tetapi membuat KL per awalan T6 pada orde 4–5 sedikit lebih buruk dari orde 3.
- Teks UU adalah genre hukum yang repetitif ("cukup jelas" 189 kali); hasil Zipf dan sampel n-gram mencerminkan genre itu. Tafsir Pasal 42 sebagai dasar menyertakan teks adalah bacaan riset atas bunyi pasal, bukan nasihat hukum.
- Tidak ada konflik dengan `_swarm/FACTS.md`. Tidak memakai fakta dari catatan pramuka tanpa membuka sumber primernya (Pasal 42 dicek di PDF resmi; ID video dicek ulang).

### Log verifikasi (24 December 2026)

Verifikator independen; skrip dan unduhan di `.work/scratch/verifikasi-M03/` (PDF primer diunduh ulang, angka dihitung ulang dengan kode sendiri). Putusan: **benar** / **salah** / **belum terverifikasi**.

| klaim | putusan | sumber | perubahan |
|---|---|---|---|
| Versi terpasang torch 2.16.0+cpu, numpy 2.5.5, nltk 3.10.4, Python 3.12.10 | benar | introspeksi `.work/venv` | — |
| Signature `torch.softmax`, `torch.logsumexp`, `torch.multinomial` (baris pertama docstring), `F.cross_entropy`, `F.softmax`/`F.log_softmax`, `Categorical.__init__`, `Counter` (+`most_common`, `update`, `total`) | benar | `inspect.signature`/docstring di torch 2.16.0, Python 3.12.10 | — |
| `torch.softmax`/`torch.log_softmax` tanpa `dim` → TypeError; `F.softmax` hanya peringatan; `torch.log_softmax.__doc__` = None; halaman dok `torch.log_softmax` 404, tujuh URL dok lain 200 | benar | dijalankan + curl | — |
| `torch.multinomial([1,1,0], 3)` tanpa pengembalian tidak error | benar, tetapi urutan keluaran acak: verifikator memperoleh [0, 1, 2], catatan menulis [1, 0, 2] seolah pasti | dijalankan | §4.4: kalimat diubah menjadi "urutan acak" |
| Frekuensi multinomial seed 42 = [0,4961; 0,25; 0,1267; 0,1272]; `Categorical` entropy 1,213008, perplexity 3,363586, normalisasi `probs`, ValueError untuk probs negatif | benar | dijalankan | — |
| `F.cross_entropy`: none/mean/sum, `ignore_index` 0,310438, `label_smoothing` 0,410308, jebakan input probabilitas 0,722870, gradien \(p-y\) | benar | dijalankan | — |
| Contoh 4 simbol (bit dan nat), PPL 3,363586 / 3,7796; segitiga Bernoulli 2,5359 > 0,5310 + 0,7370 | benar | NumPy | — |
| Softmax T = 0,1/0,5/1/2/10; log-sum-exp empat vektor; ambang `exp` 88,7228 / 709,7827; `log(softmax)` vs `log_softmax` pada [0, 120] | benar | NumPy + torch | — |
| ln V untuk V = 4/27/87/512/50.257; 50.257³ ≈ 1,27 × 10¹⁴; NLL contoh MLE 12,7985/13,8629/13,2561 | benar | Python | — |
| KN korpus mini: bigram 0,35/0,05/0,15 (jumlah 1); trigram 0,825/0,5125/0,38125/0,45625; `padded_everygram_pipeline` 0,476103; `len(vocab)` 12; default `discount=0.1` | benar | NLTK 3.10.4, dijalankan ulang | — |
| Shannon 1951: tabel F₀…F_word 26/27 huruf; 11,82 bit/kata, peringkat 8.727, 4,5 huruf/kata (hlm. 53); contoh tebak (hlm. 54); batas N = 1/15/100 (hlm. 64); redundansi ±75% (abstrak) | benar | PDF shannon1951prediction.pdf | — |
| Shannon 1948: enam aproksimasi dan kalimat "twice the range" di hlm. 388; redundansi ±50% (±8 huruf) di hlm. 399 | benar | teks djvu archive.org bstj27-3-379 (penanda halaman 388/389, 399) | — |
| SLP3 rilis 19 Agustus 2026; judul bab 3/7/8/10/14; Lampiran C "Kneser-Ney Smoothing" hanya di web | benar | web.stanford.edu/~jurafsky/slp3/ | — |
| SLP3 bab 3: WSJ 38 juta / 1,5 juta kata, PPL 962/170/109; catatan kaki 2 (`</s>` dihitung, `<s>` tidak) di §3.3; contoh warna 1,89 | benar | 3.pdf (draf 19 Agu 2026) | — |
| SLP3 Lampiran C: Church & Gale (22 juta kata AP; 0,448 … 8,26); d = n₁/(n₁+2n₂) (C.2); persamaan C.6–C.11; modified KN d₁, d₂, d₃₊ | benar | C.pdf | — |
| Bunyi Pasal 42 UU 28/2014 | benar | PDF resmi peraturan.go.id uu28-2014bt.pdf (diunduh ulang) | — |
| Statistik Zipf UU: N 14.327, V 1.547, kemiringan −1,2131/−1,1690/−1,2267, cakupan 0,6192/0,9618, hapax 633, sepuluh kata teratas, n-gram kata unik 1.547/6.404/9.218/10.738/11.702 | benar | dihitung ulang pada teks bersih acuan riset | — |
| Ukuran teks bersih 110.164 byte | benar untuk akhir baris LF (berkas acuan di Windows 110.166 byte karena 2 CRLF) | dihitung ulang | — |
| Frasa "cukup jelas" 191 kali | salah: frasa muncul 189 kali; kata "cukup" sendiri 191 kali (angka di top20 sidecar adalah hitungan kata) | regex + bigram token pada teks bersih | §2.9 dan §15 diperbaiki |
| n-gram karakter UU unik 373/2.311/6.681/12.440/18.893 | benar hanya bila non-huruf dihapus tanpa diganti spasi; mengganti dengan spasi memberi 366/2.294/6.647/12.393/18.835 | dihitung ulang | resep tokenisasi dan vektor uji 4 di §7.4 diperjelas |
| infini-gram (2401.17377): v1 30 Jan 2024, v4 7 Apr 2025; 5 triliun token; suffix array; akurasi 47%; penulis | benar | abstrak arXiv | — |
| infini-gram mini (2506.12229): v1 13 Jun 2025, v5 6 Jan 2026; indeks 44%; 83 TB dalam 99 hari, 1 node 128 vCPU; kontaminasi hingga 74,2% (GSM8K); penulis | benar | abstrak arXiv | — |
| OLMoTrace (2504.07096): 9 Apr 2025, v2 8 Jul 2025; ACL 2025 demo track; penulis | benar | halaman abs arXiv | — |
| Delétang dkk. (2309.10668): 43,4% / 16,4% vs PNG 58,5% / FLAC 30,3% | benar | abstrak arXiv | — |
| GPT-2 `vocab_size` 50.257 | benar | config.json openai-community/gpt2 | — |
| Bengio dkk. 2003, JMLR 3:1137–1155; 100000¹⁰ − 1 = 10⁵⁰ − 1 parameter bebas | benar | PDF JMLR | — |
| Kneser & Ney 1995 ICASSP hlm. 181–184 (Detroit); Ney, Essen & Kneser 1994; Heafield dkk. 2013 | benar | bibtex RWTH; daftar pustaka SLP3 Lampiran C | — |
| Delapan ID video (judul, kanal, durasi, tanggal); deskripsi 3B1B menyebut Computer History Museum; trek caption `id` | benar | `tools/yt-verify.mjs`, 24 Des 2026 | — |
| Vocabulary tokenizer model 260K = 512 | benar, konsisten dengan FACTS | `_swarm/FACTS.md` | — |
| Bahasa Mini: 84 kata + 4 simbol = 88 token; 9 token tak terpakai; 25 anak akar; peluang 6 kalimat contoh dan P(· \| budi membeli) dihitung tangan dari parameter §3B; konsistensi aritmetika rate 1,071977 → PPL 2,921149, 0,346570 bit/karakter, PPL dari F_n | benar | FOUNDATION-SPEC §4 + Python | — |
| "H(S) setara ±2.056 kalimat seragam" | salah: 2^11,007359 ≈ 2.058,5 | Python | §3B diperbaiki |
| Enumerasi penuh Bahasa Mini (120.377 kalimat, F_n, PPL n-gram terestimasi, sampel valid/salinan, KL per awalan) | belum terverifikasi secara independen; hanya keluaran demo `ngram_lm.py` korpus mini yang direproduksi (inf / 5,3924 / 3,7199) | — | tetap; angka berlaku hanya untuk usulan §3B |

### Fakta lintas modul
- Shannon (1948) memuat enam aproksimasi bahasa Inggris (huruf orde 0–3, kata orde 1–2) dengan alfabet 27 simbol di BSTJ vol. 27 hlm. 388; redundansi ±50% untuk struktur ±8 huruf di hlm. 399 — scan archive.org bstj27-3-379, dicek 2026-12-24
- Shannon (1951, BSTJ 30:50–64): F₀/F₁/F₂/F₃/F_word = 4,70/4,14/3,56/3,3/2,62 bit per huruf (26 huruf) dan 4,76/4,03/3,32/3,1/2,14 (27 simbol); batas eksperimen pada N = 100: 0,6–1,3 bit per huruf, redundansi ±75% — PDF shannon1951prediction.pdf, dicek 2026-12-24
- SLP3 (Jurafsky & Martin) rilis terbaru 19 Agustus 2026: bab 3 "N-gram Language Models", Kneser–Ney di Lampiran C (web), bab 7 "Transformers and Pretraining", bab 8 "Post-training", bab 10 "Interpretability", bab 14 "RNNs and LSTMs" — web.stanford.edu/~jurafsky/slp3/, dicek 2026-12-24
- SLP3 bab 3: PPL WSJ (latih 38 juta kata, uji 1,5 juta) unigram 962, bigram 170, trigram 109 — 3.pdf draf 19 Agu 2026, dicek 2026-12-24
- torch 2.16.0: `F.cross_entropy(input, target, weight=None, size_average=None, ignore_index=-100, reduce=None, reduction='mean', label_smoothing=0.0)`; input = logit; memberi probabilitas tidak error tetapi salah — introspeksi venv proyek, 2026-12-24
- torch 2.16.0: `torch.softmax` tanpa `dim` → TypeError, `F.softmax` tanpa `dim` hanya peringatan deprecation; `torch.log_softmax` tidak punya docstring/halaman dok sendiri (pakai dok `torch.nn.functional.log_softmax`) — introspeksi + cek HTTP, 2026-12-24
- torch 2.16.0 CPU: `torch.multinomial(torch.tensor([1.,1.,0.]), 3)` (tanpa pengembalian) tidak error dan mengembalikan indeks berbobot 0 — dijalankan, 2026-12-24
- torch 2.16.0: `torch.distributions.Categorical` punya `perplexity()` = exp(entropy()); `probs` dinormalisasi otomatis; validasi argumen aktif secara default — introspeksi, 2026-12-24
- nltk 3.10.4: `KneserNeyInterpolated` default `discount=0.1`; dasar rekursi = continuation probability tanpa interpolasi seragam; `padded_everygram_pipeline(n)` menambah n−1 `</s>` — kode sumber terpasang, 2026-12-24
- Vocab GPT-2 = 50.257 (`config.json` openai-community/gpt2), jadi loss awal model acak ≈ ln 50.257 = 10,825 nat — dicek 2026-12-24
- Pasal 42 UU 28/2014: "Tidak ada Hak Cipta atas hasil karya berupa: a. hasil rapat terbuka lembaga negara; b. peraturan perundang-undangan; c. pidato kenegaraan atau pidato pejabat pemerintah; d. putusan pengadilan atau penetapan hakim; dan e. kitab suci atau simbol keagamaan." — PDF resmi peraturan.go.id/files/uu28-2014bt.pdf, dicek 2026-12-24
- Teks UU 28/2014 (batang tubuh + penjelasan) setelah dibersihkan: 110.164 byte, 14.327 token kata, 1.547 tipe; kemiringan Zipf −1,21; 100 kata teratas menutup 61,9% token — dihitung, 2026-12-24
- Bahasa Mini v1-usulan-R03 (parameter §3B, seed dunia 1948): 120.377 kalimat, entropy rate eksak 1,071977 nat/token, PPL lantai 2,9211; berlaku hanya bila usulan diadopsi di Fase 0B — dihitung, 2026-12-24
- Bengio dkk. (2003, JMLR 3:1137–1155): 10 kata dengan V = 100.000 → hingga \(10^{50}-1\) parameter bebas (kutukan dimensi n-gram) — PDF JMLR, dicek 2026-12-24
- infini-gram (arXiv 2401.17377): ∞-gram di atas 5 triliun token, suffix array, akurasi token berikutnya 47%; infini-gram mini (arXiv 2506.12229): FM-index 44% ukuran korpus, 83 TB terindeks, kontaminasi hingga 74,2% (GSM8K); OLMoTrace (arXiv 2504.07096, ACL 2025 demo) — abstrak arXiv, dicek 2026-12-24
