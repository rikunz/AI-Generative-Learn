# R26 — Decoding, Sampling & Structured Output
> Riset swarm • Tanggal: 2026-12-24 • Modul: modules/m26-decoding-sampling/ • Status: final

## 0. Ringkasan untuk builder

1. **Decoding adalah algoritma di luar model.** Model 260K hanya mengeluarkan vektor logit \(z\in\mathbb{R}^{512}\) per langkah. Yang menulis teks adalah kebijakan pemilihan. Bukti nyata [dijalankan]: prompt "Once upon a time", seed 1–5, 30 langkah. Pada T = 0,3 kelimanya hampir identik (", there was a little girl named Lily. She loved to play outs…"). Pada T = 1,0 muncul lima cerita berbeda. Pada T = 2,0 hasilnya kacau (", rou one every day. This mh roul wasn alre…"). Bobotnya sama, hanya aturan pilihnya berubah. Ini *aha moment* `lab-sampling-playground`.
2. **Urutan prosesor tidak universal.** Di transformers 5.27.1 (introspeksi `GenerationMixin._get_logits_processor`) urutannya: `sequence_bias` → `repetition_penalty` → `no_repeat_ngram` → `bad_words` → panjang minimum → `prefix_allowed_tokens_fn` → forced BOS/EOS → suppress. Lalu, **hanya bila `do_sample=True`**: temperature → top-h → top-k → top-p → min-p → typical → epsilon → eta. Sesudah blok itu, **tanpa syarat `do_sample`**, menyusul watermark (bila `watermarking_config` diisi) dan `LogitNormalization` (bila `renormalize_logits=True`, selalu paling akhir). Daftar lengkapnya juga memuat CFG (`guidance_scale`) di paling depan serta prosesor khusus encoder-decoder, `exponential_decay_length_penalty`, dan `begin_suppress_tokens`; semuanya mati secara default [introspeksi ulang verifikator]. llama.cpp memakai urutan bawaan `penalties;dry;top_n_sigma;top_k;typ_p;top_p;min_p;xtc;temperature`: **temperature paling akhir**. Konfigurasi yang sama bisa memberi distribusi berbeda di dua mesin.
3. **Contoh 8 token wajib** (logit top-8 nyata "Lily and Ben were", dibulatkan 2 desimal). T = 0,7, lalu top-k 5, lalu top-p 0,8, menyisakan " play" 0,6961 dan " t" 0,3039. Hasil ini identik dengan `TemperatureLogitsWarper`, `TopKLogitsWarper`, dan `TopPLogitsWarper` (selisih maks 5,1·10⁻⁸). Bila top-p dijalankan sebelum temperature, yang tersisa 4 token. Urutan mengubah hasil.
4. **Min-p menyesuaikan diri dengan bentuk distribusi.** Pada prompt tajam (p_max 0,9688) min-p 0,1 menyisakan 1 token. Pada prompt datar (p_max 0,3593) ia menyisakan 5 token. Pada T = 1,5 dan prompt datar, top-p 0,9 menyisakan 32 token, sedangkan min-p 0,1 hanya 10. Inilah alasan min-p populer untuk temperature tinggi.
5. **Jebakan default transformers v5.** `GenerationConfig()` kosong (semua `None`). Nilai efektif diambil dari `_get_default_generation_params()`: `do_sample=False`, `max_length=20`, `temperature=1.0`, **`top_k=50`**, `top_p=1.0`. Jadi `do_sample=True` tanpa `top_k` diam-diam memotong ke 50 token. Ini terukur: 50 entri hingga di `scores[0]`. Tanpa `max_new_tokens`, `generate` memakai "model-agnostic default `max_length`" sebesar panjang prompt + 20 (prompt 7 token → 27) dan memberi UserWarning. Default llama.cpp lain lagi: temp 0,80, top-k 40, top-p 0,95, min-p 0,05.
6. **Penalti pengulangan memutus lingkaran, tetapi merusak bila berlebihan.** Prompt `Lily said, "I like it. I like it. I like it.` membuat greedy 260K mengulang "They did not know what to do." tiga kali. Penalti 1,1–1,3 memutusnya, sedangkan 1,5–2,0 membuat teks rusak ("separat all the pretending than her mommy…"). Nama yang memang harus diulang ikut tertekan: p(" B" untuk "Ben") = 0,8386 → 0,0897 (penalti 1,3) → 0,0009 (penalti 2,0).
7. **Constrained decoding = automaton + mask.** Di tiap langkah, token yang membuat automaton mati diberi logit \(-\infty\), lalu sisanya dinormalkan ulang. Pada 260K, kekangan tanggal menghasilkan `30-05-2000`. Hasil ini sama persis dari DFA tulis tangan dan dari **xgrammar 0.2.9** (`xgr.contrib.hf.LogitsProcessor`) [dijalankan]. Massa peluang yang tersisa di tiap langkah hampir nol: model tidak "mau" menulis tanggal, tetapi formatnya tetap terpaksa benar.
8. **Format sah ≠ isi benar.** Kekangan JSON pada prompt "Lily was five years old. Her data:" menghasilkan `{"nama": "Yes", "umur": 30}`. JSON-nya sah, isinya salah dua-duanya.
9. **Tokenisasi non-kanonik.** Kekangan pilihan tertutup menghasilkan " green." lewat token `' g' 'r' 'e' 'e' 'n' '.'`, bukan pemecahan kanonik `' g' 're' 'en'`. Massa token sah di langkah ketiga hanya 2·10⁻⁵. Kekangan bisa mendorong model keluar dari jalur tokenisasi yang ia pelajari. Ini jebakan nyata library structured output.
10. **Logprobs adalah alat ukur.** Kalimat "…a little girl named Lily." punya jumlah logprob −1,50 (PPL 1,105). Mengganti "girl" dengan "dog" memberi −8,81 (PPL 1,877): token " do" −3,84 dan " Lily" −4,02. Versi "purple car" memberi −16,46 (PPL 2,495). Ini jembatan ke kalibrasi di M30.
11. **Speculative decoding tidak mengubah distribusi.** Aturan terima \(\min(1, p/q)\) ditambah resampling dari \((p-q)_+\) menghasilkan tepat \(p\). Cek eksak V = 5: selisih maks 1,7·10⁻¹⁶. Uji Monte Carlo 200.000 token pada rantai Markov: selisih maks 0,0028. Greedy speculative pada 260K menghasilkan teks identik dengan greedy biasa.
12. **Draft n-gram lemah, jadi percepatannya kecil.** Draft bigram yang dihitung dari 19.997 token buatan 260K mencapai tingkat penerimaan ±0,28–0,34 (T = 1) dan ±0,39–0,41 (greedy). Hasilnya 1,50 dan 1,67 token per verifikasi untuk k = 4. Batas atasnya \(1/(1-\alpha)\approx\) 1,5–1,7×. Draft head/MTP pada model 2026 ada karena draft yang selaras dengan model besar adalah kuncinya.
13. **API frontier per 24 Des 2026 menyembunyikan tombol-tombol ini** (dinyatakan resmi):
    - OpenAI GPT-6 Astra (3 Sep 2026) tidak menerima `temperature`/`top_p` kustom maupun `logprobs`. Di keluarga GPT-6.x tombol itu hanya boleh dipakai saat reasoning effort `none`.
    - Anthropic menolak parameter sampling non-default sejak Claude Opus 4.7 (16 Apr 2026). Panduan Opus 5.6 bahkan menyebut error 400 bisa muncul "even at the default value". Python SDK v1.0 (20 Agu 2026) menghapus parameternya. Sejak API version `2026-10-21` (21 Okt 2026), request yang mengirim ketiganya → 400 di semua model, bahkan pada nilai default; SDK mayor baru mengirim versi ini secara default.
    - Google men-*deprecate* `temperature`/`top_p`/`top_k` sejak 21 Jul 2026. Nilai dalam rentang **diabaikan diam-diam (HTTP 200)**, sedangkan `top_k` → 400.
    - Prefill ditolak di Anthropic dan Gemini.
    - Pengganti yang ditawarkan: structured outputs dan **Decisions API** bertipe (OpenAI GA 22 Okt 2026, Google 11 Nov 2026).
14. **Determinisme:** sumber utama variasi pada T = 0 adalah *batch variance*, bukan sekadar "GPU paralel". Di mesin ini, perkalian matriks CPU torch 2.16.0 untuk baris yang sama berbeda 9,5·10⁻⁵ antara batch 1 dan batch 64. Thinking Machines (10 Sep 2025) melaporkan 80 completion unik dari 1.000 pada temperature 0, dan 1.000 identik setelah kernel *batch-invariant* dipakai.
15. **Lab paling bernilai:** `lab-sampling-playground` (rasa langsung) dan `lab-constrained` (format dijamin algoritma, isi tidak). `lab-speculative` wajib menampilkan percepatan sebagai **token per forward target**, bukan waktu jam dinding. Di browser, verifikasi k token butuh kira-kira k kali komputasi, sedangkan di GPU decode dibatasi bandwidth memori.
16. **Jebakan terbesar builder:**
    - (a) RNG JavaScript tidak akan mereplikasi `torch.multinomial`. Paritas didefinisikan lewat mulberry32 + aturan `pick` di §7, dengan vektor uji.
    - (b) T = 0 harus jadi cabang argmax, bukan pembagian dengan nol.
    - (c) top-k menyimpan token seri di batas.
    - (d) Semantik top-p transformers memakai kumulatif menaik dan selalu menyisakan ≥ 1 token.
    - (e) Kekangan harus menangani token byte (`<0x7B>` untuk `{`) dan spasi dummy tokenizer llama2.c.
    - (f) Klaim API selalu disertai tanggal.

## 1. Urutan pengajaran yang direkomendasikan

| # | Anchor | Isi | Lab / gambar | Menit |
|---|---|---|---|---|
| 1 | `s-dari-logit` | Logit → softmax → pilihan; decoding sebagai kebijakan \(\pi(x_t\mid z_t,\text{riwayat})\); dua distribusi nyata (tajam vs datar); pipeline prosesor | G1, pembuka `lab-sampling-playground` | 15 |
| 2 | `s-greedy-beam` | Greedy, beam search, hitungan jalur \(V^n\) vs \(n\,b\,V\), degenerasi teks, kapan beam masih dipakai | `lab-pohon-generasi-3d` | 20 |
| 3 | `s-sampling` | Temperature (tautan M03), top-k, top-p, min-p; contoh 8 token; urutan; pengaturan umum | G2, `lab-sampling-playground` | 30 |
| 4 | `s-penalti` | Repetition/frequency/presence penalty, no-repeat n-gram, logit bias, stop sequence | `lab-penalti` | 15 |
| 5 | `s-structured` | Mode JSON, JSON Schema, grammar; automaton → mask token; tokenisasi non-kanonik; library aktif; batasnya | G3, `lab-constrained` | 25 |
| 6 | `s-logprobs` | Membaca, menjumlah, perplexity, sinyal keyakinan; `output_scores` vs `output_logits` (jembatan M30) | (readout di playground) | 12 |
| 7 | `s-speculative` | Algoritma, bukti kesetaraan, tingkat penerimaan, percepatan harapan; draft head, MTP, EAGLE | G4, `lab-speculative` | 25 |
| 8 | `s-api-2026` | Tombol yang hilang di OpenAI, Anthropic, Google, xAI; Decisions API; dampaknya bagi pengembang | G5 | 13 |
| 9 | `s-determinisme` | Seed, pembulatan float, batch variance, versi kernel; resep reproducible lokal | (demo angka) | 10 |

Total 165 menit. Ada satu usulan tambahan, yaitu kotak samping "Prefill dua arti" di `s-api-2026`. Kotak ini cukup menaut glosarium M22, karena prefill API dan fase prefill inferensi sering tertukar (R22 §15).

Batas cakupan dijaga ketat. Softmax dan temperature dasar ada di M03 (cukup satu kalimat dan tautan). Beam search dasar ada di M09: di sini fokusnya pada LLM dan hitungan jalur. Reasoning effort ada di M25, kalibrasi di M30, tool calling di M31, serta serving dan throughput speculative di sisi server di M39.

## 2. Penjelasan konsep inti

### 2.1 `s-dari-logit` — dari logit ke pilihan

**Intuisi.** Di setiap langkah, model menulis "lembar skor" untuk semua 512 token (model 260K) atau ±200 ribu token (model frontier). Model tidak memilih apa pun. Sepotong kode kecil di luar model, yaitu *decoder*, membaca lembar skor itu dan memutuskan token mana yang ditulis. Token itu ditempel ke konteks, lalu model dipanggil lagi.

**Definisi formal.** Pada langkah \(t\), model memberi logit \(z_t=f_\theta(x_{<t})\in\mathbb{R}^V\). Distribusi model adalah \(p_\theta(x\mid x_{<t})=\mathrm{softmax}(z_t)_x\). Kebijakan decoding \(\pi\) adalah fungsi (boleh acak) yang memetakan \((z_t, x_{<t}, \text{state RNG})\) ke satu token \(x_t\). Kebijakan modern disusun dari rantai **prosesor logit** \(g_1,\dots,g_m\) (tiap \(g_i:\mathbb{R}^V\to(\mathbb{R}\cup\{-\infty\})^V\)), lalu satu **pemilih**:

$$\tilde z_t = g_m(\cdots g_1(z_t;x_{<t})\cdots),\qquad x_t \sim \mathrm{softmax}(\tilde z_t)\ \ \text{atau}\ \ x_t=\arg\max_x \tilde z_{t,x}.$$

**Dua distribusi nyata** dari 260K (top-4, peluang penuh atas 512 token) [dijalankan]:

| Prompt | Token teratas (peluang) | Entropi |
|---|---|---|
| "Once upon a time" (ids `[1, 403, 407, 261, 378]`) | `,` 0,9688 · ` there` 0,0287 · ` in` 0,0003 · ` on` 0,0003 | 0,156 nat |
| "Lily and Ben were" (ids `[1, 317, 269, 368, 302, 382, 276]`) | ` play` 0,3593 · ` t` 0,2007 · ` friend` 0,0770 · ` g` 0,0689 | 2,406 nat |
| "Tom had a red ball" | `.` 0,6127 · ` named` 0,0799 · ` in` 0,0525 · ` with` 0,0480 | 1,712 nat |

Angka "Once upon a time" cocok dengan R01/R13 (`,` 0,9688; logit 17,7994). Pada distribusi tajam, semua kebijakan wajar memilih token yang sama. Perbedaan kebijakan baru terasa pada distribusi datar.

**Miskonsepsi.** "Model memilih kata." Yang benar: model memberi skor, decoder memilih. Ini juga menjelaskan mengapa satu model bisa terdengar membosankan atau kacau tanpa bobotnya berubah.

### 2.2 `s-greedy-beam` — greedy, beam, dan ukuran pohon

**Greedy decoding:** \(x_t=\arg\max_x p_\theta(x\mid x_{<t})\). Deterministik, murah, dan memaksimalkan peluang lokal, bukan peluang kalimat utuh.

**Beam search** menyimpan \(b\) prefiks dengan skor \(\sum_t\log p\) tertinggi. Tiap langkah, setiap prefiks diperluas ke semua \(V\) token. Dari \(b\cdot V\) kandidat dipilih \(b\) terbaik. Di transformers, skor akhir dibagi \(\text{panjang}^{\alpha}\) (`length_penalty`, default 1,0) agar kalimat panjang tidak selalu kalah. Dasar beam ada di M09. Di sini fokusnya pada LLM.

**Hitungan wajib: jumlah jalur.** Pencarian menyeluruh untuk \(n\) token harus menilai semua barisan:

$$N_{\text{menyeluruh}} = V^{n},\qquad N_{\text{beam}}^{\text{dinilai}} = n\cdot b\cdot V,\qquad N_{\text{beam}}^{\text{disimpan}} = b .$$

Untuk V = 512 dan n = 10: \(512^{10}\approx1{,}24\cdot10^{27}\) barisan, sedangkan beam b = 3 hanya menilai 3 · 512 · 10 = 15.360 kandidat dan menyimpan 3 jalur. Pada vocabulary ±200 ribu token, \(V^{10}\approx10^{53}\). Pencarian menyeluruh mustahil, jadi semua decoder adalah heuristik.

**Contoh nyata** [dijalankan, 10 langkah]:

| Prompt | Greedy (jumlah log p) | Beam b = 3 teratas | Beam b = 5 teratas |
|---|---|---|---|
| "Once upon a time" | ", there was a little girl named Lily" (−1,158) | sama (−1,158) | sama |
| "Lily and Ben were" | " playing in the park. They li" (−3,796) | " twins who liked to" (−3,275) | sama dengan b = 3 |

Pada prompt datar, beam menemukan barisan yang lebih mungkin daripada greedy. Itu memang tugasnya.

**Degenerasi teks.** Holtzman dkk. (2019, arXiv 1904.09751) menunjukkan bahwa decoding yang memaksimalkan peluang (greedy, beam) cenderung menghasilkan teks hambar dan berulang. Teks manusia juga tidak berada di puncak peluang model. Pada 260K, greedy 120 token dari `Lily said, "I like it. I like it. I like it.` jatuh ke lingkaran "They did not know what to do." tiga kali berturut-turut (§2.4).

**Kapan beam masih dipakai:** tugas dengan jawaban "benar" yang sempit dan keluaran pendek, misalnya terjemahan, ASR, ringkasan pendek, pemilihan kandidat, atau pencarian dengan kekangan. Untuk teks terbuka dan chat, sampling lebih disukai. Varian *diverse beam search* (Vijayakumar dkk., arXiv 1610.02424) mengatasi beam yang semua jalurnya mirip.

**Miskonsepsi.** "Beam selalu lebih baik karena mencari lebih banyak." Beam memang menemukan barisan berpeluang lebih tinggi, tetapi peluang tinggi ≠ teks yang baik untuk tugas terbuka.

### 2.3 `s-sampling` — temperature, top-k, top-p, min-p

Semua prosesor di bawah bekerja pada logit dan menandai token buang dengan \(-\infty\). Softmax akhir otomatis menormalkan ulang sisanya.

**Temperature** (dasarnya di M03): \(z\mapsto z/T\). T < 1 menajamkan distribusi, T > 1 meratakannya. T → 0 mendekati argmax. Di transformers 5.27.1, `TemperatureLogitsWarper(0.0)` melempar `ValueError` ("`temperature` (=0.0) has to be a strictly positive float…") [dijalankan]. Di kode kursus, T = 0 adalah cabang greedy.

**Top-k** (Fan, Lewis & Dauphin, 2018, arXiv 1805.04833, generasi cerita): simpan \(k\) logit terbesar.

$$\mathcal{V}^{(k)}=\{x : z_x \ge z_{(k)}\},\qquad z_{(k)}=\text{logit terbesar ke-}k.$$

Implementasi transformers 5.27.1 (`TopKLogitsWarper`) membuang `scores < topk(scores, k)[..., -1]`. Akibatnya **token yang seri dengan logit ke-k ikut disimpan** (bisa lebih dari k token).

**Top-p / nucleus** (Holtzman dkk., 2019): himpunan terkecil yang massanya ≥ p.

$$\mathcal{V}^{(p)}=\text{himpunan terkecil dengan}\ \sum_{x\in\mathcal{V}^{(p)}}p(x)\ \ge p .$$

Implementasi transformers: urutkan **menaik**, hitung kumulatif softmax, buang token dengan kumulatif ≤ 1 − p, lalu paksa simpan `min_tokens_to_keep` (default 1) token terbesar. Penurunan singkat: token ke-\(j\) (urutan menurun) disimpan ⇔ \(1-\sum_{i<j}p_i > 1-p\) ⇔ \(\sum_{i<j}p_i<p\). Jadi token yang "melewati" ambang p ikut disimpan. Itulah himpunan terkecil dengan massa ≥ p.

**Min-p** (Nguyen dkk., arXiv 2407.01082, "Turning Up the Heat: Min-p Sampling for Creative and Coherent LLM Outputs"): ambang relatif terhadap peluang tertinggi.

$$\mathcal{V}^{(\min p)}=\{x : p(x)\ \ge\ p_{\text{base}}\cdot \max_y p(y)\}.$$

Implementasi transformers (`MinPLogitsWarper`) menghitung softmax dari logit **yang sudah lewat prosesor sebelumnya**, termasuk temperature dan top-k/top-p bila aktif. Jadi \(\max p\) diukur relatif terhadap token yang tersisa. Komentar kode menyebut min-p sengaja diterapkan sesudah temperature, merujuk diskusi llama.cpp PR 3841.

**Hitungan wajib 1: 8 token melewati T, top-k, lalu top-p** [dijalankan; dicek dengan warper transformers]. Data: logit top-8 nyata 260K sesudah "Lily and Ben were", dibulatkan 2 desimal dan diperlakukan sebagai vocabulary 8 token.

| Token | ` play` | ` t` | ` friend` | ` g` | ` wa` | ` be` | ` a` | ` very` |
|---|---|---|---|---|---|---|---|---|
| logit z | 14,06 | 13,48 | 12,52 | 12,41 | 11,99 | 11,38 | 11,34 | 10,97 |
| p (T = 1) | 0,4401 | 0,2464 | 0,0943 | 0,0845 | 0,0555 | 0,0302 | 0,0290 | 0,0200 |
| z/T, T = 0,7 | 20,0857 | 19,2571 | 17,8857 | 17,7286 | 17,1286 | 16,2571 | 16,2000 | 15,6714 |
| p sesudah T | 0,5719 | 0,2497 | 0,0634 | 0,0542 | 0,0297 | 0,0124 | 0,0117 | 0,0069 |
| sesudah top-k 5 (renormal) | 0,5903 | 0,2578 | 0,0654 | 0,0559 | 0,0307 | 0 | 0 | 0 |
| sesudah top-p 0,8 (renormal) | **0,6961** | **0,3039** | 0 | 0 | 0 | 0 | 0 | 0 |

Langkah demi langkah:
1. **Softmax.** Kurangi maksimum: \(e^{0}, e^{-0{,}58}, e^{-1{,}54},\dots\) = 1; 0,5599; 0,2144; 0,1920; 0,1262; 0,0686; 0,0659; 0,0455. Jumlahnya 2,2725, jadi p(` play`) = 1/2,2725 = 0,4401.
2. **Temperature 0,7.** Selisih logit dikali 1/0,7 ≈ 1,4286. Misalnya \(e^{-0{,}58/0{,}7}=e^{-0{,}8286}=0{,}4367\), sehingga rasio ` t`/` play` turun dari 0,560 ke 0,437.
3. **Top-k 5.** Lima peluang teratas berjumlah 0,5719 + 0,2497 + 0,0634 + 0,0542 + 0,0297 = 0,9689. Renormalisasi: 0,5719/0,9689 = 0,5903.
4. **Top-p 0,8.** Kumulatif menurun 0,5903 → 0,8481. Token kedua sudah membuat massa ≥ 0,8, jadi tersisa 2 token. Renormalisasi: 0,5903/0,8481 = 0,6961 dan 0,2578/0,8481 = 0,3039.
5. **Pemeriksaan.** Rantai `[TemperatureLogitsWarper(0.7), TopKLogitsWarper(5), TopPLogitsWarper(0.8)]` pada tensor yang sama memberi [0,6961; 0,3039; 0; …]. Selisih maks dengan implementasi numpy 5,1·10⁻⁸ (float32).

**Urutan penting** [dijalankan]: bila top-p 0,8 dikenakan pada p (T = 1) lebih dulu, kumulatif menurunnya 0,4401 → 0,6864 → 0,7808 → 0,8653, jadi 4 token tersisa. Temperature 0,7 sesudahnya memberi [0,6090; 0,2659; 0,0675; 0,0577]. Hasilnya berbeda dari 2 token di atas. Itulah alasan G1 harus menggambar urutan prosesor.

**Hitungan wajib 2: min-p tajam vs datar** [dijalankan, distribusi penuh 512 token]:

| | "Once upon a time" (tajam) | "Lily and Ben were" (datar) |
|---|---|---|
| p_max | 0,9688 | 0,3593 |
| min-p 0,05 → ambang / tersisa | 0,0484 / 1 token | 0,0180 / 7 token |
| min-p 0,1 → ambang / tersisa | 0,0969 / 1 token | 0,0359 / 5 token |
| min-p 0,2 → ambang / tersisa | 0,1938 / 1 token | 0,0719 / 3 token |
| top-p 0,9 / 0,95 → tersisa | 1 / 1 | 16 / 23 |
| pada T = 1,5: min-p 0,1 vs top-p 0,9 | 1 vs 2 | **10 vs 32** |

Sesudah min-p 0,1 pada prompt datar, lima token tersisa dengan peluang renormal ` play` 0,4784, ` t` 0,2673, ` friend` 0,1026, ` g` 0,0917, dan ` wa` 0,0600. Pada temperature tinggi, top-p menyerap ekor panjang (32 token) karena distribusi rata. Ambang min-p ikut turun saat p_max turun, tetapi tetap memotong token yang jauh di bawah puncak.

**Pengaturan umum (bersumber):**
- Default llama.cpp: temp 0,80; top-k 40; top-p 0,95; min-p 0,05; repeat-penalty 1,00 (README `tools/cli`, dibaca 24 Des 2026).
- Default transformers 5.27.1: lihat §0 butir 5.
- Kartu model Qwen4-35B-A3B menyarankan T = 1,0, top-p 0,95, top-k 20 untuk mode thinking, serta T = 0,7, top-p 0,80, top-k 20, presence penalty 1,5 untuk mode non-thinking (dikutip dari R25, yang membaca kartu modelnya).
- *Aturan praktis:* T 0–0,3 untuk ekstraksi dan kode, 0,7–1,0 untuk chat. Satu pemotong (top-p *atau* min-p) biasanya cukup.

**Miskonsepsi.** "Temperature 0 membuat model selalu benar" (dibahas di §9). Contoh paling murah: greedy 260K dari "Once upon a time" tetap mengarang cerita, dan greedy pada prompt pengulangan masuk lingkaran.

### 2.4 `s-penalti` — penalti, logit bias, stop sequence

**Repetition penalty** (dikenalkan di CTRL, Keskar dkk., 2019, arXiv 1909.05858). Bentuk di transformers (`RepetitionPenaltyLogitsProcessor`), untuk setiap token yang **pernah muncul di konteks** (termasuk prompt, kecuali `prompt_ignore_length` diisi):

$$z_x \leftarrow \begin{cases} z_x/\theta & z_x>0\\ z_x\cdot\theta & z_x<0\end{cases}\qquad(\theta>1\ \text{menekan}).$$

Penalti ini multiplikatif dan tidak menghitung frekuensi: muncul sekali atau sepuluh kali, efeknya sama.

**Frequency dan presence penalty** (gaya API OpenAI dan mesin seperti vLLM/llama.cpp) bersifat aditif:

$$z_x \leftarrow z_x - c_x\,\alpha_{\text{freq}} - \mathbb{1}[c_x>0]\,\alpha_{\text{pres}},$$

dengan \(c_x\) = berapa kali \(x\) sudah muncul. transformers 5.27.1 **tidak** punya prosesor bawaan untuk keduanya (daftar 33 prosesor sudah diintrospeksi). Kode kursus menulisnya sendiri. Kerabat lain: `no_repeat_ngram_size` (melarang n-gram berulang secara keras), DRY di llama.cpp (`--dry-multiplier`, default 0 = mati), dan `repeat_last_n` di llama.cpp (default 64 token terakhir).

**Contoh nyata** [dijalankan, greedy 80 token sesudah prompt pengulangan]:

| Penalti | distinct-4 | Awal teks |
|---|---|---|
| 1,0 | 0,961 (120 token: 0,752, lingkaran "They did not know what to do." ×3) | "Lily was very excited to see the sun. She wanted to show her friends the sun…" |
| 1,1 | 0,987 | "Lily was very excited to see the birds and put on her favorite bird…" |
| 1,3 | 1,000 | "…put on her favorite collection. She went outside to play with her friends in the garden…" |
| 1,5 | 1,000 | "…separate the boy's house and put her arm into many candles…" |
| 2,0 | 1,000 | "…separat all the pretending than her mommy and daddy went outsides instand…" |
| freq 0,5 / pres 1,0 | 1,000 | teks wajar ("…see the birds and sing all day long…") |

**Logit sebelum dan sesudah penalti** (langkah pertama sesudah prompt): ` I` (sudah ada di konteks) berlogit 14,706 dengan p 0,2410. Dengan θ = 1,3 logitnya menjadi 14,706/1,3 = 11,312, dan ` I` keluar dari 6 besar. `"` naik dari 0,3731 ke 0,4879.

**Kata yang memang harus berulang.** Untuk "Lily and Ben were friends. One day, Lily and", peluang token ` B` (awal "Ben") adalah 0,8386 (θ = 1,0) → 0,5291 (1,1) → 0,0897 (1,3) → 0,0161 (1,5) → 0,0009 (2,0). Penalti tidak bisa membedakan pengulangan yang buruk dari nama tokoh yang wajib disebut lagi.

**Logit bias.** Tambahkan konstanta ke logit token tertentu: \(z_x\leftarrow z_x+b_x\). Dokumentasi lama OpenAI memakai rentang −100…100, dengan −100 praktis melarang. Rentang ini tidak dicek ulang untuk model 2026, dan statusnya di API frontier ditandai "?" di G5. Di transformers padanannya `sequence_bias` (`SequenceBiasLogitsProcessor`, bisa untuk barisan multi-token: bias hanya ditambahkan bila prefiksnya cocok). Larangan keras di transformers memakai `bad_words_ids` atau `suppress_tokens`.

**Stop sequence.** Generasi berhenti saat teks berakhir dengan string tertentu. Di transformers: `stop_strings` (butuh `tokenizer=` diberikan ke `generate`) atau `eos_token_id`. Jebakannya, string stop bisa terbelah lintas token (misalnya `"\n\n"` = dua token), sehingga pencocokan harus di tingkat teks, bukan ID. Untuk 260K, akhir cerita ditandai **BOS (id 1)**, bukan EOS (id 2): `run.c` llama2.c berhenti saat token berikutnya = 1. Karena itu konversi ke HF memakai `eos_token_id=1` [dijalankan].

### 2.5 `s-structured` — keluaran terstruktur lewat automaton

**Tiga tingkat:**
1. *Prompting* ("balas dalam JSON"). Format hanya dibuat lebih mungkin.
2. *Mode JSON*. Dijamin JSON sah, tanpa skema.
3. *JSON Schema / grammar*. Dijamin cocok dengan skema atau tata bahasa tertentu.

Tingkat 2–3 dilakukan dengan **constrained decoding**.

**Mekanisme** (Willard & Louf, 2023, arXiv 2307.09702):
1. Ubah regex atau skema menjadi automaton hingga (DFA). Untuk grammar bebas konteks, pakai *pushdown automaton*.
2. Untuk tiap keadaan \(q\) dan tiap token \(x\), cek apakah string token \(s(x)\) bisa dibaca dari \(q\) tanpa mati: \(\delta^*(q,s(x))\neq\bot\).
3. Saat decoding, mask:

$$\tilde z_{t,x}=\begin{cases}z_{t,x} & \delta^*(q_t,s(x))\neq\bot\\ -\infty & \text{lainnya}\end{cases},\qquad q_{t+1}=\delta^*(q_t,s(x_t)).$$

Indeks "keadaan → token sah" bisa dihitung sekali di muka, kira-kira \(O(|Q|\cdot V)\) pengecekan. Inilah gagasan utama paper itu. Untuk V = 512, browser bisa menghitungnya seketika.

**Batas penting:**
- **Lokal ≠ global.** Renormalisasi per langkah sama dengan sampling dari \(p\) yang dipotong lokal. Hasilnya **bukan** sampel dari \(p(y\mid y\in L)\), distribusi bersyarat global. Model bisa "terjebak" di jalur yang massanya kecil.
- **Massa yang tersisa adalah sinyal.** Pada 260K, kekangan tanggal menyisakan massa 0,0000–0,099 per langkah, artinya model hampir tidak pernah ingin menulis angka. Formatnya tetap benar.
- **Tokenisasi non-kanonik.** Kekangan pilihan tertutup (" red/blue/green/pink" + ".") menghasilkan `' g' 'r' 'e' 'e' 'n' '.'`, padahal encoder kanonik memecah " green" menjadi `' g' 're' 'en'`. Model tidak pernah melihat pemecahan itu saat training, terlihat dari massa sah 0,00002 di langkah ketiga. Beurer-Kellner dkk. (2024, arXiv 2403.06988, "Guiding LLMs The Right Way") membahas masalah keselarasan token ini.
- **Token byte.** `{` tidak ada di 253 potongan tok512, jadi muncul sebagai token byte `<0x7B>` (id 126). Setiap karakter juga punya kembaran byte (`r` = 420 dan `<0x72>`). Mask harus menghitung semuanya.
- **Kualitas penalaran.** Tam dkk. (2024, arXiv 2408.02442, "Let Me Speak Freely?") meneliti dampak pembatasan format terhadap performa. Pola praktis yang lazim: biarkan model bernalar bebas dulu, lalu batasi hanya bagian jawaban. Klaim angka dari paper itu tidak dikutip di sini (lihat §15).

**Contoh nyata 260K** (greedy, DFA tulis tangan, §7):

| Kekangan | Prompt | Hasil | Catatan |
|---|---|---|---|
| K1 pilihan tertutup | "Lily's favorite color was" | ` green.` | langkah 0: 6 token sah, massa 0,132; tanpa kekangan model memilih ` a` |
| K2 tanggal DD-MM-20YY | "The party was on" | `30-05-2000` | sama persis dengan xgrammar `compile_regex` |
| K3 struktur | "Lily was five years old. Her data:" | `{"nama": "Yes", "umur": 30}` | sah tetapi salah; xgrammar JSON Schema (string maxLength 8) memberi `{"nama": "Yes, it'", "umur": 30}` |

**Library aktif per 24 Des 2026** (versi dari resolusi `uv` untuk Windows/Python 3.12 dan PyPI):
- **xgrammar 0.2.9** (dipasang dan dijalankan; menarik `apache-tvm-ffi` 0.1.16; rilis PyPI 2026-11-09) dan **llguidance 1.11.0** (rilis PyPI 2026-12-17; wheel Windows tersedia). Dokumentasi vLLM terbaru (dibaca ulang 24 Des 2026) menyebut tiga backend: "All structured output backends (xgrammar, guidance, and outlines)", dengan backend bawaan `auto`.
- **outlines 1.3.3** (2026-08-06, Python < 3.14) dengan **outlines-core 0.2.14**; guidance 0.3.1 (2026-02-03).
- **lm-format-enforcer 0.11.3** (2025-08-24): dokumentasi vLLM memuat bagian "Migrating from LM Format Enforcer". Anggap legacy.
- Field lama `guided_json` dkk. dihapus di vLLM v0.12.0 dan diganti `structured_outputs`.

**Di API vendor:**
- Anthropic: *structured outputs* beta 14 Nov 2025, keluar dari beta 29 Jan 2026. Fitur ini tidak bisa digabung dengan prefill. Sejak 21 Des 2026, model sesudah Claude 5.5 punya stop reason baru `schema_enforcement_failed` ("in rare cases").
- Google menyarankan structured outputs sebagai pengganti prefill (panduan Gemini 3.6).
- OpenAI menyediakan Structured Outputs (dokumen panduannya dibaca, ±156 ribu karakter, tidak dirinci di sini).

**Miskonsepsi.** "JSON sah berarti isinya benar." K3 menunjukkan umur 30 untuk anak lima tahun.

### 2.6 `s-logprobs` — membaca keyakinan model

**Definisi.** Logprob token = \(\log p_\theta(x_t\mid x_{<t})\le 0\). Logprob barisan = jumlahnya (chain rule, M03). Perplexity = \(\exp\!\left(-\tfrac1N\sum_t\log p(x_t\mid x_{<t})\right)\). *Top logprobs* = \(k\) token alternatif teratas di tiap posisi beserta logprob-nya.

**Contoh nyata** (260K, BOS diabaikan sebagai target) [dijalankan]:

| Kalimat | N token | Σ logprob | PPL | Token paling mengejutkan |
|---|---|---|---|---|
| "Once upon a time, there was a little girl named Lily." | 15 | −1,5021 | 1,105 | ` little` −0,494; ` g` −0,446 |
| "…there was a little dog named Lily." | 14 | −8,8128 | 1,877 | ` do` −3,842; ` Lily` −4,019 |
| "…there was a purple car named Lily." | 18 | −16,4577 | 2,495 | ` p` −4,172; ` ar` −3,593 |

Contoh hitung: PPL kalimat pertama = \(e^{1{,}5021/15}=e^{0{,}1001}=1{,}105\). Model "tahu" anjing jarang diberi nama Lily dalam korpusnya.

**Di transformers:** `output_scores=True` mengembalikan logit **sesudah** prosesor. Contoh: dengan top-k 5 di langkah 0, hanya 5 dari 512 entri yang hingga. `output_logits=True` mengembalikan logit mentah. `model.compute_transition_scores(sequences, scores, beam_indices=None, normalize_logits=False)` memberi logprob token terpilih. Dengan `normalize_logits=True` dan sampling T = 0,7/top-k 5, enam token sampel 260K memiliki logprob −0,0066, −0,0172, −0,0017, −0,0, −4,4785, −0,117. Logprob ini diukur terhadap distribusi yang **sudah dipotong dan diberi temperature**, bukan distribusi asli model.

**Sebagai sinyal keyakinan:** logprob rendah atau entropi tinggi menandai bagian yang mungkin dikarang. Tetapi logprob tidak otomatis terkalibrasi, apalagi sesudah RLHF. Kalibrasi dibahas di M30. Di API frontier logprobs makin langka (§2.8), dan Decisions API mengembalikan **probabilitas jawaban bertipe** sebagai penggantinya.

### 2.7 `s-speculative` — draft cepat, verifikasi teliti

**Intuisi.** Decode LLM besar di GPU dibatasi bandwidth memori: membaca semua bobot untuk satu token hampir sama mahalnya dengan untuk beberapa token sekaligus. Jadi biarkan model murah (draft, \(q\)) menebak \(k\) token, lalu model besar (target, \(p\)) memeriksa \(k\) posisi itu dalam **satu** forward paralel.

**Algoritma** (Leviathan, Kalman & Matias, arXiv 2211.17192, v1 30 Nov 2022, ICML 2023; dan secara independen Chen dkk., arXiv 2302.01318, 2 Feb 2023):
1. Draft mengambil \(\tilde x_1,\dots,\tilde x_k\) dengan \(\tilde x_i\sim q(\cdot\mid x,\tilde x_{<i})\).
2. Target menghitung \(p(\cdot\mid x,\tilde x_{<i})\) untuk \(i=1..k+1\) sekaligus.
3. Untuk \(i=1..k\): terima \(\tilde x_i\) dengan peluang \(\min\!\left(1,\frac{p(\tilde x_i)}{q(\tilde x_i)}\right)\). Bila ditolak, ambil token pengganti dari \(r(x)=\frac{\max(0,p(x)-q(x))}{\sum_y\max(0,p(y)-q(y))}\) lalu berhenti.
4. Bila semua \(k\) diterima, ambil satu token bonus dari \(p(\cdot\mid x,\tilde x_{\le k})\).

**Bukti singkat bahwa hasilnya tepat \(p\)** (satu posisi). Misalkan \(\beta=\sum_x\min(p(x),q(x))\).

$$P(\text{keluar}=x)=\underbrace{q(x)\min\!\left(1,\tfrac{p(x)}{q(x)}\right)}_{\text{draft }x\text{ diterima}}+\underbrace{(1-\beta)}_{P(\text{tolak})}\cdot\frac{\max(0,p(x)-q(x))}{1-\beta}=\min(p,q)(x)+\max(0,p(x)-q(x))=p(x).$$

Langkah kuncinya:
- \(q\cdot\min(1,p/q)=\min(q,p)\).
- Peluang tolak total \(=\sum_x q(x)(1-\min(1,p(x)/q(x)))=\sum_x(q-\min(p,q))=1-\beta\).
- \(\sum_x\max(0,p-q)=\sum_x(p-\min(p,q))=1-\beta\), sehingga penyebut \(r\) sama dengan peluang tolak.
- \(\min(p,q)+\max(0,p-q)=p\).

Posisi berikutnya memakai argumen yang sama, bersyarat pada prefiks yang sudah diterima.

**Contoh tangan 3 token** [dijalankan]: \(p=(0{,}5;\,0{,}3;\,0{,}2)\), \(q=(0{,}2;\,0{,}6;\,0{,}2)\). Peluang terima = (1; 0,5; 1), β = 0,2 + 0,3 + 0,2 = 0,7, sisa \(r=(1;0;0)\). Keluaran = (0,2 + 0,3·1; 0,6·0,5; 0,2) = (0,5; 0,3; 0,2) = \(p\). Cek V = 5 acak: selisih maks 1,7·10⁻¹⁶. Monte Carlo rantai Markov 4 keadaan, k = 3, 200.000 token: transisi empiris berbeda maks 0,0028 dari \(P\).

**Tingkat penerimaan dan percepatan harapan.** Tingkat penerimaan \(\alpha=\mathbb{E}[\beta]=\mathbb{E}\big[\sum_x\min(p,q)\big]=1-\mathbb{E}[D_{TV}(p,q)]\). Bila \(\alpha\) dianggap konstan dan saling bebas antarposisi, jumlah token yang dihasilkan per verifikasi:

$$\mathbb{E}[\#\text{token}] = \sum_{i=0}^{k}\alpha^i=\frac{1-\alpha^{k+1}}{1-\alpha}.$$

Penurunannya: token ke-\(i\) dihasilkan hanya bila \(i-1\) token sebelumnya diterima (peluang \(\alpha^{i-1}\)). Satu token selalu dihasilkan, entah pengganti atau bonus. Jumlahnya \(1+\alpha+\dots+\alpha^k\).

Bila biaya satu langkah draft = \(c\) kali biaya forward target, percepatan jam dinding:

$$S(\alpha,k,c)=\frac{1-\alpha^{k+1}}{(1-\alpha)(kc+1)}$$

(Leviathan dkk. §3.1 dan §3.3). Tabel [dijalankan]:

| α | E[token], k = 2 | k = 4 | k = 8 | k terbaik @ c = 0,05 (S) | k terbaik @ c = 0,2 (S) |
|---|---|---|---|---|---|
| 0,5 | 1,75 | 1,94 | 2,00 | 3 (1,63×) | 1 (1,25×) |
| 0,7 | 2,19 | 2,77 | 3,20 | 6 (2,35×) | 3 (1,58×) |
| 0,8 | 2,44 | 3,36 | 4,33 | 8 (3,09×) | 4 (1,87×) |
| 0,9 | 2,71 | 4,10 | 6,13 | 13 (4,67×) | 7 (2,37×) |

Batas atas untuk \(k\to\infty\) dan \(c=0\) adalah \(1/(1-\alpha)\). Leviathan dkk. melaporkan peningkatan latensi 2X–3X pada T5-XXL "without any change to the outputs".

**Pengukuran 260K** [dijalankan]. Draft = bigram dari 100 cerita buatan 260K (mulberry32 seed 10001–10100, T = 1, 19.997 token, 212 dari 512 konteks terisi). Lima prompt, 60 token tiap prompt:

| Mode | k | Token per verifikasi | α (dari k = 1 atau dari rumus) |
|---|---|---|---|
| greedy | 1 / 2 / 4 | 1,392 / 1,576 / 1,673 | 0,39 (k = 1); ±0,41 dari rumus untuk k = 2 dan 4 |
| sampling T = 1 | 1 / 2 / 4 | 1,277 / 1,416 / 1,502 | 0,28 (k = 1); ±0,32–0,34 dari rumus; teori \(\mathbb{E}\sum\min(p,q)\) = 0,335 |

Greedy speculative menghasilkan teks yang identik dengan greedy biasa (uji string, 60 token). Varian greedy memakai aturan "terima bila argmax target = token draft", kasus khusus dari aturan umum.

**Draft head dan multi-token prediction (2024–2026):**
- *Medusa* (arXiv 2401.10774): beberapa kepala decoding tambahan pada model target.
- *EAGLE* (arXiv 2401.15077): draft di tingkat fitur. *EAGLE-3* (arXiv 2503.01840): "training-time test".
- *Multi-token prediction* (Gloeckle dkk., arXiv 2404.19737): objektif training yang memprediksi beberapa token ke depan. Modul MTP-nya bisa dipakai sebagai draft.
- Model terbuka: DeepSeek-V3 menyimpan modul MTP 13.463.426.304 parameter di samping 671 miliar parameter utama (FACTS-RISET R19/R20). Kartu Mistral Large 4 menyebut draft head DSpark: 3 layer, sampai 1,9× throughput (FACTS-RISET). Pramuka S2 mencatat MTP pada Qwen4 (±2 miliar parameter) dan MiniMax-M3 (7 modul) sebagai petunjuk.
- transformers 5.27.1 menyediakan `assistant_model=` (draft model), `prompt_lookup_num_tokens=` (draft n-gram dari prompt), dan fungsi internal `_speculative_sampling`. Prompt lookup pada 260K memberi keluaran identik dengan greedy [dijalankan].
- Speculative di sisi server dibahas di M39.

**Miskonsepsi.** "Speculative decoding menurunkan kualitas." Dengan aturan di atas, distribusi keluaran **tepat sama** dengan target. Yang dikorbankan hanya komputasi ekstra untuk tebakan yang ditolak. Varian *lossy* (misalnya menerima bila top-1 cocok saat sampling) memang mengubah distribusi, jadi harus disebut terpisah.

### 2.8 `s-api-2026` — tombol yang hilang (dinyatakan resmi; tanggal dari changelog)

| Vendor / model | Status per 24 Des 2026 | Tanggal perubahan |
|---|---|---|
| OpenAI GPT-6 Astra | "does not support custom `temperature` or `top_p` values or log probabilities (`logprobs`)" | 2026-09-03 |
| OpenAI GPT-6.x (panduan migrasi) | "When reasoning effort is not `none`, remove `temperature`, `top_p`, and `top_logprobs`. For Chat Completions, also remove `logprobs`." Effort `none` hanya didukung GPT-6.1 Terra, GPT-6 Sol, GPT-6 Luna. GPT-6 Astra, GPT-6.1 Sol, GPT-6.2 Astra/Sol menolak `none`; GPT-6.3 Astra menerima `low`…`xhigh` (+`max` di Responses; rincian daftar effort ini belum dicek ulang verifikator, §15 butir 12) | dibaca 2026-12-24 |
| OpenAI Decisions API | `POST /v1/decisions`, hanya `gpt-6-luna`; tipe `predicate` (probability 0–1), `choice` (probabilitas atas opsi), `score` (rata-rata indeks level tertimbang probabilitas); ≤ 400 pertanyaan per request; "about 10x faster than the Responses API" | beta 2026-10-06, GA 2026-10-22 |
| Anthropic Claude Opus 4.7 | `temperature`/`top_p`/`top_k` non-default → 400 (dinyatakan di catatan rilis Opus 4.8) | rilis 2026-04-16 |
| Anthropic Opus 4.8 / Sonnet 5 | non-default → 400 | 2026-05-28 / 2026-06-30 |
| Anthropic Python SDK v1.0 | menghapus parameter `temperature`, `top_p`, `top_k` dari metode Messages | 2026-08-20 |
| Anthropic Haiku 5.5 | parameter sampling dan prefill "can each return a 400 error" | catatan rilis Haiku 5.5 (R01: 2026-10-07) |
| Anthropic Opus 5.6 | "Sending `temperature`, `top_p`, or `top_k` can return a 400 error, even at the default value"; prefill → 400 | panduan migrasi, dibaca 2026-12-24 |
| Anthropic API version `2026-10-21` (semua model) | "a request that sends temperature, top_p, or top_k returns a 400 error, even at the parameter’s default value". SDK mayor yang dirilis hari itu (Python SDK 2.0.0, TypeScript SDK 1.0.0, Go SDK 2.0.0, Java SDK 3.0.0, dll.) mengirim versi ini secara default. Request yang tetap memakai `2023-06-01` mempertahankan perilaku lama pada model yang masih menerima nilai non-default (contoh resmi: Claude Sonnet 4.6) | 2026-10-21 (release notes + panduan migrasi 2026-10-21, dibaca 2026-12-24) |
| Google Gemini 3.5 Flash/Flash-Lite, 3.6–3.8 Flash, semua Gemini 4 | `temperature`, `top_p`, `top_k` deprecated; "silently ignores in-range `temperature` and `top_p` values with HTTP `200`"; `top_k` atau nilai di luar rentang → 400; prefill model turn → 400; Gemini Carbon: "If provided, they are ignored" | 2026-07-21 |
| Google Decisions API | Gemini Decision 1 (`noul`/`choice`/`score`, nol token keluaran, probabilitas terkalibrasi 0,01–0,99); Gemini Decision 2 mencakup [0, 1] | 2026-11-11 / 2026-12-15 |
| xAI Grok | `presence_penalty`, `frequency_penalty` tidak didukung model saat ini; `stop` tidak didukung model reasoning; Chat Completions → 400, Responses API menerima tetapi mengabaikan | dibaca 2026-12-24 |

**Konsekuensi bagi pengembang:**
1. Kode lama yang mengirim `temperature=0` bisa gagal (400) atau, lebih berbahaya, berjalan tanpa efek (Gemini 200). Pantau keduanya.
2. Perilaku dikendalikan lewat prompt, reasoning effort (M25), structured outputs, dan endpoint bertipe.
3. Eksperimen sampling, logprobs untuk kalibrasi, dan prefill hanya bisa dilakukan pada **model lokal atau terbuka**. Itulah sebabnya semua lab modul ini berjalan pada 260K.

**Dugaan (bukan pernyataan resmi):** alasan penghapusan berkaitan dengan reasoning yang selalu aktif dan dengan watermark teks. Satu-satunya kaitan yang tertulis resmi: catatan Anthropic 3 dan 16 Nov 2026 menyebut teks dari request bersampling non-default "might not carry the watermark".

**Miskonsepsi.** "Semua API mengizinkan mengatur temperature." Per 24 Des 2026, ketiga vendor terbesar menolak atau mengabaikannya pada model terbaru.

### 2.9 `s-determinisme` — mengapa seed sama tidak cukup

**Sumber ketidakdeterministikan:**
1. **RNG sampling.** Seed menetapkan barisan bilangan acak. Dua `torch.Generator().manual_seed(1948)` menghasilkan barisan `multinomial` yang identik [dijalankan].
2. **Float tidak asosiatif.** \((10^8+1)-10^8+1=1\), sedangkan \((10^8-10^8)+1+1=2\) dalam float32 [dijalankan]. Menjumlahkan vektor 4.096 elemen dalam urutan terbalik berbeda 7,6·10⁻⁶.
3. **Batch variance.** Kernel memilih strategi pembagian kerja menurut ukuran batch, sehingga urutan penjumlahan berubah. Di mesin ini, `x[:1] @ w` vs baris 0 dari `x @ w` (64 × 4.096 · 4.096 × 512) berbeda maks 9,5·10⁻⁵. Thinking Machines (Horace He dkk., 10 Sep 2025) menyimpulkan: "the primary reason nearly all LLM inference endpoints are nondeterministic is that the load (and thus batch-size) nondeterministically varies". Sumber ini juga berlaku di CPU dan TPU. Percobaannya pada Qwen3-235B-A22B-Instruct-2507, 1.000 completion pada temperature 0, menghasilkan 80 completion unik. Dengan kernel batch-invariant, 1.000-nya identik.
4. **Perbedaan perangkat, versi kernel, dan library.** Logit numpy vs `LlamaForCausalLM` untuk 260K yang sama berbeda 6,8·10⁻⁶ [dijalankan]. Bila dua token hampir seri, argmax bisa berbalik.
5. **Di API:** pembaruan diam-diam dan routing. Seed tidak tersedia sebagai jaminan (tidak ada pernyataan resmi yang dicek).

**Resep reproducible pada model lokal:** greedy atau seed tetap, batch 1 (atau kernel batch-invariant), mesin dan versi library sama, `torch.use_deterministic_algorithms(True)` (ada di torch 2.16.0), dan simpan versi bobot. vLLM punya halaman "Batch Invariance" ("output … independent of the batch size or the order of requests in a batch"), dengan dukungan platform NVIDIA compute capability ≥ 8.0, AMD Instinct gfx90a/gfx942/gfx950, dan Intel XPU dengan Triton.

**Paritas JavaScript ↔ Python** tidak bergantung pada torch: keduanya memakai mulberry32 dan aturan `pick` yang sama (§7). Margin keputusan terkecil di vektor uji ≥ 0,0012, jauh di atas selisih logit float32 (~10⁻⁵).

**Miskonsepsi.** "Seed yang sama menjamin keluaran identik di mana pun." Seed hanya mengunci RNG, sedangkan logit itu sendiri bisa bergeser.

## 3. Detail arsitektur & layer

Modul ini tidak punya arsitektur baru. Yang setara adalah **pipeline decoding** di sekitar model. Tabel di bawah mengikuti urutan transformers 5.27.1 untuk model decoder-only. Shape memakai B = batch (× `num_beams` untuk beam), V = 512 untuk 260K. Tidak ada prosesor yang punya parameter terlatih: jumlah parameternya 0.

| # | Tahap / kelas transformers | Operasi | Hyperparameter (default efektif v5) | Shape keluaran | Param |
|---|---|---|---|---|---|
| 0 | forward model (KV cache) | \(z=f_\theta(x_{<t})[:, -1, :]\) | — | (B, V) float32 | 260.032 (model) |
| 1 | `SequenceBiasLogitsProcessor` | \(z_x \mathrel{+}= b\) bila prefiks cocok | `sequence_bias=None` | (B, V) | 0 |
| 2 | `RepetitionPenaltyLogitsProcessor` | bagi/kali θ untuk token di konteks | `repetition_penalty=1.0` (mati) | (B, V) | 0 |
| 3 | `NoRepeatNGramLogitsProcessor` | \(-\infty\) untuk token yang menutup n-gram berulang | `no_repeat_ngram_size=0` | (B, V) | 0 |
| 4 | `NoBadWordsLogitsProcessor`, `MinLength…`, `MinNewTokensLength…` | larangan keras; tahan EOS sebelum panjang minimum | `bad_words_ids=None`, `min_length=0` | (B, V) | 0 |
| 5 | `PrefixConstrainedLogitsProcessor` | mask dari `prefix_allowed_tokens_fn(batch_id, ids)` (jalur kekangan bawaan) | argumen `generate` | (B, V) | 0 |
| 6 | `ForcedBOS/EOS…`, `InfNanRemove…`, `SuppressTokens…` | paksa/larang token tertentu | `None` / `False` | (B, V) | 0 |
| 7 | *(baris 7–12 hanya bila `do_sample=True`)* `TemperatureLogitsWarper` | \(z/T\) | `temperature=1.0` (dilewati bila 1,0) | (B, V) | 0 |
| 8 | `TopHLogitsWarper` | potong menurut entropi kumulatif (ada di 5.27.1; kapan masuk tidak dicek) | `top_h=None` | (B, V) | 0 |
| 9 | `TopKLogitsWarper` | simpan ≥ k logit terbesar (seri ikut) | **`top_k=50`** | (B, V) | 0 |
| 10 | `TopPLogitsWarper` | simpan himpunan terkecil bermassa ≥ p | `top_p=1.0` (mati) | (B, V) | 0 |
| 11 | `MinPLogitsWarper` | buang \(p<p_{\text{base}}\max p\) | `min_p=None` | (B, V) | 0 |
| 12 | `Typical…`, `Epsilon…`, `Eta…` | pemotong alternatif | 1,0 / 0,0 / 0,0 | (B, V) | 0 |
| 13 | *(tanpa syarat `do_sample`)* watermark (`WatermarkLogitsProcessor`, `SynthIDTextWatermarkLogitsProcessor`) | bias token menurut kunci rahasia | `watermarking_config=None` | (B, V) | 0 |
| 14 | *(tanpa syarat `do_sample`, selalu terakhir)* `LogitNormalization` | log-softmax ulang | `renormalize_logits=None` | (B, V) | 0 |
| 15 | pemilih | `argmax` atau `torch.multinomial(softmax(z), 1)` | `do_sample=False` | (B, 1) int64 | 0 |
| 16 | `StoppingCriteria` | berhenti di `max_new_tokens`/`max_length`, `eos_token_id`, `stop_strings`, `max_time` | `max_length=20` | — | 0 |

Prosesor kustom dari argumen `logits_processor=` digabung ke daftar bawaan. Bila tipenya sama dengan prosesor yang juga dibuat `generate` dari konfigurasi, transformers 5.27.1 hanya memberi **peringatan** (`logger.warning_once`, "A custom logits processor of type … has been passed to `.generate()`, but it was also created in `.generate()`…"), bukan error. Struktur data lain modul ini:
- **Mask kekangan:** xgrammar memakai bitmask `int32` berbentuk (B, ⌈V/32⌉) = (1, 16) untuk V = 512 [dijalankan]. DFA tulis tangan memakai `bool[V]` per keadaan.
- **Verifikasi speculative:** satu forward target atas \(k\) token draft menghasilkan logit (B, k + 1, V). KV cache posisi token yang diterima dipakai terus. Posisi sesudah token tertolak ditimpa pada putaran berikutnya.
- **Beam:** tensor skor (B · b,) dan indeks beam. `compute_transition_scores` butuh `beam_indices` untuk beam.

## 4. Kode terverifikasi & referensi fungsi

Versi: transformers **5.27.1**, torch **2.16.0+cpu**, xgrammar **0.2.9**, Python 3.12.10 (venv proyek). Semua skrip ada di `.work/scratch/riset-M26/py/`.

### 4.1 Model 260K sebagai `LlamaForCausalLM` [dijalankan]

```python
from transformers import LlamaConfig, LlamaForCausalLM, GenerationConfig
hc = LlamaConfig(vocab_size=512, hidden_size=64, intermediate_size=172, num_hidden_layers=5,
    num_attention_heads=8, num_key_value_heads=4, head_dim=8, max_position_embeddings=512,
    rms_norm_eps=1e-5, tie_word_embeddings=True,
    rope_parameters={'rope_theta': 10000.0, 'rope_type': 'default'},
    bos_token_id=1, eos_token_id=1, pad_token_id=0)          # cerita 260K berakhir di BOS
m = LlamaForCausalLM(hc).eval()
def perm(w, n_heads):   # RoPE pasangan bertetangga (llama2.c) -> rotate_half (HF), per head
    d1, d2 = w.shape
    return w.reshape(n_heads, d1 // n_heads // 2, 2, d2).transpose(0, 2, 1, 3).reshape(d1, d2)
# q_proj = perm(wq, 8); k_proj = perm(wk, 4); v/o/gate(w1)/down(w2)/up(w3)/norm disalin apa adanya
out = m.generate(x, generation_config=GenerationConfig(max_new_tokens=40, do_sample=False,
                                                       eos_token_id=1, pad_token_id=0))
```
Keluaran nyata:
- Parameter unik 260.032; `lm_head.weight` "missing" karena diikat ke embedding.
- Selisih logit vs forward numpy 6,8·10⁻⁶.
- Greedy: ", there was a little girl named Lily. She loved to play outside in the park. One day, she saw a big, red ball." Identik dengan R01/R13.

Konvensi RoPE kursus tetap pasangan bertetangga (FOUNDATION-SPEC §3.4). Permutasi ini hanya untuk memakai kelas HF.

### 4.2 `sampling_dari_nol` setara transformers [dijalankan]

```python
def top_p(z, p, min_keep=1):                     # semantik TopPLogitsWarper
    order = np.argsort(z, kind='stable'); cum = np.cumsum(softmax(z[order]))
    rem = cum <= (1 - p); rem[-min_keep:] = False
    out = z.copy(); out[order[rem]] = -np.inf; return out
def top_k(z, k): thr = np.sort(z)[-min(k, len(z))]; return np.where(z < thr, -np.inf, z)
def min_p(z, mp): pr = softmax(z); return np.where(pr < mp * pr.max(), -np.inf, z)   # + simpan argmax
def process(z, ctx, T=1.0, k=0, p=1.0, mp=None, rep=1.0, mask=None, bias=None):
    # bias -> rep -> mask -> (T==0: one-hot argmax) -> T -> top-k -> top-p -> min-p -> softmax
```
Uji: tiga prompt × empat pengaturan (T, k, p, min-p, rep) dibandingkan dengan `LogitsProcessorList([RepetitionPenaltyLogitsProcessor, TemperatureLogitsWarper, TopKLogitsWarper, TopPLogitsWarper, MinPLogitsWarper])`. Jumlah token tersisa identik di 12/12 kasus, selisih peluang maks 1,5·10⁻⁷ (float32 vs float64). Kode lengkap: `m26lib.py`.

### 4.3 Prosesor kustom, streamer, logprobs [dijalankan]

```python
class Larang(LogitsProcessor):
    def __init__(self, ids): self.ids = ids
    def __call__(self, input_ids, scores):        # input_ids (B, T) int64, scores (B, V) float32
        scores[:, self.ids] = -float('inf'); return scores
m.generate(x, max_new_tokens=20, do_sample=False, logits_processor=LogitsProcessorList([Larang([383])]))
# -> ", in a small house, a little girl named Lily went to"   (' there' = 383 dilarang)

class Tok:                                         # TextStreamer hanya memanggil tokenizer.decode
    def decode(self, ids, **kw):
        ids = [ids] if isinstance(ids, int) else [int(i) for i in ids]   # put() juga memberi satu int
        return decode(vocab, ids, prev=1)
m.generate(x, max_new_tokens=20, do_sample=False, streamer=TextStreamer(Tok(), skip_prompt=True))
# stdout: ", there was a little girl named Lily. She loved to play outsid"

g = m.generate(x, max_new_tokens=6, do_sample=True, temperature=0.7, top_k=5,
               return_dict_in_generate=True, output_scores=True, output_logits=True)
m.compute_transition_scores(g.sequences, g.scores, normalize_logits=True)
# isfinite(g.scores[0]).sum() = 5 (sesudah top-k), isfinite(g.logits[0]).sum() = 512 (mentah)
```

### 4.4 Speculative dan prompt lookup [dijalankan]

```python
a = m.generate(x2, max_new_tokens=40, do_sample=False)
b = m.generate(x2, max_new_tokens=40, do_sample=False, prompt_lookup_num_tokens=3)
torch.equal(a, b)          # True (prompt "Tom saw a big dog. The big dog was brown. Tom said, the big dog")
c = m.generate(x2, max_new_tokens=20, do_sample=False, assistant_model=m)   # prefiks identik: True
```
Langkah verifikasi untuk `speculative_sim.py`:
```python
for j, x in enumerate(draft):                      # p_j = softmax target di posisi j, q_j = draft
    if rng.uniform() < min(1.0, p[j][x] / q[j][x]): n_ok += 1; continue
    r = np.maximum(p[j] - q[j], 0); r /= r.sum(); y = pick(r, rng.uniform()); break
else:
    y = pick(p[k], rng.uniform())                  # token bonus
```

### 4.5 xgrammar pada 260K [dijalankan]

```python
import xgrammar as xgr
enc = ['<unk>', '<s>', '</s>'] + [s.replace(' ', '\u2581') for s in vocab[3:]]    # gaya sentencepiece
ti = xgr.TokenizerInfo(enc, vocab_type=xgr.VocabType.BYTE_FALLBACK, vocab_size=512,
                       stop_token_ids=[1], add_prefix_space=True)
comp = xgr.GrammarCompiler(ti)
cg = comp.compile_json_schema(json.dumps(schema), any_whitespace=False)          # 0,024 s
cr = comp.compile_regex(r"(0[1-9]|[12][0-9]|3[01])-(0[1-9]|1[0-2])-20[0-9]{2}")
m.generate(ids, max_new_tokens=40, do_sample=False, logits_processor=[xgr.contrib.hf.LogitsProcessor(cg)])
```
Hasil:
- JSON: `{"nama": "Yes, it'", "umur": 30}`. Skemanya `nama` string maxLength 8 dan `umur` integer 1–99, jadi koma dan apostrof sah sebagai isi string.
- Regex: `30-05-2000`.
- Bitmask awal JSON hanya mengizinkan 1 token, `<0x7B>`.

Signature (introspeksi):
- `TokenizerInfo(encoded_vocab, vocab_type=VocabType.RAW, *, vocab_size=None, stop_token_ids=None, add_prefix_space=False)`
- `GrammarCompiler(tokenizer_info, *, max_threads=8, cache_enabled=True, cache_limit_bytes=-1, enable_dynamic_compilation=False)`
- `compile_json_schema(schema, *, any_whitespace=True, indent=None, separators=None, strict_mode=True, max_whitespace_cnt=None, any_order=False)`
- `compile_regex(regex)`
- `GrammarMatcher(compiled_grammar, *, override_stop_tokens=None, terminate_without_stop_token=False, max_rollback_tokens=-1, default_temperature=None)`
- `xgr.contrib.hf.LogitsProcessor(compiled_grammar)`

### 4.6 Kartu fungsi

**`transformers.GenerationMixin.generate`** (5.27.1)
`generate(self, inputs=None, generation_config=None, logits_processor=None, stopping_criteria=None, prefix_allowed_tokens_fn=None, synced_gpus=None, assistant_model=None, streamer=None, negative_prompt_ids=None, negative_prompt_attention_mask=None, custom_generate=None, **kwargs) -> GenerateDecoderOnlyOutput | GenerateEncoderDecoderOutput | GenerateBeamDecoderOnlyOutput | GenerateBeamEncoderDecoderOutput | torch.LongTensor`

| Parameter | Tipe | Default | Arti |
|---|---|---|---|
| `inputs` | `Tensor` (B, T) | `None` | ID prompt (decoder-only: `input_ids`) |
| `generation_config` | `GenerationConfig` | `None` → `model.generation_config` + default global | semua tombol decoding |
| `logits_processor` | `LogitsProcessorList` | `None` | prosesor tambahan, digabung dengan bawaan |
| `stopping_criteria` | `StoppingCriteriaList` | `None` | kriteria berhenti tambahan |
| `prefix_allowed_tokens_fn` | `Callable[[int, Tensor], list[int]]` | `None` | kekangan per langkah (daftar token sah) |
| `assistant_model` | `PreTrainedModel` | `None` | draft model untuk assisted/speculative decoding |
| `streamer` | `BaseStreamer` | `None` | menerima token saat dihasilkan (`put`, `end`) |
| `negative_prompt_ids` | `Tensor` | `None` | untuk classifier-free guidance |
| `custom_generate` | `str` atau `Callable` | `None` | loop generasi kustom (repo Hub atau fungsi) |
| `**kwargs` | — | — | field `GenerationConfig` (mis. `max_new_tokens`, `do_sample`) atau argumen `forward` |

Return: tanpa `return_dict_in_generate`, berupa `LongTensor` (B · `num_return_sequences`, T_prompt + T_baru). Dengan `return_dict_in_generate=True`, berupa objek dengan `sequences`, `scores` (tuple panjang T_baru berisi tensor (B, V), sesudah prosesor), `logits` (mentah), dan `past_key_values`.

Jebakan [dijalankan]:
- (1) Memberi `generation_config` **dan** kwargs generasi sekaligus memicu peringatan deprecated ("will be removed in future versions").
- (2) `temperature` tanpa `do_sample=True` dilaporkan "not valid and may be ignored".
- (3) Tanpa `max_new_tokens`, keluaran dibatasi 20 token baru ("model-agnostic default `max_length`" = prompt + 20, disertai UserWarning). Selalu isi `max_new_tokens`.
- (4) `do_sample=True` mengaktifkan `top_k=50` bawaan.
- (5) Model tanpa `pad_token_id` memicu peringatan. Untuk 260K pakai `pad_token_id=0`, `eos_token_id=1`.

Dokumentasi: https://huggingface.co/docs/transformers/main_classes/text_generation dan panduan strategi generasi (tidak dibuka di riset ini; signature dari introspeksi).

**`transformers.GenerationConfig`** (5.27.1)
`GenerationConfig(**kwargs)`. Semua field default `None`. Nilai efektif diisi dari `generation_config.json` model, lalu `_get_default_generation_params()`. Metode: `from_pretrained(pretrained_model_name, config_file_name=None, cache_dir=None, force_download=False, local_files_only=False, token=None, revision='main', **kwargs)`, `validate()`, `to_diff_dict()`, `save_pretrained(...)`.

| Field | Tipe | Default global | Arti |
|---|---|---|---|
| `max_new_tokens` / `max_length` | int | `None` / 20 | batas panjang |
| `do_sample` | bool | False | False = greedy/beam |
| `num_beams` | int | 1 | lebar beam |
| `temperature` | float | 1.0 | pembagi logit |
| `top_k` | int | 50 | 0 = mati |
| `top_p` | float | 1.0 | 1,0 = mati |
| `min_p` | float | `None` | ambang relatif |
| `typical_p`, `epsilon_cutoff`, `eta_cutoff` | float | 1.0, 0.0, 0.0 | pemotong lain |
| `top_h` | float | `None` | pemotong entropi (baru) |
| `repetition_penalty` | float | 1.0 | θ |
| `no_repeat_ngram_size` | int | 0 | larangan n-gram |
| `bad_words_ids` / `sequence_bias` | list | `None` | larangan / logit bias |
| `length_penalty`, `early_stopping` | float, bool | 1.0, False | beam |
| `stop_strings` | str/list | `None` | butuh `tokenizer=` di `generate` |
| `num_return_sequences` | int | 1 | sampel per prompt |
| `output_scores`, `output_logits`, `return_dict_in_generate` | bool | False, `None`, False | logprobs |
| `renormalize_logits` | bool | `None` | log-softmax ulang di akhir |
| `num_assistant_tokens`, `num_assistant_tokens_schedule`, `assistant_confidence_threshold` | int, str, float | 20, `'constant'`, 0.4 | assisted decoding |
| `prompt_lookup_num_tokens` | int | `None` | draft n-gram dari prompt |
| `watermarking_config` | obj | `None` | watermark |

Jebakan: `GenerationConfig().temperature` bernilai `None`, bukan 1.0. Jangan membaca default dari objek kosong.

**`transformers.LogitsProcessor`** (5.27.1)
`__call__(self, input_ids: torch.LongTensor, scores: torch.Tensor) -> torch.Tensor`

| Parameter | Tipe | Arti |
|---|---|---|
| `input_ids` | LongTensor (B, T) | seluruh konteks sejauh ini (prompt + token baru) |
| `scores` | Tensor (B, V) | logit langkah ini, sesudah prosesor sebelumnya |

Return: Tensor (B, V). Subclass cukup menimpa `__call__`, lalu dibungkus `LogitsProcessorList`. Jebakan:
- (1) Pada beam, B = batch × `num_beams`.
- (2) `scores` bisa memuat \(-\infty\) dari prosesor sebelumnya. Operasi multiplikatif pada \(-\infty\) tetap aman, tetapi `softmax` atas baris yang seluruhnya \(-\infty\) menghasilkan NaN. Selalu sisakan ≥ 1 token.
- (3) Prosesor ikut dipanggil pada greedy. Warper hanya dipasang otomatis saat `do_sample=True`, tetapi prosesor kustom selalu jalan.
- (4) Prosesor kustom bertipe sama dengan yang dibuat dari konfigurasi hanya memicu peringatan, sehingga efeknya bisa terpasang dua kali. Atur prosesor bawaan lewat `GenerationConfig`.

**`transformers.TextStreamer`** (5.27.1)
`TextStreamer(tokenizer, skip_prompt=False, **decode_kwargs)`, metode `put(value)`, `end()`, `on_finalized_text(text, stream_end=False)`.

| Parameter | Tipe | Default | Arti |
|---|---|---|---|
| `tokenizer` | `PreTrainedTokenizerBase` (praktis: objek dengan `decode`) | — | dekode cache token |
| `skip_prompt` | bool | False | jangan cetak prompt (panggilan `put` pertama) |
| `**decode_kwargs` | — | — | diteruskan ke `decode` (mis. `skip_special_tokens=True`) |

Perilaku (source `put` terpasang): cache token didekode ulang setiap langkah. Teks dicetak penuh bila berakhir dengan baris baru atau karakter CJK, dan selebihnya ditahan sampai batas kata. Untuk UI atau thread pakai `TextIteratorStreamer(tokenizer, skip_prompt=False, timeout=None, **decode_kwargs)` (iterator). Jebakan:
- (0) `put` menolak batch > 1 ("TextStreamer only supports batch size 1"). Tokenizer pengganti harus menerima satu `int` maupun daftar ID, karena `put` juga memanggil `decode(token_cache[-1])`.
- (1) `streamer` dengan beam search memicu `ValueError` ("`streamer` cannot be used with beam search (yet!)").
- (2) Tokenizer byte-level bisa mengeluarkan karakter UTF-8 setengah jadi. Streamer menunggu sampai bisa didekode.
- (3) Streaming API (SSE) adalah topik M39.

### Kartu tambahan dari kode modul (orchestrator, gelombang 5)

**`torch.use_deterministic_algorithms`**: `use_deterministic_algorithms(mode: bool, *, warn_only: bool = False) -> None` (signature dicek di venv kursus (torch 2.16.0+cpu, numpy 2.5.5, pandas 3.1.2, pydantic 2.14.4, Python 3.12.10); kartu ditambahkan orchestrator 26 Des 2026 setelah builder M26 memakainya). Memaksa PyTorch memakai algoritma deterministik; operasi tanpa versi deterministik melempar error, atau hanya memberi peringatan bila `warn_only=True`. Dipakai `code/determinisme.py`.

## 5. Angka penting & praktik industri

| Hal | Angka | Sumber, tanggal |
|---|---|---|
| Default transformers 5.27.1 | `do_sample=False`, `max_length=20`, T 1,0, top-k 50, top-p 1,0, rep 1,0 | introspeksi `_get_default_generation_params`, 24 Des 2026 |
| Default llama.cpp (`llama-cli`) | temp 0,80; top-k 40; top-p 0,95; min-p 0,05; repeat-penalty 1,00 (`repeat-last-n` 64); seed −1 (acak); urutan `penalties;dry;top_n_sigma;top_k;typ_p;top_p;min_p;xtc;temperature` | `tools/cli/README.md` master, 24 Des 2026 |
| Saran sampling Qwen4-35B-A3B | thinking: T 1,0, top-p 0,95, top-k 20; non-thinking: T 0,7, top-p 0,80, top-k 20, presence 1,5 | kartu model via R25, 24 Des 2026 |
| Speculative decoding asli | 2X–3X latensi T5-XXL, keluaran tidak berubah | arXiv 2211.17192 |
| DeepSeek-V3 MTP | modul 13.463.426.304 parameter di samping 671B | config + API HF via FACTS-RISET |
| Mistral Large 4 draft head DSpark | 3 layer, sampai 1,9× throughput | kartu model via FACTS-RISET |
| OpenAI Decisions API | `gpt-6-luna` saja; ≤ 400 pertanyaan per request (beta: 200); "about 10x faster than the Responses API" | guides/decisions.md, 24 Des 2026 |
| Gemini Decision 1 / 2 | `noul` dalam 0,01–0,99 / [0, 1]; nol token keluaran | decisions-api.md, 24 Des 2026 |
| Thinking Machines | 1.000 completion T = 0 → 80 unik (yang paling sering 78 kali); dengan kernel batch-invariant: 1 unik | blog, 10 Sep 2025 |
| 260K: tingkat penerimaan draft bigram | greedy ±0,39–0,41; T = 1 ±0,28–0,34 | diukur, 24 Des 2026 |
| 260K: batch variance matmul CPU | 9,5·10⁻⁵ | diukur, 24 Des 2026 |

*Aturan praktis* (bukan fakta bersumber):
- Pakai greedy atau T rendah untuk ekstraksi dan klasifikasi lokal.
- Pakai T 0,7–1,0 dengan satu pemotong (top-p 0,9–0,95 atau min-p 0,05–0,1) untuk teks terbuka.
- Pakai repetition penalty ≤ 1,2 dan hanya bila terlihat lingkaran.
- Untuk JSON pakai structured output, bukan sekadar prompt.
- Ukur speculative dengan token per forward target dan tingkat penerimaan, bukan klaim vendor.

## 6. Perkembangan terbaru 2025–2026

| Tanggal | Peristiwa | Sumber primer | Mengapa penting |
|---|---|---|---|
| 2025-03-03 | EAGLE-3 (arXiv v1; v3 23 Apr 2025) | arXiv 2503.01840 | draft head dilatih dengan "training-time test"; dasar banyak drafter 2026 |
| 2025-09-10 | "Defeating Nondeterminism in LLM Inference" | thinkingmachines.ai | menunjuk batch variance sebagai biang utama |
| 2025-11-14 | Anthropic structured outputs (beta) | release notes Anthropic | jaminan skema di API frontier |
| 2025-11-20 | min-p paper revisi v8 | arXiv 2407.01082 | judul kini "Turning Up the Heat…" |
| 2026-01-26 | transformers 5.0.0 | PyPI (FACTS) | di 5.27.1 default generasi ada di `_get_default_generation_params` dan config kosong berisi `None` (versi persis perubahan ini tidak dicek) |
| 2026-01-29 | Anthropic structured outputs keluar dari beta | release notes | — |
| 2026-02-05 | Claude Opus 4.6: prefill ditolak | release notes (FACTS-RISET R22) | awal hilangnya prefill |
| 2026-04-16 | Claude Opus 4.7: sampling non-default → 400 | release notes (dinyatakan 2026-05-28) | awal hilangnya temperature di Anthropic |
| 2026-06-30 | Claude Sonnet 5: sampling non-default → 400 | release notes | tier menengah ikut |
| 2026-07-21 | Gemini men-deprecate temperature/top_p/top_k; prefill → 400 | changelog Gemini + panduan 3.6 | in-range diabaikan diam-diam (200) |
| 2026-08-20 | Anthropic Python SDK v1.0 menghapus parameter sampling | release notes | kode lama gagal di tingkat SDK |
| 2026-09-03 | GPT-6 Astra tanpa temperature/top_p/logprobs | changelog OpenAI | flagship OpenAI ikut |
| 2026-10-06 / 10-22 | OpenAI Decisions API beta / GA | changelog OpenAI | jawaban bertipe + probabilitas menggantikan logprobs |
| 2026-10-21 | Anthropic API version `2026-10-21`: `temperature`/`top_p`/`top_k` → 400 di semua model, bahkan pada nilai default; SDK mayor baru mengirim versi ini secara default | release notes Anthropic + panduan migrasi 2026-10-21 | parameter sampling hilang di tingkat versi API, bukan hanya per model |
| 2026-11-03 / 11-16 | Watermark teks Anthropic; sampling non-default "might not carry" watermark | release notes | kaitan resmi sampling ↔ watermark |
| 2026-11-11 / 12-15 | Gemini Decision 1 / Decision 2 | changelog Gemini | endpoint keputusan terkalibrasi |
| 2026-12-21 | Anthropic: stop reason `schema_enforcement_failed` | release notes | structured output pun bisa gagal, walau jarang |
| 24 Des 2026 | xgrammar 0.2.9, llguidance 1.11.0, outlines-core 0.2.14 di-resolve `uv` untuk Windows/Py 3.12; vLLM menyebut backend xgrammar, guidance, dan outlines | uv dry-run; docs.vllm.ai | library aktif yang bisa dipakai kursus |

## 7. Spesifikasi lab interaktif

Semua lab memakai aset `stories260k` (`LM.load`) dan RNG mulberry32 (`IMG.rng` = `project/llm_mini/rng.py`). Data uji ada di sidecar `research/data/R26-decoding-sampling.json`.

### 7.0 Algoritma bersama `LM.sample` (normatif untuk paritas JS ↔ Python)

```text
process(z, ctx, o):                      # z: Float64Array(V) salinan logit float32
  if o.bias:  z[t] += b  untuk (t, b) di o.bias
  if o.rep != 1:  untuk t di unik(ctx): z[t] = z[t] < 0 ? z[t]*o.rep : z[t]/o.rep
  if o.freq or o.pres:  untuk (t, c) di hitung(ctx): z[t] -= c*o.freq + o.pres
  if o.mask:  z[t] = -Inf bila !mask[t]
  if o.T == 0:  return onehot(argmax(z))            # seri -> indeks terkecil
  if o.T != 1:  z[i] /= o.T
  if 0 < o.topK < V:  thr = nilai terbesar ke-topK; z[i] = -Inf bila z[i] < thr   (seri disimpan)
  if o.topP < 1:  urut menaik (stabil); cum = kumulatif softmax; buang bila cum <= 1-topP; elemen terakhir selalu disimpan
  if o.minP > 0:  p = softmax(z); buang bila p < minP*max(p); argmax selalu disimpan
  return softmax(z)                         # max finite dikurangkan; exp(-Inf) = 0
pick(probs, u):  S = Σ probs; x = u*S; c = 0; untuk i = 0..V-1: c += probs[i]; if c > x: return i
                 return indeks terakhir dengan probs > 0
```

`u` adalah **tepat satu** `rng.uniform()` per token. Aturan `c > x` (setara `searchsorted(cumsum, x, side='right')`) tidak pernah memilih token berpeluang nol, termasuk saat u = 0. R01 memakai `side='left'` untuk korpusnya. Untuk M26 yang normatif adalah aturan ini.

Catatan presisi: numpy menjumlah softmax secara *pairwise*, sedangkan JS menjumlah berurutan. Selisihnya ~10⁻¹⁶, jauh di bawah margin keputusan terkecil di vektor uji (≥ 0,0012).

### 7.1 `lab-sampling-playground` — Sampling Playground pada Logit Nyata (2D, aset nyata)

**Tujuan.** Pembaca menggeser T, top-k, top-p, dan min-p, lalu melihat distribusi sebelum dan sesudah pemotongan, token terpilih, dan teks yang tumbuh. *Yang harus disadari:* model yang sama menghasilkan teks membosankan, wajar, atau kacau hanya karena aturan pemilihan berubah.

**Data.** `stories260k` dijalankan di browser dengan KV cache (`model.step`). Tidak ada data praterhitung kecuali vektor uji.

**Algoritma.** Encode prompt (BOS + spasi dummy + merge BPE llama2.c). Lalu ulangi: `z = model.step(tok)`, `pr = process(z, ctx, o)`, `u = rng.uniform()`, `nxt = pick(pr, u)`. Berhenti bila `nxt == 1` (BOS) atau panjang maksimum tercapai. Readout per langkah:
- entropi sebelum dan sesudah (nat),
- jumlah token tersisa,
- p token terpilih dan logprob-nya,
- Σ logprob dan PPL teks (diukur terhadap distribusi **asli** model, bukan yang dipotong; beri label).

**Kontrol:**
- prompt (default "Once upon a time")
- T 0–2, langkah 0,05 (default 1,0)
- top-k 0–512 (0 = mati, default 0)
- top-p 0,05–1, langkah 0,01 (default 1,0)
- min-p 0–0,5, langkah 0,01 (default 0)
- seed bilangan bulat (default 1948)
- maks token 16–200 (default 120)
- tombol "langkah", "jalankan", "jalankan lima kali" (seed s … s+4), "reset"
- preset: "Greedy", "Kreatif (T 1,0, top-p 0,95)", "min-p (T 1,5, min-p 0,1)", "Kacau (T 2,0)"

**Visual.**
- Dua diagram batang berdampingan berisi 20 token teratas. Kiri sebelum prosesor (abu-abu). Kanan sesudah (biru, token terbuang diarsir). Token terpilih ditandai oranye.
- Pita teks: setiap token diwarnai menurut p-nya (`Plot.tokens`).
- Panel "lima kali": lima baris teks dengan seed berbeda.

**Vektor uji** (Python, `compute_a.py`; 40 langkah; ID = token sesudah prompt):

| # | Prompt, seed, pengaturan | 3 `uniform` pertama | 10 ID pertama | Awal teks | Margin min |
|---|---|---|---|---|---|
| 1 | "Once upon a time", 1948, T 1,0 | 0.2781669179, 0.786415745, 0.9181635273 | 432 383 286 261 268 420 327 416 280 294 | ", there was a brown cat named Tiny. Tiny loved to eat golf. One day, they saw a small boat" | 0,0012 |
| 2 | sama, T 0,8, top-k 20 | sama | 432 383 286 261 268 420 327 416 298 315 | ", there was a brown girl named Sue. Sue loved to play outside in the park. She had a face" | 0,0049 |
| 3 | "Once upon a time", 7, T 1,0, top-p 0,9 | 0.0117047532, 0.0619582576, 0.9769076328 | 432 383 286 261 376 298 315 421 395 317 | ", there was a little girl named Lily. She loved to play with her toys. One day, Lily's mom" | 0,0108 |
| 4 | "Lily and Ben were", 42, T 1,2, min-p 0,1 | 0.6011037519, 0.448290559, 0.8524657935 | 337 299 335 265 315 267 422 419 426 342 | " playing with their toys. They were running and marching a big trees. Ben and Lily wanted " | 0,0029 |
| 5 | "Lily and Ben were", T 0 | — | 337 299 322 265 282 295 433 426 342 397 | " playing in the park. They liked to play with their toys and run around the park. They saw" | — |
| 6 | "Tom had a red ball", 3, T 0,7, top-k 40, top-p 0,95, min-p 0,05, rep 1,1 | 0.7202267838, 0.0386621605, 0.4561921926 | 426 346 397 355 267 337 335 345 267 422 | ". He liked to play with his toys and make it flowers. One day, he saw a big cat on the gro" | 0,0014 |

Vektor 1 dan 2 memakai barisan `uniform` yang sama, sehingga delapan token pertamanya identik. Ini contoh bagus untuk menunjukkan bahwa seed mengunci barisan acak, bukan teks. Vektor distribusi (langkah 0, "Once upon a time"): T 1 → `,` 0,9688, ` there` 0,0287. T 1 + top-k 5 → `,` 0,9705, ` there` 0,0288, ` in` 0,0003 (sama dengan R13).

**Kasus tepi.**
- T = 0 → cabang argmax.
- top-k = 1 atau top-p sangat kecil → greedy.
- min-p = 1 → hanya argmax (dan yang seri).
- Prompt kosong → hanya BOS.
- Prompt > 512 token → potong kiri dengan peringatan.
- Token BOS terpilih → berhenti dengan label "akhir cerita".
- Semua token termask (tidak mungkin di lab ini) → tampilkan error, jangan NaN.

### 7.2 `lab-pohon-generasi-3d` — Pohon Kemungkinan Lanjutan (3D, aset nyata)

**Tujuan.** Dari satu prompt, gambar pohon lanjutan beberapa langkah dengan peluang nyata. Jalur greedy, beam, dan satu jalur sampling diberi warna. *Yang harus disadari:* tiap jawaban hanyalah satu jalur dari pohon yang sangat besar. Pohon 3 × 3 × 3 di bawah hanya mencakup 55% massa, dan \(512^{10}\approx1{,}24\cdot10^{27}\) jalur ada untuk 10 token.

**Data.** Forward 260K per simpul. Untuk kedalaman d dan cabang b dibutuhkan \(\sum_{i<d}b^i\) forward atas prefiks pendek. Dengan d ≤ 4 dan b ≤ 4 jumlahnya ≤ 85, cukup cepat di browser.

**Algoritma.**
- `LM.tree(model, ids, {depth, branch})`: BFS. Tiap simpul menyimpan `{tok, p, cum = Π p, logp = Σ log p}`.
- Jalur greedy = argmax tiap tingkat.
- Jalur beam = `LM.beam(model, ids, {width, steps: depth})` dengan skor Σ log p.
- Jalur sampling = `pick(process(z, ctx, o), rng.uniform())` dengan seed. Simpul hasil sampling yang tidak termasuk b teratas ditambahkan sebagai simpul ekstra.
- Klik simpul → prefiks baru = jalur ke simpul itu, lalu pohon dihitung ulang.

**Kontrol:** prompt (default "Lily and Ben were"); kedalaman 1–4 (default 3); cabang 2–5 (default 3); lebar beam 2–5 (default 3); seed dan T untuk jalur sampling (default 1948, 1,0); "kembali ke akar".

**Visual** (`V3.tree`): kedalaman pada sumbu x, saudara disebar pada y–z. Ukuran bola ∝ p, tebal sisi ∝ p, label teks token. Warna: greedy oranye, beam biru, sampling hijau. Readout: massa yang tercakup pohon (Σ cum daun), log p tiap jalur berwarna, dan hitungan \(V^n\) vs \(n\,b\,V\).

**Vektor uji** (`compute_e.py`):
1. Akar "Lily and Ben were", tingkat 1: ` play` 0,3593, ` t` 0,2007, ` friend` 0,0770.
2. Tingkat 2: di bawah ` play` → `ing` 0,9964, `ed` 0,0008, `c` 0,0007. Di bawah ` t` → `w` 0,7791, `e` 0,0826, `r` 0,0606. Di bawah ` friend` → `s` 0,9874, ` T` 0,0068, ` S` 0,0009.
3. Massa 27 daun (d = 3, b = 3) = 0,5531.
4. Sepuluh langkah: greedy " playing in the park. They li" (Σ log p −3,7964). Beam 3 " twins who liked to" (−3,2745). Beam 3 untuk "Once upon a time" = greedy ", there was a little girl named Lily" (−1,1576).
5. Hitungan: V = 512, n = 10, b = 3 → 15.360 kandidat dinilai vs \(1{,}24\cdot10^{27}\).

**Kasus tepi.** BOS sebagai anak → simpul daun "akhir". Prefiks > 512 token → nonaktifkan klik. Cabang > jumlah token berpeluang > 0 → tampilkan yang ada saja.

### 7.3 `lab-penalti` — Memutus Lingkaran Pengulangan (2D, aset nyata)

**Tujuan.** Pakai prompt yang membuat model berulang. Slider penalti menunjukkan logit token yang baru dipakai ditekan dan lingkaran putus. *Yang harus disadari:* penalti menolong, tetapi berlebihan merusak kata yang memang harus berulang.

**Data.** 260K, prompt default `Lily said, "I like it. I like it. I like it.` (ids dari `encode`), greedy.

**Algoritma.** `process` dengan `rep`, `freq`, atau `pres` (§7.0), lalu greedy. Deteksi lingkaran: 4-gram ID yang muncul ≥ 2 kali di keluaran diberi sorotan. distinct-4 = (4-gram unik)/(jumlah 4-gram). Panel "kata wajib berulang" memakai prompt kedua, "Lily and Ben were friends. One day, Lily and", dan menampilkan p(` B`, id 368) per θ.

**Kontrol:**
- jenis penalti: repetition θ 1,0–2,0 (langkah 0,05), frequency 0–2, presence 0–2
- jendela: seluruh konteks (perilaku transformers) atau 64 token terakhir (llama.cpp `repeat_last_n`)
- mode greedy/sampling (T, seed)
- langkah 40–160 (default 120)
- tombol "sapu θ" (menjalankan 6 nilai dan menggambar kurva distinct-4)

**Visual.** Teks dengan 4-gram berulang disorot merah. Diagram batang 10 logit teratas sebelum dan sesudah penalti, dengan token yang ada di konteks diberi garis miring. Kurva distinct-4 terhadap θ. Kartu "nama tokoh": p(` B`) terhadap θ.

**Vektor uji** (`compute_c.py`, `compute_d.py`):
1. θ = 1,0, 120 token: distinct-4 0,752. Teks memuat "They did not know what to do." tiga kali berturut-turut.
2. θ = 1,1, 80 token: distinct-4 0,987, awal `"` + baris baru + "Lily was very excited to see the birds and put on her favorite bird."
3. θ = 1,3: distinct-4 1,000. θ = 2,0: distinct-4 1,000 tetapi rusak: "Lily was very excited to separat all the pretending than her mommy and daddy went outsides instand…"
4. Langkah 1: ` I` (id 359, ada di konteks) logit 14,706, p 0,2410 → θ 1,3: logit 11,312, keluar dari 6 besar. `"` (id 436) p 0,3731 → 0,4879.
5. p(` B`) = 0,8386 / 0,5291 / 0,0897 / 0,0161 / 0,0009 untuk θ = 1,0 / 1,1 / 1,3 / 1,5 / 2,0.
6. frequency 0,5 dan presence 1,0 (80 token): distinct-4 1,000, teks tetap wajar.

**Kasus tepi.** θ < 1 (menguatkan pengulangan) boleh ditunjukkan sebagai "anti-penalti" dengan peringatan. Logit negatif dikali θ, bukan dibagi (uji: z = −2, θ = 2 → −4). Frequency dan presence aditif tidak bergantung tanda logit.

### 7.4 `lab-constrained` — Decoding Terkekang oleh Automaton (2D, aset nyata)

**Tujuan.** Pilih kekangan. Automaton dan keadaan aktifnya digambar. Di tiap langkah, token tidak sah ditutup lalu sisanya dinormalkan ulang. *Yang harus disadari:* format dijamin oleh algoritma, bukan oleh kepatuhan model, dan isi tetap bisa salah.

**Data.** Sumber peluang utama adalah 260K. Sumber alternatif adalah language model eksak Bahasa Mini (`TXT.mini.nextDist`, token kata).

**Pemetaan ke vocabulary** (deliverable 6):
- `str(t)` = potongan token apa adanya, termasuk spasi di depan. Token byte `<0xNN>` dipetakan ke `chr(NN)` (3–258, hanya ASCII < 128).
- Token 0, 1, 2 tidak pernah sah selama automaton belum selesai.
- `allowed[q][t] = run(q, str(t)) != null`, dengan `run` membaca karakter demi karakter.
- Dihitung malas per keadaan dan di-cache: ≤ 33 keadaan × 512 token.
- Generasi berhenti saat keadaan final tercapai. Ketiga kekangan punya keadaan final tanpa transisi keluar.
- Sepuluh digit punya dua token masing-masing (karakter 477 `0`, 475 `1`, 479 `2`, 472 `3`, 484 `4`, 480 `5`, 490 `6`, 491 `7`, 487 `8`, 483 `9`; byte 51–60), sehingga keduanya sah. Ini contoh tokenisasi ganda.

**Spesifikasi automaton:**
- **K1 pilihan tertutup:** trie karakter atas `[" red", " blue", " green", " pink"]` lalu `.` → final. Prompt default "Lily's favorite color was". 19 keadaan. Kata-kata ini dipecah encoder kanonik menjadi `' r' 'ed'`, `' b' 'l' 'u' 'e'`, `' g' 're' 'en'`, `' p' 'in' 'k'`, tetapi automaton juga menerima pemecahan lain.
- **K2 tanggal DD-MM-20YY:** regex `(0[1-9]|[12][0-9]|3[01])-(0[1-9]|1[0-2])-20[0-9]{2}`. 14 keadaan. Transisi: 0 —`0`→1, —`12`→2, —`3`→3; 1 —`1-9`→4; 2 —`0-9`→4; 3 —`01`→4; 4 —`-`→5; 5 —`0`→6, —`1`→7; 6 —`1-9`→8; 7 —`012`→8; 8 —`-`→9; 9 —`2`→10; 10 —`0`→11; 11 —digit→12; 12 —digit→13 (final). Prompt "The party was on".
- **K3 struktur:** `{"nama": "` (rantai literal keadaan 0–10) → huruf `[A-Za-z]` 1–8 (keadaan 11–18; `"` keluar ke 19) → `, "umur": ` (rantai 19–29) → `[1-9]` (30) → opsional satu digit (31) → `}` (32, final). Prompt "Lily was five years old. Her data:".
- **Bahasa Mini (opsional):** pilihan tertutup atas kata HEWAN sesudah "hewan budi adalah". Menurut tabel dunia (FOUNDATION-SPEC §4) token berikutnya adalah `anjing` dengan peluang 1. Bila pembaca mengekang ke {kucing, ayam}, massa sah = 0. Ini kasus tepi renormalisasi (lihat bawah) dan demonstrasi tajam "format dijamin, isi salah". Nilai ini diturunkan dari tabel dunia, bukan dijalankan. Builder memverifikasinya dengan `TXT.mini.nextDist`.

**Algoritma.**

```text
q = 0
loop:
  if q final: berhenti
  z = model.step(tok)
  m = allowed(q)
  massa = Σ_{m} softmax(z)
  z' = z bila m, -Inf bila tidak
  t = argmax(z')  atau  pick(process(z', ctx, o), u)
  q = run(q, str(t))
  tampilkan(q, m, massa, argmax tanpa kekangan)
```

**Kontrol:** kekangan (K1, K2, K3, Bahasa Mini); prompt (bisa disunting); mode greedy/sampling (T, seed); tombol langkah/jalankan; toggle "tampilkan semua token sah"; toggle "matikan kekangan" untuk perbandingan.

**Visual.**
- Graf automaton (lingkaran keadaan, sisi berlabel kelas karakter, keadaan aktif menyala).
- Grid 16 × 32 sel (512 token) dengan sel sah menyala.
- Diagram batang: abu-abu = peluang asli, biru = sesudah mask dan renormalisasi.
- Readout "massa sah" dan "token sah".
- Kartu peringatan bila massa sah < 0,01: "model tidak ingin menulis ini — format dipaksa".

**Vektor uji** (greedy, `compute_c.py`; K2 dan JSON juga dicek dengan xgrammar 0.2.9):
1. **K1** → ` green.`, ids `[298, 420, 411, 411, 416, 426]` (`' g' 'r' 'e' 'e' 'n' '.'`). Langkah 0: 6 token sah, massa 0,132, argmax tanpa kekangan ` a`, renormal ` g` 0,3612, ` r` 0,2874, ` ` 0,1522. Massa sah per langkah 0,132 / 0,357 / 0,00002 / 0,0055 / 0,0000 / 0,335.
2. **K2** → `30-05-2000`, ids `[472, 477, 464, 477, 480, 464, 479, 477, 477, 477]`. Langkah 0: 8 token sah (`0`–`3` karakter dan byte), massa ≈ 0,0000, renormal `3` 0,4948, `0` 0,4700, `2` 0,0219. xgrammar `compile_regex` memberi string yang sama.
3. **K3** → `{"nama": "Yes", "umur": 30}`. Token pertama wajib `<0x7B>` (id 126, satu-satunya yang sah). Sesudah `{"nama":`, massa token sah mencapai 0,961 tanpa paksaan, dan hampir semuanya di ` "` (renormal 0,9943). Model meniru pola dari konteks.
4. **K3 sampling** T 1,0, seed 7 → `{"nama": "Yesouldm", "umur": 30}`.
5. **JSON Schema xgrammar** (`nama` string maxLength 8, `umur` integer 1–99, `any_whitespace=False`) → `{"nama": "Yes, it'", "umur": 30}`. Bitmask awal: 1 token sah (`<0x7B>`).

**Kasus tepi.**
- Massa sah = 0 di bawah model (Bahasa Mini eksak): renormalisasi akan membagi nol, jadi pakai seragam atas token sah dan tampilkan peringatan.
- Token yang melewati keadaan final di tengah token (misalnya `.` plus spasi): tidak sah karena final tanpa transisi.
- Prompt yang membuat token pertama harus berupa spasi: spasi dummy llama2.c hanya ada di awal prompt, bukan di keluaran.

### 7.5 `lab-speculative` — Draft Cepat, Verifikasi Teliti (2D, aset nyata)

**Tujuan.** Draft n-gram mengusulkan k token, model 260K memverifikasi, dan token diterima atau ditolak sesuai aturan. Readout menampilkan tingkat penerimaan dan percepatan. *Yang harus disadari:* percepatan bergantung pada seberapa sering draft sejalan dengan model besar, dan hasilnya tetap setara.

**Data.**
- Draft "bigram korpus" memakai `draft_bigram_penuh` dari sidecar: 212 konteks, 3.935 entri, dari 100 cerita buatan 260K (mulberry32 seed 10001–10100, T 1, ≤ 200 langkah). \(q(x\mid\text{prev})\) = hitungan/jumlah baris. Bila konteks tidak ada, pakai unigram.
- Draft "prompt lookup" mencari kemunculan terakhir 2 token terakhir di konteks dan mengusulkan k token sesudahnya. Draft ini deterministik: \(q\) = one-hot, sehingga peluang terima = \(p(x)\).
- Target: 260K.

**Algoritma** (sama dengan §2.7). Urutan RNG normatif pada mode sampling:
1. k `uniform` untuk draft.
2. Satu `uniform` per token draft yang dievaluasi, untuk keputusan terima.
3. Satu `uniform` untuk resampling dari \((p-q)_+\) atau untuk token bonus.

Mode greedy tidak memakai RNG: terima bila argmax target = token draft. KV cache dipotong kembali ke posisi token terakhir yang diterima.

**Kontrol:** k 1–8 (default 4); mode greedy/sampling; T 0,5–1,5 (default 1,0); draft (bigram korpus / prompt lookup); seed (default 100); "jalankan 60 token"; toggle "tampilkan p/q per token".

**Visual.**
- Linimasa iterasi: kotak draft abu-abu, diterima hijau, ditolak merah dengan token pengganti oranye, token bonus biru.
- Panel kecil per token: batang \(p(x)\) dan \(q(x)\) serta peluang terima \(\min(1,p/q)\).
- Readout: α empiris = diterima/dievaluasi; token per verifikasi; E teoretis \((1-\alpha^{k+1})/(1-\alpha)\) untuk α saat ini; dan "percepatan = token per forward target". Beri catatan: "di GPU ≈ percepatan waktu karena decode dibatasi bandwidth memori; di browser ini verifikasi k token butuh ±k kali komputasi".

**Vektor uji** (`compute_d.py`, draft bigram penuh):
1. Greedy, k = 4, "Once upon a time", 60 token: teks identik dengan greedy biasa (", there was a little girl named Lily. She loved to play outside in the park. One day, she saw a big, red ball.").
2. Satu posisi: \(p=(0{,}5;0{,}3;0{,}2)\), \(q=(0{,}2;0{,}6;0{,}2)\) → peluang terima (1; 0,5; 1), β = 0,7, sisa (1; 0; 0), keluaran = \(p\).
3. Rata-rata lima prompt ("Once upon a time", "Lily and Ben were", "Tom had a red ball", "One day, a little bird", "The sun was shining"; seed 100–104; 60 token). Token per verifikasi: greedy k = 1 / 2 / 4 → 1,392 / 1,576 / 1,673; sampling T 1 k = 1 / 2 / 4 → 1,277 / 1,416 / 1,502.
4. Rumus: α 0,7, k 4 → E = 2,773; α 0,9, k 4 → 4,095; α 0,335, k → ∞ → 1,504.
5. Sampling T 1, k 4, seed 100, "Once upon a time" → awal ", in a small, there was a little girl named Lily. She was a very reindeerher of spaceship…". Teks ini sah sebagai sampel 260K, hanya urutan acaknya berbeda dari sampling biasa.

**Kasus tepi.**
- \(q(x)=0\) tidak mungkin karena x diambil dari q. Pada prompt lookup, q one-hot.
- Semua k diterima → token bonus.
- Konteks draft kosong → unigram.
- k besar dengan α kecil → token per verifikasi mendatar di \(1/(1-\alpha)\). Tampilkan garis asimtot.

## 8. Spesifikasi gambar, diagram & storyboard video

**G1 — Pipeline dari logit ke token.** Rantai kotak kiri ke kanan:
- `model` → `logit z (512)` → `logit bias` → `repetition penalty` → `mask kekangan` → `temperature` → `top-k` → `top-p` → `min-p` → `softmax` → `pick (RNG, u)` → `token` → panah balik "tempel ke konteks".
- Di bawah tiap kotak, angka contoh 8 token: T 0,7 → p ` play` 0,5719; top-k 5 → 0,5903; top-p 0,8 → 0,6961.
- Dua catatan samping: "warper (T, top-k, top-p, min-p) hanya dipasang bila do_sample=True (transformers)" dan "llama.cpp: temperature di akhir".
- Diadaptasi dari kode `_get_logits_processor` transformers 5.27.1 dan README llama.cpp.

**G2 — Empat pemotongan berdampingan.** Empat panel batang pada 8 token yang sama:
- (a) temperature 0,7: 0,5719 / 0,2497 / 0,0634 / 0,0542 / 0,0297 / 0,0124 / 0,0117 / 0,0069, dengan bayangan distribusi T = 1;
- (b) top-k 5: lima batang 0,5903 / 0,2578 / 0,0654 / 0,0559 / 0,0307;
- (c) top-p 0,8: garis kumulatif menyentuh 0,8 di token kedua, menyisakan 0,6961 / 0,3039;
- (d) min-p 0,1 pada distribusi T 0,7: garis ambang 0,0572 = 0,1 × 0,5719, menyisakan 3 token 0,6462 / 0,2822 / 0,0716.
- Teks kecil: "temperature membentuk ulang, tiga lainnya memotong lalu menormalkan ulang".

**G3 — Automaton kekangan dan mask token.** Kiri: DFA K2 (14 keadaan dalam satu baris berliku, sisi berlabel `0`, `1-9`, `-`, …). Keadaan 5 (sesudah `30-`) menyala. Kanan: grid 16 × 32 = 512 token dengan hanya 4 sel menyala (`0`, `1`, `<0x30>`, `<0x31>`). Bawah: batang peluang asli (massa sah 0,00005) vs sesudah renormalisasi (`0` 0,9869, `1` 0,0131). Diadaptasi dari gagasan indeks Willard & Louf (2023).

**G4 — Speculative decoding.** Tiga lajur:
1. Draft mengusulkan 4 token (kotak abu-abu bernomor).
2. Satu kotak besar "verifikasi paralel" mengeluarkan 5 distribusi \(p_1\dots p_5\).
3. Keputusan: token 1–2 diterima (hijau), token 3 ditolak (merah), token pengganti diambil dari \((p-q)_+\) (oranye), token 4 dibuang (abu-abu pudar).

Sisipan kecil berisi contoh tiga token (p, q, peluang terima, sisa) dan rumus \(\mathbb{E}[\#]=(1-\alpha^{k+1})/(1-\alpha)\). Diadaptasi dari Algoritma 1 Leviathan dkk. (2022).

**G5 — Peta tombol: lokal vs API frontier (24 Des 2026).** Matriks baris × kolom. Simbol sel: ✓ tersedia, ✗ ditolak (400), ⊘ diabaikan, — tidak ada parameternya, ? tidak dicek.

| Tombol | Lokal (transformers / llama.cpp) | GPT-6.3 Astra | GPT-6 Luna (effort `none`) | Claude Opus 5.6 | Gemini 4 (Carbon) | Grok |
|---|---|---|---|---|---|---|
| temperature | ✓ | ✗ (tanpa effort `none`) | ✓ | ✗ (bahkan default) | ⊘ | ? |
| top_p | ✓ | ✗ | ✓ | ✗ | ⊘ | ? |
| top_k | ✓ | — | — | ✗ | ⊘ / ✗ (sumber bertentangan, §15) | ? |
| min_p | ✓ (`min_p`) | — | — | — | — | — |
| frequency/presence penalty | ✓ (llama.cpp; transformers tidak bawaan) | ? | ? | — | ? | ✗ / ⊘ |
| logit bias | ✓ (`sequence_bias`) | ? | ? | — | ? | ? |
| stop sequence | ✓ (`stop_strings`) | ? | ? | ? | ? | ✗ (model reasoning) |
| logprobs | ✓ (`output_scores`, `output_logits`) | ✗ | ✓ | — | ? | ? |
| prefill | ✓ (`continue_final_message`) | — | — | ✗ | ✗ | ? |
| structured output | ✓ (xgrammar, llguidance, outlines) | ✓ (Structured Outputs) | ✓ | ✓ | ✓ | ? |
| keputusan bertipe | — | — | ✓ (Decisions API) | — | ✓ (Gemini Decision) | ? |

Setiap kolom diberi catatan sumber dan tanggal (§2.8). Sel "?" sengaja dibiarkan "tidak dicek". Jangan diisi tebakan.

**Storyboard video `v-sampling`** (60 detik; satu distribusi melewati temperature, top-k, top-p; data 8 token nyata 260K):

| Adegan | Durasi | Visual | Teks di layar |
|---|---|---|---|
| 1 | 0–8 s | prompt "Lily and Ben were" mengetik; 8 batang logit muncul (14,06 … 10,97) | "Model hanya memberi skor untuk tiap token" |
| 2 | 8–18 s | logit berubah jadi peluang (softmax); batang ` play` 0,44, ` t` 0,25 … | "Softmax: skor → peluang (jumlah = 1)" |
| 3 | 18–30 s | slider T bergeser 1,0 → 0,7; batang tinggi makin tinggi (0,44 → 0,57) | "Temperature 0,7: distribusi menajam" |
| 4 | 30–40 s | tiga batang terkecil memudar; sisa lima dinormalkan ulang (0,59 …) | "Top-k 5: hanya 5 kandidat" |
| 5 | 40–52 s | garis kumulatif naik 0,59 → 0,85 dan melewati 0,8; tiga batang hilang | "Top-p 0,8: himpunan terkecil bermassa ≥ 0,8" |
| 6 | 52–60 s | dua batang tersisa (0,70 / 0,30); jarum acak jatuh ke ` play` | "Yang menulis teks: aturan pemilihan, bukan model" |

## 9. Kesalahan umum, miskonsepsi & tips debugging

**Miskonsepsi wajib:**
1. **"Temperature 0 membuat model selalu benar."** T = 0 hanya berarti selalu mengambil token berpeluang tertinggi. Kalau model salah, ia salah secara konsisten. Greedy 260K mengarang cerita yang sama tiap kali dan masuk lingkaran "They did not know what to do." Di API frontier, T = 0 bahkan tidak bisa dikirim lagi: OpenAI GPT-6 Astra tidak mendukungnya, Anthropic menolak, Gemini mengabaikan. Keluaran juga tetap bisa berbeda karena batch variance.
2. **"Keluaran JSON yang sah berarti isinya benar."** Constrained decoding menjamin sintaks, bukan fakta. `{"nama": "Yes", "umur": 30}` sah tetapi salah. Massa sah yang kecil (≈ 0 di K2) justru tanda model "tidak setuju".
3. **"Speculative decoding menurunkan kualitas."** Aturan \(\min(1,p/q)\) ditambah resampling dari \((p-q)_+\) memberi distribusi persis \(p\) (bukti §2.7, cek numerik 1,7·10⁻¹⁶). Kualitas draft hanya memengaruhi kecepatan. Pengecualian: varian *lossy* yang sengaja melonggarkan aturan.
4. **"Seed yang sama menjamin keluaran identik di mana pun."** Seed mengunci RNG, bukan logit. Batch size (9,5·10⁻⁵ di CPU ini), perangkat, versi kernel, dan library mengubah logit. Bila dua token hampir seri, pilihannya berbalik. Di browser, RNG JavaScript bahkan berbeda dari `torch.multinomial`.
5. **"Semua API mengizinkan mengatur temperature."** Per 24 Des 2026, OpenAI (GPT-6 Astra; GPT-6.x di luar effort `none`), Anthropic (sejak Opus 4.7), dan Google (sejak 21 Jul 2026) menolak atau mengabaikannya pada model terbaru.

**Kesalahan umum builder dan pembaca:**
- Membagi dengan T = 0 → `inf`/NaN. Buat cabang argmax.
- Menerapkan top-p pada peluang yang belum dinormalkan, atau dengan kumulatif menurun yang membuang token "pelintas". Gunakan semantik §7.0.
- Lupa bahwa top-k menyimpan token seri.
- Mengira `output_scores` = logprob asli model, padahal itu logit sesudah prosesor. Pakai `output_logits` untuk distribusi asli.
- Mengira `GenerationConfig().top_k` = 50, padahal `None`. Nilai 50 baru muncul saat `generate` mengisi default.
- Untuk 260K, memakai `eos_token_id=2`. Cerita berakhir di BOS = 1.
- Kekangan yang lupa token byte (`{` = `<0x7B>`) membuat automaton macet di langkah 0. Kekangan yang lupa spasi di depan token (` g`) membuat pilihan tertutup tidak pernah cocok.
- Melaporkan percepatan speculative dalam waktu jam dinding di browser. Laporkan token per forward target.
- Repetition penalty juga menghukum token di prompt (perilaku transformers). Pakai `prompt_ignore_length` bila tidak diinginkan.

**Tips debugging:**
- (1) Cetak 10 token teratas sebelum dan sesudah setiap prosesor.
- (2) Uji `process` dengan vektor 8 token (§2.3): hasil akhir harus [0,6961; 0,3039].
- (3) Untuk paritas JS ↔ Python, bandingkan barisan `uniform` dulu (vektor 3 angka §7.1), baru ID token.
- (4) Untuk kekangan, catat "massa sah" per langkah. Nilai 0 berarti renormalisasi gagal, jadi pasang fallback seragam.
- (5) Untuk speculative, uji dulu dengan draft = target (α = 1, semua diterima) dan draft seragam (α kecil). Keluaran greedy harus identik dengan greedy biasa.

## 10. Bank soal kuis

1. Model 260K memberi p(`,`) = 0,9688 sesudah "Once upon a time". Dengan min-p 0,1, berapa token tersisa?
   - Opsi: (0) 1 · (1) 5 · (2) 16 · (3) semua 512
   - Jawaban: 0. Ambang 0,1 × 0,9688 = 0,0969. Hanya `,` yang melebihinya; ` there` (0,0287) gugur.
2. Logit 8 token pada T = 0,7 lalu top-k 5 memberi [0,5903; 0,2578; 0,0654; 0,0559; 0,0307]. Top-p 0,8 menyisakan berapa token, dan berapa peluang token pertama sesudah renormalisasi?
   - Opsi: (0) 1 token, 1,0 · (1) 2 token, 0,6961 · (2) 3 token, 0,6462 · (3) 5 token, 0,5903
   - Jawaban: 1. Kumulatif 0,5903 → 0,8481 ≥ 0,8, jadi tersisa 2 token. 0,5903/0,8481 = 0,6961.
3. Beam search lebar 3 pada vocabulary 512 selama 10 langkah menilai berapa kandidat, dibanding pencarian menyeluruh?
   - Opsi: (0) 30 vs 5.120 · (1) 15.360 vs ±1,24·10²⁷ · (2) 512¹⁰ vs 3¹⁰ · (3) 1.536 vs 512¹⁰
   - Jawaban: 1. Beam menilai n·b·V = 10·3·512 = 15.360 kandidat. Pencarian menyeluruh perlu 512¹⁰ ≈ 1,24·10²⁷ barisan.
4. Repetition penalty θ = 2 pada token di konteks yang logitnya −3 menghasilkan…
   - Opsi: (0) −1,5 · (1) −6 · (2) 1,5 · (3) −3 (tidak berubah)
   - Jawaban: 1. Logit negatif dikali θ (makin negatif), logit positif dibagi θ. Keduanya menurunkan peluang.
5. Draft dengan tingkat penerimaan α = 0,8 dan k = 4. Berapa harapan jumlah token per verifikasi?
   - Opsi: (0) 4,00 · (1) 3,36 · (2) 1,80 · (3) 5,00
   - Jawaban: 1. (1 − 0,8⁵)/(1 − 0,8) = (1 − 0,32768)/0,2 = 3,36.
6. Satu posisi speculative: p = (0,5; 0,3; 0,2), q = (0,2; 0,6; 0,2), draft mengusulkan token kedua. Berapa peluang token itu diterima, dan dari mana pengganti diambil bila ditolak?
   - Opsi: (0) 1; tidak ada pengganti · (1) 0,5; dari (1, 0, 0) · (2) 0,3; dari p · (3) 0,6; dari q
   - Jawaban: 1. min(1, 0,3/0,6) = 0,5. Sisa (p − q)₊ = (0,3; 0; 0) dinormalkan menjadi (1; 0; 0).
7. Mengapa constrained decoding pada 260K bisa menghasilkan " green" sebagai `' g' 'r' 'e' 'e' 'n'`?
   - Opsi: (0) Tokenizer rusak · (1) Mask hanya memeriksa apakah string token sah terhadap automaton, sehingga pemecahan non-kanonik ikut sah · (2) Model dilatih dengan pemecahan karakter · (3) Temperature terlalu tinggi
   - Jawaban: 1. Automaton bekerja di tingkat karakter. Semua token yang konsisten diizinkan, termasuk pemecahan yang tidak pernah dilihat model saat training (massa sah 0,00002).
8. Kalimat 15 token punya Σ logprob = −1,5021. Berapa perplexity-nya?
   - Opsi: (0) 1,105 · (1) 1,502 · (2) 4,49 · (3) 0,905
   - Jawaban: 0. exp(1,5021/15) = exp(0,1001) ≈ 1,105.
9. Di transformers 5.27.1, `model.generate(x, do_sample=True)` tanpa argumen lain…
   - Opsi: (0) sampling penuh atas 512 token · (1) sampling dengan top-k 50, paling banyak 20 token baru · (2) greedy · (3) error karena temperature kosong
   - Jawaban: 1. Default global v5: `top_k=50` (terukur 50 entri hingga di `scores[0]`) dan `temperature=1.0`. Panjang memakai default model-agnostik prompt + 20. `GenerationConfig()` kosong tidak berarti tanpa pemotongan.
10. Per 24 Des 2026, apa yang terjadi bila request ke Gemini 4 Carbon mengirim `temperature=0.2`?
    - Opsi: (0) Distribusi menajam · (1) Error 400 · (2) Diabaikan; dokumen menyatakan Interactions API mengabaikan nilai dalam rentang tanpa peringatan (HTTP 200) · (3) Teks menjadi deterministik
    - Jawaban: 2. Parameter itu deprecated sejak 21 Jul 2026. Yang berbahaya: tidak ada error, jadi kode tampak berhasil.
11. Thinking Machines menjalankan 1.000 completion pada temperature 0 dan mendapat 80 completion unik. Penyebab utama menurut mereka adalah…
    - Opsi: (0) RNG sampling · (1) Batch size yang berubah-ubah mengubah urutan penjumlahan (tidak batch-invariant) · (2) Watermark · (3) Model dilatih ulang tiap jam
    - Jawaban: 1. Dengan kernel batch-invariant, ke-1.000 completion identik.
12. Kekangan tanggal pada 260K menghasilkan `30-05-2000` dengan massa sah ≈ 0 di hampir semua langkah. Kesimpulan yang benar adalah…
    - Opsi: (0) Model tahu tanggal pesta · (1) Format dijamin algoritma; isinya dipilih dari distribusi yang dipaksa dan tidak bermakna · (2) Kekangan gagal · (3) Temperature terlalu rendah
    - Jawaban: 1. Massa sah ≈ 0 berarti model hampir tidak pernah ingin menulis digit di sini. Algoritma memaksanya, jadi isi tanggal tidak punya dasar.

## 11. Latihan & rancangan kode pendamping

**Latihan:**
1. *(Hitung tangan, lalu cek dengan lab.)* Ambil logit 8 token §2.3. Hitung distribusi sesudah T = 1,3, lalu min-p 0,1. Bandingkan jumlah token tersisa dengan top-p 0,9 pada T yang sama, dan jelaskan perbedaannya. *Kunci [dihitung verifikator]:* p sesudah T 1,3 = 0,3605 / 0,2307 / 0,1103 / 0,1013 / 0,0733 / 0,0459 / 0,0445 / 0,0335. Min-p 0,1 (ambang 0,0361) menyisakan 7 token, sedangkan top-p 0,9 menyisakan 6 (kumulatif 0,8761 → 0,9220 di token keenam). Pada vocabulary 8 token yang hampir datar, min-p justru lebih longgar daripada top-p; bandingkan dengan 512 token pada T 1,5 di §2.3 (10 vs 32).
2. *(Kode.)* Tulis prosesor `FrequencyPresencePenalty(LogitsProcessor)` untuk transformers. Prosesor ini tidak ada bawaannya di 5.27.1. Uji pada prompt pengulangan §7.3 dan bandingkan distinct-4 dengan `repetition_penalty=1.3`.
3. *(Eksperimen.)* Ganti draft bigram dengan draft "trigram" dari korpus yang sama. Ukur token per verifikasi untuk k = 1, 2, 4 dan bandingkan dengan rumus \((1-\alpha^{k+1})/(1-\alpha)\). Mengapa α nyata tidak konstan antarposisi?

**Rancangan berkas:**

| Berkas | Tujuan | Antarmuka | Tingkat verifikasi | Keluaran yang diharapkan |
|---|---|---|---|---|
| `project/llm_mini/generate.py` (pemilik M26) | prosesor logit, pemilih, kekangan automaton, speculative decoding; dipakai `sample.py`, `grpo.py` (opsional), dan modul lanjut | `SamplingConfig` (dataclass: `temperature=1.0, top_k=0, top_p=1.0, min_p=0.0, repetition_penalty=1.0, frequency_penalty=0.0, presence_penalty=0.0, logit_bias=None, stop_ids=(), max_new_tokens=64`); `process_logits(logits[B,V], context[B,T], cfg) -> Tensor[B,V]`; `pick(probs[V], u) -> int`; `generate(model, idx, *, cfg=None, constraint=None, rng=None, use_cache=True, return_logprobs=False) -> (LongTensor[B,T+n], dict)`; `class DFAConstraint(transitions, finals, token_strings)` dengan `allowed(state) -> BoolTensor[V]`, `advance(state, tok) -> state`; `speculative_generate(target, draft_q, idx, k=4, cfg=None, rng=None) -> (ids, {'alpha', 'tokens_per_verify'})`; `speculative_step_distribution(p, q) -> Tensor` (distribusi keluaran eksak satu posisi) | [dijalankan] (inferensi `GPT` M13 dan 260K, tanpa training) | uji: `process_logits` = warper transformers (selisih < 1e-6); vektor 8 token → [0,6961; 0,3039]; greedy speculative = greedy; distribusi eksak = p (selisih < 1e-12); K2 → string cocok regex |
| `project/tests/test_generate.py` (usul; folder `tests/` milik bersama) | smoke test < 60 detik | pytest atau `python` langsung | [dijalankan] | 4 uji di atas lulus |
| `modules/m26-decoding-sampling/code/sampling_dari_nol.py` | numpy murni: T, top-k, top-p, min-p, penalti, pick mulberry32; membandingkan dengan transformers pada logit 260K yang sama | `python sampling_dari_nol.py --model <dir stories260K>` | [dijalankan] | tabel 12 kasus "token tersisa sama, selisih maks ~1e-7"; vektor 8 token; 6 vektor paritas §7.1 |
| `.../code/constrained_json.py` | xgrammar 0.2.9 pada 260K sebagai `LlamaForCausalLM` (permutasi Q/K §4.1): JSON Schema dan regex tanggal | `python constrained_json.py --model <dir>` | [dijalankan] (ringan, < 10 detik) | `{"nama": "Yes, it'", "umur": 30}` dan `30-05-2000`; bila xgrammar tidak terpasang, cetak instruksi `uv pip install xgrammar==0.2.9` dan keluar 0 |
| `.../code/speculative_sim.py` | bukti numerik kesetaraan (V = 5 eksak + Monte Carlo) dan simulasi 260K + draft bigram | `python speculative_sim.py --k 4 --mode sampling --seed 100` | [dijalankan] (±30 detik termasuk korpus draft; bisa memuat `draft_bigram_penuh`) | selisih eksak ~1e-16; token per verifikasi ±1,50 (T 1, k 4) |

Catatan antarmuka:
- `generate.py` memakai `rng.py` (mulberry32) bila `rng` diberikan, supaya vektor uji identik dengan browser. Tanpa `rng`, ia memakai `torch.Generator`.
- `GPT.forward(idx, targets)` dan KV cache mengikuti M13 (FOUNDATION-SPEC §3.4).
- M13 sudah punya `generate(...)` sederhana di `model.py`. `generate.py` menjadi versi lengkap tanpa mengubah hasil greedy M13.

## 12. Video YouTube terverifikasi

Semua lolos `tools/yt-verify.mjs` (24 Des 2026): `ok: true`, embeddable. Transkrip tidak tersedia ("caption fetch returned empty"), jadi bukti berasal dari judul, deskripsi, dan chapter.

| ID | Judul persis | Kanal | Durasi | Tanggal | Bahasa | Bagian | Alasan cocok | Bukti |
|---|---|---|---|---|---|---|---|---|
| `M4X07FFRKik` | Gentle Introduction to LLM Sampling: Greedy, Top-k, Top-p, and Temperature | neuralkian | 10:43 | 2026-10-10 | Inggris | `s-greedy-beam`, `s-sampling` | urutan sama dengan modul: logit → peluang → greedy → top-k/top-p → temperature (dekat 0, = 1, → ∞) | chapter "0:18 From logits to probabilities", "1:09 Greedy decoding", "2:18 Top-k and top-p", "5:11 Temperature", "9:10 Temperature to infinity" |
| `MkaazQttbpc` | The Secret Controls for your LLM: Temperature, Top-K, Top-P, etc | Gary Explains | 14:51 | 2026-05-27 | Inggris | `s-sampling`, `s-penalti` | satu-satunya kandidat yang membahas min-p dan repeat penalty untuk model lokal | deskripsi: "temperature, top-k, top-p, min-p, repeat penalty, and other sampling options" untuk "local large language models" |
| `S-8yr_RibJ4` | Speculative Decoding: When Two LLMs are Faster than One | Efficient NLP | 12:45 | 2023-10-12 | Inggris | `s-speculative` | algoritma dan alasan resampling dari sisa; perhatikan notasi p/q di video mungkin terbalik dari modul | chapter "2:27 - Algorithm", "4:48 - Rejection Sampling", "7:52 - Why sample (q(x) - p(x))+" |
| `l8gWQlrVOKQ` | How LLMs Get Faster Without Changing Their Outputs \| Speculative Decoding | Jia-Bin Huang | 24:34 | 2026-08-28 | Inggris | `s-speculative` (draft head, MTP) | dari rejection sampling sampai Medusa, MTP, EAGLE-1/2/3: deliverable 2 | chapter "2:08 Rejection sampling", "9:43 Medusa", "12:44 MTP: Multi-token prediction", "14:41 EAGLE…", "17:19 EAGLE-3…" |
| `F8wawX4YOTg` | How LLMs Are Forced to Output Valid JSON | Tales Of Tensors | 11:10 | 2026-08-08 | Inggris | `s-structured` | prompting vs grammar-constrained decoding; "invalid output impossible instead of unlikely" | deskripsi: "how grammar-constrained decoding makes invalid output impossible instead of unlikely" |

Kandidat lain yang lolos verifikasi tetapi tidak dipilih:
- `C9fFuaQo9cE` (Coursesteach, 8:54) dan `YMIQrH9BQK0` (bababoss, 15:37): tumpang-tindih dengan `M4X07FFRKik`, penontonnya sedikit.
- `I4DJA8XJ1CY`: 2:08, "This entire video was generated by an AI agent".
- `aWhxmtdPC9A`: tidak embeddable.
- `Y_Pf5u9yrC0`: 1:51, terlalu dangkal.
- `dhtRItV6ZzE`: 3:58, cadangan untuk `s-structured`.
- `KADrGwfSsEs`: promosi produk.
- `d4M4q0uOEC4`: tutorial llama.cpp, cadangan.

## 13. Referensi

**Paper** (semua [dicek] lewat halaman abstrak arXiv: judul, penulis, dan tanggal):
- Holtzman, Buys, Du, Forbes, Choi (2019; v2 2020). *The Curious Case of Neural Text Degeneration*. ICLR 2020. https://arxiv.org/abs/1904.09751 [dicek]
- Fan, Lewis, Dauphin (2018). *Hierarchical Neural Story Generation*. ACL 2018. https://arxiv.org/abs/1805.04833 [dicek]
- Keskar, McCann, Varshney, Xiong, Socher (2019). *CTRL: A Conditional Transformer Language Model for Controllable Generation*. https://arxiv.org/abs/1909.05858 [dicek]
- Vijayakumar dkk. (2016; v2 2018). *Diverse Beam Search: Decoding Diverse Solutions from Neural Sequence Models*. https://arxiv.org/abs/1610.02424 [dicek]
- Leviathan, Kalman, Matias (2022; v2 2023). *Fast Inference from Transformers via Speculative Decoding*. ICML 2023. https://arxiv.org/abs/2211.17192 [dicek] (HTML §3 dibaca sebagian)
- Chen, Borgeaud, Irving, Lespiau, Sifre, Jumper (2023). *Accelerating Large Language Model Decoding with Speculative Sampling*. https://arxiv.org/abs/2302.01318 [dicek]
- Willard, Louf (2023; v4). *Efficient Guided Generation for Large Language Models*. https://arxiv.org/abs/2307.09702 [dicek]
- Nguyen, Baker, Neo, Roush, dkk. (2024; v8 20 Nov 2025). *Turning Up the Heat: Min-p Sampling for Creative and Coherent LLM Outputs*. https://arxiv.org/abs/2407.01082 [dicek]
- Cai dkk. (2024). *Medusa: Simple LLM Inference Acceleration Framework with Multiple Decoding Heads*. https://arxiv.org/abs/2401.10774 [dicek]
- Li, Wei, Zhang, Zhang (2024; v3 2025). *EAGLE: Speculative Sampling Requires Rethinking Feature Uncertainty*. https://arxiv.org/abs/2401.15077 [dicek]
- Li, Wei, Zhang, Zhang (2025). *EAGLE-3: Scaling up Inference Acceleration of Large Language Models via Training-Time Test*. https://arxiv.org/abs/2503.01840 [dicek]
- Gloeckle dkk. (2024). *Better & Faster Large Language Models via Multi-token Prediction*. https://arxiv.org/abs/2404.19737 [dicek]
- Dong dkk. (2024; v3 2025). *XGrammar: Flexible and Efficient Structured Generation Engine for Large Language Models*. https://arxiv.org/abs/2411.15100 [dicek]
- Beurer-Kellner, Fischer, Vechev (2024). *Guiding LLMs The Right Way: Fast, Non-Invasive Constrained Generation*. https://arxiv.org/abs/2403.06988 [dicek]
- Tam dkk. (2024; v3). *Let Me Speak Freely? A Study on the Impact of Format Restrictions on Performance of Large Language Models*. https://arxiv.org/abs/2408.02442 [dicek] (judul dan metadata saja)
- He dkk. (Thinking Machines, 10 Sep 2025). *Defeating Nondeterminism in LLM Inference*. https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/ [dicek]

**Dokumentasi vendor** (semua dibaca 24 Des 2026):
- OpenAI changelog https://developers.openai.com/api/docs/changelog.md [dicek]
- Decisions https://developers.openai.com/api/docs/guides/decisions.md [dicek]
- Using GPT-6 Astra https://developers.openai.com/api/docs/guides/latest-model/gpt-6-astra.md [dicek]
- Using GPT-6.3 https://developers.openai.com/api/docs/guides/latest-model/gpt-6.3-astra.md [dicek]
- Reasoning https://developers.openai.com/api/docs/guides/reasoning.md [dicek]
- GPT-6 Luna https://developers.openai.com/api/docs/models/gpt-6-luna.md [dicek]
- Structured Outputs https://developers.openai.com/api/docs/guides/structured-outputs.md [dicek]
- Anthropic release notes https://platform.claude.com/docs/en/release-notes/overview [dicek]
- Opus 5.6 migration guide https://platform.claude.com/docs/en/models/opus-5-6/migration-guide [dicek]
- Anthropic structured outputs https://platform.claude.com/docs/en/build-with-claude/structured-outputs [dicek]
- Gemini changelog https://aistudio.google.com/docs/changelog.md (dialihkan dari ai.google.dev) [dicek]
- What's new Gemini 3.6 https://aistudio.google.com/docs/whats-new-gemini-3.6.md [dicek]
- What's new Gemini Carbon https://aistudio.google.com/docs/whats-new-gemini-4-carbon.md [dicek]
- Gemini Decisions API https://aistudio.google.com/docs/decisions-api.md [dicek]
- xAI reasoning https://docs.x.ai/docs/guides/reasoning [dicek]

**Mesin dan library:**
- vLLM Structured Outputs https://docs.vllm.ai/en/latest/features/structured_outputs/ [dicek]
- vLLM Batch Invariance https://docs.vllm.ai/en/latest/features/batch_invariance/ [dicek]
- llama.cpp `tools/cli/README.md` https://raw.githubusercontent.com/ggml-org/llama.cpp/master/tools/cli/README.md [dicek]
- transformers 5.27.1 (introspeksi kode terpasang: `generation/utils.py`, `logits_process.py`, `streamers.py`) [dicek]
- Dokumentasi teks generasi https://huggingface.co/docs/transformers/main_classes/text_generation (tidak dibuka)
- xgrammar https://github.com/mlc-ai/xgrammar (paket 0.2.9 dipasang dan dijalankan; repo tidak dibuka)
- llguidance https://github.com/guidance-ai/llguidance (tidak dibuka; versi dari uv)
- Halaman PyTorch Reproducibility https://docs.pytorch.org/docs/stable/notes/randomness.html dicoba dibuka, tetapi isinya tidak terbaca oleh `fetch-text`, sehingga tidak dikutip.
- Tool eksternal yang ditautkan spesifikasi: *Transformer Explainer* (Polo Club) https://poloclub.github.io/transformer-explainer/ [dicek] — GPT-2 (small) berjalan di browser dengan kontrol "Temperature", "Sampling", "Top-k", dan "Top-p" (dibaca 24 Des 2026). Cocok sebagai tautan pembanding di `lab-sampling-playground`: tombol yang sama pada model yang jauh lebih besar (vocabulary GPT-2 50.257 token).

**Cara membaca paper kunci:**
- **Holtzman dkk. (1904.09751).** Mulai dari gambar yang membandingkan peluang per token teks manusia dengan teks beam search: manusia tidak berada di puncak peluang. Lalu baca definisi nucleus sampling (satu persamaan) dan bagian degenerasi (pengulangan). Lewati evaluasi metrik yang detail. Pertanyaan pemandu: mengapa memaksimalkan peluang bukan tujuan yang benar untuk teks terbuka?
- **Leviathan dkk. (2211.17192).** Baca Algoritma 1, lalu §3.1 (jumlah token yang dihasilkan, rumus \((1-\alpha^{\gamma+1})/(1-\alpha)\)) dan §3.3 (walltime dengan biaya relatif \(c\)). Baca lampiran bukti bahwa sampelnya berdistribusi \(p\) dengan pena di tangan, dibandingkan dengan bukti satu baris §2.7. Notasi paper: \(M_p\) target, \(M_q\) draft, γ = k.
- **Willard & Louf (2307.09702).** Inti paper adalah gagasan "indeks": untuk tiap keadaan FSM, himpunan token yang sah dihitung sekali. Baca contoh regex kecilnya dan coba ulang dengan K2 di §7.4. Bagian grammar bebas konteks boleh dibaca sekilas. Pembaca pemula cukup memahami bahwa mask dihitung dari automaton, bukan dari model.
- **Nguyen dkk. (2407.01082).** Baca definisi min-p dan perbandingan visual dengan top-p pada temperature tinggi. Hati-hati: judul paper berubah antarversi (v8, Nov 2025), jadi kutip dengan versi.
- **Chen dkk. (2302.01318).** Karya independen dengan aturan yang sama. Notasinya terbalik: \(q\) = target, \(p\) = draft. Sadari ini sebelum membandingkan dengan Leviathan atau video `S-8yr_RibJ4`.

## 14. Glosarium modul

- **Greedy decoding**: kebijakan decoding yang selalu memilih token berpeluang tertinggi di tiap langkah. Deterministik pada logit yang sama, tetapi tidak menjamin barisan berpeluang tertinggi.
- **Top-k sampling**: sampling hanya dari k token berlogit terbesar (token seri di batas ikut), lalu dinormalkan ulang.
- **Top-p sampling**: (nucleus) sampling dari himpunan token terkecil yang massa peluangnya ≥ p, lalu dinormalkan ulang.
- **Min-p sampling**: membuang token dengan peluang < \(p_{\text{base}}\cdot\max p\). Ambangnya relatif terhadap token teratas, sehingga ketat saat distribusi tajam dan longgar saat datar.
- **Penalti pengulangan**: prosesor yang menurunkan logit token yang sudah muncul. Bentuk multiplikatif (repetition penalty: dibagi θ bila positif, dikali θ bila negatif) atau aditif (frequency/presence penalty).
- **Logit bias**: konstanta yang ditambahkan ke logit token tertentu untuk mendorong atau melarangnya. Di transformers padanannya `sequence_bias`.
- **Stop sequence**: string atau token yang menghentikan generasi saat muncul. Harus dicocokkan di tingkat teks karena bisa terbelah lintas token.
- **Constrained decoding**: decoding yang di tiap langkah menutup (logit \(-\infty\)) token yang melanggar kekangan formal, lalu menormalkan ulang sisanya.
- **Grammar**: aturan formal (regex, tata bahasa bebas konteks seperti GBNF/Lark) yang mendefinisikan string sah. Dikompilasi menjadi automaton untuk constrained decoding.
- **Structured output**: keluaran yang dijamin mengikuti format tertentu (JSON, skema, enum) lewat constrained decoding. Fitur API dan mesin inferensi.
- **JSON Schema**: standar deskripsi struktur JSON (tipe, properti wajib, batas). Dipakai API dan library untuk menyusun grammar keluaran.
- **Logprobs**: logaritma peluang token yang dihasilkan (dan alternatif teratas) menurut model. Dijumlah untuk peluang barisan dan perplexity.
- **Speculative decoding**: teknik percepatan: draft murah mengusulkan beberapa token, model target memverifikasi sekaligus. Aturan \(\min(1,p/q)\) dan resampling sisa menjaga distribusi keluaran tepat sama dengan target.
- **Draft model**: model atau mekanisme murah (model kecil, n-gram, prompt lookup, kepala MTP) yang mengusulkan token untuk diverifikasi. Arsitektur draft head dibahas M20.
- **Tingkat penerimaan**: α, peluang rata-rata token draft diterima. \(\alpha=\mathbb{E}\sum_x\min(p(x),q(x))\). Menentukan jumlah token per verifikasi \((1-\alpha^{k+1})/(1-\alpha)\).
- **Determinisme generasi**: sifat bahwa input sama menghasilkan keluaran sama. Bergantung pada RNG (seed), urutan operasi float, batch size, perangkat, dan versi kernel, bukan hanya pada seed.

Istilah tambahan (usulan, belum tercantum di OWNERSHIP; builder memakainya lokal):
- **Prosesor logit**: fungsi \(\mathbb{R}^V\to\mathbb{R}^V\) dalam rantai decoding.
- **Massa sah**: Σ peluang token yang diizinkan kekangan.
- **Tokenisasi non-kanonik**: pemecahan string menjadi token yang berbeda dari keluaran encoder.
- **Batch variance**: perubahan hasil numerik karena ukuran batch.
- **Endpoint keputusan bertipe**: API yang mengembalikan probabilitas jawaban terstruktur (Decisions API) alih-alih teks.

## 15. Catatan ketidakpastian & koreksi

**Belum terverifikasi atau bertentangan:**
1. **Gemini `top_k`:** panduan Gemini 3.6 (berlaku untuk "all Gemini 4 models") menyatakan `top_k` atau nilai di luar rentang → 400. Panduan Gemini Carbon menulis "If provided, they are ignored" untuk ketiganya. Di halaman lab dan G5 tulis "diabaikan atau 400, tergantung model dan jalur API".
2. **GPT-6.3 Astra:** tidak ada kalimat eksplisit "tidak mendukung temperature" di halaman yang dibaca. Kesimpulan diturunkan dari (a) aturan migrasi GPT-6.x "bila effort bukan `none`, hapus `temperature`, `top_p`, `top_logprobs`" dan (b) daftar effort yang diterima 6.3 Astra (`low`…`max`). Beri label "disimpulkan dari dokumentasi resmi".
3. **GPT-6 Luna/Terra/Sol dengan effort `none`:** ketersediaan temperature/top_p/logprobs juga disimpulkan dari aturan yang sama, belum diuji (API berbayar).
4. **Logprobs Gemini 4 dan Anthropic:** tidak dicek. Release notes Anthropic tidak menyebut parameter logprobs. Jangan menulis "Anthropic menyediakan logprobs".
5. **xAI logprobs:** pramuka S1 menulis "Grok 4.20 ke atas mengabaikan logprobs". Panduan reasoning xAI yang dibaca hanya menyebut presence/frequency penalty dan `stop`. Klaim logprobs belum terverifikasi.
6. **Haiku 5.5:** tanggal rilis 2026-10-07 diambil dari FACTS-RISET R01. Catatan rilis yang dibaca memuat isi perubahannya, tetapi heading tanggalnya tidak dicetak ulang di sini.
7. **Temuan "Let Me Speak Freely?":** abstraknya tidak terbaca di keluaran `fetch-text`, jadi tidak ada klaim angka atau arah temuan yang dikutip sebagai fakta.
8. **Nilai yang disarankan paper min-p dan nilai θ yang disarankan CTRL:** tidak dibaca. Yang dikutip hanya default llama.cpp (min-p 0,05).
9. **Angka percepatan EAGLE/EAGLE-3/Medusa/MTP:** tidak dikutip karena tidak dibaca dari paper. Angka DSpark (1,9×) dan MTP DeepSeek-V3 berasal dari FACTS-RISET (riset modul lain yang sudah final).
10. **Pengukuran α 260K** memakai lima prompt × 60 token. Sampelnya kecil, jadi variasi ±0,05 wajar. α tidak konstan antarposisi sehingga rumus i.i.d. hanya pendekatan.
11. **Daftar metode speculative vLLM** (n-gram, suffix, EAGLE, DFlash menurut pramuka S3) tidak dicek ulang.
12. **Belum dicek ulang verifikator (24 Des 2026):** daftar effort GPT-6.3 Astra (`low`…`xhigh`, +`max` di Responses) di §2.8, dan kalimat "structured outputs Anthropic tidak bisa digabung dengan prefill" di §2.5. Keduanya berasal dari peneliti awal. Jangan dijadikan pokok halaman sebelum dicek.

**Koreksi terhadap spesifikasi, FACTS, pramuka, dan riset lain:**
1. **FACTS §4** ("API frontier menghapus atau menolak parameter sampling … dan prefill") perlu nuansa:
   - Gemini **mengabaikan diam-diam** `temperature`/`top_p` dalam rentang (HTTP 200), bukan menolak.
   - Di OpenAI, parameter itu masih diterima untuk model yang mendukung effort `none` (GPT-6.1 Terra, GPT-6 Sol, GPT-6 Luna) saat effort `none`.
   - Di Anthropic, penolakan dimulai **Claude Opus 4.7 (16 Apr 2026)**, lebih awal dari Sonnet 5 yang dicatat FACTS-RISET R01.
2. **Pramuka S3 §5.2** ("outlines disebut backend ketiga di dokumen vLLM") **ternyata benar.** Versi awal catatan ini menulis bahwa halaman vLLM hanya menyebut "xgrammar or guidance". Verifikasi ulang 24 Des 2026 menemukan kalimat "All structured output backends (xgrammar, guidance, and outlines)" di halaman Structured Outputs vLLM, jadi koreksi lama dicabut.
3. **Pramuka S1 §10** menulis "M24 Decoding". Dalam kurikulum final, decoding adalah M26 (pemetaan lama).
4. **FOUNDATION-SPEC §3.2 `LM.sample.process`** perlu menambah `bias`, `frequencyPenalty`, dan `presencePenalty`, serta menetapkan urutan (§7.0, gaya transformers) dan cabang T = 0. `LM.sample.pick` perlu aturan normatif `c > u·S`. Resep korpus R01 memakai `searchsorted` default (`side='left'`) dan numpy RNG. Itu tidak masalah untuk korpus M01, tetapi tidak dipakai untuk paritas M26.
5. **Aset:** `lab-speculative` butuh tabel draft bigram dari sidecar (`draft_bigram_penuh`, ±3.935 entri). Ini bukan aset baru di registri, melainkan data modul yang dikemas builder ke `data.js`. Bila orchestrator lebih suka memakai ulang `korpus260k` milik M01, OWNERSHIP perlu menambah M26 sebagai pemakai. Hasil draft akan sedikit berbeda karena korpusnya lain.
6. **Spesifikasi M26** menyebut Leviathan dkk. "(2022)". Itu benar untuk arXiv v1 (30 Nov 2022). Venue-nya ICML 2023.
7. **transformers v5:** dokumen dan tutorial lama yang menyebut `GenerationConfig()` berisi `temperature=1.0, top_k=50` kini keliru. Objek kosong berisi `None`, dan nilai efektif diambil saat `generate`.

**Koreksi dan tambahan dari build dan review M26 (26 Des 2026):**
1. **Butir 12 di atas, separuh terselesaikan:** "structured outputs Anthropic tidak bisa digabung dengan prefill" terverifikasi. Dokumentasi resmi yang dibundel skill claude-api (`tool-use-concepts.md`, Structured Outputs, Important Notes; cache 10 Des 2026) menulis "Incompatible with: Citations (returns 400 error), message prefilling" (dicek orchestrator). Daftar effort GPT-6.3 Astra tetap belum dicek ulang.
2. Paritas 12 setelan numpy vs warper transformers: selisih maksimum 2,6·10⁻⁷ (riset 1,5·10⁻⁷), karena logit kini dari GPT kursus (torch), bukan forward numpy riset; jumlah token tersisa tetap identik 12/12. Selisih logit numpy run.c vs GPT kursus 8,6·10⁻⁶ (riset 6,8·10⁻⁶ untuk pasangan numpy vs `LlamaForCausalLM`; pasangannya berbeda, keduanya benar).
3. Tabel penalti di halaman memakai greedy 120 token (default lab): distinct-4 untuk θ 1,0/1,1/1,2/1,3/1,5/2,0 = 0,752/0,974/0,991/1,000/1,000/1,000 (θ 1,2 = 116/117; draf builder menulis 0,992, dibetulkan reviewer); frequency 0,5 → 1,000; presence 1,0 → 0,966. Angka riset untuk 80 token (θ 1,1/1,3/1,5 → 0,987/1,000/1,000) tetap direproduksi selftest.
4. Pengamatan baru terukur: frequency 0,5 memutus lingkaran (distinct-4 1,000) sambil menjaga p(" B") 0,7697, sedangkan θ 1,3 menjatuhkannya ke 0,0897 (logit " B" 17,570 → 13,516). Beam 3 dengan horizon 3 langkah sama dengan greedy (" playing in", Σ log p −1,524); keunggulan " twins who liked to" (−3,2745 vs −3,7964) baru muncul pada horizon 10. Ditulis sebagai pengamatan pada dua prompt, bukan hukum umum.
5. Logprob token sampel `hf_generate.py` (`torch.manual_seed(0)`) berbeda dari daftar §2.6 karena token sampelnya berbeda (",", " there", " was", " a", " little", " g"); halaman memakai angka run sendiri. Logprob kalimat "purple car" di JS −16,4579 (riset −16,4577, pembulatan float32). Kunci latihan 1: ambang min-p ≈ 0,0360 dan kumulatif top-p 0,8762 → 0,9220 (riset 0,0361 dan 0,8761; jumlah token 7 vs 6 sama).
6. Detail tambahan terverifikasi: 6 token sah K1 langkah 0 memuat dua "spasi" (token " " id 410 dan byte <0x20>); K2 keadaan 5 massa sah 4,5368·10⁻⁵, kembaran byte 7,2·10⁻¹²; xgrammar mengompilasi skema dalam 0,019 dtk (riset 0,024 dtk). Korpus draft bigram sidecar bisa dibangun ulang persis dengan GPT kursus (`speculative_sim.py --bangun-korpus`: 19.997 token, 212 konteks, 148 dtk).
7. Gambar 26.5: sel logprobs Claude Opus 5.6 diisi "?" (tidak dicek), bukan "—" seperti tabel G5, sesuai butir 4 di atas. transformers 5.27.1: `generate(..., assistant_model=...)` memicu peringatan deprecated "Passing `generation_config` together with generation-related arguments" dari jalur internal assisted decoding (relevan untuk M39).

### Log verifikasi (24 December 2026)

Verifikator independen memeriksa ulang 30 kelompok klaim paling berisiko (ditambah satu butir cakupan, #31) dengan sumber primer (dokumentasi vendor, arXiv API, PyPI JSON, kartu model Hugging Face), introspeksi paket terpasang, hitungan Python, dan `tools/yt-verify.mjs`. Skrip dan keluaran mentah: `.work/scratch/verifikasi-M26/`. Lint sebelum perbaikan sudah `ok`.

| # | Klaim | Verdict | Sumber | Perubahan |
|---|---|---|---|---|
| 1 | Versi terpasang transformers 5.27.1, torch 2.16.0+cpu, xgrammar 0.2.9 (+ apache-tvm-ffi 0.1.16) | benar | `importlib.metadata`; PyPI: transformers 5.27.1 diunggah 2026-12-11, torch 2.16.0 2026-12-17, xgrammar 0.2.9 2026-11-09 | tanggal rilis xgrammar dan llguidance ditambahkan di §2.5 |
| 2 | Signature `generate`, `compute_transition_scores`, `LogitsProcessor.__call__`, `TextStreamer`, `TextIteratorStreamer`, `GenerationConfig.from_pretrained`, dan enam signature xgrammar | benar | `inspect.signature` pada paket terpasang | — |
| 3 | `GenerationConfig()` berisi `None`; `_get_default_generation_params()` memberi max_length 20, do_sample False, T 1.0, top_k 50, top_p 1.0, typical_p 1.0, num_assistant_tokens 20, `'constant'`, 0.4 | benar | source 5.27.1 | — |
| 4 | Watermark dan renormalisasi termasuk blok "hanya `do_sample=True`" di `_get_logits_processor` | **salah sebagian** | source 5.27.1: watermark dan `LogitNormalization` berada di luar `if generation_config.do_sample:`; daftar juga diawali CFG dan memuat prosesor encoder-decoder, `ExponentialDecayLengthPenalty`, `SuppressTokensAtBeginLogitsProcessor` | §0 butir 2, §3 baris 7/13/14, fakta lintas modul butir 1 diperbaiki |
| 5 | 33 kelas prosesor/warper; tanpa frequency/presence penalty bawaan; `TopHLogitsWarper` ada; `RepetitionPenaltyLogitsProcessor(penalty, prompt_ignore_length=None)` | benar | introspeksi `logits_process` | — |
| 6 | Teks peringatan dan galat: prosesor kustom bertipe sama (warning), "model-agnostic default `max_length`", `generation_config` + kwargs "deprecated … removed in future versions", "not valid and may be ignored", streamer + beam, "TextStreamer only supports batch size 1", `TemperatureLogitsWarper(0.0)` → `ValueError` | benar | source 5.27.1 + dijalankan | — |
| 7 | Contoh 8 token: T 0,7 → top-k 5 → top-p 0,8 = [0,6961; 0,3039] | benar | numpy dan rantai warper transformers, dihitung ulang | — |
| 8 | Urutan dibalik (top-p dulu): sisa [0,6090; 0,2659; 0,0675; 0,0577]; kumulatif 0,4401 → 0,6865 → … | benar kecuali pembulatan | numpy: kumulatif kedua 0,68643 | 0,6865 → 0,6864 di §2.3 |
| 9 | G2(d): min-p 0,1 pada T 0,7, ambang 0,0572, sisa 3 token 0,6462 / 0,2822 / 0,0716 | benar | numpy | — |
| 10 | Tabel E[#token] dan k terbaik S(α,k,c); α hasil inversi (greedy 0,409; T 1: 0,316 dan 0,337); contoh tiga token; 512¹⁰ ≈ 1,24·10²⁷; 15.360; PPL 1,105 / 1,877 / 2,495; float32 (10⁸+1)−10⁸+1 = 1 vs 2 | benar | Python (numpy, scipy `brentq`) | kunci latihan 1 di §11 ditambahkan |
| 11 | 15 arXiv ID beserta judul, penulis, dan tanggal (Leviathan v1 2022-11-30, v2 2023-05-18, ICML 2023 Oral; Chen 2023-02-02; min-p v8 2025-11-20; EAGLE-3 v1 2025-03-03, v3 2025-04-23) | benar | arXiv API `export.arxiv.org/api/query` | — |
| 12 | Leviathan dkk.: 2X–3X pada T5-XXL, keluaran identik | benar | abstrak arXiv 2211.17192 | — |
| 13 | Thinking Machines (Horace He dkk., 10 Sep 2025): Qwen3-235B-A22B-Instruct-2507, 1.000 completion pada T 0 → 80 unik (terbanyak 78 kali); kernel batch-invariant → 1.000 identik; kutipan "primary reason" dan CPU/TPU | benar | thinkingmachines.ai | — |
| 14 | OpenAI: GPT-6 Astra tanpa `temperature`/`top_p` kustom dan `logprobs` (changelog "Sep 3"); aturan GPT-6.x "When reasoning effort is not `none` …"; effort `none` hanya 6.1 Terra, 6 Sol, 6 Luna; 6 Astra, 6.1 Sol, 6.2 Astra/Sol menolak `none` | benar | changelog.md, guides/latest-model/gpt-6-astra.md, guides/reasoning.md | — |
| 15 | GPT-6.3 Astra menerima `low` … `xhigh` (+ `max` di Responses) | tidak terverifikasi ulang | panduan GPT-6.3 yang dibaca hanya menyebut `max` (persistent reasoning) | ditandai di §2.8 dan §15 butir 12 |
| 16 | OpenAI Decisions API: beta "Oct 6", GA "Oct 22", hanya `gpt-6-luna`, `POST /v1/decisions`, ≤ 400 pertanyaan (beta 200), "about 10x faster", tipe predicate/choice/score | benar | changelog.md, guides/decisions.md | — |
| 17 | Anthropic: Opus 4.7 rilis 16 Apr 2026; catatan 28 Mei 2026 "non-default value returns a 400 error on Claude Opus 4.8, same as on Claude Opus 4.7"; Sonnet 5 30 Jun 2026; Haiku 5.5 7 Okt 2026 (sampling dan prefill "can each return a 400 error"); Opus 4.6 5 Feb 2026 tanpa prefill | benar | release notes platform.claude.com | — |
| 18 | Anthropic Python SDK v1.0 (20 Agu 2026) menghapus `temperature`, `top_p`, `top_k` dari metode Messages | benar | release notes 20 Agu 2026 | — |
| 19 | Status sampling Anthropic per 24 Des 2026 sudah lengkap | **kurang** | release notes 21 Okt 2026 + platform.claude.com/docs/en/api/migration-2026-10-21: API version `2026-10-21` membuat ketiga parameter → 400 di semua model, "even at the parameter’s default value"; SDK mayor baru mengirim versi ini secara default | ditambahkan di §0 butir 13, §2.8, §6, fakta lintas modul, dan sidecar `api_status` |
| 20 | Anthropic structured outputs beta 14 Nov 2025, keluar beta 29 Jan 2026; `schema_enforcement_failed` 21 Des 2026 ("in rare cases", model sesudah Claude 5.5); watermark 3 dan 16 Nov 2026 "might not carry"; panduan Opus 5.6 "even at the default value" | benar (keluar beta di Claude API; saat itu masih beta di Amazon Bedrock dan Microsoft Foundry) | release notes, migration guide Opus 5.6, halaman structured outputs | — |
| 21 | Gemini: deprecasi 21 Jul 2026; daftar model (3.5 Flash/Flash-Lite, 3.6–3.8 Flash, semua Gemini 4); Interactions API "silently ignores in-range `temperature` and `top_p` values with HTTP `200`"; `top_k` atau di luar rentang → 400; prefill → 400; Gemini Carbon "If provided, they are ignored" | benar | changelog.md, whats-new-gemini-3.6.md, whats-new-gemini-4-carbon.md | — |
| 22 | Gemini Decision 1 (11 Nov 2026, `noul` 0,01–0,99) dan Decision 2 (15 Des 2026, [0, 1]); nol token keluaran; probabilitas terkalibrasi | benar | changelog.md, decisions-api.md | — |
| 23 | xAI: presence/frequency penalty tidak didukung; `stop` tidak untuk model reasoning; Chat Completions → 400, Responses API menerima tetapi mengabaikan | benar | docs.x.ai/docs/guides/reasoning | — |
| 24 | vLLM: `guided_json` dkk. dihapus di v0.12.0 (PyPI 2025-12-03); bagian "Migrating from LM Format Enforcer"; Batch Invariance (NVIDIA cc ≥ 8.0, AMD gfx90a/gfx942/gfx950, Intel XPU dengan Triton) | benar | docs.vllm.ai (structured_outputs, batch_invariance) | — |
| 25 | Halaman vLLM "hanya menyebut 'xgrammar or guidance'" (koreksi terhadap pramuka S3) | **salah** | halaman Structured Outputs vLLM: "All structured output backends (xgrammar, guidance, and outlines)"; frasa "xgrammar or guidance" tidak ditemukan | §2.5, §6, §15 koreksi 2, fakta lintas modul diperbaiki |
| 26 | Default llama.cpp: temp 0,80; top-k 40; top-p 0,95; min-p 0,05; repeat-penalty 1,00; repeat-last-n 64; seed −1; DRY 0; urutan samplers | benar | tools/cli/README.md (master) | — |
| 27 | PyPI: outlines 1.3.3 (2026-08-06, Python < 3.14), outlines-core 0.2.14, guidance 0.3.1 (2026-02-03), lm-format-enforcer 0.11.3 (2025-08-24), llguidance 1.11.0, transformers 5.0.0 (2026-01-26) | benar | PyPI JSON (`pypi.org/pypi/<paket>/json`) | — |
| 28 | Saran sampling Qwen4-35B-A3B (thinking T 1,0 / top-p 0,95 / top-k 20; non-thinking T 0,7 / top-p 0,80 / top-k 20 / presence 1,5) | benar | README huggingface.co/Qwen/Qwen4-35B-A3B | — |
| 29 | DeepSeek-V3 MTP 13.463.426.304 di samping 671.026.419.200; Mistral Large 4 DSpark (3 layer MLA, blok 3 token, sampai 1,9×) | konsisten | FACTS-RISET (baris DeepSeek-V3 dan DSpark); README DeepSeek-V3 "685B … 671B … 14B MTP"; kartu Mistral Large 4 (3 layer, blok 3 token) | — |
| 30 | Lima video YouTube di §12 | benar: `ok`, embeddable; judul, kanal, durasi, tanggal, dan chapter cocok | `tools/yt-verify.mjs`, 24 Des 2026 | — |
| 31 | Cakupan: tool tertaut spesifikasi (Transformer Explainer) | **kurang**: tidak disebut sama sekali | poloclub.github.io/transformer-explainer (judul "Transformer Explainer: LLM Transformer Model Visually Explained"; kontrol Temperature, Sampling, Top-k, Top-p; GPT-2 small) | ditambahkan di §13 |

### Fakta lintas modul
- transformers 5.27.1: urutan prosesor `_get_logits_processor` = sequence_bias → repetition_penalty → no_repeat_ngram → bad_words → min_length → prefix_allowed → forced BOS/EOS → suppress → (hanya do_sample) temperature → top_h → top_k → top_p → min_p → typical → epsilon → eta; lalu tanpa syarat do_sample: watermark (bila dikonfigurasi) → LogitNormalization (bila renormalize_logits=True, selalu terakhir); CFG (`guidance_scale`) paling depan — introspeksi [mesin], 2026-12-24
- transformers 5.27.1: `GenerationConfig()` berisi `None` untuk semua field; default efektif `_get_default_generation_params()`: do_sample False, max_length 20, temperature 1.0, top_k 50, top_p 1.0, repetition_penalty 1.0; `do_sample=True` saja → 50 entri hingga (top-k 50 aktif); tanpa max_new_tokens dipakai "model-agnostic default max_length" = prompt + 20 dengan UserWarning; `TemperatureLogitsWarper(0.0)` → ValueError; `stop_strings` tanpa `tokenizer=` → ValueError — introspeksi + dijalankan [mesin], 2026-12-24
- transformers 5.27.1 tidak punya prosesor bawaan frequency/presence penalty; `TextStreamer` hanya batch 1 dan menolak beam search; prosesor kustom bertipe sama dengan bawaan hanya memicu warning — introspeksi [mesin], 2026-12-24
- llama.cpp `llama-cli` default: temp 0,80, top-k 40, top-p 0,95, min-p 0,05, repeat-penalty 1,00 (repeat-last-n 64), urutan sampler `penalties;dry;top_n_sigma;top_k;typ_p;top_p;min_p;xtc;temperature` — tools/cli/README.md master, 2026-12-24
- stories260K dapat dimuat sebagai `LlamaForCausalLM` (head_dim 8, tie embeddings, permutasi Q/K pasangan-bertetangga → rotate_half); selisih logit vs numpy run.c 6,8e-6; cerita berakhir di BOS id 1 (pakai eos_token_id=1) — dijalankan [mesin], 2026-12-24
- OpenAI GPT-6 Astra tidak mendukung `temperature`/`top_p` kustom maupun `logprobs` (2026-09-03); panduan GPT-6.x: bila effort bukan `none`, hapus temperature, top_p, top_logprobs (Chat Completions juga logprobs); effort `none` hanya GPT-6.1 Terra, GPT-6 Sol, GPT-6 Luna — changelog + guides OpenAI, 2026-12-24
- OpenAI Decisions API: beta 2026-10-06, GA 2026-10-22, hanya `gpt-6-luna`, tipe predicate/choice/score, ≤ 400 pertanyaan per request — developers.openai.com, 2026-12-24
- Anthropic: temperature/top_p/top_k non-default → 400 sejak Claude Opus 4.7 (rilis 2026-04-16), Opus 4.8 (2026-05-28), Sonnet 5 (2026-06-30); panduan Opus 5.6: bisa 400 "even at the default value"; Python SDK v1.0 (2026-08-20) menghapus parameter itu dari Messages — platform.claude.com, 2026-12-24
- Anthropic structured outputs: beta 2025-11-14, keluar beta 2026-01-29, tidak bisa digabung prefill; stop reason `schema_enforcement_failed` untuk model sesudah Claude 5.5 (2026-12-21) — platform.claude.com, 2026-12-24
- Gemini: temperature/top_p/top_k deprecated sejak 2026-07-21 (Gemini 3.5 Flash/Flash-Lite, 3.6–3.8 Flash, semua Gemini 4); nilai dalam rentang diabaikan diam-diam (HTTP 200), top_k atau di luar rentang → 400; prefill model turn → 400 — aistudio.google.com/docs, 2026-12-24
- Gemini Decisions API: Gemini Decision 1 (2026-11-11, noul 0,01–0,99) dan Decision 2 (2026-12-15, [0, 1]); nol token keluaran, probabilitas terkalibrasi — aistudio.google.com/docs, 2026-12-24
- xAI: presence_penalty dan frequency_penalty tidak didukung model Grok saat ini; stop tidak didukung model reasoning; Chat Completions → 400, Responses API mengabaikan — docs.x.ai, 2026-12-24
- Constrained decoding: xgrammar 0.2.9 (+ apache-tvm-ffi 0.1.16), llguidance 1.11.0, outlines-core 0.2.14 punya wheel Windows/Python 3.12 dan tidak mengubah paket venv; xgrammar 0.2.9 kini terpasang di venv proyek; vLLM latest menyebut backend structured output xgrammar, guidance, dan outlines (bawaan `auto`) — uv dry-run + docs.vllm.ai, 2026-12-24 [mesin]
- Anthropic API version `2026-10-21` (rilis 2026-10-21): request yang mengirim temperature, top_p, atau top_k → 400 di semua model, bahkan pada nilai default; SDK mayor baru (Python 2.0.0, TypeScript 1.0.0, Go 2.0.0, Java 3.0.0) mengirim versi ini secara default; request di `2023-06-01` mempertahankan perilaku lama — platform.claude.com release notes + migration-2026-10-21, 2026-12-24
- Thinking Machines (Horace He dkk., 2025-09-10): 1.000 completion Qwen3-235B-A22B-Instruct-2507 pada T = 0 → 80 unik; dengan kernel batch-invariant 1.000 identik — thinkingmachines.ai, 2026-12-24
- Batch variance di CPU torch 2.16.0: baris yang sama dari matmul (64×4096)·(4096×512) berbeda maks 9,5e-5 antara batch 1 dan batch 64 — dijalankan [mesin], 2026-12-24
- Speculative decoding 260K + draft bigram (19.997 token korpus 260K): token per verifikasi greedy 1,392/1,576/1,673 dan T=1 1,277/1,416/1,502 untuk k = 1/2/4; α ±0,39–0,41 (greedy), ±0,28–0,34 (T = 1) — dijalankan [mesin], 2026-12-24
