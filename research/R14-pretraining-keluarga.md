# R14 — Paradigma Pretraining: BERT, GPT, T5 & Kemenangan Decoder-only
> Riset swarm • Tanggal: 2026-12-24 • Modul: modules/m14-pretraining-keluarga/ • Status: final

## 0. Ringkasan untuk builder

1. **Satu pesan inti:** BERT, GPT, dan T5 memakai blok Transformer yang sama; yang berbeda adalah **objektif** dan **mask attention**. Bukti angka yang harus tampil: 12 blok BERT-base dan 12 blok GPT-2 small sama-sama **85.054.464** parameter (7.087.872 per blok) [dijalankan].
2. **Tiga objektif, dihitung:** causal LM = T target; masked LM ≈ 0,15 T (kode asli BERT: tepat `round(0,15 T)`; T = 512 → 77); span corruption T5 = noise + span + 1 (L = 568 → 85 + 28 + 1 = **114** target, input 512). BART merekonstruksi dokumen utuh (T target). Tabel §2.5.
3. **Aturan 80/10/10** dikutip dari paper dan dicocokkan dengan `create_pretraining_data.py`; `DataCollatorForLanguageModeling` (transformers 5.27.1) memakai Bernoulli per token, jadi jumlah target acak (uji: 3, 3, 5 dari 16 token). Lab mengikuti kode asli dengan RNG mulberry32 agar identik Python ↔ JS.
4. **Loss MLM hanya di posisi ter-mask:** contoh angka −ln 0,5175 = 0,6587 (sama dengan `F.cross_entropy(..., ignore_index=-100)`); bila salah ikut menghitung semua posisi → 0,4390.
5. **Matriks visibilitas T = 6:** encoder 36, decoder 21, encoder–decoder 36 + 21 + 36 = 93, prefix LM (P = 3) 24.
6. **Aha `lab-isi-kata` (aset nyata):** "She went to the ___ to buy some bread." → BERT market 0,719; "… to see a doctor." → hospital 0,777; GPT-2 yang hanya melihat "She went to the" memberi distribusi **identik** untuk keduanya (hospital 0,088). mmBERT-small (2025, MIT) menebak benar kalimat Indonesia (dokter 0,300; pesawat 0,339); BERT-base uncased menghasilkan potongan WordPiece untuk bahasa Indonesia.
7. **Aha `lab-icl` (aset nyata):** tugas aturan murni "kata kedua": 0 → 0,81 (k = 1) → 1,00 (k = 8) di SmolLM2-135M, **tanpa satu bobot pun berubah**; tetapi terjemahan Inggris → Indonesia tetap 0 di semua k (ICL tidak menciptakan pengetahuan); GPT-2 gagal antonim (≤ 0,10) karena menyalin kata input.
8. **GPT-1 → GPT-3 (angka bersumber):** konteks 512 → 1.024 → 2.048; data BooksCorpus → WebText 40 GB → 300B token; GPT-3 LAMBADA 76,2 / 72,5 / 86,4 % (zero/one/few): one-shot lebih rendah dari zero-shot, jadikan bahan berpikir kritis.
9. **Decoder-only menang karena paket, bukan arsitektur:** antarmuka teks tunggal, setiap token jadi target, serving sederhana, ICL pada skala. Tulis jujur bahwa studi T5 menemukan encoder–decoder + denoising terbaik pada setelannya, dan Wang dkk. 2022 menemukan causal decoder terbaik untuk zero-shot tanpa multitask finetuning.
10. **Encoder belum mati (G5):** unduhan 30 hari HF 24 Des 2026: bert-base-uncased 27,7 juta ≈ gpt2 27,6 juta; all-MiniLM-L6-v2 139,1 juta; reranker ms-marco-MiniLM 47,3 juta. Encoder baru 2025–2026: Ettin, mmBERT, LFM2.5-Encoder, UltraBERT, NandiBERT (mencantumkan bahasa Indonesia).
11. **ICL, mekanisme dan batas:** induction head (Olsson 2022; bukti kausal hanya untuk model kecil attention-only) → M41; ICL sebagai gradient descent implisit (von Oswald 2022) dengan kritik Shen 2023; label acak hampir tidak merugikan (Min 2022); model besar bisa mengalahkan prior (Wei 2023); ICL bisa transien (Singh 2023).
12. **transformers v5:** pipeline `summarization`, `translation`, `text2text-generation`, `question-answering` **sudah dihapus** (KeyError resmi "has been removed"), `conversational` juga tidak ada (KeyError "Unknown task"); 25 task tersisa; `torch_dtype` → `dtype`; `DataCollatorForWholeWordMask` digantikan `whole_word_mask=True`.
13. **Pohon keluarga 3D:** 68 simpul, 72 garis, setiap simpul bersumber (arXiv/HF/R01). Model tertutup diberi jenis "tidak dipublikasikan" kecuali vendor menyatakan (GPT-3, PaLM, Gemini 1.0 menyatakan decoder; GPT-4 hanya "pre-trained to predict the next token").
14. **Lab paling bernilai:** `lab-tiga-objektif` (pembaca mengetik kalimat sendiri dan melihat jumlah target) dan `lab-isi-kata` (pasangan minimal).
15. **Jebakan terbesar:** (a) menulis "117M" untuk GPT-1 tanpa catatan; (b) mencampur aturan MLM kode asli dan HF; (c) menyebut arsitektur model tertutup sebagai fakta; (d) memakai pipeline seq2seq dari tutorial lama; (e) membaca unduhan HF sebagai jumlah pengguna.

## 1. Urutan pengajaran yang direkomendasikan

Total ±150 menit. Semua anchor wajib dipertahankan; satu subbagian tambahan ("Objektif menentukan mask") disisipkan di dalam `s-tiga-objektif`, bukan anchor baru.

| # | Anchor | Isi | Lab | Gambar | Menit |
|---|---|---|---|---|---|
| 1 | `s-transfer` | "Satu model per tugas" vs pretraining + adaptasi. ELMo (representasi kontekstual) dan ULMFiT (pretrain LM → fine-tune bertahap) sebagai pembuka jalan; GPT-1 sebagai jembatan ke Transformer. Dua cara adaptasi: fine-tuning (bobot berubah) dan prompting (bobot tetap). | — | G1 | 15 |
| 2 | `s-tiga-objektif` | Causal LM, masked LM (15 %, aturan 80/10/10), span corruption T5 (15 %, rata-rata span 3, sentinel), denoising BART (text infilling Poisson λ = 3, 30 %). Hitungan target per sekuens. Loss MLM hanya di posisi ter-mask. Subbagian "Objektif menentukan mask": matriks visibilitas T = 6 untuk encoder, decoder, encoder–decoder (+ prefix LM). | `lab-tiga-objektif`, `lab-mask-visibilitas` | G2, G3 | 30 |
| 3 | `s-bert` | BERT (base/large, data, NSP), lalu apa yang diubah penerusnya: RoBERTa, ALBERT, DistilBERT, ELECTRA, DeBERTa, ModernBERT, encoder 2025–2026. Kekuatan konteks dua arah. | `lab-isi-kata` | — | 20 |
| 4 | `s-gpt` | GPT-1 → GPT-2 → GPT-3: parameter, data, konteks, hasil zero/one/few-shot bersumber. Definisi zero-shot dan few-shot. | — | G4 | 20 |
| 5 | `s-t5` | Semua tugas sebagai teks-ke-teks (prefix tugas), C4, ukuran T5, BART; hasil studi T5 bahwa encoder–decoder + denoising paling baik pada setelannya. | — | G3 (panel encoder–decoder) | 15 |
| 6 | `s-decoder-menang` | Mengapa decoder-only menjadi arus utama: antarmuka tunggal, setiap token jadi target, generasi alami dan KV cache, ICL pada skala, bukti Wang dkk. 2022; apa yang hilang (representasi dua arah, efisiensi klasifikasi); di mana encoder masih unggul pada 2026. | (rujuk ulang `lab-mask-visibilitas`) | G5 | 20 |
| 7 | `s-icl` | In-context learning: definisi GPT-3, bukti, dua penjelasan mekanisme (induction head → M41; optimisasi implisit), batas dan kritik (label acak, urutan, kalibrasi, sifat transien). | `lab-icl` | — | 20 |
| 8 | `s-keluarga-model` | Pohon keluarga 2018–2026: tiga cabang, garis terbuka vs tertutup, keluarga yang berhenti, cara menemukan fakta resmi (arXiv, `config.json`, kartu model, dokumentasi vendor). | `lab-pohon-keluarga-3d` | G6 | 10 |

Alasan urutan: objektif diajarkan sebelum keluarga model karena perbedaan BERT/GPT/T5 **hanya** pada objektif dan mask; begitu pembaca memegang matriks visibilitas, tiga bagian keluarga (s-bert, s-gpt, s-t5) cukup menjelaskan "apa yang diubah dan mengapa". `lab-mask-visibilitas` ditaruh di `s-tiga-objektif` karena objektiflah yang memaksa bentuk mask; di `s-decoder-menang` lab yang sama dipanggil ulang dengan tombol "bandingkan biaya" (berapa tautan per arsitektur).

Peta anatomi (benang merah M00): segmen yang disorot `seg-mixer` (mask attention) dan `ring-training` (objektif). Prasyarat yang ditautkan, bukan diulang: causal mask dan konvensi mask di M10 `s-mask`; cross-attention di M10 `s-cross`; training loop dan teacher forcing di M13; bucket posisi relatif T5 di M11.

## 2. Penjelasan konsep inti

### 2.1 Transfer learning: dari satu model per tugas ke pretraining + adaptasi (`s-transfer`)

**Intuisi.** Sebelum 2018, setiap tugas NLP (sentimen, NER, tanya-jawab) biasanya punya model sendiri yang dilatih dari nol pada data berlabelnya; paling jauh memakai word embedding statis (M07) sebagai lapisan pertama. Data berlabel mahal, jadi model kecil dan rapuh. Gagasan transfer learning: latih **satu** model pada teks tanpa label yang melimpah dengan tugas "tebak kata", lalu **adaptasikan** ke banyak tugas.

**Definisi formal.** Pretraining mencari
$$\theta^{*}=\arg\min_{\theta}\ \mathbb{E}_{x\sim\mathcal D_{\text{teks}}}\big[\mathcal L_{\text{pre}}(\theta;x)\big],$$
dengan \(\mathcal L_{\text{pre}}\) salah satu objektif di §2.2–§2.4. Adaptasi punya dua bentuk:
- **Fine-tuning**: mulai dari \(\theta^{*}\), lanjutkan gradient descent pada data tugas: \(\theta'=\arg\min_\theta \mathcal L_{\text{tugas}}(\theta)\), inisialisasi \(\theta^{*}\). Bobot berubah. Biasanya ditambah kepala kecil (mis. linear di atas token `[CLS]`).
- **Prompting / in-context learning**: \(\theta^{*}\) tidak disentuh; tugas dinyatakan sebagai teks di input (§2.10).

**Pembuka jalan (angka bersumber).**
- **ELMo** (Peters dkk., arXiv 1802.05365, NAACL 2018): vektor kata diambil dari biLSTM language model dua lapis (4.096 unit, proyeksi 512, CNN karakter 2.048 filter), sehingga vektor "bank" berbeda menurut kalimatnya; dipakai sebagai fitur tambahan dan menurunkan galat relatif hingga 20 % di enam tugas (FACTS-RISET, R09). Model tugas tetap dilatih sendiri: ini transfer **fitur**, belum transfer **model utuh**.
- **ULMFiT** (Howard & Ruder, arXiv 1801.06146, ACL 2018): pretrain LSTM LM umum → fine-tune LM pada teks domain → fine-tune classifier, dengan tiga teknik: *discriminative fine-tuning* (learning rate per lapisan), *slanted triangular learning rates*, dan *gradual unfreezing*. Abstraknya: galat turun 18–24 % pada mayoritas dari enam dataset klasifikasi, dan "with only 100 labeled examples, it matches the performance of training from scratch on 100× more data" [dicek, ar5iv].
- **GPT-1** (Radford dkk., Juni 2018): resep ULMFiT dengan Transformer decoder 12 lapis; pretrain di BooksCorpus ("over 7,000 unique unpublished books"), 100 epoch, minibatch 64 sekuens × 512 token; satu model task-agnostic "improving upon the state of the art in 9 out of the 12 tasks studied" [dicek, PDF paper].

**Contoh angka (aturan praktis, bukan hasil sumber).** Fine-tuning klasifikasi sentimen dengan BERT-base: 110 juta bobot sudah terlatih; yang baru hanya kepala 768 × 2 + 2 = 1.538 parameter. Bandingkan: model dari nol harus mempelajari ±110 juta parameter dari beberapa ribu kalimat berlabel.

**Miskonsepsi.** "Fine-tuning sama dengan training dari nol dengan data kecil." Tidak: fine-tuning memulai dari \(\theta^*\) yang sudah memuat pengetahuan bahasa, sehingga beberapa ratus contoh bisa cukup (bukti ULMFiT di atas). Kebalikannya juga jebakan: fine-tuning tetap bisa merusak kemampuan umum (lupa katastrofik, M23).

### 2.2 Causal language modeling

**Intuisi.** Tebak token berikutnya dari semua token sebelumnya. Ini objektif GPT dan model 260K yang sudah dibangun di M13.

**Definisi.** Dengan aturan rantai probabilitas,
$$p_\theta(x_1,\dots,x_T)=\prod_{t=1}^{T}p_\theta(x_t\mid x_{<t}),\qquad \mathcal L_{\text{CLM}}=-\frac1T\sum_{t=1}^{T}\log p_\theta(x_t\mid x_{<t}).$$
Berkat causal mask (M10 `s-mask`), satu forward pass menghitung semua \(T\) prediksi sekaligus (teacher forcing paralel, M13).

**Hitungan target.** Satu jendela berisi \(T\) posisi menghasilkan **\(T\) target**: di nanoGPT `x = data[i:i+T]`, `y = data[i+1:i+T+1]`; bila sekuens berdiri sendiri, token `<bos>` di depan membuat token pertama pun menjadi target. Untuk T = 512: 512 target per sekuens.

**Nuansa.** Target di posisi awal hanya melihat konteks sedikit; target di akhir melihat hampir semuanya. Jumlah target besar, tetapi tidak semua target "seinformatif" target MLM yang melihat konteks dua arah.

### 2.3 Masked language modeling (aturan 80/10/10 BERT)

**Intuisi.** Isian rumpang (cloze): tutup sebagian kata, tebak dari kiri **dan** kanan. Causal LM tidak bisa memakai kanan karena model bisa "menyontek" kata yang sedang ditebak; MLM menghindarinya dengan menghapus kata itu dari input.

**Definisi (Devlin dkk., arXiv 1810.04805, §3.1) [dicek].** "The training data generator chooses 15% of the token positions at random for prediction. If the i-th token is chosen, we replace the i-th token with (1) the [MASK] token 80% of the time (2) a random token 10% of the time (3) the unchanged i-th token 10% of the time." Alasannya: token `[MASK]` tidak pernah muncul saat fine-tuning, jadi model tidak boleh hanya belajar "perbaiki yang bertanda [MASK]"; 10 % acak dan 10 % tetap memaksa representasi setiap token tetap berguna.

Dengan \(M\) himpunan posisi terpilih dan \(\tilde x\) input yang sudah dikorupsi:
$$\mathcal L_{\text{MLM}}=-\frac{1}{|M|}\sum_{i\in M}\log p_\theta(x_i\mid \tilde x).$$
Posisi di luar \(M\) **tidak** menyumbang loss (di PyTorch label-nya `-100`, nilai bawaan `ignore_index` di `F.cross_entropy`).

**Dua implementasi yang berbeda (penting untuk lab).**
1. *Kode asli BERT* (`create_pretraining_data.py`) [dicek]: `num_to_predict = min(max_predictions_per_seq, max(1, int(round(len(tokens) * masked_lm_prob))))`, kandidat posisi diacak (`rng.shuffle`), lalu untuk tiap posisi terpilih: `if rng.random() < 0.8: [MASK]` / `elif rng.random() < 0.5: tetap` / `else: kata acak dari vocab`. Jumlah target **pasti**, bukan acak. Contoh README memakai `--max_seq_length=128 --max_predictions_per_seq=20` dan menyarankan nilai ±`max_seq_length × masked_lm_prob`. Data asli diduplikasi `dupe_factor = 10` dengan mask berbeda (mask statis).
2. *`DataCollatorForLanguageModeling`* (transformers 5.27.1) [introspeksi + dijalankan]: setiap token dipilih secara Bernoulli(0,15) (token spesial dikecualikan), lalu 80 % `[MASK]`, dan `random_replace_prob / (1 − mask_replace_prob)` = 0,1/0,2 = 0,5 dari sisanya diganti token acak (komentar di source terpasang menulis "random_replace_prob_scaled = 0.1 / 0.2 = 0.5"). Jumlah target **acak**: rata-rata 0,15 T, simpangan baku \(\sqrt{T\cdot0{,}15\cdot0{,}85}\) = 8,08 untuk T = 512. Uji di mesin: kalimat 18 token (16 non-spesial), `seed=0`, tiga panggilan → 3, 3, dan 5 posisi berlabel.

**Penurunan "≈ 0,15 T".** Ekspektasi jumlah target = \(\sum_i P(i\in M)=0{,}15\,T\). Dari target itu, harapan komposisinya: \(0{,}8\times0{,}15T=0{,}12T\) `[MASK]`, \(0{,}015T\) acak, \(0{,}015T\) tetap. Untuk T = 512 (aturan kode asli): `round(76,8)` = 77 target → ±61,6 `[MASK]`, ±7,7 acak, ±7,7 tetap (harapan).

**Contoh loss dengan angka [dijalankan].** Vocab mainan 5 kata, 3 posisi, hanya posisi kedua ter-mask (label `[-100, 1, -100]`). Logit posisi kedua \([0{,}2;\ 1{,}5;\ 0{,}3;\ 0{,}0;\ -0{,}5]\) → softmax \([0{,}1410;\ 0{,}5175;\ 0{,}1559;\ 0{,}1155;\ 0{,}0700]\) → loss \(=-\ln 0{,}5175=0{,}6587\). `F.cross_entropy(logits, labels, ignore_index=-100)` memberi 0,65865 (identik). Bila posisi lain keliru ikut dihitung (label `[0, 1, 2]`, dengan logit posisi pertama \([2{,}0;\ 0{,}5;\ 0{,}1;\ -1{,}0;\ 0{,}0]\) dan posisi ketiga \([0{,}1;\ 0{,}2;\ 3{,}0;\ 0{,}4;\ 0{,}0]\)), hasilnya 0,4390: angka yang "lebih bagus" tetapi salah, karena model dinilai pada token yang terlihat di input.

**Efisiensi sinyal.** Encoder tetap memproses seluruh T token di forward dan backward, tetapi hanya ±15 % posisi yang menghasilkan gradien loss. Inilah motivasi ELECTRA (Clark dkk., arXiv 2003.10555) [dicek]: generator kecil mengganti sebagian token dengan tebakan masuk akal, lalu discriminator menebak untuk **setiap** token apakah token itu diganti ("replaced token detection"); "this new pre-training task is more efficient than MLM because the task is defined over all input tokens rather than just the small subset that was masked out". Model kecilnya dilatih "on one GPU for 4 days" dan mengungguli GPT (30× compute lebih banyak) di GLUE.

**Next sentence prediction (NSP)** adalah objektif kedua BERT (pasangan kalimat asli vs acak, 50/50 di kode asli). RoBERTa (Liu dkk., arXiv 1907.11692) [dicek] menemukan bahwa "removing the NSP loss matches or slightly improves downstream task performance", dan mengganti mask statis dengan *dynamic masking* (pola mask dibuat ulang setiap kali sekuens dipakai). Pada BERT asli, data diduplikasi 10 kali selama 40 epoch, sehingga setiap mask dilihat empat kali.

### 2.4 Denoising seq2seq: span corruption T5 dan text infilling BART

**Span corruption T5 (Raffel dkk., arXiv 1910.10683) [dicek].** Pilih ±15 % token sebagai *noise* dalam bentuk span (rata-rata panjang 3); setiap span diganti **satu** sentinel unik (`<extra_id_0>`, `<extra_id_1>`, …) di input encoder; decoder menghasilkan sentinel diikuti isi span-nya. Contoh dari Tabel 3 paper: input "Thank you `<X>` me to your party `<Y>` week ." → target "`<X>` for inviting `<Y>` last `<Z>`". Paper menyatakan korupsi 15 % mengikuti BERT, laju korupsi "had a limited effect" kecuali 50 % yang menurunkan GLUE dan SQuAD, dan laju lebih besar membuat target lebih panjang dan training lebih lambat.

Algoritma persis (`t5/data/preprocessors.py`, `random_spans_noise_mask`) [dicek]: 
$$n_{\text{noise}}=\min\big(\max(\mathrm{round}(L\cdot0{,}15),1),\,L-1\big),\qquad n_{\text{span}}=\max\big(\mathrm{round}(n_{\text{noise}}/3),1\big).$$
Token noise dan non-noise masing-masing dipartisi acak menjadi \(n_{\text{span}}\) segmen tak kosong; "Spans alternate between non-noise and noise, beginning with non-noise." Input berisi semua token non-noise + satu sentinel per span noise + EOS; target berisi semua token noise + satu sentinel per span + EOS:
$$|\text{input}|=L-n_{\text{noise}}+n_{\text{span}}+1,\qquad |\text{target}|=n_{\text{noise}}+n_{\text{span}}+1.$$
Contoh [dijalankan]: L = 568 → \(n_{\text{noise}}\) = 85, \(n_{\text{span}}\) = 28, input 512 token, target **114** token. Inilah alasan resep T5 memotong teks mentah 568 token agar input encoder pas 512. Tanpa opsi `random_roll` (bawaan `False`), docstring T5 memperingatkan bahwa bila satu span sudah cukup, "this fuction masks only the last few positions": pada kalimat pendek (L = 12 → 2 noise, 1 span) yang tertutup selalu dua token terakhir. Baseline T5 dipretrain \(2^{35}\approx34\) miliar token (batch \(2^{16}\) = 65.536 token).

**Text infilling BART (Lewis dkk., arXiv 1910.13461) [dicek].** Lima fungsi noise dibandingkan: token masking, token deletion, text infilling ("span lengths drawn from a Poisson distribution (λ = 3). Each span is replaced with a single [MASK] token. 0-length spans correspond to the insertion of [MASK] tokens"), sentence permutation, document rotation. Model final: "We mask 30% of tokens in each document, and permute all sentences"; BART-large 12 lapis encoder + 12 lapis decoder, hidden 1024, batch 8000, 500.000 langkah, BPE GPT-2. Bedanya dengan T5: **target BART adalah dokumen asli utuh** (T target, sebagian besar disalin), sedangkan target T5 hanya span yang hilang. Text infilling juga mengajari model menebak **berapa** token yang hilang, karena satu `[MASK]` bisa mewakili 0, 1, atau banyak token.

### 2.5 Hitungan wajib: target belajar per sekuens

Tabel [dijalankan, `code/tiga_objektif.py`; pembulatan \(\lfloor x+0{,}5\rfloor\)]:

| T | Causal LM | Masked LM (≈ 0,15 T) | T5: token noise | T5: jumlah span | T5: panjang target total | T5: panjang input |
|---|---|---|---|---|---|---|
| 6 | 6 | 1 | 1 | 1 | 3 | 7 |
| 12 | 12 | 2 | 2 | 1 | 4 | 12 |
| 128 | 128 | 19 (README BERT: maks 20) | 19 | 6 | 26 | 116 |
| 512 | 512 | 77 | 77 | 26 | 104 | 462 |
| 568 | 568 | 85 | 85 | 28 | 114 | 512 |
| 1.024 | 1.024 | 154 | 154 | 51 | 206 | 922 |

Cara membacanya: per sekuens, causal LM mendapat ±6,7× lebih banyak target daripada MLM (1/0,15). T5 mendapat target sebanyak MLM untuk token asli, ditambah sentinel dan EOS (±20 % dari L), tetapi encoder-nya hanya memproses input yang sudah dipendekkan. BART mendapat T target (rekonstruksi penuh) dengan biaya decoder sepanjang dokumen. ELECTRA mendapat T target biner untuk discriminator ditambah ±0,15 T untuk generator.

**Kasus tepi.** (1) T = 1: MLM tetap memilih 1 posisi (aturan `max(1, …)`); span corruption butuh ≥ 2 token (T5 memakai `max(length, 2)` lalu memotong mask, sehingga sekuens 1 token tidak terkorupsi). (2) Pembulatan setengah: Python 3 `round(4.5)` = 4 (pembulatan ke genap) sedangkan `Math.round(4.5)` = 5; untuk T = 30, kode asli BERT memilih 4 posisi, lab memakai \(\lfloor x+0{,}5\rfloor\) = 5. T5 menghitung `tf.round` dalam float32 sehingga kasus setengah pun bisa bergeser. Lab menulis aturan pembulatannya secara eksplisit.

### 2.6 Objektif menentukan mask: matriks visibilitas (bagian dari `s-tiga-objektif`)

Ketiga keluarga memakai blok Transformer yang sama (M12); bedanya **siapa boleh melihat siapa** di attention. Untuk T = 6 (1 = boleh, baris = query, kolom = key) [dijalankan]:

- **Encoder (BERT):** semua 1 → \(T^2\) = 36 tautan. Wajar karena target MLM sudah dihapus dari input; melihat ke kanan tidak membocorkan jawaban.
- **Decoder (GPT):** segitiga bawah termasuk diagonal → \(T(T+1)/2\) = 21 tautan. Wajib karena setiap posisi adalah target bagi posisi sebelumnya.
- **Encoder–decoder (T5, BART):** encoder self-attention penuh (6 × 6 = 36), decoder self-attention segitiga (21), cross-attention penuh dari setiap posisi decoder ke setiap posisi encoder (6 × 6 = 36; umumnya \(T_{\text{dec}}\times T_{\text{enc}}\), tidak harus persegi) → 93 tautan.
- **Prefix LM (pembanding, dipakai T5 Tabel 2 dan UL2):** satu tumpukan decoder dengan P token awal saling melihat penuh: \(P^2+\big(T(T+1)-P(P+1)\big)/2\) = 9 + 15 = 24 untuk P = 3.

Pesan utama: "BERT vs GPT" bukan dua arsitektur berbeda total; mask dan objektifnya yang berbeda (miskonsepsi wajib 1). Bukti teknis kecil: transformers 5.27.1 bahkan punya `BertLMHeadModel` di peta `AutoModelForCausalLM` (tipe `bert`), yaitu bobot BERT yang dipakai dengan mask kausal [introspeksi].

### 2.7 BERT dan penerusnya: apa yang diubah dan mengapa (`s-bert`)

**BERT** [dicek, arXiv 1810.04805]: BERT-BASE (L = 12, H = 768, A = 12, 110M) dipilih "to have the same model size as OpenAI GPT for comparison purposes"; BERT-LARGE (L = 24, H = 1024, A = 16, 340M); FFN 4H. Data: BooksCorpus (800M kata) + Wikipedia Inggris (2.500M kata); batch 256 sekuens × 512 token = 128.000 token per batch, 1.000.000 langkah ≈ 40 epoch atas 3,3 miliar kata; Adam lr 1e-4. Hasil: GLUE 80,5 (+7,7 poin absolut), MultiNLI 86,7, SQuAD v1.1 F1 93,2, SQuAD v2.0 F1 83,1.

| Penerus | Tahun (arXiv) | Apa yang diubah | Mengapa |
|---|---|---|---|
| RoBERTa | 2019 (1907.11692) | tanpa NSP, dynamic masking, data >160 GB, batch 8K sekuens, training lebih lama | "BERT was significantly undertrained"; NSP tidak membantu |
| ALBERT | 2019 (1909.11942) | "factorized embedding parameterization" dan "cross-layer parameter sharing" | hemat parameter |
| DistilBERT | 2019 (1910.01108) | versi distilasi BERT yang lebih kecil (66.985.530 parameter, API HF) | lebih kecil dan cepat (M38) |
| ELECTRA | 2020 (2003.10555) | replaced token detection pada semua token | MLM boros sinyal |
| DeBERTa / V3 | 2020 (2006.03654) / 2021 (2111.09543) | attention terurai (isi vs posisi); V3 memakai objektif gaya ELECTRA | representasi posisi lebih baik |
| XLM-R | 2019 (1911.02116) | MLM multibahasa skala besar | satu encoder untuk banyak bahasa, termasuk Indonesia |
| IndoBERT (IndoNLU) | 2020 (2009.05387) | BERT untuk bahasa Indonesia + benchmark IndoNLU | sumber daya bahasa Indonesia |
| ModernBERT | 2024 (2412.13663) | 2 triliun token, konteks native 8.192, GeGLU, RoPE, attention lokal–global berselang, unpadding | membawa resep LLM modern ke encoder |
| NeoBERT, EuroBERT | 2025 (2502.19587, 2503.05500) | encoder generasi baru (Inggris; multibahasa Eropa) | — |
| Ettin | 2025 (2507.11412; ICLR 2026) | pasangan encoder dan decoder 17M–1B dengan resep dan data identik (hingga 2T token, data terbuka) | perbandingan adil encoder vs decoder |
| mmBERT | 2025 (2509.06888) | ModernBERT multibahasa, 3T token, >1.800 bahasa | encoder multibahasa modern |

**Kekuatan dua arah, dibuktikan dengan lab.** Pada `lab-isi-kata`, kalimat berpasangan dengan konteks kiri **identik** ("She went to the ___ to buy some bread." vs "… to see a doctor.") menghasilkan tebakan teratas berbeda di BERT-base (market 0,719 vs hospital 0,777), sedangkan GPT-2 yang hanya melihat "She went to the" memberi distribusi identik untuk keduanya (hospital 0,088, police 0,053, …) [dijalankan, §7.3].

### 2.8 GPT-1 → GPT-2 → GPT-3: skala dan kemampuan zero/few-shot (`s-gpt`)

| | GPT-1 (2018) | GPT-2 (2019) | GPT-3 (2020) |
|---|---|---|---|
| Parameter | 12 lapis, d 768, 12 head (±117M; paper tidak mencantumkan angka total) | 1,5B (1542M) terbesar; empat ukuran (Tabel 2 menulis 117M/345M/762M/1542M; hitungan resmi awal untuk dua terkecil keliru, FACTS §3) | 125M … 175B, delapan ukuran |
| Konteks | 512 | 1.024 | 2.048 |
| Data | BooksCorpus (>7.000 buku) | WebText: "slightly over 8 million documents for a total of 40 GB of text" (Wikipedia dibuang) | 300 miliar token; campuran Common Crawl tersaring 410B token (bobot 60 %), WebText2 19B (22 %), Books1 12B (8 %), Books2 55B (8 %), Wikipedia 3B (3 %) |
| Cara pakai | pretrain + fine-tune per tugas | zero-shot: tanpa fine-tuning | zero/one/few-shot di prompt; tanpa pembaruan gradien |
| Hasil terpilih (kondisi) | SOTA di 9 dari 12 tugas (fine-tuned) | SOTA pada 7 dari 8 dataset LM secara zero-shot; LAMBADA PPL 8,63, akurasi 63,24 %; CoQA 55 F1; Natural Questions 4,1 % exact match | LAMBADA akurasi 76,2 / 72,5 / 86,4 % (zero/one/few); TriviaQA 64,3 / 68,0 / 71,2 %; SuperGLUE few-shot 71,8 (BERT-Large fine-tuned 69,0; SOTA fine-tuned 89,0) |

Semua angka [dicek] dari PDF GPT-1, PDF GPT-2 (abstrak, §2.1, Tabel 3, §3.8), dan ar5iv GPT-3 (Tabel 2.1, Tabel 2.2, Tabel 3.2 untuk LAMBADA, teks §3.2 untuk TriviaQA, tabel hasil SuperGLUE). GPT-3 175B: 96 lapis, \(d_{\text{model}}\) 12.288, 96 head × 128, batch 3,2M token, lr 0,6 × 10⁻⁴.

**Definisi (dipakai GPT-3).** *Zero-shot*: hanya deskripsi tugas lalu soal. *One-shot*: deskripsi + satu contoh. *Few-shot*: deskripsi + beberapa contoh (K) sebanyak muat di jendela konteks. Tidak ada pembaruan bobot pada ketiganya. Paper GPT-3 sendiri mengingatkan istilah "zero-shot transfer" ambigu: "zero-shot" berarti tanpa gradien, padahal sering ada demonstrasi di prompt.

**Yang harus dibaca kritis.** (1) LAMBADA one-shot (72,5) **lebih rendah** dari zero-shot (76,2): format prompt penting. (2) Kemampuan "muncul" pada skala, tetapi definisinya bergantung metrik (Schaeffer dkk. 2023, arXiv 2304.15004; topik milik M01 *Emergent capability*). (3) GPT-3 adalah **base model**: melanjutkan teks, bukan mengikuti instruksi (instruction tuning: M22).

### 2.9 T5 dan BART: semua tugas sebagai teks-ke-teks (`s-t5`)

**Gagasan.** "a unified framework that converts all text-based language problems into a text-to-text format" [dicek, abstrak T5]. Klasifikasi pun dijawab dengan teks (mis. "positive"); terjemahan diberi awalan tugas: model menerima "translate English to German: That is good." dan dilatih mengeluarkan "Das ist gut." [dicek, §2.4 paper]. Satu model, satu loss (cross-entropy pada token target), satu decoding.

**Angka [dicek].** C4: Common Crawl April 2019 yang disaring, ±750 GB teks Inggris; model terbesar 11 miliar parameter; studi sistematis atas objektif, arsitektur, data, dan cara transfer. Hasil studi arsitektur (Tabel 2): "For all tasks, the encoder-decoder architecture with the denoising objective performed best", berbagi parameter encoder–decoder hampir sama baiknya, dan "using a denoising objective always results in better downstream task performance compared to a language modeling objective" **pada setelan mereka** (fine-tuning per tugas, compute setara).

**BART** (§2.4) menyatukan encoder dua arah (seperti BERT) dan decoder kiri-ke-kanan (seperti GPT) dengan objektif rekonstruksi; kuat untuk ringkasan dan terjemahan (mBART: denoising multibahasa, arXiv 2001.08210). Keturunan keluarga T5: mT5 (2010.11934), Flan-T5 (2210.11416), UL2 (2205.05131; campuran denoiser), lalu T5Gemma (2504.06225; decoder Gemma 2 diadaptasi menjadi encoder–decoder) dan T5Gemma 2 (2512.14856; dari Gemma 3, multimodal, 270M-270M/1B-1B/4B-4B).

### 2.10 Mengapa decoder-only menang untuk generasi (`s-decoder-menang`)

Jawaban jujur: yang menang adalah **kombinasi** objektif, skala, dan antarmuka, bukan arsitektur yang "lebih pintar". Bukti per alasan:

1. **Satu antarmuka.** Causal LM memodelkan \(p(\text{teks})\) secara utuh; tugas apa pun cukup ditulis sebagai awalan teks, lalu model melanjutkannya. T5 sudah menunjukkan nilai teks-ke-teks, tetapi decoder-only melakukannya tanpa memisahkan "input" dan "target".
2. **Setiap token menjadi target** (§2.5): sinyal per token compute lebih banyak daripada MLM.
3. **Generasi dan serving sederhana.** Satu tumpukan, satu cache (KV cache prompt dan jawaban berada di satu barisan; M13, M17, M39). Encoder–decoder punya dua tumpukan dan dua jenis attention.
4. **In-context learning muncul pada skala** (GPT-3, §2.11), sehingga prompting menggantikan fine-tuning untuk banyak tugas.
5. **Bukti terkontrol.** Wang dkk. 2022 (arXiv 2204.05832) [dicek] melatih model >5B parameter pada >170B token dengan tiga arsitektur dan dua objektif: "causal decoder-only models trained on an autoregressive language modeling objective exhibit the strongest zero-shot generalization after purely unsupervised pretraining"; setelah multitask prompted finetuning, yang terbaik adalah "models with non-causal visibility on their input trained with a masked language modeling objective" (abstrak; kelompok ini mencakup encoder–decoder dan non-causal decoder). Artinya pemenangnya bergantung pada cara pakai; dunia memilih "pretrain lalu prompt", dan di situ causal decoder unggul.
6. **Ekosistem (indikator).** Peta kelas di transformers 5.27.1 [introspeksi, 24 Des 2026]: 204 tipe model di `AutoModelForCausalLM`, 51 di `AutoModelForMaskedLM`, 38 di `AutoModelForSeq2SeqLM` (sebagian besar seq2seq kini model suara dan terjemahan).

**Apa yang hilang.** Representasi dua arah: Ettin (2025) [dicek] dengan resep identik menemukan "encoder-only models excel at classification and retrieval tasks while decoders excel at generative tasks", dan mengadaptasi decoder menjadi encoder lewat continued training "is subpar". Encoder kecil juga jauh lebih murah untuk klasifikasi berjuta dokumen. Hasil T5 (encoder–decoder + denoising terbaik pada compute setara) tidak terbantahkan; T5Gemma 2 melaporkan keunggulan encoder–decoder untuk konteks panjang. Jadi "decoder menang" berlaku untuk **model generatif serbaguna**, bukan untuk semua tugas.

**Di mana encoder masih dipakai pada 2026 (G5).** Unduhan 30 hari terakhir di API Hugging Face, 24 Des 2026 [dicek; indikator kasar karena unduhan termasuk CI dan cache]: `sentence-transformers/all-MiniLM-L6-v2` (encoder embedding) 139.086.511; `cross-encoder/ms-marco-MiniLM-L6-v2` (reranker) 47.278.777; `google-bert/bert-base-uncased` 27.705.104, hampir sama dengan `openai-community/gpt2` 27.619.073; `FacebookAI/roberta-base` 10.952.443; `answerdotai/ModernBERT-base` 2.480.418. Pemakaian utama: embedding dan retrieval (M28), reranking (M28–M29), klasifikasi dan moderasi, NER, deteksi PII, serta encoder teks untuk model gambar (kursus `../AI Image`).

### 2.11 In-context learning (`s-icl`)

**Definisi.** GPT-3 (§1, Gambar 1.1) [dicek]: "We use the term 'in-context learning' to describe the inner loop of this process, which occurs within the forward-pass upon each sequence." Model menerima contoh pasangan input–output di prompt dan menerapkan polanya pada input baru, **tanpa satu pun bobot berubah**. Miskonsepsi wajib: ICL tidak mengubah bobot; hanya aktivasi (dan KV cache) yang berbeda. Begitu prompt dihapus, "pelajaran" hilang.

**Contoh.** Prompt "France => Paris\nJapan => Tokyo\nItaly =>" mendorong model menjawab " Rome" walau tidak pernah dilatih untuk format `=>`. Lab `lab-icl` mengukur ini pada dua model lokal kecil (§7.4).

**Apa yang diketahui tentang mekanismenya.**
- *Induction head* (Olsson dkk. 2022, arXiv 2209.11895) [dicek]: head yang menyalin pola [A][B] … [A] → [B]. Mereka menyajikan "preliminary and indirect evidence" bahwa induction head "might constitute the mechanism for the majority of all in-context learning in large transformer models", dengan enam garis bukti: kemunculannya bertepatan dengan lonjakan kemampuan ICL (tonjolan di kurva loss); bukti kausal kuat untuk model kecil attention-only, korelasional untuk model besar dengan MLP. Rincian sirkuit dan lab-nya milik M41 (`lab` induction head pada model 260K dan GPT-2: head 5.5 dan 6.9 GPT-2 small, FACTS-RISET R10).
- *ICL sebagai optimisasi implisit*: von Oswald dkk. 2022 (arXiv 2212.07677) [dicek] memberi konstruksi bobot di mana satu lapisan linear self-attention setara satu langkah gradient descent pada loss regresi, dan Transformer yang dilatih pada regresi linear menemukan bobot yang cocok dengan konstruksi itu; Akyürek dkk. 2022 (2211.15661) dan Garg dkk. 2022 (2208.01066) menunjukkan Transformer bisa mempelajari kelas fungsi sederhana di konteks. *Batas*: hasil ini pada model yang **dilatih khusus** untuk ICL pada data sintetis; Shen dkk. 2023 (2310.08540) [dicek] menyoroti asumsi yang tidak cocok dengan LLM nyata dan menemukan perilaku ICL vs GD yang tidak konsisten pada LLaMA-7B; Deutch dkk. 2023 (2311.07772) juga meninjau ulang analogi ini.
- *Pandangan Bayes*: Xie dkk. 2021 (2111.02080) menjelaskan ICL sebagai inferensi Bayes implisit atas "konsep" laten dokumen pretraining.
- *Dari data*: Chan dkk. 2022 (2205.05055) menemukan sifat distribusi data (mis. burstiness, banyak kelas langka) mendorong munculnya ICL; Singh dkk. 2023 (2311.08360) [dicek] menunjukkan ICL bisa **transien**: muncul lalu digantikan in-weights learning sementara loss terus turun.

**Batas yang terukur.**
- Min dkk. 2022 (2202.12837) [dicek]: mengganti label demonstrasi secara acak "barely hurts performance" pada tugas klasifikasi dan pilihan ganda di 12 model termasuk GPT-3; yang penting adalah ruang label, distribusi input, dan format.
- Wei dkk. 2023 (2303.03846) [dicek]: model kecil mengabaikan label yang dibalik dan bertumpu pada prior semantik; kemampuan mengalahkan prior dan memakai label tak bermakna (foo/bar) muncul terutama pada skala besar.
- Zhao dkk. 2021 (2102.09690, "Calibrate Before Use") dan Lu dkk. 2021 (2104.08786): hasil few-shot sangat peka terhadap pilihan dan **urutan** contoh.
- Agarwal dkk. 2024 (2404.11018) [dicek]: dengan konteks panjang, "many-shot" ICL (ratusan–ribuan contoh) memberi peningkatan signifikan dan "is effective at overriding pretraining biases".
- ICL tidak menciptakan pengetahuan yang tidak ada di bobot: lab `lab-icl` tugas `en-ke-id` (terjemahan Inggris → Indonesia) memperlihatkan kurva yang tetap rendah pada model kecil berbahasa Inggris.

### 2.12 Cara membaca pohon keluarga model (`s-keluarga-model`)

Tiga cabang dari Transformer 2017: **encoder** (BERT dan keturunannya, kini "encoder modern"), **decoder** (GPT dan hampir semua LLM generatif 2023–2026), **encoder–decoder** (T5, BART, kini T5Gemma). Garis **terbuka** (bobot bisa diunduh, ada `config.json`) vs **tertutup** (API saja; arsitektur dan ukuran tidak dipublikasikan, FACTS §4). Keluarga yang **berhenti**: GPT-3 asli (API), OPT dan BLOOM (tanpa penerus), PaLM (Google memakai merek Gemini untuk generasi berikutnya sejak Desember 2023, R01), Llama di organisasi resmi `meta-llama` (terakhir Llama 4, April 2025; R01), T5 asli (diteruskan oleh T5Gemma). Cara menemukan fakta resmi: (1) arXiv/laporan teknis untuk arsitektur dan data; (2) `config.json` dan metadata safetensors di Hugging Face untuk ukuran persis (M20); (3) kartu model untuk lisensi dan bahasa; (4) halaman model dan changelog vendor untuk model tertutup, dengan tanggal; (5) jangan memakai blog sekunder untuk angka.

## 3. Detail arsitektur & layer

Semua angka dihitung dari `config.json` resmi dan dicocokkan dengan instansiasi `from_config` di meta device (transformers 5.27.1) [dijalankan, `params_pipe.py`].

### 3a. BERT-base (`google-bert/bert-base-uncased`): V = 30.522, d = 768, L = 12, h = 12, FFN 3.072, posisi 512

| Komponen | Operasi | Hyperparameter | Shape keluaran (B, T) | Parameter |
|---|---|---|---|---|
| word embedding | lookup | 30.522 × 768 | (B, T, 768) | 23.440.896 |
| position embedding | lookup terlatih | 512 × 768 | (B, T, 768) | 393.216 |
| token type embedding | lookup (kalimat A/B untuk NSP) | 2 × 768 | (B, T, 768) | 1.536 |
| LayerNorm embedding | γ, β | 768 | (B, T, 768) | 1.536 |
| **subtotal embedding** | | | | **23.837.184** |
| per blok: Q, K, V | 3 × Linear(768, 768) + bias | 12 head × 64 | (B, T, 768) | 1.771.776 |
| per blok: proyeksi output + LN | Linear(768, 768) + bias; LN | — | (B, T, 768) | 590.592 + 1.536 |
| per blok: FFN | Linear(768, 3.072) → GELU → Linear(3.072, 768), bias; LN | 4d | (B, T, 768) | 2.362.368 + 2.360.064 + 1.536 |
| **per blok total** | post-LN, attention **tanpa causal mask** | | | **7.087.872** |
| 12 blok | | | (B, T, 768) | 85.054.464 |
| pooler (`[CLS]` → tanh) | Linear(768, 768) | — | (B, 768) | 590.592 |
| kepala MLM | Linear(768, 768) + GELU + LN, lalu decoder **berbagi bobot** dengan word embedding + bias 30.522 | — | (B, T, 30.522) | 622.650 |
| kepala NSP | Linear(768, 2) | — | (B, 2) | 1.538 |

Total `BertForMaskedLM` (tanpa pooler dan NSP) = 23.837.184 + 85.054.464 + 622.650 = **109.514.298** (sama dengan hitungan model termuat). `BertForPreTraining` (pooler + MLM + NSP) = **110.106.428**, sama persis dengan `safetensors.total` di API HF: checkpoint menyimpan kepala pretraining. Saat dimuat sebagai `BertForMaskedLM`, transformers 5.27.1 menampilkan "LOAD REPORT" dengan kunci `bert.pooler.*` dan `cls.seq_relationship.*` berstatus UNEXPECTED: itu normal [dijalankan].

**Aha untuk miskonsepsi 1.** Tumpukan 12 blok BERT-base (85.054.464) **identik jumlah parameternya** dengan 12 blok GPT-2 small (`transformer.h` = 85.054.464; FACTS-RISET R12: 7.087.872 per blok). Bedanya: mask (penuh vs kausal), objektif (MLM+NSP vs CLM), letak LayerNorm (post-LN vs pre-LN + LN akhir), vocab (30.522 WordPiece vs 50.257 BPE), dan konteks (512 vs 1.024).

### 3b. GPT-2 small (decoder) — ringkas, rincian di M12/M13

wte 38.597.376 (50.257 × 768, berbagi dengan `lm_head`) + wpe 786.432 (1.024 × 768) + 12 blok 85.054.464 + `ln_f` 1.536 = **124.439.808** [dijalankan; FACTS §3]. Mask: segitiga bawah. Keluaran (B, T, 50.257) di **setiap** posisi (semua posisi menjadi target).

### 3c. T5-small (`google-t5/t5-small`, encoder–decoder): d 512, d_kv 64, 8 head, FFN 2.048 (ReLU), 6 + 6 blok, V = 32.128, embedding berbagi

| Komponen | Operasi | Parameter |
|---|---|---|
| `shared` | embedding bersama encoder, decoder, dan `lm_head` (tied) | 16.449.536 |
| blok encoder (×6) | self-attention **penuh** q, k, v, o tanpa bias (4 × 512²) + RMS-LayerNorm (hanya skala) + FFN wi, wo + LN | 3.146.752 per blok |
| bias posisi relatif | 32 bucket × 8 head, hanya di blok 0 tiap tumpukan (M11) | 256 + 256 |
| blok decoder (×6) | self-attention **kausal** + LN + **cross-attention** ke keluaran encoder + LN + FFN + LN | 4.195.840 per blok |
| LN akhir | encoder dan decoder | 512 + 512 |
| **total unik** | | **60.506.624** |

Tumpukan encoder 18.880.768 (+ LN akhir 512), decoder 25.175.296 (+ 512) menurut `named_parameters` [dijalankan]. API HF melaporkan `safetensors.total` 60.506.880: selisih 256 = satu tabel 32 × 8. Terverifikasi (header `model.safetensors`, dicek 24 Des 2026): checkpoint menyimpan `decoder.block.0.layer.1.EncDecAttention.relative_attention_bias.weight` yang tidak dipakai model; transformers 5.27.1 mencantumkan kunci ini di `T5ForConditionalGeneration._keys_to_ignore_on_load_unexpected`.

### 3d. mmBERT-small (encoder modern multibahasa) — dipakai `lab-isi-kata`

`ModernBertForMaskedLM`, 140.897.536 parameter: embedding 98.304.384 (256.000 × 384 + norm), lapisan 42.188.928, kepala 147.456 + 384, bias decoder 256.000 (bobot decoder berbagi dengan embedding); `max_position_embeddings` 8.192; mask token `<mask>` [dijalankan]. **70 % parameternya adalah tabel embedding** karena vocab 256.000 token untuk >1.800 bahasa: pola yang sama dengan Gemma (M06, M20).

### 3e. Struktur data: matriks visibilitas (dipakai `lab-mask-visibilitas`)

| Arsitektur | Blok attention | Bentuk mask | Tautan (T = 6; T_enc = T_dec = 6) | Rumus umum |
|---|---|---|---|---|
| Encoder | self | penuh | 36 | \(T^2\) |
| Decoder | self | segitiga bawah | 21 | \(T(T+1)/2\) |
| Encoder–decoder | self encoder | penuh | 36 | \(S^2\) |
| | self decoder | segitiga bawah | 21 | \(T(T+1)/2\) |
| | cross | penuh, persegi panjang | 36 | \(T\cdot S\) |
| Prefix LM (P = 3) | self | blok penuh P × P + segitiga | 24 | \(P^2+\tfrac{T(T+1)-P(P+1)}{2}\) |

## 4. Kode terverifikasi & referensi fungsi

Lingkungan: `.work/venv` (Python 3.12), torch 2.16.0+cpu, transformers 5.27.1, huggingface_hub 2.8.0 (FACTS §2). Semua skrip di `.work/scratch/riset-M14/`; versi bersih untuk builder di §11.

### 4.1 Tiga objektif tanpa library — `[dijalankan]`

```python
# inti code/tiga_objektif.py (RNG mulberry32 dari project/llm_mini/rng.py agar sama dengan JavaScript)
import re, math
from llm_mini.rng import Rng
def tokenize(text): return re.findall(r"\w+|[^\w\s]", text)
def rnd(x): return math.floor(x + 0.5)                     # aturan pembulatan lab (lihat §2.5)
def shuffle(a, rng):                                        # Fisher–Yates
    for i in range(len(a) - 1, 0, -1):
        j = rng.int(0, i); a[i], a[j] = a[j], a[i]
    return a
def mlm_bert(tokens, seed, p=0.15, max_pred=20, vocab=VOCAB):
    rng, n = Rng(seed), len(tokens)
    num = min(max_pred, max(1, rnd(n * p)))
    out, dec = list(tokens), {}
    for idx in shuffle(list(range(n)), rng)[:num]:          # keputusan diambil dalam urutan acak (seperti kode BERT)
        if rng.uniform() < 0.8:   out[idx] = "[MASK]"; dec[idx] = "MASK"
        elif rng.uniform() < 0.5: dec[idx] = "tetap"
        else: w = vocab[rng.int(0, len(vocab) - 1)]; out[idx] = w; dec[idx] = "acak:" + w
    return out, dec                                          # label = token asli hanya di posisi dec
def segment(num_items, num_segs, rng):                      # partisi acak (setara _random_segmentation T5)
    a = shuffle([1 if i < num_segs - 1 else 0 for i in range(num_items - 1)], rng)
    lens = [1]
    for x in a:
        if x: lens.append(1)
        else: lens[-1] += 1
    return lens
def span_t5(tokens, seed, density=0.15, mean_span=3.0):
    rng, n = Rng(seed), len(tokens)
    nn = min(max(rnd(n * density), 1), n - 1); ns = max(rnd(nn / mean_span), 1)
    noise, keep = segment(nn, ns, rng), segment(n - nn, ns, rng)   # urutan pemanggilan RNG: noise dulu
    inp, tgt, i = [], [], 0
    for s in range(ns):                                      # non-noise lalu noise, berselang
        inp += tokens[i:i + keep[s]]; i += keep[s]
        inp.append(f"<extra_id_{s}>"); tgt.append(f"<extra_id_{s}>")
        tgt += tokens[i:i + noise[s]]; i += noise[s]
    return inp + ["</s>"], tgt + ["</s>"]
```
Keluaran nyata (kalimat "Kucing hitam itu tidur di atas kursi kayu yang sudah tua ." T = 12):
```text
seed 1   MLM 2 {'4': 'MASK', '10': 'MASK'}  Kucing hitam itu tidur [MASK] atas kursi kayu yang sudah [MASK] .
seed 42  MLM 2 {'0': 'MASK', '2': 'acak:tidur'}  [MASK] hitam tidur tidur di atas kursi kayu yang sudah tua .
T5 in   Kucing hitam itu tidur di atas kursi kayu yang sudah <extra_id_0> </s>
T5 tgt  <extra_id_0> tua . </s>   | total 4
```

### 4.2 `DataCollatorForLanguageModeling` — `[dijalankan]`

```python
tok = AutoTokenizer.from_pretrained("google-bert/bert-base-uncased")
enc = tok(["the cat sat on the mat because it was tired and wanted to sleep all afternoon"], return_special_tokens_mask=True)
col = DataCollatorForLanguageModeling(tokenizer=tok, mlm=True, mlm_probability=0.15, return_tensors="pt", seed=0)
out = col([{"input_ids": enc["input_ids"][0], "special_tokens_mask": enc["special_tokens_mask"][0]}])
# trial 0: 3 label dari 18 | ['[CLS]','the','[MASK]','sat',...,'and','[MASK]','to','sleep','all','afternoon','[SEP]']
# trial 1: 3 label | trial 2: 5 label  (Bernoulli per token → jumlah target berubah-ubah)
```

### 4.3 Fill-mask dan pembanding kausal — `[dijalankan]` (ringkasan `code/fillmask_cpu.py`)

```python
tok = AutoTokenizer.from_pretrained(repo); model = AutoModelForMaskedLM.from_pretrained(repo).eval()
s = text.replace("___", tok.mask_token)                     # "[MASK]" untuk BERT, "<mask>" untuk mmBERT
enc = tok(s, return_tensors="pt")
pos = (enc["input_ids"][0] == tok.mask_token_id).nonzero()[0].item()
with torch.inference_mode():
    p = torch.softmax(model(**enc).logits[0, pos].float(), -1)
v, ix = torch.topk(p, 10)                                   # 10 tebakan teratas + probabilitas
# pembanding: GPT-2 hanya melihat konteks kiri
ids = [gtok.bos_token_id] + gtok.encode(text.split("___")[0].rstrip(), add_special_tokens=False)
p_kiri = torch.softmax(gpt2(torch.tensor([ids])).logits[0, -1], -1)
```
Waktu di mesin pembuat: BERT-base ±41 detik (termasuk unduh 440 MB), mmBERT-small ±41 detik (unduh 564 MB), 40 kalimat.

### 4.4 Kurva ICL — `[dijalankan]` (ringkasan `code/icl_cpu.py`)

```python
# skor teacher forcing: benar bila argmax di setiap posisi jawaban = token jawaban acuan
p = tok.encode(prompt, add_special_tokens=False); g = tok.encode(" " + gold, add_special_tokens=False)
h = model.base_model(input_ids=ids, attention_mask=att).last_hidden_state   # GPT-2: .transformer, Llama: .model
rows = torch.log_softmax(model.lm_head(h[n, len(p)-1 : len(p)-1+len(g)]).float(), -1)
ok = bool((rows.argmax(-1) == torch.tensor(g)).all())
```
Pelajaran performa: menghitung `lm_head` hanya di posisi jawaban (bukan logits penuh B × T × V) dan mengurutkan prompt menurut panjang sebelum batching. Pakai `model.base_model`, bukan `model.model` (GPT-2 menyimpan tubuhnya di `.transformer`; `model.model` gagal).

### 4.5 Kartu fungsi

**`transformers.AutoModelForMaskedLM`** (transformers 5.27.1) [introspeksi + dijalankan]
- Signature: `AutoModelForMaskedLM.from_pretrained(pretrained_model_name_or_path, *model_args, config=None, cache_dir=None, force_download=False, local_files_only=False, token=None, revision=None, proxies=None, subfolder='', **kwargs)`; `from_config(config, **kwargs)`. Catatan: `inspect.signature(AutoModelForMaskedLM.from_pretrained)` di 5.27.1 menampilkan `(*model_args, config=None, …)` tanpa argumen pertama (artefak pembungkus classmethod); source `_BaseAutoModelClass.from_pretrained` tetap menerima `pretrained_model_name_or_path` sebagai argumen pertama [introspeksi verifikator].

| Parameter | Tipe | Default | Arti |
|---|---|---|---|
| `pretrained_model_name_or_path` | str / path | — | ID repo HF atau folder lokal |
| `revision` | str | `None` (= `main`) | commit/branch; isi SHA untuk reproduksi |
| `dtype` (kwargs) | str / torch.dtype | — | **nama baru** untuk `torch_dtype` (v5) |
| `attn_implementation` (kwargs) | str | `sdpa` bila didukung | `"eager"` wajib bila butuh peta attention (FACTS §2) |
| `token`, `local_files_only` | — | `None`, `False` | autentikasi; mode offline |
- Return: kelas `*ForMaskedLM` sesuai `config.model_type` (mis. `BertForMaskedLM`, `ModernBertForMaskedLM`); `model(**enc).logits` shape (B, T, V).
- Jebakan: (1) model yang disimpan sebagai `BertForPreTraining` memuat dengan LOAD REPORT "UNEXPECTED" untuk pooler/NSP (aman); (2) mask token berbeda per tokenizer (`[MASK]`, `<mask>`): selalu pakai `tok.mask_token`; (3) tipe yang terdaftar 51 (termasuk `bert`, `roberta`, `electra`, `deberta-v2`, `modernbert`, `eurobert`, `distilbert`, `xlm-roberta`).
- Dokumentasi: https://huggingface.co/docs/transformers/model_doc/auto

**`transformers.AutoModelForCausalLM`** [introspeksi + dijalankan]
- Signature identik dengan di atas (`from_pretrained(pretrained_model_name_or_path, *model_args, config=None, …, **kwargs)`).
- Return: `*ForCausalLM` / `GPT2LMHeadModel`; logits (B, T, V); `generate(...)` tersedia. 204 tipe model terdaftar, termasuk `gpt2`, `llama`, `qwen3`, `gemma4`, `deepseek_v4`, `gpt_oss`, `modernbert-decoder`, dan `bert` (`BertLMHeadModel`).
- Jebakan: tubuh model diakses lewat `model.base_model` (nama atribut berbeda per arsitektur); `pad_token_id` sering `None` pada model dasar (isi `eos_token_id` saat `generate`); `output_attentions` butuh `eager`.

**`transformers.AutoModelForSeq2SeqLM`** [introspeksi]
- Signature identik. Return: `T5ForConditionalGeneration`, `BartForConditionalGeneration`, dll. (38 tipe, termasuk `t5`, `mt5`, `umt5`, `bart`, `mbart`, `marian`, `t5gemma`, `t5gemma2`, serta banyak model ASR).
- Pemakaian: `model(input_ids=…, labels=…)` menggeser label menjadi input decoder secara otomatis; `generate` menghasilkan dari decoder.
- Jebakan: pipeline `text2text-generation` sudah dihapus, jadi encoder–decoder dipanggil langsung lewat kelas ini; T5 butuh awalan tugas sesuai data latihnya.

**`transformers.pipeline`** [introspeksi + dijalankan]
- Signature: `pipeline(task=None, model=None, config=None, tokenizer=None, feature_extractor=None, image_processor=None, video_processor=None, processor=None, revision=None, use_fast=True, token=None, device=None, device_map=None, dtype='auto', trust_remote_code=None, model_kwargs=None, pipeline_class=None, **kwargs) -> Pipeline`.
- 25 task di versi terpasang: `any-to-any`, `audio-classification`, `automatic-speech-recognition`, `decision`, `depth-estimation`, `document-question-answering`, `feature-extraction`, `fill-mask`, `image-classification`, `image-feature-extraction`, `image-segmentation`, `image-text-to-text`, `keypoint-matching`, `mask-generation`, `object-detection`, `table-question-answering`, `text-classification`, `text-generation`, `text-to-audio`, `token-classification`, `video-classification`, `zero-shot-audio-classification`, `zero-shot-classification`, `zero-shot-image-classification`, `zero-shot-object-detection`.
- **Task yang sudah tidak ada** (petunjuk pramuka S3 §1.3, dicek ulang): `summarization`, `translation`, `text2text-generation`, `question-answering`, `conversational`. Pesan nyata: `KeyError: 'The task text2text-generation has been removed from transformers. Use the `text-generation` pipeline with a chat model instead. See the migration guide …'` (sama untuk `summarization`, `translation`, `question-answering`; untuk `conversational` pesannya `Unknown task conversational, available tasks are […]`).
- `fill-mask`: parameter `top_k`, `targets`, `tokenizer_kwargs`; keluaran list dict berkunci `score`, `token`, `token_str`, `sequence`. Contoh nyata: "Paris is the capital of [MASK]." → france 0,9509; algeria 0,0115; morocco 0,0032.
- Jebakan: default `dtype='auto'`; tutorial lama `pipeline("summarization")` atau `pipeline("question-answering")` gagal dengan `KeyError`.

**`transformers.DataCollatorForLanguageModeling`** [introspeksi + dijalankan]
- Signature: `DataCollatorForLanguageModeling(tokenizer, mlm=True, whole_word_mask=False, mlm_probability=0.15, mask_replace_prob=0.8, random_replace_prob=0.1, pad_to_multiple_of=None, return_tensors='pt', seed=None)`.

| Parameter | Tipe | Default | Arti |
|---|---|---|---|
| `tokenizer` | PreTrainedTokenizerBase | — | harus punya `mask_token` bila `mlm=True` |
| `mlm` | bool | `True` | `False` = label untuk causal LM (label = input, padding −100) |
| `whole_word_mask` | bool | `False` | menggantikan kelas `DataCollatorForWholeWordMask` yang sudah tidak ada |
| `mlm_probability` | float | 0,15 | peluang tiap token terpilih (Bernoulli) |
| `mask_replace_prob` | float | 0,8 | porsi terpilih yang menjadi `[MASK]` |
| `random_replace_prob` | float | 0,1 | porsi terpilih yang menjadi token acak (diskalakan 0,1/0,2 dari sisa) |
| `pad_to_multiple_of` | int | `None` | padding kelipatan (efisiensi Tensor Core) |
| `return_tensors` | str | `"pt"` | v5 hanya PyTorch |
| `seed` | int | `None` | generator acak sendiri, berguna untuk reproduksi |
- Return: dict `input_ids` (dikorupsi), `labels` (token asli di posisi terpilih, −100 di tempat lain), `attention_mask` bila ada.
- Jebakan: jumlah target per sekuens acak (beda dengan kode asli BERT); token spesial dikecualikan hanya bila `special_tokens_mask` diberikan atau bisa dihitung tokenizer; `mlm=False` untuk causal LM tidak menggeser label (pergeseran terjadi di dalam model).
- Dokumentasi: https://huggingface.co/docs/transformers/main_classes/data_collator

**`torch.full`** — `full(size, fill_value, *, out=None, dtype=None, layout=torch.strided, device=None, requires_grad=False) -> Tensor` (docstring torch 2.16.0+cpu; fungsi C sehingga `inspect.signature` gagal; kartu ditambahkan orchestrator 25 Des 2026 setelah builder M14 memakainya di kode modul, dicek di venv). Membuat tensor berbentuk `size` berisi `fill_value`. Jebakan: dtype mengikuti `fill_value` bila `dtype` tidak diberikan, jadi `full((2, 3), 7)` menjadi int64, sedangkan `full((2,), 0.5)` menjadi float32. Untuk mask skor, pakai `full(..., -float("inf"))` atau `torch.finfo(dtype).min`. Dokumentasi: https://docs.pytorch.org/docs/stable/generated/torch.full.html

**`torch.zeros`** — `zeros(*size, *, out=None, dtype=None, layout=torch.strided, device=None, requires_grad=False) -> Tensor` (docstring torch 2.16.0+cpu; kartu ditambahkan orchestrator 25 Des 2026, dicek di venv). Bentuk boleh diberikan sebagai argumen terpisah `zeros(2, 3)` atau tuple `zeros((2, 3))`. Jebakan: dtype bawaan float32; untuk indeks token pakai `dtype=torch.long`. Dokumentasi: https://docs.pytorch.org/docs/stable/generated/torch.zeros.html

## 5. Angka penting & praktik industri

### 5.1 Ringkasan skala keluarga (sumber primer, dicek 24 Des 2026)

| Model | Tahun | Arsitektur | Parameter | Data pretraining | Konteks | Objektif |
|---|---|---|---|---|---|---|
| ELMo | 2018 | biLSTM 2 lapis | — | 1B Word Benchmark, 10 epoch | — | LM maju + mundur |
| GPT-1 | 2018 | decoder 12 lapis, d 768 | ±117M (lihat §2.8) | BooksCorpus | 512 | causal LM |
| BERT-base / large | 2018 | encoder 12/24 lapis | 110M / 340M | 3,3 miliar kata | 512 | MLM + NSP |
| GPT-2 | 2019 | decoder, 48 lapis (terbesar) | 1,5B | WebText 40 GB | 1.024 | causal LM |
| RoBERTa | 2019 | encoder | (seperti BERT) | >160 GB | 512 | MLM dinamis |
| T5 | 2019 | encoder–decoder | 60M (small) … 11B | C4 ±750 GB | 512 | span corruption |
| BART-large | 2019 | encoder–decoder 12 + 12, d 1024 | — | sama dengan RoBERTa | — | text infilling + permutasi |
| ELECTRA | 2020 | encoder + generator | — | — | — | replaced token detection |
| GPT-3 | 2020 | decoder 96 lapis, d 12.288 | 175B | 300 miliar token | 2.048 | causal LM |
| ModernBERT-base / large | 2024 | encoder modern | 149.655.232 / 395.881.664 (API HF) | 2 triliun token | 8.192 | MLM |
| mmBERT-small | 2025 | encoder modern | 140.897.536 | 3T token, >1.800 bahasa | 8.192 | MLM (rasio mask menurun) |

GPT-3 Tabel 2.1 lengkap [dicek]: Small 125M (12 lapis, d 768, 12 head, d_head 64, batch 0,5M, lr 6,0e-4); Medium 350M (24, 1024, 16, 64, 0,5M, 3,0e-4); Large 760M (24, 1536, 16, 96, 0,5M, 2,5e-4); XL 1,3B (24, 2048, 24, 128, 1M, 2,0e-4); 2,7B (32, 2560, 32, 80, 1M, 1,6e-4); 6,7B (32, 4096, 32, 128, 2M, 1,2e-4); 13B (40, 5140, 40, 128, 2M, 1,0e-4); 175B (96, 12288, 96, 128, 3,2M, 0,6e-4). Semua dilatih 300 miliar token.

### 5.2 Praktik industri 2026 (bertanggal)

- **Pretraining generatif = decoder-only causal LM.** Semua flagship terbuka di R01 §6.2 (DeepSeek-V4, Kimi K3, Qwen3.5/3.8/4, Gemma 4, gpt-oss, Mistral Large 4) adalah decoder; model tertutup tidak mempublikasikan arsitektur (FACTS §4), jadi "decoder-only" untuk mereka **tidak dinyatakan resmi**.
- **Encoder untuk embedding, retrieval, reranking, klasifikasi.** Bukti pemakaian: unduhan 30 hari (API HF, 24 Des 2026) di §2.10. Papan MTEB akhir 2026 dipuncaki embedder turunan LLM decoder 4–27B (pramuka S3 §7.1, belum dibuka ulang; milik M28), tetapi model embedding yang **paling banyak diunduh** tetap encoder kecil.
- **Encoder–decoder bertahan di ceruk**: terjemahan dan ASR (peta `AutoModelForSeq2SeqLM` didominasi model suara), dan riset adaptasi decoder → encoder–decoder (T5Gemma 2).
- **Aturan praktis** (bukan fakta bersumber): untuk klasifikasi volume tinggi dengan label tetap, mulai dari encoder kecil yang di-fine-tune; untuk tugas yang berubah-ubah atau butuh generasi, pakai LLM decoder dengan prompting/few-shot; ukur keduanya pada data sendiri (M40, M46).
- **Hyperparameter MLM modern**: 15 % bukan hukum alam. mmBERT memakai "inverse mask ratio schedule" (abstrak, arXiv 2509.06888); T5 menemukan laju 10–25 % hampir sama (§2.4).

## 6. Perkembangan terbaru 2025–2026

| Tanggal | Peristiwa | Sumber primer | Mengapa penting |
|---|---|---|---|
| 2024-12-18 | ModernBERT (Answer.AI, LightOn dkk.) | arXiv 2412.13663; repo HF 2024-12-11, Apache-2.0 | resep LLM (RoPE, GeGLU, attention lokal–global, unpadding, 8K) masuk ke encoder |
| 2025-02-26 | NeoBERT | arXiv 2502.19587; HF `chandar-lab/NeoBERT` MIT | encoder Inggris generasi baru |
| 2025-03-07 | EuroBERT (210M, 610M, 2,1B) | arXiv 2503.05500; HF Apache-2.0 | encoder multibahasa Eropa |
| 2025-04-08 | T5Gemma: adaptasi decoder Gemma 2 menjadi encoder–decoder | arXiv 2504.06225; repo HF 2025-06-19 (lisensi Gemma, gated) | encoder–decoder lahir kembali dari decoder |
| 2025-07-15 | Ettin: pasangan encoder/decoder 17M–1B, data terbuka 2T token (ICLR 2026) | arXiv 2507.11412 v2 (12 Mar 2026); HF MIT | perbandingan adil: encoder unggul klasifikasi/retrieval, decoder unggul generasi |
| 2025-09-08 | mmBERT (3T token, >1.800 bahasa) | arXiv 2509.06888; HF `jhu-clsp/mmBERT-small` MIT | encoder multibahasa modern, termasuk bahasa Indonesia (diuji di `lab-isi-kata`) |
| 2025-12-16 | T5Gemma 2 (270M-270M, 1B-1B, 4B-4B; multimodal, konteks panjang) | arXiv 2512.14856; blog Google | encoder–decoder kuat di konteks panjang; hanya checkpoint pretrain |
| 2026-01-26 | transformers v5 (5.0.0 di PyPI): pipeline `summarization`, `translation`, `text2text-generation`, `question-answering` dihapus (terverifikasi di 5.27.1; versi minor persis penghapusan belum dicek) | PyPI + introspeksi (FACTS §2) | API berpusat pada decoder/chat |
| 2026-07-27 | LFM2.5-Encoder 230M/350M (Liquid AI; 15 bahasa; lisensi `other`) | API HF (`createdAt` repo dasar; repo turunan `LFM2.5-Encoder-350M-PII-Detector` tercatat 2026-06-12, jadi tanggal rilis publik persis belum pasti) | encoder dari lab di luar Transformer murni |
| 2026-10-10 | UltraBERT 150M/380M (DMIS Lab; Inggris; konteks native 32K; Apache-2.0) | API HF + README | encoder yang mengklaim SOTA klasifikasi **dan** retrieval |
| 2026-11-18 | NandiBERT-150M (FrontiersMind; bahasa India + `id`, `ms`; Apache-2.0) | API HF + README | encoder baru yang mencantumkan bahasa Indonesia |
| 2025-12 s.d. 2026-09 | ModernBERT per bahasa: Turki (TabiBERT, arXiv 2512.23065, v1 28 Des 2025), Portugis (moBERTo, 2606.22722, 21 Jun 2026; BERTomelo, 2606.28999, 27 Jun 2026), Polandia (Polish ModernBERT, 2609.01379, 1 Sep 2026) | arXiv abs (judul dan tanggal v1 dicek verifikator 24 Des 2026; isi tidak dibaca) | encoder modern menjadi resep standar untuk bahasa non-Inggris |

Catatan: tidak ditemukan satu "penerus umum" ModernBERT pada 2026; arusnya adalah encoder per bahasa/domain dan encoder berkonteks panjang. Diffusion language model (mis. LLaDA, arXiv 2502.09992, Feb 2025) memakai Transformer **dua arah** dengan objektif mirip MLM untuk generasi; itu wilayah M21, cukup satu kalimat di halaman ini sebagai "MLM kembali lewat jalan lain".

## 7. Spesifikasi lab interaktif

Semua data lab ada di sidecar `research/data/R14-pretraining-keluarga.json` (kunci disebut per lab). Library yang dipakai: `IMG.rng` (mulberry32, sudah ada) untuk RNG; `plot2d.js` untuk grafik; `V3.tree`/`V3.graph` (FOUNDATION-SPEC §3.3) untuk 3D. Tidak ada model yang dijalankan di browser: dua lab aset nyata memakai hasil inferensi CPU praterhitung berlabel.

### 7.1 `lab-mask-visibilitas` — Siapa Boleh Melihat Siapa (2D)

- **Tujuan / yang harus disadari:** tiga keluarga arsitektur berbeda **hanya** pada mask attention. Encoder = penuh, decoder = segitiga, encoder–decoder = penuh + segitiga + cross.
- **Data:** `visibilitas_T6` (matriks 0/1 dan jumlah tautan). Token contoh: "budi makan nasi di warung kemarin" (T = 6; untuk encoder–decoder, sumber = kalimat Indonesia, target = "budi ate rice at the stall" 6 token).
- **Algoritma:** `enc[i][j]=1`; `dec[i][j] = j<=i ? 1 : 0`; `cross[i][j]=1` (baris = posisi decoder, kolom = posisi encoder); prefix LM: `pre[i][j] = (j<P || j<=i) ? 1 : 0`. Jumlah tautan = jumlah sel bernilai 1.
- **Kontrol:** pilihan arsitektur {Encoder, Decoder, Encoder–decoder, Prefix LM}; slider T (2–12, default 6); slider P untuk prefix LM (1…T, default 3); tombol "bandingkan biaya" (tabel jumlah tautan keempat arsitektur untuk T saat ini); klik sel.
- **Visual:** grid T × T (encoder–decoder: tiga panel berdampingan "self encoder", "self decoder", "cross", panel cross boleh persegi panjang bila panjang sumber ≠ target, slider kedua `S`); sel 1 berwarna penuh, sel 0 abu-abu bergaris; klik sel (i, j) → kartu teks: "Token ke-i ('nasi') **boleh/tidak boleh** melihat token ke-j ('warung'). Alasan: …" (alasan per arsitektur: "MLM: jawaban sudah dihapus dari input", "CLM: token j adalah masa depan yang sedang ditebak", "cross: kalimat sumber sudah diketahui seluruhnya").
- **Vektor uji (dihitung Python):** (1) Encoder T = 6 → 36; (2) Decoder T = 6 → 21; (3) Encoder–decoder S = T = 6 → 36 + 21 + 36 = 93; (4) Prefix LM T = 6, P = 3 → 24, baris 0 = [1, 1, 1, 0, 0, 0]; (5) Decoder T = 12 → 78; (6) Prefix LM P = T → sama dengan encoder (T²).
- **Kasus tepi:** T = 1 (semua arsitektur 1 tautan; cross 1); P = 0 → prefix LM = decoder; S ≠ T → panel cross S kolom.

### 7.2 `lab-tiga-objektif` — Satu Kalimat, Tiga Objektif (2D)

- **Tujuan / yang harus disadari:** causal LM memakai **setiap** token sebagai target; masked LM hanya ±15 %; span corruption memprediksi ±15 % token asli ditambah sentinel.
- **Data:** kalimat ketikan pembaca (default "Kucing hitam itu tidur di atas kursi kayu yang sudah tua ."), vocab acak 24 kata (`tiga_objektif.vocab_acak`), aturan persis di `tiga_objektif.aturan`.
- **Algoritma (wajib identik dengan Python, §4.1):**
  1. `tokens = text.match(/[\p{L}\p{N}_]+|[^\s\p{L}\p{N}_]/gu)`; T = jumlah token.
  2. Causal: T pasangan `(<bos> + tokens[0..t-1]) → tokens[t]`.
  3. MLM: `rng = IMG.rng(seed)`; `num = min(maxPred, max(1, floor(T*p + 0.5)))`; acak indeks 0…T−1 dengan Fisher–Yates (i dari T−1 turun ke 1, `j = rng.int(0, i)`); untuk `num` indeks pertama **dalam urutan acak**: `u = rng.uniform()`; `u < 0.8` → `[MASK]`; selain itu `rng.uniform() < 0.5` → tetap; selain itu kata `vocab[rng.int(0, V-1)]`.
  4. Span (T5, `random_roll = false`): `nN = min(max(floor(T*d + 0.5), 1), T-1)`; `nS = max(floor(nN/m + 0.5), 1)`; `segment(nN, nS)` lalu `segment(T-nN, nS)` (keduanya memakai rng yang sama, urutan ini); berselang non-noise, noise; input = non-noise + `<extra_id_s>` per span + `</s>`; target = `<extra_id_s>` + isi span per span + `</s>`. `segment(n, k)`: array panjang n−1 berisi k−1 angka 1 di depan lalu 0, diacak Fisher–Yates, panjang segmen dibaca dari awal (1 = mulai segmen baru).
- **Kontrol:** teks; seed (bilangan bulat, default 42); p MLM (0,05–0,5, default 0,15); maxPred (default 20); densitas noise d (0,05–0,5, default 0,15); rata-rata panjang span m (1–5, default 3); tombol "contoh panjang" (paragraf 45 token di sidecar).
- **Visual:** tiga baris kartu token. Causal: semua token bertanda target (panah dari kiri). MLM: token terpilih diwarnai menurut keputusan (`[MASK]` merah, acak jingga, tetap kuning bergaris) dan label di bawahnya; token lain abu-abu "tidak ada loss". T5: input encoder dengan sentinel sebagai kapsul ungu, target decoder di bawahnya. Penghitung besar: "Target: CLM 12 · MLM 2 · T5 2 token asli (+1 sentinel +1 EOS = 4)". Grafik batang kecil "target per sekuens" untuk T = 128, 512, 1.024 dari tabel §2.5.
- **Vektor uji (dihitung Python, `tiga_objektif.vektor_uji`):**
  1. "Kucing hitam itu tidur di atas kursi kayu yang sudah tua ." seed 1 (T = 12): MLM 2 target {4: MASK, 10: MASK} → "Kucing hitam itu tidur [MASK] atas kursi kayu yang sudah [MASK] ."; T5 input "Kucing hitam itu tidur di atas kursi kayu yang sudah `<extra_id_0>` `</s>`", target "`<extra_id_0>` tua . `</s>`" (4 token).
  2. Kalimat yang sama, seed 42: MLM {0: MASK, 2: acak:"tidur"} → "[MASK] hitam tidur tidur di atas …"; seed 2026: {2: MASK, 10: MASK}.
  3. "Thank you for inviting me to your party last week ." seed 1 (T = 11): MLM {8: MASK, 9: MASK}; seed 42: {0: acak:"tidur", 9: MASK}; T5 target "`<extra_id_0>` week . `</s>`".
  4. Kalimat 23 token ("Model bahasa belajar menebak …") seed 2026: MLM 3 target {8: MASK, 17: MASK, 22: acak:"book"}; T5 noise 3, span 1, target "`<extra_id_0>` menjawab pertanyaan . `</s>`".
  5. Paragraf 45 token seed 7: T5 noise 7, span 2, panjang span noise [6, 1], non-noise [5, 33] → input "Pada tahun 2018 para peneliti `<extra_id_0>` kata yang hilang … model terbuka terbaru `<extra_id_1>` `</s>`", target "`<extra_id_0>` menemukan bahwa model yang dilatih menebak `<extra_id_1>` . `</s>`"; MLM 7 target {12: acak:"small", 19, 22, 31, 36, 38, 43: MASK}.
  6. Kalimat kucing, seed 3, d = 0,5, m = 2: noise 6, span 3 → input "Kucing hitam `<extra_id_0>` atas kursi `<extra_id_1>` yang sudah `<extra_id_2>` `</s>`", target "`<extra_id_0>` itu tidur di `<extra_id_1>` kayu `<extra_id_2>` tua . `</s>`".
- **Kasus tepi:** T = 0 (pesan "ketik kalimat"); T = 1 (MLM 1 target; span: tampilkan "butuh ≥ 2 token"); T = 2 → T5 input "halo `<extra_id_0>` `</s>`", target "`<extra_id_0>` dunia `</s>`"; kalimat pendek dengan d = 0,15 selalu menutup token terakhir (tampilkan catatan docstring T5 dan sarankan menaikkan d atau memakai paragraf panjang); pembulatan setengah (T = 30 → lab 5, kode asli BERT 4).

### 7.3 `lab-isi-kata` — Isi Kata yang Hilang (2D, aset nyata)

- **Tujuan / yang harus disadari:** konteks kiri **dan** kanan bersama-sama menentukan tebakan; itu kekuatan encoder. Decoder yang hanya melihat kiri memberi distribusi yang sama untuk dua kalimat yang kirinya identik. Bonus: model hanya tahu bahasa yang ada di data pretraining-nya.
- **Data (aset `fillmask-contoh`, kunci `fillmask_contoh`):** 40 kalimat buatan sendiri (20 Indonesia, 20 Inggris; 8 pasangan minimal Indonesia + 6 pasangan minimal Inggris dengan konteks kiri identik), 10 tebakan teratas + probabilitas dari dua encoder:
  - `google-bert/bert-base-uncased` (Apache-2.0, 109.514.298 parameter saat dimuat sebagai MLM, `model.safetensors` 440 MB, commit `86b5e09`);
  - `jhu-clsp/mmBERT-small` (MIT, 140.897.536 parameter, `pytorch_model.bin` 564 MB, commit `abc32620dd4f6ab06f5fbe905dc25f310618e09f`);
  - pembanding kausal `openai-community/gpt2` (MIT, commit `607a30d`) dengan konteks kiri saja (20 kalimat Inggris).
  Kondisi: CPU, float32, transformers 5.27.1, torch 2.16.0+cpu, 24 Des 2026; probabilitas = softmax atas seluruh vocab di posisi mask (tanpa filter subword/tanda baca). Lisensi aset turunan: mengikuti model (Apache-2.0/MIT), teks kalimat milik kursus.
- **Algoritma lab:** hanya menampilkan; tidak ada hitungan selain normalisasi lebar batang (p / p_maks).
- **Kontrol:** pilih kalimat (dropdown dikelompokkan per bahasa, pasangan minimal ditandai ⇄); pilih model {BERT-base 2018, mmBERT-small 2025}; toggle "tampilkan tebakan GPT-2 (hanya konteks kiri)"; tombol "tukar ke pasangan".
- **Visual:** kalimat dengan kotak kosong berkedip di posisi mask; 10 batang horizontal (token, probabilitas 3 desimal; subword `##…` diberi label "potongan kata"); kolom kanan GPT-2; label "hasil inferensi CPU, praterhitung 24 Des 2026".
- **Vektor uji (nilai nyata dari sidecar):**
  1. BERT, "She went to the ___ to buy some bread." → market 0,719; bakery 0,061; store 0,058. Pasangannya "… to see a doctor." → hospital 0,777; bathroom 0,039; clinic 0,034.
  2. GPT-2, konteks kiri "She went to the" (sama untuk kedua kalimat) → hospital 0,088; police 0,053; doctor 0,031; bathroom 0,015.
  3. BERT, "The ___ barked at the mailman all morning." → dog 0,285 (peringkat 1); "The ___ meowed …" → dog 0,210, cat 0,101 (peringkat 2): konteks kanan menggeser, belum membalik.
  4. mmBERT, "Ibu pergi ke ___ untuk memeriksakan giginya." → dokter 0,300; klinik 0,140; doktor 0,068. "Dia naik ___ dari bandara menuju Bali." → pesawat 0,339; pasangannya "… dari stasiun menuju Surabaya." → kereta 0,195 (peringkat 1).
  5. BERT (uncased, Inggris) pada kalimat Indonesia "Ibu pergi ke ___ untuk membeli sayur dan ikan." → "##pa" 0,049, "##la" 0,035 (potongan WordPiece): bukti bahwa model tidak mengenal bahasa yang tidak ada di data pretraining-nya.
  6. BERT, "Paris is the capital of ___." → france 0,951; mmBERT → France 0,915 (huruf besar, model cased).
- **Kasus tepi:** jawaban acuan multi-token (mis. "celsius" di BERT) → tampilkan "acuan tidak satu token"; varian huruf besar (mmBERT "Indonesia" vs acuan "indonesia") → pencocokan tanpa peka huruf (`harapan_di_top10`).

### 7.4 `lab-icl` — Belajar dari Contoh di Prompt (2D, aset nyata)

- **Tujuan / yang harus disadari:** model "belajar" tugas baru dari contoh di prompt **tanpa satu bobot pun berubah**; tetapi ICL tidak menciptakan pengetahuan yang tidak ada.
- **Data (aset `icl-kurva`, kunci `icl_kurva`):** dua base model lokal: `HuggingFaceTB/SmolLM2-135M` (Apache-2.0, 134.515.008 parameter, 269 MB) dan `openai-community/gpt2` (MIT, 124.439.808). Empat tugas × 40 item buatan sendiri: `ibu-kota` (negara → ibu kota), `antonim` (beberapa jawaban sah, dipisah `|`), `kata-kedua` (dua kata acak → kata kedua; aturan murni), `en-ke-id` (kata Inggris → Indonesia).
- **Kondisi pengukuran (wajib tampil di UI):** format baris `X => Y` tanpa deskripsi tugas; k ∈ {0, 1, 2, 4, 8}; untuk k > 0, 2 sampel contoh acak per item (mulberry32 + Fisher–Yates dari 39 item lain), jadi n = 80 prompt per titik (k = 0: n = 40); skor = benar bila argmax di setiap token jawaban acuan sama (teacher forcing, setara greedy menghasilkan jawaban sebagai awalan); interval kepercayaan = bootstrap persentil 95 % atas item (2.000 resample); CPU float32, transformers 5.27.1, 24 Des 2026.
- **Hasil (akurasi [CI 95 %]):**

| Tugas | Model | k = 0 | k = 1 | k = 2 | k = 4 | k = 8 |
|---|---|---|---|---|---|---|
| kata-kedua | SmolLM2-135M | 0,000 | 0,812 [0,71; 0,90] | 0,975 [0,94; 1,00] | 0,988 [0,96; 1,00] | 1,000 |
| kata-kedua | GPT-2 | 0,025 [0,00; 0,07] | 0,800 [0,69; 0,90] | 0,950 [0,90; 0,99] | 1,000 | 0,988 [0,96; 1,00] |
| ibu-kota | SmolLM2-135M | 0,000 | 0,812 [0,70; 0,90] | 0,812 [0,70; 0,90] | 0,875 [0,78; 0,96] | 0,825 [0,70; 0,93] |
| ibu-kota | GPT-2 | 0,000 | 0,650 [0,51; 0,78] | 0,637 [0,50; 0,76] | 0,713 [0,57; 0,84] | 0,650 [0,51; 0,78] |
| antonim | SmolLM2-135M | 0,000 | 0,025 [0,00; 0,06] | 0,650 [0,54; 0,76] | 0,963 [0,91; 1,00] | 0,988 [0,96; 1,00] |
| antonim | GPT-2 | 0,000 | 0,000 | 0,062 [0,01; 0,12] | 0,050 [0,00; 0,11] | 0,100 [0,03; 0,19] |
| en-ke-id | SmolLM2-135M | 0,000 | 0,000 | 0,000 | 0,000 | 0,000 |
| en-ke-id | GPT-2 | 0,000 | 0,000 | 0,000 | 0,000 | 0,000 |

  Log-prob rata-rata jawaban acuan juga disimpan (`logprob_jawaban`): untuk `en-ke-id` SmolLM2 naik dari −17,60 (k = 0) ke −7,14 (k = 8) walau akurasi tetap 0, jadi model menangkap format dan "rasa" bahasa (keluaran " kat", " teng") tanpa tahu kata yang benar.
- **Cara membaca (untuk prosa):** (1) k = 0 hampir selalu 0: tanpa contoh, model tidak tahu arti `=>` (keluaran nyata SmolLM2 untuk "France =>": " $this->get('id"). (2) Satu contoh cukup untuk tugas yang pengetahuannya sudah ada (ibu kota) dan aturan sederhana (kata kedua): ICL terutama mengajari **format**. (3) GPT-2 gagal di antonim karena cenderung menyalin kata input ("hot => hot"), perilaku salin yang khas induction head (M41) yang diterapkan berlebihan (tafsiran kursus, tidak diukur dengan analisis head); model yang sedikit lebih baru dan dilatih lebih lama (SmolLM2, 2024) mencapai 0,96 pada k = 4. (4) `en-ke-id` tetap 0: contoh di prompt tidak menambah kosakata yang tidak dipelajari saat pretraining.
- **Kontrol:** tugas; model (atau keduanya ditumpuk); k (slider diskret); toggle "tampilkan CI"; panel "prompt contoh" yang menampilkan prompt nyata untuk item 0–2 dan keluaran greedy 6 token (`contoh`).
- **Visual:** grafik garis akurasi vs k (sumbu x kategorikal 0, 1, 2, 4, 8) dengan pita CI; kartu prompt ber-highlight (contoh = abu, soal = biru, keluaran model = hijau/merah).
- **Vektor uji:** (1) SmolLM2 `kata-kedua` k = 0 → 0,000; k = 1 → 0,8125, CI [0,7125; 0,9]; (2) GPT-2 `antonim` k = 8 → 0,100, CI [0,025; 0,1878] (nilai sidecar; batas persentil hasil interpolasi); (3) SmolLM2 `ibu-kota` k = 1, contoh item 0 → prompt "Iran => Tehran\nFrance =>", keluaran " Paris\nGermany => Berlin\n"; (4) GPT-2 `ibu-kota` k = 1, item 0 → keluaran " France\n\nGermany => Germany" (salah: menyalin); (5) semua `en-ke-id` → 0,000.
- **Kasus tepi:** CI [1,00; 1,00] saat semua benar (tampilkan "n = 80, semua benar"); jawaban ganda (`antonim` "old" → young|new) dihitung benar bila salah satunya.
- **Batas yang wajib ditulis:** model kecil dan tugas buatan sendiri; bukan benchmark; hasil bisa bergeser dengan format prompt lain. Dua proses SmolLM2 berjalan ±9 menit di mesin pembuat karena berbagi CPU (melewati batas ±3 menit per proses; dicatat di §15).

### 7.5 `lab-pohon-keluarga-3d` — Pohon Keluarga Model (3D)

- **Tujuan / yang harus disadari:** hampir semua model generatif yang dipakai sekarang turun dari satu cabang (decoder); encoder hidup di ceruk embedding/klasifikasi; encoder–decoder bertahan lewat adaptasi.
- **Data:** `pohon_keluarga` (68 simpul, 72 garis; tiap simpul: id, nama, tahun, bulan, org, jenis, akses, status, sumber, verifikasi, catatan). Simpul dengan jenis "tidak dipublikasikan" (model tertutup) diberi bentuk berbeda.
- **Algoritma tata letak:** sumbu Y = waktu (tahun + (bulan−1)/12; bulan kosong → pertengahan tahun); sumbu X = cabang (encoder −1, pra-transformer −2, encoder–decoder 0, decoder +1, "tidak dipublikasikan" +1,6); sumbu Z = akses (terbuka 0, tertutup +1, riset −0,5) ditambah sebaran kecil per organisasi agar tidak tumpang tindih (hash nama org → offset ±0,3). Garis: kurva Bezier dari induk ke anak; tiap objek garis berbentuk `{dari, ke, jenis}` dengan `jenis` ∈ {`penerus`, `bobot`, `desain`} (maknanya di `legenda.jenis_garis`; tidak ada field `jenis_garis` di objek garis); gaya: penerus = tebal, bobot = putus-putus, desain = tipis.
- **Kontrol:** filter cabang; filter akses; toggle "hanya yang aktif"; slider tahun (2017–2026) yang memotong pohon; klik simpul → kartu (nama, tahun, org, jenis, akses, status, catatan, tautan sumber, label verifikasi); tombol kamera "dari samping" (garis waktu) dan "dari atas" (sebaran cabang).
- **Visual:** bola berwarna per jenis (encoder biru, decoder jingga, encoder–decoder hijau, pra-transformer abu, tidak dipublikasikan ungu); terbuka = bola penuh, tertutup = bola kaca/transparan; status "berhenti" = tanda × kecil dan garis keluar berakhir; label tahun pada sumbu Y; legenda tetap di layar.
- **Vektor uji (dihitung Python dari sidecar):** (1) jumlah simpul per jenis: decoder 33, encoder 17, encoder–decoder 9, tidak dipublikasikan 7, pra-transformer 2 (total 68); per akses: terbuka 55, tertutup 12, riset 1; per status: aktif 26, sejarah 22, dipakai 13, berhenti 4, tidak dicek 3; (2) `t5gemma2025` punya dua induk (`ul2_2022` desain, `gemma2024` bobot); (3) `llama4_2025` status "berhenti", tidak punya anak; (4) filter "hanya aktif" + cabang encoder → tepat 6 simpul: `modernbert2024`, `ettin2025`, `mmbert2025`, `lfm25enc2026`, `ultrabert2026`, `nandibert2026`; (5) slider tahun = 2019 → 12 simpul: Transformer, ULMFiT, ELMo, GPT-1, BERT, GPT-2, RoBERTa, ALBERT, DistilBERT, T5, BART, XLM-R.
- **Kasus tepi:** simpul tanpa bulan; simpul dengan beberapa induk; teks label panjang (potong + tooltip); performa: ≤ 70 simpul, aman untuk `V3.graph`.

## 8. Spesifikasi gambar, diagram & storyboard video

Semua digambar ulang sebagai SVG; tidak menyalin gambar paper.

- **G1 — Pretraining lalu adaptasi vs satu model per tugas.** Kiri ("sebelum 2018"): tiga kotak model terpisah (Sentimen, NER, QA), masing-masing dengan tumpukan data berlabel kecil sendiri. Kanan ("2018–"): satu tumpukan besar "teks tanpa label (miliaran token)" → satu kotak "model pretrained θ*" → tiga panah ke "fine-tuning (bobot berubah)" dan satu panah putus-putus ke "prompting (bobot tetap)". Angka: ULMFiT "100 contoh berlabel ≈ 100× data dari nol"; BERT "kepala baru 1.538 parameter vs 110 juta". Diadaptasi dari gagasan Howard & Ruder 2018 dan Devlin dkk. 2018 (Gambar 1 BERT).
- **G2 — Tiga objektif pada kalimat yang sama.** Satu kalimat "Thank you for inviting me to your party last week ." di atas; tiga baris: (a) causal: 11 panah target, satu per token; (b) MLM: token "party" → `[MASK]`, "last" → kata acak, "week" tetap (contoh ilustratif 80/10/10), loss hanya di tiga posisi; (c) T5: input "Thank you `<X>` me to your party `<Y>` week ." → target "`<X>` for inviting `<Y>` last `<Z>`" (diadaptasi dari Raffel dkk. 2020, Tabel 3); (d) catatan kecil BART: "… dokumen utuh direkonstruksi". Penghitung di kanan: 11 / ±1,65 / 3 token asli.
- **G3 — Tiga arsitektur dan mask masing-masing.** Tiga kolom: tumpukan blok (sama persis bentuknya) + matriks 6 × 6 di bawahnya (penuh / segitiga / penuh + segitiga + cross). Label angka 36 / 21 / 93 tautan. Kolom tengah menulis "BERT-base dan GPT-2 small: 12 blok, masing-masing 7.087.872 parameter". Diadaptasi dari Raffel dkk. 2020 Gambar 3 (ide tata letak), digambar ulang.
- **G4 — GPT-1 → GPT-3: skala dan kemampuan.** Sumbu x log parameter (117M → 1,5B → 175B), tiga titik dengan label konteks (512 / 1.024 / 2.048) dan data (BooksCorpus / WebText 40 GB / 300B token). Panel kanan: batang LAMBADA GPT-3 zero/one/few = 76,2 / 72,5 / 86,4 dan TriviaQA 64,3 / 68,0 / 71,2, dengan catatan "one-shot < zero-shot di LAMBADA". Sumber: paper GPT-1, GPT-2 (Tabel 2, 3), GPT-3 (Tabel 2.1, 3.2).
- **G5 — Di mana encoder masih dipakai pada 2026.** Diagram pipa aplikasi: kueri → encoder embedding (bi-encoder) → vector search → reranker (cross-encoder) → LLM decoder → jawaban; cabang samping "klasifikasi/moderasi/NER/PII" dengan encoder kecil. Angka di samping: unduhan 30 hari (API HF, 24 Des 2026) all-MiniLM-L6-v2 139,1 juta; ms-marco-MiniLM-L6-v2 47,3 juta; bert-base-uncased 27,7 juta vs gpt2 27,6 juta. Catatan "indikator kasar". Tautan ke M28/M29.
- **G6 — Pohon keluarga ringkas.** Versi statis 2D dari `pohon_keluarga` dengan ±25 simpul utama: Transformer 2017 → tiga cabang; decoder bercabang ke garis terbuka (LLaMA → …, Qwen, DeepSeek, Gemma, gpt-oss) dan tertutup (GPT-3 → GPT-4 → GPT-6.3; PaLM ✕ → Gemini; Claude); encoder (BERT → RoBERTa/DeBERTa → ModernBERT → mmBERT/Ettin); encoder–decoder (T5/BART → Flan-T5/UL2 → T5Gemma 2). Tanda ✕ untuk OPT, BLOOM, PaLM, Llama (org resmi). Warna sama dengan lab 3D.

**Storyboard video.** Spesifikasi modul tidak memuat kandidat video buatan sendiri (`videos: []`), jadi tidak ada storyboard. Video luar yang terverifikasi ada di §12.

## 9. Kesalahan umum, miskonsepsi & tips debugging

### 9.1 Miskonsepsi wajib

1. **"BERT dan GPT adalah arsitektur yang berbeda total."** Blok Transformer-nya sama; 12 blok BERT-base dan 12 blok GPT-2 small sama-sama 85.054.464 parameter. Perbedaannya mask (penuh vs kausal), objektif (MLM vs CLM), letak LayerNorm, vocab. transformers bahkan bisa memakai bobot BERT sebagai decoder kausal (`BertLMHeadModel`).
2. **"Encoder sudah mati."** Unduhan 30 hari bert-base-uncased (27,7 juta) setara gpt2 (27,6 juta); encoder embedding dan reranker terpopuler berada di puluhan sampai ratusan juta unduhan; encoder baru terus dirilis (ModernBERT 2024, Ettin dan mmBERT 2025, UltraBERT dan NandiBERT 2026). Ettin menunjukkan encoder lebih baik untuk klasifikasi/retrieval pada resep identik.
3. **"In-context learning mengubah bobot model."** Tidak ada gradien; yang berubah hanya aktivasi dan KV cache. Bukti di lab: akurasi naik dari 0 ke ±1 dengan bobot yang sama persis; hapus contoh, kemampuan hilang.
4. **"Decoder-only menang karena arsitekturnya lebih pintar."** Studi T5 justru menemukan encoder–decoder + denoising terbaik pada setelannya; Wang dkk. 2022 menemukan pemenangnya bergantung cara pakai. Yang menang adalah paket: objektif yang memakai setiap token, skala, antarmuka teks tunggal, ICL, dan kesederhanaan serving.

### 9.2 Miskonsepsi tambahan
- "MLM melatih 15 % token, jadi 85 % compute terbuang." Setengah benar: forward/backward tetap atas semua token dan representasinya ikut belajar lewat attention, tetapi sinyal loss memang hanya 15 % (motivasi ELECTRA).
- "Few-shot = fine-tuning dengan sedikit data." Few-shot di GPT-3 berarti contoh di prompt, "no weight updates are allowed".
- "Label demonstrasi harus benar." Min dkk. 2022: label acak hampir tidak menurunkan skor klasifikasi; format dan ruang label lebih penting (tetapi model besar bisa memakai label terbalik, Wei dkk. 2023).
- "T5 memprediksi seluruh kalimat." Hanya span yang dikorupsi + sentinel; BART-lah yang merekonstruksi dokumen utuh.
- "GPT-3 adalah ChatGPT." GPT-3 adalah base model; asisten membutuhkan instruction tuning dan RLHF (M22, M24).

### 9.3 Tips debugging untuk builder dan pembaca
- Label MLM harus −100 di posisi tidak terpilih; lupa ini membuat loss turun palsu (model menyalin input).
- `tok.mask_token` berbeda per model (`[MASK]` vs `<mask>`); jangan menulis literal.
- BERT uncased menurunkan huruf; mmBERT cased: bandingkan tanpa peka huruf.
- `pipeline("summarization")`, `"translation"`, `"text2text-generation"`, `"question-answering"` → `KeyError` di transformers v5; pakai kelas `AutoModelForSeq2SeqLM` langsung atau `text-generation` dengan model chat.
- Muat checkpoint pretraining sebagai `ForMaskedLM` → LOAD REPORT "UNEXPECTED" untuk pooler/NSP: aman.
- Skor ICL dengan teacher forcing: tokenisasi prompt dan " jawaban" terpisah lalu digabung; spasi di depan jawaban penting untuk BPE byte-level.
- Hindari logits penuh (B × T × V) di CPU; hitung `lm_head` hanya di posisi yang dibutuhkan. Akses tubuh model lewat `model.base_model`.
- Halaman `file://`: aset JSON harus dikemas sebagai skrip yang mengisi `VAI.assets['fillmask-contoh']` dan `VAI.assets['icl-kurva']` (FOUNDATION-SPEC §5); ukuran fillmask ±75 KB dan ICL ±28 KB (jauh di bawah 1,5 MB).

## 10. Bank soal kuis

> Catatan verifikator: indeks jawaban benar menumpuk di 1 (10 dari 12 soal). Builder sebaiknya mengacak urutan opsi saat membangun kuis dan menyesuaikan indeksnya; isi soal dan penjelasan sudah dicek.

1. **(hitung)** Dengan aturan kode asli BERT (`round(T × 0,15)`, tanpa batas `max_predictions_per_seq`), berapa target MLM untuk sekuens 512 token?
   - A. 512 · B. 77 · C. 51 · D. 26
   - Jawaban: **1** (B). 512 × 0,15 = 76,8 → dibulatkan 77. Causal LM akan mendapat 512 target dari sekuens yang sama.
2. **(hitung)** Berapa sel bernilai 1 pada matriks visibilitas decoder (causal) untuk T = 8?
   - A. 64 · B. 36 · C. 28 · D. 8
   - Jawaban: **1** (B). Segitiga bawah termasuk diagonal: T(T+1)/2 = 8 × 9 / 2 = 36.
3. **(hitung)** Span corruption T5 (densitas 0,15, rata-rata span 3) pada teks mentah 568 token. Berapa panjang target decoder (termasuk sentinel dan EOS)?
   - A. 85 · B. 113 · C. 114 · D. 512
   - Jawaban: **2** (C). Noise = round(85,2) = 85, span = round(85/3) = 28, target = 85 + 28 + 1 = 114 (inputnya 568 − 85 + 28 + 1 = 512).
4. **(hitung)** Di satu-satunya posisi ter-mask, model memberi probabilitas 0,5 pada token yang benar. Berapa loss MLM untuk sekuens itu (nat)?
   - A. 0,5 · B. 0,693 · C. 1,0 · D. 0,301
   - Jawaban: **1** (B). Loss hanya dihitung di posisi ter-mask: −ln 0,5 = 0,693. Posisi lain berlabel −100 dan diabaikan.
5. **(hitung)** Dari semua token input, berapa persen yang (dalam harapan) benar-benar diganti `[MASK]` oleh aturan BERT?
   - A. 15 % · B. 12 % · C. 1,5 % · D. 80 %
   - Jawaban: **1** (B). 15 % dipilih, 80 % darinya menjadi `[MASK]`: 0,15 × 0,8 = 12 %; 1,5 % diganti acak dan 1,5 % dibiarkan.
6. **(hitung)** Encoder–decoder dengan kalimat sumber 10 token dan target 4 token. Berapa tautan cross-attention?
   - A. 14 · B. 40 · C. 100 · D. 10
   - Jawaban: **1** (B). Setiap posisi decoder melihat semua posisi encoder: 4 × 10 = 40 (matriks persegi panjang, tanpa mask kausal).
7. Pernyataan mana yang paling tepat tentang BERT-base dan GPT-2 small?
   - A. Blok GPT-2 jauh lebih besar karena decoder butuh cross-attention · B. Jumlah parameter 12 bloknya sama; perbedaan utama ada pada mask dan objektif · C. BERT tidak memakai self-attention · D. GPT-2 memakai MLM dengan mask segitiga
   - Jawaban: **1** (B). Keduanya 85.054.464 parameter di 12 blok; BERT memakai mask penuh + MLM, GPT-2 mask kausal + CLM. Decoder-only tidak punya cross-attention.
8. Saat model menjawab benar setelah diberi 4 contoh di prompt, apa yang berubah di dalam model?
   - A. Bobot attention diperbarui satu langkah gradien · B. Embedding token baru ditambahkan · C. Hanya aktivasi dan KV cache; bobot tetap · D. Learning rate internal naik
   - Jawaban: **2** (C). In-context learning terjadi di forward pass; GPT-3 menegaskan "no weight updates are allowed". Hapus contohnya, kemampuan itu hilang.
9. Mengapa ELECTRA lebih hemat sampel daripada MLM?
   - A. Memakai vocab lebih kecil · B. Loss-nya didefinisikan atas semua token input, bukan hanya 15 % yang di-mask · C. Tidak memakai Transformer · D. Melatih decoder kausal
   - Jawaban: **1** (B). Discriminator menebak "asli atau diganti" untuk setiap token; paper menyebut tugas ini lebih efisien karena "defined over all input tokens".
10. GPT-3 175B: LAMBADA zero-shot 76,2 %, one-shot 72,5 %, few-shot 86,4 %. Kesimpulan yang paling sah?
   - A. Contoh di prompt selalu membantu · B. Satu contoh bisa menurunkan skor; format dan jumlah contoh sama-sama berpengaruh · C. One-shot berarti fine-tuning satu langkah · D. Few-shot memakai data latih LAMBADA untuk fine-tuning
   - Jawaban: **1** (B). Satu contoh menurunkan skor, beberapa contoh menaikkannya jauh; semuanya tanpa pembaruan bobot.
11. Apa temuan studi arsitektur T5 (Tabel 2) pada setelannya (fine-tuning per tugas, compute setara)?
   - A. Decoder-only causal LM terbaik di semua tugas · B. Encoder–decoder dengan objektif denoising terbaik di semua tugas · C. Objektif LM selalu mengalahkan denoising · D. Arsitektur tidak berpengaruh
   - Jawaban: **1** (B). "For all tasks, the encoder-decoder architecture with the denoising objective performed best." Decoder-only menang di dunia nyata karena cara pakainya berubah ke pretrain-lalu-prompt dan skala, bukan karena hasil ini keliru.
12. Di `lab-icl`, GPT-2 hampir selalu gagal di tugas antonim (≤ 10 %), sering menjawab "hot => hot". Penjelasan paling masuk akal?
   - A. GPT-2 tidak punya causal mask · B. Kecenderungan menyalin pola dari konteks (perilaku khas induction head) mengalahkan pengetahuan antonim yang lemah · C. Tokenizer GPT-2 tidak mengenal kata "cold" · D. Bobot GPT-2 berubah selama prompt
   - Jawaban: **1** (B). GPT-2 menyalin token input; SmolLM2 (2024) mencapai 0,96 pada k = 4. Mekanisme salin dibahas di M41.

## 11. Latihan & rancangan kode pendamping

### Latihan
1. **Hitung tangan lalu cocokkan di lab.** Untuk kalimat 20 token: (a) jumlah target CLM, MLM (aturan BERT), dan T5 (target total); (b) jumlah tautan attention untuk encoder, decoder, dan encoder–decoder dengan sumber 20 dan target 8. Kunci: 20; 3; noise 3, span 1, target 5; 400; 210; 400 + 36 + 160 = 596.
2. **Pasangan minimal sendiri.** Tulis dua kalimat Indonesia dengan konteks kiri identik dan jawaban berbeda, jalankan `code/fillmask_cpu.py --kalimat "…"` dengan mmBERT-small, lalu jelaskan mengapa GPT-2 tidak bisa membedakannya.
3. **Uji kepekaan urutan ICL.** Jalankan `code/icl_cpu.py` untuk satu tugas dengan seed contoh berbeda dan urutan dibalik; laporkan rentang akurasi (bandingkan dengan temuan Lu dkk. 2021).

### Rancangan berkas `modules/m14-pretraining-keluarga/code/`
| Berkas | Tujuan | Antarmuka | Tingkat verifikasi | Keluaran yang diharapkan |
|---|---|---|---|---|
| `tiga_objektif.py` | membuat contoh training tiga objektif dan menghitung target | `tokenize(text)`, `causal(tokens)`, `mlm_bert(tokens, seed, p=0.15, max_pred=20, vocab=VOCAB)`, `span_t5(tokens, seed, density=0.15, mean_span=3.0)`, `counts(T)`; CLI `python tiga_objektif.py "kalimat" --seed 42` | `[dijalankan]` (tanpa torch; memakai `project/llm_mini/rng.py`) | vektor uji §7.2 persis; tabel §2.5 |
| `fillmask_cpu.py` | inferensi fill-mask 40 kalimat → JSON aset `fillmask-contoh` | `--model` (default `google-bert/bert-base-uncased`, `jhu-clsp/mmBERT-small`), `--kalimat` opsional, `--keluar`; `torch.set_num_threads(4)`, `inference_mode` | `[dijalankan]` (±41 detik per model termasuk unduh; 440 MB + 564 MB; GPT-2 dari cache) | nilai §7.3 (mis. hospital 0,777) |
| `icl_cpu.py` | kurva akurasi vs k → JSON aset `icl-kurva` | argumen: repo model, daftar tugas; konstanta `KS=[0,1,2,4,8]`, `SEEDS=2`; skor teacher forcing; bootstrap 2.000 | `[dijalankan]` (GPT-2 ±110 detik per dua tugas; SmolLM2 ±9 menit per dua tugas saat CPU dipakai bersama) | tabel §7.4 |

Catatan builder: `icl_cpu.py` sebaiknya dijalankan satu model dan dua tugas per proses agar mendekati batas ±3 menit; pakai `HF_HUB_OFFLINE=1` setelah bobot terunduh; jangan memanggil `huggingface_hub.model_info` di skrip inferensi (bisa menggantung bila jaringan putus); catat commit dari API saat unduh. Modul ini tidak memiliki berkas `project/` (spesifikasi `project: []`).

## 12. Video YouTube terverifikasi

Semua lolos `node tools/yt-verify.mjs` pada 24 Des 2026 (`ok: true`, playable).

| ID | Judul persis | Kanal | Durasi | Tanggal | Bahasa | Bagian | Alasan cocok | Bukti |
|---|---|---|---|---|---|---|---|---|
| `DGfCRXuNA2w` | Stanford CS224N NLP with Deep Learning \| 2023 \| Lecture 9 - Pretraining | Stanford Online | 1:18:46 | 2023-09-19 | Inggris | seluruh modul | kuliah tunggal yang meliput tepat outline modul ini | deskripsi: "Model pretraining three ways 1. Decoders 2. Encoders 3. Encoder-Decoders … Very large models and in-context learning"; **tidak bisa di-embed** (`embeddable: false`) → tautan keluar |
| `90mGPxR2GgY` | BERT explained: Training, Inference,  BERT vs GPT/LLamA, Fine tuning, [CLS] token | Umar Jamil | 54:51 | 2023-10-25 | Inggris | `s-bert`, `s-tiga-objektif` | MLM, konteks kiri dan kanan, BERT vs GPT, fine-tuning | chapter "32:08 BERT vs GPT/LLaMA", "34:25 Left context and right context", "37:05 Masked Language Model" |
| `SY5PvZrJhLE` | GPT-3: Language Models are Few-Shot Learners (Paper Explained) | Yannic Kilcher | 1:04:30 | 2020-05-29 | Inggris | `s-gpt`, `s-icl` | membedah paper GPT-3 termasuk in-context learning | chapter "10:15 In-Context Learning", "3:20 Model Size", "1:01:10 Training Set Contamination" |
| `eKqWC577WlI` | Colin Raffel: Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer | Ai2 | 1:04:19 | 2020-01-20 | Inggris | `s-t5`, `s-transfer` | penulis pertama T5 menjelaskan studinya | deskripsi: "I will discuss our recent paper where we explored the landscape of transfer learning" |
| `GDN649X_acE` | Encoder-Only Transformers (like BERT) for RAG, Clearly Explained!!! | StatQuest with Josh Starmer | 18:51 | 2024-11-17 | Inggris | `s-decoder-menang` (encoder masih dipakai) | pengantar ramah pemula tentang encoder dan pemakaiannya untuk embedding/RAG | chapter "15:17 Applications of Encoder-Only Transformers", "16:19 RAG" |
| `l8pRSuU81PU` | Let's reproduce GPT-2 (124M) | Andrej Karpathy | 4:01:26 | 2024-06-09 | Inggris | `s-gpt` (lanjutan M13) | membangun dan melatih GPT-2 124M; konteks praktis pretraining causal LM | chapter "00:03:39 exploring the GPT-2 (124M) OpenAI checkpoint", "00:45:50 let's train" |

Kandidat yang juga lolos verifikasi tetapi tidak dipilih: `-9evrZnBorM` (Yannic Kilcher, "BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding", 40:13, 2019-01-30; tanpa chapter, tumpang tindih dengan `90mGPxR2GgY`).

## 13. Referensi

### Paper (judul, penulis pertama, dan tanggal v1 diverifikasi lewat arXiv 24 Des 2026) [dicek]
- Howard & Ruder (2018). Universal Language Model Fine-tuning for Text Classification. ACL. https://arxiv.org/abs/1801.06146 [dicek]
- Peters dkk. (2018). Deep contextualized word representations. NAACL. https://arxiv.org/abs/1802.05365 [dicek]
- Radford, Narasimhan, Salimans, Sutskever (2018). Improving Language Understanding by Generative Pre-Training. https://cdn.openai.com/research-covers/language-unsupervised/language_understanding_paper.pdf [dicek]
- Devlin dkk. (2018). BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding. NAACL 2019. https://arxiv.org/abs/1810.04805 [dicek]
- Radford dkk. (2019). Language Models are Unsupervised Multitask Learners. https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf [dicek]
- Liu dkk. (2019). RoBERTa: A Robustly Optimized BERT Pretraining Approach. https://arxiv.org/abs/1907.11692 [dicek]
- Raffel dkk. (2019/2020). Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer. JMLR. https://arxiv.org/abs/1910.10683 [dicek]
- Lewis dkk. (2019). BART: Denoising Sequence-to-Sequence Pre-training for Natural Language Generation, Translation, and Comprehension. ACL 2020. https://arxiv.org/abs/1910.13461 [dicek]
- Clark dkk. (2020). ELECTRA: Pre-training Text Encoders as Discriminators Rather Than Generators. ICLR. https://arxiv.org/abs/2003.10555 [dicek]
- Brown dkk. (2020). Language Models are Few-Shot Learners. NeurIPS. https://arxiv.org/abs/2005.14165 [dicek]
- Olsson dkk. (2022). In-context Learning and Induction Heads. https://arxiv.org/abs/2209.11895 [dicek]
- Wang dkk. (2022). What Language Model Architecture and Pretraining Objective Work Best for Zero-Shot Generalization? https://arxiv.org/abs/2204.05832 [dicek]
- von Oswald dkk. (2022). Transformers learn in-context by gradient descent. https://arxiv.org/abs/2212.07677 [dicek]
- Min dkk. (2022). Rethinking the Role of Demonstrations. https://arxiv.org/abs/2202.12837 [dicek]
- Wei dkk. (2023). Larger language models do in-context learning differently. https://arxiv.org/abs/2303.03846 [dicek]
- Shen dkk. (2023). Do pretrained Transformers Learn In-Context by Gradient Descent? https://arxiv.org/abs/2310.08540 [dicek]
- Singh dkk. (2023). The Transient Nature of Emergent In-Context Learning in Transformers. https://arxiv.org/abs/2311.08360 [dicek]
- Agarwal dkk. (2024). Many-Shot In-Context Learning. https://arxiv.org/abs/2404.11018 [dicek]
- Warner dkk. (2024). Smarter, Better, Faster, Longer: A Modern Bidirectional Encoder … (ModernBERT). https://arxiv.org/abs/2412.13663 [dicek]
- Weller dkk. (2025). Seq vs Seq: An Open Suite of Paired Encoders and Decoders (Ettin). https://arxiv.org/abs/2507.11412 [dicek]
- Marone dkk. (2025). mmBERT: A Modern Multilingual Encoder with Annealed Language Learning. https://arxiv.org/abs/2509.06888 [dicek]
- Zhang dkk. (2025). Encoder-Decoder Gemma: Improving the Quality-Efficiency Trade-Off via Adaptation (T5Gemma). https://arxiv.org/abs/2504.06225 [dicek]
- T5Gemma 2: Seeing, Reading, and Understanding Longer (2025). https://arxiv.org/abs/2512.14856 [dicek]
- Judul dan tanggal juga dicek (abstrak tidak dikutip untuk angka): ALBERT 1909.11942, DistilBERT 1910.01108, XLNet 1906.08237, XLM-R 1911.02116, IndoNLU 2009.05387, mBART 2001.08210, mT5 2010.11934, DeBERTa 2006.03654, DeBERTaV3 2111.09543, UL2 2205.05131, Flan-T5 2210.11416, NeoBERT 2502.19587, EuroBERT 2503.05500, Akyürek dkk. 2211.15661, Garg dkk. 2208.01066, Xie dkk. 2111.02080, Zhao dkk. 2102.09690, Lu dkk. 2104.08786, Chan dkk. 2205.05055, Deutch dkk. 2311.07772, Schaeffer dkk. 2304.15004, PaLM 2204.02311, OPT 2205.01068, Pythia 2304.01373, OLMo 2402.00838, Mistral 7B 2310.06825, LLaMA 2302.13971, Qwen 2309.16609, DeepSeek LLM 2401.02954, Gemma 2403.08295, LLaDA 2502.09992, GPT-4 2303.08774, Gemini 2312.11805. [dicek]

### Kode dan dokumentasi
- Kode asli BERT `create_pretraining_data.py` dan README: https://github.com/google-research/bert [dicek]
- T5 `random_spans_noise_mask`, `span_corruption`: https://github.com/google-research/text-to-text-transfer-transformer/blob/main/t5/data/preprocessors.py [dicek]
- transformers Auto classes: https://huggingface.co/docs/transformers/model_doc/auto ; data collator: https://huggingface.co/docs/transformers/main_classes/data_collator (signature diambil dari paket terpasang 5.27.1, bukan dari halaman) 
- Panduan migrasi v5 (dirujuk oleh pesan galat pipeline): https://github.com/huggingface/transformers/blob/main/MIGRATION_GUIDE_V5.md
- Model: https://huggingface.co/google-bert/bert-base-uncased [dicek], https://huggingface.co/jhu-clsp/mmBERT-small [dicek], https://huggingface.co/HuggingFaceTB/SmolLM2-135M [dicek], https://huggingface.co/openai-community/gpt2 [dicek], https://huggingface.co/answerdotai/ModernBERT-base [dicek], https://huggingface.co/dmis-lab/UltraBERT-150M [dicek], https://huggingface.co/FrontiersMind/NandiBERT-150M [dicek], https://huggingface.co/LiquidAI/LFM2.5-Encoder-350M [dicek], https://huggingface.co/google/t5gemma-2-270m-270m [dicek]
- Blog Google T5Gemma 2: https://blog.google/technology/developers/t5gemma-2/ (hanya hasil pencarian; tidak dibuka)

### Cara membaca paper terpenting
- **BERT (1810.04805).** Baca §3.1 (MLM, aturan 80/10/10 dan alasannya) dan §3 "Model Architecture" (110M/340M) dulu; Lampiran A.2 untuk resep pretraining (batch, langkah, data). Lewati tabel GLUE rinci pada putaran pertama. Bandingkan dengan `create_pretraining_data.py`: paper bilang "15% posisi", kode menghitung jumlah pasti.
- **GPT-3 (2005.14165).** Baca §1 (Gambar 1.1–1.3: definisi in-context learning, zero/one/few-shot), §2.1–2.2 (Tabel 2.1 ukuran, Tabel 2.2 campuran data), lalu satu tugas di §3 (LAMBADA). Perhatikan kondisi setiap angka (zero/one/few, dev/test) dan bagian kontaminasi data.
- **T5 (1910.10683).** Baca §2 (format teks-ke-teks, C4), §3.2 (Tabel 2: arsitektur × objektif), §3.3 (Tabel 3–7: objektif dan laju korupsi). Paper ini studi empiris, bukan metode baru: pelajarannya ada di perbandingannya, termasuk hasil yang tidak menguntungkan decoder-only.
- **Olsson dkk. (2209.11895).** Baca abstrak dan daftar enam argumen; pahami definisi ICL yang mereka pakai ("loss menurun pada indeks token yang lebih besar"), lalu bedakan bukti kausal (model kecil attention-only) dari korelasional (model besar). Rincian sirkuit: M41.

## 14. Glosarium modul

- **Transfer learning**: memakai pengetahuan dari pelatihan pada satu tugas/data besar (pretraining) untuk tugas lain dengan data lebih sedikit.
- **Fine-tuning**: melanjutkan training model pretrained pada data tugas sehingga bobotnya berubah; biasanya dengan kepala kecil baru.
- **Masked language modeling**: objektif menebak token yang ditutup dari konteks kiri dan kanan; BERT memilih 15 % posisi dengan aturan 80/10/10 dan menghitung loss hanya di posisi itu.
- **Causal language modeling**: objektif menebak token berikutnya dari token sebelumnya; setiap posisi menjadi target; memakai causal mask.
- **Span corruption**: objektif T5: ±15 % token dalam span (rata-rata 3) diganti sentinel unik; decoder menghasilkan sentinel + isi span.
- **BERT**: Bidirectional Encoder Representations from Transformers (Google, 2018); encoder Transformer dengan MLM + NSP; base 110M, large 340M.
- **T5**: Text-to-Text Transfer Transformer (Google, 2019); encoder–decoder yang merumuskan semua tugas sebagai teks masuk–teks keluar; dipretrain dengan span corruption di C4.
- **Base model**: model hasil pretraining saja (belum instruction tuning/RLHF); melanjutkan teks, tidak otomatis mengikuti instruksi (contoh: GPT-3, SmolLM2-135M).
- **Zero-shot**: mengerjakan tugas hanya dari deskripsi/instruksi tanpa contoh dan tanpa pembaruan bobot.
- **Few-shot**: mengerjakan tugas dengan beberapa contoh di prompt, tanpa pembaruan bobot (definisi GPT-3).
- **In-context learning**: kemampuan model menyesuaikan perilaku dengan pola contoh di konteks, terjadi di forward pass tanpa mengubah bobot.
- **Encoder modern**: encoder dua arah generasi 2024–2026 (ModernBERT, Ettin, mmBERT, dll.) yang memakai resep LLM: data triliunan token, RoPE, konteks panjang, attention efisien.
- **Keluarga model**: rangkaian model dari satu organisasi atau garis rancangan yang sama (mis. Qwen3 → Qwen3.5 → Qwen4), termasuk cabang turunan dari bobotnya.
- *Istilah tambahan (dipakai di modul ini):* **sentinel token** (penanda unik `<extra_id_i>` pengganti span di T5); **next sentence prediction** (objektif kedua BERT: apakah kalimat B lanjutan A); **replaced token detection** (objektif ELECTRA: deteksi token yang diganti, atas semua posisi); **prefix LM** (decoder dengan bagian awal saling melihat penuh); **text infilling** (noise BART: span berpanjang Poisson λ = 3 diganti satu `[MASK]`).

**Istilah tambahan (usul builder M14; definisi dari §2 catatan ini, dicatat orchestrator 25 Des 2026).**
- **Sentinel token**: Token penanda unik (`<extra_id_0>`, `<extra_id_1>`, …) yang menggantikan satu span noise di input encoder T5. Decoder menulis sentinel yang sama diikuti isi span-nya, jadi satu span sepanjang apa pun cukup ditandai satu token.
- **Next sentence prediction**: Objektif kedua BERT: menebak apakah kalimat B benar-benar lanjutan kalimat A atau kalimat acak (pasangan asli vs acak, 50/50 di kode asli).
- **Replaced token detection**: Objektif ELECTRA: generator kecil mengganti sebagian token dengan tebakan yang masuk akal, lalu discriminator menebak untuk setiap token apakah token itu diganti. Karena tugasnya didefinisikan atas semua posisi, bukan hanya ±15% yang ditutup, sinyal belajarnya lebih padat daripada masked LM.
- **Prefix LM**: Satu tumpukan decoder yang membiarkan P token awal (prefix) saling melihat penuh, sedangkan sisanya tetap causal. Untuk T = 6 dan P = 3, tautan yang terlihat \(P^2 + (T(T+1) - P(P+1))/2\) = 9 + 15 = 24. Dipakai sebagai pembanding di studi T5 dan di UL2.
- **Text infilling**: Fungsi noise BART: span dengan panjang yang diambil dari distribusi Poisson (λ = 3) masing-masing diganti satu token `[MASK]` (span panjang 0 berarti menyisipkan `[MASK]`), sampai ±30% token tertutup. Decoder merekonstruksi dokumen utuh, jadi model harus menebak isi sekaligus panjang span yang hilang.

## 15. Catatan ketidakpastian & koreksi

### 15.1 Belum terverifikasi atau hanya sebagian
- Jumlah parameter total GPT-1 tidak tertulis di paper; "117M" yang beredar sama dengan angka GPT-2 small yang sudah diakui keliru (FACTS §3). Halaman menulis "±117M (tidak dicantumkan paper)".
- (Terselesaikan saat verifikasi) Selisih 256 parameter T5-small (60.506.624 vs `safetensors.total` HF 60.506.880): header `model.safetensors` memuat `decoder.block.0.layer.1.EncDecAttention.relative_attention_bias.weight` yang diabaikan saat dimuat; lihat log verifikasi.
- Wang dkk. 2022: hanya abstrak yang dicek. Abstrak menyebut pemenang setelah multitask finetuning sebagai kelompok "non-causal visibility on their input" + MLM; mana yang paling atas di antara encoder–decoder dan non-causal decoder belum dicek di isi paper.
- Tanggal pensiun GPT-3 asli di API dan tanggal rilis pertama Claude tidak dicek; pohon keluarga hanya menulis tahun 2023 untuk Claude dan status "sejarah" untuk GPT-3.
- Daftar encoder 2026 berasal dari API HF (urut likes, pipeline fill-mask) dan pencarian web; mungkin ada rilis lain yang terlewat. Paper ModernBERT per bahasa (2606.22722, 2606.28999, 2609.01379, 2512.23065): judul dan tanggal v1 kini dicek di arxiv.org/abs oleh verifikator; isinya belum dibaca, jadi jangan mengutip angka dari paper itu.
- Simpul berstatus "tidak dicek" (OLMo, NeoBERT, EuroBERT): status 2026 belum diverifikasi.
- Unduhan 30 hari HF adalah indikator kasar (termasuk CI, cache, mirror); jangan dibaca sebagai jumlah pengguna.
- Commit model yang dipakai lab ICL tidak terekam saat inferensi (mode offline); commit dari API pada hari yang sama: SmolLM2-135M `93efa2f`, GPT-2 `607a30d` (singkat).

### 15.2 Penyimpangan dari aturan riset
- Dua proses `icl_cpu.py` SmolLM2 berjalan ±528 dan ±554 detik (melewati batas ±3 menit) karena CPU dipakai bersama agent lain; percobaan pertama (semua tugas, 4 seed, logits penuh) dihentikan dan dirampingkan (2 seed, `lm_head` hanya di posisi jawaban, satu model dan dua tugas per proses). Tidak ada training; hanya inferensi.
- API arXiv (export) menolak permintaan (HTTP 429); judul, tanggal, dan abstrak diambil dari halaman `arxiv.org/abs`.

### 15.3 Koreksi dan catatan untuk spesifikasi M14
- **Model `lab-isi-kata`.** Spesifikasi meminta model dari daftar pramuka S3 §8.4/S4 §3a. Dipakai `google-bert/bert-base-uncased` (ada di S3 §8.4) untuk Inggris, tetapi untuk Indonesia dipilih `jhu-clsp/mmBERT-small` (MIT, 2025, di luar daftar pramuka) karena `indobenchmark/indobert-base-p1` hanya punya `pytorch_model.bin` (pickle) dengan `pipeline_tag` feature-extraction (kepala MLM tidak pasti) dan `distilbert-base-multilingual-cased` lebih tua; mmBERT sekaligus menjadi contoh "encoder modern". Alternatif berlisensi Apache-2.0 yang mencantumkan `id`: `FrontiersMind/NandiBERT-150M` (2026-11-18, belum diuji).
- **"Masked LM ≈ 0,15 T"** benar dalam harapan; kode asli BERT memilih jumlah pasti `round(0,15 T)` (dibatasi `max_predictions_per_seq`), sedangkan `DataCollatorForLanguageModeling` memakai Bernoulli per token (jumlah acak). Lab mengikuti kode asli.
- **"Span corruption bergantung pada rasio korupsi"**: rumus persisnya \(n_{\text{noise}}+n_{\text{span}}+1\) (§2.4); tambahkan catatan bahwa tanpa `random_roll` kalimat pendek selalu tertutup di akhir.
- **Petunjuk S3 §1.3** dikonfirmasi dan dilengkapi: selain `summarization`, `translation`, `text2text-generation`, `question-answering`, task `conversational` juga tidak ada; pesan galat resmi menyarankan `text-generation` dengan model chat.
- **Deliverable 5** menyebut S1 §1–§2 sebagai titik awal; dipakai R01 §6 (final dan terverifikasi) sebagai sumber lanskap 2025–2026, ditambah pengecekan arXiv/HF sendiri.
- Spesifikasi menyebut video kandidat S4 §5b; keduanya lolos verifikasi dan empat video lain ditambahkan (§12).

### 15.4 Catatan terhadap FACTS
- FACTS §2 (pipeline tanpa `summarization`, `translation`, `text2text-generation`, `question-answering`) konsisten; tambahkan `conversational` dan jumlah 25 task.
- FACTS §3 (GPT-2 "117M" keliru) konsisten; Tabel 2 GPT-2 dicek ulang: 117M/12/768, 345M/24/1024, 762M/36/1280, 1542M/48/1600.

### Log verifikasi (24 December 2026)

Verifikator independen. Lint awal `ok: true` (0 error). Cakupan terhadap spesifikasi lengkap: 5 lab dengan algoritma dan ≥ 5 vektor uji, G1–G6, 5 kartu fungsi, 13 istilah, 7 deliverable riset, 3 hitungan wajib, 4 miskonsepsi wajib. Skrip: `.work/scratch/verifikasi-M14/cek_lokal.py` (introspeksi + hitungan ulang) dan `cek_web.py` (PyPI, API HF, header safetensors, arxiv.org/abs). Tidak ada training.

| Klaim | Verdict | Sumber | Perubahan |
|---|---|---|---|
| torch 2.16.0+cpu, transformers 5.27.1; 5.0.0 terbit 2026-01-26; 5.27.1 = versi terbaru | benar | introspeksi; pypi.org/pypi/transformers/json | — |
| Signature `DataCollatorForLanguageModeling`, `pipeline`, `AutoModelFor*.from_pretrained`; `DataCollatorForWholeWordMask` tidak ada | benar | `inspect.signature` 5.27.1 | catatan artefak `inspect.signature` pada Auto class (§4.5) |
| 25 task pipeline; 4 task dihapus dengan KeyError "has been removed" | benar | `SUPPORTED_TASKS`, `check_task` | — |
| `conversational` juga KeyError "has been removed" (§0, fakta lintas modul) | salah: pesannya "Unknown task conversational …" | `check_task` 5.27.1 | §0 butir 12, §4.5, fakta lintas modul dikoreksi |
| Peta Auto 204 / 51 / 38; `gemma4`, `deepseek_v4`, `gpt_oss`, `modernbert-decoder`, `bert`→`BertLMHeadModel`, `eurobert`, `t5gemma2` | benar | `modeling_auto` 5.27.1 | — |
| BERT-base 7.087.872/blok, 12 blok 85.054.464; `BertForMaskedLM` 109.514.298; `BertForPreTraining` 110.106.428 = `safetensors.total` | benar | `from_config` meta device (dijalankan ulang); API HF | — |
| T5-small 60.506.624 vs 60.506.880; selisih = bias posisi relatif cross-attention tak terpakai | benar (sebelumnya dugaan) | header `model.safetensors` (kunci `decoder.block.0.layer.1.EncDecAttention.relative_attention_bias.weight`); `_keys_to_ignore_on_load_unexpected` | §3c dan §15.1 diperbarui |
| Loss MLM 0,6587 (ignore −100) vs 0,4390 (semua posisi) | benar | dijalankan ulang (CE 0,65865 / 0,43899) | logit posisi 1 dan 3 ditambahkan agar bisa direproduksi |
| `DataCollatorForLanguageModeling` seed 0: 3, 3, 5 label dari 18 token | benar | dijalankan ulang | — |
| Tabel §2.5, kasus tepi T = 30 (Python `round` 4 vs lab 5), simpangan baku 8,08, prefix LM 24 | benar | dihitung ulang di Python | — |
| Vektor uji `lab-tiga-objektif` 1, 2, 3, 6 (mulberry32) | benar | algoritma §4.1 dijalankan ulang dengan `project/llm_mini/rng.py` | — |
| Vektor uji `lab-pohon-keluarga-3d` (68/72, hitungan per jenis/akses/status, 6 encoder aktif, 12 simpul ≤ 2019, dua induk T5Gemma, Llama 4 berhenti) | benar | sidecar | — |
| Gaya garis "menurut `jenis_garis`" | salah: objek garis memakai field `jenis`; `jenis_garis` hanya kunci legenda | sidecar | §7.5 dikoreksi |
| Vektor uji `lab-icl` (2): CI GPT-2 antonim k = 8 = [0,025; 0,1875] | salah: sidecar 0,1878 | sidecar `icl_kurva` | §7.4 dikoreksi |
| GPT-3 LAMBADA 76,2 / 72,5 / 86,4; TriviaQA 64,3 / 68,0 / 71,2; SuperGLUE 71,8 vs BERT-Large 69,0 vs SOTA 89,0 | benar | ar5iv 2005.14165 (Tabel 3.2, §1, tabel SuperGLUE) | — |
| GPT-2 LAMBADA PPL 8,63 | benar | baris SOTA Tabel 3.2 GPT-3 (catatan kaki merujuk GPT-2) | — |
| BERT GLUE 80,5, MultiNLI 86,7, SQuAD v1.1 93,2, v2.0 83,1 | benar | arXiv 1810.04805 abstrak | — |
| ELECTRA "one GPU for 4 days", GPT 30× compute | benar | arXiv 2003.10555 abstrak | — |
| ULMFiT 18–24 %, 100 contoh ≈ 100× data | benar | arXiv 1801.06146 abstrak | — |
| Wang dkk. 2022: >5B parameter, >170B token, kutipan causal decoder | benar | arXiv 2204.05832 abstrak | — |
| Wang dkk. 2022: "encoder–decoder + MLM terbaik setelah multitask finetuning" | tidak presisi: abstrak menyebut "non-causal visibility on their input" + MLM | arXiv 2204.05832 abstrak | §2.10 butir 5 memakai kalimat abstrak; sisa ke §15.1 |
| Min 2022 (12 model, "barely hurts"); Agarwal 2024 ("overriding pretraining biases"); Shen 2023 (judul, LLaMa-7B) | benar | arxiv.org/abs | — |
| Ettin 2507.11412: 17M–1B, 2T token, ICLR'26, v2 12 Mar 2026, kutipan "excel at…", "subpar" | benar | arxiv.org/abs; HF MIT | — |
| mmBERT 2509.06888 (8 Sep 2025; 3T token; >1.800 bahasa; inverse mask ratio schedule); HF MIT, commit `abc32620d` | benar | arxiv.org/abs; API HF | — |
| ModernBERT 2412.13663 (18 Des 2024; 2T; 8192); HF dibuat 2024-12-11, Apache-2.0; base 149.655.232, large 395.881.664 | benar | arxiv.org/abs; API HF | — |
| T5Gemma 2504.06225 (8 Apr 2025), repo HF 2025-06-19; T5Gemma 2 2512.14856 (16 Des 2025; 270M-270M/1B-1B/4B-4B; Gemma 3; UL2), hanya checkpoint pretrain | benar | arxiv.org/abs; API HF (hanya 3 repo `t5gemma-2-*`, tanpa `-it`; lisensi gemma, gated) | — |
| LFM2.5-Encoder 230M/350M 2026-07-27, lisensi `other`, 15 bahasa | benar sebagai `createdAt` repo dasar; repo turunan PII-Detector dibuat 2026-06-12 | API HF | catatan ketidakpastian tanggal di §6 |
| UltraBERT 150M/380M 2026-10-10 (Apache-2.0; Inggris; 32K; klaim SOTA klasifikasi dan retrieval); NandiBERT-150M 2026-11-18 (Apache-2.0; `id`, `ms`) | benar | API HF + README | — |
| NeoBERT 2502.19587 (26 Feb 2025, MIT); EuroBERT 2503.05500 (7 Mar 2025, Apache-2.0) | benar | arxiv.org/abs; API HF | — |
| ModernBERT per bahasa (2606.22722, 2606.28999, 2609.01379, 2512.23065) | ada, judul cocok; TabiBERT v1 28 Des 2025 (bukan 2026) | arxiv.org/abs | baris §6 diberi tanggal per paper; §15.1 diperbarui |
| Unduhan 30 hari HF (all-MiniLM 139.086.511; ms-marco 47.278.777; bert-base-uncased 27.705.104; gpt2 27.619.073; roberta-base 10.952.443; ModernBERT-base 2.480.418) | benar | API HF hari yang sama | — |
| Model lab: SmolLM2-135M Apache-2.0 134.515.008, commit `93efa2f`; GPT-2 MIT `607a30d`; BERT Apache-2.0 `86b5e09`; DistilBERT 66.985.530 | benar | API HF | — |
| Nama lanskap §5.2 (DeepSeek-V4, Kimi K3, Qwen3.5/3.8/4, Gemma 4, gpt-oss, Mistral Large 4) dan GPT-6.3 di G6 | konsisten dengan R01 dan FACTS §4 | R01, FACTS | — |
| 7 ID video (`DGfCRXuNA2w`, `90mGPxR2GgY`, `SY5PvZrJhLE`, `eKqWC577WlI`, `GDN649X_acE`, `l8pRSuU81PU`, `-9evrZnBorM`): judul, kanal, durasi, tanggal, chapter | benar; semua `ok: true`; `DGfCRXuNA2w` tetap `embeddable: false` | `tools/yt-verify.mjs` | — |
| Kunci jawaban kuis 12 soal dan kunci latihan 1 | benar; indeks jawaban menumpuk di 1 | dihitung ulang | catatan untuk builder di §10 |

### Fakta lintas modul
- BERT-base: 12 blok = 85.054.464 parameter, sama persis dengan 12 blok GPT-2 small; `BertForMaskedLM` 109.514.298; `BertForPreTraining` 110.106.428 = `safetensors.total` HF — config resmi + transformers 5.27.1 [mesin], 2026-12-24
- Aturan MLM BERT: 15 % posisi, 80 % [MASK] / 10 % acak / 10 % tetap; kode asli memilih `min(max_predictions_per_seq, max(1, round(0,15 T)))` posisi; README contoh `max_seq_length=128`, `max_predictions_per_seq=20` — arXiv 1810.04805 + github.com/google-research/bert, 2026-12-24
- T5 span corruption: noise 15 %, rata-rata span 3, input = L − noise + span + 1, target = noise + span + 1 (L = 568 → input 512, target 114); baseline 2^35 ≈ 34B token; C4 ±750 GB — arXiv 1910.10683 + t5/data/preprocessors.py, 2026-12-24
- BART final: text infilling (Poisson λ = 3) 30 % token + permutasi kalimat; 12 + 12 lapis, d 1024, batch 8000, 500.000 langkah, data 160 GB seperti RoBERTa — arXiv 1910.13461, 2026-12-24
- GPT-3 175B: LAMBADA 76,2 / 72,5 / 86,4 % (zero/one/few), TriviaQA 64,3 / 68,0 / 71,2 %, SuperGLUE few-shot 71,8; 300B token; konteks 2.048 — arXiv 2005.14165, 2026-12-24
- GPT-2 Tabel 2: 117M/12 lapis/768, 345M/24/1024, 762M/36/1280, 1542M/48/1600; WebText ±8 juta dokumen, 40 GB; SOTA 7 dari 8 dataset LM zero-shot — PDF paper GPT-2, 2026-12-24
- transformers 5.27.1: `DataCollatorForLanguageModeling(tokenizer, mlm=True, whole_word_mask=False, mlm_probability=0.15, mask_replace_prob=0.8, random_replace_prob=0.1, pad_to_multiple_of=None, return_tensors='pt', seed=None)`; `DataCollatorForWholeWordMask` tidak ada — introspeksi [mesin], 2026-12-24
- transformers 5.27.1: `pipeline` punya 25 task; `summarization`, `translation`, `text2text-generation`, `question-answering` dihapus (KeyError "has been removed"), `conversational` tidak ada (KeyError "Unknown task"); `fill-mask` mengembalikan `score`, `token`, `token_str`, `sequence` — introspeksi [mesin], 2026-12-24
- transformers 5.27.1: peta Auto berisi 204 tipe causal LM, 51 masked LM, 38 seq2seq (termasuk `t5gemma`, `t5gemma2`) — introspeksi [mesin], 2026-12-24
- Unduhan 30 hari (API HF): all-MiniLM-L6-v2 139.086.511; ms-marco-MiniLM-L6-v2 47.278.777; bert-base-uncased 27.705.104; gpt2 27.619.073; ModernBERT-base 2.480.418 — huggingface.co/api/models, 2026-12-24
- mmBERT-small (`jhu-clsp/mmBERT-small`, MIT): 140.897.536 parameter, 70 % di embedding (vocab 256.000), konteks 8.192; 3T token, >1.800 bahasa — arXiv 2509.06888 + inferensi [mesin], 2026-12-24
- Ettin (arXiv 2507.11412, ICLR 2026): pasangan encoder/decoder 17M–1B, hingga 2T token data terbuka; encoder unggul klasifikasi/retrieval, decoder unggul generasi — abstrak arXiv, 2026-12-24
- T5Gemma 2 (arXiv 2512.14856, Des 2025): encoder–decoder diadaptasi dari Gemma 3 (resep UL2), 270M-270M/1B-1B/4B-4B, hanya checkpoint pretrain — abstrak arXiv + HF, 2026-12-24
- `google-t5/t5-small`: 60.506.624 parameter unik saat dimuat; `safetensors.total` HF 60.506.880 karena checkpoint menyimpan `decoder.block.0.layer.1.EncDecAttention.relative_attention_bias.weight` (32 × 8) yang diabaikan saat dimuat (`_keys_to_ignore_on_load_unexpected`) — header safetensors HF + transformers 5.27.1, 2026-12-24
- Kurva ICL (format `X => Y`, n = 80/titik): kata-kedua SmolLM2-135M 0 → 0,81 (k = 1) → 1,00 (k = 8); antonim GPT-2 ≤ 0,10 vs SmolLM2 0,96 (k = 4); en-ke-id 0 di semua k — inferensi CPU [mesin], 2026-12-24
