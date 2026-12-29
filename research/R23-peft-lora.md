# R23 — Fine-tuning Efisien: LoRA, QLoRA & Model Merging
> Riset swarm • Tanggal: 2026-12-24 • Modul: modules/m23-peft-lora/ • Status: final

## 0. Ringkasan untuk builder

1. **Pesan inti modul.** Fine-tuning penuh mahal karena dua hal: memori (16 byte per parameter dengan AdamW campuran bf16, konsisten R16) dan penyimpanan (satu salinan model per tugas). PEFT melatih sebagian kecil parameter; LoRA adalah anggota keluarga yang menang karena **bisa dilebur ke bobot**, sehingga tidak menambah latensi inferensi.
2. **Rumus yang wajib "terasa":** \(W' = W + \tfrac{\alpha}{r}BA\), \(B \in \mathbb{R}^{d_{out}\times r}\) diinisialisasi **nol**, \(A \in \mathbb{R}^{r\times d_{in}}\) acak. Parameter terlatih per matriks \(r(d_{in}+d_{out})\). Contoh Llama-3.1-8B `q_proj` 4.096×4.096 pada r = 16: 131.072 vs 16.777.216 (0,78%). Seluruh linear r = 16: 41.943.040 = 0,522% dari 8.030.261.248.
3. **Aha 1 (dijalankan):** karena \(B = 0\), keluaran awal model ber-LoRA **identik bit per bit** dengan base: max |Δlogit| = 0,0 pada SmolLM2-135M dengan `peft` 0.22.0 dan pada GPT mini kursus dengan `LoRALinear` buatan sendiri. Konsekuensi yang jarang diajarkan: pada langkah pertama hanya \(B\) yang mendapat gradien (\(\partial L/\partial A = 0\) saat \(B = 0\)).
4. **Aha 2 (dijalankan, jujur "hanya sebagian"):** selisih bobot nyata SmolLM2-135M → SmolLM2-135M-Instruct (fine-tuning penuh SFT + DPO) **tidak low-rank** menurut energi spektrum: di lapis 15–29, aproksimasi rank-16 masih menyisakan galat Frobenius 80–95%, hanya sedikit lebih baik dari matriks acak berbentuk sama (90–97%). Lapis 0 jauh lebih low-rank (q_proj: rank 37 sudah 90% energi). Namun secara **fungsional**, mengganti semua ΔW dengan rank-16 sudah memulihkan ±62% celah KL ke model instruct, rank-64 ±85%. Pelajaran: update yang *ditemukan* fine-tuning penuh berdimensi tinggi, tetapi sebagian besar *efeknya* tertampung di beberapa arah teratas.
5. **Aha 3 (literatur, bersumber):** "LoRA Learns Less and Forgets Less" (Biderman dkk. 2024): full fine-tuning mempelajari perturbasi dengan rank 10–100× konfigurasi LoRA tipikal; LoRA kalah di domain baru yang berat (kode, matematika) tetapi lebih sedikit lupa. Thinking Machines (Schulman dkk., 29 Sep 2025): pada dataset post-training kecil–menengah dan RL, LoRA menyamai full FT bila dipasang di **semua** lapis (terutama MLP/MoE) dan LR-nya ±10× LR full FT.
6. **Hiperparameter:** default `LoraConfig` di peft 0.22.0 adalah `r=8, lora_alpha=8, lora_dropout=0.0` (skala 1). Resep QLoRA asli: r = 64, α = 16, semua lapis linear, dropout 0,1 (≤ 13B) / 0,05 (33B–65B), LR 2e-4 (7B/13B). Ubah r tanpa ubah α berarti skala α/r berubah; dengan Adam, langkah pertama berskala α/r justru menghasilkan perubahan keluaran yang hampir tidak bergantung r (dihitung, §2.4), sedangkan α/√r (rsLoRA) membesar ±√r.
7. **QLoRA = base 4-bit beku (NF4, blok 64) + double quantization (0,5 → 0,127 bit/parameter) + paged optimizer + adapter presisi tinggi.** Komputasi tetap bf16: bobot didekuantisasi on-the-fly. Klaim paper: fine-tuning 65B dari > 780 GB ke < 48 GB. Hitungan kita: LLaMA-65B 65.285.660.672 parameter × 12 byte = 783 GB (cocok dengan "> 780 GB"); QLoRA r = 64 semua linear ±44 GiB tanpa aktivasi.
8. **Jebakan API terbesar (introspeksi, transformers 5.27.1 / peft 0.22.0):** `BitsAndBytesConfig` default `bnb_4bit_quant_type='fp4'` (bukan nf4) dan `bnb_4bit_compute_dtype=None` (= float32); `load_in_4bit=` langsung di `from_pretrained` sudah hilang di transformers v5; `prepare_model_for_kbit_training(gradient_checkpointing_kwargs=...)` deprecated, diganti `activation_checkpointing_kwargs` (dihapus di PEFT v1.2); `merge_and_unload` bukan atribut kelas `PeftModel` (diteruskan ke `LoraModel`) dan **tidak in-place**, hasilnya wajib ditampung.
9. **Merging:** `merge_and_unload` melebur satu adapter; menggabungkan *beberapa* adapter atau model memakai task vector (Ilharco dkk. 2022), TIES (trim → pilih tanda → rata-rata yang setuju; Yadav dkk. 2023), DARE (buang acak p, skala 1/(1−p); Yu dkk. 2023). Vektor uji lab menunjukkan: rata-rata biasa memotong update setengah, TIES menolong bila konflik terutama pada nilai kecil, dan pada konflik tanda yang nyata **selalu ada tugas yang kalah**.
10. **Jebakan merging LoRA:** menjumlahkan A dan B secara terpisah ≠ menjumlahkan ΔW. Contoh 2×2: \(\tfrac12 b_1a_1^\top + \tfrac12 b_2a_2^\top = \mathrm{diag}(0{,}5;\,0{,}5)\), sedangkan kombinasi `linear` di peft (A dan B dijumlah terpisah dengan bobot √w) memberi matriks penuh 0,5 karena suku silang \(b_1a_2^\top\), \(b_2a_1^\top\). Docstring peft sendiri menyebut `linear` "very rough approximation"; `cat` dan `svd` presisi.
11. **Lupa katastrofik:** ukur sebelum–sesudah pada evaluasi umum yang tidak dilatih (atau KL ke base pada prompt umum). Lab mainan kita (5 seed): adaptasi ke tugas B menurunkan akurasi tugas A dari 0,988 ke ±0,69–0,76 untuk **semua** rank dan full FT; mencampur 20% data A menahannya di 0,984. Di langkah awal, rank besar belajar B lebih cepat **dan** melupakan A lebih cepat.
12. **Kenyataan 2026 (dicek di halaman resmi 24 Des 2026):** OpenAI menutup self-serve fine-tuning API pada **15 Desember 2026**; Google masih menyediakan supervised tuning di platform cloud-nya hanya untuk Gemini 2.5 dan Gemini 3.x Flash/Flash-Lite (tidak ada keluarga Gemini 4); Amazon Bedrock hanya mencantumkan Claude 3 Haiku sebagai model Anthropic yang bisa di-fine-tune; API fine-tuning Mistral berstatus "legacy" di daftar fitur deprecated. Jalur praktis: model terbuka + `peft`/`trl`, Unsloth, Axolotl, LLaMA-Factory, atau API LoRA terkelola untuk model terbuka (Tinker, 1 Okt 2025).
13. **Fine-tuning bukan alat menanam fakta baru:** Gekhman dkk. (2024) menunjukkan contoh berisi pengetahuan baru dipelajari jauh lebih lambat dan, setelah terpelajari, menaikkan kecenderungan halusinasi secara linear. Fakta yang sering berubah → RAG (M29); format dan gaya → prompting/SFT (M27/M22).
14. **Lab paling bernilai:** `lab-lora-rank` (aset nyata, kejujuran "hanya sebagian"), lalu `lab-merging` (konflik tanda bisa dilihat), `lab-memori-peft` (angka yang membuat QLoRA masuk akal). `lab-lora-live` bergantung pada ekstensi `NN` prioritas 2; rekaman cadangan sudah tersedia di sidecar.
15. **Batas cakupan:** SFT, format chat, dan loss hanya pada giliran asisten milik M22; kuantisasi rinci (GPTQ, AWQ, GGUF) milik M38; SVD dan Eckart–Young milik M02; RL milik M24; detail memori aktivasi dan ZeRO milik M16. Modul ini cukup menautkan.

## 1. Urutan pengajaran yang direkomendasikan

Peta anatomi: sorot `seg-mixer` dan `seg-ffn` (tempat adapter dipasang) serta cincin `ring-training`.

| # | Anchor | Isi | Lab / gambar | Catatan |
|---|---|---|---|---|
| 1 | `s-kenapa-peft` | Biaya fine-tuning penuh (16 byte/parameter, satu salinan per tugas: 100 tugas GPT-3 = 35 TB vs 354 GB dengan LoRA); keluarga PEFT: adapter (Houlsby 2019), prefix/prompt tuning, LoRA; mengapa LoRA menang (bisa dilebur, tanpa latensi) | G1 | buka dengan pertanyaan pemandu |
| 2 | `s-lora` | Hipotesis dimensi intrinsik (Aghajanyan 2020) → hipotesis "intrinsic rank" (Hu 2021); rumus, shape, hitung parameter, bukti B = 0, gradien langkah pertama, merge/unmerge saat inferensi | G2, `lab-delta-w-3d`, `lab-lora-rank` | `lab-lora-rank` diletakkan **setelah** rumus supaya pembaca bisa menilai hipotesisnya |
| 3 | `s-hiperparameter` | Rank, alpha, skala α/r, mengubah r tanpa α, rsLoRA (pratinjau), modul target (tabel LoRA paper vs QLoRA vs Thinking Machines), dropout, LR (±10× full FT), tanda overfit | G3 | tabel resep bersumber + aturan praktis berlabel |
| 4 | `s-qlora` | NF4 (tabel 16 nilai), kuantisasi blok absmax, double quantization, paged optimizer, rumus QLoRA, hitungan memori | G4, `lab-memori-peft` | rincian format kuantisasi lain → M38 |
| 5 | `s-varian` | DoRA (magnitudo + arah), rsLoRA, inisialisasi alternatif (PiSSA, OLoRA, LoftQ, EVA, CorDA, …), cara membaca 46 jenis `PeftType` | — | kotak "pertanyaan untuk setiap metode PEFT baru" |
| 6 | `s-merging` | `merge_and_unload`; task vector; rata-rata, model soup, task arithmetic, TIES, DARE, Fisher; menggabungkan adapter LoRA (`cat` vs `linear` vs `svd`); mergekit | G5, `lab-merging` | vektor uji preset 1–4 |
| 7 | `s-lupa` | Lupa katastrofik; cara mengukur (sebelum–sesudah, KL ke base); "LoRA forgets less"; intruder dimensions; campuran data, EWC | `lab-lora-live` | lab menunjukkan efek campuran data |
| 8 | `s-praktik-2026` | Status fine-tuning API vendor (bertanggal), toolkit model terbuka, API LoRA terkelola, kapan fine-tuning bukan jawaban (jembatan M27, M29), pohon keputusan | G6 | semua klaim vendor diberi tanggal 24 Des 2026 |

Usulan tambahan: kotak kecil "LoRA untuk serving banyak tugas" di akhir `s-lora` (satu base di VRAM, adapter ditukar per permintaan; LoRA paper: 100 model = 350 GB + 100 × 35 MB). Alasan: ini argumen ekonomi terkuat LoRA dan menjembatani ke M39.

## 2. Penjelasan konsep inti

### 2.1 Mengapa fine-tuning penuh mahal (`s-kenapa-peft`)

**Intuisi.** Fine-tuning penuh memperlakukan model miliaran parameter seperti saat pretraining: setiap bobot punya gradien dan state optimizer. Padahal data fine-tuning biasanya hanya ribuan sampai ratusan ribu contoh. Blog Thinking Machines merumuskannya: "It seems wasteful to use a terabit of weights to represent updates from a gigabit or megabit of training data."

**Definisi formal: anggaran memori per parameter** (sama dengan R16 §s-memori; jangan diturunkan ulang, cukup diringkas):
- bobot bf16 2 byte + gradien bf16 2 byte + master fp32 4 byte + momen Adam m 4 byte + v 4 byte = **16 byte/parameter**, belum termasuk aktivasi.

**Contoh angka (dihitung).** Llama-3.1-8B (8.030.261.248 parameter): 16 × 8,03·10⁹ = 128,5·10⁹ byte = **119,66 GiB** tanpa aktivasi. Bobot bf16 saja 14,96 GiB (cocok FACTS-RISET). Jadi satu GPU 80 GB tidak cukup untuk fine-tuning penuh 8B tanpa sharding (ZeRO/FSDP, M16).

**Biaya kedua: satu salinan per tugas.** LoRA paper (Hu dkk. 2021 §4.2, dibaca dari teks paper): pada GPT-3 175B, VRAM training turun dari 1,2 TB ke 350 GB; checkpoint dengan r = 4 pada \(W_q, W_v\) turun dari 350 GB ke 35 MB (±10.000×); menyimpan 100 model hasil adaptasi hanya butuh 350 GB + 100 × 35 MB ≈ 354 GB, bukan 100 × 350 GB ≈ 35 TB; training 25% lebih cepat dibanding full fine-tuning.

**Keluarga PEFT (peta, bukan katalog).**
- *Adapter* (Houlsby dkk. 2019): modul bottleneck kecil disisipkan di dalam blok; pada GLUE mencapai selisih 0,4% dari full fine-tuning dengan hanya 3,6% parameter per tugas. Kelemahan: menambah lapis berurutan → latensi inferensi (LoRA paper §3 "Adapter Layers Introduce Inference Latency").
- *Prefix / prompt tuning* (Li & Liang 2021; Lester dkk. 2021): melatih vektor masukan "virtual". Kelemahan: memakan panjang konteks dan sulit dioptimasi (dibahas di LoRA paper §3).
- *Selektif*: melatih subset parameter yang ada (mis. hanya bias atau LayerNorm; `LN_TUNING` ada di peft).
- *Reparametrisasi*: LoRA dan turunannya: update dinyatakan sebagai faktor kecil yang **bisa dilebur kembali** ke W, jadi model akhir berarsitektur sama persis dengan base.

**Miskonsepsi.** "PEFT terutama menghemat memori karena parameternya sedikit." Sebagian benar: yang dihemat adalah gradien + state optimizer untuk bobot beku. Bobot base tetap harus dimuat, dan **aktivasi tetap ada**. QLoRA paper §2 menghitung untuk LLaMA 7B (FLAN v2, batch 1, LoRA ±0,2% bobot): gradien masukan LoRA 567 MB, parameter LoRA hanya 26 MB. Karena itu gradient checkpointing tetap penting.

### 2.2 Hipotesis low-rank (`s-lora`)

**Intuisi.** Aghajanyan dkk. (2020) menemukan bahwa fine-tuning bisa dilakukan di subruang acak berdimensi sangat kecil: dengan hanya **200 parameter** yang diproyeksikan acak ke ruang penuh, RoBERTa mencapai 90% kinerja full fine-tuning pada MRPC. Hu dkk. (2021) menurunkan hipotesis turunannya: "the change in weights during model adaptation also has a low 'intrinsic rank'".

**Hubungan ke M02.** Aproksimasi rank-r terbaik (Eckart–Young) dan SVD dimiliki M02 (`s-svd`/low-rank; tautkan). Yang perlu di sini hanya: matriks \(\Delta W \in \mathbb{R}^{d_{out}\times d_{in}}\) berrank ≤ r bisa ditulis sebagai \(BA\) dengan \(B \in \mathbb{R}^{d_{out}\times r}\), \(A \in \mathbb{R}^{r\times d_{in}}\). Galat relatif aproksimasi rank-r terbaik:
$$\frac{\lVert \Delta W - \Delta W_r\rVert_F}{\lVert \Delta W\rVert_F} = \sqrt{1 - \frac{\sum_{i\le r}\sigma_i^2}{\sum_i \sigma_i^2}}$$
(σᵢ nilai singular menurun). Rumus ini dipakai `lab-lora-rank`.

**Bukti empiris yang dikutip paper LoRA (Tabel 6, GPT-3 175B, akurasi validasi).** MultiNLI dengan \(\{W_q, W_v\}\): r = 1 → 91,3; r = 2 → 91,4; r = 4 → 91,3; r = 8 → 91,6; r = 64 → 91,4. WikiSQL \(\{W_q, W_v\}\): 73,4 / 73,3 / 73,7 / 73,8 / 73,5. Hanya \(W_q\) butuh r lebih besar (WikiSQL 68,8 pada r = 1 → 70,5 pada r = 4). Paper sendiri memberi peringatan (catatan kaki 6): r kecil tidak diharapkan bekerja untuk setiap tugas, mis. bila tugas hilir berbahasa lain dari bahasa pretraining.

**Bukti yang menyeimbangkan (dijalankan, R23).** Selisih bobot nyata SmolLM2-135M → SmolLM2-135M-Instruct untuk 35 matriks (lapis 0, 7, 15, 22, 29 × 7 proyeksi):

| Matriks | shape | ‖ΔW‖/‖W‖ | rank 90% energi ΔW | galat rank-16 ΔW | galat rank-16 matriks acak | rank 90% W sendiri |
|---|---|---|---|---|---|---|
| L0.q_proj | 576×576 | 0,059 | 37 | 0,458 | 0,949 | 65 |
| L0.v_proj | 192×576 | 0,328 | 22 | 0,360 | 0,906 | 130 |
| L7.o_proj | 576×576 | 0,079 | 142 | 0,658 | 0,949 | 225 |
| L15.q_proj | 576×576 | 0,094 | 194 | 0,862 | 0,948 | 173 |
| L15.v_proj | 192×576 | 0,066 | 117 | 0,822 | 0,905 | 135 |
| L15.down_proj | 576×1536 | 0,075 | 349 | 0,936 | 0,966 | 364 |
| L22.gate_proj | 1536×576 | 0,107 | 345 | 0,938 | 0,966 | 360 |
| L29.o_proj | 576×576 | 0,054 | 189 | 0,872 | 0,948 | 220 |

(Galat rank-16 matriks acak = matriks Gaussian berbentuk dan bernorma sama; nilai persis per matriks di sidecar `delta_finetune_smollm2.ringkasan`.) Hanya 0,4–4,9% elemen bf16 yang tidak berubah sama sekali.

**Uji fungsional (dijalankan, R23).** Mengganti ΔW di 210 matriks proyeksi dengan aproksimasi rank-r (embedding dan norm tetap instruct), lalu mengukur KL(instruct ‖ varian) pada jawaban greedy model instruct untuk 6 prompt:

| rank | 0 | 1 | 4 | 16 | 64 | 128 | 256 | penuh | base murni |
|---|---|---|---|---|---|---|---|---|---|
| KL (nat/token) | 0,966 | 0,826 | 0,717 | 0,371 | 0,150 | 0,072 | 0,021 | 0 | 1,126 |
| top-1 sama | 62,4% | 63,9% | 66,8% | 74,8% | 83,7% | 88,1% | 93,6% | 100% | 59,4% |

**Tafsir yang harus ditulis apa adanya.** (1) Update fine-tuning penuh nyata di model ini berdimensi tinggi (sejalan dengan Biderman dkk. 2024: rank 10–100× LoRA tipikal). (2) Tetapi efek fungsionalnya terkonsentrasi: rank-16 sudah menutup ±62% celah KL, rank-64 ±85%. (3) Ini aproksimasi *pasca-hoc* dari update full FT, bukan LoRA yang dilatih dari awal; LoRA yang dilatih bisa menemukan solusi low-rank lain yang sama baiknya untuk tugasnya. (4) Sampel kecil (6 prompt, ≤ 40 token jawaban); angka bersifat ilustratif, bukan benchmark.

### 2.3 Rumus LoRA, inisialisasi, dan penggabungan saat inferensi (`s-lora`)

**Definisi.** Untuk lapis linear \(h = W_0 x\) dengan \(W_0 \in \mathbb{R}^{d_{out}\times d_{in}}\) beku:
$$h = W_0x + \frac{\alpha}{r}\,B A x,\qquad A\in\mathbb{R}^{r\times d_{in}},\; B\in\mathbb{R}^{d_{out}\times r},\; r \ll \min(d_{in},d_{out}).$$
Paper (§4.1): "We use a random Gaussian initialization for A and zero for B, so ΔW = BA is zero at the beginning of training. We then scale ΔWx by α/r … we simply set α to the first r we try and do not tune it." Implementasi peft (`init_lora_weights=True`) memakai `kaiming_uniform_(A, a=√5)` dan B nol (introspeksi `LoraLayer.reset_lora_parameters`); opsi `"gaussian"` memakai normal dengan std 1/r.

**Hitungan wajib 1: parameter terlatih per matriks.** \(|A| + |B| = r\,d_{in} + d_{out}\,r = r(d_{in}+d_{out})\). Bandingkan \(d_{in}d_{out}\) untuk full. Rasio \(r(d_{in}+d_{out})/(d_{in}d_{out})\); untuk matriks persegi \(d\times d\): \(2r/d\).

Contoh proyeksi attention model 8B (Llama-3.1-8B: d = 4.096, 32 head Q, 8 head KV, head_dim 128 → `k_proj`/`v_proj` 1.024×4.096):

| r | `q_proj` 4.096×4.096 | `k_proj` 1.024×4.096 | q+k+v+o satu lapis | q+k+v+o 32 lapis (% dari 8,03B) | semua linear 32 lapis (%) |
|---|---|---|---|---|---|
| 8 | 65.536 (0,391%) | 40.960 | 212.992 | 6.815.744 (0,085%) | 20.971.520 (0,261%) |
| 16 | 131.072 (0,781%) | 81.920 | 425.984 | 13.631.488 (0,170%) | 41.943.040 (0,522%) |
| 64 | 524.288 (3,125%) | 327.680 | 1.703.936 | 54.525.952 (0,679%) | 167.772.160 (2,089%) |

(Total 8.030.261.248 dari rumus cocok persis dengan `safetensors.total` Hugging Face, FACTS-RISET R20.) Pembanding nyata dengan peft (dijalankan, SmolLM2-135M): r = 8 di q, v → 460.800 parameter; r = 8 di 7 proyeksi → 2.442.240; r = 16 → 4.884.480; r = 64 → 19.537.920, semuanya cocok dengan rumus.

**Hitungan wajib 2: bukti keluaran awal = base.** Dengan \(B = 0\): \(BAx = 0\cdot(Ax) = 0\) untuk setiap x, sehingga \(h = W_0x\) **persis** (bukan aproksimasi; tidak ada pembulatan karena suku tambahannya nol eksak). Karena setiap lapis menghasilkan keluaran identik, seluruh jaringan identik. Dicek: max |Δlogit| = 0,0 (peft, SmolLM2-135M, kalimat 12 token) dan 0,0 (`LoRALinear` R23 pada GPT mini gaya GPT-2 dan Llama).

**Akibat untuk gradien (turunan singkat).** Misalkan \(g = \partial L/\partial h\) dan \(s = \alpha/r\). Dari \(h = W_0x + sBAx\):
$$\frac{\partial L}{\partial B} = s\,g\,(Ax)^\top,\qquad \frac{\partial L}{\partial A} = s\,B^\top g\,x^\top.$$
Saat \(B = 0\): \(\partial L/\partial A = 0\), sedangkan \(\partial L/\partial B \ne 0\) (karena A acak). Langkah pertama hanya menggerakkan B; mulai langkah kedua A ikut bergerak. Bila A dan B **sama-sama** nol, keduanya tidak pernah mendapat gradien (titik pelana), itu sebabnya satu faktor harus acak. Vektor uji angka di §7 (`tv_lora_layer`): \(W_0\) 3×2, \(A = [0{,}1;\,-0{,}2]\), \(x = (1, 3)\), α = 2, r = 1 → \(Ax = -0{,}5\), \(y_0 = (7, -3, 2)\), \(\partial L/\partial B = (-6, 3, -2)^\top\), \(\partial L/\partial A = 0\).

**Penggabungan saat inferensi.** Setelah training: \(W_{merged} = W_0 + \tfrac{\alpha}{r}BA\). Model hasil merge berarsitektur sama dengan base dan biaya inferensinya sama. Kebalikannya (unmerge): \(W_0 = W_{merged} - \tfrac{\alpha}{r}BA\) untuk menukar tugas (LoRA paper §4.2). Dicek: logit model ter-merge vs model adapter berbeda ≤ 5,1·10⁻⁷ (GPT mini, float32) dan ≤ 2,0·10⁻⁴ (SmolLM2-135M, logit berskala puluhan); unmerge mengembalikan W dengan galat ≤ 1,5·10⁻⁸. Selisih kecil ini murni pembulatan float32.

**Miskonsepsi.** "LoRA menambah lapis baru sehingga inferensi lebih lambat." Salah bila adapter dilebur; benar hanya bila adapter dibiarkan terpisah (mis. untuk menukar banyak adapter per permintaan).

### 2.4 Hiperparameter: rank, alpha, modul target, dropout, LR (`s-hiperparameter`)

**Skala efektif (hitungan wajib 3).** Update efektif \(\Delta W = s\,BA\) dengan \(s = \alpha/r\) (peft default) atau \(s = \alpha/\sqrt{r}\) bila `use_rslora=True` (introspeksi `LoraLayer.update_layer`). Tabel α = 16:

| r | 1 | 4 | 8 | 16 | 64 | 256 |
|---|---|---|---|---|---|---|
| α/r | 16 | 4 | 2 | 1 | 0,25 | 0,0625 |
| α/√r | 16 | 8 | 5,657 | 4 | 2 | 1 |

**Akibat mengubah r tanpa mengubah α.** Menggandakan r memotong s menjadi setengah. Dampaknya bergantung optimizer:
- *SGD:* \(\partial L/\partial B \propto s\), jadi langkah \(\Delta B \propto \eta s\) dan perubahan \(\Delta W = s\,\Delta B\,A \propto \eta s^2\): LR efektif turun ±4× setiap r digandakan.
- *Adam (praktik nyata):* langkah pertama per elemen ≈ \(\eta\cdot\mathrm{sign}(g)\), tidak peduli besar gradien. Perubahan keluaran untuk contoh yang sama: \(\Delta h = s\,\Delta B\,(Ax)\), dan karena tanda \(\Delta B_{ik}\) searah dengan \((Ax)_k\), jumlahnya terakumulasi linear terhadap r: \(\lVert\Delta h\rVert \propto s\cdot r\). Dengan s = α/r hasilnya **hampir tidak bergantung r**; dengan s = α/√r hasilnya tumbuh ±√r. Dicek numerik (rata-rata 50 seed, d = 256, η = 10⁻³, α = 16): ‖Δh‖ untuk α/r = 0,091; 0,106; 0,109; 0,115; 0,117 (r = 1, 4, 16, 64, 256), untuk α/√r = 0,091; 0,211; 0,436; 0,919; 1,875. Ini selaras dengan klaim Thinking Machines bahwa prefaktor 1/r membuat LR optimal "approximately independent of rank" (LR optimal berubah < 2× antara rank 4 dan 512 pada eksperimen mereka).
- *rsLoRA* (Kalajdzievski 2023) menyatakan, dengan analisis berbeda (stabilitas belajar saat rank membesar), bahwa pembagi yang benar adalah √r, dan bahwa α/r "results in slowed learning and stunted performance for LoRA with higher-rank adapters". Kedua klaim bersumber; builder **jangan** menyatakan salah satunya mutlak. Aturan praktis (berlabel): bila r diubah, sapu ulang LR; konvensi umum α = r atau α = 2r; `use_rslora=True` bila memakai rank tinggi.

**Modul target (bukti bersumber, kondisi berbeda; jangan digabung jadi satu angka).**

| Sumber | Setting | Temuan |
|---|---|---|
| LoRA paper Tabel 5 | GPT-3 175B, anggaran tetap 18M parameter, hanya attention | \(W_q,W_v\) r = 4 terbaik bersama \(W_q,W_k,W_v,W_o\) r = 2 (WikiSQL 73,7; MultiNLI 91,3/91,7); semua anggaran di \(W_q\) atau \(W_k\) saja jauh lebih buruk (70,4/70,0) |
| QLoRA paper §4 | LLaMA 7B, Alpaca | "LoRA on all linear transformer block layers are required to match full finetuning performance"; r tidak berpengaruh bila semua lapis dipasang (Lampiran A) |
| Thinking Machines (Sep 2025) | Llama 3 dan Qwen3, termasuk MoE | LoRA lebih baik bila dipasang di semua matriks, terutama MLP dan MoE; attention-only kalah walau jumlah parameternya disamakan dengan rank lebih tinggi |
| Biderman dkk. 2024 | kode dan matematika, IFT ±100K pasangan, CPT 20B token | konfigurasi rank rendah standar kalah jelas dari full FT di domain target |

Di peft 0.22.0: `target_modules="all-linear"` memilih semua `nn.Linear`/Conv1D kecuali lapis keluaran (dicek: hasilnya sama dengan daftar eksplisit 7 proyeksi di SmolLM2-135M). Nama modul berbeda antar-arsitektur (Llama/Qwen: `q_proj`…`down_proj`; GPT-2 HF: `c_attn`, `c_proj`, `c_fc`; GPT kursus M13: `c_attn`, `c_proj`, `c_fc` atau `w1`, `w2`, `w3`). Untuk MoE yang expert-nya disimpan sebagai `nn.Parameter` 3D, peft punya `target_parameters` (docstring menyebut kasus MoE di HF Transformers).

**Dropout.** QLoRA (Lampiran B): dropout 0,1 untuk model ≤ 13B dan 0,05 untuk 33B/65B; tetapi Lampiran A menulis "LoRA dropout 0.05 is useful for small models (7B, 13B), but not for larger models (33B, 65B)". Dua kalimat ini tidak konsisten; catat di §15. Default peft 0,0.

**Learning rate.** QLoRA: 2e-4 untuk 7B dan 13B (tabel hiperparameter, Adam β₂ 0,999, max grad norm 0,3). Thinking Machines: LR optimal LoRA ±10× LR optimal full FT ("Optimal LR is 10 times higher for LoRA", Tulu3; Biderman dkk. Gambar S1 menemukan rasio serupa). Aturan praktis: mulai dari 1e-4 sampai 2e-4 untuk LoRA dengan α/r ≈ 1–2, lalu sapu.

**Tanda overfit (aturan praktis, berlabel).** Loss latih turun terus sementara loss validasi naik; jawaban mulai menyalin frasa data latih kata per kata; skor evaluasi umum (yang tidak dilatih) turun (lihat §2.8). Batch besar: Thinking Machines melaporkan LoRA membayar penalti loss lebih besar daripada full FT saat batch diperbesar, dan penalti ini tidak hilang dengan menaikkan rank.

**Miskonsepsi.** "Rank lebih besar selalu lebih baik." Bukti tandingan: Tabel 6 LoRA paper (r = 64 tidak lebih baik dari r = 8), QLoRA Lampiran A (r tidak berpengaruh bila semua lapis dipasang), lab mainan kita (rank besar melupakan tugas lama lebih cepat di awal), serta rank besar menambah memori dan risiko overfit. Rank besar berguna bila data dan pergeseran domainnya memang besar (Biderman dkk.).

### 2.5 QLoRA (`s-qlora`)

**Intuisi.** Dalam LoRA, base beku hanya *dibaca*. Bobot yang hanya dibaca bisa disimpan dalam 4 bit, asalkan saat dipakai didekuantisasi ke bf16. Gradien mengalir *melalui* base 4-bit ke adapter, tetapi tidak pernah dihitung *untuk* base.

**Rumus (QLoRA paper §3).** Untuk satu lapis linear:
$$Y^{BF16} = X^{BF16}\,\mathrm{doubleDequant}(c_1^{FP32}, c_2^{k\text{-}bit}, W^{NF4}) + X^{BF16}L_1^{BF16}L_2^{BF16}$$
dengan \(\mathrm{doubleDequant}(c_1, c_2, W) = \mathrm{dequant}(\mathrm{dequant}(c_1, c_2), W)\). Paper memakai NF4 untuk W, FP8 untuk \(c_2\), blok 64 untuk W dan blok 256 untuk \(c_2\). "QLoRA has one storage data type (usually 4-bit NormalFloat) and a computation data type (16-bit BrainFloat)." Gradien hanya dihitung untuk \(L_i\) (adapter).

**NF4.** Tipe data 16 nilai dari kuantil distribusi normal standar, dinormalisasi ke [−1, 1]; bitsandbytes menyatakan "NF4 is NOT a floating-point encoding … the 4-bit index is simply a lookup into this table". Tabel lengkap (bitsandbytes `get_4bit_type('nf4')`, dibaca 24 Des 2026): −1,0; −0,6962; −0,5251; −0,3949; −0,2844; −0,1848; −0,0911; 0,0; 0,0796; 0,1609; 0,2461; 0,3379; 0,4407; 0,5626; 0,7230; 1,0 (nilai float lengkap di sidecar `nf4.table`). Tabel tidak simetris (8 nilai positif, 7 negatif, plus nol eksak) supaya nol terwakili persis.

**Kuantisasi blok absmax (contoh angka, dihitung).** Blok 8 bobot (paper memakai 64): w = (0,02; −0,11; 0,37; −0,05; 0,0; 0,21; −0,42; 0,08). absmax = 0,42. Normalisasi w/0,42, pilih indeks NF4 terdekat → indeks (8, 4, 15, 6, 7, 12, 0, 9) → dekuantisasi = NF4[indeks] × 0,42 (nilai tabel pada indeks itu, bukan nomor indeksnya) = (0,0334; −0,1195; 0,42; −0,0382; 0,0; 0,1851; −0,42; 0,0676). Galat maksimum 0,05 (pada 0,37 → 0,42); galat terbesar kedua 0,025 (pada 0,21 → 0,1851). Yang disimpan: 8 indeks 4-bit + 1 konstanta absmax.

**Double quantization (hitungan paper).** Konstanta fp32 per blok 64 menambah 32/64 = 0,5 bit/parameter. Mengkuantisasi konstanta itu lagi ke FP8 dengan blok 256: 8/64 + 32/(64·256) = 0,127 bit/parameter, hemat 0,373 bit/parameter (QLoRA §3).

**Paged optimizer.** Memakai unified memory NVIDIA untuk memindahkan state optimizer ke RAM CPU secara otomatis saat lonjakan memori (mis. mini-batch dengan sekuens panjang di gradient checkpointing). Paper tidak memberi pengukuran keras untuknya karena paging jarang terjadi.

**Hitungan wajib 4: memori tiga metode (dihitung; tanpa aktivasi).** Asumsi: full = 16 B/param; LoRA = base bf16 2 B/param + adapter 16 B/param terlatih (bobot fp32 4 + gradien 4 + m 4 + v 4, karena `get_peft_model(autocast_adapter_dtype=True)` meng-upcast adapter bf16/fp16 ke fp32); QLoRA = semua bobot linear di blok dalam 4 bit + 0,127 bit konstanta, sedangkan embedding, `lm_head`, dan norm tetap bf16, ditambah adapter 16 B/param.

| Model | Metode | Parameter terlatih | Bobot | Gradien | Optimizer | Total (GiB) |
|---|---|---|---|---|---|---|
| Llama-3.1-8B | full | 8.030.261.248 | 14,96 | 14,96 | 89,75 | **119,66** |
| Llama-3.1-8B | LoRA r16 semua linear | 41.943.040 | 15,11 | 0,16 | 0,31 | **15,58** |
| Llama-3.1-8B | QLoRA r16 semua linear | 41.943.040 | 5,47 | 0,16 | 0,31 | **5,94** |
| LLaMA-65B | full | 65.285.660.672 | 121,60 | 121,60 | 729,62 | **972,83** |
| LLaMA-65B | LoRA r64 semua linear | 799.539.200 | 124,58 | 2,98 | 5,96 | **133,52** |
| LLaMA-65B | QLoRA r64 semua linear | 799.539.200 | 35,07 | 2,98 | 5,96 | **44,01** |

**Cek dengan sumber.** QLoRA paper: "regular 16-bit finetuning of a LLaMA 65B parameter model requires more than 780 GB of GPU memory". Hitungan 12 B/param (bobot 2 + gradien 2 + Adam 8, tanpa master fp32) memberi 783,4 GB; dengan master fp32 (16 B/param) 1.044,6 GB. Jadi angka paper cocok dengan batas bawah tanpa master copy (tafsir kita, paper tidak merinci). Untuk QLoRA paper menulis "< 48GB"; hitungan kita 44,01 GiB (47,3 GB) tanpa aktivasi dengan adapter fp32. Bila adapter disimpan bf16 (bukan fp32) dan paged optimizer memindahkan state ke RAM CPU, kebutuhan GPU turun lagi, sehingga angka paper masuk akal (rincian presisi adapter di kode QLoRA asli tidak dicek). Aktivasi (dengan gradient checkpointing) menambah beberapa GB; detailnya di R16.

**Miskonsepsi.** "QLoRA melatih model 4-bit." Tidak: base 4-bit **beku**; yang dilatih adapter presisi tinggi, dan komputasi berjalan di bf16 setelah dekuantisasi. "QLoRA selalu lebih cepat." Tidak: dekuantisasi menambah kerja; keuntungannya memori.

### 2.6 Varian (`s-varian`)

**DoRA (Liu dkk. 2024).** Dekomposisi bobot menjadi magnitudo dan arah:
$$W' = m \odot \frac{W_0 + \tfrac{\alpha}{r}BA}{\lVert W_0 + \tfrac{\alpha}{r}BA\rVert_c}$$
dengan \(m\) vektor magnitudo terlatih yang diinisialisasi dengan norma \(W_0\), dan LoRA hanya mengurus **arah**. Implementasi peft 0.22.0 (introspeksi `DoraLinearLayer`): norma dihitung `torch.linalg.norm(weight, dim=1)` pada layout PyTorch (out, in), jadi m berpanjang \(d_{out}\); norma diperlakukan konstan saat backward ("see section 4.3 of DoRA … as a constant, thereby detaching it from the gradient") untuk hemat memori; keluaran = (m/‖·‖ − 1)·base + (m/‖·‖)·lora·scaling. Abstrak: DoRA "consistently outperforms LoRA on fine-tuning LLaMA, LLaVA, and VL-BART" tanpa biaya inferensi tambahan (bisa dilebur). Docstring peft: "can improve the performance of LoRA, especially at low ranks"; saat ini hanya untuk lapis linear dan Conv. Parameter tambahan: \(d_{out}\) per matriks.

**rsLoRA.** Satu baris: skala α/√r (lihat §2.4). Di peft: `use_rslora=True`.

**Inisialisasi alternatif di peft 0.22.0** (`init_lora_weights`): `True` (B = 0), `'gaussian'`, `'eva'`, `'olora'`, `'pissa'`, `'pissa_niter_[n]'`, `'corda'`, `'astra'`, `'loftq'`, `'orthogonal'`, `'mica'`, `'nora'`; `False` = A dan B acak (hanya untuk uji, karena adapter tidak lagi no-op). PiSSA dkk. menginisialisasi dari SVD bobot base (ini *mengubah* base yang tersimpan), LoftQ menginisialisasi agar galat kuantisasi base terkompensasi.

**Cara membaca daftar panjang metode PEFT tanpa tersesat.** peft 0.22.0 memuat **46** anggota `PeftType` (introspeksi): `LORA`, `ADALORA`, `LOHA`, `LOKR`, `VERA`, `IA3`, `BOFT`, `OFT`, `PREFIX_TUNING`, `PROMPT_TUNING`, … sampai `PACA`. Kotak "lima pertanyaan" untuk setiap metode baru (aturan praktis):
1. Parameter apa yang dilatih dan bentuknya apa (faktor low-rank, vektor skala, rotasi ortogonal, token virtual)?
2. Bisa dilebur ke W (tanpa latensi) atau tidak?
3. Berapa parameter dan memori tambahan dibanding LoRA dengan r setara?
4. Dibandingkan dengan baseline apa, dengan LR yang disapu atau tidak? (Thinking Machines menekankan sapuan LR per kondisi.)
5. Apakah ada di peft/Unsloth (siap pakai) atau hanya kode paper?

### 2.7 Model merging (`s-merging`)

**Merge satu adapter.** `merged = peft_model.merge_and_unload()` → model base biasa dengan \(W_0 + sBA\). Wajib ditampung ke variabel (docstring: "this is not an in-place operation!"). Untuk base 4-bit, melebur berarti dekuantisasi → tambah → (kuantisasi ulang bila perlu); galat kuantisasi ulang adalah alasan banyak orang melebur ke base bf16, bukan ke base 4-bit (aturan praktis).

**Task vector (Ilharco dkk. 2022).** \(\tau = \theta_{ft} - \theta_{pre}\): "A task vector specifies a direction in the weight space of a pre-trained model". Operasi: negasi menurunkan kinerja tugas itu dengan sedikit perubahan di tugas lain; penjumlahan bisa meningkatkan beberapa tugas sekaligus. Adapter LoRA adalah task vector berrank rendah: \(\tau = sBA\).

**Rata-rata dan model soup (Wortsman dkk. 2022).** Merata-rata bobot beberapa model hasil fine-tuning dari base yang sama (hiperparameter berbeda) sering meningkatkan akurasi dan robustness tanpa biaya inferensi, karena model-model itu "often appear to lie in a single low error basin".

**Task arithmetic.** \(\theta = \theta_0 + \lambda\sum_t \tau_t\).

**TIES-Merging (Yadav dkk. 2023)** menamai dua sumber interferensi: nilai redundan dan **ketidaksepakatan tanda**. Tiga langkah: (1) *trim*: nolkan nilai yang hanya berubah sedikit (simpan top-k% per vektor, parameter `density`); (2) *elect sign*: per koordinat, tanda dari jumlah nilai (`majority_sign_method='total'`) atau dari jumlah suara (`'frequency'`); (3) *disjoint merge*: rata-rata hanya nilai yang searah dengan tanda terpilih.

**DARE (Yu dkk. 2023).** Buang acak delta dengan peluang p, skala sisanya 1/(1−p): "SFT delta parameter value ranges are typically small (within 0.002) with extreme redundancy, and DARE can effortlessly eliminate 90% or even 99% of them". Biasanya dipasangkan dengan TIES (`dare_ties`) atau linear (`dare_linear`).

**Fisher merging (Matena & Raffel 2021)** sebagai acuan teoretis: dengan aproksimasi Laplace, rata-rata berbobot Fisher \(\theta^* = (\sum_t F_t)^{-1}\sum_t F_t\theta_t\) optimal untuk aproksimasi kuadrat; rata-rata biasa setara dengan asumsi posterior isotropik. Di `lab-merging` ini dipakai sebagai "oracle" untuk loss kuadrat mainan: TIES dapat dibaca sebagai heuristik yang menebak pentingnya parameter dari |τ|.

**Contoh angka (dihitung; preset lengkap di sidecar `tv_merging`).** Loss tugas t: \(L_t(\theta) = \tfrac12\sum_i h_{t,i}(\theta_i - \tau_{t,i})^2\), base θ₀ = 0, 12 koordinat.
- *Preset 4 (premis TIES: koordinat besar tiap tugas hampir terpisah, konflik hanya pada nilai kecil):* rata-rata → L₁ = 1,184, L₂ = 1,031 (update dipotong setengah); TIES density 0,3 → 0,049 / 0,056; task arithmetic λ = 1 → 0,055 / 0,057; TIES density 1,0 (tanpa trim) → 0,421 / 0,036; Fisher → 0,048 / 0,055. Pelajaran: *trim* mencegah nilai kecil mengencerkan nilai besar.
- *Preset 1 (7 dari 12 koordinat berkonflik tanda, tiga di antaranya sama-sama besar):* rata-rata 0,629 / 0,564; task arithmetic λ = 0,6 → 0,568 / 0,527; TIES density 0,5 → 0,102 / 1,516 (aturan trim "|τ| ≥ nilai terbesar ke-k, seri ikut disimpan"; lihat §7.4); Fisher 0,421 / 0,504. Pelajaran: pada konflik nyata, pemilihan tanda **memilih pemenang**; tugas 2 kalah.

**Menggabungkan adapter LoRA di peft** (`add_weighted_adapter`, combination_type: `svd` (default), `linear`, `cat`, `ties`, `ties_svd`, `dare_ties`, `dare_linear`, `dare_ties_svd`, `dare_linear_svd`, `magnitude_prune`, `magnitude_prune_svd`). Sumber kode: varian non-`svd` menggabungkan matriks A dan B **secara terpisah** dengan bobot √|w·s| sehingga muncul suku silang; `cat` menyambung rank (rank hasil = jumlah rank; eksak); varian `_svd` menghitung ΔW penuh lalu memotong dengan SVD. Contoh (dihitung): \(b_1 = (1,0)^\top, a_1 = (1,0)\), \(b_2 = (0,1)^\top, a_2 = (0,1)\), bobot 0,5: eksak = [[0,5; 0]; [0; 0,5]], `linear` = [[0,5; 0,5]; [0,5; 0,5]].

**Toolkit.** mergekit (Arcee; PyPI 0.1.5, 20 Okt 2026; lisensi LGPL-3.0-only; README mencantumkan metode `linear`, `slerp`, `nuslerp`, `multislerp`, `karcher`, `task_arithmetic`, `ties`, `dare_linear`/`dare_ties`, `della`, `breadcrumbs`, `sce`, `model_stock`, `nearswap`, `arcee_fusion`, `passthrough`, plus ekstraksi LoRA dan penggabungan menjadi MoE).

**Miskonsepsi.** "Adapter bisa digabung berapa pun tanpa akibat." Setiap penggabungan menambah interferensi; konflik tanda tidak bisa dihapus, hanya dipilih; kombinasi `linear` adapter LoRA bahkan menambah suku silang palsu.

### 2.8 Lupa katastrofik (`s-lupa`)

**Definisi.** Penurunan kemampuan lama setelah model dilatih pada data baru (Kirkpatrick dkk. 2017 menyebutnya "an inevitable feature of connectionist models" menurut pandangan lama, lalu mengusulkan EWC: memperlambat belajar pada bobot yang penting bagi tugas lama).

**Cara mengukur (aturan praktis, berlabel).** (1) Pilih evaluasi umum yang **tidak** ada di data fine-tuning (mis. benchmark pengetahuan, penalaran, dan bahasa Indonesia; rinci di M40); (2) ukur base dan model hasil fine-tuning dengan harness yang sama; (3) laporkan \(\text{lupa} = \text{skor}_{sebelum} - \text{skor}_{sesudah}\) per kategori, bersama kenaikan di tugas target; (4) alternatif murah: KL(base ‖ model) pada prompt umum.

**Bukti bersumber.**
- Luo dkk. (2023/2025): lupa katastrofik "generally observed in LLMs ranging from 1b to 7b parameters" selama continual instruction tuning, dan pada rentang itu makin parah saat skala naik.
- Biderman dkk. (2024): LoRA "better maintains the base model's performance on tasks outside the target domain" dan mengurangi lupa lebih baik dari weight decay atau dropout.
- Shuttleworth dkk. (2024, v3 Okt 2025): bobot hasil LoRA memiliki singular vector baru berperingkat tinggi ("intruder dimensions") yang tidak muncul pada full FT; lupa LoRA terlokalisasi di dimensi itu, dan menskalakannya turun mengurangi lupa.

**Penangkal.** Campuran data lama (replay), LR lebih kecil atau lebih sedikit langkah, rank kecil (pada LoRA), regularisasi gaya EWC, dan merging (mis. rata-rata dengan base).

**Contoh angka (lab mainan R23, 5 seed; rekaman di sidecar).** MLP 2–32–32–2 dilatih pada tugas A (akurasi A 0,988; akurasi B awal 0,846). Setelah 300 langkah adaptasi pada tugas B:

| Mode | Param terlatih | acc B @25 | acc A @25 | acc B @300 | acc A @300 |
|---|---|---|---|---|---|
| LoRA r1 | 132 | 0,898 | 0,918 | 0,994 | 0,756 |
| LoRA r4 | 528 | 0,934 | 0,839 | 0,990 | 0,688 |
| LoRA r16 | 2.112 | 0,959 | 0,736 | 0,988 | 0,696 |
| full FT | 1.218 | 0,931 | 0,920 | 0,994 | 0,728 |
| LoRA r4 + 20% data A | 528 | 0,925 | 0,966 | 0,985 | 0,984 |

Tafsir jujur: rank kecil sudah cukup untuk pergeseran sederhana; di awal, rank besar belajar dan lupa lebih cepat; pada akhirnya semua mode lupa serupa (simpangan baku 0,06–0,14 antar seed), dan **campuran data** adalah penangkal paling kuat di mainan ini.

### 2.9 Praktik 2026 (`s-praktik-2026`)

**Status fine-tuning API vendor (dicek di halaman resmi, 24 Des 2026).**
- **OpenAI** (halaman Deprecations): "The self-serve fine-tuning API and the Fine-tuning tab in the dashboard shut down on December 15, 2026, ahead of the original January 6, 2027 cutoff for new jobs." Linimasa: 7 Mei 2026 organisasi yang belum pernah fine-tuning tidak bisa membuat job; 2 Juli 2026 organisasi tanpa inferensi model fine-tune 60 hari terakhir tidak bisa membuat job; 15 Des 2026 API dan tab ditutup. Model fine-tune lama tetap bisa dipakai untuk inferensi sampai base model-nya dimatikan; riwayat job tidak tersedia lagi.
- **Google** (dokumentasi supervised tuning di Gemini Enterprise Agent Platform; hubungannya dengan nama Vertex AI tidak tertulis di halaman itu, belum terverifikasi; "Last updated 2026-12-23 UTC"): model yang mendukung supervised fine-tuning: Gemini 3.8 Flash, 3.5 Flash-Lite, 3.5 Flash, 3.1 Flash-Lite, 2.5 Pro, 2.5 Flash-Lite, 2.5 Flash. Tidak satu pun model inti terbaru di navigasi dokumentasi yang sama ada di daftar itu: Helium, Neon, Hydrogen, Carbon, Argon (empat terakhir ber-URL `gemini-4-…`; halaman "Get started with the latest Gemini models" ber-URL `get-started-with-gemini-4`). Gemini 3.7 Flash dan 3.6 Flash juga tidak ada di daftar. Ada juga halaman reinforcement tuning (daftar modelnya belum dicek).
- **Anthropic**: tabel model yang didukung fine-tuning di Amazon Bedrock (dibuka 24 Des 2026) hanya memuat Claude 3 Haiku (`anthropic.claude-3-haiku-20240307-v1:0:200k`, us-west-2). Tidak ditemukan model Claude generasi lebih baru di tabel itu.
- **Mistral**: halaman "Deprecated features" mencantumkan "Fine-tuning API (legacy)" beserta panduan text & vision fine-tuning dan Classifier Factory di bawah bagian deprecated.
- **API LoRA untuk model terbuka**: Thinking Machines meluncurkan Tinker (1 Okt 2025), "a flexible API for fine-tuning language models" untuk model open-weight termasuk MoE besar seperti Qwen-235B-A22B; "We use LoRA so that we can share the same pool of compute between multiple training runs, lowering costs."

**Pesan untuk pembaca.** Untuk model frontier tertutup terbaru, keterampilan fine-tuning mandiri praktis tidak bisa dipakai; untuk model terbuka, keterampilan ini justru inti. Pembedaan resmi vs spekulasi: semua butir di atas "dinyatakan resmi" di halaman vendor; alasan bisnis penutupan **tidak** dinyatakan dan tidak boleh ditebak di halaman modul.

**Toolkit model terbuka (PyPI/GitHub, 24 Des 2026).** peft 0.22.0 (19 Nov 2026, Apache-2.0); trl 1.20.0 (9 Des 2026, Apache-2.0); bitsandbytes 0.51.0 (11 Des 2026, MIT); Unsloth 2026.12.15 (23 Des 2026, Apache-2.0, ±85 ribu bintang); Axolotl 0.22.0 (14 Des 2026, Apache-2.0, Python ≥ 3.12); LLaMA-Factory (paket `llamafactory`) 0.9.5 (30 Mei 2026, Apache-2.0; repo `hiyouga/LlamaFactory` masih aktif); mergekit 0.1.5 (20 Okt 2026, LGPL-3.0-only); torchtune 0.6.1 (7 Apr 2025, BSD-3; repo kini `meta-pytorch/torchtune`); Tinker Cookbook (Apache-2.0).

**Kapan fine-tuning bukan jawaban.** (1) Pengetahuan fakta baru atau sering berubah → RAG (M29), karena fine-tuning pada pengetahuan baru lambat dipelajari dan menaikkan halusinasi (Gekhman dkk. 2024: "large language models mostly acquire factual knowledge through pre-training, whereas fine-tuning teaches them to use it more efficiently"). (2) Format, nada, atau aturan yang bisa ditulis → prompting/context engineering (M27). (3) Perilaku spesifik berulang dengan data contoh yang cukup, latensi/biaya prompt panjang terlalu mahal, atau model terbuka yang harus berjalan lokal → fine-tuning (LoRA/QLoRA). Pohon keputusannya di G6.

**Miskonsepsi.** "Semua model bisa di-fine-tune lewat API." Per 24 Des 2026: OpenAI menutup layanan self-serve; Google hanya untuk model Gemini 2.5/3.x tertentu; Anthropic hanya Claude 3 Haiku lewat Bedrock; model terbaru tiap vendor tidak ada di daftar. "LoRA cocok untuk menanamkan pengetahuan fakta baru dalam jumlah besar." Lihat Gekhman dkk. dan Biderman dkk. (LoRA juga kalah di continued pretraining 20B token).

## 3. Detail arsitektur & layer

### 3.1 Tempat adapter dalam satu blok gaya Llama (SmolLM2-135M, r = 16)

SmolLM2-135M (config resmi): d = 576, 9 head Q × 64, 3 head KV (GQA) → K/V 192, FFN SwiGLU 1.536, 30 lapis, vocab 49.152, embedding diikat ke `lm_head`. Total 134.515.008 parameter (cocok `safetensors.total`). Layout PyTorch `nn.Linear.weight` = (out, in).

| Nama modul (HF) | Operasi | Hiperparameter | Shape W (out×in) | `lora_A.weight` (r×in) | `lora_B.weight` (out×r) | Param LoRA r16 | Param W |
|---|---|---|---|---|---|---|---|
| `input_layernorm` | RMSNorm | eps config | (576,) | — | — | 0 (tidak ditarget) | 576 |
| `self_attn.q_proj` | x → Q | 9 head × 64 | 576×576 | 16×576 | 576×16 | 18.432 | 331.776 |
| `self_attn.k_proj` | x → K | 3 head KV × 64 | 192×576 | 16×576 | 192×16 | 12.288 | 110.592 |
| `self_attn.v_proj` | x → V | 3 head KV × 64 | 192×576 | 16×576 | 192×16 | 12.288 | 110.592 |
| `self_attn.o_proj` | gabung head → d | — | 576×576 | 16×576 | 576×16 | 18.432 | 331.776 |
| `post_attention_layernorm` | RMSNorm | — | (576,) | — | — | 0 | 576 |
| `mlp.gate_proj` | x → gate | SiLU | 1.536×576 | 16×576 | 1.536×16 | 33.792 | 884.736 |
| `mlp.up_proj` | x → up | — | 1.536×576 | 16×576 | 1.536×16 | 33.792 | 884.736 |
| `mlp.down_proj` | (gate⊙up) → d | — | 576×1.536 | 16×1.536 | 576×16 | 33.792 | 884.736 |
| **per lapis** | | | | | | **162.816** | 3.540.096 (linear 3.538.944) |
| **30 lapis** | | | | | | **4.884.480** (3,63% dari 134,5M) | 106.168.320 |

`embed_tokens`/`lm_head` (28.311.552 parameter, diikat) tidak ditarget oleh `"all-linear"`. Bila tugas butuh token baru, pakai `trainable_token_indices` (melatih baris token tertentu saja) atau `modules_to_save` (menyalin seluruh modul), dan perhatikan `ensure_weight_tying` untuk embedding yang diikat.

### 3.2 Ringkasan per lapis Llama-3.1-8B (r = 16)

d = 4.096, 32 head Q × 128, 8 head KV × 128, FFN 14.336, 32 lapis, vocab 128.256, embedding tidak diikat.

| Modul | W (out×in) | Param W | LoRA r16 = 16(in+out) |
|---|---|---|---|
| q_proj | 4.096×4.096 | 16.777.216 | 131.072 |
| k_proj, v_proj | 1.024×4.096 | 4.194.304 masing-masing | 81.920 masing-masing |
| o_proj | 4.096×4.096 | 16.777.216 | 131.072 |
| gate_proj, up_proj | 14.336×4.096 | 58.720.256 masing-masing | 294.912 masing-masing |
| down_proj | 4.096×14.336 | 58.720.256 | 294.912 |
| per lapis | | 218.103.808 (+ 8.192 norm) | 1.310.720 |
| 32 lapis | | 6.979.321.856 linear | 41.943.040 (0,522% dari 8.030.261.248) |

Catatan Qwen3-0.6B: 16 head × head_dim 128 = 2.048 > hidden 1.024, jadi `q_proj` berbentuk 2.048×1.024 dan `o_proj` 1.024×2.048. Rumus r(d_in + d_out) tetap berlaku, tetapi d_out ≠ d. Ini contoh bagus mengapa builder harus membaca shape dari config, bukan mengasumsikan persegi.

### 3.3 Struktur objek setelah `get_peft_model` (introspeksi peft 0.22.0)

```text
PeftModelForCausalLM
└─ base_model: LoraModel                     # merge_and_unload, unload, add_weighted_adapter ada di sini
   └─ model: LlamaForCausalLM                # model asli, dimodifikasi in-place
      └─ model.layers[i].self_attn.q_proj: lora.Linear
           ├─ base_layer: nn.Linear(576 → 576)      # beku
           ├─ lora_A['default']: nn.Linear(576 → 8)  # weight (8, 576)
           ├─ lora_B['default']: nn.Linear(8 → 576)  # weight (576, 8), nol di awal
           ├─ lora_dropout['default']
           └─ scaling = {'default': 2.0}             # lora_alpha / r = 16 / 8
```

Adapter tersimpan (`save_pretrained`, r = 8, α = 16, 7 proyeksi): `adapter_config.json` 1.255 byte (memuat `r`, `lora_alpha`, `target_modules`, `base_model_name_or_path`, `peft_version` 0.22.0, …), `adapter_model.safetensors` 9.823.216 byte (420 tensor float32, kunci seperti `base_model.model.model.layers.0.mlp.down_proj.lora_A.weight` berbentuk (8, 1536)), `README.md` 5.206 byte. Bandingkan: model base 269.060.552 byte (bf16). Adapter berisi bobot fp32 karena `autocast_adapter_dtype=True`.

### 3.4 Lapis QLoRA (alur data)

```text
x (bf16) ──► dequant(NF4 W, absmax blok-64 [FP8, blok-256 + c1 FP32]) → W_bf16 ──► x·W_bfᵀ ─┐
   │                                                                                    (+) ──► y (bf16)
   └──► dropout ──► A (r×in) ──► B (out×r) ──► × α/r ──────────────────────────────────┘
gradien: mengalir lewat jalur atas ke x (untuk lapis sebelumnya) tetapi tidak disimpan untuk W;
         dihitung dan disimpan hanya untuk A dan B (+ state Adam di GPU atau paged ke CPU).
```

### 3.5 Struktur data merging

| Objek | Isi | Shape |
|---|---|---|
| task vector penuh | \(\tau = \theta_{ft} - \theta_{pre}\) untuk setiap tensor | sama dengan model |
| task vector LoRA | \(sBA\) per matriks target | \(d_{out}\times d_{in}\), rank ≤ r |
| hasil `cat` dua adapter | \(B = [w_1B_1 \mid w_2B_2]\), \(A = [A_1; A_2]\) | rank r₁ + r₂ |
| mask TIES | top-k% |τ| per vektor, tanda terpilih per koordinat | boolean seukuran τ |
| mask DARE | Bernoulli(p) acak, sisa × 1/(1−p) | boolean seukuran τ |

## 4. Kode terverifikasi & referensi fungsi

Versi terpasang di venv kursus (24 Des 2026): peft 0.22.0, transformers 5.27.1, torch 2.16.0+cpu, accelerate 1.16.0, trl 1.20.0, safetensors 0.8.0, huggingface_hub 2.8.0. **bitsandbytes tidak terpasang** (versi PyPI 0.51.0); `BitsAndBytesConfig` dan `prepare_model_for_kbit_training` tetap bisa diintrospeksi karena keduanya bagian dari transformers dan peft.

### 4.1 LoRA dengan `peft` pada model publik kecil `[smoke]`

Skrip asli: `.work/scratch/riset-M23/smoke_peft.py` (SmolLM2-135M dari cache HF, CPU float32, total 10,5 detik termasuk muat ulang).

```python
import copy, torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig, get_peft_model, PeftModel, TaskType
torch.manual_seed(0); torch.set_num_threads(4)
mid = "HuggingFaceTB/SmolLM2-135M"
tok = AutoTokenizer.from_pretrained(mid)
base = AutoModelForCausalLM.from_pretrained(mid, dtype=torch.float32).eval()   # transformers v5: dtype=, bukan torch_dtype=
enc = tok("Budi pergi ke pasar membeli sayur dan buah untuk ibunya.", return_tensors="pt")
with torch.no_grad(): ref = base(**enc).logits

# (skrip penuh juga mencetak hitungan untuk 5 konfigurasi q,v / semua / r16 / r64 / "all-linear" pada salinan base)
cfg = LoraConfig(r=8, lora_alpha=16, lora_dropout=0.0, task_type=TaskType.CAUSAL_LM,
                 target_modules=["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"])
pm = get_peft_model(base, cfg)                     # memodifikasi base in-place
pm.print_trainable_parameters()
with torch.no_grad(): print("init max|dlogit|:", (pm(**enc).logits - ref).abs().max().item())

opt = torch.optim.AdamW([p for p in pm.parameters() if p.requires_grad], lr=1e-3)
pm.train()
for step in range(3):                              # smoke: 3 langkah pada satu kalimat
    out = pm(**enc, labels=enc["input_ids"]); opt.zero_grad(); out.loss.backward(); opt.step()
    print(step, round(out.loss.item(), 4))
pm.eval(); pm.save_pretrained("out/adapter")
with torch.no_grad(): la = pm(**enc).logits
merged = pm.merge_and_unload()                     # TIDAK in-place: tampung hasilnya
with torch.no_grad(): print("merge max|d|:", (merged(**enc).logits - la).abs().max().item())
```

Keluaran nyata (dipangkas):
```text
qv r8: trainable=460800 all=134975808 pct=0.3414%
all r8: trainable=2442240 all=136957248 pct=1.7832%
all r16: trainable=4884480 all=139399488 pct=3.5039%
all r64: trainable=19537920 all=154052928 pct=12.6826%
all-linear r8: trainable=2442240 all=136957248 pct=1.7832%
trainable params: 2,442,240 || all params: 136,957,248 || trainable%: 1.7832
lora_A shape (8, 576) lora_B shape (576, 8) scaling {'default': 2.0}
init max|dlogit| vs base: 0.0
params with grad: 420 non-lora with grad: 0
3 steps loss: [4.7043, 3.5733, 2.7847] time 1.1s
base weight unchanged: True
adapter files: {'adapter_config.json': 1255, 'adapter_model.safetensors': 9823216, 'README.md': 5206}
merged type: LlamaForCausalLM has lora: False
merge_and_unload max|d| vs adapter: 0.000202178955078125
reloaded is_trainable default -> requires_grad any: False
reload max|d| vs adapter: 0.0
```
Jebakan yang terlihat: penyebut "trainable%" peft memasukkan parameter adapter (136.957.248 = 134.515.008 + 2.442.240), jadi 1,7832% bukan 2.442.240/134.515.008 = 1,8156%. `PeftModel.from_pretrained` default `is_trainable=False` → semua parameter beku (inferensi).

### 4.2 Prototipe `LoRALinear` untuk `project/llm_mini/lora.py` `[smoke]`

Skrip: `.work/scratch/riset-M23/lora_ref.py` + `smoke_proto.py`, memakai kelas GPT acuan R13 (`gpt_m13.py`, preset `mini`: V 88, T 32, L 2, H 2, d 32). Hanya torch.

```python
import math, torch, torch.nn as nn

class LoRALinear(nn.Module):
    """y = x W^T + b + (alpha/r) * dropout(x) A^T B^T ; W, b beku; A (r x in), B (out x r) dilatih."""
    def __init__(self, base: nn.Linear, r=8, alpha=16.0, dropout=0.0, rslora=False):
        super().__init__()
        self.base, self.r, self.alpha = base, r, alpha
        self.scaling = alpha / math.sqrt(r) if rslora else alpha / r
        self.A = nn.Parameter(torch.empty(r, base.in_features))
        self.B = nn.Parameter(torch.zeros(base.out_features, r))     # B = 0 -> keluaran awal = base
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))             # sama dengan peft init_lora_weights=True
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.merged = False
        for p in self.base.parameters(): p.requires_grad_(False)
    def delta_weight(self):                                          # (out, in)
        return (self.B @ self.A) * self.scaling
    def forward(self, x):
        y = self.base(x)
        return y if self.merged else y + (self.drop(x) @ self.A.t() @ self.B.t()) * self.scaling
    @torch.no_grad()
    def merge(self):
        if not self.merged: self.base.weight += self.delta_weight(); self.merged = True
    @torch.no_grad()
    def unmerge(self):
        if self.merged: self.base.weight -= self.delta_weight(); self.merged = False

def apply_lora(model, targets=("c_attn", "c_proj", "c_fc", "w1", "w2", "w3"), r=8, alpha=16.0, dropout=0.0, rslora=False):
    for p in model.parameters(): p.requires_grad_(False)                # bekukan semua dulu
    for name, mod in list(model.named_modules()):
        for cname, child in list(mod.named_children()):
            full = f"{name}.{cname}" if name else cname
            if isinstance(child, nn.Linear) and cname in targets and not full.endswith("lm_head"):
                setattr(mod, cname, LoRALinear(child, r, alpha, dropout, rslora))
    return model

@torch.no_grad()
def merge_lora(model):                                              # setara merge_and_unload
    for name, mod in list(model.named_modules()):
        for cname, child in list(mod.named_children()):
            if isinstance(child, LoRALinear):
                child.merge(); setattr(mod, cname, child.base)
    return model
```

Keluaran nyata (20 langkah AdamW lr 1e-2 pada satu batch acak 4×32; 3,9 detik total):
```text
gpt2 r=1: trainable=1024 total=30336 pct=3.38% | init max|dlogit|=0.000e+00 | frozen_grads=0 lora_grads=16 | loss 4.4837 -> 4.3232 | base unchanged=True | merge vs adapter max|d|=4.51e-07 | unmerge vs adapter=2.57e-07 | merge_lora model=4.51e-07 | unmerge W err=7.5e-09 | n_lora_layers=8
gpt2 r=8: trainable=8192 total=37504 pct=21.84% | init max|dlogit|=0.000e+00 | frozen_grads=0 lora_grads=16 | loss 4.4837 -> 4.1256 | base unchanged=True | merge vs adapter max|d|=3.56e-07 | ...
llama r=4: trainable=4416 total=32480 pct=13.60% | init max|dlogit|=0.000e+00 | frozen_grads=0 lora_grads=20 | loss 4.4956 -> 4.1817 | base unchanged=True | merge vs adapter max|d|=5.07e-07 | unmerge W err=1.5e-08 | n_lora_layers=10
```
Pada model mainan 29–30 ribu parameter, rank 8 sudah 22–24% parameter: LoRA baru "efisien" bila d jauh lebih besar dari r. Nama `c_proj` dipakai di attention **dan** MLP gaya GPT-2 pada kelas M13, jadi `apply_lora` default menarget keduanya (8 lapis LoRA untuk L = 2: c_attn, c_proj attention, c_fc, c_proj MLP); gaya Llama: c_attn, c_proj, w1, w2, w3 (10 lapis).

### 4.3 Selisih dua checkpoint → SVD `[dijalankan]`

Skrip: `fetch_delta.py` (HTTP Range: hanya 35 tensor, 35,4 MB dalam 16 detik, bukan 269 MB), `analyze_delta.py`, `functional_delta.py` (72,7 detik, inferensi saja).

```python
import numpy as np, torch
from safetensors import safe_open
def spectrum_stats(W_base, W_ft, rs=(1, 2, 4, 8, 16, 32, 64, 128, 256)):
    d = (W_ft.float() - W_base.float()).double().numpy()
    s = np.linalg.svd(d, compute_uv=False)              # menurun
    c = np.cumsum(s**2) / np.sum(s**2)                  # energi kumulatif
    k = lambda q: int(np.searchsorted(c, q) + 1)
    err = {r: float(np.sqrt(max(0.0, 1 - c[min(r, len(c)) - 1]))) for r in rs}
    return s, {"r50": k(.5), "r90": k(.9), "r99": k(.99)}, err
```
Keluaran nyata (cuplikan): `L0.q_proj [576, 576] 0.0590 … | 5 37 187 | 0.599 0.458 0.234` (r50, r90, r99 | galat r8, r16, r64); `L15.down_proj [576, 1536] 0.0754 … | 107 349 526 | 0.963 0.936 0.804`; pembanding acak 576×576: r90 = 294, galat r8 0,974.

### 4.4 Konfigurasi QLoRA `[tidak dijalankan: butuh GPU CUDA dan bitsandbytes; bitsandbytes tidak terpasang di venv kursus]`

Signature di bawah dicek dengan introspeksi (transformers 5.27.1, peft 0.22.0); kode tidak dijalankan.

```python
import torch
from transformers import AutoModelForCausalLM, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

bnb = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",            # default 'fp4' -> wajib ditulis eksplisit
    bnb_4bit_use_double_quant=True,       # default False
    bnb_4bit_compute_dtype=torch.bfloat16 # default None (= float32, lambat)
)
model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-8B", quantization_config=bnb, device_map="auto")
model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True,
                                        activation_checkpointing_kwargs={"use_reentrant": False})
cfg = LoraConfig(r=64, lora_alpha=16, lora_dropout=0.05, target_modules="all-linear", task_type="CAUSAL_LM")
model = get_peft_model(model, cfg)
model.print_trainable_parameters()       # hitungan kita untuk Qwen3-8B r=64 semua linear: 174.587.904
```
`{"use_reentrant": False}` adalah aturan praktis yang umum dipakai bersama gradient checkpointing; bukan default yang diverifikasi di sini.

### 4.5 Kartu fungsi

**`peft.LoraConfig`** (dataclass, peft 0.22.0; dokumentasi https://huggingface.co/docs/peft/package_reference/lora). Parameter yang sering dipakai:

| Nama | Tipe | Default | Arti |
|---|---|---|---|
| `r` | int | 8 | rank adaptasi |
| `lora_alpha` | int | 8 | pembilang skala; skala = α/r (atau α/√r) |
| `lora_dropout` | float | 0.0 | dropout pada masukan cabang LoRA |
| `target_modules` | list[str] / str / None | None | nama modul atau regex; `"all-linear"` = semua linear kecuali lapis keluaran; None → dipilih otomatis menurut arsitektur (error bila arsitektur tidak dikenal) |
| `exclude_modules` | list[str] / str / None | None | modul yang dikecualikan |
| `bias` | 'none' / 'all' / 'lora_only' | 'none' | bias mana yang ikut dilatih |
| `use_rslora` | bool | False | skala α/√r |
| `use_dora` | bool | False | DoRA (linear dan Conv) |
| `init_lora_weights` | bool / str | True | True = B nol; opsi `'gaussian'`, `'eva'`, `'olora'`, `'pissa'`, `'pissa_niter_[n]'`, `'corda'`, `'astra'`, `'loftq'`, `'orthogonal'`, `'mica'`, `'nora'` |
| `modules_to_save` | list[str] / None | None | modul lain yang dilatih penuh dan ikut disimpan (mis. kepala klasifikasi) |
| `layers_to_transform`, `layers_pattern` | | None | batasi lapis yang dipasangi |
| `rank_pattern`, `alpha_pattern` | dict | {} | r atau α berbeda per modul (regex) |
| `task_type` | str / TaskType | None | `CAUSAL_LM`, `SEQ_CLS`, `SEQ_2_SEQ_LM`, `TOKEN_CLS`, `QUESTION_ANS`, `FEATURE_EXTRACTION` |
| `fan_in_fan_out` | bool | False | True untuk lapis yang menyimpan bobot (in, out), mis. Conv1D GPT-2 HF |

Parameter yang lebih baru (tidak ada di tutorial 2023): `target_parameters` (target `nn.Parameter`, mis. expert MoE), `trainable_token_indices`, `ensure_weight_tying`, `lora_bias`, `alora_invocation_tokens` (Activated LoRA, arXiv 2504.12397 menurut docstring), `use_qalora` + `qalora_group_size` (hanya GPTQ), `use_bdlora`, `velora_config`, `kasa_config`, `arrow_config`, `monteclora_config`, `eva_config`, `corda_config`, `astra_config`, `lora_ga_config`, `loftq_config`, `layer_replication`, `runtime_config`, `megatron_config`. Return: objek config. Jebakan: default `lora_alpha` = 8 (bukan 16 atau 2r); docstring `lora_ga_config` menyebut `init_lora_weights='lora_ga'` padahal nilai itu tidak ada di tipe Literal `init_lora_weights` (inkonsistensi kecil di versi ini).

**`peft.get_peft_model`** `(model: nn.Module, peft_config: PeftConfig, adapter_name: str = 'default', mixed: bool = False, autocast_adapter_dtype: bool = True, revision: str | None = None, low_cpu_mem_usage: bool = False) -> PeftModel | PeftMixedModel`.

| Parameter | Tipe | Default | Arti |
|---|---|---|---|
| `model` | nn.Module | — | model yang dibungkus; **dimodifikasi in-place** |
| `peft_config` | PeftConfig | — | mis. `LoraConfig` |
| `adapter_name` | str | 'default' | nama adapter (untuk banyak adapter) |
| `mixed` | bool | False | izinkan campuran jenis adapter |
| `autocast_adapter_dtype` | bool | True | adapter fp16/bf16 di-upcast ke fp32 |
| `revision` | str / None | None | revisi base yang dicatat |
| `low_cpu_mem_usage` | bool | False | adapter kosong di device meta (jangan untuk training) |

Return: `PeftModel` (untuk `CAUSAL_LM`: `PeftModelForCausalLM`). Shape: tidak mengubah shape keluaran. Jebakan: karena in-place, `copy.deepcopy(base)` dulu bila base asli masih dibutuhkan.

**`peft.PeftModel.from_pretrained`** `(model: torch.nn.Module, model_id: str | os.PathLike, adapter_name: str = 'default', is_trainable: bool = False, config: PeftConfig | None = None, autocast_adapter_dtype: bool = True, ephemeral_gpu_offload: bool = False, low_cpu_mem_usage: bool = False, key_mapping: dict[str, str] | None = None, strict_adapter_check: Literal['warn', 'error', 'ignore'] = 'warn', **kwargs) -> Self` (classmethod). `model` = base yang sudah dimuat; `model_id` = folder lokal atau repo Hub berisi `adapter_config.json` + `adapter_model.safetensors`. Jebakan: default `is_trainable=False` (adapter beku, untuk inferensi); untuk melanjutkan training wajib `is_trainable=True`. Base harus sama dengan yang dipakai saat training (dicatat di `base_model_name_or_path`). `strict_adapter_check` baru: memperingatkan bila kunci adapter tidak cocok.

**`peft.PeftModel.merge_and_unload`** → secara teknis `LoraModel.merge_and_unload(self, progressbar: bool = False, safe_merge: bool = False, adapter_names: list[str] | None = None) -> torch.nn.Module`; `hasattr(PeftModel, "merge_and_unload")` = False, pemanggilan `peft_model.merge_and_unload()` diteruskan oleh `PeftModel.__getattr__` ke `base_model` (LoraModel).

| Parameter | Tipe | Default | Arti |
|---|---|---|---|
| `progressbar` | bool | False | tampilkan progres |
| `safe_merge` | bool | False | cek NaN sebelum melebur |
| `adapter_names` | list[str] / None | None | adapter yang dilebur; None = semua yang aktif |

Return: model base biasa (mis. `LlamaForCausalLM`) dengan bobot \(W_0 + sBA\), tanpa modul LoRA. Jebakan: "not an in-place operation!" (docstring) → tampung hasilnya; `unload()` mengembalikan base **tanpa** melebur; untuk base 4-bit, melebur melibatkan dekuantisasi dan kuantisasi ulang.

**`transformers.BitsAndBytesConfig`** `(load_in_8bit=False, load_in_4bit=False, llm_int8_threshold=6.0, llm_int8_skip_modules=None, llm_int8_enable_fp32_cpu_offload=False, llm_int8_has_fp16_weight=False, bnb_4bit_compute_dtype=None, bnb_4bit_quant_type='fp4', bnb_4bit_use_double_quant=False, bnb_4bit_quant_storage=None, **kwargs)` (transformers 5.27.1; docstring kelas; dokumentasi https://huggingface.co/docs/transformers/main/en/quantization/bitsandbytes, tidak terbuka saat dicek).

| Parameter | Default | Arti |
|---|---|---|
| `load_in_4bit` / `load_in_8bit` | False | aktifkan 4-bit (FP4/NF4) atau LLM.int8() |
| `bnb_4bit_quant_type` | 'fp4' | 'fp4' atau 'nf4'; QLoRA memakai 'nf4' |
| `bnb_4bit_use_double_quant` | False | kuantisasi ulang konstanta (double quantization) |
| `bnb_4bit_compute_dtype` | None (docstring: float32) | dtype komputasi; set bf16 |
| `bnb_4bit_quant_storage` | None (uint8) | tipe penyimpanan paket 4-bit |
| `llm_int8_threshold` | 6.0 | ambang outlier LLM.int8() |
| `llm_int8_skip_modules` | None | modul yang tidak dikuantisasi (lm_head dibiarkan pada CausalLM) |

Dipakai lewat `from_pretrained(..., quantization_config=bnb)`. Jebakan: argumen `load_in_4bit=True` langsung di `from_pretrained` sudah tidak ada di transformers v5 (R00); butuh paket bitsandbytes dan, untuk training praktis, GPU.

**`peft.prepare_model_for_kbit_training`** `(model, use_gradient_checkpointing=True, activation_checkpointing_kwargs=None, auto_clear_cache=True, *, gradient_checkpointing_kwargs=None)`. Isi (dari kode sumber): membekukan semua parameter; untuk model ber-k-bit (bukan GPTQ/AQLM/EETQ/torchao/HQQ) meng-upcast parameter non-kuantisasi (LayerNorm dll.) ke fp32; membuat masukan embedding membutuhkan gradien; mengaktifkan gradient checkpointing. Return: model yang sama. Jebakan: `gradient_checkpointing_kwargs` kini keyword-only, memicu `FutureWarning`, dan "will be removed in PEFT v1.2" → pakai `activation_checkpointing_kwargs`; memakai keduanya sekaligus → `ValueError`. Dipanggil **sebelum** `get_peft_model`.

### 4.6 Perubahan sejak tutorial lama (2023–2024)

| Dulu | Sekarang (Des 2026) | Sumber |
|---|---|---|
| `from_pretrained(..., load_in_4bit=True)` | `quantization_config=BitsAndBytesConfig(...)` | R00 (transformers v5) |
| `torch_dtype=torch.bfloat16` | `dtype=torch.bfloat16` | FACTS §2 |
| `prepare_model_for_kbit_training(m, gradient_checkpointing_kwargs=…)` | `activation_checkpointing_kwargs=…` | introspeksi peft 0.22.0 |
| `target_modules=["q_proj","v_proj"]` sebagai default resep | `"all-linear"` + semua lapis (QLoRA, Thinking Machines) | paper + introspeksi |
| `TrainingArguments(evaluation_strategy=…, warmup_ratio=…)` | `eval_strategy`, `warmup_steps` (lihat R16/R22) | FACTS §2 |
| `SFTTrainer(peft_config=…)` di trl 0.x | trl 1.20.0: signature diintrospeksi oleh M22 | FACTS §2 |
| adapter bf16 | adapter fp32 (`autocast_adapter_dtype=True`) | introspeksi |

## 5. Angka penting & praktik industri

### 5.1 Resep hiperparameter bersumber (jangan digabung lintas setting)

| Sumber | Model / data | r | α | Modul | Dropout | LR | Lain |
|---|---|---|---|---|---|---|---|
| Hu dkk. 2021 (LoRA) | GPT-3 175B | 1–8 (Tabel 6), 4 untuk anggaran 18M di q,v | "set α to the first r we try" | \(W_q, W_v\) | — | — | Adam |
| Dettmers dkk. 2023 (QLoRA) | LLaMA 7B–65B, Guanaco | 64 | 16 | semua linear | 0,1 (≤ 13B) / 0,05 (33B, 65B) | 2e-4 (7B, 13B) | β₂ 0,999; max grad norm 0,3; NF4 + DQ; compute bf16 |
| Thinking Machines 2025 | Llama 3, Qwen3 (termasuk MoE), Tulu3, RL MATH/GSM8K | 1–512 | prefaktor 1/r | semua lapis, terutama MLP/MoE | — | LR LoRA ±10× full FT | LR konstan, disapu per kondisi; MoE: LoRA per expert dengan rank = rank total / jumlah expert aktif |
| peft 0.22.0 default | — | 8 | 8 | otomatis per arsitektur | 0,0 | — | init B = 0 |

Aturan praktis (berlabel, bukan fakta bersumber): r 8–64 untuk SFT gaya/format; α = r atau 2r; LR LoRA 1e-4–2e-4 lalu sapu; semua lapis linear; evaluasi umum sebelum–sesudah; mulai dari QLoRA hanya bila memori memaksa.

### 5.2 Ukuran dan memori

- Parameter terlatih (dihitung, r = 16 semua linear): SmolLM2-135M 4.884.480 (3,63%), Qwen3-0.6B 10.092.544 (1,69%), Llama-3.1-8B 41.943.040 (0,52%), Qwen3-8B 43.646.976 (0,53%).
- Ukuran adapter fp32 = 4 byte × parameter (+ header): Llama-3.1-8B r = 16 semua linear ≈ 168 MB (bf16 ≈ 84 MB) vs base bf16 ≈ 16,1 GB. SmolLM2-135M r = 8: 9.823.216 byte terukur.
- Memori tiga metode: tabel §2.5. Sebagai pegangan cepat untuk 8B: full ±120 GiB, LoRA ±16 GiB, QLoRA ±6 GiB **sebelum aktivasi**. Aktivasi bergantung batch, panjang sekuens, dan checkpointing (rumus Korthikanti di R16).
- QLoRA (paper): 65B di satu GPU 48 GB; Guanaco mencapai 97,8% ChatGPT pada benchmark Vicuna dalam < 12 jam di satu GPU konsumen (model terbaik kedua) dan 99,3% dengan model terbesar dalam 24 jam di satu GPU profesional (dinilai GPT-4; protokol Vicuna 2023, jangan dibandingkan dengan benchmark 2026).

### 5.3 Serving banyak adapter

LoRA paper: satu base 350 GB di VRAM + adapter 35 MB per tugas, ditukar "on the fly". Video Edward Hu (penemu LoRA, 9 Jan 2024) menautkan implementasi komunitas untuk melatih atau menyajikan banyak modul LoRA dalam satu batch (S-LoRA, BLoRA, multi-lora-fine-tune). Detail mesin serving di M39.

### 5.4 Merging di praktik

Model soup, task arithmetic, TIES, dan DARE tersedia di mergekit dan di `add_weighted_adapter` peft. Biaya merging: hanya aritmetika bobot (tanpa GPU untuk model kecil), sehingga merging populer di komunitas model terbuka. Klaim efektivitas berasal dari paper masing-masing dan bergantung tugas; selalu evaluasi hasil merge pada setiap tugas sumber (aturan praktis).

## 6. Perkembangan terbaru 2025–2026

| Tanggal | Peristiwa | Sumber primer | Mengapa penting |
|---|---|---|---|
| 29 Sep 2025 | "LoRA Without Regret" (John Schulman dkk., Thinking Machines): LoRA = full FT untuk SFT kecil–menengah dan RL (bahkan rank 1 untuk RL), wajib di semua lapis, LR ±10×, sensitif batch besar | thinkingmachines.ai/blog/lora | menggeser default industri dari "q,v saja" ke "semua lapis" |
| 1 Okt 2025 | Tinker: API fine-tuning model open-weight berbasis LoRA (primitif `forward_backward`, `sample`; Tinker Cookbook Apache-2.0) | thinkingmachines.ai/news/announcing-tinker | contoh nyata "fine-tuning sebagai layanan" yang hidup di atas model terbuka |
| 22 Okt 2025 | Revisi v3 "LoRA vs Full Fine-tuning: An Illusion of Equivalence" (intruder dimensions) | arXiv 2410.21228 | menjelaskan *mengapa* LoRA lupa berbeda dari full FT |
| 7 Mei 2026 | OpenAI: organisasi yang belum pernah fine-tuning tidak bisa membuat job | developers.openai.com/api/docs/deprecations | awal penutupan |
| 2 Jul 2026 | OpenAI: organisasi tanpa inferensi model fine-tune 60 hari tidak bisa membuat job | idem | |
| 15 Des 2026 | OpenAI menutup self-serve fine-tuning API dan tab Fine-tuning (lebih awal dari rencana 6 Jan 2027) | idem | fine-tuning mandiri model OpenAI berakhir |
| 23 Des 2026 | Dokumentasi Google: supervised tuning untuk Gemini 3.8 Flash, 3.5 Flash(-Lite), 3.1 Flash-Lite, 2.5 Pro/Flash/Flash-Lite; tidak ada Gemini 4 | docs.cloud.google.com/gemini/platform/models/capabilities/tuning/supervised-tuning | fine-tuning vendor tersisa untuk model kelas Flash/lama |
| 19 Nov 2026 | Rilis peft 0.22.0: 46 jenis PEFT; `LoraConfig` memuat `target_parameters` (MoE), aLoRA, KaSA, VeLoRA, BD-LoRA, Arrow, MonteCLoRA, inisialisasi `mica`/`nora`/`astra` (fitur terkumpul sepanjang 2025–2026; versi kemunculan masing-masing tidak dicek) | PyPI + introspeksi | kartu fungsi harus dari versi ini |
| 23 Des 2026 | Unsloth 2026.12.15 (Apache-2.0); Axolotl 0.22.0 (14 Des); LLaMA-Factory 0.9.5 (30 Mei, repo tetap aktif); mergekit 0.1.5 (20 Okt, LGPL-3.0-only) | PyPI JSON + GitHub API | jalur praktis pembaca |

Status Anthropic dan Mistral (§2.9) dicek pada 24 Des 2026 tanpa tanggal perubahan yang jelas di halaman sumber; tulis sebagai "per 24 Des 2026".

## 7. Spesifikasi lab interaktif

Semua angka di bawah berasal dari sidecar `research/data/R23-peft-lora.json` (kunci disebut per lab). Pustaka: `Plot` (2D), `V3` (3D), `IMG.la` (SVD Jacobi, efisien sampai ±192×192), `NN` (training live), `LM` (bobot model 260K).

### 7.1 `lab-lora-rank` — Seberapa Low-rank Update Fine-tuning? (2D, aset nyata)

**Tujuan.** Menguji hipotesis low-rank pada update fine-tuning **nyata**, lalu menilai jawabannya dengan jujur.
**Yang harus disadari.** (1) Update full fine-tuning SmolLM2-135M → Instruct hanya low-rank di lapis 0 (q/k/v); di lapis 7–29 spektrumnya landai, rank-16 masih bergalat 63–95% (lebih baik dari matriks acak, tetapi jauh dari rank rendah). (2) Bobot W sendiri juga tidak low-rank; ΔW di lapis tengah bahkan bisa "setinggi" W (L15.q_proj: r90 ΔW 194 vs W 173). (3) Secara fungsional, sebagian besar efek kembali di rank 16–64 (KL turun 62% dan 85%). Jawabannya "hanya sebagian", dan itu sejalan dengan Biderman dkk. 2024.

**Data.**
- Aset `delta-finetune` (pemilik M23; dibuat builder dari sidecar): `delta_finetune_smollm2.ringkasan` (35 baris: nama, shape, rel_change, persen tak berubah, stable_rank, eff_rank, r50/r90/r99, galat rank-r untuk r ∈ {1, 2, 4, 8, 16, 32, 64, 128, 256}, pembanding W dan acak) + `delta_finetune_smollm2.spektrum` (8 matriks unggulan: `sigma_delta`, `sigma_W`, `sigma_rand`, 4 angka penting) + `delta_finetune_fungsional.hasil`. Ukuran ±100 KB (di bawah 1,5 MB). NOTICE: SmolLM2-135M rev `93efa2f…` dan SmolLM2-135M-Instruct rev `12fd25f…`, Apache-2.0, angka turunan R23 24 Des 2026.
- Mode kedua "bobot model 260K": SVD live di browser atas matriks lapis 0 aset `stories260k` (offset byte dalam `stories260K.bin`: `wq` 132.380 (64×64), `wk` 214.300 (32×64), `w1` 379.420 (172×64), `w2` 599.580 (64×172); layout (out, in) baris-mayor float32). Pembanding: `stories260k_spektrum`.

**Algoritma.**
```text
pilih matriks M (dropdown) -> ambil s (sigma menurun) untuk ΔW, W, acak
E(r) = cumsum(s^2)[r-1] / sum(s^2)          // energi kumulatif
err(r) = sqrt(max(0, 1 - E(r)))              // galat Frobenius relatif aproksimasi rank-r terbaik
r_q = indeks pertama E >= q, + 1             // q = 0,5 / 0,9 / 0,99
mode 260K: s = IMG.la.svd(matriks dari aset).S, lalu sama
panel fungsional: batang KL(rank) dari delta_finetune_fungsional
```

**Kontrol.** Dropdown matriks (8 unggulan + 4 matriks 260K); slider r (log, 1 … min(out, in), default 16); toggle kurva ΔW / W / acak; pilihan metrik {energi kumulatif, galat}; toggle heatmap (5 lapis × 7 modul, warna = galat rank-16 atau r90).
**Visual.** Panel A: kurva energi kumulatif (sumbu x log) tiga garis: ΔW (warna aksen), W (abu), acak (putus-putus); garis vertikal di r, label r50/r90/r99. Panel B: angka besar "rank-r menangkap X% energi, galat Y". Panel C: heatmap ringkasan 35 matriks. Panel D: batang KL dan "top-1 sama" untuk rank 0, 1, 4, 16, 64, 128, 256, penuh, ditambah garis "base murni". Kotak sumber dan tanggal wajib.

**Vektor uji** (dari sidecar; Python numpy):
1. L0.q_proj (576×576): r50 = 5, r90 = 37, r99 = 187; galat r8 = 0,599, r16 = 0,458, r64 = 0,234; acak: r90 = 294, galat r16 = 0,949.
2. L15.down_proj (576×1536): r50 = 107, r90 = 349, r99 = 526; galat r16 = 0,936; acak galat r16 = 0,966.
3. L0.v_proj (192×576): rel_change 0,328; r90 = 22; galat r16 = 0,360.
4. Fungsional: rank 16 → KL 0,3711, top-1 74,8%; rank 64 → 0,1495, 83,7%; rank 0 → 0,9663; base murni → 1,1262.
5. Mode 260K, `wq` L0: σ₁ = 10,8, σ₂ = 4,638, r90 = 14, galat r8 = 0,414 (toleransi ±0,005 karena float32 dan Jacobi); `w1` L0: r90 = 43, galat r8 = 0,792.

**Kasus tepi.** r ≥ min(out, in) → galat 0 (tampilkan "rank penuh"); k_proj/v_proj hanya 192 baris → slider dibatasi 192; jumlah energi nol tidak mungkin di data ini, tetapi lindungi pembagian.

### 7.2 `lab-delta-w-3d` — ΔW = B·A di Ruang 3D (3D)

**Tujuan.** Melihat bahwa LoRA hanya bisa mengubah keluaran **di dalam ruang kolom B**, dan hanya "mendengar" komponen masukan di **ruang baris A**.
**Yang harus disadari.** Untuk r = 1 semua perubahan keluaran sejajar satu garis (arah b), dan masukan yang tegak lurus a tidak berubah sama sekali (bidang null A); untuk r = 2 perubahan berada di satu bidang. α hanya memanjangkan perubahan, tidak mengubah arahnya.

**Data.** Sintetis: d = 3, W ∈ preset {I, rotasi 30° terhadap sumbu z, diag(1,5; 1; 0,5)}; 200 titik masukan di bola satuan (RNG kursus, seed tetap).
**Algoritma.**
```text
s = alpha / r
untuk setiap x: y0 = W x ; dy = s * B (A x) ; y = y0 + dy
gambar: titik y0 (abu), titik y (warna), panah y0 -> y untuk 30 titik
r = 1: garis melalui 0 berarah b (span B); bidang abu transparan = null(A) = {x : a·x = 0}
r = 2: bidang transparan = span(B); garis = null(A) (arah a1 × a2)
```
**Kontrol.** r ∈ {1, 2}; untuk tiap vektor a dan b dua sudut (azimut 0–360°, elevasi −90–90°); α ∈ [0, 4] langkah 0,1 default 1; preset W; tombol "acak A, B"; toggle tampilkan null(A).
**Visual.** `V3.points` untuk awan titik, `V3.arrows` untuk perubahan, `V3.surface`/bidang tipis untuk span dan null space, label "ruang kolom B" dan "null(A)".

**Vektor uji** (W = I; sidecar `tv_delta_w_3d`):
1. r = 1, A = [[1, 0, 0]], B = [[0], [1], [0]], α = 1: x = (1, 0, 0) → y = (1, 1, 0), Δ = (0, 1, 0).
2. Sama, x = (0, 1, 0) → y = (0, 1, 0), Δ = 0 (x ∈ null(A)).
3. Sama, x = (1, 2, 3) → y = (1, 3, 3), Δ = (0, 1, 0).
4. α = 2 (r = 1): x = (1, 2, 3) → y = (1, 4, 3), Δ = (0, 2, 0).
5. r = 2, A = [[1, 0, 0], [0, 0, 1]], B = [[0, 0,5], [1, 0], [0, 0]], α = 2 (s = 1): x = (0, 0, 1) → y = (0,5; 0; 1); x = (1, 2, 3) → y = (2,5; 3; 3), Δ = (1,5; 1; 0).

**Kasus tepi.** α = 0 → identik; a = 0 atau b = 0 → tidak ada perubahan (tampilkan peringatan); dua kolom B sejajar pada r = 2 → rank efektif 1 (tampilkan "rank efektif = 1").

### 7.3 `lab-memori-peft` — Full vs LoRA vs QLoRA (2D, kalkulator)

**Tujuan.** Merasakan dari mana memori datang dan mengapa QLoRA membuat 8B muat di GPU kecil.
**Yang harus disadari.** Pada full FT, state optimizer (12 byte/parameter) mendominasi; LoRA menghapus hampir semuanya tetapi bobot base bf16 tetap; QLoRA memotong bobot base ±4×; setelah itu aktivasi menjadi komponen terbesar.

**Data (config resmi, sidecar `lora_params`, `memori_peft`).**

| Preset | d | FFN | L | head Q × head_dim | KV head | vocab | tied | total |
|---|---|---|---|---|---|---|---|---|
| SmolLM2-135M | 576 | 1.536 | 30 | 9 × 64 | 3 | 49.152 | ya | 134.515.008 |
| Qwen3-0.6B | 1.024 | 3.072 | 28 | 16 × 128 | 8 | 151.936 | ya | 596.049.920 |
| Llama-3.1-8B | 4.096 | 14.336 | 32 | 32 × 128 | 8 | 128.256 | tidak | 8.030.261.248 |
| Qwen3-8B | 4.096 | 12.288 | 36 | 32 × 128 | 8 | 151.936 | tidak | 8.190.735.360 |
| LLaMA-65B | 8.192 | 22.016 | 80 | 64 × 128 | 64 | 32.000 | tidak | 65.285.660.672 (paper: 65,2B) |

**Algoritma.**
```text
shapes: q (H*hd, d), k (K*hd, d), v (K*hd, d), o (d, H*hd), gate (ff, d), up (ff, d), down (d, ff)
N_lin = L * sum(out*in) ; N = total ; N_lora = L * r * sum over target (in + out)
full : W = 2N ; G = 2N ; O = 12N                         (bf16 campuran + AdamW; 16 B/param)
LoRA : W = b_base*N + b_ad*N_lora ; G = b_ad*N_lora ; O = 8*N_lora      (b_base 2, b_ad 4 default)
QLoRA: W = N_lin*(4 + q_c)/8 + 2*(N - N_lin) + b_ad*N_lora ; G, O seperti LoRA   (q_c = 0,127 dengan DQ; 0,5 tanpa)
aktivasi (opsional, kasar, label "perkiraan"): per lapis 32*s*b*d byte (bf16, tanpa dropout, attention flash; R16);
   checkpointing: 2*s*b*d*L + 32*s*b*d ; logit fp32: 4*s*b*V
optimizer alternatif: SGD-momentum 4 B/param state, AdamW 8 B/param state
tampilkan GiB = byte / 2^30
```
**Kontrol.** Preset; metode {full, LoRA, QLoRA}; r (1–256, log, default 16); target {q,v | attention | semua linear}; presisi adapter {fp32, bf16}; double quant on/off; optimizer {AdamW, SGD-momentum}; toggle aktivasi + s (128–32.768) dan b (1–64) dan checkpointing.
**Visual.** Batang bertumpuk per metode (bobot, gradien, optimizer, aktivasi) berdampingan; garis horizontal VRAM 24, 48, 80 GB; angka "parameter terlatih" dan persen; tooltip rumus.

**Vektor uji** (adapter fp32, AdamW, DQ on, tanpa aktivasi):
1. Llama-3.1-8B full → 119,66 GiB (W 14,96 + G 14,96 + O 89,75).
2. Llama-3.1-8B LoRA r16 semua linear → parameter terlatih 41.943.040; total 15,58 GiB.
3. Llama-3.1-8B QLoRA r16 semua linear → 5,94 GiB (bobot 5,47).
4. LLaMA-65B QLoRA r64 semua linear → terlatih 799.539.200; total 44,01 GiB; full → 972,83 GiB.
5. SmolLM2-135M LoRA r8 q,v → 460.800 terlatih (cocok peft).
6. Aktivasi Llama-3.1-8B, s = 2.048, b = 1: per lapis 268.435.456 byte (0,25 GiB); tanpa checkpointing 8 GiB; dengan checkpointing 0,75 GiB; logit fp32 1.050.673.152 byte (0,98 GiB).

**Kasus tepi.** QLoRA + full tidak didukung (nonaktifkan); r > min(in, out) → peringatan "tidak lagi low-rank"; preset tied → embedding dihitung sekali.

### 7.4 `lab-merging` — Menggabungkan Dua Adapter (2D)

**Tujuan.** Melihat interferensi saat dua update digabung, mencoba pemilihan tanda (TIES), dan memahami bahwa konflik nyata tidak bisa dihapus.
**Yang harus disadari.** Rata-rata memotong setiap update setengah; trimming mencegah nilai kecil mengencerkan nilai besar; pemilihan tanda memilih pemenang di koordinat yang konflik; oracle Fisher menunjukkan batas terbaik bila pentingnya parameter diketahui.

**Data.** Dua task vector 12 koordinat + vektor pentingnya h (sidecar `tv_merging`: preset 1 "konflik nyata", preset 3 "h ∝ τ²", preset 4 "premis TIES", plus mode bebas: seret batang). Loss tugas t: \(L_t(\theta) = \tfrac12\sum_i h_{t,i}(\theta_i-\tau_{t,i})^2\), base θ₀ = 0.
**Algoritma.**
```text
linear:  θ = (τ1 + τ2)/2           task arithmetic: θ = λ(τ1 + τ2)
TIES(d): k = round(d*12) ; Ti = τi dengan koordinat |τi_j| < (nilai |τi| terbesar ke-k) dinolkan
         (nilai SERI di batas ikut disimpan; preset 1/3: |τ1| = 0,4 di koordinat 2 dan 12 → T1 berisi 7 nilai pada d = 0,5)
         s = sign(T1 + T2) (0 -> +) [atau 'frequency': tanda mayoritas suara]
         θ_j = rata-rata {Ti_j : sign(Ti_j) = s_j, Ti_j ≠ 0}, 0 bila tak ada
DARE(p): τi' = τi * (1 - mask_i) / (1 - p) (mask Bernoulli(p), seed tetap) lalu rata-rata atau TIES
Fisher:  θ_j = (h1_j τ1_j + h2_j τ2_j) / (h1_j + h2_j)
tampilkan L1(θ), L2(θ), dan L_t pada θ = τ_t sendiri (pembanding: model spesialis)
panel LoRA: b1 a1ᵀ dan b2 a2ᵀ 2×2 -> eksak (cat) vs 'linear' peft (B dan A dijumlah terpisah, bobot √w)
```
**Kontrol.** Preset; metode; λ (0–1,5, default 1); density d (0,1–1, default 0,5); metode tanda {total, frequency}; p DARE (0–0,9) + tombol seed; pilih dua koordinat untuk tampilan kontur 2D.
**Visual.** Tiga baris batang (τ1, τ2, θ) dengan warna tanda; koordinat konflik ditandai; dua meter loss; tampilan kontur elips kedua loss pada dua koordinat terpilih dengan titik τ1, τ2, θ.

**Vektor uji** (Python numpy):
1. Preset 1 (τ1 = (0,9; −0,4; 0,05; 0,7; −0,6; 0,02; 0,3; −0,8; 0,1; 0,5; −0,05; 0,4), τ2 = (−0,7; −0,5; 0,6; 0,03; 0,4; −0,9; 0,35; 0,1; −0,02; 0,45; 0,6; −0,3), h di sidecar): base → L1 1,2923, L2 1,1634; rata-rata → 0,6288 / 0,5635; TA λ = 1 → 0,5673 / 0,6611; TA λ = 0,6 → 0,5683 / 0,5272; TIES d = 0,5 → 0,1024 / 1,5164 (aturan seri ikut disimpan; dengan top-k ketat yang memecah seri ke indeks lebih kecil, mis. sort stabil JS: 0,1424 / 1,4364); Fisher → 0,4214 / 0,5041. Konflik tanda: 7 dari 12 koordinat; tanda terpilih TIES d = 0,5 = (+, −, +, +, −, −, +, −, +, +, +, +).
2. Preset 4: rata-rata → 1,18449 / 1,0313; TIES d = 0,3 → 0,04874 / 0,05578; TIES d = 1,0 → 0,42138 / 0,03624; Fisher → 0,0482 / 0,05485.
3. Preset 3 (h ∝ τ²): rata-rata → 1,641 / 1,2693; TIES d = 0,5 → 0,022 / 3,1147 (seri ikut disimpan; top-k ketat: 0,0736 / 3,0391); Fisher → 0,7253 / 1,204. Preset 3 memakai τ yang sama dengan preset 1.
4. Panel LoRA: b1 = (1, 0)ᵀ, a1 = (1, 0), b2 = (0, 1)ᵀ, a2 = (0, 1), w = 0,5 → eksak [[0,5, 0], [0, 0,5]]; `linear` [[0,5, 0,5], [0,5, 0,5]].

**Kasus tepi.** d sangat kecil → banyak koordinat nol pada kedua vektor → θ_j = 0; jumlah tanda tepat nol → pilih + (seperti implementasi kita; sebutkan di UI); |τ| seri tepat di batas trim → semua nilai seri disimpan (aturan yang menghasilkan vektor uji; sebutkan di UI); p DARE = 0 → identik dengan rata-rata.

### 7.5 `lab-lora-live` — LoRA Belajar, Base Tetap (2D, training live)

**Tujuan.** Melatih adapter LoRA di browser pada distribusi baru dengan base beku, lalu melihat kinerja tugas baru vs tugas lama untuk beberapa rank, dan efek campuran data.
**Yang harus disadari** (diselaraskan dengan smoke test R23, lihat §15): (1) rank 1 sudah cukup untuk pergeseran sederhana (akurasi B 0,994); (2) di awal training, rank besar belajar B lebih cepat **dan** melupakan A lebih cepat; (3) bila dilatih cukup lama, semua rank dan full FT melupakan A sampai ±0,7; (4) mencampur 20% data lama hampir menghapus lupa (A tetap 0,984).

**Data (resep; JS membangkitkan dengan RNG kursus).** Tugas A: x₁ ~ U(−3; −0,5), x₂ ~ U(−2; 2), label = [x₂ > sin(2x₁)]. Tugas B: x₁ ~ U(0,5; 3), x₂ ~ U(−2; 2), label = [x₂ > 1 − 0,6x₁]. 2.000 titik latih + 1.000 uji per tugas.
**Model.** MLP 2 → 32 → 32 → 2, tanh, 1.218 parameter. Base: dilatih di browser pada A (1.500 langkah Adam, lr 0,01, batch 128; ±1–2 detik di JS) lalu dibekukan. LoRA di ketiga lapis linear, α = 2r, A ~ kaiming-uniform(a = √5) (U(±1/√in)), B = 0; parameter LoRA = r(2 + 32) + r(32 + 32) + r(32 + 2) = 132r.
**Algoritma.**
```text
pretrain base pada A -> bekukan
untuk mode in {r1, r2, r4, r8, r16, full, r4 + campuran}:
   salin base; pasang LoRA (atau buka semua untuk full); Adam lr 0,01
   300 langkah: batch 128 dari B (mode campuran: 102 dari B + 26 dari A)
   setiap 25 langkah: acc_A(uji), acc_B(uji) -> titik kurva
```
**Kontrol.** Pilih rank (multi-pilih r ∈ {1, 2, 4, 8, 16} + full); slider campuran data A (0%, 10%, 20%, 50%); lr (0,001–0,05, default 0,01); langkah (100–1.000); tombol "latih" dan "ulang seed".
**Visual.** Dua grafik garis berdampingan: acc_B vs langkah dan acc_A vs langkah, satu warna per rank; peta keputusan 2D (latar berwarna) untuk mode terpilih, dengan daerah A (kiri) dan B (kanan).
**Ketergantungan.** Butuh ekstensi `NN` "lapis linear beku + adapter low-rank yang dilatih" (FOUNDATION-SPEC §3.2, prioritas 2). Bila belum ada, tampilkan **rekaman** sidecar `rekaman_lora_live.kurva_rata2` (rata-rata 5 seed, label "rekaman smoke test Python").

**Vektor uji.**
1. Lapis LoRA tunggal (sidecar `tv_lora_layer`): W₀ = [[1, 2], [0, −1], [0,5, 0,5]], A = [[0,1, −0,2]], B = 0, α = 2, r = 1, x = (1, 3), target (1, 0, 0), loss ½‖y − t‖²: y₀ = (7, −3, 2), loss 24,5, ∂L/∂B = (−6, 3, −2)ᵀ, ∂L/∂A = (0, 0).
2. Setelah satu langkah SGD lr 0,1 pada B: B = (0,6; −0,3; 0,2)ᵀ, y₁ = (6,4; −2,7; 1,8), loss 19,845, ∂L/∂A = (8,82; 26,46).
3. Jumlah parameter: r1 = 132, r4 = 528, r16 = 2.112, full = 1.218 (rank 16 > full: LoRA tidak efisien pada model sekecil ini; tampilkan rasio).
4. Rentang perilaku yang diharapkan (rekaman, rata-rata 5 seed): base acc_A 0,988, acc_B 0,846; r1 @300: acc_B 0,994, acc_A 0,756; r16 @25: acc_B 0,959, acc_A 0,736; r4 + 20% A @300: acc_A 0,984, acc_B 0,985. Implementasi JS dengan RNG berbeda harus jatuh dalam ±0,1 dari nilai ini (simpangan baku antar seed sampai 0,14).

**Kasus tepi.** lr terlalu besar → loss NaN (hentikan dan beri pesan); rank > 32 tidak bermakna untuk lapis 2 → 32 (batasi r ≤ 16); campuran 50% → B belajar lebih lambat.

## 8. Spesifikasi gambar, diagram & storyboard video

**G1 Fine-tuning penuh vs LoRA (apa yang dibekukan dan dilatih).** Dua kolom blok Transformer bertumpuk (3 lapis digambar). Kiri "Full fine-tuning": semua matriks berwarna "dilatih" (oranye), tiap matriks diberi ikon gradien + "m, v" (state Adam); label bawah "16 byte/parameter → 119,66 GiB untuk Llama-3.1-8B (tanpa aktivasi)". Kanan "LoRA": matriks base abu dengan gembok, pita kecil A dan B oranye di samping q, k, v, o, gate, up, down; label "41,9 juta parameter terlatih (0,52%) → 15,58 GiB". Di bawah: "salinan per tugas: 16 GB vs 168 MB (fp32 adapter)". Sumber angka: hitungan R23.

**G2 W + BA dengan shape.** Persegi besar W₀ (d_out × d_in, contoh 4.096 × 4.096) + persegi panjang tinggi B (4.096 × r) dikali persegi panjang lebar A (r × 4.096) = ΔW (rank ≤ r). Anotasi: "B = 0 di awal → ΔW = 0", "skala α/r", "parameter r(d_in + d_out) = 131.072 pada r = 16 vs 16.777.216". Diadaptasi dari Gambar 1 Hu dkk. (2021), digambar ulang.

**G3 Tempat adapter di dalam blok.** Diagram blok pre-norm gaya Llama: RMSNorm → q/k/v (titik LoRA) → attention → o (titik LoRA) → residual → RMSNorm → gate/up (LoRA) → SiLU⊙ → down (LoRA) → residual. Titik LoRA berwarna; kotak samping tiga resep: "LoRA paper: q, v", "QLoRA: semua linear", "Thinking Machines 2025: semua lapis, terutama MLP/MoE". Embedding/lm_head diberi catatan "tidak ditarget oleh all-linear".

**G4 QLoRA: base 4-bit + adapter.** Kiri: matriks W dipecah menjadi blok 64 bobot; tiap blok → 64 indeks 4-bit + 1 absmax; absmax dikelompokkan 256 → FP8 + 1 konstanta FP32 (double quantization; "0,5 → 0,127 bit/parameter"). Tengah: garis bilangan 16 nilai NF4 (−1 … 1, tidak simetris, nol eksak), dengan contoh blok 8 bobot dari §2.5 dipetakan ke indeks. Kanan: alur forward "dequant → bf16 matmul" + cabang LoRA A, B (bf16/fp32), panah gradien hanya ke A, B; ikon "paged optimizer" (RAM CPU ⇄ GPU). Diadaptasi dari Gambar 1 dan §3 Dettmers dkk. (2023).

**G5 Merging dan konflik tanda.** Tiga baris batang 12 koordinat (preset 1): τ1, τ2, hasil TIES; koordinat konflik diberi tanda silang merah; langkah TIES ditulis sebagai 3 kolom kecil: trim → elect sign → disjoint mean. Panel kecil: dua elips loss dalam 2D, titik τ1, τ2, rata-rata, TIES, Fisher. Diadaptasi dari ilustrasi tiga langkah TIES di Yadav dkk. (2023), digambar ulang dengan angka R23.

**G6 Pohon keputusan: prompt, RAG, atau fine-tuning.** Akar: "Apa masalahnya?" → (a) "model tidak tahu fakta / fakta berubah" → RAG (M29); (b) "format/gaya/aturan bisa ditulis" → prompting & context engineering (M27); (c) "perilaku khusus berulang, ada ≥ ratusan contoh, butuh model lokal/murah" → "model terbuka?" → ya: LoRA/QLoRA (M23) → "muat di GPU?" tidak → QLoRA; tidak (model tertutup terbaru): "fine-tuning mandiri tidak tersedia per 24 Des 2026 (OpenAI ditutup 15 Des 2026; Gemini 4 tidak ada di daftar tuning)" → kembali ke (a)/(b) atau pilih model terbuka. Daun "evaluasi sebelum–sesudah (M40)". Bertanggal.

**Video kandidat `v-lora` — "Update low-rank dalam 60 detik"** (animasi sendiri, tanpa suara wajib; narasi teks di layar).

| Adegan | Durasi | Visual | Teks di layar | Data |
|---|---|---|---|---|
| 1 | 0–8 dtk | Matriks 4.096 × 4.096 penuh berkedip "dilatih" | "Fine-tuning penuh: 16,8 juta angka untuk satu matriks" | Llama-3.1-8B q_proj |
| 2 | 8–18 dtk | Matriks dibekukan (abu, gembok); muncul B tinggi dan A lebar | "LoRA: bekukan W, latih B (4.096×16) dan A (16×4.096)" | r = 16 |
| 3 | 18–28 dtk | B nol → ΔW nol; keluaran model sama | "B = 0 → keluaran awal identik" | max Δlogit = 0,0 |
| 4 | 28–40 dtk | Titik-titik 3D bergerak hanya sepanjang satu garis (r = 1) lalu satu bidang (r = 2) | "Perubahan hanya di ruang kolom B" | `lab-delta-w-3d` |
| 5 | 40–52 dtk | B·A dilebur ke W; panah "tanpa latensi" | "Setelah training: W' = W + (α/r)BA" | — |
| 6 | 52–60 dtk | Kurva spektrum nyata SmolLM2: ΔW vs acak | "Update nyata tidak selalu low-rank — tetapi rank 64 memulihkan ±85% efeknya" | sidecar |

## 9. Kesalahan umum, miskonsepsi & tips debugging

**Lima miskonsepsi wajib.**
1. *"LoRA selalu setara fine-tuning penuh."* Tidak selalu. Biderman dkk. (2024): pada kode dan matematika (IFT ±100K, CPT 20B token) LoRA standar "substantially underperforms full finetuning". Thinking Machines (2025): setara hanya dalam "low-regret regime" (dataset kecil–menengah, semua lapis, LR disetel); untuk dataset yang melebihi kapasitas LoRA, LoRA kalah. Shuttleworth dkk.: solusi berbeda secara spektral (intruder dimensions) walau skornya mirip.
2. *"Rank lebih besar selalu lebih baik."* Tabel 6 LoRA paper (r = 64 tidak menang atas r = 8), QLoRA (r tidak berpengaruh bila semua lapis), lab mainan (rank besar melupakan lebih cepat di awal), memori naik linear dengan r.
3. *"LoRA cocok untuk menanamkan pengetahuan fakta baru dalam jumlah besar."* Gekhman dkk. (2024): pengetahuan baru dipelajari lambat dan menaikkan halusinasi; Biderman: LoRA kalah di continued pretraining. Gunakan RAG (M29) untuk fakta.
4. *"Adapter bisa digabung berapa pun tanpa akibat."* Interferensi (nilai redundan + konflik tanda) bertambah; `linear` pada A, B menambah suku silang; selalu evaluasi hasil merge.
5. *"Semua model bisa di-fine-tune lewat API."* Per 24 Des 2026 tidak: OpenAI menutup self-serve (15 Des 2026), Google hanya Gemini 2.5/3.x tertentu, Anthropic hanya Claude 3 Haiku di Bedrock, Mistral berstatus legacy.

**Kesalahan teknis yang sering terjadi (dengan cara mendiagnosis).**
- `model.merge_and_unload()` tanpa menampung hasil → model lama tetap berisi LoRA. Diagnosis: `any("lora_" in n for n, _ in model.named_parameters())`.
- Mengira `trainable%` = parameter LoRA / parameter base; peft membagi dengan base + LoRA.
- `target_modules` salah nama (mis. memakai `q_proj` pada GPT-2 HF yang bernama `c_attn`) → peft melempar error modul tidak ditemukan; periksa `[n for n, m in model.named_modules() if isinstance(m, nn.Linear)]`.
- Lupa bahwa `"all-linear"` tidak menyentuh `lm_head`/embedding; token khusus baru tidak terlatih → pakai `trainable_token_indices` atau `modules_to_save`.
- `BitsAndBytesConfig(load_in_4bit=True)` tanpa `bnb_4bit_quant_type="nf4"` → yang dipakai FP4 (QLoRA paper: FP4 tertinggal ±1 poin MMLU dari BF16/NF4).
- `bnb_4bit_compute_dtype` tidak diisi → komputasi float32, lambat dan boros.
- `PeftModel.from_pretrained(base, path)` lalu melatih → tidak ada parameter yang belajar karena `is_trainable=False`.
- Loss tidak turun dengan LR gaya full FT (mis. 1e-5) → LoRA butuh LR ±10× lebih besar (Thinking Machines).
- Mengubah r tanpa menyesuaikan α/LR lalu membandingkan hasil → perbandingan tidak adil; sapu LR per r.
- Melebur adapter ke base 4-bit lalu menyimpan sebagai bf16 → galat kuantisasi ikut terlebur; lebur ke base bf16 asli.
- Gradient checkpointing + base beku: masukan lapis pertama tidak membutuhkan gradien sehingga checkpoint tidak menghasilkan gradien → `prepare_model_for_kbit_training` atau `model.enable_input_require_grads()` (aturan praktis; perilaku persisnya tergantung versi).
- Dropout LoRA > 0 aktif saat evaluasi karena lupa `model.eval()` → angka evaluasi bising.
- Adapter dimuat ke base yang berbeda revisi → keluaran aneh tanpa error; cek `base_model_name_or_path` dan revisi di `adapter_config.json`.

**Tips debugging cepat (aturan praktis).** (1) Uji "B = 0 → logit identik" segera setelah memasang adapter (harus 0,0). (2) Pastikan hanya parameter `lora_` yang punya `.grad` setelah `backward()`. (3) Overfit satu batch kecil: loss harus turun cepat (smoke kita: 4,70 → 2,78 dalam 3 langkah). (4) Bandingkan logit sebelum dan sesudah merge (≤ 10⁻³ relatif pada float32). (5) Simpan, muat ulang, bandingkan logit (harus 0,0 pada float32).

## 10. Bank soal kuis

1. Berapa parameter terlatih LoRA r = 8 untuk `k_proj` Llama-3.1-8B (d_in 4.096, d_out 1.024)?
   - A. 40.960 · B. 32.768 · C. 4.194.304 · D. 81.920
   - Jawaban: 0. Penjelasan: r(d_in + d_out) = 8 × (4.096 + 1.024) = 40.960; D adalah r = 16, C adalah ukuran matriks penuh.
2. Mengapa keluaran model tepat sama dengan base sesaat setelah adapter LoRA dipasang dengan inisialisasi default?
   - A. Karena α = 0 · B. Karena B = 0 sehingga BAx = 0 untuk setiap x · C. Karena A ortogonal · D. Karena dropout mematikan cabang LoRA
   - Jawaban: 1. Penjelasan: B diinisialisasi nol; suku tambahannya nol eksak, jadi logit identik (terukur max |Δ| = 0,0).
3. Pada langkah training pertama dengan B = 0, matriks mana yang mendapat gradien tidak nol?
   - A. Hanya A · B. Hanya B · C. A dan B · D. Tidak ada
   - Jawaban: 1. Penjelasan: ∂L/∂A = s·Bᵀg·xᵀ = 0 saat B = 0, sedangkan ∂L/∂B = s·g·(Ax)ᵀ ≠ 0 karena A acak.
4. Dengan α = 16 dan r = 64, berapa skala LoRA standar dan skala rsLoRA?
   - A. 0,25 dan 2 · B. 4 dan 2 · C. 0,25 dan 0,125 · D. 1 dan 1
   - Jawaban: 0. Penjelasan: α/r = 16/64 = 0,25; α/√r = 16/8 = 2.
5. Kira-kira berapa memori bobot + gradien + state AdamW (bf16 campuran) untuk fine-tuning penuh Llama-3.1-8B, tanpa aktivasi?
   - A. ±15 GiB · B. ±60 GiB · C. ±120 GiB · D. ±240 GiB
   - Jawaban: 2. Penjelasan: 16 byte × 8,03·10⁹ = 1,285·10¹¹ byte = 119,66 GiB; A hanya bobot bf16.
6. Double quantization QLoRA mengubah overhead konstanta blok-64 dari 0,5 bit/parameter menjadi berapa?
   - A. 0,5 · B. 0,127 · C. 0,373 · D. 0,25
   - Jawaban: 1. Penjelasan: 8/64 + 32/(64·256) = 0,125 + 0,00195 ≈ 0,127; 0,373 adalah penghematannya.
7. Dalam QLoRA, bagian mana yang dilatih?
   - A. Bobot 4-bit NF4 · B. Konstanta kuantisasi · C. Adapter LoRA presisi tinggi, sementara base 4-bit beku · D. Semua bobot setelah didekuantisasi ke bf16
   - Jawaban: 2. Penjelasan: base disimpan 4-bit dan beku; bobot didekuantisasi ke bf16 hanya untuk komputasi; gradien hanya untuk adapter.
8. Urutan tiga langkah TIES-Merging yang benar adalah …
   - A. pilih tanda → trim → rata-rata · B. trim → pilih tanda → rata-rata nilai yang setuju · C. rata-rata → trim → pilih tanda · D. buang acak → skala 1/(1−p) → rata-rata
   - Jawaban: 1. Penjelasan: trim nilai kecil, pilih tanda per koordinat, lalu rata-rata hanya nilai searah; D adalah DARE.
9. Dua task vector pada satu koordinat: τ₁ = 0,8 dan τ₂ = 0,02. Dengan rata-rata biasa dan dengan TIES yang men-trim τ₂ di koordinat itu, hasilnya masing-masing …
   - A. 0,41 dan 0,8 · B. 0,41 dan 0,41 · C. 0,82 dan 0,8 · D. 0,8 dan 0,41
   - Jawaban: 0. Penjelasan: (0,8 + 0,02)/2 = 0,41; setelah trim hanya τ₁ yang tersisa sehingga rata-rata disjoint = 0,8, update tugas 1 tidak terpotong setengah.
10. Di `lab-lora-live`, intervensi apa yang paling efektif mencegah akurasi tugas lama jatuh?
    - A. Rank 1 · B. Rank 16 · C. Full fine-tuning · D. Mencampur ±20% data tugas lama ke setiap batch
    - Jawaban: 3. Penjelasan: rekaman 5 seed: dengan campuran 20% akurasi A tetap 0,984; semua rank tanpa campuran turun ke ±0,69–0,76.
11. Pernyataan mana yang benar per 24 Desember 2026?
    - A. Semua model frontier bisa di-fine-tune lewat API vendor · B. OpenAI menutup self-serve fine-tuning API pada 15 Desember 2026 · C. Google menyediakan supervised tuning untuk seluruh keluarga Gemini 4 · D. Anthropic menyediakan fine-tuning Claude terbaru di API-nya sendiri
    - Jawaban: 1. Penjelasan: halaman Deprecations OpenAI; daftar tuning Google tidak memuat Gemini 4; Bedrock hanya mencantumkan Claude 3 Haiku.
12. Spektrum ΔW L15.down_proj SmolLM2 memberi galat rank-16 = 0,936. Artinya …
    - A. Rank 16 menangkap 93,6% energi · B. Aproksimasi rank-16 terbaik menyisakan 93,6% norma Frobenius ΔW; hanya ±12% energi tertangkap · C. LoRA r = 16 pasti gagal untuk tugas ini · D. Matriks ΔW berrank 16
    - Jawaban: 1. Penjelasan: galat = √(1 − E(16)) = 0,936 → E(16) = 1 − 0,876 ≈ 0,124. Ini tidak berarti LoRA pasti gagal: LoRA yang dilatih bisa menemukan solusi low-rank lain, dan uji fungsional menunjukkan rank 16 sudah menutup ±62% celah KL.
13. Menurut Thinking Machines (2025), bagaimana LR optimal LoRA dibanding LR optimal full fine-tuning?
    - A. Sama · B. ±10× lebih kecil · C. ±10× lebih besar · D. Bergantung kuadrat rank
    - Jawaban: 2. Penjelasan: "Optimal LR is 10 times higher for LoRA" (Tulu3); prefaktor 1/r membuat LR optimal hampir tidak bergantung rank.

## 11. Latihan & rancangan kode pendamping

**Latihan 1 (hitungan, tanpa kode).** Untuk Qwen3-8B (d 4.096, FFN 12.288, 36 lapis, 32 head Q × 128, 8 head KV), hitung parameter LoRA r = 16 untuk (a) q, v saja dan (b) semua linear, lalu persentasenya terhadap 8.190.735.360. Kunci: (a) 7.667.712 (0,094%); (b) 43.646.976 (0,533%).

**Latihan 2 (kode, CPU).** Dengan `project/llm_mini/lora.py`, pasang LoRA pada GPT mini (M13) dengan r ∈ {1, 4, 8}, ukur (i) max |Δlogit| saat inisialisasi, (ii) daftar parameter yang punya gradien, (iii) selisih logit adapter vs merge. Ekspektasi: 0,0; hanya A, B; ≤ 10⁻⁶.

**Latihan 3 (analisis).** Jalankan `code/delta_bobot.py` pada pasangan lain yang berlisensi jelas (mis. sebuah model base dan versi instruct-nya yang kecil). Bandingkan r90 dan galat rank-16 dengan SmolLM2. Tulis satu paragraf: seberapa benar hipotesis low-rank untuk pasangan itu?

**Rancangan berkas.**

| Berkas | Tujuan | Antarmuka | Tingkat verifikasi | Keluaran yang diharapkan |
|---|---|---|---|---|
| `code/lora_peft.py` | memasang LoRA dengan peft pada model publik kecil dan menghitung parameter terlatih | `python lora_peft.py [--model HuggingFaceTB/SmolLM2-135M] [--r 8] [--targets all-linear] [--steps 3]`; fallback offline: `LlamaConfig` mini acak | `[introspeksi]` + `[smoke]` (≤ 60 dtk) | baris seperti §4.1: `trainable=2442240`, `init max|dlogit| 0.0`, loss turun, `merge max|d| ~2e-4`, ukuran adapter |
| `code/delta_bobot.py` | selisih dua checkpoint publik → SVD → JSON | `python delta_bobot.py --base HuggingFaceTB/SmolLM2-135M --ft HuggingFaceTB/SmolLM2-135M-Instruct --layers 0 7 15 22 29 --out delta.json`; pakai revisi yang dipin; opsi `--range` (HTTP Range, hanya tensor terpilih) | `[dijalankan]` | 35 baris ringkasan (lihat sidecar), mis. `L0.q_proj r90=37 err16=0.458` |
| `code/qlora_config.py` | resep QLoRA modern dengan semua jebakan default | membangun `BitsAndBytesConfig` + `prepare_model_for_kbit_training` + `LoraConfig`; bila tidak ada CUDA atau bitsandbytes: cetak konfigurasi dan estimasi memori (rumus `lab-memori-peft`) lalu keluar 0 | `[tidak dijalankan: butuh GPU CUDA dan bitsandbytes]` | estimasi "Qwen3-8B QLoRA r64: … GiB" dan pesan "lewati: tidak ada CUDA" |
| `project/llm_mini/lora.py` | LoRA dari nol untuk GPT kursus | `class LoRALinear(base: nn.Linear, r=8, alpha=16.0, dropout=0.0, rslora=False)` dengan `forward`, `delta_weight()`, `merge()`, `unmerge()`; `apply_lora(model, targets=("c_attn","c_proj","c_fc","w1","w2","w3"), r, alpha, dropout, rslora) -> model`; `lora_parameters(model) -> list`; `merge_lora(model) -> model`; `count_params(model) -> (trainable, total)`; `lora_state_dict(model) -> dict` (hanya A dan B) dan `load_lora_state_dict(model, sd)` | `[smoke]` | prototipe §4.2 lolos semua cek |
| `project/tests/test_smoke_lora.py` | smoke test LoRA | `test_init_equals_base` (max |Δlogit| == 0); `test_only_adapter_grads` (gradien hanya pada `.A`/`.B`); `test_few_steps_loss_decreases` (20 langkah AdamW lr 1e-2, loss akhir < awal); `test_merge_unmerge_roundtrip` (logit merge vs adapter ≤ 1e-5, W setelah unmerge ≤ 1e-6); `test_param_count_formula` (Σ r(d_in + d_out)); `test_rslora_scaling` (skala α/√r) | `[smoke]`, < 10 detik CPU | 6 tes lulus dengan `pytest project/tests/test_smoke_lora.py -q` |

Catatan untuk builder: `project/llm_mini/model.py` (M13) belum ada di folder proyek saat riset ini; prototipe diuji dengan salinan kelas GPT acuan R13 (`gpt_m13.py`) yang memakai nama `c_attn`, `c_proj`, `c_fc`, `w1`, `w2`, `w3`. Bila M13 memakai nama lain, sesuaikan `targets`.

## 12. Video YouTube terverifikasi

Semua diverifikasi dengan `tools/yt-verify.mjs` pada 24 Des 2026 (ok: true, playable, embeddable). Kode di video 2023–2024 memakai API lama (mis. `load_in_4bit=True` langsung); beri catatan di halaman.

| ID | Judul persis | Kanal | Durasi | Tanggal | Bahasa | Bagian | Alasan cocok | Bukti |
|---|---|---|---|---|---|---|---|---|
| DhRoTONcyZE | What is Low-Rank Adaptation (LoRA) \| explained by the inventor | Edward Hu | 7:28 | 2024-01-09 | Inggris | `s-lora` | penemu LoRA menjelaskan asal-usul, memilih r, arsitektur, manfaat | chapter "How we came up with LoRA", "How to choose the rank r?", "Benefits of using LoRA" |
| PXWYUTMt-AU | LoRA: Low-Rank Adaptation of Large Language Models - Explained visually + PyTorch code from scratch | Umar Jamil | 26:54 | 2023-07-25 | Inggris | `s-lora`, kode `lora.py` | visual + implementasi PyTorch dari nol, sejalan dengan `project/llm_mini/lora.py` | chapter "Math explanation" 10:25, "PyTorch implementation from scratch" 14:05; repo hkproj/pytorch-lora |
| KEv-F5UkhxU | What is LoRA? Low-Rank Adaptation for finetuning LLMs EXPLAINED | AI Coffee Break with Letitia | 8:21 | 2023-09-18 | Inggris | `s-kenapa-peft`, `s-lora` | ringkas: mengapa fine-tuning mahal, cara kerja, perbandingan dengan pendekatan lain | chapter "Why finetuning LLMs is costly", "Low-rank adaptation", "LoRA vs other approaches" |
| t1caDsMzWBk | LoRA & QLoRA Fine-tuning Explained In-Depth | Mark Hennings | 14:39 | 2023-12-14 | Inggris | `s-hiperparameter`, `s-qlora` | membahas rank, alpha, dropout, dan QLoRA | chapter "What should Rank be?" 6:29, "Alpha Hyperparameter" 11:17, "Dropout Hyperparameter" 13:20 |
| y9PHWGOa8HA | Tim Dettmers \| QLoRA: Efficient Finetuning of Quantized Large Language Models | London Machine Learning Meetup | 1:01:53 | 2023-07-20 | Inggris | `s-qlora` | penulis utama QLoRA mempresentasikan paper | deskripsi memuat abstrak QLoRA |
| t509sv5MT0w | LoRA explained (and a bit about precision and quantization) | DeepFindr | 17:06 | 2023-08-26 | Inggris | `s-kenapa-peft`, `s-qlora` | presisi, kuantisasi, dimensi intrinsik, dekomposisi rank | chapter "Precision & Quantization" 0:58, "Intrinsic Dimension" 8:10, "Rank decomposition" 9:20 |

Kandidat lain yang lolos verifikasi tetapi tidak dipilih: `XpoKB3usmKc` (Shaw Talebi, QLoRA dengan kode, 36:58, 2024-02-27; kode berisiko usang) dan `dA-NhCtrrVE` (Chris Alexiuk, 19:17, 2023-04-30; tumpang tindih dengan video lain). Video `v-lora` (animasi 60 detik) adalah produksi sendiri, storyboard di §8.

## 13. Referensi

**Paper.**
- Hu, E. J., Shen, Y., Wallis, P., Allen-Zhu, Z., Li, Y., Wang, S., Wang, L., Chen, W. (2021). *LoRA: Low-Rank Adaptation of Large Language Models.* arXiv:2106.09685 (v1 17 Jun 2021, v2 16 Okt 2021). https://arxiv.org/abs/2106.09685 [dicek] (teks penuh via https://ar5iv.labs.arxiv.org/html/2106.09685 [dicek])
- Dettmers, T., Pagnoni, A., Holtzman, A., Zettlemoyer, L. (2023). *QLoRA: Efficient Finetuning of Quantized LLMs.* arXiv:2305.14314. https://ar5iv.labs.arxiv.org/html/2305.14314 [dicek]
- Liu, S.-Y., Wang, C.-Y., Yin, H., Molchanov, P., dkk. (2024). *DoRA: Weight-Decomposed Low-Rank Adaptation.* arXiv:2402.09353 (v6 9 Jul 2024). https://arxiv.org/abs/2402.09353 [dicek]
- Kalajdzievski, D. (2023). *A Rank Stabilization Scaling Factor for Fine-Tuning with LoRA.* arXiv:2312.03732. https://arxiv.org/abs/2312.03732 [dicek]
- Houlsby, N., Giurgiu, A., Jastrzebski, S., Morrone, B., dkk. (2019). *Parameter-Efficient Transfer Learning for NLP.* arXiv:1902.00751. https://arxiv.org/abs/1902.00751 [dicek]
- Aghajanyan, A., Zettlemoyer, L., Gupta, S. (2020). *Intrinsic Dimensionality Explains the Effectiveness of Language Model Fine-Tuning.* arXiv:2012.13255. https://arxiv.org/abs/2012.13255 [dicek]
- Ilharco, G., Ribeiro, M. T., Wortsman, M., Gururangan, S., dkk. (2022). *Editing Models with Task Arithmetic.* arXiv:2212.04089. https://arxiv.org/abs/2212.04089 [dicek]
- Yadav, P., Tam, D., Choshen, L., Raffel, C., Bansal, M. (2023). *TIES-Merging: Resolving Interference When Merging Models.* arXiv:2306.01708. https://arxiv.org/abs/2306.01708 [dicek]
- Yu, L., Yu, B., Yu, H., Huang, F., Li, Y. (2023). *Language Models are Super Mario: Absorbing Abilities from Homologous Models as a Free Lunch* (DARE). arXiv:2311.03099. https://arxiv.org/abs/2311.03099 [dicek]
- Matena, M., Raffel, C. (2021). *Merging Models with Fisher-Weighted Averaging.* arXiv:2111.09832. https://arxiv.org/abs/2111.09832 [dicek]
- Wortsman, M., Ilharco, G., Gadre, S. Y., Roelofs, R., Gontijo-Lopes, R., dkk. (2022). *Model soups: averaging weights of multiple fine-tuned models improves accuracy without increasing inference time.* arXiv:2203.05482. https://arxiv.org/abs/2203.05482 [dicek]
- Goddard, C., Siriwardhana, S., Ehghaghi, M., Meyers, L., dkk. (2024). *Arcee's MergeKit: A Toolkit for Merging Large Language Models.* arXiv:2403.13257. https://arxiv.org/abs/2403.13257 [dicek]
- Biderman, D., Portes, J., Gonzalez Ortiz, J. J., Paul, M., dkk. (2024). *LoRA Learns Less and Forgets Less.* arXiv:2405.09673. https://arxiv.org/abs/2405.09673 [dicek]
- Shuttleworth, R., Andreas, J., Torralba, A., Sharma, P. (2024). *LoRA vs Full Fine-tuning: An Illusion of Equivalence.* arXiv:2410.21228 (v3 22 Okt 2025). https://arxiv.org/abs/2410.21228 [dicek]
- Gekhman, Z., Yona, G., Aharoni, R., Eyal, M., dkk. (2024). *Does Fine-Tuning LLMs on New Knowledge Encourage Hallucinations?* arXiv:2405.05904. https://arxiv.org/abs/2405.05904 [dicek]
- Luo, Y., dkk. (2023). *An Empirical Study of Catastrophic Forgetting in Large Language Models During Continual Fine-tuning.* arXiv:2308.08747 (v5 5 Jan 2025). https://arxiv.org/abs/2308.08747 [dicek]
- Kirkpatrick, J., dkk. (2017). *Overcoming catastrophic forgetting in neural networks.* arXiv:1612.00796. https://arxiv.org/abs/1612.00796 [dicek]
- Schulman, J., dkk. (Thinking Machines, 29 Sep 2025). *LoRA Without Regret.* https://thinkingmachines.ai/blog/lora/ [dicek]

**Dokumentasi dan halaman resmi.**
- PEFT LoRA reference: https://huggingface.co/docs/peft/package_reference/lora [dicek]
- Transformers bitsandbytes: https://huggingface.co/docs/transformers/main/en/quantization/bitsandbytes (gagal dibuka saat dicek; signature dari introspeksi)
- OpenAI Deprecations: https://developers.openai.com/api/docs/deprecations.md [dicek]
- Google supervised tuning: https://docs.cloud.google.com/gemini/platform/models/capabilities/tuning/supervised-tuning [dicek]
- Amazon Bedrock fine-tuning: https://docs.aws.amazon.com/bedrock/latest/userguide/custom-model-fine-tuning.html [dicek]
- Mistral deprecated features: https://docs.mistral.ai/resources/deprecated [dicek]
- Thinking Machines, Announcing Tinker (1 Okt 2025): https://thinkingmachines.ai/news/announcing-tinker/ [dicek]
- bitsandbytes `functional.py` (tabel NF4): https://raw.githubusercontent.com/bitsandbytes-foundation/bitsandbytes/main/bitsandbytes/functional.py [dicek]
- mergekit README: https://raw.githubusercontent.com/arcee-ai/mergekit/main/README.md [dicek]
- Model: https://huggingface.co/api/models/HuggingFaceTB/SmolLM2-135M [dicek], https://huggingface.co/api/models/HuggingFaceTB/SmolLM2-135M-Instruct [dicek]
- PyPI JSON: https://pypi.org/pypi/peft/json, https://pypi.org/pypi/unsloth/json, https://pypi.org/pypi/axolotl/json, https://pypi.org/pypi/llamafactory/json, https://pypi.org/pypi/mergekit/json, https://pypi.org/pypi/torchtune/json, https://pypi.org/pypi/bitsandbytes/json [dicek]
- Repositori: https://github.com/huggingface/peft, https://github.com/unslothai/unsloth, https://github.com/axolotl-ai-cloud/axolotl, https://github.com/hiyouga/LlamaFactory, https://github.com/arcee-ai/mergekit, https://github.com/meta-pytorch/torchtune, https://github.com/thinking-machines-lab/tinker-cookbook (metadata via GitHub API) [dicek]

**Cara membaca paper ini.**
- *LoRA (Hu dkk. 2021).* Baca §4.1 (rumus, inisialisasi, skala α/r) dan §4.2 (manfaat praktis: VRAM, checkpoint, task switching). Lompati tabel GLUE di §5 pada bacaan pertama. Lalu baca §7 dengan kritis: Tabel 5 (modul mana) dan Tabel 6 (rank) hanya untuk attention GPT-3 dengan anggaran tetap; analisis subruang di §7.2 (kemiripan subruang antar-r dan antar-seed) mendukung "r kecil cukup" untuk tugas-tugas itu, dan catatan kaki 6 sendiri memperingatkan bahwa ini tidak berlaku umum.
- *QLoRA (Dettmers dkk. 2023).* Mulai dari §3 (NF4, double quantization, paged optimizer, rumus satu lapis) dan Gambar 1. Lalu §4 untuk bukti bahwa NF4 + DQ menyamai BF16 (Tabel 3–4) dan bahwa LoRA harus di semua lapis. Bagian chatbot (Guanaco, Elo GPT-4) adalah evaluasi 2023 dengan juri model; jangan disamakan dengan benchmark masa kini. Lampiran A–B memuat hiperparameter (perhatikan inkonsistensi dropout).
- *LoRA Learns Less and Forgets Less (Biderman dkk. 2024).* Baca abstrak dan gambar kurva "learning vs forgetting": sumbu x kinerja domain target, sumbu y kinerja di luar domain. Kuncinya membandingkan pada target yang sama. Analisis spektrum (rank perturbasi full FT 10–100× lebih tinggi) mendukung temuan `lab-lora-rank` kita.
- *TIES-Merging (Yadav dkk. 2023).* Bagian metode cukup untuk memahami tiga langkah; bagian analisis interferensi menjelaskan mengapa konflik tanda penting. Ingat asumsinya: sebagian besar nilai τ kecil dan redundan.
- *LoRA Without Regret (Thinking Machines 2025).* Blog ini bukan paper ber-review; baca bagian "Methods and results" dan "Setting LoRA hyperparameters". Perhatikan bahwa mereka menyapu LR untuk setiap kondisi, sehingga perbandingan LoRA vs full FT adil pada LR terbaik masing-masing.

## 14. Glosarium modul

- **PEFT**: *parameter-efficient fine-tuning*; keluarga metode yang menyesuaikan model dengan melatih sebagian kecil parameter (baru atau yang sudah ada) sementara sisanya dibekukan.
- **LoRA**: *low-rank adaptation*; menambahkan update \(\tfrac{\alpha}{r}BA\) berrank ≤ r pada matriks beku W, dengan B diinisialisasi nol; bisa dilebur ke W setelah training.
- **Rank adaptasi**: r, dimensi dalam faktor A (r × d_in) dan B (d_out × r); menentukan kapasitas update dan jumlah parameter terlatih r(d_in + d_out).
- **Alpha LoRA**: α, konstanta pembilang skala update; skala efektif α/r (standar) atau α/√r (rsLoRA). Default peft 0.22.0: 8.
- **Modul target**: lapis yang dipasangi adapter (mis. `q_proj`, `v_proj`, atau `"all-linear"`); pilihan ini lebih berpengaruh daripada r menurut QLoRA dan Thinking Machines.
- **QLoRA**: LoRA di atas base yang dikuantisasi 4-bit NF4 dan dibekukan, dengan double quantization, paged optimizer, dan komputasi bf16.
- **DoRA**: *weight-decomposed low-rank adaptation*; memisah bobot menjadi vektor magnitudo terlatih dan arah yang diperbarui LoRA.
- **Adapter**: modul kecil yang ditambahkan ke model beku untuk satu tugas; istilah umum untuk bottleneck Houlsby dan, dalam ekosistem peft, juga untuk bobot LoRA yang disimpan terpisah.
- **Task vector**: τ = θ_fine-tuned − θ_pretrained; arah di ruang bobot yang bisa dijumlah, dinegasi, atau diskalakan.
- **Model merging**: menggabungkan bobot beberapa model atau adapter dari base yang sama menjadi satu model tanpa training tambahan (rata-rata, task arithmetic, TIES, DARE, Fisher).
- **Catastrophic forgetting**: penurunan kemampuan lama setelah model dilatih pada data baru; diukur dengan evaluasi sebelum–sesudah pada tugas yang tidak dilatih.
- **Parameter terlatih**: parameter yang menerima gradien dan update optimizer; pada LoRA hanya A dan B (plus modul di `modules_to_save`).

Istilah tambahan (tidak dimiliki modul lain):
- **NF4**: *4-bit NormalFloat*; 16 nilai dari kuantil N(0, 1) yang dinormalisasi ke [−1, 1], dipakai sebagai tabel pencarian, bukan format floating point.
- **Double quantization**: mengkuantisasi ulang konstanta kuantisasi (absmax per blok) ke FP8 untuk menghemat ±0,37 bit/parameter.
- **Paged optimizer**: state optimizer di unified memory yang bisa dipindah otomatis ke RAM CPU saat lonjakan memori GPU.
- **rsLoRA**: *rank-stabilized LoRA*; skala α/√r alih-alih α/r.
- **Intrinsic dimension**: jumlah dimensi minimum subruang tempat fine-tuning masih mencapai (mis.) 90% kinerja penuh.
- **Intruder dimension**: singular vector baru berperingkat tinggi yang muncul di bobot hasil LoRA tetapi tidak di full FT (Shuttleworth dkk.).
- **TIES-Merging**: merging tiga langkah: trim, pilih tanda, rata-rata disjoint.
- **DARE**: *drop and rescale*; buang acak delta dengan peluang p lalu skala sisanya 1/(1−p).
- **Fisher merging**: rata-rata bobot berbobot informasi Fisher; optimal di bawah aproksimasi kuadrat.
- **Model soup**: rata-rata bobot beberapa hasil fine-tuning dari base yang sama dengan hiperparameter berbeda.
- **Merge adapter**: melebur \(sBA\) ke W (`merge_and_unload`), sehingga model kembali berarsitektur base tanpa latensi tambahan.
- **Campuran data (replay)**: menyisipkan sebagian data lama ke batch fine-tuning untuk menahan lupa.

## 15. Catatan ketidakpastian & koreksi

**Koreksi terhadap spesifikasi modul.**
1. *`lab-lora-live`, "rank besar … lebih mudah melupakan".* Smoke test mainan R23 (5 seed) hanya mendukung sebagian: di awal (langkah 25–50) rank besar memang belajar dan lupa lebih cepat, tetapi setelah 300 langkah semua rank dan full FT lupa serupa (acc A 0,69–0,76, simpangan baku sampai 0,14). Faktor yang jelas berpengaruh adalah campuran data lama (acc A 0,984). Usul: teks "yang harus disadari" diubah seperti §7.5 dan ditambah kontrol "campuran data lama". Klaim "LoRA learns less and forgets less" tetap boleh dikutip dari Biderman dkk. (LLM nyata, dibandingkan pada target yang sama).
2. *Tujuan 8 dan `s-praktik-2026`, "fine-tuning mandiri di API vendor besar sudah ditutup atau tidak tersedia untuk model terbaru".* Benar untuk OpenAI (ditutup 15 Des 2026). Untuk Google tidak "ditutup": supervised tuning masih tersedia di platform cloud untuk Gemini 2.5 dan 3.x Flash/Flash-Lite, hanya tidak untuk Gemini 4. Anthropic: hanya Claude 3 Haiku via Bedrock. Kalimat halaman sebaiknya: "ditutup (OpenAI) atau tidak tersedia untuk model terbaru (Google, Anthropic)". Juga ada API fine-tuning terkelola berbasis LoRA untuk model terbuka (Tinker), jadi "berlaku untuk model terbuka" mencakup layanan semacam itu.
3. *Kartu fungsi `peft.PeftModel.merge_and_unload`.* Metode ini tidak didefinisikan di kelas `PeftModel` (`hasattr` False); dipanggil lewat `__getattr__` ke `LoraModel.merge_and_unload`. Nama kartu boleh tetap, tetapi isinya harus menyebut ini.
4. *Pramuka S3 §3.2* menyebut parameter `LoraConfig` "relevan untuk M21" (penomoran lama; kini M23) dan daftarnya belum memuat `astra_config`, `velora_config`, `monteclora_config`, `kasa_config`, `arrow_config`, `qalora_group_size`, `runtime_config`, `megatron_config`, serta opsi inisialisasi `'mica'`, `'nora'`, `'astra'`, `'orthogonal'` yang ada di peft 0.22.0 terpasang.
5. *Spesifikasi menyebut `stories260k` "untuk contoh matriks".* Tidak ada pasangan fine-tune publik untuk model 260K, jadi aset ini dipakai sebagai pembanding spektrum **bobot** (bukan selisih) dan untuk SVD live di browser.

**Ketidakpastian.**
- Kartu SmolLM2-135M-Instruct mencantumkan `base_model` SmolLM2-135M, tetapi dari luar tidak bisa dipastikan bahwa SFT dimulai dari checkpoint yang identik bit per bit dengan rilis base; bila tidak, sebagian ΔW mencerminkan perbedaan pretraining dan rank-nya terlalu tinggi. (belum terverifikasi)
- Uji fungsional memakai 6 prompt dan ≤ 40 token jawaban; angka KL bersifat ilustratif.
- Klaim penutupan Claude 3 Haiku di Bedrock (hasil pencarian menyebut end-of-life 10 Sep 2026) belum dicek di halaman lifecycle resmi; tabel fine-tuning Bedrock yang dibuka 24 Des 2026 masih mencantumkannya. (belum terverifikasi)
- Daftar model untuk reinforcement tuning Google dan status layanan fine-tuning Mistral yang non-legacy (bila ada) belum dicek.
- "48 GB" di QLoRA paper: tidak jelas GB desimal atau GiB; hitungan kita 44,01 GiB (47,3 GB) tanpa aktivasi dengan adapter fp32.
- Tafsir bahwa "> 780 GB" berasal dari 12 byte/parameter adalah hitungan kita, bukan rincian dari paper.
- QLoRA paper tidak konsisten soal dropout (0,1 untuk ≤ 13B di setup training vs "0.05 useful for small models" di Lampiran A).
- Blog Thinking Machines menulis jumlah parameter LoRA Llama-3.1-8B "mlp, rank=256: 0.49B; attn, rank=256: 0.25B"; rumus r(d_in + d_out) kita memberi 0,453B dan 0,218B. Penyebab selisih tidak diketahui; jangan kutip angka blog itu.
- Klaim efisiensi komputasi LoRA di blog Thinking Machines (beredar sebagai "±67% compute") tidak dibaca langsung; tidak dipakai.
- Status "torchtune tidak dirawat" (pramuka S3) belum dicek di README; yang terverifikasi hanya rilis PyPI terakhir 0.6.1 (7 Apr 2025) dan repo pindah ke `meta-pytorch/torchtune`.
- Venue konferensi paper (ICLR, NeurIPS, ICML) sengaja tidak ditulis karena tidak dicek.
- Aktivasi di `lab-memori-peft` memakai pendekatan kasar 32·s·b·d per lapis (gaya GPT, R16); untuk SwiGLU dan GQA angka sebenarnya berbeda.
- Nama lama "Vertex AI" untuk platform Google tidak tertulis di halaman supervised tuning yang dibuka verifikator (24 Des 2026). (belum terverifikasi)
- Apakah "Helium" termasuk keluarga Gemini 4 tidak jelas: URL-nya (`gemini-helium`, `gemini/helium`) tanpa awalan `4-`, berbeda dari Neon, Hydrogen, Carbon, Argon. Halaman modul cukup menulis "model terbaru (Gemini 4) tidak ada di daftar tuning", tanpa daftar nama. (belum terverifikasi)
- Angka Tabel 5 dan Tabel 6 paper LoRA tidak dicocokkan ulang satu per satu oleh verifikator (pencarian teks ar5iv tidak menemukan tabelnya); angka lain di §4.1–§4.2 paper itu sudah dicek.
- Simulasi Adam ‖Δh‖ di §2.4 tidak dijalankan ulang; angkanya konsisten secara internal (deret α/√r = deret α/r × √r).
- Vektor uji TIES preset 1 dan 3 pada d = 0,5 bergantung pada cara memecah nilai |τ| yang seri di batas trim (lihat §7.4 dan `tv_merging._catatan_ties`).

### Log verifikasi (24 December 2026)

Verifikator independen. Alat: introspeksi venv, Python/numpy (hitung ulang), arXiv API, ar5iv, PyPI JSON, GitHub API, Hugging Face API, `tools/fetch-text.mjs`, `tools/yt-verify.mjs`. Skrip: `.work/scratch/verifikasi-M23/`.

| # | Klaim | Verdict | Sumber | Perubahan |
|---|---|---|---|---|
| 1 | Versi terpasang: peft 0.22.0, transformers 5.27.1, torch 2.16.0+cpu, accelerate 1.16.0, trl 1.20.0, safetensors 0.8.0, huggingface_hub 2.8.0; bitsandbytes tidak terpasang | benar | introspeksi venv | — |
| 2 | Default `LoraConfig` (r 8, lora_alpha 8, dropout 0.0, bias 'none', init True) dan semua field baru yang didaftar §4.5 | benar | `dataclasses.fields(LoraConfig)` | — |
| 3 | Signature `get_peft_model` | benar | `inspect.signature` | — |
| 4 | Signature `PeftModel.from_pretrained` (is_trainable=False, key_mapping, strict_adapter_check) | benar | `inspect.signature` | — |
| 5 | `hasattr(PeftModel, "merge_and_unload")` False; signature `LoraModel.merge_and_unload` | benar | introspeksi | — |
| 6 | `BitsAndBytesConfig`: default 'fp4', compute_dtype None, double_quant False | benar | `inspect.signature` (transformers 5.27.1) | — |
| 7 | `prepare_model_for_kbit_training` (gradient_checkpointing_kwargs keyword-only) | benar | `inspect.signature` | — |
| 8 | 46 anggota `PeftType` (terakhir PACA); opsi `init_lora_weights`; init kaiming a=√5, 'gaussian' std 1/r; rsLoRA √r | benar | introspeksi + `inspect.getsource` | — |
| 9 | `add_weighted_adapter`: 11 combination_type, default 'svd', `majority_sign_method` | benar | `inspect.signature` | — |
| 10 | Jumlah parameter Llama-3.1-8B (8.030.261.248), Qwen3-8B, Qwen3-0.6B, SmolLM2-135M; tabel LoRA r 8/16/64; Latihan 1 | benar | hitung ulang Python dari config | — |
| 11 | Tabel memori tiga metode (6 baris) dan vektor uji `lab-memori-peft` 1–6 | benar | hitung ulang Python | — |
| 12 | 65B × 12 B = 783,4 GB, × 16 B = 1.044,6 GB; double quantization 0,127 / hemat 0,373 bit | benar | Python + QLoRA §3 | — |
| 13 | Contoh blok NF4 (indeks, dekuantisasi, galat) | **salah sebagian**: galat maksimum 0,05 ada di 0,37 → 0,42, bukan di 0,21 → 0,1851 (0,025); "indeks × 0,42" seharusnya "NF4[indeks] × 0,42" | numpy + tabel NF4 bitsandbytes | §2.5 diperbaiki |
| 14 | Vektor uji TIES d = 0,5: preset 1 (0,1024 / 1,5164) dan preset 3 (0,022 / 3,1147) | **tidak cocok dengan algoritma tertulis** ("top-round(d·12)"): angka itu hanya keluar bila nilai seri di batas ikut disimpan; top-k ketat → 0,1424 / 1,4364 dan 0,0736 / 3,0391 | numpy, tiga aturan pemecah seri | algoritma, vektor uji 1 dan 3, kasus tepi §7.4 dan §2.7 diperjelas; `_catatan_ties` di sidecar |
| 15 | Vektor uji `lab-merging` lain (base, rata-rata, TA, Fisher, TIES preset 4, panel LoRA), 7/12 konflik, tanda terpilih | benar | numpy | — |
| 16 | `tv_lora_layer` (y₀, loss 24,5, ∂L/∂B, langkah SGD, loss 19,845, ∂L/∂A) dan `tv_delta_w_3d` no. 5 | benar | hitung manual | — |
| 17 | Rentang galat rank-16 (lapis 15–29: 0,80–0,95; acak 0,90–0,97; lapis 7–29: 63–95%) dan 0,4–4,9% elemen tak berubah | benar | sidecar `ringkasan` | — |
| 18 | SmolLM2-135M / -Instruct: Apache-2.0, revisi 93efa2f… / 12fd25f…, base_model | benar | Hugging Face API | — |
| 19 | Offset byte `stories260K.bin` (wq 132.380, wk 214.300, w1 379.420, w2 599.580) | benar (konsisten dengan format llama2.c: dim 64, hidden 172, 5 lapis, 8 head, 4 KV head, vocab 512) | hitung ulang offset | — |
| 20 | arXiv ID, judul, penulis, tahun 17 paper; versi LoRA v2 16 Okt 2021, DoRA v6 9 Jul 2024, Shuttleworth v3 22 Okt 2025, Luo v5 5 Jan 2025 | benar | arXiv API | judul model soups dilengkapi |
| 21 | Kutipan abstrak: Aghajanyan (200 parameter, 90% MRPC), Houlsby (0,4%, 3,6%), Biderman (10–100×, ±100K, 20B), DARE (0,002; 90–99%), rsLoRA, Gekhman, Kirkpatrick, Wortsman, Ilharco, DoRA, Luo | benar | arXiv API | — |
| 22 | LoRA paper: 1,2 TB → 350 GB; 35 MB; 354 GB vs 35 TB; 25% lebih cepat; init Gaussian/nol; catatan kaki 6 | benar | ar5iv 2106.09685 | — |
| 23 | QLoRA: > 780 GB, < 48 GB, 567 MB / 26 MB, dropout 0,1 / 0,05 + Lampiran A, LR 2e-4, FP4 ±1 poin, 97,8% / 12 jam, 99,3% / 24 jam, semua lapis linear | benar | ar5iv 2305.14314 | — |
| 24 | OpenAI: tutup 15 Des 2026 (rencana awal 6 Jan 2027), tahap 7 Mei dan 2 Jul 2026, inferensi tetap, riwayat job hilang | benar | developers.openai.com/api/docs/deprecations.md | — |
| 25 | Google: 7 model supervised tuning, "Last updated 2026-12-23 UTC" | benar | halaman supervised-tuning | — |
| 26 | Google: "Gemini 4 (Carbon, Neon, Helium, Hydrogen)"; "dulu Vertex AI" | **tidak lengkap**: navigasi juga memuat Argon (`gemini-4-argon`), Helium tanpa awalan `4-`; "dulu Vertex AI" tidak tertulis (tidak terverifikasi) | halaman yang sama | §2.9 diperbaiki; butir baru di atas |
| 27 | Bedrock: satu-satunya model Anthropic yang bisa di-fine-tune = Claude 3 Haiku (us-west-2) | benar | docs.aws.amazon.com custom-model-fine-tuning | — |
| 28 | Mistral: "Fine-tuning API (legacy)" di Deprecated features | benar | docs.mistral.ai/resources/deprecated | — |
| 29 | Thinking Machines (29 Sep 2025, John Schulman): "Optimal LR is 10 times higher for LoRA", LR "approximately independent of rank", berubah < 2× antara rank 4 dan 512, kutipan "terabit", penalti batch besar, RL rank kecil | benar | thinkingmachines.ai/blog/lora | — |
| 30 | Tinker: 1 Okt 2025, "a flexible API for fine-tuning language models", Qwen-235B-A22B | benar | thinkingmachines.ai/news/announcing-tinker | — |
| 31 | PyPI: peft 0.22.0 (19 Nov 2026), trl 1.20.0 (9 Des), bitsandbytes 0.51.0 (11 Des, MIT), unsloth 2026.12.15 (23 Des), axolotl 0.22.0 (14 Des, Python ≥ 3.12), llamafactory 0.9.5 (30 Mei 2026), mergekit 0.1.5 (20 Okt 2026, LGPL-3.0-only), torchtune 0.6.1 (7 Apr 2025) | benar | PyPI JSON | — |
| 32 | GitHub: axolotl Apache-2.0, unsloth ±85 ribu bintang (85.072), LlamaFactory aktif, `meta-pytorch/torchtune` BSD-3, tinker-cookbook Apache-2.0 | benar | GitHub API | — |
| 33 | 8 ID video (6 terpilih + 2 cadangan): judul, kanal, durasi, tanggal, chapter | benar (ok, playable, embeddable) | `tools/yt-verify.mjs` | — |

### Fakta lintas modul
- peft 0.22.0 `LoraConfig` default: r 8, lora_alpha 8, lora_dropout 0.0, bias 'none', init_lora_weights True (A kaiming_uniform a=√5, B nol); skala α/r atau α/√r bila use_rslora — introspeksi [mesin], 2026-12-24
- peft 0.22.0: `hasattr(PeftModel, "merge_and_unload")` False; dipanggil lewat `__getattr__` ke `LoraModel.merge_and_unload(progressbar=False, safe_merge=False, adapter_names=None)`, tidak in-place — introspeksi [mesin], 2026-12-24
- transformers 5.27.1 `BitsAndBytesConfig` default `bnb_4bit_quant_type='fp4'`, `bnb_4bit_compute_dtype=None` (float32), `bnb_4bit_use_double_quant=False` — introspeksi [mesin], 2026-12-24
- peft 0.22.0 `prepare_model_for_kbit_training(model, use_gradient_checkpointing=True, activation_checkpointing_kwargs=None, auto_clear_cache=True, *, gradient_checkpointing_kwargs=None)`; argumen terakhir deprecated, dihapus di PEFT v1.2 — introspeksi [mesin], 2026-12-24
- peft 0.22.0 `get_peft_model(..., autocast_adapter_dtype=True)` meng-upcast adapter bf16/fp16 ke fp32; `PeftModel.from_pretrained` default `is_trainable=False` — introspeksi + smoke [mesin], 2026-12-24
- SmolLM2-135M + LoRA r 8 di 7 proyeksi: 2.442.240 parameter terlatih; `adapter_model.safetensors` 9.823.216 byte (fp32); peft "trainable%" membagi dengan base + adapter (1,7832%) — smoke [mesin], 2026-12-24
- LoRA r 16 semua linear: Llama-3.1-8B 41.943.040 (0,522%), Qwen3-8B 43.646.976 (0,533%), Qwen3-0.6B 10.092.544, SmolLM2-135M 4.884.480 — hitungan dari config, 2026-12-24
- Memori tanpa aktivasi Llama-3.1-8B: full (16 B/param) 119,66 GiB, LoRA r16 15,58 GiB, QLoRA r16 5,94 GiB; LLaMA-65B (65.285.660.672 param): full 972,83 GiB, QLoRA r64 44,01 GiB; 12 B/param = 783,4 GB cocok "> 780 GB" QLoRA — hitungan, 2026-12-24
- QLoRA: NF4 blok 64 + konstanta FP8 blok 256; double quantization 0,5 → 0,127 bit/param (hemat 0,373); r 64, α 16, semua linear, dropout 0,1 (≤ 13B) / 0,05 (33B, 65B), LR 2e-4 (7B/13B) — arXiv 2305.14314, 2026-12-24
- LoRA paper: GPT-3 175B VRAM training 1,2 TB → 350 GB; checkpoint r 4 (q, v) 350 GB → 35 MB; 100 model 354 GB vs 35 TB; training 25% lebih cepat; A Gaussian, B nol, skala α/r — arXiv 2106.09685, 2026-12-24
- Selisih SmolLM2-135M → Instruct (35 matriks): galat rank-16 0,80–0,95 di lapis 15–29 vs 0,36–0,46 untuk q/v lapis 0; matriks acak 0,90–0,97 — dijalankan [mesin], 2026-12-24
- Mengganti ΔW SmolLM2 (210 matriks) dengan rank-r: KL ke instruct 0,966 (r 0) → 0,371 (r 16) → 0,150 (r 64) → 0,021 (r 256) nat/token — inferensi CPU [mesin], 2026-12-24
- Thinking Machines "LoRA Without Regret" (29 Sep 2025): LR optimal LoRA ±10× full FT; LoRA di semua lapis (terutama MLP/MoE); RL setara bahkan rank kecil — thinkingmachines.ai/blog/lora, 2026-12-24
- Biderman dkk. 2024: full fine-tuning mempelajari perturbasi berrank 10–100× konfigurasi LoRA tipikal — arXiv 2405.09673, 2026-12-24
- OpenAI menutup self-serve fine-tuning API dan tab Fine-tuning pada 15 Des 2026 (rencana awal 6 Jan 2027); 7 Mei 2026 dan 2 Jul 2026 pembatasan bertahap — developers.openai.com/api/docs/deprecations, 2026-12-24
- Google supervised tuning (diperbarui 2026-12-23): Gemini 3.8 Flash, 3.5 Flash-Lite, 3.5 Flash, 3.1 Flash-Lite, 2.5 Pro, 2.5 Flash-Lite, 2.5 Flash; tidak ada Gemini 4 — docs.cloud.google.com, 2026-12-24
- Amazon Bedrock: satu-satunya model Anthropic di tabel fine-tuning adalah Claude 3 Haiku (us-west-2) — docs.aws.amazon.com, 2026-12-24
- Tinker (Thinking Machines) diluncurkan 1 Okt 2025: API fine-tuning model open-weight berbasis LoRA — thinkingmachines.ai, 2026-12-24
- Toolkit: unsloth 2026.12.15 (2026-12-23, Apache-2.0), axolotl 0.22.0 (2026-12-14), llamafactory 0.9.5 (2026-05-30), mergekit 0.1.5 (2026-10-20, LGPL-3.0-only), torchtune 0.6.1 (2025-04-07; repo meta-pytorch/torchtune), bitsandbytes 0.51.0 (MIT) — PyPI JSON + GitHub API, 2026-12-24
- peft 0.22.0 `add_weighted_adapter` combination_type default 'svd'; varian non-svd (`linear`, `ties`, `dare_*`, `magnitude_prune`) menggabungkan A dan B terpisah dengan bobot √|w·s| sehingga muncul suku silang — kode sumber [mesin], 2026-12-24
- Tabel NF4 bitsandbytes: −1; −0,6962; −0,5251; −0,3949; −0,2844; −0,1848; −0,0911; 0; 0,0796; 0,1609; 0,2461; 0,3379; 0,4407; 0,5626; 0,7230; 1 — bitsandbytes functional.py, 2026-12-24
