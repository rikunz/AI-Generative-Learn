# R00 — Orientasi, Peta Jalan & Setup
> Riset swarm • Tanggal: 2026-12-24 • Modul: modules/m00-orientasi/ • Status: final

## 0. Ringkasan untuk builder

1. **Peta kursus dalam angka (dihitung dari `_swarm/modules.json` dan `_course.json`, 2026-12-24):** 9 bagian, 47 modul (M00–M46), 6 jalur. Jalur Full 47 modul = 7.890 menit (±131,5 jam; MODULES.md membulatkannya menjadi 132 jam). Inti 19 modul = 3.135 menit (±52 jam), LLM Researcher 31 modul = 5.280 menit (88 jam), LLM Application Engineer 22 modul = 3.630 menit (±60,5 jam), Multimodal 17 modul = 2.715 menit (±45 jam), Inference & Infra 17 modul = 2.970 menit (±49,5 jam). Jumlah modul per bagian: I 6, II 4, III 4, IV 8, V 4, VI 8, VII 4, VIII 2, IX 7.
2. **Gambar induk G3 (peta anatomi LLM)** dipakai ulang di 47 modul. Urutannya wajib persis seperti MEDIA-PLAN §3: `teks → tokenizer → ID → embedding (+ posisi) → [blok × L: norm → mixer urutan → + → norm → FFN/MoE → +] → norm akhir → unembedding → logit → sampling → token`, dikelilingi tiga lingkar: training, inferensi, pemakaian. §8 mengusulkan id segmen tetap (`seg-tokenizer`, `seg-embedding`, …) supaya penanda "kamu di sini" di modul lain cukup menyebut id.
3. **Aha moment 1 — "Luna" adalah tier terhemat, bukan model terkuat.** Halaman model OpenAI (dibaca 2026-12-24): "GPT-6.3 Astra, our flagship model …", "GPT-6.2 Sol to balance intelligence and cost, or GPT-6 Luna for cost-sensitive, high-volume workloads". Harga resmi GPT-6 Luna $0,10 / $0,50 per 1 juta token input/output, GPT-6.3 Astra $8 / $40 (80 kali lipat).
4. **Aha moment 2 — arti tier itu relatif terhadap lineup saat itu.** Di daftar model OpenAI, "GPT-5.6 Sol" masih berlabel "GPT-5.6 flagship model for complex professional work"; sejak GPT-6, Astra berada di atas Sol. Nama tier tidak membawa peringkat mutlak; pembaca harus melihat lineup dan tanggalnya.
5. **Aha moment 3 — nama model terbuka memuat angka, tetapi angkanya punya konvensi berbeda.** `Qwen4-35B-A3B` = total 35B, aktif 3B; `Mistral-Large-4-1T-A52B` = aktif 52B *termasuk* embedding dan layer keluaran (README: 49B aktif per token); `Llama-4-Maverick-17B-128E` = 17B aktif + 128 expert (total tidak di nama; metadata HF 401,6 miliar); `gemma-4-E4B` bukan total (metadata HF ±8,0 miliar); `gpt-oss-120b` = 117B menurut README; `DeepSeek-V4.1-Flash` berukuran 763,2 miliar parameter menurut metadata safetensors HF — "Flash" bukan berarti kecil. Pelajaran: nama hanya petunjuk; angka resmi ada di model card dan `config.json` (diajarkan penuh di M20).
6. **Prinsip kalkulator memori (aturan praktis, rincian di M17 dan M38):** memori bobot mengikuti parameter **total**, compute per token mengikuti parameter **aktif**. Contoh terhitung: gpt-oss-120b 4-bit butuh ±58,5 GB hanya untuk bobot (tidak muat di RAM 16 GB, muat di GPU 80 GB, sejalan dengan klaim README "fits into a single 80GB GPU"), padahal compute-nya setara model dense ±5,1B.
7. **Model tertutup:** arsitektur, jumlah parameter, dan compute training **tidak dipublikasikan**. Lab Pembaca Nama Model wajib menampilkan "tidak dipublikasikan" untuk kolom ukuran model tertutup, bukan tebakan. Yang resmi hanya ID, tier, konteks, output maksimum, knowledge cutoff, harga, dan tanggal rilis.
8. **Seluruh kursus bisa diikuti di CPU.** Bukti nyata di mesin pembuat: `project/check_env.py` keluar 0 dengan torch 2.16.0+cpu, transformers 5.27.1, RAM 15,7 GiB, `torch.cuda.is_available()` = `False`. Nilai `False` itu normal, bukan error.
9. **Perubahan API yang mematahkan tutorial lama (semua dicek di venv kursus):** `huggingface-cli` → `hf` (huggingface_hub 1.0, 2025-10-27); transformers v5 (2026-01-26): hanya PyTorch, `torch_dtype` → `dtype`, `encode_plus` hilang, `apply_chat_template` mengembalikan `BatchEncoding`, `transformers.AdamW` hilang, `evaluation_strategy` → `eval_strategy`; torch 2.16 (2026-12-17) menghapus `torch.jit.script/trace`; `torch.load` menolak objek Python sembarang secara default; datasets 4.0 menghapus dataset script dan `trust_remote_code`.
10. **Peta tool viewer (18 tool, sidecar `katalog_tool_viewer`):** versi, lisensi, dan aktivitas dibaca dari PyPI dan GitHub hari ini; status dihitung dengan aturan praktis yang tertulis. 13 aktif, 5 "terawat (rilis jarang)": torchinfo (rilis terakhir 2023-05-14), torchview, BertViz, CircuitsVis, LIT. Pesan inti: tool banyak, tetapi tidak ada yang menghubungkan angka bobot → geometri → fungsi; itulah yang dibangun lab kursus.
11. **TransformerLens 4.5.0 bentrok dengan transformers 5.27.1** (meminta `<5.24`), jadi tidak ada di venv bersama. Peta tool harus jujur soal ini; M41 memakai venv terpisah.
12. **Membaca paper (Keshav 2007, ACM SIGCOMM CCR 37(3):83–84):** putaran 1 ±5–10 menit → jawab lima C (Category, Context, Correctness, Contributions, Clarity); putaran 2 sampai ±1 jam; putaran 3 ±4–5 jam untuk pemula, ±1 jam untuk pembaca berpengalaman, dengan "virtually re-implement". Contoh kerja: Shazeer 2020 *GLU Variants Improve Transformer* (arXiv 2002.05202, 5 halaman) — hitungan kunci: FFN biasa 2·768·3072 = 4.718.592 parameter = varian GLU 3·768·2048 = 4.718.592.
13. **Empat label tingkat verifikasi** (`[dijalankan]`, `[smoke]`, `[introspeksi]`, `[tidak dijalankan: alasan]`) diajarkan di sini, sebab muncul di setiap blok kode kursus. Training tidak dijalankan karena mesin pembuat tanpa GPU; angka training selalu dikutip dari sumber.
14. **Lab paling bernilai:** "Muat di Mesinku?" (kalkulator nyata dengan 7 vektor uji) dan "Pembaca Nama Model" (pengurai berbasis aturan + tabel bersumber, 18 vektor uji). Keduanya punya algoritma persis di §7 dan data di sidecar.
15. **Jebakan terbesar builder:** menyalin nama model dari ingatan; menulis `pip install torch` untuk Linux CPU (yang menarik wheel CUDA 547,2 MB = 521,8 MiB + paket runtime CUDA 13.2); membandingkan versi sebagai string (`"5.27.1" < "5.3"` bernilai `True`); mencampur GB dan GiB (check_env memakai 2^30 tetapi berlabel "GB"); merekomendasikan Python 3.11 padahal numpy 2.5.5 dan scikit-learn 1.10.0 yang dipin kursus butuh Python ≥ 3.12.
16. **Sidecar `research/data/R00-orientasi.json`** (69 kB, semua dataset ber-`_sumber` dan `_tanggal`): `toolchain`, `katalog_tool_viewer`, `tabel_nama_model`, `graf_konsep` (53 simpul, 91 garis, DAG terverifikasi), `matriks_setup` (10 baris), `kurikulum_pembanding`, `vektor_uji`.
17. **Batas cakupan:** lanskap lengkap milik M01; kalkulator memori rinci milik M17/M38; harga dan pemilihan model milik M45; istilah "Context window" milik M13, "Knowledge cutoff" milik M01, "Lisensi model" milik M20. Di M00 cukup 1–2 kalimat + tautan.

## 1. Urutan pengajaran yang direkomendasikan

Total 90 menit (spesifikasi). Urutan mengikuti outline spesifikasi; tidak ada anchor wajib yang dihapus. Satu tambahan kecil: kotak "Cara memakai halaman ini" di awal `s-peta-kursus` (30 detik baca), karena M00 adalah halaman pertama yang dibuka pembaca.

| # | Anchor | Isi | Lab / gambar | Menit |
|---|---|---|---|---|
| 1 | `s-peta-kursus` | Apa yang dikuasai setelah jalur Full (6 tujuan akhir CURRICULUM §1); 9 bagian; 6 jalur dengan jumlah modul dan menit; prasyarat (Python, matematika SMA); cara memilih jalur | G1, **`lab-peta-konsep-3d`** (pilih jalur → rute menyala) | 12 |
| 2 | `s-siklus-hidup` | Data → tokenizer → pretraining → post-training → evaluasi → kompresi → serving → produk dan agent; nomor modul tiap tahap; training vs inference; pretraining vs post-training | G2 | 10 |
| 3 | `s-peta-anatomi` | Satu gambar: token → embedding → blok × L → logit → sampling; shape `(B, T)` → `(B, T, d)` → `(B, T, V)`; contoh angka GPT-2 small; cara membaca penanda "kamu di sini" | G3 (gambar induk) | 10 |
| 4 | `s-nama-model` | Membaca nama dan tier 2026: tiga vendor tertutup, notasi `…T-A…B` model terbuka, parameter aktif, open-weight vs tertutup, lisensi beragam, model card vs system card, sumber fakta resmi | G4, **`lab-pembaca-nama-model`**, **`lab-muat-di-mesinku`** | 15 |
| 5 | `s-toolchain` | Versi stabil per 2026-12-24; perubahan API yang mematahkan tutorial lama; cara membaca versi dengan benar | tabel dari sidecar `toolchain` | 8 |
| 6 | `s-setup` | Virtual environment; uv vs pip; jalur Windows/Linux/macOS × CPU/GPU; `HF_HOME`; verifikasi dengan `check_env.py` | **`lab-perintah-setup`** | 12 |
| 7 | `s-tool-viewer` | Ingin melihat apa → tool apa → modul mana; status dan lisensi; apa yang tidak ditunjukkan tool mana pun | **`lab-peta-tool-viewer`** | 10 |
| 8 | `s-baca-paper` | Metode tiga putaran Keshav + lima C; contoh kerja *GLU Variants Improve Transformer* | G6 | 8 |
| 9 | `s-cara-belajar` | Lab, kuis, progres; empat label tingkat verifikasi; mengapa training tidak dijalankan; proyek `llm_mini`; rekomendasi video | G5, kuis | 5 |

Alasan urutan: `s-nama-model` diletakkan sebelum setup supaya kalkulator memori ("muat di mesinku?") memotivasi jalur CPU. `s-tool-viewer` sesudah setup karena beberapa tool (Netron, torchinfo) bisa langsung dicoba di venv yang baru dibuat.

## 2. Penjelasan konsep inti

### 2.1 Peta kursus: sembilan bagian dan enam jalur (`s-peta-kursus`)

**Intuisi.** Kursus ini seperti mendaki dari kaki gunung: dari vektor dan peluang (yang bisa dihitung tangan), naik ke Transformer, lalu ke model triliunan parameter, multimodal, dan praktik industri. Setiap modul memakai modul sebelumnya, jadi peta prasyarat penting.

**Definisi.** Kursus = 47 modul dalam 9 bagian (CURRICULUM §3). Jalur = himpunan modul yang dipilih untuk tujuan tertentu (`_course.json`). Satu modul selalu punya satu pemilik untuk setiap istilah dan kartu fungsi (prinsip "satu fakta, satu tempat").

**Angka (dihitung dengan Python dari `modules.json`, [dijalankan]):**

| Jalur (id) | Modul | Menit | ≈ jam | Untuk siapa |
|---|---|---|---|---|
| Full (`full`) | 47 | 7.890 | 131,5 | ingin siap riset dan industri |
| Inti (`inti`) | 19 | 3.135 | 52,3 | pemula: dari nol sampai GPT, pretraining, chat, decoding |
| LLM Researcher (`peneliti`) | 31 | 5.280 | 88 | membangun dan membedah model |
| LLM Application Engineer (`aplikasi`) | 22 | 3.630 | 60,5 | membangun produk di atas model |
| Multimodal (`multimodal`) | 17 | 2.715 | 45,3 | VLM, audio, generasi, world model |
| Inference & Infra Engineer (`infra`) | 17 | 2.970 | 49,5 | efisiensi, serving, biaya |

**Cara memilih jalur (aturan praktis kursus).** Bila tujuanmu memahami cara kerja LLM sampai bisa menulis GPT sendiri, mulai dari Inti. Bila tujuanmu produk (RAG, agent), ambil Application Engineer, tetapi jangan melewati M06 (token) dan M10 (attention), karena hampir semua keputusan biaya dan konteks bergantung pada keduanya. Jalur bisa diganti kapan saja; progres disimpan per modul.

**Prasyarat.** Python (fungsi, list, dict, kelas sederhana) dan matematika SMA (aljabar, fungsi, eksponen dan logaritma). Kalkulus dan aljabar linear diajarkan ulang dari awal di M02–M05.

**Miskonsepsi.** "Harus membaca semua modul berurutan." Tidak; jalur dirancang supaya prasyarat tetap terpenuhi. Yang tidak boleh dilewati hanya prasyarat yang tercantum di kepala tiap modul.

### 2.2 Siklus hidup sebuah LLM (`s-siklus-hidup`)

**Intuisi.** LLM tidak "jadi" dalam satu langkah. Ia seperti produk pabrik: bahan baku (teks) dibersihkan, dipotong menjadi satuan (token), "dicetak" menjadi model mentah (pretraining), dipoles menjadi asisten (post-training), diuji (evaluasi), dikecilkan (kompresi), lalu dikirim ke pengguna (serving) dan dipakai di produk dan agent.

**Definisi formal tiap tahap dan modul pembahasnya:**

| Tahap | Apa yang terjadi | Keluaran | Modul |
|---|---|---|---|
| Data | mengumpulkan, menyaring, mendeduplikasi triliunan token | korpus | M15 |
| Tokenizer | melatih kosakata subword (BPE) | tokenizer + vocab | M06 |
| Arsitektur | menyusun embedding, blok attention + FFN/MoE, unembedding | definisi model | M10–M13, M17–M21 |
| Pretraining | memprediksi token berikutnya pada korpus besar | base model | M14, M16 |
| Post-training | SFT, preferensi dan RL, reasoning | model chat/asisten | M22–M25 |
| Evaluasi | benchmark, statistik, juri model | angka kemampuan | M40 |
| Kompresi | kuantisasi, distilasi | model kecil/cepat | M38 |
| Serving | batching, KV cache, latensi, biaya | API/endpoint | M39 |
| Produk & agent | decoding, konteks, RAG, tool, agent, LLMOps | aplikasi | M26–M33, M45, M46 |
| Lintas tahap | interpretability, safety | pemahaman dan pengaman | M41–M43 |

**Training vs inference.** *Training* mengubah bobot model berdasarkan data (mahal, dilakukan sekali atau beberapa kali). *Inference* memakai bobot yang sudah jadi untuk menghasilkan keluaran (dilakukan setiap permintaan, bobot tidak berubah). *Pretraining* adalah training tahap pertama dengan objektif token berikutnya pada data mentah; *post-training* adalah semua training sesudahnya yang membentuk perilaku (mengikuti instruksi, preferensi, penalaran).

**Hitungan pengantar (aturan praktis, rincian di M16).** Untuk forward pass, compute per token ≈ 2N FLOP, dengan N = jumlah parameter yang dipakai per token (Kaplan dkk. 2020, arXiv 2001.08361; turunan lengkap di M16). Training (forward + backward) ≈ 6N FLOP per token. Contoh: model dense 1 miliar parameter yang dilatih pada 1 triliun token butuh ≈ 6 × 10⁹ × 10¹² = 6 × 10²¹ FLOP. Satu respons 1.000 token pada model yang sama butuh ≈ 2 × 10⁹ × 10³ = 2 × 10¹² FLOP, sembilan orde lebih kecil. Inilah sebabnya training hanya bisa dikerjakan lab besar, sedangkan inference model kecil bisa berjalan di laptop.

**Miskonsepsi.** "Model belajar dari percakapanku saat dipakai." Pada inference bobot tidak berubah; yang berubah hanya isi konteks. Pembaruan bobot terjadi hanya saat training ulang oleh pemilik model.

### 2.3 Peta anatomi LLM (`s-peta-anatomi`)

**Intuisi.** Semua LLM teks modern adalah "mesin penebak token berikutnya" dengan bentuk yang sama: teks dipotong menjadi ID, ID diubah menjadi vektor, vektor melewati tumpukan blok yang sama berulang kali, lalu diubah kembali menjadi skor untuk setiap kata di kosakata. Satu token dipilih, ditempel ke belakang, dan proses diulang.

**Definisi (urutan resmi kursus, MEDIA-PLAN §3).**
`teks → tokenizer → ID → embedding (+ posisi) → [blok × L: norm → mixer urutan → + → norm → FFN/MoE → +] → norm akhir → unembedding → logit → sampling → token`

**Rumus shape.** Dengan B = batch, T = panjang sekuens, d = dimensi model, V = ukuran kosakata, L = jumlah blok:
$$ \text{ID} \in \mathbb{Z}^{B\times T} \;\xrightarrow{\text{embedding}}\; X_0 \in \mathbb{R}^{B\times T\times d} \;\xrightarrow{\text{blok}_1..\text{blok}_L}\; X_L \in \mathbb{R}^{B\times T\times d} \;\xrightarrow{\text{unembedding}}\; \text{logit} \in \mathbb{R}^{B\times T\times V} $$
Untuk menebak token berikutnya hanya posisi terakhir yang dipakai: \( z = \text{logit}[b, T-1, :] \in \mathbb{R}^V \), lalu \( p = \mathrm{softmax}(z) \), dan satu token diambil dari \(p\). Token itu ditambahkan ke ID dan seluruh langkah diulang (autoregresif). Softmax diturunkan di M03; sampling di M26.

**Contoh angka (GPT-2 small, `config.json` resmi dibaca 2026-12-24: `n_layer` 12, `n_head` 12, `n_embd` 768, `n_positions` 1024, `vocab_size` 50257).** Prompt 6 token, B = 1:
- ID: shape `(1, 6)`;
- embedding token + posisi: `(1, 6, 768)`;
- setelah 12 blok: tetap `(1, 6, 768)` (blok tidak mengubah shape; inilah sebabnya residual stream bisa "ditambah");
- logit: `(1, 6, 50257)`; posisi terakhir: vektor 50.257 skor;
- softmax → 50.257 peluang yang jumlahnya 1 → ambil satu token.

**Teaser hitung parameter (diturunkan penuh di M12; [dijalankan]).** Per blok GPT-2 small: attention QKV 768·2304 + 2304 = 1.771.776; proyeksi keluaran 768·768 + 768 = 590.592; FFN naik 768·3072 + 3072 = 2.362.368; FFN turun 3072·768 + 768 = 2.360.064; dua LayerNorm 2·(768 + 768) = 3.072; total 7.087.872 per blok, × 12 = 85.054.464. Ditambah embedding token 50.257·768 = 38.597.376, embedding posisi 1024·768 = 786.432, dan LayerNorm akhir 1.536, totalnya **124.439.808**, sama dengan angka FACTS §3. Embedding menyumbang 31,65% parameter GPT-2 small; pada model besar porsinya jauh lebih kecil, sehingga hampir semua parameter berada di matriks blok (pesan M04).

**Cara membaca penanda "kamu di sini".** Setiap modul menampilkan versi kecil peta ini dengan satu atau beberapa segmen disorot (mis. M06 menyorot `tokenizer`, M10 menyorot `mixer urutan`, M19 menyorot `FFN/MoE`, M26 menyorot `sampling`). Tiga lingkar di sekitarnya menandai konteks: training (data, loss, optimizer, post-training), inferensi (KV cache, kuantisasi, serving), pemakaian (konteks, retrieval, tool, agent).

**Miskonsepsi.** "LLM menghasilkan seluruh jawaban sekaligus." Tidak: satu token per langkah, dan setiap langkah menjalankan seluruh tumpukan blok (dengan KV cache supaya tidak mengulang hitungan untuk token lama; M17).

### 2.4 Membaca nama dan tier model 2026 (`s-nama-model`)

**Intuisi.** Nama model seperti nama produk mobil: ada merek (vendor), seri (keluarga), tahun model (generasi), dan kelas (tier). Pada model terbuka, nama sering juga memuat "kapasitas mesin": jumlah parameter total dan aktif.

**Definisi.**
- *Keluarga*: GPT, Claude, Gemini, DeepSeek, Qwen, Kimi, GLM, Gemma, Mistral, Llama, gpt-oss.
- *Generasi*: angka versi (6.3, 5.6, V4.1, K3.1). Angka generasi bisa berbeda antar tier di keluarga yang sama: GPT-6.3 Astra, GPT-6.2 Sol, GPT-6.1 Terra, GPT-6 Luna berlaku bersamaan, karena tiap tier diperbarui pada jadwal sendiri.
- *Tier model*: kelas kemampuan–biaya dalam satu lineup. Tier ada karena kebutuhan berbeda: tugas sulit dan jarang vs tugas sederhana bervolume tinggi.
- *Parameter total vs aktif*: pada model dense semua parameter dipakai untuk setiap token. Pada Mixture of Experts (MoE) router memilih sebagian expert per token, sehingga parameter aktif per token jauh lebih kecil dari total (mekanisme di M19).

**Tiga vendor tertutup (dibaca dari dokumentasi resmi 2026-12-24):**

| Vendor | Pola nama → ID API | Tier dari teratas | Contoh |
|---|---|---|---|
| OpenAI | "GPT-<generasi> <Tier>" → `gpt-<generasi>-<tier>` | Astra (flagship) › Sol (keseimbangan) › Terra (cepat, efisien) › Luna (paling efisien, volume tinggi) | GPT-6.3 Astra `gpt-6.3-astra`; GPT-6 Luna `gpt-6-luna` |
| Anthropic | "Claude <Tier> <generasi>" → `claude-<tier>-<mayor>-<minor>` (titik menjadi tanda hubung) | Fable ($8/$40) › Opus ($4/$20) › Sonnet ($2/$10) › Haiku (mulai $0,10/$0,50); Mythos 5.2 ($8/$40, "limited availability"): "offers the same capabilities only to organizations verified through Anthropic’s verification programs" (halaman Fable 5.2) | Claude Opus 5.6 `claude-opus-5-6` |
| Google | "Gemini <Unsur>" → `gemini-4-<unsur>`, kecuali `gemini-helium` | Carbon (penalaran terkuat) › Neon (frontier, cepat) › Helium (volume tinggi; penerus `gemini-4-hydrogen`) | Gemini Carbon `gemini-4-carbon` |

Catatan baca: (a) harga Anthropic diurutkan dari tabel overview resmi; (b) `gemini-4-argon` sudah deprecated dan dialihkan ke `gemini-4-carbon`; (c) ID `gemini-helium` tidak memuat angka generasi walau termasuk lineup Gemini 4 di halaman resmi — contoh bagus bahwa pengurai nama butuh tabel, tidak cukup regex.

**Notasi model terbuka `…T-A…B` dan variannya:**

| Nama | Arti angka | Angka resmi | Metadata safetensors HF |
|---|---|---|---|
| `Qwen4-35B-A3B` | total 35B, aktif 3B | README: "35B with 3B activated, plus 20B n-gram embedding and 2B MTP" | 56,8 miliar (≈ 35 + 20 + 2) |
| `Qwen3.8-2.4T-A95B` | total 2,4T, aktif 95B | sesuai nama | 2.446,2 miliar |
| `Mistral-Large-4-1T-A52B` | total 1T, aktif 52B | README: "49 billion active parameters per token (52 billion including embeddings and output layers)" | tidak tersedia di API |
| `gemma-4-26B-A4B-it` | total 26B, aktif 4B, `-it` = instruction-tuned | README: ukuran "26B A4B" | 25,8 miliar |
| `gemma-4-E4B-it` | "E4B" bukan total | README: ukuran E2B, E4B, 12B, 26B A4B, 31B | ±8,0 miliar |
| `gpt-oss-120b` | ukuran dibulatkan | README: 117B parameter, 5,1B aktif | 116,8 miliar |
| `Llama-4-Maverick-17B-128E` | 17B aktif, 128 expert | — (README gated) | 401,6 miliar |
| `DeepSeek-V4-Pro-0813` | tier Pro, snapshot `0813` | arXiv 2606.19348: 1,6T (49B activated), konteks 1 juta token | 1.650,5 miliar |
| `DeepSeek-V4.1-Flash-1214` | tier Flash, snapshot `1214` | tidak ada di nama | 763,2 miliar |

**Rumus parameter aktif (pengantar; diturunkan di M19).** Untuk MoE dengan E expert yang di-route, k expert aktif per token, dan bagian bersama (embedding, attention, norm, shared expert):
$$ N_{\text{aktif}} \approx N_{\text{bersama}} + \frac{k}{E}\, N_{\text{expert}} , \qquad N_{\text{total}} = N_{\text{bersama}} + N_{\text{expert}} $$
Contoh angka mainan: \(N_{\text{bersama}} = 2\)B, \(N_{\text{expert}} = 96\)B, E = 64, k = 4 → \(N_{\text{aktif}} = 2 + 96 \cdot 4/64 = 8\)B, \(N_{\text{total}} = 98\)B. Memori perlu 98B parameter; compute per token setara model 8B. Angka mainan ini sengaja bukan model nyata.

**Implikasi (aturan praktis):** memori ∝ total, compute per token ∝ aktif. Untuk gpt-oss-120b: compute forward ≈ 2 × 5,1 × 10⁹ = 10,2 GFLOP per token, sedangkan model dense 117B butuh ≈ 234 GFLOP per token (±23 kali). Bobotnya tetap 117B parameter: ≈ 58,5 GB pada 4 bit.

**Open-weight vs tertutup dan lisensi.** *Model open-weight* = bobotnya bisa diunduh dan dijalankan sendiri. *Model tertutup* = hanya bisa diakses lewat API atau produk vendor; bobot, arsitektur, dan jumlah parameter tidak dipublikasikan. Open-weight tidak sama dengan bebas dipakai: lisensi dari repositori resmi (dibaca 2026-12-24) beragam — MIT (DeepSeek-V4), Apache-2.0 (Qwen4-35B-A3B, Qwen3.8-27B, Gemma 4, gpt-oss), lisensi khusus (Kimi K3.1 Pro `kimi-k3.1-pro`, Qwen3.8-2.4T-A95B `qwen3.8-max`, GLM-5.4 "other", MiniMax `minimax-community`, Mistral Large 4 "other"), dan Llama 4 `llama4` dengan gerbang persetujuan manual. Analisis isi lisensi milik M20 (istilah "Lisensi model").

**Di mana mencari fakta resmi.**
1. *Halaman model vendor* (ID, tier, konteks, output maksimum, knowledge cutoff, harga, snapshot): developers.openai.com/api/docs/models, platform.claude.com/docs/en/models/overview, ai.google.dev/gemini-api/docs/models.
2. *Model card*: dokumen yang menyertai model (biasanya model terbuka) — arsitektur ringkas, data, penggunaan yang dimaksud, keterbatasan, evaluasi, lisensi. Konsepnya dari Mitchell dkk. 2019, *Model Cards for Model Reporting* (arXiv 1810.03993).
3. *System card*: dokumen vendor untuk model atau sistem (sering model tertutup) yang berfokus pada evaluasi keselamatan, kemampuan berisiko, dan mitigasi; contoh indeks resmi: anthropic.com/system-cards.
4. *Laporan teknis* (arXiv): detail arsitektur dan training model terbuka, mis. DeepSeek-V4 (arXiv 2606.19348), Kimi K3 (arXiv 2607.24653).
5. *`config.json` dan metadata safetensors* di Hugging Face: angka yang bisa dihitung ulang (M20).

**Miskonsepsi.** "Model terbesar selalu pilihan terbaik." Tier ada justru karena volume, latensi, dan biaya berbeda; GPT-6 Luna 80 kali lebih murah per token daripada GPT-6.3 Astra menurut harga resmi. Pemilihan model dibahas di M45.

### 2.5 Toolchain dan perubahan API (`s-toolchain`)

**Intuisi.** Library LLM bergerak sangat cepat: transformers merilis 27 versi minor dari 5.0.0 (2026-01-26) sampai 5.27.1 (2026-12-11), rata-rata satu tiap ±12 hari; torch 10 versi minor dari 2.6.0 (2025-01-29) sampai 2.16.0 (2026-12-17), rata-rata tiap ±10 minggu (dihitung dari nomor versi dan tanggal PyPI). Tutorial 2023 sering gagal bukan karena konsepnya salah, tetapi karena nama fungsi berubah.

**Definisi.** *Versi* mengikuti pola MAYOR.MINOR.PATCH. Perubahan mayor (transformers 4 → 5, huggingface_hub 1 → 2) boleh mematahkan API. Versi paket di kursus ini dipin di `tools/requirements-venv.txt`.

**Cara membaca versi dengan benar ([dijalankan], lihat §4).** `torch.__version__` bertipe `TorchVersion` sehingga `torch.__version__ < "2.10"` dibandingkan secara semantik (hasil `False` untuk 2.16.0). Sebaliknya `transformers.__version__` adalah `str` biasa: perbandingan string `"5.27.1" < "5.3"` bernilai `True` karena karakter "2" < "3". Selalu pakai `packaging.version.Version`.

Tabel versi dan daftar perubahan lengkap ada di §4.6 (sumber lintas modul).

**Miskonsepsi.** "Tutorial 2023 masih bisa disalin apa adanya." Lihat §4.6: setidaknya delapan pola kode populer kini gagal (`huggingface-cli`, `torch_dtype=`, `encode_plus`, `transformers.AdamW`, `evaluation_strategy=`, `torch.jit.trace`, `load_metric`, `trust_remote_code=True` di `load_dataset`).

### 2.6 Setup lingkungan kerja (`s-setup`)

**Intuisi.** Setiap proyek Python butuh "kotak" sendiri berisi versi paket yang cocok, supaya proyek lain tidak terganggu. Kotak itu *virtual environment*.

**Definisi.** *Virtual environment* (venv) = folder berisi interpreter Python dan `site-packages` sendiri; paket yang dipasang di sana tidak menyentuh Python sistem. `uv venv` membuatnya; `uv pip install` memasang paket ke dalamnya. *Wheel* = berkas paket siap pasang (`.whl`) untuk kombinasi Python × OS × arsitektur tertentu. *Indeks paket* = server tempat wheel diambil (PyPI default; PyTorch punya indeks sendiri per akselerator, mis. `https://download.pytorch.org/whl/cpu`).

**Fakta wheel torch 2.16.0 (PyPI JSON, dibaca 2026-12-24):**

| Platform | Berkas cp312 | Ukuran (MB = 10⁶ byte; MiB = 2²⁰ byte) | Akselerator |
|---|---|---|---|
| Windows x86-64 | `torch-2.16.0-cp312-cp312-win_amd64.whl` | 132,2 MB (126,0 MiB) | CPU saja |
| Linux x86-64 | `torch-2.16.0-cp312-cp312-manylinux_2_28_x86_64.whl` | 547,2 MB (521,8 MiB) | CUDA; dependensi `cuda-toolkit==13.2.2`, `nvidia-cudnn-cu13`, dll. hanya di Linux |
| macOS arm64 | `torch-2.16.0-cp312-cp312-macosx_14_0_arm64.whl` | 125,0 MB (119,2 MiB) | CPU + MPS |

Akibatnya: di Windows `pip install torch` sudah CPU; di Linux tanpa GPU pakai `--index-url https://download.pytorch.org/whl/cpu` atau `uv pip install torch --torch-backend=cpu`. Indeks PyTorch yang memuat torch 2.16.0 cp312 (dicek 2026-12-24): `cpu` (Windows, Linux, macOS), `cu132` dan `cu135` (Windows, Linux), `xpu` (Windows, Linux); `cu130`, `rocm7.0`, `rocm7.2` tidak memuatnya.

**Versi Python yang disarankan: 3.12.** torch 2.16.0 meminta ≥ 3.11, tetapi numpy 2.5.5 meminta ≥ 3.12 (PyPI) dan pin kursus memakai numpy 2.5.5; venv mesin pembuat memakai Python 3.12.10.

**Langkah (jalur yang dijalankan di mesin pembuat, Windows + CPU + uv):** buat venv dengan `uv venv … --python 3.12`; pasang paket dengan `uv pip install --python <venv> -r tools/requirements-venv.txt`; set `HF_HOME` ke drive data; jalankan `python project/check_env.py` sampai mencetak `OK: pemeriksaan inti lolos.` dan keluar 0. Jalur lain di §7 (`lab-perintah-setup`) dan sidecar `matriks_setup`, berlabel "tidak dijalankan di mesin pembuat".

**`HF_HOME`.** Cache Hugging Face berada di `HF_HOME/hub` (introspeksi: `HF_HUB_CACHE = …\.work\cache\hf\hub`). Pindahkan ke drive yang lega sebelum mengunduh model; model 7B dalam bf16 sudah ±14–16 GB.

**Miskonsepsi.** "Butuh GPU mahal untuk mulai belajar." Semua lab kursus berjalan di browser atau CPU; model terbesar yang dijalankan kursus adalah model publik kecil untuk inferensi. Training ditulis sebagai kode dan dijelaskan, tidak dijalankan.

### 2.7 Peta tool viewer (`s-tool-viewer`)

**Intuisi.** Pertanyaan pemilik kursus "adakah tool untuk melihat isi model?" dijawab dengan peta: *ingin melihat apa* → *tool apa* → *modul mana yang mengajarkannya* → *apa yang tidak ditunjukkan tool mana pun*.

**Empat wilayah:**
1. **Struktur dan bobot:** Netron, Model Explorer, torchinfo, torchview, Treescope, TensorBoard (histogram).
2. **Attention dan atribusi:** BertViz, CircuitsVis, Captum, Inseq, LIT.
3. **Aktivasi, fitur, sirkuit:** TorchLens, TransformerLens, nnsight, SAELens, Neuronpedia, circuit-tracer.
4. **Ruang embedding:** TensorBoard Embedding Projector, Embedding Atlas, LIT.

Status, lisensi, versi, dan aktivitas tiap tool ada di sidecar `katalog_tool_viewer` (aturan status: aktif = commit ≤ 90 hari dan rilis ≤ 365 hari sebelum 2026-12-24; terawat = commit ≤ 365 hari; selain itu tidak aktif — aturan praktis kursus, bukan standar industri).

**Yang tidak ditunjukkan tool mana pun** (MEDIA-PLAN §7; dicek ulang terhadap daftar di atas): (1) hubungan angka bobot → geometri → fungsi pada satu fully connected layer; (2) dekomposisi QK/OV dan pola attention modern (RoPE, GQA, jendela geser) pada model nyata; (3) penampil 3D arsitektur modern (RMSNorm, RoPE, GQA, SwiGLU, router MoE, KV cache); (4) dinamika training lintas checkpoint; (5) jembatan explainer → interpretability pada model kecil yang sama.

**Miskonsepsi.** "LLM adalah kotak hitam yang tidak bisa dilihat isinya." Bobot model terbuka bisa dibuka angka per angka (Netron, Treescope), aktivasinya bisa direkam (TorchLens, TransformerLens), dan fiturnya bisa diurai (SAELens, Neuronpedia). Yang benar: *memahami* arti angka-angka itu masih bidang riset aktif (M41–M42); "bisa dilihat" tidak sama dengan "sudah dipahami".

### 2.8 Membaca paper tiga putaran (`s-baca-paper`)

**Sumber.** S. Keshav, "How to Read a Paper", *ACM SIGCOMM Computer Communication Review* 37(3), Juli 2007, hlm. 83–84 (metadata Crossref DOI 10.1145/1273445.1273458; isi dibaca dari salinan PDF 3 halaman di web.stanford.edu).

**Metode (dikutip dari teks):**
- **Putaran 1 (±5–10 menit), pandangan burung:** baca judul, abstrak, pendahuluan dengan teliti; baca judul bagian dan sub-bagian saja; baca kesimpulan; lirik daftar pustaka. Di akhir, jawab **lima C**: *Category* (jenis paper: pengukuran? analisis sistem? prototipe riset?), *Context* (terkait paper apa, teori apa), *Correctness* (apakah asumsinya tampak sahih), *Contributions* (kontribusi utama), *Clarity* (apakah ditulis dengan baik). Boleh berhenti di sini.
- **Putaran 2 (sampai ±1 jam):** baca lebih teliti tetapi lewati detail seperti bukti; perhatikan gambar, diagram, grafik (label sumbu, error bar); tandai rujukan yang belum dibaca. Hasil: bisa merangkum isi paper beserta buktinya kepada orang lain.
- **Putaran 3 (±4–5 jam untuk pemula, ±1 jam untuk yang berpengalaman):** "virtually re-implement" — ciptakan ulang karya itu dengan asumsi yang sama, lalu bandingkan; tantang setiap asumsi; catat ide lanjutan. Hasil: bisa merekonstruksi struktur paper dari ingatan dan menunjuk asumsi tersembunyi.
- Bonus dari paper yang sama: survei literatur tiga langkah (cari 3–5 paper terbaru → cari sitasi dan penulis yang berulang → telusuri prosiding konferensi teratas).

**Contoh kerja: Shazeer 2020, *GLU Variants Improve Transformer*, arXiv 2002.05202 (diajukan 12 Feb 2020, satu penulis).**
- *Putaran 1.* Abstrak: GLU = perkalian komponen demi komponen dari dua proyeksi linear, salah satunya melewati sigmoid; varian mengganti sigmoid dengan fungsi lain; diuji di sublayer feed-forward Transformer; "some of them yield quality improvements over the typically-used ReLU or GELU activations". Lima C: *Category* = paper eksperimen arsitektur; *Context* = Transformer (arXiv 1706.03762), GLU (arXiv 1612.08083), T5 (Raffel dkk. 2019); *Correctness* = pembanding disamakan jumlah parameter dan compute (perlu dicek di putaran 2); *Contributions* = keluarga FFN berpintu (GEGLU, SwiGLU, dll.) yang lebih baik; *Clarity* = sangat ringkas.
- *Putaran 2.* Tabel 1: log-perplexity held-out pada tugas segment-filling T5, "all models are matched for parameters and computation". Baseline FFN_ReLU: 1,997 pada 65.536 langkah dan 1,677 pada 524.288 langkah; baris terbaik di tabel: 1,942 (65.536 langkah) dan 1,633 (524.288 langkah), keduanya pada baris FFN_GEGLU (dicek ulang di ar5iv oleh verifikator). Pertanyaan putaran 2 yang wajib: apa arti angka dalam kurung di tabel? Berapa run per konfigurasi? (Jawabannya dicari pembaca di caption; ini latihan, bukan fakta yang kita klaim.)
- *Putaran 3 (hitungan tangan).* Model dasar T5: \(d_{model} = 768\), \(d_{ff} = 3072\). FFN biasa punya dua matriks: \(2 \cdot d_{model} \cdot d_{ff} = 2 \cdot 768 \cdot 3072 = 4.718.592\) parameter (tanpa bias). Varian GLU punya tiga matriks (W, V, W₂), jadi paper mengecilkan \(d_{ff}\) dengan faktor 2/3 menjadi 2048: \(3 \cdot 768 \cdot 2048 = 4.718.592\). Sama persis ([dijalankan] di Python). Inilah "virtually re-implement": pembaca membuktikan sendiri klaim "matched for parameters". Hubungkan ke M12 (SwiGLU dipakai Llama dan turunannya).

**Miskonsepsi.** "Membaca paper = membaca dari awal sampai akhir sekali jalan." Keshav justru menyarankan berhenti setelah putaran 1 untuk sebagian besar paper.

### 2.9 Cara belajar dan aturan label kode (`s-cara-belajar`)

**Empat tingkat verifikasi kode** (CURRICULUM §5): `[dijalankan]` = kode non-training dijalankan penuh di CPU, keluaran yang ditampilkan nyata; `[smoke]` = kode training dijalankan ≤ 60 detik pada model dan data mainan hanya untuk membuktikan kode berjalan dan loss turun; `[introspeksi]` = impor, signature, dan shape dicek tanpa menjalankan; `[tidak dijalankan: alasan]` = butuh GPU, bobot besar, atau API berbayar.

**Mengapa training tidak dijalankan.** Mesin pembuat: Windows 11, i7-12700H (14 core fisik, 20 thread), RAM 16 GB, tanpa GPU NVIDIA (FACTS §1; `psutil` [dijalankan]). Pretraining model nyata butuh ≈ 6N FLOP per token (§2.2), jauh di luar mesin ini. Angka hasil training selalu dikutip dari paper atau model card lengkap dengan kondisi dan tanggal.

**Lab, kuis, progres.** Lab menghitung sungguhan (dihitung di browser, aset nyata, atau data bersumber bertanggal). Progres disimpan di browser per modul (`id` modul `m00`…`m46` adalah kunci progres). Proyek benang merah `llm_mini` di `project/` tumbuh modul demi modul; setiap berkas punya satu modul pemilik (`project/README.md`).

**Miskonsepsi.** "Kalau training tidak dijalankan, kodenya mungkin salah." Kode training kursus tetap di-*smoke-test* (beberapa langkah, loss turun) sehingga terbukti berjalan; yang tidak dilakukan hanya training sampai konvergen.

## 3. Detail arsitektur & layer

M00 tidak memiliki arsitektur sendiri. Isi yang setara: (a) anatomi layer demi layer dari dua model acuan kursus untuk gambar G3 dan teaser hitungan; (b) struktur `project/` dan alur `check_env.py`.

### 3.1 Anatomi GPT-2 small (konfigurasi resmi `openai-community/gpt2/config.json`, dibaca 2026-12-24; jumlah parameter dihitung [dijalankan])

| # | Nama | Operasi | Hyperparameter | Shape keluaran (B=1, T=6) | Parameter |
|---|---|---|---|---|---|
| 1 | tokenizer | teks → ID (byte-level BPE) | V = 50.257 | `(1, 6)` | 0 (tabel merge, bukan bobot) |
| 2 | `wte` | lookup embedding token | 50.257 × 768 | `(1, 6, 768)` | 38.597.376 |
| 3 | `wpe` | embedding posisi terlatih | 1.024 × 768 | `(1, 6, 768)` | 786.432 |
| 4 | blok × 12: `ln_1` | LayerNorm | d = 768 | `(1, 6, 768)` | 1.536 |
| 5 | `attn.c_attn` | proyeksi Q, K, V sekaligus | 768 → 2.304, 12 head × 64 | `(1, 6, 2304)` | 1.771.776 |
| 6 | `attn.c_proj` | proyeksi keluaran attention | 768 → 768 | `(1, 6, 768)` | 590.592 |
| 7 | `ln_2` | LayerNorm | d = 768 | `(1, 6, 768)` | 1.536 |
| 8 | `mlp.c_fc` | FFN naik + GELU | 768 → 3.072 | `(1, 6, 3072)` | 2.362.368 |
| 9 | `mlp.c_proj` | FFN turun | 3.072 → 768 | `(1, 6, 768)` | 2.360.064 |
| 10 | (per blok) | jumlah 4–9 | — | — | 7.087.872 (× 12 = 85.054.464) |
| 11 | `ln_f` | LayerNorm akhir | d = 768 | `(1, 6, 768)` | 1.536 |
| 12 | `lm_head` | unembedding (bobot diikat ke `wte`) | 768 → 50.257 | `(1, 6, 50257)` | 0 tambahan |
| — | **total** | | | | **124.439.808** |

Catatan: metadata safetensors GPT-2 melaporkan 137.022.720 karena ikut menghitung 12 buffer causal mask (FACTS §3); itu bukan parameter terlatih.

### 3.2 Model 260 ribu parameter (benang merah, FACTS §3)

`karpathy/tinyllamas`, berkas `stories260K/stories260K.bin`: gaya Llama, dim 64, 5 layer, 8 head, 4 KV head (GQA), konteks 512, vocabulary 512, lisensi MIT. Ukuran berkas di Hub (dibaca lewat `snapshot_download(..., dry_run=True)` 2026-12-24): `stories260K.bin` 1.056.540 byte, `tok512.bin` 6.227 byte, `stories260K.pt` 1.061.090 byte, `tok512.model` 7.645 byte, `readme.md` 2.804 byte. Untuk G3 dipakai sebagai contoh kedua: urutan segmen sama, isi blok berbeda (RMSNorm alih-alih LayerNorm, RoPE alih-alih `wpe`, SwiGLU alih-alih GELU, GQA). Hitungan parameter rincinya milik M13.

### 3.3 Struktur `project/` dan alur `check_env.py`

Kerangka (FOUNDATION-SPEC §3.4; 44 berkas proyek menurut OWNERSHIP.md): `project/README.md` (M00), `project/check_env.py` (M00), `pyproject.toml`, `llm_mini/` (berkas per modul pemilik), `configs/` (M16), `tests/`, `capstone/` (M46).

Alur `check_env.py` (versi Fase 0A yang sudah ada, dijalankan di §4.1):

| Langkah | Pemeriksaan | Gagal bila | Kode keluar |
|---|---|---|---|
| 1 | versi Python dan path interpreter | Python < 3.10 | 1 |
| 2 | sistem operasi, RAM total/tersedia (psutil, fallback ctypes/sysconf), CPU logis, `HF_HOME` | — (informasi) | — |
| 3 | versi 16 paket lewat `importlib.metadata.version` | — (dicetak "tidak terpasang") | — |
| 4 | `import torch`; thread; CUDA; perkalian `ones(2,3) @ ones(3,2)` harus berjumlah 12 | import gagal atau hasil salah | 1 |
| 5 | `import transformers` | import gagal | 1 |
| 6 | ringkasan | — | 0 bila semua inti lolos |

Usulan pelengkap untuk builder M00 ada di §11.

## 4. Kode terverifikasi & referensi fungsi

Semua keluaran di bagian ini nyata, dari venv kursus `.work/venv` (Python 3.12.10, Windows 11, 2026-12-24) kecuali diberi label lain. Proses venv ini otomatis memakai `OMP_NUM_THREADS=4` dan `HF_HOME` ke `.work/cache/hf` (sitecustomize Fase 0A); pembaca di mesin sendiri akan melihat jumlah thread berbeda.

### 4.1 Menjalankan `check_env.py` — [dijalankan]

```text
> .work/venv/Scripts/python.exe project/check_env.py
Python      3.12.10  (D:\Thoriq\Courses\AI Generative\.work\venv\Scripts\python.exe)
Sistem      Windows 11, AMD64
RAM         15.7 GB total, 2.8 GB tersedia
CPU logis   20
HF_HOME     D:\Thoriq\Courses\AI Generative\.work\cache\hf

Paket:
  torch           2.16.0
  transformers    5.27.1
  tokenizers      0.23.3
  datasets        5.2.0
  accelerate      1.16.0
  peft            0.22.0
  trl             1.20.0
  safetensors     0.8.0
  huggingface_hub 2.8.0
  sentencepiece   0.2.3
  tiktoken        0.14.0
  einops          0.8.2
  torchinfo       1.8.0
  numpy           2.5.5
  scipy           1.18.1
  scikit-learn    1.10.0

torch       2.16.0+cpu, thread 4, CUDA tidak
transformers 5.27.1

OK: pemeriksaan inti lolos.
(kode keluar 0; waktu dinding 4,5 detik)
```
Catatan: nilai "15.7 GB" dihitung dengan pembagi 2^30, jadi sebenarnya GiB (lihat §9). "thread 4" berasal dari `OMP_NUM_THREADS=4` venv ini.

### 4.2 Introspeksi versi, thread, dan akselerator — [dijalankan]

```python
import os, psutil, torch, transformers
print(psutil.cpu_count(), psutil.cpu_count(logical=False))          # 20 14
print(torch.__version__, type(torch.__version__).__name__)          # 2.16.0+cpu TorchVersion
print(torch.__version__ < "2.10")                                   # False  (perbandingan semantik)
print(transformers.__version__, type(transformers.__version__).__name__)  # 5.27.1 str
print("5.27.1" < "5.3")                                             # True   (jebakan perbandingan string)
print(torch.get_num_threads(), torch.get_num_interop_threads())     # 4 14  (OMP_NUM_THREADS=4)
print(torch.cuda.is_available(), torch.cuda.device_count())         # False 0
print(torch.version.cuda, torch.backends.mps.is_available())        # None False
print(torch.accelerator.is_available(), torch.accelerator.current_accelerator())  # False None
```
Tanpa `OMP_NUM_THREADS` (subproses dengan variabel itu dihapus sebelum `import torch`): `torch.get_num_threads()` = 14 dan interop = 14, yaitu jumlah core fisik i7-12700H.

### 4.3 Bukti perubahan API — [dijalankan]

```python
# torch 2.16.0+cpu
hasattr(torch.jit, "script")                 # False  -> pakai torch.compile / torch.export
torch.save({"w": torch.ones(2), "obj": Wadah()}, buf); torch.load(buf)
# UnpicklingError: Weights only load failed. This file can still be loaded, ...
torch.load(buf, weights_only=False)          # berhasil (hanya untuk berkas yang dipercaya)
# transformers 5.27.1
hasattr(transformers, "AdamW")               # False  -> torch.optim.AdamW
hasattr(transformers, "TFAutoModel")         # False  (TensorFlow dibuang)
hasattr(transformers, "AutoModelWithLMHead") # False  -> AutoModelForCausalLM
hasattr(PreTrainedTokenizerBase, "encode_plus")   # False -> tokenizer(...)
"evaluation_strategy" in TrainingArguments params # False -> eval_strategy
"no_cuda" in TrainingArguments params             # False -> use_cpu
"summarization" in pipelines.SUPPORTED_TASKS      # False
# huggingface_hub 2.8.0
hasattr(huggingface_hub, "HfFolder"), hasattr(huggingface_hub, "Repository")  # False False
# datasets 5.2.0
hasattr(datasets, "load_metric")             # False
"trust_remote_code" in signature(load_dataset).parameters  # False
```

### 4.4 Mengunduh dari Hugging Face tanpa benar-benar mengunduh — [dijalankan]

```text
> hf download karpathy/tinyllamas stories260K/stories260K.bin stories260K/tok512.bin --dry-run --format human
[dry-run] Will download 2 files (out of 2) totalling 1.1M.
FILE                        SIZE
--------------------------- ----
stories260K/stories260K.bin 1.1M
stories260K/tok512.bin      6.2K
```
```python
from huggingface_hub import snapshot_download
r = snapshot_download("karpathy/tinyllamas", allow_patterns=["stories260K/*"], dry_run=True)
type(r).__name__, len(r)        # ('list', 5)
r[1].filename, r[1].file_size   # ('stories260K/stories260K.bin', 1056540)
```
Keduanya mencetak peringatan "You are sending unauthenticated requests to the HF Hub" — normal untuk repo publik; token hanya perlu untuk repo bergerbang (mis. Llama 4) atau batas laju lebih tinggi.

### 4.5 Kartu fungsi (`meta.fns`)

**`uv venv`** — kind: CLI. Versi dicek: uv 0.8.17 (biner di mesin pembuat, rilis 2025-09-10); uv terbaru di PyPI 0.14.0 (2026-12-17). Dokumentasi: https://docs.astral.sh/uv/ (bantuan `uv venv --help` dibaca langsung).
- Signature: `uv venv [OPTIONS] [PATH]`
| Parameter | Tipe | Default | Arti |
|---|---|---|---|
| `PATH` | path | `.venv` di folder kerja (perilaku umum uv; tidak tercetak di `--help` 0.8.17) | folder venv yang dibuat; kursus selalu menulisnya eksplisit |
| `-p, --python <PYTHON>` | versi/path | Python yang ditemukan uv | interpreter untuk venv (env `UV_PYTHON`) |
| `--seed` | flag | mati | ikut memasang `pip`, `setuptools`, `wheel` (env `UV_VENV_SEED`) |
| `--prompt <PROMPT>` | str | nama folder | awalan prompt shell |
| `--system-site-packages` | flag | mati | venv boleh melihat paket Python sistem (hindari di kursus) |
- Hasil: folder venv dengan `Scripts\python.exe` (Windows) atau `bin/python` (Linux/macOS) dan skrip aktivasi `activate`, `activate.bat`, `activate.ps1`, `activate.fish`, `activate.csh`, `activate.nu`, `activate_this.py` (daftar nyata di `.work/venv/Scripts`).
- Jebakan: venv uv **tanpa pip** kecuali `--seed`; jadi `python -m pip` di venv uv gagal — pakai `uv pip`. Di PowerShell, `Activate.ps1` bisa ditolak execution policy; dengan uv aktivasi tidak wajib (`uv pip install --python .venv …`).

**`uv pip install`** — kind: CLI. Versi dan dokumentasi seperti di atas; panduan PyTorch: https://docs.astral.sh/uv/guides/integration/pytorch/
- Signature: `uv pip install [OPTIONS] <PACKAGE|--requirements <REQUIREMENTS>|--editable <EDITABLE>|--group <GROUP>>`
| Parameter | Tipe | Default | Arti |
|---|---|---|---|
| `PACKAGE...` | spesifikasi paket | — | paket yang dipasang, mis. `torch==2.16.0` |
| `-r, --requirements` | path | — | pasang dari berkas daftar paket |
| `-e, --editable` | path | — | pasang paket lokal dalam mode editable (mis. `-e project`) |
| `-p, --python` | versi/path | venv aktif atau `.venv` | target interpreter/venv |
| `--dry-run` | flag | mati | hanya menyelesaikan dependensi dan mencetak rencana (wajib dipakai dulu di venv bersama) |
| `--torch-backend` | `auto`, `cpu`, `cu1xx`… | tidak diset | memilih indeks PyTorch otomatis (env `UV_TORCH_BACKEND`); di uv 0.8.17 pilihan yang tercetak sampai `cu129` |
| `-i, --index-url` | URL | `https://pypi.org/simple` | **deprecated** di uv 0.8.17 → `--default-index` |
| `--extra-index-url` | URL | — | **deprecated** → `--index` |
| `--system` | flag | mati | memasang ke Python sistem (dilarang di kursus) |
- Return: kode keluar 0 bila berhasil; venv berisi paket baru.
- Jebakan: dokumentasi uv: "At present, --torch-backend is only available in the uv pip interface" (tidak di `uv add`/`uv sync`). Opsi `--torch-backend` di uv 0.8.17 belum mengenal indeks yang lebih baru (mis. cu132); perbarui uv atau pakai `--index-url https://download.pytorch.org/whl/cu132`.

**`torch.__version__`** — atribut; torch 2.16.0+cpu. Dokumentasi: https://pytorch.org/docs/stable/
- Tipe: `torch.torch_version.TorchVersion` (subkelas `str`) — dicek: `type(torch.__version__).__name__ == "TorchVersion"`.
- Nilai contoh: `'2.16.0+cpu'`; akhiran lokal `+cpu`/`+cu132`/`+xpu` menandai build akselerator.
- Jebakan: perbandingan dengan string bersifat semantik (`torch.__version__ >= "2.6"` aman), tetapi atribut `.release` tidak ada (dicek: `getattr(..., "release", None)` → `None`). Metadata paket (`importlib.metadata.version("torch")`) mengembalikan `2.16.0` tanpa akhiran.

**`torch.cuda.is_available`** — torch 2.16.0+cpu.
- Signature: `torch.cuda.is_available() -> bool` (dicek dengan `inspect.signature`); docstring: "Return a bool indicating if CUDA is currently available."
- Parameter: tidak ada. Return: `bool`.
- Jebakan: `False` di build CPU, di Mac (pakai `torch.backends.mps.is_available()`), dan di GPU Intel (pakai `torch.xpu.is_available()`). API seragam: `torch.accelerator.is_available()` dan `torch.accelerator.current_accelerator()` (di mesin ini `False` dan `None`).

**`torch.get_num_threads`** — torch 2.16.0+cpu.
- Signature: `torch.get_num_threads() -> int` (fungsi builtin; signature dari docstring "get_num_threads() -> int").
- Parameter: tidak ada. Return: jumlah thread intra-op untuk paralelisme CPU.
- Pasangan: `torch.set_num_threads(int)`, `torch.get_num_interop_threads() -> int`.
- Jebakan: default bergantung pada `OMP_NUM_THREADS`; di mesin pembuat 14 (core fisik) tanpa variabel itu dan 4 di venv kursus. Brief riset meminta `torch.set_num_threads(4)` supaya beberapa agent bisa berbagi CPU.

**`transformers.__version__`** — transformers 5.27.1.
- Tipe: `str` biasa (dicek). Nilai: `'5.27.1'`.
- Jebakan: jangan membandingkan string; pakai `from packaging.version import Version; Version(transformers.__version__) >= Version("5.0")`. Untuk informasi lingkungan lengkap tersedia CLI `transformers env` (berkas `transformers.exe` ada di venv; tidak dijalankan di riset ini).

**`hf download`** — kind: CLI; huggingface_hub 2.8.0 (`hf version` → `version=2.8.0`). Dokumentasi: https://huggingface.co/docs/huggingface_hub/en/guides/cli
- Signature: `hf download [OPTIONS] REPO_ID [FILENAMES]...`
| Parameter | Tipe | Default | Arti |
|---|---|---|---|
| `REPO_ID` | str | wajib | `org/repo` (juga `spaces/org/repo`) |
| `FILENAMES...` | str | semua berkas | berkas tertentu, mis. `config.json` |
| `--type, --repo-type` | `model`/`dataset`/`space`/`kernel` | `model` | jenis repo |
| `--revision` | str | cabang utama | branch, tag, atau hash commit |
| `--include` / `--exclude` | glob | — | filter berkas, mis. `"*.json"` |
| `--cache-dir` | path | `HF_HOME/hub` | lokasi cache |
| `--local-dir` | path | — | salin berkas ke folder biasa |
| `--force-download` | flag | mati | unduh ulang walau ada di cache |
| `--dry-run` | flag | mati | hanya menampilkan rencana unduhan |
| `--token` | str | token tersimpan | token akses |
| `--max-workers` | int | 8 | unduhan paralel |
| `--format` | `auto`/`human`/`agent`/`json`/`quiet` | `auto` | format keluaran |
- Return: mencetak path hasil unduhan; dengan `--dry-run` mencetak tabel berkas dan ukuran (§4.4).
- Jebakan: perintah lama `huggingface-cli download` sudah dihapus sejak huggingface_hub 1.0.0 (2025-10-27). Repo bergerbang (Llama 4) butuh token dan persetujuan; tanpa itu HTTP 401 (dialami riset ini saat membaca README Llama 4).

**`huggingface_hub.snapshot_download`** — huggingface_hub 2.8.0. Dokumentasi: https://huggingface.co/docs/huggingface_hub/en/guides/download
- Signature (dicek `inspect.signature`):
`snapshot_download(repo_id: str, *, repo_type: str | None = None, revision: str | None = None, cache_dir: str | Path | None = None, local_dir: str | Path | None = None, library_name: str | None = None, library_version: str | None = None, user_agent: dict | str | None = None, etag_timeout: float = 10, force_download: bool = False, token: bool | str | None = None, local_files_only: bool = False, allow_patterns: list[str] | str | None = None, ignore_patterns: list[str] | str | None = None, max_workers: int = 8, tqdm_class: type[tqdm_asyncio] | None = None, headers: dict[str, str] | None = None, endpoint: str | None = None, dry_run: bool = False) -> str | list[DryRunFileInfo]`
| Parameter | Tipe | Default | Arti |
|---|---|---|---|
| `repo_id` | str | wajib | `org/repo` |
| `repo_type` | str/None | None (= model) | `model`, `dataset`, `space` |
| `revision` | str/None | None | branch/tag/commit |
| `cache_dir` | path/None | None (= `HF_HOME/hub`) | lokasi cache |
| `local_dir` | path/None | None | salin ke folder biasa |
| `force_download` | bool | False | unduh ulang |
| `token` | bool/str/None | None | token akses |
| `local_files_only` | bool | False | jangan akses jaringan; pakai cache |
| `allow_patterns` / `ignore_patterns` | list/str/None | None | filter glob |
| `max_workers` | int | 8 | unduhan paralel |
| `dry_run` | bool | False | kembalikan daftar `DryRunFileInfo` tanpa mengunduh |
| lainnya (`library_name`, `library_version`, `user_agent`, `etag_timeout`, `tqdm_class`, `headers`, `endpoint`) | | | jarang dipakai pemula |
- Return: `str` path folder snapshot di cache; dengan `dry_run=True` → `list[DryRunFileInfo]` (atribut yang dipakai: `filename`, `file_size`, `will_download`, `is_cached`).
- Jebakan: semua argumen selain `repo_id` **keyword-only**; tanpa `allow_patterns` seluruh repo ikut terunduh (bisa ratusan GB untuk model besar). Gunakan `dry_run=True` dulu.

### 4.6 Toolchain & API Reference (sumber lintas modul)

Sumber: PyPI JSON dan RSS (`https://pypi.org/pypi/<paket>/json`), dibaca 2026-12-24; kolom "venv kursus" dari `.work/venv-packages.txt` dan introspeksi. Tanggal = unggahan pertama berkas rilis (UTC).

| Paket | Terbaru (tanggal) | Python | Venv kursus | Perubahan 2025–2026 yang mematahkan tutorial lama |
|---|---|---|---|---|
| torch | 2.16.0 (2026-12-17) | ≥ 3.11 | 2.16.0+cpu | `torch.load` default `weights_only=True` sejak 2.6 (2.6.0 rilis 2025-01-29; perilaku penolakan dicek di 2.16); frontend `torch.jit` (`script`, `trace`, `load`, `save`, `freeze`) dihapus di 2.16 → `torch.compile`, `torch.export`; wheel Linux PyPI = CUDA 13.2 |
| transformers | 5.27.1 (2026-12-11) | ≥ 3.11 | 5.27.1 | v5.0.0 (2026-01-26): TensorFlow & JAX dibuang; `torch_dtype` → `dtype`; `use_auth_token` → `token`; `load_in_4bit=` langsung → `quantization_config=BitsAndBytesConfig(...)`; `encode_plus` → `tokenizer(...)`; `apply_chat_template` mengembalikan `BatchEncoding`; tokenizer "slow" dilebur; `transformers.AdamW`, `AutoModelWithLMHead`, `Conversation` hilang; `TrainingArguments`: `evaluation_strategy` → `eval_strategy`, `no_cuda` → `use_cpu`, `warmup_ratio` dan `overwrite_output_dir` hilang; pipeline `summarization`/`translation` hilang |
| tokenizers | 1.0.0 (2026-12-15) | ≥ 3.11 | 0.23.3 (2026-10-09) | 1.0.0 baru 9 hari, sesudah transformers 5.27.1; kompatibilitas belum teruji → kursus pin 0.23.3 |
| datasets | 5.2.0 (2026-11-09) | ≥ 3.10 | 5.2.0 | 4.0.0 (2025-07-09): dataset script dan `trust_remote_code` dihapus; `load_metric` tidak ada (pakai paket `evaluate`); 5.0.0 (2026-06-05): shuffle streaming berubah |
| accelerate | 1.16.0 (2026-11-16) | ≥ 3.11 | 1.16.0 | stabil di 1.x sejak 1.0.0 (2024-10-07) |
| peft | 0.22.0 (2026-11-19) | ≥ 3.11 | 0.22.0 | masih 0.x; detail M23 |
| trl | 1.20.0 (2026-12-09) | ≥ 3.11 | 1.20.0 | 1.0.0 (2026-03-30); trainer level atas: SFT, DPO, GRPO, Reward, KTO, Distillation (pramuka S3; diintrospeksi M22–M24) |
| bitsandbytes | 0.51.0 (2026-12-11) | ≥ 3.10 | tidak dipasang | wheel Windows/macOS/Linux tersedia; dipakai lewat `BitsAndBytesConfig`; M38 |
| safetensors | 0.8.0 (2026-06-09) | ≥ 3.10 | 0.8.0 | format bobot default Hub, tanpa pickle |
| sentence-transformers | 6.3.0 (2026-11-11) | ≥ 3.10 | 6.3.0 | 5.0.0 (2025-07-01), 6.0.0 (2026-08-18): dukungan transformers v5; M28 |
| huggingface_hub | 2.8.0 (2026-12-17) | ≥ 3.10 | 2.8.0 | 1.0.0 (2025-10-27): `huggingface-cli` dihapus → `hf`, HTTP via `httpx`; 2.0.0 (2026-09-24): API deprecated dihapus (`HfFolder`, `Repository`, `InferenceApi` tidak ada) |
| tiktoken | 0.14.0 (2026-08-17) | ≥ 3.9 | 0.14.0 | encoding termasuk `o200k_base`, `o200k_harmony` (pramuka S3); M06 |
| sentencepiece | 0.2.3 (2026-11-05) | ≥ 3.10 | 0.2.3 | — |
| einops | 0.8.2 (2026-01-26) | ≥ 3.9 | 0.8.2 | — |
| torchinfo | 1.8.0 (2023-05-14) | ≥ 3.7 | 1.8.0 | tidak ada rilis > 3,5 tahun (repo masih menerima commit 2026-11-26); tetap dipakai M04 |
| uv | 0.14.0 (2026-12-17) | ≥ 3.8 | biner 0.8.17 | `--index-url`/`--extra-index-url` deprecated → `--default-index`/`--index`; `--torch-backend` |
| numpy | 2.5.5 (2026-11-15) | **≥ 3.12** | 2.5.5 | alasan kursus memilih Python 3.12 |

**Pasangan kode lama → baru (untuk kotak "tutorial lama" di halaman):**

| Kode lama (tutorial 2023–2024) | Kode 2026 | Bukti |
|---|---|---|
| `huggingface-cli download org/repo` | `hf download org/repo` | `hf download --help` (2.8.0) |
| `AutoModelForCausalLM.from_pretrained(m, torch_dtype=torch.bfloat16)` | `…from_pretrained(m, dtype=torch.bfloat16)` | MIGRATION_GUIDE_V5 |
| `from transformers import AdamW` | `from torch.optim import AdamW` | `hasattr` → False |
| `tok.encode_plus(text)` | `tok(text)` | `hasattr` → False |
| `ids = tok.apply_chat_template(msgs, return_tensors="pt"); model.generate(ids)` | `enc = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt"); model.generate(**enc)` | MIGRATION_GUIDE_V5: "Starting with v5, it now consistently returns a `BatchEncoding` dict" (detail argumen diintrospeksi di M22) |
| `TrainingArguments(evaluation_strategy="epoch", no_cuda=True)` | `TrainingArguments(eval_strategy="epoch", use_cpu=True)` | `inspect.signature` |
| `torch.jit.trace(model, x)` | `torch.export.export(model, (x,))` atau `torch.compile(model)` | `hasattr(torch.jit, "script")` → False |
| `torch.load("ckpt.pt")` berisi objek kustom | `torch.load(..., weights_only=False)` hanya untuk berkas tepercaya; lebih baik simpan `state_dict` atau safetensors | `UnpicklingError` [dijalankan] |
| `load_dataset("x", trust_remote_code=True)` / `load_metric("bleu")` | dataset berformat Parquet/Arrow; metrik lewat `evaluate` atau implementasi sendiri | `inspect.signature` |

## 5. Angka penting & praktik industri

**Mesin pembuat (FACTS §1 + [dijalankan] 2026-12-24):** i7-12700H, 20 CPU logis, 14 core fisik; RAM 15,7 GiB (saat diukur 2,8 GiB tersedia); tanpa GPU NVIDIA; Python 3.12.10; uv 0.8.17; Node 24.

**Ukuran unduhan (PyPI dan Hub, 2026-12-24):** wheel torch 2.16.0 cp312 Windows 132,2 MB, macOS arm64 125,0 MB, Linux x86-64 547,2 MB (= 126,0 / 119,2 / 521,8 MiB; byte persis di PyPI JSON: 132.153.894, 125.016.191, 547.194.962; + paket runtime CUDA 13.2). `stories260K.bin` 1.056.540 byte. Dengan jaringan ±290 KB/s (FACTS §1), wheel torch Windows butuh ±7–8 menit; wheel Linux CUDA ±30 menit sebelum dependensinya.

**Byte per parameter (definisi format; aturan praktis untuk kalkulator):** fp32 4 byte, bf16/fp16 2 byte, int8 1 byte, 4-bit 0,5 byte. Format 4-bit nyata menyimpan skala per blok sehingga sedikit di atas 0,5 byte per parameter; rincian di M38. Contoh: model 8B pada bf16 = 16 GB bobot, pada 4-bit = 4 GB.

**KV cache (aturan praktis; diturunkan di M17):** byte per token = 2 × L × n_kv × d_head × byte_per_nilai. GPT-2 small (L 12, 12 head, d_head 64) pada fp32: 2·12·12·64·4 = 73.728 byte per token → 75,5 MB untuk 1.024 token. Model dense hipotetis L 32, n_kv 8, d_head 128 pada bf16: 131.072 byte per token → 1,07 GB pada 8.192 token. Model dengan attention linear atau terkompresi (Qwen4, DeepSeek-V4) tidak mengikuti rumus ini (M18).

**Konteks dan ukuran teks (resmi, 2026-12-24):** GPT-6 Luna/Astra/Sol/Terra: 1.050.000 token konteks, input maksimum 922.000 token, 128.000 token output maksimum. Claude Fable 5.2, Opus 5.6, Sonnet 5.6, Haiku 5.5: 1M token konteks, 128K output. Dokumentasi Anthropic: "1M tokens is roughly 555k words or 2.5M Unicode characters on the current tokenizer (introduced with Claude Opus 4.7)" — perkiraan untuk bahasa Inggris; untuk Bahasa Indonesia rasio token per kata berbeda (M06).

**Harga sebagai bukti tier (USD per 1 juta token input/output, resmi 2026-12-24; analisis harga milik M45):** OpenAI (tarif Standard, konteks pendek; Batch 50% dari Standard): GPT-6.3 Astra 8/40; GPT-6.2 Sol 2/10; GPT-6.1 Terra 1/5; GPT-6 Luna 0,10/0,50. Claude Fable 5.2 8/40; Opus 5.6 4/20; Sonnet 5.6 2/10; Haiku 5.5 mulai 0,10/0,50. Anthropic: Batch API diskon 50%; cache read 10% dari harga input dasar (2,5% di Fable 5.2/5.1; 5% di Opus 5.6, Opus 5.5, Sonnet 5.6, Sonnet 5.5).

**Knowledge cutoff resmi:** GPT-6 Luna dan GPT-6.3 Astra 18 Mei 2026; GPT-6.2 Sol dan GPT-6.1 Terra 1 Juni 2026; Claude Fable 5.2 dan Haiku 5.5 Jun 2026; Claude Opus 5.6 dan Sonnet 5.6 Okt 2026. (Istilah "Knowledge cutoff" milik M01.)

**Praktik industri setup (aturan praktis):** satu venv per proyek; pin versi di berkas daftar paket; `--dry-run` sebelum memasang ke venv bersama; cache model di drive data (`HF_HOME`); unduh hanya berkas yang perlu (`--include`, `allow_patterns`); simpan bobot sebagai safetensors, bukan pickle.

## 6. Perkembangan terbaru 2025–2026

Untuk modul orientasi bagian ini pendek dan fokus pada hal yang mengubah cara memulai.

| Tanggal | Peristiwa | Sumber primer | Mengapa penting untuk M00 |
|---|---|---|---|
| 2025-01-29 | torch 2.6.0 | PyPI | default `weights_only` di `torch.load` (lihat §15) |
| 2025-07-09 | datasets 4.0.0 | PyPI + catatan rilis (pramuka S3) | dataset script dan `trust_remote_code` hilang |
| 2025-10-27 | huggingface_hub 1.0.0 | PyPI + catatan rilis (pramuka S3) | `huggingface-cli` → `hf` |
| 2026-01-26 | transformers 5.0.0 | PyPI + MIGRATION_GUIDE_V5.md | rombakan API terbesar sejak v4 |
| 2026-03-30 | trl 1.0.0 | PyPI | post-training stabil di 1.x |
| 2026-08-19 | Jurafsky & Martin SLP3 rilis baru | web.stanford.edu/~jurafsky/slp3 | buku pembanding; bab 1 LLM baru, bab interpretability sebagian |
| 2026-09-03 | GPT-6 Astra | changelog OpenAI ("Sep 3") | tier Astra hadir di atas Sol |
| 2026-09-22 | GPT-6 Sol dan GPT-6 Luna | changelog OpenAI ("Sep 22") | "Luna" yang ditanyakan pemilik kursus |
| 2026-09-24 | huggingface_hub 2.0.0 | PyPI | API deprecated dihapus |
| 2026-10-26 | GPT-6.1 Terra | changelog OpenAI ("Oct 26") | tier cepat diperbarui |
| 2026-12-11 | GPT-6.3 Astra | changelog OpenAI ("Dec 11") | flagship OpenAI per tanggal riset |
| 2026-12-15 | tokenizers 1.0.0 | PyPI | mayor baru, belum dipakai kursus |
| 2026-12-17 | torch 2.16.0; uv 0.14.0; huggingface_hub 2.8.0 | PyPI | `torch.jit` frontend dihapus |
| 2026-12-21 | Claude Opus 5.6 dan Sonnet 5.6 | release notes Anthropic ("December 21, 2026") | tier Anthropic per tanggal riset |
| 2026 (Spring/Winter/Autumn) | CS336 Spring 2026, CS224N Winter 2026, CME295 Autumn 2026 | situs kursus | kurikulum pembanding terbaru |

Tren yang perlu disampaikan dalam 2–3 kalimat: (1) vendor tertutup beralih ke nama tier berupa kata (Astra/Sol/Terra/Luna; Fable/Opus/Sonnet/Haiku; Carbon/Neon/Helium) yang maknanya harus dibaca dari halaman resmi pada tanggalnya; (2) model terbuka besar hampir semuanya MoE dengan notasi total–aktif; (3) toolchain Python memasuki era v5/v2 yang mematahkan tutorial lama.

## 7. Spesifikasi lab interaktif

Semua data lab ada di sidecar `research/data/R00-orientasi.json`; semua vektor uji dihitung dengan `.work/scratch/riset-M00/build_sidecar.py` (Python 3.12, [dijalankan]) dan disalin ke kunci `vektor_uji`. Builder memindahkan pengurai dan kalkulator ke JavaScript dengan logika yang sama, lalu mengecek vektor uji di `selftest`.

### 7.1 `lab-peta-konsep-3d` — Peta Konsep Kursus (3D)

**Tujuan dan yang harus disadari.** Pembaca melihat seluruh bidang sebagai graf prasyarat: 53 konsep, dari `vektor` di dasar sampai `frontier` di puncak. Yang harus disadari: segelintir gagasan (vektor, peluang, matriks, gradien, attention) menopang semuanya; RAG atau agent tidak berdiri sendiri, mereka duduk di atas 26 konsep lain.

**Data.** `graf_konsep.nodes` (53 simpul: `id`, `label`, `modul`, `kelompok` = id bagian `p1`…`p9`, `ringkasan` satu kalimat) dan `graf_konsep.edges` (91 garis `dari` → `ke`, artinya "dari" adalah prasyarat "ke"). Keanggotaan jalur diambil dari registry kurikulum (`_course.json` → `assets/data/curriculum.js` setelah Fase 0B): simpul menyala bila `modul` termasuk modul jalur.

**Algoritma (pseudo-code).**
```text
depth[v] = 0 untuk semua v
untuk u dalam urutan topologis (Kahn):          # graf terverifikasi DAG
    untuk v di anak(u): depth[v] = max(depth[v], depth[u] + 1)
posisi: y = depth * jarakLapis (bawah → atas, sesuai MEDIA-PLAN §2)
        x, z = sudut per kelompok (p1..p9) di lingkaran + jitter deterministik (mulberry32, seed 0)
pilihJalur(t): nyala = {v | modul(v) ∈ modulJalur(t)}  (t = full → semua)
               garis menyala bila kedua ujungnya menyala
klikSimpul(v): panel = label, ringkasan, modul (tautan), prasyarat langsung, lanjutan langsung
tombol "leluhur": nyala = leluhur(v) ∪ {v}     # DFS mundur pada garis
```

**Kontrol.** Pilihan jalur (Full, Inti, LLM Researcher, Application Engineer, Multimodal, Inference & Infra; default Full); tombol "tampilkan leluhur simpul terpilih"; tombol "kembali ke sudut awal"; kotak cari label.

**Visual.** `v.graph(nodes, edges, {layout: 'layered'})`; warna simpul per bagian (9 warna dari tema), simpul redup 25% opasitas saat tidak menyala; label hanya untuk simpul menyala atau di-hover supaya tidak bertumpuk di 390 px; fallback teks bila WebGL tidak ada: daftar per bagian dengan prasyarat.

**Vektor uji.**
1. Graf: 53 simpul, 91 garis, `dag = true`, kedalaman maksimum 19.
2. Kedalaman: `vektor` 0, `token` 3, `self-attention` 10, `gpt` 13, `moe` 17, `rag` 17, `agent` 18, `frontier` 19.
3. `leluhur("rag")` = 26 simpul: attention-awal, backprop, blok, decoding, embedding, embedding-kalimat, entropi, ffn, gpt, konteks, matriks, mlp, neuron, ngram, optimizer, posisi, pretraining, probabilitas, residual, rnn, self-attention, seq2seq, sft, softmax, token, vektor.
4. Jalur Inti menyalakan 28 simpul; Inference & Infra 19 simpul; Application Engineer 20 simpul (llm, sejarah, token, embedding, self-attention, gpt, pretraining, sft, lora, decoding, konteks, embedding-kalimat, rag, halusinasi, tool-use, agent, harness, serving, evaluasi, safety).
5. Jalur Full menyalakan 53 simpul.

**Kasus tepi.** Simpul tanpa leluhur (`llm`, `vektor`, `probabilitas`) → tombol leluhur hanya menyalakan dirinya. Modul tanpa simpul sendiri (M42 tergabung di `interpretability`, M45–M46 di `frontier`) → panel menyebut modul gabungannya. Graf tidak boleh disunting pembaca.

### 7.2 `lab-peta-tool-viewer` — Ingin Melihat Apa? Peta Tool Viewer (2D)

**Tujuan dan yang harus disadari.** Pembaca memilih pertanyaan dan langsung melihat tool yang menjawabnya, beserta masukan, lisensi, status pemeliharaan, offline atau tidak, dan modul yang mengajarkannya. Yang harus disadari: tool tersedia banyak, tetapi tidak satu pun menghubungkan angka bobot dengan geometri dan fungsi; panel "celah" menunjukkan apa yang dibangun lab kursus.

**Data.** `katalog_tool_viewer.pertanyaan` (7 pertanyaan: `fc`, `attention`, `aktivasi`, `fitur`, `embedding`, `graf`, `atribusi`) dan `katalog_tool_viewer.tools` (18 tool: `id`, `nama`, `menampilkan`, `masukan`, `lisensi`, `rilis_terakhir`, `rilis_github_terakhir`, `aktivitas_terakhir`, `status`, `offline`, `url`, `modul`, `pertanyaan`). Builder menambah bidang boolean `offline_penuh`: `false` hanya untuk `neuronpedia` (situs butuh internet; self-host berat), `true` untuk 17 tool lain. Catatan khusus TransformerLens: "di kursus ini dipakai di venv terpisah karena meminta transformers < 5.24".

**Algoritma.**
```text
hasil = [t untuk t di tools bila q ∈ t.pertanyaan]
bila filterOffline: hasil = [t | t.offline_penuh]
bila filterStatus == "aktif": hasil = [t | t.status == "aktif"]
urutkan: status aktif dulu, lalu nomor modul terkecil, lalu nama
tampilkan juga: modul pengajar pertanyaan (pertanyaan.modul) dan panel celah (5 butir, tetap)
```

**Kontrol.** Tujuh tombol pertanyaan (default `fc`), sakelar "hanya yang bisa offline penuh", sakelar "hanya status aktif".

**Visual.** Kartu per tool (nama, satu baris "menampilkan", badge lisensi, badge status: aktif hijau, terawat kuning, tidak aktif abu dengan garis putus), kolom kanan "dipelajari di M…", dan kotak "sumber · tanggal: PyPI + GitHub, 2026-12-24".

**Vektor uji.**
1. `q = fc` → netron, model-explorer, torchinfo, torchlens, treescope, tensorboard (6 tool); modul pengajar M04.
2. `q = attention` → bertviz, circuitsvis, inseq, lit, transformerlens (5); dengan filter aktif → inseq, transformerlens (2).
3. `q = fitur` → transformerlens, saelens, neuronpedia, circuit-tracer (4); dengan filter offline penuh → transformerlens, saelens, circuit-tracer (3).
4. `q = embedding` → tensorboard, lit, embedding-atlas (3).
5. `q = graf` → netron, model-explorer, torchinfo, torchview (4); `q = aktivasi` → torchlens, transformerlens, nnsight (3); `q = atribusi` → captum, inseq, lit (3).

**Kasus tepi.** Dengan data 2026-12-24 setiap pertanyaan + kedua filter masih memberi minimal dua tool (mis. `embedding` → tensorboard, embedding-atlas; `atribusi` → captum, inseq; `graf` → netron, model-explorer). Bila kelak data berubah dan hasil kosong, tampilkan "tidak ada tool yang memenuhi; longgarkan filter". Status dihitung saat riset, bukan saat halaman dibuka (halaman offline); tampilkan tanggalnya.

### 7.3 `lab-pembaca-nama-model` — Pembaca Nama Model (2D)

**Tujuan dan yang harus disadari.** Pembaca mengetik atau memilih nama model; lab mengurainya menjadi vendor/keluarga, generasi, tier, ukuran total dan aktif, varian, snapshot, lalu melengkapinya dengan lisensi, tanggal rilis, dan konteks dari tabel bersumber. Termasuk contoh yang diminta pemilik kursus: DeepSeek, GPT-6 Luna, Claude Opus. Yang harus disadari: "Luna" adalah tier terhemat, bukan model terkuat; nama memuat lebih banyak informasi daripada kelihatannya, tetapi konvensinya berbeda per vendor sehingga angka resmi tetap harus dibaca dari model card.

**Data.** `tabel_nama_model.tertutup` (12 baris: 4 OpenAI, 5 Anthropic termasuk Mythos, 3 Google) dan `tabel_nama_model.terbuka` (15 baris). Setiap baris membawa URL primer; kolom yang berasal dari pramuka ditandai "(pramuka S1)".

**Algoritma (port langsung dari fungsi `parse` di `build_sidecar.py`).**
```text
s = lowercase(nama), ganti spasi dan "_" dengan "-"
keluarga = awalan terpanjang yang cocok dari [gpt-oss, gpt, claude, gemini, gemma, deepseek, qwen,
           kimi, glm, mistral, llama, minimax]          # gpt-oss dicek sebelum gpt
bila tidak cocok: kembalikan {keluarga: null} → "tidak ada di tabel"
token = sisa s dipecah dengan "-"
claude: dua token angka pertama → generasi "a.b" (claude-opus-5-6 → 5.6)
untuk tiap token t:
  t ∈ KAMUS_TIER (astra, sol, terra, luna, mythos, fable, opus, sonnet, haiku, carbon, neon, helium,
                  hydrogen, pro, flash, max, large, small, mini, nano, maverick, scout) → tier, posisi
  /^a(\d+(\.\d+)?)b$/  → aktif
  /^e(\d+(\.\d+)?)b$/  → efektif (bukan total)
  /^(\d+(\.\d+)?)[bt]$/ → total; KECUALI keluarga llama: angka ini = aktif (konvensi Llama 4)
  /^(\d+)e$/           → jumlah expert
  t ∈ {it, instruct, base, chat, thinking, fp8, gguf} → varian
  deepseek dan /^\d{4}$/ → snapshot MMDD
  /^(v|k)?\d+(\.\d+)?$/ dan generasi kosong → generasi
fallback generasi: qwen(\d…), gpt-?(\d…), gemma-?(\d), deepseek v(\d…)
gemini tanpa angka (gemini-helium) → generasi "(tidak ada di ID; lihat tabel: lineup Gemini 4)"
lalu: cari baris tabel dengan id_api == s atau repo berakhiran s; isi lisensi, rilis, konteks,
      total_resmi, aktif_resmi, param_hf_miliar; untuk model tertutup kolom ukuran = "tidak dipublikasikan"
peringatan "angka nama ≠ angka berkas" bila |param_hf − total_nama| / total_nama > 0,15
```

**Kontrol.** Kotak teks (default "GPT-6 Luna"), daftar contoh 18 nama, sakelar "tampilkan aturan yang cocok" (menyorot regex yang terpakai per token).

**Visual.** Nama dipecah menjadi chip berwarna (keluarga, generasi, tier, total, aktif/efektif/expert, varian, snapshot); di bawahnya kartu fakta dengan kotak "sumber · tanggal"; untuk model tertutup baris ukuran berwarna abu bertuliskan "tidak dipublikasikan vendor". Tangga tier vendor ditampilkan kecil (Astra › Sol › Terra › Luna; Fable › Opus › Sonnet › Haiku dengan Mythos sebagai catatan akses; Carbon › Neon › Helium).

**Vektor uji** (keluaran nyata fungsi `parse`, bidang kosong dihilangkan):
1. `"GPT-6 Luna"` → vendor OpenAI, keluarga gpt, generasi 6, tier Luna (terhemat), open_weight false; tabel: `gpt-6-luna`, rilis 2026-09-22, konteks 1.050.000, harga 0,10/0,50.
2. `"claude-opus-5-6"` → Anthropic, claude, generasi 5.6, tier Opus (besar), open_weight false; tabel: rilis 2026-12-21, konteks 1M, output 128K.
3. `"gemini-helium"` → Google, gemini, generasi "(tidak ada di ID; lihat tabel: lineup Gemini 4)", tier Helium (volume tinggi).
4. `"Qwen4-35B-A3B"` → Alibaba Qwen, generasi 4, total 35B, aktif 3B, open_weight true; tabel: Apache-2.0, metadata HF 56,8 miliar → peringatan "angka nama ≠ angka berkas" (selisih 62%).
5. `"Mistral-Large-4-1T-A52B"` → Mistral, generasi 4, tier Large, total 1T, aktif 52B; tabel: "49B per token (52B termasuk embedding dan layer keluaran)".
6. `"Llama-4-Maverick-17B-128E"` → Meta, generasi 4, tier Maverick, aktif 17B, expert 128; tabel: metadata HF 401,6 miliar, lisensi `llama4` bergerbang.
7. `"gemma-4-E4B-it"` → Google, gemma, generasi 4, efektif 4B, varian it; tabel: metadata HF ±8,0 miliar.
8. `"DeepSeek-V4-Pro-0813"` → DeepSeek, generasi V4, tier Pro, snapshot MMDD=0813; tabel: 1,6T total, 49B aktif, MIT.
9. `"Phi-4"` → keluarga tidak dikenal → "tidak ada di tabel" (kasus tepi).

**Kasus tepi.** Huruf besar/kecil dan spasi vs tanda hubung harus memberi hasil sama (`"Claude Haiku 5.5"` = `claude-haiku-5-5` → generasi 5.5). `"GPT-6"` tanpa tier → tier kosong, lab menyarankan empat tier. `gpt-oss-120b` → total "120B (dibulatkan di nama)", tabel 117B. Kata tier umum (Pro, Flash) tidak menentukan vendor.

### 7.4 `lab-muat-di-mesinku` — Muat di Mesinku? (2D, kalkulator)

**Tujuan dan yang harus disadari.** Pembaca memasukkan jumlah parameter, presisi, dan konteks, lalu melihat apakah model muat di RAM atau VRAM-nya. Yang harus disadari: presisi menentukan segalanya (8B bf16 tidak muat di 16 GB, 8B 4-bit muat); MoE butuh memori untuk parameter **total**. Semua angka diberi label **aturan praktis**; rinciannya di M17 (KV cache) dan M38 (format kuantisasi).

**Rumus (aturan praktis).**
$$ M_{\text{bobot}} = N \cdot \frac{b}{8}, \qquad M_{KV} = 2 \cdot L \cdot n_{kv} \cdot d_{head} \cdot T \cdot B \cdot \frac{b_{kv}}{8}, \qquad M_{\text{total}} = (M_{\text{bobot}} + M_{KV})(1 + c) $$
dengan b = 32, 16, 8, atau 4 bit; faktor 2 untuk K dan V; c = cadangan runtime (asumsi pembaca). Rasio = \(M_{\text{total}} / (\text{RAM}_{GB} \cdot 10^9)\); putusan: < 0,8 "muat", 0,8–1,0 "mepet", > 1,0 "tidak muat" (ambang 0,8 adalah aturan praktis kursus untuk menyisakan ruang OS dan aplikasi lain).

**Kontrol.** Preset (GPT-2 small, model 260K, dense 8B hipotetis, gpt-oss-20b, gpt-oss-120b, DeepSeek-V4-Pro), N (1e5–2e12, skala log), presisi bobot (fp32/bf16/int8/4-bit; default bf16), L, n_kv, d_head (terisi dari preset bila konfigurasi diketahui; untuk gpt-oss dan DeepSeek KV dinonaktifkan dengan catatan "konfigurasi dibaca di M17/M20"), T (0–1.048.576, skala log; default 4.096), B (1–64; default 1), presisi KV (default bf16), cadangan c (0–50%, default 10%, berlabel "asumsi"), RAM/VRAM (1–1.024 GB; default 16).

**Visual.** Batang bertumpuk horizontal (bobot hijau, KV ungu, cadangan abu bergaris) dengan garis vertikal kapasitas; readout GB dan GiB; badge putusan; untuk preset MoE ada baris kedua "compute per token ≈ 2 × N_aktif FLOP" (gpt-oss-120b: 10,2 GFLOP; dense setara 117B: 234 GFLOP).

**Vektor uji** (keluaran nyata fungsi `mem`):
| # | Masukan | bobot GB | KV GB | total GB | total GiB | rasio | putusan |
|---|---|---|---|---|---|---|---|
| 1 | N 124.439.808, fp32, tanpa KV, RAM 16 | 0,498 | 0 | 0,498 | 0,464 | 0,031 | muat |
| 2 | sama + L 12, n_kv 12, d_head 64, T 1.024, KV fp32 | 0,498 | 0,075 | 0,573 | 0,534 | 0,036 | muat |
| 3 | N 8e9, bf16, L 32, n_kv 8, d_head 128, T 8.192, KV bf16, RAM 16 | 16,0 | 1,074 | 17,074 | 15,901 | 1,067 | tidak muat |
| 4 | sama, bobot 4-bit, c 10% | 4,0 | 1,074 | 5,581 | 5,198 | 0,349 | muat |
| 5 | N 117e9, 4-bit, RAM 16 | 58,5 | 0 | 58,5 | 54,482 | 3,656 | tidak muat |
| 6 | N 117e9, 4-bit, RAM 80 | 58,5 | 0 | 58,5 | 54,482 | 0,731 | muat |
| 7 | N 1,6e12, bf16, RAM 16 | 3.200 | 0 | 3.200 | 2.980,232 | 200 | tidak muat |

Semua kasus memakai cadangan c = 0 kecuali kasus 4 (c = 10%); karena default kontrol c = 10%, selftest builder wajib mengirim c secara eksplisit (sidecar: `overhead`). Kasus 3 mengajarkan jebakan satuan: 17,074 GB = 15,901 GiB, dan RAM "16 GB" di Windows tampil sebagai 15,7 GiB di `check_env.py`.

**Kasus tepi.** Masukan negatif → pesan galat, tidak menghitung. T = 0 → KV 0. N di atas 10¹² → tampilkan TB. Preset MoE → tooltip "memori mengikuti total 117B, bukan aktif 5,1B".

### 7.5 `lab-perintah-setup` — Penyusun Perintah Setup (2D)

**Tujuan dan yang harus disadari.** Pembaca memilih sistem operasi × akselerator × pengelola paket; lab menyusun perintah instalasi dan menjelaskan tiap baris. Yang harus disadari: perintahnya berbeda karena wheel torch berbeda per platform (Windows PyPI = CPU, Linux PyPI = CUDA), dan hanya satu jalur yang benar-benar dijalankan di mesin pembuat.

**Data.** `matriks_setup.baris` (10 baris: `os`, `akselerator`, `pengelola`, `dicoba_di_mesin_pembuat`, `perintah[]`, `catatan`).

**Algoritma.**
```text
baris = cari(os, akselerator, pengelola)
bila tidak ada:
    bila os == macos dan akselerator ∈ {cuda, rocm, intel-xpu}: peringatan "tidak didukung di macOS"
    lainnya: susun dari templat: [buat venv(os, pengelola), pasang torch(indeks(akselerator)),
             pasang transformers huggingface_hub psutil, jalankan check_env] + badge "disusun dari templat"
tampilkan perintah baris demi baris + penjelasan per baris
badge: "dicoba di mesin pembuat (2026-12-24)" bila dicoba_di_mesin_pembuat, selain itu
       "dari dokumentasi resmi, tidak dijalankan di mesin pembuat"
indeks(akselerator): cpu → (Windows/macOS: PyPI biasa; Linux: https://download.pytorch.org/whl/cpu)
                     cuda → https://download.pytorch.org/whl/cu132 (pip) atau --torch-backend=auto (uv)
                     intel-xpu → https://download.pytorch.org/whl/xpu
                     rocm → tidak ada perintah; arahkan ke selector resmi
```

**Kontrol.** Tiga grup tombol: OS (Windows, Linux, macOS; default Windows), akselerator (CPU, NVIDIA CUDA, Apple MPS, Intel XPU, AMD ROCm; default CPU), pengelola (uv, pip; default uv); pilihan shell untuk baris aktivasi (PowerShell `.\.venv\Scripts\Activate.ps1`, cmd `.venv\Scripts\activate.bat`, Git Bash `source .venv/Scripts/activate`, bash/zsh `source .venv/bin/activate`).

**Visual.** Blok kode bernomor dengan tombol salin, penjelasan di samping tiap baris, badge status, kotak "sumber · tanggal: dokumentasi uv, indeks download.pytorch.org, PyPI torch 2.16.0 (2026-12-24)".

**Vektor uji.**
1. (windows, cpu, uv) → `uv venv .venv --python 3.12` · `uv pip install --python .venv torch transformers huggingface_hub psutil` · `.venv\Scripts\python.exe project\check_env.py`; badge "dicoba di mesin pembuat".
2. (linux, cpu, pip) → memuat `pip install torch --index-url https://download.pytorch.org/whl/cpu`; badge "tidak dijalankan".
3. (windows, cuda, pip) → memuat `--index-url https://download.pytorch.org/whl/cu132`.
4. (macos, mps, uv) → tanpa indeks khusus; catatan "cek `torch.backends.mps.is_available()`".
5. (macos, cuda, pip) → tidak ada baris → peringatan "tidak didukung di macOS", tanpa perintah.
6. (linux, rocm, pip) → baris peringatan, tanpa perintah karangan.

**Kasus tepi.** Mac Intel: wheel torch 2.16.0 hanya untuk macOS arm64 (macosx_14_0) — tampilkan peringatan. Pengguna Python 3.11: torch boleh, tetapi pin numpy 2.5.5 kursus butuh 3.12 → sarankan 3.12.

## 8. Spesifikasi gambar, diagram & storyboard video

Modul ini tidak punya kandidat video sendiri (`meta.videos` kosong); video pihak lain yang terverifikasi ada di §12. Semua diagram digambar sendiri sebagai SVG dengan warna tema (MEDIA-PLAN §2).

**G1 — Peta kursus.** Sembilan kolom bagian (I–IX) dengan judul dari `_course.json` dan jumlah modul (6, 4, 4, 8, 4, 8, 4, 2, 7). Panah utama I → II → III → IV → V → VI; cabang dari III ke VII (multimodal) dan dari IV ke VIII (efisiensi); semua bagian bermuara ke IX. Di bawah kolom: rentang kode modul (M00–M05, M06–M09, M10–M13, M14–M21, M22–M25, M26–M33, M34–M37, M38–M39, M40–M46). Legenda kecil enam jalur dengan jumlah modul dan jam (§2.1). Tanpa sumber eksternal.

**G2 — Siklus hidup LLM.** Delapan kotak kiri ke kanan: Data (M15) → Tokenizer (M06) → Pretraining (M14, M16; arsitektur M10–M13, M17–M21) → Post-training (M22–M25) → Evaluasi (M40) → Kompresi (M38) → Serving (M39) → Produk & agent (M26–M33, M45, M46). Panah putus-putus balik dari Evaluasi ke Data dan Post-training ("hasil evaluasi memandu iterasi"). Pita bawah "lintas tahap": interpretability (M41–M42), safety (M43). Label "training (bobot berubah)" di atas tiga kotak pertama setelah tokenizer dan "inference (bobot tetap)" di atas Serving dan Produk.

**G3 — Peta anatomi LLM (gambar induk kursus).** Alur bawah ke atas untuk kedalaman (MEDIA-PLAN §2): `teks` (kuning) → `tokenizer` → `ID` (kuning) → `embedding (+ posisi)` (cyan; posisi abu bergaris) → kotak berulang "× L" berisi `norm` (abu bergaris) → `mixer urutan` (ungu) → `+` → `norm` → `FFN/MoE` (hijau) → `+`, dengan garis residual cyan tebal di sisi kotak → `norm akhir` → `unembedding` → `logit` (jingga) → `sampling` → `token` (kuning) dengan panah balik ke ID (autoregresif). Shape kecil di samping panah: `(B, T)`, `(B, T, d)`, `(B, T, V)`. Tiga lingkar tipis mengelilingi: **training** (data, loss, optimizer, post-training), **inferensi** (KV cache, kuantisasi, serving), **pemakaian** (konteks, retrieval, tool, agent). Usulan id segmen tetap untuk penanda "kamu di sini" (untuk komponen template Fase 0B): `seg-teks`, `seg-tokenizer`, `seg-id`, `seg-embedding`, `seg-posisi`, `seg-norm`, `seg-mixer`, `seg-residual`, `seg-ffn`, `seg-norm-akhir`, `seg-unembedding`, `seg-logit`, `seg-sampling`, `seg-token`, `ring-training`, `ring-inferensi`, `ring-pemakaian`. Sakelar opsional "angka GPT-2 small": d = 768, L = 12, V = 50.257, 124.439.808 parameter.

**G4 — Anatomi nama model.** Enam baris, tiap nama dipecah menjadi chip berlabel: `gpt-6.3-astra` (keluarga · generasi 6.3 · tier Astra), `claude-opus-5-6` (keluarga · tier Opus · generasi 5.6, titik ditulis tanda hubung), `gemini-4-carbon` (keluarga · generasi 4 · tier Carbon), `Qwen4-35B-A3B` (keluarga+generasi · total 35B · aktif 3B), `DeepSeek-V4-Pro-0813` (keluarga · generasi V4 · tier Pro · snapshot 13 Agustus), `gemma-4-26B-A4B-it` (keluarga · generasi 4 · total 26B · aktif 4B · instruction-tuned). Catatan kaki: "Mistral `A52B` menghitung embedding dan layer keluaran; Llama `17B-128E` = aktif + jumlah expert; `E4B` bukan total". Kotak "sumber · tanggal: dokumentasi vendor dan Hugging Face, 2026-12-24".

**G5 — Empat tingkat verifikasi kode.** Tangga empat anak tangga dari "paling kuat" ke "paling lemah": `[dijalankan]` (kode dan keluaran nyata; contoh: check_env.py, hitung parameter GPT-2), `[smoke]` (≤ 60 detik, model mainan, bukti loss turun; contoh: training loop M13), `[introspeksi]` (signature dan shape dicek; contoh: trainer library M22), `[tidak dijalankan: alasan]` (butuh GPU/bobot besar/API berbayar; contoh: pretraining skala nyata M16). Di samping tiap anak tangga: atribut `data-verif` yang dipakai halaman (`dijalankan`, `smoke`, `introspeksi`, `tidak-dijalankan`).

**G6 — Membaca paper tiga putaran.** Tiga kotak berurutan dengan jam pasir: Putaran 1 "5–10 menit" (judul, abstrak, pendahuluan; judul bagian; kesimpulan; lirik rujukan → lima C), Putaran 2 "≤ 1 jam" (gambar dan grafik; tandai rujukan; lewati bukti → bisa merangkum), Putaran 3 "4–5 jam pemula / ±1 jam berpengalaman" (re-implementasi virtual; tantang asumsi → rekonstruksi dari ingatan). Panah keluar "berhenti di sini" dari putaran 1 dan 2. Sitasi: "diadaptasi dari Keshav (2007), How to Read a Paper".

## 9. Kesalahan umum, miskonsepsi & tips debugging

**Miskonsepsi wajib (spesifikasi):**
1. *"Model terbesar selalu pilihan terbaik."* Tier ada karena kebutuhan berbeda; GPT-6 Luna dibuat untuk "focused, high-volume tasks" dengan harga 1/80 GPT-6.3 Astra. Pilihan model = kecukupan kualitas per biaya dan latensi (M45).
2. *"Butuh GPU mahal untuk mulai belajar."* Semua lab berjalan di browser/CPU; check_env lolos di laptop tanpa GPU NVIDIA.
3. *"Tutorial 2023 masih bisa disalin apa adanya."* Delapan pola kode populer gagal (§4.6), dibuktikan dengan introspeksi.
4. *"Open-weight berarti bebas dipakai untuk apa saja."* Lisensi beragam: MIT, Apache-2.0, lisensi khusus vendor, bergerbang persetujuan (Llama 4). Baca lisensi di repositori resmi, bukan di mirror (M20).
5. *"LLM adalah kotak hitam yang tidak bisa dilihat isinya."* Bobot dan aktivasi bisa dilihat dengan 18 tool di peta; yang sulit adalah menafsirkan (M41–M42).

**Miskonsepsi tambahan:** "Nama A3B berarti model 3B" (itu parameter aktif; memori mengikuti total); "Flash berarti kecil" (DeepSeek-V4.1-Flash 763,2 miliar parameter); "model card = system card" (berbeda tujuan, §2.4); "torch.cuda.is_available() False berarti instalasi rusak".

**Tips debugging setup:**

| Gejala | Penyebab paling mungkin | Perbaikan |
|---|---|---|
| `huggingface-cli: command not found` | CLI lama dihapus di huggingface_hub 1.0 | `hf download …`, `hf auth login` |
| `TypeError: … unexpected keyword argument 'evaluation_strategy'` | transformers v5 | `eval_strategy` |
| `ImportError: cannot import name 'AdamW' from 'transformers'` | v5 menghapusnya | `from torch.optim import AdamW` |
| `AttributeError: module 'torch.jit' has no attribute 'trace'` | torch 2.16 | `torch.export` / `torch.compile` |
| `UnpicklingError: Weights only load failed` | default `weights_only` | simpan `state_dict`/safetensors; `weights_only=False` hanya untuk berkas tepercaya |
| `pip install torch` di Linux mengunduh > 500 MB padahal tanpa GPU | wheel PyPI Linux = CUDA | `--index-url https://download.pytorch.org/whl/cpu` atau `--torch-backend=cpu` |
| `No module named pip` di venv uv | venv uv tanpa pip | `uv pip install --python .venv …` atau `uv venv --seed` |
| `Activate.ps1 cannot be loaded because running scripts is disabled` | execution policy PowerShell | aktivasi tidak wajib dengan uv; atau `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` (keputusan pengguna) |
| Resolver menolak numpy 2.5.5 | Python 3.11 | pakai Python 3.12 |
| Unduhan memenuhi drive C: | cache default di profil pengguna | set `HF_HOME` ke drive data sebelum mengunduh |
| `401 Unauthorized` saat unduh | repo bergerbang | minta akses di halaman model + `hf auth login` |
| Versi "lebih baru" terdeteksi lebih lama | perbandingan string | `packaging.version.Version` |
| `torch.get_num_threads()` hanya 4 | `OMP_NUM_THREADS=4` diset (venv kursus) | normal di mesin pembuat; di mesin sendiri default = core fisik |

## 10. Bank soal kuis

1. Model dense 7 miliar parameter disimpan dalam bf16. Berapa memori bobotnya (aturan praktis)?
   A) 3,5 GB · B) 7 GB · C) 14 GB · D) 28 GB — **jawaban: 2**. bf16 = 2 byte per parameter; 7 × 10⁹ × 2 = 14 × 10⁹ byte.
2. Apa arti "GPT-6 Luna" menurut dokumentasi OpenAI per 24 Des 2026?
   A) Tier terhemat untuk tugas terfokus bervolume tinggi · B) Model flagship OpenAI · C) Model open-weight OpenAI · D) Detektor halusinasi — **jawaban: 0**. OpenAI: "Our most efficient model for focused, high-volume tasks"; flagship-nya GPT-6.3 Astra.
3. Model MoE punya 117B parameter total dan 5,1B aktif, disimpan 4-bit. Memori bobot ≈ …
   A) 2,6 GB · B) 58,5 GB · C) 117 GB · D) 234 GB — **jawaban: 1**. Memori mengikuti total: 117 × 10⁹ × 0,5 byte = 58,5 GB.
4. Pada nama `Qwen4-35B-A3B`, angka 35B dan 3B berarti …
   A) 35 layer dan 3 head · B) 35B aktif, 3B total · C) generasi 35, revisi 3 · D) 35B total, 3B aktif per token — **jawaban: 3**. Notasi `…B-A…B`: total lalu aktif.
5. KV cache sebuah model: L = 32, n_kv = 8, d_head = 128, bf16, T = 4.096 token, B = 1. Berapa ukurannya?
   A) 0,13 GB · B) 0,54 GB · C) 1,07 GB · D) 4,3 GB — **jawaban: 1**. 2·32·8·128·2 = 131.072 byte per token × 4.096 = 536.870.912 byte ≈ 0,54 GB.
6. Di laptop tanpa GPU NVIDIA, `torch.cuda.is_available()` mengembalikan `False`. Artinya …
   A) Normal; kursus berjalan di CPU · B) Instalasi torch rusak · C) Harus memasang CUDA toolkit · D) Versi torch terlalu lama — **jawaban: 0**. Build CPU dan mesin tanpa GPU NVIDIA memang tidak punya CUDA.
7. Perintah `huggingface-cli download …` gagal dengan huggingface_hub 2.8.0. Mengapa?
   A) Butuh token · B) Hanya jalan di Linux · C) CLI itu dihapus sejak 1.0.0 dan diganti `hf` · D) Repo dihapus — **jawaban: 2**.
8. Di Python, `"5.27.1" < "5.3"` bernilai …
   A) `False`, karena 27 > 3 · B) `True`, karena string dibandingkan per karakter ('2' < '3') · C) `TypeError` · D) `True`, karena string pendek selalu lebih kecil — **jawaban: 1**. Pakai `packaging.version.Version`.
9. Menurut Keshav, setelah putaran pertama pembaca harus bisa menjawab …
   A) lima C: Category, Context, Correctness, Contributions, Clarity · B) semua bukti matematis · C) implementasi ulang · D) isi semua rujukan — **jawaban: 0**.
10. FFN biasa: d_model = 768, d_ff = 3.072, dua matriks tanpa bias. Varian GLU memakai tiga matriks dan jumlah parameter yang sama. Berapa d_ff varian GLU?
    A) 1.024 · B) 3.072 · C) 2.048 · D) 4.608 — **jawaban: 2**. 2·768·3072 = 4.718.592 = 3·768·d_ff → d_ff = 2.048.
11. Embedding token GPT-2 small: V = 50.257, d = 768. Berapa parameternya?
    A) 3,86 juta · B) 38,6 juta · C) 386 juta · D) 124 juta — **jawaban: 1**. 50.257 × 768 = 38.597.376.
12. Apa beda utama model card dan system card?
    A) Model card mendokumentasikan model (data, penggunaan, keterbatasan, lisensi); system card berfokus pada evaluasi keselamatan dan mitigasi model atau sistem, sering untuk model tertutup · B) Keduanya sama · C) System card hanya untuk model open-weight · D) Model card hanya berisi harga — **jawaban: 0**.
13. Kode training dijalankan 30 detik pada model mainan untuk membuktikan loss turun. Label yang tepat?
    A) `[dijalankan]` · B) `[introspeksi]` · C) `[tidak dijalankan]` · D) `[smoke]` — **jawaban: 3**.
14. Kamu memakai Linux tanpa GPU dan mengetik `pip install torch` (torch 2.16.0). Yang terjadi …
    A) Wheel CPU 132 MB · B) Wheel CUDA 547,2 MB beserta paket runtime CUDA 13.2 · C) Gagal karena tidak ada GPU · D) Wheel MPS — **jawaban: 1**. Pakai indeks `whl/cpu`.

## 11. Latihan & rancangan kode pendamping

**Latihan.**
1. *Periksa mesinmu.* Jalankan `python project/check_env.py`; catat versi Python, torch, transformers, jumlah thread, RAM. Jalankan ulang dengan `OMP_NUM_THREADS=2` dan bandingkan `torch.get_num_threads()`. Tulis satu kalimat: berapa core fisik mesinmu?
2. *Detektif nama model.* Pakai `lab-pembaca-nama-model` untuk lima nama pilihanmu, lalu buka model card resminya. Temukan satu kasus di mana angka di nama berbeda dari angka di berkas (contoh: Qwen4-35B-A3B vs 56,8 miliar) dan jelaskan sebabnya menurut model card.
3. *Tiga putaran.* Baca *GLU Variants Improve Transformer* (arXiv 2002.05202) dengan metode Keshav. Tulis lima C, temukan arti angka dalam kurung di Tabel 1, dan hitung ulang kesamaan parameter 4.718.592.

**`project/README.md` (pemilik M00).** Tujuan: peta berkas proyek `llm_mini` → modul pemilik. Isi yang diharapkan: (1) satu paragraf apa itu `llm_mini` dan urutan tumbuhnya (tokenizer → model → training → SFT → LoRA → DPO/GRPO → generasi → retrieval → agent → kuantisasi → serving → evaluasi → interpretability; CURRICULUM §4); (2) tabel 44 berkas dari `_swarm/OWNERSHIP.md` ("Berkas proyek benang merah") dengan kolom berkas | modul pemilik | tingkat verifikasi yang direncanakan; (3) cara menyiapkan lingkungan (tautan ke jalur `s-setup`) dan menjalankan `python project/check_env.py`; (4) aturan: satu berkas satu pemilik, training hanya `[smoke]`, label tingkat verifikasi di docstring; (5) cara menjalankan smoke test (`pytest project/tests -q`) begitu berkasnya ada. Tingkat verifikasi: dokumen; tautan dicek `check-page`. Builder menyalin tabel dari OWNERSHIP, bukan mengetik ulang.

**`project/check_env.py` (pemilik M00; versi Fase 0A sudah lolos, §4.1).** Antarmuka tetap: `python project/check_env.py`, kode keluar 0 bila inti lolos, 1 bila Python < 3.10 atau import torch/transformers gagal atau perkalian matriks salah. Usulan pelengkap (semuanya **peringatan**, tidak mengubah kode keluar): (a) tulis RAM dalam GiB karena dibagi 2^30; (b) cetak core fisik (`psutil.cpu_count(logical=False)`) dan catatan bila `OMP_NUM_THREADS` diset; (c) cetak akselerator lewat `torch.accelerator.current_accelerator()` dan `torch.backends.mps.is_available()`; (d) cek CLI `hf` dengan `shutil.which("hf")` dan versinya; (e) cek ruang kosong drive `HF_HOME` dengan `shutil.disk_usage` (peringatan < 20 GB, aturan praktis); (f) peringatan bila Python < 3.12 (pin numpy 2.5.5), transformers < 5, atau tokenizers ≥ 1.0 (belum teruji dengan transformers 5.27.1); (g) bandingkan versi dengan `packaging.version.Version`. Tingkat verifikasi: `[dijalankan]`; keluaran yang diharapkan di mesin pembuat = blok §4.1 ditambah baris peringatan "OMP_NUM_THREADS=4 (diset venv kursus)" dan "akselerator: tidak ada (CPU)".

**Berkas `modules/m00-orientasi/code/` (usulan, milik builder M00):**
- `cek_versi.py` — mencetak versi paket inti, mendemokan jebakan `"5.27.1" < "5.3"` vs `Version(...)`, dan sifat `TorchVersion`. `[dijalankan]`; keluaran yang diharapkan sama dengan §4.2.
- `muat_di_mesinku.py` — fungsi `mem(P, prec, L, nkv, dh, T, B, kv_prec, overhead, ram_gb) -> dict` identik dengan lab; tujuh vektor uji §7.4 sebagai `assert`. `[dijalankan]`.
- `urai_nama_model.py` — fungsi `parse(nama) -> dict` identik dengan lab; sembilan vektor uji §7.3 sebagai `assert`. `[dijalankan]`.

## 12. Video YouTube terverifikasi

Semua lolos `node tools/yt-verify.mjs` pada 2026-12-24 (`ok: true`, playable).

| ID | Judul persis | Kanal | Durasi | Tanggal | Bahasa | Bagian | Alasan cocok | Bukti |
|---|---|---|---|---|---|---|---|---|
| `LPZh9BOjkQs` | Large Language Models explained briefly | 3Blue1Brown | 7:58 | 2024-11-20 | Inggris | `s-siklus-hidup`, `s-peta-anatomi` | pengantar 8 menit: chatbot, pretraining, Transformer; ideal sebagai tontonan pertama | deskripsi: "A light intro to LLMs, chatbots, pretraining, and transformers"; embeddable |
| `zjkBMFhNj_g` | [1hr Talk] Intro to Large Language Models | Andrej Karpathy | 59:48 | 2023-11-22 | Inggris | `s-siklus-hidup` | inference vs training, finetuning menjadi asisten, scaling laws, tool use | chapter "00:00:20 LLM Inference", "00:04:17 LLM Training", "00:14:14 Finetuning into an Assistant", "00:25:43 LLM Scaling Laws" |
| `7xTGNNLPyMI` | Deep Dive into LLMs like ChatGPT | Andrej Karpathy | 3:31:23 | 2025-02-05 | Inggris | `s-siklus-hidup`, `s-peta-anatomi` | seluruh tumpukan: data pretraining, tokenisasi, I/O jaringan, inference, post-training | chapter "00:01:00 pretraining data (internet)", "00:07:47 tokenization", "00:26:01 inference", "00:59:23 pretraining to post-training" |
| `EWvNQjAaOHw` | How I use LLMs | Andrej Karpathy | 2:11:12 | 2025-02-27 | Inggris | `s-nama-model` | menjelaskan mengapa harus sadar model dan tier harga yang dipakai | chapter "00:18:03 Be aware of the model you're using, pricing tiers", "00:22:54 Thinking models and when to use them" |
| `733m6qBH-jI` | Stanford CS230: Deep Learning \| Autumn 2018 \| Lecture 8 - Career Advice / Reading Research Papers | Stanford Online | 1:04:47 | 2019-04-03 | Inggris | `s-baca-paper` | Andrew Ng tentang cara membaca paper riset; pelengkap metode Keshav | chapter "2:25 Reading Research Papers", "6:25 Reading One Paper"; **embeddable: false** → tautan keluar saja |

Catatan: contoh model di video 2023–2025 (ChatGPT, Llama 3.1, GPT-4o) sudah usang per Desember 2026; halaman harus menyebutnya agar pembaca tidak menganggapnya lineup terkini.

## 13. Referensi

**Paper**
- S. Keshav (2007). "How to Read a Paper". *ACM SIGCOMM Computer Communication Review* 37(3): 83–84. DOI https://doi.org/10.1145/1273445.1273458 (metadata Crossref) · PDF https://web.stanford.edu/class/ee384m/Handouts/HowtoReadPaper.pdf [dicek]
- N. Shazeer (2020). "GLU Variants Improve Transformer". arXiv https://arxiv.org/abs/2002.05202 · teks https://ar5iv.labs.arxiv.org/html/2002.05202 [dicek]
- M. Mitchell dkk. (2019). "Model Cards for Model Reporting". arXiv v1 5 Okt 2018, revisi 14 Jan 2019 (venue konferensi tidak dicek). https://arxiv.org/abs/1810.03993 [dicek: judul dan tanggal]
- J. Kaplan dkk. (2020). "Scaling Laws for Neural Language Models". https://arxiv.org/abs/2001.08361 [dicek: judul dan tanggal]
- DeepSeek-AI (2026). "DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence". https://arxiv.org/abs/2606.19348 [dicek: abstrak]
- Kimi Team (2026; 402 penulis menurut arXiv API). "Kimi K3: Open Frontier Intelligence", diajukan 27 Jul 2026 (v2 7 Agu 2026). https://arxiv.org/abs/2607.24653 [dicek: judul dan abstrak]

**Dokumentasi resmi**
- OpenAI models: https://developers.openai.com/api/docs/models.md · GPT-6 Luna https://developers.openai.com/api/docs/models/gpt-6-luna.md · changelog https://developers.openai.com/api/docs/changelog.md [dicek]
- Anthropic models overview: https://platform.claude.com/docs/en/models/overview.md · Fable 5.2/Mythos 5.2 https://platform.claude.com/docs/en/models/fable-5-2/whats-new-fable-5-2.md · release notes https://platform.claude.com/docs/en/release-notes/overview.md [dicek]
- Gemini models: https://ai.google.dev/gemini-api/docs/models.md.txt (dialihkan ke aistudio.google.com/docs/models.md) [dicek]
- uv + PyTorch: https://docs.astral.sh/uv/guides/integration/pytorch/ [dicek]
- PyTorch Get Started: https://pytorch.org/get-started/locally/ [dicek; teks statisnya usang, lihat §15]
- Indeks wheel PyTorch: https://download.pytorch.org/whl/cpu/torch/ (juga `cu132`, `cu135`, `xpu`) [dicek]
- Hugging Face CLI: https://huggingface.co/docs/huggingface_hub/en/guides/cli (dirujuk dari `hf download --help`)
- transformers v5 migration guide: https://raw.githubusercontent.com/huggingface/transformers/main/MIGRATION_GUIDE_V5.md [dicek]
- PyPI JSON per paket, mis. https://pypi.org/pypi/torch/2.16.0/json [dicek]

**Model card dan repositori**
- https://huggingface.co/openai/gpt-oss-120b · https://huggingface.co/mistralai/Mistral-Large-4-1T-A52B · https://huggingface.co/google/gemma-4-E4B-it · https://huggingface.co/Qwen/Qwen4-35B-A3B · https://huggingface.co/openai-community/gpt2 [dicek: README/config]
- https://huggingface.co/karpathy/tinyllamas [dicek: daftar berkas lewat dry-run]
- Repositori tool viewer (18 URL di sidecar `katalog_tool_viewer`), mis. https://github.com/lutzroeder/netron · https://github.com/TransformerLensOrg/TransformerLens · https://github.com/safety-research/circuit-tracer [dicek: commits.atom, releases.atom, LICENSE]

**Kurikulum pembanding dan explainer**
- https://cs336.stanford.edu/ · https://web.stanford.edu/class/cs224n/ · https://cme295.stanford.edu/syllabus/ · https://github.com/rasbt/LLMs-from-scratch · https://huggingface.co/learn/llm-course/chapter1/1 (toctree dari https://github.com/huggingface/course) · https://web.stanford.edu/~jurafsky/slp3/ [dicek]
- Explainer: https://bbycroft.net/llm · https://poloclub.github.io/transformer-explainer/ · https://animatedllm.github.io/ [dicek: HTTP 200]

**Cara membaca paper terpenting**
- *Keshav 2007.* Dua halaman; baca utuh sekali, lalu pakai sebagai daftar periksa. Fokus pada bagian 2 (tiga putaran) dan bagian 3 (survei literatur). Ujinya: bisakah kamu menjawab lima C untuk paper berikutnya dalam 10 menit?
- *Shazeer 2020.* Paper contoh yang ideal karena 5 halaman. Putaran 1 cukup abstrak + persamaan FFN; putaran 2 pada Tabel 1 dan klaim "matched for parameters and computation"; putaran 3 menghitung ulang faktor 2/3. Jangan mencari penjelasan teori: paper ini eksperimen murni.
- *Mitchell dkk. 2019.* Baca daftar bagian model card yang diusulkan (detail model, penggunaan, faktor, metrik, data evaluasi, data training, analisis kuantitatif, pertimbangan etis, peringatan) lalu bandingkan dengan model card Gemma 4 atau gpt-oss di Hugging Face: mana yang masih diisi vendor 2026? (Daftar bagian berasal dari ingatan atas paper; cek di putaran 2.)
- *DeepSeek-V4 2026.* Untuk M00 cukup putaran 1: abstrak memberi contoh nyata notasi total/aktif (1,6T/49B; 284B/13B) dan konteks 1 juta token; isi arsitekturnya milik M18–M20.

## 14. Glosarium modul

- **LLM** (*large language model*): model bahasa berbasis neural network berparameter sangat banyak yang dilatih memprediksi token berikutnya, lalu dibentuk lewat post-training untuk mengikuti instruksi.
- **Generative AI**: sistem AI yang menghasilkan konten baru (teks, gambar, audio, kode) dari distribusi yang dipelajari, bukan hanya mengklasifikasi masukan.
- **Model open-weight**: model yang bobotnya bisa diunduh dan dijalankan sendiri; lisensinya menentukan apa yang boleh dilakukan, dan data atau kode training belum tentu ikut dirilis.
- **Model tertutup**: model yang hanya bisa diakses lewat API atau produk vendor; bobot, arsitektur, dan jumlah parameternya tidak dipublikasikan.
- **Tier model**: kelas kemampuan–biaya dalam satu lineup vendor (mis. Astra/Sol/Terra/Luna; Fable/Opus/Sonnet/Haiku; Carbon/Neon/Helium); maknanya relatif terhadap lineup pada tanggal tertentu.
- **Parameter aktif**: jumlah parameter yang benar-benar dipakai untuk memproses satu token; pada model dense sama dengan total, pada MoE hanya bagian bersama ditambah expert yang dipilih router.
- **Inference**: memakai bobot yang sudah jadi untuk menghasilkan keluaran; bobot tidak berubah.
- **Training**: proses mengubah bobot model berdasarkan data dan fungsi loss.
- **Pretraining**: tahap training pertama, memprediksi token berikutnya pada korpus besar, menghasilkan base model.
- **Post-training**: semua training sesudah pretraining yang membentuk perilaku (SFT, preferensi, RL, reasoning).
- **Model card**: dokumen pendamping model yang menjelaskan detail model, data, penggunaan yang dimaksud, keterbatasan, evaluasi, dan lisensi (Mitchell dkk. 2019).
- **System card**: dokumen vendor tentang sebuah model atau sistem yang berfokus pada evaluasi keselamatan, kemampuan berisiko, dan mitigasi; umum untuk model frontier tertutup.
- **Virtual environment**: folder berisi interpreter dan paket Python terisolasi untuk satu proyek.
- **Tingkat verifikasi kode**: label pada setiap blok kode kursus: `[dijalankan]`, `[smoke]`, `[introspeksi]`, atau `[tidak dijalankan: alasan]`.

Istilah tambahan (tidak dimiliki modul lain):
- **Wheel**: berkas paket Python siap pasang (`.whl`) untuk kombinasi versi Python, OS, dan arsitektur tertentu.
- **Indeks paket**: server tempat pengelola paket mengambil wheel (PyPI; indeks PyTorch per akselerator seperti `whl/cpu`, `whl/cu132`).
- **HF_HOME**: variabel lingkungan yang menentukan lokasi cache Hugging Face; model disimpan di `HF_HOME/hub`.
- **Snapshot model**: versi model yang dibekukan dengan ID atau akhiran tetap (mis. `DeepSeek-V4-Pro-0813`) supaya perilakunya tidak berubah diam-diam.
- **Lima C**: lima pertanyaan Keshav setelah putaran pertama: Category, Context, Correctness, Contributions, Clarity.
- **Tool viewer**: perangkat lunak untuk melihat struktur, bobot, aktivasi, atau fitur model.

## 15. Catatan ketidakpastian & koreksi

**Belum terverifikasi atau hanya dari pramuka (jangan ditulis sebagai fakta baru tanpa cek):**
- Tanggal rilis GPT-6.2 Sol (2026-11-17), Claude Fable 5.2/Mythos 5.2 (2026-11-09), Claude Haiku 5.5 (2026-10-07), dan tanggal GA serta konteks/harga Gemini Carbon/Neon/Helium berasal dari pramuka S1 (sumber primer yang sama, tanggal yang sama) dan tidak terbaca ulang oleh R00; ditandai "(pramuka S1)" di sidecar. Yang terbaca ulang: GPT-6.3 Astra "Dec 11", GPT-6.1 Terra "Oct 26", GPT-6 Luna dan GPT-6 Sol "Sep 22", GPT-6 Astra "Sep 3" (changelog OpenAI; tahun disimpulkan dari konteks halaman = 2026), Claude Opus 5.6 dan Sonnet 5.6 "December 21, 2026".
- "Sejak torch 2.6" untuk default `weights_only=True`: catatan rilis GitHub v2.6.0 tidak terbaca otomatis; perilakunya diverifikasi di 2.16.0 dan tanggal 2.6.0 (2025-01-29) dari PyPI.
- Arti awalan "E" pada Gemma 4 (E2B, E4B): README hanya menyebut ukurannya; tafsiran "effective parameters" berasal dari konvensi Gemma 3n dan belum dicek di dokumen Gemma 4.
- Qwen4-35B-A3B: rincian 56,8 miliar kini terverifikasi (verifikator, 2026-12-24): README resmi "Number of Parameters: 35B with 3B activated, plus 20B n-gram embedding and 2B MTP".
- Total parameter DeepSeek-V4.1-Flash tidak disebut di sumber yang dibaca; 763,2 miliar adalah metadata safetensors HF (bisa mencakup modul tambahan seperti MTP).
- CS224N Winter 2026: hanya empat topik awal yang terbaca (word vectors, backprop & NN basics, LM & RNN, Transformers); sisa jadwal tidak terbaca otomatis.
- Daftar bagian model card Mitchell 2019 di §13 ditulis dari ingatan atas paper (hanya judul dan tanggal yang dicek).
- Label baris Tabel 1 Shazeer 2020: angka 1,997/1,677 (baris pertama, FFN_ReLU) dan nilai terbaik 1,942/1,633 terbaca; nilai 1,942/1,633 kini terpetakan ke baris FFN_GEGLU (verifikator, ar5iv, 2026-12-24); nilai baris SwiGLU tidak dicatat di sini.
- Kalimat dokumentasi Anthropic "1M tokens ≈ 555k words" berlaku untuk tokenizer Claude terkini dan teks berbahasa Inggris; rasio untuk Bahasa Indonesia tidak diukur di sini.

**Koreksi dan pembaruan terhadap spesifikasi, FACTS, dan catatan pramuka:**
1. *check_env.py* (versi Fase 0A) menulis RAM sebagai "GB" padahal membagi dengan 2^30 (GiB); "thread 4" berasal dari `OMP_NUM_THREADS=4` sitecustomize venv, bukan default torch (default di mesin ini 14). Usulan perbaikan di §11.
2. *FACTS §4 / spesifikasi M00*: lineup terverifikasi ulang dan cocok (Astra/Sol/Terra/Luna; Fable, Mythos di atas Opus/Sonnet/Haiku; Carbon/Neon/Helium). Tambahan: ID `gemini-helium` tidak memuat "4"; `gemini-4-hydrogen` masih tercantum di "All Gemini 4 models"; `gemini-4-argon` deprecated dan dialihkan ke Carbon.
3. *Nama tier bukan peringkat mutlak*: GPT-5.6 Sol adalah "GPT-5.6 flagship model"; di GPT-6, Astra di atas Sol. Spesifikasi lab nama sebaiknya menyebut tanggal lineup.
4. *Kolom ukuran model tertutup* di lab Pembaca Nama Model harus "tidak dipublikasikan" (spesifikasi menyebut "ukuran total dan aktif" tanpa pengecualian ini).
5. *Pramuka S4 §1*: Neuronpedia kini v2.27.11 (GitHub 2026-12-23; S4 menulis v2.27.10). Tanggal PyPI vs GitHub berbeda sehari untuk TransformerLens 4.5.0 (PyPI 2026-12-06, GitHub 2026-12-07) dan Captum 0.9.0 (2026-04-17 vs 2026-04-18) karena zona waktu; sidecar memakai tanggal PyPI (UTC).
6. *Halaman PyTorch Get Started*: teks statis yang terbaca menyebut "Stable (2.7.0)" dan "Python 3.10-3.14", bertentangan dengan PyPI torch 2.16.0 (`requires_python >=3.11`). Kursus memakai metadata PyPI; jangan mengutip teks statis halaman itu.
7. *uv*: biner mesin pembuat 0.8.17 (2025-09-10) jauh di belakang PyPI 0.14.0 (2026-12-17); pilihan `--torch-backend` di 0.8.17 berhenti di `cu129`, padahal indeks torch 2.16.0 adalah `cu132`/`cu135`. `-i/--index-url` berstatus deprecated di uv 0.8.17. Orchestrator boleh mempertimbangkan pembaruan uv (tidak dilakukan riset ini).
8. *Python yang direkomendasikan*: 3.12, bukan sekadar "≥ 3.10" (check_env) atau "≥ 3.11" (torch), karena numpy 2.5.5 yang dipin kursus meminta ≥ 3.12.
9. *Indeks ROCm*: tidak ditemukan torch 2.16.0 pada `rocm7.0` dan `rocm7.2`; nama indeks ROCm yang benar untuk 2.16 belum diketahui. Lab setup tidak boleh mengarang perintah ROCm.

**Kurikulum pembanding — topik yang terlewat (untuk orchestrator; matriks lengkap di sidecar `kurikulum_pembanding`):**
- *Pemrograman kernel GPU (Triton) dan profiling sistem* (CS336 "Kernels, Triton", tugas 2 "Systems"): kursus hanya punya konsep FlashAttention (M17) dan serving (M39). Wajar dilewati karena tanpa GPU; usul satu subbagian konseptual di M17 atau M39.
- *Fine-tuning untuk klasifikasi teks* (Raschka bab 6, HF course bab 3 dan 7): tidak ada modul eksplisit; usul satu lab di M14 atau M23.
- *Membangun dan membagikan demo* (HF course bab 9, Gradio/Spaces): tidak tercakup; M46 hanya arsitektur aplikasi.
- *Kurasi dataset dengan anotasi manusia* (HF course bab 10): sebagian di M15.
- *NLP klasik* (NER, parsing, QA ekstraktif; CS224N lama, SLP3): sengaja di luar cakupan.
- Yang tercakup baik: tokenisasi, arsitektur, scaling laws, data, SFT/RLHF/RLVR, reasoning, agent, evaluasi termasuk LLM-as-a-judge, diffusion LLM, looped transformer, multimodal, interpretability.

### Log verifikasi (24 December 2026)

Verifikator independen; sumber primer dibuka ulang pada 2026-12-24 (skrip di `.work/scratch/verifikasi-M00/`). Putusan: **benar**, **salah** (nilai benar + sumber), **sebagian**, atau **tidak dicek ulang**.

| # | Klaim | Putusan | Sumber | Perubahan |
|---|---|---|---|---|
| 1 | Kalimat halaman model OpenAI: Astra "flagship", Sol "to balance intelligence and cost", Luna "cost-sensitive, high-volume workloads"; Luna "Our most efficient model for focused, high-volume tasks" | benar | developers.openai.com/api/docs/models.md | — |
| 2 | GPT-5.6 Sol berlabel "GPT-5.6 flagship model for complex professional work" | benar | idem | — |
| 3 | Harga GPT-6.3 Astra 8/40, GPT-6.2 Sol 2/10, GPT-6.1 Terra 1/5, GPT-6 Luna 0,10/0,50 USD per 1M token | benar (tarif Standard konteks pendek; Batch 50%) | halaman model `gpt-6.3-astra`, `gpt-6.2-sol`, `gpt-6.1-terra`, `gpt-6-luna` | kualifikasi "Standard, konteks pendek" ditambahkan di §5 |
| 4 | Konteks 1.050.000 dan output maks 128.000 untuk keempat model GPT-6 | benar; halaman juga menyebut input maks 922.000 | idem | input maks ditambahkan di §5 |
| 5 | Knowledge cutoff: Luna dan GPT-6.3 Astra 18 Mei 2026; GPT-6.2 Sol dan GPT-6.1 Terra 1 Jun 2026 | benar | idem | — |
| 6 | Changelog: GPT-6 Astra Sep 3, GPT-6 Sol + GPT-6 Luna Sep 22, GPT-6.1 Terra Oct 26, GPT-6.3 Astra Dec 11 (tahun 2026 tertulis di judul bulan) | benar | developers.openai.com/api/docs/changelog.md | — |
| 7 | Harga Anthropic: Fable 5.2 8/40, Opus 5.6 4/20, Sonnet 5.6 2/10, Haiku 5.5 mulai 0,10/0,50 | benar | platform.claude.com/docs/en/models/overview.md | — |
| 8 | Konteks 1M, output 128K; cutoff Fable Jun 2026, Opus Okt 2026, Sonnet Okt 2026, Haiku Jun 2026 | benar | idem | — |
| 9 | Cache read 10% (2,5% Fable 5.2/5.1; 5% Opus 5.6/5.5, Sonnet 5.6/5.5); Batch API diskon 50% | benar | idem (catatan Pricing) | — |
| 10 | "1M tokens is roughly 555k words or 2.5M Unicode characters on the current tokenizer (introduced with Claude Opus 4.7)" | benar | idem | — |
| 11 | Claude Opus 5.6 dirilis 21 Des 2026 | benar; Sonnet 5.6 pada tanggal sama hanya konsisten (tanggal pensiun keduanya "Not sooner than December 21, 2027"), entri rilisnya tidak terbaca | release-notes/overview.md; models/overview.md | — |
| 12 | Kutipan Mythos 5.2 "same capabilities as Claude Fable 5.2" | salah kutip (makna sama): teks asli "offers the same capabilities only to organizations verified through Anthropic’s verification programs"; overview: $8/$40, "limited availability" | models/fable-5-2/overview.md; models/overview.md | kutipan di §2.4 diganti teks asli |
| 13 | Gemini 4: `gemini-4-carbon`, `gemini-4-neon`, `gemini-helium`; `gemini-4-hydrogen` masih tercantum; `gemini-4-argon` deprecated dan dialihkan ke carbon | benar (pengalihan berlaku 15 Des 2026); halaman Helium memuat "migration guidance from Gemini Hydrogen" | ai.google.dev/gemini-api/docs/models.md.txt; models/gemini-helium.md.txt | — |
| 14 | Versi terbaru, tanggal, dan `requires_python` 17 paket di §4.6 | benar (semua cocok) | pypi.org/pypi/<paket>/json | — |
| 15 | Tonggak versi: torch 2.6.0 2025-01-29; datasets 4.0.0 2025-07-09, 5.0.0 2026-06-05; huggingface_hub 1.0.0 2025-10-27, 2.0.0 2026-09-24; transformers 5.0.0 2026-01-26; trl 1.0.0 2026-03-30; sentence-transformers 5.0.0 2025-07-01, 6.0.0 2026-08-18; accelerate 1.0.0 2024-10-07; tokenizers 0.23.3 2026-10-09; uv 0.8.17 2025-09-10 | benar | pypi.org/pypi/<paket>/<versi>/json | — |
| 16 | TransformerLens 4.5.0 meminta transformers < 5.24 | benar (`transformers<5.24,>=5.9.0`) | pypi.org/pypi/transformer-lens/4.5.0/json | — |
| 17 | Ukuran wheel torch 2.16.0 cp312: Windows 126,0 MB, Linux x86-64 521,8 MB, macOS arm64 119,2 MB | **salah satuan**: angka itu MiB. Byte persis 132.153.894 / 547.194.962 / 125.016.191 = 132,2 / 547,2 / 125,0 MB | pypi.org/pypi/torch/2.16.0/json | diperbaiki di §0 butir 15, §2.6, §5, §10 soal 14, Fakta lintas modul |
| 18 | Dependensi CUDA wheel Linux: `cuda-toolkit==13.2.2`, `nvidia-cudnn-cu13`, khusus Linux | benar | idem (`requires_dist`) | — |
| 19 | Indeks PyTorch yang memuat torch 2.16.0 cp312: cpu (Win/Linux/macOS), cu132 dan cu135 (Win/Linux), xpu (Win/Linux); cu130, rocm7.0, rocm7.2 tidak | benar | download.pytorch.org/whl/<indeks>/torch/ | — |
| 20 | "transformers merilis minor hampir mingguan, torch tiap ±8 minggu" | **tidak tepat**: transformers 27 minor dalam 319 hari (±12 hari); torch 10 minor dalam 687 hari (±9,8 minggu) | hitungan dari tanggal PyPI (#14–15) | kalimat §2.5 diganti angka terhitung |
| 21 | Metadata safetensors dan lisensi 15 repo terbuka di sidecar (mis. DeepSeek-V4-Pro-0813 1.650,5; V4.1-Flash-1214 763,2; Qwen4-35B-A3B 56,8; Llama-4-Maverick 401,6, gated manual) | benar (15/15 cocok) | huggingface.co/api/models/<repo> | — |
| 22 | gpt-oss-120b 117B / 5,1B aktif, "fit into a single 80GB GPU"; gpt-oss-20b 21B / 3,6B | benar | README openai/gpt-oss-120b | — |
| 23 | Mistral Large 4: "49 billion active parameters per token (52 billion including embeddings and output layers)" | benar | README mistralai/Mistral-Large-4-1T-A52B | — |
| 24 | Rincian Qwen4-35B-A3B "20B n-gram embedding + 2B MTP" (sebelumnya hanya pramuka) | benar: "35B with 3B activated, plus 20B n-gram embedding and 2B MTP" | README Qwen/Qwen4-35B-A3B | §2.4 dan §15 diperbarui |
| 25 | Ukuran Gemma 4: E2B, E4B, 12B, 26B A4B, 31B; Apache-2.0 | benar; arti "E" tetap belum terverifikasi | README google/gemma-4-E4B-it; HF API | — |
| 26 | DeepSeek-V4 (arXiv 2606.19348): judul; V4-Pro 1,6T (49B aktif), V4-Flash 284B (13B), > 32T token, konteks 1 juta | benar | arXiv API (abstrak) | — |
| 27 | Kimi K3 (arXiv 2607.24653): judul, 2,8T / 104B aktif, konteks 1 juta, diajukan 27 Jul 2026 | benar; penulis tercatat "Kimi Team" + 401 lainnya | arXiv API | referensi §13 dilengkapi |
| 28 | Keshav 2007: ACM SIGCOMM CCR 37(3):83–84, DOI 10.1145/1273445.1273458; putaran 5–10 menit / sampai 1 jam / 4–5 jam pemula, ±1 jam berpengalaman; "virtually re-implement" | benar | api.crossref.org; PDF web.stanford.edu (teks diekstrak) | — |
| 29 | Shazeer 2020 (arXiv 2002.05202, 12 Feb 2020, satu penulis): d_ff 3072 → 2048; Tabel 1 "matched for parameters and computation"; baseline 1,997/1,677; 1,942/1,633 | benar; 1,942/1,633 ada di baris FFN_GEGLU | arXiv API; ar5iv | pemetaan GEGLU ditambahkan di §2.8 dan §15 |
| 30 | Mitchell dkk. 1810.03993 (v1 5 Okt 2018, v2 14 Jan 2019); Kaplan dkk. 2001.08361 (23 Jan 2020) | benar | arXiv API | — |
| 31 | Config GPT-2 (12/12/768/1024/50257); 124.439.808 parameter; 7.087.872 per blok; porsi embedding 31,65% (token + posisi) | benar | config.json HF; Python | — |
| 32 | Tujuh vektor uji kalkulator memori, KV cache (73.728 B/token; 131.072 B/token), FLOP 6×10²¹ vs 2×10¹², gpt-oss 10,2 vs 234 GFLOP, GLU 4.718.592, MoE mainan 8B/98B | benar; tetapi kasus 1–3 dan 5–7 memakai c = 0 tanpa menyebutnya, padahal default kontrol c = 10% | Python | klarifikasi c di §7.4; `overhead: 0` eksplisit di sidecar |
| 33 | Vektor uji graf (53 simpul, 91 garis, DAG, kedalaman maks 19, kedalaman per simpul, leluhur `rag` 26) dan tool viewer (7 pertanyaan, filter aktif/offline) | benar | Python atas sidecar | — |
| 34 | Jalur: Full 47/7.890, Inti 19/3.135, Researcher 31/5.280, Application 22/3.630, Multimodal 17/2.715, Infra 17/2.970; modul per bagian 6-4-4-8-4-8-4-2-7 | benar | `_course.json`, `modules.json` | — |
| 35 | Ukuran berkas `stories260K/` (1.056.540; 6.227; 1.061.090; 7.645; 2.804 byte) | benar | HF tree API | — |
| 36 | Signature `snapshot_download` (huggingface_hub 2.8.0), `torch.cuda.is_available() -> bool`, `get_num_threads() -> int`; `TorchVersion` vs `str`; API yang hilang (`torch.jit.script/trace`, `transformers.AdamW`, `encode_plus`, `evaluation_strategy`, `no_cuda`, `warmup_ratio`, `overwrite_output_dir`, `load_metric`, `trust_remote_code`) | benar | `inspect` di venv kursus | — |
| 37 | Bantuan CLI uv 0.8.17 (`uv venv` opsi; usage `uv pip install`; `--torch-backend` sampai cu129; `-i/--index-url` deprecated) dan `hf download` 2.8.0 (`--repo-type` termasuk kernel, `--format` auto/human/agent/json/quiet, `--max-workers` 8) | benar; status deprecated `--extra-index-url` tidak dicek ulang | `--help` di mesin pembuat | — |
| 38 | Lima video §12 (judul, kanal, durasi, tanggal, chapter; `733m6qBH-jI` tidak embeddable) | benar (semua `ok: true`, playable) | tools/yt-verify.mjs | — |
| 39 | SLP3 rilis 19 Agustus 2026, "finally has a chapter 1" | benar | web.stanford.edu/~jurafsky/slp3/ | — |
| 40 | Luna 80 kali lebih murah daripada GPT-6.3 Astra | benar (8/0,10 = 40/0,50 = 80) | hitungan dari #3 | — |

Tidak dicek ulang oleh verifikator (tetap tanggung jawab catatan asli): jadwal CS336/CS224N/CME295 dan jumlah bab HF LLM Course, versi Neuronpedia v2.27.11, `license_name` Llama 4 (API HF hanya menulis `other` + gated manual), isi perubahan shuffle streaming datasets 5.0, daftar API yang dihapus huggingface_hub 2.0, frontend `torch.jit` selain `script`/`trace`.

### Fakta lintas modul
- PyPI per 2026-12-24: torch 2.16.0 (2026-12-17, Python ≥ 3.11), transformers 5.27.1 (2026-12-11), tokenizers 1.0.0 (2026-12-15), datasets 5.2.0 (2026-11-09), accelerate 1.16.0 (2026-11-16), peft 0.22.0 (2026-11-19), trl 1.20.0 (2026-12-09), bitsandbytes 0.51.0 (2026-12-11), safetensors 0.8.0 (2026-06-09), sentence-transformers 6.3.0 (2026-11-11), huggingface_hub 2.8.0 (2026-12-17), tiktoken 0.14.0 (2026-08-17), sentencepiece 0.2.3 (2026-11-05), einops 0.8.2 (2026-01-26), torchinfo 1.8.0 (2023-05-14), uv 0.14.0 (2026-12-17), numpy 2.5.5 (Python ≥ 3.12) — pypi.org JSON, 2026-12-24
- Tonggak versi: torch 2.6.0 2025-01-29; datasets 4.0.0 2025-07-09; huggingface_hub 1.0.0 2025-10-27 dan 2.0.0 2026-09-24; transformers 5.0.0 2026-01-26; trl 1.0.0 2026-03-30; sentence-transformers 6.0.0 2026-08-18 — pypi.org JSON, 2026-12-24
- Wheel torch 2.16.0 cp312 di PyPI: Windows 132,2 MB (126,0 MiB) CPU saja; Linux x86-64 547,2 MB (521,8 MiB) dengan dependensi CUDA 13.2 (khusus Linux); macOS arm64 125,0 MB (119,2 MiB) — pypi.org/pypi/torch/2.16.0/json, 2026-12-24
- Indeks download.pytorch.org yang memuat torch 2.16.0 cp312: cpu (Windows, Linux, macOS), cu132 dan cu135 (Windows, Linux), xpu (Windows, Linux); cu130, rocm7.0, rocm7.2 tidak — download.pytorch.org/whl/<indeks>/torch/, 2026-12-24
- `torch.__version__` bertipe TorchVersion (perbandingan semantik); `transformers.__version__` str biasa (perbandingan string keliru) — introspeksi venv kursus, 2026-12-24 [mesin]
- `torch.get_num_threads()` di mesin pembuat: 14 tanpa OMP_NUM_THREADS (core fisik), 4 di venv kursus — introspeksi, 2026-12-24 [mesin]
- torch 2.16.0: `torch.load` default menolak objek Python sembarang (UnpicklingError "Weights only load failed"); `torch.accelerator.is_available()` tersedia — introspeksi, 2026-12-24 [mesin]
- huggingface_hub 2.8.0: `snapshot_download(repo_id, *, …, dry_run=False) -> str | list[DryRunFileInfo]`; `hf download --dry-run` tersedia — introspeksi, 2026-12-24 [mesin]
- karpathy/tinyllamas: stories260K.bin 1.056.540 byte, tok512.bin 6.227 byte, stories260K.pt 1.061.090 byte — snapshot_download dry_run, 2026-12-24 [mesin]
- uv di mesin pembuat 0.8.17; `uv pip install --torch-backend` ada (pilihan sampai cu129); `--index-url` deprecated → `--default-index` — `uv --help`, 2026-12-24 [mesin]
- Lineup OpenAI: GPT-6.3 Astra (flagship), GPT-6.2 Sol, GPT-6.1 Terra, GPT-6 Luna ("most efficient model for focused, high-volume tasks"); konteks 1.050.000, output 128.000 — developers.openai.com/api/docs/models.md, 2026-12-24
- Lineup Anthropic: Fable 5.2 ($8/$40), Opus 5.6 ($4/$20), Sonnet 5.6 ($2/$10), Haiku 5.5 (mulai $0,10/$0,50); Mythos 5.2 = kemampuan sama dengan Fable 5.2 untuk organisasi terverifikasi; konteks 1M, output 128K — platform.claude.com/docs/en/models/overview, 2026-12-24
- Lineup Gemini 4: gemini-4-carbon, gemini-4-neon, gemini-helium (penerus gemini-4-hydrogen); gemini-4-argon deprecated → carbon — ai.google.dev/gemini-api/docs/models, 2026-12-24
- gpt-oss-120b 117B total / 5,1B aktif; gpt-oss-20b 21B / 3,6B aktif — README huggingface.co/openai/gpt-oss-120b, 2026-12-24
- Mistral Large 4: 1T total, 49B aktif per token (52B termasuk embedding dan layer keluaran) — README huggingface.co/mistralai/Mistral-Large-4-1T-A52B, 2026-12-24
- DeepSeek-V4-Pro 1,6T (49B activated), V4-Flash 284B (13B activated), konteks 1 juta token, pretraining > 32T token — arXiv 2606.19348 (abstrak), 2026-12-24
- Kimi K3: 2,8T parameter MoE, 104B activated, konteks 1 juta token — arXiv 2607.24653 (abstrak), 2026-12-24
- Gemma 4 ukuran E2B, E4B, 12B, 26B A4B, 31B; Apache-2.0 — README huggingface.co/google/gemma-4-E4B-it, 2026-12-24
- Metadata safetensors HF (miliar parameter): DeepSeek-V4-Pro-0813 1.650,5; DeepSeek-V4.1-Flash-1214 763,2; Qwen4-35B-A3B 56,8; Kimi-K3.1-Pro 2.780,1; GLM-5.4 754,0; Llama-4-Maverick-17B-128E 401,6; gemma-4-E4B-it ±8,0 — huggingface.co/api/models, 2026-12-24
- Anthropic: "1M tokens is roughly 555k words or 2.5M Unicode characters on the current tokenizer (introduced with Claude Opus 4.7)" — platform.claude.com/docs/en/models/overview, 2026-12-24
- Keshav, "How to Read a Paper", ACM SIGCOMM CCR 37(3):83–84, 2007; tiga putaran 5–10 menit / ≤ 1 jam / 4–5 jam (pemula) — Crossref + PDF, 2026-12-24
- Jalur kursus: Full 47 modul 7.890 menit; Inti 19/3.135; Researcher 31/5.280; Application 22/3.630; Multimodal 17/2.715; Infra 17/2.970 — _swarm/modules.json, 2026-12-24
- Kurikulum pembanding terbaru: CS336 Spring 2026, CS224N Winter 2026, CME295 Autumn 2026 (9 kuliah), SLP3 rilis 19 Agustus 2026, HF LLM Course 12 bab + setup — situs resmi, 2026-12-24
