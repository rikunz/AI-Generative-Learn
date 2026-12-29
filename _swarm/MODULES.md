# Daftar modul — Generative AI Engineering

<!-- TURUNAN: dibuat oleh `node tools/plan.mjs sync`. Jangan disunting manual; ubah _swarm/curriculum/ lalu jalankan sync. -->

47 modul · 132 jam · 260 lab (52 lab 3D) · 837 istilah · 500 kartu fungsi · 45 berkas proyek · 22 kandidat video.

Spesifikasi lengkap tiap modul ada di `_swarm/curriculum/MNN-<slug>.md`. Kolom "Cakupan" adalah ringkasan satu kalimat untuk mengetahui batas modul tetangga.

## Bagian I — Orientasi & Fondasi

| Kode | Modul | Gel. | Menit | Prasyarat | Lab (3D) | Cakupan |
|---|---|---|---|---|---|---|
| M00 | **Orientasi, Peta Jalan & Setup**<br>`modules/m00-orientasi/` | 1 | 90 | — | 5 (1) | Peta kursus dan cara memakainya, siklus hidup sebuah LLM, peta anatomi yang dipakai ulang di semua modul, cara membaca nama dan tier model 2026, setup lingkungan CPU, peta tool viewer untuk melihat isi model, dan cara membaca paper. |
| M01 | **Sejarah & Evolusi AI Generatif Teks (1948–2026)**<br>`modules/m01-sejarah-evolusi/` | 1 | 105 | M00 | 5 (1) | Dari eksperimen Shannon 1948 sampai lanskap Desember 2026: pergeseran paradigma dan mengapa terjadi (data, compute, algoritma, post-training), empat generasi blok arsitektur, serta jawaban berbasis bukti atas pertanyaan 'mengapa AI makin kuat'. |
| M02 | **Matematika Vektor: Dot Product, Matriks & Ruang Berdimensi Tinggi**<br>`modules/m02-vektor-ruang/` | 1 | 150 | M00 | 6 (2) | Vektor, dot product, cosine, matriks sebagai transformasi, shape tensor, broadcasting, einsum, SVD dan low-rank, serta geometri dimensi tinggi. Bahasa matematika minimum untuk seluruh kursus. |
| M03 | **Probabilitas, Teori Informasi & Language Model N-gram**<br>`modules/m03-probabilitas-ngram/` | 1 | 165 | M02 | 6 (1) | Probabilitas bersyarat, chain rule, MLE, entropy, cross-entropy, KL, perplexity, softmax dan temperature, lalu language model n-gram ala Shannon lengkap dengan smoothing dan batasnya. Mendefinisikan apa itu 'memprediksi token berikutnya'. |
| M04 | **Neuron, Fully Connected Layer & MLP**<br>`modules/m04-neuron-mlp/` | 1 | 180 | M02 | 7 (2) | Anatomi satu neuron dan satu fully connected layer (y = Wx + b): shape, parameter, geometri, aktivasi, MLP, dan cara melihat isi layer dengan tool viewer. Menunjukkan bahwa hampir semua parameter LLM adalah matriks layer semacam ini. |
| M05 | **Backpropagation, Autograd & Optimisasi**<br>`modules/m05-backprop-optimisasi/` | 1 | 195 | M04 | 7 (1) | Bagaimana bobot belajar: gradien, backprop di graf komputasi, autograd dari nol, SGD sampai AdamW, learning-rate schedule, inisialisasi, vanishing/exploding gradient, regularisasi, dan cara mendiagnosis training. |

## Bagian II — Teks menjadi Vektor

| Kode | Modul | Gel. | Menit | Prasyarat | Lab (3D) | Cakupan |
|---|---|---|---|---|---|---|
| M06 | **Tokenisasi: dari Karakter ke BPE**<br>`modules/m06-tokenisasi/` | 2 | 165 | M03 | 7 (1) | Bagaimana teks menjadi deretan bilangan: Unicode dan UTF-8, karakter vs kata vs subword, BPE (training dan encoding), WordPiece, Unigram, special token, serta dampaknya pada biaya, panjang konteks, dan kemampuan model, termasuk untuk Bahasa Indonesia. |
| M07 | **Word Embedding Klasik & Geometri Ruang Vektor**<br>`modules/m07-embedding-kata/` | 2 | 180 | M02, M03, M05 | 7 (1) | Dari one-hot dan hipotesis distribusional ke PMI + SVD, word2vec (skip-gram dengan negative sampling), GloVe, dan fastText; geometri ruang embedding (tetangga, analogi, bias); serta cara memvisualkannya dengan PCA, t-SNE, dan UMAP tanpa tertipu. |
| M08 | **Neural Language Model, RNN, LSTM & GRU**<br>`modules/m08-rnn-lstm/` | 2 | 165 | M05, M07 | 6 (1) | Neural language model pertama (Bengio 2003), RNN dan backprop through time, mengapa gradien memudar, LSTM dan GRU gate demi gate, char-RNN, ELMo, dan batas model rekuren yang membuka jalan bagi attention. |
| M09 | **Seq2seq & Lahirnya Attention**<br>`modules/m09-seq2seq-attention/` | 2 | 150 | M08 | 6 (1) | Encoder–decoder untuk terjemahan, masalah bottleneck vektor tetap, attention Bahdanau dan Luong sebagai soft alignment, tiga cara memandang attention, beam search, BLEU, dan jalan menuju 'Attention Is All You Need'. |

## Bagian III — Transformer Layer demi Layer

| Kode | Modul | Gel. | Menit | Prasyarat | Lab (3D) | Cakupan |
|---|---|---|---|---|---|---|
| M10 | **Self-Attention & Multi-Head Attention**<br>`modules/m10-self-attention/` | 2 | 195 | M07, M09 | 7 (1) | Scaled dot-product attention dari nol: Q, K, V, alasan pembagi akar d, causal mask, multi-head, cross-attention, kompleksitas, dan cara membaca peta attention dengan benar. Memakai bobot attention GPT-2 sungguhan. |
| M11 | **Informasi Posisi: Sinusoidal sampai RoPE**<br>`modules/m11-posisi/` | 2 | 150 | M10 | 6 (2) | Mengapa attention buta urutan dan bagaimana posisi disuntikkan: sinusoidal, embedding posisi terlatih, bias relatif, ALiBi, dan RoPE (diturunkan penuh), serta ekstrapolasi ke konteks yang lebih panjang dari data training. |
| M12 | **Blok Transformer: Residual Stream, Normalisasi & FFN**<br>`modules/m12-blok-transformer/` | 2 | 195 | M05, M10, M11 | 7 (2) | Isi satu blok selain attention: residual stream, LayerNorm dan RMSNorm, pre-LN vs post-LN, FFN (GELU sampai SwiGLU) sebagai memori key–value, embedding dan unembedding, lalu menghitung parameter dan FLOPs seluruh model dari konfigurasinya. |
| M13 | **GPT dari Nol: Model, Training Loop & Sampling**<br>`modules/m13-gpt-dari-nol/` | 2 | 210 | M06, M12 | 7 (1) | Merakit GPT lengkap dalam beberapa ratus baris: konfigurasi, model, penyiapan data, training loop beranotasi (kode saja, tidak dilatih), generasi dengan KV cache, memuat bobot GPT-2, dan menelusuri setiap tensor model 260 ribu parameter yang berjalan di browser. |

## Bagian IV — Pretraining & Arsitektur Modern

| Kode | Modul | Gel. | Menit | Prasyarat | Lab (3D) | Cakupan |
|---|---|---|---|---|---|---|
| M14 | **Paradigma Pretraining: BERT, GPT, T5 & Kemenangan Decoder-only**<br>`modules/m14-pretraining-keluarga/` | 3 | 150 | M13 | 5 (1) | Tiga objektif pretraining (causal, masked, denoising seq2seq), transfer learning, encoder vs decoder vs encoder–decoder, mengapa decoder-only menang, munculnya in-context learning, dan cara membaca keluarga model 2018–2026. |
| M15 | **Data untuk LLM: Korpus, Kurasi, Sintetis & Lisensi**<br>`modules/m15-data-llm/` | 3 | 150 | M06, M14 | 5 (1) | Dari mana triliunan token berasal dan bagaimana diolah: sumber data, pipeline kurasi, deduplikasi, filter kualitas, data sintetis, kontaminasi benchmark, hitungan skala penyimpanan, lisensi dan privasi, serta sumber data Bahasa Indonesia. |
| M16 | **Training Skala Besar & Scaling Laws**<br>`modules/m16-training-skala/` | 3 | 210 | M13, M15 | 6 (1) | Apa yang berubah saat training naik dari ribuan ke triliunan parameter: resep optimisasi, presisi, matematika memori, training terdistribusi, FLOPs, scaling laws, biaya, cara membaca kurva loss, dan dinamika training yang ditonton lewat checkpoint publik. Semua kode ditulis dan dijelaskan, tidak dilatih. |
| M17 | **Efisiensi Attention: KV Cache, GQA, MLA & FlashAttention**<br>`modules/m17-efisiensi-attention/` | 3 | 165 | M12, M13 | 6 (1) | Teknik 2019–2025 yang membuat attention penuh tetap terjangkau: matematika memori KV cache, MQA dan GQA, MLA (KV laten low-rank), FlashAttention, sliding window lokal–global, dan attention sink. Dasar untuk memahami attention konteks sejuta token. |
| M18 | **Attention untuk Konteks Sejuta Token: Sparse, Linear & Compressed**<br>`modules/m18-attention-sejuta-token/` | 3 | 180 | M17 | 5 (1) | Mixer urutan yang dipakai flagship terbuka 2026 untuk konteks sejuta token: attention jarang dengan indexer, KV terkompresi, dan linear attention berbasis delta rule yang dipasang hibrida dengan attention penuh. Apa gagasannya, apa yang diklaim, dan apa batasnya. |
| M19 | **Mixture of Experts**<br>`modules/m19-mixture-of-experts/` | 3 | 180 | M12, M16 | 5 (1) | MoE dari gagasan 1991 sampai model terbuka triliunan parameter: router dan top-k, load balancing dengan dan tanpa auxiliary loss, shared expert, MoE sangat jarang, hitungan parameter total vs aktif, serta dampaknya pada training dan serving. |
| M20 | **Bedah Model Terbuka: dari config.json ke Diagram**<br>`modules/m20-bedah-model-terbuka/` | 3 | 180 | M17, M18, M19 | 5 (1) | Keterampilan membedah model nyata: membaca config.json dan model card, menggambar arsitekturnya, menghitung parameter sampai cocok persis dengan angka resmi, lalu menerapkannya pada model terbuka 2019–2026, termasuk komponen baru seperti n-gram embedding dan multi-token prediction. |
| M21 | **Di Luar Transformer Autoregresif: SSM, Diffusion LM, Loop & Memori**<br>`modules/m21-arsitektur-alternatif/` | 3 | 165 | M13, M18 | 5 (1) | Peta arsitektur di luar Transformer autoregresif: state-space model dan RNN generasi baru, diffusion language model, model berulang-kedalaman dan loop, memori saat inferensi, model tingkat byte, dan prediksi di ruang embedding. Mana yang sudah dikirim dalam produk dan mana yang masih riset. |

## Bagian V — Post-training & Reasoning

| Kode | Modul | Gel. | Menit | Prasyarat | Lab (3D) | Cakupan |
|---|---|---|---|---|---|---|
| M22 | **Instruction Tuning & Format Chat**<br>`modules/m22-instruction-tuning/` | 4 | 165 | M13, M14 | 5 (1) | Dari base model yang hanya melanjutkan teks menjadi asisten: supervised fine-tuning, template chat dan special token, loss hanya pada giliran asisten, system prompt, channel thinking, format pemanggilan tool, dan data instruksi. Kode training ditulis lengkap dan hanya di-smoke-test. |
| M23 | **Fine-tuning Efisien: LoRA, QLoRA & Model Merging**<br>`modules/m23-peft-lora/` | 4 | 165 | M22 | 5 (1) | Menyesuaikan model tanpa melatih semua bobot: LoRA diturunkan dari aproksimasi low-rank, pilihan rank, alpha, dan modul target, QLoRA, varian seperti DoRA, penggabungan adapter dan model, lupa katastrofik, dan kenyataan 2026 bahwa fine-tuning hanya tersedia untuk model terbuka. |
| M24 | **Belajar dari Preferensi & Reward: RLHF, DPO, GRPO**<br>`modules/m24-preferensi-rl/` | 4 | 195 | M22 | 5 (1) | Post-training di luar meniru contoh: policy gradient dari nol, RLHF dengan reward model, DPO diturunkan penuh, GRPO dan RL dengan reward terverifikasi, RL untuk agent tugas panjang, reward hacking, dan apa yang dinyatakan lab tentang peran RL pada model 2026. |
| M25 | **Reasoning Models & Test-time Compute**<br>`modules/m25-reasoning/` | 4 | 165 | M22, M24 | 5 (1) | Dari chain-of-thought sebagai trik prompt ke reasoning sebagai kemampuan terlatih dan sumber daya yang bisa diatur: self-consistency dan pencarian, reasoning model hasil RL, kontrol effort, thinking yang dipertahankan dan terenkripsi, efisiensi token, faithfulness, dan penalaran laten. |

## Bagian VI — Memakai Model: Decoding, Konteks, Pengetahuan & Agent

| Kode | Modul | Gel. | Menit | Prasyarat | Lab (3D) | Cakupan |
|---|---|---|---|---|---|---|
| M26 | **Decoding, Sampling & Structured Output**<br>`modules/m26-decoding-sampling/` | 5 | 165 | M13 | 5 (1) | Dari logit ke teks: greedy, beam, temperature, top-k, top-p, min-p, penalti pengulangan, constrained decoding untuk keluaran terstruktur, logprobs, speculative decoding, dan kenyataan 2026 bahwa API frontier menyembunyikan hampir semua tombol ini. Semua lab berjalan pada model lokal. |
| M27 | **Prompting & Context Engineering**<br>`modules/m27-prompting-konteks/` | 5 | 150 | M22, M26 | 5 (1) | Mengisi context window dengan benar: struktur prompt, few-shot, desain system prompt, konteks sebagai anggaran, kegagalan pada konteks panjang, prompt caching, compaction dan context editing, memori di luar konteks, dan optimasi prompt otomatis. |
| M28 | **Embedding Modern & Vector Search**<br>`modules/m28-embedding-vector-search/` | 5 | 180 | M07, M14 | 6 (2) | Dari vektor kata ke vektor kalimat dan dokumen: embedding kontekstual, training kontrastif, model embedding 2026, Matryoshka, late interaction dan reranker, lalu pencarian tetangga terdekat (HNSW, IVF, product quantization), vector database, dan hybrid search. |
| M29 | **Retrieval-Augmented Generation**<br>`modules/m29-rag/` | 5 | 165 | M27, M28 | 5 (1) | Memberi model pengetahuan yang tidak ada di bobotnya: pipeline RAG dari chunking sampai jawaban bersitasi, query rewriting, reranking, contextual retrieval, RAG agentic, evaluasi RAG, perbandingan dengan konteks panjang, dan pola kegagalannya. |
| M30 | **Halusinasi, Kalibrasi & Kejujuran**<br>`modules/m30-halusinasi/` | 5 | 180 | M26, M29 | 6 (1) | Mengapa model mengarang dan bagaimana itu ditekan, dalam enam lapis: insentif dan skema skor, abstain dan kalibrasi, mekanisme internal, grounding dan sitasi, waktu reasoning dan verifikasi, serta kejujuran agentic. Termasuk cara mengukurnya dan cara membaca angka vendor. |
| M31 | **Tool Use, Function Calling & MCP**<br>`modules/m31-tool-use-mcp/` | 5 | 165 | M22, M26, M27 | 5 (1) | Bagaimana model bertindak di luar teks: skema tool, loop pemanggilan, argumen terstruktur, tool bawaan (pencarian, eksekusi kode, computer use), protokol MCP versi stateless, A2A, Agent Skills, tool search, dan keamanan tool. |
| M32 | **Agent: Loop, Memori & Keandalan**<br>`modules/m32-agent/` | 5 | 165 | M25, M31 | 5 (1) | Dari satu pemanggilan tool ke agent yang bekerja sendiri: loop amati–pikir–bertindak, perencanaan, memori, matematika keandalan tugas berlangkah banyak, benchmark agent dan time horizon, keamanan, dan kapan agent bukan jawaban. |
| M33 | **Harness Engineering: Agent untuk Tugas Panjang**<br>`modules/m33-harness-agent/` | 5 | 165 | M27, M32 | 5 (1) | Rekayasa di sekitar model yang membuat agent sanggup bekerja berjam-jam: orkestrasi orchestrator–subagent, isolasi konteks, memori berkas dan skill, sandbox, checkpoint dan resume, anggaran tugas, verifikasi mandiri, platform agent terkelola, dan biaya. Studi kasus: swarm yang membangun kursus ini. |

## Bagian VII — Multimodal

| Kode | Modul | Gel. | Menit | Prasyarat | Lab (3D) | Cakupan |
|---|---|---|---|---|---|---|
| M34 | **Vision–Language Models**<br>`modules/m34-vision-language/` | 6 | 165 | M10, M14, M22 | 5 (1) | Bagaimana LLM melihat: gambar menjadi patch dan token, encoder visi dan training kontrastif, projector ke ruang embedding LLM, resolusi dinamis dan kompresi token, posisi 2D dan 3D, model multimodal native dan tanpa encoder, pemahaman dokumen dan video, serta halusinasi visual. |
| M35 | **Audio, Speech & Model Omni Real-time**<br>`modules/m35-audio-omni/` | 6 | 135 | M34 | 5 (1) | Bagaimana LLM mendengar dan berbicara: suara menjadi token lewat codec neural, pipeline berantai vs speech-to-speech, desain Thinker–Talker, model full-duplex, anggaran latensi percakapan, dan API real-time. Rincian pengolahan suara ada di kursus AI Voice. |
| M36 | **Generasi Gambar & Video di dalam LLM**<br>`modules/m36-generasi-multimodal/` | 6 | 150 | M26, M34 | 5 (1) | Tiga pola model yang menghasilkan gambar dan video dari sebuah LLM: token gambar diskret autoregresif, autoregresif dengan kepala diffusion atau flow, dan diffusion terpisah yang memakai LLM sebagai text encoder. Apa yang diungkap vendor, apa yang tidak, dan hitungan token video. |
| M37 | **World Model & Vision-Language-Action**<br>`modules/m37-world-model-vla/` | 6 | 135 | M26, M34 | 5 (1) | Dari token ke tindakan di dunia fisik dan simulasi: world model yang memprediksi keadaan berikutnya, model vision-language-action yang mengeluarkan aksi robot, token aksi vs action expert kontinu, arsitektur dua sistem, dan status bidang ini pada tanggal riset. |

## Bagian VIII — Efisiensi & Deployment

| Kode | Modul | Gel. | Menit | Prasyarat | Lab (3D) | Cakupan |
|---|---|---|---|---|---|---|
| M38 | **Kuantisasi, Distilasi & Model Kecil**<br>`modules/m38-kuantisasi-distilasi/` | 6 | 165 | M13, M17 | 5 (1) | Membuat model muat dan cepat: representasi angka, kuantisasi pasca-training dan saat training, format rilis (GGUF, float 4-bit dan 8-bit, per jenis modul), model ternary, distilasi dan upaya mencegahnya, model kecil, serta cara mengukur dampaknya. Lab mengkuantisasi bobot model nyata di browser. |
| M39 | **Inference Engine & Serving**<br>`modules/m39-inference-serving/` | 6 | 180 | M17, M26, M38 | 5 (1) | Menyajikan model ke banyak pengguna: anatomi latensi (TTFT, TPOT), continuous batching, KV cache berhalaman dan prefix caching, speculative decoding di sisi server, mesin inferensi yang aktif, perangkat keras, API streaming, perencanaan kapasitas dan biaya, serta observability. |

## Bagian IX — Evaluasi, Interpretability, Safety & Industri

| Kode | Modul | Gel. | Menit | Prasyarat | Lab (3D) | Cakupan |
|---|---|---|---|---|---|---|
| M40 | **Evaluasi LLM**<br>`modules/m40-evaluasi/` | 7 | 180 | M03, M22, M26 | 5 (1) | Mengukur kemampuan model dengan benar: dari perplexity ke benchmark, siklus hidup benchmark yang makin pendek, kontaminasi dan kejenuhan, pelaporan skor bersama biaya dan harness, statistik (interval kepercayaan, uji berpasangan), juri model, arena, evaluasi Bahasa Indonesia, dan membangun evaluasi sendiri. |
| M41 | **Interpretability I: Lens, Probing, Patching & Circuit**<br>`modules/m41-interp-dasar/` | 7 | 195 | M12, M13 | 6 (1) | Membedah model dari dalam dengan alat yang bisa dijalankan sendiri: residual stream sebagai ruang kerja, logit lens, analisis dan ablasi head, activation patching, probing, induction head, dan sirkuit. Hampir semua lab berjalan langsung pada model 260 ribu parameter di browser. |
| M42 | **Interpretability II: Superposition, SAE, Attribution Graph & Steering**<br>`modules/m42-interp-fitur/` | 7 | 195 | M41 | 6 (1) | Dari neuron ke fitur: polisemantik dan superposition, sparse autoencoder, transcoder dan attribution graph, steering dan vektor persona, riset introspeksi, serta kritik dan hasil negatif yang membentuk arah bidang ini pada 2025–2026. |
| M43 | **Safety, Alignment, Keamanan & Regulasi**<br>`modules/m43-safety-regulasi/` | 7 | 165 | M24, M30, M32 | 5 (1) | Risiko dan pengamannya, dari sisi pertahanan: peta risiko, jailbreak dan prompt injection, guardrail berlapis, red teaming, alignment dan perilaku yang dikhawatirkan, kerangka keselamatan vendor dan model bergerbang akses, serta regulasi termasuk Indonesia. |
| M44 | **Bedah Model Frontier: Mengapa Mereka Kuat**<br>`modules/m44-frontier-2026/` | 7 | 180 | M19, M20, M25, M30, M40 | 5 (1) | Menjawab pertanyaan pemilik kursus secara langsung: mengapa model seperti DeepSeek, GPT-6 (dari Luna sampai Astra), dan Claude (Opus, Fable) kuat. Enam alasan yang didukung dokumen resmi, studi kasus per keluarga, perbandingan terbuka dan tertutup, dan disiplin memisahkan yang dinyatakan resmi dari spekulasi. |
| M45 | **Ekonomi LLM & Memilih Model**<br>`modules/m45-ekonomi-model/` | 7 | 135 | M39, M40, M44 | 5 (1) | Uang di balik token: anatomi harga API, biaya per tugas sebagai satuan yang bermakna, tren harga yang tidak selalu turun, perbandingan model terbuka yang di-host sendiri dengan API, gambaran compute dan chip, serta kerangka memilih dan merutekan model. |
| M46 | **LLMOps, Produk, Karier Riset & Capstone**<br>`modules/m46-llmops-capstone/` | 7 | 210 | M29, M33, M39, M40, M43 | 5 (1) | Dari prototipe ke produk dan dari pembaca ke praktisi: arsitektur aplikasi, gateway dan routing, evaluasi di CI, observability, kontrol biaya, keputusan prompt vs RAG vs fine-tuning vs agent, rilis dan rollback, peta karier dan cara meneliti, lalu tiga pilihan capstone berrubrik. |

## Gelombang

| Gel. | Nama | Modul | Jumlah | Catatan |
|---|---|---|---|---|
| 1 | Fondasi | M00–M05 | 6 | Orientasi, sejarah, matematika, probabilitas, neural network. Hasil: pembaca siap masuk ke teks. |
| 2 | Dari teks ke Transformer | M06–M13 | 8 | Tokenisasi, embedding, RNN, attention, blok Transformer, GPT dari nol. Hasil: pembaca bisa menulis dan menelusuri GPT. |
| 3 | Pretraining & arsitektur modern | M14–M21 | 8 | Paradigma pretraining, data, skala, efisiensi attention, attention konteks sejuta token, MoE, bedah model terbuka, arsitektur alternatif. |
| 4 | Post-training & reasoning | M22–M25 | 4 | Instruction tuning, LoRA, RLHF/DPO/GRPO, reasoning model. |
| 5 | Memakai model | M26–M33 | 8 | Decoding, context engineering, embedding modern, RAG, halusinasi, tool use, agent, harness untuk tugas panjang. |
| 6 | Multimodal & efisiensi | M34–M39 | 6 | VLM, audio/omni, generasi multimodal, world model dan VLA, kuantisasi, serving. |
| 7 | Evaluasi, interpretability, safety & industri | M40–M46 | 7 | Evaluasi, dua modul interpretability, safety, bedah model frontier, ekonomi dan pemilihan model, LLMOps dan capstone. |

## Jalur belajar

- **Full (direkomendasikan)** (47 modul): Semua modul berurutan: dari vektor sampai siap riset dan industri. 
- **Inti: dari nol sampai GPT** (19 modul): Tulang punggung kursus untuk pemula: matematika, neural network, tokenisasi, embedding, attention, Transformer, GPT dari nol, lalu pretraining, skala, chat, dan decoding. \
  M00, M01, M02, M03, M04, M05, M06, M07, M08, M09, M10, M11, M12, M13, M14, M15, M16, M22, M26
- **LLM Researcher: membangun & membedah** (31 modul): Jalur Inti ditambah data, arsitektur modern, MoE, post-training, reasoning, evaluasi, interpretability, dan bedah model frontier. \
  M00, M01, M02, M03, M04, M05, M06, M07, M08, M09, M10, M11, M12, M13, M14, M15, M16, M17, M18, M19, M20, M21, M22, M23, M24, M25, M26, M40, M41, M42, M44
- **LLM Application Engineer** (22 modul): Memakai model untuk produk: token, attention secukupnya, chat, LoRA, decoding, context engineering, RAG, halusinasi, tool, agent dan harness, serving, evaluasi, safety, ekonomi, LLMOps. \
  M00, M01, M06, M07, M10, M13, M14, M22, M23, M26, M27, M28, M29, M30, M31, M32, M33, M39, M40, M43, M45, M46
- **Multimodal** (17 modul): Tulang punggung Transformer lalu vision–language, audio/omni, generasi multimodal, world model dan VLA. \
  M00, M01, M06, M07, M10, M11, M12, M13, M14, M22, M26, M34, M35, M36, M37, M40, M44
- **Inference & Infra Engineer** (17 modul): Anatomi model, biaya komputasi, efisiensi attention, konteks sejuta token, MoE, kuantisasi, serving, ekonomi. \
  M00, M02, M04, M10, M12, M13, M16, M17, M18, M19, M20, M26, M38, M39, M40, M45, M46
