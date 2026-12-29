# R01 — Sejarah & Evolusi AI Generatif Teks (1948–2026)
> Riset swarm • Tanggal: 2026-12-24 • Modul: modules/m01-sejarah-evolusi/ • Status: final

Sidecar: `research/data/R01-sejarah-evolusi.json` (162 kB, 10 dataset: `tonggak` 109 baris, `silsilah` 60 pasangan, `pipeline_tujuh_era`, `kurva_skala`, `state_of_llm`, `enam_alasan`, `asia_tenggara`, `eliza_aturan`, `lab_tiga_generator`, `vektor_uji_lab`). Semua angka di catatan ini yang berasal dari dataset itu dihitung ulang oleh skrip `build_sidecar.py` (resepnya di §4).

## 0. Ringkasan untuk builder

1. **Cerita besar modul ini: pengetahuan pindah tempat.** Dari aturan yang ditulis manusia (ELIZA 1966), ke tabel hitungan (n-gram, Shannon 1948 → Kneser–Ney 1995), ke bobot terlatih (neural LM 2003, Transformer 2017), lalu ke bobot + RL + tool + harness (2024–2026). Setiap bagian halaman sebaiknya menyebut "di mana pengetahuan disimpan" pada era itu.
2. **Aha moment utama:** "prediksi token berikutnya" sudah ada sejak Markov (1913) dan Shannon (1948/1951). Lab silsilah menunjukkan leluhur tertua Transformer 2017 adalah Markov 1913 (rentang 104 tahun, jalur terpanjang 6 sisi), dan leluhur DeepSeek-R1 2025 juga sampai ke Markov (19 leluhur, jalur 11 sisi). Bahkan Engram (DeepSeek, Januari 2026) secara eksplisit "memodernkan embedding N-gram klasik".
3. **Kemajuan bukan garis lurus.** Ada laporan yang memotong dana (ALPAC 1966, Lighthill 1973) dan buku yang meredam riset neural (Minsky & Papert 1969). Di dataset kita, jeda terpanjang antar tonggak adalah 10,5 tahun (Jelinek 1976 → backprop 1986). Sebaliknya, 75 dari 109 tonggak jatuh pada 2017–2026. Rel waktu wajib punya mode "lensa" agar dekade terakhir terbaca.
4. **Empat kurva skala (semua titik bersumber):** konteks naik ×2.048 dari GPT-1 (512 token, 2018) ke DeepSeek-V4 (1.048.576, 2026), sekitar ×2,65 per tahun (penggandaan ±8,5 bulan); token training naik dari 300 miliar (GPT-3) ke >32 triliun (DeepSeek-V4), ±×2,2 per tahun; parameter total naik dari 175B (GPT-3) ke 2,8T (Kimi K3) tetapi **parameter aktif Kimi K3 (104B) hanya 0,59× GPT-3**.
5. **Harga tidak selalu turun.** Output flagship OpenAI: $60 (GPT-4, Mar 2023) → $8 (gpt-4.1, Apr 2025) → naik lagi ke $50 (gpt-6-astra, Sep 2026) → $40 (gpt-6.3-astra, Des 2026). Yang turun adalah harga untuk kemampuan setara: Epoch AI mengukur harga untuk mencapai performa GPT-4 pada soal sains tingkat PhD turun 40× per tahun (contoh MMLU ≥86: $37,50 pada Mar 2023 → $0,18 pada Feb 2025, harga campuran 3:1). Output tier termurah 2026 (gpt-6-luna $0,50) 120× lebih murah dari GPT-4 2023. Gemini 3.8 Flash naik dari $0,75/$3,75 ke $1,50/$7,50 mulai 1 Januari 2027 (halaman harga resmi).
6. **Enam alasan model makin kuat**, masing-masing punya dokumen resmi: (1) pretraining masih membaik dan bahkan makin cepat pada 2026 (OpenAI 22 Nov 2026, METR 24 Nov 2026); (2) RL skala besar membawa lompatan "dengan hampir tanpa perubahan loss" (Anthropic 4 Des 2026); (3) attention efisien untuk konteks 1M; (4) MoE sangat jarang (aktif ±3–4%); (5) test-time compute yang bisa diatur (effort, persistent reasoning 24 jam); (6) harness dan tool. Pisahkan selalu "dinyatakan resmi", "pihak ketiga", dan "spekulasi".
7. **Model tertutup: arsitektur, ukuran, dan compute tidak dipublikasikan.** Kurva parameter hanya memuat model terbuka atau model yang ukurannya dinyatakan di paper. Jangan pernah menampilkan "GPT-4 = 1,8T" dan sejenisnya.
8. **Lab paling bernilai:** `lab-tiga-generator`. ELIZA (33 aturan Bahasa Indonesia), n-gram kata (19.625 entri trigram), dan model 260K (260.032 parameter) menjawab prompt yang sama. Greedy 260K pada "Once upon a time" menghasilkan cerita koheren dengan tokoh "Lily"; trigram pada korpus yang sama menghasilkan "she loved to play with **his** friends" dan berputar di "a little girl named lily". Semua keluaran sudah dihitung (vektor uji di §7).
9. **Jebakan bahasa:** model 260K hanya mengenal cerita anak berbahasa Inggris (TinyStories) dengan vocabulary 512 token. Prompt untuk n-gram dan model 260K harus bahasa Inggris; ELIZA memakai Bahasa Indonesia. Jelaskan ini terang-terangan di UI.
10. **Lineup 2026 berbeda total dari ingatan umum.** Per 24 Des 2026: OpenAI GPT-6.3 Astra (11 Des), Anthropic Claude Opus 5.6 dan Sonnet 5.6 (21 Des) di bawah tier Fable 5.2/Mythos 5.2 (9 Nov), Google Gemini Carbon (10 Nov), Neon (18 Nov), Helium (18 Des). Model terbuka terbesar dengan laporan teknis: Kimi K3 (2,8T/104B aktif), DeepSeek-V4-Pro (1,6T/49B, MIT), Qwen3.8-2.4T-A95B. Salin nama dari tabel §6, jangan dari ingatan.
11. **Llama diperlakukan sebagai sejarah**: repo resmi `meta-llama` di Hugging Face terakhir berisi Llama 4 (April 2025).
12. **Konteks Indonesia:** SEA-LION v5 (AI Singapore, November 2026, tag lisensi MIT) dan keluarga Sahabat-AI (GoTo & Indosat; v1 November 2024, 70B v2 Mei 2025, aplikasi bersama Komdigi 25 Februari 2026). Masukkan ke peta lanskap G4 sebagai "inisiatif regional", bukan pesaing frontier.
13. **Empat generasi blok** (G2) hanya pada tingkat peta: 2017 (post-LN, sinusoidal, ReLU), 2019 (pre-LN, posisi terlatih, GELU), 2023–2025 (RMSNorm, RoPE, SwiGLU, GQA, MoE), akhir 2026 (attention hibrida jarang/linear, MoE sangat jarang, varian residual seperti mHC). Rinciannya milik M12, M17–M19.
14. **Miskonsepsi wajib** (§9): "muncul tiba-tiba 2022", "hanya karena model makin besar", "Transformer 2017 = model 2026", "harga selalu turun", "arsitektur model tertutup diketahui publik". Tiap miskonsepsi punya bukti tandingan bernomor di §9.
15. **Kode pendamping:** `code/eliza_mini.py` (sudah dijalankan; 33 aturan, deterministik) dan `code/bangun_linimasa.py` (validator sidecar; lolos pada 109 tonggak dan 60 silsilah). Tidak ada kartu fungsi dan tidak ada berkas `project/`.
16. **Video:** 7 video lolos `yt-verify` (semua embeddable). Utama: *The 35 Year History of ChatGPT* (Art of the Problem, `OFS90-FX6pg`). Storyboard video sendiri `v-sejarah-80-tahun` ada di §8.

## 1. Urutan pengajaran yang direkomendasikan

Peta anatomi di bagian atas halaman: sorot **seluruh peta** dengan lapisan waktu (modul ini meninjau semua bagian). Setiap bagian era menutup dengan kotak "di mana pengetahuan disimpan?" dan tautan ke modul pembahas.

| # | Anchor | Isi | Lab / gambar | Menit |
|---|---|---|---|---|
| 1 | `s-linimasa` | Pertanyaan pemandu; cara membaca rel waktu (warna = garis keturunan, posisi = waktu, mode linear vs lensa); tujuh paradigma dalam satu kalimat masing-masing | G1, `lab-rel-waktu-3d` | 12 |
| 2 | `s-era-simbolik-statistik` | 1948–2000: Markov→Shannon, Turing, Dartmouth, perceptron, ELIZA, ALPAC, Minsky–Papert, SHRDLU, Lighthill (musim dingin AI), backprop, Jelinek dan IBM, n-gram dan Kneser–Ney, LSTM | `lab-tiga-generator` bagian ELIZA dan n-gram | 18 |
| 3 | `s-era-neural` | 2001–2016: NPLM (2003), RNNLM (2010), AlexNet (2012), word2vec, seq2seq, attention (2014), BPE, char-RNN, ResNet, GNMT | `lab-silsilah` (filter representasi + arsitektur) | 14 |
| 4 | `s-era-transformer` | 2017–2019: Transformer, RLHF awal, ULMFiT, ELMo, GPT-1, BERT, GPT-2, Bitter Lesson, T5; lahirnya "pretrain lalu fine-tune" | `lab-paradigma` (P4→P5), G2 | 12 |
| 5 | `s-era-llm` | 2020–2023: scaling laws, GPT-3 dan in-context learning, foundation model, FLAN, CoT, InstructGPT, Chinchilla, emergent (dan kritiknya), ChatGPT, LLaMA, GPT-4, DPO, Llama 2, Mamba, Gemini | `lab-grafik-skala` (parameter dan token) | 14 |
| 6 | `s-era-reasoning-agent` | 2024–2026: GRPO, konteks 1M, GPT-4o, o1, computer use, MCP, DeepSeek-V3/R1, Claude 3.7, METR, Qwen3, Kimi K2, gpt-oss, GPT-5, DSA, mHC, Engram, GLM-5, Gemma 4, DeepSeek-V4, tier Fable/Astra, Kimi K3, Agents API, GPT-6.3 Astra, Opus 5.6 | `lab-grafik-skala` (konteks dan harga) | 15 |
| 7 | `s-mengapa-kuat` | Tiga pendorong (data, compute, algoritma) + post-training; enam alasan dengan bukti resmi; label resmi/pihak ketiga/spekulasi | G3, G5 | 10 |
| 8 | `s-state-2026` | Tabel lanskap 24 Des 2026: vendor tertutup, keluarga terbuka, lisensi, tier; inisiatif Indonesia dan Asia Tenggara; cara membaca nama model | G4 | 6 |
| 9 | `s-pelajaran` | Bitter lesson dan batasnya, peran data, evaluasi cepat usang, terbuka vs tertutup, pertanyaan terbuka; kuis | — | 4 |

Total ±105 menit (sesuai `minutes` spesifikasi). Alasan urutan: lab tiga generator ditempatkan di era pertama supaya pembaca *merasakan* ELIZA dan n-gram sebelum membaca sejarah neural; model 260K di lab yang sama menjadi "spoiler" yang membuat pembaca penasaran ke bagian berikutnya. Tidak ada anchor tambahan; anchor wajib lengkap.

## 2. Penjelasan konsep inti

### 2.1 Statistical language model: prediksi token berikutnya sejak 1913

**Intuisi.** Sebuah language model menjawab satu pertanyaan: "setelah teks ini, apa yang paling mungkin muncul?". Markov (1913) menghitung seberapa sering vokal diikuti vokal dalam puisi *Eugene Onegin*. Shannon (1948) membangkitkan "bahasa Inggris palsu" dari peluang huruf dan kata yang bergantung pada satu atau dua simbol sebelumnya. Pada 1951 Shannon membalik eksperimennya: manusia diminta menebak huruf berikutnya, dan dari pola tebakan itu ia memperkirakan entropi bahasa.

**Definisi formal.** Statistical language model memberi peluang pada setiap urutan token \(w_1,\dots,w_T\). Dengan chain rule:
$$P(w_1,\dots,w_T)=\prod_{t=1}^{T}P(w_t\mid w_1,\dots,w_{t-1}).$$
Model n-gram memotong riwayat menjadi \(n-1\) token terakhir:
$$P(w_t\mid w_{<t})\approx P(w_t\mid w_{t-n+1},\dots,w_{t-1})=\frac{c(w_{t-n+1},\dots,w_t)}{c(w_{t-n+1},\dots,w_{t-1})}.$$
LLM 2026 tetap memakai rumus chain rule yang sama; yang berubah adalah cara menghitung \(P(w_t\mid w_{<t})\): dari tabel hitungan menjadi fungsi neural dengan konteks sampai sejuta token.

**Contoh angka (dihitung).** Mengapa n-gram mentok? Dengan vocabulary \(V=50.000\) kata, banyaknya bigram yang mungkin \(V^2=2{,}5\times10^9\) dan trigram \(V^3=1{,}25\times10^{14}\). Tabel trigram padat berisi bilangan 4 byte butuh \(5\times10^{14}\) byte (500 TB). Data nyata jauh lebih jarang: korpus 31.558 kata yang kita bangkitkan dari model 260K (§7) memuat 19.625 trigram unik dari \(2164^3\approx1{,}01\times10^{10}\) kemungkinan, hanya 0,0002%. Hampir semua konteks belum pernah terlihat, sehingga n-gram butuh smoothing (Katz 1987, Kneser–Ney 1995) dan tetap buta di luar \(n-1\) kata. Ini "kutukan dimensi" yang dijawab Bengio dkk. (2003) dengan vektor kata terlatih. Batas atas entropi untuk 26 huruf + spasi adalah \(\log_2 27=4{,}755\) bit per huruf; teks asli jauh lebih rendah karena huruf saling bergantung (angka persis Shannon 1951 dibahas di M03).

**Miskonsepsi.** "Prediksi token berikutnya adalah trik baru ChatGPT." Salah: objektifnya berumur lebih dari seabad; yang baru adalah arsitektur, skala data, dan post-training. Rincian probabilitas, entropi, dan perplexity milik M03.

### 2.2 Pergeseran paradigma: tujuh cara "melanjutkan kalimat"

**Intuisi.** Istilah *paradigm shift* berasal dari filsafat sains (Kuhn); di modul ini artinya lebih sempit: perubahan cara standar membangun sistem, bukan sekadar model yang lebih baik. Ukurannya praktis: komponen apa yang ditulis tangan dan komponen apa yang dipelajari dari data.

**Definisi kerja.** Satu tugas tetap ("lanjutkan kalimat ini") digambar sebagai pipeline per era. Sebuah pergeseran paradigma terjadi bila komponen buatan tangan diganti komponen yang dipelajari, atau bila banyak model per tugas melebur menjadi satu model umum.

| Paradigma | Periode | Komponen dalam model yang dipelajari | Komponen di sekitar model | Yang hilang atau melebur |
|---|---|---|---|---|
| P1 Aturan | 1966–1990-an | 0 dari 4 (0%) | 0 | — |
| P2 N-gram | akar 1948, dominan 1980-an–2000-an | 1 dari 3 (33%) | 1 (sampling) | aturan diganti hitungan |
| P3 Neural LM | 2003–2013 | 3 dari 4 (75%) | 1 | tabel dan smoothing diganti fungsi halus |
| P4 Seq2seq + attention | 2014–2016 | 4 dari 4 (100%) | 1 (beam search) | pipeline SMT berlapis; vektor ringkasan tetap |
| P5 Transformer pretrained | 2017–2020 | 4 dari 4 (100%) | 1 | rekurensi; model terpisah per tugas |
| P6 Chat model | 2020–2023 | 3 dari 3 (100%) | 2 (templat chat, prompt) | fine-tuning per tugas diganti prompt |
| P7 Reasoning + tool | 2024–2026 | 3 dari 3 (100%) | 2 (tool, harness) | contoh CoT tulisan manusia; tombol sampling di API frontier |

Angka di tabel dihitung dari dataset `pipeline_tujuh_era`. **Temuan yang harus diajarkan:** di dalam model, porsi komponen terlatih naik 0% → 33% → 75% → 100% dan berhenti di sana sejak 2014. Sesudah itu, rekayasa manusia **pindah ke luar model**: prompt, templat chat, lalu harness dan tool. Ini cara jujur membaca bitter lesson pada 2026.

**Tiga pendorong + satu.** Setiap lompatan bisa diberi label pendorong utamanya (G5): **data** (korpus web: GPT-2 40 GB; Chinchilla 1,4T token; DeepSeek-V4 >32T token), **compute** (AlexNet di dua GPU 2012; Transformer big 3,5 hari di 8 GPU P100), **algoritma** (backprop, LSTM, attention, Transformer, MoE, RoPE, GRPO), dan sejak 2022 **post-training** (RLHF, RL dengan reward terverifikasi).

### 2.3 Musim dingin AI

**Definisi.** Musim dingin AI (*AI winter*) adalah periode ketika ekspektasi yang terlalu tinggi berbalik menjadi kekecewaan, lalu pendanaan dan minat riset menyusut selama bertahun-tahun.

**Bukti primer yang dipakai modul:** laporan ALPAC (1966) menilai penerjemahan mesin saat itu lebih lambat, kurang akurat, dan lebih mahal daripada manusia, sehingga dana riset MT di AS menyusut; buku *Perceptrons* (1969) membuktikan batas perceptron satu lapis; laporan Lighthill (1973) menjadi dasar pemotongan dana AI di Inggris. Musim dingin kedua (akhir 1980-an, runtuhnya pasar sistem pakar) hanya didukung sumber sekunder di riset ini; tulis sebagai "sering disebut" tanpa tanggal persis.

**Pelajaran untuk pembaca 2026:** musim dingin bukan karena gagasannya salah. Backprop (1986) dan LSTM (1997) baru berjaya setelah data dan GPU tersedia (2012 ke atas). Gagasan bisa benar tetapi terlalu dini.

### 2.4 ELIZA dan efek ELIZA

**Mekanisme asli (Weizenbaum, CACM 1966).** Skrip DOCTOR berisi kata kunci berperingkat. Untuk tiap kalimat, kata kunci dengan peringkat tertinggi dipilih; pola dekomposisi memotong kalimat (misalnya "saya merasa *"); templat reassembly menyusun jawaban dari potongan itu setelah kata ganti dibalik (saya↔kamu); templat dipakai bergiliran agar tidak monoton; frasa tentang "milikku" disimpan di memori dan dimunculkan saat tidak ada kata kunci.

**Contoh (dijalankan dengan `eliza_mini.py`, diadaptasi dari contoh percakapan di makalah 1966):**
| Masukan | Keluaran ELIZA mini | Aturan |
|---|---|---|
| Semua laki-laki sama saja. | Kemiripan apa yang kamu lihat? | `sama` (peringkat 10 mengalahkan `semua`, 2) |
| Mereka selalu mengganggu kami soal sesuatu. | Bisakah kamu memberi contoh yang spesifik? | `selalu` |
| Pacarku yang menyuruhku datang ke sini. | Pacarmu yang menyuruhmu datang ke sini? | `milik` (refleksi -ku → -mu) + disimpan ke memori |
| Dia bilang aku sering murung. | Aku turut prihatin mendengar kamu merasa begitu. | `sedih` |
| Itu benar. Aku tidak bahagia. | Menurutmu, apakah datang ke sini akan membantumu agar tidak lagi merasa begitu? | `senang`, pola "tidak bahagia" |
| Aku butuh bantuan, itu pasti. | Mari kita bahas lebih jauh mengapa pacarmu yang menyuruhmu datang ke sini. | memori |

**Efek ELIZA.** Kecenderungan manusia menganggap program memahami kita karena jawabannya terasa relevan. Pelajaran 2026: kelancaran bahasa bukan bukti pemahaman; evaluasi butuh tugas yang bisa diperiksa (M40).

**Koreksi sejarah.** Shrager (2024, arXiv 2406.17650) berargumen Weizenbaum tidak bermaksud membuat chatbot, melainkan platform riset tentang interpretasi dan salah tafsir dalam percakapan manusia–mesin. Sajikan sebagai tafsir sejarawan, bukan fakta tunggal.

### 2.5 Bitter lesson

**Pernyataan (Sutton, 2019).** Dalam jangka panjang, metode umum yang memanfaatkan komputasi (pencarian dan pembelajaran) mengalahkan pendekatan yang menanam pengetahuan manusia ke dalam sistem. Peneliti suka menanam pengetahuan karena hasilnya cepat terlihat, tetapi kemajuan besar datang dari metode yang terus membaik saat compute bertambah.

**Contoh dari dataset.** Pola dekomposisi ELIZA (tangan) → hitungan n-gram (data) → embedding terlatih → attention terlatih menggantikan alignment SMT → satu model pretrained menggantikan model per tugas → penalaran terlatih RL menggantikan contoh chain-of-thought tulisan manusia.

**Batas dan nuansa 2026 (wajib diajarkan).** (a) Anthropic (4 Des 2026) menyatakan kemajuan algoritmik "mendominasi" pertumbuhan kapabilitas beberapa tahun terakhir dan sebagian besar model Claude 2026 dilatih dengan kurang dari \(10^{26}\) FLOPs. Ini tidak membantah bitter lesson (algoritma itu sendiri metode umum), tetapi membantah versi kasar "cukup tambah GPU". (b) Rekayasa manusia tidak hilang; ia pindah ke harness, data, dan evaluasi (§2.2). (c) Bitter lesson adalah esai opini, bukan hukum empiris.

### 2.6 Scaling hypothesis dan rasio token per parameter

**Definisi.** *Scaling hypothesis*: kemampuan model terus meningkat secara dapat diprediksi bila parameter, data, dan compute diperbesar bersama. Bukti awal: Kaplan dkk. (2020) melaporkan loss turun sebagai power law terhadap ukuran model, data, dan compute dengan tren melampaui tujuh orde besaran. Chinchilla (2022) mengoreksi alokasinya: untuk compute tetap, parameter dan token diskalakan setara.

**Contoh angka (semua dari angka resmi yang diverifikasi):**
| Model | Parameter | Token training | Token per parameter |
|---|---|---|---|
| GPT-3 (2020) | 175B | 300B | 1,71 |
| Chinchilla (2022) | 70B | 1,4T | 20,0 |
| LLaMA-65B (2023) | 65B | 1,4T | 21,5 |
| Llama 2 70B (2023) | 70B | 2T | 28,6 |
| Llama 3.1 405B (2024) | 405B | 15,6T | 38,5 |
| DeepSeek-V3 (2024, MoE) | 671B (37B aktif) | 14,8T | 22,1 per total; 400 per aktif |
| Kimi K2 (2025, MoE) | 1T (32B aktif) | 15,5T | 15,5 per total; 484 per aktif |
| DeepSeek-V4-Pro (2026, MoE) | 1,6T (49B aktif) | >32T | ≥20 per total; ≥653 per aktif |

Bacaan: GPT-3 "kurang dilatih" menurut ukuran Chinchilla; sejak 2023 model dilatih jauh melewati rasio ±20 karena biaya inferensi model kecil lebih murah. Rumus scaling law lengkap dan eksponennya milik M16.

**Miskonsepsi.** "Scaling hypothesis berarti hanya ukuran yang penting." Anthropic menyatakan RL membawa lonjakan kapabilitas dengan hampir tanpa perubahan pretraining loss; jadi kurva skala pretraining tidak menjelaskan semuanya.

### 2.7 Foundation model

**Definisi (Bommasani dkk., 2021).** Model yang dilatih pada data luas (umumnya dengan self-supervision skala besar) yang bisa diadaptasi ke banyak tugas hilir. Istilah ini menekankan dua sisi: satu model menjadi fondasi banyak aplikasi, sehingga kelebihan dan cacatnya diwarisi semua aplikasi itu.

**Contoh.** BERT dan GPT-3 adalah foundation model; asisten chat adalah hasil adaptasi (post-training) dari foundation model. Di regulasi (M43) istilah sejenis dipakai untuk mengatur model serbaguna.

### 2.8 Emergent capability

**Definisi (Wei dkk., 2022).** Kemampuan disebut emergent bila tidak ada pada model kecil tetapi ada pada model besar, sehingga tidak bisa diprediksi dengan mengekstrapolasi model kecil.

**Kritik (Schaeffer dkk., 2023).** Banyak lonjakan muncul karena metrik tak-kontinu. Contoh angka: jawaban 5 token dinilai *exact match* (semua token harus benar). Bila akurasi per token naik mulus 0,5 → 0,6 → 0,7 → 0,8 → 0,9 → 0,95, skor exact match \(p^5\) menjadi 0,031 → 0,078 → 0,168 → 0,328 → 0,590 → 0,774. Grafik exact match terlihat "melompat" padahal kemampuan dasarnya naik halus.

**Data 2026.** OpenAI (22 Nov 2026) menulis bahwa setelah log-perplexity turun di bawah 0,8 pada dataset evaluasi utamanya, mereka melihat "the emergence of transformative capabilities in fields like cybersecurity and mathematics", dan menegaskan bahwa kemunculan itu sama sekali tidak bisa dipastikan sebelumnya. Itu klaim vendor tentang model internal; ajarkan bersama kritik metrik di atas.

### 2.9 Knowledge cutoff

**Definisi.** Batas waktu data training: peristiwa sesudah tanggal itu tidak diketahui model kecuali diberikan lewat konteks, retrieval, atau tool.

**Contoh terverifikasi.** GPT-4 Turbo (rilis 6 Nov 2023): "knowledge of world events up to April 2023" (±190 hari sebelum rilis). GPT-6.3 Astra (rilis 11 Des 2026): knowledge cutoff 18 Mei 2026 (207 hari sebelum rilis, halaman model resmi). Pola yang diajarkan: jarak cutoff–rilis sekitar setengah tahun, sehingga model selalu "ketinggalan berita" dan butuh pencarian atau RAG (M29).

### 2.10 Harga kemampuan setara vs harga flagship

**Definisi kerja.** *Harga flagship* = harga list model terbaik vendor pada saat itu. *Harga kemampuan setara* = harga termurah untuk mencapai kemampuan tertentu (misalnya setara GPT-4 2023).

**Contoh angka.** Bukti pihak ketiga untuk harga kemampuan setara: Epoch AI (data insight "LLM inference price trends") menghitung harga untuk mencapai performa GPT-4 pada soal sains tingkat PhD turun 40× per tahun; pada MMLU ≥86, harga campuran (input:output 3:1) turun dari $37,50 (GPT-4-0314, 14 Mar 2023) ke $0,18 (Gemini 2.0 Flash, 5 Feb 2025). Harga list per token juga turun di tier bawah: output GPT-4 (Mar 2023) $60 per juta token vs gpt-6-luna (Sep 2026) $0,50, selisih 120× dalam ±3,5 tahun (≈×3,9 per tahun); apakah Luna setara GPT-4 pada tugasmu harus diuji (M40, M45). Pada periode yang sama output flagship OpenAI turun ke $8 (gpt-4.1, Apr 2025) lalu naik ke $50 (gpt-6-astra) dan $40 (gpt-6.3-astra). Jebakan: tokenizer berbeda. Anthropic menyatakan tokenizer sejak Opus 4.7 menghasilkan ±30% lebih banyak token untuk teks yang sama; teks yang dulu 1.000.000 token output menjadi ±1.300.000 token, sehingga pada $20 per juta biayanya ±$26, bukan $20. Satuan yang lebih jujur adalah biaya per tugas (M45).

### 2.11 Empat generasi blok arsitektur (tingkat peta)

| Generasi | Mixer urutan | Posisi | Norm | FFN | Residual | Bukti |
|---|---|---|---|---|---|---|
| 2017 Transformer | multi-head attention penuh, encoder–decoder | sinusoidal absolut | LayerNorm post-LN | ReLU, 4×d | `x + f(x)` | Vaswani dkk. 2017 |
| 2019 GPT-2 | multi-head attention causal | posisi terlatih (1.024) | LayerNorm pre-LN | GELU, 4×d | `x + f(x)` | config GPT-2 |
| 2023–2025 "gaya Llama" | GQA, sebagian sliding window | RoPE | RMSNorm pre-norm | SwiGLU; MoE top-k | `x + f(x)` | config Llama, Qwen3, Gemma 3, gpt-oss |
| Akhir 2026 | hibrida: linear attention (Gated DeltaNet, KDA) + attention penuh/jarang, atau attention jarang dengan KV terkompresi (DSA, CSA/HCA, MSA) | RoPE parsial, NoPE di sebagian lapis | RMSNorm | MoE sangat jarang (128–896 expert, aktif 4–16) | polos, atau mHC / Attention Residuals / gated residual | Qwen4, Kimi K3, DeepSeek-V4 (config + paper) |

Model 260K yang dipakai kursus adalah generasi 2023 versi mini (RMSNorm, RoPE, SwiGLU, GQA). Baris 2026 bersumber dari config dan abstrak resmi; rincian mekanismenya milik M17–M19.

## 3. Detail arsitektur & layer

Modul ini tidak membedah satu arsitektur. Bagian ini memuat tiga struktur yang dibutuhkan builder: (a) anatomi model 260K yang dipakai `lab-tiga-generator`, (b) skema data tonggak dan silsilah, (c) skema titik kurva skala.

### 3a. Model 260K (`stories260K.bin`, format llama2.c) — dibaca dari header berkas

Header 7 × int32: `dim=64, hidden_dim=172, n_layers=5, n_heads=8, n_kv_heads=4, vocab_size=512 (positif = classifier berbagi bobot dengan embedding), seq_len=512`. Berkas 1.056.540 byte = 28 byte header + 264.128 float32. Dari jumlah itu 4.096 float adalah tabel `freq_cis` warisan (tidak dipakai; RoPE dihitung ulang), sehingga **parameter terlatih = 260.032**.

| Nama | Operasi | Hyperparameter | Shape keluaran (T token) | Parameter |
|---|---|---|---|---|
| `token_embedding_table` | lookup | V=512, d=64 | (T, 64) | 32.768 |
| per lapis × 5: `rms_att_weight` | RMSNorm, eps 1e-5 | d=64 | (T, 64) | 64 |
| `wq` | linear (64→64) | 8 head × head_size 8 | (T, 64) | 4.096 |
| `wk`, `wv` | linear (64→32) | 4 KV head (GQA, kv_mul 2) | (T, 32) masing-masing | 2.048 + 2.048 |
| RoPE | rotasi pasangan bertetangga per head | θ = 10.000, head_size 8 | — | 0 |
| attention | softmax causal, skala \(1/\sqrt{8}\) | — | (T, 64) | 0 |
| `wo` | linear (64→64) | — | (T, 64) | 4.096 |
| `rms_ffn_weight` | RMSNorm | — | (T, 64) | 64 |
| `w1`, `w3` | linear (64→172), SwiGLU | hidden 172 | (T, 172) | 11.008 + 11.008 |
| `w2` | linear (172→64) | — | (T, 64) | 11.008 |
| subtotal satu lapis | | | | 45.440 |
| `rms_final_weight` | RMSNorm | — | (T, 64) | 64 |
| classifier | = embedding (berbagi) | — | (T, 512) | 0 |
| **Total** | | | | **32.768 + 5 × 45.440 + 64 = 260.032** |

Tokenizer `tok512.bin`: 512 token = 3 token khusus (`<unk>`, `<s>`, `</s>`) + 256 token byte (`<0x00>`…`<0xFF>`) + 253 potongan teks (hasil merge BPE dan karakter tunggal); panjang token maksimum 7 byte. Encode mengikuti `run.c`: BOS (id 1), lalu token spasi sebagai *dummy prefix*, lalu karakter, lalu merge pasangan dengan skor tertinggi berulang kali. Contoh: "Once upon a time" → `[1, 403, 407, 261, 378]`.

### 3b. Skema data tonggak (`tonggak.baris[]`)

| Kolom | Tipe | Contoh | Aturan |
|---|---|---|---|
| `id` | string | `transformer2017` | unik |
| `tahun`, `bulan` | int, int atau null | 2017, 6 | bulan null bila sumber hanya memberi tahun (12 baris) |
| `t` | float | 2017,4583 | tahun + (bulan − 0,5)/12; tanpa bulan → tahun + 0,5 |
| `garis` | enum 9 | `arsitektur` | lihat `tonggak.garis_keturunan` |
| `paradigma` | P1–P7 atau null | `P5` | untuk `lab-paradigma` |
| `bagian` | anchor | `s-era-transformer` | dihitung dari tahun (≤2000, ≤2016, ≤2019, ≤2023, sisanya) |
| `nama`, `penulis_org`, `venue` | string | — | venue memuat arXiv ID bila ada |
| `gagasan`, `dampak` | string 1–2 kalimat | — | bahasa Indonesia |
| `url` | URL primer | `https://arxiv.org/abs/1706.03762` | wajib |
| `modul` | daftar kode | `["M10","M11","M12"]` | untuk tautan kartu |
| `verifikasi` | kode | `AX` | AX, AB, CR, ACL, HR, CL, HF, HR* |
| `leluhur` | bool | false | true untuk Markov 1913 (satu-satunya sebelum 1948) |

Silsilah: `{dari, ke, alasan, jenis: "kutipan"|"konseptual", sumber_url}`; `sumber_url` = karya "ke" yang mengutip atau membangun di atas "dari". Dari 60 sisi, 17 melintasi garis keturunan (misalnya Shannon 1948 → Engram 2026).

### 3c. Skema titik kurva skala (`kurva_skala.<seri>[]`)

`{tanggal: "YYYY-MM", model, nilai, satuan, sumber_url, kondisi, keyakinan, aktif?, seri?}`. Untuk harga, `nilai = {in, out}` dalam USD per 1 juta token, tarif standar konteks pendek. `keyakinan: "sedang"` dipakai untuk angka yang **dihitung** dari pernyataan relatif ("3x cheaper", "50% cheaper") atau dibaca dari nama repo. Lab wajib menampilkan kolom `kondisi` di tooltip.

## 4. Kode terverifikasi & referensi fungsi

**Kartu fungsi:** `meta.fns` modul ini kosong; tidak ada kartu fungsi library yang dimiliki M01. Yang didokumentasikan di sini adalah antarmuka kode pendamping (`code/eliza_mini.py`, `code/bangun_linimasa.py`) dan resep pembuat data lab. Semua dijalankan di `.work/venv/Scripts/python.exe` (Python 3.12, numpy 2.5.5) pada 2026-12-24.

### 4.1 `code/eliza_mini.py` — [dijalankan]

Antarmuka yang harus dipertahankan builder (dan direplikasi persis di JavaScript untuk lab):

| Simbol | Signature | Return | Catatan |
|---|---|---|---|
| `norm` | `norm(text: str) -> str` | teks huruf kecil, hanya `a-z0-9-` dan spasi tunggal | karakter non-ASCII (é, emoji) dibuang |
| `reflect` | `reflect(fragment: str) -> str` | kata ganti dibalik | peta `REFLECT` + akhiran -ku/-mu dengan daftar pengecualian (`buku` tetap `buku`… lihat jebakan) |
| `Eliza.respond` | `Eliza().respond(text: str) -> tuple[str, str]` | `(jawaban, id_aturan/indeks_dekomposisi \| "memori" \| "default")` | **berstatus**: penghitung giliran templat dan antrean memori hidup di objek |

```python
"""ELIZA mini (Bahasa Indonesia) — meniru mekanisme skrip DOCTOR Weizenbaum (CACM 9(1), 1966):
kata kunci berperingkat -> pola dekomposisi -> templat reassembly yang dipakai bergiliran,
refleksi kata ganti, memori, dan jawaban default. Deterministik (tanpa acak)."""
import re

REFLECT = {'saya': 'kamu', 'aku': 'kamu', 'kamu': 'saya', 'anda': 'saya', 'ku': 'mu', 'mu': 'ku',
           'kami': 'kalian', 'kalian': 'kami'}
KU_STOP = {'aku', 'buku', 'kuku', 'laku', 'saku', 'suku', 'paku', 'siku', 'liku', 'tiku'}
MU_STOP = {'kamu', 'ilmu', 'jamu', 'temu', 'tamu', 'ramu', 'jemu', 'semu', 'ketemu'}

def norm(text):
    t = text.lower()
    t = re.sub(r"[^a-z0-9\- ]+", ' ', t)
    return re.sub(r'\s+', ' ', t).strip()

def is_poss(w):
    return len(w) > 3 and w.endswith('ku') and w not in KU_STOP

def reflect(fragment):
    out = []
    for w in fragment.split():
        if w in REFLECT: out.append(REFLECT[w])
        elif is_poss(w): out.append(w[:-2] + 'mu')
        elif len(w) > 3 and w.endswith('mu') and w not in MU_STOP: out.append(w[:-2] + 'ku')
        else: out.append(w)
    return ' '.join(out)

# (id, kata kunci (alternatif dipisah |), peringkat, [(pola, [templat]), ...], memori?)
# 33 aturan lengkap = sidecar eliza_aturan.aturan (urutan sama). Konversi JSON -> literal:
#   (r['id'], '|'.join(r['kata_kunci']), r['peringkat'], [(d['pola'], d['templat']) for d in r['dekomposisi']]) + ((r['memori'],) if 'memori' in r else ())
RULES = [
 ('maaf', 'maaf', 0, [('*', ['Tidak perlu minta maaf.', 'Kamu tidak perlu meminta maaf kepadaku.'])]),
 ('komputer', 'komputer|mesin|robot|ai|program', 50, [('*', ['Apakah komputer membuatmu khawatir?', 'Mengapa kamu menyebut komputer?', 'Menurutmu, apa hubungan mesin dengan masalahmu?', 'Tidakkah kamu pikir komputer bisa membantu orang?'])]),
 ('senang', 'senang|gembira|bahagia', 4, [('* tidak senang|gembira|bahagia *', ['Menurutmu, apakah datang ke sini akan membantumu agar tidak lagi merasa begitu?', 'Apa yang membuatmu tidak bahagia?']),
                                         ('*', ['Apa yang membuatmu merasa begitu?', 'Bagaimana aku bisa membantumu tetap merasa begitu?'])]),
 ('merasa', 'merasa', 3, [('* saya|aku merasa #', ['Apakah kamu sering merasa {2}?', 'Sejak kapan kamu merasa {2}?', 'Apakah kamu menikmati perasaan {2}?']),
                          ('*', ['Ceritakan lebih banyak tentang perasaan itu.'])]),
 ('sama', 'sama|seperti|mirip', 10, [('*', ['Kemiripan apa yang kamu lihat?', 'Menurutmu, apa hubungannya?', 'Bagaimana kemiripan itu menurutmu?'])]),
 ('punya', 'punya|memiliki', 2, [('* saya|aku punya|memiliki #', ['Mengapa kamu bilang kamu punya {2}?', 'Apa artinya {2} bagimu?'])], ['Tadi kamu bilang kamu punya {2}. Ceritakan lagi.']),
 ('milik', '@POSS', 2, [('#', ['{1}?', 'Mengapa kamu bilang {1}?', 'Ceritakan lebih banyak tentang itu.'])], ['Mari kita bahas lebih jauh mengapa {1}.']),
 # ... 26 aturan lain dari sidecar: ingat(5), mimpi(3), jika(3), nama(15), halo(0), ingin(4), sedih(4), pikir(2), adalah(1),
 #     bisa(2), tidak(1), kamu(2), ya(0), keluarga(3), teman(2), selalu(2), mengapa(2), tanya(1), karena(1), mungkin(0),
 #     takut(3), sekolah(2), sendiri(3), terimakasih(0), pamit(0), marah(3)  — angka dalam kurung = peringkat
]
DEFAULT = ['Silakan lanjutkan.', 'Ceritakan lebih banyak.', 'Apa maksudmu?', 'Hmm, menarik. Lanjutkan.', 'Bagaimana perasaanmu tentang itu?']

def pat_regex(p):
    parts = p.split(); rx = []
    stars = [i for i, t in enumerate(parts) if t in ('*', '#')]
    for i, t in enumerate(parts):
        if t == '*': rx.append('(.*)' if i == stars[-1] else '(.*?)')
        elif t == '#': rx.append('(.+)' if i == stars[-1] else '(.+?)')
        else: rx.append(r'\b(?:' + '|'.join(re.escape(a) for a in t.split('|')) + r')\b')
    return re.compile('^' + r'\s*'.join(rx) + '$')

class Eliza:
    def __init__(self):
        self.turn = {}; self.memory = []; self.dturn = 0
    def kw_pos(self, s, kws):
        words = s.split()
        if kws == '@POSS':
            for i, w in enumerate(words):
                if is_poss(w): return i
            return None
        best = None
        for k in kws.split('|'):
            m = re.search(r'\b' + re.escape(k) + r'\b', s)
            if m:
                pos = len(s[:m.start()].split())
                best = pos if best is None else min(best, pos)
        return best
    def respond(self, text):
        s = norm(text)
        cands = []
        for idx, rule in enumerate(RULES):
            pos = self.kw_pos(s, rule[1])
            if pos is not None: cands.append((-rule[2], pos, idx))
        for _, _, idx in sorted(cands):
            rid, _, _, decomps = RULES[idx][:4]
            mem = RULES[idx][4] if len(RULES[idx]) > 4 else None
            for di, (p, tmpls) in enumerate(decomps):
                m = pat_regex(p).match(s)
                if not m: continue
                caps = [reflect(g.strip()) for g in m.groups()]
                key = (rid, di); k = self.turn.get(key, 0); self.turn[key] = k + 1
                out = tmpls[k % len(tmpls)]
                if mem: self.memory.append(mem[0].format(None, *caps))
                out = out.format(None, *caps) if '{' in out else out
                return out[0].upper() + out[1:], f'{rid}/{di}'
        if self.memory:
            return self.memory.pop(0), 'memori'
        out = DEFAULT[self.dturn % len(DEFAULT)]; self.dturn += 1
        return out, 'default'
```

Keluaran nyata (dua dialog, objek `Eliza` baru per dialog):
```text
Semua laki-laki sama saja.                  => Kemiripan apa yang kamu lihat?                                   [sama/0]
Mereka selalu mengganggu kami soal sesuatu. => Bisakah kamu memberi contoh yang spesifik?                       [selalu/0]
Pacarku yang menyuruhku datang ke sini.     => Pacarmu yang menyuruhmu datang ke sini?                          [milik/0]
Dia bilang aku sering murung.               => Aku turut prihatin mendengar kamu merasa begitu.                 [sedih/0]
Itu benar. Aku tidak bahagia.               => Menurutmu, apakah datang ke sini akan membantumu agar tidak lagi merasa begitu? [senang/0]
Aku butuh bantuan, itu pasti.               => Mari kita bahas lebih jauh mengapa pacarmu yang menyuruhmu datang ke sini. [memori]
Cuaca hari ini cerah.                       => Silakan lanjutkan.                                               [default]
---
Saya merasa kamu tidak mendengarkan saya.   => Apakah kamu sering merasa saya tidak mendengarkan kamu?          [merasa/0]
Komputer itu mirip otak manusia.            => Apakah komputer membuatmu khawatir?                              [komputer/0]
Saya punya kucing hitam.                    => Mengapa kamu bilang kamu punya kucing hitam?                     [punya/0]
Hari ini hujan.                             => Tadi kamu bilang kamu punya kucing hitam. Ceritakan lagi.        [memori]
Halo!                                       => Halo. Ceritakan apa yang sedang kamu pikirkan.                   [halo/0]
Aku tidak bisa tidur.                       => Bagaimana kamu tahu kamu tidak bisa tidur?                       [bisa/0]
Kalau besok libur, aku senang.              => Apa yang membuatmu merasa begitu?                                [senang/1]
```
(Satu baris "Aku ingin membeli sepeda baru." menghasilkan "Apa artinya bagimu jika kamu bisa membeli sepeda baru?" [ingin/0].)

**Jebakan.** (1) Refleksi akhiran -ku memakai daftar pengecualian; kata seperti "bukuku" menjadi "bukumu" (benar) tetapi kata dasar berakhiran -ku di luar daftar (misalnya "waktu" aman karena berakhiran -tu, tetapi "suku" harus ada di daftar) bisa salah. Ini batas aturan buatan tangan dan justru bahan diskusi. (2) Kata kunci dicari dengan `\b…\b` pada teks ternormalisasi; "ai" hanya cocok sebagai kata utuh. (3) `respond` berstatus: lab harus menyimpan satu objek per sesi dan menyediakan tombol "mulai ulang". (4) Port JavaScript wajib memakai urutan pengurutan yang sama `(−peringkat, posisi, indeks aturan)`; vektor uji di §7 memeriksa ini.

### 4.2 `code/bangun_linimasa.py` — [dijalankan]

```python
"""bangun_linimasa.py — memvalidasi sidecar tonggak M01 (tahun, bulan, URL, garis keturunan, silsilah).
Pemakaian: python bangun_linimasa.py research/data/R01-sejarah-evolusi.json   -> keluar 0 bila lolos."""
import json, re, sys, collections

GARIS_SAH = {'simbolik', 'statistik', 'representasi', 'arsitektur', 'pretraining', 'posttraining', 'agent', 'multimodal', 'efisiensi'}

def validasi(data, tahun_maks=2026):
    err, warn = [], []
    baris = data['tonggak']['baris']
    ids = collections.Counter(r['id'] for r in baris)
    err += [f'id ganda: {i}' for i, n in ids.items() if n > 1]
    for r in baris:
        if not (1900 <= r['tahun'] <= tahun_maks): err.append(f"{r['id']}: tahun {r['tahun']} di luar 1900–{tahun_maks}")
        if r.get('bulan') is not None and not 1 <= r['bulan'] <= 12: err.append(f"{r['id']}: bulan {r['bulan']}")
        if r['garis'] not in GARIS_SAH: err.append(f"{r['id']}: garis '{r['garis']}' tidak dikenal")
        if not re.match(r'^https?://[^\s]+$', r['url']): err.append(f"{r['id']}: URL tidak sah")
        if r['url'].startswith('http://'): warn.append(f"{r['id']}: URL http (bukan https)")
        m = re.search(r'arXiv (\d{4})\.\d{4,5}', r.get('venue', ''))
        if m and int(m.group(1)[:2]) + 2000 < r['tahun'] - 1: warn.append(f"{r['id']}: prefiks arXiv {m.group(1)} jauh sebelum tahun {r['tahun']}")
        for k in ('nama', 'penulis_org', 'gagasan', 'dampak'):
            if not r.get(k): err.append(f"{r['id']}: kolom {k} kosong")
    if not 80 <= len(baris) <= 110: err.append(f'jumlah tonggak {len(baris)} di luar 80–110')
    t = {r['id']: r['tahun'] + ((r['bulan'] or 6.5) - 0.5) / 12 for r in baris}
    sil = data['silsilah']['baris']
    for e in sil:
        if e['dari'] not in t or e['ke'] not in t: err.append(f"silsilah {e['dari']}→{e['ke']}: id tidak dikenal"); continue
        if t[e['dari']] > t[e['ke']]: err.append(f"silsilah {e['dari']}→{e['ke']}: mundur waktu")
    if not 40 <= len(sil) <= 60: err.append(f'jumlah silsilah {len(sil)} di luar 40–60')
    ringkas = {'tonggak': len(baris), 'silsilah': len(sil), 'per_garis': dict(collections.Counter(r['garis'] for r in baris)),
               'rentang': [min(r['tahun'] for r in baris), max(r['tahun'] for r in baris)],
               'tanpa_bulan': sum(r.get('bulan') is None for r in baris)}
    return err, warn, ringkas

if __name__ == '__main__':
    data = json.load(open(sys.argv[1], encoding='utf-8'))
    err, warn, ringkas = validasi(data)
    print(json.dumps(ringkas, ensure_ascii=False))
    for w in warn: print('PERINGATAN', w)
    for e in err: print('GALAT', e)
    print('LOLOS' if not err else f'GAGAL ({len(err)} galat)')
    sys.exit(1 if err else 0)
```
Keluaran nyata:
```text
{"tonggak": 109, "silsilah": 60, "per_garis": {"statistik": 7, "simbolik": 6, "representasi": 7, "arsitektur": 18, "efisiensi": 13, "pretraining": 20, "posttraining": 20, "agent": 10, "multimodal": 8}, "rentang": [1913, 2026], "tanpa_bulan": 12}
PERINGATAN dartmouth1955: URL http (bukan https)
PERINGATAN lighthill1973: URL http (bukan https)
PERINGATAN bitter2019: URL http (bukan https)
LOLOS
```
Catatan: validator tidak membuka URL (halaman harus jalan offline). Pemeriksaan "URL hidup" dilakukan saat riset (lihat §13, tanda [dicek]). Builder boleh menambah opsi `--js` untuk menulis `data.js`, tetapi validasi di atas wajib tetap ada.

### 4.3 Inferensi model 260K dengan numpy (semantik `llama2.c/run.c`) — [dijalankan]

Dipakai untuk menghasilkan vektor uji `lab-tiga-generator` dan sebagai acuan silang bagi `LM` di browser. Inti forward (versi ringkas; berkas lengkap `run260k.py` di scratch riset):
```python
def forward(self, tok, pos):                        # satu token, satu posisi, dengan KV cache
    c, W = self.c, self.W
    x = W['emb'][tok].copy()
    H, hs, kvm = c['n_heads'], c['head_size'], c['n_heads'] // c['n_kv_heads']
    for l in range(c['n_layers']):
        xb = rms(x, W['rms_att'][l])                 # w * x / sqrt(mean(x^2) + 1e-5)
        q = rope(W['wq'][l] @ xb, pos)               # pasangan (2i, 2i+1); freq = 10000^-(i mod hs)/hs
        k = rope(W['wk'][l] @ xb, pos); v = W['wv'][l] @ xb
        self.kc[l, pos], self.vc[l, pos] = k, v
        out = np.empty(c['dim'], np.float32)
        for h in range(H):                           # GQA: head h memakai KV head h // kvm
            g = h // kvm
            kh = self.kc[l, :pos+1, g*hs:(g+1)*hs]; vh = self.vc[l, :pos+1, g*hs:(g+1)*hs]
            sc = kh @ q[h*hs:(h+1)*hs] / np.sqrt(np.float32(hs))
            sc = np.exp(sc - sc.max()); sc /= sc.sum()
            out[h*hs:(h+1)*hs] = sc @ vh
        x = x + W['wo'][l] @ out
        xb = rms(x, W['rms_ffn'][l])
        h1, h3 = W['w1'][l] @ xb, W['w3'][l] @ xb
        x = x + W['w2'][l] @ ((h1 / (1 + np.exp(-h1))) * h3)   # SwiGLU
    return W['wcls'] @ rms(x, W['rms_final'])        # wcls = embedding (berbagi)
```
Keluaran nyata (greedy, 96 langkah, prompt ikut tercetak seperti `run.c`; 4 prompt selesai dalam 0,37 detik):
```text
"Once upon a time" -> Once upon a time, there was a little girl named Lily. She loved to play outside in the park. One day, she saw a big, red ball. She wanted to play with it, but it was too high.
Lily's mom said, "Lily, let's go to the park." Lily was sad and didn't
"Tom had a red ball" -> Tom had a red ball. He liked to play with his toys. He liked to play with his toys. He liked to play with his toys. One day, he saw a big ball. ...
"" (hanya BOS) -> identik dengan cerita "Once upon a time" di atas
top-5 setelah "Once upon a time": [',' 0.9688] [' there' 0.0287] [' in' 0.0003] [' on' 0.0003] ['ut' 0.0002]
```
**Jebakan yang ditemukan.** (1) Keluaran `print` Python di konsol Windows cp1252 gagal untuk karakter `\u200a` di vocabulary; jalankan dengan `PYTHONIOENCODING=utf-8`. (2) Setelah token BOS, spasi di depan potongan pertama dibuang (`decode` di `run.c`). (3) Token byte `<0xNN>` harus di-decode menjadi byte mentah. (4) Generasi berhenti bila token berikutnya = 1 (BOS), bukan 2.

### 4.4 Korpus 260K + n-gram kata — [dijalankan]

Resep (untuk aset `korpus260k` yang dipakai `lab-tiga-generator`): 300 cerita, tiap cerita mulai dari BOS, sampling suhu 1,0 dengan `numpy.random.default_rng(1948)`, maksimal 200 langkah, berhenti di BOS. Sampling: `p = softmax(logits/T)`, `idx = searchsorted(cumsum(p), rng.random()*sum(p))`. Lalu teks dipecah dengan regex `[a-z']+|[.,!?"]` (huruf kecil) dan setiap cerita diapit `<s>` … `</s>`.
```text
model_tokens 59.723 | chars 129.361 | sha256 e4e0e9649003cf41bac16a039585cd077963dbf799e33d74b4d4d05389579b71 | 68,4 detik
word_tokens 31.558 | unigram unik 2.164 | bigram unik 10.642 | trigram unik 19.625
P(· | "once upon") = a 0,9819 (217 dari 221) | P(· | "upon a") = time 1,0 | P(· | "named lily") = "." 0,7717, went 0,0978
greedy trigram "Once upon a time" -> once upon a time , there was a little girl named lily . she loved to play with his friends . one day , a little girl named lily . she loved to play
```
Builder yang menjalankan ulang skrip yang sama di mesin ini harus memperoleh SHA-256 yang sama; bila berbeda (versi numpy atau BLAS lain), pakai korpus barunya dan perbarui vektor uji n-gram, bukan sebaliknya.

### 4.5 Pembangun sidecar — [dijalankan]

`build_sidecar.py` (scratch riset) menggabungkan data tonggak, silsilah, kurva, lanskap, aturan ELIZA, dan keluaran 4.3–4.4, memvalidasi (id unik, tahun ≤ 2026, garis sah, URL, silsilah maju dalam waktu), lalu menghitung semua vektor uji di §7. Keluaran: 109 tonggak, 60 silsilah, 162 kB. Rumus yang dipakai untuk angka pertumbuhan: laju per tahun \(g=(b/a)^{1/\Delta t}\) dengan \(\Delta t\) dalam tahun dari tanggal pertengahan bulan; waktu penggandaan \(=\ln 2/\ln g\).

## 5. Angka penting & praktik industri

Semua angka di bawah ada di sidecar `kurva_skala` lengkap dengan URL dan kondisi; tanggal baca 2026-12-24.

### 5.1 Empat kurva dalam satu tabel

| Kurva | Titik awal | Titik akhir | Kelipatan | Laju per tahun (dihitung) |
|---|---|---|---|---|
| Parameter (dense → total MoE) | GPT-1 117M (Jun 2018) | GPT-3 175B (Mei 2020) | ×1.496 | ×45,3 (2018–2020) |
| Parameter total MoE | GPT-3 175B (Mei 2020) | Kimi K3 2,8T (Jul 2026) | ×16 | ×1,57 (2020–2026) |
| Parameter **aktif** | GPT-3 175B (dense) | Kimi K3 104B aktif | ×0,59 | turun |
| Token training | GPT-3 300B (Mei 2020) | DeepSeek-V4 >32T (Apr 2026) | ≥×107 | ≥×2,2 |
| Panjang konteks | GPT-1 512 (Jun 2018) | DeepSeek-V4 1.048.576 (Apr 2026) | ×2.048 | ×2,65 (penggandaan ±8,5 bulan) |
| Harga output, tier hemat | GPT-4 $60 (Mar 2023, flagship saat itu) | gpt-6-luna $0,50 (Sep 2026) | ÷120 | ÷3,9 |
| Harga kemampuan setara GPT-4 (Epoch AI, MMLU ≥86, campuran 3:1) | $37,50 (Mar 2023) | $0,18 (Feb 2025) | ÷208 | Epoch: ÷40/tahun untuk soal sains PhD |
| Harga output, flagship OpenAI (seri kurasi; tier pro tidak dimasukkan, lihat §15.2) | gpt-4.1 $8 (Apr 2025, titik terendah) | gpt-6-astra $50 (Sep 2026) → gpt-6.3-astra $40 (Des 2026) | ×5 lalu ×4 | naik |

**Porsi parameter aktif MoE (dihitung dari angka resmi):** DeepSeek-V3 5,5% (37B/671B) → Kimi K2 3,2% → DeepSeek-V4-Pro 3,1% → Kimi K3 3,7% → Qwen3.8-2.4T-A95B 3,9% (aktif dari nama repo). Aturan praktis 2026: flagship terbuka mengaktifkan beberapa persen parameternya per token.

### 5.2 Harga: cara membaca halaman harga 2026

| Fakta | Nilai | Sumber |
|---|---|---|
| gpt-6.3-astra, konteks pendek / panjang | $8/$40 vs $16/$60 per juta token; cached input $0,40 | halaman harga OpenAI |
| gpt-6-luna | $0,10/$0,50; cached $0,01 | halaman harga OpenAI |
| Claude Fable 5.2, fast mode | $16/$80 (standar $8/$40), "up to 2.5x higher output tokens per second" | release notes Anthropic 9 Nov 2026 |
| Claude Opus 5.6 / Sonnet 5.6 | $4/$20 / $2/$10 | release notes 21 Des 2026 |
| Claude Opus 5 → Opus 5.5 | $5/$25 (24 Jul 2026) → $4/$20 (22 Sep 2026); harga Opus turun di 5.5, bukan di 5.6 | release notes Anthropic |
| Claude Opus 4 dan 4.1 → Opus 4.5 | $15/$75 → $5/$25 | halaman harga Anthropic |
| Gemini 3.8 Flash | $0,75/$3,75 s.d. 31 Des 2026 → $1,50/$7,50 mulai 1 Jan 2027 | halaman harga Gemini |
| Tokenizer Anthropic sejak Opus 4.7 | teks yang sama ±30% lebih banyak token | release notes (Fable 5, Sonnet 5) |

Aturan praktis: (1) bandingkan harga per **tugas**, bukan per token; (2) catat ambang konteks panjang (OpenAI: tarif Long berlaku untuk seluruh request bila input melebihi 272.000 token, termasuk gpt-6.x; halaman harga 2026-12-24); (3) output termasuk token thinking.

### 5.3 Compute dan data: angka yang boleh dikutip

- Transformer big (2017): 300.000 langkah, 3,5 hari pada 8 GPU P100; base 100.000 langkah, 12 jam (makalah).
- GPT-2 (2019): 40 GB teks internet (blog OpenAI).
- GPT-3 (2020): semua ukuran dilatih total 300 miliar token (Tabel 2.1 makalah).
- Llama 3 (2024): korpus ±15T token multibahasa; 405B dilatih 15,6T token; makalah Llama 3 menyebut Llama 2 memakai 1,8T token, sedangkan makalah Llama 2 sendiri menyebut 2T (catat perbedaan ini; titik kurva memakai angka makalah Llama 2).
- DeepSeek-V3 (2024): 14,8T token; DeepSeek-V4 (2026): ">32T diverse and high-quality tokens".
- Anthropic (4 Des 2026, klaim resmi satu pihak): sebagian besar model Claude rilisan 2026 dilatih dengan **kurang dari \(10^{26}\) FLOPs**; compute training "typically overestimated" di diskusi publik.
- Biaya training model tertutup: tidak dipublikasikan. Jangan menampilkan estimasi pihak ketiga tanpa label.

### 5.4 Konteks: dari 512 ke sejuta token

GPT-1 512 (config) → GPT-2 1.024 → GPT-3 2.048 → GPT-4 8.192 dan 32.768 (Mar 2023) → Claude 100K (11 Mei 2023, naik dari 9K) → GPT-4 Turbo 128K (6 Nov 2023) → Gemini 1.5 Pro 1M (diumumkan 15 Feb 2024; API 9 Apr 2024; 2M waitlist 14 Mei 2024) → Claude Sonnet 4 1M beta (12 Agu 2025) → 2026: 1.048.576 di config DeepSeek-V4, Kimi K3, Qwen4-35B-A3B, Mistral Large 4, GLM-5.4, MiniMax-M3; 1.050.000 di GPT-6.3 Astra; 1M di Claude Opus 5.x/Fable 5.x dan Gemini Carbon. Aturan praktis: konteks yang diiklankan ≠ konteks yang dipakai dengan baik (M18, M27).

### 5.5 Knowledge cutoff

Dua contoh resmi memberi jarak cutoff → rilis sekitar 6–7 bulan: GPT-4 Turbo (April 2023 → 6 Nov 2023, ±190 hari) dan GPT-6.3 Astra (18 Mei 2026 → 11 Des 2026, 207 hari). Aturan praktis (dari dua titik saja): anggap model "ketinggalan" setengah tahun pada hari rilisnya, dan lebih lama lagi sesudahnya.

## 6. Perkembangan terbaru 2025–2026

### 6.1 Garis waktu rilis yang diverifikasi (Januari 2025 → 24 Desember 2026)

| Tanggal | Peristiwa | Sumber primer |
|---|---|---|
| 2025-01-22 | DeepSeek-R1 (arXiv; repo HF 2025-01-20, MIT) | arXiv 2501.12948 |
| 2025-01-31 | o3-mini | changelog OpenAI |
| 2025-02-24 | Claude Sonnet 3.7, extended thinking | release notes Anthropic |
| 2025-02-27 | GPT-4.5 research preview | changelog OpenAI |
| 2025-03-18 | METR: time horizon tugas panjang | arXiv 2503.14499 |
| 2025-04-01 | Llama 4 (repo HF dibuat; Llama terakhir) | API HF |
| 2025-04-04 | Gemini 2.5 Pro preview | changelog Gemini |
| 2025-04-16 | Codex CLI | changelog OpenAI |
| 2025-04-27 / 05-14 | Qwen3 (repo HF / laporan teknis) | API HF; arXiv 2505.09388 |
| 2025-05-22 | Claude Opus 4 & Sonnet 4 | release notes |
| 2025-07-11 / 07-28 | Kimi K2 (repo / laporan) | API HF; arXiv 2507.20534 |
| 2025-08-04 / 08-08 | gpt-oss-120b/20b (repo / model card) | API HF; arXiv 2508.10925 |
| 2025-08-07 | GPT-5, GPT-5 mini, GPT-5 nano | changelog OpenAI |
| 2025-08-12 | Claude Sonnet 4: beta konteks 1M | release notes |
| 2025-09-29 | DeepSeek-V3.2-Exp (DSA); Claude Sonnet 4.5 | API HF; release notes |
| 2025-11-13 | GPT-5.1 | changelog OpenAI |
| 2025-11-18 | Gemini 3 Pro preview | changelog Gemini |
| 2025-11-24 | Claude Opus 4.5 + parameter effort | release notes |
| 2025-12-11 | GPT-5.2 | changelog OpenAI |
| 2025-12-31 | mHC (DeepSeek) | arXiv 2512.24880 |
| 2026-01-12 | Engram: conditional memory | arXiv 2601.07372 |
| 2026-02-05 | Claude Opus 4.6 (adaptive thinking; budget_tokens manual deprecated) | release notes |
| 2026-02-16 / 02-17 | Qwen3.5-397B-A17B; GLM-5 (laporan) | API HF; arXiv 2602.15763 |
| 2026-04-02 | Gemma 4 (peluncuran di Gemini API) | changelog Gemini |
| 2026-04-07 | Claude Mythos Preview (pratinjau riset bergerbang, Project Glasswing) | release notes |
| 2026-04-22 / 04-26 | DeepSeek-V4 Pro & Flash (repo / arXiv) | API HF; arXiv 2606.19348 |
| 2026-04-24 | GPT-5.5 | changelog OpenAI |
| 2026-06-09 | Claude Fable 5 & Mythos 5 (tier baru) | release notes |
| 2026-06-13 / 07-27 | Kimi K3 (repo / laporan) | API HF; arXiv 2607.24653 |
| 2026-07-09 | GPT-5.6 Sol/Terra/Luna | changelog OpenAI |
| 2026-07-24 | Claude Opus 5 (konteks 1M default) | release notes |
| 2026-07-28 | Spesifikasi MCP 2026-07-28 | modelcontextprotocol.io |
| 2026-08-08 | Qwen3.8-2.4T-A95B | API HF |
| 2026-09-03 | GPT-6 Astra | changelog OpenAI |
| 2026-09-10 | OpenAI Agents API (beta) | changelog OpenAI |
| 2026-09-22 | GPT-6 Sol & GPT-6 Luna; Claude Opus 5.5 | changelog; release notes |
| 2026-09-30 | Mistral Large 4 (repo) | API HF |
| 2026-10-07 | Claude Haiku 5.5 | release notes |
| 2026-10-26 | GPT-6.1 Terra | changelog OpenAI |
| 2026-11-07…17 | SEA-LION v5 | API HF |
| 2026-11-09 | Claude Fable 5.2 & Mythos 5.2 | release notes |
| 2026-11-10 / 11-18 | Gemini Carbon / Gemini Neon (GA) | changelog Gemini |
| 2026-11-17 | GPT-6.2 Astra & Sol | changelog OpenAI |
| 2026-11-22 | OpenAI "Perplexity and Intelligence" | openai.com |
| 2026-12-03 | Qwen4-35B-A3B | API HF |
| 2026-12-04 | Anthropic "pacing the frontier" | anthropic.com |
| 2026-12-11 | GPT-6.3 Astra; persistent reasoning (beta); video understanding | changelog OpenAI |
| 2026-12-18 | Gemini Helium (GA) | changelog Gemini |
| 2026-12-21 | Claude Opus 5.6 & Sonnet 5.6 | release notes |

### 6.2 Sumber lintas modul "State of LLM" (dipakai M20, M44, M45)

Dataset lengkap: sidecar `state_of_llm` (25 baris tertutup, 19 baris terbuka; tiap baris: org, model, ID, rilis, ukuran, konteks, lisensi, klaim, URL, keyakinan). Ringkasan per 24 Des 2026:

**Tertutup (ukuran, arsitektur, compute: tidak dipublikasikan untuk semua baris).**
| Vendor | Model terbaru per tier (ID API) | Rilis | Konteks | Harga in/out per 1M | Klaim vendor |
|---|---|---|---|---|---|
| OpenAI | GPT-6.3 Astra (`gpt-6.3-astra`) | 2026-12-11 | 1.050.000; output maks 128.000 | $8/$40 | reasoning untuk coding kompleks, desain visual, riset; cutoff 18 Mei 2026 |
| OpenAI | GPT-6.2 Sol (`gpt-6.2-sol`) | 2026-11-17 | — | $2/$10 | coding dan agent sehari-hari |
| OpenAI | GPT-6.1 Terra (`gpt-6.1-terra`) | 2026-10-26 | — | $1/$5 | penalaran visual, computer use presisi |
| OpenAI | GPT-6 Luna (`gpt-6-luna`) | 2026-09-22 | — | $0,10/$0,50 | tier termurah di tabel harga OpenAI |
| Anthropic | Claude Fable 5.2 (`claude-fable-5-2`); Mythos 5.2 (`claude-mythos-5-2`, hanya organisasi terverifikasi) | 2026-11-09 | 1M | $8/$40 | penalaran berat dan kerja agentic jangka panjang |
| Anthropic | Claude Opus 5.6 (`claude-opus-5-6`) | 2026-12-21 | 1M* | $4/$20 | agentic coding dan knowledge work jangka panjang |
| Anthropic | Claude Sonnet 5.6 (`claude-sonnet-5-6`) | 2026-12-21 | 1M* | $2/$10 | coding, agent, enterprise |
| Anthropic | Claude Haiku 5.5 (`claude-haiku-5-5`) | 2026-10-07 | 1M; output maks 128K | (lihat halaman harga) | volume tinggi, latensi rendah |
| Google | Gemini Carbon (`gemini-4-carbon`) | 2026-11-10 | 1M | (lihat halaman harga) | model reasoning terkuat Google |
| Google | Gemini Neon (`gemini-4-neon`), Gemini Helium (`gemini-helium`) | 2026-11-18, 2026-12-18 | 1M (halaman model dan changelog Gemini) | — | frontier cepat; volume tinggi |
| xAI | Grok 4.7 (`grok-4.7`) | 2026-09-21 | 500K | — | **petunjuk pramuka, tidak dibuka ulang** |

\* Konteks Opus 5.6/Sonnet 5.6 tidak tertulis di catatan rilisnya; 1M diambil dari release notes Opus 5/5.5 dan Sonnet 5 (keluarga sama). Builder: tulis "1M (menurut dokumentasi keluarga model)".

**Terbuka (bobot bisa diunduh).**
| Org | Model | Repo dibuat | Total / aktif | Konteks (config) | Lisensi |
|---|---|---|---|---|---|
| DeepSeek | DeepSeek-R1 | 2025-01-20 | 671B / 37B (arsitektur V3) | — | MIT |
| Alibaba | Qwen3-235B-A22B | 2025-04-27 | 235,09B / 22B | 40.960 | Apache-2.0 |
| Moonshot | Kimi K2 | 2025-07-11 | 1T / 32B | 131.072 | kustom |
| OpenAI | gpt-oss-120b | 2025-08-04 | 116,83B / 5,1B† | 131.072 | Apache-2.0 |
| Alibaba | Qwen3.5-397B-A17B | 2026-02-16 | 403,40B tersimpan / 17B | 262.144 | Apache-2.0 |
| Google | Gemma 4 31B | 2026-03-11 | 31,27B dense | 262.144 | Apache-2.0 |
| DeepSeek | DeepSeek-V4-Pro / Flash | 2026-04-22 | 1,6T / 49B; 284B / 13B | 1.048.576 | MIT |
| MiniMax | MiniMax-M3 | 2026-06-02 | 427,04B tersimpan | 1.048.576 | kustom |
| Moonshot | Kimi K3 | 2026-06-13 | 2,8T / 104B | 1.048.576 | kustom |
| Alibaba | Qwen3.8-2.4T-A95B | 2026-08-08 | 2.446,18B / 95B (nama) | 262.144 | kustom |
| Mistral | Mistral Large 4 (`-1T-A52B`) | 2026-09-30 | ±1T / 52B (nama repo) | 1.048.576 | kustom |
| Z.ai | GLM-5.4 | 2026-12-01 | (tidak dibaca) | 1.048.576 | kustom |
| Alibaba | Qwen4-35B-A3B | 2026-12-03 | 56,82B tersimpan (35B + n-gram embedding + MTP) / 3B | 1.048.576 | Apache-2.0 |
| DeepSeek | DeepSeek-V4.1-Flash-1214 | 2026-12-12 | 763,21B tersimpan | — | MIT |

† Parameter aktif gpt-oss dari model card (dikutip pramuka S2); total dari API HF.

Pola yang diajarkan: (1) MoE triliunan parameter dengan beberapa persen aktif menjadi bentuk flagship terbuka; (2) 1.048.576 token menjadi nilai config standar 2026; (3) lisensi terbelah: MIT/Apache untuk sebagian, lisensi kustom untuk flagship (Kimi, Qwen3.8, MiniMax, Mistral Large 4, GLM-5.4); (4) Meta tidak lagi merilis Llama baru di organisasi `meta-llama` sesudah Llama 4.

**Apa yang membedakan tertutup dan terbuka (untuk G4):** tertutup memimpin di frontier dan menjual harness (Agents API, managed agents), tetapi tidak mempublikasikan arsitektur, ukuran, atau compute; terbuka mempublikasikan config, laporan teknis, dan resep RL, sehingga hampir semua yang bisa diajarkan tentang arsitektur 2026 berasal dari model terbuka.

### 6.3 Enam alasan model makin kuat: bukti per alasan

| # | Alasan | Dinyatakan resmi | Pihak ketiga | Spekulasi (jangan ditulis sebagai fakta) |
|---|---|---|---|---|
| 1 | Pretraining masih membaik, makin cepat pada 2026 | OpenAI 22 Nov 2026: log-perplexity GPT-3.5 ≈0,99, GPT-4 ≈0,91, kini <0,8 pada dataset held-out tetap; Anthropic 4 Des 2026 mempublikasikan kurvanya sendiri; DeepSeek-V4 >32T token | METR 24 Nov 2026: sejak awal 2026 loss OpenAI turun ±4–10× lebih cepat daripada 2022–2025, tergantung cara fit | penyebabnya (misalnya riset dibantu AI); staf METR masih berdiskusi |
| 2 | RL skala besar | Anthropic: "large-scale RL brought large gains in capability … but almost no change in loss"; DeepSeek-R1 (RL murni); o1 "trained with reinforcement learning" (changelog 12 Sep 2024); GLM-5 (RL asinkron), Kimi K3 (RL agentic sejuta token), gpt-oss (distilasi + RL) | — | porsi compute RL di lab tertutup |
| 3 | Attention efisien untuk konteks 1M | DeepSeek-V4 (CSA+HCA), GLM-5 (DSA), Kimi K3 (KDA), Qwen4 (Gated DeltaNet + sparse attention), MiniMax (MSA) | — | arsitektur attention GPT-6.x/Claude 5.x/Gemini 4 |
| 4 | MoE sangat jarang | Kimi K3 16 dari 896 expert, 104B/2,8T; DeepSeek-V4-Pro 49B/1,6T | — | apakah model tertutup memakai MoE |
| 5 | Test-time compute bisa diatur | OpenAI effort low…max + persistent reasoning ≤24 jam (11 Des 2026); Anthropic effort (24 Nov 2025) dan adaptive thinking; Qwen3 thinking budget | Snell dkk. 2024 | jumlah token thinking model tertutup per tugas |
| 6 | Harness dan tool | OpenAI Agents API "managed Codex harness" (10 Sep 2026); MCP 2024 → spesifikasi 2026-07-28; task budgets Anthropic (16 Apr 2026); computer use (22 Okt 2024) | METR time horizon | porsi kemajuan dari harness vs bobot |

Catatan penting untuk `s-mengapa-kuat`: Anthropic juga menyatakan kemajuan algoritmik mendominasi dan model 2026-nya mayoritas di bawah \(10^{26}\) FLOPs. Itu **klaim satu vendor**; sajikan dengan label "dinyatakan resmi oleh Anthropic".

### 6.4 Indonesia dan Asia Tenggara dalam lanskap (deliverable 8)

| Inisiatif | Organisasi | Rilis | Lisensi | Status per 24 Des 2026 |
|---|---|---|---|---|
| SEA-LION v5 (Qwen 9B/27B/397B-A17B-Plus, Gemma E2B, Nemotron E4B) | AI Singapore | repo HF 7–17 Nov 2026 | tag MIT (cek lisensi model dasar) | aktif; versi 397B-A17B-Plus ber-config identik dengan Qwen3.5-397B-A17B |
| Sahabat-AI v1 (Gemma2 9B, Llama3 8B, continued pretraining) | GoTo & Indosat Ooredoo Hutchison | 2024-11-06 | gemma / llama3 | basis keluarga Sahabat-AI |
| Llama-Sahabat-AI-v2-70B-IT | GoTo & Indosat | 2025-05-30 | llama3.1 | berita: bahasa Indonesia, Jawa, Sunda, Bali, Batak |
| gemma3-27b-cpt-gotoai-v3-instruct | GoTo | 2025-12-03 | gemma | repo terbaru GoToCompany |
| Aplikasi Sahabat-AI bersama Komdigi | Komdigi & Indosat | 2026-02-25 | — | berita nasional (sekunder) |
| Sailor2 8B/20B | Sea AI Lab | 2025-02-18 | Apache-2.0 | tidak ada rilis teks baru sesudahnya |
| SeaLLMs v3 | DAMO Academy | 2024-07 | kustom | tidak aktif untuk teks sejak 2025 |
| MERaLiON 2/3 | A*STAR | 2026-03…05 | kustom | fokus audio |
| Komodo-7B | Yellow.ai | 2024-02 | llama2 | tidak diperbarui |

Kesimpulan untuk halaman: model regional 2026 adalah **adaptasi** (continued pretraining atau post-training) dari keluarga terbuka global (Qwen, Gemma, Llama, Nemotron), bukan pretraining dari nol. Ini contoh nyata manfaat bobot terbuka bagi bahasa Indonesia. Benchmark dan data Indonesia milik M15 dan M40; regulasi milik M43.

### 6.5 Yang berubah pada paruh kedua 2026 (ringkas)

1. Nama tier menggantikan mini/nano: OpenAI Astra › Sol › Terra › Luna (sejak 9 Jul 2026); Anthropic Fable/Mythos di atas Opus/Sonnet/Haiku; Google Carbon/Neon/Helium.
2. Reasoning menjadi sumber daya yang diatur dan bisa berjalan berjam-jam (persistent reasoning ≤24 jam).
3. Harness dijual sebagai produk (Agents API).
4. Lab mulai mempublikasikan pretraining loss sebagai ukuran "pacing".
5. Model terbuka kelas triliun parameter dengan laporan teknis lengkap (Kimi K3, DeepSeek-V4, Qwen3.8).

## 7. Spesifikasi lab interaktif

Semua data lab berasal dari sidecar (dikemas builder ke `data.js` lewat `VAI.registerModule('m01', {...})`) atau dari aset nyata `stories260k` (Fase 0B) dan `korpus260k` (dibuat builder M01 dengan resep §4.4). Tidak ada `fetch`. Setiap titik bertanggal menampilkan kotak "sumber · tanggal".

### 7.1 `lab-rel-waktu-3d` — Rel Waktu 1948–2026 (3D)

**Tujuan.** Menempatkan 109 tonggak (108 dalam 1948–2026 + leluhur Markov 1913) pada rel 3D dengan sembilan jalur garis keturunan. *Yang harus disadari:* kemajuan bukan garis lurus; ada jeda panjang (laporan ALPAC 1966, Lighthill 1973) lalu lompatan rapat (75 tonggak sesudah 2017).

**Data.** `tonggak.baris` (kolom `id, t, garis, nama, penulis_org, venue, gagasan, dampak, url, modul, bagian, leluhur`).

**Algoritma.**
```text
L = 100; T0 = 1948; T1 = 2027
x_linear(t) = L * (t - T0) / (T1 - T0)
x_lensa(t, tau) = L * (1 - ln(1 + (T1 - t)/tau) / ln(1 + (T1 - T0)/tau))     # dekade terakhir melebar
z(garis) = indeks_garis * 4          # 9 jalur: simbolik, statistik, representasi, arsitektur, pretraining, posttraining, agent, multimodal, efisiensi
y: tonggak dalam jalur yang sama dan |Δt| < 0,25 tahun ditumpuk: y = 1,2 * urutan_dalam_tumpukan
leluhur (t < 1948): diletakkan di x = -4 dengan garis putus "sebelum 1948"
klik tonggak -> kartu: tahun-bulan, nama, penulis/organisasi, venue, gagasan, dampak, tautan primer, chip modul terkait
```
**Kontrol.** Skala waktu (Linear | Lensa, default Lensa); τ lensa (1–10, default 3); filter garis (9 checkbox, semua aktif); sorot bagian (5 anchor era); pencarian nama; tombol "Putar 80 tahun" (kamera bergerak sepanjang rel, dipakai juga untuk video); tombol kembali ke sudut awal.
**Visual.** `v.lanes` + `v.tube` untuk rel; tonggak = bola berwarna per garis (variabel tema, bukan kode warna keras; bentuk berbeda untuk 2 garis yang warnanya mirip agar tidak bergantung warna); pita transparan per bagian era; label dekade di bawah rel; penanda kecil "laporan ALPAC" dan "laporan Lighthill" di jalur simbolik. Fallback teks (tabel tonggak) bila WebGL tidak ada.

**Vektor uji** (dihitung `build_sidecar.py`):
| Tonggak | t | x_linear | x_lensa (τ=3) |
|---|---|---|---|
| shannon1948 | 1948,5417 | 0,686 | 0,200 |
| eliza1966 | 1966,0417 | 22,838 | 7,511 |
| lstm1997 | 1997,8750 | 63,133 | 28,327 |
| transformer2017 | 2017,4583 | 87,922 | 56,759 |
| chatgpt2022 | 2022,8750 | 94,778 | 73,852 |
| r1_2025 | 2025,0417 | 97,521 | 84,811 |
| opus56_2026 | 2026,9583 | 99,947 | 99,583 |

Agregat: per garis = statistik 7, simbolik 6, representasi 7, arsitektur 18, efisiensi 13, pretraining 20, posttraining 20, agent 10, multimodal 8 (total 109). Per bagian: simbolik-statistik 20, neural 14, transformer 11, llm 26, reasoning-agent 38. Jeda terpanjang antar tonggak berurutan (tanpa leluhur): 10,5 tahun (jelinek1976 → backprop1986), 7,542 (rosenblatt1958 → eliza1966), 7,208 (nplm2003 → rnnlm2010), 4,625 (lstm1997 → bleu2002). Readout lab: "jeda terpanjang di dataset ini" (jeda ini juga mencerminkan pilihan tonggak, katakan itu).
**Kasus tepi.** Tonggak tanpa bulan (12 baris) diletakkan di tengah tahun; filter yang mengosongkan semua garis menampilkan pesan, bukan kanvas kosong; layar 390 px: label hanya untuk tonggak yang disorot.

### 7.2 `lab-silsilah` — Graf Silsilah Gagasan (2D)

**Tujuan.** Menunjukkan garis "memengaruhi" antar tonggak. *Yang harus disadari:* attention, embedding, dan prediksi token berikutnya masing-masing punya leluhur puluhan tahun (attention ← alignment SMT 1990; embedding ← hipotesis distribusional 1954; prediksi token ← Markov 1913/Shannon 1948).

**Data.** `silsilah.baris` (60 sisi: `dari, ke, alasan, jenis, sumber_url`) + posisi dari `tonggak`.

**Algoritma.**
```text
posisi node: x = x_lensa(t, 3), y = indeks_garis * 50 (+ jitter tumpukan seperti 7.1)
sisi: kurva Bezier dari node "dari" ke "ke"; garis putus untuk jenis "konseptual"
filter garis G: tampilkan node dengan garis ∈ G; sisi tampil bila kedua ujungnya tampil
   (opsi "tampilkan sisi lintas garis" menambahkan sisi bila salah satu ujung ∈ G)
klik node n: leluhur = BFS mundur lewat parents; keturunan = BFS maju lewat children
   jalur_terpanjang(n) = 0 bila tanpa parent, selain itu 1 + max(jalur_terpanjang(p))
readout: jumlah leluhur, leluhur tertua (t minimum), rentang tahun, jalur terpanjang
hover sisi: alasan + tautan sumber
```
**Kontrol.** Filter 9 garis; toggle sisi lintas garis (default aktif); toggle "hanya kutipan langsung" (menyembunyikan 5 sisi konseptual); klik node; tombol reset.
**Visual.** Kanvas `Plot` 2D, waktu kiri ke kanan; node disorot dengan cincin; leluhur ungu, keturunan hijau (atau pola garis bila warna tidak terbedakan).

**Vektor uji.**
| Node diklik | Jumlah leluhur | Leluhur tertua | Rentang | Jalur terpanjang (sisi) |
|---|---|---|---|---|
| transformer2017 | 7 | markov1913 | 104 tahun | 6 |
| r1_2025 | 19 | markov1913 | 112 tahun | 11 |
| chatgpt2022 | 18 | markov1913 | 109 tahun | 11 |
| word2vec2013 | 3 | harris1954 | 59 tahun | 2 |
| engram2026 | 2 | markov1913 | 113 tahun | 2 |
| qwen4_2026 | 2 | mamba2023 | 3 tahun | 2 |

Sisi di dalam satu garis: simbolik 0, statistik 4, representasi 5, arsitektur 11, pretraining 9, posttraining 8, agent 1, multimodal 2, efisiensi 3; lintas garis 17 (total 60).
**Kasus tepi.** Node tanpa sisi (misalnya `t5_2019`, `charrnn2015`) tetap tampil abu-abu; filter satu garis "simbolik" menghasilkan 0 sisi (tampilkan teks "tidak ada sisi di dalam garis ini; nyalakan sisi lintas garis").

### 7.3 `lab-paradigma` — Satu Tugas, Tujuh Era (2D)

**Tujuan.** Tugas "lanjutkan kalimat ini" digambar sebagai pipeline untuk P1–P7. *Yang harus disadari:* komponen buatan tangan terus digantikan komponen yang dipelajari; sesudah 2014 semua komponen *di dalam* model dipelajari, dan rekayasa manusia pindah ke luar (prompt, templat, harness).

**Data.** `pipeline_tujuh_era.era[]` (komponen: `nama, fungsi, asal ∈ {tangan, data, dipelajari, eksternal}, lokasi ∈ {model, sekitar}`; plus `hilang`, `pelajaran`, `contoh`).

**Algoritma.**
```text
untuk era terpilih k: gambar kotak komponen berurutan kiri→kanan di dalam bingkai "model";
   komponen lokasi=sekitar digambar di luar bingkai
warna/arsir per asal: tangan = arsir abu, data = biru keabuan, dipelajari = hijau, eksternal = biru
mode bandingkan: komponen era k-1 yang tidak ada di era k ditampilkan pudar dengan label dari `hilang`
readout: porsi_dipelajari = (#dipelajari + #data)/#komponen;
         porsi_dipelajari_dalam_model = sama, hanya komponen lokasi=model; #komponen_sekitar_model
contoh mini per era (teks statis, bukan model hidup): P1 dari ELIZA, P2 dari n-gram, P7 = diagram loop thinking→tool
```
**Kontrol.** Slider era P1…P7 (default P1); toggle "bandingkan dengan era sebelumnya"; hover komponen → fungsi + tonggak contoh (tautan ke kartu rel waktu).
**Vektor uji.**
| Era | #komponen | porsi_dipelajari | porsi_dipelajari_dalam_model | #komponen_sekitar_model |
|---|---|---|---|---|
| P1 Aturan | 4 | 0,00 | 0,000 | 0 |
| P2 N-gram | 4 | 0,25 | 0,333 | 1 |
| P3 Neural LM | 5 | 0,60 | 0,750 | 1 |
| P4 Seq2seq + attention | 5 | 0,80 | 1,000 | 1 |
| P5 Transformer pretrained | 5 | 0,80 | 1,000 | 1 |
| P6 Chat model | 5 | 0,60 | 1,000 | 2 |
| P7 Reasoning + tool | 5 | 0,60 | 1,000 | 2 |

**Kasus tepi.** Porsi keseluruhan turun di P6–P7 karena komponen sekitar bertambah; readout harus menampilkan *kedua* porsi agar tidak menimbulkan kesan "makin banyak buatan tangan di dalam model".

### 7.4 `lab-grafik-skala` — Empat Kurva Skala (2D)

**Tujuan.** Parameter, token training, panjang konteks, dan harga per juta token terhadap waktu, skala log, setiap titik bersumber. *Yang harus disadari:* skala naik berlipat-lipat, tetapi harga flagship tidak selalu turun; yang turun adalah harga untuk kemampuan setara. Parameter aktif bahkan turun.

**Data.** `kurva_skala.parameter` (15 titik), `token_training` (8), `konteks` (14), `harga_per_juta_token` (22, lima seri). Titik `keyakinan: "sedang"` digambar berongga; titik bertanggal setelah 2026-12-24 (Gemini 3.8 Flash, 2027-01) digambar berongga dengan label "terjadwal".

**Algoritma.**
```text
t = tahun + (bulan - 0,5)/12; y = log10(nilai)  (harga: pilih in atau out)
garis tren opsional: least squares y = a + b·t pada titik yang tampil
   laju per tahun g = 10^b; waktu penggandaan = log10(2)/b (hanya bila b > 0)
dua titik dipilih pengguna: g2 = (v2/v1)^(1/(t2 - t1))
mode parameter: toggle total | aktif (aktif = kolom aktif bila MoE, selain itu nilai)
tooltip: model, nilai, tanggal, kondisi, keyakinan, sumber
```
**Kontrol.** Tab kurva (4); sumbu log/linear (default log); toggle total/aktif; toggle harga in/out; checkbox seri harga (OpenAI flagship, OpenAI hemat, Anthropic Opus, Anthropic tier teratas, Google); toggle garis tren; mode "pilih dua titik".
**Vektor uji** (tren dari titik terpilih; label di UI: "tren dari titik di grafik ini, bukan hukum alam"):
| Kasus | Hasil |
|---|---|
| Parameter, semua 15 titik (total) | b = 0,4480 → ×2,806/tahun, penggandaan 0,672 tahun |
| Parameter 2017–2022 (7 titik, termasuk Transformer big 2017) | ×5,515/tahun, penggandaan 0,406 tahun; bila hanya 2018–2022 (6 titik): ×6,482/tahun, penggandaan 0,371 tahun |
| Parameter **aktif**, titik 2020–2026 | b = −0,0752 → ×0,841/tahun (turun) |
| Token training, 8 titik | ×2,291/tahun, penggandaan 0,836 tahun |
| Konteks, 14 titik | ×2,628/tahun, penggandaan 0,717 tahun |
| Harga output OpenAI flagship (11 titik) | ×0,986/tahun (praktis datar); input ×0,739/tahun |
| Harga output OpenAI hemat (4 titik) | ×0,784/tahun |
| Dua titik: GPT-1 (2018-06, 117M) → GPT-3 (2020-05, 175B) | ×45,3/tahun |
| Dua titik: konteks GPT-1 512 → DeepSeek-V4 1.048.576 | ×2,647/tahun; kelipatan 2.048 |
| log10: Transformer big 8,328; GPT-1 8,068; BERT-Large 8,531; GPT-2 9,176; GPT-3 11,243; Chinchilla 10,845 | posisi sumbu Y |

**Kasus tepi.** Model tertutup tidak punya titik parameter: tampilkan catatan "GPT-4/5/6, Claude, Gemini: ukuran tidak dipublikasikan" di sudut grafik. Dua titik bertanggal sama (GPT-4 8K dan 32K) digeser horizontal sedikit. Sumbu linear untuk parameter membuat semua titik sebelum 2020 menempel di nol: itu justru pelajaran tentang skala log.

### 7.5 `lab-tiga-generator` — ELIZA vs N-gram vs Model 260K (2D, aset nyata)

**Tujuan.** Prompt yang sama dijawab tiga generasi. *Yang harus disadari:* perbedaan kualitas berasal dari cara pengetahuan disimpan (33 aturan tulisan tangan → 19.625 entri trigram → 260.032 bobot terlatih), bukan dari "trik" baru.

**Data.** Aturan ELIZA (`eliza_aturan`); aset `stories260k` (bobot + tokenizer 512); aset `korpus260k` (300 cerita yang dibangkitkan model 260K, SHA-256 `e4e0e964…9b71`, ±129 kB teks, lisensi mengikuti model MIT karena bukan teks TinyStories). N-gram dihitung di browser dari korpus itu.

**Algoritma.**
```text
ELIZA: port JS persis dari §4.1 (normalisasi, kandidat diurutkan (−peringkat, posisi, indeks), dekomposisi, giliran templat, memori FIFO, default)
N-gram (kata, huruf kecil, token = [a-z']+ | [.,!?"], cerita diapit <s> … </s>):
   P3(c|a,b) = count(a,b,c)/count(a,b); bila (a,b) tak pernah muncul -> P2(c|b); bila b tak pernah muncul -> P1(c)
   greedy: argmax, seri dipecah urutan leksikografis; berhenti di </s> atau setelah N kata
   sampling: TXT/LM sampler dengan RNG bersama (mulberry32) dan seed
260K: LM.load(VAI.weights['stories260k']); encode = BOS + dummy prefix spasi + BPE merge (§3a); greedy = argmax; berhenti di BOS (id 1)
Readout "memori": ELIZA 33 aturan | n-gram 19.625 trigram + 10.642 bigram + 2.164 unigram dari 31.558 kata | 260K 260.032 parameter
```
**Kontrol.** Preset prompt (pasangan ID/EN): "Halo, saya merasa sedih hari ini." / "Once upon a time"; "Pacarku menyuruhku ke sini." / "One day, Lily went to the park"; "Saya punya kucing hitam." / "Tom had a red ball"; plus kotak teks bebas per bahasa. Mode greedy/sampling; suhu 0–1,5 (default 0 = greedy); langkah 16–128 (default 64); orde n-gram 2/3/4 (default 3); seed (default 1948); tombol "mulai ulang ELIZA".
**Visual.** Tiga kolom: teks keluaran dengan token disorot (kuning) untuk n-gram dan 260K; di bawahnya kartu "di mana pengetahuan disimpan" dengan angka memori; untuk 260K, batang top-5 token berikutnya pada langkah pertama.

**Vektor uji.**
1. ELIZA, dialog adaptasi Weizenbaum (objek baru): "Semua laki-laki sama saja." → "Kemiripan apa yang kamu lihat?" [sama/0]; "Pacarku yang menyuruhku datang ke sini." (giliran ke-3) → "Pacarmu yang menyuruhmu datang ke sini?" [milik/0]; giliran ke-6 "Aku butuh bantuan, itu pasti." → "Mari kita bahas lebih jauh mengapa pacarmu yang menyuruhmu datang ke sini." [memori]; giliran ke-7 "Cuaca hari ini cerah." → "Silakan lanjutkan." [default]. Daftar lengkap 15 pasangan di sidecar `eliza_aturan.vektor_uji`.
2. Tokenizer 260K: "Once upon a time" → `[1, 403, 407, 261, 378]`; "Tom had a red ball" → `[1, 274, 287, 381, 261, 352, 266, 268, 388]`; "One day, Lily went to the park" → `[1, 385, 328, 432, 317, 263, 377, 267, 265, 282, 295, 433]`.
3. 260K top-5 setelah "Once upon a time": "," 0,9688; " there" 0,0287; " in" 0,0003; " on" 0,0003; "ut" 0,0002 (toleransi ±0,002 karena float32 JS vs numpy).
4. 260K greedy "Once upon a time", 96 langkah: "Once upon a time, there was a little girl named Lily. She loved to play outside in the park. One day, she saw a big, red ball. She wanted to play with it, but it was too high.\nLily's mom said, \"Lily, let's go to the park.\" Lily was sad and didn't". Prompt kosong (hanya BOS) memberi teks yang sama.
5. N-gram (korpus seed 1948): P(·|once upon) = a 0,9819 (217/221); P(·|upon a) = time 1,0 (221/221); P(·|named lily) = "." 0,7717 (71/92), went 0,0978; P(·|lily was) = so 0,2558, happy 0,1395.
6. N-gram greedy "Once upon a time" (30 kata): "once upon a time , there was a little girl named lily . she loved to play with his friends . one day , a little girl named lily . she loved to play".

**Kasus tepi.** (a) Prompt bahasa Indonesia ke model 260K: tokenizer jatuh ke token byte dan keluaran kacau; tampilkan peringatan "model ini hanya mengenal cerita anak berbahasa Inggris". (b) N-gram backoff ke unigram memilih "." (unigram terbanyak, 0,0717): tampilkan label "backoff". (c) Greedy berulang ("He liked to play with his toys" ×3 pada prompt "Tom had a red ball"): ini fenomena decoding, tautkan ke M26. (d) Aset `korpus260k` belum ada → kolom n-gram menampilkan status `aset-belum-ada`, bukan crash.

## 8. Spesifikasi gambar, diagram & storyboard video

Semua gambar digambar ulang sebagai SVG (`figure.fig > svg.dg`) dengan warna dari variabel tema (MEDIA-PLAN §2); tidak ada gambar paper yang disalin.

**G1 — Garis waktu ringkas tujuh era.** Pita horizontal 1948–2026 dengan skala lensa yang sama seperti lab (τ = 3), tujuh pita paradigma yang boleh bertumpuk karena era saling tumpang tindih: P1 Aturan (1966–1990-an), P2 N-gram (akar 1948, dominan 1980-an–2000-an), P3 Neural LM (2003–2013), P4 Seq2seq + attention (2014–2016), P5 Transformer pretrained (2017–2020), P6 Chat model (2020–2023), P7 Reasoning + tool (2024–2026). Di tiap pita 2–3 tonggak berlabel (P1: ELIZA 1966, SHRDLU 1972; P2: Shannon 1948, Jelinek 1976, Kneser–Ney 1995; P3: NPLM 2003, word2vec 2013; P4: seq2seq & attention 2014; P5: Transformer 2017, BERT 2018, GPT-2 2019; P6: GPT-3 2020, InstructGPT & ChatGPT 2022; P7: o1 2024, DeepSeek-R1 2025, GPT-6.3 Astra & Opus 5.6 Des 2026). Penanda kecil "laporan ALPAC 1966" dan "laporan Lighthill 1973" dengan ikon kepingan salju; penanda "ChatGPT dibuka untuk publik 30 Nov 2022" dengan catatan "bukan awal teknologinya". Kaki gambar: sumber = sidecar `tonggak`.

**G2 — Empat generasi blok arsitektur (tabel bergambar).** Empat kolom, masing-masing diagram blok kecil bawah→atas: (1) 2017: Add&Norm sesudah sublapis (post-LN), multi-head attention, FFN ReLU 4×d, posisi sinusoidal, encoder–decoder; (2) 2019 GPT-2: LayerNorm sebelum sublapis (pre-LN), masked attention, FFN GELU, posisi terlatih 1.024; (3) 2023–2025: RMSNorm, GQA (head query berbagi KV, gambar 8 Q → 4 KV seperti model 260K), RoPE (ikon rotasi), SwiGLU (tiga matriks), opsional MoE top-k; (4) akhir 2026: tumpukan berselang "3 lapis linear attention (Gated DeltaNet) : 1 lapis attention jarang" seperti Qwen4, MoE dengan banyak kotak expert kecil (tulis "256 expert, 8 aktif + 1 shared"), jalur residual bercabang 4 (mHC/gated residual). Warna: attention ungu (jarang/linear = ungu bergaris), FFN/expert hijau, norm/posisi abu bergaris, residual cyan. Baris bawah tiap kolom: "contoh model" + sumber (Vaswani dkk. 2017 Gbr. 1; config GPT-2; config Llama 3.1/Qwen3; card dan config Qwen4-35B-A3B, Kimi K3, DeepSeek-V4). Kaki gambar: "Rincian di M12, M17–M19. Diadaptasi dari Vaswani dkk. (2017), Gambar 1, dan konfigurasi resmi."

**G3 — Enam alasan model makin kuat.** Enam ubin mengelilingi lingkaran "model frontier 2026". Tiap ubin: judul alasan, satu bukti pendek dengan lencana sumber ("resmi" hijau, "pihak ketiga" biru, "spekulasi" abu bergaris), dan chip modul: (1) pretraining masih membaik → M16, M44 (OpenAI 22 Nov 2026; METR 24 Nov 2026); (2) RL skala besar → M24, M25 (Anthropic 4 Des 2026; DeepSeek-R1); (3) attention efisien konteks 1M → M17, M18 (DeepSeek-V4, GLM-5, Kimi K3, Qwen4); (4) MoE sangat jarang → M19 (Kimi K3 16/896, aktif 3,7%); (5) test-time compute diatur → M25 (effort, persistent reasoning ≤24 jam); (6) harness & tool → M31–M33 (Agents API, MCP). Kotak bawah: "Tidak diketahui publik: ukuran, arsitektur, dan compute model tertutup".

**G4 — Peta lanskap 24 Desember 2026.** Dua panel. Kiri "vendor tertutup": tangga tier per vendor — OpenAI (Astra › Sol › Terra › Luna, dengan model terbaru per tier dan tanggal), Anthropic (Fable/Mythos › Opus › Sonnet › Haiku; Mythos diberi gembok "akses terverifikasi"), Google (Carbon › Neon › Helium), xAI (Grok 4.7, label "petunjuk"). Kanan "keluarga terbuka": kartu per keluarga dengan model terbaru, total/aktif, lisensi (lencana MIT/Apache vs kustom): DeepSeek (V4-Pro 1,6T/49B MIT; V4.1-Flash-1214), Moonshot (Kimi K3 2,8T/104B), Qwen (Qwen3.8-2.4T-A95B; Qwen4-35B-A3B Apache), Z.ai (GLM-5.4), MiniMax (M3), Mistral (Large 4), Google (Gemma 4, Apache), OpenAI (gpt-oss, Apache, satu-satunya model terbuka OpenAI), Meta (Llama 4, diberi label "rilis terakhir di meta-llama, Apr 2025"). Cincin bawah "inisiatif regional": SEA-LION v5, Sahabat-AI. Cap tanggal besar "24 Des 2026 — lineup berganti tiap bulan". Sumber: sidecar `state_of_llm`, `asia_tenggara`.

**G5 — Data, compute, algoritma (+ post-training).** Empat kolom, masing-masing tiga lompatan dengan angka: **Data**: GPT-2 40 GB teks (2019) → Chinchilla 1,4T token (2022) → DeepSeek-V4 >32T token (2026). **Compute**: AlexNet dilatih di dua GPU (2012) → Transformer big 3,5 hari di 8 GPU P100 (2017) → klaim Anthropic: mayoritas model Claude 2026 < 10^26 FLOPs (label "klaim vendor"). **Algoritma**: backprop (1986) → attention (2014) → Transformer (2017) → MoE dari 1991 ke 896 expert (2026). **Post-training**: RL dari preferensi (2017) → InstructGPT/ChatGPT (2022) → RL dengan reward terverifikasi, DeepSeek-R1 (2025). Panah bawah: "lompatan besar biasanya butuh lebih dari satu pendorong sekaligus".

### Storyboard video `v-sejarah-80-tahun` (±120 detik, tanpa suara, teks di layar)

Visual memakai `V3` rel waktu dan data sidecar yang sama dengan lab (angka di layar hasil hitungan, bukan karangan).

| Adegan | Durasi | Visual | Teks di layar | Data |
|---|---|---|---|---|
| 1 | 0–12 dtk | Kamera di ujung kiri rel; huruf acak berubah menjadi "pendekatan bigram" bahasa Inggris | "1948 — Shannon: bahasa sebagai peluang. Tebak simbol berikutnya." | `shannon1948`, `markov1913` (leluhur, berkedip) |
| 2 | 12–26 dtk | Jalur simbolik menyala: Turing 1950, Dartmouth 1955, gelembung chat ELIZA (contoh "Pacarku…" → "Pacarmu…?") | "1950–1972 — Aturan tulisan tangan. ELIZA terdengar pintar tanpa memahami." | `turing1950`, `dartmouth1955`, `eliza1966`, `shrdlu1972`; vektor uji ELIZA |
| 3 | 26–36 dtk | Rel meredup biru dingin; label ALPAC 1966, Minsky–Papert 1969, Lighthill 1973 | "Musim dingin AI: janji terlalu besar, dana menyusut." | `alpac1966`, `minsky1969`, `lighthill1973` |
| 4 | 36–52 dtk | Jalur statistik: tabel n-gram tumbuh, angka V³ = 1,25×10¹⁴ muncul; backprop 1986 dan LSTM 1997 menyala tipis di jalur arsitektur | "1976–2000 — Statistik menang: hitung, jangan tulis aturan. Tapi tabelnya meledak." | `jelinek1976`, `ibmsmt1990`, `kneserney1995`, `backprop1986`, `lstm1997`; §2.1 |
| 5 | 52–70 dtk | Vektor kata berpendar (word2vec), busur attention 2014, lalu blok Transformer 2017; rel beralih ke skala lensa | "2003–2017 — Pengetahuan pindah ke bobot. Attention lalu Transformer." | `nplm2003`, `word2vec2013`, `attention2014`, `transformer2017` |
| 6 | 70–88 dtk | Kurva log parameter, token, konteks naik bersama; GPT-3 dan ChatGPT menyala | "2020–2023 — Skala: konteks ×2.048 sejak 2018. Lalu RLHF menjadikannya asisten." | `kurva_skala`; `gpt3_2020`, `instructgpt2022`, `chatgpt2022` |
| 7 | 88–108 dtk | Loop "berpikir → tool → periksa"; menara MoE 896 expert dengan 16 menyala; jam 24 jam | "2024–2026 — Reasoning dilatih dengan RL, agent memakai tool, MoE triliunan parameter, konteks sejuta token." | `o1_2024`, `r1_2025`, `kimik3_2026`, `gpt63_2026`, `opus56_2026` |
| 8 | 108–120 dtk | Rel utuh dari 1913 sampai 2026, empat kata berurutan muncul | "Aturan → hitungan → bobot → bobot + RL + tool. Data per 24 Des 2026." | ringkasan; cap tanggal |

## 9. Kesalahan umum, miskonsepsi & tips debugging

### 9.1 Miskonsepsi wajib (dengan bukti tandingan)

1. **"AI generatif muncul tiba-tiba pada 2022."** Bukti: objektif prediksi token sudah dipakai Markov (1913) dan Shannon (1948); teks generatif neural sudah populer sejak char-RNN (2015) dan GPT-2 (Feb 2019); ChatGPT (30 Nov 2022) adalah model "sibling" InstructGPT (Mar 2022) yang dibuka untuk umum. Yang terjadi pada 2022 adalah titik masuk ke publik.
2. **"Kemajuan hanya karena model makin besar."** Bukti: Chinchilla 70B mengalahkan Gopher 280B dengan data 4× lebih banyak (2022); LLaMA-13B mengungguli GPT-3 175B pada banyak benchmark (2023); Anthropic menyatakan RL skala besar membawa lonjakan kapabilitas dengan hampir tanpa perubahan pretraining loss dan kemajuan algoritmik mendominasi (2026); parameter aktif Kimi K3 (104B) lebih kecil dari GPT-3 (175B).
3. **"Transformer 2017 sama dengan model 2026."** Bukti: G2 — norm pindah (post-LN → pre-LN → RMSNorm), posisi berganti (sinusoidal → terlatih → RoPE parsial/NoPE), FFN berganti (ReLU → GELU → SwiGLU → MoE 896 expert), attention berganti (penuh → GQA → hibrida linear/jarang), bahkan residual berubah (mHC di DeepSeek-V4).
4. **"Harga AI selalu turun."** Bukti: output flagship OpenAI naik dari $8 (gpt-4.1) ke $50 (gpt-6-astra) lalu $40; Gemini 3.8 Flash naik ke $1,50/$7,50 mulai 1 Jan 2027; tokenizer baru Anthropic menaikkan jumlah token ±30%. Yang turun adalah harga kemampuan setara (Epoch AI: ÷40 per tahun untuk performa GPT-4 pada soal sains tingkat PhD) dan harga tier hemat ($0,50 output).
5. **"Arsitektur model tertutup diketahui publik."** Bukti: laporan teknis GPT-4 (2023) tidak mempublikasikan arsitektur maupun ukuran; system card dan dokumentasi model 2026 menyebut konteks, harga, dan kemampuan, bukan arsitektur; satu-satunya dokumen arsitektur OpenAI sejak GPT-2 adalah model card gpt-oss (2025). Angka "GPT-4 = sekian triliun parameter" yang beredar adalah spekulasi.

### 9.2 Miskonsepsi tambahan

6. **"ELIZA mengerti pasiennya."** ELIZA hanya mencocokkan pola dan membalik kata ganti; lab tiga generator membuktikannya dengan masukan tanpa kata kunci ("Cuaca hari ini cerah." → "Silakan lanjutkan.").
7. **"N-gram sudah mati."** Engram (Jan 2026) memodernkan embedding N-gram untuk lookup O(1) dan dipakai sebagai pelengkap MoE; BLEU (berbasis n-gram) masih dipakai evaluasi terjemahan.
8. **"Emergent berarti ajaib."** Sebagian lonjakan adalah efek metrik (contoh \(p^5\) di §2.8).
9. **"Knowledge cutoff = tanggal rilis."** GPT-6.3 Astra: cutoff 18 Mei 2026, rilis 11 Des 2026.
10. **"Konteks 1 juta token berarti model memakai semuanya dengan baik."** Konteks yang diiklankan adalah batas, bukan jaminan kualitas (M18, M27).
11. **"Meta masih merilis Llama terbaru."** Repo resmi `meta-llama` berhenti di Llama 4 (April 2025) per 24 Des 2026.

### 9.3 Tips debugging untuk builder

- **Tanggal:** parse `YYYY-MM` sebagai pertengahan bulan; tonggak tanpa bulan di pertengahan tahun. Jangan memakai `Date` lokal (zona waktu menggeser bulan).
- **Skala log:** sumbu log tidak boleh menerima nol atau negatif; harga \$0,01 (cached) tetap positif. Uji dengan vektor log10 di §7.4.
- **Lensa:** `x_lensa(2027) = L`; nilai t > 2027 menghasilkan log negatif → clamp ke `T1 − 0,001`.
- **Port ELIZA:** urutan sortir kandidat harus stabil `(−peringkat, posisi, indeks)`; regex `\b` JavaScript sama dengan Python untuk huruf ASCII; normalisasi dulu sebelum mencocokkan.
- **Tokenizer 260K:** jangan lupa token *dummy prefix* spasi; decode membuang spasi pertama setelah BOS; token `<0xNN>` adalah byte mentah.
- **Angka di catatan vs skrip:** bila angka skrip builder berbeda dari catatan ini, pakai angka skrip dan catat selisihnya (FACTS §6).
- **Data bertanggal:** setiap titik yang tampil wajib menampilkan sumber dan tanggal; titik `keyakinan: "sedang"` berongga.

## 10. Bank soal kuis

1. Dengan vocabulary 50.000 kata, berapa banyak trigram yang mungkin?
   - A) 1,5×10⁵ · B) 2,5×10⁹ · C) 1,25×10¹⁴ · D) 50.000³ / 3
   - Jawaban: indeks 2 (C). \(50.000^3 = 1{,}25\times10^{14}\); B adalah jumlah bigram. Inilah kutukan dimensi n-gram.
2. Chinchilla 70B dilatih dengan 1,4T token. Berapa token per parameter?
   - A) 2 · B) 20 · C) 200 · D) 0,05
   - Jawaban: indeks 1 (B). 1,4×10¹² / 7×10¹⁰ = 20. GPT-3 hanya 300B/175B ≈ 1,7.
3. Jawaban 5 token dinilai exact match. Akurasi per token 0,9 dan saling bebas. Berapa skor exact match?
   - A) 0,90 · B) 0,59 · C) 0,45 · D) 0,18
   - Jawaban: indeks 1 (B). \(0{,}9^5 \approx 0{,}590\). Metrik "semua-atau-tidak" membuat kenaikan halus tampak seperti lonjakan emergent.
4. Konteks naik dari 512 token (GPT-1) ke 1.048.576 token (DeepSeek-V4). Berapa kali lipat?
   - A) 512 · B) 1.024 · C) 2.048 · D) 4.096
   - Jawaban: indeks 2 (C). 1.048.576 / 512 = 2.048 = 2¹¹.
5. Kimi K3: 2,8T parameter total, 104B aktif. Berapa persen parameter yang aktif per token?
   - A) 0,37% · B) 3,7% · C) 37% · D) 10,4%
   - Jawaban: indeks 1 (B). 104/2.800 ≈ 0,037. Inilah "MoE sangat jarang".
6. Tokenizer baru menghasilkan ±30% lebih banyak token untuk teks yang sama. Teks yang dulu 1 juta token output kini dibayar $20 per juta token. Berapa biayanya?
   - A) $14 · B) $20 · C) $26 · D) $30
   - Jawaban: indeks 2 (C). 1,3 juta token × $20/juta = $26. Harga per token tidak sebanding lintas tokenizer.
7. ELIZA versi kita menerima "Pacarku yang menyuruhku datang ke sini." Mengapa jawabannya "Pacarmu yang menyuruhmu datang ke sini?"
   - A) Model memahami hubungan asmara · B) Aturan kata ganti membalik akhiran -ku menjadi -mu lalu menggemakan kalimat · C) Jawaban diambil dari data training · D) Ada model bahasa kecil di dalam ELIZA
   - Jawaban: indeks 1 (B). Tidak ada pemahaman; hanya pola + refleksi, dan kalimat itu disimpan di memori untuk dipakai lagi.
8. Mana yang **bukan** alasan model makin kuat yang didukung dokumen resmi per Desember 2026?
   - A) RL skala besar pada post-training · B) MoE sangat jarang pada model terbuka · C) Jumlah parameter GPT-6 yang dipublikasikan OpenAI · D) Test-time compute yang bisa diatur
   - Jawaban: indeks 2 (C). Ukuran GPT-6 tidak dipublikasikan; angka yang beredar spekulasi.
9. Inti "The Bitter Lesson" (Sutton, 2019) adalah…
   - A) Model kecil selalu lebih baik · B) Metode umum yang memanfaatkan komputasi mengalahkan pengetahuan manusia yang ditanam tangan dalam jangka panjang · C) Data berkualitas tidak penting · D) Aturan simbolik akan kembali menang
   - Jawaban: indeks 1 (B). Nuansa 2026: rekayasa manusia pindah ke harness dan data, dan kemajuan algoritmik ikut dominan.
10. Apa masalah yang diselesaikan attention Bahdanau (2014) pada encoder–decoder?
   - A) Vocabulary terlalu besar · B) Seluruh kalimat sumber dipaksa masuk satu vektor tetap · C) Training butuh GPU · D) Tidak ada data paralel
   - Jawaban: indeks 1 (B). Decoder memilih bagian sumber yang relevan di setiap langkah (soft alignment).
11. Output flagship OpenAI: $60 (GPT-4, 2023), $8 (gpt-4.1, 2025), $50 (gpt-6-astra, Sep 2026). Kesimpulan yang benar?
   - A) Harga AI selalu turun · B) Harga flagship bisa naik; yang turun konsisten adalah harga kemampuan setara · C) Harga tidak pernah berubah · D) Harga ditentukan jumlah parameter yang dipublikasikan
   - Jawaban: indeks 1 (B). Epoch AI mengukur harga untuk performa setara GPT-4 turun ±40× per tahun pada soal sains tingkat PhD; harga flagship justru bisa naik.
12. GPT-6.3 Astra dirilis 11 Des 2026 dengan knowledge cutoff 18 Mei 2026. Implikasi yang tepat?
   - A) Model tahu semua berita sampai Desember 2026 · B) Untuk peristiwa sesudah Mei 2026 model butuh konteks, pencarian, atau RAG · C) Cutoff tidak berpengaruh pada model reasoning · D) Cutoff sama dengan tanggal rilis
   - Jawaban: indeks 1 (B). Jarak cutoff–rilis 207 hari.

## 11. Latihan & rancangan kode pendamping

### Latihan
1. **Perluas ELIZA (Python, dijalankan pembaca).** Tambahkan 5 aturan baru (misalnya topik "ujian", "uang", "kesehatan") dengan peringkat yang masuk akal, lalu tulis 5 vektor uji (masukan → keluaran yang diharapkan). Pertanyaan refleksi: berapa banyak aturan yang dibutuhkan agar ELIZA menjawab 50 kalimat acak dari temanmu tanpa jatuh ke default? Kaitkan dengan bitter lesson.
2. **Tambah tonggak dan uji validator.** Tambahkan 3 tonggak (misalnya PaLM 2022, Qwen3.5 2026, satu tonggak Indonesia) ke salinan sidecar, jalankan `bangun_linimasa.py`, perbaiki sampai `LOLOS`. Hitung ulang jeda terpanjang dan jumlah tonggak sesudah 2017.
3. **Hitung laju pertumbuhan sendiri.** Pilih dua titik dari `kurva_skala` (misalnya konteks GPT-3 2.048 → Claude 100K) dan hitung \(g=(v_2/v_1)^{1/\Delta t}\). Bandingkan dengan garis tren lab. Mengapa dua titik bisa memberi angka sangat berbeda dari regresi?

### Rancangan berkas `code/`

| Berkas | Tujuan | Antarmuka | Tingkat verifikasi | Keluaran yang diharapkan |
|---|---|---|---|---|
| `code/eliza_mini.py` | ELIZA Bahasa Indonesia untuk lab dan latihan | `python eliza_mini.py` (interaktif, ketik "keluar" untuk berhenti); `python eliza_mini.py --uji` menjalankan 15 vektor uji dan mencetak `15/15 cocok` | [dijalankan] | persis tabel §4.1 |
| `code/bangun_linimasa.py` | validator sidecar tonggak + silsilah | `python bangun_linimasa.py <sidecar.json>`; keluar 0 bila lolos | [dijalankan] | ringkasan JSON + 3 peringatan URL http + `LOLOS` |
| `code/korpus_260k.py` (usulan, opsional) | membangkitkan aset `korpus260k` dari `stories260K.bin` | `python korpus_260k.py --model <dir> --cerita 300 --seed 1948 --keluar korpus260k.txt` | [dijalankan] ±70 dtk di CPU | SHA-256 `e4e0e964…9b71`, 59.723 token model, 31.558 kata |

**Proyek `llm_mini`:** modul ini tidak memiliki berkas `project/` (`meta.project` kosong).

## 12. Video YouTube terverifikasi

Semua lolos `node tools/yt-verify.mjs` pada 2026-12-24 (`ok: true`, playable, `embeddable: true`). Durasi dan tanggal dari metadata halaman watch.

| ID | Judul persis | Kanal | Durasi | Tanggal | Bahasa | Bagian | Alasan cocok | Bukti |
|---|---|---|---|---|---|---|---|---|
| `OFS90-FX6pg` | The 35 Year History of ChatGPT | Art of the Problem | 26:55 | 2023-11-27 | EN | `s-era-neural`, `s-era-transformer`, `s-era-llm` | video sejarah utama: dari RNN awal sampai GPT-4 dan tool use | chapter: 02:55 first use of state units (RNN), 05:30 word clustering, 10:10 sentiment neuron, 12:30 transformer, 15:50 GPT-1, 17:00 GPT-2, 17:55 GPT-3, 18:20 in-context learning, 19:40 ChatGPT / GPT-4, 21:10 tool use |
| `LPZh9BOjkQs` | Large Language Models explained briefly | 3Blue1Brown | 7:58 | 2024-11-20 | EN | `s-linimasa` | pengantar singkat pretraining, transformer, chatbot; dibuat untuk pameran Computer History Museum | deskripsi |
| `zjkBMFhNj_g` | [1hr Talk] Intro to Large Language Models | Andrej Karpathy | 59:48 | 2023-11-22 | EN | `s-era-llm`, `s-mengapa-kuat` | pipeline pretraining → asisten, scaling laws, tool use, "System 1/2" | chapter: 14:14 Finetuning into an Assistant, 25:43 LLM Scaling Laws, 27:43 Tool Use, 35:00 Thinking, System 1/2 |
| `7xTGNNLPyMI` | Deep Dive into LLMs like ChatGPT | Andrej Karpathy | 3:31:23 | 2025-02-05 | EN | `s-era-reasoning-agent` | dari pretraining ke RL dan DeepSeek-R1 | chapter: 02:07:28 supervised finetuning to reinforcement learning, 02:14:42 reinforcement learning, 02:27:47 DeepSeek-R1, 02:48:26 RLHF |
| `bZQun8Y4L2A` | State of GPT \| BRK216HFS | Microsoft Developer | 42:40 | 2023-05-25 | EN | `s-era-llm` | resep 2023: pretraining → SFT → reward model → RLHF | deskripsi menyebut pretraining, finetuning, RLHF |
| `UZDiGooFs54` | The moment we stopped understanding AI [AlexNet] | Welch Labs | 17:38 | 2024-07-01 | EN | `s-era-neural` | momen AlexNet 2012 (data + GPU + jaringan dalam) | judul, deskripsi |
| `rURRYI66E54` | AI Language Models & Transformers - Computerphile | Computerphile | 20:39 | 2019-06-26 | EN | `s-era-transformer` | penjelasan language model dan Transformer dari era GPT-2 (2019), bagus sebagai "suara zamannya" | judul, deskripsi (Rob Miles) |

Tidak ditemukan video berbahasa Indonesia yang layak (sejalan dengan temuan pramuka S4 §5c). Satu pencarian video khusus ELIZA tidak menghasilkan kandidat YouTube; gunakan teks sejarah (Shrager 2024) sebagai gantinya.

## 13. Referensi

Tanda [dicek] = dibuka atau metadata-nya diverifikasi pada 2026-12-24 (arXiv API, Crossref, ACL Anthology, halaman resmi, API Hugging Face). Daftar lengkap 109 tonggak beserta URL ada di sidecar.

### Paper dan dokumen klasik
- Markov, A. A. (1913/2006). An Example of Statistical Investigation of the Text *Eugene Onegin*… *Science in Context* 19(4):591–600. https://doi.org/10.1017/S0269889706001074 [dicek]
- Shannon, C. E. (1948). A Mathematical Theory of Communication. *BSTJ* 27(3):379–423. https://doi.org/10.1002/j.1538-7305.1948.tb01338.x [dicek]
- Turing, A. M. (1950). Computing Machinery and Intelligence. *Mind* LIX(236):433–460. https://doi.org/10.1093/mind/LIX.236.433 [dicek]
- Shannon, C. E. (1951). Prediction and Entropy of Printed English. *BSTJ* 30(1):50–64. https://doi.org/10.1002/j.1538-7305.1951.tb01366.x [dicek]
- Harris, Z. S. (1954). Distributional Structure. *WORD* 10(2–3):146–162. https://doi.org/10.1080/00437956.1954.11659520 [dicek]
- McCarthy, Minsky, Rochester, Shannon (1955). A Proposal for the Dartmouth Summer Research Project on Artificial Intelligence. http://jmc.stanford.edu/articles/dartmouth/dartmouth.pdf [dicek: PDF ada]
- Rosenblatt, F. (1958). The perceptron. *Psychological Review* 65(6):386–408. https://doi.org/10.1037/h0042519 [dicek]
- Weizenbaum, J. (1966). ELIZA—A Computer Program For the Study of Natural Language Communication Between Man and Machine. *CACM* 9(1):36–45. https://doi.org/10.1145/365153.365168 [dicek: metadata]
- ALPAC (1966). Language and Machines: Computers in Translation and Linguistics. https://nap.nationalacademies.org/catalog/9547/language-and-machines-computers-in-translation-and-linguistics [dicek: halaman ada]
- Minsky, M. & Papert, S. (1969). *Perceptrons*. MIT Press. https://mitpress.mit.edu/9780262630221/perceptrons/ [dicek]
- Winograd, T. (1972). Understanding natural language. *Cognitive Psychology* 3(1):1–191. https://doi.org/10.1016/0010-0285(72)90002-3 [dicek]
- Lighthill, J. (1973). Artificial Intelligence: A General Survey. http://www.chilton-computing.org.uk/inf/literature/reports/lighthill_report/p001.htm [dicek]
- Jelinek, F. (1976). Continuous speech recognition by statistical methods. *Proc. IEEE* 64(4):532–556. https://doi.org/10.1109/PROC.1976.10159 [dicek]
- Rumelhart, Hinton, Williams (1986). Learning representations by back-propagating errors. *Nature* 323:533–536. https://doi.org/10.1038/323533a0 [dicek]
- Katz, S. (1987). Estimation of probabilities from sparse data… *IEEE TASSP* 35(3):400–401. https://doi.org/10.1109/TASSP.1987.1165125 [dicek]
- Elman, J. L. (1990). Finding Structure in Time. *Cognitive Science* 14(2):179–211. https://doi.org/10.1207/s15516709cog1402_1 [dicek]
- Brown, P. F. dkk. (1990). A Statistical Approach to Machine Translation. *CL* 16(2). https://aclanthology.org/J90-2002/ [dicek]; Brown dkk. (1993) *CL* 19(2), https://aclanthology.org/J93-2003/ [dicek]
- Jacobs, Jordan, Nowlan, Hinton (1991). Adaptive Mixtures of Local Experts. *Neural Computation* 3(1):79–87. https://doi.org/10.1162/neco.1991.3.1.79 [dicek]
- Bengio, Simard, Frasconi (1994). Learning long-term dependencies with gradient descent is difficult. https://doi.org/10.1109/72.279181 [dicek]
- Kneser & Ney (1995). Improved backing-off for M-gram language modeling. ICASSP. https://doi.org/10.1109/ICASSP.1995.479394 [dicek]
- Hochreiter & Schmidhuber (1997). Long Short-Term Memory. https://doi.org/10.1162/neco.1997.9.8.1735 [dicek]
- Papineni dkk. (2002). BLEU. https://aclanthology.org/P02-1040/ [dicek]
- Bengio, Ducharme, Vincent, Jauvin (2003). A Neural Probabilistic Language Model. *JMLR* 3:1137–1155. https://www.jmlr.org/papers/v3/bengio03a.html [dicek]
- Mikolov dkk. (2010). Recurrent neural network based language model. Interspeech. https://www.isca-archive.org/interspeech_2010/mikolov10_interspeech.html [dicek]
- Krizhevsky, Sutskever, Hinton (2012). ImageNet Classification with Deep CNNs. NeurIPS. https://papers.nips.cc/paper_files/paper/2012/hash/c399862d3b9d6b76c8436e924a68c45b-Abstract.html [dicek]
- Pennington, Socher, Manning (2014). GloVe. EMNLP. https://doi.org/10.3115/v1/D14-1162 [dicek]
- Karpathy, A. (2015-05-21). The Unreasonable Effectiveness of Recurrent Neural Networks. https://karpathy.github.io/2015/05/21/rnn-effectiveness/ [dicek]
- Sutton, R. (2019). The Bitter Lesson. http://www.incompleteideas.net/IncIdeas/BitterLesson.html (situs tidak bisa diakses dari mesin riset pada 2026-12-24; lihat §15)
- Shrager, J. (2024). ELIZA Reinterpreted. arXiv 2406.17650. https://arxiv.org/abs/2406.17650 [dicek]
- Jurafsky & Martin, *Speech and Language Processing* (draf ed. 3), bab 6 "Vector Semantics and Embeddings". https://web.stanford.edu/~jurafsky/slp3/6.pdf [dicek: PDF ada] (sumber sekunder untuk sisi Harris → embedding)

### arXiv (judul, penulis, dan tanggal v1 diverifikasi lewat arXiv API) [dicek]
1301.3781 word2vec · 1310.4546 word2vec NeurIPS · 1406.1078 RNN Encoder–Decoder · 1409.3215 seq2seq · 1409.0473 attention · 1508.07909 BPE · 1511.01432 Dai & Le · 1512.03385 ResNet · 1609.08144 GNMT · 1701.06538 MoE · 1706.03762 Transformer · 1706.03741 RLHF dari preferensi · 1801.06146 ULMFiT · 1802.05365 ELMo · 1810.04805 BERT · 1909.08593 Ziegler · 1910.10683 T5 · 1911.02150 MQA · 2001.08361 scaling laws · 2005.11401 RAG · 2005.14165 GPT-3 · 2010.11929 ViT · 2103.00020 CLIP · 2108.07258 foundation models · 2109.01652 FLAN · 2201.11903 CoT · 2203.02155 InstructGPT · 2203.15556 Chinchilla · 2204.02311 PaLM · 2205.14135 FlashAttention · 2206.07682 emergent · 2210.03629 ReAct · 2211.05100 BLOOM · 2212.08073 Constitutional AI · 2302.13971 LLaMA · 2303.08774 GPT-4 · 2304.15004 mirage · 2304.08485 LLaVA · 2305.13245 GQA · 2305.18290 DPO · 2307.09288 Llama 2 · 2310.06770 SWE-bench · 2312.00752 Mamba · 2312.11805 Gemini · 2401.04088 Mixtral · 2402.03300 DeepSeekMath · 2403.05530 Gemini 1.5 · 2407.21783 Llama 3 · 2408.03314 test-time compute · 2412.06464 Gated DeltaNet · 2412.16720 o1 system card · 2412.19437 DeepSeek-V3 · 2501.12948 DeepSeek-R1 · 2503.14499 METR · 2505.09388 Qwen3 · 2507.20534 Kimi K2 · 2508.10925 gpt-oss · 2509.04664 Why LMs hallucinate · 2512.24880 mHC · 2601.07372 Engram · 2602.15763 GLM-5 · 2606.13392 MiniMax Sparse Attention · 2606.19348 DeepSeek-V4 · 2607.02770 Gemma 4 · 2607.24653 Kimi K3. Format URL: `https://arxiv.org/abs/<ID>`, misalnya https://arxiv.org/abs/1706.03762 [dicek].

### Dokumentasi vendor dan halaman resmi (dibaca 2026-12-24)
- Changelog OpenAI: https://developers.openai.com/api/docs/changelog.md [dicek]
- Harga OpenAI: https://developers.openai.com/api/docs/pricing.md [dicek]
- Halaman model GPT-6.3 Astra: https://developers.openai.com/api/docs/models/gpt-6.3-astra.md [dicek]
- OpenAI, "Introducing ChatGPT and Whisper APIs" (2023): https://openai.com/index/introducing-chatgpt-and-whisper-apis/ [dicek]; "GPT-4" (2023): https://openai.com/index/gpt-4-research/ [dicek]; DevDay (2023): https://openai.com/index/new-models-and-developer-products-announced-at-devday/ [dicek]; "Hello GPT-4o" (2024): https://openai.com/index/hello-gpt-4o/ [dicek]; "Introducing ChatGPT" (2022): https://openai.com/index/chatgpt/ [dicek]; GPT-1: https://openai.com/index/language-unsupervised/ [dicek]; GPT-2: https://openai.com/index/better-language-models/ [dicek]
- OpenAI, "Perplexity and Intelligence" (22 Nov 2026): https://openai.com/index/perplexity-and-intelligence/ [dicek]
- Release notes Anthropic: https://platform.claude.com/docs/en/release-notes/overview [dicek]; harga: https://platform.claude.com/docs/en/about-claude/pricing [dicek]; "Introducing 100K context windows" (2023): https://www.anthropic.com/news/100k-context-windows [dicek]; computer use (2024): https://www.anthropic.com/news/3-5-models-and-computer-use [dicek]; MCP (2024): https://www.anthropic.com/news/model-context-protocol [dicek]
- Anthropic, "Measuring capabilities / pacing the frontier" (4 Des 2026): https://www.anthropic.com/research/measuring-capabilities-pacing-frontier [dicek]
- METR, "Interpreting a recent acceleration in pretraining loss" (24 Nov 2026): https://metr.org/blog/2026-11-24-interpreting-a-recent-acceleration-in-pretraining-loss/ [dicek]
- Epoch AI, data insight "LLM inference price trends" (pihak ketiga): https://epoch.ai/data-insights/llm-inference-price-trends [dicek]
- Changelog Gemini API: https://ai.google.dev/gemini-api/docs/changelog.md.txt (dialihkan ke aistudio.google.com) [dicek]; daftar model: https://ai.google.dev/gemini-api/docs/models.md.txt [dicek]; harga: https://ai.google.dev/gemini-api/docs/pricing.md.txt [dicek]; Gemini 1.5 (2024): https://blog.google/technology/ai/google-gemini-next-generation-model-february-2024/ [dicek]
- MCP spesifikasi 2026-07-28: https://modelcontextprotocol.io/specification/2026-07-28/changelog [dicek: halaman ada]
- Hugging Face API dan config (createdAt, lisensi, total, max_position_embeddings): repo di tabel §6.2 dan `https://huggingface.co/karpathy/tinyllamas` [dicek]

### Berita dan sumber sekunder (diberi label)
- Bisnis.com (25 Feb 2026), Komdigi–Indosat merilis aplikasi Sahabat-AI: https://teknologi.bisnis.com/read/20260225/101/1955809/komdigi-indosat-rilis-llm-sahabat-ai-bisa-diunduh-di-android-dan-ios (hasil pencarian; tidak dibuka)
- NVIDIA blog, peluncuran Sahabat-AI 2024: https://blogs.nvidia.com/blog/indonesia-tech-leaders-sovereign-ai (hasil pencarian; tidak dibuka)

### Cara membaca lima dokumen terpenting
- **Shannon (1948).** Baca bagian awal tentang sumber diskrit dan contoh "approximations to English"; lompati teorema kanal. Pertanyaan pemandu: bagaimana teks dibangkitkan hanya dari peluang huruf dan kata sebelumnya? Ini akar langsung "prediksi token berikutnya".
- **Weizenbaum (1966).** Fokus pada struktur skrip (kata kunci, rank, dekomposisi, reassembly, MEMORY) dan contoh dialog; bandingkan dengan `eliza_mini.py`. Baca bagian akhir tentang kesan "pemahaman" pada pengguna: pelajaran evaluasi yang masih relevan.
- **Vaswani dkk. (2017).** Baca §3 (arsitektur) dan Tabel 3 (base 65 juta vs big 213 juta parameter); lewati detail BLEU. Tandai semua komponen yang kelak diganti (lihat G2).
- **Kaplan dkk. (2020) + Hoffmann dkk. (2022) sebagai pasangan.** Baca abstrak dan gambar utama keduanya berdampingan: Kaplan menekankan model besar yang dihentikan dini; Chinchilla mengoreksi menjadi parameter dan token diskalakan setara. Pelajaran: "hukum" skala bergantung pada eksperimen dan bisa direvisi.
- **DeepSeek-R1 (2025) + Anthropic "pacing the frontier" (2026).** R1 menunjukkan resep RL terbuka untuk reasoning; tulisan Anthropic menjelaskan mengapa lompatan RL tidak terlihat di pretraining loss. Bersama-sama keduanya menjawab "mengapa makin kuat" di luar ukuran model.

## 14. Glosarium modul

- **Statistical language model**: model yang memberi peluang pada urutan token, \(P(w_1..w_T)=\prod_t P(w_t\mid w_{<t})\); dari n-gram (Shannon 1948) sampai LLM, objektifnya sama, cara menghitung peluangnya yang berubah.
- **Bitter lesson**: esai Sutton (2019): dalam jangka panjang, metode umum yang memanfaatkan komputasi (pencarian, pembelajaran) mengalahkan pengetahuan manusia yang ditanam tangan.
- **Scaling hypothesis**: dugaan bahwa kemampuan meningkat secara dapat diprediksi bila parameter, data, dan compute diperbesar bersama; didukung scaling laws (Kaplan 2020; Chinchilla 2022) tetapi tidak menjelaskan lompatan dari RL dan algoritma.
- **Foundation model**: model yang dilatih luas pada data besar lalu diadaptasi ke banyak tugas (istilah Bommasani dkk. 2021); kelebihan dan cacatnya diwarisi semua aplikasi turunannya.
- **Emergent capability**: kemampuan yang tidak ada pada model kecil tetapi muncul pada model besar (Wei dkk. 2022); sebagian lonjakan ternyata efek metrik tak-kontinu (Schaeffer dkk. 2023).
- **Knowledge cutoff**: batas waktu data training; peristiwa sesudahnya tidak diketahui model kecuali diberikan lewat konteks atau tool (contoh: GPT-6.3 Astra, cutoff 18 Mei 2026, rilis 11 Des 2026).
- **Musim dingin AI**: periode kekecewaan setelah ekspektasi berlebihan yang diikuti menyusutnya dana dan minat riset (contoh dokumen: laporan ALPAC 1966, laporan Lighthill 1973).
- **ELIZA**: program percakapan Weizenbaum (CACM 1966) berbasis kata kunci berperingkat, pola dekomposisi, templat jawaban, dan refleksi kata ganti; skrip terkenalnya DOCTOR.
- **Pergeseran paradigma**: perubahan cara standar membangun sistem, di modul ini diukur dari komponen yang ditulis tangan vs dipelajari (P1 aturan → P7 reasoning + tool).
- **Efek ELIZA**: kecenderungan manusia mengira program memahami karena jawabannya terdengar relevan.
- **Garis keturunan gagasan**: rantai karya yang saling mengutip atau membangun satu sama lain; di lab silsilah diwakili sisi "A → B" bersumber.
- **Laporan ALPAC**: laporan komite NAS/NRC (1966) yang menilai penerjemahan mesin saat itu belum layak; memicu penyusutan dana MT di AS.
- **Laporan Lighthill**: laporan untuk Science Research Council Inggris (1973) yang mengkritik hasil AI; dasar pemotongan dana AI di Inggris.
- **Kurva skala**: grafik besaran (parameter, token training, konteks, harga) terhadap waktu, biasanya pada sumbu log; berbeda dari scaling law (M16) yang menghubungkan loss dengan compute.

## 15. Catatan ketidakpastian & koreksi

### 15.1 Belum terverifikasi atau hanya sebagian
- **The Bitter Lesson**: situs incompleteideas.net tidak bisa diakses dari mesin riset (fetch, curl, dan Wayback gagal pada 2026-12-24). Tahun 2019 dan isi pokok dari ingatan yang sangat umum; sidecar menyimpan tahun 2019 tanpa bulan. Builder: tautkan URL dan cek ulang tanggalnya sebelum menulis bulan.
- **Angka GPT-1 "117M"**: berasal dari makalah GPT-2 (PDF ada, teks tidak berhasil diekstrak). Checkpoint resmi HF `openai-community/openai-gpt` menyimpan 119.680.512 parameter. Titik kurva diberi `keyakinan: "sedang"`.
- **Dialog Weizenbaum**: urutan masukan di §2.4 diadaptasi dari contoh percakapan terkenal di makalah 1966, tetapi teks bahasa Inggris aslinya tidak dibuka ulang (CACM berbayar). Jangan menulis "terjemahan persis".
- **Angka Shannon 1951** (perkiraan entropi bahasa Inggris dalam bit per huruf) sengaja tidak dikutip; M03 harus membacanya dari makalah.
- **Musim dingin AI kedua** (akhir 1980-an) hanya dari sumber sekunder.
- **Harga GPT-4 Turbo ($10/$30) dan GPT-4o peluncuran ($5/$15)** dihitung dari pernyataan relatif resmi ("3x/2x cheaper", "50% cheaper"); keduanya cocok dengan harga campuran 3:1 di tabel Epoch AI ($15,00 dan $7,50), jadi dipakai dengan keyakinan tinggi.
- **Konteks Claude Opus 5.6/Sonnet 5.6** tidak tertulis di catatan rilisnya; 1M diambil dari dokumentasi Opus 5/5.5 dan Sonnet 5.
- **Grok 4.7** (rilis 2026-09-21, konteks 500K) tidak dibuka ulang; tetap berlabel "petunjuk".
- **Ukuran Mistral Large 4** (±1T, 52B aktif) dari nama repo; API HF tidak memberi total. **GLM-5.4** ukuran tidak dibaca. **Kimi K3.1 Pro** hanya keberadaan repo.
- **SEA-LION v5**: tag MIT ada di repo turunan Qwen/Gemma/Nemotron; kesesuaian dengan lisensi model dasar belum ditelaah. Bahasa yang didukung Sahabat-AI v2 dari berita, bukan model card (fetch model card gagal).
- **MCP 2026-07-28**: hanya keberadaan halaman changelog bertanggal yang dicek; isi perubahan (stateless dan lainnya, menurut pramuka S1) milik M31 untuk diverifikasi.
- **DeepSeek-V4 di arXiv**: ID berawalan 2606 tetapi metadata API mencatat terbit 2026-04-26 (repo HF 2026-04-22). Dua-duanya dicatat apa adanya; pakai "April 2026".
- **Tanggal yang belum dicocokkan ulang oleh verifikator (2026-12-24)**: changelog OpenAI memang memuat entri bertanggal 3 Sep dan 10 Sep 2026 serta Agents API public beta, tetapi isi entri GPT-6 Astra (3 Sep) dan kutipan "managed Codex harness" (10 Sep) tidak terbaca dalam anggaran verifikasi. Release notes Anthropic memuat isi entri Fable 5/Mythos 5, Mythos Preview, task budgets, dan Opus 4.6, tetapi tanggal 9 Jun, 7 Apr, 16 Apr, dan 5 Feb 2026 tidak dicocokkan ulang. Builder: jangan memakai tanda kutip untuk "managed Codex harness" sebelum dicek di changelog.

### 15.2 Sumber yang bertentangan
- Token training Llama 2: makalah Llama 2 "2 trillion tokens"; makalah Llama 3 menyebut 1,8T untuk Llama 2. Kurva memakai 2T dengan catatan.
- Parameter BERT-Large: makalah 340M; checkpoint HF 336.226.108. GPT-1: 117M (makalah GPT-2) vs 119.680.512 (checkpoint). Ajarkan bahwa cara menghitung (embedding, bias, buffer) mengubah angka.
- Tren harga: harga flagship naik sementara harga tier hemat turun; keduanya benar, tergantung seri yang dipilih.
- Seri "OpenAI flagship" di `kurva_skala` adalah **kurasi** (model GPT umum utama per periode). Tier premium tidak dimasukkan; contoh dari halaman harga OpenAI 2026-12-24: gpt-5.2-pro $21/$168, gpt-5.4-pro dan gpt-5.5-pro $30/$180 per 1M token. Bila tier pro ikut dihitung, "harga flagship" 2026 jauh di atas $50. Builder wajib menulis definisi seri di UI. GPT-4.5 preview (Feb 2025) juga tidak ada di seri dan harganya tidak diverifikasi ulang di riset ini.

### 15.3 Koreksi dan catatan untuk spesifikasi M01
1. **Garis keturunan perlu kategori kesembilan "simbolik".** Spesifikasi `lab-rel-waktu-3d` hanya menyebut delapan garis (statistik … efisiensi), padahal ELIZA, Dartmouth, SHRDLU, ALPAC, dan Lighthill tidak cocok di mana pun. Sidecar memakai 9 garis.
2. **Rentang 1948–2026 vs leluhur.** Markov 1913 ditambahkan sebagai satu-satunya "leluhur" (flag `leluhur: true`) karena tujuan lab silsilah ("prediksi token punya leluhur puluhan tahun") butuh titik itu. Jumlah tonggak tetap 109 (dalam 80–110).
3. **Aset baru `korpus260k`** (±129 kB teks yang dibangkitkan model 260K) dibutuhkan kolom n-gram `lab-tiga-generator` tetapi belum ada di `OWNERSHIP.md`/FOUNDATION-SPEC §5. Usul: aset satu pemakai milik builder M01, dibuat dengan resep §4.4. Alternatif teks TinyStories asli memicu kewajiban CDLA-Sharing.
4. **Bahasa lab tiga generator.** Model 260K hanya mengenal bahasa Inggris (TinyStories), sedangkan aturan ELIZA wajib Bahasa Indonesia. Spesifikasi "prompt yang sama" harus dibaca sebagai pasangan prompt ID/EN.
5. **"80–110 tonggak … baris 2025–2026 hasil pencarian"**: dipenuhi dengan 38 tonggak 2024–2026 dari changelog vendor, API HF, dan arXiv; tidak ada baris 2025–2026 dari ingatan.
6. **Silsilah dibatasi 60 sisi** sesuai spesifikasi (draf awal 70 sisi dipangkas; sisi yang dibuang adalah yang paling lemah atau redundan).

### 15.4 Catatan terhadap FACTS dan pramuka
- FACTS §3 (model 260K: dim 64, 5 lapis, 8 head, 4 KV head, konteks 512, vocab 512, MIT) **dikonfirmasi** dari header berkas; tambahan: hidden_dim 172, 260.032 parameter terlatih, berkas 1.056.540 byte.
- FACTS §4 menyebut "Meta beralih dari Llama ke Muse": riset ini hanya mengonfirmasi bahwa repo resmi `meta-llama` berhenti di Llama 4; merek Muse tidak dicek ke sumber primer.
- Pramuka S1 §1.1 (GPT-6.3 Astra): konteks 1.050.000, output 128.000, cutoff 18 Mei 2026, harga $8/$40 dan $16/$60 **dikonfirmasi**; "Maximum input tokens: 922,000" juga tertulis di halaman model (dicek verifikator 2026-12-24).
- Pramuka S1 §1.2: tanggal rilis OpenAI, Anthropic, dan Google yang dipakai di §6.1 **dikonfirmasi** dari changelog; Claude Mythos Preview tepatnya 7 Apr 2026 (pramuka: "April 2026").
- Pramuka S1 §4.1 (Anthropic pacing, OpenAI perplexity, METR): pernyataan inti **dikonfirmasi** langsung dari tulisan aslinya (pramuka sebelumnya hanya membaca ringkasan untuk tulisan OpenAI).

### Log verifikasi (24 December 2026)

Verifikator independen. Sumber dibuka ulang pada 2026-12-24 dengan `tools/fetch-text.mjs`, API arXiv, API Hugging Face, `tools/yt-verify.mjs`, dan skrip Python di `.work/scratch/verifikasi-M01/`. Klaim yang tidak tercantum di tabel ini (misalnya SEA-LION v5, Sahabat-AI v1, perubahan API Sonnet 5, Grok 4.7) tidak diperiksa ulang.

| # | Klaim | Verdict | Sumber | Perubahan |
|---|---|---|---|---|
| 1 | GPT-6.3 Astra rilis 2026-12-11; konteks 1.050.000; output maks 128.000; cutoff 18 Mei 2026 | benar | halaman model + changelog OpenAI | §15.4: max input 922.000 kini terverifikasi |
| 2 | Harga gpt-6.3-astra $8/$40, cached $0,40, Long $16/$60 | benar | halaman harga OpenAI | — |
| 3 | Ambang Long "<272K untuk gpt-5.4/5.5" | kurang tepat: ambang 272.000 token input juga berlaku untuk gpt-6.x | halaman harga OpenAI | §5.2 aturan praktis (2) diperbaiki |
| 4 | gpt-6-luna $0,10/$0,50 (cached $0,01); GPT-6 Sol dan Luna 2026-09-22 | benar | harga + changelog OpenAI | — |
| 5 | GPT-6.2 Astra dan Sol 2026-11-17 (Sol $2/$10); GPT-6.1 Terra 2026-10-26 ($1/$5); GPT-5.6 Sol/Terra/Luna 2026-07-09; gpt-6-astra $10/$50 | benar | harga + changelog OpenAI | — |
| 6 | GPT-6 Astra 2026-09-03; Agents API beta 2026-09-10 dengan kutipan "managed Codex harness" | sebagian: entri bertanggal 3 dan 10 Sep ada, Agents API public beta ada; isi entri tidak terbaca | changelog OpenAI | dicatat di §15.1 |
| 7 | Harga historis gpt-4.1 $2/$8, gpt-5.1 $1,25/$10, gpt-5.2 $1,75/$14, gpt-5.4 $2,50/$15, gpt-5.5 $5/$30, gpt-5.4-nano $0,20/$1,25, gpt-4o $2,50/$10 | benar | halaman harga OpenAI | — |
| 8 | Seri flagship OpenAI turun ke $8 lalu naik ke $50 | benar untuk seri kurasi; tier pro (gpt-5.5-pro $30/$180) tidak dimasukkan | halaman harga OpenAI | label "seri kurasi" di §5.1; catatan di §15.2 |
| 9 | Persistent reasoning beta sampai 24 jam per giliran; effort low…max | benar (low, medium, high, xhigh, max) | changelog + halaman model OpenAI | — |
| 10 | Claude Opus 5.6 dan Sonnet 5.6 2026-12-21, $4/$20 dan $2/$10 | benar | release notes Anthropic | — |
| 11 | Fable 5.2 dan Mythos 5.2 2026-11-09, $8/$40, Mythos hanya organisasi terverifikasi; fast mode $16/$80, "up to 2.5x" | benar | release notes + harga Anthropic | — |
| 12 | Haiku 5.5 2026-10-07, konteks 1M, output 128K | benar | release notes Anthropic | — |
| 13 | Opus 5.5 2026-09-22; Opus 5 2026-07-24 dengan konteks 1M | benar; tambahan: Opus 5.5 sudah $4/$20 (Opus 5 $5/$25) | release notes Anthropic | baris baru di tabel §5.2 |
| 14 | Tokenizer sejak Opus 4.7 menghasilkan ±30% lebih banyak token | benar ("roughly 30% more tokens") | release notes Anthropic (entri Fable 5) | — |
| 15 | Tanggal Fable 5 (9 Jun), Mythos Preview (7 Apr), task budgets (16 Apr), Opus 4.6 (5 Feb 2026) | isi entri terverifikasi; tanggal tidak dicocokkan ulang | release notes Anthropic | dicatat di §15.1 |
| 16 | Gemini Carbon GA 2026-11-10 (1M), Neon GA 2026-11-18, Helium GA 2026-12-18 | benar; Neon dan Helium juga 1M | changelog + daftar model Gemini API | konteks Neon/Helium diisi di §6.2 |
| 17 | Gemini 3.8 Flash $0,75/$3,75 naik ke $1,50/$7,50 mulai 2027-01-01 | benar | halaman harga Gemini API | — |
| 18 | Gemma 4 diluncurkan di Gemini API 2026-04-02 | benar | changelog Gemini API | — |
| 19 | OpenAI "Perplexity and Intelligence" 2026-11-22: GPT-3.5 ≈0,99, GPT-4 ≈0,91, kini <0,8 | benar | openai.com | — |
| 20 | Kutipan OpenAI "emergent latent capabilities" | salah kutip: teks asli "the emergence of transformative capabilities in fields like cybersecurity and mathematics" | openai.com | §2.8 memakai kutipan asli |
| 21 | Anthropic 2026-12-04: RL "large gains in capability … almost no change in loss"; algoritma mendominasi; mayoritas model Claude 2026 < 1e26 FLOPs | benar | anthropic.com (pacing the frontier) | — |
| 22 | METR 2026-11-24: loss OpenAI turun ±4–10× lebih cepat sejak awal 2026; staf masih berdiskusi | benar (dataset held-out bersumber dari codebase OpenAI) | metr.org | — |
| 23 | Epoch AI: ÷40 per tahun untuk performa GPT-4 pada soal sains PhD; MMLU $15,00 → $7,50 → $0,18 | benar; baris $37,50 (GPT-4-0314) tidak terlihat di potongan tabel, tetapi konsisten dengan $30/$60 campuran 3:1 | epoch.ai | — |
| 24 | 15 arXiv ID (2606.19348, 2607.24653, 2602.15763, 2606.13392, 2607.02770, 2601.07372, 2512.24880, 2508.10925, 2507.20534, 2406.17650, 2505.09388, 2503.14499, 2501.12948, 2412.19437, 2304.15004) | benar (judul dan tanggal v1 cocok) | API arXiv | — |
| 25 | Abstrak: DeepSeek-V4-Pro 1,6T/49B, Flash 284B/13B, 1M, >32T token; Kimi K3 2,8T/104B, 16 dari 896 expert, 1M; DeepSeek-V3 671B/37B, 14,8T; Kimi K2 15,5T | benar | abstrak arXiv | — |
| 26 | Repo HF (createdAt, lisensi, total): DeepSeek-V4-Pro, Kimi-K3, Qwen3.8-2.4T-A95B, Qwen4-35B-A3B, gemma-4-31B-it, Llama-4-Maverick, Sahabat-AI v2 70B; config Kimi-K3 1.048.576 | benar | API Hugging Face | — |
| 27 | Repo meta-llama "berhenti di Llama 4" | kurang tepat: repo terbaru Llama Guard 4 (2025-04-23) dan Llama Prompt Guard 2 (2025-04-28), keduanya generasi Llama 4 | API Hugging Face (sort=createdAt) | butir Fakta lintas modul dipertajam |
| 28 | 7 video YouTube (ID, judul, kanal, durasi, tanggal) | benar; semua ok, playable, embeddable | tools/yt-verify.mjs | — |
| 29 | Vektor uji lab-paradigma, lab-silsilah, agregat tonggak, jeda terpanjang, ELIZA 15/15 | benar (dihitung ulang dari sidecar; kode §4.1 dijalankan dengan 33 aturan sidecar) | Python (cek.py, cek2.py) | — |
| 30 | Keluaran §4.1 "Kalau besok libur, aku senang." berlabel [senang/0] | salah: kode dan sidecar memberi [senang/1] (dekomposisi kedua) | Python | label diperbaiki |
| 31 | Vektor uji §7.4 "Parameter 2018–2022 saja: ×5,515/tahun" | salah label: ×5,515 adalah fit 2017–2022 (7 titik); 2018–2022 memberi ×6,482, penggandaan 0,371 | Python | baris diperbaiki |
| 32 | Vektor uji §7.1 x_lensa r1_2025 = 84,812 | pembulatan: 84,8113 → 84,811 | Python | diperbaiki |
| 33 | Hitungan token/parameter, porsi aktif MoE, p^5, konteks ×2,647/tahun (penggandaan 8,5 bulan), GPT-1→GPT-3 ×45,3, 260.032 parameter, 1.056.540 byte, 207 hari | benar | Python | — |

### Fakta lintas modul
- Model 260K (`karpathy/tinyllamas` stories260K): header dim 64, hidden_dim 172, 5 lapis, 8 head, 4 KV head, vocab 512 (classifier berbagi embedding), seq_len 512; berkas 1.056.540 byte = 28 byte header + 264.128 float32, termasuk 4.096 float `freq_cis` warisan; parameter terlatih 260.032 = 32.768 + 5 × 45.440 + 64 — mesin (numpy), 2026-12-24
- Tokenizer tok512: 3 token khusus + 256 token byte + 253 potongan, panjang token maks 7; "Once upon a time" → [1, 403, 407, 261, 378]; greedy model 260K pada prompt itu dimulai "Once upon a time, there was a little girl named Lily." — mesin (inferensi numpy semantik llama2.c run.c), 2026-12-24
- GPT-6.3 Astra (`gpt-6.3-astra`): rilis 2026-12-11; konteks 1.050.000; output maks 128.000; knowledge cutoff 18 Mei 2026; harga $8/$40 per 1M (konteks pendek), $16/$60 (konteks panjang), cached input $0,40; persistent reasoning beta sampai 24 jam per giliran — developers.openai.com (model page, pricing, changelog), 2026-12-24
- Tier OpenAI: GPT-5.6 Sol/Terra/Luna 2026-07-09; GPT-6 Astra 2026-09-03 ($10/$50); Agents API beta 2026-09-10; GPT-6 Sol dan GPT-6 Luna 2026-09-22 (Luna $0,10/$0,50); GPT-6.1 Terra 2026-10-26 ($1/$5); GPT-6.2 Astra dan Sol 2026-11-17 (Sol $2/$10) — changelog dan harga OpenAI, 2026-12-24
- Anthropic: Opus 5.6 dan Sonnet 5.6 2026-12-21 ($4/$20, $2/$10); Fable 5.2 dan Mythos 5.2 2026-11-09 ($8/$40; fast mode Fable $16/$80; Mythos hanya organisasi terverifikasi); Haiku 5.5 2026-10-07 (1M konteks, 128K output); Fable 5 dan Mythos 5 2026-06-09; Mythos Preview 2026-04-07 — release notes Anthropic, 2026-12-24
- Tokenizer Anthropic sejak Opus 4.7: teks yang sama ±30% lebih banyak token; Sonnet 5: temperature/top_p/top_k non-default → error 400, extended thinking manual dihapus — release notes Anthropic, 2026-12-24
- Google: Gemini Carbon (`gemini-4-carbon`) GA 2026-11-10, konteks 1M; Gemini Neon GA 2026-11-18; Gemini Helium GA 2026-12-18; Gemma 4 diluncurkan di Gemini API 2026-04-02; Gemini 3.8 Flash naik dari $0,75/$3,75 ke $1,50/$7,50 mulai 2027-01-01 — changelog, models, pricing Gemini API, 2026-12-24
- OpenAI "Perplexity and Intelligence" (2026-11-22): log-perplexity base model GPT-3.5 ≈0,99, GPT-4 ≈0,91, model terbaru <0,8 pada dataset held-out internal — openai.com, 2026-12-24
- Anthropic (2026-12-04): RL skala besar membawa lonjakan kapabilitas dengan hampir tanpa perubahan pretraining loss; sebagian besar model Claude rilisan 2026 dilatih < 1e26 FLOPs (klaim vendor) — anthropic.com/research/measuring-capabilities-pacing-frontier, 2026-12-24
- METR (2026-11-24): sejak awal 2026 pretraining loss OpenAI turun ±4–10× lebih cepat daripada 2022–2025; tafsirnya masih diperdebatkan staf METR — metr.org, 2026-12-24
- Config HF `max_position_embeddings`: 1.048.576 untuk Kimi-K3, Qwen4-35B-A3B, Mistral-Large-4-1T-A52B, GLM-5.4, MiniMax-M3; 262.144 untuk Qwen3.5-397B-A17B, Qwen3.8-2.4T-A95B, gemma-4-31B-it; 131.072 untuk gpt-oss-120b dan Kimi-K2-Instruct — huggingface.co config.json, 2026-12-24
- Repo HF (createdAt; lisensi; total tersimpan): DeepSeek-V4-Pro 2026-04-22, MIT, 1.598,84B; DeepSeek-V4-Flash 2026-04-22, MIT, 290,94B; DeepSeek-V4.1-Flash-1214 2026-12-12, MIT, 763,21B; Qwen4-35B-A3B 2026-12-03, Apache-2.0, 56,82B; Qwen3.8-2.4T-A95B 2026-08-08, other, 2.446,18B; Kimi-K3 2026-06-13, other; MiniMax-M3 2026-06-02, other, 427,04B; Mistral-Large-4-1T-A52B 2026-09-30, other; gemma-4-31B-it 2026-03-11, Apache-2.0, 31,27B; Llama-4-Maverick 2025-04-01, gated, 401,58B — huggingface.co API, 2026-12-24
- Abstrak resmi: DeepSeek-V4-Pro 1,6T/49B aktif, V4-Flash 284B/13B, konteks 1M, CSA+HCA, mHC, Muon, >32T token; Kimi K3 2,8T/104B aktif, 16 dari 896 expert, konteks 1M; Kimi K2 1T/32B, 15,5T token; DeepSeek-V3 671B/37B, 14,8T token — arXiv 2606.19348, 2607.24653, 2507.20534, 2412.19437, 2026-12-24
- SEA-LION v5 (AI Singapore): repo HF dibuat 2026-11-07 s.d. 2026-11-17, tag lisensi MIT, termasuk Qwen-SEA-LION-v5-397B-A17B-Plus (config identik Qwen3.5-397B-A17B) — huggingface.co API, 2026-12-24
- Sahabat-AI: v1 (Gemma2 9B, Llama3 8B) repo 2024-11-06; Llama-Sahabat-AI-v2-70B-IT repo 2025-05-30 (llama3.1); gemma3-27b-cpt-gotoai-v3-instruct repo 2025-12-03 (gemma) — huggingface.co API, 2026-12-24
- Harga historis OpenAI: gpt-3.5-turbo $0,002 per 1K token (2023-03-01); GPT-4 8K $0,03/$0,06 per 1K, 32K $0,06/$0,12 (2023-03-14); GPT-4 Turbo 128K, 3× lebih murah input dan 2× output vs GPT-4, cutoff April 2023 (2023-11-06); GPT-4o 50% lebih murah dari GPT-4 Turbo (2024-05-13) — blog openai.com, 2026-12-24
- Epoch AI (pihak ketiga): harga untuk mencapai performa GPT-4 pada soal sains tingkat PhD turun 40× per tahun; MMLU ≥86, harga campuran input:output 3:1: GPT-4-0314 $37,50 (2023-03-14) → GPT-4 Turbo $15,00 (2023-11-06) → GPT-4o $7,50 (2024-05-13) → Gemini 2.0 Flash $0,18 (2025-02-05) — epoch.ai/data-insights/llm-inference-price-trends, 2026-12-24
- Claude 100K konteks diumumkan 2023-05-11 (naik dari 9K); Gemini 1.5 diumumkan 2024-02-15, Gemini 1.5 Pro di API 2024-04-09, 2M waitlist 2024-05-14; Claude Sonnet 4 beta 1M 2025-08-12 — anthropic.com, blog.google, changelog Gemini, release notes Anthropic, 2026-12-24
- Makalah Llama 2 menyebut 2T token training, makalah Llama 3 menyebut 1,8T untuk Llama 2; Llama 3 405B dilatih 15,6T token — arXiv 2307.09288, 2407.21783, 2026-12-24
- Transformer (2017): base 65 juta, big 213 juta parameter; big 300.000 langkah, 3,5 hari pada 8 GPU P100 — arXiv 1706.03762 (HTML), 2026-12-24
- Repo resmi `meta-llama` di Hugging Face: model bahasa Llama terbaru adalah Llama 4 (Maverick dibuat 2025-04-01); repo terbaru organisasi itu adalah model pengaman generasi Llama 4 (Llama Guard 4 2025-04-23, Llama Prompt Guard 2 2025-04-28); tidak ada repo baru sesudah April 2025 per 2026-12-24 — huggingface.co API (sort=createdAt), 2026-12-24
