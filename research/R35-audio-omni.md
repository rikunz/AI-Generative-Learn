# R35 — Audio, Speech & Model Omni Real-time
> Riset swarm • Tanggal: 2026-12-24 • Modul: modules/m35-audio-omni/ • Status: final

Konvensi catatan ini:
- **[dicek]** = sumber primer (paper, config resmi, dokumentasi vendor) benar-benar dibuka pada 24 Des 2026.
- **(turunan kami)** = dihitung dari angka bersumber; hitungannya ada di §4.
- **aturan praktis** = heuristik praktisi, bukan fakta bersumber.
- Model tertutup: setiap klaim diberi label **dinyatakan resmi** (dokumentasi vendor) atau **spekulasi**. Arsitektur internal GPT-Realtime, GPT-Live, dan Gemini Live **tidak diungkap** vendor.
- Kursus tetangga AI Voice (riset 19–22 Des 2026) dipakai sebagai petunjuk; angka yang dipakai di sini dibuka ulang ke sumber primernya.

## 0. Ringkasan untuk builder

1. **Fokus modul: bagaimana suara masuk dan keluar dari LLM.** Fisika suara, DSP, ASR, TTS, dan codec rinci ada di kursus AI Voice: codec di M12, speech LLM dan speech-to-speech di M15, voice agent produksi (VAD, turn detection, telepon) di M19. Di halaman ini cukup 1–2 kalimat plus tautan silang.
2. **Aha #1: suara jauh lebih boros token daripada teks.** Paper Moshi menyebut ucapan bahasa Inggris setara ±3–4 token teks per detik. Codec Mimi (dipakai Moshi) menghasilkan 12,5 frame/detik × 8 codebook = **100 token/detik**; EnCodec 24 kHz pada 6 kbps menghasilkan 75 × 8 = **600 token/detik**. Sepuluh menit ucapan: 60.000 atau 360.000 token codec, dibanding ±1.800–2.400 token teks.
3. **Aha #2: mengapa harus RVQ.** SoundStream pada 6 kbps dengan 75 frame/detik memberi 80 bit per frame. Satu vector quantizer biasa butuh codebook 2⁸⁰ ≈ 1,2 × 10²⁴ vektor, mustahil disimpan. RVQ 8 tahap × 1.024 vektor cukup 8.192 vektor (paper SoundStream).
4. **Lapis pertama membawa isi, lapis berikutnya membawa detail.** Pada lab RVQ (data sintetis kursus, k = 4) MSE turun 5,889 → 0,870 setelah tahap 1 (−85%), lalu 0,331 → 0,114 → 0,044. Mimi bahkan *memaksa* lapis pertama menjadi **token semantik** lewat distilasi WavLM; 7 lapis sisanya **token akustik**.
5. **Tiga arsitektur, tanpa pemenang mutlak**: pipeline berantai (ASR → LLM → TTS), LLM dengan masukan audio (encoder + adapter → LLM → teks → TTS), dan speech-to-speech penuh (LLM mengeluarkan token suara). Full-duplex adalah speech-to-speech yang juga mendengar sambil berbicara. Produk 2026 justru hibrida: GPT-Live memisahkan frontend suara full-duplex dari backend agent (delegasi); Qwen3-Omni memisahkan teks Thinker dari Talker supaya RAG, function calling, dan filter keamanan bisa menyela teks sebelum disuarakan.
6. **Thinker–Talker**: Thinker adalah LLM yang bernalar dan menulis teks; Talker adalah decoder autoregresif yang mengubah teks itu (pada Qwen2.5-Omni ditambah hidden state Thinker) menjadi token codec secara streaming. Pada Qwen3-Omni, Talker memprediksi codebook 0, modul MTP memprediksi codebook residual, dan Code2Wav (ConvNet kausal) langsung menyuarakan frame pertama.
7. **234 ms bisa diurai**: 72 (praproses) + 88 (TTFT Thinker) + 57 (TTFT Talker) + 14 (MTP) + 3 (decoder codec) = 234 ms, angka teoretis Tabel 2 Qwen3-Omni untuk audio dengan 1 konkurensi. Pada 4 dan 6 konkurensi angkanya 728 dan 1.172 ms. Lab Thinker & Talker dengan default ini **wajib** menghasilkan tepat 234 ms.
8. **Full-duplex = 17 token per langkah 80 ms (Moshi)**: 1 token teks + 8 token audio Moshi + 8 token audio pengguna. Diam juga berupa token, dan tidak ada batas giliran eksplisit. Latensi teoretis 160 ms (frame 80 ms + acoustic delay 80 ms), 200 ms dalam praktik. Rata-rata jeda antar-giliran manusia 230 ms (Stivers dkk. 2009, dikutip paper Moshi). Pada inner monologue, ±65% token teks percakapan bahasa Inggris adalah PAD.
9. **Latensi rendah bukan hanya soal model yang cepat.** Tabel latensi Pipecat/Daily berjumlah 1.293 ms: transkripsi + endpointing 300 ms, LLM TTFB 650 ms, dan perjalanan audio (mikrofon, Opus, jaringan, jitter buffer, speaker) 203 ms. Target: 230 ms (rata-rata manusia), "500 ms is typical" dan "1,500 ms … important target" (primer Pipecat). Angka "500–800 ms" hanyalah **aturan praktis**.
10. **API real-time per 24 Des 2026 (dinyatakan resmi)**: OpenAI Realtime `gpt-realtime-2.1` ditagih per token (audio pengguna 1 token/100 ms, audio asisten 1 token/50 ms, seluruh percakapan dikirim ulang tiap Response; audio $32/$64 per 1 juta token input/output, cached $0,40). OpenAI `gpt-live-1.2` ditagih per menit ($0,05 aktif, $0,07 dengan video, $0,02 standby, plus backend). Google `gemini-live-1` per token ($3,00/1 juta ≈ $0,005/menit audio masuk; $12,00/1 juta ≈ $0,018/menit keluar), `gemini-live-duplex-1` (v1beta) $0,09/menit plus thinking token, dan `gemini-4-live`.
11. **Hitungan wajib 10 menit** (20 giliran, pengguna 12 s dan asisten 18 s per giliran, `gpt-realtime-2.1`): 93.600 token audio input + 7.200 token audio output → **$3,57 tanpa cache**, **$0,61** bila seluruh prefiks lama kena cache (kasus terbaik). GPT-Live untuk durasi sama: $0,50 + backend. Pesannya: pertumbuhan riwayat yang dikirim ulang lebih menentukan biaya daripada harga per token.
12. **Lab paling bernilai**: `lab-token-audio` (aha #1) dan `lab-rvq` (aha #2) sebagai fondasi; `lab-thinker-talker` (mengurai 234 ms dan memperlihatkan audio tersendat); `lab-duplex-3d` (satu-satunya lab 3D, memakai `V3.lanes`); `lab-latensi-suara` (waterfall Pipecat).
13. **Jebakan terbesar**: (a) "token audio" punya tiga arti: token codec diskret, frame encoder kontinu yang masuk LLM, dan token penagihan vendor; (b) token per detik ≠ langkah model per detik (RQ-Transformer, delay pattern); (c) laju token Gemini bertentangan: dokumentasi audio menulis 32 token/detik, sedangkan harga Live per menit menyiratkan ±25–28 token/detik; (d) nama model berganti tiap bulan, jadi setiap angka industri diberi tanggal; (e) arsitektur model tertutup tidak diungkap.
14. **Miskonsepsi wajib** (§9): "pipeline gabungan saja", "token audio semurah teks", "latensi = model cepat", "semua model omni bisa disela".
15. **Kode**: `code/rvq_dari_nol.py` [dijalankan, ±1 s CPU], `code/hitung_token_audio.py` [dijalankan], `code/realtime_contoh.py` [tidak dijalankan: butuh API berbayar], dengan event dari dokumentasi OpenAI 24 Des 2026.
16. **Sidecar** `research/data/R35-audio-omni.json`: `tabel_omni` (bahan aset `tabel-omni`), preset codec, laju token layanan, harga, tabel latensi, dan vektor uji kelima lab.

## 1. Urutan pengajaran yang direkomendasikan

Total ±135 menit. Alurnya mengikuti perjalanan suara: **masuk (jadi token) → dipadatkan (codec) → disusun menjadi sistem (arsitektur) → keluar (Thinker–Talker) → mendengar sambil bicara (full-duplex) → diukur (latensi) → dibeli (API) → dipetakan (model)**. Semua anchor wajib tetap.

| # | Anchor | Isi | Lab / gambar | Menit |
|---|---|---|---|---|
| 0 | (pembuka) | Pertanyaan pemandu; klip LiveKit 1 menit sebagai kait; peta anatomi LLM dengan segmen tokenizer disorot ("tokenizer suara") | video `BZaWD9QPCME` | 5 |
| 1 | `s-suara-jadi-token` | Gelombang → sampel → frame → token; laju frame; token per detik dibanding teks; tiga arti "token audio" | `lab-token-audio`, G1 | 15 |
| 2 | `s-codec-rvq` | Codec neural (encoder–RVQ–decoder); rumus bitrate; argumen 2⁸⁰; quantizer dropout; token semantik vs akustik (Mimi split RVQ) | `lab-rvq`, G2 | 20 |
| 3 | `s-berantai-vs-langsung` | Tiga arsitektur berdampingan; apa yang hilang di pipeline berantai; trade-off latensi, mutu, kendali; hibrida 2026 | G3; miskonsepsi 1 | 15 |
| 4 | `s-thinker-talker` | Qwen2.5-Omni → Qwen3-Omni → Qwen3.5-Omni; Talker, MTP, Code2Wav; mengurai 234 ms; syarat real-time | `lab-thinker-talker`, G4 | 20 |
| 5 | `s-full-duplex` | Multi-stream Moshi, RQ-Transformer, acoustic delay, inner monologue; interupsi dan backchannel; half-duplex + barge-in vs full-duplex | `lab-duplex-3d`, G5; miskonsepsi 4 | 20 |
| 6 | `s-latensi-percakapan` | Anggaran latensi dua arsitektur; deteksi akhir ucapan, token pertama, audio pertama, jaringan; konkurensi | `lab-latensi-suara`, G6; miskonsepsi 3 | 15 |
| 7 | `s-api-realtime` | Sesi, event, audio masuk/keluar; token vs per menit; hitungan 10 menit; truncation dan caching | kotak "sumber dan tanggal"; miskonsepsi 2 | 15 |
| 8 | `s-peta-omni` | Tabel model suara dan omni terbuka/tertutup dengan lisensi (aset `tabel-omni`) | tabel interaktif (filter terbuka/tertutup) | 7 |
| 9 | (penutup) | Kuis, latihan, video, glosarium | — | 3 |

Dua penyesuaian kecil terhadap outline spesifikasi, keduanya tanpa menghapus anchor:
- Di `s-suara-jadi-token` ditambahkan kotak **"tiga arti token audio"**, karena kebingungan antara token codec, frame encoder, dan token penagihan adalah sumber salah hitung terbesar (§9).
- Di `s-full-duplex` ditambahkan perbandingan **half-duplex + barge-in vs full-duplex**, karena miskonsepsi "semua omni bisa disela" baru bisa dibantah setelah perbedaan ini jelas.

## 2. Penjelasan konsep inti

### 2.1 Dari gelombang ke frame ke token (`s-suara-jadi-token`)

**Intuisi.** Mikrofon mengukur tekanan udara ribuan kali per detik. LLM tidak bisa membaca 24.000 angka per detik satu per satu, jadi sinyal dipotong menjadi **frame** (misalnya 80 ms), lalu tiap frame diringkas menjadi satu atau beberapa bilangan bulat dari kamus terbatas. Bilangan bulat itulah **token audio**. Ini analog dengan tokenizer teks (M06): teks → potongan → ID. Bedanya, laju ucapan manusia tidak bisa diatur, sehingga jumlah token ditentukan oleh **durasi**, bukan oleh isi.

**Definisi formal.** Untuk sinyal dengan laju sampel \(f_s\) (Hz) dan langkah encoder (*hop*, *stride* total) \(H\) sampel:

$$f = \frac{f_s}{H}\ \text{frame/detik},\qquad \text{token/detik (diratakan)} = f \times Q$$

dengan \(Q\) jumlah codebook yang dipakai per frame. Untuk durasi \(D\) detik, frame terakhir yang terpotong tetap dihitung satu frame:

$$N_{\text{token}} = \lceil f\cdot D\rceil \times Q$$

**Penurunan laju frame dari stride (dicek ke config resmi).**
- EnCodec 24 kHz: `upsampling_ratios` [8, 5, 4, 2] → \(H = 8\cdot5\cdot4\cdot2 = 320\) → \(f = 24000/320 = 75\) Hz. SoundStream memakai stride (2, 4, 5, 8), hasil kalinya juga 320, dan menulis eksplisit "S = 75 frames" untuk 24 kHz. [dicek]
- Mimi: `upsampling_ratios` [8, 6, 5, 4] = 960, ditambah satu konvolusi stride 2 → \(H = 1920\) → \(f = 24000/1920 = 12{,}5\) Hz, jadi satu frame = 80 ms. Paper Moshi: "Mimi's encoder projects a 24kHz waveform to a latent representation of 12.5 frames per second". [dicek]
- DAC 44,1 kHz: `hop_length` 512 → \(f = 44100/512 = 86{,}1328\) Hz (turunan kami; AI Voice mencatat `DacModel.config.frame_rate` = 87, angka bulat yang menyesatkan).

**Contoh angka (turunan kami, keluaran nyata §4.1).**

| Codec | \(f\) (Hz) | \(Q\) | Token/detik | 10 menit |
|---|---|---|---|---|
| EnCodec 24 kHz, 6 kbps | 75 | 8 | 600 | 360.000 |
| EnCodec 24 kHz, 24 kbps | 75 | 32 | 2.400 | 1.440.000 |
| Mimi, seperti Moshi | 12,5 | 8 | 100 | 60.000 |
| Mimi, semua codebook | 12,5 | 32 | 400 | 240.000 |
| DAC 44,1 kHz | 86,13 | 9 | 775,2 | 465.120 |

**Pembanding teks.** Paper Moshi: "a sample of English speech can be represented with around 3 to 4 text tokens per second" [dicek]. Dari R06 (token per kata o200k: Inggris 1,234; Indonesia 1,642) dan laju bicara 150 kata/menit (**aturan praktis**), satu detik ucapan ≈ 3,1 token (Inggris) atau ≈ 4,1 token (Indonesia). Jadi Mimi ±25–33 kali lebih boros, EnCodec 6 kbps ±150–200 kali.

**Token per detik ≠ langkah per detik.** Ada tiga cara menyusun \(Q\) token per frame:
1. **Diratakan** (*flatten*): \(Q\) token berurutan per frame, sehingga Transformer besar menjalankan \(f\cdot Q\) langkah/detik. Paper Moshi: Mimi dengan 8 codebook berarti 100 langkah per detik, dan 5 menit audio menjadi 30.000 langkah, "incompatible with streaming inference". [dicek]
2. **RQ-Transformer / Depth Transformer** (Moshi, juga Talker + MTP Qwen3-Omni): Transformer besar berjalan sekali per frame (12,5 langkah/detik); Transformer kecil mengisi \(Q\) token di dalam frame.
3. **Delay pattern** (MusicGen; disebut Moshi sebagai karya Copet dkk. 2023): \(Q\) token diprediksi paralel per langkah dengan pergeseran antar-codebook.

Biaya *komputasi* bergantung pada langkah model besar, sedangkan biaya *konteks* bergantung pada berapa vektor yang disimpan per frame. Biaya *uang* ditentukan oleh token penagihan vendor (§2.7).

**Kotak "tiga arti token audio"** (wajib di halaman):

| Arti | Contoh | Diskret? | Arah |
|---|---|---|---|
| Token codec | Mimi 8 × 12,5 Hz; EnCodec 8 × 75 Hz | ya, ID dari codebook | keluar (dan masuk pada model codec-native seperti Moshi) |
| Frame encoder (soft token) | Whisper 50 Hz; Qwen2-Audio/Qwen2.5-Omni 25 Hz (40 ms); Qwen3-Omni AuT 12,5 Hz | tidak, vektor kontinu | masuk |
| Token penagihan | OpenAI Realtime: pengguna 10/detik, asisten 20/detik; Gemini: "32 tokens per second of audio" | tidak diketahui (satuan akuntansi) | tagihan |

Whisper adalah contoh encoder masukan yang umum: audio diresampel ke 16 kHz, diubah menjadi log-Mel 80 kanal (jendela 25 ms, stride 10 ms → 100 frame/detik), lalu stem konvolusi dengan stride 2 pada lapis kedua → 50 vektor/detik; audio dipotong per 30 detik (paper Whisper) [dicek]. 30 detik = 3.000 frame Mel → 1.500 vektor encoder (turunan kami). Qwen2.5-Omni memakai encoder Qwen2-Audio (inisialisasi Whisper-large-v3) dengan Mel 128 kanal, jendela 25 ms, hop 10 ms, sehingga satu vektor ±40 ms audio [dicek]. Qwen3-Omni mengganti encoder Whisper dengan AuT yang dilatih dari nol pada 20 juta jam audio berlabel, keluaran 12,5 Hz [dicek].

**Miskonsepsi.**
- "Satu klip audio = satu token." Salah. Jumlah token sebanding durasi: 10 detik di encoder 25 Hz = 250 vektor; di Mimi 8 codebook = 1.000 token (turunan kami).
- "Token audio sama dengan token teks." Isi linguistik satu detik ucapan hanya ±3–4 token teks, tetapi detik yang sama butuh 100–600 token codec, karena codec juga membawa suara siapa, nada, napas, dan ruang.

### 2.2 Codec neural dan Residual Vector Quantization (`s-codec-rvq`)

**Intuisi.** Codec neural adalah autoencoder yang dipaksa melewati "pintu sempit" berupa bilangan bulat. Encoder meringkas tiap frame menjadi vektor kontinu \(z\) (Mimi: dimensi 512, diproyeksikan ke 256 sebelum kuantisasi). Quantizer mengganti \(z\) dengan vektor terdekat dari codebook dan menyimpan **indeksnya**. Decoder membangun ulang gelombang dari vektor-vektor itu. RVQ melakukannya bertingkat: tahap 1 menebak kasar, tahap 2 menebak **sisa** kesalahan tahap 1, dan seterusnya, seperti menulis angka 7,384 sebagai 7 + 0,3 + 0,08 + 0,004.

**Definisi formal RVQ** (SoundStream, Algorithm 1; dipakai EnCodec dan Mimi):

$$r_0 = z,\qquad q_i = \arg\min_{j}\,\lVert r_{i-1} - c^{(i)}_j\rVert^2,\qquad r_i = r_{i-1} - c^{(i)}_{q_i},\qquad \hat z_n = \sum_{i=1}^{n} c^{(i)}_{q_i}$$

dengan \(c^{(i)}_j\) vektor ke-\(j\) pada codebook tahap \(i\). Yang dikirim atau dimodelkan LLM hanya indeks \((q_1,\dots,q_n)\).

**Rumus bitrate (penurunan wajib).** Tiap indeks dari codebook berukuran \(K\) butuh \(\log_2 K\) bit. Per frame ada \(Q\) indeks, per detik ada \(f\) frame:

$$\text{bitrate} = f \times Q \times \log_2 K\ \ \text{bit/detik}$$

Contoh (turunan kami, cocok dengan sumber):
- EnCodec/SoundStream 6 kbps: \(75 \times 8 \times \log_2 1024 = 75 \times 8 \times 10 = 6000\) bps.
- Mimi (Moshi): \(12{,}5 \times 8 \times \log_2 2048 = 12{,}5 \times 8 \times 11 = 1100\) bps; paper Moshi: "At 12.5Hz, this represents a bitrate of 1.1kbps" [dicek].
- DAC 44,1 kHz: \(86{,}1328 \times 9 \times 10 = 7751{,}95\) bps ≈ 7,75 kbps.
- `target_bandwidths` EnCodec 24 kHz [1,5; 3; 6; 12; 24] kbps (config resmi) [dicek] ↔ \(Q = \text{bitrate}/(75\cdot 10)\) = 2, 4, 8, 16, 32 codebook. Di transformers 5.27.1, `EncodecModel.encode(..., bandwidth=6.0)` mengembalikan kode berbentuk (chunk, batch, 8, 75) untuk 1 detik audio [dijalankan, bobot acak].

**Argumen 2⁸⁰ (mengapa tidak satu VQ besar).** Paper SoundStream [dicek]: untuk target 6.000 bps dengan 75 frame/detik, tiap frame mendapat \(r = 6000/75 = 80\) bit. Satu VQ biasa butuh \(N = 2^{80}\) vektor, "which is obviously unfeasible". Dengan \(N_q = 8\) tahap, tiap tahap cukup \(N = 2^{80/8} = 1024\) vektor. Total entri yang disimpan: 8 × 1.024 = 8.192, dibanding 2⁸⁰ ≈ 1,2089 × 10²⁴ (turunan kami).

**Harga yang dibayar RVQ.** Pada bit yang sama, RVQ sedikit kalah dari VQ penuh, tetapi codebook-nya jauh lebih kecil. Hasil `rvq_dari_nol.py` pada data lab [dijalankan]:

| Bit per vektor | VQ penuh | RVQ | Entri codebook (VQ vs RVQ) |
|---|---|---|---|
| 4 bit | MSE 0,2601 (16 centroid) | 0,3314 (2 tahap × 4) | 16 vs 8 |
| 6 bit | 0,0471 (64 centroid) | 0,1140 (3 tahap × 4) | 64 vs 12 |
| 80 bit (SoundStream) | mustahil (2⁸⁰ entri) | 8 tahap × 1.024 | 2⁸⁰ vs 8.192 |

**Kurva error per tahap** (data lab, \(k=4\); MSE per vektor) [dijalankan]: tahap 0 = 5,8888 (rekonstruksi nol) → 0,8695 → 0,3314 → 0,1140 → 0,0442 → 0,0199 → 0,0093. Tahap pertama menghapus ±85% error; tiap tahap berikutnya hanya memangkas sisa yang makin kecil. Inilah alasan **token lapis pertama paling bermakna** dan mengapa satu model bisa berjalan pada bitrate berbeda dengan sekadar membuang lapis belakang.

**Quantizer dropout.** Saat training, jumlah tahap diacak per contoh sehingga satu model bekerja pada banyak bitrate: SoundStream 3–18 kbps "with a negligible quality loss" dibanding model khusus per bitrate [dicek]; Mimi memakai teknik yang sama ("we use quantizer dropout") [dicek]. Pada Mimi default `num_quantizers` = 32 (`MimiConfig`, transformers 5.27.1) [dijalankan], tetapi Moshi hanya memakai Q = 8.

**Token semantik vs token akustik.**
- **Token semantik** membawa *apa yang dikatakan* (fonem, kata), stabil terhadap siapa pembicaranya. Sumbernya biasanya model self-supervised atau ASR. Mimi mendistilasi embedding non-kausal WavLM ke **satu** quantizer pertama ("split RVQ"); quantizer ini menghasilkan token semantik [dicek].
- **Token akustik** membawa *bagaimana bunyinya*: timbre, prosodi halus, kanal rekaman. Pada Mimi ada 7 quantizer akustik di jalur RVQ terpisah, dan keduanya dijumlahkan untuk rekonstruksi.
- Konsekuensi untuk LLM: model bisa merencanakan isi pada token semantik lalu "mengisi" akustik, atau (Moshi) menggeser token akustik satu–dua langkah di belakang token semantik (acoustic delay, §2.5).
- Qwen3-Omni: config Code2Wav berisi `num_quantizers` 16, `codebook_size` 2048, dan `semantic_codebook_size` 4096 [dicek, config]. Kami tidak menghitung bitrate-nya, karena hubungan persis codebook semantik 4096 dengan vocabulary Talker 3072 tidak dijelaskan (§15).

**Miskonsepsi.**
- "Bitrate rendah pasti jelek." Mimi 1,1 kbps masih dipakai untuk dialog real-time; decoder yang kuat "mengarang" detail akustik dari konteks.
- "Codebook pertama dan terakhir sama pentingnya." Kurva error menunjukkan sebaliknya. Moshi hanya memakai 8 dari 32 lapis Mimi dan tetap bercakap dengan suara yang jelas.

### 2.3 Tiga arsitektur: berantai, LLM dengan masukan audio, speech-to-speech (`s-berantai-vs-langsung`)

**Intuisi.** Pipeline berantai seperti estafet tiga pelari: ASR menyerahkan **teks** ke LLM, LLM menyerahkan **teks** ke TTS. Yang lolos di serah-terima hanya kata; nada, tawa, ragu, dan tumpang-tindih hilang. Model speech-to-speech seperti satu pelari yang membawa semuanya. Di antaranya ada LLM yang "bertelinga" tetapi masih berbicara lewat TTS.

**Definisi formal.**

$$\text{(A) Berantai:}\quad \hat y = \mathrm{ASR}(x),\ \ r = \mathrm{LLM}(\hat y),\ \ \hat x_{\text{out}} = \mathrm{TTS}(r)$$

$$\text{(B) LLM dengan masukan audio:}\quad Z = \mathrm{Adapter}(\mathrm{Enc}(x)),\ \ r = \mathrm{LLM}([\,E(\text{prompt}); Z\,]),\ \ \hat x_{\text{out}} = \mathrm{TTS}(r)$$

$$\text{(C) Speech-to-speech:}\quad a_{1:T} \sim p_\theta(a_t \mid a_{<t},\ x_{\le t}),\ \ \hat x_{\text{out}} = \mathrm{CodecDec}(a_{1:T})$$

Pada (A) informasi yang sampai ke LLM dibatasi transkrip. Pada (B) LLM melihat vektor kontinu \(Z\) (soft token, bukan ID kosakata), sehingga paralinguistik bisa ikut dipahami, tetapi keluarannya tetap teks. Pada (C) model mengeluarkan token codec \(a_t\) sendiri.

**Tiga masalah pipeline menurut paper Moshi** [dicek]: (1) kompleksitas komponen menimbulkan "a latency of several seconds between interactions"; (2) teks sebagai modalitas perantara membuang informasi non-linguistik "such as emotion or non-speech sounds"; (3) segmentasi per giliran tidak memperhitungkan "overlapping speech, interruptions and interjections".

**Perbandingan (latensi, mutu, kendali).**

| Aspek | (A) Berantai | (B) LLM + masukan audio | (C) Speech-to-speech |
|---|---|---|---|
| Latensi | jumlah tahap; contoh primer Pipecat 1.293 ms | (A) dikurangi ASR | satu model; Qwen3-Omni 234 ms teoretis, Moshi 200 ms praktik |
| Paralinguistik masuk | hilang (kecuali tag) | terbaca | terbaca |
| Suara keluar ekspresif | bergantung TTS, tidak tahu konteks akustik | sama dengan (A) | bisa mengikuti konteks |
| Kendali (teks bisa diperiksa, tool, guardrail) | paling mudah | mudah | lebih sulit; perlu transkrip internal |
| Ganti komponen | bebas pilih ASR/LLM/TTS terbaik | ganti TTS saja | satu paket |
| Contoh | Pipecat, LiveKit Agents, Voxtral 3 (cascade streaming menurut AI Voice R01/R15; belum dibuka ke sumber primer, §15) | Qwen2-Audio, Voxtral; audio input `gpt-6.3-astra` | Moshi, Qwen3-Omni, `gpt-realtime-2.1`, `gpt-live-1.2`, `gemini-live-duplex-1` |

Untuk (B) di model frontier: OpenAI mendokumentasikan audio understanding pada `gpt-6.3-astra`, "about 600 tokens of context per minute", ditagih 20 token input per detik (1.200 per menit, "already includes the 2× audio multiplier"), dengan harga audio $8,00 per 1 juta token [dicek, pricing 24 Des 2026]. Arsitektur encoder-nya tidak diungkap.

**Hibrida 2026 (dinyatakan resmi).**
- **GPT-Live**: "handles a spoken conversation while a backend agent looks up information, uses tools, and completes tasks. It can listen while speaking (full duplex). Sending work to the backend is called delegation." [dicek]
- **Qwen3-Omni**: Talker "no longer consumes the Thinker's high-level text representations"; pemisahan ini "allows external modules (e.g., RAG, function calling, safety filters) to intervene on the Thinker's textual output" [dicek].
- **NVIDIA NemotronLabs VoiceChat 11B**: model full-duplex end-to-end; audio dienkode fast conformer, backbone LLM Nemotron Nano V2 9B memprediksi token teks yang diteruskan ke decoder TTS penghasil kode audio, plus kanal keluaran terpisah untuk tool call [dicek, kartu model].
- **DuplexOmni** (arXiv 2606.09186): "interaction layer" dan "thinking layer" yang "collaborate asynchronously in parallel" [dicek, abstrak].

Polanya sama: **teks tetap menjadi perancah kecerdasan dan kendali**, sedangkan suara dibuat oleh bagian yang lebih kecil dan cepat.

**Miskonsepsi "model suara hanyalah ASR + LLM + TTS yang digabung."** Itu hanya benar untuk (A). Pada (C) satu jaringan memodelkan token suara secara langsung; Moshi bahkan memodelkan suara pengguna dan suaranya sendiri dalam satu deret bersama. Bukti mudah: model (C) bisa tertawa, berbisik, atau menjawab sambil disela, sesuatu yang mustahil bila antar-komponen hanya meneruskan teks.

### 2.4 Thinker–Talker dan streaming keluaran suara (`s-thinker-talker`)

**Intuisi.** Biarkan "otak" menulis jawaban dalam teks, karena kemampuan bernalar LLM dilatih pada teks. "Mulut" mengikuti beberapa token di belakangnya dan mengubahnya menjadi suara, potongan demi potongan, tanpa menunggu jawaban selesai. Dua syaratnya: teks harus selalu sedikit di depan audio, dan mulut harus memproduksi audio lebih cepat daripada waktu putarnya.

**Qwen2.5-Omni (arXiv 2503.20215)** [dicek]:
- "Thinker functions as a large language model tasked with text generation, while Talker is a dual-track autoregressive model that directly utilizes the hidden representations from the Thinker to produce audio tokens."
- Mengapa Talker butuh **dua** masukan: hidden state Thinker membawa nada dan sikap sebelum kalimat selesai, tetapi hidden state mengekspresikan kemiripan semantik, bukan fonetik: "even phonetically distinct words may have very similar high-level representations, necessitating the input of sampled discrete tokens."
- Codec keluarannya `qwen-tts-tokenizer`; generasi suara "does not require word-level and timestamp-level alignment with the text".
- Decoding streaming: DiT flow matching dengan sliding window block attention; "We limit the DiT's receptive field to 4 blocks, including a lookback of 2 blocks and a lookahead of 1 block", lalu BigVGAN termodifikasi.
- Posisi: TMRoPE, satu ID temporal = 40 ms; video dengan audio disusun per 2 detik (visual dulu, lalu audio).

Formal Talker Qwen2.5-Omni (notasi kami):

$$a_t \sim p_{\text{Talker}}\big(a_t \mid a_{<t},\ h^{\text{Thinker}}_{\le \tau(t)},\ e(w_{\le \tau(t)})\big)$$

dengan \(\tau(t)\) token teks terakhir yang sudah tersedia saat frame audio ke-\(t\) dibuat.

**Qwen3-Omni (arXiv 2509.17765)** [dicek]:
- Thinker dan Talker sama-sama MoE: Thinker 30B-A3B, Talker 3B-A0.3B (Tabel 1).
- Talker dikondisikan pada "historical textual tokens, multimodal representations, and the current turn's streamed text", **bukan** pada representasi teks tingkat tinggi Thinker. Karena terpisah, Thinker dan Talker bisa memakai system prompt berbeda (gaya jawaban vs gaya suara).
- Skema multi-codebook: "the backbone ingests the aggregated codebook features of the current frame and uses a linear head to predict the zeroth codebook, after which a multi-token prediction (MTP) module generates all residual codebooks."
- Code2Wav berupa "lightweight causal ConvNet", menggantikan DiT blok, sehingga streaming bisa dimulai "from the first codec frame"; laju kode masukan dan keluaran 12,5 Hz.
- Config: 16 kelompok kode (`num_code_groups` 16), jadi Talker membuat codebook 0 dan MTP 15 codebook residual per frame (turunan kami dari config).

**Mengurai 234 ms (Tabel 2 paper, teoretis, vLLM, 1 konkurensi, audio)** [dicek]:

| Komponen | 1 konkurensi | 4 | 6 |
|---|---|---|---|
| Praproses paket ekor (audio) | 72 ms | 94 | 100 |
| TTFT Thinker | 88 ms | 468 | 673 |
| TTFT Talker | 57 ms | 145 | 376 |
| MTP per token | 14 ms | 16 | 18 |
| Decoder codec per kode | 3 ms | 5 | 5 |
| **Total audio pertama** | **234 ms** | **728** | **1.172** |
| Laju Thinker / Talker | 75 / 140 token/s | 63 / 125 | 53 / 110 |
| RTF generasi | 0,47 | 0,56 | 0,66 |

Untuk video angkanya 547 / 1.517 / 2.284 ms.

**Penurunan TTFA model Thinker–Talker** (rumus lab; turunan kami, dicocokkan ke Tabel 2). Misalkan Talker menunggu \(n_\ell\) token teks sebelum mulai, decoder memproses potongan berisi \(C\) frame dengan lookahead \(L\) potongan, dan waktu produksi satu frame berikutnya \(t_f = 1000/r_{\text{Talker}} + t_{\text{MTP}}\) ms:

$$\mathrm{TTFA} = t_{\text{pre}} + \mathrm{TTFT}_{\text{Th}} + \frac{(n_\ell-1)\cdot 1000}{r_{\text{Th}}} + \mathrm{TTFT}_{\text{Ta}} + t_{\text{MTP}} + \big(C(1+L)-1\big)\,t_f + t_{\text{dec}}$$

Default Qwen3-Omni (\(n_\ell = 1, C = 1, L = 0\)): \(72 + 88 + 0 + 57 + 14 + 0 + 3 = 234\) ms. Bila potongan 4 frame: \(+3 \times 21{,}143 = 297{,}43\) ms; potongan 4 frame dengan lookahead 1 potongan (gaya DiT Qwen2.5-Omni): \(+7 \times 21{,}143 = 382{,}0\) ms [dijalankan, §7.5].

**Dua syarat streaming (penurunan).**
1. *Real-time di sisi Talker*: satu frame mewakili 80 ms audio, jadi \(t_f \le 80\) ms. Default: \(1000/140 + 14 = 21{,}14\) ms, aman. Bila Talker turun ke 15 token/s, \(t_f = 80{,}67\) ms > 80 ms dan audio tersendat 39 ms dalam 60 frame [dijalankan].
2. *Teks di depan audio*: laju Thinker \(r_{\text{Th}}\) harus melebihi laju teks yang diucapkan \(s\) (±3–4 token/s). Default 75 ≫ 3,5. Bila Thinker hanya 2 token/s (misalnya sedang bernalar panjang atau server penuh), TTFA tetap 234 ms tetapi total jeda tersendat 3,39 detik untuk 4,8 detik ucapan [dijalankan]. Audio pertama cepat **tidak menjamin** percakapan lancar.

**Qwen3.5-Omni (arXiv 2604.15804, v2 21 Apr 2026)** [dicek, abstrak]: "scales to hundreds of billions of parameters", konteks 256k, data ">100 million hours of audio-visual content", "Hybrid Attention Mixture-of-Experts (MoE) framework for both Thinker and Talker", serta **ARIA** yang "dynamically aligns text and speech units" untuk mengatasi ketidakstabilan streaming akibat "encoding efficiency discrepancies between text and speech tokenizers". Itu tepat masalah syarat 2: laju token teks dan token suara tidak sebanding. Bobot resminya tidak ditemukan di Hugging Face (§15).

**Miskonsepsi.**
- "Talker hanya TTS biasa." Pada Qwen2.5-Omni ia membaca hidden state Thinker; pada Qwen3-Omni ia membaca fitur multimodal (misalnya untuk mempertahankan timbre dalam terjemahan suara).
- "Audio pertama cepat berarti seluruh jawaban lancar." Lihat syarat 2.

### 2.5 Full-duplex: mendengar dan berbicara sekaligus (`s-full-duplex`)

**Intuisi.** Half-duplex seperti walkie-talkie: satu pihak bicara, yang lain menunggu, dan sebuah aturan (VAD) memutuskan kapan giliran berpindah. Full-duplex seperti telepon: dua jalur selalu terbuka. Model mendengar aliran suara pengguna **dan** aliran suaranya sendiri pada setiap langkah waktu. Diam juga keluaran. Menyela, memberi tanda mendengar ("mhm"), dan bicara tumpang-tindih menjadi perilaku yang dipelajari dari data, bukan aturan tangan.

**Moshi (arXiv 2410.00037)** [dicek]:
- "the first full-duplex — it always listens and always generates sound, either speech or silence — real-time conversational LLM".
- "there is no explicit boundaries for the change of turns between the user and Moshi: Moshi can speak and listen at all time, and do both at once if needed."
- Tiap langkah 80 ms memuat **17 sub-token**: 1 token teks (inner monologue), 8 token audio Moshi (1 semantik + 7 akustik), 8 token audio pengguna. Itu 17 × 12,5 = **212,5 token/detik** (turunan kami).

**RQ-Transformer (formal).** Untuk langkah \(s\) dengan \(K = 17\) sub-token \(V_{s,1},\dots,V_{s,K}\):

$$p(V_s \mid V_{<s}) = \prod_{k=1}^{K} p\big(V_{s,k} \mid V_{<s},\ V_{s,<k}\big),\qquad z_s = \mathrm{Temporal}(V_{<s}),\qquad V_{s,k} \sim \mathrm{Depth}(z_s, V_{s,<k})$$

Temporal Transformer (32 lapis, dimensi 4.096, diinisialisasi dari LLM teks Helium 7B) berjalan sekali per 80 ms; Depth Transformer (6 lapis, dimensi 1.024, 16 head) mengisi sub-token satu per satu dengan bobot berbeda per indeks codebook [dicek, tabel hyperparameter paper].

**Acoustic delay.** Token akustik digeser \(\tau\) langkah di belakang token semantik: \(V_{s,1} = A_{s,1}\), \(V_{s,q} = A_{s-\tau,q}\) untuk \(q > 1\). Paper: "introducing a delay of 1 or 2 steps between the semantic and acoustic features greatly improves the quality of the generation"; Moshi di-pretrain dengan acoustic delay 2 lalu di-fine-tune dengan delay 1, "for a theoretical latency of 160ms" (§5.3 paper), dan diagram aliran Moshi memakai \(\tau = 1\) [dicek; diperjelas saat verifikasi 24 Des 2026].

**Latensi teoretis (penurunan):**

$$T_{\text{teori}} = \underbrace{80\ \text{ms}}_{\text{satu frame Mimi}} + \underbrace{\tau \cdot 80\ \text{ms}}_{\text{acoustic delay}} = 160\ \text{ms}\quad(\tau = 1)$$

Paper: "theoretical latency of 160ms, 200ms in practice", lebih rendah dari "the 230 ms average in natural conversations measured over 10 languages (Stivers et al., 2009)" [dicek].

**Inner monologue.** Teks diselaraskan ke waktu: token kata diletakkan pada frame awal kata (timestamp dibagi 80 ms), diikuti PAD sampai kata berikutnya, dengan EPAD tepat sebelum kata baru. "In English conversational speech, we observe that padding tokens represent about 65% of the tokens"; bobot loss PAD diturunkan 50% [dicek]. Menggeser delay teks–audio 2 detik mengubah arsitektur yang sama menjadi TTS streaming (teks di depan) atau ASR streaming (audio di depan) [dicek].

**Interupsi dan backchannel.** Karena suara pengguna adalah masukan di setiap langkah, model bisa berhenti bicara di tengah kata saat disela, atau menyelipkan "mhm" tanpa mengambil giliran. Kemampuan ini dilatih: pre-training 7 juta jam audio, post-training multi-stream dari diarisasi, lalu fine-tuning pada Fisher (2.000 jam percakapan telepon antar-peserta acak, tiap pembicara di kanal terpisah) "to gain its fully duplex capabilities" [dicek].

**Half-duplex dengan barge-in ≠ full-duplex.** OpenAI Realtime memakai VAD di server (`server_vad`, default) atau `semantic_vad`; contoh konfigurasi di dokumentasi: `threshold` 0,5, `prefix_padding_ms` 300, `silence_duration_ms` 500, `create_response` true, `interrupt_response` true [dicek]. Interupsi di sini adalah **aturan**: VAD mendeteksi pengguna bicara, lalu respons dibatalkan. Pada full-duplex, keputusan berhenti atau lanjut keluar dari model itu sendiri, setiap 80 ms.

**Full-duplex komersial dan terbuka per Desember 2026.**
- OpenAI GPT-Live (dinyatakan resmi): "can listen while speaking (full duplex)"; `gpt-live-1.2` menambah video langsung; "speech eagerness" (`session.speech_eagerness`: `"low"`, `"medium"` (default), atau `"high"`; changelog 18 Des 2026) mengatur kapan asisten mulai menjawab saat pengguna jeda [dicek].
- Google `gemini-live-duplex-1` (dinyatakan resmi): "listens, sees, thinks, and speaks on a single continuous timeline so users can backchannel, barge in smoothly … without turn boundaries"; dioptimalkan untuk bahasa Inggris; lewat WebSocket perlu mengirim PCM hening tiap 100–500 ms agar inferensi tidak macet [dicek].
- Terbuka: Moshi (CC-BY-4.0), MiniCPM-o 4.5 ("see, listen, and speak simultaneously", 9B, < 12 GB RAM di perangkat tepi; kerangka Omni-Flow) [dicek, abstrak], NVIDIA NemotronLabs VoiceChat 11B (openmdw-1.1) [dicek, kartu model].
- Arsitektur GPT-Live dan Gemini Live Duplex **tidak diungkap**; menyebut keduanya "seperti Moshi" adalah **spekulasi**.

**Miskonsepsi "semua model omni bisa disela".** Salah, dengan tiga tingkat:
1. Model omni turn-based (mis. pemakaian `generate` offline Qwen2.5-Omni/Qwen3-Omni di transformers) memproses satu giliran utuh; tidak ada jalur masukan saat ia berbicara.
2. Sistem half-duplex dengan barge-in bisa *dihentikan* oleh VAD, tetapi tidak *mendengar isi* selaan sampai giliran berikutnya.
3. Hanya model full-duplex yang mendengar dan bicara sekaligus; itu pun dengan batas (Duplex 1: dioptimalkan untuk bahasa Inggris; Moshi: data mayoritas bahasa Inggris).

### 2.6 Anggaran latensi percakapan (`s-latensi-percakapan`)

**Intuisi.** Pengguna merasakan satu angka: jarak antara akhir ucapannya dan suara pertama jawaban (*time-to-first-audio*, TTFA, atau *voice-to-voice latency*). Angka itu jumlah beberapa tahap; tahap terlama sering **bukan** model.

**Definisi formal (diukur dari akhir ucapan pengguna):**

$$T_{\text{berantai}} = T_{\uparrow} + T_{\text{EOT+ASR}} + T^{\text{TTFT}}_{\text{LLM}} + T_{\text{agregasi}} + T^{\text{TTFB}}_{\text{TTS}} + T_{\downarrow}$$

$$T_{\text{langsung}} = T_{\uparrow} + T_{\text{EOT}} + T^{\text{audio pertama}}_{\text{model}} + T_{\downarrow}$$

\(T_\uparrow, T_\downarrow\): perjalanan audio naik dan turun (mikrofon, encoding Opus, jaringan, jitter buffer, speaker). \(T_{\text{EOT}}\): menunggu kepastian bahwa pengguna selesai bicara (endpointing). \(T_{\text{agregasi}}\): menunggu cukup token untuk potongan TTS pertama \(= 1000 \cdot n_{\text{token}}/r_{\text{LLM}}\) ms.

**Angka primer: tabel Pipecat/Daily** (dibuka 24 Des 2026) [dicek]:

| Tahap | ms |
|---|---|
| macOS mic input | 40 |
| opus encoding | 21 |
| network stacks and transit | 10 |
| packet handling | 2 |
| jitter buffer | 40 |
| opus decoding | 1 |
| transcription and endpointing | 300 |
| llm ttfb | 650 |
| sentence aggregation | 20 |
| tts ttfb | 120 |
| opus encoding | 21 |
| packet handling | 2 |
| network stacks and transit | 10 |
| jitter buffer | 40 |
| opus decoding | 1 |
| macOS speaker output | 15 |
| **Total** | **1.293** |

Dikelompokkan untuk lab (turunan kami): audio naik 114, transkripsi + endpointing 300, LLM TTFB 650, agregasi 20, TTS TTFB 120, audio turun 89. Teks primer menyebut "the total is about 1,200 ms" padahal jumlah tabelnya 1.293; pakai jumlah tabel. Primer yang sama: "A response time of 500ms is typical", "1,500 ms voice-to-voice latency is an important target", dan agent Pipecat "as low as 500 ms" bila semua model di satu klaster GPU [dicek].

**Contoh dua arsitektur (aturan praktis, dirakit dari angka bersumber):**
- Berantai (tabel Pipecat): **1.293 ms**. LLM TTFB 650 → 300 ms: 943 ms. Endpointing lebih hati-hati 800 ms: 1.793 ms.
- Langsung dengan VAD server (contoh `silence_duration_ms` 500 di dokumentasi OpenAI) + model 234 ms (Qwen3-Omni teoretis) + perjalanan audio Pipecat 114 + 89: **937 ms**. VAD 200 ms: 637 ms.
- Full-duplex tanpa endpointing terpisah, model 200 ms (Moshi praktik): **403 ms**.
- Langsung, model pada 4 konkurensi (728 ms): 1.431 ms. Server yang ramai bisa menghapus keunggulan arsitektur.

**Empat sumber latensi menurut Qwen2.5-Omni** [dicek]: (1) pemrosesan masukan multimodal; (2) waktu dari teks pertama sampai token suara pertama; (3) mengubah potongan suara pertama menjadi audio; (4) latensi bawaan arsitektur (ukuran model, FLOPs).

**Miskonsepsi "latensi rendah hanya soal model yang cepat".** Pada tabel Pipecat, endpointing + transkripsi (300 ms) dan perjalanan audio (203 ms) menyumbang 39% dari 1.293 ms. Mempercepat LLM dua kali lipat hanya memangkas ±325 ms; mengubah ambang hening VAD dari 500 ke 800 ms menambah 300 ms. Endpointing juga punya trade-off: makin pendek ambangnya, makin sering model menyerobot saat pengguna hanya berhenti sejenak (AI Voice M19 mengukur ini; tautkan, jangan salin angkanya).

### 2.7 API real-time: sesi, event, dan apa yang dibayar (`s-api-realtime`)

**Intuisi.** API real-time bukan HTTP request–response biasa. Klien membuka **sesi** dua arah yang tahan lama (WebRTC, WebSocket, atau SIP untuk telepon), mengalirkan potongan audio, dan menerima **event**: deteksi bicara, potongan audio jawaban, transkrip, laporan pemakaian.

**OpenAI Realtime API (`v1/realtime`)**, dinyatakan resmi per 24 Des 2026 [dicek]:
- Sesi: `session.update` dengan `session.type` "realtime", `model` (mis. "gpt-realtime-2.1"), `audio.input.format` `{"type": "audio/pcm", "rate": 24000}`, `audio.input.turn_detection` (`server_vad` default atau `semantic_vad`), `audio.output.voice`. Durasi maksimum sesi 60 menit.
- Audio masuk: `input_audio_buffer.append` (potongan audio base64, maksimal 15 MB per potongan), `input_audio_buffer.commit`; server membalas `input_audio_buffer.speech_started`, `speech_stopped`, `committed`.
- Audio keluar: `response.output_audio.delta`, `response.output_audio.done`, `response.output_audio_transcript.delta`; `response.done` berisi `usage`.
- Teks dan kendali: `conversation.item.create`, `response.create`, `conversation.item.delete`.
- WebSocket: `wss://api.openai.com/v1/realtime?model=gpt-realtime-2.1` dengan header `Authorization: Bearer …`. Antarmuka beta dihapus 12 Mei 2026.
- Model `gpt-realtime-2.1`: masukan teks, audio, gambar; keluaran teks, audio; konteks 128.000; keluaran maksimum 32.000; reasoning effort bisa diatur.

**Apa yang dibayar (penurunan wajib).** Dokumentasi [dicek]: "Audio tokens in user messages are 1 token per 100 ms of audio, while audio tokens in assistant messages are 1 token per 50ms of audio", dan "The entire conversation is sent to the model for each Response". Untuk giliran ke-\(n\) dengan audio pengguna \(u_i\) detik, audio asisten \(a_i\) detik, teks asisten \(w_i\) token, instruksi \(S\) token:

$$I^{\text{audio}}_n = \sum_{i<n}(10u_i + 20a_i) + 10u_n,\qquad I^{\text{teks}}_n = S + \sum_{i<n} w_i,\qquad O_n = 20a_n + w_n$$

$$\text{Biaya} = \sum_{n}\Big[(I_n - C_n)\,p_{\text{in}} + C_n\,p_{\text{cached}} + O_n\,p_{\text{out}}\Big]$$

dengan \(C_n\) token prefiks yang kena cache (best-effort, tidak dijamin). Contoh resmi: giliran 2 berisi 110 token teks + 65 token audio = 175 token input.

**Hitungan 10 menit** (asumsi kami: 20 giliran, pengguna 12 s dan asisten 18 s per giliran, instruksi 500 token teks, teks asisten 63 token per giliran ≈ 3,5 token/s; harga `gpt-realtime-2.1` per 1 juta token pada 24 Des 2026: audio $32 input / $64 output, teks $4 / $24, cached $0,40) [dijalankan, §4.1]:

| | Tanpa cache | Cache ideal |
|---|---|---|
| Audio input (tak ter-cache) | 93.600 token | 2.400 |
| Teks input (tak ter-cache) | 21.970 | 500 |
| Input ter-cache | 0 | 112.670 |
| Audio / teks output | 7.200 / 1.260 | 7.200 / 1.260 |
| **Biaya** | **$3,5741** | **$0,6149** |

Penurunan untuk audio input: \(\sum_{n=1}^{20}[480(n-1) + 120] = 480 \cdot 190 + 2400 = 93.600\). Riwayat yang dikirim ulang tumbuh linear per giliran, sehingga totalnya kuadratik. Untuk `gpt-realtime-2.1-mini` (audio $10 / $20) tanpa cache: $1,0962.

**Pembanding per menit (dinyatakan resmi, 24 Des 2026)** [dicek]:
- `gpt-live-1.2`: $0,05/menit aktif, $0,07 dengan video, $0,02 standby, ditagih per detik; inisialisasi WebRTC menagih 15 detik yang lalu dikreditkan; backend dibayar terpisah. 10 menit aktif = $0,50 + backend.
- `gemini-live-duplex-1` (v1beta): $0,09/menit audio, $0,105 audio + video, $0,02 standby; thinking text $1,50 input / $7,50 output per 1 juta token. Contoh resmi: "A 10-minute audio-only call costs $0.90 for session time plus the thinking tokens it uses."
- `gemini-live-1` dan `gemini-4-live`: audio input $3,00/1 juta token "or $0.005/min", audio output $12,00/1 juta "or $0.018/min"; `gemini-live-1` hanya caching implisit (diskon 95%).

**Teks vs suara untuk isi yang sama.** Sepuluh menit ucapan ≈ 2.100 token teks (3,5 token/s) dibanding 9.600 token audio penagihan OpenAI (2.400 pengguna + 7.200 asisten), dan harga per token audio input 8× teks input ($32 vs $4). Itu dasar miskonsepsi "token audio semurah teks".

### 2.8 Peta model suara dan omni pada tanggal riset (`s-peta-omni`)

**Model omni** = satu model yang menerima beberapa modalitas (teks, gambar, audio, video) dan bisa mengeluarkan lebih dari teks, minimal teks + suara. Tabel lengkap ada di sidecar `tabel_omni` (§5.4 untuk ringkasan). Pola yang harus ditonjolkan builder:
1. **Terbuka**: Thinker–Talker (Qwen2.5-Omni, Qwen3-Omni Apache-2.0), full-duplex (Moshi CC-BY-4.0, MiniCPM-o 4.5 Apache-2.0, VoiceChat 11B openmdw-1.1), audio masuk pada model kecil (Gemma 4 E4B, Apache-2.0).
2. **Tertutup**: OpenAI (Realtime token-based, Live per menit), Google (Live 1 turn-based, Live Duplex 1 full-duplex v1beta, 4 Live). Lisensi = syarat layanan API; arsitektur tidak diungkap.
3. **Tidak semua yang disebut "Omni" berbobot terbuka**: Qwen3.5-Omni hanya laporan teknis; repo resmi tidak ditemukan di Hugging Face per 24 Des 2026.
4. **Lisensi berbeda-beda**: CC-BY-4.0 (atribusi), Apache-2.0, MIT, lisensi khusus vendor (NVIDIA Open Model License, openmdw-1.1, Fish Audio Community License). Jangan menulis "open source" untuk semuanya; tulis "bobot tersedia" plus nama lisensi.

## 3. Detail arsitektur & layer

Modul ini tidak membangun arsitektur sendiri; yang dibedah adalah codec dan model nyata yang dirujuk lab. Semua angka dibaca dari paper atau `config.json` resmi; jumlah parameter total dari metadata safetensors API Hugging Face (dibuka 24 Des 2026).

### 3.1 Mimi, codec Moshi (paper §3.3 + config `kyutai/mimi`, CC-BY-4.0)

| Bagian | Operasi | Hyperparameter | Shape / laju (1 s audio 24 kHz) | Parameter |
|---|---|---|---|---|
| Masukan | gelombang mono | `sampling_rate` 24000 | (1, 1, 24000) | — |
| Encoder SEANet | 4 blok konvolusi kausal | stride (4, 5, 6, 8) = ×960 | 25 Hz, dimensi 512 | — |
| Transformer encoder | kausal, RoPE, GELU, LayerScale 0,01 | 8 lapis, 8 head, d 512, MLP 2048; konteks 250 frame sebelum downsampling terakhir (paper: "limited to 10s") | 25 Hz | — |
| Downsample | konvolusi stride 2 | ×2 → total hop 1920 | 12,5 Hz (80 ms per frame) | — |
| Split RVQ | proyeksi 512 → 256; 1 VQ semantik (distilasi WavLM) + RVQ akustik | `codebook_size` 2048; Moshi Q = 8; default `num_quantizers` 32 | kode (1, 8, 13) int64 [dijalankan, bobot acak] | buffer codebook 32 × 2048 × 256 = 16.777.216 (turunan kami) |
| Decoder | cermin encoder (Transformer + konvolusi transpos) | — | 125 frame → 240.000 sampel (10 s) [dijalankan] | — |
| **Total** | | | 1,1 kbps pada Q = 8 | 96.151.393 (safetensors); model acak transformers 79.308.609 parameter terlatih, selisihnya ≈ buffer codebook (turunan kami) |

Catatan builder: frame terakhir yang terpotong dibulatkan ke atas (1 s → 13 frame); decode mengembalikan kelipatan 1.920 sampel, jadi potong ke panjang asli (sejalan dengan temuan AI Voice).

### 3.2 EnCodec 24 kHz (config `facebook/encodec_24khz`)

| Bagian | Hyperparameter | Laju / shape |
|---|---|---|
| Encoder/decoder SEANet kausal + 2 lapis LSTM | `upsampling_ratios` [8, 5, 4, 2] = 320; `num_filters` 32; `hidden_size` 128 | 75 Hz, dimensi 128 |
| RVQ | `codebook_size` 1024 (10 bit), `codebook_dim` 128 | 2/4/8/16/32 codebook untuk 1,5/3/6/12/24 kbps |
| Kode 1 s pada 6 kbps | `EncodecModel.encode(x, bandwidth=6.0)` | (chunk 1, batch 1, 8, 75) [dijalankan, bobot acak] |

### 3.3 Moshi (paper tabel hyperparameter + safetensors `kyutai/moshiko-pytorch-bf16`)

| Komponen | Operasi | Hyperparameter | Laju | Parameter |
|---|---|---|---|---|
| Masukan per langkah | jumlah embedding 17 sub-deret | 1 teks + 8 audio Moshi + 8 audio pengguna | 12,5 langkah/s = 212,5 token/s | — |
| Temporal Transformer | diinisialisasi Helium 7B (dilatih 2,1T token) | 32 lapis, d 4096, MLP 11264, 32 head, konteks 3000 langkah ("e.g. 4 min") | 1 kali per 80 ms | 6.576.930.816 (AI Voice, header safetensors) |
| Text head | linear dari \(z_s\) | — | 1 token teks per langkah | — |
| Depth Transformer | autoregresif antar-codebook dalam satu langkah, bobot per indeks | 6 lapis, d 1024, MLP 4096, 16 head | sub-langkah per codebook | 77.070.336 per set (AI Voice) |
| Acoustic delay | token akustik digeser \(\tau\) langkah | \(\tau\) = 1 pada diagram Moshi | +80 ms | — |
| **Total checkpoint** | | | | **7.687.729.152** [dicek, API HF] |

Saat inferensi, 8 token audio pengguna tidak diprediksi melainkan diisi dari mikrofon; Depth hanya membangkitkan token audio Moshi.

### 3.4 Qwen3-Omni-30B-A3B (Tabel 1 paper + config `Qwen/Qwen3-Omni-30B-A3B-Instruct`)

| Modul | Arsitektur | Parameter (paper) | Streaming | Detail config |
|---|---|---|---|---|
| Audio encoder | AuT (attention encoder-decoder, dilatih 20 juta jam) | 650M | ya | keluaran 12,5 Hz; `output_dim` 2048 |
| Vision encoder | SigLIP2-So400M | 540M | — | — |
| Thinker | MoE Transformer | 30B-A3B | ya | `vocab_size` 152064 |
| Talker | MoE Transformer | 3B-A0.3B | ya | `vocab_size` 3072; `num_code_groups` 16; `accept_hidden_layer` 24 (arti belum pasti, §15) |
| MTP | dense Transformer, langkah tetap | 80M | ya | `vocab_size` 2048; 15 codebook residual per frame (turunan kami) |
| Code2Wav | ConvNet kausal | 200M | ya | `num_quantizers` 16, `codebook_size` 2048, `semantic_codebook_size` 4096; upsample [8, 5, 4, 3] × [2, 2] = 1920 → 12,5 Hz @24 kHz; `sliding_window` 72 |
| **Total checkpoint** | | | | **35.259.818.545** [dicek, API HF] |

Paper: TTFA teoretis 234 ms (audio) / 547 ms (video). Config juga memuat `position_id_per_seconds` 13, padahal paper menulis 12,5 Hz; AI Voice mengukur processor menghasilkan 13 token per potongan 1 detik penuh. Builder memakai 12,5 Hz untuk konsep dan menyebut angka 13 sebagai detail implementasi.

### 3.5 Qwen2.5-Omni-7B (paper 2503.20215; checkpoint `Qwen/Qwen2.5-Omni-7B`)

| Modul | Operasi | Detail |
|---|---|---|
| Audio encoder | dari Qwen2-Audio (inisialisasi Whisper-large-v3); attention blok 2 s untuk prefill streaming | Mel 128 kanal, jendela 25 ms, hop 10 ms, ±40 ms per vektor |
| Vision encoder | ViT ±675M; MLP menggabung token 2×2; patch 14 | — |
| Thinker | LLM diinisialisasi Qwen2.5 | TMRoPE: 1 ID temporal = 40 ms; video+audio disusun per 2 s |
| Talker | AR dual-track: hidden state Thinker + token teks tersampel | codec `qwen-tts-tokenizer` |
| Token2Wav | DiT flow matching, sliding window blok (lookback 2, lookahead 1) + BigVGAN termodifikasi | streaming per potongan |
| **Total checkpoint** | | **10.732.225.440** [dicek, API HF] |

### 3.6 Struktur data setara: urutan event satu giliran di OpenAI Realtime

| # | Arah | Event | Isi penting |
|---|---|---|---|
| 1 | klien → server | `session.update` | `type` "realtime", `model`, format audio PCM 24 kHz, `turn_detection`, `voice` |
| 2 | server → klien | `session.updated` | konfigurasi yang berlaku |
| 3 | klien → server | `input_audio_buffer.append` (berulang) | potongan audio base64 |
| 4 | server → klien | `input_audio_buffer.speech_started` / `speech_stopped` | hasil VAD server |
| 5 | server → klien | `input_audio_buffer.committed` | giliran pengguna ditutup (atau klien kirim `commit` bila VAD mati) |
| 6 | server → klien | `response.output_audio.delta` (berulang), `response.output_audio_transcript.delta` | audio jawaban dan transkripnya |
| 7 | server → klien | `response.done` | `usage`: input/output, rincian teks/audio, cache |
| 8 | klien → server (opsional) | `conversation.item.delete`, `response.create` | merapikan riwayat, minta respons manual |

## 4. Kode terverifikasi & referensi fungsi

Spesifikasi tidak mewajibkan kartu fungsi (`meta.fns` kosong). Satu kartu `kind: 'api'` disarankan untuk OpenAI Realtime (§4.5), disusun dari dokumentasi resmi 24 Des 2026. Lingkungan: Python 3.12, numpy 2.5.5, torch 2.16.0+cpu, transformers 5.27.1 (venv kursus).

### 4.1 `code/hitung_token_audio.py` — laju token, bitrate, biaya [dijalankan]

```python
"""hitung_token_audio.py — laju token, bitrate, dan biaya token audio (M35)."""
from __future__ import annotations
import math

# nama: (sampling_rate_hz, hop_samples, n_codebook_dipakai, ukuran_codebook, sumber)
CODEC = {
    "SoundStream 6 kbps": (24000, 320, 8, 1024, "arXiv 2107.03312: M=320, S=75, Nq=8, N=1024"),
    "EnCodec 24 kHz 6 kbps": (24000, 320, 8, 1024, "config facebook/encodec_24khz"),
    "EnCodec 24 kHz 24 kbps": (24000, 320, 32, 1024, "target_bandwidths [1.5,3,6,12,24]"),
    "Mimi (Moshi, Q=8)": (24000, 1920, 8, 2048, "arXiv 2410.00037: Q=8, N=2048, 12.5 Hz"),
    "Mimi (Q=32)": (24000, 1920, 32, 2048, "MimiConfig default num_quantizers=32"),
    "DAC 44.1 kHz": (44100, 512, 9, 1024, "config descript/dac_44khz"),
}

def laju_frame(fs, hop): return fs / hop
def token_per_detik(f, q): return f * q                       # semua codebook diratakan
def bitrate_bps(f, q, k): return f * q * math.log2(k)
def token_durasi(f, q, durasi_s): return math.ceil(f * durasi_s - 1e-9) * q   # frame terpotong dibulatkan ke atas

def token_teks_ucapan(durasi_s, kata_per_menit=150.0, token_per_kata=1.23):
    """150 kata/menit = aturan praktis; 1,23 token/kata = o200k pada teks Inggris (R06)."""
    return durasi_s * kata_per_menit / 60.0 * token_per_kata

def biaya_realtime_openai(n_giliran, user_s, asisten_s, instruksi_teks, teks_asisten_per_giliran, harga, cache):
    """User 1 token/100 ms, asisten 1 token/50 ms; seluruh percakapan dikirim ulang tiap Response.
    cache=True: semua prefiks lama dianggap cache hit (kasus terbaik; dokumen: best-effort)."""
    u_tok, a_tok = round(user_s * 10), round(asisten_s * 20)
    tot = dict(in_audio=0, in_teks=0, in_audio_cached=0, in_teks_cached=0, out_audio=0, out_teks=0)
    riwayat_audio, riwayat_teks = 0, instruksi_teks
    for n in range(1, n_giliran + 1):
        if cache and n > 1:
            tot["in_audio_cached"] += riwayat_audio; tot["in_teks_cached"] += riwayat_teks
            tot["in_audio"] += u_tok
        else:
            tot["in_audio"] += riwayat_audio + u_tok; tot["in_teks"] += riwayat_teks
        tot["out_audio"] += a_tok; tot["out_teks"] += teks_asisten_per_giliran
        riwayat_audio += u_tok + a_tok; riwayat_teks += teks_asisten_per_giliran
    tot["usd"] = round((tot["in_audio"] * harga["audio_in"] + tot["in_teks"] * harga["teks_in"]
                  + (tot["in_audio_cached"] + tot["in_teks_cached"]) * harga["cached"]
                  + tot["out_audio"] * harga["audio_out"] + tot["out_teks"] * harga["teks_out"]) / 1e6, 4)
    return tot

if __name__ == "__main__":
    for nama, (fs, hop, q, k, src) in CODEC.items():
        f = laju_frame(fs, hop)
        print(f"{nama:24s} f={f:9.4f} Hz  token/s={token_per_detik(f, q):8.2f}  "
              f"bitrate={bitrate_bps(f, q, k):9.2f} bps  10 menit={token_durasi(f, q, 600):7d} token")
    harga = dict(audio_in=32.0, audio_out=64.0, teks_in=4.0, teks_out=24.0, cached=0.40)  # gpt-realtime-2.1, 24 Des 2026
    for cache in (False, True):
        print("cache" if cache else "tanpa cache", biaya_realtime_openai(20, 12.0, 18.0, 500, 63, harga, cache))
```

Keluaran nyata (24 Des 2026):

```text
SoundStream 6 kbps       f=  75.0000 Hz  token/s=  600.00  bitrate=  6000.00 bps  10 menit= 360000 token
EnCodec 24 kHz 6 kbps    f=  75.0000 Hz  token/s=  600.00  bitrate=  6000.00 bps  10 menit= 360000 token
EnCodec 24 kHz 24 kbps   f=  75.0000 Hz  token/s= 2400.00  bitrate= 24000.00 bps  10 menit=1440000 token
Mimi (Moshi, Q=8)        f=  12.5000 Hz  token/s=  100.00  bitrate=  1100.00 bps  10 menit=  60000 token
Mimi (Q=32)              f=  12.5000 Hz  token/s=  400.00  bitrate=  4400.00 bps  10 menit= 240000 token
DAC 44.1 kHz             f=  86.1328 Hz  token/s=  775.20  bitrate=  7751.95 bps  10 menit= 465120 token
SoundStream tanpa RVQ: satu VQ 80 bit/frame butuh 2**80 = 1.2089e+24 entri; RVQ 8x1024 = 8192
durasi  600 s: Inggris 150 kpm x 1,23 =  1845.00 token; Indonesia 150 kpm x 1,642 (o200k) =  2463.00 token; Moshi 3-4 tok/s = 1800-2400
tanpa cache {'in_audio': 93600, 'in_teks': 21970, 'in_audio_cached': 0, 'in_teks_cached': 0, 'out_audio': 7200, 'out_teks': 1260, 'usd': 3.5741}
cache {'in_audio': 2400, 'in_teks': 500, 'in_audio_cached': 91200, 'in_teks_cached': 21470, 'out_audio': 7200, 'out_teks': 1260, 'usd': 0.6149}
gpt-realtime-2.1-mini tanpa cache 1.0962
GPT-Live-1.2 audio 10 menit aktif: $ 0.5 + backend
Gemini Live Duplex 1, 10 menit audio: $ 0.9 + thinking token
Gemini Live 1 per menit audio (user 4 menit x 0,005 + model 6 menit x 0,018): $ 0.128
Laju token tersirat Gemini Live: input 27.78 tok/s; output 25.0 tok/s; dok. audio: 32 tok/s
```

Jebakan: (1) `sum()` Python untuk float memakai penjumlahan terkompensasi; vektor uji yang harus identik dengan JavaScript memakai loop naif (pelajaran AI Voice). (2) Harga bertanggal; simpan di satu konstanta dengan tanggal. (3) Model "cache ideal" adalah batas bawah, bukan janji vendor. (4) Listing di atas diringkas: tujuh baris keluaran (SoundStream tanpa RVQ, durasi 600 s, dan lima baris setelah dua baris biaya) berasal dari `print` tambahan yang tidak ditampilkan; rumusnya ada di §2.2, §2.7, dan §5.5. Pembulatan `usd` ke 4 desimal ditambahkan ke listing saat verifikasi 24 Des 2026 supaya cocok dengan keluaran (tanpa pembulatan: 3,57412 dan 0,614908). (5) Default `token_per_kata=1.23` adalah pembulatan; §2.1 dan `lab-token-audio` memakai 1,234 (R06 §5.1), yang memberi 1.851 token untuk 10 menit, bukan 1.845. Builder memakai 1,234 di kode dan lab.

### 4.2 `code/rvq_dari_nol.py` — RVQ dengan k-means dari nol [dijalankan, 1,2 s CPU]

```python
"""rvq_dari_nol.py — Residual Vector Quantization dari nol dengan k-means (M35).
Algoritma persis lab-rvq: data dari Rng kursus; init centroid = titik indeks floor(j*N/k);
T = 20 iterasi tetap; seri jarak -> indeks terkecil; klaster kosong -> centroid lama."""
from __future__ import annotations
import sys, math
import numpy as np
sys.path.insert(0, "project/llm_mini")          # jalankan dari root kursus
from rng import Rng                               # replika IMG.rng (mulberry32 + Box-Muller)

def buat_data(seed=35, n=300, sigma=0.7, pusat=((-2.0, -1.0), (2.0, -1.0), (0.0, 2.0))):
    r = Rng(seed); X = np.zeros((n, 2))
    for i in range(n):
        cx, cy = pusat[i % len(pusat)]
        X[i, 0] = cx + sigma * r.normal()       # dua panggilan normal() berurutan: x lalu y
        X[i, 1] = cy + sigma * r.normal()
    return X

def kmeans(X, k, iters=20):
    n = len(X)
    C = np.array([X[(j * n) // k] for j in range(k)], dtype=np.float64)
    idx = np.zeros(n, dtype=int)
    for _ in range(iters):
        for i in range(n):                      # penugasan: jarak kuadrat terkecil, seri -> indeks kecil
            best, bd = 0, math.inf
            for j in range(k):
                d = (X[i, 0] - C[j, 0]) ** 2 + (X[i, 1] - C[j, 1]) ** 2
                if d < bd: best, bd = j, d
            idx[i] = best
        for j in range(k):                      # update: rata-rata anggota, dijumlah urut indeks
            sx = sy = 0.0; c = 0
            for i in range(n):
                if idx[i] == j: sx += X[i, 0]; sy += X[i, 1]; c += 1
            if c > 0: C[j, 0] = sx / c; C[j, 1] = sy / c
    return C, idx

def mse(R):
    s = 0.0
    for i in range(len(R)): s += R[i, 0] ** 2 + R[i, 1] ** 2
    return s / len(R)

def rvq(X, k, tahap, iters=20):
    R = X.copy(); hasil = []
    for s in range(1, tahap + 1):
        C, idx = kmeans(R, k, iters)            # codebook tahap s dilatih pada RESIDUAL
        R = R - C[idx]                          # sisa kesalahan diteruskan ke tahap berikutnya
        hasil.append(dict(tahap=s, bit=s * math.log2(k), mse=mse(R), codebook=C.copy(), idx=idx.copy()))
    return hasil

if __name__ == "__main__":
    X8 = np.array([[0, 0], [1, 0], [0, 1], [1, 1], [4, 4], [5, 4], [4, 5], [5, 5]], dtype=float)
    print("MSE tahap 0:", mse(X8))
    for h in rvq(X8, 2, 3):
        print(h["tahap"], h["codebook"].round(6).tolist(), h["idx"].tolist(), round(h["mse"], 6))
    X = buat_data()
    for k in (2, 4, 8, 16):
        print(f"k={k:2d}: " + "  ".join(f"s{h['tahap']}={h['mse']:.6f}" for h in rvq(X, k, 6)))
```

Keluaran nyata:

```text
== Data kecil 8 titik, k=2, 3 tahap ==
MSE tahap 0 (rekonstruksi nol): 21.0
tahap 1: codebook=[[0.5, 0.5], [4.5, 4.5]] idx=[0, 0, 0, 0, 1, 1, 1, 1] mse=0.500000
tahap 2: codebook=[[0.166667, 0.166667], [-0.5, -0.5]] idx=[1, 0, 0, 0, 1, 0, 0, 0] mse=0.333333
tahap 3: codebook=[[0.0, 0.0], [0.0, 0.0]] idx=[1, 0, 0, 0, 1, 0, 0, 0] mse=0.333333
== Data lab: 5 titik pertama == [[-4.189847007, -1.075019379], [2.415453827, -1.38293767], [-0.204405257, 2.933741144], [-2.030962319, -1.970721674], [2.091733845, -0.631596483]]
MSE tahap 0: 5.888756 | varians total di sekitar rata-rata: 5.887406
k= 2: s1=3.242364  s2=1.230130  s3=0.701605  s4=0.372415  s5=0.224819  s6=0.120290
k= 4: s1=0.869517  s2=0.331405  s3=0.113997  s4=0.044188  s5=0.019936  s6=0.009280
k= 8: s1=0.515855  s2=0.104090  s3=0.021114  s4=0.005189  s5=0.001082  s6=0.000236
k=16: s1=0.260114  s2=0.021802  s3=0.002228  s4=0.000298  s5=0.000034  s6=0.000003
k=4 tahap 1 codebook: [[-2.715322, -0.995255], [-0.019117, 2.020731], [-1.418436, -1.130006], [2.100985, -0.959564]]
k=4 tahap 2 codebook: [[-0.650733, -0.498497], [-0.408555, 0.759261], [0.424878, 0.339786], [0.376629, -0.625574]]
k=4 idx 5 titik pertama per tahap: [[0, 3, 1, 2, 3], [0, 3, 1, 0, 2], [0, 2, 2, 3, 0]]
VQ penuh  16 centroid (4 bit): mse=0.260114  vs RVQ 2x4: mse=0.331405  | entri codebook 16 vs 8
VQ penuh  64 centroid (6 bit): mse=0.047086  vs RVQ 3x4: mse=0.113997  | entri codebook 64 vs 12
```

Catatan verifikasi (24 Des 2026): listing di atas diringkas. Judul `==`, format `tahap n: codebook=…`, serta baris lima titik, varians, codebook dan indeks k = 4, dan VQ penuh berasal dari `print` tambahan pada skrip riset. Lima titik pertama data lab dan kurva MSE k = 4 dihitung ulang dengan `project/llm_mini/rng.py` dan identik sampai 6 desimal.

Dua pelajaran dari data kecil: (1) tahap 1 langsung menangkap dua kelompok (MSE 21 → 0,5); (2) tahap 3 **macet**, karena dua centroid awal jatuh pada titik residual yang sama (0, 0), sehingga satu entri codebook tidak pernah terpakai. Ini versi mini masalah *kode mati* (*dead code*) pada codec sungguhan; codec produksi memakai inisialisasi k-means dan penggantian kode yang jarang dipakai (detail di AI Voice M12). Builder menampilkannya sebagai kasus tepi lab.

### 4.3 `lab_vectors.py` — inti simulator latensi dan Thinker–Talker [dijalankan]

```python
def thinker_talker(t_pre=72, ttft_th=88, r_think=75.0, n_lead=1, ttft_ta=57, r_talk=140.0, t_mtp=14,
                   C=1, L=0, t_dec=3, s_text=3.5, n_frame=60, frame_ms=80.0):
    t_frame = 1000.0 / r_talk + t_mtp                                  # waktu membuat 1 frame berikutnya
    t_text = lambda m: t_pre + ttft_th + (m - 1) * 1000.0 / r_think    # token teks ke-m tersedia
    need = lambda k: max(1, math.ceil(k * frame_ms / 1000.0 * s_text - 1e-9)) + (n_lead - 1)
    ready = [0.0] * (n_frame + 1)
    ready[1] = t_text(need(1)) + ttft_ta + t_mtp
    for k in range(2, n_frame + 1):
        ready[k] = max(ready[k - 1], t_text(need(k))) + t_frame
    play, stall, prev_end = [], 0.0, None
    for i in range(1, math.ceil(n_frame / C) + 1):
        dec = ready[min(n_frame, (i + L) * C)] + t_dec                  # potongan i butuh lookahead L potongan
        start = dec if prev_end is None else max(dec, prev_end)
        if prev_end is not None: stall += max(0.0, dec - prev_end)
        dur = (min(n_frame, i * C) - (i - 1) * C) * frame_ms
        play.append((i, start, start + dur)); prev_end = start + dur
    return dict(ttfa=play[0][1], t_frame=t_frame, stall=stall, selesai=prev_end, rt_ok=t_frame <= frame_ms)
```

Keluaran nyata (vektor uji lengkap di §7.4–§7.5):

```text
== Pipecat waterfall == total 1293.0
berantai default 1293.0 | LLM TTFB 300: 943.0 | endpointing 800: 1793.0
agregasi 8 token @60 tok/s = 133.3333 ms
langsung (VAD 500 + Qwen3-Omni 234): 937.0 | VAD 200: 637.0 | full-duplex Moshi praktik (eot 0, model 200): 403.0 | Qwen3-Omni 4 konkurensi (728): 1431.0
default Qwen3-Omni 1 konkurensi  TTFA=234.0000 ms  t_frame=21.1429  stall=0.0000  selesai=5034.0000  rt_ok=True
4 konkurensi                     TTFA=728.0000 ms  t_frame=24.0000  stall=0.0000  selesai=5528.0000  rt_ok=True
6 konkurensi                     TTFA=1172.0000 ms  t_frame=27.0909  stall=0.0000  selesai=5972.0000  rt_ok=True
chunk 4 frame                    TTFA=297.4286 ms  t_frame=21.1429  stall=0.0000  selesai=5097.4286  rt_ok=True
chunk 4 + lookahead 1            TTFA=382.0000 ms  t_frame=21.1429  stall=0.0000  selesai=5182.0000  rt_ok=True
n_lead 5 token teks              TTFA=287.3333 ms  t_frame=21.1429  stall=0.0000  selesai=5087.3333  rt_ok=True
Thinker lambat 2 tok/s           TTFA=234.0000 ms  t_frame=21.1429  stall=3390.1429  selesai=8424.1429  rt_ok=True
Talker lambat 15 tok/s           TTFA=234.0000 ms  t_frame=80.6667  stall=39.3333  selesai=5073.3333  rt_ok=False
```

### 4.4 Introspeksi codec di transformers 5.27.1 [dijalankan, bobot acak, tanpa unduhan]

```python
import torch
from transformers import MimiConfig, MimiModel, EncodecConfig, EncodecModel
torch.set_num_threads(4)
m = MimiModel(MimiConfig()).eval()                       # bobot acak: hanya untuk shape
with torch.no_grad():
    out = m.encode(torch.randn(1, 1, 24000) * 0.1, num_quantizers=8)
print(out.audio_codes.shape)                              # torch.Size([1, 8, 13])
e = EncodecModel(EncodecConfig()).eval()
with torch.no_grad():
    o = e.encode(torch.randn(1, 1, 24000) * 0.1, bandwidth=6.0)
print(o.audio_codes.shape)                                # torch.Size([1, 1, 8, 75])
```

Hasil nyata: `MimiConfig()` default `num_quantizers` 32, `codebook_size` 2048, `frame_rate` 12.5, `frame_size` 1920; `EncodecConfig()` `frame_rate` 75, `num_quantizers` 32, `hop_length` 320. Mimi 1 s → (1, 8, 13); 2 s → (1, 8, 25); 10 s → (1, 8, 125), decode → (1, 1, 240000). Seluruh skrip 5,1 s.

Signature (diintrospeksi):
- `MimiModel.encode(self, input_values: torch.Tensor, padding_mask: torch.Tensor | None = None, num_quantizers: float | None = None, encoder_cache=None, padding_cache=None, use_streaming: bool | None = None, **kwargs) -> MimiEncoderOutput`. Anotasi `num_quantizers` di kode sumber tertulis `float | None`; isi dengan bilangan bulat.
- `MimiModel.decode(self, audio_codes: torch.Tensor, padding_mask=None, decoder_cache=None, **kwargs) -> MimiDecoderOutput`.
- `EncodecModel.encode(self, input_values, padding_mask=None, bandwidth: float | None = None, return_dict=None)`. Tanpa `bandwidth`, EnCodec hanya memakai 2 codebook (1,5 kbps), temuan AI Voice yang konsisten dengan config.

### 4.5 `code/realtime_contoh.py` — klien WebSocket OpenAI Realtime [tidak dijalankan: butuh API berbayar dan kunci API]

```python
"""realtime_contoh.py — satu giliran suara lewat OpenAI Realtime API (WebSocket).
TIDAK DIJALANKAN saat riset (butuh kunci API berbayar). Event dan field disalin dari
dokumentasi resmi developers.openai.com (dibuka 24 Des 2026): realtime-conversations,
realtime-vad, voice-websockets, voice-latency-cost. Butuh: pip install websockets (>=14, API asyncio)."""
import asyncio, base64, json, os, wave
from websockets.asyncio.client import connect

MODEL = "gpt-realtime-2.1"                       # cek nama model pada hari dipakai
URL = f"wss://api.openai.com/v1/realtime?model={MODEL}"

def baca_pcm16(path):
    """WAV mono 16-bit 24 kHz -> bytes PCM mentah (format 'audio/pcm', rate 24000)."""
    with wave.open(path, "rb") as w:
        assert w.getframerate() == 24000 and w.getsampwidth() == 2 and w.getnchannels() == 1
        return w.readframes(w.getnframes())

async def satu_giliran(path_wav, path_out="jawaban.pcm"):
    headers = {"Authorization": f"Bearer {os.environ['OPENAI_API_KEY']}"}
    async with connect(URL, additional_headers=headers, max_size=None) as ws:
        await ws.send(json.dumps({"type": "session.update", "session": {
            "type": "realtime", "model": MODEL, "instructions": "Jawab singkat dalam Bahasa Indonesia.",
            "audio": {"input": {"format": {"type": "audio/pcm", "rate": 24000},
                                "turn_detection": None},          # VAD dimatikan: kita commit manual
                      "output": {"format": {"type": "audio/pcm", "rate": 24000}, "voice": "marin"}}}}))
        pcm = baca_pcm16(path_wav)
        for i in range(0, len(pcm), 48000):                         # potongan 1 s (24000 sampel x 2 byte)
            await ws.send(json.dumps({"type": "input_audio_buffer.append",
                                      "audio": base64.b64encode(pcm[i:i + 48000]).decode()}))
        await ws.send(json.dumps({"type": "input_audio_buffer.commit"}))
        await ws.send(json.dumps({"type": "response.create"}))
        with open(path_out, "wb") as f:
            async for pesan in ws:
                ev = json.loads(pesan)
                if ev["type"] == "response.output_audio.delta":
                    f.write(base64.b64decode(ev["delta"]))
                elif ev["type"] == "response.output_audio_transcript.delta":
                    print(ev["delta"], end="", flush=True)
                elif ev["type"] == "response.done":
                    print("\nusage:", json.dumps(ev["response"].get("usage"), indent=1))
                    break
                elif ev["type"] == "error":
                    raise RuntimeError(ev)

if __name__ == "__main__":
    asyncio.run(satu_giliran("pertanyaan_24khz.wav"))
```

Catatan verifikasi: nama event, struktur `session.audio.input/output`, format `{"type": "audio/pcm", "rate": 24000}`, URL, dan header disalin dari dokumentasi. Referensi server events [dicek]: `response.output_audio.delta` membawa field `delta: string` ("Base64-encoded audio data delta"), dan `response.done` membawa objek Response lengkap dengan `usage` (input/output, rincian teks/audio/gambar, `cached_tokens`). `turn_detection: None` untuk mematikan VAD mengikuti kalimat dokumentasi ("VAD … is optional and can be turned off"; pola `null` dari halaman transkripsi) dan **belum diuji** pada sesi percakapan. `connect(uri, *, additional_headers=None, …)` sesuai dokumentasi websockets stable (17.x).

**Kartu `kind: 'api'` — OpenAI Realtime API (dibuka 24 Des 2026)**

| Bagian | Isi |
|---|---|
| Endpoint | `v1/realtime`; WebSocket `wss://api.openai.com/v1/realtime?model=<model>`; juga WebRTC dan SIP |
| Model contoh | `gpt-realtime-2.1` (teks/audio/gambar → teks/audio; konteks 128.000; keluaran maks 32.000), `gpt-realtime-2.1-mini` |
| Event klien utama | `session.update`, `input_audio_buffer.append` / `commit` / `clear`, `conversation.item.create` / `delete`, `response.create` |
| Event server utama | `session.created` / `updated`, `input_audio_buffer.speech_started` / `speech_stopped` / `committed`, `response.output_audio.delta` / `done`, `response.output_audio_transcript.delta` / `done`, `response.done` |
| Turn detection | `server_vad` (default; `threshold`, `prefix_padding_ms`, `silence_duration_ms`, `create_response`, `interrupt_response`) atau `semantic_vad` |
| Penagihan | token: audio pengguna 1/100 ms, asisten 1/50 ms; seluruh percakapan dikirim ulang per Response; cache otomatis best-effort; transkripsi masukan ditagih terpisah |
| Batas | sesi maks 60 menit; potongan `append` maks 15 MB; truncation otomatis bila konteks penuh (`retention_ratio`, `token_limits.post_instructions`) |
| Jebakan | antarmuka beta dihapus 12 Mei 2026; `voice` tidak bisa diganti setelah model menjawab dengan audio; nama model berganti |
| Dokumentasi | https://developers.openai.com/api/docs/guides/realtime-conversations.md |

## 5. Angka penting & praktik industri

### 5.1 Laju token audio (masuk, keluar, penagihan)

| Sistem | Laju | Jenis token | Sumber (dibuka 24 Des 2026) |
|---|---|---|---|
| Teks ucapan bahasa Inggris | ±3–4 token/s | teks | paper Moshi |
| Whisper encoder | 50 vektor/s (Mel 100 frame/s, stride 2) | kontinu, masuk | paper Whisper (turunan laju: kami) |
| Qwen2.5-Omni encoder | ±25 vektor/s (±40 ms per vektor) | kontinu, masuk | paper Qwen2.5-Omni |
| Qwen3-Omni AuT | 12,5 vektor/s | kontinu, masuk | paper Qwen3-Omni |
| Mimi (Moshi) | 12,5 frame/s × 8 = 100 token/s | codec diskret | paper Moshi |
| Moshi total (dua arah + teks) | 12,5 langkah/s × 17 = 212,5 token/s | codec + teks | turunan kami dari paper |
| Qwen3-Omni keluaran | 12,5 frame/s × 16 = 200 token/s bila diratakan; 12,5 langkah Talker/s | codec diskret | paper + config (turunan kami) |
| EnCodec 24 kHz | 75 frame/s × 2–32 = 150–2.400 token/s | codec diskret | config |
| OpenAI Realtime | pengguna 10 token/s, asisten 20 token/s | penagihan | dok. Realtime API costs |
| OpenAI audio understanding (`gpt-6.3-astra`) | ±600 token konteks/menit; ditagih 20 token/s | penagihan | pricing OpenAI |
| Gemini (pemahaman audio) | 32 token/s (1 menit = 1.920 token); maks 9,5 jam per prompt | penagihan | dok. audio Gemini |
| Gemini Live (`gemini-live-1`, `gemini-4-live`) | tersirat ±27,8 token/s masuk, 25 token/s keluar | penagihan | turunan kami dari $/1 juta vs $/menit |

### 5.2 Codec: laju dan bitrate (turunan kami dari sumber §3)

| Codec | \(f_s\) | Hop | \(f\) | \(Q\) × \(K\) | Bitrate |
|---|---|---|---|---|---|
| SoundStream | 24 kHz | 320 | 75 Hz | 8 × 1.024 | 6 kbps (rentang model 3–18 kbps) |
| EnCodec 24 kHz | 24 kHz | 320 | 75 Hz | 2–32 × 1.024 | 1,5 / 3 / 6 / 12 / 24 kbps |
| Mimi | 24 kHz | 1.920 | 12,5 Hz | 8 × 2.048 (maks 32) | 1,1 kbps (maks 4,4 kbps) |
| DAC 44,1 kHz | 44,1 kHz | 512 | 86,13 Hz | 9 × 1.024 | 7,75 kbps |
| Qwen3-Omni codec | 24 kHz | 1.920 | 12,5 Hz | 16 (codebook 2.048; semantik 4.096) | tidak dihitung (§15) |

### 5.3 Latensi bersumber (kondisi selalu disebut)

| Sistem | Angka | Kondisi | Status |
|---|---|---|---|
| Jeda antar-giliran manusia | rata-rata 230 ms | 10 bahasa, Stivers dkk. 2009 (via paper Moshi) | sumber primer kedua tangan |
| Respons manusia | "500ms is typical" | primer Pipecat/Daily | dinyatakan sumber |
| Moshi | 160 ms teoretis, 200 ms praktik | paper | klaim penulis |
| Qwen3-Omni | 234 ms audio / 547 ms video | teoretis, vLLM, 1 konkurensi, cold start | klaim penulis |
| Qwen3-Omni, 4 / 6 konkurensi | 728 / 1.172 ms (audio) | sama | klaim penulis |
| Pipeline berantai tipikal | 1.293 ms (tabel) | Pipecat: mic macOS → cloud → speaker | contoh vendor framework |
| Agent Pipecat tercepat | "as low as 500 ms" | semua model satu klaster GPU | klaim vendor |
| Target praktis | 1.500 ms voice-to-voice | primer Pipecat | rekomendasi vendor |
| NVIDIA VoiceChat 11B | "~450 ms response" | label sampel di kartu model | klaim vendor, kondisi tidak disebut |
| Rentang "500–800 ms" | — | tidak ditemukan di sumber primer | **aturan praktis** |

### 5.4 Ringkasan peta model (lengkap di sidecar `tabel_omni`)

| Model | Organisasi | Tanggal (sumber) | Desain | Lisensi / akses |
|---|---|---|---|---|
| Moshi (`kyutai/moshiko-pytorch-bf16`) | Kyutai | arXiv v1 17 Sep 2024; repo 11 Sep 2024 | full-duplex, multi-stream, codec Mimi | CC-BY-4.0, bobot ada |
| Qwen2.5-Omni-7B | Alibaba Qwen | arXiv 26 Mar 2025 | Thinker–Talker | kartu: "apache-2.0" (tag HF "other"), bobot ada |
| Qwen3-Omni-30B-A3B | Alibaba Qwen | arXiv Sep 2025; repo 20 Sep 2025 | Thinker–Talker MoE, MTP, Code2Wav | kartu: "apache-2.0" (tag HF "other"), bobot ada |
| Qwen3.5-Omni | Alibaba Qwen | arXiv 17 Apr 2026 (v2 21 Apr) | Thinker–Talker Hybrid Attention MoE, ARIA | bobot resmi tidak ditemukan di HF |
| MiniCPM-o 4.5 | OpenBMB | repo 3 Feb 2026; arXiv 30 Apr 2026 | full-duplex omni (Omni-Flow), 9B | Apache-2.0, bobot ada |
| DuplexOmni | (penulis paper) | arXiv 8 Jun 2026 | interaction layer + thinking layer asinkron | bobot belum dicek |
| NemotronLabs VoiceChat 11B | NVIDIA | repo 29 Jul 2026 | full-duplex end-to-end, backbone Nemotron Nano V2 9B + decoder TTS | openmdw-1.1, bobot ada |
| Fish Audio realtime1-mini (`-thinker`, `-atd`) | Fish Audio | repo 11 Des 2026 | thinker audio→teks; `base_model` di kartu: Qwen3-Omni-30B-A3B-Captioner dan Qwen3.5-35B-A3B; tag full-duplex | Fish Audio Community License 1.1 |
| Gemma 4 E4B-it | Google | repo 2 Mar 2026 | multimodal native kecil dengan masukan audio (any-to-any) | Apache-2.0 |
| `gpt-realtime-2.1` | OpenAI | 6 Jul 2026 | speech-to-speech dengan reasoning (arsitektur tidak diungkap) | API berbayar, per token |
| `gpt-live-1.2` | OpenAI | 18 Des 2026 | full-duplex + video + delegasi (arsitektur tidak diungkap) | API berbayar, per menit |
| `gemini-live-1` | Google | tanggal tidak tercantum di halaman yang dibuka | turn-based, 70+ bahasa, thinking level | API, per token (setara per menit) |
| `gemini-live-duplex-1` | Google | sama | full-duplex audio-visual, v1beta | API, per menit + thinking token |
| `gemini-4-live` | Google | sama | real-time multimodal, `BidiGenerateContent` | API, per token |

### 5.5 Harga dan batas API real-time (dinyatakan resmi, dibuka 24 Des 2026)

| Produk | Satuan | Harga | Catatan |
|---|---|---|---|
| `gpt-realtime-2.1` | per 1 juta token | audio $32 in / $64 out / $0,40 cached; teks $4 / $24 / $0,40; gambar $5 / — / $0,50 | sama dengan `gpt-realtime-2`; `gpt-realtime-1.5` audio sama, teks out $16 |
| `gpt-realtime-2.1-mini` | per 1 juta token | audio $10 / $20 / $0,30; teks $0,60 / $2,40 / $0,06 | — |
| `gpt-live-1.2` | per menit, ditagih per detik | $0,05 aktif; $0,07 dengan video; $0,02 standby | 15 s ditagih saat inisialisasi WebRTC lalu dikreditkan; backend terpisah |
| `gpt-realtime-translate` / `gpt-realtime-whisper` | per menit | $0,034 / $0,017 | sesi streaming berbasis durasi |
| `gemini-live-1` | per 1 juta token | audio $3,00 (≈ $0,005/menit) in, $12,00 (≈ $0,018/menit) out; teks $0,75 / $4,50 | caching implisit saja (diskon 95%) |
| `gemini-live-duplex-1` | per menit | $0,09 audio; $0,105 audio + video; $0,02 standby | thinking $1,50 in / $7,50 out per 1 juta; WebRTC tanpa percakapan minimum 15 s |
| `gemini-4-live` | per 1 juta token | audio $3,00 / $12,00 (≈ $0,005 / $0,018 per menit) | — |

Batas yang relevan untuk lab dan prosa: sesi OpenAI Realtime maksimal 60 menit; `gpt-realtime-2.1` konteks 128.000 token dan keluaran maksimum 32.000; `gemini-live-1` konteks 128K, keluaran 64K; `gemini-live-duplex-1` masukan PCM 16 kHz (atau Opus WebRTC) plus video 1 FPS, keluaran PCM 24 kHz, `session_idle_timeout` 60 detik.

### 5.6 Aturan praktis (heuristik, bukan fakta bersumber)

- Ukur latensi dari **akhir ucapan pengguna sampai suara pertama terdengar**, dan laporkan p95, bukan hanya rata-rata.
- Untuk percakapan bebas, ambang hening VAD 300–800 ms adalah titik awal yang umum; isian data (nomor, alamat) butuh ambang lebih panjang. Angka pastinya harus diuji per produk (AI Voice M19 punya sweep terukur).
- Simpan transkrip teks walaupun modelnya speech-to-speech: untuk log, evaluasi, dan guardrail.
- Bila produk berat di tool calling, arsitektur delegasi (frontend suara cepat + backend agent) atau pipeline berantai streaming lebih mudah dikendalikan daripada satu model monolitik.
- Di API berbasis token, batasi riwayat (truncation, ringkasan) atau gunakan caching; di API per menit, tutup sesi saat idle atau pakai standby.

## 6. Perkembangan terbaru 2025–2026

Semua tanggal di bawah dibaca dari changelog resmi, halaman arXiv, atau metadata repositori pada 24 Des 2026, kecuali disebut lain.

| Tanggal | Peristiwa | Sumber | Mengapa penting |
|---|---|---|---|
| 26 Mar 2025 | Qwen2.5-Omni | arXiv 2503.20215 | Thinker–Talker pertama; TMRoPE; DiT sliding window |
| 28 Agu 2025 | OpenAI Realtime API GA | changelog OpenAI | speech-to-speech menjadi produk API umum |
| Sep 2025 | Qwen3-Omni (repo 20 Sep 2025) | arXiv 2509.17765, API HF | MoE Thinker/Talker, MTP, Code2Wav, 234 ms; bobot Apache-2.0 |
| 6 Okt 2025 | `gpt-realtime-mini` | changelog OpenAI | tier murah |
| 23 Feb 2026 | `gpt-realtime-1.5` | changelog OpenAI | — |
| 3 Feb / 30 Apr 2026 | MiniCPM-o 4.5 (repo / paper) | API HF, arXiv 2604.27393 | full-duplex omni terbuka di perangkat tepi |
| 2 Mar 2026 | Gemma 4 E4B-it (repo) | API HF | masukan audio pada model kecil Apache-2.0 |
| 17 Apr 2026 | Qwen3.5-Omni | arXiv 2604.15804 | ratusan miliar parameter, 256k, ARIA; bobot resmi tidak ditemukan |
| 7 Mei 2026 | `gpt-realtime-2`, `gpt-realtime-translate`, `gpt-realtime-whisper` | changelog OpenAI | reasoning yang bisa diatur di model real-time |
| 12 Mei 2026 | Realtime API Beta dihapus | changelog OpenAI | migrasi wajib ke antarmuka GA |
| 8 Jun 2026 | DuplexOmni | arXiv 2606.09186 | pemisahan lapisan interaksi dan berpikir |
| 6 Jul 2026 | `gpt-realtime-2.1` dan `-mini` | changelog OpenAI | alfanumerik, hening/noise, perilaku interupsi |
| 29 Jul 2026 | NVIDIA NemotronLabs VoiceChat 11B (repo) | API HF | full-duplex terbuka dengan tool calling |
| 10 Sep 2026 | GPT-Live-1 GA | changelog OpenAI | full-duplex + delegasi, tagihan per menit |
| 19 Nov 2026 | GPT-Live-1.1 | changelog OpenAI | pelafalan multibahasa, standby |
| 11 Des 2026 | Fish Audio realtime1-mini (repo) | API HF | turunan Qwen3-Omni untuk agent suara |
| 18 Des 2026 | GPT-Live-1.2 | changelog OpenAI | video langsung dalam sesi suara, 10 suara baru |
| per 24 Des 2026 | `gemini-live-1` (GA), `gemini-live-duplex-1` (v1beta), `gemini-4-live` (GA) | dok. Gemini | Google memisahkan jalur turn-based dan full-duplex |

**Lima tren untuk disampaikan:**
1. **Konvergensi ke 12,5 Hz.** Mimi, AuT, dan codec keluaran Qwen3-Omni sama-sama 80 ms per frame: kompromi antara panjang konteks, kualitas, dan latensi satu frame.
2. **Bicara dipisah dari berpikir.** GPT-Live (delegasi ke backend), Qwen3-Omni (teks Thinker bisa diintervensi sebelum Talker), DuplexOmni (thinking layer), dan meteran "thinking tokens" Gemini Live Duplex 1. Bagian kecil menjaga waktu nyata; bagian besar menyumbang kecerdasan.
3. **Full-duplex masuk produk**, tetapi dengan batas yang dinyatakan: Duplex 1 masih v1beta dan dioptimalkan untuk bahasa Inggris.
4. **Penagihan bergeser dari token ke menit untuk aliran kontinu.** Model "kirim ulang seluruh percakapan per Response" tidak cocok untuk sesi yang terus mendengar; GPT-Live dan Duplex 1 menagih durasi, dan reasoning backend ditagih terpisah.
5. **Model full-duplex terbuka bertambah** (MiniCPM-o 4.5, VoiceChat 11B), sementara flagship omni terbesar (Qwen3.5-Omni) tidak merilis bobot.

## 7. Spesifikasi lab interaktif

Aturan umum kelima lab:
- Semua angka dihitung di browser dari rumus di bawah, atau diambil dari sidecar `research/data/R35-audio-omni.json` (bersumber dan bertanggal). Tidak ada animasi palsu.
- Penjumlahan memakai loop naif (seperti JavaScript) supaya vektor uji identik; toleransi pembanding 1e-6 relatif kecuali disebut lain.
- Setiap angka industri (harga, latensi vendor) tampil dengan kotak "sumber dan tanggal: 24 Des 2026".
- RNG: `IMG.rng` kursus (mulberry32 + Box–Muller), replika Python `project/llm_mini/rng.py`.

### 7.1 `lab-token-audio` — Berapa Token Satu Detik Suara? (2D, kalkulator)

**Tujuan.** Pembaca mengubah laju sampel, hop, jumlah codebook, dan ukuran codebook, lalu melihat token per detik, bitrate, dan jumlah token untuk durasi tertentu, berdampingan dengan token teks untuk isi yang sama. **Yang harus disadari:** suara jauh lebih boros token daripada teks dengan isi yang sama (25× sampai ratusan kali), dan jumlah token ditentukan oleh durasi, bukan oleh isi.

**Data.** Preset dari sidecar `codec_presets` (SoundStream, EnCodec 24 kHz, Mimi, DAC 44,1 kHz, Qwen3-Omni codec) dan pembanding layanan dari `laju_token_layanan` (OpenAI Realtime 10/20 token/s, Gemini 32 token/s, teks 3–4 token/s). Token per kata teks: 1,234 (Inggris) dan 1,642 (Indonesia), o200k, dari R06 §5.1.

**Algoritma.**
```text
f        = fs / hop                                   # frame per detik
tps      = f * Q                                      # token per detik bila diratakan
langkah  = {diratakan: f*Q, rq: f, delay: f}[mode]    # langkah Transformer besar per detik
bitrate  = f * Q * log2(K)                            # bit per detik
n_frame  = ceil(f * D - 1e-9)                         # frame terakhir yang terpotong dihitung penuh
n_token  = n_frame * Q
teks     = D * (kpm / 60) * token_per_kata
rasio    = n_token / teks
```

**Kontrol.**

| Kontrol | Rentang | Default |
|---|---|---|
| Preset | SoundStream / EnCodec 24 kHz / Mimi / DAC / Qwen3-Omni codec / bebas | Mimi |
| Laju sampel `fs` | 8.000–48.000 Hz | 24.000 |
| Hop | 80–4.000 sampel | 1.920 |
| Jumlah codebook `Q` | 1–32 | 8 |
| Ukuran codebook `K` | 16, 32, …, 16.384 (pangkat dua) | 2.048 |
| Susunan | diratakan / RQ (Depth Transformer) / delay pattern | diratakan |
| Durasi `D` | 0,5 s – 60 menit (skala log) | 10 s |
| Bahasa teks | Inggris 1,234 / Indonesia 1,642 token per kata | Indonesia |
| Laju bicara | 100–200 kata/menit (aturan praktis 150) | 150 |

**Visual.** (1) "Pita token" (`Plot.tokens`) untuk 1 detik: \(Q\) baris × \(f\) kolom sel berwarna; baris pertama diberi warna "semantik", baris lain "akustik" bila preset Mimi. (2) Batang horizontal skala log: token/detik codec vs teks vs token penagihan OpenAI dan Gemini. (3) Kartu angka: \(f\), token/detik, langkah model/detik, bitrate, token untuk \(D\), rasio audio : teks. (4) Saat mode RQ dipilih, sorot bahwa token per detik tetap, tetapi langkah model besar turun.

**Vektor uji** (Python `buat_sidecar.py`, sidecar `vektor_uji_token_audio`):

| # | Masukan | Keluaran |
|---|---|---|
| 1 | fs 24000, hop 320, Q 8, K 1024, D 1, Inggris | f 75; 600 token/s; 6000 bps; 75 frame; 600 token; teks 3,085; rasio 194,4895 |
| 2 | fs 24000, hop 1920, Q 8, K 2048, D 600, Indonesia | f 12,5; 100 token/s; 1100 bps; 7.500 frame; 60.000 token; teks 2.463; rasio 24,3605 |
| 3 | fs 24000, hop 320, Q 32, K 1024, D 1 | 2.400 token/s; 24.000 bps; rasio 777,9579 |
| 4 | fs 44100, hop 512, Q 9, K 1024, D 1 | f 86,1328125; 775,1953125 token/s; 7751,953125 bps; 87 frame; 783 token |
| 5 | Mimi, D 0,5 | 7 frame (bukan 6,25); 56 token |
| 6 | Mimi, D 1, mode RQ | 13 frame, 104 token; langkah model 12,5/s (diratakan: 100/s) |

**Kasus tepi.** Hop tidak membagi habis `fs` (DAC: laju pecahan, tampilkan 4 desimal). `K` bukan pangkat dua (izinkan, bit pecahan). Durasi lebih pendek dari satu frame (tetap 1 frame). `Q` = 1 (satu codebook; tunjukkan bitrate kecil tetapi informasi akustik sedikit).

### 7.2 `lab-rvq` — Residual Vector Quantization (2D)

**Tujuan.** Sekumpulan vektor 2D dikuantisasi bertahap; tiap tahap melatih codebook dengan k-means **di browser** pada residual tahap sebelumnya. **Yang harus disadari:** tahap awal menangkap bentuk kasar dan menghapus sebagian besar error; tahap berikutnya hanya menambah detail. Karena itu token lapis pertama paling bermakna, dan membuang lapis belakang menurunkan bitrate tanpa merusak isi.

**Data.** Resep sintetis yang bisa dihitung di JavaScript: `Rng(35)`; untuk \(i = 0..299\): pusat = `[(-2,-1), (2,-1), (0,2)][i % 3]`; `x = cx + 0.7*normal()`, lalu `y = cy + 0.7*normal()` (dua panggilan berurutan). Lima titik pertama untuk cek paritas: (−4,189847007; −1,075019379), (2,415453827; −1,38293767), (−0,204405257; 2,933741144), (−2,030962319; −1,970721674), (2,091733845; −0,631596483).

**Algoritma** (wajib persis; jika `VEC.kmeans` berbeda inisialisasinya, tulis fungsi khusus lab):
```text
kmeans(X, k, iters=20):
  C[j] = X[floor(j*N/k)]  untuk j = 0..k-1
  ulang iters kali:
    untuk tiap i: idx[i] = argmin_j |X[i]-C[j]|^2   (pakai '<' ketat: seri -> j terkecil)
    untuk tiap j: jika ada anggota: C[j] = rata-rata anggota (jumlah urut indeks); jika kosong: C[j] tetap
rvq(X, k, S):
  R = X
  untuk s = 1..S: (C_s, idx_s) = kmeans(R, k); R = R - C_s[idx_s]; MSE_s = (1/N) * sum_i |R[i]|^2
  rekonstruksi tahap s: Xhat_s = X - R
```

**Kontrol.**

| Kontrol | Rentang | Default |
|---|---|---|
| Ukuran codebook `k` | 2, 4, 8, 16 | 4 |
| Tombol "Tambah tahap" | 1–6 | mulai dari 1 |
| Seed data | bilangan bulat | 35 |
| Iterasi k-means | tetap 20 (tampilkan sebagai info) | 20 |
| Pembanding "VQ penuh dengan bit sama" | on/off | off |

**Visual.** Panel kiri: titik asli (abu-abu) dan rekonstruksi \(\hat X_s\) (berwarna menurut indeks tahap 1), dengan garis tipis dari tiap titik ke rekonstruksinya. Panel tengah: awan residual tahap terakhir beserta centroid codebook tahap itu; awan menyusut tiap tahap (skala sumbu ikut menyusut, tampilkan skalanya). Panel kanan: kurva MSE terhadap tahap (sumbu y log) dengan label "bit per vektor = s·log₂k". Bila pembanding aktif: titik MSE VQ penuh dengan \(k^s\) centroid dan label jumlah entri codebook (\(k^s\) vs \(s\cdot k\)).

**Vektor uji** (sidecar `vektor_uji_rvq`):
1. Data kecil `[[0,0],[1,0],[0,1],[1,1],[4,4],[5,4],[4,5],[5,5]]`, k = 2: MSE tahap 0 = 21,0; tahap 1 codebook [[0,5; 0,5], [4,5; 4,5]], idx [0,0,0,0,1,1,1,1], MSE 0,5; tahap 2 codebook [[0,166667; 0,166667], [−0,5; −0,5]], idx [1,0,0,0,1,0,0,0], MSE 0,333333; tahap 3 codebook [[0;0],[0;0]], MSE tetap 0,333333 (kasus centroid kembar).
2. Data lab, k = 4: MSE 5,888756 → 0,869517 → 0,331405 → 0,113997 → 0,044188 → 0,019936 → 0,009280.
3. Data lab, k = 2: 3,242364 / 1,230130 / 0,701605 / 0,372415 / 0,224819 / 0,120290; k = 8: 0,515855 / 0,104090 / 0,021114 / 0,005189 / 0,001082 / 0,000236; k = 16: 0,260114 / 0,021802 / 0,002228 / 0,000298 / 0,000034 / 0,000003.
4. Data lab, k = 4, codebook tahap 1: [[−2,715322; −0,995255], [−0,019117; 2,020731], [−1,418436; −1,130006], [2,100985; −0,959564]]; indeks lima titik pertama per tahap: [0,3,1,2,3], [0,3,1,0,2], [0,2,2,3,0].
5. VQ penuh vs RVQ: 4 bit → 0,260114 (16 centroid) vs 0,331405 (2×4); 6 bit → 0,047086 (64) vs 0,113997 (3×4).

**Kasus tepi.** Centroid awal kembar (vektor uji 1, tahap 3): tampilkan peringatan "entri codebook tidak terpakai (kode mati)". Klaster kosong: centroid tidak berubah. `k` > jumlah titik berbeda: sebagian entri pasti mati.

### 7.3 `lab-duplex-3d` — Aliran Full-duplex (3D, simulasi)

**Tujuan.** Tiga jalur paralel sepanjang sumbu waktu: suara pengguna, suara model, dan teks batin model, pada grid langkah 80 ms. Tiga skenario: giliran biasa, pengguna menyela, model memberi tanda mendengar. **Yang harus disadari:** pada full-duplex tidak ada "giliran" yang kaku; setiap 80 ms model memproses 17 token (dua aliran audio + teks), diam juga token, dan keputusan berhenti atau menyela keluar dari model.

**Data.** Konstanta Moshi (paper): frame 80 ms, Q = 8 per aliran audio, 1 token teks per langkah, acoustic delay τ = 1. Skrip skenario (sidecar `vektor_uji_duplex`), panjang 6,0 s = 75 langkah:
- **giliran**: pengguna bicara 0,4–2,4 s; model mulai setelah `reaksi` langkah, sampai 5,2 s.
- **sela**: model bicara mulai 0,4 s (rencana sampai 4,0 s); pengguna menyela 2,0–3,6 s; model berhenti setelah `reaksi` langkah; model menjawab mulai 3,6 s + 2 langkah sampai 5,6 s.
- **backchannel**: pengguna bicara 0,4–4,4 s; model menyelipkan "mhm" 1,6–1,84 s tanpa mengambil giliran; model menjawab 4,56–5,84 s.

**Algoritma.**
```text
n = round(panjang_s / 0.08)
isi(jalur, a, b): tandai frame round(a/0.08) .. round(b/0.08)-1 sebagai bicara
skenario menulis jalur user[] dan model[] seperti di atas (sela: potong model mulai round(berhenti/0.08))
overlap_s     = 0.08 * jumlah frame dengan user & model sama-sama bicara
token_total   = n * (2*Q + 1)          # 17 per langkah, termasuk saat diam
token/detik   = (2*Q + 1) / 0.08       # 212,5
latensi_teori = 80 + tau*80            # 160 ms
teks batin: kata ke-j di frame round(mulai_j/0.08), token kata berurutan, EPAD di frame sebelumnya
            bila masih PAD (kecuali kata pertama), sisanya PAD; frac_PAD = PAD / jumlah frame
```
Mode **half-duplex (pembanding)**: model tidak boleh bicara selama pengguna bicara (backchannel mustahil); respons dimulai setelah ambang hening VAD (default 500 ms, contoh konfigurasi dokumentasi OpenAI); interupsi menghentikan model setelah deteksi VAD (parameter "deteksi bicara", default 3 langkah = 240 ms, **contoh ilustratif**, bukan angka sumber).

**Kontrol.** Skenario (3 tombol); `reaksi` 1–6 langkah (default 2 = 160 ms); mode full-duplex / half-duplex; play/pause/scrub waktu; toggle "tampilkan 17 token per langkah".

**Visual (3D, `V3.lanes`).** Sumbu x = waktu (75 langkah). Tiga rel: biru (pengguna), oranye (model), hijau (teks batin; sel kata hijau tua, PAD abu-abu muda, EPAD abu-abu tua). Saat toggle aktif, tiap langkah menjadi tumpukan 17 kubus kecil (8 + 8 + 1), sehingga diam pun terlihat sebagai token. Kepala putar (playhead) bergerak; bagian overlap disorot merah tipis. Kamera orbit, dengan preset "dari samping" yang mirip diagram 2D G5.

**Vektor uji** (sidecar):

| Skenario | Keluaran |
|---|---|
| giliran, reaksi 2 | 75 frame; 1.275 token; 212,5 token/s; bicara pengguna 25 frame, model 33 frame; overlap 0 s; jeda giliran 0,16 s |
| sela, reaksi 2 | bicara pengguna 20 frame, model 45 frame; overlap 0,16 s; waktu berhenti 0,16 s |
| sela, reaksi 4 | model 47 frame; overlap 0,32 s; waktu berhenti 0,32 s |
| backchannel | bicara pengguna 50 frame, model 19 frame; overlap 0,24 s |
| teks batin contoh: kata mulai [0; 0,48; 0,96; 1,36; 1,92; 2,32] s dengan [1, 2, 1, 2, 1, 3] token | 42 frame; 27 PAD; 5 EPAD; 10 token kata; fraksi PAD 0,6429 (bandingkan "about 65%" di paper Moshi) |
| half-duplex, giliran, ambang 500 ms | model mulai 2,9 s; jeda 0,5 s |
| half-duplex, backchannel | frame model selama pengguna bicara = 0; overlap 0 |

**Kasus tepi.** `reaksi` lebih panjang dari selaan (model tidak pernah berhenti sebelum pengguna selesai, overlap = durasi selaan). Panjang skenario bukan kelipatan 80 ms (bulatkan ke frame terdekat dan tampilkan).

### 7.4 `lab-latensi-suara` — Waterfall Latensi Percakapan (2D, kalkulator)

**Tujuan.** Batang berurutan untuk tiap tahap pada arsitektur berantai dan langsung; slider per tahap; garis target kenyamanan. **Yang harus disadari:** endpointing dan perjalanan audio sering sebesar atau lebih besar daripada waktu model; konkurensi server bisa menghapus keunggulan arsitektur.

**Data.** Tabel Pipecat (sidecar `latensi_pipecat`), Tabel 2 Qwen3-Omni (`latensi_qwen3omni`), Moshi 160/200 ms, contoh VAD OpenAI 500 ms. Garis target: 230 ms (rata-rata jeda manusia, Stivers dkk. 2009 via paper Moshi), 500 ms ("typical", primer Pipecat), 1.500 ms (target praktis, primer Pipecat); pita 500–800 ms berlabel **aturan praktis**.

**Algoritma.**
```text
berantai = [audio_naik, endpoint_asr, llm_ttfb, agregasi, tts_ttfb, audio_turun]
langsung = [audio_naik, eot, model_audio_pertama, audio_turun]
untuk tiap daftar: t = 0; untuk tiap tahap: bar(mulai=t, akhir=t+d); t += d; total = t
agregasi (mode hitung) = 1000 * n_token_potongan / laju_llm
```

**Kontrol.**

| Slider | Rentang | Default berantai | Default langsung |
|---|---|---|---|
| Audio naik | 20–400 ms | 114 | 114 |
| Endpointing (+ ASR final) | 0–1.500 ms | 300 | 500 (VAD) |
| LLM TTFB / model audio pertama | 50–2.000 ms | 650 | 234 |
| Agregasi kalimat | 0–500 ms, atau mode hitung (token potongan 1–30, laju LLM 10–200 token/s) | 20 | — |
| TTS TTFB | 20–800 ms | 120 | — |
| Audio turun | 20–400 ms | 89 | 89 |

Preset tombol: "Pipecat tipikal", "Qwen3-Omni 1 / 4 / 6 konkurensi" (234 / 728 / 1.172), "Moshi praktik (EOT 0, model 200)".

**Visual.** Dua waterfall horizontal bertumpuk (berantai di atas, langsung di bawah); warna per kategori: jaringan dan audio (abu-abu), endpointing (ungu), model/LLM (oranye), TTS (hijau kebiruan). Garis vertikal target dengan label sumber; pita aturan praktis bergaris. Persentase kontribusi tiap tahap di samping batang.

**Vektor uji** (sidecar `vektor_uji_latensi`): berantai default = 1.293 ms; LLM TTFB 300 → 943; endpointing 800 → 1.793; langsung (VAD 500 + model 234) = 937; VAD 200 → 637; EOT 0 + model 200 (Moshi praktik) = 403; VAD 500 + model 728 (4 konkurensi) = 1.431; agregasi mode hitung 8 token pada 60 token/s = 133,3333 ms.

**Kasus tepi.** Semua slider 0 kecuali satu (total = slider itu). Total melampaui 3.000 ms (perpanjang sumbu, beri peringatan "terasa putus"). Mode agregasi hitung dengan laju 0 (larang; minimum 1 token/s).

### 7.5 `lab-thinker-talker` — Thinker & Talker (2D, simulasi)

**Tujuan.** Thinker mengeluarkan token teks; Talker mengubahnya menjadi frame codec dengan jeda tertentu; decoder streaming mengeluarkan audio per potongan. Slider ukuran potongan dan jeda memperlihatkan pengaruhnya pada audio pertama. **Yang harus disadari:** (1) audio pertama ditentukan rantai TTFT + satu frame + decoder, sehingga potongan besar dan lookahead langsung menambah latensi; (2) audio pertama yang cepat tidak menjamin kelancaran: bila Thinker lebih lambat dari laju bicara atau Talker lebih lambat dari waktu nyata, audio tersendat.

**Data.** Default dan preset konkurensi dari Tabel 2 Qwen3-Omni (sidecar `latensi_qwen3omni`); laju teks yang diucapkan 3,5 token/s (paper Moshi: 3–4).

**Algoritma** (persis `thinker_talker` di §4.3):
```text
t_frame  = 1000/r_talk + t_mtp
t_text(m)= t_pre + ttft_th + (m-1)*1000/r_think
need(k)  = max(1, ceil(k*0.08*s_text - 1e-9)) + (n_lead - 1)
ready[1] = t_text(need(1)) + ttft_ta + t_mtp
ready[k] = max(ready[k-1], t_text(need(k))) + t_frame          (k >= 2)
potongan i (C frame): dec_i = ready[min(n, (i+L)*C)] + t_dec
mulai_1 = dec_1 (= TTFA); mulai_i = max(dec_i, akhir_{i-1}); tersendat += max(0, dec_i - akhir_{i-1})
akhir_i = mulai_i + 80 * jumlah frame potongan i
real_time = (t_frame <= 80)
```

**Kontrol.**

| Slider | Rentang | Default |
|---|---|---|
| Preset | 1 / 4 / 6 konkurensi (Tabel 2) | 1 |
| Praproses `t_pre` | 0–300 ms | 72 |
| TTFT Thinker | 0–1.500 ms | 88 |
| Laju Thinker `r_think` | 1–150 token/s | 75 |
| Jeda Talker `n_lead` (token teks ditunggu) | 1–20 | 1 |
| TTFT Talker | 0–800 ms | 57 |
| Laju Talker `r_talk` | 5–200 frame/s | 140 |
| MTP per frame | 0–40 ms | 14 |
| Ukuran potongan `C` | 1–25 frame | 1 |
| Lookahead `L` | 0–2 potongan | 0 |
| Decoder per potongan `t_dec` | 0–50 ms | 3 |
| Laju teks diucapkan `s_text` | 2–6 token/s | 3,5 |
| Panjang ucapan | 10–150 frame | 60 (4,8 s) |

**Visual.** Garis waktu 2D tiga lajur: (1) Thinker: titik tiap token teks pada `t_text(m)`; (2) Talker: tanda tiap frame pada `ready[k]`; (3) Audio: blok per potongan dengan celah tersendat berwarna merah. Penanda vertikal TTFA dengan uraian bertumpuk (praproses, TTFT Thinker, jeda, TTFT Talker, MTP, frame potongan, decoder). Lencana "real-time ✓/✗" membandingkan `t_frame` dengan 80 ms.

**Vektor uji** (sidecar `vektor_uji_thinker_talker`):

| Kasus | TTFA (ms) | t_frame | Tersendat (ms) | Selesai (ms) | Real-time |
|---|---|---|---|---|---|
| Default (1 konkurensi) | 234,0 | 21,1429 | 0 | 5.034,0 | ya |
| 4 konkurensi | 728,0 | 24,0 | 0 | 5.528,0 | ya |
| 6 konkurensi | 1.172,0 | 27,0909 | 0 | 5.972,0 | ya |
| C = 4 | 297,4286 | 21,1429 | 0 | 5.097,4286 | ya |
| C = 4, L = 1 | 382,0 | 21,1429 | 0 | 5.182,0 | ya |
| n_lead = 5 | 287,3333 | 21,1429 | 0 | 5.087,3333 | ya |
| r_think = 2 | 234,0 | 21,1429 | 3.390,1429 | 8.424,1429 | ya |
| r_talk = 15 | 234,0 | 80,6667 | 39,3333 | 5.073,3333 | tidak |

Cek tambahan: `ready[1..5]` default = 231; 252,1429; 273,2857; 294,4286; 315,5714.

**Kasus tepi.** `C` lebih besar dari panjang ucapan (satu potongan saja). Lookahead melewati akhir ucapan (pakai frame terakhir). `r_think` sangat kecil (stall mendominasi; batasi minimum 1 token/s).

## 8. Spesifikasi gambar, diagram & storyboard video

Semua gambar digambar ulang sebagai SVG sendiri. Jangan menyalin gambar paper; cantumkan "diadaptasi dari …" bila strukturnya mengikuti gambar sumber. Warna mengikuti `MEDIA-PLAN`: biru = pengguna/masukan, oranye = model/keluaran, hijau = teks, ungu = endpointing/kendali, abu-abu = jaringan.

**G1 — Dari gelombang ke token** (`s-suara-jadi-token`).
- Kiri ke kanan: (1) gelombang 1 detik dengan sumbu waktu 0–1.000 ms; (2) zoom 2 ms memperlihatkan titik sampel ("24.000 sampel/detik"); (3) grid frame 80 ms (12 frame penuh + 1 frame terpotong, diberi label "13 frame: frame terakhir dibulatkan ke atas"); (4) kotak "encoder codec" → satu vektor per frame; (5) tiap vektor menjadi tumpukan 8 sel bilangan bulat (sel pertama warna "semantik", 7 sel "akustik"); (6) pita token: 13 × 8 = 104 sel.
- Pembanding di bawah: kalimat "Halo, apa kabar hari ini?" dengan ±4 token teks pada durasi yang sama.
- Angka yang tampil: 24.000 sampel; hop 1.920; 12,5 frame/s; 8 codebook; 100 token/s; teks ±3–4 token/s.
- Sitasi: diadaptasi dari arsitektur Mimi, Défossez dkk. (2024), Gambar 2.

**G2 — RVQ bertingkat** (`s-codec-rvq`).
- Bidang 2D: vektor \(z\) (panah hitam); tahap 1: centroid terdekat \(c^{(1)}_{q_1}\) (titik oranye besar) dan residual \(r_1\) (panah merah); tahap 2: codebook berskala lebih kecil di sekitar ujung \(c^{(1)}\), centroid \(c^{(2)}_{q_2}\), residual \(r_2\); tahap 3 sama dengan skala lebih kecil lagi. Di bawah: deret indeks \((q_1, q_2, q_3, …)\) dan rumus \(\hat z = \sum_i c^{(i)}_{q_i}\).
- Kotak samping: "bitrate = f × Q × log₂K"; contoh "75 × 8 × 10 = 6 kbps"; "satu VQ untuk 80 bit = 2⁸⁰ entri; RVQ = 8 × 1.024".
- Pita bawah: Mimi split RVQ, lapis 1 berlabel "semantik (distilasi WavLM)", lapis 2–8 "akustik".
- Sitasi: diadaptasi dari Zeghidour dkk. (2021) Algorithm 1 dan Défossez dkk. (2024) Gambar 2.

**G3 — Tiga arsitektur suara berdampingan** (`s-berantai-vs-langsung`).
- Tiga lajur horizontal: (A) mikrofon → ASR → [teks] → LLM → [teks] → TTS → speaker; (B) mikrofon → encoder + adapter → [vektor kontinu] → LLM → [teks] → TTS → speaker; (C) mikrofon → encoder/codec → speech LLM → [token codec] → decoder codec → speaker. Lajur (C) diberi cabang bertanda "full-duplex: masukan terus mengalir saat model bicara".
- Label pada panah: apa yang lewat (teks / vektor / token). Ikon "hilang" (nada, emosi, tumpang-tindih) pada serah-terima teks di (A).
- Angka contoh bertanggal: (A) 1.293 ms (tabel Pipecat), (C) 234 ms (Qwen3-Omni teoretis) dan 160/200 ms (Moshi).
- Baris bawah: tiga ikon kendali (teks bisa diperiksa, ganti komponen, tool) dengan centang penuh/sebagian/kosong per arsitektur.

**G4 — Thinker–Talker** (`s-thinker-talker`).
- Kiri: masukan audio (AuT, 12,5 Hz), gambar/video (SigLIP2), teks → Thinker (MoE 30B-A3B) → aliran token teks (hijau) ke kanan.
- Tengah: Talker (MoE 3B-A0.3B) menerima token teks + fitur multimodal → codebook 0 per frame; MTP (80M) mengisi 15 codebook residual; Code2Wav (ConvNet 200M) → audio 80 ms per frame.
- Atas: penggaris waktu uraian 234 ms (72 | 88 | 57 | 14 | 3) berwarna per komponen.
- Sisipan kecil "Qwen2.5-Omni": Talker membaca hidden state Thinker + token teks; DiT dengan jendela 4 blok (2 ke belakang, 1 ke depan) + BigVGAN.
- Sitasi: diadaptasi dari Qwen Team (2025) Gambar 2 dan Tabel 1–2, serta Xu dkk. (2025) Gambar 4.

**G5 — Aliran full-duplex** (`s-full-duplex`).
- Kolom = langkah 80 ms (±12 kolom). Baris dari atas: teks batin (kata, PAD, EPAD), Moshi semantik, Moshi akustik ×7 (digeser satu kolom, τ = 1), pengguna semantik, pengguna akustik ×7 (digeser).
- Di bawah tiap kolom: kotak "Temporal Transformer (1×/80 ms)"; di dalam kolom: panah naik "Depth Transformer" untuk sub-token.
- Overlay skenario: blok pengguna menyela di kolom 6–9, suara Moshi berhenti di kolom 8 (reaksi 2 langkah), dan blok "mhm" kecil di contoh backchannel.
- Label: "17 token per langkah = 212,5 token/s"; "diam juga token"; "latensi teoretis 80 + 80 = 160 ms".
- Sitasi: diadaptasi dari representasi deret gabungan Moshi, Défossez dkk. (2024).

**G6 — Anggaran latensi** (`s-latensi-percakapan`).
- Tiga waterfall horizontal: berantai (114 | 300 | 650 | 20 | 120 | 89 = 1.293 ms), langsung (114 | 500 | 234 | 89 = 937 ms), full-duplex (114 | 200 | 89 = 403 ms).
- Garis vertikal: 230 ms (rata-rata jeda manusia), 500 ms ("typical"), 1.500 ms (target praktis); pita 500–800 ms bergaris berlabel "aturan praktis".
- Label kecil di tiap batang menyebut sumber dan kondisi (Pipecat; Qwen3-Omni teoretis 1 konkurensi; Moshi praktik).

**Storyboard video.** Spesifikasi M35 tidak memuat kandidat video (`meta.videos` kosong), jadi tidak ada id `v-…` yang harus dibuat. Bila orchestrator kelak menambah animasi pendek, usulan "Perjalanan satu detik suara" (±60 detik):
1. (0–8 s) Gelombang 1 detik muncul; teks: "24.000 angka per detik".
2. (8–18 s) Grid 80 ms menutup gelombang; teks: "13 frame".
3. (18–30 s) Tiap frame menjadi 8 kotak berwarna (RVQ); teks: "8 codebook → 100 token/detik".
4. (30–40 s) Di sampingnya, kalimat yang sama sebagai 4 token teks; teks: "isi sama, 25× lebih sedikit token".
5. (40–52 s) Token masuk ke Thinker, keluar sebagai teks, lalu Talker → audio; penggaris 234 ms.
6. (52–60 s) Tiga jalur full-duplex berjalan bersamaan; teks: "mendengar sambil bicara: 17 token tiap 80 ms".
Data: angka §2.1, §2.4, §2.5.

## 9. Kesalahan umum, miskonsepsi & tips debugging

**Miskonsepsi wajib (spesifikasi).**
1. **"Model suara hanyalah pengenal suara + LLM + pembaca teks yang digabung."** Benar hanya untuk pipeline berantai. Moshi memodelkan suara pengguna dan suaranya sendiri sebagai token dalam satu deret; Qwen3-Omni membuat token codec langsung dari Talker. Bukti yang bisa dirasakan: model speech-to-speech bisa menyela, tertawa, atau menyesuaikan nada; pipeline teks tidak punya jalur untuk itu (§2.3).
2. **"Token audio semurah token teks."** Dua kali salah: jumlah token per detik audio 3–200× lebih banyak (bergantung codec atau aturan penagihan), dan harga per token audio di OpenAI Realtime 8× teks untuk input ($32 vs $4) dan 2,7× untuk output ($64 vs $24). Ditambah lagi, API berbasis token mengirim ulang seluruh percakapan setiap Response (§2.7).
3. **"Latensi rendah hanya soal model yang cepat."** Tabel Pipecat: endpointing + transkripsi 300 ms dan perjalanan audio 203 ms (39% total). Ambang hening VAD 500 ms menambah setengah detik sebelum model mulai bekerja. Konkurensi juga: Qwen3-Omni 234 → 1.172 ms pada 6 konkurensi (§2.6).
4. **"Semua model omni bisa disela."** Ada tiga tingkat: model turn-based (tidak bisa disela), half-duplex dengan barge-in VAD (bisa dihentikan, tetapi tidak mendengar isi selaan sambil bicara), dan full-duplex (mendengar dan bicara sekaligus). Bahkan full-duplex komersial membawa batas yang dinyatakan: `gemini-live-duplex-1` v1beta dan dioptimalkan untuk bahasa Inggris (§2.5).

**Kesalahan teknis yang sering terjadi.**

| Gejala | Penyebab | Perbaikan |
|---|---|---|
| Jumlah token audio "tidak cocok" dengan dokumentasi | mencampur token codec, frame encoder, dan token penagihan | sebut jenis token di setiap angka (kotak §2.1) |
| Biaya model terlalu rendah di perencanaan | lupa riwayat dikirim ulang tiap Response | pakai rumus \(I_n\) §2.7; batasi riwayat (`truncation`, ringkasan); andalkan cache dengan menjaga prefiks tidak berubah |
| Suara keluar terlalu cepat/lambat atau "cempreng" | laju sampel salah: OpenAI Realtime PCM 24 kHz; Gemini Live Duplex masukan 16 kHz, keluaran 24 kHz | samakan `rate` dengan audio sebenarnya; resampel di klien |
| Bunyi berisik saat memutar delta audio | PCM 16-bit dibaca sebagai float atau byte order salah; base64 tidak didekode | dekode base64 → int16 little-endian → float |
| Mimi decode lebih panjang dari aslinya | decode dipad ke kelipatan 1.920 sampel | potong ke panjang masukan |
| EnCodec hanya 1,5 kbps | `bandwidth` tidak diisi → default 2 codebook | set `bandwidth=6.0` dst. |
| Model menyerobot saat pengguna berhenti sejenak | ambang hening VAD terlalu pendek | naikkan `silence_duration_ms`, coba `semantic_vad`; ukur trade-off (AI Voice M19) |
| Jawaban terasa lambat walau "TTFT cepat" | yang diukur TTFT server, bukan voice-to-voice | ukur dari akhir ucapan sampai suara pertama di speaker (primer Pipecat: rekam dan ukur di editor audio) |
| Sesi WebSocket full-duplex macet saat pengguna diam | `gemini-live-duplex-1` butuh aliran PCM hening tiap 100–500 ms | kirim keepalive hening, atau pakai WebRTC |
| Model full-duplex mendengar suaranya sendiri | tanpa peredam gema di klien (aturan praktis) | aktifkan echo cancellation (WebRTC menyediakannya) atau headset |
| Angka harga/latensi di halaman cepat usang | lineup berganti bulanan | simpan di satu sumber data bertanggal (sidecar), tampilkan tanggal |

**Tips debugging untuk lab.**
- Lab RVQ: bila MSE tidak turun di satu tahap, periksa centroid kembar (vektor uji 1, tahap 3).
- Lab Thinker–Talker: bila TTFA default bukan 234,0 ms, periksa bahwa MTP (14) ditambahkan sekali sebelum frame pertama dan decoder (3) ditambahkan sekali per potongan.
- Lab latensi: total default berantai harus 1.293 ms persis, bukan "±1.200" seperti teks primer.

## 10. Bank soal kuis

1. Codec Mimi bekerja pada 12,5 frame/detik dan Moshi memakai 8 codebook. Berapa token codec per detik bila semua codebook diratakan?
   - A. 12,5 · B. 100 · C. 1.100 · D. 24.000
   - Jawaban: indeks **1**. \(12{,}5 \times 8 = 100\). Angka 1.100 adalah bitrate (bit/detik), bukan token.
2. EnCodec 24 kHz memakai hop 320 sampel, codebook 1.024 entri, dan 8 codebook. Berapa bitrate-nya?
   - A. 600 bps · B. 3 kbps · C. 6 kbps · D. 24 kbps
   - Jawaban: indeks **2**. \(f = 24000/320 = 75\); \(75 \times 8 \times \log_2 1024 = 75 \times 8 \times 10 = 6000\) bps.
3. Mengapa SoundStream memakai RVQ dan bukan satu vector quantizer untuk 80 bit per frame?
   - A. Satu VQ butuh 2⁸⁰ vektor codebook, mustahil disimpan dan dilatih · B. RVQ selalu lebih akurat daripada VQ pada bit yang sama · C. VQ tidak bisa dipakai untuk audio · D. RVQ tidak membutuhkan codebook
   - Jawaban: indeks **0**. RVQ 8 × 1.024 entri menggantikan 2⁸⁰ entri. Pada bit yang sama RVQ justru sedikit kalah dari VQ penuh (lab: 0,331 vs 0,260 pada 4 bit).
4. Pada lab RVQ (k = 4), MSE turun 5,889 → 0,870 → 0,331 → 0,114. Kesimpulan yang paling tepat?
   - A. Semua tahap sama pentingnya · B. Tahap terakhir paling penting · C. MSE akan naik bila tahap ditambah · D. Tahap pertama menangkap bentuk kasar dan sebagian besar error; tahap berikutnya menambah detail
   - Jawaban: indeks **3**. Tahap 1 menghapus ±85% error; inilah alasan token lapis pertama paling bermakna.
5. Pada codec Mimi, apa yang membuat lapis RVQ pertama menjadi "token semantik"?
   - A. Distilasi embedding WavLM ke quantizer pertama · B. Ukuran codebook-nya lebih besar · C. Laju frame-nya lebih tinggi · D. Lapis itu dilatih dengan teks transkrip
   - Jawaban: indeks **0**. Paper Moshi: embedding non-kausal WavLM didistilasi ke satu VQ yang menghasilkan token semantik; lapis lain token akustik.
6. Di OpenAI Realtime, audio pengguna 1 token/100 ms dan audio asisten 1 token/50 ms, dan seluruh percakapan dikirim ulang tiap Response. Tiap giliran pengguna bicara 10 s dan asisten 15 s. Berapa token audio input pada giliran ke-3?
   - A. 300 · B. 500 · C. 900 · D. 1.200
   - Jawaban: indeks **2**. Per giliran: pengguna 100 token, asisten 300 token. Giliran 3 = 2 × (100 + 300) + 100 = 900.
7. Pada uraian 234 ms Qwen3-Omni (1 konkurensi), komponen mana yang terbesar?
   - A. Praproses 72 ms · B. TTFT Thinker 88 ms · C. TTFT Talker 57 ms · D. Decoder codec 3 ms
   - Jawaban: indeks **1**. Uraian: 72 + 88 + 57 + 14 + 3. Pada 6 konkurensi TTFT Thinker melonjak ke 673 ms.
8. Latensi teoretis Moshi = satu frame Mimi + acoustic delay τ frame. Berapa latensi teoretisnya bila τ = 2?
   - A. 160 ms · B. 200 ms · C. 240 ms · D. 320 ms
   - Jawaban: indeks **2**. \(80 + 2 \times 80 = 240\) ms. Dengan τ = 1 hasilnya 160 ms, angka di paper.
9. Apa yang membedakan full-duplex dari half-duplex dengan barge-in?
   - A. Full-duplex selalu memakai VAD yang lebih sensitif · B. Half-duplex tidak bisa dihentikan sama sekali · C. Full-duplex tidak memakai token · D. Pada full-duplex model mengonsumsi masukan pengguna sambil menghasilkan keluaran di setiap langkah, dan keputusan bicara/diam keluar dari model
   - Jawaban: indeks **3**. Barge-in adalah aturan VAD yang membatalkan respons; full-duplex memodelkan kedua aliran sekaligus.
10. Tabel Pipecat berjumlah 1.293 ms dengan LLM TTFB 650 ms. Bila LLM TTFB dipercepat dua kali lipat (tahap lain tetap), berapa totalnya?
    - A. 646 ms · B. 968 ms · C. 1.118 ms · D. 1.293 ms
    - Jawaban: indeks **1**. 1.293 − 325 = 968 ms. Masih jauh di atas 500 ms karena endpointing dan perjalanan audio tidak berubah.
11. `gpt-live-1.2` ditagih $0,05/menit aktif dan tambahan $0,02/menit saat video dibagikan. Berapa biaya suara untuk panggilan aktif 10 menit dengan video selama 4 menit (tanpa backend)?
    - A. $0,50 · B. $0,70 · C. $0,58 · D. $0,90
    - Jawaban: indeks **2**. 10 × 0,05 + 4 × 0,02 = 0,58 (harga 24 Des 2026).
12. Thinker menghasilkan 2 token teks/detik, padahal ucapan butuh ±3,5 token teks/detik. Apa yang terjadi pada simulasi Thinker–Talker default?
    - A. Audio pertama tetap 234 ms, tetapi audio tersendat karena teks tidak cukup cepat · B. Audio pertama terlambat beberapa detik, lalu lancar · C. Tidak ada efek karena Talker yang menentukan · D. Talker berhenti total
    - Jawaban: indeks **0**. Token teks pertama tetap tiba pada TTFT, tetapi syarat "teks di depan audio" dilanggar; lab mencatat jeda tersendat ±3,39 s.

## 11. Latihan & rancangan kode pendamping

**Latihan 1 — Anggaran token pusat layanan pelanggan berbahasa Indonesia.** Pakai `hitung_token_audio.py`. Skenario: panggilan 6 menit, 12 giliran, pengguna 10 s dan agen 20 s per giliran, instruksi 800 token. (a) Hitung token audio input per giliran dan totalnya untuk `gpt-realtime-2.1`, tanpa dan dengan cache ideal. (b) Bandingkan dengan `gpt-live-1.2` per menit dan `gemini-live-duplex-1`. (c) Tulis satu paragraf: kapan per token lebih murah, kapan per menit lebih murah? Tingkat: [dijalankan] oleh pembaca, CPU, tanpa jaringan. Kunci: rumus \(I_n\) §2.7 dan harga bertanggal §5.5.

**Latihan 2 — RVQ dan bit.** Ubah `rvq_dari_nol.py`: (a) gambar MSE terhadap bit per vektor untuk k ∈ {2, 4, 8, 16} (6 tahap) dalam satu grafik; (b) bandingkan dengan VQ penuh sampai 8 bit; (c) ganti inisialisasi menjadi "titik acak dengan `Rng`" dan amati apakah kasus centroid kembar hilang. Pertanyaan refleksi: mengapa codec memakai banyak codebook kecil, bukan satu codebook besar? Tingkat: [dijalankan], < 5 s CPU.

**Latihan 3 — Desain anggaran latensi.** Rancang agent suara Bahasa Indonesia dengan target p95 ≤ 1.500 ms. Mulai dari tabel Pipecat, lalu putuskan: berantai streaming atau speech-to-speech? Ambang VAD berapa? Di mana server diletakkan (jaringan)? Isi waterfall dengan `lab-latensi-suara`, beri label setiap angka sebagai "bersumber" atau "asumsi". Tingkat: kalkulasi; tanpa kode wajib.

**Rancangan berkas `code/`.**

| Berkas | Tujuan | Antarmuka | Tingkat | Keluaran yang diharapkan |
|---|---|---|---|---|
| `code/hitung_token_audio.py` | laju frame, token/detik, bitrate, token durasi, token teks pembanding, biaya Realtime OpenAI (dengan/ tanpa cache), pembanding per menit | `laju_frame(fs, hop)`, `token_per_detik(f, q)`, `bitrate_bps(f, q, k)`, `token_durasi(f, q, d)`, `token_teks_ucapan(d, kpm, tpk)`, `biaya_realtime_openai(...)`; harga sebagai konstanta bertanggal | [dijalankan] | persis keluaran §4.1 |
| `code/rvq_dari_nol.py` | RVQ dengan k-means dari nol; data dari `Rng` kursus; kurva MSE; VQ penuh vs RVQ | `buat_data(seed, n, sigma, pusat)`, `kmeans(X, k, iters)`, `rvq(X, k, tahap)`, `mse(R)` | [dijalankan] (±1,2 s CPU) | persis keluaran §4.2 (vektor uji `lab-rvq`) |
| `code/realtime_contoh.py` | satu giliran suara lewat OpenAI Realtime API (WebSocket): `session.update`, `input_audio_buffer.append/commit`, `response.create`, menerima `response.output_audio.delta`, mencetak `usage` | `satu_giliran(path_wav, path_out)`; butuh `OPENAI_API_KEY`, `websockets` ≥ 14 | [tidak dijalankan: butuh API berbayar] | berkas PCM 24 kHz + transkrip + `usage` |

Berkas pembantu yang disarankan untuk builder (bukan wajib spesifikasi): `code/lab_vectors.py` (§4.3) untuk membangkitkan ulang vektor uji lab latensi, Thinker–Talker, dan duplex.

**Berkas `project/`.** Modul ini tidak memiliki berkas `project/` (`meta.project` kosong di spesifikasi); proyek `llm_mini` tidak disentuh.

## 12. Video YouTube terverifikasi

Semua video diverifikasi dengan `node tools/yt-verify.mjs` pada 24 Des 2026: `ok` true, `playability` OK, `embeddable` true. Transkrip tidak tersedia dari tool ("caption fetch returned empty"), jadi kecocokan dinilai dari judul, deskripsi, chapter, dan reputasi kanal. Tidak ditemukan video berbahasa Indonesia yang layak untuk topik ini.

| ID | Judul persis | Kanal | Durasi | Tanggal | Bahasa | Bagian | Alasan cocok | Bukti |
|---|---|---|---|---|---|---|---|---|
| BZaWD9QPCME | Cascade vs. speech-to-speech vs. full-duplex voice agents | LiveKit | 1:06 | 2026-10-15 | Inggris | pembuka, `s-berantai-vs-langsung` | kait 1 menit yang memetakan tiga arsitektur | deskripsi: "A cascade chains speech-to-text, an LLM, and text-to-speech…"; 189.140 tayangan |
| MyxgEx4_Moo | Speech LLMs: Models that listen and talk back | Efficient NLP | 12:42 | 2024-11-03 | Inggris | `s-berantai-vs-langsung` | komponen speech LLM: encoder, LLM, length adaptation, vocoder | chapter 0:39 "Limitations of Cascading Models", 1:57 "Components of a Speech LLM", 6:21 "Length Adaptation", 7:59 "Vocoder Model" |
| Xt9S74BHsvc | Residual Vector Quantization for Audio and Speech Embeddings | Efficient NLP | 13:53 | 2024-05-27 | Inggris | `s-codec-rvq`, `lab-rvq` | RVQ dengan contoh EnCodec, termasuk hubungan RVQ dan bitrate | chapter 3:56 "Codebook quantization", 5:04 "Residual vector quantization", 7:54 "RVQ and bitrate in EnCodec"; deskripsi merujuk arXiv 2107.03312 dan 2210.13438 |
| kOD9rMhn4f4 | How far are we from "Her"? | Julia Turc | 21:29 | 2026-07-24 | Inggris | `s-berantai-vs-langsung`, `s-full-duplex` | peta cascade → end-to-end → full-duplex, bedah Moshi dan inner monologue bersama pendiri Kyutai | chapter 01:24 "ChatGPT Standard & LLM-based cascades", 07:38 "Thinking Machines & multi-stream modeling", 09:13 "Moshi & full duplex assistants", 13:24 "Moshi's inner monologue", 17:08 "Tool calling in full duplex models"; 301.807 tayangan |
| PO4EO7kUUQQ | Moshi: a speech-text foundation model for real-time dialogue ( Paper Explained) | Julien Hauret | 40:39 | 2024-10-30 | Inggris | `s-full-duplex`, `s-codec-rvq` | bedah paper Moshi per komponen, urutannya sama dengan §3.1 dan §3.3 | chapter 2:38 "Mimi, neural audio codec", 20:05 "RQ-Transformer, Temporal and Depth transformer", 28:45 "Inner Monologue setup"; deskripsi merujuk arXiv 2410.00037 |
| qGS9Ghnq1RU | Build Hour: GPT-Realtime-2 | OpenAI | 43:00 | 2026-05-13 | Inggris | `s-api-realtime` | sesi resmi tentang cara membangun dengan Realtime API; konsep tetap berlaku walau model kini `gpt-realtime-2.1` | chapter 04:36 "GPT-Realtime-2: three ways to build with voice AI", 05:14 "What's new in GPT-Realtime-2" |

**Cadangan** (lolos verifikasi; prioritas lebih rendah):

| ID | Judul / kanal | Durasi, tanggal | Catatan |
|---|---|---|---|
| 4FFFDMDo6SM | "Neural Audio Compression \| What is Residual Vector Quantization?" / AssemblyAI | 5:20, 2024-12-11 | pengantar singkat codec dan RVQ; chapter 03:17 "RVQ" |
| gTyzGrtjL8Y | "GPT-Live 1.2 is here" / OpenAI | 1:43, 2026-12-18 | pengumuman resmi; materi promosi, bukan penjelasan teknis |
| hyhANozV9Nw | "Realtime voice models \| Voxtral \| ASR & TTS" / Julia Turc | 26:37, 2026-06-22 | chapter 15:24 "Audio tokenization", 20:39 "The Voxtral Codec"; cocok untuk pendalaman tokenisasi audio |

## 13. Referensi

**Paper.**
- [dicek] Zeghidour, N., Luebs, A., Omran, A., Skoglund, J., Tagliasacchi, M. (2021). *SoundStream: An End-to-End Neural Audio Codec.* arXiv:2107.03312. https://arxiv.org/abs/2107.03312 (isi dibaca lewat ar5iv)
- [dicek] Défossez, A., Copet, J., Synnaeve, G., Adi, Y. (2022). *High Fidelity Neural Audio Compression* (EnCodec). arXiv:2210.13438. https://arxiv.org/abs/2210.13438 (abstrak; angka EnCodec dari config resmi)
- [dicek] Défossez, A., Mazaré, L., Orsini, M., Royer, A., Pérez, P., Jégou, H., Grave, E., Zeghidour, N. (2024). *Moshi: a speech-text foundation model for real-time dialogue.* arXiv:2410.00037 (v1 17 Sep 2024; v2 2 Okt 2024). https://arxiv.org/abs/2410.00037
- [dicek] Radford, A., Kim, J. W., Xu, T., Brockman, G., McLeavey, C., Sutskever, I. (2022). *Robust Speech Recognition via Large-Scale Weak Supervision* (Whisper). arXiv:2212.04356. https://arxiv.org/abs/2212.04356
- [dicek] Xu, J., Guo, Z., He, J., Hu, H., He, T., Bai, S., Chen, K., Wang, J., Fan, Y., Dang, K., Zhang, B., Wang, X., Chu, Y., Lin, J. (2025). *Qwen2.5-Omni Technical Report.* arXiv:2503.20215. https://arxiv.org/abs/2503.20215
- [dicek] Qwen Team (2025). *Qwen3-Omni Technical Report.* arXiv:2509.17765. https://arxiv.org/abs/2509.17765
- [dicek, abstrak] Qwen Team (2026). *Qwen3.5-Omni Technical Report.* arXiv:2604.15804. https://arxiv.org/abs/2604.15804
- [dicek, abstrak] *MiniCPM-o 4.5: Towards Real-Time Full-Duplex Omni-Modal Interaction* (2026). arXiv:2604.27393. https://arxiv.org/abs/2604.27393
- [dicek, abstrak] *DuplexOmni: Real-Time Listening, Seeing, Thinking, and Speaking for Full-Duplex Interaction* (2026). arXiv:2606.09186. https://arxiv.org/abs/2606.09186
- Stivers, T., Enfield, N. J., Brown, P., dkk. (2009). *Universals and cultural variation in turn-taking in conversation.* PNAS. (Tidak dibuka; angka 230 ms dikutip dari paper Moshi.)

**Dokumentasi vendor (semua dibuka 24 Des 2026).**
- [dicek] OpenAI, Cost optimization (GPT-Live dan Realtime API costs): https://developers.openai.com/api/docs/guides/voice-latency-cost.md
- [dicek] OpenAI, Pricing: https://developers.openai.com/api/docs/pricing.md
- [dicek] OpenAI, model `gpt-realtime-2.1`: https://developers.openai.com/api/docs/models/gpt-realtime-2.1.md ; model `gpt-live-1.2`: https://developers.openai.com/api/docs/models/gpt-live-1.2.md
- [dicek] OpenAI, Realtime conversations: https://developers.openai.com/api/docs/guides/realtime-conversations.md ; VAD: https://developers.openai.com/api/docs/guides/realtime-vad.md ; WebSockets: https://developers.openai.com/api/docs/guides/voice-websockets.md
- [dicek] OpenAI, Realtime server events (referensi): https://developers.openai.com/api/reference/resources/realtime/server-events.md
- [dicek] OpenAI, Getting started with GPT-Live: https://developers.openai.com/api/docs/guides/live.md
- [dicek] OpenAI, Changelog: https://developers.openai.com/api/docs/changelog.md
- [dicek] Google, Models: https://ai.google.dev/gemini-api/docs/models (dialihkan ke aistudio.google.com/docs/models.md); Live API overview: https://aistudio.google.com/docs/live-api
- [dicek] Google, `gemini-live-duplex-1`: https://aistudio.google.com/docs/models/gemini-live-duplex-1 ; `gemini-live-1`: https://aistudio.google.com/docs/models/gemini-live-1
- [dicek] Google, Pricing: https://ai.google.dev/gemini-api/docs/pricing ; Audio understanding: https://aistudio.google.com/docs/audio
- [dicek] Daily/Pipecat, *Voice AI & Voice Agents — An Illustrated Primer* (dokumen hidup tanpa tanggal): https://voiceaiandvoiceagents.com/

**Config, kartu model, dan kode.**
- [dicek] `config.json`: https://huggingface.co/kyutai/mimi , https://huggingface.co/facebook/encodec_24khz , https://huggingface.co/descript/dac_44khz , https://huggingface.co/Qwen/Qwen3-Omni-30B-A3B-Instruct
- [dicek] Metadata API Hugging Face (`/api/models/<repo>`): `kyutai/moshiko-pytorch-bf16`, `Qwen/Qwen2.5-Omni-7B`, `openbmb/MiniCPM-o-4_5`, `google/gemma-4-E4B-it`, `sesame/csm-1b`, `stepfun-ai/Step-Audio-2-mini`, `moonshotai/Kimi-Audio-7B-Instruct`, `mistralai/Voxtral-Mini-3B-2507`, `nvidia/personaplex-7b-v1`
- [dicek] Kartu model: https://huggingface.co/nvidia/NVIDIA-NemotronLabs-VoiceChat-11B ; https://huggingface.co/fishaudio/realtime1-mini-thinker
- [dicek] websockets (asyncio client): https://websockets.readthedocs.io/en/stable/reference/asyncio/client.html
- [dicek, introspeksi] transformers 5.27.1 di venv kursus: `MimiConfig`, `MimiModel.encode/decode`, `EncodecConfig`, `EncodecModel.encode`.
- Petunjuk (bukan sumber): AI Voice `research/R15-speech-llm-s2s.md`, `R12-vocoder-codec.md`, `R19-voice-agent-industri.md`, `_swarm/FACTS.md`; pramuka S1 §9 butir 12 dan S2 §5b; R06 §5.1 kursus ini (token per kata).

**Cara membaca paper terpenting.**
- **SoundStream (2021).** Baca §III-A–C (encoder, decoder, RVQ) dan Algorithm 1 dulu; contoh konkret "6000 bps, 75 frame, 80 bit, 2⁸⁰" ada di bagian RVQ dan adalah inti G2. Lewati detail diskriminator kecuali tertarik GAN. Bagian quantizer dropout menjelaskan mengapa satu model bisa 3–18 kbps.
- **Moshi (2024).** Mulai dari abstrak dan pengantar (tiga masalah pipeline, 160/200/230 ms), lalu §3.3 (Mimi: stride, 12,5 Hz, split RVQ, 1,1 kbps), §3.4 (RQ-Transformer, acoustic delay, multi-stream, inner monologue dengan PAD/EPAD dan "about 65%"). Tabel hyperparameter memberi angka G5 dan §3.3. Evaluasi boleh dibaca sekilas.
- **Qwen3-Omni (2025).** §2.1 (daftar perubahan dari Qwen2.5-Omni: MoE, decoupling teks, multi-codebook), §2.4 (Talker + MTP + Code2Wav), §2.5 beserta Tabel 1–2 (uraian 234 ms dan konkurensi). Inilah bahan `lab-thinker-talker`.
- **Qwen2.5-Omni (2025).** Abstrak dan §2.3 untuk alasan Talker butuh hidden state **dan** token teks; §2.4 untuk empat sumber latensi dan DiT jendela 4 blok.

## 14. Glosarium modul

**Istilah milik modul (meta.terms):**
- **Speech tokenizer**: komponen yang mengubah gelombang suara menjadi deretan token diskret (biasanya encoder codec + quantizer), analog tokenizer teks; jumlah tokennya sebanding durasi.
- **Codec audio neural**: autoencoder terlatih (encoder → kuantisasi → decoder) yang memampatkan audio menjadi indeks codebook dan membangunnya kembali; contoh SoundStream, EnCodec, Mimi.
- **Residual vector quantization**: kuantisasi bertingkat; tiap tahap memilih vektor codebook terdekat untuk **sisa** kesalahan tahap sebelumnya, sehingga bit bisa ditambah atau dibuang per tahap.
- **Token semantik**: token audio yang terutama membawa isi linguistik (apa yang dikatakan); pada Mimi, lapis RVQ pertama yang didistilasi dari WavLM.
- **Token akustik**: token audio yang membawa detail bunyi (timbre, prosodi halus, kanal rekaman); pada Mimi, lapis RVQ 2 dan seterusnya.
- **Speech LLM**: LLM yang menerima dan/atau menghasilkan suara, baik lewat frame encoder kontinu maupun token codec diskret.
- **Pipeline berantai**: susunan ASR → LLM → TTS yang terpisah; antar-komponen hanya meneruskan teks.
- **Speech-to-speech**: model yang memetakan suara masuk langsung ke token suara keluar tanpa TTS terpisah.
- **Thinker–Talker**: desain omni dengan Thinker (LLM yang bernalar dan menulis teks) dan Talker (decoder autoregresif yang mengubah teks, dan pada Qwen2.5-Omni juga hidden state Thinker, menjadi token codec secara streaming).
- **Full-duplex**: mode percakapan ketika model mendengar dan berbicara sekaligus; masukan pengguna dikonsumsi di setiap langkah waktu dan diam juga keluaran.
- **Interupsi**: pengguna mulai bicara saat model masih bicara; pada half-duplex ditangani aturan VAD (barge-in), pada full-duplex diputuskan model.
- **Time-to-first-audio**: waktu dari akhir ucapan pengguna sampai suara pertama jawaban terdengar; padanan voice-to-voice latency.
- **Model omni**: satu model yang menerima beberapa modalitas (teks, gambar, audio, video) dan menghasilkan lebih dari teks, minimal teks + suara.

**Istilah tambahan (tidak dimiliki modul lain):**
- **Frame audio**: potongan sinyal dengan panjang tetap (Mimi 80 ms = 1.920 sampel pada 24 kHz) yang menjadi satu langkah token.
- **Codebook**: tabel vektor yang bisa dipilih quantizer; ukurannya \(K\) menentukan bit per indeks \(\log_2 K\).
- **Bitrate**: bit per detik suatu representasi; untuk RVQ \(f \times Q \times \log_2 K\).
- **Quantizer dropout**: training dengan jumlah tahap RVQ acak agar satu codec bekerja pada banyak bitrate.
- **Kode mati**: entri codebook yang tidak pernah terpilih, misalnya karena centroid awal kembar.
- **RQ-Transformer**: faktorisasi dua tingkat: Transformer besar per langkah waktu, Transformer kecil (Depth) per codebook di dalam langkah.
- **Acoustic delay**: pergeseran token akustik beberapa langkah di belakang token semantik (Moshi τ = 1 atau 2).
- **Inner monologue**: aliran teks Moshi yang diselaraskan waktu dan diprediksi sebagai awalan token audio.
- **PAD / EPAD**: token pengisi pada aliran teks Moshi, dan penanda akhir pengisian tepat sebelum kata baru.
- **Half-duplex**: hanya satu pihak bicara pada satu waktu; giliran diputuskan aturan seperti VAD.
- **VAD (voice activity detection)**: detektor ada tidaknya ucapan; pada API real-time dipakai untuk menutup giliran dan memicu respons.
- **Endpointing**: keputusan bahwa pengguna sudah selesai bicara; salah satu penyumbang latensi terbesar.
- **Barge-in**: pengguna menyela dan sistem half-duplex menghentikan respons.
- **Backchannel**: respons pendek pendengar ("mhm", "iya") tanpa mengambil giliran.
- **Code2Wav**: decoder ConvNet kausal Qwen3-Omni yang mengubah kode multi-codebook menjadi gelombang frame demi frame.
- **Delegasi suara**: pola GPT-Live: model percakapan menyerahkan reasoning dan tool ke backend, lalu menyampaikan hasilnya.

## 15. Catatan ketidakpastian & koreksi

**Belum terverifikasi atau bertentangan.**
1. **Laju token Gemini.** Dokumentasi audio: 32 token/detik (1.920/menit). Harga Live (`gemini-live-1`, `gemini-4-live`) menyamakan $3,00/1 juta dengan $0,005/menit (≈ 27,8 token/s) dan $12,00/1 juta dengan $0,018/menit (25 token/s). Halaman mana yang berlaku untuk Live tidak dijelaskan; tampilkan keduanya dengan catatan (temuan yang sama di AI Voice).
2. **Codebook Qwen3-Omni.** Config Code2Wav: `semantic_codebook_size` 4096 dan `codebook_size` 2048, sedangkan vocabulary Talker 3072 dan code predictor 2048. Hubungan persisnya tidak dijelaskan paper, jadi bitrate Qwen3-Omni tidak dihitung. Arti `accept_hidden_layer` 24 juga tafsiran.
3. **Tanggal rilis `gemini-live-1`, `gemini-live-duplex-1`, `gemini-4-live`** tidak tercantum di halaman yang dibuka; yang pasti hanya statusnya per 24 Des 2026 (GA / v1beta / GA). `gemini-3.8-live` yang dicatat AI Voice (19 Des) tidak muncul di bagian "Choosing a Live model", tetapi halaman harga (dibuka ulang 24 Des 2026) masih memuat bagian "Gemini 3.8 Live, Gemini 3.8 Live Extended Thinking, and Gemini 3.1 Flash Live Preview"; status GA/preview/deprecated-nya tidak dicek.
4. **Arsitektur GPT-Realtime, GPT-Live, dan Gemini Live tidak diungkap.** Semua perbandingan dengan Moshi atau Thinker–Talker adalah spekulasi dan harus dilabeli begitu.
5. **Angka 230 ms** berasal dari Stivers dkk. (2009) lewat paper Moshi; PNAS asli tidak dibuka.
6. **Klaim vendor tanpa kondisi**: "~450 ms response" (kartu NVIDIA VoiceChat), "as low as 500 ms" (Pipecat). Jangan dibandingkan langsung dengan angka teoretis Qwen3-Omni/Moshi.
7. **DuplexOmni**: afiliasi penulis, lisensi, dan ketersediaan bobot belum dicek (hanya abstrak).
8. **Qwen3.5-Omni**: pencarian API Hugging Face "Qwen3.5-Omni" hanya menemukan repo komunitas, bukan repo resmi `Qwen/`. Pencarian kosong bukan bukti mutlak; tulis "tidak ditemukan per 24 Des 2026".
9. **Fish Audio `realtime1-mini-atd`**: arti "atd" dan klaim pramuka "layanan hosted memakai lapisan suara proprietary" belum dicek.
10. **`turn_detection: None`** pada sesi percakapan OpenAI belum diuji (kode tidak dijalankan); dokumentasi hanya menyatakan VAD "optional and can be turned off".
11. **Parameter lab yang ilustratif**: deteksi VAD 240 ms pada mode half-duplex `lab-duplex-3d`, laju bicara 150 kata/menit, dan asumsi skenario 10 menit (20 giliran, 12 s/18 s, teks asisten 63 token per giliran) adalah contoh, bukan angka sumber.
12. **Cache ideal** pada hitungan biaya adalah batas bawah; dokumentasi OpenAI menyebut caching "best-effort and not guaranteed".
13. Dokumentasi biaya OpenAI memakai contoh backend `gpt-5.6-luna`, sedangkan FACTS mencatat tier "GPT-6 Luna". Ini hanya contoh di dokumen; tidak dipakai di catatan ini.
14. **Voxtral 3** sebagai contoh pipeline berantai (§2.3) hanya bersumber dari AI Voice R01/R15 ("cascade streaming", 21 Okt 2026). Sumber primer Mistral tidak dibuka saat verifikasi; nama produk persis ("Voxtral 3 SDK" pada draf awal) belum terverifikasi.
15. Jumlah parameter Temporal Transformer (6.576.930.816) dan Depth Transformer (77.070.336 per set) di §3.3 berasal dari AI Voice (header safetensors) dan tidak dihitung ulang saat verifikasi. Total checkpoint 7.687.729.152 sudah dicek ke API HF.

**Koreksi terhadap spesifikasi.**
- Butir hitungan wajib "token per frame setelah trik penundaan" berpotensi menyesatkan. Delay pattern atau RQ-Transformer **tidak mengurangi token per detik** (\(f \times Q\)); yang berkurang adalah jumlah langkah berurutan model besar (\(f\) per detik, plus \(Q-1\) langkah ekor pada delay pattern). Lab dan prosa wajib memisahkan "token per detik" dari "langkah per detik" (§2.1).
- Outline `s-api-realtime` menyebut "harga token audio". Per Desember 2026 ada dua model harga: per token (OpenAI Realtime, Gemini Live 1 / 4 Live) dan **per menit** (GPT-Live, Gemini Live Duplex 1). Keduanya harus diajarkan.
- Miskonsepsi "semua model omni bisa disela" sebaiknya diajarkan dengan tiga tingkat (turn-based, half-duplex + barge-in, full-duplex), bukan dua.

**Koreksi terhadap catatan pramuka dan AI Voice.**
- Pramuka S2 §5b menulis MiniCPM-o 4.5 "9,37B param": metadata safetensors 9.371.787.666, sedangkan abstrak menulis "a total of 9B parameters". Keduanya konsisten; pakai "9B (9,37 miliar di checkpoint)".
- Pramuka S1 §9 butir 12 "Gemini Live Duplex 1" terkonfirmasi sebagai `gemini-live-duplex-1` (v1beta).
- AI Voice R15 §14 butir 3 ragu antara "250 frames (20 seconds)" dan 10 detik untuk konteks Transformer Mimi. Paper menulis "the context of Transformers is limited to 10s (250 frames before the last downsampling layer of the encoder…)", jadi 10 detik pada 25 Hz.
- AI Voice R15 mencatat lanskap Google "Gemini 3.8 Live, Gemini 4 Live, `gemini-live-1`". Per 24 Des 2026 dokumentasi menonjolkan `gemini-live-1` (GA), `gemini-live-duplex-1` (v1beta), `gemini-4-live` (GA), dan `gemini-4-live-translate`.

**Koreksi dari build dan review M35 (26 Des 2026).**
- Kasus kode mati (8 titik, k = 2, tahap 3): riset menulis "satu entri codebook tidak pernah terpilih". Keluaran `rvq_dari_nol.py` memberi idx [1,0,0,0,1,0,0,0], jadi kedua entri terpilih; keduanya bernilai (0, 0) dengan selisih ±1e-17 dari pembulatan float. Halaman memakai definisi "tidak terpilih atau kembar".
- DAC 44,1 kHz: `DacConfig.frame_rate` = `math.ceil(fs / prod(upsampling_ratios))` = 87, bukan 86,1328 (introspeksi transformers 5.27.1 oleh builder). Riset hanya mengutip AI Voice.
- Token per kata: listing memakai 1,23, sedangkan kode dan lab memakai 1,234 sesuai catatan riset sendiri. Token teks bahasa Inggris untuk 10 menit menjadi 1.851, bukan 1.845.
- Fungsi biaya di halaman memisahkan harga cached audio dan teks (gpt-realtime-2.1-mini: $0,30 / $0,06). Keluaran tetap $3,5741 / $0,6149 / $1,0962.
- Introspeksi venv 26 Des 2026: `MimiConfig` default `num_semantic_quantizers = 1` dan `sliding_window = 250`. Signature `websockets.asyncio.client.connect` dicek pada websockets 17.4, yang hanya dipasang di scratch builder; venv bersama tidak memuat websockets.
- Warna teks batin di lab duplex: kuning (MEDIA-PLAN §2, token dan teks = kuning), bukan hijau seperti §7.3. Bila reaksi atau ambang VAD diubah, durasi jawaban model dipertahankan (giliran 33, sela 23, backchannel 16 frame); semua vektor uji §7 tetap identik.
- Butir 14 (Voxtral 3 sebagai contoh pipeline berantai) tidak dipakai. Tabel hanya menyebut Pipecat dan LiveKit Agents.
- Review (75 fakta, 2 salah): (1) lede "satu detik ucapan menjadi 100 token codec Mimi" keliru satuan. `MimiModel.encode` pada klip 1 detik memberi kode (1, 8, 13) = 13 frame = 104 token; kini ditulis sebagai laju: "100 token codec Mimi per detik, atau 600 token EnCodec 6 kbps per detik". (2) Miskonsepsi "token audio 3–200 kali token teks" menjadi "±3 sampai ratusan kali", karena EnCodec 24 kbps = 2.400 token/detik (±585–778× teks). Lima label klaim resmi ditambah (VAD OpenAI Realtime, butir Tertutup, delegasi GPT-Live, meteran thinking Gemini Live Duplex, batas v1beta/bahasa Inggris).

### Log verifikasi (24 December 2026)

Verifikator independen. Lint lolos sebelum dan sesudah perbaikan. Cakupan terhadap spesifikasi lengkap: lima lab dengan algoritma dan minimal 3 vektor uji, G1–G6, 13 istilah `meta.terms`, `meta.fns` kosong (kartu `kind: 'api'` opsional ada), Deliverable riset 1–6, empat penurunan wajib, empat miskonsepsi wajib. Setiap baris di bawah bisa menggabungkan beberapa angka dari satu sumber.

| # | Klaim | Vonis | Sumber (dibuka 24 Des 2026) | Perubahan |
|---|---|---|---|---|
| 1 | Ucapan bahasa Inggris ±3–4 token teks/detik | benar | arXiv 2410.00037 (HTML) | — |
| 2 | Mimi: 12,5 Hz, stride (4, 5, 6, 8) + stride 2, Q = 8, N = 2048, 1,1 kbps, proyeksi 512 → 256, konteks 10 s/250 frame, quantizer dropout | benar | paper Moshi §3.3; `config.json` kyutai/mimi | — |
| 3 | Moshi 160 ms teoretis, 200 ms praktik; 230 ms rata-rata 10 bahasa (Stivers dkk. 2009) | benar | abstrak dan pengantar paper Moshi | — |
| 4 | PAD ±65%; bobot loss PAD −50%; delay teks–audio 2 s untuk TTS/ASR | benar | paper Moshi §3.4.4 dan §4 | — |
| 5 | Pretraining 7 juta jam; Fisher 2.000 jam | benar | paper Moshi §4 | — |
| 6 | Temporal 32 lapis, d 4096, MLP 11264, 32 head, konteks 3000 langkah; Depth 6 lapis, d 1024, 16 head; Helium 2,1T token | benar | Tabel 1 paper Moshi | — |
| 7 | Acoustic delay τ = 1 | benar, kurang lengkap | paper Moshi §5.3: pretrain delay 2, fine-tune delay 1 → 160 ms | §2.5 diperjelas |
| 8 | Moshi arXiv v1 17 Sep 2024, v2 2 Okt 2024; repo 11 Sep 2024; CC-BY-4.0; 7.687.729.152 parameter | benar | arxiv.org/abs/2410.00037; API HF | — |
| 9 | SoundStream: 6.000 bps, stride 320, 75 frame, 80 bit, 2⁸⁰ "unfeasible"; 3–18 kbps "negligible quality loss" | benar | arXiv 2107.03312 (HTML) | — |
| 10 | Qwen3-Omni Tabel 1: AuT 650M, SigLIP2-So400M 540M, Thinker 30B-A3B, Talker 3B-A0.3B, MTP 80M, Code2Wav 200M | benar | arXiv 2509.17765 | — |
| 11 | Qwen3-Omni Tabel 2: 72 + 88 + 57 + 14 + 3 = 234 ms; 728 / 1.172 ms; video 547 / 1.517 / 2.284 ms; TPS 75/63/53 dan 140/125/110; RTF 0,47/0,56/0,66; vLLM; cold start | benar | arXiv 2509.17765 | — |
| 12 | Qwen3-Omni: AuT 20 juta jam, kode 12,5 Hz, Apache 2.0, arXiv 22 Sep 2025, repo 20 Sep 2025, 35.259.818.545 parameter | benar | paper; API HF | — |
| 13 | Config Qwen3-Omni: `num_code_groups` 16, vocab Talker 3072, code predictor 2048, Code2Wav 16 × 2048, semantik 4096, upsample [8, 5, 4, 3] × [2, 2], `sliding_window` 72, `accept_hidden_layer` 24, `position_id_per_seconds` 13, `output_dim` 2048 | benar | `config.json` HF | — |
| 14 | Qwen2.5-Omni: DiT 4 blok (lookback 2, lookahead 1), ±40 ms per vektor, Mel 128 / 25 ms / 10 ms, Whisper-large-v3, `qwen-tts-tokenizer`; arXiv 26 Mar 2025; lisensi HF "other" dengan `license_name` apache-2.0; 10.732.225.440 parameter | benar | arXiv 2503.20215; API HF | — |
| 15 | Qwen3.5-Omni: ratusan miliar parameter, 256k, >100 juta jam, Hybrid Attention MoE, ARIA; v1 17 Apr, v2 21 Apr 2026 | benar | arxiv.org/abs/2604.15804 | — |
| 16 | MiniCPM-o 4.5: 9B, simultan, < 12 GB, Omni-Flow, arXiv 30 Apr 2026; repo 3 Feb 2026, Apache-2.0, 9.371.787.666 parameter | benar | arXiv abs 2604.27393; API HF | — |
| 17 | DuplexOmni: 8 Jun 2026; interaction layer + thinking layer asinkron | benar | arXiv abs 2606.09186 | — |
| 18 | Realtime: pengguna 1 token/100 ms, asisten 1 token/50 ms; seluruh percakapan dikirim ulang; contoh 110 + 65 = 175 token; cache best-effort; `retention_ratio`, `token_limits.post_instructions` | benar | voice-latency-cost.md | — |
| 19 | Harga `gpt-realtime-2.1` (audio 32/64/0,40; teks 4/24/0,40; gambar 5/–/0,50), `-mini` (10/20/0,30; 0,60/2,40/0,06), `gpt-realtime-2` sama, `gpt-realtime-1.5` teks out 16 | benar | pricing.md; halaman model | — |
| 20 | `gpt-realtime-2.1`: teks/audio/gambar → teks/audio, konteks 128.000, keluaran 32.000, reasoning effort bisa diatur | benar | models/gpt-realtime-2.1.md | — |
| 21 | `gpt-live-1.2`: $0,05 / $0,07 (termasuk $0,02 video) / $0,02 standby per menit, ditagih per detik; 15 s WebRTC dikreditkan; speech eagerness | benar | pricing.md; voice-latency-cost.md; models/gpt-live-1.2.md | nilai `speech_eagerness` ditambahkan di §2.5 |
| 22 | `gpt-6.3-astra` audio $8,00/1 juta; ±600 token konteks/menit; 20 token/s sudah termasuk pengali 2× | benar | pricing.md | — |
| 23 | VAD contoh (0,5 / 300 / 500 / true / true), optional; sesi maks 60 menit; potongan `append` ≤ 15 MB; `voice` tidak bisa diganti setelah model menjawab dengan audio | benar | realtime-vad.md; realtime-conversations.md | — |
| 24 | Changelog: GA 28 Agu 2025; `gpt-realtime-mini` 6 Okt 2025; 1.5 23 Feb 2026; 2 + translate + whisper 7 Mei 2026; Beta dihapus 12 Mei 2026; 2.1 6 Jul 2026; GPT-Live-1 GA 10 Sep 2026; 1.1 19 Nov 2026; 1.2 18 Des 2026 (sepuluh suara baru) | benar | changelog.md | — |
| 25 | `gemini-live-1`: audio $3,00 ≈ $0,005/menit masuk, $12,00 ≈ $0,018/menit keluar; teks 0,75/4,50; caching implisit saja (diskon 95%); 131.072 / 65.536 token; 70+ bahasa | benar | aistudio pricing.md; models/gemini-live-1.md | — |
| 26 | `gemini-live-duplex-1`: v1beta; $0,09 / $0,105 / $0,02 per menit; thinking 1,50 / 7,50; contoh 10 menit $0,90; keepalive 100–500 ms; idle 60 s; PCM 16 kHz masuk, 24 kHz keluar; WebRTC tanpa percakapan minimum 15 s; dioptimalkan untuk Inggris | benar | models/gemini-live-duplex-1.md; live-api.md | — |
| 27 | `gemini-4-live`: GA, `BidiGenerateContent`, audio $3,00 / $12,00 (≈ $0,005 / $0,018 per menit) | benar | pricing.md; live-api.md | — |
| 28 | Gemini audio 32 token/s, 1.920/menit, maks 9,5 jam | benar | aistudio audio.md | — |
| 29 | Tabel Pipecat 1.293 ms; "about 1,200 ms"; "500ms is typical"; 1.500 ms target; "as low as 500 ms" | benar | voiceaiandvoiceagents.com | — |
| 30 | NVIDIA VoiceChat 11B: openmdw-1.1, "~450 ms", fast conformer + Nemotron Nano V2 9B + decoder TTS, kanal tool terpisah; repo 29 Jul 2026 | benar | kartu model; API HF | — |
| 31 | Fish Audio realtime1-mini-thinker "turunan Qwen3-Omni-30B-A3B-Captioner" | **salah sebagian**: `base_model` di kartu = Qwen3.5-35B-A3B **dan** Qwen3-Omni-30B-A3B-Captioner; repo 11 Des 2026, lisensi Fish Audio Community 1.1, 36.169.431.552 parameter benar | API HF | §5.4 dan sidecar `tabel_omni` diperbaiki |
| 32 | Gemma 4 E4B-it: repo 2 Mar 2026, apache-2.0, any-to-any; Voxtral-Mini-3B-2507 (sidecar): repo 1 Jul 2025, apache-2.0 | benar | API HF | — |
| 33 | transformers 5.27.1: signature `MimiModel.encode/decode`, `EncodecModel.encode`; default `MimiConfig` (32 × 2048, 12,5 Hz, 1920, [8, 6, 5, 4], 8 lapis, 8 head, MLP 2048, LayerScale 0,01) dan `EncodecConfig`; Mimi acak 79.308.609 parameter + 16.842.987 buffer | benar | introspeksi venv (numpy 2.5.5, torch 2.16.0+cpu) | — |
| 34 | Config EnCodec 24 kHz ([8, 5, 4, 2], 1,5–24 kbps, 1024, dim 128) dan DAC 44,1 kHz (hop 512, 9 × 1024) | benar | `config.json` HF | — |
| 35 | Token per kata o200k: Inggris 1,234, Indonesia 1,642 | benar | research/R06-tokenisasi.md §5.1 | catatan 1,23 vs 1,234 di §4.1 |
| 36 | Hitung ulang Python: biaya 10 menit ($3,57412 / $0,614908; mini $1,0962), 8 vektor uji Thinker–Talker dan `ready[1..5]`, RVQ (lima titik + MSE k = 4), Pipecat 1.293 (114 / 89), 2⁸⁰, DAC 86,1328 Hz / 7.751,95 bps, rasio vektor uji token | cocok | `.work/scratch/verifikasi-M35/cek_angka.py` | — |
| 37 | Listing `hitung_token_audio.py` menghasilkan `usd` 4 desimal | salah (listing tidak membulatkan; keluaran berasal dari skrip lengkap) | eksekusi ulang | `round(…, 4)` ditambahkan; catatan "listing diringkas" di §4.1 dan §4.2 |
| 38 | Enam video utama + tiga cadangan: ID, judul, kanal, durasi, tanggal, tayangan | benar | `tools/yt-verify.mjs` (ok, playability OK, embeddable) | — |
| 39 | "Voxtral 3 SDK" sebagai contoh pipeline berantai | tidak bisa diverifikasi | hanya AI Voice R01/R15 (petunjuk) | diperlunak di §2.3; §15 butir 14 |

Tidak dicek ulang (di luar anggaran): rincian Whisper (pra-2025, dari paper), versi websockets 17.x, baris sidecar `tabel_omni` lain yang tidak disebut di tabel ini, serta angka AI Voice yang sudah diberi label sumbernya (§15 butir 15).

### Fakta lintas modul
- OpenAI Realtime API menagih audio pengguna 1 token per 100 ms dan audio asisten 1 token per 50 ms, dan seluruh percakapan dikirim ulang ke model untuk setiap Response — developers.openai.com/api/docs/guides/voice-latency-cost.md, 2026-12-24
- `gpt-realtime-2.1` (rilis 2026-07-06): audio $32 input / $64 output / $0,40 cached per 1 juta token; teks $4 / $24 / $0,40; konteks 128.000, keluaran maks 32.000 — model page + changelog OpenAI, 2026-12-24
- `gpt-live-1.2` (rilis 2026-12-18): full-duplex dengan delegasi ke backend dan video langsung; $0,05/menit aktif, $0,07 dengan video, $0,02 standby, backend ditagih terpisah; GPT-Live-1 GA 2026-09-10 — pricing + changelog OpenAI, 2026-12-24
- OpenAI Realtime API GA 2025-08-28; antarmuka Beta dihapus 2026-05-12 — changelog OpenAI, 2026-12-24
- Lini Live Google per 24 Des 2026: `gemini-live-1` (GA, turn-based, audio $3,00/1 juta ≈ $0,005/menit masuk dan $12,00/1 juta ≈ $0,018/menit keluar), `gemini-live-duplex-1` (v1beta, full-duplex, $0,09/menit + thinking token), `gemini-4-live` (GA), `gemini-4-live-translate` — aistudio.google.com/docs/live-api + ai.google.dev/gemini-api/docs/pricing, 2026-12-24
- Gemini (pemahaman audio) menghitung 32 token per detik audio (1.920 per menit), maksimal 9,5 jam per prompt — aistudio.google.com/docs/audio, 2026-12-24
- Audio understanding `gpt-6.3-astra`: audio input $8,00 per 1 juta token, ±600 token konteks per menit, ditagih 20 token per detik — developers.openai.com/api/docs/pricing.md, 2026-12-24
- Mimi (codec Moshi): 24 kHz, 12,5 frame/detik (hop 1.920), codebook 2.048; Moshi memakai 8 codebook = 1,1 kbps; `MimiConfig` transformers 5.27.1 default `num_quantizers` 32 — arXiv 2410.00037 + introspeksi, 2026-12-24
- EnCodec 24 kHz: 75 frame/detik (hop 320), codebook 1.024; `target_bandwidths` 1,5/3/6/12/24 kbps = 2/4/8/16/32 codebook — config facebook/encodec_24khz, 2026-12-24
- Moshi: latensi teoretis 160 ms, 200 ms dalam praktik; rata-rata jeda antar-giliran manusia 230 ms (Stivers dkk. 2009, via paper Moshi); ucapan bahasa Inggris setara ±3–4 token teks per detik — arXiv 2410.00037, 2026-12-24
- Qwen3-Omni-30B-A3B: latensi paket pertama teoretis 234 ms audio (72 + 88 + 57 + 14 + 3) dan 547 ms video pada 1 konkurensi; 728 / 1.172 ms pada 4 / 6 konkurensi — arXiv 2509.17765 Tabel 2, 2026-12-24
- Tabel latensi voice-to-voice Pipecat/Daily berjumlah 1.293 ms (transkripsi + endpointing 300, LLM TTFB 650); primer menyebut 500 ms "typical" dan 1.500 ms sebagai target — voiceaiandvoiceagents.com, 2026-12-24
- Qwen3.5-Omni (arXiv 2604.15804, 17 Apr 2026): ratusan miliar parameter, konteks 256k, Hybrid Attention MoE untuk Thinker dan Talker; repo bobot resmi tidak ditemukan di Hugging Face — arxiv.org + API HF, 2026-12-24
