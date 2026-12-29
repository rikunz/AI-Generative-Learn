# R45 — Ekonomi LLM & Memilih Model
> Riset swarm • Tanggal: 2026-12-24 • Modul: modules/m45-ekonomi-model/ • Status: final

## 0. Ringkasan untuk builder

1. **Tiga satuan, tiga pertanyaan.** Harga per token menjawab "berapa tarifnya", biaya per permintaan menjawab "berapa tagihan satu panggilan", biaya per tugas menjawab "berapa ongkos satu hasil yang benar". Keputusan bisnis memakai yang ketiga. Semua lab memakai rumus yang sama: \(B = n_{\text{baru}}h_{\text{in}} + n_{\text{cache}}h_{\text{cache}} + n_{\text{tulis}}h_{\text{tulis}} + (n_{\text{think}}+n_{\text{jawab}})h_{\text{out}}\), dengan tarif yang melompat bila total input melewati ambang.
2. **Snapshot harga 24 Des 2026 (USD per 1 juta token, input/output, dibuka ulang dari halaman resmi):** GPT-6.3 Astra 8/40, GPT-6.2 Sol 2/10, GPT-6.1 Terra 1/5, GPT-6 Luna 0,10/0,50; Claude Fable 5.2 8/40, Opus 5.6 4/20, Sonnet 5.6 2/10, Haiku 5.5 0,10/0,50 (≤ 100 ribu token prompt); Gemini Carbon 4/20, Neon 3/15, Helium 1,50/7,50; DeepSeek `deepseek-flash` 0,30/1,20 (peak) atau 0,15/0,60 (off-peak); Grok 4.7 2/6. Semuanya di sidecar `harga_snapshot` lengkap dengan cache, tulis cache, ambang, batch, dan mode cepat.
3. **Output lima kali input** di OpenAI, Anthropic, dan Google (rasio persis 5,00 untuk 12 model di snapshot); DeepSeek Flash 4×, DeepSeek V4 Pro dan Grok 4.7 3×. Baca cache berkisar 2% (DeepSeek Flash, 0,006/0,30; Fable 5.2 2,5%) sampai 25% (Grok 4.7) dari harga input.
4. **Aha pertama: yang mahal biasanya token keluaran dan thinking, bukan masukan.** Contoh agen dengan 50 ribu token konteks (90% cache), 8 ribu thinking, 1 ribu jawaban di Opus 5.6: total $0,209, dan $0,18 (86%) di antaranya token keluaran. Ketiga vendor menyatakan resmi bahwa thinking ditagih sebagai output, walau tidak terlihat.
5. **Aha kedua: tebing harga.** OpenAI: bila input > 272.000 token (termasuk cached), *semua* token request ditagih tarif Long (Astra $8/$40 → $16/$60). xAI Grok 4.7: prompt ≥ 200.000 token → semua token 2×. Claude Haiku 5.5: prompt > 100.000 token → 5×. Claude lain (4.6 ke atas) dan Gemini 4 **tidak** punya tebing lagi. Contoh: 272.000 → 272.001 token di Astra (effort medium) melompat dari $2,376 ke $4,652; memangkas konteks dari 280 ribu ke 270 ribu token menghemat 50,6%.
6. **Biaya per tugas = biaya per percobaan ÷ peluang berhasil** (deret geometri). Model murah yang hanya berhasil 30% bisa lebih mahal per hasil daripada model yang lebih mahal per panggilan. Di papan Artificial Analysis (R40, dibaca 24 Des 2026), harga per token GPT-6.3 Astra dua kali Opus 5.6, tetapi biaya per tugas indeksnya lebih rendah ($8,71 vs $11,54): token per tugas yang menentukan.
7. **Effort bukan tombol gratis.** Contoh bersumber (kutip di prosa saja): DeepSWE v1.1 GPT-6 Astra effort xhigh 74,1% dengan $4,43 per tugas, effort max 73,2% dengan $7,50; CursorBench Claude Opus 5.6 high 0,610 dengan $3,25, max 0,639 dengan $15,62 (4,8× biaya untuk +2,9 poin).
8. **Tokenizer membuat harga per token tidak sebanding.** Anthropic menyatakan tokenizer sejak Claude Opus 4.7 menghasilkan "approximately 30% more tokens for the same text". Akibatnya Opus 5.6 ($4/$20) per *teks* sekitar 4% lebih mahal daripada Opus 4.6 ($5/$25) walau harga per tokennya 20% lebih murah. Pengukuran sendiri pada paragraf Indonesia yang sama: r50k 164 token, cl100k 122, o200k 91, Qwen3.5 81, Gemma 4 85, DeepSeek-V4 100.
9. **"AI makin murah" benar untuk kemampuan setara, salah untuk model terdepan.** Harga campuran (3:1) flagship OpenAI naik dari $3,44 (GPT-5.1, Nov 2025) ke $16 (GPT-6.3 Astra, Des 2026), 4,65×. Gemini 3.8 Flash dan 3.6 Flash naik dua kali lipat mulai 1 Jan 2027. Sebaliknya Epoch AI (22 Sep 2026) mengukur biaya untuk kinerja tetap turun ±47% per kuartal (13× per tahun), dan Gundlach dkk. (arXiv 2511.23455v2) menemukan biaya kinerja tetap turun 5–10× per tahun sementara biaya menjalankan model frontier *naik* 3–18× per tahun.
10. **Host sendiri tidak gratis.** Biaya tetap GPU dibayar per jam walau menganggur. Satu node 8×H100 ($4,29/jam/GPU) = $25.054 per bulan; dengan throughput bersumber 22.282 token/detik (LMSYS, DeepSeek-V3), titik impas melawan API `deepseek-flash` off-peak butuh utilisasi 163%: mustahil (dan ini batas bawah: 22.282 adalah throughput decode per node dalam deployment multi-node; satu node 8×H100 bahkan tidak muat bobot FP8 DeepSeek-V3, lihat §2.5). Pembanding yang jujur adalah API **model terbuka yang sama**, bukan API flagship tertutup.
11. **Compute secukupnya, hanya fakta kuat:** puncak BF16 dense A100 312, H100 989, B200 2.250 TFLOPS; lebar pita H100 3,35 TB/s; sewa H100 $4,29–4,79/jam dan B200 $7,49–8,99/jam (24 Des 2026), naik dari Maret 2026 (B200 Modal $6,25 → $7,49); IEA: pusat data 415 TWh (±1,5% listrik dunia, 2024) → ±945 TWh pada 2030. Angka belanja modal antar sumber sekunder tidak dipakai.
12. **Memilih model = aturan terbuka, bukan merek.** `lab-pemilih-model` memakai 11 aturan (R1–R11) yang ditampilkan beserta alasannya; keluarannya kategori (tier, jenis akses, mode tagihan) dan pertanyaan lanjutan.
13. **Routing:** porsi \(p\) tugas mudah ke tier \(r\) kali lebih murah menghemat \(p(1-1/r)\). Untuk \(p=0{,}7\), \(r=20\): hemat 66,5%. Simulasi dengan router 90% akurat: biaya 37% dari "selalu mahal", mutu turun dari 0,940 ke 0,909. Klaim riset: RouteLLM ">2×", FrugalGPT "hingga 98%", Hybrid LLM "40% lebih sedikit panggilan ke model besar", masing-masing pada kondisi eksperimennya.
14. **Lab paling bernilai:** `lab-penjelajah-harga` (komponen biaya berdampingan) dan `lab-permukaan-biaya-3d` (tebing di 100K/200K/272K). Keduanya murni kalkulator dari sidecar, jadi angkanya pasti cocok dengan vektor uji.
15. **Lisensi data papan:** Artificial Analysis dan ARC Prize melarang reproduksi (R40). Data biaya per tugas yang boleh dibundel: Aider Polyglot (repo Apache-2.0, 69 entri, 21 Des 2024 – 3 Okt 2025). Kombinasikan dengan `leaderboard-snapshot` milik M40 (ECI Epoch, CC BY 4.0) × harga resmi.
16. **Jebakan terbesar:** (a) lupa token thinking; (b) membandingkan harga lintas tanggal tanpa label; (c) mengabaikan tebing konteks; (d) menyebut model "murah" dari harga per token; (e) membandingkan host sendiri dengan API flagship tertutup; (f) membundel data Artificial Analysis; (g) menulis klaim hemat dari vendor routing sebagai fakta umum.

## 1. Urutan pengajaran yang direkomendasikan

| # | Bagian halaman | Anchor | Isi inti | Lab / gambar | Menit |
|---|---|---|---|---|---|
| 0 | Pembuka | — | Pertanyaan pemandu: flagship atau tier hemat, API atau host sendiri? Janji modul: menghitung dengan angka. Peta anatomi: tidak ada segmen model yang disorot; yang disorot "di luar model" (tagihan). | — | 5 |
| 1 | Token, permintaan, tugas | `s-satuan-biaya` | Tiga satuan dan kapan dipakai; contoh tiket pelanggan Jakarta. | G2 (bagian kiri) | 10 |
| 2 | Anatomi harga | `s-anatomi-harga` | Rumus biaya permintaan; cache baca/tulis; thinking ditagih; ambang konteks; batch, jendela latar, mode cepat, off-peak, premi residensi; tiga contoh hitung. | G1, `lab-penjelajah-harga`, `lab-permukaan-biaya-3d` | 25 |
| 3 | Biaya per tugas | `s-biaya-per-tugas` | Biaya harapan c/s; batas percobaan; verifikasi; effort; papan publik; penyesuaian tokenizer. | G2, `lab-kapabilitas-vs-biaya` | 20 |
| 4 | Tren harga | `s-tren-harga` | Deret flagship dan tier hemat; harga naik; harga kemampuan setara (Epoch 2025, Epoch 2026, Gundlach); pendorongnya. | G3, `lab-tren-harga` | 15 |
| 5 | Host sendiri vs API | `s-terbuka-vs-api` | TCO, titik impas, utilisasi, biaya tersembunyi, lisensi, privasi, risiko deprecation vendor. | G4 | 20 |
| 6 | Compute dan chip | `s-compute-chip` | Rantai nilai chip → pusat data → model → token; dari $/GPU-jam ke $/token; energi. | G5 | 10 |
| 7 | Memilih model | `s-memilih-model` | Tujuh dimensi; prosedur lima langkah; aturan terbuka. | G6, `lab-pemilih-model` | 15 |
| 8 | Routing dan kaskade | `s-routing` | Rumus hemat; kaskade; router tak sempurna; mengukur hemat tanpa mengorbankan mutu. | (`lab-pemilih-model` mode routing) | 10 |
| 9 | Penutup | — | Ringkasan, kuis, latihan, tautan ke M46 (kontrol biaya operasional). | — | 5 |

Catatan urutan: `lab-permukaan-biaya-3d` diletakkan di `s-anatomi-harga` (bukan di bagian sendiri) karena tebing harga adalah bagian dari anatomi harga. Tidak ada anchor tambahan; ke-8 anchor wajib dipakai persis.

## 2. Penjelasan konsep inti

### 2.1 Tiga satuan biaya (`s-satuan-biaya`)

**Intuisi.** Tarif listrik per kWh tidak memberi tahu berapa biaya mencuci satu keranjang baju. Begitu juga harga per token: ia tarif, bukan ongkos pekerjaan.

**Definisi.**
- **Harga per token**: tarif daftar vendor, ditulis per 1 juta token (MTok), terpisah untuk input, input ter-cache, tulis cache, dan output. Berguna untuk membaca tabel dan menghitung, tidak untuk membandingkan model.
- **Biaya per permintaan**: hasil perkalian tarif dengan jumlah token yang benar-benar dipakai satu panggilan API, termasuk token yang tidak terlihat (thinking, prompt sistem tool). Ini yang muncul di tagihan.
- **Biaya per tugas**: total biaya semua permintaan (dan percobaan ulang) yang diperlukan untuk menghasilkan satu keluaran yang diterima. Satuan untuk keputusan.

**Kapan dipakai.** Per token: memeriksa tabel harga dan menyusun kalkulator. Per permintaan: memperkirakan tagihan bulanan dari log. Per tugas: memilih model, menilai routing, membandingkan dengan biaya manusia.

**Contoh angka.** Perusahaan di Jakarta mengklasifikasi 2 juta tiket per bulan, tiap tiket 600 token prompt + 20 token label (tanpa thinking). Di GPT-6 Luna: per permintaan \(600\times0{,}10/10^6 + 20\times0{,}50/10^6 = \$0{,}00007\); sebulan $140. Bila 8% tiket salah label dan harus diulang di model lebih besar, biaya per tugas naik; satuan inilah yang dibandingkan dengan alternatif.

**Miskonsepsi.** "Harga per juta token cukup untuk membandingkan model." Tidak: jumlah token per tugas berbeda antar model (gaya berpikir, panjang jawaban, tokenizer), dan tingkat keberhasilan berbeda.

### 2.2 Anatomi harga satu permintaan (`s-anatomi-harga`)

**Rumus.** Untuk satu permintaan dengan \(n_b\) token input baru, \(n_c\) token dibaca dari cache, \(n_w\) token ditulis ke cache, \(n_t\) token thinking, \(n_j\) token jawaban:

$$B = \frac{n_b\,h_{\text{in}} + n_c\,h_{\text{cache}} + n_w\,h_{\text{tulis}} + (n_t + n_j)\,h_{\text{out}}}{10^6}\times k$$

dengan \(h\) dalam USD per 1 juta token dan \(k\) pengali mode (1 standar; 0,5 batch; 2 mode cepat; 0,7 atau 0,6 jendela latar; 1,1 premi residensi). **Ambang konteks**: bila \(N = n_b + n_c + n_w\) melewati ambang \(A\), semua \(h\) diganti tarif tinggi untuk **seluruh** request (bukan hanya token di atas ambang):

$$h \leftarrow \begin{cases} h^{\text{short}} & N \le A \\ h^{\text{long}} & N > A \end{cases}$$

Aturan resmi yang dibaca 24 Des 2026: OpenAI "Above 272,000 input tokens, Long rates apply to all input and output tokens in that request" (termasuk cached input); xAI "requests whose prompt reaches the listed token threshold are billed at the higher rate for all tokens in the request" (≥ 200.000, jadi inklusif); Anthropic Haiku 5.5 "A request's prompt length counts all of its input tokens, including cache reads and cache writes" (ambang > 100.000). Anthropic untuk Claude 4.6 ke atas selain Haiku 5.5: "A 900k-token request is billed at the same per-token rate as a 9k-token request." Gemini 4: tarif datar (Gemini 3.1 Pro Preview masih bertingkat 200K: $2/$12 → $4/$18).

**Penurunan pengali cache (mengapa cache untung).** Anthropic: tulis 5 menit 1,25×, tulis 1 jam 2×, baca 0,1× (0,05× Opus/Sonnet 5.5–5.6; 0,025× Fable/Mythos 5.1–5.2). Untuk prefiks \(P\) token yang dipakai \(1+n\) kali:
- tanpa cache: \((1+n)\,P\,h_{\text{in}}\);
- cache 5 menit: \(1{,}25\,P\,h_{\text{in}} + n\cdot0{,}1\,P\,h_{\text{in}}\). Untung bila \(1{,}25 + 0{,}1n < 1+n \iff n > 0{,}278\), jadi sesudah **satu** baca;
- cache 1 jam: \(2 + 0{,}1n < 1+n \iff n > 1{,}11\), jadi sesudah **dua** baca.
Hasil ini cocok dengan pernyataan resmi Anthropic: "The 5-minute cache saves money after one read, and the 1-hour cache after two." Teknik caching sendiri milik M27 (`s-caching`, `lab-prompt-caching`); M45 hanya memakai harganya.

**Mengapa output lebih mahal (penjelasan, bukan pernyataan vendor).** Prefill memproses semua token input paralel dan terikat compute; decode menghasilkan satu token per langkah dan terikat lebar pita memori (M39). Satu GPU menghasilkan jauh lebih sedikit token output per detik daripada memproses token input, sehingga tarif output lebih tinggi. Rasio 5× di tiga vendor besar adalah fakta harga; alasannya adalah tafsir yang konsisten dengan M39.

**Thinking ditagih (pernyataan resmi).**
- OpenAI (guide reasoning): "While reasoning tokens are not visible via the API, they still occupy space in the model's context window and are billed as output tokens." Jumlahnya ada di `usage.output_tokens_details.reasoning_tokens`; OpenAI menyarankan menyisakan sedikitnya 25.000 token untuk reasoning dan output saat mulai bereksperimen.
- Anthropic (halaman thinking): "You pay for all thinking as output tokens, whether or not you see it." Blok thinking hanya berisi ringkasan atau kosong, "never the raw thinking"; ringkasan tidak mengubah biaya.
- Google (halaman harga): baris harga berjudul "Output price (including thinking tokens)" dan catatan "Every token the model processes is counted and billed, including thinking tokens and internal tool system instructions".

**Tiga contoh wajib** (dihitung `hitung_m45.py`, [dijalankan]; angka juga di sidecar `vektor_uji.biaya_permintaan`):

*Contoh A — chat pendek:* 2.000 token input, 300 thinking, 500 jawaban.
- Sonnet 5.6: \((2000\times2 + 800\times10)/10^6 = 0{,}004 + 0{,}008 = \$0{,}012\).
- GPT-6.2 Sol: sama, $0,012 (tarif identik $2/$10).
- Gemini Neon: \((2000\times3 + 800\times15)/10^6 = \$0{,}018\).
- GPT-6 Luna dan Haiku 5.5: \((2000\times0{,}1 + 800\times0{,}5)/10^6 = \$0{,}0006\).
- `deepseek-flash` (peak): \((2000\times0{,}3 + 800\times1{,}2)/10^6 = \$0{,}00156\).
Pelajaran: di chat pendek, 800 token keluaran sudah dua kali lipat biaya 2.000 token masukan.

*Contoh B — langkah agen dengan cache 90%:* 5.000 token baru, 45.000 token cache hit, 8.000 thinking, 1.000 jawaban.
- Opus 5.6: masukan \(5000\times4/10^6 = 0{,}020\); cache \(45000\times0{,}20/10^6 = 0{,}009\); keluaran \(9000\times20/10^6 = 0{,}180\); total **$0,209** (keluaran 86%).
- Tanpa cache (50.000 token baru): \(0{,}200 + 0{,}180 = \$0{,}38\): cache menghemat 45%.
- GPT-6.3 Astra: \(0{,}040 + 45000\times0{,}40/10^6 + 9000\times40/10^6 = 0{,}040 + 0{,}018 + 0{,}360 = \$0{,}418\).
- Gemini Carbon: $0,209 (tarif kebetulan sama dengan Opus 5.6: $4/$20, cache $0,20).
- Fable 5.2: \(0{,}040 + 0{,}009 + 0{,}360 = \$0{,}409\) (cache Fable 0,025× sehingga baca cache-nya sama murah dengan Opus 5.6).

*Contoh C — tebing konteks:*
- GPT-6.3 Astra, 4.000 thinking + 1.000 jawaban: 272.000 token input → \(272000\times8/10^6 + 5000\times40/10^6 = 2{,}176 + 0{,}200 = \$2{,}376\). 272.001 token → semua tarif Long: \(272001\times16/10^6 + 5000\times60/10^6 = 4{,}352 + 0{,}300 = \$4{,}652\). Satu token tambahan, biaya ×1,96.
- Haiku 5.5, 1.000 jawaban: 100.000 token → $0,0105; 100.001 token → \(100001\times0{,}5/10^6 + 1000\times2{,}5/10^6 = \$0{,}0525\) (×5).
- Grok 4.7, 1.000 jawaban: 199.999 token → $0,406; 200.000 token → $0,812 (ambang inklusif: tepat 200.000 sudah tarif tinggi).
- Opus 5.6: harga per token di 900 ribu token = di 9 ribu token = $4 per juta. Tidak ada tebing.

**Pengubah harga** (semua dari halaman resmi 24 Des 2026; sidecar `pengubah_harga`):
- *Mode batch*: −50% input dan output (OpenAI Batch API, Anthropic Batch API, Gemini Batch). Untuk GPT-6.3 Astra, 6.2 Astra, 6.2 Sol hanya lewat Batch API (tanpa Flex). Di Anthropic, batch tidak bisa digabung dengan mode cepat.
- *Jendela latar* (khusus OpenAI, public beta sejak 17 Nov 2026): `background_options.completion_window` `2h` → 30% di bawah Standard, `8h` → 40% di bawah Standard.
- *Mode cepat*: OpenAI "Fast" = 2× (Priority processing diganti Fast mode pada 30 Jul 2026); Anthropic fast mode Fable 5.2 $16/$80 dan Opus 5.6/5.5 $8/$40 (2×, "up to 2.5x higher output tokens per second"); Google "Priority" = 1,8× (Carbon $7,20/$36). OpenAI juga punya "Ultrafast": GPT-6.2 Astra $24/$120 dan GPT-6.2 Sol $6/$30 (3×, promosi sampai 28 Feb 2027), lalu 6× Standard mulai 1 Mar 2027; GPT-6 Astra sudah $60/$300 (6×).
- *Off-peak* (DeepSeek): tarif 50% di luar jam peak; peak = 01:00–04:00 dan 06:00–10:00 UTC Senin–Jumat (kecuali hari libur Tiongkok).
- *Residensi data*: Anthropic `inference_geo: "us"` 1,1× semua kategori token (Claude 4.6+); OpenAI regional processing +10% untuk model rilis sejak 5 Mar 2026, FedRAMP +10%, Private Inference (alpha) +40%.
- *Contributor tier* Google (khusus undangan): −50%, dengan imbalan prompt dan respons boleh dipakai Google untuk memperbaiki produk.

**Miskonsepsi.** "Token thinking tidak ditagih." Salah menurut ketiga vendor (kutipan di atas). Yang tidak terlihat tetap ditagih.

### 2.3 Biaya per tugas (`s-biaya-per-tugas`)

**Penurunan biaya harapan.** Satu percobaan berbiaya \(c\) dan berhasil dengan peluang \(s\), percobaan independen, diulang sampai berhasil. Banyak percobaan \(K\) berdistribusi geometri: \(P(K=k) = (1-s)^{k-1}s\). Maka

$$\mathbb{E}[K] = \sum_{k\ge1} k(1-s)^{k-1}s = \frac{1}{s}, \qquad \mathbb{E}[\text{biaya}] = \frac{c}{s}.$$

Dengan biaya verifikasi \(v\) per percobaan (mis. juri model, tes otomatis): \((c+v)/s\). Dengan batas \(k\) percobaan: \(P(\text{berhasil}) = 1-(1-s)^k\), \(\mathbb{E}[K] = \frac{1-(1-s)^k}{s}\), dan biaya per keberhasilan tetap \(c/s\) (tugas yang gagal total juga memakan biaya, dibagi ke keberhasilan yang ada).

**Contoh angka** ([dijalankan], sidecar `vektor_uji.biaya_harapan`):
- Model A: \(c = \$0{,}05\), \(s = 0{,}9\) → $0,0556 per tugas berhasil (1,11 percobaan).
- Model B: \(c = \$0{,}01\), \(s = 0{,}3\) → $0,0333 per tugas (3,33 percobaan). B tetap lebih murah, tetapi selisihnya menyusut dari 5× menjadi 1,67×, dan latensinya 3× lebih panjang.
- Model B dengan verifikasi $0,002 per percobaan → $0,04.
- Model B dibatasi 3 percobaan → hanya 65,7% tugas selesai; sisanya harus ditangani jalur lain.

**Effort dan panjang keluaran.** Level effort (`reasoning.effort` OpenAI, `effort` Anthropic, thinking level Gemini) mengubah token thinking, sehingga mengubah \(c\) dan \(s\) bersamaan. Data bersumber (prosa saja, lihat syarat data di §5):
- DeepSWE v1.1 (113 tugas, diperbarui 22 Sep 2026; dikompilasi di data Epoch `deepswe_external.csv`): GPT-6 Astra low 67,0% / $1,60; medium 72,8% / $3,08; high 73,2% / $3,92; xhigh 74,1% / $4,43; max 73,2% / $7,50 per tugas. Effort tertinggi tidak memberi skor tertinggi.
- CursorBench (sumber cursor.com/cursorbench, via data Epoch): Claude Opus 5.6 low 0,589 / $2,27; medium 0,586 / $2,56; high 0,610 / $3,25; xhigh 0,609 / $4,62; max 0,639 / $15,62.
- ARC Prize (FACTS R25/R40): GPT-6 Luna effort none 0,0% ($0,004/tugas) → max 59,3% ($0,062).
- Aider Polyglot (Apache-2.0, boleh dibundel): gpt-5 low 81,3% / $0,0461 per latihan; medium 86,7% / $0,0786; high 88,0% / $0,1293.

**Mengapa harga per token menyesatkan (contoh nyata).** Artificial Analysis (R40): Astra (max) $8,71 vs Opus 5.6 (max) $11,54 per tugas indeks, padahal harga per token Astra dua kali Opus 5.6. Bila campuran input/output kedua model sama, Opus 5.6 memakai sekitar \(11{,}54/8{,}71 \div 0{,}5 \approx 2{,}65\times\) token berbobot harga (turunan hitung, bukan angka AA).

**Penyesuaian tokenizer.** Bila tokenizer B menghasilkan \(x\) lebih banyak token untuk teks yang sama, harga per "teks setara" adalah \(h_{\text{efektif}} = h\,(1+x)\). Contoh: Opus 4.6 $5/$25 (tokenizer lama) vs Opus 5.6 $4/$20 (tokenizer sejak Opus 4.7, ±30% lebih banyak token): \(4\times1{,}3 = 5{,}2\) dan \(20\times1{,}3 = 26\), jadi per teks ±4% **lebih mahal** walau tarif turun 20%. Fable 5.2 ($8/$40) setara $10,4/$52 dalam satuan tokenizer lama. Anthropic menulis kenaikannya "depends on the content and workload shape", jadi 30% adalah rata-rata vendor, bukan konstanta.

Pengukuran sendiri ([dijalankan], `tok_banding.py`, paragraf ±476 karakter yang ditulis untuk kursus):

| Tokenizer | Indonesia | Inggris (terjemahan) | Kode Python | Angka/format |
|---|---|---|---|---|
| r50k (GPT-2/GPT-3) | 164 | 90 | 145 | 69 |
| cl100k (GPT-3.5/4) | 122 | 89 | 112 | 67 |
| o200k (GPT-4o dst., gpt-oss, Phi-4-mini) | 91 | 89 | 109 | 66 |
| Qwen3.5 | 81 | 89 | 125 | 97 |
| Gemma 4 | 85 | 89 | 140 | 98 |
| DeepSeek-V4 | 100 | 90 | 112 | 66 |

Bacaan: untuk teks Indonesia, r50k butuh 1,80× token o200k dan cl100k 1,34×; Gemma 4 dan Qwen3.5 lebih hemat untuk teks Indonesia tetapi jauh lebih boros untuk angka (memecah per digit: +47–49%) dan kode (+15–28%). Harga per token dua model hanya sebanding setelah dikalikan rasio token pada **data kerja sendiri**. Tokenizer vendor tertutup tidak tersedia publik; untuk Claude pakai endpoint penghitung token resmi atau rasio resmi ±30%.

**Miskonsepsi.** "Model termahal selalu pilihan teraman." Model termahal per token bisa (a) tidak lebih akurat untuk tugas sempit, (b) lebih lambat, (c) lebih mahal per tugas karena berpikir lebih panjang; dan effort maksimum tidak selalu memberi skor tertinggi (DeepSWE di atas).

### 2.4 Tren harga dan harga kemampuan setara (`s-tren-harga`)

**Deret harga resmi** (harga ID model di halaman resmi 24 Des 2026 + tanggal rilis dari changelog; sidecar `deret_harga`). Harga campuran \(h_{3:1} = (3h_{\text{in}} + h_{\text{out}})/4\), konvensi Epoch:
- OpenAI flagship: gpt-4o $2,50/$10 (snapshot 2024-08-06; harga peluncuran Mei 2024 $5/$15) → gpt-4.1 $2/$8 (14 Apr 2025) → gpt-5.1 $1,25/$10 (13 Nov 2025) → gpt-5.2 $1,75/$14 (11 Des 2025) → gpt-5.4 $2,50/$15 (5 Mar 2026) → gpt-5.5 $5/$30 (24 Apr 2026) → gpt-5.6-sol $5/$30 (9 Jul 2026) → gpt-6-astra $10/$50 (3 Sep 2026) → gpt-6.2-astra dan gpt-6.3-astra $8/$40. Harga campuran: 4,375 → 3,5 → 3,44 → 4,81 → 5,63 → 11,25 → 11,25 → 20 → 16. **Naik 4,65× sejak GPT-5.1.**
- OpenAI hemat: gpt-4o-mini $0,15/$0,60 (18 Jul 2024) → gpt-5.4-nano $0,20/$1,25 (17 Mar 2026) → gpt-5.6-luna $0,20/$1,20 (sesudah turun 80% pada 30 Jul 2026) → gpt-6-luna $0,10/$0,50 (22 Sep 2026). Campuran 0,2625 → 0,4625 → 0,45 → 0,20.
- Anthropic tier teratas: Opus 4/4.1 $15/$75 → Opus 4.5–4.8 $5/$25 → Fable 5/5.1 $10/$50 (tier baru di atas Opus, 9 Jun 2026) → Fable 5.2 $8/$40. Sejak Opus 4.7 dikalikan ±1,3 untuk tokenizer.
- Anthropic Haiku: Haiku 4.5 $1/$5 → Haiku 5.5 $0,10/$0,50 (≤ 100K) — turun 10×.
- Google: Gemini 3.6 Flash dan 3.8 Flash $0,75/$3,75 → **$1,50/$7,50 mulai 1 Jan 2027** (naik 2×); Carbon intro $2/$10 → $4/$20 sejak 1 Des 2026.
- xAI: grok-4.20-0309 $1,25/$2,50 → grok-4.7 $2/$6 (21 Sep 2026).

**Harga kemampuan setara (definisi).** Harga termurah yang tersedia pada tanggal \(t\) untuk mencapai skor minimal \(a\) pada benchmark tertentu: \(C(t,a) = \min\{c_i : a_i \ge a,\ t_i \le t\}\) (rumus persis di Epoch, "The plunging price of thought"). Kurva ini menurun bertangga.

**Bukti bersumber:**
- Epoch AI, 12 Mar 2025 (harga per token, campuran 3:1): harga untuk mencapai kinerja GPT-4 pada GPQA Diamond turun 40× per tahun; laju bervariasi 9×–900× per tahun. Titik data GPQA ≥ 33% (setara GPT-4-0314): $37,50 (Mar 2023) → GPT-4 Turbo $15 → Claude 3 Haiku $0,50 (Mar 2024) → Gemini 1.5 Flash $0,13 (Mei 2024) → Phi 4 $0,12 (Des 2024). Laju titik-ujung 312,5× dalam 1,75 tahun ≈ 26,5× per tahun; angka Epoch 40× berasal dari regresi, bukan dua titik ujung (hitungan sendiri, [dijalankan]).
- Epoch AI, 22 Sep 2026 ("The plunging price of thought"; kode dan data di repo github.com/droodman/inference-cost): memakai **biaya nyata per soal** (metode CAISI: transkrip dipotong pada anggaran token), lima benchmark (FrontierMath Tier 1–3 v2, OTIS Mock AIME 2024–2025, GPQA Diamond, Chess Puzzles, Mystery Game Puzzles). Hasil: turun ±47% per kuartal (13× per tahun) sejak 2023; teka-teki permainan 39–43%/kuartal (7–10×/th), matematika 50–52%/kuartal (16–19×/th); saat level kinerja baru menjadi SOTA turun 66%/kuartal (75×/th), dua tahun kemudian 32%/kuartal (4,7×/th). Contoh (estimasi Epoch): o3 bisa mencapai 75% GPQA Diamond dengan rata-rata 30 sen per soal, "a 725-fold drop in the price of thought in under 18 months".
- Gundlach, Lynch, Mertens, Thompson (arXiv 2511.23455v2, 23 Mar 2026; data Artificial Analysis + Epoch): harga untuk skor tetap turun ±5–10× per tahun; efisiensi algoritmik ±3× per tahun; **biaya menjalankan model frontier naik 3–18× per tahun** karena model lebih besar dan reasoning lebih panjang.
- Du (arXiv 2603.28576, 30 Mar 2026, preprint satu penulis): ±600× penurunan 2020–2026; waktu paruh harga tier hemat 1,10 tahun, menengah 1,55 tahun; flagship hampir tanpa tren eksponensial (R² 0,031) karena premi reasoning rata-rata 31,5× harga non-reasoning. Tandai "preprint".

**Pendorong (bersumber).** Efisiensi algoritmik (Gundlach ±3×/th), harga hardware per FLOP, kompetisi (Epoch: premi singkat saat SOTA lalu tergerus), model kecil hasil distilasi (M38), serta MoE dan attention efisien (M19, M18). Penahan harga: permintaan compute dan input (Epoch menulis ledakan AI menaikkan harga chip, listrik, bahkan tenaga listrik), premi reasoning, dan harga sewa GPU yang naik pada 2026 (§2.7).

**Hitung kuartal ke tahun.** Turun \(q\) per kuartal → faktor per tahun \(1/(1-q)^4\): 47% → 12,67× (Epoch menulis 13×); 66% → 74,8×; 32% → 4,68×.

**Miskonsepsi.** "Harga AI selalu turun." Benar untuk kemampuan setara; salah untuk tier terdepan (OpenAI 4,65× naik dalam 13 bulan) dan bahkan untuk beberapa model lama (Gemini 3.6/3.8 Flash naik 2×).

### 2.5 Host sendiri vs API (`s-terbuka-vs-api`)

**Total biaya kepemilikan (TCO) per bulan.**

$$\text{TCO} = \underbrace{n_{\text{GPU}}\cdot h_{\text{jam}}\cdot 730}_{\text{compute}} + \underbrace{\text{engineer}\cdot\text{FTE}}_{\text{operasi}} + \text{penyimpanan, jaringan, observability} + \text{redundansi} + \text{evaluasi dan pembaruan model}$$

730 jam = rata-rata jam per bulan (8.760/12). Biaya per 1 juta token sendiri pada utilisasi \(u\):

$$c_{\text{host}} = \frac{n_{\text{GPU}}\,h_{\text{jam}}}{T\cdot3600\cdot u}\times10^6$$

dengan \(T\) throughput total token per detik. **Titik impas** melawan API bertarif \(h_{\text{API}}\) per juta token: volume bulanan \(V^* = \text{TCO}/(h_{\text{API}}/10^6)\). Layak hanya bila \(V^* \le T\cdot3600\cdot730\cdot u_{\max}\).

**Batas dengan M39.** Perencanaan kapasitas dan kalkulator self-host vs API milik M39 (`s-kapasitas-biaya`, `lab-self-host-vs-api`). M45 memakai rumus yang sama hanya untuk G4 dan untuk keputusan (TCO, lisensi, privasi, risiko vendor), lalu menaut ke lab M39; jangan membangun lab impas kedua.

**Contoh** (hitungan [dijalankan], throughput bersumber dari R39; harga GPU Modal 24 Des 2026):
- 1×H100 ($4,29/jam), model 8B, throughput perkiraan roofline 6.529 token/detik (R39, batch 64): biaya tetap $3.131,7/bulan; titik impas melawan API hemat $0,20/1M = 15.658 juta token/bulan = **utilisasi 91%**; kapasitas pada \(u_{\max}=0{,}6\) hanya 10.295 juta token. Tambah 0,25 engineer ($4.000/bulan, asumsi berlabel) → butuh utilisasi 208%: mustahil.
- 8×H100, throughput 22.282 token/detik (LMSYS 2025, DeepSeek-V3 decode per node): $25.053,6/bulan; melawan `deepseek-flash` off-peak campuran $0,2625/1M butuh utilisasi 163%: mustahil. Melawan harga campuran flagship $16/1M cukup utilisasi 2,7%, **tetapi model flagship tertutup tidak bisa di-host sendiri**: pembanding ini menyesatkan.
- *Catatan verifikasi:* 22.282 token/detik adalah throughput **decode** per node yang diukur LMSYS pada 9 node decode (9×8 H100, EP72) dalam deployment 12 node dengan prefill di node terpisah. Satu node 8×H100 saja bahkan tidak muat bobot FP8 DeepSeek-V3 (671 miliar parameter × 1 byte ≈ 671 GB > 8 × 80 GB = 640 GB). Jadi contoh di atas adalah batas bawah biaya host sendiri yang optimistis; kesimpulan "tidak impas" justru makin kuat.
- Biaya sendiri per 1 juta token pada 8×H100: utilisasi 100% $0,43; 60% $0,71; 30% $1,43; 10% $4,28. Utilisasi adalah variabel terpenting.

**Biaya tersembunyi.** Engineer dan on-call; GPU menganggur di malam hari; redundansi N+1 dan multi-zona; evaluasi ulang setiap versi model baru; kuantisasi yang menurunkan mutu (M38); keamanan dan patch; antrean saat lonjakan.

**Alasan non-biaya untuk host sendiri.** Data tidak keluar jaringan; kendali versi (tidak ada deprecation sepihak); kustomisasi bobot (fine-tune penuh); latensi stabil di lokasi sendiri. Contoh risiko vendor yang nyata: Gemini 4 Argon GA 13 Okt 2026, dinyatakan deprecated 1 Des 2026, dan sejak 15 Des 2026 permintaannya dialihkan ke Gemini Carbon **dengan tarif Carbon**; Gemini 2.5 Pro dan 2.5 Flash juga dialihkan otomatis ke tarif model lain (changelog Gemini API). OpenAI menutup fine-tuning API pada 15 Des 2026 (FACTS §4).

**Lisensi** (tag repo HF per 24 Des 2026, FACTS-RISET R01): DeepSeek-V4-Pro/Flash dan V4.1-Flash-1214 MIT; Qwen4-35B-A3B Apache-2.0; Gemma 4 Apache-2.0; gpt-oss Apache-2.0; Kimi-K3, MiniMax-M3, Mistral-Large-4, Qwen3.8-2.4T "other" (lisensi khusus, baca syaratnya); Llama 4 gated. "Bobot terbuka" tidak berarti bebas syarat.

**Miskonsepsi.** "Host sendiri gratis karena modelnya terbuka." Bobot gratis; GPU, listrik, engineer, dan waktu menganggur tidak.

### 2.6 Compute sebagai bahan baku (`s-compute-chip`)

**Rantai nilai.** Chip (GPU/TPU, memori HBM) → server dan rak → pusat data (listrik, pendingin) → harga sewa per GPU-jam → model lab (training + serving) → harga API per token → biaya per tugas di aplikasi. Setiap tahap menambah biaya dan margin; hanya beberapa angka di rantai ini yang dipublikasikan dengan kuat.

**Dari GPU-jam ke harga token.** \(c_{\text{token}} = h_{\text{jam}} / (T\cdot3600\cdot u)\). Decode terikat lebar pita: batas atas batch 1 ≈ lebar pita ÷ byte bobot, mis. Llama 3.1 8B bf16 (16,06 GB) di H100 SXM (3,35 TB/s) ≈ 208,6 token/detik (R39). Batching menaikkan throughput total (roofline R39: batch 64 → 6.529 token/detik), sehingga penyedia API yang melayani banyak pengguna sekaligus jauh lebih murah per token daripada server pribadi yang sepi.

**Fakta kuat yang dipakai** (lihat §5): puncak BF16 dense A100 312, H100 SXM 989, B200 2.250, GB200 2.500 TFLOPS; memori H100 SXM 80 GB 3,35 TB/s, H200 141 GB 4,8 TB/s, DGX B200 1.440 GB dan 64 TB/s total untuk 8 GPU; sewa on-demand 24 Des 2026 H100 SXM $4,29–4,79/jam, B200 $7,49–8,99, B300 $8,99–9,50; B200 Maret 2026 Modal $6,25, Lambda $6,69, RunPod $4,99 (naik). IEA (Energy and AI, 2025): pusat data ±415 TWh pada 2024 (±1,5% konsumsi listrik dunia; AS 45%, Tiongkok 25%, Eropa 15%), tumbuh ±12%/tahun sejak 2017, diproyeksikan ±945 TWh pada 2030 (sedikit di atas konsumsi listrik Jepang saat ini).

**Belanja compute** (istilah modul): pengeluaran untuk compute, baik sewa (opex) maupun pembelian chip dan pusat data (capex). Angka capex industri 2026 berbeda antar sumber sekunder, jadi **tidak** ditulis sebagai fakta (Deliverable 7); bila perlu memberi skala, kutip IEA (investasi pusat data global ±setengah triliun dolar pada 2024) dengan atribusi.

### 2.7 Kerangka memilih model (`s-memilih-model`)

**Tujuh dimensi** dari spesifikasi: mutu yang dibutuhkan, latensi, biaya, privasi, modalitas, konteks, lisensi. **Prosedur lima langkah** (aturan praktis):
1. Definisikan keberhasilan dan biaya kegagalan (M40 `s-eval-sendiri`).
2. Saring kandidat dengan kendala keras: privasi, modalitas, konteks, lisensi.
3. Ambil 2–4 kandidat dari garis depan efisiensi papan publik (konsep garis depan Pareto di M40 `s-skor-biaya-harness`) di sekitar mutu yang dibutuhkan.
4. Evaluasi 100–200 contoh tugas sendiri; ukur \(s\), token per tugas, latensi; hitung biaya per tugas dengan `cost.py`.
5. Pilih; jadwalkan evaluasi ulang tiap kuartal karena harga dan lineup berganti bulanan (contoh: lima harga OpenAI berubah antara Juli dan Desember 2026).

Aturan `lab-pemilih-model` (R0–R11) ada di §7.5 dan sidecar `pemilih_aturan`.

### 2.8 Routing dan kaskade (`s-routing`)

**Routing.** Router memilih satu model per permintaan. Porsi \(p\) permintaan mudah dikirim ke tier hemat yang \(r\) kali lebih murah per tugas; sisanya ke tier atas berbiaya 1 (dinormalisasi). Biaya relatif:

$$\frac{B_{\text{routing}}}{B_{\text{atas}}} = \frac{p}{r} + (1-p) + c_{\text{router}}, \qquad \text{hemat} = p\left(1-\frac1r\right) - c_{\text{router}}.$$

Contoh: \(p=0{,}7, r=20\) → biaya relatif 0,335, hemat 66,5%; \(p=0{,}5, r=10\) → hemat 45%; dengan biaya router 1% dari tier atas → hemat 65,5%. Batas atas hemat adalah \(p\) (saat \(r\to\infty\)).

**Kaskade.** Semua permintaan dicoba dulu di tier hemat; fraksi \(q\) yang gagal verifikasi dieskalasi:

$$\frac{B_{\text{kaskade}}}{B_{\text{atas}}} = \frac1r + c_{\text{verif}} + q.$$

\(q = 0{,}3, r = 20\) → 0,35 (hemat 65%); dengan verifikasi 2% → hemat 63%; \(q = 0{,}6, r = 10\) → hemat hanya 30%.

**Mutu.** Mutu routing \(= p\,a_{\text{hemat,mudah}} + (1-p)\,a_{\text{atas,sulit}}\) bila router sempurna. Router tak sempurna mengirim sebagian tugas sulit ke tier hemat. Simulasi (`simulasi_routing.py`, [dijalankan], 100.000 tugas, \(p=0{,}7\), \(r=20\), akurasi tier hemat 0,95/0,40 untuk mudah/sulit, tier atas 0,98/0,85): selalu atas mutu 0,940 biaya 0,200; selalu hemat 0,785 biaya 0,010; router sempurna 0,919 biaya 0,067; router 90% akurat 0,909 biaya 0,075; router 70% akurat 0,886 biaya 0,090.

**Mengukur hemat tanpa mengorbankan mutu.** Tetapkan margin non-inferioritas (mis. mutu tidak turun lebih dari 1 poin), uji berpasangan pada set evaluasi yang sama (statistik di M40), pantau metrik mutu harian setelah rilis, dan laporkan biaya per tugas berhasil, bukan biaya per permintaan.

**Klaim riset (abstrak dibuka 24 Des 2026):** RouteLLM (Ong dkk., arXiv 2406.18665): router dari data preferensi "significantly reduces costs—by over 2 times in certain cases—without compromising the quality of responses". FrugalGPT (Chen, Zaharia, Zou, arXiv 2305.05176): kaskade "can match the performance of the best individual LLM (e.g. GPT-4) with up to 98% cost reduction". Hybrid LLM (Ding dkk., arXiv 2404.14618): "up to 40% fewer calls to the large model, with no drop in response quality". Ketiganya kondisi eksperimen tertentu; jangan ditulis sebagai angka hemat umum.

**Catatan lapangan (video terverifikasi, §12):** panel AI Engineer "The State of Model Routing" (6 Agu 2026) mencatat routing naif per jenis tugas rapuh pada agen karena sesi berubah sifat di tengah jalan, dan model kecil di luar distribusinya bisa berputar memanggil tool sampai lebih mahal daripada model besar (pendapat panelis, bukan data terkontrol).

Implementasi gateway dan routing di produksi milik M46; M45 hanya ekonominya.

## 3. Detail arsitektur & layer

Modul ini tidak punya arsitektur model. Padanannya: **struktur data harga** dan **alur hitung biaya** yang dipakai semua lab dan `cost.py`.

### 3.1 Skema baris `harga_snapshot` (sidecar)

| Field | Tipe | Arti | Contoh (Opus 5.6) |
|---|---|---|---|
| `vendor`, `id`, `nama`, `tier` | str | identitas; `id` persis ID API | `claude-opus-5-6` |
| `rilis` | str YYYY-MM-DD | tanggal rilis dari changelog | 2026-12-21 |
| `p_in`, `p_out` | float | USD per 1 juta token input/output (Standard, ≤ ambang) | 4, 20 |
| `p_cache` | float | cache read per 1 juta token | 0,20 |
| `p_w1`, `p_w2`, `w_label` | float, list | tulis cache TTL pendek/panjang (5m/1h Anthropic, 30m/12h OpenAI; Gemini 4 implisit, 0) | 5, 8, ["5m","1h"] |
| `ambang`, `aturan_ambang` | int/null, str | ambang tarif konteks panjang dan aturannya | null |
| `long` | dict/null | tarif di atas ambang (`p_in`, `p_cache`, `p_out`, `p_w1`, `p_w2`) | null |
| `batch` | float/null | pengali batch | 0,5 |
| `fast`, `fast_harga` | float, dict | pengali mode cepat dan harga eksplisit | 2,0; {8, 40} |
| `latar` | dict/null | pengali jendela latar OpenAI {"2h":0,7,"8h":0,6} | null |
| `ambang_inklusif`, `konteks` | bool/null, int/null | `true` bila ambang memakai `>=` (hanya xAI; dipetakan ke `inklusif` di `cost.py`); jendela konteks resmi untuk masking lab 3D (Claude 1.000.000, DeepSeek 1.000.000, Grok 4.7 500.000; OpenAI dan Gemini `null` = belum diverifikasi) | null; 1000000 |
| `offpeak` | dict/null | tarif off-peak DeepSeek | null |
| `url`, `tanggal_baca` | str | sumber dan tanggal (wajib, divalidasi `validasi_harga.py`) | platform.claude.com/…/pricing, 2026-12-24 |

### 3.2 Alur hitung (dipakai lab dan `cost.py`)

| Langkah | Operasi | Masukan | Keluaran |
|---|---|---|---|
| 1 | Hitung total input \(N = n_b + n_c + n_w\) | token | \(N\) |
| 2 | Pilih tarif: short atau long (pembanding `>` untuk OpenAI/Anthropic, `>=` untuk xAI) | \(N\), ambang | set tarif |
| 3 | Kalikan komponen | token × tarif | masukan, cache, tulis, keluaran (USD) |
| 4 | Terapkan pengali mode (batch/fast/latar/off-peak/residensi) | mode | \(k\) |
| 5 | Jumlahkan → biaya permintaan | | \(B\) |
| 6 | Biaya per tugas | \(B\), \(s\), \(k_{\max}\), \(v\) | \((B+v)/s\) |
| 7 | (opsional) Penyesuaian tokenizer | \(x\) | \(B(1+x)\) |

### 3.3 Dataset sidecar `research/data/R45-ekonomi-model.json`

| Kunci | Isi | Dipakai |
|---|---|---|
| `harga_snapshot` | 15 model, semua komponen harga + URL + tanggal | aset `harga-snapshot`; semua kalkulator |
| `pengubah_harga` | 16 baris diskon/premi per vendor | `lab-penjelajah-harga`, prosa |
| `deret_harga` | 7 seri (OpenAI flagship/hemat, Anthropic ×3, Google, xAI) dengan tanggal | `lab-tren-harga`, G3 |
| `harga_kemampuan_setara` | seri Epoch 2025 (GPQA, MMLU setara GPT-4-0314) + 4 laju bersumber | tombol "kemampuan setara" |
| `biaya_per_tugas_aider` | 69 entri Aider Polyglot (51 dengan biaya > 0) | `lab-kapabilitas-vs-biaya` |
| `tokenizer_banding` | jumlah token 11 tokenizer × 4 teks | prosa, kuis |
| `gpu_sewa` | harga sewa GPU (dari R39) | G4, kalkulator impas |
| `permukaan_biaya` | grid konteks × effort untuk 5 model | `lab-permukaan-biaya-3d` |
| `pemilih_aturan` | aturan R1–R11 + 6 vektor uji | `lab-pemilih-model` |
| `vektor_uji` | semua vektor uji hitungan | QA builder |

## 4. Kode terverifikasi & referensi fungsi

**Kartu fungsi wajib: tidak ada** (`meta.fns` kosong). Modul ini memakai pustaka standar Python untuk `cost.py`; versi pustaka yang dipakai untuk riset: tiktoken 0.14.0, tokenizers 0.23.3, PyYAML 6.0.5, numpy 2.5.5 (venv kursus, 24 Des 2026). Semua skrip ada di `.work/scratch/riset-M45/code/`.

### 4.1 Rancangan acuan `project/llm_mini/cost.py` — [dijalankan]

Inti fungsinya (versi lengkap di `cost_ref.py`; builder menyalin antarmuka ini):

```python
@dataclass(frozen=True)
class HargaModel:
    id: str; vendor: str; p_in: float; p_out: float      # USD per 1 juta token
    p_cache: float = 0.0; p_w1: float | None = None; p_w2: float | None = None
    ambang: int | None = None; long: dict | None = None  # tarif di atas ambang
    batch: float | None = None; fast: float | None = None
    latar: dict | None = None; offpeak: dict | None = None
    inklusif: bool = False                                # True: ambang pakai >= (xAI)
    url: str = ""; tanggal_baca: str = ""

def biaya_permintaan(m, n_baru, n_cache=0, n_tulis=0, n_think=0, n_jawab=0,
                     mode="standard", ttl="pendek", latar=None, geo=1.0) -> RincianBiaya:
    total_in = n_baru + n_cache + n_tulis
    lewat = m.ambang is not None and (total_in >= m.ambang if m.inklusif else total_in > m.ambang)
    t = dict(p_in=m.p_in, p_cache=m.p_cache, p_out=m.p_out,
             p_w=(m.p_w1 if ttl == "pendek" else m.p_w2) or 0.0)
    if lewat:                                   # SEMUA token request ikut tarif tinggi
        L = m.long
        t.update(p_in=L["p_in"], p_cache=L.get("p_cache", t["p_cache"]), p_out=L["p_out"])
        if "p_w1" in L: t["p_w"] = L["p_w1"] if ttl == "pendek" else L["p_w2"]
    k = geo
    if mode == "batch":   k *= m.batch          # ValueError bila None
    elif mode == "fast":  k *= m.fast
    elif mode == "offpeak": k *= m.offpeak["p_in"] / m.p_in
    if latar: k *= m.latar[latar]
    M = 1e6
    return RincianBiaya(m.id, "long" if lewat else "short", n_baru*t["p_in"]/M,
                        n_cache*t["p_cache"]/M, n_tulis*t["p_w"]/M,
                        (n_think + n_jawab)*t["p_out"]/M, k)   # .total = jumlah × k

def biaya_per_tugas(biaya_percobaan, s, k=None, biaya_verifikasi=0.0) -> dict: ...
def harga_setara_tokenizer(harga, x) -> float: return harga * (1 + x)
def hemat_routing(p, r, biaya_router=0.0) -> dict: ...      # p/r + (1-p) + biaya_router
def biaya_kaskade(q_eskalasi, r, biaya_verifikasi=0.0) -> dict: ...
def impas_host(harga_jam, n_gpu, api_per_1M, tok_s, u_maks=0.6, ops_bulan=0.0, jam_bulan=730.0) -> dict: ...
```

Keluaran nyata (`python cost_ref.py`, memuat sidecar dan mencocokkan seluruh `vektor_uji`):

```text
vektor uji lolos: 27/27
RincianBiaya(model='claude-opus-5-6', tarif='short', masukan=0.02, cache=0.009, tulis=0.0, keluaran=0.18, pengali=1.0) 0.209
```

Jebakan yang ditemukan saat menulis: (a) ambang xAI inklusif (≥ 200.000) sedangkan OpenAI dan Anthropic eksklusif (> 272.000, > 100.000); (b) total input untuk ambang **termasuk** cache read dan cache write; (c) mode cepat Anthropic dan Priority Google punya harga eksplisit (pengali 2,0 dan 1,8), sedangkan cache multiplier tetap berlaku di atasnya ("Prompt caching multipliers … apply on top of fast mode prices"); (d) batch dan mode cepat tidak bisa digabung (Anthropic).

### 4.2 Bukti perbedaan tokenizer — [dijalankan]

`tok_banding.py` memuat tiktoken (r50k, cl100k, o200k) dan `tokenizer.json` resmi dari cache Hugging Face (tanpa jaringan, `HF_HUB_OFFLINE=1`), lalu menghitung token empat teks milik kursus.

```text
karakter: {'id': 476, 'en': 477, 'kode': 300, 'angka': 141}
tokenizer                                      id     en   kode  angka   id/en  rasio_vs_o200k(id)
tiktoken:r50k_base                            164     90    145     69   1.822  1.802
tiktoken:cl100k_base                          122     89    112     67   1.371  1.341
tiktoken:o200k_base                            91     89    109     66   1.022  1.000
hf:openai/gpt-oss-20b                          91     89    109     66   1.022  1.000
hf:Qwen/Qwen3.5-0.8B                           81     89    125     97   0.910  0.890
hf:google/gemma-4-E2B-it                       85     89    140     98   0.955  0.934
hf:deepseek-ai/DeepSeek-V4-Flash              100     90    112     66   1.111  1.099
hf:HuggingFaceTB/SmolLM3-3B                   122     89    112     67   1.371  1.341
hf:microsoft/Phi-4-mini-instruct               91     89    109     66   1.022  1.000
hf:allenai/OLMo-2-1124-7B-Instruct            122     89    112     67   1.371  1.341
hf:FacebookAI/xlm-roberta-base                 91    102    127     57   0.892  1.000
```

Catatan: gpt-oss-20b dan Phi-4-mini identik dengan o200k pada teks ini (konsisten dengan FACTS-RISET M06: vocab gpt-oss = o200k); SmolLM3 dan OLMo-2 identik dengan cl100k. `encode(..., add_special_tokens=False)` dipakai supaya BOS/EOS tidak ikut dihitung.

### 4.3 `code/validasi_harga.py` — [dijalankan]

```python
def validasi(rows):
    err = []
    for r in rows:
        rid = r.get("id", "?")
        if not str(r.get("url", "")).startswith("https://"): err.append(f"{rid}: url hilang/tidak https")
        if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", str(r.get("tanggal_baca", ""))): err.append(f"{rid}: tanggal_baca bukan YYYY-MM-DD")
        for k in ("p_in", "p_out"):
            if not isinstance(r.get(k), (int, float)) or r[k] < 0: err.append(f"{rid}: {k} tidak valid")
        if r.get("p_cache") is not None and r["p_cache"] > r["p_in"]: err.append(f"{rid}: cache read > input")
        if r.get("p_out", 0) < r.get("p_in", 0): err.append(f"{rid}: output < input (cek ulang)")
        if r.get("ambang") is not None:
            L = r.get("long") or {}
            if not L: err.append(f"{rid}: ambang tanpa tarif long")
            elif L.get("p_in", 0) < r["p_in"] or L.get("p_out", 0) < r["p_out"]: err.append(f"{rid}: tarif long < short")
    return err
```

```text
15 baris, 0 masalah
uji negatif: ['x: url hilang/tidak https', 'x: tanggal_baca bukan YYYY-MM-DD', 'x: cache read > input', 'x: output < input (cek ulang)', 'x: ambang tanpa tarif long']
exit=0
```

### 4.4 `code/simulasi_routing.py` — [dijalankan]

Simulasi Monte Carlo (numpy `default_rng(0)`, 100.000 tugas) untuk router tak sempurna; parameter di §2.8.

```text
akurasi router 1.0: mutu_selalu_mahal=0.9403, biaya_selalu_mahal=0.2000, mutu_selalu_murah=0.7854, biaya_selalu_murah=0.0100, mutu_routing=0.9190, biaya_routing=0.0668
akurasi router 0.9: mutu_selalu_mahal=0.9403, biaya_selalu_mahal=0.2000, mutu_selalu_murah=0.7854, biaya_selalu_murah=0.0100, mutu_routing=0.9085, biaya_routing=0.0745
akurasi router 0.7: mutu_selalu_mahal=0.9403, biaya_selalu_mahal=0.2000, mutu_selalu_murah=0.7854, biaya_selalu_murah=0.0100, mutu_routing=0.8859, biaya_routing=0.0895
```

Nilai analitik untuk router sempurna: mutu \(0{,}7\times0{,}95 + 0{,}3\times0{,}85 = 0{,}920\), biaya \(0{,}7\times0{,}01 + 0{,}3\times0{,}2 = 0{,}067\): cocok dengan simulasi.

### 4.5 Membaca token yang ditagih dari respons API — [tidak dijalankan: API berbayar, tanpa kunci]

Nama field disalin dari dokumentasi resmi yang dibuka 24 Des 2026:
- OpenAI Responses API: `response.usage.output_tokens_details.reasoning_tokens` (guide reasoning). Token reasoning sudah termasuk di `output_tokens`: contoh resmi `input_tokens` 75, `output_tokens` 1.186 dengan `reasoning_tokens` 1.024, `total_tokens` 1.261. Rincian cache ada di `usage.input_tokens_details.cached_tokens` dan `cache_write_tokens` (R27).
- Anthropic Messages API: `usage.input_tokens`, `usage.output_tokens`, `usage.cache_read_input_tokens`, `usage.cache_creation_input_tokens`, dan `usage.server_tool_use.web_search_requests` (contoh JSON di halaman pricing). Total input = `cache_read_input_tokens + cache_creation_input_tokens + input_tokens` (R27).
- Gemini 4: `interaction.usage.total_cached_tokens` (Interactions API) atau `response.usage_metadata.cached_content_token_count` (`generateContent`) menurut R27; field thinking Gemini tidak dicek pada riset ini (lihat §15).

```python
# Sketsa (tidak dijalankan): ubah usage menjadi biaya dengan cost.py
from llm_mini.cost import muat_tabel, biaya_permintaan
T = muat_tabel("assets/data/harga-snapshot.json")      # atau sidecar riset
u = resp.usage                                        # objek usage Anthropic
r = biaya_permintaan(T["claude-opus-5-6"], n_baru=u.input_tokens,
                     n_cache=u.cache_read_input_tokens, n_tulis=u.cache_creation_input_tokens,
                     n_jawab=u.output_tokens)         # output_tokens sudah termasuk thinking
print(round(r.total, 6))
```

Jebakan: di Anthropic, `input_tokens` tidak termasuk token cache read/write (keduanya field terpisah); jangan dijumlah dua kali. Di OpenAI, jangan menambahkan `reasoning_tokens` ke `output_tokens` lagi.

### Kartu tambahan dari kode modul (orchestrator, gelombang 7)

**`llm_mini.cost.routing_tak_sempurna`**: `routing_tak_sempurna(p, r, akurasi_router, acc_hemat=(0.95, 0.4), acc_atas=(0.98, 0.85), biaya_router=0.0)` (inspect.signature `project/llm_mini/cost.py`, 26 Des 2026). Nilai harapan biaya relatif dan mutu routing dua tier dengan router yang benar pada peluang `akurasi_router`; pasangannya `hemat_routing` (router sempurna) dan `biaya_kaskade`. Contoh α 0,9, p 0,7, r 20: biaya relatif 0,373, mutu 0,9086.

**`numpy.random.Generator.random`**: `Generator.random(self, size=None, dtype=<class 'numpy.float64'>, out=None)` (inspect.signature di venv kursus (numpy 2.5.5, Python 3.12.10); kartu ditambahkan orchestrator 26 Des 2026 setelah builder M45 memakainya). Bilangan seragam di [0, 1); `rng.random(n) < p` membuat n kejadian Bernoulli berpeluang p di `code/simulasi_routing.py`.

**`numpy.ndarray.mean`**: `ndarray.mean(self, /, axis=None, dtype=None, out=None, **kwargs)` (inspect.signature di venv kursus (numpy 2.5.5, Python 3.12.10); kartu ditambahkan orchestrator 26 Des 2026 setelah builder M45 memakainya). Rata-rata elemen; pada array boolean hasilnya proporsi elemen yang benar, sehingga `(u < p).mean()` menaksir peluang (dipakai simulasi routing).

**`numpy.where`**: `where(condition, x=None, y=None, /)` (inspect.signature di venv kursus (numpy 2.5.5, Python 3.12.10); kartu ditambahkan orchestrator 26 Des 2026 setelah builder M45 memakainya). Memilih elemen dari x bila kondisi benar dan dari y bila salah, elemen demi elemen dengan broadcasting; dipakai simulasi routing untuk memilih tier per tugas.

## 5. Angka penting & praktik industri

### 5.1 Snapshot harga resmi (USD per 1 juta token, tarif Standard, dibaca 24 Des 2026)

| Model (ID API) | Input | Cache read | Tulis cache (pendek / panjang) | Output | Ambang & tarif tinggi | Batch | Mode cepat | Sumber |
|---|---|---|---|---|---|---|---|---|
| `gpt-6.3-astra` | 8 | 0,40 | 10 (30m) / 20 (12h) | 40 | > 272K: 16 / cache 0,80 / 60 | 4 / 20 | 16 / 80 | developers.openai.com/api/docs/pricing.md |
| `gpt-6.2-sol` | 2 | 0,10 | 2,50 / 5 | 10 | > 272K: 4 / 0,20 / 15 | 1 / 5 | 4 / 20 | sama |
| `gpt-6.1-terra` | 1 | 0,05 | 1,25 / 2,50 | 5 | > 272K: 2 / 0,10 / 7,50 | 0,50 / 2,50 (juga Flex) | 2 / 10 | sama |
| `gpt-6-luna` | 0,10 | 0,01 | 0,125 / 0,25 | 0,50 | > 272K: 0,20 / 0,02 / 0,75 | 0,05 / 0,25 (juga Flex) | 0,20 / 1 | sama |
| `claude-fable-5-2` | 8 | 0,20 | 10 (5m) / 16 (1h) | 40 | tidak ada | 4 / 20 | 16 / 80 | platform.claude.com/docs/en/about-claude/pricing |
| `claude-opus-5-6` | 4 | 0,20 | 5 / 8 | 20 | tidak ada | 2 / 10 | 8 / 40 (tercantum untuk Claude Models on Google Cloud, Anthropic managed) | sama |
| `claude-sonnet-5-6` | 2 | 0,10 | 2,50 / 4 | 10 | tidak ada | 1 / 5 | — | sama |
| `claude-haiku-5-5` | 0,10 | 0,01 | 0,125 / 0,20 | 0,50 | > 100K prompt: 0,50 / 0,05 / 0,625 / 1 / 2,50 | 0,05 / 0,25 | — | sama |
| `gemini-4-carbon` | 4 | 0,20 (implisit) | 0 sampai 11 Jan 2027 | 20 | tidak ada | 2 / 10 (juga Flex) | Priority 7,20 / 36 | ai.google.dev/gemini-api/docs/pricing.md.txt |
| `gemini-4-neon` | 3 | 0,15 | 0 | 15 | tidak ada | 1,50 / 7,50 | Priority 5,40 / 27 | sama |
| `gemini-helium` | 1,50 | 0,075 | 0 | 7,50 | tidak ada | 0,75 / 3,75 | Priority 2,70 / 13,50 | sama |
| `gemini-3.8-flash` | 0,75 (1,50 mulai 1 Jan 2027) | 0,075 (0,15) | — | 3,75 (7,50) | — | input 0,375 (output batch tidak dicatat) | — | sama |
| `deepseek-flash` (V4.1-Flash-1214) | 0,30 peak / 0,15 off-peak | 0,006 / 0,003 | — | 1,20 / 0,60 | tidak ada; konteks 1M, output maks 384K | — | — | api-docs.deepseek.com/quick_start/pricing |
| `deepseek-v4-pro` (V4-Pro-0813) | 1,32 / 0,66 | 0,044 / 0,022 | — | 3,96 / 1,98 | tidak ada | — | — | sama |
| `grok-4.7` | 2 | 0,50 | — | 6 | ≥ 200K prompt: 4 / 1 / 12; konteks 500K | — | — | docs.grok.com/developers/models.md |

Konsistensi dengan riset lain: harga Anthropic, OpenAI, Gemini, dan DeepSeek di atas sama dengan FACTS-RISET R00/R01/R27/R39/R40 (dibaca hari yang sama). Grok 4.7 tarif ≥ 200K ($4/$1/$12) kini terverifikasi (R27 mencatatnya "belum terverifikasi ulang").

### 5.2 Rasio dan pola harga (dihitung dari 5.1)

| Pola | Nilai | Catatan |
|---|---|---|
| Output/input | 5,00 untuk 12 model OpenAI, Anthropic, Google; 4,00 DeepSeek Flash; 3,00 DeepSeek V4 Pro dan Grok 4.7 | fakta harga |
| Cache read/input | 0,025 (Fable 5.2) · 0,05 (Astra, Sol, Terra, Opus/Sonnet 5.6, Gemini 4) · 0,10 (Luna, Haiku 5.5) · 0,02 (DeepSeek Flash) · 0,033 (V4 Pro) · 0,25 (Grok 4.7) | |
| Tulis cache | Anthropic 1,25× (5m) / 2× (1h); OpenAI 1,25× (30m) / 2,5× (12h); Gemini 4 0 sampai 11 Jan 2027 lalu 1,25× | |
| Batch | 0,5× (OpenAI, Anthropic, Google) | DeepSeek: tidak tercantum; xAI: Batch API ada untuk sebagian model, diskonnya tidak dicek |
| Mode cepat | OpenAI Fast 2×, Ultrafast 3× promosi → 6× mulai 1 Mar 2027; Anthropic 2×; Google Priority 1,8× | |
| Jendela latar | OpenAI 2h −30%, 8h −40% | khusus OpenAI |
| Residensi | Anthropic 1,1×; OpenAI +10% (model sejak 5 Mar 2026) | |
| Off-peak | DeepSeek 0,5× | |

### 5.3 Biaya per tugas di papan publik (hanya prosa; syarat data di bawah)

| Papan (tanggal) | Contoh angka | Syarat pemakaian data |
|---|---|---|
| Artificial Analysis Intelligence Index v5.1.1 (24 Des 2026, via R40) | Opus 5.6 (Max) indeks 65, $11,54/tugas; Fable 5.2 (Max) 62, $32,67; GPT-6.3 Astra (Max) 61, $8,71; Gemini 4 Neon (Xhigh) 59, $7,54; Sonnet 5.6 (Max) 59, $7,96; GPT-6.2 Sol (Max) 54, $1,14; GPT-6 Luna (Low) $0,0048 | ToS: "solely for your own personal, noncommercial use", tanpa reproduksi → **prosa saja** |
| ARC Prize (FACTS R25/R40) | GPT-6 Luna none 0,0% ($0,004) → max 59,3% ($0,062) | Legal Terms: pribadi/non-komersial → prosa saja |
| DeepSWE v1.1 (113 tugas, 22 Sep 2026) | GPT-6 Astra low 67,0% $1,60 · medium 72,8% $3,08 · high 73,2% $3,92 · xhigh 74,1% $4,43 · max 73,2% $7,50 | situs tidak mencantumkan lisensi → prosa saja |
| CursorBench (via data Epoch, model 21 Des 2026) | Opus 5.6 low 0,589 $2,27 · high 0,610 $3,25 · max 0,639 $15,62; Sonnet 5.6 high 0,537 $1,57 · max 0,589 $6,24 | mengikuti lisensi sumber (Cursor) → prosa saja |
| Aider Polyglot (21 Des 2024 – 3 Okt 2025) | gpt-5 high 88,0% $0,129/latihan; DeepSeek-V3.2-Exp (Reasoner) 74,2% $0,0058; termahal o1 (high) 61,7% $0,833 | repo Apache-2.0 → **boleh dibundel** (sidecar) |

Data Epoch sendiri (benchmark_data.zip, CC BY 4.0) tidak memuat kolom biaya untuk run Epoch; kolom biaya hanya ada di berkas `*_external.csv` yang mengikuti lisensi sumber aslinya.

### 5.4 Compute, chip, dan energi (hanya sumber kuat)

| Fakta | Nilai | Sumber |
|---|---|---|
| Puncak BF16 dense | A100 312, H100 SXM 989, B200 2.250, GB200 2.500 TFLOPS | FACTS-RISET R16 (nanochat `get_peak_flops`, mengutip torchtitan) |
| Memori dan lebar pita | H100 SXM 80 GB 3,35 TB/s; H200 141 GB 4,8 TB/s; DGX B200 1.440 GB, 64 TB/s total 8 GPU; MI355X 288 GB 8 TB/s | FACTS-RISET R39 (situs vendor) |
| Sewa on-demand 24 Des 2026 | H100 SXM Modal $4,29, RunPod $4,39, Lambda $4,59–4,79; B200 Modal $7,49, Lambda $7,69–7,89, RunPod $8,99; B300 Modal $8,99, RunPod $9,29, Lambda $9,50 | R39 (modal.com, lambda.ai, runpod.io) |
| Sewa B200 28 Mar 2026 | Modal $6,25, Lambda $6,69, RunPod $4,99, Nebius $5,50 | FACTS-RISET R16 (cs336.stanford.edu) |
| Throughput bersumber | SGLang PD+EP DeepSeek-V3, deployment 12 node × 8 H100 dengan prefill dan decode terpisah; fase decode diukur pada 9 node (EP72): 22.282 token/detik per node (batch 256, input 2.000; ringkasan blog: 52,3K input dan 22,3K output token/detik per node), klaim $0,20/1M output pada asumsi $2/jam | LMSYS 2025-05-05 (R39) |
| Batas decode batch 1 | Llama 3.1 8B bf16 di H100 SXM ≈ 208,6 token/detik | hitungan R39 |
| Energi pusat data | 415 TWh (±1,5% listrik dunia) 2024 → ±945 TWh 2030 → ±1.200 TWh 2035 (Base Case); AS 45%, Tiongkok 25%, Eropa 15%; tumbuh ±12%/th sejak 2017 | IEA, *Energy and AI* (2025), executive summary |
| Biaya training frontier | tumbuh 2,4×/tahun sejak 2016 (biaya hardware teramortisasi + energi) | Epoch AI (FACTS-RISET R16) |
| DeepSeek-V3 | 2,788 juta GPU-jam H800, $5,576 juta pada asumsi $2/GPU-jam, hanya run resmi | arXiv 2412.19437 (FACTS-RISET R16) |

### 5.5 Laju penurunan harga kemampuan setara

| Sumber | Metode | Laju |
|---|---|---|
| Epoch AI, 12 Mar 2025 | harga per token (3:1) model termurah yang mencapai ambang | 9×–900×/th; GPQA setara GPT-4: 40×/th |
| Epoch AI, 22 Sep 2026 | biaya nyata per soal, 5 benchmark, metode CAISI | 13×/th (47%/kuartal); 75×/th saat baru SOTA → 4,7×/th dua tahun kemudian |
| Gundlach dkk., arXiv 2511.23455v2 (23 Mar 2026) | biaya menjalankan benchmark (AA + Epoch) | 5–10×/th untuk skor tetap; algoritmik ±3×/th; biaya model frontier **naik** 3–18×/th |
| Du, arXiv 2603.28576 (30 Mar 2026, preprint) | OpenRouter + Epoch, 2020–2026 | ±600× total; waktu paruh tier hemat 1,10 th, menengah 1,55 th |
| Appenzeller (a16z, 2024), dikutip Epoch 2026 | harga per token | ±10×/th ("LLMflation"), sumber sekunder |

### 5.6 Aturan praktis (diberi label)

- *Aturan praktis:* hitung biaya per tugas dari 100–200 contoh sendiri sebelum memilih; papan publik hanya untuk menyusun daftar pendek.
- *Aturan praktis:* sisakan anggaran untuk token thinking; OpenAI menyarankan ruang ≥ 25.000 token untuk reasoning + output saat bereksperimen (fakta resmi), dan biayanya ditagih sebagai output.
- *Aturan praktis:* tetap di bawah ambang konteks bila memakai vendor bertebing; 3% konteks yang dipangkas di Astra bisa menghemat ±50%.
- *Aturan praktis:* pakai batch/jendela latar untuk pekerjaan yang boleh menunggu; diskon 30–50% lebih besar daripada hasil tawar-menawar model.
- *Aturan praktis:* evaluasi ulang pilihan model tiap kuartal; harga dan lineup berganti bulanan.

## 6. Perkembangan terbaru 2025–2026

Semua tanggal dari changelog/release notes resmi yang dibuka 24 Des 2026, kecuali disebut lain.

| Tanggal | Peristiwa | Mengapa penting untuk M45 |
|---|---|---|
| 2025-05-22 | Claude Opus 4 dan Sonnet 4 ($15/$75, $3/$15) | titik awal deret Anthropic |
| 2025-06-27 | OpenAI meluncurkan Priority processing | cikal bakal "mode cepat" |
| 2025-08-07 | GPT-5 family di API | awal era reasoning default |
| 2025-11-13 / 12-11 | GPT-5.1 ($1,25/$10) lalu GPT-5.2 ($1,75/$14) | harga flagship mulai naik lagi |
| 2025-11-24 | Claude Opus 4.5 ($5/$25) + parameter `effort` (beta) | Opus turun 3×; effort menjadi tombol biaya |
| 2026-02-05 / 02-07 | Opus 4.6 (1M beta); fast mode research preview "up to 2.5x as fast" | mode cepat Anthropic |
| 2026-03-05 | GPT-5.4 ($2,50/$15) | premi regional processing +10% berlaku untuk model OpenAI yang dirilis sejak tanggal ini |
| 2026-03-13 | Jendela 1M Opus 4.6/Sonnet 4.6 keluar beta **dengan harga standar** | hilangnya tebing konteks panjang Anthropic (kecuali Haiku 5.5) |
| 2026-04-16 | Claude Opus 4.7, harga sama $5/$25, tokenizer baru (±30% token lebih banyak) | kenaikan biaya terselubung per teks |
| 2026-04-24 | GPT-5.5 ($5/$30) | flagship OpenAI naik 2× dari GPT-5.4 |
| 2026-06-09 | Claude Fable 5 / Mythos 5 ($10/$50): tier baru di atas Opus | "flagship" bergeser ke atas |
| 2026-06-30 / 08-10 | Sonnet 5 harga intro $2/$10; 10 Agu: dijadikan standar (kenaikan ke $3/$15 per 1 Sep dibatalkan) | harga intro bisa dipertahankan atau dicabut |
| 2026-07-09 | GPT-5.6 Sol/Terra/Luna (tier bernama) | lineup per tier |
| 2026-07-30 | GPT-5.6 Luna −80%, Terra −20%; Priority processing diganti Fast mode | harga bisa turun sesudah rilis |
| 2026-08-21 | GPT-5.6 Sol promosi $4/$20 "at least through November 21, 2026" | kini kembali $5/$30 di halaman harga |
| 2026-09-03 | GPT-6 Astra $10/$50 (tanpa effort `none`, tanpa `temperature`) | puncak harga flagship OpenAI |
| 2026-09-21 | Grok 4.7 ($2/$6, ≥ 200K 2×; konteks 500K) | tebing konteks di vendor lain |
| 2026-09-22 | GPT-6 Sol dan GPT-6 Luna ($0,10/$0,50); Epoch "The plunging price of thought" (13×/th) | tier hemat termurah; kajian biaya nyata |
| 2026-10 | OpenAI cache 12 jam (tulis 2,5×) | pilihan TTL memengaruhi biaya |
| 2026-10-07 | Claude Haiku 5.5 ($0,10/$0,50, >100K $0,50/$2,50); cache read Sonnet 5.5 turun ke 0,05× | tier hemat 10× lebih murah dari Haiku 4.5 |
| 2026-10-13 | Gemini 4 Argon GA | — |
| 2026-11-10 | Gemini Carbon GA harga intro $2/$10 | — |
| 2026-11-17 | GPT-6.2 Astra $8/$40; jendela latar 2h/8h (−30%/−40%) public beta | diskon baru berbasis tenggat |
| 2026-12-01 | Carbon ke harga standar $4/$20; Argon deprecated (15 Des dialihkan ke Carbon dengan tarif Carbon); 2.5 Pro/Flash dialihkan otomatis | risiko vendor: model dan harga bisa berganti sepihak |
| 2026-12-11 | GPT-6.3 Astra $8/$40 | flagship OpenAI saat riset |
| 2026-12-21 | Claude Opus 5.6 ($4/$20) dan Sonnet 5.6 ($2/$10) | flagship praktis Anthropic saat riset |
| 2027-01-01 (terjadwal) | Gemini 3.8 Flash dan 3.6 Flash naik ke $1,50/$7,50 | contoh kenaikan harga model yang sudah ada |
| 2027-01-12 (terjadwal) | Gemini 4 mulai menagih tulis cache 1,25× | struktur cache berubah |
| 2027-03-01 (terjadwal) | OpenAI Ultrafast menjadi 6× Standard | premi kecepatan naik |

Riset: Gundlach dkk. v2 (23 Mar 2026) dan Du (30 Mar 2026) memformalkan dua arah harga; Epoch (22 Sep 2026) memakai biaya nyata per soal, bukan harga per token, karena reasoning model membuat dua besaran itu menyimpang.

## 7. Spesifikasi lab interaktif

Semua lab memakai fungsi JavaScript yang sama, `hitungBiaya(model, token, mode)`, dengan semantik persis §3.2 dan `cost.py` (ambang eksklusif kecuali xAI; total input termasuk cache read dan cache write). Data dari aset `harga-snapshot` (dibuat dari sidecar `harga_snapshot`, `pengubah_harga`, `deret_harga`, `harga_kemampuan_setara`, `biaya_per_tugas_aider`, `permukaan_biaya`, `pemilih_aturan`) dan `leaderboard-snapshot` (milik M40). Setiap lab menampilkan kotak "sumber dan tanggal: 24 Des 2026".

### 7.1 `lab-penjelajah-harga` — Penjelajah Harga (2D, aset nyata, kalkulator)

**Tujuan.** Menghitung biaya satu permintaan untuk beberapa model berdampingan dan melihat komponen mana yang dominan. *Yang harus disadari:* komponen yang paling menentukan sering token thinking dan keluaran, bukan masukan.

**Data.** `harga_snapshot` (15 model). Default tampil 6: GPT-6.3 Astra, Claude Opus 5.6, Gemini Carbon, GPT-6.2 Sol, Claude Haiku 5.5, `deepseek-flash`.

**Kontrol.**
| Kontrol | Rentang | Default |
|---|---|---|
| Token masukan total | 0–1.000.000 (slider log) | 20.000 |
| Porsi cache hit | 0–100% | 0% |
| Tulis cache | tidak / TTL pendek / TTL panjang | tidak |
| Token thinking | 0–128.000 | 4.000 |
| Token jawaban | 0–32.000 | 1.000 |
| Mode | standar / batch / cepat / latar 2h / latar 8h / off-peak | standar |
| Residensi data | mati / hidup (×1,1 Anthropic, ×1,10 OpenAI) | mati |
| Pilih model | centang 1–15 | 6 default |

**Algoritma.**
```text
untuk tiap model m terpilih:
  n_cache = round(masukan × porsi); n_baru = masukan − n_cache
  n_tulis = (tulis ≠ tidak) ? n_baru : 0 ; n_baru = (tulis ≠ tidak) ? 0 : n_baru
  bila mode tidak didukung m → tandai abu-abu + alasan; lanjut
  r = hitungBiaya(m, {n_baru, n_cache, n_tulis, n_think, n_jawab}, mode, residensi)
  gambar batang bertumpuk: masukan | cache | tulis | thinking | jawaban (USD)
urutkan batang menurut total; label "tarif Long aktif" bila r.tarif = long
```

**Visual.** Batang horizontal bertumpuk per model (warna konsisten per komponen di semua lab; thinking dan jawaban warna senada karena tarifnya sama); angka total di ujung; tooltip menampilkan rumus dengan angka. Panel kecil "porsi biaya keluaran = …%". Model dengan mode tak didukung digambar abu-abu dengan alasan ("jendela latar hanya OpenAI", "off-peak hanya DeepSeek", "batch tidak bisa digabung mode cepat").

**Vektor uji** (USD; dari sidecar `vektor_uji` dan hitungan tambahan [dijalankan]):
1. Sonnet 5.6, masukan 2.000, thinking 300, jawaban 500 → 0,012; mode batch → 0,006.
2. Opus 5.6, masukan 50.000 dengan cache 90% (45.000), thinking 8.000, jawaban 1.000 → 0,209 (masukan 0,020; cache 0,009; keluaran 0,180); residensi hidup → 0,2299.
3. GPT-6.3 Astra, input sama dengan no. 2 → 0,418; latar 2h → 0,2926.
4. Opus 5.6, tulis cache TTL pendek 50.000 token, jawaban 1.000 → 0,27 (tulis 0,25 + keluaran 0,02).
5. Fable 5.2 mode cepat, input sama dengan no. 2 → 0,818 (= 2 × 0,409).
6. `deepseek-flash` off-peak, masukan 2.000, thinking 300, jawaban 500 → 0,00078.

**Kasus tepi.** Masukan 0 (hanya output); porsi cache 100% dengan tulis cache (tidak masuk akal: tulis menimpa baca → beri peringatan); Haiku 5.5 tepat 100.000 vs 100.001; Gemini 4 tulis cache $0 sebelum 12 Jan 2027 (catatan tanggal); DeepSeek tidak punya batch di halaman yang dibaca.

### 7.2 `lab-permukaan-biaya-3d` — Permukaan Biaya (3D, kalkulator)

**Tujuan.** Melihat biaya sebagai fungsi panjang konteks dan effort. *Yang harus disadari:* biaya tidak naik mulus; ada tebing harga yang bisa dihindari dengan desain konteks.

**Data.** `harga_snapshot` + peta effort → token thinking dari `permukaan_biaya.effort_token_thinking` = {none 0, low 1.000, medium 4.000, high 12.000, xhigh 24.000, max 48.000}. **Peta ini asumsi ilustratif, bukan angka vendor**; tampilkan label itu dan izinkan pengguna mengubahnya. Jawaban tetap 1.000 token (dapat diubah).

**Algoritma.**
```text
grid x: konteks L = 10^a, a ∈ [3, 6] (60 titik log) + titik tepat di ambang±1
grid y: level effort (6 level, kategorikal)
z[L, e] = hitungBiaya(model, {n_baru: L, n_think: T(e), n_jawab: J}, standar)
mask z bila L > konteks maks model (Grok 4.7: 500.000)
gambar V3.surface; tebing = sisi vertikal antara L=A dan L=A+1
```

**Kontrol.** Model (Astra / Haiku 5.5 / Grok 4.7 / Opus 5.6 / Carbon), skala z (linier/log), token jawaban (0–8.000, default 1.000), tombol "pangkas ke bawah ambang" (menggeser titik penanda dari L ke A dan menampilkan selisih biaya), editor peta effort.

**Visual.** Permukaan 3D (x = log konteks, y = effort, z = USD); dinding tebing diberi warna peringatan; bidang transparan di x = ambang; titik penanda pengguna; panel 2D kecil "irisan pada effort terpilih". Model tanpa tebing (Opus 5.6, Carbon) tampil sebagai permukaan mulus sebagai pembanding.

**Vektor uji** (USD; konteks = [1K, 10K, 50K, 99K, 101K, 150K, 199K, 201K, 271K, 273K, 500K, 900K], jawaban 1.000):
1. Astra, medium (4.000 thinking) → [0,208; 0,28; 0,6; 0,992; 1,008; 1,4; 1,792; 1,808; 2,368; **4,668**; 8,3; 14,7] (tebing antara 271K dan 273K).
2. Haiku 5.5, none → [0,0006; 0,0015; 0,0055; 0,0104; **0,053**; 0,0775; 0,102; 0,103; 0,138; 0,139; 0,2525; 0,4525] (tebing 99K → 101K: ×5,1).
3. Grok 4.7, none → [0,008; 0,026; 0,106; 0,204; 0,208; 0,306; 0,404; **0,816**; 1,096; 1,104; 2,012; sel 900K di-mask] (tebing 199K → 201K).
4. Opus 5.6, medium → [0,104; 0,14; 0,3; 0,496; 0,504; 0,7; 0,896; 0,904; 1,184; 1,192; 2,1; 3,7] (mulus).
5. Pangkas Astra medium 280.000 → 270.000 token: 4,78 → 2,36 (hemat 50,6%).
6. Astra max pada 1K: 1,968 (thinking 48.000 mendominasi; input hanya 0,008).

**Kasus tepi.** Ambang inklusif xAI (200.000 tepat = tarif tinggi); konteks melebihi jendela (mask); effort "none" tidak tersedia di beberapa model (mis. GPT-6 Astra tidak mendukung `none` menurut changelog 3 Sep 2026; untuk GPT-6.3 Astra cek halaman model) → tampilkan catatan, jangan menyembunyikan baris.

### 7.3 `lab-kapabilitas-vs-biaya` — Kapabilitas vs Biaya per Tugas (2D, aset nyata)

**Tujuan.** Menyebar model pada skor terhadap biaya per tugas dan menggambar garis depan efisiensi. *Yang harus disadari:* kebanyakan model tidak berada di garis depan; memilih di garis depan sesuai kebutuhan adalah keputusan yang rasional.

**Data.**
- Mode utama "biaya per tugas nyata": `biaya_per_tugas_aider` (Aider Polyglot, 225 latihan coding, repo Apache-2.0; 69 entri dari 21 Des 2024 sampai 3 Okt 2025; 51 entri dengan biaya > 0). x = USD per latihan (`total_cost / test_cases`, di sidecar `usd_per_tugas = total_usd / n_tugas`; `test_cases` 225 untuk 63 run, 224 untuk 5 run termasuk o1 (high), 223 untuk 1 run), y = `pass_rate_2` (%).
- Mode pembanding "per token, Desember 2026": `leaderboard-snapshot` (M40; ECI Epoch CC BY 4.0) × harga campuran 3:1 dari `harga_snapshot`. Label wajib: "ini harga per token, bukan biaya per tugas".
- Kotak prosa (tanpa data dibundel): angka Artificial Analysis Des 2026 (§5.3) dengan tautan.

**Algoritma garis depan.**
```text
titik = entri dengan biaya > 0
urutkan menurut biaya naik (seri: skor turun)
best = −∞; depan = []
untuk p di titik: bila p.skor > best → depan.append(p); best = p.skor
garis tangga melalui depan; titik lain abu-abu ("didominasi")
A(c) = max skor dengan biaya ≤ c ; C(a) = min biaya dengan skor ≥ a
```

**Kontrol.** Slider anggaran per tugas c (log, $0,001–$1) yang menyorot A(c); slider target skor a yang menyorot C(a); filter rentang tanggal; sorot varian effort (gpt-5 low/medium/high; DeepSeek-V3.2-Exp Chat/Reasoner); tombol mode utama/pembanding.

**Visual.** Scatter log-x; garis tangga garis depan; label nama hanya untuk titik garis depan dan sorotan; anotasi "8 dari 51 model (15,7%) di garis depan"; garis putus penghubung varian effort satu model.

**Vektor uji** (dihitung dari sidecar, [dijalankan]):
1. Garis depan Aider (biaya naik): gpt-4o-mini-2024-07-18 (3,6%; $0,00144) → DeepSeek Chat V3 (prev) (48,4%; $0,0015) → Grok 3 Mini Beta (high) (49,3%; $0,00326) → DeepSeek-V3.2-Exp (Chat) (70,2%; $0,00389) → DeepSeek-V3.2-Exp (Reasoner) (74,2%; $0,0058) → gpt-5 (low) (81,3%; $0,04609) → gpt-5 (medium) (86,7%; $0,07864) → gpt-5 (high) (88,0%; $0,12926).
2. A(c): c = 0,002 → 48,4; 0,005 → 70,2; 0,01 → 74,2; 0,05 → 81,3; 0,1 → 86,7; 0,2 → 88,0.
3. C(a): a = 80 → gpt-5 (low) $0,04609; a = 85 → gpt-5 (medium) $0,07864.
4. Entri termahal: o1-2024-12-17 (high) $0,83257 untuk 61,7% (didominasi).
5. Mode pembanding (ECI vs harga campuran, 13 model berharga): garis depan Claude Haiku 5.5 (160,05; $0,20) → GPT-6.1 Terra (167,52; $2) → GPT-6.2 Sol (169,33; $4) → Gemini 4 Neon (170,89; $6) → Claude Opus 5.6 (174,70; $8); sama dengan R40.

**Kasus tepi.** 18 entri berbiaya 0 (model lokal/gratis/tidak tercatat) → tidak ikut garis depan, tampil di pita "biaya tidak diketahui"; `date` Aider adalah tanggal run, bukan tanggal rilis; format edit berbeda (diff/whole/architect) tetap satu harness; model tanpa harga di leaderboard-snapshot (GPT-Ada, Kimi K3.1 Pro, dsb.) tidak ikut garis depan pembanding.

### 7.4 `lab-tren-harga` — Harga dari Waktu ke Waktu (2D, aset nyata)

**Tujuan.** Membaca deret harga flagship dan tier hemat. *Yang harus disadari:* "AI makin murah" benar untuk kemampuan tertentu, tidak untuk model terdepan.

**Data.** `deret_harga` (7 seri, harga ID model pada halaman resmi + tanggal rilis + catatan perubahan) dan `harga_kemampuan_setara` (Epoch 2025: GPQA dan MMLU setara GPT-4-0314; 4 laju bersumber).

**Algoritma.**
```text
untuk tiap seri: titik (tanggal_rilis, h31 = (3·in + out)/4); garis tangga
tombol "per input/output": tampilkan in dan out terpisah
tombol "sesuaikan tokenizer": kalikan model Anthropic sejak Opus 4.7 dengan 1,3 (label: rata-rata resmi, bervariasi)
tombol "kemampuan setara": tambahkan seri Epoch (2023–2025) + kotak laju 2026
perubahan terjadwal (Gemini 3.8/3.6 Flash 2027-01-01): titik putus-putus
```

**Kontrol.** Centang seri; skala y log (default) / linier; tiga tombol di atas; geser tanggal.

**Visual.** Garis tangga per seri; anotasi peristiwa (tier Fable baru, tokenizer Opus 4.7, promosi GPT-5.6 Sol, Carbon intro → standar); kotak samping "dua arah harga": Gundlach (5–10×/th turun untuk skor tetap; 3–18×/th naik untuk frontier) dan Epoch 2026 (13×/th).

**Vektor uji** (hitungan [dijalankan]):
1. OpenAI flagship h31: gpt-4o 4,375 · gpt-4.1 3,5 · gpt-5.1 3,4375 · gpt-5.2 4,8125 · gpt-5.4 5,625 · gpt-5.5 11,25 · gpt-5.6-sol 11,25 · gpt-6-astra 20 · gpt-6.2-astra 16 · gpt-6.3-astra 16.
2. Rasio gpt-6.3-astra / gpt-5.1 = 4,655; gpt-6-luna / gpt-4o-mini = 0,762.
3. Anthropic teratas h31: 30 → 10 → 20 → 16; dengan tokenizer ×1,3 untuk Fable 5.2: 20,8.
4. Epoch GPQA setara GPT-4-0314: $37,50 (2023-03-14) → $0,12 (2024-12-13) = 312,5× dalam 1,752 tahun = 26,5×/th titik ujung (Epoch melaporkan 40×/th dari regresi).
5. Konversi kuartal → tahun: 47% → 12,67×; 66% → 74,83×; 32% → 4,68×.

**Kasus tepi.** Model yang tidak lagi tercantum di halaman harga (gpt-5, Gemini 2.5 Pro) tidak masuk seri (harga tidak terverifikasi); harga peluncuran gpt-4o ($5/$15) berbeda dari harga ID sekarang (catatan di titik); xAI grok-4.20 bertanggal dari nama snapshot (label).

### 7.5 `lab-pemilih-model` — Pemilih Model (2D)

**Tujuan.** Pembaca mengisi kebutuhan; lab memberi kandidat **tier dan jenis** beserta alasan dari aturan terbuka. Bukan rekomendasi merek; hasilnya kategori dan pertanyaan lanjutan. Panel kedua menghitung hemat routing (`s-routing`).

**Masukan.** mutu (rendah/sedang/tinggi/terdepan); tugas (klasifikasi/ekstraksi/chat/coding-agen/campuran/riset); latensi (real-time/interaktif/bebas); volume (rendah/sedang/tinggi); privasi (boleh/residensi/tidak boleh keluar); konteks (<100K/100K–272K/>272K); modalitas (teks/gambar/audio/video); perlu bobot terbuka (ya/tidak).

**Aturan** (semua tampil di layar beserta alasan; sidecar `pemilih_aturan`):
| ID | Syarat | Saran | Alasan |
|---|---|---|---|
| R1 | privasi = tidak boleh keluar | host sendiri model bobot terbuka | satu-satunya cara data tetap di jaringan; hitung TCO |
| R2 | privasi = residensi | API dengan opsi residensi (premi ±10%) atau host di region | Anthropic 1,1×; OpenAI +10% |
| R3 | latensi = bebas dan volume sedang/tinggi | batch (−50%) atau jendela latar (−30/−40%) | pekerjaan yang boleh menunggu tidak perlu tarif standar |
| R4 | latensi = real-time | tier hemat/menengah, effort rendah; mode cepat hanya bila mutu tinggi wajib | thinking menambah waktu; mode cepat premi ±2× |
| R5 | mutu = terdepan | tier flagship/atas; bandingkan 2–3 kandidat dengan biaya per tugas | kegagalan + ulang bisa lebih mahal dari model mahal |
| R6 | tugas klasifikasi/ekstraksi dan mutu rendah/sedang | tier hemat | tugas sempit biasanya cukup; buktikan dengan evaluasi |
| R7 | volume tinggi dan tugas campuran | routing/kaskade | hemat = p(1 − 1/r) |
| R8 | konteks 100K–272K atau > 272K | cek ambang tarif; vendor tanpa tebing, RAG, kompresi | Haiku 5.5 100K, Grok 4.7 200K, OpenAI 272K |
| R9 | modalitas ≠ teks | saring model yang mendukung modalitas | harga per menit/gambar ditambahkan |
| R10 | perlu bobot terbuka | model bobot terbuka; cek lisensi | MIT/Apache vs lisensi khusus |
| R11 | volume rendah | API, bukan host sendiri | GPU menganggur membuat biaya per token melonjak |
| R0 | tidak ada aturan aktif | tier menengah sebagai titik awal + evaluasi | mulai dari tengah, turun/naik berdasarkan hasil |

**Panel routing.** Slider p (0–1, default 0,7), r (1–100, default 20), biaya router (0–5% dari tier atas, default 0), akurasi tier hemat pada tugas mudah dan akurasi tier atas (default 0,95 dan 0,97). Keluaran: biaya relatif, hemat, mutu campuran. Mode kaskade: q eskalasi dan biaya verifikasi.

**Vektor uji.**
1. Bot FAQ bank (sedang, chat, real-time, tinggi, tidak boleh keluar, <100K, teks, tanpa bobot) → R1, R4.
2. Klasifikasi 2 juta tiket/bulan malam hari (sedang, klasifikasi, bebas, tinggi, boleh) → R3, R6.
3. Agen coding repo besar (terdepan, coding-agen, interaktif, sedang, boleh, > 272K) → R5, R8.
4. Asisten internal campuran (sedang, campuran, interaktif, tinggi, residensi) → R2, R7.
5. Prototipe kecil (sedang, chat, interaktif, rendah, boleh) → R11.
6. Ringkas video rapat, perlu fine-tune (tinggi, ekstraksi, bebas, sedang, boleh, 100K–272K, video, bobot terbuka) → R3, R8, R9, R10.
7. Routing p = 0,7, r = 20 → biaya relatif 0,335, hemat 0,665; dengan biaya router 0,01 → hemat 0,655; mutu campuran (0,95/0,97) → 0,956.
8. Kaskade q = 0,3, r = 20 → hemat 0,65; verifikasi 0,02 → 0,63.

**Kasus tepi.** Aturan saling bertentangan (R1 + R11: privasi menang, tampilkan peringatan "volume rendah membuat host sendiri mahal"); r = 1 → hemat 0; p = 0 → hemat negatif bila ada biaya router (tampilkan merah).

## 8. Spesifikasi gambar, diagram & storyboard video

Semua gambar SVG buatan sendiri; angka dari sidecar; kotak "sumber dan tanggal" di pojok.

**G1 Anatomi harga satu permintaan** (`s-anatomi-harga`). Diagram alir kiri → kanan: lima kotak token (input baru 5.000; cache read 45.000; cache write 0; thinking 8.000 — kotak bergaris putus "tidak terlihat, tetap ditagih"; jawaban 1.000) → masing-masing dikali tarif Opus 5.6 ($4; $0,20; $5; $20; $20 per 1 juta) → lima angka ($0,020; $0,009; $0; $0,160; $0,020) → penjumlah → "× pengali mode" (badge: batch ×0,5 · cepat ×2 · latar ×0,7/×0,6 · residensi ×1,1) → total $0,209. Di atas penjumlah, gerbang "N = 50.000 ≤ ambang?" dengan cabang "ya: tarif short / tidak: SEMUA token tarif long" dan contoh ambang (OpenAI > 272K, xAI ≥ 200K, Haiku 5.5 > 100K; Opus 5.6: tidak ada). Batang mini di bawah: porsi biaya (keluaran 86%). Sumber: halaman harga Anthropic, 24 Des 2026.

**G2 Dari harga per token ke biaya per tugas** (`s-satuan-biaya`, `s-biaya-per-tugas`). Tangga empat anak tangga: (1) harga per token ($/1M) → × token per permintaan (dipengaruhi tokenizer +x%, effort, panjang jawaban) → (2) biaya per permintaan → × permintaan per percobaan (langkah agen) → (3) biaya per percobaan c → ÷ peluang berhasil s, + verifikasi v → (4) biaya per tugas. Dua jalur paralel berwarna: Model A (c $0,05, s 0,9 → $0,056) dan Model B (c $0,01, s 0,3 → $0,033; dengan verifikasi $0,002 → $0,040). Catatan samping: "Astra 2× harga per token Opus 5.6, tetapi biaya per tugas indeks AA lebih rendah ($8,71 vs $11,54; R40)".

**G3 Deret harga dua tahun** (`s-tren-harga`). Grafik tangga, x = Des 2024 … Jan 2027, y = harga campuran 3:1 (log). Seri: OpenAI flagship (4,375 → 3,5 → 3,44 → 4,81 → 5,63 → 11,25 → 20 → 16), OpenAI hemat (0,2625 → 0,4625 → 0,45 → 0,20), Anthropic teratas (30 → 10 → 20 → 16, dengan bayangan ×1,3 tokenizer sejak Apr 2026), Anthropic Haiku (2 → 0,20), Google 3.8 Flash (1,50 → 3,00 putus-putus pada 1 Jan 2027). Inset kecil: seri Epoch "setara GPT-4 di GPQA" (37,50 → 0,12; 2023–2024) dalam warna abu-abu. Anotasi: "Fable 5: tier baru", "Opus 4.7: tokenizer +30%", "GPT-5.6 Luna −80%", "Carbon intro → standar". Diadaptasi dari data halaman harga resmi dan Epoch AI (CC BY 4.0).

**G4 Titik impas host sendiri vs API** (`s-terbuka-vs-api`). x = token per bulan (log, 10⁸–10¹¹), y = USD per bulan (log). Garis API miring: V × $0,20/1M, V × $0,2625/1M, V × $1,20/1M. Garis host: tangga datar $25.054/bulan per node 8×H100 ($4,29/jam × 8 × 730), naik satu anak tangga setiap 35.134 juta token (kapasitas pada utilisasi 60%, throughput 22.282 token/detik, LMSYS 2025). Tandai: "API $0,2625: tidak impas sebelum kapasitas habis" dan perpotongan untuk $1,20 (20.878 juta token/bulan; utilisasi 35,7%). Kotak biaya tersembunyi (engineer, redundansi, evaluasi ulang, idle). Label: "throughput bersumber 2025 di H100; hardware dan perangkat lunak Desember 2026 bisa lebih cepat" dan "angka decode per node dari deployment multi-node (prefill terpisah); satu node 8×H100 tidak muat DeepSeek-V3 FP8, jadi garis host adalah batas bawah".

**G5 Rantai nilai: chip → pusat data → model → token** (`s-compute-chip`). Rantai enam simpul dengan satu sampai dua angka bersumber per simpul: Chip (H100 SXM: 989 TFLOPS BF16 dense, 80 GB, 3,35 TB/s; B200 2.250 TFLOPS) → Sewa GPU (H100 $4,29–4,79/jam; B200 $7,49–8,99/jam, naik dari Maret 2026) → Pusat data (IEA: 415 TWh 2024 → ±945 TWh 2030) → Training (biaya run frontier ×2,4/tahun, Epoch; DeepSeek-V3 2,788 juta GPU-jam) → Serving (22.282 token/detik per node 8×H100, LMSYS) → Harga token ($0,10–$40 per 1 juta, snapshot) → Biaya per tugas (aplikasi). Catatan di bawah: "angka belanja modal industri tidak ditampilkan karena antar sumber sekunder bertentangan".

**G6 Pohon keputusan pemilihan model** (`s-memilih-model`). Pohon dari aturan §7.5: akar "Data boleh keluar jaringan?" → tidak: daun "host sendiri bobot terbuka (R1)"; residensi: "API + residensi / host di region (R2)"; ya → "Volume?" rendah: "API (R11)"; tinggi + tugas campuran: "routing/kaskade (R7)" → "Boleh menunggu?" ya: "batch/latar (R3)"; real-time: "tier hemat/menengah, effort rendah (R4)" → "Mutu?" terdepan: "flagship/atas, ukur biaya per tugas (R5)"; tugas sempit: "tier hemat (R6)" → cek kendala "konteks > 100K (R8)", "modalitas (R9)", "perlu bobot (R10)". Setiap daun memuat satu pertanyaan lanjutan. Tidak ada nama merek di daun.

**Storyboard video.** Spesifikasi tidak meminta kandidat video. Opsional untuk orchestrator, video penjelas 75 detik "Ke mana uangmu pergi dalam satu permintaan":
1. (0–10 dtk) Teks "Satu pertanyaan ke model frontier: berapa biayanya?"; ikon permintaan.
2. (10–25 dtk) Lima kotak token G1 muncul satu per satu dengan tarif Opus 5.6.
3. (25–35 dtk) Kotak thinking membesar: "8.000 token yang tidak kamu lihat = 77% tagihan".
4. (35–50 dtk) Slider konteks digeser melewati 272.000 pada Astra: angka melompat $2,38 → $4,65.
5. (50–65 dtk) Dua model: per token vs per tugas (c/s), urutan termurah berbalik.
6. (65–75 dtk) Penutup: "Hitung biaya per tugas, bukan harga per token"; sumber dan tanggal.

## 9. Kesalahan umum, miskonsepsi & tips debugging

### 9.1 Lima miskonsepsi wajib

| Miskonsepsi | Koreksi | Bukti |
|---|---|---|
| "Harga per juta token cukup untuk membandingkan model." | Bandingkan biaya per tugas: token per tugas, tokenizer, dan tingkat keberhasilan berbeda. | AA: Astra 2× harga per token Opus 5.6 tetapi biaya per tugas lebih rendah; tokenizer Anthropic +30%; pengukuran Indonesia r50k 1,80× o200k |
| "Harga AI selalu turun." | Turun untuk kemampuan setara; naik untuk tier terdepan; bisa naik untuk model lama. | flagship OpenAI 4,65× naik; Gemini 3.8/3.6 Flash ×2 per 1 Jan 2027; Gundlach: biaya frontier naik 3–18×/th |
| "Model termahal selalu pilihan teraman." | Pilih di garis depan sesuai kebutuhan; effort/model maksimum bisa lebih mahal tanpa lebih baik. | DeepSWE: Astra max $7,50 dan 73,2% vs xhigh $4,43 dan 74,1%; Aider: o1 (high) $0,833 untuk 61,7% didominasi |
| "Host sendiri gratis karena modelnya terbuka." | Bayar GPU per jam, engineer, redundansi; utilisasi menentukan. | 8×H100 $25.054/bulan; impas melawan `deepseek-flash` butuh utilisasi 163% |
| "Token thinking tidak ditagih." | Thinking ditagih sebagai output di ketiga vendor besar walau tidak terlihat. | kutipan resmi OpenAI, Anthropic, Google (§2.2) |

### 9.2 Gejala → penyebab → perbaikan

| Gejala | Penyebab paling mungkin | Perbaikan |
|---|---|---|
| Tagihan satu permintaan hampir 2× lipat padahal input hanya naik sedikit | melewati ambang (OpenAI > 272K termasuk cached; xAI ≥ 200K; Haiku 5.5 > 100K) | hitung total input termasuk cache; pangkas, ringkas, atau RAG; pilih vendor tanpa tebing |
| Biaya output jauh di atas estimasi | token thinking (effort tinggi) | baca `reasoning_tokens`/`output_tokens`; turunkan effort; uji effort per tugas |
| Cache tidak menghemat | prefiks berubah (timestamp di awal), di bawah minimum token, TTL habis; tulis cache dibayar terus (1,25×) | stabilkan prefiks; cek field cache = 0; pilih TTL sesuai jeda permintaan (M27) |
| Biaya dihitung dua kali | menjumlah `input_tokens` + cache padahal sudah terpisah, atau menambah `reasoning_tokens` ke `output_tokens` | ikuti definisi field §4.5 |
| Perbandingan model "murah" ternyata salah | tokenizer berbeda; harga promosi/intro; tanggal tabel berbeda | sesuaikan rasio token pada data sendiri; tulis tanggal setiap harga |
| Diskon batch tidak muncul | model hanya mendukung Batch API (bukan Flex); Anthropic batch tidak bisa digabung fast mode | cek baris `pengubah_harga` |
| Host sendiri lebih mahal dari rencana | asumsi utilisasi 100%; lupa engineer/redundansi; dibandingkan dengan API flagship tertutup | pakai throughput bersumber, utilisasi realistis, dan API model terbuka yang sama sebagai pembanding |
| Routing "hemat 70%" tetapi keluhan naik | hemat dihitung per permintaan, mutu tidak diukur, router salah arah pada tugas sulit | ukur biaya per tugas berhasil dan mutu berpasangan; margin non-inferioritas |
| Angka lab berbeda dengan papan publik | papan memakai effort/harness/cache berbeda; angka papan bergeser harian | sebut setelan dan tanggal; jangan mencampur harness |

### 9.3 Tips debugging tagihan
1. Rekonstruksi tagihan dari field usage per permintaan dengan `cost.py`; selisih > 1% berarti ada komponen yang terlewat (tool system prompt: Anthropic menambah 285–286 token untuk Opus/Sonnet 5.6 dan Haiku 5.5 bila ada tool; web search $10 per 1.000).
2. Simpan versi tabel harga (tanggal baca) bersama log; harga berubah tanpa mengubah kode.
3. Uji unit dengan vektor uji §7 sebelum mengubah kalkulator.
4. Pisahkan biaya per komponen di dasbor (masukan, cache, tulis, thinking, jawaban) supaya lonjakan langsung terlihat sumbernya (implementasi dasbor di M46 `s-kontrol-biaya`).
5. Hitung dengan float penuh; bulatkan hanya saat menampilkan (4–6 desimal untuk satu permintaan).

## 10. Bank soal kuis

Format: pertanyaan; opsi 0–3; **jawaban** (indeks 0-based); penjelasan. Harga dari snapshot 24 Des 2026.

1. Satu permintaan ke Claude Sonnet 5.6 ($2 input, $10 output per 1 juta token) memakai 2.000 token input, 300 thinking, dan 500 jawaban. Berapa biayanya?
   - 0: $0,0040 · 1: $0,0090 · 2: $0,0120 · 3: $0,0280
   - **Jawaban: 2.** \(2000\times2/10^6 + 800\times10/10^6 = 0{,}004 + 0{,}008\). Opsi 1 lupa thinking (hanya 500 jawaban: 0,004 + 0,005).
2. Di GPT-6.3 Astra ($8/$40; di atas 272.000 token input: $16/$60 untuk semua token), permintaan dengan 272.001 token input dan 5.000 token keluaran (thinking + jawaban) berbiaya kira-kira:
   - 0: $2,38 · 1: $2,58 · 2: $4,35 · 3: $4,65
   - **Jawaban: 3.** \(272001\times16/10^6 + 5000\times60/10^6 = 4{,}352 + 0{,}300\). Tarif Long berlaku untuk seluruh request, bukan hanya token di atas ambang.
3. Model murah berbiaya $0,01 per percobaan dengan peluang berhasil 0,3; model mahal $0,05 dengan peluang 0,9. Bila percobaan diulang sampai berhasil, berapa biaya harapan per tugas berhasil masing-masing?
   - 0: $0,010 dan $0,050 · 1: $0,033 dan $0,056 · 2: $0,003 dan $0,045 · 3: $0,030 dan $0,045
   - **Jawaban: 1.** Biaya harapan = c/s: 0,01/0,3 = 0,0333; 0,05/0,9 = 0,0556.
4. Tokenizer model B menghasilkan 30% lebih banyak token untuk teks yang sama. Harga input B $4 per 1 juta token, model A (tokenizer lama) $5. Per teks setara, B:
   - 0: 20% lebih murah · 1: sama · 2: ±4% lebih mahal · 3: 30% lebih mahal
   - **Jawaban: 2.** \(4\times1{,}3 = 5{,}2 > 5\): (5,2 − 5)/5 = +4%. Ini kasus Opus 5.6 vs Opus 4.6.
5. Router mengirim 70% tugas ke tier hemat yang 20× lebih murah; sisanya ke tier atas. Biaya router diabaikan. Berapa penghematan dibanding selalu memakai tier atas?
   - 0: 35,0% · 1: 66,5% · 2: 70,0% · 3: 95,0%
   - **Jawaban: 1.** Hemat = p(1 − 1/r) = 0,7 × 0,95 = 0,665. Batas atas hemat adalah p = 70%, bukan 95%.
6. Node 8×H100 disewa $4,29/jam per GPU, 730 jam/bulan. Biaya tetap per bulan (tanpa engineer) adalah:
   - 0: $3.132 · 1: $12.527 · 2: $25.054 · 3: $34.320
   - **Jawaban: 2.** 4,29 × 8 × 730 = 25.053,6. Opsi 0 adalah satu GPU.
7. Mana yang benar tentang token thinking per dokumentasi resmi Desember 2026?
   - 0: hanya ditagih bila ringkasannya ditampilkan · 1: ditagih sebagai input · 2: ditagih sebagai output walau tidak terlihat · 3: gratis untuk effort rendah
   - **Jawaban: 2.** OpenAI: "billed as output tokens"; Anthropic: "You pay for all thinking as output tokens, whether or not you see it"; Google: "Output price (including thinking tokens)".
8. Dengan cache 5 menit Anthropic (tulis 1,25×, baca 0,1× harga input), setelah berapa kali baca cache mulai menghemat dibanding tanpa cache?
   - 0: sesudah 1 baca · 1: sesudah 2 baca · 2: sesudah 5 baca · 3: tidak pernah
   - **Jawaban: 0.** 1,25 + 0,1n < 1 + n ⇔ n > 0,28. Untuk cache 1 jam (tulis 2×) baru sesudah 2 baca, sesuai pernyataan resmi Anthropic.
9. Harga campuran flagship OpenAI naik dari GPT-5.1 ($1,25/$10) ke GPT-6.3 Astra ($8/$40) dengan bobot input:output 3:1. Faktor kenaikannya kira-kira:
   - 0: 1,6× · 1: 3,2× · 2: 4,7× · 3: 6,4×
   - **Jawaban: 2.** (3·1,25 + 10)/4 = 3,4375; (3·8 + 40)/4 = 16; 16/3,4375 = 4,65.
10. Epoch AI (Sep 2026) melaporkan biaya untuk kinerja tetap turun ±47% per kuartal. Setara dengan faktor per tahun:
   - 0: ±1,9× · 1: ±4× · 2: ±13× · 3: ±47×
   - **Jawaban: 2.** 1/(1 − 0,47)⁴ = 1/0,0789 ≈ 12,7×. Penurunan per kuartal tidak dijumlahkan, tetapi dikalikan.
11. Tim kecil memproses 20 juta token per bulan dan mempertimbangkan menyewa satu H100 untuk model terbuka 8B, alih-alih API tier hemat $0,20 per 1 juta token. Kesimpulan yang paling tepat:
   - 0: host sendiri lebih murah karena model gratis · 1: API lebih murah: tagihan API ±$4/bulan vs sewa GPU ±$3.132/bulan · 2: keduanya sama · 3: host sendiri lebih murah bila memakai GPU lebih besar
   - **Jawaban: 1.** 20 × $0,20 = $4. GPU dibayar per jam walau menganggur; pada volume rendah utilisasi kecil membuat host sendiri jauh lebih mahal.
12. Pada papan Aider Polyglot (Apache-2.0), 8 dari 51 model berbiaya tercatat berada di garis depan efisiensi. Pernyataan yang paling tepat adalah:
   - 0: model di luar garis depan selalu buruk · 1: untuk setiap model di luar garis depan ada model lain yang skornya ≥ dan biaya per tugasnya ≤ · 2: garis depan selalu berisi model termahal · 3: garis depan tidak berubah dari waktu ke waktu
   - **Jawaban: 1.** Definisi didominasi. Model di luar garis depan bisa tetap dipilih karena kendala lain (privasi, lisensi, latensi), dan garis depan bergeser setiap ada rilis baru.

## 11. Latihan & rancangan kode pendamping

### 11.1 Latihan

1. **Tagihan bulanan dari log.** Diberi CSV sintetis 1.000 baris usage (kolom: model, input baru, cache read, cache write, thinking, jawaban, mode), hitung tagihan per model dengan `cost.py`, temukan permintaan yang melewati ambang konteks, dan hitung berapa hemat bila konteksnya dipangkas ke bawah ambang. Keluaran: tabel per komponen + daftar 10 permintaan termahal. (Data sintetis dibuat dengan seed tetap di latihan; tidak memakai API.)
2. **Harga per token yang disesuaikan tokenizer.** Tulis 20 paragraf Indonesia milikmu (atau ambil dari korpus kursus `korpus-mini-id`, fiktif dan bebas lisensi), hitung token dengan tiktoken (o200k) dan dua tokenizer model terbuka (tokenizer.json resmi), lalu hitung rasio rata-rata dan harga efektif per 1 juta "token o200k setara". Bandingkan peringkat murah–mahal sebelum dan sesudah penyesuaian.
3. **Merancang routing.** Dari 200 tugas berlabel mudah/sulit dengan hasil benar/salah per tier (data simulasi `simulasi_routing.py`), cari ambang router yang memaksimalkan hemat dengan syarat mutu tidak turun lebih dari 1 poin (uji berpasangan McNemar dari M40). Laporkan biaya per tugas berhasil, bukan per permintaan.

### 11.2 Rancangan berkas

| Berkas | Pemilik | Tujuan | Antarmuka | Tingkat verifikasi | Keluaran yang diharapkan |
|---|---|---|---|---|---|
| `project/llm_mini/cost.py` | M45 | kalkulator biaya permintaan dan tugas dari tabel harga berformat data (cache baca/tulis, thinking, tarif konteks panjang, batch, mode cepat, jendela latar, off-peak, residensi) | `HargaModel`, `RincianBiaya` (properti `total`), `muat_tabel(sumber)`, `biaya_permintaan(m, n_baru, n_cache=0, n_tulis=0, n_think=0, n_jawab=0, mode="standard", ttl="pendek", latar=None, geo=1.0)`, `biaya_per_tugas(biaya_percobaan, s, k=None, biaya_verifikasi=0.0)`, `harga_setara_tokenizer(harga, x)`, `hemat_routing(p, r, biaya_router=0.0)`, `biaya_kaskade(q_eskalasi, r, biaya_verifikasi=0.0)`, `impas_host(harga_jam, n_gpu, api_per_1M, tok_s, u_maks=0.6, ops_bulan=0.0, jam_bulan=730.0)` | [dijalankan]: pustaka standar saja | `pytest project/tests/test_cost.py` lolos; 27 vektor uji sidecar cocok (toleransi 1e-6 USD) |
| `project/tests/test_cost.py` | M45 | uji unit | memuat vektor uji (salin ke `project/tests/data/harga_m45.json` agar tidak bergantung pada `research/`) | [dijalankan] | semua lolos < 1 detik |
| `modules/m45-ekonomi-model/code/validasi_harga.py` | M45 | memastikan setiap baris snapshot punya URL https dan tanggal YYYY-MM-DD; harga masuk akal; tarif long ≥ short | `validasi(rows) -> list[str]`; CLI `python validasi_harga.py <json>`; exit 1 bila ada masalah | [dijalankan] | "15 baris, 0 masalah"; uji negatif menangkap 5 masalah |
| `modules/m45-ekonomi-model/code/simulasi_routing.py` | M45 | Monte Carlo routing dengan router tak sempurna; pembanding selalu-mahal/selalu-murah | `simulasi(n, p_mudah, c_mahal, r, acc_murah, acc_mahal, akurasi_router, seed) -> dict` | [dijalankan] numpy | akurasi 0,9 → mutu 0,9085, biaya 0,0745 (seed 0) |

Catatan builder: `cost.py` tidak boleh membaca jam sistem atau mengambil harga dari internet; tabel harga adalah data bertanggal. Semua fungsi mengembalikan USD float; pembulatan hanya di tampilan.

## 12. Video YouTube terverifikasi

Diverifikasi dengan `node tools/yt-verify.mjs` pada 24 Des 2026 (semua `ok: true`, playability OK, embeddable true).

| ID | Judul persis | Kanal | Durasi | Tanggal | Bahasa | Bagian | Alasan cocok | Bukti |
|---|---|---|---|---|---|---|---|---|
| prGP0huECPo | Without Caching, Your AI Agent Costs 10x More - George Cameron, Artificial Analysis | AI Engineer | 19:42 | 2026-11-03 | EN | `s-biaya-per-tugas`, `s-anatomi-harga`, `s-tren-harga`, `s-memilih-model` | biaya per tugas agen: input, laju cache hit, jumlah langkah, effort; contoh tugas ±$21 dengan cache vs > $200 tanpa cache; cara menyusun daftar pendek model | chapter: 8:53 Intelligence gets about 10x cheaper every year · 10:18 Breaking down the cost of an agent task · 12:59 Why caching matters so much · 13:38 Reasoning effort and cost · 15:30 Making the trade-off decision · 18:12 How to shortlist and benchmark models |
| QHBjufYK8TA | The State of Model Routing — NVIDIA, Cognition, OpenRouter | AI Engineer | 48:17 | 2026-08-06 | EN | `s-routing`, `s-memilih-model` | panel praktisi: mengapa routing naif per jenis tugas rapuh pada agen, berbagi konteks tanpa membayar dua kali, router di produk nyata, ekonomi cache dan host sendiri | chapter: 9:42 Why naive task based routing is fragile · 11:48 Sharing context without paying for it twice · 26:41 How a heartbeat created the auto router · 29:43 Routing between local and cloud · 35:00 Cache duration and self hosting economics |
| 9tvJ_GYJA-o | Mastering LLM Inference Optimization From Theory to Cost Effective Deployment: Mark Moyou | AI Engineer | 33:39 | 2025-01-01 | EN | `s-terbuka-vs-api`, `s-compute-chip` | menghitung ukuran deployment sendiri: GPU, kuantisasi, paralelisme, anggaran KV cache, prediksi panjang token, dan efeknya pada biaya | deskripsi: "Understanding how to effectively size a production grade LLM deployment requires understanding of the model(s), the compute hardware, quantization and parallelization methods, KV Cache budgets…" (tanpa chapter; rekaman World's Fair 2024, diunggah 1 Jan 2025) |
| U7ZYBCcdJPg | Tokens Are the Cheap Part — Steve Jamison, Jellyfish | AI Engineer | 17:31 | 2026-10-13 | EN | `s-satuan-biaya`, `s-biaya-per-tugas` | satuan biaya per hasil (per merged PR) yang menggabungkan gaji dan token; data observasional, bukan kausal (dinyatakan di deskripsi) | chapter: 2:48 Add developer salaries to the cost model · 4:15 Allocated cost per merged pull request · 15:02 Questions to ask before capping token spend |
| 48YUYDjwfYY | Stop Rationing Tokens: Let the Harness Pick the Model — Kimchi by Cast AI | AI Engineer | 18:08 | 2026-10-02 | EN | `s-routing`, `s-biaya-per-tugas` | contoh vendor: ukur biaya per tugas, biarkan harness memilih model per tugas; klaim "2.5x savings in 3 months" adalah klaim vendor | chapter: 3:05 Cost per token vs cost per task · 4:30 A harness that picks the model · 4:49 Results: 2.5x savings in 3 months · 7:23 How the harness works |

Kandidat yang diverifikasi tetapi tidak dipilih: gFyBdBm0AGo (System Design for Next-Gen Frontier Models — Dylan Patel, SemiAnalysis; rekaman 2024, hardware sudah usang untuk Des 2026), sRpqPgKeXNk (Trends Across the AI Frontier — George Cameron, 2025; digantikan prGP0huECPo), Bck7ABCZRZI (Stop Renting Your Cognitive Infrastructure; 7:51, opini tanpa chapter dan tanpa angka bersumber).

## 13. Referensi

**Dokumentasi dan halaman harga vendor (semua dibuka 24 Des 2026)**
- OpenAI, Pricing: https://developers.openai.com/api/docs/pricing.md [dicek]
- OpenAI, Reasoning guide: https://developers.openai.com/api/docs/guides/reasoning.md [dicek]
- OpenAI, Background mode (completion window): https://developers.openai.com/api/docs/guides/background.md [dicek]
- OpenAI, Changelog: https://developers.openai.com/api/docs/changelog.md [dicek]
- Anthropic, Pricing: https://platform.claude.com/docs/en/about-claude/pricing [dicek]
- Anthropic, Thinking: https://platform.claude.com/docs/en/build-with-claude/thinking [dicek]; Extended thinking: https://platform.claude.com/docs/en/build-with-claude/extended-thinking [dicek]
- Anthropic, Release notes: https://platform.claude.com/docs/en/release-notes/overview [dicek]
- Google, Gemini Developer API pricing: https://ai.google.dev/gemini-api/docs/pricing.md.txt (dialihkan ke aistudio.google.com/docs/pricing.md) [dicek]
- Google, Gemini API changelog: https://ai.google.dev/gemini-api/docs/changelog.md.txt [dicek]
- DeepSeek, Models & Pricing: https://api-docs.deepseek.com/quick_start/pricing [dicek]
- xAI, Models and pricing: https://docs.grok.com/developers/models.md [dicek]; Release notes: https://docs.grok.com/developers/release-notes [dicek]

**Kajian harga dan biaya**
- Epoch AI (2025-03-12). LLM inference price trends. https://epoch.ai/data-insights/llm-inference-price-trends [dicek]
- Epoch AI (2026-09-22). The plunging price of thought. https://epoch.ai/publications/the-plunging-price-of-thought [dicek]; kode dan data https://github.com/droodman/inference-cost (README dibaca; tidak ada berkas LICENSE) [dicek]
- Epoch AI. Benchmark data (CC BY 4.0): https://epoch.ai/data/benchmark_data.zip [dicek]
- Gundlach, H., Lynch, J., Mertens, M., Thompson, N. (2025; v2 23 Mar 2026). The Price of Progress: Price Performance and the Future of AI. arXiv 2511.23455. https://arxiv.org/abs/2511.23455 [dicek]
- Du, M. (2026). Tiered Super-Moore's Law: Price Evolution, Production Frontiers, and Market Competition in Large Language Model Inference Services. arXiv 2603.28576 (preprint). https://arxiv.org/abs/2603.28576 [dicek]
- Pan, G., Chodnekar, V., Roy, A., Wang, H. (2025). A Cost-Benefit Analysis of On-Premise Large Language Model Deployment: Breaking Even with Commercial LLM Services. arXiv 2509.18101. https://arxiv.org/abs/2509.18101 [dicek] (abstrak saja; angka periode impas di badan paper tidak dibaca)
- IEA (2025). Energy and AI — Executive summary. https://www.iea.org/reports/energy-and-ai/executive-summary [dicek]

**Routing**
- Ong, I., Almahairi, A., Wu, V., Chiang, W.-L., Wu, T., Gonzalez, J. E., Kadous, M. W., Stoica, I. (2024). RouteLLM: Learning to Route LLMs with Preference Data. arXiv 2406.18665. https://arxiv.org/abs/2406.18665 [dicek]
- Chen, L., Zaharia, M., Zou, J. (2023). FrugalGPT: How to Use Large Language Models While Reducing Cost and Improving Performance. arXiv 2305.05176. https://arxiv.org/abs/2305.05176 [dicek]
- Ding, D., Mallick, A., Wang, C., Sim, R., Mukherjee, S., Ruhle, V., Lakshmanan, L. V. S., Awadallah, A. H. (2024). Hybrid LLM: Cost-Efficient and Quality-Aware Query Routing. arXiv 2404.14618. https://arxiv.org/abs/2404.14618 [dicek]

**Papan biaya per tugas**
- Aider LLM Leaderboards, data `polyglot_leaderboard.yml` (repo Apache-2.0): https://raw.githubusercontent.com/Aider-AI/aider/main/aider/website/_data/polyglot_leaderboard.yml [dicek]
- DeepSWE: https://deepswe.datacurve.ai/ [dicek] (tanpa pernyataan lisensi)
- WeirdML v3: https://htihle.github.io/weirdml.html [dicek] (tanpa pernyataan lisensi)
- Artificial Analysis leaderboard dan Terms of Use: angka dan syarat dari R40 (dibaca R40 pada 24 Des 2026; tidak dibuka ulang oleh R45)

**Riset kursus yang dipakai ulang:** R16 (biaya training, chip), R27 (harga cache, field usage), R39 (harga GPU, throughput, roofline), R40 (papan publik, ECI, syarat data), R00/R01 (lineup).

**Cara membaca sumber terpenting**
- *Epoch, "The plunging price of thought".* Baca dulu bagian "Data": metode CAISI mengubah satu transkrip benchmark menjadi kurva biaya–akurasi dengan memotong jawaban pada anggaran token. Lalu "Modeling": dua frontier empiris \(A(t,c)\) dan \(C(t,a)\) yang bertangga dan karena itu berisik. Perhatikan peringatan penulis: benchmaxxing, pengguna nyata tidak berpindah model secepat frontier, dan data tiga tahun. Angka 13×/tahun adalah rata-rata; laju per domain dan per umur level kinerja sangat berbeda.
- *Gundlach dkk.* Kontribusi utamanya memisahkan dua arah: biaya untuk skor tetap turun 5–10×/tahun, tetapi biaya menjalankan model frontier naik 3–18×/tahun. Pakai untuk menjawab "apakah AI makin murah?": jawabannya bergantung apakah kamu membeli kemampuan tetap atau kemampuan terdepan.
- *RouteLLM.* Router dilatih dari data preferensi (Chatbot Arena) untuk memilih antara satu model kuat dan satu model lemah; klaim ">2× hemat" bergantung pasangan model dan benchmark. Hal yang bisa dipakai kembali: kurva biaya–mutu dengan ambang router sebagai tombol.
- *FrugalGPT.* Tiga strategi: adaptasi prompt, aproksimasi LLM, dan kaskade. "Hingga 98%" adalah hasil terbaik pada dataset tertentu dengan harga API 2023; yang abadi adalah struktur kaskade + penilai jawaban.
- *Halaman harga vendor.* Baca catatan kaki dan bagian "Long context", "Batch", "Fast", dan "Data residency"; tabel utama saja menyembunyikan tebing dan pengali.

## 14. Glosarium modul

Istilah milik M45 (persis seperti `meta.terms`):
- **Harga per token**: tarif daftar vendor untuk satu kategori token (input, cache read, tulis cache, output), biasanya ditulis per 1 juta token; tarif, bukan ongkos pekerjaan.
- **Biaya per tugas**: total biaya semua permintaan dan percobaan ulang yang dibutuhkan untuk satu keluaran yang diterima; biaya harapan = biaya per percobaan ÷ peluang berhasil (+ verifikasi).
- **Tarif konteks panjang**: tarif lebih tinggi yang berlaku bila total input sebuah permintaan melewati ambang (OpenAI > 272.000, xAI ≥ 200.000, Claude Haiku 5.5 > 100.000 token); biasanya berlaku untuk semua token permintaan itu.
- **Mode batch**: pengiriman permintaan secara asinkron dengan diskon (50% di OpenAI, Anthropic, Google) sebagai ganti hasil yang tidak segera.
- **Mode cepat**: layanan berprioritas atau berkecepatan output lebih tinggi dengan premi (OpenAI Fast 2×, Ultrafast 3–6×; Anthropic fast mode 2×; Google Priority 1,8×).
- **Routing model**: memilih model per permintaan (mis. tugas mudah ke tier hemat, sulit ke tier atas) untuk menekan biaya per tugas tanpa menurunkan mutu melewati batas yang ditetapkan.
- **Total biaya kepemilikan**: seluruh biaya menjalankan model sendiri dalam satu periode: sewa atau penyusutan GPU, engineer dan on-call, penyimpanan, jaringan, redundansi, evaluasi dan pembaruan model.
- **Harga kemampuan setara**: harga termurah yang tersedia pada suatu tanggal untuk mencapai skor minimal tertentu pada benchmark tertentu; \(C(t,a)=\min\{c_i: a_i\ge a, t_i\le t\}\).
- **Belanja compute**: pengeluaran untuk daya komputasi, berupa sewa per jam (opex) atau pembelian chip dan pusat data (capex); angka industrinya antar sumber sekunder sering bertentangan.

Istilah tambahan (belum dimiliki modul lain):
- **Biaya per permintaan**: biaya satu panggilan API = Σ token per kategori × tarifnya × pengali mode.
- **Tebing harga**: lompatan biaya tak kontinu ketika satu token tambahan memindahkan seluruh permintaan ke tarif konteks panjang.
- **Jendela latar**: pilihan tenggat penyelesaian di OpenAI Responses API (`2h`, `8h`) dengan diskon 30% dan 40%.
- **Tarif off-peak**: tarif lebih murah di luar jam sibuk vendor (DeepSeek: 50% di luar 01:00–04:00 dan 06:00–10:00 UTC hari kerja).
- **Premi residensi data**: tambahan harga agar inferensi diproses di wilayah tertentu (Anthropic 1,1×, OpenAI +10%).
- **Kaskade model**: semua permintaan dicoba dulu di model murah, lalu hanya yang gagal verifikasi dieskalasi ke model mahal.
- **Titik impas**: volume token per bulan saat biaya host sendiri sama dengan biaya API untuk volume itu.
- **Harga intro**: harga sementara saat peluncuran yang bisa dicabut atau dijadikan standar (contoh: Gemini Carbon $2/$10 → $4/$20; Sonnet 5 $2/$10 dijadikan standar).

Istilah terkait milik modul lain (tautkan, jangan didefinisikan ulang): Token thinking dan Reasoning effort (M25), Prompt caching (M27), Prefix caching dan Utilisasi (M39), Garis depan Pareto dan Harga campuran (M40, istilah tambahan R40), Gateway LLM (M46), Tokenizer (M06).

## 15. Catatan ketidakpastian & koreksi

### 15.1 Belum terverifikasi atau berbatas
1. **Peta effort → token thinking** (none 0 … max 48.000) di `lab-permukaan-biaya-3d` adalah asumsi ilustratif; tidak ada vendor yang menerbitkan pemetaan tetap. Angka bersumber yang bisa dikutip di prosa: DeepSWE GPT-6 Astra xhigh ±30 ribu token output per tugas (29 langkah).
2. **Angka Artificial Analysis bergeser harian** dan diambil dari R40 (tidak dibuka ulang); pakai hanya di prosa dengan tanggal baca.
3. **Throughput host sendiri** berasal dari 2025 (LMSYS, H100, DeepSeek-V3) dan dari roofline R39 (perkiraan, bukan ukuran). Perangkat lunak dan hardware Desember 2026 kemungkinan lebih cepat; label wajib di G4.
4. **Harga peluncuran GPT-5.6 Luna/Terra** tidak dibaca langsung; changelog hanya menulis turun 80% dan 20% pada 30 Jul 2026 (turunan: ±$1,00/$6,00 dan ±$2,50/$15, belum terverifikasi).
5. **Harga model yang sudah hilang dari halaman harga** (gpt-5, o1, Gemini 2.5 Pro, Gemini 4 Argon) tidak diverifikasi; arsip Wayback menolak (HTTP 429). Seri `deret_harga` hanya memuat ID yang masih tercantum.
6. **Tanggal Grok 4.20/4.5/4.6** tidak terlihat di catatan rilis yang dibaca (hanya Grok 4.7: 21 Sep 2026); tanggal grok-4.20-0309 diambil dari nama snapshot.
7. **Mode cepat Opus 5.6 di Claude API langsung**: halaman harga menulis harga $8/$40 "apply on Claude Models on Google Cloud (Anthropic managed)"; ketersediaan di API first-party tidak dipastikan.
8. **Lisensi data Epoch "plunging price"**: repo `droodman/inference-cost` tanpa berkas LICENSE; datanya tidak dibundel. Tabel Epoch 2025 dipakai dengan atribusi atas dasar pernyataan CC BY 4.0 di README data Epoch (orchestrator dapat memutuskan lain).
9. **IEA**: tanggal terbit laporan tidak tertangkap di teks yang dibaca (diketahui 2025); angka 415/945/1.200 TWh dari executive summary.
10. **Field thinking Gemini** di `usage_metadata` tidak dicek.
11. **Du (arXiv 2603.28576)** adalah preprint satu penulis; angka "600×" dan dekomposisi TFP 103,7% jangan disajikan setara dengan Epoch.

### 15.2 Koreksi terhadap spesifikasi
1. **`lab-kapabilitas-vs-biaya` meminta "biaya per tugas dari snapshot papan publik bertanggal".** Per 24 Des 2026, papan yang memuat biaya per tugas model terbaru (Artificial Analysis, ARC Prize) melarang reproduksi, dan yang lain (CursorBench, DeepSWE, FrontierSWE, WeirdML) tidak menyatakan lisensi. Usulan: mode utama memakai Aider Polyglot (Apache-2.0; 69 entri sampai 3 Okt 2025, dilabeli "historis"), mode pembanding memakai `leaderboard-snapshot` M40 (ECI CC BY 4.0 × harga resmi, dilabeli "per token"), dan angka Desember 2026 hanya di prosa.
2. **"Lompatan tarif di atas ambang konteks"**: per 24 Des 2026 tebing hanya ada di OpenAI (272K), xAI (200K), Claude Haiku 5.5 (100K), dan Gemini 3.1 Pro Preview (200K). Claude 4.6 ke atas (kecuali Haiku 5.5) sejak 13 Mar 2026 dan Gemini 4 bertarif datar. Lab harus menampilkan model tanpa tebing sebagai pembanding.
3. **Rumus biaya permintaan di spesifikasi** perlu suku tulis cache \(n_w h_{\text{tulis}}\) (Anthropic 1,25×/2×, OpenAI 1,25×/2,5×; Gemini 4 mulai 12 Jan 2027).
4. **"Jendela latar"** hanya ada di OpenAI (background completion window `2h`/`8h`, public beta sejak 17 Nov 2026). **"Mode cepat"** bernama Fast mode di OpenAI (pengganti Priority processing sejak 30 Jul 2026) dan Anthropic, tetapi "Priority" (1,8×) di Google.
5. **`s-terbuka-vs-api` bersinggungan dengan M39** (`lab-self-host-vs-api` di `s-kapasitas-biaya`). M45 cukup G4 + keputusan TCO/lisensi/privasi, dengan tautan ke lab M39.
6. **`lab-kapabilitas-vs-biaya` vs M40 `lab-kapabilitas-biaya-3d`**: keduanya memakai `leaderboard-snapshot`; pembeda M45 adalah sumbu biaya per tugas nyata (Aider) dan anggaran per tugas \(A(c)\).

### 15.3 Koreksi terhadap pramuka dan FACTS
1. Pramuka S1 §8.2 "Estimasi ulang Epoch (Sep 2026) ≈13× per tahun" kini **terverifikasi primer** (Epoch, 22 Sep 2026). "Indeks harga tertimbang pemakaian $0,97 per 1M (2026-09-01)" **tidak ditemukan** di halaman primer itu. "≈600× 2020–2026" berasal dari Du (arXiv 2603.28576), bukan Epoch.
2. S1 §1.1 "Anthropic, OpenAI, Google sama-sama menjual fast mode (≈2× harga)": Google menyebutnya Priority dan pengalinya 1,8×.
3. S1 §8.1 menulis gpt-5.6-sol $5/$30 tanpa catatan: harga promosi $4/$20 berlaku 21 Agu – setidaknya 21 Nov 2026; halaman 24 Des 2026 kembali $5/$30.
4. R27 mencatat tarif Grok 4.7 di atas 200K "belum terverifikasi ulang": kini terverifikasi $4 / cached $1 / $12, ambang inklusif (≥ 200.000).
5. FACTS §4 (harga cache) konsisten; tambahan: cache read DeepSeek V4 Pro ±3,3% (0,044/1,32).
6. S1 §1.1 menyebut OpenAI "max input 922.000" untuk Astra/Luna; tidak dicek ulang di riset ini, sehingga lab membatasi grid pada 900.000 token.

### 15.4 Koreksi dari build dan review M45 (26 Des 2026)
- **Semantik tulis cache:** sidecar menulis tulis cache Gemini 4 = 0 dan DeepSeek/xAI = null, dan `cost_ref` riset menagihnya $0. Halaman harga Google menulis "Starting January 12, 2027, cache writes on all Gemini 4 models cost 1.25x your service tier's base input rate": sebelum tanggal itu hanya tidak ada **premi** tulis, sedangkan token yang ditulis tetap ditagih sebagai input biasa. `cost.py` dan lab kini menagihnya dengan tarif input; angka sidecar tidak diubah.
- `validasi_harga.py` mendapat pemeriksaan keenam (jenis ambang inklusif/eksklusif wajib tertulis); uji negatif menangkap 6 masalah, bukan 5 seperti §4.3. Default stub `HargaModel(inklusif=True)` berarti '≥', padahal per 24 Des 2026 hanya xAI yang inklusif; `muat_tabel()` mengisinya dengan benar dari aset.
- §7.5 vektor 7 ("mutu campuran 0,95/0,97 → 0,956") memakai model akurasi lain daripada simulasi §2.8. Lab Routing memakai model empat akurasi dari simulasi (α 0,9: biaya relatif 0,373, mutu 0,9086, cocok dengan Monte Carlo); vektor 7 tetap direproduksi di selftest. Penurunan mutu routing ditulis persis: 0,9403 → 0,9085 = 3,2 poin; router sempurna pun 0,9403 → 0,9190 (−2,1 poin).
- Tokenizer (`token_banding.py`, tiktoken 0.14.0, teks lain): r50k/o200k = 1,68× (riset 1,80× pada paragraf 476 karakter); untuk baris angka cl100k paling boros (54 vs o200k 52 token). Tombol "pangkas ke bawah ambang" memakai margin 2.000 token (Astra 270.000): 4,78 → 2,36, hemat 50,6% (tepat ke 272.000 memberi 50,3%). Contoh baru berlabel dari `cost.py`: rata-rata panjang konteks menyesatkan di tebing (Astra 250K/290K: $3,57 vs $2,36, meleset 34%), efek batching pada biaya per token ($5,71 vs $0,18 per 1M di H100), harga per PFLOPS-jam puncak (H100 $4,34, B200 $3,33, A100 $8,62).
- Belum terverifikasi dan diberi catatan di halaman: harga cache pada mode Priority Google (lab mengalikan semua komponen dengan 1,8), diskon batch xAI, premi residensi untuk Google/DeepSeek/xAI, ketersediaan fast mode Opus 5.6 di API first-party. Batch Gemini 3.8 Flash ditulis ×0,5 sesuai sidecar, padahal prosa §5.1 hanya mencatat batch input ($0,375).
- Review (64 fakta, 0 salah): petunjuk tiga lab diselaraskan dengan keadaan kontrol sebelumnya (Astra latar 2h $0,2926; routing α = 0,5 52,5% sesudah r kembali 20; q = 0,6, r = 10 30,0% sesudah biaya verifikasi 0%), $0,008 ditulis sebagai hitungan 1.000 × $8/1M, TTL didefinisikan, tanggal rilis gpt-6.2-astra 17 Nov 2026 dan gpt-6.3-astra 11 Des 2026, tiga label klaim (fast mode "up to 2.5x", Artificial Analysis $8,71/$11,54, Epoch o3 "725-fold"). Reviewer memverifikasi harga A100 80 GB di Modal: $0,000747/detik ≈ $2,69/jam (modal.com/pricing, 26 Des 2026; tidak ada di riset). Orchestrator menambah penjelasan Flex dari dokumentasi OpenAI (`service_tier: "flex"` = tarif Batch API, respons lebih lambat, sedang dihentikan bertahap, tidak ada di GPT-6.2 Astra/Sol; dibuka 26 Des 2026); label Flex untuk Gemini belum dicek ulang.

### Log verifikasi (24 December 2026)

Verifikator independen. Sumber primer dibuka ulang 24 Des 2026 (`node tools/fetch-text.mjs`, arXiv API, `node tools/yt-verify.mjs`); hitungan diulang dengan skrip independen `.work/scratch/verifikasi-M45/cek.py` ([dijalankan]).

| Klaim | Verdict | Sumber | Perubahan |
|---|---|---|---|
| Harga OpenAI Standard (Astra 8/40, cache 0,40, tulis 30m/12h 10/20; Sol 2/10; Terra 1/5; Luna 0,10/0,50) dan tarif Long di atas 272.000 token input (termasuk cached) untuk semua token | benar | developers.openai.com/api/docs/pricing.md | — |
| Batch OpenAI 0,5× (Astra 4/20); Flex hanya Terra dan Luna | benar | pricing.md | — |
| Fast 2×; "Priority processing was renamed Fast mode on July 30, 2026"; Priority processing diluncurkan 27 Jun 2025 | benar | pricing.md; changelog.md (Jul 30, Jun 27) | — |
| Ultrafast GPT-6.2 Astra $24/$120 promosi, 6× mulai 1 Mar 2027 | benar, tidak lengkap | pricing.md (Ultrafast) | §2.2 ditambah GPT-6.2 Sol $6/$30 dan GPT-6 Astra $60/$300 |
| Jendela latar 2h −30%, 8h −40%, public beta 17 Nov 2026 | benar | guides/background.md; changelog (Nov 17) | — |
| Regional processing +10% (model sejak 5 Mar 2026), FedRAMP +10%, Private Inference +40% | benar | pricing.md | — |
| Reasoning OpenAI "billed as output tokens"; contoh usage 75/1.186/1.024/1.261; saran ≥ 25.000 token | benar | guides/reasoning.md | — |
| Tanggal OpenAI: GPT-5.1 13 Nov 2025, GPT-5.4 5 Mar 2026, GPT-5.5 24 Apr 2026, GPT-5.6 Luna −80% dan Terra −20% 30 Jul 2026, GPT-6 Astra 3 Sep 2026, GPT-6.3 Astra 11 Des 2026 | benar | changelog.md | — |
| Harga Anthropic: Fable 5.2 8/40 (tulis 10/16, baca 0,20 = 0,025×; Fable/Mythos 5.1 juga 0,025×), Opus 5.6 4/20, Sonnet 5.6 2/10, Haiku 5.5 0,10/0,50 → di atas 100K 0,50/2,50, ambang menghitung cache read/write | benar | platform.claude.com/docs/en/about-claude/pricing | — |
| Jendela konteks Haiku 5.5 (vektor uji lab 3D sampai 900K bergantung padanya) | benar: 1M; keempat model Claude terbaru 1M, max output 128K | about-claude/models/overview | field `konteks` ditambahkan di sidecar |
| Kutipan "A 900k-token request…", "approximately 30% more tokens for the same text", "The 5-minute cache saves money after one read…" | benar | pricing | — |
| Fast mode Fable 5.2 $16/$80, Opus 5.6/5.5 $8/$40, "up to 2.5x"; Opus 5.6 hanya di Claude Models on Google Cloud (Anthropic managed); tidak bisa dengan Batch; pengali cache berlaku di atasnya | benar | pricing; release notes 9 Nov dan 21 Des 2026 | — |
| `inference_geo: "us"` 1,1×; tool system prompt 285/286 token; web search $10 per 1.000 | benar | pricing | — |
| "You pay for all thinking as output tokens, whether or not you see it"; "never the raw thinking" | benar | build-with-claude/thinking | — |
| Opus 5.6 dirilis 21 Des 2026, $4/$20 | benar | release notes | — |
| Gemini Carbon 4/20 (cache 0,20, batch 2/10, Priority 7,20/36), Neon 3/15/0,15, Helium 1,50/7,50/0,075; "Output price (including thinking tokens)"; "Every token the model processes is counted and billed…" | benar | ai.google.dev/gemini-api/docs/pricing.md.txt | — |
| Gemini 3.8 Flash dan 3.6 Flash 0,75/3,75 → 1,50/7,50 mulai 1 Jan 2027; tulis cache Gemini 4 1,25× mulai 12 Jan 2027; 3.1 Pro Preview 2/12 → 4/18 di atas 200K; Contributor −50% (khusus undangan) | benar | pricing.md.txt | — |
| Changelog Gemini: Argon GA 13 Okt 2026; intro Carbon dan Argon berakhir 30 Nov 2026; Argon → Carbon "at Gemini Carbon rates" mulai 15 Des 2026; 2.5 Pro → 3.8 Flash dengan tarif 3.8 Flash mulai 1 Des 2026 | benar | changelog.md.txt | — |
| DeepSeek `deepseek-flash` (V4.1-Flash-1214) 0,30/1,20 peak, 0,15/0,60 off-peak, cache 0,006/0,003; V4 Pro 1,32/3,96; konteks 1M, output maks 384K; jam peak | benar | api-docs.deepseek.com/quick_start/pricing | — |
| Grok 4.7 2/0,50/6; ≥ 200K 4/1/12 untuk semua token; konteks 500K | benar | docs.grok.com/developers/models.md | — |
| §0: baca cache "2,5% (Fable 5.2) sampai 25%" | salah: minimum 2% (DeepSeek Flash, 0,006/0,30) | DeepSeek pricing | §0 butir 3 dikoreksi |
| Epoch 2025: deret GPQA setara GPT-4-0314 ($37,50 2023-03-14 → $0,12 Phi 4 2024-12-13) | benar | epoch.ai/data-insights/llm-inference-price-trends | — |
| Epoch 2026: 47%/kuartal (13×/th), 39–43% dan 50–52%/kuartal, 66% (75×/th), 32% (4,7×/th), 30 sen per soal untuk 75% GPQA, "725-fold" | benar (tanggal 22 Sep 2026 tidak tampak di teks yang diambil) | epoch.ai/publications/the-plunging-price-of-thought | — |
| Gundlach, Lynch, Mertens, Thompson (v2 23 Mar 2026): 5–10×/th, algoritmik ±3×/th, biaya model frontier naik 3–18×/th | benar | arXiv 2511.23455v2 | — |
| Du (Mingdeng Du, 30 Mar 2026): ±600×, waktu paruh 1,10/1,55 th, R² 0,031, premi reasoning 31,5×, TFP 103,7% | benar | arXiv 2603.28576 | — |
| RouteLLM, FrugalGPT, Hybrid LLM (penulis dan kutipan abstrak); Pan dkk. 2509.18101 (penulis, judul) | benar | arXiv API | — |
| IEA: 415 TWh (±1,5%), AS 45% / Tiongkok 25% / Eropa 15%, ±12%/th sejak 2017, ±945 TWh 2030, ±1.200 TWh 2035 (Base Case) | benar | iea.org/reports/energy-and-ai/executive-summary | — |
| LMSYS 22.282 token/detik dipakai sebagai throughput satu node 8×H100 di contoh impas dan G4 | menyesatkan: angka decode per node dari 9 node decode (EP72) dalam deployment 12 node; satu node 8×H100 tidak muat bobot FP8 DeepSeek-V3 (±671 GB > 640 GB) | lmsys.org/blog/2025-05-05-large-scale-ep | catatan di §0, §2.5, §5.4, G4; kesimpulan tetap (makin kuat) |
| Aider: 69 entri (21 Des 2024 – 3 Okt 2025), 51 berbiaya, 18 nol, garis depan 8 titik, A(c), C(a) | benar (dihitung ulang dari yml) | polyglot_leaderboard.yml | — |
| Rumus sumbu x Aider "`total_cost/225`" | salah: `test_cases` 223–225 per run (o1 (high) 224 → $0,83257, sesuai sidecar) | yml | §7.3 dikoreksi |
| DeepSWE v1.1: 113 tugas, diperbarui 22 Sep 2026; GPT-6 Astra xhigh $4,43, ±30K token output, 29 langkah | benar; skor % tidak tampak di teks situs (tetap dari CSV Epoch) | deepswe.datacurve.ai | — |
| Angka AA (Opus 5.6 $11,54; Astra $8,71; Sol $1,14) | konsisten dengan R40 (tidak dibuka ulang karena ToS) | research/R40 | — |
| Harga GPU dan throughput roofline (H100 $4,29; B200 $6,25 → $7,49; 6.529 token/detik; 208,6) | konsisten dengan R39 | research/R39 | — |
| 8 ID video (5 dipilih + 3 cadangan) | benar: semua `ok`, judul, kanal, durasi, tanggal cocok | `node tools/yt-verify.mjs` | — |
| Hitungan: 15 `vektor_uji.biaya_permintaan`, vektor lab 1 dan lab 3D (4 model × 12 konteks), pangkas 4,78 → 2,36, c/s, routing (0,335; 0,665; router 90%: mutu 0,9086, biaya 0,0746), kuartal → tahun, impas (25.053,6; 163%; 2,7%; 20.878 juta; 91%; 208%), titik ujung Epoch 26,5×/th | benar (diulang di Python) | `cek.py` [dijalankan] | — |
| Contoh C Grok tanpa menyebut token jawaban | kurang lengkap (angka mengasumsikan 1.000 jawaban) | hitungan | asumsi ditulis |
| Sidecar: ambang inklusif xAI hanya tersirat di teks `aturan_ambang`; jendela konteks tidak ada | celah kecil | — | ditambah `ambang_inklusif` dan `konteks` per baris; §3.1 diperbarui |
| Tidak dibuka ulang pada pass ini: tanggal Opus 4.7 (16 Apr 2026) dan rilis Anthropic sebelum Okt 2026; GPT-5.2 11 Des 2025; jendela konteks OpenAI (S1: 922.000) dan Gemini 4; skor DeepSWE dan CursorBench; "batch 256" dan "asumsi $2/jam" LMSYS; tiktoken/HF token count §4.2 | belum terverifikasi ulang | — | tidak diubah; `konteks` OpenAI/Gemini dibiarkan `null` |

### Fakta lintas modul
- Snapshot harga 24 Des 2026 (USD/1M token, input/cache read/output): GPT-6.3 Astra 8/0,40/40 (> 272K: 16/0,80/60), GPT-6.2 Sol 2/0,10/10, GPT-6.1 Terra 1/0,05/5, GPT-6 Luna 0,10/0,01/0,50; Claude Fable 5.2 8/0,20/40, Opus 5.6 4/0,20/20, Sonnet 5.6 2/0,10/10, Haiku 5.5 0,10/0,01/0,50 (> 100K: 0,50/0,05/2,50); Gemini Carbon 4/0,20/20, Neon 3/0,15/15, Helium 1,50/0,075/7,50; deepseek-flash 0,30/0,006/1,20 peak (off-peak 50%); Grok 4.7 2/0,50/6 (≥ 200K: 4/1/12) — halaman harga resmi kelima vendor, 2026-12-24
- Ambang tarif konteks panjang berlaku untuk SEMUA token permintaan: OpenAI input > 272.000 termasuk cached; xAI prompt ≥ 200.000; Claude Haiku 5.5 prompt > 100.000 termasuk cache read/write; Claude 4.6+ lain dan Gemini 4 tanpa ambang ("A 900k-token request is billed at the same per-token rate as a 9k-token request") — developers.openai.com pricing, docs.grok.com models, platform.claude.com pricing, 2026-12-24
- Thinking ditagih sebagai output: OpenAI "billed as output tokens" (`output_tokens_details.reasoning_tokens`, sudah termasuk di `output_tokens`); Anthropic "You pay for all thinking as output tokens, whether or not you see it"; Google "Output price (including thinking tokens)" — dokumentasi resmi, 2026-12-24
- Pengali harga: batch 0,5× (OpenAI, Anthropic, Google); OpenAI Fast 2× (pengganti Priority processing sejak 2026-07-30), Ultrafast GPT-6.2 Astra 3× promosi lalu 6× mulai 2027-03-01, jendela latar 2h −30% / 8h −40% (public beta sejak 2026-11-17); Anthropic fast mode 2× (Fable 5.2 $16/$80), `inference_geo: "us"` 1,1×; Google Priority 1,8×; DeepSeek off-peak 0,5× (peak 01:00–04:00 dan 06:00–10:00 UTC hari kerja) — halaman harga resmi, 2026-12-24
- Tokenizer Claude sejak Opus 4.7 (juga Fable/Mythos 5): "approximately 30% more tokens for the same text"; Opus 4.7 dirilis 2026-04-16 dengan harga sama $5/$25 — platform.claude.com pricing dan release notes, 2026-12-24
- Paragraf Indonesia 476 karakter: r50k 164 token, cl100k 122, o200k 91, Qwen3.5 81, Gemma 4 85, DeepSeek-V4 100; terjemahan Inggrisnya 89–90 token di semua tokenizer modern; Gemma 4 dan Qwen3.5 memakai 47–49% lebih banyak token daripada o200k untuk teks penuh angka — dijalankan (tiktoken 0.14.0, tokenizers 0.23.3) [mesin], 2026-12-24
- Epoch AI "The plunging price of thought" (2026-09-22): biaya untuk tingkat kinerja tetap turun ±47% per kuartal (13× per tahun) sejak 2023; 66%/kuartal (75×/th) saat baru SOTA, 32%/kuartal (4,7×/th) dua tahun kemudian; memakai biaya nyata per soal (metode CAISI) pada FrontierMath T1–3 v2, OTIS Mock AIME 2024–2025, GPQA Diamond, Chess Puzzles, Mystery Game Puzzles — epoch.ai, 2026-12-24
- Gundlach dkk. (arXiv 2511.23455v2, 2026-03-23): harga untuk skor tetap turun ±5–10× per tahun, efisiensi algoritmik ±3×/tahun, sedangkan biaya menjalankan model frontier naik 3–18× per tahun — arXiv, 2026-12-24
- Harga naik: flagship OpenAI campuran 3:1 $3,44 (gpt-5.1, 2025-11-13) → $16 (gpt-6.3-astra, 2026-12-11); gpt-6-astra $10/$50 (2026-09-03); Gemini 3.8 Flash dan 3.6 Flash $0,75/$3,75 → $1,50/$7,50 mulai 2027-01-01; Gemini Carbon intro $2/$10 → $4/$20 mulai 2026-12-01 — halaman harga dan changelog OpenAI/Google, 2026-12-24
- Tanggal rilis harga (changelog/release notes): gpt-4.1 2025-04-14; gpt-5 2025-08-07; gpt-5.1 2025-11-13; gpt-5.2 2025-12-11; gpt-5.4 2026-03-05; gpt-5.4 mini/nano 2026-03-17; gpt-5.5 2026-04-24; gpt-5.6 2026-07-09; Claude Opus 4 2025-05-22, Opus 4.1 2025-08-05, Opus 4.5 2025-11-24, Opus 4.6 2026-02-05, Opus 4.8 2026-05-28, Fable 5 2026-06-09, Sonnet 5 2026-06-30, Opus 5 2026-07-24, Fable 5.1 2026-09-01, Opus 5.5 2026-09-22, Sonnet 5.5 2026-09-28; Gemini 3 Flash Preview 2025-12-17, 3.1 Pro Preview 2026-02-19, 3.8 Flash 2026-09-02, Hydrogen 2026-11-12; Grok 4.7 2026-09-21 — changelog resmi, 2026-12-24
- Gemini 4 Argon GA 2026-10-13, deprecated 2026-12-01, dan sejak 2026-12-15 permintaannya dialihkan ke Gemini Carbon dengan tarif Carbon; Gemini 2.5 Pro dan 2.5 Flash juga dialihkan otomatis ke tarif model lain — changelog Gemini API, 2026-12-24
- Aider Polyglot (repo Apache-2.0): 69 entri 2024-12-21 s.d. 2025-10-03, 51 dengan biaya tercatat, 8 di garis depan biaya per latihan; gpt-5 low/medium/high 81,3/86,7/88,0% dengan $0,0461/$0,0786/$0,1293 per latihan — github.com/Aider-AI/aider polyglot_leaderboard.yml, 2026-12-24
- Data Epoch `benchmark_data.zip` (CC BY 4.0) tidak memuat kolom biaya untuk run Epoch sendiri; kolom biaya hanya di berkas `*_external.csv` yang mengikuti lisensi sumber (CursorBench, DeepSWE, FrontierSWE, WeirdML v3, Aider, ARC) — README dan header CSV, 2026-12-24
- IEA Energy and AI (2025): pusat data ±415 TWh pada 2024 (±1,5% listrik dunia; AS 45%, Tiongkok 25%, Eropa 15%), tumbuh ±12%/th sejak 2017, ±945 TWh pada 2030 dan ±1.200 TWh pada 2035 (Base Case) — iea.org executive summary, 2026-12-24
- Klaim routing (abstrak): RouteLLM ">2×" hemat tanpa menurunkan mutu "in certain cases"; FrugalGPT menyamai GPT-4 "with up to 98% cost reduction"; Hybrid LLM "up to 40% fewer calls to the large model" — arXiv 2406.18665, 2305.05176, 2404.14618, 2026-12-24
