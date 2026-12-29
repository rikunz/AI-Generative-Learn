# R44 — Bedah Model Frontier: Mengapa Mereka Kuat
> Riset swarm • Tanggal: 2026-12-24 • Modul: modules/m44-frontier-2026/ • Status: final

## 0. Ringkasan untuk builder

1. **Pertanyaan pemilik kursus dijawab dengan enam alasan bersumber, bukan satu rahasia.** Per 24 Des 2026 dokumen primer mendukung: (1) pretraining terus membaik dan bahkan makin cepat pada 2026; (2) post-training berbasis RL memberi lompatan yang tidak terlihat di loss; (3) attention efisien membuat konteks 1 juta token terjangkau; (4) MoE sangat jarang (±2–9% parameter aktif); (5) test-time compute bisa diatur sampai level `max` dan reasoning berjam-jam; (6) harness dan tool kini bagian dari produk. Tiap alasan ditautkan ke modul pembahasnya (§2.3).
2. **Aturan utama modul: setiap kalimat tentang model tertutup diberi satu dari tiga label.** *Dinyatakan resmi* (dokumen vendor sendiri), *diukur pihak ketiga* (Epoch, Arena, METR, ARC Prize, Artificial Analysis, Vectara), atau *spekulasi* (beredar tanpa sumber primer). Sidecar memuat **112 klaim berlabel** (71 resmi, 21 terukur, 20 spekulasi), masing-masing dengan kutipan pendek, URL, dan tanggal.
3. **Aha moment 1 — RL tidak terlihat di loss.** Anthropic (4 Des 2026) mengutip angka OpenAI: loss GPT-4o/o1 ≈ 0,904 dan o3 0,902, tetapi AECI naik 127 → 142,5 → 149; GPT-4.5 punya loss lebih rendah (0,876) tetapi AECI hanya 137. OpenAI sendiri (22 Nov 2026) menulis bahwa chain-of-thought "does not reduce perplexity … even though it leads to a drastic increase in capabilities".
4. **Aha moment 2 — lab terbuka membuka arsitektur, vendor tertutup membuka perilaku dan keselamatan.** Pada matriks 8 vendor × 7 aspek, tiga vendor tertutup memberi status "tidak dipublikasikan" untuk 3, 2, dan 1 dari tiga aspek inti (arsitektur, jumlah parameter, compute); lab terbuka hanya 1 (compute). Satu-satunya kalimat arsitektur dari vendor tertutup besar: kartu Gemini 4 Argon, "large scale sparse mixture-of-experts (MoE)", tanpa angka.
5. **Aha moment 3 — tier termurah bukan model lama.** Anthropic menyatakan Haiku 5.5, Sonnet 5.5, Opus 5.5, dan Fable 5.2 di-post-training pada waktu yang hampir sama dengan resep yang sama; "They differ primarily in the capability of the pretrained model." Google: Gemini Helium "adapted from Gemini 4 Hydrogen" dan mengunggulinya dengan token lebih sedikit.
6. **Aha moment 4 — flagship bukan pilihan bawaan.** Anthropic sendiri menulis "start with Claude Opus 5.6 for most workloads". Di ECI (Epoch, CC BY 4.0), Opus 5.6 174,70 sedikit di atas Fable 5.2 172,09 dan Gemini Neon 170,89 di atas Carbon 169,61 (CI tumpang-tindih). Di Arena, GPT-6.1 Terra 1474,53 di atas GPT-6.2 Sol 1465,33.
7. **Aha moment 5 — model terbuka tertinggal bulan, bukan tahun.** Dihitung dari ECI: model bobot terbuka terbaik (Kimi K3.1 Pro, 161,08, 23 Okt 2026) mencapai tingkat yang pertama kali dicapai model tertutup (GPT-5.5 Pro) pada 23 Apr 2026: selisih 6,0 bulan. Sejak 2025 selisihnya 1,1–7,5 bulan (median 5,7). Kimi K3 mengakui sendiri masih di bawah Claude Fable 5 dan GPT-5.6 Sol.
8. **Laju frontier sudah mingguan.** Median jeda antar-tanggal rilis model tiga vendor besar turun dari 16 hari (2025) menjadi 6 hari (1 Jul–24 Des 2026, 21 tanggal rilis). Pengetahuan "model terbaru" basi dalam hitungan minggu; modul harus mengajarkan cara membaca changelog, bukan menghafal nama.
9. **Lineup yang wajib disalin persis (dicek 24 Des 2026):** OpenAI `gpt-6.3-astra` › `gpt-6.2-sol` › `gpt-6.1-terra` › `gpt-6-luna`; Anthropic `claude-fable-5-2` (Mythos 5.2 = konfigurasi model yang sama untuk organisasi terverifikasi) › `claude-opus-5-6` › `claude-sonnet-5-6` › `claude-haiku-5-5`; Google `gemini-4-carbon` › `gemini-4-neon` › `gemini-helium`; DeepSeek API `deepseek-v4-pro` (V4-Pro-0813) dan `deepseek-flash` (V4.1-Flash-1214).
10. **Lab paling bernilai:** `lab-tier-keluarga` (harga resmi × ECI × Arena, dengan peluang menang Arena yang dihitung) dan `lab-resmi-atau-spekulasi` (kuis 15 klaim seimbang). `lab-enam-alasan-3d` membuat pola "terbuka = arsitektur, tertutup = perilaku" terlihat sekilas: rata-rata kekuatan bukti alasan 3–4 = 2,0 (terbuka) vs 0,17 (tertutup); alasan 5–6 = 1,5 vs 2,0.
11. **Jebakan lisensi data papan.** Artificial Analysis dan ARC Prize melarang reproduksi (ToS non-komersial; dicek R40). Sidecar hanya membundel Epoch ECI dan dataset Arena (keduanya CC BY 4.0) sebagai data plot; angka AA dan ARC hanya dikutip di prosa dengan tautan dan tanggal. Empat klaim kuis (K039, K063, K105, K106) memuat satu-dua angka ARC/AA sebagai kutipan teks bertautan: tampilkan sebagai kalimat, jangan diubah menjadi grafik atau tabel papan.
12. **Jebakan angka terkenal:** "DeepSeek-V3 dibuat dengan US$6 juta" adalah pembulatan biaya sewa satu run final (2,788 juta GPU-jam H800 × US$2), dan laporan sendiri menulis bahwa angka itu "excluding the costs associated with prior research and ablation experiments".
13. **Jebakan nama:** Claude Mythos 5.2 bukan model lebih besar dari Fable 5.2 ("two configurations of a new large language model"); GPT-Ada (21 Des 2026) berakses terbatas dan belum dicek di halaman primer OpenAI; Gemini 4 Argon sudah deprecated dan dialihkan ke Carbon.
14. **Keterbukaan baru dari vendor tertutup: tren, bukan resep.** OpenAI dan Anthropic mempublikasikan kurva pretraining loss (Nov–Des 2026) untuk diskusi *pacing the frontier*. Anthropic menyebut mayoritas model Claude 2026 dilatih < 10²⁶ FLOPs; itu satu-satunya angka compute vendor tertutup besar, tingkat vendor, dan tidak bisa diverifikasi.
15. **Perkiraan compute model terbuka bisa dihitung pembaca** dengan aturan praktis C ≈ 6·N·D (milik M16): DeepSeek-V4-Pro 6 × 49·10⁹ × 33·10¹² ≈ 9,7·10²⁴ FLOPs. Label wajib: "perkiraan, bukan pernyataan DeepSeek".
16. **Kemampuan juga dibentuk keputusan keselamatan.** System card Opus 5.6: training disesuaikan "to limit gains in the research capabilities that could most directly accelerate AI development"; OpenAI melatih model melindungi reasoning privat dari distilasi (bocor 1,25% pada red-teaming adaptif).
17. **Batas cakupan:** mekanisme tiap alasan hanya 1–2 kalimat + tautan (M16–M20, M24–M25, M31–M33); harga dan biaya per tugas → M45; keselamatan → M43; sejarah → M01; statistik papan → M40.

## 1. Urutan pengajaran yang direkomendasikan

Total ±180 menit. Anchor wajib dipakai persis dan berurutan seperti spesifikasi. Tidak ada anchor baru; `lab-tier-keluarga` ditaruh di ujung `s-studi-gemini` sebagai rangkuman tiga keluarga tertutup plus DeepSeek, karena lab itu membutuhkan ketiga studi kasus sudah dibaca.

| # | Anchor | Isi | Gambar / lab | Menit |
|---|---|---|---|---|
| 1 | `s-cara-membedah` | Delapan jenis dokumen primer dan apa yang bisa diambil dari tiap jenis; urutan membaca: halaman model → changelog → system card/kartu model → laporan teknis → tulisan riset → evaluator pihak ketiga; template kalimat bersumber | G1 | 15 |
| 2 | `s-enam-alasan` | Enam alasan dengan bukti resmi dan terukur; tabel alasan → modul pembahas; dua kurva loss (OpenAI, Anthropic) dan contoh AECI vs loss | G2, `lab-enam-alasan-3d` | 30 |
| 3 | `s-studi-deepseek` | Efisiensi sebagai strategi: V3 (biaya run final) → R1 (RL murni) → V4 (CSA/HCA, mHC, Muon, 1M konteks, 27% FLOPs) → API V4.1-Flash; mitos US$6 juta | G3 (kartu DeepSeek) | 15 |
| 4 | `s-studi-gpt` | Tier Astra › Sol › Terra › Luna; `reasoning.effort` none…max; persistent reasoning 24 jam; system card: data, RL, Preparedness, anti-distilasi, evaluation awareness; kurva perplexity | G3, G4 (tangga OpenAI) | 20 |
| 5 | `s-studi-claude` | Tier Fable/Mythos › Opus › Sonnet › Haiku; thinking adaptif selalu aktif; pernyataan resmi data dan post-training; "pacing the frontier": RL, < 10²⁶ FLOPs, tier berbeda di pretrained model | G3, G4 (tangga Anthropic) | 20 |
| 6 | `s-studi-gemini` | Carbon › Neon › Helium; satu-satunya kalimat arsitektur ("sparse MoE"); Carbon = lebih banyak thinking token; Helium diadaptasi dari Hydrogen; lalu rangkuman tier empat keluarga | G3, G4, `lab-tier-keluarga` | 20 |
| 7 | `s-studi-terbuka-lain` | Kimi K3 (2,8T/104B, KDA, RL agentic sejuta token, pengakuan masih di bawah Fable 5 dan GPT-5.6 Sol) dan Qwen4 (hibrida linear + sparse attention, flagship Qwen4-Max hanya API); kotak samping GLM-5.4, MiniMax MSA, Mistral Large 4; kotak Asia Tenggara | G3 (dua kartu) | 15 |
| 8 | `s-terbuka-vs-tertutup` | Selisih kemampuan (lag ECI 1–7,5 bulan), keterbukaan informasi, lisensi, biaya; distilasi antar-lab sebagai titik gesek | G5, `lab-matriks-keterbukaan` | 20 |
| 9 | `s-resmi-vs-spekulasi` | Tiga label dan prosedur memutuskannya; 20 klaim populer berstatus spekulasi dengan asal-usulnya; jebakan "kutipan vendor dibaca sebagai fakta dunia" | G6, `lab-resmi-atau-spekulasi` | 15 |
| 10 | `s-apa-berikutnya` | Laju rilis (median 6 hari), yang berubah cepat (lineup, effort, harness, pacing), cara mengikuti dari sumber primer tanpa meramal | `lab-linimasa-rilis` | 10 |

Alasan urutan: pembaca belajar alat (dokumen dan label) sebelum memakai alat itu pada studi kasus; enam alasan diletakkan sebelum studi kasus supaya tiap kartu keluarga bisa diisi "alasan mana yang dibuktikan dokumen ini"; terbuka vs tertutup dan resmi vs spekulasi menjadi sintesis.

## 2. Penjelasan konsep inti

Spesifikasi modul tidak punya daftar "Penurunan & hitungan wajib". Hitungan di bawah dipilih karena dibutuhkan lab dan kuis: perplexity dari log-loss, rasio parameter aktif, perkiraan compute 6ND, harga campuran, peluang menang dari selisih rating, selisih waktu terbuka–tertutup, dan jeda rilis. Semua angka diperiksa dengan Python (`[dijalankan]`, §4).

### 2.1 Model frontier dan cara membedahnya (`s-cara-membedah`)

**Intuisi.** "Model frontier" adalah model yang pada suatu tanggal berada di garis depan kemampuan. Kata kuncinya *pada suatu tanggal*: per 24 Des 2026 garis depan dipegang GPT-6.3 Astra, Claude Opus 5.6 dan Fable 5.2, serta Gemini Carbon dan Neon; enam bulan sebelumnya daftarnya berbeda sama sekali.

**Definisi kerja (untuk glosarium).** Model frontier = model yang skornya berada di dekat puncak indeks kemampuan gabungan pada tanggal tertentu (misalnya di dalam CI model teratas ECI), atau model flagship terbaru dari lab yang biasa menempati puncak itu. Definisi ini sengaja operasional: bisa dicek di data bertanggal.

**Delapan jenis dokumen primer (bahan G1).**

| Jenis dokumen | Contoh nyata (dibuka 24 Des 2026) | Yang bisa diambil | Yang biasanya tidak ada |
|---|---|---|---|
| Halaman model dan harga | developers.openai.com/api/docs/models.md; platform.claude.com/docs/en/models/overview; ai.google.dev/gemini-api/docs/models | nama dan ID persis, tier, konteks, output maksimum, knowledge cutoff, harga, default effort | arsitektur, ukuran, data |
| Changelog / release notes | changelog OpenAI, release notes Claude, changelog Gemini API | tanggal rilis, perubahan perilaku API, deprecation | alasan teknis perubahan |
| System card | GPT-6.3 Astra (11 Des 2026, web); Opus 5.6 & Sonnet 5.6 (21 Des 2026, PDF 276 hlm.); Fable 5.2 & Mythos 5.2 (PDF 264 hlm.) | eval kapabilitas berisiko, alignment, keselamatan; satu paragraf data dan training | arsitektur, parameter, compute |
| Kartu model | kartu Gemini 4 Argon/Carbon/Helium (DeepMind); kartu Hugging Face Qwen4, Mistral Large 4 | jenis arsitektur (singkat), sumber data per jenis, hardware, distribusi | angka parameter (tertutup) |
| Laporan teknis | DeepSeek-V4 (arXiv 2606.19348), Kimi K3 (2607.24653), GLM-5 (2602.15763), gpt-oss (2508.10925) | arsitektur rinci, ukuran, jumlah token, resep post-training, eval | kadang compute dan keselamatan |
| Tulisan riset lab | OpenAI "Perplexity and Intelligence" (22 Nov 2026); Anthropic "Measuring model capabilities for pacing the frontier" (4 Des 2026) | tren loss, atribusi kemajuan, angka compute tingkat vendor | resep |
| Laporan transparansi | Anthropic Transparency Hub (entri terbaru 2 Okt 2026) | ringkasan per model: data, training, eval | rincian teknis |
| Pengukuran pihak ketiga | Epoch ECI (CSV, CC BY 4.0), Arena (dataset CC BY 4.0), METR, ARC Prize, Artificial Analysis, Vectara | skor bertanggal dengan CI, biaya per tugas, time horizon | penjelasan *mengapa* skor itu terjadi |

Untuk model terbuka ada jenis kesembilan, `config.json` dan metadata bobot, yang dibedah di M20 (cukup ditautkan).

**Urutan membaca yang disarankan (aturan praktis).** (1) Halaman model: salin nama, ID, tanggal. (2) Changelog: cari tanggal rilis dan perubahan perilaku. (3) System card atau kartu model: baca bagian "Model Data and Training" lebih dulu, lalu ringkasan eksekutif. (4) Laporan teknis bila ada. (5) Tulisan riset lab untuk konteks tren. (6) Papan pihak ketiga, dicatat bersama tanggal snapshot, protokol, dan lisensi datanya.

**Template kalimat bersumber** (dipakai semua kartu G3): "Menurut [dokumen, tanggal], [vendor] menyatakan '[kutipan pendek]'. [Hal X] tidak dipublikasikan. Angka [Y] yang beredar berasal dari [sumber] dan berstatus [terukur/spekulasi]."

**Miskonsepsi.** "System card = dokumen teknis lengkap." System card GPT-6.3 Astra §1.1 hanya dua paragraf tentang data dan RL; sisanya eval dan keselamatan.

### 2.2 Tiga label klaim (bahan G6 dan `s-resmi-vs-spekulasi`)

**Definisi.**
- **Dinyatakan resmi**: kalimat itu ditulis oleh vendor atau lab pemilik model di dokumen primernya. Label ini menyatakan *siapa yang mengatakan*, bukan bahwa klaim itu pasti benar. "Mayoritas model Claude 2026 dilatih < 10²⁶ FLOPs" resmi sebagai pernyataan Anthropic, tetapi tidak bisa diverifikasi pihak luar.
- **Diukur pihak ketiga**: angka dihasilkan pihak di luar vendor dengan protokol yang dipublikasikan (Epoch ECI, Arena, METR, ARC Prize, Artificial Analysis, Vectara). Tetap ada catatan independensi: ringkasan METR untuk Mythos 5.2 ditinjau dan disunting Anthropic sebelum terbit ("Anthropic had the opportunity to review and edit the text"), dan paper metodologi ECI didanai Google DeepMind (catatan R40).
- **Spekulasi**: klaim yang beredar tanpa sumber primer, atau bertentangan dengan sumber primer. Contoh: jumlah parameter GPT-6.3 Astra.

**Prosedur memutuskan (algoritma untuk lab dan prosa).**
1. Apakah ada dokumen dari vendor/lab pemilik yang memuat kalimat itu (atau angka itu)? Ya → **resmi** (catat dokumen dan tanggal).
2. Bila tidak: apakah angka itu dihasilkan pihak ketiga dengan protokol terbuka dan snapshot bertanggal? Ya → **terukur** (catat protokol, harness, tanggal, CI).
3. Bila tidak keduanya → **spekulasi** (catat asal-usulnya: tebakan komunitas, agregator, media, ekstrapolasi).
4. Klaim gabungan dipecah: "Anthropic menuduh DeepSeek melakukan distilasi" (resmi sebagai pernyataan Anthropic) ≠ "kemampuan DeepSeek-V4 berasal dari distilasi Claude" (spekulasi).

**Miskonsepsi.** "Resmi = benar, spekulasi = salah." Label adalah status sumber. Klaim resmi bisa bersifat pemasaran (GLM-5.4 "comparable to 2T-3T parameter models" tanpa protokol); spekulasi bisa kebetulan benar, tetapi kita tidak tahu.

### 2.3 Enam alasan model frontier kuat (`s-enam-alasan`)

#### Alasan 1 — Pretraining terus membaik, dan makin cepat pada 2026 (modul pembahas M14, M16; perplexity milik M03)

**Intuisi.** Pretraining adalah melatih "kompresor" teks: makin baik model menebak token berikutnya, makin rendah loss-nya. Jakub Pachocki (Chief Scientist OpenAI) menyebut ini "intelligence substrate" yang kemudian "dielisitasi" oleh prompting, fine-tuning, atau RL.

**Bukti resmi.** OpenAI (22 Nov 2026) mempublikasikan log-perplexity base model untuk 13 model sejak GPT-3.5 pada dataset held-out tetap: "GPT‑3.5, at a log-perplexity of ~0.99 … GPT‑4, at ~0.91 … Now, as we have reached losses below 0.8". Model dengan log-perplexity ±0,76 mulai menghasilkan hasil matematika yang disebut "groundbreaking"; OpenAI memperkirakan kemampuan transformatif berikutnya pada jendela ±0,68–0,7. Anthropic (4 Des 2026) membalas dengan kurvanya sendiri. Lab terbuka menyebut jumlah token: DeepSeek-V4 "more than 32T diverse and high-quality tokens".

**Bukti terukur.** METR (24 Nov 2026) menganalisis data OpenAI: sejak awal 2026 loss turun "roughly 4 to 10 times" lebih cepat daripada 2022–2025, tergantung cara fit. METR menambahkan bahwa Anthropic juga turun lebih cepat pada 2026, tetapi kurang mencolok.

**Hitungan: dari log-loss ke perplexity.** Cross-entropy rata-rata per token \(L = -\frac{1}{T}\sum_t \ln p(x_t \mid x_{<t})\), dan perplexity \(\mathrm{PPL} = e^{L}\) (bila \(L\) dalam nat; OpenAI tidak menyebut basis logaritmanya, jadi ini asumsi). Contoh angka `[dijalankan]`:

| log-perplexity L | PPL = e^L | bit per token = L / ln 2 |
|---|---|---|
| 0,99 (GPT-3.5) | 2,6912 | 1,4283 |
| 0,91 (GPT-4) | 2,4843 | 1,3129 |
| 0,80 | 2,2255 | 1,1542 |
| 0,76 | 2,1383 | 1,0964 |
| 0,70 | 2,0138 | 1,0099 |

Penurunan L dari 0,99 ke 0,76 = 23,2% secara relatif, tetapi PPL turun \(1-e^{0{,}76-0{,}99} = 1-e^{-0{,}23} = 20{,}5\%\) (dikoreksi orchestrator 26 Des 2026 dari 20,6%: 1 − e^{−0,23} = 0,2055). Bila basisnya 2, PPL GPT-3.5 menjadi 2^0,99 = 1,99: karena itu halaman wajib menyebut asumsi basis.

**Tiga peringatan resmi (bahan miskonsepsi).** (a) Dataset OpenAI "sourced from our internal codebase", sehingga angka tidak bisa dibandingkan dengan lab lain; Anthropic menulis "the scales cannot be compared, but the patterns can". (b) Lantai loss tidak diketahui ("Unknown floor"). (c) Penyebab percepatan 2026: OpenAI menulis "mostly to the outcomes of long term research and compute investments, and only in a smaller part to automation"; staf METR "there remains active discussion" dan METR "does not have a consensus view". Jadi "AI sudah meneliti dirinya sendiri" adalah spekulasi.

#### Alasan 2 — Post-training berbasis RL memberi lompatan yang tidak terlihat di loss (M24, M25)

**Intuisi.** Loss hanya mengukur base model. RL mengajari model *memakai* kemampuannya: bernalar panjang, memakai tool, memeriksa kerja. Dua model dengan loss hampir sama bisa sangat berbeda kemampuannya.

**Bukti resmi.**
- Anthropic: "The arrival of large-scale RL brought large gains in capability, as measured on metrics like the Epoch Capabilities Index (ECI), but almost no change in loss." Juga: "Anthropic has thousands of RL environments."
- OpenAI, system card GPT-6.3 Astra §1.1: "OpenAI reasoning models are trained to reason through reinforcement learning."
- DeepSeek-R1: reasoning "can be incentivized through pure reinforcement learning (RL)".
- Kimi K3: "reinforcement learning across general, agentic, and coding domains and multiple reasoning-effort levels"; GLM-5: infrastruktur RL asinkron "decoupling generation from training".
- Kartu Gemini 4 Argon: dilatih dengan "reinforcement learning techniques that can leverage multi-step reasoning, problem-solving and theorem-proving data".

**Hitungan: mengapa garis loss–kemampuan bisa vertikal.** Data dari tulisan Anthropic (angka loss OpenAI dan AECI = versi internal Anthropic dari ECI):

| Model | loss (dataset OpenAI) | AECI |
|---|---|---|
| GPT-4o | ≈ 0,904 | 127 |
| o1 | ≈ 0,904 (satu titik dengan GPT-4o) | 142,5 |
| o3 | 0,902 | 149 |
| GPT-4.5 | ≈ 0,876 | 137 |

Dari GPT-4o ke o3: ΔL = −0,002, ΔAECI = +22. Dari o3 ke GPT-4.5: ΔL = −0,026 (loss *lebih baik*), ΔAECI = −12. Kemiringan ΔAECI/ΔL tidak bermakna karena sumbu loss hampir tidak bergerak: kenaikan datang dari RL (o1, o3), bukan dari pretraining. Contoh internal Anthropic: Claude 3.5, 3.6, 3.7 Sonnet "near-identical pretraining losses" dengan AECI 130, 133, 140.

**Implikasi untuk pacing (resmi, Anthropic).** Batas berbasis loss saja akan "incentivize labs to do more RL", dan Anthropic berargumen jalur RL berat mungkin lebih berisiko (score-seeking, lingkungan RL yang salah spesifikasi). Ini konteks keselamatan, dirujuk ke M43.

#### Alasan 3 — Attention efisien membuat konteks 1 juta token terjangkau (M17, M18)

**Intuisi.** Attention penuh berbiaya kuadratik terhadap panjang konteks. Pada 2026 semua flagship terbuka memakai attention jarang, terkompresi, atau linear hibrida sehingga 1M token menjadi bawaan.

**Bukti resmi (semua dari lab terbuka).** DeepSeek-V4-Pro pada konteks 1M: "only 27% of single-token inference FLOPs and 10% of KV cache compared with DeepSeek-V3.2" (CSA + HCA). MiniMax MSA: "reducing per-token attention compute by 28.4x at 1M context" pada model 109B. Qwen4: "a hybrid of linear attention and sparse attention". Kimi K3: Kimi Delta Attention. GLM-5: DSA.

**Model tertutup.** Konteks dinyatakan (GPT-6.3 Astra 1.050.000 token; Claude 1M; Gemini 1M), mekanismenya tidak. Kalimat "GPT-6 memakai DSA seperti DeepSeek" adalah spekulasi.

#### Alasan 4 — MoE sangat jarang (M19)

**Intuisi.** Simpan banyak pengetahuan di parameter total, tetapi hitung hanya sebagian kecil per token.

**Hitungan rasio aktif `[dijalankan]`.**

| Model | Total | Aktif | Aktif/total | FLOPs forward per token ≈ 2·N_aktif | Model padat seukuran total butuh |
|---|---|---|---|---|---|
| DeepSeek-V4-Pro | 1,6T | 49B | 3,06% | 9,8·10¹⁰ | 32,7× lebih banyak |
| DeepSeek-V4-Flash | 284B | 13B | 4,58% | 2,6·10¹⁰ | 21,8× |
| Kimi K3 | 2,8T | 104B | 3,71% | 2,08·10¹¹ | 26,9× |
| gpt-oss-120b | 116,8B | 5,1B | 4,37% | 1,02·10¹⁰ | 22,9× |
| Qwen4-35B-A3B | 35B | 3B | 8,57% | 6·10⁹ | 11,7× |

Rasio expert routed: Kimi K3 16/896 = 1,79%; Qwen4 8/256 = 3,13%. Aturan 2·N per token adalah aturan praktis (milik M16/M19); untuk model hibrida, attention menambah biaya yang bergantung konteks.

**Model tertutup.** Satu-satunya pernyataan: kartu Gemini 4 Argon, "a large scale sparse mixture-of-experts (MoE)". OpenAI dan Anthropic tidak menyatakan apa pun soal MoE untuk model tertutup; gpt-oss (MoE) adalah model terbuka yang terpisah.

#### Alasan 5 — Test-time compute yang bisa diatur (M25)

**Intuisi.** Model yang sama menjadi lebih mampu bila diberi lebih banyak token untuk berpikir, memeriksa, dan mencoba ulang. Pada 2026 jumlah itu menjadi parameter API.

**Bukti resmi.** OpenAI: `reasoning.effort` dengan nilai `none`, `minimal`, `low`, `medium`, `high`, `xhigh`, `max` (subset per model) dan persistent reasoning (beta, 11 Des 2026): "up to 24 hours per turn to use tools, check its work, and try another approach". Anthropic: thinking "Adaptive (always on)" untuk Fable 5.2, Opus 5.6, Sonnet 5.6, dengan `effort` low…max. Google: `thinking_level` minimal…xhigh; kartu Carbon menulis bahwa Carbon memakai "more thinking tokens than Gemini 4 Argon" untuk menjelajah hipotesis dan menjalankan "extended verification loops". DeepSeek-V4-Pro-Max adalah "the maximum reasoning effort mode".

**Bukti terukur (prosa saja).** ARC-AGI-2 di papan ARC Prize: GPT-6 Luna effort `none` 0,0% → `max` 59,3%; GPT-6.3 Astra `low` 86,3% → `max` 95,8%. System card OpenAI §3.4: error yang dilaporkan pengguna terulang 3,4% pada setelan standar tertinggi dan 2,1% bila diberi waktu sampai 24 jam (resmi, vendor).

#### Alasan 6 — Harness dan tool kini bagian dari "model" yang dijual (M31, M32, M33)

**Intuisi.** Skor model frontier makin bergantung pada lingkungan tempat ia bekerja: tool, memori, pemadatan konteks, subagent.

**Bukti resmi.** OpenAI Agents API (beta 10 Sep 2026) disebut "managed Codex harness"; Anthropic Managed Agents, compaction, preserved thinking, task budgets; Gemini Helium untuk "parallel subagents".

**Bukti terukur.** ARC-AGI-3: Claude Opus 5.6 86,6% dengan harness Standard dan 100% dengan Provider Adapter (setelan rekomendasi vendor). Skor yang sama pada model yang sama berbeda 13,4 poin hanya karena harness.

**Catatan lintas alasan (data).** Data bukan alasan ketujuh tersendiri di modul ini, tetapi muncul di dua alasan: Anthropic menulis datanya mencakup "synthetic data generated by other models", dan OpenAI memakai GPT-6.3 Astra "internally to generate training data, evaluate and monitor other models". Model frontier kini ikut membuat data untuk generasi berikutnya.

### 2.4 Perkiraan compute: angka yang boleh dan tidak boleh ditulis

**Yang resmi.** DeepSeek-V3: 2,788 juta GPU-jam H800 untuk run training resmi; dengan asumsi sewa US$2 per GPU-jam = US$5,576 juta (2,788·10⁶ × 2). gpt-oss-120b: "2.1 million H100-hours". Mistral Large 4: 3.800 GPU Grace Blackwell (tanpa durasi). Anthropic: mayoritas model Claude 2026 < 10²⁶ FLOPs. DeepSeek-V4, Kimi K3, GLM-5: GPU-jam tidak ditemukan di versi HTML laporannya (dicek dengan kata kunci).

**Perkiraan pembaca (aturan praktis C ≈ 6·N_aktif·D, milik M16).**
\[ C \approx 6\,N_{\text{aktif}}\,D \]
- DeepSeek-V4-Pro: 6 × 49·10⁹ × 33·10¹² ≈ 9,7·10²⁴ FLOPs (≈ 0,097 × 10²⁶).
- DeepSeek-V4-Flash: 6 × 13·10⁹ × 32·10¹² ≈ 2,5·10²⁴ FLOPs.
- DeepSeek-V3: 6 × 37·10⁹ × 14,8·10¹² ≈ 3,29·10²⁴ FLOPs; dibagi 2,788·10⁶ GPU-jam × 3.600 s ≈ 3,3·10¹⁴ FLOP/s efektif per GPU (cek kewajaran, bukan angka resmi).

Jumlah token Pro (33T) dan Flash (32T) dari laporan V4 (dibaca R16). Label wajib di halaman: **"perkiraan R44 dengan aturan 6ND; bukan pernyataan DeepSeek; mengabaikan biaya attention, MTP, eksperimen, dan RL"**.

**Miskonsepsi.** "Model tertutup pasti dilatih jauh di atas 10²⁶ FLOPs." Untuk Claude, vendor menyatakan sebaliknya; untuk OpenAI dan Google tidak ada angka.

### 2.5 Sistem tier dalam satu keluarga (`s-studi-gpt`, `s-studi-claude`, `s-studi-gemini`)

**Intuisi.** Vendor menjual beberapa titik di kurva harga–kemampuan. Tier terhemat dibuat untuk volume besar; flagship untuk tugas tersulit. Istilah "Tier model" milik M00; modul ini membedah buktinya.

**Fakta resmi yang membantah "tier murah = model lama".** Anthropic: Haiku 5.5, Sonnet 5.5, Opus 5.5, Fable 5.2 di-post-training bersamaan dengan resep yang sama, "They differ primarily in the capability of the pretrained model." Google: "Gemini Helium is adapted from Gemini 4 Hydrogen" dan "outperforms Gemini Hydrogen … while using fewer output tokens at a lower cost". OpenAI tidak menjelaskan cara membuat tier (status: tidak dipublikasikan).

**Hitungan 1 — rasio harga.** Astra : Luna = 8/0,10 = 80× (input) dan 40/0,50 = 80× (output). Fable : Haiku = 80×. Carbon : Helium = 4/1,5 = 2,67×. DeepSeek v4-pro : flash (off-peak, cache miss) = 0,66/0,15 = 4,4×.

**Hitungan 2 — harga campuran 3:1** (konvensi Epoch, dipakai R40): \(P_{3:1} = (3P_{in} + P_{out})/4\). Astra (3·8 + 40)/4 = 16; Luna (3·0,10 + 0,50)/4 = 0,20; Haiku 0,20; Carbon 8; Helium 3. Ini **bukan** biaya per tugas (M45).

**Hitungan 3 — peluang menang dari selisih rating Arena.** Rating Arena adalah θ Bradley–Terry yang diskalakan ke satuan Elo (M40):
\[ P(A \succ B) = \frac{1}{1 + 10^{-(R_A - R_B)/400}} \]
Astra (1552,14) vs Luna (1440,56): Δ = 111,58 → P = 0,6553. Fable 5.2 (1505,33) vs Haiku 5.5 (1423,69): Δ = 81,64 → P = 0,6154. Artinya: pada preferensi pemilih manusia, tier termurah tetap dipilih ±35–38% dari pertandingan langsung melawan flagship keluarganya, dengan harga per token 80× lebih murah.

**Hitungan 4 — tier murah mengimbangi dengan token (aturan praktis).** ARC-AGI-2 effort `max`: Luna US$0,062 per tugas, Astra US$0,660 per tugas (rasio 10,65×), padahal harga per token 80×. Bila biaya didominasi output, rasio token tersirat Luna/Astra = (0,062/0,660)/(0,5/40) ≈ 7,5×. Tier murah memakai lebih banyak token, tetapi tetap jauh lebih murah per tugas.

**Di mana tier murah runtuh (terukur, prosa).** ARC-AGI-3 harness Standard: GPT-6 Luna 0,2%, Claude Haiku 5.5 0,5%, DeepSeek V4.1 Flash 1214 1,2%, sedangkan Opus 5.6 86,6% dan GPT-6.3 Astra 83,0% (papan ARC Prize, dibuka 24 Des 2026). Pada ARC-AGI-2 yang lebih "biasa", tier murah masih kuat: Haiku 5.5 61,3%, Luna 59,3%, V4.1 Flash 80,8%. Polanya persis "mengerjakan sebagian besar tugas, runtuh pada tugas tersulit".

**Flagship bukan pilihan bawaan.** Anthropic: "start with Claude Opus 5.6 for most workloads"; OpenAI: "Choose GPT-6.2 Sol to balance intelligence and cost". Di ECI, Opus 5.6 (174,70) ≥ Fable 5.2 (172,09) dan Neon (170,89) ≥ Carbon (169,61), dengan CI tumpang-tindih.

### 2.6 Garis depan terbuka vs tertutup (`s-terbuka-vs-tertutup`, G5)

**Definisi.** *Frontier open-weight* = model bobot terbuka dengan skor tertinggi pada tanggal tertentu. Per 24 Des 2026 di ECI: Kimi K3.1 Pro (161,08; Open weights restricted use); di Arena: Kimi K3 (Max) 1487,73.

**Algoritma selisih waktu (dipakai G5, `[dijalankan]`).** Urutkan model menurut tanggal rilis. Garis depan tertutup = running maximum ECI kelompok "Closed weights"; garis depan terbuka = running maximum kelompok "Open weights". Untuk setiap titik baru garis depan terbuka (tanggal t, skor s), cari model tertutup pertama dengan ECI ≥ s (tanggal t′). Selisih = t − t′.

| Titik garis depan terbuka | ECI | Model tertutup pertama ≥ skor itu | Selisih |
|---|---|---|---|
| DeepSeek-R1 (2025-01-20) | 138,64 | o1 (2024-12-17) | 1,1 bulan |
| Qwen3-235B-A22B-Thinking (2025-07-25) | 143,58 | Gemini 2.5 Pro (2025-03-31) | 3,8 bulan |
| DeepSeek-V3.2 (2025-12-01) | 145,95 | o3 (2025-04-16) | 7,5 bulan |
| Kimi K2.5 (2026-01-27) | 148,48 | GPT-5 (2025-08-07) | 5,7 bulan |
| Kimi K3 (2026-07-16) | 158,36 | GPT-5.4 Pro (2026-03-05) | 4,4 bulan |
| Kimi K3.1 Pro (2026-10-23) | 161,08 | GPT-5.5 Pro (2026-04-23) | 6,0 bulan |

Sejak 2025: 13 titik, selisih 1,1–7,5 bulan, median 5,7. Dalam poin ECI per 24 Des 2026: Opus 5.6 174,70 vs Kimi K3.1 Pro 161,08 = 13,62 poin. Catatan: ECI hanya menilai model yang dievaluasi Epoch; GLM-5.4 dan Qwen4-Max tercatat "Closed weights" di CSV Epoch walaupun GLM-5.4 punya repo bobot di Hugging Face (§15).

**Empat sumbu perbandingan.**
1. *Kemampuan*: tertinggal ±6 bulan (terukur, ECI); di Arena Kimi K3 (Max) 1487,73 hampir sama dengan GPT-5.6 Sol (xHigh) 1485,26 (P = 0,5036).
2. *Keterbukaan informasi*: terbalik. Terbuka mempublikasikan arsitektur, ukuran, resep RL; tertutup mempublikasikan eval keselamatan dan perilaku (§2.8, matriks).
3. *Lisensi*: DeepSeek MIT; Qwen4-35B-A3B dan Gemma 4 Apache-2.0; Kimi K3, Qwen3.8-Max, GLM-5.4, Mistral Large 4 berlisensi kustom dengan ambang layanan model (detail M20). Flagship Qwen4-Max hanya API.
4. *Biaya*: harga daftar API DeepSeek `deepseek-flash` US$0,15/US$0,60 (off-peak) vs tier termurah tertutup US$0,10/US$0,50; perbandingan biaya per tugas milik M45.

### 2.7 Distilasi antar-lab

**Definisi (istilah milik modul ini).** Distilasi antar-lab = memakai keluaran model milik lab lain sebagai data training model sendiri, biasanya tanpa izin. Mekanisme distilasi (soft label, sekuens) milik M38.

**Yang resmi.**
- Anthropic (23 Feb 2026): DeepSeek, Moonshot, dan MiniMax "generated over 16 million exchanges with Claude through approximately 24,000 fraudulent accounts"; Anthropic juga menegaskan bahwa distilasi "is a widely used and legitimate training method" bila dipakai lab pada modelnya sendiri.
- Anthropic, system card Opus 5.6: "To defend against distillation, we block requests that attempt to extract Claude's protected reasoning."
- OpenAI, system card GPT-6.3 Astra: "we train our models to protect their private reasoning"; ekstraksi berhasil pada 1,25% percobaan red-teaming adaptif.
- Anthropic (12 Okt 2026, dibaca R38): pertahanan baru memangkas data yang dipanen 90–99%.

**Yang dilaporkan media (bukan sumber primer yang dibuka).** Memo OpenAI kepada komite DPR AS tentang distilasi oleh DeepSeek (diberitakan Bloomberg, 12 Feb 2026).

**Yang spekulasi.** Porsi kemampuan model tertentu (DeepSeek-V4, Kimi K3) yang berasal dari distilasi. Tidak ada pengukuran publik; laporan teknis kedua model merinci arsitektur dan resep sendiri.

### 2.8 Keterbukaan vendor (istilah milik modul ini)

**Definisi.** Keterbukaan vendor = sejauh mana sebuah lab mempublikasikan informasi tentang modelnya, per aspek: arsitektur, jumlah parameter, data, compute, post-training, evaluasi, keselamatan. Diukur dengan tiga status per sel: *rinci*, *singkat*, *tidak dipublikasikan*, masing-masing dengan URL.

**Hasil matriks R44** (8 vendor × 7 aspek = 56 sel; status "tidak" = 15 sel = 26,8%):
- OpenAI (GPT-6.3 Astra): tidak 3, singkat 2, rinci 2 (rinci = evaluasi, keselamatan).
- Anthropic (Opus 5.6/Fable 5.2): tidak 2, singkat 3, rinci 2.
- Google (Gemini 4 Carbon/Argon): tidak 1 (parameter), singkat 5, rinci 1.
- OpenAI terbuka (gpt-oss-120b): rinci 5, singkat 2, tidak 0. Vendor yang sama, keterbukaan berbeda total antara model terbuka dan tertutup.
- DeepSeek, Moonshot, Z.ai: rinci 4, singkat 1, tidak 2 (compute dan keselamatan).
- Alibaba Qwen (kartu Qwen4-35B-A3B saja): rinci 2, singkat 2, tidak 3.

**Yang harus disadari.** Untuk model tertutup, hampir semua pertanyaan arsitektur jawabannya "tidak dipublikasikan"; sebaliknya lab terbuka jarang mempublikasikan bagian keselamatan (kata "safety" tidak muncul sama sekali di versi HTML laporan DeepSeek-V4, Kimi K3, GLM-5; gpt-oss memuatnya 31 kali).

### 2.9 Laju frontier (istilah milik modul ini)

**Definisi.** Laju frontier = kecepatan garis depan bergeser, diukur sebagai (a) jeda antar-rilis model teratas, (b) kenaikan skor indeks per satuan waktu, atau (c) waktu penggandaan time horizon.

**Hitungan.**
- Jeda rilis (sidecar `linimasa_rilis`, model teks tiga vendor besar): median 16 hari pada 2025 → 6 hari pada 1 Jul–24 Des 2026 (21 tanggal rilis).
- METR Q4 2026: time horizon berlipat dua tiap 3,61 bulan (CI 95% 2,08–4,94) pada suite TH1.1 + TH2; per tahun \(2^{12/3{,}61} \approx 10{,}0\times\). GPT-6 Astra p50 = 2.416 menit ≈ 40,3 jam, tetapi CI 95% 792–158.701 menit (13,2 jam sampai ±110 hari): angka tunggal "40 jam" menyesatkan.
- ECI garis depan tertutup: GPT-5 150,00 (Agu 2025) → Opus 5.6 174,70 (Des 2026).

**Konsekuensi untuk pembaca.** Nama "model terbaru" basi dalam hitungan minggu. Contoh dari sidecar: model terbaru tiga vendor per 1 Okt 2026 adalah GPT-6.1 Sol, Claude Sonnet 5.5, Gemini 3.8 Flash; per 24 Des 2026 sudah GPT-6.3 Astra, Claude Opus 5.6/Sonnet 5.6, Gemini Helium.

### 2.10 Klaim vendor dan pengukuran pihak ketiga (dua istilah milik modul ini)

**Klaim vendor** = pernyataan vendor tentang modelnya sendiri, termasuk angka benchmark yang diukur vendor dengan setelan internalnya. Anthropic sendiri mengingatkan: "Claude models are tested at their best internal settings whereas the data from OpenAI's models are from public settings, so the two lines are not like-for-like."

**Pengukuran pihak ketiga** = angka dari pihak di luar vendor dengan protokol terbuka. Empat hal wajib dicatat: snapshot/tanggal, harness dan effort, CI, lisensi data. Lisensi per 24 Des 2026 (dicek R40): Epoch dan Arena CC BY 4.0 (boleh dibundel dengan atribusi); Artificial Analysis dan ARC Prize hanya pemakaian pribadi/non-komersial tanpa reproduksi (hanya dikutip di prosa).

### 2.11 Miskonsepsi wajib (dengan bukti tandingan)

1. **"Model X kuat karena jumlah parameternya Y."** Untuk model tertutup, Y tidak dipublikasikan (system card OpenAI §1.1, Transparency Hub Anthropic, kartu Gemini hanya "sparse MoE"). Untuk model terbuka pun, parameter bukan penjelas tunggal: AECI GPT-4.5 (137) di bawah o3 (149) walau loss-nya lebih rendah.
2. **"Tier termurah adalah model lama yang diturunkan."** Dibantah Anthropic (post-training bersamaan, beda di pretrained model) dan Google (Helium diadaptasi dari Hydrogen lalu mengunggulinya). Haiku 5.5 rilis 7 Okt 2026, lebih baru daripada Opus 5.5 (22 Sep 2026).
3. **"Model terbuka selalu tertinggal beberapa tahun."** Selisih ECI sejak 2025 1,1–7,5 bulan (median 5,7); DeepSeek-R1 ±1 bulan di belakang o1.
4. **"Ada satu rahasia yang membuat sebuah model unggul."** Dokumen primer menunjuk banyak faktor yang saling menguatkan (§2.3); Anthropic: kemajuan algoritmik mendominasi, RL membawa lompatan, compute tetap "perhaps the most important resource".
5. **"Peringkat di satu papan menentukan model terbaik."** Per 23–24 Des 2026: Arena #1 GPT-6.3 Astra; ECI tertinggi GPT-Ada (akses terbatas) lalu Opus 5.6 ≈ GPT-6.3 Astra (CI tumpang-tindih); Artificial Analysis #1 Opus 5.6 (max). Opus 5.6 bahkan belum masuk Arena karena baru berumur dua hari.

### 2.12 Peta studi kasus per keluarga (ditambahkan verifikator, 24 Des 2026)

Fakta studi kasus tersebar di §2.3–§2.7, §3.1, §5.1, dan sidecar `klaim_berlabel` (kolom `keluarga`). Tabel ini memetakan bahan tiap kartu G3 dan tiap anchor `s-studi-*` supaya builder tidak perlu menyusunnya sendiri. Semua butir sudah ada di bagian lain catatan ini; tidak ada fakta baru.

| Anchor | Model acuan (ID persis) | Yang diungkap dokumen primer (lihat bagian) | Tidak dipublikasikan | Baris sidecar |
|---|---|---|---|---|
| `s-studi-deepseek` | DeepSeek-V4-Pro-0813 (`deepseek-v4-pro`); DeepSeek-V4.1-Flash-1214 (`deepseek-flash`) | V3: 2,788 juta GPU-jam H800 untuk run final (§2.4); R1: reasoning lewat RL murni (§2.3 alasan 2); V4: 1,6T/49B dan 284B/13B, CSA + HCA, mHC, Muon, > 32T token, 27% FLOPs dan 10% KV cache dibanding V3.2 pada 1M token (§2.3 alasan 3–4, §3.1) | GPU-jam V4, bagian keselamatan (§2.8) | 15 (`DeepSeek`) |
| `s-studi-gpt` | `gpt-6.3-astra` › `gpt-6.2-sol` › `gpt-6.1-terra` › `gpt-6-luna` | harga dan konteks (§5.1, §3.1); `reasoning.effort` (Astra: low…max) dan persistent reasoning 24 jam (§2.3 alasan 5); system card §1.1: reasoning dilatih lewat RL, Astra dipakai internal untuk membuat data training (§2.3); anti-distilasi, ekstraksi 1,25% (§2.7) | arsitektur, parameter, compute, cara membuat tier (§2.5, §2.8) | 28 (`GPT/OpenAI`) |
| `s-studi-claude` | `claude-fable-5-2` (+ Mythos 5.2) › `claude-opus-5-6` › `claude-sonnet-5-6` › `claude-haiku-5-5` | thinking "Adaptive (always on)" untuk Fable, Opus, Sonnet dan "Adaptive" untuk Haiku; default effort high / medium / medium / medium (halaman models overview); data termasuk "synthetic data generated by other models"; knowledge cutoff Okt 2026 (Opus 5.6, Sonnet 5.6) dan Jun 2026 (Fable 5.2, Haiku 5.5); training dibatasi untuk kemampuan riset AI; anti-distilasi; pacing: RL, < 10²⁶ FLOPs, tier beda di pretrained model (§2.3, §2.5, §2.7) | arsitektur, parameter; compute hanya tingkat vendor (§2.8) | 25 (`Claude/Anthropic`) |
| `s-studi-gemini` | `gemini-4-carbon` › `gemini-4-neon` › `gemini-helium` | kartu Argon: "large scale sparse mixture-of-experts (MoE)", RL dengan data reasoning multi-langkah, TPU + JAX + ML Pathways; Carbon "based on Gemini 4 Argon" dengan lebih banyak thinking token; Helium "adapted from Gemini 4 Hydrogen" (§2.3, §2.5) | jumlah parameter (§2.8) | 13 (`Gemini/Google`) |
| `s-studi-terbuka-lain` | Kimi K3; Qwen4-35B-A3B | Kimi K3: 2,8T/104B, Kimi Delta Attention, Attention Residuals, Stable LatentMoE 16 dari 896 expert routed, RL lintas domain, pengakuan "still trails … Claude Fable 5 and GPT-5.6 Sol"; Qwen4: §3.1 | Kimi: compute, keselamatan; Qwen: 3 aspek (§2.8) | 7 (`Kimi/Moonshot`) + 3 (`Qwen/Alibaba`) |

**Kotak Asia Tenggara (Deliverable riset 8).** Sidecar `asia_tenggara` memuat 4 baris dari R01 (API Hugging Face, 24 Des 2026): SEA-LION v5 (AI Singapore; repo HF 7–17 Nov 2026), Sahabat-AI v1 (GoTo & Indosat Ooredoo Hutchison; 6 Nov 2024), Llama-Sahabat-AI-v2-70B-IT (30 Mei 2025), dan gemma3-27b-cpt-gotoai-v3-instruct (GoTo; 3 Des 2025). Menurut sidecar, semuanya adaptasi atau continued pretraining dari model terbuka global, dan tidak satu pun ada di snapshot tier §5.1. Baris ini tidak diverifikasi ulang oleh R44 maupun verifikator (§15).

## 3. Detail arsitektur & layer

Modul ini tidak membangun arsitektur. Bagian ini berisi tiga struktur setara: (a) apa yang *bisa* diisi untuk model terbuka vs tertutup, (b) skema kartu studi kasus G3, (c) skema sidecar `frontier-data`.

### 3.1 Spesifikasi yang dipublikasikan: frontier terbuka vs tertutup (angka dari config/kartu resmi; dibaca R17–R20, dicek ulang di FACTS-RISET)

| Model (lisensi) | Total / aktif | Layer dan mixer | Expert | Konteks | Sumber |
|---|---|---|---|---|---|
| DeepSeek-V4-Pro (MIT) | 1,6T / 49B | CSA + HCA hibrida, mHC, MTP | 384 routed, porsi aktif 1,56% | 1M | arXiv 2606.19348; config HF |
| DeepSeek-V4-Flash (MIT) | 284B / 13B | 2 jendela + 21 CSA + 20 HCA | 256 routed | 1M | arXiv 2606.19348; config HF |
| Kimi K3 (kustom `kimi-k3`) | 2,8T / 104B | 69 KDA + 24 MLA, Block Attention Residuals | 16 dari 896 routed + 2 shared (Stable LatentMoE, ℓ = 3.584) | 1.048.576 | arXiv 2607.24653; config HF |
| Qwen4-35B-A3B (Apache-2.0) | 35B / 3B (+ n-gram 20B, MTP) | 10 × (3 Gated DeltaNet → 1 Qwen Sparse Attention), hidden 2.048 | 256: 8 routed + 1 shared | 1.048.576 | kartu + config HF |
| GLM-5.4 (kustom) | 753,99B tersimpan | Loop Transformer: 28 layer dipakai 2 kali (78 layer unik, 106 aplikasi) | MoE | 1.048.576 | docs.z.ai; config HF |
| MiniMax-M3 (`minimax-community`) | ±428B / ±23B | 3 penuh + 57 MSA | MoE | 1.048.576 | arXiv 2606.13392; kartu |
| Mistral Large 4 (Mistral Ecosystem Open-Weight) | ±1T / 49B (52B dengan embedding dan output) | 72 layer indexed attention | 128 routed (4 aktif) + 1 shared | 1.048.576 | kartu HF |
| gpt-oss-120b (Apache-2.0) | 116,8B / 5,1B | MoE transformer | MoE | 131.072 | arXiv 2508.10925 |
| **GPT-6.3 Astra** (tertutup) | tidak dipublikasikan | tidak dipublikasikan | tidak dipublikasikan | 1.050.000 (output maks 128.000) | halaman model OpenAI |
| **Claude Opus 5.6 / Fable 5.2** (tertutup) | tidak dipublikasikan | tidak dipublikasikan | tidak dipublikasikan | 1M (output maks 128K) | models overview Anthropic |
| **Gemini Carbon** (tertutup) | tidak dipublikasikan | "based on Gemini 4 Argon" | "large scale sparse mixture-of-experts" (tanpa angka) | 1M input + output | kartu Argon/Carbon |

Bacaan untuk G3/G5: separuh atas tabel penuh angka, separuh bawah penuh "tidak dipublikasikan". Itu bukan kekurangan riset; itu temuannya.

### 3.2 Skema kartu studi kasus (G3)

Setiap kartu berisi tepat tujuh kolom, semuanya bersumber:

| Kolom | Isi | Contoh (DeepSeek) |
|---|---|---|
| `keluarga` | nama keluarga | DeepSeek |
| `model_acuan` | model + ID persis + tanggal | DeepSeek-V4-Pro-0813 (`deepseek-v4-pro`), laporan 26 Apr 2026 |
| `dokumen` | 2–4 dokumen primer + URL | arXiv 2606.19348; api-docs.deepseek.com; repo HF |
| `diungkap` | 3–5 butir, tiap butir punya id klaim sidecar | K001, K002, K003, K004, K012 |
| `tidak_diungkap` | daftar aspek berstatus "tidak" | compute (GPU-jam), keselamatan |
| `pembeda_diklaim` | satu kalimat kutipan vendor | "highly efficient in long-context scenarios" |
| `angka_terukur` | ECI dan/atau Arena dengan tanggal | ECI V4.1 Flash 1017 158,75; Arena V4-Pro 1463,96 |

### 3.3 Skema sidecar `research/data/R44-frontier-2026.json` (±138 KB → aset `frontier-data`)

| Kunci | Isi | Ukuran |
|---|---|---|
| `klaim_berlabel.baris[]` | `id, keluarga, aspek, klaim, label, kutipan, sumber, url, tanggal_sumber, tanggal_dicek, penjelasan, kuis` | 112 baris (71 resmi, 21 terukur, 20 spekulasi; 45 bertanda `kuis`) |
| `matriks_keterbukaan` | `aspek[7]`, `baris[8]` dengan `sel.{aspek}.{status, ket, url}` | 56 sel |
| `enam_alasan` | `alasan[6]`, `modul_pembahas[6]`, `keluarga[6]`, `sel.{keluarga}[6].{kekuatan, kutipan, url, tanggal}` | 36 sel |
| `linimasa_rilis.baris[]` | `tanggal, vendor, model, jenis, catatan, url` | 71 rilis (Jan 2025 – Des 2026) |
| `snapshot_tier.baris[]` | `keluarga, urutan, tier, model, id_api, harga_input, harga_output, harga_campuran_3_1, url_harga, eci{eci, ci, tanggal_rilis, akses}, arena{rating, ci95, suara, peringkat}, catatan` | 13 model, 4 keluarga |
| `frontier_terbuka_tertutup` | `tertutup[]`, `terbuka[]` (running max ECI atas seluruh CSV), `selisih[]` | 25 + 24 titik (sejak 2023; setelah disaring ≥ 2024-01-01 untuk G5: 24 + 19); 19 selisih |
| `asia_tenggara.baris[]` | inisiatif regional | 4 baris |
| `kuis_urutan.id[]` | 15 id klaim seimbang | 15 |
| `vektor_uji` | per lab | 5 lab |

Setiap dataset punya `_sumber` dan `_tanggal`; lisensi data papan dicatat di `snapshot_tier._lisensi`.

## 4. Kode terverifikasi & referensi fungsi

`meta.fns` modul ini kosong: tidak ada kartu fungsi wajib. Kode di bawah adalah kode pendamping (`code/`) dan skrip riset. Versi: Python 3.12 (venv kursus); SDK vendor diintrospeksi di venv sekali-pakai `.work/scratch/riset-M44/venv` karena tidak terpasang di venv bersama: **openai 3.76.1, anthropic 2.25.0, google-genai 3.12.0** (versi PyPI terbaru per FACTS-RISET, 24 Des 2026).

### 4.1 `code/validasi_frontier.py` — `[dijalankan]`

Tujuan: memastikan setiap baris data frontier punya URL, tanggal, dan label/status yang sah. Acuan lengkap: `.work/scratch/riset-M44/validasi_frontier.py` (builder boleh menyalin dan merapikan). Inti logika:

```python
LABEL = {"resmi", "terukur", "spekulasi"}
STATUS = {"rinci", "singkat", "tidak"}
RE_URL = re.compile(r"^https?://[^\s]+$")
RE_TGL = re.compile(r"^\d{4}-\d{2}(-\d{2})?$")   # YYYY-MM-DD atau YYYY-MM bila hari tidak diketahui

def validasi(data):
    salah = []
    for nama, ds in data.items():                     # tiap dataset wajib _sumber dan _tanggal
        if not isinstance(ds, dict) or "_sumber" not in ds or "_tanggal" not in ds:
            salah.append(f"{nama}: dataset tanpa _sumber/_tanggal")
    for b in data["klaim_berlabel"]["baris"]:
        if not cek_url(b.get("url")): salah.append(f"{b['id']}: URL tidak sah")
        if not cek_tgl(b.get("tanggal_sumber")): salah.append(f"{b['id']}: tanggal_sumber tidak sah")
        if b.get("label") not in LABEL: salah.append(f"{b['id']}: label di luar {sorted(LABEL)}")
        if b.get("label") == "spekulasi" and "Asal-usul" not in b.get("kutipan", ""):
            salah.append(f"{b['id']}: baris spekulasi wajib menulis asal-usul")
    # ... matriks (status + URL per sel), enam_alasan (kekuatan 0/1/2 + URL + tanggal),
    #     linimasa (URL + tanggal), snapshot_tier (URL harga)
    return salah
```

Keluaran nyata pada sidecar final (24 Des 2026):

```text
klaim: 112 baris; label: {'resmi': 71, 'spekulasi': 20, 'terukur': 21}
matriks: 8 vendor; linimasa: 71 rilis; tier: 13 model
OK: setiap baris punya URL, tanggal, dan label/status yang sah
exit=0
```

Uji negatif (tiga baris dirusak sengaja) mengembalikan:
`["K001: label 'rumor' di luar ['resmi', 'spekulasi', 'terukur']", 'K002: URL tidak sah', 'K003: tanggal_sumber tidak sah']`.

Jebakan: (a) baca JSON dengan `encoding="utf-8"` (teks memuat "–", "≈", "×"); (b) di Windows, cetak dengan `PYTHONIOENCODING=utf-8` bila keluaran dipipa (FACTS §1); (c) baris DeepSeek-V3 semula bertanggal `2024-12`; verifikator mengisinya `2024-12-27` (arXiv v1, dicek 24 Des 2026). Validator tetap menerima `YYYY-MM` untuk sumber yang hari terbitnya tidak diketahui.

### 4.2 Selisih garis depan terbuka vs tertutup dari ECI — `[dijalankan]`

```python
import csv, datetime as dt
rows = [r for r in csv.DictReader(open("eci_scores.csv", encoding="utf-8")) if r["eci"] and r["date"]]
rows.sort(key=lambda r: r["date"])
def garis_depan(grup):
    best, out = -1.0, []
    for r in rows:
        if r["Accessibility group"] == grup and float(r["eci"]) > best:
            best = float(r["eci"]); out.append(r)
    return out
tertutup, terbuka = garis_depan("Closed weights"), garis_depan("Open weights")
for o in terbuka:
    if o["date"] < "2024-01-01": continue
    c = next(c for c in tertutup if float(c["eci"]) >= float(o["eci"]))
    hari = (dt.date.fromisoformat(o["date"]) - dt.date.fromisoformat(c["date"])).days
    print(o["Display name"], o["eci"], "<-", c["Display name"], c["date"], round(hari / 30.44, 1), "bulan")
```

Keluaran (cuplikan nyata): `DeepSeek-R1 138.64 <- o1 2024-12-17 1.1 bulan` … `Kimi K3 158.36 <- GPT-5.4 Pro 2026-03-05 4.4 bulan` … `Kimi K3.1 Pro 161.08 <- GPT-5.5 Pro 2026-04-23 6.0 bulan`. Berkas sumber: `https://epoch.ai/data/eci_scores.csv` (292 baris, CC BY 4.0, diunduh 24 Des 2026; kolom `eci_ci_low/high` kosong untuk model jangkar Claude 3.5 Sonnet = 130 dan GPT-5 = 150, jadi baca CI dengan `or "nan"`).

### 4.3 Pembangun sidecar — `[dijalankan]`

`.work/scratch/riset-M44/build_sidecar.py` menulis seluruh sidecar dan menghitung vektor uji dari data di berkas itu sendiri (klaim ditulis tangan dari dokumen yang dibuka; ECI dari CSV Epoch; Arena dari `datasets-server.huggingface.co/rows?dataset=lmarena-ai/leaderboard-dataset&config=text_style_control&split=latest`, 500 baris dalam 5 halaman, kategori `overall` dan `chinese`). Rating CI = rating ± 1,96·√variance (konvensi dataset, sama dengan R40).

### 4.4 `code/contoh_api_tiga_vendor.py` — `[tidak dijalankan: butuh kunci API berbayar]`; signature `[introspeksi]`

```python
"""Bentuk pemanggilan dasar tiga API frontier menurut dokumentasi dan SDK resmi (24 Des 2026).
[tidak dijalankan: butuh kunci API berbayar]. Signature diintrospeksi pada openai 3.76.1,
anthropic 2.25.0, google-genai 3.12.0."""
PROMPT = "Jelaskan dalam tiga kalimat mengapa langit berwarna biru."

def panggil_openai():
    from openai import OpenAI                       # openai 3.76.1
    client = OpenAI()                               # membaca OPENAI_API_KEY
    resp = client.responses.create(
        model="gpt-6.2-sol",                        # ID persis dari halaman model OpenAI
        input=PROMPT,
        reasoning={"effort": "medium"},             # none|minimal|low|medium|high|xhigh|max (subset per model)
        max_output_tokens=2000,
    )
    return resp.output_text

def panggil_anthropic():
    import anthropic                                # anthropic 2.25.0
    client = anthropic.Anthropic()                  # membaca ANTHROPIC_API_KEY
    msg = client.messages.create(
        model="claude-opus-5-6",
        max_tokens=2000,
        messages=[{"role": "user", "content": PROMPT}],
        output_config={"effort": "medium"},         # low|medium|high|xhigh|max; thinking adaptif selalu aktif
    )
    return "".join(b.text for b in msg.content if b.type == "text")

def panggil_gemini():
    from google import genai                        # google-genai 3.12.0
    from google.genai import types
    client = genai.Client()                         # membaca GEMINI_API_KEY atau GOOGLE_API_KEY
    resp = client.models.generate_content(
        model="gemini-4-neon",
        contents=PROMPT,
        config=types.GenerateContentConfig(
            thinking_config=types.ThinkingConfig(thinking_level="high")),  # minimal|low|medium|high|xhigh (per model)
    )
    return resp.text
```

**Referensi pemanggilan (bukan kartu fungsi wajib; hasil introspeksi 24 Des 2026).**

| Pemanggilan | Parameter yang dipakai | Tipe / nilai sah | Catatan dan jebakan |
|---|---|---|---|
| `OpenAI().responses.create(...)` (39 parameter) | `model`, `input`, `reasoning`, `max_output_tokens` | `reasoning.effort` ∈ Literal `none, minimal, low, medium, high, xhigh, max` | `temperature`/`top_p` masih ada di signature, tetapi GPT-6 Astra menolaknya; di GPT-6.x hanya diterima saat effort `none` (FACTS §4). Hasil teks: `resp.output_text` (ada di `Response`). |
| `Anthropic().messages.create(...)` (23 parameter) | `model`, `max_tokens` (wajib), `messages` (wajib), `output_config` | `OutputConfigParam.effort` ∈ Literal `low, medium, high, xhigh, max`; `thinking: ThinkingConfigParam` | `temperature`, `top_p`, `top_k` **tidak ada** di signature SDK 2.25.0; `budget_tokens`/`disabled` pada Fable 5.2 → 400; prefill pesan asisten ditolak (FACTS §4). Teks: blok `type == "text"`; blok thinking berisi ringkasan, bukan reasoning mentah. |
| `genai.Client().models.generate_content(model, contents, config=None)` | `config.thinking_config.thinking_level` | enum `ThinkingLevel`: `MINIMAL, LOW, MEDIUM, HIGH, XHIGH` (string huruf kecil juga diterima: `"high"` → `ThinkingLevel.HIGH`) | `GenerateContentConfig` masih punya `temperature`, tetapi Gemini 4 mengabaikannya (FACTS §4). Level yang sah berbeda per model (Carbon low/medium/high). Teks: `resp.text`. |

Dokumentasi yang dicek: developers.openai.com/api/docs (models, changelog), platform.claude.com/docs (models overview, release notes), ai.google.dev/gemini-api/docs (models, thinking).

### Kartu tambahan dari kode modul (orchestrator, gelombang 7)

**`json.loads`**: `loads(s, *, cls=None, object_hook=None, parse_float=None, parse_int=None, parse_constant=None, object_pairs_hook=None, **kw)` (inspect.signature di venv kursus (Python 3.12.10); kartu ditambahkan orchestrator 26 Des 2026 setelah builder M44 memakainya). Mengurai string JSON menjadi objek Python; dipakai `code/validasi_frontier.py` untuk membaca sidecar riset dan potongan JSON di dalam aset `.js`.

**`statistics.median`**: `median(data)` (inspect.signature di venv kursus (Python 3.12.10); kartu ditambahkan orchestrator 26 Des 2026 setelah builder M44 memakainya). Nilai tengah setelah diurutkan (untuk jumlah genap, rata-rata dua nilai tengah); dipakai `code/selisih_eci.py` dan `code/hitung_angka.py` untuk median selisih waktu terbuka–tertutup dan median jeda rilis.

## 5. Angka penting & praktik industri

### 5.1 Snapshot tier per 24 Des 2026 (dibundel: harga resmi + ECI + Arena)

Harga per 1 juta token (input/output) dari halaman resmi; ECI dari `eci_scores.csv` (CC BY 4.0); Arena dari dataset resmi, `text_style_control`, kategori overall, terbit 23 Des 2026 (CC BY 4.0).

| Keluarga | Tier | Model (ID) | Harga | Campuran 3:1 | ECI [CI 95%] | Arena (± CI) |
|---|---|---|---|---|---|---|
| OpenAI | flagship | GPT-6.3 Astra (`gpt-6.3-astra`) | $8 / $40 | 16,00 | 174,66 [170,54; 179,24] | 1552,14 ± 9,96 (#1) |
| OpenAI | menengah | GPT-6.2 Sol (`gpt-6.2-sol`) | $2 / $10 | 4,00 | 169,33 [166,13; 172,89] | 1465,33 ± 5,68 (#62) |
| OpenAI | cepat | GPT-6.1 Terra (`gpt-6.1-terra`) | $1 / $5 | 2,00 | 167,52 [164,51; 170,79] | 1474,53 ± 6,53 (#46) |
| OpenAI | terhemat | GPT-6 Luna (`gpt-6-luna`) | $0,10 / $0,50 | 0,20 | 156,86 [154,96; 158,83] | 1440,56 ± 3,46 (#109) |
| Anthropic | flagship | Claude Fable 5.2 (`claude-fable-5-2`) | $8 / $40 | 16,00 | 172,09 [168,64; 175,92] | 1505,33 ± 6,97 (#6) |
| Anthropic | default disarankan | Claude Opus 5.6 (`claude-opus-5-6`) | $4 / $20 | 8,00 | 174,70 [169,98; 180,18] | belum ada (rilis 21 Des) |
| Anthropic | menengah | Claude Sonnet 5.6 (`claude-sonnet-5-6`) | $2 / $10 | 4,00 | 168,94 [165,36; 172,79] | belum ada |
| Anthropic | terhemat | Claude Haiku 5.5 (`claude-haiku-5-5`) | mulai $0,10 / $0,50 | 0,20 | 160,05 [157,88; 162,42] | 1423,69 ± 5,14 (#139) |
| Google | flagship | Gemini Carbon (`gemini-4-carbon`) | $4 / $20 | 8,00 | 169,61 [166,55; 173,11] | 1528,27 ± 6,37 (#2) |
| Google | frontier cepat | Gemini Neon (`gemini-4-neon`) | $3 / $15 | 6,00 | 170,89 [167,62; 174,55] | 1516,65 ± 6,26 (#4) |
| Google | volume tinggi | Gemini Helium (`gemini-helium`) | $1,50 / $7,50 | 3,00 | 166,72 [163,64; 170,20] | 1496,56 ± 9,55 (#14) |
| DeepSeek | flagship terbuka | DeepSeek-V4-Pro-0813 (`deepseek-v4-pro`) | $0,66 / $1,98 (off-peak) | 0,99 | 155,68 [153,80; 157,71] | 1463,96 ± 6,68 (#66) |
| DeepSeek | hemat terbuka | DeepSeek-V4.1-Flash (`deepseek-flash`) | $0,15 / $0,60 (off-peak) | 0,2625 | 158,75 (versi 1017) | tidak ada di snapshot |

Catatan wajib di halaman: (a) ECI V4.1-Flash untuk versi 1017, sedangkan API kini melayani 1214; (b) Arena memakai label effort (Max/High/xHigh) yang berbeda per model; (c) peringkat Arena di tabel adalah urutan ordinal dataset, bukan rank (UB); (d) harga campuran bukan biaya per tugas.

### 5.2 Angka yang hanya boleh dikutip di prosa (ToS melarang reproduksi; dicek R40)

- Artificial Analysis Intelligence Index v5.1.1 (dibaca 24 Des 2026, lewat R40): Claude Opus 5.6 (max) 65 dengan US$11,54 per tugas; Claude Fable 5.2 (max) 62; GPT-6.3 Astra (max) 61 dengan US$8,71 per tugas; GPT-6.2 Sol (max) 54 dengan US$1,14. Perkiraan kasar (aturan praktis, biaya dianggap didominasi output): Astra ±217.750 token output-setara per tugas, Opus 5.6 ±577.000, rasio ±2,65×. Inilah sebabnya harga per token yang 2× lebih mahal bisa menghasilkan biaya per tugas lebih rendah.
- ARC Prize (papan dibuka R44, 24 Des 2026; kolom: ARC-AGI-1 / ARC-AGI-2 / ARC-AGI-3 Standard / ARC-AGI-3 Provider Adapter / biaya): Claude Opus 5.6 98,5% / 95,4% / 86,6% / 100,0% / US$12,0K; GPT-6.3 Astra 98,5% / 95,8% / 83,0% / 100,0% / US$22,1K; Claude Fable 5.2 98,5% / 93,8% / 81,2% / 97,7% / US$21,9K; DeepSeek V4.1 Flash 1214 95,5% / 80,8% / 1,2% / 16,1% / US$902,69; Claude Haiku 5.5 89,0% / 61,3% / 0,5% / 2,8% / US$388,11; GPT-6 Luna 86,7% / 59,3% / 0,2% / 0,6% / US$241,28. Per effort (FACTS R25): ARC-AGI-2 Luna `max` US$0,062 per tugas vs Astra `max` US$0,660 per tugas. Harness Provider Adapter menaikkan DeepSeek V4.1 Flash dari 1,2% ke 16,1%: efek harness juga besar pada model kecil.

### 5.3 Pengukuran pihak ketiga lain (bersumber, bertanggal)

| Pengukur | Angka | Tanggal | Catatan |
|---|---|---|---|
| METR Q4 2026 | doubling time horizon 3,61 bulan (CI 2,08–4,94); GPT-6 Astra p50 2.416 menit (CI 792–158.701); Claude Opus 5.5 2.337 menit | 20 Nov 2026 | suite TH1.1 + TH2; TH1.1 disebut jenuh |
| METR | loss OpenAI turun ±4–10× lebih cepat sejak awal 2026 | 24 Nov 2026 | tanpa konsensus tafsir |
| METR | Mythos 5.2: "share similar weaknesses" dengan Opus 5.5 | 9 Nov 2026 | teks disetujui bersama Anthropic |
| Vectara HHEM-2.3 | halusinasi ringkasan: DeepSeek-V4.1-Flash 4,2%; gpt-6-sol 6,5%; gpt-6-astra 8,7%; claude-opus-5-5 9,9%; gemini-4-argon 12,1% | 30 Nov 2026 | metrik sempit (dibaca R30) |

### 5.4 Praktik industri saat membedah model frontier (aturan praktis)

1. Simpan tanggal dan URL setiap angka; untuk papan, simpan juga versi indeks, harness, effort, dan lisensi data.
2. Jangan menggabungkan angka dari protokol berbeda dalam satu peringkat (AA ≠ ECI ≠ Arena ≠ ARC).
3. Bedakan "nama endpoint" dari "bobot di baliknya": `deepseek-flash` berganti dari V4-Flash ke V4.1-Flash-1214 tanpa ganti nama; `gemini-4-argon` dialihkan ke Carbon.
4. Untuk model tertutup, tulis "tidak dipublikasikan" alih-alih mengisi tebakan.
5. Saat vendor mengutip skor sendiri, catat bahwa itu klaim vendor dengan setelan internal (Anthropic sendiri menyebut garis ECI-nya "not like-for-like" dengan OpenAI).

## 6. Perkembangan terbaru 2025–2026

Daftar lengkap 71 rilis ada di sidecar `linimasa_rilis`. Yang paling relevan untuk pertanyaan "mengapa kuat":

| Tanggal | Peristiwa | Sumber primer | Mengapa penting |
|---|---|---|---|
| 2025-01-22 | DeepSeek-R1: reasoning lewat RL murni | arXiv 2501.12948 | bukti terbuka alasan 2; selisih ECI ke o1 hanya ±1 bulan |
| 2025-08-05 | gpt-oss: MoE, distilasi + RL, 2,1 juta H100-jam | arXiv 2508.10925 | satu-satunya arsitektur OpenAI yang terbuka |
| 2026-02-23 | Anthropic: tuduhan distilasi 16 juta percakapan | anthropic.com/news | distilasi antar-lab menjadi isu resmi |
| 2026-04-26 | DeepSeek-V4: CSA/HCA, mHC, Muon, 1M konteks | arXiv 2606.19348 | alasan 3 dan 4 terdokumentasi rinci |
| 2026-07-09 | GPT-5.6 Sol/Terra/Luna: nama tier benda langit | changelog OpenAI | awal sistem tier yang dipakai modul |
| 2026-07-27 | Kimi K3: 2,8T/104B, RL agentic sejuta token | arXiv 2607.24653 | frontier open-weight dengan pengakuan selisih |
| 2026-09-03 | GPT-6 Astra; parameter sampling dihapus | changelog OpenAI | perilaku model tidak bisa diintip lewat logprobs |
| 2026-10-13 | Gemini 4 Argon: satu kalimat "sparse MoE" | kartu model DeepMind | satu-satunya pernyataan arsitektur vendor tertutup besar |
| 2026-11-09 | Fable 5.2 & Mythos 5.2: dua konfigurasi satu model | system card | tier dibedakan safeguard, bukan ukuran |
| 2026-11-22 | OpenAI "Perplexity and Intelligence" | openai.com | kurva loss vendor tertutup pertama |
| 2026-12-04 | Anthropic "pacing the frontier" | anthropic.com/research | RL vs loss, < 10²⁶ FLOPs, tier beda di pretrained model |
| 2026-12-11 | GPT-6.3 Astra; persistent reasoning 24 jam | changelog + system card | test-time compute dan harness menyatu |
| 2026-12-18 | Gemini Helium: "adapted from Gemini 4 Hydrogen" | kartu model | tier hemat lebih baru dan lebih baik |
| 2026-12-21 | Claude Opus 5.6 & Sonnet 5.6; system card 276 hlm. | release notes | kemampuan riset AI sengaja dibatasi |
| 2026-12-21 | GPT-Ada (akses terbatas, program Voyager) | ECI Epoch; liputan media | halaman primer belum dibuka (§15) |

## 7. Spesifikasi lab interaktif

Semua lab memuat aset `frontier-data` (dikemas dari sidecar `research/data/R44-frontier-2026.json`, ±138 KB; jauh di bawah anggaran 1,5 MB). Semua lab menampilkan kotak **"sumber dan tanggal: dokumen primer per baris, dicek 24 Des 2026"** dan, untuk skor papan, kotak lisensi ("Epoch ECI dan Arena: CC BY 4.0; angka Artificial Analysis/ARC Prize hanya dikutip di teks"). Tidak ada data ilustratif; semua baris bersumber.

### 7.1 `lab-enam-alasan-3d` — Enam Alasan × Keluarga Model (3D, aset nyata)

**Tujuan.** Menunjukkan seberapa kuat bukti tiap alasan untuk tiap keluarga. **Yang harus disadari:** lab terbuka mengungkap arsitektur dan resep training (balok tinggi di alasan 3–4); vendor tertutup lebih banyak mengungkap perilaku, test-time compute, dan produk (balok tinggi di alasan 5–6), sedangkan alasan arsitektur mereka hampir rata.

**Data.** `enam_alasan`: `alasan[6]`, `modul_pembahas[6]`, `keluarga[6]` = DeepSeek, GPT (OpenAI), Claude (Anthropic), Gemini (Google), Kimi (Moonshot), Qwen (Alibaba); `sel[keluarga][i] = {kekuatan ∈ {0,1,2}, kutipan, url, tanggal}`.

**Algoritma.**
```
H = {0: 0.08, 1: 0.5, 2: 1.0}            # tinggi balok; 0 tetap terlihat sebagai "tunggul" yang bisa diklik
for i, alasan in enumerate(alasan):        # sumbu x
  for j, kel in enumerate(urutanKeluarga): # sumbu z; urutan bawaan = keluarga[]; mode "kelompok" = terbuka dulu
    c = sel[kel][i]
    box(x = i*1.4, z = j*1.4, h = H[c.kekuatan]*3, warna = warnaStatus[c.kekuatan], data = c)
onClick(box) -> panel: kutipan, URL (tautan), tanggal, "dibahas di <modul_pembahas[i]>"
bidangRataRata (opsional): untuk tiap alasan, tinggi = mean(kekuatan) kelompok terbuka dan tertutup
```
**Kontrol.** Urutan keluarga: `bawaan` | `kelompok terbuka/tertutup` (default bawaan); centang alasan 1–6 (default semua); toggle "bidang rata-rata kelompok" (default mati); tombol "tampilan 2D" (heatmap 6 × 6, otomatis di layar < 640 px).
**Visual.** `V3.box` per sel, `V3.label` untuk sumbu; warna: rinci = aksen penuh, singkat = aksen 50%, tidak = abu-abu dengan label "tidak diungkap". Legenda menyertakan simbol (●, ◐, ○) agar aman buta warna.
**Vektor uji** (dihitung `build_sidecar.py`):
| Input | Output |
|---|---|
| rata-rata kekuatan alasan 3–4, keluarga terbuka (DeepSeek, Kimi, Qwen) | 2,0 |
| rata-rata kekuatan alasan 3–4, keluarga tertutup (GPT, Claude, Gemini) | 0,1667 |
| rata-rata kekuatan alasan 5–6, terbuka | 1,5 |
| rata-rata kekuatan alasan 5–6, tertutup | 2,0 |
| total kekuatan per keluarga (urutan `keluarga[]`) | [11, 7, 8, 7, 11, 8] |
| tinggi untuk kekuatan 0/1/2 | [0,08; 0,5; 1,0] |

**Kasus tepi.** Kutipan panjang dipotong 200 karakter dengan "…" dan tautan; sel tanpa data tidak ada (validator menjamin); jangan menampilkan rata-rata gabungan semua keluarga sebagai "skor kekuatan model" (ini kekuatan *bukti*, bukan kekuatan model; tulis di judul sumbu).

### 7.2 `lab-matriks-keterbukaan` — Siapa Mengungkap Apa (2D, aset nyata)

**Tujuan.** Matriks vendor × aspek dengan tiga status dan tautan sumber. **Yang harus disadari:** untuk model tertutup, hampir semua pertanyaan arsitektur jawabannya "tidak dipublikasikan"; lab terbuka sebaliknya jarang mempublikasikan bagian keselamatan.

**Data.** `matriks_keterbukaan.aspek` = arsitektur, jumlah_parameter, data, compute, post_training, evaluasi, keselamatan; `baris[8]` = OpenAI (GPT-6.3 Astra), Anthropic (Opus 5.6/Fable 5.2), Google (Carbon/Argon), OpenAI bobot terbuka (gpt-oss-120b), DeepSeek (V4-Pro), Moonshot (Kimi K3), Z.ai (GLM-5), Alibaba Qwen (Qwen4-35B-A3B); tiap sel `{status, ket, url}`.

**Algoritma.**
```
render Plot.matrix(baris × aspek, warna = {rinci: hijau, singkat: kuning, tidak: abu})
ringkasanBaris[v] = hitung status per vendor
sorotInti: hitung 'tidak' pada {arsitektur, jumlah_parameter, compute}
filter: semua | tertutup | terbuka
klik sel -> popup: ket + URL + "dicek 24 Des 2026"
```
**Kontrol.** Filter jenis (default semua); toggle "sorot tiga aspek inti" (default aktif); toggle "urutkan menurut jumlah 'tidak'".
**Visual.** Matriks 8 × 7 dengan simbol status di tiap sel (●/◐/○) dan ringkasan per baris di kanan; baris gpt-oss diberi penanda "vendor sama, model terbuka".
**Vektor uji.**
| Input | Output |
|---|---|
| hitung status OpenAI (tertutup) | tidak 3, singkat 2, rinci 2 |
| hitung status Google | singkat 5, tidak 1, rinci 1 |
| hitung status OpenAI bobot terbuka | rinci 5, singkat 2 |
| jumlah "tidak" pada tiga aspek inti: OpenAI, Anthropic, Google | [3, 2, 1] |
| jumlah "tidak" pada tiga aspek inti: DeepSeek, Kimi, GLM | [1, 1, 1] |
| porsi sel "tidak" seluruh matriks | 0,2679 (15/56) |

**Kasus tepi.** Status Anthropic "compute = singkat" karena pernyataan tingkat vendor (< 10²⁶ FLOPs), bukan angka per model: tampilkan keterangannya. Status keselamatan "tidak" untuk DeepSeek, Kimi, GLM berdasarkan pencarian kata kunci di HTML arXiv; tulis "tidak ditemukan di laporan" bukan "tidak ada sama sekali".

### 7.3 `lab-linimasa-rilis` — Linimasa Rilis Dua Tahun (2D, aset nyata)

**Tujuan.** Rilis model tiga vendor besar dan beberapa lab terbuka, Jan 2025 – 24 Des 2026, dari changelog resmi. **Yang harus disadari:** laju rilis sudah bulanan, bahkan mingguan; pengetahuan "model terbaru" basi dalam hitungan minggu.

**Data.** `linimasa_rilis.baris[71]` = `{tanggal, vendor, model, jenis, catatan, url}` (OpenAI 17, Anthropic 20, Google 18, lab terbuka 16: DeepSeek 5, Alibaba 4, Moonshot 2, Z.ai 2, Meta 1, MiniMax 1, Mistral 1; OpenAI gpt-oss dan Google Gemma 4 masuk lajur vendornya dengan jenis "terbuka").

**Algoritma.**
```
lajur = [OpenAI, Anthropic, Google, "Lab terbuka"]; x = tanggal (skala waktu linear)
titik per baris; warna = vendor; bentuk = jenis (lingkaran tertutup / berlian terbuka)
kursor tanggal t: modelTerbaru(v, t) = baris terakhir vendor v, jenis tertutup, tanggal ≤ t
jeda(window) = median selisih hari antar-TANGGAL UNIK rilis tiga vendor besar (jenis tertutup) dalam window
klik titik -> catatan + tautan changelog
```
**Kontrol.** Slider "tanggalmu tahu" (2025-01-01 … 2026-12-24, default 2026-10-01); pilihan window jeda: `2025` | `1 Jul–24 Des 2026` (default yang kedua); toggle lajur lab terbuka (default aktif).
**Visual.** `Plot` lajur horizontal; panel kanan "Jika pengetahuanmu berhenti di <t>, kamu melewatkan N rilis" (N = jumlah baris dengan tanggal > t).
**Vektor uji.**
| Input | Output |
|---|---|
| jumlah baris per vendor | OpenAI 17, Anthropic 20, Google 18, DeepSeek 5, Alibaba 4, Moonshot 2, Z.ai 2, Meta 1, MiniMax 1, Mistral 1 |
| median jeda, tiga vendor besar, 1 Jul – 24 Des 2026 | 6,0 hari |
| median jeda, tiga vendor besar, 2025 | 16 hari |
| jumlah tanggal rilis unik tiga vendor besar, 1 Jul – 24 Des 2026 | 21 |
| model terbaru per 2026-10-01 (OpenAI, Anthropic, Google) | GPT-6.1 Sol; Claude Sonnet 5.5; Gemini 3.8 Flash (GA) |
| model terbaru per 2026-12-24 | GPT-6.3 Astra; Claude Opus 5.6 / Sonnet 5.6; Gemini Helium (GA) |

**Kasus tepi.** Beberapa rilis pada tanggal sama (mis. 2026-12-21): hitung tanggal unik untuk jeda; tanggal Gemini 3.6/3.7 Flash adalah tanggal kartu model (diberi catatan); lab terbuka memakai tanggal repo HF, bukan tanggal pengumuman.

### 7.4 `lab-tier-keluarga` — Satu Keluarga, Banyak Tier (2D, aset nyata)

**Tujuan.** Untuk tiap keluarga: tier terhadap harga dan skor pada beberapa papan publik bertanggal, termasuk tier yang disebut pemilik kursus (GPT-6 Luna … GPT-6.3 Astra; Claude Opus dan Fable). **Yang harus disadari:** tier terhemat mengerjakan sebagian besar tugas dengan sebagian kecil biaya, tetapi runtuh pada tugas tersulit; flagship bukan selalu yang tertinggi di setiap papan.

**Data.** `snapshot_tier.baris[13]` (§5.1). Kotak teks (bukan data plot) untuk angka ARC Prize: ARC-AGI-3 Standard Luna 0,2%, Haiku 5.5 0,5%, DeepSeek V4.1 Flash 1,2% vs Opus 5.6 86,6%, GPT-6.3 Astra 83,0%.

**Algoritma.**
```
x = log10(harga_campuran_3_1); y = eci.eci (error bar = eci.ci) | arena.rating (± ci95)
garis menghubungkan tier dalam satu keluarga menurut 'urutan'
rasioHarga(keluarga) = harga_input(flagship) / harga_input(terhemat)
pWin(A, B) = 1 / (1 + 10^(-(R_A - R_B)/400))      # hanya bila keduanya punya rating Arena
```
**Kontrol.** Sumbu y: `ECI` | `Arena` (default ECI); centang keluarga (default semua); toggle CI (default aktif); kalkulator pertandingan: pilih model A dan B (default Astra vs Luna).
**Visual.** Scatter 2D, empat warna keluarga, label ID model; panel "rasio harga flagship : terhemat" per keluarga; peringatan tetap "harga campuran ≠ biaya per tugas (lihat M45)".
**Vektor uji.**
| Input | Output |
|---|---|
| rasio harga Astra : Luna (input, output) | [80, 80] |
| harga campuran 3:1 GPT-6.3 Astra | 16,0 |
| harga campuran 3:1 Claude Haiku 5.5 | 0,2 |
| selisih ECI Astra − Luna | 17,8 |
| pWin Arena Astra (1552,14) vs Luna (1440,56) | 0,6553 |
| pWin Arena Fable 5.2 (1505,33) vs Haiku 5.5 (1423,69) | 0,6154 |
| rasio harga Carbon : Helium (input) | 2,6667 |
| log10(80) | 1,9031 |

**Kasus tepi.** Opus 5.6, Sonnet 5.6, dan V4.1-Flash tidak punya rating Arena: di mode Arena titiknya disembunyikan dengan label "belum ada di snapshot 23 Des 2026" dan kalkulator menonaktifkan pilihan itu. Harga Haiku 5.5 "from" (prompt ≤ 100K token). Harga DeepSeek memakai tarif off-peak cache miss (catat di tooltip).

### 7.5 `lab-resmi-atau-spekulasi` — Resmi, Terukur, atau Spekulasi? (2D, aset nyata)

**Tujuan.** Kuis klaim tentang model frontier: pembaca memberi label, lab menampilkan sumber dan penjelasan. **Yang harus disadari:** banyak klaim populer (ukuran model tertutup, biaya US$6 juta, "Mythos lebih besar") tidak punya sumber primer; dan "resmi" berarti *dinyatakan vendor*, bukan *pasti benar*.

**Data.** `klaim_berlabel.baris` (112 baris; 45 bertanda `kuis`) dan `kuis_urutan.id` (15 id, berselang resmi–terukur–spekulasi): K001, K036, K008, K004, K060, K016, K006, K063, K034, K007, K085, K035, K015, K095, K041.

**Algoritma.**
```
mode "15 soal" (default): urutan = kuis_urutan.id
mode "semua kuis": 45 klaim kuis, diacak dengan mulberry32(seed=44) (RNG bersama kursus)
untuk tiap soal: tampilkan klaim -> tombol [resmi | terukur | spekulasi]
  setelah menjawab: tampilkan label benar, kutipan atau asal-usul, sumber, URL, tanggal, penjelasan
skor = jumlah jawaban sama dengan label; akhir: matriks kebingungan 3×3
```
**Kontrol.** Mode (default 15 soal); tombol "ulang"; toggle "tampilkan keluarga model" (default aktif).
**Visual.** Kartu klaim besar; setelah dijawab, pita warna label; ringkasan akhir dengan matriks kebingungan dan tiga contoh klaim yang paling sering keliru.
**Vektor uji.**
| Input | Output |
|---|---|
| kunci 15 soal (urutan `kuis_urutan`) | resmi, terukur, spekulasi, diulang 5 kali |
| skor bila semua dijawab "resmi" | 5 / 15 |
| skor bila "resmi" dan "terukur" tertukar | 5 / 15 |
| skor bila semua benar | 15 / 15 |
| jumlah klaim per label (seluruh tabel) | resmi 71, terukur 21, spekulasi 20 |
| jumlah klaim kuis per label | resmi 24, spekulasi 14, terukur 7 |

**Kasus tepi.** Klaim gabungan (tuduhan distilasi K015 resmi vs atribusi kemampuan K016 spekulasi) harus muncul berdekatan di penjelasan; teks kutipan berbahasa Inggris ditampilkan apa adanya dalam tanda kutip dengan terjemahan singkat di bawahnya.

## 8. Spesifikasi gambar, diagram & storyboard video

Semua gambar digambar ulang sebagai SVG; tidak ada gambar paper atau grafik vendor yang disalin.

- **G1 Peta dokumen primer dan isinya.** Delapan kotak dalam dua baris: (atas) halaman model, changelog, system card, kartu model; (bawah) laporan teknis, tulisan riset lab, laporan transparansi, pengukuran pihak ketiga. Tiap kotak: ikon dokumen, satu contoh nyata bertanggal (tabel §2.1), dua baris "bisa diambil" (hijau) dan satu baris "biasanya tidak ada" (abu). Panah bernomor 1→6 menunjukkan urutan membaca. Kotak kesembilan kecil bergaris putus "config.json + metadata bobot (model terbuka) → M20".
- **G2 Enam alasan dengan modul pembahas.** Enam ubin vertikal; tiap ubin: nama alasan, satu angka bersumber, chip modul. Isi: (1) log-perplexity 0,99 → < 0,8 (OpenAI, 22 Nov 2026) → M14, M16; (2) AECI 127 → 149 dengan loss ±0,904 → 0,902 (Anthropic, 4 Des 2026) → M24, M25; (3) 27% FLOPs, 10% KV cache pada 1M (DeepSeek-V4) → M17, M18; (4) 49B dari 1,6T aktif = 3,06% → M19; (5) persistent reasoning ≤ 24 jam per giliran (OpenAI) → M25; (6) ARC-AGI-3 86,6% (Standard) vs 100% (Adapter), model sama → M31–M33.
- **G3 Kartu ringkas tiap studi kasus (hanya fakta bersumber).** Enam kartu (DeepSeek, GPT, Claude, Gemini, Kimi, Qwen) dengan tujuh kolom §3.2; tiap butir membawa id klaim (mis. "K021") dan label berwarna. Kartu tertutup menampilkan blok abu-abu "tidak dipublikasikan: arsitektur, parameter, compute" sebesar ruang yang sama dengan blok arsitektur di kartu terbuka, supaya kekosongan terlihat.
- **G4 Tangga tier tiap keluarga.** Empat tangga vertikal berdampingan (OpenAI 4 anak tangga, Anthropic 4 + kotak samping "Mythos 5.2 = konfigurasi Fable 5.2 dengan safeguard lebih longgar", Google 3, DeepSeek 2). Tinggi anak tangga = log10 harga campuran 3:1; label: ID model, harga in/out, ECI. Sorot Luna dan Haiku dengan anotasi "80× lebih murah per token daripada flagship keluarganya"; anotasi Google "2,7×".
- **G5 Garis depan terbuka vs tertutup terhadap waktu.** Dua garis tangga (running max ECI) 2024–2026 dari `frontier_terbuka_tertutup`, setelah menyaring titik bertanggal ≥ 2024-01-01 (sidecar juga menyimpan titik 2023: total 25 + 24): tertutup (24 titik, GPT-4 Turbo 124,97 → Claude Opus 5.6 174,70) dan terbuka (19 titik, Mixtral 8x22B 119,09 → Kimi K3.1 Pro 161,08). Panah horizontal untuk tiga selisih: DeepSeek-R1 ↔ o1 (1,1 bulan), Kimi K3 ↔ GPT-5.4 Pro (4,4 bulan), Kimi K3.1 Pro ↔ GPT-5.5 Pro (6,0 bulan). Keterangan: "Epoch AI ECI, CC BY 4.0, dihitung R44, 24 Des 2026".
- **G6 Tiga label klaim.** Diagram alir tiga pertanyaan (§2.2): "Ditulis vendor/lab pemilik?" → resmi; "Diukur pihak luar dengan protokol bertanggal?" → terukur; selain itu → spekulasi + "catat asal-usul". Di bawahnya tiga contoh: K051 (< 10²⁶ FLOPs, resmi tetapi tak terverifikasi), K036 (ECI Astra, terukur), K034 (parameter Astra, spekulasi). Kotak peringatan: "Label menyatakan sumber, bukan kebenaran."

**Video.** Spesifikasi tidak meminta kandidat video buatan sendiri (`videos: []`), jadi tidak ada storyboard. Video YouTube terverifikasi di §12.

## 9. Kesalahan umum, miskonsepsi & tips debugging

**Kesalahan konten yang paling mungkin dibuat builder.**
1. Menulis nama model dari ingatan atau dari catatan pramuka. Salin dari tabel §5.1; ID Helium adalah `gemini-helium` (tanpa angka 4), ID Luna `gpt-6-luna` (tanpa ".0").
2. Menyebut "GPT-6.3 Astra adalah MoE" atau angka parameter model tertutup. Tulis "tidak dipublikasikan".
3. Menyamakan Mythos dengan model yang lebih besar; menyebut Gemini 4 Argon sebagai model aktif (deprecated, dialihkan ke Carbon).
4. Membundel angka Artificial Analysis atau ARC Prize di aset. Hanya Epoch dan Arena yang dibundel.
5. Membandingkan tinggi kurva loss OpenAI dan Anthropic. Dataset berbeda; yang boleh dibandingkan hanya bentuk kurva.
6. Menulis "DeepSeek-V3 dilatih dengan US$6 juta" tanpa kualifikasi "biaya sewa run final, tanpa riset dan ablasi".
7. Menyebut ECI dan Arena sebagai "skor kecerdasan". Tulis apa yang diukur: indeks gabungan benchmark (ECI), preferensi berpasangan manusia (Arena).
8. Menghitung perplexity dengan basis 2 tanpa sadar; OpenAI tidak menyebut basis, gunakan asumsi nat dan tulis asumsinya.
9. Menganggap "terukur" otomatis independen penuh: ringkasan METR untuk Mythos 5.2 disetujui bersama Anthropic.

**Miskonsepsi tambahan (selain lima wajib di §2.11).**
- "Harga per token menentukan biaya." Biaya per tugas = harga × token; Astra lebih mahal per token tetapi lebih murah per tugas daripada Opus 5.6 di Indeks AA (milik M45).
- "Model tertutup tidak mempublikasikan apa pun." Mereka mempublikasikan banyak eval keselamatan dan, sejak Nov–Des 2026, tren loss.
- "Lab terbuka mempublikasikan semuanya." Compute dan keselamatan sering tidak ada (matriks).
- "Benchmark jenuh berarti AGI." ARC-AGI-2 95,8% tetapi ARC-AGI-3 Standard masih 83–87% untuk tier atas.

**Tips debugging untuk builder.**
- Jalankan `python code/validasi_frontier.py <aset>.json` setelah setiap perubahan data; exit 0 = aman.
- Bila angka lab berbeda dari vektor uji, cek: (a) pembulatan (vektor memakai 4 desimal); (b) tanggal unik vs semua baris pada hitung jeda; (c) urutan keluarga di lab 3D.
- Halaman dibuka lewat `file://`: aset harus skrip klasik yang mengisi `VAI.assets['frontier-data']`, bukan `fetch` JSON.
- Teks berisi "–", "≈", "×", "²⁶": simpan berkas sebagai UTF-8; KaTeX untuk 10²⁶ boleh memakai `\(10^{26}\)`.
- Tautan sumber dibuka di tab baru dan halaman tetap berfungsi offline (tautan hanya teks bila offline).

## 10. Bank soal kuis

1. OpenAI melaporkan log-perplexity GPT-3.5 ≈ 0,99. Bila angka itu dalam nat, berapa perplexity-nya?
   - A. 1,99 · B. 2,69 · C. 0,37 · D. 9,77
   - Jawaban: **1** (B). PPL = e^0,99 ≈ 2,69. Opsi A adalah 2^0,99 (bila basis 2); karena OpenAI tidak menyebut basis, halaman wajib menulis asumsinya.
2. DeepSeek-V4-Pro punya 1,6T parameter dengan 49B aktif. Berapa porsi parameter aktif per token?
   - A. 0,31% · B. 3,06% · C. 30,6% · D. 49%
   - Jawaban: **1** (B). 49/1.600 = 0,0306. Inilah arti "MoE sangat jarang": model padat seukuran total butuh ±32,7× FLOPs per token.
3. Di Arena, GPT-6.3 Astra bernilai 1552,14 dan GPT-6 Luna 1440,56. Berapa peluang Astra dipilih dalam satu pertandingan langsung?
   - A. 0,50 · B. 0,66 · C. 0,78 · D. 0,95
   - Jawaban: **1** (B). P = 1/(1 + 10^(−111,58/400)) = 0,655. Luna yang 80× lebih murah per token tetap menang ±35% pertandingan preferensi.
4. Gemini Carbon dihargai US$4 input dan US$20 output per 1 juta token. Berapa harga campuran 3:1?
   - A. US$6 · B. US$8 · C. US$12 · D. US$24
   - Jawaban: **1** (B). (3·4 + 20)/4 = 8. Ingat: harga campuran bukan biaya per tugas.
5. Dengan aturan praktis C ≈ 6·N_aktif·D, berapa perkiraan compute pretraining DeepSeek-V4-Flash (13B aktif, 32T token)?
   - A. 2,5·10²¹ · B. 2,5·10²⁴ · C. 4,2·10²³ · D. 1,3·10²⁶
   - Jawaban: **1** (B). 6 × 13·10⁹ × 32·10¹² = 2,5·10²⁴ FLOPs. Ini perkiraan pembaca, bukan angka yang dinyatakan DeepSeek.
6. Untuk GPT-6.3 Astra, informasi mana yang **tidak** dipublikasikan OpenAI?
   - A. Panjang konteks · B. Harga per token · C. Jumlah parameter · D. Knowledge cutoff
   - Jawaban: **2** (C). Halaman model menyebut konteks, harga, dan cutoff; system card §1.1 hanya membahas data dan RL.
7. Kalimat "sebagian besar model Claude rilisan 2026 dilatih dengan compute di bawah 10²⁶ FLOPs" sebaiknya diberi label apa?
   - A. Diukur pihak ketiga · B. Dinyatakan resmi · C. Spekulasi · D. Tidak bisa diberi label
   - Jawaban: **1** (B). Ditulis Anthropic di tulisan risetnya (4 Des 2026). Resmi berarti "dinyatakan vendor"; klaim itu tetap tidak bisa diverifikasi pihak luar.
8. Menurut Anthropic, loss GPT-4o/o1 ≈ 0,904 dan o3 0,902, tetapi AECI naik dari 127 ke 149. Penjelasan terbaiknya?
   - A. Loss diukur keliru · B. Kenaikan datang dari post-training RL yang tidak tercermin di pretraining loss · C. o3 punya parameter jauh lebih banyak · D. AECI hanya mengukur kecepatan
   - Jawaban: **1** (B). Loss hanya mengukur base model; Anthropic dan OpenAI sama-sama menyatakan RL dan chain-of-thought menaikkan kemampuan tanpa menurunkan loss.
9. Apa hubungan Claude Fable 5.2 dan Claude Mythos 5.2 menurut system card?
   - A. Mythos adalah model lebih besar · B. Mythos adalah versi lama · C. Dua konfigurasi dari satu model, berbeda safeguard · D. Fable adalah distilasi Mythos
   - Jawaban: **2** (C). "two configurations of a new large language model"; Mythos berpengaman lebih longgar untuk organisasi terverifikasi.
10. Model bobot terbuka dengan ECI tertinggi, Kimi K3.1 Pro (161,08; 23 Okt 2026), mencapai tingkat yang pertama kali dicapai model tertutup GPT-5.5 Pro (23 Apr 2026). Berapa selisihnya?
    - A. ±6 hari · B. ±6 bulan · C. ±2 tahun · D. Tidak ada selisih
    - Jawaban: **1** (B). 183 hari ≈ 6,0 bulan. Sejak 2025 selisihnya 1,1–7,5 bulan: "tertinggal beberapa tahun" tidak didukung data.
11. Data papan mana yang boleh dibundel sebagai aset offline kursus?
    - A. Tabel Artificial Analysis · B. Papan ARC Prize · C. CSV ECI Epoch AI · D. Tangkapan layar papan mana saja
    - Jawaban: **2** (C). Epoch (dan dataset Arena) berlisensi CC BY 4.0; ToS Artificial Analysis dan ARC Prize hanya untuk pemakaian pribadi tanpa reproduksi.
12. Median jeda antar-tanggal rilis model tiga vendor besar adalah 16 hari pada 2025 dan 6 hari pada Jul–Des 2026. Berapa kali lebih rapat laju rilisnya, dan apa implikasinya?
    - A. 1,6× — nama model awet setahun · B. 2,7× — tabel "model terbaru" basi dalam hitungan minggu · C. 10× — rilis harian · D. Tidak berubah
    - Jawaban: **1** (B). 16/6 ≈ 2,7. Karena itu modul mengajarkan cara membaca changelog, bukan daftar nama.

## 11. Latihan & rancangan kode pendamping

### Latihan

1. **Kartu bersumber sendiri (60 menit).** Pilih satu model dari tabel §5.1 (atau model baru yang terbit sesudah 24 Des 2026). Isi tujuh kolom kartu §3.2 dari dokumen primernya, beri label pada tiap butir, tambahkan barisnya ke salinan sidecar, lalu jalankan `validasi_frontier.py` sampai exit 0. Kriteria lulus: tidak ada butir tanpa URL dan tanggal; minimal satu butir "tidak dipublikasikan" untuk model tertutup.
2. **Hitung ulang selisih terbuka–tertutup (30 menit).** Unduh ulang `https://epoch.ai/data/eci_scores.csv`, jalankan skrip §4.2, bandingkan dengan 6,0 bulan (snapshot 24 Des 2026). Tulis satu paragraf: apakah selisih menyempit atau melebar, dan apa yang berubah di daftar model.
3. **Audit kalimat berita (30 menit).** Ambil lima kalimat dari satu artikel berita tentang model frontier. Beri label tiga kategori, cari sumber primernya, dan tulis ulang tiap kalimat dengan template §2.1.

### Rancangan berkas `code/` (milik M44)

| Berkas | Tujuan | Antarmuka | Tingkat verifikasi | Keluaran yang diharapkan |
|---|---|---|---|---|
| `code/validasi_frontier.py` | memeriksa setiap baris data frontier punya URL, tanggal, label/status sah; setiap dataset punya `_sumber` dan `_tanggal`; baris spekulasi wajib menulis asal-usul | `validasi(data: dict) -> list[str]`; CLI `python validasi_frontier.py <json>`; exit 0/1 | `[dijalankan]` (acuan di `.work/scratch/riset-M44/validasi_frontier.py`) | tiga baris ringkasan + "OK: setiap baris punya URL, tanggal, dan label/status yang sah" (§4.1) |
| `code/contoh_api_tiga_vendor.py` | bentuk pemanggilan dasar Responses API (OpenAI), Messages API (Anthropic), `generate_content` (Google) dengan kontrol effort/thinking | `panggil_openai()`, `panggil_anthropic()`, `panggil_gemini()`; tanpa `if __name__` yang memanggil API secara otomatis | `[tidak dijalankan: butuh kunci API berbayar]`; signature `[introspeksi]` pada openai 3.76.1, anthropic 2.25.0, google-genai 3.12.0 | tidak ada; komentar menyebut ID model, nilai effort yang sah, dan parameter yang ditolak (temperature/top_p) |

`meta.project` modul ini kosong: tidak ada berkas `project/` milik M44.

## 12. Video YouTube terverifikasi

Semua lolos `node tools/yt-verify.mjs` (24 Des 2026: oEmbed 200, playability OK, embeddable). Transkrip tidak tersedia (YouTube meminta PO token); kecocokan dinilai dari judul, deskripsi, dan chapter. Catatan: keempat video terbit awal 2025, jadi dipakai untuk **mekanisme** (pretraining → RL, tier, efisiensi DeepSeek), bukan untuk lineup Desember 2026.

| ID | Judul persis | Kanal | Durasi | Tanggal | Bahasa | Bagian | Alasan cocok | Bukti |
|---|---|---|---|---|---|---|---|---|
| 7xTGNNLPyMI | Deep Dive into LLMs like ChatGPT | Andrej Karpathy | 3:31:23 | 2025-02-05 | Inggris | `s-enam-alasan`, `s-studi-deepseek` | alur pretraining → post-training → RL dan contoh DeepSeek-R1, persis alasan 1–2 | chapter "00:59:23 pretraining to post-training", "02:14:42 reinforcement learning", "02:27:47 DeepSeek-R1", "03:15:15 keeping track of LLMs" |
| EWvNQjAaOHw | How I use LLMs | Andrej Karpathy | 2:11:12 | 2025-02-27 | Inggris | `s-studi-gpt` (tier), `s-enam-alasan` (alasan 5) | menjelaskan memilih model menurut tier harga dan kapan memakai thinking model | chapter "00:18:03 Be aware of the model you're using, pricing tiers", "00:22:54 Thinking models and when to use them" |
| 0VLAoVGf_74 | How DeepSeek Rewrote the Transformer [MLA] | Welch Labs | 18:09 | 2025-03-05 | Inggris | `s-studi-deepseek` | efisiensi sebagai strategi DeepSeek (MLA dari V2/V3 sebagai pendahulu CSA/HCA) | judul dan deskripsi |
| _1f-o0nqpEI | DeepSeek, China, OpenAI, NVIDIA, xAI, TSMC, Stargate, and AI Megaclusters \| Lex Fridman Podcast #459 | Lex Fridman | 5:06:18 | 2025-02-02 | Inggris | `s-studi-deepseek`, `s-resmi-vs-spekulasi` | diskusi panjang tentang biaya training DeepSeek dan cara membaca klaim biaya; cocok sebagai bahan latihan memberi label | chapter "25:07 - Low cost of training" dan "2:09:36 - Why DeepSeek is so cheap" (dicek verifikator 24 Des 2026); video panjang, putar sebagian saja |

Kandidat yang lolos verifikasi tetapi tidak dipilih: `zjkBMFhNj_g` "[1hr Talk] Intro to Large Language Models" (Andrej Karpathy, 2023-11-22) — terlalu tua untuk modul ini.

## 13. Referensi

**Dokumen vendor tertutup** (semua [dicek] 24 Des 2026 kecuali disebut lain)
- OpenAI, Models: https://developers.openai.com/api/docs/models.md [dicek]
- OpenAI, API changelog: https://developers.openai.com/api/docs/changelog.md [dicek]
- OpenAI, Pricing: https://developers.openai.com/api/docs/pricing.md [dicek]
- OpenAI, GPT-6.3 Astra System Card (11 Des 2026): https://deploymentsafety.openai.com/gpt-6-3-astra [dicek]
- J. Pachocki (OpenAI), "Perplexity and Intelligence" (22 Nov 2026): https://openai.com/index/perplexity-and-intelligence/ [dicek]
- Anthropic, Models overview: https://platform.claude.com/docs/en/models/overview [dicek]
- Anthropic, Release notes: https://platform.claude.com/docs/en/release-notes/overview [dicek]
- Anthropic, "Measuring model capabilities for pacing the frontier" (4 Des 2026; penulis belum terverifikasi, lihat §15): https://www.anthropic.com/research/measuring-capabilities-pacing-frontier [dicek]
- Anthropic, Claude Opus 5.6 and Sonnet 5.6 System Card (Des 2026, PDF 276 hlm.): https://www.anthropic.com/document/claude-opus-5-6-sonnet-5-6-system-card [dicek]
- Anthropic, Claude Fable 5.2 and Mythos 5.2 System Card (Nov 2026, PDF 264 hlm.): https://www.anthropic.com/claude-fable-5-2-mythos-5-2-system-card [dicek]
- Anthropic, indeks system card: https://www.anthropic.com/system-cards [dicek]
- Anthropic, "Detecting and preventing distillation attacks" (23 Feb 2026): https://www.anthropic.com/news/detecting-and-preventing-distillation-attacks [dicek]
- Anthropic, Transparency Hub: https://www.anthropic.com/transparency [dicek]
- Anthropic, distillation defenses (12 Okt 2026): https://www.anthropic.com/news/distillation-defenses (lewat R38; tidak dibuka R44)
- Google, Gemini API models / changelog / pricing: https://ai.google.dev/gemini-api/docs/models.md.txt [dicek]; https://ai.google.dev/gemini-api/docs/changelog.md.txt [dicek]; https://ai.google.dev/gemini-api/docs/pricing.md.txt [dicek]
- Google DeepMind, kartu model: indeks https://deepmind.google/models/model-cards/ [dicek]; Gemini 4 Argon https://deepmind.google/models/model-cards/gemini-4-argon/ [dicek]; Gemini 4 Carbon https://deepmind.google/models/model-cards/gemini-4-carbon/ [dicek]; Gemini Helium https://deepmind.google/models/model-cards/gemini-helium/ [dicek]
- xAI ("SpaceXSI Docs"), Grok models & pricing: https://docs.grok.com/developers/models [dicek] (hanya keberadaan Grok 4.7 dan harga $2/$6)

**Laporan teknis dan kartu model terbuka**
- DeepSeek-AI dkk. (2026), "DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence", arXiv 2606.19348 (v1 26 Apr 2026): https://arxiv.org/abs/2606.19348 [dicek]; HTML https://arxiv.org/html/2606.19348 [dicek]
- DeepSeek-AI (2025), "DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning", arXiv 2501.12948: https://arxiv.org/abs/2501.12948 [dicek]
- DeepSeek-AI (2024), "DeepSeek-V3 Technical Report", arXiv 2412.19437: https://arxiv.org/html/2412.19437 [dicek] (bagian biaya training)
- DeepSeek API pricing: https://api-docs.deepseek.com/quick_start/pricing [dicek]
- Moonshot AI (2026), "Kimi K3: Open Frontier Intelligence", arXiv 2607.24653 (v1 27 Jul 2026): https://arxiv.org/abs/2607.24653 [dicek]
- Z.ai (2026), "GLM-5: from Vibe Coding to Agentic Engineering", arXiv 2602.15763 (v1 17 Feb 2026): https://arxiv.org/abs/2602.15763 [dicek]; dokumentasi GLM-5.4: https://docs.z.ai/guides/llm/glm-5.4 [dicek]
- OpenAI (2025), "gpt-oss-120b & gpt-oss-20b Model Card", arXiv 2508.10925: https://arxiv.org/abs/2508.10925 [dicek]
- Google (2026), "Gemma 4 Technical Report", arXiv 2607.02770 (v1 2 Jul 2026): https://arxiv.org/abs/2607.02770 [dicek]
- MiniMax (2026), "MiniMax Sparse Attention", arXiv 2606.13392 (v1 11 Jun 2026): https://arxiv.org/abs/2606.13392 [dicek]
- Kartu model Hugging Face: Qwen4-35B-A3B https://huggingface.co/Qwen/Qwen4-35B-A3B [dicek]; DeepSeek-V4-Pro-0813 https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro-0813 [dicek]; Kimi K3 https://huggingface.co/moonshotai/Kimi-K3 [dicek]; Mistral Large 4 https://huggingface.co/mistralai/Mistral-Large-4-1T-A52B [dicek]

**Evaluator pihak ketiga dan data**
- Epoch AI, ECI scores CSV (CC BY 4.0): https://epoch.ai/data/eci_scores.csv [dicek]
- Arena, leaderboard dataset (CC BY 4.0): https://huggingface.co/datasets/lmarena-ai/leaderboard-dataset [dicek, lewat datasets-server]
- METR, "Interpreting a recent acceleration in pretraining loss" (24 Nov 2026): https://metr.org/blog/2026-11-24-interpreting-a-recent-acceleration-in-pretraining-loss/ [dicek]
- METR, "Q4 2026 capability update" (20 Nov 2026): https://metr.org/blog/2026-11-20-q4-2026-capability-update [dicek]
- METR, evaluasi pra-rilis Claude Mythos 5.2 (9 Nov 2026): https://metr.org/blog/2026-11-09-claude-mythos-5-2/ [dicek]
- ARC Prize leaderboard: https://arcprize.org/leaderboard [dicek] (133 model; angka per effort dari FACTS-RISET R25); Legal Terms https://arcprize.org/terms (dicek R40)
- Artificial Analysis leaderboard dan terms of use: https://artificialanalysis.ai/leaderboards/models ; https://artificialanalysis.ai/terms-of-use (dicek R40)
- Vectara hallucination leaderboard: https://github.com/vectara/hallucination-leaderboard (dicek R30)

**Cara membaca lima dokumen terpenting**
- *OpenAI, "Perplexity and Intelligence".* Baca paragraf angka (0,99 / 0,91 / < 0,8 / 0,76) lalu daftar "Perplexity as a shared metric has challenges" dan catatan kaki 3 dan 5. Tiga hal yang harus dibawa pulang: dataset internal codebase, CoT tidak menurunkan perplexity, atribusi percepatan. Abaikan usulan kebijakan bila hanya mencari fakta teknis (itu ranah M43).
- *Anthropic, "pacing the frontier".* Baca daftar tiga kelemahan loss, bagian "Disadvantage 1" (angka AECI vs loss), paragraf 10²⁶ FLOPs, dan Figure 4 (tier dan post-training). Ingat: semua angka AECI adalah versi internal Anthropic dengan setelan internal.
- *System card GPT-6.3 Astra.* Mulai dari §1 (ringkasan lima butir) dan §1.1–§1.2 (data, RL, pemakaian internal). Lompat ke daftar isi Preparedness untuk melihat kategori yang dinilai; jangan mencari arsitektur, tidak ada.
- *Laporan DeepSeek-V4.* Abstrak memuat hampir semua angka kunci (1,6T/49B, 284B/13B, 32T token, 27%/10%). Bagian arsitektur dibedah di M17/M18; bagian post-training (§5.1) untuk alasan 2.
- *Kartu Gemini 4 Argon + Carbon + Helium.* Baca berpasangan: Argon untuk "Architecture", "Training Dataset", "Hardware"; Carbon dan Helium hanya merujuk ke kartu induknya. Pola "based on" / "adapted from" adalah informasi silsilah tier yang jarang diberikan vendor lain.

## 14. Glosarium modul

- **Model frontier**: model yang pada tanggal tertentu berada di dekat puncak indeks kemampuan gabungan (mis. di dalam CI model teratas ECI), atau flagship terbaru dari lab yang biasa menempati puncak itu; definisi selalu bertanggal.
- **Laporan teknis**: dokumen panjang dari lab (sering di arXiv) yang merinci arsitektur, ukuran, data, training, dan evaluasi sebuah model; umum untuk model terbuka (DeepSeek-V4, Kimi K3), jarang untuk model tertutup.
- **Keterbukaan vendor**: sejauh mana lab mempublikasikan informasi modelnya per aspek (arsitektur, jumlah parameter, data, compute, post-training, evaluasi, keselamatan), dinilai dengan status rinci / singkat / tidak dipublikasikan dan URL per sel.
- **Laju frontier**: kecepatan garis depan bergeser, diukur sebagai jeda antar-rilis model teratas, kenaikan skor indeks per waktu, atau waktu penggandaan time horizon (METR Q4 2026: 3,61 bulan).
- **Frontier open-weight**: model bobot terbuka dengan skor tertinggi pada tanggal tertentu (per 24 Des 2026: Kimi K3.1 Pro di ECI, Kimi K3 di Arena).
- **Distilasi antar-lab**: memakai keluaran model lab lain sebagai data training model sendiri, biasanya tanpa izin dan melanggar syarat layanan; dibedakan dari distilasi model sendiri yang sah (mekanisme di M38).
- **Klaim vendor**: pernyataan vendor tentang modelnya sendiri, termasuk skor yang diukur dengan setelan internal; diberi label "dinyatakan resmi" dan tidak otomatis benar.
- **Pengukuran pihak ketiga**: skor dari pihak di luar vendor dengan protokol dan snapshot bertanggal (Epoch, Arena, METR, ARC Prize, Artificial Analysis, Vectara); dicatat bersama harness, effort, CI, dan lisensi datanya.

Istilah tambahan (tidak dimiliki modul lain menurut OWNERSHIP.md):
- **Tiga label klaim**: dinyatakan resmi, diukur pihak ketiga, spekulasi; label menyatakan sumber, bukan kebenaran.
- **AECI**: versi internal Anthropic dari Epoch Capabilities Index, dipakai di tulisan "pacing the frontier" dan system card; nilainya tidak bisa dibandingkan antar-fit.
- **ECI (Epoch Capabilities Index)**: indeks gabungan Epoch AI yang menyambung banyak benchmark dengan model kesulitan; jangkar Claude 3.5 Sonnet = 130 dan GPT-5 = 150 (statistiknya dibahas M40).
- **Pacing the frontier**: usulan industri 2026 untuk mengatur laju pengembangan model terdepan dengan metrik bersama (loss, ECI, kemampuan menghindari monitor).
- **Selisih waktu terbuka–tertutup**: jarak waktu antara saat model bobot terbuka mencapai suatu skor dan saat model tertutup pertama mencapai skor yang sama.
- **Konfigurasi safeguard**: varian satu model yang hanya berbeda pada pengaman, misalnya Claude Fable 5.2 (umum) dan Claude Mythos 5.2 (organisasi terverifikasi).

## 15. Catatan ketidakpastian & koreksi

**Belum terverifikasi atau hanya dari sumber sekunder.**
- GPT-Ada (21 Des 2026): tercantum di ECI Epoch (177,25 [172,55; 182,73], "Limited access") dan di liputan media (program Voyager); URL `openai.com/index/ada/` yang dicoba mengarah ke kisah pelanggan perusahaan bernama Ada, bukan model. Halaman primer OpenAI belum ditemukan. Jangan menulis GPT-Ada sebagai model yang tersedia umum.
- Memo OpenAI kepada komite DPR AS tentang distilasi oleh DeepSeek (12 Feb 2026) hanya dari pemberitaan (Bloomberg dan media lain); memo tidak dibuka.
- Angka Artificial Analysis diambil dari R40, tidak dibuka ulang oleh R44 (situs ber-JavaScript, ToS non-komersial). Angka ARC Prize per model dibuka ulang R44 (tabel papan, 24 Des 2026); angka per effort (US$ per tugas) tetap dari FACTS-RISET R25.
- Pernyataan post-training DeepSeek-V4 §5.1 (OPD menggantikan RL campuran) dan jumlah token Pro 33T / Flash 32T dibaca riset sebelumnya (R16, R25), tidak dibaca ulang dari PDF oleh R44.
- Status "keselamatan: tidak" untuk DeepSeek-V4, Kimi K3, GLM-5 berasal dari pencarian kata kunci (`safety`, `red team`, `jailbreak`, `harmful`) di versi HTML arXiv; bagian keselamatan di PDF lengkap atau dokumen terpisah tidak diperiksa.
- Lantai loss dan basis logaritma kurva OpenAI tidak dinyatakan; tabel §2.3 memakai asumsi nat.
- (Ditutup verifikator) Tanggal laporan DeepSeek-V3: arXiv 2412.19437 "Submitted on 27 Dec 2024" (v1); sidecar kini `2024-12-27`.
- Penulis tulisan Anthropic "Measuring model capabilities for pacing the frontier": halaman yang dibuka verifikator hanya menampilkan "Published Dec 4, 2026" dan teks orang pertama tanpa nama. Nama "J. Kaplan" di versi awal catatan tidak terkonfirmasi, jadi dihapus dari §13; kutip sebagai tulisan Anthropic.
- Output maksimum Gemini Helium: kartu model menulis "up to 128K default synchronous output tokens / up to 1M via background long decode", sedangkan halaman model Gemini API menulis "Max output 64K / 1M tokens" (keduanya dibuka 24 Des 2026). Bila angka ini ditampilkan, sebutkan keduanya dengan sumbernya.
- Kotak Asia Tenggara (§2.12, sidecar `asia_tenggara`) berasal dari R01 dan tidak diverifikasi ulang oleh R44 maupun verifikator.

**Sumber yang bertentangan.**
- arXiv 2606.19348 (DeepSeek-V4): riwayat submission menulis "[v1] Sun, 26 Apr 2026 14:49:33 UTC", padahal awalan ID 2606 biasanya berarti Juni 2026. R44 mengutip tanggal yang tertulis di halaman (26 Apr 2026) dan mencatat anomali ini (menjawab sebagian FACTS §5).
- GLM-5.4: CSV ECI Epoch menggolongkannya "Closed weights / API access", sedangkan repo `zai-org/GLM-5.4` di Hugging Face (dibuat 2026-12-01, lisensi other) memuat bobot (R20). Matriks R44 memakai GLM-5 (laporan terbuka) agar tidak bergantung pada status ini.
- Kimi K3.1 Pro: tanggal 2026-10-23 (ECI Epoch) vs 2026-11-02 (pramuka S1). Sidecar memakai tanggal Epoch hanya di dataset ECI dan tidak memasukkan K3.1 Pro ke linimasa.
- Selisih ECI terbuka–tertutup bergantung pada daftar model yang dievaluasi Epoch dan pada penggolongan aksesnya; angka 6,0 bulan adalah hasil snapshot 24 Des 2026.

**Koreksi terhadap spesifikasi, FACTS, dan catatan pramuka.**
- Spesifikasi `lab-tier-keluarga` meminta "skor pada beberapa papan publik": hanya Epoch ECI dan Arena (CC BY 4.0) yang boleh dibundel; angka Artificial Analysis dan ARC Prize cukup di prosa/kotak teks (ToS melarang reproduksi; dicek R40). Lab dirancang demikian.
- Pramuka S1 §4.3 menulis "yang resmi hanya bahwa OpenAI memperlakukan unauthorized distillation sebagai ancaman": usang. Anthropic mempublikasikan tuduhan eksplisit yang menyebut DeepSeek, Moonshot, MiniMax (23 Feb 2026), dan system card Opus 5.6 memuat kebijakan anti-distilasi.
- Pramuka S1 §4.1 memberi label sumber sekunder (R) untuk "Perplexity and intelligence": kini dibaca langsung; angkanya cocok (0,99; 0,91; < 0,8) dan ada tambahan penting (0,76, dataset internal codebase, CoT tidak menurunkan perplexity).
- Untuk pasangan Fable/Mythos, pramuka mengutip Transparency Hub ("same model, different levels of safeguards", versi 5.1); untuk versi 5.2 sumbernya system card: "two configurations of a new large language model".
- Spesifikasi menyebut "Claude (Opus, Fable)": per 24 Des 2026 Anthropic sendiri merekomendasikan Opus 5.6 sebagai titik awal dan Fable 5.2 untuk tugas terberat; halaman modul sebaiknya memakai urutan ini, bukan menganggap Fable selalu pilihan pertama.

**Koreksi dari build dan review M44 (26 Des 2026).**
- Sidecar K049 kolom sumber memuat "(J. Kaplan)", padahal nama penulis tidak terverifikasi dan sudah dihapus verifikator dari §13. Dihapus di aset `frontier-data`; sidecar tidak diubah.
- Sidecar K095 dan K096 menulis selisih terbuka–tertutup "1–7,5 bulan sejak 2024 / 2024–2026". Dataset `frontier_terbuka_tertutup.selisih` di sidecar yang sama mencatat Mixtral 8x22B 13,1, Llama 3-70B 13,2, dan Qwen2-72B 14,8 bulan (Apr–Jun 2024). Di aset diganti "sejak 2025: 1,1–7,5 bulan (median 5,7; 13 titik); Apr–Jun 2024 masih 13–15 bulan", diverifikasi ulang dengan `code/selisih_eci.py` pada eci.csv snapshot 24 Des 2026. Sidecar `research/data/R44-frontier-2026.json` belum ditambal.
- §2.5 "tier termurah tetap dipilih ±35–38%": angka eksaknya 34,5% (Luna vs Astra, P = 0,6553) dan 38,5% (Haiku 5.5 vs Fable 5.2, P = 0,6154).
- §3.2 memberi contoh pembeda DeepSeek "highly efficient in long-context scenarios" tanpa baris sidecar; kartu G3 memakai judul laporan V4 yang terverifikasi ("Towards Highly Efficient Million-Token Context Intelligence"). Angka baru yang dibaca builder: Qwen4-Max ECI 159,55, golongan 'Closed weights'. Turunan baru: laju time horizon per tahun 5,4×–54,5× (dari CI 2,08–4,94 bulan), dan rilis terlewat sesudah 1 Okt 2026 = 14 (11 tanpa lab terbuka), 1 Jul 2026 = 28, 1 Jan 2026 = 47.
- Ukuran aset terkemas 106,9 kB (riset menyebut ±138 KB, yaitu ukuran sidecar).
- Review (60 fakta, 2 salah): §2.3 "1 − e^{−0,23} = 20,6%" adalah pembulatan ganda; yang benar 20,5% (0,205466); rentang time horizon "±54×" menjadi ±54,5× (2^(12/2,08) = 54,55). Miskonsepsi parameter kini paragraf berlabel; label gambar G2 dan G5 dipendekkan agar tidak bertumpuk. Orchestrator mengoreksi §2.3 di tempat, memberi label miskonsepsi "ada satu rahasia" di pembuka bagian enam alasan (wajib menurut spesifikasi), dan menyamakan penjelasan kuis ke 34,5%.

### Log verifikasi (24 December 2026)

Verifikator independen membuka ulang sumber primer pada 24 Des 2026. Skrip dan unduhan ada di `.work/scratch/verifikasi-M44/` (`cek.py`, `cek2.py`, `eci.csv`, `arena_*.json`, PDF system card, JSON figure METR).

| # | Klaim | Vonis | Sumber | Perubahan |
|---|---|---|---|---|
| 1 | ID dan urutan tier OpenAI (`gpt-6.3-astra`, `gpt-6.2-sol`, `gpt-6.1-terra`, `gpt-6-luna`); kutipan "Choose GPT-6.2 Sol to balance intelligence and cost" | benar | developers.openai.com/api/docs/models.md | — |
| 2 | Harga OpenAI $8/$40, $2/$10, $1/$5, $0,10/$0,50 (Standard, short context) | benar | developers.openai.com/api/docs/pricing.md | — |
| 3 | GPT-6.3 Astra: konteks 1.050.000, output maks 128.000, effort low…max | benar | developers.openai.com/api/docs/models/gpt-6.3-astra.md | — |
| 4 | ID, harga, thinking, konteks, output Anthropic (Fable $8/$40, Opus $4/$20, Sonnet $2/$10, Haiku mulai $0,10/$0,50; Adaptive always on; 1M/128K); "start with Claude Opus 5.6 for most workloads" | benar | platform.claude.com/docs/en/models/overview | — |
| 5 | ID dan harga Gemini: Carbon $4/$20, Neon $3/$15, Helium $1,50/$7,50 | benar | ai.google.dev/gemini-api/docs/pricing.md.txt; models.md.txt | — |
| 6 | DeepSeek API: `deepseek-v4-pro` = V4-Pro-0813, `deepseek-flash` = V4.1-Flash-1214; off-peak cache miss $0,66/$1,98 dan $0,15/$0,60 | benar | api-docs.deepseek.com/quick_start/pricing | — |
| 7 | Tulisan pacing Anthropic (terbit 4 Des 2026): loss 0,904/0,902/0,876; AECI 127/142,5/149/137; Sonnet 3.5/3.6/3.7 = 130/133/140; mayoritas model Claude 2026 < 1e26 FLOPs; "They differ primarily in the capability of the pretrained model" | benar | anthropic.com/research/measuring-capabilities-pacing-frontier | — |
| 8 | Penulis tulisan pacing = "J. Kaplan" | tidak terverifikasi | halaman yang sama tidak menampilkan nama penulis | nama dihapus dari §13; dicatat di §15 |
| 9 | "Perplexity and Intelligence" (J. Pachocki, 22 Nov 2026): ~0,99 / ~0,91 / < 0,8 / ~0,76 / ~0,68–0,7; dataset internal codebase; CoT tidak menurunkan perplexity; "only in a smaller part to automation" | benar | openai.com/index/perplexity-and-intelligence | — |
| 10 | METR 24 Nov 2026: 13 model; "roughly 4 to 10 times"; tanpa konsensus | benar | metr.org/blog/2026-11-24-interpreting-a-recent-acceleration-in-pretraining-loss | — |
| 11 | METR Q4 2026: doubling 3,61 bulan (CI 95% 2,08–4,94); GPT-6 Astra p50 2.416 menit (CI 792–158.701); Opus 5.5 2.337 menit | benar | metr.org/blog/2026-11-20-q4-2026-capability-update + JSON figure (2416,33; 791,5–158.701; 2337,38) | — |
| 12 | ECI 13 model tier, GPT-Ada 177,25, beserta CI dan tanggal | benar | epoch.ai/data/eci_scores.csv (292 baris) | — |
| 13 | Selisih terbuka–tertutup sejak 2025: 13 titik, 1,1–7,5 bulan, median 5,7; Kimi K3.1 Pro ↔ GPT-5.5 Pro 6,0 bulan; 13,62 poin | benar (dihitung ulang dengan Python) | CSV yang sama | — |
| 14 | Isi sidecar `frontier_terbuka_tertutup` "24 + 19 titik" | salah sebagian | CSV + sidecar | sidecar memuat 25 + 24 titik (sejak 2023); 24 + 19 hanya setelah disaring ≥ 2024-01-01. §3.3 dan G5 diperjelas |
| 15 | Arena (terbit 2026-12-23): rating, ±CI, dan urutan 10 model tier; Kimi K3 (Max) bobot terbuka tertinggi; GPT-5.6 Sol (xHigh) 1485,26 | benar | datasets-server, `lmarena-ai/leaderboard-dataset`, `text_style_control` | — |
| 16 | Peluang menang 0,6553 / 0,6154 / 0,5036 | benar (Python) | rumus §2.5 | — |
| 17 | Tabel ARC Prize enam model (ARC-AGI-1/2/3 Standard/Provider Adapter/biaya) | benar | arcprize.org/leaderboard | — |
| 18 | ARC-AGI-2 per effort (Luna none 0,0%, Astra low 86,3%, US$ per tugas) | tidak dibuka ulang | FACTS-RISET R25 | — |
| 19 | Delapan arXiv ID, judul, dan tanggal v1 (DeepSeek-V4 26 Apr 2026; Kimi K3 27 Jul 2026; GLM-5 17 Feb 2026; gpt-oss 8 Agu 2025; R1 22 Jan 2025; V3 27 Des 2024; Gemma 4 2 Jul 2026; MSA 11 Jun 2026) | benar | arxiv.org/abs/… | tanggal V3 diisi `2024-12-27` di §4.1, §15, dan sidecar |
| 20 | Abstrak DeepSeek-V4: 1,6T/49B, 284B/13B, > 32T token, 27% FLOPs dan 10% KV cache vs V3.2, V4-Pro-Max | benar | arxiv.org/abs/2606.19348 | — |
| 21 | Abstrak Kimi K3: 2,8T/104B, 16 dari 896 expert, RL, "still trails … Claude Fable 5 and GPT-5.6 Sol" | benar | arxiv.org/abs/2607.24653 | — |
| 22 | MSA: "28.4x at 1M context" pada model 109B | benar | arxiv.org/abs/2606.13392 | — |
| 23 | Kartu Gemini: Argon "large scale sparse mixture-of-experts (MoE)", RL, TPU/JAX/ML Pathways; Carbon "more thinking tokens"; Helium "adapted from Gemini 4 Hydrogen", output 128K/1M | benar; output Helium berbeda dengan halaman API (64K / 1M) | deepmind.google/models/model-cards/…; ai.google.dev models | catatan ditambahkan di §15 |
| 24 | System card GPT-6.3 Astra: RL, data training internal, ekstraksi reasoning 1,25%, error 3,4% → 2,1% | benar | deploymentsafety.openai.com/gpt-6-3-astra | — |
| 25 | Distilasi (Anthropic, 23 Feb 2026): > 16 juta percakapan, ±24.000 akun; > 150 ribu / 3,4 juta / 13 juta; "widely used and legitimate training method" | benar | anthropic.com/news/detecting-and-preventing-distillation-attacks | — |
| 26 | System card Opus 5.6 & Sonnet 5.6: 276 halaman; kutipan anti-distilasi; pembatasan kemampuan riset AI; "synthetic data generated by other models"; cutoff Okt 2026 | benar | PDF dari anthropic.com/document/claude-opus-5-6-sonnet-5-6-system-card (hlm. 11, 13) | — |
| 27 | System card Fable 5.2 & Mythos 5.2: 264 halaman; "two configurations of a new large language model" | benar | PDF dari anthropic.com/claude-fable-5-2-mythos-5-2-system-card (hlm. 2) | — |
| 28 | Lima ID video: judul, kanal, durasi, tanggal | benar (oEmbed 200, playability OK, embeddable) | `tools/yt-verify.mjs` | bukti chapter video Lex Fridman ditambahkan di §12 |
| 29 | Versi SDK openai 3.76.1, anthropic 2.25.0, google-genai 3.12.0 | benar | pypi.org/pypi/<paket>/json | — |
| 30 | Hitungan PPL, bit per token, 6ND, rasio aktif, token AA, rasio ARC, 2^(12/3,61) | benar (Python) | §2, §5 | — |
| 31 | Hitungan sidecar: 112 klaim (71/21/20), 45 kuis (24/14/7), matriks 8 × 7, total enam alasan, 71 rilis | benar (Python) | sidecar | — |
| — | Cakupan: studi kasus per keluarga (Deliverable 2) dan Asia Tenggara (Deliverable 8) hanya tersirat | celah cakupan | spesifikasi M44 | §2.12 ditambahkan (peta bahan, tanpa fakta baru) |

### Fakta lintas modul
- Anthropic menyatakan Claude Haiku 5.5, Sonnet 5.5, Opus 5.5, dan Fable 5.2 di-post-training hampir bersamaan dengan resep yang sama dan "differ primarily in the capability of the pretrained model" — anthropic.com/research/measuring-capabilities-pacing-frontier, 2026-12-04
- Anthropic (mengutip loss OpenAI): GPT-4o/o1 loss ≈ 0,904, o3 0,902, GPT-4.5 ≈ 0,876; AECI 127 / 142,5 / 149 / 137; Claude 3.5/3.6/3.7 Sonnet loss hampir identik dengan AECI 130/133/140 — anthropic.com/research/measuring-capabilities-pacing-frontier, 2026-12-04
- OpenAI: dataset held-out kurva perplexity bersumber dari codebase internal; model log-perplexity ±0,76 mulai menghasilkan hasil matematika "groundbreaking"; jendela berikutnya ±0,68–0,7; chain-of-thought tidak menurunkan perplexity; percepatan 2026 "mostly" riset dan compute, "only in a smaller part to automation" — openai.com/index/perplexity-and-intelligence, 2026-11-22
- Claude Fable 5.2 dan Claude Mythos 5.2 adalah "two configurations of a new large language model"; Mythos berpengaman lebih longgar, akses lewat program verifikasi — system card Fable 5.2 & Mythos 5.2, 2026-11-09
- System card Opus 5.6 & Sonnet 5.6 (276 halaman): training disesuaikan untuk membatasi kemampuan riset LLM dan optimasi kernel accelerator; permintaan yang diblokir jatuh ke Opus 5.5 / Sonnet 5; knowledge cutoff Oktober 2026 — anthropic.com/document/claude-opus-5-6-sonnet-5-6-system-card, 2026-12-21
- Kartu Gemini 4 Carbon: "using more thinking tokens than Gemini 4 Argon"; kartu Gemini Helium: "adapted from Gemini 4 Hydrogen", output default 128K sinkron dan sampai 1M lewat long decode; Argon dilatih dengan TPU, JAX, ML Pathways — deepmind.google/models/model-cards, 2026-12-24
- Selisih waktu garis depan bobot terbuka vs tertutup pada ECI Epoch sejak 2025: 1,1–7,5 bulan (median 5,7; 13 titik); Kimi K3.1 Pro (161,08, 23 Okt 2026) ↔ GPT-5.5 Pro (23 Apr 2026) = 6,0 bulan; selisih poin per 24 Des 2026 = 13,62 (Opus 5.6 174,70) — epoch.ai/data/eci_scores.csv (CC BY 4.0), dihitung 2026-12-24
- Arena teks style control (terbit 2026-12-23): GPT-6.1 Terra (Max) 1474,53 > GPT-6.2 Sol (Max) 1465,33; GPT-6 Luna (Max) 1440,56; Claude Haiku 5.5 (High) 1423,69; Kimi K3 (Max) 1487,73 = bobot terbuka tertinggi; Opus 5.6 dan Sonnet 5.6 belum ada — huggingface.co/datasets/lmarena-ai/leaderboard-dataset, 2026-12-24
- Median jeda antar-tanggal rilis model teks OpenAI, Anthropic, Google: 16 hari (2025) → 6 hari (1 Jul–24 Des 2026, 21 tanggal rilis) — changelog resmi tiga vendor, dihitung 2026-12-24
- Training gpt-oss-120b memerlukan 2,1 juta H100-jam; gpt-oss-20b hampir 10× lebih sedikit — arxiv.org/html/2508.10925, 2026-12-24
- Biaya resmi DeepSeek-V3 US$5,576 juta = 2,788 juta GPU-jam H800 × US$2 (asumsi sewa), "excluding the costs associated with prior research and ablation experiments" — arxiv.org/html/2412.19437, 2026-12-24
- Riwayat submission arXiv 2606.19348 (DeepSeek-V4) menulis "[v1] Sun, 26 Apr 2026 14:49:33 UTC" walaupun awalan ID 2606 — arxiv.org/abs/2606.19348, 2026-12-24
- Kata "safety" tidak muncul di versi HTML arXiv laporan DeepSeek-V4, Kimi K3, dan GLM-5; muncul 31 kali di model card gpt-oss — arxiv.org/html, dicek 2026-12-24
- SDK resmi: openai 3.76.1 `responses.create` (39 parameter, `reasoning.effort` Literal none/minimal/low/medium/high/xhigh/max); anthropic 2.25.0 `messages.create` (23 parameter) tanpa `temperature`/`top_p`/`top_k`, `output_config.effort` Literal low…max; google-genai 3.12.0 `ThinkingLevel` MINIMAL…XHIGH, `thinking_level="high"` diterima — introspeksi venv sekali-pakai [mesin], 2026-12-24
- Mistral Large 4 dilatih dari nol dengan 3.800 GPU NVIDIA Grace Blackwell di datacenter Mistral di Eropa — huggingface.co/mistralai/Mistral-Large-4-1T-A52B, 2026-12-24
- Moonshot menyatakan Kimi K3 "still trails the most powerful proprietary models, namely Claude Fable 5 and GPT-5.6 Sol" — arxiv.org/abs/2607.24653, 2026-07-27
- Anthropic (23 Feb 2026): DeepSeek, Moonshot, MiniMax membuat > 16 juta percakapan lewat ±24.000 akun palsu (DeepSeek > 150 ribu, Moonshot > 3,4 juta, MiniMax > 13 juta percakapan menurut pos yang sama) — anthropic.com/news/detecting-and-preventing-distillation-attacks, 2026-12-24
