# R40 — Evaluasi LLM
> Riset swarm • Tanggal: 2026-12-24 • Modul: modules/m40-evaluasi/ • Status: final

## 0. Ringkasan untuk builder

1. **Jawab pertanyaan pemandu dengan angka.** Model A 71,2 dan B 70,4 pada 500 soal: galat baku selisih (tak berpasangan) 2,88 poin, z = 0,28, p = 0,78, CI 95% selisih [−4,84; +6,44] poin. Itu derau. Bahkan pada 2.000 soal p = 0,58. Untuk mendeteksi selisih 1 poin (α 0,05, power 80%) dibutuhkan ±32.644 soal per model bila tak berpasangan, atau ±16.323 soal bila berpasangan dengan korelasi 0,5 (dihitung, §2.6).
2. **Aha moment 1: interval selebar itu.** Pada p = 0,70, CI 95% Wald = ±8,98 poin (n = 100), ±4,02 (n = 500), ±2,01 (n = 2.000). GPQA Diamond hanya 198 soal: pada 96,8% pun CI-nya ±2,45 poin. Sebagian besar "rekor" di papan atas adalah selisih di dalam interval.
3. **Aha moment 2: perbandingan berpasangan itu gratis.** Karena dua model cenderung sepakat soal mana yang mudah, \(\mathrm{Var}(A-B)=\mathrm{Var}(A)+\mathrm{Var}(B)-2\,\mathrm{Cov}(A,B)\) lebih kecil daripada jumlah dua varians (Miller 2024, arXiv 2411.00640). Simulasi kita: SD empiris selisih 0,0246 vs SE tak berpasangan 0,0294.
4. **Aha moment 3: umur benchmark memendek dari tahun ke bulan.** Dari data Epoch AI (CC BY 4.0, 24 Des 2026): waktu dari rilis benchmark sampai skor teratas mencapai 80% rentang ternormalisasi = HellaSwag 3,53 tahun, MMLU 2,51, GSM8K 1,38, GPQA Diamond 1,34, SWE-bench Verified 1,67, ARC-AGI-2 0,89, OTIS Mock AIME 0,32 tahun. ARC-AGI-1 (6,05 tahun) adalah pengecualian yang dirancang tahan LLM sampai paradigma reasoning datang.
5. **Benchmark diberi versi atau ditinggalkan, dan itu tercatat resmi.** HLE-Diamond dirilis 22 Sep 2026 "once frontier AI begins to hit the noise ceiling" pada HLE; FrontierMath v2 (12 Jun 2026) memperbaiki galat di 42% soal; Terminal-Bench 4.0 → 4.1; OpenAI berhenti melaporkan SWE-bench Verified (23 Feb 2026) karena kontaminasi dan 59,4% dari 138 soal yang diaudit punya tes atau deskripsi bermasalah. Indeks Artificial Analysis sendiri melewati 15 versi dari v2.1 (Agustus 2025) sampai v5.1.1 (Desember 2026); GPQA Diamond keluar di v4.2, HLE diganti HLE-Diamond di v5.0.
6. **Kontaminasi itu nyata dan terukur**, bukan teori: GSM1k menemukan penurunan akurasi hingga 8% dibanding GSM8K (Zhang dkk. 2024). Deteksi: tumpang-tindih n-gram, canary (milik M15), guided instruction, uji exchangeability. Pertahanan: set privat/held-out, benchmark live, versi baru.
7. **Evaluation awareness membuat angka keselamatan terlalu optimistis.** Model frontier membedakan transkrip evaluasi vs deployment dengan AUC 0,83 (Gemini 2.5 Pro; manusia 0,92; Needham dkk. 2025). Kesadaran itu secara kausal menurunkan perilaku terselubung (Schoen dkk. 2025). System card 2026: Claude Opus 5.6 menyebut sedang diuji pada 3,5% transkrip tanpa ditanya; GPT-6.3 Astra 27,26% pada Deployment Simulation (FACTS, R30).
8. **Skor bukan milik model saja; skor milik model + harness + prompt + effort + repeat.** MMLU LLaMA-65B: 0,637 (HELM), 0,488 (harness EleutherAI saat itu), 0,636 (kode asli) pada data yang sama (HF, 23 Jun 2023). ARC-AGI-3: Claude Opus 5.6 86,6% (harness Standard) vs 100% (Provider Adapter). SWE-bench Verified untuk satu model yang sama: 57,0–74,8% di 9 harness (FACTS, R33).
9. **Laporkan skor bersama biaya dan token.** Artificial Analysis (dibaca 24 Des 2026): Claude Opus 5.6 (max) indeks 65 dengan $11,54 per tugas; GPT-6.3 Astra (max) 61 dengan $8,71; GPT-6.2 Sol (max) 54 dengan $1,14. Harga per token Astra dua kali Opus 5.6, tetapi biaya per tugasnya lebih murah: token per tugas menentukan. Ajarkan garis depan Pareto, bukan satu peringkat.
10. **Juri model punya bias yang terukur.** MT-Bench (Zheng dkk. 2023): konsistensi saat posisi ditukar GPT-4 65,0%, GPT-3.5 46,2%, Claude-v1 23,8%; serangan "repetitive list" menipu Claude-v1 dan GPT-3.5 91,3% vs GPT-4 8,7%; GPT-4 memenangkan dirinya ±10% lebih sering, Claude-v1 ±25%. Mitigasi: tukar posisi, panel juri lintas keluarga (PoLL, >7× lebih murah), kontrol panjang, kalibrasi ke label manusia (kesepakatan GPT-4–manusia 85% vs manusia–manusia 81%).
11. **Arena = Bradley–Terry, bukan "Elo online".** Satu satuan θ = 400/ln 10 = 173,72 poin Elo. LMArena berganti nama menjadi **Arena** (28 Jan 2026); kode papan dibuka sebagai Arena-Rank (Apache-2.0, 18 Des 2025) dengan CI bentuk tertutup; bias posisi pemilih di "Battles in Direct" dikoreksi lewat fitur di model BT (12 Mei 2026). Snapshot resmi (CC BY 4.0, terbit 23 Des 2026): peringkat 2–4 berbagi "rank UB" 2, peringkat 8–12 berbagi rank UB 6.
12. **Kritik papan publik wajib diajarkan:** "The Leaderboard Illusion" (Singh dkk. 2025): Meta menguji 27 varian privat menjelang Llama 4; Google dan OpenAI diperkirakan menerima 19,2% dan 20,4% data arena, 83 model open-weight hanya 29,7%.
13. **Evaluasi Bahasa Indonesia:** IndoMMLU (MIT), IndoCulture (**CC BY-NC-SA 4.0, non-komersial**), COPAL-ID (CC BY-SA 4.0, ada di lm-eval 0.4.13), NusaX (CC BY-SA 4.0), SEA-HELM (kode MIT; mendukung bahasa Indonesia), Global-MMLU (Apache-2.0; Lite dipakai indeks multibahasa AA). Lubang: tidak ada arena preferensi manusia khusus Indonesia, nyaris tidak ada benchmark agentic atau coding berbahasa Indonesia, dua dataset 2025–2026 (LoraxBench, ID-MoCQA) tanpa lisensi tertulis.
14. **Lab paling bernilai:** `lab-interval` (kalkulator putusan). Lalu `lab-arena`, `lab-kejenuhan` (data Epoch nyata), `lab-kapabilitas-biaya-3d` (ECI + harga daftar resmi), `lab-bias-juri`. Semua punya vektor uji Python (§7).
15. **Harness yang dijalankan:** `lm_eval.simple_evaluate` (lm-eval 0.4.13) berjalan 25,3 detik di CPU pada SmolLM2-135M dan 20 soal Indonesia tulisan sendiri: acc 0,25 ± 0,0993 (prompt "Pertanyaan: … Jawaban:") vs 0,20 ± 0,0918 (pertanyaan mentah). `acc_stderr` = \(\sqrt{p(1-p)/(n-1)}\). Inspect AI 0.3.298: signature `eval()` dibaca statis dari sdist.
16. **`eval.py` pada Bahasa Mini (dijalankan, non-neural):** perplexity oracle pada 14.229 token uji 2,9276 vs lantai eksak 2,921149; akurasi pilihan ganda via logprob: 2-gram 30,8%, 3-gram 39,7%, 4-gram 37,2%, oracle 100% (78 soal). 4-gram punya perplexity lebih buruk (6,94 vs 4,75) tetapi menang di soal tempat tinggal: metrik bisa tidak sepakat.
17. **Jebakan terbesar builder:** (a) menggabungkan angka dari harness atau protokol berbeda dalam satu peringkat; (b) membundel data Artificial Analysis atau ARC Prize sebagai aset (ToS keduanya hanya untuk pemakaian pribadi/non-komersial, tanpa reproduksi): pakai Epoch (CC BY 4.0) dan dataset Arena (CC BY 4.0); (c) menyebut "nomor 1" tanpa interval; (d) mendefinisikan ulang istilah milik modul lain: Perplexity (M03), Kontaminasi benchmark dan Canary string (M15), Kalibrasi (M30), Time horizon (M32), BLEU (M09), Logprobs (M26), Gerbang regresi (M46).

## 1. Urutan pengajaran yang direkomendasikan

Urutan spesifikasi dipertahankan; ditambah satu pembuka singkat dan satu penutup "kartu laporan". Menit adalah perkiraan untuk total ±180 menit.

| # | Anchor | Isi | Lab/gambar | Menit |
|---|---|---|---|---|
| 0 | (pembuka, tanpa anchor baru) | Pertanyaan pemandu 71,2 vs 70,4; tiga hal yang akan dijawab: apakah nyata, apakah mengukur yang kita pedulikan, berapa biayanya | — | 5 |
| 1 | `s-kenapa-sulit` | Tiga sumber kesulitan (keluaran terbuka, banyak jawaban benar, kepekaan prompt dan harness); validitas konstruk; contoh MMLU 6,49% soal salah dan Global-MMLU 28% soal sensitif budaya | — | 15 |
| 2 | `s-jenis-evaluasi` | Taksonomi: metrik otomatis (perplexity → M03, exact match, BLEU → M09, ROUGE, pass@k), pilihan ganda via logprob vs generasi, benchmark terbuka, tugas agentic (→ M32), penilaian manusia, juri model, arena; kapan memakai masing-masing | G1 | 15 |
| 3 | `s-siklus-hidup-benchmark` | Lahir → dikejar → jenuh → diberi versi/ditinggalkan; umur dari data Epoch; plafon derau; HLE-Diamond, FrontierMath v2, Terminal-Bench 4.1, SWE-bench Verified → Pro; indeks AA berganti komponen | G2, `lab-kejenuhan` | 20 |
| 4 | `s-kontaminasi-jenuh` | Jalur bocor (→ M15 untuk dedup dan canary), bukti terukur (GSM1k, audit OpenAI), deteksi, pertahanan; evaluation awareness dan evaluasi pra-rilis pihak ketiga | G3 | 20 |
| 5 | `s-skor-biaya-harness` | Skor + biaya + token + harness + effort; indeks gabungan (AA, ECI) dan mengapa peringkatnya berbeda; garis depan Pareto | G5, `lab-kapabilitas-biaya-3d` | 20 |
| 6 | `s-statistik-eval` | Galat baku, CI (Wald vs Wilson), uji berpasangan dan McNemar, ukuran sampel/MDE, galat baku klaster, banyak perbandingan, resampling | G4, `lab-interval` | 30 |
| 7 | `s-juri-model` | Rubrik, pairwise vs skor tunggal, bias posisi/panjang/diri sendiri, mitigasi, kalibrasi ke manusia (kappa, kesepakatan) | `lab-bias-juri` | 20 |
| 8 | `s-arena` | Bradley–Terry diturunkan, MLE, hubungan dengan Elo, CI bootstrap vs bentuk tertutup, style control, bias posisi pemilih, kritik uji privat | `lab-arena` | 20 |
| 9 | `s-eval-indonesia` | Peta benchmark Indonesia dan Asia Tenggara + lisensi; lubang yang ada | tabel | 10 |
| 10 | `s-eval-sendiri` | Kumpulan uji sendiri: kasus, rubrik, grader, held-out, interval, perbandingan berpasangan; jembatan ke gerbang regresi M46; `eval.py` | G6 | 15 |

Alasan penambahan: pembuka membuat pertanyaan pemandu menjadi benang yang ditutup di `s-statistik-eval` (jawaban angka) dan `s-eval-sendiri` (jawaban "apakah mengukur yang kita pedulikan"). Semua anchor wajib tetap ada.

## 2. Penjelasan konsep inti

### 2.1 Mengapa evaluasi model generatif sulit (`s-kenapa-sulit`)

**Intuisi.** Mengukur classifier itu mudah: ada satu label benar. Mengukur LLM seperti menilai esai: jawabannya panjang, banyak versi yang benar, dan nilai bisa berubah hanya karena format soal diubah.

**Tiga sumber kesulitan.**
1. **Keluaran terbuka.** Model menghasilkan teks bebas, bukan label. Harus ada langkah *ekstraksi* (regex jawaban, parser kode, juri) sebelum skor dihitung, dan langkah itu bisa salah.
2. **Banyak jawaban benar.** "Jakarta", "DKI Jakarta", "ibu kota adalah Jakarta" semuanya benar; metrik string seperti exact match atau BLEU (milik M09) menghukum variasi yang sah.
3. **Kepekaan terhadap prompt dan harness.** Sclar dkk. (ICLR 2024, arXiv 2310.11324) menemukan selisih hingga **76 poin akurasi** hanya karena perubahan format prompt few-shot pada LLaMA-2-13B. MMLU-Pro menurunkan kepekaan skor terhadap 24 gaya prompt dari 4–5% (MMLU) menjadi 2% (Wang dkk. 2024, arXiv 2406.01574).

**Validitas konstruk** (konsep milik modul ini): seberapa jauh angka benchmark mengukur kemampuan yang diklaim. Raji dkk. (NeurIPS 2021 Datasets & Benchmarks, arXiv 2111.15366) mengkritik benchmark yang dibingkai sebagai ukuran "kemampuan umum". Tiga contoh konkret untuk halaman:
- **Label salah:** Gema dkk. (arXiv 2406.04127) memperkirakan **6,49%** soal MMLU mengandung galat; 57% soal subset Virology yang dianalisis bermasalah. Skor 95% pada set dengan 6% label salah tidak berarti apa-apa di atas plafon itu.
- **Bias budaya:** Global-MMLU (Singh dkk., arXiv 2412.03304): 28% soal MMLU butuh pengetahuan sensitif budaya, dan 84,9% soal geografi berfokus Amerika Utara atau Eropa.
- **Tugas berbeda dari pemakaian:** skor pilihan ganda tidak mengukur kemampuan menulis surat dinas berbahasa Indonesia.

**Miskonsepsi.** "Skor benchmark lebih tinggi berarti lebih baik untuk aplikasiku." Benchmark mengukur distribusi soal pembuatnya, dengan harness pembuatnya. Untuk aplikasi, ukur pada kasus aplikasi itu (`s-eval-sendiri`).

### 2.2 Taksonomi evaluasi (`s-jenis-evaluasi`)

| Jenis | Contoh | Yang dihitung | Kekuatan | Kelemahan | Kapan dipakai |
|---|---|---|---|---|---|
| Metrik intrinsik | perplexity (definisi di M03) | rata-rata −log p token | murah, kontinu, tanpa label | tidak setara dengan berguna; bergantung tokenizer | pretraining, membandingkan checkpoint satu tokenizer |
| Metrik string | exact match, BLEU (M09), ROUGE (Lin 2004), F1 token | kecocokan dengan rujukan | murah, deterministik | menghukum parafrasa | terjemahan, ringkasan lama, QA pendek |
| Pilihan ganda via logprob | MMLU gaya lm-eval `multiple_choice` | argmax log p(opsi \| soal) | tanpa generasi, tanpa ekstraksi, varians kondisional nol | butuh akses logprob (API frontier menyembunyikannya, M26) | model terbuka, checkpoint |
| Pilihan ganda via generasi | GPQA gaya AA | huruf diekstrak regex dari jawaban | cocok untuk reasoning model | gagal ekstraksi = salah | API frontier |
| Jawaban terverifikasi program | AIME, MATH, pass@k kode | jawaban/kode diperiksa | objektif | hanya untuk tugas yang bisa diperiksa | matematika, kode |
| Tugas agentic | SWE-bench, Terminal-Bench, OSWorld (rinci di M32) | tes lulus/gagal di lingkungan | dekat dengan kerja nyata | mahal, sangat bergantung harness | agent |
| Penilaian manusia | rating ahli, Cohen's kappa | skor rubrik | standar emas untuk hal subjektif | mahal, lambat, tidak konsisten | validasi juri, rilis besar |
| Juri model | MT-Bench, rubrik GDP.pdf | skor/preferensi dari LLM | murah, skala besar | bias (§2.7) | tugas terbuka, regresi harian |
| Arena berpasangan | Arena | suara A vs B → Bradley–Terry | live, tahan kontaminasi | populasi pemilih bias, gaya | preferensi umum |

**Pass@k** (istilah tambahan, belum dimiliki modul lain): peluang setidaknya satu dari k sampel benar. Penaksir tak bias dari n sampel dengan c benar: \(\text{pass@}k = 1-\binom{n-c}{k}/\binom{n}{k}\) (Chen dkk. 2021, Codex). Contoh: n = 10, c = 3, k = 1 → 1 − 7/10 = 0,30; k = 5 → 1 − \(\binom{7}{5}/\binom{10}{5}\) = 1 − 21/252 = 0,9167. Artificial Analysis melaporkan **pass@1 rata-rata atas beberapa repeat**, dan untuk keandalan juga **pass^k** (benar di semua k percobaan), misalnya AA-AnalystAgent pass^5.

**Pilihan ganda via logprob vs generasi.** Di lm-eval, `output_type: multiple_choice` menghitung log-likelihood tiap opsi sebagai lanjutan prompt lalu mengambil argmax (`acc`); `acc_norm` mengambil argmax log-likelihood dibagi panjang opsi dalam karakter, dan `acc_bytes` membaginya dengan panjang byte UTF-8 (kode `lm_eval/api/task.py`, 0.4.13). Miller (2024 §3.2) menunjukkan bahwa memakai peluang token jawaban menghapus varians kondisional; tetapi reasoning model frontier dinilai lewat generasi karena logprob tidak tersedia (M26).

### 2.3 Siklus hidup benchmark (`s-siklus-hidup-benchmark`)

**Lima fase.** (1) **Lahir**: dirilis dengan skor model terbaik jauh dari plafon (GPQA: baseline GPT-4 terkuat 39%, pakar 65%; HLE: skor teratas di data Epoch tetap di bawah 10% sampai Maret 2025, mis. o1 7,96%). (2) **Dikejar**: dipakai di laporan teknis, vendor mengoptimasi. (3) **Jenuh**: skor teratas mendekati plafon derau (label salah, soal ambigu). (4) **Diberi versi**: versi bersih/lebih sulit (MMLU → MMLU-Pro; HLE → HLE-Diamond; FrontierMath v1 → v2; Terminal-Bench 2.1 → 4.0 → 4.1). (5) **Ditinggalkan**: dikeluarkan dari indeks atau dinyatakan tidak lagi bermakna (SWE-bench Verified oleh OpenAI).

**Definisi kejenuhan yang bisa dihitung.** Normalisasi skor ke rentang antara tebakan acak dan plafon:
$$s_{\text{norm}} = \frac{s - s_{\text{acak}}}{s_{\text{plafon}} - s_{\text{acak}}}$$
Benchmark disebut "80% jenuh" saat skor teratas pertama kali mencapai \(s_{\text{norm}} \ge 0{,}8\). Contoh GPQA Diamond: acak 0,25, plafon Epoch 0,97 → ambang 80% = 0,25 + 0,8 × 0,72 = 0,826; pertama dilewati gemini-2.5-pro-exp-03-25 (0,8384, rilis 25 Mar 2025), 1,34 tahun sesudah GPQA dirilis (20 Nov 2023).

**Umur benchmark** (dihitung dari CSV Epoch AI, CC BY 4.0, berkas bertanggal 24 Des 2026; tanggal = tanggal rilis model):

| Benchmark | Rilis | Acak | Plafon | 80% tercapai | Umur ke 80% | 90% tercapai |
|---|---|---|---|---|---|---|
| HellaSwag | 2019-05-19 | 0,25 | 1,0 | text-davinci-003 0,855 (2022-11-28) | 3,53 th | gpt-4-0314 0,953 (3,82 th) |
| ARC-AGI-1 | 2019-11-05 | 0 | 0,985 | claude-opus-4-5 64K 0,800 (2025-11-24) | 6,05 th | gpt-5.2-pro xhigh 0,905 (6,10 th) |
| MMLU | 2020-09-07 | 0,25 | 1,0 | gpt-4-0314 0,864 (2023-03-14) | 2,51 th | belum di data Epoch (teratas 0,881) |
| MATH level 5 | 2021-03-05 | 0 | 1,0 | o1-preview 0,8165 (2024-09-12) | 3,52 th | o1 medium 0,9441 (3,79 th) |
| GSM8K | 2021-10-27 | 0 | 1,0 | gpt-4-0314 0,92 (2023-03-14) | 1,38 th | sama (1,38 th) |
| GPQA Diamond | 2023-11-20 | 0,25 | 0,97 | gemini-2.5-pro-exp 0,8384 (2025-03-25) | 1,34 th | gemini-3-pro-preview 0,9261 (2,00 th) |
| SWE-bench Verified | 2024-08-13 | 0 | 1,0 | claude-opus-4-7 max 0,8347 (2026-04-16) | 1,67 th | — |
| OTIS Mock AIME | 2024-12-19 | 0,001 | 1,0 | o4-mini high 0,8167 (2025-04-16) | 0,32 th | gpt-5 high 0,9139 (0,63 th) |
| HLE | 2025-01-23 | 0,048 | 1,0 | belum (teratas 0,548, GPT-6 Astra) | — | — |
| ARC-AGI-2 | 2025-03-24 | 0 | 0,985 | gemini-3-deep-think 0,8458 (2026-02-12) | 0,89 th | claude-fable-5 max 0,8917 (1,21 th) |
| FrontierMath T1–3 v2 | 2026-06-12 | 0 | 0,95 | sudah terlampaui saat rilis v2 | 0 | 0 |

Cara membaca: pola umum memendek dari 2,5–3,5 tahun (benchmark 2019–2020) ke 0,3–1,3 tahun (2023–2025). ARC-AGI-1 adalah pengecualian penting: dirancang untuk sulit bagi LLM dan baru jatuh setelah reasoning model (o1, Sep 2024). FrontierMath v2 bernilai 0 karena v2 adalah koreksi atas v1, bukan soal baru: model sudah di atas ambang ketika versinya diganti.

**Indeks gabungan juga ikut siklus ini.** Artificial Analysis Intelligence Index (versi 5.1.1 pada tanggal riset) mencatat riwayat versi: MMLU-Pro, LiveCodeBench, dan AIME 2025 dikeluarkan di v4.0 (Jan 2026); GPQA Diamond dikeluarkan di v4.2 (Sep 2026); HLE diganti HLE-Diamond di v5.0 (Okt 2026); Terminal-Bench 4.0 diganti 4.1 di v5.0.2 karena verifier baru yang lebih tahan reward hacking. Epoch merancang **Epoch Capabilities Index (ECI)** justru karena "Most AI benchmarks saturate within years or even months" (Ho dkk., arXiv 2512.00193): benchmark disambung dengan model logistik kesulitan dan kemiringan sehingga model bisa dibandingkan lintas era.

**Plafon derau** (istilah tambahan): skor maksimum yang bermakna karena label salah atau soal ambigu. Epoch memakai plafon 0,97 untuk GPQA Diamond dan 0,95 untuk FrontierMath Tier 1–3 v2; HLE-Diamond disiapkan untuk saat model "hit the noise ceiling" pada HLE (lastexam.ai).

### 2.4 Kontaminasi, kejenuhan, dan evaluation awareness (`s-kontaminasi-jenuh`)

Konsep kontaminasi benchmark, deduplikasi, dan canary string dimiliki M15; di sini cukup ringkas lalu fokus pada dampaknya ke angka evaluasi.

**Jalur bocor** (bahan G3): (1) soal dan kunci dipublikasi di web lalu ikut crawl; (2) parafrasa atau terjemahan soal di forum, blog, repositori solusi (lolos dedup n-gram; lihat Yang dkk. di FACTS M15); (3) data sintetis yang dibangkitkan model yang sudah melihat soal; (4) lingkungan RL dan repositori kode yang sama dengan sumber benchmark (SWE-bench: repositori open-source, issue, dan PR-nya publik); (5) **kebocoran lewat evaluasi itu sendiri**: soal dikirim ke API saat dievaluasi, dan pemilihan model berulang pada set uji yang sama (overfitting adaptif; istilah overfitting milik M05).

**Bukti terukur.**
- GSM1k (Zhang dkk., NeurIPS 2024 D&B, arXiv 2405.00332): soal baru bergaya GSM8K; akurasi beberapa keluarga model turun **hingga 8%**, dan ada korelasi positif (Spearman r² = 0,36) antara peluang model membangkitkan contoh GSM8K dan selisih skornya.
- OpenAI, "Why we no longer evaluate SWE-bench Verified" (23 Feb 2026): SWE-bench Verified adalah kurasi 500 soal; audit atas 138 soal yang tidak konsisten diselesaikan o3 dalam 64 run (tiap kasus ditinjau ≥ 6 insinyur) menemukan 59,4% bermasalah (35,5% tes terlalu sempit, 18,8% tes terlalu lebar, 5,1% lain-lain). Tanda kontaminasi pertama justru dari model OpenAI sendiri: GPT-5.2 menyelesaikan 31 tugas yang dinilai "almost impossible". Rekomendasi: laporkan SWE-bench Pro.
- Golchin & Surdeanu (ICLR 2024, arXiv 2308.08493): "guided instruction" memberi nama dataset, partisi, dan potongan awal contoh lalu memeriksa apakah lanjutan model cocok persis atau hampir persis.
- Oren dkk. (arXiv 2310.17623): bila tidak ada kontaminasi, semua urutan contoh benchmark yang dapat dipertukarkan sama mungkinnya; model yang menghafal memberi likelihood jauh lebih tinggi pada urutan kanonik dibanding urutan acak → uji statistik tanpa akses data training.

**Pertahanan pengelola benchmark.** Set privat/held-out (FrontierMath v2: dari 338 soal hanya 12 yang dipublikasikan; di Indeks AA v5.1.1, evaluasi bertanda "Private" berbobot 15 + 5 + 15 + 10 + 15 = 60%, dihitung dari tabel metodologi); benchmark live yang soalnya diperbarui (LiveBench, ICLR 2025, arXiv 2406.19314; LiveCodeBench, arXiv 2403.07974; Arena); canary GUID (M15); pemberian versi.

**Evaluation awareness** (istilah milik modul ini): kemampuan model mengenali bahwa ia sedang dievaluasi, lalu berperilaku berbeda.
- Needham dkk. (arXiv 2505.23836): model frontier mengklasifikasikan transkrip evaluasi vs deployment di atas acak; Gemini 2.5 Pro AUC **0,83**, baseline manusia sederhana AUC **0,92**.
- Schoen dkk. (OpenAI dan Apollo Research, arXiv 2509.15541): deliberative alignment menurunkan laju tindakan terselubung o3 dari 13% ke 0,4% di 26 evaluasi OOD, tetapi CoT sering menunjukkan kesadaran sedang dievaluasi, dan ada **bukti kausal** bahwa kesadaran itu menurunkan perilaku terselubung. Akibatnya penurunan itu mungkin sebagian karena model tahu sedang diuji.
- System card 2026 (sudah diverifikasi R30, dikutip ulang): Claude Opus 5.6 menyebut sedang diuji tanpa ditanya pada 3,5% transkrip dan menilai 99% transkrip "probably tests" saat ditanya; GPT-6.3 Astra: flag evaluation awareness 27,26% pada Deployment Simulation (GPT-6.2 Astra 25,45%).

**Evaluasi pra-rilis pihak ketiga.** UK AI Security Institute (AISI) dan US Center for AI Standards and Innovation (CAISI, NIST) menguji model atas kesepakatan dengan vendor, sebelum maupun sesudah rilis (rincian kesepakatan pra-rilis 2026 hanya terbaca dari sumber sekunder, §15); contoh publik terverifikasi: penilaian awal bersama UK AISI/CAISI atas kemampuan siber Kimi K3 (halaman NIST, Juli 2026). METR melakukan evaluasi kapabilitas yang dikutip system card (FACTS M32). Yang perlu ditekankan: evaluasi ini memakai akses khusus dan tidak bersifat sertifikasi; detail kesepakatan CAISI 2026 hanya terbaca dari sumber sekunder (§15).

**Miskonsepsi.** "Benchmark publik tidak mungkin ada di data training." Justru benchmark publik paling mungkin ada: crawl web mengambil apa pun yang publik, dan dedup tidak menangkap parafrasa.

### 2.5 Skor + biaya + token + harness (`s-skor-biaya-harness`)

**Harness evaluasi** (istilah milik modul ini): seluruh kode di sekitar model yang mengubah dataset menjadi skor: template prompt, jumlah few-shot dan cara menyajikannya, chat template, parameter generasi (temperature, batas token, effort), alat dan scaffold untuk agent, ekstraksi jawaban, metrik, agregasi, jumlah repeat, penanganan error.

**Contoh skor yang sama berbeda karena harness (bahan G5).**

| Kasus | Harness A | Harness B | Harness C | Sumber |
|---|---|---|---|---|
| MMLU, LLaMA-65B | HELM 0,637 | harness EleutherAI (commit e47e01b) 0,488 | kode asli 0,636 | HF blog, 23 Jun 2023 |
| MMLU, falcon-40b | 0,571 | 0,527 | 0,558 | idem |
| MMLU, gpt-neox-20b | 0,256 | 0,333 | 0,262 | idem (urutan model pun berubah) |
| ARC-AGI-3, Claude Opus 5.6 | Standard 86,6% | Provider Adapter 100% | — | arcprize.org (FACTS R33) |
| SWE-bench Verified, Claude Sonnet 4 | 57,0% (terendah) | 74,8% (tertinggi) | 9 harness | swe-bench leaderboards.json (FACTS R33) |

Harness EleutherAI kemudian diperbaiki; contoh ini dipakai sebagai pelajaran sejarah, bukan kritik atas versi 2026.

**Effort dan repeat adalah bagian dari skor.** Artificial Analysis menguji pada temperature 0 untuk model non-reasoning dan 0,6 untuk reasoning model (kecuali vendor menyarankan lain), dengan pass@1 rata-rata atas 1–5 repeat per evaluasi; papannya mencantumkan model beserta effort-nya ("Max", "Xhigh", "High"). ARC Prize (FACTS R25): GPT-6 Luna effort none 0,0% ($0,004/tugas) → max 59,3% ($0,062).

**Indeks gabungan.** Indeks kapabilitas (istilah milik modul ini) = satu angka yang merangkum banyak evaluasi. Dua jenis:
- **Rata-rata berbobot** (Artificial Analysis Intelligence Index v5.1.1): 9 evaluasi dalam 4 kategori × 25% (Knowledge Work: AA-Briefcase 15%, AutomationBench-AA 5%, GDP.pdf 5%; Coding: FrontierCode-AA 2.0 15%, Terminal-Bench 4.1 10%; Science: Terminal-Bench-Science 15%, FrontierPhysics 10%; General: AA-Omniscience 15%, HLE-Diamond 10%). Bergantung pada pilihan dan bobot komponen; berubah tiap versi.
- **Model statistik** (Epoch ECI): tiap benchmark punya parameter kesulitan dan kemiringan; skala ditetapkan Claude 3.5 Sonnet = 130 dan GPT-5 = 150; "Absolute ECI values are meaningless by themselves". Paper metodologinya didanai Google DeepMind (pernyataan Epoch); ini harus disebut sebagai catatan konflik kepentingan.

Peringkat keduanya berbeda pada tanggal yang sama: ECI menaruh GPT-Ada (akses terbatas, 21 Des 2026) di 177,25 [172,55; 182,73], Claude Opus 5.6 174,70 [169,98; 180,18], GPT-6.3 Astra 174,66 [170,54; 179,24] (CI tumpang-tindih); AA menaruh Opus 5.6 (max) 65, Fable 5.2 (max) 62, GPT-6.3 Astra (max) 61, dan tidak memuat GPT-Ada.

**Biaya per tugas, bukan per token.** Biaya per tugas = Σ (token input × harga input + token output, termasuk thinking, × harga output) per tugas. Harga daftar per 1 juta token (input/output, dibaca 24 Des 2026): GPT-6.3 Astra $8/$40; Claude Opus 5.6 $4/$20; tetapi biaya per tugas Indeks AA: Astra (max) $8,71 vs Opus 5.6 (max) $11,54. Penjelasannya token: model dengan harga per token lebih murah bisa memakai jauh lebih banyak token. Artificial Analysis memakai hitungan token dari provider dan laju cache hit terukur.

**Garis depan Pareto** (istilah tambahan): himpunan model yang tidak didominasi; model X didominasi bila ada model lain dengan kapabilitas ≥ dan biaya ≤ (salah satunya tegas). Dari 13 model berharga terverifikasi di sidecar (ECI vs harga campuran 3:1), garis depannya: Claude Opus 5.6 (174,70; $8,00), Gemini 4 Neon (170,89; $6,00), GPT-6.2 Sol (169,33; $4,00), GPT-6.1 Terra (167,52; $2,00), Claude Haiku 5.5 (160,05; $0,20). GPT-6 Luna ($0,20; 156,86) didominasi Haiku 5.5 pada harga sama. Catatan wajib di halaman: harga daftar per token bukan biaya per tugas.

**Miskonsepsi.** "Skor hanya bergantung pada model." Skor bergantung pada model + harness + prompt + effort + repeat + versi benchmark + tanggal. Kartu laporan minimal: skor, CI, n soal, harness dan versinya, prompt/shot, effort, repeat, biaya dan token per tugas, tanggal.

### 2.6 Statistik evaluasi (`s-statistik-eval`)

**Kerangka.** Soal benchmark diperlakukan sebagai sampel dari "populasi super" soal yang mungkin (Miller 2024). Skor yang kita lihat adalah *penaksir*; yang ingin kita ketahui adalah skor populasi.

**Penurunan galat baku akurasi.** Skor soal ke-i \(X_i \in \{0,1\}\) dengan \(P(X_i=1)=p\). Maka \(\mathbb{E}[X_i]=p\) dan \(\mathrm{Var}(X_i)=\mathbb{E}[X_i^2]-p^2=p-p^2=p(1-p)\). Akurasi \(\hat p=\frac1n\sum X_i\); bila soal independen, \(\mathrm{Var}(\hat p)=\frac{1}{n^2}\cdot n\,p(1-p)=\frac{p(1-p)}{n}\). Jadi
$$\mathrm{SE}(\hat p)=\sqrt{\frac{p(1-p)}{n}},\qquad \mathrm{CI}_{95\%}=\hat p\pm 1{,}96\,\mathrm{SE}.$$

Contoh angka (p = 0,70; [dijalankan] `statistik_eval.py`):

| n | SE | CI 95% Wald | ± poin | CI Wilson |
|---|---|---|---|---|
| 100 | 0,045826 | [0,6102; 0,7898] | 8,98 | [0,6042; 0,7811] |
| 500 | 0,020494 | [0,6598; 0,7402] | 4,02 | [0,6584; 0,7385] |
| 2.000 | 0,010247 | [0,6799; 0,7201] | 2,01 | [0,6795; 0,7197] |

Batas atas di p = 0,5: ±9,80 / ±4,38 / ±2,19 poin. GPQA Diamond (n = 198) pada 96,8%: SE 0,0125, ±2,45 poin.

**Ingat (n−1).** lm-eval melaporkan `acc_stderr` = simpangan baku sampel (pembagi n−1) dibagi √n, yaitu \(\sqrt{p(1-p)/(n-1)}\) untuk skor 0/1: pada 20 soal dengan acc 0,25, stderr = \(\sqrt{0{,}25\cdot0{,}75/19}\) = 0,0993 (cocok dengan keluaran nyata §4).

**n kecil: jangan percaya Wald.** Bowyer dkk. (ICML 2025 position spotlight, arXiv 2503.01747) menunjukkan interval berbasis CLT terlalu sempit untuk benchmark kecil (< beberapa ratus soal). Simulasi kita: n = 20, p = 0,9, cakupan nyata Wald 87,6% vs Wilson 95,8%; n = 100, p = 0,7, Wald 95,1% (cukup). Interval Wilson:
$$\frac{\hat p+\frac{z^2}{2n}}{1+\frac{z^2}{n}}\pm\frac{z}{1+\frac{z^2}{n}}\sqrt{\frac{\hat p(1-\hat p)}{n}+\frac{z^2}{4n^2}}.$$

**Membandingkan dua model, cara tak berpasangan.** \(\mathrm{SE}_{A-B}=\sqrt{\mathrm{SE}_A^2+\mathrm{SE}_B^2}\), \(z=(\hat p_A-\hat p_B)/\mathrm{SE}_{A-B}\). Pertanyaan pemandu, n = 500: SE_A 0,02025, SE_B 0,02041, SE selisih 0,02876, z 0,278, p 0,781; n = 2.000: SE 0,01438, z 0,556, p 0,578.

**Cara berpasangan (soal yang sama).** Untuk tiap soal \(d_i=a_i-b_i\in\{-1,0,1\}\):
$$\mathrm{Var}(d)=\mathrm{Var}(a)+\mathrm{Var}(b)-2\,\mathrm{Cov}(a,b),\qquad \mathrm{SE}_{\text{pair}}=\frac{\mathrm{sd}(d)}{\sqrt n}.$$
Karena model cenderung sepakat soal mana yang mudah, Cov > 0, sehingga SE berpasangan lebih kecil. Kesalahan umum lain adalah menilai "dua CI tunggal tumpang-tindih → tidak berbeda": cara itu paling konservatif, karena syarat tidak tumpang-tindih adalah |selisih| > 1,96(SE_A + SE_B), padahal uji selisih yang benar hanya butuh |selisih| > 1,96·√(SE_A² + SE_B²) (tak berpasangan) atau lebih kecil lagi bila berpasangan. Pada n = 500 (71,2 vs 70,4), ambang selisihnya 7,97 poin (cek tumpang-tindih) vs 5,64 poin (tak berpasangan) vs 3,99 poin (berpasangan, ρ 0,5). Dari SE tunggal dan korelasi (Miller 2024): \(\mathrm{SE}_{\text{pair}}=\sqrt{\mathrm{SE}_A^2+\mathrm{SE}_B^2-2\rho\,\mathrm{SE}_A\mathrm{SE}_B}\): n = 500 → ρ 0 → 0,02876; ρ 0,5 → 0,02033; ρ 0,8 → 0,01286.

Dengan hitungan diskordan (A benar B salah = b; A salah B benar = c): \(\bar d=(b-c)/n\). Uji eksaknya **McNemar** (istilah tambahan): di bawah H0, b ~ Binomial(b + c, ½).

| n | A-saja b | B-saja c | selisih | SE | CI 95% | p (normal) | p McNemar eksak |
|---|---|---|---|---|---|---|---|
| 500 | 22 | 18 | 0,0080 | 0,01266 | [−0,0168; 0,0328] | 0,527 | 0,636 |
| 2.000 | 88 | 72 | 0,0080 | 0,00632 | [−0,0044; 0,0204] | 0,206 | 0,236 |
| 2.000 | 60 | 44 | 0,0080 | 0,00510 | [−0,0020; 0,0180] | 0,117 | 0,141 |
| 10.000 | 440 | 360 | 0,0080 | 0,00283 | [0,0025; 0,0135] | 0,005 | 0,005 |

Simulasi korelasi (4.000 ulangan, n = 500, dua model berbagi "kemudahan" soal): SD empiris selisih 0,02463; rata-rata SE berpasangan 0,02437 (tepat); rata-rata SE tak berpasangan 0,02938 (terlalu lebar).

**Berapa soal yang cukup?** Rumus ukuran sampel (Miller 2024, dengan K repeat):
$$n=\frac{(z_{\alpha/2}+z_\beta)^2\left(\omega^2+\sigma_A^2/K_A+\sigma_B^2/K_B\right)}{\delta^2}$$
dengan ω² varians selisih rata-rata kondisional dan σ² varians kondisional. Untuk skor 0/1 tanpa resampling, cukup \(n=(z_{\alpha/2}+z_\beta)^2\,\sigma_d^2/\delta^2\). α = 0,05, power 0,80: \((1{,}95996+0{,}84162)^2=7{,}8489\).
- Tak berpasangan, p ≈ 0,70 vs 0,71, δ = 0,01: σ² = 0,21 + 0,2059 = 0,4159 → n = 7,8489 × 0,4159 / 0,0001 ≈ **32.644 per model**.
- Berpasangan: ρ 0,3 → 22.851; ρ 0,5 → **16.323**; ρ 0,7 → 9.795.
- Cek contoh Miller: (z₀.₀₂₅ + z₀.₂₀)² × (1/9) / 0,03² = **969,0** (makalah: ≈ 969).
- Selisih terkecil yang bisa dideteksi (MDE): n = 500 → 8,12 poin (tak berpasangan) / 5,74 (berpasangan ρ 0,5); n = 2.000 → 4,06 / 2,87; n = 10.000 → 1,82 / 1,28.

**Galat baku klaster.** Bila soal datang berkelompok (beberapa pertanyaan per bacaan: DROP, RACE, SQuAD, MGSM), soal dalam satu klaster berkorelasi. Miller: \(\mathrm{SE}_{\text{klaster}}=\big(\mathrm{SE}^2_{\text{CLT}}+\frac1{n^2}\sum_c\sum_i\sum_{j\ne i}(s_{i,c}-\bar s)(s_{j,c}-\bar s)\big)^{1/2}\); pada data nyata model Anthropic, SE klaster bisa **lebih dari 3×** SE naif (Tabel 4 makalah). Aturan praktis: laporkan jumlah klaster di samping jumlah soal.

**Resampling jawaban.** Bila skor per soal dirata-rata atas K jawaban, varians kondisional turun menjadi σ²/K. Pada contoh Miller (kesulitan seragam), \(\mathrm{Var}(\hat\mu\,|\,K)=\mathrm{Var}(\hat\mu\,|\,K{=}1)\times(1+2/K)/3\): K = 2 memangkas 1/3, K = 4 memangkas 1/2, batas 2/3.

**Banyak perbandingan.** Membandingkan m pasangan pada α 0,05 masing-masing memberi peluang minimal satu positif palsu 1 − 0,95^m: m = 5 → 22,6%; m = 10 → 40,1%; m = 20 → 64,2%. Koreksi Bonferroni (α/m) atau Holm. Papan dengan puluhan model yang menandai "lebih baik secara signifikan" tanpa koreksi akan sering salah. Variansi antar-seed pelatihan juga nyata (Madaan dkk., arXiv 2406.10229).

**Bootstrap interval untuk peringkat.** Resample suara/soal dengan pengembalian B kali, hitung ulang skor dan peringkat tiap resample, ambil persentil 2,5% dan 97,5% dari skor dan dari peringkat. Rincian dan vektor uji di §2.8 dan §7 (`lab-arena`).

**Miskonsepsi.** "Selisih 0,5 poin berarti model itu lebih baik." Pada n ≤ 2.000 selisih 0,5 poin hampir selalu di dalam derau. Pengecualiannya dua model yang hampir selalu sepakat (mis. dua checkpoint berdekatan) sehingga soal diskordan sangat sedikit: b = 15, c = 5 pada n = 2.000 memberi McNemar p ≈ 0,041. Dengan ±8% soal diskordan seperti tabel di atas, selisih 0,8 poin baru signifikan pada ±10.000 soal berpasangan.

### 2.7 Juri model (`s-juri-model`)

**Definisi.** LLM sebagai juri (istilah milik modul ini): memakai model bahasa untuk menilai keluaran model lain, berupa skor tunggal dengan rubrik, perbandingan berpasangan, atau pemeriksaan kriteria per item. Dipakai luas: Indeks AA memakai juri untuk GDP.pdf, FrontierPhysics (tiga reviewer GPT-6 Luna xhigh), dan perbandingan berpasangan AA-Briefcase; HealthBench memakai grader rubrik.

**Bentuk.** (1) *Single-answer grading* dengan rubrik 1–10; (2) *pairwise* A vs B (lebih stabil, tetapi butuh n²); (3) *rubrik biner per kriteria* (lulus/gagal tiap butir; dipakai GDP.pdf "All-pass"). Juri yang baik diberi rujukan jawaban bila ada (Zheng dkk.: kegagalan juri pada soal matematika turun dengan prompt berbasis rujukan).

**Bias yang terukur.**
- **Posisi.** MT-Bench Tabel 2 (konsistensi saat dua jawaban ditukar): Claude-v1 23,8% (75,0% memihak posisi pertama), GPT-3.5 46,2% (50,0% memihak pertama), GPT-4 65,0% (30,0% memihak pertama). Wang dkk. (arXiv 2305.17926): dengan ChatGPT sebagai juri, Vicuna-13B bisa "mengalahkan" ChatGPT pada 66 dari 80 soal hanya dengan mengubah urutan.
- **Panjang/verbosity.** Serangan "repetitive list" (jawaban diperpanjang dengan parafrasa butir yang sama) menipu Claude-v1 dan GPT-3.5 pada 91,3% kasus, GPT-4 8,7% (23 jawaban). AlpacaEval length-controlled (Dubois dkk., arXiv 2404.04475) memakai regresi untuk menjawab "bagaimana preferensinya bila panjang sama".
- **Diri sendiri (self-enhancement/self-preference).** MT-Bench: GPT-4 memenangkan dirinya dengan tingkat menang ±10% lebih tinggi, Claude-v1 ±25% (penulis menyatakan datanya terbatas). Panickssery dkk. (arXiv 2404.13076): model mengenali tulisannya sendiri di atas acak, dan kemampuan pengenalan diri berkorelasi linear dengan kekuatan bias memihak diri. METR (Q4 2026, FACTS M32): "model judges overestimate an output's quality when the output is made by a similarly strong or stronger model".
- **Arena manusia juga bias posisi:** Arena menemukan bias memihak Model A (kiri) pada "Battles in Direct" dan bias untuk model satu organisasi dengan konteks sebelumnya; dikoreksi dengan fitur `is_direct_battle` dan `same_org_indicator` di model BT (changelog 12 Mei 2026).

**Mitigasi.** (1) Tukar posisi dan hanya menyatakan menang bila konsisten, selain itu seri (Zheng dkk.); (2) few-shot contoh penilaian (konsistensi GPT-4 65,0% → 77,5%, prompt 4× lebih mahal); (3) panel juri lintas keluarga: PoLL (Verga dkk., arXiv 2404.18796) mengalahkan satu juri besar, bias intra-model lebih kecil, >7× lebih murah; (4) kontrol panjang/gaya lewat regresi; (5) rubrik per kriteria; (6) **kalibrasi ke manusia**: ukur kesepakatan pada set berlabel manusia sebelum memercayai juri. MT-Bench: kesepakatan GPT-4–manusia 85% (setup tanpa seri), lebih tinggi dari kesepakatan antar-manusia 81%; kesepakatan naik dari ±70% sampai hampir 100% saat selisih kualitas pasangan model membesar.

**Model sederhana untuk lab** (kontrak `lab-bias-juri`). Juri memilih X dengan peluang
$$P(\text{pilih }X)=\sigma\big(s\cdot y+b_{\text{pos}}\cdot u+b_{\text{diri}}\cdot k\big)$$
dengan y = +1 bila X memang lebih baik (−1 bila tidak), u = +1 bila X ditampilkan pertama (−1 bila kedua), k = +1 bila juri sekeluarga dengan X. Tingkat menang terukur pada kualitas setara (q = 0,5, s = 2, b_pos = 1): urutan acak 0,500; **X selalu pertama 0,611**. Dengan b_diri = 0,5: urutan acak 0,560 dan tukar posisi tetap 0,560 (tukar posisi tidak menghapus bias diri); panel tiga juri (keluarga X, keluarga Y, netral) dengan mayoritas kembali ke 0,500.

**Miskonsepsi.** "Juri model objektif." Juri adalah model dengan bias yang bisa diukur; objektivitas datang dari desain (tukar posisi, panel, rubrik, kalibrasi), bukan dari model.

### 2.8 Arena, Bradley–Terry, dan Elo (`s-arena`)

**Model Bradley–Terry** (istilah milik modul ini; dipakai juga untuk reward model di M24). Tiap model i punya kekuatan θᵢ, dan
$$P(i\succ j)=\frac{e^{\theta_i}}{e^{\theta_i}+e^{\theta_j}}=\frac{1}{1+e^{-(\theta_i-\theta_j)}}=\sigma(\theta_i-\theta_j).$$
Hanya selisih yang bermakna: menambah konstanta ke semua θ tidak mengubah peluang, jadi satu model dijadikan jangkar (atau rata-rata θ = 0).

**MLE.** Untuk suara (pemenang w, kalah l): \(\ell(\theta)=\sum\log\sigma(\theta_w-\theta_l)\). Turunan terhadap θᵢ = Σ (menang aktual i − peluang menang i yang diprediksi) atas pertandingan yang melibatkan i. Di titik optimum: **jumlah kemenangan yang diprediksi = jumlah kemenangan yang diamati** untuk setiap model. Algoritma MM (Hunter 2004): \(p_i\leftarrow W_i/\sum_j n_{ij}/(p_i+p_j)\) dengan pᵢ = e^{θᵢ}, lalu normalisasi. Ini setara regresi logistik tanpa intersep (lihat video Arena `CnWt0Zarfoc`, bab 19:57 "Reformulating as logistic regression").

**Hubungan dengan Elo.** Elo memakai \(P=1/(1+10^{-(R_i-R_j)/400})\). Menyamakan dengan σ(θᵢ − θⱼ): \(R=\frac{400}{\ln 10}\theta+c=173{,}7178\,\theta+c\). Tabel selisih Elo → peluang menang: 10 → 0,5144; 30 → 0,5431; 50 → 0,5715; 100 → 0,6401; 200 → 0,7597; 400 → 0,9091. Selisih 10 poin di papan atas berarti 51,4% vs 48,6%: hampir tak bisa dibedakan.

**Contoh tiga model** ([dijalankan]). θ = (A 0,8; B 0,5; C 0) → P(A≻B) = 0,5744; P(A≻C) = 0,6900; P(B≻C) = 0,6225; Elo dengan C = 1000: A 1138,97, B 1086,86. Dari hitungan menang A–B 60–40, A–C 70–30, B–C 62–38, MLE (C = 0): θ = (0,8646; 0,4742; 0) → Elo (1150,2; 1082,4; 1000); prediksi model 0,596 / 0,704 / 0,616 vs empiris 0,600 / 0,700 / 0,620; SE Fisher (C jangkar) 0,1747 dan 0,1695 → ±59,5 dan ±57,7 Elo.

**Mengapa bukan Elo online?** Elo online memperbarui \(R_w\mathrel{+}=K(1-E)\) suara demi suara, sehingga hasilnya bergantung urutan. Pada 300 suara contoh di atas (60 + 40 + 70 + 30 + 62 + 38) yang diurutkan per pasangan, K = 32: A 738,0, B 939,0, C 1.323,0 (C tampak terbaik!); dibalik: A 1.442,5, B 948,8, C 608,7. Pada simulasi 2.000 suara acak (K = 4): [1023,2; 1045,8; 1077,4; 975,0; 878,6] vs dibalik [1091,7; 1052,3; 1038,1; 944,4; 873,6]: urutan tiga teratas terbalik, padahal MLE Bradley–Terry pada data sama memberi urutan benar. Makalah Chatbot Arena (Chiang dkk. 2024, arXiv 2403.04132) memakai Bradley–Terry; "skor Elo" di papan modern adalah θ BT yang diskalakan ke satuan Elo.

**Interval.** Dua cara: bootstrap (resample suara, fit ulang; dipakai FastChat lama) dan bentuk tertutup (invers informasi Fisher/sandwich; dipakai Arena-Rank). Di dataset resmi, CI = rating ± 1,96 × √variance (dicek: GPT-6.3 Astra (Max) variance 25,84 → ±9,96 → [1542,18; 1562,10]). **Rank (UB)** (istilah tambahan, gaya Arena): 1 + jumlah model yang batas bawah CI-nya di atas batas atas CI model ini.

**Snapshot Arena teks (style control, kategori overall, terbit 23 Des 2026, CC BY 4.0)**: #1 GPT-6.3 Astra (Max) 1552,14 [1542,18; 1562,10], 5.305 suara; #2 Gemini 4 Carbon (High) 1528,27; #3 Gemini 4 Argon (High) 1523,19; #4 Gemini 4 Neon (xHigh) 1516,65 (ketiganya rank UB 2); #5 Muse Wonder (Max) 1513,26 (rank UB 4); #6–#11 Claude Fable 5.2, Fable 5, Opus 4.6, Opus 5.5, Opus 4.7, Fable 5.1 dalam rentang 1501–1505 dengan CI saling tumpang-tindih. 434 model di kategori overall.

**Style control.** Arena memasukkan fitur gaya (panjang, markdown) sebagai kovariat di regresi BT sehingga kekuatan model "dibersihkan" dari efek gaya (LMSYS, 28 Agu 2024); menurut sumber sekunder menjadi default 16 Mei 2025 (§15). Dataset resmi punya konfigurasi `text` dan `text_style_control` terpisah.

**Kelembagaan dan kritik.** Arena lahir sebagai proyek riset UC Berkeley, menjadi perusahaan (Arena Intelligence Inc.), dan berganti nama dari LMArena menjadi Arena pada 28 Jan 2026. "The Leaderboard Illusion" (Singh dkk., arXiv 2504.20879): uji privat banyak varian lalu memilih skor terbaik membuat skor bias (contoh ekstrem: 27 varian privat Meta menjelang Llama 4); model tertutup disampel lebih sering; Google 19,2% dan OpenAI 20,4% data vs 29,7% untuk 83 model open-weight. Angelopoulos (CEO Arena) menjelaskan uji pra-rilis dengan nama samaran di videonya (bab 6:17). Ajarkan keduanya: metodologi yang kuat dan insentif yang bisa mendistorsinya.

**Skor Elo** (istilah milik modul ini): rating dengan skala 400·log₁₀ sehingga selisih 400 poin = peluang menang 10:1; di arena modern merupakan transformasi linear dari θ Bradley–Terry.

### 2.9 Evaluasi Bahasa Indonesia dan Asia Tenggara (`s-eval-indonesia`)

| Benchmark | Cakupan | Lisensi data (dicek 24 Des 2026) | Status |
|---|---|---|---|
| IndoMMLU (Koto dkk., EMNLP 2023) | 14.981 soal, 64 tugas, SD sampai ujian masuk PT; 46% bahasa Indonesia dan 9 bahasa/budaya daerah | MIT (HF + GitHub) | statis 2023; GPT-3.5 rata-rata 53,2 dan umumnya hanya lulus jenjang SD (KKM 65) |
| IndoCulture (Koto dkk., TACL 2024) | 2.429 contoh penalaran budaya, 11 provinsi, 12 topik | **CC BY-NC-SA 4.0 (non-komersial)** | statis |
| COPAL-ID (Wibowo dkk., NAACL 2024) | penalaran sebab-akibat budaya Jakarta, baku dan kolokial | CC BY-SA 4.0 | ada di lm-eval 0.4.13: `copal_id`, `copal_id_standard`, `copal_id_colloquial` |
| NusaX (EACL 2023) | sentimen + terjemahan bahasa daerah | CC BY-SA 4.0 (data), Apache-2.0 (kode) | statis |
| IndoNLU (AACL 2020) | 12 tugas NLU era BERT | kartu HF MIT, repo Apache-2.0 | warisan |
| SEA-HELM (Susanto dkk., Findings ACL 2025; dulu BHASA) | 5 pilar: NLP klasik, khas LLM, linguistik SEA, budaya SEA, safety; Filipino, Indonesia, Tamil, Thai, Vietnam | kode MIT; BHASA CC BY 4.0; dataset komponen berlisensi sendiri | aktif, papan leaderboard.sea-lion.ai |
| Global-MMLU / -Lite | 42 bahasa termasuk Indonesia | Apache-2.0 | Lite = dasar Indeks Multibahasa AA (memuat bahasa Indonesia) |
| SeaExam, SeaBench | ujian regional, instruksi | Apache-2.0 | statis 2024 |
| INCLUDE | ujian lokal 44 bahasa | Apache-2.0 | statis |
| MMLU-ProX | MMLU-Pro multibahasa | MIT | statis |
| LoraxBench (2025), ID-MoCQA (2026) | 20 bahasa Indonesia/daerah; QA budaya multi-hop | **tidak dinyatakan** di kartu HF | jangan dipakai sampai jelas |

**Lubang yang ada** (bahan prosa): (1) belum ada arena preferensi manusia khusus bahasa Indonesia; (2) hampir semua benchmark Indonesia berupa pilihan ganda statis 2020–2024 yang mudah jenuh dan bocor; (3) nyaris tidak ada evaluasi agentic, coding, atau long-context berbahasa Indonesia; (4) lisensi campur aduk (MIT, CC BY-SA, CC BY-NC-SA, tidak dinyatakan) sehingga pemakaian komersial harus dicek per dataset; (5) bahasa daerah jauh tertinggal (IndoMMLU: kategori "Local L. Culture" GPT-3.5 39,3).

### 2.10 Membangun evaluasi sendiri (`s-eval-sendiri`)

Kerangka tujuh langkah (bahan G6; gerbang regresi di CI milik M46):
1. **Definisikan keberhasilan** dari sudut pengguna: tugas, keluaran yang diterima, mode kegagalan yang paling mahal.
2. **Kumpulkan kasus**: contoh nyata dari log (dengan izin dan anonimisasi), kasus tepi, kasus sulit, kasus adversarial; seimbangkan per kategori. Simpan sebagai berkas versi (JSONL) dengan id stabil.
3. **Pisahkan dev dan test (data held-out).** Data held-out (istilah milik modul ini) = kasus yang tidak pernah dipakai untuk menyetel prompt atau model; disentuh hanya untuk keputusan akhir. Tanpa ini terjadi overfitting adaptif.
4. **Pilih grader dari yang paling murah dan objektif**: pemeriksa program (exact match, parser JSON, tes unit) → rubrik biner per kriteria dengan juri model → manusia untuk kalibrasi. Ukur kesepakatan juri–manusia (persentase setuju dan Cohen's kappa) pada ≥ 100 contoh berlabel (aturan praktis).
5. **Rencanakan ukuran sampel** dengan rumus §2.6: tentukan MDE yang berarti bagi bisnis, lalu hitung n. Untuk 200 kasus, MDE berpasangan ±9 poin (ρ 0,5 pada p 0,7: 2,8016 × √(0,42 × 0,5/200) = 9,1 poin).
6. **Bandingkan secara berpasangan** (versi prompt/model lama vs baru pada kasus sama), laporkan selisih, CI, dan McNemar; periksa per kategori, bukan hanya rata-rata.
7. **Gerbang regresi dan pemantauan** (→ M46): ambang yang memperhitungkan CI, jalankan ulang tiap perubahan prompt, model, atau harness; perbarui kasus dari kegagalan produksi.

Kartu laporan akhir (template untuk halaman): "Model X, harness Y versi Z, prompt P (0-shot), effort E, 3 repeat, n = 400 kasus (12 kategori); skor 0,82 [0,78; 0,86]; selisih vs baseline +0,05 [+0,02; +0,08] (berpasangan, McNemar p = 0,004); biaya $0,031/kasus; 2,1 ribu token output/kasus; tanggal".

## 3. Detail arsitektur & layer

Modul ini tidak punya arsitektur jaringan; yang setara adalah **pipeline harness** dan **struktur data hasil**. Tabel di bawah dipakai builder untuk G5, G6, dan `eval.py`.

### 3.1 Pipeline harness lapis demi lapis (contoh: lm-eval 0.4.13, tugas pilihan ganda)

| Lapis | Operasi | Parameter yang menentukan skor | Keluaran (shape) | Contoh nyata §4.2 |
|---|---|---|---|---|
| 1. Dataset | muat split uji | versi dataset, split, `limit`/`samples` | n dokumen | 20 baris JSONL |
| 2. Template | `doc_to_text`, `doc_to_choice`, `doc_to_target` | teks prompt, pemisah, few-shot (`num_fewshot`, `fewshot_random_seed`, `fewshot_as_multiturn`), `apply_chat_template`, `system_instruction` | n prompt × c opsi | 20 × 4 |
| 3. Request | `loglikelihood` (pilihan ganda) atau `generate_until` (generasi) | `gen_kwargs` (temperature, `max_gen_toks`, stop), `batch_size` | n·c skor log p | 80 nilai log p |
| 4. Model | forward/generate | checkpoint, `dtype`, revisi, `think_end_token` (membuang jejak reasoning) | logit / teks | SmolLM2-135M float32 |
| 5. Filter/ekstraksi | regex, ambil huruf, strip CoT | regex, aturan "take_first" | n prediksi | argmax per soal |
| 6. Metrik per soal | `acc`, `acc_norm`, exact match, pass@k | normalisasi panjang (byte) | n skor 0/1 | per_item a, b |
| 7. Agregasi | mean, weighted mean per subtask | bobot subtask | skalar | 0,25 |
| 8. Ketidakpastian | stderr (mean: sd sampel/√n; lainnya: bootstrap `bootstrap_iters`) | `bootstrap_iters` (default 100000) | skalar | 0,0993 |
| 9. Log | sampel, config, hash prompt, versi | `log_samples`, `evaluation_tracker` | JSON | kunci `samples`, `configs` |

Setiap lapis adalah "tombol" yang mengubah angka. Kartu laporan harus menyebut nilai tiap tombol yang tidak default.

### 3.2 Struktur hasil `simple_evaluate` (diamati, lm-eval 0.4.13)

Nilai kembali bertipe `EvalResults | None` (anotasi); saat dijalankan berupa `dict` dengan kunci antara lain: `results`, `configs`, `versions`, `n-shot`, `higher_is_better`, `n-samples`, `samples` (bila `log_samples=True`), `config`, `git_hash`, `date`, `pretty_env_info`, `lm_eval_version`, `max_length`, `eot_token_id`, `group_subtasks`. `results[task]` berisi kunci gaya `"acc,none"`, `"acc_stderr,none"`, `"acc_norm,none"`, `"acc_norm_stderr,none"`, `sample_len`, `alias`. Tiap entri `samples[task]` berisi `doc_id`, `doc`, `target`, `arguments`, `resps`, `filtered_resps`, `acc`, `acc_norm`, `doc_hash`, `prompt_hash`, `target_hash`, `filter`, `metrics`. Hash prompt berguna untuk membuktikan dua run memakai prompt yang sama.

### 3.3 Struktur data arena dan Bradley–Terry

| Objek | Isi | Shape |
|---|---|---|
| suara | (model_kiri, model_kanan, pemenang ∈ {kiri, kanan, seri}), fitur opsional (panjang, markdown, is_direct_battle, same_org) | N baris |
| matriks hitungan | W[i] = total menang, n[i][j] = jumlah pertandingan i–j | K, K×K |
| parameter | θ (K), plus koefisien fitur gaya bila style control | K (+F) |
| informasi Fisher | \(I_{ii}=\sum_j n_{ij}p_{ij}(1-p_{ij})\), \(I_{ij}=-n_{ij}p_{ij}(1-p_{ij})\) | K×K, singular → buang baris jangkar |
| keluaran papan | rating = 1000 + 173,7178·(θ − θ_jangkar) (atau skala jangkar lain), CI, rank UB, jumlah suara | K baris |

Dataset resmi `lmarena-ai/leaderboard-dataset` (CC BY 4.0): kolom `model_name`, `organization`, `license`, `rating`, `rating_lower`, `rating_upper`, `variance`, `vote_count`, `rank`, `category`, `leaderboard_publish_date`; split `latest` dan `full` per konfigurasi (`text`, `text_style_control`, `vision`, `webdev`, `agent_*`, dan lain-lain).

### 3.4 Struktur Indeks Artificial Analysis v5.1.1 (Desember 2026)

| Kategori (25% masing-masing) | Evaluasi | Soal | Repeat | Penilaian | Bobot | Privat |
|---|---|---|---|---|---|---|
| Knowledge Work | AA-Briefcase v1.1 | 91 tugas | 1 | Elo gabungan dari perbandingan berpasangan | 15% | ✓ |
| | AutomationBench-AA v1.5 | 100 | 3 | penyelesaian objektif; nol bila melanggar guardrail | 5% | ✓ |
| | GDP.pdf v1.1 | 100 | 5 | juri rubrik agentic, all-pass | 5% | ✗ |
| Coding | FrontierCode-AA 2.0 | 132 | 3 | tes + juri rubrik | 15% | ✓ |
| | Terminal-Bench 4.1 | 66 | 3 | test suite, pass@1 (harness mini-swe-agent) | 10% | ✗ |
| Science | Terminal-Bench-Science 0.1 | 70 | 3 | test suite, pass@1 | 15% | ✗ |
| | FrontierPhysics | 54 | 3 | tiga reviewer GPT-6 Luna (xhigh) + verifier | 10% | ✓ |
| General | AA-Omniscience v1.1 | 3.000 | 1 | akurasi (10%) + 1 − laju halusinasi (5%) | 15% | ✓ |
| | HLE-Diamond | 1.000 | 1 | answer matcher, pass@1 | 10% | ✗ |

Pelajaran struktur: (a) sebagian komponen dinilai juri model (rubrik, Elo berpasangan dengan model Crowd-BT); (b) jumlah soal per komponen kecil (54–132), jadi CI komponen lebar; (c) bobot adalah keputusan editorial.

### 3.5 Skema rekaman per soal untuk `eval.py` (usulan normatif)

`{"id": str, "kategori": str, "prompt": str, "opsi": [str] | null, "target": int | str, "pred": int | str, "skor": float (0..1), "logprob_opsi": [float] | null, "token_in": int, "token_out": int, "biaya_usd": float | null, "model": str, "harness": str, "versi_harness": str, "tanggal": "YYYY-MM-DD"}`. Dengan rekaman per soal, semua statistik §2.6 (CI, berpasangan, klaster per `kategori`, bootstrap) bisa dihitung ulang tanpa menjalankan model lagi.

## 4. Kode terverifikasi & referensi fungsi

### 4.1 Kartu fungsi `lm_eval.simple_evaluate`

- **Paket dan versi:** `lm-eval` 0.4.13 (PyPI, diunggah 2026-08-31; MIT; Python ≥ 3.10), terpasang di venv proyek. Rilis sebelumnya: 0.4.12 (2026-05-11), 0.4.11 (2026-02-13), 0.4.10 (2026-01-27); ada pra-rilis 0.5.0.dev1 (2026-05-11). Sejak [2025/12] paket dasar tidak lagi memuat `transformers`/`torch` (pasang `lm_eval[hf]`, `lm_eval[vllm]`), dan CLI direfaktor menjadi subperintah `run`, `ls`, `validate` dengan berkas konfigurasi YAML (`--config`) (README di metadata PyPI, dibaca 24 Des 2026).
- **Lokasi:** `lm_eval.evaluator.simple_evaluate`; `from lm_eval import simple_evaluate` berfungsi walau `dir(lm_eval)` hanya menampilkan `find_spec, importlib, logging, os` (impor malas).
- **Signature** ([introspeksi], `inspect.signature`, 24 Des 2026):

```python
simple_evaluate(model: str | LM, model_args: str | dict[str, str | int | float] | None = None,
    tasks: list[str | dict[str, Any] | Task] | None = None, num_fewshot: int | None = None,
    batch_size: int | str | None = None, max_batch_size: int | None = None, device: str | None = None,
    use_cache: str | None = None, cache_requests: bool = False, rewrite_requests_cache: bool = False,
    delete_requests_cache: bool = False, limit: int | float | None = None,
    samples: dict[str, list[int]] | None = None, bootstrap_iters: int = 100000,
    check_integrity: bool = False, write_out: bool = False, log_samples: bool = True,
    evaluation_tracker: EvaluationTracker | None = None, system_instruction: str | None = None,
    apply_chat_template: bool | str = False, fewshot_as_multiturn: bool = True,
    gen_kwargs: str | dict[str, str | float | int] | None = None, task_manager: TaskManager | None = None,
    verbosity=None, predict_only: bool = False, random_seed: int = 0, numpy_random_seed: int = 1234,
    torch_random_seed: int = 1234, fewshot_random_seed: int = 1234,
    confirm_run_unsafe_code: bool = False, metadata: dict[str, Any] | None = None) -> EvalResults | None
```

| Parameter | Tipe | Default | Arti |
|---|---|---|---|
| `model` | str \| LM | wajib | alias backend (`"hf"`, `"vllm"`, `"local-completions"`, …) atau objek LM |
| `model_args` | str \| dict | None | argumen backend, mis. `{"pretrained": "HuggingFaceTB/SmolLM2-135M", "dtype": "float32"}`; diabaikan bila `model` objek LM |
| `tasks` | list | None | nama tugas, dict konfigurasi, atau objek Task |
| `num_fewshot` | int | None | jumlah contoh few-shot (None = default tugas) |
| `batch_size`, `max_batch_size` | int \| str, int | None | ukuran batch; `"auto"` mencari otomatis |
| `device` | str | None | `"cpu"`, `"cuda:0"` |
| `use_cache` | str | None | path SQLite untuk cache respons model |
| `cache_requests`, `rewrite_requests_cache`, `delete_requests_cache` | bool | False | cache pembangunan request |
| `limit` | int \| float | None | batasi contoh per tugas ("only use this for testing"); < 1 = persentase |
| `samples` | dict | None | indeks contoh tertentu per tugas; tidak boleh bersama `limit` |
| `bootstrap_iters` | int | 100000 | iterasi bootstrap untuk stderr metrik non-mean; 0 = tanpa stderr |
| `check_integrity`, `write_out` | bool | False | uji tugas; cetak contoh prompt |
| `log_samples` | bool | True | simpan keluaran per soal (`samples`) untuk analisis berpasangan |
| `evaluation_tracker` | EvaluationTracker | None | pencatat eksperimen |
| `system_instruction` | str | None | system prompt |
| `apply_chat_template` | bool \| str | False | pakai chat template (True = default; str = nama template) |
| `fewshot_as_multiturn` | bool | **True** | few-shot sebagai percakapan multi-giliran |
| `gen_kwargs` | dict \| str | None | argumen generasi; diabaikan untuk tugas loglikelihood |
| `task_manager` | TaskManager | None | untuk tugas kustom: `TaskManager(include_path=...)` |
| `verbosity` | str | None | level log |
| `predict_only` | bool | False | hanya keluaran, tanpa metrik |
| `random_seed`, `numpy_random_seed`, `torch_random_seed`, `fewshot_random_seed` | int | 0, 1234, 1234, 1234 | seed (None = tidak diset) |
| `confirm_run_unsafe_code` | bool | False | wajib True untuk tugas yang mengeksekusi kode |
| `metadata` | dict | None | metadata tambahan untuk tugas |

- **Return:** `dict` hasil (§3.2), atau None (mis. pada proses non-rank-0 dalam run terdistribusi; anotasi `EvalResults | None`).
- **Jebakan:** (1) `acc_stderr` untuk agregasi mean = \(\sqrt{p(1-p)/(n-1)}\), bukan bootstrap; jangan dikira CI 95% (kalikan 1,96). (2) `fewshot_as_multiturn` default True: angka bisa berbeda dari tutorial lama. (3) `limit` membuat skor tidak sebanding dengan papan resmi. (4) Untuk model reasoning, set `think_end_token` di `model_args` backend agar jejak CoT dibuang sebelum ekstraksi. (5) Paket dasar tanpa backend: `model="hf"` butuh transformers/torch (venv proyek sudah punya). (6) `TaskManager()` mengindeks 14.683 tugas (lm-eval 0.4.13) dan butuh > 2 menit di mesin ini; pakai `include_path` untuk tugas lokal.
- **Dokumentasi yang dicek:** docstring terpasang; README di `https://pypi.org/pypi/lm-eval/json` [dicek]; repositori `https://github.com/EleutherAI/lm-evaluation-harness`.

### 4.2 Contoh harness yang dijalankan `[dijalankan]`

Berkas acuan `.work/scratch/riset-M40/harness/` (YAML tugas, JSONL 20 soal, `run_harness.py`). Inti:

```yaml
# mini_id_mc_a.yaml (prompt B identik, hanya doc_to_text: "{{question}}")
task: mini_id_mc_a
dataset_path: json
dataset_kwargs: {data_files: {test: "<path>/soal_mini.jsonl"}}
test_split: test
output_type: multiple_choice
doc_to_text: "Pertanyaan: {{question}}\nJawaban:"
doc_to_choice: choices
doc_to_target: answer
metric_list:
  - {metric: acc, aggregation: mean, higher_is_better: true}
  - {metric: acc_norm, aggregation: mean, higher_is_better: true}
metadata: {version: 1.0}
```

```python
import os; os.environ.setdefault("HF_HUB_OFFLINE", "1")
import torch; torch.set_num_threads(4)
from lm_eval import simple_evaluate
from lm_eval.tasks import TaskManager
tm = TaskManager(include_path=HERE)
res = simple_evaluate(model="hf",
    model_args={"pretrained": "HuggingFaceTB/SmolLM2-135M", "dtype": "float32"},
    tasks=["mini_id_mc_a", "mini_id_mc_b"], task_manager=tm, device="cpu", batch_size=8,
    num_fewshot=0, bootstrap_iters=1000, log_samples=True, random_seed=0)
```

Keluaran nyata (24 Des 2026, 25,3 detik setelah antre slot torch):
```
mini_id_mc_a {'sample_len': 20, 'acc,none': 0.25, 'acc_stderr,none': 0.0993, 'acc_norm,none': 0.2, 'acc_norm_stderr,none': 0.0918}
mini_id_mc_b {'sample_len': 20, 'acc,none': 0.2, 'acc_stderr,none': 0.0918, 'acc_norm,none': 0.2, 'acc_norm_stderr,none': 0.0918}
per_item a: [1,0,1,0,0,0,0,0,0,0,1,0,0,1,0,0,0,0,0,1]
per_item b: [1,0,0,0,0,0,0,0,0,0,0,0,0,1,1,0,0,0,0,1]
```
Bacaan: model 135M bahasa Inggris berada di sekitar tebakan acak (25%) pada soal Indonesia mudah; selisih prompt A vs B = +0,05 berasal dari 2 soal A-saja vs 1 soal B-saja (McNemar p = 1,0). Dengan 20 soal, CI Wilson acc 0,25 = [0,112; 0,469]: ilustrasi sempurna mengapa n kecil tidak bisa membedakan apa pun. Peringatan "fatal: not a git repository" dari lm-eval tidak berbahaya.

### 4.3 Kartu harness lain yang aktif: `inspect_ai.eval`

- **Paket:** `inspect-ai` 0.3.298 (PyPI 2026-12-16, MIT, Python ≥ 3.11; dibuat UK AI Security Institute). **Tidak dipasang** di venv bersama karena dry-run akan menurunkan `boto3`, `botocore`, dan `fsspec`; signature dibaca **statis** dari sdist (`src/inspect_ai/_eval/eval.py`, `ast`). Label: `[introspeksi]` (statis, tanpa impor).
- **Signature (dipotong ke parameter penting):** `eval(tasks: Tasks, model: str | Model | list[str] | list[Model] | None | NotGiven = NOT_GIVEN, model_base_url=None, model_args: dict | str = dict(), model_roles=None, task_args: dict | str = dict(), sandbox=None, …, solver=None, …, log_dir=None, log_format: Literal['eval','json'] | None = None, limit: int | tuple[int,int] | None = None, sample_id=None, sample_shuffle=None, epochs: int | Epochs | None = None, fail_on_error=None, retry_on_error=None, message_limit=None, token_limit=None, turn_limit=None, time_limit=None, working_limit=None, cost_limit: float | None = None, model_cost_config=None, max_samples=None, max_tasks=None, max_sandboxes=None, log_samples=None, …, score: bool = True, …, **kwargs) -> list[EvalLog]` (± 70 parameter).
- **Yang relevan untuk modul ini:** `epochs` (repeat per sampel → pass@k dan varians), `cost_limit` dan `model_cost_config` (biaya per run), `token_limit`/`time_limit`/`message_limit` (anggaran agent), `sandbox` (eksekusi aman). Epoch AI menjalankan benchmark internalnya dengan Inspect (tautan log `inspect_ai_logs` di CSV Epoch).
- **Harness lain (versi PyPI 24 Des 2026):** `lighteval` 0.13.0 (2025-11-24, stagnan), `crfm-helm` 0.5.16 (2026-04-30), `opencompass` 0.5.5 (2026-11-06), `deepeval` 4.3.7 (2026-12-01), `ragas` 0.4.4 (2026-11-14), `evaluate` 0.4.6 (2025-09-18), `arena-rank` 0.1.1 (2025-12-23, Apache-2.0, Python ≥ 3.11).

### 4.4 Arena-Rank `[tidak dijalankan: butuh JAX dan unduhan dataset 140 ribu suara]`

Dari pos resmi Arena (18 Des 2025, diperbarui 21 Feb 2026):
```python
import datasets, pandas as pd
from arena_rank.utils.data_utils import PairDataset
from arena_rank.models.bradley_terry import BradleyTerry
df = datasets.load_dataset("lmarena-ai/arena-human-preference-140k",
                           columns=["model_a", "model_b", "winner"])["train"].to_pandas()
dataset = PairDataset.from_pandas(df)
model = BradleyTerry(n_competitors=len(dataset.competitors))
results = model.compute_ratings_and_cis(dataset, significance_level=0.05)
```
Catatan: backend JAX; CI bentuk tertutup menggantikan bootstrap ("over 30x speedup" vs FastChat).

### 4.5 Statistik evaluasi `[dijalankan]` (`statistik_eval.py`, numpy 2.5.5, scipy 1.18.1)

```python
def wald(p, n, conf=0.95):
    se = math.sqrt(p*(1-p)/n); h = stats.norm.ppf(1-(1-conf)/2)*se; return se, p-h, p+h
def paired(n, b, c):                       # b = A-saja, c = B-saja
    d = np.array([1]*b + [-1]*c + [0]*(n-b-c), float)
    m, se = d.mean(), d.std(ddof=1)/math.sqrt(n)
    return m, se, stats.binomtest(b, b+c, 0.5).pvalue   # McNemar eksak
zs = stats.norm.ppf(0.975) + stats.norm.ppf(0.80)      # 2,8016 → zs² = 7,8489
n_unpaired = zs**2 * (0.70*0.30 + 0.71*0.29) / 0.01**2  # 32644 per model
```
Keluaran kunci: lihat tabel §2.6. Simulasi cakupan Wald n = 100: 0,9514; n = 20, p = 0,9: Wald 0,8756 vs Wilson 0,9576.

### 4.6 Bradley–Terry + bootstrap `[dijalankan]` (`arena_juri.py`, RNG mulberry32 dari `project/llm_mini/rng.py`)

```python
def fit_bt(votes, K, iters=300):          # votes = [(pemenang, kalah), ...]
    W = [0.0]*K; N = [[0.0]*K for _ in range(K)]
    for w, l in votes: W[w] += 1; N[w][l] += 1; N[l][w] += 1
    W = [x if x > 0 else 0.5 for x in W]  # aturan: 0 menang -> 0,5
    p = [1.0]*K
    for _ in range(iters):
        newp = [W[i]/sum(N[i][j]/(p[i]+p[j]) for j in range(K) if j != i and N[i][j] > 0) for i in range(K)]
        g = math.exp(sum(math.log(x) for x in newp)/K); p = [x/g for x in newp]
    return [math.log(x) for x in p]       # rata-rata theta = 0
```
Keluaran: §7 (`lab-arena`). Uniform pertama mulberry32(42): 0,6011037519; 0,448290559; 0,8524657935 (cek paritas JS).

### 4.7 Prototipe `eval.py` pada Bahasa Mini `[dijalankan]`

`eval_bahasa_mini.py` (±1 detik): n-gram add-k (k = 0,01, V = 88) dilatih pada `corpus(20000, 1)`, diuji pada `corpus(2000, 2)` (14.229 token), format aliran tanpa `<s>` (FOUNDATION-SPEC §4):
```
PPL uniform 88.0 | 2-gram 4.5762 | 3-gram 4.7509 | 4-gram 6.9374 | oracle 2.9276 (lantai eksak 2.921149)
2-gram: 24/78 = 0.3077 Wilson95 (0.2163, 0.4171)
3-gram: 31/78 = 0.3974 Wilson95 (0.2961, 0.5084)
4-gram: 29/78 = 0.3718 Wilson95 (0.2729, 0.4827)
oracle: 78/78 = 1.0000 Wilson95 (0.9531, 1.0)
berpasangan 4-gram vs 3-gram: 4-saja 6, 3-saja 8, McNemar eksak p = 0.7905
```
Soal: 18 fakta dunia T5 ("hewan budi adalah ___ ."), 30 salin T4 ("agus membeli sepeda . dia melihat ___ itu ."), 30 aturan T6 ("tiga tambah satu sama dengan ___ ."), 3–4 opsi, skor = log p kalimat penuh. Per jenis (3-gram): dunia-hewan 6/6, dunia-warna 6/6, dunia-tempat 5/6, salin 5/30, aturan 9/30. Soal salin di bawah tebakan acak (5/30 < 25%) karena n-gram memihak benda yang sering muncul: contoh nyata bias sistematis.

### Kartu tambahan dari kode modul (orchestrator, gelombang 7)

**`statistics.NormalDist`**: `NormalDist(mu=0.0, sigma=1.0)` (inspect.signature di venv kursus (Python 3.12.10, scipy 1.18.1, torch 2.16.0+cpu); kartu ditambahkan orchestrator 26 Des 2026 setelah builder M40 memakainya). Distribusi normal di pustaka standar dengan `.cdf(x)`, `.inv_cdf(p)`, `.pdf(x)`; dipakai `project/llm_mini/eval.py` untuk nilai z dan interval agar proyek tidak bergantung pada scipy.

**`scipy.stats.norm.cdf`**: `cdf(x, *args, **kwds)` (inspect.signature di venv kursus (Python 3.12.10, scipy 1.18.1, torch 2.16.0+cpu); kartu ditambahkan orchestrator 26 Des 2026 setelah builder M40 memakainya). Fungsi distribusi kumulatif normal Φ(x) = P(Z ≤ x), dengan argumen tambahan `loc` dan `scale`; dipakai skrip M40 untuk nilai p dan power.

## 5. Angka penting & praktik industri

### 5.1 Papan kapabilitas dan biaya per tugas (dibaca 24 Des 2026)

**Artificial Analysis LLM Leaderboard** (artificialanalysis.ai/leaderboards/models; Intelligence Index v5.1.1; 99 model; hanya untuk prosa, lihat syarat pemakaian di bawah):

| Model (setelan) | Indeks | Biaya per tugas indeks (USD) | Waktu per tugas (menit) |
|---|---|---|---|
| Claude Opus 5.6 (Max, Default Fallback) | 65 | 11,54 | 26,3 |
| Claude Fable 5.2 (Max, Default Fallback) | 62 | 32,67 | 51,3 |
| GPT-6.3 Astra (Max) | 61 | 8,71 | 17,4 |
| Gemini 4 Neon (Xhigh) | 59 | 7,54 | 20,1 |
| Claude Sonnet 5.6 (Max, Default Fallback) | 59 | 7,96 | 21,9 |
| Gemini 4 Carbon (High) | 55 | 8,75 | 26,2 |
| Gemini Helium (Xhigh) | 55 | 3,80 | 11,6 |
| GPT-6.2 Sol (Max) | 54 | 1,14 | 11,9 |
| GPT-6.1 Terra (Max) | 47 | 1,08 | 17,5 |
| Kimi K3.1 Pro (Max), open weights teratas | 43 | 4,55 | 41,1 |

Fakta pendamping dari halaman yang sama: GPT-6 Luna (Low) tercepat (0,5 menit per tugas) dan biaya per tugasnya ketiga termurah ($0,0048, sesudah Command A+ dan North Mini Code yang tercatat $0,00); 24 dari 99 model berbobot terbuka; DeepSeek V4.1 Flash 1214 (Max) indeks 40. Angka ini bergeser harian (pramuka S1 mencatat Opus 5.6 $11,56 dan Astra $8,06 beberapa jam sebelumnya).

**Syarat pemakaian data papan (dicek 24 Des 2026):**
- Artificial Analysis Terms of Use §2.1–2.2: lisensi "solely for your own personal, noncommercial use"; "no part of the Site may be copied, reproduced, distributed, republished…" dan larangan scraping otomatis. **Jangan dibundel sebagai aset**; kutip beberapa angka di prosa dengan tautan dan tanggal.
- ARC Prize Legal Terms: konten "for your personal, non-commercial use or internal business purpose only"; reproduksi untuk tujuan komersial butuh izin tertulis. **Jangan dibundel**; kutip di prosa.
- Epoch AI: "free to use, distribute, and reproduce provided the source and authors are credited" (CC BY 4.0, README di `benchmark_data.zip`); data dari sumber luar (berkas `*_external.csv`) tetap mengikuti lisensi aslinya. **Boleh dibundel** dengan atribusi.
- Arena `lmarena-ai/leaderboard-dataset`: CC BY 4.0 (kartu HF, diperbarui 2026-12-24T04:11Z). **Boleh dibundel** dengan atribusi.
- Harga daftar vendor: fakta dari halaman resmi, dikutip dengan URL dan tanggal.

**Epoch Capabilities Index (24 Des 2026, CC BY 4.0)**, 10 teratas: GPT-Ada 177,25 (akses terbatas, 2026-12-21) · Claude Opus 5.6 174,70 · GPT-6.3 Astra 174,66 · Claude Fable 5.2 172,09 · GPT-6.2 Astra 171,04 · Gemini 4 Neon 170,89 · Gemini 4 Carbon 169,61 · GPT-6 Astra 169,43 · GPT-6.2 Sol 169,33 · Claude Sonnet 5.6 168,94. Terbuka teratas: Kimi K3.1 Pro 161,08 ("Open weights (restricted use)"), Tencent Hy4 160,29, DeepSeek V4.1 Flash 1017 158,75 ("unrestricted"). CI 95% asimetris: sekitar −3 s.d. −4,7 / +3,4 s.d. +5,5 poin untuk 10 teratas, dan ±2–2,5 poin untuk model di kisaran 156–161 (mis. Claude Haiku 5.5 [157,88; 162,42], GPT-6 Luna [154,96; 158,83]).

**Harga daftar per 1 juta token (input/output), dibaca 24 Des 2026:** GPT-6.3 Astra 8/40; GPT-6.2 Sol 2/10; GPT-6.1 Terra 1/5; GPT-6 Luna 0,10/0,50 (FACTS, R00); Claude Fable 5.2 8/40; Opus 5.6 4/20; Sonnet 5.6 2/10; Haiku 5.5 0,10/0,50 untuk prompt ≤ 100.000 token (platform.claude.com pricing); Gemini 4 Carbon 4/20; Neon 3/15; Helium 1,50/7,50 (ai.google.dev pricing, tier Standard baris pertama); DeepSeek V4.1-Flash-1214 (`deepseek-flash`) 0,15/0,60 off-peak, 0,30/1,20 peak; DeepSeek-V4-Pro-0813 0,66/1,98 off-peak (api-docs.deepseek.com).

### 5.2 Papan preferensi manusia

Arena teks style control, overall, terbit 2026-12-23: 434 model; #1 GPT-6.3 Astra (Max) 1552,14 ± 9,96 (5.305 suara); suara terbanyak di 25 teratas: Gemini 3.1 Pro Preview 131.016 dan Gemini 3.8 Flash (High) 124.009. Model baru dengan sedikit suara punya CI lebar (Astra ±9,96 vs Opus 4.6 (High) ±3,26 dengan 83.645 suara).

### 5.3 Praktik pelaporan industri (bersumber)

- **Setelan pengujian AA:** temperature 0 (non-reasoning) / 0,6 (reasoning, kecuali vendor menyarankan lain); output maksimum 16.384 token untuk non-reasoning; hingga 30 percobaan ulang saat error API; pass@1 dirata-rata atas repeat; token dari provider bila tersedia; biaya memakai laju cache hit terukur (metodologi AA).
- **Juri di indeks:** juri jawaban AA untuk HLE, AA-LCR, dan AA-Omniscience diganti dari GPT-4o (Agu '24), Qwen3 235B A22B 2507, dan Gemini 3 Flash Preview menjadi GPT-5.6 Luna (medium) di v4.1.1 (Agu–Sep 2026): skor bisa berubah karena juri berganti, bukan karena model.
- **Arena:** Bradley–Terry + fitur kontekstual, CI bentuk tertutup, reweighting untuk model dengan sedikit pertandingan (Arena-Rank); suara Battles in Direct dihitung sejak 12 Mei 2026.
- **Laporan pasangan (Miller 2024):** cantumkan selisih berpasangan, SE berpasangan, CI, dan korelasi skor antar-model; cantumkan jumlah klaster.
- **Epoch:** setiap run mencantumkan `stderr` dan tautan log Inspect publik (CSV `gpqa_diamond.csv`).

### 5.4 Aturan praktis (diberi label)

- *Aturan praktis:* pada akurasi 50–80%, n = 100 → ±9–10 poin; n = 1.000 → ±3 poin; n = 10.000 → ±1 poin (CI 95% Wald; turunan dari §2.6).
- *Aturan praktis:* untuk membedakan dua model yang selisihnya 1 poin butuh puluhan ribu soal; selisih < 2 poin di benchmark < 2.000 soal jangan dijadikan klaim.
- *Aturan praktis:* selisih Elo < ±20 di papan atas (≈ 52,9% vs 47,1%) praktis seri kecuali CI tidak tumpang-tindih.
- *Aturan praktis:* sebelum memercayai juri model, ukur kesepakatannya dengan ≥ 100 label manusia dan laporkan Cohen's kappa; tukar posisi untuk perbandingan berpasangan.
- *Aturan praktis:* untuk regresi aplikasi, mulailah dari 200–500 kasus berpasangan per kategori penting (MDE ±5–9 poin) dan tambah kasus dari kegagalan produksi.

## 6. Perkembangan terbaru 2025–2026

| Tanggal | Peristiwa | Sumber primer | Mengapa penting |
|---|---|---|---|
| 2025-01-23 | Humanity's Last Exam dirilis (arXiv 2501.14249); final 2.500 soal 2025-04-03 | lastexam.ai | benchmark "terakhir" untuk pengetahuan akademik |
| 2025-02-28 | FrontierMath versi privat 2025-02-28 dipakai Epoch (kemudian digantikan v2) | metadata Epoch | sumber data ECI |
| 2025-03-24 | ARC-AGI-2 dirilis; mencapai 80% ternormalisasi dalam 0,89 tahun | Epoch/arcprize.org | umur benchmark memendek |
| 2025-04-29 | "The Leaderboard Illusion" (arXiv 2504.20879) | arXiv | kritik uji privat di arena |
| 2025-05-28 | Needham dkk., evaluation awareness AUC 0,83 vs manusia 0,92 | arXiv 2505.23836 | angka eval perilaku bisa optimistis |
| 2025-09-19 | Schoen dkk. (OpenAI–Apollo): kesadaran evaluasi menurunkan tindakan terselubung secara kausal | arXiv 2509.15541 | dampak langsung ke validitas eval keselamatan |
| 2025-11-28 | Epoch "A Rosetta Stone for AI Benchmarks" (dasar ECI) | arXiv 2512.00193 | indeks tahan jenuh |
| 2025-12-18 | Arena-Rank dibuka (Apache-2.0); CI bentuk tertutup | arena.ai/blog/arena-rank | metodologi papan bisa direproduksi |
| 2026-01 | AA Intelligence Index v4.0: MMLU-Pro, LiveCodeBench, AIME 2025 dikeluarkan | metodologi AA | benchmark lama ditinggalkan |
| 2026-01-28 | LMArena berganti nama menjadi Arena (arena.ai); HLE terbit di Nature 649:1139–1146 | arena.ai blog; lastexam.ai | institusionalisasi evaluasi |
| 2026-02-23 | OpenAI berhenti melaporkan SWE-bench Verified (kontaminasi + 59,4% soal teraudit bermasalah), merekomendasikan SWE-bench Pro | openai.com | kasus "ditinggalkan" paling jelas |
| 2026-03 | Arena mulai eksperimen 10% sesi direct chat jadi battle; dihitung sejak 2026-05-12 dengan koreksi bias posisi dan organisasi | Arena leaderboard changelog | bias pemilih manusia dimodelkan |
| 2026-06-12 | FrontierMath v2: memperbaiki galat di 42% soal; 338 soal (295 + 43) | epoch.ai | pemberian versi karena label salah |
| 2026-07 | Penilaian awal bersama UK AISI/CAISI atas kemampuan siber Kimi K3 | nist.gov | evaluasi pihak ketiga atas model terbuka |
| 2026-09 | AA v4.2: GPQA Diamond dikeluarkan dari indeks | metodologi AA | GPQA jenuh (teratas 96,84% vs plafon 0,97) |
| 2026-09-22 | HLE-Diamond dirilis untuk saat model mendekati noise ceiling HLE | lastexam.ai | versi lanjutan sebelum jenuh |
| 2026-10 | AA v5.0: HLE → HLE-Diamond; 4 kategori × 25% (pada v5.1.1, 60% bobot berasal dari evaluasi bertanda privat) | metodologi AA | indeks bergeser ke evaluasi privat dan agentic |
| 2026-11 | AA v5.0.2: Terminal-Bench 4.0 → 4.1 (verifier lebih tahan reward hacking); METR menyatakan suite TH1.1 jenuh (FACTS M32) | metodologi AA; metr.org | reward hacking dan kejenuhan merambah benchmark agent |
| 2026-12 | AA v5.1/v5.1.1: CritPt v2 (Hard) → FrontierPhysics; Arena snapshot 23 Des menempatkan GPT-6.3 Astra (Max) #1; ECI 24 Des menempatkan GPT-Ada teratas | AA; HF Arena; Epoch | keadaan pada tanggal riset |

## 7. Spesifikasi lab interaktif

Semua lab memakai `SIM.ci`, `SIM.bt` (FOUNDATION-SPEC §3.2) dan RNG mulberry32 bersama. Angka uji di bawah dihitung dengan Python (`.work/scratch/riset-M40/stat/`); kunci sidecar disebut per lab.

### 7.1 `lab-interval` — Apakah Selisih Ini Nyata? (2D, kalkulator)

**Tujuan.** Pembaca memasukkan dua skor dan jumlah soal, memilih terpisah atau berpasangan, lalu mendapat interval dan putusan berkalimat tepat. *Yang harus disadari:* selisih < 1 poin pada beberapa ratus soal hampir selalu derau; berpasangan mempersempit interval; n kecil butuh Wilson.

**Kontrol.** Skor A (%) 0–100, langkah 0,1, default 71,2 · Skor B (%) default 70,4 · n soal 10–100.000 (slider log), default 500 · Mode: `terpisah` | `berpasangan (korelasi)` dengan ρ 0–0,95 default 0,5 | `berpasangan (hitungan)` dengan b = A-saja, c = B-saja · tingkat kepercayaan 90/95/99% (default 95) · MDE target δ (poin) default 1 · Preset: "Pertanyaan pemandu", "GPQA Diamond dua teratas (Epoch)", "n kecil (20 soal)".

**Algoritma.**
```
z = invNormal(1 - (1-conf)/2)
seA = sqrt(pA(1-pA)/n); seB = sqrt(pB(1-pB)/n)
if mode == terpisah:      se = sqrt(seA² + seB²); d = pA - pB
if mode == korelasi:      se = sqrt(seA² + seB² - 2·rho·seA·seB); d = pA - pB
if mode == hitungan:      d = (b - c)/n; varD = ((b + c)/n - d²)·n/(n-1); se = sqrt(varD/n)
                          pMcNemar = 2·min(BinomCDF(min(b,c); b+c; 0,5), 0,5) (dibatasi ≤ 1)
CI = [d - z·se, d + z·se];  zstat = d/se;  p = 2(1 - Φ(|zstat|))
untuk tiap skor tunggal: tampilkan Wald dan Wilson; bila n < 100 atau p ∈ {0,1}: pakai Wilson + peringatan
nPerlu(δ) = ceil((z_{α/2} + z_{0,8})² · varSelisih / δ²), varSelisih = pA(1-pA)+pB(1-pB) [- 2ρ√(..)]
```
**Kalimat putusan (normatif).** CI memuat 0 → "Belum bisa dibedakan dari derau: interval selisih [lo; hi] poin memuat nol. Untuk mendeteksi selisih sebesar δ dengan power 80% dibutuhkan ±N soal." CI tidak memuat 0 → "Selisih kemungkinan nyata pada tingkat 95% untuk benchmark ini dan harness ini. Ini bukan bukti bahwa A lebih baik untuk aplikasimu." Jangan pernah menulis "A lebih baik" tanpa kualifikasi.

**Visual.** Dua batang interval horizontal (A, B) di atas sumbu skor; di bawahnya interval selisih dengan garis nol merah; panel teks putusan; mini-grafik "n yang dibutuhkan vs δ".

**Vektor uji** (kunci sidecar `vektor_uji_statistik`):
| Input | Keluaran |
|---|---|
| 71,2 / 70,4, n 500, terpisah | SE 0,02876; z 0,278; p 0,781; CI [−4,84; +6,44] poin → derau |
| 71,2 / 70,4, n 2.000, terpisah | SE 0,01438; z 0,556; p 0,578; CI [−2,02; +3,62] → derau |
| 71,2 / 70,4, n 500, korelasi ρ 0,5 | SE 0,020334; z 0,393; p 0,694; CI [−3,19; +4,79] → derau |
| hitungan n 10.000, b 440, c 360 | d 0,0080; SE 0,00283; CI [+0,25; +1,35]; p 0,005; McNemar 0,005 → nyata |
| hitungan n 500, b 22, c 18 | SE 0,01266; CI [−1,68; +3,28]; McNemar 0,636 → derau |
| GPQA Diamond 96,84 / 96,78, n 198, terpisah | SE 0,017662; z 0,034; p 0,973; CI [−3,40; +3,52] |
| skor 25%, n 20 | Wald [0,060; 0,440]; Wilson [0,112; 0,469] (peringatan n kecil) |
| nPerlu: p 0,70, δ 1 / 2 / 5 poin | terpisah 32.644 / 8.077 / 1.248; ρ 0,5: 16.323 / 4.040 / 625 |

**Kasus tepi.** Skor 0% atau 100% → SE Wald = 0: tampilkan Wilson dan pesan; b + c = 0 → p McNemar = 1, CI selisih = [0; 0] dengan pesan "tidak ada soal diskordan"; ρ terlalu besar sehingga varians < 0 (mungkin bila pA ≠ pB jauh) → batasi ρ ≤ min(1, …) dan beri pesan; n < 30 → peringatan Bowyer dkk. 2025.

### 7.2 `lab-arena` — Simulator Arena (2D, simulasi)

**Tujuan.** Lima model fiktif ("Model A–E") dengan kekuatan tersembunyi θ = [1,0; 0,9; 0,8; 0,4; 0,0]; suara disimulasikan; skor Bradley–Terry dan interval bootstrap diperbarui. *Yang harus disadari:* peringkat atas sering tumpang-tindih; bias posisi dengan urutan acak tidak membalik peringkat tetapi menyusutkan selisih; Elo online bergantung urutan.

**Kontrol.** Jumlah suara N 50–20.000 (default 2.000) · bias posisi pemilih b_pos 0–1,5 logit (default 0) · seed (default 42) · B bootstrap 50–200 (default 100) · tombol "bandingkan Elo online" dengan K 4–32 · panel kanan statis "papan nyata" (sidecar `snapshot_arena_teks`, 12 teratas dengan CI dan rank UB).

**Algoritma (normatif, agar paritas JS–Python).**
```
r = mulberry32(seed)
untuk v = 1..N:
  i = floor(r.u()·K); j = floor(r.u()·(K-1)); if j >= i: j += 1      # i = kiri
  pA = σ(θ[i] - θ[j] + b_pos)
  if r.u() < pA: suara (i menang, j kalah) else (j menang, i kalah)
fitBT(suara): W[i] = jumlah menang (0 → 0,5); N[i][j] = jumlah laga
  p = 1 (K); ulang 300×: p_i ← W_i / Σ_{j≠i, N_ij>0} N_ij/(p_i+p_j); normalisasi geometris (rata-rata log p = 0)
  θ = log p ;  Elo = 1000 + 173,7178·(θ - θ[E])
bootstrap: r2 = mulberry32(seed+1); ulang B×: ambil N suara dengan pengembalian, idx = floor(r2.u()·N); fitBT
  CI θ_i = [urut(θ_i)[floor(0,025(B-1))], urut(θ_i)[ceil(0,975(B-1))]]; peringkat = 1 + #{k: θ_k > θ_i}; CI peringkat sama
Elo online: R = 1000 (K); untuk tiap suara (w,l): E = 1/(1+10^((R_l-R_w)/400)); R_w += K(1-E); R_l -= K(1-E)
```
**Visual.** Forest plot (titik + CI) dalam satuan Elo; batang rentang peringkat; heatmap tingkat menang empiris; garis θ sebenarnya (putus-putus) agar pembaca melihat bias/derau.

**Vektor uji** (sidecar `vektor_uji_arena`; θ disajikan dengan rata-rata 0):
| Kasus | Menang per model | θ MLE | Elo (E = 1000) | CI peringkat (B = 100, seed+1) |
|---|---|---|---|---|
| N 200, b 0, seed 42 | [45, 47, 50, 37, 21] | [0,4924; 0,2892; 0,2370; −0,2847; −0,7338] | [1213,0; 1177,7; 1168,7; 1078,0; 1000] | [(1,3), (1,4), (1,3), (3,5), (4,5)] |
| N 2.000, b 0, seed 42 | [480, 476, 447, 341, 256] | [0,3814; 0,2828; 0,2488; −0,2699; −0,6430] | [1178,0; 1160,8; 1154,9; 1064,8; 1000] | [(1,2), (1,3), (1,3), (4,4), (5,5)] |
| N 20.000, b 0, seed 42 | [4969, 4640, 4442, 3438, 2511] | [0,4071; 0,2896; 0,1811; −0,2416; −0,6362] | [1181,2; 1160,8; 1142,0; 1068,5; 1000] | (tanpa bootstrap) |
| N 2.000, b 0,8, seed 42 | [465, 462, 435, 364, 274] | [0,3116; 0,2216; 0,1936; −0,1709; −0,5559] | [1150,7; 1135,1; 1130,2; 1066,9; 1000] | [(1,3), (1,3), (1,3), (4,4), (5,5)] |
Tambahan: mulberry32(42) tiga uniform pertama 0,6011037519; 0,448290559; 0,8524657935. Elo online K = 4 pada suara N 2.000: [1023,2; 1045,8; 1077,4; 975,0; 878,6]; urutan dibalik: [1091,7; 1052,3; 1038,1; 944,4; 873,6] (urutan tiga teratas berubah). CI θ untuk N 2.000: A [0,2749; 0,5161], B [0,1692; 0,3921], C [0,1370; 0,3395].

**Kasus tepi.** Model tanpa kemenangan → aturan W = 0,5; graf pertandingan tidak terhubung (N sangat kecil) → peringatan "skor tak terdefinisi untuk komponen terpisah"; N > 20.000 → matikan bootstrap otomatis (biaya). Teks wajib: "θ sebenarnya diketahui hanya karena ini simulasi".

### 7.3 `lab-kejenuhan` — Umur Sebuah Benchmark (2D, aset nyata)

**Tujuan.** Skor teratas terhadap waktu untuk 12 seri benchmark dari rilis sampai jenuh atau diganti. *Yang harus disadari:* umur memendek dari tahun ke bulan; plafon derau; benchmark diberi versi.

**Data.** Sidecar `deret_kejenuhan` (titik running max per tanggal rilis model; sumber per titik; Epoch CC BY 4.0, titik dari sumber luar tetap diberi atribusi sumber aslinya) dan `umur_benchmark`. Penanda peristiwa: SWE-bench Verified ditinggalkan OpenAI (2026-02-23); FrontierMath v2 (2026-06-12); HLE-Diamond (2026-09-22); GPQA Diamond keluar dari Indeks AA (v4.2, Sep 2026).

**Kontrol.** Pilih benchmark (multi, default: HellaSwag, MMLU, GSM8K, GPQA Diamond, ARC-AGI-2, HLE) · sumbu x: tanggal kalender | tahun sejak rilis benchmark · normalisasi (skor − acak)/(plafon − acak) on/off · garis ambang 80%/90% · tampilkan baseline acak dan plafon.

**Algoritma.** `norm = (s - acak)/(plafon - acak)`; `umur(ambang) = (tanggal titik pertama dengan norm ≥ ambang − tanggal rilis benchmark)/365,25`, dipotong ke 0 bila titik sebelum rilis; tampilkan "belum" bila tidak ada.

**Visual.** Garis tangga per benchmark (warna konsisten), titik dengan tooltip (model, skor, tanggal, sumber); di bawahnya diagram batang horizontal "umur ke 80%" diurutkan menurut tahun rilis benchmark.

**Vektor uji.** GPQA Diamond ambang 80% = 0,826 → umur 1,34 tahun (gemini-2.5-pro-exp-03-25, 0,8384); MMLU titik 0,864 → norm 0,8187 → umur 2,51; HLE teratas 0,548 → norm 0,5252 → "belum"; ARC-AGI-2 teratas 0,9583 → norm 0,9729; OTIS Mock AIME → 0,32 tahun; ARC-AGI-1 → 6,05 tahun; FrontierMath T1–3 v2 → 0 (titik sebelum rilis versi).

**Kasus tepi.** Seri dengan satu titik; tanggal model sebelum tanggal rilis benchmark (dievaluasi belakangan); plafon < 1 (GPQA 0,97, ARC 0,985, FrontierMath v2 0,95) harus terlihat sebagai garis putus-putus.

### 7.4 `lab-kapabilitas-biaya-3d` — Kapabilitas × Biaya × Waktu (3D, aset nyata)

**Tujuan.** Titik model di ruang 3D: x = ECI (indeks kapabilitas), y = log₁₀ harga campuran (USD per 1 juta token, input:output 3:1), z = tanggal rilis; warna: bobot tertutup / terbuka / lainnya (akses terbatas, tak diketahui). *Yang harus disadari:* "model terbaik" bergantung sumbu; garis depan Pareto lebih berguna daripada satu peringkat; harga per token ≠ biaya per tugas.

**Data.** Sidecar `snapshot_kapabilitas_biaya`: 13 model dengan harga terverifikasi + 9 model tanpa harga (hanya tampil pada bidang ECI–waktu, misalnya GPT-Ada dan Kimi K3.1 Pro). Label sumber di layar: "ECI: Epoch AI (CC BY 4.0), 24 Des 2026; harga: halaman resmi vendor, 24 Des 2026".

**Kontrol.** Rotasi/zoom (V3) · proyeksi cepat: ECI–harga (2D, tampilkan garis Pareto), ECI–waktu, harga–waktu · toggle "tampilkan model tanpa harga" · toggle CI ECI (batang galat sumbu x) · klik titik → kartu: ECI [CI], harga input/output, tanggal, akses, URL harga.

**Algoritma.** `harga_campuran = (3·in + out)/4`; Pareto 2D (maksimalkan ECI, minimalkan harga): titik i didominasi bila ∃ j dengan ECI_j ≥ ECI_i dan harga_j ≤ harga_i, salah satunya tegas.

**Visual.** `V3.points` dengan ukuran tetap, warna kelompok, label nama di hover; bidang bantu tipis di z = tanggal terbaru; garis Pareto di proyeksi 2D.

**Vektor uji.** Harga campuran: GPT-6.3 Astra 16,00; Claude Opus 5.6 8,00; Claude Fable 5.2 16,00; Gemini 4 Neon 6,00; GPT-6.2 Sol 4,00; GPT-6.1 Terra 2,00; Claude Haiku 5.5 0,20; GPT-6 Luna 0,20; DeepSeek V4.1 Flash 1017 0,2625; DeepSeek V4 Pro 0813 0,99. **Himpunan Pareto** = {Claude Opus 5.6, Gemini 4 Neon, GPT-6.2 Sol, GPT-6.1 Terra, Claude Haiku 5.5}. Contoh didominasi: GPT-6.3 Astra oleh Opus 5.6 (174,66 < 174,70; 16 > 8); Claude Sonnet 5.6 (168,94; 4) oleh GPT-6.2 Sol (169,33; 4); GPT-6 Luna (156,86; 0,20) oleh Haiku 5.5 (160,05; 0,20).

**Kasus tepi.** Model tanpa harga tidak boleh ikut perhitungan Pareto; harga bertingkat (Haiku 5.5 > 100 ribu token: 0,50/2,50; DeepSeek peak/off-peak) ditampilkan di kartu sebagai catatan; ECI GPT-Ada berlabel "akses terbatas"; ECI "DeepSeek V4.1 Flash 1017" diukur pada versi 1017, padahal alias `deepseek-flash` kini dilayani DeepSeek-V4.1-Flash-1214 (nama lama dipensiunkan dan ditagih harga Flash; api-docs.deepseek.com, 24 Des 2026), jadi titik ini diberi label "harga versi pengganti". Kotak teks wajib: "Di Artificial Analysis, biaya per tugas Astra (max) $8,71 lebih rendah dari Opus 5.6 (max) $11,54 walau harga per tokennya dua kali: token per tugas menentukan" (prosa, tanpa membundel data AA).

### 7.5 `lab-bias-juri` — Bias Juri Model (2D, simulasi)

**Tujuan.** Juri simulasi dengan bias posisi dan bias terhadap keluarga sendiri; lihat tingkat kemenangan terdistorsi, lalu efek menukar posisi dan memakai panel juri. *Yang harus disadari:* tukar posisi menghapus bias posisi tetapi tidak bias diri; panel lintas keluarga menetralkan bias diri; juri yang tidak sempurna pun menggeser angka dari kebenaran.

**Kontrol.** q = peluang X benar-benar lebih baik (0–1, default 0,5) · s = ketajaman juri (0–4, default 2) · b_pos (0–2, default 1) · b_diri (0–2, default 0,5) · keluarga juri: X | Y | netral (default X) · mode: `acak` | `X selalu pertama` | `tukar posisi` | `panel 3 juri` · M pasangan (100–5.000, default 1.000) · seed (default 7).

**Algoritma.**
```
logit(y, u, k) = s·y + b_pos·u + b_diri·k      # y=+1 bila X lebih baik; u=+1 bila X pertama; k=+1 bila juri keluarga X, -1 bila keluarga Y, 0 netral
MC per pasangan (tepat 3 uniform pada mode acak): Xlebih = r.u() < q; Xpertama = r.u() < 0,5; pilihX = r.u() < σ(logit)
mode tukar: dua penilaian (X pertama lalu X kedua), masing-masing satu uniform; menang bila konsisten, selain itu 0,5
mode panel: juri (k=+1), (k=-1), (k=0), masing-masing urutan acak; mayoritas
analitik (acak): q·[½σ(s+b+c)+½σ(s-b+c)] + (1-q)·[½σ(-s+b+c)+½σ(-s-b+c)],  c = b_diri·k
acuan juri tanpa bias: q·σ(s) + (1-q)·σ(-s)
```
**Visual.** Batang "tingkat menang X terukur" vs garis "q" dan garis "acuan juri tanpa bias"; tabel kecil empat mode berdampingan; CI Wilson untuk hasil MC.

**Vektor uji** (sidecar `vektor_uji_bias_juri`):
| q | s | b_pos | b_diri (juri keluarga X) | acak | X selalu pertama | tukar posisi | panel 3 juri |
|---|---|---|---|---|---|---|---|
| 0,5 | 2 | 1 | 0 | 0,5000 | 0,6108 | 0,5000 | — |
| 0,5 | 2 | 1 | 0,5 | 0,5604 | 0,6741 | 0,5604 | 0,5000 |
| 0,5 | 2 | 0 | 0,5 | 0,5533 | 0,5533 | 0,5533 | — |
| 0,6 | 2 | 1 | 0 | 0,5684 | 0,6791 | 0,5684 | — |
| 0,6 | 2 | 1 | 1,0 | 0,6827 | 0,7892 | 0,6827 | 0,5851 |
Acuan juri tanpa bias: q 0,5 → 0,5000; q 0,6, s 2 → 0,5762. MC (mode acak, q 0,5, s 2, b_pos 1, b_diri 0,5, M 20.000, seed 7) = 0,5594.

**Kasus tepi.** s = 0 (juri acak) → semua mode memberi 0,5 + efek bias saja; b_pos = b_diri = 0 → semua mode = acuan; q = 1 → batas atas σ(s) ditampilkan sebagai "akurasi juri".

## 8. Spesifikasi gambar, diagram & storyboard video

Semua digambar ulang sebagai SVG; tidak ada gambar paper yang disalin. Spesifikasi modul tidak meminta kandidat video buatan sendiri (`videos: []`), jadi tidak ada storyboard.

**G1 — Taksonomi evaluasi.** Matriks 3 × 3: baris = siapa yang menilai (program · model juri · manusia), kolom = bentuk keluaran (tertutup/pilihan ganda · terbuka/teks bebas · tugas agentic di lingkungan). Isi sel: [program × tertutup] "pilihan ganda via logprob, exact match"; [program × terbuka] "BLEU (M09), ROUGE, pass@k kode, jawaban matematika terverifikasi"; [program × agentic] "tes unit SWE-bench, Terminal-Bench (M32)"; [juri × tertutup] "jarang dibutuhkan"; [juri × terbuka] "rubrik, MT-Bench, AlpacaEval LC"; [juri × agentic] "rubrik trajektori, GDP.pdf"; [manusia × tertutup] "anotasi label"; [manusia × terbuka] "rating ahli, Arena"; [manusia × agentic] "baseline waktu manusia (METR, M32)". Panah samping di kanan: "biaya ↑, kedekatan ke pemakaian nyata ↑, reprodusibilitas ↓". Perplexity ditaruh di luar matriks sebagai "metrik intrinsik (M03)". Tanpa angka bersumber.

**G2 — Siklus hidup benchmark.** Garis waktu melingkar lima fase: Lahir → Dikejar → Jenuh → Diberi versi → Ditinggalkan (panah balik ke "Lahir" untuk benchmark pengganti). Di tiap fase satu contoh bertanggal: Lahir "GPQA, 20 Nov 2023, GPT-4 39%"; Dikejar "laporan teknis tiap rilis"; Jenuh "GPQA Diamond 96,84% vs plafon 0,97 (Epoch, 2026-11-17)"; Diberi versi "HLE → HLE-Diamond (22 Sep 2026); FrontierMath v2 (12 Jun 2026)"; Ditinggalkan "SWE-bench Verified oleh OpenAI (23 Feb 2026)". Panel bawah: batang horizontal umur-ke-80% dari tabel §2.3 (HellaSwag 3,53 · MMLU 2,51 · GSM8K 1,38 · GPQA 1,34 · SWE-bench Verified 1,67 · ARC-AGI-2 0,89 · OTIS AIME 0,32 tahun) dengan ARC-AGI-1 6,05 diberi catatan "dirancang tahan LLM". Sumber: "data Epoch AI (CC BY 4.0), dihitung kursus".

**G3 — Jalur kontaminasi.** Diagram alir kiri → kanan. Sumber: kotak "soal + kunci benchmark publik". Lima jalur berwarna: (1) web/forum/GitHub → crawl; (2) parafrasa/terjemahan (panah melewati filter dedup dengan label "lolos dedup n-gram"); (3) model lama membangkitkan data sintetis; (4) repositori/lingkungan RL yang sama (contoh SWE-bench); (5) log API saat evaluasi + pemilihan berulang pada set uji. Semua menuju "data training" → "skor terinflasi". Di bawah tiap jalur, perisai pertahanan: canary GUID (→ M15), set privat/held-out, benchmark live (LiveBench, Arena), versi baru, uji deteksi (guided instruction, exchangeability). Kotak bukti: "GSM1k: turun hingga 8%"; "OpenAI: GPT-5.2 menyelesaikan 31 tugas 'almost impossible' di SWE-bench Verified". Kotak terpisah "evaluation awareness": model mengenali evaluasi (AUC 0,83 vs manusia 0,92) → perilaku berbeda.

**G4 — Interval kepercayaan dan perbandingan berpasangan.** Panel kiri: dua batang CI horizontal A 71,2 [67,2; 75,2] dan B 70,4 [66,4; 74,4] (n = 500, ±3,97 dan ±4,00 poin) yang tumpang-tindih. Panel tengah: interval selisih tak berpasangan [−4,84; +6,44] dan berpasangan (ρ 0,5) [−3,19; +4,79], keduanya memuat nol (garis merah). Panel kanan: tabel 2 × 2 soal (keduanya benar · A-saja · B-saja · keduanya salah) dengan catatan "hanya sel diskordan yang menentukan uji McNemar". Bawah: rumus \(\mathrm{Var}(A-B)=\mathrm{Var}A+\mathrm{Var}B-2\mathrm{Cov}\).

**G5 — Skor yang sama dengan harness berbeda.** Grafik batang berkelompok: 8 model × 3 implementasi MMLU (HELM, harness EleutherAI commit e47e01b, kode asli) dari blog HF 23 Jun 2023 (sidecar `g5_mmlu_tiga_implementasi`), sorot LLaMA-65B 0,637/0,488/0,636 dan pertukaran urutan: di harness EleutherAI falcon-40b (0,527) menyalip llama-65b (0,488), dan gpt-neox-20b vs falcon-7b bertukar tempat (HELM 0,256 < 0,278; kode asli 0,262 > 0,254). Jangan menyorot gpt-neox-20b vs llama-7b: llama-7b di atas gpt-neox-20b di ketiga implementasi. Panel kecil kanan: ARC-AGI-3 Opus 5.6 Standard 86,6% vs Provider Adapter 100%; rentang SWE-bench Verified Claude Sonnet 4 57,0–74,8% di 9 harness. Judul: "Skor = model × harness × prompt × effort". Sumber: "diadaptasi dari Fourrier dkk. (HF, 2023), arcprize.org, swe-bench leaderboards".

**G6 — Alur membangun evaluasi sendiri.** Tujuh kotak berurutan (§2.10): Definisikan keberhasilan → Kumpulkan kasus → Pisahkan dev/held-out → Pilih grader (program → juri → manusia) → Rencanakan n (MDE) → Bandingkan berpasangan (CI, McNemar) → Gerbang regresi & pemantauan (→ M46). Panah balik dari "kegagalan produksi" ke "Kumpulkan kasus". Sisipan kartu laporan contoh (§2.10). Ikon kecil "kalibrasi juri: kappa pada ≥ 100 label".

## 9. Kesalahan umum, miskonsepsi & tips debugging

### 9.1 Lima miskonsepsi wajib
1. **"Skor benchmark lebih tinggi berarti lebih baik untuk aplikasiku."** Benchmark adalah sampel soal pembuatnya, dalam bahasa dan format pembuatnya, dengan harness pembuatnya. Global-MMLU: 28% soal MMLU butuh pengetahuan budaya tertentu. Ukur pada kasus aplikasi sendiri (`s-eval-sendiri`).
2. **"Selisih 0,5 poin berarti model itu lebih baik."** Pada 500 soal, CI selisih ±5,6 poin (tak berpasangan) atau ±4,0 (berpasangan ρ 0,5). Selisih 0,8 poin baru signifikan pada ±10.000 soal berpasangan (dengan ±8% soal diskordan, contoh §2.6).
3. **"Benchmark publik tidak mungkin ada di data training."** Justru yang publik paling mungkin bocor: GSM1k (turun hingga 8%), audit OpenAI atas SWE-bench Verified, parafrasa yang lolos dedup (M15).
4. **"Juri model objektif."** Konsistensi posisi GPT-4 hanya 65% (MT-Bench); juri lemah tertipu jawaban yang dipanjangkan 91,3% kasus; ada bias memihak diri. Objektivitas datang dari desain evaluasi.
5. **"Skor hanya bergantung pada model."** LLaMA-65B MMLU 0,637 vs 0,488 hanya karena harness; ARC-AGI-3 86,6% vs 100% karena harness; effort none vs max mengubah ARC-AGI-2 GPT-6 Luna dari 0,0% ke 59,3%.

### 9.2 Miskonsepsi tambahan
- "`acc_stderr` = interval kepercayaan." Itu SE; CI 95% ≈ ±1,96 × SE, dan untuk n kecil pakai Wilson.
- "Nomor 1 di Arena = model terbaik." Rank UB snapshot 23 Des 2026 menunjukkan #2–#4 seri secara statistik; populasi pemilih dan gaya ikut menentukan.
- "Temperature 0 menjamin hasil sama." API frontier mengabaikan atau menolak temperature (FACTS, R26) dan inferensi batch bisa nondeterministik; ukur variansi dengan repeat.
- "Perplexity bisa dibandingkan lintas model." Hanya bila tokenizer sama (M03); bahkan dengan tokenizer sama, perplexity dan akurasi tugas bisa tidak sepakat (4-gram vs 3-gram, §4.7).
- "Indeks gabungan itu netral." Bobot dan komponen adalah keputusan editorial yang berubah tiap versi (15 versi AA sejak Agustus 2025).
- "Model ber-skor tinggi di eval keselamatan pasti aman." Evaluation awareness membuat skor perilaku bisa optimistis.

### 9.3 Tips debugging evaluasi
1. **Simpan per soal** (`log_samples=True`) dan cek 20 contoh secara manual sebelum percaya rata-rata.
2. **Periksa ekstraksi jawaban**: banyak "salah" sebenarnya gagal parse (huruf tidak ditemukan, jawaban terpotong `max_tokens`). Hitung laju gagal parse terpisah.
3. **Periksa chat template dan few-shot**: `apply_chat_template`, `fewshot_as_multiturn` (default True di lm-eval 0.4.13), system prompt. Bandingkan `prompt_hash` antar-run.
4. **Ukur variansi run**: jalankan dua kali dengan seed berbeda; bila selisih antar-run sebesar selisih antar-model, tambah repeat (K).
5. **Jangan pakai `limit`** untuk angka yang dilaporkan.
6. **Klaster**: bila soal berkelompok (per dokumen, per repositori), hitung SE klaster.
7. **Stratifikasi**: laporkan per kategori; rata-rata bisa menyembunyikan regresi besar di satu kategori.
8. **Juri**: tukar posisi, catat tingkat inkonsistensi; ukur kesepakatan dengan label manusia; jangan pakai juri dari keluarga yang sama dengan model yang dinilai bila bisa dihindari.
9. **Dokumentasikan versi**: benchmark, harness (commit), model (ID snapshot), effort, tanggal.
10. **Antrean torch di mesin ini**: proses yang mengimpor torch menunggu slot (`[antrean] menunggu slot torch`, FACTS); jalankan lm-eval dengan `-u` dan batas waktu longgar.

## 10. Bank soal kuis

1. Benchmark 400 soal, model menjawab benar 80%. Berapa kira-kira CI 95% Wald?
   - A. ±2,0 poin · B. ±3,9 poin · C. ±8,0 poin · D. ±0,4 poin
   - Jawaban: **1** (B). SE = √(0,8·0,2/400) = 0,02; 1,96 × 0,02 = 0,039.
2. A = 71,2 dan B = 70,4 pada 500 soal yang sama, tanpa data per soal (anggap tak berpasangan). Kesimpulan yang tepat?
   - A. A lebih baik · B. B lebih baik · C. Belum bisa dibedakan dari derau (p ≈ 0,78) · D. Selisihnya 0,8 poin jadi pasti nyata
   - Jawaban: **2** (C). SE selisih 0,0288, z 0,28.
3. Mengapa perbandingan berpasangan biasanya menghasilkan SE lebih kecil?
   - A. Karena n menjadi dua kali · B. Karena skor dua model pada soal yang sama berkorelasi positif sehingga 2·Cov dikurangkan · C. Karena memakai bootstrap · D. Karena mengabaikan soal yang sulit
   - Jawaban: **1** (B). Var(A−B) = Var A + Var B − 2 Cov(A, B).
4. Untuk memperkecil lebar CI menjadi setengahnya, jumlah soal harus dikali…
   - A. 2 · B. 4 · C. √2 · D. 8
   - Jawaban: **1** (B). SE ∝ 1/√n.
5. Bradley–Terry dengan θ_A − θ_B = ln 3. Berapa P(A ≻ B)?
   - A. 0,50 · B. 0,67 · C. 0,75 · D. 0,90
   - Jawaban: **2** (C). σ(ln 3) = 3/(3+1).
6. Selisih rating Elo 400 poin berarti peluang menang…
   - A. 0,64 · B. 0,76 · C. 0,91 · D. 0,99
   - Jawaban: **2** (C). 1/(1+10⁻¹) = 0,909 (peluang 10:1).
7. Mengapa papan arena modern memakai MLE Bradley–Terry, bukan Elo online?
   - A. Elo online tidak bisa dihitung · B. Elo online bergantung urutan suara; MLE memakai semua suara sekaligus dan memberi CI · C. Bradley–Terry selalu memberi angka lebih besar · D. Elo hanya untuk catur
   - Jawaban: **1** (B). Simulasi §2.8: urutan dibalik mengubah peringkat tiga teratas.
8. Juri model punya bias posisi dan bias memihak keluarganya sendiri. Anda menukar posisi tiap pasangan. Apa yang tersisa?
   - A. Tidak ada bias · B. Bias memihak diri tetap ada; perlu panel juri lintas keluarga · C. Bias posisi berlipat · D. Hanya bias panjang yang hilang
   - Jawaban: **1** (B). Model §2.7: tukar posisi 0,5604 = sama dengan urutan acak.
9. GSM1k menulis soal baru bergaya GSM8K. Apa temuan yang relevan?
   - A. Semua model naik · B. Beberapa keluarga model turun hingga 8%, tanda overfitting/kontaminasi · C. Tidak ada perbedaan · D. GSM8K lebih sulit
   - Jawaban: **1** (B).
10. Model frontier dapat membedakan transkrip evaluasi vs deployment (AUC 0,83). Implikasi terpenting?
    - A. Evaluasi tidak berguna · B. Hasil eval perilaku/keselamatan bisa terlalu optimistis karena model berperilaku berbeda saat merasa diuji · C. Model pasti berbohong · D. AUC 0,83 berarti model sempurna
    - Jawaban: **1** (B).
11. LLaMA-65B mendapat 0,637 di MMLU versi HELM dan 0,488 di harness lain pada data yang sama. Penjelasan paling tepat?
    - A. Bobot model berbeda · B. Template prompt, cara menilai jawaban, dan ekstraksi berbeda antar-harness · C. Dataset bocor · D. Salah ketik
    - Jawaban: **1** (B).
12. Model X: ECI 169,3, harga campuran $4; model Y: ECI 168,9, harga $4; model Z: ECI 174,7, harga $8. Mana yang **tidak** di garis depan Pareto (ECI tinggi, harga rendah)?
    - A. X · B. Y · C. Z · D. Semua di garis depan
    - Jawaban: **1** (B). Y didominasi X (ECI lebih tinggi, harga sama).
13. Anda ingin memakai IndoCulture untuk evaluasi produk komersial. Apa yang harus diperhatikan?
    - A. Tidak ada · B. Lisensinya CC BY-NC-SA 4.0 (non-komersial) · C. Lisensinya MIT · D. Dataset tidak tersedia
    - Jawaban: **1** (B).

Catatan builder (verifikator): 10 dari 13 kunci jawaban di atas berada di indeks 1 (B). Acak urutan opsi saat membangun kuis dan sesuaikan indeks jawabannya, supaya kuis modul tentang bias posisi tidak punya bias posisi sendiri.

## 11. Latihan & rancangan kode pendamping

### 11.1 Latihan praktik
1. **Uji berpasangan pada harness nyata.** Jalankan `code/harness_contoh.py` (lm-eval pada 20 soal Indonesia). Dari `per_item`, hitung selisih prompt A vs B, SE berpasangan, CI, dan McNemar eksak. Lalu perbanyak soal menjadi 200 (tulis sendiri) dan lihat CI menyempit. Pertanyaan refleksi: berapa soal yang dibutuhkan untuk mendeteksi selisih 5 poin?
2. **Kalibrasi juri.** Ambil 60 pasangan jawaban (dari model lokal kecil atau tulisan sendiri), beri label manusia (A/B/seri), lalu nilai dengan juri model dua kali (urutan ditukar). Hitung konsistensi posisi, kesepakatan juri–manusia, dan Cohen's kappa. (API juri berbayar → `[tidak dijalankan]` di kursus; pembaca menjalankan sendiri.)
3. **Arena mini dari data nyata.** Dengan dataset preferensi publik (periksa lisensi kartu dataset dulu), fit Bradley–Terry memakai `code/bradley_terry.py`, bandingkan CI bootstrap dengan CI Fisher, dan hitung rank UB.

### 11.2 Rancangan berkas
| Berkas | Tujuan | Antarmuka | Tingkat verifikasi | Keluaran yang diharapkan |
|---|---|---|---|---|
| `project/llm_mini/eval.py` (pemilik M40) | perplexity, akurasi pilihan ganda via logprob, interval kepercayaan, perbandingan berpasangan | `perplexity(logprob_fn, ids) -> float`; `mc_accuracy(logprob_fn, items) -> (acc, per_item)` dengan `item = {"opsi": [[ids]], "target": int}` dan skor = Σ log p seluruh kalimat; `wald_ci(k, n, conf=0.95)`, `wilson_ci(k, n, conf=0.95)`; `paired_diff(a, b) -> dict(diff, se, ci, p_norm, b, c, p_mcnemar)`; `sample_size(p, delta, rho=0.0, alpha=0.05, power=0.8) -> int`; `bootstrap_ci(values, B, seed)` memakai `rng.Rng`; adaptor `logprob_fn` untuk `GPT` (M13), n-gram, dan oracle Bahasa Mini | `[dijalankan]` pada oracle + n-gram Bahasa Mini; `[smoke]` pada GPT mini acak (PPL ≈ ukuran vocab) | angka §4.7: PPL oracle 2,9276 (lantai 2,921149), akurasi 2/3/4-gram 0,3077/0,3974/0,3718, McNemar 4 vs 3 p = 0,7905; GPT acak PPL di kisaran ukuran vocab (88–91) |
| `code/statistik_eval.py` | rumus vs simulasi | fungsi §4.5 + simulasi cakupan | `[dijalankan]` | tabel §2.6; cakupan Wald 0,9514 (n 100) dan 0,8756 vs Wilson 0,9576 (n 20) |
| `code/bradley_terry.py` | BT MLE, Fisher SE, bootstrap, Elo online | `fit_bt`, `fisher_se`, `bootstrap`, `online_elo`, `simulate_votes` (mulberry32) | `[dijalankan]` | vektor uji §7.2 dan contoh tiga model §2.8 |
| `code/harness_contoh.py` | lm-eval `simple_evaluate` pada tugas mungil | YAML lokal + `TaskManager(include_path)` | `[dijalankan]` (25,3 detik; butuh SmolLM2-135M di cache HF) | acc 0,25 ± 0,0993 dan 0,20 ± 0,0918 (§4.2) |

Catatan untuk `eval.py`: model mini kursus **tidak dilatih** oleh agent (kebijakan kode), jadi contoh angka nyata memakai oracle dan n-gram Bahasa Mini (non-neural). Pembaca yang melatih model sendiri (M13) cukup mengganti `logprob_fn`. Format aliran evaluasi perplexity harus sama dengan training: kalimat disambung `</s>` tanpa `<s>` (FOUNDATION-SPEC §4).

## 12. Video YouTube terverifikasi

Semua lolos `node tools/yt-verify.mjs` pada 24 Des 2026 (`ok: true`, playable). Video Stanford Online **tidak bisa di-embed** (`embeddable: false`) → tautan keluar. Dua kandidat lain yang lolos verifikasi tetapi tidak dipilih: `j-6wbLDJzak` (kanal "AI Today", ringkasan otomatis makalah Miller; reputasi kanal rendah) dan `OTu6xZUKK2U` (kanal kecil, pengantar juri model).

| ID | Judul persis | Kanal | Durasi | Tanggal | Bahasa | Bagian | Alasan cocok | Bukti |
|---|---|---|---|---|---|---|---|---|
| uoSynlTDyMs | Stanford CME295 Transformers & LLMs \| Autumn 2026 \| Lecture 7 - LLM Evaluation | Stanford Online | 1:44:59 | 2026-11-20 | EN | `s-jenis-evaluasi`, `s-juri-model`, `s-skor-biaya-harness` | kuliah 2026 paling mutakhir: rating manusia, kappa, pass@k, BLEU/ROUGE, juri model dan biasnya, benchmark dengan Artificial Analysis, "benchmaxxing", Pareto | chapter: 08:53 Cohen's kappa; 17:14 Pass@k; 33:48 LLM-as-a-Judge; 44:27 Position, verbosity, self-enhancement bias; 01:12:32 Benchmarks with Artificial Analysis; 01:24:05 Benchmaxxing; 01:34:05 Pareto frontier (embed: tidak) |
| CnWt0Zarfoc | How to evaluate LLMs \| the statistics behind Arena's rankings | Arena | 39:00 | 2026-03-21 | EN | `s-arena`, `s-kontaminasi-jenuh`, `s-statistik-eval` | CEO Arena (Anastasios Angelopoulos) menurunkan Bradley–Terry sebagai regresi logistik, CI, Arena-Rank, kontaminasi pada benchmark statis | chapter: 6:17 Pre-release model testing under code names; 12:02 How live benchmarks prevent data contamination; 17:06 Bradley-Terry model; 19:57 Reformulating as logistic regression; 21:23 Confidence intervals and the arena-rank open source package (embed: ya) |
| x-R5l2HsXqM | Stanford CS336 Language Modeling from Scratch \| Spring 2025 \| Lecture 12: Evaluation | Stanford Online | 1:20:48 | 2025-06-04 | EN | `s-kenapa-sulit`, `s-kontaminasi-jenuh` | kuliah evaluasi Percy Liang (pembuat HELM) dalam seri CS336 | judul + urutan ke-12 di playlist CS336 2025; jadwal kursus mencantumkan "Evaluation (Percy)" (pencarian); tanpa chapter (embed: tidak) |
| GrEr8P66FfE | Behind LMArena's leaderboard: understanding AI model performance | Arena | 8:52 | 2025-12-24 | EN | `s-arena` | pengantar singkat skor BT vs Elo dan style control; cocok sebelum lab | chapter: 1:36 Bradley-Terry statistical model; 3:24 Elo vs Bradley-Terry scores; 5:45 Style control to remove stylistic characteristic influences; deskripsi menyebut rebranding ke Arena (embed: ya) |
| 8fNP4N46RRo | Stanford CME295 Transformers & LLMs \| Autumn 2025 \| Lecture 8 - LLM Evaluation | Stanford Online | 1:49:25 | 2025-12-02 | EN | `s-jenis-evaluasi` (cadangan) | versi 2025 dengan bagian benchmark per domain (MMLU, AIME, SWE-bench, HarmBench, Tau-Bench) | chapter: 00:38:47 Position, verbosity, self-enhancement bias; 01:25:12 Knowledge with MMLU; 01:33:57 Coding with SWE-bench (embed: tidak) |

## 13. Referensi

### Paper
- Papineni, K., Roukos, S., Ward, T., Zhu, W.-J. (2002). BLEU: a Method for Automatic Evaluation of Machine Translation. ACL. https://aclanthology.org/P02-1040/ (latar; tidak dibuka)
- Lin, C.-Y. (2004). ROUGE: A Package for Automatic Evaluation of Summaries. Text Summarization Branches Out (workshop ACL). https://aclanthology.org/W04-1013/ (latar; tidak dibuka)
- Hendrycks, D. dkk. (2020). Measuring Massive Multitask Language Understanding. ICLR 2021. https://arxiv.org/abs/2009.03300 [dicek]
- Wang, Y. dkk. (2024). MMLU-Pro. NeurIPS 2024. https://arxiv.org/abs/2406.01574 [dicek]
- Rein, D. dkk. (2023). GPQA: A Graduate-Level Google-Proof Q&A Benchmark. https://arxiv.org/abs/2311.12022 [dicek]
- Phan, L. dkk. (2025). Humanity's Last Exam. https://arxiv.org/abs/2501.14249 [dicek]; Nature 649:1139–1146 (2026), https://www.nature.com/articles/s41586-025-09962-4 (tautan dari lastexam.ai)
- Gema, A. P. dkk. (2024). Are We Done with MMLU? https://arxiv.org/abs/2406.04127 [dicek]
- Sclar, M. dkk. (2023). Quantifying Language Models' Sensitivity to Spurious Features in Prompt Design. ICLR 2024. https://arxiv.org/abs/2310.11324 [dicek]
- Raji, I. D. dkk. (2021). AI and the Everything in the Whole Wide World Benchmark. NeurIPS 2021 D&B. https://arxiv.org/abs/2111.15366 [dicek]
- Kiela, D. dkk. (2021). Dynabench: Rethinking Benchmarking in NLP. NAACL 2021. https://arxiv.org/abs/2104.14337 [dicek]
- Liang, P. dkk. (2022). Holistic Evaluation of Language Models. TMLR. https://arxiv.org/abs/2211.09110 [dicek]
- Biderman, S. dkk. (2024). Lessons from the Trenches on Reproducible Evaluation of Language Models. https://arxiv.org/abs/2405.14782 [dicek]
- Miller, E. (2024). Adding Error Bars to Evals: A Statistical Approach to Language Model Evaluations. https://arxiv.org/abs/2411.00640 [dicek]
- Madaan, L. dkk. (2024). Quantifying Variance in Evaluation Benchmarks. https://arxiv.org/abs/2406.10229 [dicek]
- Bowyer, S., Aitchison, L., Ivanova, D. R. (2025). Position: Don't Use the CLT in LLM Evals With Fewer Than a Few Hundred Datapoints. ICML 2025. https://arxiv.org/abs/2503.01747 [dicek]
- Zheng, L. dkk. (2023). Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena. NeurIPS 2023 D&B. https://arxiv.org/abs/2306.05685 [dicek]
- Chiang, W.-L. dkk. (2024). Chatbot Arena: An Open Platform for Evaluating LLMs by Human Preference. https://arxiv.org/abs/2403.04132 [dicek]
- Wang, P. dkk. (2023). Large Language Models are not Fair Evaluators. https://arxiv.org/abs/2305.17926 [dicek]
- Panickssery, A., Bowman, S. R., Feng, S. (2024). LLM Evaluators Recognize and Favor Their Own Generations. https://arxiv.org/abs/2404.13076 [dicek]
- Dubois, Y. dkk. (2024). Length-Controlled AlpacaEval. https://arxiv.org/abs/2404.04475 [dicek]
- Verga, P. dkk. (2024). Replacing Judges with Juries (PoLL). https://arxiv.org/abs/2404.18796 [dicek]
- Liu, Y. dkk. (2023). G-Eval. https://arxiv.org/abs/2303.16634 [dicek]
- Thakur, A. S. dkk. (2024). Judging the Judges. GEM 2025. https://arxiv.org/abs/2406.12624 [dicek]
- Gu, J. dkk. (2024). A Survey on LLM-as-a-Judge. https://arxiv.org/abs/2411.15594 [dicek]
- Singh, S. dkk. (2025). The Leaderboard Illusion. https://arxiv.org/abs/2504.20879 [dicek]
- Zhang, H. dkk. (2024). A Careful Examination of LLM Performance on Grade School Arithmetic (GSM1k). NeurIPS 2024 D&B. https://arxiv.org/abs/2405.00332 [dicek]
- Golchin, S., Surdeanu, M. (2023). Time Travel in LLMs: Tracing Data Contamination. ICLR 2024. https://arxiv.org/abs/2308.08493 [dicek]
- Oren, Y. dkk. (2023). Proving Test Set Contamination in Black Box Language Models. https://arxiv.org/abs/2310.17623 [dicek]
- White, C. dkk. (2024). LiveBench. ICLR 2025. https://arxiv.org/abs/2406.19314 [dicek]
- Jain, N. dkk. (2024). LiveCodeBench. https://arxiv.org/abs/2403.07974 [dicek]
- Needham, J. dkk. (2025). Large Language Models Often Know When They Are Being Evaluated. https://arxiv.org/abs/2505.23836 [dicek]
- Schoen, B. dkk. (2025). Stress Testing Deliberative Alignment for Anti-Scheming Training. https://arxiv.org/abs/2509.15541 [dicek]
- Ho, A. dkk. (2025). A Rosetta Stone for AI Benchmarks. https://arxiv.org/abs/2512.00193 [dicek]
- Koto, F. dkk. (2023). Large Language Models Only Pass Primary School Exams in Indonesia: IndoMMLU. EMNLP 2023. https://arxiv.org/abs/2310.04928 [dicek]
- Koto, F. dkk. (2024). IndoCulture. TACL. https://arxiv.org/abs/2404.01854 [dicek]
- Wibowo, H. A. dkk. (2023). COPAL-ID. NAACL 2024. https://arxiv.org/abs/2311.01012 [dicek]
- Susanto, Y. dkk. (2025). SEA-HELM. Findings ACL 2025. https://arxiv.org/abs/2502.14301 [dicek]; Leong, W. Q. dkk. (2023). BHASA. https://arxiv.org/abs/2309.06085 [dicek]
- Singh, S. dkk. (2024). Global MMLU. https://arxiv.org/abs/2412.03304 [dicek]
- Aji, A. F. dkk. (2025). LoraxBench. https://arxiv.org/abs/2508.12459 [dicek]
- Chen, M. dkk. (2021). Evaluating Large Language Models Trained on Code (pass@k). https://arxiv.org/abs/2107.03374 (tidak dibuka)
- Hunter, D. R. (2004). MM algorithms for generalized Bradley–Terry models. Annals of Statistics 32(1). (tidak dibuka; algoritma diverifikasi numerik di §4.6)

### Dokumentasi, data, dan halaman resmi
- Epoch AI benchmark data (CSV, CC BY 4.0): https://epoch.ai/data/benchmark_data.zip [dicek]; https://epoch.ai/benchmarks/use-this-data [dicek]; https://epoch.ai/eci [dicek]; https://epoch.ai/benchmarks/frontiermath-tier-4-v2 [dicek]
- Artificial Analysis: https://artificialanalysis.ai/methodology/intelligence-benchmarking [dicek]; https://artificialanalysis.ai/leaderboards/models [dicek]; https://artificialanalysis.ai/terms-of-use [dicek]
- ARC Prize Legal Terms: https://arcprize.org/terms [dicek]
- Arena: https://arena.ai/blog/lmarena-is-now-arena [dicek]; https://arena.ai/blog/arena-rank [dicek]; https://arena.ai/company/leaderboard-changelog [dicek]; https://huggingface.co/datasets/lmarena-ai/leaderboard-dataset [dicek]; LMSYS style control https://lmsys.org/blog/2024-08-28-style-control (tidak dibuka)
- OpenAI, Why we no longer evaluate SWE-bench Verified: https://openai.com/index/why-we-no-longer-evaluate-swe-bench-verified/ [dicek]
- Hugging Face, What's going on with the Open LLM Leaderboard?: https://huggingface.co/blog/open-llm-leaderboard-mmlu [dicek]
- Humanity's Last Exam: https://lastexam.ai/ [dicek]
- NIST, UK AISI / CAISI Preliminary Assessment of Kimi K3's Cyber Capabilities: https://www.nist.gov/news-events/news/2026/07/uk-aisi-caisi-preliminary-assessment-kimi-k3s-cyber-capabilities [dicek]
- lm-eval: https://pypi.org/pypi/lm-eval/json [dicek]; https://github.com/EleutherAI/lm-evaluation-harness
- Inspect AI: https://pypi.org/pypi/inspect-ai/json [dicek] (sdist dibaca statis)
- Harga: https://platform.claude.com/docs/en/about-claude/pricing [dicek]; https://ai.google.dev/gemini-api/docs/pricing.md.txt [dicek]; https://api-docs.deepseek.com/quick_start/pricing [dicek]; https://developers.openai.com/api/docs/pricing.md (via FACTS R00)
- Dataset Indonesia/SEA (API HF dan GitHub, dicek 24 Des 2026): https://huggingface.co/datasets/indolem/IndoMMLU [dicek]; https://huggingface.co/datasets/indolem/IndoCulture [dicek]; https://huggingface.co/datasets/haryoaw/COPAL [dicek]; https://huggingface.co/datasets/indonlp/NusaX-senti [dicek]; https://github.com/aisingapore/SEA-HELM [dicek]; https://huggingface.co/datasets/CohereLabs/Global-MMLU [dicek]

### Cara membaca paper terpenting
- **Miller (2024).** Baca §2 (CLT dan klaster), §4.2 (berpasangan), §5 (power). Abaikan dulu Lampiran. Kerjakan ulang Tabel 5 (Galleon vs Dreadnought) dengan rumus berpasangan: itulah inti lab-interval. Perhatikan bahwa contoh Tabel 5 fiktif, sedangkan Tabel 4 (klaster hingga 3×) memakai data nyata.
- **Zheng dkk. (2023).** Baca §3.3 (bias: Tabel 2 posisi, Tabel 3 repetitive list, self-enhancement) dan §4.2 (kesepakatan 85% vs 81%). Ingat bahwa juri yang dinilai adalah GPT-4 era 2023; angka bias model 2026 berbeda, tetapi jenis biasnya tetap.
- **Chiang dkk. (2024).** Baca bagian metode statistik (Bradley–Terry, CI, sampling aktif) lalu bandingkan dengan pos Arena-Rank 2025 (CI bentuk tertutup, reweighting) dan changelog 2026 (fitur bias posisi). Ini contoh bagaimana metodologi papan berevolusi.
- **Hendrycks dkk. (2020) + Gema dkk. (2024).** Baca MMLU sebagai benchmark yang lahir (GPT-3 jauh dari pakar), lalu Gema dkk. sebagai otopsi: 6,49% soal bermasalah. Bersama keduanya menunjukkan siklus hidup penuh.
- **Singh dkk. (2025).** Baca sebagai studi insentif: uji privat dan asimetri data. Imbangi dengan tanggapan metodologis Arena (video Angelopoulos, bab 6:17).

## 14. Glosarium modul

- **Benchmark**: kumpulan soal atau tugas baku beserta cara menilainya, dipakai untuk membandingkan model; selalu punya versi, harness rujukan, dan umur.
- **Kejenuhan benchmark**: keadaan saat skor teratas mendekati plafon derau sehingga benchmark tidak lagi membedakan model; diukur dengan skor ternormalisasi (skor − acak)/(plafon − acak).
- **Data held-out**: data uji yang tidak pernah dipakai untuk melatih atau menyetel (prompt, model, hiperparameter); hanya disentuh untuk keputusan akhir.
- **Evaluation awareness**: kemampuan model mengenali bahwa ia sedang dievaluasi dan berperilaku berbeda karenanya; membuat hasil eval perilaku dan keselamatan bisa terlalu optimistis.
- **LLM sebagai juri**: memakai model bahasa untuk menilai keluaran model lain (skor rubrik, perbandingan berpasangan, atau kriteria per butir); harus dikalibrasi ke manusia karena punya bias posisi, panjang, dan memihak diri.
- **Model Bradley–Terry**: model peluang perbandingan berpasangan \(P(i\succ j)=\sigma(\theta_i-\theta_j)\); dasar papan arena (dan reward model di M24).
- **Skor Elo**: rating berskala 400·log₁₀ (selisih 400 = peluang menang 10:1); di arena modern merupakan θ Bradley–Terry × 173,72 + konstanta.
- **Interval kepercayaan**: rentang yang dibangun dari data sehingga, bila prosedurnya diulang, memuat nilai sebenarnya pada proporsi tertentu (mis. 95%); untuk akurasi \(\hat p\pm1{,}96\sqrt{\hat p(1-\hat p)/n}\) atau Wilson untuk n kecil.
- **Bootstrap**: menaksir ketidakpastian dengan mengambil ulang sampel (soal atau suara) dengan pengembalian berkali-kali dan menghitung ulang statistik; dipakai untuk CI skor dan peringkat.
- **Uji berpasangan**: membandingkan dua model pada soal yang sama memakai selisih per soal; lebih sensitif karena korelasi antar-model dikurangkan (McNemar untuk skor 0/1).
- **Harness evaluasi**: seluruh kode di sekitar model yang mengubah dataset menjadi skor (template, few-shot, parameter generasi, scaffold, ekstraksi, metrik, agregasi, repeat).
- **Indeks kapabilitas**: satu angka yang merangkum banyak evaluasi, lewat rata-rata berbobot (Indeks Artificial Analysis) atau model statistik kesulitan × kemiringan (Epoch ECI).
- **Validitas konstruk**: seberapa jauh skor benar-benar mengukur kemampuan yang diklaim (bukan format soal, budaya pembuat, atau label salah).
- **Pass@k** (tambahan): peluang setidaknya satu dari k sampel benar; penaksir tak bias \(1-\binom{n-c}{k}/\binom{n}{k}\).
- **Pass^k** (tambahan): peluang benar di semua k percobaan; ukuran keandalan.
- **ROUGE** (tambahan): keluarga metrik tumpang-tindih n-gram/LCS berbasis recall untuk ringkasan (Lin 2004).
- **Plafon derau** (tambahan): skor maksimum yang bermakna karena label salah atau soal ambigu.
- **Garis depan Pareto** (tambahan): himpunan model yang tidak didominasi pada dua sumbu (mis. kapabilitas tinggi, biaya rendah).
- **Uji McNemar** (tambahan): uji eksak untuk dua klasifikasi berpasangan yang hanya memakai pasangan diskordan.
- **Minimum detectable effect (MDE)** (tambahan): selisih terkecil yang bisa dideteksi dengan α dan power tertentu untuk n tertentu.
- **Galat baku klaster** (tambahan): galat baku yang memperhitungkan korelasi soal dalam satu kelompok (mis. satu bacaan).
- **Rank (UB)** (tambahan): 1 + jumlah model yang batas bawah CI-nya di atas batas atas CI model ini; cara jujur menampilkan seri statistik di papan.
- **Style control** (tambahan): memasukkan fitur gaya (panjang, markdown) sebagai kovariat di regresi Bradley–Terry agar skor tidak didorong gaya.
- **Cohen's kappa** (tambahan): kesepakatan dua penilai yang dikoreksi untuk kesepakatan karena kebetulan.
- **Harga campuran** (tambahan): harga per 1 juta token gabungan input:output 3:1, (3·input + output)/4; bukan biaya per tugas.

## 15. Catatan ketidakpastian & koreksi

### 15.1 Belum terverifikasi atau perlu dibaca hati-hati
1. **GPT-Ada** (ECI teratas 177,25, "Limited access", 21 Des 2026) hanya terbaca dari data Epoch dan sumber sekunder (program "OpenAI Voyager", undangan). Pengumuman resmi OpenAI belum dibuka. Di lab tampilkan dengan label "akses terbatas" dan tanpa harga.
2. **Angka Artificial Analysis bergeser harian.** Pramuka S1 mencatat Opus 5.6 $11,56, Fable 5.2 $32,63, Astra $8,06; pembacaan riset ini (24 Des 2026, sore) $11,54, $32,67, $8,71. Halaman harus menyebut jam/tanggal baca dan "angka dapat berubah".
3. **Tanggal metodologi Arena dari sumber sekunder:** peralihan Elo → Bradley–Terry "9 Jan 2024" dan style control menjadi default "16 Mei 2025" hanya dari ringkasan pencarian; halaman cukup menulis bahwa makalah 2024 memakai BT dan style control kini default (konfigurasi `text_style_control` di dataset resmi).
4. **Kesepakatan pra-rilis CAISI (5 Mei 2026, Google DeepMind/Microsoft/xAI)** dan klaim "> 40 evaluasi" hanya dari catatan Cloud Security Alliance; halaman NIST tentang kesepakatan itu tidak berhasil dibuka (404). Yang terverifikasi: halaman NIST penilaian awal bersama UK AISI/CAISI atas Kimi K3 (Juli 2026).
5. **Jumlah soal IndoMMLU bertentangan:** abstrak arXiv 14.981 soal/64 tugas vs README GitHub (bahasa Indonesia) 14.906 soal/63 tugas. Kutip abstrak sebagai angka paper dan catat selisihnya.
6. **Nama tugas IndoMMLU di lm-eval belum dicek** (README menyatakan sudah ditambahkan; daftar 14.683 tugas yang dicetak terpotong). Yang dicek: `copal_id*`, `arc_id`, `global_mmlu_*`. Pemeriksaan verifikator (24 Des 2026): folder `lm_eval/tasks/` di lm-eval 0.4.13 terpasang tidak memuat folder bernama *indo*; `copal_id/` berisi `standard.yaml` dan `colloquial.yaml`. Anggap IndoMMLU belum tersedia sebagai tugas bawaan sampai terbukti sebaliknya (cek dengan `lm-eval ls`).
7. **HLE skor teratas**: data Epoch 54,8% (GPT-6 Astra, effort "unknown"); angka 55–61% di pramuka S1 berasal dari sumber sekunder. Halaman memakai angka Epoch dengan tanggal.
8. **Tanggal di deret kejenuhan adalah tanggal rilis model**, bukan tanggal evaluasi; skor beberapa titik berasal dari sumber luar (laporan teknis, HELM) dengan protokol berbeda (shot berbeda). Grafik tidak boleh dibaca sebagai protokol seragam.
9. **SWE-bench Pro dan Terminal-Bench**: angka teratas tidak terverifikasi (papan ber-JavaScript); hanya status yang ditulis.
10. **Harga bertingkat**: harga Gemini diambil dari baris pertama tier Standard; DeepSeek punya tarif peak/off-peak; Haiku 5.5 punya tarif > 100 ribu token. Harga campuran 3:1 adalah konvensi (dipakai Epoch), bukan profil pemakaian nyata.
11. **Inspect AI** tidak diimpor (signature dibaca statis); perilaku runtime tidak diuji.
12. **ECI "Gemini Helium" berakses "Unknown"** di data Epoch walau GA di Gemini API sejak 18 Des 2026 (FACTS): pakai kelompok "Other" apa adanya dan beri catatan.

### 15.2 Koreksi terhadap spesifikasi, pramuka, dan FACTS
1. **Spesifikasi `lab-kapabilitas-biaya-3d` meminta "biaya per tugas" dari snapshot papan publik.** Papan yang menyediakan biaya per tugas (Artificial Analysis, ARC Prize) melarang reproduksi di luar pemakaian pribadi/non-komersial. Usulan: sumbu biaya = harga campuran dari halaman resmi vendor (fakta bersumber) dan ECI Epoch (CC BY 4.0); biaya per tugas AA hanya di prosa. Aset `leaderboard-snapshot` dibuat dari dataset Arena (CC BY 4.0) dan Epoch, bukan dari AA.
2. **Nama "LMArena"/"Chatbot Arena" sudah usang**: sejak 28 Jan 2026 bernama **Arena** (arena.ai). Halaman memakai "Arena (dulu Chatbot Arena/LMArena)".
3. **Pramuka S1 §7.2** menulis status SWE-bench Verified "dianggap jenuh dan terkontaminasi" tanpa sumber primer: kini terverifikasi lewat pos OpenAI 23 Feb 2026. FrontierMath v2 lengkap: 338 soal = 295 Tier 1–3 + 43 Tier 4; v2 mengoreksi 123 soal Tier 1–3 dan 12 Tier 4 serta membuang 5 dan 7 soal.
4. **Pramuka S1 §7.2 "Artificial Analysis Intelligence Index"**: versi berjalan v5.1.1 (Desember 2026), bukan v5.0; komponen CritPt v2 (Hard Subset) sudah diganti FrontierPhysics di v5.1.
5. **Pramuka S3 §6** benar untuk versi lm-eval 0.4.13 (2026-08-31), inspect-ai 0.3.298, HELM 0.5.16, lighteval 0.13.0; tambahan: inspect-ai tidak bisa dipasang di venv bersama tanpa menurunkan `boto3`/`botocore`/`fsspec`.
6. **Spesifikasi `eval.py` "dijalankan pada model mini"**: model mini tidak boleh dilatih agent; angka nyata diambil dari oracle dan n-gram Bahasa Mini, sedangkan GPT mini acak hanya smoke test (PPL ≈ ukuran vocab).
7. Tidak ada butir FACTS.md yang bertentangan dengan temuan ini.

### 15.3 Koreksi dari build dan review M40 (26 Des 2026)
- §4.7 dan §0 butir 16: PPL 3-gram 4,7509 dan 4-gram 6,9374 dihitung per kalimat dengan riwayat `</s>`×(n−1) yang tidak pernah muncul di aliran training. Dalam format aliran (sama dengan training) nilainya 3,5888 dan 3,6296 (`code/eval_bahasa_mini.py`, dijalankan). Klaim "4-gram lebih buruk 6,94 vs 4,75" terlalu besar; yang benar 3,63 vs 3,59. Akurasi pilihan ganda (30,8/39,7/37,2/100%) tidak terpengaruh. Halaman memakai keduanya sebagai contoh "detail harness mengubah skor".
- Sidecar `deret_kejenuhan` memberi label sumber 'epoch' pada ARC-AGI-2 dan HLE, padahal di `benchmark_data.zip` keduanya dari `arc_agi_2_external.csv` (data papan ARC Prize, ada kolom biaya per tugas) dan `hle_external.csv` (tanpa kolom sumber); ARC-AGI-1 dari `arc_agi_external.csv`. Ketiganya tidak dibundel; umurnya hanya dikutip di prosa dengan catatan.
- Soal harness pertama "Ibu kota Indonesia sejak 1945 adalah" ambigu (Yogyakarta ibu kota 1946–1949), diganti "pada tahun 2000"; hasil lm-eval dijalankan ulang dan identik (acc 0,25 vs 0,20).
- `inspect_ai.eval` 0.3.298 punya 65 parameter + `**kwargs` (dibaca statis), bukan "±70". arena-rank 0.1.1 tidak dipasang (butuh JAX, mem-pin numpy==2.3.3); dari wheel (hash cocok PyPI): `ci_method` default 'sandwich' H⁻¹GH⁻¹, skala 400/ln 10 + 1000, seri = 0,5, `min_pair_count` 50. Orchestrator membaca ulang `bradley_terry.py` 26 Des 2026: fungsi loss tanpa regularisasi; `hessian_reg` = 1e-5 (dikali jumlah laga bila tanpa bobot) hanya ditambahkan ke diagonal Hessian untuk kovarians sandwich. Kalimat halaman yang menyebutnya "untuk tujuan serupa" dengan aturan W = 0,5 diluruskan.
- `project/llm_mini/eval.py`: `wilson(0, n)` dulu memberi 2,78e-17, kini batas eksak untuk k = 0 dan k = n. n untuk skor persis pertanyaan pemandu (70,4% vs 71,4%): 32.384 tak berpasangan dan 16.193 berpasangan ρ 0,5; riset 32.644/16.323 untuk 0,70 vs 0,71. Keduanya dijelaskan di prosa.
- Janji M09 ("rinciannya ada di M40" untuk ESA/MQM) tidak terpenuhi karena riset ini tidak meriset ESA/MQM; kalimat M09 diluruskan orchestrator.
- Bug seri di `project/llm_mini/eval.py` (dilaporkan builder M46): argmax "indeks pertama menang" plus jawaban benar selalu di indeks 0 membuat setiap seri dihitung benar (3-gram dengan bug pemotongan: 58/78, seharusnya 15/78). Orchestrator memperbaiki `mc_accuracy` dan `evaluate` (seri = salah); keluaran `eval_bahasa_mini.py` identik, jadi angka halaman M40 tidak berubah.
- Review (58 fakta, 2 salah): klaim "untuk benchmark kemampuan, efeknya kecil" (evaluation awareness) dihapus karena tanpa dasar; GSM1k "dijamin tidak ada di data training mana pun" menjadi "soalnya belum bisa ada di data training model yang diuji" (abstrak arXiv 2405.00332). Perbaikan lain: sumbu ECI lab 3D 40–180 (54 dari 270 titik riwayat dulu di luar kotak), 10 label klaim model tertutup, waktu harness 12,6–15,9 detik. Orchestrator menambah penjelasan MLE, informasi Fisher, penaksir sandwich, dan koreksi Holm, serta titik ribuan pada 40 angka Elo di prosa dan tabel Arena.

### Log verifikasi (24 December 2026)

Verifikator independen memeriksa ulang klaim paling berisiko terhadap sumber primer: PyPI JSON, `inspect.signature` dan kode lm-eval 0.4.13 terpasang, arXiv API dan HTML, API dan datasets-server Hugging Face, `benchmark_data.zip` Epoch (diunduh ulang), halaman resmi vendor, dan `tools/yt-verify.mjs`. Semua hitungan §2.6, §2.8, dan §7 dihitung ulang dengan Python (`.work/scratch/verifikasi-M40/`), termasuk implementasi ulang mulberry32. Untuk beberapa rincian yang terpotong di keluaran `fetch-text`, verifikator membaca salinan halaman primer yang sama yang diambil hari ini (`.work/scratch/riset-M40/`); baris itu ditandai "salinan".

| Klaim | Putusan | Sumber | Perubahan |
|---|---|---|---|
| lm-eval 0.4.13 (2026-08-31, MIT, Python ≥ 3.10); 0.4.10, 0.4.11, 0.4.12, 0.5.0.dev1 bertanggal 2026-01-27, 02-13, 05-11, 05-11; catatan [2025/12] CLI `run`/`ls`/`validate` dan paket dasar tanpa torch | benar | pypi.org/pypi/lm-eval/json | — |
| Signature `simple_evaluate` §4.1, termasuk default `bootstrap_iters=100000`, `log_samples=True`, `fewshot_as_multiturn=True`, anotasi return `EvalResults` atau None | benar | `inspect.signature`, lm-eval 0.4.13 terpasang | — |
| `acc_stderr` = sd (pembagi n−1)/√n, jadi 0,0993 dan 0,0918 pada n = 20; `acc_norm` dibagi panjang karakter; `acc_bytes` ada | benar | `lm_eval/api/metrics.py`, `lm_eval/api/task.py`, Python | — |
| inspect-ai 0.3.298 (2026-12-16, MIT, ≥ 3.11); arena-rank 0.1.1 (2025-12-23, Apache-2.0, ≥ 3.11); lighteval 0.13.0 (2025-11-24); crfm-helm 0.5.16 (2026-04-30); opencompass 0.5.5 (2026-11-06); deepeval 4.3.7 (2026-12-01); ragas 0.4.4 (2026-11-14); evaluate 0.4.6 (2025-09-18) | benar | PyPI JSON | — |
| ID arXiv, penulis pertama, tahun, dan venue 22 paper §13 (mis. Bowyer dkk. "ICML 2025 Spotlight Position Paper", Thakur dkk. GEM 2025, Ho dkk. 2025-11-28, Raji dkk. NeurIPS 2021 D&B, COPAL-ID NAACL 2024, IndoCulture TACL) | benar | arXiv API | — |
| Angka abstrak: Sclar 76 poin (LLaMA-2-13B); MMLU-Pro 24 gaya prompt, 4–5% → 2%; Gema 6,49% dan 57% Virology; Global-MMLU 28%, 84,9%, 42 bahasa; GSM1k turun hingga 8%, r² = 0,36; IndoMMLU 14.981 soal, 64 tugas, 46%; Wang dkk. 66 dari 80 | benar | abstrak arXiv versi terbaru | — |
| Needham dkk. AUC 0,83 vs manusia 0,92; Schoen dkk. 13% → 0,4% di 26 evaluasi OOD; Leaderboard Illusion 27 varian Meta, 19,2% / 20,4% / 29,7%, 83 model open-weight | benar | abstrak arXiv | — |
| MT-Bench: konsistensi posisi 23,8 / 46,2 / 65,0% (memihak pertama 75,0 / 50,0 / 30,0%); repetitive list 91,3 / 91,3 / 8,7%; memihak diri ±10% dan ±25%; few-shot 65,0 → 77,5% dengan prompt 4× lebih mahal; kesepakatan GPT-4–manusia 85% vs antar-manusia 81% | benar | arxiv.org/html/2306.05685v4 | — |
| Miller: contoh n ≈ 969; SE klaster "over 3X" SE naif; Var(μ̂ dengan K) = Var(μ̂ dengan K = 1) × (1 + 2/K)/3 | benar | arXiv 2411.00640 (HTML) | — |
| Statistik §2.6 dan §7.1: tabel SE Wald/Wilson, uji tak berpasangan dan berpasangan (ρ 0; 0,5; 0,8), tabel McNemar, n perlu 32.644 / 22.851 / 16.323 / 9.795 dan 8.077 / 1.248 / 4.040 / 625, MDE, 969,0, 1 − 0,95^m, tabel Elo, Bradley–Terry tiga model + MLE + SE Fisher, pass@k | benar | dihitung ulang (Python, scipy) | — |
| Cakupan Wald n 20 p 0,9 = 87,6%, Wilson 95,8%, Wald n 100 p 0,7 = 95,1% (simulasi) | benar dalam galat Monte Carlo; cakupan eksak 0,876 / 0,957 / 0,950 | hitungan binomial eksak | — |
| Elo online pada "200 suara contoh di atas" → A 738,0, B 939,0, C 1.323,0 (dibalik 1.442,5 / 948,8 / 608,7) | **salah jumlah**: contoh 60–40, 70–30, 62–38 berisi 300 suara; angka Elo benar untuk 300 suara | Python | §2.8: "200" → "300" |
| Vektor uji `lab-arena`: mulberry32(42) tiga uniform pertama; N 200, 2.000, dan 2.000 dengan b 0,8 (menang, θ, Elo); Elo online K 4 maju dan mundur | benar | implementasi ulang Python (mulberry32 + MM) | — |
| Vektor uji `lab-bias-juri`: lima baris analitik, acuan 0,5762, MC 0,5594 | benar | Python | — |
| OpenAI, 23 Feb 2026: 500 soal; audit 138 soal yang tidak konsisten diselesaikan o3 dalam 64 run, tiap kasus ≥ 6 insinyur; ≥ 59,4% bermasalah; 35,5 / 18,8 / 5,1%; GPT-5.2 menyelesaikan 31 tugas "almost impossible"; rekomendasi SWE-bench Pro | benar | openai.com (diambil ulang; rincian persen dari salinan) | — |
| LMArena → Arena, 28 Jan 2026; Arena Intelligence Inc. | benar | arena.ai/blog/lmarena-is-now-arena | — |
| Arena-Rank 18 Des 2025 (diperbarui 21 Feb 2026), Apache 2.0, JAX, CI bentuk tertutup, reweighting, > 30× lebih cepat dari FastChat | benar | arena.ai/blog/arena-rank | — |
| Changelog 12 Mei 2026: fitur `is_direct_battle` dan `same_org_indicator` | benar | arena.ai/company/leaderboard-changelog (salinan) | — |
| Snapshot Arena teks style control, overall, terbit 23 Des 2026: #1 GPT-6.3 Astra (Max) 1552,14 [1542,18; 1562,10], variance 25,84, 5.305 suara; 434 model; #2–#4; #6–#11 di 1501–1505; Opus 4.6 (High) 83.645 suara (±3,26); Gemini 3.8 Flash (High) 124.009 suara | benar | datasets-server HF (`text_style_control`, split `latest`) | §2.8: #5 Muse Wonder (Max) 1513,26 (rank UB 4) ditambahkan agar urutan tidak melompat |
| Rank UB 2 untuk peringkat 2–4 dan 6 untuk peringkat 8–12 | benar | dihitung ulang dari CI dataset | — |
| Lisensi: IndoMMLU MIT; IndoCulture CC BY-NC-SA 4.0; COPAL CC BY-SA 4.0; NusaX-senti CC BY-SA 4.0; Global-MMLU Apache-2.0; `lmarena-ai/leaderboard-dataset` CC BY 4.0 (diubah 2026-12-24T04:11Z) | benar | API Hugging Face | — |
| Harga Claude: Fable 5.2 8/40, Opus 5.6 4/20, Sonnet 5.6 2/10, Haiku 5.5 0,10/0,50 untuk prompt ≤ 100.000 token (0,50/2,50 di atasnya) | benar | platform.claude.com pricing (harga output dari salinan) | — |
| Harga GPT-6.3 Astra 8/40 dan GPT-6 Luna 0,10/0,50 | konsisten dengan FACTS (R00) | `_swarm/FACTS.md` | — |
| Harga DeepSeek: `deepseek-flash` (V4.1-Flash-1214) 0,15/0,60 off-peak, 0,30/1,20 peak; V4-Pro-0813 0,66/1,98 off-peak | benar | api-docs.deepseek.com | §7.4 dan sidecar: ECI "V4.1 Flash 1017" diukur pada versi yang kini dipensiunkan, harga milik versi pengganti |
| Harga Gemini 4 Carbon 4/20, Neon 3/15, Helium 1,50/7,50 | angka belum dicek ulang (tidak tampil di potongan verifikator); halaman dan ID model `gemini-4-carbon`, `gemini-4-neon`, `gemini-helium` benar | ai.google.dev pricing | — (builder tetap menulis URL dan tanggal) |
| Artificial Analysis: Opus 5.6 (Max) 65 / $11,54; Fable 5.2 (Max) 62 / $32,67; GPT-6.3 Astra (Max) 61 / $8,71; GPT-6.2 Sol (Max) 54 / $1,14; 99 model | benar (angka bergeser harian) | artificialanalysis.ai/leaderboards/models | — |
| Indeks AA v5.1.1: 9 evaluasi, 4 kategori × 25%, bobot per evaluasi; FrontierPhysics 54 tugas, tiga reviewer GPT-6 Luna (xhigh); AA-Omniscience 3.000 soal (10% + 5%); HLE-Diamond 1.000 soal | benar | metodologi AA | — |
| Riwayat versi AA: 15 versi v2.1 (Agu 2025) sampai v5.1.1; v4.0 (Jan 2026) mengeluarkan MMLU-Pro, LiveCodeBench, AIME 2025; v4.1.1 juri diganti GPT-5.6 Luna (medium); v4.2 (Sep 2026) mengeluarkan GPQA Diamond; v5.0 (Okt 2026) HLE keluar, HLE-Diamond masuk; v5.0.2 (Nov 2026) Terminal-Bench 4.0 → 4.1; v5.1 CritPt v2 (Hard) → FrontierPhysics | benar | metodologi AA, Version History (salinan) | — |
| "60% bobot berbasis evaluasi privat" ditempelkan pada v5.0 (§6) | tidak terverifikasi untuk v5.0: angka 60% dihitung dari tabel v5.1.1, sedangkan di v5.0 slot FrontierPhysics masih CritPt v2 (Hard) | metodologi AA | §6: diberi keterangan "pada v5.1.1" |
| Setelan uji AA: temperature 0 / 0,6, maksimum 16.384 token untuk non-reasoning, ≤ 30 percobaan ulang, pass@1 | benar | metodologi AA (salinan) | — |
| ECI 24 Des 2026: GPT-Ada 177,25 [172,55; 182,73] (Limited access, 2026-12-21), Opus 5.6 174,70, GPT-6.3 Astra 174,66, Fable 5.2 172,09 … Sonnet 5.6 168,94; Haiku 5.5 160,05; GPT-6 Luna 156,86; GPT-6.1 Terra 167,52; Kimi K3.1 Pro 161,08; Tencent Hy4 160,29; DeepSeek V4.1 Flash 1017 158,75 | benar | `epoch_capabilities_index/eci_scores.csv` | — |
| "CI 95% tiap model ±3–5 poin ECI" | **salah** untuk model di luar papan atas (Haiku 5.5 −2,17/+2,37; GPT-6 Luna −1,90/+1,97) | `eci_scores.csv` | §5.1 diperbaiki |
| Data Epoch: GPQA Diamond teratas 0,9684 (gpt-6.2-astra_max, 2026-11-17), 80% oleh gemini-2.5-pro-exp-03-25 0,8384 → 1,34 tahun, 90% → 2,00 tahun, dua teratas 96,84 / 96,78; MMLU 0,864 → 2,51 tahun, teratas 0,881; SWE-bench Verified 0,8347 → 1,67 tahun | benar | `benchmark_data.zip` (diunduh ulang) | — |
| Plafon Epoch: FrontierMath Tier 1–3 v2 0,95; ARC-AGI-2 0,985 | benar (kolom `score_ceiling` di `benchmark_metadata.csv`); baris GPQA (0,97) tidak tercetak oleh filter verifikator, sumbernya berkas yang sama | `benchmark_metadata.csv` | — |
| Lisensi data Epoch CC BY 4.0 | benar | README di `benchmark_data.zip` | — |
| HLE final 2.500 soal (3 Apr 2025); Nature 649, 1139–1146 (28 Jan 2026); HLE-Diamond 22 Sep 2026 untuk saat model "hit the noise ceiling" | benar | lastexam.ai | — |
| FrontierMath v2: 12 Jun 2026; galat di 42% soal; 338 = 295 + 43; 12 soal publik; didanai OpenAI yang punya akses eksklusif ke sebagian soal; 123 + 12 dikoreksi, 5 + 7 dibuang | benar | epoch.ai/benchmarks/frontiermath-tier-4-v2 | — |
| Penilaian awal bersama UK AISI/CAISI atas kemampuan siber Kimi K3 (Juli 2026) | benar (23 Jul 2026) | nist.gov | — |
| Tabel MMLU tiga implementasi (blog HF 23 Jun 2023, commit e47e01b, 8 model) | benar | HTML blog HF | — |
| G5: "pertukaran urutan gpt-neox-20b vs llama-7b" | **salah**: llama-7b di atas gpt-neox-20b di ketiga implementasi; yang bertukar adalah falcon-40b vs llama-65b (harness) dan gpt-neox-20b vs falcon-7b (HELM vs kode asli) | HTML blog HF | §8 G5 diperbaiki |
| Miskonsepsi §2.6: "pada n ≤ 2.000 selisih 0,5 poin selalu di dalam derau" | **terlalu umum**: b = 15, c = 5, n = 2.000 → McNemar p ≈ 0,041 | Python (binomial eksak) | §2.6 dan §9.1 diberi syarat |
| Lima video (uoSynlTDyMs, CnWt0Zarfoc, x-R5l2HsXqM, GrEr8P66FfE, 8fNP4N46RRo): judul, kanal, durasi, tanggal, chapter, status embed | benar; semua `ok` dan playable; dua video Stanford `embeddable: false` | `tools/yt-verify.mjs` | — |
| Rujukan ke FACTS dan riset final: ARC-AGI-3 Opus 5.6 86,6% vs 100%; SWE-bench Verified Claude Sonnet 4 57,0–74,8% di 9 harness; evaluation awareness GPT-6.3 Astra 27,26% vs 25,45%; Opus 5.6 menyebut sedang diuji pada 3,5% transkrip dan menilai 99% "probably tests" (R30); ARC Prize GPT-6 Luna 0,0% → 59,3%; Gemini Helium GA 18 Des 2026; METR Q4 2026 (20 Nov 2026) menyatakan suite TH1.1 jenuh (R32, FACTS-RISET) | konsisten | `_swarm/FACTS.md`, `_swarm/FACTS-RISET.md`, `research/R30*.md`, `research/R32-agent.md` | — |
| Kutipan METR Q4 2026 "model judges overestimate …" (ditulis bersumber FACTS M32) | konsisten (ditemukan di R32 atau FACTS) | `research/R32*.md`, `_swarm/FACTS*.md` | — |
| Tugas lm-eval berbahasa Indonesia: `copal_id` dan IndoMMLU | `copal_id/` (standard, colloquial) ada; tidak ada folder tugas bernama *indo* | folder `lm_eval/tasks` terpasang | §15.1 butir 6 diperbarui |
| Kuis §10: sebaran posisi kunci jawaban | 10 dari 13 kunci di indeks 1 (B) | pemeriksaan isi | catatan builder ditambahkan di §10 |

Tidak dicek ulang karena anggaran (tetap seperti ditulis peneliti, bukan berarti salah): pass^5 AA-AnalystAgent; IndoCulture 2.429 contoh, 11 provinsi, 12 topik; skor GPT-3.5 IndoMMLU 53,2 dan 39,3; lisensi SeaExam, SeaBench, INCLUDE, MMLU-ProX; skor HLE o1 7,96%; jumlah soal GDP.pdf, FrontierCode-AA 2.0, dan Terminal-Bench-Science; 14.683 tugas `TaskManager`; keluaran §4.2 dan §4.7 (hanya konsistensi internal yang dicek: per_item memberi 0,25 dan 0,20, McNemar p = 1,0, Wilson 24/78 = [0,2163; 0,4171]).

### Fakta lintas modul
- LMArena berganti nama menjadi Arena dan pindah ke arena.ai pada 28 Jan 2026 — arena.ai/blog/lmarena-is-now-arena, 2026-12-24
- Arena-Rank (kode papan Arena) dibuka 18 Des 2025, Apache-2.0, backend JAX, CI bentuk tertutup menggantikan bootstrap, reweighting untuk model dengan sedikit pertandingan, > 30× lebih cepat dari FastChat — arena.ai/blog/arena-rank, 2026-12-24
- Sejak 12 Mei 2026 suara "Battles in Direct" dihitung di papan Arena; bias posisi (Model A/kiri) dan bias organisasi sama dikoreksi lewat fitur `is_direct_battle` dan `same_org_indicator` di model Bradley–Terry — arena.ai/company/leaderboard-changelog, 2026-12-24
- Dataset `lmarena-ai/leaderboard-dataset` berlisensi CC BY 4.0; snapshot text_style_control overall terbit 2026-12-23: #1 GPT-6.3 Astra (Max) 1552,14 [1542,18; 1562,10] dari 5.305 suara, 434 model; CI = rating ± 1,96·√variance — huggingface.co/datasets/lmarena-ai/leaderboard-dataset, 2026-12-24
- Artificial Analysis Intelligence Index v5.1.1 (Des 2026): 9 evaluasi, 4 kategori × 25%, evaluasi privat berbobot 60%; Claude Opus 5.6 (Max) 65 dengan $11,54 per tugas, GPT-6.3 Astra (Max) 61 dengan $8,71; GPQA Diamond dikeluarkan di v4.2 (Sep 2026), HLE diganti HLE-Diamond di v5.0 (Okt 2026), MMLU-Pro/LiveCodeBench/AIME 2025 dikeluarkan di v4.0 (Jan 2026) — artificialanalysis.ai/methodology/intelligence-benchmarking, 2026-12-24
- Terms of Use Artificial Analysis dan Legal Terms ARC Prize hanya mengizinkan pemakaian pribadi/non-komersial tanpa reproduksi; data Epoch AI berlisensi CC BY 4.0 (berkas `*_external` mengikuti lisensi sumber) — artificialanalysis.ai/terms-of-use, arcprize.org/terms, epoch.ai/data/benchmark_data.zip, 2026-12-24
- ECI Epoch: skala Claude 3.5 Sonnet = 130 dan GPT-5 = 150; teratas 24 Des 2026 GPT-Ada 177,25 (akses terbatas), Claude Opus 5.6 174,70, GPT-6.3 Astra 174,66; paper metodologi (arXiv 2512.00193) didanai Google DeepMind — epoch.ai/eci, 2026-12-24
- OpenAI berhenti melaporkan SWE-bench Verified (23 Feb 2026): 59,4% dari 138 soal teraudit bermasalah (35,5% tes sempit, 18,8% tes lebar), GPT-5.2 menyelesaikan 31 tugas "almost impossible"; merekomendasikan SWE-bench Pro — openai.com/index/why-we-no-longer-evaluate-swe-bench-verified, 2026-12-24
- HLE final 2.500 soal (2025-04-03), terbit di Nature 649:1139–1146 (2026-01-28), HLE-Diamond dirilis 2026-09-22 — lastexam.ai, 2026-12-24
- FrontierMath v2 (2026-06-12) memperbaiki galat di 42% soal; 338 soal = 295 Tier 1–3 + 43 Tier 4; 12 soal publik; didanai OpenAI yang punya akses eksklusif ke sebagian soal — epoch.ai/benchmarks/frontiermath-tier-4-v2, 2026-12-24
- Umur benchmark sampai 80% rentang ternormalisasi (data Epoch): HellaSwag 3,53 th, MMLU 2,51, GSM8K 1,38, GPQA Diamond 1,34, SWE-bench Verified 1,67, ARC-AGI-2 0,89, OTIS Mock AIME 0,32; GPQA Diamond teratas 96,84% (GPT-6.2 Astra max) vs plafon 0,97 — dihitung dari epoch.ai/data/benchmark_data.zip, 2026-12-24
- lm-eval 0.4.13 (2026-08-31, MIT): `simple_evaluate` default `bootstrap_iters=100000`, `fewshot_as_multiturn=True`, `log_samples=True`; `acc_stderr` = √(p(1−p)/(n−1)); `acc_norm` = argmax log-likelihood/panjang karakter; 14.683 tugas termasuk `copal_id*` dan `global_mmlu_*` — introspeksi [mesin], 2026-12-24
- inspect-ai 0.3.298 (2026-12-16) tidak bisa dipasang di venv bersama tanpa menurunkan boto3, botocore, fsspec; `eval()` mengembalikan `list[EvalLog]` dan punya `epochs`, `cost_limit`, `token_limit` — uv dry-run + sdist [mesin], 2026-12-24
- Lisensi benchmark Indonesia: IndoMMLU MIT; IndoCulture CC BY-NC-SA 4.0 (non-komersial); COPAL-ID CC BY-SA 4.0; NusaX CC BY-SA 4.0; Global-MMLU Apache-2.0; SEA-HELM kode MIT; LoraxBench dan ID-MoCQA tanpa lisensi di kartu HF — API Hugging Face dan GitHub, 2026-12-24
- Harga daftar per 1 juta token: Claude Fable 5.2 8/40, Opus 5.6 4/20, Sonnet 5.6 2/10, Haiku 5.5 0,10/0,50 (≤ 100 ribu token); Gemini 4 Carbon 4/20, Neon 3/15, Helium 1,50/7,50; `deepseek-flash` (V4.1-Flash-1214) 0,15/0,60 off-peak — halaman harga resmi, 2026-12-24
- MT-Bench: konsistensi posisi GPT-4 65,0%, GPT-3.5 46,2%, Claude-v1 23,8%; repetitive list menipu Claude-v1/GPT-3.5 91,3% vs GPT-4 8,7%; kesepakatan GPT-4–manusia 85% vs manusia–manusia 81% — arXiv 2306.05685v4, 2026-12-24
- Deteksi selisih 1 poin pada akurasi ±70% (α 0,05, power 0,8) butuh ±32.644 soal per model tak berpasangan atau ±16.323 berpasangan (ρ 0,5); contoh Miller n ≈ 969 terverifikasi — dihitung [mesin] + arXiv 2411.00640, 2026-12-24
