# R27 — Prompting & Context Engineering
> Riset swarm • Tanggal: 2026-12-24 • Modul: modules/m27-prompting-konteks/ • Status: final

## 0. Ringkasan untuk builder

1. **Satu kalimat inti modul:** model hanya "tahu" apa yang ada di context window pada permintaan itu. Context engineering adalah memilih token apa yang masuk, di mana letaknya, dan kapan dibuang. Anthropic mendefinisikannya sebagai "the set of strategies for curating and maintaining the optimal set of tokens (information) during LLM inference" (blog engineering, 29 Sep 2025).
2. **Prompt engineering bukan mencari kata ajaib.** Tiga vendor besar (Anthropic, OpenAI, Google) menulis prinsip yang hampir sama: jelas dan spesifik, beri konteks dan alasan, pisahkan bagian dengan tag XML atau heading Markdown, beri contoh yang konsisten, taruh dokumen panjang di atas dan pertanyaan di akhir, lalu **ukur dengan evaluasi**. Kutipan persisnya ada di §2.1 dan §5.6.
3. **Aha moment pertama (lab sensitivitas, aset nyata, diukur di mesin ini):** pada Qwen2.5-0.5B (CPU, 48 ulasan Indonesia buatan sendiri), empat contoh few-shot yang **sama persis** hanya diubah urutan (24 urutan) dan formatnya (4 format) memberi 42 sampai 48 jawaban benar (87,5–100%); varian terbaik dan terburuk berbeda pada 6 item yang sama arah (uji McNemar eksak p = 0,031, deskriptif karena pasangan dipilih sesudah melihat data). Urutan terbaik di satu format bukan yang terbaik di format lain (Spearman 0,34–0,72). Tugas ini mudah, jadi sebarannya jauh lebih kecil daripada literatur (Sclar dkk.: hingga 76 poin; Lu dkk.: dari mendekati SOTA ke tebakan acak); pesan jujurnya: besar sensitivitas bergantung tugas dan model, karena itu prompt harus **diukur** di tugas sendiri, bukan dikira-kira.
4. **Aha moment kedua (lab anggaran):** pada agent coding contoh, definisi tool (±56.600 token, termasuk 58 tool MCP ±55.000 token menurut Anthropic) dan riwayat 30 giliran (97.500 token) sudah memakan ±154.000 token sebelum satu dokumen pun dimasukkan. Thinking dan keluaran juga memakan jendela yang sama.
5. **Konteks sejuta token bukan izin memasukkan semuanya.** Bukti: Lost in the Middle (kurva-U, GPT-3.5-Turbo turun dari 75,8% ke 53,8% saat dokumen jawaban pindah dari awal ke tengah, di bawah closed-book 56,1%), RULER (hanya separuh model yang mengaku ≥32K bertahan di 32K), NoLiMa (11 dari 13 model turun di bawah 50% skor pendeknya pada 32K), Chroma "Context Rot" (18 model, kinerja menurun seiring panjang input bahkan pada tugas sepele), Du dkk. 2025 (turun 13,9–85% walau retrieval sempurna).
6. **Pola posisi berubah antar generasi model dan bergantung kondisi.** Veseli dkk. 2025: efek "hilang di tengah" paling kuat saat input ≤50% jendela, sesudahnya menjadi bias jarak ke akhir. Zhang dkk. 2026: model rilisan baru (DeepSeek-V4-Pro, Kimi-K2.6, GLM-5.1) hampir kebal dengan satu jenis filler, tetapi tetap turun 16–56 poin dengan filler lain. Jangan menulis "masalah ini sudah selesai" maupun "semua model gagal di tengah".
7. **Prompt caching = memakai ulang KV state awalan yang identik.** Syaratnya awalan identik sampai token pertama yang berbeda; satu karakter di depan (misalnya jam di awal system prompt) membuang semua cache sesudahnya. Lab caching wajib menunjukkan contoh tokenisasi o200k: jam di awal → hanya 14 dari 77 token sama; jam di akhir → 75 dari 77.
8. **Harga cache per vendor berbeda dan berubah tahun ini** (dibaca 24 Des 2026): Anthropic tulis 1,25× (5 menit) atau 2× (1 jam), baca 0,1× (0,05× untuk Opus/Sonnet 5.5–5.6, 0,025× untuk Fable/Mythos 5.1–5.2); OpenAI GPT-5.6+ tulis 1,25× (30 menit) atau 2,5× (12 jam), baca 0,1× (0,05× untuk Astra/Sol/Terra terbaru); Gemini 4 implisit saja, baca 0,05×, tanpa biaya tulis sampai 12 Jan 2027 (sesudahnya 1,25×); DeepSeek dan xAI otomatis. Tabel lengkap §5.2 dan sidecar `harga_cache`.
9. **Rumus wajib:** biaya n permintaan dengan awalan P: tanpa cache \(nP\,p\); dengan cache \((w + (n-1)c)\,P\,p\). Titik impas \(n > (w-c)/(1-c)\): 1,28 untuk w = 1,25 dan c = 0,1, artinya cache sudah untung sejak permintaan kedua. Jika setiap permintaan datang sesudah TTL habis, bagian awalan malah 25% lebih mahal (w = 1,25 di setiap permintaan); total contoh Opus 5.6: $5,36 vs $4,36 (+22,9%).
10. **Riwayat tumbuh kuadratik.** Token input kumulatif tanpa compaction \(n(S+u) + (u+a)\,n(n-1)/2\): contoh S = 5.000, u = 200, a = 800, n = 50 → 1.485.000 token; ringkasan tiap 10 giliran (1.500 token) → 545.000 token (belum termasuk biaya panggilan peringkas).
11. **Setiap compaction membuang sesuatu.** Simulator deterministik §7.4: tanpa compaction 10/10 fakta selamat dengan 287.385 token input kumulatif; potong FIFO 1/10 (112.935); ringkas berkapasitas 40 token 6/10 (97.321); simpan 3 giliran + catatan 8/10 (76.093).
12. **Compaction bisa merugikan karena merusak cache.** OpenAI menulis compaction "can change the prefix"; Anthropic: tool result clearing "invalidates cached prompt prefixes", karena itu ada `clear_at_least`. Talk AI Engineer 2026 (Towards AI) melaporkan "doing nothing" mengalahkan semua preset compaction mereka pada recall, biaya, dan latensi (klaim pembicara, satu aplikasi).
13. **Fitur API pengelolaan konteks per 24 Des 2026** (nama parameter persis di §4): Anthropic `cache_control` (otomatis atau per blok), `context_management.edits` (`clear_tool_uses_20250919`, `clear_thinking_20251015`, `compact_20260112`), compaction on-demand (`compact-2026-09-04`), memory tool `memory_20250818`; OpenAI `prompt_cache_options`/`prompt_cache_breakpoint`, `context_management: [{type: "compaction", compact_threshold}]`, `POST /v1/responses/compact`; Gemini 4 caching implisit saja.
14. **Model tidak mengingat percakapan kemarin.** API bersifat stateless: "each text generation request is independent and stateless" (OpenAI). Memori produk adalah catatan yang disuntikkan kembali ke konteks; memory tool Anthropic menyimpan berkas di sisi aplikasi (`/memories`).
15. **Optimasi prompt otomatis masuk akal hanya bila ada metrik dan data.** APE (2022), OPRO (2023), DSPy (2023; 3.5.1 per 18 Des 2026), MIPRO/MIPROv2 (2024), GEPA (2025; klaim penulis +6% rata-rata vs GRPO dengan hingga 35× lebih sedikit rollout), TextGrad (2024; paket berhenti di 0.1.8, Mar 2025). Jembatan ke M40.
16. **Lab paling bernilai:** `lab-anggaran-konteks` (langsung terlihat tanpa klik), `lab-prompt-caching` (aha awalan rusak + TTL), `lab-sensitivitas-prompt` (data nyata dari mesin ini). Lab 3D memakai angka asli tabel Lampiran G Liu dkk. dan Tabel 1/16 Zhang dkk. 2026.
17. **Jebakan terbesar untuk builder:** (a) mencampur harga dari tanggal atau tier berbeda; (b) menulis "cache bekerja bila prompt mirip"; (c) menulis angka latensi cache sebagai milik model 2026 (tabel −79%/−31%/−75% berasal dari pengumuman beta Anthropic 14 Agustus 2024, era Claude 3.5 Sonnet); (d) menautkan istilah milik modul lain tanpa `data-g` yang benar (System prompt milik M22, Anggaran tugas milik M33, Prefix caching milik M39, RAG milik M29).

## 1. Urutan pengajaran yang direkomendasikan

Urutan mengikuti spesifikasi (9 anchor wajib, tidak ada yang dibuang). Durasi total 150 menit.

| # | Anchor | Isi pokok | Lab / gambar | Menit |
|---|---|---|---|---|
| 1 | `s-prompt-dasar` | Anatomi prompt (peran, tugas, konteks, format, contoh); instruksi positif dan spesifik; memisahkan data dari instruksi dengan tag; prompt chaining; prinsip yang konsisten di tiga vendor | G1 | 15 |
| 2 | `s-few-shot` | Zero-, one-, few-shot (Brown dkk. 2020); sensitivitas urutan (Lu dkk.), format (Sclar dkk.), bias label (Zhao dkk.); contoh mengajarkan format lebih dari label (Min dkk.); many-shot dan batasnya | `lab-sensitivitas-prompt` | 20 |
| 3 | `s-desain-system-prompt` | System prompt sebagai spesifikasi perilaku; "right altitude"; struktur bagian; versi di kode; uji regresi; mengubah system prompt membatalkan cache | — | 15 |
| 4 | `s-anggaran-konteks` | Komponen yang memakan konteks; token tersembunyi tool; thinking dan keluaran di jendela yang sama; tarif konteks panjang (272K OpenAI, 200K xAI, 100K Haiku 5.5) | `lab-anggaran-konteks`, G2 | 15 |
| 5 | `s-kegagalan-konteks` | Kurva-U Lost in the Middle; RULER, NoLiMa; context rot; distraksi; panjang saja sudah merugikan; pola 2025–2026 | `lab-posisi-konteks-3d`, G3 | 20 |
| 6 | `s-caching` | KV state awalan; syarat identik; breakpoint; TTL; harga per vendor; titik impas; latensi | `lab-prompt-caching`, G4 | 20 |
| 7 | `s-compaction` | Potong, ringkas, sunting (context editing), compaction server; pertumbuhan O(n²) vs ringkasan berkala; konflik dengan cache | `lab-compaction`, G5 | 20 |
| 8 | `s-memori-luar` | Catatan dan berkas di luar konteks; memory tool; just-in-time retrieval; kapan konteks, berkas, atau RAG | G6 | 10 |
| 9 | `s-optimasi-prompt` | APE, OPRO, DSPy, MIPROv2, GEPA; evaluasi prompt; kapan layak | — | 15 |

Catatan urutan:
- `lab-anggaran-konteks` dibuka paling atas di `s-anggaran-konteks`, tetapi readout-nya bermakna tanpa klik (preset "agent coding" langsung tampil). Bila builder ingin lab pembuka di awal halaman, pakai lab ini di kotak "pertanyaan pemandu" sebagai cuplikan, lalu versi lengkapnya di bagian 4.
- `lab-sensitivitas-prompt` sengaja ditaruh di `s-few-shot` (bukan di `s-optimasi-prompt`), supaya pembaca merasakan masalahnya sebelum melihat solusi otomatisnya. Di `s-optimasi-prompt` cukup tautan balik "ingat sebaran akurasi di lab sensitivitas".
- `lab-prompt-caching` memakai ulang angka harga dari sidecar yang sama dengan `lab-anggaran-konteks` (satu snapshot bertanggal).
- Jembatan wajib: `s-memori-luar` → M29 `s-kenapa-rag` dan M33 `s-memori-berkas`; `s-optimasi-prompt` → M40; `s-caching` → M39 (prefix caching di sisi server) dan M45 (harga rinci); `s-desain-system-prompt` → M22 (template chat, system prompt) dan M43 (prompt injection, sudut pertahanan).

## 2. Penjelasan konsep inti

### 2.1 Anatomi prompt (`s-prompt-dasar`)

**Intuisi.** Model bahasa melanjutkan teks. Prompt adalah seluruh teks (dan token khusus) yang mendahului jawaban: instruksi operator, riwayat, dokumen, hasil tool, pertanyaan. Model tidak punya akses ke maksud yang tidak tertulis. Anthropic memakai analogi "brilliant but new employee who lacks context on your norms and workflows", dengan uji praktis: tunjukkan prompt ke rekan yang tidak tahu konteksnya; bila ia bingung, model juga bingung (Prompting best practices, dibaca 24 Des 2026).

**Definisi kerja.** *Prompt* = urutan token masukan untuk satu pemanggilan model. Pada API chat, prompt dirender dari struktur `tools` + `system`/`developer` + `messages` menjadi satu deret token lewat template chat (M22). Lima komponen yang lazim:

| Komponen | Isi | Letak yang disarankan vendor |
|---|---|---|
| Peran / identitas | siapa asisten, gaya, tujuan | system/developer, paling awal (OpenAI: "Identity"; Google: "Place essential behavioral constraints, role definitions (persona), and output format requirements in the System Instruction or at the very beginning of the user prompt") |
| Tugas / instruksi | apa yang harus dilakukan, urutan langkah, batasan | system/developer |
| Konteks / data | dokumen, hasil retrieval, data pengguna | dokumen panjang di atas pertanyaan (Anthropic, Google); OpenAI: konteks "usually best positioned near the end of your prompt" sesudah instruksi dan contoh, karena berubah per permintaan |
| Contoh (few-shot) | pasangan input → output | dibungkus tag `<example>`; konsisten formatnya |
| Format keluaran | struktur, panjang, skema | instruksi eksplisit; untuk struktur ketat pakai structured output (M26) |

Perhatikan bahwa "konteks di akhir" (OpenAI) dan "dokumen di atas, pertanyaan di akhir" (Anthropic, Google) tidak bertentangan: keduanya menaruh bagian yang **stabil** di depan dan bagian yang **berubah per permintaan** di belakang, dan keduanya menaruh pertanyaan sesudah data panjang. Pola ini juga yang membuat prompt caching bekerja (§2.6).

**Prinsip yang konsisten di tiga vendor** (kutipan di §5.6):
1. *Jelas, langsung, spesifik.* "Claude responds well to clear, explicit instructions" (Anthropic); "Be precise and direct" (Google).
2. *Beri alasan, bukan hanya larangan.* Contoh Anthropic: "NEVER use ellipses" kalah efektif dibanding "Your response will be read aloud by a text-to-speech engine, so never use ellipses…"; model menggeneralisasi dari alasan.
3. *Instruksi positif.* "Tell Claude what to do instead of what not to do" (Anthropic): ganti "jangan pakai markdown" dengan "tulis dalam paragraf prosa yang mengalir".
4. *Pisahkan bagian dengan pembatas.* Tag XML (`<instructions>`, `<context>`, `<document index="1">`) atau heading Markdown. OpenAI: XML "can help delineate where one piece of content … begins and ends"; Google: "Choose one format and use it consistently within a single prompt".
5. *Contoh yang relevan, beragam, konsisten* (§2.2).
6. *Ukur.* Anthropic menaruh prasyarat sebelum prompt engineering: kriteria sukses yang jelas dan cara mengujinya secara empiris. OpenAI menyarankan mem-pin snapshot model dan membangun "tests and evaluation suites".

**Memisahkan data dari instruksi.** Data yang datang dari luar (dokumen, email, hasil web, hasil tool) dibungkus tag dan diperlakukan sebagai data. Ini memperjelas struktur bagi model dan mengurangi salah tafsir. Ini **bukan** pertahanan yang cukup terhadap prompt injection; pertahanan berlapis dibahas di M43 (sudut pertahanan). Halaman Anthropic tentang pesan system di tengah percakapan juga menulis bahwa tempat itu "Not a place for untrusted content" (R22).

**Prompt chaining.** Memecah tugas menjadi beberapa pemanggilan berurutan; keluaran satu langkah menjadi masukan langkah berikutnya. Anthropic (Des 2026): karena adaptive thinking dan orkestrasi subagent, model menangani sebagian besar penalaran bertahap secara internal; chaining eksplisit tetap berguna "when you need to inspect intermediate outputs or enforce a specific pipeline structure". Pola paling umum: draf → tinjau terhadap kriteria → perbaiki, tiap langkah satu panggilan API yang bisa dicatat dan dievaluasi.

**Contoh angka.** Prompt klasifikasi sederhana di lab sensitivitas: 4 contoh berformat `Ulasan: …\nSentimen: …` = 92 token Qwen2.5 (prefix), lalu tiap item uji ±12–18 token. Seluruh "pengetahuan tugas" model berasal dari 92 token itu.

**Miskonsepsi.** "Prompt engineering adalah mencari kata ajaib." Bukti melawan: (1) tiga vendor menulis prinsip struktural yang sama, bukan mantra; (2) sensitivitas terhadap perubahan kecil (§2.2) justru alasan untuk **mengevaluasi**, bukan alasan untuk berburu frasa; (3) OpenAI dan Anthropic menyebut teknik bisa berbeda antar snapshot model, jadi "kata ajaib" yang bekerja hari ini tidak dijamin bekerja besok.

### 2.2 Few-shot dan sensitivitasnya (`s-few-shot`)

**Intuisi.** Contoh di prompt menunjukkan ruang label, gaya input, dan format jawaban. Model meniru pola. Karena model meniru, ia juga meniru hal yang tidak dimaksudkan: urutan label, panjang, kata yang sering muncul.

**Definisi (GPT-3; istilah *In-context learning* milik M14).** Zero-shot: deskripsi tugas lalu soal. One-shot: deskripsi + satu contoh. Few-shot: deskripsi + K contoh sebanyak muat di jendela konteks. Tidak ada pembaruan bobot. Contoh angka bersumber (R14): GPT-3 175B LAMBADA zero/one/few = 76,2 / 72,5 / 86,4%. One-shot lebih rendah dari zero-shot: format contoh memengaruhi hasil.

**Bukti sensitivitas (sumber primer, dibuka):**
- *Urutan* — Lu dkk. 2022 (ACL; arXiv 2104.08786): urutan contoh bisa membedakan "near state-of-the-art and random guess performance"; ada di semua ukuran model; urutan bagus untuk satu model tidak menular ke model lain. Metode entropi mereka memberi perbaikan relatif 13% pada 11 tugas klasifikasi.
- *Format, contoh, urutan* — Zhao dkk. 2021 (ICML; arXiv 2102.09690): akurasi bisa bervariasi "from near chance to near state-of-the-art". Penyebab: bias model ke label tertentu (label mayoritas di contoh, label yang dekat dengan akhir prompt, token yang umum di data pretraining). Kalibrasi kontekstual menaikkan akurasi rata-rata GPT-3 dan GPT-2 "up to 30.0% absolute".
- *Format "palsu"* — Sclar dkk. 2024 (ICLR; arXiv 2310.11324): perubahan format yang tidak mengubah makna (pemisah, kapitalisasi, spasi) memberi selisih "up to 76 accuracy points" pada LLaMA-2-13B; sensitivitas tetap ada walau model diperbesar, contoh ditambah, atau model di-instruction-tune; peringkat format hanya berkorelasi lemah antar model. Rekomendasi: laporkan rentang kinerja lintas format (alat FormatSpread).
- *Apa yang sebenarnya dipelajari dari contoh* — Min dkk. 2022 (EMNLP; arXiv 2202.12837): mengganti label contoh secara acak "barely hurts performance" pada tugas klasifikasi dan pilihan ganda (12 model, termasuk GPT-3). Yang penting: ruang label, distribusi teks input, dan format urutan.
- *Many-shot* — Agarwal dkk. 2024 (NeurIPS; arXiv 2404.11018): ratusan sampai ribuan contoh memberi peningkatan besar pada banyak tugas dan bisa mengalahkan bias pretraining, tetapi biaya inferensi naik linear dan manfaatnya berbeda antar model.

**Panduan vendor tentang jumlah contoh.** Anthropic: "Include 3–5 examples for best results", contoh harus relevan, beragam, dan terstruktur dalam `<example>`. Google: "We recommend to always include few-shot examples", tetapi "if you include too many examples, the model may start to overfit the response to the examples", dan format semua contoh harus sama "especially paying attention to XML tags, white spaces, newlines, and example splitters". OpenAI: tunjukkan "a diverse range of possible inputs with the desired outputs".

**Rumus kalibrasi kontekstual (Zhao dkk. 2021).** Misalkan model memberi vektor peluang label \(\hat{\mathbf p}\) untuk input uji, dan \(\hat{\mathbf p}_{cf}\) untuk input "kosong makna" seperti `N/A` dengan prompt yang sama. Bias prompt terlihat pada \(\hat{\mathbf p}_{cf}\) yang tidak seragam. Kalibrasi:
$$ \mathbf q = \operatorname{softmax}\!\big(W\hat{\mathbf p} + \mathbf b\big),\qquad W = \operatorname{diag}(\hat{\mathbf p}_{cf})^{-1},\ \ \mathbf b = \mathbf 0 . $$
Contoh angka: \(\hat{\mathbf p}_{cf} = (0{,}7;\ 0{,}3)\) untuk (positif, negatif). Input uji memberi \(\hat{\mathbf p} = (0{,}6;\ 0{,}4)\). Tanpa kalibrasi: positif. Dengan kalibrasi: \(W\hat{\mathbf p} = (0{,}6/0{,}7;\ 0{,}4/0{,}3) = (0{,}857;\ 1{,}333)\) → negatif. Model yang "condong positif" karena prompt-nya dikoreksi. (Rumus ini cukup sebagai kotak "untuk yang penasaran"; API frontier 2026 umumnya tidak lagi mengembalikan logprobs, M26.)

**Contoh angka dari mesin ini** (Qwen2.5-0.5B base, 48 ulasan, 121 varian; rincian §7.5):
- Himpunan 4 contoh yang sama, 24 urutan: F1 43–47 benar (89,6–97,9%), F2 42–46, F4 43–48, F5 43–47. Seluruh 96 varian: 42–48 (87,5–100%), median 45.
- Bias label terakhir (pola Zhao dkk.): bila contoh terakhir positif, model memprediksi "positif" lebih sering (F1: 51,7% vs 43,8% item; proporsi sebenarnya 50%).
- Satu contoh saja (k = 1): contoh positif tunggal menggeser model ke "positif" (60–62,5% prediksi positif, 42–44 benar); contoh negatif tunggal 45–46 benar.
- Jumlah contoh: rata-rata k = 1 91,4%, k = 2 97,6%, k = 4 95,7%, k = 8 95,1%; k = 8 dengan urutan berbeda masih 43–48 benar. Menambah contoh tidak menghapus sensitivitas urutan.
- Zero-shot dengan instruksi satu baris: 43–45 benar (89,6–93,8%). Pada tugas semudah ini few-shot hanya sedikit lebih baik; pelajarannya: ukur dulu sebelum menambah contoh.

**Miskonsepsi.** "Makin banyak contoh makin baik." Faktanya: (a) peningkatan dari few-shot ke many-shot nyata pada sebagian tugas (Agarwal dkk.), tetapi (b) setiap contoh memakan anggaran konteks dan biaya linear, (c) Google memperingatkan overfit ke contoh, (d) Anthropic menyarankan 3–5, dan (e) di lab, kurva akurasi terhadap k tidak monoton dan sebarannya bergantung pada contoh mana yang dipilih (§7.5). Contoh juga bisa *mengunci* model ke pola yang tidak diinginkan, misalnya selalu menjawab dengan panjang atau label yang sama dengan contoh terakhir.

### 2.3 System prompt sebagai spesifikasi perilaku (`s-desain-system-prompt`)

Istilah *System prompt* milik M22 (format chat); modul ini membahas desainnya.

**Intuisi.** System prompt adalah kontrak perilaku aplikasi. Ia dibaca setiap giliran, jadi setiap kalimatnya berbiaya dan berpengaruh. Seperti kode, ia harus bisa dibaca, diuji, diberi versi, dan di-rollback.

**"Right altitude" (Anthropic, Sep 2025).** Dua kegagalan: (1) logika if-else rapuh yang di-hardcode di prompt, "creates fragility and increases maintenance complexity over time"; (2) panduan kabur yang "falsely assumes shared context". Ketinggian yang tepat: "specific enough to guide behavior effectively, yet flexible enough to provide the model with strong heuristics". Disarankan membagi prompt menjadi bagian (`<background_information>`, `<instructions>`, `## Tool guidance`, `## Output description`), mulai dari prompt minimal dengan model terbaik, lalu menambah instruksi dan contoh berdasarkan mode kegagalan yang ditemukan saat pengujian. Catatan penting dari sumber yang sama: "minimal does not necessarily mean short".

**Versi dan pengujian (praktik resmi).** OpenAI (panduan Prompt engineering, Des 2026): simpan prompt produksi di kode aplikasi; "Add representative fixtures, tests, and evaluation checks before changing production prompts"; rilis perubahan lewat feature flag. Pin snapshot model. Anthropic: tetapkan kriteria sukses dan uji empiris sebelum mengoptimalkan prompt.

**Resep pengujian (aturan praktis, diturunkan dari sumber di atas):**
1. Kumpulkan 30–200 kasus uji representatif, termasuk kasus tepi dan kasus yang dulu gagal (regresi).
2. Definisikan metrik otomatis bila bisa (cocok persis, skema valid, rubrik juri model; M40).
3. Setiap perubahan prompt = commit baru + jalankan suite; bandingkan berpasangan dengan versi lama.
4. Laporkan rentang, bukan satu angka (Sclar dkk.): jalankan beberapa variasi format atau seed.
5. Ubah satu hal per eksperimen.

**Biaya mengubah system prompt di tengah percakapan.** Hierarki cache Anthropic `tools → system → messages`: mengubah definisi tool membatalkan seluruh cache; mengubah system membatalkan cache system dan messages. Solusi resmi pada model yang mendukung: tambahkan pesan `role: "system"` di tengah `messages` (M22), atau untuk tool: blok `tool_addition` dengan header beta `inline-tools-2026-09-15`. Pada OpenAI, mulai GPT-6.2 parameter `instructions` ditaruh **sesudah** `input` dan ditagih pada tarif input tanpa cache di setiap permintaan; instruksi yang dipakai ulang sebaiknya di pesan `developer` pertama.

**Contoh angka.** System prompt 3.000 token dikirim pada 50 giliran = 150.000 token input. Dengan cache (Opus 5.6): satu kali tulis 1,25× (3.750 setara) + 49 kali baca 0,05× (49 × 3.000 × 0,05 = 7.350 setara) = 11.100 token-setara, ±7,4% dari 150.000. Mengubah satu kata di system prompt pada giliran 25 berarti menulis ulang cache untuk seluruh awalan yang ada sesudahnya.

### 2.4 Konteks sebagai anggaran (`s-anggaran-konteks`)

**Intuisi.** Context window adalah satu anggaran bersama untuk semua yang masuk **dan** keluar pada satu permintaan. Anthropic: "Everything in the request counts toward the context window: the system prompt, every message in `messages` (including tool results, images, and documents), and your tool definitions. The output Claude generates for the turn, including its extended thinking, counts too."

**Persamaan anggaran.** Untuk satu permintaan:
$$ \underbrace{S + T_{\text{tool}} + H + D}_{\text{input } I} \; + \; R_{\text{think}} + O \;\le\; W , $$
dengan \(S\) system prompt, \(T_{\text{tool}}\) definisi tool (termasuk prompt tool tersembunyi vendor), \(H\) riwayat (pesan + hasil tool + thinking lama yang dipertahankan), \(D\) dokumen, \(R_{\text{think}}\) thinking giliran ini, \(O\) jawaban, \(W\) context window. Sisa untuk dokumen: \(D_{\max} = W - S - T_{\text{tool}} - H - R_{\text{think}} - O\).

Batas tambahan per vendor:
- OpenAI GPT-6.3 Astra: \(W = 1.050.000\), input maks 922.000, keluaran maks 128.000.
- Anthropic (Opus/Sonnet/Haiku 5.5–5.6, Fable 5.2): jendela 1M, keluaran maks 128K; thinking adalah bagian dari `max_tokens`.
- Gemini Carbon: jendela gabungan input+output 1.048.576; keluaran default 65.536 (sampai 1.048.576 dengan long decode).

**Token tersembunyi dari tool (Anthropic, tabel resmi 24 Des 2026).** Begitu `tools` diisi, API menambahkan system prompt tool: 285 token (Opus 5.6, Sonnet 5.6, `tool_choice` auto/none), 286 (Opus 5.5, Sonnet 5.5, Haiku 5.5), 675 (Opus 4.7). Tool bawaan menambah lagi: bash 325 token, text editor 974 token (model Claude 4.7 ke atas), toolset computer use ±4.500, toolset browser ±6.600. Server MCP: Anthropic (Nov 2025) menghitung 58 tool dari lima server ±55.000 token (GitHub 35 tool ±26K, Slack 11 tool ±21K, Sentry ±3K, Grafana ±3K, Splunk ±2K) dan pernah melihat "tool definitions consume 134K tokens before optimization".

**Thinking memakan jendela.** Pada Claude Opus 4.5+, Sonnet 4.6+, Haiku 5.5, Fable, dan Mythos, blok thinking giliran lama **dipertahankan** secara default dan dihitung sebagai input (Context windows, Des 2026). Thinking ditagih sebagai keluaran (FACTS M25).

**Contoh angka wajib (agent coding pada Claude Opus 5.6, dihitung `labs_ref.py`):**

| Komponen | Token | Catatan |
|---|---:|---|
| System prompt | 3.000 | asumsi |
| Prompt tool tersembunyi | 285 | resmi, Opus 5.6 |
| bash + text editor | 1.299 | 325 + 974, resmi |
| 58 tool MCP | 54.984 | 948 per tool ≈ total ±55K Anthropic |
| Riwayat 30 giliran | 97.500 | 30 × (150 user + 600 asisten + 2.500 hasil tool) |
| Dokumen | 0 | belum dimasukkan |
| Cadangan thinking | 32.000 | asumsi |
| Cadangan jawaban | 8.000 | asumsi |
| **Terpakai** | **197.068** | 19,7% dari 1M |
| **Sisa untuk dokumen** | **802.932** | |

Tool dan riwayat (154.068 token) sudah 3,9× lebih besar daripada thinking + jawaban. Pada model lokal 32.768 token (Qwen2.5-0.5B) agent yang sama tidak muat sama sekali; pada model 260K (512 token) bahkan satu dokumen pendek 300 token + jawaban 112 token sudah menghabiskan jendela.

**Tarif konteks panjang (dibaca 24 Des 2026).** OpenAI: "Above 272,000 input tokens, Long rates apply to all input and output tokens in that request" (Astra $16/$60 vs $8/$40). xAI Grok 4.7: tarif standar $2/$6; permintaan yang melewati 200K token ditagih tarif lain ("We charge different rates for requests which exceed the 200K context window"); angka tarif panjangnya ($4/$12 di catatan awal) belum terverifikasi ulang (§15.1). Anthropic Haiku 5.5: prompt >100.000 token → $0,50/$2,50 vs $0,10/$0,50, dan cache read/write ikut dihitung ke panjang prompt. Anthropic Claude 4.6+ selain Haiku 5.5: "A 900k-token request is billed at the same per-token rate as a 9k-token request". Gemini 4 (Carbon/Neon/Helium): satu tarif; Gemini 3.1 Pro Preview masih bertingkat di 200K. Contoh: agent di atas tanpa token tool khusus Anthropic (285 tersembunyi + 1.299 bash/text editor) ditambah dokumen 120.000 token di GPT-6.3 Astra → input 275.484 > 272.000, sehingga **seluruh** permintaan ditagih tarif Long.

**Satuan.** Anthropic: "1M tokens is roughly 555k words or 2.5M Unicode characters on the current tokenizer" (FACTS R00). Rasio token per kata untuk Bahasa Indonesia berbeda; tautkan ke M06.

**Miskonsepsi.** "Konteks sejuta token berarti tinggal masukkan semuanya." Jawaban di §2.5: kualitas menurun, biaya dan latensi naik, ambang tarif bisa terlewati, dan isi yang tidak relevan menjadi distraksi.

### 2.5 Kegagalan pada konteks panjang (`s-kegagalan-konteks`)

**Intuisi.** Kemampuan menampung token tidak sama dengan kemampuan memakainya. Ada tiga gejala yang perlu dibedakan: (1) **posisi**: informasi di tengah lebih jarang dipakai; (2) **panjang**: kinerja turun saat input memanjang walau informasinya ada; (3) **distraksi**: isi mirip-tapi-salah atau tidak relevan menyesatkan.

**(1) Lost in the Middle — Liu dkk. (arXiv 2307.03172; diterima di TACL).** QA multi-dokumen NaturalQuestions-Open: k dokumen Wikipedia (10, 20, 30), tepat satu berisi jawaban, posisinya digeser. Kurva berbentuk U: "models are often much better at using relevant information that occurs at the very beginning (primacy bias) and very end of contexts (recency bias)". Angka asli (Lampiran G, akurasi):

| Model (20 dokumen) | posisi 1 | 5 | 10 | 15 | 20 | closed-book | oracle |
|---|---|---|---|---|---|---|---|
| GPT-3.5-Turbo | 75,8 | 57,2 | 53,8 | 55,4 | 63,2 | 56,1 | 88,3 |
| GPT-3.5-Turbo (16K) | 75,7 | 57,3 | 54,1 | 55,4 | 63,1 | 56,0 | 88,6 |
| Claude-1.3 | 59,9 | 55,9 | 56,8 | 57,2 | 60,1 | 48,3 | 76,1 |
| LongChat-13B (16K) | 68,6 | 57,4 | 55,3 | 52,5 | 55,0 | 35,0 | 83,4 |
| MPT-30B-Instruct | 53,7 | 51,8 | 52,2 | 52,7 | 56,3 | 31,5 | 81,9 |

Bacaan: GPT-3.5-Turbo dengan dokumen jawaban di tengah (53,8%) lebih buruk daripada tanpa dokumen sama sekali (56,1%). Panjang input rata-rata hanya 1.476 / 2.946 / 4.419 token (10/20/30 dokumen, tokenizer GPT-3.5); jadi efek ini muncul jauh sebelum "konteks panjang" ukuran 2026. Model 2023 ini sudah usang; angka dipakai sebagai **bukti historis pola**, bukan sebagai gambaran model hari ini.

**(2) Panjang saja sudah merugikan.**
- RULER (Hsieh dkk. 2024, arXiv 2404.06654): 17 model, 13 tugas; hampir sempurna di NIAH biasa, tetapi "only half of them can maintain satisfactory performance at the length of 32K" walau semua mengaku ≥32K.
- NoLiMa (Modarressi dkk. 2025, arXiv 2502.05167; ICML 2025): jarum dan pertanyaan minim tumpang-tindih kata. 13 model yang mengaku ≥128K: pada 32K, 11 model turun di bawah 50% skor konteks pendeknya; GPT-4o dari 99,3% ke 69,7%.
- Chroma "Context Rot" (Hong, Troynikov, Huber; 14 Jul 2025): 18 model termasuk GPT-4.1, Claude 4, Gemini 2.5, Qwen3; "performance grows increasingly unreliable as input length grows", termasuk tugas menyalin kata berulang. LongMemEval: prompt terfokus ±300 token vs penuh ±113K token (306 soal); semua model jauh lebih baik pada versi terfokus. Temuan tak terduga: haystack yang **diacak** memberi hasil lebih baik daripada esai yang runtut, konsisten di 18 model.
- Du dkk. 2025 (arXiv 2510.05381; EMNLP Findings): 5 model; walau semua bukti relevan bisa di-retrieve sempurna, kinerja turun 13,9–85% saat input memanjang, bahkan bila token tak relevan diganti spasi atau di-mask. Mitigasi sederhana: minta model **mengutip ulang bukti** sebelum menjawab (+ hingga 4% untuk GPT-4o di RULER).
- Istilah resmi vendor: Anthropic menulis di dokumentasi Context windows, "As token count grows, accuracy and recall degrade, a phenomenon known as *context rot*." Penjelasan arsitekturalnya (n² relasi pasangan token, distribusi data latih yang didominasi urutan pendek) di blog Anthropic adalah **penjelasan vendor**, bukan teorema; tulis sebagai hipotesis yang masuk akal.

**(3) Distraksi.** Shi dkk. 2023 (ICML; arXiv 2302.00093) GSM-IC: menambahkan informasi tak relevan ke soal matematika SD menurunkan akurasi "dramatically"; mitigasi: self-consistency dan instruksi untuk mengabaikan informasi tak relevan. Chroma 2025: dampak distractor tidak seragam dan makin besar seiring panjang input; keluarga Claude cenderung abstain, GPT cenderung berhalusinasi saat ada distractor (pengamatan Chroma, model 2025).

**Pola 2025–2026: berubah antar generasi.**
- Veseli dkk. 2025 (arXiv 2508.07479): dengan panjang input relatif terhadap jendela, efek Lost in the Middle "is strongest when inputs occupy up to 50% of a model's context window"; di atas itu primacy melemah, recency tetap, sehingga muncul bias jarak: lebih baik bila informasi dekat akhir.
- Zhang dkk. 2026 (arXiv 2605.23170, Mei 2026), GSM8K dengan tugas ditanam di tengah vs akhir pada 8K/32K/64K (N = 50 per sel): dengan filler "with_solutions", Qwen 2.5-7B turun 84–94 poin, MiMo-v2-Flash −88 poin pada 64K, sedangkan rilisan baru DeepSeek-V4-Pro (−2/−2/−4), Kimi-K2.6, dan GLM-5.1 hampir kebal; MiMo-V2.5-Pro mempersempit −88 menjadi −32. Tetapi dengan filler "questions_only_v2", keempat rilisan baru tetap turun 16–56 poin. Diagnostik: menyalin tugas ke akhir mengembalikan akurasi tengah ke ±4 poin dari akhir (pada 8K).
- Zhang dkk. 2026 (arXiv 2605.07127, "The Position Curse"): model bisa menemukan jarum di ratusan ribu token tetapi gagal mengambil item ke-2 dari belakang dalam daftar pendek; contoh: Claude Opus 4.6 salah menunjuk baris kedua dari terakhir pada potongan kode dua baris "most of the time".
- Vendor tidak lagi menaruh NIAH/RULER di tabel utama rilis flagship (audit Zhang dkk. 2026 atas empat rilis), jadi pembaca harus menguji sendiri pada beban kerjanya.

**Rekomendasi bersumber.** Taruh dokumen panjang di atas dan pertanyaan di akhir (Anthropic: "Queries at the end can improve response quality by up to 30 percent in tests"; Google: "Place your specific instructions or questions at the very end"); minta kutipan bukti dulu (Anthropic, Du dkk.); kirim konteks terfokus bila bisa (Chroma); pisahkan pekerjaan ke subagent berkonteks bersih (M33).

**Miskonsepsi.** "Model 2026 sudah bebas dari masalah posisi." Data 2026 menunjukkan perbaikan besar pada sebagian kondisi dan penurunan besar pada kondisi lain. Klaim yang jujur: letak dan kemasan informasi tetap memengaruhi peluang dipakai; ukur pada tugas sendiri.

### 2.6 Prompt caching (`s-caching`)

**Intuisi.** Saat memproses prompt (prefill), model menghitung key dan value untuk setiap token di setiap layer (KV cache, M13/M17). Bila permintaan berikutnya diawali token yang **persis sama**, state itu bisa dipakai ulang; hanya sisanya yang dihitung. OpenAI: "The prompt cache stores key-value (KV) tensors, not the tokens themselves." Karena attention bersifat kausal, KV token ke-i hanya bergantung pada token 1..i; satu token berbeda di posisi j membuat semua KV sesudah j tidak sah.

**Mengapa vendor memberi TTL dan menagih penulisan.** KV state besar. Contoh dari FACTS R17: Llama 3.1 8B menyimpan 128 KiB per token (bf16); awalan 50.000 token = 50.000 × 131.072 byte = 6,10 GiB. Menyimpan itu di memori GPU/RAM/SSD selama menit sampai jam berbiaya; karena itu ada masa berlaku dan tarif tulis.

**Syarat dan aturan per vendor (dokumentasi resmi, 24 Des 2026; tabel lengkap §5.2):**
- *Anthropic.* Opt-in dengan `cache_control`: otomatis (satu field di level atas; breakpoint mengikuti blok terakhir) atau eksplisit per blok, maksimal 4 breakpoint. Urutan awalan `tools` → `system` → `messages`. Tulis hanya terjadi di breakpoint; baca mencari mundur maksimal 20 blok ("lookback window"). Minimal 512 token (model 5.x kecuali Sonnet 5), 1.024 (Opus 4.8, Sonnet 5, Sonnet 4.6), 2.048 (Opus 4.7, Mythos Preview), 4.096 (Opus 4.5/4.6, Haiku 4.5). TTL 5 menit (default, disegarkan gratis tiap dipakai) atau 1 jam; masa berlaku dihitung dari **awal** permintaan. "Cache hits require 100 percent identical prompt segments." Cache antarorganisasi tidak pernah dibagi. Entri baru tersedia setelah respons pertama mulai: permintaan paralel harus menunggu yang pertama.
- *OpenAI.* Otomatis untuk model yang didukung. GPT-5.6+: mode implisit (breakpoint di akhir pesan eligible terakhir) atau eksplisit (`prompt_cache_options.mode = "explicit"` + `prompt_cache_breakpoint`), maksimal 4 tulis per permintaan; minimal 1.024 token terlihat; TTL minimum 30 menit (default) atau 12 jam (`prompt_cache_options.ttl`); `prewarm` untuk menyiapkan cache tanpa keluaran. Cache tinggal di mesin tertentu; trafik >15 permintaan/menit bisa dialihkan ke mesin lain. Model sebelum GPT-5.6: `prompt_cache_key` untuk routing, `prompt_cache_retention` (`in_memory` atau `24h`).
- *Google Gemini 4.* Hanya caching implisit (eksplisit `cachedContents` tidak didukung), minimal 4.096 token, diskon baca 95%, tanpa biaya simpan; TTL "best-effort" hingga 24 jam di RAM, plus SSD terenkripsi hingga 12 jam. "The first token that differs between two requests breaks the cache for everything after it." Mulai 12 Jan 2027: tulis 1,25× dengan TTL minimum 5 menit.
- *DeepSeek.* Cache disk otomatis; unit awalan dibentuk di akhir input dan akhir keluaran tiap permintaan, di awalan bersama yang terdeteksi, dan pada interval token tetap; hit harus mencocokkan unit secara penuh; dibersihkan "within a few hours to a few days".
- *xAI.* Otomatis; disarankan `prompt_cache_key` atau header `x-grok-conv-id`.

**Penurunan biaya (hitungan wajib).** Misalkan n permintaan, awalan stabil P token, sufiks baru q token, keluaran o token; harga input p, keluaran p_o (per token); pengali tulis w dan baca c relatif terhadap p. Semua permintaan datang dalam TTL.
$$ C_{\text{tanpa}} = n(P+q)\,p + n\,o\,p_o $$
$$ C_{\text{dengan}} = \big[\,w + (n-1)\,c\,\big] P\,p + n\,q\,p + n\,o\,p_o $$
Bagian awalan saja: rasio \( \dfrac{w + (n-1)c}{n} \to c \) bila \(n\) besar. Titik impas (bagian awalan): \( w + (n-1)c < n \iff n > \dfrac{w-c}{1-c} \).

| w | c | n impas | arti |
|---|---|---|---|
| 1,25 | 0,10 | 1,28 | untung mulai permintaan ke-2 |
| 1,25 | 0,05 | 1,26 | idem |
| 2,0 (Anthropic 1 jam) | 0,10 | 2,11 | untung mulai permintaan ke-3 |
| 2,5 (OpenAI 12 jam) | 0,05 | 2,58 | untung mulai permintaan ke-3 |

Cek terhadap dokumen OpenAI: satu tulis + satu baca = 1,25 + 0,1 = 1,35× (vs 2×); satu tulis + sembilan baca = 2,15× (vs 10×). Cocok.

**Contoh angka (dihitung `labs_ref.py`, harga 24 Des 2026).** P = 50.000, q = 500, o = 800, n = 20:

| Model, setelan | Tanpa cache | Dengan cache | Hemat |
|---|---:|---:|---:|
| Claude Opus 5.6, 5 menit (p $4, w 1,25, c 0,05, p_o $20) | $4,36 | $0,80 | 81,7% |
| Claude Opus 5.6, 1 jam (w 2) | $4,36 | $0,95 | 78,2% |
| Claude Opus 5.6, tiap permintaan lewat TTL | $4,36 | $5,36 | **−22,9%** |
| GPT-6.3 Astra, 30 menit ($8, w 1,25, c 0,05, $40) | $8,72 | $1,60 | 81,7% |
| GPT-6 Luna, 30 menit ($0,10, c 0,1, $0,50) | $0,109 | $0,0248 | 77,3% |
| Gemini Carbon, implisit (tanpa biaya tulis s.d. 11 Jan 2027) | $4,36 | $0,75 | 82,8% |

**Latensi.** Cache mengurangi waktu prefill, bukan waktu membangkitkan token. Angka bersumber yang tersedia berasal dari pengumuman beta Anthropic 14 Agustus 2024 (Claude 3.5 Sonnet era): "Chat with a book" 100.000 token TTFT 11,5 dtk → 2,4 dtk (−79%); many-shot 10.000 token 1,6 → 1,1 dtk (−31%); percakapan 10 giliran ±10 → ±2,5 dtk (−75%). OpenAI menulis bahwa TTL minimum "does not guarantee that every request reuses stored KV tensors or has lower latency". Di lab, latensi dimodelkan dari token yang harus diproses dan diberi label ilustratif kecuali saat memakai tiga titik Anthropic 2024.

**Yang membatalkan cache (daftar resmi gabungan).** Mengubah definisi tool (atau urutannya, OpenAI), mengubah system prompt, mengganti model, mengubah `tool_choice` (Anthropic: hanya cache messages), menambah/menghapus gambar, mengubah konfigurasi thinking atau effort (bergantung model; OpenAI menyediakan `configuration_update` dan Anthropic pesan system per-pesan untuk mengubah effort tanpa merusak awalan), menyalakan web search atau citations (Anthropic), mode `speed` (Anthropic), compaction dan pemotongan riwayat, serta konten dinamis di depan (tanggal, jam, ID pengguna). Template chat yang menyisipkan tanggal (`strftime_now`) atau membuang thinking lama juga mematahkan awalan (R22).

**Contoh "satu karakter" (o200k_base, `awalan_rusak.py`).** System prompt 77 token. Baris "Waktu sekarang: 2026-12-24 10:15." di **awal**: mengganti menit 15 → 16 membuat token pertama yang berbeda di indeks 14, jadi hanya 14 token awalan yang bisa dipakai ulang. Baris yang sama di **akhir**: 75 dari 77 token tetap sama. Spasi ganda di "7  hari": token pertama berbeda di indeks 42 (61 vs 62 token). Pada prompt nyata 50.000 token, "jam di awal" berarti hampir 50.000 token ditulis ulang setiap menit.

**Keamanan dan privasi (sudut pertahanan).** Cache tidak dibagi antarorganisasi (Anthropic, OpenAI, Gemini per proyek). OpenAI menyarankan kunci cache terpisah per pelanggan agar akuntansi jelas dan untuk mencegah "cache-hit probing across users". Detail ancaman di M43.

**Miskonsepsi.** "Cache bekerja selama isi prompt mirip." Salah: yang dicocokkan adalah **awalan token identik** sampai breakpoint (Anthropic: hash kumulatif; Gemini: dari token pertama). Prompt yang 99% mirip tetapi berbeda di token ke-15 hanya memakai ulang 14 token. Cache juga tidak mengubah keluaran: "Prompt caching has no effect on output token generation" (Anthropic).

### 2.7 Compaction dan context editing (`s-compaction`)

**Intuisi.** Percakapan agent terus tumbuh. Ada empat cara menjaganya tetap muat: **memotong** (buang yang paling lama), **meringkas** (ganti riwayat lama dengan ringkasan), **menyunting** (hapus bagian tertentu, misalnya hasil tool lama atau thinking lama), dan **memindahkan ke luar** (catatan/berkas, §2.8). Semuanya membuang sesuatu.

**Pertumbuhan riwayat (penurunan wajib).** Giliran t mengirim ulang seluruh riwayat: system S, lalu (t−1) pasangan user u + asisten a, lalu pesan user baru u:
$$ I_t = S + (t-1)(u+a) + u . $$
Total input kumulatif n giliran:
$$ \sum_{t=1}^{n} I_t = n(S+u) + (u+a)\sum_{t=1}^{n}(t-1) = n(S+u) + (u+a)\,\frac{n(n-1)}{2} = O(n^2). $$
Cek numerik (S = 5.000, u = 200, a = 800, n = 50): 50 × 5.200 + 1.000 × 1.225 = 260.000 + 1.225.000 = **1.485.000** token; giliran terakhir mengirim 54.200 token. Untuk n = 100: 5.470.000 token (≈3,7× lipat untuk 2× giliran).

*Dengan cache append-only* (baca \(I_{t-1}\) pada c, tulis bagian baru \(a+u\) pada w): \( C \approx w\,I_1 + \sum_{t=2}^{n}\big[c\,I_{t-1} + w(u+a)\big] \). Untuk contoh di atas dengan c = 0,1, w = 1,25: 210.830 token-setara (7,0× lebih murah), tetapi tetap kuadratik dan tetap menghabiskan jendela.

*Dengan ringkasan tiap m giliran* (riwayat diganti ringkasan s token; n = Km):
$$ \sum I_t = K\,m(S+u) + s\,m(K-1) + (u+a)\,K\,\frac{m(m-1)}{2} \;\approx\; n\Big(S+u+s+\tfrac{(u+a)(m-1)}{2}\Big) = O(n\,m). $$
Cek: m = 10, s = 1.500, n = 50 → 260.000 + 60.000 + 225.000 = **545.000**; input maksimum 15.700 per giliran. Biaya panggilan peringkas (4 kali, input ±15.000–16.500 dan keluaran 1.500) menambah ±64.500 input dan 6.000 keluaran. Untuk n = 100: 1.105.000 vs 5.470.000.

**Fitur API (24 Des 2026; parameter lengkap §4).**
- *Anthropic compaction:* (a) **on-demand** (beta `compact-2026-09-04`, parameter level atas `compaction`): aplikasi meminta ringkasan; respons berisi satu blok `compaction` (teks ringkasan yang bisa dibaca + signature) yang menggantikan pesan yang diringkas; ada varian yang mempertahankan giliran terakhir verbatim dan varian latar belakang. (b) **ambang token** (beta `compact-2026-01-12`, strategi `compact_20260112` di `context_management.edits`): default mulai 150.000 token input, minimal 50.000, opsi `pause_after_compaction`, `instructions` (prompt ringkasan pengganti). (c) Ringkasan buatan sendiri. Dokumen resmi menyarankan on-demand bila tersedia, dan menulis alasan compaction: "it keeps the active context small, because response quality degrades as a conversation grows".
- *Anthropic context editing* (beta `context-management-2025-06-27`): `clear_tool_uses_20250919` (default `trigger` 100.000 token input, `keep` 3 pasangan tool terakhir, opsi `clear_at_least`, `exclude_tools`, `clear_tool_inputs`) dan `clear_thinking_20251015` (`keep` default 1 giliran thinking bila strategi dipakai). Diterapkan di server sebelum prompt sampai ke model; aplikasi tetap memegang riwayat utuh.
- *OpenAI compaction:* server-side lewat `context_management: [{"type": "compaction", "compact_threshold": 200000}]` di `/responses`; pemicu eksplisit item `{"type": "compaction_trigger"}`; endpoint stateless `POST /v1/responses/compact`. Item compaction terenkripsi, "opaque and not intended to be human-interpretable"; sesudahnya item sebelum compaction boleh dibuang untuk mengurangi latensi.
- *OpenAI Agents API* (beta publik 10 Sep 2026): compaction dikelola harness; sejak 30 Okt 2026 berjalan di latar belakang secara default (`compaction.async`), "may increase token usage".

**Trade-off yang harus diajarkan.**
1. *Apa yang hilang.* Memotong: fakta lama hilang total. Meringkas: detail dan fakta berprioritas rendah hilang; ringkasan bisa salah. Menyunting hasil tool: model kehilangan bukti mentah, tetapi tool call-nya masih terlihat (default Anthropic). Catatan: hanya yang dicatat yang selamat.
2. *Cache.* OpenAI: compaction "can change the prefix, so the first request after compaction may reuse less of the previous cache"; Anthropic: tool result clearing "invalidates cached prompt prefixes", gunakan `clear_at_least` agar penghapusan sepadan dengan biaya tulis ulang. Thinking yang dipertahankan menjaga cache; thinking yang dihapus memutus cache di titik itu.
3. *Bukti empiris campuran.* Anthropic (blog Sep 2025) menyebut compaction "the first lever" dan menyarankan menyetel prompt ringkasan dengan memaksimalkan recall dulu. Talk AI Engineer 2026 (Towards AI, 17 Agu 2026; klaim pembicara pada satu aplikasi tutor): 97% token dilayani dari cache, sehingga compaction harus mengecilkan konteks >50× untuk balik modal; riwayat penuh mengingat detail spesifik 95% vs 32% sesudah diringkas; "doing nothing" menang pada recall, biaya, dan latensi sekaligus, tetapi di perangkat lokal berjendela 32K, menyimpan semuanya tidak mungkin.

**Miskonsepsi.** "Compaction selalu menghemat." Dengan cache baca 0,05×, mengirim ulang 100.000 token ter-cache berbiaya setara 5.000 token; ringkasan 20.000 token yang ditulis ulang (1,25×) setara 25.000 token. Ringkasan baru menguntungkan bila ia cukup kecil atau jendela memang hampir penuh.

### 2.8 Memori di luar konteks (`s-memori-luar`)

**Intuisi.** Context window adalah memori kerja; berkas, basis data, dan indeks adalah memori jangka panjang. Agent menulis catatan ke luar konteks dan membacanya kembali saat perlu.

**Bentuk resmi.**
- *Structured note-taking* (Anthropic, Sep 2025): agent menulis catatan yang "persisted to memory outside of the context window" lalu ditarik kembali kemudian.
- *Memory tool* Anthropic `memory_20250818` (beta 29 Sep 2025; tanpa header beta sejak 17 Feb 2026 menurut release notes): Claude meminta operasi berkas pada direktori `/memories` (melihat, membuat, `str_replace`, dan seterusnya); **aplikasi** yang menjalankan operasi itu pada penyimpanan miliknya. Wajib membatasi path ke `/memories` (path traversal). Dokumen: "Claude automatically checks its memory directory before starting a task."
- *Just-in-time retrieval* (Anthropic): simpan identifier ringan (path, query, URL) dan muat data saat dibutuhkan lewat tool; Claude Code memakai hibrida: berkas CLAUDE.md dimuat di awal, sisanya dicari saat perlu.
- *Subagent* dengan konteks bersih yang mengembalikan ringkasan "often 1,000-2,000 tokens" (Anthropic); detail di M33.

**Kapan memakai yang mana (aturan praktis, disusun dari sumber di atas dan M29/M33):**

| Kebutuhan | Pilihan | Alasan |
|---|---|---|
| Info kecil, dipakai di hampir semua giliran (aturan, preferensi tetap) | taruh di konteks (system prompt, di-cache) | murah bila ter-cache, selalu tersedia |
| Status kerja yang berubah (rencana, progres, keputusan) | berkas catatan yang ditulis dan dibaca agent | tahan compaction, bisa diperiksa manusia |
| Korpus besar, sebagian kecil relevan per pertanyaan | retrieval (RAG, M29) | hanya potongan relevan yang masuk |
| Dokumen tunggal yang harus dipahami utuh | konteks panjang (+ cache) | relasi antarbagian dibutuhkan |
| Riwayat percakapan panjang | compaction + catatan | sisa ringkas + fakta penting tercatat |

**Contoh angka.** Simulator §7.4: menyimpan 3 giliran terakhir + berkas catatan (fakta berprioritas ≥ 2) menyelamatkan 8 dari 10 fakta dengan input maksimum 3.162 token per giliran, dibanding 18.900 token tanpa compaction.

**Miskonsepsi.** "Model mengingat percakapan kemarin." API stateless: "each text generation request is independent and stateless" (OpenAI, Conversation state). Bahkan dengan `previous_response_id`, "all previous input tokens for responses in the chain are billed as input tokens". Fitur memori produk bekerja dengan menyimpan catatan di luar model lalu menyuntikkannya kembali ke konteks; bobot model tidak berubah.

### 2.9 Optimasi prompt otomatis (`s-optimasi-prompt`)

**Intuisi.** Bila prompt adalah parameter teks dan kita punya metrik, kita bisa mencari prompt yang memaksimalkan metrik itu dengan bantuan LLM, seperti mencari hyperparameter.

**Formulasi.** Diberi program LM \(\Phi\) dengan prompt \(\pi\) (instruksi + contoh), data \(D=\{(x_i,y_i)\}\), dan metrik \(\mu\):
$$ \pi^\star = \arg\max_{\pi\in\Pi}\ \frac{1}{|D|}\sum_{i}\mu\big(\Phi_\pi(x_i),\,y_i\big). $$
Ruang \(\Pi\) diskrit dan tidak terdiferensialkan, jadi dipakai pencarian: LLM mengusulkan kandidat, kandidat dievaluasi pada minibatch, yang baik dipertahankan.

**Metode (sumber primer, status 24 Des 2026).**
| Metode | Tahun | Gagasan | Klaim penulis | Status |
|---|---|---|---|---|
| APE (Zhou dkk., arXiv 2211.01910) | 2022 | LLM mengusulkan kumpulan instruksi, pilih yang skornya tertinggi | setara/lebih baik dari instruksi anotator pada 19/24 tugas | gagasan dasar; jarang dipakai langsung |
| OPRO (Yang dkk., arXiv 2309.03409) | 2023 | LLM sebagai optimizer: prompt memuat solusi sebelumnya + skornya | hingga +8% GSM8K, hingga +50% Big-Bench Hard vs prompt manusia | kode di google-deepmind/opro |
| DSPy (Khattab dkk., arXiv 2310.03714) | 2023 | program LM deklaratif (signature, modul) dikompilasi oleh optimizer terhadap metrik | GPT-3.5 > few-shot standar lebih dari 25% | `dspy` 3.5.1 (18 Des 2026, MIT); 3.0.0 = 12 Agu 2025 |
| MIPRO / MIPROv2 (Opsahl-Ong dkk., arXiv 2406.11695) | 2024 | usulan instruksi berbasis data dan program + model surrogate (Bayesian) atas instruksi dan contoh | lebih baik di 5 dari 7 program, hingga +13% (Llama-3-8B) | optimizer DSPy |
| TextGrad (Yuksekgonul dkk., arXiv 2406.07496) | 2024 | "gradien" berupa umpan balik teks dari LLM | GPQA GPT-4o 51% → 55% | paket `textgrad` 0.1.8 (26 Mar 2025), tanpa rilis sesudahnya |
| GEPA (Agrawal dkk., arXiv 2507.19457) | 2025 | refleksi bahasa alami atas jejak + seleksi Pareto | +6% rata-rata vs GRPO (hingga +20%) dengan hingga 35× lebih sedikit rollout; >10% di atas MIPROv2 | `dspy.GEPA`; paket `gepa` 0.1.4 (15 Jul 2026, MIT) |

Optimizer DSPy yang terdokumentasi (Des 2026): `LabeledFewShot`, `BootstrapFewShot`, `BootstrapFewShotWithRandomSearch`, `KNNFewShot`, `COPRO`, `MIPROv2`, `SIMBA`, `GEPA`, `BootstrapFinetune`, `Ensemble`, `BetterTogether`. Panduan resmi: ±10 contoh → mulai dengan `BootstrapFewShot`; ≥200 contoh dan ≥40 percobaan → `MIPROv2`.

**Kapan layak (aturan praktis).** (1) Ada metrik otomatis yang dipercaya; (2) ada data berlabel (puluhan sampai ratusan); (3) tugas dipakai berulang dalam volume besar sehingga biaya optimasi tertutup; (4) pipeline banyak langkah yang sulit disetel manual. Tidak layak bila metriknya kabur (optimizer akan "mengakali" metrik), data sangat sedikit (overfit ke set dev), atau model akan segera diganti. Prompt hasil optimasi tetap diuji pada set uji terpisah (M40). Kaitan dengan sensitivitas (§2.2): optimizer memanfaatkan variasi yang sama yang membuat prompt rapuh, jadi hasilnya harus dilaporkan dengan interval kepercayaan.

**Miskonsepsi.** "Optimasi prompt otomatis menggantikan evaluasi." Justru sebaliknya: tanpa evaluasi yang baik, optimizer tidak punya sinyal.

## 3. Detail arsitektur & layer

Modul ini tidak punya arsitektur jaringan baru. Padanannya adalah **struktur permintaan** (urutan komponen yang dirender menjadi token) dan **struktur cache/memori**. Tabel di bawah dipakai untuk G1, G2, G4.

### 3.1 Struktur satu permintaan agent (urutan render dan akuntansi token)

| Urutan | Komponen | Operasi | Parameter API (contoh) | Ukuran token (contoh §2.4) | Stabil antar giliran? |
|---|---|---|---|---|---|
| 0 | Instruksi tersembunyi vendor | ditambahkan API | — (Anthropic: system prompt tool 285 token pada Opus 5.6; OpenAI: "hidden OpenAI system content", tidak dihitung ke minimum cache) | 285 | ya |
| 1 | Definisi tool | dirender ke awal prompt | `tools` | 56.283 (bawaan 1.299 + 58 MCP 54.984) | ya, bila tidak diubah |
| 2 | System / developer | instruksi operator | `system` (Anthropic), pesan `developer` (OpenAI), `system_instruction` (Gemini) | 3.000 | ya |
| 3 | Riwayat | pesan user, asisten, hasil tool, thinking lama | `messages` / `input` | 97.500 (30 giliran) | tumbuh di belakang (append-only) |
| 4 | Dokumen / konteks per permintaan | data | blok `document`, teks | 0–802.932 | biasanya berubah |
| 5 | Pesan user terakhir | pertanyaan | pesan terakhir | ±150 | berubah |
| 6 | Thinking giliran ini | dibangkitkan | `output_config.effort` (Anthropic), `reasoning.effort` (OpenAI) | cadangan 32.000 | — |
| 7 | Jawaban | dibangkitkan | `max_tokens` / `max_output_tokens` | cadangan 8.000 | — |

Hierarki cache Anthropic mengikuti urutan 1 → 2 → 3: perubahan di satu tingkat membatalkan tingkat itu dan semua sesudahnya. OpenAI dan Gemini mencocokkan awalan token dari depan dengan logika yang sama.

### 3.2 Unit cache per vendor (24 Des 2026)

| Vendor | Unit yang dicocokkan | Tempat breakpoint | Maks tulis per permintaan | Minimum | Masa berlaku |
|---|---|---|---|---|---|
| Anthropic | hash kumulatif awalan sampai blok breakpoint; lookback 20 blok | `cache_control` otomatis (blok terakhir) atau per blok | 4 breakpoint | 512 token (model 5.x kecuali Sonnet 5: 1.024) | 5 menit (disegarkan saat dipakai) / 1 jam |
| OpenAI GPT-5.6+ | awalan sampai breakpoint eligible; dicari dari yang terpanjang (2 pertama + 50 terakhir eksplisit, implisit, ≤20 akhir pesan sebelumnya) | implisit: akhir pesan eligible terakhir; eksplisit: `prompt_cache_breakpoint` | 4 tulis | 1.024 token terlihat | min 30 menit / 12 jam |
| Gemini 4 | awalan token dari token pertama | otomatis | — | 4.096 | best-effort ≤24 jam RAM, SSD ≤12 jam |
| DeepSeek | "cache prefix unit" utuh (akhir input, akhir output, awalan bersama, interval tetap) | otomatis | — | tidak disebut | jam sampai hari |

### 3.3 Ukuran KV state per token (mengapa cache punya TTL dan harga)

\(\text{byte/token} = 2 \times L \times n_{kv} \times d_{head} \times \text{byte per elemen}\) (K dan V; M17).

| Model | L | n_kv | d_head | KiB/token (bf16) | Awalan 50.000 token | Sumber |
|---|---|---|---|---|---|---|
| Qwen2.5-0.5B (model lab) | 24 | 2 | 64 | 12 | 0,57 GiB | config.json (dicek di cache lokal) |
| SmolLM2-135M | 30 | 3 | 64 | 22,5 | 1,07 GiB | S2 |
| Llama 3.1 8B | 32 | 8 | 128 | 128 | 6,10 GiB | FACTS R17 |
| DeepSeek-V3 (MLA, laten 512 + 64) | 61 | — | — | 68,6 | 3,27 GiB | S2 |

Model frontier tertutup tidak mempublikasikan arsitekturnya; ukuran KV mereka tidak diketahui (dinyatakan resmi: tidak dipublikasikan). Yang bisa dikatakan: vendor menjual cache dengan TTL dan tarif tulis, konsisten dengan biaya menyimpan state sebesar ini.

### 3.4 Struktur data compaction dan memori

| Fitur | Objek yang dikembalikan | Bisa dibaca manusia? | Dikirim balik bagaimana |
|---|---|---|---|
| Anthropic compaction on-demand | blok `compaction` (teks ringkasan + signature) | ya (teks) | di awal `messages`, menggantikan pesan yang diringkas, tanpa diubah |
| Anthropic compaction ambang (`compact_20260112`) | blok compaction di respons; API membuang pesan sebelum blok pada permintaan berikutnya | ya | tambahkan respons seperti biasa |
| Anthropic context editing | tidak ada objek baru; hasil tool lama diganti teks placeholder di sisi server | — | aplikasi tetap mengirim riwayat utuh |
| OpenAI compaction | item `compaction` terenkripsi | tidak ("opaque") | append ke `input`; boleh membuang item sebelumnya (kecuali memakai `previous_response_id`) |
| OpenAI `/responses/compact` | jendela konteks baru (item compaction + item yang dipertahankan) | sebagian | dipakai apa adanya; jangan dipangkas |
| Anthropic memory tool | operasi berkas `/memories/...` lewat `tool_use` | ya (berkas milik aplikasi) | hasil operasi di `tool_result` |

## 4. Kode terverifikasi & referensi fungsi

`meta.fns` modul ini kosong. Spesifikasi meminta **kartu `kind: 'api'`** untuk fitur caching dan pengelolaan konteks vendor, dengan nama parameter dari dokumentasi resmi pada tanggal riset (24 Des 2026). Semua kartu API berlabel `[tidak dijalankan: API berbayar, tanpa kunci]`; nama dan nilai disalin dari halaman yang dicek. SDK terbaru di PyPI (dicek 24 Des 2026): `anthropic` 2.25.0 (22 Des 2026), `openai` 3.76.1 (23 Des 2026), `google-genai` 3.12.0 (18 Des 2026); ketiganya **tidak** terpasang di venv kursus dan tidak perlu dipasang. Header versi Anthropic di contoh resmi: `anthropic-version: 2026-10-21`.

### 4.1 Kartu API

**K1 · Anthropic `cache_control`** — `kind: 'api'` · doc: https://platform.claude.com/docs/en/build-with-claude/prompt-caching (dicek)

| Nama | Tempat | Tipe / nilai | Default | Arti |
|---|---|---|---|---|
| `cache_control` | level atas body | `{"type": "ephemeral"}` (+ `"ttl"`) | — | caching otomatis: breakpoint di blok cacheable terakhir, ikut maju saat percakapan tumbuh; memakai 1 dari 4 slot |
| `cache_control` | pada blok konten (`tools`, `system`, `messages`) | `{"type": "ephemeral", "ttl": "5m" \| "1h"}` | `"5m"` | breakpoint eksplisit; maksimal 4 per permintaan |
| `usage.cache_creation_input_tokens` | respons | int | — | token yang ditulis ke cache |
| `usage.cache_read_input_tokens` | respons | int | — | token dibaca dari cache |
| `usage.input_tokens` | respons | int | — | token sesudah breakpoint terakhir (tidak di-cache) |

Return: tidak ada objek baru; total input = `cache_read_input_tokens + cache_creation_input_tokens + input_tokens`. Jebakan: (1) prompt di bawah minimum diproses tanpa cache **tanpa error**; cek kedua field = 0; (2) breakpoint di blok yang berubah tiap permintaan (timestamp) → tulis terus, tidak pernah baca; (3) automatic caching + 4 breakpoint eksplisit → error 400; (4) TTL dihitung dari awal permintaan, termasuk waktu streaming; (5) tidak tersedia sebagai field level atas di Bedrock `bedrock-runtime` (pakai breakpoint per blok). Fitur terkait: cache diagnostics (`diagnostics.previous_message_id` → `cache_miss_reason`), GA 23 Sep 2026.

**K2 · Anthropic `context_management.edits`** — `kind: 'api'` · doc: https://platform.claude.com/docs/en/build-with-claude/context-editing dan .../compaction-threshold (dicek)

| Strategi (`type`) | Header beta | Parameter | Default | Arti |
|---|---|---|---|---|
| `clear_tool_uses_20250919` | `context-management-2025-06-27` | `trigger` (`input_tokens` atau `tool_uses`) | 100.000 token input | mulai menghapus hasil tool lama |
| | | `keep` | 3 pasangan tool | pasangan terbaru yang dipertahankan |
| | | `clear_at_least` | tidak ada | minimum token yang harus terhapus, kalau tidak strategi dilewati (agar sepadan dengan rusaknya cache) |
| | | `exclude_tools` | tidak ada | daftar tool yang tidak pernah dihapus |
| | | `clear_tool_inputs` | `false` | ikut menghapus parameter tool call |
| `clear_thinking_20251015` | `context-management-2025-06-27` | `keep` | `{type: "thinking_turns", value: 1}` bila strategi dipakai | jumlah giliran asisten yang thinking-nya dipertahankan, atau `"all"` |
| `compact_20260112` | `compact-2026-01-12` | `trigger` | `{"type": "input_tokens", "value": 150000}`; minimal 50.000 | ambang compaction server |
| | | `pause_after_compaction` | `false` | berhenti sesudah menulis ringkasan |
| | | `instructions` | `null` | prompt ringkasan pengganti (menggantikan default sepenuhnya) |

Jebakan: tanpa strategi `clear_thinking_20251015`, default berbeda per kelas model (Opus 4.5+, Sonnet 4.6+, Haiku 5.5+, Fable, Mythos menyimpan semua thinking lama); kode lintas model sebaiknya menulis `keep` eksplisit. Context editing terjadi di server, aplikasi tetap memegang riwayat utuh. Model yang didukung termasuk `claude-fable-5-2`, `claude-opus-5-6`, `claude-sonnet-5-6`, `claude-haiku-5-5`.

**K3 · Anthropic compaction on-demand** — `kind: 'api'` · doc: https://platform.claude.com/docs/en/build-with-claude/compaction-on-demand (dicek)
- Header beta `compact-2026-09-04` (diluncurkan 14 Sep 2026). Body: `"compaction": {"type": "summarize"}` pada permintaan terpisah berisi percakapan apa adanya.
- Return: satu blok `compaction` (ringkasan teks + signature), tanpa balasan biasa; usage memuat `iterations` bertipe `compaction` (input/output token).
- Pakai: taruh blok itu **pertama** di `messages`, hapus pesan yang diringkasnya, lanjutkan. Semua permintaan berikutnya yang membawa blok itu wajib memakai header beta yang sama. `max_tokens` membatasi seluruh panggilan termasuk thinking; bila habis, tidak ada ringkasan.

**K4 · Anthropic memory tool** — `kind: 'api'` · doc: https://platform.claude.com/docs/en/agents-and-tools/tool-use/memory-tool (dicek)
- Entri `tools`: `{"type": "memory_20250818", "name": "memory"}`; tanpa skema input. Tanpa header beta sejak 17 Feb 2026 (release notes); beta pertama 29 Sep 2025.
- Operasi diminta lewat `tool_use` (misalnya `view /memories`, membuat berkas, `str_replace`); handler aplikasi menjalankannya dan mengembalikan `tool_result`. Jebakan: wajib menolak path di luar `/memories`.

**K5 · OpenAI prompt caching (Responses API)** — `kind: 'api'` · doc: https://developers.openai.com/api/docs/guides/prompt-caching (dicek)

| Nama | Tempat | Nilai | Default | Model |
|---|---|---|---|---|
| `prompt_cache_options.mode` | body | `"implicit"` \| `"explicit"` | implicit | GPT-5.6+ |
| `prompt_cache_options.ttl` | body | `"30m"` \| `"12h"` | `"30m"` | GPT-5.6+ (12h hanya Responses API; tersedia sejak 20 Okt 2026) |
| `prompt_cache_options.prewarm` | body | bool | false | GPT-5.6+ |
| `prompt_cache_breakpoint` | pada blok `input_text` di pesan input | `{"mode": "explicit", "ttl"?: ...}` | — | GPT-5.6+; tidak boleh di `instructions` level atas; `additional_tools` belum menerimanya |
| `prompt_cache_key` | body | string | — | sebelum GPT-5.6: routing; GPT-5.6+: akuntansi terpisah |
| `prompt_cache_retention` | body | `"in_memory"` \| `"24h"` | `24h` untuk organisasi tanpa ZDR (sejak 29 Mei 2026) | model sebelum GPT-5.6 |
| `usage.input_tokens_details.cached_tokens` | respons | int | — | semua |
| `usage.input_tokens_details.cache_write_tokens` | respons | int | — | bila tersedia |

Jebakan: nilai TTL yang tidak didukung → `400 invalid_request_error`; mulai GPT-6.2 `instructions` ditagih tanpa cache tiap permintaan; ganti effort lewat item `{"type": "configuration_update", "reasoning": {"effort": "high"}}` agar awalan tidak berubah.

**K6 · OpenAI compaction** — `kind: 'api'` · doc: https://developers.openai.com/api/docs/guides/compaction (dicek)
- Server-side: `context_management: [{"type": "compaction", "compact_threshold": 200000}]` pada `POST /v1/responses` (diluncurkan 10 Feb 2026). Respons memuat item compaction terenkripsi.
- Pemicu sekarang: item input terakhir `{"type": "compaction_trigger"}`.
- Stateless: `POST /v1/responses/compact` (sejak 11 Des 2025); menolak riwayat yang berisi item `configuration_update`; keluarannya dipakai utuh sebagai jendela berikutnya.
- Jebakan: `previous_response_id` + pemangkasan manual dilarang; compaction dapat menurunkan cache hit pada permintaan berikutnya.

**K7 · Google Gemini caching implisit** — `kind: 'api'` · doc: https://ai.google.dev/gemini-api/docs/caching (dicek)
- Gemini 4: hanya implisit, otomatis; tidak ada parameter untuk mengaktifkan. Field hit: `interaction.usage.total_cached_tokens` (Interactions API) atau `response.usage_metadata.cached_content_token_count` (`generateContent`, model lama). Eksplisit `caches.create(..., ttl="300s")` hanya untuk model lama. Opt-out penulisan cache berbayar disebut tersedia menjelang 12 Jan 2027.

**K8 · DeepSeek dan xAI** — `kind: 'api'`
- DeepSeek: `usage.prompt_cache_hit_tokens`, `usage.prompt_cache_miss_tokens`; tanpa parameter (https://api-docs.deepseek.com/guides/kv_cache, dicek).
- xAI: `prompt_cache_key` atau header `x-grok-conv-id` untuk memaksimalkan hit (https://docs.grok.com/developers/advanced-api-usage/prompt-caching, dicek).

**K9 · Anthropic task budgets (istilah *Anggaran tugas* milik M33; cukup kartu singkat + tautan)** — `kind: 'api'` · doc: https://platform.claude.com/docs/en/build-with-claude/task-budgets (dicek)
- Header beta `task-budgets-2026-03-13` (diluncurkan 16 Apr 2026, Opus 4.7). Body: `output_config.task_budget = {"type": "tokens", "total": N, "remaining"?: M}`; `remaining` default = `total`, dipakai untuk melanjutkan anggaran sesudah compaction buatan sendiri.
- Perilaku: model menerima hitung mundur yang disuntikkan server untuk seluruh loop agent (thinking, tool call, hasil tool, keluaran); "The countdown is visible only to the model": tidak ada field sisa anggaran di `usage`. Pesan user tanpa hasil tool memulai giliran baru dengan anggaran baru. Bersifat anjuran (advisory), bukan batas keras seperti `max_tokens`.

Fungsi milik modul lain yang dipakai kode di bawah: `transformers.AutoTokenizer.from_pretrained` (M06), `tiktoken.get_encoding` (M06). Kartu baru yang muncul di kode modul ini (bila builder membuat kartu library): `transformers.DynamicCache.batch_repeat_interleave(self, repeats: int)` — mengulang cache sepanjang dimensi batch secara in-place (`[introspeksi]`, transformers 5.27.1). Catatan: output model 5.27.1 punya field `cache`; `past_key_values` masih jalan sebagai alias deprecated dengan peringatan.

### 4.2 Contoh permintaan vendor `[tidak dijalankan: API berbayar]`

```python
# Anthropic: awalan stabil (tool + system + dokumen) di-cache 1 jam, sisanya otomatis; tool result lama dihapus.
client.beta.messages.create(
    model="claude-opus-5-6", max_tokens=8000,
    betas=["context-management-2025-06-27"],
    tools=TOOLS,                                        # jangan diubah selama sesi
    system=[{"type": "text", "text": SYSTEM_PROMPT},
            {"type": "text", "text": DOKUMEN_PANJANG,
             "cache_control": {"type": "ephemeral", "ttl": "1h"}}],
    messages=riwayat,                                   # append-only
    cache_control={"type": "ephemeral"},                # breakpoint otomatis di blok terakhir
    context_management={"edits": [{"type": "clear_tool_uses_20250919",
                                   "trigger": {"type": "input_tokens", "value": 100000},
                                   "keep": {"type": "tool_uses", "value": 3},
                                   "clear_at_least": {"type": "input_tokens", "value": 5000}}]},
)
# OpenAI: instruksi + dokumen dengan breakpoint 12 jam, sesi 30 menit, compaction server di 200K.
client.responses.create(
    model="gpt-6.3-astra",
    prompt_cache_options={"mode": "explicit", "ttl": "30m"},
    input=[{"role": "developer", "content": [{"type": "input_text", "text": INSTRUKSI_DAN_REFERENSI,
             "prompt_cache_breakpoint": {"mode": "explicit", "ttl": "12h"}}]},
           *riwayat, {"role": "user", "content": pertanyaan}],
    context_management=[{"type": "compaction", "compact_threshold": 200000}],
    store=False,
)
```
Bentuk objek `trigger`, `keep` (`{"type": "tool_uses", "value": 3}`), `clear_at_least`, dan `exclude_tools` disalin dari contoh resmi halaman Context editing (contoh resmi memakai `trigger` 30.000; default tanpa `trigger` adalah 100.000).

### 4.3 Kalkulator biaya cache `[dijalankan]` (Python 3.12, tanpa dependensi)

Rancangan `code/caching_biaya.py` (inti dari `.work/scratch/riset-M27/code/labs_ref.py`):
```python
def cost_cache(P, q, o, n, p_in, p_out, w, c, ttl_ok=True):
    """P awalan stabil, q sufiks baru, o keluaran, n permintaan; harga per 1M token; w/c pengali tulis/baca."""
    tanpa = (n*(P+q)*p_in + n*o*p_out)/1e6
    if ttl_ok:
        dengan = (w*P*p_in + (n-1)*c*P*p_in + n*q*p_in + n*o*p_out)/1e6
    else:   # tiap permintaan datang sesudah cache kedaluwarsa
        dengan = (n*w*P*p_in + n*q*p_in + n*o*p_out)/1e6
    return tanpa, dengan, 100*(1 - dengan/tanpa)

def breakeven(w, c): return (w - c)/(1 - c)
```
Keluaran nyata:
```
opus56_P50k_q500_o800_n20_5m       (4.36, 0.8, 81.65)
opus56_sama_tapi_tiap_permintaan_lewat_TTL (4.36, 5.36, -22.94)
opus56_1h                          (4.36, 0.95, 78.21)
astra_P50k_q500_o800_n20_30m       (8.72, 1.6, 81.65)
luna_P50k_q500_o800_n20_30m        (0.109, 0.02475, 77.29)
carbon_implisit_sekarang           (4.36, 0.75, 82.8)
breakeven w1.25 c0.1 = 1.2778 | w1.25 c0.05 = 1.2632 | w2 c0.1 = 2.1111 | w2.5 c0.05 = 2.5789
openai_doc_check 1 tulis+1 baca = 1.35 ; 1 tulis+9 baca = 2.15
```

### 4.4 Pertumbuhan riwayat `[dijalankan]`
```python
def growth(S, u, a, n, m=None, s=0, c=None, w=None):
    I, hist, summ = [], 0, 0
    for t in range(1, n+1):
        I.append(S + summ + hist + u)
        hist += u + a
        if m and t % m == 0:
            summ, hist = s, 0
    eff = None if c is None else w*I[0] + sum(c*I[t-1] + w*(I[t]-I[t-1]) for t in range(1, n))
    return dict(last=I[-1], total=sum(I), eff_cache=eff)
```
Keluaran: `S5000_u200_a800_n50` → last 54.200, total 1.485.000 (= rumus tertutup 1.485.000); dengan cache c 0,1 w 1,25 → 210.830; ringkas m 10 s 1.500 → last 15.700, total 545.000; n 100 → 5.470.000 vs 1.105.000.

### 4.5 Awalan rusak karena satu karakter `[dijalankan]` (tiktoken 0.14.0, `o200k_base`)
```python
enc = tiktoken.get_encoding("o200k_base")
A1 = "Waktu sekarang: 2026-12-24 10:15.\n" + inti      # inti = 61 token kebijakan toko
A2 = "Waktu sekarang: 2026-12-24 10:16.\n" + inti
# first_diff -> (len A1, len A2, indeks token pertama yang berbeda)
```
Keluaran: `jam_di_awal (77, 77, 14)`, `jam_di_akhir (77, 77, 75)`, `spasi_ganda (61, 62, 42)`; 14 token awal A1: `W|aktu| sekarang|:| |202|6|-|12|-|24| |10|:`. Di browser, lab memakai `TXT.tok` dengan aset `tok-modern` (o200k) milik M06 sehingga angka ini bisa dicocokkan.

### 4.6 Proyek `project/llm_mini/context_budget.py` `[dijalankan]` (uji asap draf)
Antarmuka yang diusulkan (draf lengkap di `.work/scratch/riset-M27/code/context_budget_draft.py`):
```python
@dataclass
class Message: role: str; content: str; pinned: bool = False
def n_tokens(tok, text) -> int
def budget(tok, window, system, tools, history, documents, reserve_think=0, reserve_output=1024,
           overhead_per_message=4) -> BudgetReport      # parts, used, free, over
def truncate_history(tok, history, max_tokens, overhead_per_message=4) -> list[Message]   # buang tertua, hormati pinned
def compact(tok, history, summarize, trigger, keep_last=4, overhead_per_message=4) -> list[Message]
```
Uji asap dengan tiktoken o200k sebagai pengganti tokenizer proyek (tokenizer M06 belum dibangun saat riset):
```
anggaran: {'system': 6, 'tools': 12, 'history': 2675, 'documents': 0, 'thinking': 0} terpakai 3205 sisa 4987 melebihi False
potong: 41 -> 30 pesan; pesan pertama tetap: Nama saya Sari, angg
compact: 41 -> 6 pesan; token riwayat 308
```
`overhead_per_message = 4` adalah aturan praktis; builder mengganti dengan hitungan template chat nyata (M22 mencatat 23–94 token untuk percakapan tiga giliran, bergantung template).

### 4.7 Pengukuran sensitivitas `[dijalankan]` (inferensi CPU, tanpa training)
Skrip `code/sensitivitas_cpu.py` (draf: `.work/scratch/riset-M27/code/sensitivitas_cpu.py`), torch 2.16.0+cpu, transformers 5.27.1, `Qwen/Qwen2.5-0.5B` revisi `060db6499f32faf8b98477b0a26969ef7d8b9987` (Apache-2.0). Inti teknik: prefix contoh dihitung sekali, KV cache-nya diulang untuk 48 item (prompt caching versi lokal), skor = log-prob token pertama label (`Ġposit` vs `Ġneg`) di posisi terakhir query.
```python
out = model.model(input_ids=torch.tensor([pids]), use_cache=True)
cache = out.cache                          # 5.27.1: field 'cache'; 'past_key_values' alias deprecated
cache.batch_repeat_interleave(B)           # ulang KV prefix untuk B item
h = model.model(input_ids=inp,             # sufiks ber-padding kanan
                attention_mask=torch.cat([torch.ones(B, P, dtype=torch.long), smask], 1),
                cache=cache, use_cache=True).last_hidden_state
hl = h[torch.arange(B), lens - 1].float()  # posisi token terakhir tiap item
lp = torch.log_softmax(hl @ W.T, -1)[:, lab_ids]   # W = embedding terikat (fp32)
```
Pemeriksaan yang lolos: tokenisasi gabungan prefix+query sama dengan sambungan dua tokenisasi terpisah (assert), label pertama berbeda untuk kelima format. Waktu: ±7–8 detik per varian (48 item) dengan 4 thread; 121 varian dibagi 6 proses ≤ 165 detik. Hasil di §7.5 dan sidecar `sensitivitas_prompt`.

### Kartu tambahan dari kode modul (orchestrator, gelombang 5)

**`anthropic.memory_tool`**: `"tools": [{"type": "memory_20250818", "name": "memory"}]` (dokumentasi resmi platform.claude.com/docs/en/agents-and-tools/tool-use/memory-tool, dibaca riset 24 Des 2026 menurut kartu M27; tidak dijalankan karena API berbayar; kartu ditambahkan orchestrator 26 Des 2026; tipe `memory_20250818` juga tercantum di dokumentasi yang dibundel skill claude-api). Tool bawaan untuk menyimpan dan membaca berkas memori di luar context window.

**`gemini.implicit_caching`**: tidak ada parameter untuk mengaktifkan; hit terbaca di `interaction.usage.total_cached_tokens` (Interactions API) atau `response.usage_metadata.cached_content_token_count` (generateContent) (dokumentasi resmi ai.google.dev/gemini-api/docs/caching, dibaca riset 24 Des 2026 menurut kartu M27; tidak dijalankan karena API berbayar; kartu ditambahkan orchestrator 26 Des 2026).

**`deepseek-xai.prompt_cache`**: DeepSeek tanpa parameter, respons memuat `usage.prompt_cache_hit_tokens` dan `usage.prompt_cache_miss_tokens`; xAI memakai `prompt_cache_key` atau header `x-grok-conv-id` (dokumentasi resmi api-docs.deepseek.com/guides/kv_cache dan docs.grok.com/developers/advanced-api-usage/prompt-caching, dibaca riset 24 Des 2026 menurut kartu M27; tidak dijalankan karena API berbayar; kartu ditambahkan orchestrator 26 Des 2026).

**`torch.Tensor.argmax`**: `argmax(dim=None, keepdim=False) -> LongTensor` (docstring; signature dicek di venv kursus (torch 2.16.0+cpu, numpy 2.5.5, pandas 3.1.2, pydantic 2.14.4, Python 3.12.10); kartu ditambahkan orchestrator 26 Des 2026 setelah builder M27 memakainya). Indeks nilai terbesar sepanjang `dim`; dipakai `code/sensitivitas_cpu.py` untuk membaca label yang dipilih model dari logit.

## 5. Angka penting & praktik industri

Semua angka dibaca 24 Des 2026 dari dokumentasi resmi kecuali disebut lain. Harga dalam USD per 1 juta token, tarif Standard. Harga berubah: lab menampilkan komponen "sumber · tanggal".

### 5.1 Batas konteks (preset `lab-anggaran-konteks`)

| Model (ID) | Context window | Input maks | Keluaran maks | Ambang tarif panjang | Sumber |
|---|---|---|---|---|---|
| Claude Fable 5.2 (`claude-fable-5-2`) | 1M | — | 128K | tidak ada | models overview (FACTS R00) |
| Claude Opus 5.6 (`claude-opus-5-6`) | 1M | — | 128K | tidak ada | idem |
| Claude Sonnet 5.6 (`claude-sonnet-5-6`) | 1M | — | 128K | tidak ada | idem |
| Claude Haiku 5.5 (`claude-haiku-5-5`) | 1M | — | 128K | prompt > 100.000 | pricing Anthropic |
| GPT-6.3 Astra (`gpt-6.3-astra`) | 1.050.000 | 922.000 | 128.000 | input > 272.000 | halaman model + pricing OpenAI |
| GPT-6 Luna (`gpt-6-luna`) | 1.050.000 | 922.000 | 128.000 | input > 272.000 | S1/FACTS R00 + pricing |
| Gemini Carbon (`gemini-4-carbon`) | 1.048.576 (gabungan input+output) | — | 65.536 default; 1.048.576 dengan long decode | tidak ada | halaman model Gemini |
| Grok 4.7 (`grok-4.7`) | 500K | — | — | permintaan > 200K ("exceed the 200K") | docs.grok.com models + grok-4.7 |
| Qwen2.5-0.5B (lokal, model lab) | 32.768 | — | — | — | config.json `max_position_embeddings` |
| SmolLM2-135M (lokal) | 8.192 | — | — | — | config.json |
| stories260K (model 260K kursus) | 512 | — | — | — | FACTS §3 |

Anthropic menulis jendela "1M" tanpa angka persis; lab menampilkan 1.000.000 dengan catatan "1M menurut Anthropic". Untuk Gemini Neon/Helium, S1 mencatat 1M dengan default 64K keluaran per permintaan, tetapi halaman modelnya tidak dibuka ulang di riset ini (lihat §15).

### 5.2 Harga dan aturan prompt caching (sidecar `harga_cache`)

| Model | Input | Tulis cache | Baca cache (pengali) | Output | TTL | Minimum |
|---|---|---|---|---|---|---|
| Claude Fable 5.2 | 8 | 10 (5m) / 16 (1h) | 0,20 (0,025×) | 40 | 5 menit / 1 jam | 512 |
| Claude Opus 5.6 | 4 | 5 / 8 | 0,20 (0,05×) | 20 | 5m / 1h | 512 |
| Claude Sonnet 5.6 | 2 | 2,50 / 4 | 0,10 (0,05×) | 10 | 5m / 1h | 512 |
| Claude Haiku 5.5 (≤100K prompt) | 0,10 | 0,125 / 0,20 | 0,01 (0,1×) | 0,50 | 5m / 1h | 512 |
| Claude Haiku 5.5 (>100K prompt) | 0,50 | 0,625 / 1 | 0,05 (0,1×) | 2,50 | 5m / 1h | 512 |
| GPT-6.3 Astra (≤272K) | 8 | 10 (30m) / 20 (12h) | 0,40 (0,05×) | 40 | min 30 menit / 12 jam | 1.024 |
| GPT-6.3 Astra (>272K) | 16 | 20 / 40 | 0,80 | 60 | idem | 1.024 |
| GPT-6.2 Sol (≤272K) | 2 | 2,50 / 5 | 0,10 (0,05×) | 10 | idem | 1.024 |
| GPT-6.1 Terra (≤272K) | 1 | 1,25 / 2,50 | 0,05 (0,05×) | 5 | idem | 1.024 |
| GPT-6 Luna (≤272K) | 0,10 | 0,125 / 0,25 | 0,01 (0,1×) | 0,50 | idem | 1.024 |
| Gemini Carbon | 4 | 0 (1,25× mulai 12 Jan 2027) | 0,20 (0,05×) | 20 | best-effort ≤24 jam | 4.096 |
| Gemini Neon | 3 | idem | 0,15 | 15 | idem | 4.096 |
| Gemini Helium | 1,50 | idem | 0,075 | 7,50 | idem | 4.096 |
| Grok 4.7 (≤200K) | 2 | — | 0,50 (0,25×) | 6 | otomatis | tidak disebut |
| `deepseek-flash` off-peak (R25) | 0,15 (miss) | — | 0,003 (hit) | 0,60 | jam–hari | tidak disebut |

Catatan baca: (1) OpenAI menulis tarif tulis "not an additive fee": token input ditagih pada salah satu tarif (tanpa cache, baca, atau tulis). (2) Pada OpenAI, ambang 272K dihitung "including cached input". (3) Pada Anthropic Haiku 5.5, cache read/write ikut dihitung ke panjang prompt untuk ambang 100K. (4) Pengali Anthropic bertumpuk dengan diskon Batch dan data residency. (5) Harga cache DeepSeek berasal dari R25 (dibaca dari api-docs.deepseek.com pada tanggal yang sama), tidak dibuka ulang.

### 5.3 Token tersembunyi dan overhead tool (Anthropic, resmi)

| Item | Token |
|---|---|
| System prompt tool, Opus 5.6 / Sonnet 5.6 (auto, none) | 285 |
| idem Opus 5.5 / Sonnet 5.5 / Haiku 5.5 | 286 (Haiku 5.5 any/tool: 406) |
| idem Opus 4.7 | 675 (any/tool 804) |
| Tool bash (Claude 4.7+) | 325 |
| Tool text editor `text_editor_20250728` (Claude 4.7+) | 974 |
| Toolset computer use `computer_toolset_20260801` | ±4.500 (±4.520–4.590) |
| Toolset browser `browser_toolset_20260801` | ±6.600 |
| 58 tool MCP dari 5 server (blog Anthropic, 24 Nov 2025) | ±55.000 |
| Tool definitions sebelum optimasi (pengamatan internal Anthropic) | 134.000 |
| Tool Search Tool: 77K → 8,7K token di awal sesi (−85%); akurasi MCP Opus 4.5 79,5% → 88,1% (klaim Anthropic, internal) | — |

### 5.4 Angka kegagalan konteks (bersumber; sidecar `posisi_konteks`)

- Liu dkk. 2023/2024: GPT-3.5-Turbo 20 dokumen 75,8 → 53,8 (tengah) → 63,2%; closed-book 56,1%; oracle 88,3%; panjang input rata-rata 2.946 token.
- RULER 2024: 17 model, 13 tugas; separuh model yang mengaku ≥32K tidak memuaskan di 32K.
- NoLiMa 2025: 13 model; pada 32K, 11 model < 50% skor pendeknya; GPT-4o 99,3 → 69,7%.
- Chroma 2025: 18 model; LongMemEval terfokus ±300 token vs penuh ±113K token (306 soal); 69 dari 194.480 panggilan (0,035%) ditolak model.
- Du dkk. 2025: penurunan 13,9–85% walau retrieval sempurna (5 model).
- Zhang dkk. 2026 (Positional Failures): penurunan tengah vs akhir 2 sampai 94 poin bergantung model, panjang, dan jenis filler (tabel di §7.2).

### 5.5 Praktik industri (dinyatakan resmi, dengan kutipan)

- Susun awalan stabil di depan: "Place static content (tool definitions, system instructions, context, examples) at the beginning of your prompt" (Anthropic); "Put stable developer instructions and shared reference material first" (OpenAI); "keep static fields at the top and volatile fields at the end" (Gemini).
- Riwayat append-only: "Append new messages rather than rewriting earlier turns. Summarization, compaction, or context truncation can change the prefix and reset cache reuse" (OpenAI).
- Tool stabil: nonaktifkan tool dengan `tool_choice: "none"` atau `allowed_tools` daripada menghapus definisinya (OpenAI); tool search dengan `defer_loading: true` menambah tool di akhir konteks.
- Ukur cache: OpenAI menyarankan rasio hit token = total cached tokens / total input tokens per pengguna, workspace, atau hari; Anthropic dan OpenAI menyediakan diagnostik cache-miss (Anthropic GA 23 Sep 2026; OpenAI GA 8 Sep 2026).

### 5.6 Panduan prompting resmi: prinsip yang konsisten (deliverable 4)

| Prinsip | Anthropic (Prompting best practices) | OpenAI (Prompt engineering guide) | Google (Prompting strategies) |
|---|---|---|---|
| Jelas dan spesifik | "Claude responds well to clear, explicit instructions." | "writing effective instructions for a model, such that it consistently generates content that meets your requirements" | "Be precise and direct: State your goal clearly and concisely." |
| Struktur dengan pembatas | "XML tags help Claude parse complex prompts unambiguously" | "Markdown and XML tags" untuk "logical boundaries of your prompt and context data" | "Employ clear delimiters … XML-style tags … or Markdown headings" |
| Contoh | "Include 3–5 examples for best results"; relevan, beragam, terstruktur | "show a diverse range of possible inputs with the desired outputs" | "always include few-shot examples"; waspadai overfit; format konsisten |
| Konteks panjang | "Put long-form data at the top … Queries at the end can improve response quality by up to 30 percent" | konteks "usually best positioned near the end of your prompt" (sesudah instruksi dan contoh) | "supply all the context first. Place your specific instructions or questions at the very end" |
| Peran | "Setting a role in the system prompt focuses Claude's behavior and tone" | bagian "Identity" di pesan developer | persona di System Instruction |
| Uji dan versi | prasyarat: kriteria sukses + cara uji empiris | "Pinning your production applications to specific model snapshots" + "tests and evaluation suites"; prompt di kode | "Prompt iteration strategies" |

Aturan praktis yang diturunkan (beri label "aturan praktis" di halaman): (a) mulai dari prompt minimal dan tambah berdasarkan kegagalan yang teramati; (b) satu format pembatas per prompt; (c) anggarkan konteks seperti memori: bayar hanya untuk token yang dipakai model; (d) catat versi prompt dan model bersama setiap hasil evaluasi.

## 6. Perkembangan terbaru 2025–2026

| Tanggal | Peristiwa | Sumber primer | Mengapa penting |
|---|---|---|---|
| 2024-08-14 | Anthropic: prompt caching beta (tulis +25%, baca 10%) | release notes Anthropic | asal tabel latensi −79%/−31%/−75% |
| 2024-10-01 | OpenAI: prompt caching otomatis | changelog OpenAI | caching tanpa kode |
| 2025-01-15 | Anthropic: baca otomatis dari awalan ter-cache terpanjang | release notes | cikal bakal lookback |
| 2025-02-07 | NoLiMa (arXiv 2502.05167) | arXiv | NIAH tanpa kecocokan kata |
| 2025-07-14 | Chroma "Context Rot" (18 model) + video | research.trychroma.com | istilah context rot menyebar |
| 2025-07-25 | GEPA (arXiv 2507.19457; v2 14 Feb 2026) | arXiv | optimasi prompt reflektif vs RL |
| 2025-08-10 | Veseli dkk., bias posisi bergeser mendekati batas jendela | arXiv 2508.07479 | kurva-U bergantung panjang relatif |
| 2025-08-12 | DSPy 3.0.0 | PyPI | — |
| 2025-08-13 | Anthropic: cache 1 jam tanpa header beta | release notes | TTL panjang jadi standar |
| 2025-09-29 | Anthropic: context editing (beta) + memory tool (beta); blog "Effective context engineering for AI agents" | release notes, anthropic.com/engineering | istilah context engineering versi vendor |
| 2025-10-06 | Du dkk.: panjang saja merugikan | arXiv 2510.05381 | retrieval sempurna tidak cukup |
| 2025-10-28 | Anthropic: `clear_thinking_20251015` | release notes | thinking lama ikut dikelola |
| 2025-11-13 | OpenAI: extended prompt cache retention (24 jam) | changelog | — |
| 2025-11-24 | Anthropic: compaction sisi klien di SDK; blog "advanced tool use" (55K token tool) | release notes, blog | angka overhead tool |
| 2025-12-11 | OpenAI: `/responses/compact` (bersama GPT-5.2) | changelog | compaction stateless |
| 2026-02-05 | Anthropic: compaction API server (beta, Opus 4.6) | release notes | compaction ambang 150K |
| 2026-02-10 | OpenAI: compaction server-side di Responses API | changelog | `compact_threshold` |
| 2026-02-19 | Anthropic: automatic caching (satu `cache_control` di level atas) | release notes | caching tanpa menandai blok |
| 2026-04-16 | Anthropic: task budgets beta (Opus 4.7) | release notes | anggaran token per loop agent (milik M33) |
| 2026-05-08 / 05-22 | "The Position Curse" (2605.07127); "Positional Failures" (2605.23170) | arXiv | pola posisi pada model 2026 |
| 2026-05-13 | Anthropic: cache diagnostics beta (GA 23 Sep 2026) | release notes | alasan cache miss terbaca |
| 2026-05-28 | Anthropic: pesan system di tengah percakapan (Opus 4.8) | release notes | ubah instruksi tanpa merusak cache |
| 2026-05-29 | OpenAI: `prompt_cache_retention` default `24h` (non-ZDR) | changelog | — |
| 2026-07-09 | OpenAI GPT-5.6: kontrol caching eksplisit, biaya tulis 1,25×, TTL 30 menit | changelog, guide | caching OpenAI kini berbayar tulis |
| 2026-08-17 | Talk "Context Engineering in 2026" (AI Engineer) | YouTube | compaction bisa merugikan saat cache dominan |
| 2026-08-20 / 09-08 | OpenAI: dashboard prompt caching; Prompt Cache Diagnostics GA | changelog | observabilitas cache |
| 2026-09-10 | OpenAI Agents API beta publik (compaction terkelola) | changelog | harness mengambil alih konteks (M33) |
| 2026-09-14 | Anthropic: compaction on-demand (`compact-2026-09-04`) | release notes | aplikasi memilih kapan meringkas |
| 2026-10-07 | Anthropic: baca cache Sonnet 5.5 turun ke 0,05× | release notes | tren harga baca turun |
| 2026-10-20 | OpenAI: cache 12 jam (tulis 2,5×) | changelog | TTL panjang |
| 2026-10-30 | OpenAI Agents API: compaction latar belakang default | changelog | "may increase token usage" |
| 2026-12-18 | DSPy 3.5.1 | PyPI | status optimasi prompt |
| 2027-01-12 (terjadwal) | Gemini 4: tulis cache 1,25×, TTL minimum 5 menit | docs Gemini caching | ketiga vendor besar akan menagih penulisan |

Tren yang layak dinyatakan di halaman (bersumber): (1) caching bergeser dari "diskon otomatis" ke **produk berharga dengan TTL dan tarif tulis** di ketiga vendor besar; (2) harga baca makin murah (0,025–0,05× pada model teratas Anthropic dan OpenAI); (3) pengelolaan konteks pindah ke server dan harness (compaction, context editing, diagnostik); (4) riset 2026 menunjukkan perbaikan posisi pada sebagian model baru, tetapi tidak merata.

## 7. Spesifikasi lab interaktif

Semua angka harga dan batas di lab berasal dari sidecar `research/data/R27-prompting-konteks.json` (snapshot 24 Des 2026) dan ditampilkan dengan komponen "sumber · tanggal". Semua vektor uji dihitung dengan Python di `.work/scratch/riset-M27/code/` (`labs_ref.py`, `lab3d_ref.py`, `compaction_sim.py`, `awalan_rusak.py`, `sensitivitas_cpu.py`).

### 7.1 `lab-anggaran-konteks` — Anggaran Context Window (2D, kalkulator)

**Tujuan.** Membuat pembaca menghitung isi jendela konteks satu permintaan agent. **Yang harus disadari:** definisi tool dan riwayat sering menghabiskan konteks sebelum dokumen dimasukkan; thinking dan jawaban juga memakan jendela yang sama.

**Data.** Preset model dari sidecar `batas_konteks` (window, input maks, keluaran maks, ambang tarif panjang, token tool tersembunyi): Claude Opus 5.6, Claude Haiku 5.5, GPT-6.3 Astra, Gemini Carbon, Qwen2.5-0.5B (32.768), stories260K (512). Preset skenario: "Agent coding" (default), "Chatbot dokumen", "Model lokal".

**Algoritma.**
```
tools    = (n_tool > 0 || builtin > 0) ? tool_sys[model] + builtin + n_tool * tok_per_tool : 0
history  = turns * tok_per_turn
input    = system + tools + history + docs
used     = input + thinking + output
free     = window - used
warn: input > max_in            -> "input melebihi batas input"
      used > window             -> "melebihi context window" (batang merah, sisa negatif)
      long_thr && input > long_thr -> "tarif konteks panjang: SELURUH permintaan ditagih tarif tinggi"
biaya (opsional) = input*p_in + (thinking+output)*p_out, memakai tarif panjang bila melewati ambang
```

**Kontrol.** Model (dropdown); system prompt 0–20.000 (default 3.000); jumlah tool MCP 0–150 (default 58); token per tool 100–2.000 (default 948); tool bawaan (centang bash 325, text editor 974); giliran riwayat 0–200 (default 30); token per giliran 100–10.000 (default 3.250); dokumen 0–1.000.000 (default 0); thinking 0–128.000 (default 32.000); keluaran 0–128.000 (default 8.000).

**Visual.** Batang bertumpuk horizontal sepanjang lebar = window. Warna konsisten dengan G2: system (biru), tool (ungu), riwayat (oranye), dokumen (hijau), thinking (abu), keluaran (kuning), sisa (garis putus). Garis vertikal untuk ambang tarif panjang (272.000 / 100.000) dan input maks. Readout: token per komponen, persen jendela, sisa untuk dokumen, peringatan. Tombol "tambah dokumen 50.000" untuk merasakan kapan ambang terlewati. Lab langsung menampilkan preset "Agent coding" tanpa klik.

**Vektor uji** (dari `labs_ref.py`):
1. Opus 5.6, system 3.000, 58 tool × 948, bash + text editor, 30 giliran × 3.250, dokumen 0, thinking 32.000, keluaran 8.000 → tools 56.568; riwayat 97.500; input 157.068; terpakai 197.068; sisa 802.932; tool 5,66% dan riwayat 9,75% dari jendela; tanpa peringatan.
2. GPT-6.3 Astra, sama tetapi tanpa token tool tersembunyi dan tanpa tool bawaan Anthropic (centang bash dan text editor dimatikan), dokumen 120.000 → tools 54.984; input 275.484 → peringatan tarif konteks panjang (> 272.000); terpakai 315.484; sisa 734.516.
3. Haiku 5.5, system 2.000, 10 tool × 500, 20 giliran × 1.500, dokumen 60.000, keluaran 4.000 → tools 5.286; input 97.286 (di bawah 100.000, tanpa peringatan); terpakai 101.286. Naikkan dokumen ke 63.000 → input 100.286 → peringatan tarif > 100K.
4. Qwen2.5-0.5B, system 1.000, 10 tool × 500, 10 giliran × 1.500, keluaran 1.000 → terpakai 22.000; sisa 10.768 dari 32.768.
5. stories260K, system 100, dokumen 300, keluaran 112 → terpakai 512, sisa 0; tambah 1 token → "melebihi context window".

**Kasus tepi.** Semua 0 → batang kosong, sisa = window. Sisa negatif → tampilkan angka negatif merah, bukan dipotong ke 0. Haiku 5.5: ambang 100K dihitung dari seluruh input termasuk cache. Model tanpa angka input maks (Anthropic) → jangan tampilkan garis input maks.

### 7.2 `lab-posisi-konteks-3d` — Hilang di Tengah (3D, aset nyata)

**Tujuan.** Melihat akurasi sebagai permukaan terhadap posisi informasi relevan dan panjang konteks, dari data penelitian asli. **Yang harus disadari:** letak informasi memengaruhi peluang dipakai; awal dan akhir lebih aman daripada tengah; pola ini berubah antar generasi model dan bergantung kondisi.

**Data (aset `posisi-konteks-data`, sidecar `posisi_konteks`).**
- Mode "2023 · Liu dkk.": akurasi QA multi-dokumen per posisi dokumen jawaban (Tabel 5–7 Lampiran G, arXiv 2307.03172v3) untuk GPT-3.5-Turbo (16K), Claude-1.3 (100K), LongChat-13B (16K), MPT-30B-Instruct; 10/20/30 dokumen; panjang rata-rata token (Tabel 3); closed-book dan oracle (Tabel 1).
- Mode "2026 · Zhang dkk.": akurasi tugas GSM8K di **akhir** vs **tengah** konteks pada 8K/32K/64K (Tabel 1 dan Tabel 16, arXiv 2605.23170v1; N = 50 per sel, seed 42) untuk 9 model; dua jenis filler.

**Algoritma (mode 2023).**
```
x_rel(N, idx) = idx/(N-1)        # idx dari {0,4,9}, {0,4,9,14,19}, {0,4,9,14,19,24,29}
baris(N)  : interpolasi linear sepanjang x_rel
permukaan : di antara tiga baris, interpolasi linear terhadap ln(token rata-rata)
grid      : 21 titik x × 21 titik ln(token) dari min ke max token model terpilih
titik asli: bola di koordinat (x_rel, ln token, akurasi), warna per model
bidang    : bidang transparan horizontal di closed-book (dan opsional oracle)
```
**Algoritma (mode 2026).** Untuk tiap model terpilih: dua pita 3D (akhir dan tengah) di z = 8K, 32K, 64K (sumbu log); tinggi = akurasi akhir dan akhir + drop. Sakelar filler `with_solutions` / `questions_only_v2` (yang kedua hanya untuk 4 rilis baru). Bintang untuk sel yang lolos uji Fisher berkoreksi Bonferroni (dari keterangan Tabel 1: Qwen di ketiga panjang, MiMo-v2-Flash 64K, MiMo-V2.5-Pro 64K, GLM-4.7-FlashX 64K).

**Kontrol.** Mode (2023/2026); model (multi-pilih, maks 3); sakelar bidang closed-book; sakelar "tampilkan titik asli saja"; kamera orbit. Pola 3D MEDIA-PLAN: permukaan (`V3.surface`) + bola (`V3.spheres`) + label.

**Visual.** Sumbu x "posisi dokumen jawaban (0 = awal, 1 = akhir)", sumbu z "panjang konteks (token, log)", sumbu y "akurasi (%)". Kotak sumber di pojok: "Liu dkk., TACL (arXiv 2307.03172v3), Lampiran G; model 2023" atau "Zhang dkk., arXiv 2605.23170v1 (Mei 2026), Tabel 1/16".

**Vektor uji** (`lab3d_ref.py`):
1. x_rel untuk 20 dokumen = [0; 0,2105; 0,4737; 0,7368; 1]; untuk 30 dokumen = [0; 0,1379; 0,3103; 0,4828; 0,6552; 0,8276; 1].
2. GPT-3.5-Turbo (16K), 20 dokumen, x = 0,5 → 54,23% (antara 54,1 dan 55,4).
3. GPT-3.5-Turbo (16K), x = 0, token 2.200 (antara baris 10 dan 20 dokumen, interpolasi ln) → 76,207%.
4. GPT-3.5-Turbo (16K), 30 dokumen: minimum 50,5% < closed-book 56,0% (bidang closed-book memotong permukaan).
5. Kedalaman U (maks ujung − min) GPT-3.5-Turbo (16K): 15,9 / 21,6 / 22,9 poin (10/20/30 dokumen); Claude-1.3 (100K): 4,8 / 4,1 / 5,1 poin. Pesan: pola-U ada, tetapi besarnya berbeda jauh antar model.
6. Mode 2026, filler with_solutions: MiMo-v2-Flash tengah = 96 − 88 = 8% pada 64K; DeepSeek-V4-Pro tengah 98/98/96%. Filler questions_only_v2: DeepSeek-V4-Pro tengah 68/84/82% (akhir 100%).

**Kasus tepi.** GPT-3.5-Turbo 4K tidak punya data 30 dokumen (gunakan versi 16K). Model 2026 hanya punya dua posisi: jangan menginterpolasi permukaan, tampilkan pita. Jangan menaruh model 2023 dan 2026 pada sumbu akurasi yang sama tanpa label tugas (QA dokumen vs GSM8K).

### 7.3 `lab-prompt-caching` — Kalkulator Prompt Caching (2D, kalkulator)

**Tujuan.** Menghitung biaya dan latensi n permintaan dengan dan tanpa cache, dan merasakan rapuhnya awalan. **Yang harus disadari:** cache hanya bekerja untuk awalan identik dalam masa berlakunya; jam di depan prompt atau jeda melebihi TTL bisa membuat cache lebih mahal daripada tanpa cache.

**Data.** Sidecar `harga_cache` (p_in, w per TTL, c, p_out, TTL, minimum) untuk Opus 5.6, Fable 5.2, Sonnet 5.6, Haiku 5.5, GPT-6.3 Astra, GPT-6 Luna, Gemini Carbon, `deepseek-flash`; tiga titik latensi Anthropic 2024 (`latensi_cache_2024`).

**Algoritma.**
```
untuk i = 1..n (permintaan tiap Δ menit):
   jika i == 1 atau Δ > TTL - durasi_respons: tulis   (biaya P*w*p_in)
   lainnya:                                    baca   (biaya P*c*p_in)
   + q*p_in + o*p_out
tanpa_cache = n*(P+q)*p_in + n*o*p_out
P < minimum vendor -> cache tidak aktif (tampilkan "di bawah minimum: diproses tanpa cache, tanpa error")
Gemini 4 sebelum 12 Jan 2027: w = 1 (tanpa biaya tulis); asumsi hit bila Δ <= 5 menit (label "best-effort")
latensi (ilustratif) = a + b * token_tak_ter-cache;  default a = 2,4 dtk, b = 0,091 ms/token
```
Panel "awalan rusak": kotak teks system prompt (default contoh Toko Buku Nusantara, 61 token inti) + baris "Waktu sekarang: …"; sakelar "jam di awal / di akhir"; tombol "+1 menit". Tokenisasi di browser dengan `TXT.tok` (aset `tok-modern`, o200k); tampilkan pita token dengan token identik hijau dan sesudah token pertama yang berbeda merah. Slider "panjang dokumen di belakang" (0–100.000) menskalakan dampak.

**Kontrol.** Model/vendor; TTL (5m/1h Anthropic, 30m/12h OpenAI); P 0–200.000 (default 50.000); q 0–5.000 (500); o 0–5.000 (800); n 1–200 (20); jeda Δ 0,5–120 menit (2); durasi respons 0–5 menit (0).

**Visual.** Dua batang biaya (tanpa vs dengan), garis biaya kumulatif terhadap nomor permintaan, readout hemat %, titik impas n*, jumlah tulis vs baca. Grafik kecil latensi dengan tiga titik Anthropic 2024 sebagai rujukan (diberi label "Claude 3.5 Sonnet, 2024").

**Vektor uji.**
1. Opus 5.6, TTL 5m, P 50.000, q 500, o 800, n 20, Δ 2 → tanpa $4,36; dengan $0,80; hemat 81,65%.
2. Sama, Δ 6 (> 5 menit) → dengan $5,36 (−22,94%: cache lebih mahal).
3. Sama, TTL 1 jam, Δ 6 → $0,95 (hemat 78,21%).
4. GPT-6.3 Astra, 30m, sama → $8,72 vs $1,60; GPT-6 Luna → $0,109 vs $0,02475.
5. Titik impas: w 1,25 c 0,1 → 1,2778; w 2 c 0,1 → 2,1111; w 2,5 c 0,05 → 2,5789.
6. Panel awalan: jam di awal, menit 15 → 16 → token identik 14 dari 77; jam di akhir → 75 dari 77; spasi ganda di "7  hari" → token pertama berbeda di indeks 42 (61 vs 62 token).

**Kasus tepi.** P di bawah minimum (Opus 5.6: 512; GPT-5.6+: 1.024; Gemini 4: 4.096) → tanpa diskon. n = 1 → cache hanya biaya (w > 1). Δ = 0 (paralel) → Anthropic: entri tersedia setelah respons pertama mulai; tandai "permintaan paralel pertama tidak mendapat hit".

### 7.4 `lab-compaction` — Simulator Compaction (2D, simulasi)

**Tujuan.** Melihat fakta mana yang selamat dan berapa token yang dipakai per giliran di bawah tiga strategi. **Yang harus disadari:** setiap compaction membuang sesuatu; yang penting adalah memilih apa yang dibuang.

**Data (deterministik, integer; skenario "asisten perjalanan Bu Sari", 30 giliran).**
```
S = 600 (system + tool)
u(t) = 60 + (37 t mod 90)      a(t) = 180 + (53 t mod 240)      r(t) = 900 jika t mod 4 == 0, selain itu 0
token_giliran(t) = u(t) + a(t) + r(t)       # contoh t=1..8: 330, 420, 420, 1410, 270, 360, 450, 1350
Fakta (id, giliran muncul, teks, penting 1..3, ukuran, giliran ditanya):
F1 1 "Nama pengguna: Sari" 3 8 29 | F2 2 "Anggaran total Rp12 juta" 3 10 25 | F3 3 "Alergi kacang" 3 6 27
F4 5 "Lebih suka kereta daripada pesawat" 2 10 22 | F5 7 "Berangkat 14 Februari" 3 8 28 | F6 9 "Hotel dekat Malioboro" 2 8 24
F7 12 "Kode booking KA-7731" 2 9 30 | F8 15 "Tidak suka tempat ramai" 1 8 26 | F9 18 "Ingin mencoba gudeg" 1 7 23
F10 20 "Dua anak ikut" 2 6 29
```
**Algoritma (per giliran t = 1..30).**
```
1. input_t = S + extra + Σ token_giliran(j untuk j di jendela) + u(t)
     extra = ringkas: 60 + Σ ukuran fakta di ringkasan (bila ada); catatan: 30 + Σ ukuran fakta tercatat (bila ada)
2. untuk fakta yang ditanya di giliran t: selamat = (giliran munculnya ada di jendela) ∨ (ada di ringkasan) ∨ (ada di catatan)
3. tambahkan t ke jendela, lalu:
   penuh   : tidak ada apa-apa
   potong  : selama Σ token jendela > L: buang giliran tertua
   ringkas : bila Σ token jendela > L: lama = semua kecuali k terakhir; kandidat = ringkasan ∪ fakta di giliran lama;
             urutkan (penting turun, giliran naik); ambil selama total ukuran ≤ cap; jendela = k terakhir
   catatan : fakta baru dengan penting ≥ 2 dicatat; jendela = k giliran terakhir
```
**Kontrol.** Strategi (penuh/potong/ringkas/catatan); L 1.000–20.000 (default 4.000); k 1–10 (3); kapasitas ringkasan cap 0–200 (40); ambang catat (penting ≥ 1/2/3; default 2). Klik fakta untuk melihat di giliran mana ia hilang.

**Visual.** Kiri: garis waktu 30 giliran; tiap giliran balok selebar token; fakta sebagai lencana berwarna menurut prioritas; saat hilang lencana menjadi abu dengan tanda ×. Kanan: grafik token input per giliran untuk strategi terpilih vs "penuh" (bayangan), readout total input kumulatif, input maksimum, fakta selamat x/10.

**Vektor uji** (`compaction_sim.py`):
| Strategi (default L 4.000, k 3, cap 40, catat ≥ 2) | Total input | Input maks | Fakta selamat |
|---|---|---|---|
| penuh | 287.385 | 18.900 | 10/10 |
| potong | 112.935 | 4.677 | 1/10 (hanya F9) |
| ringkas | 97.321 | 4.346 | 6/10 (hilang F4, F7, F8, F10) |
| catatan | 76.093 | 3.162 | 8/10 (hilang F8, F9) |
| ringkas, cap 80 | 97.785 | 4.346 | 10/10 |
| potong, L 8.000 | 197.415 | 8.702 | 3/10 (F8, F9, F10) |

Total token riwayat 30 giliran = 18.630. Cek tambahan: u(1..5) = 97, 134, 81, 118, 65; a(1..5) = 233, 286, 339, 392, 205.

**Kasus tepi.** cap = 0 → ringkasan hanya overhead (60) tanpa fakta. L lebih kecil dari satu giliran → jendela kosong sesudah giliran itu (potong). Fakta yang ditanya di giliran yang sama dengan munculnya tidak ada (semua giliran tanya > giliran muncul). Model "ringkasan sempurna" tidak ada: simulator ini memodelkan kapasitas, bukan kualitas ringkasan; beri catatan bahwa ringkasan LLM nyata bisa juga salah (bukan hanya hilang).

### 7.5 `lab-sensitivitas-prompt` — Sensitivitas terhadap Format (2D, aset nyata)

**Tujuan.** Menunjukkan sebaran akurasi tugas yang sama di bawah variasi urutan contoh dan format pada model lokal kecil (hasil inferensi CPU, praterhitung). **Yang harus disadari:** perubahan kecil pada format atau urutan bisa menggeser hasil; besar pergeserannya bergantung tugas dan model; karena itu prompt harus dievaluasi, bukan dikira-kira.

**Pengukuran (deliverable 7; aset `sensitivitas-prompt`, sidecar `sensitivitas_prompt`).**
- *Model:* `Qwen/Qwen2.5-0.5B` (base, Apache-2.0), revisi `060db6499f32faf8b98477b0a26969ef7d8b9987`; bobot bf16, hitungan fp32; torch 2.16.0+cpu, transformers 5.27.1; 4 thread; dijalankan 24 Des 2026.
- *Tugas:* sentimen biner ulasan berbahasa Indonesia; 48 item uji (24 positif, 24 negatif, berpasangan per topik) dan 8 contoh demonstrasi, semuanya **ditulis sendiri** oleh agent riset (bebas dipakai kursus).
- *Skor:* argmax log-prob token pertama label (`Ġposit` untuk " positif", `Ġneg` untuk " negatif") di posisi terakhir query; deterministik (tanpa sampling). Massa peluang dua label rata-rata 0,875–0,925 pada few-shot, 0,014–0,447 pada zero-shot.
- *Variasi:* (a) 4 format × 24 urutan dari himpunan contoh yang sama {2 positif, 2 negatif} = 96 varian; (b) zero-shot berinstruksi ("Tentukan sentimen setiap ulasan: positif atau negatif."), 5 format; (c) jumlah contoh pada format F1: k = 1 (8 varian), k = 2 (6), k = 8 (6), seed 27. Total 121 varian × 48 item = 5.808 prediksi.
- *Format:* F1 `Ulasan: {x}\nSentimen: {y}\n\n`; F2 `Ulasan: {x} Sentimen: {y}\n`; F3 `ULASAN: {x}\nSENTIMEN: {y}\n\n` (zero-shot saja); F4 `Teks: {x}\nLabel: {y}\n\n`; F5 `{x} -> {y}\n`. Panjang prefix 4-shot: 92 (F1, F2), 84 (F4), 71 (F5) token.
- *Interval kepercayaan:* Wilson 95% per varian (n = 48); perbandingan berpasangan McNemar eksak.

**Hasil.**

| Kondisi | Benar dari 48 (min–median–maks) | Akurasi | Catatan |
|---|---|---|---|
| F1, 24 urutan | 43 – 46 – 47 | 89,6–97,9% | histogram {43:1, 44:3, 45:4, 46:5, 47:11} |
| F2, 24 urutan | 42 – 44,5 – 46 | 87,5–95,8% | {42:2, 43:3, 44:7, 45:10, 46:2} |
| F4, 24 urutan | 43 – 45,5 – 48 | 89,6–100% | {43:2, 44:1, 45:9, 46:4, 47:7, 48:1} |
| F5, 24 urutan | 43 – 45 – 47 | 89,6–97,9% | {43:3, 44:5, 45:7, 46:8, 47:1} |
| Semua 96 varian urutan × format | 42 – 45 – 48 | 87,5–100% | rata-rata 45,21 |
| Zero-shot berinstruksi (F1–F5) | 43–45 | 89,6–93,8% | F1 44, F2 44, F3 44, F4 43, F5 45 |
| k = 1 (F1) | 42 – 43,5 – 46 | rata-rata 91,4% | contoh positif tunggal → 42–44; negatif tunggal → 45–46 |
| k = 2 (F1) | 46 – 47 – 48 | rata-rata 97,6% | |
| k = 8 (F1, 6 urutan) | 43 – 46 – 48 | rata-rata 95,1% | urutan saja menggeser 5 item |

- Bias label contoh terakhir: proporsi prediksi "positif" rata-rata 0,517 (terakhir positif) vs 0,438 (terakhir negatif) pada F1; pola sama di F2 (0,465 vs 0,415), F4 (0,495 vs 0,446), F5 (0,464 vs 0,427).
- Korelasi peringkat urutan antar format (Spearman, 24 urutan): F1–F2 0,632; F1–F4 0,469; F1–F5 0,719; F2–F4 0,343; F2–F5 0,695; F4–F5 0,604.
- Terbaik vs terburuk: F4 urutan [1, 4, 0, 5] = 48/48 (Wilson 92,6–100%) vs F2 urutan [0, 1, 4, 5] = 42/48 (75,3–94,1%); item yang berbeda 6 lawan 0, McNemar eksak p = 0,031. Peringatan: pasangan ini dipilih sesudah melihat 96 varian, jadi p tidak boleh dibaca sebagai uji yang direncanakan.
- Item yang paling sering salah (dari 96 varian): "Tasnya ringan tapi muat banyak barang." (salah 73 kali; kata "tapi"), "Sambalnya pedas pas, bikin nagih." (72; bahasa gaul), "Layarnya tajam, warnanya cerah sekali." (51), "Layarnya bergaris setelah seminggu dipakai." (38). Ini bahan diskusi: kesalahan terkumpul pada item tertentu, sehingga set uji yang kecil bisa menyesatkan.

**Penafsiran jujur untuk halaman.** Tugas ini mudah bagi Qwen2.5-0.5B, jadi sebarannya 12,5 poin, bukan puluhan poin seperti di literatur. Tampilkan bersama kotak "angka literatur": Sclar dkk. hingga 76 poin (LLaMA-2-13B, format), Lu dkk. dari mendekati SOTA ke tebakan acak (urutan), Zhao dkk. kalibrasi menaikkan akurasi hingga 30,0 poin absolut.

**Algoritma lab (browser, tanpa inferensi).** Muat aset (121 varian: format, urutan, k, benar, frac_pred_positif, massa_label, benar_per_item 48 karakter). Strip plot per format: satu titik per urutan (sumbu y akurasi), garis median, pita Wilson 95% untuk titik terpilih. Klik titik → tampilkan prompt lengkap (direkonstruksi dari teks contoh di aset) dan peta 48 item (hijau benar, merah salah). Mode "bandingkan dua varian": tabel 2×2 McNemar dihitung di browser dari dua string `benar_per_item`. Mode "jumlah contoh": titik per varian untuk k = 0, 1, 2, 4, 8.

**Kontrol.** Mode (urutan × format / jumlah contoh / zero-shot); filter "label contoh terakhir" (semua/positif/negatif); pilih dua varian untuk dibandingkan; sakelar "tampilkan interval Wilson".

**Visual.** 2D: strip plot berwarna per format (F1 biru, F2 oranye, F4 hijau, F5 ungu), garis putus zero-shot per format, kotak "angka literatur" di samping. Kotak sumber: "Pengukuran sendiri, Qwen2.5-0.5B rev 060db64, CPU, 24 Des 2026, n = 48 per varian".

**Vektor uji** (dari `sensitivitas_cpu.py` dan `analisis_sens.py`; builder memakai sidecar):
1. F1, urutan [4, 0, 5, 1] → 47/48 (97,92%), frac_pred_positif 0,5208, massa_label 0,8791, contoh terakhir positif.
2. F1, urutan [1, 0, 5, 4] → 44/48 (91,67%), frac_pred_positif 0,4167, massa 0,8717, contoh terakhir negatif.
3. F4 [1, 4, 0, 5] → 48/48; F2 [0, 1, 4, 5] → 42/48; McNemar b01 = 6, b10 = 0, p eksak = 0,03125.
4. Wilson 95%: 43/48 → [77,8; 95,5]; 44/48 → [80,4; 96,7]; 40/48 → [70,4; 91,3]; 48/48 → [92,6; 100].
5. Zero-shot berinstruksi F5 → 45/48 (93,75%), massa label 0,3047.
6. k = 2 (F1) contoh [3, 6] → 48/48; k = 8 urutan [4, 5, 3, 1, 0, 2, 6, 7] → 43/48 vs [4, 6, 0, 5, 7, 3, 1, 2] → 48/48.

**Kasus tepi.** Varian 48/48: interval Wilson atas = 100%, bawah 92,6% (jangan tampilkan ±0). Prompt zero-shot punya massa label kecil (F4 0,014): argmax dua label tetap terdefinisi, tetapi beri catatan "model jarang menulis label persis tanpa contoh". Pengulangan pengukuran di mesin lain bisa berbeda di digit akhir karena urutan operasi floating point; aset adalah rekaman bertanggal.

## 8. Spesifikasi gambar, diagram & storyboard video

Semua gambar digambar ulang sebagai SVG; tidak ada gambar paper yang disalin. Warna komponen konsisten antara G1, G2, dan `lab-anggaran-konteks`: tool ungu, system biru, contoh teal, dokumen hijau, riwayat oranye, pertanyaan merah muda, thinking abu, keluaran kuning.

**G1 — Anatomi prompt dan urutan komponennya.** Tumpukan vertikal satu permintaan, atas → bawah: (1) "Definisi tool" (`tools`), (2) "System / developer: peran, tugas, aturan, format" dengan sub-kotak `<instructions>`, (3) "Contoh" dalam `<examples><example>…`, (4) "Dokumen" dalam `<documents><document index="1"><source>…`, (5) "Riwayat percakapan", (6) "Pertanyaan terakhir". Panah gradien di kiri berlabel "stabil → berubah per permintaan". Tanda gunting hijau di batas (4)/(5) berlabel "breakpoint cache yang baik"; tanda merah di depan (2) berlabel "jangan taruh jam/tanggal di sini". Kolom kanan: kutipan pendek vendor ("Put long-form data at the top", Anthropic; "Place your specific instructions or questions at the very end", Google; "Identity · Instructions · Examples · Context", OpenAI). Di bawah: render menjadi satu pita token → model. Sumber: disusun dari panduan resmi Anthropic, OpenAI, Google (dibaca 24 Des 2026).

**G2 — Isi context window sebuah agent.** Batang horizontal sepanjang 1M token (skala linear) dengan segmen bertanda angka dari §2.4: tool 56.568 (termasuk 285 tersembunyi + bash 325 + text editor 974 + 58 MCP 54.984), system 3.000, riwayat 97.500 (dengan sub-arsir "hasil tool 75.000" = 30 × 2.500), thinking 32.000, keluaran 8.000, sisa 802.932. Inset kanan: jendela 32.768 (Qwen2.5-0.5B) dengan batang yang sama meluap merah, dan jendela 512 (model 260K). Anotasi garis tegak "272K: tarif panjang OpenAI" dan "100K: tarif Haiku 5.5". Catatan kecil: "thinking giliran lama dipertahankan pada Claude Opus 4.5+, Sonnet 4.6+, Haiku 5.5, Fable" (Context windows, Anthropic). Sumber angka: dokumentasi Anthropic (token tool), blog Anthropic 24 Nov 2025 (MCP), asumsi skenario diberi label.

**G3 — Kurva posisi terhadap akurasi.** Panel kiri (diadaptasi dari Liu dkk., Gambar 5 dan Lampiran G): sumbu x posisi dokumen jawaban 1, 5, 10, 15, 20 (20 dokumen), sumbu y akurasi 45–80%. Empat garis: GPT-3.5-Turbo (16K) 75,7 / 57,3 / 54,1 / 55,4 / 63,1; Claude-1.3 (100K) 59,8 / 55,9 / 57,0 / 57,4 / 60,0; LongChat-13B 68,6 / 57,4 / 55,3 / 52,5 / 55,0; MPT-30B-Instruct 53,7 / 51,8 / 52,2 / 52,7 / 56,3. Garis putus closed-book GPT-3.5-Turbo 56,0 dengan label "tanpa dokumen". Panel kanan (dari Zhang dkk. 2026, Tabel 1 dan 16): batang berpasangan akhir vs tengah pada 64K: MiMo-v2-Flash 96 vs 8 (with_solutions), MiMo-V2.5-Pro 100 vs 68 (with_solutions), DeepSeek-V4-Pro 100 vs 96 (with_solutions) dan 100 vs 82 (questions_only_v2), GLM-5.1 100 vs 50 (questions_only_v2). Judul panel kanan: "2026: membaik pada sebagian kondisi, belum hilang". Catatan kaki: tugas berbeda (QA dokumen vs GSM8K), jangan dibandingkan langsung.

**G4 — Prompt caching: awalan stabil dan titik putus cache.** Tiga baris pita token horizontal. Baris 1 "Permintaan 1": tool + system + dokumen (hijau tua, 50.000 token) + pertanyaan (abu); ikon pena "tulis 1,25×". Baris 2 "Permintaan 2 (≤ TTL)": bagian hijau sama dengan ikon buku "baca 0,05–0,1×", hanya pertanyaan baru yang diproses. Baris 3 "Permintaan 3: jam di awal berubah": token 1–14 hijau, garis petir merah di token 15, sisanya merah "ditulis ulang". Di bawah: garis waktu TTL dengan jam pasir 5 menit (Anthropic default), 30 menit (OpenAI GPT-5.6+ default), 1 jam / 12 jam (opsi berbayar tulis lebih mahal). Kotak rumus: \(C = [w + (n-1)c]Pp\), titik impas \(n > (w-c)/(1-c)\). Sumber: dokumentasi caching Anthropic, OpenAI, Gemini (24 Des 2026); contoh token dari `awalan_rusak.py`.

**G5 — Tiga strategi compaction.** Tiga panel berdampingan dengan 30 balok giliran (lebar ∝ token) dan lencana fakta F1–F10. (a) "Potong (FIFO)": balok lama dicoret, hanya giliran terakhir yang muat L = 4.000 tersisa; lencana yang selamat: 1/10. (b) "Ringkas": balok lama dilebur menjadi satu kotak "ringkasan (cap 40 token)" berisi lencana prioritas tinggi; 6/10. (c) "Simpan 3 giliran + catatan": balok lama dibuang, di samping ada ikon berkas `catatan.md` berisi lencana prioritas ≥ 2; 8/10. Di bawah tiap panel: total input kumulatif (112.935 / 97.321 / 76.093) dan input maks (4.677 / 4.346 / 3.162); rujukan "penuh: 287.385, 10/10". Label di atas: "Setiap compaction membuang sesuatu". Sumber: simulator §7.4 (data sintetis berlabel).

**G6 — Konteks, memori berkas, dan retrieval: kapan memakai yang mana.** Diagram keputusan berbentuk pohon dengan tiga daun berwarna: "Konteks (+ cache)" (biru), "Berkas catatan / memory tool" (oranye), "Retrieval (RAG)" (hijau). Pertanyaan berurutan: "Kecil dan dipakai hampir tiap giliran?" → konteks; "Status kerja yang berubah dan harus tahan compaction?" → berkas (tautan M33 `s-memori-berkas`); "Korpus besar, hanya sebagian kecil relevan per pertanyaan?" → retrieval (tautan M29 `s-kenapa-rag`); "Satu dokumen yang harus dipahami utuh?" → konteks panjang + cache, dengan peringatan context rot. Di bawah: garis spektrum "selalu di konteks ← just-in-time → hanya bila dicari" dengan contoh: CLAUDE.md dimuat di awal, berkas lain dicari saat perlu (Anthropic). Sumber: blog Anthropic 29 Sep 2025, dokumentasi memory tool; aturan praktis diberi label.

**Storyboard video.** `meta.videos` modul ini kosong: tidak ada kandidat video buatan sendiri yang wajib di-storyboard. Video YouTube terverifikasi di §12.

## 9. Kesalahan umum, miskonsepsi & tips debugging

### 9.1 Lima miskonsepsi wajib

| Miskonsepsi | Koreksi | Bukti yang ditampilkan |
|---|---|---|
| "Prompt engineering adalah mencari kata ajaib." | Prompt yang baik adalah spesifikasi jelas + struktur + contoh + evaluasi. Frasa yang "ajaib" di satu model/snapshot tidak menular. | Prinsip yang sama di tiga vendor (§5.6); Lu dkk.: urutan bagus tidak menular antar model; Sclar dkk.: korelasi format antar model lemah |
| "Konteks sejuta token berarti tinggal masukkan semuanya." | Kualitas menurun seiring panjang dan distraksi; biaya dan ambang tarif naik; pilih token bersinyal tinggi. | Liu dkk., RULER, NoLiMa, Chroma, Du dkk.; ambang 272K OpenAI; `lab-anggaran-konteks` |
| "Makin banyak contoh makin baik." | Manfaat contoh tidak monoton; contoh memakan anggaran; bisa overfit ke contoh dan mengunci format/label. | Google ("may start to overfit"), Anthropic (3–5 contoh), kurva k di §7.5 |
| "Model mengingat percakapan kemarin." | API stateless; setiap giliran mengirim ulang riwayat; memori produk = catatan yang disuntikkan kembali. | OpenAI Conversation state; Anthropic memory tool (`/memories` di sisi aplikasi) |
| "Cache bekerja selama isi prompt mirip." | Hanya awalan token identik (sampai breakpoint) dalam TTL yang dipakai ulang. | "100 percent identical prompt segments" (Anthropic); "first token that differs … breaks the cache" (Gemini); contoh 14/77 token |

### 9.2 Kesalahan umum lain

- Menaruh pertanyaan **sebelum** dokumen panjang. Ketiga vendor menyarankan dokumen dulu, pertanyaan di akhir.
- Mencampur instruksi dan data tanpa pembatas; data pengguna diperlakukan sebagai instruksi (risiko injection, M43).
- Menghitung anggaran hanya dari dokumen, lupa tool, riwayat, thinking, keluaran.
- Mengira thinking tidak memakan jendela. Pada Claude 2026 thinking lama bahkan dipertahankan dan dihitung sebagai input.
- Menyunting riwayat lama (meringkas sendiri, mengubah hasil tool) pada model dengan preserved thinking: Anthropic memperingatkan "a request that sends thinking blocks back can get a 400 error" bila awalan berubah; pakai fitur compaction resmi (R25).
- Menulis `instructions` OpenAI panjang yang sama di setiap permintaan (GPT-6.2+: selalu ditagih tanpa cache).
- Mengira compaction selalu hemat; lupa bahwa ia merusak cache.
- Membandingkan model dengan satu format prompt saja (Sclar dkk.).
- Menyimpulkan dari satu angka akurasi tanpa interval kepercayaan; dengan 48 item uji, 43/48 (89,6%) punya interval Wilson 95% 77,8–95,5%, jadi selisih beberapa item antar prompt belum tentu bermakna tanpa uji berpasangan.

### 9.3 Tabel debugging

| Gejala | Kemungkinan sebab | Cara memeriksa | Perbaikan |
|---|---|---|---|
| `cache_read_input_tokens` dan `cache_creation_input_tokens` = 0 | prompt di bawah minimum (512–4.096 token) | hitung token (`count_tokens`) | gabungkan konten statis sampai melewati minimum |
| Tulis cache terus, tidak pernah baca | breakpoint di blok yang berubah (jam, ID permintaan) | bandingkan dua permintaan token demi token; Anthropic cache diagnostics (`cache_miss_reason`) | pindahkan breakpoint ke akhir bagian statis; pindahkan konten dinamis ke belakang |
| Hit rate turun setelah fitur baru | definisi tool diubah/diurutkan ulang, gambar ditambah, effort/thinking diubah | daftar invalidasi resmi (§2.6) | `tool_choice: "none"`/`allowed_tools`, pesan system di tengah, `configuration_update` |
| Hit hilang setelah compaction | awalan berubah | bandingkan biaya total sebelum/sesudah | compaction lebih jarang tetapi lebih dalam; `clear_at_least` |
| Permintaan paralel pertama tidak kena cache | entri tersedia setelah respons pertama mulai (Anthropic) | log waktu | kirim satu permintaan dulu, sisanya sesudah streaming mulai; OpenAI: `prewarm` |
| Jawaban mengabaikan fakta yang "ada di konteks" | fakta di tengah, banyak distractor, konteks terlalu panjang | pindahkan fakta ke akhir atau minta kutipan dulu | konteks terfokus, quote-first, subagent |
| Akurasi berubah besar saat format sedikit diubah | sensitivitas format/urutan | jalankan beberapa variasi format dan urutan | laporkan rentang; pilih dengan set validasi; optimasi prompt dengan metrik |
| Agent "lupa" aturan setelah berjam-jam | aturan ikut terringkas atau terpotong | periksa isi ringkasan/compaction block | taruh aturan di system prompt (tidak ikut diringkas) atau berkas catatan yang selalu dimuat |
| Biaya melonjak di atas 272K | tarif Long untuk seluruh permintaan | log `input_tokens` per permintaan | jaga input di bawah ambang (compaction, retrieval) |

## 10. Bank soal kuis

Format: pertanyaan; opsi A–D; indeks jawaban benar (0-based); penjelasan. Soal 1–5 adalah hitungan.

1. **[Hitungan]** Awalan stabil 50.000 token dikirim 20 kali dalam masa berlaku cache ke Claude Opus 5.6 (input $4/1M, tulis 5 menit 1,25×, baca 0,05×). Berapa biaya **bagian awalan** dengan cache?
   - A. $0,44 · B. $0,40 · C. $0,25 · D. $4,00
   - Jawaban: **0**. (1,25 + 19 × 0,05) × 50.000 × $4/1M = 2,20 × $0,20 = $0,44; tanpa cache $4,00.
2. **[Hitungan]** Dengan tulis 2× (TTL 1 jam) dan baca 0,1×, mulai permintaan ke berapa cache lebih murah daripada tanpa cache (bagian awalan)?
   - A. ke-2 · B. ke-3 · C. ke-5 · D. ke-11
   - Jawaban: **1**. Syarat n > (w − c)/(1 − c) = 1,9/0,9 = 2,11, jadi n = 3.
3. **[Hitungan]** Percakapan: system 2.000 token, tiap giliran user 100 dan asisten 400, seluruh riwayat dikirim ulang. Berapa total token input kumulatif untuk 10 giliran?
   - A. 43.500 · B. 25.000 · C. 21.000 · D. 47.000
   - Jawaban: **0**. n(S+u) + (u+a)·n(n−1)/2 = 10 × 2.100 + 500 × 45 = 21.000 + 22.500.
4. **[Hitungan]** Jendela 1.000.000 token. Definisi tool 60.000, system 4.000, riwayat 120.000, cadangan thinking 32.000, cadangan jawaban 16.000. Berapa sisa untuk dokumen?
   - A. 768.000 · B. 800.000 · C. 784.000 · D. 940.000
   - Jawaban: **0**. 1.000.000 − (60.000 + 4.000 + 120.000 + 32.000 + 16.000) = 768.000. Thinking dan jawaban ikut memakan jendela.
5. **[Hitungan]** Permintaan ke GPT-6.3 Astra dengan 280.000 token input (tanpa cache) dan 2.000 token keluaran. Tarif ≤272K: $8/$40; di atasnya $16/$60 untuk seluruh permintaan. Berapa biayanya?
   - A. $4,60 · B. $2,32 · C. $3,36 · D. $4,56
   - Jawaban: **0**. Karena input > 272.000, seluruh token memakai tarif Long: 280.000 × 16/1M + 2.000 × 60/1M = $4,48 + $0,12.
6. Sebuah aplikasi menaruh "Waktu sekarang: …" (berubah tiap menit) di baris pertama system prompt 50.000 token. Hit rate cache hampir nol. Perbaikan terbaik?
   - A. Menaikkan TTL ke 1 jam · B. Memindahkan baris waktu ke akhir (sesudah bagian statis) · C. Menambah breakpoint di awal · D. Memakai model yang lebih murah
   - Jawaban: **1**. Cache memakai awalan identik; token yang berubah di depan membatalkan semua sesudahnya, TTL panjang tidak menolong.
7. Pada Liu dkk., akurasi GPT-3.5-Turbo dengan dokumen jawaban di posisi 10 dari 20 adalah 53,8%, sedangkan tanpa dokumen (closed-book) 56,1%. Kesimpulan yang tepat?
   - A. Dokumen tidak pernah membantu · B. Informasi di tengah konteks bisa dipakai lebih buruk daripada tidak memberi dokumen sama sekali · C. Model membaca dari kanan ke kiri · D. Hanya model kecil yang terkena
   - Jawaban: **1**. Posisi 1 memberi 75,8% dan oracle 88,3%; masalahnya posisi, bukan isi.
8. Min dkk. (2022) mengganti label contoh few-shot secara acak dan kinerja hampir tidak turun. Apa yang menurut mereka paling menentukan?
   - A. Label yang benar · B. Ruang label, distribusi teks input, dan format urutan · C. Panjang prompt · D. Suhu sampling
   - Jawaban: **1**. Contoh terutama mengajarkan ruang label, gaya input, dan format.
9. Mengapa compaction bisa membuat total biaya naik pada agent yang cache-nya sudah 97% hit?
   - A. Ringkasan selalu lebih panjang dari aslinya · B. Compaction mengubah awalan sehingga cache harus ditulis ulang, ditambah biaya panggilan peringkas · C. Compaction mematikan thinking · D. Vendor menagih compaction dua kali lipat
   - Jawaban: **1**. Dengan baca 0,05×, 100.000 token ter-cache setara 5.000 token; ringkasan 20.000 token yang ditulis 1,25× setara 25.000.
10. Pengguna bertanya, "Kemarin aku bilang alergi kacang, kok asistennya lupa?" Penjelasan yang benar?
    - A. Bobot model berubah tiap malam · B. Setiap permintaan API berdiri sendiri; tanpa catatan yang disimpan dan dimasukkan kembali, informasi kemarin tidak ada di konteks · C. Cache 5 menit habis · D. Model menghapus data sensitif
    - Jawaban: **1**. API stateless; memori produk bekerja dengan menyimpan catatan di luar model lalu menyuntikkannya kembali.
11. Strategi Anthropic `clear_tool_uses_20250919` dengan pengaturan default melakukan apa?
    - A. Menghapus semua pesan user lama · B. Saat input melewati 100.000 token, mengganti hasil tool terlama dengan placeholder dan mempertahankan 3 pasangan tool terbaru · C. Meringkas percakapan dengan model lain · D. Menghapus definisi tool yang tidak dipakai
    - Jawaban: **1**. Default `trigger` 100.000 token input, `keep` 3; parameter tool call tetap terlihat kecuali `clear_tool_inputs` true.
12. Kapan optimasi prompt otomatis (misalnya `dspy.MIPROv2`) paling layak?
    - A. Saat belum ada metrik, agar optimizer menemukan tujuannya · B. Saat ada metrik otomatis yang dipercaya dan data cukup (ratusan contoh), untuk tugas yang dipakai berulang · C. Saat hanya ada 2 contoh · D. Saat model akan diganti besok
    - Jawaban: **1**. Optimizer membutuhkan sinyal (metrik) dan data; panduan DSPy menyebut ≥200 contoh dan ≥40 percobaan untuk MIPROv2.

## 11. Latihan & rancangan kode pendamping

### 11.1 Latihan

**Latihan 1 — Audit anggaran konteks.** Ambil satu percakapan agent dari aplikasi sendiri (atau skenario `lab-anggaran-konteks`). Hitung token tiap komponen dengan `context_budget.budget()`. Pertanyaan: komponen mana yang terbesar? Berapa sisa untuk dokumen bila jendela 32.768 (model lokal) dan 1.000.000 (model frontier)? Target: tabel komponen + satu kalimat keputusan (misalnya "kurangi tool MCP dengan tool search", "aktifkan context editing").

**Latihan 2 — Rancang ulang prompt agar ramah cache.** Diberi system prompt yang diawali tanggal dan nama pengguna, diikuti 40.000 token dokumen kebijakan, lalu riwayat. Susun ulang urutannya, tandai tempat breakpoint (Anthropic) atau `prompt_cache_breakpoint` (OpenAI), lalu hitung dengan `code/caching_biaya.py` biaya 100 permintaan per jam untuk jeda 2 menit dan 10 menit dengan TTL 5 menit vs 1 jam. Kunci: urutan statis → dinamis; pada jeda 10 menit TTL 5 menit kalah dari TTL 1 jam.

**Latihan 3 — Ulangi pengukuran sensitivitas.** Jalankan `code/sensitivitas_cpu.py` dengan format baru buatan sendiri (misalnya label "bagus/buruk" alih-alih "positif/negatif") atau himpunan contoh lain. Laporkan akurasi minimum, median, maksimum, dan interval Wilson 95%. Pertanyaan diskusi: apakah selisih format terbaik dan terburuk lebih besar daripada lebar interval? (Peringatan waktu: satu varian ±7–8 detik di CPU 4 thread; batasi ≤ 20 varian per proses.)

### 11.2 Berkas kode pendamping

| Berkas | Tujuan | Antarmuka | Tingkat verifikasi | Keluaran yang diharapkan |
|---|---|---|---|---|
| `modules/m27-prompting-konteks/code/caching_biaya.py` | kalkulator biaya n permintaan dengan/tanpa cache, titik impas, efek TTL; tabel harga bertanggal | `cost_cache(P, q, o, n, p_in, p_out, w, c, ttl_ok=True)`, `breakeven(w, c)`, `HARGA_CACHE` (dict, `_tanggal="2026-12-24"`) | `[dijalankan]` | Opus 5.6: (4,36; 0,80; 81,65%); lewat TTL (4,36; 5,36; −22,94%); impas 1,2778 / 2,1111 / 2,5789 |
| `modules/m27-prompting-konteks/code/sensitivitas_cpu.py` | inferensi CPU Qwen2.5-0.5B, 121 varian prompt (urutan, format, jumlah contoh) → JSONL + ringkasan + sidecar | CLI `--part --parts --out --budget`; `build_variants()`, `eval_variant(model, tok, W, v)`, `load_mixed()` | `[dijalankan]` (inferensi saja) | baris JSONL per varian (akurasi, frac_pred_positif, massa_label, benar_per_item); ringkasan §7.5 |
| `project/llm_mini/context_budget.py` | penghitung anggaran token per komponen, pemotong riwayat, compaction sederhana; memakai tokenizer proyek (`llm_mini/tokenizer.py`, M06) atau tokenizer apa pun ber-`encode` | `Message`, `n_tokens`, `budget(...) -> BudgetReport`, `truncate_history(...)`, `compact(tok, history, summarize, trigger, keep_last=4)` | `[dijalankan]` uji asap (draf diuji dengan tiktoken o200k) | uji asap: 41 → 30 pesan (potong 2.000 token, pesan pinned tetap), 41 → 6 pesan (compact, 308 token) |
| `project/tests/test_context_budget.py` (disarankan) | uji unit: jumlah komponen = total; pinned tidak terpotong; compact tidak berjalan di bawah trigger | pytest | `[dijalankan]` | lulus < 1 detik |

Catatan builder:
- `sensitivitas_cpu.py` memakai `out.cache` (bukan `out.past_key_values`) di transformers 5.27.1; `DynamicCache.batch_repeat_interleave(B)` mengubah cache in-place.
- Pemuat "bobot bf16, hitung fp32" (`load_mixed`) dipakai karena fp32 penuh Qwen2.5-0.5B (±2 GB) mendekati batas proses 3 GB, dan bf16 murni lambat di CPU ini (R25).
- `context_budget.py` jangan bergantung pada tiktoken di inti; tiktoken hanya untuk uji asap bila tokenizer proyek belum ada.

## 12. Video YouTube terverifikasi

Semua lolos `node tools/yt-verify.mjs` pada 24 Des 2026 (ok, playable, embeddable true). Transkrip tidak terbaca (YouTube meminta PO token); bukti dari judul, deskripsi, dan chapter.

| ID | Judul persis | Kanal | Durasi | Tanggal | Bahasa | Bagian | Alasan cocok | Bukti |
|---|---|---|---|---|---|---|---|---|
| TUjQuC4ugak | Context Rot: How Increasing Input Tokens Impacts LLM Performance | Chroma | 7:56 | 2025-07-14 | Inggris | `s-kegagalan-konteks` | penulis laporan Context Rot menjelaskan temuannya; pendek | chapter "1:44 Models struggle with long context", "4:28 Models struggle with distractions", "6:24 Context Engineering" |
| WP3hjUXd918 | Context Engineering in 2026 — Louis-François Bouchard, Omar Solano & Samridhi Vaid, Towards AI | AI Engineer | 1:03:26 | 2026-08-17 | Inggris | `s-compaction`, `s-caching`, `s-memori-luar` | eksperimen 11 preset: caching vs compaction, memori, batas jendela lokal 32K | chapter "16:47 Prompt caching, and why compaction can backfire", "42:55 Results: doing nothing wins on all three fronts", "50:53 Memory: 95% against 32% after summarizing" |
| ysPbXH0LpIE | Prompting 101 \| Code w/ Claude | Anthropic | 24:52 | 2025-07-31 | Inggris | `s-prompt-dasar`, `s-desain-system-prompt` | tim Applied AI Anthropic menyusun prompt langkah demi langkah | deskripsi: dipresentasikan di Code w/ Claude 22 Mei 2025, pembicara Hannah Moran dan Christian Ryan |
| T9aRN5JkmL8 | AI prompt engineering: A deep dive | Anthropic | 1:16:42 | 2024-09-05 | Inggris | `s-prompt-dasar` (opsional) | diskusi praktisi tentang apa itu prompt engineering dan cara menyempurnakan prompt | chapter "2:05 Defining prompt engineering", "12:17 Refining prompts", "56:51 Evolution of prompt engineering" |
| rmvDxxNubIg | No Vibes Allowed: Solving Hard Problems in Complex Codebases – Dex Horthy, HumanLayer | AI Engineer | 20:31 | 2025-12-02 | Inggris | `s-compaction` | "frequent intentional compaction" pada agent coding | chapter "01:40 context engineering", "05:55 dumb zone concept", "07:26 context management" |
| qdmxApz3EJI | On Engineering AI Systems that Endure The Bitter Lesson - Omar Khattab, DSPy & Databricks | AI Engineer | 19:12 | 2025-08-06 | Inggris | `s-optimasi-prompt` | penulis DSPy menjelaskan mengapa prompt tangan rapuh dan gagasan signature deklaratif | chapter "12:18 The Problem with Prompts", "17:45 The DSPy Concept: Declarative Signatures" |

Cadangan (lolos verifikasi, tidak wajib): `-cKUW6n8hBU` "DSPy: The End of Prompt Engineering - Kevin Madura, AlixPartners" (AI Engineer, 1:13:13, 2026-01-08), chapter "24:17 Optimizers: The 'Killer Feature' for Transferability"; `7xTGNNLPyMI` Karpathy "Deep Dive into LLMs like ChatGPT" (chapter "01:20:32 hallucinations, tool use, knowledge/working memory") sudah dipakai M25.

Catatan isi: klaim angka di video WP3hjUXd918 (97% token dari cache, 95% vs 32%, fakta bertahan sampai 800.000 token) adalah **klaim pembicara** pada satu aplikasi; halaman wajib memberi label itu.

## 13. Referensi

### 13.1 Paper (urut tahun)
- Brown dkk. (2020). *Language Models are Few-Shot Learners.* NeurIPS 2020. https://arxiv.org/abs/2005.14165 (definisi dan angka via R14, tidak dibuka ulang di riset ini)
- Zhao, Wallace, Feng, Klein, Singh (2021). *Calibrate Before Use: Improving Few-Shot Performance of Language Models.* ICML 2021. https://arxiv.org/abs/2102.09690 [dicek]
- Lu, Bartolo, Moore, Riedel, Stenetorp (2022). *Fantastically Ordered Prompts and Where to Find Them: Overcoming Few-Shot Prompt Order Sensitivity.* ACL 2022. https://arxiv.org/abs/2104.08786 [dicek]
- Min, Lyu, Holtzman, Artetxe, Lewis, Hajishirzi, Zettlemoyer (2022). *Rethinking the Role of Demonstrations: What Makes In-Context Learning Work?* EMNLP 2022. https://arxiv.org/abs/2202.12837 [dicek]
- Zhou dkk. (2022). *Large Language Models Are Human-Level Prompt Engineers* (APE). https://arxiv.org/abs/2211.01910 [dicek]
- Shi dkk. (2023). *Large Language Models Can Be Easily Distracted by Irrelevant Context.* ICML 2023. https://arxiv.org/abs/2302.00093 [dicek]
- Liu, Lin, Hewitt, Paranjape, Bevilacqua, Petroni, Liang (2023; diterima TACL). *Lost in the Middle: How Language Models Use Long Contexts.* https://arxiv.org/abs/2307.03172 ; isi v3: https://arxiv.org/html/2307.03172v3 [dicek]
- Yang dkk. (2023). *Large Language Models as Optimizers* (OPRO). ICLR 2024. https://arxiv.org/abs/2309.03409 [dicek]
- Khattab dkk. (2023). *DSPy: Compiling Declarative Language Model Calls into Self-Improving Pipelines.* https://arxiv.org/abs/2310.03714 [dicek]
- Sclar, Choi, Tsvetkov, Suhr (2023). *Quantifying Language Models' Sensitivity to Spurious Features in Prompt Design or: How I learned to start worrying about prompt formatting.* ICLR 2024. https://arxiv.org/abs/2310.11324 [dicek]
- Hsieh dkk. (2024). *RULER: What's the Real Context Size of Your Long-Context Language Models?* COLM 2024. https://arxiv.org/abs/2404.06654 [dicek]
- Agarwal dkk. (2024). *Many-Shot In-Context Learning.* NeurIPS 2024 (Spotlight). https://arxiv.org/abs/2404.11018 [dicek]
- Yuksekgonul dkk. (2024). *TextGrad: Automatic "Differentiation" via Text.* https://arxiv.org/abs/2406.07496 [dicek]
- Opsahl-Ong dkk. (2024). *Optimizing Instructions and Demonstrations for Multi-Stage Language Model Programs* (MIPRO). EMNLP 2024. https://arxiv.org/abs/2406.11695 [dicek]
- Modarressi dkk. (2025). *NoLiMa: Long-Context Evaluation Beyond Literal Matching.* ICML 2025. https://arxiv.org/abs/2502.05167 [dicek]
- Agrawal dkk. (2025). *GEPA: Reflective Prompt Evolution Can Outperform Reinforcement Learning.* ICLR 2026 (Oral). https://arxiv.org/abs/2507.19457 [dicek]
- Veseli, Chibane, Toneva, Koller (2025). *Positional Biases Shift as Inputs Approach Context Window Limits.* https://arxiv.org/abs/2508.07479 [dicek]
- Du dkk. (2025). *Context Length Alone Hurts LLM Performance Despite Perfect Retrieval.* Findings of EMNLP 2025. https://arxiv.org/abs/2510.05381 [dicek]
- Zhang, Xiong, Wilson, Aoi, Mattar, Ji-An (2026). *The Position Curse: LLMs Struggle to Locate the Last Few Items in a List.* https://arxiv.org/abs/2605.07127 [dicek]
- Zhang, Cui, Huang, Sang (2026). *Positional Failures in Long-Context LLMs: A Blind Spot in Reasoning Benchmarks.* https://arxiv.org/abs/2605.23170 ; isi: https://arxiv.org/html/2605.23170v1 [dicek]

### 13.2 Laporan dan blog
- Hong, Troynikov, Huber (14 Jul 2025). *Context Rot: How Increasing Input Tokens Impacts LLM Performance.* Chroma. https://research.trychroma.com/context-rot [dicek]; kode https://github.com/chroma-core/context-rot
- Anthropic (29 Sep 2025). *Effective context engineering for AI agents.* https://www.anthropic.com/engineering/effective-context-engineering-for-ai-agents [dicek]
- Anthropic (24 Nov 2025). *Introducing advanced tool use on the Claude Developer Platform.* https://www.anthropic.com/engineering/advanced-tool-use [dicek]
- Anthropic (pengumuman beta 14 Agu 2024; halaman kini di claude.com bertanggal 14 Agu 2025). *Prompt caching with Claude.* https://claude.com/resources/articles/prompt-caching [dicek]

### 13.3 Dokumentasi vendor (semua dibuka 24 Des 2026)
- Anthropic Prompt caching: https://platform.claude.com/docs/en/build-with-claude/prompt-caching [dicek]
- Anthropic Pricing: https://platform.claude.com/docs/en/about-claude/pricing [dicek]
- Anthropic Context windows: https://platform.claude.com/docs/en/build-with-claude/context-windows [dicek]
- Anthropic Compaction (overview, on-demand, threshold): https://platform.claude.com/docs/en/build-with-claude/compaction [dicek]; https://platform.claude.com/docs/en/build-with-claude/compaction-on-demand [dicek]; https://platform.claude.com/docs/en/build-with-claude/compaction-threshold [dicek]
- Anthropic Context editing: https://platform.claude.com/docs/en/build-with-claude/context-editing [dicek]
- Anthropic Memory tool: https://platform.claude.com/docs/en/agents-and-tools/tool-use/memory-tool [dicek]
- Anthropic Task budgets: https://platform.claude.com/docs/en/build-with-claude/task-budgets [dicek]
- Anthropic Prompting best practices: https://platform.claude.com/docs/en/build-with-claude/prompt-engineering/claude-prompting-best-practices [dicek]
- Anthropic Release notes: https://platform.claude.com/docs/en/release-notes/overview [dicek]
- OpenAI Prompt caching: https://developers.openai.com/api/docs/guides/prompt-caching [dicek]
- OpenAI Compaction: https://developers.openai.com/api/docs/guides/compaction [dicek]
- OpenAI Prompt engineering: https://developers.openai.com/api/docs/guides/prompt-engineering [dicek]
- OpenAI Conversation state: https://developers.openai.com/api/docs/guides/conversation-state [dicek]
- OpenAI Pricing: https://developers.openai.com/api/docs/pricing [dicek]; model GPT-6.3 Astra: https://developers.openai.com/api/docs/models/gpt-6.3-astra [dicek]; changelog: https://developers.openai.com/api/docs/changelog [dicek]
- Gemini Caching: https://ai.google.dev/gemini-api/docs/caching [dicek]; Pricing: https://ai.google.dev/gemini-api/docs/pricing [dicek]; Prompting strategies: https://ai.google.dev/gemini-api/docs/prompting-strategies [dicek]; model Carbon: https://aistudio.google.com/docs/models/gemini-4-carbon [dicek]
- DeepSeek Context caching: https://api-docs.deepseek.com/guides/kv_cache [dicek]
- xAI Models dan Prompt caching: https://docs.grok.com/developers/models [dicek]; https://docs.grok.com/developers/advanced-api-usage/prompt-caching [dicek]
- DSPy Optimizers: https://dspy.ai/learn/optimization/optimizers/ (sumber markdown di GitHub stanfordnlp/dspy dibaca) [dicek]
- PyPI: https://pypi.org/pypi/dspy/json, https://pypi.org/pypi/gepa/json, https://pypi.org/pypi/textgrad/json, https://pypi.org/pypi/anthropic/json, https://pypi.org/pypi/openai/json, https://pypi.org/pypi/google-genai/json [dicek]

### 13.4 Model dan repositori
- Qwen/Qwen2.5-0.5B (Apache-2.0), revisi 060db6499f32faf8b98477b0a26969ef7d8b9987: https://huggingface.co/Qwen/Qwen2.5-0.5B [dicek dari cache lokal; lisensi via R25]
- GEPA: https://github.com/gepa-ai/gepa ; OPRO: https://github.com/google-deepmind/opro ; NoLiMa: https://github.com/adobe-research/NoLiMa (dari abstrak, tidak dibuka)

### 13.5 Cara membaca paper terpenting
- **Liu dkk., Lost in the Middle.** Baca §2 (setup QA multi-dokumen) dan Gambar 5, lalu langsung Lampiran G untuk angka per posisi; Tabel 1 (closed-book dan oracle) adalah garis acuan yang membuat hasilnya bermakna. §3 (retrieval key-value sintetis) menunjukkan bahwa kegagalan bukan hanya soal memahami teks. Ingat modelnya generasi 2023 dan panjang input hanya ±1,5–5K token: yang dipelajari adalah **metode** pengukuran posisi.
- **Sclar dkk., FormatSpread.** Baca abstrak dan bagian definisi ruang format (perturbasi atomik: pemisah, kapitalisasi, spasi), lalu gambar sebaran akurasi per tugas. Poin metodologis yang harus dibawa ke M40: laporkan interval kinerja lintas format, bukan satu format.
- **Lu dkk., Fantastically Ordered Prompts.** Baca §3 (eksperimen permutasi 24 urutan untuk 4 contoh) dan bagian "not transferable across models". Metode entropi pada set dev buatan sendiri bersifat opsional; yang penting adalah fakta bahwa urutan saja bisa menentukan hasil.
- **Khattab dkk., DSPy** (lanjutkan dengan Opsahl-Ong dkk. MIPRO dan Agrawal dkk. GEPA). Baca bagian signature, modul, dan teleprompter/optimizer di paper DSPy; dari MIPRO baca formulasi masalah (instruksi + demonstrasi per modul, tanpa label per modul); dari GEPA baca algoritma refleksi + Pareto dan tabel perbandingan dengan GRPO dan MIPROv2. Perhatikan biaya optimasi (jumlah rollout) di setiap tabel.
- **Chroma, Context Rot** (laporan teknis, bukan peer review). Baca bagian metodologi tiap eksperimen (needle–question similarity, distractor, struktur haystack, LongMemEval) sebelum grafiknya; catat bahwa juri adalah GPT-4.1 yang diselaraskan dengan penilaian manusia.

## 14. Glosarium modul

- **Prompt**: seluruh urutan token masukan untuk satu pemanggilan model (definisi tool, instruksi, riwayat, dokumen, pertanyaan) yang dirender dari struktur API melalui template chat.
- **Few-shot prompting**: memberi beberapa contoh input → output di dalam prompt agar model meniru tugas dan formatnya tanpa mengubah bobot; zero-shot tanpa contoh, one-shot satu contoh.
- **Prompt chaining**: memecah tugas menjadi beberapa pemanggilan berurutan; keluaran satu langkah menjadi masukan langkah berikutnya, sehingga tiap langkah bisa dicatat, dievaluasi, atau dicabangkan.
- **Context engineering**: kumpulan strategi untuk memilih, menyusun, dan merawat token yang masuk ke context window selama inferensi (instruksi, tool, riwayat, dokumen, memori), dengan tujuan token bersinyal tinggi sesedikit mungkin.
- **Anggaran konteks**: perhitungan porsi context window untuk system prompt, definisi tool, riwayat, dokumen, thinking, dan keluaran; jumlahnya tidak boleh melebihi jendela dan sebaiknya di bawah ambang tarif panjang.
- **Prompt caching**: memakai ulang KV state awalan prompt yang identik dari permintaan sebelumnya dalam masa berlaku tertentu, sehingga token awalan ditagih dengan tarif baca yang jauh lebih murah dan prefill lebih cepat.
- **Compaction**: mengganti bagian lama percakapan dengan ringkasan (oleh model, di server atau di aplikasi) agar percakapan panjang tetap muat dan konteks aktif tetap kecil.
- **Context editing**: menghapus bagian tertentu dari riwayat menurut aturan (misalnya hasil tool lama atau blok thinking lama) tanpa meringkas; pada Anthropic dilakukan di server sebelum prompt sampai ke model.
- **Context rot**: penurunan akurasi dan recall model seiring bertambahnya jumlah token di konteks, meskipun informasi yang dibutuhkan ada di sana.
- **Lost in the middle**: pola ketika model lebih baik memakai informasi di awal dan akhir konteks daripada di tengah (kurva-U, Liu dkk. 2023); besarnya berbeda antar model dan kondisi.
- **Memori di luar konteks**: informasi yang disimpan di luar context window (berkas catatan, basis data, indeks) dan dimuat kembali hanya saat dibutuhkan, misalnya lewat memory tool atau retrieval.
- **Optimasi prompt**: mencari instruksi dan contoh yang memaksimalkan metrik pada data evaluasi secara otomatis dengan bantuan LLM (APE, OPRO, DSPy/MIPROv2, GEPA).

Istilah tambahan (tidak dimiliki modul lain; definisikan di halaman ini bila dipakai):
- **Breakpoint cache**: titik dalam prompt tempat awalan ditulis ke cache (`cache_control` Anthropic, `prompt_cache_breakpoint` OpenAI).
- **TTL cache**: masa berlaku entri cache sejak terakhir ditulis atau dibaca (5 menit/1 jam Anthropic; minimal 30 menit/12 jam OpenAI).
- **Tarif konteks panjang**: harga per token yang lebih tinggi untuk seluruh permintaan bila input melewati ambang (272K OpenAI, 200K xAI, 100K Haiku 5.5).

Istilah milik modul lain yang dipakai (tautkan, jangan definisikan ulang): System prompt, Token akhir giliran (M22); In-context learning (M14); Context window, KV cache (M13); Prefix caching (M39); RAG (M29); Anggaran tugas, Subagent, Isolasi konteks, Harness (M33); Chain-of-thought, Token thinking, Reasoning effort (M25); Prompt injection (M32; pertahanan berlapis di M43); Function calling, Tool call (M31); Structured output (M26); Harga per token (M45); Tokenizer (M06).

## 15. Catatan ketidakpastian & koreksi

### 15.1 Belum terverifikasi atau berbatas
- Jendela konteks Anthropic ditulis "1M" tanpa angka persis; lab memakai 1.000.000 (belum terverifikasi apakah 1.000.000 atau 1.048.576).
- Jendela 1M Gemini Neon dan Helium terkonfirmasi verifikator dari halaman pricing ("unified 1M-token context window", 24 Des 2026); keluaran default 64K (S1) tetap belum dibuka ulang; jendela dan harga cache DeepSeek berasal dari R25 (tidak dibuka ulang di riset ini).
- Jumlah token instruksi tersembunyi OpenAI dan Google untuk tool tidak dipublikasikan; lab memakai 0 untuk vendor itu dan memberi label.
- Nama parameter opt-out penulisan cache Gemini menjelang 12 Jan 2027 tidak dibaca (halaman hanya menyebut bahwa opt-out tersedia).
- Detail compaction on-demand Anthropic di luar `{"type": "summarize"}` (varian keep-recent-turns, background) tidak dibaca sampai nama parameternya.
- Angka latensi cache bersumber hanya dari pengumuman Anthropic 2024 (model 2024); tidak ada angka latensi resmi 2026 yang ditemukan. OpenAI secara eksplisit tidak menjamin latensi lebih rendah.
- Klaim "Queries at the end can improve response quality by up to 30 percent in tests" (Anthropic) dan peningkatan akurasi Tool Search (49% → 74%, 79,5% → 88,1%) adalah pengujian internal vendor tanpa rincian metode.
- Klaim talk "Context Engineering in 2026" (97% hit, 95% vs 32%, fakta bertahan sampai 800.000 token, compaction harus >50× untuk balik modal) hanya dari deskripsi/chapter video; transkrip tidak terbaca; satu aplikasi.
- Laporan Chroma adalah laporan teknis perusahaan (bukan peer review); temuan "haystack acak lebih baik" konsisten di 18 model tetapi mekanismenya tidak dijelaskan.
- Venue Veseli dkk. (2508.07479): ringkasan mesin pencari menyebut COLM 2025, halaman arXiv tidak memuat komentar venue; tidak ditulis sebagai fakta.
- Klaim slide kuliah Stanford CS224V (Fall 2026) bahwa compaction hanya mempertahankan 17% aturan pengguna muncul di hasil pencarian, tetapi PDF-nya tidak dibuka; tidak dipakai.
- Pengukuran sensitivitas sendiri: satu model (0,5B, base), satu tugas biner yang mudah, 48 item, 4 contoh tetap; tanpa sampling (deterministik). Hasil tidak boleh digeneralisasi ke model frontier. Uji McNemar terbaik vs terburuk adalah perbandingan pasca-hoc dari 96 varian.
- Mekanisme context rot (n² relasi pasangan, distribusi panjang data latih) adalah penjelasan vendor/hipotesis, bukan hasil terukur.
- Tarif konteks panjang Grok 4.7 ($4/$12, cached $1 di catatan awal dan sidecar) tidak terbaca di teks halaman docs.grok.com (tab "Long context" tidak ikut terambil); yang terkonfirmasi hanya kalimat "We charge different rates for requests which exceed the 200K context window" (verifikator, 24 Des 2026). Lab memberi label "belum terverifikasi ulang" bila memakai angka ini.
- Tanggal hari beberapa rilis OpenAI tidak terkonfirmasi ulang oleh verifikator: GPT-5.6 + kontrol caching eksplisit (9 Jul 2026; bulan Juli terkonfirmasi), compaction latar belakang default di Agents API (30 Okt 2026; bulan Oktober terkonfirmasi), Agents API beta publik (10 Sep 2026; tidak terkonfirmasi).

### 15.2 Sumber yang bertentangan atau perlu catatan
- Halaman `claude.com/resources/articles/prompt-caching` menampilkan "Date August 14, 2025", tetapi release notes Anthropic mencatat beta prompt caching pada 14 Agustus 2024 dan isi artikel menyebut Claude 3.5 Sonnet serta pembaruan GA 17 Desember 2024. Dipakai 2024.
- Penempatan konteks: OpenAI menaruh "Context" di akhir developer message (sesudah instruksi dan contoh), Anthropic menaruh dokumen panjang di atas (sebelum pertanyaan, instruksi, contoh). Keduanya sepakat pertanyaan sesudah data panjang dan bagian stabil di depan; halaman jangan menyajikannya sebagai kontradiksi tanpa penjelasan ini.
- Status memory tool: beta sejak 29 Sep 2025; release notes 17 Feb 2026 menyatakan memory tool (bersama tool search dan tool use examples) tidak lagi memerlukan header beta. Tidak ada pertentangan (koreksi verifikator 24 Des 2026).

### 15.3 Koreksi terhadap spesifikasi, FACTS, catatan pramuka, dan riset lain
- **Spesifikasi M27, lab sensitivitas:** pengukuran nyata pada tugas yang bisa diselesaikan model kecil memberi sebaran 12,5 poin (42–48/48), bukan puluhan poin. "Yang harus disadari" tetap benar, tetapi halaman harus menyandingkan angka sendiri dengan angka literatur (Sclar 76 poin; Lu acak vs SOTA) dan menyatakan bahwa besar sensitivitas bergantung tugas dan model.
- **Spesifikasi, lab 3D:** data posisi 2026 yang tersedia hanya dua posisi (akhir/tengah); permukaan hanya untuk data Liu dkk., data 2026 ditampilkan sebagai pita.
- **R25 §7 ("Harga cache Anthropic tidak dicek"):** kini terverifikasi: Opus 5.6 tulis 5 menit $5, 1 jam $8, baca $0,20 (0,05×); Fable 5.2 tulis $10/$16, baca $0,20 (0,025×); Sonnet 5.6 baca $0,10.
- **S1 §8.1 ("cached input ≈5–10% harga input"):** rentang 24 Des 2026 lebih lebar: 2,5% (Fable/Mythos 5.1–5.2), 5% (Opus/Sonnet 5.5–5.6, GPT-6.3/6.2 Astra, Gemini 4), 10% (Haiku, GPT-6 Luna), 25% (Grok 4.7), ±2% (`deepseek-flash`). Ditambah: tarif **tulis** 1,25× kini dikenakan Anthropic dan OpenAI GPT-5.6+, dan Gemini 4 mulai 12 Jan 2027.
- **S1 §7.1 ("Compaction, context editing, … task budgets (Anthropic)"):** benar; tambahan: OpenAI juga punya compaction server-side (10 Feb 2026) dan `/responses/compact` (11 Des 2025), bukan hanya "background mode dan persistent reasoning".
- **Pengetahuan umum lama "Gemini mendukung explicit caching":** untuk Gemini 4 tidak lagi; hanya implisit (explicit `cachedContents` hanya model lama).
- **Template riset R22 §9 ("Prompt injection (M32)"):** konsisten dengan OWNERSHIP (pemilik istilah M32; topik pertahanan M43).

### 15.4 Koreksi dari build dan review M27 (26 Des 2026)
- §2.2 dan §7.5 (k = 1): contoh negatif tunggal [7] "Aplikasinya sering macet, buang-buang waktu." hanya memberi 42/48 benar dengan 62,5% prediksi positif, bukan 45–46 seperti tertulis untuk "negatif tunggal"; tiga contoh negatif lainnya memang 45–46. Contoh positif tunggal mendorong 58,3–62,5% prediksi positif (riset: 60–62,5%). Bukti: varian "jumlah" k = 1 di sidecar, diturunkan ulang oleh `code/buat_aset.py`.
- §7.4 kasus tepi: dengan kapasitas ringkasan cap = 0, simulator tidak menambah overhead 60 token (ringkasannya kosong), bukan "hanya overhead"; hasilnya total 95.145 token dan 1/10 fakta selamat (`code/compaction_sim.py`). Enam baris tabel riset cocok persis.
- §2.4: "tool dan riwayat 3,9× thinking + jawaban" tepatnya 154.068 / 40.000 = 3,85×.
- §4.7: di bawah beban 4 agent paralel, waktu inferensi Qwen2.5-0.5B per varian ±8–13 dtk (riset: ±7–8 dtk; reviewer pada mesin lebih senggang 3,5–6,4 dtk). Halaman dan README menulis rentang.
- Semua vektor uji lain §7.1–§7.5 (anggaran, biaya cache, titik impas, pertumbuhan riwayat 1.485.000/545.000/210.830, compaction, awalan 14/77–75/77–42, posisi Liu/Zhang, Wilson, McNemar 0,03125) direproduksi skrip builder dan selftest browser tanpa selisih.
- Klaim yang dicek ulang orchestrator terhadap dokumentasi resmi yang dibundel skill claude-api (cache 10 Des 2026): minimum awalan cache Claude Opus 5.6 = 512 token, baca cache Opus 5.6 = 0,05× harga input ($0,20/MTok), maksimum 4 breakpoint.

### Log verifikasi (24 December 2026)

Verifikator independen, 24 Des 2026. Sumber dibuka ulang dengan `tools/fetch-text.mjs` (salinan teks di `.work/scratch/verifikasi-M27/pages/`), hitungan diulang di `.work/scratch/verifikasi-M27/check.py`, video dengan `tools/yt-verify.mjs`.

| # | Klaim | Verdict | Sumber | Perubahan |
|---|---|---|---|---|
| 1 | Pengali cache Anthropic: tulis 1,25× (5m) / 2× (1h), baca 0,1×; 0,05× Opus/Sonnet 5.5–5.6; 0,025× Fable/Mythos 5.1–5.2 | benar | platform.claude.com …/prompt-caching (catatan kaki tabel harga) | — |
| 2 | Harga Fable 5.2, Opus 5.6, Sonnet 5.6, Haiku 5.5 (input/output/tulis 5m/tulis 1h/baca; Haiku >100K) | benar | prompt-caching + …/about-claude/pricing | — |
| 3 | Minimum cache Anthropic 512 / 1.024 / 2.048 / 4.096 | sebagian salah: "512 untuk model 5.x" tidak berlaku bagi Sonnet 5 (1.024) | prompt-caching, tabel "Minimum prompt length" | §2.6, §3.2, Fakta: "kecuali Sonnet 5" |
| 4 | Maks 4 breakpoint, lookback 20 blok, "100 percent identical prompt segments", TTL dihitung dari awal permintaan | benar | prompt-caching | — |
| 5 | System prompt tool tersembunyi 285 / 286 / 675 (any/tool 406, 804); bash 325; text editor 974 | benar | pricing | — |
| 6 | "A 900k-token request is billed at the same per-token rate as a 9k-token request" (Claude 4.6+ kecuali Haiku 5.5) | benar | pricing | — |
| 7 | Context editing: header `context-management-2025-06-27`, default `trigger` 100.000, `keep` 3; default thinking per kelas model | benar | …/context-editing | — |
| 8 | `compact_20260112`: beta `compact-2026-01-12`, default 150.000, minimal 50.000, `pause_after_compaction` false, `instructions` null; `anthropic-version: 2026-10-21` di contoh | benar | …/compaction-threshold | — |
| 9 | Compaction on-demand `compact-2026-09-04`, rilis 14 Sep 2026 | benar | …/compaction-on-demand + release notes | — |
| 10 | Task budgets: `task-budgets-2026-03-13`, rilis 16 Apr 2026 (Opus 4.7), `remaining` default `total`, "countdown is visible only to the model" | benar | …/task-budgets + release notes | — |
| 11 | Memory tool `memory_20250818`; "automatically checks its memory directory"; status beta vs stable "bertentangan" | isi benar; klaim pertentangan salah: release notes 17 Feb 2026 menyatakan tanpa header beta | …/memory-tool + release notes | §2.8, K4, §15.2, Fakta |
| 12 | Tanggal Anthropic: 2024-08-14 caching beta, 2025-01-15, 2025-08-13, 2025-10-28, 2025-11-24, 2026-02-05, 2026-02-19, 2026-05-13 / 09-23, 2026-05-28, 2026-10-07; `inline-tools-2026-09-15` | benar | release notes | — |
| 13 | OpenAI GPT-5.6+: tulis 1,25× (30m) / 2,5× (12h); baca 0,1× atau 0,05× (6.3/6.2 Astra, 6.2/6.1 Sol, 6.1 Terra); minimum 1.024; maks 4 tulis; >15 permintaan/menit; `prewarm`; "not an additive fee"; "cache-hit probing" | benar | developers.openai.com …/guides/prompt-caching | — |
| 14 | Mulai GPT-6.2, `instructions` ditaruh sesudah input, di luar breakpoint | benar | idem | — |
| 15 | Harga OpenAI (Astra $8/$40, Long $16/$60, cached $0,40/$0,80, tulis $10/$20 dan $20/$40; Sol, Terra, Luna); ambang 272.000 termasuk cached | benar | …/pricing | — |
| 16 | GPT-6.3 Astra: jendela 1.050.000, input maks 922.000, keluaran maks 128.000 | benar | …/models/gpt-6.3-astra | — |
| 17 | OpenAI compaction: `compact_threshold`, `compaction_trigger`, "opaque", "can change the prefix"; server-side 10 Feb 2026; `/responses/compact` 11 Des 2025 | benar | …/guides/compaction + changelog | — |
| 18 | Changelog OpenAI: caching eksplisit GPT-5.6 (Jul 2026), 12 jam (20 Okt), retensi 24h default (29 Mei 2026), dashboard (20 Agu), Diagnostics GA (8 Sep), compaction latar belakang default (Okt 2026) | benar sampai bulan; hari 9 Jul, 30 Okt, dan 10 Sep (Agents API) tidak terkonfirmasi | changelog | dicatat di §15.1 |
| 19 | Gemini 4: caching implisit saja, minimum 4.096, diskon 95%, TTL best-effort ≤24 jam RAM, SSD ≤12 jam; mulai 12 Jan 2027 tulis 1,25× + TTL minimum 5 menit; opt-out; "first token that differs" | benar | ai.google.dev/gemini-api/docs/caching.md.txt | — |
| 20 | Harga Gemini Carbon $4/$20 (cache $0,20, "Implicit caching only"), Neon $3/$15, Helium $1,50/$7,50; jendela 1M Neon/Helium | benar | …/pricing.md.txt | §15.1 diperbarui |
| 21 | Grok 4.7: konteks 500K, $2/$6, cached $0,50; `prompt_cache_key` atau `x-grok-conv-id` | benar | docs.grok.com models, grok-4.7, prompt-caching | — |
| 22 | Grok 4.7: ambang "≥200K" dan tarif panjang $4/$12 (cached $1) | ambang salah tulis (dokumen: "exceed the 200K", jadi >200K); angka tarif panjang tidak terbaca → belum terverifikasi | docs.grok.com/developers/models/grok-4.7 | §2.4, §5.1, §5.2, Fakta, sidecar (`p_long_catatan`, id ≤200K); dicatat di §15.1 |
| 23 | Liu dkk.: Lampiran G (GPT-3.5-Turbo 75,8/57,2/53,8/55,4/63,2; Claude-1.3; Claude-1.3 (100K)), Tabel 1 closed-book/oracle, Tabel 3 panjang 1.475,6/2.946,2/4.419,2 | benar | arxiv.org/html/2307.03172v3 | — |
| 24 | NoLiMa: 11 dari 13 model < 50% pada 32K; GPT-4o 99,3 → 69,7 | benar | arXiv 2502.05167 | — |
| 25 | RULER: 17 model, 13 tugas | benar | arXiv 2404.06654 | — |
| 26 | Du dkk.: 5 LLM, turun 13,9–85%; Findings of EMNLP 2025 | benar | arXiv 2510.05381 | — |
| 27 | Veseli dkk. (10 Agu 2025): efek terkuat saat input ≤50% jendela | benar | arXiv 2508.07479 | — |
| 28 | Zhang dkk. 2605.23170 (22 Mei 2026): MiMo-v2-Flash −88 poin di 64K (tengah 8%), MiMo-V2.5-Pro 32 poin, questions_only_v2 −16 s.d. −56 poin, N = 50, seed 42; 2605.07127 (8 Mei 2026) judul dan penulis | benar | arXiv abs + html v1 | — |
| 29 | GEPA: +6% rata-rata vs GRPO (hingga 20%), hingga 35× lebih sedikit rollout, >10% di atas MIPROv2; v2 14 Feb 2026; ICLR 2026 (Oral) | benar | arXiv 2507.19457 | — |
| 30 | APE 19/24; OPRO +8% / +50%; MIPRO 5 dari 7, hingga 13%; TextGrad 51% → 55%; DSPy >25% | benar | abstrak arXiv | — |
| 31 | Sclar 76 poin; Zhao 30,0% absolut; Lu 13% relatif; Min "barely hurts", 12 model | benar | abstrak arXiv | — |
| 32 | PyPI: dspy 3.5.1 (2026-12-18, MIT; 3.0.0 2025-08-12), gepa 0.1.4 (2026-07-15, MIT), textgrad 0.1.8 (2025-03-26), anthropic 2.25.0, openai 3.76.1, google-genai 3.12.0, tiktoken 0.14.0, transformers 5.27.1 | benar | pypi.org JSON | — |
| 33 | Blog Anthropic 29 Sep 2025 (definisi context engineering, "minimal does not necessarily mean short", "1,000-2,000 tokens", "first lever") dan 24 Nov 2025 (58 tool ±55K, 134K, 77K → 8,7K, 49 → 74%, 79,5 → 88,1%) | benar | anthropic.com/engineering | — |
| 34 | Chroma Context Rot: 14 Jul 2025, 18 LLM, 69 dari 194.480 panggilan ditolak, LongMemEval ±113K token, 306 prompt | benar | research.trychroma.com/context-rot | — |
| 35 | Kutipan Prompting best practices Anthropic (3–5 contoh, "up to 30 percent", "brilliant but new employee", instruksi positif, contoh ellipses, chaining) dan OpenAI Conversation state ("independent and stateless"; `previous_response_id` tetap ditagih) | benar | platform.claude.com; developers.openai.com | — |
| 36 | 8 ID video (6 utama + 2 cadangan) | benar: semua ok, playable, embeddable; judul, kanal, durasi, tanggal cocok | tools/yt-verify.mjs | — |
| 37 | Hitungan ulang: biaya cache (4,36/0,80/5,36/0,95; Astra 8,72/1,60; Luna 0,109/0,02475; Carbon 0,75), titik impas, pertumbuhan riwayat (1.485.000; 545.000; 210.830; 5.470.000; 1.105.000), Wilson 95%, McNemar 0,03125, ukuran KV, kuis 1 dan 5 | benar | check.py | — |
| 38 | §0 butir 9: "cache malah 25% lebih mahal" dengan contoh $5,36 vs $4,36 | salah hitung: 25% hanya bagian awalan; total +22,9% | hitungan ulang | §0 butir 9 |
| 39 | §2.3: system prompt 50 giliran "setara 7.500 + 3.750" | salah hitung (giliran pertama terhitung dua kali): 49 × 3.000 × 0,05 = 7.350; total 11.100 | hitungan ulang | §2.3 |
| 40 | Vektor uji 2 `lab-anggaran-konteks` dan contoh tarif Long di §2.4 (275.484) | angka benar, tetapi syaratnya tidak tertulis: juga tanpa tool bawaan Anthropic (bash, text editor) | hitungan ulang | §2.4 dan §7.1 diperjelas |

Cakupan terhadap spesifikasi: 5 lab lengkap (algoritma + 5–6 vektor uji), G1–G6 ada, `meta.fns` kosong (kartu `kind: 'api'` K1–K9 ada), 12 istilah milik modul terdefinisi, 8 deliverable riset, 3 hitungan wajib, dan 5 miskonsepsi wajib ada. Tidak ada kekurangan cakupan.

### Fakta lintas modul
- Anthropic prompt caching: tulis 1,25× (TTL 5 menit) atau 2× (1 jam), baca 0,1×; pengecualian baca 0,05× (Opus 5.6/5.5, Sonnet 5.6/5.5) dan 0,025× (Fable/Mythos 5.1–5.2); minimum 512 token untuk model 5.x kecuali Sonnet 5 (1.024); maksimal 4 breakpoint; lookback 20 blok — platform.claude.com/docs/en/build-with-claude/prompt-caching, 2026-12-24
- Harga cache Anthropic per 1M (input / tulis 5m / tulis 1h / baca / output): Fable 5.2 $8/$10/$16/$0,20/$40; Opus 5.6 $4/$5/$8/$0,20/$20; Sonnet 5.6 $2/$2,50/$4/$0,10/$10; Haiku 5.5 ≤100K $0,10/$0,125/$0,20/$0,01/$0,50, >100K $0,50/$0,625/$1/$0,05/$2,50 — platform.claude.com prompt-caching, 2026-12-24
- OpenAI GPT-5.6+: caching implisit atau eksplisit (`prompt_cache_options`, `prompt_cache_breakpoint`), tulis 1,25× (TTL minimum 30 menit) atau 2,5× (12 jam, sejak 2026-10-20), baca 0,1× (0,05× untuk GPT-6.3/6.2 Astra, 6.2/6.1 Sol, 6.1 Terra), minimum 1.024 token terlihat, maksimal 4 tulis per permintaan — developers.openai.com/api/docs/guides/prompt-caching + changelog, 2026-12-24
- OpenAI tarif Long: input >272.000 token (termasuk cached) → seluruh token permintaan memakai tarif Long; GPT-6.3 Astra $8/$40 → $16/$60, cached $0,40 → $0,80, tulis 30 menit $10 → $20 — developers.openai.com/api/docs/pricing.md, 2026-12-24
- Gemini 4 (Carbon/Neon/Helium/Hydrogen): hanya caching implisit, minimum 4.096 token, baca 0,05× (Carbon $0,20, Neon $0,15, Helium $0,075 per 1M), tanpa biaya simpan dan tulis; mulai 2027-01-12 tulis 1,25× dengan TTL minimum 5 menit; tarif Gemini 4 tidak bertingkat 200K — ai.google.dev/gemini-api/docs/caching + pricing, 2026-12-24
- Grok 4.7: konteks 500K; ≤200K $2/$6 (cached $0,50); permintaan yang melewati 200K ditagih tarif lain (angka belum terverifikasi ulang); caching otomatis, disarankan `prompt_cache_key`/`x-grok-conv-id` — docs.grok.com, 2026-12-24
- Anthropic: Claude 4.6+ selain Haiku 5.5 memakai tarif standar di seluruh jendela 1M; Haiku 5.5 prompt >100.000 token bertarif lebih tinggi dan cache read/write dihitung ke panjang prompt — platform.claude.com/docs/en/about-claude/pricing, 2026-12-24
- Anthropic tool use: system prompt tool tersembunyi 285 token (Opus/Sonnet 5.6, tool_choice auto/none), 286 (Opus/Sonnet 5.5, Haiku 5.5), 675 (Opus 4.7); bash +325, text editor +974 (Claude 4.7+); computer toolset ±4.500, browser toolset ±6.600 — platform.claude.com pricing, 2026-12-24
- Anthropic (24 Nov 2025): 58 tool MCP dari lima server ±55.000 token; pernah teramati 134.000 token definisi tool; Tool Search 77K → 8,7K token (−85%) — anthropic.com/engineering/advanced-tool-use, 2026-12-24
- Anthropic context editing (beta `context-management-2025-06-27`, 2025-09-29): `clear_tool_uses_20250919` default trigger 100.000 token input dan keep 3; `clear_thinking_20251015` (2025-10-28); compaction ambang `compact_20260112` (beta `compact-2026-01-12`, 2026-02-05) default 150.000, minimal 50.000; compaction on-demand beta `compact-2026-09-04` (2026-09-14) — platform.claude.com docs + release notes, 2026-12-24
- OpenAI compaction: `context_management: [{"type": "compaction", "compact_threshold": …}]` di Responses API (2026-02-10), item `compaction_trigger`, `POST /v1/responses/compact` (2025-12-11); item compaction terenkripsi dan "opaque" — developers.openai.com guides/compaction + changelog, 2026-12-24
- Anthropic memory tool `memory_20250818` (beta 2025-09-29, tanpa header beta sejak 2026-02-17) berjalan di sisi klien pada direktori `/memories` — platform.claude.com memory-tool, 2026-12-24
- API LLM stateless: "each text generation request is independent and stateless"; dengan `previous_response_id` semua token input sebelumnya tetap ditagih sebagai input — developers.openai.com/api/docs/guides/conversation-state, 2026-12-24
- Lost in the Middle: GPT-3.5-Turbo 20 dokumen 75,8/57,2/53,8/55,4/63,2% (posisi 1/5/10/15/20), closed-book 56,1%, oracle 88,3%; input rata-rata 1.476/2.946/4.419 token untuk 10/20/30 dokumen — arXiv 2307.03172v3 Lampiran G dan Tabel 1, 3, 2026-12-24
- Zhang dkk. 2026: penurunan tengah vs akhir (GSM8K, 64K, filler with_solutions) MiMo-v2-Flash −88, MiMo-V2.5-Pro −32, DeepSeek-V4-Pro −4 poin; dengan filler questions_only_v2 empat rilis baru turun 16–56 poin — arXiv 2605.23170v1, 2026-12-24
- NoLiMa: pada 32K, 11 dari 13 model turun di bawah 50% skor konteks pendeknya; GPT-4o 99,3% → 69,7% — arXiv 2502.05167, 2026-12-24
- RULER: dari 17 model yang mengaku ≥32K, hanya separuh yang memuaskan di 32K — arXiv 2404.06654, 2026-12-24
- Chroma Context Rot (2025-07-14): 18 model; LongMemEval terfokus ±300 token vs penuh ±113K token (306 soal); haystack acak lebih baik daripada haystack runtut di 18 model — research.trychroma.com/context-rot, 2026-12-24
- Pengukuran CPU Qwen2.5-0.5B (rev 060db64, bf16→fp32): sentimen 48 ulasan Indonesia; 96 varian (24 urutan × 4 format, contoh sama) 42–48 benar (87,5–100%), zero-shot berinstruksi 43–45 — mesin, 2026-12-24
- dspy 3.5.1 (2026-12-18, MIT; 3.0.0 2025-08-12); gepa 0.1.4 (2026-07-15, MIT); textgrad 0.1.8 (2025-03-26, tanpa rilis sesudahnya) — pypi.org JSON, 2026-12-24
- SDK vendor di PyPI: anthropic 2.25.0 (2026-12-22), openai 3.76.1 (2026-12-23), google-genai 3.12.0 (2026-12-18); header contoh Anthropic `anthropic-version: 2026-10-21` — pypi.org + platform.claude.com, 2026-12-24
- transformers 5.27.1: `DynamicCache.batch_repeat_interleave(self, repeats: int)` mengulang cache in-place; `BaseModelOutputWithPast` punya field `cache` (bukan `past_key_values`) — introspeksi [mesin], 2026-12-24
- Prompt caching Anthropic beta 2024-08-14 (Claude 3.5 Sonnet era): TTFT 100K token 11,5 → 2,4 dtk (−79%), many-shot 10K 1,6 → 1,1 dtk, 10 giliran ±10 → ±2,5 dtk; OpenAI prompt caching otomatis 2024-10-01 — release notes Anthropic, changelog OpenAI, claude.com, 2026-12-24
- tiktoken 0.14.0 o200k_base: system prompt 77 token dengan jam di awal → hanya 14 token awalan identik saat menit berubah; jam di akhir → 75/77 — mesin, 2026-12-24
