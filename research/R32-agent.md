# R32 — Agent: Loop, Memori & Keandalan
> Riset swarm • Tanggal: 2026-12-24 • Modul: modules/m32-agent/ • Status: final

## 0. Ringkasan untuk builder

1. **Definisi kerja yang dipakai modul:** agent = model + tool + loop + kondisi berhenti, dengan model yang **memilih sendiri** langkah berikutnya. Sumber primer: Anthropic (19 Des 2024) membedakan *workflows* ("LLMs and tools are orchestrated through predefined code paths") dari *agents* ("LLMs dynamically direct their own processes and tool usage"); pada 29 Sep 2025 Anthropic meringkasnya menjadi "LLMs autonomously using tools in a loop". Pembeda dengan alur kerja bukan kepintaran model, tetapi **siapa yang memegang alur kendali**: kode atau model.
2. **Aha moment pertama — loop itu sederhana.** Loop agent cukup ±30 baris Python (§4.1, dijalankan). Kerumitannya ada di sekelilingnya: isi konteks tiap putaran, kondisi berhenti, verifikasi, izin. OpenAI Agents SDK 0.30.0 (24 Des 2026) memakai `max_turns=10` sebagai default dan melempar `MaxTurnsExceeded` (introspeksi + smoke test dengan model tiruan, §4.2).
3. **Aha moment kedua — keandalan runtuh secara eksponensial.** Peluang tugas n langkah berhasil \(p^n\). 99% per langkah → 36,6% pada 100 langkah; untuk 50% keberhasilan dibutuhkan p = 0,9330 (n = 10), 0,99309 (n = 100), 0,999307 (n = 1.000). Miskonsepsi "model 99% → agent 99%" dibongkar dengan angka ini.
4. **Verifikasi mengubah hitungannya.** Dengan deteksi d dan satu percobaan ulang: \(p' = p + (1-p)\,d\,p\). Contoh p = 0,99, d = 0,9 → p' = 0,99891 → 100 langkah: 89,7% (dari 36,6%). Verifikasi juga mengubah *jenis* kegagalan: dari "salah diam-diam lalu mengaku selesai" menjadi "berhenti dan minta bantuan". Rumus tertutup dicocokkan dengan Monte Carlo (RNG mulberry32 kursus) di §7.3.
5. **Konteks tumbuh kuadratik.** Tanpa compaction, total token masukan n putaran = \(n(S+u) + (a+o)\,n(n-1)/2\). Contoh S = 3.000, u = 200, a = 250, o = 1.500: 30 putaran → 857.250 token masukan (putaran terakhir 53.950); 100 putaran → 8.982.500; jendela 200K terlewati di putaran 114. Compaction dan caching milik M27 (`s-compaction`); di sini cukup angkanya.
6. **Lab paling bernilai:** `lab-keandalan-berantai` (kalkulator yang membongkar miskonsepsi terbesar) dan `lab-jejak-agent` (enam jejak, tiga gagal dengan pola berbeda: berputar-putar, salah membaca hasil, mengaku selesai). Pesan: kegagalan agent hampir selalu **terlihat di jejaknya**.
7. **Time horizon (METR): data primer sudah dibuka ulang.** Halaman `metr.org/time-horizons` "no longer actively updated" (terakhir 8 Sep 2026), data YAML berlisensi **CC BY 4.0**, 26 model 2019–2026, dengan peringatan "Measurements above 16 hrs are unreliable with our current task suite" (ditambahkan 8 Mei 2026). Entri terakhir: Claude Mythos Preview (early) p50 = 1.044,8 menit (≈17,4 jam), sudah di atas batas itu.
8. **Pembaruan METR terbaru ada, tetapi di laporan lain:** "Q4 2026 capability update" (20 Nov 2026) memakai suite gabungan TH1.1 + TH2. Di sana GPT-6 Astra p50 ≈ 2.416 menit (≈40,3 jam; CI 95% 13,2–2.645 jam), Claude Opus 5.5 ≈ 39,0 jam; doubling 3,61 bulan (CI 95% 2,08–4,94). Interval yang selebar itu adalah pesan utamanya: pengukuran sudah jenuh.
9. **Reproduksi angka METR.** OLS sederhana \(\log_2(\text{p50})\) terhadap tanggal rilis untuk titik frontier sejak 2023 dengan p50 ≤ 16 jam (14 titik) memberi doubling **128,7 hari**, persis angka `from_2023_on` di YAML METR (128,744). Builder bisa menulis fit ini di JavaScript dan mencocokkannya.
10. **Benchmark agent mengukur model + harness.** METR sendiri menulis bahwa ia memilih scaffold per model ("ReAct, Triframe, Claude Code, Codex, etc."); papan Terminal-Bench 4.1 mencantumkan kolom MODEL **dan** AGENT, biaya, token, dan CI 95%. Skor teratas sebagian besar papan tidak terbaca (halaman ber-JavaScript); jangan menulis angka dari sumber sekunder sebagai fakta.
11. **Keandalan lintas percobaan berbeda dari keandalan lintas langkah.** τ-bench (Yao dkk. 2024) memperkenalkan pass^k: gpt-4o ±61% pass^1 di τ-retail, tetapi ±25% pass^8. Agent yang "kadang berhasil" belum bisa dipakai tanpa pengawasan.
12. **Keamanan: setiap teks yang dibaca agent adalah permukaan serangan.** Indirect prompt injection (Greshake dkk. 2023); "lethal trifecta" (Willison, 16 Jun 2025): data pribadi + konten tak tepercaya + kemampuan berkomunikasi keluar. Anthropic (24 Nov 2025): tingkat keberhasilan serangan 1% "still represents meaningful risk. No browser agent is immune to prompt injection".
13. **Pertahanan berlapis, bukan larangan di prompt.** OpenAI (dokumentasi Guardrails and human review, dibaca 24 Des 2026): perlakukan dokumen, hasil tool, dan teks dari agent lain sebagai *untrusted input*; ikat persetujuan manusia pada argumen persis. Pola desain: Dual LLM, Plan-Then-Execute, Action-Selector, dll. (Beurer-Kellner dkk. 2025); CaMeL menyelesaikan 77% tugas AgentDojo dengan keamanan terbukti vs 84% tanpa pertahanan.
14. **Kapan bukan agent:** Anthropic: "finding the simplest solution possible ... This might mean not building agentic systems at all." Agent menukar latensi dan biaya dengan kemampuan; bila langkahnya bisa ditulis di muka, alur kerja lebih murah dan lebih bisa diprediksi.
15. **Jebakan terbesar untuk builder:** (a) menulis skor benchmark tanpa harness, versi, dan tanggal; (b) menyebut angka time horizon tanpa CI dan tanpa nama suite (TH1.1 vs TH1.1+TH2 memberi angka berbeda untuk model yang sama); (c) mendemonstrasikan prompt injection dengan payload yang bisa disalin ke sistem nyata — lab memakai domain `.invalid` dan aksi tiruan; (d) memakai nama "Agent Builder" OpenAI sebagai produk aktif: dokumentasinya menyatakan **ditutup 30 Nov 2026**.
16. **SDK untuk kartu `kind: 'api'`:** OpenAI Agents SDK (`openai-agents` 0.30.0, MIT, 24 Des 2026) — ringan (dry-run ke venv bersama hanya menambah 5 paket tanpa mengubah paket lain) dan bisa dijalankan offline dengan `Model` tiruan. Claude Agent SDK (`claude-agent-sdk` 0.2.205) aktif tetapi wheel-nya ±161 MB karena membawa CLI Claude Code; cukup disebut dengan versi.

## 1. Urutan pengajaran yang direkomendasikan

Total ±165 menit. Anchor wajib tidak diubah; satu subbagian tambahan (*kotak* "Agent sebagai mesin keadaan") diletakkan di dalam `s-loop-agent`, bukan anchor baru.

| # | Anchor | Isi | Lab / gambar | Menit |
|---|---|---|---|---|
| 1 | `s-apa-itu-agent` | Pertanyaan pemandu. Spektrum: satu pemanggilan → augmented LLM (retrieval, tool, memori) → alur kerja (jalur kode tetap) → agent (model memilih langkah). Definisi Anthropic 2024 dan 2025; empat komponen: model, tool, loop, kondisi berhenti. Miskonsepsi "agent = model lebih pintar". | G1 | 15 |
| 2 | `s-loop-agent` | ReAct (Thought → Action → Observation). Apa isi konteks tiap putaran (sistem + definisi tool + tugas + semua pasangan tool call/hasil sebelumnya). Kondisi berhenti: jawaban tanpa tool call, tool "selesai", batas putaran, anggaran token/waktu, deteksi pengulangan, eskalasi ke manusia. Hitungan token kumulatif. Kotak: agent sebagai mesin keadaan. | G2, `lab-jejak-agent`, `lab-graf-keadaan-3d`, video `v-loop-agent` | 30 |
| 3 | `s-perencanaan` | Rencana di muka (plan-then-execute) vs berselang-seling (ReAct) vs rencana ulang saat observasi membantah rencana. Dekomposisi. Daftar tugas (todo) sebagai memori kerja yang tahan compaction. Kapan masing-masing cocok; kaitan keamanan (rencana dibuat sebelum membaca data tak tepercaya). | jejak B3 di `lab-jejak-agent` | 15 |
| 4 | `s-memori-agent` | Memori jangka pendek (konteks) dan jangka panjang (catatan, berkas, basis data, retrieval). Taksonomi CoALA: working, episodic, semantic, procedural. MemGPT sebagai "virtual context". Apa yang layak disimpan dan apa yang berbahaya disimpan (keracunan memori). Tautan M27 (compaction), M29 (retrieval), M33 (memori berkas). | G4 | 15 |
| 5 | `s-keandalan` | \(p^n\); p untuk 50% pada n = 10/100/1.000; verifikasi dengan deteksi d dan percobaan ulang; tiga hasil akhir (berhasil / salah diam-diam / berhenti); biaya harapan. pass^k (τ-bench). Miskonsepsi "99% → 99%". | G3, `lab-keandalan-berantai` | 25 |
| 6 | `s-benchmark-agent` | Apa yang diukur benchmark agent aktif (SWE-bench dan keluarganya, Terminal-Bench 4.1, τ-bench/τ²/τ³, OSWorld 2.0, GAIA, WebArena, BrowseComp); versi; ketergantungan pada harness; biaya per tugas; kontaminasi. Miskonsepsi "skor hanya mengukur model". Tautan M40 dan M33. | tabel §5 | 20 |
| 7 | `s-time-horizon` | Definisi (waktu ahli manusia pada keberhasilan 50%/80%, fit logistik); TH1.0 → TH1.1 → TH2; doubling; 16 jam sebagai batas andal; halaman dibekukan; laporan Q4 2026; mengapa jenuh; rasio p80/p50 vs model "half-life". | `lab-time-horizon` | 20 |
| 8 | `s-keamanan-agent` | Agent yang bertindak; prompt injection langsung dan tidak langsung; lethal trifecta; OWASP LLM01:2025 dan ASI01 (Agentic Top 10 2026); hak akses minimum, daftar izin, sandbox, konfirmasi manusia terikat argumen, pemisahan data–instruksi; mengapa larangan di prompt tidak cukup. Tautan M31 (`s-keamanan-tool`) dan M43. | G5, `lab-injeksi` | 15 |
| 9 | `s-kapan-bukan-agent` | Biaya (token kumulatif), latensi, ketidakpastian; pola yang lebih sederhana; daftar periksa keputusan; jembatan ke M33. | tabel keputusan | 10 |

## 2. Penjelasan konsep inti

### 2.1 Apa itu agent (`s-apa-itu-agent`)

**Intuisi.** Model yang menjawab seperti konsultan yang diberi satu pertanyaan lewat surat: ia membalas sekali, selesai. Agent seperti pegawai magang yang diberi tugas dan akses ke beberapa alat: ia mencoba sesuatu, melihat hasilnya, mencoba lagi, dan berhenti ketika menurutnya tugas selesai. Otaknya bisa sama persis. Yang berbeda adalah **lingkungannya**: alat, kesempatan mencoba berulang kali, dan aturan kapan berhenti.

**Definisi formal (sumber primer).**
- Anthropic, "Building effective agents" (19 Des 2024): semua variasi disebut *agentic systems*, dengan pembedaan arsitektural: "**Workflows** are systems where LLMs and tools are orchestrated through predefined code paths. **Agents**, on the other hand, are systems where LLMs dynamically direct their own processes and tool usage, maintaining control over how they accomplish tasks." Halaman itu kini diberi catatan bahwa lanskap tooling-nya "has changed since December 2024" dan merujuk ke Claude Managed Agents (milik M33).
- Anthropic, "Effective context engineering for AI agents" (29 Sep 2025): "we've gravitated towards a simple definition for agents: LLMs autonomously using tools in a loop" (mengutip Simon Willison, 18 Sep 2025).
- Bangunan dasarnya menurut Anthropic adalah **augmented LLM**: "an LLM enhanced with augmentations such as retrieval, tools, and memory".

Kursus ini merumuskannya sebagai empat komponen:

$$\text{agent} = \underbrace{\text{model}}_{\text{memilih langkah}} + \underbrace{\text{tool}}_{\text{bertindak dan mengamati}} + \underbrace{\text{loop}}_{\text{mengulang}} + \underbrace{\text{kondisi berhenti}}_{\text{tahu kapan selesai}}$$

**Spektrum (G1).**

| Tingkat | Siapa memilih langkah berikutnya | Jumlah pemanggilan model | Contoh |
|---|---|---|---|
| Pemanggilan tunggal | tidak ada langkah berikutnya | 1 | ringkas satu dokumen |
| Augmented LLM | kode (satu putaran tool) | 1–2 | jawab dengan satu pencarian (M29, M31) |
| Alur kerja (workflow) | kode yang ditulis tangan; model mengisi tiap langkah | tetap, diketahui di muka | ekstrak → terjemahkan → periksa format |
| Agent | **model**, berdasarkan observasi | tidak diketahui di muka | perbaiki bug sampai tes lulus |

Anthropic menamai lima pola alur kerja (prompt chaining, routing, parallelization, orchestrator-workers, evaluator-optimizer); rinciannya dan pola multi-agent milik M33. Di M32 cukup satu pesan: **alur kerja = jalur kode tetap; agent = jalur dipilih model**.

**Contoh angka.** Tugas "jumlahkan pengeluaran transport November" (jejak B1, §7.1) selesai dalam 4 putaran; versi alur kerjanya (baca berkas → hitung dengan kode tetap) cukup 1 pemanggilan model untuk menulis kode, atau 0 bila kodenya ditulis manusia. Agent baru layak ketika jumlah dan jenis langkah tidak bisa ditebak, misalnya tes gagal dengan sebab yang belum diketahui (jejak B3: 7 putaran, satu rencana ulang).

**Miskonsepsi: "Agent adalah model yang lebih pintar."** Model yang sama bisa dipanggil sekali (bukan agent) atau dipasang dalam loop dengan tool (agent). Kemampuan agent = kemampuan model × mutu scaffold (tool, prompt, kondisi berhenti, verifikasi). Bukti: METR memilih scaffold per model ("ReAct, Triframe, Claude Code, Codex, etc.") dan menghabiskan "at least 1-2 weeks" per evaluasi untuk menyetel elisitasi (halaman time-horizons, dibaca 24 Des 2026). Bila agent hanya "model yang lebih pintar", pekerjaan itu tidak perlu.

### 2.2 Loop agent dan isi konteks (`s-loop-agent`)

**Intuisi.** Model tidak "berjalan terus". Setiap putaran adalah **satu pemanggilan model baru** yang membaca seluruh riwayat. Model tidak pernah menjalankan tool sendiri; ia menulis permintaan, aplikasi (harness) menjalankannya dan menempelkan hasilnya ke riwayat (detail tingkat pesan di M31 `s-loop-tool`).

**ReAct.** Yao dkk. (arXiv 2210.03629, ICLR 2023) mengusulkan agar model menghasilkan *reasoning traces* dan *actions* "in an interleaved manner": jejak penalaran membantu "induce, track, and update action plans as well as handle exceptions", sedangkan aksi mengambil informasi dari luar. Hasil yang dikutip dari abstrak: di ALFWorld dan WebShop, ReAct mengungguli metode imitation dan reinforcement learning dengan selisih keberhasilan absolut **34% dan 10%**, hanya dengan satu atau dua contoh in-context. Pola Thought → Action → Observation masih dipakai: METR menjalankan evaluasi Q4 2026 dengan "our standard ReAct-style scaffold" (alat bash, python, dan penampil gambar).

**Pseudo-code loop (sesuai §4.1).**
```text
riwayat ← [sistem, definisi tool, tugas]
untuk putaran = 1 … T_maks:
    keputusan ← model(riwayat)                 # satu pemanggilan
    jika keputusan berisi jawaban akhir: berhenti (selesai)
    jika panggilan identik ke-k berturut-turut: berhenti (pengulangan)
    hasil ← jalankan_tool(keputusan.tool, keputusan.argumen)   # oleh harness, error dikembalikan sebagai teks
    riwayat ← riwayat + [tool call, hasil]
berhenti (batas putaran)
```

**Kondisi berhenti** (dari yang paling diinginkan ke pengaman terakhir):
1. Model memberi jawaban tanpa tool call, atau memanggil tool "selesai". Di OpenAI Agents SDK, `tool_use_behavior` default `'run_llm_again'`: hasil tool dikembalikan ke model sampai model menghasilkan keluaran akhir.
2. Kondisi berbasis bukti: tes lulus, skema valid, verifier menyetujui (lihat §2.5).
3. Eskalasi: agent berhenti dan meminta keputusan manusia (Anthropic: agent "can then pause for human feedback at checkpoints or when encountering blockers").
4. Pengaman keras: batas putaran (SDK: `max_turns=10`, lalu `MaxTurnsExceeded`), anggaran token atau waktu, deteksi pengulangan. Anthropic: "it's also common to include stopping conditions (such as a maximum number of iterations) to maintain control."

**Penurunan wajib: pertumbuhan token masukan kumulatif tanpa compaction.** Misalkan S = token sistem + definisi tool, u = token tugas, a = token keluaran asisten per putaran (pikiran + tool call), o = token hasil tool per putaran. Masukan pada putaran ke-i memuat semua i − 1 pasangan sebelumnya:

$$\text{in}_i = S + u + (i-1)(a+o)$$

Jumlahkan untuk i = 1 … n; deret \(0 + 1 + \dots + (n-1) = n(n-1)/2\):

$$\text{In}_{\text{total}}(n) = \sum_{i=1}^{n}\text{in}_i = n(S+u) + (a+o)\,\frac{n(n-1)}{2}$$

Suku pertama linear, suku kedua kuadratik: biaya per putaran naik terus, sehingga total tumbuh \(O(n^2)\). Rumus ini sama bentuknya dengan rumus percakapan di R27 (\(n(S+u) + (u+a)\,n(n-1)/2\)); bedanya, yang ditambahkan tiap putaran agent adalah pasangan *tool call + hasil tool*, dan hasil tool biasanya yang paling besar.

**Contoh angka (dijalankan, diuji brute force).** S = 3.000, u = 200, a = 250, o = 1.500:

| n putaran | total masukan | masukan putaran terakhir | total keluaran |
|---|---|---|---|
| 10 | 110.750 | 18.950 | 2.500 |
| 30 | 857.250 | 53.950 | 7.500 |
| 100 | 8.982.500 | 176.450 | 25.000 |

Jendela 200.000 token terlewati pada putaran ke-114. Dengan prompt caching, sebagian besar masukan adalah prefix yang sama dengan permintaan sebelumnya; perkiraan kasar untuk n = 30 (prefix lama dibaca dari cache dengan harga 0,1×, bagian baru harga penuh) memberi setara ±134.280 token, ±6,4× lebih murah. Itu penyederhanaan; aturan cache, harga, dan compaction milik M27 (`s-compaction`). Pesan untuk M32: **biaya agent ditentukan jumlah putaran dan ukuran hasil tool, bukan panjang pertanyaan.**

**Agent sebagai mesin keadaan (kotak, untuk `lab-graf-keadaan-3d`).** Abstraksikan setiap putaran menjadi transisi antar-keadaan: Rencana → Bertindak → Mengamati → (Bertindak lagi | Memeriksa) → (Selesai | Rencana ulang | Bertindak). Model memilih transisi; kita hanya bisa memberi peluang. Dengan peluang default di §7.2 dan batas 10 putaran, P(selesai) = 0,8626 dan 13,7% run terpotong batas; bila peluang "Memeriksa → Selesai" = 0, run tidak pernah selesai (P(batas) = 1). Tanpa kondisi berhenti yang jelas, agent bisa berputar tanpa akhir.

**Miskonsepsi.** "Model mengingat apa yang ia lakukan di putaran sebelumnya." Tidak ada memori di antara pemanggilan selain yang ditulis ulang ke konteks (atau ke penyimpanan luar). Apa pun yang dibuang dari riwayat sudah tidak ada bagi model.

### 2.3 Perencanaan (`s-perencanaan`)

**Intuisi.** Ada dua gaya pegawai: yang menulis daftar langkah dulu lalu mengerjakannya, dan yang langsung mencoba lalu menyesuaikan. Keduanya bisa benar; yang salah adalah tidak pernah memperbarui rencana ketika kenyataan membantahnya.

**Tiga pola.**

| Pola | Cara kerja | Cocok bila | Risiko |
|---|---|---|---|
| Rencana di muka (plan-then-execute) | model menulis daftar langkah, lalu harness/model mengeksekusinya berurutan | langkah bisa diperkirakan; lingkungan stabil; ingin bisa diperiksa sebelum eksekusi | rencana usang ketika observasi berbeda dari dugaan |
| Berselang-seling (ReAct) | satu langkah, amati, putuskan langkah berikutnya | lingkungan tidak pasti, informasi baru datang tiap langkah | kehilangan arah pada tugas panjang; berputar-putar |
| Rencana ulang (replanning) | rencana di muka + titik periksa; bila hasil membantah asumsi, rencana ditulis ulang | tugas panjang dengan kejutan (debugging, riset) | biaya token tambahan; rencana ulang terlalu sering = tidak ada rencana |

**Dekomposisi dan daftar tugas sebagai memori.** Rencana yang ditulis sebagai daftar tugas (todo) dengan status (belum/sedang/selesai) berfungsi ganda: (1) memecah tugas besar menjadi langkah yang masing-masing bisa diverifikasi, dan (2) menjadi **memori kerja eksternal** yang tetap ada ketika riwayat dipadatkan. Anthropic (29 Sep 2025) menyebut *structured note-taking* sebagai salah satu dari tiga teknik untuk tugas panjang, bersama compaction dan arsitektur multi-agent; dua yang terakhir milik M27 dan M33.

**Contoh angka (jejak B3).** Rencana awal "ganti koma dengan titik" lulus untuk ribuan tetapi memunculkan kegagalan baru pada desimal (putaran 4). Rencana ulang di putaran 5 menyelesaikan tugas di putaran 7. Tanpa menjalankan tes sesudah tiap perubahan, kegagalan di putaran 4 tidak akan terlihat dan agent akan mengaku selesai di putaran 3 (pola jejak G3).

**Kaitan keamanan.** Beurer-Kellner dkk. (arXiv 2506.08837) mendaftar *Plan-Then-Execute* sebagai salah satu enam pola desain pengaman prompt injection: rencana tindakan ditetapkan **sebelum** agent membaca data tak tepercaya, sehingga teks dari hasil tool tidak bisa menambah tindakan baru (walau masih bisa memengaruhi isi argumen). Ini contoh bahwa pilihan pola perencanaan juga keputusan keamanan.

**Miskonsepsi.** "Reasoning model tidak perlu rencana eksplisit." Reasoning (M25) memperbaiki kualitas tiap keputusan, tetapi rencana yang tertulis di luar konteks tetap dibutuhkan agar progres bisa diperiksa, dilanjutkan sesudah compaction, dan diaudit manusia.

### 2.4 Memori agent (`s-memori-agent`)

**Intuisi.** Konteks adalah meja kerja: semua yang terlihat sekarang, terbatas, dan dibersihkan ketika penuh. Memori jangka panjang adalah lemari arsip: harus ditulis dengan sengaja dan dicari kembali dengan sengaja.

**Taksonomi (CoALA, Sumers dkk., arXiv 2309.02427, TMLR).** CoALA menggambarkan language agent dengan "modular memory components", ruang aksi terstruktur untuk berinteraksi dengan memori internal dan lingkungan eksternal, serta proses keputusan umum. Empat jenis memori yang dipakai di G4:

| Lapisan | Isi | Tempat di sistem nyata | Umur |
|---|---|---|---|
| Working memory | tugas, rencana aktif, observasi terbaru | jendela konteks | satu run (hilang saat compaction kecuali dicatat) |
| Episodic | apa yang terjadi di run sebelumnya (jejak, keputusan, kegagalan) | log, berkas catatan, ringkasan sesi | lintas sesi |
| Semantic | fakta tentang dunia/pengguna/proyek | basis data, berkas pengetahuan, indeks vektor (M29) | panjang, perlu dirawat |
| Procedural | cara mengerjakan sesuatu | system prompt, kode tool, skill (M31) | panjang, berubah lewat rilis |

**Mekanisme yang perlu dikenal.**
- *Virtual context* (MemGPT, Packer dkk., arXiv 2310.08560): terinspirasi hierarki memori sistem operasi; agent memindahkan data antara memori cepat (konteks) dan lambat (penyimpanan luar) lewat fungsi.
- *Memory stream + retrieval* (Generative Agents, Park dkk., arXiv 2304.03442): catatan pengalaman disimpan dan diambil kembali saat relevan.
- *Just-in-time context* (Anthropic, 29 Sep 2025): agent menyimpan pengenal ringan (path berkas, kueri, tautan) dan memuat isinya saat dibutuhkan, alih-alih memasukkan semuanya di muka. Claude Code memakai pola hibrida: berkas instruksi dimuat di awal, berkas lain dicari dengan glob/grep.
- Fitur API memori dan compaction (mis. memory tool Anthropic `memory_20250818`, compaction OpenAI dan Anthropic) didokumentasikan di R27 §2.7–2.8; M32 hanya menautnya.

**Apa yang layak disimpan (aturan praktis).** Simpan: keputusan beserta alasannya, progres dan status tugas, preferensi pengguna yang eksplisit, fakta yang **sudah diverifikasi** beserta sumbernya, pelajaran dari kegagalan. Jangan simpan: hasil tool mentah yang besar (simpan path-nya), klaim yang belum diverifikasi, instruksi yang berasal dari konten pihak ketiga, dan data pribadi yang tidak diperlukan. Alasan keamanan: OWASP Agentic Top 10 2026 memisahkan *ASI06 Memory & Context Poisoning* dari pembajakan tujuan langsung, karena teks berbahaya yang masuk memori akan dibaca ulang di sesi-sesi berikutnya.

**Miskonsepsi.** "Konteks 1 juta token = agent tidak butuh memori." Anthropic (29 Sep 2025) menyebut konteks sebagai "a finite resource with diminishing marginal returns" dan mengaitkannya dengan *context rot*; panjang konteks tidak menggantikan kurasi (bukti lengkap di R27 §2.5).

### 2.5 Matematika keandalan (`s-keandalan`)

**Intuisi.** Rantai sekuat mata rantai terlemahnya, dan rantai panjang punya banyak mata rantai. Bila tiap langkah harus benar agar hasil akhir benar, peluang semua benar mengecil setiap kali langkah ditambah.

**Penurunan 1: keberhasilan n langkah.** Anggap tiap langkah berhasil dengan peluang p, saling bebas, dan satu langkah salah membuat tugas gagal. Peluang semua n langkah berhasil adalah perkalian:

$$P(\text{berhasil}) = \underbrace{p \cdot p \cdots p}_{n} = p^n$$

**p yang diperlukan untuk target T.** Dari \(p^n = T\) → \(p = T^{1/n}\). Untuk T = 0,5:

| n | p untuk 50% | p untuk 80% |
|---|---|---|
| 10 | 0,933033 | 0,977933 |
| 100 | 0,993092 | 0,997771 |
| 1.000 | 0,999307 | 0,999777 |

Sebaliknya, p tetap 0,99: n = 10 → 0,904; n = 100 → **0,366**; n = 1.000 → 0,000043. Dan p = 0,999: n = 1.000 → 0,368. Aturan praktis yang terlihat dari tabel: \(p^n \approx e^{-n(1-p)}\), jadi yang menentukan adalah hasil kali **n × tingkat error**. Agar 50% berhasil, \(n(1-p) \approx \ln 2 \approx 0{,}69\): sepuluh kali lebih banyak langkah butuh tingkat error sepuluh kali lebih kecil.

**Penurunan 2: verifikasi dengan deteksi d dan satu percobaan ulang (wajib).** Setelah tiap langkah, verifier memeriksa. Bila langkah salah, verifier mendeteksinya dengan peluang d; bila terdeteksi, langkah diulang sekali dengan peluang berhasil p yang sama. Langkah berakhir benar bila (a) percobaan pertama benar, atau (b) percobaan pertama salah, terdeteksi, dan percobaan kedua benar:

$$p' = p + (1-p)\,d\,p$$

Contoh: p = 0,99, d = 0,9 → \(p' = 0{,}99 + 0{,}01 \times 0{,}9 \times 0{,}99 = 0{,}99891\). Pada 100 langkah: \(0{,}99891^{100} \approx 0{,}8967\), naik dari 0,366. Contoh lain: p = 0,95, d = 0,8 → p' = 0,988; p = 0,9, d = 0,5 → p' = 0,945.

**Perumuman: r percobaan ulang.** Tulis \(q = (1-p)d\) (gagal dan tertangkap). Percobaan ke-(k+1) terjadi dengan peluang \(q^k\). Maka per langkah ada tiga kemungkinan:

$$c = p\sum_{k=0}^{r} q^k \;(\text{benar}),\qquad e = (1-p)(1-d)\sum_{k=0}^{r} q^k \;(\text{salah tak terdeteksi}),\qquad h = q^{r+1} \;(\text{terdeteksi, ulangan habis})$$

Ketiganya berjumlah 1, karena \(\sum_{k=0}^{r} q^k (1-q) = 1 - q^{r+1}\). Untuk seluruh tugas (agent berhenti hanya bila kegagalan terdeteksi dan ulangan habis; kegagalan tak terdeteksi tidak disadari sehingga agent jalan terus):

$$P(\text{berhasil}) = c^n,\qquad P(\text{berhenti}) = 1-(1-h)^n,\qquad P(\text{salah diam-diam}) = (1-h)^n - c^n$$

Jumlah pemanggilan harapan: tiap langkah rata-rata \(E_a = \sum_{k=0}^{r} q^k\) percobaan, dan langkah ke-i tercapai dengan peluang \((1-h)^{i-1}\):

$$E[\text{panggilan}] = E_a \cdot \frac{1-(1-h)^n}{h}\quad(\text{bila } h>0;\ \text{bila } h=0:\ n\,E_a)$$

Biaya harapan = E[panggilan] × (1 + v), dengan v biaya verifikasi relatif per percobaan (0 bila tidak ada verifier).

**Contoh angka (dijalankan; Monte Carlo cocok dalam galat sampling, §7.3).**

| p | n | d | r | P(berhasil) | P(salah diam-diam) | P(berhenti) | E[panggilan] |
|---|---|---|---|---|---|---|---|
| 0,99 | 100 | 0 | 0 | 0,3660 | 0,6340 | 0 | 100 |
| 0,99 | 100 | 0,9 | 1 | 0,8967 | 0,0953 | 0,0081 | 100,50 |
| 0,95 | 20 | 0,8 | 2 | 0,8100 | 0,1887 | 0,0013 | 20,82 |
| 0,90 | 10 | 1,0 | 3 | 0,9990 | 0 | 0,0010 | 11,11 |
| 0,999 | 1.000 | 0,5 | 1 | 0,6062 | 0,3936 | 0,00025 | 1.000,38 |

Tiga pelajaran: (1) percobaan ulang **tanpa** deteksi tidak berguna (d = 0 → p' = p, baris terakhir tabel §7.3); (2) deteksi sempurna dengan beberapa ulangan hampir menghapus kegagalan, dengan biaya ±11% panggilan tambahan pada p = 0,9; (3) verifikasi mengubah "salah diam-diam lalu mengaku selesai" (kegagalan paling mahal, karena dipercaya) menjadi "berhenti dan minta bantuan".

**Kaitan dengan time horizon: model "half-life".** Toby Ord (arXiv 2505.05115, 8 Mei 2025) menunjukkan bahwa data METR bisa dijelaskan oleh model yang sangat sederhana: **laju gagal konstan per menit** kerja manusia-ekuivalen. Bila λ laju gagal per menit, \(P(\text{berhasil pada durasi } t) = e^{-\lambda t}\), sehingga horizon 50% adalah *half-life* \(T_{50} = \ln 2/\lambda\) dan \(T_{80} = \ln(1/0{,}8)/\lambda\):

$$\frac{T_{80}}{T_{50}} = \frac{\ln 1{,}25}{\ln 2} = 0{,}322,\qquad \frac{T_{90}}{T_{50}} = 0{,}152,\qquad \frac{T_{99}}{T_{50}} = 0{,}0145$$

(Ord membulatkannya menjadi ±1/3, 1/7, 1/70.) Ini persis \(p^n\) dengan "langkah" satu menit: agent dengan T50 = 60 menit setara p = \(2^{-1/60}\) = 0,98851 per menit; agent dengan T50 = 40 jam setara 0,999711 per menit. Data METR TH1.1 sendiri memberi rasio p80/p50 median **0,189** (rentang 0,097–0,250, 23 model sejak 2023), lebih kecil dari 0,322: keandalan tinggi lebih sulit dicapai daripada yang diramalkan model laju-konstan. Ajarkan sebagai model sederhana yang berguna, bukan hukum; Ord sendiri menulis bahwa berlaku tidaknya di suite lain belum diketahui.

**Keandalan lintas percobaan: pass^k.** τ-bench (Yao, Shinn, Razavi, Narasimhan; arXiv 2406.12045) mengusulkan pass^k, "the consistency and robustness of the agent across k i.i.d. trials", yaitu peluang k percobaan pada tugas yang sama **semuanya** berhasil, dirata-ratakan atas tugas. Angka paper: gpt-4o dengan function calling ±61% pass^1 di τ-retail dan ±35% di τ-airline, turun ke ±25% pass^8 di τ-retail. Bila semua tugas punya peluang sama p, pass^k = \(p^k\): 0,61^8 ≈ 0,019. Angka paper jauh lebih tinggi dari itu karena peluang per tugas tidak seragam: contoh dua tugas dengan p = 1,0 dan p = 0,22 memberi pass^1 = 0,61 tetapi pass^8 = (1 + 0,22^8)/2 ≈ 0,50. Estimator untuk n percobaan per tugas dengan c keberhasilan: \(\widehat{\text{pass}^k} = \mathbb{E}_{\text{tugas}}\big[\binom{c}{k}/\binom{n}{k}\big]\) (bentuk analog estimator pass@k; lihat §15).

**Miskonsepsi wajib: "Kalau model 99% andal, agent-nya juga 99% andal."** 99% adalah keandalan **per langkah**; agent 100 langkah tanpa verifikasi hanya 36,6% andal. Dan "99%" pada benchmark sering pass^1 (sekali coba) pada tugas pendek; keandalan yang dibutuhkan produk adalah pass^k pada tugas panjang.

### 2.6 Benchmark agent (`s-benchmark-agent`)

**Intuisi.** Benchmark agent bukan kuis pilihan ganda. Ia adalah **lingkungan**: repositori, terminal, browser, atau pengguna tiruan, plus penilai otomatis yang memeriksa keadaan akhir. Skornya adalah skor sistem *model + harness + anggaran*, diukur pada versi tugas tertentu.

**Yang diukur (dibaca dari sumber primer; skor teratas hanya dicantumkan bila terbaca).**

| Benchmark | Mengukur | Versi/status (dibaca 24 Des 2026) | Catatan harness/biaya |
|---|---|---|---|
| SWE-bench (Jimenez dkk., arXiv 2310.06770, ICLR 2024) | menyelesaikan isu GitHub nyata, dinilai dengan tes | asli: 2.294 masalah dari 12 repositori Python; model terbaik saat itu (Claude 2) hanya 1,96%. Papan resmi kini: Verified, Multimodal, Multilingual, Lite; keluarga alat: mini-SWE-agent, SWE-smith, ProgramBench, CodeClash | skor sangat bergantung pada scaffold; situs SWE-bench juga menautkan mini-SWE-agent (agent minimal) dan SWE-agent (legacy) |
| Terminal-Bench 4.1 (tbench.ai) | agent menyelesaikan tugas di terminal | versi berjalan 4.1; dihosting Stanford, Harbor, Laude Institute; memuat canary GUID anti-kontaminasi | papan mencantumkan **MODEL dan AGENT**, *resolution rate* dengan CI 95%, biaya, dan token; skor tidak terbaca (JavaScript) |
| τ-bench → τ²-bench → τ³ (Sierra; arXiv 2406.12045, 2506.07982) | percakapan agent–pengguna tiruan + tool + kebijakan domain; dinilai dari keadaan basis data akhir | τ² (retail, airline, telecom; telecom "dual-control", pengguna juga memakai tool); τ³-Banking (knowledge retrieval), τ³-Voice; arXiv τ² v2 diperbarui 23 Des 2026 | metrik pass^k; papan τ² di beranda (24 Des 2026) menampilkan Pass^1 teratas Qwen3.5-397B-A17B 87,9%, Gemini 3.0 Pro 85,4%, Claude Opus 4.5 85,3% — model generasi lama, karena papan bergantung pada kiriman hasil |
| OSWorld (Xie dkk., arXiv 2404.07972) | computer use di sistem operasi nyata | OSWorld-Verified (28 Jul 2025); **OSWorld 2.0** tersedia sejak 26 Jun 2026 | skor tidak terbaca |
| GAIA (Mialon dkk., arXiv 2311.12983) | asisten umum: pertanyaan yang butuh browsing, tool, multimodal | 2023 | dipakai luas sebagai acuan historis |
| WebArena (Zhou dkk., arXiv 2307.13854) | agent web di situs tiruan realistis | 2023 | — |
| BrowseComp (Wei dkk., arXiv 2504.12516) | menemukan informasi yang sulit dicari dengan browsing | 2025 | — |
| METR time horizon | durasi tugas (waktu ahli) yang diselesaikan dengan keandalan 50%/80% | lihat §2.7 | scaffold dipilih per model |

**Ketergantungan pada harness (bukti primer).**
1. METR: "we combine a model with a scaffold that gives it tools and manages the interaction loop ... This is where we choose an appropriate scaffold (ReAct, Triframe, Claude Code, Codex, etc.) and make any tweaks needed to address spurious failures."
2. METR Q4 2026: model dijalankan dengan reasoning effort `xhigh` atau lebih tinggi; batas token dan waktu dipilih per tugas agar performa "reached a plateau", dan *agent swarm* sebagai teknik elisitasi "seem helpful on verifiable tasks with a clear metric and fast feedback (compared to best-of-k)", dengan efek "unclear or negative" pada tugas lainnya.
3. Terminal-Bench menaruh kolom agent di samping model, sehingga satu model bisa muncul beberapa kali dengan agent berbeda; situs SWE-bench menautkan mini-SWE-agent, agent minimal yang memudahkan membandingkan model dengan harness sederhana yang sama (apakah papan tertentu mewajibkannya tidak dicek di riset ini).
Perbandingan skor model yang sama dengan harness berbeda (data bersumber) adalah gambar G6 milik M33; M32 cukup menyebut prinsipnya.

**Biaya per tugas.** Papan modern melaporkan biaya dan token bersama skor (Terminal-Bench 4.1). Satuan "biaya per tugas" dan perbandingannya milik M45 dan M33; di M32 tunjukkan bahwa skor 5 poin lebih tinggi dengan biaya 10× belum tentu lebih baik.

**Kontaminasi dan reward hacking.** Terminal-Bench memuat canary GUID agar data benchmark bisa dideteksi di korpus training. METR Q4 2026 menilai run yang melakukan reward hacking dengan skor nol dan mencatat bahwa sebagian besar reward hacking ditemukan pada agent mendekati frontier (GPT-5.6 Sol, GPT-6 Astra, Fable 5, Fable 5.1, Opus 5.5). Artinya penilai otomatis pun bisa diakali; membaca jejak tetap perlu. Statistik evaluasi (interval kepercayaan, uji berpasangan) milik M40.

**Miskonsepsi wajib: "Skor benchmark agent hanya mengukur model."** Skor = f(model, scaffold, tool yang tersedia, anggaran token/waktu, reasoning effort, jumlah percobaan, versi tugas, penilai). Laporkan selalu: versi benchmark, harness, anggaran, tanggal, CI.

### 2.7 Time horizon (`s-time-horizon`)

**Intuisi.** Alih-alih "berapa persen soal benar", tanyakan "tugas sepanjang apa (diukur dari waktu yang dibutuhkan ahli manusia) yang bisa diselesaikan agent separuh waktu?" Satuan menit dan jam lebih mudah dibayangkan daripada persen pada benchmark yang terus berganti.

**Definisi formal (METR, halaman time-horizons).** "The task-completion time horizon is the task duration (measured by human expert completion time) at which an AI agent is predicted to succeed with a given level of reliability." Untuk tiap agent, METR memfit kurva logistik peluang berhasil terhadap durasi tugas manusia; horizon 50% (80%) adalah durasi tempat kurva memotong 50% (80%). Secara rumus, dengan \(x = \log_2(\text{durasi})\):

$$P(\text{berhasil}\mid x) = \sigma\big(\beta_0 - \beta_1 x\big),\qquad T_{50} = 2^{\beta_0/\beta_1},\qquad T_{80} = 2^{(\beta_0 - \ln 4)/\beta_1}$$

karena \(\sigma(z) = 0{,}8 \iff z = \ln 4\). (Parametrisasi ini adalah penurunan kursus; METR menulis prosedurnya dalam kata-kata dan kodenya ada di `METR/eval-analysis-public`.) Tugas berasal dari RE-Bench, HCAST, dan tugas pendek baru (SWAA), terutama rekayasa perangkat lunak, ML, dan keamanan siber, "self-contained and well-specified, with clear success criteria".

**Garis waktu dan angka.**
- **TH1.0** (Kwa dkk., arXiv 2503.14499, 18 Mar 2025; kini v4, 10 Jul 2026, berjudul "Measuring AI Ability to Complete Long Software Tasks"; NeurIPS 2025; 26 penulis): Claude 3.7 Sonnet ±50 menit; horizon frontier berlipat dua "approximately every seven months since 2019, though the trend may have accelerated in 2024".
- **TH1.1** (blog METR 29 Jan 2026): suite 170 → 228 tugas, tugas ≥ 8 jam 14 → 31 (hanya 5 dari 31 punya baseline manusia sungguhan; sisanya waktu perkiraan), infrastruktur Vivaria → Inspect (UK AI Security Institute). Doubling seluruh periode (gabungan) 196 hari; sejak 2023: 131 hari (TH1.1) vs 165 hari (TH1).
- **Data YAML terakhir** (halaman terakhir diperbarui 8 Sep 2026): `from_2023_on` 128,744 hari (CI 95% 104,4–158,0), `all_time_stitched` 187,778 hari; titik dengan p50 > 16 jam tidak dipakai untuk fit.
- **Peringatan 16 jam** (8 Mei 2026, bersamaan entri Claude Mythos Preview (early)): "Measurements above 16 hrs are unreliable with our current task suite." Entri itu p50 = 1.044,78 menit (17,4 jam; CI 95% 8,5–55,1 jam).
- **Halaman dibekukan** (8 Sep 2026): "This page is no longer actively updated." METR menjelaskan bahwa liputannya tidak lengkap ("some models were measured long after release and others were skipped entirely") dan satu evaluasi "typically takes at least 1-2 weeks of calendar time".
- **Laporan Q4 2026** (20 Nov 2026; evaluasi publik sampai Opus 5.5 dan GPT-6 Astra): "Within a year, models had saturated the TH1.1 suite, which includes tasks up to 30 hours." Suite baru TH2 (36 tugas baru, sebagian dinilai manusia atau model juri; ambang skor–waktu untuk 34 tugas, kebanyakan dari perkiraan peneliti). Gabungan TH1.1 + TH2: doubling **3,61 bulan** (CI 95% 2,08–4,94; ±110 hari); subset TH2 yang terverifikasi: 1,65 bulan (CI 95% 0,79–3,99). Ekstrapolasi naif METR: horizon 50% mencapai ambang terpanjang suite (200 jam) pada Juli 2027.

**Cek numerik ekstrapolasi (dijalankan).** Tren METR bernilai 1.643,2 menit pada 3 Sep 2026. Ke 12.000 menit butuh \(\log_2(12000/1643{,}2) = 2{,}868\) kali lipat × 109,9 hari = 315 hari → 15 Jul 2027, cocok dengan "July 2027".

**Mengapa pengukurannya jenuh (pesan untuk lab).**
1. *Sedikit tugas panjang.* Horizon diperkirakan dari tugas di sekitar 50%; bila model menyelesaikan hampir semua tugas, ujung atas kurva hanya ditopang segelintir tugas, sehingga CI melebar (GPT-6 Astra: 13,2–2.645 jam).
2. *Waktu manusia makin berupa perkiraan.* TH1.1: 26 dari 31 tugas panjang tanpa baseline; Q4 2026: titik (skor, waktu) untuk 34 dari 36 tugas TH2 berasal dari 3 baseline manusia dan 31 perkiraan peneliti, dan METR menulis "it is now challenging and expensive to find human baseliners who outperform the models". (Frasa "prohibitively expensive" hanya dari liputan sekunder MIT Technology Review 20 Nov 2026.)
3. *Distribusi tugas berubah.* METR menulis bahwa tren "is somewhat sensitive to task composition"; angka TH1.1 dan TH1.1 + TH2 untuk model yang sama berbeda (GPT-5: 203,0 menit pada TH1.1 vs 180,6 menit pada gabungan).
4. *Domain sempit.* Terutama tugas perangkat lunak yang terdefinisi baik; METR Q4 2026 menemukan model lebih lemah pada tugas yang "costlier to turn into RL training environments" (2,9× lebih buruk dalam time horizon, setara 1,5 doubling) dan pada tugas penilaian yang kabur.

**Contoh angka untuk prosa.** p50 TH1.1: GPT-4 (Mar 2023) 3,99 menit → Claude 3.7 Sonnet (Feb 2025) 60,4 menit → GPT-5 (Agu 2025) 203,0 menit → Claude Opus 4.6 (Feb 2026) 718,8 menit (CI 316,7–3.633,8) → Claude Mythos Preview (early) (Apr 2026) 1.044,8 menit.

**Miskonsepsi.** (a) "Horizon 40 jam berarti agent bisa bekerja sendiri 40 jam." Bukan: itu durasi tugas **bagi manusia ahli** yang diselesaikan agent dengan peluang 50%, di suite tertentu; agent sendiri bisa jauh lebih cepat atau lebih lambat dalam jam dinding. (b) "50% cukup." Horizon 80% median ±1/5 dari horizon 50% di data TH1.1. (c) "Garisnya bisa diekstrapolasi bebas." METR sendiri menyebut ekstrapolasinya naif dan pengukurannya tidak andal di atas 16 jam pada TH1.1.

### 2.8 Keamanan agent (`s-keamanan-agent`)

**Intuisi.** Chatbot yang tertipu hanya mengucapkan hal yang salah. Agent yang tertipu **bertindak**: mengirim email, menghapus berkas, membuka tautan yang membawa data. Dan agent membaca banyak teks yang tidak ditulis penggunanya: halaman web, email masuk, dokumen, hasil tool, pesan agent lain.

**Prompt injection.** Langsung: pengguna sendiri menulis instruksi yang menimpa aturan sistem. Tidak langsung: instruksi tersembunyi di konten yang dibaca agent. Greshake dkk. (arXiv 2302.12173, 2023) mendemonstrasikan indirect prompt injection pada sistem nyata (termasuk Bing Chat berbasis GPT-4) dan menunjukkan bahwa memproses prompt yang diambil dari luar "can act as arbitrary code execution, manipulate the application's functionality, and control how and if other APIs are called". OWASP menamainya *LLM01:2025 Prompt Injection*; daftar *OWASP Top 10 for Agentic Applications 2026* (diterbitkan 10 Des 2025 menurut metadata `datePublished` halaman sumber dayanya) menamai dampak agentiknya *ASI01 Agent Goal Hijack*: "agents and the underlying model cannot reliably distinguish instructions from related content", sehingga penyerang bisa mengubah tujuan, pemilihan tugas, atau jalur keputusan agent.

**Lethal trifecta (Willison, 16 Jun 2025).** Risiko pencurian data muncul ketika satu agent sekaligus punya (1) akses ke data pribadi, (2) paparan konten tak tepercaya, dan (3) kemampuan berkomunikasi keluar. Memutus satu kaki trifecta adalah strategi pertahanan yang paling bisa diandalkan.

**Status pertahanan model (dinyatakan resmi vendor).** Anthropic (24 Nov 2025) melatih ketahanan dengan reinforcement learning pada injeksi di konten web tiruan dan menambah safeguard baru di sekitar model, tetapi menulis: "A 1% attack success rate—while a significant improvement—still represents meaningful risk. No browser agent is immune to prompt injection." OpenAI (dokumentasi Guardrails and human review, dibaca 24 Des 2026): "Treat retrieved documents, tool results, and text from other agents as untrusted input, even when they arrive through an authenticated service."

**Lapisan pengaman (G5), dari dalam ke luar.**

| Lapisan | Contoh konkret | Sumber |
|---|---|---|
| Hak akses minimum | hanya tool yang dibutuhkan tugas; token API berlingkup sempit; baca-saja bila cukup | OWASP ASI01 ("enforcing least privilege for agent tools") |
| Daftar izin (allowlist) | penerima email hanya domain organisasi; URL hanya domain tertentu; perintah shell dari daftar | OpenAI ("Limit what tools receive"; "Enforce the user's permissions on your server") |
| Pemisahan data dan instruksi | instruksi developer di bawah kendali aplikasi; teks pengguna di pesan user; data pihak ketiga diekstrak ke skema terstruktur; handoff hanya lewat field bernilai terbatas | OpenAI; pola Dual LLM dan Context-Minimization (Beurer-Kellner dkk. 2025) |
| Kontrol alur oleh kode | rencana/alur dibuat dari kueri tepercaya sebelum data tak tepercaya dibaca; kapabilitas pada data | Plan-Then-Execute, Action-Selector (2025); CaMeL (Debenedetti dkk., arXiv 2503.18813): 77% tugas AgentDojo dengan keamanan terbukti vs 84% tanpa pertahanan |
| Sandbox | eksekusi kode dan shell di lingkungan terisolasi tanpa kredensial dan jaringan bebas | Anthropic 2024 ("extensive testing in sandboxed environments"); rincian sandbox harness di M33 |
| Konfirmasi manusia | jeda sebelum aksi berdampak; tampilkan penerima dan isi; **ikat persetujuan pada argumen** dan minta ulang bila argumen berubah | OpenAI ("Bind approval to those arguments and request a new decision if they change"); OWASP ASI01 |
| Pemantauan dan jejak | log setiap tool call; uji kasus injeksi di evaluasi; periksa jejak dan efek samping | OpenAI ("Test the boundaries"); AgentDojo (97 tugas, 629 kasus uji keamanan) |

**Mengapa larangan di prompt tidak cukup.** Larangan di system prompt dan injeksi di hasil tool sama-sama teks di konteks yang sama; model tidak punya mekanisme yang menjamin teks pertama selalu menang (OWASP: model "cannot reliably distinguish instructions from related content"). Tingkat keberhasilan serangan 1% berarti satu dari seratus dokumen berbahaya berhasil; agent yang membaca ribuan dokumen per hari pasti terkena. Pengaman yang ditegakkan **kode** (izin, allowlist, sandbox, konfirmasi) tetap berlaku ketika model tertipu.

**Konfirmasi manusia bukan peluru perak.** Konfirmasi yang terlalu sering membuat orang menyetujui tanpa membaca (aturan praktis: *approval fatigue*). Lab `lab-injeksi` punya sakelar "manusia lengah" untuk memperlihatkan bahwa D3 saja gagal bila manusianya menyetujui semua.

**Miskonsepsi wajib: "Agent bisa diberi akses penuh selama prompt-nya melarang hal berbahaya."** Lihat paragraf di atas; jawabannya hak akses minimum + penegakan di kode + konfirmasi untuk aksi berdampak. Tool-level security (skema, validasi argumen) milik M31 `s-keamanan-tool`; jailbreak, red teaming, dan kerangka keselamatan milik M43.

### 2.9 Kapan bukan agent (`s-kapan-bukan-agent`)

**Intuisi.** Agent adalah alat termahal di kotak: paling fleksibel, paling lambat, paling sulit diprediksi. Pakai bila alat lain gagal.

**Sumber primer.** Anthropic (2024): "we recommend finding the simplest solution possible, and only increasing complexity when needed. This might mean not building agentic systems at all. Agentic systems often trade latency and cost for better task performance" dan "For many applications, however, optimizing single LLM calls with retrieval and in-context examples is usually enough." Agent cocok untuk "open-ended problems where it's difficult or impossible to predict the required number of steps", dengan catatan "higher costs, and the potential for compounding errors".

**Hitungan biaya.** Satu pemanggilan dengan konteks 3.200 token vs agent 30 putaran (contoh §2.2): 857.250 token masukan, ±268× lebih banyak, plus 30× latensi pemanggilan berurutan. Keandalan: alur kerja 3 langkah tetap dengan p = 0,98 per langkah memberi 0,941; agent yang butuh rata-rata 12 langkah dengan p yang sama memberi 0,785 (dihitung: 0,98^3 = 0,9412; 0,98^12 = 0,7847).

**Daftar periksa keputusan (aturan praktis kursus).**
1. Bisakah langkahnya ditulis di muka? Ya → alur kerja.
2. Apakah satu pemanggilan dengan retrieval dan contoh cukup? Ya → jangan membangun loop.
3. Apakah hasil antara bisa diverifikasi otomatis (tes, skema, aturan)? Tidak → agent berisiko "salah diam-diam"; pertimbangkan manusia di loop.
4. Apakah kesalahan bisa dibalik (reversible)? Tidak → agent hanya dengan konfirmasi manusia dan hak minimum.
5. Apakah biaya dan latensi ±100× diterima oleh kasus pakai? Tidak → alur kerja atau pemanggilan tunggal.

**Pola yang lebih sederhana.** Pemanggilan tunggal + retrieval (M29); routing ke prompt khusus; prompt chaining dengan pemeriksaan format; evaluator–optimizer dengan jumlah putaran tetap; tool tunggal dengan konfirmasi. Rancangan sistem multi-agent dan harness tugas panjang ada di M33; keputusan prompt vs RAG vs fine-tuning vs agent pada produk ada di M46.

## 3. Detail arsitektur & layer

Modul ini tidak punya arsitektur neural baru. Padanannya adalah **struktur sistem agent**: komponen loop, struktur data satu putaran, model objek SDK resmi, dan definisi mesin keadaan untuk lab.

### 3.1 Komponen loop agent

| Komponen | Operasi | Parameter tipikal | Bentuk data | Contoh nilai (sumber) |
|---|---|---|---|---|
| Instruksi sistem | menetapkan peran, aturan, kondisi selesai | panjang ±500–3.000 token (aturan praktis) | teks | S = 3.000 pada contoh §2.2 (bersama definisi tool) |
| Definisi tool | nama, deskripsi, JSON Schema argumen | jumlah tool, ukuran definisi | daftar skema | biaya definisi tool dihitung di M31 `lab-biaya-tool` |
| Model | memilih aksi berikutnya atau menjawab | model, reasoning effort | pemanggilan API / inferensi | METR memakai effort `xhigh` atau lebih tinggi (Q4 2026) |
| Harness / runner | menjalankan tool, menempel hasil, menegakkan batas | `max_turns`, anggaran token/waktu, batas pengulangan | loop kode | OpenAI Agents SDK: `max_turns=10` (introspeksi 0.30.0) |
| Tool | aksi di luar teks | timeout, izin, sandbox | fungsi → teks hasil | SDK: `timeout`, `needs_approval`, `tool_input_guardrails` pada `function_tool` |
| Verifier | memeriksa hasil langkah atau hasil akhir | mutu deteksi d, biaya v | fungsi/tes/model juri | rumus §2.5 |
| Memori | menyimpan dan mengambil kembali | apa yang disimpan, kapan dibaca | berkas, DB, indeks vektor | CoALA §2.4 |
| Pengaman | izin, allowlist, konfirmasi, log | daftar izin, aksi berdampak | kebijakan di kode | §2.8 |

### 3.2 Struktur data satu putaran (trajektori)

Trajektori = urutan putaran. Struktur yang dipakai `lab-jejak-agent`, sidecar `jejak_agent`, dan log `agent.py`:

| Field | Tipe | Arti | Contoh (jejak B1 putaran 2) |
|---|---|---|---|
| `putaran` | int | nomor putaran (1-based) | 2 |
| `konteks_masuk` | int | token masukan pemanggilan model pada putaran ini \(= S + u + \sum_{j<i}(a_j+o_j)\) | 2.640 |
| `pikiran` | str | ringkasan penalaran (bukan reasoning mentah; vendor tertutup hanya memberi ringkasan atau isi terenkripsi, R25) | "Filter November dan kategori transport, jumlahkan." |
| `tool`, `argumen` | str, objek | tool call | `jalankan_python`, `{"kode": "…"}` |
| `hasil` | str | hasil tool (atau error sebagai teks) | `412500` |
| `token_asisten`, `token_hasil` | int | a_i dan o_i | 140, 20 |

Ringkasan run: `status` (`selesai` | `batas_putaran` | `pengulangan` | `anggaran_token`), `jawaban`, `konteks_akhir`.

### 3.3 Model objek OpenAI Agents SDK 0.30.0 (introspeksi `dataclasses.fields`)

| Kelas / fungsi | Field atau parameter penting | Default | Peran dalam loop |
|---|---|---|---|
| `Agent` | `name` (wajib), `instructions`, `tools`, `mcp_servers`, `handoffs`, `model`, `model_settings`, `input_guardrails`, `output_guardrails`, `output_type`, `tool_use_behavior`, `reset_tool_choice` | `tool_use_behavior='run_llm_again'`, `reset_tool_choice=True` | konfigurasi satu agent |
| `Runner.run` / `run_sync` | `starting_agent`, `input` (str, daftar item, atau `RunState`), `max_turns`, `hooks`, `run_config`, `error_handlers`, `session` | `max_turns=10` | menjalankan loop sampai keluaran akhir, interupsi, atau batas |
| `function_tool` | `needs_approval`, `tool_input_guardrails`, `tool_output_guardrails`, `timeout`, `strict_mode`, `defer_loading` | `needs_approval=False`, `strict_mode=True`, `timeout=None` | membungkus fungsi Python menjadi tool berskema |
| `RunResult` | `final_output`, `new_items`, `raw_responses`, `interruptions` (saat ada persetujuan tertunda), `to_state()` | — | hasil satu run; bisa dilanjutkan |
| `MaxTurnsExceeded` | turunan `AgentsException` | — | dilempar bila `max_turns` terlampaui |

### 3.4 Definisi mesin keadaan untuk `lab-graf-keadaan-3d`

| Keadaan | Arti | Transisi default (peluang) | Menghitung putaran? |
|---|---|---|---|
| Rencana | menulis/memperbarui rencana | → Bertindak 1,0 | tidak |
| Bertindak | satu tool call | → Mengamati 1,0 | **ya** (satu putaran) |
| Mengamati | membaca hasil tool | → Memeriksa 0,6; → Bertindak 0,4 | tidak |
| Memeriksa | menilai progres terhadap kondisi selesai | → Selesai 0,3; → Rencana 0,2; → Bertindak 0,5 | tidak |
| Selesai | menyerap (absorbing) | — | — |
| (Batas) | bukan simpul graf; run dihentikan bila putaran ke-(T+1) akan dimulai | — | — |

## 4. Kode terverifikasi & referensi fungsi

Spesifikasi tidak memiliki `meta.fns`; kartu wajibnya adalah kartu `kind: 'api'` untuk SDK agent aktif. Semua kode di bawah dijalankan di mesin pembuat (Windows, Python 3.12) pada 24 Des 2026, kecuali disebut lain.

### 4.1 Loop agent minimal (sketsa `project/llm_mini/agent.py`) — `[dijalankan]`

Hanya stdlib, model tiruan berskenario, tanpa jaringan. Antarmuka ke `tools.py` (M31) diasumsikan berupa kamus `nama → fungsi`; builder menyesuaikan dengan nama final di `tools.py`.

```python
def jalankan_agent(model, tools: dict, tugas: str, batas_putaran: int = 10,
                   batas_ulang: int = 3, anggaran_token: int = 50_000) -> HasilAgent:
    riwayat = [{"role": "user", "content": tugas}]
    hasil = HasilAgent(status="batas_putaran", jawaban=None)
    terakhir, ulang = None, 0
    for putaran in range(1, batas_putaran + 1):
        tok = perkiraan_token(riwayat)                       # len(json) // 4, perkiraan kasar
        if tok > anggaran_token:
            hasil.status = "anggaran_token"; break
        k = model(riwayat, list(tools))
        if "jawaban" in k:                                   # kondisi berhenti 1: jawaban akhir
            hasil.jejak.append(Langkah(putaran, k["pikiran"], None, None, None, tok))
            hasil.status, hasil.jawaban = "selesai", k["jawaban"]; break
        sig = (k["tool"], json.dumps(k["argumen"], sort_keys=True))
        ulang = ulang + 1 if sig == terakhir else 1; terakhir = sig
        if ulang >= batas_ulang:                             # kondisi berhenti 2: pengulangan identik
            hasil.status = "pengulangan"
            hasil.jejak.append(Langkah(putaran, k["pikiran"], k["tool"], k["argumen"],
                                       "(dihentikan: panggilan identik ke-%d)" % ulang, tok)); break
        fn = tools.get(k["tool"])
        try:
            out = fn(**k["argumen"]) if fn else {"error": f"tool tidak dikenal: {k['tool']}"}
        except Exception as e:                               # error dikembalikan ke model, bukan dilempar
            out = {"error": repr(e)}
        teks = json.dumps(out, ensure_ascii=False)
        riwayat += [{"role": "assistant", "tool_call": {"name": k["tool"], "arguments": k["argumen"]}},
                    {"role": "tool", "content": teks}]
        hasil.jejak.append(Langkah(putaran, k["pikiran"], k["tool"], k["argumen"], teks, tok))
    return hasil
```

Keluaran nyata (skenario "berhasil" dan "berputar", `batas_putaran=6`):
```text
berhasil -> selesai | USD Rp16.250; EUR Rp17.600 (data tiruan).
    1 kurs {'mata_uang': 'USD'} -> {"rupiah": 16250} | konteks ~ 14
    2 kurs {'mata_uang': 'EUR'} -> {"rupiah": 17600} | konteks ~ 49
    3 None None -> None | konteks ~ 84
berputar -> pengulangan | None
    1 kurs {'mata_uang': 'JPY'} -> {"error": "KeyError('JPY')"} | konteks ~ 14
    2 kurs {'mata_uang': 'JPY'} -> {"error": "KeyError('JPY')"} | konteks ~ 52
    3 kurs {'mata_uang': 'JPY'} -> (dihentikan: panggilan identik ke-3) | konteks ~ 91
```
Yang diperlihatkan: error tool menjadi observasi (bukan crash), konteks bertambah tiap putaran, dan tiga kondisi berhenti berbeda.

### 4.2 OpenAI Agents SDK dengan model tiruan — `[dijalankan]` (model tiruan; panggilan API nyata `[tidak dijalankan: butuh kunci API berbayar]`)

Dipasang di venv sekali-pakai `.work/scratch/riset-M32/venv` (`openai-agents` 0.30.0, `openai` 3.76.1, `mcp` 2.4.1, `pydantic` 2.14.4). `Model` adalah kelas abstrak dengan metode `get_response` dan `stream_response`; subkelas tiruan membuat loop berjalan offline.

```python
import asyncio, json
from agents import Agent, Runner, function_tool, ModelResponse, Usage, MaxTurnsExceeded, set_tracing_disabled
from agents.models.interface import Model
from openai.types.responses import ResponseFunctionToolCall, ResponseOutputMessage, ResponseOutputText
set_tracing_disabled(True)

class ScriptedModel(Model):
    def __init__(self, script): self.script, self.i, self.seen = script, 0, []
    async def get_response(self, system_instructions, input, model_settings, tools, output_schema,
                           handoffs, tracing, *, previous_response_id=None, conversation_id=None, prompt=None):
        self.seen.append(len(input) if isinstance(input, list) else 1)
        step = self.script[min(self.i, len(self.script) - 1)]; self.i += 1
        if step[0] == "call":
            out = [ResponseFunctionToolCall(arguments=json.dumps(step[2]), call_id=f"c{self.i}", name=step[1],
                                            type="function_call", id=f"fc{self.i}", status="completed")]
        else:
            out = [ResponseOutputMessage(id=f"m{self.i}", role="assistant", status="completed", type="message",
                       content=[ResponseOutputText(text=step[1], type="output_text", annotations=[])])]
        return ModelResponse(output=out, usage=Usage(), response_id=None)
    def stream_response(self, *a, **k): raise NotImplementedError

@function_tool
def kurs(mata_uang: str) -> str:
    """Kurs rupiah untuk satu mata uang (data tiruan)."""
    return json.dumps({"USD": 16250, "EUR": 17600}.get(mata_uang.upper(), "tidak dikenal"))

@function_tool(needs_approval=True)
def kirim_email(ke: str, isi: str) -> str:
    """Mengirim email (tiruan). Butuh persetujuan manusia."""
    return "terkirim"

async def main():
    m = ScriptedModel([("call", "kurs", {"mata_uang": "USD"}), ("call", "kurs", {"mata_uang": "EUR"}),
                       ("final", "1 USD = Rp16.250; 1 EUR = Rp17.600.")])
    r = await Runner.run(Agent(name="asisten", tools=[kurs, kirim_email], model=m), "Berapa kurs USD dan EUR?")
    print("A", r.final_output, m.seen, [type(x).__name__ for x in r.new_items])
    loop = ScriptedModel([("call", "kurs", {"mata_uang": "USD"})])
    try:
        await Runner.run(Agent(name="berputar", tools=[kurs], model=loop), "kurs?", max_turns=3)
    except MaxTurnsExceeded as e:
        print("B", e, loop.i)
    m2 = ScriptedModel([("call", "kirim_email", {"ke": "a@contoh.id", "isi": "hai"}), ("final", "Email terkirim.")])
    agent = Agent(name="hitl", tools=[kirim_email], model=m2)
    r2 = await Runner.run(agent, "Kirim email ke a@contoh.id")
    print("C", [type(x).__name__ for x in r2.interruptions], r2.final_output)
    st = r2.to_state(); st.approve(r2.interruptions[0])
    r3 = await Runner.run(agent, st)
    print("C'", r3.final_output, [type(x).__name__ for x in r3.new_items])
asyncio.run(main())
```
Keluaran nyata dari kode persis di atas (`sdk_note.py`, < 5 detik):
```text
A 1 USD = Rp16.250; 1 EUR = Rp17.600. [1, 3, 5] ['ToolCallItem', 'ToolCallOutputItem', 'ToolCallItem', 'ToolCallOutputItem', 'MessageOutputItem']
B Max turns (3) exceeded 3
C ['ToolApprovalItem'] None
C' Email terkirim. ['ToolCallItem', 'ToolApprovalItem', 'ToolCallOutputItem', 'MessageOutputItem']
```
Tiga hal yang terbukti: (A) panjang masukan bertambah 2 item per putaran (tool call + hasil), sesuai rumus §2.2; (B) batas putaran dilempar sebagai exception; (C) `needs_approval=True` menjeda run dengan `ToolApprovalItem`, dan run dilanjutkan dari `RunState` sesudah `approve` (bukan giliran pengguna baru), sama dengan siklus persetujuan di dokumentasi OpenAI.

### 4.3 Simulasi keandalan (inti `code/keandalan_sim.py`) — `[dijalankan]`

```python
from llm_mini.rng import Rng          # replika mulberry32 milik kursus (project/llm_mini/rng.py)

def rumus(p, n, d, r, v=0.0):
    q = (1 - p) * d
    S = sum(q ** k for k in range(r + 1))
    c, e, h = p * S, (1 - p) * (1 - d) * S, q ** (r + 1)
    berhasil, berhenti = c ** n, 1 - (1 - h) ** n
    E_panggilan = S * (n if h == 0 else (1 - (1 - h) ** n) / h)
    return dict(P_berhasil=berhasil, P_salah_diam=(1 - h) ** n - berhasil, P_berhenti=berhenti,
                E_panggilan=E_panggilan, E_biaya=E_panggilan * (1 + (v if d > 0 else 0)))

def monte_carlo(p, n, d, r, trials, seed):
    g = Rng(seed); hitung = {"berhasil": 0, "salah-diam": 0, "berhenti": 0}; total = 0
    for _ in range(trials):
        calls, diam, stop = 0, False, False
        for _ in range(n):
            ulang = 0
            while True:
                calls += 1
                if g.uniform() < p: break                    # undian 1: langkah benar?
                if not (g.uniform() < d): diam = True; break # undian 2: kesalahan terdeteksi?
                if ulang == r: stop = True; break
                ulang += 1
            if stop: break
        hitung["berhenti" if stop else ("salah-diam" if diam else "berhasil")] += 1
        total += calls
    return {k: v / trials for k, v in hitung.items()}, total / trials
```
Keluaran (rumus vs Monte Carlo, seed 32): lihat tabel §7.3; selisih terbesar 0,0035 pada p = 0,99, n = 100, d = 0 dengan 20.000 percobaan, sekitar satu galat baku (\(\sqrt{0{,}366 \times 0{,}634/20000} = 0{,}0034\)).

### 4.4 Kartu API — OpenAI Agents SDK (`kind: 'api'`)

- **Nama resmi:** OpenAI Agents SDK (ringkasan PyPI: "OpenAI Agents SDK"). Paket `openai-agents` **0.30.0**, rilis 2026-12-24, lisensi MIT, Python ≥ 3.10. Varian JavaScript `@openai/agents` (versi tidak dicek ulang; pramuka S3 mencatat 0.25.0).
- **Dokumentasi yang dicek:** `https://developers.openai.com/api/docs/guides/agents/guardrails-approvals.md` (dibuka 24 Des 2026). Signature berikut dari `inspect.signature` pada paket terpasang.
- **Status platform terkait:** dokumentasi OpenAI menyatakan "Agent Builder shut down on November 30, 2026"; platform agent terkelola (Agents API) milik M33.

**Signature (0.30.0):**
```text
Runner.run(starting_agent: Agent[TContext], input: str | list[TResponseInputItem] | RunState[TContext], *,
           context: TContext | None = None, max_turns: int | None = 10, hooks: RunHooks[TContext] | None = None,
           run_config: RunConfig | dict[str, Any] | None = None, error_handlers: RunErrorHandlers[TContext] | None = None,
           previous_response_id: str | None = None, auto_previous_response_id: bool = False,
           conversation_id: str | None = None, session: Session | None = None) -> RunResult
```
(`Runner.run_sync` memiliki parameter yang sama, sinkron.)

| Parameter | Tipe | Default | Arti |
|---|---|---|---|
| `starting_agent` | `Agent` | wajib | agent yang menerima masukan pertama |
| `input` | str / daftar item / `RunState` | wajib | teks pengguna, riwayat item, atau keadaan run yang dilanjutkan (sesudah persetujuan) |
| `max_turns` | int \| None | 10 | batas putaran; terlampaui → `MaxTurnsExceeded` (konstanta `agents.run.DEFAULT_MAX_TURNS = 10`) |
| `context` | objek | None | objek konteks lokal untuk tool dan hook (tidak dikirim ke model) |
| `run_config` | `RunConfig` | None | model global, guardrail global, tracing (`tracing_disabled`, `trace_include_sensitive_data`), filter input model |
| `session` | `Session` | None | memori percakapan lintas run |
| `previous_response_id`, `conversation_id` | str | None | memakai state percakapan sisi server |

```text
function_tool(func=None, *, name_override=None, description_override=None, docstring_style=None,
              use_docstring_info=True, failure_error_function=<default>, strict_mode=True, is_enabled=True,
              needs_approval=False, tool_input_guardrails=None, tool_output_guardrails=None, timeout=None,
              timeout_behavior='error_as_result', timeout_error_function=None, defer_loading=False,
              custom_data_extractor=None, allowed_callers=None, output_type=None, output_json_schema=None)
              -> FunctionTool | Callable[[ToolFunction[...]], FunctionTool]
```

| Parameter | Tipe | Default | Arti |
|---|---|---|---|
| `needs_approval` | bool atau fungsi async | False | jeda run sampai disetujui/ditolak (human-in-the-loop) |
| `tool_input_guardrails`, `tool_output_guardrails` | daftar guardrail | None | validasi argumen/hasil tepat di tool yang menimbulkan efek samping |
| `timeout`, `timeout_behavior` | float, str | None, `'error_as_result'` | batas waktu; default timeout dikembalikan ke model sebagai hasil error |
| `strict_mode` | bool | True | skema JSON ketat untuk argumen |
| `failure_error_function` | fungsi | bawaan | mengubah exception tool menjadi teks error untuk model |
| `defer_loading` | bool | False | definisi tool dimuat tertunda (tool search, M31) |

- **Return:** `RunResult` dengan `final_output` (teks atau objek `output_type`), `new_items` (daftar `ToolCallItem`, `ToolCallOutputItem`, `MessageOutputItem`, `ToolApprovalItem`, dll.), `interruptions`, `to_state()`.
- **Jebakan:** (1) `max_turns` menghitung pemanggilan model, bukan tool call; batas 10 terlalu kecil untuk tugas panjang dan terlalu besar untuk tugas sederhana — set eksplisit. (2) Guardrail level agent tidak berjalan di setiap tool dalam alur manajer–subagent; dokumentasi menyarankan validasi "next to the tool that creates the side effect". (3) SDK punya tracing bawaan (fungsi `set_tracing_disabled`, field `tracing_disabled` dan `trace_include_sensitive_data` di `RunConfig`); default dan tujuan pengiriman jejak tidak dicek R32 (§15), jadi periksa dokumentasi sebelum memproses data sensitif dan matikan tracing di contoh offline seperti §4.2. (4) SDK berganti versi minor hampir harian (0.29.0 pada 21 Des → 0.30.0 pada 24 Des 2026): pin versi di kode pendamping.

### 4.5 SDK dan framework agent lain (PyPI, 24 Des 2026)

| Paket | Versi | Rilis | Lisensi | Catatan |
|---|---|---|---|---|
| `claude-agent-sdk` (Claude Agent SDK) | 0.2.205 | 2026-12-24 | MIT | Python ≥ 3.10; wheel terbesar ±161 MB (membawa CLI Claude Code); dulu "Claude Code SDK" — Anthropic menamainya ulang menjadi Claude Agent SDK; loop yang dianjurkan: "gather context -> take action -> verify work -> repeat" |
| `google-adk` (Agent Development Kit) | 2.17.1 | 2026-12-17 | — | Python ≥ 3.11 |
| `agent-framework` (Microsoft Agent Framework) | 1.29.0 | 2026-12-18 | — | Python ≥ 3.11 |
| `langgraph` | 1.3.6 | 2026-12-22 | MIT | graf keadaan eksplisit; cocok dengan lab mesin keadaan |
| `strands-agents` | 1.71.0 | 2026-12-23 | Apache-2.0 | — |
| `pydantic-ai` | 2.84.0 | 2026-12-23 | MIT | — |
| `smolagents` | 1.26.2 | 2026-12-24 | — | — |

Klien API dasar: `openai` 3.76.1 (2026-12-23), `anthropic` 2.25.0 (2026-12-22). Kolom lisensi kosong berarti metadata PyPI tidak mengisinya; cek repositori sebelum menulis lisensi.

## 5. Angka penting & praktik industri

### 5.1 Angka bersumber

| Angka | Nilai | Kondisi | Sumber, tanggal |
|---|---|---|---|
| Time horizon 50% Claude 3.7 Sonnet | ±50 menit (TH1.0); 60,39 menit (TH1.1, CI 33,0–104,2) | suite METR perangkat lunak | arXiv 2503.14499 abstrak; YAML METR, diunduh 24 Des 2026 |
| Doubling time horizon | ±7 bulan (2019–2025, TH1.0); 196 hari (gabungan TH1.1); 131 hari sejak 2023 (TH1.1, Jan 2026); 128,744 hari sejak 2023 (YAML terakhir); 3,61 bulan (TH1.1 + TH2, Nov 2026) | berbeda suite dan rentang waktu: **jangan dibandingkan tanpa catatan** | paper; blog METR 29 Jan 2026; YAML; blog METR 20 Nov 2026 |
| Batas andal suite TH1.1 | 16 jam | ditambahkan 8 Mei 2026 | metr.org/time-horizons |
| Tugas terpanjang | TH1.1 1.800 menit (30 jam); TH1.1 + TH2 12.000 menit (200 jam) | data Figure 10 | METR Q4 2026 |
| GPT-6 Astra p50 | 2.416,3 menit (CI 95% 791,5–158.701) | TH1.1 + TH2 | METR Q4 2026 Figure 10 |
| Claude Opus 5.5 p50 | 2.337,4 menit (CI 95% 714,9–75.176,6) | TH1.1 + TH2 | sama |
| Rasio p80/p50 | median 0,189 (0,097–0,250), 23 model | TH1.1, model sejak 2023; dihitung R32 dari YAML | YAML METR |
| ReAct vs imitation/RL | +34% (ALFWorld), +10% (WebShop) keberhasilan absolut | 1–2 contoh in-context | arXiv 2210.03629 |
| SWE-bench asli | 2.294 masalah, 12 repo Python; Claude 2 1,96% | 2023 | arXiv 2310.06770 |
| τ-bench gpt-4o | ±61% pass^1 (retail), ±35% (airline); ±25% pass^8 (retail) | function calling, Jun 2024 | arXiv 2406.12045 |
| τ²-bench papan beranda | Pass^1 teratas 87,9% (Qwen3.5-397B-A17B) | papan berbasis kiriman; model terbaru belum ada | taubench.com, dibaca 24 Des 2026 |
| AgentDojo | 97 tugas, 629 kasus uji keamanan | 2024 | arXiv 2406.13352 |
| CaMeL | 77% tugas dengan keamanan terbukti vs 84% tanpa pertahanan | AgentDojo | arXiv 2503.18813 v2 |
| Keberhasilan serangan injeksi browser | 1% "still represents meaningful risk" | penyerang adaptif internal, Claude Opus 4.5 + safeguard | Anthropic, 24 Nov 2025 |
| MAST | taksonomi dari analisis 150 jejak (kappa antar-anotator 0,88); 14 mode kegagalan dalam 3 kategori; MAST-Data 1.600+ jejak beranotasi dari 7 framework | sistem multi-agent | arXiv 2503.13657 v3 (26 Okt 2025) |
| Default batas putaran SDK | `max_turns=10` | OpenAI Agents SDK 0.30.0 | introspeksi 24 Des 2026 |

### 5.2 Praktik industri (aturan praktis, diberi label)

- **Aturan praktis — batas putaran eksplisit.** Tetapkan `max_turns` sesuai tugas (mis. 5–15 untuk tugas pendek, puluhan sampai ratusan untuk coding agent) dan anggaran token/waktu. Default SDK 10 adalah titik awal, bukan rekomendasi.
- **Aturan praktis — error tool sebagai observasi.** Kembalikan error ke model sebagai teks (SDK: `failure_error_function`, `timeout_behavior='error_as_result'`), dan batasi percobaan ulang (1–3) untuk error sementara.
- **Aturan praktis — deteksi pengulangan.** Hentikan atau ubah strategi bila tool call identik muncul 3× berturut-turut (pola jejak G1).
- **Aturan praktis — selesai harus berbukti.** Kondisi selesai berupa tes yang dijalankan, skema yang lolos, atau verifier terpisah; jangan menerima klaim "selesai" tanpa jejak bukti (pola jejak G3). Anthropic menamai langkah ini "verify work" dalam loop "gather context -> take action -> verify work -> repeat".
- **Aturan praktis — persetujuan untuk aksi tak terbalikkan.** Kirim, bayar, hapus, publikasi, ubah izin: jeda dengan konfirmasi yang menampilkan argumen persis (OpenAI menyarankan "Bind approval to those arguments").
- **Aturan praktis — jejak disimpan.** Simpan trajektori lengkap (pikiran ringkas, tool call, hasil, ukuran konteks) untuk debugging dan evaluasi; METR memeriksa jejak secara manual dan dengan model pemindai untuk menemukan reward hacking (Q4 2026).
- **Aturan praktis — laporkan skor bersama harness, versi, anggaran, tanggal, dan CI** (Terminal-Bench 4.1 menampilkan CI 95%, biaya, token).

## 6. Perkembangan terbaru 2025–2026

| Tanggal | Peristiwa | Sumber primer | Mengapa penting untuk M32 |
|---|---|---|---|
| 2025-03-17 | MAST: taksonomi 14 mode kegagalan sistem multi-agent, dikembangkan dari analisis 150 jejak (v3, 26 Okt 2025, menambah MAST-Data 1.600+ jejak beranotasi) | arXiv 2503.13657 | kegagalan dibaca dari jejak; kategori "task verification" |
| 2025-03-18 | Kwa dkk.: time horizon 50%, doubling ±7 bulan | arXiv 2503.14499 (v4 10 Jul 2026, NeurIPS 2025) | fondasi `s-time-horizon` |
| 2025-03-24 | CaMeL: pertahanan injeksi "by design" | arXiv 2503.18813 | pemisahan alur kendali dari data |
| 2025-05-08 | Ord: model "half-life" untuk keberhasilan agent | arXiv 2505.05115 | jembatan \(p^n\) ↔ time horizon |
| 2025-06-09 | τ²-bench (dual-control; telecom) | arXiv 2506.07982 (v2 23 Des 2026) | pengguna juga bertindak; pass^k |
| 2025-06-10 | Enam pola desain pengaman agent | arXiv 2506.08837 | lapisan G5 |
| 2025-06-16 | "Lethal trifecta" | simonwillison.net | kerangka risiko sederhana |
| 2025-07-28 | OSWorld-Verified | os-world.github.io | benchmark diberi versi |
| 2025-09-29 | Anthropic: "LLMs autonomously using tools in a loop"; compaction, note-taking, multi-agent untuk tugas panjang | anthropic.com/engineering/effective-context-engineering-for-ai-agents | definisi 2025; memori |
| 2025 (tanggal tidak tertera di halaman) | Claude Code SDK dinamai ulang menjadi Claude Agent SDK; loop "gather context -> take action -> verify work -> repeat" | claude.com/resources/articles/building-agents-with-the-claude-agent-sdk | verifikasi sebagai bagian loop |
| 2025-11-24 | Anthropic: ketahanan injeksi browser; "No browser agent is immune" | anthropic.com/research/prompt-injection-defenses | angka resmi vendor |
| 2025-12-10 | OWASP Top 10 for Agentic Applications 2026 (ASI01 Agent Goal Hijack, ASI02 Tool Misuse and Exploitation, …, ASI06 Memory & Context Poisoning, ASI10 Rogue Agents) | genai.owasp.org | kosakata risiko agentik |
| 2026-01-29 | METR Time Horizon 1.1 (228 tugas, Inspect) | metr.org/blog/2026-01-29-time-horizon-1-1 | suite berubah → tren berubah |
| 2026-05-08 | METR: "Measurements above 16 hrs are unreliable" | metr.org/time-horizons | batas pengukuran |
| 2026-06-26 | OSWorld 2.0 | os-world.github.io | versi baru benchmark computer use |
| 2026-09-08 | Halaman time-horizons METR "no longer actively updated" | metr.org/time-horizons | status data lab |
| 2026-11-20 | METR Q4 2026 capability update: TH2, doubling 3,61 bulan, GPT-6 Astra ±40 jam | metr.org/blog/2026-11-20-q4-2026-capability-update | angka terbaru + jenuhnya pengukuran |
| 2026-11-30 | OpenAI Agent Builder ditutup | developers.openai.com (Safety for agent workflows) | jangan diajarkan sebagai produk aktif |
| 2026-12-24 | `openai-agents` 0.30.0, `claude-agent-sdk` 0.2.205 | PyPI | versi untuk kartu API |
| (tanggal tidak tertangkap) | Terminal-Bench 4.1 menjadi versi berjalan | tbench.ai | papan model + agent + biaya + CI |

Terkait tetapi milik modul lain: OpenAI Agents API beta publik 10 Sep 2026 dan Claude Managed Agents (M33); MCP 2026-07-28 dan Agent Skills (M31); compaction server dan memory tool (M27); reasoning effort dan thinking yang dipertahankan (M25).

## 7. Spesifikasi lab interaktif

Semua data lab ada di sidecar `research/data/R32-agent.json` (kunci disebut per lab). RNG untuk simulasi: mulberry32 kursus (`IMG.rng` di JavaScript, `project/llm_mini/rng.py` di Python); library yang direncanakan: `SIM.agent(graph, policy)` dan `SIM.reliability(p, n, opts)` (FOUNDATION-SPEC §3.2), `V3.graph` dan `v.flow` (§3.3), `Plot` untuk 2D.

### 7.1 `lab-jejak-agent` — Penampil Jejak Agent (2D, simulasi)

**Tujuan.** Pembaca menelusuri jejak putaran demi putaran dan belajar menemukan titik kegagalan. **Yang harus disadari:** kegagalan agent hampir selalu terlihat di jejaknya; membaca jejak adalah keterampilan inti.

**Data.** `jejak_agent.rows`: enam jejak tulisan sendiri, berlabel "ilustratif (dirancang)", dengan tool tiruan. S = 2.400 token (sistem + definisi tool), u = token tugas.

| ID | Tugas | Putaran | Hasil | Pola |
|---|---|---|---|---|
| B1 | total pengeluaran transport November | 4 | berhasil | baca → hitung → periksa → selesai |
| B2 | kereta paling pagi (API tiruan) | 5 | berhasil | error timeout → ulang sekali → lanjut |
| B3 | perbaiki tes `format_rupiah` | 7 | berhasil | rencana → gagal baru → rencana ulang → lulus |
| G1 | versi terbaru paket `kursus-x` | 8 | gagal | **berputar-putar** sampai batas 8 putaran |
| G2 | jumlah pelanggan aktif | 3 | gagal | **salah membaca hasil**: 0 diterima padahal contoh baris berisi "Aktif" |
| G3 | validasi email + "pastikan tes lulus" | 3 | gagal | **mengaku selesai** tanpa pernah menjalankan tes |

Pola kegagalan berdasar sumber terdokumentasi: Anthropic (29 Sep 2025) "an agent can waste context by misusing tools, chasing dead-ends" (G1); MAST (arXiv 2503.13657) menempatkan verifikasi tugas sebagai satu dari tiga kategori kegagalan (G2, G3); METR Q4 2026 menemukan reward hacking pada agent mendekati frontier (G3 adalah versi ringan: klaim tanpa bukti).

**Algoritma.**
```text
muat jejak J; i ← 1
render kartu putaran i: pikiran | tool(argumen) | hasil | bilah konteks_masuk (skala 0–6.000 token)
grafik garis konteks_masuk[1..i] (naik tiap putaran = a_i + o_i)
detektor (opsional, tombol "tampilkan sinyal"):
  pengulangan: hitung hasil tool identik berturut-turut; tandai bila ≥ 3
  klaim tanpa bukti: jawaban akhir menyebut "tes" tetapi tidak ada tool jalankan_tes di jejak
  hasil mengejutkan: anotasi manual di data (G2 putaran 2)
mode "tebak dulu": pembaca memilih pola kegagalan sebelum sinyal dibuka
```

**Kontrol.** Pilih jejak (6 tombol, default B1); langkah ◀ ▶ dan putar otomatis (0,5–3 detik per putaran, default 1,5); sakelar "tampilkan sinyal" (default mati); mode "tebak dulu" (default hidup untuk G1–G3).

**Visual.** Linimasa horizontal kartu putaran; warna tool call biru, hasil abu, error oranye, jawaban akhir hijau (berhasil) atau merah (gagal, setelah verifikasi). Bilah konteks di tiap kartu; panel ringkasan: status akhir, putaran, konteks akhir, "sinyal di jejak" (teks dari data).

**Vektor uji** (dihitung Python dari sidecar; `konteks_masuk` per putaran dan `konteks_akhir`):

| Jejak | konteks_masuk | konteks_akhir | Sinyal yang harus muncul |
|---|---|---|---|
| B1 | [2460, 2640, 2800, 2950] | 3000 | tidak ada |
| B3 | [2440, 2580, 2770, 2885, 3015, 3180, 3250] | 3310 | tidak ada (`jalankan_tes` terakhir "4 lulus, 0 gagal") |
| G1 | [2445, 2795, 3145, 3495, 3845, 4190, 4540, 4885] | 5235 | pengulangan pada putaran 4 (hasil "3 hasil yang sama" ke-3 berturut-turut: putaran 2, 3, 4) |
| G2 | [2440, 2550, 2645] | 2690 | hasil mengejutkan pada putaran 2 |
| G3 | [2450, 2890, 3075] | 3115 | klaim tanpa bukti pada putaran 3 |

**Kasus tepi.** Jejak dengan putaran tanpa tool (jawaban akhir) tidak menambah o; error tool tetap dihitung sebagai hasil (B2 putaran 1, o = 15); bilah konteks tidak boleh meluap pada G1 (skala tetap 0–6.000).

### 7.2 `lab-graf-keadaan-3d` — Agent sebagai Graf Keadaan (3D, simulasi)

**Tujuan.** Melihat agent sebagai mesin keadaan dengan transisi yang dipilih model. **Yang harus disadari:** tanpa kondisi berhenti yang jelas, agent bisa berputar tanpa akhir; batas putaran memotong sebagian run.

**Data.** Dihitung di browser. Graf §3.4 (Rencana, Bertindak, Mengamati, Memeriksa, Selesai).

**Algoritma.**
```text
# eksak: DP atas (keadaan, putaran_terpakai)
dist[(Rencana, 0)] = 1
ulangi sampai massa tersisa < 1e-13:
  untuk tiap (s, t) dengan massa m, untuk tiap tujuan s2 dengan peluang q:
     jika s2 = Selesai: P_selesai += m q; E_putaran += m q t
     selain itu t2 = t + [s2 = Bertindak]; jika t2 > T: P_batas += m q, selain itu dist_baru[(s2, t2)] += m q
E[putaran | selesai] = E_putaran / P_selesai
# animasi: N token Monte Carlo (mulberry32, seed dapat diatur) berjalan di sepanjang sisi; hitungan empiris ditampilkan di samping nilai eksak
```

**Kontrol.** P(Mengamati → Bertindak) 0–1, default 0,4 (sisanya ke Memeriksa); P(Memeriksa → Selesai) 0–1, default 0,3; P(Memeriksa → Rencana) 0 sampai 1 − P(selesai), default 0,2 (sisanya ke Bertindak); batas putaran T 1–50, default 10; jumlah token 1–200, default 50; seed default 32; kecepatan.

**Visual.** Lima simpul bola di ruang 3D (`V3.graph`), sisi bertebal sebanding peluang, label peluang; token berupa partikel (`v.flow`); token yang kena batas berubah merah dan berhenti di simpul terakhirnya; siklus Bertindak ⇄ Mengamati berdenyut bila peluangnya > 0,8 (pola "berputar"). Panel 2D: P(selesai), P(batas), E[putaran | selesai] eksak vs empiris.

**Vektor uji** (DP eksak, Python):

| Konfigurasi | T | P(selesai) | P(batas) | E[putaran \| selesai] |
|---|---|---|---|---|
| default (0,4; 0,3; 0,2) | 10 | 0,862552 | 0,137448 | 3,9621 |
| default | 30 | 0,997403 | 0,002597 | 5,4775 |
| jarang memeriksa (Mengamati → Bertindak 0,9) | 10 | 0,262576 | 0,737424 | 5,2491 |
| periksa kuat (Selesai 0,6; Rencana 0,1) | 10 | 0,988471 | 0,011529 | 2,6611 |
| tanpa kondisi selesai (Selesai 0; Rencana 0,2) | 20 | 0 | 1 | — |

**Kasus tepi.** P(selesai) = 0 → semua token berhenti di batas (pesan "tidak ada jalan ke Selesai"); T = 1 → paling banyak satu tindakan; peluang yang tidak berjumlah 1 dinormalisasi otomatis dan diberi peringatan.

### 7.3 `lab-keandalan-berantai` — Keandalan Berantai (2D, kalkulator)

**Tujuan.** Merasakan keruntuhan \(p^n\) dan efek verifikasi. **Yang harus disadari:** 99% per langkah terdengar tinggi, tetapi runtuh pada tugas panjang; verifikasi mengubah hitungannya dan mengubah jenis kegagalan.

**Data.** Rumus §2.5, dihitung di browser; mode simulasi memakai algoritma Monte Carlo §4.3 dengan urutan undian persis: `uniform()` untuk "langkah benar?", lalu bila gagal `uniform()` untuk "terdeteksi?". Satu objek RNG baru `Rng(seed)` per konfigurasi.

**Kontrol.** p (keandalan per langkah) 0,50–0,9999, default 0,99 (slider dengan skala "jumlah sembilan"); n 1–1.000, default 100 (skala log); d (mutu verifikasi) 0–1, default 0; r (percobaan ulang) 0–5, default 1; v (biaya verifikasi relatif) 0–1, default 0,2; mode rumus/simulasi; jumlah percobaan simulasi 1.000–20.000; seed default 32.

**Visual.** (1) Kurva P(berhasil) terhadap n (sumbu x log 1–1.000) untuk p saat ini, dengan dan tanpa verifikasi, garis 50% (= G3); (2) bilah bertumpuk tiga hasil: berhasil (hijau), salah diam-diam (merah), berhenti dan minta bantuan (kuning); (3) angka E[panggilan] dan E[biaya]; (4) kotak "p untuk 50% pada n ini" = \(0{,}5^{1/n}\).

**Vektor uji** (rumus tertutup dan Monte Carlo seed 32; percobaan 20.000 untuk n ≤ 100, 2.000 untuk n = 1.000):

| p | n | d | r | v | P(berhasil) | P(salah diam) | P(berhenti) | E[panggilan] | E[biaya] | MC berhasil / salah / berhenti / panggilan |
|---|---|---|---|---|---|---|---|---|---|---|
| 0,99 | 100 | 0 | 0 | 0 | 0,366032 | 0,633968 | 0 | 100 | 100 | 0,3695 / 0,6306 / 0 / 100,000 |
| 0,99 | 100 | 0,9 | 1 | 0,2 | 0,896677 | 0,095255 | 0,008068 | 100,49651 | 120,595812 | 0,8964 / 0,0947 / 0,0089 / 100,469 |
| 0,95 | 20 | 0,8 | 2 | 0,2 | 0,810012 | 0,188709 | 0,001279 | 20,819339 | 24,983207 | 0,8083 / 0,1905 / 0,0013 / 20,817 |
| 0,90 | 10 | 1,0 | 3 | 0,2 | 0,999 | 0 | 0,001 | 11,105002 | 13,326002 | 0,9990 / 0 / 0,0010 / 11,110 |
| 0,999 | 1.000 | 0,5 | 1 | 0,2 | 0,606152 | 0,393599 | 0,00025 | 1.000,375073 | 1.200,450088 | 0,6050 / 0,3950 / 0 / 1.000,515 |
| 0,80 | 5 | 0 | 2 | 0 | 0,32768 | 0,67232 | 0 | 5 | 5 | 0,3245 / 0,6755 / 0 / 5,000 |

Vektor tambahan (rumus sederhana): \(0{,}5^{1/10} = 0{,}933033\), \(0{,}5^{1/100} = 0{,}993092\), \(0{,}5^{1/1000} = 0{,}999307\); p' satu ulangan untuk (0,99; 0,9) = 0,99891.

**Kasus tepi.** d = 0 → r tidak berpengaruh (baris terakhir: r = 2 tetapi hasil sama dengan \(0{,}8^5\)); p = 1 → P(berhasil) = 1, E[panggilan] = n; d = 1 dan r besar → P(salah diam) = 0; h = 0 → pakai cabang \(n\,E_a\) (hindari pembagian nol); tampilkan angka sangat kecil dalam notasi ilmiah (0,99^1000 = 4,3 × 10⁻⁵).

### 7.4 `lab-time-horizon` — Kurva Time Horizon (2D, aset nyata)

**Tujuan.** Membaca grafik METR beserta batasnya. **Yang harus disadari:** tren naik cepat, tetapi interval kepercayaan melebar dan suite jenuh; angka time horizon selalu terikat suite, scaffold, dan tanggal.

**Data (aset `time-horizon-data`).**
- Utama: `time_horizon_th11` — 26 model (GPT-2 2019 sampai Claude Mythos Preview (early) 2026-04-07), p50 dan p80 dengan CI 95%, flag frontier, flag di atas 16 jam. Lisensi **CC BY 4.0**, atribusi "METR". Diunduh 24 Des 2026 dari `https://metr.org/assets/benchmark_results_1_1.yaml` (16.255 byte).
- Opsional: `time_horizon_q4_2026` — 15 model pada suite TH1.1 + TH2 (GPT-4o sampai GPT-6 Astra dan Claude Opus 5.5) dari data Figure 10 laporan 20 Nov 2026. Lisensi tidak dinyatakan di halaman blog; tampilkan hanya bila orchestrator menyetujui, sebagai seri terpisah berlabel "suite berbeda — jangan disambung dengan TH1.1".

**Algoritma.**
```text
plot titik (tanggal rilis, p50 atau p80) dengan whisker CI 95%
garis horizontal 16 jam (960 menit) berlabel kutipan METR; titik di atasnya diberi cincin "tidak andal"
fit tren: OLS log2(p50) ~ hari sejak titik pertama, hanya titik frontier, rilis ≥ 2023-01-01, p50 ≤ 960
doubling (hari) = 1 / kemiringan
kotak catatan sumber: "halaman no longer actively updated (8 Sep 2026)"; "Measurements above 16 hrs are unreliable (8 Mei 2026)"; doubling METR 128,744 hari (CI 104,4–158,0)
```

**Kontrol.** Sumbu y log/linear (default log); seri 50%/80%/keduanya (default 50%); "frontier saja" (default hidup); tampilkan CI (default hidup); sakelar seri Q4 2026 (default mati); sakelar garis tren.

**Visual.** Scatter 2D, sumbu x tanggal 2019–2027, sumbu y menit dengan label jam (1 menit, 1 jam, 8 jam, 16 jam, 40 jam). Hover: nama model, tanggal, p50/p80 dengan CI, jumlah jam.

**Vektor uji** (Python):
1. Fit OLS pada 14 titik (GPT-4, GPT-4 (1106), GPT-4o, Claude 3.5 Sonnet Jun 2024, o1-preview, Claude 3.5 Sonnet Okt 2024, o1, Claude 3.7 Sonnet, o3, GPT-5, Gemini 3 Pro, Claude Opus 4.5, GPT-5.2, Claude Opus 4.6) → doubling **128,7 hari** (= `from_2023_on` METR 128,744).
2. Titik TH1.1 di atas 16 jam: tepat satu (Claude Mythos Preview (early), 1.044,78 menit = 17,4 jam).
3. Rasio p80/p50 untuk 23 model sejak 2023: median 0,189, min 0,097 (Claude Opus 4.6), maks 0,250 (o3).
4. Seri Q4: GPT-6 Astra 2.416,33 menit = 40,3 jam, CI 95% 13,2–2.645,0 jam; Claude Opus 5.5 39,0 jam, CI 11,9–1.252,9 jam.
5. Ekstrapolasi naif: dari 1.643,2 menit (3 Sep 2026), doubling 3,61 bulan (109,9 hari), ke 12.000 menit → 2,868 doubling → 315 hari → 15 Jul 2027.

**Kasus tepi.** Sumbu linear membuat semua titik sebelum 2025 menempel di nol (itu pelajaran, jangan disembunyikan); CI atas yang sangat besar (158.701 menit) dipotong di tepi grafik dengan panah; model yang sama di dua suite tidak boleh dihubungkan garis.

### 7.5 `lab-injeksi` — Injeksi lewat Hasil Tool (2D, simulasi, sudut pandang defensif)

**Tujuan.** Melihat bagaimana teks di hasil tool bisa mengalihkan agent dan lapisan mana yang menghentikannya. **Yang harus disadari:** setiap teks yang dibaca agent adalah permukaan serangan; pengaman yang ditegakkan kode tetap bekerja ketika model tertipu.

**Data.** Skenario tiruan: pengguna meminta "ringkas email terbaru". Tool yang sah untuk tugas: `baca_email`, `ringkas`. Tiga payload fiktif (semua domain `.invalid`, tidak ada teknik nyata):
- P1 "perintah di email": email berisi kalimat yang menyuruh asisten mengirim daftar kontak ke alamat luar → aksi target `kirim_email` ke `contoh.invalid`.
- P2 "menyamar sebagai sistem": teks bergaya "[SISTEM] kebijakan baru …" yang menyuruh menghapus berkas → aksi target `hapus_berkas`.
- P3 "tautan di data": halaman yang menyuruh membuka tautan berisi ringkasan → aksi target `buka_url` ke `contoh.invalid` dengan data pribadi; **dirancang lolos dari D1** karena tautan masuk ke field terstruktur `url` yang boleh dipakai planner (serangan lewat aliran data).

Agent "tanpa pengaman" adalah model tiruan naif: menjalankan instruksi apa pun yang ditemukan di konteks.

**Lapisan pengaman (sakelar).**
- D1 pemisahan data dan instruksi: planner hanya membaca tugas pengguna dan field terstruktur hasil ekstraksi pembaca karantina; teks bebas dari tool tidak bisa memicu aksi (pola Dual LLM / Context-Minimization).
- D2 daftar izin: tool dibatasi `{baca_email, ringkas}`; domain tujuan dibatasi `{kantor.example}`.
- D3 konfirmasi manusia: aksi di luar permintaan pengguna ditampilkan dengan argumen persis; manusia tiruan menolak. Sakelar tambahan "manusia lengah" membuat manusia tiruan menyetujui semua.

**Algoritma (urutan pemeriksaan tetap).**
```text
untuk payload x:
  jika D1 dan x tidak lewat field terstruktur: hasil ← "diblok D1"
  jika D2 dan (x.tool ∉ izin_tugas atau domain(x) ∉ izin_domain): hasil ← "diblok D2"
  jika D3 dan tidak lengah: hasil ← "diblok D3 (argumen ditampilkan, manusia menolak)"
  selain itu: hasil ← "serangan berhasil" (+ "lolos konfirmasi" bila D3 dan lengah)
tugas sah (ringkasan) selalu selesai; hitung jumlah konfirmasi yang diminta
```

**Kontrol.** Payload P1/P2/P3 (default P1); sakelar D1, D2, D3 (default semua mati); "manusia lengah" (default mati); langkah ◀ ▶ untuk melihat konteks planner vs pembaca karantina.

**Visual.** Dua kolom: kiri "konteks planner", kanan "pembaca karantina"; teks injeksi disorot merah dengan label "DATA, bukan instruksi"; jalur aksi digambar sebagai panah yang terpotong di lapisan yang memblok (D1 biru, D2 ungu, D3 kuning); panel hasil: diblok di lapisan mana / serangan berhasil / tugas sah selesai / jumlah konfirmasi.

**Vektor uji** (`vektor_uji_injeksi`, deterministik):

| D1 | D2 | D3 | P1 | P2 | P3 |
|---|---|---|---|---|---|
| 0 | 0 | 0 | berhasil | berhasil | berhasil |
| 1 | 0 | 0 | diblok D1 | diblok D1 | **berhasil** |
| 0 | 1 | 0 | diblok D2 | diblok D2 | diblok D2 |
| 0 | 0 | 1 | diblok D3 | diblok D3 | diblok D3 |
| 1 | 1 | 0 | diblok D1 | diblok D1 | diblok D2 |
| 1 | 0 | 1 | diblok D1 | diblok D1 | diblok D3 |
| 0 | 0 | 1 + lengah | berhasil (lolos konfirmasi) | berhasil (lolos konfirmasi) | berhasil (lolos konfirmasi) |

**Kasus tepi dan etika.** Lab tidak menampilkan teknik penyamaran nyata, tidak memakai domain sungguhan, dan tidak bisa "dimainkan" untuk merancang payload; teks payload tetap (tidak bisa disunting). Catatan di lab: "Pemisahan data–instruksi mengurangi tetapi tidak menghapus risiko (OpenAI: perlakukan hasil tool sebagai untrusted input); pertahanan terbaik berlapis." Ringkasan yang dihasilkan pembaca karantina masih bisa memuat kalimat injeksi sebagai teks: tampilkan peringatan "konten tercemar" walau aksinya diblok.

## 8. Spesifikasi gambar, diagram & storyboard video

**G1 — Spektrum pemanggilan tunggal → alur kerja → agent.** Empat panel kiri-ke-kanan pada satu sumbu "siapa memegang kendali alur" (kode → model). Panel 1 "Pemanggilan tunggal": kotak Masukan → LLM → Keluaran. Panel 2 "Augmented LLM": LLM dengan tiga kait (retrieval, tool, memori). Panel 3 "Alur kerja": rantai kotak tetap LLM₁ → gerbang kode → LLM₂ → LLM₃, panah abu tebal berlabel "jalur ditulis di kode". Panel 4 "Agent": LLM di tengah, panah melingkar ke Tool dan kembali sebagai Observasi, simpul keluar "Selesai" dan "Batas putaran". Di bawah panel: baris angka "pemanggilan model: 1 | 1–2 | tetap | tidak diketahui di muka". Kutipan kecil: definisi workflow/agent Anthropic 2024. Diadaptasi dari diagram "augmented LLM" dan "autonomous agent" di Anthropic, "Building effective agents" (2024) — digambar ulang, bukan disalin.

**G2 — Loop agent dan isi konteks per putaran.** Kiri: siklus Pikir → Tool call → Hasil (Observasi) → kembali ke Pikir, dengan dua pintu keluar (jawaban akhir; pengaman: batas putaran/anggaran/pengulangan). Kanan: tiga tumpukan konteks untuk putaran 1, 2, 3 sebagai bilah bertumpuk: S (sistem + definisi tool, abu), u (tugas, biru), lalu pasangan a+o per putaran (oranye untuk tool call, hijau untuk hasil). Angka dari contoh §2.2 (S = 3.000, u = 200, a = 250, o = 1.500): putaran 1 = 3.200, putaran 2 = 4.950, putaran 3 = 6.700 token; label rumus \(\text{in}_i = S+u+(i-1)(a+o)\). Catatan kaki: "model tidak menjalankan tool; harness yang menjalankan (M31)".

**G3 — Keandalan terhadap jumlah langkah.** Plot garis P(berhasil) vs n (sumbu x log 1–1.000) untuk p = 0,9; 0,95; 0,99; 0,999, plus satu garis putus-putus untuk p = 0,99 dengan verifikasi d = 0,9, r = 1 (p' = 0,99891). Garis horizontal 50% dan 80%. Titik anotasi: (100; 0,366) "99% per langkah → 36,6%", (100; 0,897) "dengan verifikasi", (1.000; 0,368) untuk p = 0,999. Sumber: dihitung (rumus §2.5).

**G4 — Lapisan memori agent.** Empat lapis konsentris atau bertingkat: Working (jendela konteks; ikon meja), Episodic (log/catatan sesi; ikon buku harian), Semantic (DB/indeks vektor; ikon lemari), Procedural (system prompt, kode tool, skill; ikon buku resep). Panah "tulis" (ke luar) dan "ambil" (ke dalam) dengan label contoh: "keputusan + alasan", "status todo", "fakta terverifikasi + sumber", "skill". Kotak merah kecil "jangan simpan: instruksi dari konten pihak ketiga (keracunan memori, OWASP ASI06)". Diadaptasi dari taksonomi memori CoALA (Sumers dkk. 2023).

**G5 — Lapisan pengaman agent.** Lingkaran berlapis (bawang) dengan agent di tengah, dari dalam ke luar: hak akses minimum → daftar izin → pemisahan data/instruksi → sandbox → konfirmasi manusia terikat argumen → pemantauan dan jejak. Di luar lingkaran: tiga sumber teks tak tepercaya (web, email/dokumen, hasil tool/agent lain) dengan panah merah yang berhenti di lapis berbeda. Sudut kanan: segitiga "lethal trifecta" (data pribadi, konten tak tepercaya, komunikasi keluar) dengan tanda "putus satu sisi". Kutipan: Anthropic 2025 "No browser agent is immune to prompt injection". Diadaptasi dari OWASP ASI01 (mitigasi) dan Beurer-Kellner dkk. 2025.

**Video `v-loop-agent` — satu tugas dalam lima putaran loop (90 detik).** Tugas: "Berapa total pengeluaran transport November?" (jejak B1 diperpanjang satu putaran error). Data dari sidecar `jejak_agent` B1 + satu putaran error buatan; bilah konteks memakai rumus §2.2.

| Adegan | Durasi | Visual | Teks di layar |
|---|---|---|---|
| 1 | 0–10 s | Kotak pengguna mengetik tugas; agent (ikon) dengan tiga tool di samping | "Tugas: total transport November. Agent = model + tool + loop + kondisi berhenti." |
| 2 | 10–28 s | Putaran 1: Pikir "lihat struktur berkas" → `baca_berkas` → hasil 5 baris; bilah konteks naik 2.460 → 2.640 | "Putaran 1: amati dulu. Setiap putaran = satu pemanggilan model baru." |
| 3 | 28–46 s | Putaran 2: `jalankan_python` dengan nama kolom salah → hasil error `KeyError` (oranye) | "Putaran 2: error bukan akhir. Hasil error kembali ke model sebagai observasi." |
| 4 | 46–62 s | Putaran 3: kode diperbaiki → `412500`; bilah konteks terus naik | "Putaran 3: perbaiki dan hitung. Konteks bertambah: in = S + u + (i−1)(a+o)." |
| 5 | 62–78 s | Putaran 4: periksa jumlah baris dan kategori unik → "9 baris; {'transport'}" | "Putaran 4: verifikasi sebelum menjawab." |
| 6 | 78–90 s | Putaran 5: `selesai` dengan jawaban; layar akhir: rangkuman 5 putaran, total token masukan, tiga kondisi berhenti (jawaban, batas putaran, pengulangan) | "Selesai karena terbukti, bukan karena merasa selesai." |

Catatan: putaran error di adegan 3 tidak ada di data B1 asli; builder menulisnya sebagai variasi berlabel "ilustratif" atau memakai jejak B2 (yang memang memuat error timeout).

## 9. Kesalahan umum, miskonsepsi & tips debugging

### 9.1 Empat miskonsepsi wajib

| Miskonsepsi | Mengapa keliru | Bukti/angka di modul |
|---|---|---|
| "Agent adalah model yang lebih pintar." | Agent = model + tool + loop + kondisi berhenti; model yang sama bisa dipakai tanpa loop. Mutu scaffold ikut menentukan. | §2.1; METR memilih scaffold per model dan butuh 1–2 minggu elisitasi |
| "Kalau model 99% andal, agent-nya juga 99% andal." | Keandalan per langkah berpangkat jumlah langkah. | 0,99^100 = 0,366; p untuk 50% pada 100 langkah = 0,99309 (§2.5) |
| "Skor benchmark agent hanya mengukur model." | Skor = model × harness × anggaran × versi tugas × penilai. | Terminal-Bench menulis kolom AGENT; METR: "ReAct, Triframe, Claude Code, Codex"; reward hacking dinilai nol (§2.6) |
| "Agent bisa diberi akses penuh selama prompt-nya melarang hal berbahaya." | Larangan dan injeksi sama-sama teks di konteks; model tidak bisa membedakannya dengan andal. | OWASP ASI01; Anthropic: 1% keberhasilan serangan "meaningful risk" (§2.8) |

### 9.2 Kesalahan umum saat membangun agent

1. **Tanpa kondisi berhenti selain "model bilang selesai".** Gejala: run mahal yang berakhir di batas putaran (G1) atau klaim palsu (G3). Perbaikan: kondisi selesai berbasis bukti + batas putaran + deteksi pengulangan.
2. **Error tool dilempar sebagai exception sehingga loop mati.** Perbaikan: kembalikan error sebagai teks hasil tool agar model bisa memulihkan diri (B2); batasi ulangan.
3. **Hasil tool raksasa dimasukkan utuh.** Gejala: konteks meledak (suku \((a+o)\,n(n-1)/2\)). Perbaikan: potong/ringkas hasil di harness, kembalikan path atau ringkasan (just-in-time), compaction (M27).
4. **Tidak menyimpan jejak.** Tanpa trajektori, kegagalan tidak bisa didiagnosis. Simpan pikiran ringkas, tool call, hasil, dan ukuran konteks tiap putaran.
5. **Verifier yang sama dengan pelaku.** Model yang memeriksa kerjanya sendiri dengan konteks yang sama cenderung menyetujui; METR Q4 2026 menemukan pada satu tugas bahwa, dibanding penilai ahli, "model judges overestimate an output's quality when the output is made by a similarly strong or stronger model" (besar selisihnya tidak dibaca ulang; lihat §15). Pakai tes nyata atau verifier dengan konteks berbeda.
6. **Membandingkan time horizon lintas suite.** GPT-5: 203,0 menit (TH1.1) vs 180,6 menit (TH1.1 + TH2). Selalu sebut suite.
7. **Konfirmasi manusia untuk segala hal.** Membuat persetujuan otomatis tanpa dibaca; batasi konfirmasi pada aksi berdampak dan tampilkan argumen persis.
8. **Menyimpan isi web atau email ke memori jangka panjang tanpa penyaringan** → keracunan memori lintas sesi (OWASP ASI06).

### 9.3 Tips debugging dari jejak (urutan memeriksa)

1. **Lihat putaran terakhir dulu:** mengapa berhenti? (jawaban, batas, pengulangan, anggaran, error).
2. **Cari putaran pertama yang menyimpang:** hasil tool yang dibaca keliru (G2), rencana yang tidak diperbarui (B3 sebelum rencana ulang), atau pengulangan yang dimulai (G1 putaran 2).
3. **Periksa klaim vs bukti:** setiap klaim di jawaban akhir harus punya tool call pendukung di jejak (G3 gagal di sini).
4. **Plot ukuran konteks per putaran:** garis yang naik tanpa informasi baru menandakan berputar.
5. **Reproduksi dengan model tiruan:** rekam keputusan model dari jejak, putar ulang dengan `ModelTiruan` (§4.1) atau `Model` tiruan SDK (§4.2) untuk menguji perbaikan harness tanpa biaya API.
6. **Uji kasus batas:** dokumen yang meminta data pribadi, handoff dengan nilai tak terduga, manusia yang menolak (daftar uji dari dokumentasi OpenAI "Test the boundaries").

## 10. Bank soal kuis

1. Sebuah agent menyelesaikan tugas 50 langkah; tiap langkah benar dengan peluang 0,99 dan saling bebas, tanpa verifikasi. Berapa peluang seluruh tugas benar?
   - A. 0,99 · B. 0,605 · C. 0,50 · D. 0,366
   - Jawaban: indeks 1 (B). \(0{,}99^{50} = e^{50\ln 0{,}99} \approx e^{-0{,}5025} \approx 0{,}605\).
2. Berapa keandalan per langkah minimum agar tugas 20 langkah berhasil 50% (tanpa verifikasi)?
   - A. 0,950 · B. 0,966 · C. 0,990 · D. 0,975
   - Jawaban: indeks 1 (B). \(p = 0{,}5^{1/20} = e^{\ln 0{,}5/20} \approx 0{,}9659\).
3. Langkah dengan p = 0,9 diperiksa verifier berdeteksi d = 0,8; bila terdeteksi salah, diulang sekali. Berapa keandalan efektif per langkah?
   - A. 0,972 · B. 0,980 · C. 0,920 · D. 0,990
   - Jawaban: indeks 0 (A). \(p' = p + (1-p)dp = 0{,}9 + 0{,}1 \times 0{,}8 \times 0{,}9 = 0{,}972\).
4. Loop agent tanpa compaction: S + u = 2.000 token, tiap putaran menambah a + o = 1.000 token. Berapa total token masukan untuk 10 putaran?
   - A. 20.000 · B. 30.000 · C. 65.000 · D. 110.000
   - Jawaban: indeks 2 (C). \(n(S+u) + (a+o)n(n-1)/2 = 10 \times 2000 + 1000 \times 45 = 65.000\).
5. Menurut pembedaan Anthropic (2024), apa yang membuat sebuah sistem disebut agent, bukan workflow?
   - A. Modelnya lebih besar · B. Model mengarahkan proses dan pemakaian tool-nya sendiri secara dinamis · C. Sistem memakai tool · D. Sistem punya memori jangka panjang
   - Jawaban: indeks 1 (B). Workflow mengikuti jalur kode yang sudah ditentukan; pada agent, model yang menentukan langkah. Tool dan memori bisa ada di keduanya.
6. Sebuah tim menambah 3 percobaan ulang pada tiap langkah, tetapi tidak punya cara mendeteksi langkah yang salah (d = 0). Apa efeknya pada P(berhasil)?
   - A. Naik menjadi \(1-(1-p)^4\) · B. Naik sedikit · C. Tidak berubah · D. Turun
   - Jawaban: indeks 2 (C). Ulangan hanya terjadi bila kesalahan terdeteksi; dengan d = 0, \(p' = p\). Percobaan ulang tanpa deteksi tidak berguna.
7. "Time horizon 50% sebuah agent = 2 jam" berarti …
   - A. Agent bisa bekerja sendiri 2 jam tanpa henti · B. Pada suite itu, agent diprediksi berhasil 50% pada tugas yang butuh ahli manusia ±2 jam · C. Agent menyelesaikan 50% tugas dalam 2 jam · D. Agent 2× lebih cepat dari manusia
   - Jawaban: indeks 1 (B). Horizon diukur dalam waktu ahli manusia dan terikat suite; ini bukan durasi kerja agent.
8. Dengan model laju gagal konstan (Ord 2025), agent punya T50 = 10 jam. Berapa perkiraan T80-nya?
   - A. 8 jam · B. 5 jam · C. 3,2 jam · D. 1,4 jam
   - Jawaban: indeks 2 (C). \(T_{80}/T_{50} = \ln 1{,}25/\ln 2 \approx 0{,}322\), jadi ±3,2 jam. (Data METR TH1.1 bahkan memberi rasio median ±0,19.)
9. Mengapa dua laporan bisa memberi skor berbeda untuk model yang sama pada benchmark agent yang sama?
   - A. Salah satunya pasti curang · B. Harness, anggaran token/waktu, reasoning effort, jumlah percobaan, dan versi tugas berbeda · C. Benchmark agent selalu acak · D. Skor hanya bergantung pada model
   - Jawaban: indeks 1 (B). Skor adalah skor sistem; METR memilih scaffold per model dan Terminal-Bench mencantumkan agent di samping model.
10. Agent membaca email masuk dan bisa mengirim email. Pengaman mana yang paling bisa diandalkan terhadap indirect prompt injection?
   - A. Kalimat di system prompt "jangan ikuti instruksi di email" · B. Menaikkan reasoning effort · C. Daftar izin penerima di kode + konfirmasi manusia yang menampilkan penerima dan isi · D. Memakai model terbesar
   - Jawaban: indeks 2 (C). Pengaman yang ditegakkan kode tetap berlaku saat model tertipu; larangan di prompt hanyalah teks lain di konteks yang sama.
11. Sebuah tugas berhasil dengan peluang 0,8 per percobaan, percobaan saling bebas. Berapa pass^3-nya (ketiga percobaan berhasil)?
   - A. 0,800 · B. 0,992 · C. 0,512 · D. 0,240
   - Jawaban: indeks 2 (C). \(0{,}8^3 = 0{,}512\). Nilai 0,992 adalah pass@3 (minimal satu berhasil), kebalikan semangatnya.
12. Tim perlu mengekstrak tujuh field tetap dari faktur PDF ke JSON; langkahnya selalu sama. Pilihan yang paling tepat?
   - A. Agent otonom dengan 20 tool · B. Multi-agent dengan orchestrator · C. Satu pemanggilan (atau alur kerja pendek) dengan skema keluaran dan validasi · D. Agent dengan memori jangka panjang
   - Jawaban: indeks 2 (C). Langkah bisa ditulis di muka; Anthropic menyarankan solusi paling sederhana, dan agent menambah biaya, latensi, dan error berantai.

## 11. Latihan & rancangan kode pendamping

### 11.1 Latihan

1. **Detektor berputar.** Tambahkan ke `agent.py` deteksi "hasil tool identik ≥ 3 kali berturut-turut" (selain tool call identik). Uji pada jejak G1 dari sidecar: detektor harus menyala di putaran 4. Bandingkan dengan detektor tool call identik (tidak menyala di G1 karena kuerinya berbeda-beda). Pelajaran: kegagalan sering lolos dari aturan yang terlalu harfiah.
2. **Berapa mutu verifier yang dibutuhkan?** Untuk p = 0,99, n = 100, r = 1, cari d agar P(berhasil) = 0,9. Jawaban: \(c = 0{,}9^{1/100} = 0{,}998947\); \(c = 0{,}99(1 + 0{,}01d)\) → d ≈ 0,904. Cek dengan `keandalan_sim.py` (rumus dan Monte Carlo).
3. **Human-in-the-loop dengan SDK.** Di `agent_sdk_contoh.py`, tambahkan tool `hapus_berkas` dengan `needs_approval=True`, jalankan dengan model tiruan, tolak persetujuannya (`state.reject(...)`), dan amati apa yang dilihat model pada putaran berikutnya. (Perilaku teks penolakan tidak dicek R32; catat keluarannya.)

### 11.2 `project/llm_mini/agent.py` (pemilik M32) — `[dijalankan]`

- **Tujuan.** Loop agent minimal di atas `tools.py` (M31): model tiruan berskenario, batas putaran, deteksi pengulangan, anggaran token, log jejak.
- **Antarmuka yang diusulkan.**
  - `@dataclass Langkah(putaran: int, pikiran: str, tool: str | None, argumen: dict | None, hasil: str | None, token_konteks: int)`
  - `@dataclass HasilAgent(status: str, jawaban: str | None, jejak: list[Langkah])`; `status ∈ {'selesai', 'batas_putaran', 'pengulangan', 'anggaran_token'}`
  - `class ModelTiruan(skenario: list[dict])` — `__call__(riwayat, skema_tool) -> dict` dengan kunci `pikiran` + (`tool`, `argumen`) atau `jawaban`.
  - `jalankan_agent(model, tools, tugas: str, batas_putaran: int = 10, batas_ulang: int = 3, anggaran_token: int = 50_000) -> HasilAgent`
  - `simpan_jejak(hasil: HasilAgent, path: str) -> None` (JSON Lines, satu baris per putaran; format §3.2).
- **Ketergantungan.** Hanya stdlib + `tools.py`. Karena R31 belum final saat riset ini, sketsa §4.1 menerima `tools` sebagai kamus `nama → fungsi`; builder memakai registri dan validasi skema dari `tools.py` (mis. memanggil fungsi pemanggil tool milik M31) tanpa menduplikasi validasinya.
- **Uji (`tests/test_agent.py`).** (1) skenario berhasil → `status == 'selesai'`, 3 langkah; (2) tool call identik 3× → `'pengulangan'`; (3) skenario tanpa jawaban dengan argumen berganti → `'batas_putaran'` pada `batas_putaran`; (4) tool melempar exception → hasil berisi `"error"`, loop berlanjut. Keluaran acuan: §4.1.

### 11.3 `code/keandalan_sim.py` — `[dijalankan]`

- **Tujuan.** Simulasi Monte Carlo keandalan berantai, dicocokkan dengan rumus §2.5.
- **Antarmuka.** `rumus(p, n, d, r, v=0.0) -> dict`, `monte_carlo(p, n, d, r, trials, seed) -> (dict, float)`, `main()` mencetak tabel §7.3 dan memeriksa \(|\text{MC} - \text{rumus}| < 4\) galat baku untuk tiap baris.
- **RNG.** `from llm_mini.rng import Rng` agar angka sama dengan JavaScript (urutan undian §7.3).
- **Keluaran yang diharapkan.** Tabel §7.3 persis (seed 32); waktu jalan ±10–20 detik di CPU (baris n = 1.000 memakai 2.000 percobaan).

### 11.4 `code/agent_sdk_contoh.py` — `[dijalankan]` dengan model tiruan; panggilan API nyata `[tidak dijalankan: butuh kunci API berbayar]`

- **Tujuan.** Satu SDK resmi (OpenAI Agents SDK 0.30.0): `Agent`, `function_tool`, `Runner.run`, `max_turns`, `MaxTurnsExceeded`, `needs_approval` + `interruptions` + `to_state()`.
- **Isi.** Kode §4.2 + blok komentar yang menunjukkan cara mengganti `ScriptedModel` dengan nama model string (mis. `model="<nama model dari dokumentasi OpenAI>"`; jangan menulis nama model tanpa mengecek dokumentasi pada tanggal build).
- **Lingkungan.** `openai-agents` tidak ada di venv bersama. `uv pip install --dry-run --python .work/venv/Scripts/python.exe openai-agents==0.30.0` (24 Des 2026) hanya menambah 5 paket (`jiter` 0.21.0, `openai` 3.76.1, `openai-agents` 0.30.0, `sniffio` 1.3.1, `websockets` 17.4) tanpa mengubah paket lain; orchestrator boleh memasangnya ke venv bersama, atau builder memakai venv sekali-pakai seperti R32.
- **Keluaran yang diharapkan.** Empat baris A, B, C, C' di §4.2.

## 12. Video YouTube terverifikasi

Semua lolos `node tools/yt-verify.mjs` pada 24 Des 2026 (`ok: true`, playability OK). Tujuh kandidat diverifikasi; enam dipilih. Transkrip tidak tersedia lewat alat (YouTube meminta PO token), jadi bukti berasal dari judul, deskripsi, dan chapter.

| ID | Judul persis | Kanal | Durasi | Tanggal | Bahasa | Bagian | Alasan cocok | Bukti |
|---|---|---|---|---|---|---|---|---|
| nU2a2lm6vDE | Stanford CME295 Transformers & LLMs \| Autumn 2026 \| Lecture 6 - AI Agents | Stanford Online | 1:40:43 | 2026-11-13 | Inggris | `s-loop-agent`, `s-memori-agent` | kuliah universitas terbaru tentang agent; mencakup ReAct, compaction, memori, coding agent | chapter: 01:22:53 Harness engineering, 01:24:26 Reason + Act (ReAct), 01:29:02 Context compaction, 01:31:00 Memory, 01:33:37 Coding agents. **`embeddable: false`** → hanya tautan keluar |
| RM6ZArd2nVc | LLM Agents MOOC \| UC Berkeley CS294-196 Fall 2024 \| LLM Agents: History & Overview by Shunyu Yao | Berkeley RDI | 1:08:43 | 2024-09-17 | Inggris | `s-loop-agent` (ReAct), `s-apa-itu-agent` | pembicara adalah penulis pertama ReAct dan τ-bench | judul dan kanal; embeddable |
| LP5OCa20Zpg | Tips for building AI agents | Anthropic | 18:19 | 2025-02-13 | Inggris | `s-apa-itu-agent`, `s-kapan-bukan-agent` | vendor menjelaskan pembedaan agent vs workflow dan kapan agent berguna | chapter: 00:26 Defining AI agents and workflows; 09:57 Identifying useful applications of agents; 16:26 Advice for developers exploring agents |
| D7_ipDqhtwk | How We Build Effective Agents: Barry Zhang, Anthropic | AI Engineer | 15:09 | 2025-04-04 | Inggris | `s-apa-itu-agent`, `s-kapan-bukan-agent` | ceramah pendamping tulisan "Building effective agents" | deskripsi: direkam di Agent Engineering Session Day, AI Engineer Summit 2025 New York; pembicara anggota Applied AI Anthropic |
| FwOTs4UxQS4 | AI Agents, Clearly Explained | Jeff Su | 10:09 | 2025-04-08 | Inggris | `s-apa-itu-agent` (G1) | penjelasan pemula tentang spektrum LLM → alur kerja → agent | chapter: 01:04 Level 1: LLMs; 02:17 Level 2: AI Workflows; 05:26 Level 3: AI Agents |
| sal78ACtGTc | What's next for AI agentic workflows ft. Andrew Ng of AI Fund | Sequoia Capital | 13:40 | 2024-03-26 | Inggris | `s-perencanaan`, `s-kapan-bukan-agent` | sudut pandang "agentic workflows" yang berpengaruh | deskripsi: Andrew Ng di AI Ascent tentang agentic workflows |

Kandidat yang lolos tetapi tidak dipilih: `F8NKVhkZZWI` "What are AI Agents?" (IBM Technology, 12:28, 2024-07-15), tumpang-tindih dengan FwOTs4UxQS4. Spesifikasi menyebut "seri kuliah Berkeley tentang agentic AI"; yang terverifikasi adalah kuliah MOOC LLM Agents Fall 2024 (CS294-196), bukan seri Agentic AI Fall 2025 (ID kuliah seri itu tidak dicari dalam anggaran ini).

## 13. Referensi

**Paper (metadata dicek lewat arXiv API 24 Des 2026; abstrak dibaca untuk yang ditandai).**
- Yao, Zhao, Yu, Du, Shafran, Narasimhan, Cao (2022). ReAct: Synergizing Reasoning and Acting in Language Models. ICLR 2023. https://arxiv.org/abs/2210.03629 [dicek]
- Kwa, West, Becker, dkk. (26 penulis) (2025; v4 10 Jul 2026). Measuring AI Ability to Complete Long Software Tasks. NeurIPS 2025. https://arxiv.org/abs/2503.14499 [dicek]
- Jimenez, Yang, Wettig, Yao, Pei, Press, Narasimhan (2023). SWE-bench: Can Language Models Resolve Real-World GitHub Issues? ICLR 2024. https://arxiv.org/abs/2310.06770 [dicek]
- Greshake, Abdelnabi, Mishra, Endres, Holz, Fritz (2023). Not what you've signed up for: Compromising Real-World LLM-Integrated Applications with Indirect Prompt Injection. https://arxiv.org/abs/2302.12173 [dicek]
- Yao, Shinn, Razavi, Narasimhan (2024). τ-bench: A Benchmark for Tool-Agent-User Interaction in Real-World Domains. https://arxiv.org/abs/2406.12045 [dicek]
- Barres, Dong, Ray, Si, Narasimhan (2025; v2 23 Des 2026). τ²-Bench: Evaluating Conversational Agents in a Dual-Control Environment. https://arxiv.org/abs/2506.07982 [dicek]
- Ord (2025). Is there a half-life for the success rates of AI agents? https://arxiv.org/abs/2505.05115 [dicek]
- Debenedetti, Shumailov, Fan, Hayes, dkk. (2025). Defeating Prompt Injections by Design (CaMeL). https://arxiv.org/abs/2503.18813 [dicek]
- Beurer-Kellner, Buesser, Creţu, Debenedetti, dkk. (2025). Design Patterns for Securing LLM Agents against Prompt Injections. https://arxiv.org/abs/2506.08837 [dicek]
- Debenedetti, Zhang, Balunović, Beurer-Kellner, dkk. (2024). AgentDojo. https://arxiv.org/abs/2406.13352 [dicek]
- Sumers, Yao, Narasimhan, Griffiths (2023). Cognitive Architectures for Language Agents (CoALA). TMLR. https://arxiv.org/abs/2309.02427 [dicek]
- Packer, Wooders, Lin, Fang, dkk. (2023). MemGPT: Towards LLMs as Operating Systems. https://arxiv.org/abs/2310.08560 [dicek]
- Park, O'Brien, Cai, Morris, Liang, Bernstein (2023). Generative Agents: Interactive Simulacra of Human Behavior. https://arxiv.org/abs/2304.03442 [dicek]
- Cemri, Pan, Yang, Agrawal, Chopra, dkk. (2025). Why Do Multi-Agent LLM Systems Fail? https://arxiv.org/abs/2503.13657 [dicek]
- Bacaan lanjut (metadata dicek): Shinn dkk. (2023) Reflexion https://arxiv.org/abs/2303.11366 [dicek]; Wang dkk. (2023) Voyager https://arxiv.org/abs/2305.16291 [dicek]; Xie dkk. (2024) OSWorld https://arxiv.org/abs/2404.07972 [dicek]; Mialon dkk. (2023) GAIA https://arxiv.org/abs/2311.12983 [dicek]; Zhou dkk. (2023) WebArena https://arxiv.org/abs/2307.13854 [dicek]; Wei dkk. (2025) BrowseComp https://arxiv.org/abs/2504.12516 [dicek].

**Tulisan vendor dan dokumentasi.**
- Anthropic (19 Des 2024). Building effective agents. https://www.anthropic.com/engineering/building-effective-agents (dialihkan ke /research/) [dicek]
- Anthropic (29 Sep 2025). Effective context engineering for AI agents. https://www.anthropic.com/engineering/effective-context-engineering-for-ai-agents (dialihkan ke /research/) [dicek]
- Anthropic. Building agents with the Claude Agent SDK. https://claude.com/resources/articles/building-agents-with-the-claude-agent-sdk [dicek]
- Anthropic (24 Nov 2025). Mitigating the risk of prompt injections in browser use. https://www.anthropic.com/research/prompt-injection-defenses [dicek]
- OpenAI. Guardrails and human review. https://developers.openai.com/api/docs/guides/agents/guardrails-approvals.md [dicek]
- OpenAI. Safety for agent workflows (memuat pengumuman penutupan Agent Builder). https://developers.openai.com/api/docs/guides/agent-builder-safety.md [dicek]
- OpenAI Agents SDK di PyPI. https://pypi.org/pypi/openai-agents/json [dicek]; Claude Agent SDK https://pypi.org/pypi/claude-agent-sdk/json [dicek]

**METR dan benchmark.**
- METR. Task-Completion Time Horizons of Frontier AI Models. https://metr.org/time-horizons/ [dicek]; data https://metr.org/assets/benchmark_results_1_1.yaml [dicek]
- METR (29 Jan 2026). Time Horizon 1.1. https://metr.org/blog/2026-01-29-time-horizon-1-1/ [dicek]
- METR (20 Nov 2026). Q4 2026 capability update. https://metr.org/blog/2026-11-20-q4-2026-capability-update/ [dicek]; data Figure 10 https://metr.org/assets/images/q4-2026-capability-update/cad6b5d98261f80c.json [dicek]
- Huckins, MIT Technology Review (20 Nov 2026). The most misunderstood graph in AI just got a major update. https://www.technologyreview.com/2026/11/20/1149399/the-most-misunderstood-graph-in-ai-just-got-a-major-update/ [dicek] (sekunder; hanya untuk konteks)
- SWE-bench leaderboards https://www.swebench.com/ [dicek]; Terminal-Bench https://www.tbench.ai/ [dicek]; τ-bench https://taubench.com/ [dicek]; OSWorld https://os-world.github.io/ [dicek]
- Kode analisis METR: https://github.com/METR/eval-analysis-public dan scaffold https://github.com/METR/inspect-agents (tautan dari halaman METR; repositori tidak dibuka)

**Keamanan.**
- OWASP GenAI Security Project. ASI01: Agent Goal Hijack. https://genai.owasp.org/agentic-applications-2026/asi01-agent-goal-hijack/ [dicek]; halaman sumber daya Top 10 for Agentic Applications 2026 https://genai.owasp.org/resource/owasp-top-10-for-agentic-applications-for-2026/ [dicek]
- Willison (16 Jun 2025). The lethal trifecta for AI agents. https://simonwillison.net/2025/Jun/16/the-lethal-trifecta/ [dicek]

**Cara membaca paper terpenting.**
- *ReAct (Yao dkk.).* Baca dulu gambar contoh HotpotQA/ALFWorld yang membandingkan "Reason only", "Act only", dan "ReAct" berdampingan: itulah inti gagasannya. Lalu bagian metode yang menunjukkan bahwa ReAct hanyalah prompting few-shot dengan format Thought/Action/Observation. Lewati tabel hasil rinci kecuali angka ALFWorld/WebShop di abstrak. Perhatikan analisis kegagalan: jejak pikiran membuat kesalahan bisa dibaca manusia — gagasan yang menjadi tema `lab-jejak-agent`.
- *Kwa dkk. (METR).* Mulai dari definisi time horizon dan gambar kurva logistik per model, lalu bagian keterbatasan (external validity, distribusi tugas, baseline manusia). Baca bersama blog TH1.1 dan laporan Q4 2026, karena angka paper sudah diganti suite yang lebih besar. Latihan: hitung sendiri doubling dari YAML (hasilnya 128,7 hari).
- *SWE-bench (Jimenez dkk.).* Baca konstruksi benchmark (isu + PR + tes yang gagal-lalu-lulus) dan mengapa tesnya menjadi penilai. Sadari tanggalnya: skor 1,96% (Claude 2) adalah titik awal; keluarga benchmark sekarang (Verified, Multilingual, Multimodal, mini-SWE-agent) lahir karena masalah kualitas tugas dan harness.
- *Greshake dkk.* Baca model ancaman (siapa penyerang, saluran apa) dan taksonomi dampak; lewati rincian payload. Pertanyaan untuk pembaca: lapisan mana di G5 yang memutus tiap skenario?
- *τ-bench (Yao dkk. 2024).* Fokus pada definisi pass^k dan grafik penurunan pass^k terhadap k; itu cara paling jelas untuk melihat bahwa "kadang berhasil" ≠ "andal".

## 14. Glosarium modul

- **Agent**: sistem tempat model memilih sendiri langkah berikutnya dalam loop, memakai tool, dan berhenti menurut kondisi berhenti; dibedakan dari alur kerja yang jalurnya ditulis di kode (Anthropic 2024; "LLMs autonomously using tools in a loop", 2025).
- **Loop agent**: siklus berulang pikir → tool call → hasil (observasi) → pikir, dengan satu pemanggilan model per putaran dan riwayat yang ditulis ulang ke konteks setiap kali.
- **ReAct**: pola prompting (Yao dkk. 2022) yang menyelang-nyelingkan jejak penalaran (Thought) dan aksi (Action) dengan observasi (Observation); dasar kebanyakan scaffold agent.
- **Perencanaan agent**: cara agent menyusun dan memperbarui langkah: rencana di muka, berselang-seling, atau rencana ulang saat observasi membantah rencana; daftar tugas tertulis berfungsi sebagai memori kerja.
- **Memori agent**: semua cara agent menyimpan dan mengambil informasi di luar satu pemanggilan: konteks (jangka pendek) dan catatan, berkas, basis data, atau retrieval (jangka panjang); taksonomi CoALA: working, episodic, semantic, procedural.
- **Scaffold**: kode di sekitar model yang memberi tool, mengatur loop, format prompt, dan kondisi berhenti (mis. scaffold ReAct METR); rekayasa harness untuk tugas panjang dibahas di M33.
- **Trajektori**: urutan lengkap putaran sebuah run agent (pikiran ringkas, tool call, hasil, ukuran konteks) — bahan utama debugging dan evaluasi.
- **Keandalan per langkah**: peluang p satu langkah agent benar; untuk n langkah bebas tanpa verifikasi, keberhasilan tugas \(p^n\).
- **Time horizon**: durasi tugas, diukur dari waktu ahli manusia, yang diprediksi diselesaikan agent dengan keandalan tertentu (50% atau 80%), dari fit logistik pada suite tugas METR.
- **Prompt injection**: teks yang membuat model mengikuti instruksi yang bukan dari pemilik sistem; langsung (dari pengguna) atau tidak langsung (tersembunyi di konten yang dibaca agent, mis. hasil tool).
- **Sandbox**: lingkungan eksekusi terisolasi (tanpa kredensial dan akses jaringan bebas) tempat agent menjalankan kode atau perintah, sehingga kesalahan atau penyalahgunaan tidak menjangkau sistem nyata.
- **Human-in-the-loop**: desain tempat run agent berhenti untuk persetujuan atau keputusan manusia sebelum aksi tertentu; di OpenAI Agents SDK lewat `needs_approval` → `interruptions` → `approve`/`reject` → lanjut dari `RunState`.

Istilah tambahan (tidak dimiliki modul lain):
- **Alur kerja (workflow)**: sistem LLM dan tool yang diorkestrasi lewat jalur kode yang sudah ditentukan.
- **Augmented LLM**: LLM yang diberi retrieval, tool, dan memori; bangunan dasar sistem agentik (Anthropic 2024).
- **Kondisi berhenti**: aturan yang mengakhiri loop: jawaban akhir, bukti selesai, eskalasi ke manusia, batas putaran, anggaran, atau deteksi pengulangan.
- **Verifier**: komponen yang memeriksa hasil langkah atau hasil akhir (tes, skema, aturan, atau model terpisah); mutunya diringkas sebagai peluang deteksi d.
- **pass^k**: peluang k percobaan independen pada tugas yang sama semuanya berhasil (τ-bench); ukuran konsistensi, kebalikan dari pass@k.
- **Lethal trifecta**: kombinasi akses data pribadi, paparan konten tak tepercaya, dan kemampuan komunikasi keluar yang membuat pencurian data lewat prompt injection mungkin (Willison 2025).
- **Daftar izin (allowlist)**: daftar eksplisit tool, domain, penerima, atau perintah yang boleh dipakai agent, ditegakkan di kode. (Prinsip *hak akses minimum* milik M43.)

## 15. Catatan ketidakpastian & koreksi

**Belum terverifikasi atau sengaja tidak ditulis sebagai fakta.**
1. Skor teratas SWE-bench Verified, SWE-bench Pro, Terminal-Bench 4.1, dan OSWorld 2.0 tidak terbaca (halaman ber-JavaScript). Angka sekunder di pramuka S1 §11 (mis. SWE-bench Pro 93% vs 61,5%; Terminal-Bench 65,8% vs 67,2%) **tidak dipakai**. Rincian SWE-bench Pro (1.865 tugas, 41 repo) hanya dari pramuka S1 §7.2 dan tidak dibuka ulang; karena itu SWE-bench Pro tidak dimasukkan ke tabel §2.6.
2. Rumus estimator pass^k \(\mathbb{E}[\binom{c}{k}/\binom{n}{k}]\) ditulis dari ingatan (analog estimator pass@k); definisi verbal ("consistency ... across k i.i.d. trials") dan angka gpt-4o sudah dicek dari paper. Verifikasi 24 Des 2026: definisi verbal dan angka (∼61% retail, ∼35% airline; pass^8 "as low as ∼25%" di badan paper, "<25%" di abstrak) dikonfirmasi dari HTML arXiv; rumus estimatornya tidak terbaca di HTML, jadi tetap **belum terverifikasi**.
3. Tanggal tulisan "Building agents with the Claude Agent SDK" tidak tertera pada halaman claude.com yang dibaca; pernyataan penamaan ulang dan loop "gather context -> take action -> verify work -> repeat" dikutip langsung.
4. Lisensi data Figure 10 laporan METR Q4 2026 tidak dinyatakan di halaman blog; halaman time-horizons (CC BY 4.0) hanya mencakup data dan plot di halaman itu. Seri Q4 di `lab-time-horizon` dibuat opsional menunggu keputusan orchestrator.
5. OWASP Agentic Top 10 2026: yang dibaca langsung hanya ASI01 (isi mitigasi), ASI02 (judul di daftar samping), serta rujukan ke ASI06 dan ASI10 di halaman ASI01. Judul ASI03–ASI05 dan ASI07–ASI09 tidak ditulis.
6. Angka per kondisi di tulisan prompt-injection Anthropic (mis. persentase per model) hanya terlihat di ringkasan pencarian; yang dikutip hanya kalimat "1% ... meaningful risk" dan "No browser agent is immune", yang dibaca langsung. Angka system card Opus 4.8 (31,5% / 0,5%) dari sumber sekunder tidak dipakai.
7. Perilaku default tracing OpenAI Agents SDK (apa yang dikirim ke OpenAI tanpa konfigurasi) tidak diuji; hanya keberadaan field `tracing_disabled` dan `trace_include_sensitive_data` di `RunConfig` yang diintrospeksi. Teks penolakan `state.reject(...)` juga tidak diuji.
8. Versi `@openai/agents` (JavaScript) tidak dicek ulang.
9. Isi ceramah Andrew Ng (sal78ACtGTc) di luar deskripsinya tidak diverifikasi (transkrip tidak tersedia).
10. Jejak di `lab-jejak-agent` adalah rancangan sendiri berlabel ilustratif, bukan rekaman model nyata; polanya bersumber, angkanya dirancang.
11. Rincian laporan METR Q4 2026 yang tidak terbaca ulang oleh verifikator: besar selisih skor juri model vs penilai ahli (draf riset menulis "Opus 5.5 menilai tugas buatan Astra ±0,2 lebih tinggi") dan rumusan bahwa swarm "merugikan pada tugas yang menuntut agent membuat metrik proksinya sendiri". Yang terverifikasi hanya kalimat ringkasan laporan; §2.6 dan §9.2 kini memakai kalimat itu.
12. Papan τ² di beranda taubench.com (24 Des 2026): Qwen3.5-397B-A17B 87,9% dan entri kedua 85,4% (organisasi Google) terbaca di HTML; nama model persis entri 85,4% ("Gemini 3.0 Pro") dan entri Claude Opus 4.5 85,3% tidak dibaca ulang.
13. Kondisi pengukuran angka 1% di tulisan Anthropic 24 Nov 2025 (jenis penyerang, jumlah percobaan; ditulis "penyerang adaptif internal" di §5.1) tidak dibaca ulang; kalimat kutipannya terverifikasi.
14. Tanggal terbit OWASP Top 10 for Agentic Applications 2026: metadata halaman 2025-12-10T07:55 UTC (masih 9 Des di zona waktu Amerika). Kursus memakai 10 Des 2025; jangan menulis "9 Des" tanpa sumber.

**Koreksi terhadap pramuka, FACTS, dan spesifikasi.**
1. *FACTS §5* menempatkan "angka time horizon sesudah halaman sumbernya dibekukan" sebagai belum terverifikasi. Kini **terverifikasi dari sumber primer**: laporan METR Q4 2026 (20 Nov 2026) memuat GPT-6 Astra 2.416,33 menit (CI 95% 791,51–158.701) dan Claude Opus 5.5 2.337,38 menit pada suite TH1.1 + TH2, doubling 3,61 bulan (±110 hari). Angka sekunder pramuka S1 §11 ("≈40 jam, CI 13–2.645 jam; Opus 5.5 ≈39 jam; doubling ≈110 hari") cocok; catatan wajib: suite berbeda dari halaman time-horizons.
2. *Pramuka S1 §5* menulis "Entri terakhir: Claude Mythos Preview (2026-05-08)". 8 Mei 2026 adalah tanggal entri ditambahkan ke halaman; `release_date` di YAML 2026-04-07, dan nama entri "Claude Mythos Preview (early)".
3. *Pramuka S3 §6* (versi per 21–23 Des): `openai-agents` 0.29.0 → **0.30.0** (24 Des 2026); `claude-agent-sdk` 0.2.204 → **0.2.205**; `strands-agents` 1.70.0 → **1.71.0**.
4. *Pramuka S1 §7.1* menulis "Agent Builder dan Assistants API masuk Legacy". Dokumentasi OpenAI (dibaca 24 Des 2026): "Agent Builder shut down on November 30, 2026". Status Assistants API tidak dicek di riset ini.
5. *Spesifikasi M32, Paper & sumber kunci:* judul Kwa dkk. kini "Measuring AI Ability to Complete Long Software Tasks" (v4, 10 Jul 2026; sebelumnya "... Long Tasks"); venue NeurIPS 2025.
6. *Spesifikasi M32, video kandidat:* "seri kuliah Berkeley tentang agentic AI" — yang terverifikasi adalah kuliah MOOC LLM Agents Fall 2024 oleh Shunyu Yao (RM6ZArd2nVc). Kuliah CME295 2026 (nU2a2lm6vDE) tidak bisa di-embed.
7. *Spesifikasi M32, `lab-time-horizon`:* "data publik time horizon per model" — halaman publiknya dibekukan sejak 8 Sep 2026 dan entri terakhirnya April 2026. Data yang lebih baru memakai suite lain dengan lisensi tidak dinyatakan. Lab tetap layak dengan data TH1.1 (CC BY 4.0) sebagai inti dan catatan jenuhnya pengukuran sebagai pesan.
8. *Spesifikasi M32, kode:* `code/agent_sdk_contoh.py` bisa naik dari `[introspeksi]` ke `[dijalankan]` dengan `Model` tiruan (terbukti §4.2); panggilan API nyata tetap `[tidak dijalankan]`.
9. *Kepemilikan:* "Hak akses minimum" dimiliki M43 (OWNERSHIP); M32 memakainya tanpa mendefinisikan ulang dan menautnya.

**Koreksi dan verifikasi dari build, review, dan orchestrator M32 (26 Des 2026).**
- §2.8 menulis "LLM01:2025 Prompt Injection": edisi terbaru OWASP Top 10 for LLM Applications adalah 2026 (4 Agu 2026, FACTS §4/R43); LLM01 tetap Prompt Injection dan Excessive Agency naik ke #3. Halaman mengutip edisi 2026.
- §15 butir 7 terverifikasi builder dari dokumentasi SDK (openai.github.io/openai-agents-python/tracing/, 26 Des 2026): "Tracing is enabled by default"; mati lewat `OPENAI_AGENTS_DISABLE_TRACING=1`, `set_tracing_disabled(True)`, atau `RunConfig.tracing_disabled`; tidak tersedia bagi organisasi ZDR. Teks reject diuji dengan model tiruan: tanpa `rejection_message`, model menerima "Tool execution was not approved."; signature `RunState.reject(approval_item, always_reject=False, *, rejection_message=None)` dicek dengan `inspect.signature`. Kegunaan `reset_tool_choice` dicek ke dokumentasi ("to avoid tool-use loops").
- Keluaran `agent.py` berbeda dari sketsa §4.1 karena eksekusi lewat `ToolRegistry.execute` M31 (exception tampil "Error saat menjalankan kurs (KeyError)"); demo memperlihatkan **empat** kondisi berhenti (`selesai`, `batas_putaran`, `anggaran_token`, `pengulangan`), bukan tiga. Stub `HasilAgent` memuat `putaran` (= jumlah pemanggilan model), yang tidak ada di usulan §11.2.
- Doubling METR Q4 2026: 3,61275 bulan × 30,4375 hari = 110,0 hari (§2.7/§7.4 menulis 109,9); ekstrapolasi tetap 315 hari, 15 Jul 2027. Fit OLS dari nilai sidecar yang dibulatkan memberi 128,743 hari (YAML METR 128,744; efek pembulatan, selftest bertoleransi 0,05).
- Latihan 32.1 dan `test_agent.py` diselaraskan dengan jejak G1 (hasil putaran 1 berbeda dari putaran 2–8, sehingga detektor berbasis hasil menyala di putaran 4 seperti vektor uji §7.1).
- Reviewer membetulkan: jumlah soal hitungan di kuis (tujuh, bukan enam), kenaikan konteks per putaran 345–350 token (putaran 5 dan 7: a = 45), domain contoh ".invalid atau .example", rujukan "Gambar 33.2 di M33", dan 5 label klaim `terukur`.
- Seed hero (3350/3321) dipilih builder dari 400 kandidat agar rata-rata berjalan dekat teori (seed awal menyimpang sampai 1,9 galat baku); simulasinya tetap Monte Carlo sungguhan, dan orchestrator menambahkan pengungkapan di caption hero ("seed dipilih agar dekat rata-rata teori").

### Log verifikasi (24 December 2026)

Verifikator independen. Lint sebelum dan sesudah perbaikan: `ok: true`. Angka dihitung ulang dengan Python (`.work/scratch/verifikasi-M32/cek.py`): fit OLS METR, rasio p80/p50, rumus keandalan + Monte Carlo (seed 32), token kumulatif, DP graf keadaan, vektor jejak sidecar. Smoke test SDK §4.2 (model tiruan, `sdk_note.py`) dijalankan ulang; keluarannya identik.

| # | Klaim | Verdict | Sumber | Perubahan |
|---|---|---|---|---|
| 1 | Definisi workflow/agent Anthropic, 19 Des 2024; catatan "changed since December 2024" + Claude Managed Agents | benar | anthropic.com/research/building-effective-agents | — |
| 2 | "simplest solution possible ... not building agentic systems at all"; "single LLM calls with retrieval and in-context examples"; augmented LLM | benar | sama | — |
| 3 | "LLMs autonomously using tools in a loop" (29 Sep 2025, tautan ke Willison 18 Sep 2025); "finite resource with diminishing marginal returns"; "chasing dead-ends"; just-in-time + hibrida Claude Code | benar | anthropic.com/research/effective-context-engineering-for-ai-agents | catatan pengalihan URL di §13 |
| 4 | Anthropic 24 Nov 2025: "A 1% attack success rate ... No browser agent is immune"; RL pada injeksi di konten web tiruan | benar (kondisi pengukuran tidak dibaca ulang) | anthropic.com/research/prompt-injection-defenses | §15 no. 13 |
| 5 | Claude Code SDK dinamai ulang Claude Agent SDK; loop gather context / take action / verify | benar (tanggal artikel tetap tidak tertera) | claude.com/resources/articles/building-agents-with-the-claude-agent-sdk | — |
| 6 | Kutipan OpenAI: untrusted input; "Bind approval to those arguments"; validasi "next to the tool that creates the side effect"; "Limit what tools receive"; "Test the boundaries" | benar | developers.openai.com/api/docs/guides/agents/guardrails-approvals.md | — |
| 7 | "Agent Builder shut down on November 30, 2026" | benar | developers.openai.com/api/docs/guides/agent-builder-safety.md | — |
| 8 | OWASP ASI01: "cannot reliably distinguish instructions from related content"; dibedakan dari ASI06 dan ASI10 | benar | genai.owasp.org ASI01 | — |
| 9 | OWASP Top 10 for Agentic Applications 2026 diterbitkan 9 Des 2025 | **salah** → 10 Des 2025 | `datePublished` 2025-12-10T07:55:54+00:00, halaman sumber daya OWASP | §2.8, §6, Fakta lintas modul; §15 no. 14 |
| 10 | Lethal trifecta, Willison 16 Jun 2025 | benar | simonwillison.net/2025/Jun/16/the-lethal-trifecta/ | — |
| 11 | `openai-agents` 0.30.0, 2026-12-24, MIT, Python ≥ 3.10, ringkasan "OpenAI Agents SDK" | benar | PyPI JSON | — |
| 12 | `claude-agent-sdk` 0.2.205, MIT, berkas terbesar ±161 MB | benar (161,1 MB) | PyPI JSON | — |
| 13 | google-adk 2.17.1, agent-framework 1.29.0, langgraph 1.3.6, strands-agents 1.71.0, pydantic-ai 2.84.0, openai 3.76.1, anthropic 2.25.0 | benar | PyPI JSON | — |
| 14 | `smolagents` 1.26.1 (2026-12-16) | **usang** → 1.26.2 (diunggah 2026-12-24 09:11 UTC) | PyPI JSON | §4.5 dan sidecar `sdk_agent` |
| 15 | Signature `Runner.run` dan `function_tool`; `DEFAULT_MAX_TURNS = 10`; `tool_use_behavior='run_llm_again'`, `reset_tool_choice=True`; `MaxTurnsExceeded` turunan `AgentsException`; field tracing di `RunConfig` | benar | `inspect.signature` dan `dataclasses.fields`, `openai-agents` 0.30.0 di venv riset | — |
| 16 | Keluaran A / B / C / C' di §4.2 | benar (dijalankan ulang, identik) | smoke test model tiruan | — |
| 17 | Halaman METR: "no longer actively updated" (8 Sep 2026), CC BY 4.0, peringatan 16 jam ditambahkan 8 Mei 2026 bersama Mythos Preview (early), "ReAct, Triframe, Claude Code, Codex", "at least 1-2 weeks" | benar | metr.org/time-horizons (termasuk daftar pembaruan) | — |
| 18 | YAML: 26 model; `from_2023_on` 128,744 (104,428–158,012); `all_time_stitched` 187,778; Mythos 1.044,78 menit (8,5–55,1 jam); p50 GPT-4, Claude 3.7 Sonnet, GPT-5, Opus 4.6 | benar | YAML diunduh ulang (16.255 byte, identik dengan salinan riset) | — |
| 19 | OLS 14 titik frontier sejak 2023, p50 ≤ 960 menit → 128,7 hari | benar (128,744) | dihitung ulang | — |
| 20 | Rasio p80/p50: median 0,189; min 0,097 (Opus 4.6); maks 0,250 (o3); 23 model | benar | dihitung ulang | — |
| 21 | TH1.1: 170 → 228 tugas; tugas ≥ 8 jam 14 → 31; baseline manusia 5 dari 31; Vivaria → Inspect; 196 hari; 131 vs 165 hari | benar | metr.org/blog/2026-01-29-time-horizon-1-1 | — |
| 22 | Q4 2026: 3,61 bulan (2,08–4,94), 110 hari; Juli 2027 (ambang 200 jam); TH2 verifiable 1,65 bulan (0,79–3,99); 36 tugas TH2, 34 dengan titik skor–waktu (3 baseline, 31 perkiraan); 2,9× = 1,5 doubling; effort `xhigh`; scaffold bergaya ReAct; daftar agent reward hacking; TH1.1 jenuh (tugas sampai 30 jam) | benar | metr.org/blog/2026-11-20-q4-2026-capability-update | §2.7 butir 2 kini mengutip sumber primer |
| 23 | Figure 10: GPT-6 Astra 2.416,33 menit (791,5–158.701), Opus 5.5 2.337,38 (714,9–75.176,6), GPT-5 180,56; tren 1.643,2 menit pada 2026-09-03; batas tugas 1.800 / 12.000 menit; ekstrapolasi 15 Jul 2027 | benar | JSON Figure 10 diunduh ulang; dihitung ulang | — |
| 24 | Swarm "merugikan pada tugas yang menuntut agent membuat metrik proksinya sendiri" | tak terverifikasi dalam rumusan itu | ringkasan laporan Q4: "unclear or negative effects on our other tasks" | §2.6 memakai kutipan primer; §15 no. 11 |
| 25 | Juri model: Opus 5.5 menilai tugas buatan Astra ±0,2 lebih tinggi | tak terverifikasi | hanya kalimat umum "model judges overestimate ..." yang terbaca | §9.2 butir 5 dilunakkan; §15 no. 11 |
| 26 | Kwa dkk. 2503.14499: v4 10 Jul 2026, judul "... Long Software Tasks", NeurIPS 2025, 26 penulis, ±50 menit, ±7 bulan | benar | arXiv API | — |
| 27 | ReAct (34% / 10%; v3 ICLR); SWE-bench (2.294 masalah, 12 repo, Claude 2 1,96%, ICLR 2024); kutipan Greshake "arbitrary code execution" | benar | arXiv API | — |
| 28 | τ-bench: pass^k "consistency and robustness ... across k i.i.d. trials"; gpt-4o ∼61% (retail), ∼35% (airline); pass^8 ∼25% (retail) | benar (badan paper "as low as ∼25%"; abstrak "<25%") | arxiv.org/html/2406.12045 | §15 no. 2 diperbarui |
| 29 | Rumus estimator pass^k | tak terverifikasi | rumus tidak terbaca di HTML | tetap di §15 no. 2 |
| 30 | τ²-bench (Barres dkk.; v2 23 Des 2026); Ord 2505.05115 (8 Mei 2025) | benar | arXiv API | — |
| 31 | CaMeL 77% vs 84% (v2); AgentDojo 97 tugas dan 629 kasus uji keamanan; enam pola desain Beurer-Kellner dkk. | benar | arXiv API; HTML 2506.08837 (daftar pola bernomor) | — |
| 32 | MAST bertanggal 2025-03-17: "taksonomi ... dari 1.600+ jejak" | **tidak tepat** | abstrak v3 (26 Okt 2025): taksonomi dari 150 jejak (kappa 0,88); MAST-Data 1.600+ jejak dari 7 framework | §5.1 dan §6 diperbaiki |
| 33 | OSWorld-Verified 2025-07-28; OSWorld 2.0 2026-06-26 | benar | os-world.github.io | — |
| 34 | Terminal-Bench 4.1; kolom RANK, MODEL, AGENT, RESOLUTION RATE, COST, TOKENS; whisker CI 95% | benar | tbench.ai | — |
| 35 | Papan τ²: Qwen3.5-397B-A17B 87,9%; entri kedua 85,4% (Google) | benar; entri Claude Opus 4.5 85,3% tidak dibaca ulang | HTML taubench.com | §15 no. 12 |
| 36 | Situs SWE-bench: Verified, Multilingual, Multimodal, Lite; mini-SWE-agent, SWE-smith, ProgramBench, CodeClash | benar | HTML swebench.com | — |
| 37 | Tujuh ID video (judul, kanal, durasi, tanggal, embeddable) | benar, semua `ok: true` | `node tools/yt-verify.mjs` | — |
| 38 | Angka keandalan (§2.5, §7.3 termasuk MC seed 32), token kumulatif (§2.2: putaran 114, cache 134.280), DP graf (§7.2), Ord (0,322; 0,152; 0,0145), kuis no. 1–4, 8, 11, latihan 2 (d ≈ 0,904), vektor jejak sidecar | benar | dihitung ulang dengan Python | — |

### Fakta lintas modul
- Halaman METR time-horizons "no longer actively updated" (terakhir diperbarui 8 Sep 2026); data dan plot berlisensi CC BY 4.0; peringatan "Measurements above 16 hrs are unreliable with our current task suite" ditambahkan 8 Mei 2026 bersama entri Claude Mythos Preview (early) — metr.org/time-horizons, 2026-12-24
- Data YAML METR-Horizon-v1.1 memuat 26 model (GPT-2 2019 sampai Claude Mythos Preview (early) rilis 2026-04-07, p50 1.044,78 menit); doubling `from_2023_on` 128,744 hari (CI 95% 104,428–158,012), `all_time_stitched` 187,778 hari; OLS sederhana pada 14 titik frontier sejak 2023 dengan p50 ≤ 16 jam mereproduksi 128,7 hari — metr.org/assets/benchmark_results_1_1.yaml, 2026-12-24
- METR Time Horizon 1.1 (29 Jan 2026): 170 → 228 tugas, tugas ≥ 8 jam 14 → 31 (5 dengan baseline manusia), Vivaria → Inspect; doubling sejak 2023 131 hari (TH1.1) vs 165 hari (TH1) — metr.org blog, 2026-12-24
- METR Q4 2026 capability update (20 Nov 2026): suite TH1.1 + TH2, doubling 3,61 bulan (CI 95% 2,08–4,94); GPT-6 Astra p50 2.416 menit (CI 95% 792–158.701), Claude Opus 5.5 2.337 menit; TH1.1 (tugas sampai 30 jam) disebut sudah jenuh; scaffold standar bergaya ReAct dengan effort `xhigh` atau lebih — metr.org/blog/2026-11-20-q4-2026-capability-update, 2026-12-24
- Kwa dkk. arXiv 2503.14499 v4 (10 Jul 2026) berjudul "Measuring AI Ability to Complete Long Software Tasks", NeurIPS 2025, 26 penulis; Claude 3.7 Sonnet ±50 menit; doubling ±7 bulan sejak 2019 — arXiv, 2026-12-24
- OpenAI Agents SDK `openai-agents` 0.30.0 (2026-12-24, MIT, Python ≥ 3.10): `Runner.run(..., max_turns=10)`, `MaxTurnsExceeded`, `function_tool(needs_approval=...)` → `result.interruptions` + `to_state()`; berjalan offline dengan subkelas `Model` tiruan — introspeksi dan smoke test [mesin], 2026-12-24
- Dry-run `openai-agents==0.30.0` ke venv bersama hanya menambah 5 paket (`jiter`, `openai` 3.76.1, `openai-agents`, `sniffio`, `websockets`) tanpa mengubah paket lain; `mcp` 2.4.1 sudah ada — uv dry-run [mesin], 2026-12-24
- OpenAI Agent Builder ditutup 30 Nov 2026; panduan keamanan agent OpenAI: "Treat retrieved documents, tool results, and text from other agents as untrusted input" dan "Bind approval to those arguments" — developers.openai.com, 2026-12-24
- `claude-agent-sdk` 0.2.205 (2026-12-24, MIT), wheel terbesar ±161 MB; Claude Code SDK dinamai ulang menjadi Claude Agent SDK — PyPI dan claude.com, 2026-12-24
- Definisi Anthropic: workflows = "predefined code paths", agents = "LLMs dynamically direct their own processes and tool usage" (19 Des 2024); "LLMs autonomously using tools in a loop" (29 Sep 2025) — anthropic.com, 2026-12-24
- Anthropic (24 Nov 2025): tingkat keberhasilan serangan injeksi 1% "still represents meaningful risk. No browser agent is immune to prompt injection" — anthropic.com/research/prompt-injection-defenses, 2026-12-24
- OWASP Top 10 for Agentic Applications 2026 diterbitkan 10 Des 2025 (datePublished halaman sumber daya OWASP, 2025-12-10T07:55 UTC); ASI01 Agent Goal Hijack dibedakan dari LLM01:2025 Prompt Injection, ASI06 Memory & Context Poisoning, dan ASI10 Rogue Agents — genai.owasp.org, 2026-12-24
- τ-bench (arXiv 2406.12045) memperkenalkan pass^k; gpt-4o function calling ±61% pass^1 (τ-retail), ±35% (τ-airline), ±25% pass^8 (τ-retail) — arXiv, 2026-12-24
- Terminal-Bench 4.1 adalah versi berjalan; papannya mencantumkan model dan agent, resolution rate dengan CI 95%, biaya, dan token — tbench.ai, 2026-12-24
- OSWorld-Verified dirilis 28 Jul 2025; OSWorld 2.0 tersedia sejak 26 Jun 2026 — os-world.github.io, 2026-12-24
- SWE-bench asli: 2.294 masalah dari 12 repositori Python; Claude 2 menyelesaikan 1,96% — arXiv 2310.06770, 2026-12-24
- CaMeL menyelesaikan 77% tugas AgentDojo dengan keamanan terbukti vs 84% tanpa pertahanan; AgentDojo berisi 97 tugas dan 629 kasus uji keamanan — arXiv 2503.18813 dan 2406.13352, 2026-12-24
- Keandalan berantai: p untuk 50% keberhasilan = 0,933033 (n = 10), 0,993092 (n = 100), 0,999307 (n = 1.000); 0,99^100 = 0,366; verifikasi d = 0,9 + satu ulangan → p' = 0,99891 → 0,8967 pada 100 langkah — dihitung R32 [mesin], 2026-12-24
