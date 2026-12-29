# R33 — Harness Engineering: Agent untuk Tugas Panjang
> Riset swarm • Tanggal: 2026-12-24 • Modul: modules/m33-harness-agent/ • Status: final

## 0. Ringkasan untuk builder

1. **Harness adalah segala yang mengelilingi model**: loop yang memanggil model, tool dan antarmukanya, pengelolaan konteks, memori berkas, izin, sandbox, pemulihan, anggaran, dan verifikasi. ARC Prize memberi definisi operasional yang paling ringkas: "A harness controls what information a model carries from one action to the next" (arcprize.org/faqs, dibaca 24 Des 2026). Istilah ini belum baku; Anthropic memakai "harness" untuk loop-nya saja dalam dekomposisi *session / harness / sandbox* (engineering blog "Scaling Managed Agents", 8 Apr 2026).
2. **Aha moment pertama (G6): model sama, harness beda, skor beda jauh.** ARC-AGI-3 per 24 Des 2026: Claude Opus 5.6 86,6% dengan harness Standard dan 100,0% dengan harness Provider Adapter; GPT-6.2 Sol 54,9% vs 98,2%; Gemini 4 Carbon 65,1% vs 99,1%. Pada effort XHigh, run Adapter Opus 5.6 juga **lebih murah** ($7,6K vs $12,0K). Data SWE-bench Verified (satu model, satu percobaan): Claude Sonnet 4 berkisar 57,0–74,8% tergantung harness; di antara entri yang diverifikasi tim SWE-bench saja 64,93–70,8%. Sidecar: `harness_vs_skor_arc_agi_3`, `harness_vs_skor_swebench`.
3. **Pada 2026 harness dijual sebagai produk**: OpenAI Agents API "gives your application access to the Codex harness through an OpenAI-managed API" (beta publik 10 Sep 2026); Claude Managed Agents "Pre-built, configurable agent harness that runs in managed infrastructure" (beta, header `managed-agents-2026-04-01`); Gemini "Managed agents ... give you a configurable agent harness". Ketiganya memakai empat konsep yang hampir sama: agent, environment/sandbox, session, events.
4. **Lima pola orkestrasi** (G2, `lab-topologi-agent-3d`): satu agent, pipeline, fan-out paralel, orchestrator–subagent, hierarki. Paralelisme hanya membantu bila subtugas benar-benar terpisah. Bukti terkuat: Kim dkk. (arXiv 2512.08296 v3) mengukur perubahan relatif terhadap satu agent dari **+80,8%** (penalaran finansial yang bisa dipecah) sampai **−70,0%** (perencanaan sekuensial) pada 260 konfigurasi. Anthropic: 16 agent paralel yang menyusun compiler C macet saat semua menabrak bug kernel Linux yang sama dan saling menimpa perbaikan.
5. **Koordinasi punya harga, dalam token dan waktu.** Anthropic: agent memakai ±4× token percakapan biasa dan sistem multi-agent ±15× (Juni 2025); multi-agent Opus 4 + Sonnet 4 mengungguli Opus 4 tunggal 90,2% pada eval riset internal, dan "token usage by itself explains 80% of the variance" pada BrowseComp. Jadi multi-agent sering menang karena membelanjakan lebih banyak token, bukan karena "kerja sama" yang ajaib.
6. **Subagent hanya tahu isi brief-nya** (G3, `lab-pohon-konteks`). Brief yang baik memuat tujuan, format keluaran, panduan tool/sumber, dan batas tugas (Anthropic). Laporan balik ringkas, "often 1,000-2,000 tokens". Cognition: "Share context, and share full agent traces" dan "Actions carry implicit decisions". Brief buruk menghasilkan kerja salah dengan penuh keyakinan.
7. **Berkas adalah memori bersama dan bidang kendali** (G4): rencana, status, log, kepemilikan. Polanya konvergen di banyak tim: Anthropic memakai `claude-progress.txt` + `feature_list.json` + git; OpenAI memakai `AGENTS.md` ±100 baris sebagai peta dan `docs/` sebagai *system of record*; kursus ini memakai `_swarm/PLAN.md`, `STATUS.md` (dihitung dari artefak), `LOG.md`, `OWNERSHIP.md`. Status **dihitung dari artefak**, bukan dari klaim agent.
8. **Tahan terputus = tulis bertahap + langkah idempoten.** Rumus kunci (§2.5, Monte Carlo cocok): waktu harapan tugas D dengan interupsi Poisson λ tanpa checkpoint \((e^{\lambda D}-1)/\lambda\); dengan k checkpoint \(k(e^{\lambda D/k}-1)/\lambda\). Contoh D = 32 mnt, λ = 1/60: 42,28 → 32,54 menit dengan 16 checkpoint.
9. **Anggaran (G5/`lab-antrean-jalur`)**: waktu jam-dinding deterministik \(T=\lceil N/L\rceil (d+d_2)\); rumus ini memberi 110 menit untuk gelombang riset 8 modul (teramati 107–121 menit). Begitu batas pemakaian akun mengikat, menambah jalur hampir tidak mempercepat: sapuan N = 16 memberi 880 / 640 / 620 / 610 / 605 menit untuk L = 1 / 2 / 4 / 8 / 16.
10. **Verifikasi mandiri wajib, sebaiknya oleh agent lain.** Data proyek ini: pada riset gelombang 1–4, 25 dari 26 modul yang dilaporkan "final" dan lolos lint ternyata masih memuat 1–7 klaim salah yang ditemukan verifikator. Anthropic: agent yang menilai karyanya sendiri "confidently praising the work"; evaluator terpisah "is worth the cost when the task sits beyond what the current model does reliably solo".
11. **Platform terkelola mengambil alih**: sesi tahan lama, sandbox, compaction, pemulihan, multi-agent, anggaran, grader. Contoh batas resmi: Claude Managed Agents maksimal 25 thread anak per sesi dan delegasi satu tingkat; workflow run 64 thread bersamaan, 1.000 agent per run, umur 24 jam default; OpenAI `max_concurrent_subagents` default 6.
12. **Biaya per tugas** \(= \sum_{agent}\big[p_{in}(U + wW + cK) + p_{out}O\big]\) + runtime + tool. Contoh resmi Anthropic (Opus 5.6, 50k masuk, 15k keluar, 1 jam sesi): $0,58; dengan 40k cache read $0,428 (direproduksi `[dijalankan]`).
13. **Studi kasus (G5)**: swarm kursus ini = riset 4 jalur (riset → verifikasi), build 2 jalur (build → review → perbaikan sekali), berhenti otomatis setelah 3 (riset) atau 2 (build) gagal beruntun, QA orchestrator dengan screenshot. Insiden nyata di tiga kursus: 20 agent menghabiskan limit 5 jam dalam ±46 menit; RAM habis pada 8 agent; venv turun versi; glosarium ganda; scratch saling timpa; proses 4,8 GB. Sidecar `insiden_swarm`.
14. **Lab paling bernilai**: `lab-antrean-jalur` (menghitung sungguhan, preset dari log nyata) dan `lab-pohon-konteks` (membuat pembaca merasakan informasi yang hilang). Keduanya punya vektor uji Python di §7.
15. **`project/llm_mini/harness.py` sudah ditulis dan dijalankan** (`[dijalankan]`, §4.1): penjadwal jalur discrete-event yang meniru skrip workflow proyek ini; 6 uji rumus lolos; skenario limit menghasilkan log yang sama polanya dengan kejadian nyata.
16. **Jebakan terbesar**: (a) menyajikan angka harness dari protokol berbeda sebagai satu peringkat; (b) menganggap "lebih banyak agent = lebih cepat"; (c) menulis angka token log proyek sebagai biaya tertagih (definisinya tidak dirinci; §15); (d) mengambil alih istilah milik modul lain (Scaffold, Sandbox: M32; Compaction, Prompt caching: M27; Agent Skills: M31; LLM sebagai juri: M40).

## 1. Urutan pengajaran yang direkomendasikan

| # | Anchor | Isi | Lab / gambar | Menit |
|---|---|---|---|---|
| 1 | `s-apa-itu-harness` | Pertanyaan pemandu (model sama, 10 menit vs 10 jam). Lapisan model → loop/scaffold (M32) → harness → platform. Bukti skor: ARC-AGI-3 Standard vs Adapter, SWE-bench Verified satu model banyak harness, LangChain 52,8 → 66,5. Miskonsepsi "modelnya kurang pintar" | G1, G6 | 15 |
| 2 | `s-orkestrasi` | Lima pola, kapan dipakai; biaya koordinasi; data Kim dkk. dan Cemri dkk.; contoh 16 agent macet | `lab-topologi-agent-3d`, G2 | 20 |
| 3 | `s-isolasi-konteks` | Konteks terpisah per subagent; anatomi brief yang berdiri sendiri; laporan balik ringkas; artefak di berkas alih-alih "telepon berantai" | `lab-pohon-konteks`, G3 | 15 |
| 4 | `s-memori-berkas` | Rencana, status, log, kepemilikan; satu sumber kebenaran; berkas turunan; kunci tugas (lock); skill sebagai memori prosedural (tautan M31) | G4 | 15 |
| 5 | `s-sandbox-checkpoint` | Sandbox persisten, sesi sebagai log tahan lama (brain/hands/session); checkpoint, resume, idempotensi; rumus kerja hilang dan Young | `lab-checkpoint-resume` | 20 |
| 6 | `s-anggaran-tugas` | Anggaran token dan waktu; konkurensi; batas pemakaian; rumus jam-dinding, idle, Graham; berhenti sebelum batas habis; kenop vendor (task budget, session budget, size guideline) | `lab-antrean-jalur` | 20 |
| 7 | `s-verifikasi-mandiri` | Lint, uji otomatis, reviewer independen, grader berkonteks terpisah; data 25/26 modul; kapan review membantu dan kapan hanya menambah biaya | — | 15 |
| 8 | `s-platform-terkelola` | Apa yang diambil alih platform; perbandingan Anthropic, OpenAI, Google; multi-agent dalam satu permintaan | tabel | 10 |
| 9 | `s-studi-kasus-swarm` | Pipeline swarm kursus ini, angka gelombang, insiden dan perbaikannya; rumus vs kenyataan | G5 | 20 |
| 10 | `s-biaya-harness` | Biaya per tugas, campuran tier, caching, runtime; contoh resmi dan contoh nyata (C compiler, harness DAW) | `lab-biaya-per-tugas` | 15 |

Catatan urutan:
- G6 diletakkan di `s-apa-itu-harness` karena "bukti bahwa harness mengubah skor" adalah kail pembuka.
- `s-anggaran-tugas` sengaja **sesudah** `s-sandbox-checkpoint`: pembaca perlu paham kerja yang hilang sebelum melihat bahwa limit pemakaian menghentikan semua jalur bersamaan.
- Jembatan wajib: `s-isolasi-konteks` → M27 `s-compaction` dan `s-memori-luar`; `s-orkestrasi` → M32 (loop dasar, keandalan per langkah); `s-verifikasi-mandiri` → M40 (evaluasi, LLM sebagai juri); `s-biaya-harness` → M45 (anatomi harga) dan M27 `s-caching`; `s-platform-terkelola` → M31 (Agent Skills, MCP); operasi produk → M46.

## 2. Penjelasan konsep inti

### 2.1 Apa itu harness, dan mengapa ia menentukan hasil (`s-apa-itu-harness`)

**Intuisi.** Model bahasa hanya memetakan konteks ke token berikutnya. Semua yang membuatnya "bekerja berjam-jam" ada di luar bobot: siapa yang memutuskan langkah berikutnya, apa yang masuk konteks, di mana catatan disimpan, bagaimana tool dijalankan, apa yang terjadi saat proses mati, kapan berhenti, siapa yang memeriksa hasil. Itulah harness. Analogi yang dipakai Anthropic: insinyur yang bekerja bergiliran shift tanpa ingatan shift sebelumnya; kerja berlanjut hanya bila ada catatan serah terima yang baik ("Effective harnesses for long-running agents", 26 Nov 2025).

**Definisi yang beredar (pilih satu, sebutkan bahwa istilah belum baku).**
- ARC Prize (FAQ, dibaca 24 Des 2026): "A harness controls what information a model carries from one action to the next."
- Anthropic, "Scaling Managed Agents" (8 Apr 2026): komponen agent divirtualisasi menjadi *session* ("the append-only log of everything that happened"), *harness* ("the loop that calls Claude and routes Claude's tool calls to the relevant infrastructure"), dan *sandbox*.
- LangChain (17 Feb 2026): "The goal of a harness is to mold the inherently spiky intelligence of a model for tasks we care about ... Design decisions include the system prompt, tool choice, and execution flow."
- Spesifikasi modul ini: semua yang mengelilingi model (loop, tool, konteks, memori, izin, pemulihan).

**Definisi kerja untuk halaman.** *Harness* = sistem perangkat lunak di sekitar model yang menentukan (1) loop dan alur kendali, (2) tool dan antarmukanya, (3) apa yang masuk dan keluar dari konteks di setiap langkah, (4) memori di luar konteks, (5) izin dan sandbox, (6) penyimpanan keadaan dan pemulihan, (7) anggaran, (8) verifikasi. *Scaffold* (istilah milik M32) adalah lapisan dalam yang biasa disebut di makalah benchmark: prompt, tool, dan loop. Harness mencakup scaffold plus semua yang membuatnya tahan lama dan bisa dioperasikan.

**Bukti dari sumber primer bahwa harness mengubah skor** (G6; sidecar).

| Sumber | Model tetap | Harness / kondisi | Skor |
|---|---|---|---|
| ARC-AGI-3 leaderboard (arcprize.org, 24 Des 2026) | Claude Opus 5.6 | Standard (model menulis catatan sendiri, percakapan panjang dipotong) vs Provider Adapter (setelan rekomendasi vendor) | 86,6% vs 100,0% |
| idem | GPT-6.2 Sol | idem | 54,9% vs 98,2% |
| idem | Claude Sonnet 5.5 | idem | 24,3% vs 72,4% |
| idem | Claude Haiku 5.5 | idem | 0,5% vs 2,8% |
| SWE-bench Verified (data resmi leaderboard, 500 tugas, satu percobaan) | Claude Sonnet 4 (20250514) | 9 harness berbeda | 57,0–74,8% (yang diverifikasi tim: 64,93–70,8%) |
| LangChain deepagents-cli (17 Feb 2026) | gpt-5.2-codex | hanya prompt sistem, tool, middleware diubah | Terminal Bench 2.0: 52,8% → 66,5% |
| SWE-agent (Yang dkk., arXiv 2405.15793) | GPT-4 Turbo | antarmuka agent–komputer khusus vs shell Linux biasa | +10,7 poin persentase di SWE-bench Lite |

Cara membaca dengan benar:
- ARC Prize menjelaskan perbedaannya: adapter OpenAI "preserves opaque reasoning between turns and automatically compacts long conversations". Selisih skor adalah selisih **pengelolaan konteks**, bukan kecerdasan model.
- Pada Opus 5.6, run Adapter lebih tinggi dan lebih murah di setiap level effort (XHigh: Standard 86,6% dengan $12,0K; Adapter 100,0% dengan $7,6K). Harness yang buruk membuang token untuk mengulang apa yang sudah diketahui.
- SWE-bench: entri `checked: false` adalah klaim pengirim. Galat baku binomial pada 500 tugas di sekitar 70% adalah \(\sqrt{0{,}7\cdot0{,}3/500}=2{,}05\) poin, sehingga rentang 5,9 poin di antara entri terverifikasi lebih besar dari derau sampling tugas, tetapi run-to-run variance tidak dilaporkan.
- LangChain tidak melaporkan interval kepercayaan. Dengan 89 tugas, galat baku tiap skor ±5 poin; selisih 13,7 poin ≈ 1,9 galat baku bila kedua run independen. Ajarkan sebagai "bukti kuat secara arah, lemah secara presisi".

**Contoh kualitatif dengan biaya (Anthropic, "Harness design for long-running application development", 24 Mar 2026).** Prompt satu kalimat "Create a 2D retro game maker ..." dengan Opus 4.5: agent tunggal 20 menit, $9, fitur inti (mode main) rusak; harness tiga agent (planner, generator, evaluator) 6 jam, $200, game bisa dimainkan. "The harness was over 20x more expensive, but the difference in output quality was immediately apparent."

**Prinsip yang menyertai (penting untuk miskonsepsi).** "Every component in a harness encodes an assumption about what the model can't do on its own, and those assumptions are worth stress testing ... they can quickly go stale as models improve" (Anthropic, 24 Mar 2026). Contoh nyata: *context reset* diperlukan untuk Sonnet 4.5 yang menunjukkan "context anxiety", lalu menjadi "dead weight" pada Opus 4.5 (Anthropic, 8 Apr 2026).

**Miskonsepsi wajib: "Kalau tugas gagal, modelnya kurang pintar."** Sering harness-nya yang kurang. Tiga uji sebelum menyalahkan model: (1) apakah informasi yang dibutuhkan pernah masuk konteks? (2) apakah agent punya cara memeriksa hasilnya sendiri (tes, browser, lint)? (3) apakah kegagalan terjadi saat konteks penuh atau sesi terputus? Contoh Anthropic: Claude menandai fitur selesai tanpa uji end-to-end sampai diberi tool otomasi browser; setelah itu "dramatically improved performance".

### 2.2 Pola orkestrasi dan biaya koordinasi (`s-orkestrasi`)

**Lima pola (G2).**

| Pola | Siapa memutuskan langkah berikutnya | Cocok untuk | Gagal bila |
|---|---|---|---|
| Satu agent | model, giliran demi giliran | tugas sekuensial, saling bergantung | konteks penuh; tugas terlalu panjang untuk satu jendela |
| Pipeline | urutan tetap di kode | tahap jelas (riset → verifikasi, build → review) | satu tahap lambat menahan semua; informasi hilang di serah terima |
| Fan-out paralel | kode (skrip) membagi dan menggabung | banyak subtugas identik dan independen (audit 500 berkas) | subtugas ternyata saling bergantung; penggabungan butuh penilaian |
| Orchestrator–subagent | agent utama merencanakan, mendelegasikan, menyintesis | riset luas, eksplorasi paralel | brief kabur; subagent menduplikasi kerja; orchestrator kebanjiran laporan |
| Hierarki | orchestrator → sub-orchestrator → pekerja | sangat banyak subtugas berkelompok | biaya koordinasi berlipat; informasi hilang di tiap tingkat |

Anthropic menyebut variasi pola ini sejak "Building effective agents" (19 Des 2024): prompt chaining, routing, parallelization (sectioning, voting), orchestrator-workers, evaluator-optimizer. Claude Code mendokumentasikan perbedaan yang paling berguna untuk pengajaran (code.claude.com/docs/en/workflows, dibaca 24 Des 2026): pada subagent dan agent teams **model** yang memegang rencana dan hasil antara masuk ke context window; pada dynamic workflow **skrip** yang memegang loop dan hasil antara berada di variabel skrip, "so Claude's context holds only the final answer".

**Kapan multi-agent menang, kapan kalah (data).**
- Kim dkk., "Towards a Science of Scaling Agent Systems", arXiv 2512.08296 (v1 9 Des 2025; v3 8 Apr 2026): 260 konfigurasi, 6 benchmark agentic, 5 arsitektur (Single-Agent; Independent, Centralized, Decentralized, Hybrid), 3 keluarga LLM, tool/prompt/compute distandarkan. Perubahan relatif terhadap satu agent: +80,8% pada penalaran finansial yang bisa dipecah, −70,0% pada perencanaan sekuensial. Arsitektur tanpa verifikasi terpusat cenderung menyebarkan galat. (v1 menulis 180 konfigurasi; kutip versinya.)
- Cemri dkk., "Why Do Multi-Agent LLM Systems Fail?", arXiv 2503.13657 (v3 26 Okt 2025): MAST-Data 1.600+ jejak dari 7 framework; taksonomi 14 mode gagal dalam 3 kategori: masalah desain sistem, misalignment antar-agent, verifikasi tugas; dibangun dari 150 jejak, kappa 0,88.
- Anthropic, "How we built our multi-agent research system" (13 Jun 2025): Opus 4 sebagai lead + Sonnet 4 sebagai subagent mengungguli Opus 4 tunggal 90,2% pada eval riset internal; agent ±4× token chat, multi-agent ±15×; "most coding tasks involve fewer truly parallelizable tasks than research".
- Anthropic, "Building a C compiler with a team of parallel Claudes" (5 Feb 2026): 16 agent paralel efektif selama ada banyak tes gagal yang berbeda; saat mengompilasi kernel Linux, "Every agent would hit the same bug, fix that bug, and then overwrite each other's changes. Having 16 agents running didn't help". Perbaikannya membuat tugas bisa dipecah lagi (GCC sebagai oracle: sebagian berkas dikompilasi GCC, sisanya oleh compiler buatan Claude).

**Model waktu dan konteks untuk lab (penurunan).** Tugas punya K subtugas, masing-masing butuh kerja w menit dan menghasilkan c token keluaran tool mentah; brief b token, laporan r token, konteks dasar S token; biaya koordinasi h menit per pesan yang ditulis atau dibaca oleh LLM; perencanaan p, sintesis s; konkurensi maksimum L; hierarki G sub-orchestrator.

$$T_{\text{satu}} = Kw + s,\qquad T_{\text{pipeline}} = Kw + (K-1)h + s$$
$$T_{\text{fan-out}} = \lceil K/L\rceil w + Kh + s,\qquad T_{\text{orkestrator}} = p + Kh + \lceil K/L\rceil w + Kh + s$$

Untuk hierarki dengan \(k=K/G\) pekerja per sub-orchestrator dan konkurensi \(L/G\) per kelompok: \(T = p + Gh + \big[p' + kh + \lceil k/(L/G)\rceil w + kh + s\big] + Gh + s\). Bila subtugas **berantai** (tiap subtugas butuh hasil sebelumnya), semua suku \(\lceil\cdot\rceil w\) menjadi \(Kw\) (atau \(kw\) per kelompok yang juga berurutan).

Konteks puncak: satu agent \(S + Kc\) (semua keluaran mentah menumpuk); subagent \(b + c\); orchestrator \(S + K(b+r)\).

**Contoh angka (dihitung `labvectors.py`, `[dijalankan]`).** K = 8, w = 10, c = 30.000, r = 1.500, b = 1.000, S = 10.000, h = 1, p = 3, s = 5, L = 4, G = 2:

| Topologi | T independen (mnt) | T berantai (mnt) | Pesan | Konteks puncak | Σ konteks puncak |
|---|---|---|---|---|---|
| Satu agent | 85 | 85 | 0 | 250.000 (melewati 200.000) | 250.000 |
| Pipeline | 92 | 92 | 7 | 41.500 | 332.000 |
| Fan-out (skrip) | 33 | 93 | 16 | 31.000 | 270.000 |
| Orchestrator–subagent | 44 | 104 | 16 | 31.000 | 278.000 |
| Hierarki (G = 2) | 48 | 124 | 20 | 31.000 | 305.000 |

Pelajaran: (1) pada subtugas independen, orchestrator 1,93× lebih cepat dari satu agent; pada subtugas berantai ia **lebih lambat** (104 vs 85) karena membayar koordinasi tanpa paralelisme; (2) pipeline tidak mempercepat satu tugas, tetapi menjaga konteks tiap agent kecil; (3) total token multi-agent lebih besar, walau konteks per agent kecil; (4) bila h naik ke 3 menit, orchestrator menjadi 76 menit (naik dari 44) dan hierarki 72 menit (hierarki menang karena pesan dibaca paralel di dua kelompok).

**Miskonsepsi wajib: "Lebih banyak agent paralel selalu lebih cepat."** Salah karena tiga hal yang semuanya terukur: (a) bagian sekuensial dan koordinasi tidak ikut terbagi (tabel di atas; Kim dkk. −70,0%); (b) agent yang mengerjakan masalah yang sama saling menimpa (C compiler); (c) batas pemakaian dan RAM bersama: 20 agent riset menghabiskan limit 5 jam akun dalam ±46 menit, dan 8 agent menghabiskan RAM 16 GB (log kursus tetangga; §2.9).

### 2.3 Isolasi konteks dan handoff (`s-isolasi-konteks`)

**Intuisi.** Setiap subagent mulai dengan context window kosong ditambah brief. Ia tidak melihat percakapan orchestrator, keputusan sebelumnya, atau berkas yang belum disebut. Keuntungannya: pencarian yang berisik tidak mencemari konteks orchestrator. Kerugiannya: apa pun yang tidak ditulis di brief tidak ada bagi subagent.

**Definisi.**
- *Isolasi konteks*: setiap agent punya riwayat percakapan sendiri. Claude Code: "Each subagent runs in its own context window with a custom system prompt, specific tool access, and your permission rules"; Claude Managed Agents: tiap agent berjalan di *session thread*, "a context-isolated event stream with its own conversation history", walau semua agent berbagi sandbox, filesystem, dan kredensial vault yang sama.
- *Handoff*: serah terima kerja antar-agent atau antar-sesi, berupa brief ke bawah dan laporan atau artefak ke atas.

**Anatomi brief yang berdiri sendiri** (dari Anthropic Juni 2025 dan prompt kursus ini):
1. tujuan dan alasan (mengapa tugas ini ada);
2. masukan persis (path berkas, tanggal, versi, fakta final yang tidak boleh diriset ulang);
3. batas tugas (apa yang **tidak** dikerjakan; berkas mana saja yang boleh ditulis);
4. aturan keras (jangan spawn agent; kode training tidak dijalankan; batas memori);
5. format keluaran (skema laporan balik);
6. kriteria selesai dan cara memeriksa sendiri (mis. jalankan lint sampai `"ok": true`).
Anthropic menemukan instruksi pendek seperti "research the semiconductor shortage" membuat satu subagent meneliti krisis chip otomotif 2021 sementara dua lainnya menduplikasi kerja rantai pasok 2025.

**Laporan balik.** Anthropic: subagent "might explore extensively, using tens of thousands of tokens or more, but returns only a condensed, distilled summary of its work (often 1,000-2,000 tokens)" (Sep 2025). Untuk keluaran besar (kode, laporan), lebih baik subagent menulis ke filesystem dan mengirim referensi ringan: "Subagent output to a filesystem to minimize the 'game of telephone'" (Juni 2025). Kursus ini melakukannya: catatan riset ditulis ke `research/RNN-*.md`, sedangkan ke orchestrator hanya dikirim ringkasan terstruktur (skema JSON di `research.workflow.js`).

**Di mana informasi hilang (G3).** Tiga titik: (1) orchestrator → brief (fakta yang tidak ditulis); (2) kerja subagent → laporan (keraguan, jalan buntu, alasan keputusan yang tidak punya tempat di format laporan); (3) laporan → keputusan orchestrator (laporan prosa yang tidak dibaca utuh). Cognition (Walden Yan, 12 Jun 2025) memberi dua prinsip: "Share context, and share full agent traces, not just individual messages" dan "Actions carry implicit decisions, and conflicting decisions carry bad results" (contoh Flappy Bird: subagent latar membuat gaya Super Mario, subagent burung membuat gaya lain).

**Contoh angka (`lab-pohon-konteks`, §7.3).** Brief minimal "riset M33 ke research/R33…" hanya membawa 3 dari 10 fakta yang dibutuhkan agent riset; tujuh fakta tidak sampai: tanggal (→ lineup model dari ingatan, usang), larangan spawn, kebijakan tanpa training, kepemilikan istilah, batas mesin, skema laporan, fakta final. Brief lengkap dengan laporan prosa bebas kehilangan enam field balik, termasuk `uncertain`, sehingga orchestrator merasa semua pasti.

**Miskonsepsi wajib: "Subagent tahu apa yang diketahui orchestrator."** Tidak. Subagent hanya tahu brief, berkas yang ia baca, dan tool yang ia panggil. Bahkan subagent bawaan Claude Code tertentu (Explore, Plan) sengaja dimulai tanpa berkas CLAUDE.md "to keep research fast and inexpensive" (docs sub-agents, dibaca 24 Des 2026). Dua konsekuensi praktis: tulis brief seolah untuk kontraktor yang tidak pernah ikut rapat; dan minta laporan dengan field eksplisit untuk keraguan.

### 2.4 Memori berkas dan bidang kendali (`s-memori-berkas`)

**Intuisi.** Konteks hilang saat sesi berakhir atau dipadatkan; berkas tidak. Bila banyak agent dan manusia bekerja bergantian, berkas menjadi papan tulis bersama sekaligus pusat kendali.

**Empat jenis berkas (G4).**

| Jenis | Isi | Penulis | Contoh nyata |
|---|---|---|---|
| Rencana | tujuan, urutan, aturan | orchestrator/manusia | `_swarm/PLAN.md`, spesifikasi `curriculum/MNN-*.md`; OpenAI: execution plan "with progress and decision logs that are checked into the repository" |
| Status | apa yang sudah selesai | **dihitung** dari artefak | `node tools/status.mjs --write` → `STATUS.md`; Anthropic: `feature_list.json` dengan field `passes` |
| Log | kejadian, hanya-tambah | orchestrator | `_swarm/LOG.md`; Anthropic: `claude-progress.txt` + riwayat git |
| Kepemilikan | siapa boleh menulis apa | ditetapkan sebelum kerja paralel | `_swarm/OWNERSHIP.md`; C compiler: berkas kunci `current_tasks/parse_if_statement.txt` |

**Prinsip.**
1. *Satu sumber kebenaran.* Kursus ini menjadikan `_swarm/curriculum/` sumber; `modules.json`, `MODULES.md`, `ANCHORS.md`, `OWNERSHIP.md`, dan skrip workflow adalah turunan yang dibangkitkan `plan.mjs sync` dan tidak disunting tangan.
2. *Status diturunkan, bukan dilaporkan.* Agent bisa mengklaim "final" padahal belum; `status.mjs` membaca header `Status: final`, menjalankan pemeriksaan, dan menulis `STATUS.md`.
3. *Peta, bukan ensiklopedia.* OpenAI (11 Feb 2026): "give Codex a map, not a 1,000-page instruction manual"; `AGENTS.md` ±100 baris sebagai daftar isi, pengetahuan di `docs/`, dijaga linter, CI, dan agent "doc-gardening". `CLAUDE.md` kursus ini berperan serupa.
4. *Format yang sulit dirusak.* Anthropic memilih JSON untuk daftar fitur karena "the model is less likely to inappropriately change or overwrite JSON files compared to Markdown files", dan hanya mengizinkan agent mengubah field `passes`.
5. *Kepemilikan mencegah tabrakan.* Insiden nyata: glosarium ganda di AI Voice (Shard/Lhotse Shar/Idempotensi di tiga modul) dan scratchpad bersama di AI Image (agent R06 menimpa `parts/0.md` milik R03 sehingga R06 sempat dirakit dengan teks R03 dan ditandai final). Perbaikan: pemilik istilah ditetapkan sebelum build; subfolder scratch per agent.

**Skill sebagai memori prosedural** (istilah Agent Skills milik M31): instruksi dan skrip yang dimuat hanya saat cocok. Di harness panjang, skill menyimpan "cara mengerjakan", berkas status menyimpan "sampai mana". LangChain menjadikan analisis jejak (*trace analyzer*) sebuah skill agar langkah perbaikan harness bisa diulang.

**Contoh angka.** Daftar fitur Anthropic untuk klon claude.ai: "over 200 features", semua mula-mula `"passes": false`. Repositori OpenAI: ±1 juta baris dan ±1.500 PR dalam lima bulan oleh tiga insinyur (rata-rata 3,5 PR per insinyur per hari), "0 lines of manually-written code".

### 2.5 Sandbox persisten, checkpoint, resume, idempotensi (`s-sandbox-checkpoint`)

**Intuisi.** Kerja panjang pasti terputus: limit pemakaian, proses mati, kontainer hilang, laptop ditutup. Harness yang baik membuat gangguan berarti "lanjut dari langkah terakhir", bukan "ulang dari nol". Dua syarat: keadaan tersimpan di luar proses (checkpoint), dan mengulang langkah tidak menimbulkan efek ganda (idempoten).

**Arsitektur rujukan (Anthropic, "Scaling Managed Agents", 8 Apr 2026).** Tiga antarmuka:
- *session* = log peristiwa tahan lama di luar harness: `emitEvent(id, event)`, `getSession(id)`, `getEvents()`;
- *harness* = loop tanpa keadaan: bila mati, `wake(sessionId)` lalu lanjut dari peristiwa terakhir;
- *sandbox* ("hands") = tool biasa: `execute(name, input) → string`; bila kontainer mati, harness menerima error tool, dan kontainer baru dibuat dengan `provision({resources})`.
"The session is not Claude's context window": konteks bisa dipadatkan, tetapi log sesi tetap utuh dan bisa dibaca ulang per potongan. Dampak terukur yang dilaporkan: p50 time-to-first-token turun ±60% dan p95 turun lebih dari 90% setelah kontainer hanya dibuat bila dibutuhkan. Pelajaran keamanan: token kredensial tidak pernah bisa dijangkau dari sandbox tempat kode buatan model berjalan (sudut pertahanan; detail M43).

**Checkpoint pada tool yang aktif (24 Des 2026).**
- *Claude Code checkpointing*: tiap prompt yang memulai giliran membuat checkpoint berkas; disimpan 100 checkpoint terakhir per sesi; snapshot dibersihkan ±30 hari setelah terakhir disimpan; perubahan lewat Bash pada berkas yang belum disunting tool edit tidak dilacak; "Not a replacement for version control".
- *Claude Code dynamic workflows* (alat yang dipakai swarm kursus ini): runtime menyimpan hasil tiap agent sehingga run bisa dilanjutkan di sesi yang sama. Saat dilanjutkan, agent yang sudah selesai mengembalikan hasil tersimpan; "The first agent whose prompt differs from the previous run ... runs again, and so does every agent after it"; agent yang sedang berjalan saat dihentikan mulai ulang; yang gagal dijalankan lagi. Agent yang macet dimulai ulang maksimal lima kali. Bila menyentuh limit pemakaian langganan claude.ai, run **berhenti sementara** dan lanjut sendiri setelah reset (syarat: sesi interaktif, `autoContinueAtUsageLimit` aktif, reset dalam 24 jam, belum menunggu dua kali; Claude Code v2.1.271+, atau v2.1.319+ di tab Code aplikasi desktop); bila syarat tak terpenuhi, agent itu gagal.
- *OpenAI Agents API*: header `Idempotency-Key` untuk pesan ke sesi yang sudah ada, dengan jendela putar ulang 24 jam; tetapi untuk **pembuatan sesi**, "neither an explicit header nor `idempotencyKey` in the Node SDK guarantees a single session" sehingga coba ulang bisa membuat sesi ganda dan menjalankan input awal dua kali. Stream tidak memutar ulang peristiwa yang terlewat; ambil sesi dan item tersimpan setelah putus.
- *Kursus ini*: agent riset menulis kerangka 16 heading dulu lalu mengisi per bagian; "Mode lanjutan" membaca berkas yang ada dan tidak menulis ulang bagian yang selesai; Step 0 memeriksa apakah catatan sudah final (jika ya, hanya lint dan ringkasan). Workflow memanggil satu kali percobaan ulang dengan catatan mode lanjutan bila riset belum final.

**Idempoten (definisi).** Sebuah langkah idempoten bila menjalankannya dua kali menghasilkan keadaan yang sama dengan menjalankannya sekali: \(f(f(x)) = f(x)\). "Tulis berkas R33 dengan isi X" idempoten; "tambahkan baris ke LOG" tidak; "tambahkan baris bila belum ada" idempoten. Tes praktis: bisakah langkah ini dijalankan ulang setelah crash tanpa memeriksa apa yang sudah terjadi?

**Penurunan 1: kerja yang hilang per gangguan.** Tugas berdurasi D terputus pada waktu acak seragam di [0, D).
- Tulis hanya di akhir: kerja hilang = waktu yang sudah berjalan, harapan \(D/2\).
- Tulis bertahap tiap \(\Delta = D/k\): yang hilang hanya sisa segmen berjalan, harapan \(\Delta/2 = D/(2k)\).
Dengan L jalur yang terputus bersamaan oleh limit: harapan kerja hilang \(L D/2\) vs \(L D/(2k)\). Contoh L = 4, D = 55 menit, k = 16: 110 vs 6,9 menit-agent.

**Penurunan 2: waktu harapan dengan interupsi Poisson** (laju λ per menit, mulai ulang seketika). Misalkan \(E\) waktu harapan menyelesaikan segmen sepanjang \(\Delta\) yang harus diulang dari awal bila terputus. Interupsi pertama terjadi pada waktu \(X\sim\text{Exp}(\lambda)\). Bila \(X\ge\Delta\) (peluang \(e^{-\lambda\Delta}\)), selesai dalam \(\Delta\). Bila tidak, kita kehilangan \(X\) lalu mulai lagi:
$$E = \int_0^{\Delta} (x + E)\,\lambda e^{-\lambda x}\,dx + \Delta e^{-\lambda\Delta}.$$
Integral pertama \(= E(1-e^{-\lambda\Delta}) + \frac{1}{\lambda}\big(1 - e^{-\lambda\Delta} - \lambda\Delta e^{-\lambda\Delta}\big)\). Substitusi dan sederhanakan: \(E e^{-\lambda\Delta} = \frac{1}{\lambda}(1-e^{-\lambda\Delta})\), sehingga
$$E(\Delta) = \frac{e^{\lambda\Delta}-1}{\lambda}.$$
Tanpa checkpoint \(\Delta = D\); dengan k checkpoint tanpa biaya, total \(k\,E(D/k)\).

**Contoh angka (`formulas.py`, `[dijalankan]`, Monte Carlo 100.000 percobaan dengan Rng proyek).** D = 32 menit, λ = 1/60:

| k | Rumus (menit) | Monte Carlo |
|---|---|---|
| 1 | 42,276 | 42,274 |
| 4 | 34,231 | 34,247 |
| 16 | 32,539 | 32,541 |

**Penurunan 3: interval checkpoint optimum (Young 1974).** Bila menulis checkpoint butuh C menit dan rata-rata jarak antar-gangguan M menit, biaya per satuan waktu ≈ \(C/\Delta + \Delta/(2M)\) (biaya tulis + kerja hilang harapan). Turunkan terhadap \(\Delta\) dan samakan nol: \(\Delta^* \approx \sqrt{2CM}\). Contoh: C = 0,5 menit, M = 120 menit → \(\Delta^*\) ≈ 10,95 menit; M = 30 → 5,48 menit. Ini membenarkan aturan praktis kursus "simpan per bagian" (16 bagian dalam ±30–40 menit ≈ tiap 2–3 menit, lebih sering dari optimum karena biaya tulisnya kecil dan gangguan limit tidak acak). Daly (2006) memberi koreksi orde lebih tinggi.

**Contoh deterministik (`lab-checkpoint-resume`, §7.4).** Tugas 32 menit = 16 bagian × 2 menit. Gangguan pada menit 21: tulis-di-akhir selesai menit 53,5 (21 menit hilang, entri log ganda 2); bertahap selesai menit 34,5 (1 menit hilang). Gangguan Poisson acak (seed 33, λ = 1/15) selama 200 menit: tulis-di-akhir butuh 9 kali restart dan baru selesai menit 155,46 (119,2 menit kerja hilang); bertahap selesai menit 35,68.

### 2.6 Anggaran tugas: token, waktu, konkurensi, batas pemakaian (`s-anggaran-tugas`)

**Intuisi.** Agent tidak punya rasa waktu: "Claude can't tell time and, left alone, will happily spend hours running tests instead of making progress" (Carlini, 5 Feb 2026). Harness harus menetapkan berapa token, menit, dan agent paralel yang boleh dipakai, serta apa yang terjadi saat anggaran habis.

**Definisi.** *Anggaran tugas* = batas sumber daya untuk satu tugas atau run (token, dolar, waktu, jumlah agent atau giliran), beserta kebijakan saat batas tercapai (berhenti rapi, berhenti sementara, atau dihentikan paksa).

**Kenop anggaran yang ada pada 24 Des 2026.**

| Kenop | Sifat | Contoh |
|---|---|---|
| Task budget (Anthropic Messages API, beta `task-budgets-2026-03-13`) | **anjuran** untuk model; hitung mundur disuntikkan server, hanya terlihat model; minimal 20.000 token | `output_config.task_budget = {"type": "tokens", "total": 64000}` |
| Session budget (Claude Managed Agents) | **keras** dalam dolar harga daftar; diperiksa di antara permintaan model; sesi berhenti `budget_reached` dan bisa dilanjutkan | `budget = {"type": "limit", "max_list_cost": {"amount": "125", "currency": "USD"}}` (= $1,25) |
| `max_tokens` | keras, per permintaan | — |
| Ukuran workflow Claude Code | anjuran: small < 5, medium < 10, large < 50 agent; peringatan bila > 25 agent atau proyeksi > 1,5 juta token; batas keras 1.000 `agent()` per run, 16 agent bersamaan (default) | `/config workflowSizeGuideline=small` |
| `max_concurrent_subagents` (OpenAI Agents API) | keras, konkurensi | default 6 |
| Batas jalur kursus ini | keras di skrip | riset 4, build 2 |
| Berhenti saat gagal beruntun | keras di skrip | riset 3, build 2 (`STOP_AFTER_FAILS`) |
| Limit pemakaian akun | eksternal, berjendela | log kursus tetangga: "limit 5 jam akun" |

**Penurunan 1: jam-dinding N tugas pada L jalur.** Antrean bergulir: jalur yang bebas mengambil tugas berikutnya. Durasi identik d, tahap kedua \(d_2\) dikerjakan di jalur yang sama (seperti riset → verifikasi di skrip kursus ini). Setiap jalur menangani paling banyak \(\lceil N/L\rceil\) tugas, sehingga
$$T = \Big\lceil \frac{N}{L} \Big\rceil (d + d_2),\qquad T_{\text{tanpa tahap 2}} = \Big\lceil \frac{N}{L}\Big\rceil d,\qquad \text{idle} = L\,T - N(d+d_2).$$
Percepatan dibanding satu jalur: \(N/\lceil N/L\rceil \le L\).
Contoh: N = 8, L = 4, d = 30, \(d_2\) = 25 → T = 110 menit (tanpa verifikasi 60). N = 6 → tetap 110 menit, idle 110 menit-jalur (25% kapasitas). Build N = 8, L = 2, d = 140, \(d_2\) = 40 → 720 menit; N = 47 → 4.320 menit = 72 jam (PLAN §5 memperkirakan ±70 jam).
Varian desain: bila tahap 2 dikerjakan kolam agent terpisah yang cukup besar, jalur kerja tidak menunggu dan \(T \approx \lceil N/L\rceil d + d_2\) (85 menit untuk contoh di atas), dengan harga lebih banyak agent bersamaan dan laju pemakaian lebih tinggi.

**Durasi tidak identik.** Dengan durasi acak, makespan ditentukan ekor, bukan rata-rata. Batas atas penjadwalan daftar (Graham 1966/1969): \(T \le W/L + (1 - 1/L)\,p_{\max}\), dengan W total kerja dan \(p_{\max}\) tugas terpanjang; untuk N = 8 tugas 55 menit pada 4 jalur: 151,25 menit. Bootstrap dari 13 durasi riset AI Voice (rata-rata 29,69, sd 3,92 menit) + verifikasi 25 menit: N = 8 → rata-rata 115,2 menit (p90 120); N = 4 = L → rata-rata 58,7 (p90 64) walau rumus rata-rata memberi 54,7, karena makespan = maksimum dari empat.

**Rumus vs kenyataan (proyek ini, `LOG.md`).**

| Gelombang | N | Teramati | Rumus \(\lceil N/4\rceil\cdot 55\) |
|---|---|---|---|
| 1 (M00–M05) | 6 | 102 menit | 110 |
| 2 (M06–M13) | 8 | 121 | 110 |
| 3 (M14–M21) | 8 | 107 | 110 |
| 4 (M22–M25) | 4 | 69 | 55 |

Gelombang 4 menyimpang paling jauh justru karena N = L: tidak ada perataan, yang paling lambat menentukan.

**Penurunan 2: kapan limit tercapai dan peluang sebuah run selesai.** Misalkan sisa anggaran pemakaian di jendela adalah \(B_{\text{sisa}}\) unit, setiap agent aktif memakai ρ unit per menit, dan L jalur sibuk. Limit tercapai pada
$$t^* = \frac{B_{\text{sisa}}}{L\rho}.$$
Pada saat itu **semua** agent yang berjalan berhenti bersamaan. Sebuah run berdurasi D, selama hidupnya, menyedot \(L\rho D\) unit dari anggaran bersama. Bila sisa anggaran saat run mulai tidak diketahui dan dianggap seragam di [0, B]:
$$P(\text{selesai}) = \max\Big(0,\; 1 - \frac{L\rho D}{B}\Big);$$
bila dianggap eksponensial dengan rata-rata \(\bar B\) (tanpa memori): \(P = e^{-L\rho D/\bar B}\).
Contoh (ilustrasi berlabel, bukan kuota resmi): ρ = 11.000 unit/menit (±330 ribu "token" per riset ±30 menit di log AI Voice) dan B = 8.096.000 (kalibrasi kasar insiden: 16 agent × 11.000 × 46 menit). Untuk D = 55 menit: L = 1 → P = 0,925; L = 4 → 0,701; L = 8 → 0,402; L = 16 → 0 (pasti terputus; \(t^*\) = 46 menit).

**Penurunan 3: makespan saat limit mengikat (kebijakan "tunggu reset").** Total kerja \(U = N(d+d_2)\rho\) unit, anggaran B per jendela W menit, dan pemakaian L jalur cukup cepat untuk menghabiskan B sebelum jendela berakhir (\(B/(L\rho) < W\)). Jumlah jendela yang habis \(n_w = \lfloor U/B \rfloor\) (bila U bukan kelipatan B), sehingga
$$T \approx n_w W + \frac{U - n_w B}{L\rho}.$$
Hanya suku terakhir yang mengecil dengan L. Contoh `harness.py` (N = 16, d + \(d_2\) = 55, ρ = 1, B = 400, W = 300): L = 1 → 880 menit (tidak pernah menyentuh limit karena 300 < 400); L = 2 → 640; L = 4 → 620; L = 8 → 610; L = 16 → 605. Inilah "yang harus disadari" di `lab-antrean-jalur`.

**Berhenti sebelum batas habis.** Tiga praktik bersumber: (1) task budget Anthropic membuat model "finish gracefully (summarize findings, report progress)"; (2) skrip kursus ini berhenti sendiri setelah 3 modul riset (2 modul build) gagal beruntun, karena kegagalan beruntun adalah tanda limit pemakaian, lalu orchestrator menjalankan ulang dengan `args.codes`; (3) Claude Code workflow menghentikan sementara run di limit dan melanjutkannya setelah reset. Aturan praktis kursus: jalankan run besar dengan sisa jendela yang cukup untuk satu putaran penuh semua jalur, atau pastikan setiap agent menulis bertahap.

### 2.7 Verifikasi mandiri dan review independen (`s-verifikasi-mandiri`)

**Intuisi.** Agent yang melaporkan "selesai" sedang membuat klaim, bukan bukti. Harness harus memisahkan *yang mengerjakan* dari *yang memeriksa*, dan sebisa mungkin memeriksa secara mekanis.

**Definisi.** *Verifikasi mandiri* = pemeriksaan hasil oleh mekanisme yang tidak bergantung pada penilaian agent pelaksana atas dirinya sendiri: (a) pemeriksa mekanis (lint, tes, compiler, skema JSON, selftest halaman); (b) agent pemeriksa dengan konteks terpisah dan instruksi skeptis; (c) manusia pada titik kritis.

**Tangga verifikasi (dari murah ke mahal).**
1. *Pemeriksa bentuk*: `tools/lint-research.mjs` (16 heading, anchor, id lab, ≥ 4.000 kata, ≥ 6 URL); skema keluaran pada `agent()`.
2. *Tes perilaku*: tes otomatis, compiler, uji end-to-end di browser (Anthropic: Puppeteer/Playwright MCP; OpenAI: Chrome DevTools Protocol per worktree).
3. *Reviewer independen*: verifikator riset dan reviewer build di swarm ini; evaluator terkalibrasi dengan rubrik (Anthropic Mar 2026).
4. *Grader terkelola*: Claude Managed Agents *outcomes* ("The grader uses a separate context window to avoid being influenced by the main agent's implementation choices"; `max_iterations` default 3, maks 20; hasil `satisfied`, `needs_revision`, `max_iterations_reached`, `failed`, `interrupted`). OpenAI Agents API: `agent.session.input.set_outcome` dengan `outcome.max_iterations` (changelog 14 Des 2026).
5. *QA manusia/orchestrator*: kursus ini mewajibkan orchestrator melihat screenshot sendiri.

**Data proyek ini.** Riset gelombang 1–4 (26 modul): setiap agent riset melaporkan `final` dan lint lolos, tetapi verifikator menemukan klaim salah di 25 modul (2–6 dari 32–40 klaim berisiko di gelombang 1; 2–5 dari 27–51 di gelombang 2; 1–7 dari 27–44 di gelombang 3; 1–3 dari 32–38 di gelombang 4); hanya M11 yang lolos tanpa perbaikan. Ini contoh yang sangat baik untuk halaman: lolos lint ≠ benar.

**Mengapa self-evaluation lemah.** Anthropic (24 Mar 2026): "agents tend to respond by confidently praising the work—even when, to a human observer, the quality is obviously mediocre"; evaluator awal "identify legitimate issues, then talk itself into deciding they weren't a big deal and approve the work anyway". Tetapi "tuning a standalone evaluator to be skeptical turns out to be far more tractable than making a generator critical of its own work". LangChain menemukan model "biased towards their first plausible solution" dan menambahkan middleware checklist sebelum agent selesai.

**Kapan review membantu, kapan hanya menambah biaya.**
- Membantu bila tugas berada di tepi kemampuan model saat itu: Anthropic melihat evaluator memberi "real lift" pada Opus 4.5, tetapi pada Opus 4.6 untuk tugas di dalam batas kemampuan model "the evaluator became unnecessary overhead".
- Membantu bila klaim mudah salah dan mahal bila salah (angka, tanggal, signature, harga).
- Menambah biaya bila reviewer memakai pengetahuan yang sama dengan pelaksana tanpa alat periksa baru (dua model menebak hal yang sama), atau bila pemeriksa mekanis sudah menangkap kelas galat itu.
- Kuantitatif kasar (PLAN §5 proyek ini): verifikasi menambah ±40% dan review ±30% biaya.
Model keputusan sederhana: review sepadan bila \(n_{\text{salah}}\cdot q_{\text{tangkap}}\cdot \text{biaya per galat lolos} > \text{biaya review}\). Contoh ilustratif (label: hitungan contoh, bukan data biaya): biaya riset satu modul R, verifikasi ±0,4R (PLAN §5), verifikator menangkap rata-rata ±3 klaim salah per modul (gelombang 1–4). Review sepadan selama satu klaim salah yang lolos ke pembaca "berharga" lebih dari \(0{,}4R/3 \approx 0{,}13R\). Untuk kursus yang mengutamakan akurasi, syarat ini mudah terpenuhi; untuk draf internal sekali pakai, belum tentu.

**Miskonsepsi wajib: "Hasil agent bisa dipercaya tanpa verifikasi karena ia melaporkan sukses."** Data di atas membantahnya, begitu pula kegagalan Anthropic "declare the job done" dan Carlini: "it is easy to see tests pass and assume the job is done, when this is rarely the case." Klaim sukses harus diubah menjadi artefak yang bisa diperiksa: berkas, hasil tes, skor lint, screenshot.

### 2.8 Platform agent terkelola (`s-platform-terkelola`)

**Definisi.** *Platform agent terkelola* = layanan vendor yang menjalankan harness, sandbox, dan sesi agent di infrastruktur vendor (atau di infrastruktur sendiri dengan antarmuka vendor), sehingga aplikasi hanya mengirim tugas dan menerima peristiwa.

**Apa yang diambil alih (per dokumentasi resmi 24 Des 2026).**

| Fungsi harness | Claude Managed Agents | OpenAI Agents API | Gemini Managed Agents |
|---|---|---|---|
| Loop + tool bawaan | "Pre-built, configurable agent harness"; Bash, operasi berkas, web search/fetch, MCP | "managed Codex harness"; perintah di sandbox, skills, tool/MCP | agent Antigravity: kode, berkas, web di sandbox Linux Google |
| Sesi tahan lama | session + events; riwayat disimpan server; "resume cleanly after pauses" | "durable instance of an agent"; "Resuming a session where it left off" | Interactions API; berkas `/workspace` persisten |
| Pengelolaan konteks | prompt caching, compaction bawaan | compaction (latar belakang default sejak 30 Okt 2026) | — (tidak dicek rinci) |
| Multi-agent | `multiagent_20261001`: subagents, dynamic workflows, advisor | `multi_agent.enabled`, `max_concurrent_subagents` (default 6) | Gemini Helium disebut untuk "parallel subagents" |
| Anggaran | session budget dolar keras | — (tidak ditemukan padanan) | — |
| Verifikasi | outcomes + grader | `set_outcome` + evaluator | — |
| Harga | token + $0,08 per jam sesi `running` | token + tool; sandbox OpenAI tarif container; "no additional fees" | lihat halaman agent |

**Multi-agent dalam satu permintaan.** OpenAI menambahkan Multi-agent ke Responses API sebagai beta bersama GPT-5.6 (changelog 9 Jul 2026) dan menyebutnya lagi untuk GPT-6.1 Sol (29 Sep 2026): "Let the model delegate work to subagents in a Responses API request." Anthropic: satu sesi Managed Agents dapat menjalankan subagent dan workflow run; sebuah workflow run bisa memuat sampai 1.000 agent sepanjang hidupnya dan 64 thread bersamaan.

**Yang tidak diambil alih (tetap tugas Anda).** Dekomposisi tugas yang benar, brief dan rubrik, kepemilikan berkas di filesystem bersama ("Agents that edit the same files must coordinate their changes", OpenAI), anggaran sesuai nilai tugas, dan keputusan kapan multi-agent tidak perlu. Platform juga membawa batasan: Managed Agents tidak memenuhi syarat Zero Data Retention karena sesi stateful (kecuali self-hosted), dan batch discount tidak berlaku untuk sesi.

### 2.9 Studi kasus: swarm yang membangun kursus ini (`s-studi-kasus-swarm`)

**Pipeline (G5).** Rencana (spesifikasi per modul) → riset gelombang N (4 jalur; tiap modul: agent riset → agent verifikasi) → orchestrator menerapkan koreksi ke spesifikasi dan `FACTS.md` → fondasi dan aset → build gelombang N (2 jalur; builder → reviewer → perbaikan sekali bila ada pemblokir) → QA orchestrator (tool QA + melihat screenshot) → gelombang berikutnya. Semua skrip workflow dibangkitkan dari templat, diuji dengan agent tiruan (217 pemeriksaan: batas jalur, urutan tahap, ulang, penghentian, status terblokir).

**Logika skrip (yang ditiru `harness.py`).** Antrean bergulir dengan indeks bersama `next`; riset → bila belum final, satu kali "mode lanjutan" → verifikasi oleh agent lain; `streak` global gagal beruntun; berhenti bila `streak >= STOP_AFTER_FAILS` (3 riset, 2 build); build mengenali status terblokir (`fondasi-belum-siap` menghentikan seluruh build; `riset-belum-final` dan `aset-belum-ada` melewati modul); keluaran agent dibatasi skema JSON.

**Angka nyata.**

| Data | Nilai | Sumber |
|---|---|---|
| Riset AI Voice, 13 modul | 25–39 menit (rata-rata 29,69, median 30); 45–92 tool call (median 55); ±289–363 ribu token per agent | PLAN AI Voice §5 |
| Build AI Voice, 20 modul | 91–210 menit (rata-rata 131,2, median 125,5); 304–849 tool call (median 465) | idem |
| Build AI Image, 22 modul | 31–106 menit (rata-rata 63,91, median 57) | PLAN AI Image §6 |
| Riset proyek ini, gelombang 1–4 | 102 / 121 / 107 / 69 menit; 12 / 16 / 16 / 8 agent; 663 / 1.184 / 1.112 / 613 tool call; ±3,7 / 5,4 / 5,4 / 2,7 juta token | LOG proyek ini |

**Insiden dan perbaikannya** (sidecar `insiden_swarm`).

| Insiden | Angka | Perbaikan yang menjadi aturan |
|---|---|---|
| 20 agent riset paralel (AI Voice, 19 Des) | limit 5 jam akun habis dalam ±46 menit; 11 berkas (6 lengkap, 5 parsial) | batas jalur (riset 4, build 2); tulis per bagian; mode lanjutan |
| 8 agent + pemakaian user (AI Image, 23 Des 23:28) | RAM 16 GB habis | antrean maks proses torch; prioritas CPU rendah |
| Limit 5 jam (AI Image, 24 Des 01:55) | semua agent berhenti; lanjut 03:25 | run dilanjutkan; agent memeriksa berkas yang ada |
| Venv turun versi (AI Voice, 22 Des 20:26) | librosa 1.0.1 → 0.11.0 diam-diam | `uv pip install --dry-run` dulu; paket bentrok ke venv terpisah |
| Glosarium ganda (AI Voice, 23 Des) | Shard/Lhotse Shar/Idempotensi di 3 modul; Formant; LSGAN | `OWNERSHIP.md` sebelum build |
| Scratch saling timpa (AI Image, riset R06) | R06 dirakit dengan teks R03 dan ditandai final | subfolder scratch per agent |
| Proses raksasa (proyek ini, 24 Des 10:02) | 4,8 GB; RAM bebas tinggal 403 MB | batas memori 3 GB per proses (Job Object) |
| Kerja ganda (AI Image, 24 Des 12:44–13:33) | jalur A akan membangun M22 yang sudah dikerjakan | orchestrator menghentikan jalur A |
| Regresi lintas modul (AI Voice, 23 Des 17:57) | selector CSS dari QA M14 merusak ikon M01 | QA ulang semua modul; `:where()` |
| Angka riset ≠ angka skrip (AI Voice M19) | latensi R19 salah karena bug probe | angka skrip dipakai; selisih dicatat |

Pola besar: hampir semua insiden adalah kegagalan **harness** (anggaran, isolasi, kepemilikan, pemulihan), bukan kegagalan model. Setiap perbaikan dikodifikasi di berkas kendali (CLAUDE.md, PLAN, RESEARCH-BRIEF, sitecustomize) sehingga berlaku untuk agent berikutnya. Catatan riset ini sendiri ditulis oleh agent riset gelombang 5 (run `wf_5f27e7b4-7b9`) dengan brief yang memuat semua aturan itu.

### 2.10 Biaya harness (`s-biaya-harness`)

**Rumus.** Untuk setiap agent a dengan model m: token masuk total \(I_a\), dengan porsi cache read \(h_a\) dan porsi cache write \(\omega_a\); token keluar \(O_a\). Dengan pengali tulis w dan baca c (relatif terhadap \(p_{in}\)):
$$C = \sum_a \Big[p_{in}(m_a)\, I_a\big((1-h_a-\omega_a) + c(m_a)\,h_a + w\,\omega_a\big) + p_{out}(m_a)\,O_a\Big] + 0{,}08\cdot\text{jam}_{\text{running}} + 0{,}01\cdot n_{\text{search}}.$$
Dua suku terakhir khusus Claude Managed Agents ($0,08 per jam sesi `running`; web search $10 per 1.000). Cache read: 0,025× (Fable/Mythos 5.1–5.2), 0,05× (Opus/Sonnet 5.5–5.6), 0,1× (lainnya); tulis 1,25× (5 menit) atau 2× (1 jam). Rincian harga milik M45 dan M27.

**Mengapa token masuk agent besar.** Setiap giliran mengirim ulang konteks: dengan awalan S, pertumbuhan g per giliran, n giliran, \(I = nS + g\,n(n-1)/2\) (rumus M27). Contoh n = 50, S = 20.000, g = 3.000 → 4.675.000 token masuk. Tanpa cache, biaya agent didominasi suku ini.

**Contoh resmi (dijalankan ulang, cocok).** Opus 5.6, 1 jam sesi, 50.000 masuk, 15.000 keluar: $0,20 + $0,30 + $0,08 = **$0,58**. Bila 40.000 token masuk adalah cache read: $0,04 + $0,008 + $0,30 + $0,08 = **$0,428**.

**Campuran tier (ilustrasi berlabel; asumsi token: satu agent 3 juta masuk/60 ribu keluar; orchestrator 600 ribu/20 ribu; tiap subagent 900 ribu/25 ribu; cache read 80–85%, cache write 5–8%).**

| Konfigurasi | Biaya per tugas |
|---|---|
| Satu Fable 5.2 | $6,81 |
| Satu Opus 5.6 | $3,66 |
| Opus 5.6 + 4 Opus 5.6 | $6,64 |
| Opus 5.6 + 4 Sonnet 5.6 | $3,76 |
| Opus 5.6 + 4 Haiku 5.5 (prompt ≤ 100K) | $1,05 |
| Opus 5.6 + 4 Haiku 5.5 (prompt > 100K) | $1,68 |
| Opus 5.6 + 4 Opus 5.6 **tanpa cache** | $19,20 |
| GPT-6.3 Astra + 4 GPT-6 Luna | $1,94 |

Pelajaran: (1) cache memotong biaya multi-agent hingga ±3× pada contoh ini ($19,20 → $6,64); (2) subagent murah membuat multi-agent bisa lebih murah dari satu agent mahal walau total token lebih banyak; (3) tier Haiku 5.5 bergantung panjang prompt per permintaan (> 100.000 token dikenai tarif lebih tinggi), jadi konteks subagent yang membengkak menggeser harga.

**Biaya nyata yang dilaporkan.** Harness DAW Anthropic (Opus 4.6): 3 jam 50 menit, $124,70, dengan build putaran 1 saja $71,08 dan tiap QA $3–4. C compiler: ±2.000 sesi, 2 miliar token masuk, 140 juta token keluar, "just under $20,000". Hitungan naif dengan harga daftar Opus 4.6 ($5/$25, tanpa cache) memberi $13.500; artikel tidak merinci selisihnya (§15).

**Aturan praktis memilih tier per peran** (label: aturan praktis): orchestrator dan evaluator di tier yang cukup kuat untuk menilai; pekerja paralel yang mengerjakan subtugas sempit di tier murah; ukur **biaya per tugas selesai**, bukan per token (Anthropic pricing: "Compare the cost per completed task").

## 3. Detail arsitektur & layer

Modul ini tidak punya arsitektur jaringan. Padanannya adalah struktur data dan alur harness.

### 3.1 Lapisan sistem agent (G1)

| Lapisan | Isi | Siapa memiliki | Contoh konkret 2026 |
|---|---|---|---|
| Model | bobot + API inferensi | vendor model | `claude-opus-5-6`, `gpt-6.3-astra`, `gemini-helium` |
| Loop/scaffold | prompt sistem, definisi tool, loop panggil–eksekusi (M32) | pengembang | ReAct loop, mini-SWE-agent (bash saja) |
| Harness | konteks (compaction, cache, reset), memori berkas, izin, sandbox, sesi/checkpoint, anggaran, orkestrasi, verifikasi | pengembang atau platform | Claude Agent SDK, Codex harness, harness swarm kursus ini |
| Platform | infrastruktur sesi, kontainer, penjadwalan, observabilitas, penagihan | vendor platform | Claude Managed Agents, OpenAI Agents API, Gemini Managed Agents |

### 3.2 Bidang kendali berbasis berkas kursus ini (G4)

| Berkas | Peran | Ditulis oleh | Sifat |
|---|---|---|---|
| `_swarm/curriculum/*.md` + `_course.json` | sumber kebenaran rencana | orchestrator | disunting tangan |
| `_swarm/modules.json`, `MODULES.md`, `ANCHORS.md`, `OWNERSHIP.md`, `workflows/*.js` | turunan | `plan.mjs sync` | dibangkitkan, tidak disunting |
| `_swarm/PLAN.md` | aturan dan urutan kerja | orchestrator | rencana |
| `_swarm/STATUS.md` | status per modul | `status.mjs --write` | dihitung dari artefak |
| `_swarm/LOG.md` | jurnal kejadian | orchestrator | hanya-tambah |
| `_swarm/FACTS.md`, `FACTS-RISET.md` | fakta lintas modul / kumpulan otomatis | orchestrator / `collect-facts.mjs` | memori bersama terverifikasi |
| `_swarm/prompts/*.md` | templat brief | orchestrator | dimasukkan ke skrip |
| `research/RNN-*.md`, `research/data/*.json` | artefak riset | agent riset (satu pemilik per berkas) | ditulis bertahap |
| `.work/scratch/<peran>-<kode>/` | ruang kerja sementara | agent pemilik | terisolasi per agent |

### 3.3 Mesin keadaan per modul (skrip workflow riset)

```text
ANTRE --(jalur bebas, next++)--> RISET#1
RISET#1 --final--> VERIFIKASI ;  RISET#1 --belum final/error--> RISET#2 (mode lanjutan)
RISET#2 --final--> VERIFIKASI ;  RISET#2 --gagal--> GAGAL
VERIFIKASI --lolos | lolos-dengan-perbaikan--> SELESAI ; --gagal/error--> GAGAL
SELESAI: streak = 0 ;  GAGAL: streak += 1 ;  streak >= 3 --> HALT (antrean berhenti)
```
Build: BUILD#1 → (blokir? `fondasi-belum-siap` → HALT seluruh build; `riset-belum-final`/`aset-belum-ada` → LEWATI) → BUILD#2 (CONTINUE MODE) → REVIEW → bila `perlu-perbaikan` dengan daftar pemblokir → PERBAIKAN (sekali) → SELESAI/GAGAL; HALT bila streak ≥ 2.

### 3.4 Model objek platform terkelola (24 Des 2026)

| Konsep | Claude Managed Agents | OpenAI Agents API |
|---|---|---|
| Definisi agent | **Agent**: model, system prompt, tools, MCP servers, skills (`/v1/agents`) | **Agent**: model, instructions, tools, MCP servers |
| Tempat jalan | **Environment**: sandbox cloud Anthropic atau self-hosted (`/v1/environments`) | **Environment**: opsional; sandbox OpenAI-hosted, partner, atau self-hosted |
| Instans kerja | **Session** (`/v1/sessions`), id `sesn_…` | **Session**: "durable instance" (`/v1/agents/sessions`) |
| Pesan | **Events**: `user.message`, `user.interrupt`, `user.define_outcome`, peristiwa status (SSE) | **Events and items**: `agent.session.input.message`, `agent.session.input.set_outcome`, item turn |
| Thread anak | session thread per subagent, maks 25 thread anak (thread workflow tidak dihitung) | subagent berbagi filesystem environment; `agent.session.subagent.created` |

### 3.5 Batas resmi workflow run dan subagent (Claude Managed Agents, 24 Des 2026)

| Batas | Nilai | Saat tercapai |
|---|---|---|
| Thread bekerja bersamaan per run | 64 (tidak dijamin) | thread baru menunggu |
| Agent per run sepanjang hidup | 1.000 | run berakhir `thread_limit_error` |
| Umur run | 24 jam default (bisa diatur agent) | `timeout_error` |
| Run terbuka per sesi | 10 default | `max_workflow_runs_error` |
| Thread anak (subagent) per sesi | 25, termasuk yang idle | — |
| Agent terdaftar per daftar `predefined_agents` | 20 | — |
| Kedalaman delegasi | 1 tingkat; run tidak bersarang | 400 bila agent yang dirujuk punya `multiagent` |
| Agent gagal dalam run | biasanya dijalankan sekali lagi di thread baru | bila gagal lagi, program menangani atau run berakhir |

### 3.6 Struktur data `harness.py` (proyek benang merah)

| Objek | Field | Arti |
|---|---|---|
| `Stage` | `name`, `minutes`, `fail_rate`, `retry_minutes` | satu tahap per tugas (kerja, verifikasi, review) |
| `AgentResult` | `ok`, `minutes`, `rate`, `status` | keluaran agent tiruan |
| `UsageLimit` | `budget`, `window`, `policy` ("fail" atau "wait") | batas pemakaian bersama per jendela |
| `RunReport` | `finished`, `pending`, `halted`, `makespan`, `busy`, `idle`, `limit_hits`, `log` | ringkasan run, setara keluaran `research.workflow.js` |

## 4. Kode terverifikasi & referensi fungsi

`meta.fns` modul ini kosong; tidak ada kartu fungsi library yang wajib. Yang wajib: (a) proyek `project/llm_mini/harness.py` yang dijalankan, (b) kode pendamping `code/simulasi_antrean.py`, (c) kartu `kind: 'api'` untuk fitur sesi panjang dan multi-agent vendor (§4.3). Semua kode Python di bawah: Python 3.12.10 (venv proyek), hanya stdlib + `numpy` (lewat `llm_mini.rng`).

### 4.1 `project/llm_mini/harness.py` `[dijalankan]`

Ditulis dan dijalankan di `.work/scratch/riset-M33/` (salinan `project/llm_mini/rng.py` di sebelahnya). Builder menyalin berkas ini apa adanya ke `project/llm_mini/harness.py`; impor relatif `from .rng import Rng` dipakai saat berada di dalam paket.

```python
"""llm_mini.harness - penjadwal jalur (lane scheduler) untuk agent tiruan.

Logikanya mencerminkan skrip workflow kursus ini (_swarm/workflows/research.workflow.js
dan build.workflow.js):

* antrean bergulir: setiap jalur mengambil tugas berikutnya dari indeks bersama ``next``;
* tahap 1 (kerja); bila belum final, SATU kali percobaan ulang "mode lanjutan";
* tahap 2 (verifikasi/review) oleh agent lain, hanya bila tahap 1 berhasil;
* penghentian saat gagal beruntun: ``streak`` global, berhenti bila >= ``stop_after_fails``;
* batas pemakaian (opsional): anggaran bersama per jendela waktu; saat habis, semua agent
  yang sedang berjalan gagal ("usage limit") atau menunggu reset (policy="wait");
* pencatatan: setiap kejadian masuk ``log`` dengan cap waktu simulasi.

Waktu disimulasikan (discrete-event), bukan ``sleep`` sungguhan, sehingga hasilnya
deterministik dan bisa dicocokkan dengan rumus. Tidak ada model yang dipanggil.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple


# ----------------------------------------------------------------------------- RNG
try:                                   # di dalam paket: project/llm_mini/rng.py (replika IMG.rng)
    from .rng import Rng
except ImportError:                    # dijalankan sebagai skrip lepas
    from rng import Rng


# ----------------------------------------------------------------------------- data
@dataclass
class AgentResult:
    ok: bool                 # True = status "final" / "selesai" / verdict lolos
    minutes: float           # durasi jam-dinding agent ini
    rate: float = 0.0        # unit pemakaian per menit selama agent berjalan
    status: str = ""         # teks status untuk log


@dataclass
class Stage:
    name: str                # mis. "riset", "verifikasi", "build", "review"
    minutes: float           # durasi rata-rata
    fail_rate: float = 0.0   # peluang agent tahap ini gagal (tanpa limit)
    retry_minutes: Optional[float] = None  # durasi percobaan ulang (default: minutes/2)


@dataclass
class UsageLimit:
    budget: float            # unit pemakaian per jendela
    window: float            # panjang jendela (menit); jendela pertama mulai t = 0
    policy: str = "fail"     # "fail": agent berjalan gagal; "wait": agent menunggu reset


@dataclass
class RunReport:
    finished: List[str]
    pending: List[str]
    halted: bool
    makespan: float
    busy: float              # menit-jalur yang terpakai agent
    idle: float              # menit-jalur menganggur sampai makespan
    limit_hits: List[float]  # waktu (menit) batas pemakaian tercapai
    log: List[str] = field(default_factory=list)


# ----------------------------------------------------------------------------- agent tiruan
def make_fake_agent(stages: List[Stage], seed: int = 1, rate: float = 1.0,
                    plan: Optional[Dict[Tuple[str, str, int], AgentResult]] = None):
    """Agent tiruan: hasil diambil dari ``plan`` bila ada, kalau tidak dari RNG berbenih.

    plan[(nama_tahap, kode_tugas, percobaan)] = AgentResult(...)
    """
    rnd = Rng(seed).uniform
    by_name = {s.name: s for s in stages}

    def agent(stage: str, code: str, attempt: int) -> AgentResult:
        if plan and (stage, code, attempt) in plan:
            return plan[(stage, code, attempt)]
        s = by_name[stage]
        minutes = s.minutes if attempt == 1 else (s.retry_minutes if s.retry_minutes is not None else s.minutes / 2)
        ok = rnd() >= s.fail_rate
        return AgentResult(ok=ok, minutes=minutes, rate=rate, status="final" if ok else "parsial")

    return agent


# ----------------------------------------------------------------------------- penjadwal
def run_lanes(tasks: List[str], lanes: int, stages: List[Stage], agent,
              stop_after_fails: int = 3, retry_once: bool = True,
              limit: Optional[UsageLimit] = None) -> RunReport:
    """Jalankan antrean bergulir pada ``lanes`` jalur. stages[0] = kerja, stages[1:] = pemeriksa."""
    lanes = max(1, min(lanes, len(tasks)))
    log: List[str] = []
    st = {"next": 0, "streak": 0, "halted": False}
    finished: List[str] = []
    done: Dict[str, bool] = {}
    limit_hits: List[float] = []
    now = [0.0]

    def say(msg: str) -> None:
        log.append(f"[{now[0]:7.1f} mnt] {msg}")

    def lane_proc(name: str):
        """Generator per jalur; ``r = yield (tahap, kode, percobaan)`` = jalankan satu agent."""
        while st["next"] < len(tasks) and not st["halted"]:
            code = tasks[st["next"]]
            st["next"] += 1
            work = stages[0].name
            r = yield (work, code, 1)
            if not r.ok and retry_once:
                say(f"{code}: {work} belum final ({r.status}); dilanjutkan sekali lagi")
                r = yield (work, code, 2)
            ok, notes = r.ok, []
            for s in stages[1:]:
                if not ok:
                    break
                v = yield (s.name, code, 1)
                notes.append(f"{s.name}: {v.status}")
                ok = v.ok
            done[code] = ok
            if ok:
                finished.append(code)
            st["streak"] = 0 if ok else st["streak"] + 1
            say(f"{code}: {'selesai' if ok else 'BELUM SELESAI'} di jalur {name} ({len(done)}/{len(tasks)})"
                + (" · " + ", ".join(notes) if notes else ""))
            if st["streak"] >= stop_after_fails and not st["halted"]:
                st["halted"] = True
                say(f"{stop_after_fails} tugas berturut-turut gagal (kemungkinan limit pemakaian). Antrean dihentikan.")

    # agent berjalan: nomor jalur -> dict(begin, end, rate, res)
    running: Dict[int, dict] = {}
    gens = {}
    usage = {"used": 0.0, "win_start": 0.0, "blocked_until": None}
    busy = [0.0]

    def launch(k: int, req) -> None:
        stage, code, attempt = req
        res = agent(stage, code, attempt)
        blocked = usage["blocked_until"] is not None and now[0] < usage["blocked_until"]
        if limit and blocked and limit.policy == "fail":
            res = AgentResult(ok=False, minutes=0.0, rate=0.0, status="error: usage limit")
        running[k] = {"end": now[0] + res.minutes, "rate": res.rate, "res": res, "begin": now[0]}

    def resume(k: int, res: AgentResult) -> None:
        name, g = gens[k]
        try:
            req = g.send(res)
            launch(k, req)
        except StopIteration:
            pass

    for k in range(lanes):
        g = lane_proc(chr(65 + k))
        gens[k] = (chr(65 + k), g)
        try:
            launch(k, next(g))
        except StopIteration:
            pass

    INF = float("inf")
    while running:
        paused = limit is not None and limit.policy == "wait" and usage["blocked_until"] is not None
        if paused:  # semua agent menunggu reset jendela; kerja yang sudah dikerjakan tidak hilang
            t_reset = usage["blocked_until"]
            for a in running.values():
                a["end"] += t_reset - now[0]
            now[0] = t_reset
            usage.update(used=0.0, win_start=t_reset, blocked_until=None)
            say("jendela pemakaian reset; agent yang menunggu melanjutkan")
            continue
        total_rate = sum(a["rate"] for a in running.values() if a["end"] > now[0])
        t_finish = min(a["end"] for a in running.values())
        t_win = usage["win_start"] + limit.window if limit else INF
        t_hit = INF
        if limit and total_rate > 0:
            t_hit = now[0] + max(0.0, limit.budget - usage["used"]) / total_rate
        t_evt = min(t_finish, t_win, t_hit)
        dt = t_evt - now[0]
        if limit:
            usage["used"] += total_rate * dt
        busy[0] += dt * sum(1 for a in running.values() if a["end"] > now[0] - 1e-12)
        now[0] = t_evt
        if t_hit <= t_finish and t_hit <= t_win and t_hit < INF:
            limit_hits.append(now[0])
            usage["blocked_until"] = t_win
            say(f"BATAS PEMAKAIAN tercapai; jendela reset pada {t_win:.1f} mnt")
            if limit.policy == "fail":
                for a in running.values():
                    a["end"] = now[0]
                    a["res"] = AgentResult(ok=False, minutes=now[0] - a["begin"], rate=0.0,
                                           status="error: usage limit")
            continue
        if t_win <= t_finish and t_win < INF:
            usage.update(used=0.0, win_start=t_win)
            if usage["blocked_until"] is not None and now[0] >= usage["blocked_until"]:
                usage["blocked_until"] = None
            continue
        # selesaikan agent yang berakhir pada now (urut nomor jalur agar deterministik)
        for k in sorted(k for k, a in running.items() if a["end"] <= now[0] + 1e-12):
            a = running.pop(k)
            resume(k, a["res"])

    pending = [c for c in tasks if c not in finished]
    say(f"Berhenti: {len(finished)} selesai, {len(pending)} belum" + (f" ({', '.join(pending)})" if pending else ""))
    makespan = now[0]
    return RunReport(finished=finished, pending=pending, halted=st["halted"], makespan=makespan,
                     busy=busy[0], idle=lanes * makespan - busy[0], limit_hits=limit_hits, log=log)


# ----------------------------------------------------------------------------- rumus pembanding
def makespan_formula(n: int, lanes: int, stage_minutes: List[float]) -> float:
    """Durasi deterministik, tanpa gagal: ceil(N/L) * (d1 + d2 + ...)."""
    return math.ceil(n / lanes) * sum(stage_minutes)


def selftest() -> List[Tuple[str, bool, str]]:
    out = []
    for n, L, ds in [(8, 4, [30, 25]), (6, 4, [30, 25]), (4, 4, [30, 25]), (8, 2, [140, 40]), (47, 2, [140, 40]), (5, 1, [10])]:
        stages = [Stage("kerja", ds[0])] + [Stage(f"cek{k}", d) for k, d in enumerate(ds[1:])]
        rep = run_lanes([f"M{i:02d}" for i in range(n)], L, stages, make_fake_agent(stages))
        f = makespan_formula(n, L, ds)
        out.append((f"N={n} L={L} d={ds}", abs(rep.makespan - f) < 1e-9, f"sim {rep.makespan:g} vs rumus {f:g}"))
    return out


PRESETS = {
    # durasi dari log kursus tetangga dan PLAN §5 proyek ini (lihat catatan riset R33 §5)
    "riset": dict(lanes=4, stages=[Stage("riset", 30), Stage("verifikasi", 25)], stop_after_fails=3),
    "build": dict(lanes=2, stages=[Stage("build", 140), Stage("review", 40)], stop_after_fails=2),
}


def demo() -> None:
    tasks = [f"M{i:02d}" for i in range(6, 14)]           # gelombang 2: M06-M13
    for name, p in PRESETS.items():
        rep = run_lanes(tasks, p["lanes"], p["stages"], make_fake_agent(p["stages"]),
                        stop_after_fails=p["stop_after_fails"])
        print(f"{name}: makespan {rep.makespan:g} mnt, idle {rep.idle:g} menit-jalur, selesai {len(rep.finished)}/8")
    p = PRESETS["riset"]
    lim = UsageLimit(budget=150, window=300, policy="fail")
    rep = run_lanes(tasks, p["lanes"], p["stages"], make_fake_agent(p["stages"]), limit=lim)
    print(f"riset + limit 150 unit/300 mnt (fail): berhenti {rep.makespan:g} mnt, halted={rep.halted}, "
          f"selesai {len(rep.finished)}/8")
    print("\n".join(rep.log))


if __name__ == "__main__":
    for name, ok, msg in selftest():
        print(("LOLOS " if ok else "GAGAL ") + name + " -> " + msg)
    demo()
```

Keluaran nyata (`PYTHONIOENCODING=utf-8 python harness.py`, 24 Des 2026):

```text
LOLOS N=8 L=4 d=[30, 25] -> sim 110 vs rumus 110
LOLOS N=6 L=4 d=[30, 25] -> sim 110 vs rumus 110
LOLOS N=4 L=4 d=[30, 25] -> sim 55 vs rumus 55
LOLOS N=8 L=2 d=[140, 40] -> sim 720 vs rumus 720
LOLOS N=47 L=2 d=[140, 40] -> sim 4320 vs rumus 4320
LOLOS N=5 L=1 d=[10] -> sim 50 vs rumus 50
riset: makespan 110 mnt, idle 0 menit-jalur, selesai 8/8
build: makespan 720 mnt, idle 0 menit-jalur, selesai 8/8
riset + limit 150 unit/300 mnt (fail): berhenti 37.5 mnt, halted=True, selesai 0/8
[   37.5 mnt] BATAS PEMAKAIAN tercapai; jendela reset pada 300.0 mnt
[   37.5 mnt] M06: BELUM SELESAI di jalur A (1/8) · verifikasi: error: usage limit
[   37.5 mnt] M07: BELUM SELESAI di jalur B (2/8) · verifikasi: error: usage limit
[   37.5 mnt] M08: BELUM SELESAI di jalur C (3/8) · verifikasi: error: usage limit
[   37.5 mnt] 3 tugas berturut-turut gagal (kemungkinan limit pemakaian). Antrean dihentikan.
[   37.5 mnt] M09: BELUM SELESAI di jalur D (4/8) · verifikasi: error: usage limit
[   37.5 mnt] M10: riset belum final (error: usage limit); dilanjutkan sekali lagi
[   37.5 mnt] M11: riset belum final (error: usage limit); dilanjutkan sekali lagi
[   37.5 mnt] M10: BELUM SELESAI di jalur A (5/8)
[   37.5 mnt] M11: BELUM SELESAI di jalur B (6/8)
[   37.5 mnt] Berhenti: 0 selesai, 8 belum (M06, M07, M08, M09, M10, M11, M12, M13)
```

Yang perlu dijelaskan di halaman tentang log ini: limit tercapai di tengah verifikasi (riset 30 menit sudah selesai, kerja itu tidak hilang **bila** agent riset menulis berkasnya); jalur A dan B sempat mengambil M10 dan M11 sebelum `halted` aktif, persis seperti `Promise.all` di skrip JavaScript; M12 dan M13 tidak pernah dimulai. Skenario tambahan yang dijalankan (`labvectors.py`): percobaan ulang M02 (gagal 30 menit lalu lanjutan 15 menit) memberi makespan 125 menit dan busy 455 menit-jalur; kebijakan "wait" dengan limit 150/300 memberi makespan 635 menit (limit tercapai pada 37,5 dan 337,5 menit) dengan busy tetap 440.

Jebakan untuk builder:
- Fungsi ini **mensimulasikan** waktu; jangan diganti `time.sleep` atau `asyncio.sleep` (urutan selesai akan bergantung pada jadwal OS dan hasil tidak deterministik).
- Urutan penyelesaian pada waktu sama memakai nomor jalur (A sebelum B). Port JavaScript (`SIM.lanes`) wajib memakai aturan seri yang sama agar vektor uji cocok.
- `stop_after_fails` di skrip proyek: 3 untuk riset, 2 untuk build.
- `-I` (mode isolasi Python) mengabaikan `PYTHONIOENCODING`; pada konsol Windows tanda "·" bisa tampil sebagai "�".

### 4.2 `code/simulasi_antrean.py` (rumus vs simulasi) `[dijalankan]`

```python
"""Simulasi antrean jalur vs rumus (kode pendamping M33). Jalankan dari folder ini: python simulasi_antrean.py"""
import math
from harness import Stage, UsageLimit, run_lanes, make_fake_agent


def rumus_T(N, L, d, d2):                      # deterministik, tanpa limit
    return math.ceil(N / L) * (d + d2)


def rumus_T_limit(N, L, d, d2, rho, B, W):      # kebijakan "tunggu reset"; berlaku bila B/(L*rho) < W
    U = N * (d + d2) * rho
    if B / (L * rho) >= W:
        return None
    n_w = math.floor(U / B) if U % B else U // B - 1
    return n_w * W + (U - n_w * B) / (L * rho)


R = [Stage("riset", 30), Stage("verifikasi", 25)]
print(f"{'N':>3} {'L':>3} {'rumus':>7} {'simulasi':>9} {'idle':>6}")
for N, L in [(8, 1), (8, 2), (8, 4), (8, 8), (6, 4), (47, 4)]:
    rep = run_lanes([f"M{i:02d}" for i in range(N)], L, R, make_fake_agent(R))
    print(f"{N:>3} {L:>3} {rumus_T(N, L, 30, 25):>7g} {rep.makespan:>9g} {rep.idle:>6g}")

print("\nDengan batas pemakaian (B=400 unit per W=300 menit, rho=1, kebijakan tunggu), N=16:")
print(f"{'L':>3} {'rumus':>7} {'simulasi':>9}  limit tercapai pada")
for L in (1, 2, 4, 8, 16):
    rep = run_lanes([f"M{i:02d}" for i in range(16)], L, R, make_fake_agent(R), limit=UsageLimit(400, 300, "wait"))
    f = rumus_T_limit(16, L, 30, 25, 1.0, 400, 300)
    f_txt = f"{f:g}" if f is not None else f"{rumus_T(16, L, 30, 25):g}*"
    print(f"{L:>3} {f_txt:>7} {rep.makespan:>9g}  {rep.limit_hits}")
print("* limit tidak pernah mengikat: rumus tanpa limit")
```

Keluaran nyata:

```text
  N   L   rumus  simulasi   idle
  8   1     440       440      0
  8   2     220       220      0
  8   4     110       110      0
  8   8      55        55      0
  6   4     110       110    110
 47   4     660       660     55

Dengan batas pemakaian (B=400 unit per W=300 menit, rho=1, kebijakan tunggu), N=16:
  L   rumus  simulasi  limit tercapai pada
  1    880*       880  []
  2     640       640  [200.0, 500.0]
  4     620       620  [100.0, 400.0]
  8     610       610  [50.0, 350.0]
 16     605       605  [25.0, 325.0]
* limit tidak pernah mengikat: rumus tanpa limit
```

Asumsi rumus limit: semua L jalur tetap sibuk sampai kerja habis. Bila sisa kerja terkumpul di tugas yang lebih sedikit dari L, makespan nyata lebih besar dari rumus; simulasi tetap benar.

Skrip pendukung riset (tidak dikirim ke halaman, tetapi angkanya dipakai): `formulas.py` (rumus §2, Monte Carlo) dan `labvectors.py` (vektor uji §7), keduanya `[dijalankan]` di `.work/scratch/riset-M33/`.

### 4.3 Kartu `kind: 'api'`: sesi panjang dan multi-agent (dokumentasi dibuka 24 Des 2026) `[tidak dijalankan: API berbayar]`

Nama parameter disalin dari dokumentasi resmi. Contoh request resmi Anthropic pada tanggal ini memakai header `anthropic-version: 2026-10-21`.

**K1 · Claude Managed Agents: membuat sesi** — `POST /v1/sessions` · beta `managed-agents-2026-04-01` · doc https://platform.claude.com/docs/en/managed-agents/sessions dan /overview

| Parameter | Tipe | Default | Arti |
|---|---|---|---|
| `agent` | string id atau objek `{type, id, version}` | — | agent yang dibuat lewat `/v1/agents` (model, system, tools, MCP, skills) |
| `environment_id` | string | — | sandbox cloud Anthropic atau self-hosted |
| `budget` | `{"type": "limit", "max_list_cost": {"amount": "<sen>", "currency": "USD"}}` | tidak ada | batas dolar keras; dipasang saat pembuatan sesi (halaman workflow-runs menyebut budget bisa dinaikkan atau dihapus kemudian; caranya belum dicek, jangan tulis "tidak bisa diubah"); `amount` = sen bulat sebagai string ("125" = $1,25) |

Return: objek session (id `sesn_…`, status `running`/`idle`/`rescheduling`/`terminated`). Interaksi lewat events (SSE): `user.message`, `user.interrupt`, `user.define_outcome`. Jebakan: tidak memenuhi syarat ZDR/HIPAA (kecuali self-hosted); diskon Batch tidak berlaku; runtime $0,08/jam hanya saat `running`.

**K2 · Claude Managed Agents: blok `multiagent`** — pada definisi agent · doc https://platform.claude.com/docs/en/managed-agents/multiagent-orchestration

| Field | Nilai | Arti |
|---|---|---|
| `type` | `"multiagent_20261001"` (Bedrock: hanya `coordinator`) | mengaktifkan subagents, workflows, advisor |
| `subagents.predefined_agents` | daftar id agent atau `{"type": "self"}` | agent yang boleh dipanggil; maks 20 |
| `subagents.inline_agents` / `workflows.inline_agents` | `{"type": "disabled"}` untuk mematikan | agent tak tersimpan yang didefinisikan saat delegasi |
| `workflows` | `{"type": "enabled", ...}` | dynamic workflows (program yang menjalankan banyak agent dalam fase) |

Jebakan: delegasi hanya satu tingkat; maks 25 thread anak per sesi termasuk yang idle; semua agent berbagi sandbox, filesystem, dan kredensial; advisor hanya bisa dikonsultasi thread utama dan ditagih dengan tarif model advisor.

**K3 · Claude Managed Agents: workflow run** — doc https://platform.claude.com/docs/en/managed-agents/workflow-runs. Peristiwa: `workflow_run.created`, `workflow_run.status_running`, `workflow_run.status_idle`, `workflow_run.phase_started`/`phase_ended`, `workflow_run.status_ended` (dengan `result`). Galat: `timeout_error`, `program_error`, `thread_limit_error`, `max_workflow_runs_error`, `unknown_error`. Batas di §3.5. Jebakan: tidak ada langkah persetujuan sebelum run mulai; program yang menangani kegagalan agent tetap bisa berakhir `completed`, jadi minta agent melaporkan apa yang gagal; kode workflow tidak terlihat oleh klien kecuali diminta dari agent.

**K4 · Claude Managed Agents: outcomes** — event `user.define_outcome` dengan rubrik markdown (wajib) · doc https://platform.claude.com/docs/en/managed-agents/define-outcomes

| Field | Default | Arti |
|---|---|---|
| rubrik | — | kriteria per butir; teks inline atau berkas Files API |
| `max_iterations` | 3 (maks 20) | jumlah siklus grader–revisi |

Return per siklus: `span.outcome_evaluation_end` dengan `result` ∈ {`satisfied`, `needs_revision`, `max_iterations_reached`, `failed`, `interrupted`} dan `explanation`.

**K5 · Anthropic task budgets** (istilah *Anggaran tugas* milik modul ini) — `output_config.task_budget` pada Messages API · beta `task-budgets-2026-03-13` · doc https://platform.claude.com/docs/en/build-with-claude/task-budgets

| Field | Tipe | Default | Arti |
|---|---|---|---|
| `type` | `"tokens"` | — | satuan anggaran |
| `total` | int ≥ 20.000 | — | anggaran untuk seluruh loop agent (thinking, tool call, hasil tool, keluaran) |
| `remaining` | int | = `total` | untuk melanjutkan anggaran setelah compaction buatan sendiri |

Sifat: anjuran ("The API does not stop Claude at the budget"); hitung mundur disuntikkan server dan hanya terlihat model; mengubah `remaining` tiap permintaan merusak cache prefix. Tidak tersedia di Claude Code, Cowork, dan Managed Agents (pakai session budget). Model yang didukung termasuk `claude-fable-5-2`, `claude-opus-5-6`, `claude-sonnet-5-6`, `claude-haiku-5-5`.

**K6 · OpenAI Agents API: membuat sesi** — `client.beta.agents.sessions.create(...)` (`POST /v1/agents/sessions`), beta publik sejak 10 Sep 2026 · doc https://developers.openai.com/api/docs/guides/agents-api/overview dan /multi-agent

| Parameter | Contoh resmi | Arti |
|---|---|---|
| `agent.model` | `"gpt-6-astra"` (contoh dokumentasi) | model agent utama |
| `agent.instructions` | teks | instruksi; model subagent bisa diminta lewat teks instruksi (bukan allowlist) |
| `agent.tools` | `programmatic_tool_calling`, `mcp`, `web_search`, … | tool; subagent tidak mendukung function tools |
| `agent.multi_agent` | `{"enabled": true, "max_concurrent_subagents": 4}` | delegasi; default konkurensi 6 di luar koordinator |
| `environment` | `{"type": "self_hosted", "workspace_directory": "/workspace"}` atau `"none"` | koordinator dan subagent berbagi filesystem |
| `input` | daftar pesan | tugas pertama |

Peristiwa delegasi: `agent.session.subagent.created`; item `create_subagent_call`, `send_subagent_input_call`, `wait_for_subagents_call`, `interrupt_subagent_call`. Jebakan: "A completed create or wait action does not mean the subagent finished its task"; stream tidak memutar ulang peristiwa yang terlewat.

**K7 · OpenAI Agents API: outcome dan idempotensi** — `agent.session.input.set_outcome` dengan `outcome.input` dan `outcome.max_iterations` (changelog 14 Des 2026; `max_iterations: 2` = satu revisi). Header `Idempotency-Key` untuk pesan ke sesi yang ada (jendela putar ulang 24 jam); **tidak** menjamin satu sesi pada pembuatan sesi.

**K8 · Claude Code dynamic workflows (`Workflow`)** — skrip JavaScript dengan `agent(prompt, opts)`, `parallel()`, `pipeline()` · doc https://code.claude.com/docs/en/workflows

| Batas/opsi | Nilai | Catatan |
|---|---|---|
| agent bersamaan | 16 default (lebih sedikit bila CPU yang tersedia sedikit) | `CLAUDE_CODE_WORKFLOW_MAX_CONCURRENT_AGENTS` 1–256 (v2.1.269+) |
| `agent()` per run | 1.000 | mencegah loop liar |
| item per `parallel()`/`pipeline()` | 4.096 | ditolak bila lebih |
| `stallMs` | per agent | jendela macet; restart maksimal 5 kali |
| jeda prefix fan-out | 5.000 ms | `CLAUDE_CODE_WORKFLOW_PREFIX_STAGGER_MS`; agen berprefix sama membaca cache agen pertama |
| peringatan ukuran | > 25 agent atau proyeksi > 1,5 juta token | anjuran, tidak membatasi |

Resume: hasil agent disimpan; saat diluncurkan ulang, agent selesai mengembalikan hasil tersimpan sampai prompt pertama yang berbeda. Tanpa `import()`, tanpa akses filesystem langsung dari skrip, tanpa input pengguna di tengah run.

**K9 · Gemini Managed Agents** — Interactions API; agent `antigravity-preview-09-2026` (rilis 17 Sep 2026, menggantikan `antigravity-preview-05-2026`) dan Deep Research · doc https://ai.google.dev/gemini-api/docs/agents. "A single API call provisions a Linux sandbox where the agent reasons, executes code, manages files, and browses the web autonomously." Dashboard Managed Agents di AI Studio sejak 8 Des 2026 (konfigurasi, trigger Cron/Webhook, interaksi, berkas `/workspace`). Parameter rinci tidak diriset (kartu singkat).

### Kartu tambahan dari kode modul (orchestrator, gelombang 5)

**`anthropic.managed_agents.workflow_runs`**: rangkaian event `workflow_run.created → workflow_run.status_running → workflow_run.phase_started / phase_ended → workflow_run.status_idle → workflow_run.status_ended {result}` (dokumentasi resmi platform.claude.com/docs/en/managed-agents/workflow-runs (§3.5), dibaca riset 24 Des 2026 menurut kartu M33; tidak dijalankan karena API berbayar; kartu ditambahkan orchestrator 26 Des 2026).

**`gemini.managed_agents`**: agent terkelola Google, mis. `antigravity-preview-09-2026` atau Deep Research, dipanggil lewat Interactions API (ringkasan dokumentasi ai.google.dev/gemini-api/docs/agents dan catatan rilis, dibaca riset 24 Des 2026 menurut kartu M33; tidak dijalankan; kartu ditambahkan orchestrator 26 Des 2026).

**`math.exp`**: `exp(x, /)` (signature dicek di venv kursus (torch 2.16.0+cpu, numpy 2.5.5, pandas 3.1.2, pydantic 2.14.4, Python 3.12.10); kartu ditambahkan orchestrator 26 Des 2026 setelah builder M33 memakainya). e pangkat x; dipakai `code/rumus_harness.py` untuk peluang selesai sebelum batas pemakaian tercapai.

## 5. Angka penting & praktik industri

### 5.1 Angka bersumber

| Angka | Nilai | Sumber, tanggal |
|---|---|---|
| Token agent vs chat | agent ±4×, multi-agent ±15× token percakapan | Anthropic, multi-agent research system, 13 Jun 2025 |
| Faktor yang menjelaskan varians BrowseComp | token 80%; token + jumlah tool call + model = 95% | idem |
| Multi-agent vs tunggal (eval riset internal) | +90,2% (lead Opus 4 + subagent Sonnet 4 vs Opus 4) | idem |
| Aturan alokasi upaya dalam prompt lead | 1 agent 3–10 tool call (fakta sederhana); 2–4 subagent × 10–15 call (perbandingan); > 10 subagent (riset kompleks) | idem |
| Paralelisasi | 3–5 subagent paralel + 3+ tool paralel memangkas waktu riset kompleks hingga 90% | idem |
| Ringkasan balik subagent | "often 1,000-2,000 tokens" | Anthropic, context engineering, 29 Sep 2025 |
| Arsitektur vs tugas | +80,8% (finansial terdekomposisi) sampai −70,0% (perencanaan sekuensial); 260 konfigurasi; prediksi arsitektur terbaik 87% | Kim dkk., arXiv 2512.08296 v3, 8 Apr 2026 |
| Mode gagal multi-agent | 14 mode, 3 kategori; 1.600+ jejak, 7 framework; kappa 0,88 | Cemri dkk., arXiv 2503.13657 v3 |
| Evaluasi agent terstandar | 21.730 rollout, 9 model, 9 benchmark, ±$40.000; 2,5 miliar token log | Kapoor dkk., HAL, arXiv 2510.11977 (13 Okt 2025) |
| Harness tunggal vs penuh (game maker, Opus 4.5) | 20 mnt/$9 vs 6 jam/$200 | Anthropic, 24 Mar 2026 |
| Harness v2 (DAW, Opus 4.6) | 3 jam 50 mnt, $124,70 | idem |
| Tim agent paralel (C compiler, Opus 4.6) | 16 agent, ±2.000 sesi, 2 minggu, 2 miliar token masuk, 140 juta keluar, < $20.000, 100.000 baris | Anthropic, 5 Feb 2026 |
| Repositori tanpa kode manual | ±1 juta baris, ±1.500 PR, 3 insinyur, 3,5 PR/insinyur/hari, 5 bulan | OpenAI, 11 Feb 2026 |
| Harness saja, model tetap (Terminal Bench 2.0, 89 tugas) | 52,8% → 66,5%; xhigh saja 53,9%, high 63,6% | LangChain, 17 Feb 2026 |
| ARC-AGI-3 Opus 5.6 | Standard 86,6%, Adapter 100,0%; per effort Standard 76,6–86,6% vs Adapter 97,8–100% | arcprize.org, dibaca 24 Des 2026 |
| Managed Agents TTFT | p50 turun ±60%, p95 turun > 90% setelah brain/hands dipisah | Anthropic, 8 Apr 2026 |
| Runtime Managed Agents | $0,08 per jam sesi `running`; web search $10 per 1.000 | platform.claude.com pricing, 24 Des 2026 |
| Batas Managed Agents | 25 thread anak; 64 thread/run; 1.000 agent/run; umur run 24 jam; 10 run terbuka | docs Managed Agents, 24 Des 2026 |
| Batas OpenAI Agents API | `max_concurrent_subagents` default 6; idempotency 24 jam | docs OpenAI, 24 Des 2026 |
| Batas Claude Code workflows | 16 agent bersamaan default; 1.000 `agent()`; 4.096 item; restart macet ≤ 5 | code.claude.com, 24 Des 2026 |
| Task budget minimum | 20.000 token | platform.claude.com, 24 Des 2026 |
| Outcomes Managed Agents | `max_iterations` default 3, maks 20 | idem |
| Harga daftar (per 1 juta token masuk/keluar) | Fable 5.2 $8/$40; Opus 5.6 $4/$20; Sonnet 5.6 $2/$10; Haiku 5.5 $0,10/$0,50 (≤ 100K), $0,50/$2,50 (> 100K); Batch −50% | idem; OpenAI dari sidecar R27 |

### 5.2 Angka dari log proyek sendiri (data primer studi kasus)

| Angka | Nilai | Sumber |
|---|---|---|
| Durasi riset per modul (AI Voice, n = 13) | rata-rata 29,69 mnt, sd 3,92, rentang 25–39 | PLAN AI Voice §5 |
| Tool call riset per modul | median 55, rentang 45–92 | idem |
| Durasi build per modul (AI Voice, n = 20) | rata-rata 131,2 mnt, median 125,5, rentang 91–210 | idem |
| Tool call build per modul | median 465, rentang 304–849 | idem |
| Durasi build per modul (AI Image, n = 22) | rata-rata 63,91 mnt, median 57, rentang 31–106 | PLAN AI Image §6 |
| Gelombang riset proyek ini | 102/121/107/69 menit; per agent ±55–77 tool call, ±310–340 ribu token dilaporkan | LOG proyek ini |
| Klaim salah yang ditemukan verifikator | 1–7 per modul; 25 dari 26 modul | idem |
| Limit akun | 20 agent → habis ±46 menit (AI Voice); 6 riset + 2 build → habis setelah ±3 jam 14 menit (AI Image 22:41 → 01:55) | PLAN kedua kursus |
| Perkiraan proyek | riset ±30 + verifikasi ±25 mnt per modul; build ±140 + review ±40 mnt; verifikasi +40% dan review +30% biaya | PLAN §5 proyek ini |

### 5.3 Praktik industri (label: aturan praktis, kecuali disebut sumbernya)

1. **Mulai dari yang paling sederhana.** "Find the simplest solution possible, and only increase complexity when needed" (Anthropic, Des 2024). Ukur dulu satu agent dengan harness yang baik sebelum menambah agent.
2. **Hapus komponen harness saat model membaik.** Uji satu komponen per kali (Anthropic Mar 2026: penyederhanaan radikal gagal; menghapus satu per satu berhasil).
3. **Status dari artefak, bukan dari laporan.** Kursus ini: `status.mjs`; Anthropic: field `passes` di JSON yang hanya boleh diubah setelah uji.
4. **Tulis bertahap dan idempoten.** Kerangka dulu, isi per bagian, cek berkas sebelum mulai (kursus ini; Anthropic "clean state" + git commit per fitur).
5. **Batasi konkurensi menurut sumber daya yang paling langka** (limit akun, RAM, rate limit), bukan menurut jumlah tugas. Kursus ini: riset 4, build 2, torch 2 slot, memori 3 GB per proses.
6. **Hentikan otomatis saat gagal beruntun**: tanda limit pemakaian atau lingkungan rusak (skrip kursus ini).
7. **Pisahkan pelaksana dan pemeriksa**, dan beri pemeriksa alat yang tidak dimiliki pelaksana (browser, tes, sumber primer).
8. **Ukur biaya per tugas selesai**, tidak per token; jalankan potongan kecil dulu (Claude Code workflows: "run the workflow on a small slice first").
9. **Jaga awalan prompt stabil** agar cache bekerja di fan-out (Claude Code menahan agent berprefix sama sampai respons pertama mulai; M27 untuk detail cache).
10. **Peta pendek + pengetahuan di repositori**: AGENTS.md/CLAUDE.md ±100 baris yang menunjuk ke dokumen (OpenAI).

## 6. Perkembangan terbaru 2025–2026

Urut waktu; semua dibuka di sumber primer pada 24 Des 2026 kecuali disebut lain.

| Tanggal | Peristiwa | Mengapa penting |
|---|---|---|
| 19 Des 2024 | Anthropic "Building effective agents": workflow vs agent, lima pola | kosakata pola orkestrasi; kini halaman itu sendiri menunjuk ke Managed Agents sebagai pendekatan terbaru |
| 17 Mar 2025 (v3 26 Okt 2025) | Cemri dkk., MAST | taksonomi kegagalan multi-agent |
| 12 Jun 2025 | Cognition, "Don't Build Multi-Agents" | dua prinsip berbagi konteks; argumen kontra |
| 13 Jun 2025 | Anthropic multi-agent research system | data 90,2%, 4×/15× token, delegasi |
| 29 Sep 2025 | Anthropic context engineering untuk agent; memory tool beta (bersama Sonnet 4.5) | compaction, catatan terstruktur, subagent |
| 13 Okt 2025 | HAL (Kapoor dkk.) | evaluasi tiga dimensi: model × scaffold × benchmark, dengan biaya |
| 26 Nov 2025 | Anthropic "Effective harnesses for long-running agents" | initializer agent, progress file, feature list JSON |
| 9 Des 2025 (v3 8 Apr 2026) | Kim dkk., scaling agent systems | arsitektur harus cocok dengan struktur tugas |
| 5 Feb 2026 | Anthropic, C compiler dengan 16 Claude paralel | kunci tugas lewat berkas, batas paralelisme |
| 11 Feb 2026 | OpenAI "Harness engineering: leveraging Codex in an agent-first world" | istilah "harness engineering" dipopulerkan; "Humans steer. Agents execute." |
| 17 Feb 2026 | LangChain: Top 30 → Top 5 Terminal Bench 2.0 hanya dengan harness | bukti publik efek harness |
| 24 Mar 2026 | Anthropic "Harness design for long-running application development" | planner–generator–evaluator; context reset vs compaction; biaya |
| 8 Apr 2026 | Anthropic "Scaling Managed Agents" | session/harness/sandbox sebagai antarmuka stabil ("meta-harness") |
| 16 Apr 2026 | Task budgets (beta `task-budgets-2026-03-13`, bersama Opus 4.7; dari R27) | anggaran token yang terlihat model |
| 9 Jul 2026 | OpenAI GPT-5.6: Multi-agent beta di Responses API | delegasi subagent dalam satu request |
| 10 Sep 2026 | OpenAI Agents API beta publik ("managed Codex harness") | harness sebagai produk |
| 17 Sep 2026 | Gemini Antigravity agent `antigravity-preview-09-2026` | agent terkelola Google |
| 29 Sep 2026 | GPT-6.1 Sol mendukung Multi-agent (beta) | — |
| 30 Okt 2026 | Agents API: compaction latar belakang default; automatic review | pengelolaan konteks dan izin diambil platform |
| 8 Des 2026 | Gemini Managed Agents Dashboard | observabilitas agent terkelola |
| 11 Des 2026 | OpenAI persistent reasoning beta (GPT-6.3 Astra, hingga 24 jam per giliran) | satu giliran bisa berlangsung sehari |
| 14 Des 2026 | Agents API `set_outcome` + evaluator terpisah | verifikasi mandiri sebagai fitur |
| 21 Des 2026 | ARC-AGI-3: Opus 5.6 86,6% (Standard) / 100% (Adapter) | papan resmi melaporkan skor per harness |
| s.d. 24 Des 2026 | Claude Managed Agents: `multiagent_20261001` (subagents, dynamic workflows, advisor), session budgets, outcomes, scheduled deployments, self-hosted | platform mengambil alih orkestrasi dan anggaran |

Tren yang layak diajarkan (sintesis riset ini, bukan klaim vendor): (1) harness bergeser dari kode buatan sendiri ke layanan vendor dengan antarmuka stabil; (2) verifikasi mandiri dan anggaran menjadi parameter API; (3) papan benchmark mulai melaporkan harness dan biaya bersama skor; (4) komponen harness cepat basi karena model baru menyerap kemampuan yang dulu ditambal harness.

## 7. Spesifikasi lab interaktif

Semua vektor uji dihitung dengan Python (`labvectors.py`, `harness.py`, `[dijalankan]`) dan tersimpan lengkap di sidecar `research/data/R33-harness-agent.json` (kunci `vektor_uji_*`). Toleransi: nilai menit ±1e-9 untuk mode deterministik; ±1,5 menit untuk rata-rata Monte Carlo.

### 7.1 `lab-topologi-agent-3d` — Topologi Multi-agent (3D, simulasi)

**Tujuan.** Pembaca memilih satu dari lima topologi, menjalankan tugas contoh, dan melihat pesan mengalir, ukuran konteks tiap agent, dan waktu total. *Yang harus disadari:* paralelisme hanya mempercepat bila subtugas benar-benar terpisah; koordinasi punya harga dalam menit dan token.

**Data.** Sintetis, dihitung di browser dari rumus §2.2 (bukan data nyata; beri label "model ilustratif"). Parameter default `P0`: K = 8, w = 10 mnt, c = 30.000 token, r = 1.500, b = 1.000, S = 10.000, h = 1 mnt/pesan, p = 3, p' = 3 (perencanaan sub-orchestrator), s = 5, L = 4, G = 2, jendela konteks 200.000.

**Algoritma.**
```text
function topo(nama, P, berantai):
  kerja(n, Lx) = berantai ? n*w : ceil(n/Lx)*w
  satu:        T = K*w + s;                          pesan = 0;      puncak = [S + K*c]
  pipeline:    T = K*w + (K-1)*h + s;                pesan = K-1;    puncak = [S + r + c] x K
  fanout:      T = kerja(K, L) + K*h + s;            pesan = 2K;     puncak = [b + c] x K + [S + K*r]
  orkestrator: T = p + K*h + kerja(K, L) + K*h + s;  pesan = 2K;     puncak = [S + K*(b+r)] + [b + c] x K
  hierarki:    k = ceil(K/G); sub = p' + k*h + kerja(k, max(1, floor(L/G))) + k*h + s
               T = p + G*h + (berantai ? G*sub : sub) + G*h + s
               pesan = 2G + 2K; puncak = [S + G*(b+r)] + [S + b + k*(b+r)] x G + [b + c] x K
  readout: T, pesan, jumlah agent, max(puncak), sum(puncak), max(puncak) > jendela
```
Animasi: jadwalkan peristiwa (brief turun, kerja, laporan naik) memakai waktu dari rumus; pada mode berantai subagent menyala satu per satu.

**Kontrol.** Topologi (5 tombol); K 2–16 (default 8; untuk hierarki dibulatkan ke kelipatan G); w 1–30 (10); h 0–5 langkah 0,5 (1); L 1–16 (4); G 1–4 (2); c 5.000–60.000 (30.000); toggle "subtugas berantai" (mati); tombol Jalankan dan Reset.

**Visual.** `V3.graph` / `v.tree`: bola = agent, jari-jari ∝ √(konteks puncak), merah bila melewati jendela; `v.flow` untuk paket pesan (brief biru turun, laporan hijau naik). Panel samping: penggaris waktu, T, pesan, Σ konteks, percepatan terhadap satu agent.

**Vektor uji** (P0; sidecar `vektor_uji_topologi`):

| Topologi | Berantai | T | Pesan | Agent | Puncak maks | Σ puncak | Melewati jendela |
|---|---|---|---|---|---|---|---|
| satu | tidak | 85 | 0 | 1 | 250.000 | 250.000 | ya |
| pipeline | tidak | 92 | 7 | 8 | 41.500 | 332.000 | tidak |
| fanout | tidak | 33 | 16 | 9 | 31.000 | 270.000 | tidak |
| orkestrator | tidak | 44 | 16 | 9 | 31.000 | 278.000 | tidak |
| hierarki | tidak | 48 | 20 | 11 | 31.000 | 305.000 | tidak |
| fanout | ya | 93 | 16 | 9 | 31.000 | 270.000 | tidak |
| orkestrator | ya | 104 | 16 | 9 | 31.000 | 278.000 | tidak |
| hierarki | ya | 124 | 20 | 11 | 31.000 | 305.000 | tidak |

Tambahan: h = 3 → pipeline 106, fanout 49, orkestrator 76, hierarki 72 (satu tetap 85); L = 8 → orkestrator 34.

**Kasus tepi.** L = 1: orkestrator = satu + koordinasi (lebih lambat); h = 0: fan-out dan orkestrator hampir sama; K < L: \(\lceil K/L\rceil = 1\); G tidak membagi K: kelompok terbesar \(\lceil K/G\rceil\) menentukan waktu.

### 7.2 `lab-antrean-jalur` — Simulator Antrean Jalur (2D, simulasi)

**Tujuan.** N modul, L jalur, durasi dan tingkat gagal per tahap, batas pemakaian per jendela waktu. *Yang harus disadari:* menambah jalur mempercepat sampai batas pemakaian tercapai; setelah itu semua jalur berhenti bersamaan, dan menambah jalur hampir tidak mengubah waktu total.

**Data.** Preset dari log: *riset* L = 4, riset 30 mnt (rata-rata AI Voice 29,69, n = 13) + verifikasi 25 mnt (PLAN §5), berhenti setelah 3 gagal; *build* L = 2, build 140 mnt (PLAN §5; rata-rata AI Voice 131,2, n = 20) + review 40 mnt, berhenti setelah 2 gagal. Mode durasi opsional "sampel dari log" (bootstrap dari daftar durasi di sidecar `log_riset_ai_voice` / `log_build_ai_voice`).

**Algoritma** = `run_lanes` (§4.1) yang di-port ke `SIM.lanes`:
```text
state: next=0, streak=0, halted=false, now=0, usage={used, win_start, blocked_until}
setiap jalur k (A, B, ...) adalah coroutine:
  while next < N and not halted:
    tugas = next++; r = jalankan(tahap1, tugas, percobaan=1)
    if not r.ok and retry: log("belum final ... dilanjutkan"); r = jalankan(tahap1, tugas, 2)
    ok = r.ok; untuk tiap tahap pemeriksa: if ok: v = jalankan(tahap, tugas, 1); ok = v.ok
    streak = ok ? 0 : streak+1; if streak >= stop: halted = true
loop peristiwa: pilih yang paling awal di antara (agent selesai, jendela reset, limit tercapai);
  pemakaian bertambah rate_total * dt; seri diputus dengan nomor jalur (A dulu).
  limit tercapai: policy fail -> semua agent berjalan selesai sebagai gagal "usage limit";
                  agent baru gagal seketika sampai jendela reset.
                  policy wait -> semua agent berhenti sementara sampai reset; sisa kerja dilanjutkan.
readout: makespan, busy (menit-jalur), idle = L*makespan - busy, limit_hits, selesai, halted, log
```

**Kontrol.** N 1–48 (8); L 1–16 (4); preset (riset, build, bebas); d1 5–240 dan d2 0–120 menit; gagal per tahap 0–50% (0); percobaan ulang sekali (aktif); berhenti setelah gagal beruntun 1–5; batas pemakaian aktif/mati, B 50–2.000 unit, W 60–600 menit (300), laju per agent ρ 0,5–4 (1), kebijakan fail/wait; seed.

**Visual.** Gantt per jalur (`Plot`): batang berwarna per tahap, percobaan gagal diarsir, garis merah vertikal di setiap limit, garis putus-putus di reset jendela; kartu readout. Grafik kecil kedua: makespan vs L (1–16) dengan parameter saat ini (jalankan simulasi untuk tiap L), yang memperlihatkan dataran saat limit mengikat.

**Vektor uji** (sidecar `vektor_uji_antrean`; ρ = 1 unit/menit per agent):

| Kasus | Makespan | Busy | Idle | Selesai | Halted | Limit pada |
|---|---|---|---|---|---|---|
| riset 8 modul, 4 jalur | 110 | 440 | 0 | 8 | tidak | — |
| riset 6 modul, 4 jalur | 110 | 330 | 110 | 6 | tidak | — |
| riset 8 modul, 8 jalur | 55 | 440 | 0 | 8 | tidak | — |
| build 8 modul, 2 jalur | 720 | 1.440 | 0 | 8 | tidak | — |
| riset 8, 4 jalur, B 150/W 300, fail | 37,5 | 150 | 0 | 0 | ya | 37,5 |
| riset 8, 8 jalur, B 150/W 300, fail | 18,75 | 150 | 0 | 0 | ya | 18,75 |
| riset 8, 4 jalur, B 150/W 300, wait | 635 | 440 | 2.100 | 8 | tidak | 37,5; 337,5 |
| riset 8, 4 jalur, gagal 20%/10%, seed 7 (Rng proyek) | 125 | 485 | 15 | 8 | tidak | — |

Sapuan kebijakan wait, N = 16, B = 400, W = 300: L = 1 → 880 (tanpa limit); 2 → 640 (limit 200, 500); 4 → 620 (100, 400); 8 → 610 (50, 350); 16 → 605 (25, 325). Mode bootstrap (riset dari log AI Voice + verifikasi 25, 20.000 percobaan): N = 8, L = 4 → rata-rata 115,2 (p90 120); N = 4 → 58,7 (p90 64).

Log yang harus muncul untuk kasus "riset 8, 4 jalur, fail" (urut): limit pada 37,5 → M00, M01, M02 BELUM SELESAI (verifikasi error) → "3 tugas berturut-turut gagal … Antrean dihentikan." → M03 BELUM SELESAI → M04 dan M05 "belum final … dilanjutkan sekali lagi" → keduanya BELUM SELESAI → berhenti, 0 selesai.

**Kasus tepi.** L > N (dibatasi ke N); gagal 100% (berhenti setelah `stop` modul); B sangat kecil (limit sebelum tahap pertama selesai); kebijakan wait selalu selesai; rate 0 (limit tak pernah tercapai).

### 7.3 `lab-pohon-konteks` — Siapa Melihat Apa (2D, simulasi)

**Tujuan.** Pembaca memilih isi brief dan format laporan balik; lab menandai fakta yang tidak sampai ke subagent dan informasi yang tidak sampai kembali ke orchestrator. *Yang harus disadari:* subagent hanya tahu isi brief-nya; brief yang buruk menghasilkan kerja yang salah dengan penuh keyakinan.

**Data** (diambil dari prompt riset proyek ini; sidecar `vektor_uji_pohon_konteks`):

| Id | Fakta di kepala orchestrator | Akibat bila tidak sampai |
|---|---|---|
| F1 | tanggal riset 24 Des 2026 | menulis lineup model dari ingatan (usang) |
| F2 | kode dan judul modul | mengerjakan modul yang salah |
| F3 | path spesifikasi modul | melewatkan lab/gambar wajib |
| F4 | satu-satunya berkas keluaran | menulis atau menimpa berkas lain |
| F5 | larangan spawn agent | meluncurkan agent tambahan, melampaui batas paralel |
| F6 | kebijakan kode saja, tanpa training | menjalankan training (dilarang) |
| F7 | kepemilikan istilah (OWNERSHIP) | glosarium ganda antarmodul |
| F8 | batas mesin bersama (RAM, slot torch) | proses raksasa menghabiskan RAM |
| F9 | skema laporan balik | laporan prosa yang sulit diproses orchestrator |
| F10 | fakta lintas modul final (FACTS.md) | meriset ulang atau bertentangan dengan fakta final |

Kebutuhan per peran: riset = F1–F10; builder = F2, F3, F4, F5, F7, F8, F9, F10; verifikasi = F1, F2, F4, F5, F9, F10. Field laporan balik: `status`, `lint_ok`, `key_findings`, `uncertain`, `spec_corrections`, `facts_for_FACTS` (masing-masing punya teks akibat bila hilang, mis. `uncertain` → "keraguan subagent hilang: orchestrator merasa semuanya pasti").

**Algoritma.** `tidak_sampai = kebutuhan[peran] − brief`; `hilang_balik = field_laporan − format`; `skor = |tidak_sampai| + |hilang_balik|`.

**Kontrol.** Peran (riset/builder/verifikasi); 10 kotak centang fakta; 6 kotak centang field laporan; tombol preset untuk kelima vektor uji; tombol "lihat brief" yang merender brief teks dari fakta yang dicentang (contoh brief baik/buruk dari `code/brief_contoh.md`).

**Visual.** Pohon 2D: orchestrator di atas, subagent di bawah; chip fakta pada panah turun (hijau = sampai dan dibutuhkan, abu = sampai tidak dibutuhkan, merah = dibutuhkan tapi tidak sampai, dengan tooltip akibat); chip field pada panah naik (merah bila hilang). Panel "perkiraan perilaku subagent" berisi daftar akibat (label: ilustrasi).

**Vektor uji:**

| Kasus | Peran | Fakta tidak sampai | Field hilang | Skor |
|---|---|---|---|---|
| brief lengkap + skema penuh | riset | — | — | 0 |
| brief minimal (F2, F3, F4) | riset | F1, F5, F6, F7, F8, F9, F10 | — | 7 |
| brief lengkap + laporan prosa bebas | riset | — | keenam field | 6 |
| brief tanpa tanggal | riset | F1 | — | 1 |
| builder tanpa OWNERSHIP + laporan tanpa `uncertain` | builder | F7 | `uncertain` | 2 |

**Kasus tepi.** Semua dicentang (skor 0); tidak ada yang dicentang (skor = |kebutuhan| + 6); fakta tidak dibutuhkan peran tertentu tidak menambah skor.

### 7.4 `lab-checkpoint-resume` — Terputus di Tengah Jalan (2D, simulasi)

**Tujuan.** Tugas panjang dengan gangguan acak; bandingkan agent yang menulis hanya di akhir (langkah tidak idempoten) dengan agent yang menulis bertahap dan langkahnya idempoten. Readout kerja yang hilang dan waktu pemulihan.

**Data.** Default: D = 32 menit = 16 bagian × 2 menit (mirip catatan riset 16 heading); pemulihan bertahap r = 1,5 menit (membaca berkas, memeriksa bagian selesai); pemulihan tulis-di-akhir r₀ = 0,5 menit (membaca ulang brief). Langkah tidak idempoten: "tambah entri ke LOG" di awal setiap percobaan.

**Algoritma** (sama dengan `ckpt_sim` di `labvectors.py`):
```text
seg = D/k; t = saved = hilang = pulih = restart = 0; entri_log = 1
for ti in gangguan (urut):
  if ti < t:                                   # terputus saat masa pemulihan
     ov = (bertahap ? r : r0); pulih += ti + ov - t; t = ti + ov; restart++
     if akhir: entri_log++
     continue
  if t + (D - saved) <= ti: break              # selesai sebelum gangguan
  kerja = ti - t
  if bertahap: baru = seg*floor((saved+kerja)/seg); hilang += saved+kerja-baru; saved = baru; ov = r
  else:        hilang += kerja; saved = 0; ov = r0; entri_log++
  pulih += ov; t = ti + ov; restart++
selesai = t + (D - saved)
```
Mode acak: gangguan Poisson dengan laju λ per menit, waktu antar-gangguan \(-\ln(1-u)/\lambda\) dengan u dari `IMG.rng(seed).uniform()` (replika Python `llm_mini.rng.Rng`). Tampilkan juga harapan teoretis \(k(e^{\lambda D/k}-1)/\lambda\) di samping realisasi.

**Kontrol.** D 8–120 (32); k 1–32 (16); r 0–5 (1,5); r₀ 0–5 (0,5); mode gangguan: klik pada garis waktu untuk menambah gangguan, atau acak (λ 1/120–1/5, seed); tombol "jalankan kedua strategi".

**Visual.** Dua garis waktu berdampingan: kerja tersimpan hijau, kerja hilang merah, pemulihan abu, petir untuk gangguan, penanda titik simpan; kartu: selesai pada menit, kerja hilang, pemulihan, jumlah restart, jumlah entri LOG (ganda = efek tidak idempoten).

**Vektor uji** (sidecar `vektor_uji_checkpoint`):

| Gangguan (menit) | Strategi | Selesai | Hilang | Pemulihan | Restart | Entri LOG |
|---|---|---|---|---|---|---|
| — | keduanya | 32 | 0 | 0 | 0 | 1 |
| 20 | akhir | 52,5 | 20 | 0,5 | 1 | 2 |
| 20 | bertahap | 33,5 | 0 | 1,5 | 1 | 1 |
| 21 | akhir | 53,5 | 21 | 0,5 | 1 | 2 |
| 21 | bertahap | 34,5 | 1 | 1,5 | 1 | 1 |
| 21, 40 | akhir | 72,5 | 39,5 | 1,0 | 2 | 3 |
| 21, 40 | bertahap | 34,5 | 1 | 1,5 | 1 | 1 |
| 10, 20, 30 | akhir | 62,5 | 29 | 1,5 | 3 | 4 |
| 10, 20, 30 | bertahap | 37,5 | 1 | 4,5 | 3 | 1 |
| 31,9 | akhir | 64,4 | 31,9 | 0,5 | 1 | 2 |
| 31,9 | bertahap | 35,4 | 1,9 | 1,5 | 1 | 1 |

Acak, seed 33, λ = 1/15, horizon 200 menit: gangguan pertama 12,003273; 32,180313; 46,697354; 46,945356; 55,818527; 81,451051 … (11 total). Hasil: akhir selesai 155,4554 (hilang 119,2074; pemulihan 4,248; restart 9; entri LOG 10); bertahap selesai 35,6803 (hilang 0,6803; pemulihan 3,0; restart 2; entri 1). Harapan teoretis D = 32, λ = 1/60: k = 1 → 42,276; k = 4 → 34,231; k = 16 → 32,539.

**Kasus tepi.** Gangguan tepat di batas bagian (hilang 0); gangguan saat pemulihan (pemulihan diulang); gangguan setelah selesai (diabaikan); k = 1 (bertahap = akhir kecuali soal idempotensi).

### 7.5 `lab-biaya-per-tugas` — Biaya per Tugas (2D, kalkulator)

**Tujuan.** Jumlah agent, token per agent, tier model per peran, harga (snapshot bertanggal), porsi cache → biaya per tugas; bandingkan satu model mahal dengan orchestrator mahal + subagent murah.

**Data.** Snapshot harga 24 Des 2026 di sidecar `harga_snapshot` (Anthropic dari halaman pricing resmi; OpenAI dari sidecar R27). Tampilkan kotak "sumber dan tanggal". Pengali tulis cache 5 menit w = 1,25; baca c per model (0,025 / 0,05 / 0,1).

**Algoritma.** \(C_{\text{agent}} = [I((1-h-\omega) + c\,h + w\,\omega)\,p_{in} + O\,p_{out}]/10^6\); \(C = \sum_{\text{peran}} n\cdot C_{\text{agent}} + 0{,}08\cdot\text{jam} + 0{,}01\cdot\text{search}\). Validasi h + ω ≤ 1.

**Kontrol.** Tiga baris peran (orchestrator, subagent, evaluator opsional): model (dropdown snapshot), n (0–16), I (10 ribu–10 juta, skala log), O (1 ribu–500 ribu), h (0–0,95), ω (0–0,3); jam runtime Managed Agents (0–10); jumlah web search (0–2.000); tier Haiku (≤ 100K / > 100K per permintaan); tombol preset untuk vektor uji.

**Visual.** Batang bertumpuk per konfigurasi (masuk tanpa cache, tulis cache, baca cache, keluar, runtime, search); dua konfigurasi berdampingan; readout biaya per tugas dan per 100 tugas; catatan "asumsi token ilustratif".

**Vektor uji** (sidecar `vektor_uji_biaya`; orchestrator = Opus 5.6, I 600.000, O 20.000, h 0,85, ω 0,05; subagent I 900.000, O 25.000, h 0,80, ω 0,08):

| Kasus | Total (USD) | Per peran |
|---|---|---|
| resmi: Opus 5.6 50k/15k + 1 jam | 0,58 | 0,50 + runtime 0,08 |
| resmi: idem, 40k cache read | 0,428 | 0,348 + 0,08 |
| satu Fable 5.2 (3 juta/60 ribu, h 0,85, ω 0,05) | 6,81 | 6,81 |
| satu Opus 5.6 (idem) | 3,66 | 3,66 |
| Opus + 4 Opus | 6,636 | 0,892 + 5,744 |
| Opus + 4 Sonnet 5.6 | 3,764 | 0,892 + 2,872 |
| Opus + 4 Haiku 5.5 (≤ 100K) | 1,05 | 0,892 + 0,158 |
| Opus + 4 Haiku 5.5 (> 100K) | 1,682 | 0,892 + 0,79 |
| Opus + 4 Opus tanpa cache | 19,2 | 2,8 + 16,4 |
| GPT-6.3 Astra + 4 GPT-6 Luna | 1,942 | 1,784 + 0,158 |
| Opus + 4 Sonnet + 2 jam runtime + 200 search | 5,924 | 0,892 + 2,872 + 0,16 + 2,0 |

**Kasus tepi.** n subagent 0 (sama dengan satu agent); h + ω > 1 (tolak); harga OpenAI memakai TTL cache berbeda (30 menit/12 jam, M27) walau rumus sama; Batch tidak berlaku untuk Managed Agents (jangan sediakan toggle batch untuk baris runtime).

## 8. Spesifikasi gambar, diagram & storyboard video

Semua gambar digambar ulang sebagai SVG sendiri. Tidak ada gambar vendor yang disalin.

**G1 · Model, scaffold, harness: lapisan-lapisan** (`s-apa-itu-harness`). Empat cincin konsentris atau empat lapis bertumpuk:
- inti "Model" (bobot + API; contoh `claude-opus-5-6`, `gpt-6.3-astra`);
- "Loop/scaffold" (prompt sistem, definisi tool, loop panggil–eksekusi) dengan tautan M32;
- "Harness" dengan 8 ikon: konteks (compaction/cache, tautan M27), memori berkas, izin, sandbox, sesi + checkpoint, anggaran, orkestrasi, verifikasi;
- "Platform" (sesi, kontainer, penjadwalan, penagihan).
Panah dari luar: "tugas"; panah ke luar: "artefak + laporan". Teks kecil: "definisi belum baku; ARC Prize: harness mengendalikan informasi yang dibawa model dari satu aksi ke aksi berikutnya". Diadaptasi dari dekomposisi session/harness/sandbox Anthropic (8 Apr 2026).

**G2 · Lima pola orkestrasi** (`s-orkestrasi`). Lima panel kecil berjajar, simpul = agent, panah = pesan:
(1) satu agent (satu simpul dengan loop melingkar); (2) pipeline (A → B → C); (3) fan-out (kotak "skrip" membagi ke 4 pekerja, lalu "gabung"); (4) orchestrator–subagent (lead di atas, 4 subagent, panah brief turun dan laporan naik); (5) hierarki (lead → 2 sub-lead → masing-masing 2–4 pekerja). Di bawah tiap panel angka dari §7.1 (T independen / berantai, pesan): 85/85, 0; 92/92, 7; 33/93, 16; 44/104, 16; 48/124, 20. Sumber angka: model ilustratif lab.

**G3 · Brief, kerja, laporan balik: tempat informasi hilang** (`s-isolasi-konteks`). Diagram alur kiri ke kanan:
kotak besar "konteks orchestrator" berisi 10 chip fakta F1–F10 → corong "brief" (hanya chip yang dicentang lewat) → kotak "konteks subagent" (brief + keluaran tool mentah 30.000 token, digambar besar) → corong "laporan balik" (1.000–2.000 token; field skema) → kembali ke orchestrator. Tiga tanda X merah: (1) fakta yang tidak masuk brief, (2) jalan buntu dan keraguan yang tidak punya field, (3) laporan prosa yang tidak terbaca utuh. Kutipan kecil Cognition: "Share context ... Actions carry implicit decisions". Panah samping putus-putus: "artefak besar → berkas, kirim referensi" (Anthropic, Juni 2025).

**G4 · Bidang kendali berbasis berkas: rencana, status, log, kepemilikan** (`s-memori-berkas`). Papan dengan empat kolom berlabel dan contoh nyata:
- Rencana: `curriculum/M33-harness-agent.md`, `PLAN.md` (ikon pensil = disunting tangan);
- Status: `STATUS.md` dengan panah dari `status.mjs` yang membaca `research/*.md` (ikon roda gigi = turunan);
- Log: `LOG.md` (ikon panah ke bawah = hanya-tambah) dengan dua baris contoh dari log proyek ini;
- Kepemilikan: `OWNERSHIP.md` + `.work/scratch/riset-M33/` (ikon gembok).
Di bawahnya tiga agent (riset, builder, reviewer) dengan panah baca/tulis; satu panah merah dicoret: "dua agent menulis berkas yang sama". Sisipan pembanding kecil: Anthropic (`claude-progress.txt`, `feature_list.json`, git) dan OpenAI (`AGENTS.md` ±100 baris → `docs/`).

**G5 · Pipeline swarm kursus ini** (`s-studi-kasus-swarm`). Diagram jalur renang horizontal:
Rencana (spesifikasi ×47) → Riset gelombang N: 4 jalur paralel, tiap jalur kotak "riset" lalu "verifikasi" → Orchestrator (koreksi ke spesifikasi, FACTS) → Fondasi/aset → Build gelombang N: 2 jalur, "build" → "review" → (bila pemblokir) "perbaikan" → QA orchestrator (screenshot) → gelombang berikutnya. Anotasi angka: riset ±30 + ±25 menit; build ±140 + ±40 menit; gelombang 2: 8 modul dalam 121 menit; berhenti otomatis setelah 3 / 2 gagal beruntun. Lima ikon insiden di titik tempat kejadian (limit di riset paralel, RAM, venv, glosarium ganda, scratch timpa) dengan perbaikannya.

**G6 · Skor model sama, harness berbeda (data bersumber)** (`s-apa-itu-harness`). Dumbbell chart horizontal: tiap baris satu model ARC-AGI-3 (sidecar `harness_vs_skor_arc_agi_3`), titik kiri = Standard, titik kanan = Provider Adapter, garis menghubungkan: Opus 5.6 86,6 → 100; GPT-6.3 Astra 83,0 → 100; Fable 5.2 81,2 → 97,7; Sonnet 5.6 70,7 → 92,8; GPT-6.2 Astra 70,3 → 100; Gemini 4 Carbon 65,1 → 99,1; GPT-6.2 Sol 54,9 → 98,2; Sonnet 5.5 24,3 → 72,4; GPT-6 Sol 4,6 → 23,0; Haiku 5.5 0,5 → 2,8. Panel kedua (kecil): SWE-bench Verified, Claude Sonnet 4, satu percobaan, 9 harness dari 57,0 sampai 74,8 (titik terisi = diverifikasi tim SWE-bench, titik kosong = klaim pengirim). Catatan kaki wajib: "protokol berbeda antar panel; jangan dibandingkan antarpapan; sumber dan tanggal". Opsional panel ketiga: Opus 5.6 per effort (Standard vs Adapter, dengan biaya) dari sidecar.

**Video.** Spesifikasi modul tidak memuat kandidat video buatan sendiri (`videos: []`), jadi tidak ada storyboard `v-…`. Video YouTube terverifikasi ada di §12.

## 9. Kesalahan umum, miskonsepsi & tips debugging

### 9.1 Empat miskonsepsi wajib

| Miskonsepsi | Mengapa salah | Bukti untuk halaman |
|---|---|---|
| "Kalau tugas gagal, modelnya kurang pintar." | Sering informasi tidak pernah masuk konteks, agent tak punya alat periksa, atau sesi terputus tanpa catatan | ARC-AGI-3 Standard vs Adapter (86,6 vs 100); LangChain +13,7 poin tanpa ganti model; Anthropic: uji browser "dramatically improved performance" |
| "Lebih banyak agent paralel selalu lebih cepat." | Bagian sekuensial dan koordinasi tidak terbagi; agent menabrak masalah yang sama; limit pemakaian dan RAM bersama | Kim dkk. −70,0% pada perencanaan sekuensial; 16 agent C compiler macet; 20 agent menghabiskan limit dalam ±46 menit; sapuan lab 640 → 605 menit dari L = 2 ke 16 |
| "Subagent tahu apa yang diketahui orchestrator." | Konteks terisolasi; subagent hanya melihat brief dan apa yang ia baca | Anthropic: brief pendek → kerja ganda; Cognition Flappy Bird; lab pohon konteks |
| "Hasil agent bisa dipercaya tanpa verifikasi karena ia melaporkan sukses." | Self-evaluation condong positif; lolos bentuk ≠ benar | 25 dari 26 modul riset "final" proyek ini masih memuat klaim salah; Anthropic "confidently praising the work" |

### 9.2 Kesalahan desain harness yang sering terjadi

1. **Status dari laporan agent.** Gejala: modul "selesai" tetapi berkasnya terpotong. Perbaikan: hitung status dari artefak (header, lint, uji).
2. **Tulis di akhir saja.** Gejala: limit tercapai, semua kerja in-flight hilang. Perbaikan: kerangka dulu, simpan per bagian, mode lanjutan.
3. **Langkah tidak idempoten.** Gejala: entri log ganda, sesi ganda (OpenAI: coba ulang pembuatan sesi bisa menjalankan input awal dua kali), PR ganda. Perbaikan: cek sebelum tulis; kunci idempotensi; tulis keadaan, bukan tambahan.
4. **Tanpa kepemilikan berkas.** Gejala: glosarium ganda, scratch tertimpa, perubahan saling menimpa. Perbaikan: `OWNERSHIP.md`, subfolder per agent, kunci tugas (`current_tasks/…`), worktree terpisah.
5. **Konkurensi diukur dari jumlah tugas, bukan sumber daya.** Gejala: limit habis cepat, RAM habis. Perbaikan: batas jalur sesuai sumber daya terlangka; antrean slot proses.
6. **Tidak ada pemutus.** Gejala: run terus meluncurkan agent yang langsung gagal setelah limit. Perbaikan: berhenti setelah N gagal beruntun (skrip proyek: 3 riset, 2 build).
7. **Brief bergantung pada percakapan.** Gejala: subagent menebak tanggal, aturan, berkas keluaran. Perbaikan: brief berdiri sendiri (6 unsur di §2.3).
8. **Laporan balik prosa bebas.** Gejala: keraguan hilang. Perbaikan: skema dengan field `uncertain` dan `spec_corrections`.
9. **Reviewer tanpa alat baru.** Gejala: review mahal yang hanya mengulang tebakan pelaksana. Perbaikan: beri reviewer sumber primer, tes, browser, atau rubrik terkalibrasi.
10. **Komponen harness yang basi.** Gejala: context reset atau sprint yang tidak lagi perlu memperlambat run. Perbaikan: hapus satu komponen per kali dan ukur (Anthropic Mar 2026).
11. **Keluaran tool membanjiri konteks.** Carlini: tes harus "not print thousands of useless bytes"; cetak beberapa baris, log sisanya ke berkas; opsi `--fast` 1% atau 10% sampel.
12. **Agent tanpa rasa waktu.** Perbaikan: anggaran waktu/token eksplisit, task budget, atau pengingat waktu (OpenAI Agents API punya opsi eksperimental `experimental.time_awareness`).

### 9.3 Tips debugging

- **Baca jejak (trace), bukan hanya hasil akhir.** LangChain memakai skill analisis jejak; Anthropic menyetel evaluator dengan membaca log dan memperbaiki prompt di titik penilaian menyimpang.
- **Ulangi pada potongan kecil** sebelum run besar (Claude Code workflows; kursus ini menyarankan run pertama satu gelombang kecil dengan `lanes: 2`).
- **Uji skrip orkestrasi dengan agent tiruan.** Kursus ini: `node tools/test-workflows.mjs` (217 pemeriksaan); `harness.py` memberi padanan Python.
- **Bedakan tiga jenis kegagalan di log**: error infrastruktur (limit, rate limit `model_rate_limited_error`, kontainer mati), keluaran tak lengkap (status parsial), dan keluaran salah (verifikasi gagal). Penanganannya berbeda: tunggu/ulang, lanjutkan, atau perbaiki brief.
- **Periksa angka di skrip, bukan di laporan**: di AI Voice, angka latensi riset salah karena bug probe; angka skrip builder yang dipakai.
- **Saat melanjutkan workflow Claude Code**, ingat aturan putar ulang: agent pertama yang prompt-nya berbeda dan semua sesudahnya dijalankan lagi. Skrip dengan jalur dinamis (seperti `Promise.all` di proyek ini) bisa memulai agent dalam urutan berbeda saat diputar ulang; idempotensi di tingkat agent (Step 0: cek berkas final) membuat pengulangan itu murah (analisis riset ini, belum diuji).

## 10. Bank soal kuis

1. **(hitungan)** 10 modul diriset di 4 jalur. Tiap modul: riset 30 menit lalu verifikasi 25 menit di jalur yang sama, durasi tetap. Berapa waktu jam-dinding?
   - A. 137,5 menit · B. 165 menit · C. 110 menit · D. 220 menit
   - Jawaban: indeks **1**. \(\lceil 10/4\rceil = 3\) putaran × 55 menit = 165. A adalah rata-rata kerja per jalur (550/4) yang mengabaikan pembulatan ke atas.
2. **(hitungan)** Untuk soal 1, berapa menit-jalur menganggur sampai run selesai?
   - A. 0 · B. 55 · C. 110 · D. 165
   - Jawaban: indeks **2**. Kapasitas 4 × 165 = 660 menit-jalur, kerja 10 × 55 = 550, menganggur 110 (dua jalur kosong di putaran ketiga).
3. **(hitungan)** Sisa anggaran pemakaian 600.000 unit; 4 agent aktif masing-masing memakai 10.000 unit per menit. Kapan limit tercapai?
   - A. 60 menit · B. 15 menit · C. 6 menit · D. 150 menit
   - Jawaban: indeks **1**. \(t^* = 600.000/(4\times 10.000) = 15\) menit, dan saat itu keempat agent berhenti bersamaan.
4. **(hitungan)** Anggaran jendela B = 2.000.000 unit, sisa saat run mulai tidak diketahui (seragam di [0, B]). L = 4 agent, ρ = 10.000 unit/menit, run 30 menit. Peluang run selesai tanpa terputus?
   - A. 0,6 · B. 0,4 · C. 0,85 · D. 0
   - Jawaban: indeks **1**. \(1 - L\rho D/B = 1 - 1.200.000/2.000.000 = 0{,}4\). Dengan satu agent peluangnya 0,85: jalur paralel mempertinggi risiko tiap run terputus.
5. **(hitungan)** Tugas 40 menit terputus sekali pada waktu acak seragam. Harapan kerja hilang bila agent menulis hanya di akhir, dan bila menulis bertahap di 10 bagian sama panjang?
   - A. 20 dan 2 menit · B. 40 dan 4 · C. 20 dan 4 · D. 10 dan 1
   - Jawaban: indeks **0**. Tanpa checkpoint harapan D/2 = 20; dengan k bagian D/(2k) = 2.
6. **(hitungan)** Sesi Claude Managed Agents 1 jam, Claude Opus 5.6 ($4/$20 per 1 juta token, cache read 0,05×): 100.000 token masuk (60.000 di antaranya cache read), 20.000 token keluar. Biaya total (harga 24 Des 2026)?
   - A. $0,652 · B. $0,88 · C. $0,572 · D. $1,08
   - Jawaban: indeks **0**. 40.000 × $4/1M = $0,16; 60.000 × $0,20/1M = $0,012; 20.000 × $20/1M = $0,40; runtime $0,08. Total $0,652. B lupa cache; C lupa runtime.
7. **(hitungan)** Menulis checkpoint butuh 2 menit, rata-rata jarak antar-gangguan 100 menit. Interval checkpoint optimum menurut aproksimasi Young?
   - A. 10 menit · B. 20 menit · C. 50 menit · D. 200 menit
   - Jawaban: indeks **1**. \(\sqrt{2CM} = \sqrt{2\cdot 2\cdot 100} = 20\) menit.
8. Pada ARC-AGI-3 (24 Des 2026), GPT-6.2 Sol mendapat 54,9% dengan harness Standard dan 98,2% dengan Provider Adapter. Kesimpulan yang paling tepat?
   - A. Model Adapter adalah versi GPT-6.2 Sol yang lebih besar · B. Skor terutama mengukur kecerdasan model, harness hanya kosmetik · C. Cara konteks dibawa antaraksi (catatan vs reasoning tersimpan dan compaction) mengubah hasil secara drastis · D. Adapter curang karena melihat jawaban
   - Jawaban: indeks **2**. ARC Prize menjelaskan perbedaannya ada di informasi yang dibawa dari satu aksi ke aksi berikutnya; modelnya sama.
9. Orchestrator memberi brief "riset M33, tulis ke research/R33-harness-agent.md". Apa yang paling mungkin terjadi?
   - A. Subagent tetap tahu tanggal riset dan aturan proyek karena memakai model yang sama · B. Subagent tidak tahu tanggal, larangan spawn, kebijakan tanpa training, dan fakta final, sehingga bisa mengerjakan hal salah dengan yakin · C. Subagent akan menolak tugas · D. Tidak ada bedanya dengan brief lengkap
   - Jawaban: indeks **1**. Konteks subagent terisolasi; hanya brief dan berkas yang dibacanya yang ia ketahui (lab pohon konteks: skor risiko 7).
10. Mana langkah yang idempoten?
    - A. Menambahkan baris "M33 selesai" ke akhir LOG · B. Membuat sesi Agents API baru dengan input awal setiap kali timeout · C. Menulis ulang berkas R33 dengan isi lengkap terbaru · D. Mengirim email notifikasi
    - Jawaban: indeks **2**. Menjalankannya dua kali menghasilkan keadaan yang sama. A dan D menggandakan efek; B bisa membuat sesi ganda (dokumentasi OpenAI).
11. Menurut Kim dkk. (arXiv 2512.08296 v3), kapan sistem multi-agent paling merugikan dibanding satu agent?
    - A. Penalaran finansial yang bisa dipecah · B. Perencanaan sekuensial yang langkahnya saling bergantung · C. Pencarian luas dengan banyak sumber independen · D. Tidak pernah merugikan
    - Jawaban: indeks **1**. Rentang perubahan relatif +80,8% (finansial terdekomposisi) sampai −70,0% (perencanaan sekuensial).
12. Pada riset gelombang 1–4 kursus ini, setiap agent riset melaporkan "final" dan lint lolos, tetapi verifikator menemukan klaim salah di 25 dari 26 modul. Pelajaran yang benar?
    - A. Lint tidak berguna · B. Lint memeriksa bentuk dan cakupan, bukan kebenaran; klaim sukses harus diperiksa pihak lain atau secara mekanis terhadap sumber · C. Agent riset berbohong dengan sengaja · D. Verifikasi hanya perlu bila agent melaporkan gagal
    - Jawaban: indeks **1**. Brief riset kursus ini sendiri menulis "Lolos lint tidak berarti isinya benar"; data verifikasi menunjukkan mengapa.

## 11. Latihan & rancangan kode pendamping

### 11.1 Latihan

1. **Prediksi lalu jalankan.** Dengan `python -m llm_mini.harness` (dari folder `project/`), ubah skenario limit menjadi 8 jalur. Sebelum menjalankan, hitung \(t^* = 150/(8\cdot 1) = 18{,}75\) menit dan tebak berapa modul selesai (0, karena riset 30 menit belum selesai saat limit). Lalu ubah kebijakan ke `"wait"` dan bandingkan makespan dengan rumus \(n_wW + (U - n_wB)/(L\rho)\). Pertanyaan refleksi: mengapa kebijakan "wait" lebih baik untuk run tanpa pengawasan, tetapi "fail + berhenti otomatis" lebih aman saat lingkungan mungkin rusak?
2. **Tulis brief yang berdiri sendiri.** Untuk tugas "verifikasi 10 klaim harga di catatan R45", tulis brief yang memuat enam unsur §2.3. Uji di `lab-pohon-konteks` dengan peran verifikasi sampai skor risiko 0, lalu hapus satu fakta dan tulis akibat yang paling mungkin.
3. **Hitung biaya sebelum menjalankan.** Untuk rencana "1 orchestrator Opus 5.6 + 6 subagent", perkirakan token per agent dengan \(I = nS + g\,n(n-1)/2\) (pilih n, S, g sendiri) lalu hitung biaya dengan dan tanpa cache di `lab-biaya-per-tugas`. Bandingkan dengan menjalankan semuanya di satu agent. Kapan konfigurasi multi-agent lebih mahal?

### 11.2 Rancangan berkas

**`project/llm_mini/harness.py`** (pemilik: M33) — `[dijalankan]`
- Tujuan: penjadwal jalur dengan antrean bergulir, percobaan ulang sekali, penghentian saat gagal beruntun, batas pemakaian per jendela (fail/wait), dan log; agent tiruan deterministik. Logika mencerminkan `_swarm/workflows/research.workflow.js` dan `build.workflow.js`.
- Antarmuka: `Stage(name, minutes, fail_rate=0.0, retry_minutes=None)`, `AgentResult(ok, minutes, rate=0.0, status="")`, `UsageLimit(budget, window, policy="fail")`, `RunReport(finished, pending, halted, makespan, busy, idle, limit_hits, log)`, `make_fake_agent(stages, seed=1, rate=1.0, plan=None)`, `run_lanes(tasks, lanes, stages, agent, stop_after_fails=3, retry_once=True, limit=None) -> RunReport`, `makespan_formula(n, lanes, stage_minutes)`, `selftest()`, `PRESETS`, `demo()`.
- Dependensi: stdlib + `llm_mini.rng.Rng` (yang mengimpor numpy). Diuji sebagai paket namespace tanpa `__init__.py`: `python -m llm_mini.harness` dari `project/` dan impor dari `modules/m33-harness-agent/code/` dengan `sys.path.insert(0, <root>/project)` keduanya berjalan.
- Keluaran yang diharapkan: §4.1 (6 baris LOLOS + demo + log limit).
- Kode lengkap: §4.1.

**`modules/m33-harness-agent/code/simulasi_antrean.py`** — `[dijalankan]`
- Tujuan: mencocokkan simulasi dengan rumus jam-dinding dan rumus limit.
- Antarmuka: skrip tanpa argumen; mengimpor `llm_mini.harness` (tambahkan `sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "project"))` di awal, karena versi di §4.2 mengimpor `harness` dari folder yang sama).
- Keluaran yang diharapkan: dua tabel di §4.2, simulasi = rumus di semua baris.

**`modules/m33-harness-agent/code/brief_contoh.md`** — dokumen, bukan kode. Isi yang disarankan (salin dan sesuaikan):

```markdown
# Contoh brief subagent: buruk vs baik

## Brief buruk
Riset modul M33 tentang harness agent dan tulis hasilnya ke research/R33-harness-agent.md.

Mengapa buruk: tidak ada tanggal (subagent menulis nama model dari ingatan), tidak ada aturan
proyek (boleh spawn agent? boleh training?), tidak ada daftar deliverable, tidak ada format
laporan balik, tidak ada kriteria selesai, tidak ada batas berkas yang boleh ditulis.

## Brief baik
Kamu agent riset untuk SATU modul kursus "Generative AI Engineering". Hari ini 24 Desember 2026.
Root proyek: <root proyek> (path berspasi; selalu pakai tanda kutip).
Maksimal 4 agent bekerja paralel di mesin ini; tulis hanya berkasmu. Jangan spawn agent lain.

TUGAS: riset M33 "Harness Engineering: Agent untuk Tugas Panjang".
SPESIFIKASI (mengikat): _swarm/curriculum/M33-harness-agent.md
KELUARAN: research/R33-harness-agent.md (+ research/data/R33-harness-agent.json bila perlu dataset).
FAKTA FINAL: _swarm/FACTS.md (jangan diriset ulang; catat bila bertentangan).
ATURAN: langkah training ditulis sebagai kode, tidak dijalankan; proses Python ≤ 2 GB dan ≤ 3 menit;
nama model dan harga disalin dari dokumentasi resmi hari ini; video hanya yang lolos yt-verify.
CARA KERJA: buat berkas dengan 16 heading kosong dulu, isi dan simpan per bagian (tahan terputus).
Bila berkas sudah ada dan final: jangan mengulang; jalankan lint lalu kembalikan ringkasan.
SELESAI BILA: node tools/lint-research.mjs "research/R33-harness-agent.md" melaporkan "ok": true,
lalu header diubah menjadi "Status: final".
LAPORAN BALIK (JSON): path, words, status, lint_ok, key_findings, videos, facts_for_FACTS,
builder_notes, spec_corrections, uncertain.
```

Catatan builder: brief baik di atas adalah ringkasan prompt riset nyata proyek ini (`_swarm/prompts/research.md`). Path root sengaja diganti `<root proyek>` karena path asli memuat nama folder pribadi; jangan memasukkan path absolut mesin pembuat ke halaman atau aset `log-swarm-kursus`.

## 12. Video YouTube terverifikasi

Semua diverifikasi dengan `node tools/yt-verify.mjs` pada 24 Des 2026 (`ok: true`, embeddable). Transkrip otomatis tidak bisa diambil ("caption fetch returned empty"), jadi kecocokan dinilai dari judul, deskripsi, dan chapter.

| ID | Judul persis | Kanal | Durasi | Tanggal | Bahasa | Bagian | Alasan cocok | Bukti |
|---|---|---|---|---|---|---|---|---|
| mR-WAvEPRwE | Anthropic Workshop: Build Agents That Run for Hours | AI Engineer | 1:15:40 | 2026-05-18 | Inggris | `s-apa-itu-harness`, `s-sandbox-checkpoint`, `s-verifikasi-mandiri` | Workshop tim Anthropic tentang harness tugas panjang: evaluator terpisah, handoff terstruktur vs compaction, kontrak sprint, komponen harness yang dihapus saat model membaik | Chapter: "9:49 Sonnet 4.5, Agent SDK, and checkpoints", "14:20 Opus 4.6, Agent Teams, and server-side compaction", "25:04 The generator-evaluator contract", "34:14 Adjusting harnesses as models evolve", "37:56 How to build your own agent harness" |
| am_oeAoUhew | Harness Engineering: How to Build Software When Humans Steer, Agents Execute — Ryan Lopopolo, OpenAI | AI Engineer | 46:20 | 2026-04-16 | Inggris | `s-apa-itu-harness`, `s-memori-berkas` | Pembicara dari tim di balik tulisan OpenAI "Harness engineering"; peta repositori, AGENTS.md, invariant mekanis | Deskripsi menautkan openai.com/index/harness-engineering/ dan halaman talk resmi AIE |
| D7_ipDqhtwk | How We Build Effective Agents: Barry Zhang, Anthropic | AI Engineer | 15:09 | 2025-04-04 | Inggris | `s-orkestrasi` | Prinsip "jangan membangun agent untuk semua hal", jaga tetap sederhana; latar pola orkestrasi | Deskripsi: "Recorded live at the Agent Engineering Session Day from the AI Engineer Summit 2025"; pembicara dari Applied AI Anthropic |
| X1kp-ABIIxQ | Your agent architecture has a half-life of 6 months — Dan Farrelly, CTO, Inngest | AI Engineer | 19:20 | 2026-07-20 | Inggris | `s-sandbox-checkpoint`, `s-orkestrasi` | Lapisan eksekusi tahan lama dan primitif yang muncul di setiap agent produksi; arsitektur berganti cepat | Deskripsi menyebut "orchestrator-workers" dan "the right execution layer"; pembicara CTO platform durable workflows |

Prioritas pemakaian: mR-WAvEPRwE paling cocok (tema modul hampir seluruhnya). D7_ipDqhtwk pendek dan cocok untuk pembuka `s-orkestrasi`.

## 13. Referensi

### 13.1 Tulisan teknis vendor dan praktisi

1. Erik S. & Barry Zhang (Anthropic), "Building effective agents", 19 Des 2024. https://www.anthropic.com/engineering/building-effective-agents [dicek]
2. Hadfield, Zhang, dkk. (Anthropic), "How we built our multi-agent research system", 13 Jun 2025. https://www.anthropic.com/engineering/multi-agent-research-system [dicek]
3. Anthropic, "Effective context engineering for AI agents", 29 Sep 2025. https://www.anthropic.com/engineering/effective-context-engineering-for-ai-agents [dicek]
4. Young, J. (Anthropic), "Effective harnesses for long-running agents", 26 Nov 2025. https://www.anthropic.com/engineering/effective-harnesses-for-long-running-agents [dicek] — kode contoh: https://github.com/anthropics/claude-quickstarts/tree/main/autonomous-coding
5. Carlini, N. (Anthropic), "Building a C compiler with a team of parallel Claudes", 5 Feb 2026. https://www.anthropic.com/engineering/building-c-compiler [dicek]
6. Rajasekaran, P. (Anthropic), "Harness design for long-running application development", 24 Mar 2026. https://www.anthropic.com/engineering/harness-design-long-running-apps [dicek]
7. Martin, Cemaj, Cohen (Anthropic), "Scaling Managed Agents: Decoupling the brain from the hands", 8 Apr 2026. https://www.anthropic.com/engineering/managed-agents [dicek]
8. OpenAI, "Harness engineering: leveraging Codex in an agent-first world", 11 Feb 2026. https://openai.com/index/harness-engineering/ [dicek]
9. LangChain, "Improving Deep Agents with harness engineering", 17 Feb 2026. https://www.langchain.com/blog/improving-deep-agents-with-harness-engineering [dicek]
10. Yan, W. (Cognition), "Don't Build Multi-Agents", 12 Jun 2025. https://cognition.ai/blog/dont-build-multi-agents [dicek]

### 13.2 Dokumentasi platform (dibuka 24 Des 2026)

11. Claude Managed Agents overview. https://platform.claude.com/docs/en/managed-agents/overview [dicek]
12. Multiagent orchestration. https://platform.claude.com/docs/en/managed-agents/multiagent-orchestration [dicek]
13. Workflow runs. https://platform.claude.com/docs/en/managed-agents/workflow-runs [dicek]
14. Session budgets. https://platform.claude.com/docs/en/managed-agents/budgets [dicek]
15. Define outcomes. https://platform.claude.com/docs/en/managed-agents/define-outcomes [dicek]
16. Task budgets. https://platform.claude.com/docs/en/build-with-claude/task-budgets [dicek]
17. Pricing (termasuk Claude Managed Agents pricing). https://platform.claude.com/docs/en/about-claude/pricing [dicek]
18. OpenAI Agents API overview. https://developers.openai.com/api/docs/guides/agents-api/overview [dicek]
19. OpenAI Agents API multi-agent. https://developers.openai.com/api/docs/guides/agents-api/multi-agent [dicek]
20. OpenAI Agents API sessions (pemulihan, idempotensi). https://developers.openai.com/api/docs/guides/agents-api/sessions [dicek]
21. OpenAI API changelog. https://developers.openai.com/api/docs/changelog [dicek]
22. Gemini managed agents overview. https://ai.google.dev/gemini-api/docs/agents [dicek] (dialihkan ke aistudio.google.com/docs/agents)
23. Gemini API release notes. https://ai.google.dev/gemini-api/docs/changelog [dicek]
24. Claude Code: dynamic workflows. https://code.claude.com/docs/en/workflows [dicek]
25. Claude Code: checkpointing. https://code.claude.com/docs/en/checkpointing [dicek]
26. Claude Code: subagents. https://code.claude.com/docs/en/sub-agents [dicek]

### 13.3 Papan benchmark yang melaporkan harness

27. ARC Prize leaderboard dan FAQ harness. https://arcprize.org/leaderboard ; https://arcprize.org/faqs ; hasil Opus 5.6: https://arcprize.org/results/anthropic-claude-opus-5-6 [dicek] — kode adapter: https://github.com/arcprize/arc-agi-3-benchmarking
28. SWE-bench leaderboard data (Verified). https://github.com/SWE-bench/swe-bench.github.io (berkas `data/leaderboards.json`) [dicek]
29. Terminal-Bench (papan menampilkan kolom model dan agent terpisah, resolusi dengan CI 95%, biaya, token; data dirender JavaScript dan tidak terbaca otomatis). https://www.tbench.ai/ [dicek]

### 13.4 Makalah

30. Yang, J., Jimenez, C. E., Wettig, A., Lieret, K., Yao, S., Narasimhan, K., Press, O. (2024). SWE-agent: Agent-Computer Interfaces Enable Automated Software Engineering. arXiv 2405.15793. https://arxiv.org/abs/2405.15793 [dicek]
31. Kapoor, S., Stroebl, B., Siegel, Z. S., Nadgir, N., Narayanan, A. (2024). AI Agents That Matter. arXiv 2407.01502. https://arxiv.org/abs/2407.01502 [dicek]
32. Cemri, M., Pan, M. Z., Yang, S., dkk. (2025). Why Do Multi-Agent LLM Systems Fail? arXiv 2503.13657 (v3). https://arxiv.org/abs/2503.13657 [dicek]
33. Kapoor, S., Stroebl, B., Kirgis, P., dkk. (2025). Holistic Agent Leaderboard: The Missing Infrastructure for AI Agent Evaluation. arXiv 2510.11977. https://arxiv.org/abs/2510.11977 [dicek]
34. Kim, Y., Gu, K., Park, C., dkk. (2025/2026). Towards a Science of Scaling Agent Systems. arXiv 2512.08296 (v3, 8 Apr 2026). https://arxiv.org/abs/2512.08296 [dicek]
35. Graham, R. L. (1966). Bounds for Certain Multiprocessing Anomalies. Bell System Technical Journal 45(9):1563–1581. https://doi.org/10.1002/j.1538-7305.1966.tb01709.x [dicek: metadata Crossref]
36. Graham, R. L. (1969). Bounds on Multiprocessing Timing Anomalies. SIAM J. Appl. Math. 17(2):416–429. https://doi.org/10.1137/0117039 [dicek: metadata Crossref]
37. Young, J. W. (1974). A first order approximation to the optimum checkpoint interval. Communications of the ACM 17(9):530–531. https://doi.org/10.1145/361147.361115 [dicek: metadata Crossref]
38. Daly, J. T. (2006). A higher order estimate of the optimum checkpoint interval for restart dumps. Future Generation Computer Systems 22(3):303–312. https://doi.org/10.1016/j.future.2004.11.016 [dicek: metadata Crossref]

### 13.5 Sumber primer studi kasus (data proyek sendiri)

39. `_swarm/PLAN.md`, `_swarm/LOG.md`, `_swarm/FACTS.md`, `_swarm/workflows/research.workflow.js`, `_swarm/workflows/build.workflow.js` proyek ini [dicek]
40. `../AI Voice/_swarm/PLAN.md` §1 dan §5; `../AI Image/_swarm/PLAN.md` §5–§6; `../AI Image/_swarm/FACTS-RISET.md` (catatan R06 tentang scratchpad) [dicek; hanya dibaca]

### 13.6 Cara membaca sumber terpenting

**Rajasekaran (Anthropic), "Harness design for long-running application development".** Baca bagian "Why naive implementations fall short" untuk dua mode gagal (koherensi saat konteks penuh, self-evaluation). Lalu tabel solo vs harness dan tabel rincian biaya DAW: ini satu-satunya sumber primer yang memberi durasi dan dolar per peran agent. Bagian "Iterating on the harness" adalah pelajaran metodologis paling berharga: hapus satu komponen per kali, karena setiap komponen menyandikan asumsi tentang kelemahan model.

**Kim dkk., "Towards a Science of Scaling Agent Systems" (v3).** Fokus pada desain eksperimen: tool, prompt, dan compute distandarkan agar efek arsitektur terisolasi. Angka utama ada di abstrak (+80,8% / −70,0%; R² 0,373; 87% prediksi arsitektur terbaik). Waspadai perbedaan versi (v1: 180 konfigurasi) dan bahwa "relative performance change" adalah persentase relatif, bukan poin persentase.

**Anthropic, "How we built our multi-agent research system".** Baca sebagai laporan rekayasa, bukan makalah: angka 90,2% berasal dari eval internal yang tidak dipublikasikan. Bagian paling bisa dipakai: prinsip prompting delegasi (tujuan, format keluaran, tool, batas), aturan skala upaya, dan bagian "Production reliability" (state, checkpoint, rainbow deployment, eksekusi sinkron sebagai hambatan).

**Cemri dkk., "Why Do Multi-Agent LLM Systems Fail?"** Gunakan taksonominya (desain sistem, misalignment antar-agent, verifikasi tugas) sebagai daftar periksa saat mendiagnosis log multi-agent. Perhatikan bahwa sebagian anotasi skala besar dibuat dengan LLM-as-a-judge yang divalidasi terhadap anotator manusia.

**ARC Prize FAQ + leaderboard.** Sebelum memakai angka ARC-AGI-3, baca definisi dua harness di FAQ. Bandingkan hanya dalam satu harness antar-model, atau dalam satu model antar-harness; jangan mencampur. Halaman hasil per model memuat skor dan biaya per effort.

## 14. Glosarium modul

Istilah milik M33 (`meta.terms`, ditulis persis):

- **Harness**: sistem perangkat lunak di sekitar model yang menentukan loop, tool, isi konteks di setiap langkah, memori di luar konteks, izin dan sandbox, penyimpanan keadaan dan pemulihan, anggaran, dan verifikasi. ARC Prize: harness mengendalikan informasi yang dibawa model dari satu aksi ke aksi berikutnya. Istilah belum baku; sebagian vendor memakainya hanya untuk loop.
- **Orchestrator**: agent (atau skrip) yang memecah tugas, menulis brief, mendelegasikan ke agent lain, lalu menggabungkan hasilnya; memegang rencana keseluruhan.
- **Subagent**: agent yang menerima subtugas dari orchestrator, bekerja di konteks terpisah, dan mengembalikan laporan ringkas atau artefak.
- **Fan-out**: menjalankan banyak agent atau subtugas yang sama bentuknya secara paralel, lalu mengumpulkan hasilnya (fan-in); efektif hanya bila subtugas independen.
- **Isolasi konteks**: setiap agent punya riwayat percakapan sendiri; apa yang tidak ada di brief, berkas yang dibaca, atau hasil tool-nya tidak diketahui agent itu.
- **Handoff**: serah terima kerja antar-agent atau antar-sesi: brief ke bawah, laporan atau artefak ke atas, atau catatan untuk sesi berikutnya; titik tempat informasi paling sering hilang.
- **Anggaran tugas**: batas sumber daya untuk satu tugas atau run (token, dolar, waktu, jumlah agent) beserta kebijakan saat batas tercapai; bisa anjuran (task budget Anthropic) atau keras (session budget, `max_tokens`, batas jalur).
- **Checkpoint dan resume**: menyimpan keadaan kerja di luar proses (berkas, log sesi, hasil agent tersimpan) sehingga setelah terputus pekerjaan dilanjutkan dari titik simpan terakhir, bukan dari nol.
- **Idempoten**: sifat langkah yang bila dijalankan dua kali menghasilkan keadaan sama dengan sekali, \(f(f(x)) = f(x)\); syarat agar percobaan ulang dan resume aman.
- **Platform agent terkelola**: layanan vendor yang menjalankan harness, sandbox, dan sesi agent (mis. Claude Managed Agents, OpenAI Agents API, Gemini Managed Agents), sehingga aplikasi cukup mengirim tugas dan menerima peristiwa.
- **Verifikasi mandiri**: pemeriksaan hasil oleh mekanisme yang tidak bergantung pada penilaian agent pelaksana atas dirinya sendiri: pemeriksa mekanis (lint, tes, skema), agent pemeriksa berkonteks terpisah, atau manusia.
- **Bidang kendali**: kumpulan berkas dan alat yang mengatur kerja swarm (rencana, status yang dihitung dari artefak, log, kepemilikan, templat brief, skrip orkestrasi); padanan *control plane*.

Istilah tambahan (tidak dimiliki modul lain menurut `OWNERSHIP.md`):

- **Makespan**: waktu jam-dinding dari mulai sampai tugas terakhir selesai pada sekumpulan jalur.
- **Antrean bergulir**: penjadwalan di mana jalur yang bebas langsung mengambil tugas berikutnya dari antrean bersama.
- **Brief subagent**: instruksi yang berdiri sendiri untuk subagent: tujuan, masukan, batas, aturan, format keluaran, kriteria selesai.
- **Laporan balik**: ringkasan terstruktur yang dikembalikan subagent ke orchestrator, idealnya dengan field untuk keraguan.
- **Context reset**: mengosongkan konteks dan memulai agent baru dengan artefak serah terima, alternatif compaction (Anthropic, Mar 2026).
- **Workflow dinamis**: program (skrip) yang ditulis agent atau manusia untuk menjalankan banyak agent dalam fase dan menggabungkan hasilnya tanpa melewati konteks orchestrator (Claude Code, Claude Managed Agents).
- **Session budget**: batas belanja dolar keras untuk satu sesi Claude Managed Agents, dihitung dengan harga daftar.
- **Kunci tugas**: berkas penanda bahwa sebuah tugas sedang dikerjakan satu agent (mis. `current_tasks/<tugas>.txt`), mencegah dua agent mengerjakan hal yang sama.
- **Meta-harness**: sistem dengan antarmuka umum (sesi, harness, sandbox) yang bisa menampung berbagai harness, sebutan Anthropic untuk Managed Agents.

Istilah milik modul lain yang dipakai di sini (tautkan dengan `data-g`, jangan didefinisikan ulang): Scaffold, Sandbox, Agent, Loop agent, Trajektori, Time horizon (M32); Compaction, Context editing, Prompt caching, Memori di luar konteks, Anggaran konteks (M27); Agent Skills, MCP, Tool paralel, Computer use (M31); LLM sebagai juri (M40).

## 15. Catatan ketidakpastian & koreksi

### 15.1 Belum terverifikasi atau perlu kehati-hatian

1. **Angka token di log proyek** (±289–363 ribu per agent riset; ±3,7–5,4 juta per gelombang) adalah angka yang dilaporkan tool. Definisinya tidak dirinci di log dan kemungkinan bukan token tertagih kumulatif (loop agent dengan ±50–90 tool call biasanya mengirim ulang konteks berkali-kali). Jangan mengubahnya menjadi dolar.
2. **Kalibrasi limit** B = 8.096.000 unit hanya dari satu insiden (16 agent × 11.000 × 46 menit) dan tidak konsisten dengan proyek ini (gelombang 1–4 memakai ±17 juta "token" dalam ±7,5 jam tanpa menyentuh limit). Kemungkinan penyebab: paket akun, model, atau cara limit dihitung berbeda. Limit akun tidak dinyatakan vendor dalam token di sumber yang dibuka; angka di lab harus berlabel ilustrasi.
3. **C compiler**: hitungan naif dengan harga daftar Opus 4.6 ($5/$25 per 1 juta token, tanpa cache) memberi $13.500, sedangkan artikel menulis "just under $20,000". Artikel tidak merinci campuran cache read/write; selisihnya tidak bisa direkonstruksi.
4. **Kolom biaya ARC-AGI-3**: papan tidak menyebut eksplisit run mana yang dihitung; pada Opus 5.6 nilainya ($12,0K) sama dengan biaya run Standard XHigh di halaman hasil, jadi kemungkinan biaya run Standard terbaik.
5. **SWE-bench**: entri `checked: false` adalah klaim pengirim. Satu entri SWE-agent bertanggal 2024-06-20 bertag `claude-3-5-sonnet-20241022` (model yang rilis Oktober 2024) tampak salah tag dan tidak dipakai. Data leaderboard terakhir diubah 2026-09-01 (commit "Drop bash-only board"); entri Verified terbaru 2026-02-26. Entri "Harness AI" adalah produk perusahaan Harness (harness.io), kebetulan nama, bukan istilah harness; entri "Tools" tidak bertag organisasi (situs pengirim anthropic.com).
6. **LangChain** tidak melaporkan jumlah percobaan atau interval kepercayaan; selisih 13,7 poin ≈ 1,9 galat baku bila run independen.
7. **Kim dkk.**: angka berbeda antarversi (v1 180 konfigurasi; v3 260). Riset ini mengutip v3.
8. **Tanggal peluncuran produk**: Claude Managed Agents (header beta `managed-agents-2026-04-01`, posting engineering 8 Apr 2026) dan tipe `multiagent_20261001` tidak dicek tanggal peluncurannya di catatan rilis. Pengumuman blog "Claude Managed Agents: get to production 10x faster" tidak dibuka; angka $0,08/jam diambil dari halaman pricing resmi, bukan dari pihak ketiga.
9. **Versi Claude Code** yang disebut dokumentasi workflows (v2.1.269, v2.1.271, v2.1.305, v2.1.319) tidak dicek tanggal rilisnya.
10. **Perilaku resume workflow pada skrip berjalur dinamis** (`Promise.all` dengan indeks bersama, seperti skrip proyek ini): urutan mulai agent saat diputar ulang bisa berbeda dari run asli karena hasil tersimpan kembali hampir seketika, sehingga agent sesudah titik beda dijalankan ulang. Ini analisis riset ini terhadap aturan putar ulang yang terdokumentasi, belum diuji.
11. **Gemini Managed Agents**: hanya halaman ringkasan dan catatan rilis yang dibuka; harga, batas, dan parameter rinci tidak diriset. Halaman agents menyebut Antigravity "built with Gemini Hydrogen", sedangkan catatan rilis 18 Des 2026 menyebut Helium menggantikan Hydrogen; model default agent pada tanggal riset tidak dicek lebih lanjut.
12. **xAI** (Grok Build, multi-agent Grok 4.20) dari catatan pramuka S1 tidak dibuka di sumber primer dan sengaja tidak dicantumkan.
13. **Leaderboard Terminal-Bench** dirender JavaScript; skor per pasangan model–agent tidak terbaca otomatis. Hanya keberadaan kolom "MODEL" dan "AGENT" terpisah serta CI 95% yang dicek.
14. **Model topologi `lab-topologi-agent-3d`** adalah model ilustratif buatan riset ini (bukan dari makalah). Arah kesimpulannya sejalan dengan Kim dkk. dan Anthropic, tetapi angka menitnya sintetis.

### 15.2 Koreksi terhadap spesifikasi, FACTS, dan catatan pramuka

1. **Pramuka S1 §7.1** menulis "OpenAI Multi-agent (beta 2026-09-29: model mendelegasikan ke subagent dalam satu request)". Changelog OpenAI: Multi-agent orchestration beta di Responses API sudah datang bersama GPT-5.6 pada **9 Jul 2026**; tanggal 29 Sep 2026 adalah dukungan untuk GPT-6.1 Sol.
2. **Spesifikasi, Deliverable 4** menyebut insiden "scratch saling timpa" bersama log AI Voice. Sumber insiden itu adalah **AI Image** (catatan agent R06 di `../AI Image/_swarm/FACTS-RISET.md`), bukan AI Voice.
3. **Spesifikasi `lab-antrean-jalur`** meminta preset "dengan angka durasi dari log proyek kursus tetangga". Log tetangga hanya memuat durasi riset dan build; durasi verifikasi dan review tidak tercatat terpisah (AI Voice tidak punya tahap verifikasi). Preset memakai riset 30 menit (rata-rata log AI Voice 29,69) dan build 140 menit (PLAN §5; rata-rata log AI Voice 131,2), sedangkan verifikasi 25 dan review 40 menit adalah perkiraan PLAN §5. Beri label demikian di halaman.
4. **FACTS §6** "20 agent riset sekaligus menghabiskan limit 5 jam akun dalam ±45 menit": log AI Voice lebih rinci, yaitu 20 agent diluncurkan dengan 16 berjalan dan 4 antre, mulai 13:21, limit ±14:07 (±46 menit), dan 11 berkas tertulis (6 lengkap, 5 parsial). Usul redaksi FACTS: tambahkan "16 berjalan, 4 antre".
5. **Ruang lingkup "memori berkas dan skill"**: istilah Agent Skills milik M31 dan Sandbox milik M32. Anchor `s-sandbox-checkpoint` tetap dipakai, tetapi definisi sandbox ditautkan ke M32.
6. **Kartu task budgets R27 (K9)** dilengkapi di sini: minimum `total` 20.000 token; tidak tersedia di Claude Code, Cowork, dan Managed Agents (pakai session budget); mengubah `remaining` tiap permintaan merusak cache prefix.
7. Spesifikasi menyebut G6 "Skor yang sama-sama memakai model yang sama tetapi harness berbeda (data bersumber)": terpenuhi dengan dua sumber berprotokol berbeda (ARC-AGI-3 dan SWE-bench Verified). Keduanya **tidak boleh digabung dalam satu sumbu**.

### 15.3 Koreksi dari build dan review M33 (26 Des 2026)
- §2.9 dan spesifikasi menulis "build 2 jalur": sejak permintaan user 24 Des 2026 21:48 ("4 by 4") semua run build memakai 4 jalur (LOG, CLAUDE.md). Halaman memakai "build 4 jalur (semula 2)", dengan preset 2 jalur tetap ada sebagai "menurut PLAN §5".
- Resep G6 §8 (ARC-AGI-3) tidak dipakai, karena FACTS dan FOUNDATION-SPEC §5 melarang data ARC Prize direproduksi sebagai aset atau gambar berdata. Gambar 33.2 memakai 9 titik SWE-bench Verified Claude Sonnet 4, LangChain 52,8 → 66,5, dan SWE-agent +10,7 poin; angka ARC-AGI-3 hanya dikutip di prosa dengan tautan. Data papan SWE-bench berlisensi CC BY-NC 4.0 (dicek builder: GitHub API + berkas LICENSE), diatribusikan di caption, src-date, dan referensi.
- Sidecar `vektor_uji_rumus.limit` memakai B = 8.100.000 (t* 736,4/368,2/184,1/92), sedangkan teks §2.6 memakai 8.096.000. Halaman dan `rumus_harness.py` memakai 8.096.000 (t* 736,0/184,0/92,0/46,0); P(selesai) sama pada 3 desimal.
- §2.5 "simpan per bagian lebih sering dari optimum Young": dengan biaya tulis realistis C = 0,05 menit (asumsi berlabel) dan M = 120, Δ* = 3,46 menit, jadi justru sejalan dengan simpan tiap 2–3 menit.
- Data verifikasi diperluas dari gelombang 1–4 (25/26) ke 7 gelombang dari LOG: 46 dari 47 catatan riset final masih memuat klaim salah; hanya R11 yang bersih. Perkiraan PLAN §5 (build 140 + review 40 menit) ±2× lebih lambat dari kenyataan: build gelombang 2 menyelesaikan 8 modul di 4 jalur dalam 183 menit (±90 menit per putaran).
- Klaim p95 TTFT turun > 90% (§2.5) tidak dipakai karena verifikator mencatat angkanya tidak terbaca utuh; halaman hanya memuat p50 ±60%. Lab topologi menangani kelompok hierarki tak seimbang secara eksak (kelompok terbesar menentukan waktu), bukan membulatkan K ke kelipatan G seperti saran §7.1; untuk K kelipatan G hasilnya identik dengan vektor uji.
- Semua vektor uji §7 direproduksi di browser (selftest 126/126) dan di Python (Monte Carlo 42,274/34,247/32,541, bootstrap 58,7/115,2, biaya 11 kasus). Reviewer menelusuri 224 fakta tanpa satu pun yang salah; perbaikannya bersifat pedagogi (galat baku binomial, bootstrap, discrete-event), signature kartu `math.log` (`math.log(x, [base=math.e])`, sama dengan kartu M30), dan satu label kanvas. Orchestrator menambah contoh hidup: build gelombang 5 berhenti oleh batas 5 jam pukul 01:19 dan dilanjutkan pukul 01:40 dengan `resumeFromRunId` (26 Des 2026).

### Log verifikasi (24 December 2026)

Verifikator independen (agent verifikasi M33). Sumber primer dibuka ulang hari ini; angka dihitung ulang di `.work/scratch/verifikasi-M33/cek.py`. Lint awal dan akhir: `"ok": true`.

| Klaim | Verdict | Sumber | Perubahan |
|---|---|---|---|
| ARC-AGI-3 Opus 5.6: Standard 86,6%, Adapter 100,0%, biaya $12,0K, rilis 2026-12-21 | benar | arcprize.org/leaderboard; /results/anthropic-claude-opus-5-6 | — |
| ARC-AGI-3 sembilan model lain di G6 (GPT-6.3 Astra 83,0/100; Fable 5.2 81,2/97,7; Sonnet 5.6 70,7/92,8; GPT-6.2 Astra 70,3/100; Gemini 4 Carbon 65,1/99,1; GPT-6.2 Sol 54,9/98,2; Sonnet 5.5 24,3/72,4; GPT-6 Sol 4,6/23,0; Haiku 5.5 0,5/2,8) | benar | arcprize.org/leaderboard | — |
| Opus 5.6 per effort: Standard 76,6–86,6% ($9,1K–$15,1K), Adapter 97,8–100% ($7,6K–$8,7K); XHigh $12,0K vs $7,6K; Adapter lebih murah di tiap effort | benar | /results/anthropic-claude-opus-5-6 | — |
| Kutipan FAQ "A harness controls what information…" dan adapter OpenAI "preserves opaque reasoning… automatically compacts" | benar | arcprize.org/faqs | — |
| SWE-bench Verified, Claude Sonnet 4, satu model, satu percobaan: 9 entri 57,0–74,8%; terverifikasi 64,93–70,8% | benar (dihitung ulang) | github.com/SWE-bench/swe-bench.github.io, `data/leaderboards.json` cabang `master` | catatan label di bawah tabel |
| SWE-agent +10,7 poin persentase vs agent shell Linux saja (ablation SWE-bench Lite, GPT-4 Turbo) | benar | arxiv.org/html/2405.15793v3 §1 | — |
| LangChain: 52,8 → 66,5 (Terminal Bench 2.0, 89 tugas, GPT-5.2-Codex); xhigh 53,9 vs high 63,6; Top 30 → Top 5 | benar | blog LangChain, 17 Feb 2026 | — |
| Kim dkk. 2512.08296: v1 9 Des 2025, v3 8 Apr 2026; 260 konfigurasi; +80,8% / −70,0%; 87%; R² 0,373 | benar | arxiv.org/abs/2512.08296 | — |
| Cemri dkk. 2503.13657: v1 17 Mar 2025, v3 26 Okt 2025; 1.600+ jejak, 7 framework, 150 jejak, kappa 0,88, 14 mode dalam 3 kategori | benar | arxiv.org/abs/2503.13657 | — |
| HAL 2510.11977 (13 Okt 2025): 21.730 rollout, 9 model, 9 benchmark, ±$40.000 | benar (angka 2,5 miliar token tidak dicek ulang) | arxiv.org/abs/2510.11977 | — |
| Penulis dan tahun SWE-agent (2024) dan "AI Agents That Matter" (2024) | benar | arxiv.org | — |
| Anthropic multi-agent research (13 Jun 2025): 90,2%; ±4× dan ±15× token; 80% dan 95% varians BrowseComp; 3–5 subagent paralel | benar | anthropic.com/engineering/multi-agent-research-system | — |
| C compiler (5 Feb 2026): 16 agent, ±2.000 sesi, dua minggu, 2 miliar token masuk, 140 juta keluar, "just under $20,000", 100.000 baris, Linux 6.9, kutipan "Every agent would hit the same bug" | benar | anthropic.com/engineering/building-c-compiler | — |
| Harness design (24 Mar 2026): solo $9 vs harness 6 jam $200; "over 20x"; DAW 3 jam 50 mnt $124,70; putaran build 1 $71,08 | benar | anthropic.com/engineering/harness-design-long-running-apps | — |
| Scaling Managed Agents (8 Apr 2026): kutipan session/harness/sandbox; p50 TTFT turun ±60%; "meta-harness"; context anxiety Sonnet 4.5 | benar (angka p95 tidak terbaca utuh di potongan) | anthropic.com/engineering/managed-agents | — |
| Effective harnesses (26 Nov 2025, Justin Young): "over 200 features", field `passes`, alasan memilih JSON | benar | anthropic.com/engineering/effective-harnesses-for-long-running-agents | — |
| OpenAI Harness engineering: ±1 juta baris, ±1.500 PR, lima bulan, 0 baris manual, "a map, not a 1,000-page instruction manual", AGENTS.md ±100 baris, `docs/` sebagai system of record | benar | openai.com/index/harness-engineering | — |
| Harga Anthropic: Fable 5.2 $8/$40; Opus 5.6 $4/$20; Sonnet 5.6 $2/$10; Haiku 5.5 $0,10/$0,50 (≤ 100K) dan $0,50/$2,50 (> 100K); cache read 0,025× / 0,05× / 0,1×; tulis 1,25× / 2×; Batch −50% | benar | platform.claude.com/docs/en/about-claude/pricing | — |
| Managed Agents: $0,08 per jam sesi `running`; web search $10 per 1.000; diskon Batch tidak berlaku; contoh resmi $0,58 dan $0,428 | benar | idem, bagian Claude Managed Agents pricing | — |
| Header beta `managed-agents-2026-04-01`; "Pre-built, configurable agent harness…"; `anthropic-version: 2026-10-21` | benar | managed-agents/overview; managed-agents/define-outcomes | — |
| `multiagent_20261001`; delegasi satu tingkat (galat 400); ≤ 20 agent per daftar `predefined_agents`; ≤ 25 thread anak (yang idle dihitung, thread utama tidak); semua agent berbagi sandbox, filesystem, kredensial vault | benar | managed-agents/multiagent-orchestration; managed-agents/session-threads | — |
| Workflow run: 64 thread bersamaan (tidak dijamin), 1.000 agent (`thread_limit_error`), umur 24 jam default (`timeout_error`), 10 run terbuka (`max_workflow_runs_error`), agent gagal biasanya diulang sekali | benar | managed-agents/workflow-runs | — |
| Session budget: `amount` = sen bulat sebagai string ("125" = $1,25), ditegakkan di antara permintaan model | benar; frasa "hanya bisa dipasang saat pembuatan" terlalu mutlak | managed-agents/budgets; managed-agents/workflow-runs ("Raising or removing the budget…") | K1 diperhalus |
| Outcomes: `max_iterations` default 3, maks 20; grader berkonteks terpisah | benar | managed-agents/define-outcomes | — |
| Task budgets: beta `task-budgets-2026-03-13`; minimum 20.000 token; tidak tersedia di Claude Code, Cowork, Managed Agents; `remaining` default = `total`; hitung mundur hanya terlihat model | benar | build-with-claude/task-budgets | — |
| Changelog OpenAI 2026: Multi-agent bersama GPT-5.6 (9 Jul); Agents API beta publik "managed Codex harness" (10 Sep); GPT-6.1 Sol Multi-agent (29 Sep); compaction latar default, time awareness, automatic review (30 Okt); persistent reasoning GPT-6.3 Astra 24 jam (11 Des); `set_outcome` + evaluator, `max_iterations: 2` = satu revisi (14 Des) | benar | developers.openai.com/api/docs/changelog | — |
| Agents API: "gives your application access to the Codex harness through an OpenAI-managed API"; `max_concurrent_subagents` default 6 di luar koordinator (contoh overview memakai 4, panduan multi-agent 2 dan 3); Idempotency-Key jendela 24 jam untuk pesan, tidak menjamin satu sesi saat pembuatan; stream tidak memutar ulang | benar | agents-api/overview, /multi-agent, /sessions | — |
| Claude Code workflows: 16 agent bersamaan default, 1–256 lewat env (v2.1.269+), 4.096 item, 1.000 `agent()`, restart macet ≤ 5, jeda prefix ≤ 5 detik (`CLAUDE_CODE_WORKFLOW_PREFIX_STAGGER_MS`), peringatan > 25 agent atau > 1,5 juta token, small/medium/large < 5 / < 10 / < 50 | benar | code.claude.com/docs/en/workflows; /env-vars | K8: ditambah "lebih sedikit bila CPU sedikit" |
| Jeda di limit pemakaian: sesi interaktif, `autoContinueAtUsageLimit`, reset ≤ 24 jam, belum menunggu dua kali, v2.1.271+ | benar tetapi kurang lengkap | code.claude.com/docs/en/workflows ("or v2.1.319 or later … in the Desktop") | §2.5 dilengkapi v2.1.319+ untuk tab Code desktop |
| Checkpointing: 100 checkpoint terakhir per sesi, dibersihkan ±30 hari, perubahan Bash tidak dilacak, bukan pengganti version control; Explore/Plan dimulai tanpa CLAUDE.md | benar | code.claude.com/docs/en/checkpointing; /sub-agents | — |
| Empat video §12 (`mR-WAvEPRwE`, `am_oeAoUhew`, `D7_ipDqhtwk`, `X1kp-ABIIxQ`): judul, kanal, durasi, tanggal | benar (`ok: true`, embeddable) | `node tools/yt-verify.mjs` | — |
| LOG proyek: gelombang 1–4 102/121/107/69 menit; 6/8/8/4 modul; 25 dari 26 modul memuat klaim salah (hanya M11 lolos bersih); rentang klaim salah per gelombang | benar | `_swarm/LOG.md` | — |
| Cek numerik Python: \(kE(D/k)\) 42,276/34,231/32,539 (Monte Carlo stdlib independen 42,35/34,25/32,54); Young 10,95/5,48; Graham 151,25; galat baku 2,05 dan ±5,2; P(selesai) 0,925/0,701/0,402/0; makespan limit 880/640/620/610/605; semua vektor biaya §7.5; soal 6 $0,652; \(I\) = 4.675.000; `harness.py` dijalankan ulang dengan keluaran identik | benar | `cek.py`; `.work/scratch/riset-M33/harness.py` | — |
| Tabel topologi §2.2/§7.1 dan vektor checkpoint §7.4 (dihitung ulang manual) | angka benar; kalimat "orchestrator turun ke 76 menit" salah arah (waktu naik dari 44) | §2.2 | diperbaiki menjadi "menjadi 76 menit (naik dari 44)" |

Catatan verifikator:
- SWE-bench: di `data/leaderboards.json` entri 64,93% bernama "Claude 4 Sonnet (20250514)" tanpa nama harness di field `name`; label "mini-SWE-agent" di catatan ini adalah atribusi riset (kemungkinan dari papan bash-only yang digabung), belum dicek di field lain. Di halaman, tulis "entri terverifikasi 64,93% (Claude 4 Sonnet, harness minimal tim SWE-bench, belum terverifikasi)" atau cukup sebut rentangnya.
- Tidak dicek ulang karena anggaran: klaim Gemini Managed Agents (`antigravity-preview-09-2026`, 17 Sep 2026, dashboard 8 Des 2026, Helium/Hydrogen), kutipan dan tanggal Cognition, nama penulis posting Anthropic #2, #6, #7 di §13, metadata DOI Graham/Young/Daly, statistik PLAN AI Voice dan AI Image, jumlah agent/tool call/token gelombang 1.

### Fakta lintas modul
- ARC-AGI-3 punya dua harness resmi: Standard (model membawa catatan antargiliran, percakapan panjang dipotong) dan Provider Adapter (setelan rekomendasi vendor, mis. adapter OpenAI mempertahankan reasoning opak dan memadatkan percakapan otomatis); Claude Opus 5.6 86,6% vs 100,0%, GPT-6.3 Astra 83,0% vs 100,0%, GPT-6.2 Sol 54,9% vs 98,2% — arcprize.org/leaderboard dan /faqs, 2026-12-24
- Opus 5.6 ARC-AGI-3 per effort: Standard 76,6–86,6% ($9,1K–$15,1K), Adapter 97,8–100% ($7,6K–$8,7K); XHigh: Standard 86,6% $12,0K vs Adapter 100% $7,6K — arcprize.org/results/anthropic-claude-opus-5-6, 2026-12-24
- SWE-bench Verified, Claude Sonnet 4, satu percobaan: 57,0–74,8% di 9 harness; entri terverifikasi tim 64,93% (mini-SWE-agent) sampai 70,8% (Moatless Tools) — github.com/SWE-bench/swe-bench.github.io data/leaderboards.json, 2026-12-24
- Claude Managed Agents: beta header `managed-agents-2026-04-01`; konsep agent, environment, session, events; tidak eligible ZDR/HIPAA (kecuali self-hosted); runtime $0,08 per jam sesi `running`; web search $10 per 1.000; diskon Batch tidak berlaku — platform.claude.com/docs (managed-agents/overview, about-claude/pricing), 2026-12-24
- Claude Managed Agents multiagent `multiagent_20261001`: subagents (1 tingkat, maks 25 thread anak, maks 20 agent per daftar), dynamic workflows, advisor; workflow run: 64 thread bersamaan, 1.000 agent per run, umur 24 jam default, 10 run terbuka per sesi; agent gagal biasanya diulang sekali — platform.claude.com/docs/en/managed-agents/multiagent-orchestration dan /workflow-runs, 2026-12-24
- Session budget Managed Agents: `budget = {"type": "limit", "max_list_cost": {"amount": "<sen>", "currency": "USD"}}`, keras, diperiksa di antara permintaan model, bisa lewat satu permintaan per thread, sesi idle dengan `budget_reached` — platform.claude.com/docs/en/managed-agents/budgets, 2026-12-24
- Outcomes Managed Agents: rubrik wajib, grader berkonteks terpisah, `max_iterations` default 3 maks 20; hasil satisfied / needs_revision / max_iterations_reached / failed / interrupted — platform.claude.com/docs/en/managed-agents/define-outcomes, 2026-12-24
- Task budgets Anthropic: beta `task-budgets-2026-03-13`, anjuran (API tidak menghentikan model), minimum 20.000 token, tidak tersedia di Claude Code/Cowork/Managed Agents — platform.claude.com/docs/en/build-with-claude/task-budgets, 2026-12-24
- OpenAI Agents API: beta publik 2026-09-10 ("managed Codex harness"); `multi_agent.max_concurrent_subagents` default 6; compaction latar belakang default sejak 2026-10-30; `set_outcome` + evaluator terpisah sejak 2026-12-14; Idempotency-Key 24 jam untuk pesan, tidak menjamin satu sesi saat pembuatan — developers.openai.com (agents-api docs, changelog), 2026-12-24
- OpenAI Multi-agent di Responses API: beta sejak GPT-5.6 (2026-07-09); GPT-6.1 Sol mendukungnya (2026-09-29) — developers.openai.com/api/docs/changelog, 2026-12-24
- Claude Code dynamic workflows: skrip JavaScript; default maks 16 agent bersamaan; 1.000 `agent()` per run; 4.096 item per `parallel()`/`pipeline()`; agent macet diulang ≤ 5 kali; resume mengembalikan hasil agent selesai sampai prompt pertama yang berbeda; jeda otomatis di limit pemakaian bila syarat terpenuhi — code.claude.com/docs/en/workflows, 2026-12-24
- Anthropic multi-agent research: lead Opus 4 + subagent Sonnet 4 +90,2% vs Opus 4 tunggal (eval internal); agent ±4× dan multi-agent ±15× token chat; token menjelaskan 80% varians BrowseComp — anthropic.com/engineering/multi-agent-research-system (13 Jun 2025), 2026-12-24
- Kim dkk. (arXiv 2512.08296 v3): 260 konfigurasi; perubahan relatif +80,8% (finansial terdekomposisi) sampai −70,0% (perencanaan sekuensial); prediksi arsitektur terbaik 87% — arxiv.org, 2026-12-24
- Anthropic C compiler: 16 agent, ±2.000 sesi, 2 miliar token masuk, 140 juta keluar, < $20.000, 100.000 baris, membangun Linux 6.9 — anthropic.com/engineering/building-c-compiler (5 Feb 2026), 2026-12-24
- Harness Anthropic game maker (Opus 4.5): solo 20 menit $9 vs harness 6 jam $200; harness DAW (Opus 4.6) 3 jam 50 menit $124,70 — anthropic.com/engineering/harness-design-long-running-apps (24 Mar 2026), 2026-12-24
- Verifikasi riset gelombang 1–4 proyek ini: 25 dari 26 modul berstatus final dan lolos lint masih memuat 1–7 klaim salah yang diperbaiki verifikator — _swarm/LOG.md, 2026-12-24
- Durasi agent kursus tetangga: riset AI Voice rata-rata 29,69 menit (n 13, 25–39); build AI Voice rata-rata 131,2 menit (n 20, 91–210; median 465 tool call); build AI Image rata-rata 63,91 menit (n 22, 31–106) — PLAN.md AI Voice §5 dan AI Image §6, 2026-12-24
- Harga daftar Anthropic 24 Des 2026 dicek ulang dan konsisten dengan R27: Fable 5.2 $8/$40, Opus 5.6 $4/$20, Sonnet 5.6 $2/$10, Haiku 5.5 $0,10/$0,50 (prompt ≤ 100K) dan $0,50/$2,50 (> 100K); Batch −50% — platform.claude.com/docs/en/about-claude/pricing, 2026-12-24
