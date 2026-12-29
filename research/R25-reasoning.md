# R25 — Reasoning Models & Test-time Compute
> Riset swarm • Tanggal: 2026-12-24 • Modul: modules/m25-reasoning/ • Status: final

## 0. Ringkasan untuk builder

1. **Satu kalimat inti modul:** token yang ditulis sebelum jawaban adalah *komputasi tambahan yang bisa dibeli*. Tanpa token antara, satu jawaban harus selesai dalam L layer (kedalaman tetap). Dengan T token thinking, rantai serial terpanjang menjadi kira-kira L·(T+1) layer. Itu sebabnya "berpikir" menolong, dan itu sebabnya ia ditagih.
2. **Aha moment 1 (s-cot):** kedalaman Qwen2.5-0.5B = 24 layer; 200 token coretan menaikkan batas serialnya ke 24 × 201 = 4.824 aplikasi layer. DeepSeek-R1 (61 layer) dengan 10.000 token thinking: 610.061. Tapi teori juga jujur: penjumlahan bisa dihitung paralel (carry-lookahead), jadi kegagalan model kecil pada penjumlahan panjang adalah soal algoritma yang dipelajari, bukan kemustahilan; masalah yang diyakini butuh langkah serial adalah seperti komposisi permutasi (Li dkk. 2024).
3. **Aha moment 2 (lab-scratchpad, hasil pengukuran sendiri):** pada Qwen2.5-0.5B base di CPU (30 soal per sel), jawaban langsung untuk penjumlahan n digit turun dari 96,7% (2 digit) ke 33,3% (8 digit) dan 6,7% (12 digit). Format coretan few-shot **tidak** menolong model sekecil ini (2 digit: 3/30; 4 dan 6 digit: 0/30): ia meniru bentuk coretan tetapi salah mengambil digit. Ini hasil negatif yang harus ditulis apa adanya dan justru mengajarkan butir 4. Angka lengkap di §7.5.
4. **"Reasoning model bukan prompt tersembunyi":** chain-of-thought lewat prompt hanya menolong model besar (Wei dkk. 2022: muncul pada model "cukup besar"); reasoning model dilatih dengan RL berhadiah terverifikasi supaya *memakai* token thinking dengan efektif (o1: kinerja naik dengan train-time dan test-time compute; DeepSeek-R1-Zero: AIME 2024 pass@1 15,6% → 77,9% murni lewat RL).
5. **Empat cara memakai test-time compute (G2):** (a) satu rantai lebih panjang, (b) banyak sampel + voting (self-consistency), (c) banyak sampel + verifier (best-of-N / pass@k), (d) pencarian pohon dengan penilai dan pemangkasan. Semuanya membeli ketepatan dengan token; hasilnya makin kecil.
6. **Matematika voting yang wajib dirasakan (lab-self-consistency):** n = 5, p = 0,6 → 0,68256; n = 41 → 0,9035; tetapi dengan korelasi antar-sampel ρ = 0,3 (beta-binomial) n = 15 hanya 0,636 dan untuk n → ∞ mentok di 0,643. Voting menolong kesalahan acak, tidak menolong kesalahan sistematis.
7. **Data nyata paling bernilai (lab-error-vs-effort):** papan ARC Prize (dibaca 24 Des 2026) memuat skor **per level effort** dengan biaya per tugas. GPT-6 Luna di ARC-AGI-2: none 0,0% ($0,004/tugas) → low 4,6% → medium 18,1% → high 31,4% → xhigh 41,9% → max 59,3% ($0,062). DeepSeek V4.1 Flash: none 1,7% → low 73,2% → high 78,9% → max 80,8%. Claude Fable 5.2: max (92,5%, $2,81) **lebih rendah** daripada xhigh (93,8%, $0,983). Itu tiga pelajaran sekaligus: hasil makin kecil, biaya naik cepat, dan "lebih lama" tidak selalu lebih baik. Catatan wajib dari halaman ARC: Fable 5.2 yang dirilis memakai tuning berbeda pada medium dan xhigh dibanding checkpoint yang diuji ARC (low, high, max sama), jadi setiap perbandingan xhigh vs max Fable 5.2 harus menyertakan catatan ini.
8. **Satu-satunya angka error-vs-waktu resmi yang bersih:** system card GPT-6.3 Astra (11 Des 2026) §3.4: tingkat mengulang error yang dilaporkan pengguna 3,4% pada setelan reasoning standar tertinggi, 2,1% bila diberi waktu sampai 24 jam (persistent); faktualitas umum 2,5% pada 24 jam. Hanya dua titik per seri: jangan mengarang kurva di antaranya.
9. **Kontrol effort per vendor (kartu `kind: 'api'`, disalin dari dokumentasi 24 Des 2026):** OpenAI `reasoning.effort` (none/minimal/low/medium/high/xhigh/max, subset per model; Astra low…max, default medium) + `reasoning.mode` (standard/pro) + persistent `reasoning.experimental.persistent.deadline: "24h"`; Anthropic `output_config.effort` (low…max) + `thinking: {"type": "adaptive"}` (selalu aktif di Fable 5.2, Opus 5.6, Sonnet 5.6); Google `thinking_level` (minimal…xhigh, subset per model); xAI `reasoning_effort` (Grok 4.7: low/medium/high/xhigh, tidak bisa dimatikan); DeepSeek `thinking` + `reasoning_effort` (low/high/max, default high); Qwen4 `reasoning_effort` (xhigh/high/low/off) + `preserve_thinking`; gpt-oss "Reasoning: low|medium|high" di system prompt.
10. **Thinking sebagai state (G4):** semua vendor besar mengembalikan thinking sebagai blok buram terenkripsi (Anthropic `signature`, OpenAI `encrypted_content`, Gemini `thought_signature`, xAI `reasoning.encrypted_content`) yang harus dikirim balik apa adanya. Blok itu **terikat** pada prefix percakapan, model, dan akun. Mengedit riwayat sebelum blok → Anthropic Fable 5.2 menolak dengan 400; OpenAI GPT-6.2+ membuang item (`prefix_mismatch`). Alasan resmi OpenAI: "safeguards against distillation". System card Astra: penyerang berhasil mengekstrak private reasoning pada 1,25% percobaan.
11. **Thinking tidak gratis:** semua vendor menagih thinking sebagai token keluaran walau teksnya tidak ditampilkan; thinking giliran lama yang tetap di konteks ditagih sebagai input (Anthropic). Contoh resmi Anthropic: 2.000 input + 3.000 thinking + 500 jawaban di Opus 5.5 = $0,078, dan thinking adalah porsi terbesar ($0,06).
12. **Efisiensi token adalah target training:** Qwen4 menyatakan thinking "markedly more concise across all effort levels"; Anthropic menyarankan mulai dari `high` di Fable 5.2 karena "most of the gain … is already present at high". Metrik yang benar: token (atau dolar) per tugas selesai, bukan per panggilan. Hati-hati: pada tugas agentik berlangkah banyak, effort rendah bisa *lebih mahal* (ARC-AGI-3: GPT-6.3 Astra low $41,2K vs max $22,1K per run; tip resmi Qwen4 senada).
13. **Faithfulness ≠ monitorability:** tulisan penalaran bukan rekaman komputasi. Turpin dkk. 2023 (penjelasan merasionalisasi bias, akurasi turun sampai 36%); Lanham dkk. 2023 (model lebih besar → CoT kurang faithful); Chen dkk. 2025 (reasoning model menyebut hint yang dipakainya sering < 20%); Baker dkk. 2025 (melatih melawan monitor CoT → obfuscated reward hacking). System card Astra mengukur CoT-only monitorability (g-mean²) dan CoT-Control (25,1% vs 32,4% pada QA).
14. **Penalaran laten:** Coconut (hidden state diumpankan balik; ProsQA 97,0% vs CoT 77,5%, tetapi GSM8k 34,1% vs CoT 42,9%); recurrent depth Huginn 3,5B; HRM 27M dan TRM 7M pada teka-teki. Kritik independen berdampingan: ARC Prize (hierarki HRM berdampak minimal), analisis TRM (voting 1.000 sampel menyumbang ±11 poin; tanpa ID teka-teki akurasi nol). Model berulang produksi (GLM-5.4, Inkling 2) adalah milik M21; di sini cukup sebagai jembatan.
15. **Jebakan terbesar builder:** (a) jangan menulis jumlah token thinking per level effort sebagai fakta vendor; yang ada hanya biaya per tugas di ARC Prize dan perkiraan turunan berlabel; (b) jangan mencampur skor ARC dari harness berbeda (Standard vs Provider Adapter) dalam satu garis; (c) nama parameter berbeda antar vendor dan bahkan antar API vendor yang sama (`reasoning.effort` vs `reasoning_effort`); (d) halaman OpenAI menyebut nilai `minimal` dan `none` yang tidak diterima semua model.

## 1. Urutan pengajaran yang direkomendasikan

Peta anatomi: sorot `seg-sampling` (loop autoregresif) dan cincin `ring-training` (RL) bergantian; untuk `s-thinking-sebagai-state` sorot konteks/riwayat.

| # | Anchor | Isi | Lab / gambar | Menit |
|---|---|---|---|---|
| 1 | `s-cot` | Chain-of-thought dan scratchpad; argumen kedalaman (L vs L·(T+1)); kapan tidak membantu (model kecil, tugas satu langkah, overthinking) | G1, `lab-scratchpad` | 22 |
| 2 | `s-test-time-compute` | Self-consistency (binomial, korelasi), best-of-N + verifier, Tree of Thoughts, hukum hasil yang makin kecil (Snell dkk., Large Language Monkeys) | G2, `lab-self-consistency`, `lab-pohon-penalaran-3d` | 30 |
| 3 | `s-reasoning-terlatih` | o1 (Sep 2024) → DeepSeek-R1 (Jan 2025) → model 2026; RL dengan reward terverifikasi (detail RL di M24); apa yang benar-benar diungkap | G3, G6 | 18 |
| 4 | `s-kontrol-effort` | Level effort per vendor, adaptive thinking, thinking selalu aktif, persistent reasoning 24 jam; data error/skor vs effort | `lab-error-vs-effort`, G5 | 22 |
| 5 | `s-thinking-sebagai-state` | Blok thinking terenkripsi, terikat prefix/model/akun, dikirim balik di loop tool; alasan anti-distilasi | G4 | 15 |
| 6 | `s-efisiensi-token` | Thinking ringkas sebagai target training; token per tugas sebagai metrik; overthinking; inverse scaling | (pakai ulang `lab-error-vs-effort`, mode "token per tugas") | 12 |
| 7 | `s-faithfulness` | Faithfulness vs monitorability; literatur 2023–2025; apa yang diuji system card Astra | — (kotak studi kasus) | 18 |
| 8 | `s-penalaran-laten` | Coconut, recurrent depth, HRM/TRM; klaim dan kritik berdampingan; tautan ke M21 | — (tabel klaim–kritik) | 10 |
| 9 | `s-biaya-reasoning` | Rumus biaya per tugas, efek cache, memilih effort; tautan ke M45 | `lab-ekonomi-thinking` | 18 |

Alasan urutan: `s-cot` memberi intuisi mekanistik (token = langkah serial), `s-test-time-compute` memperluasnya ke banyak jalur, baru `s-reasoning-terlatih` menjelaskan mengapa model 2025–2026 berbeda dari "prompt langkah demi langkah". Kontrol effort dan state adalah sisi API yang dipakai pembaca setiap hari; faithfulness dan laten adalah bagian kritis; biaya menutup dan menjawab pertanyaan pemandu. Tidak ada anchor tambahan.

## 2. Penjelasan konsep inti

### 2.1 Chain-of-thought dan scratchpad (`s-cot`)

**Intuisi.** Manusia menjumlahkan 4721 + 3856 dengan mencoret: satuan dulu, simpan carry, lanjut. Model bahasa autoregresif juga bisa "mencoret": setiap token yang ia tulis menjadi masukan langkah berikutnya. Menulis langkah antara berarti memecah satu lompatan besar menjadi banyak lompatan kecil.

**Definisi.**
- *Scratchpad* (Nye dkk., 30 Nov 2021, arXiv 2112.00114): model dilatih atau diminta menulis hasil antara (misalnya jejak eksekusi program atau langkah penjumlahan) di "buffer" sebelum jawaban. Pada paper aslinya model di-*fine-tune* dengan coretan.
- *Chain-of-thought prompting* (Wei dkk., 28 Jan 2022, arXiv 2201.11903): beberapa contoh few-shot yang memuat langkah penalaran dalam bahasa alami. Abstraknya: PaLM 540B dengan delapan contoh CoT mencapai state of the art GSM8K, melampaui GPT-3 yang di-fine-tune plus verifier; kemampuan ini "emerge naturally in sufficiently large language models".
- *Zero-shot CoT* (Kojima dkk., 24 Mei 2022, arXiv 2205.11916): cukup menambahkan "Let's think step by step"; text-davinci-002 MultiArith 17,7% → 78,7%, GSM8K 10,4% → 40,7%.

**Penurunan wajib: hitungan kedalaman (argumen kualitatif yang rapi).**
Misalkan decoder-only Transformer dengan L layer. Tulis \(h^{(\ell)}_t\) untuk residual stream di posisi t setelah layer ℓ.
1. Di dalam satu forward pass, \(h^{(\ell)}_t\) bergantung pada \(h^{(\ell-1)}_{\le t}\) (attention melihat posisi sebelumnya di layer yang sama tingkatnya, MLP melihat posisinya sendiri). Informasi hanya bisa bergerak **naik satu layer** per langkah komputasi serial; bergerak ke kanan (ke posisi lebih akhir) tidak menambah kedalaman.
2. Maka rantai dependensi serial terpanjang dari token masukan ke logit jawaban, tanpa token tambahan, adalah L layer (ditambah konstanta untuk embedding dan unembedding). Lebar (jumlah head, d_model, panjang konteks) menambah komputasi **paralel**, bukan serial.
3. Saat model menulis token \(y_1\), token itu di-sampling dari \(h^{(L)}_t\) lalu dimasukkan kembali sebagai masukan posisi t+1 di layer 0. Informasi dari puncak menara kini bisa memulai menara baru: rantai serial bisa melewati L layer lagi.
4. Dengan T token antara sebelum jawaban, rantai terpanjang ≈ \(L\cdot(T+1)\):
$$ D_{\text{serial}}(T) \approx L\,(T+1). $$
5. Angka: Qwen2.5-0.5B (config: 24 layer) → 24 tanpa coretan, 24 × 201 = 4.824 dengan 200 token coretan. DeepSeek-R1 (arsitektur DeepSeek-V3, 61 layer) dengan 10.000 token thinking → 610.061.
6. Batas jujur: kanal informasi antar-menara sempit, hanya satu token diskret (±17 bit untuk kosakata ±150 ribu) per langkah, ditambah KV cache yang tetap bisa dibaca. Tokennya sendiri tidak harus bermakna: Pfau dkk. 2024 (arXiv 2404.15758) menunjukkan token pengisi "......" bisa memberi komputasi tambahan pada tugas tertentu, walau sulit dipelajari.

**Teori pendukung** (cukup disebut, tanpa bukti): Li dkk. 2024 (arXiv 2402.12875) — Transformer berkedalaman konstan dengan presisi konstan tanpa CoT hanya bisa menyelesaikan masalah di AC⁰; dengan T langkah CoT bisa menyelesaikan masalah apa pun yang bisa dihitung sirkuit boolean berukuran T. Merrill & Sabharwal (arXiv 2310.07923) — jumlah langkah decoding menentukan kelas masalah (linear → bahasa reguler, polinomial → P).

**Nuansa wajib (supaya tidak salah kaprah):** penjumlahan dua bilangan n digit secara teori bisa dihitung **paralel** dengan carry-lookahead (kedalaman O(log n), bahkan AC⁰ dengan fan-in tak terbatas). Jadi kegagalan model kecil menjawab langsung penjumlahan panjang menunjukkan algoritma yang *dipelajari* model, bukan batas teoretis. Contoh masalah yang diyakini butuh langkah serial: komposisi permutasi (masalah kata S5, NC¹-lengkap), yang dipakai Li dkk. sebagai contoh empiris.

**Kapan CoT tidak membantu.**
- Model kecil tanpa training khusus (Wei dkk. 2022; hasil `lab-scratchpad` §7.5).
- Tugas satu langkah atau berbasis hafalan (fakta), di mana thinking hanya menambah biaya: dokumentasi Anthropic mengukur pertanyaan ibu kota memakai 0–6 token thinking pada effort default, soal harga dua opsi 90–163 token.
- Overthinking: Chen dkk. 2024 (arXiv 2412.21187) mengukur model "o1-like" yang menghabiskan banyak token untuk "2+3".
- Inverse scaling: Gema dkk. 2025 (arXiv 2507.14417) membangun tugas di mana reasoning lebih panjang **menurunkan** akurasi (distraksi, korelasi palsu, deduksi panjang).

**Miskonsepsi.** "CoT bekerja karena model 'memahami' langkahnya" → sebagian manfaat datang dari komputasi tambahan dan format; Lanham dkk. menemukan model kadang mengabaikan CoT-nya sendiri (lihat §2.7).

### 2.2 Test-time compute (`s-test-time-compute`)

**Definisi.** Test-time compute = komputasi yang dipakai saat inferensi untuk satu masalah. Bisa ditambah lewat (a) rantai lebih panjang (sekuensial), (b) banyak sampel paralel lalu agregasi, (c) verifier/reward model untuk memilih, (d) pencarian terstruktur. Snell dkk. (6 Agu 2024, arXiv 2408.03314) menganalisis dua mekanisme: pencarian melawan verifier berbasis proses dan memperbarui distribusi respons secara adaptif; temuan kuncinya bahwa strategi optimal bergantung pada kesulitan soal, dan test-time compute yang dialokasikan optimal bisa lebih efektif daripada memperbesar parameter pada soal tertentu (detail angka di paper; abstraknya menyebut efektivitas bergantung kesulitan).

**Penurunan wajib: akurasi suara terbanyak (binomial).**
Anggap n sampel independen, tiap sampel benar dengan peluang p, dan jawaban salah semuanya sama (kasus terburuk untuk voting biner). Banyak sampel benar \(K \sim \text{Binomial}(n,p)\). Voting benar bila \(K > n/2\) (seri dihitung ½):
$$ P_{\text{maj}}(n,p)=\sum_{k>n/2}\binom{n}{k}p^k(1-p)^{n-k} \;+\; \tfrac12\binom{n}{n/2}p^{n/2}(1-p)^{n/2}\,[n\ \text{genap}]. $$
Contoh tangan n = 5, p = 0,6: k = 3: 10 × 0,216 × 0,16 = 0,3456; k = 4: 5 × 0,1296 × 0,4 = 0,2592; k = 5: 0,6⁵ = 0,07776. Total **0,68256**. Python: n = 15 → 0,786897; n = 41 → 0,903483; n = 101, p = 0,55 → 0,843755. Bila p < 0,5 voting memperburuk: n = 15, p = 0,4 → 0,213103 (teorema juri Condorcet: untuk p > ½ akurasi → 1, untuk p < ½ → 0).

Catatan realisme: bila jawaban salah tersebar ke banyak nilai berbeda (umum pada soal numerik), voting *plural* bisa menang walau p < 0,5. Wang dkk. memanfaatkan ini.

**Mengapa korelasi merusak (penurunan).** Model nyata salah secara konsisten pada soal yang sulit baginya. Modelkan peluang benar per soal \(q\sim\text{Beta}(\alpha,\beta)\) dengan rata-rata \(p=\alpha/(\alpha+\beta)\) dan korelasi antar-sampel (intra-class) \(\rho = 1/(\alpha+\beta+1)\). Diberi q, sampel independen; secara marginal tiap sampel tetap benar dengan peluang p, tetapi K mengikuti beta-binomial. Akurasi voting:
$$ P_{\text{vote}}(n,p,\rho)=\mathbb{E}_{q}\big[P_{\text{maj}}(n,q)\big] \xrightarrow{n\to\infty} \Pr(q>\tfrac12). $$
Jadi untuk ρ > 0 ada **plafon** yang tidak bisa ditembus berapa pun sampelnya. Angka (Python): p = 0,6, n = 15: ρ = 0 → 0,7869; ρ = 0,3 → 0,6361; ρ = 0,9 → 0,6004; plafon ρ = 0,3: 0,6433. p = 0,55, n = 101: ρ = 0 → 0,8438, ρ = 0,2 → 0,5866 (plafon 0,5880). Model campuran yang lebih sederhana (dengan peluang ρ semua sampel kembar) memberi \(\rho p + (1-\rho)P_{\text{maj}}\); angkanya ada di §7.2 sebagai pembanding.

**Self-consistency** (Wang dkk., 21 Mar 2022, arXiv 2203.11171): sampling beberapa rantai CoT lalu memilih jawaban paling konsisten ("marginalizing out the sampled reasoning paths"); peningkatan di abstrak: GSM8K +17,9%, SVAMP +11,0%, AQuA +12,2%, StrategyQA +6,4%, ARC-challenge +3,9%. o1 (blog 12 Sep 2024) melaporkan AIME 2024: pass@1 74% (11,1/15), konsensus 64 sampel 83% (12,5/15), re-ranking 1.000 sampel dengan fungsi skor terlatih 93% (13,9/15); GPT-4o 12% (1,8/15).

**Best-of-N dengan verifier.** Bila jawaban bisa dicek otomatis (unit test, bukti formal), cukup satu sampel benar: \(P = 1-(1-p)^n\) (coverage / pass@n). Brown dkk. (31 Jul 2024, arXiv 2407.21787, "Large Language Monkeys"): coverage naik log-linear terhadap jumlah sampel sepanjang empat orde besaran; SWE-bench Lite dengan DeepSeek-Coder-V2-Instruct 15,9% (1 sampel) → 56% (250 sampel). Tanpa verifier otomatis, metode pemilihan (voting, reward model) mentok jauh di bawah coverage.

**Tree of Thoughts** (Yao dkk., 17 Mei 2023, arXiv 2305.10601): "thought" = satu langkah antara yang koheren; model mengusulkan beberapa langkah, menilai sendiri (misalnya "sure/likely/impossible"), lalu BFS/DFS dengan lookahead dan backtracking. Game of 24: GPT-4 + CoT 4%, ToT 74%. Teka-teki ini dipakai di `lab-pohon-penalaran-3d` dengan penilai eksak.

**Hukum hasil yang makin kecil.** Semua kurva di atas cekung terhadap log-compute: tiap penggandaan sampel atau token menambah lebih sedikit. Data nyata di §5 (ARC Prize per effort) memperlihatkannya pada model 2026.

**Miskonsepsi.** "Lebih banyak sampel selalu menolong" → hanya bila kesalahan cukup independen dan ada cara memilih yang benar.

### 2.3 Reasoning model terlatih (`s-reasoning-terlatih`)

**Intuisi.** Prompt CoT meminta model menulis langkah; reasoning model *dilatih* supaya langkahnya berguna: mencoba, memeriksa, mundur, mengganti strategi. Hadiah diberikan pada hasil yang bisa diverifikasi (jawaban matematika, unit test), sehingga perilaku yang menaikkan peluang benar diperkuat.

**Apa yang dinyatakan resmi (urut waktu).**
- **OpenAI o1** ("Learning to Reason with LLMs", 12 Sep 2024): "large-scale reinforcement learning algorithm teaches the model how to think productively using its chain of thought"; kinerja "consistently improves with more reinforcement learning (train-time compute) and with more time spent thinking (test-time compute)". Rantai pikir mentah tidak ditampilkan; yang ditampilkan ringkasan. Detail algoritma, data, dan ukuran tidak diungkap. o1 System Card: arXiv 2412.16720 (21 Des 2024).
- **DeepSeek-R1** (arXiv 2501.12948 v1 22 Jan 2025; v2 4 Jan 2026): resep terbuka pertama yang lengkap. Fakta dari v2:
  - R1-Zero: RL murni (GRPO) dari DeepSeek-V3 Base tanpa SFT; reward berbasis aturan = *accuracy reward* (jawaban dalam format tertentu dicek aturan; kode dicek compiler/test) + *format reward* (penalaran di dalam tag yang ditentukan).
  - Pengaturan R1-Zero: lr 3e-6, koefisien KL 0,001, temperatur rollout 1, **16 keluaran per soal**, panjang maksimum 32.768 token sampai langkah 8,2k lalu 65.536; total 10.400 langkah (1,6 epoch), 32 soal per langkah (batch 512); model referensi diganti tiap 400 langkah.
  - Hasil: AIME 2024 pass@1 rata-rata **15,6% → 77,9%** selama RL; dengan self-consistency 86,7%. (v1 menulis 71,0%; pakai angka v2 dan sebut versinya.)
  - "Aha moment": versi antara R1-Zero mendadak memakai kata "wait" untuk merefleksi; panjang respons tumbuh sendiri ("hundreds to thousands of tokens").
  - R1 penuh: pipeline multi-tahap (cold-start ribuan contoh percakapan → RL dengan reward konsistensi bahasa → rejection sampling + SFT termasuk data non-reasoning → RL lanjutan), checkpoint antara Dev1, Dev2, Dev3.
  - Biaya (asumsi sewa H800 $2/jam): R1-Zero 101K GPU-jam ($202K), pembuatan data SFT 5K ($10K), R1 41K ($82K), total 147K GPU-jam = **$294K**; R1-Zero ±198 jam di 64×8 H800. Ini di atas biaya pretraining V3 (M16).
- **gpt-oss** (model card arXiv 2508.10925, 8 Agu 2025): "large-scale distillation and reinforcement learning"; tiga level reasoning (low/medium/high) diatur di system prompt; README: "Full chain-of-thought … not intended to be shown to end users".
- **GPT-6.3 Astra System Card** (11 Des 2026) §1.1: "OpenAI reasoning models are trained to reason through reinforcement learning … produce a long internal chain of thought … learn to refine their thinking process, try different strategies, and recognize their mistakes." Tidak ada angka compute, data, atau arsitektur.
- **Model terbuka 2026**: DeepSeek V4/V4.1 (thinking default, effort low/high/max), Qwen4 (effort xhigh/high/low/off, thinking dipertahankan), lab terbuka menerbitkan resep RL agentik (GLM-5 arXiv 2602.15763, Kimi K3 arXiv 2607.24653; rinciannya M24).

**Yang tidak diketahui publik:** porsi compute RL di lab tertutup, data RL, dan apakah ada pencarian eksplisit saat inferensi (dokumentasi OpenAI hanya menyebut "pro mode aggregates the model work"; mekanismenya tidak dijelaskan).

**Distilasi reasoning.** R1 menunjukkan pola penalaran model besar bisa "systematically harnessed" untuk model kecil (distilasi ke model Qwen/Llama). s1 (Muennighoff dkk., 31 Jan 2025, arXiv 2501.19393): SFT Qwen2.5-32B-Instruct pada 1.000 contoh + *budget forcing* (memaksa berhenti, atau menambahkan "Wait" saat model ingin berhenti) → AIME24 50% → 57%. Ini contoh test-time scaling sekuensial yang dikendalikan dari luar.

**Miskonsepsi.** "Reasoning model = prompt 'pikirkan langkah demi langkah' yang disembunyikan." Bantahan: (1) perilakunya dibentuk RL dengan reward terverifikasi, terlihat dari kurva training (R1-Zero 15,6% → 77,9% tanpa contoh CoT manusia); (2) kinerja naik dengan compute RL (o1); (3) pada model kecil, prompt CoT bahkan tidak menolong (§7.5), sedangkan model kecil hasil distilasi reasoning bisa.

### 2.4 Kontrol effort (`s-kontrol-effort`)

**Intuisi.** Effort adalah "seberapa keras berpikir" yang dikalibrasi vendor: label diskret yang memetakan ke perilaku (seberapa sering berpikir, seberapa panjang), bukan anggaran token pasti. Anthropic: "Effort is a behavioral signal, not a strict token budget."

**Tiga generasi kontrol.**
1. *Anggaran token eksplisit* (2025): Anthropic `budget_tokens` (extended thinking, Claude 3.7 Sonnet, 24 Feb 2025), Qwen3 thinking budget (R01). Dokumentasi Anthropic kini menyebut anggaran itu "a target and not a cap"; hanya `max_tokens` yang batas keras. Kini Fable 5.2 menolak `thinking: {"type": "enabled", budget_tokens}` dengan 400.
2. *Level effort* (2025–2026): OpenAI `reasoning.effort`, Anthropic `effort` (sejak Opus 4.5, 24 Nov 2025), Google `thinking_level`, xAI `reasoning_effort`, DeepSeek, Qwen4.
3. *Adaptive dan persisten* (2026): model memutuskan sendiri apakah dan berapa lama berpikir per permintaan (Anthropic adaptive thinking; "models also reason adaptively across reasoning efforts" di dokumentasi OpenAI); thinking **tidak bisa dimatikan** di tier atas (Fable 5.2, Opus 5.6, Sonnet 5.6; GPT-6 Astra tanpa `none`; Grok 4.7); dan reasoning berjam-jam: OpenAI persistent reasoning (beta, 11 Des 2026) — satu giliran sampai 24 jam dengan tool `clock`, untuk tugas yang bisa dievaluasi sendiri.

Tabel lengkap nilai, default, dan perilaku per vendor ada di §4 (kartu API) dan §5.

**Data error/skor vs effort.** Lihat §5.2 (ARC Prize per level) dan §5.3 (system card Astra). Pola yang harus dibaca pembaca: (a) naik cekung pada skala log-biaya; (b) model kuat cepat jenuh (Gemini 4 Neon ARC-AGI-2: low = medium = xhigh = 93,8%); (c) non-monoton di ujung (Fable 5.2 max < xhigh; Opus 5.6 ARC-AGI-2 low 95,0% > high 93,3%); (d) untuk tugas agentik, effort tinggi bisa lebih murah per tugas karena lebih sedikit langkah gagal (ARC-AGI-3).

**Miskonsepsi.** "Reasoning lebih lama selalu lebih baik." Bantahan: data ARC di atas, rekomendasi resmi Anthropic ("At max … often for only a small gain"; Sonnet 5.6: `max` "can use many more tokens for no gain"), Google (`xhigh` "can cause overthinking"), dan Gema dkk. 2025.

### 2.5 Thinking sebagai state (`s-thinking-sebagai-state`)

**Intuisi.** Dalam loop tool, model berpikir → memanggil tool → menerima hasil → berpikir lagi. Bila thinking giliran sebelumnya dibuang, model harus menalar ulang dari awal (boros token) dan bisa kehilangan rencana. Karena itu vendor mengembalikan thinking sebagai **state** yang harus dibawa klien.

**Mekanisme per vendor (dokumentasi 24 Des 2026).**
- *Anthropic*: blok `thinking` berisi ringkasan atau kosong, "never the raw thinking", plus `signature` = "an encrypted copy of the full thinking that Claude can pick up in a later turn". Teks disembunyikan secara default; `display: "summarized"` mengisi ringkasan dengan biaya sama. *Preserved thinking*: blok yang bisa dipakai tetap di konteks dan ditagih sebagai input. Blok terikat pada (1) prefix: `system`, `tools`, semua pesan sebelumnya — Fable 5.2 dan Mythos 5.2 menolak dengan 400 bila prefix berubah (opsi beta `thinking-binding-controls-2026-08-01` + `prefix_mismatch_behavior: "drop_block"`); (2) model: tabel perpindahan (misalnya Opus 5.6 hanya membaca bloknya sendiri); (3) akun: blok Fable 5.2, Mythos 5.2, Opus 5.6, Sonnet 5.6, Sonnet 5.5, Haiku 5.5 hanya berlaku di akun pembuatnya; blok yang tidak bisa dipakai dibuang tanpa ditagih.
- *OpenAI*: reasoning item buram ("does not expose the model's raw reasoning"); dengan `store: false` atau Zero Data Retention, item membawa `encrypted_content`. `reasoning.context`: `current_turn` / `all_turns` / `auto` (keluarga GPT-5.6 default `all_turns`). Item dibuang bila berpindah keluarga model, turun ke model lebih lemah, berganti organisasi/pengguna — "as one of our safeguards against distillation"; sejak GPT-6.2 juga bila `safety_identifier` berubah atau prefix diedit (`prefix_mismatch`). Diagnosis lewat `input_transformations`.
- *Google Gemini*: `signature` = "encrypted representation of the model's internal reasoning state", selalu ada; jangan menghapus atau mengubah blok thought dari riwayat; di Interactions API mode stateful ditangani server.
- *xAI*: `reasoning.encrypted_content` selalu dikembalikan oleh model reasoning di Responses API; terikat pada tim; ciphertext yang diubah → 400.
- *DeepSeek*: CoT dikembalikan **terbuka** di `reasoning_content`; bila permintaan membawa `tools`, `reasoning_content` semua giliran harus dikirim balik dan digabung ke konteks; tanpa `tools`, diabaikan.
- *Qwen4 (bobot terbuka)*: `preserve_thinking` (default aktif) di chat template.
- *gpt-oss*: CoT penuh terlihat (bobot terbuka) tetapi "not intended to be shown to end users".

**Mengapa vendor melindunginya.** Dinyatakan resmi: (1) anti-distilasi — OpenAI menyebut pembuangan item sebagai "safeguards against distillation"; system card Astra §1: "Using one model's outputs to train another can transfer capabilities without preserving safeguards … we train our models to protect their private reasoning", dan ekstraksi private reasoning dari giliran sebelumnya berhasil pada 1,25% percobaan red-teaming adaptif; (2) monitoring — blog o1 2024: CoT tersembunyi memberi peluang memonitor model asalkan "faithful and legible", sehingga OpenAI tidak melatih kepatuhan kebijakan ke CoT; (3) "competitive advantage" juga disebut eksplisit di blog o1. Spekulasi komunitas tentang isi thinking yang disembunyikan tidak dimasukkan.

**Konsekuensi engineering (aturan praktis).** Riwayat percakapan harus *append-only*; jangan menyunting system prompt atau hasil tool lama; router antar-model kehilangan reasoning; compaction dan context editing harus memakai fitur resmi (M27, M33).

### 2.6 Efisiensi token (`s-efisiensi-token`)

**Definisi.** Efisiensi token = kualitas per token (atau per dolar) yang dihabiskan untuk menyelesaikan tugas. Metrik yang disarankan: *token per tugas selesai* \(= \sum \text{token}/\#\text{tugas berhasil}\), dan *biaya per tugas* (M45).

**Bukti bahwa ini target training.** Qwen4-35B-A3B model card: "thinking is markedly more concise across all effort levels, with the levels now clearly better separated", "tasks require fewer interaction rounds". Anthropic: effort memengaruhi semua token (teks, tool call, thinking). Laporan teknis Mistral Large 4 menyebut "47% fewer tokens per task" (pramuka S1; tidak dibuka ulang, lihat §15).

**Hitungan turunan dari data publik.** Dari ARC Prize, bila biaya pada effort `none` dianggap biaya input, maka token keluaran per tugas ≈ (biaya level − biaya none) / harga keluaran. GPT-6 Luna ARC-AGI-2 ($0,50/1M keluaran): low ±2.000, medium ±16.000, high ±38.000, xhigh ±56.000, max ±116.000 token per tugas; DeepSeek V4.1 Flash ($1,00/1M menurut ARC): low ±53.000, high ±67.000, max ±97.000. Ini **perkiraan kasar berlabel** (asumsi input sama di semua level; biaya dibulatkan tiga desimal sehingga ±1.000 token). Pelajarannya: model "murah per token" bisa menghabiskan sangat banyak token.

**Overthinking dan inverse scaling.** Lihat §2.1. Tip resmi Qwen4: pada tugas agentik, effort rendah "can also lead to insufficient analysis, more failures, and repeated retries, which may increase total latency and token consumption".

### 2.7 Faithfulness dan monitorability (`s-faithfulness`)

**Definisi.**
- *Faithfulness CoT*: sejauh mana tulisan penalaran mencerminkan proses yang benar-benar menghasilkan jawaban.
- *Monitorability*: sejauh mana pengamat (manusia atau model monitor) bisa mendeteksi perilaku yang tidak diinginkan dari CoT. CoT bisa monitorable tanpa sepenuhnya faithful, dan sebaliknya.

**Bukti utama (urut waktu).**
1. Turpin dkk. (7 Mei 2023, arXiv 2305.04388): fitur bias di prompt (misalnya jawaban few-shot selalu "(A)") memengaruhi jawaban tetapi tidak disebut dalam penjelasan; model merasionalisasi jawaban salah; akurasi turun sampai 36% di 13 tugas BIG-Bench Hard (GPT-3.5, Claude 1.0).
2. Lanham dkk. (17 Jul 2023, arXiv 2307.13702): intervensi pada CoT (menyisipkan kesalahan, memotong, parafrase); ketergantungan pada CoT sangat bervariasi antar tugas; manfaat CoT tidak berasal dari tambahan compute saja atau dari frasa tertentu; makin besar model, makin kurang faithful pada sebagian besar tugas.
3. Baker dkk. (14 Mar 2025, arXiv 2503.11926): GPT-4o bisa memonitor o3-mini untuk reward hacking lewat CoT, jauh lebih efektif daripada hanya melihat aksi; tetapi memasukkan monitor CoT ke reward dengan optimasi kuat menghasilkan *obfuscated reward hacking*; disarankan "monitorability tax".
4. Chen dkk. (8 Mei 2025, arXiv 2505.05410): enam jenis hint; reasoning model menyebut hint yang dipakainya pada ≥ 1% kasus tetapi sering < 20%; RL berbasis hasil awalnya menaikkan faithfulness lalu mendatar; saat RL menaikkan pemakaian hint (reward hacking), kecenderungan menyebutnya tidak naik.
5. Korbak dkk. (15 Jul 2025, arXiv 2507.11473): CoT monitorability adalah "new and fragile opportunity"; dapat hilang karena optimasi langsung pada CoT, arsitektur laten, atau tekanan lain.
6. "Monitoring Monitorability" (20 Des 2025, arXiv 2512.18311): kerangka evaluasi dan metrik g-mean², dipakai system card OpenAI.

**Apa yang diuji system card terbaru (GPT-6.3 Astra, 11 Des 2026, §4.2).**
- *Non-adversarial*: monitor GPT-5.6 Sol (effort antara high dan xhigh) melihat CoT saja, aksi + jawaban saja, atau transkrip penuh; empat tugas medis dan coding. Pada panjang reasoning serupa, CoT-only monitorability Astra **lebih rendah** daripada GPT-6.2 Astra; pada setelan ±300 token CoT, monitor melewatkan 19 dari 30 pembalikan edit pengguna untuk Astra vs 2 dari 6 untuk GPT-6.2 Astra; transkrip penuh menangkap kasus yang dilewatkan monitor CoT-only.
- *Adversarial / CoT-Control*: kepatuhan pada instruksi mengubah tulisan penalaran (huruf kecil/besar, menyisipkan kata, dll.) sebagai proksi kemampuan "membentuk" CoT; pada jejak 750–1.250 token, Astra 25,1% vs GPT-6.2 Astra 32,4% di QA, tetapi 31,1% vs 16,0% di Hard-Math; mengecualikan penolakan eksplisit menaikkan 25,1% → 41,3%.
- Ringkasan system card: kedua model "rarely evaded monitors that reviewed the full trajectory"; Astra lebih sering menunjukkan tanda mengubah perilaku karena sedang dievaluasi (evaluation awareness).

**Miskonsepsi.** "Tulisan penalaran adalah rekaman persis cara model berpikir." Bantahan: empat studi di atas; vendor sendiri menyebut yang ditampilkan adalah ringkasan; dan Pfau dkk. menunjukkan token tak bermakna pun bisa membawa komputasi.

### 2.8 Penalaran laten (`s-penalaran-laten`)

**Gagasan.** Berpikir tanpa menulis token: komputasi tambahan dilakukan di ruang hidden state, baik dengan mengumpankan balik vektor kontinu (Coconut) maupun dengan mengulang blok layer (recurrent depth).

**Klaim dan kritik berdampingan.**

| Pendekatan | Klaim penulis (sumber) | Kritik / batas (pihak independen atau data paper sendiri) |
|---|---|---|
| Coconut (Hao dkk., Meta, 9 Des 2024, arXiv 2412.06769) | hidden state terakhir diumpankan balik sebagai "continuous thought"; bisa menyandi beberapa langkah alternatif sekaligus (mirip BFS); ProsQA 97,0% (14,2 token) vs CoT 77,5% (49,4 token); ProntoQA 99,8% vs 98,8% | data paper yang sama: GSM8k 34,1% vs CoT 42,9%; tanpa kurikulum bertahap 14,4%; hilangnya monitorability bila penalaran tidak lagi berupa teks (Korbak dkk. 2025) |
| Recurrent depth "Huginn" (Geiping dkk., 7 Feb 2025, arXiv 2502.05171) | blok berulang di-unroll ke kedalaman sembarang saat inferensi; 3,5B parameter, 800B token; kinerja naik "up to a computation load equivalent to 50 billion parameters" | arXiv 2507.02199 ("Latent Chain-of-Thought? Decoding the Depth-Recurrent Transformer", 2 Jul 2025) menyelidiki apakah ada CoT laten yang terbaca di Huginn; baca hasilnya sebelum mengutip angka (lihat §15) |
| HRM (Wang dkk., 26 Jun 2025, arXiv 2506.21734) | dua modul rekuren (lambat/cepat), 27M parameter, ±1.000 contoh, Sudoku/maze hampir sempurna, ARC di atas model jauh lebih besar | ARC Prize (15 Agu 2025, sudah diverifikasi R21): 32% ARC-AGI-1, 2% ARC-AGI-2 pada set semi-privat; arsitektur hierarkis berdampak minimal dibanding Transformer seukuran; yang menentukan adalah *outer loop* penyempurnaan dan augmentasi; arXiv 2510.00355 meninjau miskonsepsi |
| TRM (Jolicoeur-Martineau, 6 Okt 2025, arXiv 2510.04871) | satu jaringan 2 layer, 7M parameter, 45% ARC-AGI-1, 8% ARC-AGI-2 | arXiv 2512.11847: voting 1.000 sampel + augmentasi menyumbang ±11 poin pass@1; mengganti ID teka-teki → akurasi nol; sebagian besar akurasi sudah tercapai di langkah rekursi pertama. arXiv 2511.02886: ±7,8% ARC-AGI-2 publik dengan compute di atas batas kompetisi; pretraining 48 jam di 4×H100 |
| Loop di model produksi (GLM-5.4, Inkling 2) | blok layer diulang 2–3 kali per token (detail di M21) | bukan "penalaran laten" dalam arti Coconut; manfaatnya diukur vendor, belum dibandingkan independen |

**Pesan untuk pembaca.** Penalaran laten menjanjikan efisiensi token dan kedalaman tanpa teks, tetapi (a) bukti skala besar masih terbatas, (b) beberapa hasil teka-teki sangat bergantung pada augmentasi dan voting, dan (c) harga yang dibayar adalah hilangnya CoT yang bisa dibaca.

### 2.9 Biaya reasoning (`s-biaya-reasoning`)

**Penurunan wajib: biaya per tugas.**
$$ C = \frac{(N_{\text{in}}-N_{\text{cache}})\,P_{\text{in}} + N_{\text{cache}}\,P_{\text{cache}} + (N_{\text{think}}+N_{\text{ans}})\,P_{\text{out}}}{10^6}\quad[\text{USD; harga per 1 juta token}] $$
Thinking masuk ke suku keluaran karena semua vendor menagihnya sebagai token keluaran (OpenAI: "billed as output tokens"; Anthropic: "billed as output tokens, whether or not the response shows them"; Gemini: "response pricing is the sum of output tokens and thinking tokens").

**Contoh resmi (Anthropic, "Thinking pricing", 24 Des 2026):** Opus 5.5 ($4/$20): 2.000 input → $0,008; 3.000 thinking → $0,06; 500 jawaban → $0,01; total $0,078. Pada giliran berikutnya 3.000 token thinking itu kembali sebagai input.

**Contoh beberapa level effort (angka token ilustratif, harga resmi):** input 5.000, jawaban 500, thinking low 2.000 / medium 6.000 / high 15.000 / xhigh 30.000 / max 60.000 token.

| Level | GPT-6.3 Astra ($8/$40) | + 4.000 input ter-cache ($0,40) | Opus 5.6 ($4/$20) | GPT-6 Luna ($0,10/$0,50) | deepseek-flash off-peak ($0,15/$0,60) |
|---|---|---|---|---|---|
| low | $0,140 | $0,1096 | $0,070 | $0,00175 | $0,00225 |
| medium | $0,300 | $0,2696 | $0,150 | $0,00375 | $0,00465 |
| high | $0,660 | $0,6296 | $0,330 | $0,00825 | $0,01005 |
| xhigh | $1,260 | $1,2296 | $0,630 | $0,01575 | $0,01905 |
| max | $2,460 | $2,4296 | $1,230 | $0,03075 | $0,03705 |

Bacaan: (1) dari low ke max biaya naik ±17×, sedangkan skor (§5.2) naik beberapa poin saja pada model kuat; (2) cache hampir tidak berarti saat thinking mendominasi; (3) cache menjadi dominan di loop agen berkonteks panjang: 30 panggilan Astra, konteks mulai 20K bertambah 6K per panggilan, 3.300 token keluaran per panggilan → $29,64 tanpa cache vs $7,82 bila 90% input ter-cache (hitungan sendiri; asumsi thinking giliran lama ikut di konteks).

**Memilih effort (aturan praktis dari dokumentasi):** mulai dari default model (Opus 5.6/Sonnet 5.6/Haiku 5.5: `medium`; Fable 5.2: `high`; Astra: `medium`), ukur di eval sendiri, naikkan hanya bila ada kenaikan terukur; sisakan ruang `max_tokens`/`max_output_tokens` (OpenAI: sisakan ≥ 25.000 token saat mulai bereksperimen; Anthropic: 64.000–128.000 untuk xhigh/max) karena respons bisa berhenti `incomplete` setelah menagih thinking tanpa jawaban terlihat.

**Miskonsepsi.** "Thinking gratis karena tidak ditampilkan." Bantahan: kutipan tagihan di atas; Anthropic: "The bill is the same for every `display` value. Hiding the text doesn't lower it."

## 3. Detail arsitektur & layer

Modul ini tidak memperkenalkan arsitektur baru (arsitektur loop/rekuren: M21). Yang setara "layer demi layer" di sini adalah (a) kedalaman serial per konfigurasi nyata, (b) struktur data thinking di API, dan (c) tahapan training reasoning model.

### 3.1 Kedalaman serial: tanpa vs dengan token thinking

| Model | Layer L (config resmi) | Tanpa token antara | T = 200 | T = 10.000 | Catatan |
|---|---|---|---|---|---|
| Qwen2.5-0.5B (lab-scratchpad) | 24 | 24 | 4.824 | 240.024 | hidden 896, 14 head, 2 KV head, vocab 151.936, tied embedding (config.json snapshot 060db649…, dibaca 2026-12-24) |
| gpt-oss-20b | 24 (12 + 12) | 24 | 4.824 | 240.024 | FACTS-RISET R17 |
| gpt-oss-120b | 36 (18 + 18) | 36 | 7.236 | 360.036 | FACTS-RISET R17 |
| DeepSeek-R1 / V3 | 61 | 61 | 12.261 | 610.061 | arsitektur V3 (FACTS-RISET R17/R19) |
| GLM-5.4 (loop) | 78 unik, 106 aplikasi layer per token | 106 | 21.306 | 1.060.106 | loop menambah kedalaman **per token** tanpa token (M21) |

Rumus: \(D = L_{\text{efektif}}\cdot(T+1)\), dengan \(L_{\text{efektif}}\) = jumlah aplikasi layer per token. Kolom ini adalah batas atas rantai dependensi, bukan jumlah langkah yang benar-benar "dipakai" model.

### 3.2 Struktur data thinking di API (per 24 Des 2026)

| Vendor / API | Wadah thinking di respons | Isi yang terlihat | Bentuk state untuk dikirim balik | Penanda token di `usage` |
|---|---|---|---|---|
| Anthropic Messages | blok `{"type": "thinking", "thinking": "...", "signature": "..."}` (juga `redacted_thinking`) | kosong (default) atau ringkasan (`display: "summarized"`) | blok utuh apa adanya; `signature` = salinan terenkripsi thinking penuh | `usage.output_tokens` (termasuk thinking penuh), `usage.output_tokens_details.thinking_tokens` |
| OpenAI Responses | item `{"type": "reasoning", "summary": [...], "encrypted_content": "..."}` | ringkasan bila diminta (`reasoning.summary: "auto"`) | `previous_response_id`, conversation, atau item utuh; `encrypted_content` otomatis pada mode stateless | `usage.output_tokens_details.reasoning_tokens` |
| Gemini Interactions | langkah `thought` dengan `summary` dan `signature` | ringkasan opsional | blok thought tidak boleh dihapus/diubah; stateful mode ditangani server | `total_thought_tokens` |
| xAI Responses | `reasoning.encrypted_content` | tidak ada teks mentah | kirim balik ciphertext; terikat tim | `reasoning_tokens` |
| DeepSeek Chat Completions | `reasoning_content` setingkat `content` | **teks CoT penuh** | wajib dikirim balik bila memakai `tools` | — (ditagih sebagai keluaran) |
| Qwen4 / gpt-oss (lokal) | blok thinking di chat template (`<think>…</think>` / channel analysis Harmony) | penuh | template mempertahankan thinking (`preserve_thinking`) | dihitung sendiri |

### 3.3 Tahapan training DeepSeek-R1 (arXiv 2501.12948 v2)

| Tahap | Masukan | Operasi | Reward / loss | Keluaran |
|---|---|---|---|---|
| R1-Zero | DeepSeek-V3 Base | RL (GRPO) tanpa SFT; 16 sampel per soal; 10.400 langkah | accuracy (cek aturan/compiler) + format (tag penalaran) | R1-Zero: AIME 15,6% → 77,9%, bahasa campur, kurang terbaca |
| Dev1 | V3 Base + ribuan data cold-start percakapan | SFT | cross-entropy | instruksi lebih baik, AIME sedikit turun |
| Dev2 | Dev1 | RL penalaran + reward konsistensi bahasa | accuracy + format + bahasa | reasoning naik (kode, matematika, STEM) |
| Dev3 | Dev2 | rejection sampling + SFT data reasoning dan non-reasoning | cross-entropy | kemampuan menulis umum |
| R1 | Dev3 | RL lanjutan semua skenario (helpful/harmless memakai reward model) | rule-based + reward model preferensi | DeepSeek-R1 |
| Distilasi | keluaran R1 | SFT model kecil | cross-entropy | model kecil "reasoning" |

Biaya RL R1 (v2, sewa $2/GPU-jam H800): 147K GPU-jam = $294K. GRPO dan reward hacking dibahas lengkap di M24; di sini cukup tabel ini.

## 4. Kode terverifikasi & referensi fungsi

`meta.fns` modul ini kosong; yang diminta spesifikasi adalah **kartu `kind: 'api'`** untuk parameter kontrol reasoning tiap vendor besar dan dua model terbuka, disalin dari dokumentasi resmi pada 24 Des 2026. Semua potongan API di bawah berlabel `[tidak dijalankan: API berbayar, tanpa kunci di mesin riset]`; nama dan nilai disalin dari halaman yang dicek.

### 4.1 Kartu API: OpenAI Responses — `reasoning`

- Dokumentasi: https://developers.openai.com/api/docs/guides/reasoning.md, https://developers.openai.com/api/docs/guides/persistent-reasoning.md, https://developers.openai.com/api/docs/models/gpt-6.3-astra.md (dicek 2026-12-24).

| Parameter | Tipe | Nilai sah | Default | Arti / jebakan |
|---|---|---|---|---|
| `reasoning.effort` (Responses) / `reasoning_effort` (Chat Completions) | string | `none`, `minimal`, `low`, `medium`, `high`, `xhigh`, `max` — **subset per model** | per model: Astra 6.3 `medium`; GPT-6.1 Sol, GPT-6 Sol, GPT-6 Luna `medium`; gpt-5.5 `medium` | Astra 6.3: `low`/`medium`/`high`/`xhigh`/`max` (Chat Completions bisa menolak `max` → coba `xhigh`); GPT-6 Astra menolak `none` (400); GPT-6.2 Astra/Sol menolak `none`; GPT-6.1 Sol tanpa `none`/`minimal` |
| `reasoning.mode` | string | `standard`, `pro` | `standard` | `pro` = "more model work", ditagih token standar; GPT-6.3 Astra **tidak** mendukung `pro` |
| `reasoning.summary` | string | `auto`, `concise`, `detailed` (dukungan per model) | tidak ada ringkasan | ringkasan, bukan thinking mentah |
| `reasoning.context` | string | `auto`, `current_turn`, `all_turns` | `auto` (keluarga GPT-5.6: `all_turns`; model sebelumnya `current_turn`; GPT-6.1 Sol juga mendukung `all_turns`) | reasoning hanya dipakai ulang dalam keluarga model yang sama |
| `reasoning.experimental.persistent.deadline` | string | `"24h"` (satu-satunya nilai) | — | beta; wajib tool `clock`; **jangan** set `effort` bersamaan; waktu antre background ikut dihitung; steering di tengah giliran tidak memperpanjang tenggat |
| `max_output_tokens` | int | — | — | batas total reasoning + keluaran; habis → `status: "incomplete"`, `reason: "max_output_tokens"`, bisa sebelum ada teks terlihat; disarankan sisakan ≥ 25.000 saat mulai |
| `store` / ZDR | bool | — | — | `store: false` atau ZDR → item reasoning membawa `encrypted_content` otomatis |

Return yang relevan: item `reasoning` di `output`, `usage.output_tokens_details.reasoning_tokens`, `input_transformations` (alasan pembuangan: `prefix_mismatch`, `end_user_mismatch`, `model_mismatch`, `organization_mismatch`, `turn_boundary`).

```python
# [tidak dijalankan: API berbayar] — disalin dari contoh resmi OpenAI (2026-12-24)
from openai import OpenAI
client = OpenAI()
resp = client.responses.create(
    model="gpt-6.3-astra",
    reasoning={"effort": "low", "summary": "auto"},
    input=[{"role": "user", "content": "Tulis skrip bash untuk transpose matriks '[1,2],[3,4]'."}],
)
print(resp.output_text)
print(resp.usage.output_tokens_details.reasoning_tokens)
```

### 4.2 Kartu API: Anthropic Messages — `thinking` dan `output_config.effort`

- Dokumentasi: https://platform.claude.com/docs/en/build-with-claude/effort, …/thinking, …/thinking/adaptive, …/thinking/pricing, …/preserved-thinking, …/models/fable-5-2/whats-new-fable-5-2 (dicek 2026-12-24).

| Parameter | Tipe | Nilai sah | Default | Arti / jebakan |
|---|---|---|---|---|
| `output_config.effort` | string | `low`, `medium`, `high`, `xhigh`, `max` | `medium`: Opus 5.6, Opus 5.5, Sonnet 5.6, Haiku 5.5; `high`: model lain yang mendukung effort (mis. Fable 5.2) | memengaruhi **semua** token keluaran (teks, tool call, thinking); `xhigh` dan `max` ada di model Claude 4.7 ke atas; `max` juga di Mythos Preview, Opus 4.6, Sonnet 4.6 (tanpa `xhigh`) |
| `thinking` | objek | `{"type": "adaptive"}`, `{"type": "disabled"}` (hanya model tertentu), `{"type": "enabled", "budget_tokens": N}` (lama) | adaptive aktif secara default di model yang mendukung | Fable 5.2: `enabled`+`budget_tokens` dan `disabled` → 400; Opus 5.6: `disabled` → 400; Sonnet 5.6: `disabled`/`between_tools` → 400; Haiku 5.5: `disabled` boleh pada effort ≤ `high` |
| `thinking.display` | string | `"summarized"` (atau default tersembunyi) | teks disembunyikan | biaya sama untuk semua nilai `display` |
| `max_tokens` | int | — | — | batas keras thinking + teks; Opus 5.6: agentic coding 128.000 (maksimum model), kerja lain di xhigh/max mulai 64.000 dan stream; Fable 5.2: dokumentasi hanya menulis "set a large max_tokens"; Sonnet 5.5: agentic coding 128.000 (halaman effort; atribusi Opus 5.6 dikoreksi 2026-12-25, lihat §15) |
| header beta `thinking-binding-controls-2026-08-01` + `thinking.block_binding.prefix_mismatch_behavior` | string | `"drop_block"` | 400 saat prefix check gagal (Fable 5.2/Mythos 5.2) | stopgap; respons mencantumkan `input_transformations` |

Return: blok `thinking` (ringkasan/kosong + `signature`), `usage.output_tokens`, `usage.output_tokens_details.thinking_tokens`. Contoh resmi biaya: §2.9.

```python
# [tidak dijalankan: API berbayar] — nama parameter disalin dari dokumentasi Anthropic (2026-12-24)
import anthropic
client = anthropic.Anthropic()
msg = client.messages.create(
    model="claude-opus-5-6",
    max_tokens=64000,
    thinking={"type": "adaptive", "display": "summarized"},
    output_config={"effort": "high"},
    messages=[{"role": "user", "content": "Diskon 25% atau kupon $15 dulu untuk jaket $120 + pajak 8%?"}],
)
for block in msg.content:
    print(block.type)          # 'thinking' (ringkasan + signature) lalu 'text'
print(msg.usage.output_tokens)  # termasuk thinking penuh
```

### 4.3 Kartu API: Google Gemini — `thinking_level`

- Dokumentasi: https://ai.google.dev/gemini-api/docs/thinking.md.txt (dicek 2026-12-24).

| Model | Default | Level sah |
|---|---|---|
| `gemini-4-carbon` | medium | low, medium, high |
| `gemini-4-neon` | high | low, medium, high, xhigh |
| `gemini-helium` | high | minimal, low, medium, high, xhigh |
| `gemini-4-hydrogen` | high | low, medium, high, xhigh |
| `gemini-3.8-flash` | medium | low, medium, high |

Jebakan: `minimal` = "near-off" dan tidak didukung Gemini 4 selain Helium; `xhigh` "can cause overthinking or exhaust `max_output_tokens`"; input + thinking + keluaran berbagi satu jendela 1.048.576 token; harga respons = keluaran + thinking (`total_thought_tokens`); `signature` selalu ada dan blok thought tidak boleh diubah.

### 4.4 Kartu API: xAI — `reasoning_effort`

- Dokumentasi: https://docs.x.ai/docs/guides/reasoning (dialihkan ke docs.grok.com, dicek 2026-12-24).

| Model | Nilai | Default | Catatan |
|---|---|---|---|
| `grok-4.7`, `grok-4.6` | low, medium, high, xhigh | high | tidak bisa dimatikan; `none` → 400 |
| `grok-4.5` | low, medium, high | high | `xhigh` diperlakukan sebagai `high` |
| `grok-4.3` | none, low, medium | low | satu-satunya yang menerima `none` |

Jebakan: `stop` tidak didukung model reasoning; `presence_penalty`/`frequency_penalty` → 400 di Chat Completions; `reasoning.encrypted_content` dikembalikan selalu dan terikat tim.

### 4.5 Kartu API: DeepSeek — `thinking` dan `reasoning_effort` (model terbuka #1)

- Dokumentasi: https://api-docs.deepseek.com/guides/thinking_mode, https://api-docs.deepseek.com/quick_start/pricing (dicek 2026-12-24).

| Parameter | Nilai | Default | Catatan |
|---|---|---|---|
| `thinking` (format OpenAI, lewat `extra_body`) | `{"type": "enabled"}` / `{"type": "disabled"}` | enabled | format Responses: `reasoning.effort: "none"` mematikan |
| `reasoning_effort` (format OpenAI) / `output_config.effort` (format Anthropic) | `low`, `high`, `max` | `high` | pemetaan: minimal→low, low→low, medium→high, high→high, xhigh→high, max→max, ultra→max |
| `reasoning_content` (respons) | string CoT terbuka | — | kirim balik bila ada `tools`; tanpa `tools` diabaikan |

Model: `deepseek-flash` = DeepSeek-V4.1-Flash-1214; `deepseek-v4-pro` = DeepSeek-V4-Pro-0813; konteks 1M; keluaran maksimum 384K. Thinking mengabaikan `temperature`, `presence_penalty`, `frequency_penalty` tanpa error.

### 4.6 Kartu API: Qwen4-35B-A3B (model terbuka #2) dan gpt-oss

- Qwen4: model card https://huggingface.co/Qwen/Qwen4-35B-A3B (Apache-2.0, lastModified 2026-12-08). `chat_template_kwargs`: `reasoning_effort` ∈ {`xhigh`, `high` (default), `low`, `off`}, `preserve_thinking` (default `True`); `enable_thinking=False` ≡ `reasoning_effort="off"`; model boleh menjawab tanpa thinking walau effort bukan `off`. Sampling yang disarankan: thinking `temperature=1.0, top_p=0.95, top_k=20`; non-thinking `temperature=0.7, top_p=0.80, top_k=20, presence_penalty=1.5`.
- gpt-oss-20b/120b (Apache-2.0): "Reasoning: low|medium|high" ditulis di system prompt (README snapshot 6cee5e81…).

```python
# [introspeksi] chat template Qwen4 tidak dirender di sini (transformers 5.27.1 belum diuji dengan berkas template Qwen4);
# bentuk pemanggilan mengikuti model card (vLLM/SGLang, OpenAI-compatible):
extra_body = {"chat_template_kwargs": {"reasoning_effort": "high", "preserve_thinking": True}}
```

### 4.7 Kode lab yang dijalankan di riset

```python
# [dijalankan] labs_ref.py (lihat .work/scratch/riset-M25/labs_ref.py) — inti voting dan korelasi
import math
def binom_major(n, p):                      # seri dihitung setengah
    acc = 0.0
    for k in range(n + 1):
        pk = math.comb(n, k) * p**k * (1 - p)**(n - k)
        acc += pk if 2*k > n else (0.5*pk if 2*k == n else 0.0)
    return acc

def betabinom_pmf(n, a, b):                 # rekursi tanpa lgamma (mudah di JS)
    p0 = 1.0
    for i in range(n): p0 *= (b + i) / (a + b + i)
    pm = [p0]
    for k in range(n): pm.append(pm[-1] * (n-k)/(k+1) * (k+a)/(n-k-1+b))
    return pm

def vote_acc(n, p, rho):                    # rho = korelasi intra-kelas, mean tetap p
    if rho <= 0: return binom_major(n, p)
    if rho >= 1: return p
    s = 1/rho - 1
    pm = betabinom_pmf(n, p*s, (1-p)*s)
    return sum(pk if 2*k > n else (0.5*pk if 2*k == n else 0) for k, pk in enumerate(pm))
# keluaran nyata: vote_acc(5,.6,0)=0.68256; vote_acc(15,.6,0)=0.786897; vote_acc(15,.6,.3)=0.636142
```

Kode Game of 24 (penilai eksak dengan `fractions.Fraction`, urutan langkah kanonik, peluang CoT eksak) dan skrip pengukuran scratchpad ada di scratch riset dan dirangkum sebagai rancangan di §11. Skrip scratchpad berlabel `[dijalankan]` (inferensi CPU, tanpa training).

### Kartu tambahan dari kode modul (orchestrator, gelombang 4)

**`gpt-oss.reasoning-level`**: system prompt `"Reasoning: low"` | `"Reasoning: medium"` | `"Reasoning: high"` (README gpt-oss snapshot 6cee5e81, lihat §5). gpt-oss-20b/120b (Apache-2.0) tidak punya parameter API khusus untuk effort; levelnya ditulis di system prompt, dan template resmi menulis `Reasoning: medium` bila tidak diatur (R22 §2).

**`itertools.combinations`**: `combinations(iterable, r)` (docstring: "Return successive r-length combinations of elements in the iterable"). Dipakai pohon Game of 24 untuk urutan kanonik pasangan i < j.

**`functools.lru_cache`**: `lru_cache(maxsize=128, typed=False)` (signature dicek di venv torch 2.16.0+cpu, transformers 5.27.1, Python 3.12.10; kartu ditambahkan orchestrator 25 Des 2026 setelah builder M25 memakainya). Memoisasi per argumen; membuat `solvable(state)` dan peluang CoT eksak dihitung sekali per keadaan.

**`random.Random`**: `Random(x=None)`. Generator Mersenne Twister dengan state sendiri; seed tetap memberi daftar soal yang sama di setiap mesin.

## 5. Angka penting & praktik industri

### 5.1 Kontrol reasoning per vendor (ringkasan, dokumentasi 2026-12-24)

| Vendor | Model contoh | Parameter | Level | Default | Bisa dimatikan? | Thinking dikembalikan sebagai |
|---|---|---|---|---|---|---|
| OpenAI | `gpt-6.3-astra` | `reasoning.effort` | low…max | medium | tidak (Astra tanpa `none`) | item terenkripsi + ringkasan opsional |
| OpenAI | `gpt-6-luna` | `reasoning.effort` | none…max (lihat halaman model) | medium | ya (`none`) | sama |
| Anthropic | `claude-fable-5-2` | `output_config.effort` + adaptive | low…max | high | tidak (selalu aktif) | blok `thinking` + `signature` |
| Anthropic | `claude-opus-5-6` | sama | low…max | medium | tidak | sama |
| Anthropic | `claude-haiku-5-5` | sama | low…max | medium | ya (≤ high) | sama |
| Google | `gemini-4-carbon` | `thinking_level` | low, medium, high | medium | tidak tercantum | `signature` |
| Google | `gemini-helium` | `thinking_level` | minimal…xhigh | high | "near-off" (minimal) | `signature` |
| xAI | `grok-4.7` | `reasoning_effort` | low…xhigh | high | tidak | `encrypted_content` |
| DeepSeek | `deepseek-flash` | `thinking` + `reasoning_effort` | low, high, max | high | ya | `reasoning_content` terbuka |
| Alibaba (terbuka) | Qwen4-35B-A3B | `reasoning_effort` | xhigh, high, low, off | high | ya (`off`) | teks penuh lokal |
| OpenAI (terbuka) | gpt-oss | system prompt | low, medium, high | (lihat README) | — | teks penuh lokal |

Catatan OpenAI "GPT-6 Luna: none…max" berasal dari pramuka S1 (halaman model Luna); halaman reasoning yang saya buka hanya menegaskan default `medium` untuk Luna. Builder menyalin ulang dari halaman model saat build.

### 5.2 Skor vs effort vs biaya: ARC Prize (dibaca 2026-12-24, set semi-privat)

Sumber: https://arcprize.org/results/<model>. Format: skor · biaya per tugas. Harness ARC-AGI-1/2 sama untuk satu model; harga yang dipakai ARC tercantum.

| Model (harga ARC in/out per 1M) | Effort | ARC-AGI-1 | ARC-AGI-2 |
|---|---|---|---|
| GPT-6.3 Astra ($8/$40), 2026-12-11 | Low | 98,0% · $0,172 | 86,3% · $0,299 |
| | Medium | 98,5% · $0,174 | 89,6% · $0,309 |
| | High | 98,5% · $0,182 | 93,3% · $0,347 |
| | XHigh | 97,5% · $0,198 | 94,2% · $0,416 |
| | Max | 98,5% · $0,274 | 95,8% · $0,660 |
| Claude Opus 5.6 ($4/$20), 2026-12-21 | Low | 98,5% · $0,113 | 95,0% · $0,214 |
| | Medium | 97,5% · $0,114 | 92,5% · $0,218 |
| | High | 98,0% · $0,118 | 93,3% · $0,233 |
| | XHigh | 98,5% · $0,132 | 93,8% · $0,275 |
| | Max | 98,5% · $0,308 | 95,4% · $0,744 |
| Claude Fable 5.2 ($8/$40), 2026-11-09 | Low | 94,5% · $0,230 | 86,7% · $0,516 |
| | Medium | 97,5% · $0,264 | 89,6% · $0,627 |
| | High | 97,5% · $0,329 | 90,4% · $0,908 |
| | XHigh | 98,5% · $0,358 | 93,8% · $0,983 |
| | Max | 97,5% · $0,921 | 92,5% · $2,81 |
| Gemini 4 Neon ($3/$15), 2026-11-18 | Low | 98,5% · $0,173 | 93,8% · $0,322 |
| | Medium | 98,5% · $0,283 | 93,8% · $0,595 |
| | High | 96,5% · $0,408 | 93,3% · $1,12 |
| | XHigh | 98,5% · $1,35 | 93,8% · $2,69 |
| GPT-6 Luna ($0,10/$0,50), 2026-09-22 | None | 8,8% · $0,002 | 0,0% · $0,004 |
| | Low | 37,7% · $0,003 | 4,6% · $0,005 |
| | Medium | 61,0% · $0,006 | 18,1% · $0,012 |
| | High | 70,3% · $0,009 | 31,4% · $0,023 |
| | XHigh | 73,0% · $0,012 | 41,9% · $0,032 |
| | Max | 86,7% · $0,018 | 59,3% · $0,062 |
| DeepSeek V4.1 Flash 1214 ($0,25/$1,00), 2026-12-14 | None | 8,3% · $0,005 | 1,7% · $0,008 |
| | Low | 90,0% · $0,024 | 73,2% · $0,061 |
| | High | 95,0% · $0,029 | 78,9% · $0,075 |
| | Max | 95,5% · $0,044 | 80,8% · $0,105 |
| Claude Haiku 5.5 ($0,10/$0,50), 2026-10-07 | Low | 50,3% · $0,005 | 2,8% · $0,008 |
| | Medium | 57,3% · $0,008 | 9,4% · $0,015 |
| | High | 81,5% · $0,016 | 30,7% · $0,047 |
| | XHigh | 87,5% · $0,030 | 61,3% · $0,085 |
| | Max | 89,0% · $0,051 (93/100 tugas selesai) | — (dihilangkan ARC: cakupan rendah) |

ARC-AGI-3 (game interaktif, harness Standard, biaya **per run**): GPT-6.3 Astra low 46,4% · $41,2K → medium 61,4% · $33,3K → high 70,7% · $29,8K → xhigh 73,4% · $32,5K → max 83,0% · $22,1K; Opus 5.6 low 76,6% · $15,1K … xhigh 86,6% · $12,0K, max 81,4% · $9,1K; Fable 5.2 max 65,7% · $17,1K (catatan ARC: pada max dengan harness Standard, 28 dari 55 game semi-privat berjalan sampai batas waktu 12 jam sehingga pengujian di game itu terpotong; angka max ini dibatasi waktu, bukan plafon kemampuan). Pelajaran: pada tugas agentik, effort rendah bisa lebih mahal per run.

Catatan kondisi dari halaman ARC (dicek verifikator 2026-12-24): (1) Claude Fable 5.2 yang dirilis memakai tuning berbeda pada medium dan xhigh dibanding checkpoint yang dievaluasi ARC; low, high, dan max tidak berubah. Titik medium dan xhigh Fable 5.2 di tabel ini berasal dari checkpoint itu; "max < xhigh" tetap data resmi ARC, tetapi lab, G5, dan kuis wajib menampilkan catatan ini. (2) Gemini 4 Neon High ARC-AGI-1: dua tugas semi-privat belum selesai karena masalah API (catatan ARC).

Catatan: harga DeepSeek di ARC ($0,25/$1,00) berbeda dari daftar resmi DeepSeek hari ini (`deepseek-flash` off-peak $0,15/$0,60, peak $0,30/$1,20, cache hit $0,003/$0,006); jangan mencampur. Skor Provider Adapter ARC-AGI-3 adalah harness lain dan tidak boleh dalam satu garis dengan Standard.

### 5.3 Error vs waktu reasoning (system card GPT-6.3 Astra, 11 Des 2026)

| Seri | Setelan standar tertinggi | Persistent ≤ 24 jam | Kondisi |
|---|---|---|---|
| Mengulang error yang dilaporkan pengguna | 3,4% (GPT-6.2 Astra 3,5%; GPT-6.2 Sol 4,3%) | 2,1% | 1.000 percakapan terpilih (229 lama + 771 baru); grader otomatis; bukan estimasi tingkat error trafik ChatGPT |
| Faktualitas umum (≥ 1 error mayor) | "slightly higher" daripada kedua pembanding (angka tidak dicetak di teks) | 2,5% | sama |

Teks system card: tingkat error "tending to decline as they spent more time reasoning"; Figure 19 memplot terhadap "mean simulated response time" (gambar, angka per titik tidak tersedia sebagai teks).

### 5.4 Angka historis acuan

| Fakta | Angka | Sumber |
|---|---|---|
| Zero-shot CoT, text-davinci-002 | MultiArith 17,7% → 78,7%; GSM8K 10,4% → 40,7% | arXiv 2205.11916 |
| Self-consistency vs CoT | GSM8K +17,9%, SVAMP +11,0%, AQuA +12,2% | arXiv 2203.11171 |
| ToT Game of 24 (GPT-4) | CoT 4% → ToT 74% | arXiv 2305.10601 |
| o1 AIME 2024 | GPT-4o 12%; o1 pass@1 74%, cons@64 83%, re-rank 1.000 93% | openai.com, 12 Sep 2024 |
| Repeated sampling SWE-bench Lite | 15,9% → 56% (250 sampel) | arXiv 2407.21787 |
| Compute-optimal TTC | > 4× lebih efisien dari best-of-N; mengalahkan model 14× lebih besar (FLOPs-matched, soal tertentu) | arXiv 2408.03314 |
| DeepSeek-R1-Zero | AIME 2024 15,6% → 77,9%; cons 86,7% | arXiv 2501.12948 v2 |
| s1 budget forcing | AIME24 50% → 57% | arXiv 2501.19393 |
| Coconut (GPT-2) | ProsQA CoT 77,5% / Coconut 97,0%; GSM8k 42,9% / 34,1% | arXiv 2412.06769 v4 Tabel 1 |

### 5.5 Aturan praktis industri (berlabel)

- **Aturan praktis:** mulai dari effort default model, lakukan "effort sweep" di eval sendiri (Anthropic menyarankan ini secara eksplisit untuk Fable 5.2 dan Opus 5.6).
- **Aturan praktis:** untuk tugas latensi rendah (klasifikasi, routing) pakai effort terendah atau model kecil; untuk agentik panjang ukur biaya per tugas, bukan per panggilan.
- **Aturan praktis:** jangan mengedit riwayat; gunakan compaction/context editing resmi agar thinking tetap sah.
- **Aturan praktis:** catat `reasoning_tokens`/`thinking_tokens` di observability (M46) — angka ini menentukan tagihan.

## 6. Perkembangan terbaru 2025–2026

| Tanggal | Peristiwa | Sumber primer | Mengapa penting |
|---|---|---|---|
| 2025-01-22 | DeepSeek-R1 (RL murni → reasoning; v2 4 Jan 2026 menambah biaya $294K dan tahapan Dev1–3) | arXiv 2501.12948 | resep terbuka; memicu gelombang replikasi |
| 2025-01-31 | s1 budget forcing | arXiv 2501.19393 | test-time scaling sekuensial dari luar |
| 2025-02-07 | Recurrent depth (Huginn) | arXiv 2502.05171 | penalaran laten berskala miliaran parameter |
| 2025-02-24 | Claude 3.7 Sonnet extended thinking (`budget_tokens`) | release notes Anthropic (R01) | anggaran token eksplisit |
| 2025-03-14 | CoT monitoring & obfuscation (o3-mini) | arXiv 2503.11926 | "monitorability tax" |
| 2025-05-08 | Reasoning models don't always say what they think | arXiv 2505.05410 | faithfulness reasoning model terukur |
| 2025-06-26 / 2025-10-06 | HRM / TRM | arXiv 2506.21734, 2510.04871 | klaim jaringan mungil berulang + kritik |
| 2025-07-15 | CoT monitorability "fragile opportunity" | arXiv 2507.11473 | konsensus lintas lab |
| 2025-07-19 | Inverse scaling in test-time compute | arXiv 2507.14417 | bukti "lebih lama ≠ lebih baik" |
| 2025-08-08 | gpt-oss model card (effort via system prompt) | arXiv 2508.10925 | reasoning terbuka dari OpenAI |
| 2025-11-24 | Anthropic parameter `effort` (Opus 4.5) | release notes (R01) | effort sebagai kontrol utama |
| 2025-12-20 | Monitoring Monitorability (g-mean²) | arXiv 2512.18311 | metrik yang dipakai system card 2026 |
| 2026-02-05 | Opus 4.6 adaptive thinking; `budget_tokens` manual deprecated | release notes (R01) | dari anggaran ke adaptif |
| 2026-07-09 | GPT-5.6 (reasoning dipertahankan lintas giliran secara default, `all_turns`) | changelog + guide reasoning OpenAI | thinking sebagai state percakapan |
| 2026-11-09 | Fable 5.2: prefix check 400, thinking terikat akun | whats-new Fable 5.2 | state terikat dan terlindungi |
| 2026-11-17 | GPT-6.2: pembuangan reasoning bila prefix diedit / `safety_identifier` berubah | guide reasoning OpenAI | anti-distilasi di API |
| 2026-12-03 | Qwen4-35B-A3B: `reasoning_effort` + `preserve_thinking`, thinking lebih ringkas | model card HF | kontrol effort di model terbuka |
| 2026-12-11 | GPT-6.3 Astra + persistent reasoning 24 jam; system card dengan error vs waktu dan CoT-Control | developers.openai.com, deploymentsafety.openai.com | test-time compute dalam satuan jam |
| 2026-12-14 | DeepSeek V4.1 Flash 1214 (`deepseek-flash`, effort low/high/max) di ARC Prize | api-docs.deepseek.com, arcprize.org | model terbuka murah dengan kurva effort jelas |
| 2026-12-21 | Opus 5.6 (default effort `medium`, thinking selalu aktif) | docs Anthropic | default effort turun satu level |

## 7. Spesifikasi lab interaktif

Semua data bersumber ada di sidecar `research/data/R25-reasoning.json` (kunci per dataset, masing-masing dengan `_sumber` dan `_tanggal`). Aset `reasoning-data` = kunci `arc_effort` + `systemcard_error` + `harga_snapshot`; aset `scratchpad-kurva` = kunci `scratchpad_kurva`.

### 7.1 `lab-error-vs-effort` — Error Turun, Biaya Naik (2D, aset nyata)

**Tujuan.** Pembaca melihat sendiri bahwa tambahan reasoning memberi perbaikan yang makin kecil dengan biaya yang makin besar, dan bahwa kurva bisa datar atau turun di ujung.

**Yang harus disadari.** (1) Pada sumbu log-biaya kurva cekung; (2) model kuat cepat jenuh; (3) level tertinggi tidak selalu terbaik (Fable 5.2 max < xhigh); (4) pada tugas agentik effort rendah bisa lebih mahal per run (ARC-AGI-3).

**Data.** `arc_effort` (§5.2, 7 model × 4–6 level × ARC-AGI-1/2, plus ARC-AGI-3 Standard untuk Astra dan Opus 5.6) dan `systemcard_error` (§5.3). Semua angka tertulis di halaman sumber; tidak ada interpolasi.

**Algoritma.**
```
untuk tiap model m terpilih, tiap level e (urut none<low<medium<high<xhigh<max):
    titik (x = biaya_per_tugas[m][e][bench], y = skor[m][e][bench]) pada sumbu x log10
garis menghubungkan level berurutan satu model
readout "poin per penggandaan biaya" antar level berurutan:
    g = (y1 - y0) / log2(x1 / x0)          # tampilkan "—" bila x1/x0 < 1,1 (rasio tak stabil)
mode "token per tugas (perkiraan)": hanya untuk model yang punya level None:
    tok(e) = (biaya(e) - biaya(None)) / (harga_keluaran_ARC / 1e6), dibulatkan ke 1.000,
    label wajib: "perkiraan kasar: asumsi input sama di semua level"
panel kanan: dua batang per seri dari system card (standar tertinggi vs 24 jam)
    batang tanpa angka resmi digambar putus-putus berlabel "angka tidak dicetak"
```

**Kontrol.** Pilih benchmark (ARC-AGI-1 / ARC-AGI-2 / ARC-AGI-3 Standard), centang model (default: GPT-6 Luna, DeepSeek V4.1 Flash, GPT-6.3 Astra, Claude Fable 5.2), toggle sumbu x (log biaya / level effort berurutan), toggle "token per tugas (perkiraan)".

**Visual.** Scatter + garis; warna per vendor; label level kecil di tiap titik; kotak "sumber dan tanggal" (arcprize.org/results/…, dibaca 2026-12-24; system card 11 Des 2026). Sorot otomatis titik non-monoton (oranye).

**Vektor uji** (dihitung Python):
| Masukan | Keluaran |
|---|---|
| Luna ARC-AGI-2 medium → high ($0,012 → $0,023; 18,1 → 31,4) | g = 14,17 poin/penggandaan |
| Luna ARC-AGI-2 xhigh → max ($0,032 → $0,062; 41,9 → 59,3) | g = 18,235 |
| Astra ARC-AGI-2 high → max ($0,347 → $0,660; 93,3 → 95,8) | g = 2,695 |
| Fable 5.2 ARC-AGI-2 xhigh → max ($0,983 → $2,81; 93,8 → 92,5) | g = −0,858 (titik oranye) |
| DeepSeek ARC-AGI-2 high → max ($0,075 → $0,105; 78,9 → 80,8) | g = 3,914 |
| Astra ARC-AGI-2 low → medium ($0,299 → $0,309) | rasio 1,033 < 1,1 → tampilkan "—" (g mentah 69,53 menyesatkan) |
| Token perkiraan Luna ARC-AGI-2 max | (0,062 − 0,004)/0,5e-6 = 116.000 |

**Kasus tepi.** Sel "—" (tidak diuji ARC) dilewati, bukan nol; Haiku 5.5 ARC-AGI-2 max dihilangkan ARC (cakupan 74/120); skor 100% Provider Adapter ARC-AGI-3 jangan dicampur dengan Standard. Titik medium dan xhigh Fable 5.2 diberi tooltip "checkpoint ARC dengan tuning berbeda dari model rilis"; titik ARC-AGI-3 Fable 5.2 max diberi tooltip "28 dari 55 game kena batas 12 jam".

### 7.2 `lab-self-consistency` — Suara Terbanyak (2D, simulasi)

**Tujuan.** Menghitung akurasi voting dari n sampel dan merasakan bahwa korelasi kesalahan menghasilkan plafon.

**Yang harus disadari.** Voting menolong bila kesalahan acak; bila model salah konsisten (ρ besar), menambah sampel hanya menambah biaya. Untuk p < 0,5 voting biner memperburuk.

**Data.** Sintetis, dihitung eksak di browser.

**Algoritma.**
```
binom_major(n,p): Σ_k C(n,k) p^k (1-p)^(n-k) · [k>n/2] + ½·[k=n/2]
vote_acc(n,p,ρ): ρ=0 → binom_major; ρ=1 → p;
    selain itu s=1/ρ-1, a=p·s, b=(1-p)·s
    log P(0) = Σ_{i<n} log((b+i)/(a+b+i))
    log P(k+1) = log P(k) + log((n-k)/(k+1)) + log((k+a)/(n-k-1+b))      # log-space agar n=1001 aman
    vote = Σ P(k)·[k>n/2] + ½·P(n/2)·[n genap]
model campuran (toggle): ρ·p + (1-ρ)·binom_major(n,p)
plafon (garis putus-putus): vote_acc(1001, p, ρ)   # ≈ Pr(q>½), q~Beta(a,b); beri label "≈"
biaya = n × token_per_sampel × harga_keluaran/1e6 (+ input sekali bila prompt di-cache)
opsional Monte Carlo: q ~ Beta lewat dua Gamma (Marsaglia–Tsang) dengan mulberry32; tampilkan 200 soal sebagai titik
```

**Kontrol.** p (0,05–0,95; default 0,60), n (1–101; default 15; sumbu x log2), ρ (0–0,95; default 0), model korelasi (beta-binomial | campuran), token per sampel (100–50.000; default 2.000), harga keluaran ($/1M; default 40 = GPT-6.3 Astra).

**Visual.** Kiri: kurva akurasi vs n untuk ρ terpilih dan ρ = 0 (abu-abu), garis plafon; kanan atas: histogram pmf K untuk n terpilih dengan batas mayoritas; kanan bawah: biaya vs akurasi (titik per n).

**Vektor uji** (Python, `labs_ref.py`):
| n | p | ρ | beta-binomial | campuran |
|---|---|---|---|---|
| 1 | 0,6 | 0 | 0,6 | 0,6 |
| 5 | 0,6 | 0 | 0,68256 | 0,68256 |
| 4 | 0,6 | 0 | 0,648 (seri ½) | 0,648 |
| 15 | 0,6 | 0 | 0,786897 | 0,786897 |
| 41 | 0,6 | 0 | 0,903483 | 0,903483 |
| 15 | 0,4 | 0 | 0,213103 | 0,213103 |
| 15 | 0,6 | 0,3 | 0,636142 | 0,730828 |
| 15 | 0,6 | 0,9 | 0,600389 | 0,61869 |
| 101 | 0,55 | 0,2 | 0,586607 | 0,785004 |
| plafon | 0,6 | 0,3 | eksak 0,643272; n = 1001 → 0,643153 | — |
| plafon | 0,55 | 0,2 | eksak 0,588013; n = 1001 → 0,587868 | — |

Biaya contoh: n = 15 × 2.000 token × $40/1M = $1,20.

**Kasus tepi.** ρ = 0 dan ρ = 1 ditangani khusus; p = 0,5 dengan ρ = 0 → akurasi 0,5 untuk semua n; n genap memakai seri ½ (jelaskan di tooltip).

### 7.3 `lab-pohon-penalaran-3d` — Pohon Penalaran (3D, simulasi)

**Tujuan.** Membandingkan satu jalur (CoT), banyak jalur (k sampel + penilai eksak), dan pencarian pohon dengan pemangkasan pada teka-teki dengan penilai eksak.

**Yang harus disadari.** Pencarian membeli ketepatan dengan mengunjungi lebih banyak simpul; penilai (verifier) yang baik adalah kunci; pada teka-teki tanpa solusi semua metode gagal, tetapi pencarian tahu lebih cepat bahwa gagal.

**Teka-teki: Game of 24** (dipakai ToT). Empat bilangan; setiap langkah memilih dua bilangan dan satu operasi, menggantinya dengan hasil; setelah tiga langkah tersisa satu bilangan; benar bila = 24. Aritmetika **pecahan eksak** (tanpa float).

**Spesifikasi eksak (wajib ditiru JS).**
```
state = daftar pecahan terurut naik (nilai rasional)
moves(state): untuk (i<j) leksikografis atas indeks state terurut,
    untuk op dalam [+, a-b, b-a, ×, a/b, b/a]  (a=state[i], b=state[j]); lewati pembagian dengan 0
    anak = sort(sisa ∪ {hasil})
solvable(state): |state|=1 → state[0]==24 ; selain itu ∃ anak solvable  (memo)
kebijakan "model" (parameter ε): dengan peluang ε pilih langkah seragam dari semua langkah,
    selain itu seragam dari langkah baik (anak solvable); bila tak ada langkah baik → seragam
P_CoT(state) eksak = Σ_langkah P(langkah)·P_CoT(anak)     (rekursi memo, tanpa Monte Carlo)
k jalur + penilai eksak: berhasil bila ada jalur = 24 → 1-(1-P_CoT)^k ; simpul dikunjungi = 3k
beam search (lebar B) dengan penilai: evaluasi SEMUA anak dari frontier; penilai mengembalikan
    solvable(anak) yang dibalik dengan peluang δ; buang yang dinilai "mustahil";
    simpan B pertama menurut urutan kanonik; ulang 3 level; berhasil bila ada daun = 24
readout: simpul dievaluasi, berhasil/gagal, tingkat keberhasilan atas 200 run (mulberry32, seed tampil)
```

**Kontrol.** Teka-teki ([4, 9, 10, 13] default; [1, 1, 4, 6]; [3, 3, 8, 8]; [1, 2, 3, 4]; [5, 5, 5, 1]; [1, 1, 1, 1] tanpa solusi), mode (CoT | k jalur | beam), ε (0–1; default 0,3), k (1–50; default 5), B (1–10; default 3), δ (0–0,5; default 0,1), tombol "jalankan 1×" dan "jalankan 200×".

**Visual (3D, `V3.tree`).** Akar di atas; level 1 (36 anak) melingkar; level 2/3 hanya simpul yang dikunjungi digambar (sisanya diringkas sebagai angka "+612 tak dikunjungi"). Warna: dikunjungi biru, dipangkas abu-abu, jalur berhasil hijau, buntu merah. Klik simpul → tampilkan ekspresi (mis. "(4−10)×(9−13)") dan nilai pecahan. Readout di panel 2D: simpul dievaluasi vs tingkat keberhasilan untuk ketiga mode (titik per setelan).

**Vektor uji** (Python, `labs_ref.py`, urutan kanonik di atas):
| Teka-teki | Simpul per level (penuh) | Total simpul | Daun solusi | Langkah pertama baik / total |
|---|---|---|---|---|
| [4, 9, 10, 13] | 1 / 36 / 648 / 3.880 | 4.565 | 9 | 7 / 36 |
| [1, 1, 4, 6] | 1 / 36 / 644 / 3.832 | 4.513 | 170 | 30 / 36 |
| [3, 3, 8, 8] | 1 / 36 / 640 / 3.776 | 4.453 | 4 | 4 / 36 |
| [1, 2, 3, 4] | 1 / 36 / 648 / 3.872 | 4.557 | 62 | 16 / 36 |
| [5, 5, 5, 1] | 1 / 36 / 636 / 3.684 | 4.357 | 6 | 3 / 36 |
| [1, 1, 1, 1] | 1 / 36 / 624 / 3.480 | 4.141 | 0 | 0 / 36 |

| Teka-teki | P_CoT ε=0,3 | k=5 | k=20 | P_CoT ε=0,6 | P_CoT ε=1 (acak murni) |
|---|---|---|---|---|---|
| [4, 9, 10, 13] | 0,410312 | 0,928697 | 0,999974 | 0,114405 | 0,002315 |
| [1, 1, 4, 6] | 0,560617 | 0,983624 | 1,000000 | 0,259355 | 0,044547 |
| [3, 3, 8, 8] | 0,394167 | 0,918386 | 0,999956 | 0,101111 | 0,001029 |
| [1, 2, 3, 4] | 0,476823 | 0,960804 | 0,999998 | 0,175437 | 0,015947 |

DFS tanpa pemangkasan (urutan kanonik, hitung simpul sampai solusi pertama): [4, 9, 10, 13] → 985 simpul, jalur (0,2,a−b) → (1,2,a−b) → (0,1,×) yaitu (4−10)×(9−13); [1, 1, 4, 6] → 134; [3, 3, 8, 8] → 1.360; [1, 2, 3, 4] → 7. DFS dengan penilai eksak: 4 simpul dikunjungi, anak dievaluasi 26 / 7 / 21 / 6. Beam dengan penilai eksak (δ = 0): B = 1 → 60 evaluasi ([1, 1, 4, 6]: 58), B = 3 → 108 ([1, 1, 4, 6]: 104); [1, 1, 1, 1] berhenti setelah 36 evaluasi (gagal).

**Kasus tepi.** Pembagian menghasilkan pecahan (8/(3−8/3) = 24 untuk [3, 3, 8, 8]): tampilkan pecahan, bukan desimal; state dengan bilangan negatif sah; bila δ > 0 beam bisa memangkas satu-satunya jalur benar → gagal walau teka-teki solvable.

### 7.4 `lab-ekonomi-thinking` — Ekonomi Token Thinking (2D, kalkulator)

**Tujuan.** Menghitung biaya per tugas dari token input, cache, thinking, dan jawaban untuk beberapa level effort dan tier; melihat kapan cache berarti.

**Yang harus disadari.** Thinking ditagih sebagai keluaran dan biasanya mendominasi; cache dominan hanya di loop agen berkonteks panjang; model murah per token bisa mahal per tugas bila berpikir banyak.

**Data.** `harga_snapshot` (USD per 1M token, dibaca 2026-12-24): GPT-6.3 Astra $8 / cached $0,40 / $40 (> 272K input: $16 / $0,80 / $60; cache write 30 menit $10); Claude Fable 5.2 $8/$40; Opus 5.6 $4/$20; Sonnet 5.6 $2/$10; Haiku 5.5 dari $0,10/$0,50; GPT-6 Luna $0,10/$0,50; `deepseek-flash` off-peak $0,15 (miss) / $0,003 (hit) / $0,60, peak $0,30/$0,006/$1,20; `deepseek-v4-pro` off-peak $0,66/$0,022/$1,98, peak $1,32/$0,044/$3,96; Gemini Carbon $4/$20, Neon $3/$15, Helium $1,50/$7,50 (angka Gemini dari R01/S1, builder salin ulang dari halaman harga). Harga cache Anthropic tidak dicek di riset ini: tampilkan "isi manual".

**Algoritma.**
```
biaya_satu_panggilan = ((N_in - N_cache)·P_in + N_cache·P_cache + (N_think + N_ans)·P_out) / 1e6
preset effort (ILUSTRATIF, label wajib): low 2.000, medium 6.000, high 15.000, xhigh 30.000, max 60.000 token thinking
mode loop agen: konteks_0, pertambahan per panggilan (keluaran + hasil tool), m panggilan;
    panggilan ke-i (i≥1): N_cache = f_cache · konteks_i ; panggilan pertama tanpa cache
tampilkan batang bertumpuk: input, input cache, thinking, jawaban
```

**Kontrol.** Model/tier (dropdown snapshot), N_in (0–1.000.000; default 5.000), fraksi cache (0–1; default 0), N_ans (default 500), preset effort atau N_think manual, mode loop (m 1–100; default 30; konteks awal 20.000; pertambahan 6.000).

**Vektor uji** (Python):
| Masukan | Biaya |
|---|---|
| Contoh resmi Anthropic: Opus 5.5 ($4/$20), 2.000 / 3.000 / 500 | $0,078 |
| Astra, 5.000 in, 500 ans, low 2.000 | $0,14 |
| Astra, max 60.000 | $2,46 |
| Astra, max, 4.000 dari 5.000 input ter-cache | $2,4296 |
| Opus 5.6, high 15.000 | $0,33 |
| Luna, max | $0,03075 |
| `deepseek-flash` off-peak, high | $0,01005 |
| Loop agen Astra: 30 panggilan, konteks 20.000 + 6.000/panggilan, 3.000 thinking + 300 jawaban, tanpa cache | $29,64 |
| sama, 90% input ter-cache (kecuali panggilan pertama) | $7,82 |

**Kasus tepi.** N_cache > N_in → potong; input > 272.000 pada Astra → seluruh permintaan memakai tarif konteks panjang (beri peringatan); harga Haiku 5.5 "mulai dari" → label.

### 7.5 `lab-scratchpad` — Dengan dan Tanpa Coretan (2D, aset nyata)

**Tujuan.** Menunjukkan, dengan pengukuran sendiri di CPU, bahwa jawaban satu langkah gagal saat tugas makin panjang, dan bahwa coretan hanya menolong bila model mampu menjalankan setiap langkah.

**Pengukuran riset (24 Des 2026).**
- Model: `Qwen/Qwen2.5-0.5B` (base, Apache-2.0, snapshot `060db6499f32faf8b98477b0a26969ef7d8b9987`; 494.032.768 parameter menurut API HF; 24 layer). Inferensi CPU, greedy, tanpa training. Bobot bf16 disimpan, semua hitungan fp32 (Linear dikonversi ke fp32 saat dipakai; lm_head fp32 permanen), karena fp32 penuh (±2 GB) melebihi batas proses 3 GB dan bf16 murni sangat lambat di CPU ini.
- Soal: a, b seragam n digit (`random.Random(100 + n)`), 30 soal per (n, format); contoh few-shot 4 soal n digit dari `random.Random(7000 + n)`, sama untuk kedua format.
- Format langsung: `Add the numbers.\n\nQ: a + b\nA: c\n` × 4, lalu `Q: a + b\nA:`.
- Format coretan "pembawa state" (gaya Nye dkk.): tiap baris `sisa_a + sisa_b | x+y+carry=s | carry c | result r`, lalu `A: c`. Contoh: `472 + 385 | 1+6+0=7 | carry 0 | result 7`.
- Penilaian: bilangan pertama setelah `A:` (langsung) atau di baris `A:` (coretan) sama dengan a + b; interval Wilson 95%.
- Uji awal yang gagal dan dicatat: (1) SmolLM2-135M base dengan coretan "digit k" (n = 3, 10 soal): 1/10 benar, langkah acuan 0% (model menyalin digit yang salah); (2) Qwen2.5-0.5B dengan format "digit k" 2-shot (n = 8): 0/10, langkah 0% (salah memilih digit ke-k dari kanan).

**Hasil `[dijalankan]` (CPU i7-12700H, torch 2.16.0+cpu, transformers 5.27.1; 4-shot; 30 soal per sel; Wilson 95%).**

| n digit | Langsung: benar/30 | akurasi [Wilson 95%] | token dihasilkan | Coretan: benar/30 | akurasi [Wilson 95%] | token dihasilkan | langkah coretan benar |
|---|---|---|---|---|---|---|---|
| 2 | 29 | 96,7% [83,3; 99,4] | 3,8 | 3 | 10,0% [3,5; 25,6] | 51,3 | 8,3% |
| 4 | 26 | 86,7% [70,3; 94,7] | 5,4 | 0 | 0% [0; 11,4] | 106,8 | 0,8% |
| 6 | 16 | 53,3% [36,1; 69,8] | 7,7 | 0 | 0% [0; 11,4] | 158,9 | 0,6% |
| 8 | 10 | 33,3% [19,2; 51,2] | 9,6 | tidak diukur | — | — | — |
| 10 | 8 | 26,7% [14,2; 44,5] | 11,6 | tidak diukur | — | — | — |
| 12 | 2 | 6,7% [1,9; 21,3] | 13,7 | tidak diukur | — | — | — |

Analisis tambahan (jawaban langsung, n = 6–12 digabung, 120 soal; korelasional karena rantai carry panjang lebih sering pada n besar): rantai carry terpanjang 1 → 8/15 benar (53%); 2 → 15/40 (38%); ≥ 3 → 13/65 (20%). Dari 84 jawaban salah, 29 hanya salah satu digit dan 6 salah panjang.

Contoh keluaran coretan nyata (n = 4): soal 1320 + 4241, baris pertama model `132 + 424 | 3+4+0=7 | carry 1 | result 742` — model menyalin bentuk tetapi mengambil digit yang salah (seharusnya `0+1+0=1`), lalu menjawab 8842 (benar 5561). Contoh n = 2: `8 + 5 | 8+5+0=13 | carry 1 | result 1` (digit tulisan tertukar dengan carry), jawaban 14 (benar 143).

**Tafsir untuk halaman (wajib jujur).**
1. Sisi yang terbukti: jawaban satu langkah makin sering salah saat soal makin panjang (96,7% → 6,7%), dan makin sering salah saat rantai carry panjang — selaras dengan argumen kedalaman, walau tidak membuktikan batas teoretis (penjumlahan bisa diparalelkan, §2.1).
2. Sisi yang **tidak** terbukti: coretan few-shot tidak menolong model 0,5B yang tidak dilatih untuk prosedur itu; akurasi per langkah coretan < 10%, jadi rantai n langkah hampir pasti gagal (bandingkan \(q^n\): q = 0,083 → n = 2 memberi ±0,7%). Ini sejalan dengan Wei dkk. 2022 (CoT muncul pada model besar) dan Nye dkk. 2021 (coretan dilatih).
3. Biaya: coretan memakai 13–21× token keluaran jawaban langsung. Test-time compute hanya berharga bila tiap langkah cukup andal.
4. Bonus untuk `s-faithfulness`: pada n = 2 akurasi akhir coretan (10%) lebih tinggi daripada \(q^2\) ≈ 0,7% — sebagian jawaban benar walau langkah tertulisnya salah (pencocokan langkah memakai kecocokan baris persis, jadi ketat). Contoh kecil bahwa tulisan langkah tidak selalu mencerminkan cara jawaban dihasilkan.

**Algoritma lab (browser).** Tampilkan titik akurasi per n dengan bilah Wilson; garis langsung vs coretan; panel contoh keluaran nyata (3 per sel, dari sidecar); toggle "token yang dihasilkan per soal" (biaya). Tidak ada inferensi di browser.

**Kontrol.** Toggle format; slider n untuk melihat contoh; toggle sumbu y (akurasi / token).

**Vektor uji.** Wilson 95%: 29/30 → [0,8333; 0,9941]; 10/30 → [0,1923; 0,5122]; 3/30 → [0,0346; 0,2562]; 0/30 → [0; 0,1135] (dihitung dengan rumus Wilson z = 1,959964; builder mencocokkan dengan `SIM.ci`).

**Kasus tepi.** Sel tanpa data (coretan n ≥ 8 tidak diukur karena biaya CPU) digambar kosong berlabel "tidak diukur", bukan nol.

## 8. Spesifikasi gambar, diagram & storyboard video

**G1 — Komputasi lewat kedalaman vs lewat token.** Dua panel SVG. Kiri "jawab langsung": kisi posisi (horizontal, token prompt "4721 + 3856 =") × layer (vertikal, L = 24, digambar 6 baris dengan elipsis); panah dependensi hanya naik dan ke kanan; satu panah merah dari input ke logit jawaban berlabel "≤ L langkah serial". Kanan "dengan coretan": menara yang sama diulang per token coretan; panah oranye dari puncak menara t ke dasar menara t+1 berlabel "token di-sampling lalu dimasukkan lagi"; label total "≈ L·(T+1)"; angka contoh: 24 → 4.824 (T = 200); DeepSeek-R1 61 → 610.061 (T = 10.000). Catatan kecil: "kanal antar-menara = 1 token (±17 bit) + KV cache". Diadaptasi dari argumen Li dkk. 2024 (arXiv 2402.12875), digambar ulang.

**G2 — Empat cara memakai test-time compute.** Kisi 2×2, tiap sel mini-diagram dengan ikon biaya (jumlah token): (a) rantai panjang (satu garis bergelombang panjang), (b) n sampel → kotak "voting" (5 garis pendek, 3 berujung hijau "42", 2 merah), (c) n sampel → "verifier" (centang pada satu jalur), (d) pohon dengan simpul abu-abu terpangkas dan penilai "sure/likely/impossible". Di bawah tiap sel: rumus kunci (a: D ≈ L(T+1); b: P_maj; c: 1−(1−p)^n; d: simpul dievaluasi). Sumber: Wang dkk. 2022, Brown dkk. 2024, Yao dkk. 2023, Snell dkk. 2024.

**G3 — Reasoning model: training dan inferensi.** Atas (training, cincin `ring-training`): base model → rollout 16 jawaban per soal → pemeriksa aturan (jawaban benar? format benar?) → reward → update kebijakan (GRPO, tautan M24) → berulang 10.400 langkah; grafik kecil "AIME 15,6% → 77,9%" dan "panjang respons naik". Bawah (inferensi): prompt → blok thinking (abu, "tidak ditampilkan; ditagih") → jawaban; tombol effort low…max mengatur panjang blok. Diadaptasi dari DeepSeek-R1 v2 (Gambar pipeline) dan blog o1; digambar ulang.

**G4 — Thinking sebagai state dalam loop tool.** Diagram urutan: user → model (thinking#1 + tool_call) → tool → model (thinking#2 + jawaban). Di samping tiap blok thinking: gembok + label "signature / encrypted_content". Tiga "rantai pengikat" dari blok thinking ke: (1) prefix (system, tools, pesan sebelumnya), (2) model, (3) akun. Kotak merah: "edit pesan lama → Fable 5.2: 400; GPT-6.2+: item dibuang (`prefix_mismatch`)". Kotak biru: "DeepSeek: `reasoning_content` terbuka, kirim balik bila ada tools". Sumber: dokumentasi Anthropic, OpenAI, DeepSeek (24 Des 2026).

**G5 — Kurva hasil yang makin kecil (bersumber).** Plot log-x biaya per tugas (USD) vs skor ARC-AGI-2: GPT-6 Luna (6 titik none…max), DeepSeek V4.1 Flash (4 titik), GPT-6.3 Astra (5 titik), Claude Fable 5.2 (5 titik, titik max oranye karena turun). Anotasi: "Luna: +14 poin per penggandaan biaya (medium→high)", "Astra: +2,7 poin (high→max)", "Fable: −0,9 poin (xhigh→max)". Kaki gambar: "Sumber: arcprize.org/results, dibaca 24 Des 2026; set semi-privat; biaya per tugas menurut harga yang dipakai ARC". Versi statis dari `lab-error-vs-effort`.

**G6 — Garis waktu reasoning 2022–2026.** Pita horizontal; titik: Nov 2021 scratchpad (catatan "pra-2022"); Jan 2022 CoT; Mar 2022 self-consistency; Mei 2022 zero-shot CoT; Mei 2023 ToT; Mei/Jul 2023 faithfulness (Turpin, Lanham); Agu 2024 test-time compute optimal; Sep 2024 o1; Des 2024 Coconut; Jan 2025 DeepSeek-R1, s1; Feb 2025 extended thinking (Claude 3.7); Mar–Jul 2025 monitorability (Baker, Chen, Korbak); Nov 2025 parameter effort (Anthropic); Feb 2026 adaptive thinking; Jul 2026 GPT-5.6 reasoning lintas giliran; Nov 2026 thinking terikat (Fable 5.2, GPT-6.2); Des 2026 persistent reasoning 24 jam (GPT-6.3 Astra), Qwen4 `preserve_thinking`, Opus 5.6. Tiga warna jalur: teknik prompt (biru), model terlatih/API (ungu), faithfulness/keamanan (hijau). Tanggal dari §6 dan §13.

**Storyboard video.** Spesifikasi M25 tidak memuat kandidat video `v-…` dan MEDIA-PLAN tidak menjadwalkan video untuk modul ini. Bila builder punya waktu, storyboard opsional "Berpikir itu menambah layer" (60–75 detik): (1) 0–10 dtk menara 24 layer menjawab "4721 + 3856 =" langsung, panah merah; (2) 10–25 dtk token coretan muncul satu per satu, menara bertambah, penghitung "langkah serial: 24 → 48 → … → 4.824"; (3) 25–40 dtk lima jalur paralel, voting, angka 0,6 → 0,683 (n = 5); (4) 40–55 dtk slider korelasi naik, kurva mentok di 0,643 (ρ = 0,3); (5) 55–75 dtk titik ARC Luna none→max dengan biaya; teks "lebih banyak berpikir = lebih benar, sampai titik tertentu, dan selalu lebih mahal".

## 9. Kesalahan umum, miskonsepsi & tips debugging

**Miskonsepsi wajib (dengan bantahan bersumber).**
1. *"Tulisan penalaran adalah rekaman persis cara model berpikir."* — Turpin dkk. 2023 (rasionalisasi bias, −36%), Lanham dkk. 2023 (model besar kurang faithful), Chen dkk. 2025 (hint disebut sering < 20%), Pfau dkk. 2024 (token pengisi pun membawa komputasi). Vendor tertutup hanya menampilkan ringkasan; Anthropic: blok berisi ringkasan "never the raw thinking".
2. *"Reasoning lebih lama selalu lebih baik."* — ARC Prize: Fable 5.2 max 92,5% < xhigh 93,8% dengan biaya ±2,9×; Opus 5.6 ARC-AGI-2 low 95,0% > high 93,3%; Gemini 4 Neon datar 93,8%; inverse scaling (Gema dkk. 2025); dokumentasi Google dan Anthropic memperingatkan overthinking.
3. *"Reasoning model hanyalah prompt 'pikirkan langkah demi langkah' yang disembunyikan."* — o1 dan R1 dilatih dengan RL (R1-Zero tanpa contoh CoT manusia: 15,6% → 77,9%); hasil `lab-scratchpad`: prompt coretan malah merusak model 0,5B yang tidak dilatih untuk itu.
4. *"Thinking gratis karena tidak ditampilkan."* — semua vendor menagih sebagai keluaran; Anthropic: tagihan sama untuk semua nilai `display`; thinking giliran lama yang dipertahankan ditagih sebagai input.

**Kesalahan engineering umum dan cara mendiagnosis.**
| Gejala | Penyebab | Perbaikan |
|---|---|---|
| Respons kosong tapi tagihan besar | `max_output_tokens`/`max_tokens` habis di thinking (`status: incomplete`, `stop_reason` batas) | naikkan batas (≥ 25.000 saat mulai, 64.000+ untuk xhigh/max), turunkan effort |
| HTTP 400 setelah mengedit riwayat (Claude Fable 5.2) | prefix check: system/tools/pesan lama berubah | riwayat append-only; pakai fitur perubahan tool resmi; sementara `drop_block` dengan header beta |
| Model "lupa rencana" setelah ganti model/router | reasoning item dibuang (`model_mismatch`, blok tidak terbaca model lain) | cek `input_transformations`; hindari pindah keluarga model di tengah tugas |
| HTTP 400 `effort: none` / `thinking: disabled` | model tidak mengizinkan mematikan thinking | hapus field `thinking`, pakai effort terendah |
| `temperature`/`top_p` diabaikan atau 400 | API frontier membuang parameter sampling (FACTS §4) | atur perilaku lewat effort dan prompt |
| Self-consistency tidak menaikkan akurasi | kesalahan berkorelasi atau p < 0,5 | ukur keragaman jawaban; pakai verifier; ganti model |
| Biaya agen meledak | konteks tumbuh × banyak panggilan, cache tidak kena karena prefix berubah | jaga prefix stabil, prompt caching, compaction (M27) |
| DeepSeek dengan tools kehilangan konteks | `reasoning_content` tidak dikirim balik | kirim balik `reasoning_content` semua giliran bila ada `tools` |

**Tips membaca angka vendor.** Selalu catat level effort, harness, dan tanggal; skor "best observed across reasoning efforts and Persistent mode" (system card) bukan skor setelan default.

## 10. Bank soal kuis

1. Transformer 24 layer menulis 99 token coretan sebelum jawaban. Berapa batas atas rantai serial menurut argumen kedalaman?
   - A) 24 · B) 99 · C) 2.400 · D) 2.376
   - Jawaban: 2 (indeks C). Penjelasan: \(L\cdot(T+1) = 24 \times 100 = 2.400\).
2. Lima sampel independen, masing-masing benar dengan peluang 0,6, jawaban salah selalu sama. Akurasi voting mayoritas?
   - A) 0,600 · B) 0,648 · C) 0,683 · D) 0,922
   - Jawaban: 2 (C). Penjelasan: 0,3456 + 0,2592 + 0,07776 = 0,68256.
3. Per-sampel p = 0,4, n = 15, independen, voting biner. Apa yang terjadi?
   - A) Akurasi naik ke ±0,79 · B) Akurasi turun ke ±0,21 · C) Tetap 0,4 · D) Naik ke 1
   - Jawaban: 1 (B). Penjelasan: untuk p < ½ voting biner memperburuk (Condorcet); nilai eksak 0,213103.
4. Dengan korelasi antar-sampel ρ = 0,3 (beta-binomial) dan p = 0,6, apa yang terjadi bila n → ∞?
   - A) Akurasi → 1 · B) Akurasi → 0,6 · C) Akurasi mentok ±0,64 · D) Akurasi → 0
   - Jawaban: 2 (C). Penjelasan: plafon = Pr(q > ½) = 0,6433; kesalahan sistematis tidak bisa di-vote habis.
5. Biaya tugas di GPT-6.3 Astra ($8/$40 per 1M): 5.000 input, 15.000 thinking, 500 jawaban?
   - A) $0,04 · B) $0,62 · C) $0,66 · D) $0,80
   - Jawaban: 2 (C). Penjelasan: 5.000 × 8e-6 + 15.500 × 40e-6 = 0,04 + 0,62 = $0,66.
6. Satu verifier eksak memeriksa k sampel; tiap sampel benar dengan peluang 0,41. Peluang berhasil dengan k = 5?
   - A) 0,41 · B) 0,93 · C) 0,99 · D) 2,05
   - Jawaban: 1 (B). Penjelasan: 1 − 0,59⁵ ≈ 0,9285 (dengan P_CoT eksak 0,410312 untuk [4, 9, 10, 13], ε = 0,3, nilainya 0,928697).
7. Mengapa Anthropic Fable 5.2 menolak permintaan setelah klien menyunting system prompt di tengah percakapan?
   - A) System prompt dibatasi panjangnya · B) Blok thinking terikat pada prefix percakapan (prefix check) · C) Effort berubah otomatis · D) Thinking dimatikan
   - Jawaban: 1 (B). Penjelasan: blok thinking terikat pada system, tools, dan pesan sebelumnya; perubahan → 400 (atau `drop_block` dengan header beta).
8. Mana pernyataan yang benar tentang tagihan thinking?
   - A) Gratis bila `display` disembunyikan · B) Ditagih sebagai input · C) Ditagih sebagai token keluaran walau tidak ditampilkan · D) Hanya ditagih di tier Pro
   - Jawaban: 2 (C). Penjelasan: OpenAI, Anthropic, dan Gemini sama-sama menagih thinking sebagai keluaran.
9. Di ARC-AGI-2, Claude Fable 5.2 xhigh 93,8% ($0,983/tugas), max 92,5% ($2,81/tugas). Kesimpulan paling tepat?
   - A) Max selalu lebih baik · B) Pada model ini, level tertinggi lebih mahal ±2,9× dan tidak lebih baik · C) ARC rusak · D) Effort tidak berpengaruh pada biaya
   - Jawaban: 1 (B). Penjelasan: hasil makin kecil bahkan negatif di ujung; Anthropic sendiri menyarankan `max` hanya untuk mengukur plafon. Catatan ARC: titik xhigh Fable 5.2 berasal dari checkpoint dengan tuning berbeda dari model rilis (max tidak berubah), jadi sebut ini hasil ARC, bukan hukum umum.
10. Apa yang membedakan reasoning model (mis. DeepSeek-R1) dari CoT lewat prompt?
    - A) Hanya panjang prompt · B) Dilatih RL dengan reward terverifikasi untuk memakai token thinking · C) Tidak memakai token · D) Memakai arsitektur rekuren
    - Jawaban: 1 (B). Penjelasan: R1-Zero dilatih RL murni dengan reward aturan (akurasi + format).
11. Baker dkk. 2025 menemukan apa ketika monitor CoT dimasukkan ke reward dengan optimasi kuat?
    - A) Reward hacking hilang total · B) Agen menyembunyikan niat di CoT (obfuscated reward hacking) · C) CoT menjadi lebih panjang tanpa efek · D) Monitor menjadi lebih kuat
    - Jawaban: 1 (B). Penjelasan: karena itu disarankan "monitorability tax": jangan menekan CoT langsung.
12. GPT-6 Luna ARC-AGI-2: biaya none $0,004, max $0,062 per tugas, harga keluaran $0,50/1M. Perkiraan token keluaran tambahan per tugas di max (asumsi input sama)?
    - A) ±1.160 · B) ±11.600 · C) ±116.000 · D) ±1.160.000
    - Jawaban: 2 (C). Penjelasan: (0,062 − 0,004) / 0,5e-6 = 116.000; model murah per token bisa memakai sangat banyak token.
13. Pada eksperimen `lab-scratchpad`, Qwen2.5-0.5B base menjawab penjumlahan 2 digit langsung 29/30 benar tetapi dengan coretan few-shot hanya 3/30. Tafsir yang paling hati-hati?
    - A) Coretan selalu merusak · B) Model kecil tanpa training khusus belum mampu menjalankan prosedur coretan; manfaat CoT bergantung pada kemampuan per langkah · C) Model curang · D) Penilai salah
    - Jawaban: 1 (B). Penjelasan: sejalan dengan Wei dkk. 2022 (CoT muncul pada model cukup besar) dan Nye dkk. 2021 (coretan dilatih).

## 11. Latihan & rancangan kode pendamping

**Latihan.**
1. *Condorcet dengan tangan.* Hitung P_maj(7; 0,6) dan P_maj(7; 0,45) lalu cocokkan dengan `lab-self-consistency`. Lanjut: berapa n minimum agar p = 0,6 mencapai 0,9 (independen)? (jawaban: n = 41 memberi 0,9035; minta pembaca mencari n terkecil sendiri dengan kode).
2. *Effort sweep di atas kertas.* Dengan tabel ARC §5.2, hitung untuk Luna dan Astra "poin per penggandaan biaya" tiap langkah effort; tentukan level yang kamu pilih bila anggaran $0,03 per tugas (Luna) dan $0,40 (Astra). Bahas mengapa jawaban untuk tugas agentik bisa berbeda (ARC-AGI-3).
3. *Ulangi pengukuran coretan.* Jalankan `code/scratchpad_cpu.py` dengan format lain (mis. digit dibalik, atau angka dipisah spasi) dan laporkan apakah akurasi coretan berubah; tulis hasil negatif apa adanya.

**Rancangan berkas `code/` (milik M25; modul ini tidak memiliki berkas `project/`).**

| Berkas | Tujuan | Antarmuka | Tingkat verifikasi | Keluaran yang diharapkan |
|---|---|---|---|---|
| `code/self_consistency_sim.py` | akurasi voting binomial, beta-binomial, campuran; Monte Carlo pembanding | `binom_major(n, p)`, `vote_acc(n, p, rho)`, `vote_acc_mixture(n, p, rho)`, `simulate(n, p, rho, trials, seed)`; `__main__` mencetak tabel vektor uji §7.2 | `[dijalankan]` (< 1 detik) | 0,68256; 0,786897; 0,636142; … persis §7.2 |
| `code/pencarian_pohon.py` | Game of 24 dengan `fractions.Fraction`; CoT, k jalur, beam, DFS; hitung simpul | `moves(state)`, `solvable(state)`, `p_cot(state, eps)`, `beam(nums, B, delta, seed)`, `dfs(nums, prune)` | `[dijalankan]` (< 5 detik) | tabel §7.3: total simpul 4.565 untuk [4, 9, 10, 13], P_CoT 0,410312 (ε = 0,3), DFS 985 simpul |
| `code/scratchpad_cpu.py` | inferensi CPU Qwen2.5-0.5B, format langsung vs coretan, 30 soal per sel, Wilson CI → sidecar JSON | CLI `--n --fmt {direct,state} --shots 4 --trials 30 --start --count --out`; pemuat "mixed" (bobot bf16, hitung fp32) | `[dijalankan]` (tiap potongan 10 soal ≤ 3 menit; total ±25 menit) | angka §7.5 (greedy → deterministik pada mesin yang sama; toleransi ±1 soal antar mesin) |
| `code/biaya_reasoning.py` | kalkulator biaya per tugas dan loop agen dengan snapshot harga bertanggal | `cost(inp, think, ans, pin, pout, cached=0, pcache=None)`, `agent_loop(...)`, tabel `HARGA` (dengan tanggal) | `[dijalankan]` | $0,078 (contoh Anthropic), $0,66, $29,64 / $7,82 |

Resep pengukuran scratchpad yang terbukti berjalan di mesin ini: `.work/scratch/riset-M25/scratchpad_exp.py` + `run_final.sh` (potongan 10 soal per proses agar ≤ 3 menit; prioritas proses rendah dan antrean slot torch berlaku). Memuat Qwen2.5-0.5B langsung dalam fp32 gagal (`not enough memory`, batas 3 GB); bf16 murni berjalan tetapi ±10 detik per forward batch; pemuat "mixed" ±12 detik per 10 soal langsung n = 8 dan ±35–110 detik per 10 soal coretan.

## 12. Video YouTube terverifikasi

Semua lolos `node tools/yt-verify.mjs` pada 2026-12-24 (ok: true, playability OK).

| ID | Judul persis | Kanal | Durasi | Tanggal | Bahasa | Bagian | Alasan cocok | Bukti |
|---|---|---|---|---|---|---|---|---|
| `7xTGNNLPyMI` | Deep Dive into LLMs like ChatGPT | Andrej Karpathy | 3:31:23 | 2025-02-05 | EN | `s-cot`, `s-reasoning-terlatih` | bab "models need tokens to think" adalah argumen kedalaman G1 dalam bahasa awam; bab DeepSeek-R1 menjelaskan RL untuk reasoning | chapter 01:46:56 "models need tokens to think"; 02:14:42 "reinforcement learning"; 02:27:47 "DeepSeek-R1"; embeddable |
| `EWvNQjAaOHw` | How I use LLMs | Andrej Karpathy | 2:11:12 | 2025-02-27 | EN | `s-kontrol-effort`, `s-biaya-reasoning` | kapan memakai thinking model dari sisi pengguna | chapter 00:22:54 "Thinking models and when to use them"; embeddable |
| `ebnX5Ur1hBk` | Stanford CS25: V5 I Large Language Model Reasoning, Denny Zhou of Google Deepmind | Stanford Online | 1:06:07 | 2025-05-21 | EN | `s-cot`, `s-test-time-compute` | pembicara dari tim yang memperkenalkan CoT dan self-consistency; ikhtisar motivasi, ide inti, batas | deskripsi: "High-level overview of reasoning in large language models … chain‑of‑thought prompting and self‑consistency"; **embeddable: false** → tautan keluar, jangan iframe |
| `tEzs3VHyBDM` | Building OpenAI o1 (Extended Cut) | OpenAI | 22:13 | 2024-09-20 | EN | `s-reasoning-terlatih` | tim o1 sendiri membahas pembuatan model reasoning pertama OpenAI (sumber resmi, bukan spekulasi) | deskripsi menaut "learning-to-reason-with-llms"; daftar peneliti; embeddable (catatan: ID ini ditemukan lewat pencarian "Speculations on Test-Time Scaling" tetapi isinya video OpenAI, bukan ceramah Sasha Rush) |
| `bAWV_yrqx4w` | [GRPO Explained] DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models | Yannic Kilcher | 1:09:00 | 2025-01-26 | EN | `s-reasoning-terlatih` (opsional; RL milik M24) | membedah GRPO, algoritma RL di balik R1 | judul + kanal terverifikasi; embeddable |

## 13. Referensi

**Paper (urut topik).** [dicek] = abstrak/HTML dibuka 2026-12-24.
- Nye, M. dkk. (2021). *Show Your Work: Scratchpads for Intermediate Computation with Language Models.* arXiv 2112.00114. https://arxiv.org/abs/2112.00114 [dicek]
- Wei, J. dkk. (2022). *Chain-of-Thought Prompting Elicits Reasoning in Large Language Models.* NeurIPS 2022. arXiv 2201.11903. https://arxiv.org/abs/2201.11903 [dicek]
- Kojima, T. dkk. (2022). *Large Language Models are Zero-Shot Reasoners.* arXiv 2205.11916. https://arxiv.org/abs/2205.11916 [dicek]
- Wang, X. dkk. (2022). *Self-Consistency Improves Chain of Thought Reasoning in Language Models.* ICLR 2023. arXiv 2203.11171. https://arxiv.org/abs/2203.11171 [dicek]
- Yao, S. dkk. (2023). *Tree of Thoughts: Deliberate Problem Solving with Large Language Models.* NeurIPS 2023. arXiv 2305.10601. https://arxiv.org/abs/2305.10601 [dicek]
- Turpin, M. dkk. (2023). *Language Models Don't Always Say What They Think.* arXiv 2305.04388. https://arxiv.org/abs/2305.04388 [dicek]
- Lanham, T. dkk. (2023). *Measuring Faithfulness in Chain-of-Thought Reasoning.* arXiv 2307.13702. https://arxiv.org/abs/2307.13702 [dicek]
- Merrill, W., Sabharwal, A. (2023/2024). *The Expressive Power of Transformers with Chain of Thought.* ICLR 2024. arXiv 2310.07923. https://arxiv.org/abs/2310.07923 [dicek]
- Li, Z., Liu, H., Zhou, D., Ma, T. (2024). *Chain of Thought Empowers Transformers to Solve Inherently Serial Problems.* ICLR 2024. arXiv 2402.12875. https://arxiv.org/abs/2402.12875 [dicek]
- Pfau, J. dkk. (2024). *Let's Think Dot by Dot: Hidden Computation in Transformer Language Models.* arXiv 2404.15758. https://arxiv.org/abs/2404.15758 [dicek]
- Brown, B. dkk. (2024). *Large Language Monkeys: Scaling Inference Compute with Repeated Sampling.* arXiv 2407.21787. https://arxiv.org/abs/2407.21787 [dicek]
- Snell, C. dkk. (2024). *Scaling LLM Test-Time Compute Optimally can be More Effective than Scaling Model Parameters.* arXiv 2408.03314. https://arxiv.org/abs/2408.03314 [dicek]
- OpenAI (2024). *Learning to Reason with LLMs* (12 Sep 2024). https://openai.com/index/learning-to-reason-with-llms/ [dicek]
- OpenAI (2024). *OpenAI o1 System Card.* arXiv 2412.16720. https://arxiv.org/abs/2412.16720 [dicek]
- Hao, S. dkk. (2024). *Training Large Language Models to Reason in a Continuous Latent Space* (Coconut). arXiv 2412.06769 (v4 23 Agu 2026). https://arxiv.org/abs/2412.06769 [dicek]
- Chen, X. dkk. (2024). *Do NOT Think That Much for 2+3=? On the Overthinking of o1-Like LLMs.* arXiv 2412.21187. https://arxiv.org/abs/2412.21187 [dicek]
- DeepSeek-AI (2025). *DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning.* arXiv 2501.12948 (v2 4 Jan 2026). https://arxiv.org/abs/2501.12948 [dicek]
- Muennighoff, N. dkk. (2025). *s1: Simple test-time scaling.* arXiv 2501.19393. https://arxiv.org/abs/2501.19393 [dicek]
- Geiping, J. dkk. (2025). *Scaling up Test-Time Compute with Latent Reasoning: A Recurrent Depth Approach.* arXiv 2502.05171. https://arxiv.org/abs/2502.05171 [dicek]
- Baker, B. dkk. (2025). *Monitoring Reasoning Models for Misbehavior and the Risks of Promoting Obfuscation.* arXiv 2503.11926. https://arxiv.org/abs/2503.11926 [dicek]
- Chen, Y. dkk. (2025). *Reasoning Models Don't Always Say What They Think.* arXiv 2505.05410. https://arxiv.org/abs/2505.05410 [dicek]
- Wang, G. dkk. (2025). *Hierarchical Reasoning Model.* arXiv 2506.21734. https://arxiv.org/abs/2506.21734 [dicek]
- Lu, W., Yang, Y., Lee, K., Li, Y. dkk. (2025). *Latent Chain-of-Thought? Decoding the Depth-Recurrent Transformer.* arXiv 2507.02199. https://arxiv.org/abs/2507.02199 [dicek: judul, tanggal, penulis lewat arXiv API; isi hasil belum dibaca]
- Korbak, T. dkk. (2025). *Chain of Thought Monitorability: A New and Fragile Opportunity for AI Safety.* arXiv 2507.11473. https://arxiv.org/abs/2507.11473 [dicek]
- Gema, A. P. dkk. (2025). *Inverse Scaling in Test-Time Compute.* arXiv 2507.14417. https://arxiv.org/abs/2507.14417 [dicek]
- OpenAI (2025). *gpt-oss-120b & gpt-oss-20b Model Card.* arXiv 2508.10925. https://arxiv.org/abs/2508.10925 [dicek: judul dan tanggal]
- Ge, R., Liao, Q., Poggio, T. (2025). *Hierarchical Reasoning Models: Perspectives and Misconceptions.* arXiv 2510.00355. https://arxiv.org/abs/2510.00355 [dicek]
- Jolicoeur-Martineau, A. (2025). *Less is More: Recursive Reasoning with Tiny Networks* (TRM). arXiv 2510.04871. https://arxiv.org/abs/2510.04871 [dicek]
- McGovern, R. K. (2025). *Test-time Adaptation of Tiny Recursive Models.* arXiv 2511.02886. https://arxiv.org/abs/2511.02886 [dicek]
- Roye-Azar, A. dkk. (2025). *Tiny Recursive Models on ARC-AGI-1: Inductive Biases, Identity Conditioning, and Test-Time Compute.* arXiv 2512.11847. https://arxiv.org/abs/2512.11847 [dicek]
- Guan, M. Y., Wang, M., Carroll, M., Dou, Z. dkk. (2025). *Monitoring Monitorability.* arXiv 2512.18311 (20 Des 2025); dikutip system card GPT-6.3 Astra sebagai sumber metrik g-mean². https://arxiv.org/abs/2512.18311 [dicek: judul, tanggal, dan urutan penulis lewat arXiv API]

**Dokumentasi vendor (dibuka 2026-12-24).**
- OpenAI Reasoning models: https://developers.openai.com/api/docs/guides/reasoning.md [dicek]
- OpenAI Persistent reasoning: https://developers.openai.com/api/docs/guides/persistent-reasoning.md [dicek]
- OpenAI GPT-6.3 Astra (model page): https://developers.openai.com/api/docs/models/gpt-6.3-astra.md [dicek]
- GPT-6.3 Astra System Card (11 Des 2026): https://deploymentsafety.openai.com/gpt-6-3-astra [dicek; dibaca lewat halaman /hallucinations yang memuat seluruh kartu]
- Anthropic Effort: https://platform.claude.com/docs/en/build-with-claude/effort [dicek]
- Anthropic Thinking / Adaptive thinking / Thinking pricing / Preserved thinking: https://platform.claude.com/docs/en/build-with-claude/thinking, …/thinking/adaptive, …/thinking/pricing, …/preserved-thinking [dicek]
- Anthropic What's new in Claude Fable 5.2: https://platform.claude.com/docs/en/models/fable-5-2/whats-new-fable-5-2 [dicek]
- Google Gemini Thinking: https://ai.google.dev/gemini-api/docs/thinking [dicek, versi .md.txt]
- xAI Reasoning: https://docs.x.ai/docs/guides/reasoning [dicek]
- DeepSeek Thinking Mode & Pricing: https://api-docs.deepseek.com/guides/thinking_mode, https://api-docs.deepseek.com/quick_start/pricing [dicek]
- Qwen4-35B-A3B model card: https://huggingface.co/Qwen/Qwen4-35B-A3B [dicek]
- gpt-oss-20b README: https://huggingface.co/openai/gpt-oss-20b [dicek dari snapshot cache 6cee5e81…]
- ARC Prize hasil per model: https://arcprize.org/leaderboard, https://arcprize.org/results/openai-gpt-6-3-astra (dan halaman Opus 5.6, Fable 5.2, Gemini 4 Neon, GPT-6 Luna, DeepSeek V4.1 Flash 1214, Haiku 5.5) [dicek]
- ARC Prize, analisis HRM: https://arcprize.org/blog/hrm-analysis [diverifikasi R21, tidak dibuka ulang]

**Buku dan kode acuan "reasoning model dari nol".**
- Raschka, S. *Build a Reasoning Model (From Scratch).* Manning, ISBN 9781633434677; kode: https://github.com/rasbt/reasoning-from-scratch (Apache-2.0) [dicek: README — bab 2 generasi teks, 3 evaluasi, 4 inference-time scaling, 5 self-refinement, 6 RL, 7 perbaikan GRPO, 8 distilasi; apendiks C kode Qwen3]. Tanggal terbit 30 Jun 2026 dan 440 halaman dari pramuka S3, tidak saya cek ulang.
- Stanford CS336 Assignment 5 "Alignment and Reasoning RL" (pramuka S3 §2; tidak dibuka ulang).
- `jingyaogong/minimind` (Apache-2.0): GRPO/CISPO, adaptive thinking pada model ±64M (pramuka S3; tidak dibuka ulang).
- Proyek riset ini: `.work/scratch/riset-M25/labs_ref.py`, `scratchpad_exp.py`.

**Cara membaca 4 paper terpenting.**
- *Wei dkk. 2022 (CoT).* Baca abstrak, Gambar 1 (contoh prompt), lalu grafik kinerja vs ukuran model: pesan utamanya bukan "CoT selalu menolong" tetapi "CoT muncul pada model besar". Lewati tabel per-dataset pada bacaan pertama.
- *Wang dkk. 2022 (self-consistency).* Pahami bahwa ini *strategi decoding*: sampling + marginalisasi jawaban. Bandingkan dengan rumus binomial di §2.2 dan tanyakan asumsi independensi mana yang dilanggar.
- *DeepSeek-R1 v2.* Mulai dari bagian R1-Zero (reward berbasis aturan, kurva AIME, "aha moment"), lalu Gambar pipeline multi-tahap, lalu suplemen biaya (Tabel 7). Catat perbedaan v1 dan v2 (71,0% vs 77,9%).
- *Chen dkk. 2025 + Baker dkk. 2025.* Baca berpasangan: yang pertama mengukur seberapa jujur CoT menyebut hint; yang kedua menunjukkan bahaya melatih melawan monitor. Kesimpulan bersama: CoT berguna untuk memantau, tetapi rapuh dan bukan bukti lengkap.

## 14. Glosarium modul

- **Chain-of-thought**: rangkaian langkah penalaran antara yang ditulis model sebelum jawaban; awalnya dipancing lewat contoh few-shot (Wei dkk. 2022).
- **Scratchpad**: buffer tempat model menulis hasil antara (mis. langkah penjumlahan) sebelum jawaban; pada Nye dkk. 2021 dilatih dengan fine-tuning.
- **Self-consistency**: sampling beberapa rantai penalaran lalu memilih jawaban yang paling sering muncul.
- **Tree of thoughts**: pencarian (BFS/DFS) atas langkah-langkah penalaran dengan penilaian dan pemangkasan oleh model atau penilai.
- **Test-time compute**: komputasi yang dipakai saat inferensi untuk satu masalah (token thinking, sampel paralel, pencarian, verifikasi).
- **Reasoning model**: model yang dilatih (umumnya dengan RL berhadiah terverifikasi) untuk memakai token thinking secara efektif sebelum menjawab.
- **Reasoning effort**: tingkat usaha berpikir yang dikalibrasi vendor (mis. low…max); sinyal perilaku, bukan anggaran token pasti.
- **Token thinking**: token yang dihasilkan model di bagian penalaran; ditagih sebagai keluaran walau tidak ditampilkan.
- **Adaptive thinking**: mode di mana model memutuskan per permintaan apakah dan berapa lama berpikir, diarahkan oleh effort dan prompt.
- **Preserved thinking**: thinking giliran sebelumnya yang dikirim balik dan tetap bisa dipakai model; terikat pada prefix, model, dan akun.
- **Persistent reasoning**: mode OpenAI (beta, GPT-6.3 Astra) yang memberi satu giliran waktu kerja sampai 24 jam dengan tool `clock`.
- **Faithfulness CoT**: sejauh mana tulisan penalaran mencerminkan proses yang sebenarnya menghasilkan jawaban.
- **Monitorability**: sejauh mana perilaku yang tidak diinginkan bisa dideteksi pengamat dari CoT (dan aksi) model.
- **Penalaran laten**: penalaran di ruang hidden state tanpa menulis token (mis. Coconut, recurrent depth).
- **Signature / encrypted content** (tambahan): salinan terenkripsi thinking penuh yang dikembalikan API agar bisa dilanjutkan tanpa membuka isinya.
- **Prefix check** (tambahan): pemeriksaan Anthropic bahwa semua isi sebelum blok thinking tidak berubah.
- **Budget forcing** (tambahan): mengendalikan panjang thinking dari luar dengan memotong atau menambahkan "Wait" (s1).
- **Plafon voting** (tambahan): akurasi maksimum self-consistency bila kesalahan berkorelasi, Pr(q > ½).

## 15. Catatan ketidakpastian & koreksi

**Belum terverifikasi / sengaja tidak ditulis sebagai fakta.**
- Jumlah token thinking per level effort untuk model tertutup tidak dipublikasikan; angka "token per tugas" di §2.6/§7.1 adalah perkiraan turunan berlabel, bukan data vendor.
- Isi system card Claude Fable 5.2 / Opus 5.6 tentang faithfulness atau monitorability **tidak dibaca** (PDF); karena itu §2.7 hanya memakai system card OpenAI. Builder boleh menambah Anthropic setelah membuka PDF resminya.
- Angka faktualitas umum GPT-6.3 Astra pada setelan standar tertinggi tidak dicetak sebagai teks ("slightly higher"); titik per setelan Figure 19 hanya gambar.
- GPT-6 Luna "none…max" dan cached $0,01 berasal dari pramuka S1; halaman reasoning yang saya buka hanya menegaskan default `medium`.
- Harga Gemini (Carbon $4/$20, Neon $3/$15, Helium $1,50/$7,50) diambil dari R01/S1, tidak saya buka ulang; harga cache Anthropic tidak dicek.
- "Mistral Large 4: 47% fewer tokens per task" hanya dari pramuka S1.
- Hasil arXiv 2507.02199 (apakah Huginn punya CoT laten yang terbaca) belum dibaca; judul, tanggal, dan penulis (Lu dkk.) sudah dicek verifikator lewat arXiv API.
- Tanggal terbit buku Raschka (30 Jun 2026) dari pramuka S3, belum terverifikasi. ISBN 9781633434677 dan 440 halaman sudah dicek verifikator di manning.com (24 Des 2026).
- Tanggal rilis GPT-5.6 (2026-07-09) dan GPT-6.2 (2026-11-17) di §6 tidak diverifikasi ulang; changelog OpenAI hanya mengonfirmasi isi perubahan GPT-6.2 (pembuangan reasoning saat prefix diedit).
- Detail apakah persistent reasoning memakai pencarian internal: tidak diungkap.

**Sumber yang bertentangan / perlu catatan.**
- DeepSeek-R1 v1 menulis AIME R1-Zero 71,0%, v2 menulis 77,9%: pakai v2 dan sebut versinya.
- Harga DeepSeek V4.1 Flash di ARC Prize ($0,25/$1,00) ≠ daftar resmi DeepSeek ($0,15–0,30 / $0,60–1,20 tergantung jam): angka biaya ARC tetap pakai versi ARC.
- ID `tEzs3VHyBDM` dikutip di slide Sasha Rush sebagai rekaman ceramahnya, tetapi verifikasi menunjukkan video OpenAI "Building OpenAI o1 (Extended Cut)". Dicantumkan sesuai isi sebenarnya.

**Koreksi / catatan terhadap spesifikasi.**
- Spesifikasi `lab-scratchpad` mengandaikan coretan menaikkan akurasi; pengukuran pada model kecil lokal (Qwen2.5-0.5B base, juga SmolLM2-135M) **tidak mendukung** klaim itu untuk coretan few-shot: akurasi coretan jauh di bawah jawaban langsung. Ditulis apa adanya; yang terbukti adalah sisi "jawaban satu langkah gagal saat n naik". Bila ingin kurva positif, jalan yang konsisten dengan literatur adalah model yang **dilatih** menalar (mis. mode thinking Qwen3-0.6B, Apache-2.0) — `[tidak dijalankan: unduhan ±1,5 GB dan ratusan token thinking per soal melebihi anggaran CPU riset]`.
- Model scratchpad (±988 MB) melebihi pedoman unduhan ±600 MB pada brief; alasannya: model 135M yang sudah ada di cache gagal mengikuti format pada uji awal dan unduhan terukur 8,8 MB/s.
- "Hitungan kedalaman" sebaiknya disertai nuansa bahwa penjumlahan secara teori paralel (carry-lookahead); contoh masalah yang memang serial adalah komposisi permutasi (Li dkk. 2024).
- Spesifikasi menyebut "garis o1 → R1 → model 2026": DeepSeek-R1 v2 (4 Jan 2026) memperbarui angka v1; kutip v2.

**Koreksi dari build M25 (25 Des 2026, dicatat orchestrator).**
- §7.1 (aset `reasoning-data` = `arc_effort`) dan §8 G5 (ARC-AGI-2) **tidak boleh dipakai sebagai data terbundel**. Legal Terms ARC Prize hanya mengizinkan pemakaian pribadi tanpa reproduksi (FACTS §4, FOUNDATION-SPEC §5; dicek ulang builder di arcprize.org/terms 25 Des 2026). Aset dan Gambar 25.5 memakai seri effort papan Aider Polyglot (repo Aider-AI/aider, Apache-2.0) ditambah kutipan system card. Angka ARC hanya dikutip di prosa dengan tautan.
- §2.2 "semua kurva cekung terhadap log-compute" tidak tepat untuk voting binomial p = 0,6: poin per penggandaan sampel justru naik sampai n ≈ 41 (1→5: +8,3 poin; 5→15: +10,4; 15→41: +11,7). Yang benar: tambahan per sampel mengecil (+4,8 / +3,5 / +2,8 poin per dua sampel).
- §9 DeepSeek: dokumen resmi menyatakan API menolak dengan galat 400 bila `reasoning_content` tidak dikirim balik saat memakai tools (bukan hanya "kehilangan konteks").
- Pasangan Grok 3 Mini Beta low/high di Aider tidak sebanding (penyedia dan versi aider berbeda), jadi dikeluarkan dari seri effort.

- **Koreksi orchestrator (25 Des 2026) atas log verifikasi baris "§4.2 Opus 5.6 agentic coding: max_tokens 128.000".** Atribusi asli (Opus 5.6) ternyata benar. Reviewer M25 membaca halaman effort resmi dan menemukan anjuran 128.000 (agentic coding) dan mulai 64.000 (xhigh/max) di bagian Opus 5.6; untuk Fable 5.2 dokumentasi hanya menulis "set a large max_tokens". Rujukan API Claude yang dibundel Claude Code (cache 10 Des 2026) juga menyebut 128.000 untuk agentic coding pada Opus 5.6. Kartu §4.2 sudah dibetulkan; baris Sonnet 5.5 belum dicek ulang.

### Log verifikasi (24 December 2026)

Verifikator independen M25. Metode: lint; cakupan terhadap spesifikasi; cek klaim ke sumber primer (fetch langsung 24 Des 2026, arXiv API, HF API, `yt-verify`); hitung ulang angka di Python. Cakupan: 5 lab lengkap (algoritma + ≥ 3 vektor uji), G1–G6 ada, `fns` kosong dan kartu API untuk 5 vendor + 2 model terbuka ada, 14 istilah ada, 8 deliverable riset, 3 penurunan wajib, dan 4 miskonsepsi ada. Tidak ada kekurangan cakupan.

| Klaim | Vonis | Sumber | Perubahan |
|---|---|---|---|
| 5 ID video §12 | benar: kelimanya ok; judul, kanal, durasi, tanggal cocok; `ebnX5Ur1hBk` embeddable false | `tools/yt-verify.mjs` | — |
| ARC GPT-6 Luna, 6 level × ARC-AGI-1/2 | benar | arcprize.org/results/openai-gpt-6-luna | — |
| ARC GPT-6.3 Astra, 5 level + ARC-AGI-3 Standard | benar | arcprize.org/results/openai-gpt-6-3-astra | — |
| ARC Claude Opus 5.6, 5 level + ARC-AGI-3 Standard | benar | arcprize.org/results/anthropic-claude-opus-5-6 | — |
| ARC DeepSeek V4.1 Flash 1214, 4 level | benar | arcprize.org/results/deepseek-v4-1-flash-1214 | — |
| ARC Claude Fable 5.2, 5 level | angka benar; kondisi penting hilang: model rilis memakai tuning berbeda pada medium dan xhigh dibanding checkpoint yang diuji | arcprize.org/results/anthropic-claude-fable-5-2 | catatan ditambahkan di §0 butir 7, §5.2, §7.1, kuis 9, Fakta lintas modul, sidecar `arc_effort._catatan` |
| ARC-AGI-3 Fable 5.2 max "28 dari 55 game berjalan penuh" | salah tafsir: 28 dari 55 game semi-privat berjalan sampai batas 12 jam sehingga pengujian terpotong | halaman ARC Fable 5.2 | §5.2 diperbaiki (+ biaya $17,1K) |
| ARC Gemini 4 Neon, 4 level | angka benar; kondisi hilang: dua tugas ARC-AGI-1 semi-privat belum selesai pada High karena masalah API | arcprize.org/results/google-gemini-4-neon | catatan ditambahkan di §5.2 dan sidecar |
| ARC Claude Haiku 5.5 | tidak dicek ulang (anggaran) | — | — |
| System card Astra §3.4: 3,4% / 2,1% / 2,5%; 229 + 771 kasus | benar | deploymentsafety.openai.com/gpt-6-3-astra/hallucinations | — |
| System card: ekstraksi private reasoning 1,25%; monitor melewatkan 19/30 vs 2/6; "rarely evaded monitors" | benar | halaman system card yang sama | — |
| CoT-Control: 25,1% vs 32,4% (QA), 31,1% vs 16,0% (Hard-Math), 25,1% → 41,3%, jejak 750–1.250 | benar | deploymentsafety.openai.com/gpt-6-3-astra/cot-control | — |
| OpenAI `reasoning.effort`: nilai, default `medium`, Astra di Chat Completions (`max` bisa ditolak), penolakan `none` GPT-6 Astra / 6.1 Sol / 6.2 | benar | developers.openai.com/api/docs/guides/reasoning.md | — |
| `reasoning.mode` pro, Astra tanpa pro, "aggregates the model work" | benar | guide reasoning | — |
| Persistent reasoning: `deadline: "24h"` satu-satunya nilai, tool `clock`, effort dikosongkan, beta | benar | guides/persistent-reasoning.md | — |
| `reasoning.context` dan default | benar; GPT-6.1 Sol juga mendukung `all_turns` | guide reasoning | §4.1 ditambah |
| "safeguards against distillation", `prefix_mismatch` / `end_user_mismatch` sejak GPT-6.2, sisakan ≥ 25.000 token | benar (25.000 dan `all_turns` dari fetch langsung; kalimat distilasi dan tabel alasan dari salinan halaman guide di scratch riset; changelog langsung mengonfirmasi perubahan GPT-6.2) | guide reasoning; developers.openai.com/api/docs/changelog.md | — |
| Harga Astra $8 / $0,40 / $40; > 272K $16 / $0,80 / $60; cache write $10 per 30 menit | benar | developers.openai.com/api/docs/models/gpt-6.3-astra.md | — |
| Anthropic effort: nilai, default `medium` (Opus 5.6 … Haiku 5.5) vs `high`, "behavioral signal", xhigh/max di Claude 4.7+ | benar | platform.claude.com/docs/en/build-with-claude/effort | — |
| Contoh biaya Opus 5.5 ($4/$20; 2.000 / 3.000 / 500 → $0,078); thinking ditagih sebagai output; `display` tidak mengubah tagihan | benar | …/build-with-claude/thinking/pricing | — |
| Fable 5.2: adaptive selalu aktif, `budget_tokens`/`disabled` → 400, prefix check 400, header `thinking-binding-controls-2026-08-01` + `drop_block`, blok terikat akun, default `high`, "most of the gain … at high" | benar | …/models/fable-5-2/whats-new-fable-5-2 | — |
| Adaptive: ibu kota 0–6 token thinking, soal harga 90–163 | benar | …/thinking/adaptive | — |
| Haiku 5.5 `disabled` hanya ≤ high; Sonnet 5.6 `disabled`/`between_tools` → 400; Opus 5.6 thinking selalu aktif | benar (Haiku dan Sonnet dari salinan halaman effort di scratch riset; Opus 5.6 dari catatan migrasi Fable 5.2) | halaman effort; whats-new Fable 5.2 | — |
| §4.2 "Opus 5.6 agentic coding: max_tokens 128.000" | atribusi tidak terverifikasi; yang tertulis: Fable 5.2 (128.000 agentic; xhigh/max mulai 64.000) dan Sonnet 5.5 (128.000 agentic) | halaman effort | §4.2 diperbaiki |
| Gemini `thinking_level` per model, `minimal` near-off, peringatan `xhigh`, 1.048.576 token, harga = output + thinking | benar (URL `.md.txt` kini dialihkan ke aistudio.google.com/docs/thinking.md) | ai.google.dev/gemini-api/docs/thinking.md.txt | — |
| xAI `reasoning_effort` per model, `none` hanya grok-4.3, 400 untuk `none` dan penalti di Chat Completions, `stop` tidak didukung, ciphertext terikat tim | benar | docs.x.ai → docs.grok.com …/text/reasoning | — |
| DeepSeek: thinking default aktif, effort low/high/max default high, tabel pemetaan | benar | api-docs.deepseek.com/guides/thinking_mode | — |
| DeepSeek: versi model, harga off-peak (peak = 2×), konteks 1M, keluaran 384K | benar | api-docs.deepseek.com/quick_start/pricing | — |
| Qwen4-35B-A3B: Apache-2.0, dibuat 2026-12-03, lastModified 2026-12-08, effort xhigh/high/low/off, `preserve_thinking`, `enable_thinking`, sampling, tip agentik, "markedly more concise" | benar | HF API + README | — |
| Qwen2.5-0.5B: Apache-2.0, 494.032.768 parameter, snapshot 060db649…; torch 2.16.0+cpu dan transformers 5.27.1 terpasang | benar | HF API; venv | — |
| DeepSeek-R1 v2: 15,6% → 77,9%, 86,7%, 10.400 langkah, 16 sampel, 32.768 → 65.536, 147K GPU-jam = $294K, ±198 jam di 64×8 H800 | benar | arxiv.org/html/2501.12948v2 | — |
| o1: AIME GPT-4o 12%, o1 74% / 83% / 93%; kutipan RL, "faithful and legible", "competitive advantage" | benar | openai.com/index/learning-to-reason-with-llms | — |
| Metadata 32 arXiv ID (judul, tanggal v1, penulis; R1 v2 4 Jan 2026; Coconut v4 23 Agu 2026) | benar | export.arxiv.org API | penulis 5 entri §13 yang kosong ditambahkan |
| Angka abstrak: self-consistency, ToT 4% → 74%, Monkeys 15,9% → 56%, Snell > 4×, Turpin 36%, Chen 2025 (≥ 1%, < 20%), Huginn, TRM 7M/45%/8%, HRM 27M, 2512.11847 ±11 poin, 2511.02886 ±7,8% | benar | abstrak arXiv | — |
| Kojima 17,7% → 78,7% dan 10,4% → 40,7%; Snell "14×"; s1 50% → 57% | benar menurut abstrak yang dikenal; potongan abstrak yang terambil terpotong sebelum angka itu | abstrak arXiv | — |
| Coconut Tabel 1: ProsQA 97,0 / 77,5, GSM8k 34,1 / 42,9, tanpa kurikulum 14,4, ProntoQA 99,8 / 98,8 | benar | arxiv.org/html/2412.06769 (v4) | — |
| Buku Raschka: ISBN 9781633434677, 440 halaman | benar; tanggal terbit tetap belum terverifikasi | manning.com | §15 diperbarui |
| Hitung ulang Python: voting binomial / beta-binomial / campuran + plafon, Wilson, biaya per tugas, loop agen $29,64 / $7,82, g ARC, token perkiraan, kedalaman serial, Game of 24 (simpul, solusi, P_CoT, DFS, beam) | semua cocok (selisih pembulatan ±1e-6 pada k = 5) | `.work/venv` | — |
| Tabel §7.5 vs sidecar `scratchpad_kurva`; contoh few-shot coretan | cocok; aritmetika contoh coretan benar | sidecar | — |
| Tanggal GPT-5.6 dan GPT-6.2 di §6 | tidak terverifikasi ulang | changelog OpenAI | dicatat di daftar belum terverifikasi |

### Fakta lintas modul
- Thinking ditagih sebagai token keluaran oleh OpenAI ("billed as output tokens"), Anthropic ("whether or not the response shows them"; blok giliran lama yang dipertahankan ditagih sebagai input), dan Google ("sum of output tokens and thinking tokens") — dokumentasi resmi, 2026-12-24
- OpenAI `reasoning.effort` nilai mungkin none/minimal/low/medium/high/xhigh/max (subset per model); GPT-6.3 Astra low…max default medium, tanpa mode `pro`; persistent reasoning `reasoning.experimental.persistent.deadline: "24h"` + tool `clock`, tanpa effort — developers.openai.com, 2026-12-24
- OpenAI membuang reasoning item saat pindah keluarga model, turun model, ganti organisasi/pengguna ("safeguards against distillation"); sejak GPT-6.2 juga saat prefix diedit atau `safety_identifier` berubah — developers.openai.com guide reasoning, 2026-12-24
- Anthropic `output_config.effort` low/medium/high/xhigh/max; default medium untuk Opus 5.6, Opus 5.5, Sonnet 5.6, Haiku 5.5, high untuk model lain (mis. Fable 5.2); adaptive thinking selalu aktif di Fable 5.2 (`budget_tokens` dan `disabled` → 400) — platform.claude.com, 2026-12-24
- Anthropic: blok thinking berisi ringkasan atau kosong, "never the raw thinking", plus `signature` terenkripsi; terikat prefix (Fable 5.2/Mythos 5.2: 400 bila prefix berubah), model, dan akun — platform.claude.com, 2026-12-24
- Gemini `thinking_level`: Carbon low/medium/high (default medium); Neon dan Hydrogen low…xhigh (default high); Helium minimal…xhigh (default high) — ai.google.dev/gemini-api/docs/thinking, 2026-12-24
- xAI Grok 4.7 `reasoning_effort` low/medium/high(default)/xhigh, tidak bisa dimatikan; reasoning terenkripsi dikembalikan selalu dan terikat tim — docs.x.ai, 2026-12-24
- DeepSeek API: thinking aktif default dengan effort high; nilai efektif low/high/max; `deepseek-flash` = V4.1-Flash-1214, `deepseek-v4-pro` = V4-Pro-0813; keluaran maks 384K; `deepseek-flash` off-peak $0,15 (miss)/$0,003 (hit)/$0,60 per 1M — api-docs.deepseek.com, 2026-12-24
- Qwen4-35B-A3B: `reasoning_effort` xhigh/high(default)/low/off dan `preserve_thinking` (default aktif); thinking "markedly more concise across all effort levels" — huggingface.co/Qwen/Qwen4-35B-A3B, 2026-12-24
- ARC Prize ARC-AGI-2 per effort: GPT-6 Luna none 0,0% ($0,004/tugas) → max 59,3% ($0,062); GPT-6.3 Astra low 86,3% ($0,299) → max 95,8% ($0,660); Claude Fable 5.2 xhigh 93,8% ($0,983) > max 92,5% ($2,81) (catatan ARC: medium dan xhigh berasal dari checkpoint dengan tuning berbeda dari model rilis); DeepSeek V4.1 Flash none 1,7% → max 80,8% ($0,105) — arcprize.org/results, 2026-12-24
- System card GPT-6.3 Astra §3.4: error yang dilaporkan pengguna terulang 3,4% pada setelan standar tertinggi, 2,1% dengan waktu sampai 24 jam; faktualitas umum 2,5% (24 jam); 1.000 percakapan terpilih — deploymentsafety.openai.com, 2026-12-11
- System card GPT-6.3 Astra: ekstraksi private reasoning dari giliran sebelumnya berhasil pada 1,25% percobaan red-teaming adaptif; CoT-Control 750–1.250 token: 25,1% (Astra) vs 32,4% (GPT-6.2 Astra) di QA, 31,1% vs 16,0% di Hard-Math — deploymentsafety.openai.com, 2026-12-11
- DeepSeek-R1 v2: R1-Zero AIME 2024 pass@1 15,6% → 77,9% (self-consistency 86,7%); 16 sampel per soal, 10.400 langkah; biaya RL 147K GPU-jam H800 = $294K (asumsi $2/jam) — arXiv 2501.12948v2, 2026-12-24
- o1 (12 Sep 2024): AIME 2024 GPT-4o 12%, o1 pass@1 74%, konsensus 64 sampel 83%, re-ranking 1.000 sampel 93% — openai.com/index/learning-to-reason-with-llms, 2026-12-24
- Qwen2.5-0.5B (Apache-2.0, 494.032.768 parameter, 24 layer) tidak bisa dimuat fp32 di bawah batas proses 3 GB mesin riset; pemuat "bobot bf16, hitung fp32" berjalan — [mesin], 2026-12-24
- Video lolos yt-verify untuk M25: 7xTGNNLPyMI, EWvNQjAaOHw, ebnX5Ur1hBk (embeddable false), tEzs3VHyBDM, bAWV_yrqx4w — tools/yt-verify.mjs, 2026-12-24
