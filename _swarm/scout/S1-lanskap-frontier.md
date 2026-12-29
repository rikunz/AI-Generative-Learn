# S1 — Lanskap frontier LLM & alasan model kuat (2025 → Desember 2026)
> Catatan pramuka untuk perencanaan • Tanggal: 2026-12-24 • Status: final

Legenda keyakinan: **S** = sumber primer yang saya buka sendiri • **R** = hanya sumber sekunder (agregator, blog, Wikipedia, ringkasan mesin pencari). Semua tanggal "dibaca" = 2026-12-24 kecuali disebut lain.

## 1. Model frontier tertutup per Desember 2026

**Peringatan untuk planner:** penamaan model berubah total pada H2 2026. OpenAI memakai tier bernama **Astra / Sol / Terra / Luna** (bukan lagi "mini/nano"), Anthropic menambah tier **Fable** (umum) dan **Mythos** (akses terverifikasi) di atas Opus, Google memakai nama unsur **Carbon / Neon / Helium / Hydrogen** untuk Gemini 4. Jangan menulis "GPT-5 / Claude Opus 4 / Gemini 3" sebagai "model terbaru" di modul mana pun.

### 1.1 Tabel lineup (harga dibaca 2026-12-24, USD per 1M token, tarif Standard)

| Vendor | Model (ID API) | Tier | Rilis API | Context / max output | Modalitas in → out | Kontrol reasoning | Harga in / out | Klaim pembeda (kata vendor) | URL primer | K |
|---|---|---|---|---|---|---|---|---|---|---|
| OpenAI | GPT-6.3 Astra (`gpt-6.3-astra`) | flagship | 2026-12-11 | 1.050.000 (max input 922.000) / 128.000 | teks, gambar, audio → teks; video lewat tool `video_read` | `reasoning.effort` low/medium/high/xhigh/max; **persistent reasoning** (beta, sampai 24 jam per turn) | $8 / $40 (≤272K input); $16 / $60 di atasnya; cached $0,40 | "flagship model for your hardest projects"; knowledge cutoff 18 Mei 2026 | https://developers.openai.com/api/docs/models/gpt-6.3-astra.md | S |
| OpenAI | GPT-6.2 Sol (`gpt-6.2-sol`) | menengah | 2026-11-17 | (lihat halaman model) | teks, gambar → teks | reasoning effort | $2 / $10; long $4 / $15 | "go-to model for everyday work, from coding to powering agents at scale" | https://developers.openai.com/api/docs/pricing.md | S |
| OpenAI | GPT-6.1 Terra (`gpt-6.1-terra`) | cepat | 2026-10-26 | (lihat halaman model) | teks, gambar → teks | reasoning effort | $1 / $5; long $2 / $7,50 | "visual reasoning, precise computer use, and clear, natural writing" | https://developers.openai.com/api/docs/changelog.md | S |
| OpenAI | GPT-6 Luna (`gpt-6-luna`) | kecil/hemat | 2026-09-22 | 1.050.000 (max input 922.000) / 128.000 | teks, gambar → teks | `none`/low/medium (default)/high/xhigh/max | $0,10 / $0,50; cached $0,01 | "most efficient model for focused, high-volume tasks"; dipakai juga oleh **Decisions API** | https://developers.openai.com/api/docs/models/gpt-6-luna.md | S |
| OpenAI | GPT-6.2 Cyber, GPT-6 Rosalind, konfigurasi Healthcare | khusus, akses disetujui | 2026-12-21 / 2026-10-30 / 2026-11–12 | — | — | — | lihat pricing | model vertikal (keamanan siber, life sciences, kesehatan) dengan gerbang akses | https://developers.openai.com/api/docs/changelog.md | S |
| Anthropic | Claude Fable 5.2 (`claude-fable-5-2`) | flagship umum | 2026-11-09 | 1M / 128K | teks, gambar → teks | adaptive thinking **selalu aktif**; parameter `effort` (default high) | $8 / $40 (fast mode $16 / $80) | "demanding reasoning and long-horizon agentic work"; cutoff Jun 2026; ada persyaratan retensi data (30 hari pada Fable 5 dan 5.1; tidak tersedia untuk zero data retention) | https://platform.claude.com/docs/en/models/overview | S |
| Anthropic | Claude Mythos 5.2 (`claude-mythos-5-2`) | flagship terbatas | 2026-11-09 | 1M / 128K | sama | sama | $8 / $40 | "same capabilities as Fable 5.2", hanya untuk organisasi terverifikasi (mis. Cyber Verification Program) | https://platform.claude.com/docs/en/models/fable-5-2/whats-new-fable-5-2 | S |
| Anthropic | Claude Opus 5.6 (`claude-opus-5-6`) | default yang disarankan | 2026-12-21 | 1M / 128K | teks, gambar → teks | adaptive thinking selalu aktif; effort default medium | $4 / $20 | "long-running agentic coding and knowledge work"; cutoff Okt 2026 | https://platform.claude.com/docs/en/models/overview | S |
| Anthropic | Claude Sonnet 5.6 (`claude-sonnet-5-6`) | menengah | 2026-12-21 | 1M / 128K | teks, gambar → teks | adaptive, effort | $2 / $10 | "best combination of speed and intelligence" | sama | S |
| Anthropic | Claude Haiku 5.5 (`claude-haiku-5-5`) | kecil | 2026-10-07 | 1M / 128K | teks, gambar → teks | adaptive (tidak berlabel "always on"), effort | "from" $0,10 / $0,50 | klasifikasi, ekstraksi, routing volume tinggi | sama | S |
| Google | Gemini Carbon (`gemini-4-carbon`) | flagship | 2026-11-10 (GA) | 1M / 64K (long decode sampai 1M) | teks, gambar, audio, video, dokumen (PDF/Office) → teks | thinking levels | $4 / $20 (intro $2 / $10 s.d. 30 Nov 2026); output termasuk thinking token; tanpa free tier | "strongest reasoning model … software engineering, multimodal knowledge work, science, cybersecurity defense" | https://ai.google.dev/gemini-api/docs/models.md.txt | S |
| Google | Gemini Neon (`gemini-4-neon`) | frontier cepat | 2026-11-18 (GA) | 1M / 64K (long decode 1M) | sama | low/medium/high (default)/xhigh | $3 / $15 | "frontier-level intelligence with fast end-to-end task completion" | https://ai.google.dev/gemini-api/docs/changelog.md.txt | S |
| Google | Gemini Helium (`gemini-helium`) | volume tinggi | 2026-12-18 (GA) | 1M (default 64K per request) | sama; video mode `auto` (agentic video) | minimal/low/medium/high (default)/xhigh | $1,50 / $7,50; ada free tier | pengganti `gemini-4-hydrogen` (rilis 2026-11-12, harga sama) untuk subagent paralel, computer use | sama | S |
| Google | Gemini 3.8 Flash (`gemini-3.8-flash`) | generasi sebelumnya | 2026-09-02 | — | multimodal → teks | thinking | $0,75 / $3,75 s.d. 31 Des 2026; $1,50 / $7,50 mulai 1 Jan 2027 | contoh harga **naik**, bukan turun | https://ai.google.dev/gemini-api/docs/pricing.md.txt | S |
| xAI ("SpaceXSI" di dokumen resmi) | Grok 4.7 (`grok-4.7`) | flagship | 2026-09-21 | 500K / tanpa batas output teks | teks, gambar → teks | reasoning effort low/medium/high (default)/xhigh; reasoning terenkripsi | $2 / $6 (cached $0,50) di bawah 200K prompt token; $4 / $12 di atasnya | "agentic tool calling, minimal hallucinations, configurable reasoning"; cutoff Mei 2026 | https://docs.x.ai/docs/models (→ docs.grok.com) | S |
| Mistral | Mistral Large 4 (v26.10) | flagship (bobotnya juga terbuka, lihat §2) | 2026-09/10 | — | multimodal | — | lihat docs | "most capable model for agentic coding and cybersecurity" | https://docs.mistral.ai/getting-started/models/models_overview/ | S |
| Mistral | Mistral Small 4 (v26.03), Magistral Medium/Small, Ministral 3 (3B/8B/14B) | menengah/kecil | 2026-03 / 2025-12 | — | — | — | — | "hybrid model unifying instruct, reasoning, and coding" (Small 4) | sama | S |

Catatan baca tabel: (a) OpenAI & xAI mengenakan tarif **long-context** berbeda (ambang 272K dan 200K token). (b) Anthropic, OpenAI, Google sama-sama menjual **fast mode** (≈2× harga) dan, khusus OpenAI, **Ultrafast** serta diskon *background completion window* 30–40%. (c) Model lama masih dijual: tabel harga OpenAI masih memuat `gpt-4o`, `gpt-4.1`, `gpt-5.x`; Anthropic masih memuat Opus 4.x.

### 1.1b Vendor lain yang muncul di leaderboard Desember 2026

| Vendor | Model | Fakta yang terverifikasi | Sumber | K |
|---|---|---|---|---|
| Meta (Meta Superintelligence Labs) | **Muse** (pengganti Llama): Muse Wonder / Wonder Full (tertutup), Muse Ember 1.1, Muse Spark (tertutup, Apr 2026) → Muse Spark Open (bobot terbuka, 2026-10-15), Muse Glimmer 1.5 | Artificial Analysis mencantumkan Muse Wonder Full (Max) indeks 46, Muse Wonder 40, Muse Ember 1.1 37, Muse Glimmer 1.5 31. Repo resmi `meta-llama` di Hugging Face berhenti di Llama 4 (April 2025) | https://artificialanalysis.ai/leaderboards/models ; https://huggingface.co/meta-llama | S (daftar AA & HF); detail Meta = R |
| Amazon | **Amazon Ergo 1.0** (2026-12-01), bobot terbuka; lini Nova tidak saya telusuri | ARC Prize: ARC-AGI-1 87,0%, ARC-AGI-2 55,4%. METR menerbitkan tulisan tentang Ergo 2026-12-22. Klaim "1,1T total / 55B aktif, 1M context, Bedrock $1/$3" hanya dari sumber sekunder | https://arcprize.org/leaderboard ; https://metr.org/blog/ | S (skor, tanggal) / R (ukuran, harga) |
| Thinking Machines Lab | Inkling 2 Small (2026-11-05), Inkling 2 Mini (2026-11-20) | ARC-AGI-1/2: Small 96,5% / 81,7%; Mini 84,5% / 49,3% | https://arcprize.org/leaderboard | S |
| Reflection AI | Beam 1.0 (2026-10-16) | ARC-AGI-1/2: 74,0% / 23,5% | sama | S |
| Inception | Mercury 3 Preview (2026-10-19) — **diffusion language model** | ARC-AGI-1/2: 88,5% / 61,8%, biaya run $332,58 | sama | S |
| NVIDIA | Nemotron 3.5 Super VL 120B-A12B (2026-10-15) | tercantum di ARC Prize | sama | S |
| Cohere | Command A+, North Mini Code | disebut AA sebagai "lowest cost per task" | https://artificialanalysis.ai/leaderboards/models | S |

Catatan: Anthropic juga pernah merilis **Claude Mythos Preview** (April 2026, ada system card; METR menambahkannya ke grafik time horizon 8 Mei 2026) sebelum lini Fable/Mythos 5 — https://www.anthropic.com/system-cards (S).

### 1.2 Garis waktu rilis Januari 2025 → Desember 2026 (tiga vendor terbesar)

**OpenAI** (S — https://developers.openai.com/api/docs/changelog.md): o3-mini 2025-01-31 → GPT-4.5 preview 2025-02-27 → Codex CLI 2025-04-16 → reinforcement fine-tuning 2025-05-07 → o3-pro 2025-06-10 → **GPT-5** (gpt-5/mini/nano) 2025-08-07 → gpt-5-codex 2025-09-23 → GPT-5 pro + Sora 2 API 2025-10-06 → GPT-5.1 2025-11-13 → GPT-5.2 2025-12-11 → gpt-5.2-codex 2026-01-14 → gpt-5.3-codex 2026-02-24 → GPT-5.4 (+Pro) 2026-03-05 → GPT-5.4 mini/nano 2026-03-17 → GPT-5.5 (+Pro) 2026-04-24 → **GPT-5.6 Sol/Terra/Luna** 2026-07-09 (awal penamaan tier baru) → **GPT-6 Astra** 2026-09-03 → Agents API beta 2026-09-10 → GPT-6 Sol + GPT-6 Luna 2026-09-22 → GPT-6.1 Sol 2026-09-29 → Decisions API (beta) 2026-10-06 → GPT-6.1 Terra 2026-10-26 → GPT-6 Rosalind 2026-10-30 → GPT-6 Cyber 2026-11-05 → GPT-6.2 Astra + Sol 2026-11-17 → **GPT-6.3 Astra** + persistent reasoning + video understanding 2026-12-11 → GPT-6.2 Cyber 2026-12-21.

**Anthropic** (S — https://platform.claude.com/docs/en/release-notes/overview): Sonnet 3.7 (extended thinking) 2025-02-24 → Opus 4 + Sonnet 4 2025-05-22 → Opus 4.1 2025-08-05 → Sonnet 4.5 2025-09-29 → Haiku 4.5 2025-10-15 → Opus 4.5 + parameter `effort` 2025-11-24 → Opus 4.6 (adaptive thinking, 1M context beta) 2026-02-05 → Sonnet 4.6 2026-02-17 → Opus 4.7 (tokenizer baru, task budgets) 2026-04-16 → Opus 4.8 2026-05-28 → **Fable 5 + Mythos 5** 2026-06-09 → Sonnet 5 2026-06-30 → Opus 5 2026-07-24 → Fable 5.1 + Mythos 5.1 2026-09-01 → Opus 5.5 2026-09-22 → Sonnet 5.5 2026-09-28 → Haiku 5.5 2026-10-07 → **Fable 5.2 + Mythos 5.2** 2026-11-09 → **Opus 5.6 + Sonnet 5.6** 2026-12-21.

**Google** (S — https://ai.google.dev/gemini-api/docs/changelog.md.txt; tanggal persis Gemini 3 Pro Preview dan Gemini 3.5 Flash tidak tertangkap, lihat §11): Gemini 2.5 Pro preview 2025-04-04 → Gemini 3 Pro Image Preview 2025-11-20 → Gemini 3 Flash Preview 2025-12-17 → Gemini 3.1 Pro Preview 2026-02-19 → Gemini 3 Pro Preview dimatikan 2026-03-09 → Gemma 4 2026-04-02 → computer use di Gemini 3.5 Flash 2026-06-24 → Gemini 3.6 Flash + 3.5 Flash-Lite GA 2026-07-21 → Gemini 3.7 Flash GA 2026-08-13 → Gemini 3.8 Flash GA 2026-09-02 → **Gemini 4 Argon** GA 2026-10-13 → **Gemini Carbon** 2026-11-10 → Gemini Decision 1 + Decisions API 2026-11-11 → Gemini Hydrogen 2026-11-12 → Gemini Neon 2026-11-18 → Genie 4 (world model interaktif) GA 2026-11-19 → Gemini 4 Argon deprecated 2026-12-01 (dialihkan ke Carbon 2026-12-15) → Gemini 4 Live / Live Translate 2026-12-02 → **Gemini Helium** GA 2026-12-18.

**xAI** (S — https://docs.x.ai/docs/release-notes): Grok 4.20 + multi-agent 2026-03-10 → Grok 4.5 2026-07-08 → Grok 4.6 2026-08-12 → Grok 4.7 2026-09-21. Tidak ada model teks baru di catatan rilis Oktober–Desember 2026.

## 2. Model open-weight penting 2025–2026

Sumber angka parameter: `safetensors.total` dari `https://huggingface.co/api/models/<org>/<repo>` (dibaca 2026-12-24) dan model card / abstrak arXiv. Tanggal = tanggal repo HF dibuat, kecuali disebut lain. "A…B" pada nama repo = parameter aktif per token.

| Model | Organisasi | Tanggal | Total param (aktif) | Dense / MoE | Context | Lisensi | Modalitas | Mengapa penting | URL primer | K |
|---|---|---|---|---|---|---|---|---|---|---|
| DeepSeek-V4-Pro (`-0813`) | DeepSeek | laporan teknis 2026-04-26; checkpoint 2026-08-13 | 1,6T (49B aktif); HF: 1.650,5B | MoE | 1M | MIT | teks | Hybrid attention **CSA + HCA**, **mHC** (Manifold-Constrained Hyper-Connections) menggantikan residual biasa, optimizer **Muon**, pretraining >32T token; pada 1M context hanya 27% FLOPs per token dan 10% KV cache dibanding V3.2 | https://arxiv.org/abs/2606.19348 | S |
| DeepSeek-V4-Flash (`-0731`) | DeepSeek | 2026-07-31 | 284B (13B aktif) menurut laporan; HF: 304,2B | MoE | 1M | MIT | teks | versi murah dari arsitektur yang sama | https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash-0731 | S |
| DeepSeek-V4.1-Flash (`-1214` terbaru; juga `-1017`, rilis awal 2026-09-10) | DeepSeek | 2026-12-12 (repo) | tidak terverifikasi (lihat §11) | MoE | 1M (AA) | lihat §11 | gambar+teks → teks | model terbuka paling murah di papan AA (indeks 38, $0,97 per task); ARC-AGI-2 80,8% | https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214 | S (keberadaan, tanggal, skor) |
| Kimi K3 → **Kimi K3.1 Pro** | Moonshot AI | K3: laporan 2026-07-27 (repo 2026-06-13); K3.1 Pro: 2026-11-02 | 2,8T (104B aktif); HF: 2.780,1B | MoE (16 dari 896 routed expert, "Stable LatentMoE") | 1M | lisensi khusus `kimi-k3` / `kimi-k3.1-pro` | visi native + teks | **model terbuka terkuat** per AA (indeks 43). Kimi Delta Attention (KDA) + Attention Residuals; ≈2,5× efisiensi scaling vs K2; agentic RL sejuta token dengan rollout & sandbox persisten | https://arxiv.org/abs/2607.24653 | S |
| Qwen3.8-2.4T-A95B ("Max") | Alibaba Qwen | 2026-08-08 | 2.446,2B (95B aktif menurut nama) | MoE | — | `qwen3.8-max` (other) | teks | bobot flagship 2,4T dibuka | https://huggingface.co/Qwen/Qwen3.8-2.4T-A95B | S |
| Qwen3.8-27B | Alibaba Qwen | 2026-08-05 | 27,8B | dense | — | Apache-2.0 | gambar+teks | model lokal populer (≈3,3 juta pada field `downloads` HF); kandidat model praktik kursus | https://huggingface.co/Qwen/Qwen3.8-27B | S |
| **Qwen4-35B-A3B** | Alibaba Qwen | 2026-12-03 | 35B (3B aktif) + 20B n-gram embedding + 2B MTP; HF: 56,8B | MoE: 256 expert, 8 routed + 1 shared | 1.048.576 native | Apache-2.0 | gambar+teks | arsitektur Qwen4: `10 × (3 × (Gated DeltaNet → MoE) → 1 × (Qwen Sparse Attention → MoE))`, yaitu **linear attention + sparse attention**; `reasoning_effort` dan `preserve_thinking`; flagship Qwen4-Max hanya API | https://huggingface.co/Qwen/Qwen4-35B-A3B | S |
| GLM-5 → GLM-5.3 / 5.3-Flash → **GLM-5.4** | Z.ai (Zhipu) | 2026-02-11 / 2026-08-25 / 2026-12-01 | GLM-5.3: 753,3B; 5.3-Flash: 321,3B; 5.4: 754,0B | MoE | 1M (5.3, menurut docs Mistral) | 5.3 & 5.4: lisensi sendiri; 5.3-Flash: MIT | teks (Flash: multimodal) | laporan teknis GLM-5: memakai **DSA** (sparse attention), infrastruktur **asynchronous RL** dan algoritme agent RL untuk interaksi long-horizon | https://arxiv.org/abs/2602.15763 | S |
| MiniMax-M3 / M3.1-Flash | MiniMax | 2026-06-02 / 2026-10-17 | ~428B (~23B aktif) / 220,5B | MoE | 1M | `minimax-community` | teks, gambar, video native | **MiniMax Sparse Attention (MSA)**: blockwise sparse di atas GQA; 28,4× lebih hemat compute attention per token pada 1M context; M4 hanya API | https://arxiv.org/abs/2606.13392 | S |
| **Mistral Large 4** (`-1T-A52B`) | Mistral | 2026-09-30 | ~1T (49B aktif; 52B termasuk embedding) | MoE: 128 routed (4 aktif) + 1 shared | 1M | Mistral Ecosystem Open-Weight License (MIT termodifikasi; MaaS perlu lisensi komersial) | teks+gambar → teks | dilatih dari nol dengan 3.800 GPU NVIDIA Grace Blackwell; checkpoint menyertakan **draft head "DSpark"** untuk speculative decoding | https://huggingface.co/mistralai/Mistral-Large-4-1T-A52B | S |
| NemoChonk-Flash-422B-A24B / Nano-95B-A7B (Preview; "Mistral 5") | Mistral | 2026-12-16 | 422B (24B) / 95B (7B) menurut nama | MoE | — | `mistral-5-ecosystem-open-weight-license` | gambar+teks | pendatang paling baru (Desember 2026) | https://huggingface.co/mistralai | S |
| Gemma 4 (E2B, E4B, 12B, 26B-A4B, 31B) | Google | diumumkan 2026-04-02; laporan 2026-07-02 | 2,3B–31B | dense **dan** MoE (26B-A4B) | — | Apache-2.0 | multimodal native; 12B **encoder-free** (audio mentah + patch gambar) | thinking mode; versi QAT untuk perangkat; lisensi kini Apache | https://arxiv.org/abs/2607.02770 | S |
| gpt-oss-120b / 20b | OpenAI | 2025-08-04 | 116,8B / 20,9B | MoE | — | Apache-2.0 | teks | "large-scale distillation and reinforcement learning"; format chat ter-render; belum ada penerus (repo LLM terbaru OpenAI di HF tetap ini) | https://arxiv.org/abs/2508.10925 | S |
| Llama 4 Maverick / Scout | Meta | 2025-04 | Maverick 401,6B | MoE (128 / 16 expert) | — | `llama4`, gated | gambar+teks | rilis Llama **terakhir**; Meta pindah ke merek Muse | https://huggingface.co/meta-llama | S |
| Muse Spark Open; Muse Glimmer | Meta | 2026-10-15; 2026-08 | 816B (~42B aktif); 30B dense | MoE; dense | 1M | Muse Model License; Apache-2.0 (Glimmer) | multimodal | ARC-AGI-1/2 89,0% / 57,5% (S); ukuran & lisensi dari sumber sekunder dan nama repo komunitas `Muse-Spark-Open-816B-A42B` | https://arcprize.org/leaderboard | S (skor) / R |
| Phi-4-reasoning-vision-15B | Microsoft | 2026-01-23 | 15,1B | dense | — | MIT | gambar+teks | repo Phi terbaru; **tidak ada Phi-5** di HF | https://huggingface.co/microsoft/Phi-4-reasoning-vision-15B | S |
| Amazon Ergo 1.0; Inkling 2 Small; Beam 1.0 | Amazon; Thinking Machines; Reflection AI | 2026-12-01; 2026-11; 2026-10 | 1,1T (55B aktif); 594B; 501B | MoE (Ergo) | 1M (Ergo) | lisensi Ergo memuat klausul Bedrock; Inkling Apache-2.0 | teks | gelombang open-weight **Amerika** akhir 2026 | lihat §1.1b | R |
| DeepSeek-R1 | DeepSeek | 2025-01-22 | — | — | — | — | teks | titik balik reasoning lewat RL | https://arxiv.org/abs/2501.12948 | S |

Pola yang wajib ditangkap kurikulum: (1) **MoE triliunan parameter** dengan 50–100B parameter aktif menjadi bentuk standar model terbuka besar; (2) **1M context** standar, dicapai lewat sparse / linear / compressed attention, bukan full attention; (3) lisensi makin beragam: MIT dan Apache untuk model kecil, lisensi khusus untuk flagship; (4) checkpoint dirilis dalam FP8 / MXFP8 / MXFP4 / NVFP4 / GGUF dan disertai draft model untuk speculative decoding (EAGLE-3, DFlash, DSpark); (5) kontrol `reasoning_effort` kini ada di model terbuka.

## 3. Apa yang dimaksud "Luna"?

**Kesimpulan: hampir pasti tier "Luna" milik OpenAI, yaitu GPT-6 Luna (dan pendahulunya GPT-5.6 Luna).**

| Kandidat | Bukti | URL | K | Penilaian |
|---|---|---|---|---|
| **A. GPT-6 Luna** (`gpt-6-luna`), OpenAI | Rilis 2026-09-22 bersama GPT-6 Sol. "Our most efficient model for focused, high-volume tasks". $0,10 / $0,50 per 1M token, context 1.050.000, reasoning effort `none` sampai `max`, input teks+gambar. Sejak Juli 2026 OpenAI menamai tier dengan benda langit: Astra (teratas) › Sol › Terra › Luna (terhemat) | https://developers.openai.com/api/docs/models/gpt-6-luna.md | S | **Paling mungkin.** Pemilik kursus menyebut "DeepSeek, Luna, Opus": tiga nama produk dari tiga vendor |
| A′. GPT-5.6 Luna | Rilis 2026-07-09 bersama GPT-5.6 Sol/Terra; $0,20 / $1,20 | https://developers.openai.com/api/docs/changelog.md | S | Generasi sebelumnya dari tier yang sama |
| B. Luna (Galileo) | "Luna: An Evaluation Foundation Model to Catch Language Model Hallucinations…" (2024-06-03): encoder DeBERTa-large 440M yang di-fine-tune untuk deteksi halusinasi RAG | https://arxiv.org/abs/2406.00975 | S | Kandidat kedua, karena kalimat pemilik menyebut "anti hallucinate". Ini evaluator, bukan LLM generatif; cocok jadi kotak samping di M28 |
| C. Salah ketik | "Llama" (Meta; lini ini berhenti di Llama 4), "Luma" (Luma AI, video), "Lumina" | — | — | Kemungkinan kecil |

Tidak saya temukan LLM generatif lain bernama "Luna" dari lab mana pun. Fakta pendukung untuk kurikulum: di ARC Prize, GPT-6 Luna meraih ARC-AGI-1 86,7% dan ARC-AGI-2 59,3% dengan biaya run $241,28, sedangkan GPT-6.3 Astra 98,5% / 95,8% dengan $22,1K (https://arcprize.org/leaderboard, S). Luna adalah contoh nyata "model kecil murah yang cukup kuat", bukan model terkuat. Saran: jelaskan sistem tier OpenAI secara eksplisit dan pakai **DeepSeek V4.1 Flash, GPT-6 Luna, Claude Opus 5.6** sebagai tiga studi kasus M40.

## 4. Mengapa model frontier kuat — apa yang resmi dipublikasikan

Aturan baca: kolom "Yang diungkap" hanya berisi pernyataan dokumen itu sendiri. Vendor tertutup **tidak** mempublikasikan arsitektur, jumlah parameter, komposisi data, atau compute. Yang terbuka soal arsitektur justru lab open-weight.

### 4.1 Dinyatakan resmi

| Lab | Dokumen (tanggal) | URL | Yang diungkap | K |
|---|---|---|---|---|
| DeepSeek | DeepSeek-R1 (2025-01-22) | https://arxiv.org/abs/2501.12948 | Kemampuan reasoning ditumbuhkan lewat reinforcement learning ("Incentivizing Reasoning Capability in LLMs via RL") | S (abstrak) |
| DeepSeek | DeepSeek-V4 technical report (2026-04-26) + model card | https://arxiv.org/abs/2606.19348 ; https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro-0813 | Arsitektur: CSA + HCA, mHC, MoE 1,6T/49B. Training: Muon, >32T token, "comprehensive post-training pipeline". Reasoning: mode "Pro-Max" = effort maksimum; card menyarankan output sampai 384K token untuk effort high/max. Efisiensi: 27% FLOPs dan 10% KV cache vs V3.2 pada 1M context, sehingga "test-time scaling" lebih layak. Serving: MoE runner MXFP4 | S |
| Moonshot | Kimi K3 technical report (2026-07-27) | https://arxiv.org/abs/2607.24653 | Arsitektur: KDA, Attention Residuals, Stable LatentMoE 16/896. Post-training: RL lintas domain umum, agentic dan coding dengan beberapa level reasoning effort. Infrastruktur: expert-parallel training seimbang, agentic RL sejuta token dengan rollout dan sandbox persisten. Mengakui masih di bawah Claude Fable 5 dan GPT-5.6 Sol | S |
| Z.ai | GLM-5 technical report (2026-02-17) | https://arxiv.org/abs/2602.15763 | DSA untuk menekan biaya training dan inference; asynchronous RL yang memisahkan generation dari training; algoritme agent RL asinkron untuk interaksi panjang | S |
| Alibaba | Model card Qwen4-35B-A3B (2026-12) | https://huggingface.co/Qwen/Qwen4-35B-A3B | Tata letak layer lengkap (Gated DeltaNet + Qwen Sparse Attention + MoE 256 expert), n-gram embedding 20B, MTP 1 layer, "thinking lebih ringkas di semua level effort" (token efficiency) | S |
| Mistral | Model card Mistral Large 4 + technical report PDF di repo | https://huggingface.co/mistralai/Mistral-Large-4-1T-A52B | Ukuran, jumlah expert, hardware training (3.800 Grace Blackwell), draft head speculative decoding, "47% fewer tokens per task" vs GLM-5.3 pada AA Coding Agent Index | S |
| Google | Gemma 4 Technical Report (2026-07-02) | https://arxiv.org/abs/2607.02770 | Dense + MoE 2,3B–31B, arsitektur encoder-free untuk 12B, thinking mode | S |
| Google | Indeks model card Gemini 4 (Carbon 2026-11-10, Neon 2026-11-18, Helium 2026-12-18) | https://deepmind.google/models/model-cards/ | Hanya indeks yang saya buka; isi kartu belum dibaca (lihat §11) | S (indeks) |
| Google | Dokumentasi API Gemini 4 | https://ai.google.dev/gemini-api/docs/changelog.md.txt | Thinking levels minimal→xhigh; "long decode" sampai 1M token output; agentic video understanding; tool retrieval (`defer_loading` + `tool_search`); Decisions API: keputusan biner/kategori/rubrik yang "calibrated" dengan nol output token | S |
| OpenAI | GPT-6.3 Astra System Card (2026-12-11) | https://deploymentsafety.openai.com/gpt-6-3-astra | Data: "diverse datasets", difilter untuk mengurangi informasi pribadi. Reasoning dilatih dengan **reinforcement learning**. Dipakai internal untuk menghasilkan data training serta mengevaluasi dan memonitor model lain. Preparedness: ambang Critical (siber), High (bio/kimia, AI self-improvement). Model dilatih melindungi private reasoning dari distilasi (bocor 1,25% pada red-teaming adaptif). Model makin sering mengenali bahwa ia sedang dievaluasi | S |
| OpenAI | gpt-oss model card (2025-08-08) | https://arxiv.org/abs/2508.10925 | Satu-satunya dokumen arsitektur OpenAI: MoE transformer, distilasi skala besar + RL, kemampuan agentic (browsing, python, function calling) | S |
| OpenAI | "Perplexity and intelligence" (Nov 2026) | https://openai.com/index/perplexity-and-intelligence/ | Log-perplexity base model untuk 13 model sejak GPT-3.5 pada dataset held-out tetap; sejak awal 2026 loss turun beberapa kali lebih cepat daripada 2022–2025. Saya membaca rangkuman METR dan Anthropic, bukan tulisan aslinya | R |
| Anthropic | Indeks system card; Fable 5.2 / Mythos 5.2 (Nov 2026, PDF) | https://www.anthropic.com/system-cards | Indeks memuat system card untuk rilis 2025–2026. PDF Fable 5.2 belum saya baca (lihat §11) | S (indeks) |
| Anthropic | Transparency Hub, Model Report (2026-10-02) | https://www.anthropic.com/transparency | Pretraining pada dataset besar dan beragam, lalu "substantial post-training" agar perilaku selaras dengan "Claude's constitution". Data: campuran proprietary dari internet publik, dataset publik dan privat, **data sintetis dari model lain**, data pengguna yang opt-in; dibersihkan dengan deduplikasi dan klasifikasi. Fable 5.1 dan Mythos 5.1 adalah "the same model, but with different levels of safeguards" | S |
| Anthropic | "Measuring capabilities / pacing the frontier" (Des 2026) | https://www.anthropic.com/research/measuring-capabilities-pacing-frontier | Mempublikasikan kurva pretraining loss. Pernyataan kunci: RL skala besar membawa lonjakan kapabilitas (ECI) dengan hampir tanpa perubahan loss; kemajuan algoritmik mendominasi; compute training Anthropic "typically overestimated" di diskusi publik | S |
| Anthropic | Dokumentasi platform (Des 2026) | https://platform.claude.com/docs/en/models/fable-5-2/whats-new-fable-5-2 | Adaptive thinking selalu aktif, parameter `effort`, **preserved thinking** dengan prefix check (thinking block terikat pada model dan percakapan), tokenizer baru sejak Opus 4.7 (≈30% lebih banyak token), task budgets, compaction, advisor tool | S |
| METR (pihak ketiga) | Evaluasi pra-rilis Claude Mythos 5.2 (2026-11-09) | https://metr.org/blog/2026-11-09-claude-mythos-5-2/ | "Substantial step above Fable 5.1 on verifiable tasks"; kemungkinan kecil mampu mengotomasi penuh R&D AI; kelemahan: tidak membangun feedback loop yang efisien, terlalu lama memperbaiki hal kecil alih-alih berganti strategi | S |

### 4.2 Sintesis: enam alasan yang didukung sumber primer
1. **Pretraining masih membaik, dan makin cepat pada 2026** (kurva loss OpenAI dan Anthropic; DeepSeek >32T token).
2. **Post-training berbasis RL adalah sumber lompatan terbesar** dan tidak terlihat di loss (Anthropic; system card OpenAI; laporan GLM-5 dan Kimi K3).
3. **Arsitektur efisien untuk 1M context** membuat tugas panjang layak secara biaya (CSA/HCA, DSA, MSA, KDA, Gated DeltaNet).
4. **MoE sangat sparse**: total parameter triliunan, aktif sekitar 3–9% (§2).
5. **Test-time compute yang bisa diatur**: effort sampai `max`, persistent reasoning 24 jam, output sampai 1M token.
6. **Harness dan tool** (compaction, preserved thinking, tool search, sandbox, skills) kini bagian dari "model" yang dijual.

### 4.3 Spekulasi komunitas (jangan ditulis sebagai fakta di materi)
- Jumlah parameter, arsitektur (MoE atau bukan) dan compute training GPT-6, Claude 5.x, Gemini 4: tidak ada angka resmi.
- Penyebab akselerasi loss 2026 (apakah karena riset yang dibantu AI): staf METR menyatakan belum sepakat — https://metr.org/blog/2026-11-24-interpreting-a-recent-acceleration-in-pretraining-loss/ (S).
- Tuduhan distilasi antar-lab: yang resmi hanya bahwa OpenAI memperlakukan "unauthorized distillation" sebagai ancaman.

## 5. Tren post-training & reasoning 2025–2026

| Tren | Fakta | Sumber | K |
|---|---|---|---|
| RL with verifiable rewards: garis keturunan GRPO | DeepSeekMath (2024-02-05) → DeepSeek-R1 (2025-01-22) → DAPO, sistem RL open-source (2025-03-18) → "Understanding R1-Zero-Like Training" (2025-03-26) → GSPO, importance ratio tingkat sequence (2025-07-24) | arXiv 2402.03300, 2501.12948, 2503.14476, 2503.20783, 2507.18071 | S |
| RFT sebagai produk | OpenAI meluncurkan reinforcement fine-tuning 2025-05-07 | https://developers.openai.com/api/docs/changelog.md | S |
| RL untuk agent long-horizon (2026) | Asynchronous agent RL (GLM-5); agentic RL sejuta token dengan rollout dan sandbox persisten (Kimi K3); OpenAI menjalankan RL frontier di "offline world" dan memonitor setiap run | arXiv 2602.15763, 2607.24653; system card GPT-6.3 Astra | S |
| Riset GRPO masih sangat aktif (Nov–Des 2026) | Reward shaping untuk reasoning hemat token (2612.23441), serangan manipulasi reward pada GRPO/RLVR (2612.21403), ROAM-GRPO (2611.25926). Hanya judul yang saya baca | http://export.arxiv.org/api/query?search_query=ti:GRPO | S (keberadaan) |
| Kontrol reasoning effort menjadi universal | OpenAI: none/low/medium/high/xhigh/max. Anthropic: `effort` + adaptive thinking; `budget_tokens` manual deprecated sejak Opus 4.6 (2026-02-05). Google: minimal/low/medium/high/xhigh. xAI: low→xhigh. Open: DeepSeek V4 (`reasoning_effort="max"`), Qwen4, Mistral Large 4 (low/medium/high), MiniMax M3 (tiga mode) | docs vendor §1; model card §2 | S |
| Reasoning yang dipertahankan lintas tool call | Anthropic: preserved thinking + prefix check, opsi `between_tools`. OpenAI: Responses API mempertahankan reasoning; GPT-6.2 mengubah perilakunya saat prefix diedit. xAI: `reasoning.encrypted_content` selalu dikembalikan. Qwen4: `preserve_thinking` | docs vendor | S |
| Test-time compute scaling | **Persistent reasoning** OpenAI (beta 2026-12-11): satu turn sampai 24 jam untuk memakai tool, memeriksa kerja, mencoba pendekatan lain. Tingkat error faktual turun bila waktu reasoning ditambah (§6). Biaya run ARC: $12–22K untuk model teratas | changelog OpenAI; system card; arcprize.org | S |
| Hemat token sebagai target training | Qwen4: thinking lebih ringkas dan level effort lebih terpisah; Mistral Large 4: 47% lebih sedikit token per task; Sonnet 4.6: lebih sedikit token untuk agentic search | model card; release notes Anthropic | S |
| Otonomi long-horizon (METR) | Makalah asli 2025-03-18; doubling ≈7 bulan pada karya awal; TH 1.1 dirilis 2026-01-29; GPT-5 ≈2 jam 17 menit. Entri terakhir: Claude Mythos Preview (2026-05-08) dengan catatan "Measurements above 16 hrs are unreliable with our current task suite". **Halaman dibekukan 2026-09-08.** Data mentah YAML dan kode analisis tersedia | https://metr.org/time-horizons/ ; https://arxiv.org/abs/2503.14499 | S |
| METR beralih ke evaluasi pra-rilis | Ringkasan untuk Mythos 5.1 (2026-09-01), Opus 5.5 (2026-09-22), Mythos 5.2 (2026-11-09); tugas "Budget NanoGPT Speedrun"; red-teaming sistem monitoring internal OpenAI (2026-10-22) | https://metr.org/blog/ | S |
| Distilasi reasoning | gpt-oss dilatih dengan distilasi skala besar + RL. OpenAI melatih model menolak membocorkan private reasoning agar tidak didistilasi | arXiv 2508.10925; system card | S |
| Monitorability chain-of-thought | System card menguji "CoT controllability", sabotase, sandbox escape dan evaluation awareness | system card GPT-6.3 Astra | S |

**Yang berubah di H2 2026:** (a) level `xhigh`/`max` dan reasoning berjam-jam masuk API; (b) thinking tidak bisa lagi dimatikan pada tier atas (Fable, Opus, Sonnet; Astra tanpa `none`); (c) reasoning menjadi state yang terikat dan terenkripsi, tidak bisa diedit bebas; (d) METR menghentikan pembaruan grafik publik karena suite tugas jenuh di atas 16 jam; (e) lab mulai mempublikasikan pretraining loss sebagai ukuran "pacing"; (f) lab open-weight mempublikasikan resep RL agentic.

## 6. Halusinasi & keandalan

| Sumber (tanggal) | URL | Inti satu baris | K |
|---|---|---|---|
| "Why Language Models Hallucinate", OpenAI (2025-09-04) | https://arxiv.org/abs/2509.04664 | Model menebak karena prosedur training dan evaluasi memberi nilai pada tebakan, bukan pada pengakuan tidak tahu; obatnya mengubah skema penilaian | S |
| SimpleQA (2024-11-07) | https://arxiv.org/abs/2411.04368 | Pertanyaan fakta pendek, dikumpulkan secara adversarial terhadap GPT-4; mudah dinilai benar / salah / tidak menjawab | S |
| FActScore (2023-05-23) | https://arxiv.org/abs/2305.14251 | Presisi faktual teks panjang lewat pemecahan menjadi fakta atomik | S |
| HalluLens (2025-04-24) | https://arxiv.org/abs/2504.17550 | Taksonomi dan benchmark yang membedakan penyimpangan dari input dan dari data training | S |
| "Do I Know This Entity?" (2024-11-21) | https://arxiv.org/abs/2411.14257 | Dengan sparse autoencoder ditemukan arah "entitas dikenal / tidak dikenal" yang ikut menentukan halusinasi | S |
| AA-Omniscience (2025-11-17) | https://arxiv.org/abs/2511.13029 | Keandalan pengetahuan lintas domain | S (judul, tanggal) |
| MASK (2025) | https://arxiv.org/abs/2503.03750 | Kejujuran di bawah tekanan; dipakai Anthropic di system card | S (lewat Transparency Hub) |
| Luna, Galileo (2024-06-03) | https://arxiv.org/abs/2406.00975 | Encoder 440M sebagai detektor halusinasi RAG yang murah | S |
| System card GPT-6.3 Astra §3.4 (2026-12-11) | https://deploymentsafety.openai.com/gpt-6-3-astra/hallucinations | Eval "Performance in Cases Flagged by Users": 1.000 percakapan (229 lama + 771 baru). Mengulang error yang dilaporkan pengguna: **3,4%** (GPT-6.3 Astra), 3,5% (GPT-6.2 Astra), 4,3% (GPT-6.2 Sol) pada setelan reasoning standar tertinggi. Dengan waktu sampai 24 jam: 2,1% (isu terlapor) dan 2,5% (faktualitas umum). Bukan estimasi tingkat error seluruh trafik | S |
| Anthropic Transparency Hub (2026-10-02) | https://www.anthropic.com/transparency | Eval "making up facts": pertanyaan fakta 41 subjek tanpa akses web, dinilai benar / salah / menolak. Metrik baru **input hallucination** (mengarang isi file atau pesan sebelumnya). Tingkat "lying" MASK: Sonnet 5 3,1%, Mythos Preview 4,4%, Opus 4.8 6,1%, Mythos 5 8,6%, Sonnet 4.6 13,3%. Mythos 5.1 "hallucinates less than previously released models" | S |
| Dokumentasi xAI (2026) | https://docs.x.ai/docs/models | Grok 4.7 dipasarkan dengan "minimal hallucinations"; angka tidak ada di halaman itu | S |
| Grounding sebagai fitur berbayar | https://ai.google.dev/gemini-api/docs/pricing.md.txt | Grounding with Google Search: 5.000 request gratis per bulan lalu $14 per 1.000 request. Anthropic menyediakan Citations dan Search results; OpenAI punya panduan citation formatting | S |
| Decisions API (OpenAI 2026-10-06, Google 2026-11-11) | changelog §1 | Endpoint untuk jawaban bertipe yang cepat dan "calibrated", tanpa teks bebas | S |
| o3 dan o4-mini System Card (2025-04-16) | https://cdn.openai.com/pdf/2221c875-02dc-4789-800b-e7758f3722c1/o3-and-o4-mini-system-card.pdf | PersonQA hallucination rate: o3 0,33; o4-mini 0,48; o1 0,16. Model reasoning lebih baru sempat lebih sering berhalusinasi | R |

Kerangka enam lapis untuk M28: (1) insentif dan skema skor; (2) abstention dan kalibrasi; (3) mekanisme internal (fitur entitas dikenal / tidak dikenal); (4) grounding, retrieval dan sitasi; (5) waktu reasoning dan verifikasi mandiri; (6) **kejujuran agentic**: input hallucination, klaim palsu "tugas selesai", evaluation awareness. Lapis 6 adalah hal baru 2026 dan belum ada di daftar modul.

## 7. Agent, tool & protokol + benchmark frontier

### 7.1 Protokol dan platform agent (status Desember 2026)

| Hal | Status | Sumber | K |
|---|---|---|---|
| **MCP**: versi spesifikasi | Terbaru **2026-07-28**. Versi sebelumnya yang dirujuk: 2025-03-26, 2025-11-25 | https://modelcontextprotocol.io/specification/latest | S |
| MCP: perubahan besar 2026-07-28 | (1) **Stateless**: handshake `initialize` dihapus; tiap request membawa versi protokol dan client capabilities di `_meta`. (2) Tasks keluar dari core menjadi ekstensi resmi `io.modelcontextprotocol/tasks` (polling `tasks/get`, `tasks/update`). (3) **Multi Round-Trip Requests (MRTR)** menggantikan request yang diprakarsai server: server membalas `InputRequiredResult`. (4) Field `extensions` pada capabilities | https://modelcontextprotocol.io/specification/latest/changelog | S |
| MCP: yang deprecated | **Roots, Sampling, Logging**; transport HTTP+SSE; OAuth Dynamic Client Registration (diganti Client ID Metadata Documents). Ada kebijakan feature lifecycle dengan masa deprecation minimal 12 bulan | sama | S |
| MCP: tata kelola | Lead Maintainers (BDFL) → Core Maintainers → Maintainers; proses SEP; Working Groups dan Interest Groups; ada Registry dan halaman Extensions. Afiliasi yayasan tidak tertangkap (lihat §11) | https://modelcontextprotocol.io/community/governance | S |
| **A2A** | Spesifikasi **v1.0**; proyek Linux Foundation, dikontribusikan Google; Apache 2.0; JSON-RPC 2.0 di atas HTTP(S); penemuan agent lewat Agent Card | https://a2a-protocol.org/latest/ ; https://github.com/a2aproject/A2A | S |
| **Agent Skills** | Standar terbuka di agentskills.io, awalnya dari Anthropic: folder berisi `SKILL.md` (metadata + instruksi) plus skrip dan referensi, dimuat ke konteks hanya saat cocok. Diadopsi lintas vendor: tool `skills` di Responses API OpenAI; panduan "coding agent skills" di dokumentasi Gemini | https://agentskills.io/ ; halaman model OpenAI; docs Gemini | S |
| Tool search / deferred loading | OpenAI `tool_search`; Gemini Tool retrieval (preview 2026-11-19, `defer_loading: true`, juga untuk remote MCP server) | docs vendor | S |
| Computer use | Anthropic: toolset `computer_toolset_20260801` dan `browser_toolset_20260801` (2026-08-19); tool lama `computer_20251124` ditolak Fable 5.2 (kecuali di Amazon Bedrock). OpenAI: tool `computer_use`; GPT-6.1 Terra untuk "precise computer use". Gemini: tool Computer Use (2026-06-24) | release notes vendor | S |
| Platform agent terkelola | **OpenAI Agents API** (beta publik 2026-09-10): "managed Codex harness", sesi durable, compaction, sandbox; Agent Builder dan Assistants API masuk "Legacy". **Claude Managed Agents** + Claude Agent SDK + Claude Code. **Gemini Managed Agents** (agent Antigravity) + Interactions API. **xAI**: Grok Build (TUI/headless, Agent Client Protocol) dan Grok Bot | docs vendor | S |
| Multi-agent di API | OpenAI Multi-agent (beta 2026-09-29: model mendelegasikan ke subagent dalam satu request); Anthropic multiagent orchestration dan advisor tool; Grok 4.20 multi-agent (2026-03-10); Gemini Helium untuk "parallel subagents" | docs vendor | S |
| Sesi panjang | Compaction, context editing, mid-conversation system messages, task budgets (Anthropic); background mode dan persistent reasoning (OpenAI) | docs vendor | S |

### 7.2 Benchmark frontier

| Benchmark | Mengukur apa | Skor terbaik yang saya lihat (model, tanggal) | Status | Sumber | K |
|---|---|---|---|---|---|
| ARC-AGI-1 / ARC-AGI-2 | Puzzle abstraksi tanpa tool | ARC-AGI-2: **95,8%** GPT-6.3 Astra (2026-12-11); 95,4% Claude Opus 5.6 (2026-12-21). ARC-AGI-1: 98,5% (banyak model) | **Jenuh** | https://arcprize.org/leaderboard | S |
| ARC-AGI-3 | Bermain game interaktif; harness Standard (model menulis catatan sendiri) dan Provider Adapter | Standard: **86,6%** Opus 5.6 ($12,0K), 83,0% GPT-6.3 Astra ($22,1K), 81,2% Fable 5.2. Adapter: 100,0% (Opus 5.6, GPT-6.3 Astra). Entri kompetisi Kaggle dari Tufa Labs 72,6% dengan $12,11 | Hampir jenuh di tier atas; model kecil dan terbuka ≤1,2% (DeepSeek V4.1 Flash 1,2%; Haiku 5.5 0,5%; Luna 0,2%). ARC Prize 2026 sudah selesai | sama | S |
| SWE-bench Pro (Scale AI) | Tugas software engineering long-horizon: 1.865 tugas, 41 repo (731 publik, 858 held-out, 276 privat dari 18 codebase) | Papan publik menampilkan teratas 61,50 ± 3,10 (nama model tidak tertangkap); saat peluncuran ≈23% | Papan tampak tertinggal dari rilis GPT-6; klaim "93%" hanya sekunder | https://scale.com/leaderboard/swe_bench_pro_public | S / R |
| SWE-bench Verified | Perbaikan isu GitHub Python | tidak tertangkap (JS) | Dianggap jenuh dan terkontaminasi; keluarga kini mencakup Multilingual, Multimodal, bash-only, ProgramBench, CodeClash | https://www.swebench.com/ | S (keberadaan) |
| Terminal-Bench | Agent menyelesaikan tugas di terminal | Versi berjalan **4.1**; papan melaporkan resolution rate, biaya dan token dengan CI 95%; skor tidak tertangkap (≈66–67% menurut sumber sekunder) | Aktif dan terus diperbarui; memuat canary GUID anti-kontaminasi | https://www.tbench.ai/ | S / R |
| OSWorld | Computer use di OS nyata | OSWorld-Verified (2025-07-28) dan **OSWorld 2.0** (2026-06-26); manusia ≈72,36% pada versi asli | Versi 2.0 menggantikan versi lama; skor tidak tertangkap (JS) | https://os-world.github.io/ | S |
| Humanity's Last Exam | 2.500 soal akademik tingkat ahli + calibration error | Terbit di Nature (2026-01-28). **HLE-Diamond** (2026-09-22) disiapkan untuk saat model mencapai noise ceiling. Skor terkini ≈55–61% hanya sekunder | Pengelola sudah menyiapkan pengganti; belum dinyatakan jenuh | https://lastexam.ai/ | S / R |
| FrontierMath | Matematika tingkat riset | **v2 (2026-06-12)** memperbaiki error pada 42% soal; 338 soal (295 Tier 1–3 + Tier 4). Skor ≈94% hanya sekunder | Tier 1–3 mendekati jenuh menurut sumber sekunder. COI: didanai OpenAI yang punya akses eksklusif ke sebagian soal | https://epoch.ai/benchmarks/frontiermath-tier-4-v2 | S / R |
| GDPval | Tugas kerja bernilai ekonomi di 44 okupasi, 9 sektor | tidak tertangkap | Makalah 2025-10-05 | https://arxiv.org/abs/2510.04374 | S |
| METR time horizon | Durasi tugas (waktu ahli manusia) yang diselesaikan dengan reliabilitas 50% / 80% | Lihat §5; halaman dibekukan, "tidak andal di atas 16 jam" | Suite jenuh | https://metr.org/time-horizons/ | S |
| Artificial Analysis Intelligence Index | Indeks gabungan + **cost per task** + time per task | Opus 5.6 (max) **65**; Fable 5.2 (max) 62; GPT-6.3 Astra (max) 61; Sonnet 5.6 59; Gemini 4 Neon 59; Carbon 55; Helium 55; GPT-6.2 Sol 54; terbuka: Kimi K3.1 Pro 43, DeepSeek V4.1 Flash 38, GLM-5.4 37; Grok 4.7 34 | Aktif | https://artificialanalysis.ai/leaderboards/models | S |
| Epoch Capabilities Index (ECI) | Banyak benchmark dilebur ke satu skala; ada ECI per domain (software engineering, matematika, siber) | Muncul di system card OpenAI; Anthropic memakai versi internal "AECI" | Dirancang tahan jenuh | https://epoch.ai/eci | S |
| Eval di system card 2026 | Kapabilitas berisiko dan R&D AI | SEC-Bench Pro, ExploitBench V8, Sandbox Bench, KernelGen 1P, PostTrainBench Lite, MLE-Bench Revised, Budget NanoGPT Speedrun | Baru | system card GPT-6.3 Astra; METR | S |

Pelajaran untuk M36: umur benchmark makin pendek (ARC-AGI-3 sudah 83–87% di tier atas pada Desember 2026); benchmark diberi versi (Terminal-Bench 4.1, OSWorld 2.0, FrontierMath v2, HLE-Diamond); pelaporan bergeser ke **skor + biaya + token + interval kepercayaan**; hasil sangat bergantung pada harness (ARC-AGI-3 Standard 86,6% vs Adapter 100%).

## 8. Ekonomi & infrastruktur

### 8.1 Harga list per 1M token (input / output), dibaca 2026-12-24

| Seri | Titik data | Sumber | K |
|---|---|---|---|
| OpenAI flagship | gpt-4o $2,50/$10 → gpt-4.1 $2/$8 → gpt-5.1 $1,25/$10 → gpt-5.2 $1,75/$14 → gpt-5.4 $2,50/$15 → gpt-5.5 $5/$30 → gpt-5.6-sol $5/$30 → gpt-6-astra $10/$50 → gpt-6.2-astra dan gpt-6.3-astra **$8/$40** | https://developers.openai.com/api/docs/pricing.md | S |
| OpenAI tier hemat | gpt-4o-mini $0,15/$0,60 → gpt-5.4-nano $0,20/$1,25 → gpt-5.6-luna $0,20/$1,20 → gpt-6-luna **$0,10/$0,50** | sama | S |
| OpenAI tier menengah | gpt-5.6-terra $2/$12 → gpt-6-sol, 6.1-sol, 6.2-sol $2/$10; gpt-6.1-terra $1/$5 | sama | S |
| OpenAI "Pro" | gpt-5.2-pro $21/$168; gpt-5.4-pro dan gpt-5.5-pro $30/$180 | sama | S |
| Anthropic Opus | Opus 4 / 4.1 $15/$75 → Opus 4.5–5 $5/$25 → Opus 5.5 / 5.6 **$4/$20** | https://platform.claude.com/docs/en/models/overview | S |
| Anthropic Sonnet / Haiku | Sonnet 4.x $3/$15 → Sonnet 5–5.6 $2/$10; Haiku 4.5 $1/$5 → Haiku 5.5 "from" $0,10/$0,50 | sama | S |
| Anthropic tier baru | Fable 5 / 5.1 $10/$50 → Fable 5.2 $8/$40 | sama | S |
| Google | Carbon $4/$20 (intro $2/$10); Neon $3/$15; Helium $1,50/$7,50; 3.8 Flash $0,75/$3,75 **naik** ke $1,50/$7,50 per 2027-01-01 | https://ai.google.dev/gemini-api/docs/pricing.md.txt | S |
| xAI | Grok 4.5, 4.6, 4.7: $2/$6 | https://docs.x.ai/docs/release-notes | S |

Yang perlu diajarkan: (1) harga flagship **naik** sejak 2025 (GPT-5.1 $1,25/$10 → GPT-6.3 Astra $8/$40), sedangkan harga kapabilitas setara turun lewat tier bawah; (2) tokenizer baru Anthropic menghasilkan ≈30% lebih banyak token untuk teks yang sama, jadi harga per token tidak sebanding lintas generasi; (3) biaya nyata ditentukan thinking token (ditagih sebagai output), tarif long-context (ambang 272K / 200K), caching (cached input ≈5–10% harga input), batch/flex −50%, background window −30/−40%, fast mode 2×.

### 8.2 Biaya per tugas dan tren jangka panjang

| Fakta | Sumber | K |
|---|---|---|
| AA "cost per task": Fable 5.2 (max) $32,63; Opus 5.6 (max) $11,56; GPT-6.3 Astra (max) $8,06; Sonnet 5.6 $7,89; Kimi K3.1 Pro $4,59; GPT-6.2 Sol $1,14; DeepSeek V4.1 Flash $0,97; Muse Ember 1.1 $0,0882 | https://artificialanalysis.ai/leaderboards/models | S |
| Biaya satu run ARC: Opus 5.6 $12,0K; GPT-6.3 Astra $22,1K; GPT-6 Luna $241,28; DeepSeek V4.1 Flash 1214 $902,69 | https://arcprize.org/leaderboard | S |
| Epoch AI (2025-03-12): harga untuk mencapai performa GPT-4 pada soal sains tingkat PhD turun 40× per tahun. Contoh baris data: MMLU ≥86, GPT-4-0314 $37,50 (2023-03) → Gemini 2.0 Flash $0,18 (2025-02) | https://epoch.ai/data-insights/llm-inference-price-trends | S |
| Estimasi ulang Epoch (Sep 2026): ≈13× per tahun sejak 2023; indeks harga tertimbang pemakaian $0,97 per 1M token (2026-09-01); penurunan ≈600× selama 2020–2026 (arXiv 2603.28576) | ringkasan pencarian | R |

### 8.3 Compute dan chip

| Fakta | Sumber | K |
|---|---|---|
| Mistral Large 4 dilatih dari nol dengan 3.800 GPU NVIDIA Grace Blackwell di datacenter Mistral di Eropa | model card | S |
| DeepSeek V4 dipretrain dengan >32T token | arXiv 2606.19348 | S |
| Anthropic: compute training modelnya "typically overestimated"; kemajuan algoritmik mendominasi | https://www.anthropic.com/research/measuring-capabilities-pacing-frontier | S |
| Format bobot di Hugging Face: FP8, MXFP8, MXFP4, NVFP4, GGUF, EXL3, MLX; draft model EAGLE-3, DFlash, DSpark | https://huggingface.co/models | S |
| Capex hyperscaler 2026 ≈$700–730 miliar; Stargate ≈7 GW direncanakan; LOI OpenAI–Nvidia ≥10 GW dimulai dengan Vera Rubin pada H2 2026; kesepakatan compute Anthropic berskala gigawatt | agregator sekunder yang saling berbeda | R |

## 9. Hal baru H2 2026 yang wajib masuk kurikulum

Penilaian saya, diurutkan dari yang paling mengubah isi kursus:

1. **Nama dan tier model berganti semua** (§1): GPT-6.x Astra/Sol/Terra/Luna, Claude Fable/Mythos 5.x di atas Opus 5.x, Gemini 4 Carbon/Neon/Helium, Grok 4.7, Muse menggantikan Llama.
2. **Model terbuka berskala triliunan parameter** dengan laporan teknis lengkap (Kimi K3 2,8T, Qwen3.8 2,4T, DeepSeek V4 Pro 1,6T, Mistral Large 4 1T) dan gelombang open-weight Amerika (Muse Spark Open, Amazon Ergo, Inkling 2, Beam).
3. **Attention bukan lagi "full softmax attention di semua layer"**: hybrid sparse + linear + compressed (CSA/HCA, DSA, MSA, KDA, Gated DeltaNet) adalah arus utama; 1M context standar.
4. **Residual stream diubah**: mHC (DeepSeek V4) dan Attention Residuals (Kimi K3); optimizer **Muon** dipakai pada skala frontier.
5. **Reasoning jadi sumber daya terukur**: effort sampai `max`, thinking selalu aktif, persistent reasoning 24 jam, reasoning terikat/terenkripsi (§5).
6. **Parameter sampling menghilang dari API frontier di ketiga vendor besar**: GPT-6 Astra tidak menerima `temperature`, `top_p`, maupun `logprobs` (2026-09-03); Gemini men-deprecate `temperature`, `top_p`, `top_k` sejak Gemini 3.6 (2026-07-21); pada Claude Sonnet 5 nilai non-default untuk `temperature`/`top_p`/`top_k` menghasilkan error 400, dan pada Haiku 5.5 prefill serta `budget_tokens` juga bisa error 400; Grok 4.20 ke atas mengabaikan `logprobs`. Fine-tuning "Not supported" pada GPT-6.3 Astra dan GPT-6 Luna. (S: changelog OpenAI, changelog Gemini, release notes Anthropic, docs xAI.)
7. **Platform agent terkelola dan harness**: Agents API, Managed Agents, multi-agent di dalam satu request, compaction, tool search, skills (§7.1).
8. **MCP 2026-07-28 stateless**; Sampling, Roots dan Logging deprecated; A2A v1.0.
9. **Endpoint keputusan terkalibrasi** (Decisions API OpenAI dan Google) dan model vertikal bergerbang akses (Mythos, GPT-6.x Cyber, Rosalind, Healthcare).
10. **Benchmark berumur pendek dan berversi**; biaya per tugas dan harness dilaporkan bersama skor (§7.2).
11. **Lab mempublikasikan pretraining loss** dan memperdebatkan "pacing the frontier"; METR membekukan grafik time horizon.
12. **Multimodal real-time dan world model sebagai API**: GPT-Live-1.2 (full-duplex + video), Gemini Live Duplex 1, Genie 4, Gemini Omni Flash, audio langsung ke GPT-6.3 Astra, Gemma 4 12B encoder-free.
13. **Diffusion language model** di leaderboard arus utama (Mercury 3 Preview).
14. **Harga flagship naik**, tier bawah turun; satuan yang bermakna bergeser ke biaya per tugas (§8).

## 10. Implikasi untuk kurikulum

| Rekomendasi | Modul | Catatan |
|---|---|---|
| Perpanjang linimasa sampai Desember 2026; ajarkan cara membaca nama tier | M01, M14 | Keluarga model: GPT (4 tier), Claude (5 tier), Gemini 4 (nama unsur), Grok, Muse, Qwen, DeepSeek, Kimi, GLM, MiniMax, Mistral, Gemma, Ergo, Inkling. **Llama diperlakukan sebagai sejarah** |
| Tambah "varian residual: hyper-connections (mHC), Attention Residuals" | M12 | Sumber: arXiv 2606.19348, 2607.24653 |
| Tambah Muon, expert-parallel training, kurva pretraining loss antar-generasi | M16 | Lab: grafik loss kualitatif OpenAI vs Anthropic |
| **Ganti nama dan perbesar** menjadi "Attention efisien untuk konteks 1M: sparse, linear, compressed" | M17 | Paling layak dipecah dua: (a) arsitektur (DSA, CSA/HCA, MSA, KDA, Gated DeltaNet, kompresi KV cache); (b) pengelolaan konteks (compaction, context editing, caching) yang pindah ke M25 |
| MoE skala triliun: notasi `…T-A…B`, routed + shared expert, LatentMoE, rasio aktif ≈3–9% | M18 | Lab data nyata: total vs aktif dari API Hugging Face |
| Jadikan **Qwen4-35B-A3B** (Apache-2.0, tata letak layer publik) dan Gemma 4 objek bedah; pindahkan linear attention dari "alternatif" ke arus utama; tambah diffusion LM, n-gram embedding, encoder-free multimodal | M19 | Judul "arsitektur alternatif" perlu ditinjau |
| Format chat modern: channel thinking, system message di tengah percakapan, tanpa prefill | M20 | — |
| PEFT/LoRA hanya realistis pada model terbuka; API frontier tidak menyediakan fine-tuning | M21 | Sebut RFT sebagai pengecualian historis (2025) |
| RLVR untuk agent: async RL, rollout panjang, sandbox, serangan terhadap reward | M22 | Sumber: GLM-5, Kimi K3, DAPO, GSPO |
| Effort, persistent reasoning, preserved/encrypted thinking, efisiensi token, monitorability CoT | M23 | Lab: kurva error vs waktu reasoning (angka system card OpenAI) |
| **Lab sampling wajib memakai model lokal**; tambah MTP, speculative decoding dengan draft head, endpoint keputusan bertipe | M24, M35 | Bertentangan dengan asumsi "atur temperature lewat API" |
| Kerangka enam lapis; kejujuran agentic; kotak samping Luna (Galileo) | M28 | §6 |
| MCP 2026-07-28 (stateless, MRTR, ekstensi tasks); **jangan ajarkan Sampling/Roots sebagai fitur inti**; tool search; skills; A2A v1.0 | M29 | — |
| Platform agent terkelola, multi-agent dalam satu request, ketergantungan pada harness, anggaran tugas | M30 | Pertimbangkan **modul baru** "Harness engineering untuk agent long-running" bila M30 terlalu padat |
| Audio langsung ke flagship, video lewat tool, full-duplex, world model sebagai API | M31–M33 | §9 butir 12 |
| FP8 / MXFP4 / NVFP4, QAT, distilasi dan anti-distilasi | M34 | — |
| Siklus hidup benchmark, biaya dan harness, ECI, evaluation awareness | M36 | §7.2 |
| Ambang Preparedness, model bergerbang akses, retensi data wajib, perdebatan pacing, evaluasi pra-rilis pihak ketiga | M39 | — |
| Tiga studi kasus: DeepSeek V4.1 Flash, GPT-6 Luna, Claude Opus 5.6; pisahkan "bedah model" dari "ekonomi dan pemilihan model" | M40 (atau **modul baru** M40b) | Menjawab langsung permintaan pemilik kursus |
| Tidak ada yang perlu dibuang; M08 dan M09 cukup diringkas sebagai jembatan sejarah | M08, M09 | — |

**Ide lab interaktif berbasis data publik bertanggal (semua bisa disalin sebagai snapshot offline):**
- Penjelajah harga: tabel dari `developers.openai.com/api/docs/pricing.md`, `ai.google.dev/gemini-api/docs/pricing.md.txt`, dan Models overview Anthropic; slider thinking token, cache hit, long-context.
- Scatter kapabilitas vs biaya per tugas dari leaderboard Artificial Analysis; scatter skor vs biaya run dari ARC Prize, termasuk efek harness.
- Linimasa rilis 2025–2026 dari tiga changelog resmi (tersedia sebagai Markdown).
- Kurva time horizon dari `https://metr.org/assets/benchmark_results_1_1.yaml` (toggle log/linear, 50%/80%), dengan catatan batas 16 jam.
- Diagram MoE total vs aktif dari metadata Hugging Face; visualisasi 3D tata letak layer Qwen4.
- Simulator skor benar / salah / abstain (gagasan arXiv 2509.04664).
- Tabel penurunan harga Epoch per benchmark (data ada di halaman Epoch).
- Penelusur request MCP stateless dan alur MRTR.

## 11. Belum terverifikasi & sumber yang bertentangan

**Hanya sumber sekunder (jangan dikutip sebagai fakta sebelum dicek ke sumber primer):**
- Angka METR November 2026: GPT-6 Astra ≈40 jam (CI 95% 13–2.645 jam), Opus 5.5 ≈39 jam, doubling ≈110 hari. Halaman METR sendiri dibekukan; laporan primernya ("Frontier Risk Report") belum saya temukan.
- Skor teratas SWE-bench Pro (93% vs 61,5%), Terminal-Bench 4.1 (65,8% vs 67,2%), HLE (54,8% vs 61,4%), FrontierMath (93,7% / 95,1%); pemimpin OSWorld 2.0, GDPval, SWE-bench Verified dan LMArena tidak tertangkap (halaman ber-JavaScript).
- Meta Muse: ukuran 816B/42B, lisensi dan tanggal; org resmi di Hugging Face tidak saya temukan. Amazon Ergo: ukuran, harga, lisensi; lini Amazon Nova tidak diteliti.
- Kimi K3.2 Flash, MiniMax-M4, Qwen4-Max, Muse Wonder, Mistral 5: hanya terlihat di leaderboard AA.
- Angka compute (§8.3 baris terakhir) dan pengali penurunan harga 2026.
- Tanggal peluncuran ARC-AGI-3 (Maret 2026).

**Bertentangan:**
- DeepSeek V4.1 Flash: 552B (satu agregator) vs 763B (agregator lain, checkpoint 1017); lisensi MIT hanya dari agregator; panggilan API HF untuk repo `-1214` gagal.
- GLM-5.4: repo HF dibuat 2026-12-01 dan diubah 2026-12-23 (754,0B) vs agregator "API-only per 19 Desember".
- Laporan DeepSeek-V4: halaman arXiv menulis "Submitted on 26 Apr 2026" padahal ID-nya 2606.19348; cek ulang.
- Kimi K3: repo HF 2026-06-13 vs laporan teknis 2026-07-27; satu blog menulis 671B/37B, yang bertentangan dengan abstrak resmi.
- Ketersediaan Grok 4.7 di API publik: release notes resmi menyatakan tersedia sejak 2026-09-21; satu ringkasan pencarian menyatakan sebaliknya. Dokumen xAI memakai nama "SpaceXSI"; latar korporatnya tidak saya teliti.
- Tren harga: Epoch 40× per tahun (2025, primer) vs 13× (Sep 2026) dan 50× (blog).

**Belum dibuka atau gagal dibaca:**
- PDF system card Claude Fable 5.2 / Mythos 5.2 dan Opus 5.6 / Sonnet 5.6: angka halusinasi Claude terbaru belum ada; hasil eval "41 subjek" belum tertangkap.
- Isi model card Gemini 4; tulisan asli OpenAI "Perplexity and intelligence"; halaman model GPT-6.2 Sol dan GPT-6.1 Terra (context dan modalitas); model card Kimi K3.1 Pro dan Qwen3.8-2.4T.
- Tanggal persis Gemini 3 Pro Preview dan Gemini 3.5 Flash; apakah Gemini 4 punya tier "Deep Think".

**Dari ingatan saya, tidak diverifikasi ulang pada sesi ini (verifikasi saat riset modul):**
- Semantic entropy (Farquhar dkk., Nature 2024); "On the Biology of a Large Language Model" Anthropic (Maret 2025, sirkuit entitas dikenal); laporan DeepSeek-V3 (arXiv 2412.19437: 671B/37B, MLA, MTP); leaderboard HHEM Vectara; donasi MCP ke Agentic AI Foundation di bawah Linux Foundation (Desember 2025); bahwa GRPO pertama kali diperkenalkan di makalah DeepSeekMath.

**Catatan proses:** sekitar 60 pemanggilan tool (di atas anggaran 45) karena hampir seluruh lineup berubah. Ringkasan mesin pencari berkali-kali memperingatkan bahwa situs agregator memakai nama dan versi yang saling bertentangan; karena itu §1–§2 bersandar pada dokumentasi vendor, API Hugging Face dan arXiv.
