# S2 — Arsitektur LLM, Mixture of Experts, alternatif & multimodal (state Desember 2026)
> Catatan pramuka untuk perencanaan • Tanggal: 2026-12-24 • Status: final

Legenda keyakinan: **S** = sumber primer dibuka sesi ini (config.json, HF API, model card, blog resmi, abstrak/isi paper) • **S\*** = ID, judul dan tanggal diverifikasi lewat arXiv API sesi ini, tetapi ringkasan isi berasal dari pengetahuan latar scout (paper tidak dibaca ulang) • **R** = hanya sumber sekunder. Tanggal arXiv = tanggal versi pertama. `cfg` = nilai dibaca dari config.json. Yang gagal diverifikasi ada di §9. Berkas mentah (config, model card) tersimpan di `.work/scratch/scout-S2/`.

## 1. Tren arsitektur decoder LLM 2023–2026

**Empat generasi "blok standar"** (kerangka untuk M10–M19):

| Generasi | Mixer urutan | Posisi | Norm | FFN | Jalur residual | Bukti |
|---|---|---|---|---|---|---|
| Transformer 2017 | MHA, encoder–decoder | sinusoidal absolut | LayerNorm post-LN | ReLU, 4×d | `x + f(x)` | arXiv 1706.03762 (S\*) |
| GPT-2 2019 | MHA 12 head, causal | learned absolute (1024) | LayerNorm pre-LN | GELU, 4×d | sama | cfg GPT-2 (S) |
| "Llama-style" 2023–2025 | GQA, sebagian layer sliding-window | RoPE + YaRN/LongRoPE | RMSNorm pre-norm, kadang QK-norm | SwiGLU/GeGLU; MoE top-k | sama | cfg Llama 3.1, Qwen3, Gemma 3, gpt-oss, Phi-4-mini (S) |
| Flagship terbuka akhir 2026 | dua resep: (a) **hibrida 3:1** linear attention (Gated DeltaNet/KDA) : attention — Qwen3.5/3.8, Kimi K3; (b) attention **sparse/indexed** dengan KV terkompresi (MLA, CSA/HCA, MSA) — DeepSeek-V4, GLM-5.4, Mistral Large 4, MiniMax-M3; Qwen4 memakai keduanya | RoPE parsial; NoPE di sebagian layer | RMSNorm | MoE ultra-sparse 128–896 expert, 4–16 aktif, 1–2 shared | polos, atau mHC / AttnRes / gated residual | cfg + card §3B (S) |

**Tabel teknik** (URL arXiv = `https://arxiv.org/abs/<ID>`):

| Teknik | Pengusul (tgl, arXiv ID) | Dipakai oleh (bukti cfg/card §3) | K |
|---|---|---|---|
| MQA | Shazeer, 2019-11-06, 1911.02150 | KV heads = 1: Gemma 4 E2B, DeepSeek-V4/V4.1 | S\* |
| GQA | Ainslie dkk., 2023-05-22, 2305.13245 | Llama 3.1 (32/8), Qwen3, Mistral 7B, SmolLM2 (9/3), Phi-4-mini (24/8), gpt-oss (64/8), MiniMax-M3 (64/4) | S\* |
| MLA (KV laten low-rank) | DeepSeek-V2, 2024-05-07, 2405.04434 | DeepSeek-V2/V3, Kimi K2; turunan: Kimi K3 ("Gated MLA"), GLM-5.4, Mistral Large 4 (`kv_lora_rank` 512) | S\* |
| Sliding-window / lokal–global | Longformer 2020-04-10, 2004.05150; Mistral 7B 2023-10-10, 2310.06825 | Gemma 3 (5:1, W=1024), Gemma 4 (50 sliding : 10 full), gpt-oss (1:1, W=128), Step-5 (3:1, W=512) | S\* |
| Attention sink | Xiao dkk., 2023-09-29, 2309.17453 | gpt-oss: "learned bias in the denominator of the softmax" per head (model card paper 2508.10925) | S |
| Differential attention | Ye dkk. (Microsoft), 2024-10-07, 2410.05258 | tidak muncul di cfg mana pun yang dibuka → riset | S\* |
| Sparse attention terpelajar: DSA | DeepSeek-V3.2-Exp, repo 2025-09-29 (model card) | DeepSeek-V3.2 (`index_topk` 2048); GLM-5 "adopts DSA" (abstrak 2602.15763) | S |
| CSA + HCA (KV dimampatkan 4× + top-k blok; 128× + dense; layer berselang) | DeepSeek-V4, 2026-04-26, 2606.19348 | DeepSeek-V4-Pro/Flash (`compress_ratios` 4 dan 128) | S (abstrak+cfg); rincian mekanisme R (huggingface.co/blog/deepseekv4) |
| MSA (blockwise sparse di atas GQA; Index Branch memilih top-k blok per grup) | MiniMax, 2026-06-11, 2606.13392 | MiniMax-M3 | S (abstrak) |
| "Qwen Sparse Attention", `indexed_attention` | card Qwen4 (2026-12); cfg GLM-5.4, Mistral Large 4 | Qwen4, GLM-5.4, Mistral Large 4 | S |
| Linear attention delta-rule: Gated DeltaNet | Yang, Kautz, Hatamizadeh, 2024-12-09, 2412.06464 | Qwen3.5, Qwen3.8, Qwen4 (3 layer GDN : 1 layer attention) | S |
| KDA (Gated DeltaNet + gating lebih halus) | Kimi Linear, 2025-10-30, 2510.26692 | Kimi-Linear-48B-A3B, Kimi K3 (69 dari 93 layer) | S |
| FlashAttention (implementasi) | Dao dkk., 2022-05-27, 2205.14135 | kernel attention umum | S\* |
| RoPE | Su dkk., 2021-04-20, 2104.09864 | semua model §3 kecuali GPT-2; θ dari 1e4 sampai 1e9 | S\* |
| ALiBi | Press dkk., 2021-08-27, 2108.12409 | tidak ada di cfg yang dibuka | S\* |
| YaRN | Peng dkk., 2023-08-31, 2309.00071 | DeepSeek-V2/V3 (factor 40), V4 (16), gpt-oss (32), Kimi K2, Mistral Large 4 | S\* |
| LongRoPE | Ding dkk., 2024-02-21, 2402.13753 | Phi-4-mini (`type: longrope`) | S\* |
| NoPE di sebagian layer | terlihat di cfg (pengusul tidak diverifikasi) | SmolLM3, Llama 4 (mirror), Mistral Large 4: tiap layer ke-4; Kimi K3 `mla_use_nope` | S |
| Partial rotary | cfg `partial_rotary_factor` | 0,25 (Gemma 4, Qwen3.5+), 0,5 (MiniMax-M3), 0,75 (Phi-4-mini) | S |
| M-RoPE (waktu/tinggi/lebar) | Qwen2-VL, 2024-09-18, 2409.12191 | `mrope_section` [11,11,10] Qwen3.8/Qwen4; [8,12,12] GLM-5.4 | S\* |
| Pre-LN | analisis Xiong dkk., 2020-02-12, 2002.04745 | GPT-2 dan semua penerusnya | S\* |
| RMSNorm | Zhang & Sennrich, 2019-10-16, 1910.07467 | semua model §3 kecuali GPT-2 | S\* |
| QK-norm | Henry dkk., 2020-10-08, 2010.04245 | Llama 4 `use_qk_norm` (mirror), MiniMax-M3 (`per_head`), Qwen3 (`q_norm`/`k_norm`, terbukti dari hitung parameter) | S\* |
| nGPT (hypersphere) | Loshchilov dkk., 2024-10-01, 2410.01131 | riset | S\* |
| Varian jalur residual: mHC (hyper-connection terkendala manifold) | DeepSeek, 2025-12-31, 2512.24880 | mHC: DeepSeek-V4 (`hc_mult` 4, `hc_sinkhorn_iters` 20). Sejenis tetapi berbeda: Qwen4 "Gated Residual: 4 branches" (`hc_count` 4), Kimi K3 AttnRes (`attn_res_block_size` 12) | S |
| Logit soft-capping | cfg `final_logit_softcapping` 30 | Gemma 4, Mistral Large 4 | S |
| SwiGLU | Shazeer, 2020-02-12, 2002.05202 | `silu` + 3 matriks: Llama, Qwen, Mistral, SmolLM, Phi, DeepSeek, gpt-oss (dengan clamp `swiglu_limit`) | S\* |
| GeGLU dan aktivasi baru | cfg | Gemma 3/4 `gelu_pytorch_tanh`; `situ` (Kimi K3), `relu2` (Nemotron Cascade-3), `swigluoai` (MiniMax-M3) — definisi belum dibaca | S |
| Multi-token prediction (MTP) | Gloeckle dkk., 2024-04-30, 2404.19737 | DeepSeek-V3 (1 modul), Qwen3.5+/Qwen4 (1 layer, 2B param), MiniMax-M3 (7 modul), DeepSeek-V4.1 & Step-5 (3); Kimi K3 menjadikannya drafter EAGLE-3 (R: Raschka) | S\* |
| N-gram embedding (Engram) | Cheng dkk., 2026-01-12, 2601.07372: "modernizes classic N-gram embedding for O(1) lookup" | DeepSeek-V4.1-Flash (`engram_*`), Qwen4 (10 juta n-gram, 20B param) | S |
| Byte-level (BLT) | Pagnoni dkk. (Meta), 2024-12-13, 2412.09871 | riset; tidak terlihat di flagship | S\* |

**Tokenizer (cfg, S).** Ukuran vocabulary: 50.257 (GPT-2) → 32.768 (Mistral 7B v0.3) → 49.152 (SmolLM2) → 128.256 (Llama 3.1, SmolLM3) → 129.280 (DeepSeek V3/V4) → 131.072 (Mistral Small 3.2) → 151.936 (Qwen3) → 154.880 (GLM-5.4) → 163.840 (Kimi) → 200.064 (Phi-4-mini, MiniMax-M3) → 201.088 (gpt-oss) → 204.800 (Mistral Large 4) → 248.320 (Qwen3.5+) → 262.144 (Gemma 4). Tren: vocabulary membesar; semuanya masih subword, bukan byte.

**Konteks panjang (cfg, S).** `max_position_embeddings` = 1.048.576 pada DeepSeek-V4, Kimi K3, Qwen4, GLM-5.4, Mistral Large 4, MiniMax-M3, Step-5, Nemotron Cascade-3. Resepnya: sparse/compressed attention + layer linear + perpanjangan konteks bertahap saat pretraining (R: Raschka tentang V4).

**Bacaan untuk agent riset.** (1) arXiv 2609.39661, 2026-09-30, "The Evolution of Attention in LLMs" — survei attention sebagai "contextual memory" dengan lensa lima dimensi (S, abstrak). (2) Raschka, LLM Architecture Gallery, halaman per model diperbarui Desember 2026: https://sebastianraschka.com/llm-architecture-gallery/ (R). (3) Raschka, "The Big LLM Architecture Comparison", update 2026-04-02: https://magazine.sebastianraschka.com/p/the-big-llm-architecture-comparison (R).

## 2. Mixture of Experts

### 2A. Linimasa

| Tgl | Karya | Inti | Sumber | K |
|---|---|---|---|---|
| 1991 | Jacobs, Jordan, Nowlan, Hinton — "Adaptive Mixtures of Local Experts" (Neural Computation) | gating network membagi tugas ke expert yang bersaing | https://doi.org/10.1162/neco.1991.3.1.79 | S (Crossref) |
| 1994 | Jordan & Jacobs — "Hierarchical Mixtures of Experts and the EM Algorithm" | hierarki gating, dilatih dengan EM | https://doi.org/10.1162/neco.1994.6.2.181 | S (Crossref) |
| 2017-01-23 | Shazeer dkk. — Sparsely-Gated MoE, 1701.06538 | noisy top-k gating; ribuan expert, hanya beberapa aktif | arxiv.org/abs/1701.06538 | S\* |
| 2020-06-30 | GShard, 2006.16668 | MoE di Transformer besar + sharding otomatis | arxiv.org/abs/2006.16668 | S\* |
| 2021-01-11 | Switch Transformer, 2101.03961 | routing top-1; klaim skala triliun parameter | arxiv.org/abs/2101.03961 | S\* |
| 2022-02-17 | ST-MoE, 2202.08906 | resep stabilitas dan transfer | arxiv.org/abs/2202.08906 | S\* |
| 2024-01-08 | Mixtral, 2401.04088 (repo 2023-12-01) | MoE open-weight populer pertama: 8 expert, top-2 | arxiv.org/abs/2401.04088 | S |
| 2024-01-11 | DeepSeekMoE, 2401.06066 | expert kecil-kecil (fine-grained) + shared expert | arxiv.org/abs/2401.06066 | S\* |
| 2024-08-28 | Loss-free balancing, 2408.15664 | bias per expert disetel dinamis, tanpa auxiliary loss | arxiv.org/abs/2408.15664 | S\* |
| 2024-12-27 | DeepSeek-V3, 2412.19437 | 256 + 1 expert, skor sigmoid, `noaux_tc` | arxiv.org/abs/2412.19437 | S |
| 2025 | Qwen3-MoE, Llama 4, Kimi K2 (1T), gpt-oss | MoE menjadi default open-weight besar | §2B | S |
| 2026 | Qwen3.5, DeepSeek-V4 (1,6T), Kimi K3 (2,8T), Qwen3.8 (2,4T), Mistral Large 4 (1T), Qwen4 | "ultra-sparse" + open-weight kelas triliun parameter | §2B | S |

### 2B. Per model (nilai cfg dibaca sesi ini; total = HF API kecuali disebut)

| Model (repo dibuat) | Expert/layer | Aktif/token | Shared | Router & skor (cfg) | Load balancing | Total vs aktif | K |
|---|---|---|---|---|---|---|---|
| Mixtral-8x7B (2023-12-01) | 8 | 2 | 0 | linear; `router_aux_loss_coef` 0,02 | paper tidak merinci | 46,70B / 12,88B (hitung; paper "13B") | S |
| DeepSeek-V2 (2024-04-22) | 160 | 6 | 2 | softmax; `group_limited_greedy` (8 grup, top-3 grup) | `aux_loss_alpha` 0,001; paper: tiga balance loss (expert, device, communication) (S\*) | 235,74B (abstrak: 236B / 21B aktif, S\*) | S |
| DeepSeek-V3 (2024-12-25) | 256 | 8 | 1 | sigmoid, top-k dinormalisasi; `noaux_tc`; 8 grup, top-4 grup; 3 layer pertama dense | auxiliary-loss-free (bias dinamis) + aux loss kecil per sekuens (S\*) | 684,49B tersimpan (paper: 671B / 37B, S\*) | S |
| Qwen3-30B-A3B, 235B-A22B (2025-04-27) | 128 | 8 | 0 — paper: "excludes shared experts" | `norm_topk_prob` true; `router_aux_loss_coef` 0,001 | paper: "global-batch load balancing loss" | 30,53B / 3B; 235,09B / 22B | S |
| Llama 4 Scout / Maverick (2025-04) | 16 / 128 (nama repo "16E"/"128E") | 1 (cfg mirror) | lihat §9 | `router_aux_loss_coef` 0,001 (mirror) | tidak diverifikasi | Scout 108,64B / 17B | S (API) + mirror |
| Kimi K2 (2025-07-11) | 384 | 8 | 1 | sigmoid; `noaux_tc`; 1 layer dense | mewarisi skema V3 (cfg) | 1.026,4B; aktif lihat §9 | S |
| gpt-oss-120b / 20b (2025-08-04) | 128 / 32 | 4 | 0 | paper: router linear, bobot = softmax atas 4 expert terpilih | tidak diungkap | 116,8B / 5,1B; 20,9B / 3,6B (paper) | S |
| Qwen3.5-397B-A17B (2026-02-16) | 512 | 10 | 1 | — | — | 403,4B / 17B (card) | S |
| Gemma 4 26B-A4B (2026-03-11) | 128 | 8 | cabang MLP dense paralel (tafsir cfg, §9) | — | — | 25,2B / 3,8B (abstrak 2608.00146) | S |
| DeepSeek-V4-Pro / Flash (2026-04-22) | 384 / 256 | 6 | 1 | skor `sqrtsoftplus`; `noaux_tc`; `num_hash_layers` 3 | — | 1,6T / 49B; 284B / 13B (abstrak) | S |
| MiniMax-M3 (2026-06-02) | 128 | 4 | 1 | sigmoid + `use_routing_bias`; 3 layer awal dense | — | ~428B / ~23B (card) | S |
| Kimi K3 (2026-06-13) | 896 | 16 | 2 | sigmoid; `noaux_tc`; expert bekerja di dimensi laten 3584 < 7168 ("Stable LatentMoE") | — | 2,8T / 104B (card) | S |
| Qwen3.8-2.4T-A95B (2026-08-08) | 512 | 10 | 1 | `router_aux_loss_coef` 0,001 | — | 2,4T / 95B (card) | S |
| Step-5-Preview (2026-09-20) | 352 | 8 | ada (`share_expert_dim` 1536) | `use_moe_router_bias` | — | 600B / 27B (card) | S |
| Mistral Large 4 (2026-09-30) | 128 | 4 | 1 | — | — | ~1T / 49B, 52B dengan embedding+output (card) | S |
| GLM-5.4 (2026-12-01) | 256 | 8 | 1 | sigmoid; `noaux_tc`; router float32; 3 layer awal dense | — | 754B tersimpan; aktif tidak terbaca | S |
| Qwen4-35B-A3B (2026-12-03) | 256 | 8 | 1 | `router_aux_loss_coef` 0,001 | — | 35B / 3B (+20B n-gram, +2B MTP) (card) | S |
| DeepSeek-V4.1-Flash-1214 (2026-12-12) | 384 | 6 | 1 | `sqrtsoftplus`; `noaux_tc` | — | 763B tersimpan; aktif tidak terbaca | S |
| Nemotron-Labs-Cascade-3-30B-A3B (2026-12-18) | 128 | 6 | 1 | — | — | 31,6B / 3B (nama) | S |

**Tren yang terbaca dari tabel (hitung scout).** Porsi expert aktif turun: Mixtral 25% → Qwen3 6,3% → DeepSeek-V3 3,1% → Kimi K2 2,1% → Qwen3.5/3.8 2,0% → Kimi K3 1,8% → DeepSeek-V4 1,6%. Porsi parameter aktif flagship 2026 berkisar 3–5% (V4-Pro 3,1%; K3 3,7%; Qwen3.8 4,0%; Mistral Large 4 5,2%; MiniMax-M3 5,4%). Shared expert kembali (Qwen3 tanpa shared → Qwen3.5+ punya 1). Skor router bergeser dari softmax ke sigmoid/softplus. Skema tanpa auxiliary loss (`noaux_tc`) dipakai DeepSeek, Kimi, GLM. Beberapa layer pertama sering dense.

### 2C. Trade-off training dan serving (dengan sumber)
- **Keseimbangan beban vs spesialisasi.** Auxiliary loss mengganggu objektif utama → DeepSeek menyetel bias per expert (2408.15664; dipakai V3, 2412.19437) (S\*). Qwen3 memilih "global-batch load balancing loss ... to encourage expert specialization" (2505.09388, S).
- **Stabilitas.** ST-MoE (router z-loss) dan Switch (capacity factor, token dropping) adalah rujukan klasik (S\*).
- **Komunikasi antar-GPU.** Routing dibatasi per grup/node: cfg DeepSeek-V2 `topk_group` 3 dari 8, V3 4 dari 8 (S); alasan node-limited ada di paper V3 (S\*).
- **Memori vs komputasi saat serving.** Memori mengikuti parameter total, komputasi mengikuti parameter aktif: gpt-oss-120b 116,8B total tetapi 5,1B aktif (S). Bobot Kimi K3 sekitar 1,4–1,6 TB menurut dua sumber sekunder yang berbeda angka (R, §9).
- **Kuantisasi per jenis modul.** DeepSeek-V4: `expert_dtype: fp4` di dalam checkpoint FP8; gpt-oss: MXFP4 kecuali attention, router, embedding, `lm_head` (`modules_to_not_convert`); GLM-5.4: `mxfp8` (cfg, S).
- **Klaim vendor.** Kimi K3 card: Stable LatentMoE 16/896 memberi "approximate 2.5× improvement in overall scaling efficiency over Kimi K2" (S, klaim belum direplikasi).
- **Sumbu sparsity baru.** Engram menyebut "conditional memory" (lookup) sebagai pelengkap "conditional computation" (MoE) dan melaporkan "U-shaped scaling law" untuk pembagian anggaran keduanya (abstrak 2601.07372, S).

## 3. Tabel konfigurasi model terbuka

Asal nilai: **cfg** = dibaca dari `config.json` pada 2026-12-24 (URL pola `https://huggingface.co/<repo>/raw/main/config.json`) • **API** = metadata `https://huggingface.co/api/models/<repo>` (`safetensors.total`, lisensi, `createdAt` = tanggal repo dibuat, **bukan** tanggal rilis publik) • **hitung** = aritmetika scout dari nilai cfg • **card/paper** = model card atau paper. Semua baris **S** kecuali yang ditandai *mirror*.

### 3A. Model acuan (kecil → besar, 2019–2025)

| Model (repo) | hidden | layer | heads / KV heads | FFN (intermediate) | vocab | max posisi | norm (eps) | aktivasi | skema posisi | parameter (`safetensors.total`) | lisensi |
|---|---|---|---|---|---|---|---|---|---|---|---|
| GPT-2 small (`openai-community/gpt2`) | 768 | 12 | 12 / – (MHA) | 3072 = 4×n_embd (default kode, tidak tertulis di cfg) | 50257 | 1024 (`n_positions`) | LayerNorm 1e-5 | `gelu_new` | learned absolute (tabel `wpe`; dari kode, bukan cfg) | 137.022.720 tersimpan; **124.439.808** parameter asli (hitung; selisih 12.582.912 = 12 buffer causal-mask 1024×1024) | mit |
| Llama 3.1 8B Instruct (`meta-llama/…` gated 401 → cfg dari *mirror* `unsloth/Meta-Llama-3.1-8B-Instruct`) | 4096 | 32 | 32 / 8 | 14336 | 128256 | 131072 | RMSNorm 1e-5 | `silu` (SwiGLU) | RoPE θ=500000 | 8.030.261.248 (API repo resmi; hitung cocok persis) | llama3.1 |
| Qwen3-0.6B (`Qwen/Qwen3-0.6B`) | 1024 | 28 | 16 / 8 (head_dim 128) | 3072 | 151936 | 40960 | RMSNorm 1e-6 | `silu` | RoPE θ=1e6 | 751.632.384 tersimpan; **596.049.920** unik (tied embedding tersimpan dua kali; hitung) | apache-2.0 |
| Qwen3-32B (`Qwen/Qwen3-32B`) | 5120 | 64 | 64 / 8 | 25600 | 151936 | 40960 | RMSNorm 1e-6 | `silu` | RoPE θ=1e6 | 32.762.123.264 | apache-2.0 |
| Qwen3-235B-A22B (`Qwen/Qwen3-235B-A22B`) | 4096 | 94 | 64 / 4 | expert 1536 × 128 expert (top-8) | 151936 | 40960 | RMSNorm 1e-6 | `silu` | RoPE θ=1e6 | 235.093.634.560 | apache-2.0 |
| Gemma 3 4B-it (`google/gemma-3-4b-it` gated 401 → cfg dari *mirror* `unsloth/gemma-3-4b-it`) | 2560 | 34 | 8 / 4 (head_dim 256) | 10240 | 262208 | 131072 | RMSNorm 1e-6 | `gelu_pytorch_tanh` (GeGLU) | RoPE θ global 1e6 / lokal 1e4; `sliding_window` 1024, `sliding_window_pattern` 6 (5 lokal : 1 global) | 4.300.079.472 (API resmi; termasuk vision encoder; 256 token per gambar) | gemma |
| Gemma 4 31B-it (`google/gemma-4-31B-it`, tidak gated) | 5376 | 60 | 32 / 16 (head_dim 256, `global_head_dim` 512) | 21504 | 262144 | 262144 | RMSNorm 1e-6 | `gelu_pytorch_tanh` | RoPE: layer full θ=1e6 + `partial_rotary_factor` 0.25; layer sliding θ=1e4; 50 sliding (window 1024) + 10 full; `final_logit_softcapping` 30 | 31.273.088.876 | apache-2.0 |
| DeepSeek-V3 (`deepseek-ai/DeepSeek-V3`) | 7168 | 61 | 128 / MLA (`kv_lora_rank` 512, `q_lora_rank` 1536, `qk_nope_head_dim` 128 + `qk_rope_head_dim` 64, `v_head_dim` 128) | dense 18432 (3 layer pertama), expert 2048 × (256 routed + 1 shared), top-8 | 129280 | 163840 | RMSNorm 1e-6 | `silu` | RoPE θ=1e4 + YaRN factor 40 (asal 4096) | 684.489.845.504 (termasuk modul MTP, `num_nextn_predict_layers` 1; paper: 671B / 37B aktif, S\*) | (field lisensi API kosong) |
| gpt-oss-20b (`openai/gpt-oss-20b`) | 2880 | 24 | 64 / 8 (head_dim 64) | expert 2880 × 32 expert, top-4 | 201088 | 131072 | RMSNorm 1e-5 | `silu` (SwiGLU, `swiglu_limit` 7) | RoPE θ=150000 + YaRN factor 32 (`initial_context_length` 4096); 12 layer sliding (window 128) berselang 12 full | 20.914.757.184 (hitung cocok persis); 120b: 36 layer, 128 expert, 116.829.156.672 | apache-2.0 |
| Mistral 7B v0.3 (`mistralai/Mistral-7B-v0.3`) | 4096 | 32 | 32 / 8 | 14336 | 32768 | 32768 | RMSNorm 1e-5 | `silu` | RoPE θ=1e6; `sliding_window` null | 7.248.023.552 | apache-2.0 |
| Mistral Small 3.2 24B (`mistralai/Mistral-Small-3.2-24B-Instruct-2506`) | 5120 | 40 | 32 / 8 | 32768 | 131072 | 131072 | RMSNorm 1e-5 | `silu` | RoPE θ=1e9; vision `spatial_merge_size` 2 | 24.011.361.280 | apache-2.0 |
| SmolLM2-135M (`HuggingFaceTB/SmolLM2-135M`) | 576 | 30 | 9 / 3 | 1536 | 49152 | 8192 | RMSNorm 1e-5 | `silu` | RoPE θ=100000 | 134.515.008 (hitung cocok persis; tied) | apache-2.0 |
| SmolLM3-3B (`HuggingFaceTB/SmolLM3-3B`) | 2048 | 36 | 16 / 4 | 11008 | 128256 | 65536 | RMSNorm 1e-6 | `silu` | RoPE θ=5e6; **NoPE** tiap layer ke-4 (`no_rope_layers`: 9 dari 36 bernilai 0) | 3.075.098.624 | apache-2.0 |
| Phi-4-mini-instruct (`microsoft/Phi-4-mini-instruct`) | 3072 | 32 | 24 / 8 | 8192 | 200064 | 131072 | RMSNorm 1e-5 | `silu` | RoPE θ=1e4, `partial_rotary_factor` 0.75, scaling `longrope` (asal 4096) | 3.836.021.760 | mit |

### 3B. Flagship open-weight 2026 (semua cfg + API dibuka; S)

| Model (repo dibuat) | hidden / layer | sequence mixer (dari `layer_types` dsb.) | MoE (expert / aktif / shared; dim expert) | vocab / max posisi | fitur lain di cfg/card | total tersimpan | lisensi |
|---|---|---|---|---|---|---|---|
| Qwen3.5-397B-A17B (2026-02-16) | 4096 / 60 | 45 `linear_attention` + 15 `full_attention` (pola 3:1); heads 32 / KV 2 | 512 / 10 / shared (dim 1024) | 248320 / 262144 | — | 403.397.928.944 | apache-2.0 |
| Gemma 4 26B-A4B-it (2026-03-11) | 2816 / 30 | 25 sliding (1024) + 5 full | 128 / top-8; expert 704 + cabang dense 2112 | 262144 / 262144 | vision 280 soft token/gambar | 25.805.936.206 | apache-2.0 |
| Gemma 4 E2B-it (2026-03-02) | 1536 / 35 | 28 sliding + 7 full; KV heads 1 | dense | 262144 / 131072 | `num_kv_shared_layers` 20; `hidden_size_per_layer_input` 256; audio encoder | 5.123.178.051 | apache-2.0 |
| DeepSeek-V4-Pro (2026-04-22) | 7168 / 61 | KV heads 1, head_dim 512; `compress_ratios`: 31×128 + 30×4 (+1×0); `index_topk` 1024; `sliding_window` 128 | 384 / 6 / 1; 3072; skor `sqrtsoftplus` | 129280 / 1.048.576 | `hc_mult` 4 + `hc_sinkhorn_iters` 20 (mHC); `num_hash_layers` 3; MTP 1; `expert_dtype` fp4 | 1.598.839.674.782 (abstrak paper: 1,6T / 49B aktif) | mit |
| DeepSeek-V4-Flash (2026-04-22) | 4096 / 43 | `compress_ratios`: 21×4 + 20×128 + 3×0 | 256 / 6 / 1; 2048 | 129280 / 1.048.576 | — | 290.944.616.402 (abstrak: 284B / 13B aktif) | mit |
| MiniMax-M3 (2026-06-02) | 6144 / 60 | GQA 64 / 4 + MiniMax Sparse Attention pada 57 dari 60 layer (blok 128, top-k 16 blok); QK-norm `per_head` | 128 / 4 / 1; 3 layer awal dense (12288) | 200064 / 1.048.576 | `num_mtp_modules` 7; video `temporal_patch_size` 2 | 427.040.140.160 (card: ~428B / ~23B aktif) | minimax-community |
| Kimi K3 (2026-06-13) | 7168 / 93 | 69 layer KDA + 24 layer full attention gaya MLA (`mla_use_nope` true); 96 heads | 896 / 16 / 2; `routed_expert_hidden_size` 3584 (LatentMoE) | 163840 / 1.048.576 | `attn_res_block_size` 12 (AttnRes); aktivasi `situ` | 2.779.931.837.184 | Kimi K3 License (kustom) |
| Qwen3.8-2.4T-A95B (2026-08-08) | 8192 / 92 | 69 Gated DeltaNet + 23 Gated Attention (64 Q / 4 KV) | 512 / 10 / 1; 2048 | 248320 / 262.144 (card: dapat diperluas ke 1.010.000) | MTP | 2.446.182.725.504 | kustom (`qwen3.8-max`) |
| Step-5-Preview (2026-09-20) | 4096 / 92 | sliding (window 512) : full ≈ 3:1 + `sparse_config` | 352 / 8 / shared (dim 1536) | 128896 / 1.048.576 | MTP 3 | 604.339.504.832 (card: 600B / 27B aktif) | other |
| Mistral Large 4 (2026-09-30) | 6144 / 72 | 72 `indexed_attention` (KV laten `kv_lora_rank` 512, `index_topk` 2048); NoPE pada 18 dari 72 layer | 128 / 4 / 1; 6144; 1 layer dense | 204800 / 1.048.576 | vision Pixtral (RoPE axial); `final_logit_softcapping` 30 | card: ~1T / 49B aktif (52B dgn embedding+output); API tidak memberi total | Mistral Ecosystem Open-Weight License |
| GLM-5.4 (2026-12-01) | 6144 / 78 | 78 `indexed_attention` (`index_topk` 2048; indexer 21 full + 57 shared); field loop: prelude 26, loop 28 × 2 cycle, coda 24 | 256 / 8 / 1; 2048; 3 layer awal dense | 154880 / 1.048.576 | MTP 1; vision 24 layer | 753.985.860.610 | other |
| Qwen4-35B-A3B (2026-12-03) | 2048 / 40 | 30 Gated DeltaNet + 10 Qwen Sparse Attention (16 Q / 2 KV; indexer budget 2048 token) | 256 / 8 / 1; 512 | 248320 / 1.048.576 | n-gram embedding 10.000.000 (20B param); MTP 1 layer (2B); gated residual 4 cabang | 56.823.261.843 (= 35B + 20B + 2B) | apache-2.0 |
| DeepSeek-V4.1-Flash-1214 (2026-12-12) | 5120 / 40 | KV heads 1, head_dim 512; `compress_ratios` {0:5, 1:20, 2:18}; `index_topk` 512 | 384 / 6 / 1; 2304 | 129280 / 1.048.576 | Engram: `engram_layer_ids` [1,14], ±384 juta baris per tabel, n-gram ≤4; vision encoder 32 layer; MTP 3 | 763.205.315.794 | mit |
| Nemotron-Labs-Cascade-3-30B-A3B (2026-12-18) | 2688 / 52 | `hybrid_override_pattern` 52 huruf: 23 M + 23 E + 6 * (arsitektur `NemotronH`, field `mamba_*`) | 128 / 6 / 1; aktivasi `relu2` | 131072 / 1.048.576 | — | 31.577.937.344 | openmdw-1.1 |

### 3C. Validasi hitung (bahan lab — angka scout, bukan angka sumber)
- **Dekomposisi parameter cocok persis** dengan `safetensors.total` untuk: GPT-2 (124.439.808 + buffer), SmolLM2-135M (134.515.008), Llama 3.1 8B (8.030.261.248), Mixtral-8x7B (46.702.792.704), Qwen3-30B-A3B (30.532.122.624), gpt-oss-20b (20.914.757.184). Rumus per layer gaya Llama: `attn = d·(H·hd) + 2·d·(KV·hd) + (H·hd)·d`; `SwiGLU = 3·d·ffn`; `norm = 2·d`; ditambah embedding (×2 bila tidak tied) dan norm akhir.
- Temuan saat mencocokkan: Qwen3 punya `q_norm`/`k_norm` (2 × head_dim per layer → QK-norm); gpt-oss punya bias di attention, expert dan router serta 64 parameter ekstra per layer (= 1 per head); Qwen3-0.6B menyimpan `lm_head` terpisah walau `tie_word_embeddings: true`.
- **KV cache per token (fp16/bf16)** = `2 × layer × KV_heads × head_dim × 2 byte`: GPT-2 36 KiB • SmolLM2-135M 22,5 KiB • gpt-oss-20b 48 KiB • Qwen3-0.6B 112 KiB • Llama 3.1 8B / Mistral 7B / Phi-4-mini 128 KiB • Gemma 3 4B 136 KiB • Qwen3-235B 188 KiB • Qwen3-32B 256 KiB. Llama 3.1 8B pada 131.072 token = 16 GiB. MLA DeepSeek-V3: `(512 + 64) × 61 × 2 byte` = 68,6 KiB/token (MHA 128 head × 128 dim setara ≈ 3,8 MiB). Layer sliding-window hanya menyimpan W token terakhir.
- **Parameter aktif MoE (hitung)**: Mixtral 12,88B dari 46,70B (paper: "13B"); gpt-oss-20b 3,61B (attention + 4 expert + router + unembedding; model card: 3,6B); Qwen3-30B-A3B ≈ 2,73B tanpa embedding.

## 4. Arsitektur alternatif & hibrida

| Keluarga | Ide inti (satu kalimat) | Paper kunci (arXiv ID, tgl) | Status Desember 2026 | K |
|---|---|---|---|---|
| SSM: Mamba, Mamba-2, Mamba-3 | State berukuran tetap yang diperbarui selektif; biaya linear, memori konstan | 2312.00752 (2023-12-01); 2405.21060 (2024-05-31); Mamba-3 2603.15569 (2026-03-16) | Riset aktif. **Dikirim sebagai hibrida**: keluarga NVIDIA Nemotron-H (cfg `NemotronHForCausalLM`, field `mamba_*`; Cascade-3-30B-A3B, 2026-12-18). Mamba murni tidak terlihat di flagship. | S |
| Linear attention delta-rule: Gated DeltaNet, KDA | RNN berstate matriks, diperbarui dengan delta rule + gating; dipasang 3:1 dengan attention | 2412.06464 (2024-12-09); Kimi Linear 2510.26692 (2025-10-30; klaim penulis: "for the first time, outperforms full attention under fair comparisons") | **Dikirim di flagship**: Qwen3.5 (2026-02), Qwen3.8, Qwen4, Kimi K3 (§3B) | S |
| RWKV | RNN dengan time-mixing mirip attention | RWKV-5/6 2404.05892 (2024-04-08); RWKV-7 "Goose" 2503.14456 (2025-03-18) | Proyek komunitas; kabar RWKV-8 tidak ditemukan | S\* |
| xLSTM | LSTM dengan exponential gating + memori matriks | 2405.04517 (2024-05-07); xLSTM 7B 2503.13427 (2025-03-17) | Riset; tidak ditemukan rilis skala LLM baru di 2026 | S\* |
| Diffusion LM | Banyak token dihasilkan paralel lewat denoising berulang, bukan kiri-ke-kanan | SEDD 2310.16834; MDLM 2406.07524; LLaDA 2502.09992 (2025-02-14); Block Diffusion 2503.09573; Mercury 2506.17298 (2025-06-17); Dream 7B 2508.15487; survei 2508.10875 | **Dikirim**, masih di bawah AR dalam kualitas — rincian di bawah tabel | S\* |
| Latent reasoning (Coconut) | Hidden state terakhir diumpankan balik sebagai "continuous thought", tanpa di-decode ke token | 2412.06769 (2024-12-09, Meta); survei 2507.06203 | Riset | S\* |
| Recurrent-depth mungil: HRM, TRM, URM | Jaringan sangat kecil mengulang komputasi + loop penyempurnaan jawaban untuk teka-teki | HRM 2506.21734 (2025-06-26); TRM 2510.04871 (2025-10-06); URM 2512.14693 (2025-12-16) | Riset; kritik keras (di bawah tabel) | S\* |
| Loop Transformer di flagship | Sebagian blok layer dijalankan berulang (weight reuse) | card GLM-5.4: "our first flagship model built on the Loop Transformer architecture"; cfg `loop_prelude_layers` 26, `loop_layers` 28, `loop_cycles` 2, `loop_coda_layers` 24 | **Dikirim** (open-weight, 2026-12-01); cara kerja persis belum diverifikasi (§9) | S |
| Memori saat inferensi: Titans, Miras, Hope | Modul memori yang terus belajar saat test time, dipicu "surprise" | Titans 2501.00663 (2024-12-31); Miras 2504.13173 (2025-04-17); Nested Learning + "Hope" (NeurIPS 2025; blog Google Research 2025-11-07) | Riset; pemakaian produk tidak ditemukan | S |
| Memori statis: Engram | Tabel embedding N-gram ber-hash sebagai "conditional memory" | 2601.07372 (2026-01-12) | **Dikirim**: DeepSeek-V4.1-Flash, Qwen4 | S |
| Jalur residual baru: mHC, AttnRes | Residual stream dilebarkan/diatur ulang; AttnRes mengambil representasi antar-layer secara selektif (R) | mHC 2512.24880 (2025-12-31); AttnRes: laporan teknis Kimi K3 (PDF GitHub, belum dibuka) | **Dikirim**: DeepSeek-V4 (mHC), Kimi K3 (AttnRes) | S / R |
| Byte-level: BLT | Patch byte dinamis berbasis entropi menggantikan tokenizer | 2412.09871 (2024-12-13, Meta) | Riset | S\* |
| JEPA untuk bahasa | Memprediksi di ruang embedding, bukan token | LLM-JEPA 2509.14252 (2025-09-11); VL-JEPA 2512.10942 (2025-12-11); V-JEPA 2 2506.09985 | Riset; LeCun mendirikan AMI Labs (R) | S\* |
| Encoder-free multimodal | Patch gambar dan audio mentah langsung masuk ke decoder | Gemma 4 12B: "unified, encoder-free architecture ... ingests raw audio and image patches" (abstrak 2607.02770) | **Dikirim** | S |
| Differential Transformer, nGPT | Attention selisih dua softmax; semua vektor di hypersphere | 2410.05258; 2410.01131 | Riset; tidak terlihat di cfg flagship | S\* |

**Diffusion LM — status per produk.** Mercury (Inception): API komersial; Mercury 2 diluncurkan 2026-02-24 (R). Gemini Diffusion: halaman DeepMind masih menulis "currently available as an experimental demo" (S, https://deepmind.google/models/gemini-diffusion/). **DiffusionGemma** (Google; repo `google/diffusiongemma-26B-A4B-it` 2026-06-09; Apache-2.0; laporan 2608.00146, 2026-07-31): hasil fine-tune Gemma 4 26B-A4B, "iteratively refines blocks of 256 tokens in parallel" (S); kualitasnya di bawah Gemma 4 26B-A4B pada enam benchmark yang ditampilkan (R). Open-weight lain (S, daftar repo): LLaDA-8B (MIT), iLLaDA-8B (2026-06), LLaDA-MoE-v2-30B-A3B (2026-08), Nemotron-Labs-Diffusion-14B (2026-04-22).

**Kritik HRM/TRM.** ARC Prize (https://arcprize.org/blog/hrm-analysis, S): arsitektur "hierarchical" berdampak minimal dibanding transformer seukuran; yang menentukan adalah "outer loop" refinement dan augmentasi data; skor HRM di ARC-AGI-2 hanya 2%. Kritik lain: 2510.00355 (HRM), 2512.11847 dan 2511.02886 (TRM) (S\*). TRM: satu jaringan 2 layer, sekitar 7M parameter, 45% ARC-AGI-1 dan 8% ARC-AGI-2 (R).

**Ringkasan status.** Sudah masuk model yang dirilis: linear attention hibrida, sparse attention, Engram, mHC/AttnRes, loop (GLM-5.4), diffusion (Mercury, DiffusionGemma), SSM hibrida (Nemotron), encoder-free (Gemma 4 12B). Masih riset murni: RWKV/xLSTM skala besar, HRM/TRM, Titans/Hope, BLT, JEPA untuk bahasa, Coconut.

## 5. Multimodal

### 5a. Pola desain vision–language model

| Pola | Contoh dan bukti | K |
|---|---|---|
| Encoder vision + projector + LLM | LLaVA 2304.08485 (MLP projector); BLIP-2 2301.12597 (Q-Former); Flamingo 2204.14198 (resampler + cross-attention) | S\* |
| Vision encoder | CLIP 2103.00020; SigLIP 2303.15343; SigLIP 2 2502.14786 (varian NaFlex untuk rasio aspek asli: repo `google/siglip2-so400m-patch16-naflex-jax`) | S\* |
| Resolusi native/dinamis | Qwen2-VL 2409.12191; Qwen2.5-VL 2502.13923; NativeRes-LLaVA 2506.12776; kompresi di dalam ViT: LLaVA-UHD v3 2511.21150 dan v4 2605.08985 (2026-05-09); CoVisco 2609.39924 (encoder codec-native, 2026-09-30) | S\* |
| Kompresi token | Patch-merge 2×2 (`spatial_merge_size` 2: Mistral Small 3.2, Qwen4, GLM-5.4, MiniMax-M3); jumlah soft token per gambar di cfg (Gemma 3: 256; Gemma 4: 280); DeepSeek-V4.1 `downsample_ratio` 3 dan `max_image_tokens` 1024; video `temporal_patch_size` 2 | S (cfg) |
| Posisi gambar/video | M-RoPE di LLM (`mrope_section`: Qwen3.8/Qwen4, GLM-5.4); RoPE axial di encoder Pixtral (Mistral Large 4) | S (cfg) |
| Multimodal native sebagai default | Semua flagship terbuka 2026 di §3B bertipe `*ForConditionalGeneration` dengan `vision_config`: Kimi K3, DeepSeek-V4.1-Flash, Qwen4, GLM-5.4, Mistral Large 4, MiniMax-M3, Step-5, Gemma 4 | S (cfg) |
| Encoder-free vs tetap pakai encoder | Gemma 4 12B encoder-free (S); Seed1.5-VL 2505.07062 sengaja tetap memakai encoder demi kompresi (R) | S / R |

### 5b. Audio dan speech real-time

| Model | Organisasi | Tgl | Desain | Lisensi / bobot | K |
|---|---|---|---|---|---|
| Moshi | Kyutai | 2024-09-17 (2410.00037) | full-duplex speech–text, multi-stream, codec Mimi | CC-BY-4.0 (`kyutai/moshiko-pytorch-bf16`) | S |
| Qwen2.5-Omni | Alibaba | 2025-03-26 (2503.20215) | Thinker–Talker | `Qwen/Qwen2.5-Omni-7B` | S\* |
| Qwen3-Omni | Alibaba | 2025-09-22 (2509.17765) | Thinker–Talker, keduanya MoE (R) | Apache-2.0 (`Qwen/Qwen3-Omni-30B-A3B-Instruct`) | S |
| Qwen3.5-Omni | Alibaba | 2026-04-17 (2604.15804) | "scales to hundreds of billions of parameters", konteks 256k, >100 juta jam audio-visual (abstrak); Hybrid-Attention MoE (R) | bobot tidak terlihat di daftar HF Qwen (§9) | S |
| MiniCPM-o 4.5 | OpenBMB | 2026-04-30 (2604.27393); repo 2026-02-03 | full-duplex omni untuk perangkat tepi; 9,37B param | Apache-2.0 | S |
| DuplexOmni | — | 2026-06-08 (2606.09186) | "interaction layer" + "thinking layer" berjalan asinkron paralel | janji rilis bobot (R) | S |
| NemotronLabs VoiceChat 11B | NVIDIA | repo 2026-07-29 | speech-to-speech full-duplex end-to-end (R) | open weights (repo) | S (repo) |
| Fish Audio Realtime1-Mini | Fish Audio | repo 2026-12-11 | repo `-thinker` dan `-atd`; layanan hosted memakai lapisan suara proprietary (R) | open weights (repo) | S (repo) |
| Gemma 4 E2B / E4B / 12B | Google | 2026 | audio input native pada model kecil (card) | Apache-2.0 | S |

Catatan untuk M32: konsep speech tokenizer (semantic vs acoustic token, RVQ codec, decoder streaming) paling rapi dirujuk dari paper Moshi dan laporan Qwen-Omni (S\*). Serving full-duplex: blog vLLM-Omni 2026-11-26 (R).

### 5c. Generasi gambar di dalam LLM

| Pendekatan | Contoh | K |
|---|---|---|
| Autoregressive token gambar diskret | Chameleon 2405.09818 (2024-05-16); Janus 2410.13848 dan Janus-Pro 2501.17811 (MIT); VAR 2404.02905 | S\* |
| Autoregressive + head kontinu/diffusion | MAR 2406.11838; Transfusion 2408.11039; BLIP3o-NEXT 2510.15857; HunyuanImage 3.0 2509.23951 (2025-09-28; 83,0B param tersimpan; lisensi Tencent Hunyuan Community); UniDDT 2606.16255 menyebut arus utama model terpadu = hibrida AR–diffusion (R) | S\* |
| Diffusion/flow terpisah dengan LLM/VLM sebagai text encoder | Qwen-Image 2508.02324; Qwen-Image-2.1 (repo 2026-09-14, lisensi qwen-research); FLUX.3 klein (Black Forest Labs, repo 2026-10-13); MiniMax-H3-Image (repo 2026-11-03) | S (repo) |

**Yang benar-benar diungkap vendor tertutup.** OpenAI: model ID `gpt-image-2`, snapshot `gpt-image-2-2026-04-21`, input teks + gambar, output gambar (S, https://developers.openai.com/api/docs/models/gpt-image-2). Arsitekturnya **tidak diungkap**; menurut The Next Web, OpenAI menolak menyebut diffusion, autoregressive atau hibrida (R). Google: Nano Banana 2 = Gemini 3.1 Flash Image (2026-02-26, R); Nano Banana 3 diumumkan di blog Google (judul dibuka, S; tanggal 2026-12-08, R); arsitektur tidak diungkap. Gemini Omni Flash (Google I/O, 2026-05-19): any-to-any, keluaran klip video sekitar 10 detik dengan audio (R). Kesimpulan untuk kurikulum: ajarkan tiga pola di tabel dari model terbuka; perlakukan klaim tentang arsitektur GPT Image/Nano Banana sebagai spekulasi.

### 5d. Video dan world model
- Fondasi: latent diffusion 2112.10752; DiT 2212.09748; flow matching 2210.02747 (S\*).
- Google: Genie 2402.15391 → Genie 3 (2025-08-05, R) → Project Genie (2026-01, R) → **Genie 4** (blog Google, isi dibuka S; tanggal 2026-10-27 R): audio native, adegan dikemudikan real-time dengan bahasa alami, dibangun di atas Gemini Omni; baru untuk "trusted testers". https://blog.google/innovation-and-ai/models-and-research/google-deepmind/introducing-genie-4/
- Open-weight (S, repo/arXiv): LingBot-World 2601.20540 (2026-01-28); HunyuanVideo-1.5 (2025-11-18); Wan2.2-Animate-2-14B (2026-07-14); MiniMax-H3 (2026-07-28; image-text-to-video; 33,1B param; lisensi komunitas MiniMax); NVIDIA Cosmos3 (repo 2026-10-19).
- World model prediktif di ruang laten untuk planning: V-JEPA 2 2506.09985 (S\*).

### 5e. Vision-language-action (robotika)

| Model | Organisasi | Tgl | Desain | Lisensi / bobot | K |
|---|---|---|---|---|---|
| RT-2 | Google DeepMind | 2023-07-28 (2307.15818) | aksi robot sebagai token teks | tertutup | S\* |
| OpenVLA | Stanford dkk. | 2024-06-13 (2406.09246) | VLM 7,54B param + token aksi | MIT (`openvla/openvla-7b`) | S |
| π0 → π0.5 → **π0.7** | Physical Intelligence | 2024-10-31 (2410.24164); 2025-04-22 (2504.16054); 2026-04-16 (2604.15483) | VLM + action expert flow matching; π0.7: "steerable generalist robotic foundation model" | π0/π0.5 tersedia lewat LeRobot (`lerobot/pi05_*`); bobot π0.7 tidak terverifikasi | S |
| GR00T N1 → **N1.7** | NVIDIA | 2025-03-18 (2503.14734); N1.7 Early Access 2026-04-17 (R) | N1.7: 3B param, "Action Cascade": System 2 = VLM Cosmos-Reason2-2B, System 1 = DiT 32 layer | "open, commercially licensed" (blog HF NVIDIA) | S |
| Gemini Robotics → **Gemini Robotics 2**, ER 2, On-Device 2 | Google DeepMind | 2025-03-25 (2503.20020); 2026-07-30 (blog) | VLA untuk humanoid penuh + model embodied reasoning; kerja sama multi-robot | tertutup | S |

Istilah baru yang perlu dicek agent riset: **WAM** (world-action model) — halaman NVIDIA "State of Robot VLA/WAM Research at ICLR 2027" (R, belum dibuka).

## 6. Riset interpretability 2022–2026

Indeks Anthropic (https://transformer-circuits.pub/, dibuka; daftar 2025–2026 terbaca lengkap) dan halaman tim (https://www.anthropic.com/research/team/interpretability, tanggal terbaca) menjadi sumber baris Anthropic.

| Tonggak | Organisasi, tgl | Sumber | Signifikansi satu baris | Kode/data terbuka | K |
|---|---|---|---|---|---|
| A Mathematical Framework; Towards Monosemanticity; Scaling Monosemanticity; Sparse Crosscoders | Anthropic, 2021–2024 | indeks transformer-circuits.pub | bahasa dasar (residual stream, sirkuit QK/OV); SAE pada model produksi; fitur lintas layer/model | artikel interaktif | S (judul di indeks; tanggal per artikel tidak dicek) |
| Toy Models of Superposition; Induction Heads | Anthropic, 2022-09-21; 2022-09-24 | 2209.10652; 2209.11895 | superposition menjelaskan polysemanticity; induction head sebagai mekanisme in-context learning | — | S\* |
| Sirkuit IOI; grokking | Redwood, 2022-11-01; Nanda dkk., 2023-01-12 | 2211.00593; 2301.05217 | sirkuit utuh pertama di GPT-2 small; algoritma hasil training dibongkar | — | S\* |
| Model editing: ROME, MEMIT | Meng, Bau dkk., 2022-02-10; 2022-10-13 | 2202.05262; 2210.07229 | fakta dilokalisasi dan diedit di bobot MLP | — | S\* |
| Sparse autoencoder (SAE) | Cunningham dkk. 2023-09-15 (2309.08600); OpenAI 2024-06-06 (2406.04093); GDM: Gated 2404.16014, JumpReLU 2407.14435 | arXiv | dictionary learning jadi alat utama 2023–2024 | — | S\* |
| SAE terbuka untuk lab | Gemma Scope 2024-08-09 (2408.05147); **Gemma Scope 2** 2025-12-19 (blog GDM); **SAE Qwen** repo 2026-04-27 | deepmind.google/blog/gemma-scope-2-…; `Qwen/SAE-Res-Qwen3.5-*` | Scope 2: semua ukuran Gemma 3 (270M–27B), ±110 PB data, >1T parameter dilatih; Qwen: SAE residual Qwen3 dan Qwen3.5 | bobot terbuka | S |
| Transcoder; sparse feature circuits | Dunefsky dkk. 2024-06-17; Marks dkk. 2024-03-28 | 2406.11944; 2403.19647 | dari "fitur" ke "sirkuit antar-fitur" | — | S\* |
| Circuit tracing + "On the Biology of a Large Language Model" | Anthropic, 2025-03-27 | transformer-circuits.pub/2025/attribution-graphs/methods.html dan biology.html | attribution graph: komputasi langkah demi langkah Claude 3.5 Haiku | tool open-source 2025-05-29 (anthropic.com/research/open-source-circuit-tracing, R) | S |
| Steering dan persona | ActAdd 2023-08-20 (2308.10248); CAA 2023-12-09 (2312.06681); Persona vectors 2025-07-29 (2507.21509); Assistant axis, Anthropic 2026-01-19 (R) | arXiv; anthropic.com/research/assistant-axis | arah aktivasi untuk memantau dan mengemudikan sifat model | — | S\* |
| Emotion concepts | Anthropic (Sofroniew dkk.), 2026-04 | transformer-circuits.pub/2026/emotions/ | "representations of emotion concepts in Claude Sonnet 4.5 ... causally influence its outputs"; kritik: 2604.13466 | — | S |
| Introspection → activation oracles → Natural Language Autoencoders → "workspace" | Anthropic: 2025-10 (Lindsey); 2025-12; 2026-05 (Fraser-Taliente dkk.); 2026-07 (Gurnee dkk.) | …/2025/introspection/; alignment.anthropic.com/2025/activation-oracles/; …/2026/nla/; …/2026/workspace/ | model melaporkan keadaan internalnya; NLA: "We train Claude to translate its internal state into natural language"; workspace: sekumpulan kecil representasi "privileged" yang bisa dilaporkan dan dikendalikan | — | S |
| Weight-sparse transformers | OpenAI, 2025-11-17 | 2511.13653; repo `openai/circuit-sparsity` (2025-12-11) | melatih model yang sirkuitnya terbaca sejak awal | bobot terbuka | S |
| Peta masalah | Sharkey dkk., 2025-01-27 | 2501.16496 | "Open Problems in Mechanistic Interpretability" | — | S\* |

**Kritik dan hasil negatif (wajib masuk M38).**
- GDM, "Negative Results for SAEs On Downstream Tasks and Deprioritising SAE Research", 2025-03-26 — https://www.alignmentforum.org/posts/4uXCAJNuPKtKBsi28 (S).
- GDM, "A Pragmatic Vision for Interpretability", 2025-12-01: pivot "from ambitious reverse-engineering to a focus on pragmatic interpretability" — https://www.alignmentforum.org/posts/StENzDcD3kpfGJssR (S).
- AxBench 2501.17148 (baseline sederhana mengalahkan SAE untuk steering); sparse probing 2502.16681; metrik auto-interp gagal membedakan transformer terlatih dari acak 2501.17727 (S\*).
- 2026: "Sanity Checks for Sparse Autoencoders: Do SAEs Beat Random Baselines?" 2602.14111 (2026-02-15); "The Dead Salmons of AI Interpretability" 2512.18792 (2025-12-21); "Language Model Circuits Are Sparse in the Neuron Basis" 2601.22594 (2026-01-30); "Causality is Key for Interpretability Claims to Generalise" 2602.16698 (S\*).
- Anthropic sendiri: "When transcoders go awry" (2025-07) dan "Interpretability team priorities update" (2026-12): riset kini diarahkan ke aplikasi safety masa kini, yaitu "monitoring unverbalized misalignment and root-causing unwanted behaviors" (S, indeks).

## 7. Hal baru 2026 di arsitektur & multimodal yang mungkin terlewat

Urut menurut dampak pada kurikulum (rincian dan sumber di §1–§6):
1. **Blok standar bergeser dua kali dalam setahun.** Qwen3.5 (2026-02) membawa hibrida Gated DeltaNet : attention 3:1 ke flagship; Kimi K3 mengikutinya dengan KDA; Qwen4 (2026-12) menambah sparse attention. "LLM = Transformer murni" tidak lagi benar untuk model terbuka teratas.
2. **Sparse/compressed attention untuk konteks 1 juta token**: DSA (DeepSeek-V3.2, akhir 2025) → CSA/HCA (V4, 2026-04) → MSA (MiniMax-M3, 2026-06) → `indexed_attention` (Mistral Large 4, GLM-5.4) → Qwen Sparse Attention.
3. **Open-weight kelas triliun parameter**: DeepSeek-V4-Pro 1,6T (2026-04), Kimi K3 2,8T, Qwen3.8 2,4T (2026-08), Mistral Large 4 1T (2026-09). Lisensinya terbelah: MIT (DeepSeek), Apache-2.0 (Gemma 4, Qwen4-35B), kustom (Kimi K3, Qwen3.8, Mistral Large 4, MiniMax).
4. **Engram**: tabel N-gram raksasa di dalam model (DeepSeek-V4.1-Flash; Qwen4 dengan 20B parameter n-gram) — sumbu sparsity kedua setelah MoE.
5. **Residual stream tidak lagi polos**: mHC (DeepSeek-V4), AttnRes (Kimi K3), gated residual (Qwen4).
6. **Loop Transformer** masuk flagship (GLM-5.4, 2026-12-01).
7. **MTP menjadi komponen standar** dan dipakai untuk speculative decoding (Qwen4: 2B parameter MTP; MiniMax-M3: 7 modul; Kimi K3: drafter EAGLE-3, R). DeepSeek menerbitkan repo `eagle3_*`, `dflash_*`, `dspark_*` (2026-06-28, S daftar repo; fungsi sebagai drafter hanya tafsir nama, §9).
8. **Diffusion LM open-weight dari lab besar**: DiffusionGemma (2026-06), plus LLaDA-MoE-v2 dan Nemotron-Labs-Diffusion.
9. **Gemma 4** (Apache-2.0; E2B, E4B, 12B, 26B-A4B, 31B): varian MoE, audio di model kecil, 12B encoder-free, field per-layer input di E2B (arti belum diverifikasi, §9), repo QAT.
10. **Mamba-3** (2026-03) dan hibrida Mamba + MoE dari NVIDIA.
11. **Optimizer Muon** disebut di abstrak DeepSeek-V4 "for faster convergence" (S) — relevan untuk M05/M16.
12. **Multimodal**: Gemini Omni (2026-05, R), Genie 4 (2026-10), `gpt-image-2` (2026-04), Nano Banana 2 dan 3, Qwen3.5-Omni (2026-04), MiniCPM-o 4.5 dan VoiceChat 11B (full-duplex terbuka), π0.7 (2026-04), GR00T N1.7 (2026-04), Gemini Robotics 2 (2026-07).
13. **Interpretability**: Natural Language Autoencoders (2026-05), paper "workspace" (2026-07), SAE resmi dari Alibaba (2026-04), gelombang kritik SAE (2026-01/02), dan pergeseran prioritas Anthropic (2026-12).
14. **Nama model tertutup yang muncul di tabel benchmark pihak ketiga** (card DeepSeek-V4.1-Flash-1214, S): "GPT 6.2 Sol", "Claude Opus 5.5", "Minimax M4"; juga "Gemini 3.1 Pro" (R). Arsitekturnya tidak dipublikasikan — tugas scout lain/M40.

## 8. Implikasi untuk kurikulum

### 8A. Perubahan pada daftar modul v0

| Modul | Rekomendasi | Dasar |
|---|---|---|
| M06 Tokenisasi | Tambah tabel ukuran vocabulary dari cfg; BLT sebagai riset; kotak "sesudah tokenizer: N-gram embedding (Engram)" dengan rujuk silang ke M19 | §1 |
| M10 Self-attention | Tetap mulai dari MHA; tutup dengan MQA/GQA (baca `num_key_value_heads` dari cfg) | §1, §3 |
| M11 Posisi | Ubah lingkup jadi "sinusoidal → RoPE → NoPE/partial/M-RoPE": θ nyata 1e4–1e9, YaRN, LongRoPE, NoPE tiap layer ke-4, `partial_rotary_factor` | §1 |
| M12 Blok Transformer | Tambah bagian "residual stream 2026": mHC, AttnRes, gated residual; QK-norm; logit soft-capping; SwiGLU vs GeGLU | §1 |
| M13 GPT dari nol | Tambah lab "upgrade GPT-2 → blok Llama-style" lalu cocokkan jumlah parameter dengan cfg | §3C |
| M16 Training skala besar | Tambah Muon, MTP sebagai objektif tambahan, perpanjangan konteks bertahap | §7 |
| M17 | **Pecah dua.** M17a "Efisiensi attention klasik": FlashAttention, GQA, MLA, sliding window, attention sink, KV cache. M17b (**modul baru**) "Attention untuk 1 juta token": linear attention (Gated DeltaNet, KDA), sparse/indexed attention (DSA → CSA/HCA → MSA), kompresi KV | §1, §7 |
| M18 MoE | Tambah shared expert, skor sigmoid/softplus, loss-free balancing, LatentMoE, ultra-sparse, kuantisasi per expert; tabel §2B jadi data kalkulator | §2 |
| M19 | **Pecah dua.** M19a "Anatomi model terbuka 2026" (bedah cfg gpt-oss, Gemma 4, DeepSeek-V4, Kimi K3, Qwen4, GLM-5.4, Mistral Large 4). M19b "Arsitektur alternatif": SSM/Mamba-3, RWKV, xLSTM, diffusion LM (sub-bab besar: sudah ada DiffusionGemma dan LLaDA terbuka), loop/recurrent-depth, memori (Titans/Hope, Engram), BLT, JEPA | §3B, §4 |
| M23 Reasoning | Masukkan latent reasoning (Coconut) dan HRM/TRM beserta kritik ARC Prize; tidak perlu modul sendiri | §4 |
| M24 Decoding | Tambah speculative decoding dengan drafter MTP/EAGLE-3 dan decoding diffusion per blok | §4, §7 |
| M31 VLM | Susun menurut pola §5a; tekankan "multimodal native = default 2026" dan encoder-free | §5a |
| M32 Audio | Thinker–Talker (Qwen-Omni), full-duplex (Moshi, MiniCPM-o 4.5, VoiceChat), speech tokenizer | §5b |
| M33 | Terlalu padat → **pecah.** M33a "Generasi gambar & video terpadu" (tiga pola §5c; pisahkan yang diungkap vendor dari spekulasi). M33b "World model & VLA" (Genie 4, V-JEPA 2, π0.7, GR00T N1.7, Gemini Robotics 2) | §5c–e |
| M34 Kuantisasi | Tambah format rilis FP8/FP4/MXFP4 per jenis modul dan repo QAT Gemma 4 | §2C |
| M35 Serving | Tambah serving konteks 1 juta token, sparse attention, MoE kelas triliun; vLLM dan SGLang disebut sebagai jalur resmi di card GLM-5.4 dan MiniMax-M3 | §3B |
| M37 / M38 | M37: superposition, induction head, IOI, model editing, steering klasik. M38: SAE → transcoder/crosscoder → attribution graph → introspection/NLA, plus bagian kritik wajib; lab memakai Gemma Scope 2, SAE Qwen, tool circuit tracing | §6 |
| M40 Frontier 2026 | Pakai tabel §3B + peta lisensi; nyatakan terang bahwa arsitektur model tertutup tidak dipublikasikan | §7 |
| Dirampingkan | Differential attention, nGPT, ALiBi cukup satu kotak "varian yang tidak diadopsi flagship" di M17a | §1 |

### 8B. Ide lab interaktif (angka dari cfg resmi; nilai uji ada di §3C)
1. **Penghitung parameter "harus persis"**: jumlahkan per komponen sampai sama dengan `safetensors.total` (GPT-2, SmolLM2-135M, Llama 3.1 8B, Mixtral, Qwen3-30B-A3B, gpt-oss-20b). Jebakan edukatif: buffer causal-mask GPT-2 dan `lm_head` ganda Qwen3-0.6B.
2. **Kalkulator KV cache**: slider panjang konteks × model; bandingkan MHA, GQA, MLA, sliding window; tampilkan 16 GiB untuk Llama 3.1 8B pada 131.072 token.
3. **Kalkulator MoE**: total vs aktif, porsi expert aktif (25% → 1,6%), memori vs komputasi; data §2B.
4. **Peta pola layer** dari `layer_types`: Gemma 3/4 (5:1), gpt-oss (1:1), Qwen3.5–Qwen4 (3 linear : 1 attention), Step-5, pola huruf Nemotron.
5. **RoPE playground** dengan θ nyata (1e4, 1e5, 5e5, 1e6, 1e7, 1e9), `partial_rotary_factor`, faktor YaRN.
6. **Porsi embedding** (hitung): GPT-2 31,0%; Qwen3-0.6B 26,1%; SmolLM2-135M 21,0%; Llama 3.1 8B 13,1%; Qwen4-35B-A3B: 20B dari 56,8B tersimpan adalah n-gram embedding (35%).
7. **Simulator router MoE**: softmax vs sigmoid, auxiliary loss vs bias dinamis, lihat distribusi beban expert.
8. **Sparse attention mini**: indexer memilih top-k blok dengan parameter nyata (MiniMax-M3: blok 128 token, top-k 16 blok; DeepSeek-V4: kompresi 4× dan 128×).
9. **AR vs diffusion decoding**: animasi kiri-ke-kanan vs penyempurnaan blok 256 token (DiffusionGemma).
10. **Linimasa blok standar** 2017 → 2019 → 2023 → 2026 yang komponennya bisa di-toggle (tabel generasi §1).

## 9. Belum terverifikasi & sumber yang bertentangan

**Belum terverifikasi**
- **Kimi K3**: tanggal rilis (repo dibuat 2026-06-13; galeri Raschka menulis 2026-07-27, R); laporan teknis (PDF di GitHub `MoonshotAI/Kimi-K3`) belum dibuka; ukuran bobot 1,4 TB vs 1,56 TB (dua sumber sekunder); klaim K3.1 Pro mengganti Gated MLA dengan "gated DSA" (antar-blog bertentangan, R); definisi aktivasi `situ`.
- **DeepSeek-V4 / V4.1**: yang dibaca hanya abstrak, cfg dan blog HF. Arti `num_hash_layers`, `dspark_*`, `compress_ratios` bernilai {0,1,2} pada V4.1, dan cara Engram dipasang di V4.1 belum dibaca dari paper. Parameter aktif V4.1-Flash tidak terbaca. Total V4-Flash: API 290,9B vs abstrak 284B. Repo `eagle3_*`, `dflash_*`, `dspark_*` ditafsirkan sebagai drafter hanya dari namanya.
- **GLM-5.4**: semantik loop (prelude/loop/cycles/coda), parameter aktif, isi lisensi "other"; blog z.ai tidak terbaca (halaman JavaScript).
- **Gemma 4**: tanggal rilis publik (repo dibuat 2026-03-02 dan 2026-03-11; Raschka mencatat 2026-04-02, R); arti "E" pada E2B dan field `hidden_size_per_layer_input`; tafsir "cabang dense paralel" pada 26B-A4B.
- **Nemotron Cascade-3**: arti huruf pola (dugaan konvensi NemotronH: M = Mamba, * = attention, E = MoE).
- **Mirror**: cfg Llama 3.1 8B, Gemma 3 4B dan Llama 4 Scout dibaca dari repo `unsloth/*` karena repo resmi gated (HTTP 401). Llama 4: adanya shared expert dan total Maverick (~400B) hanya R.
- **Kimi K2**: parameter aktif (32B menurut ingatan scout; model card tidak dibuka ulang).
- **Qwen3.5-Omni**: ketersediaan bobot dan rincian Thinker–Talker (R).
- **Mercury 2** (2026-02-24) dan tanggal pengumuman awal Gemini Diffusion: R.
- **Gambar**: arsitektur `gpt-image-2`, GPT Image 1.5, Nano Banana 2/3 tidak diungkap; label "autoregressive" hanya dari blog/survei pihak ketiga.
- **Video**: Sora 2 disebut "discontinued" oleh sumber sekunder, pengumuman OpenAI tidak ditemukan; tidak ada kabar Veo 4; rincian Gemini Omni hanya R.
- **Angka dari ringkasan pencarian saja**: TRM 45% / 8%; Mamba-3 +0,6 dan +1,2 poin terhadap Gated DeltaNet pada skala 1,5B.
- **Pencarian kosong** (bukan bukti tidak ada): RWKV-8, xLSTM 2026, penerus Moshi, GR00T N2.
- "Tidak diadopsi" untuk differential attention dan ALiBi hanya berarti tidak terlihat di cfg yang dibuka.
- **Tidak dibuka**: survei preprints.org 202610.1532; halaman NVIDIA "VLA/WAM ICLR 2027"; isi laporan Qwen-Omni; blog C. Potts (2026-06) tentang SAE.
- `createdAt` di HF = tanggal repo dibuat; rilis publik bisa beberapa minggu kemudian.
- Arsitektur internal model tertutup 2026 (GPT 6.x, Claude 5.x, Gemini 3.x): tidak ada sumber primer.

**Sumber yang bertentangan**
- "Open-weight terbaik Desember 2026" berbeda antar-agregator (Kimi K3.1 Pro, DeepSeek-V4.1-Flash-1214, GLM-5.3) → jangan dikutip sebagai fakta.
- Tanggal Qwen4-35B-A3B: repo HF 2026-12-03, Wikipedia 2026-12-04 (R).
- Gemini Omni: sebagian sumber menyebutnya dibangun di atas Veo; Google menyebutnya bukan pembaruan Veo (R).
