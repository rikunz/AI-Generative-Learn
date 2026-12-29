# S3 — Toolchain, resep training & praktik inference LLM (state Desember 2026)
> Catatan pramuka untuk perencanaan • Tanggal: 2026-12-24 • Status: parsial (ditutup; §9–§10 dialihkan)

Legenda keyakinan: **S** = sumber primer yang dibuka langsung (PyPI JSON, GitHub API/README/kode sumber, dokumentasi resmi, paper) • **R** = hanya sumber sekunder (hasil mesin pencari, blog pihak ketiga). Semua tanggal dalam format YYYY-MM-DD. Yang tidak bisa diverifikasi ada di bagian 10.

## 1. Versi & perubahan API library inti

Sumber tiap baris tabel: `https://pypi.org/pypi/<paket>/json` (dibuka langsung 2026-12-24 → **S**). "Versi" = `info.version`; tanggal = unggahan pertama file rilis itu. Kolom *Win* = ada wheel `win_amd64` atau paket pure-python (`py3-none-any`).

### 1.1 Tabel versi

| Library | Versi terbaru (tgl rilis) | Python | Tonggak 2025–2026 (minor pertama @tanggal) | Win | K |
|---|---|---|---|---|---|
| torch | **2.16.0** (2026-12-17) | ≥3.11 | 2.6 (2025-01-29) · 2.7 (04-23) · 2.8 (08-06) · 2.9 (10-15) · 2.10 (2026-01-21) · 2.11 (03-23) · 2.12 (05-13) · 2.13 (07-08) · 2.14 (09-02) · 2.15 (10-28) · 2.16 (12-17) → ritme ±8 minggu | ya | S |
| transformers | **5.27.1** (2026-12-11) | ≥3.11 | 4.48 (2025-01-10) … **5.0.0 (2026-01-26)** … 5.22 (10-29) · 5.23 (11-13) · 5.24 (11-21) · 5.25 (12-01) · 5.26 (12-04) · 5.27 (12-07) → minor hampir mingguan | pure | S |
| tokenizers | **1.0.0** (2026-12-15) | ≥3.11 | 0.22 (2025-08-29) · 0.23 (2026-04-27) · **1.0 (2026-12-15, baru 9 hari)**; venv saudara masih 0.23.3 | ya | S |
| datasets | **5.2.0** (2026-11-09) | ≥3.10 | **4.0.0 (2025-07-09)** · **5.0.0 (2026-06-05)** · 5.1 (10-05) · 5.2 (11-09) | pure | S |
| accelerate | **1.16.0** (2026-11-16) | ≥3.11 | 1.3 (2025-01-17) … 1.12 (2025-11-21) · 1.13 (2026-03-04) · 1.14 (06-11) · 1.15 (09-09) · 1.16 (11-16) | pure | S |
| peft | **0.22.0** (2026-11-19) | ≥3.11 | 0.15 (2025-03-19) · 0.16 (07-03) · 0.17 (08-01) · 0.18 (11-13) · 0.19 (2026-04-14) · 0.20 (07-28) · 0.21 (09-15) · 0.22 (11-19); masih 0.x | pure | S |
| trl | **1.20.0** (2026-12-09) | ≥3.11 | 0.14 (2025-01-29) … **1.0.0 (2026-03-30)** … 1.18 (11-13) · 1.19 (11-25) · 1.20 (12-09) → minor tiap ±2 minggu | pure | S |
| bitsandbytes | **0.51.0** (2026-12-11) | ≥3.10 | 0.46 (2025-05-27) · 0.47 (08-11) · 0.48 (09-30) · 0.49 (12-11) · 0.50 (2026-07-24) · 0.51 (12-11) | ya (win/mac/linux) | S |
| safetensors | **0.8.0** (2026-06-09) | ≥3.10 | 0.5 (2025-01-02) · 0.6 (08-06) · 0.7 (11-19) · 0.8 (2026-06-09) | ya | S |
| sentence-transformers | **6.3.0** (2026-11-11) | ≥3.10 | 4.0.0 (2025-03-26) · 5.0.0 (2025-07-01) · **6.0.0 (2026-08-18)** · 6.1 (09-18) · 6.2 (10-21) · 6.3 (11-11) | pure | S |
| huggingface_hub | **2.8.0** (2026-12-17) | ≥3.10 | **1.0.0 (2025-10-27)** · **2.0.0 (2026-09-24)** · 2.5–2.8 (26 Nov–17 Des 2026, mingguan) | pure | S |
| tiktoken | **0.14.0** (2026-08-17) | ≥3.9 | 0.9 (2025-02-14) · 0.10–0.12 (Agu–Okt 2025) · 0.13 (2026-05-15) · 0.14 (08-17) | ya | S |
| sentencepiece | **0.2.3** (2026-11-05) | ≥3.10 | — | ya | S |
| einops | **0.8.2** (2026-01-26) | ≥3.9 | — | pure | S |
| torchinfo | **1.8.0** (2023-05-14) | ≥3.7 | **tanpa rilis > 3,5 tahun**; repo masih disentuh (commit terakhir 2026-11-26, `github.com/TylerYep/torchinfo`) | pure | S |
| lm-eval | **0.4.13** (2026-08-31) | ≥3.10 | pra-rilis `v0.5.0.dev1` (2026-05-11) ada di GitHub; stabil masih 0.4.x | pure | S |

Pendukung (semua S, PyPI): optimum 2.3.1 (2026-12-02; 2.0.0 = 2025-10-09) · evaluate 0.4.6 (2025-09-18, lambat) · lightning 2.6.6 (2026-09-10) · deepspeed 0.20.4 (2026-12-22, **sdist saja**) · wandb 0.32.0 (2026-12-18) · mlflow 3.19.0 (2026-12-21; 3.0.0 = 2025-06-10) · trackio 0.47.1 (2026-12-21; pelacak eksperimen ringan, rilis pertama 2025-05-08) · tensorboard 2.22.0 (2026-12-03) · numpy 2.5.5 dan scikit-learn 1.10.0 (**keduanya kini butuh Python ≥3.12**) · jupyterlab 4.7.0 · marimo 0.26.1.

### 1.2 Perubahan API yang mematahkan tutorial LLM lama

**torch 2.16** — sumber: https://github.com/pytorch/pytorch/releases/tag/v2.16.0 (S)
- API frontend `torch.jit` yang sudah deprecated **dihapus**: `script`, `script_method`, `interface`, `trace`, `trace_module`, `load`, `save`, `freeze`, `optimize_for_inference`, `set_fusion_strategy`, `fork`, `wait` → `AttributeError: module 'torch.jit' has no attribute '<nama>'`. `torch.load` atas arsip TorchScript → `RuntimeError`; checkpoint tensor/`state_dict` tetap bisa dimuat. Pengganti resmi: `torch.compile` (percepat di Python), `torch.export` (tangkap + simpan untuk deployment), ExecuTorch (mobile/edge). Arsip lama: muat dengan PyTorch 2.15.
- NNPACK dihapus; backend `nccl-legacy` dihapus; TCPStore hanya libuv (`use_libuv=False` diabaikan + `FutureWarning`).
- `torch.distributed.nn.functional` deprecated → `torch.distributed.functional_collectives` (collective fungsional publik, dukung autograd).
- Catatan rilis menyebut "faster FSDP2 sharding" dan wheel Windows CUDA yang memakai paket runtime NVIDIA dari PyPI; wheel CUDA 13.2 (default) dan 13.5.

**transformers v5** — sumber: https://raw.githubusercontent.com/huggingface/transformers/main/MIGRATION_GUIDE_V5.md (S) + verifikasi proyek saudara
- TensorFlow & JAX dibuang; `torch` satu-satunya backend. Semua tutorial `TFAutoModel*`/`from_pt=True`/Flax mati.
- `torch_dtype=` → `dtype=`; beberapa nama lama `TrainingArguments` kini `TypeError` (daftar persis: lihat 1.3).
- Tokenizer dirombak: pemisahan slow/fast dihapus, satu file per model dengan backend `TokenizersBackend` (utama, Rust), `SentencePieceBackend`, `PythonBackend` (nama baru `PreTrainedTokenizer`), `MistralCommonBackend`. `AutoTokenizer.from_pretrained()` tetap sama.
- Tokenizer kosong bisa dibuat lalu dilatih: `LlamaTokenizer()` atau `LlamaTokenizer(vocab=..., merges=...)` → bagus untuk M06 (membandingkan pre-tokenizer/normalizer dengan vocab yang sama).
- `encode_plus` deprecated → pakai `tokenizer(...)`; `batch_decode` dilebur ke `decode` (`decode` atas list-of-list mengembalikan list string).
- **`apply_chat_template` kini mengembalikan `BatchEncoding`** (`input_ids`, `attention_mask`), bukan list id → kode lama `model.generate(tok.apply_chat_template(...))` harus jadi `model.generate(**enc)`.
- Pemuatan bobot baru berbasis `WeightConverter` (operasi reshape/merge/split pada checkpoint; disebut memudahkan kombinasi kuantisasi + MoE).

**huggingface_hub 1.0 → 2.0** — sumber: https://github.com/huggingface/huggingface_hub/releases/tag/v1.0.0 dan .../v2.0.0 (S)
- 1.0 (2025-10-27): `requests` + `aiohttp` → `httpx`; perintah **`huggingface-cli` dihapus total**, gantinya `hf` (pola "resource-action").
- 2.0 (2026-09-24, "The httpx2 release"): HTTP stack pindah ke `httpx2`/`httpcore2`; semua API yang deprecated di 1.x dihapus; CLI `hf repo` → `hf repos`, `hf upload-large-folder` → `hf upload`; `InferenceClient(token=True/False)` tidak lagi diterima; httpx2 memakai trust store OS. Venv saudara memang berisi `httpx2 2.18.1`.

**sentence-transformers 6.0** (2026-08-18) — sumber: judul rilis https://github.com/huggingface/sentence-transformers/releases/tag/v6.0.0 (S; repo kini di org `huggingface`): `MultiVectorEncoder` untuk ColBERT/late-interaction, dukungan transformers v5, scoring float32, training & encoding lebih cepat.

### 1.3 Detail tambahan & hasil introspeksi

**datasets** — sumber: https://github.com/huggingface/datasets/releases/tag/4.0.0 dan .../5.0.0 (S)
- 4.0.0 (2025-07-09): **dataset script dihapus total**, `trust_remote_code` tidak didukung lagi; `torchcodec` menggantikan `soundfile` (audio) dan `decord` (video) — catatan rilis 4.0.0 menyebut torchcodec saat itu belum tersedia di Windows; tipe `Sequence` diganti `List`; objek baru `Column` (`ds["kolom"]` malas, tidak memuat seluruh kolom).
- 5.0.0 (2026-06-05): shuffle mode streaming kini memakai banyak shard input (breaking; perilaku lama: `max_buffer_input_shards=1`).

**tokenizers 1.0.0** (2026-12-15): halaman rilis terbuka tetapi isi catatannya tidak tertangkap → perubahan belum terverifikasi. transformers 5.27.1 dirilis 4 hari *sebelum* tokenizers 1.0.0, jadi kompatibilitasnya belum teruji; **rekomendasi: pin `tokenizers==0.23.3`** (yang terpasang di venv saudara) sampai ada bukti.

**Introspeksi venv saudara** (torch 2.16.0+cpu, transformers 5.27.1, peft 0.22.0, datasets 5.2.0, huggingface_hub 2.8.0; dijalankan offline dengan `python -I -B`; skrip: `.work/scratch/scout-S3/introspect.py`) — semua **S, diukur di mesin ini**:
- `torch.optim` = `ASGD, Adadelta, Adafactor, Adagrad, Adam, AdamW, Adamax, LBFGS, Muon, NAdam, RAdam, RMSprop, Rprop, SGD, SparseAdam` → **`Muon` dan `Adafactor` sudah bawaan torch**. `torch.jit.script/trace/load/save/freeze` tidak ada (`ScriptModule` masih ada). Tersedia: `torch.compile`, `torch.export`, `nn.RMSNorm`, `F.scaled_dot_product_attention`, `torch.float8_e4m3fn`, `torch.distributed.fsdp.fully_shard`.
- transformers: `TFAutoModel`, `FlaxAutoModel`, `AutoModelWithLMHead`, `Conversation`, `transformers.AdamW` → **tidak ada**. `PreTrainedTokenizer`/`PreTrainedTokenizerFast` masih bisa diimpor. Di `PreTrainedTokenizerBase`: `encode_plus`, `batch_encode_plus`, `as_target_tokenizer` **sudah tidak ada**; `batch_decode` dan `apply_chat_template` ada.
- `TrainingArguments` (114 parameter) — **tidak ada lagi**: `evaluation_strategy`, `no_cuda`, `warmup_ratio`, `per_gpu_train_batch_size`, `push_to_hub_token`, `save_safetensors`, `use_mps_device`, `fp16_backend`, `half_precision_backend`, `overwrite_output_dir`, `logging_dir`, `jit_mode_eval`, `use_ipex`, `tpu_num_cores`, `group_by_length`, `past_index`. Default sekarang: `eval_strategy='no'`, `optim='adamw_torch_fused'`, `lr_scheduler_type='linear'`, `warmup_steps=0`, `report_to='none'`, `output_dir=None`, `use_cpu=False`; ada `torch_compile`, `use_liger_kernel`, `eval_on_start`.
- `pipelines.SUPPORTED_TASKS` **tidak memuat** `summarization`, `translation`, `text2text-generation`, `question-answering`, `conversational`; yang ada antara lain `text-generation`, `image-text-to-text`, `any-to-any`, `fill-mask`, `feature-extraction`, `automatic-speech-recognition`.
- Docstring `from_pretrained` tidak lagi menyebut `load_in_4bit` maupun `use_auth_token` (pakai `quantization_config=...` dan `token=`); masih menyebut `torch_dtype` di samping `dtype`.
- **Jebakan attention map:** `model(x, output_attentions=True)` pada model default mengembalikan tuple kosong dengan peringatan "`sdpa` attention does not support `output_attentions=True` … set your attention to `eager`" → semua lab attention wajib memuat model dengan `attn_implementation="eager"`.
- `CONFIG_MAPPING` = 849 tipe model, termasuk `qwen3_moe`, `qwen3_5`, `qwen4_moe`, `gemma4`, `deepseek_v2`, `deepseek_v3`, `gpt_oss`, `glm4_moe`, `mixtral`, `lfm2_moe`, `mamba2`, `xlstm`, `bitnet`, `diffllama`, `smollm3`, `t5gemma2`, `llama4`.
- datasets 5.2.0: `load_metric` tidak ada; `load_dataset` tidak punya parameter `trust_remote_code`. huggingface_hub 2.8.0: `HfFolder`, `Repository`, `InferenceApi` tidak ada. tiktoken 0.14.0: encoding `gpt2, r50k_base, p50k_base, p50k_edit, cl100k_base, o200k_base, o200k_harmony`. tokenizers 0.23.3: model `BPE, Unigram, WordLevel, WordPiece`; trainer `BpeTrainer, ParityBpeTrainer, UnigramTrainer, WordLevelTrainer, WordPieceTrainer`.

## 2. Implementasi acuan "LLM dari nol"

Lisensi, bintang, `pushed_at`, `archived` dari GitHub API (S); commit/rilis terakhir dari feed Atom repo (S); isi dari README mentah yang dibuka (S) kecuali ditandai.

| Repo | Lisensi | Aktivitas terakhir | Tahap yang dicakup | Klaim biaya/waktu (sumber) | K |
|---|---|---|---|---|---|
| `karpathy/nanochat` (61,5k★, dibuat 2025-10-13) | MIT | commit 2026-07-03, push 2026-09-07 | tokenizer → pretraining → finetuning → evaluasi (CORE, `val_bpb`) → inference (chat CLI); satu dial `--depth`; `runs/speedrun.sh`, `runs/runcpu.sh` (CPU/MPS), `runs/scaling_laws.sh`, `runs/miniseries.sh` | Model setara GPT-2 (CORE > 0,256525) ≈ 2 jam di 8×H100 ≈ **$48** (~$3/GPU-jam → $24/jam), spot ≈ $15; rekor leaderboard **1,65 jam** (2026-03-14, "autoresearch round 2"); 3,04 jam = 4,33e19 FLOPs; GPT-2 asli 2019 = 32 TPU v3 × 168 jam ≈ **$43K**. README + `dev/LEADERBOARD.md` | S |
| `karpathy/nanoGPT` (65,9k★) | MIT | commit 2025-11-12 | pretraining/finetuning GPT-2 124M | README: "**Update Nov 2025** … now very old and deprecated", arahkan ke nanochat; GPT-2 124M ≈ 4 hari di 8×A100 40GB | S |
| `KellerJordan/modded-nanogpt` (6,1k★) | MIT | commit 2026-09-28 | hanya pretraining (speedrun val loss 3,28 di FineWeb, 8×H100) | 45 menit (baseline llm.c, 2024-05-28) → README: "**Under 40 seconds** on 8xH100"; Epoch AI: 114 dtk akhir 2025 → 40 dtk per Agu 2026 (rekor 2026-08-30 memangkas 41%); track 2 (GPT-2 medium): 17,35 menit (2025-12-31); track 3 = minimalkan jumlah step. README menyebut Muon, NorMuon, "Polar Express" | S |
| `karpathy/llm.c` (31,8k★) | MIT | commit 2025-05-10 | pretraining GPT-2 dalam C/CUDA murni; baseline speedrun | 45 menit (lihat atas) | S/R |
| `karpathy/minGPT` (25,1k★) | MIT | commit 2023-01-08 | GPT edukatif; dorman | — | S |
| microgpt (gist + blog Karpathy, 2026-02-12) | — | — | **200 baris Python murni tanpa dependensi**: dataset, tokenizer, autograd, arsitektur mirip GPT-2, Adam, training loop, inference loop | "Everything else is just efficiency" — https://karpathy.github.io/2026/02/12/microgpt/ | S |
| `karpathy/micrograd`, `minbpe`, `llama2.c`, `nn-zero-to-hero` | MIT | 2026-08-03 · 2024-04-22 · 2024-05-29 · 2024-02-20 | autograd · BPE · inference C · notebook kuliah | — | S |
| `karpathy/autoresearch` (102,8k★, dibuat 2026-03-06) | **tanpa lisensi terdeteksi** | commit 2026-03-26 | loop riset otomatis oleh agent di atas nanochat; menghasilkan entri #5–#6 leaderboard | 1,80 → 1,65 jam | S |
| `rasbt/LLMs-from-scratch` (110k★) | Apache-2.0 (`LICENSE.txt`; API: NOASSERTION) | rilis v1.0.20 2026-11-25; commit 2026-12-17 | Ch2 data teks/tokenisasi · Ch3 attention · Ch4 GPT · Ch5 pretraining · Ch6 finetune klasifikasi · Ch7 instruction finetune (+ evaluasi via Ollama); memuat bobot GPT-2 pretrained | dirancang jalan di laptop (R) | S |
| `rasbt/reasoning-from-scratch` (6,3k★) | Apache-2.0 | rilis v1.0 2026-05-18; commit 2026-12-03 | Ch2 generasi teks dgn LLM pretrained · Ch3 evaluasi reasoning · Ch4 inference-time scaling · Ch5 self-refinement · Ch6 RL · Ch7 perbaikan GRPO · Ch8 distilasi; Qwen3 dari nol di apendiks | buku terbit **2026-06-30**, 440 halaman, di atas "small Qwen3 base model" (blog penulis) | S |
| Stanford CS336 (`stanford-cs336/assignment1-basics` dst.; kuliah Spring 2026) | MIT (A1, A2) | commit 2026-04-07 (A1) · 2026-05-01 (A2) · 2026-06-04 (A5) | A1 Basics · A2 Systems (profiling, versi terdistribusi hemat memori) · A3 Scaling · A4 Data · **A5 "Alignment and Reasoning RL"** | Harga publik 1 GPU B200 per 2026-03-28: Modal $6,25/jam; Together $7,49/jam (min. 8 GPU) — https://cs336.stanford.edu/ | S |
| `Lightning-AI/litgpt` (13,8k★) | Apache-2.0 | rilis GitHub v0.5.14 2026-11-10 (PyPI 0.5.13); commit 2026-12-09 | CLI `litgpt pretrain / finetune / evaluate / serve`; 20+ model; LoRA, QLoRA, Adapter, FSDP | — | S |
| `jingyaogong/minimind` (77,8k★) | Apache-2.0 | commit 2026-12-17 | model ~64M dari nol dengan PyTorch polos: MoE, pembersihan data, pretraining, SFT, LoRA, DPO, PPO/GRPO/CISPO, tool use, agentic RL, adaptive thinking, distilasi | "≈ RMB 3 dan 2 jam" = 1 epoch SFT di satu RTX 3090 (README_en) | S |
| `skyzh/tiny-llm` | Apache-2.0 | commit 2026-12-05 | kursus **inference/serving** untuk systems engineer: muat Qwen3, token → logits → generasi | — | S |
| `meta-pytorch/torchtune` | BSD-3 | rilis terakhir 0.6.1 (2025-04-07) | — | README: "**no longer actively maintained** … wound down in 2025" | S |

**Rekomendasi untuk kursus code-only:** ikuti **nanochat** sebagai tulang punggung (pin commit hash), karena (1) satu repo mencakup tokenizer → pretraining → finetuning → evaluasi → chat, (2) README menyebut kodenya "fairly vanilla PyTorch" dan menyediakan jalur CPU (`runs/runcpu.sh`) untuk smoke test, (3) punya angka publik bertanggal (leaderboard, FLOPs, $) sehingga angka nyata bisa dikutip tanpa menjalankan training, (4) satu dial `--depth` cocok untuk lab scaling laws. Lengkapi dengan: **microgpt** sebagai "seluruh algoritma dalam satu halaman" (benar-benar bisa dijalankan di CPU), **Raschka** untuk urutan pedagogis bab-per-bab dan pemuatan bobot GPT-2, **reasoning-from-scratch** untuk M23, **CS336** sebagai tulang punggung tingkat riset (systems/scaling/data/RL), **minimind** untuk MoE + DPO/GRPO dari nol, dan **modded-nanogpt** hanya sebagai studi kasus riset efisiensi (kodenya sangat teroptimasi, bukan bahan bacaan pemula). Jangan memakai nanoGPT, minGPT, atau torchtune sebagai acuan utama.

## 3. Tooling post-training

### 3.1 trl 1.20.0 (2026-12-09)

Sumber (semua S): `https://raw.githubusercontent.com/huggingface/trl/v1.20.0/trl/__init__.py` (daftar trainer sama dengan `main`), listing folder `trl/experimental/` di `main`, `MIGRATION.md`, catatan rilis v1.0.0.

- **Trainer level atas:** `SFTTrainer`/`SFTConfig` · `DPOTrainer`/`DPOConfig` · `GRPOTrainer`/`GRPOConfig` · `AsyncGRPOTrainer`/`AsyncGRPOConfig` · `RewardTrainer`/`RewardConfig` (reward modelling) · `RLOOTrainer`/`RLOOConfig` · `KTOTrainer`/`KTOConfig` · `DistillationTrainer`/`DistillationConfig`. **Tidak ada `PPOTrainer`** di level atas.
- **Utilitas:** `ModelConfig`, `get_peft_config`, `get_quantization_config`, `clone_chat_template`, `get_training_chat_template`, `add_response_schema`, `supports_tool_calling`, `apply_chat_template`, `pack_dataset`, `prepare_multimodal_messages`, `unpair_preference_dataset`; callback `BEMACallback`, `SyncRefModelCallback`, `LogCompletionsCallback`, `RichProgressCallback`, `WeaveCallback`; skrip `TrlParser`, `ScriptArguments`, `DatasetMixtureConfig`.
- **`trl.experimental.*`** (API boleh berubah): `async_distillation`, `async_grpo`, `bema_for_ref_model`, `cpo`, `distillation`, `gkd`, `gmpo`, `gold`, `iw_opd`, `kto`, `openreward`, `orpo`, `sdft`, `sdpo`, `server_distillation`. Rilis v1.0.0 memperkenalkan trainer eksperimental DPPO dan SDPO.
- **Migrasi v0 → v1** (`MIGRATION.md`): perubahan struktural (trainer dipindah ke experimental, kelas model dihapus) sudah terjadi di v0.29; di v1 `SFTConfig(packing="bfd-requeue")` → `"bfd_split"`, default `vllm_mode` `"server"` → `"colocate"` (tertangkap untuk `RLOOConfig`), dan penghapusan otomatis nilai `None` saat preprocessing dihilangkan.
- trl **belum terpasang** di venv saudara → tanda tangan `SFTConfig`/`GRPOConfig` harus diintrospeksi saat build, jangan disalin dari tutorial 2023–2024.

### 3.2 peft 0.22.0 (2026-11-19)

- 46 anggota `PeftType` pada versi terpasang (S, introspeksi): `PROMPT_TUNING, MULTITASK_PROMPT_TUNING, P_TUNING, PREFIX_TUNING, LORA, ADALORA, ADAMSS, BOFT, ADAPTION_PROMPT, IA3, BEFT, LILY, LOHA, LOKR, OFT, POLY, LN_TUNING, VERA, FROD, PVERA, FOURIERFT, GLORA, XLORA, HRA, VBLORA, UNILORA, CPT, MISS, RANDLORA, ROAD, TRAINABLE_TOKENS, HIRA, SHIRA, C3A, WAVEFT, OSF, DELORA, GRALORA, CARTRIDGE, TINYLORA, PSOFT, PEANUT, SHADOW, SUPERTUNING, DEFT, PACA`. Cabang `main` menambah `ACTIVATION_STEERING`.
- Parameter `LoraConfig` yang relevan untuk M21 (S, introspeksi): `r`, `lora_alpha`, `lora_dropout`, `target_modules`, `exclude_modules`, `bias`, `lora_bias`, `use_rslora`, `use_dora`, `use_qalora`, `use_bdlora`, `init_lora_weights`, `loftq_config`, `eva_config`, `corda_config`, `lora_ga_config`, `rank_pattern`, `alpha_pattern`, `layer_replication`, `target_parameters`, `trainable_token_indices`, `alora_invocation_tokens`, `modules_to_save`, `ensure_weight_tying`.

### 3.3 Status alat lain

| Alat | Versi (tgl) | Lisensi | Status | K |
|---|---|---|---|---|
| unsloth | 2026.12.15 (2026-12-23) | Apache-2.0 (`unsloth-zoo`: LGPL-3.0-or-later) | aktif (85k★, rilis hampir harian). Tiga bentuk: Unsloth Desktop (aplikasi), Unsloth Studio (web UI), Unsloth Core (kode). README: Windows x64/ARM64, macOS, Linux, WSL; LoRA, QLoRA, full fine-tuning, pretraining, RL/GRPO, DPO, FP8; ekspor GGUF/NVFP4/FP8; klaim vendor "2× faster, 70% less VRAM" | S |
| axolotl | 0.22.0 (2026-12-14) | Apache-2.0 | aktif (12,8k★); butuh Python ≥3.12 | S |
| LLaMA-Factory | 0.9.5 (2026-05-30) | Apache-2.0 | repo berganti nama `hiyouga/LlamaFactory` (76,7k★); rilis "Qwen3.5/3.6, Gemma 4, Transformers v5"; commit s.d. 2026-12-11 tetapi tanpa rilis 7 bulan | S |
| mergekit | 0.1.5 (2026-10-20) | LGPL-3.0 | aktif pelan (commit 2026-12-07) | S |
| distilabel | 1.5.3 (2025-01-28) | Apache-2.0 | **stagnan**: tanpa rilis ±23 bulan, commit terakhir 2025-12-15 | S |
| torchtune | 0.6.1 (2025-04-07) | BSD-3 | **tidak dirawat** (README) | S |
| llm-compressor | 0.16.0 (2026-12-17) | Apache-2.0 | aktif, di org `vllm-project` | S |
| GPTQModel | 7.15.0 (2026-12-16) | Apache-2.0 AND MIT | aktif; PyPI hanya sdist | S |
| AutoAWQ · AutoGPTQ | 0.2.9 (2025-05-11) · 0.7.1 (2024-03-01) | MIT | **keduanya archived** di GitHub | S |

### 3.4 Fine-tuning lewat API vendor

- **OpenAI menutup self-serve fine-tuning.** Halaman deprecations resmi: "The self-serve fine-tuning API and the Fine-tuning tab in the dashboard shut down on December 15, 2026, ahead of the original January 6, 2027 cutoff for new jobs"; sejak 2026-05-07 organisasi yang belum pernah fine-tuning tidak bisa membuat job; inferensi model hasil fine-tune tetap jalan sampai base model-nya dimatikan. Sumber: https://developers.openai.com/api/docs/deprecations (S).
- Google: tuning di Gemini API/AI Studio sudah tidak ada sejak model tunable terakhir deprecated Mei 2025, Vertex AI masih punya (R). Anthropic: hanya ditemukan fine-tuning Claude 3 Haiku via Amazon Bedrock, sumber tak bertanggal (R). Together AI masih menawarkan fine-tuning model open-weight (pembaruan 2026-09-11, R). Mistral/Fireworks: tidak terverifikasi.
- **Implikasi:** M20–M22 harus *open-weights-first* (trl + peft, unsloth/axolotl sebagai jalur praktis); fine-tuning API vendor cukup sebagai catatan sejarah dan ekonomi.

## 4. Optimizer, presisi & training terdistribusi

### 4.1 Yang lazim di akhir 2026

| Aspek | Praktik | Bukti | K |
|---|---|---|---|
| Optimizer fine-tuning | AdamW fused | default `TrainingArguments.optim='adamw_torch_fused'` (introspeksi transformers 5.27.1) | S |
| Optimizer pretraining | AdamW lama dominan; **Muon** (momentum diortogonalkan dengan Newton–Schulz, untuk matriks bobot 2D) kini arus utama di model terbuka kelas atas | `torch.optim.Muon` ada di torch 2.16 (introspeksi + https://docs.pytorch.org/docs/stable/generated/torch.optim.Muon.html); arXiv 2606.04058 (MIT, Jun 2026): "Kimi-K2, GLM-5, and DeepSeek-V4 … were all trained with Muon", DeepSeek-V4 memakai komposisi 10 polinomial NS; blog NVIDIA: Muon dipakai Kimi K2 dan GLM-5, throughput nyaris setara AdamW di GB300 NVL72 (NeMo Megatron Bridge 26.02), modul "emerging optimizers" di Megatron Core | S |
| Klaim efisiensi Muon | Moonshot (arXiv 2502.16982): ±2× efisiensi komputasi vs AdamW, kunci = weight decay + penskalaan update per parameter; model Moonlight 3B/16B MoE, 5,7T token | abstrak arXiv | S |
| Bantahan | "Fantastic Pretraining Optimizers…" (arXiv 2509.02046): dengan tuning adil, speedup optimizer alternatif lebih kecil dari klaim 1,4–2× dan turun menjadi ±1,1× pada model 1,2B | abstrak arXiv | S |
| Varian | NorMuon, "Polar Express" (disebut di README modded-nanogpt); Snoo, EMA wrapper (rekor track medium) | README | S |
| Jadwal LR | warmup + linear/cosine; default HF `lr_scheduler_type='linear'`, `warmup_steps=0`; `warmup_ratio` sudah tidak ada | introspeksi | S |
| Presisi training | bf16 sebagai dasar; **FP8** nyata: DeepSeek-V3 §3.3 "FP8 mixed precision training framework"; nanochat `--fp8` (tanpa dukungan GPU → otomatis bf16, dan bf16 disebut lebih presisi); dtype `torch.float8_e4m3fn` | arXiv 2412.19437 · `dev/LEADERBOARD.md` · introspeksi | S |
| Kompilasi | `torch.compile` (TorchScript sudah dihapus); flag `TrainingArguments.torch_compile`; untuk Windows CPU ada tutorial resmi tersendiri yang masih berkategori "unstable" (https://docs.pytorch.org/tutorials/unstable/inductor_windows.html) | introspeksi · judul halaman | S |
| Terdistribusi 1 node | DDP via `torchrun --standalone --nproc_per_node=8`; di 1 GPU otomatis gradient accumulation (nanochat) | README nanochat | S |
| Terdistribusi skala besar | FSDP2 (`torch.distributed.fsdp.fully_shard`; "faster FSDP2 sharding" di 2.16); Megatron Core; Llama 3 405B: s.d. 16K H100 (700 W/GPU), pod 3.072 GPU, jaringan Clos tiga lapis | catatan rilis · arXiv 2407.21783 | S |
| Ukuran batch | nanochat: 32 × 2048 × 8 = 524.288 token/step, lalu 1M token (rekor 2026-02-05) | README/LEADERBOARD | S |

### 4.2 Angka komputasi & biaya untuk lab "training cost estimator"

| Model (tahun) | Angka publik | Sumber | K |
|---|---|---|---|
| Transformer (2017) | 3,5 hari di 8 GPU (model big) | https://arxiv.org/abs/1706.03762 | S |
| BERT (2018) | base: 4 Cloud TPU (16 chip); large: 16 Cloud TPU (64 chip); masing-masing 4 hari | https://ar5iv.labs.arxiv.org/html/1810.04805 | S |
| GPT-2 (2019) | 32 TPU v3 × 168 jam; ≈ $43K pada $8/jam/TPU (hitungan Karpathy) | nanochat `dev/LEADERBOARD.md` | S |
| GPT-3 175B (2020) | "several thousand petaflop/s-days"; GPT-3 3B dan RoBERTa-Large ±50 PF-days | https://ar5iv.labs.arxiv.org/html/2005.14165 | S |
| PaLM 540B (2022) | 6.144 chip TPU v4 | https://ar5iv.labs.arxiv.org/html/2204.02311 | S |
| Llama 2 (2023) | kumulatif 3,3 juta GPU-jam A100-80GB; 539 tCO2eq | https://ar5iv.labs.arxiv.org/html/2307.09288 | S |
| Llama 3 405B (2024) | 15,6T token; 3,8 × 10^25 FLOPs; s.d. 16K H100 | https://arxiv.org/html/2407.21783 | S |
| DeepSeek-V3 (2024-12) | 671B total / 37B aktif; 14,8T token; total 2,788 juta GPU-jam H800 (pretraining 2,664 juta; 180K GPU-jam per triliun token = 3,7 hari di 2.048 H800; < 2 bulan); $5,576 juta **dengan asumsi sewa $2/GPU-jam** | https://arxiv.org/html/2412.19437 | S |
| nanochat setara GPT-2 (2026) | 4,33e19 FLOPs dalam 10.949 dtk di 8×H100 (≈ 4,9e14 FLOP/dtk efektif per GPU — hitungan saya); rekor 1,65 jam; ≈ $48 per 2 jam | README + LEADERBOARD | S |
| modded-nanogpt (2024–2026) | 45 menit → < 40 detik di 8×H100 untuk val loss 3,28 | README; https://epoch.ai/data/nanogpt-speedrun-record-time (diperbarui 2026-10-06) | S |
| minimind 64M | ≈ RMB 3, 2 jam (1 epoch SFT, satu RTX 3090) | README_en | S |
| Tren biaya frontier | biaya hardware teramortisasi + energi untuk training run final tumbuh **2,4×/tahun** sejak 2016 (95% CI 2,0–3,1×), diproyeksikan > $1 miliar pada 2027; komposisi biaya pengembangan: hardware 47–67%, staf R&D 29–49%, energi 2–6% | https://epoch.ai/publications/how-much-does-it-cost-to-train-frontier-ai-models (publikasi 2024) | S |
| Harga GPU | H100 ≈ $3/GPU-jam (README nanochat, 2026); B200 $6,25/jam Modal, $7,49/jam Together (2026-03-28, situs CS336); H800 $2/jam (asumsi paper DeepSeek-V3) | lihat atas | S |

Rumus lab: FLOPs ≈ 6 · N · D (N parameter, D token; Kaplan dkk., https://arxiv.org/abs/2001.08361 — **R**, tidak dibuka ulang) → GPU-jam = FLOPs / (FLOP/dtk puncak × MFU × 3600) → biaya = GPU-jam × harga sewa. Wajib tampilkan peringatan: angka "$5,576 juta" dan "$48" adalah biaya sewa run final, bukan total R&D (Epoch: staf 29–49%).

## 5. Inference engine, format & structured output

### 5.1 Engine

Versi dari PyPI/npm/feed rilis GitHub (S); fitur dari README/dokumen resmi yang dibuka (S) kecuali ditandai.

| Engine | Versi (tgl) | Status & fitur kunci | Windows | K |
|---|---|---|---|---|
| **vLLM** (Apache-2.0, 99k★) | 0.35.0 (2026-12-08); `v0.36.0rc1` (12-18) | PagedAttention; continuous batching, chunked prefill, **prefix caching**; speculative decoding (n-gram, suffix, EAGLE, DFlash); structured output via **xgrammar atau guidance**; kuantisasi FP8, MXFP8/MXFP4, NVFP4, INT8, INT4, GPTQ/AWQ, GGUF, compressed-tensors, TorchAO; API kompatibel OpenAI **+ Anthropic Messages API + gRPC**; multi-LoRA untuk layer dense dan MoE | **tidak** (wheel Linux saja) | S |
| **SGLang** (Apache-2.0, 40k★) | **1.0.1** (2026-12-19); 1.0.0 = 2026-12-01 | dokumen: "RadixAttention, prefix caching, and multi-GPU parallelism"; README: SpecForge (melatih draft model untuk speculative decoding), orkestrasi via RBG, llm-d, Ray Serve, NVIDIA Dynamo; hardware NVIDIA/Intel/Apple Silicon/Moore Threads | **tidak** (wheel Linux saja) | S |
| **llama.cpp** (MIT, 140k★) | build `b13666` (2026-12-23), rilis harian | GGUF; unduh langsung dari Hugging Face; server kompatibel OpenAI; grammar GBNF; subsistem multimodal (gambar/audio), TTS; `llama-quantize` + imatrix + `--target-bpw`/`--target-size` (campuran tipe kuantisasi otomatis, skor delta-KL) | ya (binary) | S |
| llama-cpp-python | 0.3.38 (2026-11-23) | PyPI hanya sdist; wheel CPU siap pakai lewat `--extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu`; tanpa itu butuh Visual Studio/MinGW | ya, dengan indeks wheel | S |
| **Ollama** (MIT, 191k★) | v0.40.25 (2026-12-19); klien Python `ollama` 0.6.5 | structured output: field `format` = `"json"` atau JSON Schema (dokumen menyarankan skema juga ditulis di prompt) | ya | S |
| **TGI** | v3.3.7 (2025-12-19), terakhir | **repo archived** (push terakhir 2026-03-21); README: "now in maintenance mode", merekomendasikan vLLM, SGLang, llama.cpp, MLX | — | S |
| TensorRT-LLM (NVIDIA) | PyPI 1.3.0 (2026-11-20); `v1.4.0rc8` (12-21) | berbasis PyTorch (badge torch 2.15.0); KVCacheManagerV2, kompresi KV cache, NVFP4 MLA, guided + speculative decoding | GPU NVIDIA | S |
| MLX / mlx-lm (MIT) | 0.33.0 (2026-12-18) / 0.32.2 (2026-10-16) | Apple Silicon; README juga mendokumentasikan `mlx[cuda]` dan `mlx[cpu]` untuk Linux; PyPI memuat wheel `win_amd64` (fungsinya belum diuji) | ? | S |
| LM Studio (aplikasi tertutup) | 0.4.32 (changelog; tanggal tidak tertangkap) | GGUF + MLX; perusahaan yang sama merilis aplikasi agent "Bionic" 1.2.8 (2026-12-22) | ya | S |
| ExecuTorch (BSD-3) | 1.6.0 (2026-11-04); 1.0.0 = 2025-10-17 | jalur resmi edge/mobile pengganti TorchScript | wheel ada | S |
| ONNX Runtime · GenAI (MIT) | 1.32.0 (2026-11-13) · **0.20.0** (2026-11-14) | loop generatif untuk model ONNX: pemrosesan logits, search/sampling, manajemen KV cache, "grammar specification for tool calling"; mesin di balik Foundry Local, Windows ML, VS Code AI Toolkit; arsitektur: Gemma, gpt-oss, Qwen, Phi, SmolLM3, LFM2/LFM3, DeepSeek, Whisper, dll. | **ya (CPU)** | S |
| transformers.js (Apache-2.0) | `@huggingface/transformers` 4.3.2 (2026-10-27) | v4: runtime WebGPU baru ditulis ulang dalam C++ (bersama tim ONNX Runtime), jalan di browser **dan** Node/Bun/Deno; operator `GroupQueryAttention`, `MatMulNBits`, `QMoE`; paket tokenizer terpisah `@huggingface/tokenizers` 0.3.0; `@xenova/transformers` beku di 2.17.2 (2024-05-29) | ya (browser) | S |
| WebLLM (Apache-2.0) | `@mlc-ai/web-llm` 0.2.89 (2026-11-17) | LLM di browser via WebGPU | ya (browser) | S |
| Lain-lain | OpenVINO 2026.5.1 + `openvino-genai` (2026-12-09) · ctranslate2 4.9.4 · ExLlamaV3 1.7.5 (2026-12-19; hanya CUDA/ROCm) · LiteRT 2.5.0 · `@wllama/wllama` 4.1.0 (llama.cpp WASM) · TEI v1.10.1 | OpenVINO relevan untuk CPU Intel mesin ini | campur | S |

### 5.2 Library structured decoding

| Library | Versi (tgl) | Catatan | K |
|---|---|---|---|
| xgrammar | 0.2.9 (2026-11-09) | backend vLLM; punya "structural tag" dengan format level token | S |
| llguidance | 1.11.0 (2026-12-17) | Rust; backend `guidance` di vLLM; wheel Windows ada | S |
| outlines / outlines-core | 1.3.3 (2026-08-06; 1.0.0 = 2025-06-18; Python < 3.14) / 0.2.14 | disebut sebagai backend ketiga di dokumen vLLM | S |
| guidance | 0.3.1 (2026-02-03) | DSL di atas llguidance | S |
| lm-format-enforcer | 0.11.3 (2025-08-24) | **backend-nya dihapus dari vLLM v0.35.0**; anggap legacy | S |
| instructor · pydantic-ai | 1.18.0 (2026-11-26) · 2.84.0 (2026-12-23) | level API (skema Pydantic + retry), bukan masking logits | S |

Dokumen vLLM (https://docs.vllm.ai/en/latest/features/structured_outputs/, S): backend default `auto`; field request lama `guided_*` dihapus di v0.12.0 → `structured_outputs`; semua backend memakai sintaks regex gaya Rust.

### 5.3 Format & metode kuantisasi yang dipakai

- **GGUF** (S, `tools/quantize/README.md` llama.cpp): sumber F32/BF16 → `llama-quantize` ke mis. `Q4_K_M`; opsi imatrix; pemilihan campuran otomatis dengan `--target-bpw`; format ternary `TQ1_0` (1,6875 bit/bobot) dan `PTQ1_0` (1,75 bit/bobot); catatan rilis terbaru menyebut dekode bobot NVFP4. Contoh resmi memakai `google/gemma-4-E2B-it`.
- **AWQ/GPTQ**: lewat llm-compressor (keluaran compressed-tensors untuk vLLM) atau GPTQModel; AutoAWQ/AutoGPTQ sudah archived (S).
- **EXL3** (ExLlamaV3, "based on QTIP", plus kuantisasi cache 2–8 bit); EXL2 = legacy (exllamav2 0.3.2, 2025-07-14) (S).
- **bitsandbytes 0.51.0**: tabel platform README memuat Windows 11 (CPU dan CUDA), macOS 14+, Intel XPU, Gaudi (S).
- **Format float 4-bit/8-bit** kini kelas satu: NVFP4, MXFP4/MXFP8, FP8 muncul di README vLLM, di Unsloth, dan di transformers (S).
- **Konfigurasi kuantisasi di transformers 5.27.1** (S, introspeksi; 25 kelas): `BitsAndBytesConfig, GPTQConfig, AwqConfig, AutoRoundConfig, TorchAoConfig, QuantoConfig, HqqConfig, CompressedTensorsConfig, GgufConfig, BitNetQuantConfig, FineGrainedFP8Config, FbgemmFp8Config, NVFP4Config, Mxfp4Config, AqlmConfig, VptqConfig, SpQRConfig, HiggsConfig, EetqConfig, QuarkConfig, SinqConfig, FPQuantConfig, FourOverSixConfig, GemmaQuantizationConfig, MetalConfig`.
- **1-bit/ternary**: `microsoft/BitNet` (bitnet.cpp, MIT, commit 2026-07-27); `microsoft/bitnet-b1.58-2B-4T` (MIT, 1.179 MB); BitNet-embedding 0.6B/270M (2026-07-20); tipe model `bitnet` ada di transformers (S).
- Melambat/usang: torchao 0.18.0 (2026-08-03), optimum-quanto 0.2.7 (2025-03-06) (S).

## 6. Tooling RAG, agent, evaluasi & observability

Semua versi dari PyPI/npm/feed GitHub (S).

**Vector store**

| Alat | Versi (tgl) | Untuk apa / catatan |
|---|---|---|
| FAISS | `faiss-cpu` 1.16.1 (2026-12-04), MIT, wheel Windows | library indeks in-process (Flat, IVF, HNSW, PQ) → lab M26 |
| Qdrant | server v1.21.0 + `qdrant-client` 1.21.0 (2026-12-21), Apache-2.0 | vector DB server (Rust) dengan filter payload |
| Milvus | 3.0.8 (2026-12-22); lini 2.6.28 masih dirilis; `pymilvus` 3.0.7 (3.0.0 = 2026-05-07); `milvus-lite` 3.2.2 | vector DB terdistribusi; **major baru 3.x** |
| pgvector | **v1.0.0 (2026-12-08)**; paket Python 0.5.1 | ekstensi Postgres; baru mencapai 1.0 |
| LanceDB | Python 0.42.1 (2026-11-30), wheel Windows | embedded, format kolumnar Lance |
| Chroma | `chromadb` 1.5.9 (**2026-05-05**, tanpa rilis PyPI 7 bulan; repo masih aktif) | embedded sederhana |
| Lain | usearch 2.26.6 · bm25s 0.3.17 (2026-11-27) · hnswlib 0.8.0 (2023, sdist) · rank-bm25 0.2.2 (2022) | dua terakhir usang |

**Framework & klien** — LlamaIndex 0.14.26 (2026-11-13) · LangChain 1.7.1 / langchain-core 1.9.6 (2026-12-21; 1.0.0 = 2025-10-17) · **LangGraph 1.3.6** (2026-12-22; 1.0.0 = 2025-10-17) · Haystack `haystack-ai` **3.6.0** (2026-12-10; 3.0.0 = 2026-07-20) · **DSPy 3.5.1** (2026-12-18; 3.0.0 = 2025-08-12) · LiteLLM 1.115.0 · klien resmi: `openai` 3.76.1 (3.0.0 = 2026-08-12), `anthropic` 2.25.0 (1.0.0 = 2026-08-20, 2.0.0 = 2026-10-21), `google-genai` 3.12.0 (3.0.0 = 2026-11-06) → **ketiga SDK vendor berganti major di 2026**; contoh kode harus ditulis terhadap versi yang dipin.

**Agent SDK** — OpenAI Agents SDK `openai-agents` 0.29.0 (2026-12-21), `@openai/agents` 0.25.0 · Claude Agent SDK `claude-agent-sdk` 0.2.204 (PyPI, 2026-12-23), `@anthropic-ai/claude-agent-sdk` 0.3.357 · Google ADK `google-adk` 2.17.1 (2.0.0 = 2026-05-19; lini 1.x masih dirilis: 1.40.0 pada 2026-12-18) · **Microsoft Agent Framework** `agent-framework` 1.29.0 (1.0.0 = 2026-04-02) · **`microsoft/autogen` archived 2026-11-20** (`autogen-agentchat` terakhir 0.7.5, 2025-09-30) · semantic-kernel 1.48.0 · AWS `strands-agents` 1.70.0 · smolagents 1.26.1 · crewai 1.15.54 · ag2 1.4.4 · pydantic-ai 2.84.0 · llama-stack 0.7.3 (2026-07-27) · Vercel AI SDK `ai` 7.1.18.

**MCP & A2A** — Spesifikasi MCP revisi **2026-07-28** (changelog resmi dibuka, S): **stateless** — handshake `initialize`/`notifications/initialized` dihapus, tiap request membawa versi protokol + kapabilitas klien di `_meta`; sesi level protokol dan header `Mcp-Session-Id` dihapus; server wajib mengimplementasikan `server/discover`; `ping`, `logging/setLevel`, `notifications/roots/list_changed` dihapus; tasks dipindah ke ekstensi resmi `io.modelcontextprotocol/tasks`; ada halaman "Deprecated Features" (memuat Roots dan Sampling). SDK: Python `mcp` **2.4.1** (2.0.0 = 2026-07-28; lini 1.x masih ditambal), TypeScript `@modelcontextprotocol/sdk` 1.32.3, `fastmcp` 4.2.11 (4.0.0 = 2026-08-31). A2A: `a2a-sdk` 1.4.1 (1.0.0 = 2026-04-20).

**Evaluasi**

| Alat | Versi (tgl) | Catatan |
|---|---|---|
| lm-evaluation-harness | `lm-eval` 0.4.13 (2026-08-31) | [2026/09] sistem plugin (backend/metrik dari paket sendiri); [2025/12] paket dasar **tanpa** torch/transformers → `lm_eval[hf]`, `lm_eval[vllm]`; `think_end_token` untuk membuang jejak reasoning |
| Inspect AI (UK AISI) | `inspect-ai` 0.3.298 (2026-12-16), MIT | evaluasi agentik/safety; rilis mingguan |
| HELM | `crfm-helm` 0.5.16 (2026-04-30); commit terakhir 2026-06-05 | melambat |
| promptfoo | 0.128.0 (npm, 2026-12-13), MIT | OpenAI mengumumkan akuisisi **2026-03-09** (https://openai.com/index/openai-to-acquire-promptfoo/, S) |
| DeepEval | 4.3.7 (2026-12-01; 4.0.0 = 2026-05-08) | metrik gaya unit test untuk aplikasi LLM |
| Ragas | 0.4.4 (2026-11-14) | repo pindah ke `vibrantlabsai/ragas` |
| Lain | mteb 2.28.15 · opencompass 0.5.5 · lighteval 0.13.0 (2025-11-24, stagnan) · evaluate 0.4.6 | — |

**Observability** — **Langfuse**: repo `langfuse/langfuse` v4.104.0 (2026-12-23), SDK Python 5.3.0 (MIT; 5.0 = 2026-10-14); **diakuisisi ClickHouse, diumumkan 2026-01-16** (https://clickhouse.com/blog/clickhouse-acquires-langfuse-open-source-llm-observability, S) · **Phoenix**: `arize-phoenix` 23.2.0 (2026-12-19), lisensi **Elastic-2.0** menurut metadata PyPI, 14 versi major sepanjang 2026 → wajib pin · LangSmith SDK 0.18.2 (platform tertutup) · **OpenTelemetry**: semconv v1.46.0 (2026-12-14); konvensi GenAI kini di repo terpisah `open-telemetry/semantic-conventions-genai` (README, S: mencakup klien GenAI, MCP, konvensi per provider; schema URL `…/semconv-genai-dev/X.Y.Z-dev`; dokumen `client-inference`, `client-embeddings`, `invoke-agent`, `client-create-agent`, `execute-tool`, `retrieval`, `evaluation`, `client-memory`, `plan`, `client-realtime-inference`); status masih "Development" (R) · instrumentasi: `opentelemetry-instrumentation-openai-v2` 2.4b0, OpenInference 0.1.86, OpenLLMetry `traceloop-sdk` 0.64.2 · W&B Weave 0.54.1 · MLflow 3.19.0 · trackio 0.47.1.

## 7. Model embedding

### 7.1 Papan peringkat (Desember 2026)

Paket `mteb` 2.28.15 (2026-12-23; 2.0 = 2025-10-20) (S). Papan resmi dinamis (`leaderboard.mteb.org`, benchmark "MTEB-Multilingual-v2.2": 120 task, turun dari 131 di v2) **tidak bisa saya baca langsung**; tabel di bawah dari agregator https://www.codesota.com/benchmark/mteb yang menyatakan menyalin hasil resmi, tanggal snapshot tidak disebut → **R**. Lisensi/parameter dari HF API → S.

| # | Model | Mean | Retrieval | Parameter | Dim | Bobot | Lisensi |
|---|---|---|---|---|---|---|---|
| 1 | `microsoft/harrier-oss-v1-27b` (2026-03-30) | 76,55 | 79,07 | 27,0B | 5376 | terbuka | MIT (S) |
| 2 | `tencent/KaLM-Embedding-Gemma3-12B-2511` | 74,95 | 78,67 | 11,8B | 3840 | terbuka | "other" (S) |
| 3 | `Qwen/Qwen3-Embedding-8B` | 74,18 | 80,30 | 7,57B | 4096 | terbuka | Apache-2.0 (S) |
| 4 | `Bytedance/Seed1.6-embedding-1215` | 73,96 | 72,59 | — | 2048 | tertutup | — |
| 5 | `Qwen/Qwen3-Embedding-4B` | 72,94 | 78,67 | 4,02B | 2560 | terbuka | — |
| 6 | `nvidia/llama-embed-nemotron-8b` | 72,84 | 77,39 | 7,5B | 4096 | terbuka | belum dicek |
| 7 | `google/gemini-embedding-001` | 72,06 | 76,33 | — | 3072 | tertutup | — |
| 9 | `microsoft/harrier-oss-v1-0.6b` | 71,51 | 71,55 | 0,596B | 1024 | terbuka | MIT (S) |

Catatan agregator yang sama: `Octen/Octen-Embedding-8B` punya skor retrieval tertinggi (80,94); retrieval terbaik < 1B bobot terbuka = `Qwen/Qwen3-Embedding-0.6B` (73,42); vektor 1024-dim butuh 4,10 GB per sejuta passage (float32), 5376-dim butuh 21,5 GB. **Pola:** puncak papan diisi embedder berbasis LLM decoder 4–27B → mustahil di CPU; kursus harus memakai saudara kecilnya.

API komersial (semua R, dari hasil pencarian): Gemini Embedding 2 (2026-03-10, multimodal native, `gemini-embedding-2-preview`); keluarga Voyage 4 (2026-01-15; Voyage bagian dari MongoDB); OpenAI masih `text-embedding-3-*`; penamaan Cohere ("Embed v4" vs "Embed 5") bertentangan antar sumber; beberapa model vendor nyaris tidak punya hasil MTEB resmi.

### 7.2 Model terbuka yang muat di CPU (HF API, S)

| Model | Lisensi | Parameter | Ukuran bobot | Bahasa Indonesia (`id` di metadata kartu) |
|---|---|---|---|---|
| `sentence-transformers/all-MiniLM-L6-v2` | Apache-2.0 | 22,7M | 91 MB (ONNX int8 23 MB di `Xenova/all-MiniLM-L6-v2`) | tidak (Inggris) |
| `BAAI/bge-small-en-v1.5` | MIT | 33,4M | 133 MB | tidak |
| `minishlab/potion-base-8M` (statis, model2vec) | MIT | 7,6M | 30 MB | tidak disebut |
| **`intfloat/multilingual-e5-small`** | MIT | 117,7M | 471 MB | **ya** (94 bahasa) |
| `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` | Apache-2.0 | 117,7M | 471 MB | ya (50 bahasa) |
| `LazarusNLP/all-indo-e5-small-v4` | tidak tercantum | 117,7M | 471 MB | khusus Indonesia (nama model) |
| `sentence-transformers/static-similarity-mrl-multilingual-v1` | Apache-2.0 | statis | ONNX 108–434 MB | ya (51 bahasa) |
| `minishlab/potion-multilingual-128M` | MIT | 128,1M (statis) | 512 MB | ya (102 bahasa) |
| `microsoft/harrier-oss-v1-270m` | MIT | 268,1M | 536 MB (BF16) | ya (94 bahasa) |
| `jinaai/jina-embeddings-v5-text-nano` (2026-01-22) | **CC-BY-NC-4.0** | 211,8M | 424 MB | tag "multilingual" |
| `ibm-granite/granite-embedding-107m-multilingual` | Apache-2.0 | 107M | 214 MB | tidak (12 bahasa) |
| `Alibaba-NLP/gte-multilingual-base` | Apache-2.0 | 305,4M | 611 MB | ya (75 bahasa) |
| `nomic-ai/nomic-embed-text-v2-moe` | Apache-2.0 | 475,3M | 1.901 MB | ya (101 bahasa) — **embedder MoE**, jembatan ke M18 |
| `Qwen/Qwen3-Embedding-0.6B` · `microsoft/harrier-oss-v1-0.6b` | Apache-2.0 · MIT | 596M | 1.192 MB | tidak di metadata · ya (94 bahasa) |
| `google/embeddinggemma-300m` | Gemma, **gated** | 302,9M | 1.211 MB (F32) | tidak di metadata |
| `BAAI/bge-m3` | MIT | — | 2.271 MB | tidak di metadata |
| `microsoft/bitnet-embedding-270m` (2026-07-15) | MIT | — | — | ya (94 bahasa); embedder 1-bit |

Alat: sentence-transformers 6.3.0 (kelas baru `MultiVectorEncoder`), model2vec 0.13.0 (2026-12-12), fastembed 0.10.0 (ONNX, tanpa torch), FlagEmbedding 1.4.2, pylate 1.6.0 (ColBERT), TEI v1.10.1 (S).

## 8. Kelayakan di mesin pembuat kursus

Mesin: Windows 11, i7-12700H (20 thread), 16 GB RAM, tanpa GPU, Python 3.12.

### 8.1 Bisa dipasang & diintrospeksi (berdasarkan tag wheel PyPI, S)

- **Pure-python atau ada wheel `win_amd64`:** torch (CPU), transformers, tokenizers, datasets, accelerate, peft, trl, bitsandbytes, safetensors, sentence-transformers, huggingface_hub, tiktoken, sentencepiece, einops, torchinfo, lm-eval (paket dasar kini tanpa torch), onnxruntime, onnxruntime-genai, executorch, openvino/openvino-genai, faiss-cpu, lancedb, chromadb, usearch, qdrant-client, outlines-core/xgrammar/llguidance, mteb, model2vec, fastembed, transformer-lens 4.5.0, nnsight 0.8.4, sae-lens 6.59.1, captum 0.9.0, bertviz 1.4.1 (2025-06-01), netron 9.4.1, umap-learn 0.6.1, gensim 4.4.0.
- **Bisa diimpor untuk introspeksi, tetapi jalur training/serving butuh GPU:** unsloth, axolotl (Python ≥3.12), llm-compressor, mergekit, exllamav3.

### 8.2 Jebakan Windows/CPU

| Masalah | Bukti | K |
|---|---|---|
| **vLLM dan SGLang tidak punya wheel Windows** (Linux saja) | tag file PyPI | S |
| `triton` resmi hanya Linux; ada build komunitas `triton-windows` 3.9.0.post30 | PyPI | S |
| `torch.compile` di Windows CPU punya tutorial sendiri dan masih "unstable" → jangan jadi prasyarat lab | judul halaman tutorial | S |
| `flash-attn`, `deepspeed`, `gptqmodel`, `hnswlib`, `llama-cpp-python` = sdist saja (butuh toolchain C/C++/CUDA) | PyPI | S |
| `llama-cpp-python`: pakai indeks wheel CPU (lihat 5.1) atau binary llama.cpp/Ollama | README | S |
| datasets ≥ 4: dekode audio/video via torchcodec (catatan 4.0.0: belum ada di Windows saat itu) | catatan rilis | S |
| `huggingface-cli` sudah dihapus → `hf` | catatan rilis hub 1.0 | S |
| numpy 2.5 dan scikit-learn 1.10 butuh Python ≥3.12; outlines butuh < 3.14 | PyPI | S |
| Attention map kosong tanpa `attn_implementation="eager"` | introspeksi | S |
| **Venv saudara punya antrean proses**: muncul pesan "[antrean] menunggu slot torch (maks 4 proses bersamaan di mesin ini)"; `torch.get_num_threads()` = 4; skrip introspeksi saya selesai 98,8 detik (termasuk antre + impor) | keluaran skrip | S |
| ExLlamaV3, TensorRT-LLM, EXL3, AWQ/GPTQ nyata → hanya GPU; tampilkan kode + sumber saja | README | S |

### 8.3 Smoke test yang sudah terbukti jalan di mesin ini (S)

Model acak mini dari config, tanpa unduhan, di venv saudara: GPT-2 2 layer (168.192 parameter) forward 0,02 dtk; **Qwen3-MoE mini** (251.776 parameter; kelas `Qwen3MoeSparseMoeBlock`, `Qwen3MoeTopKRouter`, `Qwen3MoeExperts`, `Qwen3MoeRotaryEmbedding`, `Qwen3MoeRMSNorm`) 0,29 dtk; Mixtral mini (`MixtralSparseMoeBlock`, `MixtralTopKRouter`) 0,02 dtk; `torchinfo.summary` berjalan normal di torch 2.16 walau paketnya dari 2023. → pola "arsitektur modern acak-mini + introspeksi" layak untuk semua modul arsitektur.

### 8.4 Model publik kecil untuk angka nyata (HF API, S)

| Model | Lisensi | Parameter | Bobot | Pakai untuk |
|---|---|---|---|---|
| `EleutherAI/pythia-14m` / `-70m` / `-160m` | Apache-2.0 | 14,1M / — / — | 28 / 166 / 375 MB | aktivasi, logit lens, interpretability (M37–M38) |
| `roneneldan/TinyStories-1M` / `-33M` | tidak tercantum | — | 49 / 291 MB | generasi mungil |
| `distilbert/distilgpt2` | Apache-2.0 | 88,2M | 353 MB (ONNX int8 237 MB di `Xenova/distilgpt2`) | GPT klasik, demo browser |
| `openai-community/gpt2` | MIT | 137M (hitungan HF) | 548 MB | acuan kanonik M10/M13/M37 (sedikit > 500 MB) |
| `HuggingFaceTB/SmolLM2-135M` (+`-Instruct`) | Apache-2.0 | 134,5M | 269 MB (ONNX int8 137 MB) | chat template + arsitektur modern |
| `HuggingFaceTB/SmolLM2-360M-Instruct` | Apache-2.0 | 361,8M | 724 MB | opsional |
| `Qwen/Qwen3-0.6B` | Apache-2.0 | 751,6M | 1.503 MB | dipakai buku reasoning Raschka & tiny-llm; di atas anggaran tetapi muat di RAM 16 GB |
| `google/gemma-3-270m(-it)` | Gemma, **gated** | 268,1M | 536 MB | hindari sebagai default (butuh persetujuan) |
| `google-bert/bert-base-uncased` · `distilbert-base-uncased` · `FacebookAI/roberta-base` | Apache-2.0 · Apache-2.0 · MIT | 110M · 67M · 125M | 440 · 268 · 499 MB | keluarga encoder (M14) |
| `google-t5/t5-small` · `google/flan-t5-small` | Apache-2.0 | 60,5M · 77M | 242 · 308 MB | encoder-decoder (M14) |
| `cahya/gpt2-small-indonesian-522M` · `indobenchmark/indobert-base-p1` | MIT | — | 510 · 498 MB | contoh berbahasa Indonesia |
| `openai/whisper-tiny` · `HuggingFaceTB/SmolVLM-256M-Instruct` · `openai/clip-vit-base-patch32` | Apache-2.0 · Apache-2.0 · tidak tercantum | 37,8M · 256,5M · — | 151 · 513 · 605 MB | M31–M32 |
| `sshleifer/tiny-gpt2` | tidak tercantum | — | 3 MB | smoke test pemuatan |
| *(pembanding)* `google/gemma-4-E2B-it` (2026-03-02) | Apache-2.0 | 5,12B | 10,2 GB | bukan untuk CPU 16 GB dalam presisi penuh; `any-to-any` |

### 8.5 Yang bisa dipakai ulang dari venv saudara

Sudah ada (S, `uv pip list`): torch 2.16.0+cpu, torchvision 0.29.2+cpu, transformers 5.27.1, tokenizers 0.23.3, datasets 5.2.0, accelerate 1.16.0, peft 0.22.0, safetensors 0.8.0, huggingface-hub 2.8.0 (+ hf-xet 1.8.2), tiktoken 0.14.0, sentencepiece 0.2.3, einops 0.8.2, torchinfo 1.8.0, onnx 1.24.0, onnxruntime 1.32.0, numpy 2.5.5, scipy 1.18.1, scikit-learn 1.10.0, pandas 3.1.2, matplotlib 3.11.2, open-clip-torch 4.3.0, timm 1.0.32, diffusers 0.43.0, ipykernel/nbclient/nbformat, pytest 9.2.0.

**Belum ada dan dibutuhkan kursus ini:** trl, bitsandbytes, sentence-transformers, lm-eval, faiss-cpu, umap-learn, gensim, transformer-lens, sae-lens, nnsight, captum, bertviz, onnxruntime-genai, xgrammar/llguidance/outlines, model2vec, mteb. Cache HF lokal berisi 33 model, hampir semuanya audio (termasuk `openai/whisper-tiny` dan `google/byt5-small`); **tidak ada LLM teks** → model 8.4 harus diunduh saat build (≈ 0,3–1,5 GB per model).

## 9. Implikasi untuk kurikulum

_Tidak dilengkapi: pramuka dihentikan atas permintaan user (24 Des 2026). Isinya dialihkan menjadi deliverable riset semua modul (implikasinya sudah diterapkan perencana ke spesifikasi M05, M06, M13, M16, M22–M24, M26, M28, M38–M40); lihat spesifikasi modul tersebut di `_swarm/curriculum/`._

## 10. Belum terverifikasi & sumber yang bertentangan

_Tidak dilengkapi: pramuka dihentikan atas permintaan user (24 Des 2026). Isinya dialihkan menjadi deliverable riset R00 (toolchain); lihat spesifikasi modul tersebut di `_swarm/curriculum/`._

Yang sudah ditandai R (sekunder) di bagian 1–8 tetap berlaku sebagai "belum terverifikasi".
