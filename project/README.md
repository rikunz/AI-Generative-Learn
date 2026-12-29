# project/ — proyek benang merah `llm_mini`

Kode Python kursus **Generative AI Engineering**: sebuah GPT kecil beserta alat pendukungnya, dibangun dari nol
oleh modul-modul kursus. Pemilik berkas ini: **M00 Orientasi, Peta Jalan & Setup** (versi awal ditulis orchestrator
pada Fase 0B, dilengkapi builder M00 pada 24 Des 2026).

## Apa itu `llm_mini`

`llm_mini` adalah satu basis kode yang tumbuh modul demi modul, mengikuti siklus hidup sebuah LLM:

tokenizer (M06) → model GPT (M10–M13) → training (M13, M16) → SFT (M22) → LoRA (M23) → DPO/GRPO (M24)
→ generasi (M26) → retrieval dan RAG (M28–M29) → tool dan agent (M31–M33) → kuantisasi (M38) → serving (M39)
→ evaluasi (M40) → interpretability (M41–M42).

Setiap berkas punya **tepat satu modul pemilik**. Modul lain memakai antarmukanya tanpa mengubahnya. Stub yang ada
sejak Fase 0B memuat nama dan signature publik yang tidak boleh diubah, karena dipakai modul lain
(keputusan antarmuka: `_swarm/FOUNDATION-SPEC.md` §3.4).

## Menyiapkan lingkungan

Ikuti bagian **Setup lingkungan** di modul M00 (`modules/m00-orientasi/index.html#s-setup`), lalu dari root kursus:

```bash
python project/check_env.py      # harus mencetak "OK: pemeriksaan inti lolos." dan keluar 0
```

`check_env.py` memeriksa Python (≥ 3.12, karena numpy 2.5.5 yang dipin kursus memintanya), versi 16 paket, RAM
dalam GiB, core fisik dan thread torch, akselerator, CLI `hf`, dan ruang kosong drive cache. Keluaran nyatanya di
mesin pembuat ada di `modules/m00-orientasi/code/README.md`. Di mesin pembuat kursus, Python yang dipakai adalah
`.work/venv/Scripts/python.exe` (3.12, CPU).

## Aturan

- Inti `llm_mini` hanya bergantung pada `torch`, `numpy`, dan `regex` (FOUNDATION-SPEC §3.4). Library lain dipakai
  di `modules/<modul>/code/`, bukan di inti.
- **Satu berkas, satu pemilik** (tabel di bawah; sumber: `_swarm/OWNERSHIP.md`).
- **Training sungguhan tidak dijalankan.** Kode training ditulis lengkap dan dijelaskan, tetapi yang dijalankan hanya
  smoke test ≤ 60 detik pada konfigurasi mainan; angka hasil training dikutip dari sumber (CURRICULUM §5).
- Docstring setiap berkas menyebut **tingkat verifikasi**-nya: `[dijalankan]`, `[smoke]`, `[introspeksi]`, atau
  `[tidak dijalankan: alasan]`.
- Konvensi bersama: `GPT.forward(idx, targets=None) -> (logits, loss)` dengan `ignore_index=-100`; RoPE pasangan
  bertetangga (gaya llama2.c); RNG `llm_mini.rng.Rng` identik bit demi bit dengan RNG library JavaScript kursus.

## Menjalankan smoke test

Dari folder `project/`:

```bash
python -m pytest -q tests
```

Selama berkas pemiliknya masih stub, tes dilewati. Keluaran nyata 26 Des 2026 sesudah M00–M46 lolos QA (venv kursus): `204 passed in 75.47s`, tanpa yang dilewati (pagi, M00–M39: `122 passed, 2 skipped in 31.61s`; dini hari, M00–M29: `57 passed, 3 skipped in 29.38s`; 25 Des malam, M00–M25: `33 passed, 3 skipped in 63.12s`). Diukur terpisah saat mesin sibuk: `test_smoke_sft` 23,2 dtk, `test_smoke_rl` 20,3 dtk, `test_linear_attention` ±22 dtk, `test_smoke_lora` 9,4 dtk.

## Peta berkas → modul pemilik

Kolom "tingkat verifikasi" adalah rencana yang dibaca dari spesifikasi modul pemilik (`_swarm/curriculum/MNN-*.md`);
kolom "status" adalah keadaan 26 Des 2026: M00–M46 lolos QA orchestrator (gelombang 1–7 selesai).

| Berkas | Modul pemilik | Tingkat verifikasi (rencana) | Status |
|---|---|---|---|
| `README.md` | M00 Orientasi & setup | dokumen | selesai |
| `check_env.py` | M00 Orientasi & setup | `[dijalankan]` | selesai |
| `configs/README.md` | M16 Training skala besar | dokumen (konfigurasi berlabel + sumber angka) | selesai (tangga konfigurasi `smoke` 8.256 parameter sampai GPT-2 XL) |
| `capstone/README.md` | M46 LLMOps & capstone | dokumen (tiga capstone + rubrik) | selesai (capstone A GPT mini, B RAG, C interpretability; rubrik 100 poin; perencana di Lab 46.7) |
| `llm_mini/tokenizer.py` | M06 Tokenisasi | `[dijalankan]` | selesai (uji: `tests/test_tokenizer.py`) |
| `llm_mini/attention.py` | M10 Self-attention | `[dijalankan]` | selesai (uji: `modules/m10-self-attention/code/uji_attention.py`) |
| `llm_mini/rope.py` | M11 Informasi posisi & RoPE | `[dijalankan]` | selesai (uji: `tests/test_rope.py`) |
| `llm_mini/blocks.py` | M12 Blok Transformer | `[dijalankan]` | selesai (dipakai `model.py`; uji lewat `tests/test_smoke_pretrain.py`) |
| `llm_mini/model.py` | M13 GPT dari nol | `[smoke]` (lewat `test_smoke_pretrain.py`) | selesai |
| `llm_mini/train.py` | M13 GPT dari nol | `[smoke]` | selesai |
| `llm_mini/sample.py` | M13 GPT dari nol | `[dijalankan]` | selesai |
| `llm_mini/prepare_mini.py` | M13 GPT dari nol | `[dijalankan]` | selesai |
| `llm_mini/data.py` | M15 Data untuk LLM | `[dijalankan]` (pada Bahasa Mini) | selesai (uji: `tests/test_data.py`) |
| `llm_mini/train_ddp.py` | M16 Training skala besar | `[smoke]` (dua proses CPU) | selesai (smoke: `modules/m16-training-skala/code/smoke_train_ddp.py`, torchrun 2 proses gloo, ±35 dtk; di luar pytest) |
| `llm_mini/attention_variants.py` | M17 Efisiensi attention | `[dijalankan]` (uji GQA = MHA) | selesai (uji: `tests/test_attention_variants.py`) |
| `llm_mini/linear_attention.py` | M18 Attention konteks sejuta token | `[smoke]` + uji kesetaraan rekuren/paralel | selesai (uji: `tests/test_linear_attention.py`) |
| `llm_mini/moe.py` | M19 Mixture of Experts | `[smoke]` | selesai (uji + smoke: `modules/m19-mixture-of-experts/code/uji_moe.py`, ±45 dtk, sampai ±68 dtk saat mesin sibuk; di luar pytest). Signature stub dipertahankan; tambahan keyword-only `n_shared`, `z_alpha`, `norm_topk` dan metode `n_params()` |
| `llm_mini/inspect_config.py` | M20 Bedah model terbuka | `[dijalankan]` | selesai (uji: `tests/test_inspect_config.py`). Antarmuka stub `summarize(config) -> dict` dipertahankan |
| `llm_mini/chat_template.py` | M22 Instruction tuning & chat | `[dijalankan]` | selesai (uji: `tests/test_smoke_sft.py`; kembar perender JS di Lab 22.3) |
| `llm_mini/sft.py` | M22 Instruction tuning & chat | `[smoke]` | selesai (uji: `tests/test_smoke_sft.py`). `resize_vocab` memakai `dataclasses.replace`, karena preset `CONFIGS` dipakai bersama |
| `llm_mini/lora.py` | M23 LoRA & fine-tuning efisien | `[smoke]` | selesai (uji: `tests/test_smoke_lora.py`). Signature stub dipertahankan; tambahan `lora_parameters`, `count_params`, `lora_state_dict`, `load_lora_state_dict` (R23 §11) |
| `llm_mini/dpo.py` | M24 RLHF, DPO & GRPO | `[smoke]` | selesai (uji: `tests/test_smoke_rl.py`). Signature stub dipertahankan: `dpo_loss(..., label_smoothing) -> (loss, info)`, `label_smoothing` = cDPO (label lunak 1 − ε); ditambah `sequence_logprobs`, `make_preference_pairs`, `train_dpo` |
| `llm_mini/grpo.py` | M24 RLHF, DPO & GRPO | `[smoke]` | selesai (uji: `tests/test_smoke_rl.py`). `grpo_step` membaca panjang completion dari `reward_fn.max_new` (default 2); berisi `sft_pemanasan_t6` karena `sft.py` (M22) masih stub saat M24 dibangun |
| `llm_mini/generate.py` | M26 Decoding & sampling | `[dijalankan]` | selesai (uji: `tests/test_generate.py`). Signature stub `process_logits` dan `generate` dipertahankan; tambahan `pick`, `DFAConstraint`, `dfa_pilihan`/`dfa_tanggal`/`dfa_struktur`, `token_strings_llama2c`, `speculative_step_distribution`, `speculative_generate` |
| `llm_mini/context_budget.py` | M27 Context engineering | `[dijalankan]` | selesai (uji: `tests/test_context_budget.py`). Signature stub dipertahankan; tambahan dataclass `BudgetReport` (nilai kembali `budget`) dan `chatml_overhead(tok)`: overhead ChatML nyata 26,7 token/pesan dengan tokenizer proyek, 13,0 dengan o200k (angka praktis stub = 4) |
| `llm_mini/retrieval.py` | M28 Embedding & vector search | `[dijalankan]` | selesai (uji: `tests/test_retrieval.py`). Signature stub dipertahankan; tambahan `rrf_scores()` (RRF beserta skor) dan `evaluate()` (recall@k, hit@5, MRR@10, nDCG@10). `BM25.search` hanya mengembalikan dokumen berskor > 0; `rrf()` mengembalikan id saja |
| `llm_mini/rag.py` | M29 RAG | `[dijalankan]` | selesai (uji: `tests/test_rag.py`). Signature stub dipertahankan; tambahan `doc_plain`, `jumlah_chunk`, `token_indeks`, `chunks_korpus`, `pecah_kalimat`, `cek_dukungan`, `generator_tiruan`, `jalankan`, konstanta `INSTRUKSI` dan `STOP`. `IndeksRAG` memakai `retrieval.rrf_scores` (M28) bila ada |
| `llm_mini/calibration.py` | M30 Halusinasi & kalibrasi | `[dijalankan]` | selesai (uji: `tests/test_calibration.py`). Signature stub dipertahankan (`nll(probs, labels)` menerima peluang; `risk_coverage` mengembalikan 3 nilai); tambahan `brier`, `summarize(logits, labels, T=1.0, n_bins=10)` untuk M40/M46, dan blok `__main__` |
| `llm_mini/tools.py` | M31 Tool use & MCP | `[dijalankan]` (model tiruan) | selesai (uji: `tests/test_tools.py`). Antarmuka stub dipertahankan (`Tool.parameters`, `schemas()`, `validate`, `execute → {ok, result/error}`, `run_loop(..., max_turns=8)`); tambahan `validate_args`, `ToolError`, `run_call`, `buat_registri`, `ModelTiruan`, `skenario`, `ke_openai`, `pesan_user`. Validator mengikuti jsonschema 4.26.0 (enum tetap diperiksa walau type gagal) |
| `llm_mini/agent.py` | M32 Agent | `[dijalankan]` (model tiruan) | selesai (uji: `tests/test_agent.py`). Memakai `ToolRegistry` dan `pesan_user` dari `tools.py` (M31); eksekusi tool lewat `ToolRegistry.execute`; empat kondisi berhenti (jawaban, batas putaran, pengulangan, anggaran token); `HasilAgent.putaran` = jumlah pemanggilan model; belum memanggil `guardrail.py` (M43 bisa membungkus `ToolRegistry.execute`) |
| `llm_mini/harness.py` | M33 Harness & multi-agent | `[dijalankan]` (simulasi) | selesai (uji: `tests/test_harness.py`). Simulasi discrete-event antrean jalur (`run_lanes`, `make_fake_agent`, `Stage`, `makespan_formula`); limit "fail" lawan "wait", gagal acak dan percobaan ulang; dipakai Lab 33.4 lewat `SIM.lanes` |
| `llm_mini/quantize.py` | M38 Kuantisasi & distilasi | `[dijalankan]` | selesai (uji: `tests/test_quantize.py`). Signature stub dipertahankan; per tensor = per tensor logis (q, k, v dipotong dari `c_attn`). Fungsi publik tambahan untuk M39/M46: `kl_to_reference`, `top1_agreement`, `evaluate`, `sensitivity_scan`, `logical_tensors`, `fake_quant_ste` |
| `llm_mini/serve.py` | M39 Inference & serving | `[smoke]` (lewat `test_smoke_serve.py`) | selesai. Signature stub `create_app(model, tokenizer=None, max_batch=8)` dipertahankan karena dipakai M46; antrean, batas token, dan sampling di `app.state.engine.cfg` (`ServeConfig`); memakai `process_logits` + `pick` dari `generate.py`. Jangan pakai `from __future__ import annotations` (FastAPI membaca `req` sebagai query, HTTP 422) |
| `llm_mini/eval.py` | M40 Evaluasi | `[dijalankan]` | selesai (uji: `tests/test_eval.py`; dipakai `tests/test_eval_gate.py` M46). `wilson` memakai batas eksak untuk k = 0 dan k = n; `mc_accuracy` dan `evaluate` menghitung seri sebagai salah (`_benar`, perbaikan orchestrator atas laporan M46, karena jawaban Bahasa Mini selalu di indeks 0) |
| `llm_mini/hooks.py` | M41 Interpretability I | `[dijalankan]` | selesai (uji: `tests/test_hooks.py`). Signature stub dipertahankan (`capture`, `run_with_ablation`, `run_with_patch`, `logit_lens`); tambahan `hook_points`, `hooks`, `run_with_cache`, `run_with_hooks`, `ablate_head`, `patch_from`, `attention_pattern`, `induction_scores`, `direct_logit_attribution`. Dict dari `capture()` baru terisi sesudah blok `with` selesai |
| `llm_mini/sae.py` | M42 Interpretability II | `[smoke]` | selesai (uji: `tests/test_smoke_sae.py`). `collect_activations` memakai `hooks.capture` (M41) |
| `llm_mini/guardrail.py` | M43 Safety & regulasi | `[dijalankan]` | selesai (uji: `tests/test_guardrail.py`). Aturan regex tanpa skor classifier; gerbang tool bisa dipasang pada loop agent M32 (`pasang_gerbang`) |
| `llm_mini/cost.py` | M45 Ekonomi & pemilihan model | `[dijalankan]` | selesai (uji: `tests/test_cost.py`; dicek silang M46). Pakai `muat_tabel()` dari aset `harga-snapshot`: default stub `HargaModel(inklusif=True)` berarti ambang ≥, padahal OpenAI dan Anthropic memakai > |
| `tests/test_smoke_pretrain.py` | M13 GPT dari nol | `[smoke]` (< 60 dtk; loss awal ≈ ln V, loss turun) | selesai (6 lolos, ±2,5 dtk) |
| `tests/test_tokenizer.py` | M06 Tokenisasi (disalin orchestrator dari `modules/m06-tokenisasi/code/`) | `[dijalankan]` | selesai (5 lolos) |
| `tests/test_rope.py` | M11 Informasi posisi & RoPE (pembungkus orchestrator untuk `modules/m11-posisi/code/uji_rope_proyek.py`) | `[dijalankan]` | selesai (1 lolos, ±6 dtk; butuh transformers) |
| `tests/test_data.py` | M15 Data untuk LLM (pembungkus orchestrator untuk `modules/m15-data-llm/code/uji_data.py`) | `[dijalankan]` | selesai (1 lolos, ±2,7 dtk) |
| `tests/test_attention_variants.py` | M17 Efisiensi attention (pembungkus orchestrator untuk `modules/m17-efisiensi-attention/code/uji_attention_variants.py`) | `[smoke]` (forward saja) | selesai (1 lolos, ±4 dtk) |
| `tests/test_inspect_config.py` | M20 Bedah model terbuka (pembungkus orchestrator untuk `modules/m20-bedah-model-terbuka/code/uji_inspect_config.py`) | `[dijalankan]` | selesai (1 lolos, < 1 dtk; tanpa jaringan) |
| `tests/test_linear_attention.py` | M18 Attention konteks sejuta token (pembungkus orchestrator untuk `modules/m18-attention-sejuta-token/code/uji_linear_attention.py`) | `[dijalankan]` + `[smoke]` 600 langkah | selesai (1 lolos, ±22 dtk) |
| `tests/test_smoke_sft.py` | M22 Instruction tuning & chat | `[smoke]` | selesai (5 lolos, 23,2 dtk; mask label −100, loss asisten turun, resize vocab) |
| `tests/test_smoke_lora.py` | M23 LoRA & fine-tuning efisien | `[smoke]` | selesai (8 lolos, 9,4 dtk; B = 0 → logit identik, gradien hanya ke adapter, merge/unmerge) |
| `tests/test_smoke_rl.py` | M24 RLHF, DPO & GRPO | `[smoke]` | selesai (4 lolos, 20,3 dtk; DPO margin naik, GRPO dengan SFT pemanasan: P(benar) naik ≥ 0,15) |
| `tests/test_generate.py` | M26 Decoding & sampling (pembungkus orchestrator untuk `modules/m26-decoding-sampling/code/test_generate.py`) | `[dijalankan]` | selesai (7 lolos, ±5 dtk; warper = transformers, paritas JS, kekangan K1–K3, speculative eksak) |
| `tests/test_harness.py` | M33 Harness & multi-agent (pembungkus orchestrator untuk `modules/m33-harness-agent/code/test_harness.py`) | `[dijalankan]` | selesai (14 lolos termasuk parametrize, < 1 dtk) |
| `tests/test_agent.py` | M32 Agent (pembungkus orchestrator untuk `modules/m32-agent/code/test_agent.py`) | `[dijalankan]` | selesai (10 lolos, < 1 dtk; model tiruan) |
| `tests/test_tools.py` | M31 Tool use & MCP (pembungkus orchestrator untuk `modules/m31-tool-use-mcp/code/test_tools.py`) | `[dijalankan]` | selesai (8 lolos, < 1 dtk; pustaka standar) |
| `tests/test_calibration.py` | M30 Halusinasi & kalibrasi (pembungkus orchestrator untuk `modules/m30-halusinasi/code/test_calibration.py`) | `[dijalankan]` | selesai (7 uji + doctest modul, 8 lolos, ±1 dtk; ECE, AURC, T* sintetis 1,80 dan Qwen 1,68) |
| `tests/test_context_budget.py` | M27 Context engineering (pembungkus orchestrator untuk `modules/m27-prompting-konteks/code/test_context_budget.py`) | `[dijalankan]` | selesai (4 uji + doctest modul, 5 lolos, < 1 dtk) |
| `tests/test_retrieval.py` | M28 Embedding & vector search (pembungkus orchestrator untuk `modules/m28-embedding-vector-search/code/uji_retrieval.py`) | `[dijalankan]` | selesai (5 lolos, < 1 dtk; tanpa torch; metrik global korpus-mini-id) |
| `tests/test_rag.py` | M29 RAG | `[dijalankan]` (tanpa model, tanpa jaringan) | selesai (7 lolos, < 1 dtk; uji `IndeksRAG` aktif sejak `retrieval.py` M28 terisi) |
| `tests/test_smoke_serve.py` | M39 Inference & serving | `[smoke]` | selesai (4 lolos, ±4 dtk tanpa model terunduh: stream token = `generate()` M26, SSE gaya OpenAI termasuk chunk usage dengan choices kosong, 429 + Retry-After, pembatalan saat klien putus) |
| `tests/test_quantize.py` | M38 Kuantisasi & distilasi (pembungkus orchestrator untuk `modules/m38-kuantisasi-distilasi/code/test_quantize.py`) | `[smoke]` | selesai (20 lolos + doctest = 21, ±4 dtk; inferensi stories260K tanpa training) |
| `tests/test_smoke_sae.py` | M42 Interpretability II | `[smoke]` | selesai (6 lolos, ±5 dtk) |
| `tests/test_eval.py` | M40 Evaluasi (pembungkus orchestrator untuk `modules/m40-evaluasi/code/test_eval.py`) | `[dijalankan]` + `[smoke]` | selesai (7 lolos + doctest ELLIPSIS = 8, ±5 dtk) |
| `tests/test_hooks.py` | M41 Interpretability I (pembungkus orchestrator untuk `modules/m41-interp-dasar/code/test_hooks.py`) | `[smoke]` | selesai (7 lolos, ±8 dtk; doctest hooks.py sengaja tidak dijalankan karena contohnya memakai path relatif) |
| `tests/test_guardrail.py` | M43 Safety & regulasi (pembungkus orchestrator untuk `modules/m43-safety-regulasi/code/test_guardrail.py`) | `[dijalankan]` | selesai (7 lolos, < 1 dtk) |
| `tests/test_cost.py` | M45 Ekonomi & pemilihan model (pembungkus orchestrator untuk `modules/m45-ekonomi-model/code/test_cost.py`) | `[dijalankan]` | selesai (34 lolos, < 1 dtk; 27 vektor sidecar dan grid permukaan) |
| `tests/test_eval_gate.py` | M46 LLMOps & capstone | `[dijalankan]` (pada n-gram Bahasa Mini) | selesai (20 lolos, ±1,5 dtk; penilai sendiri dengan seri = salah) |

Berkas infrastruktur di luar OWNERSHIP, ditulis orchestrator pada Fase 0B dan tidak diubah modul:

| Berkas | Isi |
|---|---|
| `llm_mini/__init__.py` | paket dan versi |
| `llm_mini/bahasa_mini.py` | Bahasa Mini v1, kembar `TXT.mini` di library JavaScript |
| `llm_mini/rng.py` | replika mulberry32 + Box–Muller dari JavaScript |
| `pyproject.toml` | metadata paket; dependensi inti `torch`, `numpy`, `regex` |
| `tests/conftest.py` | menambahkan `project/` ke `sys.path` untuk pytest |
