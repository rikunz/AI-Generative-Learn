# konfig-model

`config.json` resmi (utuh) dan metadata bobot (jumlah parameter dan dtype dari API Hugging Face, pola layer, hitungan) untuk
21 checkpoint model terbuka. Dikumpulkan riset M20 (sidecar `research/data/R20-bedah-model-terbuka.json`), dikemas orchestrator
sebagai aset pra-gelombang 3 pada 24 Des 2026 (FOUNDATION-SPEC §5). Tidak ada bobot model di aset ini.

Berkas konfigurasi adalah metadata teknis dari repositori resmi masing-masing; lisensi model berikut dicatat dari repositori
resmi (bukan mirror) pada tanggal unduh. Model bergerbang (gated) hanya diambil konfigurasinya.

| Id | Repositori | Revisi (sha) | Lisensi | Diunduh |
|---|---|---|---|---|
| gpt2-small | [openai-community/gpt2](https://huggingface.co/openai-community/gpt2) | `607a30d783df` | mit | 2026-12-24 |
| mixtral-8x7b | [mistralai/Mixtral-8x7B-v0.1](https://huggingface.co/mistralai/Mixtral-8x7B-v0.1) | `fc7ac94680e3` | apache-2.0 | 2026-12-24 |
| mistral-7b-v0.3 | [mistralai/Mistral-7B-v0.3](https://huggingface.co/mistralai/Mistral-7B-v0.3) | `caa1feb0e54d` | apache-2.0 | 2026-12-24 |
| llama-3.1-8b | [meta-llama/Llama-3.1-8B](https://huggingface.co/meta-llama/Llama-3.1-8B) | `d04e592bb4f6` | llama3.1 (gated) | 2026-12-24 |
| olmoe-1b-7b | [allenai/OLMoE-1B-7B-0924](https://huggingface.co/allenai/OLMoE-1B-7B-0924) | `6d84c48581ec` | apache-2.0 | 2026-12-24 |
| smollm2-135m | [HuggingFaceTB/SmolLM2-135M](https://huggingface.co/HuggingFaceTB/SmolLM2-135M) | `93efa2f097d5` | apache-2.0 | 2026-12-24 |
| deepseek-v3 | [deepseek-ai/DeepSeek-V3](https://huggingface.co/deepseek-ai/DeepSeek-V3) | `e815299b0bcb` | — | 2026-12-24 |
| qwen3-0.6b | [Qwen/Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B) | `c1899de289a0` | apache-2.0 | 2026-12-24 |
| qwen3-30b-a3b | [Qwen/Qwen3-30B-A3B](https://huggingface.co/Qwen/Qwen3-30B-A3B) | `ad44e777bcd1` | apache-2.0 | 2026-12-24 |
| kimi-k2-instruct | [moonshotai/Kimi-K2-Instruct](https://huggingface.co/moonshotai/Kimi-K2-Instruct) | `fd1984e2b7a3` | modified-mit | 2026-12-24 |
| gpt-oss-20b | [openai/gpt-oss-20b](https://huggingface.co/openai/gpt-oss-20b) | `6cee5e81ee83` | apache-2.0 | 2026-12-24 |
| qwen3.5-397b-a17b | [Qwen/Qwen3.5-397B-A17B](https://huggingface.co/Qwen/Qwen3.5-397B-A17B) | `8472618112ab` | apache-2.0 | 2026-12-24 |
| gemma-4-31b-it | [google/gemma-4-31B-it](https://huggingface.co/google/gemma-4-31B-it) | `842da3794eaa` | apache-2.0 | 2026-12-24 |
| gemma-4-e2b-it | [google/gemma-4-E2B-it](https://huggingface.co/google/gemma-4-E2B-it) | `4adf15748de9` | apache-2.0 | 2026-12-24 |
| deepseek-v4-flash | [deepseek-ai/DeepSeek-V4-Flash](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash) | `60d8d70770c6` | mit | 2026-12-24 |
| kimi-k3 | [moonshotai/Kimi-K3](https://huggingface.co/moonshotai/Kimi-K3) | `0352df43ab9a` | kimi-k3 | 2026-12-24 |
| minimax-m3 | [MiniMaxAI/MiniMax-M3](https://huggingface.co/MiniMaxAI/MiniMax-M3) | `8f11016727d9` | minimax-community | 2026-12-24 |
| mistral-large-4 | [mistralai/Mistral-Large-4-1T-A52B](https://huggingface.co/mistralai/Mistral-Large-4-1T-A52B) | `6c0166e17ab8` | other | 2026-12-24 |
| glm-5.4 | [zai-org/GLM-5.4](https://huggingface.co/zai-org/GLM-5.4) | `e123c583d8ce` | other | 2026-12-24 |
| qwen4-35b-a3b | [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) | `c93e56b88723` | apache-2.0 | 2026-12-24 |
| deepseek-v4.1-flash-1214 | [deepseek-ai/DeepSeek-V4.1-Flash-1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) | `1589ebaad349` | mit | 2026-12-24 |

**Isi aset:** `paket_konfigurasi`, `porsi_embedding`, `lisensi`, `banding_model`, `tebak_model`, `penampil_3d_vektor_uji`, `vektor_uji`
(struktur sama dengan sidecar R20). **Perubahan:** tidak ada; hanya dipilih kunci yang dipakai lab.
