# Salinan lokal config.json resmi (7 model)

Dipakai `code/introspeksi_arsitektur.py` supaya bisa berjalan tanpa jaringan. Sembilan model lain di modul ini dibaca dari
aset kursus `assets/models/konfig-model.js` (lihat `assets/models/konfig-model.NOTICE.md`).

Berkas di folder ini adalah `config.json` apa adanya dari repositori resmi Hugging Face, diunduh riset M18 pada
24 Des 2026 (`https://huggingface.co/<repo>/raw/main/config.json`) dan disalin tanpa perubahan oleh builder M18
pada 25 Des 2026. Tanggal repo = `createdAt` dari `https://huggingface.co/api/models/<repo>`, bukan tanggal pengumuman.
Isinya hanya metadata arsitektur (tanpa bobot). Lisensi model dicatat dari tag repositori resmi.

| Berkas | Repo | Revisi (sha) | Repo dibuat | Lisensi |
|---|---|---|---|---|
| `Qwen__Qwen3-Next-80B-A3B-Instruct.config.json` | Qwen/Qwen3-Next-80B-A3B-Instruct | `9c7f2fbe8446` | 2025-09-09 | apache-2.0 |
| `moonshotai__Kimi-Linear-48B-A3B-Instruct.config.json` | moonshotai/Kimi-Linear-48B-A3B-Instruct | `e1df551a4471` | 2025-10-30 | mit |
| `deepseek-ai__DeepSeek-V3.2.config.json` | deepseek-ai/DeepSeek-V3.2 | `a7e62ac04ecb` | 2025-12-01 | mit |
| `deepseek-ai__DeepSeek-V4-Pro.config.json` | deepseek-ai/DeepSeek-V4-Pro | `b5968e9190ef` | 2026-04-22 | mit |
| `MiniMaxAI__MiniMax-M1-80k.config.json` | MiniMaxAI/MiniMax-M1-80k | `8d1494b1a260` | 2025-06-13 | apache-2.0 |
| `MiniMaxAI__MiniMax-M2.config.json` | MiniMaxAI/MiniMax-M2 | `2a6104622dd8` | 2025-10-22 | other |
| `nvidia__Nemotron-Labs-Cascade-3-30B-A3B.config.json` | nvidia/Nemotron-Labs-Cascade-3-30B-A3B | `382ac0c782af` | 2026-12-18 | other |

Field pola layer yang dibaca: `full_attention_interval` (Qwen3-Next), `linear_attn_config` (Kimi; indeks **berbasis 1**),
`index_topk`/`index_n_heads` (DeepSeek-V3.2), `compress_ratios` (DeepSeek-V4-Pro; entri terakhir untuk layer MTP),
`attn_type_list` (MiniMax-M1 dan M2; 0 = lightning, 1 = softmax), `hybrid_override_pattern` (Nemotron; M = Mamba-2,
E = MoE, * = attention).
