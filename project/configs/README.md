# configs/ — tangga konfigurasi training, dari mainan sampai GPT-2 XL

Pemilik: **M16 Training skala besar** (`modules/m16-training-skala/`, bagian `s-flops`, `s-memori`, `s-distribusi`).
Rancangan: `research/R16-training-skala.md` §3.2. Ditulis builder M16, 25 Des 2026.

Skala nyata **ditulis dan dijelaskan, tidak dijalankan** (CURRICULUM §5). Yang dijalankan di mesin pembuat kursus hanya
hitungan parameter dan smoke test konfigurasi `smoke` (8.256 parameter).

## Tangga konfigurasi

Rumus parameter gaya GPT-2 dengan embedding diikat ke `lm_head` (M12): N = V·d + T·d + L·(12·d² + 13·d) + 2·d.
Kolom "parameter" dihitung dengan `GPT(cfg).num_params()` dari `llm_mini/model.py` (M13) di device `meta`
(`modules/m16-training-skala/code/konfigurasi_param.py`, **[dijalankan]** 25 Des 2026) dan cocok persis dengan rumus.

| Nama | L | d | H | T | V | Parameter | 6N FLOPs/token | State AdamW 16N | Sumber angka |
|---|---|---|---|---|---|---|---|---|---|
| `smoke` | 2 | 16 | 2 | 16 | 88 | 8.256 | 4,95·10⁴ | 0,13 MB | preset `CONFIGS["smoke"]` (FOUNDATION-SPEC §3.4, R13) |
| `mini` | 2 | 32 | 2 | 32 | 88 | 29.312 | 1,76·10⁵ | 0,47 MB | preset `CONFIGS["mini"]` (FOUNDATION-SPEC §3.4, R13) |
| `stories260k` (gaya Llama, GQA 4 KV head, FFN 172) | 5 | 64 | 8 | 512 | 512 | 260.032 | 1,56·10⁶ | 4,2 MB | `karpathy/tinyllamas` (FACTS §3, R01/R13); rumus GPT-2 di atas tidak berlaku |
| `gpt2` (small) | 12 | 768 | 12 | 1.024 | 50.257 | 124.439.808 | 7,47·10⁸ | 1,99 GB | `config.json` `openai-community/gpt2` (FACTS §3, R12) |
| `gpt2-medium` | 24 | 1.024 | 16 | 1.024 | 50.257 | 354.823.168 | 2,13·10⁹ | 5,68 GB | `config.json` `openai-community/gpt2-medium` (dibuka 25 Des 2026) |
| `gpt2-large` | 36 | 1.280 | 20 | 1.024 | 50.257 | 774.030.080 | 4,64·10⁹ | 12,38 GB | `config.json` `openai-community/gpt2-large` (dibuka 25 Des 2026) |
| `gpt2-xl` | 48 | 1.600 | 25 | 1.024 | 50.257 | 1.557.611.200 | 9,35·10⁹ | 24,92 GB | `config.json` `openai-community/gpt2-xl` (dibuka 25 Des 2026) |

**Catatan wajib.** Paper GPT-2 menulis 117M dan 345M untuk dua model terkecil; README resmi `openai/gpt-2` mengakui
hitungan awal itu keliru (FACTS §3). Angka di tabel adalah hitungan ulang dari konfigurasi.

## Perkiraan compute untuk "20 token per parameter" (aturan praktis, bukan hukum)

D = 20·N, C = 6·N·D, satu H100 SXM bf16 dense 989 TFLOPS pada MFU 40%:
GPU-jam = C / (989·10¹² × 0,40 × 3.600). Ini **ilustrasi**: rasio optimal bergantung konstanta
scaling law yang dipakai (M16 `s-scaling-laws`), dan praktik 2024–2026 sengaja melatih model kecil jauh lebih lama.

| Nama | D = 20N | C = 6ND | GPU-jam H100 (MFU 40%) |
|---|---|---|---|
| `gpt2` | 2,49·10⁹ token | 1,86·10¹⁸ | ±1,3 |
| `gpt2-medium` | 7,10·10⁹ token | 1,51·10¹⁹ | ±10,6 |
| `gpt2-large` | 1,55·10¹⁰ token | 7,19·10¹⁹ | ±50,5 |
| `gpt2-xl` | 3,12·10¹⁰ token | 2,91·10²⁰ | ±204 |

Bandingkan dengan angka run nyata yang dipublikasikan (bukan perkiraan): nanochat setara GPT-2 memakai
4,33·10¹⁹ FLOPs di 8×H100 (README dan LEADERBOARD nanochat, dikutip R16 §2.7), lebih banyak dari
"20 token per parameter" GPT-2 small karena modelnya lain dan targetnya skor, bukan rasio.

## Memakai konfigurasi dengan `train.py` dan `train_ddp.py`

Preset diambil dari `llm_mini.model.CONFIGS` (`smoke`, `mini`, `stories260k`, `gpt2-small`). Dari folder `project/`:

```bash
# [smoke] satu proses (M13)
python -m llm_mini.train --config smoke --max_iters 20 --batch_size 16 --learning_rate 1e-2 --warmup_iters 2 --eval_interval 10
# [smoke] dua proses CPU, backend gloo (M16): kesetaraan gradien + checksum bobot
python -m torch.distributed.run --standalone --nproc_per_node=2 -m llm_mini.train_ddp --config smoke --max_iters 20 --check_equivalence
# [tidak dijalankan: butuh 8 GPU] satu node, 8 GPU, NCCL — token per langkah global tetap 524.288
torchrun --standalone --nproc_per_node=8 -m llm_mini.train_ddp --config gpt2-small --batch_size 16 --total_batch_tokens 524288
```

`train_ddp.main(config_path)` juga menerima berkas JSON dengan kunci yang sama dengan nama argumen CLI, misalnya:

```json
{"config": "smoke", "max_iters": 20, "check_equivalence": true, "data_dir": "data/mini", "out_dir": "out/ddp"}
```

Keluaran nyata smoke dua proses (25 Des 2026, Windows, torch 2.16.0+cpu) ada di
`modules/m16-training-skala/code/README.md`.

## Memori yang harus muat (training penuh, AdamW, presisi campuran bf16)

Bobot + gradien + state = 16 byte per parameter (2 + 2 + 4 master + 4 + 4), belum termasuk aktivasi
(M16 `s-memori`, `lab-memori-training`). `gpt2-xl` saja sudah 24,9 GB sebelum aktivasi; model 7B butuh ±112 GB, jadi
tidak muat di satu GPU 80 GB tanpa sharding (FSDP/ZeRO) atau teknik lain.
