# Kode pendamping M39 — Inference Engine & Serving

Semua skrip memakai Python 3.12.10 dari venv kursus (`.work/venv`). Tidak ada training: yang dijalankan adalah
hitungan non-neural (simulator, rumus kapasitas), inferensi CPU model publik kecil (SmolLM2-135M-Instruct lewat
transformers; Qwen3-0.6B Q4_0 lewat llama-server), dan smoke test server streaming dengan model mainan berbobot acak.
Keluaran di bawah adalah keluaran nyata pada **26 Des 2026** di laptop pembuat kursus (i7-12700H, 4 thread,
RAM LPDDR5-4800, Windows 11), dengan beban paralel dari agent lain: angka waktu CPU berderau ±20–35%.
Di Windows set `PYTHONIOENCODING=utf-8` agar karakter λ, ×, dan → tercetak benar.

| Berkas | Isi | Tingkat |
|---|---|---|
| `benchmark_latensi.py` | TTFT dan TPOT SmolLM2-135M-Instruct (fp32) dengan loop prefill/decode manual; variasi panjang prompt dan batch | `[dijalankan]`, ±1 menit |
| `mesin_cpu_contoh.py` | llama-server (llama.cpp b13683, biner Windows CPU) sebagai proses anak: cold start, TTFT/TPOT lewat SSE, prefix cache, thinking, konkurensi, `/metrics` | `[dijalankan]`, ±50 detik |
| `simulasi_batching.py` | port Python Lab 39.2 (batch statis vs continuous batching); angka identik dengan readout lab | `[dijalankan]`, < 1 detik |
| `kapasitas_biaya.py` | batas lebar pita, roofline, biaya per 1M token, titik impas, replika (hukum Little + Erlang C), cold start | `[dijalankan]`, < 1 detik |
| `buat_aset_tabel.py` | pembuat aset `assets/models/tabel-mesin-inferensi.js` dari sidecar R39 | `[dijalankan]`, < 1 detik |
| `../../../project/llm_mini/serve.py` | server streaming proyek (pemilik M39): antrean berbatas, penjadwal tingkat iterasi, SSE gaya OpenAI, `/metrics` | `[smoke]` |
| `../../../project/tests/test_smoke_serve.py` | 4 uji: token stream = `generate()`, format SSE, 429, pembatalan | `[smoke]`, ±4 detik |
| contoh perintah vLLM/SGLang (di halaman, `#s-mesin-inferensi`) | server GPU | `[tidak dijalankan: butuh GPU NVIDIA/AMD dan Linux; tanpa wheel Windows]` |

Simulator Lab 39.3 (memori KV) dan Lab 39.5 (topologi) hanya ada di `labs.js`; vektor ujinya (research/data/R39-inference-serving.json)
diperiksa `VAI.m39.selftest()` di browser: 151/151 baris lolos.

## 1. `python code/benchmark_latensi.py --prompt 32 128 512 1024 --batch 1 4 8 16 --repeat 3`

Model dari cache `.work/cache/hf` (mode offline). Baris progres pemuatan bobot dihilangkan.

```text
transformers 5.27.1 | torch 2.16.0+cpu | thread 4
HuggingFaceTB/SmolLM2-135M-Instruct: 134,515,008 parameter, 538,060,032 byte fp32 → batas lebar pita laptop 76,8 GB/s ≈ 142.7 token/dtk

-- panjang prompt (B = 1, 32 token baru, median 3 ulangan)
L=   32 B=1 : TTFT    70.4 ms ( 454.6 token/dtk prefill)  TPOT  30.02 ms  (rentang TPOT 26.7–30.8)
L=  128 B=1 : TTFT   196.9 ms ( 650.2 token/dtk prefill)  TPOT  29.98 ms  (rentang TPOT 28.8–30.3)
L=  512 B=1 : TTFT   770.5 ms ( 664.5 token/dtk prefill)  TPOT  28.80 ms  (rentang TPOT 28.4–28.8)
L= 1024 B=1 : TTFT  1821.8 ms ( 562.1 token/dtk prefill)  TPOT  35.62 ms  (rentang TPOT 31.4–51.0)

-- ukuran batch (prompt 64 token, 32 token baru, median 3 ulangan)
L=   64 B= 1: TTFT   130.2 ms  TPOT  27.02 ms  agregat   37.0 token/dtk  per pengguna  37.0 token/dtk
L=   64 B= 4: TTFT   355.2 ms  TPOT  38.28 ms  agregat  104.5 token/dtk  per pengguna  26.1 token/dtk
L=   64 B= 8: TTFT   750.3 ms  TPOT  48.28 ms  agregat  165.7 token/dtk  per pengguna  20.7 token/dtk
L=   64 B=16: TTFT  1524.0 ms  TPOT  60.47 ms  agregat  264.6 token/dtk  per pengguna  16.5 token/dtk
```

Bandingkan dengan riset (24 Des): B = 1 → 32,6 token/dtk (TPOT 30,6 ms), B = 16 → 269,9 token/dtk (TPOT 59,3 ms).
Selisihnya derau beban mesin; polanya sama.

## 2. `python code/mesin_cpu_contoh.py --server <folder>\llama-server.exe --model <folder>\Qwen3-0.6B-Q4_0.gguf`

Biner `llama-b13683-bin-win-cpu-x64.zip` (27.768.909 byte) dan model `Qwen3-0.6B-Q4_0.gguf` (428.970.080 byte, Apache-2.0)
diambil dari folder riset (`.work/scratch/riset-M39/`). Tanpa keduanya skrip mencetak petunjuk unduh dan keluar dengan kode 0.

```text
version: 1.2.0-dev (build 13683, commit d5805a310)
model Qwen3-0.6B-Q4_0.gguf (428,970,080 byte), 4 thread, konteks 4096, greedy
cold start: 1.65 s sampai /health 200
prompt 90 token          TTFT   0.315 s | TPOT  14.05 ms |  39 event | server: prompt_n 87, cache_n 3, prefill 292.1 tok/s, decode 71.2 tok/s
  diulang (prefix cache) TTFT   0.040 s | TPOT  13.99 ms |  39 event | server: prompt_n 1, cache_n 89, prefill 72.2 tok/s, decode 71.4 tok/s
prompt 794 token         TTFT   3.080 s | TPOT  22.50 ms |  58 event | server: prompt_n 726, cache_n 68, prefill 236.5 tok/s, decode 44.5 tok/s
  diulang (prefix cache) TTFT   0.043 s | TPOT  22.12 ms |  58 event | server: prompt_n 1, cache_n 793, prefill 43.5 tok/s, decode 45.2 tok/s
prompt 3098 token        TTFT  15.585 s | TPOT  53.42 ms |  58 event | server: prompt_n 2326, cache_n 772, prefill 149.3 tok/s, decode 18.7 tok/s
  diulang (prefix cache) TTFT   0.072 s | TPOT  52.91 ms |  58 event | server: prompt_n 1, cache_n 3097, prefill 19.3 tok/s, decode 18.9 tok/s
thinking mati : token pertama 0.291 s, jawaban pertama 0.291 s, 0 event thinking + 95 jawaban, total 1.60 s
thinking hidup: token pertama 0.204 s, jawaban pertama 5.378 s, 340 event thinking + 36 jawaban, total 5.96 s
/metrics: llamacpp:prompt_tokens_total 3238, llamacpp:prompt_tokens_cached_total 4822, llamacpp:tokens_predicted_total 797, llamacpp:kv_preemptions_total 0
-np 4, 1 serentak: agregat  66.9 tok/s | TPOT per pengguna 13.8 ms | TTFT 0.12 s
-np 4, 2 serentak: agregat  83.4 tok/s | TPOT per pengguna 21.8, 21.8 ms | TTFT 0.23, 0.23 s
-np 4, 4 serentak: agregat 127.2 tok/s | TPOT per pengguna 27.2, 27.2, 30.2, 27.2 ms | TTFT 0.44, 0.43, 0.11, 0.44 s
```

Selisih terhadap riset (24 Des, mesin lebih sibuk): TTFT 0,42 / 4,09 / 20,92 dtk → 0,32 / 3,08 / 15,59 dtk; agregat
51,1 / 63,0 / 95,9 → 66,9 / 83,4 / 127,2 token/dtk. Semua hitungan token identik (greedy deterministik).

Perintah `curl` di halaman (Git Bash, server `-c 4096 -np 4 --metrics`) juga dijalankan pada 26 Des 2026:
`GET /health` → `{"status":"ok"}`, stream 8 token "Hello! I'm a language model," diakhiri `finish_reason: "length"` dan
`data: [DONE]`, lalu `/metrics`: `llamacpp:prompt_tokens_total 14`, `llamacpp:tokens_predicted_total 8`.

## 3. `python code/simulasi_batching.py --semua`

```text
Rng(7).uniform() pertama = 0.011704753153
8 permintaan pertama (seed 7, λ 20): [(0, 23, 218), (37, 61, 13), (77, 98, 11), (149, 74, 17), (167, 76, 32), (181, 115, 11), (189, 48, 27), (193, 119, 23)]

seed 7, λ 20/dtk, Bmax 8, n 200
  statis     : throughput    301.87 tok/dtk | TTFT rata-rata  18192.62 ms | TTFT p95  34296.22 ms | latensi p95  34550.62 ms | selesai  48.49 dtk
  continuous : throughput    832.69 tok/dtk | TTFT rata-rata   3019.55 ms | TTFT p95   5207.63 ms | latensi p95   6376.71 ms | selesai  17.58 dtk
  rasio throughput 2.76×, TTFT rata-rata 6.0× lebih kecil

seed 7, λ 20/dtk, Bmax 32, n 200
  statis     : throughput    702.45 tok/dtk | TTFT rata-rata   4246.30 ms | TTFT p95   7484.02 ms | latensi p95   8556.85 ms | selesai  20.84 dtk
  continuous : throughput   1180.22 tok/dtk | TTFT rata-rata     16.70 ms | TTFT p95     22.89 ms | latensi p95   2358.63 ms | selesai  12.40 dtk
  rasio throughput 1.68×, TTFT rata-rata 254.3× lebih kecil

seed 7, λ 60/dtk, Bmax 32, n 200
  statis     : throughput    702.45 tok/dtk | TTFT rata-rata   7562.50 ms | TTFT p95  13150.02 ms | latensi p95  15168.42 ms | selesai  20.84 dtk
  continuous : throughput   2066.80 tok/dtk | TTFT rata-rata    548.65 ms | TTFT p95   1244.43 ms | latensi p95   3491.75 ms | selesai   7.08 dtk
  rasio throughput 2.94×, TTFT rata-rata 13.8× lebih kecil

seed 7, λ 120/dtk, Bmax 32, n 200
  statis     : throughput    702.45 tok/dtk | TTFT rata-rata   8391.54 ms | TTFT p95  14566.02 ms | latensi p95  16626.82 ms | selesai  20.84 dtk
  continuous : throughput   2136.80 tok/dtk | TTFT rata-rata   1194.52 ms | TTFT p95   2699.60 ms | latensi p95   4447.45 ms | selesai   6.85 dtk
  rasio throughput 3.04×, TTFT rata-rata 7.0× lebih kecil

seed 7, λ 120/dtk, Bmax 64, n 200
  statis     : throughput    957.41 tok/dtk | TTFT rata-rata   5124.80 ms | TTFT p95   8411.82 ms | latensi p95  11290.42 ms | selesai  15.29 dtk
  continuous : throughput   2862.17 tok/dtk | TTFT rata-rata    159.87 ms | TTFT p95    658.80 ms | latensi p95   3400.25 ms | selesai   5.11 dtk
  rasio throughput 2.99×, TTFT rata-rata 32.1× lebih kecil

seed 11, λ 5/dtk, Bmax 16, n 200
  statis     : throughput    346.71 tok/dtk | TTFT rata-rata   1131.72 ms | TTFT p95   2214.28 ms | latensi p95   3452.68 ms | selesai  35.30 dtk
  continuous : throughput    348.99 tok/dtk | TTFT rata-rata     14.40 ms | TTFT p95     19.09 ms | latensi p95   1894.26 ms | selesai  35.07 dtk
  rasio throughput 1.01×, TTFT rata-rata 78.6× lebih kecil

kasus tepi Bmax 1 (identik): 122.98 122.98 TTFT rata-rata 55265.19 ms
kasus tepi semua pendek (λ 20, Bmax 32): throughput 388.47 vs 395.69; TTFT rata-rata 148.49 vs 15.49 ms
Gambar 39.2: selesai statis 16 vs continuous 9 langkah; rata-rata selesai 7.17 vs 5.00
```

Semua baris cocok dengan tabel vektor uji R39 §7.2 sampai dua desimal.

## 4. `python code/kapasitas_biaya.py`

```text
== Batas atas decode, batch 1 (perkiraan orde besaran)
  Llama 3.1 8B bf16 @ H100 SXM 3,35 TB/s                      16.06 GB/token  → ≤  208.6 token/dtk
    sama @ H200 4,8 TB/s                                      16.06 GB/token  → ≤  298.9 token/dtk
    sama @ B200 8 TB/s                                        16.06 GB/token  → ≤  498.1 token/dtk
  Llama 3.1 8B FP8 @ H100                                      8.03 GB/token  → ≤  417.2 token/dtk
  Llama 3.1 8B ±4,5 bit @ M5 Max 614 GB/s                      4.52 GB/token  → ≤  135.9 token/dtk
  Qwen3-0.6B Q4_0 (berkas 428.970.080 B) @ laptop 76,8 GB/s    0.43 GB/token  → ≤  179.0 token/dtk
  SmolLM2-135M fp32 (538.060.032 B) @ laptop                   0.54 GB/token  → ≤  142.7 token/dtk
  ridge point H100 bf16 = 989 TFLOPS / 3,35 TB/s = 295.2 FLOP/byte

== Roofline Llama 3.1 8B bf16 @ H100, konteks 2.000 token
  B   1: KV   0.26 GB  TPOT   4.87 ms  agregat    205.2 token/dtk  intensitas  0.98
  B   8: KV   2.10 GB  TPOT   5.42 ms  agregat   1476.0 token/dtk  intensitas  7.08
  B  32: KV   8.39 GB  TPOT   7.30 ms  agregat   4384.6 token/dtk  intensitas 21.02
  B  64: KV  16.78 GB  TPOT   9.80 ms  agregat   6529.1 token/dtk  intensitas 31.30
  B 128: KV  33.55 GB  TPOT  14.81 ms  agregat   8642.6 token/dtk  intensitas 41.43
  B 256: KV  67.11 GB  TPOT  24.83 ms  agregat  10311.5 token/dtk  intensitas 49.44  (KV + bobot > 80 GB: tidak muat)

== Biaya per 1M token = H / (R · 3600 · u) · 10⁶
  H $ 4.29/jam  R  6530 token/dtk  u  60%  → $0.3042/1M   [H100 Modal, roofline B=64 (perkiraan)]
  H $ 4.29/jam  R  6530 token/dtk  u  20%  → $0.9125/1M   [sama, utilisasi 20%]
  H $ 4.29/jam  R  2785 token/dtk  u 100%  → $0.4279/1M   [H100, DeepSeek-V3 decode/GPU (LMSYS 2025-05-05)]
  H $ 2.00/jam  R  2785 token/dtk  u 100%  → $0.1995/1M   [harga asumsi $2/jam → klaim LMSYS $0,20]
  H $ 7.49/jam  R  7583 token/dtk  u 100%  → $0.2744/1M   [B200 Modal × throughput GB200 (ilustrasi, chip beda)]
  H $ 4.00/jam  R  5000 token/dtk  u  50%  → $0.4444/1M   [soal kuis 4]

== Titik impas self-host 24/7 vs API
  1 GPU × $4.29/jam = $3,131.70/bulan; API $0.5/1M → impas 6,263,400,000 token/bulan = rata-rata 2,383.3 token/dtk
  1 GPU × $4.29/jam = $3,131.70/bulan; API $0.75/1M → impas 4,175,600,000 token/bulan = rata-rata 1,588.9 token/dtk
  8 GPU × $7.49/jam = $43,741.60/bulan; API $1.2/1M → impas 36,451,333,333 token/bulan = rata-rata 13,870.4 token/dtk
  1 GPU × $4.29/jam = $3,131.70/bulan; API $0.525/1M → impas 5,965,142,857 token/bulan = rata-rata 2,269.8 token/dtk

== Replika: Little + Erlang C (M/M/c; kedatangan Poisson, layanan eksponensial, router ideal)
  S = 0,3 + 299 × 0,03 = 9.27 dtk; beban λS = 185.4 slot sibuk (λ 20/dtk)
  λ  20, S  9.27, 64 slot, target p95 tunggu 0.5: aturan 0,8 → 4, Erlang → 4 (C 5.54542e-07, p95 tunggu 0.0000 dtk, utilisasi 0.7242)
  λ   5, S  9.27, 64 slot, target p95 tunggu 0.5: aturan 0,8 → 1, Erlang → 1 (C 0.00897931, p95 tunggu 0.0000 dtk, utilisasi 0.7242)
  λ  50, S  4.00, 32 slot, target p95 tunggu 0.2: aturan 0,8 → 8, Erlang → 7 (C 0.0614803, p95 tunggu 0.0344 dtk, utilisasi 0.8929)
  λ   2, S 30.00, 16 slot, target p95 tunggu 1.0: aturan 0,8 → 5, Erlang → 5 (C 0.00873697, p95 tunggu 0.0000 dtk, utilisasi 0.7500)
  N = 3 untuk λ 20: C 0.52426, utilisasi 0.9656, p95 tunggu 3.3006 dtk  → gagal target 0,5 dtk
  cek buku teks: C(2, 1) = 0.333333; C(10, 8) = 0.40918
  replika mati (λ 20, N 4, S 9.27, deteksi 5 dtk): in-flight hilang ≈ λ/N·S = 46.35; gagal sebelum terdeteksi ≈ λ/N·T = 25

== Gambar 39.5: rantai λ 20 → 4 GPU H100 → biaya per 1M token keluaran
  4 × $4,29 = $17.16/jam; token keluaran 20 × 300 = 6.000/dtk → $0.7944/1M

== Cold start (perkiraan: ukuran bobot ÷ lebar pita sumber)
  140 GB pada NVMe (asumsi 2 GB/dtk): 70 dtk
  140 GB pada jaringan (asumsi 1 GB/dtk): 140 dtk
```

## 5. `python code/buat_aset_tabel.py`

```text
18 baris -> assets\models\tabel-mesin-inferensi.js (12,924 byte)
zona: {'pusat-data': 5, 'laptop': 5, 'tepi': 1, 'browser': 3, 'diarsipkan': 1, 'orkestrasi': 3}
windows: {'tidak': 3, 'diuji': 1, 'tersedia': 6, 'tidak dicek': 2, 'browser': 3, '—': 3}
  vLLM                               0.35.0                       zona=pusat-data  os=linux                  windows=tidak
  SGLang                             1.0.1                        zona=pusat-data  os=linux                  windows=tidak
  llama.cpp (llama-server)           build b13683 (biner); rilis  zona=laptop      os=linux,windows,macos,android windows=diuji
  Ollama                             v0.40.25 (klien Python ollam zona=laptop      os=linux,windows,macos    windows=tersedia
  TensorRT-LLM                       1.3.0                        zona=pusat-data  os=linux                  windows=tidak dicek
  LMDeploy                           0.18.0                       zona=pusat-data  os=linux,windows          windows=tersedia
  TokenSpeed                         tanpa rilis PyPI (nightly wh zona=pusat-data  os=-                      windows=tidak dicek
  MLX / mlx-lm                       mlx 0.33.0 / mlx-lm 0.32.2   zona=laptop      os=linux,windows,macos    windows=tersedia
  ONNX Runtime GenAI                 0.20.0                       zona=laptop      os=linux,windows,macos    windows=tersedia
  OpenVINO GenAI                     2026.5.1.0                   zona=laptop      os=linux,windows,macos    windows=tersedia
  ExecuTorch                         1.6.0                        zona=tepi        os=linux,windows,macos    windows=tersedia
  transformers.js (@huggingface/tran 4.3.2                        zona=browser     os=browser                windows=browser
  WebLLM (@mlc-ai/web-llm)           0.2.89                       zona=browser     os=browser                windows=browser
  wllama (@wllama/wllama)            4.1.0                        zona=browser     os=browser                windows=browser
  TGI (text-generation-inference)    v3.3.7 (terakhir)            zona=diarsipkan  os=-                      windows=—
  NVIDIA Dynamo (orkestrasi)         1.8.0                        zona=orkestrasi  os=-                      windows=—
  llm-d (orkestrasi)                 v1.1.0                       zona=orkestrasi  os=-                      windows=—
  LMCache (lapisan KV)               v0.5.9                       zona=orkestrasi  os=linux                  windows=tidak
```

## 6. Proyek: server streaming dan smoke test (dari folder `project/`)

```bash
cd project
python -m pytest -q tests/test_smoke_serve.py      # atau: python tests/test_smoke_serve.py (mencetak detail)
python -m llm_mini.serve --config mini --port 8000 # server demo; lalu: curl http://127.0.0.1:8000/health
```

```text
LOLOS test_stream_tokens_sama_dengan_generate (0.02 dtk)

status 200 text/event-stream; charset=utf-8; 14 baris data; teks: 'menggonggong menggonggong menggonggong menggonggong menggonggong menggonggong menggonggong menggonggong menggonggong melihat'; finish length; usage {'prompt_tokens': 2, 'completion_tokens': 10, 'total_tokens': 12}
TTFT klien 172.6 ms (termasuk koneksi pertama)
llm_mini_time_to_first_token_seconds{quantile="0.5"} 0.001840
llm_mini_time_to_first_token_seconds_sum 0.001840
llm_mini_time_to_first_token_seconds_count 1
llm_mini_time_per_output_token_seconds{quantile="0.5"} 0.000619
llm_mini_time_per_output_token_seconds_sum 0.000619
llm_mini_time_per_output_token_seconds_count 1
llm_mini_requests_total 1
llm_mini_requests_rejected_total 0
llm_mini_requests_cancelled_total 0
llm_mini_prompt_tokens_total 2
llm_mini_generation_tokens_total 10
llm_mini_requests_waiting 0
llm_mini_requests_running 0
LOLOS test_server_streaming_satu_permintaan (0.77 dtk)
LOLOS test_antrean_penuh_429 (0.55 dtk)
LOLOS test_klien_putus_dibatalkan (0.68 dtk)
total 2.0 dtk
```

```text
$ python -m pytest -q tests/test_smoke_serve.py
....                                                                     [100%]
4 passed in 4.24s
```

Teks berulang karena bobot model `smoke` acak; yang diuji pipa HTTP, antrean, SSE, dan pembatalan, bukan kualitas teks.

Catatan desain `serve.py`: signature stub `create_app(model, tokenizer=None, max_batch=8)` tidak diubah (dipakai M46).
Pengaturan lain (`max_queue`, `max_tokens_cap`, `delay_ms`, sampling default) ada di `app.state.engine.cfg` (ServeConfig).
FastAPI dan uvicorn diimpor di dalam `create_app()`/`main()`, jadi `import llm_mini.serve` tetap jalan tanpa keduanya.
Modul ini sengaja tanpa `from __future__ import annotations`: FastAPI membaca anotasi `Request` saat runtime, dan
anotasi berbentuk string membuat parameter `req` dianggap query (HTTP 422).
