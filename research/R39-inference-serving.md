# R39 — Inference Engine & Serving
> Riset swarm • Tanggal: 2026-12-24 • Modul: modules/m39-inference-serving/ • Status: final

## 0. Ringkasan untuk builder

1. **Satu permintaan = dua fase dengan watak berbeda.** *Prefill* memproses seluruh prompt sekaligus (paralel, dibatasi compute) dan menghasilkan token pertama. *Decode* menghasilkan token satu per satu (serial, dibatasi pembacaan bobot dan KV cache dari memori). TTFT ditentukan prefill + antrean; TPOT ditentukan decode. Arti dua fase ini dirumuskan Sarathi-Serve (arXiv 2403.02310) dan DistServe (arXiv 2401.09670), keduanya dibuka.
2. **Rumus inti halaman:** latensi total ≈ TTFT + (n_keluaran − 1) × TPOT. Tiga beban kerja dihitung di §2.1 (chat 4,13 dtk; RAG 20 ribu token 10,03 dtk, atau 6,43 dtk bila 90% prompt ter-cache; reasoning 90,43 dtk dengan jawaban pertama baru tampil di detik 80,45).
3. **"Aha" pertama: pengguna merasakan TTFT, bukan throughput.** Pengukuran nyata di laptop pembuat kursus (llama.cpp b13683, Qwen3-0.6B Q4_0, 4 thread): prompt 90 token → TTFT 0,42 dtk; 794 token → 4,09 dtk; 3.098 token → 20,9 dtk. Dengan thinking aktif, token pertama muncul 0,24 dtk tetapi jawaban pertama baru di 6,71 dtk (340 token thinking). Semua angka di §5.4, dengan kondisi.
4. **"Aha" kedua: decode dibatasi lebar pita memori.** Batas atas token/dtk satu urutan ≈ lebar pita ÷ byte bobot yang dibaca per token. Llama 3.1 8B bf16 di H100 SXM (3,35 TB/s): ±209 token/dtk. Qwen3-0.6B Q4_0 di laptop (LPDDR5-4800, 76,8 GB/s teoretis): batas ±179, terukur 61 token/dtk (34% batas). Ini argumen orde besaran, selalu diberi label "perkiraan".
5. **Akibatnya, batching hampir gratis untuk decode:** bobot dibaca sekali untuk seluruh batch. Di laptop: 1 → 4 permintaan serentak menaikkan throughput agregat 51 → 96 token/dtk, tetapi TPOT tiap pengguna naik 18 → 36–39 ms. Inilah kompromi throughput–latensi. Miskonsepsi "batch lebih besar selalu lebih baik" dibantah dengan angka ini.
6. **Continuous batching (Orca, OSDI 2022: "iteration-level scheduling" + "selective batching")** mengisi slot kosong pada setiap iterasi, bukan menunggu seluruh batch selesai. Simulator acuan (§7.2): pada λ = 20 permintaan/dtk dan batch maksimum 32, throughput 702 → 1.180 token/dtk dan TTFT rata-rata 4,2 dtk → 17 ms.
7. **PagedAttention (Kwon dkk., SOSP 2023, arXiv 2309.06180)** memecah KV cache menjadi blok berukuran tetap, seperti halaman memori virtual OS. Sistem sebelumnya hanya memakai 20,4%–38,2% memori KV untuk token sungguhan. Simulator acuan (§7.3, 512 slot): alokasi bersambung dengan pemesanan maksimum memuat paling banyak 2 permintaan sekaligus; berhalaman 5; berhalaman + berbagi awalan 9.
8. **Prefix caching = KV yang sama dipakai ulang lintas permintaan.** Ini mekanisme di balik "prompt caching" di API vendor (M27 pemilik istilahnya). Bukti lokal: prompt 3.098 token yang diulang turun dari TTFT 20,9 dtk ke 0,09 dtk; prompt berbeda yang berbagi awalan 772 token juga memakai ulang 772 token itu.
9. **Mesin inferensi tidak berjalan di semua OS.** vLLM 0.35.0 dan SGLang 1.0.1 hanya punya wheel Linux. Di Windows CPU, riset ini menjalankan llama.cpp (biner resmi). Wheel `win_amd64` juga tersedia untuk ONNX Runtime GenAI 0.20.0 dan OpenVINO GenAI 2026.5.1, tetapi belum dijalankan. TGI sudah diarsipkan. Mesin baru 2026: **TokenSpeed** (LightSeek Foundation, MIT), disebut kartu model GLM-5.4, Kimi K3, dan Qwen3.8 di samping vLLM dan SGLang. Tabel lengkap ada di sidecar `tabel_mesin_inferensi`.
10. **API streaming = Server-Sent Events.** Ada tiga dialek: Chat Completions OpenAI (`data: {...}` lalu `data: [DONE]`), Responses API OpenAI (event bertipe `response.output_text.delta` … `response.completed`), dan Messages Anthropic (`message_start` … `message_stop` + `ping`). llama-server melayani ketiganya. FastAPI sejak 0.135.0 (2026-03-01) punya `EventSourceResponse` bawaan; kartu fungsi wajib tetap `StreamingResponse`.
11. **Biaya per juta token = harga GPU per jam ÷ (token/dtk × 3.600 × utilisasi) × 10⁶.** Utilisasi adalah tuas yang paling sering dilupakan: H100 $4,29/jam pada 6.530 token/dtk memberi $0,30/1M pada utilisasi 60%, tetapi $0,91/1M pada utilisasi 20%. Harga sewa GPU **naik** sepanjang 2026 (B200 Modal $6,25/jam pada Maret → $7,49/jam pada Desember).
12. **Replika:** hukum Little (beban = λ × waktu layanan) + Erlang C untuk persentil tunggu. Contoh: λ = 20/dtk, layanan 9,27 dtk, 64 slot per replika → 4 replika (utilisasi 72%).
13. **Sebagian besar insiden produksi terjadi di sekitar model:** antrean, cold start (memuat bobot ratusan GB), batas laju, putus koneksi, cache tidak kena. Lab 3D menekankan ini.
14. **Metrik minimum:** TTFT dan TPOT (p50/p95/p99), kedalaman antrean, permintaan berjalan, pemakaian KV cache, laju cache hit, preemption, token/dtk, tingkat error/429, biaya per 1M token. Nama resmi tersedia di vLLM (`vllm:time_to_first_token_seconds` …), llama-server (`llamacpp:*`), dan konvensi OpenTelemetry GenAI (`gen_ai.server.time_to_first_token`, status Development).
15. **Lab paling bernilai:** `lab-continuous-batching` (memperlihatkan head-of-line blocking dan TTFT p95) dan `lab-waterfall-latensi` (memperlihatkan efek prompt panjang, cache, dan thinking). Keduanya kalkulator deterministik dengan vektor uji Python.
16. **Jebakan terbesar builder:** (a) menyajikan angka token/dtk tanpa TTFT, persentil, dan kondisi; (b) mencampur angka benchmark dari protokol berbeda; (c) menyebut spesifikasi Rubin per GPU sebagai fakta (sumber NVIDIA sendiri tidak konsisten, lihat §15); (d) memakai port 8080 untuk llama-server (default sekarang **9931**); (e) memakai `past_key_values` di transformers 5.27.1 (deprecated, pakai `cache`).

## 1. Urutan pengajaran yang direkomendasikan

Sesuai outline spesifikasi; semua anchor wajib ada. Tambahan diberi alasan.

0. *(pembuka, tanpa anchor baru)* Pertanyaan pemandu "satu GPU, seribu pengguna, setengah detik". Peta anatomi LLM dengan segmen `seg-sampling` disorot, ditambah "cincin" baru di luar model: gateway → antrean → mesin → GPU.
1. **`s-anatomi-latensi`**: prefill dan decode (G1), TTFT/TPOT/ITL/latensi end-to-end, rumus total, tiga beban kerja, thinking sebagai "token keluaran yang tidak terlihat". **Lab `lab-waterfall-latensi`.** Hasil ukur lokal §5.4 sebagai kotak "angka nyata".
2. **`s-batching`**: memory-bound vs compute-bound (batas bandwidth, intensitas aritmetika, ridge point), batch statis → continuous (G2), chunked prefill, kompromi throughput–latensi. **Lab `lab-continuous-batching`.** Miskonsepsi "batch lebih besar selalu lebih baik".
3. **`s-kv-berhalaman`**: ukuran KV per token (rujuk rumus M17), fragmentasi internal/eksternal/pemesanan, blok + block table, copy-on-write, preemption (swap vs recompute) (G3). **Lab `lab-kv-berhalaman`.**
4. **`s-prefix-caching`**: hash rantai blok (vLLM), radix tree (SGLang RadixAttention), hubungan dengan prompt caching API (tautan M27), keamanan multi-tenant (cache salt, side channel; sudut pertahanan).
5. **`s-percepatan-server`**: speculative decoding di server (draft model, EAGLE, MTP, n-gram, suffix; untung besar saat beban rendah, mengecil saat beban tinggi; algoritmanya milik M26), kuantisasi (tautan M38), attention efisien (tautan M17), kompilasi dan CUDA graph.
6. **`s-mesin-inferensi`**: peta mesin menurut tempat jalan (G4), tabel sidecar, cara memasang llama.cpp di Windows, contoh perintah vLLM/SGLang berlabel `[tidak dijalankan]`. Kartu fungsi `llama-server` (kind `CLI`). Miskonsepsi "mesin populer jalan di semua OS". *Tambahan:* sub-bagian "serving konteks sejuta token dan MoE raksasa" (deliverable 6) diletakkan di sini, karena isinya berupa resep mesin dan kartu model.
7. **`s-perangkat-keras`**: tabel lebar pita dan kapasitas (H100, H200, B200, MI355X, Apple M5, laptop), CPU/tepi/browser, mengapa kapasitas memori menentukan batch maksimum.
8. **`s-api-streaming`**: SSE, tiga dialek, pembatalan, batas laju (429 + `Retry-After`), keep-alive ping, obfuscation stream (pertahanan terhadap side channel). Kartu `fastapi.FastAPI` dan `fastapi.responses.StreamingResponse`. Proyek `serve.py`.
9. **`s-kapasitas-biaya`**: rantai hitung (G5), biaya per 1M token, utilisasi, titik impas self-host vs API, replika (Little + Erlang C). **Lab `lab-self-host-vs-api`.** Miskonsepsi "self-host pasti lebih murah".
10. **`s-observability-serving`**: metrik minimum dan dasbor (G6), nama metrik resmi, persentil, SLO. **Lab `lab-topologi-serving-3d`** diletakkan di sini sebagai penutup, karena lab ini menyatukan semua komponen dan mode gagalnya. Miskonsepsi "kecepatan model = token per detik".

## 2. Penjelasan konsep inti

### 2.1 Anatomi latensi: prefill, decode, TTFT, TPOT (`s-anatomi-latensi`)

**Intuisi.** Bayangkan juru masak yang harus membaca seluruh pesanan dulu (prefill), lalu menyajikan hidangan satu sendok demi satu sendok (decode). Membaca pesanan bisa dilakukan sekaligus dan cepat per kata, tetapi pesanan panjang tetap butuh waktu. Menyajikan per sendok lambat karena tiap sendok menunggu sendok sebelumnya.

**Definisi formal.**
- **Prefill**: satu forward pass atas seluruh token prompt yang belum ter-cache. Hasilnya KV cache untuk semua posisi prompt dan logit untuk token keluaran pertama. Operasi utamanya perkalian matriks besar (banyak token sekaligus), sehingga dibatasi compute. Istilah glosarium "Prefill" dimiliki M22 dengan dua arti; M39 memakai arti kedua (fase inferensi).
- **Decode**: forward pass untuk satu token baru per urutan, membaca seluruh bobot dan KV cache urutan itu. Operasi utamanya perkalian matriks–vektor, sehingga dibatasi lebar pita memori (lihat §2.2).
- **TTFT** (time to first token): selang dari permintaan dikirim sampai token pertama diterima klien. Rinciannya: jaringan + antrean + prefill token tak-ter-cache (+ tokenisasi dan template, biasanya kecil).
- **TPOT** (time per output token): rata-rata jeda antar token sesudah token pertama, \(\mathrm{TPOT} = \frac{t_{\text{terakhir}} - t_{\text{pertama}}}{n-1}\). Kerabatnya, **ITL** (inter-token latency), adalah jeda individual antar token; distribusinya penting untuk kehalusan streaming. DistServe memakai pasangan TTFT untuk prefill dan TPOT untuk decode.
- **Latensi end-to-end**: dari kirim sampai token terakhir.

**Rumus dan penurunannya.** Token pertama tiba pada TTFT. Setiap token berikutnya butuh satu langkah decode, jadi \(n-1\) langkah tersisa:
$$T_{\text{total}} \approx \mathrm{TTFT} + (n_{\text{keluaran}} - 1)\cdot \mathrm{TPOT}, \qquad \mathrm{TTFT} \approx t_0 + \frac{P\,(1-c)}{S_{\text{prefill}}}$$
dengan \(t_0\) = jaringan + antrean, \(P\) = panjang prompt, \(c\) = porsi prompt yang ter-cache, \(S_{\text{prefill}}\) = kecepatan prefill (token/dtk). Untuk model reasoning, \(n_{\text{keluaran}} = n_{\text{thinking}} + n_{\text{jawaban}}\). Bila thinking tidak ditampilkan, jawaban pertama baru terlihat pada \(\mathrm{TTFT} + n_{\text{thinking}}\cdot\mathrm{TPOT}\).

**Contoh angka: tiga beban kerja** (asumsi ilustratif yang diberi label: \(S_{\text{prefill}}\) = 5.000 token/dtk, TPOT = 20 ms, \(t_0\) = 50 ms; dihitung dengan Python, `sims.py`):

| Beban kerja | P | c | thinking | jawaban | TTFT | jawaban pertama tampil | total |
|---|---|---|---|---|---|---|---|
| Chat singkat | 500 | 0 | 0 | 200 | 0,05 + 0,10 = **0,15 dtk** | 0,15 dtk | 0,15 + 199 × 0,02 = **4,13 dtk** |
| RAG panjang | 20.000 | 0 | 0 | 300 | 0,05 + 4,00 = **4,05 dtk** | 4,05 dtk | 4,05 + 299 × 0,02 = **10,03 dtk** |
| RAG panjang, 90% ter-cache | 20.000 | 0,9 | 0 | 300 | 0,05 + 0,40 = **0,45 dtk** | 0,45 dtk | **6,43 dtk** |
| Reasoning | 2.000 | 0 | 4.000 | 500 | **0,45 dtk** | 0,45 + 4.000 × 0,02 = **80,45 dtk** | 0,45 + 4.499 × 0,02 = **90,43 dtk** |

**Cek dengan pengukuran nyata** (laptop pembuat kursus, §5.4): prompt 794 token, 68 di antaranya ter-cache dari permintaan sebelumnya, sehingga 726 token diproses pada 177,9 token/dtk = 4,081 dtk. Ditambah 58 langkah × 27,75 ms = 1,610 dtk, prediksi total 5,690 dtk. Terukur di klien: TTFT 4,095 dtk dan total 5,674 dtk. Rumusnya cocok dalam 0,3%.

**Miskonsepsi.** "Model cepat = token/dtk tinggi." Model reasoning pada 50 token/dtk bisa membuat pengguna menunggu 80 detik sebelum jawaban pertama. Laporkan TTFT, TPOT, dan persentilnya.

### 2.2 Mengapa decode dibatasi memori, dan apa artinya bagi batching (`s-batching`)

**Intuisi.** Untuk menghasilkan satu token, GPU harus membaca *seluruh* bobot model dari HBM ke inti komputasi. Untuk satu urutan, setiap bobot yang dibaca hanya dipakai untuk satu perkalian–tambah. Inti komputasi menunggu data. Itulah *memory-bound*. Konsep lebar pita memori sendiri dimiliki M17 (istilah "Bandwidth memori").

**Penurunan batas atas (perkiraan orde besaran).** Misalkan model dense dengan \(N\) parameter, \(b\) byte per parameter, dan lebar pita \(BW\). Satu langkah decode minimal membaca \(Nb\) byte bobot ditambah KV cache konteks \(L\cdot k\) byte (\(k\) = byte KV per token, rumusnya di M17):
$$t_{\text{langkah}} \ge \frac{Nb + L k}{BW} \quad\Rightarrow\quad \text{token/dtk per urutan} \le \frac{BW}{Nb + Lk} \approx \frac{BW}{Nb}\ \text{(konteks pendek)}$$
Untuk batch \(B\), bobot dibaca sekali dan dipakai bersama, tetapi KV tiap urutan dibaca sendiri:
$$\text{token/dtk agregat} \le \frac{B\cdot BW}{Nb + B L k}, \qquad t_{\text{langkah}} \ge \max\!\Big(\frac{Nb + BLk}{BW},\ \frac{2NB}{F}\Big)$$
dengan \(F\) = FLOP/dtk puncak (satu token butuh ±2N FLOP). **Intensitas aritmetika** = FLOP ÷ byte = \(2NB/(Nb + BLk)\). Tanpa KV dan dengan bf16 (\(b = 2\)) nilainya ≈ \(B\) FLOP/byte. H100 SXM: 989 TFLOPS bf16 dense (angka FACTS-RISET) ÷ 3,35 TB/s = **295 FLOP/byte** (*ridge point*). Decode baru dibatasi compute bila \(B \gtrsim 295\).

**Contoh angka** (dihitung `sims.py`; semuanya batas atas, bukan janji):

| Kasus (batch 1) | byte dibaca/token | batas token/dtk |
|---|---|---|
| Llama 3.1 8B bf16 (8.030.261.248 parameter) @ H100 SXM 3,35 TB/s | 16,06 GB | **208,6** |
| sama, @ H200 4,8 TB/s | 16,06 GB | 298,9 |
| sama, @ B200 8 TB/s | 16,06 GB | 498,1 |
| Llama 3.1 8B FP8 @ H100 SXM | 8,03 GB | 417,2 |
| Llama 3.1 8B ±4,5 bit @ Apple M5 Max 614 GB/s | 4,52 GB | 135,9 |
| Qwen3-0.6B Q4_0 (berkas 428.970.080 B) @ laptop 76,8 GB/s | 0,43 GB | 179,0 (terukur **61**) |
| SmolLM2-135M fp32 (538.060.032 B) @ laptop 76,8 GB/s | 0,54 GB | 142,7 (terukur 21–33 dengan transformers) |

Roofline Llama 3.1 8B bf16 di H100 pada konteks 2.000 token (\(k\) = 131.072 byte):

| B | KV dibaca | langkah | TPOT | token/dtk agregat | intensitas |
|---|---|---|---|---|---|
| 1 | 0,26 GB | 4,87 ms | 4,87 ms | 205 | 0,98 |
| 8 | 2,10 GB | 5,42 ms | 5,42 ms | 1.476 | 7,1 |
| 32 | 8,39 GB | 7,30 ms | 7,30 ms | 4.385 | 21,0 |
| 64 | 16,78 GB | 9,80 ms | 9,80 ms | 6.529 | 31,3 |
| 128 | 33,55 GB | 14,81 ms | 14,81 ms | 8.643 | 41,4 |
| 256 | 67,11 GB | 24,83 ms | 24,83 ms | 10.311 | 49,4 (KV + bobot 83 GB > 80 GB HBM: **tidak muat**) |

Tiga pelajaran: (1) batching menaikkan throughput agregat 50× dari B = 1 ke B = 256, sementara TPOT hanya naik 5×; (2) pada konteks panjang, pembacaan KV ikut membesar sehingga decode tetap memory-bound bahkan di B = 256 (intensitas 49 ≪ 295); (3) kapasitas HBM, bukan compute, yang menghentikan batch lebih besar. Untuk MoE pada batch 1, ganti \(N\) dengan parameter aktif; pada batch besar hampir semua expert tersentuh sehingga byte dibaca mendekati parameter total (aturan praktis, bukan rumus eksak).

**Kejujuran terhadap batas.** Di laptop, TPOT Qwen3-0.6B naik dari 16,4 ms (konteks 90) ke 67,2 ms (konteks 3.098). KV Qwen3-0.6B adalah 2 × 28 × 8 × 128 × 2 B = 114.688 B per token, jadi pada 3.098 token terbaca ±355 MB KV per langkah di samping 429 MB bobot. Argumen bandwidth meramalkan kenaikan ±1,8×, padahal terukur ±4,1×. Sisanya berasal dari komputasi attention di CPU dan implementasi. Rumus bandwidth adalah batas bawah waktu, bukan model lengkap.

**Batch statis vs continuous.**
- *Batch statis (request-level)*: ambil hingga \(B_{\max}\) permintaan, jalankan sampai **semua** selesai, baru ambil batch berikutnya. Urutan yang sudah selesai tetap memakan slot (padding). Permintaan pendek menunggu yang panjang (*head-of-line blocking*).
- *Continuous batching (iteration-level scheduling)*: penjadwal mengambil keputusan setiap iterasi. Urutan yang selesai langsung keluar dan slotnya diisi permintaan antre. Orca (Yu dkk., OSDI 2022) memperkenalkan "iteration-level scheduling" dan "selective batching" (hanya sebagian operasi yang di-batch, karena attention tiap urutan punya panjang berbeda), dengan klaim 36,9× throughput dibanding NVIDIA FasterTransformer pada latensi yang sama (GPT-3 175B).
- *Chunked prefill*: prefill panjang dipotong menjadi potongan berukuran hampir sama dan dicampur dengan decode yang berjalan ("stall-free scheduling"), sehingga decode pengguna lain tidak tersendat. Sarathi-Serve (Agrawal dkk., OSDI 2024) melaporkan kapasitas layanan 2,6× lebih tinggi untuk Mistral-7B di satu A100 dan hingga 3,7× untuk Yi-34B di dua A100, dibanding vLLM pada masanya.
- *Prefill–decode terpisah (disaggregated serving)*: prefill dan decode dijalankan di GPU berbeda agar tidak saling ganggu. DistServe (OSDI 2024) melaporkan 7,4× lebih banyak permintaan atau SLO 12,6× lebih ketat. Splitwise (arXiv 2311.18677) melaporkan 1,4× throughput dengan biaya 20% lebih rendah. Mooncake (platform serving Kimi) melaporkan 75% lebih banyak permintaan pada beban nyata.
- **Goodput** (istilah DistServe): laju permintaan yang *memenuhi* SLO TTFT dan TPOT. Inilah ukuran yang benar, bukan throughput mentah.

**Kompromi throughput–latensi, terukur di laptop** (llama-server, `-np 4`, Qwen3-0.6B Q4_0, 96 token per permintaan, `ignore_eos`):

| permintaan serentak | throughput agregat | TPOT per pengguna | TTFT |
|---|---|---|---|
| 1 | 51,1 token/dtk | 18,0 ms | 0,17 dtk |
| 2 | 63,0 token/dtk | 28,8 ms | 0,31 dtk |
| 4 | 95,9 token/dtk | 36,0–38,9 ms | 0,28–0,58 dtk |

Pola yang sama muncul di transformers (SmolLM2-135M fp32, prompt 64): B = 1 → 32,6 token/dtk (TPOT 30,6 ms); B = 16 → 269,9 token/dtk (TPOT 59,3 ms), dengan TTFT naik dari 0,13 ke 1,65 dtk karena 16 prefill dijalankan bersamaan. Mesin ini dipakai beberapa agent sekaligus, jadi angka berderau ±20%.

**Miskonsepsi "batch lebih besar selalu lebih baik".** Batch lebih besar menaikkan throughput sampai memori KV habis, tetapi setiap pengguna merasakan TPOT lebih lambat, dan pada batch statis TTFT memburuk drastis. Batas yang benar ditentukan SLO (mis. TPOT p95 ≤ 50 ms), bukan "sebesar mungkin".

### 2.3 KV cache berhalaman (`s-kv-berhalaman`)

**Intuisi.** KV cache tumbuh satu entri per token, dan panjang akhirnya tidak diketahui di awal. Sistem lama memesan ruang bersambung sepanjang panjang maksimum. Itu seperti memesan 20 kursi restoran untuk setiap tamu karena siapa tahu rombongannya datang.

**Ukuran.** Rumus KV per token \(=2\cdot n_{\text{layer}}\cdot n_{\text{kv}}\cdot d_{\text{head}}\cdot \text{byte}\) diturunkan di M17. Contoh paper PagedAttention: OPT-13B, 2 × 5.120 × 40 × 2 byte = **800 KB per token**, jadi satu permintaan 2.048 token butuh ±1,6 GB. Pengukuran paper: sistem sebelumnya hanya memakai **20,4%–38,2%** memori KV untuk menyimpan token sungguhan.

**Tiga jenis pemborosan** (istilah paper): (1) slot yang *dipesan* untuk token masa depan, (2) *fragmentasi internal* karena memesan panjang maksimum padahal keluaran lebih pendek, (3) *fragmentasi eksternal* dari alokator, berupa celah bebas yang terlalu kecil untuk permintaan berikutnya.

**PagedAttention.** KV dipecah menjadi *blok* berisi \(B\) token (vLLM: default 16, "large enough to efficiently utilize the GPU and small enough to avoid significant internal fragmentation"). Setiap urutan punya *block table* yang memetakan blok logis ke blok fisik mana pun yang bebas. Akibatnya:
- fragmentasi eksternal hilang, karena semua blok berukuran sama;
- fragmentasi internal < 1 blok per urutan, rata-rata \(B/2\) = 8 token;
- blok bisa dibagi antar urutan (sampling paralel, beam search, awalan bersama) dengan *reference count*. Blok bersama yang perlu diubah disalin dulu (*copy-on-write*), seperti `fork()` di OS. Beam search menghemat memori hingga 55% (paper §6).

**Bila memori habis (preemption).** vLLM memakai kebijakan *all-or-nothing* (semua blok satu urutan diusir bersama) dan mengusir permintaan **termuda** dulu ("latest requests are preempted first"). Ada dua cara memulihkan: *swap* (salin blok ke RAM CPU) atau *recompute* (hitung ulang KV dalam satu prefill, karena token yang sudah dibuat bisa digabung dengan prompt). llama-server b13683 punya opsi serupa: `--kv-unified-preempt` ("pause the newest request and recompute it later instead of failing", aktif secara default) dan metrik `llamacpp:kv_preemptions_total`.

**Contoh angka** (simulator §7.3: 512 slot token = 32 blok × 16, 12 permintaan, 7 di antaranya berbagi awalan sistem 64 token):

| Kebijakan | selesai semua (langkah) | tunggu rata-rata | konkurensi puncak | token logis per slot fisik | preemption |
|---|---|---|---|---|---|
| Bersambung, pesan p + 128 | 217 | 72,1 | 2 | 0,338 | 0 |
| Bersambung, pesan p + o (oracle) | 152 | 27,3 | 4 | 0,483 | 0 |
| Berhalaman | 130 | 15,0 | 5 | 0,565 | 5 |
| Berhalaman + berbagi awalan | 114 | 2,2 | 9 | 0,644 | 6 |

Pada langkah 20, mode oracle punya celah bebas [174, +34] dan [492, +20], total 54 slot, tetapi permintaan berikutnya butuh 101 slot bersambung. Itulah fragmentasi eksternal yang terlihat. Mode berbagi awalan melayani 637 token logis dengan 445 slot fisik (4 blok awalan dipakai 4 permintaan sekaligus).

**Miskonsepsi.** "PagedAttention adalah jenis attention baru yang mengubah hasil model." Hasil matematisnya sama; yang berubah adalah tata letak memori dan kernel yang membaca KV dari blok yang tidak bersambung.

### 2.4 Prefix caching dan prompt caching (`s-prefix-caching`)

**Intuisi.** Banyak permintaan dimulai dengan teks yang sama: system prompt, definisi tool, dokumen RAG yang sama, riwayat percakapan. KV untuk awalan itu identik, jadi hitung sekali dan pakai ulang.

**Mekanisme vLLM (hash rantai blok).** Setiap blok KV penuh diberi hash dari tiga komponen: hash blok induk, token di blok itu, dan "extra hashes" (ID LoRA, hash input multimodal, dan *cache salt* untuk mengisolasi tenant). Karena hash induk ikut, blok ke-\(i\) hanya cocok bila *seluruh* awalan sebelumnya identik. Hanya blok penuh yang di-cache, dengan eviksi LRU. Sejak v0.11 hash default adalah `sha256` untuk menghindari tabrakan (dokumen desain vLLM, dibuka 24 Des 2026).

**Mekanisme SGLang (RadixAttention).** Awalan disimpan dalam *radix tree* token. Permintaan baru berjalan menyusuri pohon untuk menemukan awalan terpanjang yang sudah ada (Zheng dkk., arXiv 2312.07104; klaim hingga 6,4× throughput pada beban multi-panggilan).

**Contoh angka nyata** (laptop, §5.4): prompt 3.098 token yang dikirim ulang punya `cached_tokens` 3.097, sehingga TTFT turun dari 20,92 ke 0,09 dtk (−99,6%). Prompt 3.098 token yang *berbeda* tetapi berbagi 772 token awal dengan prompt sebelumnya memakai ulang 772 token itu. Satu token terakhir selalu dihitung ulang untuk menghasilkan logit.

**Hubungan dengan prompt caching API.** Prompt caching yang dijual vendor (OpenAI otomatis, Anthropic eksplisit dengan tarif tulis dan baca) adalah prefix caching di sisi server vendor yang dijadikan produk: diskon baca cache, minimum panjang awalan, dan masa simpan. Rinciannya milik M27 (`s-prompt-caching` di M27). Angka acuan FACTS: pengumuman Anthropic 2024-08-14 menyebut TTFT 100 ribu token 11,5 → 2,4 dtk. Konsekuensi desain prompt: bagian statis di depan, bagian dinamis di belakang.

**Keamanan (sudut pertahanan).** Pada server multi-tenant, perbedaan TTFT antara cache hit dan miss bisa membocorkan apakah tenant lain pernah mengirim awalan tertentu (side channel waktu). Pertahanannya: isolasi cache per tenant (cache salt di vLLM), jangan berbagi cache lintas pelanggan yang tidak saling percaya, dan pertimbangkan hash kriptografis (vLLM memperingatkan bahwa `xxhash` "theoretically increases the risk of hash collisions, which can cause undefined behavior or even leak private information in multi-tenant environments").

### 2.5 Percepatan di sisi server (`s-percepatan-server`)

1. **Speculative decoding.** Algoritma dan kesetaraan distribusinya milik M26 (Leviathan dkk., arXiv 2211.17192: 2–3× pada T5-XXL; Chen dkk., arXiv 2302.01318: 2–2,5× pada Chinchilla 70B). Rumus M26 untuk token per verifikasi: \(\frac{1-\alpha^{k+1}}{1-\alpha}\). Di sisi server ada tiga hal baru:
   - *Sumber draft*: model draft terpisah, *draft head* (EAGLE; EAGLE-3 arXiv 2503.01840 mengklaim speedup hingga 6,5× dan 1,38× throughput pada batch 64 di SGLang), modul MTP bawaan model (DeepSeek-V3/V4, GLM, Qwen; istilah "Multi-token prediction" milik M20), atau tanpa model sama sekali (n-gram dari prompt, *suffix decoding* yang mencocokkan dengan jawaban sebelumnya).
   - *Beban menentukan untung*: tabel resmi vLLM menilai EAGLE, MTP, dan draft model "High gain" pada QPS rendah tetapi hanya "Medium (to high) gain" pada QPS tinggi. Saat GPU sudah sibuk melayani batch besar, verifikasi token draft yang ditolak memakan compute yang sebenarnya bisa dipakai pengguna lain.
   - *Losslessness*: vLLM menyatakan sampling spekulatifnya "theoretically lossless up to the precision limits of hardware numerics", kecuali metode yang sengaja melonggarkan verifikasi.
   - llama-server b13683: `--spec-type none,draft-simple,draft-eagle3,draft-mtp,draft-dflash,draft-dspark,draft-dflash2,draft-lilicorr,ngram-simple,ngram-map-k,ngram-map-k4v,ngram-mod,ngram-cache`, `--spec-draft-n-max` (default 3), dan `-md/--spec-draft-model`. Opsi lama `--draft-max` sudah dihapus.
2. **Kuantisasi** (milik M38): memperkecil \(b\) di rumus §2.2, sehingga batas token/dtk naik hampir sebanding (bf16 → FP8: 208,6 → 417,2 token/dtk untuk Llama 8B di H100) dan ruang untuk KV bertambah. KV cache sendiri juga bisa dikuantisasi: vLLM `--kv-cache-dtype` (pilihan `fp8`, `nvfp4`, dan lainnya), llama.cpp `-ctk/--cache-type-k`.
3. **Attention efisien** (milik M17–M18): FlashAttention mengurangi pembacaan HBM; GQA/MLA memperkecil \(k\). Kartu DeepSeek-V4 menyatakan bahwa pada konteks 1 juta token, V4-Pro hanya butuh 27% FLOP inferensi per token dan 10% KV cache dibanding V3.2.
4. **Kompilasi dan graf**: CUDA graph (merekam urutan kernel decode agar overhead peluncuran hilang), `torch.compile`, kernel fusi. Perbedaan engine bisa lebih besar daripada perbedaan model. Di laptop yang sama, llama.cpp menjalankan Qwen3-0.6B Q4_0 (4,4× lebih besar) dengan TPOT 16 ms, sedangkan transformers eager fp32 menjalankan SmolLM2-135M dengan TPOT 31–48 ms. Catatan S3 §8.2 (belum dibuka ulang): `torch.compile` di Windows CPU masih "unstable", jadi jangan dijadikan prasyarat lab.

### 2.6 Mesin inferensi (`s-mesin-inferensi`)

Mesin inferensi = perangkat lunak yang memuat bobot, menjadwalkan permintaan (batching, KV, cache), menjalankan kernel, dan membuka API. Kategori menurut tempat jalan (dasar G4; versi dan sumber di sidecar):
- **Server GPU pusat data**: vLLM 0.35.0, SGLang 1.0.1, TensorRT-LLM 1.3.0, LMDeploy 0.18.0, TokenSpeed (tanpa rilis PyPI; nightly). Orkestrasi di atasnya: NVIDIA Dynamo 1.8.0, llm-d v1.1.0, LMCache v0.5.9 (offload/berbagi KV).
- **Laptop/desktop dan server kecil**: llama.cpp (build b13683 dan rilis versi v1.2.0), Ollama v0.40.25 (default `127.0.0.1:11434`, konteks default 4.096 token, model tetap dimuat 5 menit), LM Studio (aplikasi tertutup), MLX/mlx-lm untuk Apple Silicon, ONNX Runtime GenAI 0.20.0, OpenVINO GenAI 2026.5.1.
- **Perangkat tepi/mobile**: ExecuTorch 1.6.0, llama.cpp (Android/Snapdragon), LiteRT (versi dari S3, belum dibuka ulang).
- **Browser**: WebLLM (`@mlc-ai/web-llm` 0.2.89), transformers.js (`@huggingface/transformers` 4.3.2), wllama 4.1.0 (llama.cpp ke WASM), onnxruntime-web 1.31.1.
- **Sudah berhenti**: TGI diarsipkan (rilis terakhir v3.3.7, 2025-12-19). README-nya menyatakan "now in maintenance mode" dan merekomendasikan vLLM, SGLang, llama.cpp, atau MLX.

**Miskonsepsi "mesin populer berjalan di semua OS".** Wheel vLLM 0.35.0 dan SGLang 1.0.1 di PyPI hanya `manylinux` (x86_64 dan aarch64); di Windows jalurnya WSL2 atau Docker Linux. Sebaliknya, wheel `win_amd64` tersedia untuk onnxruntime-genai, openvino-genai, executorch, lmdeploy, dan mlx (fungsi mlx di Windows belum diuji). llama.cpp dirilis sebagai biner Windows siap pakai (`llama-b13683-bin-win-cpu-x64.zip`, 27.768.909 byte).

### 2.7 Perangkat keras (`s-perangkat-keras`)

Lebar pita memori dan kapasitas memori adalah dua angka terpenting untuk decode. Tabel di §5.2 (H100 SXM 3,35 TB/s/80 GB; H200 4,8 TB/s/141 GB; B200 8 TB/s/180 GB per GPU di DGX B200; MI355X 8 TB/s/288 GB; Apple M5 Max 614 GB/s; laptop LPDDR5-4800 76,8 GB/s). Kapasitas menentukan berapa urutan muat dalam batch (§2.2: KV Llama 8B pada 2.000 token = 262 MB per urutan). Lebar pita menentukan TPOT. Akselerator khusus (TPU, LPU, wafer-scale) disebut di halaman dengan label "klaim vendor"; angkanya tidak diverifikasi di riset ini. CPU dan perangkat tepi memakai kuantisasi 4–8 bit agar bobot muat dan dibaca lebih cepat. Browser memakai WebGPU (WebLLM, transformers.js) atau WASM (wllama). Lab kursus ini sendiri tidak memakai runtime model besar di browser (FOUNDATION-SPEC §6).

### 2.8 API streaming (`s-api-streaming`)

**Intuisi.** Karena TTFT ≪ latensi total, server mengirim token segera setelah dibuat, dan pengguna mulai membaca sementara model masih menulis.

**Server-Sent Events (SSE).** Respons HTTP `Content-Type: text/event-stream` berisi blok teks `data: …` (opsional `event:`, `id:`, `retry:`) yang dipisah baris kosong. Tiga dialek, dari dokumentasi resmi (24 Des 2026):
- **OpenAI Chat Completions**: "data-only server-sent events". Tiap chunk adalah `chat.completion.chunk` dengan `choices[].delta`, dan stream diakhiri `data: [DONE]`. `stream_options.include_usage` menambah satu chunk sebelum `[DONE]` berisi `usage` dengan `choices` kosong ("An interrupted stream may omit the usage chunk"). `stream_options.include_obfuscation` (aktif secara default) menambah karakter acak "to normalize payload sizes as a mitigation to certain side-channel attacks".
- **OpenAI Responses API**: event semantik bertipe, antara lain `response.created`, `response.output_text.delta`, `response.output_text.done`, dan `response.completed`. Dokumentasi: "Keep streamed text provisional until you receive response.completed", serta tangani `response.incomplete`, `response.failed`, dan `error` secara terpisah.
- **Anthropic Messages**: setiap event punya nama SSE (`event: message_stop`) dan tipe yang sama di datanya. Urutannya `message_start` → per blok konten (`content_block_start`, sejumlah `content_block_delta` dengan delta `text_delta`/`input_json_delta`/`thinking_delta`/`signature_delta`, lalu `content_block_stop`) → satu atau lebih `message_delta` → `message_stop`, ditambah `ping` di mana saja dan event `error`.
- **llama-server** melayani `/v1/chat/completions`, `/v1/completions`, `/v1/responses`, dan `/v1/messages` (gaya Anthropic, "no strong claims of compatibility"). Setiap chunk akhir membawa objek `timings` (`prompt_n`, `cache_n`, `prompt_ms`, `predicted_per_token_ms`, …).

**Pembatalan.** Bila pengguna menutup tab, server harus berhenti menghasilkan token, karena token yang tak dibaca tetap memakan slot batch dan KV. Di Starlette 1.11.2, `StreamingResponse` mendengarkan `http.disconnect` dan membatalkan iterasi. Generator `async` menerima pembatalan, dan blok `finally` adalah tempat memberi sinyal stop ke worker model (terbukti di prototipe §4.3: `llm_mini_requests_cancelled_total 1`). Iterator sinkron dijalankan di threadpool dan hanya berhenti di antara item.

**Batas laju dan backpressure.** Antrean berbatas. Bila penuh, kembalikan HTTP 429 dengan header `Retry-After`, bukan menerima semua permintaan lalu membuat semuanya lambat. Klien memakai exponential backoff. Keep-alive: FastAPI `EventSourceResponse` mengirim komentar `: ping` setiap 15 detik saat idle, llama-server `--sse-ping-interval` default 30 detik, dan Anthropic mengirim event `ping`. Tujuannya agar proxy tidak memutus koneksi saat model "berpikir" lama.

### 2.9 Kapasitas, biaya, dan replika (`s-kapasitas-biaya`)

**Rantai hitung (G5).** Beban (λ permintaan/dtk, P, n) → token/dtk yang dibutuhkan → kapasitas satu replika pada SLO (batch maksimum yang masih memenuhi TPOT, dari roofline atau pengukuran) → jumlah replika → jumlah GPU → biaya.

**Biaya per juta token (penurunan).** Satu GPU menghasilkan \(R\) token/dtk saat sibuk, tetapi hanya sibuk sebagian waktu (\(u\) = utilisasi). Dalam satu jam token yang benar-benar terjual \(= R\cdot 3.600\cdot u\). Biaya per token = harga per jam ÷ token per jam, jadi
$$\text{USD per 1M token} = \frac{H}{R\cdot 3.600\cdot u}\times 10^6 .$$
Contoh (`sims.py`): \(H\) = $4,29/jam (H100 SXM di Modal, $0,001192/dtk), \(R\) = 6.530 token/dtk (roofline Llama 8B, B = 64; perkiraan), \(u\) = 0,6 → **$0,304/1M**; \(u\) = 0,2 → **$0,913/1M**. Cek klaim LMSYS (2025-05-05): DeepSeek-V3 di 96 H100 mencapai 22.282 token keluaran/dtk per node (8 GPU), atau 2.785 per GPU, dengan biaya "$0.20/1M output tokens". Rumus memberi $0,1995 bila harga GPU ±$2/jam (blog tidak menyebut harga yang dipakai; kesimpulan "±$2/jam" adalah hitungan balik riset ini).

**Titik impas self-host vs API.** Self-host 24/7 adalah biaya tetap \(H\cdot n_{\text{GPU}}\cdot 730\) jam per bulan. API berbiaya \(V\cdot p\) untuk volume \(V\). Titik impas \(V^* = \frac{H\, n_{\text{GPU}}\cdot 730}{p}\cdot 10^6\) token per bulan. Contoh: 1 H100 $4,29/jam = $3.131,70/bulan. Terhadap harga API campuran $0,50/1M, impas di 6,26 miliar token/bulan, yaitu rata-rata 2.383 token/dtk *sepanjang waktu*. Di bawah itu API lebih murah, belum termasuk biaya insinyur, observability, dan cadangan kapasitas untuk lonjakan. Inilah bantahan "self-host pasti lebih murah". Self-host unggul pada volume tinggi yang stabil, kebutuhan data tidak keluar jaringan, atau model khusus.

**Replika: hukum Little + Erlang C (perkiraan antrean sederhana).**
1. *Little*: rata-rata permintaan yang sedang dilayani \(= \lambda \cdot S\) (\(S\) = lama satu permintaan menempati slot ≈ latensi total). Contoh: λ = 20/dtk, \(S\) = 0,3 + 299 × 0,03 = 9,27 dtk → beban 185,4 "Erlang" (slot sibuk rata-rata).
2. *Aturan utilisasi*: \(N = \lceil \lambda S / (B_{\text{slot}}\,\rho_{\max}) \rceil\). Dengan 64 slot per replika dan \(\rho_{\max}\) = 0,8: \(\lceil 185{,}4 / 51{,}2\rceil\) = **4**.
3. *Erlang C* (model M/M/c, \(c = N B_{\text{slot}}\) server, \(a = \lambda S\)): rumus rekursif Erlang B \(B_0 = 1\), \(B_k = \frac{aB_{k-1}}{k + aB_{k-1}}\), lalu \(C = \frac{cB_c}{c - a(1-B_c)}\) = peluang harus menunggu. Untuk waktu tunggu eksponensial: \(P(W > t) = C\,e^{-(c\mu - \lambda)t}\), \(\mu = 1/S\). Persentil 95 tunggu \(= 0\) bila \(C \le 0{,}05\), selain itu \(\ln(C/0{,}05)/(c\mu - \lambda)\). Contoh di atas: N = 4 → c = 256, utilisasi 72,4%, C ≈ 5,5·10⁻⁷ → p95 tunggu 0. N = 3 (c = 192, utilisasi 96,6%) gagal target 0,5 dtk. Cek rumus: C(2, 1) = 1/3 dan C(10, 8) = 0,40918 (nilai buku teks).

Asumsi yang harus diberi label di halaman: kedatangan Poisson, waktu layanan eksponensial, router ideal yang mengumpulkan semua slot (M/M/c). Router acak antar replika lebih buruk daripada ini.

### 2.10 Observability (`s-observability-serving`)

**Metrik wajib** (G6) beserta nama resminya:
- TTFT dan TPOT/ITL sebagai histogram (p50/p95/p99). vLLM: `vllm:time_to_first_token_seconds`, `vllm:inter_token_latency_seconds`, `vllm:request_time_per_output_token_seconds`, `vllm:e2e_request_latency_seconds`. OpenTelemetry GenAI (repo `semantic-conventions-genai`, status *Development*): `gen_ai.server.time_to_first_token`, `gen_ai.server.time_per_output_token`, `gen_ai.server.request.duration`. Sisi klien: `gen_ai.client.inference.time_to_first_chunk` dan `gen_ai.client.inference.time_per_output_chunk`.
- Antrean dan beban: `vllm:num_requests_waiting`, `vllm:num_requests_running`, `vllm:request_queue_time_seconds`; llama-server `llamacpp:requests_processing` dan `llamacpp:requests_deferred`.
- Memori dan cache: `vllm:kv_cache_usage_perc`, `vllm:prefix_cache_hits`/`vllm:prefix_cache_queries` (laju hit = hits ÷ queries), `vllm:num_preemptions`; llama-server `llamacpp:prompt_tokens_cached_total` dan `llamacpp:kv_preemptions_total` (keduanya muncul di `/metrics` b13683 walau belum ada di tabel README).
- Throughput dan token: `vllm:prompt_tokens`, `vllm:generation_tokens`; OTel klien `gen_ai.client.inference.usage.input_tokens`/`output_tokens`/`reasoning.output_tokens`/`cache_read.input_tokens`.
- Error: laju HTTP 5xx, 429, timeout, pembatalan. Biaya: token × harga, dan GPU-jam ÷ token.

**SLO dan persentil.** SLO dirumuskan sebagai persentil, misalnya "TTFT p95 ≤ 1 dtk dan TPOT p95 ≤ 50 ms untuk 99,5% menit dalam sebulan". Rata-rata menyembunyikan ekor. Di simulator §7.2 (λ = 120, B_max = 32, continuous), TTFT rata-rata 1,19 dtk tetapi p95 2,70 dtk.

**Integrasi baru 2026.** FastAPI 0.142.0 (2026-09-29) menambahkan "native OpenTelemetry support". Sejak 0.143.0 (2026-10-08), penyiapan exporter otomatis bersifat opt-in (`FASTAPI_OTEL_AUTO_CONFIGURE=true` atau `FastAPI(telemetry={"auto_configure": True})`).

### 2.11a Autoscaling dan cold start (bagian dari `s-kapasitas-biaya` dan lab 3D)

**Autoscaling** menambah atau mengurangi replika mengikuti beban. Untuk LLM, sinyal yang tepat adalah kedalaman antrean, `num_requests_waiting`, pemakaian KV, dan TTFT p95, bukan pemakaian CPU. GPU bisa "100% sibuk" tanpa memberi tahu apakah SLO masih terpenuhi (aturan praktis). **Cold start** adalah waktu sejak replika baru diminta sampai siap melayani: alokasi mesin, unduh/muat bobot, inisialisasi kernel dan graf, warm-up. Perkiraan orde besaran untuk tahap muat: waktu ≈ ukuran bobot ÷ lebar pita sumber. Contoh hitungan: bobot 140 GB pada 2 GB/dtk (asumsi NVMe) → 70 dtk; pada 1 GB/dtk (asumsi jaringan) → 140 dtk. Terukur di laptop: llama-server dengan Qwen3-0.6B (429 MB, sudah di cache OS) siap dalam 2,21 dtk. Mitigasi: kolam replika hangat, `keep_alive` (Ollama default 5 menit), mode tidur alih-alih mati (llama-server `--sleep-idle-seconds`, metrik vLLM `vllm:engine_sleep_state`), dan skala berdasarkan prediksi beban. *Scale-to-zero* menghemat biaya GPU idle, dibayar dengan cold start bagi pengguna pertama.

### 2.11 Serving konteks sejuta token dan MoE raksasa (deliverable 6)

Yang tertulis di kartu model dan dokumen mesin (dibuka 24 Des 2026):
- **DeepSeek-V4** (kartu V4-Flash): Flash 284B total/13B aktif, Pro 1,6T/49B, konteks 1M. Presisi "FP4 + FP8 Mixed": parameter expert MoE memakai FP4, sebagian besar parameter lain FP8. Pada 1M token, V4-Pro butuh 27% FLOP per token dan 10% KV cache dibanding V3.2. Untuk mode Think Max, kartu menyarankan jendela konteks minimal 384K token. API resmi `deepseek-flash` kini dilayani DeepSeek-V4.1-Flash-1214, dengan konteks 1M dan keluaran maksimum 384K.
- **MiniMax-M3**: ±428B/±23B aktif, konteks 1M. MiniMax Sparse Attention diklaim memberi "9× prefill and 15× decode speedups compared to M2 at 1M context". Deployment lokal: SGLang (cookbook) dan ATOM (ROCm, panduan MXFP4/MXFP8).
- **GLM-5.4**: SGLang, vLLM (recipes.vllm.ai), TokenSpeed, dan Transformers. **Kimi K3**: vLLM, SGLang, TokenSpeed; API resmi kompatibel OpenAI/Anthropic. **Qwen3.8-2.4T-A95B**: "compatible with vLLM, SGLang, TokenSpeed"; untuk produksi disarankan "dedicated serving engines".
- **Pola teknik** (dokumen vLLM/SGLang dan blog LMSYS): expert parallelism lintas banyak GPU (istilah milik M16), prefill–decode terpisah, transfer KV antar node (metrik `vllm:nixl_*`), offload KV ke CPU/SSD (LMCache, `vllm:kv_offload_*`, llama-server `--cache-ram`/`--cache-disk`), dan KV/attention jarang (M18). Contoh skala: SGLang mereplikasi sistem inferensi DeepSeek di 12 node × 8 H100 dengan PD + EP. GB200 NVL72 mencapai 7.583 token/dtk per GPU untuk decode (2,7× H100 per GPU, input 2.000 token; LMSYS 2025-06-16).
- **Pelajaran untuk pembaca**: bobot triliunan parameter tidak muat di satu GPU, bahkan dalam FP4. Serving model kelas ini adalah masalah sistem terdistribusi (jaringan NVLink/InfiniBand, penempatan expert, transfer KV), bukan sekadar "jalankan vLLM".

## 3. Detail arsitektur & layer

Modul ini tidak membedah arsitektur jaringan saraf. Yang setara adalah **lapisan sistem serving** dan **siklus hidup permintaan**. Tabel ini menjadi bahan G4/G5 dan lab 3D.

### 3.1 Lapisan sistem serving (dari klien ke GPU)

| Lapisan | Operasi | Parameter kunci (contoh nyata) | Keluaran | Mode gagal khas |
|---|---|---|---|---|
| Klien / SDK | kirim permintaan, baca SSE, retry dengan backoff | timeout, `stream=True`, `stream_options.include_usage` | teks bertahap | koneksi putus, parser SSE salah (`choices[0]` pada chunk usage yang `choices`-nya kosong) |
| Gateway LLM (milik M46) | autentikasi, kuota, batas laju, logging biaya | kunci API, kuota per pengguna; `--api-key` di llama-server | 401/429 atau teruskan | kuota salah hitung, 429 berantai |
| Load balancer / router permintaan | pilih replika; bisa "prefix-aware" (kirim ke replika yang punya cache awalan) | strategi round-robin, least-load, hash awalan | permintaan ke satu replika | replika mati masih diberi beban, cache tidak kena |
| Server API mesin | template chat, tokenisasi, validasi, detokenisasi, SSE | `/v1/chat/completions`, `/v1/messages`; port default vLLM 8000, SGLang 30000, llama-server 9931, Ollama 11434 | token ID ke penjadwal | template salah, tokenizer beda versi |
| Penjadwal (scheduler) | continuous batching, admisi, chunked prefill, preemption, prioritas | vLLM `--max-num-seqs`, `--max-num-batched-tokens`, `--enable-chunked-prefill`; llama-server `-np/--parallel` (default −1 = auto), `-cb` (default aktif), `-b` 2048, `-ub` 512 | batch per iterasi | antrean membengkak, TTFT p95 meledak |
| Manajer KV cache | blok, block table, prefix cache (hash/radix), eviksi LRU, offload | vLLM `--block-size` (paper: default 16), `--enable-prefix-caching`, `--kv-cache-dtype`; llama-server `--cache-ram` (default 8192 MiB), `--kv-unified`, `--cache-reuse` | alamat blok untuk kernel | KV penuh → preemption, cache bocor lintas tenant |
| Eksekutor model | forward pass, kernel attention, CUDA graph, speculative decoding | TP/EP (milik M16), `--speculative-config`; llama-server `--spec-type`, `-fa` (default auto) | logit → token | OOM, kernel tidak didukung GPU |
| Perangkat keras | HBM, compute, interkoneksi | 3,35–8 TB/s HBM; 80–288 GB per GPU (§5.2) | — | GPU mati, ECC, thermal throttling |
| Observability | metrik, trace, log | `/metrics` (llama-server dengan `--metrics`), Prometheus, OpenTelemetry | dasbor, alarm | metrik rata-rata menutupi ekor |

### 3.2 Siklus hidup satu permintaan (state machine)

```text
TIBA (t_arrive) ──► MENUNGGU ──admisi──► BERJALAN: prefill (t_first_token) ──► decode … ──► SELESAI (t_last_token)
                        ▲                      │
                        └──── DIPREEMPT ◄──────┘  (KV habis; swap atau recompute)
                  (DITOLAK 429 bila antrean penuh)     (DIBATALKAN bila klien putus)
```

Titik waktu yang dicatat dan metrik turunannya:
- waktu antre = t_admisi − t_arrive (`vllm:request_queue_time_seconds`);
- TTFT = t_first_token − t_arrive;
- TPOT = (t_last_token − t_first_token)/(n − 1);
- latensi end-to-end = t_last_token − t_arrive.

### 3.3 Struktur data inti di mesin (ukuran nyata)

| Struktur | Isi | Contoh angka |
|---|---|---|
| Kolam blok KV | \(N_{\text{blok}}\) blok × \(B\) token × KV per token | Llama 3.1 8B bf16: 131.072 B/token → blok 16 token = 2 MiB; 50 GB HBM bebas ≈ 23.800 blok ≈ 381 ribu token |
| Block table per urutan | daftar indeks blok fisik | urutan 2.000 token = 125 entri |
| Tabel hash prefix cache | hash(blok induk, token blok, ekstra) → blok fisik | hanya blok penuh; eviksi LRU |
| Antrean menunggu / berjalan | daftar permintaan dengan status | llama-server: `/slots` dan `llamacpp:requests_deferred` |
| Slot (llama-server) | satu slot = satu urutan aktif; `-np` slot berbagi KV bila `--kv-unified` | Qwen3-0.6B, `-c 8192 -np 4` |

Cek angka: 2 MiB × 23.800 = 47.600 MiB ≈ 49,9 GB; 23.800 × 16 = 380.800 token. Ini sejalan dengan §2.2 (B = 128 pada 2.000 token butuh 33,5 GB KV).

## 4. Kode terverifikasi & referensi fungsi

Lingkungan: Windows 11, i7-12700H, RAM LPDDR5-4800 16 GB (8 × 2 GB, SMBIOS type 35, 128-bit → 76,8 GB/s teoretis), venv `.work/venv` (Python 3.12.10, torch 2.16.0+cpu, transformers 5.27.1, fastapi 0.168.4, starlette 1.11.2, uvicorn 0.58.0, httpx 0.29.0, sse-starlette 4.0.1, semuanya sudah terpasang; `uv pip install --dry-run fastapi uvicorn httpx` → "Would make no changes"). Skrip riset ada di `.work/scratch/riset-M39/py/`.

### 4.1 Mesin CPU nyata: llama-server (llama.cpp b13683) `[dijalankan]`

Pemasangan di Windows (tanpa kompilasi):
```text
1. Unduh https://github.com/ggml-org/llama.cpp/releases/download/b13683/llama-b13683-bin-win-cpu-x64.zip (27.768.909 byte), ekstrak.
   Isi: llama-server.exe, llama-cli.exe, llama-bench.exe, ggml-cpu-<arsitektur>.dll (dipilih otomatis, termasuk alderlake), …
2. llama-server.exe --version  →  version: 1.2.0-dev (build 13683, commit d5805a310), built with Clang 22.1.8 for Windows x86_64
3. Model kecil GGUF (Apache-2.0): https://huggingface.co/ggml-org/Qwen3-0.6B-GGUF/resolve/main/Qwen3-0.6B-Q4_0.gguf (428.970.080 byte)
   Benang merah: https://huggingface.co/ggml-org/models/resolve/main/tinyllamas/stories260K.gguf (1.185.376 byte; bobot asal karpathy/tinyllamas, MIT)
```

Perintah server dan pengukuran (inti `mesin_cpu_contoh.py`; versi lengkap di scratch `llama_server_bench.py`):
```python
import json, subprocess, time, urllib.request
args = [EXE, "-m", MODEL, "--host", "127.0.0.1", "--port", str(port), "-c", "8192", "-t", "4",
        "-np", "1", "--metrics", "--no-webui", "--log-disable"]
proc = subprocess.Popen(args, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
# tunggu GET /health == 200 (503 "Loading model" selama memuat)
body = {"messages": [{"role": "user", "content": teks}], "max_tokens": 64, "temperature": 0,
        "stream": True, "chat_template_kwargs": {"enable_thinking": False},
        "stream_options": {"include_usage": True}}
t0 = time.perf_counter(); t_tok = []
req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions",
                             data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
with urllib.request.urlopen(req) as r:
    for raw in r:                                   # satu baris SSE per iterasi
        line = raw.decode().strip()
        if not line.startswith("data: ") or line == "data: [DONE]": continue
        obj = json.loads(line[6:])
        for ch in obj.get("choices") or []:        # chunk usage punya choices kosong
            d = ch.get("delta") or {}
            if d.get("content") or d.get("reasoning_content"):
                t_tok.append(time.perf_counter() - t0)
ttft = t_tok[0]; tpot = (t_tok[-1] - t_tok[0]) / (len(t_tok) - 1)
```

Keluaran nyata (24 Des 2026, ±17:30 WIB, mesin dipakai bersama agent lain, greedy):
```text
cold_start Qwen3-0.6B-Q4_0: 2.21 s sampai /health 200
prompt 90 tok:   TTFT 0.421 s | TPOT 16.38 ms | server: prompt_n 87, cache_n 3,  prefill 208.9 tok/s, decode 61.1 tok/s
  ulang:         TTFT 0.020 s | server: cache_n 89, prompt_n 1
prompt 794 tok:  TTFT 4.095 s | TPOT 27.70 ms | server: prompt_n 726, cache_n 68, prefill 177.9 tok/s, decode 36.0 tok/s
  ulang:         TTFT 0.039 s | cache_n 793
prompt 3098 tok: TTFT 20.922 s | TPOT 67.24 ms | server: prompt_n 2326, cache_n 772, prefill 111.2 tok/s, decode 14.9 tok/s
  ulang:         TTFT 0.090 s | cache_n 3097
thinking off: TTFT 0.399 s, 96 token, total 2.04 s
thinking on:  token pertama (reasoning) 0.238 s, jawaban pertama 6.715 s, 340 event reasoning + 36 jawaban, total 7.47 s (381 token)
-np 4, serentak 1/2/4: agregat 51.1 / 63.0 / 95.9 tok/s; TPOT 18.0 / 28.8 / 36.0-38.9 ms
stories15M-q8_0: TTFT 0.027 s, TPOT 1.12 ms (893 tok/s) | stories260K: TTFT 0.0017 s, TPOT 0.41 ms (2426 tok/s)
/metrics (cuplikan): llamacpp:prompt_tokens_total 3238, llamacpp:prompt_tokens_cached_total 4822,
  llamacpp:tokens_predicted_total 797, llamacpp:kv_preemptions_total 0, llamacpp:prompt_tokens_seconds 124.636
```

Format kabel SSE nyata (`/v1/chat/completions`, `max_tokens` 3, dipotong):
```text
HTTP 200 text/event-stream
data: {"choices":[{"finish_reason":null,"index":0,"delta":{"role":"assistant","content":null}}],…,"system_fingerprint":"b13683-d5805a310","object":"chat.completion.chunk"}
data: {"choices":[{"finish_reason":null,"index":0,"delta":{"content":"S"}}],…}
data: {"choices":[{"finish_reason":null,"index":0,"delta":{"content":"aya"}}],…}
data: {"choices":[{"finish_reason":null,"index":0,"delta":{"content":","}}],…}
data: {"choices":[{"finish_reason":"length","index":0,"delta":{}}],…}
data: {"choices":[],…,"usage":{"completion_tokens":3,"prompt_tokens":…}}
data: [DONE]
```
Endpoint `/v1/messages` pada server yang sama mengirim urutan event `message_start`, `content_block_start`, `content_block_delta` ×3, `content_block_stop`, `message_delta`, `message_stop`.

### 4.2 Mengukur TTFT/TPOT dengan transformers (inti `benchmark_latensi.py`) `[dijalankan]`

```python
import time, torch
from transformers import AutoModelForCausalLM
torch.set_num_threads(4)
model = AutoModelForCausalLM.from_pretrained("HuggingFaceTB/SmolLM2-135M-Instruct", dtype=torch.float32).eval()
ids = torch.randint(100, 40000, (B, L), generator=torch.Generator().manual_seed(0))
with torch.inference_mode():
    t0 = time.perf_counter()
    out = model(input_ids=ids, use_cache=True)            # prefill → token pertama
    nxt = out.logits[:, -1].argmax(-1, keepdim=True)
    ttft = time.perf_counter() - t0
    cache = out.past_key_values                            # 5.27.1: forward menerima `cache=`; `past_key_values` deprecated s.d. 5.40.0
    steps = []
    for _ in range(31):
        t1 = time.perf_counter()
        out = model(input_ids=nxt, cache=cache, use_cache=True)
        nxt = out.logits[:, -1].argmax(-1, keepdim=True); cache = out.past_key_values
        steps.append(time.perf_counter() - t1)
tpot = sum(steps) / len(steps)
```
Keluaran nyata (134.515.008 parameter, 538.060.032 byte fp32, 4 thread):
```text
L=32   B=1:  TTFT 147.5 ms (217 tok/s prefill)  TPOT 47.83 ms
L=128  B=1:  TTFT 343.9 ms (372 tok/s)          TPOT 37.66 ms
L=512  B=1:  TTFT 1499.7 ms (341 tok/s)         TPOT 48.46 ms
L=1024 B=1:  TTFT 2110.1 ms (485 tok/s)         TPOT 35.11 ms
L=64   B=1:  TTFT 133.4 ms   TPOT 30.63 ms   agregat 32.6 tok/s
L=64   B=4:  TTFT 392.8 ms   TPOT 43.15 ms   agregat 92.7 tok/s
L=64   B=8:  TTFT 812.4 ms   TPOT 49.18 ms   agregat 162.7 tok/s
L=64   B=16: TTFT 1654.9 ms  TPOT 59.29 ms   agregat 269.9 tok/s
```
Catatan jujur: TPOT B = 1 berfluktuasi 30–48 ms antar-run karena CPU dipakai bersama dan proses venv berjalan dengan prioritas rendah. Kode final perlu warm-up, mengulang tiap konfigurasi minimal 3 kali, lalu melaporkan median. Peringatan nyata dari transformers 5.27.1: "`past_key_values` is deprecated and will be removed in version 5.40.0 … Use `cache` instead." Kode final membaca `out.cache` bila ada (lihat FACTS-RISET R17).

### 4.3 Prototipe server streaming (dasar `project/llm_mini/serve.py`) `[smoke]`

Prototipe `serve_proto.py` memakai GPT-2 acak 2 layer (transformers) sebagai pengganti `llm_mini.GPT`, karena `model.py` dan `generate.py` belum dibangun. Yang dibuktikan adalah pipa HTTP, antrean, pembatalan, dan metrik. Inti desainnya:
```python
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, PlainTextResponse, StreamingResponse
app = FastAPI(title="llm_mini serve")
jobs = queue.Queue(maxsize=max_queue)            # antrean FCFS berbatas → 429 bila penuh

def worker():                                    # satu thread memegang model (tidak thread-safe)
    while True:
        job = jobs.get()
        for tok_id in token_stream(model, job.ids, job.max_tokens, job.cancel):   # prefill lalu decode + KV cache
            catat_ttft_tpot(job)                                                  # TTFT dihitung sejak t_arrive (termasuk antre)
            job.loop.call_soon_threadsafe(job.out.put_nowait, ("tok", tok_id))   # jembatan thread → event loop
        job.loop.call_soon_threadsafe(job.out.put_nowait, ("end", finish_reason))

@app.post("/v1/chat/completions")
async def chat(req: Request):
    body = await req.json()
    job = Job(encode(teks), int(body.get("max_tokens", 32)), asyncio.get_running_loop(), asyncio.Queue())
    try: jobs.put_nowait(job)
    except queue.Full:
        return JSONResponse({"error": {"type": "rate_limit_error", "message": "antrean penuh"}},
                            status_code=429, headers={"Retry-After": "1"})
    async def sse():
        try:
            while True:
                kind, val = await job.out.get()
                if kind == "tok":
                    yield "data: " + json.dumps({"object": "chat.completion.chunk",
                          "choices": [{"index": 0, "delta": {"content": decode_one(val)}, "finish_reason": None}]}) + "\n\n"
                else:
                    yield "data: " + json.dumps({"object": "chat.completion.chunk",
                          "choices": [{"index": 0, "delta": {}, "finish_reason": val}]}) + "\n\n"
                    yield "data: [DONE]\n\n"; return
        finally:
            job.cancel.set()                        # klien putus → Starlette membatalkan generator → worker berhenti
    return StreamingResponse(sse(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})
```
Keluaran smoke nyata (uvicorn di thread, klien `httpx.stream`):
```text
status 200 content-type text/event-stream; charset=utf-8 jumlah baris data 26
dua baris terakhir: data: {…"delta": {}, "finish_reason": "length"}]} | data: [DONE]
TTFT klien 281.2 ms; TPOT klien 1.06 ms; token 24        (TTFT klien permintaan pertama ≫ TTFT server 3 ms: koneksi + warm-up)
non-stream: t63 t63 t63 t63 t63  {'prompt_tokens': 16, 'completion_tokens': 5}
llm_mini_time_to_first_token_seconds{quantile="0.5"} 0.002984
llm_mini_requests_total 3
llm_mini_requests_cancelled_total 1                       (klien sengaja putus setelah 5 baris)
llm_mini_generation_tokens_total 32
llm_mini_queue_depth 0
```

### 4.4 Kartu fungsi

#### `fastapi.FastAPI` (fastapi 0.168.4, rilis 2026-12-21)
- **Signature** (dari `inspect.signature`, semua keyword-only, 39 parameter): `FastAPI(*, telemetry=None, debug=False, routes=None, title='FastAPI', summary=None, description='', version='0.1.0', openapi_url='/openapi.json', openapi_tags=None, servers=None, dependencies=None, default_response_class=<DefaultPlaceholder>, redirect_slashes=True, docs_url='/docs', redoc_url='/redoc', swagger_ui_oauth2_redirect_url='/docs/oauth2-redirect', swagger_ui_init_oauth=None, middleware=None, exception_handlers=None, on_startup=None, on_shutdown=None, lifespan=None, terms_of_service=None, contact=None, license_info=None, root_path='', root_path_in_servers=True, responses=None, callbacks=None, webhooks=None, deprecated=None, include_in_schema=True, swagger_ui_parameters=None, generate_unique_id_function=<DefaultPlaceholder>, separate_input_output_schemas=True, openapi_external_docs=None, strict_content_type=True, max_body_size=None, form_limits=None)`
- **Parameter yang relevan untuk modul:**

| nama | tipe | default | arti |
|---|---|---|---|
| `title` | `str` | `'FastAPI'` | judul di OpenAPI/Swagger (`/docs`) |
| `lifespan` | async context manager | `None` | memuat model saat start dan melepas saat stop; pengganti `on_startup`/`on_shutdown` yang lebih lama |
| `telemetry` | `TelemetryConfig \| None` (dict) | `None` | "Native OpenTelemetry configuration as a dictionary. Uses global providers by default." Contoh di docstring: `FastAPI(telemetry={"tracing": False})` |
| `docs_url` | `str \| None` | `'/docs'` | `None` mematikan Swagger UI di produksi |
| `max_body_size` | `int \| None` | `None` | batas ukuran body (cegah prompt raksasa) |
| `strict_content_type` | `bool` | `True` | tolak body JSON tanpa `Content-Type` yang benar |
| `middleware` | list | `None` | CORS, logging, dan sebagainya |

- **Return**: objek aplikasi ASGI. Rute didaftarkan dengan `@app.get`/`@app.post`, lalu dijalankan dengan `uvicorn.run(app, host='127.0.0.1', port=8000, …)` (signature uvicorn 0.58.0: `run(app, *, host='127.0.0.1', port=8000, …, timeout_keep_alive=5, limit_concurrency=None, …)`).
- **Jebakan**: (1) kode blocking (forward PyTorch) di dalam `async def` membekukan event loop. Jalankan model di thread worker (pola §4.3) atau di `def` biasa yang otomatis masuk threadpool. (2) Model PyTorch tidak dirancang untuk banyak thread memanggil forward bersamaan; pakai satu worker + antrean. (3) Sejak 0.143.0, exporter OpenTelemetry otomatis bersifat opt-in. (4) Banyak tutorial lama memakai `@app.on_event("startup")`; gunakan `lifespan`.
- **Versi/fitur bertanggal** (release notes): streaming JSON Lines dengan `yield` sejak 0.134.0 (2026-02-27); SSE bawaan (`fastapi.sse.EventSourceResponse`, `ServerSentEvent`) sejak 0.135.0 (2026-03-01); OpenTelemetry native sejak 0.142.0 (2026-09-29); auto-konfigurasi exporter opt-in sejak 0.143.0 (2026-10-08).
- **Dokumentasi dicek**: release notes https://raw.githubusercontent.com/fastapi/fastapi/master/docs/en/docs/release-notes.md dan introspeksi paket terpasang (`inspect.signature`, `fastapi.telemetry`).

#### `fastapi.responses.StreamingResponse` (re-ekspor `starlette.responses.StreamingResponse`, starlette 1.11.2)
- **Signature**: `StreamingResponse(content: ContentStream, status_code: int = 200, headers: Mapping[str, str] | None = None, media_type: str | None = None, background: BackgroundTask | None = None) -> None`

| nama | tipe | default | arti |
|---|---|---|---|
| `content` | iterable/async iterable `str`/`bytes`/`memoryview` | wajib | sumber chunk. Iterable sinkron dijalankan lewat `iterate_in_threadpool`; `str` di-encode dengan charset respons |
| `status_code` | `int` | `200` | status HTTP; tidak bisa diubah setelah stream dimulai |
| `headers` | `Mapping[str, str] \| None` | `None` | untuk SSE: `Cache-Control: no-cache`, `X-Accel-Buffering: no` (agar Nginx tidak menahan) |
| `media_type` | `str \| None` | `None` | `"text/event-stream"` untuk SSE; header jadi `text/event-stream; charset=utf-8` |
| `background` | `BackgroundTask \| None` | `None` | tugas setelah stream selesai (mis. menulis log biaya) |

- **Return**: objek `Response` ASGI. Tiap chunk dikirim sebagai `http.response.body` dengan `more_body=True`, lalu satu body kosong `more_body=False`.
- **Pembatalan** (dibaca dari source 1.11.2): bila ASGI spec ≥ 2.4, `OSError` saat mengirim → `ClientDisconnect`. Bila lebih lama, sebuah task group mendengarkan `http.disconnect` dan membatalkan stream. Akibatnya generator async menerima pembatalan, sehingga `finally` adalah tempat melepas sumber daya (terbukti §4.3).
- **Jebakan**: (1) format SSE harus ditulis sendiri: `"data: …\n\n"` (dua newline); lupa newline kedua = klien tidak pernah menerima event. (2) Exception di tengah stream tidak bisa mengubah status (header sudah terkirim); kirim event error di dalam stream. (3) Proxy/CDN yang menyangga respons merusak TTFT; matikan buffering. (4) Alternatif baru: `fastapi.sse.EventSourceResponse` (subkelas `StreamingResponse`, `media_type = "text/event-stream"`) dengan `response_class=EventSourceResponse` + `yield`. Ia otomatis mengirim komentar `: ping` setiap 15 detik saat idle, `Cache-Control: no-cache`, dan `X-Accel-Buffering: no`. Untuk sentinel `[DONE]` pakai `ServerSentEvent(raw_data="[DONE]")`, karena `data` selalu di-encode JSON.
- **Dokumentasi dicek**: source `starlette/responses.py` terpasang (1.11.2) dan tutorial SSE https://raw.githubusercontent.com/fastapi/fastapi/master/docs/en/docs/tutorial/server-sent-events.md (rujukan umum untuk halaman: https://fastapi.tiangolo.com/advanced/custom-response/, tidak dibuka).

#### `llama-server` (kind: `CLI`; llama.cpp build b13683, `version: 1.2.0-dev`, dirilis 2026-12-24)
- **Sintaks**: `llama-server -m <model.gguf> [opsi]` atau `llama-server -hf <user>/<repo>[:quant]` (unduh dari Hugging Face). Bantuan lengkap (823 baris) dari `llama-server --help`; opsi kunci beserta default persis dari b13683:

| opsi | default | arti |
|---|---|---|
| `-m, --model FNAME` | — | path GGUF |
| `-hf, -hfr, --hf-repo <user>/<model>[:quant]` | — | unduh model dari Hugging Face |
| `--host HOST` | `127.0.0.1` | alamat (juga soket UNIX `.sock`) |
| `--port PORT` | **9931** | port (README: "listens on `127.0.0.1:9931`"; contoh Docker di README masih 8080) |
| `-c, --ctx-size N` | `0` (= dari model) | panjang konteks total |
| `-np, --parallel N` | `-1` (auto) | jumlah slot = urutan serentak |
| `-cb, --cont-batching / -nocb` | aktif | "continuous batching (a.k.a dynamic batching)" |
| `-t, --threads N` | `-1` | thread CPU untuk decode (`-tb` untuk prefill) |
| `-b, --batch-size N` / `-ub, --ubatch-size N` | 2048 / 512 | batch logis/fisik saat prefill |
| `-ngl, --gpu-layers, --n-gpu-layers N` | `auto` | layer yang dipindah ke VRAM (angka, `auto`, atau `all`) |
| `-fa, --flash-attn [on\|off\|auto]` | `auto` | FlashAttention |
| `-ctk/-ctv, --cache-type-k/-v TYPE` | `f16` | tipe data KV: f32, f16, bf16, f8_e4m3, q8_0, q4_0, q4_1, iq4_nl, q5_0, q5_1 |
| `--cache-prompt / --no-cache-prompt` | aktif | prefix caching antar permintaan |
| `--cache-reuse N` | `0` | potongan minimum untuk dipakai ulang via KV shifting |
| `-cram, --cache-ram N` | 8192 MiB | batas cache prompt di RAM |
| `-kvu, --kv-unified` | aktif bila slot auto | satu buffer KV bersama semua urutan |
| `--kv-unified-preempt` | aktif | jeda permintaan terbaru dan recompute bila KV penuh |
| `--spec-type …`, `-md/--spec-draft-model`, `--spec-draft-n-max N` | none, —, 3 | speculative decoding |
| `--metrics` | mati | endpoint Prometheus `/metrics` |
| `--slots / --no-slots` | aktif | endpoint `/slots` |
| `--api-key KEY` | none | autentikasi (`/health` tetap publik) |
| `-to, --timeout N` | 3600 dtk | timeout baca/tulis |
| `--sse-ping-interval N` | 30 dtk | ping SSE |
| `--sleep-idle-seconds N` | −1 (mati) | tidur setelah idle (hemat memori, tetapi ada cold start saat bangun) |
| `--reasoning-format FORMAT` / `-rea, --reasoning [on\|off\|auto]` | auto / auto | memisahkan thinking ke `reasoning_content` |
| `--jinja` | aktif | template chat Jinja (tool calling) |
| `--no-webui` | (UI aktif) | matikan "Llama Chat" bawaan |

- **Endpoint** (README `tools/server`): `GET /health` (503 saat memuat, 200 `{"status":"ok"}`), `/v1/models`, `/v1/completions`, `/v1/chat/completions`, `/v1/responses`, `/v1/messages`, `/v1/embeddings`, `/completion`, `/tokenize`, `/slots`, `/metrics`. Parameter per permintaan: `cache_prompt`, `id_slot`, `return_progress`, `timings_per_token`, `chat_template_kwargs` (mis. `{"enable_thinking": false}`).
- **Return/keluaran**: SSE gaya OpenAI dengan `timings` (`cache_n`, `prompt_n`, `prompt_ms`, `prompt_per_second`, `predicted_n`, `predicted_per_token_ms`, `predicted_per_second`) dan `usage.prompt_tokens_details.cached_tokens`. Menurut README: total token konteks = `prompt_n + cache_n + predicted_n`.
- **Jebakan**: (1) default port berubah ke 9931; contoh lama memakai 8080. (2) Opsi spekulatif lama (`--draft-max`, `--draft-min`, `--spec-ngram-size-n`) sudah dihapus dan mengembalikan pesan "the argument has been removed". (3) Dengan `-np` > 1, `-c` dibagi antar slot (atau dikelola `--kv-unified-per-slot`). (4) `cache_prompt` bisa membuat hasil tidak identik bit demi bit ("logits are not guaranteed to be bit-for-bit identical for different batch sizes"). (5) Ada juga rilis bernomor versi (v1.2.0, 2026-12-16) di samping build harian bNNNNN; catat keduanya.
- **Dokumentasi dicek**: https://raw.githubusercontent.com/ggml-org/llama.cpp/master/tools/server/README.md , https://github.com/ggml-org/llama.cpp/releases/tag/v1.2.0

### 4.5 Mesin GPU: contoh perintah `[tidak dijalankan: butuh GPU NVIDIA/AMD dan Linux; vLLM 0.35.0 dan SGLang 1.0.1 tidak punya wheel Windows]`

```bash
# vLLM (server OpenAI-compatible, default http://localhost:8000)
vllm serve Qwen/Qwen2.5-1.5B-Instruct \
  --max-num-seqs 128 --enable-prefix-caching --kv-cache-dtype fp8 \
  --speculative-config '{"method": "eagle3", "num_speculative_tokens": 2, "model": "<repo draft EAGLE-3>"}'
# SGLang (default port 30000)
python3 -m sglang.launch_server --model-path qwen/qwen2.5-0.5b-instruct --host 0.0.0.0
```
Nama flag dicek di halaman "Engine Arguments" vLLM terbaru (`--max-num-seqs`, `--enable-prefix-caching`, `--kv-cache-dtype`, `--speculative-config, -sc`) dan quickstart SGLang. Kunci JSON `method`/`num_speculative_tokens` diambil dari contoh EAGLE di dokumen vLLM. Nilai `128` dan pemakaian `fp8` hanya contoh; default `--max-num-seqs` ditentukan saat konfigurasi engine dibuat ("The default value here is mainly for convenience when testing"). Default `--gpu-memory-utilization` kini "1.0 with the extensible KV cache … and 0.92 otherwise" (bukan 0,9 seperti tutorial lama).

## 5. Angka penting & praktik industri

### 5.1 Target latensi yang dipakai industri (contoh SLO resmi)

Aturan benchmark MLPerf Inference (`inference_rules.adoc`, branch master, dibuka 24 Des 2026) menetapkan batas TTFT/TPOT per model dan kategori. Ini contoh SLO resmi yang bisa dikutip:

| Model (tugas) | kategori longgar | kategori interaktif |
|---|---|---|
| Llama3.1-8B (ringkasan) | Conversational 2.000 ms / 100 ms | Interactive 500 ms / 30 ms |
| Llama2-70B (QA) | Conversational 2.000 / 200 | Interactive 450 / 40 |
| Llama3.1-405B (teks panjang) | Server 6.000 / 175 | Interactive 4.500 / 80 |
| Mixtral-8x7B | 2.000 / 200 | — |
| DeepSeek-R1 (reasoning) | Server 2.000 / 80 | Interactive 1.500 / 15 |
| GPT-OSS-120B | Server 3.000 / 80 | Interactive 2.000 / 20 |

Definisi di dokumen yang sama: "time to first token (TTFT) which measures the latency of the first token, and time per output token (TPOT) which measures the average interval between all the tokens generated". *Aturan praktis* (tanpa sumber primer, beri label di halaman): TPOT ≤ ±50 ms (≥ 20 token/dtk) terasa lebih cepat daripada kecepatan membaca kebanyakan orang, sedangkan TTFT ≤ ±1 dtk terasa responsif untuk chat.

### 5.2 Perangkat keras: lebar pita dan kapasitas (sumber vendor, dibuka 24 Des 2026)

| Perangkat | Memori | Lebar pita | Sumber |
|---|---|---|---|
| NVIDIA H100 SXM / H100 NVL | 80 GB / 94 GB | 3,35 TB/s / 3,9 TB/s | nvidia.com/en-us/data-center/h100 |
| NVIDIA H200 | 141 GB HBM3e | 4,8 TB/s | nvidia.com/en-us/data-center/h200 |
| NVIDIA B200 (DGX B200, 8 GPU) | 1.440 GB total (180 GB/GPU) | 64 TB/s total (8 TB/s/GPU) | nvidia.com/en-us/data-center/dgx-b200 |
| NVIDIA HGX Rubin NVL8 | 2 TB HBM4 total | 130 TB/s total | nvidia.com/en-us/data-center/hgx (angka per GPU tidak konsisten antar halaman, §15) |
| AMD Instinct MI355X | 288 GB HBM3E | 8 TB/s | amd.com MI355X |
| Apple MacBook Pro (keluarga M5) | 16 GB sampai 128 GB unified | 153 GB/s (M5 16 GB) sampai 614 GB/s ("M5 Max with 18-core CPU and 40-core GPU"); varian lain 170, 307, 460 GB/s | apple.com/macbook-pro/specs (pemetaan 307/460 ke chip tertentu tidak dicek) |
| Laptop pembuat kursus (i7-12700H) | 16 GB LPDDR5-4800 | 76,8 GB/s teoretis (4.800 MT/s × 16 byte) | diukur: `Win32_PhysicalMemory`, hitung |

Puncak bf16 dense dari FACTS-RISET (nanochat/torchtitan): A100 312, H100 SXM 989, B200 2.250 TFLOPS.

### 5.3 Harga sewa GPU (snapshot 24 Des 2026; harga publik on-demand per GPU)

| Penyedia | H100 SXM | H200 | B200 | B300 | Catatan |
|---|---|---|---|---|---|
| Modal (per detik) | $0,001192/dtk = $4,29/jam | $0,001386 = $4,99/jam | $0,002081 = $7,49/jam | $0,002497 = $8,99/jam | modal.com/pricing |
| Lambda (instans) | $4,59–$4,79/jam | — | $7,69–$7,89/jam | $9,50/jam | lambda.ai/pricing; kontrak klaster 2 minggu–1 tahun: H100 $5,54–$6,16, B200 $8,87–$9,86 |
| RunPod | $4,39/jam (PCIe $2,89; NVL $3,19) | $5,29/jam | $8,99/jam | $9,29/jam | runpod.io/pricing |

Tren: per 28 Mar 2026 B200 di Modal $6,25/jam, Lambda $6,69, RunPod $4,99 (FACTS-RISET, dari cs336.stanford.edu). Per Desember 2026 ketiganya lebih mahal. Lab memakai harga ini sebagai default bertanggal yang bisa diubah pembaca.

### 5.4 Pengukuran lokal (kondisi lengkap)

Mesin: i7-12700H, 4 thread, LPDDR5-4800, Windows 11, mesin dipakai bersama agent lain (derau ±20%). Sampling greedy. Tanggal 24 Des 2026.

| Mesin & model | Skenario | TTFT | TPOT | Catatan |
|---|---|---|---|---|
| llama-server b13683, Qwen3-0.6B Q4_0 | prompt 90 token, 40 keluaran | 0,42 dtk | 16,4 ms | prefill 209 token/dtk |
| idem | prompt 794 (726 baru) | 4,09 dtk | 27,7 ms | prefill 178 token/dtk |
| idem | prompt 3.098 (2.326 baru) | 20,92 dtk | 67,2 ms | prefill 111 token/dtk |
| idem | prompt sama diulang | 0,02 / 0,04 / 0,09 dtk | sama | prefix cache |
| idem | thinking on, 381 token | 0,24 dtk (jawaban 6,71 dtk) | 19,3 ms | 340 token thinking |
| idem, `-np 4` | 1/2/4 serentak × 96 token | 0,17 / 0,31 / 0,28–0,58 dtk | 18,0 / 28,8 / 36–39 ms | agregat 51 / 63 / 96 token/dtk |
| llama-server, stories15M Q8_0 | 128 token | 0,027 dtk | 1,12 ms | 893 token/dtk |
| llama-server, stories260K | 128 token | 0,0017 dtk | 0,41 ms | 2.426 token/dtk |
| transformers 5.27.1, SmolLM2-135M fp32 | prompt 64, B = 1 / 16 | 0,13 / 1,65 dtk | 30,6 / 59,3 ms | agregat 32,6 / 269,9 token/dtk |
| cold start llama-server | Qwen3-0.6B (429 MB) | 2,21 dtk sampai `/health` 200 | — | berkas sudah di cache OS |

### 5.5 Harga API (snapshot bertanggal untuk `lab-self-host-vs-api`; pemilik topik harga: M45)

| Model API | Input | Input cache hit | Output | Sumber |
|---|---|---|---|---|
| DeepSeek `deepseek-flash` (dilayani DeepSeek-V4.1-Flash-1214; bobot terbuka) | $0,30 (peak) / $0,15 (off-peak) | $0,006 / $0,003 | $1,20 / $0,60 | api-docs.deepseek.com/quick_start/pricing, 24 Des 2026 |
| DeepSeek `deepseek-v4-pro` (DeepSeek-V4-Pro-0813) | $1,32 / $0,66 | $0,044 / $0,022 | $3,96 / $1,98 | idem |
| OpenAI GPT-6 Luna | $0,10 | — | $0,50 | FACTS §4 (R00/R01) |
| Anthropic Claude Opus 5.6 / Sonnet 5.6 | $4 / $2 | lihat M27 | $20 / $10 | FACTS-RISET (release notes Anthropic) |

Semua harga per 1 juta token. Perbandingan yang adil adalah self-host model yang *sama* (bobot terbuka) melawan API model itu, bukan model kecil self-host melawan flagship tertutup.

### 5.6 Angka throughput bersumber

- **SGLang + PD + EP, DeepSeek-V3, 12 node × 8 H100** (LMSYS, 2025-05-05): 52,3 ribu token input/dtk dan 22,3 ribu token output/dtk per node untuk input 2.000 token. Decode 22.282 token/dtk per node pada batch 256 urutan; prefill per node 57.674 / 54.543 / 50.302 token/dtk untuk prompt 1K/2K/4K. Biaya diklaim $0,20/1M token output, "about one-fifth the cost of the official DeepSeek Chat API" (pada waktu itu).
- **GB200 NVL72** (LMSYS, 2025-06-16): decode 7.583 token/dtk per GPU, 2,7× H100 per GPU (input 2.000 token).
- **vLLM** (paper SOSP 2023): throughput 2–4× FasterTransformer dan Orca pada latensi sama. Video Anyscale menyebut "up to 24x higher throughput than HuggingFace Transformers".
- **Orca** (OSDI 2022): 36,9× throughput dibanding FasterTransformer, GPT-3 175B.
- **TokenSpeed** (README, klaim vendor): "580 TPS on Qwen3.5-397B-A17B for agentic workloads" (Mei 2026), "331 output tokens/s per GPU on AgentX" untuk Kimi K3 di GB300 (Nov 2026). Klaim ini belum direplikasi pihak ketiga, dan protokol "TPS" (per pengguna atau per GPU) berbeda antar klaim.
- Jangan menggabungkan angka-angka ini dalam satu grafik perbandingan: model, perangkat keras, panjang input, dan definisi token/dtk berbeda.

### 5.7 Default mesin yang sering salah ditulis (dicek 24 Des 2026)

| Mesin | Port default | Default penting |
|---|---|---|
| llama-server b13683 | 9931 | `-np` auto, continuous batching aktif, cache prompt aktif, `--cache-ram` 8192 MiB, `/metrics` mati |
| vLLM latest | 8000 | prefix caching tersedia (hash `sha256` sejak v0.11), `--gpu-memory-utilization` 1,0 (KV extensible) atau 0,92 |
| SGLang | 30000 | `python3 -m sglang.launch_server --model-path …` |
| Ollama | 11434 (127.0.0.1) | konteks 4.096 token, model tetap dimuat 5 menit (`keep_alive`) |

## 6. Perkembangan terbaru 2025–2026

| Tanggal | Perkembangan | Sumber primer | Mengapa penting |
|---|---|---|---|
| 2025-05-05 / 2025-06-16 | SGLang mereplikasi sistem inferensi DeepSeek (PD + EP) di 96 H100; GB200 NVL72 7.583 token/dtk/GPU decode | lmsys.org/blog (dua tulisan) | serving MoE besar = sistem terdistribusi; angka throughput bersumber untuk kalkulator |
| 2025-03-03 | EAGLE-3 (arXiv 2503.01840): prediksi token langsung + fusi fitur multi-layer | arXiv | draft head menjadi metode spekulatif standar di vLLM, SGLang, llama.cpp (`draft-eagle3`) |
| 2025-12-19 → 2026-03-21 | TGI rilis terakhir v3.3.7, lalu repo diarsipkan ("maintenance mode", rekomendasi vLLM/SGLang/llama.cpp/MLX) | GitHub API + README TGI | mesin populer bisa berhenti; pilih mesin dengan melihat status pemeliharaan |
| 2026-02-27 / 2026-03-01 | FastAPI 0.134.0 (stream JSON Lines dengan `yield`) dan 0.135.0 (SSE bawaan) | release notes FastAPI | menulis server streaming jadi lebih ringkas; kartu `StreamingResponse` menyebut alternatif ini |
| 2026-05 | TokenSpeed diumumkan (LightSeek Foundation, nirlaba; MIT); bergabung ke PyTorch Ecosystem 2026-08 | README `lightseekorg/tokenspeed` | mesin baru untuk beban *agentic*; disebut kartu GLM-5.4, Kimi K3, Qwen3.8 |
| 2026-09-29 / 2026-10-08 | FastAPI 0.142.0 (OpenTelemetry native), 0.143.0 (exporter otomatis jadi opt-in) | release notes FastAPI | observability langsung dari framework web |
| 2026-10-08 | Mooncake (arXiv 2407.00079) v5: arsitektur terpisah berpusat KV cache untuk Kimi; "handle 75% more requests" | arXiv | PD terpisah dan cache KV terdistribusi di produksi |
| 2026 (tanpa tanggal tunggal) | Konvensi OpenTelemetry GenAI pindah ke repo `open-telemetry/semantic-conventions-genai`; metrik klien bernama `gen_ai.client.inference.*`; metrik server `gen_ai.server.time_to_first_token` dkk.; status Development | repo GitHub (README + `docs/gen-ai/*.md`) | nama metrik baku untuk dasbor; tutorial lama memakai nama lain |
| 2026-12-19 | SGLang 1.0.1 (unggahan PyPI; tag GitHub v1.0.1 2026-12-22). Menurut pramuka S3, 1.0.0 terbit 2026-12-01 (tidak dicek ulang) | PyPI, GitHub | SGLang mencapai versi mayor 1 |
| 2026-12-08 | vLLM 0.35.0 dirilis. Dokumen "latest" (dibangun dari cabang utama, bisa sedikit lebih baru dari 0.35.0) memuat KV cache "extensible" (default di CUDA/ROCm, `--gpu-memory-utilization` default 1,0), metode spekulatif baru (Dynamic Speculative Decoding, Adaptive Verification), metrik `vllm:engine_sleep_state`, `vllm:nixl_*`, `vllm:kv_offload_*` | PyPI + docs.vllm.ai (latest) | konfigurasi tutorial 2024 (mis. `gpu_memory_utilization=0.9`) sudah usang |
| 2026-12-16 | llama.cpp rilis bernomor **v1.2.0** di samping build harian (b13683 dirilis 2026-12-24 UTC; tag b13685 sudah ada hari itu tetapi belum punya halaman rilis/biner saat diverifikasi): mode service llama-server dengan endpoint kontrol `.sock` dan perintah `llama service`, `/models/unload?wait=1`, MCP sebagai ekstensi bawaan Llama Chat, ggml v1.3.0 | halaman rilis v1.2.0 + `--help` b13683 | llama.cpp berubah dari "build harian" menjadi platform dengan versi; port default kini 9931; ada router multi-model (`--models-dir`, `--models-max` default 4), cache prompt di disk (eksperimental), preemption KV |
| 2026-12 | Harga sewa GPU naik dibanding Maret 2026 (B200 Modal $6,25 → $7,49/jam); B300 tersedia di katalog publik ($8,99–$9,50/jam) | halaman harga Modal, Lambda, RunPod | asumsi "harga GPU selalu turun" keliru; kalkulator harus bertanggal |
| 2026-12 | Halaman NVIDIA menampilkan HGX Rubin NVL8 (2 TB HBM4, 130 TB/s total); angka per GPU Rubin berbeda antar halaman dan laporan pers (22 vs 19,2 TB/s) | nvidia.com/hgx, vera-rubin-nvl72; tweaktown/servethehome (sekunder) | contoh nyata bahwa spesifikasi pra-rilis berubah; jangan dikutip sebagai fakta tunggal |

Untuk API vendor: OpenAI menambahkan `stream_options.include_obfuscation` (aktif secara default) sebagai mitigasi side channel ukuran paket. Anthropic punya "Resumable Messages" (beta) untuk melanjutkan stream yang terputus; dokumentasi streaming menyebut pemulihan manual hanya "For Claude 4.5 models and earlier". Tanggal rilis kedua fitur ini tidak dicek.

## 7. Spesifikasi lab interaktif

Semua lab adalah hitungan deterministik di browser (tanpa model besar). RNG: mulberry32 (`IMG.rng` / `project/llm_mini/rng.py`). Uji paritas: `Rng(7).uniform()` pertama = 0,011704753153. Vektor uji lengkap ada di sidecar `research/data/R39-inference-serving.json`, kunci `vektor_uji_*`. Simulator acuan Python: `.work/scratch/riset-M39/py/sims.py` (menjadi dasar `code/simulasi_batching.py`).

### 7.1 `lab-waterfall-latensi` — Waterfall Latensi (2D, kalkulator)

- **Tujuan / yang harus disadari:** pengguna merasakan TTFT. Prompt panjang dan thinking memperlambat jawaban pertama walau throughput (token/dtk) tinggi. Cache memotong bagian prefill.
- **Kontrol** (nama, rentang, default): panjang prompt P (0–200.000, log-slider, default 2.000); porsi ter-cache c (0–100%, default 0); token thinking (0–20.000, default 0); token jawaban (1–4.000, default 300); kecepatan prefill (100–50.000 token/dtk, default 5.000); TPOT (1–200 ms, default 20); overhead jaringan + antrean (0–2.000 ms, default 50); toggle "thinking ditampilkan sebagai ringkasan" (bila aktif, label "jawaban pertama" diganti "isi pertama terlihat" = TTFT). Preset: "chat", "RAG panjang", "RAG + cache 90%", "reasoning", "laptop kursus (terukur)".
- **Algoritma:**
```text
unc = P*(1-c);  prefill = unc / S_prefill;  ttft = overhead/1000 + prefill
first_answer = ttft + think*TPOT;  total = ttft + (think + ans - 1)*TPOT
```
- **Visual:** satu batang horizontal per skenario, dengan segmen berwarna overhead | prefill | thinking (pola arsir: "tidak terlihat pengguna") | jawaban. Penanda vertikal TTFT dan "jawaban pertama". Angka di ujung batang. Opsional: tumpuk skenario untuk perbandingan.
- **Vektor uji** (input → output, detik):
  1. P 500, c 0, think 0, ans 200, S 5.000, TPOT 20 ms, overhead 50 → TTFT 0,15; jawaban pertama 0,15; total **4,13**.
  2. P 20.000, c 0, ans 300 (lainnya sama) → TTFT 4,05; total **10,03**.
  3. P 20.000, c 0,9, ans 300 → token tak-ter-cache 2.000; TTFT 0,45; total **6,43**.
  4. P 2.000, think 4.000, ans 500 → TTFT 0,45; jawaban pertama **80,45**; total **90,43**.
  5. Preset laptop: P 794, c = 68/794, ans 59, S 177,9, TPOT 27,75 ms, overhead 0 → TTFT **4,0809**; total **5,6904** (terukur 4,095 / 5,674).
- **Kasus tepi:** c = 100% → TTFT = overhead saja (vektor: P 1.000, c 1, ans 1, overhead 0 → semua 0). Jelaskan bahwa di mesin nyata satu token terakhir tetap dihitung, seperti `cache_n 3097` dari 3.098 di §5.4. ans = 1 → total = TTFT. S_prefill sangat kecil → batasi tampilan (sumbu log).

### 7.2 `lab-continuous-batching` — Simulator Continuous Batching (2D, simulasi)

- **Tujuan / yang harus disadari:** mengisi slot kosong begitu ada yang selesai menaikkan throughput tanpa membuat permintaan pendek menunggu yang panjang. Batch statis membuat head-of-line blocking. Batch statis juga jenuh: menambah beban hanya menambah antrean.
- **Data:** permintaan sintetis (resep di bawah). Model waktu iterasi **ilustratif** (beri label): `iter_ms(n_seq, prefill_tok) = 8,0 + 0,1·n_seq + 0,03·prefill_tok`. Angka ini dipilih agar berorde sama dengan GPU kelas H100 untuk model ±8B (decode ±8 ms per langkah, §2.2); bukan hasil pengukuran.
- **Generator permintaan** (urutan panggilan RNG wajib persis):
```text
r = Rng(seed); t = 0
for i in 0..n-1:
    u = r.uniform();  t += -ln(1-u)/λ;  arr = floor(t*1000)      # ms
    p = r.int(16,128)
    o = (r.uniform() < 0.7) ? r.int(8,32) : r.int(128,256)      # 70% pendek, 30% panjang
```
- **Algoritma statis:**
```text
q=0; t=0
while q<n:
    if arr[q] > t: t = arr[q]
    batch = ambil berurutan selama |batch|<Bmax dan arr[q]<=t
    t += iter_ms(|batch|, Σp)  → semua anggota: first=t, g=1 (bila o==1: last=t)
    ulangi max(o)-1 kali: t += iter_ms(|batch|, 0); tiap anggota dengan g<o: g+=1, bila g==o: last=t
        (slot yang sudah selesai tetap dihitung dalam |batch| = padding)
```
- **Algoritma continuous:**
```text
q=0; t=0; run=[]
while belum semua selesai:
    if run kosong dan arr[q] > t: t = arr[q]
    new = ambil berurutan selama |run|+|new|<Bmax dan arr[q]<=t
    t += iter_ms(|run|+|new|, Σp(new))
    untuk x di run: g+=1; bila g==o: last=t
    untuk x di new: first=t; g=1; bila o==1: last=t
    run = (run+new) yang g<o
```
- **Metrik:** TTFT_i = first − arr; latensi_i = last − arr; throughput = Σo ÷ (t_akhir/1000); persentil *nearest-rank*: urutkan, ambil indeks ⌈q·n⌉ − 1.
- **Kontrol:** laju kedatangan λ (1–200 permintaan/dtk, default 20); Bmax (1–128, default 32); seed (default 7); jumlah permintaan n (50–400, default 200); toggle "statis | continuous | keduanya".
- **Visual:** (a) diagram Gantt slot × waktu (warna per permintaan; slot padding statis berwarna abu-abu); (b) panel metrik dua kolom (throughput, TTFT rata-rata/p95, latensi rata-rata/p95); (c) grafik kecil throughput vs λ untuk kedua kebijakan (hitung 8 titik λ).
- **Vektor uji** (seed 7 kecuali disebut; n = 200; satuan ms; throughput token/dtk):

| λ | Bmax | statis: throughput / TTFT rata² / TTFT p95 / lat p95 | continuous: throughput / TTFT rata² / TTFT p95 / lat p95 |
|---|---|---|---|
| 20 | 8 | 301,87 / 18.192,62 / 34.296,22 / 34.550,62 | 832,69 / 3.019,55 / 5.207,63 / 6.376,71 |
| 20 | 32 | 702,45 / 4.246,30 / 7.484,02 / 8.556,85 | 1.180,22 / 16,70 / 22,89 / 2.358,63 |
| 60 | 32 | 702,45 / 7.562,50 / 13.150,02 / 15.168,42 | 2.066,80 / 548,65 / 1.244,43 / 3.491,75 |
| 120 | 32 | 702,45 / 8.391,54 / 14.566,02 / 16.626,82 | 2.136,80 / 1.194,52 / 2.699,60 / 4.447,45 |
| 120 | 64 | 957,41 / 5.124,80 / 8.411,82 / 11.290,42 | 2.862,17 / 159,87 / 658,80 / 3.400,25 |
| 5 (seed 11) | 16 | 346,71 / 1.131,72 / 2.214,28 / 3.452,68 | 348,99 / 14,40 / 19,09 / 1.894,26 |

  Delapan permintaan pertama (seed 7, λ 20): `(arr, p, o)` = (0, 23, 218), (37, 61, 13), (77, 98, 11), (149, 74, 17), (167, 76, 32), (181, 115, 11), (189, 48, 27), (193, 119, 23).
- **Kasus tepi:** Bmax = 1 → kedua kebijakan **identik** (λ 20: throughput 122,98, TTFT rata-rata 55.265,19 ms). Semua keluaran pendek (`p_short` = 1,0, λ 20, Bmax 32) → throughput hampir sama (388,47 vs 395,69) tetapi TTFT tetap berbeda (148,49 vs 15,49 ms). λ sangat kecil → mesin sering idle (lompat waktu ke kedatangan berikutnya). Catatan paritas: `Math.log` JS dan `math.log` Python bisa berbeda 1 ulp. Bandingkan dengan toleransi relatif 1e-9 dan pastikan `floor` waktu kedatangan identik.
- **Kesimpulan untuk teks:** pada λ 20 dan Bmax 32, continuous memberi 1,68× throughput dan TTFT 254× lebih kecil. Pada λ 5 throughput sama (dibatasi kedatangan), tetapi TTFT p95 2.214 → 19 ms.

### 7.3 `lab-kv-berhalaman` — Memori KV: Bersambung vs Berhalaman (2D, simulasi)

- **Tujuan / yang harus disadari:** alokasi bersambung memesan ruang untuk token masa depan dan meninggalkan celah (fragmentasi). Alokasi berhalaman mengisi celah blok demi blok dan memungkinkan awalan dibagi antar permintaan, sehingga lebih banyak permintaan berjalan bersamaan.
- **Data:** memori 512 slot token (32 blok × 16). Skenario tetap 12 permintaan `(id, tiba, prefix_id, prefix_len, unik, keluaran, max_new)`: (0,0,sys,64,20,40,128) (1,0,sys,64,8,12,128) (2,1,–,0,100,30,128) (3,2,sys,64,30,60,128) (4,3,–,0,40,10,128) (5,4,sys,64,12,25,128) (6,5,–,0,70,50,128) (7,6,sys,64,5,8,128) (8,8,sys,64,44,35,128) (9,9,–,0,24,90,128) (10,10,sys,64,16,20,128) (11,12,–,0,60,15,128). p = prefix_len + unik.
- **Algoritma** (satu langkah = satu iterasi; g = token keluaran yang sudah dibuat):
```text
tiap langkah t:
  pindahkan kedatangan (tiba<=t) ke antrean
  admisi FCFS, berhenti di permintaan pertama yang tidak muat:
     bersambung-max:    butuh p+max_new slot bersambung (first-fit alamat terkecil)
     bersambung-oracle: butuh p+o slot bersambung
     berhalaman:        butuh ceil((p + g + 1)/16) blok bebas (g=0 untuk permintaan baru)
     +awalan:           blok awalan bersama = floor(prefix_len/16) (dialokasikan sekali per prefix_id,
                        refcount); blok privat = ceil((p - 16*bersama + g + 1)/16)
  (berhalaman) pertumbuhan: untuk tiap permintaan berjalan (urutan admisi), bila butuh blok baru dan
     tidak ada yang bebas → preempt permintaan dengan admisi TERBARU (lepas semua bloknya, masuk depan
     antrean, g dipertahankan = gaya recompute vLLM)
  catat statistik; t += 1; semua yang berjalan g += 1; yang g == o selesai dan memorinya dilepas
```
- **Metrik:** langkah sampai semua selesai, tunggu rata-rata (admisi pertama − tiba), konkurensi puncak, utilisasi (token tersimpan fisik ÷ 512), *token logis per slot* (Σ(p + g + 1) ÷ 512; > 1 berarti berbagi), jumlah preemption.
- **Kontrol:** mode (empat pilihan), ukuran blok (8/16/32; vektor uji hanya untuk 16), tombol langkah/putar/reset, slider kecepatan. Hover pada blok menampilkan pemilik, token, dan refcount.
- **Visual:** peta memori 32 kolom × 16 baris (satu sel = satu slot token). Warna per permintaan; slot dipesan-tapi-kosong berarsir; celah bebas putih; blok bersama bergaris dua warna dengan angka refcount. Di bawahnya grafik utilisasi per langkah dan daftar antrean.
- **Vektor uji:**

| mode | langkah selesai | tunggu rata² | konkurensi puncak | utilisasi rata² | token logis/slot | preemption |
|---|---|---|---|---|---|---|
| bersambung-max | 217 | 72,083 | 2 | 0,3384 | 0,3384 | 0 |
| bersambung-oracle | 152 | 27,333 | 4 | 0,4831 | 0,4831 | 0 |
| berhalaman | 130 | 15,000 | 5 | 0,5648 | 0,5648 | 5 |
| berhalaman+awalan | 114 | 2,167 | 9 | 0,4928 | 0,6441 | 6 |

  Langkah selesai per id, bersambung-max: {0:40, 1:12, 2:42, 3:102, 4:52, 5:77, 6:127, 7:110, 8:162, 9:217, 10:182, 11:197}; berhalaman+awalan: {0:40, 1:12, 2:31, 3:62, 4:13, 5:29, 6:55, 7:14, 8:45, 9:114, 10:51, 11:54}.
  Snapshot t = 20: bersambung-max aktif [0, 2], celah bebas [[440, 72]]; bersambung-oracle aktif [0, 2, 3, 4], celah [[174, 34], [492, 20]]; berhalaman aktif [0, 2, 3, 5], blok bebas 3; berhalaman+awalan aktif [0, 2, 3, 5, 6, 8], token logis 637 pada 445 slot fisik, blok bersama `sys` = 4 blok dengan refcount 4.
- **Kasus tepi:** permintaan yang lebih besar dari seluruh memori (p + max_new > 512) tidak pernah masuk pada mode bersambung. Tampilkan peringatan, jangan loop tanpa akhir (sim acuan berhenti dengan galat pada t > 5.000). Ukuran blok 32 memperbesar fragmentasi internal.

### 7.4 `lab-topologi-serving-3d` — Topologi Serving (3D, simulasi)

- **Tujuan / yang harus disadari:** sebagian besar masalah produksi terjadi di sekitar model (gateway, router, antrean, cold start, health check), bukan di dalam model.
- **Objek 3D** (`V3.graph` + `V3.flow` dengan paket beranimasi): Klien (awan titik) → Gateway → Load balancer → N replika mesin (kotak; tinggi = antrean) → GPU (balok; isi = pemakaian KV). Paket = permintaan; warna: hijau dilayani, kuning antre, merah gagal/429, biru cache hit.
- **Model hitung** (bukan animasi palsu): kedatangan Poisson λ; tiap replika punya B slot dan waktu layanan S = TTFT + (n − 1)·TPOT (S dikurangi bila cache hit: prefill hilang). Gateway menolak dengan 429 bila laju > batas R. Router: round-robin, least-load, atau prefix-aware (peluang hit h: 0,25 untuk round-robin vs 0,8 untuk prefix-aware; **asumsi ilustratif**). Health check tiap T_det detik. Keadaan tunak dicek dengan rumus §2.9.
- **Skenario tombol:** (1) *Lonjakan* λ × 3 selama 30 dtk: antrean naik, TTFT p95 meledak, gateway mulai 429. (2) *Replika mati* pada t = 20 dtk: permintaan in-flight hilang dan router tetap mengirim sampai health check berikutnya. (3) *Cache hit*: ganti router ke prefix-aware, lalu TTFT turun dan kapasitas efektif naik. (4) *Cold start*: replika baru butuh waktu muat bobot sebelum menerima beban (default 60 dtk, ilustratif; di laptop, model 429 MB butuh 2,21 dtk, sedangkan model ratusan GB butuh menit).
- **Klik komponen** → panel tanggung jawab dan mode gagal (isi dari tabel §3.1).
- **Kontrol:** λ (1–100/dtk, default 20), N (1–8, default 4), B slot (8–128, default 64), TTFT (0,1–5 dtk, default 0,3), TPOT (10–100 ms, default 30), n keluaran (50–1.000, default 300), batas gateway R, T_det (1–30 dtk, default 5), router.
- **Vektor uji (analitik):**
  1. λ 20, S 9,27 dtk, 64 slot → beban 185,4 Erlang; aturan utilisasi 0,8 → N = 4; Erlang C N = 4 → C ≈ 5,5·10⁻⁷, utilisasi 0,7242, p95 tunggu 0.
  2. Sama, N = 3 → C = 0,52426, utilisasi 0,9656, p95 tunggu **3,3006 dtk**.
  3. λ 5 → N = 1 (C = 0,008979, utilisasi 0,7242).
  4. λ 50, S 4, 32 slot, target p95 0,2 dtk → aturan 0,8 memberi 8, Erlang memberi **7** (C 0,06148, p95 0,0344 dtk, utilisasi 0,8929).
  5. Replika mati (λ 20, N 4, S 9,27, T_det 5): in-flight hilang ≈ λ/N × S = **46,35** permintaan; gagal sebelum terdeteksi ≈ λ/N × T_det = **25**; sesudahnya 3 replika bekerja pada utilisasi 0,9656, sehingga antrean tumbuh (lihat vektor 2).
  6. Cek Erlang: C(2, 1) = 0,333333; C(10, 8) = 0,40918.
- **Kasus tepi:** λS ≥ c → antrean tak terbatas (tampilkan "tidak stabil", jangan hitung p95). N = 0 → semua gagal.

### 7.5 `lab-self-host-vs-api` — Self-host atau API? (2D, kalkulator)

- **Tujuan / yang harus disadari:** self-host tidak otomatis lebih murah. Biaya per token bergantung pada utilisasi, dan GPU yang menganggur tetap dibayar.
- **Data default (bertanggal 24 Des 2026, bisa diubah):** harga GPU dari §5.3 (dropdown: H100 Modal $4,29; H100 RunPod $4,39; H200 Modal $4,99; B200 Modal $7,49; B200 Lambda $7,69). Throughput: pilihan "roofline Llama 8B bf16 H100, B = 64: 6.530 token/dtk (**perkiraan**)", "DeepSeek-V3 decode per H100: 2.785 token/dtk (LMSYS 2025-05-05, PD + EP, input 2K)", atau isian sendiri. Harga API: DeepSeek `deepseek-flash` $0,30/$1,20 (peak) dan $0,15/$0,60 (off-peak), GPT-6 Luna $0,10/$0,50, atau isian sendiri, dengan rasio input:output (default 3:1) untuk harga campuran.
- **Rumus:**
```text
usd_per_1M = H / (R * 3600 * u) * 1e6
biaya_tetap_bulan = H * n_gpu * 730
volume_impas = biaya_tetap_bulan / harga_api_per_1M * 1e6         # token/bulan
rata2_tok_s_impas = volume_impas / (730*3600)
harga_api_campuran = (rasio_in*p_in + p_out)/(rasio_in + 1)
```
- **Visual:** grafik biaya bulanan vs volume (log-x): garis API miring; garis self-host datar (per GPU) yang naik bertangga saat kapasitas GPU habis (kapasitas = R × 3.600 × 730 × u_max). Titik impas diberi penanda. Panel "biaya tersembunyi" (insinyur, observability, cadangan lonjakan) sebagai checkbox yang menambah biaya tetap. Label sumber dan tanggal pada setiap angka default.
- **Vektor uji:**
  1. H 4,29, R 6.530, u 0,6 → **$0,3042/1M**; u 0,2 → **$0,9125/1M**.
  2. H 4,29, R 2.785, u 1 → $0,4279/1M; H 2,0 → **$0,1995/1M** (cocok dengan klaim LMSYS $0,20).
  3. H 7,49, R 7.583, u 1 → $0,2744/1M (ilustrasi: harga B200 dipadankan dengan throughput GB200, beri label).
  4. Impas: H 4,29 × 1 GPU → $3.131,70/bulan; API $0,50/1M → **6.263.400.000 token/bulan** (rata-rata 2.383,3 token/dtk); API $0,75/1M → 4.175.600.000 (1.588,9 token/dtk).
  5. 8 × B200 $7,49 → $43.741,60/bulan; API $1,20/1M → 36.451.333.333 token/bulan (13.870,4 token/dtk).
- **Kasus tepi:** u → 0 → biaya tak hingga (batasi u ≥ 1%). R = 0 → tampilkan galat. Harga API 0 → impas tak terdefinisi.

## 8. Spesifikasi gambar, diagram & storyboard video

Semua gambar digambar ulang sebagai SVG. Tidak ada gambar paper yang disalin.

**G1 — Prefill dan decode pada sumbu waktu.** Sumbu x = waktu (dtk), memakai angka nyata §5.4 (Qwen3-0.6B, prompt 794 token). Elemen: (1) pita "antre/jaringan" tipis (0–0,01 dtk); (2) blok lebar "prefill: 726 token baru + 68 dari cache" 0 → 4,08 dtk, dengan label "paralel, dibatasi compute"; (3) penanda "TTFT 4,09 dtk"; (4) deretan 58 kotak kecil "decode", masing-masing 27,7 ms, berakhir di 5,67 dtk, dengan label "serial, dibatasi memori"; (5) kurung "TPOT = jarak antar kotak". Panel kecil kedua (skala berbeda): skenario thinking (0,24 dtk token pertama; 340 kotak arsir "thinking"; jawaban mulai 6,71 dtk). Sitasi: angka diukur di mesin kursus; konsep dua fase diadaptasi dari Sarathi-Serve (arXiv 2403.02310) dan DistServe (arXiv 2401.09670).

**G2 — Batch statis vs continuous.** Dua diagram Gantt bertumpuk, 4 slot × waktu, dengan 6 permintaan yang sama (panjang 3, 9, 4, 2, 7, 5 langkah; kedatangan 0, 0, 0, 0, 2, 3). Atas (statis): batch 1 = permintaan A–D sampai langkah 9; slot A, C, D kosong berarsir abu-abu (padding) setelah selesai; E dan F menunggu sampai langkah 9. Bawah (continuous): E masuk slot D pada langkah 2, F masuk slot A pada langkah 3, sehingga semua selesai lebih awal. Tampilkan angka "selesai semua" untuk keduanya, dihitung tangan dengan 1 langkah = 1 token per slot aktif dan tanpa biaya prefill. Statis: batch A–D selesai di langkah 9, lalu batch E–F berjalan 7 langkah, jadi **16 langkah**. Continuous: D selesai di langkah 2 sehingga E masuk dan selesai di 2 + 7 = 9; A selesai di langkah 3 sehingga F masuk dan selesai di 3 + 5 = 8; C selesai di 4; B selesai di 9, jadi **9 langkah**. Rata-rata waktu selesai sejak tiba: statis (3 + 9 + 4 + 2 + 14 + 11)/6 = 7,17; continuous (3 + 9 + 4 + 2 + 7 + 5)/6 = 5,0 langkah (E selesai 16 − 2 = 14, F selesai 14 − 3 = 11 pada statis). *Catatan builder:* bangkitkan gambar dari aturan §7.2 (dengan `iter_ms` = 1 dan tanpa prefill) agar angka di gambar keluar dari skrip. Sitasi: diadaptasi dari konsep iteration-level scheduling Orca (OSDI 2022).

**G3 — KV cache berhalaman dan berbagi awalan.** Kiri: "ruang logis" tiga permintaan (A, B, C) sebagai deret blok 16 token; A dan B diawali system prompt yang sama (4 blok). Tengah: block table tiap permintaan (panah dari blok logis ke nomor blok fisik). Kanan: kolam blok fisik 32 sel, blok sistem bersama diberi label "refcount 2" dan blok terakhir parsial berlabel "copy-on-write saat ditulis". Bawah: perbandingan alokasi bersambung dengan celah (angka dari snapshot §7.3: celah 34 dan 20 slot, permintaan butuh 101). Sitasi: diadaptasi dari Kwon dkk. 2023 (SOSP, arXiv 2309.06180), Gambar block table dan berbagi.

**G4 — Peta mesin inferensi menurut tempat jalannya.** Empat zona horizontal: *Pusat data GPU* (vLLM, SGLang, TensorRT-LLM, LMDeploy, TokenSpeed; lapisan atas: Dynamo, llm-d, LMCache), *Laptop/desktop & server kecil* (llama.cpp, Ollama, LM Studio, MLX, ONNX Runtime GenAI, OpenVINO GenAI), *Tepi/mobile* (ExecuTorch, llama.cpp Android), *Browser* (WebLLM, transformers.js, wllama). Lencana OS per mesin (Linux/Windows/macOS/browser) dari kolom `platform` sidecar. Mesin yang diarsipkan (TGI) diberi warna pudar dan label "diarsipkan 2026". Setiap kotak menampilkan versi dan tanggal dari sidecar. Sitasi: data dari PyPI, npm, GitHub, dokumentasi resmi (24 Des 2026).

**G5 — Rantai hitung kapasitas dan biaya.** Diagram alir kiri → kanan dengan angka contoh di setiap kotak: "λ = 20 permintaan/dtk" → "S = 0,3 + 299 × 0,03 = 9,27 dtk per permintaan" → "beban λS = 185,4 slot sibuk (hukum Little)" → "64 slot/replika, ρ ≤ 0,8 → 4 replika (Erlang C: p95 tunggu 0)" → "4 GPU × $4,29/jam = $17,16/jam" → "token keluaran = 20 × 300 = 6.000 token/dtk → $17,16 ÷ (6.000 × 3.600) × 10⁶ = **$0,794/1M** token keluaran". Kotak samping: rumus umum biaya per 1M token. Cek: 17,16 / 21.600.000 × 10⁶ = 0,7944.

**G6 — Dasbor metrik minimum.** Mockup 2 × 4 panel: (1) TTFT p50/p95/p99 (garis waktu), (2) TPOT/ITL p50/p95, (3) permintaan berjalan vs menunggu, (4) pemakaian KV cache (%) + preemption, (5) laju prefix cache hit, (6) token/dtk prompt vs keluaran, (7) error dan 429 per menit, (8) biaya per 1M token (rolling). Setiap panel memuat nama metrik resmi di subjudul kecil (`vllm:time_to_first_token_seconds`, `gen_ai.server.time_to_first_token`, `llamacpp:requests_deferred`, …). Garis SLO putus-putus pada panel 1–2 (contoh: TTFT p95 1 dtk, TPOT p95 50 ms). Data panel bisa diambil dari keluaran simulator §7.2 (λ 120, Bmax 32) agar tidak ilustratif murni.

**Storyboard video.** Spesifikasi modul tidak memuat kandidat video (`videos: []`), jadi tidak ada storyboard wajib. Usulan opsional bila orchestrator menambah video animasi "continuous batching dalam 60 detik": (1) 0–8 dtk: satu GPU, empat slot, antrean permintaan berwarna; teks "Satu GPU, banyak pengguna". (2) 8–20 dtk: batch statis; permintaan pendek selesai lalu slot menganggur abu-abu; teks "padding = GPU membayar untuk slot kosong". (3) 20–32 dtk: permintaan baru menunggu; teks "head-of-line blocking". (4) 32–46 dtk: continuous; slot diisi begitu kosong; teks "keputusan setiap iterasi (Orca 2022)". (5) 46–60 dtk: dua angka dari §7.2 (λ 20, Bmax 32): throughput 702 → 1.180 token/dtk, TTFT rata-rata 4,2 dtk → 17 ms, dengan label "simulator kursus, model waktu ilustratif".

## 9. Kesalahan umum, miskonsepsi & tips debugging

**Miskonsepsi wajib (spesifikasi):**
1. **"Batch lebih besar selalu lebih baik."** Throughput agregat naik, tetapi TPOT per pengguna naik (laptop: 18 → 36–39 ms dari 1 ke 4 serentak; roofline H100: 4,9 → 24,8 ms dari B = 1 ke 256). Pada batch statis TTFT juga meledak. Memori KV membatasi batch (B = 256 tidak muat di 80 GB untuk konteks 2.000). Pilih batch maksimum dari SLO.
2. **"Kecepatan model = token per detik."** Tanpa TTFT dan persentil, angka itu menyesatkan. Model reasoning pada 52 token/dtk di laptop baru menampilkan jawaban di detik 6,7. Sistem dengan TTFT rata-rata 1,19 dtk punya p95 2,70 dtk (§7.2). Tanyakan juga: token/dtk per pengguna atau per GPU? Pada konteks berapa? Pada konkurensi berapa?
3. **"Self-host pasti lebih murah."** GPU dibayar per jam, terpakai atau tidak. Pada utilisasi 20%, biaya per token naik 3× dibanding 60%. Satu H100 baru impas melawan API $0,50/1M bila rata-rata 2.383 token/dtk mengalir 24/7. Biaya insinyur dan cadangan lonjakan belum dihitung.
4. **"Mesin inferensi populer berjalan di semua sistem operasi."** vLLM 0.35.0 dan SGLang 1.0.1 hanya Linux (wheel `manylinux`). TensorRT-LLM butuh GPU NVIDIA. ExLlamaV3 hanya CUDA/ROCm (S3, belum dibuka ulang). Di Windows CPU: llama.cpp (biner), ONNX Runtime GenAI, OpenVINO GenAI, atau WSL2/Docker untuk mesin Linux.

**Miskonsepsi tambahan:**
5. "PagedAttention mengubah perhitungan attention." Tidak; yang berubah tata letak memori dan kernel pembacanya.
6. "Prefix caching hanya berguna untuk prompt yang identik." Awalan bersama sudah cukup (772 dari 3.098 token terpakai ulang di §5.4), tetapi hanya *awalan*: satu token berbeda di depan membatalkan cache seluruh sisanya.
7. "Speculative decoding selalu mempercepat." Untung terbesar saat beban rendah. Saat GPU penuh, verifikasi token yang ditolak memakan compute (tabel vLLM: "High gain" vs "Medium to high gain").
8. "TTFT = waktu prefill." TTFT di klien juga memuat antrean, jaringan, template, dan warm-up (prototipe §4.3: TTFT server 3 ms, TTFT klien permintaan pertama 281 ms).
9. "Spesifikasi GPU dari berita = fakta." Angka Rubin per GPU berbeda antar halaman NVIDIA sendiri (§15).

**Tips debugging (aturan praktis):**
- TTFT tinggi tetapi TPOT normal → cek antrean (`num_requests_waiting`), panjang prompt, cache miss (laju hit), dan chunked prefill.
- TPOT naik pelan-pelan → konteks makin panjang (pembacaan KV) atau batch membesar. Cek `kv_cache_usage_perc` dan preemption.
- Stream "tersendat lalu datang sekaligus" → ada proxy yang menyangga. Set `X-Accel-Buffering: no` dan matikan kompresi untuk `text/event-stream`.
- Klien tidak pernah menerima event → format SSE salah (kurang `\n\n`) atau parser mengindeks `choices[0]` pada chunk usage yang `choices`-nya kosong.
- GPU tetap sibuk setelah pengguna menutup tab → pembatalan tidak diteruskan ke worker (pola `finally: cancel.set()`).
- Hasil berbeda antar-run pada prompt sama dengan temperature 0 → batch dinamis dan cache prompt bisa mengubah urutan reduksi floating point (README llama-server; halaman "Batch Invariance" vLLM, lihat R26).
- Di Windows: llama-server sudah memilih DLL CPU sendiri (`ggml-cpu-alderlake.dll` dll.). Bila lambat, cek `-t` (thread fisik, bukan logis) dan jangan jalankan dua proses berat bersamaan.
- Port bentrok atau contoh lama gagal → llama-server kini default 9931, bukan 8080.

## 10. Bank soal kuis

1. Sebuah permintaan punya TTFT 0,4 dtk dan TPOT 25 ms, menghasilkan 201 token. Berapa latensi total?
   - (A) 5,425 dtk (B) 5,4 dtk (C) 5,0 dtk (D) 0,425 dtk
   - Jawaban: **1** (indeks 0-based; opsi B). 0,4 + (201 − 1) × 0,025 = 0,4 + 5,0 = 5,4 dtk. Opsi A lupa "−1".
2. Model 8 miliar parameter dalam bf16 dijalankan di GPU dengan lebar pita 4,8 TB/s. Kira-kira berapa batas atas token/dtk untuk satu urutan pada konteks pendek?
   - (A) ±300 (B) ±600 (C) ±3.000 (D) ±30
   - Jawaban: **0**. Byte bobot = 8·10⁹ × 2 = 16 GB; 4,8·10¹² / 16·10⁹ = 300 token/dtk (perkiraan orde besaran).
3. Mengapa batching hampir "gratis" untuk throughput decode?
   - (A) Karena batch memperpendek prompt (B) Karena GPU otomatis memakai presisi lebih rendah saat batch besar (C) Karena bobot dibaca sekali dari memori untuk semua urutan dalam batch (D) Karena KV cache dibagi antar pengguna
   - Jawaban: **2**. Decode dibatasi pembacaan bobot; membaca sekali untuk B urutan menghasilkan B token per langkah.
4. GPU $4/jam menghasilkan 5.000 token/dtk saat sibuk, dengan utilisasi 50%. Berapa biaya per 1 juta token?
   - (A) $0,22 (B) $0,44 (C) $0,11 (D) $2,22
   - Jawaban: **1**. 4 / (5.000 × 3.600 × 0,5) × 10⁶ = 4 / 9.000.000 × 10⁶ = $0,444.
5. Apa perbedaan utama continuous batching dibanding batch statis?
   - (A) Continuous memakai batch lebih kecil (B) Continuous menunda prefill sampai batch penuh (C) Continuous hanya bekerja dengan speculative decoding (D) Keputusan penjadwalan diambil setiap iterasi sehingga slot yang selesai langsung diisi permintaan baru
   - Jawaban: **3**. Iteration-level scheduling (Orca): urutan selesai keluar dan antrean masuk setiap iterasi.
6. Dalam simulator kursus (λ 5/dtk, beban ringan), throughput statis dan continuous hampir sama, tetapi TTFT p95 2.214 ms vs 19 ms. Mengapa throughput sama?
   - (A) Karena simulator salah (B) Karena batch statis memakai prefill lebih cepat (C) Karena throughput dibatasi laju kedatangan, bukan kapasitas mesin (D) Karena continuous batching mematikan cache
   - Jawaban: **2**. Pada beban ringan semua token akhirnya dilayani; bedanya ada pada berapa lama permintaan menunggu.
7. Prompt 20.000 token, 90% ter-cache, kecepatan prefill 5.000 token/dtk, overhead 50 ms. Berapa TTFT?
   - (A) 4,05 dtk (B) 0,40 dtk (C) 0,05 dtk (D) 0,45 dtk
   - Jawaban: **3**. Token baru 2.000 → 0,4 dtk + 0,05 = 0,45 dtk.
8. Pada alokasi KV bersambung "pesan panjang maksimum", ruang dipesan untuk token yang belum (dan mungkin tidak akan) dibuat. Ini contoh…
   - (A) Fragmentasi eksternal (B) Pemesanan/fragmentasi internal (C) Copy-on-write (D) Preemption
   - Jawaban: **1**. Pemesanan untuk token masa depan dan kelebihan panjang maksimum = pemborosan internal; celah antar alokasi = eksternal.
9. Mengapa vLLM memasukkan hash blok induk ke hash setiap blok prefix cache?
   - (A) Agar blok hanya cocok bila seluruh awalan sebelumnya identik (B) Agar hash lebih pendek (C) Agar blok bisa dipakai lintas model berbeda (D) Agar eviksi tidak perlu
   - Jawaban: **0**. KV di posisi i bergantung pada semua token sebelumnya; blok yang tokennya sama tetapi awalannya beda tidak boleh dipakai ulang.
10. λ = 10 permintaan/dtk, tiap permintaan menempati slot 6 dtk, tiap replika punya 32 slot, utilisasi maksimum 0,75. Berapa replika menurut aturan utilisasi?
    - (A) 2 (B) 3 (C) 4 (D) 6
    - Jawaban: **1**. Beban = 10 × 6 = 60 slot sibuk; 60 / (32 × 0,75) = 60/24 = 2,5 → dibulatkan ke atas = 3.
11. Manakah format penutup stream Chat Completions OpenAI?
    - (A) `event: message_stop` (B) `response.completed` (C) koneksi ditutup tanpa penanda (D) `data: [DONE]`
    - Jawaban: **3**. `message_stop` milik Anthropic; `response.completed` milik Responses API.
12. Server melihat TTFT p95 melonjak sementara TPOT stabil dan GPU tidak penuh. Penyebab paling mungkin?
    - (A) Lebar pita HBM turun (B) Model kehilangan akurasi (C) Antrean/admisi menahan permintaan atau prompt makin panjang/cache miss (D) Speculative decoding terlalu agresif
    - Jawaban: **2**. TTFT = antre + prefill; TPOT stabil berarti decode sehat.
13. Mengapa self-host satu GPU 24/7 bisa lebih mahal daripada API untuk startup kecil?
    - (A) Karena GPU dibayar per jam walau menganggur, sehingga pada volume rendah biaya per token sangat tinggi (B) Karena API selalu memakai model lebih kecil (C) Karena self-host tidak bisa memakai continuous batching (D) Karena API tidak dikenai biaya output
    - Jawaban: **0**. Biaya tetap ÷ volume kecil = biaya per token besar; titik impas contoh 6,26 miliar token/bulan.
14. Model reasoning menghasilkan 3.000 token thinking tersembunyi lalu 200 token jawaban, TTFT 0,5 dtk, TPOT 20 ms. Kapan jawaban pertama terlihat?
    - (A) 0,5 dtk (B) 60,5 dtk (C) 64,5 dtk (D) 4,5 dtk
    - Jawaban: **1**. 0,5 + 3.000 × 0,02 = 60,5 dtk; total = 0,5 + 3.199 × 0,02 = 64,48 dtk.

## 11. Latihan & rancangan kode pendamping

**Latihan praktik:**
1. *(Ukur sendiri.)* Jalankan `code/mesin_cpu_contoh.py` pada model GGUF kecil dengan prompt 100, 1.000, dan 3.000 token, masing-masing dua kali. Plot TTFT vs panjang prompt untuk panggilan pertama dan kedua. Hitung kecepatan prefill dari `timings.prompt_per_second`, lalu cocokkan dengan rumus §2.1. *Kunci acuan* (mesin kursus): 0,42 / 4,09 / 20,9 dtk lalu 0,02 / 0,04 / 0,09 dtk.
2. *(Hitung, lalu simulasikan.)* Dengan `code/simulasi_batching.py`, cari λ terbesar yang masih memenuhi TTFT p95 ≤ 1 dtk untuk Bmax 32 pada continuous batching (seed 7). Bandingkan dengan batch statis. *Petunjuk:* λ 60 sudah melewati (p95 1.244 ms); cari di antara 20 dan 60.
3. *(Rancang kapasitas.)* Untuk layanan chat 30 permintaan/dtk, prompt 1.500 token (60% ter-cache), keluaran 250 token, SLO TPOT ≤ 40 ms: pilih batch per replika dari tabel roofline §2.2 (Llama 8B, H100), hitung replika dengan Little + Erlang C, lalu biaya per 1M token pada harga §5.3. Tulis asumsi yang diberi label.

**Rancangan berkas milik modul:**

| Berkas | Tujuan | Antarmuka | Tingkat verifikasi | Keluaran yang diharapkan |
|---|---|---|---|---|
| `project/llm_mini/serve.py` | server streaming minimal di atas `generate.py`: antrean FCFS berbatas, satu worker model, SSE gaya OpenAI, `/health`, `/metrics` (TTFT/TPOT p50/p95, antrean, total, ditolak, dibatalkan) | `create_app(model, tokenizer, *, cfg=None, max_queue=8, max_tokens_cap=256) -> FastAPI`; `stream_tokens(model, idx, cfg, rng=None, cancel=None) -> Iterator[int]` (loop prefill + decode memakai `generate.process_logits` dan `generate.pick` dari M26 dengan KV cache `GPT`; fallback hitung ulang penuh bila cache tidak tersedia); `class ServeMetrics` (`observe_ttft`, `observe_tpot`, `prometheus_text(queue_depth) -> str`); `main()` → `uvicorn.run(app, host="127.0.0.1", port=8000)` | `[smoke]` (pipa HTTP terbukti dengan prototipe §4.3; integrasi dengan `GPT` dijalankan builder) | `POST /v1/chat/completions` stream → baris `data: {...chat.completion.chunk...}` × n, chunk `finish_reason`, `data: [DONE]`; non-stream → objek `chat.completion` + `usage`; antrean penuh → 429 + `Retry-After` |
| `project/tests/test_smoke_serve.py` | server lokal menjawab satu permintaan streaming dengan model mini; < 60 dtk | pytest: buat `GPT` konfigurasi `smoke` (d 16, T 16; 8.256 parameter, FOUNDATION-SPEC §3.4) berbobot acak + tokenizer kursus; jalankan `uvicorn.Server` di thread pada port bebas; `httpx.stream("POST", …)`; ambil `/metrics` | `[smoke]` | uji lulus: status 200, `content-type` mengandung `text/event-stream`, ≥ 1 chunk konten, baris terakhir `data: [DONE]`, `llm_mini_requests_total 1`, TTFT > 0; total < 60 dtk (prototipe: ±3 dtk termasuk impor) |
| `modules/m39-inference-serving/code/benchmark_latensi.py` | ukur TTFT/TPOT model kecil di CPU dengan loop prefill/decode manual; variasi panjang prompt dan batch | `python benchmark_latensi.py --model HuggingFaceTB/SmolLM2-135M-Instruct --prompt 32 128 512 1024 --batch 1 4 8 16 --repeat 3` | `[dijalankan]` | tabel seperti §4.2 (median dari 3 ulangan) + perbandingan dengan batas bandwidth 142,7 token/dtk |
| `.../code/simulasi_batching.py` | port Python dari `lab-continuous-batching` (statis vs continuous) | `python simulasi_batching.py --seed 7 --lam 20 --bmax 32 --n 200` | `[dijalankan]` | angka identik dengan tabel vektor uji §7.2 |
| `.../code/mesin_cpu_contoh.py` | jalankan llama-server (biner Windows) sebagai subprocess, ukur TTFT/TPOT lewat SSE, prefix cache, konkurensi, `/metrics` | `python mesin_cpu_contoh.py --server <path llama-server.exe> --model <file.gguf> [--np 4]`; bila biner/model tidak ada: cetak petunjuk unduh (URL §4.1) dan keluar 0 | `[dijalankan]` (riset menjalankan versi scratch) | ringkasan seperti §4.1 |
| contoh perintah GPU (di halaman, bukan berkas) | vLLM/SGLang | §4.5 | `[tidak dijalankan]` | — |

Catatan antarmuka: `generate.generate()` milik M26 mengembalikan seluruh urutan, bukan generator. `serve.py` karena itu menulis loop langkah sendiri dari blok penyusun M26 (`process_logits`, `pick`, `SamplingConfig`), sehingga bisa mengirim token satu per satu dan mencatat waktu tiap token. Jangan mengubah `generate.py` milik M26.

## 12. Video YouTube terverifikasi

Semua lolos `node tools/yt-verify.mjs` pada 24 Des 2026 (`ok: true`). Transkrip tidak tersedia ("caption fetch returned empty"), jadi bukti diambil dari judul, deskripsi, dan chapter.

| ID | Judul persis | Kanal | Durasi | Tanggal | Bahasa | Bagian | Alasan cocok | Bukti |
|---|---|---|---|---|---|---|---|---|
| `5ZlavKF_98U` | Fast LLM Serving with vLLM and PagedAttention | Anyscale | 32:07 | 2023-10-12 | Inggris | `s-kv-berhalaman`, `s-batching` | penulis vLLM menjelaskan motivasi, PagedAttention, dan implementasi; embeddable | deskripsi: "vLLM utilizes PagedAttention, our new attention algorithm that effectively manages attention keys and values … up to 24x higher throughput than HuggingFace Transformers" |
| `PcvxdWJOyUE` | Accelerating LLM Inference with vLLM (and SGLang) - Ion Stoica | Nadav Timor (seminar "faster-llms") | 1:00:53 | 2025-03-04 | Inggris | `s-prefix-caching`, `s-mesin-inferensi` | membandingkan PagedAttention dan RadixAttention dari tim Berkeley; embeddable | deskripsi: "key techniques they introduced, PagedAttention and RadixAttention, which are now widely used by the majority of LLM inference engines" |
| `9tvJ_GYJA-o` | Mastering LLM Inference Optimization From Theory to Cost Effective Deployment: Mark Moyou | AI Engineer | 33:39 | 2025-01-01 | Inggris | `s-kapasitas-biaya`, `s-observability-serving` | sizing deployment produksi: KV budget, panjang token, kuantisasi, biaya; embeddable | deskripsi: "Understanding how to effectively size a production grade LLM deployment requires understanding of … KV Cache budgets, input and output token length predictions" |
| `EfM546A79aM` | Stanford CS336 Language Modeling from Scratch \| Spring 2026 \| Lecture 10: Inference | Stanford Online | 1:25:30 | 2026-05-11 | Inggris | seluruh modul (bacaan lanjut) | kuliah universitas terbaru tentang inferensi | judul; deskripsi menyebut Percy Liang dan Tatsunori Hashimoto. **`embeddable: false`** (oEmbed 401): tampilkan sebagai tautan, jangan di-embed |

Kandidat yang diperiksa tetapi tidak dipakai: `S-8yr_RibJ4` (speculative decoding, Efficient NLP) lolos verifikasi tetapi sudah dipakai M26 (pemilik speculative decoding); cukup ditautkan.

## 13. Referensi

**Paper**
- Kwon, W., Li, Z., Zhuang, S., Sheng, Y., Zheng, L., Yu, C. H., Gonzalez, J. E., Zhang, H., Stoica, I. (2023). *Efficient Memory Management for Large Language Model Serving with PagedAttention.* SOSP '23, DOI 10.1145/3600006.3613165. https://arxiv.org/abs/2309.06180 [dicek] (isi HTML juga dibuka: https://arxiv.org/html/2309.06180 [dicek])
- Yu, G.-I., Jeong, J. S., Kim, G.-W., Kim, S., Chun, B.-G. (2022). *Orca: A Distributed Serving System for Transformer-Based Generative Models.* OSDI '22. https://www.usenix.org/conference/osdi22/presentation/yu [dicek]
- Leviathan, Y., Kalman, M., Matias, Y. (2022). *Fast Inference from Transformers via Speculative Decoding.* https://arxiv.org/abs/2211.17192 [dicek]
- Chen, C., Borgeaud, S., Irving, G., Lespiau, J.-B., Sifre, L., Jumper, J. (2023). *Accelerating Large Language Model Decoding with Speculative Sampling.* https://arxiv.org/abs/2302.01318 [dicek]
- Agrawal, A., dkk. (2024). *Taming Throughput-Latency Tradeoff in LLM Inference with Sarathi-Serve.* OSDI '24 (menurut README resmi https://raw.githubusercontent.com/microsoft/sarathi-serve/main/README.md [dicek]). https://arxiv.org/abs/2403.02310 [dicek]
- Zhong, Y., dkk. (2024). *DistServe: Disaggregating Prefill and Decoding for Goodput-optimized Large Language Model Serving.* OSDI 2024. https://arxiv.org/abs/2401.09670 [dicek]
- Patel, P., dkk. (2023). *Splitwise: Efficient generative LLM inference using phase splitting.* https://arxiv.org/abs/2311.18677 [dicek]
- Qin, R., dkk. (2024; v5 2026-10-08). *Mooncake: A KVCache-centric Disaggregated Architecture for LLM Serving.* https://arxiv.org/abs/2407.00079 [dicek]
- Zheng, L., dkk. (2023). *SGLang: Efficient Execution of Structured Language Model Programs.* https://arxiv.org/abs/2312.07104 [dicek]
- Li, Y., Wei, F., Zhang, C., Zhang, H. (2025). *EAGLE-3: Scaling up Inference Acceleration of Large Language Models via Training-Time Test.* https://arxiv.org/abs/2503.01840 [dicek]

**Dokumentasi mesin & API**
- llama.cpp server README: https://raw.githubusercontent.com/ggml-org/llama.cpp/master/tools/server/README.md [dicek]; rilis v1.2.0: https://github.com/ggml-org/llama.cpp/releases/tag/v1.2.0 [dicek]; aset build b13683: https://github.com/ggml-org/llama.cpp/releases/expanded_assets/b13683 [dicek]
- vLLM: speculative decoding https://docs.vllm.ai/en/latest/features/speculative_decoding/ [dicek]; prefix caching https://docs.vllm.ai/en/latest/design/prefix_caching/ [dicek]; metrik https://docs.vllm.ai/en/latest/usage/metrics/ [dicek]; engine args https://docs.vllm.ai/en/latest/configuration/engine_args/ [dicek]; quickstart https://docs.vllm.ai/en/latest/getting_started/quickstart/ [dicek]; kuantisasi https://docs.vllm.ai/en/latest/features/quantization/ [dicek]
- SGLang: https://docs.sglang.io/basic_usage/send_request.html [dicek]; README https://raw.githubusercontent.com/sgl-project/sglang/main/README.md [dicek]
- TokenSpeed README: https://raw.githubusercontent.com/lightseekorg/tokenspeed/main/README.md [dicek]
- TGI README (maintenance mode): https://raw.githubusercontent.com/huggingface/text-generation-inference/main/README.md [dicek]
- Ollama FAQ: https://docs.ollama.com/faq [dicek]
- ONNX Runtime GenAI README: https://raw.githubusercontent.com/microsoft/onnxruntime-genai/main/README.md [dicek]; OpenVINO GenAI README: https://raw.githubusercontent.com/openvinotoolkit/openvino.genai/master/README.md [dicek]
- FastAPI release notes: https://raw.githubusercontent.com/fastapi/fastapi/master/docs/en/docs/release-notes.md [dicek]; tutorial SSE: https://raw.githubusercontent.com/fastapi/fastapi/master/docs/en/docs/tutorial/server-sent-events.md [dicek]
- OpenAI streaming guide: https://developers.openai.com/api/docs/guides/streaming-responses [dicek]; referensi Chat Completions (`stream_options`): https://developers.openai.com/api/reference/resources/chat/subresources/completions/methods/create [dicek]
- Anthropic streaming: https://platform.claude.com/docs/en/build-with-claude/streaming [dicek]
- OpenTelemetry GenAI: https://raw.githubusercontent.com/open-telemetry/semantic-conventions-genai/main/docs/gen-ai/server-inference.md [dicek], …/client-inference.md [dicek]
- MLPerf Inference rules: https://raw.githubusercontent.com/mlcommons/inference_policies/master/inference_rules.adoc [dicek]

**Perangkat keras, harga, angka industri**
- NVIDIA: https://www.nvidia.com/en-us/data-center/h100/ [dicek], https://www.nvidia.com/en-us/data-center/h200/ [dicek], https://www.nvidia.com/en-us/data-center/dgx-b200/ [dicek], https://www.nvidia.com/en-us/data-center/hgx/ [dicek], https://www.nvidia.com/en-us/data-center/vera-rubin-nvl72/ [dicek]
- AMD MI355X: https://www.amd.com/en/products/accelerators/instinct/mi350/mi355x.html [dicek]; Apple: https://www.apple.com/macbook-pro/specs/ [dicek]
- Harga GPU: https://modal.com/pricing [dicek], https://lambda.ai/pricing [dicek], https://www.runpod.io/pricing [dicek]; harga API: https://api-docs.deepseek.com/quick_start/pricing [dicek]
- LMSYS: https://lmsys.org/blog/2025-05-05-large-scale-ep/ [dicek], https://lmsys.org/blog/2025-06-16-gb200-part-1/ [dicek]
- Kartu model: https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash [dicek], https://huggingface.co/zai-org/GLM-5.4 [dicek], https://huggingface.co/MiniMaxAI/MiniMax-M3 [dicek], https://huggingface.co/moonshotai/Kimi-K3 [dicek], https://huggingface.co/Qwen/Qwen3.8-2.4T-A95B [dicek]
- Versi paket: https://pypi.org/pypi/vllm/json (dan paket lain di sidecar) [dicek]; npm registry [dicek]

**Kursus untuk pembaca yang ingin lebih dalam**
- `skyzh/tiny-llm`: "a hands-on course for systems engineers who want to understand LLM inference end to end" (memuat Qwen3, token → logit → generasi). https://github.com/skyzh/tiny-llm [dicek README]
- Stanford CS336 Lecture 10: Inference (video `EfM546A79aM`, tautan saja).

**Cara membaca paper terpenting**
- *PagedAttention (2309.06180).* Baca §2–3 dulu (Gambar 2 tentang pemborosan memori dan tiga jenis fragmentasi), lalu §4.1–4.4 (block table, copy-on-write, berbagi awalan), lalu §4.5 (preemption: swap vs recompute). Evaluasi §6 cukup dibaca dari grafik "normalized latency vs request rate": kurva yang naik lebih lambat berarti sistem bertahan pada beban lebih tinggi. Abaikan dulu detail kernel CUDA §5.
- *Orca (OSDI '22).* Fokus pada dua ide: iteration-level scheduling (mengapa request-level membuat permintaan menunggu) dan selective batching (mengapa attention tidak bisa langsung di-batch saat panjang urutan berbeda, sementara operasi lain bisa). Angka 36,9× diukur terhadap FasterTransformer pada GPT-3 175B; jangan dibawa ke konteks lain.
- *Sarathi-Serve dan DistServe (dibaca berpasangan).* Keduanya mulai dari observasi yang sama (prefill compute-bound, decode memory-bound, keduanya saling ganggu), lalu memilih solusi berlawanan: Sarathi mencampur dengan potongan prefill di GPU yang sama, DistServe memisahkan ke GPU berbeda. Baca definisi goodput di DistServe. Ini ukuran yang dipakai di halaman.
- *Speculative decoding (2211.17192).* Bukti kesetaraan distribusinya milik M26. Untuk M39 cukup bagian yang menjelaskan mengapa verifikasi k token paralel "hampir gratis" saat decode memory-bound. Argumen itu tidak berlaku lagi saat GPU sudah compute-bound oleh batch besar.

## 14. Glosarium modul

Istilah milik M39 (`meta.terms`, ditulis persis):
- **TTFT**: time to first token. Selang dari permintaan dikirim sampai token pertama diterima; memuat antrean, jaringan, dan prefill token yang belum ter-cache.
- **TPOT**: time per output token. Rata-rata jeda antar token sesudah token pertama, \((t_{\text{terakhir}} - t_{\text{pertama}})/(n-1)\); ditentukan fase decode.
- **Throughput**: jumlah token (atau permintaan) yang diselesaikan per detik oleh sistem. Selalu sebutkan apakah per pengguna, per GPU, atau agregat, dan pada konkurensi berapa.
- **Continuous batching**: penjadwalan tingkat iterasi. Urutan yang selesai langsung keluar dari batch dan slotnya diisi permintaan antre pada iterasi berikutnya (Orca, 2022); disebut juga dynamic/in-flight batching.
- **PagedAttention**: pengelolaan KV cache dalam blok berukuran tetap yang dipetakan lewat block table, seperti halaman memori virtual; menghilangkan fragmentasi eksternal dan memungkinkan berbagi blok (vLLM, 2023).
- **Prefix caching**: memakai ulang KV cache awalan yang identik antar permintaan, sehingga prefill hanya untuk bagian baru. Dasar "prompt caching" di API vendor (istilah milik M27).
- **Mesin inferensi**: perangkat lunak yang memuat bobot, menjadwalkan permintaan (batching, KV, cache), menjalankan kernel, dan membuka API; contoh vLLM, SGLang, llama.cpp.
- **Streaming**: mengirim token ke klien segera setelah dibuat (umumnya lewat Server-Sent Events), sehingga pengguna mulai membaca sebelum jawaban selesai.
- **Autoscaling**: menambah/mengurangi replika otomatis mengikuti beban. Untuk LLM idealnya dipicu antrean, pemakaian KV, atau TTFT p95, bukan CPU.
- **Cold start**: jeda sampai replika baru siap melayani (alokasi mesin, muat bobot, inisialisasi, warm-up); bisa detik sampai menit untuk model besar.
- **SLO**: service level objective. Target terukur untuk layanan, biasanya berbentuk persentil (mis. TTFT p95 ≤ 1 dtk, TPOT p95 ≤ 50 ms).
- **Persentil latensi**: nilai yang tidak dilampaui oleh p% permintaan (p50, p95, p99). Menggambarkan ekor distribusi yang disembunyikan rata-rata.
- **Utilisasi**: porsi waktu (atau kapasitas) sumber daya benar-benar terpakai. Pada biaya per token ia muncul di penyebut; pada antrean, utilisasi mendekati 100% membuat waktu tunggu meledak.

Istilah tambahan (tidak dimiliki modul lain menurut `OWNERSHIP.md`):
- **Fase decode**: tahap inferensi yang menghasilkan satu token per urutan per langkah, dibatasi pembacaan memori. Pasangannya, fase prefill, ada di istilah "Prefill" milik M22.
- **ITL (inter-token latency)**: jeda individual antara dua token berurutan; TPOT adalah rata-ratanya.
- **Latensi end-to-end**: dari permintaan dikirim sampai token terakhir; ≈ TTFT + (n − 1)·TPOT.
- **Batch statis**: batching tingkat permintaan; batch berjalan sampai semua anggotanya selesai.
- **Chunked prefill**: memotong prefill panjang menjadi potongan yang dicampur dengan decode agar decode lain tidak tersendat (Sarathi-Serve).
- **Disaggregated serving**: prefill dan decode dijalankan di GPU/mesin berbeda, dengan KV dikirim antar keduanya (DistServe, Splitwise, Mooncake).
- **Goodput**: laju permintaan yang memenuhi SLO TTFT dan TPOT sekaligus.
- **Head-of-line blocking**: permintaan pendek tertahan di belakang permintaan panjang (gejala batch statis).
- **Block table**: tabel per urutan yang memetakan blok KV logis ke blok fisik.
- **Copy-on-write (blok KV)**: blok bersama baru disalin ketika salah satu pemakai perlu menulis ke dalamnya.
- **Preemption**: mengeluarkan sementara permintaan yang berjalan saat KV habis; dipulihkan dengan swap ke CPU atau recompute.
- **Fragmentasi internal / eksternal**: ruang terbuang di dalam alokasi (dipesan tapi tak terpakai) / celah bebas di antara alokasi yang terlalu kecil untuk dipakai.
- **Intensitas aritmetika**: FLOP per byte yang dibaca dari memori; dibandingkan dengan *ridge point* perangkat (FLOP/dtk ÷ byte/dtk) untuk menentukan memory-bound atau compute-bound.
- **Server-Sent Events (SSE)**: format HTTP `text/event-stream` berisi blok `data:` (opsional `event:`, `id:`, `retry:`) dipisah baris kosong.
- **Rate limit (batas laju)**: batas permintaan/token per satuan waktu; pelanggaran dijawab HTTP 429 dan biasanya header `Retry-After`.
- **Backpressure**: menolak atau menahan permintaan baru saat antrean penuh, agar sistem tidak runtuh.
- **Hukum Little**: rata-rata item dalam sistem = laju kedatangan × waktu rata-rata di sistem (\(L = \lambda W\)).
- **Erlang C**: rumus peluang harus menunggu pada antrean M/M/c; dipakai memperkirakan jumlah replika untuk target persentil tunggu.
- **Load balancer**: komponen yang membagi permintaan ke replika (round-robin, least-load, atau prefix-aware). Bukan "router" MoE (istilah milik M19).
- **Replika**: satu salinan mesin inferensi beserta GPU-nya yang melayani permintaan secara independen.
- **Health check**: pemeriksaan berkala (mis. `GET /health`) agar load balancer berhenti mengirim ke replika yang mati atau belum siap.
- **Cache salt**: nilai tambahan dalam hash prefix cache untuk memisahkan cache antar tenant (vLLM).
- **RadixAttention**: prefix caching SGLang berbasis radix tree token.

## 15. Catatan ketidakpastian & koreksi

**Belum terverifikasi / sengaja tidak ditulis sebagai fakta:**
1. **Lebar pita Rubin per GPU.** Halaman HGX NVIDIA (24 Des 2026) memuat "HGX Rubin NVL8: 2 TB HBM4 | 130 TB/s" (total 8 GPU, ≈ 16,25 TB/s per GPU bila dibagi rata) dan, di tabel lain, "288 GB HBM4 | 22 TB/s". Laporan pers (TweakTown, ServeTheHome; sekunder) menyebut revisi ke 19,2 TB/s. Halaman Vera Rubin NVL72 yang terbaca menampilkan "12 PB HBM4 | 800 PB/s" untuk konfigurasi yang konteksnya tidak tertangkap. **Jangan dipakai di lab**; cukup jadi contoh "spesifikasi pra-rilis berubah".
2. **Persentil batas MLPerf.** Tabel TTFT/TPOT di §5.1 dibaca dari `inference_rules.adoc`, tetapi persentil yang dipakai (mis. p99) tidak dicek. Halaman cukup menulis "batas latensi".
3. **Format kuantisasi vLLM.** Halaman kuantisasi vLLM terbaru menyebut AWQ, GPTQ, FP8, INT8, INT4, MXFP4, NVFP4, Quark, compressed-tensors, dan Marlin. GGUF dan TorchAO (disebut pramuka S3) **tidak** muncul di grep halaman itu, jadi tidak dicantumkan di sidecar.
4. **Klaim pramuka S3 yang tidak dibuka ulang**: vLLM "API kompatibel OpenAI + Anthropic Messages API + gRPC"; lm-format-enforcer "dihapus dari vLLM v0.35.0"; versi LM Studio 0.4.32; ExLlamaV3 hanya CUDA/ROCm; LiteRT 2.5.0; `torch.compile` Windows CPU "unstable". Ditulis dengan label "S3, belum dibuka ulang" atau dihilangkan.
5. **Format streaming Gemini** tidak bisa dibaca (dokumentasi dirender JavaScript); tidak dicantumkan.
6. **Tanggal rilis** `include_obfuscation` (OpenAI) dan Resumable Messages (Anthropic) tidak dicek.
7. **TokenSpeed**: tidak ada rilis PyPI (pemasangan lewat nightly wheel). Versi tidak bisa dicatat, dan angka kinerjanya adalah klaim vendor/yayasan.
8. **Pemetaan bandwidth Apple** 307/460 GB/s ke chip M5 Pro/M5 Max tertentu tidak dicek; hanya 153 GB/s (M5 16 GB) dan 614 GB/s (M5 Max 40-core GPU) yang eksplisit.
9. **Pengukuran lokal berderau.** Mesin dipakai bersama agent riset lain; TPOT transformers B = 1 berkisar 30–48 ms antar-run. Builder wajib mengulang dan melaporkan median. Bila angka skrip builder berbeda dari catatan ini, angka skrip yang dipakai dan selisihnya dicatat (FACTS §6).
10. **Model waktu iterasi simulator** (8 + 0,1·n + 0,03·prefill ms) adalah asumsi ilustratif, bukan hasil ukur. Halaman wajib memberi label.
11. **Harga DeepSeek "peak/off-peak"**: jam berlakunya tidak tercatat. API Together AI tidak bisa dibaca dengan rapi, sehingga tidak dipakai.
12. **Lisensi aset uji**: `ggml-org/models` tidak punya field lisensi. `stories260K.gguf` berasal dari `karpathy/tinyllamas` (MIT), dan dipakai hanya untuk pengukuran, bukan aset yang dikirim. `ggml-org/Qwen3-0.6B-GGUF` berlisensi Apache-2.0.
13. **GitHub API** membatasi laju (HTTP 403) di tengah riset; versi llama.cpp diambil dari feed Atom dan halaman rilis. Metadata repo `microsoft/onnxruntime-genai` dari API (16 bintang) tampak janggal dan tidak dipakai; versi diambil dari PyPI dan nama aset rilis.
14. **Dokumen vLLM "latest"** dibangun dari cabang utama. Nama metrik, metode spekulatif, dan default argumen yang dikutip bisa sedikit lebih baru dari rilis 0.35.0. Halaman wajib menulis "dokumentasi vLLM (latest, 24 Des 2026)", bukan "vLLM 0.35.0", untuk detail tersebut.
15. **Belum dicek ulang oleh verifikator (24 Des 2026)**: angka Orca 36,9× (halaman dan PDF USENIX tidak terbaca alat; peneliti menandainya [dicek]); tanggal v5 Mooncake (2026-10-08) dan v1 EAGLE-3 (2025-03-03); harga kontrak klaster Lambda serta harga H100 PCIe/NVL RunPod. Nilainya tidak diubah, tetapi jangan dijadikan vektor uji.

**Koreksi terhadap spesifikasi, FACTS, dan pramuka:**
1. **Pramuka S3 §5.1**: "llama.cpp build b13666 (2026-12-23)". Per 24 Des 2026 rilis terbaru yang sudah terbit adalah b13683 (commit dan rilis 2026-12-24 UTC; tag b13685 sudah ada tetapi belum punya halaman rilis/biner saat diverifikasi), dan llama.cpp kini juga merilis versi bernomor (**v1.2.0**, 2026-12-16). Port default llama-server kini **9931**, bukan 8080 seperti di contoh lama dan contoh Docker README.
2. **Pramuka S3 §5.1** menyebut speculative vLLM "(n-gram, suffix, EAGLE, DFlash)". Dokumen terbaru mencantumkan EAGLE, MTP, Draft model, N-gram, Suffix decoding, Dynamic Speculative Decoding, Adaptive Verification. DFlash muncul sebagai "DFlash query layouts" dan sebagai `--spec-type draft-dflash` di llama.cpp. Ini juga menjawab butir terbuka R26 §15 no. 11.
3. **Pramuka S3 §5.1** "SGLang 1.0.1 (2026-12-19)": tanggal itu adalah unggahan PyPI; tag GitHub v1.0.1 diterbitkan 2026-12-22. Keduanya benar dalam konteksnya.
4. **Spesifikasi M39, kartu `fastapi.responses.StreamingResponse`**: tetap benar, tetapi sejak FastAPI 0.135.0 ada `fastapi.sse.EventSourceResponse` (keep-alive dan header SSE otomatis). Disarankan builder menyebutnya sebagai alternatif di kartu, tanpa mengganti kartu wajib.
5. **Tutorial lama vLLM** (bukan spesifikasi): default `gpu_memory_utilization` kini 1,0 (KV extensible) atau 0,92, bukan 0,9.
6. **FACTS §2** ("Mesin inferensi yang bisa dicoba di mesin ini: llama.cpp (binary), Ollama, ONNX Runtime GenAI, OpenVINO GenAI") **dikonfirmasi** untuk llama.cpp (dijalankan) dan untuk keberadaan wheel `win_amd64` ONNX Runtime GenAI 0.20.0 dan OpenVINO GenAI 2026.5.1. Ollama v0.40.25 punya aset `ollama-windows-amd64.zip` tetapi tidak dijalankan.
7. **Konvensi metrik OpenTelemetry GenAI**: tutorial lama memakai `gen_ai.client.token.usage` dan `gen_ai.client.operation.duration`. Dokumen di repo baru memakai `gen_ai.client.inference.*`. Halaman memakai nama baru dengan status "Development".

**Koreksi dari build dan review M39 (26 Des 2026).**
- Pengukuran ulang llama-server b13683 + Qwen3-0.6B Q4_0 (`mesin_cpu_contoh.py`) 25–35% lebih cepat dari §5.4 karena mesin lebih sepi: TTFT 0,315/3,080/15,585 detik vs 0,42/4,09/20,92; panggilan ulang 0,040/0,043/0,072 detik; jawaban pertama dengan thinking 5,38 vs 6,71 detik; agregat `-np 4` 66,9/83,4/127,2 vs 51,1/63,0/95,9 token/detik; cold start 1,65 vs 2,21 detik. Semua hitungan token identik (726 prefill + 68 cache, 340 token thinking, 3.097/3.098 dari cache). Halaman menulis angka CPU sebagai rentang dan memakai pengukuran riset sebagai tabel acuan bertanggal.
- `benchmark_latensi.py` (SmolLM2-135M fp32, median 3 ulangan): B=1 37,0 token/detik dengan TPOT 27,0 ms (riset 32,6 dan 30,6 ms); B=16 264,6 token/detik dengan TPOT 60,5 ms (riset 269,9 dan 59,3); TTFT L=1024 1,82 detik (riset 2,11). Selisihnya derau beban.
- Rancangan `serve.py` §11 (`create_app(model, tokenizer, *, cfg=None, max_queue=8, max_tokens_cap=256)`) berbeda dari stub. Signature stub `create_app(model, tokenizer=None, max_batch=8)` dipertahankan karena dipakai M46; `max_queue`, `max_tokens_cap`, dan sampling pindah ke `app.state.engine.cfg` (`ServeConfig`). Riset menyebut `generate.SamplingConfig`, padahal kelas itu tidak ada; `serve.py` memakai `process_logits` + `pick`.
- Vektor "gagal sebelum terdeteksi ≈ λ/N·T = 25" (§7.4) adalah batas atas: replika mati tepat sesudah satu health check. Simulasi memberi 22–27 bila mati tepat di kelipatan 5 detik dan 23 bila mati di t = 20,66. Halaman menulis "paling banyak".
- FastAPI 0.168.4: dengan `from __future__ import annotations` dan `Request` diimpor di dalam fungsi, parameter `req` dibaca sebagai query sehingga hasilnya HTTP 422. Impor itu dihapus dari `serve.py`.
- Flag vLLM tambahan dicek di Engine Arguments (latest, 26 Des 2026): `--max-num-batched-tokens`, `--block-size`, `--enable-chunked-prefill`/`--disable-chunked-prefill`, `--scheduling-policy` (fcfs|priority, default fcfs). Dokumentasi uvicorn: `https://uvicorn.dev/settings/` (www.uvicorn.org gagal diambil). Baris llm-d di sidecar bersumber "GitHub llm-d/llm-d" tanpa URL, jadi tampil sebagai teks.
- Batching multi-LoRA (S-LoRA dan sejenisnya) tidak dibahas, karena riset tidak memuat sumber terverifikasi; halaman hanya menyebut ID adapter LoRA di hash prefix cache vLLM. Kalimat janji di M23 diluruskan orchestrator.
- Review (229 fakta, 0 salah): angka di prosa diselaraskan dengan keluaran yang ditempel di halaman (TTFT prototipe 1,8 ms / 172,6 ms; SmolLM2 21–37 token/detik; TPOT 14–16 ms dan 27–48 ms dari dua pengukuran), label klaim resmi untuk harga GPT-6 Luna, dan penjaga `sys.stdout.reconfigure(encoding='utf-8')` di tiga skrip (sebelumnya UnicodeEncodeError cp1252 bila stdout berupa pipa).

### Log verifikasi (24 December 2026)

Verifikator independen. Lint awal `ok: true` (0 error). Cakupan terhadap spesifikasi lengkap: 5 lab dengan algoritma dan ≥ 3 vektor uji, G1–G6, 3 kartu fungsi, 13 istilah milik modul, 7 deliverable riset, 4 penurunan wajib, 4 miskonsepsi wajib, dan 2 berkas `project/`. Cek numerik ulang di Python memakai implementasi independen dari pseudo-code catatan ini (`.work/scratch/verifikasi-M39/check_numbers.py` dan `check_kv.py`, tanpa mengimpor `sims.py`). Semua vektor uji waterfall, roofline, biaya, impas, Erlang C, simulator continuous batching (6 baris, kasus tepi, 8 permintaan pertama), simulator KV (4 mode, langkah selesai per id, snapshot t = 20), G2, dan G5 cocok persis, kecuali dua pembulatan yang dikoreksi di tabel ini. Jadi pseudo-code §7.2 dan §7.3 cukup untuk membangun ulang lab dengan angka yang sama.

| Klaim | Verdict | Sumber | Perubahan |
|---|---|---|---|
| vLLM 0.35.0 (2026-12-08), wheel hanya manylinux x86_64/aarch64 | benar | pypi.org/pypi/vllm/json | — |
| SGLang 1.0.1 (PyPI 2026-12-19), wheel manylinux_2_34 | benar | pypi.org/pypi/sglang/json | — |
| FastAPI 0.168.4 (2026-12-21); 0.134.0 (2026-02-27), 0.135.0 (2026-03-01), 0.142.0 (2026-09-29), 0.143.0 (2026-10-08) | benar | waktu unggah PyPI | — |
| Signature `fastapi.FastAPI`: "semua keyword-only, 40 parameter" | **salah**: 39 parameter keyword-only (daftar nama di catatan sudah benar) | `inspect.signature`, fastapi 0.168.4 terpasang | §4.4: 40 → 39 |
| Signature `StreamingResponse` (starlette 1.11.2); `fastapi.sse.EventSourceResponse` subkelas `StreamingResponse`, komentar `: ping` tiap 15 dtk | benar | introspeksi (`_PING_INTERVAL = 15.0`) | — |
| uvicorn 0.58.0 `run(app, *, host='127.0.0.1', port=8000, …)` | benar | introspeksi | — |
| Default llama-server b13683: port 9931, `-np` −1, `-b` 2048, `-ub` 512, `--cache-ram` 8192, `--spec-draft-n-max` 3, `--sse-ping-interval` 30, `-to` 3600, `--draft-max` dihapus | benar | `llama-server.exe --help` (biner scratch b13683) + README tools/server | — |
| b13683 bertanggal 2026-12-23 | **salah**: commit d5805a310 2026-12-24T04:21Z, rilis terbit 2026-12-24T05:27Z | GitHub API releases | §4.4, §6, §15 (koreksi 1 dan fakta lintas modul), sidecar → 2026-12-24 |
| "build terbaru b13685" | **tidak tepat**: tag b13685 ada, tetapi belum punya rilis/biner (API 404); rilis terbaru yang terbit = b13683; tag b13684 tidak ada | GitHub API refs/tags dan releases | §6 dan §15 dirumuskan ulang |
| v1.2.0 terbit 2026-12-16; aset `llama-b13683-bin-win-cpu-x64.zip` 27.768.909 byte | benar | GitHub API | — |
| PagedAttention: 2–4× throughput; hanya 20,4%–38,2% memori KV terpakai untuk token | benar | arXiv abs + html 2309.06180 | — |
| Sarathi-Serve 2,6× (Mistral-7B, satu A100) dan hingga 3,7× (Yi-34B, dua A100) | benar | arXiv 2403.02310 | — |
| DistServe 7,4× permintaan atau SLO 12,6× lebih ketat | benar | arXiv 2401.09670 | — |
| Splitwise 1,4× throughput dengan biaya 20% lebih rendah | benar | arXiv 2311.18677 | — |
| Mooncake "handle 75% more requests"; ada versi v5 | benar (tanggal v5 2026-10-08 tidak dicek ulang) | arXiv 2407.00079 | §15 butir 15 |
| SGLang hingga 6,4×; EAGLE-3 hingga 6,5× dan 1,38× throughput pada batch 64 di SGLang; penulis Li, Wei, Zhang, Zhang | benar (tanggal v1 2025-03-03 tidak dicek ulang) | arXiv 2312.07104, 2503.01840 | §15 butir 15 |
| Leviathan 2–3× pada T5-XXL; Chen 2–2,5× pada Chinchilla 70B | benar | arXiv 2211.17192, 2302.01318 | — |
| Orca 36,9× vs FasterTransformer (GPT-3 175B) | tidak bisa dibuka ulang (halaman dan PDF USENIX tidak terbaca alat) | — | dibiarkan (peneliti menandai [dicek]); §15 butir 15 |
| H100 SXM 3,35 TB/s; H100 NVL 94 GB / 3,9 TB/s; H200 141 GB / 4,8 TB/s; DGX B200 1.440 GB / 64 TB/s; MI355X 288 GB / 8 TB/s; M5 Max 40-core GPU 614 GB/s; M5 16 GB 153 GB/s | benar | nvidia.com, amd.com, apple.com | — |
| Harga Modal per detik: H100 0,001192; H200 0,001386; B200 0,002081; B300 0,002497 | benar | modal.com/pricing | — |
| Lambda (H100 $4,59; B200 $7,69/$7,89; B300 $9,50) dan RunPod ($4,39; $5,29; $8,99; $9,29) | benar (harga kontrak Lambda dan PCIe/NVL RunPod tidak dicek ulang) | lambda.ai/pricing, runpod.io/pricing | §15 butir 15 |
| LMSYS 2025-05-05: 12 node × 8 H100; 52,3 ribu input dan 22,3 ribu output token/dtk per node; $0,20/1M output | benar | lmsys.org | — |
| LMSYS 2025-06-16: GB200 NVL72 7.583 token/dtk/GPU decode, 2,7× | benar | lmsys.org | — |
| Batas TTFT/TPOT MLPerf (6 baris tabel §5.1) dan definisi TTFT/TPOT | benar | inference_rules.adoc (master) | — |
| Metrik OTel `gen_ai.server.time_to_first_token`, `time_per_output_token`, `request.duration`; status Development | benar | semantic-conventions-genai server-inference.md | — |
| Metrik vLLM `num_preemptions`, `prefix_cache_hits`, `kv_cache_usage_perc`, `inter_token_latency_seconds` | benar | docs.vllm.ai usage/metrics | — |
| vLLM: `sha256` default sejak v0.11 dan peringatan hash non-kriptografis; `--gpu-memory-utilization` 1,0 (KV extensible) atau 0,92 | benar | docs.vllm.ai design/prefix_caching, configuration/engine_args | — |
| Tabel spekulatif vLLM "High gain" vs "Medium gain" (§9) | **kutipan salah**: tertulis "Medium to high gain" (§2.5 sudah benar) | docs.vllm.ai features/speculative_decoding | §9 butir 7 diperbaiki |
| Harga DeepSeek `deepseek-flash` (DeepSeek-V4.1-Flash-1214) dan `deepseek-v4-pro` (DeepSeek-V4-Pro-0813), konteks 1M, keluaran maks 384K | benar | api-docs.deepseek.com/quick_start/pricing | — |
| Kartu DeepSeek-V4: 284B/13B dan 1,6T/49B; 27% FLOP dan 10% KV vs V3.2 pada 1M; "FP4 + FP8 Mixed" | benar | huggingface.co/deepseek-ai/DeepSeek-V4-Flash | — |
| MiniMax-M3 ±428B/±23B, konteks 1M, "9× prefill and 15× decode"; GLM-5.4, Kimi K3, dan Qwen3.8 menyebut TokenSpeed; kutipan Qwen3.8 ("compatible with vLLM, SGLang, TokenSpeed", "dedicated serving engines") | benar | kartu model HF (README) | — |
| TokenSpeed: lisensi MIT, LightSeek Foundation (nirlaba), repo dibuat 2026-05-06, PyTorch Ecosystem 2026/08, 580 TPS (2026/05), 331 token/dtk/GPU (2026/11) | benar | GitHub API + README | — |
| TGI diarsipkan; rilis terakhir v3.3.7 (2025-12-19); push terakhir 2026-03-21 | benar | GitHub API | — |
| Ollama v0.40.25 (2026-12-19, aset `ollama-windows-amd64.zip`); konteks default 4096; model dimuat 5 menit | benar | GitHub API + docs.ollama.com/faq | — |
| onnxruntime-genai 0.20.0, openvino-genai 2026.5.1, executorch 1.6.0, lmdeploy 0.18.0 (semua punya wheel win_amd64); TensorRT-LLM 1.3.0; Dynamo 1.8.0; llm-d v1.1.0; LMCache v0.5.9; npm web-llm 0.2.89, transformers 4.3.2, wllama 4.1.0, onnxruntime-web 1.31.1 | benar | PyPI, npm, GitHub API | — |
| OpenAI `stream_options.include_obfuscation` ("normalize payload sizes as a mitigation to certain side-channel attacks") | benar | referensi Chat Completions | — |
| Anthropic: urutan event (`message_delta` satu atau lebih), bagian "Claude 4.5 and earlier", Resumable Messages | benar | platform.claude.com streaming | — |
| Harga Claude Opus 5.6 $4/$20 dan Sonnet 5.6 $2/$10 | benar (baca cache 0,05× = $0,20 dan $0,10; baris $8/$40 di halaman harga adalah tabel fast mode) | platform.claude.com pricing + FACTS-RISET | — |
| GPT-6 Luna $0,10/$0,50 | konsisten dengan FACTS §4 (tidak diriset ulang, sesuai brief); model tercantum di halaman harga OpenAI | FACTS.md, developers.openai.com pricing | — |
| 5 ID video (4 dipakai + `S-8yr_RibJ4`) | benar: judul, kanal, durasi, tanggal cocok; `EfM546A79aM` embeddable false | `node tools/yt-verify.mjs` | — |
| Erlang C contoh N = 4: "C ≈ 1·10⁻⁶" | tidak presisi: C = 5,5·10⁻⁷ (kesimpulan p95 tunggu 0 tetap) | hitung ulang Python | §2.9, §7.4, sidecar |
| Roofline B = 256: 10.312 token/dtk | pembulatan: 256 ÷ 24,827 ms = 10.311,48 → 10.311 | hitung ulang Python | §2.2 |

### Fakta lintas modul
- llama.cpp build b13683 (dirilis 2026-12-24) menyediakan biner Windows CPU `llama-b13683-bin-win-cpu-x64.zip` (27.768.909 byte); `llama-server --version` = "1.2.0-dev (build 13683, commit d5805a310)"; rilis bernomor v1.2.0 terbit 2026-12-16; per 24 Des 2026 tag b13685 sudah ada tetapi belum dirilis — GitHub releases + dijalankan [mesin], 2026-12-24
- llama-server b13683: port default 9931, host default 127.0.0.1, `-np` default −1 (auto), continuous batching aktif default, `--cache-ram` default 8192 MiB, `--metrics` mati default, `--sse-ping-interval` 30 dtk, opsi `--draft-max` dihapus (ganti `--spec-draft-n-max`, default 3) — `llama-server --help` + README tools/server, 2026-12-24
- Pengukuran CPU (i7-12700H, 4 thread, llama-server b13683, Qwen3-0.6B Q4_0 428.970.080 B, greedy): TTFT 0,42 / 4,09 / 20,92 dtk untuk prompt 90 / 794 / 3.098 token (prefill 209 / 178 / 111 token/dtk), TPOT 16,4 / 27,7 / 67,2 ms; prompt diulang TTFT 0,02–0,09 dtk; thinking on: jawaban pertama 6,71 dtk setelah 340 token thinking — dijalankan [mesin], 2026-12-24
- RAM mesin pembuat kursus: 8 × 2 GB Samsung LPDDR5 (SMBIOS type 35), dikonfigurasi 4.800 MT/s, bus 128-bit → 76,8 GB/s teoretis — `Win32_PhysicalMemory` + hitung [mesin], 2026-12-24
- vLLM 0.35.0 (2026-12-08) dan SGLang 1.0.1 (PyPI 2026-12-19) hanya punya wheel manylinux; onnxruntime-genai 0.20.0, openvino-genai 2026.5.1, executorch 1.6.0, lmdeploy 0.18.0 punya wheel win_amd64; TGI diarsipkan (rilis terakhir v3.3.7, 2025-12-19) — PyPI JSON + GitHub, 2026-12-24
- FastAPI 0.168.4 (2026-12-21), Starlette 1.11.2, uvicorn 0.58.0, httpx 0.29.0, sse-starlette 4.0.1 sudah terpasang di venv proyek; SSE bawaan (`fastapi.sse.EventSourceResponse`, ping 15 dtk) sejak FastAPI 0.135.0 (2026-03-01); OpenTelemetry native sejak 0.142.0 (2026-09-29), exporter otomatis opt-in sejak 0.143.0 (2026-10-08) — introspeksi [mesin] + release notes, 2026-12-24
- `fastapi.responses.StreamingResponse` = `starlette.responses.StreamingResponse(content, status_code=200, headers=None, media_type=None, background=None)`; mendengarkan `http.disconnect` dan membatalkan generator async — introspeksi source starlette 1.11.2 [mesin], 2026-12-24
- PagedAttention (SOSP '23, arXiv 2309.06180): sistem lama hanya memakai 20,4%–38,2% memori KV untuk token nyata; vLLM default block size 16; throughput 2–4× FasterTransformer/Orca; OPT-13B 800 KB KV per token — paper, 2026-12-24
- Orca (OSDI '22): iteration-level scheduling + selective batching, 36,9× throughput vs FasterTransformer pada GPT-3 175B — usenix.org, 2026-12-24
- vLLM prefix caching: hash blok = hash(hash induk, token blok, extra hashes termasuk LoRA ID, hash multimodal, cache salt); hanya blok penuh; eviksi LRU; default `sha256` sejak v0.11 — docs.vllm.ai design/prefix_caching, 2026-12-24
- Metrik vLLM: `vllm:time_to_first_token_seconds`, `vllm:inter_token_latency_seconds`, `vllm:request_time_per_output_token_seconds`, `vllm:e2e_request_latency_seconds`, `vllm:num_requests_waiting`, `vllm:kv_cache_usage_perc`, `vllm:prefix_cache_hits`/`_queries`, `vllm:num_preemptions` — docs.vllm.ai usage/metrics, 2026-12-24
- OpenTelemetry GenAI (repo semantic-conventions-genai, status Development): server `gen_ai.server.time_to_first_token`, `gen_ai.server.time_per_output_token`, `gen_ai.server.request.duration`; klien `gen_ai.client.inference.duration`, `.time_to_first_chunk`, `.time_per_output_chunk`, `.usage.input_tokens`/`.output_tokens`/`.reasoning.output_tokens`/`.cache_read.input_tokens` — GitHub docs/gen-ai, 2026-12-24
- MLPerf Inference: batas TTFT/TPOT Llama3.1-8B 2.000/100 ms (Conversational) dan 500/30 ms (Interactive); DeepSeek-R1 2.000/80 dan 1.500/15; GPT-OSS-120B 3.000/80 dan 2.000/20 — inference_rules.adoc master, 2026-12-24
- Harga GPU on-demand 24 Des 2026: H100 SXM Modal $4,29/jam, RunPod $4,39, Lambda $4,59–4,79; B200 Modal $7,49, Lambda $7,69–7,89, RunPod $8,99; B300 Modal $8,99, RunPod $9,29, Lambda $9,50 (naik dibanding Maret 2026) — modal.com, lambda.ai, runpod.io, 2026-12-24
- DeepSeek API `deepseek-flash` (dilayani DeepSeek-V4.1-Flash-1214, konteks 1M, keluaran maks 384K): input $0,30/$0,15 (peak/off-peak), cache hit $0,006/$0,003, output $1,20/$0,60 per 1M token; `deepseek-v4-pro` input $1,32/$0,66, output $3,96/$1,98 — api-docs.deepseek.com, 2026-12-24
- SGLang (LMSYS 2025-05-05): DeepSeek-V3 di 12 node × 8 H100 dengan PD + EP mencapai 52,3 ribu token input/dtk dan 22,3 ribu token output/dtk per node (input 2.000), diklaim $0,20/1M token output; GB200 NVL72 7.583 token/dtk/GPU decode (2,7× H100, LMSYS 2025-06-16) — lmsys.org, 2026-12-24
- Lebar pita memori resmi: H100 SXM 3,35 TB/s (80 GB), H100 NVL 3,9 TB/s, H200 4,8 TB/s (141 GB), DGX B200 64 TB/s total untuk 8 GPU (1.440 GB), MI355X 8 TB/s (288 GB), MacBook Pro M5 Max 40-core GPU 614 GB/s — situs vendor, 2026-12-24
- TokenSpeed: mesin inferensi MIT dari LightSeek Foundation (diumumkan Mei 2026, PyTorch Ecosystem Agustus 2026), disarankan kartu GLM-5.4, Kimi K3, Qwen3.8 bersama vLLM dan SGLang; tanpa rilis PyPI — README GitHub + kartu model HF, 2026-12-24
- Ollama: default `127.0.0.1:11434`, konteks default 4.096 token, model tetap dimuat 5 menit (`keep_alive`) — docs.ollama.com/faq, 2026-12-24
