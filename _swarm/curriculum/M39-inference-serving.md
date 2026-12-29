# M39 — Inference Engine & Serving

```json
{
  "code": "M39",
  "slug": "inference-serving",
  "title": "Inference Engine & Serving",
  "short": "Inference & serving",
  "part": "p8",
  "level": "Menengah–lanjut",
  "minutes": 180,
  "prereq": ["M17", "M26", "M38"],
  "wave": 6,
  "scope": "Menyajikan model ke banyak pengguna: anatomi latensi (TTFT, TPOT), continuous batching, KV cache berhalaman dan prefix caching, speculative decoding di sisi server, mesin inferensi yang aktif, perangkat keras, API streaming, perencanaan kapasitas dan biaya, serta observability.",
  "anchors": ["s-anatomi-latensi", "s-batching", "s-kv-berhalaman", "s-prefix-caching", "s-percepatan-server", "s-mesin-inferensi", "s-perangkat-keras", "s-api-streaming", "s-kapasitas-biaya", "s-observability-serving"],
  "labs": [
    { "id": "lab-waterfall-latensi", "title": "Waterfall Latensi", "kind": ["2D", "kalkulator"] },
    { "id": "lab-continuous-batching", "title": "Simulator Continuous Batching", "kind": ["2D", "simulasi"] },
    { "id": "lab-kv-berhalaman", "title": "Memori KV: Bersambung vs Berhalaman", "kind": ["2D", "simulasi"] },
    { "id": "lab-topologi-serving-3d", "title": "Topologi Serving", "kind": ["3D", "simulasi"] },
    { "id": "lab-self-host-vs-api", "title": "Self-host atau API?", "kind": ["2D", "kalkulator"] }
  ],
  "terms": ["TTFT", "TPOT", "Throughput", "Continuous batching", "PagedAttention", "Prefix caching", "Mesin inferensi", "Streaming", "Autoscaling", "Cold start", "SLO", "Persentil latensi", "Utilisasi", "Fase decode", "ITL", "Latensi end-to-end", "Batch statis", "Chunked prefill", "Disaggregated serving", "Goodput", "Head-of-line blocking", "Block table", "Copy-on-write (blok KV)", "Preemption", "Fragmentasi internal", "Fragmentasi eksternal", "Intensitas aritmetika", "Server-Sent Events", "Rate limit", "Backpressure", "Hukum Little", "Erlang C", "Load balancer", "Replika", "Health check", "Cache salt", "RadixAttention"],
  "fns": ["fastapi.FastAPI", "fastapi.responses.StreamingResponse", "llama-server", "vllm serve", "uvicorn.run", "httpx.stream", "subprocess.Popen", "urllib.request.urlopen"],
  "assets": ["tabel-mesin-inferensi"],
  "project": ["project/llm_mini/serve.py", "project/tests/test_smoke_serve.py"],
  "videos": []
}
```

**Pertanyaan pemandu.** Satu GPU, seribu pengguna, tiap pengguna ingin jawaban mulai mengalir dalam setengah detik. Bagaimana caranya?

## Tujuan belajar
1. Memecah latensi menjadi waktu sampai token pertama dan waktu per token berikutnya, dan menyebut penentu masing-masing.
2. Menjelaskan mengapa inferensi LLM sering dibatasi lebar pita memori, dan apa akibatnya bagi batching.
3. Menjelaskan continuous batching dan pengaruhnya pada throughput dan latensi.
4. Menjelaskan pengelolaan KV cache berhalaman dan prefix caching di sisi server.
5. Menjelaskan percepatan di sisi server: speculative decoding dengan draft model atau draft head, kuantisasi, kompilasi.
6. Memilih mesin inferensi untuk skenario tertentu (server GPU, laptop, perangkat tepi, browser) berdasarkan fitur dan platform.
7. Menulis server streaming minimal yang kompatibel dengan format API umum.
8. Merencanakan kapasitas: throughput, utilisasi, persentil latensi, biaya per juta token.
9. Menyebut metrik yang wajib dipantau.

## Outline
1. `s-anatomi-latensi` Prefill dan decode; TTFT dan TPOT; peran panjang prompt, panjang keluaran, dan token thinking.
2. `s-batching` Dari batch statis ke continuous batching; kompromi throughput–latensi.
3. `s-kv-berhalaman` KV cache berhalaman; fragmentasi; berbagi awalan.
4. `s-prefix-caching` Prefix caching di server dan hubungannya dengan prompt caching di API.
5. `s-percepatan-server` Speculative decoding, kuantisasi, attention efisien, kompilasi.
6. `s-mesin-inferensi` Mesin inferensi yang aktif: untuk apa, platform, fitur kunci, status.
7. `s-perangkat-keras` GPU, lebar pita memori, akselerator khusus, CPU dan perangkat tepi, browser.
8. `s-api-streaming` API gaya chat, streaming peristiwa, pembatalan, batas laju.
9. `s-kapasitas-biaya` Dari token per detik ke jumlah GPU dan biaya per juta token.
10. `s-observability-serving` Metrik: TTFT, TPOT, antrean, token per detik, tingkat error, biaya.

## Penurunan & hitungan wajib
- Latensi total ≈ TTFT + (token keluaran − 1) × TPOT; contoh tiga beban kerja.
- Batas atas token per detik saat decode dari lebar pita memori ÷ byte bobot yang dibaca per token (argumen orde besaran, dilabeli perkiraan).
- Biaya per juta token = harga GPU per jam ÷ (token per detik × 3.600 × utilisasi) × 10⁶.
- Jumlah replika untuk laju permintaan tertentu pada target persentil latensi (perkiraan antrean sederhana).

## Lab interaktif wajib
- **`lab-waterfall-latensi` Waterfall Latensi** (2D, kalkulator). Panjang prompt, porsi yang ter-cache, token thinking, token jawaban, kecepatan prefill dan decode → batang TTFT dan total. *Yang harus disadari:* pengguna merasakan TTFT; prompt panjang dan thinking memperlambatnya walau throughput tinggi.
- **`lab-continuous-batching` Simulator Continuous Batching** (2D, simulasi). Permintaan datang acak dengan panjang berbeda; bandingkan batch statis dan continuous: throughput, latensi rata-rata, persentil 95. Slider laju kedatangan dan ukuran batch maksimum. *Yang harus disadari:* mengisi slot kosong begitu ada yang selesai menaikkan throughput tanpa membuat permintaan pendek menunggu yang panjang.
- **`lab-kv-berhalaman` Memori KV: Bersambung vs Berhalaman** (2D, simulasi). Peta memori GPU: alokasi bersambung memicu fragmentasi; alokasi berhalaman mengisi celah dan memungkinkan awalan dibagi antar permintaan.
- **`lab-topologi-serving-3d` Topologi Serving** (3D, simulasi). Gateway → router → replika mesin → GPU, dengan paket permintaan beranimasi; skenario lonjakan, replika mati, cache hit. Klik komponen untuk tanggung jawab dan mode gagalnya. *Yang harus disadari:* sebagian besar masalah produksi terjadi di sekitar model, bukan di dalamnya.
- **`lab-self-host-vs-api` Self-host atau API?** (2D, kalkulator). Harga sewa GPU, throughput (asumsi yang diberi label, atau angka bersumber), utilisasi → biaya per juta token, dibandingkan harga API (snapshot bertanggal); titik impas terhadap volume.

## Gambar & diagram wajib
- G1 Prefill dan decode pada sumbu waktu.
- G2 Batch statis vs continuous.
- G3 KV cache berhalaman dan berbagi awalan.
- G4 Peta mesin inferensi menurut tempat jalannya.
- G5 Rantai hitung kapasitas dan biaya.
- G6 Dasbor metrik minimum.

## Kode & fungsi wajib
- Kartu fungsi: `meta.fns` (`llama-server` sebagai `kind: 'CLI'`; port default kini 9931, bukan 8080 seperti contoh lama; llama.cpp juga punya rilis bernomor v1.2.0 di samping build harian). Kartu `fastapi.responses.StreamingResponse` menyebut alternatif `fastapi.sse.EventSourceResponse` (FastAPI ≥ 0.135.0, keep-alive dan header SSE otomatis). Default vLLM `gpu_memory_utilization` kini 1,0 dengan KV cache extensible dan 0,92 tanpa itu, bukan 0,9 seperti tutorial lama. Observability memakai nama metrik OpenTelemetry GenAI yang baru (`gen_ai.client.inference.*`, repo `semantic-conventions-genai`, status Development) (R39).
- Proyek benang merah (pemilik): `project/llm_mini/serve.py` (server streaming minimal di atas `generate.py` dengan antrean sederhana dan metrik TTFT/TPOT), `project/tests/test_smoke_serve.py` (server lokal menjawab satu permintaan streaming dengan model mini; < 60 detik).
- Kode pendamping: `code/benchmark_latensi.py` (mengukur TTFT dan TPOT model kecil di CPU; dijalankan), `code/simulasi_batching.py` (dicocokkan dengan lab), `code/mesin_cpu_contoh.py` (satu mesin inferensi yang berjalan di Windows CPU; dijalankan bila terpasang bersih), contoh perintah mesin GPU diberi label `[tidak dijalankan]`.

## Aset nyata & tool eksternal
- `tabel-mesin-inferensi`: tabel mesin inferensi dengan versi, platform, fitur, status.

## Deliverable riset
1. **Tabel mesin inferensi** pada tanggal riset (sidecar): versi, lisensi, platform, fitur kunci (continuous batching, prefix caching, speculative decoding, structured output, format kuantisasi), status pemeliharaan. Titik awal: pramuka S3 §5.1; setiap baris dibuka ulang. Koreksi R39 atas pramuka: daftar metode spekulatif vLLM latest adalah EAGLE, MTP, draft model, n-gram, suffix decoding, dynamic speculative decoding, dan adaptive verification; halaman kuantisasi vLLM latest tidak memuat GGUF maupun TorchAO.
2. Mesin yang bisa dijalankan di mesin pembuat (Windows, CPU) dan cara memasangnya; pengukuran TTFT dan TPOT nyata pada model kecil, dengan kondisi.
3. Algoritma continuous batching dan KV berhalaman dari sumber primer; vektor uji simulator.
4. Format API streaming yang umum dan perbedaannya, dari dokumentasi resmi.
5. Angka throughput dan harga GPU bersumber untuk kalkulator; yang berupa asumsi diberi label.
6. Serving untuk konteks sejuta token dan MoE sangat besar: apa yang ditulis kartu model dan dokumentasi mesin (pramuka S2 §8A).
7. Praktik observability dan konvensi telemetri untuk aplikasi generatif (pramuka S3 §6).

## Paper & sumber kunci
- Kwon dkk. (2023), vLLM dan PagedAttention.
- Yu dkk. (2022), Orca (continuous batching).
- Leviathan dkk. (2022), speculative decoding.
- Dokumentasi mesin inferensi yang aktif.
- Kursus dan tulisan teknis tentang serving LLM untuk insinyur sistem (kandidat di pramuka S3 §2).

## Miskonsepsi wajib dibahas
- "Batch lebih besar selalu lebih baik."
- "Kecepatan model = token per detik." Tanpa TTFT dan persentil, angka itu menyesatkan.
- "Self-host pasti lebih murah."
- "Mesin inferensi populer berjalan di semua sistem operasi."

## Batas cakupan
- KV cache dan attention efisien: M17–M18. Decoding: M26. Kuantisasi: M38. Harga dan pemilihan model: M45. Operasi produk dan evaluasi di CI: M46.
