# M26 — Decoding, Sampling & Structured Output

```json
{
  "code": "M26",
  "slug": "decoding-sampling",
  "title": "Decoding, Sampling & Structured Output",
  "short": "Decoding & sampling",
  "part": "p6",
  "level": "Menengah",
  "minutes": 165,
  "prereq": ["M13"],
  "wave": 5,
  "scope": "Dari logit ke teks: greedy, beam, temperature, top-k, top-p, min-p, penalti pengulangan, constrained decoding untuk keluaran terstruktur, logprobs, speculative decoding, dan kenyataan 2026 bahwa API frontier menyembunyikan hampir semua tombol ini. Semua lab berjalan pada model lokal.",
  "anchors": ["s-dari-logit", "s-greedy-beam", "s-sampling", "s-penalti", "s-structured", "s-logprobs", "s-speculative", "s-api-2026", "s-determinisme"],
  "labs": [
    { "id": "lab-sampling-playground", "title": "Sampling Playground pada Logit Nyata", "kind": ["2D", "aset nyata"] },
    { "id": "lab-pohon-generasi-3d", "title": "Pohon Kemungkinan Lanjutan", "kind": ["3D", "aset nyata"] },
    { "id": "lab-penalti", "title": "Memutus Lingkaran Pengulangan", "kind": ["2D", "aset nyata"] },
    { "id": "lab-constrained", "title": "Decoding Terkekang oleh Automaton", "kind": ["2D", "aset nyata"] },
    { "id": "lab-speculative", "title": "Draft Cepat, Verifikasi Teliti", "kind": ["2D", "aset nyata"] }
  ],
  "terms": ["Greedy decoding", "Top-k sampling", "Top-p sampling", "Min-p sampling", "Penalti pengulangan", "Logit bias", "Stop sequence", "Constrained decoding", "Grammar", "Structured output", "JSON Schema", "Logprobs", "Speculative decoding", "Draft model", "Tingkat penerimaan", "Determinisme generasi"],
  "fns": ["transformers.GenerationMixin.generate", "transformers.GenerationConfig", "transformers.LogitsProcessor", "transformers.TextStreamer", "transformers.LogitsProcessorList", "transformers.TemperatureLogitsWarper", "transformers.TopKLogitsWarper", "transformers.TopPLogitsWarper", "transformers.MinPLogitsWarper", "transformers.RepetitionPenaltyLogitsProcessor", "transformers.GenerationMixin.compute_transition_scores", "xgrammar.TokenizerInfo", "xgrammar.GrammarCompiler", "xgrammar.contrib.hf.LogitsProcessor", "torch.use_deterministic_algorithms"],
  "assets": ["stories260k"],
  "project": ["project/llm_mini/generate.py"],
  "videos": ["v-sampling"]
}
```

**Pertanyaan pemandu.** Model hanya mengeluarkan daftar peluang. Siapa yang memutuskan token mana yang benar-benar ditulis, dan dengan aturan apa?

## Tujuan belajar
1. Menjelaskan bahwa decoding adalah algoritma di luar model yang mengubah distribusi menjadi teks.
2. Menghitung efek temperature, top-k, top-p, dan min-p pada distribusi nyata, dan menjelaskan urutan penerapannya.
3. Menjelaskan greedy dan beam search untuk LLM dan mengapa sampling biasanya lebih disukai untuk teks terbuka.
4. Menjelaskan penalti pengulangan, frekuensi, dan kehadiran, serta logit bias dan stop sequence.
5. Menjelaskan constrained decoding: tata bahasa atau JSON Schema diubah menjadi automaton yang menutup token tidak sah di tiap langkah.
6. Membaca logprobs dan memakainya untuk mengukur keyakinan dan perplexity.
7. Menjelaskan speculative decoding: draft murah mengusulkan beberapa token, model besar memverifikasi sekaligus; keluarannya setara dengan sampling dari model besar.
8. Menjelaskan apa yang masih bisa diatur lewat API frontier pada tanggal riset dan apa yang tidak, serta konsekuensinya.
9. Menjelaskan sumber ketidakdeterministikan dan cara mengendalikannya pada model lokal.

## Outline
1. `s-dari-logit` Logit → probabilitas → pilihan; decoding sebagai kebijakan pemilihan.
2. `s-greedy-beam` Greedy dan beam untuk LLM; degenerasi teks; kapan beam masih dipakai.
3. `s-sampling` Temperature, top-k, top-p, min-p; kombinasi dan urutan; pengaturan umum.
4. `s-penalti` Penalti pengulangan dan kerabatnya; logit bias; stop sequence.
5. `s-structured` Keluaran terstruktur: mode JSON, JSON Schema, tata bahasa; automaton di tingkat token; batas dan jebakan.
6. `s-logprobs` Logprobs: membaca, menjumlah, memakai sebagai sinyal keyakinan (jembatan ke M30).
7. `s-speculative` Speculative decoding: algoritma, syarat kesetaraan, tingkat penerimaan, draft head dan multi-token prediction.
8. `s-api-2026` Tombol yang hilang: parameter sampling dan logprobs di API vendor besar; endpoint keputusan bertipe; apa artinya bagi pengembang.
9. `s-determinisme` Seed, pembulatan, batching, dan mengapa keluaran bisa berbeda walau seed sama.

## Penurunan & hitungan wajib
- Distribusi 8 token melewati temperature, lalu top-k, lalu top-p, dengan angka di tiap langkah dan renormalisasi.
- Min-p: ambang relatif terhadap peluang tertinggi; contoh saat distribusi tajam dan datar.
- Speculative decoding: aturan terima dengan peluang \(\min(1, p/q)\) dan resampling dari sisa; bukti singkat bahwa distribusi akhirnya p; percepatan harapan sebagai fungsi tingkat penerimaan dan panjang draft.
- Jumlah jalur beam lebar b setelah n langkah dibanding pencarian menyeluruh.

## Lab interaktif wajib
- **`lab-sampling-playground` Sampling Playground pada Logit Nyata** (2D, aset nyata). Model 260 ribu parameter berjalan di browser. Slider temperature, top-k, top-p, min-p; batang distribusi sebelum dan sesudah pemotongan; token terpilih; teks yang tumbuh. Tombol seed dan "jalankan lima kali". *Yang harus disadari:* model yang sama menghasilkan teks membosankan, wajar, atau kacau hanya karena aturan pemilihan berubah.
- **`lab-pohon-generasi-3d` Pohon Kemungkinan Lanjutan** (3D, aset nyata). Dari satu prompt, pohon lanjutan beberapa langkah ke depan dengan peluang nyata; jalur greedy, beam, dan satu jalur sampling diberi warna. Klik simpul untuk melanjutkan dari sana. *Yang harus disadari:* tiap jawaban hanyalah satu jalur dari pohon yang sangat besar.
- **`lab-penalti` Memutus Lingkaran Pengulangan** (2D, aset nyata). Prompt yang membuat model berulang-ulang; slider penalti; lihat logit token yang baru dipakai ditekan dan lingkaran putus. *Yang harus disadari:* penalti menolong, tetapi berlebihan merusak kata yang memang harus berulang.
- **`lab-constrained` Decoding Terkekang oleh Automaton** (2D, aset nyata). Pilih kekangan (pilihan tertutup, pola tanggal, struktur sederhana); automaton dan keadaan aktifnya digambar; di tiap langkah token yang tidak sah ditutup lalu sisanya dinormalkan ulang. Sumber peluang: model lokal atau language model eksak Bahasa Mini. *Yang harus disadari:* format dijamin oleh algoritma, bukan oleh kepatuhan model; isi tetap bisa salah.
- **`lab-speculative` Draft Cepat, Verifikasi Teliti** (2D, aset nyata). Draft n-gram (tabel draft bigram `draft_bigram_penuh` di sidecar R26, dari 19.997 token buatan model 260K; bukan aset registri baru) mengusulkan k token; model 260 ribu parameter memverifikasi; token diterima atau ditolak sesuai aturan. Angka acuan R26: α ≈ 0,39–0,41 (greedy) dan 0,28–0,34 (T = 1); token per verifikasi 1,67 / 1,50 untuk k = 4. Readout tingkat penerimaan dan percepatan. *Yang harus disadari:* percepatan bergantung pada seberapa sering draft sejalan dengan model besar, dan hasilnya tetap setara.

## Gambar & diagram wajib
- G1 Pipeline dari logit ke token dengan urutan tiap prosesor.
- G2 Empat pemotongan distribusi berdampingan.
- G3 Automaton kekangan dan mask token.
- G4 Speculative decoding: usul, verifikasi paralel, terima atau tolak.
- G5 Peta tombol: tersedia di model lokal vs di API frontier pada tanggal riset.
- Video kandidat `v-sampling`: satu distribusi melewati temperature, top-k, top-p (60 detik).

## Kode & fungsi wajib
- Kartu fungsi: `meta.fns`. Untuk `generate` jelaskan parameter sampling, `GenerationConfig`, dan streaming. Jebakan transformers v5 (R26): `GenerationConfig()` kosong berisi `None`, bukan `temperature=1.0, top_k=50`; default efektif datang dari `_get_default_generation_params()`, jadi `do_sample=True` saja sudah mengaktifkan top-k 50, dan tanpa `max_new_tokens` panjangnya prompt + 20 token baru (dengan UserWarning). Urutan prosesor transformers berbeda dari llama.cpp (yang menaruh temperature paling akhir), dan urutan itu mengubah hasil. Implementasi lab mengikuti algoritma normatif `LM.sample` (FOUNDATION-SPEC §3.2, R26 §7.0).
- Proyek benang merah (pemilik): `project/llm_mini/generate.py` (prosesor logit: temperature, top-k, top-p, min-p, penalti; kekangan lewat automaton sederhana; speculative decoding dengan uji kesetaraan distribusi; dijalankan).
- Kode pendamping: `code/sampling_dari_nol.py` (hasil sama dengan `transformers` pada logit yang sama; dijalankan), `code/constrained_json.py` (library constrained decoding yang terpasang; `[introspeksi]` atau dijalankan bila ringan), `code/speculative_sim.py` (dijalankan).

## Aset nyata & tool eksternal
- `stories260k`. Tool yang ditautkan: Transformer Explainer (slider sampling pada GPT-2).

## Deliverable riset
1. Definisi persis tiap prosesor logit seperti di `transformers` terpasang, urutan penerapannya, dan vektor uji.
2. Algoritma speculative decoding dari paper asli dengan bukti kesetaraan; draft head dan multi-token prediction pada model 2026 (pramuka S2 §7 sebagai petunjuk).
3. Library constrained decoding yang aktif dan statusnya (pramuka S3 §5.2), cara kerjanya di tingkat token, dan satu contoh yang dijalankan atau diintrospeksi.
4. **Status parameter sampling, logprobs, dan prefill di API vendor besar pada tanggal riset**, dari changelog dan dokumentasi resmi, dengan tanggal perubahan (pramuka S1 §9 butir 6 sebagai petunjuk; wajib dibuka ulang). Sertakan endpoint keputusan bertipe bila ada.
5. Vektor uji paritas sampling JavaScript ↔ Python pada model 260 ribu parameter dengan seed tetap.
6. Spesifikasi automaton untuk tiga kekangan lab dan cara memetakannya ke vocabulary model.
7. Tingkat penerimaan terukur draft n-gram terhadap model 260 ribu parameter.
8. Sumber ketidakdeterministikan dari dokumentasi resmi.

## Paper & sumber kunci
- Holtzman dkk. (2019), nucleus sampling; Fan, Lewis & Dauphin (2018), top-k.
- Leviathan, Kalman & Matias (2022), speculative decoding; Chen dkk. (2023), speculative sampling.
- Willard & Louf (2023), generasi terkekang lewat automaton.
- Dokumentasi `transformers` tentang strategi generasi; dokumentasi mesin inferensi tentang structured output.
- Changelog API vendor (untuk `s-api-2026`).

## Miskonsepsi wajib dibahas
- "Temperature 0 membuat model selalu benar."
- "Keluaran JSON yang sah berarti isinya benar."
- "Speculative decoding menurunkan kualitas."
- "Seed yang sama menjamin keluaran identik di mana pun."
- "Semua API mengizinkan mengatur temperature."

## Batas cakupan
- Softmax dan temperature dasar: M03. Beam search dasar: M09. Reasoning dan effort: M25. Kalibrasi dan keyakinan: M30. Tool calling: M31. Serving dan throughput: M39.
