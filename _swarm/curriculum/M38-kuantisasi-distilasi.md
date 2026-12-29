# M38 — Kuantisasi, Distilasi & Model Kecil

```json
{
  "code": "M38",
  "slug": "kuantisasi-distilasi",
  "title": "Kuantisasi, Distilasi & Model Kecil",
  "short": "Kuantisasi & distilasi",
  "part": "p8",
  "level": "Menengah–lanjut",
  "minutes": 165,
  "prereq": ["M13", "M17"],
  "wave": 6,
  "scope": "Membuat model muat dan cepat: representasi angka, kuantisasi pasca-training dan saat training, format rilis (GGUF, float 4-bit dan 8-bit, per jenis modul), model ternary, distilasi dan upaya mencegahnya, model kecil, serta cara mengukur dampaknya. Lab mengkuantisasi bobot model nyata di browser.",
  "anchors": ["s-angka-di-komputer", "s-ptq", "s-qat", "s-format-rilis", "s-gguf", "s-float-4bit", "s-ternary", "s-distilasi", "s-model-kecil", "s-mengukur-dampak"],
  "labs": [
    { "id": "lab-kuantisasi-nyata", "title": "Mengkuantisasi Model Sungguhan", "kind": ["2D", "aset nyata"] },
    { "id": "lab-kisi-kuantisasi-3d", "title": "Bobot di Atas Kisi Kuantisasi", "kind": ["3D", "aset nyata"] },
    { "id": "lab-sensitivitas-layer", "title": "Layer Mana yang Paling Peka?", "kind": ["2D", "aset nyata"] },
    { "id": "lab-memori-bit", "title": "Kalkulator Memori per Bit", "kind": ["2D", "kalkulator"] },
    { "id": "lab-distilasi", "title": "Murid Meniru Guru", "kind": ["2D", "training live"] }
  ],
  "terms": ["Kuantisasi", "Post-training quantization", "Quantization-aware training", "Bit per bobot", "Kuantisasi per kanal", "Data kalibrasi kuantisasi", "GGUF", "Importance matrix", "NF4", "Format float 4-bit", "Model ternary", "Knowledge distillation", "Soft label", "Small language model", "Pruning", "Skala kuantisasi", "Titik nol", "Round-to-nearest", "k-quant", "i-quant", "Straight-through estimator", "Degrade-one delta-KL", "Absmean", "Distillation attack"],
  "fns": ["llama-quantize", "transformers.GgufConfig", "llama-imatrix", "transformers.Mxfp4Config", "transformers.FineGrainedFP8Config", "transformers.GPTQConfig", "transformers.AwqConfig", "transformers.NVFP4Config", "transformers.BitNetQuantConfig", "gguf.GGUFWriter", "gguf.GGUFReader", "gguf.quants.quantize", "gguf.quants.dequantize", "torch.round", "numpy.round", "torch.Tensor.amax", "torch.nn.functional.kl_div"],
  "assets": ["stories260k"],
  "project": ["project/llm_mini/quantize.py"],
  "videos": []
}
```

**Pertanyaan pemandu.** Bagaimana model 16 GB diperas menjadi 4 GB, dan apa yang hilang dalam prosesnya?

## Tujuan belajar
1. Menjelaskan representasi angka: fp32, bf16, FP8, bilangan bulat 8 dan 4 bit, dan format float 4-bit berblok.
2. Menurunkan kuantisasi seragam: skala, titik nol, pembulatan, galat; per tensor vs per kanal.
3. Menjelaskan kuantisasi pasca-training dengan data kalibrasi dan metode yang memperhitungkan kepekaan bobot.
4. Menjelaskan quantization-aware training pada tingkat gagasan.
5. Membaca format rilis: GGUF dan penamaan tipenya, importance matrix, kuantisasi berbeda per jenis modul.
6. Menjelaskan model ternary dan mengapa harus dilatih begitu sejak awal.
7. Menjelaskan distilasi pengetahuan (soft label, temperature), distilasi skala besar pada model modern, dan mengapa vendor berusaha mencegah distilasi tanpa izin.
8. Mengukur dampak kuantisasi: perplexity, KL terhadap model asli, uji tugas; dan membaca klaim "tanpa kehilangan mutu" dengan kritis.

## Outline
1. `s-angka-di-komputer` Float dan bilangan bulat; rentang dan presisi; mengapa bobot jaringan tahan dibulatkan.
2. `s-ptq` Kuantisasi pasca-training: seragam, per kanal, kalibrasi; metode berbasis kepekaan.
3. `s-qat` Quantization-aware training dan estimator straight-through.
4. `s-format-rilis` Format bobot yang dirilis vendor pada 2026; presisi campuran per jenis modul.
5. `s-gguf` GGUF: isi berkas, tipe kuantisasi, importance matrix, target bit per bobot.
6. `s-float-4bit` Float 8-bit dan 4-bit berblok; kuantisasi 4-bit berbasis kuantil untuk fine-tuning.
7. `s-ternary` Model 1,58 bit: bobot −1, 0, +1.
8. `s-distilasi` Distilasi: guru, murid, soft label; distilasi reasoning; anti-distilasi.
9. `s-model-kecil` Model kecil yang layak: kapan cukup, kapan tidak.
10. `s-mengukur-dampak` Mengukur mutu setelah kompresi; jebakan perbandingan.

## Penurunan & hitungan wajib
- Kuantisasi seragam b bit: \(q = \mathrm{clip}(\mathrm{round}(x/s) + z)\), \(\hat x = s(q - z)\); galat maksimum s/2; contoh vektor 6 angka pada 8 dan 4 bit.
- Memori = parameter × bit ÷ 8 (+ overhead tabel dan skala); contoh model 8B pada lima format.
- Loss distilasi: \(T^2\,\mathrm{KL}(\mathrm{softmax}(z_g/T)\,\Vert\,\mathrm{softmax}(z_m/T))\) dengan contoh angka.
- Bit per bobot model ternary: \(\log_2 3 \approx 1{,}58\).

## Lab interaktif wajib
- **`lab-kuantisasi-nyata` Mengkuantisasi Model Sungguhan** (2D, aset nyata). Bobot model 260 ribu parameter dikuantisasi di browser ke 8 bit, 4 bit, 3 bit, dan ternary (per tensor atau per kanal). Lab menjalankan model hasil kuantisasi: teks yang dihasilkan, KL terhadap model asli, dan perplexity pada teks contoh berubah langsung. Default **per kanal**: pada model 260K, 4-bit per tensor sudah merusak (PPL 36,7 pada set evaluasi lab), dan 3-bit merusak bahkan per kanal (R38). *Yang harus disadari:* 8 bit hampir tidak terasa; 4 bit per kanal mulai terlihat, sedangkan 4 bit per tensor sudah rusak; di bawahnya model yang tidak dilatih untuk itu rusak.
- **`lab-kisi-kuantisasi-3d` Bobot di Atas Kisi Kuantisasi** (3D, aset nyata). Histogram bobot nyata per layer disusun sebagai lapisan 3D dengan garis kisi kuantisasi; pilih kisi seragam, berbasis kuantil, atau float 4-bit. *Yang harus disadari:* bobot menumpuk di sekitar nol, sehingga kisi yang rapat di tengah membuang lebih sedikit informasi.
- **`lab-sensitivitas-layer` Layer Mana yang Paling Peka?** (2D, aset nyata). Satu layer (atau satu tensor) dikuantisasi pada satu waktu; batang KL keluaran per layer. Default mode per tensor (36 batang) pada 3-bit, karena pada 4-bit per kanal perbedaannya terlalu kecil untuk terlihat (R38). *Yang harus disadari:* kepekaan tidak merata; karena itu rilis nyata memakai presisi berbeda per jenis modul.
- **`lab-memori-bit` Kalkulator Memori per Bit** (2D, kalkulator). Parameter × format → ukuran berkas dan memori; preset model nyata dan format rilis yang umum.
- **`lab-distilasi` Murid Meniru Guru** (2D, training live). Murid kecil dilatih di browser dari label keras vs soft label guru pada tugas mainan; slider temperature. *Yang harus disadari:* soft label membawa informasi tentang kemiripan antar kelas yang tidak ada pada label keras.

## Gambar & diagram wajib
- G1 Garis bilangan: fp32, bf16, 8 bit, 4 bit.
- G2 Kuantisasi seragam: skala dan titik nol.
- G3 Per tensor vs per kanal.
- G4 Anatomi berkas GGUF.
- G5 Distilasi: guru, murid, temperature.
- G6 Peta format rilis dan mesin yang membacanya.

## Kode & fungsi wajib
- Kartu fungsi: `meta.fns` (`llama-quantize` sebagai `kind: 'CLI'`), ditambah kartu konfigurasi kuantisasi lain yang benar-benar ada di `transformers` terpasang.
- Proyek benang merah (pemilik): `project/llm_mini/quantize.py` (kuantisasi seragam per tensor dan per kanal, dekuantisasi, pengukuran KL dan perplexity pada model mini; dijalankan).
- Kode pendamping: `code/kuantisasi_dari_nol.py` (contoh angka modul; dijalankan), `code/paritas_kuantisasi.py` (JavaScript ↔ Python pada bobot yang sama), `code/gguf_baca.py` (membaca metadata berkas GGUF kecil; `[introspeksi]` atau dijalankan bila berkas kecil tersedia).

## Aset nyata & tool eksternal
- `stories260k`. Tool yang ditautkan: Netron (membuka GGUF dan safetensors).

## Deliverable riset
1. Rumus kuantisasi seragam dan per kanal dengan vektor uji; paritas JavaScript ↔ Python.
2. Format dan tipe kuantisasi GGUF dari dokumentasi resmi mesin inferensinya (pramuka S3 §5.3 sebagai petunjuk), termasuk importance matrix dan pemilihan campuran otomatis.
3. Metode kuantisasi yang aktif dan alatnya pada tanggal riset; proyek yang sudah diarsipkan ditandai.
4. Format float 4-bit dan 8-bit yang dipakai rilis 2026 dan kuantisasi per jenis modul pada beberapa model (pramuka S2 §2C).
5. Model ternary: paper, model terbuka yang ada, lisensi.
6. Angka dampak kuantisasi dari sumber primer (perplexity atau skor tugas per format) dengan kondisi.
7. Distilasi pada model modern dan pernyataan resmi vendor tentang perlindungan terhadap distilasi (pramuka S1 §5).
8. Pengukuran sendiri pada model 260 ribu parameter: KL dan perplexity per format, per layer.
9. Daftar konfigurasi kuantisasi di library terpasang (introspeksi).

## Paper & sumber kunci
- Jacob dkk. (2018), kuantisasi bilangan bulat untuk inferensi.
- Frantar dkk. (2022), GPTQ; Lin dkk. (2023), AWQ.
- Dettmers dkk. (2023), QLoRA (NF4).
- Ma dkk. (2024), BitNet b1.58.
- Hinton, Vinyals & Dean (2015), distilasi.
- Dokumentasi mesin inferensi tentang kuantisasi dan format berkasnya.
- Video kandidat (S4 §5b): *Quantization explained with PyTorch* (Umar Jamil).

## Miskonsepsi wajib dibahas
- "Kuantisasi 4-bit tidak mengurangi mutu sama sekali."
- "Semua bagian model sama pekanya."
- "Model apa pun bisa dijadikan 1-bit setelah dilatih."
- "Distilasi sama dengan menyalin bobot."
- "Model kecil hanyalah model besar yang dikecilkan."

## Batas cakupan
- QLoRA untuk fine-tuning: M23. KV cache: M17. Mesin inferensi dan serving: M39. Presisi saat training: M16. Evaluasi: M40.
