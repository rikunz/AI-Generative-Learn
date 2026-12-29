# M14 — Paradigma Pretraining: BERT, GPT, T5 & Kemenangan Decoder-only

```json
{
  "code": "M14",
  "slug": "pretraining-keluarga",
  "title": "Paradigma Pretraining: BERT, GPT, T5 & Kemenangan Decoder-only",
  "short": "Paradigma pretraining",
  "part": "p4",
  "level": "Menengah",
  "minutes": 150,
  "prereq": ["M13"],
  "wave": 3,
  "scope": "Tiga objektif pretraining (causal, masked, denoising seq2seq), transfer learning, encoder vs decoder vs encoder–decoder, mengapa decoder-only menang, munculnya in-context learning, dan cara membaca keluarga model 2018–2026.",
  "anchors": ["s-transfer", "s-tiga-objektif", "s-bert", "s-gpt", "s-t5", "s-decoder-menang", "s-icl", "s-keluarga-model"],
  "labs": [
    { "id": "lab-mask-visibilitas", "title": "Siapa Boleh Melihat Siapa", "kind": ["2D"] },
    { "id": "lab-tiga-objektif", "title": "Satu Kalimat, Tiga Objektif", "kind": ["2D"] },
    { "id": "lab-isi-kata", "title": "Isi Kata yang Hilang", "kind": ["2D", "aset nyata"] },
    { "id": "lab-icl", "title": "Belajar dari Contoh di Prompt", "kind": ["2D", "aset nyata"] },
    { "id": "lab-pohon-keluarga-3d", "title": "Pohon Keluarga Model", "kind": ["3D"] }
  ],
  "terms": ["Transfer learning", "Fine-tuning", "Masked language modeling", "Causal language modeling", "Span corruption", "BERT", "T5", "Base model", "Zero-shot", "Few-shot", "In-context learning", "Encoder modern", "Keluarga model", "Sentinel token", "Next sentence prediction", "Replaced token detection", "Prefix LM", "Text infilling"],
  "fns": ["transformers.AutoModelForMaskedLM", "transformers.AutoModelForCausalLM", "transformers.AutoModelForSeq2SeqLM", "transformers.pipeline", "transformers.DataCollatorForLanguageModeling", "transformers.PreTrainedTokenizerBase.encode", "torch.full", "torch.zeros"],
  "assets": ["fillmask-contoh", "icl-kurva"],
  "project": [],
  "videos": []
}
```

**Pertanyaan pemandu.** Mengapa melatih model untuk menebak kata ternyata membuatnya bisa mengerjakan hampir semua tugas bahasa?

## Tujuan belajar
1. Menjelaskan pretraining lalu adaptasi (fine-tuning atau prompting) dan mengapa itu menggantikan melatih model per tugas.
2. Menuliskan tiga objektif: causal LM, masked LM (aturan 80/10/10 BERT), dan span corruption T5; menghitung berapa sinyal belajar yang didapat tiap objektif dari satu kalimat.
3. Menghubungkan objektif dengan arsitektur dan mask: encoder dua arah, decoder kausal, encoder–decoder.
4. Menjelaskan mengapa decoder-only menjadi arus utama untuk generasi: satu antarmuka teks-ke-teks, skala, in-context learning, kesederhanaan serving.
5. Menjelaskan in-context learning sebagai kemampuan yang muncul dari pretraining, dengan bukti dan batasnya.
6. Menyebut tempat encoder masih unggul (embedding, klasifikasi, reranking) dan encoder modern.
7. Membaca pohon keluarga model 2018–2026, termasuk keluarga yang sudah menjadi sejarah.

## Outline
1. `s-transfer` Dari "satu model per tugas" ke pretraining + adaptasi. ELMo dan ULMFiT sebagai pembuka jalan.
2. `s-tiga-objektif` Causal LM, masked LM, denoising seq2seq: definisi, contoh target, efisiensi sinyal.
3. `s-bert` BERT dan penerusnya (RoBERTa, ELECTRA, DeBERTa, encoder modern): apa yang diubah dan mengapa.
4. `s-gpt` GPT-1 → GPT-2 → GPT-3: skala dan munculnya kemampuan zero-shot dan few-shot.
5. `s-t5` T5 dan BART: semua tugas sebagai teks-ke-teks.
6. `s-decoder-menang` Mengapa decoder-only menang untuk generasi; apa yang hilang.
7. `s-icl` In-context learning: definisi, contoh, apa yang diketahui tentang mekanismenya (jembatan ke induction head di M41).
8. `s-keluarga-model` Pohon keluarga 2018–2026: garis tertutup dan terbuka; keluarga yang berhenti; cara menemukan fakta resmi.

## Penurunan & hitungan wajib
- Jumlah target belajar per sekuens sepanjang T: causal LM = T; masked LM ≈ 0,15 T sebagai nilai harapan (kode asli BERT memilih tepat \(\min(\text{max\_pred}, \max(1, \mathrm{round}(0{,}15T)))\), jadi T = 512 → 77; `DataCollatorForLanguageModeling` memakai Bernoulli per token sehingga jumlahnya acak; lab mengikuti kode asli); span corruption T5: target = noise + span + 1 (L = 568 → target 114, input 512). Docstring T5 memperingatkan: tanpa `random_roll`, span tunggal selalu jatuh di ujung kalimat.
- Loss masked LM hanya pada posisi ter-mask; contoh dengan angka.
- Matriks visibilitas untuk tiga arsitektur pada T = 6.

## Lab interaktif wajib
- **`lab-mask-visibilitas` Siapa Boleh Melihat Siapa** (2D). Matriks visibilitas encoder (penuh), decoder (segitiga), dan encoder–decoder (penuh + segitiga + cross). Klik sel untuk melihat arti tautannya. *Yang harus disadari:* perbedaan tiga keluarga arsitektur hanya pada mask attention.
- **`lab-tiga-objektif` Satu Kalimat, Tiga Objektif** (2D). Ketik kalimat; lab membuat contoh training untuk causal LM, masked LM (dengan aturan 80/10/10 dan seed), dan span corruption, lalu menghitung jumlah target. *Yang harus disadari:* causal LM memakai setiap token sebagai target, sedangkan masked LM hanya sebagian kecil.
- **`lab-isi-kata` Isi Kata yang Hilang** (2D, aset nyata). Kalimat Indonesia dan Inggris dengan satu kata ditutup; sepuluh tebakan teratas dan probabilitasnya dari encoder publik kecil (hasil inferensi CPU, praterhitung dan diberi label). *Yang harus disadari:* konteks kiri dan kanan bersama-sama menentukan tebakan; itu kekuatan encoder.
- **`lab-icl` Belajar dari Contoh di Prompt** (2D, aset nyata). Tugas pemetaan sederhana dengan 0, 1, 2, 4, 8 contoh di prompt; akurasi model lokal kecil per jumlah contoh (hasil inferensi CPU, praterhitung). *Yang harus disadari:* model "belajar" tugas baru tanpa satu pun bobot berubah.
- **`lab-pohon-keluarga-3d` Pohon Keluarga Model** (3D). Pohon bercabang encoder, decoder, dan encoder–decoder dari 2018 sampai tanggal riset; warna terbuka vs tertutup; cabang yang berhenti diberi tanda. Klik simpul untuk kartu ringkas bersumber. *Yang harus disadari:* hampir semua model generatif yang dipakai sekarang turun dari satu cabang.

## Gambar & diagram wajib
- G1 Pretraining lalu adaptasi, dibanding satu model per tugas.
- G2 Tiga objektif pada kalimat yang sama.
- G3 Tiga arsitektur dan mask masing-masing.
- G4 GPT-1 → GPT-3: skala dan kemampuan yang muncul (angka bersumber).
- G5 Di mana encoder masih dipakai pada 2026.
- G6 Pohon keluarga ringkas.

## Kode & fungsi wajib
- Kartu fungsi: `meta.fns`. Untuk `transformers.pipeline` catat task yang sudah tidak ada di versi terpasang (petunjuk pramuka S3 §1.3).
- Kode pendamping: `code/tiga_objektif.py` (membuat contoh training tiga objektif; dijalankan), `code/fillmask_cpu.py` dan `code/icl_cpu.py` (inferensi CPU model publik kecil → JSON untuk lab; dijalankan).

## Aset nyata & tool eksternal
- `fillmask-contoh`: tebakan teratas untuk ±40 kalimat. `icl-kurva`: akurasi per jumlah contoh. Model sumber yang dipilih R14: BERT-base dan GPT-2 untuk kalimat Inggris, `jhu-clsp/mmBERT-small` (MIT, 2025) untuk kalimat Indonesia (IndoBERT p1 hanya punya berkas pickle tanpa kepala MLM yang pasti; distilbert multilingual sudah tua); SmolLM2-135M dan GPT-2 untuk kurva ICL.
- Catatan angka: paper GPT-1 tidak mencantumkan total parameter; "117M" yang beredar untuk GPT-1 adalah angka GPT-2 small yang keliru (FACTS §3).

## Deliverable riset
1. Aturan masking BERT, span corruption T5, dan denoising BART dari paper asli; vektor uji untuk `lab-tiga-objektif`.
2. Angka skala dan kemampuan GPT-1, GPT-2, GPT-3 dari paper (parameter, data, hasil zero-shot dan few-shot terpilih) dengan kondisi.
3. Status encoder per tanggal riset: encoder modern mana yang aktif dan untuk apa.
4. Model untuk dua lab aset nyata: ID repositori, lisensi, ukuran; daftar kalimat (buatan sendiri); hasil inferensi sebagai sidecar JSON; kondisi pengukuran `lab-icl` (tugas, format prompt, jumlah percobaan, interval kepercayaan).
5. Dataset pohon keluarga (sidecar JSON): simpul (nama, tahun, organisasi, jenis arsitektur, terbuka atau tertutup, status) dan garis keturunan. Titik awal untuk 2025–2026: S1 §1–§2; cek ulang, termasuk keluarga yang berhenti.
6. Ringkasan bersumber tentang mekanisme in-context learning (induction head; in-context learning sebagai optimisasi implisit) dan batasnya.
7. Signature dan perubahan API `transformers` v5 yang relevan.

## Paper & sumber kunci
- Howard & Ruder (2018) ULMFiT; Peters dkk. (2018) ELMo.
- Devlin dkk. (2018) BERT; Liu dkk. (2019) RoBERTa; Clark dkk. (2020) ELECTRA.
- Radford dkk. (2018; 2019); Brown dkk. (2020), *Language Models are Few-Shot Learners*.
- Raffel dkk. (2020) T5; Lewis dkk. (2019) BART.
- Olsson dkk. (2022), *In-context Learning and Induction Heads*.
- Video kandidat (S4 §5b): *BERT explained* (Umar Jamil), *Let's reproduce GPT-2 (124M)* (Karpathy).

## Miskonsepsi wajib dibahas
- "BERT dan GPT adalah arsitektur yang berbeda total." Bedanya mask dan objektif.
- "Encoder sudah mati." Encoder masih dipakai untuk embedding dan klasifikasi.
- "In-context learning mengubah bobot model."
- "Decoder-only menang karena arsitekturnya lebih pintar." Yang menang adalah kombinasi objektif, skala, dan antarmuka.

## Batas cakupan
- Data pretraining: M15. Skala dan biaya: M16. Format chat dan instruction tuning: M22. Embedding kalimat dari encoder: M28. Mekanisme induction head: M41.
