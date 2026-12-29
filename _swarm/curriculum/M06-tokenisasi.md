# M06 — Tokenisasi: dari Karakter ke BPE

```json
{
  "code": "M06",
  "slug": "tokenisasi",
  "title": "Tokenisasi: dari Karakter ke BPE",
  "short": "Tokenisasi",
  "part": "p2",
  "level": "Dasar–menengah",
  "minutes": 165,
  "prereq": ["M03"],
  "wave": 2,
  "scope": "Bagaimana teks menjadi deretan bilangan: Unicode dan UTF-8, karakter vs kata vs subword, BPE (training dan encoding), WordPiece, Unigram, special token, serta dampaknya pada biaya, panjang konteks, dan kemampuan model, termasuk untuk Bahasa Indonesia.",
  "anchors": ["s-unicode", "s-granularitas", "s-bpe", "s-wordpiece-unigram", "s-pipeline", "s-special-token", "s-dampak", "s-lookup", "s-arah-baru"],
  "labs": [
    { "id": "lab-utf8", "title": "Dari Huruf ke Byte", "kind": ["2D"] },
    { "id": "lab-bpe-trainer", "title": "BPE Trainer Langkah demi Langkah", "kind": ["2D"] },
    { "id": "lab-tokenizer-explorer", "title": "Tokenizer Explorer", "kind": ["2D", "aset nyata"] },
    { "id": "lab-granularitas", "title": "Karakter vs Kata vs Subword", "kind": ["2D"] },
    { "id": "lab-token-indonesia", "title": "Biaya Token Bahasa Indonesia", "kind": ["2D", "aset nyata"] },
    { "id": "lab-embedding-lookup-3d", "title": "Dari ID ke Baris Embedding", "kind": ["3D"] },
    { "id": "lab-jebakan-token", "title": "Jebakan Tokenisasi", "kind": ["2D", "aset nyata"] }
  ],
  "terms": ["Token", "Tokenizer", "Vocabulary", "Subword", "BPE", "Byte-level BPE", "WordPiece", "Unigram tokenizer", "SentencePiece", "Pre-tokenization", "Normalisasi Unicode", "UTF-8", "Code point", "Special token", "BOS/EOS", "Padding", "Padding mask", "OOV", "Merge rule", "Token ID", "Glitch token", "Grapheme", "Byte fallback", "Rasio kompresi", "Premium tokenisasi", "Added token", "Truncation", "Viterbi"],
  "fns": ["str.encode", "unicodedata.normalize", "tiktoken.get_encoding", "tiktoken.Encoding.encode", "tiktoken.Encoding.decode", "tokenizers.Tokenizer", "tokenizers.models.BPE", "tokenizers.trainers.BpeTrainer", "tokenizers.pre_tokenizers.ByteLevel", "transformers.AutoTokenizer.from_pretrained", "transformers.PreTrainedTokenizerBase.__call__", "transformers.PreTrainedTokenizerBase.convert_ids_to_tokens", "sentencepiece.SentencePieceTrainer.train", "sentencepiece.SentencePieceProcessor", "torch.nn.functional.one_hot"],
  "assets": ["tok-gpt2", "tok-modern", "tabel-token-bahasa", "teks-uu28-2014"],
  "project": ["project/llm_mini/tokenizer.py"],
  "videos": ["v-bpe"]
}
```

**Pertanyaan pemandu.** Mengapa model tidak membaca huruf atau kata, melainkan "token", dan apa akibat pilihan itu?

## Tujuan belajar
1. Menelusuri teks dari karakter ke code point ke byte UTF-8, dan menjelaskan normalisasi NFC/NFKC.
2. Membandingkan tokenisasi karakter, kata, dan subword dari sisi ukuran vocabulary, panjang sekuens, dan kata yang tidak dikenal, dengan contoh imbuhan Bahasa Indonesia.
3. Menjalankan algoritma BPE dengan tangan: training (hitung pasangan, gabung) dan encoding (terapkan merge menurut peringkat), termasuk varian byte-level GPT-2.
4. Menjelaskan perbedaan WordPiece dan Unigram/SentencePiece terhadap BPE.
5. Membaca pipeline library `tokenizers` (normalizer → pre-tokenizer → model → post-processor → decoder) dan memakai `tiktoken` serta `AutoTokenizer` dengan benar.
6. Menjelaskan special token, padding, attention mask, dan pemotongan.
7. Menghitung dampak tokenisasi pada biaya dan konteks, dan menjelaskan kegagalan yang berakar pada tokenisasi (angka, ejaan, spasi, token yang jarang dilatih).
8. Menjelaskan hubungan token ID dengan tabel embedding berukuran \(V \times d\).

## Outline
1. `s-unicode` Teks adalah byte: karakter, code point, UTF-8, normalisasi. Mengapa "panjang string" punya tiga jawaban.
2. `s-granularitas` Tiga pilihan granularitas dan komprominya. Kata berimbuhan Indonesia (`me-`, `ber-`, `-kan`, `-nya`) sebagai contoh.
3. `s-bpe` BPE: algoritma training, berkas merges dan vocab, encoding; byte-level BPE dan regex pra-tokenisasi GPT-2; `tiktoken`.
4. `s-wordpiece-unigram` WordPiece (penanda `##`) dan Unigram LM dengan SentencePiece (penanda `▁`, Viterbi). Tabel perbandingan.
5. `s-pipeline` Pipeline library `tokenizers`; melatih tokenizer sendiri; membaca `tokenizer.json`.
6. `s-special-token` BOS/EOS/PAD/UNK, token chat (rinci di M22), padding kiri vs kanan, attention mask, truncation.
7. `s-dampak` Biaya per token, anggaran konteks, token per kata lintas bahasa (terukur), angka dan aritmetika, menghitung huruf, spasi di depan kata, glitch token.
8. `s-lookup` Token ID → baris tabel embedding; setara dengan one-hot × matriks.
9. `s-arah-baru` Vocabulary yang membesar, model tingkat byte, dan pendekatan tanpa tokenizer (status dicek saat riset).

## Penurunan & hitungan wajib
- Jejak training BPE pada korpus mini: sepuluh merge pertama dengan tabel hitungan pasangan.
- Encoding satu kata berimbuhan dengan daftar merge tersebut.
- Hubungan jumlah merge, ukuran vocabulary, dan rasio kompresi korpus.
- Ukuran tabel embedding \(V \times d\) untuk beberapa model nyata (dari konfigurasi resmi).

## Lab interaktif wajib
- **`lab-utf8` Dari Huruf ke Byte** (2D). Ketik teks (huruf Latin, aksara lain, emoji). Lab menampilkan code point, byte UTF-8 per karakter, dan hasil normalisasi NFC/NFD. *Yang harus disadari:* satu "huruf" bisa terdiri atas beberapa code point dan beberapa byte.
- **`lab-bpe-trainer` BPE Trainer Langkah demi Langkah** (2D). Latih BPE pada Bahasa Mini atau teks yang ditempel, satu merge per klik atau otomatis: tabel pasangan terbanyak, merge terpilih, vocabulary yang tumbuh, dan grafik rasio kompresi terhadap jumlah merge. *Yang harus disadari:* subword muncul sendiri dari statistik; imbuhan yang sering dipakai menjadi token.
- **`lab-tokenizer-explorer` Tokenizer Explorer** (2D, aset nyata). Teks ditokenisasi oleh tokenizer nyata yang dibundel (GPT-2 dan satu tokenizer modern): token berwarna, ID, byte, jumlah token, dan perkiraan biaya. Mode banding dua tokenizer. Perkiraan biaya hanya sah untuk model yang memakai tokenizer bundel (pemetaan `tiktoken`: GPT-4o/GPT-5 dan gpt-oss untuk o200k); tokenizer GPT-6, Claude, dan Gemini tidak publik, jadi kolom harga memakai harga contoh tanpa nama model tertutup.
- **`lab-granularitas` Karakter vs Kata vs Subword** (2D). Teks yang sama dengan tokenisasi karakter, kata, dan BPE berukuran k (slider). Grafik panjang sekuens, ukuran vocabulary, dan tingkat kata tak dikenal pada teks uji.
- **`lab-token-indonesia` Biaya Token Bahasa Indonesia** (2D, aset nyata). Tabel terukur token per kata untuk beberapa bahasa dan beberapa tokenizer, menjadi pengali biaya dan pengali konteks. Contoh pemecahan kata berimbuhan.
- **`lab-embedding-lookup-3d` Dari ID ke Baris Embedding** (3D). Matriks embedding sebagai bidang heatmap; token ID memilih satu baris; ditampilkan kesetaraannya dengan one-hot × W. *Yang harus disadari:* tabel embedding adalah fully connected layer tanpa bias yang inputnya one-hot.
- **`lab-jebakan-token` Jebakan Tokenisasi** (2D, aset nyata). Galeri interaktif: angka panjang, spasi di depan, kapitalisasi, salah ketik, dan "hitung huruf". Setiap contoh menampilkan token nyata dan penjelasan mengapa model kesulitan.

## Gambar & diagram wajib
- G1 Pipeline tokenisasi dari string sampai tensor ID.
- G2 Pohon merge BPE untuk satu kata berimbuhan.
- G3 Spektrum karakter–subword–kata dengan kompromi masing-masing.
- G4 Perbandingan BPE, WordPiece, dan Unigram.
- G5 Special token dalam satu sekuens percakapan.
- G6 Tata letak byte UTF-8 untuk 1–4 byte.
- Video kandidat `v-bpe`: BPE bekerja merge demi merge pada satu kalimat (60–90 detik).

## Kode & fungsi wajib
- Kartu fungsi: `meta.fns`.
- Kode pendamping: `code/bpe_dari_nol.py` (BPE lengkap, dijalankan pada korpus mini dan dicocokkan dengan library `tokenizers`), `code/bandingkan_tokenizer.py` (token per kata lintas bahasa dan tokenizer).
- Proyek benang merah: `project/llm_mini/tokenizer.py` (BPE byte-level dengan `train`, `encode`, `decode`, `save`, `load`).

## Aset nyata & tool eksternal
- `tok-gpt2` = peringkat r50k_base (identik dengan `vocab.json` GPT-2, MIT; ±0,27 MB base64-gzip) dan `tok-modern` = o200k_base (identik dengan vocabulary `openai/gpt-oss-20b`, Apache-2.0; ±1,32 MB base64-gzip). Format dan resep di R06 §4 dan catatan builder; `TXT.tok.load` harus mendekompresi gzip. cl100k tidak dibundel karena lisensi berkasnya tidak jelas. `tabel-token-bahasa`: tabel hasil pengukuran (NTREX-128, CC BY-SA 4.0). `teks-uu28-2014` (pemilik M03) dipakai `lab-granularitas`.
- Tool yang ditautkan: playground tokenizer daring dan `tiktoken`.

## Deliverable riset
1. Algoritma BPE GPT-2 persis (regex pra-tokenisasi, pemetaan byte) dengan jejak sepuluh merge pada korpus mini yang hasilnya sama dengan library `tokenizers`. Vektor uji encode/decode.
2. Algoritma WordPiece dan Unigram secara ringkas dari sumber primer, dengan satu contoh masing-masing.
3. Tabel ukuran vocabulary tokenizer penting 2019–2026 yang dibaca dari berkas resmi (bukan dari ingatan).
4. Pengukuran token per kata dan token per karakter untuk Bahasa Indonesia, Inggris, dan minimal tiga bahasa lain pada sampel paralel berlisensi jelas, dengan minimal empat tokenizer. Sertakan skrip dan kondisi.
5. Tokenizer mana yang boleh dibundel untuk lab: ukuran berkas setelah dipadatkan, lisensi, dan teks atribusi. Target total ≤ 3 MB.
6. Contoh jebakan yang bisa direproduksi (spasi, angka, token yang jarang dilatih) beserta sumbernya.
7. Status model tingkat byte dan pendekatan tanpa tokenizer per Desember 2026 dari sumber primer.
8. Contoh morfologi Indonesia (minimal 20 kata berimbuhan) dan pemecahannya oleh tiga tokenizer.
9. Perubahan API tokenizer di `transformers` v5 yang mematahkan tutorial lama (catatan pramuka S3 §1.2–§1.3 sebagai petunjuk: backend tunggal, `encode_plus` dan `batch_encode_plus` hilang, tokenizer kosong bisa dibuat lalu dilatih). Cek dengan introspeksi; pin versi `tokenizers` yang benar-benar teruji. Hasil R06: `encode_plus`/`batch_encode_plus` benar-benar tidak ada; `AutoTokenizer` dalam mode offline bisa mengembalikan tokenizer kosong tanpa error; tokenizers 1.0.0 tidak punya `tokenizers.trainers` maupun `Tokenizer.encode`, sehingga pin 0.23.3 wajib.
10. Ukuran vocabulary dari 50.257 (GPT-2) sampai ±262 ribu (S2 §1 sebagai petunjuk); semua flagship masih subword, bukan byte.

## Paper & sumber kunci
- Sennrich, Haddow & Birch (2016), BPE untuk terjemahan mesin; Gage (1994).
- Schuster & Nakajima (2012) WordPiece; Kudo (2018) Unigram; Kudo & Richardson (2018) SentencePiece.
- Radford dkk. (2019) GPT-2 untuk byte-level BPE.
- Karpathy, repo minbpe dan video *Let's build the GPT Tokenizer*.
- Dokumentasi Hugging Face `tokenizers` dan kursus LLM bab tokenizer.

## Miskonsepsi wajib dibahas
- "Satu token sama dengan satu kata."
- "Tokenizer dilatih bersama model." Tokenizer dibuat lebih dulu dan dibekukan.
- "Semua model memakai tokenizer yang sama."
- "Jumlah token teks Indonesia sama dengan teks Inggris yang setara."
- "Tokenisasi hanya urusan pra-proses dan tidak memengaruhi kemampuan."

## Batas cakupan
- Makna dan geometri embedding: M07. Template chat: M22. Token gambar dan audio: M34–M36. Harga per token dan pemilihan model: M45.
- N-gram embedding di dalam model (Engram) hanya disebut sebagai kotak "sesudah tokenizer"; rinciannya di M20.
