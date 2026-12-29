# NOTICE — aset `korpus260k`

- **Isi:** 300 cerita pendek berbahasa Inggris yang **dibangkitkan** oleh model `stories260k` (sampling, bukan teks dataset), disimpan sebagai array string di `VAI.assets['korpus260k'].cerita`, plus metadata (`meta`). Dipakai kolom n-gram `lab-tiga-generator` (M01) dan M42.
- **Sumber model:** `karpathy/tinyllamas`, berkas `stories260K/stories260K.bin` dan `stories260K/tok512.bin` (lihat `stories260k.NOTICE.md`), dibaca dari `assets/models/stories260k.js`; SHA-256 bobot `b0a507e7ad0f626624f17112325e66691f9076d622e1d3274d103d00299f2696`.
- **Lisensi:** MIT, mengikuti model. Teks ini keluaran model, bukan cuplikan dataset TinyStories (CDLA-Sharing-1.0), sehingga tidak membawa kewajiban share-alike dataset itu. Tafsir lisensi ini mengikuti keputusan orchestrator (FACTS §3), bukan nasihat hukum.
- **Tanggal dibuat:** 24 Desember 2026.
- **Perintah pembuat** (dari `modules/m01-sejarah-evolusi/code/`, Python 3.12, numpy 2.5.5, CPU):
  `python korpus_260k.py --dari-aset ../../../assets/models/stories260k.js --aset ../../../assets/models/korpus260k.js`
- **Resep** (R01 §4.4): tiap cerita mulai dari BOS saja; sampling suhu 1,0, `p = softmax(logits/T)`, `idx = searchsorted(cumsum(p), rng.random()·sum(p))` dengan satu `numpy.random.default_rng(1948)` untuk semua cerita; maksimal 200 langkah; berhenti bila token berikutnya BOS; teks tiap cerita di-`strip()`. Semantik inferensi mengikuti `llama2.c/run.c` (numpy murni, tanpa training).
- **Hasil dan hash:** 300 cerita, 59.723 token model, 129.361 karakter; SHA-256 dari `"\n\n".join(cerita)` (UTF-8) = `e4e0e9649003cf41bac16a039585cd077963dbf799e33d74b4d4d05389579b71`, **sama** dengan acuan riset R01. Statistik kata (regex `[a-z']+|[.,!?"]`, huruf kecil, tiap cerita diapit `<s>` … `</s>`): 31.558 kata, 2.164 unigram unik, 10.642 bigram unik, 19.625 trigram unik.
- **Ukuran berkas:** 132.031 byte.
- **Perubahan:** tidak ada penyuntingan tangan; teks persis keluaran skrip.
