# NOTICE — aset `stories260k`

- **Isi:** model bahasa gaya Llama 260 ribu parameter yang dilatih pada TinyStories (`stories260K.bin`) dan tokenizer SentencePiece 512 token (`tok512.bin`).
- **Sumber:** repositori Hugging Face `karpathy/tinyllamas`, revisi `0bd21da7698eaf29a0d7de3992de8a46ef624add`, berkas `stories260K/stories260K.bin` dan `stories260K/tok512.bin`.
- **Lisensi:** MIT (field `license` pada kartu repositori, dicek 24 Des 2026). Bobot model adalah hasil training, bukan cuplikan dataset TinyStories (CDLA-Sharing-1.0); teks dari dataset itu tidak dibundel.
- **Tanggal unduh:** 24 Desember 2026.
- **Cara dibuat:** kedua berkas dibaca apa adanya lalu dikodekan base64 ke dalam `stories260k.js` (`VAI.weights['stories260k']`), tanpa perubahan isi. Format biner llama2.c versi lama: header 7 × int32 (dim 64, hidden_dim 172, n_layers 5, n_heads 8, n_kv_heads 4, vocab_size 512 — positif berarti classifier berbagi bobot dengan embedding — dan seq_len 512), lalu bobot float32 dan tabel frekuensi RoPE lama.
- **Ukuran dan hash:** `stories260K.bin` 1056540 byte, SHA-256 `b0a507e7ad0f626624f17112325e66691f9076d622e1d3274d103d00299f2696`; `tok512.bin` 6227 byte, SHA-256 `037cb335abb25d1fa9e8ecae30ed2a3a8ace9302862ebcdc05d51a6bbb10c312`.
- **Perubahan:** tidak ada.
