# NOTICE — aset `tok-gpt2`

- **Isi:** vocabulary tokenizer GPT-2 sebagai tabel peringkat byte untuk `TXT.tok.load` (algoritma tiktoken `r50k_base`): 50.256 token reguler urut ID (0–50.255) dan satu special token `<|endoftext|>` (ID 50256), jadi `n_vocab` = 50.257. Regex pra-tokenisasi GPT-2 versi JavaScript ikut disimpan di field `pat`.
- **Sumber:** berkas `vocab.json` di repositori Hugging Face `openai-community/gpt2`, revisi `607a30d783dfa663caf39e06633721c8d4cfcd7e` (dari cache kursus `.work/cache/hf`, diunduh riset M06 24 Des 2026). https://huggingface.co/openai-community/gpt2
- **Lisensi:** MIT (field lisensi repositori `openai-community/gpt2`, dicek riset M06 lewat Hugging Face API, 24 Des 2026).
- **Atribusi yang ditampilkan di lab:** "Vocabulary GPT-2 (OpenAI, 2019), dari openai-community/gpt2, lisensi MIT; identik dengan tiktoken r50k_base."
- **Tanggal pembuatan aset:** 25 Desember 2026.
- **Versi library:** Python 3.12.10, tiktoken 0.14.0 (pembanding), tokenizers 0.23.3, huggingface_hub dari venv kursus.
- **Perintah pembuat:** `.work/venv/Scripts/python.exe -I modules/m06-tokenisasi/code/buat_aset_tokenizer.py`
- **Cara dibuat:**
  1. `vocab.json` dibaca; setiap string token (karakter hasil pemetaan `bytes_to_unicode` GPT-2, mis. `Ġ` = spasi) dikembalikan ke byte aslinya.
  2. Token ID 0–50.255 disusun urut ID; `<|endoftext|>` tidak dimasukkan ke tabel byte (special token, dicatat di field `special`).
  3. Hasilnya dibandingkan dengan `tiktoken.get_encoding("r50k_base")._mergeable_ranks`: **0 selisih** (peringkat tiktoken = ID GPT-2).
  4. Payload = 50.256 byte panjang token (uint8) diikuti byte semua token bersambung (371.070 byte), dikompres `gzip` level 9 dengan `mtime=0` (201.541 byte, SHA-256 `086b4b4b2ceee7038ce39266f7d48abc27de87da1ad5b1290478933734e4f2aa`), lalu base64 (268.724 karakter).
- **Perubahan terhadap sumber:** hanya perubahan format (string byte-level → byte mentah, JSON → biner terkompres). Tidak ada token yang ditambah, dibuang, atau diubah urutannya. Daftar merge (`merges.txt`) tidak dibundel karena algoritma tiktoken cukup memakai peringkat token.
- **Verifikasi:** `node tools/lib-tests/txt_check.cjs` → `TXT.tok` dengan aset ini memberi ID identik dengan tiktoken pada 1.513 baris uji 10 bahasa (vektor riset M06) dan pada vektor GPT-2 R06 §4.2.
- **Ukuran berkas:** `tok-gpt2.js` 270.152 byte.
