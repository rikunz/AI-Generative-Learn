# NOTICE — aset `fillmask-contoh`

- **Isi:** 10 tebakan teratas (token, teks, probabilitas 5 desimal) di posisi `___` untuk 40 kalimat buatan sendiri (20 Indonesia, 20 Inggris; 8 pasangan minimal Indonesia dan 6 pasangan minimal Inggris dengan konteks kiri identik), dari dua encoder masked LM, ditambah pembanding kausal GPT-2 yang hanya melihat konteks kiri (20 kalimat Inggris). Untuk tiap kalimat juga disimpan statistik jawaban acuan (`harapan`: satu token atau tidak, peluang, peringkat) dan kecocokan tanpa peka huruf di 10 teratas (`di_top10`). Disimpan di `VAI.assets['fillmask-contoh']`; dipakai `lab-isi-kata` (M14).
- **Model sumber:**
  - [`google-bert/bert-base-uncased`](https://huggingface.co/google-bert/bert-base-uncased), commit `86b5e0934494bd15c9632b12f734a8a67f723594`, lisensi **Apache-2.0**; `BertForMaskedLM`, 109.514.298 parameter, vocab 30.522, token mask `[MASK]`.
  - [`jhu-clsp/mmBERT-small`](https://huggingface.co/jhu-clsp/mmBERT-small), commit `abc32620dd4f6ab06f5fbe905dc25f310618e09f`, lisensi **MIT**; `ModernBertForMaskedLM`, 140.897.536 parameter, vocab 256.000, token mask `<mask>`.
  - [`openai-community/gpt2`](https://huggingface.co/openai-community/gpt2), commit `607a30d783dfa663caf39e06633721c8d4cfcd7e`, lisensi **MIT**; `GPT2LMHeadModel`, hanya konteks kiri dengan `<|endoftext|>` sebagai BOS.
  - Lisensi dicek di kartu model resmi oleh riset R14 (24 Des 2026); commit dibaca dari `refs/main` cache Hugging Face lokal saat inferensi.
- **Lisensi aset turunan:** probabilitas mengikuti lisensi model sumber (Apache-2.0 / MIT, keduanya permisif, tidak share-alike). Teks 40 kalimat ditulis untuk kursus ini (riset M14).
- **Tanggal dibuat:** 25 Desember 2026 (inferensi dan pengemasan).
- **Pustaka dan kondisi:** Python 3.12.10, torch 2.16.0+cpu, transformers 5.27.1; CPU, float32, 4 thread, `torch.inference_mode`; bobot dari cache lokal (`HF_HUB_OFFLINE=1`). Probabilitas = softmax atas **seluruh** vocab di posisi mask, tanpa filter subword atau tanda baca. Waktu: ±5–8 s per encoder untuk 40 kalimat (satu mesin, beban paralel).
- **Perintah pembuat** (dari `modules/m14-pretraining-keluarga/`):
  1. `..\..\.work\venv\Scripts\python.exe code\fillmask_cpu.py` → `code/out/fillmask.json`
  2. `..\..\.work\venv\Scripts\python.exe code\buat_aset.py` → `assets/models/fillmask-contoh.js`
- **Ukuran berkas:** 45.145 byte. SHA-256 isi JSON: `95e36b302a96910691e3ddf72a0158be2cc4a951a6692bc66d9e703592eb5f4d`.
- **Perubahan:** tidak ada penyuntingan tangan; struktur dipadatkan (`top` = `[teks, token, p]`), angka persis keluaran skrip. Hasil identik dengan sidecar riset `research/data/R14-pretraining-keluarga.json` (`fillmask_contoh`, 24 Des 2026). Bobot model tidak ikut dikemas.
- **Catatan:** ini hasil inferensi, bukan training. BERT-base uncased dilatih pada teks Inggris; tebakannya untuk kalimat Indonesia berupa potongan WordPiece (`##pa`, `##la`) dan itu temuan yang sengaja ditampilkan, bukan galat.
