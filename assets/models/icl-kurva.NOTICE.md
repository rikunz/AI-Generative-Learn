# NOTICE — aset `icl-kurva`

- **Isi:** akurasi in-context learning per jumlah contoh di prompt (k = 0, 1, 2, 4, 8) untuk dua base model kecil pada empat tugas buatan sendiri (`ibu-kota`, `antonim`, `kata-kedua`, `en-ke-id`; 40 item per tugas), lengkap dengan interval kepercayaan 95 %, akurasi token pertama, log-prob rata-rata jawaban acuan, daftar item, dan contoh prompt nyata + keluaran greedy 6 token untuk item 0–2. Disimpan di `VAI.assets['icl-kurva']`; dipakai `lab-icl` (M14).
- **Model sumber:**
  - [`HuggingFaceTB/SmolLM2-135M`](https://huggingface.co/HuggingFaceTB/SmolLM2-135M), commit `93efa2f097d58c2a74874c7e644dbc9b0cee75a2`, lisensi **Apache-2.0**, 134.515.008 parameter.
  - [`openai-community/gpt2`](https://huggingface.co/openai-community/gpt2), commit `607a30d783dfa663caf39e06633721c8d4cfcd7e`, lisensi **MIT**, 124.439.808 parameter.
  - Lisensi dicek di kartu model resmi oleh riset R14 (24 Des 2026); commit dibaca dari `refs/main` cache Hugging Face lokal saat inferensi.
- **Lisensi aset turunan:** angka hasil inferensi mengikuti lisensi model (Apache-2.0 / MIT, permisif). Daftar tugas dan item ditulis untuk kursus ini (riset M14).
- **Tanggal dibuat:** 25 Desember 2026.
- **Protokol:** baris `X => Y` tanpa deskripsi tugas; untuk k > 0 diambil 2 sampel contoh acak per item dari 39 item lain (mulberry32 + Fisher–Yates, seed `100000·(sampel+1) + 1000·k + item`), jadi n = 80 prompt per titik (k = 0: n = 40). Skor teacher forcing: benar bila argmax di setiap posisi jawaban acuan sama dengan token acuan (setara greedy menghasilkan jawaban sebagai awalan); jawaban ganda (dipisah `|`) benar bila salah satunya. CI = bootstrap persentil 95 % atas item (2.000 resample, `numpy.random.default_rng(0)`). Bukan benchmark; hasil bisa bergeser dengan format prompt lain.
- **Pustaka dan kondisi:** Python 3.12.10, torch 2.16.0+cpu, transformers 5.27.1; CPU, float32, 4 thread; `lm_head` hanya dihitung di posisi jawaban; bobot dari cache lokal (`HF_HUB_OFFLINE=1`). Waktu (satu mesin, beban paralel): GPT-2 36–37 s per dua tugas; SmolLM2 251–299 s per dua tugas (±115–156 s per tugas; proses dua tugas melewati pedoman ±3 menit, jadi README menyarankan satu tugas per proses).
- **Perintah pembuat** (dari `modules/m14-pretraining-keluarga/`):
  1. `..\..\.work\venv\Scripts\python.exe code\icl_cpu.py openai-community/gpt2 ibu-kota,kata-kedua` (dan `antonim,en-ke-id`; begitu pula `HuggingFaceTB/SmolLM2-135M`) → `code/out/icl_*.json`
  2. `..\..\.work\venv\Scripts\python.exe code\buat_aset.py` → `assets/models/icl-kurva.js`
- **Ukuran berkas:** 26.883 byte. SHA-256 isi JSON: `b68051cdbdd531ef37f1d8f1b739993897c9ec42f600b8ea10581ceea794abba`.
- **Perubahan:** tidak ada penyuntingan tangan; empat berkas keluaran digabung per model. Semua angka identik dengan sidecar riset `research/data/R14-pretraining-keluarga.json` (`icl_kurva`, 24 Des 2026). Bobot model tidak ikut dikemas.
