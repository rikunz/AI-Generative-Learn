# leaderboard-snapshot

Snapshot bertanggal papan publik yang **berlisensi terbuka**: Epoch Capabilities Index (ECI) beserta harga daftar resmi
vendor, dan papan Arena teks. Dipakai M40 Evaluasi (`lab-kapabilitas-biaya-3d`, tabel Arena di `s-arena`) dan M45
Ekonomi & pemilihan model (mode pembanding "per token"). Tidak ada bobot model atau teks berhak cipta di aset ini.

- **Pemilik:** M40 Evaluasi (`_swarm/OWNERSHIP.md`, baris `leaderboard-snapshot`, dipakai juga M45). Dikemas builder
  M40, 26 Des 2026.
- **Isi `eci`:** 292 model (rilis 23 Feb 2023 sampai 21 Des 2026) dari `epoch_capabilities_index/eci_scores.csv` di
  `benchmark_data.zip` Epoch AI (unduhan riset R40, 24 Des 2026): nama, organisasi, tanggal rilis, ECI, CI 95%
  (asimetris; kosong untuk dua jangkar skala Claude 3.5 Sonnet = 130 dan GPT-5 = 150), akses, kelompok akses.
  22 model bertanda `snapshot: true` adalah baris sidecar riset `snapshot_kapabilitas_biaya`; nilainya dicocokkan skrip
  dengan CSV (ECI, CI, tanggal, kelompok identik). 13 di antaranya membawa `harga`: harga daftar per 1 juta token
  input/output dari halaman harga resmi (OpenAI developers.openai.com, Anthropic platform.claude.com, Google
  ai.google.dev, DeepSeek api-docs.deepseek.com; dibaca 24 Des 2026), dan harga campuran 3:1 = (3·input + output)/4.
- **Isi `arena`:** 25 baris teratas papan teks Arena (dulu LMArena/Chatbot Arena; berganti nama 28 Jan 2026),
  konfigurasi `text_style_control`, split `latest`, kategori overall, terbit 23 Des 2026, dari dataset
  `lmarena-ai/leaderboard-dataset` (datasets-server Hugging Face, dibaca 24 Des 2026): peringkat, model, organisasi,
  lisensi model, rating, CI 95% (= rating ± 1,96·√variance), jumlah suara, rank UB. Papan lengkap memuat 434 model.
- **Lisensi:** ECI Epoch AI: **CC BY 4.0** (atribusi "Epoch AI, Epoch Capabilities Index"). Dataset Arena: **CC BY 4.0**
  (kartu dataset HF, diperbarui 2026-12-24T04:11Z; atribusi Arena). Harga daftar: fakta dari halaman resmi vendor,
  dicantumkan dengan URL dan tanggal.
- **Sengaja tidak dibundel:** angka Artificial Analysis (indeks, biaya per tugas, waktu per tugas) dan ARC Prize
  (skor dan biaya per tugas). Terms of Use Artificial Analysis §2.1–2.2 dan Legal Terms ARC Prize hanya mengizinkan
  pemakaian pribadi/non-komersial tanpa reproduksi (dicek riset R40, 24 Des 2026). Halaman modul mengutip beberapa
  angka itu di prosa dengan tautan dan tanggal.
- **Catatan baris:** GPT-Ada berakses "Limited access" tanpa harga; Gemini Helium berkelompok "Other" (akses "Unknown"
  di data Epoch walau GA di Gemini API sejak 18 Des 2026); ECI "DeepSeek V4.1 Flash 1017" diukur pada versi 1017,
  sedangkan harganya milik alias `deepseek-flash` yang kini dilayani V4.1-Flash-1214 (off-peak, cache miss); harga
  Claude Haiku 5.5 berlaku untuk prompt ≤ 100.000 token; harga Gemini dari baris pertama tier Standard.
- **Perintah pembuat:**

  ```bash
  cd modules/m40-evaluasi
  ../../.work/venv/Scripts/python.exe -I code/buat_aset.py [path/eci_scores.csv]
  ```

  Python 3.12, hanya pustaka standar. Keluaran ±58 kB. Skrip menghitung ulang garis depan Pareto (Claude Haiku 5.5,
  GPT-6.1 Terra, GPT-6.2 Sol, Gemini 4 Neon, Claude Opus 5.6) dan rank UB Arena (cocok dengan kolom dataset).
- **Masa berlaku:** papan berubah harian dan harga berubah bulanan. Setiap pemakaian menyebut tanggal 24 Des 2026
  (Arena: terbit 23 Des 2026).
