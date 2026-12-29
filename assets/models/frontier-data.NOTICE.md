# frontier-data

Data frontier berlabel untuk M44 *Bedah Model Frontier: Mengapa Mereka Kuat*: tabel klaim tentang model
frontier dengan tiga label (dinyatakan resmi, diukur pihak ketiga, spekulasi), matriks keterbukaan vendor,
kisi bukti enam alasan, linimasa rilis, snapshot tier (harga resmi + ECI + Arena), dan garis depan ECI
terbuka vs tertutup. Tidak ada bobot model, gambar, atau teks berhak cipta panjang di aset ini.

- **Pemilik:** M44 (`_swarm/OWNERSHIP.md`, baris `frontier-data`; tidak bertanda pra-gelombang). Dikemas builder
  M44, 26 Des 2026.
- **Sumber:** `research/data/R44-frontier-2026.json`, sidecar riset R44 berstatus final (riset dan verifikasi
  independen 24 Des 2026). Setiap baris membawa URL dokumen primer dan tanggal; dokumen dibuka riset R44 dan
  verifikatornya pada 24 Des 2026.
- **Isi (dataset sidecar, nama kunci dipertahankan):**
  - `klaim_berlabel.baris` — 112 klaim (71 resmi, 21 terukur, 20 spekulasi; 45 bertanda `kuis`): keluarga,
    aspek, klaim (parafrase Indonesia), label, kutipan pendek berbahasa Inggris atau asal-usul spekulasi,
    sumber, URL, tanggal sumber, tanggal dicek, penjelasan.
  - `matriks_keterbukaan` — 8 vendor × 7 aspek (arsitektur, jumlah parameter, data, compute, post-training,
    evaluasi, keselamatan), status rinci / singkat / tidak, keterangan dan URL per sel.
  - `enam_alasan` — 6 alasan × 6 keluarga, kekuatan bukti 0/1/2 dengan kutipan, URL, tanggal per sel.
  - `linimasa_rilis` — 71 rilis Jan 2025 – Des 2026 dari changelog resmi OpenAI, Anthropic, Google dan repo
    Hugging Face / arXiv lab terbuka (tanggal lab terbuka = `createdAt` repo HF kecuali disebut lain).
  - `snapshot_tier` — 13 model dari 4 keluarga: harga daftar per 1 juta token dari halaman harga resmi,
    ECI dan CI 95% dari Epoch AI, rating Arena dan CI 95% dari dataset Arena.
  - `frontier_terbuka_tertutup` — running maximum ECI kelompok "Closed weights" (25 titik) dan "Open weights"
    (24 titik) sejak 2023, serta 19 selisih waktu sejak 2024.
  - `asia_tenggara` — 4 inisiatif regional dari riset R01 (tidak diverifikasi ulang R44).
  - `kuis_urutan` — 15 id klaim berselang resmi–terukur–spekulasi.
  - `vektor_uji` sidecar **tidak** dikemas; selftest lab memakai nilai R44 §7 yang ditulis di `labs.js`.
- **Lisensi data papan:** ECI Epoch AI (`https://epoch.ai/data/eci_scores.csv`) **CC BY 4.0**, atribusi
  "Epoch AI". Dataset Arena (`lmarena-ai/leaderboard-dataset`, konfigurasi `text_style_control`, terbit
  23 Des 2026) **CC BY 4.0**, atribusi Arena. Harga daftar: fakta dari halaman resmi vendor dengan URL dan tanggal.
  Klaim lain adalah kutipan pendek beratribusi dari dokumen primer, dipakai untuk kursus non-komersial.
- **Sengaja tidak dibundel sebagai data plot:** angka Artificial Analysis dan ARC Prize. Terms of Use keduanya
  hanya mengizinkan pemakaian pribadi/non-komersial tanpa reproduksi (dicek riset R40, 24 Des 2026). Empat klaim
  (K039, K063, K105, K106) memuat satu-dua angka itu sebagai kalimat kutipan bertautan; lab menampilkannya hanya
  sebagai teks.
- **Koreksi terhadap sidecar** (diterapkan skrip, tercatat di `meta.koreksi` aset):
  1. K049 `sumber`: nama penulis "(J. Kaplan)" dihapus. R44 §15 mencatat nama itu tidak terverifikasi di halaman
     tulisan Anthropic, dan verifikator sudah menghapusnya dari §13.
  2. K095 `penjelasan` dan K096 `kutipan`: "sejak 2024 … 1–7,5 bulan" / "2024–2026 … 1–7,5 bulan" diganti
     "sejak 2025: 1,1–7,5 bulan (median 5,7; 13 titik); pada April–Juni 2024 masih 13–15 bulan". Dataset
     `frontier_terbuka_tertutup.selisih` di sidecar yang sama mencatat Mixtral 8x22B 13,1, Llama 3-70B 13,2,
     dan Qwen2-72B 14,8 bulan (2024); ringkasan R44 §0 dan §2.6 sendiri sudah menulis "sejak 2025".
- **Perintah pembuat:**

  ```bash
  cd modules/m44-frontier-2026
  ../../.work/venv/Scripts/python.exe -I code/buat_aset.py
  ../../.work/venv/Scripts/python.exe -I code/validasi_frontier.py ../../assets/models/frontier-data.js
  ```

  Python 3.12.10, hanya pustaka standar. Keluaran ±107 kB (JSON ringkas di dalam skrip klasik yang mengisi
  `VAI.assets['frontier-data']`). Skrip menghitung ulang vektor uji R44 §7; semuanya cocok.
- **Masa berlaku:** lineup, harga, dan papan berubah dalam hitungan minggu. Setiap angka di halaman menyebut
  tanggal 24 Des 2026 (Arena: terbit 23 Des 2026).
