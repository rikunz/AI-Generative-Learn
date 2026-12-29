# tabel-alternatif

Tabel bersumber tentang 16 keluarga arsitektur di luar Transformer autoregresif (SSM, RNN generasi baru, diffusion
language model, recurrent depth dan loop, memori saat inferensi, model tingkat byte, prediksi di ruang embedding, dan
satu baris "model tertutup"), dengan status per 24 Des 2026. Dipakai oleh modul M21 (`lab-peta-status`). Tidak ada bobot
model, teks berhak cipta, atau gambar di aset ini.

- **Pemilik:** M21 Arsitektur alternatif (`_swarm/OWNERSHIP.md`, baris `tabel-alternatif`). Dikemas builder M21 pada
  25 Des 2026.
- **Sumber data:** sidecar riset `research/data/R21-arsitektur-alternatif.json` → `tabel_status` (16 baris). Agen riset
  R21 membaca abstrak arXiv (tanggal versi pertama lewat API arXiv), `config.json` dan metadata API Hugging Face
  (`createdAt`, lisensi), blog resmi (Thinking Machines, Google Research), model card resmi (DiffusionGemma), dan analisis
  ARC Prize pada 24 Des 2026, lalu agen verifikasi independen mencocokkan hitungannya (log verifikasi R21). Setiap baris
  membawa kolom `url` (sumber primer) dan `dicek` (2026-12-24); baris `model-tertutup` sengaja tanpa URL karena tidak ada
  sumber resmi.
- **Kolom:** `id`, `keluarga`, `sumbu` (enam sumbu perubahan + "tidak diketahui"), `gagasan` (satu kalimat), `paper`
  (judul, arXiv ID, tanggal versi pertama), `status` (`riset`, `bobot-terbuka-riset`, `dikirim-hibrida`, `dikirim-api`,
  `dikirim-bobot-terbuka`, `eksperimental`, `tidak-diketahui`), `label_bukti`, `bukti`, `url`, `dicek`.
- **Lisensi:** isi aset berupa fakta bibliografis dan metadata teknis (judul paper, arXiv ID, tanggal, nama lisensi model,
  jumlah layer) yang dirangkum dengan kata-kata sendiri oleh agen riset kursus. Tidak ada angka dari papan peringkat
  berlisensi terbatas yang dibundel; angka ARC Prize hanya dikutip sebagai ringkasan satu kalimat dengan tautan ke
  sumbernya, sesuai aturan FOUNDATION-SPEC §5.
- **Perubahan terhadap sidecar:** tidak ada pada baris. Ditambahkan blok `meta` (sumber, tanggal, catatan dari sidecar,
  tanggal pengemasan, nama skrip, daftar status) dan kolom `format`.
- **Perintah pembuat:**

  ```bash
  cd modules/m21-arsitektur-alternatif
  ..\..\.work\venv\Scripts\python.exe code\buat_aset_tabel.py
  ```

  Python 3.12, hanya pustaka standar. Keluaran ±11,7 KB. Skrip memeriksa bahwa setiap baris punya status sah, tanggal
  cek 2026-12-24, dan URL (kecuali baris `tidak-diketahui`), lalu mencetak hitungan per status dan per sumbu yang sama
  dengan vektor uji R21 §7.5 (16 baris; `bobot-terbuka-riset` 5, `dikirim-bobot-terbuka` 3, `riset` 3,
  `dikirim-hibrida` 2, `dikirim-api` 1, `eksperimental` 1, `tidak-diketahui` 1).
- **Masa berlaku:** status berubah dalam hitungan bulan. Setiap angka di halaman menyebut tanggal 24 Des 2026; perbarui
  dengan menjalankan ulang riset R21 lalu skrip ini.
