# tabel-embodied

Tabel bersumber tentang 30 world model, model vision-language-action (VLA), world action model (WAM), dan kebijakan
robot penting dari World Models (2018) sampai GR00T 2 (Nov 2026), dengan status per 24 Des 2026. Dipakai oleh modul M37
(`lab-peta-embodied`). Tidak ada bobot model, teks berhak cipta, gambar, atau angka papan peringkat di aset ini.

- **Pemilik:** M37 World model & VLA (`_swarm/OWNERSHIP.md`, baris `tabel-embodied`; bukan aset pra-gelombang).
  Dikemas builder M37 pada 26 Des 2026.
- **Sumber data:** sidecar riset `research/data/R37-world-model-vla.json` → `tabel_embodied.rows` (30 baris). Agen riset
  R37 membuka ulang setiap baris pada 24 Des 2026: paper arXiv (tanggal versi pertama lewat API arXiv), blog resmi
  (Google DeepMind, Figure, NVIDIA, Generalist AI), README resmi (openpi, Isaac-GR00T), metadata API Hugging Face
  (lisensi dan `safetensors.total`) dan API GitHub (lisensi repositori). Verifikator independen mencocokkan lisensi,
  ukuran, tanggal, dan hitungan vektor uji (log verifikasi R37). Koreksi verifikator yang sudah masuk sidecar: tanggal
  GR00T N1.7 = `2026-07` (rilis General Availability), bukan tanggal pembuatan repo Hugging Face.
- **Kolom:** `nama`, `organisasi`, `tanggal` (ISO; bulan saja bila hanya bulan yang dinyatakan), `jenis`, `keluaran`
  (desain keluaran aksi atau prediksi, satu kalimat), `ukuran` (angka paper/blog atau safetensors HF; "tidak diungkap" =
  vendor tidak menyebutkan; "—" = tidak dinyatakan sumber), `lisensi`, `bobot` (`terbuka`, `kode terbuka`,
  `kode diumumkan (Des 2026)`, `terbatas`, `tertutup`, `tidak dicek`), `url` (sumber primer), `dicek` (2026-12-24).
- **Lisensi:** isi aset berupa fakta bibliografis dan metadata teknis (nama model, organisasi, tanggal, nama lisensi,
  jumlah parameter, frekuensi kendali yang dilaporkan) yang dirangkum dengan kata-kata sendiri oleh agen riset kursus.
  Angka sukses dan klaim kinerja tidak dibundel sebagai data; halaman mengutipnya di prosa dengan label "dinyatakan resmi".
- **Perubahan terhadap sidecar:** tidak ada pada baris. Ditambahkan blok `meta` (sumber, tanggal, daftar kolom, nilai
  bobot yang sah, catatan cara membaca, tanggal pengemasan, nama skrip) dan kolom `format`.
- **Perintah pembuat:**

  ```bash
  cd modules/m37-world-model-vla
  ..\..\.work\venv\Scripts\python.exe code\buat_aset_tabel.py
  ```

  Python 3.12.10, hanya pustaka standar. Keluaran 10.581 byte. Skrip memeriksa bahwa setiap baris punya 10 kolom
  berurutan, nilai `bobot` sah, URL https, dan tanggal cek 2026-12-24, lalu mencocokkan hitungan dengan vektor uji
  R37 §7.5 (30 baris; `terbuka` 12, `tertutup` 9, `terbatas` 4; `jenis` mengandung "VLA" 15, "world model" 11; tepat
  "WAM" 2; tanggal 2026 = 8; terbuka dan tanggal ≥ 2025 = 9).
- **Masa berlaku:** bidang ini berganti dalam hitungan bulan. Setiap angka di halaman menyebut tanggal 24 Des 2026;
  perbarui dengan menjalankan ulang riset R37 lalu skrip ini.
