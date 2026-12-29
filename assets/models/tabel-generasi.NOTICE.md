# tabel-generasi

Tabel bersumber tentang 30 model generasi gambar dan video (Desember 2023 – Desember 2026): 22 berbobot terbuka dan 8 tertutup,
masing-masing dengan pola arsitektur (a token diskret AR, b kepala diffusion kecil, b2 diffusion di dalam backbone LLM,
c LLM sebagai text encoder), ukuran, lisensi, inti teknis, URL sumber, dan tingkat keyakinan. Tidak ada bobot model di aset ini.
Dipakai modul M36 (`#s-tiga-pola`, tabel "Peta model per pola", dan panel `lab-tiga-pola-3d`).

- **Pemilik:** M36 Generasi multimodal (`_swarm/OWNERSHIP.md`). Dikemas builder M36 pada 26 Des 2026.
- **Sumber data:** sidecar riset `research/data/R36-generasi-multimodal.json` → kunci `tabel_generasi` (30 baris, tanggal riset
  24 Des 2026). Tiap baris membawa `sumber` (URL arXiv, kartu model, atau dokumen vendor) dan `keyakinan`:
  "dicek" = sumber primer dibuka riset M36; "R14/R16/R19" = angka dari riset kursus tetangga AI Image bertanggal 24 Des 2026
  yang membuka sumber primernya (beberapa baris menunjuk berkas riset itu, bukan URL publik).
- **Lisensi isi:** angka faktual dan metadata teknis (ukuran, nama lisensi, tanggal rilis, kutipan pendek dari dokumen resmi
  dengan atribusi), bukan bobot atau teks berhak cipta yang panjang. Lisensi model masing-masing tercantum di kolom `lisensi`
  sebagaimana dicatat riset; dua baris (HyperCLOVA X 8B Omni, Dynin-Omni) bertanda "belum dibaca".
- **Perubahan terhadap sidecar:** tidak ada perubahan nilai. Ditambahkan pembungkus `format` (`tabel-generasi-v1`) dan `meta`
  (`sumber`, `tanggal`, `pola`, `kolom`); 11 kolom per baris diperiksa lengkap oleh skrip pembuat.
- **Catatan yang perlu diketahui pemakai:** baris Gemini Omni Flash menulis keyakinan "dicek (tanggal: TechCrunch)"; log verifikasi
  R36 (24 Des 2026) kemudian mencocokkan tanggal 2026-05-19 dengan metadata `datePublished` blog resmi. Kolom `pola` model tertutup
  hanya diisi bila vendor menyatakannya ("tidak diungkap" bila tidak).
- **Perintah pembuat:**

  ```bash
  cd modules/m36-generasi-multimodal/code
  ..\..\..\.work\venv\Scripts\python.exe buat_tabel_generasi.py
  ```

  Python 3.12, pustaka standar saja. Keluaran: `assets/models/tabel-generasi.js` (±10 KB), mengisi `VAI.assets['tabel-generasi']`.
