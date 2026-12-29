# tabel-regulasi

Tabel bersumber tentang kewajiban regulasi AI per yurisdiksi dengan tanggal berlaku, peran yang terkena
(pengembang aplikasi atau pembuat model), status, dan URL rujukan, status per 24 Des 2026. Dipakai modul M43
(lab `#lab-peta-regulasi`). Aset ini bukan nasihat hukum.

- **Pemilik:** M43 Safety, Alignment, Keamanan & Regulasi (`_swarm/OWNERSHIP.md`). Dikemas builder M43 pada 26 Des 2026.
- **Sumber data:** sidecar riset `research/data/R43-safety-regulasi.json` → `tabel_regulasi` (22 baris, 6 vektor uji).
  Teks resmi dibaca riset bila terbuka: PE-CONS 30/26 (teks final Digital Omnibus on AI,
  https://data.consilium.europa.eu/doc/document/PE-30-2026-INIT/en/pdf), cermin AI Act Pasal 50 dan 113
  (https://artificialintelligenceact.eu/article/50/, /article/113/), dan UU No. 27 Tahun 2022 (JDIH BPK,
  https://peraturan.bpk.go.id/Details/229798/uu-no-27-tahun-2022). Selebihnya analisis firma hukum dan pemberitaan,
  sebagaimana kolom `catatan` tiap baris (mis. SB 53, RAISE Act, aturan pelabelan Tiongkok, AI Basic Act Korea,
  PP 33/2026, status Perpres AI per 26 Nov 2026 dari Bisnis.com).
- **Lisensi aset:** fakta hukum dan metadata publik (nama instrumen, pasal, tanggal, status) beserta URL rujukan.
  Menurut UU 28/2014 Pasal 42 huruf b, tidak ada hak cipta atas peraturan perundang-undangan (bunyi pasal dicek
  builder M03, aset teks-uu28-2014); aset ini pun hanya meringkasnya. Tafsir ini bukan nasihat hukum.
- **Perubahan terhadap sidecar:** tidak ada pada baris dan vektor uji (disalin apa adanya). Ditambah `lajur`
  (urutan yurisdiksi untuk linimasa) dan `meta.aturan_aktif` (aturan hitung lab: aktif bila tanggal berlaku ≤ D,
  peran cocok, status `berlaku`/`akan_berlaku`, plus `sukarela`/`pedoman` bila sakelar "ikut pedoman" aktif;
  peran "semua" = peran tidak kosong).
- **Catatan ketidakpastian (R43 §15):** nomor Regulation (EU) 2026/1744 serta tanggal publikasi (24 Jul 2026) dan
  berlaku (27 Jul 2026) dari sumber sekunder karena EUR-Lex tidak terbuka; tanggal berlaku PP 33/2026 bertentangan
  antarsumber (`tanggal_berlaku: null`); lembaga PDP belum terbentuk per pemberitaan Sep 2026; Perpres AI masih
  rancangan; rincian SB 53, RAISE, Tiongkok, dan Korea dari analisis hukum (teks resmi tidak dibuka).
- **Perintah pembuat:**

  ```bash
  cd modules/m43-safety-regulasi
  ../../.work/venv/Scripts/python.exe code/buat_aset.py
  ```

  Python 3.12, pustaka standar saja. Ukuran keluaran 13.835 byte.
