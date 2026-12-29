# NOTICE — aset `gpt2-wpe`

- **Isi:** ringkasan tabel embedding posisi terlatih GPT-2 small (`wpe.weight`, 1024 × 768), bukan bobot aslinya. Disimpan di `VAI.assets['gpt2-wpe']` (format `gpt2-wpe-v1`):
  - `evr`: varians dijelaskan PC1–PC10 (PCA dipusatkan, SVD float64), 5 desimal; `evrTanpa0`: 3 PC pertama bila posisi 0 dibuang;
  - `pca3`: koordinat 3 komponen utama untuk 1024 posisi (3 desimal), dengan **konvensi tanda: koordinat posisi 0 positif di tiap komponen** (tanda vektor singular sembarang);
  - `gantiTanda`: jumlah pergantian tanda PC1, PC2, PC3 sepanjang 1024 posisi;
  - `norms`: norma 1024 baris (3 desimal);
  - `cos`: matriks cosine 256 × 256 antara posisi 0, 4, …, 1020, dikuantisasi int8 = `round(127·cos)` (base64; galat maksimum 0,0039);
  - `anchors`: 7 baris cosine penuh (posisi 0, 1, 100, 256, 512, 768, 1023 terhadap 1024 posisi), int16 = `round(32767·cos)` (base64);
  - `sin`: pembanding sinusoidal Vaswani dkk. (d = 768, base 10.000, posisi 0–1023): varians 10 PC, jumlah komponen untuk 90% varians, pergantian tanda, dan 3 komponen PCA (float32, 3 × 768, base64) yang dipakai lab untuk memproyeksikan PE yang dihitung di browser.
  Dipakai M11: `lab-gpt2-posisi-nyata` dan panel GPT-2 di `lab-peta-kemiripan`.
- **Model sumber:** [`openai-community/gpt2`](https://huggingface.co/openai-community/gpt2), berkas `model.safetensors`, revisi `607a30d783dfa663caf39e06633721c8d4cfcd7e` (dari cache kursus `.work/cache/hf`, diunduh agen riset 24 Des 2026). Hanya tensor `wpe.weight` yang dibaca (dengan `safetensors.safe_open`, tanpa memuat model).
- **Lisensi:** MIT (field lisensi repositori `openai-community/gpt2` di Hugging Face; dicek riset M06, M10, dan verifikator R11 lewat API, 24 Des 2026). Aset ini hasil analisis bobot model (statistik turunan), bukan salinan bobot.
- **Tanggal dibuat:** 25 Desember 2026.
- **Pustaka:** Python 3.12, numpy 2.5.5, safetensors 0.8.0, huggingface_hub 2.8.0 (hanya `hf_hub_download(..., local_files_only=True)` untuk menemukan berkas di cache). CPU; ±1–2 detik (satu mesin, beban paralel).
- **Perintah pembuat** (dari `modules/m11-posisi/`): `set HF_HUB_OFFLINE=1` lalu `..\..\.work\venv\Scripts\python.exe code\analisis_wpe_gpt2.py`. Opsi `--check` hanya mencetak analisis tanpa menulis berkas.
- **Verifikasi (keluaran skrip, 25 Des 2026):** varians PC1–PC3 = 0,33411 / 0,32350 / 0,24628 (jumlah 0,9039; tanpa posisi 0: 0,9106); pergantian tanda 7 / 7 / 1; norma posisi 0 = 9,876, median 3,372, posisi 1023 = 0,118; cos(100, 101) = 0,9990, cos(100, 1000) = −0,4120; koordinat posisi 0 = (0,4448; 0,991; 3,1319). Semua cocok dengan sidecar `research/data/R11-posisi.json` (`gpt2_wpe`) dan dengan Yedidia (LessWrong, 21 Jul 2023: "a three-dimensional subspace is enough to explain 90% of the variance"). Pembanding sinusoidal: 3 PC = 0,2565, 137 komponen untuk 90%. Selftest halaman (`VAI.m11.selftest()`) memeriksa ulang angka-angka ini dari aset di browser.
- **Ukuran berkas:** 145.998 byte (anggaran aset 1,5 MB). SHA-256 berkas: `0b0e6e8bf1e9d6dc86a34196c1f6fa58a738f430bd5158d51507f6b9958256b1`.
- **Perubahan:** tidak ada penyuntingan tangan; isi persis keluaran skrip. Bobot model tidak ikut dikemas.
- **Catatan pemakaian:** komponen PCA adalah arah varians terbesar di tabel posisi, bukan "fitur" yang dipakai model secara terpisah. Penjelasan bahwa baris 1023 nyaris tidak terlatih (norma 0,118) karena hampir tidak menerima gradien adalah dugaan, belum diverifikasi.
