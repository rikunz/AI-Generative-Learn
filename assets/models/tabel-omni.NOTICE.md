# tabel-omni

Tabel bersumber tentang 17 model suara dan omni (terbuka dan tertutup) per 24 Des 2026: organisasi, tanggal, desain,
lisensi, ketersediaan bobot, URL sumber, dan tanggal cek. Dipakai modul M35 (tabel interaktif di `#s-peta-omni`).
Tidak ada bobot model, audio, atau teks berhak cipta di aset ini.

- **Pemilik:** M35 Audio, Speech & Model Omni Real-time (`_swarm/OWNERSHIP.md`). Dikemas builder M35 pada 26 Des 2026.
- **Sumber data:** sidecar riset `research/data/R35-audio-omni.json` → `tabel_omni`. Riset R35 membaca paper arXiv
  (Moshi 2410.00037, Qwen2.5-Omni 2503.20215, Qwen3-Omni 2509.17765, Qwen3.5-Omni 2604.15804, MiniCPM-o 4.5 2604.27393,
  DuplexOmni 2606.09186), metadata API Hugging Face (`https://huggingface.co/api/models/<repo>`: `createdAt`, lisensi,
  `safetensors.total`), kartu model resmi, serta halaman model dan harga resmi OpenAI (developers.openai.com) dan Google
  (aistudio.google.com, ai.google.dev) pada 24 Des 2026. Setiap baris membawa URL sumbernya dan tanggal cek.
- **Lisensi aset:** isinya fakta dan metadata teknis (nama model, organisasi, tanggal, nama lisensi, jumlah parameter dari
  metadata publik), bukan karya berhak cipta pihak lain. Lisensi model masing-masing tercantum di kolom `lisensi`;
  model API tertutup ditulis "syarat layanan API". Jangan membaca kolom `lisensi` sebagai nasihat hukum.
- **Perubahan terhadap sidecar:** (1) kolom `sumber` dipecah dari string bertitik koma menjadi daftar URL;
  (2) dua kolom turunan untuk filter lab: `akses` (`bobot-tersedia` bila kolom `bobot` diawali "ada", `api-tertutup`
  bila lisensi "syarat layanan API", selain itu `belum-ada`) dan `pola` (dibaca dari kolom `desain`: thinker-talker,
  full-duplex, turn-based, speech-to-speech, audio-masuk, lainnya). Nilai lain disalin apa adanya.
- **Catatan ketidakpastian (dari R35 §15):** tanggal rilis `gemini-live-1`, `gemini-live-duplex-1`, dan `gemini-4-live`
  tidak tercantum di halaman yang dibuka (yang pasti hanya statusnya per 24 Des 2026); afiliasi, lisensi, dan bobot
  DuplexOmni belum dicek; repo resmi Qwen3.5-Omni tidak ditemukan lewat pencarian API Hugging Face (pencarian kosong
  bukan bukti mutlak); kolom `tanggal` model terbuka sebagian adalah `createdAt` repositori, bukan tanggal pengumuman.
- **Perintah pembuat:**

  ```bash
  cd modules/m35-audio-omni
  ..\..\.work\venv\Scripts\python.exe code\buat_aset_tabel_omni.py
  ```

  Python 3.12, pustaka standar saja. Ukuran keluaran ±7 KB.
