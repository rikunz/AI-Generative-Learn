# tabel-moe

Tabel bersumber tentang 29 model Mixture of Experts (Desember 2023 – Desember 2026) dan 11 preset kalkulator parameter.
Dipakai oleh modul M19 (`lab-kalkulator-moe`, `lab-tren-sparsity`, hero). Tidak ada bobot model di aset ini.

- **Pemilik:** M19 Mixture of Experts (`_swarm/OWNERSHIP.md`). Dikemas builder M19 pada 25 Des 2026.
- **Sumber data:** sidecar riset `research/data/R19-mixture-of-experts.json` → `tabel_moe` (29 baris). Riset M19 membaca
  `config.json` resmi (`https://huggingface.co/<repo>/raw/main/config.json`), metadata API (`https://huggingface.co/api/models/<repo>`,
  field `safetensors.total`, `createdAt`, lisensi), kartu model, dan paper pada 24 Des 2026. Setiap baris membawa `repo`, `url`,
  `sumber_resmi`, dan tanggal baca 24 Des 2026.
- **Preset kalkulator:** dihitung `modules/m19-mixture-of-experts/code/hitung_aktif.py` dari config.json resmi yang disalin di
  `code/data/konfig_moe.json`. Sembilan preset cocok persis dengan `safetensors.total` (Kimi K2: selisih 3.416 parameter,
  tidak diselidiki). Dua preset 2026 (DeepSeek-V4-Pro, Kimi K3) bertanda `kasar`: total dari metadata, parameter expert routed
  dari jumlah parameter ber-dtype `I8`/`U8` di metadata API (sama persis dengan L_moe·E·3·d·f), sisanya dianggap bagian bersama.
- **Lisensi:** isi aset berupa angka faktual dan metadata teknis (jumlah expert, ukuran dimensi, jumlah parameter, tanggal, nama
  lisensi) dari repositori resmi, bukan bobot atau teks berhak cipta. Lisensi model masing-masing tercantum di kolom `lisensi_hf`
  (apache-2.0, mit, other, atau kosong bila API tidak menyebutnya). Repositori Llama 4 resmi bergerbang; config dan metadatanya dari
  mirror `unsloth` (ditandai di kolom `catatan`).
- **Perubahan terhadap sidecar:** (1) kolom `url` ditambahkan; (2) catatan Gemma 4 26B-A4B diperbarui: cabang MLP padat
  (`intermediate_size` 2112) berjalan paralel dengan blok MoE, terkonfirmasi dari `Gemma4TextDecoderLayer.forward`
  (transformers 5.27.1) menurut log verifikasi R19 butir 17. Selain itu nilai disalin apa adanya.
- **Perintah pembuat:**

  ```bash
  cd modules/m19-mixture-of-experts
  ..\..\.work\venv\Scripts\python.exe code\hitung_aktif.py
  ..\..\.work\venv\Scripts\python.exe code\buat_tabel_moe.py
  ```

  Python 3.12, numpy tidak diperlukan; hanya pustaka standar. Ukuran keluaran ±25 KB.
- **Catatan tanggal:** `repo_dibuat` = `createdAt` repositori Hugging Face, bukan tanggal pengumuman resmi. Angka total/aktif
  resmi adalah pembulatan vendor; kolom `*_hitung` adalah aritmetika dari config.
