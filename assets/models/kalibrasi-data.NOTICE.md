# kalibrasi-data

Logit empat opsi jawaban (" A", " B", " C", " D") dari tiga model bahasa kecil pada 300 soal pilihan ganda MMLU yang sama,
hasil inferensi CPU (bukan training). Dipakai M30 `lab-kalibrasi` (diagram reliabilitas, ECE, temperature scaling) dan
Gambar 30.3. Tidak ada bobot model dan tidak ada teks soal di aset ini: hanya logit, indeks kunci jawaban, indeks subjek,
dan nomor baris MMLU.

- **Pemilik:** M30 Halusinasi & kalibrasi (`_swarm/OWNERSHIP.md`). Dikemas builder M30 pada 26 Des 2026.
- **Pengukuran:** riset M30 pada 24 Des 2026 di mesin pembuat kursus (CPU i7-12700H, 4 thread, transformers 5.27.1,
  torch 2.16.0+cpu). Prompt zero-shot standar MMLU: `The following are multiple choice questions (with answers) about {subjek}.`
  lalu soal, opsi A–D, dan `Answer:`. Logit dihitung hanya untuk empat token huruf berawalan spasi
  (`W[huruf] @ h_terakhir`, `h` = `last_hidden_state` sesudah norm akhir), disimpan 4 desimal.
  Skrip: `modules/m30-halusinasi/code/kalibrasi_cpu.py` (salinan dari skrip riset `kal_measure.py`).
- **Model sumber:**

  | Seri | Repo | Revisi | dtype | Lisensi |
  |---|---|---|---|---|
  | `qwen05` | [Qwen/Qwen2.5-0.5B](https://huggingface.co/Qwen/Qwen2.5-0.5B) (base) | `060db6499f32faf8b98477b0a26969ef7d8b9987` | bfloat16 | Apache-2.0 |
  | `smol` | [HuggingFaceTB/SmolLM2-135M](https://huggingface.co/HuggingFaceTB/SmolLM2-135M) (base) | `93efa2f097d58c2a74874c7e644dbc9b0cee75a2` | float32 | Apache-2.0 |
  | `smol-inst` | [HuggingFaceTB/SmolLM2-135M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct) | `12fd25f77366fa6b3b4b768ec3050bf629380bac` | float32 | Apache-2.0 |

  Lisensi SmolLM2 dan `cais/mmlu` dicek ulang builder lewat API Hugging Face pada 26 Des 2026 (`license: apache-2.0`,
  `license: mit`). Qwen2.5-0.5B dijalankan bfloat16 karena float32 melampaui batas memori 3 GB per proses di mesin pembuat.
- **Data soal:** [cais/mmlu](https://huggingface.co/datasets/cais/mmlu) revisi `c30699e8356da336a370243923dbaf21066bb9fe`,
  `all/test-00000-of-00001.parquet` (14.042 soal, 57 subjek, lisensi MIT). Sampel `numpy.random.RandomState(30).choice(14042, 300,
  replace=False)`, diurutkan; 55 subjek muncul di sampel. Atribusi: Hendrycks dkk., *Measuring Massive Multitask Language
  Understanding* (ICLR 2021).
- **Isi aset:** `soal` (kunci 0–3, indeks subjek, nama subjek, nomor baris MMLU) sekali untuk ketiga seri, lalu per seri `logits`
  [300][4] dan `ringkasan` dari sidecar riset (`research/data/R30-halusinasi.json` → `kalibrasi_data`).
- **Verifikasi builder (26 Des 2026):** `code/buat_aset.py` menghitung ulang akurasi, rata-rata keyakinan, ECE (10 bin), NLL,
  Brier, AURC, sebaran prediksi, T* (semua soal) dan T* (soal genap) dari logit 4 desimal dengan `project/llm_mini/calibration.py`;
  semuanya sama dengan sidecar (Qwen: akurasi 0,4600, ECE 0,0926, T* 1,68; SmolLM2 base 0,2433 / 0,0551; Instruct 0,2667 / 0,4662).
  `code/kalibrasi_cpu.py` dijalankan ulang pada sebagian soal untuk memastikan logit dapat direproduksi (lihat `code/README.md`).
- **Perintah pembuat** (dari folder modul):

  ```bash
  ..\..\.work\venv\Scripts\python.exe -I code\buat_aset.py
  ```

  Ukuran keluaran ±37 KB.
- **Batas tafsir:** angka ini bukan skor resmi model mana pun. Hasilnya bergantung pada format prompt zero-shot; SmolLM2-135M-Instruct
  memilih "A" pada 299 dari 300 soal (bias posisi), dan kedua SmolLM2 berada di tingkat tebak acak.
