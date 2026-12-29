# scratchpad-kurva

Hasil pengukuran sendiri untuk `lab-scratchpad` (M25): akurasi penjumlahan dua bilangan n digit pada model bahasa kecil
di CPU, jawaban langsung vs jawaban dengan coretan (scratchpad), dengan interval Wilson 95%, rata-rata token yang
dihasilkan, akurasi per baris coretan, dan tiga contoh keluaran nyata per sel. Disimpan di `VAI.assets['scratchpad-kurva']`.
Bobot model tidak ikut dikemas.

- **Pemilik:** M25 (`_swarm/OWNERSHIP.md`, baris `scratchpad-kurva`). Dikemas builder M25 pada 25 Des 2026.
- **Model sumber:** [`Qwen/Qwen2.5-0.5B`](https://huggingface.co/Qwen/Qwen2.5-0.5B) (base), lisensi **Apache-2.0**,
  snapshot `060db6499f32faf8b98477b0a26969ef7d8b9987` (dari `refs/main` cache Hugging Face lokal), 494.032.768 parameter,
  24 layer. Lisensi dan jumlah parameter dicek riset R25 lewat API Hugging Face (24 Des 2026).
- **Lisensi aset turunan:** angka dan teks keluaran hasil inferensi model Apache-2.0; prompt dan soal dibuat untuk kursus ini.
- **Protokol:** inferensi saja (greedy, tanpa training). Soal: a, b seragam tepat n digit dari `random.Random(100 + n)`,
  30 soal per (n, format); empat contoh few-shot dari `random.Random(7000 + n)`, sama untuk kedua format. Format langsung
  `Q: a + b` / `A: c`; format coretan "pembawa state" (gaya Nye dkk. 2021): tiap baris
  `sisa_a + sisa_b | x+y+carry=s | carry c | result r`, lalu `A: c`. Penilaian: bilangan pertama sesudah `A:` sama dengan
  a + b. Interval Wilson 95% (z = 1,959964). Coretan untuk n ≥ 8 tidak diukur (terlalu mahal untuk CPU; ditandai "tidak
  diukur" di lab, bukan nol).
- **Pustaka dan kondisi:** Python 3.12.10, torch 2.16.0+cpu, transformers 5.27.1; CPU i7-12700H, 4 thread; bobot bf16
  dengan semua hitungan fp32 (pemuat "mixed"), karena fp32 penuh (±2 GB) melebihi batas memori proses 3 GB mesin kursus.
  Potongan 10 soal per proses agar ≤ ±3 menit.
- **Asal angka:** seluruh sel dari pengukuran riset R25 (24 Des 2026, `research/data/R25-reasoning.json` →
  `scratchpad_kurva`, skrip `.work/scratch/riset-M25/scratchpad_exp.py`). Builder M25 menjalankan ulang tiga sel dengan
  `modules/m25-reasoning/code/scratchpad_cpu.py` (protokol identik) pada 25 Des 2026: langsung 2 digit 29/30, langsung
  12 digit 2/30, coretan 2 digit 3/30 dengan akurasi per baris 0,0833 — semuanya identik dengan riset. Ringkasan uji ulang
  tercatat di `meta.uji_ulang_builder`.
- **Perintah pembuat** (dari `modules/m25-reasoning/`):

  ```bash
  ..\..\.work\venv\Scripts\python.exe code\scratchpad_cpu.py --n 2 --fmt state --start 0 --count 10   # satu potongan
  ..\..\.work\venv\Scripts\python.exe code\scratchpad_cpu.py --aggregate code\out\scratchpad_rerun.jsonl
  ..\..\.work\venv\Scripts\python.exe code\buat_aset.py
  ```

  Ukuran berkas 10.040 byte; SHA-256 isi JSON berawalan `e2765c54a0b44191`.
- **Perubahan terhadap sidecar:** tidak ada pada sel. Ditambahkan blok `meta` (model, revisi, lisensi, jumlah layer dan
  parameter, skrip, tanggal, ringkasan uji ulang) dan kolom `format`.
- **Tafsir yang wajib menyertai data ini:** hasil coretan few-shot pada model 0,5B adalah hasil **negatif** (3/30 pada 2
  digit, 0/30 pada 4 dan 6 digit). Yang terbukti hanya sisi "jawaban satu langkah makin sering salah saat soal makin
  panjang" (96,7% → 6,7% dari 2 ke 12 digit). Ini bukan bukti batas teoretis Transformer: penjumlahan bisa dihitung
  paralel (carry-lookahead).
