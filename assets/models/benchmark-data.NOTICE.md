# benchmark-data

Deret skor teratas per benchmark terhadap waktu, dari rilis benchmark sampai jenuh atau diganti versi baru. Dipakai
modul M40 Evaluasi (`lab-kejenuhan`). Tidak ada bobot model, teks soal, atau teks berhak cipta di aset ini.

- **Pemilik:** M40 Evaluasi (`_swarm/OWNERSHIP.md`, baris `benchmark-data`). Dikemas builder M40, 26 Des 2026.
- **Sumber data:** Epoch AI, *Capabilities & benchmarking*, berkas `benchmark_data.zip`
  (https://epoch.ai/data/benchmark_data.zip, CSV bertanggal 24 Des 2026), lewat sidecar riset terverifikasi
  `research/data/R40-evaluasi.json` → `deret_kejenuhan` (titik running max menurut tanggal rilis model) dan
  `umur_benchmark` (pembanding). Plafon = kolom `score_ceiling` di `benchmark_metadata.csv` Epoch.
- **Isi:** 9 seri, 156 titik: HellaSwag, MMLU, MATH level 5, GSM8K, GPQA Diamond, SWE-bench Verified, OTIS Mock AIME,
  FrontierMath (versi 2025-02-28, plafon 0,57, digantikan Tier 1–3 v2), FrontierMath Tier 1–3 v2. Tiap titik:
  `[tanggal rilis model, skor, model, indeks sumber]`; tiap seri: rilis benchmark, skor acak, plafon, umur sampai
  50/80/90% rentang ternormalisasi (dihitung skrip). Ditambah 5 penanda peristiwa bertanggal dari R40 §2.3–§2.4 dan §6.
- **Lisensi:**
  - Seri run Epoch sendiri (GPQA Diamond, MATH level 5, OTIS Mock AIME, SWE-bench Verified, kedua versi FrontierMath):
    **CC BY 4.0**, atribusi "Epoch AI, ‘Capabilities & benchmarking’" (README di `benchmark_data.zip`).
  - Seri MMLU, GSM8K, HellaSwag (`data: "kutipan"`): skor yang dikumpulkan Epoch dari laporan teknis (GPT-4 Technical
    Report, LLaMA, XGen-7B, PaLM, Phi-4, Qwen, Qwen2.5-Coder, Megatron-Turing NLG, GLaM, phi-1.5) dan HELM Stanford
    CRFM (27 titik dari 156; sisanya 129 titik run Epoch). Berkas
    `*_external.csv` Epoch mengikuti lisensi sumber aslinya; aset ini memuat skor itu sebagai **kutipan fakta dengan
    atribusi per titik** (anjuran R40 §7.3). Lisensi data papan HELM tidak dinyatakan di README repositori HELM (dicek
    26 Des 2026); bila kursus didistribusikan komersial, tinjau ulang titik bersumber HELM (7 titik).
- **Sengaja tidak dibundel:**
  - **ARC-AGI-1 dan ARC-AGI-2**: di data Epoch keduanya berasal dari `arc_agi_external.csv` / `arc_agi_2_external.csv`,
    yaitu data papan ARC Prize. Legal Terms ARC Prize hanya mengizinkan pemakaian pribadi/non-komersial tanpa
    reproduksi (FACTS §4, dicek ulang orchestrator 25 Des 2026). Catatan riset R40 §2.3 memberi label "epoch" pada titik
    ARC-AGI-2; label itu keliru karena berkasnya `*_external`.
  - **HLE**: titik berasal dari `hle_external.csv` tanpa kolom sumber, sehingga lisensinya tidak jelas
    (FOUNDATION-SPEC §5: sumber tanpa lisensi jelas tidak dipakai). Skor teratas HLE (0,548) hanya dikutip di prosa.
- **Perubahan terhadap sidecar:** tiga seri di atas dibuang; nama tampilan diseragamkan (GPQA Diamond, FrontierMath
  (versi 2025-02-28), FrontierMath Tier 1–3 v2); titik dikompres menjadi array dengan kamus sumber; ditambah `umur`
  per ambang, `meta`, `peristiwa`. Umur 50/80/90% delapan seri yang juga ada di `umur_benchmark` cocok persis.
- **Perintah pembuat:**

  ```bash
  cd modules/m40-evaluasi
  ../../.work/venv/Scripts/python.exe -I code/buat_aset.py
  ```

  Python 3.12, hanya pustaka standar. Keluaran ±13,6 kB. Keluaran pemeriksaan lengkap ada di `code/README.md`.
- **Masa berlaku:** benchmark baru dirilis dan diberi versi dalam hitungan bulan. Angka di halaman menyebut tanggal
  24 Des 2026; perbarui dengan mengunduh ulang `benchmark_data.zip`, memperbarui sidecar R40, lalu menjalankan skrip.
