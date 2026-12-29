# log-swarm-kursus

Data operasi swarm agent yang membangun kursus ini dan dua kursus tetangga: durasi agent riset dan build per modul,
jumlah tool call, ringkasan gelombang (run, jumlah agent, menit jam-dinding), dan insiden beserta perbaikannya.
Dipakai oleh modul M33 (`lab-antrean-jalur`: preset dan mode durasi dari log; bagian `s-studi-kasus-swarm`).

- **Pemilik:** M33 Harness & multi-agent (`_swarm/OWNERSHIP.md`). Dikemas builder M33 pada 26 Des 2026.
- **Sumber data:**
  - `research/data/R33-harness-agent.json` (sidecar riset R33, 24 Des 2026): kunci `log_riset_ai_voice` (13 modul,
    `../AI Voice/_swarm/PLAN.md` §5), `log_build_ai_voice` (20 modul, idem), `log_build_ai_image` (22 modul,
    `../AI Image/_swarm/PLAN.md` §6), `log_gelombang_aigen` (riset gelombang 1–4 proyek ini), `insiden_swarm` (10 insiden).
  - `_swarm/LOG.md` proyek ini, dibaca 26 Des 2026 dini hari: riset gelombang 5–7 (baris 28, 30, 32), build gelombang 1–5
    (baris 35–36, 40, 54, 56, 71–73, 81, 86–87), dan tiga insiden tambahan (limit 5 jam saat build gelombang 3, editan library
    bersama saat build paralel, limit mingguan dan resume). Baris itu ditranskripsi tangan ke skrip pembuat dengan nomor
    barisnya sebagai rujukan; menit jam-dinding dihitung ulang dari jam mulai dan selesai.
- **Lisensi:** data operasi proyek sendiri (log orchestrator). Tidak memuat data pribadi: tidak ada nama orang, path mesin,
  atau daftar aplikasi pribadi. Kolom `run` adalah id run workflow internal.
- **Peringatan tafsir:** angka token (`token_ribu`, `token_juta`) adalah angka yang dilaporkan tool per agent atau per run.
  Definisinya tidak dirinci di log dan kemungkinan bukan token tertagih kumulatif; jangan diubah menjadi dolar (R33 §15 butir 1).
  Durasi verifikasi (25 menit) dan review (40 menit) adalah perkiraan `_swarm/PLAN.md` §5, bukan ukuran log
  (`meta.rencana_plan_5`).
- **Perubahan terhadap sumber:** (1) baris riset gelombang 5–7 dan build gelombang 1–5 ditambahkan dari LOG.md;
  (2) setiap insiden diberi kolom `jenis` (komponen harness yang gagal: anggaran, kepemilikan, lingkungan bersama, verifikasi),
  klasifikasi builder M33; (3) kolom `rumus_55` = ⌈N/4⌉ · 55 menit (perkiraan PLAN §5) pada baris riset. Nilai lain disalin apa adanya.
- **Perintah pembuat:**

  ```bash
  cd modules/m33-harness-agent/code
  ../../../.work/venv/Scripts/python.exe buat_aset_log.py
  ```

  Python 3.12, pustaka standar saja. Ukuran keluaran ±12 kB.
