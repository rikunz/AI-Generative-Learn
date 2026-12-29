# time-horizon-data

Time horizon tugas (50% dan 80%) model AI frontier terhadap tanggal rilis, dari METR. Dipakai modul M32
(`lab-time-horizon`). Tidak ada bobot model atau teks berhak cipta di aset ini: isinya angka faktual per model.

- **Pemilik:** M32 Agent (`_swarm/OWNERSHIP.md`). Dikemas builder M32 pada 26 Des 2026.
- **Masukan:** sidecar riset `research/data/R32-agent.json`, kunci `time_horizon_th11` dan `time_horizon_q4_2026`.
  Riset R32 mengunduh dan membaca sumbernya pada 24 Des 2026; verifikator R32 mengunduh ulang YAML (16.255 byte, identik).

## Seri utama: suite TH1.1 (26 model, 2019–2026)

- **Sumber:** METR, *Task-Completion Time Horizons of Frontier AI Models*, https://metr.org/time-horizons/ ;
  data mentah https://metr.org/assets/benchmark_results_1_1.yaml (benchmark `METR-Horizon-v1.1`).
- **Lisensi:** CC BY 4.0 (dinyatakan di halaman time-horizons untuk data dan plotnya). **Atribusi: METR.**
- **Status sumber:** halaman "no longer actively updated" (terakhir diperbarui 8 Sep 2026). Peringatan METR sejak
  8 Mei 2026: "Measurements above 16 hrs are unreliable with our current task suite." Entri terakhir: Claude Mythos
  Preview (early), rilis 2026-04-07, p50 1.044,78 menit.
- **Field per model:** `model` (nama tampilan diturunkan riset dari kunci YAML), `rilis`, `frontier`, `p50_menit`,
  `p50_ci95`, `p80_menit`, `p80_ci95` (CI 95% bootstrap METR), `di_atas_16_jam`. Field `kunci` dan `skor_rata` dari
  sidecar tidak dikemas karena tidak dipakai lab.
- **Doubling:** `from_2023_on` 128,744 hari (CI 95% 104,428–158,012), `all_time_stitched` 187,778 hari (dari YAML).

## Seri tambahan: laporan METR Q4 2026 (15 model, suite TH1.1 + TH2)

- **Sumber:** METR, *Q4 2026 capability update* (20 Nov 2026), Figure 10,
  https://metr.org/blog/2026-11-20-q4-2026-capability-update/ ; data
  https://metr.org/assets/images/q4-2026-capability-update/cad6b5d98261f80c.json
- **Lisensi:** **tidak dinyatakan** di halaman blog (CC BY 4.0 hanya tertulis di halaman time-horizons). Spesifikasi M32
  mengizinkannya sebagai overlay opsional berlabel suite berbeda; lab menampilkannya mati secara default, dengan label
  "suite berbeda — jangan disambung dengan TH1.1". Field: `model`, `rilis`, `frontier`, `p50_menit`, `ci95`; plus `tren`
  (garis tren METR 2024-05-13 → 2026-09-03, doubling 3,61275 bulan, CI 95% 2,08267–4,93514).

## Pembuatan

```bash
cd modules/m32-agent
../../.work/venv/Scripts/python.exe code/buat_aset_time_horizon.py
```

Python 3.12, hanya pustaka standar. Sebelum menulis, skrip memeriksa vektor uji riset §7.4: 26 model, tepat satu titik di
atas 16 jam, dan fit OLS log2(p50) pada 14 titik frontier sejak 2023 dengan p50 ≤ 960 menit = 128,743 hari (METR: 128,744).
Keluaran ±8,5 KB.

## Perubahan terhadap sumber

Tidak ada perubahan angka. Nilai disalin dari sidecar apa adanya; dua field sidecar dibuang (lihat di atas) dan metadata
sumber, lisensi, serta peringatan METR ditambahkan.
