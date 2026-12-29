# M32 — Agent: Loop, Memori & Keandalan

```json
{
  "code": "M32",
  "slug": "agent",
  "title": "Agent: Loop, Memori & Keandalan",
  "short": "Agent",
  "part": "p6",
  "level": "Menengah–lanjut",
  "minutes": 165,
  "prereq": ["M25", "M31"],
  "wave": 5,
  "scope": "Dari satu pemanggilan tool ke agent yang bekerja sendiri: loop amati–pikir–bertindak, perencanaan, memori, matematika keandalan tugas berlangkah banyak, benchmark agent dan time horizon, keamanan, dan kapan agent bukan jawaban.",
  "anchors": ["s-apa-itu-agent", "s-loop-agent", "s-perencanaan", "s-memori-agent", "s-keandalan", "s-benchmark-agent", "s-time-horizon", "s-keamanan-agent", "s-kapan-bukan-agent"],
  "labs": [
    { "id": "lab-jejak-agent", "title": "Penampil Jejak Agent", "kind": ["2D", "simulasi"] },
    { "id": "lab-graf-keadaan-3d", "title": "Agent sebagai Graf Keadaan", "kind": ["3D", "simulasi"] },
    { "id": "lab-keandalan-berantai", "title": "Keandalan Berantai", "kind": ["2D", "kalkulator"] },
    { "id": "lab-time-horizon", "title": "Kurva Time Horizon", "kind": ["2D", "aset nyata"] },
    { "id": "lab-injeksi", "title": "Injeksi lewat Hasil Tool", "kind": ["2D", "simulasi"] }
  ],
  "terms": ["Agent", "Loop agent", "ReAct", "Perencanaan agent", "Memori agent", "Scaffold", "Trajektori", "Keandalan per langkah", "Time horizon", "Prompt injection", "Sandbox", "Human-in-the-loop"],
  "fns": ["agents.Runner.run", "agents.function_tool", "agents.Agent", "agents.MaxTurnsExceeded", "agents.RunState.approve", "agents.models.interface.Model", "agents.set_tracing_disabled", "json.dumps"],
  "assets": ["time-horizon-data"],
  "project": ["project/llm_mini/agent.py"],
  "videos": ["v-loop-agent"]
}
```

**Pertanyaan pemandu.** Apa bedanya model yang menjawab dengan agent yang bekerja, dan mengapa tugas seratus langkah begitu mudah gagal?

## Tujuan belajar
1. Mendefinisikan agent: model + tool + loop + kondisi berhenti, dan membedakannya dari alur kerja yang ditulis tangan.
2. Menelusuri loop amati–pikir–bertindak pada jejak nyata.
3. Menjelaskan perencanaan (rencana di muka, rencana ulang) dan kapan masing-masing cocok.
4. Menjelaskan memori agent: konteks, catatan, berkas, retrieval.
5. Menghitung keandalan tugas berlangkah banyak dan pengaruh verifikasi serta percobaan ulang.
6. Membaca benchmark agent: apa yang diukur, ketergantungan pada harness, biaya.
7. Membaca kurva time horizon dan batas pengukurannya.
8. Menerapkan pengaman: izin, sandbox, konfirmasi manusia, pertahanan terhadap prompt injection.
9. Memutuskan kapan agent tidak diperlukan.

## Outline
1. `s-apa-itu-agent` Spektrum dari pemanggilan tunggal ke alur kerja ke agent.
2. `s-loop-agent` Loop dasar; apa isi konteks di tiap putaran; kondisi berhenti.
3. `s-perencanaan` Rencana, dekomposisi, rencana ulang; daftar tugas sebagai memori.
4. `s-memori-agent` Memori jangka pendek dan panjang; apa yang layak disimpan.
5. `s-keandalan` Keberhasilan per langkah pangkat jumlah langkah; verifikasi; pemulihan dari error.
6. `s-benchmark-agent` Benchmark agent yang aktif; versi; ketergantungan pada harness; biaya per tugas.
7. `s-time-horizon` Time horizon: definisi, tren, dan mengapa pengukurannya jenuh.
8. `s-keamanan-agent` Risiko agent yang bertindak; prompt injection; prinsip hak akses minimum.
9. `s-kapan-bukan-agent` Biaya, latensi, dan ketidakpastian; pola yang lebih sederhana.

## Penurunan & hitungan wajib
- Keberhasilan tugas n langkah dengan keandalan per langkah p: \(p^n\); p yang diperlukan untuk 50% keberhasilan pada n = 10, 100, 1.000.
- Efek verifikasi dengan deteksi d dan satu percobaan ulang pada keandalan efektif per langkah.
- Pertumbuhan token masukan kumulatif pada loop n putaran tanpa compaction.

## Lab interaktif wajib
- **`lab-jejak-agent` Penampil Jejak Agent** (2D, simulasi). Jejak agent yang direkam atau ditulis untuk tugas kecil: tiap putaran menampilkan ringkasan pikiran, tool call, hasil, dan ukuran konteks. Termasuk jejak yang gagal (berputar-putar, salah membaca hasil, mengaku selesai). *Yang harus disadari:* kegagalan agent hampir selalu terlihat di jejaknya; membaca jejak adalah keterampilan inti.
- **`lab-graf-keadaan-3d` Agent sebagai Graf Keadaan** (3D, simulasi). Simpul rencana, bertindak, mengamati, memeriksa, selesai; token berjalan di sepanjang garis; lingkaran dan jalan buntu terlihat sebagai pola. Atur peluang tiap transisi. *Yang harus disadari:* agent adalah mesin keadaan dengan transisi yang dipilih model; tanpa kondisi berhenti yang jelas ia bisa berputar tanpa akhir.
- **`lab-keandalan-berantai` Keandalan Berantai** (2D, kalkulator). Slider keandalan per langkah, jumlah langkah, mutu verifikasi, jumlah percobaan ulang → peluang berhasil dan biaya harapan. *Yang harus disadari:* 99% per langkah terdengar tinggi, tetapi runtuh pada tugas panjang; verifikasi mengubah hitungannya.
- **`lab-time-horizon` Kurva Time Horizon** (2D, aset nyata). Data publik time horizon per model terhadap tanggal rilis; sumbu log atau linear; ambang 50% dan 80%. Catatan sumber tentang batas keandalan pengukuran ditampilkan pada grafik. Inti lab memakai data halaman publik METR suite TH1.1 (CC BY 4.0, dibekukan sejak 8 Sep 2026, entri terakhir April 2026); seri METR Q4 2026 (suite TH1.1 + TH2, lisensi tidak dinyatakan) hanya overlay opsional berlabel suite berbeda (R32).
- **`lab-injeksi` Injeksi lewat Hasil Tool** (2D, simulasi). Hasil tool berisi teks yang mencoba mengalihkan agent; bandingkan agent tanpa pengaman dan dengan pengaman (pemisahan data dari instruksi, daftar izin, konfirmasi). Sudut pandang defensif. *Yang harus disadari:* setiap teks yang dibaca agent adalah permukaan serangan.

## Gambar & diagram wajib
- G1 Spektrum pemanggilan tunggal → alur kerja → agent.
- G2 Loop agent dan isi konteks per putaran.
- G3 Keandalan terhadap jumlah langkah.
- G4 Lapisan memori agent.
- G5 Lapisan pengaman agent.
- Video kandidat `v-loop-agent`: satu tugas diselesaikan dalam lima putaran loop (90 detik).

## Kode & fungsi wajib
- Kartu `kind: 'api'` untuk SDK agent yang aktif pada tanggal riset (nama dari dokumentasi resmi).
- Proyek benang merah (pemilik): `project/llm_mini/agent.py` (loop agent minimal di atas `tools.py` dengan model tiruan berskenario, batas putaran, log jejak; dijalankan).
- Kode pendamping: `code/keandalan_sim.py` (simulasi Monte Carlo; dicocokkan dengan rumus), `code/agent_sdk_contoh.py` (satu SDK resmi; `[dijalankan]` dengan Model tiruan, panggilan API nyata `[tidak dijalankan]`; R32). Istilah "Hak akses minimum" milik M43: modul ini memakai dan menautnya tanpa mendefinisikan ulang.

## Aset nyata & tool eksternal
- `time-horizon-data`: data publik time horizon dengan lisensi dan tanggal unduh.

## Deliverable riset
1. Definisi agent dan pola dasar dari sumber primer (tulisan teknis vendor tentang membangun agent).
2. Data time horizon dari sumber aslinya (berkas data publik), status pembaruannya, dan catatan batas pengukuran (pramuka S1 §5 dan §7.2 sebagai petunjuk; dibuka ulang).
3. Benchmark agent yang aktif pada tanggal riset: apa yang diukur, versi, skor teratas bertanggal bila terbaca dari sumber primer, ketergantungan pada harness. Yang hanya dari sumber sekunder ditandai.
4. SDK dan platform agent yang aktif (pramuka S3 §6), dengan status dan versi.
5. Jejak agent untuk lab: tiga yang berhasil dan tiga yang gagal dengan pola berbeda, ditulis sendiri berdasarkan pola kegagalan terdokumentasi.
6. Panduan keamanan agent dari sumber primer.
7. Vektor uji kalkulator keandalan (rumus vs simulasi).

## Paper & sumber kunci
- Yao dkk. (2022), ReAct.
- Kwa dkk. (2025, NeurIPS 2025), pengukuran kemampuan AI menyelesaikan tugas panjang; judul arXiv v4 (10 Jul 2026) menjadi *Measuring AI Ability to Complete Long Software Tasks*.
- Jimenez dkk. (2023), SWE-bench; dokumentasi benchmark agent yang lebih baru.
- Tulisan teknis vendor tentang membangun agent yang efektif (dibuka saat riset).
- Greshake dkk. (2023).
- Video yang lolos verifikasi R32: kuliah MOOC LLM Agents Fall 2024 oleh Shunyu Yao (`RM6ZArd2nVc`); kuliah CME295 Autumn 2026 (`nU2a2lm6vDE`) lolos tetapi `embeddable=false`, jadi hanya ditautkan keluar.

## Miskonsepsi wajib dibahas
- "Agent adalah model yang lebih pintar."
- "Kalau model 99% andal, agent-nya juga 99% andal."
- "Skor benchmark agent hanya mengukur model." Harness ikut menentukan.
- "Agent bisa diberi akses penuh selama prompt-nya melarang hal berbahaya."

## Batas cakupan
- Tool dan protokol: M31. Reasoning: M25. Harness tugas panjang dan multi-agent: M33. Evaluasi umum: M40. Keselamatan dan red teaming: M43.
