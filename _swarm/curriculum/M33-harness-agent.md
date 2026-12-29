# M33 — Harness Engineering: Agent untuk Tugas Panjang

```json
{
  "code": "M33",
  "slug": "harness-agent",
  "title": "Harness Engineering: Agent untuk Tugas Panjang",
  "short": "Harness & multi-agent",
  "part": "p6",
  "level": "Lanjut",
  "minutes": 165,
  "prereq": ["M27", "M32"],
  "wave": 5,
  "scope": "Rekayasa di sekitar model yang membuat agent sanggup bekerja berjam-jam: orkestrasi orchestrator–subagent, isolasi konteks, memori berkas dan skill, sandbox, checkpoint dan resume, anggaran tugas, verifikasi mandiri, platform agent terkelola, dan biaya. Studi kasus: swarm yang membangun kursus ini.",
  "anchors": ["s-apa-itu-harness", "s-orkestrasi", "s-isolasi-konteks", "s-memori-berkas", "s-sandbox-checkpoint", "s-anggaran-tugas", "s-verifikasi-mandiri", "s-platform-terkelola", "s-studi-kasus-swarm", "s-biaya-harness"],
  "labs": [
    { "id": "lab-topologi-agent-3d", "title": "Topologi Multi-agent", "kind": ["3D", "simulasi"] },
    { "id": "lab-antrean-jalur", "title": "Simulator Antrean Jalur", "kind": ["2D", "simulasi"] },
    { "id": "lab-pohon-konteks", "title": "Siapa Melihat Apa", "kind": ["2D", "simulasi"] },
    { "id": "lab-checkpoint-resume", "title": "Terputus di Tengah Jalan", "kind": ["2D", "simulasi"] },
    { "id": "lab-biaya-per-tugas", "title": "Biaya per Tugas", "kind": ["2D", "kalkulator"] }
  ],
  "terms": ["Harness", "Orchestrator", "Subagent", "Fan-out", "Isolasi konteks", "Handoff", "Anggaran tugas", "Checkpoint dan resume", "Idempoten", "Platform agent terkelola", "Verifikasi mandiri", "Bidang kendali", "Makespan", "Antrean bergulir", "Brief subagent", "Laporan balik", "Context reset", "Workflow dinamis", "Session budget", "Kunci tugas", "Meta-harness"],
  "fns": ["anthropic.managed_agents.sessions", "anthropic.managed_agents.multiagent", "anthropic.managed_agents.workflow_runs", "anthropic.managed_agents.outcomes", "openai.agents.sessions.create", "openai.agents.set_outcome", "claude_code.workflows", "gemini.managed_agents", "llm_mini.harness.run_lanes", "llm_mini.harness.make_fake_agent", "llm_mini.harness.Stage", "llm_mini.harness.makespan_formula", "llm_mini.rng.Rng", "dataclasses.dataclass", "dataclasses.field", "math.ceil", "math.exp"],
  "assets": ["log-swarm-kursus"],
  "project": ["project/llm_mini/harness.py"],
  "videos": []
}
```

**Pertanyaan pemandu.** Model yang sama bisa gagal dalam sepuluh menit atau bekerja rapi selama sepuluh jam. Apa yang membedakan keduanya bila bukan modelnya?

Pada 2026 harness dijual sebagai bagian dari "model", dan skor benchmark yang sama bisa berbeda jauh hanya karena harness berbeda. Modul ini juga membuka dapur kursus: halaman-halaman ini dibangun oleh swarm agent, dan log pekerjaannya menjadi data lab.

## Tujuan belajar
1. Mendefinisikan harness: semua yang mengelilingi model (loop, tool, konteks, memori, izin, pemulihan) dan menjelaskan mengapa ia menentukan hasil.
2. Merancang orkestrasi: satu agent, pipeline, fan-out paralel, orchestrator–subagent, hierarki.
3. Menjelaskan isolasi konteks dan handoff: apa yang dikirim ke subagent, apa yang kembali, dan informasi yang hilang di antaranya.
4. Memakai berkas sebagai memori bersama: rencana, status, log, kepemilikan berkas.
5. Merancang kerja yang tahan terputus: menulis bertahap, langkah idempoten, checkpoint, resume.
6. Mengatur anggaran: token, waktu, jumlah agent paralel, batas pemakaian.
7. Menambahkan verifikasi mandiri dan tahap review yang independen.
8. Menjelaskan platform agent terkelola dan apa yang diambil alihnya.
9. Menghitung biaya per tugas dan memilih tier model untuk tiap peran.

## Outline
1. `s-apa-itu-harness` Model, scaffold, harness; bukti bahwa harness mengubah skor.
2. `s-orkestrasi` Pola orkestrasi dan kapan dipakai; biaya koordinasi.
3. `s-isolasi-konteks` Konteks terpisah per subagent; brief yang berdiri sendiri; ringkasan balik.
4. `s-memori-berkas` Rencana, status, dan log di berkas; satu sumber kebenaran; kepemilikan untuk mencegah tabrakan.
5. `s-sandbox-checkpoint` Sandbox persisten, checkpoint, resume; langkah idempoten. Istilah "Sandbox" milik M32 dan "Agent Skills" milik M31: modul ini menautnya tanpa mendefinisikan ulang.
6. `s-anggaran-tugas` Anggaran token dan waktu; konkurensi; berhenti sebelum batas habis.
7. `s-verifikasi-mandiri` Lint, uji otomatis, reviewer independen; kapan review membantu dan kapan hanya menambah biaya.
8. `s-platform-terkelola` Platform agent terkelola dan multi-agent dalam satu permintaan.
9. `s-studi-kasus-swarm` Studi kasus: swarm kursus ini (riset 4 jalur, build 2 jalur, verifikasi dan review), termasuk insiden nyata dan perbaikannya.
10. `s-biaya-harness` Biaya per tugas, campuran tier model, caching.

## Penurunan & hitungan wajib
- Waktu jam-dinding untuk N tugas berdurasi rata-rata d pada L jalur, dengan dan tanpa tahap kedua per tugas.
- Peluang sebuah run selesai tanpa terputus bila batas pemakaian tercapai setelah T token, dan kerja yang hilang dengan dan tanpa penulisan bertahap.
- Biaya per tugas = Σ agent (token masukan × harga + token keluaran × harga), dengan porsi yang ter-cache.

## Lab interaktif wajib
- **`lab-topologi-agent-3d` Topologi Multi-agent** (3D, simulasi). Lima topologi digambar sebagai simpul dan aliran pesan di ruang 3D; jalankan tugas contoh dan lihat pesan, konteks tiap agent, dan waktu total. *Yang harus disadari:* paralelisme mempercepat hanya bila tugas benar-benar bisa dipisah; koordinasi punya harga.
- **`lab-antrean-jalur` Simulator Antrean Jalur** (2D, simulasi). N modul, L jalur, durasi dan tingkat gagal per tahap, batas pemakaian per jendela waktu. Preset: riset 4 jalur dan build 2 jalur. Log kursus tetangga hanya mencatat durasi riset dan build (riset 30 menit, rerata AI Voice 29,69; build 140 menit menurut PLAN §5, rerata AI Voice 131,2), sedangkan verifikasi 25 menit dan review 40 menit adalah perkiraan PLAN §5 dan diberi label demikian (R33). Log riset kursus ini sendiri (`_swarm/LOG.md`, 24 Des 2026: tujuh gelombang 4 jalur) boleh dipakai sebagai preset tambahan. Readout waktu total, waktu menganggur, dan saat batas tercapai. *Yang harus disadari:* menambah jalur mempercepat sampai batas pemakaian tercapai; setelah itu semuanya berhenti bersamaan.
- **`lab-pohon-konteks` Siapa Melihat Apa** (2D, simulasi). Pohon konteks orchestrator dan subagent; pilih isi brief dan format laporan balik; lab menandai fakta yang tidak sampai ke pihak lain. *Yang harus disadari:* subagent hanya tahu isi brief-nya; brief yang buruk menghasilkan kerja yang salah dengan penuh keyakinan.
- **`lab-checkpoint-resume` Terputus di Tengah Jalan** (2D, simulasi). Tugas panjang dengan gangguan acak; bandingkan agent yang menulis hanya di akhir dengan agent yang menulis bertahap dan langkahnya idempoten. Readout kerja yang hilang dan waktu pemulihan.
- **`lab-biaya-per-tugas` Biaya per Tugas** (2D, kalkulator). Jumlah agent, token per agent, tier model per peran, harga (snapshot bertanggal), porsi cache → biaya per tugas; bandingkan satu model mahal dengan orchestrator mahal + subagent murah.

## Gambar & diagram wajib
- G1 Model, scaffold, harness: lapisan-lapisan.
- G2 Lima pola orkestrasi.
- G3 Brief, kerja, laporan balik: tempat informasi hilang.
- G4 Bidang kendali berbasis berkas: rencana, status, log, kepemilikan.
- G5 Pipeline swarm kursus ini.
- G6 Skor yang sama-sama memakai model yang sama tetapi harness berbeda (data bersumber).

## Kode & fungsi wajib
- Kartu `kind: 'api'` untuk fitur sesi panjang dan multi-agent pada platform vendor (nama dari dokumentasi resmi pada tanggal riset).
- Proyek benang merah (pemilik): `project/llm_mini/harness.py` (penjadwal jalur dengan antrean bergulir, percobaan ulang, penghentian saat gagal beruntun, dan pencatatan; simulasi dengan agent tiruan; dijalankan). Logikanya mencerminkan skrip workflow proyek ini.
- Kode pendamping: `code/simulasi_antrean.py` (dicocokkan dengan rumus), `code/brief_contoh.md` (contoh brief subagent yang baik dan buruk).

## Aset nyata & tool eksternal
- `log-swarm-kursus`: durasi, jumlah tool call, dan insiden dari log pembangunan kursus ini dan dua kursus tetangga (data proyek sendiri; tanpa data pribadi).

## Deliverable riset
1. Definisi harness dan bukti bahwa harness mengubah skor, dari sumber primer (papan benchmark yang melaporkan harness berbeda; pramuka S1 §7.2 sebagai petunjuk).
2. Pola multi-agent dari tulisan teknis vendor dan literatur; kapan gagal.
3. Fitur platform pada tanggal riset: sesi tahan lama, compaction, anggaran tugas, multi-agent dalam satu permintaan, sandbox (pramuka S1 §7.1; dokumentasi resmi dibuka ulang).
4. **Data studi kasus** dari `_swarm/LOG.md` proyek ini serta log kursus tetangga (`../AI Voice/_swarm/PLAN.md` §5): durasi riset dan build per modul, jumlah tool call, insiden (limit pemakaian habis, venv rusak, glosarium ganda, scratch saling timpa; yang terakhir berasal dari kursus AI Image, bukan AI Voice) dan perbaikannya, ditambah insiden kursus ini sendiri (proses GloVe 4,8 GB yang dihentikan dan batas memori 3 GB sesudahnya). Disusun sebagai sidecar.
5. Vektor uji simulator antrean (rumus vs simulasi).
6. Harga per tier model untuk kalkulator (snapshot bertanggal, dari halaman resmi).
7. Praktik checkpoint dan resume pada tool workflow agent yang aktif.

## Paper & sumber kunci
- Tulisan teknis vendor tentang membangun agent, sistem multi-agent, dan context engineering untuk agent (dibuka saat riset).
- Dokumentasi platform agent dan SDK agent yang aktif.
- Dokumentasi papan benchmark yang melaporkan hasil per harness.
- `_swarm/PLAN.md` dan log proyek ini sebagai sumber primer studi kasus.

## Miskonsepsi wajib dibahas
- "Kalau tugas gagal, modelnya kurang pintar." Sering harness-nya yang kurang.
- "Lebih banyak agent paralel selalu lebih cepat."
- "Subagent tahu apa yang diketahui orchestrator."
- "Hasil agent bisa dipercaya tanpa verifikasi karena ia melaporkan sukses."

## Batas cakupan
- Loop agent dasar: M32. Pengelolaan konteks dasar: M27. Tool dan protokol: M31. Evaluasi: M40. Operasi produk: M46.
