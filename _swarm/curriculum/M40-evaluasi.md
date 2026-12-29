# M40 — Evaluasi LLM

```json
{
  "code": "M40",
  "slug": "evaluasi",
  "title": "Evaluasi LLM",
  "short": "Evaluasi",
  "part": "p9",
  "level": "Menengah–lanjut",
  "minutes": 180,
  "prereq": ["M03", "M22", "M26"],
  "wave": 7,
  "scope": "Mengukur kemampuan model dengan benar: dari perplexity ke benchmark, siklus hidup benchmark yang makin pendek, kontaminasi dan kejenuhan, pelaporan skor bersama biaya dan harness, statistik (interval kepercayaan, uji berpasangan), juri model, arena, evaluasi Bahasa Indonesia, dan membangun evaluasi sendiri.",
  "anchors": ["s-kenapa-sulit", "s-jenis-evaluasi", "s-siklus-hidup-benchmark", "s-kontaminasi-jenuh", "s-skor-biaya-harness", "s-statistik-eval", "s-juri-model", "s-arena", "s-eval-indonesia", "s-eval-sendiri"],
  "labs": [
    { "id": "lab-interval", "title": "Apakah Selisih Ini Nyata?", "kind": ["2D", "kalkulator"] },
    { "id": "lab-arena", "title": "Simulator Arena", "kind": ["2D", "simulasi"] },
    { "id": "lab-kejenuhan", "title": "Umur Sebuah Benchmark", "kind": ["2D", "aset nyata"] },
    { "id": "lab-kapabilitas-biaya-3d", "title": "Kapabilitas × Biaya × Waktu", "kind": ["3D", "aset nyata"] },
    { "id": "lab-bias-juri", "title": "Bias Juri Model", "kind": ["2D", "simulasi"] }
  ],
  "terms": ["Benchmark", "Kejenuhan benchmark", "Data held-out", "Evaluation awareness", "LLM sebagai juri", "Model Bradley–Terry", "Skor Elo", "Interval kepercayaan", "Bootstrap", "Uji berpasangan", "Harness evaluasi", "Indeks kapabilitas", "Validitas konstruk", "Galat baku", "Pass@k", "Pass^k", "Plafon derau", "Garis depan Pareto", "Uji McNemar", "Minimum detectable effect", "Galat baku klaster", "Rank (UB)", "Style control", "Cohen's kappa", "Harga campuran"],
  "fns": ["lm_eval.simple_evaluate", "lm_eval.tasks.TaskManager", "inspect_ai.eval", "arena_rank.models.bradley_terry.BradleyTerry", "arena_rank.models.bradley_terry.BradleyTerry.compute_ratings_and_cis", "arena_rank.utils.data_utils.PairDataset.from_pandas", "scipy.stats.binomtest", "scipy.stats.norm.ppf", "statistics.NormalDist", "numpy.std", "scipy.stats.norm.cdf"],
  "assets": ["benchmark-data", "leaderboard-snapshot"],
  "project": ["project/llm_mini/eval.py"],
  "videos": []
}
```

**Pertanyaan pemandu.** Model A mendapat 71,2 dan model B 70,4. Apakah A lebih baik, dan apakah angka itu mengukur hal yang kita pedulikan?

## Tujuan belajar
1. Menjelaskan mengapa mengevaluasi model generatif sulit: keluaran terbuka, banyak jawaban benar, kepekaan terhadap prompt dan harness.
2. Memetakan jenis evaluasi: metrik otomatis, benchmark pilihan ganda dan terbuka, evaluasi tugas agentic, penilaian manusia, juri model, arena.
3. Menjelaskan siklus hidup benchmark: lahir, dikejar, jenuh, diberi versi baru atau ditinggalkan.
4. Menjelaskan kontaminasi dan kejenuhan serta cara pengelola benchmark melawannya.
5. Membaca hasil yang dilaporkan bersama biaya, token, dan harness, dan menjelaskan mengapa itu perlu.
6. Menghitung interval kepercayaan dan melakukan uji berpasangan; menentukan jumlah soal yang cukup.
7. Menjelaskan juri model, biasnya, dan cara menguranginya.
8. Menjelaskan arena berpasangan dan model Bradley–Terry.
9. Menyebut benchmark Bahasa Indonesia dan Asia Tenggara serta lisensinya.
10. Merancang evaluasi sendiri untuk sebuah aplikasi.

## Outline
1. `s-kenapa-sulit` Tiga sumber kesulitan; validitas konstruk.
2. `s-jenis-evaluasi` Taksonomi evaluasi dan kapan memakai masing-masing.
3. `s-siklus-hidup-benchmark` Dari diperkenalkan sampai jenuh; pemberian versi; contoh nyata.
4. `s-kontaminasi-jenuh` Bocor ke data training, hafalan, canary; evaluation awareness.
5. `s-skor-biaya-harness` Skor + biaya + token + harness; indeks gabungan.
6. `s-statistik-eval` Galat baku, interval kepercayaan, perbandingan berpasangan, banyak perbandingan.
7. `s-juri-model` Juri model: rubrik, bias posisi, bias terhadap diri sendiri, kalibrasi terhadap manusia.
8. `s-arena` Arena: suara berpasangan, Bradley–Terry, Elo, interval.
9. `s-eval-indonesia` Benchmark Indonesia dan Asia Tenggara; lubang yang ada.
10. `s-eval-sendiri` Kumpulan uji sendiri: mengumpulkan kasus, rubrik, gerbang regresi (jembatan ke M46).

## Penurunan & hitungan wajib
- Galat baku akurasi \(\sqrt{p(1-p)/n}\); interval 95% untuk n = 100, 500, 2.000; jumlah soal untuk mendeteksi selisih 1 poin.
- Selisih berpasangan: galat baku dari selisih per soal, dan mengapa lebih kecil daripada membandingkan dua interval terpisah.
- Bradley–Terry: \(P(i \succ j) = \tfrac{e^{\theta_i}}{e^{\theta_i} + e^{\theta_j}}\); hubungan dengan Elo; contoh tiga model.
- Bootstrap interval untuk peringkat.

## Lab interaktif wajib
- **`lab-interval` Apakah Selisih Ini Nyata?** (2D, kalkulator). Isi skor dua model dan jumlah soal; pilih terpisah atau berpasangan; lab menghitung interval dan memberi putusan dengan kalimat yang tepat. *Yang harus disadari:* selisih kurang dari satu poin pada beberapa ratus soal hampir selalu derau.
- **`lab-arena` Simulator Arena** (2D, simulasi). Beberapa model dengan kekuatan tersembunyi; suara berpasangan disimulasikan; skor Bradley–Terry dan interval bootstrap diperbarui. Slider jumlah suara dan bias penilai. *Yang harus disadari:* peringkat di bagian atas papan sering tumpang-tindih secara statistik.
- **`lab-kejenuhan` Umur Sebuah Benchmark** (2D, aset nyata). Skor teratas terhadap waktu untuk beberapa benchmark dari saat diperkenalkan sampai jenuh atau diberi versi baru (titik data bersumber dan bertanggal). *Yang harus disadari:* umur benchmark memendek dari tahun ke bulan.
- **`lab-kapabilitas-biaya-3d` Kapabilitas × Biaya × Waktu** (3D, aset nyata). Titik model di ruang 3D: indeks kapabilitas, biaya, tanggal rilis, dari snapshot papan publik bertanggal; warna terbuka atau tertutup. Karena papan yang punya biaya per tugas (Artificial Analysis, ARC Prize) melarang reproduksi menurut ToS-nya, sumbu kapabilitas memakai ECI Epoch (CC BY 4.0) dan sumbu biaya memakai harga campuran 3:1 dari halaman harga resmi vendor; biaya per tugas versi AA cukup dikutip di prosa dengan tautan (R40). *Yang harus disadari:* "model terbaik" bergantung pada sumbu yang dipilih; garis depan efisiensi lebih berguna daripada satu peringkat.
- **`lab-bias-juri` Bias Juri Model** (2D, simulasi). Juri simulasi dengan bias posisi dan bias terhadap keluarga sendiri; lihat tingkat kemenangan yang terdistorsi dan efek menukar posisi atau memakai beberapa juri.

## Gambar & diagram wajib
- G1 Taksonomi evaluasi.
- G2 Siklus hidup benchmark.
- G3 Jalur kontaminasi.
- G4 Interval kepercayaan dan perbandingan berpasangan.
- G5 Skor yang sama dengan harness berbeda.
- G6 Alur membangun evaluasi sendiri.

## Kode & fungsi wajib
- Kartu fungsi: `meta.fns` (nama dicek dengan introspeksi; bila berubah, pakai nama versi terpasang) dan kartu harness evaluasi lain yang aktif.
- Proyek benang merah (pemilik): `project/llm_mini/eval.py` (perplexity, akurasi pilihan ganda lewat logprobs, interval kepercayaan, perbandingan berpasangan; dijalankan pada soal Bahasa Mini). Model mini tidak boleh dilatih agent, jadi angka nyata berasal dari oracle dan n-gram Bahasa Mini (PPL oracle 2,9276 vs lantai 2,921149; akurasi pilihan ganda 2/3/4-gram 30,8/39,7/37,2%, oracle 100%; R40); GPT mini berbobot acak hanya untuk smoke test (PPL kira-kira sebesar ukuran vocab). Papan Arena (dulu LMArena/Chatbot Arena; berganti nama 28 Jan 2026) disebut dengan nama barunya.
- Kode pendamping: `code/statistik_eval.py` (rumus vs simulasi), `code/bradley_terry.py` (dijalankan), `code/harness_contoh.py` (harness publik pada tugas mungil di CPU; `[introspeksi]` atau dijalankan bila ringan).

## Aset nyata & tool eksternal
- `benchmark-data`: deret skor teratas per benchmark dengan sumber. `leaderboard-snapshot`: snapshot bertanggal papan publik, hanya dari sumber berlisensi terbuka (dataset Arena CC BY 4.0, ECI Epoch CC BY 4.0, harga daftar resmi vendor; FOUNDATION-SPEC §5).

## Deliverable riset
1. **Peta benchmark pada tanggal riset** (sidecar): apa yang diukur, versi berjalan, status (aktif, jenuh, diganti), skor teratas bertanggal dari sumber primer, catatan konflik kepentingan. Titik awal: pramuka S1 §7.2; yang hanya terbaca dari sumber sekunder ditandai.
2. Deret waktu skor teratas untuk `lab-kejenuhan` dari sumber primer.
3. Snapshot papan kapabilitas dan biaya per tugas dengan tanggal dan syarat pemakaian datanya.
4. Rujukan statistik untuk evaluasi model bahasa (galat baku, berpasangan, klaster soal) dan vektor uji.
5. Literatur bias juri model dan cara menguranginya.
6. **Benchmark Indonesia dan Asia Tenggara** (bagian pramuka S4 §6 yang belum terisi): nama, cakupan, lisensi (perhatikan lisensi non-komersial), status.
7. Harness evaluasi yang aktif (pramuka S3 §6), perubahan API, dan satu contoh yang dijalankan atau diintrospeksi.
8. Evaluation awareness dan evaluasi pra-rilis pihak ketiga: sumber primer.

## Paper & sumber kunci
- Papineni dkk. (2002) dan Lin (2004) sebagai latar metrik lama.
- Hendrycks dkk. (2020), MMLU, sebagai contoh benchmark yang jenuh.
- Chiang dkk. (2024), arena berpasangan.
- Miller (2024), menambahkan galat baku pada evaluasi.
- Zheng dkk. (2023), juri model.
- Dokumentasi benchmark dan papan yang aktif pada tanggal riset.

## Miskonsepsi wajib dibahas
- "Skor benchmark lebih tinggi berarti lebih baik untuk aplikasiku."
- "Selisih 0,5 poin berarti model itu lebih baik."
- "Benchmark publik tidak mungkin ada di data training."
- "Juri model objektif."
- "Skor hanya bergantung pada model."

## Batas cakupan
- Perplexity dasar: M03. Kontaminasi data: M15. Kalibrasi dan halusinasi: M30. Benchmark agent: M32. Evaluasi di CI dan gerbang regresi: M46. Evaluasi keselamatan: M43.
