# M44 — Bedah Model Frontier: Mengapa Mereka Kuat

```json
{
  "code": "M44",
  "slug": "frontier-2026",
  "title": "Bedah Model Frontier: Mengapa Mereka Kuat",
  "short": "Bedah model frontier",
  "part": "p9",
  "level": "Lanjut",
  "minutes": 180,
  "prereq": ["M19", "M20", "M25", "M30", "M40"],
  "wave": 7,
  "scope": "Menjawab pertanyaan pemilik kursus secara langsung: mengapa model seperti DeepSeek, GPT-6 (dari Luna sampai Astra), dan Claude (Opus, Fable) kuat. Enam alasan yang didukung dokumen resmi, studi kasus per keluarga, perbandingan terbuka dan tertutup, dan disiplin memisahkan yang dinyatakan resmi dari spekulasi.",
  "anchors": ["s-cara-membedah", "s-enam-alasan", "s-studi-deepseek", "s-studi-gpt", "s-studi-claude", "s-studi-gemini", "s-studi-terbuka-lain", "s-terbuka-vs-tertutup", "s-resmi-vs-spekulasi", "s-apa-berikutnya"],
  "labs": [
    { "id": "lab-enam-alasan-3d", "title": "Enam Alasan × Keluarga Model", "kind": ["3D", "aset nyata"] },
    { "id": "lab-matriks-keterbukaan", "title": "Siapa Mengungkap Apa", "kind": ["2D", "aset nyata"] },
    { "id": "lab-linimasa-rilis", "title": "Linimasa Rilis Dua Tahun", "kind": ["2D", "aset nyata"] },
    { "id": "lab-tier-keluarga", "title": "Satu Keluarga, Banyak Tier", "kind": ["2D", "aset nyata"] },
    { "id": "lab-resmi-atau-spekulasi", "title": "Resmi, Terukur, atau Spekulasi?", "kind": ["2D", "aset nyata"] }
  ],
  "terms": ["Model frontier", "Laporan teknis", "Keterbukaan vendor", "Laju frontier", "Frontier open-weight", "Distilasi antar-lab", "Klaim vendor", "Pengukuran pihak ketiga", "Label klaim", "AECI", "Konfigurasi safeguard", "Selisih waktu terbuka–tertutup", "Pacing the frontier"],
  "fns": ["json.loads", "datetime.date.fromisoformat", "csv.DictReader", "statistics.median", "inspect.signature", "openai.resources.responses.Responses.create", "anthropic.resources.messages.Messages.create", "google.genai.models.Models.generate_content", "google.genai.types.ThinkingConfig"],
  "assets": ["frontier-data"],
  "project": [],
  "videos": []
}
```

**Pertanyaan pemandu.** Apa yang sebenarnya membuat model terdepan pada tanggal riset begitu mampu, dan seberapa banyak dari jawabannya yang benar-benar kita ketahui?

Modul ini merangkai seluruh kursus. Aturan utamanya: setiap kalimat tentang model tertutup harus bisa ditunjuk sumbernya, dan diberi salah satu dari tiga label: **dinyatakan resmi**, **diukur pihak ketiga**, atau **spekulasi**.

## Tujuan belajar
1. Membedah sebuah model dari dokumen primernya: laporan teknis, kartu model, system card, dokumentasi API, tulisan riset.
2. Menjelaskan enam alasan kekuatan model modern dan bukti tiap alasan.
3. Menguraikan studi kasus per keluarga: apa yang diungkap, apa yang tidak, dan apa pembeda yang diklaim.
4. Menjelaskan sistem tier dalam satu keluarga: mengapa tier termurah bukan "model lemah" dan flagship bukan pilihan bawaan.
5. Membandingkan garis depan terbuka dan tertutup: kemampuan, keterbukaan, lisensi.
6. Menilai klaim dengan tiga label dan mengenali spekulasi yang menyamar sebagai fakta.
7. Menyebut arah yang sedang bergerak tanpa meramal.

## Outline
1. `s-cara-membedah` Jenis dokumen primer dan apa yang bisa diambil dari tiap jenis; urutan membaca.
2. `s-enam-alasan` Enam alasan: pretraining yang terus membaik; post-training berbasis RL; arsitektur efisien untuk konteks panjang; MoE sangat jarang; test-time compute yang bisa diatur; harness dan tool. Tiap alasan ditautkan ke modul pembahasnya.
3. `s-studi-deepseek` Keluarga DeepSeek: efisiensi sebagai strategi; apa yang ditulis laporan teknisnya tentang arsitektur, training, dan biaya.
4. `s-studi-gpt` Keluarga GPT pada tanggal riset: tier dari yang terhemat sampai flagship, kontrol reasoning, apa yang dikatakan system card tentang training dan keselamatan.
5. `s-studi-claude` Keluarga Claude: tier, thinking adaptif, pernyataan resmi tentang data, post-training, dan peran RL.
6. `s-studi-gemini` Keluarga Gemini: multimodalitas, konteks, level thinking, apa yang dinyatakan resmi.
7. `s-studi-terbuka-lain` Satu-dua keluarga terbuka terkuat lain pada tanggal riset dan pembedanya.
8. `s-terbuka-vs-tertutup` Selisih kemampuan, keterbukaan informasi, lisensi, dan biaya.
9. `s-resmi-vs-spekulasi` Tiga label; contoh klaim populer dan statusnya.
10. `s-apa-berikutnya` Yang sedang berubah cepat dan cara mengikutinya dari sumber primer.

## Lab interaktif wajib
- **`lab-enam-alasan-3d` Enam Alasan × Keluarga Model** (3D, aset nyata). Kisi 3D: sumbu alasan, sumbu keluarga model, tinggi balok = kekuatan bukti (terdokumentasi rinci, disebut singkat, tidak diungkap). Klik balok untuk kutipan sumber primer dan tanggalnya. *Yang harus disadari:* lab terbuka mengungkap arsitektur dan resep training; vendor tertutup lebih banyak mengungkap perilaku dan keselamatan.
- **`lab-matriks-keterbukaan` Siapa Mengungkap Apa** (2D, aset nyata). Matriks vendor × aspek (arsitektur, jumlah parameter, data, compute, post-training, evaluasi, keselamatan) dengan tiga status dan tautan sumber. *Yang harus disadari:* untuk model tertutup, hampir semua pertanyaan arsitektur jawabannya "tidak dipublikasikan".
- **`lab-linimasa-rilis` Linimasa Rilis Dua Tahun** (2D, aset nyata). Rilis model tiga vendor besar dan beberapa lab terbuka dari changelog resmi; klik untuk catatan rilis. *Yang harus disadari:* laju rilis sudah bulanan; pengetahuan tentang "model terbaru" basi dalam hitungan minggu.
- **`lab-tier-keluarga` Satu Keluarga, Banyak Tier** (2D, aset nyata). Untuk tiap keluarga: tier terhadap harga dan skor pada papan publik yang boleh dibundel (ECI Epoch dan Arena, keduanya CC BY 4.0; snapshot bertanggal), termasuk tier yang disebut pemilik kursus. Angka Artificial Analysis dan ARC Prize hanya dikutip di prosa karena ToS-nya melarang reproduksi (R40/R44). Untuk Claude, halaman mengikuti rekomendasi Anthropic sendiri: Opus 5.6 sebagai titik awal, Fable 5.2 untuk tugas terberat; Fable bukan otomatis pilihan pertama. *Yang harus disadari:* tier terhemat mengerjakan sebagian besar tugas dengan sebagian kecil biaya, tetapi runtuh pada tugas tersulit.
- **`lab-resmi-atau-spekulasi` Resmi, Terukur, atau Spekulasi?** (2D, aset nyata). Kuis: klaim tentang model frontier; pembaca memberi label; lab menampilkan sumber dan penjelasan.

## Gambar & diagram wajib
- G1 Peta dokumen primer dan isinya.
- G2 Enam alasan dengan modul pembahas.
- G3 Kartu ringkas tiap studi kasus (hanya fakta bersumber).
- G4 Tangga tier tiap keluarga.
- G5 Garis depan terbuka vs tertutup terhadap waktu.
- G6 Tiga label klaim.

## Kode & fungsi wajib
- Tidak ada kartu fungsi wajib.
- Kode pendamping: `code/validasi_frontier.py` (memeriksa bahwa setiap baris sidecar punya URL, tanggal, dan label; dijalankan), `code/contoh_api_tiga_vendor.py` (bentuk pemanggilan dasar tiap API menurut dokumentasi resmi; `[tidak dijalankan]`: butuh kunci API berbayar).

## Aset nyata & tool eksternal
- `frontier-data`: tabel klaim berlabel, matriks keterbukaan, linimasa rilis, dan snapshot tier.

## Deliverable riset
1. **Tabel klaim berlabel** (sidecar, ≥ 80 baris): keluarga, klaim, label (resmi, terukur, spekulasi), kutipan pendek, URL primer, tanggal. Titik awal: pramuka S1 §4; setiap sumber dibuka ulang.
2. Studi kasus tiap keluarga dari dokumen primer terbaru pada tanggal riset. Nama model dan tier disalin persis dari dokumentasi vendor; lineup berganti cepat, jadi jangan memakai nama dari catatan pramuka tanpa mengecek.
3. Bukti untuk tiap dari enam alasan (S1 §4.2 sebagai kerangka), termasuk pernyataan lab tentang kurva pretraining loss dan peran RL.
4. Matriks keterbukaan dengan sumber per sel.
5. Linimasa rilis dari changelog resmi (S1 §1.2 sebagai titik awal).
6. Snapshot tier: harga dari halaman resmi dan skor dari papan publik, bertanggal; syarat pemakaian data papan dicek.
7. Daftar klaim populer yang ternyata spekulasi, dengan asal-usulnya.
8. Model dan inisiatif Asia Tenggara dalam lanskap ini, bila ada yang relevan pada tanggal riset.

## Paper & sumber kunci
- Laporan teknis model terbuka terdepan (ID di pramuka S1 §4.1 dan S2 §3B; dibuka ulang).
- System card, laporan transparansi, dan dokumentasi API vendor tertutup.
- Tulisan riset lab tentang laju kemajuan dan pengukuran kapabilitas.
- Laporan evaluator pihak ketiga.
- Changelog resmi API.

## Miskonsepsi wajib dibahas
- "Model X kuat karena jumlah parameternya Y." Untuk model tertutup, Y tidak dipublikasikan.
- "Tier termurah adalah model lama yang diturunkan."
- "Model terbuka selalu tertinggal beberapa tahun."
- "Ada satu rahasia yang membuat sebuah model unggul."
- "Peringkat di satu papan menentukan model terbaik."

## Batas cakupan
- Mekanisme teknis tiap alasan dibahas di modulnya (M16–M20, M24–M25, M33). Harga, biaya per tugas, dan pemilihan model: M45. Keselamatan: M43. Sejarah: M01.
