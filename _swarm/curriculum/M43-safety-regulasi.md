# M43 — Safety, Alignment, Keamanan & Regulasi

```json
{
  "code": "M43",
  "slug": "safety-regulasi",
  "title": "Safety, Alignment, Keamanan & Regulasi",
  "short": "Safety & regulasi",
  "part": "p9",
  "level": "Menengah–lanjut",
  "minutes": 165,
  "prereq": ["M24", "M30", "M32"],
  "wave": 7,
  "scope": "Risiko dan pengamannya, dari sisi pertahanan: peta risiko, jailbreak dan prompt injection, guardrail berlapis, red teaming, alignment dan perilaku yang dikhawatirkan, kerangka keselamatan vendor dan model bergerbang akses, serta regulasi termasuk Indonesia.",
  "anchors": ["s-peta-risiko", "s-jailbreak-injeksi", "s-guardrail", "s-red-teaming", "s-alignment", "s-kerangka-vendor", "s-akses-bergerbang", "s-regulasi", "s-indonesia", "s-praktik-aman"],
  "labs": [
    { "id": "lab-ambang-classifier", "title": "Ambang Classifier & Base Rate", "kind": ["2D", "simulasi"] },
    { "id": "lab-pipeline-guardrail-3d", "title": "Pipeline Guardrail Berlapis", "kind": ["3D", "simulasi"] },
    { "id": "lab-lapisan-pertahanan", "title": "Keju Swiss: Lapisan Pertahanan", "kind": ["2D", "kalkulator"] },
    { "id": "lab-baca-system-card", "title": "Membaca System Card", "kind": ["2D", "aset nyata"] },
    { "id": "lab-peta-regulasi", "title": "Peta & Linimasa Regulasi", "kind": ["2D", "aset nyata"] }
  ],
  "terms": ["AI safety", "Alignment AI", "Jailbreak", "Guardrail", "Red teaming", "Kerangka keselamatan frontier", "Ambang kapabilitas", "Model bergerbang akses", "Alignment faking", "Spesifikasi perilaku model", "Retensi data", "Watermark teks", "Hak akses minimum", "Base rate", "ASR@k", "Constitutional AI", "Scheming", "Sandbagging", "Safety case", "Zero data retention", "Fallback model", "Lethal trifecta", "Allowlist"],
  "fns": ["transformers.WatermarkingConfig", "transformers.WatermarkDetector", "math.erf", "re.compile", "torch.device"],
  "assets": ["tabel-safety", "tabel-regulasi"],
  "project": ["project/llm_mini/guardrail.py"],
  "videos": []
}
```

**Pertanyaan pemandu.** Model yang mampu juga bisa disalahgunakan atau bertindak tidak sesuai maksud. Apa saja pengamannya, dan seberapa kuat masing-masing?

Modul ini ditulis dari sudut pertahanan. Ia menjelaskan jenis serangan sejauh diperlukan untuk membangun pengaman, tanpa resep menyerang.

## Tujuan belajar
1. Memetakan risiko: penyalahgunaan, kegagalan tidak disengaja, risiko pada sistem agentic, risiko sosial (hak cipta, privasi, bias).
2. Menjelaskan jailbreak dan prompt injection sebagai kelas masalah dan mengapa tidak ada pertahanan tunggal.
3. Merancang guardrail berlapis: filter masukan, model yang dilatih menolak, filter keluaran, izin tool, pemantauan.
4. Menghitung akibat base rate pada classifier keselamatan: positif palsu dan negatif palsu per sejuta permintaan.
5. Menjelaskan red teaming dan evaluasi pra-rilis oleh pihak ketiga.
6. Menjelaskan alignment pada tingkat praktik: spesifikasi perilaku, pelatihan karakter, dan perilaku yang dikhawatirkan (pura-pura patuh, mengenali evaluasi, sabotase) beserta buktinya.
7. Membaca kerangka keselamatan vendor: ambang kapabilitas, pengaman per tingkat, dan model yang aksesnya digerbangi.
8. Menyebut kewajiban regulasi yang relevan bagi pengembang, termasuk di Indonesia, dengan tanggal berlakunya.
9. Menyusun daftar periksa praktik aman untuk aplikasi.

## Outline
1. `s-peta-risiko` Empat keluarga risiko dan contoh nyatanya.
2. `s-jailbreak-injeksi` Jailbreak dan injeksi langsung maupun tidak langsung; mengapa sulit ditutup total.
3. `s-guardrail` Lapisan pengaman dan alatnya; biaya dan latensi tiap lapis.
4. `s-red-teaming` Red teaming manual dan otomatis; evaluasi pra-rilis; apa yang dilaporkan.
5. `s-alignment` Dari spesifikasi perilaku ke training; perilaku yang dikhawatirkan dan cara mengujinya.
6. `s-kerangka-vendor` Kerangka keselamatan frontier: ambang, tingkat, komitmen.
7. `s-akses-bergerbang` Model dengan akses terverifikasi dan syarat retensi data.
8. `s-regulasi` Regulasi utama dan kewajiban transparansi; status pada tanggal riset.
9. `s-indonesia` Indonesia: perlindungan data pribadi, hak cipta, dan arah kebijakan AI.
10. `s-praktik-aman` Daftar periksa untuk tim kecil.

## Penurunan & hitungan wajib
- Base rate: dari sejuta permintaan dengan proporsi berbahaya π, classifier dengan tingkat positif palsu α dan negatif palsu β menghasilkan berapa lolos dan berapa salah blokir; tabel untuk beberapa π.
- Lapisan pertahanan independen dengan peluang lolos \(q_1, q_2, \dots\): peluang lolos semua \(\prod q_i\); apa yang berubah bila lapisan berkorelasi.
- Presisi classifier pada base rate rendah (aturan Bayes).

## Lab interaktif wajib
- **`lab-ambang-classifier` Ambang Classifier & Base Rate** (2D, simulasi). Dua distribusi skor (aman dan berbahaya), slider ambang dan base rate; readout jumlah lolos, salah blokir, dan presisi per sejuta permintaan. *Yang harus disadari:* pada base rate rendah, classifier yang sangat baik pun kebanyakan memblokir permintaan yang sah.
- **`lab-pipeline-guardrail-3d` Pipeline Guardrail Berlapis** (3D, simulasi). Paket permintaan melewati filter masukan, model, filter keluaran, dan gerbang izin tool di ruang 3D; beberapa jenis permintaan bermasalah berhenti di lapis berbeda. Klik lapis untuk tanggung jawab, biaya latensi, dan mode gagalnya. *Yang harus disadari:* tiap lapis menangkap jenis masalah berbeda; tidak ada lapis yang cukup sendirian.
- **`lab-lapisan-pertahanan` Keju Swiss: Lapisan Pertahanan** (2D, kalkulator). Atur peluang lolos tiap lapis dan korelasi antar lapis; lab menghitung peluang lolos total dan latensi tambahan.
- **`lab-baca-system-card` Membaca System Card** (2D, aset nyata). Struktur system card dari beberapa vendor disandingkan: bagian apa saja, evaluasi apa yang dilaporkan, ambang apa yang dipakai (kutipan pendek bersumber dan bertanggal). *Yang harus disadari:* system card adalah sumber primer terbaik tentang perilaku model, dan tiap vendor mengukur hal yang sedikit berbeda.
- **`lab-peta-regulasi` Peta & Linimasa Regulasi** (2D, aset nyata). Linimasa kewajiban per yurisdiksi dengan tanggal berlaku, siapa yang terkena, dan tautan sumber primer; bisa disaring untuk peran pengembang aplikasi.

## Gambar & diagram wajib
- G1 Peta empat keluarga risiko.
- G2 Lapisan guardrail.
- G3 Injeksi tidak langsung pada agent dan titik pertahanannya.
- G4 Kerangka keselamatan: ambang → pengaman.
- G5 Linimasa regulasi.
- G6 Daftar periksa praktik aman.

## Kode & fungsi wajib
- Tidak ada kartu fungsi wajib; kartu untuk model klasifikasi keselamatan terbuka bila dicontohkan (nama dari sumber resmi).
- Proyek benang merah (pemilik): `project/llm_mini/guardrail.py` (pipeline pengaman mainan: pemeriksa masukan berbasis aturan, pemeriksa keluaran, gerbang izin tool, pencatatan; dijalankan dengan contoh sah dan bermasalah yang tidak berbahaya).
- Kode pendamping: `code/base_rate.py` (rumus vs simulasi), `code/guardrail_model_terbuka.py` (`[introspeksi]`).

## Aset nyata & tool eksternal
- `tabel-safety`: struktur dan kutipan system card serta kerangka vendor. `tabel-regulasi`: kewajiban dan tanggal per yurisdiksi.

## Deliverable riset
1. Kerangka keselamatan dan system card vendor besar pada tanggal riset: ambang, tingkat, evaluasi yang dilaporkan, model bergerbang akses, syarat retensi data (pramuka S1 §4.1 dan §10 sebagai petunjuk; dokumen primer dibuka).
2. Bukti perilaku yang dikhawatirkan dari sumber primer (pura-pura patuh, mengenali evaluasi, dan lain-lain), dengan kondisi eksperimen dan batas kesimpulannya.
3. Literatur pertahanan terhadap jailbreak dan injeksi, termasuk classifier khusus dan hasil uji publiknya.
4. Model dan alat guardrail terbuka yang aktif, lisensinya.
5. **Tabel regulasi** (sidecar): yurisdiksi, ketentuan, kewajiban, tanggal berlaku, URL primer. Hanya dari teks resmi; tanggal tidak disalin dari ingatan.
6. **Indonesia** (bagian pramuka S4 §6 yang belum terisi): status penegakan perlindungan data pribadi, ketentuan hak cipta yang relevan, dan dokumen kebijakan AI yang berlaku pada tanggal riset, dari sumber resmi. Yang belum pasti masuk §15.
7. Daftar risiko keamanan aplikasi model bahasa dari komunitas keamanan, edisi terbaru.
8. Data untuk lab simulasi dan vektor uji.

## Paper & sumber kunci
- Bai dkk. (2022), Constitutional AI.
- Greenblatt dkk. (2024), alignment faking.
- Greshake dkk. (2023), injeksi tidak langsung.
- System card, laporan transparansi, dan kerangka keselamatan vendor (dibuka saat riset).
- Laporan evaluator pihak ketiga tentang evaluasi pra-rilis.
- Teks resmi regulasi yang dirujuk.
- Video *Alignment faking in large language models* lolos verifikasi (`9eXV64O2Xp8`, R43 §12) dan dicantumkan sebagai sematan atau tautan, bukan video produksi kursus.
- Fakta yang wajib dipakai (R43): OWASP Top 10 untuk LLM edisi terbaru adalah 2026 (4 Agu 2026), dengan urutan yang berubah dari edisi 2025; sejak RSP v3.0 Anthropic, "ASL" hanya menunjuk tingkat pengaman yang sedang berlaku, jadi halaman tidak menulis daftar kontrol ASL-4/ASL-5 sebagai ambang yang sudah ditetapkan.

## Miskonsepsi wajib dibahas
- "System prompt yang tegas cukup untuk mencegah penyalahgunaan."
- "Model yang lolos uji keselamatan pasti aman di semua pemakaian."
- "Classifier 99% akurat berarti hampir tidak ada salah blokir."
- "Regulasi hanya urusan pembuat model, bukan pembuat aplikasi."
- "Alignment adalah masalah fiksi ilmiah."

## Batas cakupan
- Prompt injection pada agent sebagai mekanisme: M32. Halusinasi dan kejujuran: M30. Interpretability sebagai alat keselamatan: M41–M42. Lisensi data: M15. Operasi produk: M46.
