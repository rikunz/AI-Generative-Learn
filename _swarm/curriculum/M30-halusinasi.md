# M30 — Halusinasi, Kalibrasi & Kejujuran

```json
{
  "code": "M30",
  "slug": "halusinasi",
  "title": "Halusinasi, Kalibrasi & Kejujuran",
  "short": "Halusinasi & kalibrasi",
  "part": "p6",
  "level": "Menengah–lanjut",
  "minutes": 180,
  "prereq": ["M26", "M29"],
  "wave": 5,
  "scope": "Mengapa model mengarang dan bagaimana itu ditekan, dalam enam lapis: insentif dan skema skor, abstain dan kalibrasi, mekanisme internal, grounding dan sitasi, waktu reasoning dan verifikasi, serta kejujuran agentic. Termasuk cara mengukurnya dan cara membaca angka vendor.",
  "anchors": ["s-taksonomi", "s-kenapa-menebak", "s-kalibrasi", "s-abstain", "s-mekanisme-internal", "s-grounding-verifikasi", "s-kejujuran-agentic", "s-mengukur", "s-angka-vendor", "s-resep-praktis"],
  "labs": [
    { "id": "lab-skor-abstain", "title": "Menebak atau Bilang Tidak Tahu?", "kind": ["2D", "simulasi"] },
    { "id": "lab-kalibrasi", "title": "Diagram Reliabilitas", "kind": ["2D", "aset nyata"] },
    { "id": "lab-risiko-cakupan-3d", "title": "Permukaan Risiko–Cakupan", "kind": ["3D", "simulasi"] },
    { "id": "lab-semantic-entropy", "title": "Semantic Entropy", "kind": ["2D", "simulasi"] },
    { "id": "lab-di-luar-korpus", "title": "Fasih tetapi Mengarang", "kind": ["2D"] },
    { "id": "lab-angka-vendor", "title": "Membaca Angka Halusinasi Vendor", "kind": ["2D", "aset nyata"] }
  ],
  "terms": ["Halusinasi", "Faktualitas", "Kalibrasi", "Expected calibration error", "Diagram reliabilitas", "Abstain", "Selective prediction", "Risiko–cakupan", "Semantic entropy", "Halusinasi input", "Klaim selesai palsu", "Sycophancy", "Temperature scaling", "Konfabulasi", "Behavioral calibration", "Singleton rate", "Net score", "AURC", "Brier score", "Chain-of-Verification"],
  "fns": ["numpy.asarray", "numpy.exp", "numpy.log", "numpy.ceil", "numpy.clip", "numpy.arange", "numpy.argmin", "numpy.cumsum", "math.log", "pandas.read_parquet", "transformers.PreTrainedModel.get_output_embeddings"],
  "assets": ["kalibrasi-data", "halusinasi-vendor"],
  "project": ["project/llm_mini/calibration.py"],
  "videos": []
}
```

**Pertanyaan pemandu.** Mengapa model yang begitu fasih bisa mengarang dengan yakin, dan apa yang benar-benar terbukti menguranginya?

Pemilik kursus meminta "anti halusinasi" dijelaskan rinci. Tidak ada satu trik; modul ini menyusun jawabannya dalam enam lapis yang masing-masing punya bukti, alat ukur, dan batas.

## Tujuan belajar
1. Membedakan jenis halusinasi: bertentangan dengan sumber yang diberikan, tidak didukung sumber, dan salah terhadap dunia.
2. Menjelaskan argumen insentif: bila penilaian hanya menghargai jawaban benar, menebak selalu lebih menguntungkan daripada mengaku tidak tahu.
3. Mengukur kalibrasi: diagram reliabilitas, ECE, dan temperature scaling.
4. Menjelaskan abstain dan prediksi selektif: kurva risiko–cakupan dan ambang keyakinan optimal di bawah skema skor tertentu.
5. Menjelaskan temuan interpretability tentang mekanisme "entitas dikenal atau tidak dikenal" pada tingkat gagasan.
6. Menjelaskan grounding, sitasi, verifikasi mandiri, dan peran waktu reasoning, beserta bukti besarnya efek.
7. Menjelaskan kejujuran agentic: mengarang isi masukan, mengaku selesai padahal belum, dan mengenali situasi evaluasi.
8. Memilih metrik dan benchmark yang tepat, dan membaca angka halusinasi vendor tanpa membandingkan yang tidak sebanding.
9. Menyusun resep berlapis untuk aplikasi nyata.

## Outline
1. `s-taksonomi` Jenis halusinasi dan contoh tiap jenis.
2. `s-kenapa-menebak` Prediksi token berikutnya tidak punya "tidak tahu"; insentif evaluasi; skema skor yang menghukum salah.
3. `s-kalibrasi` Keyakinan vs ketepatan; ECE; kalibrasi base model dibanding chat model. Bukti kuat datang dari laporan teknis GPT-4 (ECE 0,007 base vs 0,074 sesudah post-training); pengukuran sendiri R30 hanya mencakup SmolLM2-135M base vs Instruct, keduanya di tingkat tebakan acak, jadi tidak bisa dipakai sebagai bukti arah.
4. `s-abstain` Menolak menjawab sebagai keterampilan; risiko–cakupan; ambang optimal.
5. `s-mekanisme-internal` Apa yang ditemukan interpretability tentang kapan model memilih menjawab (rinci di M41–M42).
6. `s-grounding-verifikasi` Retrieval, sitasi, verifikasi berantai, waktu reasoning; deteksi dengan sampling berulang.
7. `s-kejujuran-agentic` Halusinasi di dalam kerja agent; mengapa lebih berbahaya; cara mendeteksinya.
8. `s-mengukur` Benchmark faktualitas dan kejujuran; apa yang diukur masing-masing.
9. `s-angka-vendor` Angka di system card: definisi, kondisi, dan mengapa tidak bisa dibandingkan lintas vendor.
10. `s-resep-praktis` Resep berlapis dan daftar periksa.

## Penurunan & hitungan wajib
- Skema skor: benar +1, salah −t, abstain 0 → menjawab hanya menguntungkan bila keyakinan \(p > t/(1+t)\); tabel untuk t = 0, 1, 3, 9.
- ECE dengan 10 bin pada contoh kecil; efek temperature scaling.
- Kurva risiko–cakupan dari daftar (keyakinan, benar/salah).
- Semantic entropy: entropy atas kelompok jawaban yang semakna, contoh 10 sampel.

## Lab interaktif wajib
- **`lab-skor-abstain` Menebak atau Bilang Tidak Tahu?** (2D, simulasi). Model simulasi dengan sebaran keyakinan; pilih skema skor (hanya akurasi, atau salah dihukum); lab menghitung kebijakan terbaik dan skor akhirnya. *Yang harus disadari:* di bawah penilaian "hanya akurasi", model yang selalu menebak menang; halusinasi ikut dilatih oleh cara kita menilai.
- **`lab-kalibrasi` Diagram Reliabilitas** (2D, aset nyata). Pasangan keyakinan dan benar/salah dari model lokal kecil pada soal pilihan ganda (hasil inferensi CPU, praterhitung); diagram reliabilitas, ECE, dan slider temperature scaling. Seri utama (Qwen2.5-0.5B) dijalankan dalam bfloat16 karena float32 melewati batas memori 3 GB per proses venv; halaman menyebutnya. *Yang harus disadari:* model bisa akurat tetapi terlalu yakin, dan itu bisa diperbaiki sebagian tanpa mengubah jawabannya.
- **`lab-risiko-cakupan-3d` Permukaan Risiko–Cakupan** (3D, simulasi). Permukaan tingkat error sebagai fungsi ambang abstain dan mutu kalibrasi; bidang "target error maksimum" yang bisa digeser. *Yang harus disadari:* menurunkan halusinasi lewat abstain selalu dibayar dengan lebih banyak pertanyaan yang tidak dijawab; kalibrasi yang baik membuat harganya lebih murah.
- **`lab-semantic-entropy` Semantic Entropy** (2D, simulasi). Sepuluh jawaban sampel untuk satu pertanyaan; kelompokkan yang semakna; entropy tinggi menandai jawaban yang tidak bisa dipercaya. Contoh saat model konsisten tetapi salah.
- **`lab-di-luar-korpus` Fasih tetapi Mengarang** (2D). Language model Bahasa Mini ditanya fakta yang ada dan yang tidak ada di korpusnya; untuk keduanya ia menghasilkan kalimat yang sama lancarnya. Distribusi token ditampilkan. *Yang harus disadari:* kelancaran tidak membawa informasi tentang kebenaran.
- **`lab-angka-vendor` Membaca Angka Halusinasi Vendor** (2D, aset nyata). Angka bertanggal dari dokumen resmi beberapa vendor, masing-masing dengan definisi metrik dan kondisinya; tombol "bandingkan" memunculkan alasan mengapa perbandingan langsung tidak sah. Vendor tanpa angka resmi tetap tampil dengan baris "tidak ada angka resmi" (mis. Google: model card Gemini 4 tidak memuat metrik halusinasi numerik; R30). Catatan rumus skor Kalai dkk.: di §4.2 paper tertulis "t = 0,75 (penalty 2)", padahal menurut rumusnya sendiri penaltinya 3; halaman tidak boleh menyalin "penalty 2".

## Gambar & diagram wajib
- G1 Taksonomi halusinasi.
- G2 Enam lapis pertahanan dan modul terkait tiap lapis.
- G3 Diagram reliabilitas: terkalibrasi, terlalu yakin, kurang yakin.
- G4 Ambang jawab optimal terhadap hukuman salah.
- G5 Verifikasi berantai dan deteksi lewat sampling.
- G6 Tiga bentuk ketidakjujuran agentic.

## Kode & fungsi wajib
- Tidak ada kartu fungsi wajib.
- Proyek benang merah (pemilik): `project/llm_mini/calibration.py` (ECE, diagram reliabilitas, temperature scaling, kurva risiko–cakupan, skor dengan hukuman; dijalankan).
- Kode pendamping: `code/kalibrasi_cpu.py` (inferensi CPU model kecil pada soal pilihan ganda → sidecar), `code/semantic_entropy_sim.py`, `code/skema_skor.py`.

## Aset nyata & tool eksternal
- `kalibrasi-data`: pasangan keyakinan dan ketepatan hasil pengukuran sendiri. `halusinasi-vendor`: tabel angka resmi bertanggal.

## Deliverable riset
1. Kerangka enam lapis dengan sumber primer tiap lapis (pramuka S1 §6 sebagai titik awal; setiap sumber dibuka ulang).
2. Argumen insentif dari paper aslinya: pernyataan formal, skema skor yang diusulkan, dan kritik terhadapnya.
3. Definisi ECE dan variasinya; hasil pengukuran sendiri pada model lokal kecil (model, soal, jumlah, interval).
4. Semantic entropy dan metode deteksi berbasis sampling dari paper asli.
5. Temuan interpretability tentang entitas dikenal dan tidak dikenal: apa yang benar-benar ditunjukkan, pada model apa.
6. **Tabel angka vendor** (sidecar): metrik, definisi, model, nilai, tanggal, URL; tanpa menyimpulkan peringkat.
7. Benchmark faktualitas dan kejujuran yang aktif pada tanggal riset: apa yang diukur, status kejenuhan.
8. Kejujuran agentic: definisi dan pengukuran dari dokumen resmi vendor dan evaluator pihak ketiga.
9. Detektor halusinasi berbasis encoder kecil sebagai kotak samping (termasuk yang bernama Luna dari Galileo, supaya tidak tertukar dengan tier model GPT-6 Luna).
10. Bukti efek grounding, sitasi, dan waktu reasoning terhadap tingkat error, dengan kondisi.

## Paper & sumber kunci
- Kalai dkk. (2025), *Why Language Models Hallucinate*.
- Guo dkk. (2017), kalibrasi jaringan modern.
- Farquhar dkk. (2024), semantic entropy.
- Min dkk. (2023), FActScore; Wei dkk. (2024), SimpleQA.
- Ferrando dkk. (2024), *Do I Know This Entity?*.
- Dhuliawala dkk. (2023), chain-of-verification.
- System card dan laporan transparansi vendor 2026 (dibuka ulang).

## Miskonsepsi wajib dibahas
- "Halusinasi adalah bug yang akan hilang di versi berikutnya."
- "RAG menghapus halusinasi."
- "Model yang terdengar yakin pasti lebih mungkin benar."
- "Angka halusinasi 3% dan 5% dari dua vendor bisa dibandingkan langsung."
- "Temperature 0 mencegah halusinasi."

## Batas cakupan
- RAG: M29. Logprobs dan decoding: M26. Reasoning: M25. Evaluasi umum: M40. Mekanisme internal rinci: M41–M42. Keselamatan dan penipuan strategis: M43.
