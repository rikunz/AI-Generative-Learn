# M46 — LLMOps, Produk, Karier Riset & Capstone

```json
{
  "code": "M46",
  "slug": "llmops-capstone",
  "title": "LLMOps, Produk, Karier Riset & Capstone",
  "short": "LLMOps & capstone",
  "part": "p9",
  "level": "Menengah–lanjut",
  "minutes": 210,
  "prereq": ["M29", "M33", "M39", "M40", "M43"],
  "wave": 7,
  "scope": "Dari prototipe ke produk dan dari pembaca ke praktisi: arsitektur aplikasi, gateway dan routing, evaluasi di CI, observability, kontrol biaya, keputusan prompt vs RAG vs fine-tuning vs agent, rilis dan rollback, peta karier dan cara meneliti, lalu tiga pilihan capstone berrubrik.",
  "anchors": ["s-arsitektur-aplikasi", "s-gateway-routing", "s-evaluasi-di-ci", "s-observability-llm", "s-kontrol-biaya", "s-keputusan-adaptasi", "s-rilis-rollback", "s-karier", "s-meneliti", "s-capstone"],
  "labs": [
    { "id": "lab-arsitektur-produksi-3d", "title": "Arsitektur Produksi", "kind": ["3D", "simulasi"] },
    { "id": "lab-gerbang-regresi", "title": "Gerbang Regresi di CI", "kind": ["2D", "simulasi"] },
    { "id": "lab-pohon-keputusan", "title": "Prompt, RAG, Fine-tuning, atau Agent?", "kind": ["2D"] },
    { "id": "lab-kesiapan-produksi", "title": "Daftar Periksa Kesiapan Produksi", "kind": ["2D"] },
    { "id": "lab-perencana-capstone", "title": "Perencana Capstone", "kind": ["2D"] }
  ],
  "terms": ["LLMOps", "Gateway LLM", "Gerbang regresi", "Tracing", "Observability LLM", "Rollback", "Rilis bertahap", "Data flywheel", "Versi prompt", "Rubrik capstone", "Reproduksi paper", "Circuit breaker", "Fallback", "Badai retry", "Token bucket", "Span", "Konvensi semantik GenAI", "Gerbang tiga hasil", "Non-inferioritas", "Kanari", "Shadow", "Aturan tiga", "ID model tersemat", "Masa pemberitahuan pensiun"],
  "fns": ["opentelemetry.sdk.trace.TracerProvider", "opentelemetry.sdk.trace.Tracer.start_span", "opentelemetry.trace.set_span_in_context", "opentelemetry.sdk.trace.export.in_memory_span_exporter.InMemorySpanExporter", "opentelemetry.sdk.trace.export.SimpleSpanProcessor", "opentelemetry.sdk.resources.Resource.create", "opentelemetry.sdk.trace.id_generator.IdGenerator", "llm_mini.eval.paired_diff", "llm_mini.eval.NGram", "pytest.mark.parametrize", "pytest.fixture"],
  "assets": [],
  "project": ["project/capstone/README.md", "project/tests/test_eval_gate.py"],
  "videos": []
}
```

**Pertanyaan pemandu.** Demo sudah jalan. Apa lagi yang dibutuhkan supaya ia menjadi produk yang bisa dipercaya, dan supaya kamu menjadi orang yang bisa membangun serta menelitinya?

## Tujuan belajar
1. Menggambar arsitektur aplikasi berbasis model bahasa beserta tanggung jawab dan mode gagal tiap komponen.
2. Menjelaskan gateway: routing, fallback, batas laju, pencatatan.
3. Memasang evaluasi sebagai gerbang di CI dengan memperhitungkan derau statistik.
4. Menyebut apa yang harus dicatat dan dipantau: jejak, biaya, latensi, mutu, keluhan.
5. Mengendalikan biaya: caching, routing, batas keluaran, batch.
6. Memutuskan antara prompt, RAG, fine-tuning, dan agent dengan kriteria yang jelas.
7. Merilis perubahan prompt atau model secara bertahap dan menyiapkan rollback.
8. Mengenali peran di bidang ini dan keterampilan tiap peran.
9. Membaca, mereproduksi, dan menulis hasil riset kecil dengan jujur.
10. Menyelesaikan satu capstone dengan rubrik.

## Outline
1. `s-arsitektur-aplikasi` Komponen: antarmuka, gateway, orkestrasi, retrieval, model, tool, penyimpanan, pemantauan.
2. `s-gateway-routing` Gateway dan routing antar model dan penyedia; fallback.
3. `s-evaluasi-di-ci` Kumpulan uji, ambang, interval; evaluasi yang berderau; evaluasi daring.
4. `s-observability-llm` Jejak per permintaan; konvensi telemetri; privasi data log.
5. `s-kontrol-biaya` Anggaran dan peringatan; tuas penghematan.
6. `s-keputusan-adaptasi` Prompt → RAG → fine-tuning → agent: urutan mencoba dan alasan berhenti.
7. `s-rilis-rollback` Versi prompt dan model; rilis bertahap; rollback; perubahan model di sisi vendor.
8. `s-karier` Peran: peneliti, research engineer, applied engineer, infra inferensi, evaluasi, interpretability, keselamatan; peta keterampilan ke modul kursus.
9. `s-meneliti` Dari membaca paper ke mereproduksi ke menyumbang: memilih pertanyaan kecil, baseline yang adil, ablation, melaporkan hasil negatif.
10. `s-capstone` Tiga pilihan capstone dan rubriknya.

## Penurunan & hitungan wajib
- Gerbang regresi: dengan n soal dan akurasi dasar p, berapa penurunan terkecil yang bisa dideteksi pada tingkat keyakinan 95%; peluang gerbang gagal palsu, yang bergantung pada aturan gerbangnya (R46: pada skenario yang sama, aturan naif 45,5% vs aturan bukti regresi 2,6%), jadi halaman wajib menyebut aturannya.
- Anggaran biaya bulanan dari volume permintaan dan biaya per tugas, dengan dan tanpa routing.
- Ukuran rilis bertahap untuk mendeteksi kenaikan tingkat keluhan dari a ke b.

## Lab interaktif wajib
- **`lab-arsitektur-produksi-3d` Arsitektur Produksi** (3D, simulasi). Seluruh komponen di ruang 3D dengan paket permintaan beranimasi; skenario: lalu lintas normal, penyedia model mati, lonjakan, dokumen beracun di retrieval. Klik komponen untuk tanggung jawab, metrik, dan mode gagalnya. *Yang harus disadari:* model hanya satu kotak di antara banyak kotak, dan sebagian besar insiden berasal dari kotak lain.
- **`lab-gerbang-regresi` Gerbang Regresi di CI** (2D, simulasi). Skor dasar dan kandidat pada kumpulan uji berukuran n dengan derau; lab menjalankan gerbang berulang kali dan menghitung seberapa sering ia salah meloloskan atau salah menolak. Gerbang punya tiga hasil: lolos, gagal, dan **RAGU**, supaya lab tidak mengajarkan bahwa "tidak terbukti lebih buruk" sama dengan "setara" (contoh R46: 1-gram vs 3-gram 31/78 vs 31/78 dengan b = c = 21). *Yang harus disadari:* gerbang tanpa interval kepercayaan akan gagal acak dan akhirnya diabaikan tim.
- **`lab-pohon-keputusan` Prompt, RAG, Fine-tuning, atau Agent?** (2D). Pertanyaan berurutan tentang kebutuhan (pengetahuan pribadi, gaya, tindakan, volume, latensi) mengantar ke rekomendasi kategori beserta alasan dan modul yang relevan.
- **`lab-kesiapan-produksi` Daftar Periksa Kesiapan Produksi** (2D). Daftar periksa berkelompok (mutu, keselamatan, biaya, operasi, hukum) yang tersimpan di browser dan bisa diekspor.
- **`lab-perencana-capstone` Perencana Capstone** (2D). Pilih capstone; lab menampilkan tahapan, berkas `llm_mini` yang dipakai, rubrik, dan perkiraan kebutuhan compute; rencana tersimpan di browser.

## Gambar & diagram wajib
- G1 Arsitektur acuan aplikasi.
- G2 Siklus evaluasi: luring, CI, daring.
- G3 Jejak satu permintaan.
- G4 Tangga adaptasi dari prompt ke agent.
- G5 Peta peran dan keterampilan.
- G6 Alur riset kecil dari pertanyaan ke laporan.

## Kode & fungsi wajib
- Tidak ada kartu fungsi wajib; kartu untuk alat observability atau evaluasi bila dicontohkan (nama dari versi terpasang).
- Proyek benang merah (pemilik): `project/capstone/README.md` (tiga capstone: tahapan, berkas `llm_mini` yang dipakai, rubrik, kebutuhan compute bagi pembaca yang punya GPU) dan `project/tests/test_eval_gate.py` (gerbang evaluasi tiga hasil dengan interval kepercayaan sebagai uji pytest; dijalankan pada n-gram Bahasa Mini, bukan GPT mini berbobot acak, karena model mini tidak dilatih agent; fungsi keputusan gerbang didefinisikan di berkas tes karena M46 tidak memiliki modul `llm_mini`; bergantung pada `llm_mini/eval.py` milik M40 dan `llm_mini/bahasa_mini.py` dari Fase 0B). Harga untuk contoh biaya disamakan dengan kalkulator M45 (`cost.py`), dan nama metrik observability mengikuti OpenTelemetry GenAI yang baru (FACTS §2).
- Kode pendamping: `code/gateway_mini.py` (routing dan fallback dengan penyedia tiruan; dijalankan), `code/jejak_contoh.py` (mencatat jejak satu permintaan; dijalankan).

## Aset nyata & tool eksternal
- Tidak ada aset baru; lab memakai kalkulator dan data dari M39, M40, M45.

## Deliverable riset
1. Arsitektur acuan dan pola operasi dari sumber primer (tulisan teknis tim yang mengoperasikan aplikasi model bahasa).
2. Alat evaluasi, observability, dan gateway yang aktif pada tanggal riset, status dan lisensinya (pramuka S3 §6 sebagai petunjuk; perubahan kepemilikan dan lisensi dicek).
3. Konvensi telemetri untuk aplikasi generatif pada tanggal riset.
4. Praktik menghadapi perubahan dan penghentian model di sisi vendor (halaman penghentian resmi).
5. Peta peran dan keterampilan dari lowongan dan tulisan praktisi yang bisa dikutip; hindari angka gaji.
6. Panduan mereproduksi paper dan melaporkan hasil, dari sumber yang diakui.
7. **Rancangan tiga capstone** dengan rubrik: (A) GPT mini Bahasa Indonesia dengan `llm_mini` dari tokenizer sampai server; (B) asisten RAG + agent dengan evaluasi dan pengaman; (C) riset interpretability pada model kecil dengan laporan bergaya paper. Tiap capstone: tahapan, bukti selesai, kriteria penilaian, jalur CPU saja dan jalur GPU.
8. Vektor uji simulasi gerbang regresi.

## Paper & sumber kunci
- Tulisan teknis tentang membangun dan mengoperasikan aplikasi model bahasa (dipilih saat riset).
- Buku rekayasa aplikasi AI yang diakui (edisi dicek saat riset).
- Dokumentasi alat evaluasi dan observability yang aktif.
- Panduan reproduksibilitas dari komunitas riset machine learning.
- Stanford CS336 dan sumber pembanding lain untuk jalur belajar lanjut.

## Miskonsepsi wajib dibahas
- "Kalau demo bagus, produknya tinggal dirilis."
- "Fine-tuning adalah langkah pertama untuk meningkatkan mutu."
- "Evaluasi cukup sekali sebelum rilis."
- "Menjadi peneliti berarti harus punya ribuan GPU."

## Batas cakupan
- Teknik tiap komponen dibahas di modulnya: RAG M29, agent M32–M33, serving M39, evaluasi M40, keselamatan M43, biaya M45.
