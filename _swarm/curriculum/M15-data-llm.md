# M15 — Data untuk LLM: Korpus, Kurasi, Sintetis & Lisensi

```json
{
  "code": "M15",
  "slug": "data-llm",
  "title": "Data untuk LLM: Korpus, Kurasi, Sintetis & Lisensi",
  "short": "Data untuk LLM",
  "part": "p4",
  "level": "Menengah",
  "minutes": 150,
  "prereq": ["M06", "M14"],
  "wave": 3,
  "scope": "Dari mana triliunan token berasal dan bagaimana diolah: sumber data, pipeline kurasi, deduplikasi, filter kualitas, data sintetis, kontaminasi benchmark, hitungan skala penyimpanan, lisensi dan privasi, serta sumber data Bahasa Indonesia.",
  "anchors": ["s-sumber-data", "s-pipeline-kurasi", "s-dedup", "s-filter-kualitas", "s-data-sintetis", "s-kontaminasi", "s-hitung-skala", "s-lisensi-privasi", "s-data-indonesia"],
  "labs": [
    { "id": "lab-pabrik-data-3d", "title": "Pabrik Pipeline Data", "kind": ["3D", "simulasi"] },
    { "id": "lab-minhash", "title": "Deduplikasi dengan MinHash", "kind": ["2D"] },
    { "id": "lab-kalkulator-korpus", "title": "Token, Terabyte & Waktu", "kind": ["2D", "kalkulator"] },
    { "id": "lab-filter-ambang", "title": "Ambang Filter Kualitas", "kind": ["2D", "simulasi"] },
    { "id": "lab-kontaminasi", "title": "Detektor Kontaminasi", "kind": ["2D"] }
  ],
  "terms": ["Korpus", "Web crawl", "Deduplikasi", "MinHash", "Locality-sensitive hashing", "Filter kualitas", "PII", "Data sintetis", "Model collapse", "Kontaminasi benchmark", "Canary string", "Datasheet", "Shard", "Campuran data", "Shingle", "Kemiripan Jaccard", "Kurva S", "Dekontaminasi", "Epoch efektif", "Manifest"],
  "fns": ["datasets.load_dataset", "datasets.Dataset.map", "datasets.IterableDataset.shuffle", "datasketch.MinHash", "datasketch.MinHashLSH", "hashlib.sha256", "hashlib.sha1", "numpy.random.RandomState"],
  "assets": [],
  "project": ["project/llm_mini/data.py"],
  "videos": []
}
```

**Pertanyaan pemandu.** Dari mana triliunan token itu berasal, dan apa yang dilakukan terhadapnya sebelum model boleh melihatnya?

## Tujuan belajar
1. Memetakan sumber data pretraining: web crawl, buku, kode, data berlisensi, data pengguna yang memilih ikut, dan data sintetis.
2. Menjelaskan pipeline kurasi tahap demi tahap dan apa yang dibuang di tiap tahap.
3. Menghitung kemiripan Jaccard dan estimasinya dengan MinHash; menjelaskan LSH untuk deduplikasi skala besar.
4. Menjelaskan filter kualitas (heuristik, classifier, perplexity) dan komprominya.
5. Menjelaskan peran data sintetis dan distilasi, serta risiko model collapse.
6. Mendeteksi kontaminasi benchmark dan menjelaskan canary string.
7. Menghitung skala: token → byte → penyimpanan → waktu baca, untuk korpus berukuran nyata.
8. Menjelaskan persoalan lisensi, hak cipta, dan data pribadi (termasuk UU PDP), serta menyebut sumber data Bahasa Indonesia beserta lisensinya.

## Outline
1. `s-sumber-data` Peta sumber data dan apa yang dinyatakan resmi oleh lab tentang datanya.
2. `s-pipeline-kurasi` Pipeline: ambil → ekstrak teks → deteksi bahasa → dedup → filter → hapus PII → tokenisasi → shard.
3. `s-dedup` Duplikat persis (hash) dan hampir-duplikat (MinHash + LSH).
4. `s-filter-kualitas` Heuristik, classifier kualitas, filter berbasis perplexity; apa yang hilang bila terlalu ketat.
5. `s-data-sintetis` Data sintetis, distilasi dari model lain, data instruksi; model collapse.
6. `s-kontaminasi` Kontaminasi dan hafalan; canary string; mengapa benchmark cepat usang (rinci di M40).
7. `s-hitung-skala` Hitungan skala: byte per token, ukuran shard, throughput pemuatan.
8. `s-lisensi-privasi` Hak cipta, lisensi dataset, opt-out, data pribadi, datasheet.
9. `s-data-indonesia` Sumber teks Bahasa Indonesia dan bahasa daerah: apa yang tersedia, lisensi, dan lubangnya.

## Penurunan & hitungan wajib
- Jaccard dua himpunan shingle dan bukti bahwa peluang MinHash sama = Jaccard.
- Kurva S untuk LSH dengan b pita × r baris: \(1 - (1 - s^r)^b\).
- Korpus D token: byte mentah, byte setelah tokenisasi (2 atau 4 byte per token), jumlah shard, waktu sekali baca pada throughput tertentu.
- Jumlah epoch efektif = token yang diproses ÷ token unik.

## Lab interaktif wajib
- **`lab-pabrik-data-3d` Pabrik Pipeline Data** (3D, simulasi). Paket dokumen mengalir melewati stasiun pipeline; tiap stasiun punya panel tujuan, parameter, dan potongan kode; penghitung sisa data di ujung. Angka bersumber hanya tersedia sebagai tiga titik jangkar RefinedWeb di teks paper (angka per stasiun di Figure 2 dan Figure 4 DCLM berupa gambar; R15), jadi angka per stasiun dihitung dari korpus mainan atau diberi label ilustratif. *Yang harus disadari:* sebagian besar data mentah dibuang, dan setiap filter membawa bias.
- **`lab-minhash` Deduplikasi dengan MinHash** (2D). Beberapa dokumen pendek (bisa diedit); Jaccard eksak, estimasi MinHash untuk jumlah hash berbeda, dan keputusan LSH; kurva S yang bergeser saat b dan r diubah. *Yang harus disadari:* hampir-duplikat bisa ditemukan tanpa membandingkan semua pasangan.
- **`lab-kalkulator-korpus` Token, Terabyte & Waktu** (2D, kalkulator). Jumlah token → penyimpanan, shard, waktu baca; preset korpus nyata dari sumber yang dikutip.
- **`lab-filter-ambang` Ambang Filter Kualitas** (2D, simulasi). Distribusi skor kualitas dua kelompok dokumen; geser ambang dan lihat berapa yang lolos, berapa dokumen baik yang ikut terbuang, dan dampaknya pada keragaman. Data ilustratif diberi label.
- **`lab-kontaminasi` Detektor Kontaminasi** (2D). "Soal benchmark" dan "korpus training" (Bahasa Mini); deteksi tumpang-tindih n-gram dan canary string; lihat bagaimana skor benchmark naik palsu saat soal bocor. *Yang harus disadari:* skor tinggi bisa berarti hafal, bukan mampu.

## Gambar & diagram wajib
- G1 Peta sumber data pretraining.
- G2 Pipeline kurasi dengan corong penyusutan.
- G3 MinHash: dari shingle ke tanda tangan.
- G4 Pita LSH dan kurva S.
- G5 Lingkaran data sintetis dan model collapse.
- G6 Peta lisensi: boleh dilatih, boleh disebar, boleh komersial.

## Kode & fungsi wajib
- Kartu fungsi: `meta.fns`. Untuk `datasets` catat perubahan besar versi 4 dan 5 (petunjuk pramuka S3 §1.3).
- Proyek benang merah (pemilik): `project/llm_mini/data.py` (teks → token → shard biner + manifest dengan hash; dijalankan pada Bahasa Mini).
- Kode pendamping: `code/minhash_dari_nol.py` (dicocokkan dengan `datasketch`; dijalankan; datasketch 2.0 mengganti skema MinHash default dan 2.1 meminta Python ≥ 3.11, jadi versi dan skema dicatat bersama vektor uji), `code/pipeline_mini.py` (pipeline kurasi mainan end-to-end pada ±200 dokumen buatan; dijalankan).

## Deliverable riset
1. Tabel dataset dan korpus pretraining penting (sidecar JSON, ≥ 20 baris): nama, ukuran, bahasa, lisensi, status akses pada tanggal riset, catatan. Hanya dari halaman resmi.
2. Apa yang dinyatakan resmi oleh lab tentang data training mereka (pramuka S1 §4.1 sebagai titik awal), dengan kutipan dan tanggal.
3. Angka penyusutan pipeline dari laporan teknis yang mempublikasikannya; yang tidak bersumber diberi label ilustratif.
4. Algoritma MinHash dan LSH dengan vektor uji yang dicocokkan dengan `datasketch`.
5. Bukti model collapse dan batas klaimnya, dari sumber primer.
6. Jumlah token training model yang mempublikasikannya, diambil langsung dari paper atau laporan teknisnya, untuk preset kalkulator.
7. **Sumber data Indonesia** (bagian pramuka S4 §6 yang belum terisi): korpus dan dataset Bahasa Indonesia serta bahasa daerah yang aktif, ukuran, lisensi, URL; S4 §3e sebagai titik awal.
8. Status hukum yang relevan pada tanggal riset: UU PDP, ketentuan hak cipta Indonesia tentang teks negara, dan perkara hak cipta data training yang penting. Hanya dari sumber primer; yang belum pasti masuk §15.

## Paper & sumber kunci
- Broder (1997), MinHash; Leskovec, Rajaraman & Ullman, *Mining of Massive Datasets*, bab 3.
- Gebru dkk. (2021), *Datasheets for Datasets*.
- Shumailov dkk. tentang model collapse: versi arXiv 2023 (2305.17493, *The Curse of Recursion*) dan versi Nature 2024 (631(8022):755–759) yang berjudul lain; kutip keduanya.
- Laporan teknis korpus terbuka besar (dicari saat riset) dan laporan teknis model yang merinci datanya.
- Carlini dkk. (2021), *Extracting Training Data from Large Language Models*.

## Miskonsepsi wajib dibahas
- "Makin banyak data selalu makin baik." Kualitas dan duplikasi ikut menentukan.
- "Data di internet bebas dipakai."
- "Data sintetis pasti merusak model." Bergantung pada cara dan porsinya.
- "Kalau soal benchmark tidak ada di korpus, berarti tidak terkontaminasi." Parafrase dan turunan juga bocor.

## Batas cakupan
- Tokenisasi: M06. Skala training dan biaya: M16. Data instruksi dan chat: M22. Evaluasi dan kejenuhan benchmark: M40. Regulasi rinci: M43.
