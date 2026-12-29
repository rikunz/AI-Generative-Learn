# M29 — Retrieval-Augmented Generation

```json
{
  "code": "M29",
  "slug": "rag",
  "title": "Retrieval-Augmented Generation",
  "short": "RAG",
  "part": "p6",
  "level": "Menengah–lanjut",
  "minutes": 165,
  "prereq": ["M27", "M28"],
  "wave": 5,
  "scope": "Memberi model pengetahuan yang tidak ada di bobotnya: pipeline RAG dari chunking sampai jawaban bersitasi, query rewriting, reranking, contextual retrieval, RAG agentic, evaluasi RAG, perbandingan dengan konteks panjang, dan pola kegagalannya.",
  "anchors": ["s-kenapa-rag", "s-pipeline-rag", "s-chunking", "s-query", "s-rerank", "s-jawaban-bersitasi", "s-rag-lanjutan", "s-evaluasi-rag", "s-rag-vs-konteks-panjang", "s-kegagalan-rag"],
  "labs": [
    { "id": "lab-pipeline-rag-3d", "title": "Pipeline RAG dari Ujung ke Ujung", "kind": ["3D", "aset nyata"] },
    { "id": "lab-chunking", "title": "Ukuran Chunk & Tumpang-tindih", "kind": ["2D", "aset nyata"] },
    { "id": "lab-rerank", "title": "Ambil Banyak, Urutkan Ulang", "kind": ["2D", "aset nyata"] },
    { "id": "lab-cek-dukungan", "title": "Kalimat Ini Didukung Sumber Mana?", "kind": ["2D", "aset nyata"] },
    { "id": "lab-rag-vs-panjang", "title": "RAG atau Masukkan Semuanya?", "kind": ["2D", "kalkulator"] }
  ],
  "terms": ["RAG", "Chunking", "Tumpang-tindih chunk", "Query rewriting", "HyDE", "Contextual retrieval", "Grounding", "Sitasi", "Faithfulness", "Context precision", "Context recall", "RAG agentic", "GraphRAG", "Span bukti", "Konflik versi", "Answer relevancy", "Late chunking"],
  "fns": ["anthropic.messages.citations", "anthropic.search_result", "openai.responses.file_search", "gemini.file_search", "sentence_transformers.CrossEncoder", "sentence_transformers.CrossEncoder.predict", "llama_index.core.node_parser.SentenceSplitter", "llama_index.core.VectorStoreIndex", "llama_index.core.Document", "llama_index.core.MockEmbedding", "llama_index.core.llms.MockLLM"],
  "assets": ["korpus-mini-id", "rag-praterhitung"],
  "project": ["project/llm_mini/rag.py"],
  "videos": ["v-alur-rag"]
}
```

**Pertanyaan pemandu.** Model tidak tahu isi dokumen kantormu dan pengetahuannya berhenti di tanggal tertentu. Bagaimana membuatnya menjawab dari sumber yang benar dan menunjukkan sumbernya?

## Tujuan belajar
1. Menjelaskan mengapa retrieval diperlukan: pengetahuan pribadi, kebaruan, sitasi, dan biaya.
2. Membangun pipeline RAG: pecah dokumen → indeks → cari → urutkan ulang → susun prompt → jawab dengan sitasi.
3. Memilih strategi chunking dan mengukur akibatnya.
4. Menjelaskan perbaikan di sisi query (rewriting, HyDE, multi-query) dan di sisi indeks (contextual retrieval, metadata).
5. Menjelaskan RAG agentic: model memutuskan kapan dan apa yang dicari.
6. Mengevaluasi RAG pada dua tingkat: retrieval (precision, recall konteks) dan jawaban (faithfulness, relevansi).
7. Membandingkan RAG dengan memasukkan seluruh korpus ke konteks panjang dari sisi biaya, latensi, dan mutu.
8. Mengenali pola kegagalan dan letaknya di pipeline.

## Outline
1. `s-kenapa-rag` Batas pengetahuan parametrik; apa yang diselesaikan dan tidak diselesaikan retrieval.
2. `s-pipeline-rag` Pipeline dasar dan titik keputusan di tiap tahap.
3. `s-chunking` Ukuran, tumpang-tindih, batas struktur dokumen; chunk terlalu kecil dan terlalu besar.
4. `s-query` Menulis ulang query, dokumen hipotetis, beberapa query sekaligus.
5. `s-rerank` Ambil kandidat banyak lalu urutkan ulang dengan cross-encoder.
6. `s-jawaban-bersitasi` Menyusun prompt dengan sumber; meminta sitasi; fitur sitasi di API.
7. `s-rag-lanjutan` Contextual retrieval, graf pengetahuan, RAG agentic dengan tool pencarian.
8. `s-evaluasi-rag` Metrik dan kumpulan uji; juri model dan batasnya.
9. `s-rag-vs-konteks-panjang` Konteks sejuta token + caching vs RAG: kapan masing-masing unggul.
10. `s-kegagalan-rag` Tujuh titik gagal dan cara mendiagnosisnya.

## Penurunan & hitungan wajib
- Jumlah chunk dan token indeks untuk korpus D token pada ukuran chunk c dan tumpang-tindih o.
- Context precision dan context recall pada contoh lima chunk.
- Biaya per pertanyaan: RAG (k chunk) vs seluruh korpus di konteks dengan cache; titik impas terhadap jumlah pertanyaan.

## Lab interaktif wajib
- **`lab-pipeline-rag-3d` Pipeline RAG dari Ujung ke Ujung** (3D, aset nyata). Pertanyaan mengalir melewati stasiun: embed query → cari di indeks → urutkan ulang → susun prompt → jawaban bersitasi. Pencarian leksikal dihitung langsung pada korpus mini Indonesia; skor dense dan jawaban dari data praterhitung. Klik stasiun untuk melihat masukan dan keluarannya. *Yang harus disadari:* mutu jawaban dibatasi oleh tahap terlemah, dan itu sering retrieval, bukan model.
- **`lab-chunking` Ukuran Chunk & Tumpang-tindih** (2D, aset nyata). Slider ukuran chunk dan tumpang-tindih; tingkat temuan pada kumpulan pertanyaan uji dan jumlah token yang masuk prompt. *Yang harus disadari:* chunk kecil mudah ditemukan tetapi kehilangan konteks; chunk besar sebaliknya.
- **`lab-rerank` Ambil Banyak, Urutkan Ulang** (2D, aset nyata). Dua puluh kandidat teratas beserta skor reranker praterhitung; lihat perubahan urutan dan metrik sebelum–sesudah.
- **`lab-cek-dukungan` Kalimat Ini Didukung Sumber Mana?** (2D, aset nyata). Jawaban contoh dipecah per kalimat; tiap kalimat ditautkan ke chunk pendukungnya atau ditandai tidak didukung. Termasuk contoh jawaban yang fasih tetapi tidak didukung. *Yang harus disadari:* retrieval yang benar tidak menjamin jawaban yang setia pada sumber.
- **`lab-rag-vs-panjang` RAG atau Masukkan Semuanya?** (2D, kalkulator). Ukuran korpus, jumlah pertanyaan, harga dan cache (snapshot bertanggal) → biaya dan latensi dua pendekatan dan titik impasnya.

## Gambar & diagram wajib
- G1 Pipeline RAG dasar.
- G2 Chunking dengan tumpang-tindih pada dokumen berstruktur.
- G3 Perbaikan sisi query dan sisi indeks.
- G4 RAG agentic sebagai loop.
- G5 Dua tingkat evaluasi RAG.
- G6 Peta titik gagal.
- Video kandidat `v-alur-rag`: satu pertanyaan melewati pipeline RAG (90 detik).

## Kode & fungsi wajib
- Kartu fungsi: tidak ada yang wajib; kartu `kind: 'api'` untuk fitur sitasi atau pencarian di API vendor bila dipakai, dari dokumentasi resmi.
- Proyek benang merah (pemilik): `project/llm_mini/rag.py` (chunking, indeks dari `retrieval.py`, penyusun prompt bersumber, pemeriksa dukungan sederhana; dijalankan pada korpus mini dengan generator tiruan yang mengutip chunk).
- Kode pendamping: `code/evaluasi_rag.py` (metrik retrieval pada pertanyaan uji; dijalankan), `code/rerank_cpu.py` (cross-encoder kecil di CPU → sidecar), `code/rag_framework.py` (contoh memakai satu framework yang aktif; `[introspeksi]`).

## Aset nyata & tool eksternal
- `korpus-mini-id` (dari M28) untuk pencarian paragraf pendek. `rag-praterhitung` (dibuat builder M29): korpus RAG `korpus_arunika` buatan R29, yaitu 10 dokumen panjang berstruktur tentang dunia fiktif "Kota Arunika" yang sama dengan `korpus-mini-id` (CC0 usulan), 50 pertanyaan uji (6 tidak terjawab dari korpus), skor dense (granite-embedding-97m-multilingual-r2; bila dunia atau model embedding diubah, `rerank_cpu.py` dijalankan ulang), skor reranker, dan jawaban. Jawaban model nyata hanya ada untuk 10 dari 50 pertanyaan (batas waktu dan memori CPU); sisanya jawaban acuan tulisan manusia yang diberi label.
- Jebakan fitur API (R29): sitasi Anthropic tidak bisa digabung dengan structured outputs (400); Gemini File Search tidak bisa digabung dengan Grounding with Google Search; sitasi OpenAI kini berupa anotasi `file_citation` pada `file_search`; grounding Google Search berharga $14 per 1.000 sesudah 5.000 gratis, dengan batas harian 1.500.

## Deliverable riset
1. Pipeline acuan dan praktik chunking dari sumber primer; yang berupa aturan praktis diberi label.
2. Contextual retrieval, dokumen hipotetis, dan RAG berbasis graf: sumber primer, klaim, kondisi.
3. Fitur sitasi dan grounding di API vendor pada tanggal riset (pramuka S1 §6 sebagai petunjuk), dari dokumentasi resmi.
4. Metrik evaluasi RAG dan alatnya (pramuka S3 §6), dengan definisi persis.
5. Model reranker kecil berlisensi permisif untuk aset; hasil skor sebagai sidecar.
6. Kumpulan pertanyaan uji atas korpus mini (≥ 40 pertanyaan dengan chunk relevan dan jawaban acuan), termasuk pertanyaan yang jawabannya tidak ada di korpus. Keputusan orchestrator 24 Des 2026: dipenuhi oleh `korpus_arunika` R29 (50 pertanyaan atas 10 dokumen panjang), karena `korpus-mini-id` belum ada saat riset dan paragraf pendeknya tidak cocok untuk lab chunking; kedua korpus memakai dunia fiktif yang sama.
7. Hasil pengukuran chunking pada korpus mini untuk beberapa ukuran.
8. Bukti dan angka untuk perbandingan RAG dengan konteks panjang.
9. Daftar titik gagal RAG dari literatur.

## Paper & sumber kunci
- Lewis dkk. (2020), RAG.
- Gao dkk. (2022), HyDE.
- Barnett dkk. (2024), tujuh titik gagal RAG.
- Es dkk. (2023), Ragas.
- Edge dkk. (2024), GraphRAG.
- Tulisan teknis vendor tentang contextual retrieval dan dokumentasi fitur sitasi (dibuka saat riset).

## Miskonsepsi wajib dibahas
- "RAG menghilangkan halusinasi."
- "Cukup tambah vector database, masalah selesai."
- "Konteks panjang membuat RAG usang."
- "Skor kemiripan tinggi berarti dokumennya menjawab pertanyaan."

## Batas cakupan
- Embedding dan indeks: M28. Halusinasi dan kalibrasi: M30. Tool pencarian dan loop agent: M31–M32. Evaluasi umum: M40. Arsitektur produk: M46.
