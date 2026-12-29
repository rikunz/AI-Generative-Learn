# M28 — Embedding Modern & Vector Search

```json
{
  "code": "M28",
  "slug": "embedding-vector-search",
  "title": "Embedding Modern & Vector Search",
  "short": "Embedding & vector search",
  "part": "p6",
  "level": "Menengah–lanjut",
  "minutes": 180,
  "prereq": ["M07", "M14"],
  "wave": 5,
  "scope": "Dari vektor kata ke vektor kalimat dan dokumen: embedding kontekstual, training kontrastif, model embedding 2026, Matryoshka, late interaction dan reranker, lalu pencarian tetangga terdekat (HNSW, IVF, product quantization), vector database, dan hybrid search.",
  "anchors": ["s-kata-ke-kalimat", "s-kontrastif", "s-model-embedding", "s-matryoshka", "s-late-interaction", "s-ann", "s-kuantisasi-vektor", "s-vector-db", "s-hybrid", "s-evaluasi-retrieval"],
  "labs": [
    { "id": "lab-ruang-kalimat-3d", "title": "Ruang Kalimat Bahasa Indonesia", "kind": ["3D", "aset nyata"] },
    { "id": "lab-kontrastif", "title": "Tarik Pasangan, Dorong yang Lain", "kind": ["2D", "training live"] },
    { "id": "lab-hnsw-3d", "title": "Menelusuri Graf HNSW", "kind": ["3D"] },
    { "id": "lab-pq", "title": "Product Quantization", "kind": ["2D", "aset nyata"] },
    { "id": "lab-matryoshka", "title": "Memotong Dimensi", "kind": ["2D", "aset nyata"] },
    { "id": "lab-hybrid-rrf", "title": "BM25 + Dense dengan RRF", "kind": ["2D", "aset nyata"] }
  ],
  "terms": ["Embedding kalimat", "Contrastive learning", "InfoNCE", "Hard negative", "Bi-encoder", "Cross-encoder", "Reranker", "Matryoshka embedding", "Late interaction", "Approximate nearest neighbor", "HNSW", "IVF", "Product quantization", "Vector database", "BM25", "Hybrid search", "Reciprocal rank fusion", "Recall@k"],
  "fns": ["sentence_transformers.SentenceTransformer", "sentence_transformers.SentenceTransformer.encode", "sentence_transformers.SentenceTransformer.similarity", "faiss.IndexFlatIP", "faiss.IndexHNSWFlat", "faiss.IndexIVFPQ", "bm25s.BM25", "sentence_transformers.sentence_transformer.losses.MultipleNegativesRankingLoss", "sentence_transformers.sentence_transformer.losses.MatryoshkaLoss", "sentence_transformers.SentenceTransformerTrainer", "bm25s.tokenize"],
  "assets": ["kalimat-id-emb", "korpus-mini-id"],
  "project": ["project/llm_mini/retrieval.py"],
  "videos": ["v-hnsw"]
}
```

**Pertanyaan pemandu.** Bagaimana menemukan lima kalimat paling relevan di antara sepuluh juta, dalam beberapa milidetik?

## Tujuan belajar
1. Menjelaskan langkah dari embedding kata statis ke embedding kontekstual lalu ke satu vektor per kalimat (pooling).
2. Menurunkan loss InfoNCE dengan negatif dalam batch dan menjelaskan peran temperature dan hard negative.
3. Membedakan bi-encoder, cross-encoder (reranker), dan late interaction dari sisi biaya dan mutu.
4. Menjelaskan Matryoshka embedding dan kuantisasi vektor (int8, biner) sebagai cara menghemat penyimpanan.
5. Menjelaskan pencarian tetangga terdekat aproksimasi: HNSW, IVF, product quantization, dan kompromi recall terhadap kecepatan dan memori.
6. Memilih vector store sesuai kebutuhan dan menghitung memorinya.
7. Menggabungkan pencarian leksikal dan dense dengan reciprocal rank fusion.
8. Mengevaluasi retrieval dengan recall@k, MRR, dan nDCG.

## Outline
1. `s-kata-ke-kalimat` Embedding kontekstual; pooling; mengapa rata-rata token biasa saja kurang baik; anisotropi.
2. `s-kontrastif` Training kontrastif: pasangan positif, negatif dalam batch, InfoNCE, hard negative.
3. `s-model-embedding` Model embedding pada tanggal riset: dari encoder kecil sampai embedder berbasis LLM; instruksi pada query; multibahasa dan Bahasa Indonesia; lisensi.
4. `s-matryoshka` Matryoshka: satu model, banyak ukuran vektor.
5. `s-late-interaction` Late interaction dan cross-encoder; pipeline ambil lalu urutkan ulang.
6. `s-ann` Pencarian eksak vs aproksimasi; HNSW dan IVF.
7. `s-kuantisasi-vektor` Product quantization, int8, biner; memori per sejuta vektor.
8. `s-vector-db` Library indeks vs vector database; filter metadata; pilihan yang umum.
9. `s-hybrid` BM25, hybrid search, reciprocal rank fusion.
10. `s-evaluasi-retrieval` Metrik retrieval dan papan peringkat embedding; cara membacanya.

## Penurunan & hitungan wajib
- InfoNCE untuk batch N pasangan: \(-\tfrac{1}{N}\sum_i \log \tfrac{e^{s_{ii}/\tau}}{\sum_j e^{s_{ij}/\tau}}\); contoh 3 pasangan.
- Memori sejuta vektor: float32 pada 384, 1.024, dan 4.096 dimensi; int8; biner; PQ dengan m subruang 8-bit.
- Skor BM25 untuk satu query pada korpus tiga dokumen.
- RRF: \(\sum 1/(k + \text{peringkat})\) untuk dua daftar.
- Kompleksitas pencarian HNSW secara kualitatif dan peran parameter M dan ef.

## Lab interaktif wajib
- **`lab-ruang-kalimat-3d` Ruang Kalimat Bahasa Indonesia** (3D, aset nyata). Beberapa ratus kalimat Indonesia buatan sendiri dari beberapa topik, di-embed model multibahasa kecil (praterhitung) dan diproyeksikan ke 3D. Pilih kalimat atau query dari daftar; tetangga terdekat dihitung di dimensi penuh. Termasuk parafrase, negasi, dan kalimat lintas bahasa. *Yang harus disadari:* kalimat bermakna sama berdekatan walau kata-katanya berbeda; negasi sering tetap dekat, dan itu batas embedding.
- **`lab-kontrastif` Tarik Pasangan, Dorong yang Lain** (2D, training live). Titik pasangan di bidang 2D dilatih dengan InfoNCE di browser; slider temperature dan ukuran batch. *Yang harus disadari:* negatif dalam batch membentuk ruang; temperature mengatur seberapa keras negatif didorong.
- **`lab-hnsw-3d` Menelusuri Graf HNSW** (3D). Lapisan graf bertingkat di ruang 3D; pencarian rakus turun dari lapisan atas ke bawah; slider M dan ef; readout simpul yang dikunjungi dan recall terhadap pencarian eksak. *Yang harus disadari:* lapisan atas memberi lompatan jauh, lapisan bawah memberi ketelitian.
- **`lab-pq` Product Quantization** (2D, aset nyata). Vektor nyata dipecah menjadi subruang; codebook dilatih dengan k-means di browser; error rekonstruksi, memori, dan recall untuk beberapa pengaturan. Ukuran codebook di browser dibatasi K ∈ {4, 16, 64}: dengan ±300 vektor aset, codebook 8-bit (K = 256) praktis menghafal titik sehingga recall-nya menyesatkan (faiss memperingatkan bila titik latih < 39·K; R28).
- **`lab-matryoshka` Memotong Dimensi** (2D, aset nyata). Vektor kalimat dipotong ke dimensi lebih kecil; kualitas retrieval dan penyimpanan per ukuran. Model aset `granite-311m` memang dilatih Matryoshka (README dan arXiv 2605.13521), jadi lab memakai pemotongan sungguhan; pembandingnya pemotongan PCA dan granite-97m (bukan MRL).
- **`lab-hybrid-rrf` BM25 + Dense dengan RRF** (2D, aset nyata). Query pada korpus mini Indonesia: peringkat BM25 (dihitung langsung), peringkat dense (praterhitung), dan gabungan RRF berdampingan; contoh query yang hanya dimenangkan salah satu. *Yang harus disadari:* pencarian leksikal dan semantik gagal pada kasus berbeda, sehingga gabungannya lebih tangguh.

## Gambar & diagram wajib
- G1 Dari token ke satu vektor kalimat.
- G2 Matriks kemiripan batch pada InfoNCE.
- G3 Bi-encoder, cross-encoder, late interaction berdampingan.
- G4 Lapisan HNSW.
- G5 Product quantization: pecah, kuantisasi, gabung.
- G6 Pipeline retrieval dua tahap.
- Video kandidat `v-hnsw`: satu pencarian menuruni graf HNSW (60 detik).

## Kode & fungsi wajib
- Kartu fungsi: `meta.fns` (nama dicek dengan introspeksi versi terpasang).
- Proyek benang merah (pemilik): `project/llm_mini/retrieval.py` (BM25 dari nol, pencarian cosine eksak, RRF; dijalankan pada korpus mini).
- Kode pendamping: `code/embed_korpus_cpu.py` (model embedding kecil di CPU → sidecar aset), `code/hnsw_mainan.py` (HNSW dari nol untuk ratusan titik; dijalankan), `code/faiss_banding.py` (indeks datar, HNSW, IVF-PQ pada vektor nyata: recall dan memori; dijalankan).

## Aset nyata & tool eksternal
- `kalimat-id-emb`: ±400 kalimat buatan sendiri + embedding + koordinat 3D. `korpus-mini-id`: ±300 paragraf pendek buatan sendiri yang sengaja fiktif (dunia "Kota Arunika", R28) + embedding int8 berskala + pertanyaan uji dengan jawaban; dibuat orchestrator pra-gelombang 5 (FOUNDATION-SPEC §5). Embedding di sidecar R28 (±1,0 MB) boleh dipindah ke `assets/models/` saat aset dibuat.
- Tool yang ditautkan: Embedding Atlas, TensorBoard Embedding Projector.

## Deliverable riset
1. Penurunan InfoNCE dan cek numerik; pooling yang dipakai model aset.
2. **Model embedding untuk aset**: kandidat multibahasa kecil berlisensi permisif yang mendukung Bahasa Indonesia (pramuka S3 §7.2 dan S4 §3b), ID, ukuran, lisensi; yang tanpa lisensi tidak dipakai. Hasil embedding sebagai sidecar.
3. Peta model embedding pada tanggal riset (papan peringkat resmi dibuka langsung bila bisa; bila hanya agregator, beri tanda), dengan ukuran dan lisensi.
4. Algoritma HNSW, IVF, PQ dari paper asli; vektor uji untuk lab; signature `faiss` terpasang.
5. Rumus BM25 persis yang dipakai library dan vektor uji; RRF.
6. Status vector store yang umum (pramuka S3 §6) dan hitungan memori per sejuta vektor.
7. Korpus mini dan kalimat lab: ditulis sendiri atau dari sumber berlisensi bebas; sertakan pertanyaan uji dan dokumen relevannya untuk metrik.
8. Pengukuran `lab-matryoshka` dan `lab-pq` pada aset (recall terhadap pencarian eksak).

## Paper & sumber kunci
- Reimers & Gurevych (2019), Sentence-BERT; Gao, Yao & Chen (2021), SimCSE.
- Oord, Li & Vinyals (2018), InfoNCE; Karpukhin dkk. (2020), DPR.
- Kusupati dkk. (2022), Matryoshka; Khattab & Zaharia (2020), ColBERT.
- Malkov & Yashunin (2016), HNSW; Jégou, Douze & Schmid (2011), product quantization.
- Robertson & Zaragoza (2009), BM25; Cormack dkk. (2009), RRF.
- Muennighoff dkk. (2022), MTEB.
- Video kandidat (S4 §5b): *RAG Explained: Embedding, Sentence BERT, Vector DB (HNSW)* (Umar Jamil).

## Miskonsepsi wajib dibahas
- "Embedding menangkap makna dengan sempurna." Negasi dan angka sering lolos.
- "Vector database selalu diperlukan." Untuk ribuan dokumen, pencarian eksak cukup.
- "Pencarian semantik selalu mengalahkan kata kunci."
- "Model embedding terbesar selalu pilihan tepat."

## Batas cakupan
- Embedding kata statis dan PCA: M07. Encoder dan masked LM: M14. Pipeline RAG utuh: M29. Embedding multimodal: M34. Kuantisasi bobot model: M38.
