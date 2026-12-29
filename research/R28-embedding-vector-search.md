# R28 — Embedding Modern & Vector Search
> Riset swarm • Tanggal: 2026-12-24 • Modul: modules/m28-embedding-vector-search/ • Status: final

## 0. Ringkasan untuk builder

1. **Model aset: `ibm-granite/granite-embedding-311m-multilingual-r2`** (Apache-2.0, dibuat di HF 2026-04-20, rilis README 29 April 2026, revisi `44399559930365213510b1ee2eb15ded83374f0e`). ModernBERT 22 lapis, d = 768, konteks 32.768 token, 311.664.384 parameter, **pooling CLS + normalisasi L2**, prompt query/dokumen kosong, dan **dilatih Matryoshka** (README: 512/384/256/128). Bahasa Indonesia termasuk 52 bahasa "enhanced support". Unduhan ±657 MB (bobot bf16 623 MB). Inferensi CPU float32 di mesin pembuat: 400 kalimat 19,4 detik, 300 paragraf 48,3 detik. Saudaranya `granite-embedding-97m-multilingual-r2` (384-d, **tidak** Matryoshka) dipakai sebagai pembanding.
2. **Aset sudah dibuat sebagai data di sidecar** `research/data/R28-embedding-vector-search.json`: `kalimat_id_emb` (400 kalimat tulisan sendiri + embedding int8 + koordinat UMAP-3D dan PCA-3D) dan `korpus_mini_id` (30 dokumen × 10 paragraf = 300 paragraf tentang **kota fiktif Arunika**, 60 pertanyaan uji dengan paragraf relevan dan jawaban acuan, termasuk 5 yang tidak terjawab). Builder dan orchestrator tinggal mengemas, atau menjalankan ulang `embed_korpus_cpu.py` dan membandingkan.
3. **Aha moment terbesar (diukur): negasi hampir tidak terlihat oleh embedding.** Pada 80 kelompok makna, cosine rata-rata kalimat asli ke negasinya 0,982, ke parafrasanya hanya 0,932. Tetangga terdekat kalimat asli adalah **negasinya pada 60 dari 80 kelompok**, varian "satu detail diganti" pada 18, parafrasa hanya 1. Polanya sama pada model 97m (negasi lebih dekat daripada parafrasa di 80/80 kelompok). Ini bukti langsung untuk miskonsepsi "embedding menangkap makna dengan sempurna".
4. **Aha kedua: lintas bahasa.** Terjemahan Inggris sedekat parafrasa Indonesia (cosine 0,939 vs 0,932). Query "the weather tomorrow" menemukan kalimat Indonesia "Besok diperkirakan cerah sepanjang hari" di peringkat dua.
5. **Aha ketiga: nilai cosine mutlak tidak bermakna, peringkatlah yang bermakna.** Dua kalimat asli dari topik berbeda pun bercosine rata-rata 0,767 (topik sama 0,804). Ruang kalimat anisotropik, persis seperti peringatan R07 untuk vektor kata. Konsekuensi praktis yang terukur: pertanyaan yang **tidak** punya jawaban di korpus tetap mendapat cosine top-1 0,882–0,949, bertumpang tindih dengan pertanyaan terjawab (rata-rata 0,928, minimum 0,851). Ambang cosine tidak bisa dipakai untuk mendeteksi "jawaban tidak ada" (bahan M29/M30).
6. **Hybrid menang, terukur pada korpus mini (55 pertanyaan terjawab):** MRR@10 BM25 0,707, dense 0,839, RRF (k = 60) 0,881; nDCG@10 0,756 / 0,867 / 0,900. Per jenis: pertanyaan leksikal BM25 0,883 > dense 0,858; pertanyaan semantik BM25 0,429 ≪ dense 0,759; RRF terbaik di ketiga jenis. Contoh untuk lab: "Perda Nomor 5 Tahun 2023" (BM25 peringkat 1, dense 24, RRF 1) dan "Kartu identitas saya retak dan tidak terbaca…" (BM25 12, dense 1, RRF 1).
7. **Matryoshka nyata vs bukan Matryoshka (lab-matryoshka):** memotong vektor 311m (MRL) dari 768 ke 256 dimensi mempertahankan nDCG@10 0,862 dari 0,867 (99,4%); ke 128: 0,852. Memotong 97m (bukan MRL) dari 384 ke 128 menurunkan nDCG@10 dari 0,784 ke 0,738, ke 64: 0,669. PCA lebih tahan pada keduanya, tetapi PCA dipasang pada data yang sama (diuntungkan) dan itu harus ditulis.
8. **PQ (lab-pq):** pada 300 paragraf 768-d, m = 8 subruang dengan K = 16 (4 byte per vektor, kompresi 768×) memberi recall@10 0,472; m = 96, K = 16 (48 byte): 0,712. Angka K = 256 (0,885–0,923) **terlalu optimistis** karena 300 titik untuk 256 centroid berarti codebook hampir menghafal titik. Lab memakai K ∈ {4, 16, 64} dan menulis peringatan ini.
9. **HNSW (lab-hnsw-3d):** implementasi dari nol yang deterministik (RNG mulberry32 kursus) sudah diuji. Pelajaran yang terukur: dengan **seleksi tetangga heuristik** (Algoritma 4 paper), M = 4 mencapai recall@5 1,0 pada 300 titik 3D berkelompok sambil mengunjungi ±38–56 simpul; dengan **seleksi sederhana** (M terdekat) recall hanya 0,56–0,72 karena kelompok terputus. Saat N naik 300 → 3.000, simpul yang dikunjungi hanya naik 58,5 → 81,3 (19,5% → 2,7% dari N).
10. **Pencarian eksak sering cukup.** faiss `IndexFlatIP` pada 100.000 vektor 384-d: 0,37 ms per query (batch 1.000 query, 4 thread). HNSW M = 32 baru mencapai recall@10 0,925 pada efSearch 256 dan saat itu malah lebih lambat (0,55 ms). Ini bahan miskonsepsi "vector database selalu diperlukan".
11. **InfoNCE diturunkan dan dicek numerik**: contoh 3 pasangan memberi loss 0,776 (τ = 1), 0,0512 (τ = 0,1), 0,0062 (τ = 0,05); gradien analitik \((p_{ij}-\delta_{ij})/(N\tau)\) cocok dengan beda hingga. Pada data nyata (16 pasangan asli–parafrasa, τ = 0,05) loss 0,519; menambahkan kalimat negasi sebagai **hard negative** menaikkan loss ke 1,472. Itulah alasan hard negative perlu: negatif acak terlalu mudah.
12. **API yang berubah (sentence-transformers 6.3.0):** kelas kini tinggal di `sentence_transformers.sentence_transformer.model` (impor level atas tetap jalan); ada `encode_query`/`encode_document`; `get_sentence_embedding_dimension` diganti `get_embedding_dimension` (FutureWarning); `normalize_embeddings=False` default; **`truncate_dim` memotong sesudah modul Normalize sehingga vektor tidak lagi bernorma 1 bila `normalize_embeddings=False` (default)** (terukur: norma 0,534 pada 128 dimensi). Di 6.3.0 `normalize_embeddings=True` dijalankan **sesudah** pemotongan (kode `sentence_transformer/model.py` baris 981–1003), jadi berikan `normalize_embeddings=True` atau pakai cosine, bukan dot product. `precision="ubinary"` menghasilkan 96 byte untuk 768 dimensi.
13. **faiss 1.16.1:** default `IndexHNSWFlat` efConstruction 40, efSearch 16, metrik L2; untuk cosine pakai `faiss.METRIC_INNER_PRODUCT` + vektor ternormalisasi. `IndexIVFPQ` default nprobe 1 (recall rendah bila lupa diubah). Wiki faiss: memori HNSW = (d·4 + M·2·4) byte per vektor; kini juga menyarankan indeks graf `SVSVamana`.
14. **bm25s 0.3.17:** default `method='lucene'`, k1 = 1,5, b = 0,75; idf = ln(1 + (N − df + 0,5)/(df + 0,5)); bagian tf **tanpa faktor (k1 + 1)**. `bm25s.tokenize` default **stopword Inggris** dan regex `(?u)\b\w\w+\b` yang membuang token satu karakter ("F-2.01" menjadi hanya "01"). Tidak ada daftar stopword Indonesia: pakai `stopwords=None` atau daftar sendiri. BM25 dari nol di `retrieval.py` terbukti identik dengan bm25s (selisih maks 8,7·10⁻⁷).
15. **Jebakan terbesar halaman:** (a) memplot 768-d ke 3D lalu menilai tetangga dari gambar: PCA-3D hanya menjelaskan 14,6% varians dan mempertahankan 37% dari 10 tetangga terdekat; UMAP-3D 65%. Tetangga di lab **dihitung di dimensi penuh**. (b) Membandingkan skor MTEB dari versi benchmark berbeda. (c) Lupa normalisasi atau lupa nprobe/efSearch.

## 1. Urutan pengajaran yang direkomendasikan

| # | Anchor | Isi | Gambar/lab | Menit |
|---|---|---|---|---|
| 0 | (pembuka) | Pertanyaan pemandu: lima kalimat paling relevan di antara sepuluh juta dalam beberapa milidetik. Peta anatomi LLM dengan segmen embedding disorot, lalu panah keluar ke "embedding untuk pencarian". | — | 5 |
| 1 | `s-kata-ke-kalimat` | Dari vektor kata statis (tautan M07) ke vektor per kemunculan (tautan M14) ke satu vektor per kalimat. Pooling CLS, mean, last-token; mengapa rata-rata token BERT mentah kurang baik; anisotropi (Ethayarajh 2019) dan apa artinya bagi cosine; batas: negasi dan angka. | G1, `lab-ruang-kalimat-3d` | 25 |
| 2 | `s-kontrastif` | Pasangan positif, negatif dalam batch, InfoNCE diturunkan dari softmax + cross-entropy, temperature, hard negative, SimCSE dan DPR sebagai dua resep. | G2, `lab-kontrastif` | 25 |
| 3 | `s-model-embedding` | Peta model 24 Des 2026: encoder kecil (granite, e5), embedder berbasis LLM (Qwen3-Embedding, harrier), API (OpenAI, Gemini, Voyage, Cohere); instruksi pada query; Bahasa Indonesia; lisensi. | tabel dari sidecar | 15 |
| 4 | `s-matryoshka` | Satu model, banyak ukuran vektor: loss bertingkat, hasil paper, pengukuran pada aset (MRL vs bukan MRL vs PCA). | `lab-matryoshka` | 15 |
| 5 | `s-late-interaction` | Bi-encoder, cross-encoder, late interaction (ColBERT MaxSim) dari sisi biaya dan mutu; pipeline ambil lalu urutkan ulang. | G3, G6 | 15 |
| 6 | `s-ann` | Eksak vs aproksimasi; recall vs kecepatan; IVF (klaster + nprobe); HNSW (lapis, M, efConstruction, efSearch, heuristik tetangga). | G4, `lab-hnsw-3d`, video `v-hnsw` | 25 |
| 7 | `s-kuantisasi-vektor` | float32 → float16 → int8 → biner; product quantization; hitungan memori per sejuta vektor; rescoring. | G5, `lab-pq` | 20 |
| 8 | `s-vector-db` | Library indeks vs vector database: filter metadata, pembaruan, replikasi; pilihan umum dan versinya; kapan tidak perlu. | tabel | 10 |
| 9 | `s-hybrid` | BM25 diturunkan dengan angka, mengapa leksikal dan semantik gagal di kasus berbeda, RRF. | `lab-hybrid-rrf` | 15 |
| 10 | `s-evaluasi-retrieval` | Recall@k, MRR, nDCG dengan contoh hitung; papan MTEB/MMTEB dan cara membacanya; mengukur pada data sendiri. | tabel metrik dari korpus mini | 10 |

Alasan urutan: konsep representasi (1–5) dulu karena ANN (6–7) baru bermakna setelah pembaca tahu apa yang dicari. `s-matryoshka` diletakkan sebelum `s-late-interaction` karena keduanya soal "berapa banyak angka per dokumen", lalu `s-kuantisasi-vektor` menutup tema yang sama dari sisi indeks. Bagian tambahan yang disarankan (tanpa anchor wajib baru): kotak "Kapan cukup pakai numpy" di akhir `s-ann`, berisi angka faiss Flat 0,37 ms.

## 2. Penjelasan konsep inti

### 2.1 Dari kata ke kalimat (`s-kata-ke-kalimat`)

**Intuisi.** M07 memberi satu vektor tetap per kata: "bisa" (racun) dan "bisa" (mampu) berbagi vektor. Transformer di M14 memberi vektor per **kemunculan**: vektor "bisa" di "Bisa ular kobra sangat mematikan" berbeda dari "Saya bisa berenang". Untuk pencarian, kita butuh satu langkah lagi: satu vektor untuk seluruh kalimat atau paragraf, supaya dua teks bisa dibandingkan dengan satu cosine.

**Definisi formal.** Encoder menghasilkan matriks keadaan tersembunyi \(H \in \mathbb{R}^{T \times d}\) untuk T token. **Pooling** meringkasnya menjadi \(e \in \mathbb{R}^{d}\):
- CLS: \(e = H_{0}\) (token pertama; dipakai model aset granite);
- mean: \(e = \frac{1}{\sum_t m_t}\sum_t m_t H_t\) dengan mask padding \(m_t \in \{0,1\}\) (dipakai e5, all-MiniLM);
- last-token: \(e = H_{T-1}\) (embedder berbasis decoder seperti Qwen3-Embedding dan harrier, karena hanya token terakhir yang "melihat" seluruh teks di bawah causal mask).
Lalu biasanya normalisasi L2: \(\hat e = e/\lVert e\rVert\), sehingga cosine = dot product.

**Mengapa rata-rata token BERT mentah kurang baik.** BERT tidak dilatih agar jarak antar-rata-rata bermakna. Di tabel STS Sentence-BERT, rata-rata token BERT tanpa fine-tuning hanya mencapai korelasi rata-rata 54,81 dan vektor CLS 29,19, lebih buruk daripada rata-rata vektor GloVe (61,32). Sentence-BERT (Reimers & Gurevych 2019) juga menyatakan bahwa mencari pasangan paling mirip di antara 10.000 kalimat dengan BERT sebagai cross-encoder butuh ±50 juta inferensi (±65 jam), sedangkan SBERT, yang melatih BERT dengan struktur siamese agar embedding-nya bisa dibandingkan dengan cosine, menurunkannya menjadi ±5 detik. SimCSE (Gao, Yao & Chen 2021) menunjukkan secara teoretis dan empiris bahwa objektif kontrastif "regularizes pre-trained embeddings' anisotropic space to be more uniform".

**Anisotropi.** Ethayarajh (2019): representasi kontekstual "are not isotropic in any layer" pada ELMo, BERT, dan GPT-2, dan "less than 5% of the variance in a word's contextualized representations can be explained by a static embedding". Akibatnya vektor menumpuk di kerucut sempit dan cosine dua teks acak jauh dari nol. Diukur pada aset (granite-311m, int8-dequant): cosine rata-rata antar-kalimat asli **beda topik 0,767**, sama topik 0,804. Selisihnya kecil, tetapi peringkat tetap benar. Pesan untuk pembaca: **baca peringkat, jangan baca angka cosine mutlak**, dan jangan membandingkan angka cosine antar-model.

**Contoh angka (granite-311m, dari sidecar `uji_ruang_kalimat`).** Kalimat "Nasi goreng ini terlalu pedas untuk anak-anak." Lima tetangga terdekat:

| Peringkat | Kalimat | Varian | Cosine |
|---|---|---|---|
| 1 | Nasi goreng ini tidak terlalu pedas untuk anak-anak. | negasi | 0,9945 |
| 2 | Nasi goreng ini terlalu asin untuk anak-anak. | satu detail diganti | 0,9902 |
| 3 | Anak kecil akan kepedasan kalau makan nasi goreng ini. | parafrasa | 0,9619 |
| 4 | This fried rice is too spicy for children. | Inggris | 0,9429 |

Ringkasan 80 kelompok (granite-311m): cosine asli–negasi 0,982; asli–"ganti" 0,979 (40 kelompok yang punya varian ini); asli–Inggris 0,939; asli–parafrasa 0,932; negasi lebih dekat daripada parafrasa di 78 dari 80 kelompok. Tetangga-1 = negasi pada 60 kelompok, "ganti" 18, parafrasa 1, Inggris 1. Granite-97m: 0,974 / 0,977 / 0,888 / 0,890; tetangga-1 negasi 60, "ganti" 20.

**Polisemi.** Dua kalimat dengan kata sama tetapi makna beda ("Bunga mawar itu mekar…" vs "Bunga deposito bank itu enam persen per tahun") bercosine rata-rata 0,797 pada 20 pasangan, hampir sama dengan dua kalimat beda topik (0,767). Empat tetangga teratas "Bunga deposito…" adalah kelompok suku bunga bank (`ekonomi-03`, cosine 0,869–0,889) dan yang kelima kalimat menabung (`ekonomi-08-asli`, 0,863): konteks menang atas kata permukaan. Ini kontras langsung dengan embedding statis M07. Namun pemisahan tidak sempurna: tetangga pertama "Bisa ular kobra sangat mematikan." adalah "Orang yang beruang bisa membeli rumah mewah." (0,841), yang memuat kata "bisa" dalam arti "mampu".

**Miskonsepsi.** "Embedding menangkap makna dengan sempurna." Bukti di atas: negasi, angka, hari, dan antonim hampir tidak menggeser vektor. NevIR (Weller dkk., EACL 2024) menemukan "most information retrieval models (including SOTA ones) do not consider negation, performing the same or worse than a random ranking", dan cross-encoder paling baik, disusul late interaction, sedangkan bi-encoder terakhir. Weller dkk. (ICLR 2026, arXiv 2508.21038) membuktikan bahwa banyaknya himpunan top-k yang bisa dikembalikan sebuah query dibatasi dimensi embedding, dan model terdepan gagal pada dataset LIMIT yang sederhana.

### 2.2 Training kontrastif dan InfoNCE (`s-kontrastif`)

**Intuisi.** Kita punya pasangan yang seharusnya dekat: (pertanyaan, paragraf jawabannya), (kalimat, parafrasanya), (judul, isi). Latih encoder supaya setiap pasangan saling dekat dan menjauh dari semua teks lain di batch yang sama. Teks lain di batch itu gratis menjadi **negatif dalam batch**.

**Definisi.** Batch berisi N pasangan \((q_i, p_i)\). Hitung matriks kemiripan \(s_{ij} = \cos(f(q_i), f(p_j))\). Baris i adalah soal klasifikasi N kelas: dari N kandidat, mana pasangan q_i? Jawabannya kolom i.

**Penurunan.** Softmax baris i dengan temperature τ:
$$ p_{ij} = \frac{e^{s_{ij}/\tau}}{\sum_{k=1}^{N} e^{s_{ik}/\tau}} $$
Cross-entropy terhadap kelas benar i, dirata-rata atas baris:
$$ \mathcal{L} = -\frac{1}{N}\sum_{i=1}^{N}\log p_{ii} = -\frac{1}{N}\sum_{i=1}^{N} \log \frac{e^{s_{ii}/\tau}}{\sum_{j} e^{s_{ij}/\tau}} $$
Inilah InfoNCE (van den Oord, Li & Vinyals 2018, "Representation Learning with Contrastive Predictive Coding"; paper itu memakai skor \(f(x, c)\) umum dan menyebut "a probabilistic contrastive loss … tractable by using negative sampling"). Di sentence-transformers namanya `MultipleNegativesRankingLoss` dengan `scale=20.0` (= 1/τ, jadi τ = 0,05) sebagai default (introspeksi 6.3.0); kartu model sentence-transformers yang memakai loss ini mencantumkan arXiv 1705.00652 (Henderson dkk. 2017, Smart Reply) sebagai rujukan.

**Gradien.** Karena \(\partial \mathcal{L}/\partial z_{ij} = \frac{1}{N}(p_{ij}-\delta_{ij})\) untuk logit \(z_{ij}=s_{ij}/\tau\),
$$ \frac{\partial \mathcal{L}}{\partial s_{ij}} = \frac{p_{ij}-\delta_{ij}}{N\tau}. $$
Positif ditarik dengan kekuatan \((1-p_{ii})/(N\tau)\); negatif j didorong sebanding dengan \(p_{ij}\), yaitu sebanding dengan **seberapa mirip** ia dengan query. Negatif yang sudah jauh hampir tidak didorong. Temperature kecil membuat softmax tajam: dorongan terkonsentrasi pada negatif tersulit.

**Contoh 3 pasangan (wajib; dicek numerik, sidecar `uji_infonce`).**
$$ S = \begin{pmatrix} 0{,}9 & 0{,}2 & 0{,}1 \\ 0{,}3 & 0{,}8 & 0{,}4 \\ 0{,}0 & 0{,}5 & 0{,}7 \end{pmatrix} $$
τ = 1. Baris 1: \(e^{0,9}=2{,}4596\), \(e^{0,2}=1{,}2214\), \(e^{0,1}=1{,}1052\); jumlah 4,7862; \(p_{11}=0{,}5139\). Baris 2: \(e^{0,3}=1{,}3499\), \(e^{0,8}=2{,}2255\), \(e^{0,4}=1{,}4918\); \(p_{22}=2{,}2255/5{,}0672=0{,}4392\). Baris 3: \(1\), \(1{,}6487\), \(2{,}0138\); \(p_{33}=0{,}4319\). Loss = (0,6657 + 0,8228 + 0,8396)/3 = **0,7760**. Gradien \(\partial\mathcal L/\partial s_{12} = 0{,}2552/3 = 0{,}0851\) (analitik dan beda hingga sama: 0,085065).

| τ | p₁₁, p₂₂, p₃₃ | Loss |
|---|---|---|
| 1 | 0,514; 0,439; 0,432 | 0,7760 |
| 0,1 | 0,9988; 0,9756; 0,8801 | 0,0512 |
| 0,05 | 1,0000; 0,9996; 0,9820 | 0,0062 |

Batas atas yang berguna: bila semua \(s_{ij}\) sama (model belum belajar), \(p_{ii}=1/N\) dan \(\mathcal L=\ln N\) (N = 8 → 2,079; N = 1.024 → 6,931). van den Oord dkk. menurunkan bahwa \(I(x_{t+k};c_t) \ge \ln N - \mathcal{L}_N\), batas yang "becomes tighter as N becomes larger": batch lebih besar memberi batas mutual information lebih tinggi. Inilah alasan teknis batch besar disukai (aturan praktis; `CachedMultipleNegativesRankingLoss` ada di sentence-transformers untuk batch besar dengan memori kecil).

**Hard negative.** Negatif acak dalam batch biasanya terlalu mudah. Diukur pada aset: 16 pasangan (asli, parafrasa), τ = 0,05 → loss 0,519; menambahkan 16 kalimat negasi sebagai kolom negatif tambahan → loss 1,472 (τ = 0,1: 1,377 → 2,101). Model yang tidak membedakan negasi dihukum keras hanya bila negasi muncul sebagai negatif. Resep yang dikenal: DPR (Karpukhin dkk. 2020) memakai negatif dalam batch + negatif dari BM25 dan mengalahkan "a strong Lucene-BM25 system largely by 9%–19% absolute in terms of top-20 passage retrieval accuracy"; SimCSE terawasi memakai pasangan NLI "entailment" sebagai positif dan "contradiction" sebagai hard negative (rata-rata Spearman STS 81,6% dengan BERT-base; versi tanpa pengawasan 76,3%, positifnya kalimat yang sama dengan dropout berbeda). sentence-transformers 6.3.0 menyediakan `mine_hard_negatives` di level atas.

**Miskonsepsi.** "Negatif lebih banyak selalu lebih baik." Negatif yang sebenarnya relevan (false negative, misalnya duplikat di batch) ikut didorong dan merusak ruang. Itu sebabnya penambangan hard negative biasanya membuang kandidat yang terlalu mirip dengan positif (aturan praktis).

### 2.3 Model embedding 24 Desember 2026 (`s-model-embedding`)

Tiga keluarga (rincian dan URL per baris di sidecar `model_embedding_2026`):
1. **Encoder kecil** (BERT/ModernBERT, 20–600 juta parameter): murah di CPU, sering paling banyak diunduh. `all-MiniLM-L6-v2` (22,7 juta parameter, Apache-2.0, hanya Inggris) tercatat 137.589.996 unduhan 30 hari di API HF pada 24 Des 2026. Keluarga 2026 yang relevan untuk Indonesia: granite-embedding R2 (97M/311M, Apache-2.0), dengan klaim README 59,6 dan 65,2 pada "Multilingual MTEB Retrieval (18 tasks)" (klaim sendiri).
2. **Embedder berbasis LLM decoder** (0,6–27 miliar parameter, last-token pooling, query diberi instruksi): Qwen3-Embedding 0.6B/4B/8B (Apache-2.0, Juni 2025, arXiv 2506.05176), harrier-oss-v1 270m/0.6b/27b (MIT, Maret 2026; README 270m: 640-d, MTEB v2 66,5), llama-embed-nemotron-8b (lisensi khusus NVIDIA), KaLM-Embedding-Gemma3-12B (lisensi komunitas Tencent). Papan atas diisi keluarga ini.
3. **API tertutup** (dinyatakan resmi di dokumentasi vendor, 24 Des 2026): OpenAI `text-embedding-3-small` (1.536-d) dan `text-embedding-3-large` (3.072-d), parameter `dimensions` didukung, belum ada model embedding OpenAI yang lebih baru di halaman panduan; Google `gemini-embedding-2` (stabil, teks/gambar/video/audio/PDF, default 3.072 dimensi dengan MRL, disarankan 768/1.536/3.072, pembaruan April 2026; batas 8.192 token dan minimum 128 dimensi belum terverifikasi ulang, lihat §15); Voyage `voyage-4-large`, `voyage-4`, `voyage-4-lite`, `voyage-code-4` (32.000 token, 1.024-d default, ruang embedding bersama satu seri) dan `voyage-4-nano` berbobot terbuka (`MongoDB/voyage-4-nano`, Apache-2.0); Cohere `embed-v5.0-pro` dan `embed-v5.0-fast` (konteks 128k, 2.048-d default) serta `embed-v4.0`. Arsitektur dan data model tertutup **tidak dipublikasikan**; klaim "MoE" untuk voyage-4-large berasal dari halaman mitra, bukan dari dokumentasi Voyage yang dibuka (spekulasi/klaim pihak ketiga sampai dicek).

**Instruksi pada query.** Embedder berbasis LLM melatih query dengan awalan tugas. harrier menyimpan prompt seperti `"Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery: "` di `config_sentence_transformers.json`; e5 memakai "query: " dan "passage: ". Granite memakai prompt kosong. Lupa prompt adalah penyebab umum mutu anjlok tanpa pesan error. `encode_query`/`encode_document` di sentence-transformers otomatis memakai prompt bernama `query`/`document` bila model mendefinisikannya.

**Bahasa Indonesia.** Metadata kartu model yang mencantumkan `id`: granite R2 (enhanced support), harrier (94 bahasa), multilingual-e5 (94), nomic-embed-text-v2-moe (101), potion-multilingual-128M (102). Qwen3-Embedding dan EmbeddingGemma-300m tidak mencantumkan daftar bahasa di metadata (bukan berarti tidak bisa).

**Lisensi.** Permisif: Apache-2.0 (granite, Qwen3-Embedding, embeddinggemma-2, voyage-4-nano, nomic), MIT (harrier, e5, bge-m3). Tidak permisif atau bersyarat: `jina-embeddings-v5-text-nano` dan `jina-colbert-v2` (CC-BY-NC-4.0), `google/embeddinggemma-300m` (Gemma Terms, gated), nemotron dan KaLM (lisensi khusus). Model tanpa field lisensi tidak dipakai untuk aset.

**Miskonsepsi "model terbesar selalu pilihan tepat".** Paper MMTEB (ICLR 2025) menemukan "the best-performing publicly available model is multilingual-e5-large-instruct with only 560 million parameters" walaupun LLM miliaran parameter unggul di sebagian bahasa dan kategori. Biaya juga naik linear dengan dimensi: 768-d float32 = 3,072 GB per sejuta vektor; 4.096-d = 16,384 GB. Pada korpus mini, granite-311m mengungguli granite-97m (MRR@10 0,839 vs 0,742), tetapi RRF dengan 97m (0,852) sudah melampaui dense 311m sendirian: arsitektur pencarian bisa lebih penting daripada ukuran model.

### 2.4 Matryoshka (`s-matryoshka`)

**Intuisi.** Boneka Matryoshka: boneka kecil di dalam boneka besar. Embedding Matryoshka dilatih supaya **awalan** vektor (d pertama dimensi) sudah merupakan embedding yang baik.

**Definisi.** Kusupati dkk. (NeurIPS 2022, arXiv 2205.13147) menjumlahkan loss pada himpunan awalan bersarang \(\mathcal{M}=\{m_1<\dots<m_k=d\}\):
$$ \mathcal{L}_{\text{MRL}} = \sum_{m\in\mathcal{M}} c_m\, \mathcal{L}\big(e_{1:m}\big). $$
Di sentence-transformers: `MatryoshkaLoss(model, loss, matryoshka_dims, matryoshka_weights=None, n_dims_per_step=-1)`, membungkus loss lain seperti MNRL. Abstrak paper: "up to 14x smaller embedding size for ImageNet-1K classification at the same level of accuracy" dan "up to 14x real-world speed-ups for large-scale retrieval", tanpa biaya inferensi tambahan. OpenAI menyatakan model `text-embedding-3` dilatih dengan teknik yang memungkinkan pemendekan (parameter `dimensions`); Gemini Embedding 2, Voyage 4, dan Cohere v5 menawarkan beberapa ukuran.

**Pengukuran pada aset (sidecar `uji_matryoshka`).** "Potong" = ambil d dimensi pertama lalu normalisasi ulang; "PCA" = proyeksi ke d sumbu utama yang dipasang pada himpunan yang sama.

| d | 311m (MRL) potong: nDCG@10 | 311m PCA | 97m (bukan MRL) potong | 97m PCA |
|---|---|---|---|---|
| 32 | 0,721 | 0,819 | 0,577 | 0,726 |
| 64 | 0,833 | 0,864 | 0,669 | 0,788 |
| 128 | 0,852 | 0,877 | 0,738 | 0,789 |
| 256 | 0,862 | 0,867 | 0,779 | 0,784 |
| penuh | 0,867 (768) | 0,867 | 0,784 (384) | 0,784 |

Overlap 10 tetangga terdekat dengan hasil dimensi penuh (400 kalimat): 311m potong 128 → 0,816; 97m potong 128 → 0,690. Pesan: pemotongan aman bila model dilatih MRL; tanpa MRL, putar dulu (PCA) atau jangan potong. PCA "menang" sebagian karena ia melihat data uji; di produksi PCA dipasang pada sampel korpus.

### 2.5 Bi-encoder, cross-encoder, late interaction (`s-late-interaction`)

- **Bi-encoder**: query dan dokumen di-encode terpisah menjadi satu vektor masing-masing; skor = cosine. Dokumen di-encode sekali saat indeks dibangun; query butuh satu forward. Biaya pencarian N dokumen = N dot product (atau ANN). Lemah pada detail (negasi, angka).
- **Cross-encoder (reranker)**: pasangan [query; dokumen] masuk bersama ke satu Transformer yang mengeluarkan satu skor; setiap token query bisa memperhatikan setiap token dokumen. Paling akurat, tetapi butuh N forward per query dan tidak bisa diprakomputasi. Contoh: `cross-encoder/ms-marco-MiniLM-L6-v2` (22,7 juta parameter, 46.734.926 unduhan 30 hari), `BAAI/bge-reranker-v2-m3`, `Qwen/Qwen3-Reranker-0.6B`. API: `CrossEncoder.rank(query, documents, top_k=None, return_documents=False, …)`.
- **Late interaction (ColBERT)**: setiap token punya vektor sendiri (diprakomputasi untuk dokumen); skor = jumlah, atas token query, dari kemiripan maksimum ke token dokumen:
$$ s(q,d) = \sum_{i \in q} \max_{j \in d}\; E_{q_i}\cdot E_{d_j} \quad(\text{MaxSim}). $$
Khattab & Zaharia (SIGIR 2020): encoder independen + interaksi murah sehingga representasi dokumen bisa dihitung offline. Biayanya ruang: ColBERTv2 (NAACL 2022) menyebut late interaction "inflates the space footprint … by an order of magnitude" dan kompresi residualnya mengurangi ruang 6–10×. sentence-transformers 6.3.0 kini punya kelas `MultiVectorEncoder` dan fungsi kemiripan `maxsim`; PyLate 1.6.0 adalah library ColBERT yang aktif.

**Contoh hitung biaya (aturan praktis, untuk G3).** Korpus 1 juta paragraf × 64 token, d = 768: bi-encoder 1 vektor per paragraf = 3,07 GB float32; late interaction 64 vektor 128-d per paragraf (ukuran khas ColBERT) = 1e6 × 64 × 128 × 2 byte (fp16) = 16,4 GB sebelum kompresi; cross-encoder tanpa indeks, tetapi menilai ulang 100 kandidat = 100 forward per query.

**Pipeline dua tahap.** Ambil top-100 dengan bi-encoder/BM25/hybrid (murah, recall tinggi) → urutkan ulang top-100 dengan cross-encoder (mahal, presisi tinggi) → ambil top-5 untuk LLM (M29). NevIR menempatkan cross-encoder sebagai yang paling peka negasi, jadi reranker juga obat parsial untuk temuan §2.1.

### 2.6 Pencarian tetangga terdekat: eksak, IVF, HNSW (`s-ann`)

**Eksak.** Untuk N vektor berdimensi d: N·d perkalian-tambah per query. N = 10 juta, d = 768 → 7,68·10⁹ perkalian-tambah ≈ 15,4 GFLOP per query; dengan ±50 GFLOP/s efektif di CPU (aturan praktis) itu ±0,3 detik per query, ditambah membaca 30,7 GB float32 dari memori. Untuk ribuan sampai ratusan ribu dokumen, eksak cukup: faiss `IndexFlatIP` pada 100.000 × 384 terukur 0,37 ms per query (batch 1.000 query, 4 thread).

**IVF (inverted file).** Latih k-means dengan nlist centroid; setiap vektor masuk daftar milik centroid terdekat. Saat query, periksa hanya `nprobe` daftar terdekat. Biaya ≈ nlist + nprobe·N/nlist perbandingan. Ide daftar terbalik berasal dari mesin pencari teks; untuk vektor kuantisasi, Jégou, Douze & Schmid (TPAMI 2011) memperkenalkan IVFADC (IVF + PQ residual).

**HNSW.** Malkov & Yashunin (arXiv 1603.09320, 2016; TPAMI 2018): graf "navigable small world" berlapis. Setiap elemen mendapat lapis maksimum acak dengan distribusi meluruh eksponensial:
$$ \ell = \lfloor -\ln(u)\cdot m_L \rfloor,\quad u\sim U(0,1),\quad m_L = 1/\ln M \;\Rightarrow\; P(\ell \ge k) = M^{-k}. $$
Pencarian mulai dari entry point di lapis teratas, berjalan rakus (ef = 1) ke tetangga yang lebih dekat sampai tidak ada perbaikan, turun satu lapis, mengulang, lalu di lapis 0 menjalankan pencarian beam berukuran ef. Abstrak paper: pemisahan skala "allows a logarithmic complexity scaling", dan heuristik pemilihan tetangga "significantly increases performance at high recall and in case of highly clustered data".

**Kompleksitas secara kualitatif (wajib).** Banyak lapis ≈ \(\log_M N\); di setiap lapis atas hanya beberapa langkah; di lapis 0 kerja ≈ ef × derajat. Jadi biaya query tumbuh kira-kira logaritmik dalam N, bukan linear. Terukur pada implementasi kursus (M = 8, efC = 32, ef = 16, k = 10, data 3D berkelompok): N = 300 → 58,5 simpul dikunjungi (19,5%); 1.000 → 72,2 (7,2%); 3.000 → 81,3 (2,7%); recall@10 1,0 semuanya.

**Peran parameter.**
- **M**: tetangga per simpul di lapis ≥ 1; lapis 0 memakai 2M (anjuran paper; faiss juga). M besar = graf lebih rapat, recall naik, memori naik (d·4 + 2M·4 byte per vektor di faiss), pembangunan lebih lambat. Wiki faiss: 4 ≤ M ≤ 64.
- **efConstruction**: lebar beam saat menyisipkan; lebih besar = graf lebih baik, pembangunan lebih lama (faiss default 40).
- **efSearch / ef**: lebar beam saat mencari; tombol utama recall vs kecepatan (faiss default 16). Efektif ef ≥ k.
- **Seleksi tetangga**: "sederhana" (M terdekat) vs "heuristik" (terima kandidat hanya bila ia lebih dekat ke simpul baru daripada ke tetangga yang sudah dipilih). Terukur: M = 4 heuristik recall@5 1,0; sederhana 0,56–0,72 pada data berkelompok yang sama.

### 2.7 Kuantisasi vektor dan memori (`s-kuantisasi-vektor`)

**Hitungan memori sejuta vektor (wajib; 1 GB = 10⁹ byte).** Byte per vektor × 10⁶:

| d | float32 | float16 | int8 | biner (1 bit) | PQ m = d/8, 8 bit |
|---|---|---|---|---|---|
| 384 | 1,536 GB | 0,768 GB | 0,384 GB | 0,048 GB | 0,048 GB (48 B) |
| 768 | 3,072 GB | 1,536 GB | 0,768 GB | 0,096 GB | 0,096 GB (96 B) |
| 1.024 | 4,096 GB | 2,048 GB | 1,024 GB | 0,128 GB | 0,128 GB (128 B) |
| 4.096 | 16,384 GB | 8,192 GB | 4,096 GB | 0,512 GB | 0,512 GB (512 B) |

Contoh langkah: 1.024 × 4 byte = 4.096 byte per vektor; × 10⁶ = 4,096·10⁹ byte = 4,096 GB (= 3,81 GiB). Biner: 1.024 bit = 128 byte. PQ dengan m subruang 8-bit: m byte per vektor (m = 64 → 64 MB per sejuta), ditambah codebook m × 256 × (d/m) × 4 byte = 256·d·4 = 1,05 MB untuk d = 1.024, ditambah ID 8 byte per vektor di daftar IVF faiss. HNSW di atas float32 menambah 2M·4 byte per vektor (M = 32: +256 byte; 1.024-d → 4,352 GB).

**int8 (skalar).** Petakan rentang tiap dimensi ke 256 level. Blog Hugging Face "Embedding Quantization" [dicek]: rentang dihitung dari "a large calibration dataset of embeddings"; int8 4× lebih kecil. Format aset kursus memakai varian sederhana per vektor: \(q = \mathrm{round}(127\,x/s)\), \(s=\max_i|x_i|\); selisih cosine maksimum terhadap float32 pada aset 0,0037.

**Biner.** Simpan tanda setiap dimensi (1 bit), bandingkan dengan jarak Hamming. Blog yang sama: 32× lebih kecil; dengan langkah rescoring (ambil 4× kandidat dengan biner, nilai ulang dengan query float32) "preserve up to ~96% of the total retrieval performance", tanpa rescoring "~92.5%" (mxbai-embed-large-v1, 15 tugas retrieval MTEB, k = 100). Di sentence-transformers: `encode(..., precision="ubinary")` → 96 byte untuk 768-d (terverifikasi).

**Product quantization (PQ).** Jégou, Douze & Schmid (IEEE TPAMI 33(1), 2011): pecah vektor d-dimensi menjadi m subvektor berdimensi d/m; latih k-means K = 2^b centroid per subruang; simpan indeks centroid (b bit) per subruang. Jarak asimetris (ADC): query tetap float; untuk setiap subruang hitung tabel jarak query ke K centroid sekali (m × K angka), lalu jarak ke vektor terkode = jumlah m entri tabel. Dengan m = 8, K = 256 setiap vektor = 64 bit, dan ruang reproduksi efektif punya 256⁸ ≈ 1,8·10¹⁹ titik.
$$ \hat x = [c^{(1)}_{i_1}, \dots, c^{(m)}_{i_m}],\qquad \langle q,\hat x\rangle = \sum_{j=1}^{m} \langle q^{(j)}, c^{(j)}_{i_j}\rangle. $$
Pengukuran pada aset ada di §7 (`lab-pq`).

### 2.8 Vector database (`s-vector-db`)

**Library indeks** (faiss, hnswlib, usearch): struktur data di memori satu proses; Anda yang mengurus penyimpanan, ID, pembaruan, dan filter. **Vector database** (Qdrant, Milvus, Weaviate, pgvector di Postgres, LanceDB, Chroma, layanan terkelola seperti Pinecone dan turbopuffer, serta Elasticsearch/OpenSearch): menambah penyimpanan persisten, CRUD, filter metadata ("hanya dokumen kategori=kesehatan setelah 2025"), replikasi, kontrol akses, dan sering BM25 + fusi bawaan. Versi per 24 Des 2026 di sidecar `vector_store_2026` (mis. Qdrant 1.21.0, Milvus 3.0.8, pgvector 1.0.0, faiss-cpu 1.16.1, Chroma 1.5.9 tanpa rilis sejak Mei 2026).

**Filter metadata dan ANN** saling mengganggu: filter ketat sesudah pencarian HNSW bisa menyisakan terlalu sedikit hasil; vector DB menyelesaikannya dengan filter saat menelusuri graf atau indeks payload (konsep; detail per produk tidak diverifikasi di riset ini).

**Miskonsepsi "vector database selalu diperlukan".** Untuk ribuan dokumen, matriks numpy + `argsort` cukup; untuk ratusan ribu, faiss Flat masih sub-milidetik per query dalam batch (terukur). Vector DB dibutuhkan saat ada pembaruan terus-menerus, filter, banyak pengguna, atau data melebihi RAM satu mesin.

### 2.9 BM25, hybrid, RRF (`s-hybrid`)

**BM25 (Robertson & Zaragoza 2009, "The Probabilistic Relevance Framework: BM25 and Beyond").** Skor dokumen D untuk query Q, varian Lucene persis seperti bm25s 0.3.17 (`method='lucene'`):
$$ \text{BM25}(D,Q)=\sum_{t\in Q} \mathrm{idf}(t)\cdot\frac{f(t,D)}{f(t,D)+k_1\left(1-b+b\,\frac{|D|}{\text{avgdl}}\right)},\qquad \mathrm{idf}(t)=\ln\!\left(1+\frac{N-n_t+0{,}5}{n_t+0{,}5}\right) $$
dengan k1 = 1,5 dan b = 0,75 (default bm25s). Rumus Robertson klasik mengalikan pecahan tf dengan (k1 + 1); Lucene membuangnya karena tidak mengubah peringkat. Kamphuis dkk. (ECIR 2020) membandingkan varian-varian ini.

**Contoh tiga dokumen (wajib; bm25s dan kode dari nol memberi angka identik).** Token = huruf kecil, regex `(?u)\b\w\w+\b`.
- D1 "Kucing hitam tidur di atas kasur." (6 token)
- D2 "Anjing dan kucing bermain di taman kota." (7 token)
- D3 "Harga kasur baru di toko itu sangat mahal." (8 token)
- Query "kucing kasur". avgdl = 7.

idf(kucing) = idf(kasur) = ln(1 + (3 − 2 + 0,5)/(2 + 0,5)) = ln 1,6 = 0,4700.
D1: penyebut tf = 1 + 1,5·(0,25 + 0,75·6/7) = 2,3393 → 1/2,3393 = 0,4275; dua term → 2 × 0,4700 × 0,4275 = **0,4018**.
D2: hanya "kucing", |D| = avgdl → penyebut 1 + 1,5 = 2,5 → 0,4700 × 0,4 = **0,1880**.
D3: hanya "kasur", penyebut 1 + 1,5·(0,25 + 0,75·8/7) = 2,6607 → 0,4700 × 0,3758 = **0,1766**.
Peringkat D1 > D2 > D3: D2 dan D3 sama-sama satu kata cocok, tetapi D3 lebih panjang sehingga dihukum oleh b.

**RRF (Cormack, Clarke & Büttcher, SIGIR 2009).** \( \text{RRF}(d)=\sum_{r\in R}\frac{1}{k+r(d)} \), "where k = 60 was fixed during a pilot investigation", dan k = 60 "was near-optimal, but … the choice was not critical". RRF hanya memakai peringkat, sehingga skor BM25 (tak berbatas) dan cosine (−1..1) tidak perlu dinormalisasi.

**Contoh dua daftar (wajib).** A = [d3, d1, d2], B = [d1, d4, d3].
d1 = 1/62 + 1/61 = 0,016129 + 0,016393 = **0,032522**; d3 = 1/61 + 1/63 = **0,032266**; d4 = 1/62 = 0,016129; d2 = 1/63 = 0,015873. Urutan gabungan: d1, d3, d4, d2. d1 menang karena konsisten tinggi di dua daftar, walaupun d3 juara di A.

**Mengapa hybrid.** BM25 menang pada kode, nama diri, angka, dan istilah langka yang tidak dikenal model ("Perda Nomor 5 Tahun 2023": BM25 peringkat 1, dense 24). Dense menang pada parafrasa dan sinonim ("retak dan tidak terbaca" vs "rusak atau patah": dense 1, BM25 12). Miskonsepsi "pencarian semantik selalu mengalahkan kata kunci" dibantah angka per jenis di §0 butir 6.

### 2.10 Evaluasi retrieval (`s-evaluasi-retrieval`)

Untuk satu query dengan himpunan dokumen relevan R dan daftar hasil terurut:
- **Recall@k** = |R ∩ top-k| / |R|. (Varian "hit@k" = 1 bila minimal satu relevan masuk top-k.) Untuk ANN dipakai arti lain: irisan top-k ANN dengan top-k eksak dibagi k.
- **MRR@k** = rata-rata 1/peringkat relevan pertama (0 bila tidak ada di top-k).
- **nDCG@k** = DCG/IDCG dengan DCG = Σᵢ relᵢ / log₂(i + 1).

Contoh hitung: R = {d7, d9}; hasil [d2, d7, d5, d9, d1]. Recall@5 = 2/2 = 1; MRR = 1/2; DCG = 1/log₂3 + 1/log₂5 = 0,6309 + 0,4307 = 1,0616; IDCG = 1 + 0,6309 = 1,6309; nDCG@5 = 0,651.

**Papan peringkat.** MTEB (Muennighoff, Tazi, Magne, Reimers; EACL 2023, arXiv 2210.07316): 8 jenis tugas, 58 dataset, 112 bahasa, temuan "no particular text embedding method dominates across all tasks". MMTEB (ICLR 2025, arXiv 2502.13595): >500 tugas, 250+ bahasa, dengan subset terkurasi. Papan resmi (`huggingface.co/spaces/mteb/leaderboard`) adalah aplikasi dinamis yang tidak terbaca oleh alat riset ini; angka di halaman memakai klaim kartu model berlabel. Cara membaca: (1) periksa versi benchmark (MTEB v1 Inggris, MTEB Multilingual v2, retrieval saja?); (2) lihat kolom tugas yang sesuai kebutuhan (retrieval, bukan rata-rata semua tugas); (3) periksa ukuran, dimensi, lisensi, dan apakah model melatih data dekat dengan benchmark (kontaminasi, M40); (4) ukur sendiri pada 50–100 query dari domain Anda, seperti korpus mini ini.

## 3. Detail arsitektur & layer

### 3.1 Model aset: granite-embedding-311m-multilingual-r2 (dari `config.json` dan state dict, [dijalankan])

Konfigurasi: `ModernBertModel`, hidden 768, intermediate 1.152 (lapisan Wi menghasilkan 2 × 1.152 untuk gerbang GLU), 22 lapis, 12 head (64 dimensi per head), vocab 262.152, `max_position_embeddings` 32.768, attention lokal jendela 128 dengan attention global setiap 3 lapis (`global_attn_every_n_layers: 3`), RoPE global θ 150.000 dan lokal θ 160.000, tanpa bias, norm tanpa bias, bobot disimpan bf16.

| # | Nama | Operasi | Hyperparameter | Shape keluaran (B kalimat, T token) | Parameter |
|---|---|---|---|---|---|
| 1 | `embeddings.tok_embeddings` | lookup token | 262.152 × 768 | (B, T, 768) | 201.332.736 |
| 2 | `embeddings.norm` | LayerNorm tanpa bias | 768 | (B, T, 768) | 768 |
| 3 | `layers.0` | attention (Wqkv 768→2.304, Wo 768→768) + MLP GLU (Wi 768→2.304, Wo 1.152→768) + `mlp_norm`; `attn_norm` lapis 0 = identitas | RoPE, jendela lokal/global | (B, T, 768) | 5.014.272 |
| 4 | `layers.1` … `layers.21` | sama, plus `attn_norm` | idem | (B, T, 768) | 21 × 5.015.040 = 105.315.840 |
| 5 | `final_norm` | LayerNorm | 768 | (B, T, 768) | 768 |
| 6 | Pooling | ambil token pertama (CLS, `<bos>` di tokenizer ini) | `pooling_mode_cls_token: true` | (B, 768) | 0 |
| 7 | Normalize | L2 | — | (B, 768), norma 1 | 0 |
| 8 | (opsional) Matryoshka | potong awalan | 512/384/256/128 | (B, d′) | 0 |
| | **Total** | | | | **311.664.384** (64,60% di tabel embedding) |

Rincian satu lapis 1–21: Wqkv 768 × 2.304 = 1.769.472; Wo 589.824; Wi 768 × 2.304 = 1.769.472; Wo MLP 1.152 × 768 = 884.736; dua norm 1.536 → 5.015.040. Pembanding granite-97m: 12 lapis, d = 384, vocab 180.000, total 97.441.152 dengan 70,94% di embedding. Mirip mmBERT-small di R14 (70% embedding): **model embedding multibahasa kecil sebagian besar adalah tabel kata**, karena vocab besar untuk banyak bahasa.

Tokenisasi Indonesia (granite-311m): rata-rata 40,4 token per paragraf korpus mini (24,6 kata, jadi ±1,64 token per kata), 12,1 token per kalimat lab. Contoh: "Kartu identitas saya retak dan tidak terbaca." → `['<bos>', 'Kart', 'u', '▁ident', 'itas', '▁saya', '▁ret', 'ak', '▁dan', '▁tidak', '▁terb', 'aca', '.']`. Token pertama `<bos>` adalah posisi yang di-pool.

### 3.2 Struktur indeks (byte per vektor, d = 768, dihitung)

| Struktur | Isi per vektor | Byte per vektor | Sejuta vektor | Catatan |
|---|---|---|---|---|
| Matriks datar float32 (`IndexFlatIP`) | 768 float | 3.072 | 3,072 GB | eksak; 0 pelatihan |
| float16 / int8 / biner | 768 half / byte / bit | 1.536 / 768 / 96 | 1,536 / 0,768 / 0,096 GB | biner: Hamming + rescoring |
| HNSW float32 M = 32 (`IndexHNSWFlat`) | vektor + 2M tautan int32 di lapis 0 | 3.072 + 256 = 3.328 | 3,328 GB | + lapis atas (±1/M simpul) |
| IVF-PQ nlist 1.024, m = 96, 8 bit (`IndexIVFPQ`) | 96 kode byte + ID int64 | 104 | 0,104 GB + centroid 3,1 MB + codebook 0,79 MB | butuh `train`; recall dibatasi PQ |

Terukur pada 100.000 vektor 384-d (faiss 1.16.1, `serialize_index`): Flat 1.536,0 byte per vektor; HNSW M = 32 1.808,2 byte (rumus wiki 1.792 + lapis atas); IVF-PQ nlist 1.024, m = 48: 75,7 byte (48 kode + 8 ID + bagian centroid 15,7 + codebook ±3,9).

### 3.3 Graf HNSW sebagai struktur data (untuk G4 dan lab)

Per simpul i: `level[i]`, `nb[i][lc]` untuk lc = 0…level[i] (maks 2M di lapis 0, M di atas), satu `entry` global dan `L` = lapis tertinggi. Pada data lab (300 titik, M = 4, seed 7): histogram lapis {0: 217, 1: 59, 2: 18, 3: 6}, entry = titik 101 di lapis 3; harapan teoretis N·M^{−k} untuk "lapis ≥ k" = 75 / 18,8 / 4,7, terukur 83 / 24 / 6.

## 4. Kode terverifikasi & referensi fungsi

Versi terpasang (venv kursus, 24 Des 2026): sentence-transformers 6.3.0, transformers 5.27.1, torch 2.16.0+cpu, faiss-cpu 1.16.1, bm25s 0.3.17, numpy 2.5.5, umap-learn 0.6.1. Semua skrip riset ada di `.work/scratch/riset-M28/`.

### 4.1 Encode dan kemiripan [dijalankan]

```python
import torch
from sentence_transformers import SentenceTransformer
torch.set_num_threads(4)
m = SentenceTransformer("ibm-granite/granite-embedding-311m-multilingual-r2", device="cpu",
                        model_kwargs={"dtype": torch.float32})        # bobot bf16 -> hitung float32
docs = ["Nasi goreng ini terlalu pedas untuk anak-anak.",
        "Anak kecil akan kepedasan kalau makan nasi goreng ini.",
        "Nasi goreng ini tidak terlalu pedas untuk anak-anak."]
E = m.encode_document(docs, batch_size=32, normalize_embeddings=True)   # np.ndarray (3, 768) float32
print(m.similarity(E, E))          # torch.Tensor (3, 3), fungsi = m.similarity_fn_name ("cosine")
q = m.encode_query("makanan yang tidak cocok untuk anak kecil")        # (768,) untuk satu string
e128 = m.encode(docs[0], truncate_dim=128)                              # (128,), norma 0.534 (!)
```
Keluaran nyata: similarity `[[1.0, 0.9629, 0.9952], [0.9629, 1.0, 0.9646], [0.9952, 0.9646, 1.0]]` (negasi 0,9952 > parafrasa 0,9629). `encode_query`, `encode_document`, dan `encode` identik untuk granite (selisih 0,0) karena prompt-nya kosong. Batch 1 vs batch 32: selisih maks 1,8·10⁻⁷. `precision="int8"` → `(4, 768) int8` dengan peringatan "Computing int8 quantization buckets based on 4 embeddings"; `precision="ubinary"` → `(4, 96) uint8`.

### 4.2 Indeks faiss pada vektor nyata [dijalankan]

```python
import numpy as np, faiss
faiss.omp_set_num_threads(4)
xb = xb / np.linalg.norm(xb, axis=1, keepdims=True)          # cosine = inner product
flat = faiss.IndexFlatIP(d); flat.add(xb)
D, I = flat.search(xq, 10)                                     # D (nq,10) float32, I (nq,10) int64
hnsw = faiss.IndexHNSWFlat(d, 32, faiss.METRIC_INNER_PRODUCT)  # tanpa argumen metrik = L2!
hnsw.hnsw.efConstruction = 40; hnsw.add(xb); hnsw.hnsw.efSearch = 64
ivfpq = faiss.IndexIVFPQ(faiss.IndexFlatIP(d), d, 1024, 48, 8, faiss.METRIC_INNER_PRODUCT)
ivfpq.train(xb); ivfpq.add(xb); ivfpq.nprobe = 32              # default nprobe = 1
```
Keluaran nyata (100.000 baris tabel embedding token granite-97m, 384-d, 1.000 query, recall@10 terhadap Flat):

| Indeks | recall@10 | ms/query | Ukuran | Waktu bangun |
|---|---|---|---|---|
| IndexFlatIP | 1,000 | 0,369 | 153,6 MB | 0 |
| HNSW M = 32, efSearch 16 / 64 / 256 | 0,372 / 0,840 / 0,925 | 0,033 / 0,150 / 0,553 | 180,8 MB | 10,3 s |
| IVF-PQ nlist 1.024, m 48, nprobe 1 / 8 / 32 / 128 | 0,339 / 0,512 / 0,563 / 0,588 | 0,055 / 0,066 / 0,134 / 0,355 | 7,6 MB | 28,3 s |

Catatan jujur: baris tabel embedding token adalah data "sulit" bagi ANN (struktur kelompok lemah), sehingga recall HNSW di efSearch kecil rendah; pada embedding kalimat yang berkelompok biasanya lebih tinggi. IVF-PQ tanpa re-ranking mentok ±0,59 karena galat PQ, bukan karena nprobe.

### 4.3 BM25 dan RRF dari nol (inti `project/llm_mini/retrieval.py`) [dijalankan]

```python
import math, re
TOK = re.compile(r"(?u)\b\w\w+\b")                 # sama dengan default bm25s
def tok(s): return TOK.findall(s.lower())
class BM25:
    def __init__(self, docs, k1=1.5, b=0.75):
        self.k1, self.b, self.docs = k1, b, [tok(d) for d in docs]
        self.N = len(docs); self.avgdl = sum(map(len, self.docs)) / self.N; self.df = {}
        for d in self.docs:
            for w in set(d): self.df[w] = self.df.get(w, 0) + 1
    def idf(self, w):
        n = self.df.get(w, 0)
        return math.log(1 + (self.N - n + 0.5) / (n + 0.5)) if n else 0.0
    def scores(self, q):
        out = []
        for d in self.docs:
            L, s = len(d), 0.0
            for w in tok(q):                        # token query berulang dihitung berulang (seperti bm25s)
                tf = d.count(w)
                if tf: s += self.idf(w) * tf / (tf + self.k1 * (1 - self.b + self.b * L / self.avgdl))
            out.append(s)
        return out
def rrf(rank_lists, k=60):
    sc = {}
    for lst in rank_lists:
        for r, d in enumerate(lst): sc[d] = sc.get(d, 0.0) + 1.0 / (k + r + 1)
    return sorted(sc, key=lambda d: (-sc[d], d))
```
Keluaran contoh tiga dokumen: `[0.401835, 0.188001, 0.176646]`, identik dengan `bm25s.BM25().get_scores`; pada 300 paragraf × 60 query selisih maks 8,7·10⁻⁷. `rrf([["d3","d1","d2"], ["d1","d4","d3"]])` → `['d1', 'd3', 'd4', 'd2']`.

### 4.4 Training kontrastif dengan library [tidak dijalankan: melatih model sungguhan dilarang; signature loss diintrospeksi]

```python
from sentence_transformers import SentenceTransformer, SentenceTransformerTrainer
from sentence_transformers.sentence_transformer.losses import MultipleNegativesRankingLoss, MatryoshkaLoss
model = SentenceTransformer("ibm-granite/granite-embedding-97m-multilingual-r2")
inner = MultipleNegativesRankingLoss(model, scale=20.0)               # scale = 1/tau
loss = MatryoshkaLoss(model, inner, matryoshka_dims=[384, 256, 128, 64])
# dataset kolom (anchor, positive[, negative]); negative = hard negative opsional
trainer = SentenceTransformerTrainer(model=model, train_dataset=train_ds, loss=loss)
# trainer.train()   # TIDAK dijalankan di kursus
```
Introspeksi 6.3.0: `MultipleNegativesRankingLoss(model, scale=20.0, similarity_fct=cos_sim, gather_across_devices=False, directions=('query_to_doc',), partition_mode='joint', hardness_mode=None, hardness_strength=0.0)`; `MatryoshkaLoss(model, loss, matryoshka_dims, matryoshka_weights=None, n_dims_per_step=-1)`. Impor dari `sentence_transformers.losses` masih jalan tetapi memberi DeprecationWarning "use sentence_transformers.sentence_transformer.losses".

### 4.5 Kartu fungsi

**`sentence_transformers.SentenceTransformer`** (6.3.0; kelas asli `sentence_transformers.sentence_transformer.model.SentenceTransformer`)
`SentenceTransformer(model_name_or_path=None, *, modules=None, device=None, prompts=None, default_prompt_name=None, cache_folder=None, trust_remote_code=False, revision=None, local_files_only=False, token=None, use_auth_token=None, model_kwargs=None, processor_kwargs=None, config_kwargs=None, use_kernels=False, kernel_config=None, model_card_data=None, backend='torch', similarity_fn_name=None, truncate_dim=None)`

| Parameter | Tipe | Default | Arti |
|---|---|---|---|
| model_name_or_path | str/Path | None | repo HF atau folder lokal |
| device | str | None | "cpu", "cuda"; None = otomatis |
| prompts / default_prompt_name | dict / str | None | awalan bernama, mis. {"query": "query: "} |
| revision | str | None | kunci commit untuk reprodusibilitas |
| local_files_only | bool | False | jangan unduh |
| model_kwargs | dict | None | diteruskan ke transformers, mis. {"dtype": torch.float32} (`torch_dtype` sudah diganti `dtype` di transformers 5) |
| backend | 'torch'/'onnx'/'openvino' | 'torch' | runtime inferensi |
| similarity_fn_name | str | None | 'cosine', 'dot', 'euclidean', 'manhattan'; None = dari config model |
| truncate_dim | int | None | potong embedding (Matryoshka) untuk semua encode |
| trust_remote_code | bool | False | jangan diaktifkan untuk aset kursus |

Return: objek `nn.Sequential`-like (Transformer → Pooling → Normalize untuk granite). Jebakan: `get_sentence_embedding_dimension()` kini FutureWarning, pakai `get_embedding_dimension()`; `max_seq_length` granite 32.768 (hati-hati memori untuk dokumen panjang). Dokumentasi [dicek]: https://sbert.net/docs/package_reference/sentence_transformer/SentenceTransformer.html

**`sentence_transformers.SentenceTransformer.encode`**
`encode(inputs, prompt_name=None, prompt=None, batch_size=32, show_progress_bar=None, output_value='sentence_embedding', precision='float32', convert_to_numpy=True, convert_to_tensor=False, device=None, normalize_embeddings=False, truncate_dim=None, pool=None, chunk_size=None, **kwargs)`

| Parameter | Tipe | Default | Arti |
|---|---|---|---|
| inputs | str atau list | — | satu teks → (d,), daftar → (n, d) |
| prompt_name / prompt | str | None | pakai prompt bernama / teks awalan langsung |
| batch_size | int | 32 | ukuran batch (diurutkan menurut panjang di dalam) |
| output_value | str | 'sentence_embedding' | 'token_embeddings' untuk vektor per token |
| precision | 'float32','int8','uint8','binary','ubinary' | 'float32' | kuantisasi keluaran |
| convert_to_numpy / convert_to_tensor | bool | True / False | jenis keluaran |
| normalize_embeddings | bool | False | normalisasi L2 (granite sudah punya modul Normalize) |
| truncate_dim | int | None | potong d′ dimensi pertama; tanpa normalisasi ulang **kecuali** `normalize_embeddings=True` (di 6.3.0 normalisasi dijalankan sesudah pemotongan, `sentence_transformer/model.py` baris 981–1003) |
| pool | dict | None | multi-proses/multi-device (pengganti `encode_multi_process`) |

Return: `np.ndarray` float32 (n, d); int8/uint8 untuk precision terkuantisasi (biner: d/8 byte). Jebakan: (1) default tidak menormalisasi untuk model tanpa modul Normalize; (2) `truncate_dim` dengan `normalize_embeddings=False` (default) merusak norma; tambahkan `normalize_embeddings=True` bila butuh vektor bernorma 1; (3) lupa prompt query pada model yang membutuhkannya (e5, harrier, Qwen3-Embedding); (4) `precision="int8"` menghitung rentang dari batch itu sendiri bila tidak diberi `ranges`/`calibration_embeddings`. Saudara: `encode_query`, `encode_document` (signature sama). Dokumentasi [dicek]: URL di atas.

**`sentence_transformers.SentenceTransformer.similarity`**
`similarity(embeddings1, embeddings2) -> Tensor`

| Parameter | Tipe | Default | Arti |
|---|---|---|---|
| embeddings1 | Tensor/ndarray/list | — | (n1, d) |
| embeddings2 | Tensor/ndarray/list | — | (n2, d) |

Return: `torch.Tensor` (n1, n2) memakai `similarity_fn_name` model (granite: "cosine"). Pasangan per baris: `similarity_pairwise` → (n,). `SimilarityFunction` 6.3.0 juga punya `maxsim` dan `meanmaxsim` untuk multi-vektor. Jebakan: hasil selalu Tensor walau masukan numpy; dengan 'dot', vektor hasil `truncate_dim` memberi skor yang tidak setara cosine.

**`faiss.IndexFlatIP`** (faiss-cpu 1.16.1, SWIG, signature dicek dengan konstruksi)
`faiss.IndexFlatIP(d)` → `add(x)`, `search(x, k, *, params=None, D=None, I=None)`.

| Parameter | Tipe | Default | Arti |
|---|---|---|---|
| d | int | — | dimensi |
| x (add/search) | ndarray (n, d) | — | float32; float64 ternyata dikonversi otomatis di 1.16.1 |
| k | int | — | jumlah tetangga |

Return `search`: `D` (n, k) float32 skor inner product (besar = mirip), `I` (n, k) int64 (−1 bila kurang dari k). Jebakan: cosine hanya bila vektor dinormalisasi (`faiss.normalize_L2(x)` bekerja in-place); memori n·d·4 byte. Dokumentasi [dicek]: https://github.com/facebookresearch/faiss/wiki/Guidelines-to-choose-an-index

**`faiss.IndexHNSWFlat`**
`faiss.IndexHNSWFlat(d, M, metric=faiss.METRIC_L2)`; atribut `index.hnsw.efConstruction` (default 40), `index.hnsw.efSearch` (default 16), `index.hnsw.max_level`.

| Parameter | Tipe | Default | Arti |
|---|---|---|---|
| d | int | — | dimensi |
| M | int | — (32 lazim) | tautan per simpul (2M di lapis 0) |
| metric | int | METRIC_L2 (=1) | METRIC_INNER_PRODUCT (=0) untuk cosine ternormalisasi |

Return: indeks tanpa pelatihan. Jebakan: lupa metrik (hasil L2 pada vektor ternormalisasi peringkatnya sama dengan cosine, tetapi D berupa jarak kuadrat); `remove_ids` tidak didukung (RuntimeError, terverifikasi); hanya penambahan berurutan (bungkus `IndexIDMap` untuk ID sendiri); memori (d·4 + M·2·4) byte per vektor.

**`faiss.IndexIVFPQ`**
`faiss.IndexIVFPQ(quantizer, d, nlist, M, nbits, metric=faiss.METRIC_L2)`; atribut `nprobe` (default 1), `code_size` (= M·nbits/8), `by_residual` (default True).

| Parameter | Tipe | Default | Arti |
|---|---|---|---|
| quantizer | Index | — | kuantiser kasar, mis. `IndexFlatL2(d)`/`IndexFlatIP(d)` |
| d | int | — | dimensi, harus habis dibagi M |
| nlist | int | — | banyak klaster IVF |
| M | int | — | banyak subruang PQ |
| nbits | int | — | bit per subkode (8 → 256 centroid) |
| metric | int | METRIC_L2 | METRIC_INNER_PRODUCT untuk cosine |

Return: indeks yang wajib `train(x)` sebelum `add` (add sebelum train → RuntimeError, terverifikasi). Jebakan: nprobe 1 memberi recall rendah; d % M ≠ 0 → RuntimeError; faiss memperingatkan bila titik latih < 39 × banyak centroid ("please provide at least 9984 training points" untuk 256); recall dibatasi galat PQ, perbaiki dengan re-ranking (`IndexRefineFlat`) atau nbits/M lebih besar. Wrapper Python menyimpan referensi quantizer (`referenced_objects`), jadi quantizer tidak terhapus GC.

**`bm25s.BM25`** (0.3.17)
`bm25s.BM25(k1=1.5, b=0.75, delta=0.5, method='lucene', idf_method=None, dtype='float32', int_dtype='int32', corpus=None, backend='numpy', csc_backend='numpy', auto_compile=True)`; `index(corpus, create_empty_token=True, show_progress=True, leave_progress=False)`; `retrieve(query_tokens, corpus=None, k=10, sorted=True, return_as='tuple', show_progress=True, leave_progress=False, n_threads=0, chunksize=50, backend_selection='auto', weight_mask=None)`; `get_scores(query_tokens_single, weight_mask=None) -> np.ndarray`. Tokenizer: `bm25s.tokenize(texts, lower=True, token_pattern='(?u)\\b\\w\\w+\\b', stopwords='english', stemmer=None, return_ids=True, show_progress=True, leave=False, allow_empty=True)`.

| Parameter | Tipe | Default | Arti |
|---|---|---|---|
| k1 | float | 1.5 | saturasi frekuensi term |
| b | float | 0.75 | normalisasi panjang dokumen |
| delta | float | 0.5 | hanya untuk BM25L/BM25+ |
| method | str | 'lucene' | 'robertson', 'lucene', 'atire', 'bm25l', 'bm25+' |
| idf_method | str | None | None = sama dengan method |
| corpus | list | None | teks asli untuk dikembalikan `retrieve` |

Return `retrieve`: tuple (dokumen atau indeks ndarray (n_q, k), skor (n_q, k)). Jebakan (terverifikasi): stopword default Inggris; token satu karakter dibuang; `k` lebih besar dari jumlah dokumen → ValueError; tidak ada stopword Indonesia bawaan. Dokumentasi [dicek]: https://github.com/xhluca/bm25s

## 5. Angka penting & praktik industri

| Angka | Nilai | Sumber dan kondisi |
|---|---|---|
| Dimensi model populer | 384 (MiniLM, e5-small, granite-97m), 640 (harrier-270m), 768 (granite-311m), 1.024 (voyage-4 default), 1.536 / 3.072 (OpenAI -3-small / -large), 2.048 (Cohere v5 default), 3.072 maks (gemini-embedding-2) | kartu model dan dokumentasi vendor, 24 Des 2026 |
| Konteks | 512 (e5 lama), 8.192 (OpenAI; gemini-embedding-2 belum terverifikasi ulang, lihat §15), 32.000 (Voyage 4), 32.768 (granite R2, harrier), 128k (Cohere v5) | idem |
| Harga OpenAI | $0,02 / $0,13 / $0,10 per 1 juta token (-3-small / -3-large / ada-002) | diturunkan dari "pages per dollar" 62.500 / 9.615 / 12.500 dan ±800 token per halaman di panduan embeddings OpenAI, 24 Des 2026; vendor lain tidak dicek harganya |
| Memori | 1 juta × 1.024-d float32 = 4,096 GB; int8 1,024 GB; biner 0,128 GB | hitungan §2.7 |
| HNSW | M 4–64; efConstruction default 40, efSearch 16 (faiss) | wiki faiss + introspeksi |
| RRF | k = 60 | Cormack dkk. 2009 |
| BM25 | k1 = 1,5, b = 0,75 (bm25s); Lucene/Elasticsearch umum memakai k1 = 1,2 (aturan praktis, belum dicek di dokumentasi Elastic hari ini) | introspeksi bm25s |
| InfoNCE | scale 20 (τ = 0,05) default MNRL; SimCSE memakai τ 0,05 (aturan praktis dari paper, angka tidak dibuka ulang) | introspeksi |
| Biner + rescoring | ±96% mutu retrieval, 32× lebih kecil; tanpa rescoring ±92,5% | blog HF Embedding Quantization |
| Unduhan 30 hari HF | all-MiniLM-L6-v2 137.589.996; ms-marco-MiniLM-L6-v2 (reranker) 46.734.926; bge-m3 28.619.734; multilingual-e5-small 10.330.204; Qwen3-Embedding-0.6B 4.546.922 | API HF, 24 Des 2026 (indikator kasar) |

**Praktik industri (aturan praktis, bukan hukum):** (1) mulai dengan BM25 + dense + RRF, lalu reranker untuk top-50/100; (2) ukur recall@k retrieval terpisah dari mutu jawaban LLM; (3) simpan float32 atau int8 di disk untuk rescoring, biner/PQ di RAM untuk pencarian kasar; (4) pilih model dengan lisensi jelas dan ukuran yang sanggup Anda layani, lalu uji di 50–100 query domain sendiri; (5) kunci `revision` model, karena embedding dari versi berbeda tidak kompatibel (Voyage menulis bahwa seri 3 dan 4 memakai ruang berbeda dan harus di-embed ulang; Voyage 4 dan Cohere v5 justru menjanjikan ruang bersama antar-varian dalam satu seri).

## 6. Perkembangan terbaru 2025–2026

| Tanggal | Peristiwa | Sumber primer | Mengapa penting |
|---|---|---|---|
| 2025-02-19 | MMTEB: >500 tugas, 250+ bahasa (ICLR 2025) | arXiv 2502.13595 [dicek] | papan multibahasa resmi; model 560M terbaik di antara model publik saat itu |
| 2025-03-10 | Gemini Embedding (paper) | arXiv 2503.07891 [dicek] | embedder dari LLM frontier |
| 2025-06-05 | Qwen3 Embedding dan Reranker (0.6B/4B/8B, Apache-2.0) | arXiv 2506.05176; HF 2025-06-03 [dicek] | embedder berbasis LLM terbuka yang mengisi papan atas |
| 2025-08-28 | Batas teoretis retrieval embedding, dataset LIMIT (ICLR 2026) | arXiv 2508.21038 [dicek] | satu vektor punya batas kombinatorik; argumen untuk multi-vektor/hybrid |
| 2025-09-24 | EmbeddingGemma-300m | arXiv 2509.20354 [dicek] | embedder kecil kuat, tetapi lisensi Gemma + gated |
| 2026-01-06/15 | Seri Voyage 4 (termasuk `voyage-4-nano` berbobot terbuka Apache-2.0) | dokumentasi Voyage, API HF [dicek]; tanggal peluncuran 15 Jan dari sumber sekunder | ruang embedding bersama antar-ukuran |
| 2026-01-22 | jina-embeddings-v5-text-nano (CC-BY-NC-4.0) | API HF [dicek] | contoh model bagus yang tidak boleh dipakai komersial |
| 2026-03-10 → April 2026 | Gemini Embedding 2: preview lalu stabil `gemini-embedding-2`, multimodal | halaman model Gemini API (pembaruan April 2026) [dicek]; tanggal preview dari sumber sekunder | satu ruang untuk teks, gambar, audio, video, PDF (tautan M34) |
| 2026-03-30 | harrier-oss-v1 (270m/0.6b/27b, MIT) | API HF + README [dicek] | embedder terbuka MIT di puncak MTEB v2 menurut kartu modelnya |
| 2026-04-29 | Granite Embedding Multilingual R2 (97M/311M, Apache-2.0, 32K, MRL di 311M) | README + arXiv 2605.13521 [dicek] | model aset kursus ini |
| 2026-08-18 | sentence-transformers 6.0.0 (kini 6.3.0, 2026-11-11): `MultiVectorEncoder`, `SparseEncoder`, `encode_query/document` | PyPI [dicek] + introspeksi | API berubah dari tutorial lama |
| 2026-09-14 | embeddinggemma-2 (744M, Apache-2.0, multimodal) | API HF; arXiv 2610.37364 [dicek] | lisensi Gemma berganti Apache untuk generasi ini |
| 2026-12 | Cohere `embed-v5.0-pro/fast` di dokumentasi (128k konteks) | dokumentasi Cohere [dicek]; tanggal rilis tidak tercantum | — |
| 2026-12-04 / 12-21 / 12-16 | faiss 1.16.1; Qdrant 1.21.0; Milvus 3.0.8; pgvector mencapai tag v1.0.0 | PyPI/GitHub [dicek] | versi untuk tabel vector store |

Yang belum ditemukan: model embedding baru dari OpenAI pada 2025–2026 (halaman panduan masih `text-embedding-3-*`).

## 7. Spesifikasi lab interaktif

**Format aset bersama.** Embedding disimpan int8 per vektor (`emb_int8_b64` + `emb_skala`, urutan = urutan daftar teks). Dekode di JS: `x[i] = q[i] * s / 127` dalam float64, lalu normalisasi L2. Semua vektor uji di bawah dihitung pada vektor hasil dekode yang sama (selisih cosine terhadap float32 ≤ 0,0037). Toleransi uji: cosine ±0,002, metrik agregat ±0,01 kecuali disebut lain.

### 7.1 `lab-ruang-kalimat-3d` Ruang Kalimat Bahasa Indonesia (3D, aset nyata)

- **Tujuan / yang harus disadari.** Kalimat bermakna sama berdekatan walau kata-katanya berbeda, termasuk terjemahan Inggris. Negasi dan perubahan satu detail (angka, hari, antonim) hampir selalu menjadi tetangga **terdekat**: itu batas embedding. Proyeksi 3D menipu; tetangga sungguhan dihitung di 768 dimensi.
- **Data.** Sidecar `kalimat_id_emb`: 400 kalimat (`id`, `kelompok`, `topik`, `varian` ∈ {asli, parafrasa, negasi, inggris, ganti, polisemi}, `bahasa`, `teks`, plus `jenis_ganti`, `kata`, `topik_dekat`), `koord_umap3`, `koord_pca3`, 10 `query_lab` beserta embedding. Topik: kuliner, cuaca, transportasi, kesehatan, teknologi, pendidikan, olahraga, ekonomi, polisemi.
- **Algoritma.**
  ```
  X = decode_normalize(emb)                         # 400 x 768
  pilih item a (kalimat ke-i atau query qv)
  s_j = dot(a, X[j]) untuk semua j; jika a kalimat: s_i = -inf
  tetangga = argsort turun (stabil, seri -> indeks kecil), ambil k
  tetangga3D = k terdekat menurut jarak Euclid di koordinat 3D aktif (tanpa diri sendiri)
  overlap = |tetangga ∩ tetangga3D| / k
  ```
- **Kontrol.** Dropdown kalimat (dikelompokkan per topik, ditandai varian); dropdown query lab; k (3–10, default 5); proyeksi (UMAP | PCA, default UMAP); warna (topik | varian); filter varian (kotak centang); tombol "pasangan": lompat ke parafrasa/negasi/terjemahan dari kelompok yang sama.
- **Visual.** Scatter 3D (`V3.points`), 400 titik; warna topik, bentuk/garis tepi per varian; garis dari titik terpilih ke k tetangga 768-d (tebal) dan k tetangga 3D (putus-putus). Panel kanan: daftar tetangga dengan cosine 4 desimal dan lencana varian. Readout: "overlap tetangga 3D vs 768-d: x/k" dan kotak fakta "PCA-3D menjelaskan 14,6% varians; rata-rata 37% dari 10 tetangga bertahan (UMAP 65%)".
- **Vektor uji** (granite-311m, dari `uji_ruang_kalimat`):
  1. `kuliner-00-asli` → negasi 0,9945; ganti 0,9902; parafrasa 0,9619; inggris 0,9429.
  2. `transportasi-00-asli` → ganti 0,9933; negasi 0,9903; parafrasa 0,9842; inggris 0,9714.
  3. `poli-bunga-b` ("Bunga deposito…") → `ekonomi-03-asli` 0,8889; `-negasi` 0,8789; `-inggris` 0,8692; `-parafrasa` 0,8686.
  4. Query "the weather tomorrow" → `cuaca-01-inggris` 0,9242; `cuaca-01-parafrasa` 0,8963; `cuaca-01-ganti` 0,8754.
  5. Query "makanan yang tidak cocok untuk anak kecil" → `kuliner-00-parafrasa` 0,9218; `kuliner-00-asli` 0,9196; `kuliner-00-ganti` 0,9189.
  6. Agregat 80 kalimat asli: tetangga-1 = negasi 60, ganti 18, parafrasa 1, inggris 1.
- **Kasus tepi.** Query bukan bagian dari 400 (tidak ada pengecualian diri); cosine sama persis (urut indeks); kalimat polisemi yang `topik_dekat` = "-" (tidak ada topik pasangan); filter yang menyembunyikan semua tetangga (tampilkan pesan, tetap hitung di 400 penuh).

### 7.2 `lab-kontrastif` Tarik Pasangan, Dorong yang Lain (2D, training live)

- **Tujuan / yang harus disadari.** Negatif dalam batch menyebar titik ke seluruh lingkaran (uniformity); temperature menentukan seberapa keras negatif terdekat didorong; loss awal ≈ ln N dan lantai loss naik saat N besar karena lingkaran "penuh".
- **Data.** Sintetis: N pasangan (anchor φᵢ, positif ψᵢ) sebagai sudut di lingkaran satuan. Inisialisasi: `r = Rng(seed)`; untuk i = 0…N−1: φᵢ = 2π·r.uniform(), lalu ψᵢ = 2π·r.uniform() (bergantian).
- **Algoritma** (persis seperti `hnsw_kontrastif.py`):
  ```
  s_ij = cos(φ_i − ψ_j);  P = softmax_baris(s/τ)
  L = −(1/N) Σ_i log P_ii
  G_ij = (P_ij − δ_ij)/(Nτ)
  g_φi = Σ_j G_ij · (−sin(φ_i − ψ_j));   g_ψj = Σ_i G_ij · sin(φ_i − ψ_j)
  opsi simetris: L = ½(L_baris + L_kolom), G = ½(G_baris + G_kolom) dengan softmax kolom
  φ ← φ − lr·g_φ;  ψ ← ψ − lr·g_ψ      (GD biasa, full batch)
  alignment = mean_i (1 − cos(φ_i − ψ_i));  uniformity = log mean_{a≠b} exp(−2‖z_a − z_b‖²) atas 2N titik
  ```
- **Kontrol.** N = ukuran batch (2–32, default 8); τ (0,05–2, skala log, default 0,5); lr (0,05–2, default 0,5); seed (default 1); simetris (default mati); Play/Pause/Langkah/Reset.
- **Visual.** Lingkaran satuan; anchor = titik penuh, positif = cincin, warna sama per pasangan, garis tipis menghubungkan pasangan; panah gradien kecil; grafik loss per langkah dengan garis acuan ln N; readout alignment, uniformity, loss.
- **Vektor uji** (`uji_kontrastif_2d`; loss pada langkah 0/1/10/50/100/200):
  1. N 8, τ 0,5, lr 0,5, seed 1: 2,959765 / 2,693399 / 1,278287 / 0,90887 / 0,903576 / 0,90346; ∂L/∂φ₀ awal = −0,195825 (analitik = beda hingga).
  2. N 8, τ 0,1: 10,342937 → 0,101653 (langkah 200).
  3. N 8, τ 1,0: 2,336172 → 1,315462.
  4. N 32, τ 0,5: 4,257736 → 2,292124; N 32, τ 0,1: 11,481698 → 1,409319.
  5. Simetris, N 8, τ 0,5: 2,95126 → 0,903564.
- **Kasus tepi.** N = 2 (loss turun cepat ke dekat 0 pada τ kecil); lr besar dengan τ 0,05 (gradien sampai 1/(Nτ) per pasangan, bisa berosilasi: tampilkan peringatan bila loss naik 3 langkah berturut-turut); bila `LM`/`NN` tidak dipakai, lab ini cukup JS murni (perhitungan di atas analitik, tidak butuh autograd).

### 7.3 `lab-hnsw-3d` Menelusuri Graf HNSW (3D)

- **Tujuan / yang harus disadari.** Lapis atas berisi sedikit simpul dengan lompatan jauh; lapis bawah rapat dan teliti. Pencarian mengunjungi sebagian kecil titik; ef menaikkan recall dengan biaya kunjungan; seleksi tetangga heuristik menyelamatkan data berkelompok.
- **Data.** Sintetis, urutan RNG dikunci: `r = Rng(2028)`; 6 pusat `c_k = (3·r.normal(), 3·r.normal(), 3·r.normal())`; titik ke-i = `c_{i mod 6} + 0,8·(r.normal(), r.normal(), r.normal())` untuk i = 0…N−1; lalu 20 query `c_{j mod 6} + 1,0·(normal ×3)`. Lapis titik: `RngLevel = Rng(7)`, `ℓ_i = floor(−ln(1 − u)·m_L)`, `m_L = 1/ln M`, satu `uniform()` per penyisipan.
- **Algoritma** (paper Alg. 1, 2, 4, 5; acuan Python di `hnsw_kontrastif.py`):
  ```
  jarak = Euclid kuadrat; heap berurut (jarak, id)
  SEARCH_LAYER(q, eps, ef, lc): visited = eps; C = min-heap(eps); W = max-heap(eps)
     loop: c = pop terdekat C; jika d(c) > d(terjauh W): berhenti
           untuk e di nb[c][lc] belum dikunjungi: tandai; jika |W| < ef atau d(e) < d(terjauh W): push C, W; jika |W| > ef: buang terjauh W
  SELECT(base, kandidat urut naik, m) [heuristik]: terima e bila untuk semua r terpilih: d(e, r) ≥ d(e, base); berhenti di m
  INSERT(x): ℓ acak; jika kosong: entry = x
     ep = entry; untuk lc = L..ℓ+1: ep = terdekat dari SEARCH_LAYER(x, [ep], 1, lc)
     untuk lc = min(L, ℓ)..0: W = SEARCH_LAYER(x, ep, efC, lc); nb[x][lc] = SELECT(x, W, M)
         untuk e di nb[x][lc]: tambah x ke nb[e][lc]; jika > Mmax (2M di lapis 0, M di atas): nb[e][lc] = SELECT(e, urut(nb[e][lc]), Mmax)
         ep = semua W
     jika ℓ > L: entry = x
  KNN(q, k, ef): turun rakus ef = 1 sampai lapis 1; lapis 0 dengan max(ef, k); kembalikan k terdekat dan jumlah titik yang dikunjungi
  ```
- **Kontrol.** N (100–1.000, default 300); M (2–16, default 4); efConstruction (8–64, default 32); ef (1–64, default 16); k (1–10, default 5); seleksi (heuristik | sederhana); pilih query (0–19); tombol "langkah" untuk menganimasikan jejak.
- **Visual.** Tumpukan lapis (lapis lc digeser ke atas sejauh konstan), titik hanya di lapis yang dimilikinya, garis vertikal tipis menghubungkan salinan simpul yang sama; tepi graf per lapis tipis; jejak pencarian per lapis tebal berwarna; titik query; readout "dikunjungi x dari N", recall@k terhadap brute force, histogram lapis.
- **Vektor uji** (`uji_hnsw`): titik 0 = (4,758367; −5,695624; −3,684625); query 0 = (4,334441; −6,180765; −0,367983).
  1. M 4, efC 32, heuristik: lapis 10 titik pertama [0, 0, 2, 0, 0, 0, 0, 0, 0, 0]; histogram {0: 217, 1: 59, 2: 18, 3: 6}; entry 101, L = 3; tetangga lapis 0 titik 0 = [150, 48, 90, 12, 156, 180, 252, 258].
  2. Query 0, ef 16, k 5: top-5 [24, 168, 54, 42, 132] (= brute force), dikunjungi 57; jejak lapis 3 [101, 109, 103], lapis 2 [109, 73, 19, 199], lapis 1 [19, 115, 36, 246, 228, 27].
  3. Rata-rata 20 query, k 5: heuristik M 4 ef 16 → recall 1,0, dikunjungi 55,8; sederhana M 4 ef 16 → recall 0,66, dikunjungi 54,4; heuristik M 2 ef 1 → 0,86.
  4. Skala (M 8, efC 32, ef 16, k 10, 50 query): N 300 → 58,5 dikunjungi; 1.000 → 72,2; 3.000 → 81,3; recall@10 1,0.
- **Kasus tepi.** ef < k (efektif k); M = 2 (lapis banyak, L = 7); N kecil sehingga satu lapis saja; seri jarak (sangat jarang pada data kontinu; urut id). Bila `VEC.hnsw` Fase 0B memakai heuristik lain, vektor uji hanya cocok bila algoritmanya diseragamkan dengan pseudo-code ini.

### 7.4 `lab-pq` Product Quantization (2D, aset nyata)

- **Tujuan / yang harus disadari.** PQ menukar memori dengan galat; lebih banyak subruang (m) atau lebih banyak centroid (K) menaikkan recall dan biaya; codebook butuh data latih jauh lebih banyak daripada K.
- **Data.** `korpus_mini_id`: 300 vektor paragraf (basis data) dan 60 vektor pertanyaan (query), 768-d.
- **Algoritma.**
  ```
  untuk tiap subruang j (dimensi j·d/m … (j+1)·d/m − 1):
     centroid awal = subvektor titik ke floor(i·N/K), i = 0..K−1
     25 iterasi Lloyd: tetapkan ke centroid terdekat (seri -> indeks kecil); centroid = rata-rata anggota; klaster kosong tetap
  kode = indeks centroid per subruang; x̂ = gabungan centroid
  galat = rata-rata ‖x − x̂‖²   (x bernorma 1, jadi juga galat relatif)
  ADC: tabel T[j][c] = q_j · centroid_j,c ; skor(q, x) = Σ_j T[j][kode_j]
  recall@10 = |top10_ADC ∩ top10_eksak| / 10, rata-rata atas 60 query
  byte per vektor = m·log2(K)/8 ; kompresi = 3072 / byte
  ```
- **Kontrol.** m ∈ {8, 16, 32, 48, 96} (default 16); K ∈ {4, 16, 64, 256} (default 16; 256 diberi peringatan "data latih terlalu sedikit"); tombol Latih; pilih paragraf (lihat kode dan galatnya); pilih query (top-10 eksak vs PQ berdampingan).
- **Visual.** Diagram pecah–kuantisasi–gabung untuk paragraf terpilih (pita 768 sel dibagi m warna); heatmap kecil codebook subruang 1; scatter "byte per vektor vs recall@10" yang terisi setiap kali pengaturan dilatih; bar memori untuk sejuta vektor.
- **Vektor uji** (`uji_pq`, galat / recall@10): m 8, K 16: 0,1404 / 0,472; m 8, K 64: 0,0973 / 0,625; m 16, K 16: 0,1354 / 0,538; m 32, K 64: 0,0823 / 0,722; m 96, K 16: 0,0889 / 0,712; kode m 8, K 16 untuk paragraf 0 = [0,0,0,0,0,0,0,0] dan paragraf 1 = [0,0,0,0,14,0,0,0]. Angka acuan dihitung float64 dari vektor dekode float32; dekode float64 di JS dapat menggeser beberapa penugasan k-means, jadi toleransi recall ±0,02 dan galat ±0,003.
- **Kasus tepi.** K ≥ N/2 (codebook menghafal; tampilkan peringatan dan angka K 256 dari sidecar: recall 0,885–0,923 yang menyesatkan); m tidak membagi 768 (dikunci oleh dropdown); waktu latih K 256, m 96 di browser (±300 × 256 × 768 × 25 ≈ 1,5·10⁹ operasi): jalankan di worker atau batasi ke tombol.

### 7.5 `lab-matryoshka` Memotong Dimensi (2D, aset nyata)

- **Tujuan / yang harus disadari.** Model yang dilatih Matryoshka tetap bagus setelah dipotong; tanpa pelatihan itu, pemotongan merusak lebih cepat; PCA adalah pembanding rotasi.
- **Data.** Aset 311m (dilatih MRL, README: 512/384/256/128). Kurva pembanding model **bukan** MRL (granite-97m) diambil dari `uji_matryoshka.granite97m_bukan_mrl` sebagai data praterhitung berlabel, karena embedding 97m tidak dikirim.
- **Algoritma.**
  ```
  potong(X, d) = normalisasi(X[:, :d])
  pca(X, d): sumbu dari SVD data terpusat (himpunan yang sama), proyeksikan X mentah ke d sumbu, normalisasi
  korpus: daftar = argsort(-Q_d · P_d^T); nDCG@10, recall@5 atas 55 pertanyaan terjawab
  kalimat: overlap 10 tetangga (tanpa diri sendiri) terhadap hasil 768-d
  ```
- **Kontrol.** d ∈ {32, 64, 128, 256, 384, 512, 768} (slider bertangga); mode (potong | PCA | keduanya); dataset (korpus | kalimat); toggle kurva 97m.
- **Visual.** Plot garis nDCG@10 vs d (sumbu log2), titik aktif disorot; bar byte per vektor (float32 / int8 / biner) untuk d aktif; teks penjelas bahwa PCA dipasang pada data yang sama.
- **Vektor uji** (`uji_matryoshka`): 311m potong nDCG@10: d 32 → 0,721; 64 → 0,833; 128 → 0,852; 256 → 0,862; 768 → 0,867. 311m PCA d 64 → 0,864. Overlap tetangga kalimat 311m potong d 128 → 0,816; d 256 → 0,879. Pembanding 97m potong: d 64 → 0,669; d 128 → 0,738; d 384 → 0,784.
- **Kasus tepi.** d = penuh (potong = PCA = asli, overlap 1,0); PCA di browser untuk 300 × 768: hitung lewat matriks Gram 300 × 300 (`VEC.pca` atau `IMG.la.eigSym`), bukan kovarians 768 × 768.

### 7.6 `lab-hybrid-rrf` BM25 + Dense dengan RRF (2D, aset nyata)

- **Tujuan / yang harus disadari.** Leksikal dan semantik gagal pada kasus berbeda; RRF menggabungkan peringkat tanpa menyamakan skala skor, dan hasilnya lebih tangguh daripada salah satunya.
- **Data.** `korpus_mini_id`: 300 paragraf (teks), 60 pertanyaan dan 10 query kata kunci (`query_kata_kunci`) beserta embedding; relevansi per query.
- **Algoritma.**
  ```
  tok(s) = s.toLowerCase().match(/[\p{L}\p{N}_]{2,}/gu) ?? []     # setara regex (?u)\b\w\w+\b
  BM25 Lucene: idf = ln(1 + (N − df + 0,5)/(df + 0,5)); tf/(tf + k1(1 − b + b·L/avgdl)); k1 = 1,5; b = 0,75
     daftar_bm25 = dokumen skor > 0, urut turun (seri -> indeks kecil), maks 100
  daftar_dense = urut turun cosine(q, p), 100 teratas
  RRF(d) = Σ 1/(k + peringkat) atas daftar yang memuat d; urut turun (seri -> indeks kecil)
  metrik global atas 55 pertanyaan terjawab: recall@1/5/10, MRR@10, nDCG@10
  ```
- **Kontrol.** Dropdown query (dikelompokkan: leksikal, semantik, campuran, tak terjawab, kata kunci); k RRF (1–200, default 60); bobot opsional (tidak wajib); tampilkan top-10.
- **Visual.** Tiga kolom berdampingan (BM25 | Dense | RRF), paragraf relevan ditandai hijau, peringkat relevan disorot; token query yang cocok di-highlight di kolom BM25; tabel metrik global yang dihitung ulang saat k berubah.
- **Vektor uji** (`uji_hybrid`; peringkat paragraf relevan BM25 / dense / RRF):
  1. q04 "Peraturan Daerah Nomor 5 Tahun 2023 mengatur tentang apa?" → 1 / 3 / 1.
  2. q16 "Kartu identitas saya retak dan tidak terbaca…" → 12 / 1 / 1.
  3. q27 "Tempat makan yang dijamin bersih ditandai dengan apa?" → 8 / 1 / 1.
  4. q52 "Mahasiswa perantauan apakah harus memindahkan KTP…" → 20 / 13 / 10 (semua gagal; bahan diskusi).
  5. k09 "Perda Nomor 5 Tahun 2023" → 1 / 24 / 1; k04 "Bukit Pelita" → 1 / 4 / 2.
  6. Global k = 60: MRR@10 BM25 0,7071, dense 0,8394, RRF 0,8806; nDCG@10 0,7564 / 0,8672 / 0,9002; recall@5 0,8864 / 0,9227 / 0,9500.
- **Kasus tepi.** Query tanpa token yang cocok (daftar BM25 kosong → RRF = dense); query tak terjawab (q56–q60): cosine top-1 tetap 0,882–0,949, tampilkan sebagai peringatan "retrieval selalu mengembalikan sesuatu"; token satu karakter dibuang ("F-2.01" → "01").

## 8. Spesifikasi gambar, diagram & storyboard video

- **G1 — Dari token ke satu vektor kalimat.** Kiri ke kanan: kalimat "Kartu identitas saya retak dan tidak terbaca." → pita token nyata dari tokenizer granite (`<bos>`, `Kart`, `u`, `▁ident`, …, 13 token) → kotak "Encoder (ModernBERT 22 lapis)" → matriks H berukuran 13 × 768 → tiga cabang pooling: CLS (ambil baris pertama; ditandai "dipakai granite"), mean (rata-rata baris bermask), last-token (baris terakhir; "embedder berbasis decoder") → normalisasi L2 → vektor 768-d (ditampilkan sebagai pita warna) → panah "cosine dengan vektor lain". Angka tampil: 13 token, 768 dimensi, norma 1. Gambar sendiri; konsep pooling diadaptasi dari Reimers & Gurevych 2019.
- **G2 — Matriks kemiripan batch pada InfoNCE.** Grid 3 × 3 dari contoh §2.2 (S dengan nilai 0,9 … 0,7), diagonal ditandai "positif", sel lain "negatif dalam batch"; di kanan, softmax baris pertama untuk τ = 1 (0,514; 0,255; 0,231) dan τ = 0,1 (0,999; 0,001; 0,000) sebagai bar; rumus \(\mathcal L\) di bawah. Versi besar opsional 8 × 8 dengan satu kolom tambahan "hard negative". Diadaptasi dari gambaran in-batch negatives DPR/SimCSE (digambar ulang).
- **G3 — Bi-encoder, cross-encoder, late interaction berdampingan.** Tiga panel vertikal: (a) query dan dokumen masing-masing ke encoder → dua vektor → cosine, label "dokumen diprakomputasi, 1 vektor/dokumen"; (b) [CLS] query [SEP] dokumen → satu encoder → skor, label "N forward per query"; (c) dua encoder → matriks token query × token dokumen → max per baris → jumlah (MaxSim), label "banyak vektor/dokumen". Baris angka di bawah: contoh biaya §2.5 (3,07 GB; 16,4 GB; 100 forward). Diadaptasi dari gambar perbandingan di Khattab & Zaharia 2020 (digambar ulang, tanpa menyalin).
- **G4 — Lapisan HNSW.** Empat bidang bertumpuk (lapis 3 → 0) dengan simpul nyata dari data lab M = 4: lapis 0 memuat 300 simpul, lapis 1 = 83, lapis 2 = 24, lapis 3 = 6 (histogram lapis maksimum {0: 217, 1: 59, 2: 18, 3: 6}), entry 101 di lapis 3; jejak query 0 nyata: lapis 3 [101 → 109 → 103], lapis 2 [109 → 73 → 19 → 199], lapis 1 [19 → 115 → 36 → 246 → 228 → 27], lapis 0 berakhir di 5 tetangga [24, 168, 54, 42, 132]. Catatan samping: P(ℓ ≥ k) = M^{−k}, "dikunjungi 57 dari 300". Diadaptasi dari Gambar 1 Malkov & Yashunin (digambar ulang dengan data sendiri).
- **G5 — Product quantization: pecah, kuantisasi, gabung.** Vektor 768-d sebagai pita → dipotong m = 8 blok × 96 dimensi → tiap blok menunjuk centroid di codebook K = 256 (kotak kecil berisi 256 sel, satu disorot) → kode 8 byte [17, 203, 5, …] (ilustratif, diberi label) → rekonstruksi x̂ = gabungan centroid; panel bawah: tabel ADC m × K dan penjumlahan 8 entri. Angka: 3.072 byte → 8 byte (384×). Diadaptasi dari Jégou dkk. 2011.
- **G6 — Pipeline retrieval dua tahap.** Query → (BM25 ∥ bi-encoder + indeks ANN) → RRF → top-100 → cross-encoder → top-5 → LLM (tautan M29). Di bawah tiap tahap: biaya relatif dan angka korpus mini (MRR@10 0,707 / 0,839 / 0,881). Gambar sendiri.
- **Video kandidat `v-hnsw`: satu pencarian menuruni graf HNSW (60 detik).** Data: graf lab M = 4, query 0.
  1. (0–8 s) 300 titik 3D berwarna 6 kelompok; teks "300 vektor. Cari 5 tetangga terdekat dari ✕." Brute force dihitung: "300 jarak".
  2. (8–18 s) Titik dipisah ke 4 lapis; teks "Setiap titik mendapat lapis acak: makin tinggi makin jarang (P = 4^−k)". Angka 217 / 59 / 18 / 6.
  3. (18–28 s) Lapis 3: mulai di entry 101, lompat ke 109 lalu 103; teks "Lapis atas: lompatan jauh, rakus".
  4. (28–38 s) Lapis 2 dan 1: jejak 109 → 73 → 19 → 199, lalu 19 → 115 → 36 → 246 → 228 → 27; teks "Turun satu lapis, mulai dari titik terbaik sebelumnya".
  5. (38–50 s) Lapis 0 rapat: beam ef = 16 menyala, berakhir di [24, 168, 54, 42, 132]; teks "Lapis bawah: teliti".
  6. (50–60 s) Penghitung "57 jarak vs 300; hasil = brute force"; teks penutup "N = 3.000: ±81 jarak (2,7%)".

## 9. Kesalahan umum, miskonsepsi & tips debugging

**Miskonsepsi wajib (dengan bukti dari riset ini).**
1. *"Embedding menangkap makna dengan sempurna."* Pada aset, negasi menjadi tetangga terdekat kalimat asli di 60 dari 80 kelompok, dan "satu detail diganti" (angka, hari, antonim) di 18 kelompok. NevIR: kebanyakan model IR "performing the same or worse than a random ranking" pada pasangan yang hanya berbeda negasi. LIMIT (Weller dkk. 2025/ICLR 2026): ada batas teoretis yang bergantung dimensi. Obat: reranker cross-encoder, hybrid dengan BM25, atau aturan eksplisit untuk angka/tanggal.
2. *"Vector database selalu diperlukan."* faiss Flat: 0,37 ms per query pada 100.000 × 384 (batch). Korpus 300 paragraf di lab dicari eksak di browser. Butuh vector DB bila ada pembaruan terus-menerus, filter metadata, banyak pengguna, atau data melampaui RAM.
3. *"Pencarian semantik selalu mengalahkan kata kunci."* Pada pertanyaan leksikal, BM25 MRR@10 0,883 > dense 0,858; pada "Perda Nomor 5 Tahun 2023" dense menaruh jawaban di peringkat 24. Hybrid RRF terbaik di semua jenis.
4. *"Model embedding terbesar selalu pilihan tepat."* MMTEB: model publik terbaik saat itu 560M parameter. Pada korpus mini, RRF dengan 97m (MRR 0,852) melampaui dense 311m saja (0,839). Biaya memori naik linear dengan dimensi.

**Kesalahan umum dan cara mendiagnosis.**
- *Semua cosine 0,7–0,99 dan "semuanya mirip".* Normal untuk ruang anisotropik; nilai mutlak tidak bermakna. Bandingkan peringkat, atau kalibrasi ambang per model dengan data berlabel. Jangan pakai ambang cosine untuk "jawaban tidak ada" (cosine top-1 pertanyaan tak terjawab 0,882–0,949).
- *Mutu anjlok tanpa error.* Cek prompt/prefix query (e5 butuh "query: "/"passage: ", harrier dan Qwen3-Embedding butuh instruksi); cek pooling sesuai kartu model (CLS vs mean vs last-token); cek normalisasi.
- *Skor dot product aneh setelah memotong dimensi.* `truncate_dim` di sentence-transformers tidak menormalisasi ulang bila `normalize_embeddings=False` (default; norma 0,534 pada 128 dari 768). Berikan `normalize_embeddings=True` (di 6.3.0 dijalankan sesudah pemotongan), normalisasi sendiri, atau pakai `similarity` dengan cosine.
- *Indeks faiss memberi hasil seperti acak.* Lupa `METRIC_INNER_PRODUCT` atau lupa menormalisasi; untuk IVF lupa `train`, atau `nprobe` masih 1.
- *Recall HNSW rendah.* Naikkan efSearch dulu (murah saat query), lalu M dan efConstruction (perlu bangun ulang). Pada data sulit seperti baris tabel token, efSearch 16 hanya memberi recall@10 0,37.
- *Recall PQ "terlalu bagus" pada data kecil.* K mendekati N berarti codebook menghafal (K 256 pada 300 titik). faiss memperingatkan bila titik latih < 39·K.
- *BM25 bahasa Indonesia buruk.* Stopword default bm25s adalah Inggris dan tanpa stemming Indonesia; "mengembalikan" vs "pengembalian" tidak cocok. Pertimbangkan stemmer Indonesia (mis. Sastrawi, belum dicek versinya) atau n-gram karakter; ukur dulu.
- *Embedding lama dan baru tercampur.* Embedding dari model atau revisi berbeda tidak sebanding; kunci `revision`, simpan nama model di metadata indeks, dan embed ulang seluruh korpus saat ganti model.
- *Hasil berubah antara batch kecil dan besar.* Selisih padding pada granite hanya 1,8·10⁻⁷, tetapi model lain tanpa mask yang benar bisa lebih besar; uji `batch_size=1` vs 32 pada sampel.
- *Menilai klaster dari gambar 3D.* PCA-3D: 37% tetangga bertahan; UMAP-3D: 65%. Hitung tetangga di dimensi penuh.

## 10. Bank soal kuis

1. Kalimat A dan negasinya bercosine 0,98, sedangkan A dan parafrasanya 0,93 (model granite-311m). Kesimpulan yang paling tepat?
   - (a) Model rusak dan harus diganti. (b) Embedding kalimat lemah membedakan negasi; perlu reranker atau aturan tambahan. (c) Negasi tidak mengubah makna. (d) Cosine harus diganti jarak Euclid.
   - Jawaban: 1. Penjelasan: Pada vektor ternormalisasi, Euclid dan cosine memberi peringkat sama, jadi (d) tidak menolong. Pola ini muncul di 80 kelompok dan juga pada model 97m, sesuai temuan NevIR.
2. Hitung InfoNCE untuk N = 2 dengan S = [[1, 0], [0, 1]] dan τ = 1.
   - (a) 0,000 (b) 0,313 (c) 0,693 (d) 1,313
   - Jawaban: 1. Penjelasan: p₁₁ = e¹/(e¹ + e⁰) = 0,7311; loss = −ln 0,7311 = 0,313 untuk kedua baris.
3. Pada S dan τ yang sama di soal 2, τ diubah menjadi 0,1. Apa yang terjadi pada loss?
   - (a) Naik ke ±0,69 (b) Turun mendekati 0 (±4,5·10⁻⁵) (c) Tetap 0,313 (d) Menjadi negatif
   - Jawaban: 1. Penjelasan: p₁₁ = 1/(1 + e^{−10}) ≈ 0,99995; −ln p₁₁ ≈ 4,5·10⁻⁵. Temperature kecil mempertajam softmax.
4. Berapa memori 1 juta vektor 1.024 dimensi dalam float32 (1 GB = 10⁹ byte)?
   - (a) 1,024 GB (b) 4,096 GB (c) 0,128 GB (d) 32,768 GB
   - Jawaban: 1. Penjelasan: 1.024 × 4 byte × 10⁶ = 4,096·10⁹ byte. int8 = 1,024 GB; biner = 0,128 GB.
5. Product quantization 768-d dengan m = 48 subruang dan K = 256 centroid. Berapa byte kode per vektor dan rasio kompresi terhadap float32?
   - (a) 48 byte, 64× (b) 384 byte, 8× (c) 96 byte, 32× (d) 6 byte, 512×
   - Jawaban: 0. Penjelasan: 48 subruang × 8 bit = 48 byte; 3.072/48 = 64.
6. RRF dengan k = 60: dokumen X peringkat 1 di daftar A dan tidak muncul di daftar B; dokumen Y peringkat 2 di A dan peringkat 2 di B. Mana yang menang?
   - (a) X, karena juara di A (b) Y (c) Seri (d) Tidak bisa dihitung tanpa skor asli
   - Jawaban: 1. Penjelasan: X = 1/61 = 0,01639; Y = 2/62 = 0,03226. Konsistensi di banyak daftar dihargai.
7. Dalam BM25, dua dokumen sama-sama memuat kata query sekali, tetapi dokumen kedua dua kali lebih panjang dari rata-rata. Dengan b = 0,75, apa efeknya?
   - (a) Skor dokumen panjang lebih tinggi (b) Skor sama (c) Skor dokumen panjang lebih rendah (d) Dokumen panjang diabaikan
   - Jawaban: 2. Penjelasan: Penyebut k1(1 − b + b·L/avgdl) membesar untuk L > avgdl, jadi pecahan tf mengecil.
8. Parameter HNSW mana yang bisa diubah **tanpa** membangun ulang indeks untuk menaikkan recall?
   - (a) M (b) efConstruction (c) efSearch (d) m_L
   - Jawaban: 2. Penjelasan: efSearch hanya dipakai saat query; tiga lainnya membentuk graf saat penyisipan.
9. Dengan m_L = 1/ln M dan M = 4, berapa peluang sebuah titik muncul di lapis 2 atau lebih tinggi?
   - (a) 1/2 (b) 1/4 (c) 1/16 (d) 1/64
   - Jawaban: 2. Penjelasan: P(ℓ ≥ k) = M^{−k} = 4^{−2}. Pada data lab, 24 dari 300 titik (8%; teori 6,25%).
10. Pipeline mana yang paling tepat untuk korpus 50 juta paragraf dengan kebutuhan presisi tinggi di 5 hasil teratas?
   - (a) Cross-encoder ke seluruh korpus (b) Bi-encoder + ANN (dan BM25) untuk top-100, lalu cross-encoder (c) BM25 saja (d) Late interaction tanpa indeks
   - Jawaban: 1. Penjelasan: Cross-encoder ke 50 juta paragraf berarti 50 juta forward per query. Tahap murah memberi recall, reranker memberi presisi.
11. Model granite-311m dilatih Matryoshka; model 97m tidak. Memotong ke 128 dimensi memberi nDCG@10 0,852 (dari 0,867) untuk 311m dan 0,738 (dari 0,784) untuk 97m. Pernyataan yang benar?
   - (a) Memotong selalu aman untuk semua model (b) Pemotongan aman terutama bila model dilatih dengan loss Matryoshka (c) 97m lebih baik karena dimensinya kecil (d) Matryoshka menambah biaya inferensi
   - Jawaban: 1. Penjelasan: MRL melatih awalan agar bermakna tanpa biaya inferensi tambahan; tanpa itu informasi tersebar di semua dimensi.
12. Daftar hasil [d2, d7, d5, d9, d1] dengan dokumen relevan {d7, d9}. Berapa MRR dan nDCG@5 (relevansi biner)?
   - (a) MRR 0,5; nDCG 0,651 (b) MRR 1; nDCG 1 (c) MRR 0,5; nDCG 0,5 (d) MRR 0,25; nDCG 0,651
   - Jawaban: 0. Penjelasan: Relevan pertama di peringkat 2 → 1/2. DCG = 1/log₂3 + 1/log₂5 = 1,0616; IDCG = 1 + 1/log₂3 = 1,6309; rasio 0,651.

## 11. Latihan & rancangan kode pendamping

**Latihan praktik.**
1. *Buru hard negative.* Dengan aset `kalimat_id_emb`, untuk setiap kalimat asli cari kalimat dari **kelompok lain** yang paling mirip. Laporkan 5 pasangan "salah tapi mirip" dan jelaskan mengapa model tertipu. Lalu hitung InfoNCE 16 pasangan dengan dan tanpa negasi sebagai hard negative (acuan: 0,519 → 1,472 pada τ = 0,05).
2. *Ukur hybrid sendiri.* Tambahkan 10 pertanyaan baru ke korpus mini (5 leksikal, 5 semantik) beserta paragraf relevannya, jalankan BM25, dense (vektor dari `embed_korpus_cpu.py`), dan RRF dengan k ∈ {10, 60, 200}. Apakah k mengubah kesimpulan? (Paper RRF: pilihan k "not critical".)
3. *Anggaran memori.* Sebuah aplikasi punya 20 juta chunk. Hitung memori float32 untuk 768-d dan 3.072-d, int8, biner, PQ m = 96 (8 bit), dan HNSW M = 32 di atas float32. Mana yang muat di server RAM 64 GB?

**Rancangan berkas.**

| Berkas | Tujuan | Antarmuka | Tingkat verifikasi | Keluaran yang diharapkan |
|---|---|---|---|---|
| `project/llm_mini/retrieval.py` (pemilik M28) | BM25 dari nol, pencarian cosine eksak, RRF; dipakai ulang `rag.py` (M29) | `tokenize(text) -> list[str]`; `class BM25(docs, k1=1.5, b=0.75)` dengan `.scores(query) -> list[float]` dan `.search(query, k) -> list[(idx, skor)]`; `cosine_search(Q: np.ndarray (nq, d), X: np.ndarray (n, d), k) -> (idx (nq, k), skor (nq, k))` (normalisasi di dalam); `rrf(rank_lists, k=60) -> list`; `evaluate(rank_lists, relevan, ks=(1,5,10)) -> dict` (recall@k, MRR@10, nDCG@10). Hanya `numpy` + `re` + `math`. | [dijalankan] pada korpus mini (vektor dari sidecar) + `tests/test_retrieval.py` | contoh tiga dokumen `[0.401835, 0.188001, 0.176646]`; selisih dengan bm25s < 1e-5; metrik korpus mini = §7.6 butir 6 |
| `code/embed_korpus_cpu.py` | embed kalimat lab, paragraf, pertanyaan dengan granite-311m di CPU → aset `kalimat-id-emb`, `korpus-mini-id` (int8 + skala + koordinat UMAP/PCA) | argumen `--model`, `--revision`, `--out`; `torch.set_num_threads(4)`; `model_kwargs={"dtype": torch.float32}`; `encode_document`/`encode_query`, `normalize_embeddings=True` | [dijalankan] (riset: ±82 detik setelah antre slot torch; bobot float32 ±1,25 GB di RAM) | 400 × 768, 300 × 768, 60 × 768; cosine terhadap sidecar riset ≥ 0,999 |
| `code/hnsw_mainan.py` | HNSW dari nol untuk ratusan titik (pseudo-code §7.3), dibandingkan brute force dan faiss | `class HNSW(M, ef_construction, seed, seleksi)` dengan `.insert(x)`, `.knn(q, k, ef, trace=None)`; fungsi `data3d(N, nq, seed)` | [dijalankan] (<1 detik) | vektor uji §7.3; recall@5 1,0 (heuristik, M 4, ef 16) vs 0,66 (sederhana) |
| `code/faiss_banding.py` | Flat, HNSW, IVF-PQ pada vektor nyata: recall@10, ms/query, memori | membaca tabel embedding token granite-97m dari safetensors (bf16 → float32) tanpa torch, atau vektor aset bila ingin kecil | [dijalankan] (riset: 41 detik) | tabel §4.2 (angka waktu bergantung mesin) |

Catatan untuk `retrieval.py`: tokenizer harus sama persis dengan JS lab (`[\p{L}\p{N}_]{2,}` setelah huruf kecil) dan dengan bm25s (`(?u)\b\w\w+\b`). Jangan menambah stopword secara diam-diam; bila ditambah, jadikan parameter.

## 12. Video YouTube terverifikasi

Semua lolos `node tools/yt-verify.mjs` pada 2026-12-24 (`ok: true`, playable, `embeddable: true`). Transkrip tidak tersedia (YouTube meminta PO token); kecocokan dinilai dari judul, deskripsi, dan chapter.

| ID | Judul persis | Kanal | Durasi | Tanggal | Bahasa | Bagian | Alasan cocok | Bukti |
|---|---|---|---|---|---|---|---|---|
| `QvKMwLjdK-s` | HNSW for Vector Search Explained and Implemented with Faiss (Python) | James Briggs | 34:35 | 2021-10-05 | Inggris | `s-ann` | dasar NSW → HNSW, cara faiss membangun graf, tuning M/ef; pelengkap `lab-hnsw-3d` | chapter "00:41 Foundations of HNSW", "08:41 How HNSW Works", "21:40 How Faiss Builds an HNSW Graph", "33:33 Fine-tuning HNSW"; disematkan di artikel HNSW Pinecone |
| `t9mRf2S5vDI` | Product Quantization for Vector Similarity Search (+ Python) | James Briggs | 29:36 | 2021-08-30 | Inggris | `s-kuantisasi-vektor` | PQ dari nol: subruang, codebook, kode; pelengkap `lab-pq` | judul; disematkan di artikel PQ Pinecone |
| `BMYBwbkbVec` | Faiss - Vector Compression with PQ and IVFPQ (in Python) | James Briggs | 19:20 | 2021-08-30 | Inggris | `s-kuantisasi-vektor`, `s-ann` | PQ dan IVFPQ di faiss, cocok dengan `IndexIVFPQ` di kartu fungsi | judul; disematkan di artikel PQ Pinecone |
| `or5ew7dqA-c` | Fine-tune High Performance Sentence Transformers (with Multiple Negatives Ranking) | James Briggs | 36:52 | 2021-10-26 | Inggris | `s-kontrastif` | visual dan kode MNR loss (= InfoNCE negatif dalam batch) | chapter "14:14 MNR Loss Visual", "16:37 MNR in PyTorch", "23:04 MNR in Sentence Transformers" |
| `rhZgXNdhWDY` | Retrieval Augmented Generation (RAG) Explained: Embedding, Sentence BERT, Vector Database (HNSW) | Umar Jamil | 49:24 | 2023-11-26 | Inggris | `s-kata-ke-kalimat`, `s-ann` | embedding kalimat, Sentence-BERT, vector DB, HNSW dalam satu alur menuju RAG (M29) | chapter "13:38 Embedding Vectors", "19:41 Sentence Embedding", "23:17 Sentence BERT", "31:38 Vector Database" |
| `dN0lsF2cvm4` | Vector Databases simply explained! (Embeddings & Indexes) | AssemblyAI | 4:23 | 2023-05-06 | Inggris | `s-vector-db` | pengantar 4 menit: mengapa vector DB, indeks, pilihan produk | chapter "00:44 Why do we need vector databases", "01:29 Vector embeddings and indexes", "03:45 Different vector databases" |

Kandidat lain yang juga lolos tetapi tidak dipilih: `B7wmo_NImgM` "Choosing Indexes for Similarity Search (Faiss in Python)" (James Briggs, 31:33), `bVZJ_O_-0RE` "Intro to Dense Vectors for NLP and Vision" (James Briggs, 43:48), `klTvEwg3oJ4` "Vector databases are so hot right now. WTF are they?" (Fireship, 3:21; terlalu dangkal). Catatan: angka versi library di video 2021–2023 sudah usang; halaman harus menulis bahwa API di kartu fungsi mengikuti versi 2026.

## 13. Referensi

**Paper** (metadata dicek lewat API arXiv atau PDF pada 2026-12-24)
- Reimers, N., Gurevych, I. (2019). Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks. EMNLP 2019. https://arxiv.org/abs/1908.10084 [dicek]
- Gao, T., Yao, X., Chen, D. (2021). SimCSE: Simple Contrastive Learning of Sentence Embeddings. EMNLP 2021. https://arxiv.org/abs/2104.08821 [dicek]
- van den Oord, A., Li, Y., Vinyals, O. (2018). Representation Learning with Contrastive Predictive Coding. https://arxiv.org/abs/1807.03748 [dicek]
- Karpukhin, V. dkk. (2020). Dense Passage Retrieval for Open-Domain Question Answering. EMNLP 2020. https://arxiv.org/abs/2004.04906 [dicek]
- Kusupati, A. dkk. (2022). Matryoshka Representation Learning. NeurIPS 2022. https://arxiv.org/abs/2205.13147 [dicek]
- Khattab, O., Zaharia, M. (2020). ColBERT: Efficient and Effective Passage Search via Contextualized Late Interaction over BERT. SIGIR 2020. https://arxiv.org/abs/2004.12832 [dicek]
- Santhanam, K., Khattab, O. dkk. (2022). ColBERTv2: Effective and Efficient Retrieval via Lightweight Late Interaction. NAACL 2022. https://arxiv.org/abs/2112.01488 [dicek]
- Malkov, Yu. A., Yashunin, D. A. (2016; IEEE TPAMI 2018). Efficient and robust approximate nearest neighbor search using Hierarchical Navigable Small World graphs. https://arxiv.org/abs/1603.09320 [dicek]
- Jégou, H., Douze, M., Schmid, C. (2011). Product Quantization for Nearest Neighbor Search. IEEE TPAMI 33(1). (DOI 10.1109/TPAMI.2010.57; tidak dibuka di riset ini.)
- Robertson, S., Zaragoza, H. (2009). The Probabilistic Relevance Framework: BM25 and Beyond. Foundations and Trends in Information Retrieval 3(4). (Tidak dibuka; rumus mengikuti kode bm25s yang dibaca.)
- Cormack, G. V., Clarke, C. L. A., Büttcher, S. (2009). Reciprocal Rank Fusion outperforms Condorcet and individual Rank Learning Methods. SIGIR 2009. https://plg.uwaterloo.ca/~gvcormac/cormacksigir09-rrf.pdf [dicek]
- Muennighoff, N., Tazi, N., Magne, L., Reimers, N. (2022). MTEB: Massive Text Embedding Benchmark. EACL 2023. https://arxiv.org/abs/2210.07316 [dicek]
- Enevoldsen, K. dkk. (2025). MMTEB: Massive Multilingual Text Embedding Benchmark. ICLR 2025. https://arxiv.org/abs/2502.13595 [dicek]
- Ethayarajh, K. (2019). How Contextual are Contextualized Word Representations? EMNLP 2019. https://arxiv.org/abs/1909.00512 [dicek]
- Weller, O., Lawrie, D., Van Durme, B. (2023). NevIR: Negation in Neural Information Retrieval. EACL 2024. https://arxiv.org/abs/2305.07614 [dicek]
- Weller, O., Boratko, M., Naim, I., Lee, J. (2025). On the Theoretical Limitations of Embedding-Based Retrieval. ICLR 2026. https://arxiv.org/abs/2508.21038 [dicek]
- Wang, T., Isola, P. (2020). Understanding Contrastive Representation Learning through Alignment and Uniformity on the Hypersphere. ICML 2020. https://arxiv.org/abs/2005.10242 [dicek]
- Henderson, M. dkk. (2017). Efficient Natural Language Response Suggestion for Smart Reply. https://arxiv.org/abs/1705.00652 [dicek]
- Wang, L. dkk. (2022). Text Embeddings by Weakly-Supervised Contrastive Pre-training (E5). https://arxiv.org/abs/2212.03533 [dicek]; Wang, L. dkk. (2024). Multilingual E5 Text Embeddings: A Technical Report. https://arxiv.org/abs/2402.05672 [dicek]
- Zhang, Y. dkk. (2025). Qwen3 Embedding. https://arxiv.org/abs/2506.05176 [dicek]
- Schechter Vera, H. dkk. (2025). EmbeddingGemma. https://arxiv.org/abs/2509.20354 [dicek]; (2026) EmbeddingGemma 2. https://arxiv.org/abs/2610.37364 [dicek]
- Awasthy, P. dkk. (2026). Granite Embedding Multilingual R2 Models. https://arxiv.org/abs/2605.13521 [dicek]
- Lee, J. dkk. (2025). Gemini Embedding: Generalizable Embeddings from Gemini. https://arxiv.org/abs/2503.07891 [dicek]
- Chen, J. dkk. (2024). M3-Embedding (BGE-M3). https://arxiv.org/abs/2402.03216 [dicek]
- Douze, M. dkk. (2024). The Faiss library. https://arxiv.org/abs/2401.08281 [dicek]; Johnson, J., Douze, M., Jégou, H. (2017). Billion-scale similarity search with GPUs. https://arxiv.org/abs/1702.08734 [dicek]
- Lù, X. H. (2024). BM25S: Orders of magnitude faster lexical search via eager sparse scoring. https://arxiv.org/abs/2407.03618 [dicek]
- Guo, R. dkk. (2020). Accelerating Large-Scale Inference with Anisotropic Vector Quantization (ScaNN). ICML 2020. https://arxiv.org/abs/1908.10396 [dicek]
- Thakur, N. dkk. (2021). BEIR. NeurIPS 2021 Datasets and Benchmarks. https://arxiv.org/abs/2104.08663 [dicek]

**Dokumentasi dan repositori**
- Model aset: https://huggingface.co/ibm-granite/granite-embedding-311m-multilingual-r2 [dicek]; https://huggingface.co/ibm-granite/granite-embedding-97m-multilingual-r2 [dicek]; https://huggingface.co/microsoft/harrier-oss-v1-270m [dicek]
- sentence-transformers: https://sbert.net/docs/package_reference/sentence_transformer/SentenceTransformer.html [dicek]
- faiss wiki: https://github.com/facebookresearch/faiss/wiki/Guidelines-to-choose-an-index [dicek]
- bm25s: https://github.com/xhluca/bm25s [dicek]
- Blog Hugging Face "Embedding Quantization": https://huggingface.co/blog/embedding-quantization [dicek]
- Vendor: https://developers.openai.com/api/docs/guides/embeddings [dicek]; https://aistudio.google.com/docs/models/gemini-embedding-2 [dicek]; https://docs.voyageai.com/docs/embeddings [dicek]; https://docs.cohere.com/docs/cohere-embed [dicek]
- Artikel Pinecone (sumber ID video): https://www.pinecone.io/learn/series/faiss/hnsw/ [dicek]; https://www.pinecone.io/learn/series/faiss/product-quantization/ [dicek]
- Papan MTEB: https://huggingface.co/spaces/mteb/leaderboard (aplikasi dinamis, tidak terbaca statis)
- Tool yang ditautkan spesifikasi: Embedding Atlas https://github.com/apple/embedding-atlas (rilis v0.28.0, 2026-12-17, GitHub API [dicek]); TensorBoard Embedding Projector https://projector.tensorflow.org (tidak dibuka ulang; R07 sudah memverifikasi `add_embedding`).

**Cara membaca paper terpenting**
- *Sentence-BERT (1908.10084).* Baca abstrak (angka 65 jam → 5 detik) dan bagian model (struktur siamese; tiga strategi pooling CLS, MEAN, MAX dengan "The default configuration is MEAN"; objektif klasifikasi/regresi/triplet; data SNLI 570.000 + MultiNLI 430.000 pasangan). Tabel STS tanpa pengawasan: rata-rata GloVe 61,32, rata-rata token BERT 54,81, vektor CLS BERT 29,19 ("Both are worse than computing average GloVe embeddings"). Itu argumen terkuat bahwa embedding kalimat harus dilatih.
- *DPR (2004.04906).* Fokus pada bagian training: "Our best model uses gold passages from the same mini-batch and one BM25 negative passage" dengan batch 128; "adding a single BM25 negative passage improves the result substantially while adding two does not help further". Itu dasar pemakaian MNRL + hard negative hari ini.
- *HNSW (1603.09320).* Baca Algoritma 1–5 berurutan sambil memegang pseudo-code §7.3; bagian pemilihan m_L dan Mmax0 = 2M; lalu grafik heuristik vs sederhana pada data berkelompok. Bagian perbandingan benchmark 2016 boleh dilewati.
- *Matryoshka (2205.13147).* Cukup bagian metode (satu persamaan loss bersarang) dan grafik akurasi vs dimensi; bandingkan dengan tabel lab-matryoshka di modul.
- *RRF (SIGIR 2009, 2 halaman).* Satu rumus, satu kalimat tentang k = 60, dan tabel hasil. Paper terpendek di modul ini; ajak pembaca membacanya utuh.

## 14. Glosarium modul

- **Embedding kalimat**: satu vektor berdimensi tetap untuk seluruh kalimat atau paragraf, dihasilkan encoder + pooling, sehingga kemiripan dua teks = cosine dua vektor.
- **Contrastive learning**: cara melatih representasi dengan menarik pasangan positif mendekat dan mendorong negatif menjauh.
- **InfoNCE**: loss kontrastif berbentuk cross-entropy atas softmax kemiripan dibagi temperature; dengan negatif dalam batch, \(-\frac1N\sum_i\log\frac{e^{s_{ii}/\tau}}{\sum_j e^{s_{ij}/\tau}}\).
- **Hard negative**: contoh negatif yang mirip dengan query tetapi tidak relevan (mis. kalimat negasi, paragraf BM25 teratas yang salah); memberi gradien jauh lebih besar daripada negatif acak.
- **Bi-encoder**: dua teks di-encode terpisah menjadi vektor, dibandingkan dengan cosine; dokumen bisa diprakomputasi.
- **Cross-encoder**: pasangan teks masuk bersama ke satu Transformer yang mengeluarkan skor relevansi; akurat tetapi mahal.
- **Reranker**: model (biasanya cross-encoder) yang mengurutkan ulang sedikit kandidat hasil tahap pertama.
- **Matryoshka embedding**: embedding yang dilatih agar awalan d′ dimensi pertamanya juga embedding yang baik, sehingga bisa dipotong.
- **Late interaction**: skema retrieval dengan satu vektor per token; skor = jumlah kemiripan maksimum token query ke token dokumen (MaxSim, ColBERT).
- **Approximate nearest neighbor**: pencarian tetangga terdekat yang menukar sedikit recall dengan kecepatan dan memori.
- **HNSW**: Hierarchical Navigable Small World; graf berlapis dengan lapis acak meluruh eksponensial, dicari secara rakus dari atas ke bawah.
- **IVF**: inverted file; vektor dikelompokkan ke klaster k-means dan pencarian hanya memeriksa `nprobe` klaster terdekat.
- **Product quantization**: kompresi vektor dengan memecahnya menjadi m subvektor dan menyimpan indeks centroid tiap subruang.
- **Vector database**: sistem penyimpanan dengan indeks vektor plus fitur basis data (persistensi, CRUD, filter metadata, replikasi).
- **BM25**: fungsi skor leksikal probabilistik yang menggabungkan idf, frekuensi term yang jenuh (k1), dan normalisasi panjang (b).
- **Hybrid search**: menggabungkan pencarian leksikal (BM25) dan dense (embedding) dalam satu peringkat.
- **Reciprocal rank fusion**: fusi peringkat \(\sum_r 1/(k + r(d))\) dengan k = 60; tidak butuh normalisasi skor.
- **Recall@k**: proporsi dokumen relevan yang muncul di k hasil teratas; untuk ANN, irisan top-k aproksimasi dengan top-k eksak dibagi k.
- **Pooling** (tambahan): cara meringkas vektor token menjadi satu vektor (CLS, mean, last-token).
- **Temperature τ** (tambahan): pembagi logit dalam InfoNCE; kecil = softmax tajam, negatif sulit didorong lebih keras.
- **efSearch / efConstruction** (tambahan): lebar beam HNSW saat mencari / membangun.
- **ADC** (tambahan): asymmetric distance computation; jarak query float ke vektor terkode PQ lewat tabel jarak per subruang.
- **MRR** dan **nDCG** (tambahan): metrik peringkat; 1/peringkat relevan pertama, dan DCG ternormalisasi dengan diskon log₂.
- **Anisotropi** (tambahan, istilah utama milik M07): vektor menumpuk di kerucut sempit sehingga cosine pasangan acak jauh dari nol.

## 15. Catatan ketidakpastian & koreksi

**Belum terverifikasi atau sengaja tidak ditulis sebagai fakta.**
- Papan resmi MTEB (`mteb/leaderboard`) tidak terbaca statis; peringkat model Desember 2026 tidak ditulis. Tabel pramuka S3 §7.1 (harrier-27b 76,55 dst.) berasal dari agregator tanpa tanggal snapshot; tidak dipakai. Halaman memakai klaim kartu model berlabel.
- Tanggal peluncuran Voyage 4 (15 Jan 2026) dan klaim arsitektur MoE voyage-4-large hanya dari sumber sekunder/mitra; dokumentasi Voyage yang dibuka tidak menyebutnya.
- Tanggal GA Gemini Embedding 2 (22 April 2026 menurut ringkasan pencarian atas dokumentasi Vertex AI) dan tanggal preview (10 Mar 2026) tidak dibuka langsung; halaman model hanya menulis "Latest update: April 2026". Verifikator (24 Des 2026) tidak bisa merender halaman model AI Studio itu (dirender dinamis). Panduan embeddings (`https://ai.google.dev/gemini-api/docs/embeddings.md.txt`) mengonfirmasi nama `gemini-embedding-2`, sifat multimodal, pelatihan MRL, default 3.072 dimensi, dan anjuran 768/1.536/3.072. **Batas input 8.192 token dan dimensi minimum 128 (§2.3, §5) belum terverifikasi ulang**, jadi builder sebaiknya tidak menonjolkan dua angka itu sebelum dicek.
- Harga embedding Google, Voyage, Cohere tidak dicek. Harga OpenAI diturunkan dari "pages per dollar" (asumsi ±800 token per halaman yang tertulis di halaman itu).
- Dimensi token ColBERT 128 dan τ = 0,05 SimCSE ditulis dari pengetahuan umum, tidak dibuka ulang di paper (diberi label aturan praktis).
- k1 = 1,2 sebagai default Lucene/Elasticsearch tidak dicek di dokumentasi hari ini.
- Paper PQ (TPAMI 2011) dan BM25 (FnTIR 2009) tidak dibuka; rumus BM25 mengikuti kode bm25s 0.3.17 yang dibaca langsung.
- Vektor uji `lab-pq` dihitung dengan dekode float32 → float64; dekode float64 di JS bisa menggeser sedikit penugasan k-means (toleransi ditulis di §7.4).
- Blog "Embedding Quantization": tanggal terbit tidak terbaca pada pengambilan ini; angka 96%/92,5% berlaku untuk mxbai-embed-large-v1 pada 15 tugas retrieval MTEB.
- Venue berikut ditulis dari pengetahuan umum karena metadata arXiv tidak mencantumkannya: MTEB di EACL 2023, MRL di NeurIPS 2022, HNSW di IEEE TPAMI (terbit daring 2018), ScaNN di ICML 2020, PQ di TPAMI 33(1) 2011, BM25 di FnTIR 3(4) 2009. Venue lain di §13 diambil dari kolom komentar arXiv.
- Pemakaian stemmer Indonesia (mis. Sastrawi) untuk BM25 hanya saran; paket dan versinya tidak dicek.

**Koreksi terhadap spesifikasi dan pramuka.**
- Spesifikasi `lab-pq` menyebut codebook dilatih k-means di browser "untuk beberapa pengaturan" tanpa batas: dengan 300 vektor, K = 256 (8 bit) menghasilkan recall yang menyesatkan. Disarankan K ∈ {4, 16, 64} dan peringatan untuk 256.
- Spesifikasi `lab-matryoshka` memberi jalan mundur PCA bila model aset tidak dilatih Matryoshka. Model aset terpilih (granite-311m) **dilatih** Matryoshka, sehingga lab memakai pemotongan sungguhan, dengan PCA dan model 97m sebagai pembanding.
- Pramuka S3 §7.2 menulis granite-embedding-107m-multilingual tanpa Indonesia; generasi R2 (2026) menambahkan Indonesia ke 52 bahasa "enhanced support". S3 §6 menyebut "lab M26" untuk FAISS; yang benar M28.
- Pramuka S3 §6: Milvus 3.0.8 bertanggal 2026-12-22; rilis GitHub bertanggal 2026-12-16 (pymilvus 3.0.7 bertanggal 2026-12-23).
- Spesifikasi menyebut deliverable "hasil embedding sebagai sidecar": dipenuhi dalam format int8 + skala (sidecar ±1,0 MB). Bila terlalu besar untuk folder riset, orchestrator bisa memindahkannya ke aset; embedding dapat dibangkitkan ulang dengan `embed_korpus_cpu.py`.
- `korpus-mini-id` dibuat fiktif (Kota Arunika) dengan sengaja: aman dari fakta keliru, dan berguna untuk M29 karena LLM tidak mungkin tahu isinya dari pretraining. M29 boleh menambah pertanyaan; 5 pertanyaan tak terjawab sudah ada.

**Konsistensi dengan FACTS.** sentence-transformers 6.3.0 dan `normalize_embeddings=False` default (FACTS-RISET M02) dikonfirmasi ulang. FACTS §2: `hnswlib` hanya sdist di Windows; tambahan: GitHub hnswlib sudah v0.9.0 (2026-03-28) tetapi PyPI masih 0.8.0.

**Koreksi dari build dan review M28 (26 Des 2026).**
- Query 0 di lapis 0 (27 Des 2026, dihitung ulang orchestrator): 18 simpul **diambil dari antrean**, tetapi 17 yang **diperluas**. Simpul ke-18 (186, jarak 2,5661) lebih jauh dari kandidat terjauh (2,4743) sehingga memicu berhenti. `trace` di `VEC.hnsw` mencatat simpul yang diambil, bukan yang diperluas. Keterangan video M28 sudah dibetulkan.
- Peringkat dense k09 "Perda Nomor 5 Tahun 2023" = 23 pada vektor int8 aset (dipakai lab, selftest, halaman) dan 24 pada float32 asli; cosine peringkat 22 dan 23 hanya berselisih 0,00003. MRR@10 dense granite-311m = 0,8394 untuk int8 dan 0,8491 untuk float32 (selisihnya murni kuantisasi). Halaman menyebut keduanya.
- Tabel §2.4: nDCG@10 granite-311m PCA d = 128 = 0,877512, jadi dibulatkan 0,878 (bukan 0,877).
- Referensi BM25 (DOI 10.1561/1500000019): Crossref dan URL penerbit saat ini (emerald.com, `/ftinr/article/4/1-2/1/...`) menulis FnTIR jilid 4, nomor 1–2, hlm. 1–174, terbit 2009 (dicek builder dan orchestrator 26 Des 2026), bertentangan dengan "3(4)" di daftar venue di atas. Halaman mengutip tanpa jilid, nomor, dan halaman. Metadata PQ (TPAMI 33(1), 117–128, Jan 2011) dikonfirmasi Crossref.
- `encode_contoh.py`: 311,7 juta parameter × 4 byte ≈ 1,25 GB untuk bobot saja; puncak memori proses terukur ±2,03 GB (psutil, proses + anak), wall 31–36 dtk. Kalimat "±1,25 GB RAM" di draf halaman salah dan sudah diperbaiki reviewer.
- Di bawah beban 4 agent paralel: `faiss_banding.py` memberi recall identik (0,372/0,840/0,925; 0,339/0,512/0,563/0,588), tetapi waktu ±1,5× lebih lambat (Flat 0,548 vs 0,369 ms). Inferensi CPU 311m 17,2 dtk (400 kalimat) / 51,2 dtk (300 paragraf); 97m 7,3 / 15,3 dtk, jadi 97m 2,4–3,3× lebih cepat (riset: 3,6×). Halaman memakai rentang.
- Lab kontrastif berhenti di langkah 300: τ = 1 → 1,3154 dan N = 32 → 2,2903 (vektor uji riset langkah 200: 1,315462 dan 2,292124 tetap dicek selftest).
- Storyboard `v-hnsw` (§8 adegan 6) menulis "N = 3.000: ±81 jarak (2,7%)"; angka itu berasal dari pengukuran skala riset dengan M 8, k 10, 50 query (81,3). Dengan setelan lab (M 4, efC 32, ef 16, k 5, 20 query) `VEC.hnsw` memberi rata-rata 55,8 jarak (18,6%) untuk 300 titik, 66,8 (6,7%) untuk 1.000, dan 71,7 (2,4%) untuk 3.000, recall@5 1,00 / 1,00 / 0,99 (dihitung orchestrator 26 Des 2026). Video memakai angka setelan lab.
- Embedding ulang 311m oleh builder: cosine terhadap sidecar int8 ≥ 0,99970; tetangga-1 untuk 80 kalimat asli identik (negasi 60, ganti 18, parafrasa 1, Inggris 1). Kurva Matryoshka 97m dari embedding builder identik dengan `uji_matryoshka` riset.

### Log verifikasi (24 December 2026)

Verifikator independen. Lint awal `ok: true` tanpa error. Cakupan terhadap spesifikasi lengkap: 6 lab dengan algoritma dan ≥ 3 vektor uji, G1–G6 dan `v-hnsw`, 7 kartu fungsi, 18 istilah, 8 deliverable riset, 5 penurunan wajib, dan 4 miskonsepsi wajib. Skrip cek ada di `.work/scratch/verifikasi-M28/` (`cek1.py`, `cek2.py`, `cek3.py`).

| Klaim | Verdict | Sumber | Perubahan |
|---|---|---|---|
| granite-311m: Apache-2.0, dibuat di HF 2026-04-20, rilis 29 Apr 2026, revisi `4439955…f0e`, 311.664.384 parameter (BF16) | benar | API HF + README | — |
| granite-311m: 768-d, 32.768 token, Matryoshka 512/384/256/128, 52 bahasa "enhanced", `id` di metadata bahasa, 65,2 Multilingual MTEB Retrieval (18 tasks) | benar | README | — |
| granite-97m: 97.441.152 parameter, 384-d, 59,6; README tanpa klaim Matryoshka | benar | API HF + README | — |
| config 311m: 22 lapis, 12 head, intermediate 1.152, vocab 262.152, RoPE global 150.000 / lokal 160.000, jendela 128, global tiap 3 lapis | benar | `config.json` | — |
| Rincian parameter 311.664.384 (64,60% embedding); 97m 70,94% | benar | hitung ulang Python | — |
| arXiv 2605.13521 (Awasthy dkk., Mei 2026), 2610.37364 (EmbeddingGemma 2, 27 Okt 2026), 2509.20354, 2503.07891, 2506.05176, 2502.13595: judul, penulis, tanggal | benar | halaman abstrak arXiv | — |
| arXiv 2508.21038: Weller, Boratko, Naim, Lee; ICLR 2026 | benar | arXiv ("Accepted to ICLR'26") | — |
| MMTEB: kutipan "multilingual-e5-large-instruct with only 560 million parameters", ICLR 2025, >500 tugas, 250+ bahasa | benar | abstrak arXiv 2502.13595 | — |
| NevIR: kutipan "same or worse than a random ranking", urutan cross > late > bi, EACL 2024 | benar | abstrak arXiv 2305.07614 | — |
| HNSW, ColBERTv2 (order of magnitude; 6–10×), Ethayarajh (<5% varians), MRL (14×): kutipan abstrak | benar | abstrak arXiv | — |
| RRF: k = 60 "fixed during a pilot investigation", "near-optimal, but … not critical" | benar | PDF Cormack dkk. 2009 (diekstrak pypdf) | — |
| OpenAI: `text-embedding-3-small/large` 1.536/3.072-d; 62.500/9.615/12.500 halaman per dolar (±800 token) → $0,02/$0,13/$0,10 per 1 juta token; input maks 8.192 | benar | panduan embeddings OpenAI + hitung ulang | — |
| Gemini: `gemini-embedding-2` multimodal, MRL, default 3.072, anjuran 768/1.536/3.072 | benar | `ai.google.dev/gemini-api/docs/embeddings.md.txt` | — |
| Gemini: input 8.192 token, dimensi minimum 128 | tidak dapat diverifikasi ulang | halaman model AI Studio dirender dinamis | ditandai di §2.3, §5, dan §15 |
| Voyage 4: `voyage-4-large/-4/-4-lite/code-4`, 32.000 token, 1.024 default, kompatibel dalam satu seri; `MongoDB/voyage-4-nano` Apache-2.0 (dibuat 2026-01-06) | benar | dokumentasi Voyage + API HF | — |
| Cohere: `embed-v5.0-pro/fast`, 128k, 2.048 default; `embed-v4.0` | benar | dokumentasi Cohere | — |
| harrier-oss-v1-270m: MIT, dibuat 2026-03-30, 640-d, 32.768 token, MTEB v2 66,5 | benar | API HF + README | — |
| jina-embeddings-v5-text-nano CC-BY-NC-4.0 (2026-01-22); embeddinggemma-2 Apache-2.0, 744M (2026-09-14); all-MiniLM-L6-v2 137.589.996 unduhan, 22,7 juta parameter | benar | API HF | — |
| Versi terpasang: sentence-transformers 6.3.0, transformers 5.27.1, torch 2.16.0, faiss-cpu 1.16.1, bm25s 0.3.17, numpy 2.5.5, umap-learn 0.6.1; rilis PyPI ST 6.3.0 2026-11-11 dan 6.0.0 2026-08-18, faiss-cpu 1.16.1 2026-12-04 | benar | `importlib.metadata` + PyPI | — |
| Vector store: Qdrant v1.21.0 (2026-12-21), Milvus v3.0.8 (2026-12-16), Weaviate v1.41.3, pgvector tag v1.0.0, LanceDB 0.42.1, Chroma 1.5.9 (2026-05-05), hnswlib PyPI 0.8.0 / GitHub v0.9.0, PyLate 1.6.0, Embedding Atlas v0.28.0 (2026-12-17) | benar | GitHub API + PyPI | — |
| usearch 2.26.6; unduhan reranker/bge-m3/e5-small/Qwen3-0.6B; lisensi nemotron dan KaLM; jumlah bahasa e5/nomic/potion | tidak dicek ulang (anggaran) | — | — |
| Signature `SentenceTransformer`, `.encode`, `.similarity`, `CrossEncoder.rank`, `MultipleNegativesRankingLoss`, `MatryoshkaLoss`, `bm25s.BM25`, `bm25s.tokenize` | benar | `inspect.signature` versi terpasang | — |
| faiss: default efConstruction 40, efSearch 16, metrik L2; IVFPQ nprobe 1, `code_size` = M·nbits/8; `remove_ids` HNSW, add sebelum train, d % M ≠ 0 → RuntimeError; float64 dikonversi | benar | uji langsung faiss 1.16.1 | — |
| bm25s: k > N → ValueError; "F-2.01" → `['ruang', '01']`; ST punya `encode_query/document`, `get_embedding_dimension`, `MultiVectorEncoder`, `SparseEncoder`, `mine_hard_negatives`, `maxsim/meanmaxsim`, `CachedMultipleNegativesRankingLoss` | benar | uji langsung | — |
| `truncate_dim` "tanpa normalisasi ulang" | **salah sebagian** | kode ST 6.3.0 `sentence_transformer/model.py` baris 981–1003: pemotongan dijalankan sebelum `normalize_embeddings`, jadi `normalize_embeddings=True` memberi norma 1; norma 0,534 hanya berlaku untuk default | diperbaiki di §0 butir 12, kartu `encode` §4.5, §9, Fakta lintas modul |
| Wiki faiss: 4 ≤ M ≤ 64, memori (d·4 + M·2·4) byte, saran `SVSVamana` | benar | wiki faiss | — |
| Blog HF Embedding Quantization: ±96% dengan rescoring, ±92,5% tanpa; dataset kalibrasi untuk int8 | benar | blog HF | — |
| 6 video (`QvKMwLjdK-s`, `t9mRf2S5vDI`, `BMYBwbkbVec`, `or5ew7dqA-c`, `rhZgXNdhWDY`, `dN0lsF2cvm4`): ok, embeddable, judul, kanal, durasi, tanggal | benar | `tools/yt-verify.mjs` | — |
| Hitungan: InfoNCE 0,7760/0,0512/0,0062 dan gradien 0,085065; ln N; BM25 tiga dokumen `[0.401835, 0.188001, 0.176646]` (bm25s identik); RRF; nDCG 0,651; tabel memori; ekspektasi lapis HNSW 75/18,75/4,69; soal 2, 3, 5, 6, 9 | benar | hitung ulang Python | — |
| Vektor uji dari sidecar (dekode int8 sendiri): tetangga `kuliner-00-asli`; agregat 0,982/0,932/0,939/0,979; negasi > parafrasa 78/80; tetangga-1 60/18/1/1; PCA-3D 14,6%; overlap 37%/65%; hybrid MRR@10 0,7071/0,8394/0,8806, nDCG@10 dan recall@5; peringkat q04/q16/q27/q52; Matryoshka 311m dan 97m; PQ m 8/16, K 16 dan kodenya; K 256 0,885–0,923; norma 0,534; cosine top-1 pertanyaan tak terjawab | benar | `cek2.py`, `cek3.py` | — |
| Vektor uji `lab-kontrastif` dan `lab-hnsw-3d`, tabel faiss §4.2, loss hard negative 0,519 → 1,472 | konsisten dengan sidecar; skrip simulasi tidak dijalankan ulang | sidecar | — |

### Fakta lintas modul
- Model aset embedding kursus: `ibm-granite/granite-embedding-311m-multilingual-r2` (Apache-2.0, revisi 44399559930365213510b1ee2eb15ded83374f0e), ModernBERT 22 lapis, d 768, 311.664.384 parameter (64,60% tabel embedding, vocab 262.152), konteks 32.768, pooling CLS + L2, prompt kosong, Matryoshka 512/384/256/128 — config + state dict + README, 2026-12-24 [mesin]
- granite-embedding-97m-multilingual-r2: 97.441.152 parameter (70,94% embedding, vocab 180.000), 12 lapis, d 384, tidak Matryoshka; inferensi CPU float32 3,6× lebih cepat dari 311m — inferensi CPU [mesin], 2026-12-24
- Pada 80 kelompok kalimat Indonesia tulisan sendiri, granite-311m memberi cosine asli–negasi 0,982 > asli–parafrasa 0,932; tetangga terdekat = negasi pada 60/80 kelompok — inferensi CPU [mesin], 2026-12-24
- Korpus mini fiktif (30 dokumen, 300 paragraf, 60 pertanyaan): MRR@10 BM25 0,707, dense granite-311m 0,839, RRF k=60 0,881; cosine top-1 pertanyaan tak terjawab 0,882–0,949 bertumpang tindih dengan yang terjawab (min 0,851) — research/data/R28 [mesin], 2026-12-24
- sentence-transformers 6.3.0: `encode(..., truncate_dim=d)` memotong sesudah modul Normalize; dengan `normalize_embeddings=False` (default) tidak ada normalisasi ulang (norma 0,534 untuk 128 dari 768), sedangkan `normalize_embeddings=True` dijalankan sesudah pemotongan sehingga norma 1; `get_sentence_embedding_dimension` → `get_embedding_dimension` (FutureWarning); ada `encode_query`, `encode_document`, `MultiVectorEncoder`, `SparseEncoder`; impor `sentence_transformers.losses` memberi DeprecationWarning — introspeksi, 2026-12-24 [mesin]
- faiss-cpu 1.16.1: `IndexHNSWFlat` default efConstruction 40, efSearch 16, metrik L2; `IndexIVFPQ` default nprobe 1 dan wajib train; float64 dikonversi otomatis; `remove_ids` HNSW → RuntimeError — introspeksi, 2026-12-24 [mesin]
- bm25s 0.3.17: default method 'lucene', k1 1,5, b 0,75; idf ln(1 + (N − df + 0,5)/(df + 0,5)); tf tanpa faktor (k1+1); `tokenize` default stopword Inggris dan regex `(?u)\b\w\w+\b`; tanpa stopword Indonesia; k > N → ValueError — kode sumber + uji, 2026-12-24 [mesin]
- faiss Flat pada 100.000 × 384 (batch 1.000 query, 4 thread): 0,37 ms/query; HNSW M 32 efSearch 256 recall@10 0,925 pada 0,55 ms; IVF-PQ m 48 recall@10 mentok ±0,59 — faiss_banding.py [mesin], 2026-12-24
- RRF: k = 60 "fixed during a pilot investigation", dan pilihan k "not critical" — Cormack, Clarke, Büttcher, SIGIR 2009 (PDF), 2026-12-24
- API embedding 24 Des 2026: OpenAI masih `text-embedding-3-small/large` (1.536/3.072-d); Google `gemini-embedding-2` (multimodal, 128–3.072 dimensi); Voyage seri 4 (`voyage-4-large/-4/-4-lite/code-4`, `voyage-4-nano` terbuka Apache-2.0); Cohere `embed-v5.0-pro/fast` — dokumentasi vendor, 2026-12-24
- Versi vector store 24 Des 2026: faiss-cpu 1.16.1, Qdrant 1.21.0, Milvus 3.0.8, Weaviate 1.41.3, pgvector 1.0.0 (tag), LanceDB 0.42.1, Chroma 1.5.9 (2026-05-05), usearch 2.26.6, hnswlib PyPI 0.8.0 / GitHub 0.9.0 — PyPI + GitHub API, 2026-12-24
- Video lolos yt-verify untuk M28: QvKMwLjdK-s, t9mRf2S5vDI, BMYBwbkbVec, or5ew7dqA-c, rhZgXNdhWDY, dN0lsF2cvm4 (semua embeddable) — tools/yt-verify.mjs, 2026-12-24
