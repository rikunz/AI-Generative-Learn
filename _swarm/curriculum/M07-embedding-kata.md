# M07 — Word Embedding Klasik & Geometri Ruang Vektor

```json
{
  "code": "M07",
  "slug": "embedding-kata",
  "title": "Word Embedding Klasik & Geometri Ruang Vektor",
  "short": "Word embedding klasik",
  "part": "p2",
  "level": "Menengah",
  "minutes": 180,
  "prereq": ["M02", "M03", "M05"],
  "wave": 2,
  "scope": "Dari one-hot dan hipotesis distribusional ke PMI + SVD, word2vec (skip-gram dengan negative sampling), GloVe, dan fastText; geometri ruang embedding (tetangga, analogi, bias); serta cara memvisualkannya dengan PCA, t-SNE, dan UMAP tanpa tertipu.",
  "anchors": ["s-one-hot", "s-distribusional", "s-pmi-svd", "s-word2vec", "s-glove-fasttext", "s-geometri", "s-visualisasi", "s-bias", "s-batas-statis"],
  "labs": [
    { "id": "lab-embedding-3d", "title": "Penjelajah Ruang Embedding", "kind": ["3D", "aset nyata"] },
    { "id": "lab-analogi", "title": "Aritmetika Kata", "kind": ["2D", "aset nyata"] },
    { "id": "lab-pmi-svd", "title": "Dari Hitungan ke Vektor", "kind": ["2D"] },
    { "id": "lab-word2vec-live", "title": "word2vec Belajar di Depan Mata", "kind": ["2D", "training live"] },
    { "id": "lab-proyeksi", "title": "PCA vs t-SNE vs UMAP", "kind": ["2D", "aset nyata"] },
    { "id": "lab-bias-embedding", "title": "Bias di Ruang Vektor", "kind": ["2D", "aset nyata"] },
    { "id": "lab-polisemi", "title": "Satu Vektor, Banyak Makna", "kind": ["2D", "aset nyata"] }
  ],
  "terms": ["Embedding", "One-hot", "Distributional hypothesis", "Co-occurrence matrix", "PMI", "LSA", "word2vec", "Skip-gram", "CBOW", "Negative sampling", "GloVe", "fastText", "Analogi vektor", "PCA", "t-SNE", "UMAP", "Anisotropi", "Hubness", "Polisemi", "Embedding statis", "Lookup table"],
  "fns": ["torch.nn.Embedding", "torch.nn.Embedding.from_pretrained", "gensim.models.Word2Vec", "gensim.models.KeyedVectors.most_similar", "gensim.downloader.load", "sklearn.decomposition.PCA", "sklearn.manifold.TSNE", "umap.UMAP", "numpy.linalg.svd", "torch.utils.tensorboard.SummaryWriter.add_embedding", "torch.nn.functional.logsigmoid"],
  "assets": ["wordvec-en", "wordvec-id"],
  "project": [],
  "videos": ["v-word2vec"]
}
```

**Pertanyaan pemandu.** Bagaimana makna bisa menjadi posisi di ruang, hanya dari statistik teks?

Inilah titik awal yang diminta pemilik kursus: "embedding teks biasa". Modul ini harus membuat pembaca **merasakan** ruang vektor lewat lab 3D dengan vektor kata sungguhan (Inggris dan Indonesia), lalu memahami dari mana vektor itu berasal dan di mana batasnya.

## Tujuan belajar
1. Menjelaskan mengapa one-hot tidak membawa informasi kemiripan dan menyatakan hipotesis distribusional.
2. Membangun embedding dari hitungan: matriks co-occurrence → PPMI → SVD.
3. Menurunkan objective skip-gram dengan negative sampling dan gradiennya, serta menjelaskan CBOW, subsampling kata sering, dan jendela dinamis.
4. Menjelaskan GloVe dan fastText, termasuk mengapa n-gram karakter membantu bahasa berimbuhan seperti Bahasa Indonesia.
5. Menghitung tetangga terdekat dan analogi (3CosAdd, 3CosMul), serta menjelaskan kapan analogi gagal.
6. Memvisualkan embedding dengan PCA, t-SNE, dan UMAP dan menyebut jebakan pembacaannya.
7. Mengukur bias sosial dalam embedding dan menjelaskan asal-usulnya.
8. Menjelaskan batas embedding statis (polisemi) yang memotivasi embedding kontekstual.

## Outline
1. `s-one-hot` One-hot: semua kata sama jauhnya. Kebutuhan akan vektor padat.
2. `s-distribusional` "Kata dikenali dari teman-temannya." Jendela konteks dan matriks co-occurrence.
3. `s-pmi-svd` PMI dan PPMI, lalu SVD (LSA). Embedding pertama tanpa neural network.
4. `s-word2vec` word2vec: CBOW dan skip-gram, softmax penuh yang mahal, negative sampling, hubungan dengan faktorisasi PMI.
5. `s-glove-fasttext` GloVe dan fastText; vektor siap pakai untuk Bahasa Indonesia.
6. `s-geometri` Tetangga cosine, analogi dan paralelogram, arah linear, hubness, anisotropi.
7. `s-visualisasi` PCA (lewat SVD), t-SNE, UMAP; cara membaca dan jebakannya; TensorBoard Embedding Projector.
8. `s-bias` Bias dalam embedding: pengukuran, sumber, dan batas "debiasing".
9. `s-batas-statis` Polisemi dan jalan menuju embedding kontekstual. Dua pola yang terukur di `cc.id.300` (R07): **dominasi**, ketika makna minor hilang dari 10 tetangga teratas ("bisa", "tahu", "bulan"), dan **campuran**, ketika tetangga dari beberapa makna muncul bersama (genting, paku, bandar, salak; dalam bahasa Inggris java, mouse). `nn.Embedding` sebagai tabel yang dilatih.

## Penurunan & hitungan wajib
- PMI dan PPMI pada matriks co-occurrence 5×5 dengan angka.
- Objective SGNS \(\log\sigma(u_o^\top v_c) + \sum_k \log\sigma(-u_k^\top v_c)\) dan gradiennya terhadap \(v_c\), \(u_o\), \(u_k\); satu langkah update dengan angka.
- Biaya softmax penuh \(O(V)\) dibanding negative sampling \(O(k)\).
- PCA sebagai SVD dari data terpusat; varians yang dijelaskan.

## Lab interaktif wajib
- **`lab-embedding-3d` Penjelajah Ruang Embedding** (3D, aset nyata). Ribuan vektor kata sungguhan diproyeksikan ke 3D (pilihan Inggris atau Indonesia). Cari kata, lihat tetangga terdekat yang dihitung di dimensi penuh, sorot kategori, tarik garis analogi. Halaman wajib menyebut bahwa PCA-3D hanya memuat ±9,5% (Inggris) / ±15,9% (Indonesia) varians, jadi jarak di 3D bukan jarak sebenarnya. *Yang harus disadari:* kata yang maknanya dekat berkumpul, padahal model tidak pernah diberi tahu maknanya.
- **`lab-analogi` Aritmetika Kata** (2D, aset nyata). Isi a − b + c; lab menampilkan peringkat kandidat dengan 3CosAdd dan 3CosMul, dengan atau tanpa mengecualikan kata input. Menyertakan contoh yang gagal. *Yang harus disadari:* analogi bekerja untuk relasi yang sering dan konsisten, tidak untuk semuanya.
- **`lab-pmi-svd` Dari Hitungan ke Vektor** (2D). Korpus mini → matriks co-occurrence (slider lebar jendela) → PPMI → SVD → peta 2D, semuanya dihitung langsung di browser. Default peta: PCA dari baris PPMI yang dinormalisasi (kemurnian klaster ±0,69); SVD polos untuk jendela ≥ 2 memberi peta buruk (±0,35) dan ditampilkan sebagai pembanding. *Yang harus disadari:* embedding yang masuk akal bisa didapat tanpa neural network.
- **`lab-word2vec-live` word2vec Belajar di Depan Mata** (2D, training live). Skip-gram dengan negative sampling dilatih di browser pada Bahasa Mini dengan vektor 2 dimensi. Titik kata bergerak; panah tarik (positif) dan tolak (negatif) digambar; kurva loss. *Yang harus disadari:* struktur ruang muncul dari tarik-menarik sederhana yang diulang jutaan kali.
- **`lab-proyeksi` PCA vs t-SNE vs UMAP** (2D, aset nyata). Kumpulan vektor yang sama dengan tiga proyeksi berdampingan; slider perplexity t-SNE. `VEC` tidak punya UMAP, jadi koordinat UMAP (dan t-SNE bila terlalu berat) praterhitung di aset oleh resep R07 (`.work/scratch/riset-M07/py/recipe.py`, langkah 7). *Yang harus disadari:* jarak antar-klaster dan ukuran klaster di t-SNE tidak bisa dibaca apa adanya.
- **`lab-bias-embedding` Bias di Ruang Vektor** (2D, aset nyata). Kata profesi diproyeksikan ke arah gender pada vektor nyata, dengan angka terukur dan catatan etika. *Yang harus disadari:* embedding mewarisi pola dari teks tempat ia dilatih.
- **`lab-polisemi` Satu Vektor, Banyak Makna** (2D, aset nyata). Kata bermakna ganda dengan dua pola: dominasi (makna minor tenggelam) dan campuran (tetangga dari beberapa makna). *Yang harus disadari:* satu vektor per kata tidak cukup; konteks harus ikut menentukan.

## Gambar & diagram wajib
- G1 One-hot vs vektor padat.
- G2 Jendela konteks dan matriks co-occurrence.
- G3 Arsitektur CBOW dan skip-gram.
- G4 Negative sampling: satu pasangan positif, k pasangan negatif.
- G5 Paralelogram analogi.
- G6 PCA sebagai rotasi ke sumbu varians terbesar.
- G7 Masalah "crowding" pada t-SNE.
- G8 Garis waktu embedding dari LSA (1990) sampai embedding kalimat modern.
- Video kandidat `v-word2vec`: tarik-tolak skip-gram membentuk klaster (60–90 detik).

## Kode & fungsi wajib
- Kartu fungsi: `meta.fns`.
- Kode pendamping: `code/pmi_svd.py` (dijalankan), `code/word2vec_sgns_dari_nol.py` (SGNS lengkap; smoke test beberapa detik pada Bahasa Mini), `code/eksplorasi_vektor.py` (tetangga dan analogi pada subset vektor siap pakai, dijalankan di CPU), `code/ekspor_projector.py` (berkas TSV untuk Embedding Projector).

## Aset nyata & tool eksternal
- `wordvec-en` dan `wordvec-id`: subset vektor kata publik (beberapa ribu kata terkurasi) dalam dimensi yang cukup untuk analogi, ditambah koordinat PCA 3D. Lisensi dan atribusi wajib tercantum. Petunjuk pramuka S4 §3c dan §3f: GloVe berlisensi PDDL (bebas); fastText `cc.id.300` berlisensi CC BY-SA 3.0, sehingga artefak turunannya **ikut BY-SA** dan harus ditaruh di folder data terpisah dengan lisensinya sendiri. Berkas `cc.id.300.vec.gz` berukuran ±1,2 GB dan terurut menurut frekuensi: unduh sebagai stream dan berhenti setelah N baris pertama.
- Hasil R07: PCA-100 + int8 mempertahankan akurasi analogi subset ±77–78% (setara GloVe 100d resmi; 64 dimensi turun ke 71%, 32 dimensi ke 54%). Subset wajib memuat **penutupan tetangga** kata demo; tanpa itu "java" kehilangan makna pulaunya dan analogi bias tampil di peringkat 1 padahal di 100 ribu kata ada di peringkat 10. GloVe kini diunduh dari Hugging Face `stanfordnlp/glove` (server Stanford hanya mirror dan sangat lambat). Vektor `cc.id.300` memakai n-gram karakter panjang 5 saja, dan berkas `.vec` tidak memuat vektor n-gram, jadi kemampuan OOV fastText hanya dijelaskan, tidak bisa didemokan dari aset.
- Tool yang didemokan dan ditautkan: TensorBoard Embedding Projector.

## Deliverable riset
1. Penurunan SGNS dan cek gradien numerik; pernyataan hasil Levy & Goldberg (2014) dari sumber primer.
2. Objective GloVe dan skema hashing n-gram fastText, masing-masing dari paper aslinya.
3. **Resep aset**: vektor mana yang dipakai (kandidat: GloVe 6B, fastText `cc.id.300`), lisensi yang dicek di sumber resmi, cara memilih subset (kata tersering + kategori terkurasi + kata untuk demo analogi/bias/polisemi), reduksi dimensi, kuantisasi, ukuran ≤ 1,5 MB per aset, dan teks atribusi.
4. Akurasi analogi dari paper asli beserta kondisinya; daftar analogi yang berhasil dan gagal pada subset yang dipilih (dijalankan).
5. Pengukuran bias pada subset yang dipilih (proyeksi profesi ke arah gender), dan ringkasan temuan Bolukbasi dkk. (2016) serta Caliskan dkk. (2017).
6. Jebakan t-SNE dan UMAP dengan sumber; koordinat proyeksi praterhitung untuk lab bila t-SNE terlalu berat dihitung langsung.
7. Daftar kata polisemi Indonesia dengan tetangga terdekatnya pada `cc.id.300`.
8. Konfigurasi `lab-word2vec-live` yang konvergen dalam beberapa detik (diuji dengan RNG yang sama).

## Paper & sumber kunci
- Harris (1954); Firth (1957); Deerwester dkk. (1990) LSA.
- Mikolov dkk. (2013), dua paper word2vec; Pennington, Socher & Manning (2014) GloVe; Bojanowski dkk. (2017) fastText.
- Levy & Goldberg (2014), word2vec sebagai faktorisasi matriks implisit.
- Bolukbasi dkk. (2016); Caliskan, Bryson & Narayanan (2017).
- van der Maaten & Hinton (2008) t-SNE; McInnes dkk. (2018) UMAP; Wattenberg, Viégas & Johnson (2016), *How to Use t-SNE Effectively*.
- Jurafsky & Martin, SLP3, bab Vector Semantics and Embeddings.

## Miskonsepsi wajib dibahas
- "Setiap sumbu embedding punya arti."
- "Jarak antar-klaster di t-SNE menunjukkan seberapa berbeda maknanya."
- "king − man + woman = queen selalu berhasil."
- "Embedding menangkap makna sebenarnya." Ia menangkap statistik pemakaian, termasuk biasnya.
- "LLM modern memakai word2vec." LLM melatih tabel embedding sendiri dan mengontekstualkannya di setiap layer.

## Batas cakupan
- Embedding kontekstual, embedding kalimat, dan vector database: M28. Tabel embedding di dalam Transformer dan weight tying: M12–M13.
- Informasi posisi: M11. Embedding gambar–teks: M34.
