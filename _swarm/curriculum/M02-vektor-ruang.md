# M02 — Matematika Vektor: Dot Product, Matriks & Ruang Berdimensi Tinggi

```json
{
  "code": "M02",
  "slug": "vektor-ruang",
  "title": "Matematika Vektor: Dot Product, Matriks & Ruang Berdimensi Tinggi",
  "short": "Vektor & ruang berdimensi tinggi",
  "part": "p1",
  "level": "Dasar",
  "minutes": 150,
  "prereq": ["M00"],
  "wave": 1,
  "scope": "Vektor, dot product, cosine, matriks sebagai transformasi, shape tensor, broadcasting, einsum, SVD dan low-rank, serta geometri dimensi tinggi. Bahasa matematika minimum untuk seluruh kursus.",
  "anchors": ["s-vektor", "s-dot-cosine", "s-matriks", "s-shape", "s-svd", "s-dimensi-tinggi"],
  "labs": [
    { "id": "lab-vektor-3d", "title": "Panah di Ruang 3D", "kind": ["3D"] },
    { "id": "lab-dot-cosine", "title": "Dot vs Cosine vs Euclidean", "kind": ["2D"] },
    { "id": "lab-matriks-transformasi", "title": "Matriks Mengubah Ruang", "kind": ["3D"] },
    { "id": "lab-shape-einsum", "title": "Shape & Einsum Calculator", "kind": ["2D", "kalkulator"] },
    { "id": "lab-svd-lowrank", "title": "SVD & Aproksimasi Rank-k", "kind": ["2D"] },
    { "id": "lab-dimensi-tinggi", "title": "Hampir Ortogonal di Dimensi Tinggi", "kind": ["2D", "simulasi"] }
  ],
  "terms": ["Vektor", "Skalar", "Dot product", "Norma", "Cosine similarity", "Proyeksi vektor", "Matriks", "Transpose", "Rank", "Tensor", "Shape", "Broadcasting", "Einsum", "Basis", "Ortogonal", "SVD", "Low-rank approximation", "Kutukan dimensi"],
  "fns": ["torch.tensor", "torch.dot", "torch.matmul", "torch.einsum", "torch.linalg.norm", "torch.nn.functional.cosine_similarity", "torch.nn.functional.normalize", "torch.linalg.svd", "torch.Tensor.reshape", "torch.Tensor.permute", "torch.broadcast_shapes", "einops.rearrange", "torch.arange", "torch.Tensor.view", "torch.Tensor.transpose", "torch.Tensor.mean", "torch.allclose", "torch.equal", "torch.diag", "torch.linalg.svdvals", "numpy.random.default_rng", "numpy.triu_indices", "sklearn.random_projection.johnson_lindenstrauss_min_dim"],
  "assets": [],
  "project": [],
  "videos": ["v-dot-product"]
}
```

**Pertanyaan pemandu.** Mengapa sebuah kata bisa diwakili oleh panah, dan apa tepatnya arti "dua panah mirip"?

Modul ini memberi pembaca alat hitung yang dipakai di setiap modul berikutnya. Pembaca pemula sering tersandung bukan di konsep attention, tetapi di `shape` dan `einsum`. Karena itu modul ini mengikat setiap rumus ke operasi tensor yang nyata dan menunjukkan di mana operasi itu muncul di dalam LLM.

## Tujuan belajar
1. Membaca vektor sebagai daftar angka sekaligus panah, lalu menghitung penjumlahan, skala, norma L1/L2, dan normalisasi.
2. Menghitung dot product dengan dua cara (aljabar dan geometri), menurunkan cosine similarity dan proyeksi, serta menjelaskan kapan peringkat menurut dot, cosine, dan jarak Euclidean berbeda.
3. Membaca matriks sebagai transformasi linear, perkalian matriks sebagai komposisi, dan menentukan shape hasil tanpa menjalankan kode.
4. Menelusuri shape tensor `(batch, sekuens, dimensi)`, aturan broadcasting, `reshape` vs `permute`, dan menulis operasi dengan `einsum`.
5. Menjelaskan basis, ortogonalitas, rank, dan SVD sebagai "putar, regangkan, putar"; menghitung aproksimasi rank-k dan penghematan parameternya.
6. Menjelaskan dengan angka mengapa vektor acak berdimensi tinggi hampir ortogonal dan apa akibatnya bagi embedding.

## Outline
1. `s-vektor` Vektor: daftar angka dan panah. Operasi dasar, norma, normalisasi.
2. `s-dot-cosine` Dot product, sudut, cosine similarity, proyeksi. Tiga ukuran kemiripan dan kapan masing-masing dipakai di LLM (logit = dot; retrieval = cosine).
3. `s-matriks` Matriks sebagai transformasi: rotasi, skala, geser (shear), proyeksi. Translasi bukan transformasi linear karena titik asal ikut pindah; di neural network itu peran bias (M04). Komposisi, determinan sebagai perubahan volume, rank turun berarti ruang menjadi gepeng.
4. `s-shape` Tensor dan shape. Konvensi `(B, T, d)`, broadcasting, `reshape`/`view`/`permute`, `einsum`. Latihan menelusuri `(B,T,d) @ (d,V)`.
5. `s-svd` Basis, ortogonalitas, eigen secara intuisi, SVD, low-rank. Jembatan ke PCA (M07) dan LoRA (M23).
6. `s-dimensi-tinggi` Geometri dimensi tinggi: konsentrasi norma, hampir ortogonal, kutukan dimensi. Jembatan ke superposition (M42).

## Penurunan & hitungan wajib
- \(a \cdot b = \lVert a\rVert \lVert b\rVert \cos\theta\) dari hukum cosinus, dengan contoh angka 2D dan 3D.
- Proyeksi \(a\) ke \(b\) dan dekomposisi \(a\) menjadi komponen sejajar dan tegak lurus.
- Shape perkalian matriks dan jumlah operasi kali-tambah \(m \cdot n \cdot k\).
- Aproksimasi rank-k: jumlah angka \(k(m+n)\) dibanding \(mn\); error Frobenius = akar jumlah kuadrat singular value yang dibuang (teorema Eckart–Young, pernyataan saja).
- Cosine dua vektor acak Gaussian (arah seragam) di dimensi \(d\): rata-rata 0, varians **tepat** \(1/d\) untuk semua d, jadi simpangan baku tepat \(1/\sqrt{d}\). Yang hanya aproksimasi adalah bentuk lonceng Gaussian-nya: d = 2 berbentuk U, d = 3 seragam di [−1, 1], d besar lonceng sempit. Tabel untuk d = 2, 3, 10, 100, 768, 4096 dari simulasi.

## Lab interaktif wajib
- **`lab-vektor-3d` Panah di Ruang 3D** (3D). Dua atau tiga panah yang ujungnya bisa diseret. Menampilkan jumlah, selisih, norma, sudut, dot product, dan bayangan proyeksi secara langsung. *Yang harus disadari:* dot product besar berarti searah dan panjang, bukan hanya searah.
- **`lab-dot-cosine` Dot vs Cosine vs Euclidean** (2D). Satu vektor query dan delapan kandidat. Tiga daftar peringkat berdampingan. Slider panjang salah satu kandidat. *Yang harus disadari:* memperpanjang vektor mengubah peringkat dot dan Euclidean, tetapi tidak cosine; setelah normalisasi ketiganya setuju.
- **`lab-matriks-transformasi` Matriks Mengubah Ruang** (3D). Grid dan sekumpulan titik ditransformasi oleh matriks 3×3 yang bisa diedit, dengan slider interpolasi dari identitas. Preset rotasi, skala, geser (shear), proyeksi rank-2. Mode komposisi dua matriks (urutan bisa ditukar). *Yang harus disadari:* AB ≠ BA, dan rank turun membuat informasi hilang secara permanen.
- **`lab-shape-einsum` Shape & Einsum Calculator** (2D, kalkulator). Pilih operasi (`@`, penjumlahan dengan broadcasting, string `einsum`) dan isi shape. Lab memeriksa kecocokan, menampilkan shape hasil, menandai sumbu yang dijumlahkan, dan menjelaskan pesan error bila tidak cocok. Preset dari LLM: proyeksi logit, skor attention `bhtd,bhsd->bhts`, pemecahan head.
- **`lab-svd-lowrank` SVD & Aproksimasi Rank-k** (2D). Matriks kecil dan gambar grayscale kecil. Grafik singular value, slider k, rekonstruksi, error Frobenius, jumlah angka tersimpan. *Yang harus disadari:* sebagian kecil arah sering memuat sebagian besar isi matriks.
- **`lab-dimensi-tinggi` Hampir Ortogonal di Dimensi Tinggi** (2D, simulasi). Slider d dari 2 sampai 4096 dan jumlah vektor N. Histogram cosine antar pasangan dan histogram norma. Readout: simpangan baku terukur dibanding \(1/\sqrt{d}\), dan jumlah pasangan dengan |cos| di bawah ambang. Anggaran hitung di browser: \(N \cdot d \le 4\cdot10^6\) dan paling banyak ±50.000 pasangan sampel; hasil Python untuk N = 2.000 ditampilkan sebagai tabel pembanding (semua pasangan N = 2.000, d = 4096 butuh ±8,2·10⁹ kali-tambah, terlalu berat untuk interaksi). *Yang harus disadari:* di 768 dimensi ada ruang untuk jauh lebih banyak arah "hampir tegak lurus" daripada jumlah dimensinya.

## Gambar & diagram wajib
- G1 Vektor sebagai daftar angka dan sebagai panah (dua panel yang sama isinya).
- G2 Dot product secara geometri: proyeksi dan sudut.
- G3 Perkalian matriks: baris kali kolom, dengan shape di tiap sisi.
- G4 Aturan broadcasting: tiga contoh, satu yang gagal.
- G5 SVD sebagai putar, regangkan, putar.
- G6 "Di mana operasi ini muncul di LLM": peta anatomi kursus dengan label dot product (attention, logit), matmul (setiap layer linear), SVD (LoRA).
- Video kandidat `v-dot-product`: dot product dari aljabar ke geometri sampai menjadi skor attention (60–90 detik).

## Kode & fungsi wajib
- Kartu fungsi: semua di `meta.fns`. Untuk `torch.matmul` jelaskan aturan batch; untuk `reshape` vs `permute` tunjukkan kasus yang diam-diam mengacak data.
- Kode pendamping `code/vektor_dasar.py` (dijalankan penuh di CPU): semua contoh angka modul, simulasi cosine acak. `code/shape_drill.py`: sepuluh soal shape dengan jawaban yang dicek `assert`.

## Deliverable riset
1. Semua penurunan di atas, masing-masing dengan contoh angka yang dihitung NumPy dan dicatat sebagai vektor uji untuk selftest lab (minimal 4 vektor uji per lab).
2. Aturan broadcasting persis menurut dokumentasi PyTorch/NumPy dan semantik `einsum` (indeks berulang, indeks keluaran), dengan lima contoh dari LLM.
3. Hasil simulasi cosine acak dan konsentrasi norma (N = 2.000 vektor) untuk enam nilai d, plus pernyataan lemma Johnson–Lindenstrauss dan sumbernya.
4. Signature fungsi di `meta.fns` dari introspeksi versi terpasang, termasuk jebakan (`torch.dot` hanya 1D, `cosine_similarity` dan `eps`, `torch.linalg.svd` dan `full_matrices`, `F.normalize` dengan default `dim=1` yang menormalkan sumbu salah pada tensor `(B,T,d)` tanpa error, `torch.linalg.norm` tanpa `dim` yang memberi satu skalar untuk seluruh tensor).
5. Resep data lab: titik, matriks preset, dan gambar grayscale kecil yang dibangkitkan dari rumus (tanpa berkas luar).
6. Video: seri "Essence of linear algebra" (3Blue1Brown) dan sumber lain yang lolos verifikasi.

## Paper & sumber kunci
- Deisenroth, Faisal & Ong, *Mathematics for Machine Learning* (2020), bab 2–4.
- 3Blue1Brown, seri *Essence of linear algebra*.
- Vershynin, *High-Dimensional Probability*, untuk konsentrasi norma (tingkat lanjut). Edisi pertama 2018 (bab 3); edisi kedua terbit 2026 menurut halaman buku penulis, penomoran babnya belum dicek.
- Johnson & Lindenstrauss (1984) untuk lemma JL; Eckart & Young (1936) untuk aproksimasi low-rank.
- Dokumentasi PyTorch: broadcasting semantics, `torch.einsum`.

## Miskonsepsi wajib dibahas
- "Cosine similarity sama dengan dot product." Sama hanya bila kedua vektor dinormalisasi.
- "Ruang 768 dimensi itu seperti 3D, hanya lebih besar." Intuisi jarak dan sudut berubah total.
- "Perkalian matriks bisa ditukar urutannya."
- "`reshape` dan `permute` sama saja selama jumlah elemennya cocok."
- "Tiap sumbu embedding punya makna sendiri." Yang bermakna adalah arah, bukan sumbu.

## Batas cakupan
- Probabilitas dan softmax: M03. Layer linear dan aktivasi: M04. Turunan dan gradien: M05.
- PCA, t-SNE, dan UMAP untuk embedding: M07. LoRA: M23. Superposition: M42.
