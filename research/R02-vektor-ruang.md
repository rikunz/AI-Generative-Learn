# R02 — Matematika Vektor: Dot Product, Matriks & Ruang Berdimensi Tinggi
> Riset swarm • Tanggal: 2026-12-24 • Modul: modules/m02-vektor-ruang/ • Status: final

## 0. Ringkasan untuk builder

1. **Peran modul.** Ini "bahasa hitung" seluruh kursus. Setiap rumus diikat ke (a) contoh angka yang bisa dihitung tangan, (b) operasi tensor PyTorch yang nyata, (c) tempatnya di LLM: logit = dot product, skor attention = dot product berskala, setiap layer linear = perkalian matriks, LoRA = low-rank. Versi terpasang di venv (introspeksi 2026-12-24): Python 3.12.10, torch 2.16.0+cpu, numpy 2.5.5, einops 0.8.2, scikit-learn 1.10.0.
2. **Aha 1 — dot product = panjang × panjang × keselarasan.** \(a\cdot b=\sum_i a_ib_i=\lVert a\rVert\lVert b\rVert\cos\theta\). Untuk \(a=(1,2,2)\): \(b=(0{,}5;1;1)\) (searah, pendek) memberi dot 4,5, sedangkan \(b=(6,-3,6)\) (miring 63,6°, panjang) memberi dot 12. Dot besar tidak berarti "paling searah".
3. **Aha 2 — tiga ukuran kemiripan, tiga juara.** Query \(q=(3,1)\), delapan kandidat (dataset §7): juara dot = B \((6;2{,}5)\), juara cosine = A \((1{,}5;0{,}5)\), juara jarak Euclidean = C \((2{,}8;1{,}4)\). Setelah semua vektor dinormalisasi, ketiga peringkat identik karena \(\lVert x-y\rVert^2=2-2\cos\theta\).
4. **Aha 3 — matriks memindahkan seluruh ruang.** Kolom ke-\(j\) = ke mana \(e_j\) pergi. \(AB\neq BA\): dengan \(A\) = rotasi 90° dan \(B\) = geser (shear), \(AB\) (geser dulu, lalu rotasi; baca dari kanan) mengirim \(e_2\) ke \((-1,1,0)\), sedangkan \(BA\) (rotasi dulu, lalu geser) mengirimnya ke \((-1,0,0)\). Rank turun = ruang gepeng: proyeksi ke bidang \(x+y+z=0\) mengirim \((1,1,1)\) dan \((2,2,2)\) ke titik yang sama \((0,0,0)\); determinan 0, informasi hilang permanen.
5. **Aha 4 — shape adalah tempat pemula jatuh.** Kebiasaan yang diajarkan: tulis shape di samping setiap baris. \((B,T,d)\,@\,(d,V)\to(B,T,V)\). Biaya kali-tambah perkalian \((m\times n)(n\times k)\) = \(m\cdot n\cdot k\). GPT-2 small (d = 768, V = 50.257; config resmi dicek) butuh 38.597.376 kali-tambah per token hanya untuk logit.
6. **Jebakan terbesar: `reshape`/`view` vs `permute`.** `x.view(B,h,T,dh)` punya shape yang sama dengan `x.view(B,T,h,dh).transpose(1,2)`, tanpa error, tetapi diam-diam mencampur token dan head (contoh angka `arange(12)` di §2.4).
7. **Broadcasting** (dokumen resmi PyTorch 2.16): bandingkan ukuran dari sumbu paling kanan; harus sama, salah satunya 1, atau salah satunya tidak ada; ukuran hasil = maksimum. Operasi in-place tidak boleh mengubah shape tensornya. Jebakan `keepdim` bisa lolos tanpa error (B = 1 dan T = d) dan memberi hasil salah.
8. **einsum**: label yang tidak muncul di keluaran dijumlahkan; `->` menetapkan keluaran; tanpa `->`, label yang muncul sekali diurutkan alfabetis (jebakan: `einsum('ba', X)` = transpose). Biaya = hasil kali ukuran semua label berbeda.
9. **SVD = putar, regangkan, putar.** Teorema Eckart–Young (1936): aproksimasi rank-k terbaik (norma Frobenius) didapat dengan membuang singular value terkecil; error = \(\sqrt{\sum_{i>k}\sigma_i^2}\). Gambar "rumah" 64×64 dari rumus: rank 24, k = 2 menangkap 94,5 % energi, k = 8 menangkap 99,4 % dengan 1.024 angka (25 % dari 4.096).
10. **Aha 5 — hampir ortogonal di dimensi tinggi.** Cosine dua vektor Gaussian acak: rata-rata 0, simpangan baku persis \(1/\sqrt d\) (simulasi N = 2.000: rasio terukur/teori 0,9997–1,0005 untuk d = 2…4096). Di d = 768, **2.000 vektor acak (lebih banyak dari 768) seluruhnya berpasangan dengan |cos| ≤ 0,180** (sudut ≥ 79,6°); 99,46 % pasangan punya |cos| < 0,1.
11. **Konsentrasi norma dan jarak.** \(\lVert x\rVert\approx\sqrt d\) dengan simpangan baku ±0,707 yang tidak ikut tumbuh. Rasio jarak terjauh/terdekat dari satu titik ke 1.999 titik lain: 158,5 di d = 2, tetapi 1,16 di d = 768.
12. **Bentuk distribusi cosine acak berubah total:** d = 2 berbentuk U (arcsine), d = 3 seragam di [−1, 1], d besar lonceng sempit. Lab bisa menumpuk kurva eksak \(f(c)\propto(1-c^2)^{(d-3)/2}\) di atas histogram.
13. **Miskonsepsi "tiap sumbu embedding bermakna".** Rotasi ortogonal mempertahankan semua dot product (dicek numerik, selisih maksimum 4,4·10⁻¹⁶). Elhage dkk. (2021): residual stream, key, query, value **tidak** punya privileged basis; yang punya hanya token, pola attention, dan aktivasi MLP.
14. **Jebakan kartu fungsi (torch 2.16.0):** `torch.dot` hanya 1D dan dtype harus sama; `F.cosine_similarity` default `dim=1` (IndexError pada tensor 1D) dan `eps=1e-8` dipakai per norma; `F.normalize` default `dim=1`, pada tensor \((B,T,d)\) ini menormalkan sepanjang T **tanpa error**; `torch.linalg.svd` default `full_matrices=True` dan mengembalikan `Vh` (bukan `V`); `torch.linalg.norm` tanpa `dim` meratakan tensor lalu menghitung norma 2.
15. **Lab paling bernilai:** `lab-dot-cosine` (tiga peringkat berdampingan) dan `lab-dimensi-tinggi` (histogram cosine yang menyempit). Keduanya murah di JavaScript. Semua vektor uji di §7 dan di sidecar `research/data/R02-vektor-ruang.json`.
16. **Semua data lab dibangkitkan dari rumus**, tanpa berkas luar: titik, matriks preset, gambar rumah 64×64 (resep piksel bilangan bulat), dan RNG mulberry32 + Box–Muller yang paritas JS↔Python-nya sudah teruji di kursus AI Image (`IMG.rng` ↔ `vai_rng.py`); vektor uji paritas ada di §7.
17. **Alat browser yang sudah ada:** `IMG.la` (diadaptasi dari AI Image) memuat `svd` (one-sided Jacobi, efisien sampai ±192×192), `lowRank`, `eigSym`, `det`, `mul`, `mv`, `dot`, `norm`, `T`. Cukup untuk lab SVD 64×64 dan lab matriks 3×3. `V3.arrows` (FOUNDATION-SPEC §3.3) untuk dua lab 3D.
18. **Video terverifikasi** (§12): 3Blue1Brown *Essence of linear algebra* bab 3, 4, 9; Steve Brunton *SVD: Overview*; 3Blue1Brown *How might LLMs store facts* (chapter "Superposition" 17:04) dan *Transformers, the tech behind LLMs* (chapter "Word embeddings" 12:27, "Unembedding" 20:22).

## 1. Urutan pengajaran yang direkomendasikan

Peta anatomi di atas halaman: sorot **embedding** (vektor), **setiap layer linear** (perkalian matriks), dan **logit** (dot product). Total ±150 menit.

| # | Anchor | Judul bagian | Menit | Isi inti | Lab / gambar |
|---|---|---|---|---|---|
| 0 | (pembuka, tanpa anchor baru) | Pertanyaan pemandu | 5 | "Mengapa kata bisa jadi panah, dan apa arti 'dua panah mirip'?" Versi mini G6 sebagai peta. Kotak notasi (lihat bawah). | G6 mini |
| 1 | `s-vektor` | Vektor: daftar angka dan panah | 15 | daftar ↔ panah, jumlah, skala, selisih, norma L1/L2/L∞, normalisasi, vektor satuan | G1, `lab-vektor-3d` (mode jumlah/norma) |
| 2 | `s-dot-cosine` | Dot product, sudut, cosine, proyeksi | 30 | definisi aljabar, penurunan dari hukum cosinus, cosine similarity, proyeksi dan dekomposisi, tiga ukuran kemiripan, di mana dipakai di LLM | G2, `lab-vektor-3d` (mode dot/proyeksi), `lab-dot-cosine` |
| 3 | `s-matriks` | Matriks sebagai transformasi | 25 | kolom = bayangan basis, rotasi/skala/geser(shear)/proyeksi/refleksi, dua cara membaca \(Ax\), komposisi, \(AB\neq BA\), determinan, rank, biaya \(mnk\) | G3, `lab-matriks-transformasi` |
| 4 | `s-shape` | Tensor dan shape | 35 | konvensi \((B,T,d)\), aturan `matmul`, broadcasting, `reshape`/`view`/`permute`/`contiguous`, `einsum`, `einops.rearrange`, latihan \((B,T,d)@(d,V)\) | G4, `lab-shape-einsum` |
| 5 | `s-svd` | Basis, ortogonalitas, eigen, SVD, low-rank | 25 | basis dan koordinat, ortonormal, rotasi menjaga dot product, eigen secara intuisi, SVD, Eckart–Young, penghematan \(k(m+n)\), jembatan ke PCA (M07), LoRA (M23) | G5, `lab-svd-lowrank` |
| 6 | `s-dimensi-tinggi` | Geometri dimensi tinggi | 20 | konsentrasi norma, hampir ortogonal, distribusi cosine acak, konsentrasi jarak, volume bola, kutukan dimensi, lemma Johnson–Lindenstrauss, jembatan ke superposition (M42) | `lab-dimensi-tinggi` |
| 7 | (penutup) | Di mana semua ini muncul di LLM | 10 | G6 penuh, ringkasan, kuis, kode pendamping, video | G6 |

Alasan urutan:
- `s-dot-cosine` sengaja paling panjang: ia memberi "aha" pertama dan dipakai ulang di M07, M10, M28.
- `s-shape` diletakkan setelah matriks karena aturan batch `matmul` adalah perluasan perkalian matriks, dan sebelum SVD karena lab SVD memakai `torch.linalg.svd` yang mengembalikan tiga tensor dengan shape berbeda.
- `s-dimensi-tinggi` terakhir karena butuh norma, cosine, dan matriks acak sekaligus.

**Kotak notasi (tambahan yang disarankan, di bagian pembuka).** Vektor huruf kecil tebal \(\mathbf a\), matriks huruf besar \(A\), skalar huruf miring. Di buku matematika vektor ditulis sebagai **kolom** dan transformasi ditulis \(y=Ax\). Di PyTorch vektor disimpan sebagai **baris** (sumbu terakhir), sehingga rumus yang sama ditulis `y = x @ A.T`. Rincian layer linear (`nn.Linear` menyimpan bobot berbentuk `(out, in)`) milik M04; cukup satu kalimat dan tautan.

## 2. Penjelasan konsep inti

### 2.1 Vektor: daftar angka dan panah (`s-vektor`)

**Intuisi.** Vektor adalah daftar angka berurutan. Daftar dua atau tiga angka bisa digambar sebagai panah dari titik asal ke titik \((x,y)\) atau \((x,y,z)\). Dua cara pandang itu isinya sama (G1). Di LLM tiap token diwakili daftar berisi puluhan sampai ribuan angka: 64 angka di model 260 ribu parameter (FACTS §3), 768 di GPT-2 small, 4.096 di Qwen3-8B (`config.json` resmi dicek 2026-12-24). Kita tidak bisa menggambarnya, tetapi aturan hitungnya persis sama dengan panah 2D.

**Definisi.** \(\mathbf v\in\mathbb R^d\) adalah \((v_1,\dots,v_d)\). Skalar adalah satu bilangan.
- Penjumlahan per komponen: \(\mathbf a+\mathbf b=(a_1+b_1,\dots,a_d+b_d)\). Geometri: ujung ke pangkal (atau jajaran genjang).
- Perkalian skalar: \(c\mathbf v=(cv_1,\dots,cv_d)\). Geometri: panah diregangkan; \(c<0\) membalik arah.
- Selisih \(\mathbf a-\mathbf b\): panah dari ujung \(\mathbf b\) ke ujung \(\mathbf a\). Ini yang dipakai jarak Euclidean.

**Norma (panjang).**
$$\lVert \mathbf v\rVert_2=\sqrt{\textstyle\sum_i v_i^2},\qquad \lVert \mathbf v\rVert_1=\textstyle\sum_i |v_i|,\qquad \lVert \mathbf v\rVert_\infty=\max_i |v_i|$$
Penurunan norma L2 di 3D: Pythagoras dua kali. Diagonal alas \(\sqrt{x^2+y^2}\), lalu diagonal ruang \(\sqrt{(\sqrt{x^2+y^2})^2+z^2}=\sqrt{x^2+y^2+z^2}\). Rumus yang sama berlaku untuk d berapa pun.

**Normalisasi.** \(\hat{\mathbf v}=\mathbf v/\lVert\mathbf v\rVert_2\) punya panjang 1 dan arah yang sama. Vektor nol tidak bisa dinormalisasi (PyTorch memakai `eps`, lihat §4).

**Contoh angka (dihitung NumPy, sidecar `contoh_angka`).**
- \(\mathbf v=(3,4)\): L2 = 5, L1 = 7, L∞ = 4, \(\hat{\mathbf v}=(0{,}6;\,0{,}8)\).
- \(\mathbf a=(1,2,2)\), \(\mathbf b=(2,-1,2)\): \(\lVert\mathbf a\rVert=\lVert\mathbf b\rVert=3\); \(\mathbf a+\mathbf b=(3,1,4)\) dengan panjang \(\sqrt{26}=5{,}099\) (lebih kecil dari 3 + 3 = 6: ketaksamaan segitiga); \(\mathbf a-\mathbf b=(-1,3,0)\); \(\lVert\mathbf a\rVert_1=5\), \(\lVert\mathbf a\rVert_\infty=2\).

**Catatan jembatan (satu kalimat masing-masing).**
- Banyak model embedding kalimat bisa mengeluarkan vektor yang sudah dinormalisasi; di sentence-transformers 6.3.0 itu argumen `normalize_embeddings` (default `False`) pada `SentenceTransformer.encode` (introspeksi). Rincian di M28.
- RMSNorm (M12) membagi vektor dengan \(\mathrm{RMS}(x)=\lVert x\rVert/\sqrt d\), sehingga hasilnya (sebelum dikali gain) punya norma \(\sqrt d\), bukan 1. Ini aljabar langsung dari definisinya; lihat juga konsentrasi norma di §2.6.

**Miskonsepsi.** "Vektor = panah 2D/3D." Panah hanya gambar untuk d ≤ 3; di LLM yang penting aturannya.

### 2.2 Dot product, sudut, cosine, proyeksi (`s-dot-cosine`)

**Definisi aljabar.** \(\mathbf a\cdot\mathbf b=\sum_{i=1}^d a_ib_i\). Sifat: komutatif, distributif, \(\mathbf a\cdot\mathbf a=\lVert\mathbf a\rVert^2\).
- 2D: \((2,1)\cdot(1,3)=2+3=5\).
- 3D: \((1,2,2)\cdot(2,-1,2)=2-2+4=4\).

**Penurunan bentuk geometri dari hukum cosinus (wajib).** Ambil segitiga dengan sisi \(\mathbf a\), \(\mathbf b\), dan \(\mathbf a-\mathbf b\); \(\theta\) sudut antara \(\mathbf a\) dan \(\mathbf b\).
1. Hukum cosinus: \(\lVert\mathbf a-\mathbf b\rVert^2=\lVert\mathbf a\rVert^2+\lVert\mathbf b\rVert^2-2\lVert\mathbf a\rVert\lVert\mathbf b\rVert\cos\theta\).
2. Uraikan ruas kiri secara aljabar: \(\lVert\mathbf a-\mathbf b\rVert^2=(\mathbf a-\mathbf b)\cdot(\mathbf a-\mathbf b)=\mathbf a\cdot\mathbf a-2\,\mathbf a\cdot\mathbf b+\mathbf b\cdot\mathbf b\).
3. Samakan kedua ruas; \(\lVert\mathbf a\rVert^2\) dan \(\lVert\mathbf b\rVert^2\) saling hapus:
$$\mathbf a\cdot\mathbf b=\lVert\mathbf a\rVert\,\lVert\mathbf b\rVert\cos\theta$$

Cek angka 2D: \(\lVert\mathbf a-\mathbf b\rVert^2=\lVert(1,-2)\rVert^2=5\). Ruas kanan: \(5+10-2\sqrt5\sqrt{10}\cdot\tfrac{5}{\sqrt{50}}=15-10=5\). Maka \(\cos\theta=5/\sqrt{50}=0{,}7071\), \(\theta=45°\).
Cek angka 3D: \(\lVert(-1,3,0)\rVert^2=10\); \(9+9-2\cdot3\cdot3\cdot\tfrac49=18-8=10\). \(\cos\theta=4/9=0{,}4444\), \(\theta=63{,}61°\).

**Cosine similarity.** \(\cos(\mathbf a,\mathbf b)=\dfrac{\mathbf a\cdot\mathbf b}{\lVert\mathbf a\rVert\lVert\mathbf b\rVert}=\hat{\mathbf a}\cdot\hat{\mathbf b}\in[-1,1]\). Nilai 1 = searah, 0 = tegak lurus, −1 = berlawanan. Panjang tidak berpengaruh.

**Proyeksi dan dekomposisi (wajib).** Cari \(t\) sehingga sisa \(\mathbf a-t\mathbf b\) tegak lurus \(\mathbf b\):
$$(\mathbf a-t\mathbf b)\cdot\mathbf b=0\;\Rightarrow\;t=\frac{\mathbf a\cdot\mathbf b}{\mathbf b\cdot\mathbf b},\qquad \mathrm{proj}_{\mathbf b}\mathbf a=\frac{\mathbf a\cdot\mathbf b}{\lVert\mathbf b\rVert^2}\,\mathbf b,\qquad \mathbf a_\perp=\mathbf a-\mathrm{proj}_{\mathbf b}\mathbf a$$
Proyeksi skalar (panjang bayangan bertanda) = \(\mathbf a\cdot\hat{\mathbf b}=\mathbf a\cdot\mathbf b/\lVert\mathbf b\rVert\).
- 2D: \(t=5/10\), \(\mathrm{proj}=(0{,}5;\,1{,}5)\), \(\mathbf a_\perp=(1{,}5;\,-0{,}5)\), cek \(\mathbf a_\perp\cdot\mathbf b=1{,}5-1{,}5=0\). Proyeksi skalar \(5/\sqrt{10}=1{,}5811\).
- 3D: \(t=4/9\), \(\mathrm{proj}=(0{,}889;\,-0{,}444;\,0{,}889)\), \(\mathbf a_\perp=(0{,}111;\,2{,}444;\,1{,}111)\), \(\mathbf a_\perp\cdot\mathbf b=0\).
Jadi dot product = (proyeksi skalar \(\mathbf a\) pada arah \(\mathbf b\)) × \(\lVert\mathbf b\rVert\). Itulah gambar G2.

**Dot besar = searah DAN panjang.** \(\mathbf a=(1,2,2)\):

| b | dot | cos | catatan |
|---|---|---|---|
| (0,5; 1; 1) | 4,5 | 1 | searah, panjang 1,5 |
| (6; −3; 6) | 12 | 0,444 | miring 63,6°, panjang 9 |
| (2; 1; −2) | 0 | 0 | tegak lurus |
| (−1; −2; −2) | −9 | −1 | berlawanan |

**Tiga ukuran kemiripan dan kapan peringkatnya berbeda.** Uraikan jarak:
$$\lVert\mathbf q-\mathbf c\rVert^2=\lVert\mathbf q\rVert^2+\lVert\mathbf c\rVert^2-2\,\mathbf q\cdot\mathbf c$$
- \(\lVert\mathbf q\rVert\) sama untuk semua kandidat, jadi peringkat Euclidean bergantung pada \(\lVert\mathbf c\rVert^2-2\,\mathbf q\cdot\mathbf c\). Ia sama dengan peringkat dot **hanya bila semua kandidat sama panjang**.
- Bila semua vektor dinormalisasi: \(\lVert\hat{\mathbf q}-\hat{\mathbf c}\rVert^2=2-2\cos\theta\). Jarak naik tepat saat cosine turun, dan dot = cosine. **Ketiganya setuju.**

Dataset lab (q = (3, 1); sidecar `lab_dot_cosine`):

| id | c | dot | cos | Euclid |
|---|---|---|---|---|
| A | (1,5; 0,5) | 5 | 1,000000 | 1,581139 |
| B | (6; 2,5) | 20,5 | 0,997334 | 3,354102 |
| C | (2,8; 1,4) | 9,8 | 0,989949 | 0,447214 |
| D | (4; 4) | 16 | 0,894427 | 3,162278 |
| E | (−1; 3) | 0 | 0 | 4,472136 |
| F | (0,5; −0,5) | 1 | 0,447214 | 2,915476 |
| G | (−3; −1) | −10 | −1 | 6,324555 |
| H | (1; 2,5) | 5,5 | 0,645942 | 2,5 |

Peringkat: dot B, D, C, H, A, F, E, G · cosine A, B, C, D, H, F, E, G · Euclid C, A, H, F, D, B, E, G.

**Di mana dipakai di LLM.**
- **Logit = dot product.** Skor token \(v\) = \(\mathbf h\cdot\mathbf w_v\), dengan \(\mathbf h\) vektor terakhir residual stream dan \(\mathbf w_v\) kolom ke-\(v\) matriks unembedding \(W_U\in\mathbb R^{d\times V}\). Yang dipakai dot, bukan cosine: panjang \(\mathbf h\) ikut menentukan seberapa tajam distribusi (softmax dan temperature: M03; unembedding: M12).
- **Skor attention = dot product berskala.** \(\mathbf q\cdot\mathbf k/\sqrt{d_k}\). Vaswani dkk. (2017) §3.2.1 dan catatan kaki 4: bila komponen \(\mathbf q\) dan \(\mathbf k\) independen dengan rata-rata 0 dan varians 1, maka \(\mathbf q\cdot\mathbf k\) punya rata-rata 0 dan varians \(d_k\). Cek simulasi (20.000 pasang): varians 8,05 (d_k = 8), 63,8 (64), 517,3 (512); setelah dibagi \(\sqrt{d_k}\) simpangan bakunya 1,003 / 0,998 / 1,005. Rincian di M10.
- **Retrieval = cosine** (atau dot dari vektor ternormalisasi). Rincian di M28.
- **Tren 2025:** beberapa model terbuka menormalkan q dan k sebelum dot product (QK-norm), sehingga besarnya skor attention terkendali dan perilakunya mendekati cosine berskala. Gemma 3 (laporan teknis, 25 Mar 2025) mengganti soft-capping Gemma 2 dengan QK-norm; Qwen3 (laporan teknis, 14 Mei 2025) menghapus QKV-bias Qwen2 dan memperkenalkan QK-Norm. Rincian M12/M17.

**Miskonsepsi.** (1) "Cosine = dot product": sama hanya bila kedua vektor dinormalisasi. (2) "Dot terbesar = paling mirip": hanya bila panjang semua kandidat sama. (3) "cos = 0 berarti tidak berhubungan": artinya tegak lurus; di dimensi tinggi pasangan acak memang hampir selalu ±0 (§2.6).

### 2.3 Matriks sebagai transformasi (`s-matriks`)

**Intuisi.** Matriks \(m\times n\) adalah mesin yang menerima vektor berdimensi \(n\) dan mengeluarkan vektor berdimensi \(m\): \(\mathbf y=A\mathbf x\). Mesin ini **linear**: titik asal tetap, garis lurus tetap lurus, garis grid tetap sejajar dan berjarak sama.

**Dua cara membaca \(A\mathbf x\).**
1. *Baris:* komponen ke-\(i\) keluaran = dot product baris ke-\(i\) dengan \(\mathbf x\). (Inilah sebabnya layer linear = banyak dot product sekaligus; M04.)
2. *Kolom:* \(A\mathbf x=x_1\,\mathbf a_{:,1}+\dots+x_n\,\mathbf a_{:,n}\), kombinasi linear kolom. Karena \(A\mathbf e_j=\mathbf a_{:,j}\), **kolom ke-\(j\) = tujuan vektor basis \(\mathbf e_j\)**. Cukup lihat ke mana basis pergi untuk tahu ke mana seluruh ruang pergi.

**Transformasi dasar (2D; versi 3D di lab).**

| Nama | Matriks | det | rank | Efek |
|---|---|---|---|---|
| Rotasi θ | \(\begin{pmatrix}\cos\theta&-\sin\theta\\\sin\theta&\cos\theta\end{pmatrix}\) | 1 | 2 | memutar, panjang tetap |
| Skala | \(\mathrm{diag}(s_1,s_2)\) | \(s_1s_2\) | 2 bila \(s_i\neq0\) | meregang per sumbu |
| Geser (shear) | \(\begin{pmatrix}1&k\\0&1\end{pmatrix}\) | 1 | 2 | memiringkan, luas tetap |
| Proyeksi ke sumbu x | \(\begin{pmatrix}1&0\\0&0\end{pmatrix}\) | 0 | 1 | menggepengkan bidang ke garis |
| Refleksi | \(\mathrm{diag}(1,-1)\) | −1 | 2 | mencerminkan, orientasi terbalik |

Catatan istilah: "geser" di sini berarti **shear**. Pergeseran posisi (translasi) \(\mathbf x\mapsto\mathbf x+\mathbf t\) **bukan** transformasi linear karena titik asal ikut pindah; di neural network itu tugas bias \(\mathbf b\) pada \(W\mathbf x+\mathbf b\) (M04).

**Perkalian matriks (G3).** \((AB)_{ij}=\) baris \(i\) dari \(A\) · kolom \(j\) dari \(B\). Shape: \((m\times n)(n\times k)=(m\times k)\); sumbu dalam (\(n\)) harus sama dan "dimakan". Tiap dari \(m\cdot k\) entri butuh \(n\) perkalian dan \(n-1\) penjumlahan, jadi total ±\(m\cdot n\cdot k\) **kali-tambah** (≈ \(2mnk\) FLOPs).
- \((2\times3)(3\times4)\): 24 kali-tambah.
- Logit GPT-2 small: \((1\times768)(768\times50.257)\) = 38.597.376 kali-tambah per token; untuk T = 1.024 token: 39.523.713.024 (±3,95·10¹⁰).
- Model 260 ribu parameter: \((64\times64)(64\times512)\) = 2.097.152 kali-tambah untuk 64 token.

**Komposisi dan urutan.** \((AB)\mathbf x=A(B\mathbf x)\): \(B\) dulu, lalu \(A\) (baca dari kanan). Umumnya \(AB\neq BA\). Contoh 3D: \(A\) = rotasi 90° terhadap sumbu z, \(B\) = shear \(x\mathrel{+}=y\):
$$AB=\begin{pmatrix}0&-1&0\\1&1&0\\0&0&1\end{pmatrix},\quad BA=\begin{pmatrix}1&-1&0\\1&0&0\\0&0&1\end{pmatrix},\quad AB\,\mathbf e_2=(-1,1,0),\quad BA\,\mathbf e_2=(-1,0,0)$$

**Determinan = faktor perubahan luas/volume.** Tanda negatif = orientasi terbalik. 2D: \(\det\begin{pmatrix}a&b\\c&d\end{pmatrix}=ad-bc\); contoh \(\begin{pmatrix}3&0\\4&5\end{pmatrix}\): 15. \(\det(AB)=\det A\det B\). Contoh menarik: \(\mathrm{diag}(2;\,0{,}5;\,1)\) meregang dan memampatkan, tetapi det = 1, jadi volume tetap.

**Rank = dimensi ruang keluaran (column space).** Proyeksi ke bidang \(x+y+z=0\):
$$P=I-\tfrac13\mathbf 1\mathbf 1^\top=\tfrac13\begin{pmatrix}2&-1&-1\\-1&2&-1\\-1&-1&2\end{pmatrix},\qquad \operatorname{rank}P=2,\;\det P=0,\;P^2=P$$
\(P(1,1,1)=P(2,2,2)=(0,0,0)\) dan \(P(1,0,0)=P(2,1,1)=(0{,}667;\,-0{,}333;\,-0{,}333)\). Dua masukan berbeda, satu keluaran: tidak ada cara mengembalikannya. **Rank turun = informasi hilang permanen.**

**Kasus tepi untuk animasi lab.** Interpolasi linear \(M(t)=(1-t)I+tM\) **bukan** rotasi di tengah jalan: untuk rotasi 90°, \(M(0{,}5)=\begin{pmatrix}0{,}5&-0{,}5\\0{,}5&0{,}5\end{pmatrix}\) (blok xy) dengan det 0,5, jadi volume sempat mengecil. Tulis ini di keterangan lab supaya tidak disangka bug.

**Di LLM.** Proyeksi Q, K, V, O, kedua matriks FFN, dan unembedding semuanya perkalian matriks (M04, M12). Di PyTorch vektor adalah baris: `x @ W`.

**Miskonsepsi.** (1) "Perkalian matriks bisa ditukar urutannya" — contoh di atas. (2) "Matriks hanya tabel angka" — ia fungsi yang memindahkan seluruh ruang. (3) "det 0 berarti angkanya kecil" — det 0 berarti ruang gepeng, bukan sekadar kecil.

### 2.4 Tensor dan shape (`s-shape`)

**Tensor dan shape.** Skalar shape `()`, vektor `(d,)`, matriks `(m, n)`, tensor 3-D `(B, T, d)`, tensor 4-D `(B, h, T, dh)`. `ndim` = banyak sumbu; `numel` = hasil kali ukuran. Konvensi kursus (MEDIA-PLAN): B batch, T panjang sekuens, d dimensi model, h head, V vocabulary, L layer.

**Perjalanan shape di LLM decoder** (angka model 260 ribu parameter: d = 64, h = 8, dh = 8, V = 512):
`ids (B,T)` → embedding `(B,T,64)` → Q `(B,T,64)` → pecah head `(B,8,T,8)` → skor `(B,8,T,T)` → keluaran head `(B,8,T,8)` → gabung `(B,T,64)` → logit `(B,T,512)`.

**Aturan `torch.matmul` (docstring torch 2.16.0, disalin maknanya).**
1. 1D @ 1D → skalar (dot product).
2. 2D @ 2D → perkalian matriks.
3. 1D @ 2D → angka 1 ditambahkan di depan shape kiri, lalu dibuang: `(3,) @ (3,4) → (4,)`.
4. 2D @ 1D → perkalian matriks–vektor: `(4,3) @ (3,) → (4,)`.
5. Salah satu ≥ 3D → batched: dua sumbu terakhir diperlakukan sebagai matriks, sumbu di depannya (batch) **dibroadcast**. Contoh dokumen: \((j\times1\times n\times m)\,@\,(k\times m\times p)\to(j\times k\times n\times p)\); dicek: `(4,1,2,3) @ (5,3,6) → (4,5,2,6)`. `(10,3,4) @ (4,) → (10,3)`.
Pesan error nyata: `mm: mat1 and mat2 shapes cannot be multiplied (2x3 and 4x3)`; `The size of tensor a (2) must match the size of tensor b (3) at non-singleton dimension 0` (batch tidak cocok); `both arguments to matmul need to be at least 1D, but they are 0D and 1D`.

**Broadcasting (deliverable 2: aturan persis).**
- *PyTorch 2.16 (Broadcasting semantics):* dua tensor "broadcastable" bila, "when iterating over the dimension sizes, starting at the trailing dimension, the dimension sizes must either be equal, one of them is 1, or one of them does not exist." Shape hasil: bila jumlah sumbu berbeda, tensor yang sumbunya lebih sedikit diberi angka 1 di depan; lalu tiap ukuran hasil = maksimum ukuran keduanya. *In-place semantics:* operasi in-place tidak boleh mengubah shape tensor yang diubah (`torch.ones(3,1).add_(torch.ones(1,4))` → `output with shape [3, 1] doesn't match the broadcast shape [3, 4]`).
- *NumPy 2.5 (General broadcasting rules):* bandingkan shape per elemen "starting with the trailing (i.e. rightmost) dimension"; dua sumbu kompatibel bila "they are equal, or one of them is 1"; sumbu yang hilang dianggap berukuran 1; bila gagal muncul `ValueError: operands could not be broadcast together`.
- Catatan versi: halaman PyTorch 2.16 tidak lagi memuat syarat "setiap tensor minimal satu dimensi"; tensor 0-dim memang bisa dibroadcast (dicek: `torch.tensor(2.) + torch.ones(3)` → `[3., 3., 3.]`).

Algoritme (dipakai lab, sama untuk `torch.broadcast_shapes`):
```text
fungsi broadcast(sa, sb):
    n = max(len(sa), len(sb)); sa = [1]*(n-len(sa)) + sa; sb = [1]*(n-len(sb)) + sb
    hasil = []
    untuk i dari 0 sampai n-1:
        jika sa[i] == sb[i] atau sb[i] == 1: hasil.append(sa[i])
        jika tidak, jika sa[i] == 1: hasil.append(sb[i])
        jika tidak: GAGAL di sumbu i - n (indeks negatif dari kanan)
    kembalikan hasil
```
Contoh (semua dicek di torch 2.16): `(2,5,64)+(64,) → (2,5,64)` (bias); `(8,1,6,1)+(7,1,5) → (8,7,6,5)`; `(15,3,5)+(3,1) → (15,3,5)`; `()+(3,) → (3,)`; gagal: `(2,3)+(3,2)`, `(3,)+(4,)`, `(2,1)+(8,4,3)` (dua contoh terakhir dari dokumen NumPy).

**Jebakan `keepdim`.** `x - x.mean(dim=-1)` untuk `x` berbentuk `(2,5,64)`: mean berbentuk `(2,5)`, disejajarkan dari kanan dengan `(5,64)` → error `The size of tensor a (64) must match the size of tensor b (5) at non-singleton dimension 2`. Lebih berbahaya: bila B = 1 dan T = d (dicek dengan `(1,4,4)`), **tidak ada error** tetapi hasilnya salah (fitur ke-j dikurangi rata-rata token ke-j). Selalu `keepdim=True`.

**Memori, stride, `reshape`/`view`, `permute`.** Tensor disimpan sebagai deret datar; shape + stride menentukan cara membacanya. `x = torch.arange(12).reshape(1,3,4)` punya stride `(12, 4, 1)`. `x.transpose(1,2)` punya stride `(12, 1, 4)` dan `is_contiguous()` = `False`.
- `reshape`/`view` **membaca ulang urutan elemen yang sama** ke shape baru; tidak pernah memindahkan elemen.
- `permute`/`transpose` **menukar sumbu**; elemen di indeks tertentu berubah.
- `m = [[0,1,2],[3,4,5]]`: `m.reshape(3,2)` = `[[0,1],[2,3],[4,5]]`, sedangkan `m.permute(1,0)` = `[[0,3],[1,4],[2,5]]`. Shape sama, isi berbeda.

**Kasus yang diam-diam mengacak data (wajib).** `x = arange(12).reshape(1,3,4)`: 3 token, d = 4 = 2 head × 2.
- Benar: `x.view(1,3,2,2).transpose(1,2)` → head 0 = `[[0,1],[4,5],[8,9]]` (dua fitur pertama tiap token), head 1 = `[[2,3],[6,7],[10,11]]`.
- Salah: `x.view(1,2,3,2)` → head 0 = `[[0,1],[2,3],[4,5]]` (separuh token 0, separuh lagi token 0, lalu token 1). Shape `(1,2,3,2)` sama persis, tidak ada error.
- Menggabung kembali: `o.transpose(1,2).reshape(B,T,d)`. `view` pada tensor non-contiguous gagal: `view size is not compatible with input tensor's size and stride (at least one dimension spans across two contiguous subspaces). Use .reshape(...) instead.` `reshape` mengembalikan view bila bisa dan menyalin bila tidak (dicek lewat `data_ptr()`).

**einsum (deliverable 2: semantik persis, docstring torch 2.16.0).**
- Huruf `[a-zA-Z]` memberi label tiap sumbu, operand dipisah koma. Sumbu berlabel sama di operand berbeda harus bisa dibroadcast (sama atau 1). Huruf yang berulang dalam **satu** operand berarti diagonal (`'ii->i'`).
- Mode implisit (tanpa `->`): label yang muncul **tepat sekali** menjadi keluaran, **diurutkan alfabetis**. Mode eksplisit: keluaran ditulis setelah `->`; tiap label keluaran harus muncul di input dan paling banyak sekali di keluaran.
- Keluaran dihitung dengan mengalikan elemen yang label-labelnya disejajarkan, lalu **menjumlahkan label yang tidak ada di keluaran**.
- `...` (ellipsis) menutupi sumbu yang tidak diberi label; di PyTorch sumbu ellipsis boleh ikut dijumlahkan (berbeda dari NumPy).
- Bila paket `opt-einsum` terpasang, urutan kontraksi untuk ≥ 3 operand dioptimalkan otomatis.
- Resep membaca: (1) sejajarkan label, (2) kalikan, (3) jumlahkan label yang hilang. Biaya kali-tambah = hasil kali ukuran semua label berbeda.

Lima contoh dari LLM (shape dicek, `allclose` dengan versi `@`):

| Persamaan | Operand | Hasil | Dijumlahkan | Arti |
|---|---|---|---|---|
| `btd,dv->btv` | (2,5,64), (64,512) | (2,5,512) | d | logit |
| `bhtd,bhsd->bhts` | (2,4,5,8), (2,4,5,8) | (2,4,5,5) | d | skor attention \(QK^\top\) |
| `bhts,bhsd->bhtd` | (2,4,5,5), (2,4,5,8) | (2,4,5,8) | s | jumlah berbobot value |
| `bhtd,hde->bte` | (2,4,5,8), (4,8,32) | (2,5,32) | h, d | gabung head + proyeksi keluaran |
| `qd,nd->qn` | (3,16), (10,16) | (3,10) | d | skor query × dokumen (retrieval) |

Dasar: `i,i->` dot (5,0 untuk (2,1)·(1,3)); `i,j->ij` outer product; `ij->ji` transpose; `ii->` trace (5,0 untuk [[1,2],[3,4]]); `ij,jk->ik` perkalian matriks.

**`einops.rearrange`.** Pola dengan nama sumbu; tanda kurung = sumbu gabungan. `rearrange(x, 'b t (h d) -> b h t d', h=8)` identik dengan `x.view(B,T,8,dh).transpose(1,2)` (dicek `torch.equal`). Kebalikannya `'b h t d -> b t (h d)'`. Pesan error menyebut masalahnya: `Shape mismatch, can't divide axis of length 8 in chunks of 3`. einops 0.8.2 (PyPI, 2026-01-26), lisensi MIT; paper ICLR 2022 (oral) oleh Alex Rogozhnikov.

**Latihan wajib** "telusuri \((B,T,d)\,@\,(d,V)\)": sumbu `d` dimakan, `B` dan `T` ikut sebagai batch, hasil `(B,T,V)`; kali-tambah \(B\cdot T\cdot d\cdot V\) (untuk B = 2, T = 5, d = 64, V = 512: 327.680).

**Miskonsepsi.** "`reshape` dan `permute` sama saja selama jumlah elemennya cocok" — contoh head di atas.

### 2.5 Basis, ortogonalitas, eigen, SVD, low-rank (`s-svd`)

**Basis.** Himpunan vektor sehingga setiap vektor bisa ditulis **tepat satu cara** sebagai kombinasi linear mereka. Basis standar \(\mathbf e_1,\dots,\mathbf e_d\). Koordinat sebuah vektor bergantung pada basis yang dipilih; vektornya sendiri tidak.

**Ortogonal dan ortonormal.** \(\mathbf a\perp\mathbf b\iff\mathbf a\cdot\mathbf b=0\). Basis ortonormal: saling tegak lurus dan panjang 1. Matriks \(Q\) berkolom ortonormal memenuhi \(Q^\top Q=I\) dan **menjaga panjang serta dot product**: \((Q\mathbf a)\cdot(Q\mathbf b)=\mathbf a^\top Q^\top Q\mathbf b=\mathbf a\cdot\mathbf b\). Contoh bilangan bulat: \(Q=\tfrac13\begin{pmatrix}1&2&2\\2&1&-2\\2&-2&1\end{pmatrix}\), \(QQ^\top=I\), det = −1 (ortogonal yang memuat pencerminan). Cek numerik: Gram matrix empat vektor acak sebelum dan sesudah dikali \(Q\) berselisih paling banyak 4,4·10⁻¹⁶.

**Rank** = banyak kolom yang bebas linear = dimensi column space = banyak singular value bukan nol.

**Eigen secara intuisi.** \(A\mathbf v=\lambda\mathbf v\): arah yang hanya diregangkan, tidak diputar. Contoh simetris \(\begin{pmatrix}2&1\\1&2\end{pmatrix}\): \(\lambda=3\) dengan \(\mathbf v=(1,1)/\sqrt2\), \(\lambda=1\) dengan \(\mathbf v=(1,-1)/\sqrt2\). Rotasi 90° tidak punya eigenvector real, dan matriks non-persegi tidak punya eigen sama sekali; SVD selalu ada untuk matriks \(m\times n\) apa pun.

**SVD.** \(A=U\Sigma V^\top\) dengan \(U\) (\(m\times m\)) dan \(V\) (\(n\times n\)) ortogonal, \(\Sigma\) diagonal berisi \(\sigma_1\ge\sigma_2\ge\dots\ge0\). Geometri (G5): \(V^\top\) memutar masukan, \(\Sigma\) meregang sepanjang sumbu, \(U\) memutar ke posisi keluaran. Lingkaran satuan menjadi elips dengan setengah sumbu \(\sigma_1,\sigma_2\). Hubungan dengan eigen: \(\sigma_i^2\) = eigenvalue \(A^\top A\).
- \(A=\begin{pmatrix}3&0\\4&5\end{pmatrix}\): \(A^\top A=\begin{pmatrix}25&20\\20&25\end{pmatrix}\), eigenvalue 45 dan 5, jadi \(\sigma=(\sqrt{45},\sqrt5)=(6{,}7082;\,2{,}2361)\); \(\sigma_1\sigma_2=15=|\det A|\).
- \(A=\begin{pmatrix}3&2&2\\2&3&-2\end{pmatrix}\): \(AA^\top=\begin{pmatrix}17&8\\8&17\end{pmatrix}\), \(\sigma=(5,3)\).
- *Reduced SVD:* \(U\) (\(m\times k\)), \(\Sigma\) (\(k\times k\)), \(V^\top\) (\(k\times n\)), \(k=\min(m,n)\).

**Aproksimasi rank-k (wajib).** \(A_k=\sum_{i=1}^k\sigma_i\mathbf u_i\mathbf v_i^\top\): jumlah k "lapisan" rank-1, dari yang terpenting.
- Jumlah angka yang disimpan: \(k(m+n)\) (σ digabung ke \(U\) atau \(V\)); \(k(m+n+1)\) bila σ disimpan terpisah. Dibanding \(mn\).
- **Teorema Eckart–Young (1936), pernyataan saja:** di antara semua matriks rank ≤ k, \(A_k\) paling dekat ke \(A\) dalam norma Frobenius, dan \(\lVert A-A_k\rVert_F=\sqrt{\sigma_{k+1}^2+\dots+\sigma_r^2}\).
- "Energi" yang ditangkap = \(\sum_{i\le k}\sigma_i^2/\sum_i\sigma_i^2\) (bagian kuadrat norma Frobenius).

Contoh angka (sidecar `lab_svd_lowrank`):
- Matriks 2×3 di atas: \(A_1=\begin{pmatrix}2{,}5&2{,}5&0\\2{,}5&2{,}5&0\end{pmatrix}\), \(\lVert A-A_1\rVert_F=3=\sigma_2\); \(\lVert A\rVert_F=\sqrt{34}=5{,}831\); energi k = 1: 25/34 = 73,5 %. Penghematan: 5 angka vs 6 (matriks kecil hampir tidak hemat).
- "Rating film" 6×5 (dua kelompok genre): σ = (14,002; 11,143; 2,068; 1,220; 0), rank 4; energi kumulatif 60,1 % → 98,2 % → 99,5 % → 100 %; error k = 0…4: 18,055; 11,399; 2,401; 1,220; 0, sama persis dengan rumus Eckart–Young.
- Gambar rumah 64×64 (resep §7): rank 24; σ₁…σ₅ = 24,72; 12,61; 3,76; 3,33; 2,94. Energi: k = 1 75,0 %, k = 2 94,5 %, k = 4 97,6 %, k = 8 99,39 %, k = 16 99,92 %. Error relatif k = 8: 7,8 %; angka disimpan 1.024 vs 4.096.
- **Rank bukan "kerumitan di mata".** Persegi panjang sejajar sumbu: rank 1. Papan catur \((-1)^{i+j}\): rank 1. Lingkaran (r = 9): rank 7. Segitiga bertangga: rank 16.

**Jembatan (satu kalimat masing-masing, tautan).** PCA = SVD dari matriks data yang sudah dikurangi rata-rata (M07). LoRA melatih perubahan bobot berbentuk \(BA\) dengan rank kecil r (Hu dkk. 2021, M23): untuk matriks 4.096 × 4.096, r = 8 butuh 65.536 angka = 0,39 % dari 16.777.216; untuk 768 × 768, r = 8 = 2,08 %. MLA menyimpan K/V dalam bentuk laten low-rank (M17).

**Miskonsepsi.** (1) "SVD hanya untuk matriks persegi." (2) "Singular value = eigenvalue": sama hanya untuk matriks simetris semidefinit positif. (3) "U dan V unik": tanda tiap pasangan \(\mathbf u_k,\mathbf v_k\) boleh dibalik bersamaan (peringatan resmi di docstring `torch.linalg.svd`); lab tidak boleh mengandalkan tanda.

### 2.6 Geometri dimensi tinggi (`s-dimensi-tinggi`)

**Konsentrasi norma.** Untuk \(\mathbf x\) dengan d komponen i.i.d. \(\mathcal N(0,1)\): \(\mathbb E\lVert\mathbf x\rVert^2=d\). Tiap \(x_i^2\) punya rata-rata 1 dan varians 2, jadi \(\lVert\mathbf x\rVert^2\) punya simpangan baku \(\sqrt{2d}\); dengan aproksimasi linear \(\sqrt{\cdot}\) di sekitar d, simpangan baku \(\lVert\mathbf x\rVert\approx\sqrt{2d}/(2\sqrt d)=1/\sqrt2\approx0{,}707\), **tidak bergantung pada d**. Nilai eksak \(\mathbb E\lVert\mathbf x\rVert=\sqrt2\,\Gamma(\tfrac{d+1}2)/\Gamma(\tfrac d2)\). Akibatnya simpangan relatif \(\approx1/\sqrt{2d}\): semua vektor acak hampir sama panjang.

**Cosine dua vektor acak (wajib).** \(\mathbf u=\mathbf x/\lVert\mathbf x\rVert\) tersebar seragam di bola satuan. Karena simetri, \(\mathbb E[u_1^2]=\dots=\mathbb E[u_d^2]\), dan jumlahnya \(\mathbb E[\sum u_i^2]=1\), jadi \(\mathbb E[u_i^2]=1/d\). Karena simetri rotasi, cosine dengan vektor acak kedua sama sebarannya dengan cosine dengan \(\mathbf e_1\), yaitu \(u_1\). Maka:
$$\mathbb E[\cos]=0,\qquad \operatorname{Var}[\cos]=\frac1d\ \text{(eksak)},\qquad \operatorname{sd}=\frac1{\sqrt d}$$
Distribusi eksaknya: \(f(c)=K_d(1-c^2)^{(d-3)/2}\) di \([-1,1]\), \(K_d=\Gamma(d/2)/(\sqrt\pi\,\Gamma((d-1)/2))\); setara dengan \((c+1)/2\sim\mathrm{Beta}(\tfrac{d-1}2,\tfrac{d-1}2)\). d = 2: arcsine \(1/(\pi\sqrt{1-c^2})\) (berbentuk U); d = 3: seragam (\(K_3=0{,}5\)); d besar ≈ \(\mathcal N(0,1/d)\). Dicek dengan integrasi numerik: luas 1 dan varians tepat 1/d untuk d = 3, 10, 100, 768.

**Tabel simulasi (deliverable 3; N = 2.000 vektor, semua 1.999.000 pasangan; NumPy `default_rng(20261224+d)`).**

| d | sd cos terukur | \(1/\sqrt d\) | frac \|cos\|<0,1 | maks \|cos\| | sudut min | rata-rata \(\lVert x\rVert\) | sd \(\lVert x\rVert\) | jarak maks/min |
|---|---|---|---|---|---|---|---|---|
| 2 | 0,707285 | 0,707107 | 6,38 % | 1,000000 | 0,00° | 1,2605 | 0,6547 | 158,53 |
| 3 | 0,577158 | 0,577350 | 10,02 % | 0,999999 | 0,06° | 1,5888 | 0,6795 | 23,43 |
| 10 | 0,316230 | 0,316228 | 23,01 % | 0,974928 | 12,86° | 3,0853 | 0,6994 | 5,14 |
| 100 | 0,099988 | 0,100000 | 68,02 % | 0,494912 | 60,34° | 9,9402 | 0,7114 | 1,54 |
| 768 | 0,036102 | 0,036084 | 99,46 % | 0,180186 | 79,62° | 27,6834 | 0,7064 | 1,16 |
| 4096 | 0,015631 | 0,015625 | 100,00 % | 0,077872 | 85,53° | 64,0032 | 0,6912 | 1,08 |

Rata-rata cosine terukur |…| ≤ 0,00023 di semua baris. Peluang eksak \(|\cos|<0{,}1\) dari distribusi Beta: 0,680252 (d = 100) dan 0,994489 (d = 768), cocok dengan simulasi.

**Konsentrasi jarak.** \(\mathbb E\lVert\mathbf x-\mathbf y\rVert^2=2d\) tepat, jadi \(\lVert\mathbf x-\mathbf y\rVert\approx\sqrt{2d}\) untuk d besar. Dihitung ulang atas semua 1.999.000 pasangan dengan seed tabel di atas: rata-rata \(\lVert\mathbf x-\mathbf y\rVert/\sqrt{2d}\) = 0,89 (d = 2), 0,92 (3), 0,98 (10), 0,99 (100), 1,00 (768 dan 4.096); akar rata-rata kuadratnya 1,00 di semua d. Rasio jarak terjauh/terdekat (kolom terakhir) menyusut ke 1. Beyer dkk. (1999) menunjukkan bahwa untuk kelas distribusi yang luas, jarak ke tetangga terdekat mendekati jarak ke yang terjauh saat dimensi naik, sehingga "tetangga terdekat" kehilangan makna. Data nyata tidak seragam acak; ia berstruktur, dan itulah yang membuat vector search tetap berguna (M28). Kalimat terakhir ini penalaran, bukan kutipan.

**Volume.** Bagian kubus \([-1,1]^d\) yang terisi bola satuan: 78,5 % (d = 2), 52,4 % (3), 0,249 % (10), 2,5·10⁻⁸ (20), 1,9·10⁻⁷⁰ (100). Bagian volume bola yang berada dalam kulit 1 % terluar \(=1-0{,}99^d\): 3,0 % (d = 3), 63,4 % (100), 99,96 % (768).

**Kutukan dimensi.** Istilah *curse of dimensionality* diperkenalkan Richard Bellman saat membahas dynamic programming (Wikipedia, merujuk Bellman 1957, *Dynamic Programming*). Intinya: volume ruang tumbuh begitu cepat sehingga data menjadi jarang, dan data yang dibutuhkan untuk hasil andal tumbuh eksponensial terhadap dimensi.

**Lemma Johnson–Lindenstrauss (deliverable 3).** Pernyataan (bentuk Dasgupta & Gupta 2003; dipakai `sklearn.random_projection.johnson_lindenstrauss_min_dim`): untuk \(0<\varepsilon<1\) dan n titik di \(\mathbb R^d\), bila
$$k\ \ge\ \frac{4\ln n}{\varepsilon^2/2-\varepsilon^3/3}$$
maka ada peta linear \(f:\mathbb R^d\to\mathbb R^k\) dengan \((1-\varepsilon)\lVert\mathbf u-\mathbf v\rVert^2\le\lVert f(\mathbf u)-f(\mathbf v)\rVert^2\le(1+\varepsilon)\lVert\mathbf u-\mathbf v\rVert^2\) untuk semua pasangan; proyeksi acak Gaussian mencapainya dengan peluang positif. Sumber asli: Johnson & Lindenstrauss (1984), *Contemporary Mathematics* 26, hlm. 189–206. Versi lain memakai konstanta berbeda (Wikipedia menulis \(k>8\ln N/\varepsilon^2\)).
- Angka (scikit-learn 1.10.0, `johnson_lindenstrauss_min_dim(n_samples, *, eps=0.1)`): n = 2.000 → k = 6.515 (ε = 0,1), 1.754 (0,2), 364 (0,5); n = 10⁶ → 11.841 / 3.188 / 663; n = 10⁹ → 17.762 / 4.782 / 994. **k tidak bergantung pada d**, hanya pada log n.
- Batas ini konservatif. Eksperimen: 2.000 titik Gaussian dari d = 4.096 diproyeksikan acak ke k = 1.024 → 97,5 % pasangan rasio kuadrat jaraknya dalam ±10 % (rentang 0,845–1,217); ke k = 256 → 74,7 % (0,667–1,355). Angka ini berasal dari ±20.000 pasangan sampel dan satu seed (sidecar `lab_dimensi_tinggi.jl`). Diulang dengan seed lain atas semua 1.999.000 pasangan: 97,7 % (0,784–1,238) dan 73,4 % (0,607–1,536). Persentasenya stabil, tetapi rentang min–maks melebar seiring jumlah pasangan, jadi rentang ini jangan dijadikan vektor uji.

**Akibat bagi embedding.**
1. Di 768 dimensi ada ruang untuk jauh lebih banyak arah "hampir tegak lurus" daripada 768. Elhage dkk. (2022, *Toy Models of Superposition*): "Although it's only possible to have n orthogonal vectors in an n-dimensional space, it's possible to have exp(n) many 'almost orthogonal' (< ε cosine similarity) vectors in high-dimensional spaces. See the Johnson–Lindenstrauss lemma." Inilah dasar hipotesis superposition (M42).
2. **Baca cosine relatif terhadap \(1/\sqrt d\)** (aturan praktis). cos = 0,2 di d = 768 berarti ±5,5 simpangan baku di atas acak, jadi bermakna; cos = 0,2 di d = 3 tidak berarti apa-apa (80 % pasangan acak punya |cos| ≥ 0,2).
3. Vektor yang diinisialisasi acak mulai dalam keadaan hampir saling tegak lurus dan hampir sama panjang.

**Miskonsepsi.** "Ruang 768 dimensi itu seperti 3D, hanya lebih besar." Di 3D cosine acak tersebar rata di [−1, 1]; di 768D hampir semuanya di ±0,1. Jarak, volume, dan sudut berperilaku sangat berbeda.

## 3. Detail arsitektur & layer

Modul ini tidak punya arsitektur. Bagian ini diisi **struktur data yang setara**: tabel shape tensor dan matriks pada dua model acuan, supaya builder punya angka konkret untuk latihan shape dan G6. Penghitungan parameter seluruh model milik M12/M20; di sini hanya shape dan kali-tambah.

**Model 260 ribu parameter** (FACTS §3: dim 64, 5 layer, 8 head, 4 KV head, konteks 512, vocab 512; head dim = 64/8 = 8).

| Nama | Operasi | Hyperparameter | Shape keluaran | Parameter matriks |
|---|---|---|---|---|
| ids | masukan | B, T | (B, T) | — |
| embedding | lookup baris tabel (512, 64) | V = 512, d = 64 | (B, T, 64) | 32.768 |
| proyeksi Q | `x @ W_q`, W_q (64, 64) | — | (B, T, 64) | 4.096 |
| proyeksi K, V | `x @ W_k`, (64, 32) masing-masing | 4 KV head × 8 (GQA; rincian M17) | (B, T, 32) | 2.048 masing-masing |
| pecah head | `view(B,T,8,8).transpose(1,2)` | h = 8, dh = 8 | (B, 8, T, 8) | — |
| skor | `einsum('bhtd,bhsd->bhts')` / √8 | — | (B, 8, T, T) | — |
| keluaran head | `einsum('bhts,bhsd->bhtd')` | — | (B, 8, T, 8) | — |
| gabung + W_o | `transpose(1,2).reshape(B,T,64) @ W_o` | W_o (64, 64) | (B, T, 64) | 4.096 |
| logit | `h @ W_U`, W_U (64, 512) | — | (B, T, 512) | 32.768 bila tidak berbagi bobot dengan embedding |

**GPT-2 small** (`config.json` resmi dicek 2026-12-24: n_embd 768, n_head 12, n_layer 12, n_ctx 1024, vocab_size 50257; head dim 64; lebar MLP 4 × 768 = 3.072).

| Nama | Operasi | Shape bobot | Shape keluaran (B, T) | Parameter | Kali-tambah per token |
|---|---|---|---|---|---|
| token embedding `wte` | lookup | (50.257, 768) | (B, T, 768) | 38.597.376 | — |
| posisi `wpe` | lookup + jumlah | (1.024, 768) | (B, T, 768) | 786.432 | — |
| per layer: `c_attn` (Q, K, V sekaligus) | matmul + bias | (768, 2.304) | (B, T, 2.304) → 3 × (B, 12, T, 64) | 1.771.776 | 1.769.472 |
| per layer: proyeksi attention | matmul + bias | (768, 768) | (B, T, 768) | 590.592 | 589.824 |
| per layer: MLP naik | matmul + bias | (768, 3.072) | (B, T, 3.072) | 2.362.368 | 2.359.296 |
| per layer: MLP turun | matmul + bias | (3.072, 768) | (B, T, 768) | 2.360.064 | 2.359.296 |
| per layer: 2 LayerNorm | skala + geser per fitur | 2 × (768 + 768) | (B, T, 768) | 3.072 | — |
| LayerNorm akhir | — | 768 + 768 | (B, T, 768) | 1.536 | — |
| logit | `h @ wte.T` (bobot berbagi) | (768, 50.257) | (B, T, 50.257) | 0 tambahan | 38.597.376 |

Cek silang: 38.597.376 + 786.432 + 12 × 7.087.872 + 1.536 = **124.439.808**, sama dengan angka di FACTS §3 [dihitung]. Kali-tambah layer linear per token: 12 × 7.077.888 + 38.597.376 = 123.532.032 (tidak termasuk skor attention yang bergantung pada T). Hubungan "FLOPs ≈ 2 × parameter per token" milik M12/M16; cukup ditautkan.

**Alur data lab (struktur JS yang disarankan).** Vektor = `Float64Array` atau array biasa; matriks = array of array (format `IMG.la`); shape = array bilangan bulat; hasil einsum = `{shape, summed:[label], ops, error}`.

## 4. Kode terverifikasi & referensi fungsi

Lingkungan: `.work/venv`, Python 3.12.10, **torch 2.16.0+cpu**, numpy 2.5.5, einops 0.8.2, scikit-learn 1.10.0, sentence-transformers 6.3.0 (semua diintrospeksi 2026-12-24). Signature diambil dari docstring/`inspect.signature` paket terpasang; banyak fungsi torch adalah builtin C sehingga `inspect.signature` gagal dan baris pertama docstring menjadi sumber signature. Skrip asli: `.work/scratch/riset-M02/behave.py`, `r02_numbers.py`, `shape_drill_proto.py`.

### 4.1 Potongan kode

**(a) Dot, cosine, proyeksi** `[dijalankan]`
```python
import torch
import torch.nn.functional as F
a = torch.tensor([2., 1.]); b = torch.tensor([1., 3.])
torch.dot(a, b)                        # tensor(5.)
a @ b                                  # tensor(5.)   1D @ 1D = dot
F.cosine_similarity(a, b, dim=0)       # tensor(0.7071)  -> 45 derajat
(a @ b) / (b @ b) * b                  # tensor([0.5000, 1.5000])  proyeksi a ke b
a - (a @ b) / (b @ b) * b              # tensor([ 1.5000, -0.5000]) komponen tegak lurus
```

**(b) Jebakan default `dim` dan dtype** `[dijalankan]` (keluaran nyata, disingkat ke baris pertama pesan)
```python
torch.dot(torch.ones(2, 2), torch.ones(2, 2))
# RuntimeError: 1D tensors expected, but got 2D and 2D tensors
torch.dot(torch.tensor([1, 2]), torch.tensor([1., 2.]))
# RuntimeError: dot : expected both vectors to have same dtype, but found Long and Float
F.cosine_similarity(a, b)              # default dim=1 pada tensor 1D
# IndexError: Dimension out of range (expected to be in range of [-1, 0], but got 1)
X = torch.tensor([[[3., 4.], [6., 8.]]])          # (B=1, T=2, d=2)
F.normalize(X)                         # default dim=1 -> menormalkan sepanjang T (SALAH, tanpa error)
# [[[0.4472, 0.4472], [0.8944, 0.8944]]]
F.normalize(X, dim=-1)                 # benar: tiap token panjang 1
# [[[0.6000, 0.8000], [0.6000, 0.8000]]]
torch.linalg.norm(torch.tensor([3, 4]))
# NotImplementedError: linalg.vector_norm: Expected a floating point or complex tensor as input. Got Long
```

**(c) `reshape` vs `permute`: pemecahan head** `[dijalankan]`
```python
x = torch.arange(12).reshape(1, 3, 4)        # B=1, T=3, d=4 = h(2) x dh(2)
good = x.view(1, 3, 2, 2).transpose(1, 2)     # (1, 2, 3, 2)
bad  = x.view(1, 2, 3, 2)                     # (1, 2, 3, 2) -- shape sama!
good[0, 0].tolist()   # [[0, 1], [4, 5], [8, 9]]
bad[0, 0].tolist()    # [[0, 1], [2, 3], [4, 5]]   token tercampur, tanpa error
y = x.transpose(1, 2); y.is_contiguous()      # False; stride (12, 1, 4)
y.view(1, 12)
# RuntimeError: view size is not compatible with input tensor's size and stride (at least one
# dimension spans across two contiguous subspaces). Use .reshape(...) instead.
y.reshape(1, 12).tolist()   # [[0, 4, 8, 1, 5, 9, 2, 6, 10, 3, 7, 11]]  (menyalin)
```

**(d) einsum dari LLM dan pesan error** `[dijalankan]`
```python
q = torch.randn(2, 4, 5, 8); k = torch.randn(2, 4, 5, 8); v = torch.randn(2, 4, 5, 8)
s = torch.einsum('bhtd,bhsd->bhts', q, k)          # (2, 4, 5, 5); allclose(q @ k.transpose(-1,-2)) -> True
o = torch.einsum('bhts,bhsd->bhtd', s.softmax(-1), v)   # (2, 4, 5, 8)
torch.einsum('ij,jk->ik', torch.ones(2, 3), torch.ones(4, 5))
# RuntimeError: einsum(): subscript j has size 4 for operand 1 which does not broadcast with previously seen size 3
torch.einsum('bhtd,bhsd->bhts', torch.ones(2, 3, 4), torch.ones(2, 3, 4))
# RuntimeError: einsum(): the number of subscripts in the equation (4) does not match the number of
# dimensions (3) for operand 0 and no ellipsis was given
torch.einsum('ij->ik', torch.ones(2, 3))
# RuntimeError: einsum(): output subscript k does not appear in the equation for any input operand
torch.einsum('ba', torch.tensor([[1., 2., 3.]])).tolist()   # [[1.0], [2.0], [3.0]]  implisit -> 'ab'
```

**(e) SVD dan aproksimasi rank-k** `[dijalankan]`
```python
A = torch.tensor([[3., 2., 2.], [2., 3., -2.]])
U, S, Vh = torch.linalg.svd(A)                 # full: U (2,2), S (2,), Vh (3,3); S = [5., 3.]
U, S, Vh = torch.linalg.svd(A, full_matrices=False)   # reduced: U (2,2), S (2,), Vh (2,3)
k = 1
A1 = U[:, :k] @ torch.diag(S[:k]) @ Vh[:k]     # [[2.5, 2.5, 0.], [2.5, 2.5, 0.]]
torch.linalg.norm(A - A1)                      # tensor(3.0000) = sqrt(sum S[k:]**2)  (Eckart-Young)
W = torch.randn(768, 3072)
torch.linalg.svd(W)[2].shape                   # torch.Size([3072, 3072])  <- full_matrices=True
torch.linalg.svd(W, full_matrices=False)[2].shape   # torch.Size([768, 3072])
```

**(f) Simulasi cosine acak** `[dijalankan]` (NumPy; tabel lengkap §2.6)
```python
import numpy as np
def sim(d, N=2000, seed=0):
    X = np.random.default_rng(seed).standard_normal((N, d))
    n = np.linalg.norm(X, axis=1); Xn = X / n[:, None]
    cs = (Xn @ Xn.T)[np.triu_indices(N, 1)]           # 1.999.000 pasangan
    return cs.std(), 1 / np.sqrt(d), (np.abs(cs) < 0.1).mean(), np.abs(cs).max(), n.mean(), n.std()
# d=768 (seed 20261224+768): sd 0.036102 vs 0.036084; 99.46 % |cos|<0.1; maks 0.1802; norma 27.683 +- 0.706
```

**(g) JL: dimensi minimum** `[dijalankan]`
```python
from sklearn.random_projection import johnson_lindenstrauss_min_dim   # signature: (n_samples, *, eps=0.1)
johnson_lindenstrauss_min_dim(10**6, eps=0.1)   # 11841 = bagian bulat dari 4 ln n / (eps^2/2 - eps^3/3) = 11841,87
```

### 4.2 Kartu fungsi (semua `meta.fns`)

Pola URL dokumentasi resmi versi ini: `https://docs.pytorch.org/docs/2.16/generated/<nama>.html` (dibuka dan dicek untuk `torch.einsum` dan `torch.linalg.svd`; halaman lain mengikuti pola yang sama). Isi kartu di bawah berasal dari docstring versi terpasang dan perilaku yang dijalankan.

**1. `torch.tensor`** — `tensor(data, *, dtype=None, device=None, requires_grad=False, pin_memory=False) -> Tensor`

| Parameter | Tipe | Default | Arti |
|---|---|---|---|
| data | list, tuple, ndarray, skalar | — | isi tensor; **selalu disalin** ("by copying data") |
| dtype | torch.dtype | None | None = disimpulkan dari data |
| device | device | None | CPU di kursus ini |
| requires_grad | bool | False | ikut dicatat autograd (M05) |
| pin_memory | bool | False | hanya relevan untuk GPU |

Return: tensor baru (leaf tanpa riwayat autograd), shape mengikuti nesting `data`. Jebakan (dicek): `torch.tensor([1,2,3]).dtype` → `torch.int64`; `torch.tensor([1.,2.])` → `torch.float32` (default dtype); `torch.tensor(np.array([1.,2.]))` → `torch.float64`. Tensor integer membuat `torch.linalg.norm`/`svd` gagal ("Expected a floating point or complex tensor as input. Got Long") dan `torch.dot` gagal bila dtype dicampur. Aturan praktis: tulis angka desimal (`[3., 4.]`) atau `dtype=torch.float32`.

**2. `torch.dot`** — `dot(input, tensor, *, out=None) -> Tensor`

| Parameter | Tipe | Default | Arti |
|---|---|---|---|
| input | Tensor 1D | — | vektor pertama |
| tensor | Tensor 1D | — | vektor kedua, jumlah elemen sama |
| out | Tensor | None | tensor keluaran |

Return: tensor 0-dim. Docstring: "Unlike NumPy's dot, torch.dot intentionally only supports computing the dot product of two 1D tensors with the same number of elements." Error nyata: 2D → `1D tensors expected, but got 2D and 2D tensors`; panjang beda → `inconsistent tensor size, expected tensor [3] and src [4] to have the same number of elements, but got 3 and 4 elements respectively`; dtype beda → `dot : expected both vectors to have same dtype, but found Long and Float`. Untuk batch: `(a * b).sum(-1)` atau `torch.einsum('...d,...d->...', a, b)`.

**3. `torch.matmul`** (= operator `@`) — `matmul(input, other, *, out=None) -> Tensor`

| Parameter | Tipe | Default | Arti |
|---|---|---|---|
| input | Tensor ≥ 1D | — | operand kiri |
| other | Tensor ≥ 1D | — | operand kanan |
| out | Tensor | None | tidak didukung untuk kasus 1D·1D |

Aturan batch (5 kasus) di §2.4. Return shape: `batch_broadcast + (n, p)` dengan dimensi tambahan 1D dibuang. Jebakan: tensor 0-dim ditolak (`both arguments to matmul need to be at least 1D, but they are 0D and 1D`); batch dibroadcast diam-diam (`(4,1,2,3) @ (5,3,6) → (4,5,2,6)`), jadi shape yang "kebetulan cocok" bisa menyembunyikan bug; `(B,T,d) @ (d,V)` sah karena matriks 2D dibroadcast ke semua batch.

**4. `torch.einsum`** — `einsum(equation, *operands) -> Tensor` (`inspect.signature`: `(*args: Any) -> torch.Tensor`)

| Parameter | Tipe | Default | Arti |
|---|---|---|---|
| equation | str | — | label sumbu per operand, dipisah koma, opsional `->keluaran`; huruf `[a-zA-Z]`, boleh `...` |
| operands | Tensor… | — | tensor sebanyak operand di equation |

Juga mendukung format sublist sejak PyTorch 1.10 (`einsum(op1, [0,1], op2, [1,2], [0,2])`). Semantik dan pesan error di §2.4 dan §4.1(d). Jebakan: mode implisit mengurutkan label keluaran alfabetis; label huruf besar dan kecil berbeda; spasi boleh di antara elemen tetapi `'. . .'` tidak sah; tanpa `opt-einsum`, kontraksi ≥ 3 operand berjalan kiri ke kanan (bisa lambat).

**5. `torch.linalg.norm`** — `linalg.norm(input, ord=None, dim=None, keepdim=False, *, out=None, dtype=None) -> Tensor`

| Parameter | Tipe | Default | Arti |
|---|---|---|---|
| input | Tensor float/complex | — | shape `(*, n)` atau `(*, m, n)` |
| ord | int, float, inf, −inf, 'fro', 'nuc' | None | jenis norma (tabel di bawah) |
| dim | int atau 2-tuple | None | int → norma vektor; 2-tuple → norma matriks |
| keepdim | bool | False | pertahankan sumbu yang direduksi |
| dtype | torch.dtype | None | cast sebelum akumulasi |

Aturan `dim=None`: bila `ord=None`, input **diratakan** lalu dihitung norma 2; bila `ord` diisi, input harus 1D atau 2D (3D → `linalg.norm: If dim is not specified but ord is, the input must be 1D or 2D. Got 3D.`). `ord` untuk matriks: None/'fro' Frobenius, 'nuc' nuclear, 2 = singular value terbesar, 1/inf = maks jumlah kolom/baris absolut. Contoh dicek: `v=(3,4)`: 5 / ord=1: 7 / ord=inf: 4; `M=[[3,0],[4,5]]`: Frobenius 7,0711, ord=2 6,7082 (= σ₁), 'nuc' 8,9443 (= σ₁ + σ₂); `dim=-1` → norma per baris [3; 6,4031]. Jebakan: pada tensor `(B,T,d)` tanpa `dim` hasilnya **satu skalar** untuk seluruh tensor (dicek: `ones(2,3,4)` → 4,899), bukan norma per token. Docstring menyarankan `torch.linalg.vector_norm`/`matrix_norm` karena lebih jelas.

**6. `torch.nn.functional.cosine_similarity`** — `cosine_similarity(x1, x2, dim=1, eps=1e-8) -> Tensor`

| Parameter | Tipe | Default | Arti |
|---|---|---|---|
| x1, x2 | Tensor | — | harus bisa dibroadcast ke shape bersama |
| dim | int | 1 | sumbu tempat cosine dihitung (di shape bersama); sumbu ini hilang dari keluaran |
| eps | float | 1e-8 | pembatas bawah **tiap** norma |

Rumus docstring: \(\dfrac{x_1\cdot x_2}{\max(\lVert x_1\rVert_2,\epsilon)\cdot\max(\lVert x_2\rVert_2,\epsilon)}\). Perilaku dicek: vektor nol → 0; dua vektor identik sepanjang 1e-9 → **0,01**, bukan 1 (norma dijepit ke 1e-8); sepanjang 1e-5 → 1. Jebakan: default `dim=1` → IndexError pada tensor 1D, dan salah sumbu pada `(B,T,d)`; selalu tulis `dim=-1`. Trik matriks kemiripan: `F.cosine_similarity(A[:, None, :], B[None, :, :], dim=-1)` → `(nA, nB)` (dicek: `(5,1,4)` vs `(1,3,4)` → `(5,3)`).

**7. `torch.nn.functional.normalize`** — `normalize(input, p=2.0, dim=1, eps=1e-12, out=None) -> Tensor` (signature Python ber-anotasi dari `inspect`)

| Parameter | Tipe | Default | Arti |
|---|---|---|---|
| input | Tensor | — | shape apa pun |
| p | float | 2.0 | eksponen norma \(L_p\) |
| dim | int atau tuple | 1 | sumbu yang direduksi |
| eps | float | 1e-12 | pembatas bawah norma |
| out | Tensor | None | bila dipakai, operasi tidak bisa didiferensialkan |

Rumus: \(v/\max(\lVert v\rVert_p,\epsilon)\). Return: shape sama dengan input. Jebakan: default `dim=1` menormalkan sepanjang T pada `(B,T,d)` tanpa error (contoh §4.1b) dan IndexError pada tensor 1D; vektor nol tetap nol (tidak NaN).

**8. `torch.linalg.svd`** — `linalg.svd(A, full_matrices=True, *, driver=None, out=None) -> (Tensor, Tensor, Tensor)`

| Parameter | Tipe | Default | Arti |
|---|---|---|---|
| A | Tensor float/complex `(*, m, n)` | — | boleh ber-batch |
| full_matrices | bool | True | True = SVD penuh (U m×m, Vh n×n); False = reduced (U m×k, Vh k×n) |
| driver | str | None | hanya untuk CUDA/cuSOLVER (`gesvd`, `gesvdj`, `gesvda`); diabaikan di CPU kursus ini |
| out | tuple | None | — |

Return: named tuple `(U, S, Vh)`; S real, **menurun**; singular vector kiri = kolom U, kanan = **baris Vh**. Jebakan: (1) mengembalikan `Vh` = \(V^\top\), bukan V — rekonstruksi `U[:, :k] @ torch.diag(S[:k]) @ Vh[:k]`; (2) default `full_matrices=True` memboroskan memori untuk matriks persegi panjang (768×3072 → Vh 3072×3072 = 9.437.184 angka vs 2.359.296 pada reduced); (3) U dan V tidak unik (tanda bisa terbalik, berbeda antar perangkat); (4) gradien lewat U/Vh tidak stabil bila singular value berdekatan — pakai `torch.linalg.svdvals` bila hanya butuh S; (5) input integer ditolak. `torch.svd` lama masih ada di 2.16.0 tetapi docstring-nya menyatakan "deprecated in favor of torch.linalg.svd" dan mengembalikan V (n×k) secara default, konvensi yang berbeda; tidak ada warning saat dipanggil (dicek).

**9. `torch.Tensor.reshape`** — `reshape(*shape) -> Tensor`

| Parameter | Tipe | Default | Arti |
|---|---|---|---|
| shape | tuple int atau int… | — | shape baru; satu sumbu boleh `-1` (disimpulkan) |

Return: tensor dengan data dan jumlah elemen sama; **view bila shape kompatibel dengan stride**, salinan bila tidak (dicek dengan `data_ptr()`). Error: `shape '[-1, 5]' is invalid for input of size 12`. Saudara: `view` (tidak pernah menyalin; gagal pada tensor non-contiguous), `flatten`, `unflatten`. Jebakan utama: `reshape` tidak memindahkan sumbu (§2.4).

**10. `torch.Tensor.permute`** — `permute(*dims) -> Tensor`

| Parameter | Tipe | Default | Arti |
|---|---|---|---|
| dims | torch.Size, int…, tuple, list | — | urutan baru sumbu; panjang = `ndim` |

Return: **view** dengan sumbu ditukar (stride ditukar, data tidak disalin), biasanya non-contiguous. Error panjang salah (teks asli torch 2.16.0): `permute(sparse_coo): number of dimensions in the tensor input does not match the length of the desired ordering of dimensions i.e. input.dim() = 3 is not equal to len(dims) = 2`. `transpose(i, j)` = kasus khusus dua sumbu; `.T` pada 2D. Setelah `permute`, `view` gagal; pakai `reshape` atau `.contiguous().view(...)`.

**11. `torch.broadcast_shapes`** — `broadcast_shapes(*shapes) -> Size` (`inspect`: `(*shapes)`)

| Parameter | Tipe | Default | Arti |
|---|---|---|---|
| *shapes | torch.Size / tuple | — | shape yang ingin dibroadcast |

Return: `torch.Size` hasil broadcast; setara `torch.broadcast_tensors(*map(torch.empty, shapes))[0].shape` tanpa membuat tensor. Contoh docstring: `torch.broadcast_shapes((2,), (3, 1), (1, 1, 1))` → `torch.Size([1, 3, 2])`. Error: `RuntimeError: Attempting to broadcast a dimension of length 2 at -1! Mismatching argument at index 1 had (3, 2); but expected shape should be broadcastable to [2, 3]`. Cocok untuk `assert` di kode dan untuk vektor uji lab.

**12. `einops.rearrange`** — `rearrange(tensor: Union[Tensor, List[Tensor]], pattern: str, **axes_lengths: Any) -> Tensor` (einops 0.8.2)

| Parameter | Tipe | Default | Arti |
|---|---|---|---|
| tensor | tensor atau list tensor | — | list = ditumpuk dulu sebagai sumbu pertama |
| pattern | str | — | `'kiri -> kanan'`, nama sumbu dipisah spasi, `( )` sumbu gabungan |
| **axes_lengths | int | — | ukuran sumbu yang tidak bisa disimpulkan, mis. `h=8` |

Return: tensor dengan backend yang sama (torch → torch). Menggantikan transpose, reshape, squeeze, unsqueeze, stack, concatenate (docstring). Dicek: `rearrange(x, 'b t (h d) -> b h t d', h=2)` = `x.view(1,3,2,4).transpose(1,2)`; list dua tensor (3,4) dengan `'n a b -> a (n b)'` → (3,8). Error: `EinopsError: Error while processing rearrange-reduction pattern "b t (h d) -> b h t d". … Shape mismatch, can't divide axis of length 8 in chunks of 3`; `Wrong shape: expected 4 dims. Received 3-dim tensor.` Fungsi lain di paket: `reduce`, `repeat`, `einsum`, `pack`, `unpack`, `parse_shape`. Dokumentasi: https://einops.rocks dan README GitHub.

## 5. Angka penting & praktik industri

**Dimensi nyata (bersumber).**

| Model | d (hidden) | head × dim head | V | Konteks | Sumber, tanggal |
|---|---|---|---|---|---|
| model 260 ribu parameter (`stories260K`) | 64 | 8 × 8 (4 KV head) | 512 | 512 | FACTS §3 [primer] |
| GPT-2 small | 768 | 12 × 64 | 50.257 | 1.024 | `openai-community/gpt2` config.json, dicek 2026-12-24 |
| Qwen3-8B | 4.096 | 32 × 128 (8 KV head) | 151.936 | — | `Qwen/Qwen3-8B` config.json, dicek 2026-12-24 (36 layer, intermediate 12.288) |

Nilai d pada tabel simulasi (768, 4.096) dipilih karena sama dengan dua model nyata di atas.

**Biaya hitung (dihitung).**
- Kali-tambah \((m\times n)(n\times k)\) = \(mnk\); FLOPs ≈ \(2mnk\).
- GPT-2 small per token: logit 38.597.376; semua layer linear + logit 123.532.032 kali-tambah.
- Skor attention satu head: \(T^2\cdot d_h\) kali-tambah (GPT-2: T = 1.024, d_h = 64 → 67.108.864 per head per layer). Rincian kompleksitas attention milik M10/M17.

**Penghematan low-rank (dihitung).**

| Matriks | Penuh | Rank r | Angka low-rank | Persen |
|---|---|---|---|---|
| 768 × 768 | 589.824 | 8 | 12.288 | 2,08 % |
| 4.096 × 4.096 | 16.777.216 | 8 | 65.536 | 0,39 % |
| 4.096 × 4.096 | 16.777.216 | 64 | 524.288 | 3,13 % |
| 64 × 64 (gambar) | 4.096 | 8 | 1.024 | 25 % |

**Garis dasar cosine acak** (untuk membaca angka cosine; dari simulasi §2.6): sd = 0,577 (d = 3), 0,100 (100), 0,036 (768), 0,016 (4.096).

**Presisi numerik.**
- Default dtype PyTorch `float32`; NumPy `float64`. Angka lab dan selftest sebaiknya dihitung `Float64`.
- Dalam `float32`, \(\sqrt{2-2\cos}\) untuk dua vektor ternormalisasi yang identik menghasilkan 0,000345, bukan 0 (dicek; cancellation). Hitung jarak langsung dari selisih vektor.
- `acos` butuh nilai di [−1, 1]; jepit dulu (pembulatan bisa menghasilkan 1,0000001).

**Praktik industri (aturan praktis, bukan fakta bersumber).**
1. Untuk pencarian cosine: normalisasi sekali saat menyimpan, lalu pakai dot product (lebih murah dan peringkatnya sama). Rincian vector database di M28.
2. Selalu tulis `dim=-1` untuk `normalize`, `cosine_similarity`, `softmax`, `mean`, dan selalu `keepdim=True` bila hasilnya dikurangkan atau dibagikan kembali.
3. Pakai `einsum` atau `einops.rearrange` untuk operasi multi-sumbu supaya nama sumbu terbaca; pakai `assert x.shape == (B, T, d)` di setiap tahap kode baru.
4. Pakai `torch.linalg.*` (bukan `torch.norm`/`torch.svd` yang docstring-nya menyatakan deprecated) dan `full_matrices=False` untuk matriks besar.
5. Bandingkan cosine dengan garis dasar \(1/\sqrt d\) sebelum menyimpulkan "mirip".

## 6. Perkembangan terbaru 2025–2026

Modul fondasi; matematikanya tidak berubah. Yang relevan:

| Tanggal | Hal | Sumber primer | Mengapa penting |
|---|---|---|---|
| 2025-02-09 dan 2026-01-26 | einops 0.8.1 dan 0.8.2 dirilis; 0.8.2 terpasang di venv | PyPI JSON `einops` (upload_time) | versi `rearrange` yang dikutip |
| 2025-03-25 | Gemma 3 Technical Report: "we replace the soft-capping of Gemma 2 with QK-norm" | arXiv 2503.19786 | normalisasi q dan k sebelum dot product menjadi praktik arsitektur; jembatan dot ↔ cosine (M12, M17) |
| 2025-05-14 | Qwen3 Technical Report: menghapus QKV-bias Qwen2 dan "introduce QK-Norm (Dehghani et al., 2023)" | arXiv 2505.09388 | idem |
| 2026-02-19 | *High-Dimensional Probability* edisi kedua terbit (Vershynin) | halaman buku penulis | spesifikasi mengutip edisi 2018; edisi baru tersedia gratis |
| 2026-12-17 | torch 2.16.0; `torch.svd` dan `torch.norm` masih ada tetapi docstring menyatakan deprecated; `F.normalize` kini punya signature Python ber-anotasi dengan `out` | FACTS §2 + introspeksi | kartu fungsi memakai `torch.linalg.*` |
| 2026 | Dokumentasi NumPy terkini berlabel "NumPy v2.5 Manual"; aturan broadcasting tidak berubah | numpy.org | kutipan aturan |

Tidak ada temuan 2025–2026 yang mengubah isi matematika modul ini.

## 7. Spesifikasi lab interaktif

Semua angka di bawah dihitung dengan Python (NumPy 2.5.5/torch 2.16.0) dan ada di sidecar `research/data/R02-vektor-ruang.json`. Toleransi selftest yang disarankan: 1e-6 untuk aritmetika biasa, 1e-4 untuk SVD Jacobi, 1e-9 untuk paritas RNG bila memakai `Float64Array`.

### 7.1 `lab-vektor-3d` — Panah di Ruang 3D (3D)

**Tujuan.** Merasakan jumlah, selisih, norma, sudut, dot product, dan proyeksi sebagai benda yang bisa diseret. **Yang harus disadari:** dot product besar berarti searah *dan* panjang, bukan hanya searah.

**Data.** Default \(\mathbf a=(1,2,2)\), \(\mathbf b=(2,-1,2)\), opsional \(\mathbf c=(2,-2,1)\). Ketiganya ber-norma 3 dan \((1,2,2),(2,1,-2),(2,-2,1)\) saling tegak lurus (dipakai preset). Ruang ±5 per sumbu, grid lantai z = 0.

**Algoritme.**
```text
s = a + b ; dlt = a - b ; na = |a| ; nb = |b| ; dot = Σ a_i b_i
jika na == 0 atau nb == 0: cos = sudut = proj = "—"
jika tidak: cos = clamp(dot/(na*nb), -1, 1) ; sudut = acos(cos)·180/π
            proj = (dot / (nb*nb)) * b ; perp = a - proj      # perp·b ≈ 0
gambar: panah a (cyan), b (jingga), opsional c; mode "jumlah": panah s dari asal + b ditempel di ujung a;
        mode "selisih": panah dari ujung b ke ujung a; mode "proyeksi": titik proj di garis b,
        garis putus ujung-a → proj (sudut siku), busur sudut di asal.
```

**Kontrol.** Seret ujung panah (snap 0,5 bisa dimatikan); input angka per komponen (−5…5, langkah 0,5); preset {default, tegak lurus, searah pendek, miring panjang, berlawanan, sumbu x}; mode {jumlah, selisih, proyeksi}; tombol "kembali ke sudut awal".

**Visual.** `V3.arrows` dari titik asal, label komponen di ujung, readout: \(\mathbf a+\mathbf b\), \(\mathbf a-\mathbf b\), \(\lVert\mathbf a\rVert\), \(\lVert\mathbf b\rVert\), dot, cos, sudut, proj. Pita kecil "dot = |a| × |b| × cos" yang mengisi angka langsung. Fallback teks bila WebGL tidak ada.

**Vektor uji** (a = (1, 2, 2) tetap):

| Preset | b | a+b | dot | cos | sudut | proj a→b |
|---|---|---|---|---|---|---|
| default | (2,−1,2) | (3,1,4), norma 5,09902 | 4 | 0,444444 | 63,6122° | (0,888889; −0,444444; 0,888889) |
| tegak lurus | (2,1,−2) | norma 4,242641 | 0 | 0 | 90° | (0,0,0) |
| searah pendek | (0,5;1;1) | norma 4,5 | 4,5 | 1 | 0° | (1,2,2) |
| miring panjang | (6,−3,6) | norma 10,677078 | 12 | 0,444444 | 63,6122° | (0,888889; −0,444444; 0,888889) |
| berlawanan | (−1,−2,−2) | (0,0,0) | −9 | −1 | 180° | (1,2,2) |
| sumbu x | (1,0,0) | norma 3,464102 | 1 | 0,333333 | 70,528779° | (1,0,0) |

Baris "searah pendek" vs "miring panjang" adalah inti insight (dot 4,5 < 12).

**Kasus tepi.** b = 0 → sudut/cos/proyeksi "—", dot 0. Pembulatan: jepit cos sebelum `acos`. Panah sangat pendek (< 0,05) tidak digambar kepalanya.

### 7.2 `lab-dot-cosine` — Dot vs Cosine vs Euclidean (2D)

**Tujuan.** Melihat bahwa tiga ukuran kemiripan bisa memilih juara berbeda. **Yang harus disadari:** memperpanjang vektor mengubah peringkat dot dan Euclidean, tetapi tidak cosine; setelah normalisasi ketiganya setuju.

**Data.** \(\mathbf q=(3,1)\); kandidat A (1,5; 0,5), B (6; 2,5), C (2,8; 1,4), D (4; 4), E (−1; 3), F (0,5; −0,5), G (−3; −1), H (1; 2,5). Slider mengalikan **A** dengan s.

**Algoritme.**
```text
untuk tiap kandidat c (A dikali s): dot = q·c ; cos = dot/(|q||c|) ; euc = |q − c|   # hitung langsung, bukan dari 2−2cos
jika mode "normalisasi semua": q ← q/|q|, c ← c/|c| sebelum menghitung
urutkan: dot menurun, cos menurun, euc menaik; seri dipecah menurut id (alfabet)
```

**Kontrol.** Slider s (0,2–5, langkah 0,1, default 1); toggle "normalisasi semua"; klik kandidat untuk menyorotnya di tiga daftar.

**Visual.** Kanvas 2D: panah q (jingga tebal), delapan panah kandidat berlabel, lingkaran satuan putus-putus (tampil penuh dalam mode normalisasi), garis tipis q→kandidat terpilih (jarak). Di samping: tiga kolom peringkat dengan chip berwarna sama per kandidat dan garis penghubung antar kolom, sehingga perpindahan peringkat terlihat.

**Vektor uji.**

| Kondisi | Peringkat dot | Peringkat cosine | Peringkat Euclid | Nilai A (dot, cos, euc) |
|---|---|---|---|---|
| s = 1 | B, D, C, H, A, F, E, G | A, B, C, D, H, F, E, G | C, A, H, F, D, B, E, G | 5; 1; 1,581139 |
| s = 0,5 | B, D, C, H, A, F, E, G | A, B, C, D, H, F, E, G | C, A, H, F, D, B, E, G | 2,5; 1; 2,371708 |
| s = 2 | B, D, A, C, H, F, E, G | A, B, C, D, H, F, E, G | A, C, H, F, D, B, E, G | 10; 1; 0 |
| s = 5 | A, B, D, C, H, F, E, G | A, B, C, D, H, F, E, G | C, H, F, D, B, E, A, G | 25; 1; 4,743416 |
| normalisasi | A, B, C, D, H, F, E, G | sama | sama | 1; 1; 0 |

Nilai normalisasi (dot = cos; Euclid): B 0,997334 / 0,073024; C 0,989949 / 0,141778; D 0,894427 / 0,459506; H 0,645942 / 0,841496; F 0,447214 / 1,051462; E 0 / 1,414214; G −1 / 2. Cek: euc = \(\sqrt{2-2\cos}\).

**Kasus tepi.** Seri: dot A = dot B di s = 4,1 (20,5) dan dot A = dot D di s = 3,2 (16); pakai id untuk memecah seri dan hindari s tersebut di selftest. Euclid A = 0 di s = 2 (A = q).

### 7.3 `lab-matriks-transformasi` — Matriks Mengubah Ruang (3D)

**Tujuan.** Melihat matriks sebagai gerakan seluruh ruang, komposisi yang urutannya penting, dan rank yang menggepengkan. **Yang harus disadari:** \(AB\neq BA\), dan rank turun membuat informasi hilang secara permanen.

**Data.** Delapan titik sudut kubus \(\{-1,1\}^3\), grid garis x, y, z ∈ {−2,…,2}, tiga panah basis, titik uji \(\mathbf p=(1,2,3)\). Preset (sidecar `lab_matriks_transformasi.preset`): identitas; rotasi z 45° dan 90°; skala diag(2; 0,5; 1) dan diag(2,2,2); geser xy \(\begin{pmatrix}1&1&0\\0&1&0\\0&0&1\end{pmatrix}\); proyeksi xy diag(1,1,0); proyeksi ke bidang \(x+y+z=0\) \(P=I-\tfrac13\mathbf 1\mathbf 1^\top\); refleksi z diag(1,1,−1); rank-1 \(\tfrac13\mathbf 1\mathbf 1^\top\).

**Algoritme.**
```text
M(t) = (1 − t)·I + t·M                      # animasi; BUKAN rotasi sejati di tengah jalan
titik' = M(t) · titik  (IMG.la.mv) ; det = IMG.la.det(M) ; volume kubus' = |det| · 8
rank = jumlah σ_i > 1e-9·σ_1 dari IMG.la.svd(M)
mode komposisi: pilih A dan B dari preset; tampilkan A·B dan B·A berdampingan (IMG.la.mul),
                terapkan pada e2 dan kubus; tombol "tukar urutan"
mode "informasi hilang" (bila rank < 3): pilih dua titik berbeda yang jatuh ke bayangan sama
```

**Kontrol.** 9 sel matriks yang bisa disunting (−3…3, langkah 0,1); slider t (0–1, default 1); dropdown preset; mode komposisi (A, B, tukar); toggle grid/kubus/basis; tombol sudut awal.

**Visual.** Grid tipis, kubus transparan dengan isi berwarna, panah basis \(e_1,e_2,e_3\) dan bayangannya (kolom matriks diberi label "kolom 1/2/3"), readout det, rank, volume. Saat rank 2, kubus menjadi lembaran; saat rank 1, menjadi garis.

**Vektor uji** (\(\mathbf p=(1,2,3)\)):

| Preset | \(M\mathbf p\) | det | rank |
|---|---|---|---|
| rotasi z 45° | (−0,707107; 2,12132; 3) | 1 | 3 |
| rotasi z 90° | (−2; 1; 3) | 1 | 3 |
| skala (2; 0,5; 1) | (2; 1; 3) | 1 | 3 |
| geser xy | (3; 2; 3) | 1 | 3 |
| proyeksi xy | (1; 2; 0) | 0 | 2 |
| proyeksi bidang x+y+z=0 | (−1; 0; 1) | 0 | 2 |
| refleksi z | (1; 2; −3) | −1 | 3 |
| rank-1 ke garis | (2; 2; 2) | 0 | 1 |

Komposisi A = rotasi z 90°, B = geser xy: \(AB\mathbf e_2=(-1,1,0)\), \(BA\mathbf e_2=(-1,0,0)\). Konvensi label di lab: \(AB\) berarti \(B\) diterapkan dulu (geser lalu rotasi), \(BA\) berarti rotasi lalu geser. Interpolasi rotasi 90° di t = 0,5: det 0,5. Informasi hilang: \(P(1,1,1)=P(2,2,2)=(0,0,0)\); \(P(1,0,0)=P(2,1,1)=(0{,}666667;\,-0{,}333333;\,-0{,}333333)\).

**Kasus tepi.** Matriks singular saat disunting: det tampil 0 (bukan −0); rank dihitung dengan ambang relatif; t = 0 selalu identitas. Teks penjelasan untuk det yang turun selama interpolasi rotasi.

### 7.4 `lab-shape-einsum` — Shape & Einsum Calculator (2D, kalkulator)

**Tujuan.** Menentukan shape hasil tanpa menjalankan kode dan memahami pesan error. **Yang harus disadari:** sumbu yang "hilang" dari keluaran einsum adalah sumbu yang dijumlahkan; broadcasting menyejajarkan dari kanan.

**Data.** Kasus dan preset di sidecar `lab_shape_einsum.kasus` (21 kasus, termasuk pesan error asli torch 2.16.0). Preset LLM: proyeksi logit `(2,5,64) @ (64,512)`; skor attention `bhtd,bhsd->bhts`; jumlah berbobot `bhts,bhsd->bhtd`; pecah head `view(2,5,8,8)` lalu `transpose(1,2)`; gabung head `bhtd,hde->bte`; logit GPT-2 `(1,1024,768) @ (768,50257)`.

**Algoritme.**
```text
parse shape "2,5,64" → [2,5,64] ; "" → [] (skalar)
op "@": tolak 0-dim; 1D kiri → [1]+s (buang lagi), 1D kanan → s+[1] (buang lagi);
        cek s_a[-1] == s_b[-2] (else error "sumbu dalam tidak cocok");
        batch = broadcast(s_a[:-2], s_b[:-2]); hasil = batch + [s_a[-2], s_b[-1]]; ops = Π(batch)·n·m·p
op "+": hasil = broadcast(s_a, s_b) (algoritme §2.4); gagal → tunjuk sumbu (indeks negatif)
op einsum: pisah "->"; tiap operand: hitung label (tanpa '...': jumlah label harus = ndim);
        label berulang dalam satu operand → ukuran harus sama (diagonal);
        ukuran per label: kumpulkan; harus sama atau 1 (broadcast) else error;
        keluaran = bagian setelah "->" atau label yang muncul tepat sekali, diurutkan alfabetis;
        dijumlah = label input yang tidak ada di keluaran; ops = Π ukuran semua label
tampilkan pesan error versi Indonesia + teks asli PyTorch (dari tabel kasus)
```

**Kontrol.** Pilihan operasi (@, + broadcasting, einsum, reshape/permute); dua (atau tiga) kotak shape; kotak string einsum; dropdown preset; tombol "acak soal".

**Visual.** Shape digambar sebagai deret kotak berlabel, **rata kanan** untuk broadcasting (G4), garis vertikal menghubungkan sumbu yang dibandingkan (hijau = cocok, kuning = dibroadcast dari 1, merah = gagal); untuk einsum, label yang dijumlahkan dicoret dan diberi Σ; kotak hasil + jumlah kali-tambah.

**Vektor uji** (dari sidecar):

| Masukan | Hasil | Dijumlah | Kali-tambah |
|---|---|---|---|
| `(2,5,64) @ (64,512)` | (2,5,512) | d | 327.680 |
| `(4,1,2,3) @ (5,3,6)` | (4,5,2,6) | m | 720 |
| `(10,3,4) @ (4,)` | (10,3) | — | — |
| `(2,3) @ (4,3)` | error `mm: mat1 and mat2 shapes cannot be multiplied (2x3 and 4x3)` | — | — |
| `(8,1,6,1) + (7,1,5)` | (8,7,6,5) | — | — |
| `(2,3) + (3,2)` | error di sumbu −1 (3 vs 2) | — | — |
| `bhtd,bhsd->bhts` (2,4,5,8),(2,4,5,8) | (2,4,5,5) | d | 1.600 |
| `bhtd,hde->bte` (2,4,5,8),(4,8,32) | (2,5,32) | h, d | 10.240 |
| `ij,jk->ik` (2,3),(4,5) | error label j: 4 vs 3 | — | — |
| `ba` (1,3) | (3,1) | — | — |

**Kasus tepi.** Shape kosong (skalar) dibroadcast ke apa pun; ukuran 0 (`(0,)` vs `(2,2)` tidak broadcastable, contoh dokumen PyTorch); label huruf besar; spasi; ellipsis (cukup dukung `...` di depan); label keluaran yang tidak ada di input → error.

### 7.5 `lab-svd-lowrank` — SVD & Aproksimasi Rank-k (2D)

**Tujuan.** Melihat bahwa SVD mengurutkan "arah penting" dan bahwa beberapa arah pertama sering memuat hampir seluruh matriks. **Yang harus disadari:** sebagian kecil arah sering memuat sebagian besar isi matriks.

**Data** (semua dari rumus):
- Matriks 2×3 \(\begin{pmatrix}3&2&2\\2&3&-2\end{pmatrix}\).
- "Rating film" 6×5: `[[5,5,0,0,1],[4,5,1,0,0],[5,4,0,1,0],[0,1,5,4,4],[1,0,4,5,5],[0,0,5,5,4]]`.
- Gambar rumah 64×64, nilai [0, 1], indeks baris r dan kolom c bilangan bulat 0…63, dicat berurutan (yang belakangan menimpa): latar 0,15 → atap: 14 ≤ r ≤ 29 dan |c − 26| ≤ r − 14 → 0,55 → badan: 30 ≤ r ≤ 55 dan 12 ≤ c ≤ 40 → 0,75 → pintu: 42 ≤ r ≤ 55 dan 22 ≤ c ≤ 29 → 0,35 → matahari: (r − 14)² + (c − 48)² ≤ 81 → 0,95 → tanah: r ≥ 56 → 0,40.
- Opsional: komponen terpisah (persegi panjang, papan catur, lingkaran, segitiga) untuk menunjukkan rank 1, 1, 7, 16.

**Algoritme.**
```text
{U, S, V} = IMG.la.svd(A)          # S menurun; V (bukan Vh) di IMG.la
A_k = IMG.la.lowRank({U,S,V}, k)
errF_rumus = sqrt(Σ_{i>k} S_i^2) ; errF_langsung = ||A − A_k||_F (keduanya ditampilkan, harus sama)
energi = Σ_{i≤k} S_i^2 / Σ S_i^2 ; disimpan = k·(m+n) dibanding m·n
```

**Kontrol.** Pilihan matriks; slider k (1…min(m, n), default 2 untuk gambar); toggle skala log pada grafik σ; toggle tampil residu.

**Visual.** Batang singular value (batang ke-1…k disorot), tiga heatmap berdampingan (asli, rekonstruksi rank-k, residu dengan skala warna simetris), readout error Frobenius, energi, angka disimpan. Untuk gambar: pratinjau tiap lapisan rank-1 \(\sigma_i\mathbf u_i\mathbf v_i^\top\) (opsional).

**Vektor uji.**
- 2×3: S = (5, 3); \(A_1\) = [[2,5; 2,5; 0], [2,5; 2,5; 0]]; error k = 1 = 3; energi k = 1 = 0,735294.
- Rating: S = (14,002379; 11,14301; 2,068133; 1,220459; 0); error k = 1: 11,398832, k = 2: 2,401394, k = 3: 1,220459; energi kumulatif k = 2: 0,982311.
- Gambar: piksel (0,0) = 0,15; (14,48) = 0,95; (20,26) = 0,55; (45,25) = 0,35; (35,15) = 0,75; (60,10) = 0,40; jumlah piksel 1.454,8; norma Frobenius 28,544001; rank 24.
- Gambar: σ₁ = 24,723485, σ₂ = 12,611766; error k = 1: 14,265668; k = 2: 6,667281; k = 8: 2,236569; energi k = 1: 0,750222, k = 8: 0,99386; error relatif k = 8: 0,078355; disimpan k = 8: 1.024 dari 4.096.

**Kasus tepi.** Tanda kolom U/V bisa berbeda dari NumPy: bandingkan S, \(A_k\), dan error, jangan bandingkan U/V langsung. k = 0 → rekonstruksi nol, error = \(\lVert A\rVert_F\). Waktu `IMG.la.svd` 64×64 perlu diukur (dokumentasi IMG: efisien sampai ±192×192); hitung sekali lalu cache.

### 7.6 `lab-dimensi-tinggi` — Hampir Ortogonal di Dimensi Tinggi (2D, simulasi)

**Tujuan.** Melihat histogram cosine menyempit dan norma terkonsentrasi saat d naik. **Yang harus disadari:** di 768 dimensi ada ruang untuk jauh lebih banyak arah "hampir tegak lurus" daripada jumlah dimensinya.

**Data.** Vektor Gaussian dari RNG bersama `IMG.rng(seed)` (mulberry32 + Box–Muller dengan spare; replika Python `vai_rng.py`). Urutan pembangkitan **wajib**: untuk vektor i = 0…N−1, komponen j = 0…d−1: `x[i][j] = rng.normal()`. Simpan sebagai `Float64Array` untuk paritas ketat. Tabel acuan Python N = 2.000 (§2.6) ditampilkan di samping sebagai "hasil Python, N = 2.000".

**Algoritme.**
```text
X = N×d normal ; n_i = |x_i| ; u_i = x_i / n_i
P_maks = 50.000 pasangan: bila N(N−1)/2 ≤ P_maks → semua pasangan, jika tidak → sampel P_maks pasangan (i<j) dengan rng terpisah
cos_ij = u_i · u_j ; histogram cos pada rentang ±max(5/√d, ...) dibatasi [−1,1]
kurva teori: f(c) = K_d (1−c²)^((d−3)/2), log K_d = lgamma(d/2) − ½ log π − lgamma((d−1)/2)
readout: sd terukur, 1/√d, rasio; jumlah & persen pasangan |cos| < ambang; maks |cos| dan sudut minimum
histogram norma n_i dengan garis √d dan pita ±0,707
```
Anggaran: N·d ≤ 4·10⁶ (mis. d = 4.096 → N ≤ 976); semua pasangan untuk N = 2.000 dan d = 4.096 butuh ±8,2·10⁹ kali-tambah, terlalu berat untuk interaksi < 100 ms. Kerjakan bertahap per frame dan bisa dibatalkan (MEDIA-PLAN §9).

**Kontrol.** Slider d skala log {2, 3, 5, 10, 20, 50, 100, 200, 500, 768, 1.000, 2.048, 4.096}; slider N (10…2.000, dibatasi anggaran); ambang |cos| (0,05…0,5, default 0,1); seed; tombol "tabel Python".

**Visual.** Dua histogram (cosine dan norma) dengan kurva teori; garis vertikal ±1/√d; readout besar "N vektor, d dimensi, maks |cos| = …, sudut ≥ …°". Catatan saat d = 2: kurva arcsine tak hingga di ±1 (potong tampilannya).

**Vektor uji** (paritas RNG; nilai dari Python dengan `vai_rng.Rng`):

| Seed, N, d | x₀[0..2] / norma x₀ | cos(x₀,x₁) | sd cos | maks \|cos\| | rata-rata norma |
|---|---|---|---|---|---|
| 42, 50, 3 | (−0,956162229384149; 0,3220702493215296; −0,2730261048826104) / 1,045236197 | −0,017501153 | 0,570494337 | 0,999536903 | 1,638393249 |
| 42, 50, 768 | sama untuk 3 komponen pertama / 27,371141452 | 0,078286755 | 0,035523406 | 0,120496404 | 27,758315509 |
| 7, 100, 100 | (2,759372987028844; 1,131981118666697; −0,06805135650735404) / 9,95862123 | −0,09939955 | 0,099724564 | 0,377693852 | 10,064164825 |
| 2026, 20, 4096 | (−0,45067795145129336; 1,1704758953315082; −0,6690671777594877) / 64,261872804 | −0,002655013 | 0,016312752 | 0,046470221 | 64,13450413 |

Enam normal pertama seed 42: −0,956162229384149; 0,3220702493215296; −0,2730261048826104; −0,4946727576767142; −1,8416271847835968; −0,310605739735128. Tiga uniform pertama seed 42: 0,6011037519201636; 0,44829055899754167; 0,8524657934904099. Konstanta kurva: K₃ = 0,5; K₁₀ = 1,164105; K₁₀₀ = 3,959415; K₇₆₈ = 11,045012; K₄₀₉₆ = 25,527631. "sd cos" di tabel memakai simpangan baku populasi (`np.std`, ddof 0) atas semua pasangan.

**Kasus tepi.** N = 2 → satu pasangan, sd tidak bermakna (tampilkan "—"); d = 2 histogram berbentuk U; pembulatan Float32 → toleransi 1e-5; ambang 0 → 0 pasangan.

## 8. Spesifikasi gambar, diagram & storyboard video

Semua diagram digambar sendiri sebagai SVG (`figure.fig > svg.dg`) dengan warna dari variabel tema (MEDIA-PLAN §2: embedding cyan, attention ungu, FFN/linear hijau, logit jingga, error merah). Angka yang tampil sudah dihitung (sidecar).

**G1 — Vektor sebagai daftar angka dan sebagai panah.** Dua panel berdampingan dengan isi sama.
- Kiri: kotak vektor kolom \(\begin{pmatrix}3\\4\end{pmatrix}\) dan tulisan `v = (3, 4)`, dengan label "komponen 1 = 3", "komponen 2 = 4".
- Kanan: bidang grid −1…5, panah dari asal ke (3, 4); garis putus horizontal 3 dan vertikal 4; label panjang \(\lVert v\rVert=5\); vektor satuan (0,6; 0,8) digambar tipis.
- Strip bawah (opsional): deret 768 sel berwarna tanpa angka, berlabel "vektor sebuah token di GPT-2 small: d = 768 (tidak bisa digambar sebagai panah, aturannya sama)". Jangan menuliskan nilai embedding nyata; ini ilustrasi.
- Keterangan: "Daftar angka dan panah adalah dua cara melihat benda yang sama."

**G2 — Dot product secara geometri: proyeksi dan sudut.**
- Panel utama: \(\mathbf a=(2,1)\), \(\mathbf b=(1,3)\), busur θ = 45°. Titik proyeksi (0,5; 1,5) di garis b, garis putus dari ujung a ke titik itu dengan tanda siku, ruas bayangan ditebalkan dan dilabeli "proyeksi skalar = 5/√10 ≈ 1,581".
- Persamaan di bawah: \(\mathbf a\cdot\mathbf b=2\cdot1+1\cdot3=5=\underbrace{1{,}581}_{\text{bayangan}}\times\underbrace{3{,}162}_{\lVert\mathbf b\rVert}=\sqrt5\cdot\sqrt{10}\cdot\cos45°\).
- Tiga panel kecil: sudut lancip (dot > 0), siku (dot = 0), tumpul (dot < 0).
- Diadaptasi dari penjelasan umum proyeksi (mis. MML bab 3); gambar sendiri.

**G3 — Perkalian matriks: baris kali kolom, dengan shape di tiap sisi.**
- \(A=\begin{pmatrix}1&2&3\\4&5&6\end{pmatrix}\) (2×3) kali \(B=\begin{pmatrix}1&0&2&1\\0&1&1&2\\1&1&0&1\end{pmatrix}\) (3×4) = \(C=\begin{pmatrix}4&5&4&8\\10&11&13&20\end{pmatrix}\) (2×4) [dihitung].
- Sorot baris 1 A dan kolom 2 B, panah ke \(C_{12}=1\cdot0+2\cdot1+3\cdot1=5\).
- Shape ditulis di tiap sisi: "(2 × **3**) · (**3** × 4) → (2 × 4)"; angka 3 yang sama dilingkari lalu dicoret ("dimakan"). Catatan "kali-tambah = 2·3·4 = 24".
- Strip bawah: `(B, T, d) @ (d, V) → (B, T, V)` dengan kotak batch yang "ikut" dan d yang dicoret.

**G4 — Aturan broadcasting: tiga contoh, satu yang gagal.** Shape ditulis rata kanan dalam kolom-kolom sumbu.
1. `(2, 5, 64) + (64,) → (2, 5, 64)`: sumbu kosong di kiri diisi 1 (abu-abu), lalu "direntangkan"; label "bias per fitur".
2. `(3, 1) + (1, 4) → (3, 4)`: gambar grid 3×4 hasil jumlah luar dari kolom dan baris.
3. `(2, 3) + (3, 2)` ✗: sumbu paling kanan 3 vs 2 diberi tanda merah, teks pesan asli `The size of tensor a (3) must match the size of tensor b (2) at non-singleton dimension 1`.
- Kotak aturan: "dari kanan: sama, atau salah satunya 1, atau salah satunya tidak ada → hasil = maksimum".

**G5 — SVD sebagai putar, regangkan, putar.** Empat panel kiri ke kanan dengan \(A=\begin{pmatrix}3&0\\4&5\end{pmatrix}\):
1. Lingkaran satuan dengan \(\mathbf v_1=(0{,}7071;\,0{,}7071)\) dan \(\mathbf v_2=(-0{,}7071;\,0{,}7071)\).
2. Setelah \(V^\top\): \(\mathbf v_1\to\mathbf e_1\), \(\mathbf v_2\to\mathbf e_2\) (putar −45°).
3. Setelah \(\Sigma=\mathrm{diag}(6{,}708;\,2{,}236)\): elips sejajar sumbu.
4. Setelah \(U\): elips terputar; setengah sumbu \(\sigma_1\mathbf u_1=6{,}708\cdot(0{,}3162;\,0{,}9487)\) dan \(\sigma_2\mathbf u_2=2{,}236\cdot(-0{,}9487;\,0{,}3162)\). Ini sama dengan \(A\) yang diterapkan langsung ke lingkaran (panah pintas di atas panel).
- Tanda dipilih sehingga komponen pertama \(\mathbf v_1\) positif (NumPy mengembalikan tanda kebalikannya; keduanya sah). Cek: \(A\mathbf v_1=(2{,}121;\,6{,}364)=6{,}708\,\mathbf u_1\).
- Diadaptasi dari ilustrasi SVD baku (mis. MML bab 4); gambar sendiri.

**G6 — Di mana operasi ini muncul di LLM.** Peta anatomi kursus (M00) dengan label operasi:
- token → **lookup embedding** (ambil baris matriks \(V\times d\)) → vektor `(B,T,d)` [cyan]
- tiap blok: norm (**norma vektor**; RMSNorm membagi dengan \(\lVert x\rVert/\sqrt d\)) → attention [ungu]: Q, K, V = **matmul**; pecah head = **reshape + permute**; skor = **dot product** \(q\cdot k/\sqrt{d_k}\) (`bhtd,bhsd->bhts`); jumlah berbobot = **matmul/einsum**; proyeksi keluaran = **matmul** → residual = **penjumlahan vektor** → FFN [hijau] = dua **matmul** → residual
- norm akhir → unembedding: **logit = dot product** \(\mathbf h\cdot\mathbf w_v\), `(B,T,d) @ (d,V)` [jingga] → sampling
- Label samping bertautan: **low-rank/SVD** → LoRA (M23) dan MLA (M17); **cosine** → retrieval (M28); **hampir ortogonal** → superposition (M42); **PCA = SVD** → M07.

**Storyboard `v-dot-product`** (±90 detik, tanpa suara, narasi teks Indonesia, angka dihitung):

| # | Waktu | Visual | Teks di layar | Data |
|---|---|---|---|---|
| 1 | 0–10 s | dua daftar [2, 1] dan [1, 3] bersebelahan; pasangan komponen menyala bergantian, hasil kali 2 dan 3 jatuh ke penjumlah | "Dot product: kalikan per komponen, lalu jumlahkan." → 5 | (2,1)·(1,3) = 5 |
| 2 | 10–25 s | daftar berubah menjadi panah di grid; busur 45°; bayangan a pada b tumbuh | "5 = bayangan (1,581) × panjang b (3,162)" | proj (0,5; 1,5) |
| 3 | 25–38 s | b berputar pelan mengelilingi asal; readout dot dan cos berubah tanda | "Searah: positif. Tegak lurus: nol. Berlawanan: negatif." | sudut 0°→180° |
| 4 | 38–50 s | a = (1, 2) memanjang ×2 terhadap b = (2, 1); cos tetap 0,8, dot naik 4 → 8 | "Dot = panjang × panjang × keselarasan. Cosine hanya keselarasan." | cos 0,8 |
| 5 | 50–65 s | query q = (2, 1) dan empat key; skor menjadi batang, dibagi √2, lalu softmax | "Skor attention = dot product berskala (M10)" | skor 5; 6; 0; 4,5 → dibagi √2: 3,5355; 4,2426; 0; 3,1820 → softmax 0,2660; 0,5395; 0,0078; 0,1868 |
| 6 | 65–80 s | vektor h = (1, 2) dan empat baris unembedding bertoken Bahasa Mini | "Logit = dot product dengan baris unembedding" | kucing 4, anjing 3, meja 0, lari −2 (ilustratif) |
| 7 | 80–90 s | histogram cosine 2.000 vektor acak di d = 768 menyempit di ±0,1 | "Di 768 dimensi arah acak hampir selalu tegak lurus: dot besar berarti sinyal." | sd 0,0361, maks 0,180 |

Key adegan 5: k₁ = (1, 3), k₂ = (3, 0), k₃ = (−1, 2), k₄ = (1,5; 1,5) [dihitung]. Vektor adegan 6 bersifat ilustratif (bukan bobot model nyata) dan harus diberi label begitu.

## 9. Kesalahan umum, miskonsepsi & tips debugging

**Miskonsepsi wajib (semua dari spesifikasi).**

| Miskonsepsi | Mengapa salah | Bukti angka | Bagian |
|---|---|---|---|
| "Cosine similarity sama dengan dot product." | Sama hanya bila kedua vektor dinormalisasi. | q = (3, 1): dot memilih B (20,5), cosine memilih A (1,0). | `s-dot-cosine`, `lab-dot-cosine` |
| "Ruang 768 dimensi itu seperti 3D, hanya lebih besar." | Sebaran sudut, jarak, dan volume berubah total. | d = 3: cosine acak seragam di [−1, 1]; d = 768: 99,46 % pasangan \|cos\| < 0,1; rasio jarak terjauh/terdekat 23,4 → 1,16. | `s-dimensi-tinggi` |
| "Perkalian matriks bisa ditukar urutannya." | Komposisi transformasi bergantung urutan. | rotasi 90° · shear: \(AB\mathbf e_2=(-1,1,0)\) vs \(BA\mathbf e_2=(-1,0,0)\). | `s-matriks` |
| "`reshape` dan `permute` sama saja selama jumlah elemennya cocok." | `reshape` membaca ulang urutan memori; `permute` menukar sumbu. | `[[0,1,2],[3,4,5]]`: reshape(3,2) → `[[0,1],[2,3],[4,5]]`; permute → `[[0,3],[1,4],[2,5]]`; contoh head §2.4. | `s-shape` |
| "Tiap sumbu embedding punya makna sendiri." | Rotasi ortogonal menjaga semua dot product, jadi sumbu bisa diputar tanpa mengubah hubungan antar vektor. | selisih Gram matrix sebelum/sesudah rotasi ≤ 4,4·10⁻¹⁶; Elhage dkk. 2021: residual stream, key, query, value tanpa privileged basis. | `s-svd`, `s-dimensi-tinggi` |

Nuansa untuk miskonsepsi terakhir: aktivasi dengan nonlinearitas per elemen (neuron MLP), token, dan pola attention **punya** privileged basis (Elhage dkk. 2021). Yang bermakna di embedding dan residual stream adalah **arah**; pembahasan neuron dan fitur di M41–M42.

**Kesalahan umum dan cara memperbaikinya.**
1. `IndexError: Dimension out of range` dari `cosine_similarity`/`normalize` pada tensor 1D → default `dim=1`; tulis `dim=-1`.
2. `F.normalize(x)` pada `(B,T,d)` tidak error tetapi salah sumbu → `dim=-1`; cek `x.norm(dim=-1)` ≈ 1.
3. `torch.dot` pada matriks/batch → pakai `@`, `einsum('...d,...d->...')`, atau `(a*b).sum(-1)`.
4. Tensor integer dari list `[3, 4]` → norma/SVD gagal; tulis `[3., 4.]`.
5. `mat1 and mat2 shapes cannot be multiplied (2x3 and 4x3)` → sumbu dalam tidak sama; sering kurang `.T`.
6. Batch `matmul` tidak cocok (`non-singleton dimension 0`) → periksa sumbu depan; ingat batch dibroadcast.
7. `x - x.mean(-1)` tanpa `keepdim` → error, atau **diam-diam salah** bila B = 1 dan T = d → `keepdim=True`.
8. `x.add_(y)` gagal (`output with shape [3, 1] doesn't match the broadcast shape [3, 4]`) → operasi in-place tidak boleh mengubah shape; pakai `x = x + y`.
9. `view` gagal setelah `transpose` → `reshape` atau `.contiguous().view(...)`.
10. Head tercampur tanpa error → selalu `view(B,T,h,dh).transpose(1,2)`; uji dengan `torch.arange` dan lihat angkanya.
11. Huruf einsum tertukar: `'bhtd,bhsd->bhst'` menghasilkan skor yang **tertranspose** tanpa error → tulis keluaran eksplisit dan cocokkan dengan versi `@` sekali.
12. `torch.linalg.svd` dipakai seolah mengembalikan V → ia mengembalikan `Vh`; rekonstruksi `U[:, :k] @ diag(S[:k]) @ Vh[:k]`.
13. SVD matriks besar kehabisan memori → `full_matrices=False` atau `svdvals`.
14. Tanda singular vector berbeda antara NumPy, PyTorch, dan JavaScript → bandingkan S dan rekonstruksi, bukan U/V.
15. `acos` menghasilkan NaN → cosine sedikit di atas 1 karena pembulatan; jepit ke [−1, 1].
16. Menyimpulkan "mirip" dari cos = 0,2 tanpa melihat dimensi → bandingkan dengan \(1/\sqrt d\).

**Tips debugging shape.**
- Tulis shape sebagai komentar di setiap baris (`# (B, T, d)`), lalu `assert x.shape == (B, T, d)`.
- `torch.broadcast_shapes(a.shape, b.shape)` untuk memeriksa sebelum menjumlahkan.
- Pakai ukuran berbeda untuk tiap sumbu saat menguji (B = 2, T = 5, d = 64): bila T = d, bug broadcasting bisa lolos.
- Uji perpindahan data dengan `torch.arange(n).reshape(...)` karena angkanya mudah dilacak.
- Untuk operasi multi-sumbu, `einops.rearrange` dengan nama sumbu lebih mudah dibaca daripada rantai `view`/`transpose`.

## 10. Bank soal kuis

1. Berapa norma L2 dari \(\mathbf v=(3,4)\)?
   - Opsi: ["7", "5", "25", "12"] · Jawaban: 1
   - Penjelasan: \(\sqrt{3^2+4^2}=\sqrt{25}=5\). Angka 7 adalah norma L1.
2. \(\lVert\mathbf a\rVert=2\), \(\lVert\mathbf b\rVert=3\), dan sudut di antaranya 60°. Berapa \(\mathbf a\cdot\mathbf b\)?
   - Opsi: ["6", "3", "5,2", "0"] · Jawaban: 1
   - Penjelasan: \(2\cdot3\cdot\cos60°=6\cdot0{,}5=3\).
3. Berapa cosine similarity antara \((1,2,2)\) dan \((2,-1,2)\)?
   - Opsi: ["4/9 ≈ 0,444", "4", "0", "1/3"] · Jawaban: 0
   - Penjelasan: dot = 2 − 2 + 4 = 4; kedua norma 3; 4/(3·3) = 4/9. Angka 4 adalah dot product, belum dibagi panjang.
4. Proyeksi vektor \((2,1)\) ke arah \((1,3)\) adalah …
   - Opsi: ["(0,5; 1,5)", "(1,5; −0,5)", "(1; 3)", "(5; 15)"] · Jawaban: 0
   - Penjelasan: \(\frac{5}{10}(1,3)=(0{,}5;\,1{,}5)\). Opsi kedua adalah komponen tegak lurusnya.
5. Semua kandidat dan query dinormalisasi ke panjang 1. Bagaimana peringkat menurut dot, cosine, dan jarak Euclidean?
   - Opsi: ["Ketiganya sama", "Dot berbeda dari cosine", "Euclidean kebalikan dari cosine", "Tergantung panjang vektor"] · Jawaban: 0
   - Penjelasan: dot = cosine untuk vektor satuan, dan \(\lVert x-y\rVert^2=2-2\cos\theta\), sehingga jarak terkecil = cosine terbesar.
6. \(A\) berukuran 2×3 dan \(B\) 3×4. Shape \(AB\) dan jumlah kali-tambahnya?
   - Opsi: ["(2×4), 24", "(3×3), 18", "(2×4), 48", "tidak bisa dikalikan"] · Jawaban: 0
   - Penjelasan: sumbu dalam 3 dimakan; \(m\cdot n\cdot k=2\cdot3\cdot4=24\) kali-tambah (±48 FLOPs bila kali dan tambah dihitung terpisah).
7. Sebuah matriks 3×3 punya determinan 0. Artinya …
   - Opsi: ["semua entrinya kecil", "ia menggepengkan ruang sehingga sebagian informasi hilang dan tidak bisa dibalik", "ia rotasi murni", "ia memperbesar volume"] · Jawaban: 1
   - Penjelasan: det 0 berarti volume menjadi nol: rank < 3, dua masukan berbeda bisa jatuh ke keluaran yang sama, jadi tidak ada invers.
8. Shape hasil `torch.ones(8,1,6,1) + torch.ones(7,1,5)`?
   - Opsi: ["(8, 7, 6, 5)", "error", "(8, 7, 6, 1)", "(7, 8, 6, 5)"] · Jawaban: 0
   - Penjelasan: sejajarkan dari kanan: (8,1,6,1) dan (1,7,1,5); tiap pasangan sama atau salah satunya 1; ambil maksimum.
9. `x = torch.arange(12).reshape(1,3,4)` berisi 3 token, d = 4. Mana yang memecahnya dengan benar menjadi 2 head berukuran 2, shape (1, 2, 3, 2)?
   - Opsi: ["x.view(1,2,3,2)", "x.view(1,3,2,2).transpose(1,2)", "x.reshape(1,2,3,2)", "x.permute(0,2,1).reshape(1,2,3,2)"] · Jawaban: 1
   - Penjelasan: fitur tiap token harus dipecah dulu (T, h, dh), baru sumbu h dipindah ke depan. Opsi lain punya shape yang sama tetapi mencampur token.
10. Persamaan einsum mana yang menghitung skor attention \(QK^\top\) untuk Q dan K berbentuk (b, h, t, d)?
    - Opsi: ["'bhtd,bhsd->bhts'", "'bhtd,bhsd->bhtd'", "'bhtd,bhtd->bht'", "'bhts,bhsd->bhtd'"] · Jawaban: 0
    - Penjelasan: d tidak ada di keluaran, jadi dijumlahkan; t dan s tetap, memberi matriks skor (t × s) per head. Opsi terakhir adalah jumlah berbobot value.
11. Singular value sebuah matriks adalah (5, 3). Berapa error Frobenius aproksimasi rank-1 terbaiknya?
    - Opsi: ["3", "5", "2", "√34"] · Jawaban: 0
    - Penjelasan: Eckart–Young: error = akar jumlah kuadrat singular value yang dibuang = \(\sqrt{3^2}=3\). √34 adalah norma seluruh matriks.
12. Kira-kira berapa simpangan baku cosine antara dua vektor Gaussian acak di d = 768, dan apa artinya?
    - Opsi: ["0,036; cos 0,2 jauh di atas acak", "0,5; hampir semua pasangan mirip", "0,001; cos 0,01 sudah bermakna", "1; cosine tidak berguna"] · Jawaban: 0
    - Penjelasan: \(1/\sqrt{768}\approx0{,}036\) (terukur 0,0361). cos 0,2 ≈ 5,5 simpangan baku, jadi jauh di atas kebetulan.

## 11. Latihan & rancangan kode pendamping

**Latihan praktik.**
1. *Tiga ukuran, tangan dulu.* Untuk q = (3, 1) dan kandidat A, B, C, D (dataset §7.2), hitung dot, cosine, dan jarak dengan tangan, urutkan, lalu cek dengan `torch`. Kalikan A dengan 5 dan ulangi. Normalisasi semua dan tunjukkan bahwa ketiga peringkat sama. Kunci: tabel §7.2.
2. *Telusuri shape GPT-2 small.* Dengan d = 768, h = 12, V = 50.257, B = 2, T = 10, tulis shape setiap tensor dari embedding sampai logit (mengikuti tabel §3), hitung kali-tambah logit (2·10·768·50.257 = 771.947.520), lalu buktikan dengan tensor acak kecil (`torch.randn`) bahwa shape-nya benar. Jangan memuat bobot GPT-2.
3. *Kompresi dan dimensi.* Bangun gambar rumah 64×64 dari resep §7.5, hitung SVD, cetak error untuk k = 1, 2, 4, 8, 16, dan cocokkan dengan \(\sqrt{\sum_{i>k}\sigma_i^2}\). Lalu ulangi simulasi cosine acak untuk d = 50 dan d = 500 dan bandingkan dengan \(1/\sqrt d\).

**`code/vektor_dasar.py`** — tingkat `[dijalankan]` penuh di CPU (target < 30 detik; perhitungan inti simulasi N = 2.000 untuk enam nilai d memakan ±8,7 detik di mesin ini bersama eksperimen JL).
- Tujuan: mereproduksi **semua contoh angka modul** dan tabel simulasi.
- Antarmuka (fungsi murni, NumPy + torch):
  - `norma(v, p=2)`, `normalisasi(v)`, `cos_sim(a, b)`, `proyeksi(a, b) -> (proj, perp)`
  - `cek_hukum_cosinus(a, b) -> (kiri, kanan)`
  - `peringkat(q, kandidat: dict, skala_A=1.0, normalisasi=False) -> dict` (dot, cos, euclid)
  - `preset_matriks() -> dict[str, np.ndarray]`, `det_rank(M)`
  - `gambar_rumah(n=64) -> np.ndarray` (resep §7.5), `lowrank(A, k) -> (A_k, err_F, energi)`
  - `simulasi_cos(d, N=2000, seed=None) -> dict` (sd, 1/√d, frac |cos| < 0,1, maks, norma rata-rata/sd, rasio jarak)
  - `main()`: mencetak semua angka dengan label bagian.
- Keluaran yang diharapkan (harus sama dengan catatan ini): dot 5 dan 4; cos 0,707107 dan 0,444444; proyeksi (0,5; 1,5) dan (0,888889; −0,444444; 0,888889); peringkat §7.2; Mp §7.3; S = (5, 3) dan error 3; gambar rank 24, energi k = 8 0,99386; tabel §2.6 (angka simulasi bisa berbeda di digit ke-4 bila seed berbeda; dengan `default_rng(20261224 + d)` harus identik).

**`code/shape_drill.py`** — tingkat `[dijalankan]` (prototipe sudah dijalankan: "semua 10 soal lolos assert", < 2 detik).
- Konfigurasi gaya model 260 ribu parameter: B = 2, T = 5, d = 64, h = 8, dh = 8, V = 512 (sengaja T ≠ d).
- Sepuluh soal, masing-masing `assert tuple(hasil.shape) == jawaban`:
  1. `(B,T,d) @ (d,V)` → (2, 5, 512)
  2. proyeksi query `(B,T,d) @ (d,d)` → (2, 5, 64)
  3. `view(B,T,h,dh).transpose(1,2)` → (2, 8, 5, 8)
  4. `(B,h,T,dh) @ (B,h,dh,T)` → (2, 8, 5, 5)
  5. `einsum('bhtd,bhsd->bhts')` → (2, 8, 5, 5)
  6. `einsum('bhts,bhsd->bhtd')` → (2, 8, 5, 8)
  7. `transpose(1,2).reshape(B,T,d)` → (2, 5, 64)
  8. `rearrange('b h t d -> b t (h d)')` → (2, 5, 64), dan `torch.equal` dengan soal 7
  9. `(B,T,d) + (d,)` → (2, 5, 64)
  10. `x - x.mean(-1, keepdim=True)` → (2, 5, 64)
- Bonus jebakan: `x - x.mean(-1)` harus memicu `RuntimeError: The size of tensor a (64) must match the size of tensor b (5) at non-singleton dimension 2` (ditangkap dan dicetak).
- Format soal: cetak pertanyaan, beri kesempatan menebak (atau mode `--jawab`), lalu jalankan `assert`.

**Berkas `project/`.** Modul ini tidak memiliki berkas `project/` (`meta.project` kosong). Fungsi di `vektor_dasar.py` tidak dipindahkan ke `llm_mini`; modul lain cukup memakai `torch` langsung.

## 12. Video YouTube terverifikasi

Semua diverifikasi dengan `node tools/yt-verify.mjs` pada 2026-12-24: `ok: true`, playable, embeddable. Transkrip tidak terambil untuk semua video (caption fetch kosong), jadi bukti berasal dari judul, deskripsi, dan chapter. Semua berbahasa Inggris; "sub id" = track caption Indonesia tercantum di daftar track.

| ID | Judul persis | Kanal | Durasi | Tanggal | Bahasa | Bagian | Alasan cocok | Bukti |
|---|---|---|---|---|---|---|---|---|
| LyGKycYT2v0 | Dot products and duality \| Chapter 9, Essence of linear algebra | 3Blue1Brown | 14:11 | 2016-08-24 | Inggris (sub id) | `s-dot-cosine` | menjelaskan mengapa rumus aljabar dot product cocok dengan intuisi geometrinya (proyeksi) | deskripsi: "Why the formula for dot products matches their geometric intuition." |
| kYB8IZa5AuE | Linear transformations and matrices \| Chapter 3, Essence of linear algebra | 3Blue1Brown | 10:58 | 2016-08-07 | Inggris (sub id) | `s-matriks` | matriks sebagai transformasi; kolom = tujuan vektor basis; dasar lab matriks | judul dan posisi dalam seri |
| XkY2DOUCWMU | Matrix multiplication as composition \| Chapter 4, Essence of linear algebra | 3Blue1Brown | 10:03 | 2016-08-08 | Inggris | `s-matriks` | komposisi dan urutan (AB ≠ BA) | judul |
| gXbThCXjZFM | Singular Value Decomposition (SVD): Overview | Steve Brunton | 6:44 | 2020-01-19 | Inggris | `s-svd` | gambaran SVD sebagai alat pemrosesan data dan aproksimasi | deskripsi: "overview of the singular value decomposition (SVD), which is one of the most widely used algorithms for data processing, reduced-order modeling, and high-dimensional statistics" |
| 9-Jl0dxWQs8 | How might LLMs store facts \| Deep Learning Chapter 7 | 3Blue1Brown | 22:42 | 2024-08-31 | Inggris (sub id) | `s-dimensi-tinggi` | chapter "Superposition" (17:04–21:37) menghubungkan dimensi tinggi dengan banyaknya fitur; jembatan ke M42 | daftar chapter: "17:04 - Superposition" |
| wjZofJX0v4M | Transformers, the tech behind LLMs \| Deep Learning Chapter 5 | 3Blue1Brown | 27:14 | 2024-04-01 | Inggris (sub id) | `s-dot-cosine`, G6 | embedding sebagai arah dan unembedding sebagai sumber logit | chapter "12:27 - Word embeddings", "20:22 - Unembedding" |

**Cadangan yang juga lolos verifikasi** (seri *Essence of linear algebra*, playlist `PLZHQObOWTQDPD3MizzM2xVFitgF8hE_ab`, judul playlist dicek): fNk_zzaMoSs "Vectors | Chapter 1, Essence of linear algebra" (9:51, 2016-08-05) untuk `s-vektor`; k7RM-ot2NWY "Linear combinations, span, and basis vectors | Chapter 2, Essence of linear algebra" (9:59, 2016-08-06) untuk basis; rHLEWRxRGiM "Three-dimensional linear transformations | Chapter 5, Essence of linear algebra" (4:46, 2016-08-09); Ip3X9LOh2dk "The determinant | Chapter 6, Essence of linear algebra" (10:03, 2016-08-10); v8VSDg_WQlA "Nonsquare matrices as transformations between dimensions | Chapter 8, Essence of linear algebra" (4:27, 2016-08-16); PFDu9oVAE-g "Eigenvectors and eigenvalues | Chapter 14, Essence of linear algebra" (17:15, 2016-09-15); nbBvuuNVfco "Singular Value Decomposition (SVD): Mathematical Overview" (Steve Brunton, 12:50, 2020-01-19).

Lisensi: tautkan atau embed iframe YouTube saja; jangan mengunduh atau memotong video (pramuka S4 untuk 3Blue1Brown; aturan umum MEDIA-PLAN §6).

## 13. Referensi

**Buku dan paper.**
- Deisenroth, M. P., Faisal, A. A., & Ong, C. S. (2020). *Mathematics for Machine Learning*. Cambridge University Press (2020; situs pendamping: "Copyright 2020 … Published by Cambridge University Press"); PDF gratis di situs pendamping. Bab 2 Linear Algebra, 3 Analytic Geometry, 4 Matrix Decompositions. https://mml-book.github.io/ [dicek]
- Vershynin, R. (2018; edisi kedua 2026-02-19). *High-Dimensional Probability: An Introduction with Applications in Data Science*. Cambridge University Press; PDF gratis. https://www.math.uci.edu/~rvershyn/papers/HDP-book/HDP-book.html [dicek]
- Johnson, W. B., & Lindenstrauss, J. (1984). Extensions of Lipschitz mappings into a Hilbert space. *Contemporary Mathematics* 26 (Conference on Modern Analysis and Probability), 189–206. https://doi.org/10.1090/conm/026/737400 [dicek: metadata Crossref]
- Dasgupta, S., & Gupta, A. (2003). An elementary proof of a theorem of Johnson and Lindenstrauss. *Random Structures & Algorithms* 22(1), 60–65 (terbit daring 2002-11-25). https://doi.org/10.1002/rsa.10073 [dicek: metadata Crossref]
- Eckart, C., & Young, G. (1936). The approximation of one matrix by another of lower rank. *Psychometrika* 1(3), 211–218. https://doi.org/10.1007/BF02288367 [dicek: metadata Crossref]
- Beyer, K., Goldstein, J., Ramakrishnan, R., & Shaft, U. (1999). When Is "Nearest Neighbor" Meaningful? *Database Theory — ICDT'99*, LNCS, 217–235. https://doi.org/10.1007/3-540-49257-7_15 [dicek: metadata Crossref]
- Vaswani, A. dkk. (2017). Attention Is All You Need. arXiv 1706.03762 (v1 12 Jun 2017). https://arxiv.org/abs/1706.03762 [dicek]; isi §3.2.1 dan catatan kaki 4 dibaca di https://ar5iv.labs.arxiv.org/html/1706.03762 [dicek]
- Elhage, N. dkk. (2021). A Mathematical Framework for Transformer Circuits. Transformer Circuits Thread. https://transformer-circuits.pub/2021/framework/index.html [dicek]
- Elhage, N. dkk. (2022). Toy Models of Superposition. Transformer Circuits Thread. https://transformer-circuits.pub/2022/toy_model/index.html [dicek]
- Rogozhnikov, A. (2022). Einops: Clear and Reliable Tensor Manipulations with Einstein-like Notation. ICLR 2022 (oral). https://openreview.net/forum?id=oapKSVM2bcj (data dari README einops [dicek]; halaman OpenReview meminta verifikasi browser)
- Hu, E. J. dkk. (2021). LoRA: Low-Rank Adaptation of Large Language Models. arXiv 2106.09685 (v1 17 Jun 2021). https://arxiv.org/abs/2106.09685 [dicek] — jembatan ke M23
- Gemma Team (2025). Gemma 3 Technical Report. arXiv 2503.19786 (25 Mar 2025). https://arxiv.org/abs/2503.19786 [dicek]
- Yang, A. dkk. (2025). Qwen3 Technical Report. arXiv 2505.09388 (14 Mei 2025). https://arxiv.org/abs/2505.09388 [dicek]

**Dokumentasi.**
- PyTorch 2.16 — Broadcasting semantics. https://docs.pytorch.org/docs/2.16/notes/broadcasting.html [dicek]
- PyTorch 2.16 — `torch.einsum`. https://docs.pytorch.org/docs/2.16/generated/torch.einsum.html [dicek]
- PyTorch 2.16 — `torch.linalg.svd`. https://docs.pytorch.org/docs/2.16/generated/torch.linalg.svd.html [dicek]
- NumPy v2.5 Manual — Broadcasting. https://numpy.org/doc/stable/user/basics.broadcasting.html [dicek]
- einops: PyPI https://pypi.org/project/einops/ (data dari https://pypi.org/pypi/einops/json [dicek]) dan README https://github.com/arogozhnikov/einops [dicek]
- scikit-learn 1.10.0 `johnson_lindenstrauss_min_dim` (docstring terpasang dibaca; merujuk Dasgupta & Gupta). https://scikit-learn.org/stable/modules/generated/sklearn.random_projection.johnson_lindenstrauss_min_dim.html
- Wikipedia — Johnson–Lindenstrauss lemma. https://en.wikipedia.org/wiki/Johnson%E2%80%93Lindenstrauss_lemma [dicek]
- Wikipedia — Curse of dimensionality. https://en.wikipedia.org/wiki/Curse_of_dimensionality [dicek]

**Konfigurasi model dan kode.**
- GPT-2 small `config.json`. https://huggingface.co/openai-community/gpt2/raw/main/config.json [dicek]
- Qwen3-8B `config.json`. https://huggingface.co/Qwen/Qwen3-8B/raw/main/config.json [dicek]
- `../AI Image/assets/js/lib/img.js` (`IMG.rng`, `IMG.la`) dan `../AI Image/notebooks/common/vai_rng.py`: dibaca (tidak diubah) untuk RNG dan aljabar linear lab [dicek]
- 3Blue1Brown, *Essence of linear algebra*. https://www.youtube.com/playlist?list=PLZHQObOWTQDPD3MizzM2xVFitgF8hE_ab [dicek]

**Cara membaca sumber terpenting.**
- *MML bab 2–4.* Baca 2.1–2.7 (sistem persamaan, matriks, ruang vektor, basis, rank, peta linear), lalu 3.1–3.8 (norma, inner product, sudut, ortogonalitas, proyeksi), lalu 4.1–4.6 (determinan, eigen, SVD, aproksimasi matriks). Lewati bukti panjang pada bacaan pertama; kerjakan contoh angka di samping bab ini. Penomoran subbab di sini adalah panduan baca; cocokkan dengan PDF terbaru.
- *Vaswani dkk. 2017, §3.2.1.* Cukup satu paragraf dan catatan kaki 4: alasan pembagi \(\sqrt{d_k}\) adalah varians dot product yang tumbuh sebanding \(d_k\). Ini contoh paling bersih "statistik dot product menentukan desain arsitektur". Sisa paper dibaca di M10.
- *Eckart & Young 1936.* Paper pendek (8 halaman). Untuk modul ini cukup pernyataan teoremanya: aproksimasi rank-k terbaik didapat dari SVD terpotong. Bacalah sebagai bukti bahwa "buang singular value terkecil" bukan heuristik.
- *Dasgupta & Gupta 2003.* Bukti JL yang bisa diikuti dengan probabilitas sarjana: proyeksi acak menjaga panjang satu vektor dengan peluang tinggi, lalu union bound atas semua pasangan. Rumus k di sklearn berasal dari sini.
- *Toy Models of Superposition, bagian latar.* Baca bagian yang mengaitkan "almost orthogonal vectors" dengan lemma JL, lalu simpan sisanya untuk M42. Hubungkan dengan tabel simulasi §2.6.

## 14. Glosarium modul

**Istilah milik modul (meta.terms).**
- **Vektor**: daftar angka berurutan \((v_1,\dots,v_d)\); untuk d ≤ 3 bisa digambar sebagai panah dari titik asal. Di LLM tiap token diwakili satu vektor berdimensi d.
- **Skalar**: satu bilangan tunggal; tensor 0-dim dengan shape `()`.
- **Dot product**: \(\mathbf a\cdot\mathbf b=\sum_i a_ib_i=\lVert\mathbf a\rVert\lVert\mathbf b\rVert\cos\theta\); besar bila searah dan panjang. Logit dan skor attention adalah dot product.
- **Norma**: ukuran panjang vektor; L2 \(\sqrt{\sum v_i^2}\), L1 \(\sum|v_i|\), L∞ \(\max|v_i|\).
- **Cosine similarity**: \(\mathbf a\cdot\mathbf b/(\lVert\mathbf a\rVert\lVert\mathbf b\rVert)\) di [−1, 1]; hanya mengukur keselarasan arah, tidak peduli panjang.
- **Proyeksi vektor**: bayangan \(\mathbf a\) pada arah \(\mathbf b\), \((\mathbf a\cdot\mathbf b/\lVert\mathbf b\rVert^2)\,\mathbf b\); sisanya tegak lurus terhadap \(\mathbf b\).
- **Matriks**: susunan angka \(m\times n\) yang bertindak sebagai transformasi linear dari \(\mathbb R^n\) ke \(\mathbb R^m\); kolom ke-j = tujuan \(\mathbf e_j\).
- **Transpose**: \(A^\top\), baris menjadi kolom; \((AB)^\top=B^\top A^\top\). Di PyTorch `A.T` atau `transpose(i, j)` (view, bukan salinan).
- **Rank**: banyak kolom (atau baris) yang bebas linear = dimensi ruang keluaran = banyak singular value bukan nol.
- **Tensor**: larik angka berdimensi sembarang (0-D skalar, 1-D vektor, 2-D matriks, 3-D `(B,T,d)`, dst.).
- **Shape**: tuple ukuran tiap sumbu sebuah tensor, mis. `(2, 5, 64)`.
- **Broadcasting**: aturan yang membuat tensor beda shape bisa dioperasikan per elemen: sejajarkan dari kanan; ukuran sama, salah satunya 1, atau tidak ada; hasil = maksimum.
- **Einsum**: notasi penjumlahan Einstein untuk operasi tensor; label yang hilang dari keluaran dijumlahkan (`'bhtd,bhsd->bhts'`).
- **Basis**: himpunan vektor yang membuat setiap vektor punya tepat satu cara ditulis sebagai kombinasi linear mereka.
- **Ortogonal**: tegak lurus, dot product 0. Matriks ortogonal (\(Q^\top Q=I\)) menjaga panjang dan dot product.
- **SVD**: singular value decomposition \(A=U\Sigma V^\top\): putar, regangkan sepanjang sumbu (singular value), putar; ada untuk matriks apa pun.
- **Low-rank approximation**: matriks rank k yang mendekati matriks asli, \(A_k=\sum_{i\le k}\sigma_i\mathbf u_i\mathbf v_i^\top\); terbaik menurut Eckart–Young; butuh \(k(m+n)\) angka.
- **Kutukan dimensi**: kumpulan gejala ruang berdimensi tinggi (volume meledak, data jarang, jarak terkonsentrasi) yang membuat intuisi dan metode berdimensi rendah gagal; istilah dari Bellman.

**Istilah tambahan (tidak dimiliki modul lain).**
- **Vektor satuan**: vektor dengan norma 1; hasil normalisasi \(\mathbf v/\lVert\mathbf v\rVert\).
- **Determinan**: faktor perubahan luas/volume oleh matriks persegi; 0 berarti ruang gepeng, negatif berarti orientasi terbalik.
- **Nilai singular (singular value)**: angka \(\sigma_i\ge0\) di diagonal Σ pada SVD; besar regangan sepanjang arah ke-i.
- **Eigenvector dan eigenvalue**: \(A\mathbf v=\lambda\mathbf v\); arah yang hanya diregangkan dengan faktor λ.
- **Norma Frobenius**: \(\lVert A\rVert_F=\sqrt{\sum_{ij}a_{ij}^2}=\sqrt{\sum_i\sigma_i^2}\); ukuran "besar" sebuah matriks dan error aproksimasi.
- **Stride dan contiguous**: stride = lompatan memori per sumbu; tensor contiguous disimpan berurutan sesuai shape-nya. `transpose`/`permute` menghasilkan tensor non-contiguous.
- **Lemma Johnson–Lindenstrauss**: n titik bisa diproyeksikan ke \(k=O(\varepsilon^{-2}\log n)\) dimensi dengan jarak terjaga dalam faktor \(1\pm\varepsilon\), tanpa bergantung pada dimensi asal.
- **Proyeksi acak**: perkalian dengan matriks acak (mis. Gaussian dibagi \(\sqrt k\)) untuk menurunkan dimensi sambil kira-kira menjaga jarak.

## 15. Catatan ketidakpastian & koreksi

**Belum terverifikasi atau berisiko.**
- Penomoran bab *High-Dimensional Probability* edisi kedua (2026) untuk "konsentrasi norma" belum dicek; PDF tidak diurai. Spesifikasi menyebut edisi 2018 bab 3; pertahankan sitasi itu sambil menyebut edisi kedua tersedia.
- Asal istilah "curse of dimensionality" dari Bellman (1957) diambil dari Wikipedia (sumber sekunder yang merujuk buku Bellman); buku aslinya tidak dibuka.
- Isi spesifik chapter "Superposition" video 9-Jl0dxWQs8 dan "Word embeddings"/"Unembedding" video wjZofJX0v4M disimpulkan dari judul chapter; transkrip tidak tersedia. Jangan mengutip kalimat atau menit di luar timestamp chapter.
- Kecepatan `IMG.la.svd` untuk 64×64 di browser belum diukur (komentar kode IMG: efisien sampai ±192×192). Anggaran `lab-dimensi-tinggi` (N·d ≤ 4·10⁶, 50.000 pasangan) adalah aturan praktis yang perlu diukur builder.
- Apakah bobot klasifier model 260 ribu parameter berbagi dengan embedding tidak dicek; tabel §3 menulisnya bersyarat.
- Subbab MML di §13 ("cara membaca") adalah panduan dari ingatan struktur buku; judul bab 2–4 sudah dicek di situs pendamping, nomor subbab belum.
- Versi norma spektral teorema Eckart–Young (error = \(\sigma_{k+1}\)) sengaja tidak dicantumkan karena sumbernya tidak dibuka.
- Bulan terbit *Mathematics for Machine Learning* ("April 2020" di versi awal catatan ini) belum terverifikasi; situs pendamping hanya menulis "Copyright 2020 … Published by Cambridge University Press". Sitasi memakai tahun 2020 saja.
- Paritas RNG sisi JavaScript (`IMG.rng`) tidak dijalankan ulang oleh verifikator; yang dicek ulang hanya sisi Python (`vai_rng.Rng`), dan nilainya identik dengan tabel §7.6. Builder wajib menjalankan selftest paritas di browser.

**Koreksi dan catatan terhadap spesifikasi.**
1. `s-matriks` menyebut "rotasi, skala, geser, proyeksi". "Geser" ditafsirkan sebagai **shear**. Translasi bukan transformasi linear (titik asal pindah); di neural network itu peran bias (M04). Preset lab memakai shear.
2. "Simpangan baku ≈ \(1/\sqrt d\)": untuk vektor yang arahnya seragam (termasuk Gaussian), varians cosine **tepat** \(1/d\) untuk semua d; yang hanya aproksimasi adalah bentuk Gaussian-nya (d = 2 berbentuk U, d = 3 seragam).
3. Vershynin: edisi kedua terbit 19 Feb 2026 (halaman penulis); spesifikasi mengutip 2018.
4. `lab-dimensi-tinggi` dengan N = 2.000 dan d = 4.096 butuh ±8,2·10⁹ kali-tambah untuk semua pasangan: tidak interaktif di browser. Diusulkan anggaran N·d dan sampel pasangan, dengan tabel Python N = 2.000 sebagai pembanding (§7.6).
5. Dokumen broadcasting PyTorch 2.16 tidak lagi memuat syarat "setiap tensor minimal satu dimensi"; tensor 0-dim memang bisa dibroadcast (dicek). Catatan lama yang menyalin aturan versi lama perlu diperbarui.
6. Jebakan tambahan yang tidak disebut spesifikasi tetapi penting: `F.normalize` default `dim=1` (diam-diam salah pada `(B,T,d)`), dan `torch.linalg.norm` tanpa `dim` mengembalikan satu skalar untuk seluruh tensor.
7. Tidak ada butir FACTS yang bertentangan. Angka GPT-2 small di FACTS §3 (124.439.808) cocok dengan penjumlahan shape dari `config.json` resmi.

### Log verifikasi (24 December 2026)

Verifikator independen. Lint awal `ok: true` (0 error, 0 peringatan). Cakupan terhadap spesifikasi lengkap: 6 lab (masing-masing dengan algoritme dan ≥ 4 vektor uji), G1–G6, storyboard `v-dot-product`, 12 kartu fungsi, 18 istilah, 5 penurunan wajib, 6 deliverable, 5 miskonsepsi. Skrip: `.work/scratch/verifikasi-M02/verify_num.py`, `verify_torch.py`; tanpa training. Hasil: 32 klaim dicek, 3 salah (2 material, 1 pembulatan), 1 tidak terverifikasi.

| # | Klaim | Verdict | Sumber | Perubahan |
|---|---|---|---|---|
| 1 | Versi venv: Python 3.12.10, torch 2.16.0+cpu, numpy 2.5.5, einops 0.8.2, scikit-learn 1.10.0, sentence-transformers 6.3.0 | benar | introspeksi venv; FACTS | — |
| 2 | Signature 12 fungsi `meta.fns` | benar (baris pertama docstring; `inspect` untuk `F.normalize`, `einsum`, `broadcast_shapes`, `rearrange`). `linalg.norm` menerima kata kunci `input=`; `A=` memicu TypeError | introspeksi torch 2.16.0, einops 0.8.2 | — |
| 3 | Teks pesan error: `dot` (2D, dtype, panjang), `cosine_similarity`/`normalize` dim default, `linalg.norm`/`svd` Long, `view` non-contiguous, 3 error einsum, 3 error matmul, broadcast, in-place, `keepdim`, `broadcast_shapes`, `permute`, `reshape`, 2 error einops | benar, teks persis | dijalankan ulang | — |
| 4 | `F.cosine_similarity`: eps per norma (1e-9 → 0,01; 1e-5 → 1; vektor nol → 0); trik `(5,1,4)`×`(1,3,4)` → `(5,3)` | benar | dijalankan ulang | — |
| 5 | Docstring: sublist "As of PyTorch 1.10", label implisit alfabetis, ellipsis berbeda dari NumPy, opt-einsum untuk ≥ 3 input, kiri→kanan tanpa opt-einsum; `out` matmul tidak untuk 1D; U/V SVD tidak unik dan saran `svdvals`; `driver` hanya cuSOLVER; `torch.svd`/`torch.norm` deprecated tanpa warning | benar | docstring terpasang | — |
| 6 | Aturan broadcasting PyTorch 2.16 (kutipan, tanpa syarat "minimal satu dimensi", contoh `(0,)` vs `(2,2)` tidak broadcastable) | benar | docs.pytorch.org/docs/2.16/notes/broadcasting.html | — |
| 7 | Aturan broadcasting "NumPy v2.5 Manual" (trailing, "they are equal, or one of them is 1", `ValueError`) | benar | numpy.org/doc/stable/user/basics.broadcasting.html | — |
| 8 | Tabel simulasi §2.6 (sd, frac, maks, sudut, norma, rasio jarak titik ke-0; `default_rng(20261224+d)`) | benar, identik di semua digit | dijalankan ulang (NumPy 2.5.5) | — |
| 9 | Peluang eksak Beta 0,680252 / 0,994489; K₃…K₄₀₉₆; volume bola; kulit 1 % | benar | SciPy | — |
| 10 | "‖x−y‖ ≈ √(2d), rasio terukur 0,97–1,09" | salah: tidak bisa direproduksi. Rata-rata ‖x−y‖/√(2d) = 0,89–1,00, akar rata-rata kuadrat = 1,00 | hitung ulang semua 1.999.000 pasangan | §2.6 diganti angka terverifikasi |
| 11 | §0 butir 4: "rotasi 90° lalu geser mengirim e₂ ke (−1,1,0)" | salah, urutannya terbalik. Rotasi lalu geser = \(BA\) → (−1,0,0); geser lalu rotasi = \(AB\) → (−1,1,0) | NumPy + konvensi §2.3 "(AB)x = A(Bx)" | §0 butir 4 diperbaiki; konvensi label ditambahkan di §7.3 |
| 12 | Dataset `lab-dot-cosine`: nilai dan peringkat untuk s = 0,5 / 1 / 2 / 5 / normalisasi; seri di s = 3,2 dan 4,1 | benar | dijalankan ulang | — |
| 13 | Vektor uji `lab-vektor-3d` (6 preset) dan `lab-matriks-transformasi` (8 preset, AB/BA, det interpolasi 0,5, \(P\)); \(Q\) ortogonal det −1; matriks G3 | benar | dijalankan ulang | — |
| 14 | SVD: 2×3 σ = (5, 3), \(A_1\), energi 0,735294; rating 6×5; rumah 64×64 (6 piksel, jumlah 1.454,8, Frobenius 28,544001, rank 24, σ₁…σ₅, energi, error) | benar | dijalankan ulang | — |
| 15 | GPT-2 small: config 768/12/12/1024/50257; 124.439.808 parameter; 123.532.032 kali-tambah per token; logit 38.597.376 | benar | HF `config.json` + hitung | — |
| 16 | Qwen3-8B: hidden 4096, 32 head, 8 KV head, head_dim 128, 36 layer, vocab 151936, intermediate 12288 | benar | HF `config.json` | — |
| 17 | JL sklearn: k_min untuk n = 2.000 / 10⁶ / 10⁹; signature `(n_samples, *, eps=0.1)`; nilai rumus "11841,8" | k_min benar; nilai rumus kurang tepat (11841,87) | scikit-learn 1.10.0 | §4.1(g) dibulatkan ke 11841,87 |
| 18 | Eksperimen proyeksi acak (97,5 %, 0,845–1,217; 74,7 %, 0,667–1,355) | benar untuk ±20.000 pasangan sampel (sidecar). Diulang atas semua pasangan dengan seed lain: 97,7 % (0,784–1,238), 73,4 % (0,607–1,536) | dijalankan ulang | §2.6: ditambah keterangan sampel dan peringatan rentang |
| 19 | Vektor uji paritas RNG (4 baris, 6 normal, 3 uniform seed 42) | benar, identik | `vai_rng.py` (mulberry32 + Box–Muller dengan spare) | §15: sisi JS belum dijalankan |
| 20 | einops 0.8.1 (2025-02-09), 0.8.2 (2026-01-26), MIT, Python ≥ 3.9; paper oral ICLR 2022 | benar | PyPI JSON; README einops | — |
| 21 | Gemma 3 Technical Report, arXiv 2503.19786, 25 Mar 2025, "we replace the soft-capping of Gemma 2 with QK-norm" | benar | arXiv abs + html | — |
| 22 | Qwen3 Technical Report, arXiv 2505.09388, 14 Mei 2025, hapus QKV-bias dan "introduce QK-Norm" | benar | arXiv abs + html | — |
| 23 | Vaswani 1706.03762 v1 12 Jun 2017; LoRA 2106.09685 v1 17 Jun 2021 | benar | arXiv abs | — |
| 24 | Eckart–Young 1936 *Psychometrika* 1(3):211–218; JL 1984 *Contemp. Math.* 26:189–206; Dasgupta–Gupta *RSA* 22(1):60–65 (daring 2002-11-25); Beyer dkk. 1999 LNCS 217–235 | benar | Crossref API | — |
| 25 | Elhage dkk. 2021: hanya token, pola attention, dan aktivasi MLP yang punya privileged basis; residual stream, key, query, value tidak | benar | transformer-circuits.pub/2021/framework | — |
| 26 | Elhage dkk. 2022: kutipan "almost orthogonal" dan rujukan ke lemma JL | benar | transformer-circuits.pub/2022/toy_model | — |
| 27 | *High-Dimensional Probability* edisi kedua terbit 19 Feb 2026 (edisi pertama 30 Sep 2018) | benar | halaman buku Vershynin | — |
| 28 | Wikipedia: JL dengan \(k>8\ln N/\varepsilon^2\); istilah curse of dimensionality dari Bellman | benar (baris Bellman hanya terlihat sebagian di keluaran fetch) | Wikipedia | — |
| 29 | MML "terbit April 2020" | tidak terverifikasi | mml-book.github.io | bulan dihapus dari §13, dicatat di §15 |
| 30 | 13 ID video: judul, kanal, durasi, tanggal, embeddable, track caption `id`; chapter 17:04 "Superposition", 12:27 "Word embeddings", 20:22 "Unembedding" | benar | `tools/yt-verify.mjs`, 2026-12-24 | — |
| 31 | `IMG.la.svd`: one-sided Jacobi, efisien sampai ±192×192, mengembalikan `V` (bukan `Vh`) dengan S menurun; `lowRank`, `eigSym`; `V3` di FOUNDATION-SPEC §3.3 | benar | `../AI Image/assets/js/lib/img.js` baris 275–292; FOUNDATION-SPEC | — |
| 32 | sentence-transformers 6.3.0 `normalize_embeddings=False` | benar | `inspect` | — |

### Fakta lintas modul
- torch 2.16.0+cpu: `torch.dot(input, tensor, *, out=None)` hanya menerima dua tensor 1D dengan jumlah elemen dan dtype sama — introspeksi docstring + uji, 2026-12-24
- torch 2.16.0: `F.cosine_similarity(x1, x2, dim=1, eps=1e-8)` membagi dengan max(‖x1‖, eps)·max(‖x2‖, eps); default dim=1 memicu IndexError pada tensor 1D — introspeksi + uji, 2026-12-24
- torch 2.16.0: `F.normalize(input, p=2.0, dim=1, eps=1e-12, out=None)`; default dim=1 menormalkan sumbu T pada tensor (B, T, d) tanpa error — introspeksi + uji, 2026-12-24
- torch 2.16.0: `torch.linalg.svd(A, full_matrices=True, *, driver=None, out=None)` mengembalikan (U, S, Vh) dengan S menurun; `torch.svd` dan `torch.norm` masih ada tetapi docstring menyatakan deprecated, tanpa warning saat dipanggil — introspeksi, 2026-12-24
- torch 2.16.0: `torch.linalg.norm` tanpa `dim` dan `ord` meratakan tensor lalu menghitung norma 2 (satu skalar untuk seluruh tensor) — introspeksi + uji, 2026-12-24
- torch 2.16.0: `view` pada tensor non-contiguous gagal dengan pesan "view size is not compatible with input tensor's size and stride … Use .reshape(...) instead." — dijalankan, 2026-12-24
- Aturan broadcasting PyTorch 2.16: dari sumbu paling kanan, ukuran sama, salah satunya 1, atau salah satunya tidak ada; ukuran hasil = maksimum; in-place tidak boleh mengubah shape — docs.pytorch.org/docs/2.16/notes/broadcasting.html, 2026-12-24
- einops 0.8.2 dirilis 2026-01-26, lisensi MIT, Python ≥ 3.9; `rearrange(tensor, pattern, **axes_lengths)` — PyPI JSON + inspect, 2026-12-24
- GPT-2 small `config.json`: n_embd 768, n_head 12, n_layer 12, n_ctx 1024, vocab_size 50257; penjumlahan shape memberi 124.439.808 parameter — huggingface.co/openai-community/gpt2, 2026-12-24
- Qwen3-8B `config.json`: hidden_size 4096, 32 attention head, 8 KV head, head_dim 128, 36 layer, vocab_size 151936, intermediate_size 12288 — huggingface.co/Qwen/Qwen3-8B, 2026-12-24
- Vaswani dkk. 2017, catatan kaki 4: bila komponen q dan k independen dengan mean 0 dan varians 1, q·k punya mean 0 dan varians d_k; karena itu skor dibagi √d_k — ar5iv 1706.03762, 2026-12-24
- Cosine dua vektor Gaussian acak di d dimensi: mean 0, varians tepat 1/d; simulasi N = 2.000 di d = 768: sd 0,036102 (teori 0,036084), maks |cos| 0,180 — simulasi NumPy 2.5.5, 2026-12-24
- Norma vektor Gaussian d-dimensi ≈ √d dengan simpangan baku ≈ 0,707 yang tidak bergantung pada d — simulasi + rumus Gamma, 2026-12-24
- scikit-learn 1.10.0 `johnson_lindenstrauss_min_dim(n_samples, *, eps=0.1)` menghitung 4 ln n / (ε²/2 − ε³/3); n = 10⁶, ε = 0,1 → 11.841 — introspeksi + dijalankan, 2026-12-24
- Eckart & Young 1936, Psychometrika 1(3):211–218; Johnson & Lindenstrauss 1984, Contemporary Mathematics 26:189–206; Dasgupta & Gupta 2003, Random Structures & Algorithms 22(1):60–65 — Crossref, 2026-12-24
- Elhage dkk. 2021: di transformer hanya token, pola attention, dan aktivasi MLP yang punya privileged basis; residual stream, key, query, value tidak — transformer-circuits.pub/2021/framework, 2026-12-24
- Elhage dkk. 2022 (Toy Models of Superposition): hanya n vektor ortogonal muat di n dimensi, tetapi exp(n) vektor "almost orthogonal", merujuk lemma JL — transformer-circuits.pub/2022/toy_model, 2026-12-24
- Gemma 3 Technical Report (arXiv 2503.19786, 25 Mar 2025) mengganti soft-capping Gemma 2 dengan QK-norm; Qwen3 Technical Report (arXiv 2505.09388, 14 Mei 2025) menghapus QKV-bias dan memperkenalkan QK-Norm — arXiv, 2026-12-24
- *High-Dimensional Probability* (Vershynin) edisi kedua terbit 2026-02-19 — halaman buku penulis, 2026-12-24
- `IMG.la` di `img.js` kursus AI Image menyediakan `svd` (one-sided Jacobi, efisien ±192×192), `lowRank`, `eigSym`, `det`, `mul`, `mv` — kode sumber dibaca, 2026-12-24
- sentence-transformers 6.3.0: `SentenceTransformer.encode(..., normalize_embeddings=False)` secara default — introspeksi, 2026-12-24
