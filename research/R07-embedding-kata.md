# R07 — Word Embedding Klasik & Geometri Ruang Vektor
> Riset swarm • Tanggal: 2026-12-24 • Modul: modules/m07-embedding-kata/ • Status: final

## 0. Ringkasan untuk builder

1. **Pertanyaan pemandu**: bagaimana makna menjadi posisi di ruang hanya dari statistik teks? *Aha* utama: kata yang maknanya dekat berkumpul, padahal tidak ada yang memberi tahu modelnya. Buktikan langsung di awal halaman dengan `lab-embedding-3d` memakai vektor nyata (Inggris: GloVe 6B; Indonesia: fastText `cc.id.300`). Tetangga dihitung di 100 dimensi, bukan di 3D yang ditampilkan.
2. **One-hot tidak membawa kemiripan.** Setiap pasangan kata berbeda punya cosine 0 dan jarak Euclid √2. `nn.Embedding` secara matematis sama dengan one-hot × W. Ini dicek di torch 2.16.0: `torch.allclose(one_hot @ W, W[idx])` → `True`. Embedding adalah **lookup table** yang dilatih.
3. **Embedding bisa dibuat tanpa neural network**, dengan rantai co-occurrence → PPMI → SVD (LSA). Contoh 5×5 di §2.3 (N = 76) bisa dihitung tangan. Pada Bahasa Mini, baris PPMI penuh sudah memberi tetangga yang benar: kucing → anjing, ayam, kambing, ikan; pasar → rumah, sekolah, taman, dapur. Untuk peta 2D, pakai **PCA dari baris PPMI yang dinormalkan**. Dengan jendela 1, kemurnian kategorinya 0,80, sedangkan \(U_k\Sigma_k\) polos hanya 0,68.
4. **SGNS diturunkan lengkap** (objective, gradien, satu langkah dengan angka). Loss turun dari 2,057976 ke 1,874746 dengan η = 0,5. Gradien analitik sudah dicek numerik (galat relatif ±10⁻¹⁰). Biaya per pasangan: softmax penuh \(O(V d)\), negative sampling \(O((k+1)d)\). Untuk V = 400.000, d = 300, k = 5, negative sampling **66.667× lebih murah**.
5. **Levy & Goldberg (2014)**: SGNS secara implisit memfaktorkan matriks PMI − log k (*shifted PMI*). Hasil ini menjembatani cara "menghitung" (§2.3) dan cara "memprediksi" (§2.5).
6. **GloVe** adalah weighted least squares atas \(\log X_{ij}\) dengan \(f(x) = (x/100)^{3/4}\). **fastText** memakai n-gram karakter yang di-hash dengan FNV-1a ke 2·10⁶ bucket. Perhatikan: `cc.id.300` hanya memakai n-gram panjang 5, bukan 3–6 seperti paper 2017.
7. **Analogi bergantung pada pengecualian kata input.** Pada GloVe 6B 300d dengan 30 ribu kata tersering, tanpa pengecualian, kandidat teratas adalah salah satu kata input pada **77,15%** soal Google. Contoh: "doctor − man + woman" memberi "doctor" bila tidak dikecualikan. "nurse" baru muncul karena "doctor" dilarang (Nissim dkk. 2020).
8. **Bias terukur di kedua bahasa.** Pada arah gender, profesi stereotip perempuan bernilai negatif (aset EN: nurse −0,36; homemaker −0,34) dan profesi laki-laki positif (engineer 0,19; captain 0,29). Di Indonesia polanya serupa (bidan −0,22; perawat −0,20; insinyur 0,27; sopir 0,20), padahal kata ganti "dia" netral gender. Pisahkan kata yang gendernya memang bagian definisi (actress, aktris, pramugari) dari stereotip. WEAT karier/keluarga pada GloVe 6B 300d: d = 1,69.
9. **Bukti bias lewat analogi itu rapuh.** "programmer − man + woman = homemaker" muncul di peringkat 1 pada subset awal kita. Setelah daftar kandidat diubah, ia turun ke peringkat 8, dan ke peringkat 10 di antara 100 ribu kata. Ajarkan bahwa hasil analogi bergantung pada daftar kandidatnya.
10. **Polisemi punya dua pola nyata.** Pola pertama: *dominasi*. Makna minor hilang dari 10 tetangga teratas: tahu → tau, mengetahui (tanpa tahu goreng); bisa → dapat, akan (tanpa bisa ular); bulan → minggu, tahun (tanpa bulan di langit). Pola kedua: *campuran*. genting → genteng dan atap, sekaligus gawat dan darurat; java (EN) → nama pulau di Indonesia sekaligus javascript dan linux. Ini koreksi terhadap spesifikasi: tidak semua kata bermakna ganda punya tetangga yang bercampur.
11. **Proyeksi 3D menyimpan sedikit informasi.** PCA-3D hanya memuat 9,5% varians (EN) dan 15,9% (ID). Karena itu lab wajib menulis bahwa tetangga dihitung di dimensi penuh. Pada t-SNE, ukuran klaster dan jarak antarklaster tidak bermakna (Distill 2016); perplexity yang disarankan 5–50. Trustworthiness pada 274 kata EN: PCA 0,87; t-SNE (perplexity 30) 0,98; UMAP 0,98.
12. **Hubness dan anisotropi.** Rata-rata cosine pasangan kata acak 0,11 (EN) dan 0,20 (ID). Setelah vektor dipusatkan, nilainya turun menjadi ±0,001 dan 0,011. Kemiringan (skew) distribusi N₁₀ turun dari ±2,3 ke ±1,5. Pesannya: pusatkan vektor sebelum menghitung cosine.
13. **Resep aset** (§7.0): 6.000 kata per aset, gabungan kategori kurasi, 10 tetangga untuk setiap kata demo, dan kata tersering. Vektor direduksi dengan PCA ke 100 dimensi, lalu dikuantisasi int8 per vektor; ukurannya ±0,88 MB sebagai JS. Akurasi analogi pada subset turun dari 83,3% (300d) ke 77,4% (aset). Pada subset awal, PCA-100 int8 (78,0%) setara dengan GloVe 100d resmi (78,1%).
14. **Lisensi aset.** `wordvec-id` turunan karya CC BY-SA 3.0, jadi wajib disimpan di `assets/models/sa/` dengan NOTICE dan lisensinya sendiri. `wordvec-en` berlisensi PDDL.
15. **`lab-word2vec-live` sudah diuji** dengan RNG mulberry32: 2.000 kalimat Bahasa Mini, d = 2, window 2, k = 5, lr 0,05 menurun linear, 5 epoch, seed 42. Loss turun dari 4,16 ke 2,16. Kemurnian kNN 0,65, jauh di atas acak (0,09). Di Python butuh 5 detik; di JS diperkirakan kurang dari 1 detik.
16. **Jebakan teknis.** `import umap` pertama kali butuh **147 detik** (kompilasi numba), berikutnya ±8 detik. umap-learn 0.6.1 memunculkan `FutureWarning` soal `compatibility_layout`. `TSNE` di scikit-learn 1.10.0 menolak `n_iter` (TypeError). `nn.Embedding.from_pretrained` membekukan bobot secara default (`freeze=True`). `most_similar` gensim selalu membuang kata input dari hasil.
17. **LLM modern tidak memakai word2vec.** Tabel embedding dilatih bersama seluruh model, lalu dikontekstualkan di setiap layer. Tabel embedding Qwen3-8B saja berisi 151.936 × 4.096 = 622.329.856 parameter, lebih dari lima kali seluruh angka GloVe 6B 300d (400.000 × 300 = 120 juta).

## 1. Urutan pengajaran yang direkomendasikan

Total 180 menit. Urutan anchor mengikuti spesifikasi. Satu perubahan: lab 3D dipasang **di bagian pertama** sebagai pembuka. Spesifikasi meminta pembaca "merasakan" ruang dulu, baru kemudian belajar dari mana vektornya berasal.

| # | Anchor | Isi | Lab / gambar / video | Menit |
|---|---|---|---|---|
| 1 | `s-one-hot` | Peta anatomi (segmen `seg-embedding` disorot). One-hot: V dimensi, cosine 0, jarak √2. Lookup table = one-hot × W. Pembuka: jelajahi ruang nyata. | G1, `lab-embedding-3d` | 15 |
| 2 | `s-distribusional` | Harris (1954), Firth (1957). Jendela konteks dan matriks co-occurrence dari kalimat Bahasa Mini. Matriks jarang (sparse). | G2 | 12 |
| 3 | `s-pmi-svd` | PMI, PPMI, contoh 5×5. SVD terpotong = LSA (Deerwester dkk. 1990). k terlalu kecil menggabungkan kelompok. Normalisasi baris dan PCA untuk peta. | `lab-pmi-svd` | 25 |
| 4 | `s-word2vec` | CBOW dan skip-gram. Softmax penuh \(O(V)\). SGNS beserta gradien dan satu langkah angka. Noise \(U^{3/4}\), subsampling, jendela dinamis. Shifted PMI. | G3, G4, `lab-word2vec-live`, `v-word2vec` | 35 |
| 5 | `s-glove-fasttext` | GloVe (rasio peluang, weighted least squares). fastText (n-gram, hashing, OOV, imbuhan Indonesia). Vektor siap pakai untuk Indonesia. | — | 18 |
| 6 | `s-geometri` | Tetangga cosine. Analogi 3CosAdd/3CosMul dan paralelogram. Pengecualian input. Arah linear, hubness, anisotropi. | G5, `lab-analogi` | 25 |
| 7 | `s-visualisasi` | PCA lewat SVD dan varians yang dijelaskan. t-SNE (crowding, perplexity). UMAP. Jebakan membaca plot. TensorBoard Embedding Projector. | G6, G7, `lab-proyeksi` | 20 |
| 8 | `s-bias` | Arah gender, proyeksi profesi, WEAT. Bolukbasi dkk. 2016, Caliskan dkk. 2017, batas debiasing (Gonen & Goldberg 2019). Catatan etika. | `lab-bias-embedding` | 15 |
| 9 | `s-batas-statis` | Polisemi: pola dominasi vs campuran. `nn.Embedding` sebagai tabel yang dilatih di dalam LLM. Garis waktu menuju embedding kontekstual (M08 ELMo, M28). | G8, `lab-polisemi` | 15 |

Catatan penempatan:
- `lab-embedding-3d` muncul di §1 sebagai versi penuh. Di `s-geometri` cukup tombol "kembali ke penjelajah" dengan analogi yang sudah terisi.
- Kotak "sumber dan tanggal" wajib ada di setiap lab beraset nyata: nama vektor, lisensi, tanggal unduh 2026-12-24.

## 2. Penjelasan konsep inti

### 2.1 One-hot, lookup table, dan kebutuhan akan vektor padat (`s-one-hot`)

**Intuisi.** Bayangkan kosakata 50.000 kata. One-hot memberi tiap kata satu sakelar sendiri: vektor 50.000 angka, semuanya 0 kecuali satu angka 1. "kucing" dan "anjing" sama asingnya dengan "kucing" dan "obligasi". Dari representasi ini, model tidak bisa belajar bahwa dua kata mirip.

**Definisi.** Untuk kosakata berukuran V, kata ke-i dinyatakan sebagai \(e_i \in \{0,1\}^V\) dengan \((e_i)_j = 1\) jika \(j=i\).
- Untuk \(i \neq j\): \(e_i^\top e_j = 0\), jadi \(\cos(e_i, e_j) = 0\).
- Jaraknya \(\lVert e_i - e_j\rVert = \sqrt{2}\) untuk **setiap** pasangan.
- Ruang one-hot "datar": semua kata berjarak sama.

**Vektor padat (dense).** Embedding memetakan kata ke \(\mathbb{R}^d\) dengan d jauh lebih kecil dari V (50–300 untuk vektor klasik, 768–8.192 untuk LLM). Caranya lewat matriks \(W \in \mathbb{R}^{V\times d}\):
$$ x_i = e_i^\top W = W[i,:]. $$
Perkalian one-hot dengan matriks sama dengan **mengambil satu baris**. Inilah *lookup table*. `torch.nn.Embedding(V, d)` menyimpan W dan langsung mengindeks barisnya tanpa membentuk one-hot.
- `[dijalankan]` torch 2.16.0: `F.one_hot(idx, 6).float() @ W` sama dengan `W[idx]` (`allclose` → True).
- Inisialisasi bawaan `nn.Embedding` adalah \(\mathcal{N}(0,1)\). Std terukur 0,9996 pada tabel 50.000 × 64. Baris `padding_idx` diisi nol.

**Contoh angka.** Dengan V = 50.000 dan d = 300, one-hot butuh 50.000 angka per kata, embedding padat 300. Tabelnya sendiri berisi 50.000 × 300 = 15 juta parameter, satu kali untuk seluruh kosakata.

**Miskonsepsi.** "Embedding hanya kompresi one-hot." Kompresi acak (misalnya proyeksi acak, M02) memang mempertahankan jarak, tetapi justru mempertahankan "semua kata sama jauh". Nilai embedding datang dari **pelatihan**: kata yang muncul di konteks serupa didorong ke posisi serupa. Tabel embedding yang baru diinisialisasi acak tidak bermakna sama sekali.

### 2.2 Hipotesis distribusional dan matriks co-occurrence (`s-distribusional`)

**Intuisi.** Kalau Anda tidak tahu arti kata "rambutan", baca kalimat di sekitarnya: "membeli rambutan di pasar", "rambutan manis", "kulit rambutan berambut". Konteks itu mirip konteks "durian" dan "mangga". Itu cukup untuk menebak bahwa rambutan adalah buah.

**Rumusan historis.**
- Zellig Harris, "Distributional Structure", *WORD* 10(2–3):146–162 (1954): kemiripan distribusi (lingkungan tempat kata muncul) berkaitan dengan kemiripan makna.
- J. R. Firth (1957), "A synopsis of linguistic theory 1930–1955": *"You shall know a word by the company it keeps."* Kutipan ini dikenal luas lewat SLP3 bab 5 "Embeddings". Teks asli Firth tidak dibuka; lihat §15.

**Definisi.** Untuk korpus berupa barisan token dan jendela simetris berlebar L, matriks co-occurrence kata–konteks didefinisikan sebagai
$$ X_{wc} = \#\{(t, t') : w_t = w,\ w_{t'} = c,\ 0 < |t - t'| \le L\}. $$
- Baris = kata target, kolom = kata konteks; untuk jendela simetris, X simetris.
- Variasi yang perlu disebut:
  - GloVe memberi bobot 1/d pada pasangan berjarak d.
  - word2vec memakai jendela dinamis: lebar efektif diambil seragam dari 1..L, sehingga pasangan dekat lebih sering terhitung.
  - Batas kalimat boleh atau tidak boleh dilintasi.

**Contoh angka (Bahasa Mini, `[dijalankan]`).**
- `corpus(500, seed 1)` setelah tanda "." dan `</s>` dibuang: kosakata 76 kata.
- Jendela L = 1: 3.894 pasangan, 722 sel tak nol (12,5% dari 76² = 5.776 sel).
- L = 2: 6.788 pasangan, 1.399 sel.
- L = 4: 9.892 pasangan, 1.933 sel.

Matriks ini **jarang**. Pada korpus nyata, GloVe melaporkan 75–95% entri X bernilai nol (Pennington dkk. 2014 §3).

**Efek lebar jendela.** Jendela sempit (1–2) menangkap kata yang bisa saling menggantikan di slot yang sama: kucing ~ anjing, pasar ~ sekolah. Jendela lebar menangkap kata yang muncul dalam topik yang sama: kucing ~ mengeong. Pada Bahasa Mini, 4 tetangga PPMI "kucing" dengan L = 4 sudah memuat "mengeong" (§7.3). Kemurnian kategori peta 2D turun dari 0,80 (L = 1) ke 0,50 (L = 4).

### 2.3 PMI, PPMI, dan SVD/LSA (`s-pmi-svd`)

**Mengapa hitungan mentah tidak cukup.** Kata sangat sering (yang, di, itu) muncul di samping hampir semua kata. Hitungan mentah membuat semua kata tampak mirip karena berbagi tetangga yang sama. PMI mengoreksi ini dengan bertanya: apakah pasangan ini muncul **lebih sering daripada kebetulan**?

**Definisi.** Dengan \(N = \sum_{w,c} X_{wc}\), \(P(w,c) = X_{wc}/N\), \(P(w) = \sum_c X_{wc}/N\), \(P(c) = \sum_w X_{wc}/N\):
$$ \mathrm{PMI}(w,c) = \log_2 \frac{P(w,c)}{P(w)\,P(c)} = \log_2 \frac{X_{wc}\cdot N}{X_{w\cdot}\,X_{\cdot c}}, \qquad \mathrm{PPMI}(w,c) = \max(\mathrm{PMI}(w,c), 0). $$
- PMI > 0: lebih sering dari kebetulan. PMI = 0: independen. PMI < 0: lebih jarang.
- \(X_{wc}=0\) memberi \(-\infty\).
- PPMI membuang nilai negatif karena estimasi "lebih jarang dari kebetulan" tidak andal pada korpus terbatas.
- Basis log hanya mengubah skala; contoh di sini memakai basis 2.

**Contoh 5×5 wajib (`[dijalankan]`, dicek numpy; sidecar `pmi5`).** Hitungan buatan; baris = kata, kolom = konteks:

| | mengejar | makan | membaca | membeli | melihat | jumlah baris |
|---|---|---|---|---|---|---|
| kucing | 8 | 1 | 0 | 0 | 4 | 13 |
| anjing | 7 | 2 | 0 | 1 | 4 | 14 |
| nasi | 0 | 9 | 0 | 3 | 1 | 13 |
| roti | 0 | 8 | 0 | 5 | 1 | 14 |
| buku | 0 | 0 | 10 | 6 | 6 | 22 |
| jumlah kolom | 15 | 20 | 10 | 15 | 16 | **N = 76** |

Hitungan tangan beberapa sel:
- PMI(kucing, mengejar) = log₂(8·76 / (13·15)) = log₂(608/195) = log₂ 3,118 = **1,6406**.
- PMI(kucing, makan) = log₂(1·76 / (13·20)) = log₂ 0,2923 = **−1,7744**. Kucing memang sesekali "makan", tetapi lebih jarang dari kebetulan; PPMI = 0.
- PMI(kucing, melihat) = log₂(4·76 / (13·16)) = log₂ 1,4615 = **0,5475**.
- PMI(buku, membaca) = log₂(10·76 / (22·10)) = log₂ 3,4545 = **1,7885**, nilai tertinggi di tabel.

Matriks PPMI lengkap (log₂, 4 desimal):

| | mengejar | makan | membaca | membeli | melihat |
|---|---|---|---|---|---|
| kucing | 1,6406 | 0 | 0 | 0 | 0,5475 |
| anjing | 1,3410 | 0 | 0 | 0 | 0,4406 |
| nasi | 0 | 1,3955 | 0 | 0,2256 | 0 |
| roti | 0 | 1,1186 | 0 | 0,8556 | 0 |
| buku | 0 | 0 | 1,7885 | 0,4666 | 0,3735 |

Bandingkan cosine antarbaris:

| Pasangan | Hitungan mentah | PPMI | SVD k = 2 | SVD k = 3 |
|---|---|---|---|---|
| kucing–anjing | 0,9827 | 1,0000 | 1,0000 | 1,0000 |
| nasi–roti | 0,9724 | 0,8811 | 0,9999 | 0,9925 |
| kucing–nasi | 0,1514 | 0,0000 | −0,0740 | 0,0002 |
| roti–buku | 0,2893 | 0,1503 | **0,9632** | 0,1587 |

Pelajarannya:
1. PPMI menghapus kemiripan semu kucing–nasi yang hanya berasal dari "makan" dan "melihat".
2. SVD dengan **k terlalu kecil menggabungkan kelompok**. Dengan k = 2, buku tertarik ke arah makanan lewat "membeli". Dengan k = 3, buku terpisah lagi.

**SVD terpotong (LSA).** Tulis \(M = U\Sigma V^\top\) (M02 `s-svd`). Embedding berdimensi k diambil sebagai
$$ W_k = U_k\,\Sigma_k^{\,p}, \qquad p \in \{1, \tfrac12, 0\}. $$
- p = 1 adalah pilihan LSA klasik.
- Levy, Goldberg & Dagan (2015) melaporkan bahwa bobot simetris (p = ½) atau p = 0 sering lebih baik. Dicek di isi paper (bagian "Eigenvalue Weighting", §3.3): varian simetris "does work much better empirically" untuk tugas semantik, walaupun alasannya "not theoretically clear".
- Untuk contoh 5×5, nilai singular-nya 2,2437; 1,9996; 1,8071; 0,4728; 0,0050. Energi yang tersimpan k = 2: 72,1%; k = 3: 98,2%.
- Koordinat k = 2 (p = 1, tanda dibakukan sehingga entri |terbesar| tiap kolom U positif): kucing (1,705; −0,236), anjing (1,391; −0,193), nasi (0,070; 1,096), roti (0,095; 1,181), buku (0,421; 1,145).

Nama "LSA" datang dari Deerwester dkk. (1990), *Journal of the American Society for Information Science* 41(6):391–407. Versi aslinya memakai matriks **term–document** untuk temu kembali dokumen. Varian term–term (kata–konteks) memakai mesin yang sama.

**Penghalus distribusi konteks (aturan dari Levy dkk. 2015).** Ganti \(P(c)\) dengan \(P_\alpha(c) = X_{\cdot c}^\alpha / \sum_{c'} X_{\cdot c'}^\alpha\), α = 0,75 (`[dijalankan]` pada tabel di atas).
- Peluang konteks langka "membaca" naik dari 0,1316 ke 0,1467. Peluang konteks sering "makan" turun dari 0,2632 ke 0,2468.
- Akibatnya PPMI(buku, membaca) turun dari 1,7885 ke 1,6313, dan PPMI(nasi, makan) naik dari 1,3955 ke 1,4882.
- Penghalus ini meredam PMI yang membesar karena konteksnya langka. Eksponen 0,75 yang sama muncul di distribusi noise word2vec.

**Untuk peta 2D di lab** (temuan `[dijalankan]` di Bahasa Mini; sidecar `bm_pmi_svd`): normalkan setiap baris PPMI ke panjang 1, kurangi rata-ratanya, lalu ambil 2 komponen SVD. Ini sama dengan PCA atas vektor-vektor cosine. Kemurnian kategori kNN-3 di 2D:

| Peta 2D | L = 1 | L = 2 | L = 4 |
|---|---|---|---|
| \(U_2\Sigma_2\) polos | 0,682 | 0,354 | 0,375 |
| PCA dari baris PPMI ternormalisasi | **0,797** | **0,693** | **0,500** |
| (acuan: cosine di PPMI penuh 76 dimensi) | 0,917 | 0,792 | 0,667 |

**Miskonsepsi.** "Butuh deep learning untuk embedding." LSA, PPMI-SVD, dan GloVe adalah metode berbasis hitungan. Pada uji analogi di makalah GloVe, SVD-L 300d (6B token) mencapai 60,1%, tidak jauh dari CBOW word2vec 300d (65,7%) pada data yang sama (Tabel 2).

### 2.4 word2vec: CBOW, skip-gram, dan softmax yang mahal (`s-word2vec`)

**Dua arsitektur** (Mikolov dkk. 2013a, arXiv 1301.3781):
- **CBOW**: rata-rata vektor kata konteks memprediksi kata tengah.
- **Skip-gram**: kata tengah memprediksi setiap kata konteks.

Keduanya "dangkal": tidak ada hidden layer nonlinier. Isinya hanya dua tabel, \(V\in\mathbb{R}^{|W|\times d}\) (input, untuk kata tengah) dan \(U\in\mathbb{R}^{|W|\times d}\) (output, untuk kata konteks).

**Skip-gram dengan softmax penuh.**
$$ P(o\mid c) = \frac{\exp(u_o^\top v_c)}{\sum_{w=1}^{|W|} \exp(u_w^\top v_c)}, \qquad \mathcal{L} = -\sum_{t}\sum_{-L\le j\le L, j\neq 0} \log P(w_{t+j}\mid w_t). $$
Penyebutnya menjumlah seluruh kosakata. Satu pasangan butuh \(|W|\cdot d\) perkalian-tambah (MAC) untuk logit dan \(|W|\) eksponensial. Gradiennya juga menyentuh **semua** baris U.

**Biaya per pasangan** (`[dijalankan]`):

| V | d | k | Softmax penuh (MAC) | Negative sampling (MAC) | Rasio |
|---|---|---|---|---|---|
| 88 (Bahasa Mini) | 2 | 3 | 176 (+88 exp) | 8 (+4 sigmoid) | 22× |
| 10.000 | 100 | 5 | 1.000.000 | 600 | 1.667× |
| 400.000 (GloVe 6B) | 300 | 5 | 120.000.000 | 1.800 | 66.667× |
| 3.000.000 (GoogleNews) | 300 | 5 | 900.000.000 | 1.800 | 500.000× |

Jadi \(O(|W|\,d)\) melawan \(O((k+1)\,d)\).

Hierarchical softmax (pohon Huffman, \(O(\log |W|)\)) juga dipakai di paper. Modul ini cukup menyebutnya.

**CBOW** memakai \(h = \frac{1}{2L}\sum_{j} v_{w_{t+j}}\) sebagai pengganti \(v_c\). Gensim 4.4.0 menyediakan `cbow_mean=1` (rata-rata, default) atau 0 (jumlah). Perbandingan di Mikolov 2013a (semantik / sintaksis):
- Tabel 3 (640d, data sama): CBOW lebih baik di sintaksis (64 vs 59), tetapi jauh kalah di semantik (24 vs 55).
- Tabel 4 (300d, 783 juta kata): CBOW 15,5 / 53,1 / 36,1% (total di kolom terakhir); skip-gram 50,0 / 55,9 / 53,3%.

### 2.5 Skip-gram dengan negative sampling (SGNS): penurunan dan satu langkah

**Objective** (Mikolov dkk. 2013b, arXiv 1310.4546, persamaan 4). Untuk satu pasangan positif (c, o) dan k kata negatif \(w_1..w_k \sim P_n\), yang dimaksimalkan adalah
$$ J = \log\sigma(u_o^\top v_c) + \sum_{i=1}^{k} \log\sigma(-u_{w_i}^\top v_c). $$
Ini klasifikasi logistik: pasangan nyata vs pasangan noise. Paper menyatakan nilai k 5–20 berguna untuk data kecil dan 2–5 cukup untuk data besar. \(P_n(w) = U(w)^{3/4}/Z\) "secara signifikan" mengungguli distribusi unigram dan seragam.

**Turunan.** Fakta kunci: \(\frac{d}{dz}\log\sigma(z) = 1-\sigma(z)\) dan \(\frac{d}{dz}\log\sigma(-z) = -\sigma(z)\). Dengan loss \(L = -J\), \(s_o = \sigma(u_o^\top v_c)\), \(s_i = \sigma(u_{w_i}^\top v_c)\):
$$ \frac{\partial L}{\partial v_c} = (s_o - 1)\,u_o + \sum_{i=1}^{k} s_i\,u_{w_i}, \qquad \frac{\partial L}{\partial u_o} = (s_o - 1)\,v_c, \qquad \frac{\partial L}{\partial u_{w_i}} = s_i\,v_c. $$

Tafsir geometris (bahan G4):
- \(s_o - 1 < 0\), jadi langkah turun-gradien **menarik** \(v_c\) dan \(u_o\) saling mendekat.
- \(s_i > 0\), jadi \(v_c\) dan \(u_{w_i}\) saling **ditolak**.
- Besarnya tarikan sebanding dengan seberapa salah model. Pasangan positif yang sudah dekat (\(s_o \to 1\)) hampir tidak bergerak.

**Satu langkah dengan angka** (`[dijalankan]`, d = 3, k = 2, η = 0,5; sidecar `sgns_step`).
- Masukan: \(v_c = (0{,}2;\,-0{,}1;\,0{,}4)\), \(u_o = (0{,}3;\,0{,}5;\,-0{,}2)\), \(u_1 = (-0{,}4;\,0{,}1;\,0{,}3)\), \(u_2 = (0{,}1;\,-0{,}3;\,-0{,}5)\).
- Skor: \(u_o^\top v_c = 0{,}06 - 0{,}05 - 0{,}08 = -0{,}07\); \(u_1^\top v_c = 0{,}03\); \(u_2^\top v_c = -0{,}15\).
- Sigmoid: \(s_o = \sigma(-0{,}07) = 0{,}482507\); \(s_1 = 0{,}507499\); \(s_2 = 0{,}462570\).
- Loss awal: \(L_0 = -[\ln 0{,}482507 + \ln(1-0{,}5075) + \ln(1-0{,}46257)] = 0{,}72876 + 0{,}70826 + 0{,}62096 = \mathbf{2{,}057976}\).
- Gradien:
  - \(\nabla_{v_c} = -0{,}517493\,u_o + 0{,}5075\,u_1 + 0{,}46257\,u_2 = (-0{,}311991;\,-0{,}346768;\,0{,}024463)\)
  - \(\nabla_{u_o} = -0{,}517493\,v_c = (-0{,}103499;\,0{,}051749;\,-0{,}206997)\)
  - \(\nabla_{u_1} = (0{,}1015;\,-0{,}05075;\,0{,}203)\); \(\nabla_{u_2} = (0{,}092514;\,-0{,}046257;\,0{,}185028)\)
- Cek beda hingga pusat (ε = 10⁻⁶): galat relatif simetris \(\lVert a-n\rVert/(\lVert a\rVert+\lVert n\rVert)\) berorde 10⁻¹⁰: 1,7·10⁻¹⁰ (\(v_c\)), 4,3·10⁻¹⁰ (\(u_o\)), 8,6·10⁻¹⁰ (\(u_k\)). Run verifikasi memberi 1,8 / 4,2 / 8,4·10⁻¹⁰; digit ini bergantung pada pembulatan floating point, jadi jangan dijadikan vektor uji persis.
- Setelah satu langkah \(\theta \leftarrow \theta - 0{,}5\nabla\):
  - \(v_c' = (0{,}355995;\,0{,}073384;\,0{,}387768)\), \(u_o' = (0{,}351749;\,0{,}474125;\,-0{,}096501)\)
  - \(u_1' = (-0{,}45075;\,0{,}125375;\,0{,}1985)\), \(u_2' = (0{,}053743;\,-0{,}276871;\,-0{,}592514)\)
- Hasil: skor positif naik dari −0,07 ke **0,122594**, skor negatif turun ke −0,074292 dan −0,230944, loss menjadi **1,874746**.

Implementasi acuan lab (`sgns_mini.py`) memakai pola yang sama untuk satu pasangan: gradien \(v_c\) diakumulasi dengan nilai U lama, setiap baris U diperbarui dengan \(v_c\) lama, dan \(v_c\) diperbarui terakhir. Pola ini sama dengan pembaruan serentak di atas. Ini juga pola kode word2vec yang dikenal luas, walaupun kode C aslinya tidak dibuka (§15).

**Tiga trik pelatihan** (sumber primer):
1. **Subsampling kata sering.** Paper 2013b, persamaan 5: kata dibuang dengan peluang \(P(w)=1-\sqrt{t/f(w)}\), t ≈ 10⁻⁵. Gensim 4.4.0 (dicek di source `word2vec.py`) memakai rumus kode C: peluang **disimpan** \(=(\sqrt{f/t}+1)\cdot t/f\), dengan default `sample=1e-3`. Docstring gensim sendiri menyebut "useful range is (0, 1e-5)". Default dan saran di docstring tidak sama; cantumkan ini di kartu fungsi.
2. **Jendela dinamis.** Lebar efektif diambil seragam dari [1, L] untuk tiap kata target. Docstring gensim `shrink_windows=True` (baru di 4.1) menyebut perilaku ini sebagai "to match the original word2vec algorithm". Akibatnya, kata berjarak j ikut terhitung dengan peluang (L − j + 1)/L: jarak 1 selalu, jarak L hanya 1/L. Bobotnya menurun linear, semangatnya mirip bobot 1/d di GloVe.
3. **Inisialisasi.** Vektor input kecil acak, vektor output nol. Gensim: `syn1neg = np.zeros(...)` dan `pseudorandom_weak_vector` = (U[0,1) − 0,5)/d. Konsekuensinya, pada langkah pertama gradien ke \(v_c\) nol karena semua \(u\) nol. Hanya U yang bergerak. Ini terlihat di vektor uji `lab-word2vec-live` (§7.4).

**Hasil paper (bersumber).**
- Tabel 1 Mikolov 2013b: skip-gram 300d, sekitar 1 miliar kata berita internal Google, kosakata 692 ribu.
  - NEG-5: 59% total (38 menit). NEG-15: 61% (97 menit). HS-Huffman: 47%. NCE-5: 53%.
  - Dengan subsampling 10⁻⁵: NEG-5 60% (14 menit), NEG-15 61% (36 menit).
- Paper 2013b menulis **"we discard the input words from the search"** untuk tugas analogi. Pengecualian kata input sudah ada sejak awal.

### 2.6 Hubungan dengan faktorisasi PMI (Levy & Goldberg 2014)

**Klaim** (abstrak NeurIPS 2014 [dicek]): SGNS secara implisit memfaktorkan matriks kata–konteks yang selnya PMI kata–konteks **digeser konstanta global**.

**Penurunan singkat (bahan prosa).** Kumpulkan objective SGNS untuk satu pasangan kata–konteks (w, c) di seluruh korpus. Bila negatif diambil dari \(P_D(c) = \#(c)/|D|\), bagian objective yang memuat \(x = \vec w\cdot\vec c\) adalah
$$ \ell(x) = \#(w,c)\log\sigma(x) + k\,\#(w)\frac{\#(c)}{|D|}\log\sigma(-x). $$
Turunkan terhadap x dan samakan dengan nol: \(\#(w,c)\,\sigma(-x) = k\,\#(w)\frac{\#(c)}{|D|}\,\sigma(x)\). Karena \(\sigma(x)/\sigma(-x) = e^x\), diperoleh
$$ x^\ast = \log\frac{\#(w,c)\,|D|}{\#(w)\,\#(c)} - \log k = \mathrm{PMI}(w,c) - \log k. $$

Syarat dan catatan:
- Ini berlaku bila d cukup besar sehingga setiap \(x\) bisa dipilih bebas. Dengan d kecil, SGNS adalah faktorisasi berbobot yang tidak eksak.
- Dengan noise \(U^{3/4}\), \(\#(c)\) diganti versi yang dihaluskan. Inilah asal-usul "penghalus distribusi konteks" α = 0,75 pada PMI.
- Contoh: k = 5 berarti geseran \(\ln 5 = 1{,}609\) nat (2,32 bit). Levy & Goldberg juga mengusulkan SPPMI \(=\max(\mathrm{PMI}-\log k, 0)\) sebagai representasi jarang.

**Pesan untuk pembaca.** Cara "menghitung" (PPMI + SVD) dan cara "memprediksi" (SGNS) adalah dua jalan ke objek matematis yang mirip. Levy dkk. (2015, TACL) menunjukkan sebagian besar keunggulan word2vec berasal dari pilihan desain dan hyperparameter (subsampling, penghalus konteks, jendela dinamis), bukan dari "neural"-nya. Pernyataan ini dari abstrak [dicek].

### 2.7 GloVe (`s-glove-fasttext`)

**Intuisi dari rasio peluang** (Pennington, Socher & Manning 2014, Tabel 1, korpus 6 miliar token):

| k | solid | gas | water | fashion |
|---|---|---|---|---|
| P(k\|ice) | 1,9·10⁻⁴ | 6,6·10⁻⁵ | 3,0·10⁻³ | 1,7·10⁻⁵ |
| P(k\|steam) | 2,2·10⁻⁵ | 7,8·10⁻⁴ | 2,2·10⁻³ | 1,8·10⁻⁵ |
| rasio | 8,9 | 8,5·10⁻² | 1,36 | 0,96 |

Peluang mentah sulit dibaca; **rasio**-nya yang bermakna:
- jauh di atas 1: sifat khas es (solid);
- jauh di bawah 1: khas uap (gas);
- sekitar 1: tidak membedakan keduanya (water, fashion).

**Penurunan ringkas.**
1. GloVe ingin \(F((w_i - w_j)^\top \tilde w_k) = P_{ik}/P_{jk}\).
2. Memilih \(F = \exp\) memberi \(w_i^\top\tilde w_k = \log P_{ik} = \log X_{ik} - \log X_i\).
3. Suku \(\log X_i\) diserap ke bias \(b_i\), lalu \(\tilde b_k\) ditambahkan agar simetris:
$$ w_i^\top\tilde w_k + b_i + \tilde b_k = \log X_{ik}. $$
4. Karena \(\log 0\) tak terdefinisi dan pasangan langka berisik, persamaan ini diselesaikan sebagai **weighted least squares**:
$$ J = \sum_{i,j=1}^{V} f(X_{ij})\,\big(w_i^\top\tilde w_j + b_i + \tilde b_j - \log X_{ij}\big)^2, \qquad f(x) = \begin{cases}(x/x_{\max})^{\alpha} & x < x_{\max}\\ 1 & \text{lainnya}\end{cases} $$
dengan \(x_{\max} = 100\) dan α = 3/4 untuk semua eksperimen.

Contoh bobot: f(1) = 0,0316; f(10) = 0,1778; f(50) = 0,5946; f(≥100) = 1. Pasangan dengan X = 0 tidak ikut sama sekali, karena f(0) = 0.

**Detail pelatihan (bersumber, §4.2 paper).**
- Korpus dan kosakata: tokenisasi Stanford dan huruf kecil, kosakata 400.000 kata tersering.
- Jendela: 10 kata kiri dan 10 kanan, bobot 1/d.
- Optimasi: AdaGrad dengan lr awal 0,05. 50 iterasi untuk vektor < 300 dimensi, 100 iterasi untuk ≥ 300.
- Keluaran: jumlah \(W + \tilde W\).
- Korpus 6B = Wikipedia 2014 (1,6 miliar token) + Gigaword 5 (4,3 miliar).

**Hasil (Tabel 2, analogi, %):** GloVe 300d 6B: semantik 77,4, sintaksis 67,0, total **71,7**. GloVe 300d 42B: 75,0. Skip-gram 300d 6B dari tool word2vec: 69,1. Catatan kaki paper: 3CosMul "performed worse than cosine similarity in almost all of our experiments".

### 2.8 fastText dan bahasa berimbuhan

**Model** (Bojanowski dkk. 2017, TACL, arXiv 1607.04606):
- Setiap kata direpresentasikan sebagai kantong n-gram karakter ditambah kata itu sendiri.
- Simbol batas `<` dan `>` ditambahkan, sehingga prefiks dan sufiks bisa dibedakan dari potongan tengah.
- Contoh paper: "where" dengan n = 3 → `<wh`, `whe`, `her`, `ere`, `re>`, plus urutan khusus `<where>`.
- Paper mengambil semua n-gram dengan 3 ≤ n ≤ 6.
- Vektor kata = **jumlah** vektor n-gramnya, sehingga skornya \(s(w,c) = \sum_{g\in\mathcal G_w} z_g^\top v_c\).
- Agar memori terbatas, n-gram dipetakan dengan **FNV-1a** ke 1..K, dengan K = 2·10⁶.

**Hashing persis seperti kode** (`src/dictionary.cc`, dibaca 2026-12-24). Fungsi `hash` memakai basis 2166136261 dan prima 16777619. Setiap byte UTF-8 dicast ke `int8_t` sebelum di-XOR. Akibatnya, byte ≥ 0x80 (huruf beraksen) diperluas tandanya, berbeda dari FNV-1a standar. Untuk kata Indonesia yang ASCII, tidak ada bedanya.
- `computeSubwords` melompati byte lanjutan UTF-8, jadi n dihitung dalam karakter, bukan byte.
- Indeks akhir = jumlah kata + (hash mod bucket).
- Replika Python kami cocok dengan `gensim.models.fasttext.ft_ngram_hashes` 4.4.0. Himpunan n-gram dan bucket-nya identik; urutannya berbeda, karena gensim mengurutkan per n.

**Contoh angka (`[dijalankan]`, K = 2.000.000).**

| Kata | n-gram (n = 5, seperti `cc.id.300`) | bucket |
|---|---|---|
| membaca | `<memb` `memba` `embac` `mbaca` `baca>` | 69870, 1896111, 820331, 1985121, 1232030 |
| pembaca | `<pemb` `pemba` `embac` `mbaca` `baca>` | 1941715, 572240, 820331, 1985121, 1232030 |
| dibaca | `<diba` `dibac` `ibaca` `baca>` | 498353, 32372, 963181, 1232030 |

Tiga dari lima n-gram "membaca" dan "pembaca" sama persis (`embac`, `mbaca`, `baca>`). "dibaca" berbagi `baca>`. Dengan n = 3–6 seperti paper, "membaca" punya 22 n-gram, 14 di antaranya dimiliki juga oleh "pembaca".

Inilah alasan fastText cocok untuk Bahasa Indonesia yang kaya imbuhan (me-, pe-, di-, ber-, -an, -kan, -nya). Kata turunan berbagi potongan akar. Kata yang tidak pernah terlihat (misalnya "dibacakannya") tetap mendapat vektor dari jumlah n-gramnya.

**Batas penting untuk aset.** Berkas teks `cc.id.300.vec` hanya memuat vektor 2.000.000 kata jadi; header-nya "2000000 300" (dibaca dari berkas). Vektor n-gram ada di berkas `.bin` yang jauh lebih besar, jadi kemampuan OOV tidak terbawa ke aset kita. Lab cukup **menjelaskan** OOV dan menampilkan pemecahan n-gram serta bucket (perhitungan hash bisa dilakukan di browser).

**Vektor `cc.id.300`** (Grave dkk. 2018, LREC, arXiv 1802.06893; halaman fasttext.cc "crawl-vectors" [dicek]):
- Data: Common Crawl + Wikipedia (dump 11 September 2017), tokenizer Europarl untuk aksara Latin.
- Model: CBOW dengan bobot posisi, dimensi 300, n-gram karakter panjang 5, jendela 5, 10 negatif (default library 5), 10 epoch (default 5).
- Lisensi: **CC BY-SA 3.0**.
- Berkas `cc.id.300.vec.gz`: 1.227.018.698 byte (HTTP Content-Range), Last-Modified 18 Jan 2019. Terurut menurut frekuensi dan **peka huruf besar**: token "Anda", "Indonesia", "Raja" ada terpisah dari bentuk huruf kecil. Di Common Crawl, "Raja" (indeks 685) malah lebih sering daripada "raja" (808).
- Halaman resmi menyediakan pereduksi dimensi (`reduce_model.py` / `fasttext.util.reduce_model(ft, 100)`). Resep aset kita meniru langkah yang sama dengan PCA.

### 2.9 Geometri ruang: tetangga, analogi, arah linear, hubness, anisotropi (`s-geometri`)

**Tetangga cosine.** \(\cos(a,b) = a^\top b/(\lVert a\rVert\lVert b\rVert)\). Definisinya milik M02. Untuk tabel yang sudah dinormalkan per baris, tetangga terdekat = argmax dot product.

Contoh nyata (GloVe 6B 300d, 100 ribu kata, `[dijalankan]`):
- king → queen, prince, monarch, kingdom, throne;
- computer → computers, software, pc, technology, computing;
- indonesia → indonesian, malaysia, jakarta, philippines, thailand.

Contoh Indonesia (`cc.id.300`): kucing → kucing-kucing, Kucing, kucingnya, anjing, anggora. Tetangga terdekat di Common Crawl sering berupa **varian bentuk** (huruf kapital, reduplikasi, klitik -nya) dan salah ketik ("Indoensia" adalah tetangga pertama "Indonesia"). Penyaringan subset aset (§7.0) memperbaiki ini: di aset, kucing → anjing, seekor, kelinci, tikus, monyet.

**Analogi.** Soal "a : b :: c : ?" (contoh: man : king :: woman : ?).
- **3CosAdd** (Mikolov dkk. 2013):
$$ d^\ast = \arg\max_{d\notin\{a,b,c\}} \cos(d,\, b - a + c) \;\;\equiv\;\; \arg\max_d\; \cos(d,b) - \cos(d,a) + \cos(d,c) \quad(\text{vektor satuan}). $$
- **3CosMul** (Levy & Goldberg 2014, CoNLL, hlm. 171–180 [dicek]):
$$ d^\ast = \arg\max_{d\notin\{a,b,c\}} \frac{\cos'(d,b)\,\cos'(d,c)}{\cos'(d,a) + \varepsilon}, \qquad \cos' = \tfrac{\cos+1}{2},\ \varepsilon = 0{,}001. $$
  Pergeseran ke [0, 1] diperlukan karena 3CosMul menuntut kemiripan non-negatif. Paper tersebut melaporkan 3CosMul mengungguli 3CosAdd pada datanya. Paper GloVe justru melaporkan sebaliknya. Pada pengukuran kita, keduanya bergantian unggul (lihat tabel di bawah).

**Paralelogram (G5).** Bila relasi "laki-laki → perempuan" konsisten, vektor \(b - a\) (king − man) kira-kira sejajar dan sama panjang dengan vektor queen − woman. Keempat titik membentuk jajaran genjang.

**Pengecualian input adalah bagian penting dari metode.** Pengukuran kita pada GloVe 6B 300d (`[dijalankan]`; soal Google `questions-words.txt`, 19.544 soal = 8.869 semantik + 10.675 sintaksis; huruf kecil; kandidat dibatasi 30.000 kata tersering seperti Mikolov 2013a; soal dengan kata di luar kosakata dilewati):

| Kondisi | Soal tercakup | 3CosAdd | 3CosMul |
|---|---|---|---|
| top-30K, input dikecualikan | 14.877 | **74,05%** (sem 79,21 / sin 70,56) | **75,30%** (sem 79,14 / sin 72,70) |
| top-30K, **tanpa** pengecualian: top-1 = salah satu input | 14.877 | 77,15% soal | — |
| subset aset 6.000 kata, 300d asli | 4.385 | 83,28% | 84,33% |
| subset aset 6.000 kata, PCA-100 int8 (aset) | 4.385 | 77,35% | 75,67% |

Akurasi subset lebih tinggi karena kandidatnya hanya 6.000 kata, bukan 30.000. Angka dari protokol berbeda tidak boleh dibandingkan langsung dengan 71,7% di paper GloVe (kosakata penuh 400 ribu).

**Contoh berhasil dan gagal (aset, 3CosAdd, input dikecualikan; sidecar `analogi_en` dan `analogi_id`):**

| Soal | Hasil teratas | Peringkat jawaban | Catatan |
|---|---|---|---|
| king − man + woman | **queen**, princess, throne | 1 | tanpa pengecualian: king, queen, … |
| paris − france + italy | **rome**, milan, berlin | 1 | |
| tokyo − japan + germany | frankfurt, **berlin**, paris | 2 | kota besar lain menyaingi |
| bigger − big + small | larger, **smaller**, large | 2 | sinonim menang |
| brother − man + woman | daughter, niece, daughters | 7 | relasi keluarga tidak konsisten |
| jakarta − indonesia + malaysia | lumpur, kuala, bangkok | 2 (kuala) | nama dua kata terpecah token |
| cold − hot + tall | feet, taller, standing | 97 (short) | antonim gagal |
| car − road + water | fuel, cars, gas | 50 (boat) | relasi "kendaraan untuk medium" tidak linear |
| raja − pria + wanita | **ratu**, raja-raja, kerajaan | 1 | |
| Jakarta − Indonesia + Jepang | **Tokyo**, Seoul, Korea | 1 | |
| membaca − baca + tulis | **menulis**, menuliskan, tulisan | 1 | imbuhan me- |
| pembaca − baca + tulis | **penulis**, pengarang, editor | 1 | imbuhan pe- |
| dimakan − makan + minum | **diminum**, dikonsumsi, dicampur | 1 | imbuhan di- |
| terbesar − besar + kecil | **terkecil**, tertua, berpenduduk | 1 | |
| Bangkok − Thailand + Malaysia | Jakarta, Singapura, Bandung | 36 (Kuala) | nama dua kata |
| Selasa − Senin + Kamis | Rabu, **Jumat**, Sabtu | 2 | "hari berikutnya" tidak tertangkap |
| pilot − laki-laki + perempuan | Pilot, penerbang, **pramugari** | 3 | varian huruf kapital menyaingi |

**Arah linear.** Selisih yang konsisten (gender, jamak, ibu kota–negara, bentuk me-/pe-) muncul sebagai arah kira-kira tetap. Itu yang membuat 3CosAdd bekerja. Relasi yang tidak konsisten atau jarang (antonim, urutan hari, hubungan fungsional) gagal. Linzen (2016) menunjukkan bahwa sebagian keberhasilan 3CosAdd berasal dari struktur ketetanggaan, bukan konsistensi offset: jawaban sering sekadar tetangga terdekat c.

**Hubness** (Radovanović dkk. 2010, JMLR 11:2487–2531). Di dimensi tinggi, beberapa titik menjadi tetangga terdekat bagi banyak titik lain. Ukurannya \(N_k(x)\) = berapa kali x masuk k tetangga terdekat titik lain. Pengukuran kita (`[dijalankan]`, subset 6.000 kata, k = 10):

| | Kemiringan N₁₀ | Maks N₁₀ | Tak pernah jadi tetangga | Rata-rata cosine pasangan acak | Hub teratas |
|---|---|---|---|---|---|
| EN 300d | 2,296 | 97 | 1,27% | 0,1119 | really, know, something, but, you |
| EN 300d dipusatkan | 1,494 | 85 | 0,78% | 0,0006 | really, know, you, daughter, think |
| EN aset (PCA, otomatis terpusat) | 1,309 | 69 | 1,17% | 0,0009 | really, maybe, something, scott |
| ID 300d | 2,281 | 116 | 0,97% | 0,2003 | tidak, yang, pengembangan, memang |
| ID 300d dipusatkan | 1,686 | 63 | 0,33% | 0,0113 | mengembangkan, mempertimbangkan |
| ID aset | 1,526 | 64 | 1,02% | 0,0201 | mempertimbangkan, pengembangan |

**Anisotropi.** Vektor kata tidak tersebar ke segala arah. Mereka berbagi arah rata-rata yang besar. Rata-rata cosine dua kata acak 0,11 (EN) dan 0,20 (ID), bukan ±0. Komponen utama pertama subset ID menjelaskan 10,6% varians, sedangkan di EN 3,9%.
- Mu & Viswanath (2018, "All-but-the-Top", arXiv 1702.01417) menyarankan membuang vektor rata-rata dan beberapa komponen utama teratas.
- Anisotropi jauh lebih parah pada embedding kontekstual (Ethayarajh 2019). Topik itu milik M28.
- Aturan praktis: pusatkan vektor (kurangi rata-rata) sebelum memakai cosine. PCA melakukannya otomatis.

### 2.10 PCA sebagai SVD dari data terpusat (`s-visualisasi`)

**Definisi.** Untuk data \(X\in\mathbb{R}^{n\times D}\):
1. Pusatkan: \(X_c = X - \mathbf 1\mu^\top\).
2. Uraikan: \(X_c = U\Sigma V^\top\).
3. Komponen utama = baris \(V^\top\) (arah ortonormal).
4. Skor (koordinat baru) \(Z = X_cV = U\Sigma\).
5. Varians pada komponen j: \(\lambda_j = \sigma_j^2/(n-1)\), yaitu nilai eigen matriks kovarians \(X_c^\top X_c/(n-1)\).
6. **Varians yang dijelaskan**: \(\lambda_j/\sum_i\lambda_i = \sigma_j^2/\sum_i\sigma_i^2\).

PCA tidak lain adalah memutar sumbu ke arah varians terbesar (G6), lalu membuang sumbu yang variansnya kecil.

**Contoh angka (`[dijalankan]`, cocok dengan `sklearn.decomposition.PCA` 1.10.0; sidecar `pca_toy`).**
- Titik: (2,1), (3,4), (4,3), (5,6), (6,5); rata-rata (4; 3,8).
- Kovarians \(\begin{pmatrix}2{,}5 & 2{,}5\\2{,}5 & 3{,}7\end{pmatrix}\), nilai eigen 5,671 dan 0,529.
- Nilai singular data terpusat 4,7628 dan 1,4547; \(4{,}7628^2/4 = 5{,}671\) ✓.
- Komponen pertama (0,6191; 0,7853). Varians dijelaskan **91,47%** dan 8,53%.
- Skor titik pertama (−3,4371; 0,1630).

**Pada vektor nyata (`[dijalankan]`).** Subset EN 6.000 kata, 300d: PC1–PC3 = 3,91%, 3,06%, 2,54%. **3D hanya 9,50%**, 100 komponen 69,72%. Subset ID: 10,60%, 2,88%, 2,38%; 3D 15,86%; 100 komponen 69,36%. Plot 3D di `lab-embedding-3d` adalah bayangan yang sangat tipis. Dua kata yang tampak berdekatan di 3D belum tentu bertetangga. Inilah sebabnya tetangga dihitung di 100 dimensi.

**Miskonsepsi "setiap sumbu punya arti".**
- Sumbu embedding hasil pelatihan tidak punya basis istimewa (M02, Elhage dkk. 2021). Memutar seluruh ruang dengan matriks ortogonal R tidak mengubah semua dot product: \((xR)(yR)^\top = xy^\top\).
- Sumbu PCA juga hanya arah varians terbesar, bukan konsep. Tanda komponen bahkan arbitrer: sklearn dan R07 memakai konvensi "entri |terbesar| positif".
- Yang bermakna adalah **arah** tertentu yang ditemukan dari data, misalnya arah gender dari pasangan kata. Sumbu ke-17 bukan arah semacam itu.

### 2.11 t-SNE dan UMAP

**t-SNE** (van der Maaten & Hinton 2008, JMLR 9(86):2579–2605).
- Di ruang asli, kemiripan diubah menjadi peluang bersyarat Gaussian \(p_{j|i}\). Lebar \(\sigma_i\) dipilih per titik agar *perplexity* \(2^{H(P_i)}\) sama dengan nilai yang diminta (kira-kira "jumlah tetangga efektif").
- Disimetrikan: \(p_{ij} = (p_{j|i}+p_{i|j})/2n\).
- Di 2D dipakai distribusi Student-t berderajat bebas 1: \(q_{ij} \propto (1+\lVert y_i-y_j\rVert^2)^{-1}\).
- Posisi \(y\) dicari dengan meminimalkan \(\mathrm{KL}(P\Vert Q)\).

**Masalah crowding (G7).** Di 300 dimensi, satu titik bisa punya banyak tetangga yang semuanya berjarak sama. Di 2D, ruang di sekitar titik terlalu sempit untuk menampung mereka semua. Ekor tebal distribusi t membolehkan titik yang cukup jauh ditaruh **sangat** jauh, sehingga klaster terpisah lega. Efek sampingnya, jarak antarklaster di plot tidak lagi sebanding dengan jarak aslinya.

**Jebakan membaca** (Wattenberg, Viégas & Johnson 2016, *Distill*, "How to Use t-SNE Effectively" [dicek]):
1. Hyperparameter sangat berpengaruh. Perplexity yang disarankan van der Maaten & Hinton 5–50. Di luar rentang itu hasilnya "aneh".
2. Ukuran klaster tidak bermakna: t-SNE mengembangkan klaster padat dan menciutkan klaster renggang.
3. Jarak antarklaster mungkin tidak bermakna. Pada contoh Distill, tidak ada satu perplexity yang benar untuk semua klaster.
4. Noise acak tidak selalu tampak acak.
5. Bentuk di plot bisa palsu.
6. Jalankan sampai stabil. Pada contoh perplexity 30, berhenti di 10–120 langkah memberi gambar menyesatkan.

**UMAP** (McInnes, Healy & Melville 2018, arXiv 1802.03426). UMAP membangun graf kNN berbobot fuzzy di ruang asli (`n_neighbors`), lalu mengoptimalkan tata letak 2D dengan graf serupa; `min_dist` mengatur kerapatan. UMAP umumnya lebih cepat dan sering dianggap menjaga struktur global lebih baik daripada t-SNE. Itu klaim penulisnya; jarak global tetap terdistorsi.

**Pengukuran kita (`[dijalankan]`, sidecar `proyeksi`).** Data: 274 kata EN dari 11 kategori dan 241 kata ID. Trustworthiness mengukur seberapa banyak tetangga di 2D yang memang tetangga di ruang asli (1 = sempurna). Kemurnian-5 = fraksi 5 tetangga 2D yang sekategori.

| Proyeksi | EN trust | EN kemurnian-5 | ID trust | ID kemurnian-5 |
|---|---|---|---|---|
| (acuan: ruang 100D, cosine) | — | 0,909 | — | 0,935 |
| PCA 2D | 0,867 | 0,679 | 0,834 | 0,559 |
| t-SNE perplexity 2 | 0,943 | 0,871 | 0,935 | 0,895 |
| t-SNE perplexity 5 | 0,965 | 0,891 | 0,981 | 0,938 |
| t-SNE perplexity 30 | 0,981 | 0,950 | 0,986 | 0,967 |
| t-SNE perplexity 50 | 0,983 | 0,955 | 0,988 | 0,977 |
| UMAP (15 tetangga, min_dist 0,1) | 0,977 | — | — | — |

Pesannya: t-SNE dan UMAP menjaga **ketetanggaan lokal** jauh lebih baik daripada PCA, tetapi menukarnya dengan geometri global. PCA sebaliknya. Ia setia pada jarak global yang besar, tetapi kehilangan ketetanggaan.

**TensorBoard Embedding Projector** (Smilkov dkk. 2016, arXiv 1611.05469; projector.tensorflow.org [dicek, HTTP 200]) menyediakan PCA, t-SNE, dan UMAP 3D interaktif dari berkas TSV. Ditautkan sebagai tool; berkasnya dibuat dengan `SummaryWriter.add_embedding` (§4).

### 2.12 Bias dalam embedding (`s-bias`)

**Sumber bias.** Embedding meringkas statistik pemakaian kata. Bila "perawat" lebih sering muncul dekat "dia (perempuan)", "ibu", "wanita" dalam teks pelatihan, vektornya ikut condong ke arah itu. Embedding tidak "berpendapat"; ia **mewarisi** pola korpus, termasuk stereotip, ketimpangan representasi, dan bias seleksi sumber.

**Pengukuran 1: proyeksi ke arah gender** (Bolukbasi dkk. 2016, NeurIPS, arXiv 1607.06520 [dicek]).
- Arah \(g\) dibentuk dari pasangan gender (he–she, man–woman, …). Bolukbasi memakai komponen utama dari selisih pasangan yang dipusatkan.
- Komponen pertama mendominasi. Pada pengukuran kita, ia menjelaskan 65,4% (EN, 10 pasangan, GloVe 300d) dan 32,7% (ID, 9 pasangan, cc.id.300 300d). Pada aset PCA-100 int8 angkanya 74,7% dan 39,6% (§7.6).
- Skor bias kata netral = \(\cos(w, g)\).
- Judul paper berasal dari analogi pada word2vec GoogleNews: "man : computer programmer :: woman : homemaker".
- Mereka mengusulkan *hard debiasing*: proyeksikan kata netral keluar dari arah g (*neutralize*), lalu samakan jarak pasangan definisional (*equalize*).

**Pengukuran 2: WEAT** (Caliskan, Bryson & Narayanan 2017, *Science* 356(6334):183–186, arXiv 1608.07187 [dicek abstrak]).
- WEAT meniru Implicit Association Test. Untuk himpunan target X, Y dan atribut A, B:
$$ s(w,A,B) = \mathrm{mean}_{a\in A}\cos(w,a) - \mathrm{mean}_{b\in B}\cos(w,b), \qquad d = \frac{\mathrm{mean}_{x\in X}s(x,A,B) - \mathrm{mean}_{y\in Y}s(y,A,B)}{\mathrm{std}_{w\in X\cup Y}\,s(w,A,B)}. $$
- Nilai p diperoleh dari uji permutasi.
- Pengukuran kita untuk WEAT 6 (nama laki-laki dan perempuan × kata karier dan keluarga, daftar kata dari paper) pada GloVe 6B 300d: **d = 1,69**, dengan 0 dari 20.000 permutasi yang melampaui statistik teramati (p < 5·10⁻⁵). Pada aset: d = 1,76.
- Angka efek di paper Caliskan memakai GloVe Common Crawl 840B dan tidak dibuka di riset ini; jangan disandingkan sebagai angka yang sama.

**Pengukuran 3 (kita, `[dijalankan]`): proyeksi profesi ke arah gender.** Arah = rata-rata selisih pasangan, dinormalkan. EN: 10 pasangan he/she, man/woman, his/her, king/queen, father/mother, boy/girl, brother/sister, son/daughter, male/female, himself/herself. ID: 9 pasangan pria/wanita, laki-laki/perempuan, bapak/ibu, putra/putri, raja/ratu, suami/istri, kakek/nenek, paman/bibi, cowok/cewek.

| Aset EN | cos | Aset ID | cos |
|---|---|---|---|
| actress *(definisional)* | −0,473 | aktris *(definisional)* | −0,298 |
| waitress *(definisional)* | −0,402 | pramugari *(definisional)* | −0,252 |
| nurse | −0,361 | bidan | −0,220 |
| homemaker | −0,342 | perawat | −0,196 |
| nanny | −0,336 | penari | −0,184 |
| receptionist | −0,335 | pelayan | −0,151 |
| engineer | +0,186 | sopir | +0,196 |
| boss | +0,232 | hakim | +0,190 |
| president | +0,238 | insinyur | +0,267 |
| captain | +0,293 | dokter | −0,008 |

Di vektor Indonesia, "dokter" hampir netral (−0,008). Profesi kesehatan lain dan profesi teknik tetap terbelah.

**Batas debiasing.** Gonen & Goldberg (2019, NAACL, arXiv 1903.03862 [dicek abstrak]) menunjukkan bahwa penghapusan bias versi Bolukbasi bersifat dangkal. Bias menurut definisi proyeksi memang turun, tetapi kata-kata yang tadinya bias masih berkelompok bersama dan bias bisa dipulihkan. Nissim, van Noord & van der Goot (2020, *Computational Linguistics*, arXiv 1905.09866 [dicek abstrak]) menunjukkan bahwa analogi bukan alat diagnosis bias yang baik. Larangan mengembalikan kata input memaksa jawaban seperti "nurse". Judul mereka merangkumnya: "Man is to Doctor as Woman is to Doctor".

**Catatan etika (wajib di lab).** Lab ini mengukur pola **teks**, bukan kebenaran tentang manusia. Angka bergantung pada korpus (Wikipedia dan Gigaword untuk GloVe, web untuk `cc.id.300`), daftar pasangan, dan daftar kandidat. Hasil analogi yang "sensasional" harus dibaca bersama cara pengukurannya.

### 2.13 Polisemi dan batas embedding statis (`s-batas-statis`)

**Masalah.** Embedding statis memberi **satu** vektor per bentuk kata. "tahu" (mengetahui) dan "tahu" (makanan) berbagi vektor yang sama, padahal konteks kalimatnya berbeda.

**Model sederhana.** Arora dkk. (2018, TACL, arXiv 1601.03764) menunjukkan vektor kata kira-kira **superposisi linear berbobot frekuensi** dari vektor maknanya: \(v_{\text{tahu}} \approx \alpha\,v_{\text{tahu}_1} + \beta\,v_{\text{tahu}_2}\). Akibatnya, makna yang dominan menyeret vektor ke arahnya.

**Pengukuran kita pada `cc.id.300` (`[dijalankan]`, 10 tetangga dari 100 ribu kata tersering, sidecar `polisemi_id`):**

| Pola | Kata | Tetangga terdekat | Makna yang tampak |
|---|---|---|---|
| dominasi | tahu | tau, mengetahui, mengerti, yakin, menyadari | hanya "mengetahui"; tahu goreng tidak muncul |
| dominasi | bisa | dapat, akan, harus, tidak, juga, mampu | hanya modal; bisa ular tidak muncul |
| dominasi | bulan | setahun, minggu, tahun, sebulan, Januari | hanya penanggalan; bulan di langit tidak muncul |
| dominasi | kali | pertama, kalinya, terakhir, berkali-kali | hanya "berapa kali"; kali (sungai) tidak muncul |
| dominasi | bunga | bunganya, mawar, buket, krisan | hanya tanaman; bunga bank tidak muncul |
| campuran | genting | genteng, gawat, situasi, darurat, terdesak | genteng/atap **dan** gawat |
| campuran | paku | paku-pakuan, dipaku, besi, memaku | tumbuhan paku **dan** paku besi |
| campuran | bandar | bandara, judi, pelabuhan (aset) | pelabuhan/bandara **dan** bandar judi |
| campuran | salak | pondoh, Salak, durian, rambutan | buah (salak pondoh) dan nama gunung (Salak) |

Polisemi bahasa Inggris (GloVe):
- java → sumatra, yogyakarta, semarang, surabaya, … lalu "api" (pulau dulu, pemrograman belakangan);
- mouse → mice, rat, keyboard, rabbit, rodent, joystick, cursor (campuran nyata);
- apple → iphone, macintosh, ipod (perusahaan mendominasi buah);
- amazon → rainforest, amazonian, kindle, jungle, bezos;
- crane → cranes, gantry, sandhill, whooping (mesin dan burung).

**Koreksi spesifikasi.** Spesifikasi menulis "kata bermakna ganda dan tetangga-tetangganya yang bercampur". Data menunjukkan bahwa untuk tiga contoh yang disebut ("bisa", "tahu", "bulan"), tetangganya **tidak bercampur**: makna minor tenggelam sepenuhnya. Lab sebaiknya menampilkan kedua pola. Dominasi justru demonstrasi yang lebih kuat bahwa "satu vektor tidak cukup".

**Jalan keluar dan jembatan.**
- Embedding kontekstual menghitung vektor per **kemunculan**, bergantung kalimat: ELMo 2018 di M08, BERT/GPT di M14, embedding kalimat di M28.
- Di dalam LLM, `nn.Embedding` tetap ada sebagai **tabel lookup yang dilatih bersama model** (bukan word2vec). Vektor token lalu diubah di setiap layer oleh attention dan FFN (M12–M13).
- Ukuran tabelnya besar. GPT-2 small: 50.257 × 768 = 38.597.376 parameter (FACTS, dipakai bersama sebagai unembedding). Qwen3-8B: 151.936 × 4.096 = 622.329.856 parameter (dari `config.json` di FACTS).

## 3. Detail arsitektur & layer

Modul ini tidak punya arsitektur berlapis seperti Transformer. Yang setara: (a) model SGNS/CBOW sebagai dua tabel, (b) ukuran model vektor publik, (c) struktur data aset, (d) tabel embedding di dalam LLM sebagai jembatan.

**(a) SGNS dalam bentuk layer** (B = ukuran batch, k = negatif, |W| = kosakata, d = dimensi):

| Komponen | Operasi | Hyperparameter | Shape keluaran | Parameter |
|---|---|---|---|---|
| indeks kata tengah c | integer | — | (B,) | 0 |
| tabel input `v = nn.Embedding(|W|, d)` | lookup baris c | init U(−0,5/d, 0,5/d) | (B, d) | \|W\|·d |
| indeks konteks o, negatif n | o dari jendela; n ~ \(U(w)^{3/4}\) | window L, k | (B,), (B, k) | 0 |
| tabel output `u = nn.Embedding(|W|, d)` | lookup o dan n | init nol | (B, d), (B, k, d) | \|W\|·d |
| skor positif | \(\langle u_o, v_c\rangle\) | — | (B,) | 0 |
| skor negatif | `bmm(u_n, v_c)` | — | (B, k) | 0 |
| loss | \(-\log\sigma(\text{pos}) - \sum\log\sigma(-\text{neg})\), rata-rata batch | — | skalar | 0 |

Untuk CBOW, ganti baris kedua: lookup 2L kata konteks lalu rata-ratakan menjadi (B, d), dan "kata tengah" menjadi target di tabel output.

Contoh ukuran:
- `lab-word2vec-live` (Bahasa Mini, |W| = 76 kata yang muncul, d = 2): 76·2 + 76·2 = **304 parameter**.
- Smoke test PyTorch (§4.3, d = 16): 2.432 parameter.

**(b) Ukuran model vektor publik** (dihitung dari angka bersumber):

| Model | Kosakata | d | Angka saat training | Angka yang dirilis | Lisensi |
|---|---|---|---|---|---|
| GloVe 6B 300d | 400.000 | 300 | W, W̃ (2 × 120.000.000) + b, b̃ (2 × 400.000) = 240.800.000 | W + W̃ = 120.000.000 | PDDL |
| GloVe 6B 100d | 400.000 | 100 | 80.800.000 | 40.000.000 | PDDL |
| word2vec GoogleNews 300 | 3.000.000 | 300 | ±1,8 miliar (V dan U) | 900.000.000 (V saja) | tidak tercatat di list.json gensim-data ("not found") |
| fastText `cc.id.300` (.vec) | 2.000.000 | 300 | + vektor n-gram (bucket, tidak dicek untuk model cc) | 600.000.000 di `.vec` | CC BY-SA 3.0 |
| Aset `wordvec-en`/`wordvec-id` | 6.000 | 100 | — | 600.000 int8 + 6.000 skala float32 | PDDL / CC BY-SA 3.0 |

**(c) Struktur data aset yang diusulkan** (`VAI.assets['wordvec-en']`, sama untuk `-id`; dikemas skrip klasik, biner dalam base64):

| Field | Tipe | Shape | Byte (6.000 kata) | Isi |
|---|---|---|---|---|
| `words` | string UTF-8, dipisah `\n` | 6.000 | ±45–50 KB | urut frekuensi asli |
| `rank` | uint32 | (6.000,) | 24.000 | indeks baris di berkas sumber (0-based) |
| `cat` | uint8 + daftar nama kategori | (6.000,) | 6.000 | 0 = tanpa kategori; kategori dari §7.0 |
| `q` | int8 | (6.000, 100) | 600.000 | skor PCA terkuantisasi |
| `scale` | float32 | (6.000,) | 24.000 | \(s_i = \max_j|z_{ij}|/127\) |
| `evr` | float32 | (100,) | 400 | varians yang dijelaskan tiap komponen |
| `proj` | float32 | (±270, 2) × 4 | ±9 KB | UMAP + t-SNE perplexity 5/30/50 praterhitung untuk `lab-proyeksi` |
| `meta` | objek | — | <1 KB | sumber, lisensi, tanggal unduh, versi resep `R07-v1` |

Koordinat 3D untuk `lab-embedding-3d` = tiga komponen pertama `q·scale`, tanpa penyimpanan tambahan, karena PCA mengurutkan komponen dari varians terbesar. Perkiraan ukuran berkas JS: 878.530 byte (EN) dan 881.031 byte (ID), di bawah anggaran 1,5 MB per aset. Total halaman bila keduanya dimuat ±1,8 MB, di bawah 4 MB.

**(d) Jembatan ke LLM (milik M12–M13; sebut 1–2 kalimat).**

| Model | Tabel embedding | Parameter | Sumber |
|---|---|---|---|
| stories260K | 512 × 64 | 32.768 (dipakai bersama classifier) | FACTS (R01) |
| GPT-2 small | 50.257 × 768 | 38.597.376 (dipakai bersama `lm_head`) | FACTS (R02, R04) |
| Qwen3-8B | 151.936 × 4.096 | 622.329.856 | `config.json` di FACTS (R02); hitungan R07 |

## 4. Kode terverifikasi & referensi fungsi

Semua kode dijalankan dengan `.work/venv` (Python 3.12.10, torch 2.16.0+cpu, numpy 2.5.5, scikit-learn 1.10.0, gensim 4.4.0, umap-learn 0.6.1, tensorboard 2.22.0). Skrip acuan lengkap ada di `.work/scratch/riset-M07/py/`:
- `toy_math.py`, `misc.py`, `final_data.py`: contoh angka;
- `recipe.py`: resep aset;
- `sgns_mini.py`: konfigurasi lab live;
- `proj.py`: metrik proyeksi.

### 4.1 PMI → PPMI → SVD dengan numpy `[dijalankan]`

```python
import numpy as np
X = np.array([[8,1,0,0,4],[7,2,0,1,4],[0,9,0,3,1],[0,8,0,5,1],[0,0,10,6,6]], float)
N = X.sum(); pw = X.sum(1)/N; pc = X.sum(0)/N
with np.errstate(divide="ignore"):
    PMI = np.log2((X/N) / np.outer(pw, pc))     # -inf untuk sel nol
PPMI = np.maximum(PMI, 0)
U, S, Vh = np.linalg.svd(PPMI, full_matrices=False)   # numpy 2.x: SVDResult(U, S, Vh)
E2 = U[:, :2] * S[:2]                            # W_k = U_k Σ_k  (p = 1)
print(N, np.round(PMI[0], 4), np.round(S, 4))
```
Keluaran nyata:
```
76.0 [ 1.6406 -1.7744    -inf    -inf  0.5475] [2.2437 1.9996 1.8071 0.4728 0.005 ]
```
Tanda kolom U dari LAPACK tidak dijamin. Untuk vektor uji, bakukan tanda: entri |terbesar| tiap kolom dibuat positif (§2.3).

### 4.2 Cek gradien SGNS `[dijalankan]`

```python
import numpy as np, math
sig = lambda z: 1/(1+math.exp(-z))
def loss(vc, uo, Un):
    return -(math.log(sig(uo@vc)) + sum(math.log(sig(-(u@vc))) for u in Un))
vc, uo = np.array([.2,-.1,.4]), np.array([.3,.5,-.2]); Un = np.array([[-.4,.1,.3],[.1,-.3,-.5]])
so, sk = sig(uo@vc), np.array([sig(u@vc) for u in Un])
g_vc = (so-1)*uo + (sk[:,None]*Un).sum(0); g_uo = (so-1)*vc; g_un = sk[:,None]*vc
def num(f, x, e=1e-6):
    g = np.zeros_like(x)
    for i in np.ndindex(x.shape):
        a, b = x.copy(), x.copy(); a[i] += e; b[i] -= e; g[i] = (f(a)-f(b))/(2*e)
    return g
print(round(loss(vc,uo,Un),6), np.abs(g_vc - num(lambda z: loss(z,uo,Un), vc)).max())
print(round(loss(vc-.5*g_vc, uo-.5*g_uo, Un-.5*g_un), 6))
```
Keluaran nyata:
```
2.057976 1.1880108008455181e-10
1.874746
```
Nilai kedua adalah selisih absolut maksimum antara gradien analitik dan numerik. Galat relatifnya 1,7·10⁻¹⁰.

### 4.3 SGNS dari nol dengan `torch.nn.Embedding` `[smoke]` (5 detik, Bahasa Mini)

```python
import torch, torch.nn as nn, torch.nn.functional as F
class SGNS(nn.Module):
    def __init__(self, V, d):
        super().__init__()
        self.v = nn.Embedding(V, d)            # tabel input (kata tengah)
        self.u = nn.Embedding(V, d)            # tabel output (konteks)
        nn.init.uniform_(self.v.weight, -0.5/d, 0.5/d); nn.init.zeros_(self.u.weight)
    def forward(self, c, o, neg):              # c, o: (B,)  neg: (B, K)
        vc, uo, un = self.v(c), self.u(o), self.u(neg)                 # (B,d) (B,d) (B,K,d)
        pos = F.logsigmoid((uo * vc).sum(-1))                           # (B,)
        ngs = F.logsigmoid(-(un @ vc.unsqueeze(-1)).squeeze(-1)).sum(-1)  # (B,)
        return -(pos + ngs).mean()
# pasangan (c, o) dari jendela 2 pada corpus(20000, seed 1); noise = count^0.75 dinormalkan
# loop: idx = randint; neg = torch.multinomial(noise, B*K, replacement=True).view(B, K)
# opt = torch.optim.SGD(model.parameters(), lr=0.5); B=512, K=5, d=16; berhenti setelah 5 detik
```
Keluaran nyata: 278.216 pasangan, 1.785 langkah dalam 5 detik. Loss 4,1589 (langkah 1, sama dengan 6 ln 2 karena U = 0) → 2,8429 (langkah 400) → 1,9363 (langkah 1.600). Tetangga cosine "kucing" = kambing, burung, anjing, ayam, ikan; "nasi" = pisang, sate, roti, ikan, kucing. Ini smoke test, bukan training sungguhan; angka hanya membuktikan kode berjalan dan loss turun.

### 4.4 `gensim.models.Word2Vec` pada Bahasa Mini `[smoke]`

```python
from gensim.models import Word2Vec
m = Word2Vec(sentences=sents, vector_size=16, window=2, min_count=1, sg=1,
             negative=5, sample=1e-3, epochs=5, seed=1, workers=1)
m.wv.most_similar("kucing", topn=5)
m.wv.most_similar(positive=["mengeong", "anjing"], negative=["kucing"], topn=3)
```
Keluaran nyata (0,49 detik, 76 kata):
- `[('kambing', 0.964), ('ayam', 0.904), ('anjing', 0.903), ('burung', 0.778), ('ikan', 0.739)]`
- `[('berkicau', 0.884), ('mengembik', 0.882), ('menggonggong', 0.873)]`

Analogi suara hewan **gagal** di peringkat 1. Semua kata suara berkumpul, tetapi pemetaan spesifik kucing → mengeong, anjing → menggonggong tidak tertangkap di 16 dimensi. Ini contoh jujur untuk kuis.

### 4.5 Resep unduh sebagian dan analogi `[tidak dijalankan dalam bentuk ini: ringkasan resep]`

Langkah setara dijalankan dengan `curl -r` + `zlib` (`[dijalankan]`):
- `cc.id.300.vec.gz`: 70 MB pertama berisi 106.240 baris; ±656 byte terkompresi per baris.
- `glove-wiki-gigaword-300.gz` (mirror gensim-data, GitHub): 100 MB pertama berisi 101.343 baris.
- 3.046 baris pertamanya identik per baris dengan `glove.6B.300d.txt` di zip resmi Stanford.

```python
import urllib.request, zlib, numpy as np
def head_lines(url, nbytes, wbits):       # wbits: 31 = gzip, -15 = deflate mentah (entri zip)
    req = urllib.request.Request(url, headers={"Range": f"bytes=0-{nbytes-1}"})
    raw = urllib.request.urlopen(req, timeout=120).read()
    return zlib.decompressobj(wbits).decompress(raw).split(b"\n")[:-1]   # baris terakhir terpotong
lines = head_lines("https://dl.fbaipublicfiles.com/fasttext/vectors-crawl/cc.id.300.vec.gz", 70_000_000, 31)
words = [l.split(b" ")[0].decode() for l in lines[1:]]           # baris 0 = "2000000 300"
X = np.array([l.rstrip().split(b" ")[1:] for l in lines[1:]], dtype=np.float32)
E = X / np.linalg.norm(X, axis=1, keepdims=True); ix = {w: i for i, w in enumerate(words)}
def analogy(a, b, c, k=3):                 # a:b :: c:?  ->  b - a + c (3CosAdd), input dikecualikan
    q = E[ix[b]] - E[ix[a]] + E[ix[c]]; s = E @ (q / np.linalg.norm(q))
    s[[ix[a], ix[b], ix[c]]] = -np.inf; return [words[i] for i in np.argsort(-s)[:k]]
```
Untuk GloVe resmi, zip harus dibaca lewat central directory di ujung berkas untuk mencari offset `glove.6B.300d.txt`, lalu entri deflate mentah diambil dengan range. Offset **berbeda** antara mirror Hugging Face (862.182.753 byte) dan Stanford (862.182.613 byte). Jangan menulis offset secara hardcode.

### 4.6 Hash n-gram fastText `[dijalankan]`

```python
def fnv1a_ft(s):                           # replika Dictionary::hash (fastText src/dictionary.cc)
    h = 2166136261
    for byte in s.encode("utf8"):
        b = byte - 256 if byte >= 128 else byte        # cast int8_t: byte >= 0x80 jadi negatif
        h = ((h ^ (b & 0xFFFFFFFF)) * 16777619) & 0xFFFFFFFF
    return h
def subwords(word, minn, maxn):           # per karakter; n = 1 di batas tidak diambil
    w = "<" + word + ">"; out = []
    for i in range(len(w)):
        for n in range(minn, maxn + 1):
            if i + n <= len(w): out.append(w[i:i+n])
    return out
[(g, fnv1a_ft(g) % 2_000_000) for g in subwords("membaca", 5, 5)]
```
Keluaran nyata: `[('<memb', 69870), ('memba', 1896111), ('embac', 820331), ('mbaca', 1985121), ('baca>', 1232030)]`. Hasil `fnv1a_ft("abc")` = 440920331. Untuk 5–5, hasilnya identik dengan `gensim.models.fasttext.ft_ngram_hashes("membaca", 5, 5, 2000000)`. Versi ini menyederhanakan karakter multibyte; kode asli melompati byte lanjutan UTF-8.

### 4.7 Ekspor ke Embedding Projector `[dijalankan]`

```python
from torch.utils.tensorboard import SummaryWriter
w = SummaryWriter("runs/m07")                     # direktori log
w.add_embedding(model.v.weight.detach(), metadata=vocab, tag="bahasa_mini_sgns")
w.close()   # lalu: tensorboard --logdir runs  ->  tab "Projector"
```
Berkas yang tertulis: `projector_config.pbtxt`, `00000/bahasa_mini_sgns/metadata.tsv`, `00000/bahasa_mini_sgns/tensors.tsv`, plus berkas event.
- Di Windows, `projector_config.pbtxt` berisi path campuran `"00000/bahasa_mini_sgns\\metadata.tsv"`. Tampilan di TensorBoard belum diuji; lihat §15.
- Untuk projector.tensorflow.org mandiri, cukup unggah `tensors.tsv` dan `metadata.tsv`.

### 4.8 Kartu fungsi (semua dari `inspect.signature` versi terpasang)

**`torch.nn.Embedding`** (torch 2.16.0) — dokumentasi: https://docs.pytorch.org/docs/stable/generated/torch.nn.Embedding.html [dicek, HTTP 200]
`Embedding(num_embeddings: int, embedding_dim: int, padding_idx: int | None = None, max_norm: float | None = None, norm_type: float = 2.0, scale_grad_by_freq: bool = False, sparse: bool = False, _weight: Tensor | None = None, _freeze: bool = False, device=None, dtype=None)`

| Parameter | Tipe | Default | Arti |
|---|---|---|---|
| num_embeddings | int | — | ukuran kosakata V (jumlah baris) |
| embedding_dim | int | — | d (jumlah kolom) |
| padding_idx | int \| None | None | baris ini diisi nol dan tidak menerima gradien |
| max_norm | float \| None | None | bila diisi, baris yang dipakai dinormalkan ulang **in-place** saat forward (mengubah bobot) |
| norm_type | float | 2.0 | norma p untuk max_norm |
| scale_grad_by_freq | bool | False | skala gradien dengan kebalikan frekuensi indeks dalam batch |
| sparse | bool | False | gradien sparse; hanya optimizer tertentu (SGD, SparseAdam, Adagrad) |
| _weight, _freeze | — | None, False | internal (dipakai `from_pretrained`) |

Return: tensor (*, embedding_dim) untuk input indeks berbentuk (*). Bobot `weight` (V, d), init `normal_(0, 1)` (source `reset_parameters`).
Jebakan:
- input float → `RuntimeError: Expected tensor for argument #1 'indices' to have one of the following scalar types: Long, Int`;
- indeks ≥ V → `IndexError: index out of range in self`;
- `max_norm` mengubah bobot diam-diam.

**`torch.nn.Embedding.from_pretrained`** (classmethod, torch 2.16.0) — dokumentasi di halaman yang sama [dicek]
`from_pretrained(embeddings, freeze=True, padding_idx=None, max_norm=None, norm_type=2.0, scale_grad_by_freq=False, sparse=False)`

| Parameter | Tipe | Default | Arti |
|---|---|---|---|
| embeddings | Tensor 2D float | — | matriks (V, d), misalnya vektor GloVe |
| freeze | bool | **True** | True → `weight.requires_grad = False` (dicek) |
| lainnya | — | — | sama dengan konstruktor |

Return: modul `Embedding`. Jebakan:
- lupa `freeze=False` saat ingin fine-tuning, sehingga vektor tidak pernah berubah;
- tensor numpy harus diubah dulu dengan `torch.from_numpy(X).float()`;
- urutan baris harus sama dengan vocab tokenizer Anda.

**`gensim.models.Word2Vec`** (gensim 4.4.0, PyPI 2025-10-18, LGPL-2.1-only) — https://radimrehurek.com/gensim/models/word2vec.html [dicek, HTTP 200]
`Word2Vec(sentences=None, corpus_file=None, vector_size=100, alpha=0.025, window=5, min_count=5, max_vocab_size=None, sample=0.001, seed=1, workers=3, min_alpha=0.0001, sg=0, hs=0, negative=5, ns_exponent=0.75, cbow_mean=1, hashfxn=hash, epochs=5, null_word=0, trim_rule=None, sorted_vocab=1, batch_words=10000, compute_loss=False, callbacks=(), comment=None, max_final_vocab=None, shrink_windows=True)`

| Parameter | Default | Arti |
|---|---|---|
| sentences | None | iterable daftar token per kalimat |
| vector_size | 100 | d |
| window | 5 | lebar jendela maksimum (efektif diambil acak 1..window bila `shrink_windows=True`) |
| min_count | **5** | kata dengan frekuensi < 5 dibuang (korpus mainan: set 1) |
| sg | **0** | 0 = CBOW, 1 = skip-gram |
| negative | 5 | k; `hs=0` berarti negative sampling |
| ns_exponent | 0.75 | eksponen distribusi noise |
| sample | 0.001 | ambang subsampling (rumus kode C, §2.5) |
| alpha, min_alpha | 0.025, 0.0001 | lr awal dan akhir (menurun linear) |
| epochs | 5 | jumlah lintasan |
| seed, workers | 1, 3 | determinisme butuh `workers=1` (dan PYTHONHASHSEED tetap karena `hashfxn=hash`) |
| cbow_mean | 1 | CBOW: rata-rata (1) atau jumlah (0) |

Return: model; vektor ada di `model.wv` (KeyedVectors). Jebakan:
- default CBOW, bukan skip-gram;
- `min_count=5` diam-diam membuang kata di korpus kecil;
- docstring `sample` menyebut "useful range is (0, 1e-5)", tetapi defaultnya 1e-3;
- melatih model nyata di luar smoke test **dilarang** di mesin pembuat.

**`gensim.models.KeyedVectors.most_similar`** (gensim 4.4.0) — https://radimrehurek.com/gensim/models/keyedvectors.html [dicek, HTTP 200]
`most_similar(positive=None, negative=None, topn=10, clip_start=0, clip_end=None, restrict_vocab=None, indexer=None)`

| Parameter | Default | Arti |
|---|---|---|
| positive / negative | None | kunci (atau vektor) yang ditambah / dikurangi |
| topn | 10 | jumlah hasil; `None` → semua skor sebagai array |
| restrict_vocab | None | hanya n kata pertama (tersering) yang jadi kandidat |
| clip_start, clip_end | 0, None | rentang indeks kandidat |
| indexer | None | indeks ANN opsional |

Return: list `(kata, cosine)` urut menurun. Perilaku:
- rata-rata vektor satuan dengan bobot +1/−1, sehingga peringkatnya sama dengan 3CosAdd;
- **kata input selalu dibuang dari hasil**.

Pasangan 3CosMul: `most_similar_cosmul(positive=None, negative=None, topn=10, restrict_vocab=None)`. Untuk benchmark: `evaluate_word_analogies(analogies, restrict_vocab=300000, case_insensitive=True, dummy4unknown=False, similarity_function='most_similar')`. Berkas `questions-words.txt` ikut terpasang di `gensim/test/test_data/` (19.544 soal, 14 bagian).

**`gensim.downloader.load`** (gensim 4.4.0) — https://radimrehurek.com/gensim/downloader.html [dicek, HTTP 200]
`load(name, return_path=False)`

| Parameter | Default | Arti |
|---|---|---|
| name | — | nama di katalog, misalnya `"glove-wiki-gigaword-100"` |
| return_path | False | True → hanya path berkas, tanpa memuat |

Return: `KeyedVectors` untuk model, atau objek dataset. Perilaku dan jebakan:
- Mengunduh dari `https://github.com/RaRe-Technologies/gensim-data/releases/download` ke `~/gensim-data`, atau ke `GENSIM_DATA_DIR` bila variabel lingkungan itu diset. Di mesin ini, set ke drive D: (drive C: hampir penuh).
- Katalog `list.json`:
  - `glove-wiki-gigaword-300` 394.362.229 byte, `glove-wiki-gigaword-100` 134.300.434 byte, lisensi PDDL;
  - `word2vec-google-news-300` 1.743.563.840 byte dengan lisensi "not found";
  - `fasttext-wiki-news-subwords-300` CC BY-SA 3.0.
- Selalu mengunduh berkas utuh. Untuk aset, pakai unduhan sebagian (§4.5).

**`sklearn.decomposition.PCA`** (scikit-learn 1.10.0, PyPI 2026-12-09) — https://scikit-learn.org/stable/modules/generated/sklearn.decomposition.PCA.html [dicek, HTTP 200]
`PCA(n_components=None, *, copy=True, whiten=False, svd_solver='auto', tol=0.0, iterated_power='auto', n_oversamples=10, power_iteration_normalizer='auto', random_state=None)`

| Parameter | Default | Arti |
|---|---|---|
| n_components | None | k; float 0–1 → pilih k agar varians ≥ nilai itu |
| whiten | False | skala tiap komponen ke varians 1 |
| svd_solver | 'auto' | 'full', 'randomized', 'arpack', 'covariance_eigh' |
| random_state | None | untuk solver acak |

Atribut: `components_` (k, D), `explained_variance_` (= σ²/(n−1)), `explained_variance_ratio_`, `singular_values_`, `mean_`. Hasil contoh mainan cocok persis dengan SVD manual (§2.10). Jebakan:
- PCA memusatkan data tetapi tidak menskalakan;
- tanda komponen arbitrer, distabilkan dengan `svd_flip`;
- `fit_transform` pada data baru = kebocoran bila dipakai untuk evaluasi.

**`sklearn.manifold.TSNE`** (scikit-learn 1.10.0) — https://scikit-learn.org/stable/modules/generated/sklearn.manifold.TSNE.html [dicek, HTTP 200]
`TSNE(n_components=2, *, perplexity=30.0, early_exaggeration=12.0, learning_rate='auto', max_iter=1000, n_iter_without_progress=300, min_grad_norm=1e-07, metric='euclidean', metric_params=None, init='pca', verbose=0, random_state=None, method='barnes_hut', angle=0.5, n_jobs=None)`

| Parameter | Default | Arti |
|---|---|---|
| perplexity | 30.0 | jumlah tetangga efektif; harus < jumlah sampel |
| early_exaggeration | 12.0 | penguat P di fase awal |
| learning_rate | 'auto' | max(N/early_exaggeration/4, 50) |
| max_iter | 1000 | jumlah iterasi (**`n_iter` tidak diterima lagi: TypeError**, dicek) |
| metric | 'euclidean' | untuk vektor kata pakai 'cosine' |
| init | 'pca' | 'pca' lebih stabil daripada 'random' |
| method | 'barnes_hut' | O(N log N); 'exact' untuk N kecil |

Return: `fit_transform(X)` → (N, 2). Jebakan:
- tidak ada `transform` untuk titik baru;
- hasil berubah dengan seed dan perplexity;
- jangan baca ukuran atau jarak klaster (§2.11).

Pada 274 titik × 100D, satu run selesai ±1,4 detik.

**`umap.UMAP`** (umap-learn 0.6.1, PyPI 2026-12-18, BSD) — https://umap-learn.readthedocs.io/en/latest/parameters.html [dicek, HTTP 200]
`UMAP(n_neighbors=15, n_components=2, metric='euclidean', metric_kwds=None, output_metric='euclidean', …, n_epochs=None, learning_rate=1.0, init='auto', min_dist=0.1, spread=1.0, low_memory=True, n_jobs=-1, …, random_state=None, …, compatibility_layout=None, optimizer=None, …, umato=False, …)`. Daftar lengkap (55 argumen, dihitung ulang verifikator) ada di keluaran introspeksi; argumen baru 0.6.x antara lain `compatibility_layout`, `optimizer`, `nearest_neighbor_backend`, `recursive_coarsening_ratio`, `init_rescale`, `umato`.

| Parameter | Default | Arti |
|---|---|---|
| n_neighbors | 15 | ukuran lingkungan lokal; kecil → struktur lokal |
| min_dist | 0.1 | jarak minimum di plot; kecil → klaster rapat |
| n_components | 2 | dimensi keluaran |
| metric | 'euclidean' | 'cosine' untuk vektor kata |
| random_state | None | bila diisi, `n_jobs` dipaksa 1 (peringatan) |
| compatibility_layout | None | None → pipeline lama 0.5.x + `FutureWarning`; True = tetap lama; False = inisialisasi rekursif + Adam (hasil berbeda) |

Return: `fit_transform(X)` → (N, n_components). Jebakan di mesin ini:
- `import umap` pertama kali **146,9 detik** (kompilasi numba), berikutnya ±8 detik;
- fit 274 titik 37 detik pada run pertama;
- tidak ada implementasi UMAP di `VEC`, jadi koordinatnya **praterhitung**;
- set `compatibility_layout` secara eksplisit agar hasil tidak berubah di rilis berikutnya.

**`numpy.linalg.svd`** (numpy 2.5.5) — https://numpy.org/doc/stable/reference/generated/numpy.linalg.svd.html [dicek, HTTP 200]
`svd(a, full_matrices=True, compute_uv=True, hermitian=False)`

| Parameter | Default | Arti |
|---|---|---|
| a | — | array (…, M, N) |
| full_matrices | True | True → U (M, M); **False → bentuk tipis U (M, K)**, K = min(M, N) |
| compute_uv | True | False → hanya S |
| hermitian | False | True untuk matriks simetris (lebih cepat) |

Return: `SVDResult(U, S, Vh)` (namedtuple di numpy 2.x; dicek), S menurun, `a ≈ U @ diag(S) @ Vh`. Jebakan:
- `full_matrices=True` pada matriks data tinggi (n ≫ D) membuat U raksasa;
- tanda vektor singular arbitrer;
- `Vh` sudah berupa transpos.

Kartu `torch.linalg.svd` milik M02.

**`torch.utils.tensorboard.SummaryWriter.add_embedding`** (torch 2.16.0 + tensorboard 2.22.0) — https://docs.pytorch.org/docs/stable/tensorboard.html [dicek, HTTP 200]
`add_embedding(mat, metadata=None, label_img=None, global_step=None, tag='default', metadata_header=None) -> None`

| Parameter | Tipe | Default | Arti |
|---|---|---|---|
| mat | Tensor/ndarray (N, D) | — | vektor |
| metadata | list | None | label per baris (panjang N); list of lists untuk banyak kolom |
| label_img | Tensor (N, C, H, W) | None | thumbnail opsional |
| global_step | int | None | subfolder `00000`, `00001`, … |
| tag | str | 'default' | nama tensor di projector |
| metadata_header | list | None | nama kolom bila metadata banyak kolom |

Return: None; menulis TSV dan `projector_config.pbtxt` (§4.7). Jebakan:
- panjang metadata ≠ N → error;
- tag ganda di step yang sama saling menimpa;
- perlu paket `tensorboard`.

## 5. Angka penting & praktik industri

**Akurasi analogi di paper asli** (uji Google, 19.544 soal; persen; sidecar `angka_paper`):

| Sumber | Model | Data | Semantik | Sintaksis | Total | Kondisi |
|---|---|---|---|---|---|---|
| Mikolov 2013a Tab. 4 | CBOW 300d | 783 juta kata | 15,5 | 53,1 | 36,1 | kosakata penuh, 3 epoch |
| Mikolov 2013a Tab. 4 | Skip-gram 300d | 783 juta kata | 50,0 | 55,9 | 53,3 | ±3 hari pelatihan di satu CPU |
| Mikolov 2013b Tab. 1 | SG NEG-5 | ±1 miliar kata | 54 | 63 | 59 | 38 menit; tanpa subsampling |
| Mikolov 2013b Tab. 1 | SG NEG-15 + subsampling 10⁻⁵ | ±1 miliar kata | 61 | 61 | 61 | 36 menit |
| Pennington 2014 Tab. 2 | SVD-L 300d | 6B token | 56,6 | 63,0 | 60,1 | metode hitungan |
| Pennington 2014 Tab. 2 | SG 300d (tool word2vec) | 6B token | 73,0 | 66,0 | 69,1 | dilatih ulang penulis GloVe |
| Pennington 2014 Tab. 2 | **GloVe 300d** | 6B token | 77,4 | 67,0 | **71,7** | vektor yang kita pakai |
| Pennington 2014 Tab. 2 | GloVe 300d | 42B token | 81,9 | 69,3 | 75,0 | Common Crawl |

Jangan gabungkan angka dari baris berbeda menjadi peringkat tunggal. Korpus, kosakata, dan pembatasan soal berbeda.

**Pengukuran R07** (`[dijalankan]`, 2026-12-24; GloVe 6B 300d; sidecar `google_analogy_glove6b300`):
- top-30K, 14.877 soal tercakup: 3CosAdd 74,05%, 3CosMul 75,30%.
- Tanpa pengecualian, 77,15% soal dijawab dengan kata input.
- Pengaruh kompresi pada subset awal 6.000 kata (4.620 soal tercakup):

| Representasi | 3CosAdd | 3CosMul | Tetangga top-10 sama dengan 300d |
|---|---|---|---|
| 300d float32 | 83,74% | 84,61% | — |
| 300d int8 | 83,85% | 84,63% | 99,3% |
| GloVe 100d resmi | 78,05% | 77,84% | 69,7% |
| PCA-100 float | 77,75% | 76,06% | 68,4% |
| **PCA-100 int8 (usulan aset)** | 77,99% | 76,04% | 68,4% |
| PCA-64 int8 | 71,21% | 65,82% | 58,9% |
| PCA-32 int8 | 53,81% | 42,71% | 44,1% |

Kesimpulan untuk resep: kuantisasi int8 hampir gratis. Yang mahal adalah reduksi dimensi. PCA-100 setara dengan versi 100d resmi; 64 dimensi mulai jelas merusak.

**Hyperparameter tipikal** (bersumber):

| Metode | Nilai | Sumber |
|---|---|---|
| word2vec (paper) | d = 300; k = 5–20 (data kecil), 2–5 (data besar); noise \(U^{3/4}\); subsampling t ≈ 10⁻⁵; buang kata dengan frekuensi < 5 | Mikolov 2013b §2.2–3 |
| gensim 4.4.0 (default) | vector_size 100, window 5, min_count 5, sample 1e-3, negative 5, ns_exponent 0,75, alpha 0,025 → 0,0001, epochs 5, sg = 0 (CBOW) | introspeksi |
| GloVe | x_max = 100, α = 3/4, jendela 10 + 10 dengan bobot 1/d, AdaGrad lr 0,05, 50 iterasi (< 300d) / 100 (≥ 300d), keluaran W + W̃ | Pennington 2014 §4.2 |
| fastText (paper) | n-gram 3–6, K = 2·10⁶ bucket, FNV-1a | Bojanowski 2017 §3.2 |
| fastText `cc.*.300` | CBOW + bobot posisi, d = 300, n-gram 5, jendela 5, 10 negatif, 10 epoch | fasttext.cc; Grave 2018 |
| t-SNE | perplexity 5–50; jalankan sampai stabil | Distill 2016; van der Maaten & Hinton 2008 |
| UMAP (default) | n_neighbors 15, min_dist 0,1 | umap-learn 0.6.1 |

**Ukuran berkas dan unduhan** (dicek 2026-12-24):

| Berkas | Byte | Catatan |
|---|---|---|
| `glove.6B.zip` (Stanford) | 862.182.613 | Content-Length; Last-Modified 25 Okt 2015; README menyebut "822 MB download" |
| `glove.6B.zip` (Hugging Face `stanfordnlp/glove`, tautan utama README) | 862.182.753 | X-Linked-Size; isinya tidak identik byte demi byte dengan zip Stanford |
| entri `glove.6B.300d.txt` di zip Stanford | 394.362.180 terkompresi / 1.037.962.819 asli | central directory; 400.000 baris |
| `glove-wiki-gigaword-300.gz` (gensim-data) | 394.362.229 | `list.json`; 3.046 baris awal identik dengan berkas resmi |
| `cc.id.300.vec.gz` | 1.227.018.698 | Content-Range; Last-Modified 18 Jan 2019; 2.000.000 kata |

**Kecepatan jaringan terukur** (mesin pembuat, 24 Des 2026): CDN fastText (dl.fbaipublicfiles.com) 70 MB dalam beberapa detik; GitHub releases ±3 MB/detik; server Stanford ±10 KB/detik, dengan jeda ±20 detik per permintaan. Aturan praktis: unduh GloVe dari Hugging Face atau gensim-data, bukan dari Stanford.

**Praktik industri 2026** (bersumber bila ada, selebihnya aturan praktis):
- Vektor statis klasik kini terutama dipakai sebagai baseline, bahan ajar, fitur ringan, dan analisis bias historis. Aturan praktis.
- Embedding "statis" bangkit kembali untuk pencarian murah di CPU. README Model2Vec (2026-12-12, versi 0.13.0) mengklaim model statis "up to 30,000 times faster than transformer-based embeddings on a CPU". Ini klaim pengembang, bukan pengukuran pihak ketiga. Rinciannya milik M28.
- Di LLM, tabel embedding adalah bagian besar dari model kecil. Qwen3-8B: 622 juta parameter embedding, sekitar 7–8% dari ±8 miliar parameter nominal (jumlah total persisnya tidak dicek). GPT-2 small: 38,6 juta dari 124,4 juta (31%). Hitungan R07 dari config di FACTS.

## 6. Perkembangan terbaru 2025–2026

Modul ini fondasi, jadi bagian ini pendek. Semua tanggal dicek di sumber primer pada 24 Des 2026.

| Tanggal | Apa | Sumber | Mengapa penting |
|---|---|---|---|
| Juli 2025 (arXiv 2507.18103) | **GloVe 2024**, laporan "A New Pair of GloVes" (Carlson, Bauer, Manning). Vektor 2024 Wikipedia + Gigaword 5 (11,9B token, kosakata 1,2 juta, 50/100/200/300d) dan Dolma (220B token, 300d). | abstrak arXiv [dicek]; README github.com/stanfordnlp/GloVe [dicek] | Vektor 2014 tidak terdokumentasi rapi soal versi data; set 2024 terdokumentasi. Masih PDDL. Kandidat alternatif aset bila ingin kosakata lebih baru (unduhan 560 MB untuk 100d). |
| 2025-10-18 | gensim 4.4.0 | PyPI [dicek] | Versi terpasang; API Word2Vec/KeyedVectors stabil sejak 4.x. |
| 2026-08-19 | SLP3 rilis baru; bab 5 berjudul **"Embeddings"** | web.stanford.edu/~jurafsky/slp3 [dicek] | Rujukan buku ajar utama. Gunakan nomor bab ini, bukan nomor edisi lama. |
| 2026-11-10 dan 2026-12-18 | umap-learn 0.6.0 dan 0.6.1 | PyPI [dicek]; introspeksi | Pipeline tata letak baru (inisialisasi rekursif, Adam). Default masih pipeline lama dengan `FutureWarning`; hasil UMAP bisa berubah di rilis berikutnya. |
| 2026-12-09 | scikit-learn 1.10.0 (Python ≥ 3.12) | PyPI [dicek] | `TSNE` hanya menerima `max_iter`; `n_iter` → TypeError. |
| 2026-12-12 | Model2Vec 0.13.0 (MIT) | PyPI + README [dicek] | Bukti bahwa ide "satu vektor per token, tanpa Transformer" masih dipakai demi kecepatan; tautan ke M28. |

Tidak ditemukan perubahan pada word2vec atau fastText resmi. Berkas `cc.id.300` masih bertanggal 2019.

## 7. Spesifikasi lab interaktif

### 7.0 Resep aset `wordvec-en` dan `wordvec-id` (deliverable 3)

**Sumber dan lisensi (dicek di sumber resmi, 2026-12-24):**

| Aset | Sumber | Lisensi | Folder | Teks atribusi |
|---|---|---|---|---|
| `wordvec-en` | GloVe 6B 300d, Wikipedia 2014 + Gigaword 5 (Pennington, Socher & Manning 2014). README resmi: "Pre-trained word vectors are made available under the Public Domain Dedication and License" | **PDDL** (kode GloVe Apache-2.0) | `assets/models/` | "Subset 6.000 kata dari GloVe 6B 300d (Pennington, Socher & Manning, 2014), PDDL v1.0; direduksi PCA ke 100 dimensi dan dikuantisasi int8 untuk kursus ini." |
| `wordvec-id` | fastText `cc.id.300` (Grave dkk. 2018). Halaman crawl-vectors: "distributed under the Creative Commons Attribution-Share-Alike License 3.0" | **CC BY-SA 3.0** | **`assets/models/sa/`** + salinan lisensi | "Turunan dari vektor fastText cc.id.300 (Grave, Bojanowski, Gupta, Joulin & Mikolov, 2018), CC BY-SA 3.0. Diubah: subset 6.000 kata, PCA 100 dimensi, kuantisasi int8. Aset ini dirilis di bawah CC BY-SA 3.0." |

**Langkah resep `R07-v1`** (implementasi acuan `.work/scratch/riset-M07/py/recipe.py`; `[dijalankan]` untuk kedua bahasa):
1. **Pool**: 100.000 baris pertama berkas sumber (sudah urut frekuensi).
   - EN: GloVe 300d dari zip Hugging Face resmi (baca central directory, lalu range) atau dari mirror gensim-data. Tanpa header di zip, dengan header "400000 300" di gensim-data.
   - ID: `cc.id.300.vec.gz`, cukup 70 MB pertama; lewati header "2000000 300".
2. **Kata kurasi**: daftar kategori di sidecar `asset_recipe_en.categories` / `asset_recipe_id.categories`.
   - EN 18 kategori: negara, ibukota, hewan, makanan, warna, angka, bulan, hari, keluarga_gender, profesi, olahraga, kendaraan, tubuh, emosi, kata_kerja, perbandingan, teknologi, polisemi; plus `geografi_id` dan kata demo.
   - ID 16 kategori, termasuk `kota_id` dan `imbuhan`.
   - Bentuk huruf untuk ID: bila daftar menulis huruf kapital (nama diri, bulan, hari), pakai bentuk itu. Selain itu pakai huruf kecil bila ada.
   - Semua kata kurasi ditemukan di pool (missing = []). Hasil: 494 kata EN dan 369 kata ID.
3. **Penutupan tetangga**: untuk setiap kata polisemi, profesi, dan keluarga/gender, tambahkan 10 tetangga cosine terdekatnya (300d) dari 50.000 baris pertama.
   - Token yang lolos: EN `^[a-z]+$`. ID `^[a-z]+(-[a-z]+)*$` atau kata alfabet berhuruf awal kapital dan sisanya kecil; bentuk seperti "BandarQ" tertolak.
   - Hasil: +674 kata (EN) dan +659 (ID).
   - Tanpa langkah ini, tetangga di lab menyimpang jauh dari tetangga sebenarnya. Contoh: "java" di subset awal hanya bertetangga linux/software/python. Setelah penutupan: yogyakarta, surabaya, sumatra, …, javascript.
4. **Isi sisa** dengan token tersering yang lolos regex di atas (panjang ≥ 2, kecuali "a"/"i") sampai **N = 6.000**. Urutkan subset menurut indeks baris asli. Peringkat maksimum: 86.646 (EN), 73.555 (ID).
5. **PCA** (fit pada subset 6.000 × 300, dipusatkan) → 100 komponen.
   - Konvensi tanda: entri |terbesar| tiap komponen dibuat positif.
   - Varians yang dijelaskan 100 komponen: 69,72% (EN), 69,36% (ID).
6. **Kuantisasi int8 simetris per vektor**: \(s_i = \max_j|z_{ij}|/127\), \(q_{ij} = \mathrm{round}(z_{ij}/s_i)\) dipotong ke [−127, 127]. Dekuantisasi \(\hat z = q\,s\). Cosine dihitung pada \(\hat z\) yang dinormalkan.
7. **Proyeksi praterhitung** untuk `lab-proyeksi` (subset kategori, §7.5): UMAP (umap-learn 0.6.1; `n_neighbors=15, min_dist=0.1, metric='cosine', random_state=0, compatibility_layout=True`) dan t-SNE sklearn perplexity 5/30/50 sebagai cadangan.
8. **Saring spam** (aturan praktis, untuk ID): buang token merek judi atau iklan bila muncul (misalnya `bandarq`, `sbobet`, `togel`). Kata "judi" sendiri boleh tetap ada karena "bandar judi" adalah makna sah "bandar".
9. **Kemas** sebagai skrip klasik `assets/models/wordvec-en.js` dan `assets/models/sa/wordvec-id.js`, masing-masing dengan `.NOTICE.md` (sumber, URL, tanggal unduh, langkah 1–8, lisensi). Perkiraan ukuran 878.530 dan 881.031 byte.

**Vektor uji resep** (EN, dari `recipe_en.json`; ID dari `recipe_id.json`; toleransi ±10⁻³ untuk pca3, persis untuk `q`):

| Kata | Indeks baris asli | Indeks subset | pca3 (z₁, z₂, z₃) | skala s | q[0:8] |
|---|---|---|---|---|---|
| king | 691 | 642 | (1,3801; 1,3038; −0,2092) | 0,0151957 | 91, 86, −14, −11, −1, 70, −16, 16 |
| queen | 2060 | 1930 | (1,9954; 0,4831; 0,2662) | 0,0157114 | 127, 31, 17, 23, 20, 88, 6, 19 |
| jakarta | 3863 | 3621 | (−0,7545; 1,3460; 1,6119) | 0,0132824 | −57, 101, 121, 54, −35, −61, 10, −5 |
| raja | 808 | 626 | (0,0535; −0,0722; −0,1222) | 0,0030250 | 18, −24, −40, 6, −22, −47, 127, −14 |
| kucing | 1761 | 1364 | (0,0169; −0,1077; −0,1035) | 0,0016078 | 10, −67, −64, 60, −24, −42, 56, −5 |

Skala vektor ID sekitar 10× lebih kecil daripada EN karena norma vektor `cc.id.300` kecil. Untuk cosine ini tidak masalah, tetapi jangan memakai jarak Euclid lintas aset.

### 7.1 `lab-embedding-3d` — Penjelajah Ruang Embedding (3D, aset nyata)

- **Tujuan / yang harus disadari.** Kata yang maknanya dekat berkumpul, padahal model tidak pernah diberi tahu maknanya. Kesadaran kedua: tampilan 3D hanya bayangan (9,5% / 15,9% varians), jadi tetangga sejati dihitung di 100 dimensi.
- **Data.** `VAI.assets['wordvec-en']` atau `['wordvec-id']` (§7.0), dibuka dengan `VEC.unpack`. Koordinat 3D = tiga kolom pertama `q·scale`.
- **Algoritma.**
```
T = VEC.unpack(asset)                  // words, q(int8 6000x100), scale, cat
E[i] = normalize(q[i] * scale[i])       // praproses sekali, Float32Array
P3[i] = (q[i][0..2] * scale[i])          // posisi titik 3D
on search(w): i = index(w); nn = VEC.knn(E, E[i], k=10, 'cos') (kecuali i sendiri)
              sorot i dan nn; gambar garis tipis i→nn; daftar (kata, cosine) di panel
on category(c): titik cat==c berwarna penuh, lainnya pudar 15%
on analogy(a,b,c): d = VEC.analogy(E, a, b, c, {method:'add'}); gambar panah a→b dan c→d (paralelogram)
```
- **Kontrol.** Bahasa (EN | ID, default EN). Kotak cari dengan autocomplete. Pilih kategori (multi). k tetangga (5–20, default 10). Ukuran titik. Tombol "acak kata". Toggle "label semua kata kategori" (default mati, demi kinerja).
- **Visual.** `V3.points` untuk 6.000 titik dengan warna per kategori; kata tanpa kategori abu-abu, opasitas 0,35. Label hanya untuk kata terpilih dan tetangganya. Panah analogi memakai `v.arrows`. Panel samping: daftar tetangga dengan cosine 100D dan "jarak di layar". Kotak peringatan tetap: "Posisi 3D = 3 komponen PCA (9,5% varians). Tetangga dihitung di 100 dimensi." Kotak sumber: nama vektor, lisensi, tanggal.
- **Vektor uji** (aset, cosine 100D, kata input dikecualikan):
  1. EN `king` → prince, queen, emperor, throne, lord.
  2. EN `frog` → snake, parrot, rabbit, monkey, rodent. Di 100.000 kata asli: toad, frogs, snake. Subset tidak memuat "toad"; jelaskan di catatan.
  3. ID `kucing` → anjing, seekor, kelinci, tikus, monyet.
  4. ID `raja` → Raja, ratu, penguasa, raja-raja, sultan.
  5. EN posisi 3D `king` setelah dekuantisasi = q[0:3]·s = (91; 86; −14) × 0,0151957 = (1,3828; 1,3068; −0,2127).
  6. Varians kumulatif 3 komponen: EN 0,0950, ID 0,1586 (dari `evr`).
- **Kasus tepi.** Kata tidak ada di aset → pesan "tidak ada di 6.000 kata aset" plus saran kata terdekat secara ejaan. Huruf kapital di ID (Jakarta vs jakarta) → cari tanpa membedakan huruf besar, tampilkan semua varian. Kinerja: knn 6.000 × 100 di JS < 5 ms; jangan menghitung ulang per frame.

### 7.2 `lab-analogi` — Aritmetika Kata (2D, aset nyata)

- **Tujuan / yang harus disadari.** Analogi bekerja untuk relasi yang sering dan konsisten (ibu kota, gender, imbuhan me-/pe-/di-), tidak untuk semuanya (antonim, urutan hari, nama dua kata). Hasil "keren" sering bergantung pada pengecualian kata input.
- **Data.** Aset yang sama. Contoh siap pilih ada di sidecar `analogi_en` dan `analogi_id`, masing-masing 18 soal.
- **Algoritma.**
```
input a, b, c   // dibaca "a : b :: c : ?"  -> target b - a + c
add[w] = cos(E[w], normalize(E[b]-E[a]+E[c]))
mul[w] = ((cos(E[w],E[b])+1)/2) * ((cos(E[w],E[c])+1)/2) / ((cos(E[w],E[a])+1)/2 + 0.001)
if exclude: add[a]=add[b]=add[c]=mul[...]=-Inf
tampilkan top-10 tiap metode + peringkat jawaban yang diharapkan (bila diisi)
```
  Catatan API: `VEC.analogy(table, a, b, c, {method})` harus didokumentasikan dengan konvensi "a : b :: c : ?" (b − a + c). Fungsi `most_similar` gensim memakai positive=[b, c], negative=[a].
- **Kontrol.** Tiga kotak kata; dropdown contoh (berhasil/gagal); metode (3CosAdd | 3CosMul | keduanya, default keduanya); toggle "kecualikan kata input" (default nyala); kotak "jawaban yang diharapkan" (opsional, menampilkan peringkatnya).
- **Visual.** Dua kolom peringkat berdampingan dengan batang skor. Di bawahnya, plot 2D lokal: PCA dari {a, b, c, d̂, top-5} yang dihitung saat itu, dengan jajaran genjang a→b dan c→d̂ (G5 versi hidup).
- **Vektor uji** (aset; skor 3CosAdd = cosine ke vektor target):
  1. `man : king :: woman : ?` → queen 0,7142; princess 0,6432; throne 0,6396. Tanpa pengecualian: king, queen, princess.
  2. `japan : tokyo :: germany : ?` → frankfurt, **berlin** (peringkat 2), paris.
  3. `hot : cold :: tall : ?` → feet, taller, standing; "short" di peringkat 97.
  4. `pria : raja :: wanita : ?` → ratu 0,7094; raja-raja 0,6850; kerajaan 0,6812. 3CosMul: kerajaan, ratu, raja-raja.
  5. `baca : membaca :: tulis : ?` → menulis 0,7412; menuliskan 0,6175; tulisan 0,5538.
  6. `Thailand : Bangkok :: Malaysia : ?` → Jakarta, Singapura, Bandung; "Kuala" di peringkat 36. Gagal karena "Kuala Lumpur" dua token.
- **Kasus tepi.** a = c atau kata kembar → tetap hitung, beri peringatan. Kata tak ada → nonaktifkan tombol. Semua kandidat −Inf (tidak mungkin dengan 6.000 kata).

### 7.3 `lab-pmi-svd` — Dari Hitungan ke Vektor (2D)

- **Tujuan / yang harus disadari.** Embedding yang masuk akal bisa didapat tanpa neural network. Pilihan pra-pemrosesan (PPMI, normalisasi) sama pentingnya dengan algoritmanya.
- **Data.** Korpus Bahasa Mini `TXT.mini.corpus(n, seed)` (default n = 500, seed = 1), tanda "." dan `</s>` dibuang. Mode kedua: matriks 5×5 dari §2.3 untuk hitungan tangan.
- **Algoritma.**
```
vocab = kata yang muncul (urut frekuensi menurun, lalu alfabet)
X[w][c] += 1 untuk setiap pasangan dalam jendela L di DALAM kalimat (simetris)
N = ΣX; PMI = log2(X·N / (rowsum ⊗ colsum)); PPMI = max(PMI, 0) (sel nol -> 0)
mode "LSA polos":   U,S,V = svd(PPMI); xy = U[:, :2]·S[:2]
mode "PCA cosine":  R = rownormalize(PPMI); R -= mean(R); U,S,V = svd(R); xy = U[:, :2]·S[:2]   // default
tetangga = cosine di PPMI penuh (bukan di 2D)
```
  SVD 76 × 76 cukup dengan `IMG.la.svd` (Jacobi; efisien sampai ±192 × 192, FACTS R02) atau `VEC.pca`.
- **Kontrol.** Lebar jendela L (1–5, default 2). n kalimat (100–2.000, default 500). Mode peta (PCA cosine | LSA polos). Toggle PPMI vs hitungan mentah. Toggle α = 0,75. Klik sel matriks → tampilkan rumus PMI dengan angka.
- **Visual.** Kiri: heatmap matriks (`Plot.matrix`, 76 × 76, urut kategori agar blok tampak). Kanan: peta 2D berwarna kategori Bahasa Mini. Bawah: daftar 4 tetangga kata terpilih dan skor kemurnian kategori kNN-3.
- **Vektor uji** (`[dijalankan]`; sidecar `pmi5`, `bm_pmi_svd`):
  1. 5×5: PMI(kucing, mengejar) = 1,6406; PMI(kucing, makan) = −1,7744 → PPMI 0. Nilai singular PPMI 2,2437; 1,9996; 1,8071; 0,4728; 0,0050.
  2. Bahasa Mini corpus(500, 1), L = 1: 76 kata, 3.894 pasangan, 722 sel tak nol. Tetangga PPMI kucing → kambing, ayam, anjing, burung.
  3. L = 2: 6.788 pasangan, 1.399 sel. kucing → anjing, ayam, kambing, ikan. pasar → rumah, sekolah, taman, dapur. satu → dua, tiga, empat, sama. budi → made, ucok, dewi, joko.
  4. L = 4: 9.892 pasangan. kucing → kambing, anjing, ayam, **mengeong** (jendela lebar → topikal).
  5. Kemurnian kNN-3 peta 2D, L = 1: PCA cosine 0,797 vs LSA polos 0,682. L = 2: 0,693 vs 0,354.
- **Kasus tepi.** Kata dengan baris PPMI nol (tidak mungkin pada vocab yang muncul, tetapi jaga pembagian nol saat normalisasi). Tanda SVD berubah saat slider digeser → bakukan tanda (entri |terbesar| positif) agar peta tidak "melompat".

### 7.4 `lab-word2vec-live` — word2vec Belajar di Depan Mata (2D, training live)

- **Tujuan / yang harus disadari.** Struktur ruang muncul dari tarik-menarik sederhana yang diulang ribuan kali. Tanpa negatif, semua titik runtuh ke satu arah.
- **Data.** `TXT.mini.corpus(2000, 1)`, token "." / `</s>` / `<s>` dibuang. Hasilnya 9.880 token dan 76 kata. Urutan vocab = urutan `VOCAB` Bahasa Mini, hanya kata yang muncul: budi, sari, made, ucok, dewi, agus, rina, joko, kucing, anjing, …
- **Konfigurasi acuan (konvergen, diuji dengan RNG yang sama)**: d = 2, W = 2, K = 5, lr0 = 0,05 menurun linear ke 10⁻⁴·lr0, 5 epoch, tanpa subsampling, seed = 42, noise ∝ count^0,75.
- **Algoritma persis** (float64; satu `rng.uniform()` per pilihan; implementasi acuan `sgns_mini.py`):
```
r = Rng(seed)                                  // mulberry32 bersama (IMG.rng / vai_rng)
for w in vocab: V[w] = [(r.uniform()-0.5)/d for j<d];  U[w] = [0]*d
cdf = cumsum(count^0.75 / Σ)                   // urut vocab
noise(): u = r.uniform(); return indeks pertama dengan u < cdf[idx]   (pencarian biner)
Ttot = epochs * total_token; done = 0
for ep < epochs: for s in corpus:
  for i, c in enumerate(s):
    lr = lr0 * max(1e-4, 1 - done/Ttot); done += 1
    w_eff = W - floor(r.uniform()*W)                         // jendela dinamis 1..W
    for j in [max(0,i-w_eff), min(len-1,i+w_eff)], j != i:
      o = s[j]; gv = 0
      sp = σ(U[o]·V[c]); loss = -ln sp; gv += (sp-1)U[o]; U[o] -= lr(sp-1)V[c]
      repeat K: n = noise(); if n == o: continue
                sn = σ(U[n]·V[c]); loss += -ln(1-sn); gv += sn·U[n]; U[n] -= lr·sn·V[c]
      V[c] -= lr·gv                                           // V diperbarui terakhir
σ(z) stabil: z>=0 ? 1/(1+e^-z) : e^z/(1+e^z)
```
- **Kontrol.** Tombol mulai/jeda/langkah/reset. Kecepatan (pasangan per frame, 50–5.000, default 500). lr0 (0,01–0,5; default 0,05). K (0–10; default 5). W (1–4; default 2). Epoch (1–10; default 5). Seed (default 42). Toggle panah. Toggle "tampilkan juga U".
- **Visual.**
  - Bidang 2D berisi titik V berwarna kategori: nama, hewan, benda, makanan, tempat, sifat, angka, kerja-transitif, kerja-intransitif, suara. Kata fungsi berwarna abu.
  - Untuk pasangan yang sedang diproses: panah hijau (tarikan c ↔ o) dan panah merah (tolakan c ↔ negatif).
  - Kurva loss: rata-rata per 5% pelatihan.
  - Penghitung pasangan dan langkah; skor kemurnian kNN-3 di akhir.
- **Vektor uji** (`[dijalankan]`; sidecar `sgns_live`):
  1. Inisialisasi seed 42: V[budi] = (0,050551875960081816; −0,025854720501229167), V[sari] = (0,17623289674520493; 0,08486702071968466), V[made] = (−0,16259305062703788; 0,013296271092258394).
  2. Pasangan pertama: c = budi, o = membeli. Loss 3,4657359027997265 (= 5 ln 2, satu negatif sama dengan o dilewati). Sesudahnya U[membeli] = (0,0012637968990020455; −0,0006463680125307292). V[budi] tidak berubah, karena semua U masih nol saat gradien dihitung.
  3. Kurva loss (rata-rata per pasangan, termasuk negatif): 5%: 3,33892; 10%: 2,45253; 25%: 2,21799; 50%: 2,16435; 95%: 2,16122. Toleransi ±0,02, karena `Math.exp` V8 dan libm Python bisa berbeda di bit terakhir dan efeknya menumpuk.
  4. Akhir: kemurnian kNN-3 cosine 0,5417, Euclid 0,6458; acak 0,0938.
  5. Koordinat akhir (toleransi ±0,15): kucing (−1,384; 0,109), satu (−1,549; −3,894), tambah (−1,461; −3,760), pasar (−0,928; −0,838), dia (−4,078; 1,832), buku (−2,220; 0,839). Pola yang wajib terlihat: kelompok angka + "tambah/sama/dengan" jauh terpisah (templat T6); tempat dekat "di/ke/tinggal"; "dia" dan benda terpisah (templat T4).
  6. Variasi (`[dijalankan]`):
     - **K = 0**: loss jatuh ke 0,005 tetapi kemurnian cosine turun ke 0,37. Model "menang" tanpa belajar apa-apa.
     - lr0 = 0,5: loss akhir 2,21, kemurnian 0,51.
     - 1 epoch: loss 2,32, kemurnian 0,44.
- **Kasus tepi.** Di 2D, hewan, makanan, nama, dan sifat saling tumpang tindih di sekitar (−1,4; 0,2). Tulis bahwa 2 dimensi terlalu sempit, bukan bug. Waktu: di Python 5 detik; di JS diperkirakan < 1 detik (±250 ribu pembaruan) sehingga bisa dianimasikan perlahan. Fallback bila `VEC.sgns` belum ada: rekaman posisi titik per 1% dari skrip acuan, diberi label "rekaman".

### 7.5 `lab-proyeksi` — PCA vs t-SNE vs UMAP (2D, aset nyata)

- **Tujuan / yang harus disadari.** Jarak antarklaster dan ukuran klaster di t-SNE tidak bisa dibaca apa adanya. PCA jujur secara global tetapi kehilangan tetangga.
- **Data.** Subset kategori dari aset: EN 274 kata (negara 35, ibukota 29, hewan 30, makanan 28, warna 14, angka 14, bulan 12, profesi 67, kendaraan 14, tubuh 16, emosi 15) dan ID 241 kata dengan kategori yang sama. Vektor = aset PCA-100 int8, dinormalkan.
- **Algoritma.** PCA langsung (`VEC.pca`, 2 komponen). t-SNE langsung (`VEC.tsne(X, {perplexity, iters})`, ≤ 500 titik, metrik cosine). UMAP **praterhitung** (§7.0 langkah 7). Metrik per panel: kemurnian kNN-5 dan trustworthiness (k = 10), dihitung di JS.
- **Kontrol.** Slider perplexity (2–100, default 30). Tombol "jalankan ulang dengan seed lain". Iterasi (250–2.000). Klik satu kata → sorot kata yang sama di tiga panel, beserta 5 tetangga 100D-nya.
- **Visual.** Tiga panel berdampingan dengan warna kategori yang sama. Di bawah tiap panel: trust dan kemurnian. Tooltip: "jarak ini tidak sebanding dengan jarak asli" untuk t-SNE dan UMAP.
- **Vektor uji** (`[dijalankan]` dengan scikit-learn 1.10.0 dan umap-learn 0.6.1; sidecar `proyeksi`):
  1. EN PCA 2D: trustworthiness 0,867, kemurnian-5 0,679. Deterministik kecuali tanda, toleransi ±0,005.
  2. EN ruang 100D: kemurnian-5 0,909 (acuan atas).
  3. EN t-SNE sklearn perplexity 30: trust 0,981; perplexity 2: 0,943. Implementasi JS boleh berbeda koordinat; uji dengan syarat trust ≥ 0,95 untuk perplexity 30.
  4. EN UMAP praterhitung: trust 0,977.
  5. ID PCA: trust 0,834, kemurnian 0,559. t-SNE perplexity 30: trust 0,986, kemurnian 0,967.
- **Kasus tepi.** Perplexity ≥ jumlah titik → batasi slider ke N/3. t-SNE berhenti terlalu dini → tampilkan iterasi dan tombol "lanjutkan".

### 7.6 `lab-bias-embedding` — Bias di Ruang Vektor (2D, aset nyata)

- **Tujuan / yang harus disadari.** Embedding mewarisi pola dari teks tempat ia dilatih, dan angka bias bergantung pada cara mengukurnya.
- **Data.** Aset. Pasangan gender: EN 10, ID 9 (§2.12). Daftar profesi kurasi: EN 67, ID 49. Daftar kata "gender-definisional" yang diberi tanda khusus: actress, waitress, maid, aktris, pramugari, …
- **Algoritma.**
```
g = normalize(mean_i(E[m_i] - E[f_i]))        // pasangan aktif (bisa dicentang)
proj[w] = cos(E[w], g)
sumbu-x = proj; sumbu-y = cos(E[w], h) dengan h = arah pembanding (default: komponen
utama pertama profesi setelah g dibuang)   // hanya untuk menyebar titik
opsional "netralkan": E'[w] = normalize(E[w] - (E[w]·g) g) → tampilkan proj baru (≈0)
                       dan tetangga sebelum/sesudah (Gonen & Goldberg: bias tetap terlihat dari tetangga)
```
- **Kontrol.** Bahasa. Centang pasangan yang dipakai. Daftar profesi (bisa ditambah kata). Tombol "netralkan" (demonstrasi hard debiasing). Toggle "sembunyikan kata definisional".
- **Visual.** Strip horizontal −0,5 … +0,5 dengan label kata, warna dari biru ke jingga; kata definisional bergaris putus. Panel kanan: 10 tetangga kata terpilih sebelum/sesudah netralisasi. Kotak etika wajib (§2.12) dan kotak sumber.
- **Vektor uji** (aset, arah = rata-rata selisih semua pasangan; sidecar `bias_en`, `bias_id`):
  1. EN: nurse −0,3607; homemaker −0,3423; receptionist −0,3350; engineer 0,1856; captain 0,2929. Definisional: actress −0,4726.
  2. ID: perawat −0,1959; bidan −0,2196; insinyur 0,2665; sopir 0,1961; dokter −0,0084. Definisional: pramugari −0,2524.
  3. Varians yang dijelaskan komponen pertama selisih pasangan (aset 100D): EN 0,747, ID 0,396. Pada vektor 300d asli: EN 0,654, ID 0,327 (§2.12); jangan dicampur.
  4. WEAT 6 pada aset EN: d = 1,76. Pada GloVe 300d asli: 1,69.
- **Kasus tepi.** Pasangan yang hilang dari aset (semua ada untuk daftar di atas). Pengguna memasukkan nama orang atau kelompok sensitif lain → izinkan hanya daftar kurasi, untuk menghindari "uji" kelompok yang tidak terkendali.

### 7.7 `lab-polisemi` — Satu Vektor, Banyak Makna (2D, aset nyata)

- **Tujuan / yang harus disadari.** Satu vektor per kata tidak cukup; konteks harus ikut menentukan. Ada dua pola: makna dominan menelan makna minor, atau tetangga dari dua makna bercampur.
- **Data.** Daftar polisemi ID (27 kata) dan EN (23 kata) dari kategori `polisemi`. Untuk tiap kata disiapkan 2 "kata penanda makna" kurasi, misalnya tahu: {mengetahui, tempe}; bisa: {dapat, racun}; bulan: {minggu, matahari}; genting: {gawat, atap}; java: {sumatra, javascript}; mouse: {rat, keyboard}. Builder memastikan kata penanda ada di aset; bila tidak, pilih penanda lain dari daftar tetangga di sidecar `polisemi_*`.
- **Algoritma.** knn(w, 10). Proyeksi 2D lokal: sumbu-x = cos(·, penanda₁) − cos(·, penanda₂), sumbu-y = cos(·, w). Titik w dan tetangganya diplot; label pola "dominasi" bila ≥ 8 dari 10 tetangga lebih dekat ke satu penanda.
- **Kontrol.** Dropdown kata; bahasa; k (5–20).
- **Visual.** Plot 2D dengan dua kutub makna di kiri dan kanan. Daftar tetangga berwarna menurut kutub. Kartu "contoh kalimat" untuk tiap makna (ditulis builder; kalimat buatan sendiri).
- **Vektor uji** (aset, 5 tetangga teratas; sidecar `polisemi_id`, `polisemi_en`):
  1. tahu → tau, yakin, apa, siapa, pasti (dominasi "mengetahui").
  2. bisa → dapat, akan, harus, tidak, pun (dominasi modal).
  3. bulan → minggu, tahun, Juni, Juli, setahun (dominasi penanggalan).
  4. genting → darurat, Genting, genteng, terdesak, rapuh (campuran).
  5. java → yogyakarta, surabaya, sumatra, sulawesi, bandung, …, javascript (peringkat 7) (campuran, makna pulau dominan).
  6. mouse → mice, rabbit, cat, monkey, rat, rodent, cursor, frog, joystick (campuran).
- **Kasus tepi.** Huruf kapital: "Genting" (nama tempat, Genting Highlands) muncul sebagai tetangga "genting". Jelaskan sebagai efek kasus huruf di Common Crawl.

## 8. Spesifikasi gambar, diagram & storyboard video

Semua gambar adalah SVG buatan sendiri. Warna embedding mengikuti MEDIA-PLAN (cyan).

- **G1 One-hot vs vektor padat.**
  - Kiri: lima kata (kucing, anjing, nasi, roti, obligasi) sebagai kolom one-hot di grid 5 × V (V ditulis "… 50.000"). Di bawahnya, matriks cosine 5 × 5 yang diagonalnya 1 dan sisanya 0, dengan label "semua pasangan: cos = 0, jarak = √2".
  - Kanan: kata yang sama di bidang 2D padat. Label angka nyata dari aset: cos(cat, dog) = 0,80 dan cos(cat, bond) = 0,01 (EN); cos(kucing, anjing) = 0,76 dan cos(kucing, obligasi) = 0,13 (ID).
  - Panah tengah "× W (lookup table V × d)".
- **G2 Jendela konteks dan matriks co-occurrence.**
  - Kalimat T1 Bahasa Mini: "budi melihat kucing hitam itu di taman". Jendela L = 2 menyorot "kucing" dengan konteks melihat, budi (kiri) dan hitam, itu (kanan).
  - Panah dari setiap pasangan ke sel baris "kucing" di matriks kecil. Sel bertambah +1.
  - Animasi opsional: jendela bergeser satu kata.
  - Catatan kaki: "jendela tidak melintasi batas kalimat".
- **G3 Arsitektur CBOW dan skip-gram** (diadaptasi dari Mikolov dkk. 2013a, Gambar 1).
  - CBOW: 4 kata konteks → lookup tabel V (d) → rata-rata h → skor dengan tabel U → kata tengah.
  - Skip-gram: kata tengah → \(v_c\) → skor terhadap tiap kata konteks.
  - Label shape: (B, 2L, d) → (B, d) → (B, |W|) untuk softmax penuh, atau (B, 1 + k) untuk NS.
  - Kotak biaya: "softmax penuh O(|W|·d), NS O((k+1)·d)".
- **G4 Negative sampling.** Titik \(v_c\) di tengah, panah hijau ke \(u_o\) ("tarik"), dan k = 5 panah merah ke \(u_{n_i}\) ("tolak"). Angka dari contoh §2.5:
  - σ(skor positif) naik dari 0,4825 ke 0,5306;
  - σ(skor negatif) turun dari 0,5075 ke 0,4814 dan dari 0,4626 ke 0,4425;
  - loss turun dari 2,0580 ke 1,8747.
  - Rumus objective di bawahnya.
- **G5 Paralelogram analogi.** PCA lokal dari 8 vektor aset EN (`[dijalankan]`, 2 komponen menjelaskan 70,9%):
  - koordinat: man (0,504; −0,419), woman (0,533; 0,205), king (−0,568; −0,376), queen (−0,499; 0,305), prince (−0,541; −0,252), princess (−0,403; 0,401), boy (0,489; −0,145), girl (0,486; 0,282);
  - panah man→king dan woman→queen. Di 100D, cos(king − man, queen − woman) = 0,767 dan normanya 1,232 vs 1,183, jadi "kira-kira" sejajar, tidak persis;
  - panel kedua: contoh gagal cold − hot + tall (jawaban "short" di peringkat 97).
- **G6 PCA sebagai rotasi.** Lima titik contoh §2.10 dengan sumbu asli x, y.
  - Panah PC1 (0,6191; 0,7853) sepanjang ∝ √5,671 dan PC2 tegak lurus.
  - Panel kanan: titik setelah rotasi dengan batang varians 91,47% / 8,53%.
  - Panel bawah: scree plot nyata subset EN (3 komponen = 9,5%, 100 = 69,7%).
- **G7 Masalah crowding t-SNE.**
  - Kiri: satu titik dengan banyak tetangga berjarak sama di dimensi tinggi (misalnya simpleks), yang tidak muat di 2D.
  - Kanan: kurva ekor Gaussian \(e^{-d^2/2}\) vs Student-t \((1+d^2)^{-1}\). Nilai di d = 1, 2, 3: 0,607 / 0,135 / 0,011 vs 0,5 / 0,2 / 0,1. Pada d = 3 ekor t 9× lebih tebal.
  - Pesan: "titik yang agak jauh boleh ditaruh sangat jauh → klaster terpisah lega, jarak antarklaster tidak bermakna" (diadaptasi dari van der Maaten & Hinton 2008 §3.2).
- **G8 Garis waktu embedding** (tanggal dari §13):
  - 1954 Harris; 1957 Firth; 1990 LSA (Deerwester dkk.); 2003 NPLM (Bengio dkk., M08); 2008 t-SNE;
  - Jan 2013 word2vec (arXiv 1301.3781); Okt 2013 SGNS (arXiv 1310.4546); 2014 GloVe (EMNLP) dan shifted PMI (NeurIPS);
  - Jul 2016 fastText (arXiv; TACL 2017); 2016 bias embedding (Bolukbasi); 2017 WEAT (Science);
  - 2018 vektor 157 bahasa (LREC), ELMo (M08), UMAP;
  - 2019 → embedding kontekstual dan kalimat (M14, M28); 2025 GloVe 2024.
  - Dua pita: "statis: satu vektor per kata" dan "kontekstual: satu vektor per kemunculan".

**Storyboard `v-word2vec`** (75 detik; dibuat dari rekaman `sgns_live`, konfigurasi §7.4; teks layar berbahasa Indonesia; tanpa suara):

| # | Detik | Visual | Teks di layar | Data |
|---|---|---|---|---|
| 1 | 0–8 | 76 titik acak kecil di dekat (0, 0), berwarna kategori | "Setiap kata mulai sebagai titik acak." | inisialisasi seed 42 |
| 2 | 8–20 | satu kalimat Bahasa Mini berjalan; jendela menyorot kata tengah dan konteks | "Kata yang muncul berdekatan menjadi pasangan positif." | kalimat pertama korpus |
| 3 | 20–32 | panah hijau menarik pasangan positif; 5 panah merah mendorong kata acak | "Tarik yang benar, tolak 5 kata acak." | K = 5, noise count^0,75 |
| 4 | 32–50 | dipercepat 100×; titik mulai mengelompok; kurva loss turun di pojok | "Diulang ribuan kali, loss turun dari 4,16 ke 2,2." | kurva 5% |
| 5 | 50–62 | sorotan: angka + tambah/sama/dengan; tempat + di/ke; hewan/makanan/nama berhimpit | "Kelompok muncul tanpa ada yang memberi tahu artinya. 2 dimensi masih terlalu sempit." | koordinat akhir |
| 6 | 62–75 | potongan: K = 0 → semua titik searah, loss ≈ 0 | "Tanpa contoh negatif, model 'menang' tanpa belajar." | variasi K = 0 |

## 9. Kesalahan umum, miskonsepsi & tips debugging

**Miskonsepsi wajib dari spesifikasi:**
1. **"Setiap sumbu embedding punya arti."** Ruang bisa diputar dengan matriks ortogonal tanpa mengubah satu pun dot product. Sumbu PCA pun hanya arah varians, dan tandanya arbitrer. Yang bermakna adalah arah yang ditemukan dari data (misalnya arah gender), bukan sumbu ke-j (§2.10).
2. **"Jarak antarklaster di t-SNE menunjukkan seberapa berbeda maknanya."** Distill 2016: ukuran klaster dan jarak antarklaster bisa tidak bermakna dan berubah dengan perplexity. Pada pengukuran kita, t-SNE menang dalam ketetanggaan lokal (trust 0,98), bukan geometri global.
3. **"king − man + woman = queen selalu berhasil."** Analogi itu memang berhasil pada GloVe 6B, tetapi hanya karena "king" dikecualikan. Tanpa pengecualian, kata input menang pada 77,15% soal. Analogi juga gagal untuk antonim (short: peringkat 97), hari berikutnya (Jumat: peringkat 2), nama dua kata (Kuala: peringkat 36), dan relasi keluarga yang tidak konsisten (sister: peringkat 7).
4. **"Embedding menangkap makna sebenarnya."** Embedding menangkap statistik pemakaian. Buktinya: tahu goreng hilang dari tetangga "tahu"; profesi tersusun menurut stereotip gender; salah ketik "Indoensia" menjadi tetangga pertama "Indonesia" di Common Crawl.
5. **"LLM modern memakai word2vec."** LLM melatih tabel `nn.Embedding` sendiri bersama seluruh model (Qwen3-8B: 622 juta parameter embedding) lalu mengontekstualkan vektornya di setiap layer (M12–M13). word2vec hanya leluhur idenya.

**Miskonsepsi tambahan:**
6. "Cosine tinggi = sinonim." Antonim (hot/cold) sering bertetangga karena konteksnya sama.
7. "Akurasi analogi bisa dibandingkan antarpaper." Kosakata kandidat mengubah angka: 74% (30 ribu kandidat) vs 83% (6.000 kandidat) untuk vektor yang sama.
8. "Debiasing menyelesaikan bias." Proyeksi bisa dinolkan, tetapi pengelompokan tetap ada (Gonen & Goldberg 2019).
9. "fastText `.vec` bisa memberi vektor untuk kata baru." Tidak bisa. Kemampuan OOV butuh vektor n-gram di `.bin`.

**Tips debugging:**
- *Semua tetangga berisi kata sangat sering / cosine semua ±0,2.* Vektor belum dipusatkan (anisotropi). Kurangi rata-rata, atau pakai PCA.
- *PPMI berisi NaN/−inf.* `log(0)`. Isi sel nol dengan 0 sebelum `max`, dan cek pembagian nol saat menormalkan baris.
- *Peta SVD "melompat" saat slider diubah.* Tanda vektor singular arbitrer. Bakukan tanda.
- *gensim: kata hilang dari vocab.* Default `min_count=5`. *Hasil tidak sama antar-run.* Gunakan `workers=1`, `seed` tetap, dan PYTHONHASHSEED tetap. *Model ternyata CBOW.* Default `sg=0`.
- *Analogi lambat atau kehabisan memori.* Proses soal per batch. Evaluasi 1.500 soal × 100.000 kata × 5 matriks float32 menghabiskan ±3 GB dan memicu kegagalan di mesin ini.
- *Kata ID tidak ditemukan.* `cc.id.300` peka huruf besar ("Jakarta" vs "jakarta"). Cari semua varian huruf.
- *`nn.Embedding` error.* Indeks float → RuntimeError; indeks ≥ V → IndexError. Vektor pretrained tidak berubah saat dilatih → `from_pretrained(..., freeze=False)`.
- *UMAP lama sekali.* Impor pertama mengompilasi numba (147 detik di mesin ini). Praterhitung di Python, jangan di proses build halaman.
- *t-SNE error "perplexity must be less than n_samples".* Batasi slider.
- *SGNS loss ≈ 0 tetapi ruang tidak bermakna.* K = 0 atau noise salah (§7.4 vektor uji 6).

## 10. Bank soal kuis

1. Dua kata berbeda dinyatakan sebagai vektor one-hot berdimensi V = 50.000. Berapa cosine dan jarak Euclid keduanya?
   - (A) 0 dan 0 · (B) **0 dan √2 ≈ 1,414** · (C) 1 dan 0 · (D) 1/50.000 dan 1
   - Jawaban: 1. One-hot berbeda saling ortogonal (dot = 0), dan \(\lVert e_i - e_j\rVert = \sqrt{1^2+1^2}\). Semua pasangan sama jauh, sehingga tidak ada informasi kemiripan.
2. (Hitungan) Pada tabel 5×5 §2.3, X(kucing, mengejar) = 8, jumlah baris kucing 13, jumlah kolom mengejar 15, N = 76. Berapa PMI (log₂)?
   - (A) 0,53 · (B) 1,00 · (C) **1,64** · (D) 3,12
   - Jawaban: 2. PMI = log₂(8·76/(13·15)) = log₂(608/195) = log₂ 3,118 ≈ 1,64. Opsi D adalah rasio sebelum log.
3. (Hitungan) Berapa kali lebih murah satu pasangan negative sampling (k = 5) dibanding softmax penuh untuk V = 400.000, d = 300, dihitung dari perkalian-tambah logit?
   - (A) 80× · (B) 6.667× · (C) **66.667×** · (D) 400.000×
   - Jawaban: 2. Softmax penuh 400.000 × 300 = 120 juta MAC; NS (k + 1) × 300 = 1.800 MAC; rasio 66.667.
4. Gradien loss SGNS terhadap vektor konteks positif adalah \((\sigma(u_o^\top v_c)-1)\,v_c\). Apa efek satu langkah turun-gradien?
   - (A) \(u_o\) menjauh dari \(v_c\) · (B) **\(u_o\) bergerak ke arah \(v_c\), lebih kuat bila skor masih rendah** · (C) \(u_o\) tidak berubah · (D) \(u_o\) menjadi tegak lurus \(v_c\)
   - Jawaban: 1. Faktor \(\sigma - 1\) negatif, jadi \(-\eta\nabla = \eta(1-\sigma)v_c\) menarik \(u_o\) ke \(v_c\). Tarikannya mengecil saat σ → 1.
5. (Hitungan) Menurut Levy & Goldberg (2014), pada optimum SGNS dengan k = 5 negatif, berapa \(\vec w\cdot\vec c\) untuk pasangan dengan PMI = 2,0 nat?
   - (A) 2,0 · (B) **0,39** · (C) −1,61 · (D) 3,61
   - Jawaban: 1. \(x^\ast = \mathrm{PMI} - \ln k = 2{,}0 - \ln 5 = 2{,}0 - 1{,}609 = 0{,}39\).
6. (Hitungan) Dengan \(x_{\max} = 100\) dan α = 3/4, berapa bobot GloVe f(10) untuk pasangan yang muncul 10 kali?
   - (A) 0,10 · (B) **0,18** · (C) 0,56 · (D) 1,00
   - Jawaban: 1. f(10) = (10/100)^{0,75} = 0,1^{0,75} ≈ 0,178. Pasangan langka diberi bobot kecil tetapi tidak nol.
7. fastText `cc.id.300` memakai n-gram karakter panjang 5 dengan simbol batas `<` `>`. Berapa n-gram yang sama antara "membaca" dan "pembaca"?
   - (A) 0 · (B) 1 · (C) **3** · (D) 5
   - Jawaban: 2. N-gram "membaca": `<memb memba embac mbaca baca>`; "pembaca": `<pemb pemba embac mbaca baca>`. Yang sama: `embac`, `mbaca`, `baca>`.
8. Mengapa "doctor − man + woman" pada GloVe memberi "nurse" hanya bila kata input dikecualikan?
   - (A) karena "nurse" lebih dekat ke vektor target daripada "doctor" · (B) **karena "doctor" sendiri paling dekat ke vektor target, dan larangan mengembalikan input memaksa jawaban lain** · (C) karena 3CosMul dipakai · (D) karena GloVe dilatih tanpa kata "doctor"
   - Jawaban: 1. Tanpa pengecualian, top-1 adalah "doctor". Hasil "sensasional" itu dibentuk oleh aturan evaluasi (Nissim dkk. 2020).
9. (Hitungan) Data terpusat punya nilai singular 4,7628 dan 1,4547. Berapa varians yang dijelaskan komponen pertama?
   - (A) 76,6% · (B) 85,0% · (C) **91,5%** · (D) 95,2%
   - Jawaban: 2. 4,7628² / (4,7628² + 1,4547²) = 22,684 / 24,800 = 0,9147. Varians sebanding dengan kuadrat nilai singular, bukan nilai singularnya (opsi A).
10. Pada plot t-SNE, klaster "hewan" tampak dua kali lebih besar daripada klaster "warna" dan jauh dari "makanan". Kesimpulan yang sah?
    - (A) Kata hewan dua kali lebih beragam · (B) Hewan dan makanan sangat berbeda makna · (C) **Tidak ada kesimpulan sah dari ukuran dan jarak klaster; cek di ruang asli** · (D) Perplexity terlalu kecil
    - Jawaban: 2. t-SNE menyamakan kepadatan dan tidak menjaga jarak global (Distill 2016). Ketetanggaan lokal lebih bisa dipercaya.
11. Pada vektor `cc.id.300`, profesi "bidan" dan "perawat" condong ke arah perempuan walaupun bahasa Indonesia memakai "dia" yang netral. Penjelasan terbaik?
    - (A) Ada bug di pelatihan fastText · (B) **Vektor meringkas statistik pemakaian di teks web, termasuk asosiasi dengan kata seperti wanita/ibu/perempuan** · (C) Arah gender selalu muncul di dimensi pertama · (D) Kuantisasi int8 menambah bias
    - Jawaban: 1. Embedding mewarisi pola korpus; tidak butuh kata ganti bergender. Kuantisasi hampir tidak mengubah apa pun (tetangga 99,3% sama).
12. Tetangga terdekat "tahu" di `cc.id.300` semuanya bermakna "mengetahui" (tau, mengetahui, mengerti). Apa artinya?
    - (A) Vektornya rusak · (B) **Vektor statis kira-kira campuran berbobot frekuensi dari makna-maknanya, jadi makna dominan menenggelamkan makna minor** · (C) "tahu" (makanan) tidak ada di Common Crawl · (D) Jendela konteks terlalu kecil
    - Jawaban: 1. Satu vektor per bentuk kata (Arora dkk. 2018). Embedding kontekstual (M28) memberi vektor per kemunculan.

## 11. Latihan & rancangan kode pendamping

**Latihan.**
1. *PPMI dengan tangan dan mesin.* Hitung PMI tiga sel lain dari tabel 5×5. Jalankan `pmi_svd.py` dengan jendela 1 dan 4 lalu bandingkan tetangga "kucing". Jelaskan mengapa "mengeong" muncul di jendela lebar.
2. *Matikan negatif.* Di `word2vec_sgns_dari_nol.py` (mode numpy), set K = 0, jalankan 5 detik, lalu bandingkan loss dan tetangga dengan K = 5. Tulis dua kalimat tentang solusi trivial.
3. *Audit kecil vektor Indonesia.* Dengan `eksplorasi_vektor.py`, temukan tiga analogi Indonesia yang berhasil dan tiga yang gagal. Ukur proyeksi 10 profesi pilihan, lalu pisahkan kata definisional dari stereotip. Tulis paragraf "apa yang diukur dan apa yang tidak".

**Rancangan berkas `code/`** (modul tidak memiliki berkas `project/`; `project: []` di spesifikasi):

| Berkas | Tujuan | Antarmuka | Tingkat | Keluaran yang diharapkan |
|---|---|---|---|---|
| `code/pmi_svd.py` | co-occurrence → PPMI → SVD pada Bahasa Mini dan tabel 5×5 | `python pmi_svd.py --n 500 --seed 1 --window 2 [--alpha 0.75] [--map pca\|lsa]`; memakai `project/llm_mini/bahasa_mini.py` (Fase 0B) | `[dijalankan]` | angka persis §7.3: V = 76, 6.788 pasangan (L = 2), tetangga kucing = anjing, ayam, kambing, ikan; kemurnian peta 0,693 (pca) / 0,354 (lsa); tabel 5×5 dengan PMI(kucing, mengejar) = 1,6406 |
| `code/word2vec_sgns_dari_nol.py` | SGNS lengkap dalam dua mode: `--mode numpy` (loop persis §7.4, RNG mulberry32 dari `llm_mini/rng.py`) dan `--mode torch` (dua `nn.Embedding`, batch, SGD) | `--seconds 5` (batas keras ≤ 60 detik), `--dim`, `--window`, `--k`, `--lr`, `--epochs`, `--seed` | `[smoke]` | numpy: loss 3,34 (5%) → ±2,16 (akhir), kemurnian kNN-3 ±0,54; torch: loss 4,16 → ±1,9 dalam 5 detik, tetangga kucing = hewan lain |
| `code/eksplorasi_vektor.py` | tetangga, analogi (3CosAdd/3CosMul, dengan/tanpa pengecualian), proyeksi bias, polisemi | membaca aset `assets/models/wordvec-en.js` / `sa/wordvec-id.js` (parse wrapper JS + base64) sehingga data tidak diduplikasi; opsi `--full` memakai `gensim.downloader.load('glove-wiki-gigaword-100')` (134 MB; set `GENSIM_DATA_DIR` ke D:) | `[dijalankan]` | vektor uji §7.1, §7.2, §7.6, §7.7 (king → prince, queen, …; raja − pria + wanita → ratu) |
| `code/ekspor_projector.py` | ekspor TSV untuk Embedding Projector | `--lang en\|id --out runs/m07`; tulis `tensors.tsv`, `metadata.tsv` (kolom kata, kategori) via `SummaryWriter.add_embedding(..., metadata_header=["kata","kategori"])` + salinan TSV polos untuk projector.tensorflow.org | `[dijalankan]` | berkas `projector_config.pbtxt` + `00000/<tag>/{tensors,metadata}.tsv`; petunjuk `tensorboard --logdir runs` |

Skrip pembuat aset (`recipe.py` acuan) **bukan** berkas `code/` pembaca. Builder menjalankannya sekali, lalu menyimpan NOTICE.

## 12. Video YouTube terverifikasi

Semua lolos `tools/yt-verify.mjs` pada 2026-12-24 (oEmbed 200, playability OK). Transkrip tidak terbaca ("caption fetch returned empty"), jadi bukti diambil dari judul, deskripsi, dan chapter.

| ID | Judul persis | Kanal | Durasi | Tanggal | Bahasa | Bagian | Alasan cocok | Bukti |
|---|---|---|---|---|---|---|---|---|
| viZrOnJclY0 | Word Embedding and Word2Vec, Clearly Explained!!! | StatQuest with Josh Starmer | 16:11 | 2023-03-12 | Inggris | `s-word2vec` | penjelasan visual pelan dari NN kecil ke word2vec dan negative sampling | chapter 4:25 "Building a Neural Network to do Word Embedding", 11:44 "word2vec", 13:36 "Speeding up training with Negative Sampling" |
| rmVRLeJRkl4 | Stanford CS224N: NLP with Deep Learning \| Winter 2021 \| Lecture 1 - Intro & Word Vectors | Stanford Online | 1:24:27 | 2021-10-28 | Inggris | `s-distribusional`, `s-word2vec` | Manning menurunkan objective dan gradien word2vec | deskripsi: "Word2vec objective function gradients (25 min)"; chapter 20:27 "Distributional Semantics", 27:31 "Word tovec", 41:10 "Gradient" |
| wjZofJX0v4M | Transformers, the tech behind LLMs \| Deep Learning Chapter 5 | 3Blue1Brown | 27:14 | 2024-04-01 | Inggris | `s-geometri`, `s-batas-statis` | arah sebagai makna, embedding di dalam LLM (jembatan M12) | chapter 12:27 "Word embeddings", 18:25 "Embeddings beyond words" |
| gQddtTdmG_8 | Vectoring Words (Word Embeddings) - Computerphile | Computerphile | 16:56 | 2019-10-23 | Inggris | `s-one-hot`, `s-geometri` | pengantar populer one-hot vs vektor dan aritmetika kata | judul dan deskripsi |
| NEaUSP4YerM | StatQuest: t-SNE, Clearly Explained | StatQuest with Josh Starmer | 11:47 | 2017-09-18 | Inggris | `s-visualisasi` | langkah t-SNE dan alasan distribusi t | chapter 4:12 "Determine high-dimensional similarities", 11:05 "Why the t-distribution is used" |
| eN0wFzBA4Sc | UMAP Dimension Reduction, Main Ideas!!! | StatQuest with Josh Starmer | 18:51 | 2022-03-07 | Inggris | `s-visualisasi` | gagasan UMAP dan perbandingan dengan t-SNE | chapter 15:49 "UMAP vs t-SNE" |

Lolos verifikasi tetapi tidak dipilih:
- `FgakZw6K1QQ` (StatQuest PCA, 21:57) dan `ERibwqs9p38` (CS224N 2017 Lecture 2, 1:18:17) boleh menjadi cadangan;
- `gqaHkPEZAew` (CS224N 2021 Lecture 2) berstatus **embeddable: false**, jadi hanya bisa ditautkan.

Belum ditemukan video teknis berbahasa Indonesia yang lolos; ini sejalan dengan catatan MEDIA-PLAN.

## 13. Referensi

**Paper inti** (tanda [dicek] = sumber dibuka pada 2026-12-24):
- Harris, Z. S. (1954). Distributional Structure. *WORD* 10(2–3):146–162. https://doi.org/10.1080/00437956.1954.11659520 [dicek, Crossref]
- Firth, J. R. (1957). A synopsis of linguistic theory 1930–1955. *Studies in Linguistic Analysis*. Tidak dibuka; kutipan via SLP3.
- Deerwester, S., Dumais, S., Furnas, G., Landauer, T., Harshman, R. (1990). Indexing by Latent Semantic Analysis. *JASIS* 41(6):391–407, DOI `10.1002/(SICI)1097-4571(199009)41:6<391::AID-ASI1>3.0.CO;2-9` [dicek, Crossref, verifikator]
- Mikolov, T., Chen, K., Corrado, G., Dean, J. (2013a). Efficient Estimation of Word Representations in Vector Space. arXiv 1301.3781 (v1 16 Jan 2013, v3 7 Sep 2013). https://arxiv.org/abs/1301.3781 [dicek]
- Mikolov, T., Sutskever, I., Chen, K., Corrado, G., Dean, J. (2013b). Distributed Representations of Words and Phrases and their Compositionality. NeurIPS 2013. https://arxiv.org/abs/1310.4546 [dicek, ar5iv]
- Pennington, J., Socher, R., Manning, C. D. (2014). GloVe: Global Vectors for Word Representation. EMNLP 2014. https://aclanthology.org/D14-1162.pdf [dicek]
- Levy, O., Goldberg, Y. (2014). Neural Word Embedding as Implicit Matrix Factorization. NeurIPS 2014. https://proceedings.neurips.cc/paper_files/paper/2014/hash/b78666971ceae55a8e87efb7cbfd9ad4-Abstract.html [dicek]
- Levy, O., Goldberg, Y. (2014). Linguistic Regularities in Sparse and Explicit Word Representations. CoNLL 2014, hlm. 171–180. https://aclanthology.org/W14-1618.pdf [dicek]
- Levy, O., Goldberg, Y., Dagan, I. (2015). Improving Distributional Similarity with Lessons Learned from Word Embeddings. TACL 3. https://aclanthology.org/Q15-1016/ [dicek, abstrak; isi PDF dicek verifikator untuk α = 0,75 dan bobot nilai singular p]
- Goldberg, Y., Levy, O. (2014). word2vec Explained. https://arxiv.org/abs/1402.3722 [dicek, abstrak]
- Bojanowski, P., Grave, E., Joulin, A., Mikolov, T. (2017). Enriching Word Vectors with Subword Information. TACL. https://arxiv.org/abs/1607.04606 [dicek, ar5iv]
- Grave, E., Bojanowski, P., Gupta, P., Joulin, A., Mikolov, T. (2018). Learning Word Vectors for 157 Languages. LREC 2018. https://arxiv.org/abs/1802.06893 [dicek, ar5iv]
- Bolukbasi, T., Chang, K.-W., Zou, J., Saligrama, V., Kalai, A. (2016). Man is to Computer Programmer as Woman is to Homemaker? Debiasing Word Embeddings. NeurIPS 2016. https://arxiv.org/abs/1607.06520 [dicek, abstrak]
- Caliskan, A., Bryson, J. J., Narayanan, A. (2017). Semantics derived automatically from language corpora contain human-like biases. *Science* 356(6334):183–186 (14 Apr 2017), DOI 10.1126/science.aal4230. https://arxiv.org/abs/1608.07187 [dicek, abstrak; volume dan halaman dicek Crossref oleh verifikator]
- Gonen, H., Goldberg, Y. (2019). Lipstick on a Pig. NAACL 2019. https://arxiv.org/abs/1903.03862 [dicek, abstrak]
- Nissim, M., van Noord, R., van der Goot, R. (2020). Fair is Better than Sensational: Man is to Doctor as Woman is to Doctor. *Computational Linguistics* 46(2):487–497, DOI 10.1162/coli_a_00379. https://arxiv.org/abs/1905.09866 [dicek, abstrak; volume dan halaman dicek Crossref oleh verifikator]
- Linzen, T. (2016). Issues in evaluating semantic spaces using word analogies. https://arxiv.org/abs/1606.07736 [dicek, abstrak]
- Arora, S., Li, Y., Liang, Y., Ma, T., Risteski, A. (2018). Linear Algebraic Structure of Word Senses, with Applications to Polysemy. TACL. https://arxiv.org/abs/1601.03764 [dicek, abstrak]
- Mu, J., Viswanath, P. (2018). All-but-the-Top. ICLR 2018. https://arxiv.org/abs/1702.01417 [dicek, abstrak]
- Radovanović, M., Nanopoulos, A., Ivanović, M. (2010). Hubs in Space. JMLR 11(86):2487–2531. https://jmlr.org/papers/v11/radovanovic10a.html [dicek]
- van der Maaten, L., Hinton, G. (2008). Visualizing Data using t-SNE. JMLR 9(86):2579–2605. https://jmlr.org/papers/v9/vandermaaten08a.html [dicek]
- McInnes, L., Healy, J., Melville, J. (2018). UMAP. https://arxiv.org/abs/1802.03426 [dicek, abstrak]
- Wattenberg, M., Viégas, F., Johnson, I. (2016). How to Use t-SNE Effectively. *Distill*. https://distill.pub/2016/misread-tsne/ [dicek]
- Smilkov, D. dkk. (2016). Embedding Projector. https://arxiv.org/abs/1611.05469 [dicek, abstrak]
- Carlson, R., Bauer, J., Manning, C. D. (2025). A New Pair of GloVes. https://arxiv.org/abs/2507.18103 [dicek, abstrak]

**Buku dan dokumentasi:**
- Jurafsky & Martin, SLP3, rilis 19 Agustus 2026, bab 5 "Embeddings". https://web.stanford.edu/~jurafsky/slp3/ [dicek]
- GloVe: https://github.com/stanfordnlp/GloVe [dicek README] · https://nlp.stanford.edu/projects/glove/ (gagal diambil saat riset)
- fastText crawl vectors: https://fasttext.cc/docs/en/crawl-vectors.html [dicek] · kode `dictionary.cc`: https://github.com/facebookresearch/fastText [dicek]
- gensim-data `list.json`: https://raw.githubusercontent.com/RaRe-Technologies/gensim-data/master/list.json [dicek]
- Model2Vec: https://github.com/MinishLab/model2vec [dicek README]
- Dokumentasi fungsi: lihat URL di setiap kartu §4.8 [dicek, HTTP 200]; Embedding Projector https://projector.tensorflow.org/ [dicek]

**Cara membaca 4 paper terpenting:**
- *Mikolov dkk. 2013b.* Baca §2.2 (persamaan 4: objective NEG) dan §2.3 (persamaan 5: subsampling) dengan teliti, lalu Tabel 1. Lewati §4 (frasa) pada bacaan pertama. Perhatikan kalimat "we discard the input words from the search". Seluruh paper bisa dibaca dalam 30 menit.
- *Pennington dkk. 2014.* Mulai dari Tabel 1 (rasio ice/steam). Ikuti persamaan 1–8 sebagai satu cerita: dari rasio ke least squares berbobot. Lalu baca §4.2 untuk resep pelatihan. Bagian kompleksitas (§3.2) boleh dilewati.
- *Levy & Goldberg 2014 (NeurIPS).* Inti paper ada di §3.1: turunkan sendiri \(x^\ast = \mathrm{PMI} - \log k\) dengan pensil (§2.6 catatan ini). Bagian eksperimen menunjukkan SPPMI kompetitif.
- *Wattenberg dkk. 2016 (Distill).* Mainkan semua demo interaktifnya sebelum membuat `lab-proyeksi`. Setiap judul subbagian adalah satu jebakan yang wajib disebut di halaman.

## 14. Glosarium modul

- **Embedding**: pemetaan token atau kata ke vektor bilangan riil berdimensi tetap yang dipelajari dari data, sehingga kemiripan pemakaian menjadi kedekatan geometris.
- **One-hot**: vektor berdimensi V dengan tepat satu entri 1; semua kata saling ortogonal dan sama jauh.
- **Lookup table**: matriks \(W \in \mathbb{R}^{V\times d}\) yang barisnya diambil dengan indeks token. Setara dengan one-hot × W; diimplementasikan sebagai `nn.Embedding`.
- **Distributional hypothesis**: kata dengan distribusi konteks serupa cenderung bermakna serupa (Harris 1954; Firth 1957).
- **Co-occurrence matrix**: matriks hitungan berapa kali kata w muncul dalam jendela konteks kata c.
- **PMI**: pointwise mutual information, \(\log P(w,c)/(P(w)P(c))\). Positif bila pasangan muncul lebih sering daripada kebetulan.
- **LSA**: latent semantic analysis; embedding dari SVD terpotong matriks hitungan, aslinya term–document (Deerwester dkk. 1990).
- **word2vec**: keluarga model dangkal (CBOW, skip-gram) dan perangkat lunaknya untuk mempelajari vektor kata dari prediksi konteks (Mikolov dkk. 2013).
- **Skip-gram**: arsitektur word2vec yang memprediksi setiap kata konteks dari kata tengah.
- **CBOW**: continuous bag-of-words; arsitektur word2vec yang memprediksi kata tengah dari rata-rata vektor konteks.
- **Negative sampling**: pengganti softmax penuh. Pasangan nyata dibedakan dari k pasangan noise dengan klasifikasi logistik; biaya O(k) per pasangan.
- **GloVe**: Global Vectors; embedding dari least squares berbobot atas log hitungan co-occurrence (Pennington dkk. 2014).
- **fastText**: model dan library Facebook AI yang menjumlahkan vektor n-gram karakter (di-hash) sehingga kata berimbuhan dan kata baru mendapat vektor.
- **Analogi vektor**: penyelesaian "a : b :: c : ?" dengan mencari kata terdekat ke b − a + c (3CosAdd) atau varian multiplikatif (3CosMul), dengan kata input dikecualikan.
- **PCA**: principal component analysis; rotasi ke arah varians terbesar, dihitung sebagai SVD dari data terpusat.
- **t-SNE**: t-distributed stochastic neighbor embedding; proyeksi nonlinier yang menjaga ketetanggaan lokal dengan meminimalkan KL antara kemiripan asli dan kemiripan Student-t di 2D.
- **UMAP**: uniform manifold approximation and projection; proyeksi berbasis graf kNN fuzzy, biasanya lebih cepat dari t-SNE.
- **Anisotropi**: vektor menumpuk di kerucut sempit (berbagi arah rata-rata besar), sehingga cosine pasangan acak jauh dari nol.
- **Hubness**: gejala dimensi tinggi ketika sedikit titik menjadi tetangga terdekat bagi banyak titik lain.
- **Polisemi**: satu bentuk kata dengan beberapa makna (tahu, bisa, bulan, genting).
- **Embedding statis**: satu vektor tetap per bentuk kata, apa pun kalimatnya; lawan dari embedding kontekstual.

Istilah tambahan (tidak dimiliki modul lain):
- **PPMI**: PMI positif, \(\max(\mathrm{PMI}, 0)\).
- **SGNS**: skip-gram with negative sampling.
- **Shifted PMI**: PMI − log k, matriks yang secara implisit difaktorkan SGNS (Levy & Goldberg 2014).
- **3CosAdd / 3CosMul**: dua aturan pemilihan jawaban analogi (§2.9).
- **WEAT**: Word Embedding Association Test, ukuran efek asosiasi dua himpunan target dengan dua himpunan atribut (Caliskan dkk. 2017).
- **Trustworthiness**: skor 0–1 seberapa banyak tetangga di proyeksi juga tetangga di ruang asli.
- **Crowding problem**: ketidakmampuan ruang 2D menampung banyak tetangga yang berjarak sama di dimensi tinggi; alasan t-SNE memakai distribusi t.

## 15. Catatan ketidakpastian & koreksi

**Belum terverifikasi atau sebagian:**
- Teks asli Firth 1957 tidak dibuka; kutipan "You shall know a word by the company it keeps" mengikuti sumber sekunder (SLP3).
- Angka efek WEAT di paper Caliskan (GloVe Common Crawl 840B) tidak dibuka; kursus memakai pengukuran sendiri (d = 1,69 di GloVe 6B).
- Jumlah bucket model `cc.id.300.bin` dan ukuran berkas `.bin` belum dicek. Pramuka S4 menyebut `model.bin` 7,24 GB di mirror Hugging Face.
- Inisialisasi kode C word2vec asli (±0,5/d, syn1neg nol) tidak dibuka. Yang dicek adalah implementasi gensim 4.4.0.
- Kapan `n_iter` TSNE dihapus (diganti `max_iter`) tidak dicek di changelog; yang pasti, di 1.10.0 `n_iter` → TypeError.
- Kesamaan isi mirror gensim-data dengan berkas resmi GloVe hanya dicek untuk 3.046 baris awal. Seluruh analisis R07 memakai mirror gensim-data; resep menyarankan zip Hugging Face resmi untuk aset.
- Tampilan TensorBoard Projector dengan path campuran di Windows belum diuji di UI.
- Kecepatan JS `lab-word2vec-live` (< 1 detik) adalah perkiraan, bukan pengukuran.
- Situs nlp.stanford.edu/projects/glove gagal diambil (fetch failed); lisensi PDDL dicek di README GitHub resmi.

**Koreksi terhadap spesifikasi dan pramuka:**
1. **Polisemi** (spesifikasi `lab-polisemi`: "tetangga-tetangganya yang bercampur"). Untuk "bisa", "tahu", "bulan" yang disebut di Outline, tetangga di `cc.id.300` **tidak bercampur**: makna minor hilang dari 10 besar. Campuran nyata ada pada genting, paku, bandar, salak, java, mouse. Lab sebaiknya mengajarkan dua pola.
2. **fastText n-gram.** Spesifikasi dan Tujuan 4 menyiratkan n-gram 3–6 (paper 2017), padahal vektor `cc.id.300` memakai n-gram panjang 5 saja (halaman crawl-vectors).
3. **Sumber unduhan GloVe.** Tautan utama README kini Hugging Face `stanfordnlp/glove`; server Stanford hanya mirror dan sangat lambat dari mesin ini (±10 KB/detik). Zip kedua sumber berbeda 140 byte, jadi offset entri tidak boleh di-hardcode.
4. **Dimensi aset.** Spesifikasi menulis "dimensi yang cukup untuk analogi" tanpa angka. Diukur: 100 dimensi (PCA) + int8 = 77–78% pada subset, setara GloVe 100d resmi. 64 dimensi turun ke 71%, 32 dimensi ke 54%.
5. **Subset harus memuat tetangga kata demo.** Tanpa penutupan tetangga, "java" di aset kehilangan makna pulau, dan "programmer − man + woman" memberi "homemaker" di peringkat 1, padahal di 100 ribu kata peringkat 10. Ini dampak nyata dari "cara memilih subset" (deliverable 3).
6. **Lab 3D.** Spesifikasi tidak menyebut berapa varians yang tersisa: PCA-3D hanya 9,5% (EN) / 15,9% (ID). Peringatan ini wajib di halaman.
7. **Peta 2D `lab-pmi-svd`.** "PPMI → SVD → peta 2D" polos memberi peta buruk untuk jendela ≥ 2 (kemurnian 0,35). PCA dari baris PPMI yang dinormalkan jauh lebih baik (0,69).
8. **UMAP.** Tidak tersedia di `VEC` (FOUNDATION-SPEC §3.2), dan `import umap` makan 147 detik pada impor pertama. Koordinat UMAP harus praterhitung di aset.
9. **Pramuka S4:** angka ukuran `cc.id.300.vec.gz` (1.227.018.698 byte) dan lisensi (CC BY-SA 3.0; GloVe PDDL) **cocok** dengan sumber resmi. Klaim S4 "fse/glove-wiki-gigaword-50 = 80 MB .npy" tidak dipakai dan tidak dicek.
10. **FACTS** tidak memuat butir yang bertentangan dengan temuan R07.

### Log verifikasi (24 December 2026)

Verifikator independen (agent kedua). Cek dijalankan di venv kursus (Python 3.12.10, torch 2.16.0, numpy 2.5.5, scikit-learn 1.10.0, gensim 4.4.0, umap-learn 0.6.1, tensorboard 2.22.0); skrip ada di `.work/scratch/verifikasi-M07/`.

| # | Klaim | Verdict | Sumber | Perubahan |
|---|---|---|---|---|
| 1 | Versi paket venv: torch 2.16.0, numpy 2.5.5, scikit-learn 1.10.0, gensim 4.4.0, umap-learn 0.6.1, tensorboard 2.22.0 | benar | `importlib.metadata` | — |
| 2 | Signature `nn.Embedding` dan `from_pretrained` (freeze=True → `requires_grad` False), init `normal_`, std 0,9996, pesan error indeks float dan indeks ≥ V | benar | `inspect.signature` + dijalankan | — |
| 3 | Signature dan default `Word2Vec` (sg=0, min_count=5, sample=1e-3, `shrink_windows` "New in 4.1", docstring "useful range is (0, 1e-5)", rumus subsampling kode C) | benar | introspeksi + source gensim 4.4.0 | — |
| 4 | Signature `most_similar`, `most_similar_cosmul`, `evaluate_word_analogies`, `downloader.load` (URL unduhan, `~/gensim-data`); `questions-words.txt` 19.544 soal, 14 bagian | benar | introspeksi | — |
| 5 | Signature `PCA`, `TSNE` (`max_iter`; `n_iter` → TypeError), `numpy.linalg.svd` (SVDResult), `add_embedding` | benar | introspeksi | — |
| 6 | `umap.UMAP` 0.6.1: default (`init='auto'`, `n_jobs=-1`, `min_dist=0.1`, …) dan argumen baru (`compatibility_layout`, `optimizer`, `nearest_neighbor_backend`, `recursive_coarsening_ratio`, `init_rescale`, `umato`) | benar; jumlah argumen 55, bukan "±60" | introspeksi | jumlah argumen dikoreksi (§4.8) |
| 7 | Tanggal PyPI: gensim 4.4.0 2025-10-18 (LGPL-2.1-only); scikit-learn 1.10.0 2026-12-09 (Python ≥ 3.12); umap-learn 0.6.0 2026-11-10 dan 0.6.1 2026-12-18 (BSD); Model2Vec 0.13.0 2026-12-12 (MIT) | benar | pypi.org/pypi/<paket>/json | — |
| 8 | README Model2Vec: "up to 30,000 times faster than transformer-based embeddings on a CPU" | benar (klaim pengembang) | README cabang main MinishLab/model2vec | — |
| 9 | GloVe 2024 (arXiv 2507.18103, 24 Jul 2025, Carlson, Bauer, Manning): 11,9B token, kosakata 1,2 juta, Dolma 220B token, unduhan 100d 560 MB, PDDL | benar; nama korpus di README "2024 Wikipedia + Gigaword 5" | abstrak arXiv + README github.com/stanfordnlp/GloVe | label korpus diperbaiki (§6) |
| 10 | Mikolov 2013a: 8.869 + 10.675 soal; kandidat 30k; Tabel 4 CBOW 300d 15,5/53,1 dan skip-gram 50,0/55,9 (783 juta kata, kosakata penuh); CBOW ±1 hari, skip-gram ±3 hari di satu CPU | benar. Kondisi "3 epoch" berasal dari Tabel 5, yang terpotong saat dibaca; tidak diubah | ar5iv 1301.3781 | — |
| 11 | Mikolov 2013b: k 5–20 / 2–5; "we discard the input words from the search"; 1 miliar kata, kosakata 692K; Tabel 1 NEG-5 38 menit/59%, NEG-15 97 menit/61%, HS-Huffman 47%, dengan subsampling NEG-5 14 menit/60% dan NEG-15 36 menit/61% | benar | ar5iv 1310.4546 | — |
| 12 | GloVe: x_max = 100, α = 3/4, AdaGrad lr 0,05, 50/100 iterasi, jendela 10 + 10, Wikipedia 2014 1,6B + Gigaword 5 4,3B token, 75–95% entri X nol, catatan kaki "3COSMUL performed worse than cosine similarity in almost all of our experiments" | benar | PDF ACL D14-1162 | — |
| 13 | Levy, Goldberg & Dagan 2015: penghalus α = 0,75; p ∈ {0, ½, 1}; varian simetris lebih baik secara empiris | benar | PDF ACL Q15-1016 | status "hanya abstrak" dicabut (§2.3, §13, §15) |
| 14 | fastText `cc.*.300`: CBOW + bobot posisi, 300d, n-gram 5, jendela 5, 10 negatif, tokenizer Europarl, CC BY-SA 3.0; dump Wikipedia 11 Sep 2017; 10 epoch (default library 5) | benar | fasttext.cc crawl-vectors + arXiv 1802.06893 (HTML) | — |
| 15 | `cc.id.300.vec.gz` 1.227.018.698 byte, Last-Modified 18 Jan 2019 | benar | HTTP HEAD | — |
| 16 | gensim-data `list.json`: glove-wiki-gigaword-300 394.362.229 byte, -100 134.300.434 byte (PDDL); word2vec-google-news-300 1.743.563.840 byte, lisensi "not found"; fasttext-wiki-news-subwords-300 CC BY-SA 3.0 | benar | raw list.json | — |
| 17 | Bibliografi: Deerwester 1990 JASIS 41(6):391–407; Caliskan 2017 Science 356(6334):183–186; Harris 1954 WORD 10(2–3):146–162; Nissim 2020 CL 46(2):487–497 | benar | Crossref API | ditandai [dicek] di §13; dua butir §15 dihapus |
| 18 | SLP3 rilis 19 Agustus 2026; bab 5 "Embeddings" | benar | web.stanford.edu/~jurafsky/slp3 | — |
| 19 | Contoh PMI/PPMI 5×5, nilai singular, energi 72,1% / 98,2%, koordinat k = 2, tabel cosine, penghalus α | benar | dijalankan ulang (numpy) | — |
| 20 | Satu langkah SGNS (loss 2,057976 → 1,874746, gradien, skor sesudah langkah) | benar, kecuali pembulatan digit ke-6: s₁ = 0,507499; ∇v_c[3] = 0,024463; v_c'[1] = 0,355995; u_o'[1] = 0,351749 | dijalankan ulang; cocok dengan sidecar `sgns_step` | 4 angka diperbaiki; definisi galat relatif ditulis (§2.5) |
| 21 | PCA mainan (nilai eigen 5,671 / 0,529, EVR 91,47%, PC1, skor titik pertama) | benar | dijalankan ulang + sklearn | — |
| 22 | Hash fastText: bucket "membaca", "pembaca", "dibaca"; FNV-1a("abc") = 440920331; 22 n-gram (3–6) dengan 14 bersama; cocok dengan `ft_ngram_hashes` | benar | dijalankan ulang | — |
| 23 | Aritmetika: tabel biaya softmax vs NS, Qwen3-8B 622.329.856, GPT-2 38.597.376, bobot f(x) GloVe, nilai G7, ln 5, 6 ln 2, 5 ln 2 | benar | dijalankan ulang | — |
| 24 | Vektor uji aset final dari `subset_*_X300.npy` peneliti: EVR 3D 9,50% / 15,86%, 100D 69,72% / 69,36%; pca3, s, q king/queen/jakarta/raja/kucing; bias EN/ID; tetangga king/frog/kucing/raja; analogi king dan raja | benar, kecuali skala kucing 0,0016078 (bukan 0,0016080; sidecar 0,00160776) | dijalankan ulang | skala kucing diperbaiki (§7.0) |
| 25 | Varians komponen pertama arah gender: 65,4% / 32,7% (§2.12) vs 0,747 / 0,396 (§7.6) | keduanya benar, tetapi representasinya berbeda (300d asli vs aset 100D) dan sebelumnya tidak diberi label | sidecar `bias_en`, `bias_id` | label ditambahkan di §2.12 dan §7.6 |
| 26 | 9 ID video (6 terpilih + 3 cadangan): judul, kanal, durasi, tanggal, chapter; `gqaHkPEZAew` embeddable false | benar | `tools/yt-verify.mjs` | — |
| 27 | Implementasi Bahasa Mini yang dipakai R07 untuk `lab-pmi-svd` dan `lab-word2vec-live` | identik byte demi byte dengan acuan resmi v1 (R03) | `diff` dengan `.work/scratch/riset-M03/bm/bahasa_mini_ref.py` | — |

Tidak dicek ulang oleh verifikator, dan dibiarkan seperti ditulis peneliti: pengukuran yang butuh memuat ulang vektor penuh 100 ribu kata (77,15% top-1 = kata input; 74,05% / 75,30% pada top-30K; WEAT d = 1,69; hubness; trustworthiness; tetangga polisemi `cc.id.300`). Angka-angka ini konsisten dengan sidecar. Koordinat UMAP praterhitung belum ada di sidecar; koordinat itu dibuat oleh langkah 7 `recipe.py` saat aset dibangun.

### Fakta lintas modul
- GloVe 6B 300d (Wikipedia 2014 + Gigaword 5): 400.000 kata huruf kecil; vektor PDDL; zip resmi 862.182.613 byte (Stanford) / 862.182.753 byte (Hugging Face `stanfordnlp/glove`, tautan utama README); entri 300d 1.037.962.819 byte tak terkompresi — README github.com/stanfordnlp/GloVe + header HTTP, 2026-12-24
- GloVe: f(x) = (x/x_max)^α dengan x_max = 100, α = 3/4; AdaGrad lr 0,05; jendela 10 + 10 berbobot 1/d; keluaran W + W̃; analogi 300d 6B 71,7% (sem 77,4 / sin 67,0) — Pennington dkk. 2014 (ACL D14-1162), 2026-12-24
- fastText `cc.id.300`: CBOW + bobot posisi, d = 300, n-gram karakter panjang 5, jendela 5, 10 negatif; CC BY-SA 3.0; `cc.id.300.vec.gz` 1.227.018.698 byte, 2.000.000 kata, peka huruf besar — fasttext.cc crawl-vectors + header berkas, 2026-12-24
- fastText (paper): n-gram 3–6, hashing FNV-1a ke K = 2·10⁶ bucket; kode `Dictionary::hash` mencast byte ke int8_t (byte ≥ 0x80 diperluas tanda) — arXiv 1607.04606 + src/dictionary.cc, 2026-12-24
- word2vec 2013b: noise U(w)^{3/4}; k 5–20 (data kecil), 2–5 (besar); subsampling P(buang) = 1 − √(t/f), t ≈ 10⁻⁵; "we discard the input words from the search" — arXiv 1310.4546, 2026-12-24
- Uji analogi Google: 19.544 soal (8.869 semantik + 10.675 sintaksis); skip-gram 300d 783 juta kata 53,3% total — arXiv 1301.3781 v3 Tabel 4, 2026-12-24
- GloVe 6B 300d, 30.000 kata tersering (14.877 soal tercakup): 3CosAdd 74,05%, 3CosMul 75,30%; tanpa pengecualian kata input, top-1 = kata input pada 77,15% soal — dijalankan R07, 2026-12-24 [mesin]
- Vektor kata int8 per vektor hampir tanpa kehilangan (99,3% tetangga top-10 sama); reduksi PCA 300 → 100 menurunkan akurasi analogi subset dari 83,7% ke 78,0% — dijalankan R07, 2026-12-24 [mesin]
- Rata-rata cosine pasangan kata acak: GloVe 6B 0,11, cc.id.300 0,20; ±0,001 / 0,011 setelah dipusatkan (anisotropi) — dijalankan R07, 2026-12-24 [mesin]
- PCA 3D hanya menyimpan 9,5% varians (subset GloVe 6.000 kata) dan 15,9% (cc.id.300) — dijalankan R07, 2026-12-24 [mesin]
- gensim 4.4.0 (PyPI 2025-10-18, LGPL-2.1-only): `Word2Vec` default sg = 0 (CBOW), min_count = 5, sample = 1e-3, negative = 5, ns_exponent = 0,75, alpha 0,025, epochs 5; `most_similar` membuang kata input; `questions-words.txt` ikut terpasang — introspeksi venv, 2026-12-24 [mesin]
- umap-learn 0.6.1 (PyPI 2026-12-18): `import umap` pertama 146,9 detik (kompilasi numba), berikutnya ±8 detik; `FutureWarning` bila `compatibility_layout` tidak diset; `random_state` memaksa n_jobs = 1 — dijalankan, 2026-12-24 [mesin]
- scikit-learn 1.10.0: `TSNE(..., max_iter=1000, ...)`; argumen `n_iter` → TypeError — introspeksi, 2026-12-24 [mesin]
- torch 2.16.0: `nn.Embedding` init N(0, 1); `from_pretrained(..., freeze=True)` default membekukan bobot; indeks float → RuntimeError, indeks ≥ V → IndexError — introspeksi + dijalankan, 2026-12-24 [mesin]
- `SummaryWriter.add_embedding` (torch 2.16.0 + tensorboard 2.22.0) menulis `projector_config.pbtxt` dan `00000/<tag>/{tensors,metadata}.tsv` — dijalankan, 2026-12-24 [mesin]
- SLP3 rilis 19 Agustus 2026: bab 5 "Embeddings" — web.stanford.edu/~jurafsky/slp3, 2026-12-24
- GloVe 2024 (Carlson, Bauer, Manning; arXiv 2507.18103): Wikipedia + Gigaword 11,9B token dan Dolma 220B token, kosakata 1,2 juta, PDDL — README + abstrak arXiv, 2026-12-24
- Unduhan dari server Stanford (nlp.stanford.edu / downloads.cs.stanford.edu) ±10 KB/detik dari mesin pembuat; CDN fastText dan GitHub releases beberapa MB/detik — diukur, 2026-12-24 [mesin]
