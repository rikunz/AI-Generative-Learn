# R04 — Neuron, Fully Connected Layer & MLP
> Riset swarm • Tanggal: 2026-12-24 • Modul: modules/m04-neuron-mlp/ • Status: final

## 0. Ringkasan untuk builder

1. **Inti modul: satu fully connected layer adalah banyak dot product yang dijalankan serentak.** \(y = Wx + b\). Setiap baris \(W\) adalah satu neuron. Ajarkan dari empat sudut secara berurutan: angka (contoh 3 → 2 dihitung tangan), shape (`weight` berbentuk `(out, in)`), geometri (hyperplane, lipatan ruang), dan tampilan di tool (hook, torchinfo, torchview, Netron).
2. **Konvensi PyTorch terverifikasi di torch 2.16.0+cpu.** Signature: `nn.Linear(in_features, out_features, bias=True, device=None, dtype=None)`. `weight` berbentuk `(out_features, in_features)` dan `forward` memanggil `F.linear(input, weight, bias)` = \(xW^\top + b\). Source `reset_parameters` menginisialisasi bobot **dan** bias dari \(U(-1/\sqrt{in}, 1/\sqrt{in})\) lewat `kaiming_uniform_(a=√5)`. Akibatnya simpangan baku keluaran ≈ 0,577 × RMS input (terukur 0,5816 untuk 64 → 172 dan 0,5783 untuk 768 → 3072).
3. **Aha 1: baris \(W\) = satu neuron (detektor pola); kolom \(W\) = jejak satu fitur input ke semua neuron.** Bukti pada bobot nyata (inferensi CPU stories260K): token yang paling mengaktifkan neuron `w1` lapis 0 bisa ditebak **dari bobot saja** (baris \(W_1\) · embedding yang di-RMSNorm) untuk **121 dari 172 neuron**. Di lapis 3 tebakan itu hanya benar untuk 10 dari 172. Neuron lapis awal adalah detektor token; lapis dalam bekerja pada konteks.
4. **Aha 2: tumpukan layer linear kolaps menjadi satu layer.** Contoh numerik siap pakai: \(W' = W_2W_1 = [[3{,}5; -1; 1]; [0{,}25; 1; -2{,}25]]\) dan \(b' = [0{,}2; -0{,}2]\). Keduanya memberi keluaran \([0{,}7; 4{,}3]\) untuk \(x = [1; 2; -1]\). Bukti dari replika lab: MLP [2, 8, 2] **tanpa aktivasi** pada data lingkaran macet di loss 0,6925 ≈ ln 2 pada 5 dari 5 seed. Dengan ReLU, target 99% tercapai dalam ≤ 40 langkah.
5. **Aha 3: aktivasi melipat ruang.** Satu neuron ReLU = satu garis lipatan. Satu hidden layer berisi \(n\) neuron di input 2D punya paling banyak \(1 + n + \binom{n}{2}\) wilayah linear (Zaslavsky 1975; dipakai Pascanu dkk. 2013 dan Montúfar dkk. 2014). Rumus ini dicek ulang secara numerik untuk n = 1…10: 2, 4, 7, 11, 16, 22, 29, 37, 46, 56.
6. **Tabel nilai dan turunan aktivasi** (autograd float64) sudah siap dipakai sebagai vektor uji (§2.4, sidecar `aktivasi_vektor_uji`). GELU eksak dan aproksimasi tanh berbeda paling banyak **4,73 × 10⁻⁴** (di z ≈ ±2,70; selisihnya fungsi genap). GPT-2 memakai versi tanh: `activation_function: "gelu_new"` di `config.json` resminya.
7. **Universal approximation, persis dari sumber primer beserta syaratnya.** Cybenko 1989: fungsi sigmoidal kontinu, fungsi target kontinu di kubus satuan. Hornik 1991: aktivasi *bounded and nonconstant*, jadi **tidak mencakup ReLU**. Leshno dkk. 1993: berlaku **jika dan hanya jika aktivasi bukan polinomial**; ini mencakup ReLU, dan bias (threshold) wajib ada. Batasnya: teorema hanya menjamin *ada* jaringan semacam itu. Ia tidak menjamin jaringannya kecil, mudah dilatih, atau mampu menggeneralisasi.
8. **"Ada" tidak sama dengan "mudah dilatih"; bukti dari replika lab.** XOR dengan 2 neuron tersembunyi gagal pada 5/5 seed. Lingkaran dengan 3 neuron ReLU berhasil pada 3/5 seed. Spiral gagal dengan [2, 8, 2] tetapi berhasil 5/5 dengan [2, 16, 16, 2].
9. **Hampir semua parameter LLM adalah matriks FC.** Di GPT-2 small, matriks FC (termasuk `wte`, yang dipakai ulang sebagai unembedding) berjumlah 123.614.976 dari 124.439.808 parameter, yaitu **99,34%**. FFN satu blok = 4.722.432 dan unembedding = 38.597.376; keduanya cocok dengan spesifikasi. Pada model padat 2026 Qwen3.8-27B, FFN 64 lapis saja berjumlah 17.112.760.320 parameter.
10. **Jebakan Hugging Face.** GPT-2 di `transformers` 5.27.1 memakai `transformers.pytorch_utils.Conv1D` dengan bobot `(in, out)`, misalnya `mlp.c_fc.weight` = (768, 3072). Itu kebalikan dari `nn.Linear`. Bobot GPT-2 harus di-transpose sebelum disalin ke `nn.Linear`.
11. **Semua tool dicoba di venv hari ini:** torchinfo 1.8.0, torchview 0.2.7 (dengan Graphviz), `torch.onnx.export` (torch 2.16 + onnx 1.24.0 + onnxscript 0.7.2), Netron 9.4.1, TensorBoard 2.22.0, Treescope 0.1.11, dan TorchLens 3.0.3. Model Explorer 0.2.0 hanya diintrospeksi. Tiga jebakan baru: (a) "Mult-Adds" torchinfo ikut menghitung bias dan **hanya mengalikan dengan dimensi pertama keluaran**, sehingga untuk input (B, T, d) hasilnya kurang T kali; (b) `torch.onnx.export` secara bawaan menulis **dua berkas** (`external_data=True`); (c) TorchLens 3 mengganti `log_forward_pass` dengan `torchlens.trace`.
12. **Dead ReLU sejak inisialisasi (eksperimen forward saja).** Bila bias nol, neuron yang mati **sama persis untuk semua skala bobot**, karena ReLU homogen positif. Dengan inisialisasi bawaan `nn.Linear`, MLP ReLU 8 lapis × 256 sudah kehilangan sekitar separuh neuron di lapis ke-8 sebelum training (54% pada seed riset, 47% pada replika verifikasi; angka persis bergantung seed). Penyebabnya: sinyal menyusut dari 0,578 ke 0,040 sehingga bias yang menentukan tanda. Hasil ini jembatan ke M05 (inisialisasi) dan M12 (normalisasi dan residual).
13. **Konfigurasi `lab-mlp-playground` yang teruji** (replika Python `NN.mlp` + RNG mulberry32 yang sama dengan lab): XOR [2, 8, 2] tanh lr 0,03 mencapai 99% dalam ≤ 74 langkah; lingkaran [2, 8, 2] ReLU lr 0,03 dalam ≤ 40 langkah; spiral [2, 16, 16, 2] ReLU lr 0,01 mencapai 98% dalam ≤ 192 langkah. Semuanya pada 5/5 seed. Satu langkah ±0,5 ms di Python, jadi konvergen dalam kurang dari satu detik.
14. **Lab paling bernilai:** `lab-ruang-dilipat` (tiga lipatan ReLU membentuk segitiga yang memisahkan cakram dari cincin dengan akurasi 100%; bobot dirancang tangan sehingga bisa dijelaskan angka demi angka) dan `lab-inspektur-layer` (bobot nyata yang bisa dibaca).
15. **Jebakan terbesar builder:** (a) leaky ReLU di `NN` (AI Image) memakai slope 0,2, sedangkan bawaan PyTorch 0,01: sebut yang benar di halaman; (b) softmax dan cross-entropy milik M03, cukup 2–3 kalimat dan tautan; (c) SwiGLU dan FFN sebagai memori milik M12; backprop, inisialisasi, dan optimizer milik M05; (d) jangan menyebut satu neuron = satu konsep: 6 dari 12 neuron contoh tampak "bersih", 6 lainnya campuran (pratinjau superposition M42).

## 1. Urutan pengajaran yang direkomendasikan

| # | Anchor | Judul bagian | Menit | Isi inti | Lab / gambar |
|---|---|---|---|---|---|
| 0 | (pembuka, tanpa anchor) | Pertanyaan pemandu | 5 | "Apa yang sebenarnya dilakukan satu layer \(y=Wx+b\)?" Peta anatomi LLM mini dengan semua kotak FC disorot (versi kecil G7) sebagai janji: di akhir modul pembaca bisa menghitung porsi kotak-kotak itu. | G7 mini |
| 1 | `s-neuron` | Neuron buatan | 20 | jumlah berbobot + bias + aktivasi; dua cara pandang (detektor pola dan garis keputusan); jarak garis ke titik asal; perceptron Rosenblatt; XOR tidak bisa dipisah satu garis (bukti singkat); kotak "batas analogi otak" | G1, `lab-neuron` |
| 2 | `s-fc-layer` | Dari neuron ke layer | 25 | \(y=Wx+b\), contoh 3 → 2 (tunggal dan batch), konvensi `(out, in)`, parameter \(in\cdot out+out\), MAC, baris vs kolom, inisialisasi bawaan (cukup 3 kalimat; rinciannya M05) | G2, G3, `lab-fc-anatomi` |
| 3 | `s-geometri` | Geometri layer | 25 | transformasi affine, bukti kolaps, rank sebagai bottleneck, lipatan ReLU, jumlah wilayah linear | G4, `lab-ruang-dilipat` |
| 4 | `s-aktivasi` | Galeri aktivasi | 20 | sigmoid, tanh, ReLU, Leaky ReLU, GELU (eksak dan tanh), SiLU: rumus, turunan, saturasi, dead ReLU, pilihan di LLM | G5, `lab-aktivasi` |
| 5 | `s-mlp` | MLP | 30 | notasi lapis demi lapis, rantai shape, XOR dengan dua neuron ReLU, lebar vs kedalaman, universal approximation dan batasnya | G6, `lab-mlp-playground` |
| 6 | `s-output-loss` | Layer keluaran dan loss | 10 | logit → softmax → cross-entropy (tautan M03), sigmoid + BCE, MSE untuk regresi, contoh angka dari layer 3 → 2 | — |
| 7 | `s-melihat-layer` | Melihat isi layer | 25 | heatmap, histogram, norma baris, hook, `named_parameters`, torchinfo, torchview, TensorBoard, Netron, Treescope, TorchLens, Model Explorer; tabel "ingin melihat apa → tool"; apa yang tidak ditunjukkan tool mana pun | G8, `lab-inspektur-layer` |
| 8 | `s-fc-di-llm` | FC di dalam LLM | 20 | embedding = one-hot × W, proyeksi Q/K/V/O, FFN \(d\to4d\to d\) (GPT-2), unembedding \(d\to V\), hitungan GPT-2 small, preset model modern | G7, `lab-kalkulator-layer` |

Total 180 menit, sesuai spesifikasi.

**Alasan urutan dan tambahan.**
- `lab-kalkulator-layer` dipakai dua kali. Di `s-fc-layer` dengan satu baris layer (in, out); di `s-fc-di-llm` dengan preset GPT-2 dan model modern. Ini menghindari angka besar yang muncul tanpa konteks.
- Bukti "XOR tidak linear-separable" diletakkan di `s-neuron`, bukan di `s-mlp`, supaya `s-mlp` bisa dibuka dengan penyelesaiannya. Masalah dulu, solusi kemudian.
- Kotak "inisialisasi bawaan `nn.Linear`" di `s-fc-layer` hanya menyebut fakta dan akibatnya pada skala keluaran. Rumus Kaiming/Xavier dan alasannya milik M05.
- `s-output-loss` sengaja pendek. Softmax, cross-entropy, dan jebakan "`F.cross_entropy` menerima logit" sudah dimiliki M03 (`s-softmax`), jadi di sini cukup tautan dan satu contoh angka.

## 2. Penjelasan konsep inti

### 2.1 Neuron buatan (`s-neuron`)

**Intuisi.** Satu neuron adalah juri yang memberi nilai. Setiap fitur input dikalikan bobot (seberapa penting dan ke arah mana), semuanya dijumlah, lalu ditambah bias (ambang awal). Hasilnya dilewatkan ke fungsi aktivasi yang memutuskan seberapa kuat neuron "menyala".

**Definisi.** Untuk input \(\mathbf x\in\mathbb R^{n}\), bobot \(\mathbf w\in\mathbb R^{n}\), dan bias \(b\in\mathbb R\):
$$z = \mathbf w\cdot\mathbf x + b = \sum_{i=1}^{n} w_i x_i + b, \qquad a = \varphi(z).$$
\(z\) disebut **pre-activation** dan \(a\) **aktivasi** (keluaran neuron).

**Cara pandang 1: detektor pola.** \(\mathbf w\cdot\mathbf x = \lVert\mathbf w\rVert\,\lVert\mathbf x\rVert\cos\theta\) (M02). Untuk panjang input yang sama, \(z\) terbesar bila \(\mathbf x\) searah \(\mathbf w\). Jadi vektor bobot adalah "pola yang dicari" neuron, dan bias menentukan seberapa mirip input harus sebelum neuron menyala. Bukti pada bobot nyata ada di §7 (`lab-inspektur-layer`): baris \(W_1\) lapis 0 stories260K paling searah dengan embedding token yang memang paling mengaktifkannya.

**Cara pandang 2: garis keputusan (hyperplane).** Himpunan \(\{\mathbf x: \mathbf w\cdot\mathbf x + b = 0\}\) adalah garis di 2D, bidang di 3D, dan **hyperplane** di \(\mathbb R^n\).
- \(\mathbf w\) tegak lurus garis. Bukti: untuk dua titik \(\mathbf p,\mathbf q\) di garis, \(\mathbf w\cdot(\mathbf p-\mathbf q) = (-b) - (-b) = 0\).
- Titik garis yang paling dekat ke asal adalah \(\mathbf p_0 = -b\,\mathbf w/\lVert\mathbf w\rVert^2\), dan jaraknya \(|b|/\lVert\mathbf w\rVert\).
- Jarak bertanda sebuah titik ke garis adalah \(z/\lVert\mathbf w\rVert\). Tandanya menunjukkan sisi garis.
- Mengubah \(b\) menggeser garis sejajar dirinya sendiri, tanpa memutarnya, karena arah normal \(\mathbf w\) tetap. Mengubah \(\mathbf w\) memutar garis.
- Mengalikan \((\mathbf w, b)\) dengan \(c>0\) tidak memindahkan garis, tetapi membuat transisi sigmoid lebih tajam.

**Contoh angka** (vektor uji `lab-neuron`). \(\mathbf w=(1,2)\), \(b=-2\). Garisnya \(x_1+2x_2=2\), memotong sumbu di (2, 0) dan (0, 1).
- \(\lVert\mathbf w\rVert=\sqrt5=2{,}2361\); jarak garis ke asal \(2/\sqrt5 = 0{,}894427\); titik terdekat \(\mathbf p_0=(0{,}4;\,0{,}8)\).
- \(\mathbf x=(0,0)\): \(z=-2\), sigmoid 0,119203, ReLU 0, tanh −0,964028.
- \(\mathbf x=(2,1)\): \(z=2\), sigmoid 0,880797.
- \(\mathbf x=(1;\,0{,}5)\): \(z=0\), tepat di garis, sigmoid 0,5.

**Perceptron.** Rosenblatt (1958) memakai aktivasi tangga: keluaran 1 bila \(z>0\), selain itu 0. Satu perceptron hanya bisa memisahkan dua kelas dengan satu garis.

**XOR tidak bisa dipisah satu garis (bukti untuk prosa).** Andaikan ada \(w_1, w_2, b\) dengan \(z>0\) tepat untuk (0, 1) dan (1, 0), dan \(z\le 0\) untuk (0, 0) dan (1, 1).
- Dari (0, 0): \(b\le0\). Dari (0, 1) dan (1, 0): \(w_2+b>0\) dan \(w_1+b>0\).
- Jumlahkan dua yang terakhir: \(w_1+w_2+2b>0\), jadi \(w_1+w_2+b > -b \ge 0\).
- Ini bertentangan dengan syarat (1, 1): \(w_1+w_2+b\le0\).

Minsky & Papert (1969) membahas batas semacam ini untuk perceptron satu lapis. Jalan keluarnya ada di `s-mlp`.

**Batas analogi biologis (kotak).** Neuron biologis berkomunikasi dengan *spike* dalam waktu, punya dendrit dengan komputasi nonlinear sendiri, dan belajar dengan mekanisme yang bukan backprop. "Neuron" buatan hanyalah fungsi \(\varphi(\mathbf w\cdot\mathbf x+b)\). Nama dan inspirasinya berasal dari McCulloch & Pitts (1943) dan Rosenblatt (1958), tetapi kemiripannya berhenti di situ. Rumuskan sebagai "terinspirasi", bukan "meniru".

### 2.2 Dari satu neuron ke fully connected layer (`s-fc-layer`)

**Intuisi.** Pasang \(m\) neuron berdampingan yang membaca input yang sama. Setiap neuron punya baris bobot dan biasnya sendiri. Tumpukan baris itu menjadi matriks.

**Definisi.**
$$\mathbf y = W\mathbf x + \mathbf b,\qquad W\in\mathbb R^{out\times in},\ \mathbf b\in\mathbb R^{out},\ \mathbf x\in\mathbb R^{in},\ \mathbf y\in\mathbb R^{out}.$$
Komponen ke-\(i\): \(y_i = \sum_j W_{ij}x_j + b_i\) = dot product baris ke-\(i\) dengan \(\mathbf x\), ditambah bias neuron \(i\).

**Bentuk batch (konvensi PyTorch, vektor = baris).** Untuk \(B\) contoh sekaligus \(X\in\mathbb R^{B\times in}\):
$$Y = XW^\top + \mathbf b \in\mathbb R^{B\times out}.$$
\(\mathbf b\) di-broadcast ke setiap baris (aturan broadcasting: M02 `s-shape`). Inilah persis yang dihitung `F.linear(input, weight, bias)`. Docstring torch 2.16 menulisnya \(y = xA^\top + b\), dengan input `(*, H_in)` dan keluaran `(*, H_out)`. Semua dimensi kecuali yang terakhir ikut terbawa, jadi input `(B, T, d)` menghasilkan `(B, T, out)`.

**Contoh hitung 3 → 2 (wajib).**
\(W=\begin{bmatrix}0{,}5 & -1 & 2\\ 1{,}5 & 0 & -0{,}5\end{bmatrix}\) (shape (2, 3) = (out, in)), \(\mathbf b=[0{,}1;\,-0{,}2]\).
- Tunggal, \(\mathbf x=[1;2;-1]\):
  - \(y_1 = 0{,}5\cdot1 + (-1)\cdot2 + 2\cdot(-1) + 0{,}1 = 0{,}5-2-2+0{,}1 = -3{,}4\)
  - \(y_2 = 1{,}5\cdot1 + 0\cdot2 + (-0{,}5)\cdot(-1) - 0{,}2 = 1{,}5+0{,}5-0{,}2 = 1{,}8\)
  - Sesudah ReLU: \([0;\ 1{,}8]\).
- Batch, \(X=\begin{bmatrix}1&2&-1\\0&1&3\end{bmatrix}\): \(Y = XW^\top+\mathbf b=\begin{bmatrix}-3{,}4 & 1{,}8\\ 5{,}1 & -1{,}7\end{bmatrix}\). Baris kedua: \(0-1+6+0{,}1=5{,}1\) dan \(0+0-1{,}5-0{,}2=-1{,}7\).
- Dicek dengan `nn.Linear(3, 2)` yang bobotnya disalin: keluaran identik, `weight.shape = (2, 3)` ([dijalankan], §4).

**Jumlah parameter dan biaya.**
- Parameter: \(in\cdot out + out\) (tanpa bias: \(in\cdot out\)). Contoh 3 → 2: 6 + 2 = 8.
- **MAC** (multiply–accumulate) per contoh: \(in\cdot out\), karena setiap bobot dipakai tepat satu kali per contoh. FLOP ≈ \(2\cdot in\cdot out\) (satu perkalian + satu penjumlahan). Penambahan bias (\(out\) operasi) biasanya diabaikan.
- Batch \(B\) (atau \(B\cdot T\) token): MAC = \(B\cdot in\cdot out\). Contoh 3 → 2, batch 2: 12 MAC.
- Aturan praktis yang lahir dari sini: satu forward pass sebuah LLM butuh ±2 FLOP per parameter per token, karena hampir semua parameter adalah bobot FC. Hitungan FLOPs lengkap milik M12 (dari konfigurasi) dan M16 (training); di sini cukup ditunjukkan asal-usulnya.

**Baris vs kolom \(W\) (G3).**
- **Baris \(i\)** = semua bobot milik neuron keluaran \(i\) = pola yang dicari neuron itu.
- **Kolom \(j\)** = cara fitur input \(j\) memengaruhi semua neuron keluaran. Kolom yang isinya nol semua berarti fitur \(j\) diabaikan layer.
- Sejalan dengan dua cara membaca \(A\mathbf x\) di M02: kombinasi baris (dot product) atau kombinasi kolom (\(\mathbf y=\sum_j x_j W_{:,j}+\mathbf b\)).

**Konvensi shape: `(out, in)`, bukan `(in, out)`.**
- `nn.Linear(3, 2).weight.shape` → `torch.Size([2, 3])`. Alasannya: setiap baris adalah satu neuron, dan `F.linear` menghitung `x @ W.T`. Docstring `kaiming_uniform_` di torch 2.16 menegaskan konvensi `w.shape = [fan_out, fan_in]`.
- Jebakan: `transformers` 5.27.1 memodelkan GPT-2 dengan `Conv1D` yang bobotnya `(in, out)` (`c_fc`: (768, 3072)). Kode yang menyalin bobot GPT-2 ke `nn.Linear` (seperti nanoGPT di M13) harus melakukan transpose.

**Inisialisasi bawaan (kotak pendek; rinciannya M05).** Dibaca dari source `nn.Linear.reset_parameters` torch 2.16.0:
```python
init.kaiming_uniform_(self.weight, a=math.sqrt(5))     # = U(-1/sqrt(in), 1/sqrt(in))
fan_in, _ = init._calculate_fan_in_and_fan_out(self.weight)
bound = 1 / math.sqrt(fan_in) if fan_in > 0 else 0
init.uniform_(self.bias, -bound, bound)
```
Penurunannya:
1. `calculate_gain('leaky_relu', √5)` = \(\sqrt{2/(1+5)} = \sqrt{1/3} = 0{,}57735\) (dicek).
2. Batas uniform = gain × \(\sqrt{3/fan_{in}}\) = \(1/\sqrt{fan_{in}}\).
3. Akibatnya \(\operatorname{Var}(w) = \text{bound}^2/3 = 1/(3\,fan_{in})\).
4. Untuk input berkomponen independen dengan \(E[x^2]=1\): \(\operatorname{Var}(y_i) = fan_{in}\cdot\frac{1}{3fan_{in}} + \frac{1}{3fan_{in}} \approx \frac13\), jadi simpangan baku ≈ 0,577.

Terukur ([dijalankan]):

| Layer | std(y) terukur | Teori |
|---|---|---|
| `Linear(64, 172)` | 0,5816 | 0,5818 |
| `Linear(768, 3072)` | 0,5783 | 0,5777 |

Artinya, setiap layer bawaan mengecilkan sinyal sekitar √3 kali sebelum aktivasi. Dampaknya pada jaringan dalam ada di §2.4 (dead ReLU) dan M05. Komentar di source merujuk pytorch issue #57109.

### 2.3 Geometri: layer sebagai transformasi affine, bukti kolaps, dan lipatan (`s-geometri`)

**Intuisi.** Bagian linear \(W\mathbf x\) hanya memutar, meregangkan, menggeser miring (shear), memproyeksikan, atau mencerminkan ruang (M02 `s-matriks`). Garis lurus tetap lurus, garis sejajar tetap sejajar, titik asal tetap di asal. Bias \(\mathbf b\) menggeser seluruh ruang (translasi). Gabungan keduanya disebut **transformasi affine**.

**Bukti kolaps (wajib).** Dua layer linear tanpa aktivasi:
$$W_2(W_1\mathbf x + \mathbf b_1) + \mathbf b_2 = \underbrace{(W_2W_1)}_{W'}\mathbf x + \underbrace{(W_2\mathbf b_1 + \mathbf b_2)}_{\mathbf b'}.$$
Langkahnya hanya distributivitas perkalian matriks. Komposisi affine tetap affine. Dengan induksi, \(L\) layer linear = satu layer linear.

Contoh angka ([dijalankan]). \(W_1,\mathbf b_1\) dari contoh 3 → 2; \(W_2=\begin{bmatrix}1&2\\-1&0{,}5\end{bmatrix}\), \(\mathbf b_2=[0{,}5;0]\).
- \(W'=W_2W_1=\begin{bmatrix}3{,}5&-1&1\\0{,}25&1&-2{,}25\end{bmatrix}\), \(\mathbf b'=W_2\mathbf b_1+\mathbf b_2=[0{,}2;\,-0{,}2]\).
- Untuk \(\mathbf x=[1;2;-1]\), dua langkah dan satu langkah sama-sama memberi \([0{,}7;\ 4{,}3]\). Untuk batch, baris kedua \([2{,}2;\ -5{,}95]\).
- Dengan ReLU di tengah hasilnya **berbeda**: \(W_2\,\mathrm{ReLU}(W_1\mathbf x+\mathbf b_1)+\mathbf b_2=[4{,}1;\ 0{,}9]\). Aktivasilah yang mencegah kolaps.

**Catatan rank (aturan praktis, berguna untuk M23 dan M42).** \(\operatorname{rank}(W_2W_1)\le\min(\operatorname{rank}W_1,\operatorname{rank}W_2)\). Tumpukan 768 → 64 → 768 tanpa aktivasi = satu matriks 768 × 768 berrank ≤ 64. Menumpuk layer linear tidak menambah kemampuan; layer sempit di tengah malah menguranginya. Ini jembatan ke low-rank (M02 `s-svd`, LoRA di M23).

**Aktivasi melipat ruang.**
- ReLU \(\max(0,z)\) linear di setiap sisi garis \(z=0\). Satu neuron ReLU membagi bidang input menjadi dua setengah bidang: di satu sisi keluarannya 0 (ruang "dipipihkan"), di sisi lain linear. Sebuah hidden layer dengan \(n\) neuron ReLU memotong bidang input dengan \(n\) garis. Di dalam setiap wilayah yang terbentuk, seluruh jaringan adalah fungsi affine. Inilah yang disebut **fungsi piecewise linear**.
- Satu dimensi: \(f(x)=\sum_k v_k\,\mathrm{ReLU}(w_kx+b_k)+c\) adalah garis patah dengan paling banyak \(n+1\) potongan. Ini dasar intuisi "kurva dari banyak lekukan" (video StatQuest di §12).

**Jumlah maksimum wilayah linear (wajib).** Pernyataan dari Montúfar dkk. (2014, §2.2), dibaca dari PDF arXiv:

> *"An arrangement of \(n_1\) hyperplanes in \(\mathbb R^{n_0}\) has at most \(\sum_{j=0}^{n_0}\binom{n_1}{j}\) regions. Furthermore, this number of regions is attained if and only if the hyperplanes are in general position. This implies that the maximal number of linear regions of functions computed by a shallow rectifier network with \(n_0\) inputs and \(n_1\) hidden units is \(\sum_{j=0}^{n_0}\binom{n_1}{j}\) (see Pascanu et al. 2013; Proposition 5)."*

Pascanu dkk. (2013, Proposition 1) menuliskan kasus 2D: \(r(A_m)=\binom{m}{2}+m+1\) untuk \(m\) garis dalam posisi umum.

Untuk input 2D:
$$R_{\max}(n)=\binom n0+\binom n1+\binom n2 = 1+n+\frac{n(n-1)}2.$$

| n neuron | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---|---|---|---|---|---|---|---|---|---|
| wilayah maks | 2 | 4 | 7 | 11 | 16 | 22 | 29 | 37 | 46 | 56 |

**Penurunan induktif untuk prosa.** Garis ke-\(k\) dalam posisi umum memotong \(k-1\) garis sebelumnya di \(k-1\) titik berbeda. Titik-titik itu membagi garis baru menjadi \(k\) ruas, dan setiap ruas membelah satu wilayah lama menjadi dua. Jadi \(R(k)=R(k-1)+k\), dengan \(R(0)=1\), sehingga \(R(n)=1+\sum_{k=1}^{n}k = 1+n+\binom n2\).

**Dicek numerik** ([dijalankan], §4): \(n\) garis acak, lalu dihitung pola aktif/tidak-aktif yang berbeda pada titik sampel di keempat sektor sekitar setiap titik potong. Hasilnya sama dengan rumus untuk n = 1…10.

Catatan:
- "Maksimum" berarti tercapai pada bobot generik. Fungsi jaringan bisa punya potongan linear yang lebih sedikit, misalnya bila bobot keluaran sebuah neuron nol, atau dua wilayah bertetangga kebetulan memberi fungsi affine yang sama.
- Untuk jaringan dalam, Montúfar dkk. menunjukkan jaringan bisa memakai ulang potongan komputasi *"exponentially often in terms of the network's depth"*. Jumlah wilayah bisa tumbuh eksponensial terhadap kedalaman, sedangkan pada jaringan dangkal hanya polinomial terhadap lebar.

### 2.4 Galeri aktivasi (`s-aktivasi`)

**Rumus dan turunan** (\(\sigma\) = sigmoid logistik, \(\Phi\)/\(\phi\) = CDF/PDF normal baku):

| Fungsi | \(\varphi(z)\) | \(\varphi'(z)\) | Catatan |
|---|---|---|---|
| sigmoid | \(\sigma(z)=1/(1+e^{-z})\) | \(\sigma(z)(1-\sigma(z))\), maks 0,25 di 0 | jenuh di kedua sisi, keluaran tidak berpusat nol |
| tanh | \(\tanh z\) | \(1-\tanh^2 z\), maks 1 | \(\tanh z = 2\sigma(2z)-1\) |
| ReLU | \(\max(0,z)\) | 1 bila \(z>0\), 0 bila \(z<0\); PyTorch memberi **0 di \(z=0\)** | tidak jenuh untuk \(z>0\) |
| Leaky ReLU | \(z\) bila \(z>0\), \(\alpha z\) bila tidak | 1 atau \(\alpha\); PyTorch memberi \(\alpha\) di \(z=0\) | `nn.LeakyReLU(negative_slope=0.01)` |
| GELU eksak | \(z\,\Phi(z)\) | \(\Phi(z)+z\,\phi(z)\) | `nn.GELU()` (`approximate='none'`) |
| GELU tanh | \(\tfrac12 z\big(1+\tanh[\sqrt{2/\pi}(z+0{,}044715z^3)]\big)\) | lewat autograd | `nn.GELU(approximate='tanh')`, `gelu_new` di GPT-2 |
| SiLU/Swish | \(z\,\sigma(z)\) | \(\sigma(z)\big(1+z(1-\sigma(z))\big)\) | `nn.SiLU()`; Swish-β: \(z\,\sigma(\beta z)\) |

**Penurunan singkat untuk prosa.**
- **Sigmoid.** \(\sigma = (1+e^{-z})^{-1}\), jadi \(\sigma' = e^{-z}(1+e^{-z})^{-2} = \sigma\cdot\frac{e^{-z}}{1+e^{-z}} = \sigma(1-\sigma)\).
- **GELU.** Aturan perkalian: \((z\Phi)' = \Phi + z\Phi' = \Phi+z\phi\). Turunan keduanya \(\phi(z)(2-z^2)\) bernilai nol di \(z=\pm\sqrt2\). Karena itu turunan GELU minimum tepat di \(z=-\sqrt2\): \(-0{,}128904\).
- **SiLU.** \((z\sigma)' = \sigma + z\sigma(1-\sigma)\).

**Vektor uji** (autograd float64, torch 2.16.0; sidecar `aktivasi_vektor_uji`):

| z | −3 | −1 | −0,5 | 0 | 0,5 | 1 | 3 |
|---|---|---|---|---|---|---|---|
| sigmoid | 0,047426 | 0,268941 | 0,377541 | 0,5 | 0,622459 | 0,731059 | 0,952574 |
| sigmoid′ | 0,045177 | 0,196612 | 0,235004 | 0,25 | 0,235004 | 0,196612 | 0,045177 |
| tanh | −0,995055 | −0,761594 | −0,462117 | 0 | 0,462117 | 0,761594 | 0,995055 |
| tanh′ | 0,009866 | 0,419974 | 0,786448 | 1 | 0,786448 | 0,419974 | 0,009866 |
| ReLU | 0 | 0 | 0 | 0 | 0,5 | 1 | 3 |
| ReLU′ | 0 | 0 | 0 | 0 | 1 | 1 | 1 |
| LeakyReLU(0,01) | −0,03 | −0,01 | −0,005 | 0 | 0,5 | 1 | 3 |
| LeakyReLU′ | 0,01 | 0,01 | 0,01 | 0,01 | 1 | 1 | 1 |
| GELU eksak | −0,004050 | −0,158655 | −0,154269 | 0 | 0,345731 | 0,841345 | 2,995950 |
| GELU′ eksak | −0,011946 | −0,083315 | 0,132505 | 0,5 | 0,867495 | 1,083315 | 1,011946 |
| GELU tanh | −0,003637 | −0,158808 | −0,154286 | 0 | 0,345714 | 0,841192 | 2,996363 |
| GELU′ tanh | −0,011584 | −0,082964 | 0,132630 | 0,5 | 0,867370 | 1,082964 | 1,011584 |
| SiLU | −0,142278 | −0,268941 | −0,188770 | 0 | 0,311230 | 0,731059 | 2,857722 |
| SiLU′ | −0,088104 | 0,072329 | 0,260039 | 0,5 | 0,739961 | 0,927671 | 1,088104 |

Angka khas lain ([dijalankan]):
- min GELU = −0,169971 di z ≈ −0,7518; min SiLU = −0,278465 di z ≈ −1,2785.
- min GELU′ = −0,128904 di z = −√2; min SiLU′ = −0,099839 di z ≈ −2,3994.
- Jadi GELU dan SiLU **tidak monoton**: ada lembah kecil negatif.
- \(\max|\mathrm{GELU}-\mathrm{GELU_{tanh}}|\) = 0,000473 di z ≈ ±2,70 (float64; float32 sama). Selisih \(D(z)=\mathrm{GELU}(z)-\mathrm{GELU_{tanh}}(z)\) adalah fungsi genap, karena kedua fungsi memenuhi \(f(-z)=f(z)-z\); jadi puncaknya kembar di −2,70 dan +2,70 (nilai \(D\) di sana negatif, −0,000473), dengan tonjolan positif kecil di sekitar ±1.

**Saturasi.** Definisi praktis yang dipakai lab (aturan praktis kursus): neuron "jenuh" bila turunannya < 5% turunan maksimum.
- sigmoid jenuh untuk |z| > 4,3565; tanh untuk |z| > 2,1783. Bentuk tertutupnya: tanh \(\operatorname{atanh}\sqrt{0{,}95}=2{,}178272\), sigmoid dua kalinya, 4,356544 (dicek verifikasi).
- Di daerah jenuh gradien hampir nol, jadi bobot di belakangnya hampir tidak belajar (vanishing gradient: M05).

**Dead ReLU.**
- *Definisi:* neuron ReLU yang pre-activation-nya negatif untuk **semua** input yang relevan, sehingga keluaran dan gradiennya selalu nol dan bobotnya tidak pernah diperbarui.
- *Leaky ReLU, GELU, dan SiLU* tetap memberi gradien kecil di sisi negatif, sehingga neuron tidak benar-benar mati.

Eksperimen forward saja (deliverable 7; [dijalankan]; MLP 8 lapis × 256 ReLU, input \(N(0,I)\) 256-dim, 2048 sampel, rata-rata 3 seed; "mati" = nol untuk semua 2048 input):

| Inisialisasi | mati L4 | mati L6 | mati L8 | "hampir mati" L8 (aktif < 1%) | RMS z L1 → L8 |
|---|---|---|---|---|---|
| \(W\sim N(0,0{,}25/fan_{in})\), b = 0 | 0,65% | 1,82% | 7,68% | 18,2% | 0,499 → 0,0004 |
| \(W\sim N(0,1/fan_{in})\), b = 0 | 0,65% | 1,82% | 7,68% | 18,2% | 0,999 → 0,101 |
| He \(N(0,2/fan_{in})\), b = 0 | 0,65% | 1,82% | 7,68% | 18,2% | 1,41 → 1,62 |
| \(W\sim N(0,4/fan_{in})\), b = 0 | 0,65% | 1,82% | 7,68% | 18,2% | 2,0 → 25,9 |
| He + bias \(U(\pm1/\sqrt{fan_{in}})\) | 0,39% | 2,21% | 3,91% | 12,4% | 1,41 → 1,43 |
| \(N(0,0{,}25/fan_{in})\) + bias \(U(\pm1/\sqrt{fan_{in}})\) | 12,9% | 45,6% | 51,3% | 51,4% | 0,501 → 0,040 |
| bawaan `nn.Linear` (W, b ~ \(U(\pm1/\sqrt{fan_{in}})\)) | 5,08% | 38,8% | 54,0% | 55,0% | 0,578 → 0,040 |

Tiga pelajaran dari tabel:
1. **Dengan bias nol, skala bobot tidak mengubah neuron mana yang mati.** ReLU homogen positif: \(\mathrm{ReLU}(cz)=c\,\mathrm{ReLU}(z)\) untuk \(c>0\). Akibatnya tanda setiap pre-activation tidak berubah saat semua bobot dikali \(c\). Yang berubah hanya besarnya sinyal (0,0004 vs 25,9: vanishing vs exploding, M05).
2. **Neuron mati bertambah dengan kedalaman** walau bias nol. Keluaran ReLU selalu ≥ 0, sehingga input lapis berikutnya berada di "orthant positif" dan saling berkorelasi. Akibatnya sebagian neuron negatif untuk semua input.
3. **Bila sinyal menyusut dan bias tidak nol, bias yang menentukan tanda.** Neuron dengan bias negatif mati, kira-kira setengahnya (bawaan `nn.Linear`: 54% di lapis 8 pada seed riset; 47% pada replika verifikasi). Inilah salah satu alasan LLM memakai normalisasi dan residual (M12) dan inisialisasi yang dirancang (M05). Angka ini spesifik untuk setelan di atas; jangan digeneralisasi.

**Catatan verifikasi (2026-12-24).** Replika independen dengan setelan sama (torch, `manual_seed` 0–2, urutan tarik RNG berbeda) memberi mati L4/L6/L8 = 6,64% / 41,8% / 47,0% untuk bawaan `nn.Linear`, dan 0,13% / 2,34% / 4,17% untuk He dengan b = 0. Polanya sama (bawaan: sekitar separuh neuron lapis 8 mati; He b = 0: beberapa persen), tetapi angka persisnya bergantung seed karena satu lapis hanya 256 neuron. Di halaman tulis "sekitar separuh (±45–55%)" dan jangan menulis "54%" sebagai konstanta. Bila lab menampilkan angka, hitung langsung di browser dari RNG lab.

Untuk input 2D di kotak \([-1,1]^2\) (seperti playground), `nn.Linear(2, ·)` bawaan menghasilkan tepat **1/12 ≈ 8,33%** neuron lapis pertama yang mati di seluruh kotak, dan juga 1/12 yang selalu aktif (berperilaku linear). Penurunan: neuron mati di seluruh kotak bila \(b \le -(|w_1|+|w_2|)\). Dengan \(w_i, b \sim U(\pm a)\), peluangnya \(\tfrac12\cdot P(U_3 \ge U_1+U_2) = \tfrac12\cdot\tfrac16 = \tfrac1{12}\) untuk \(U_i\sim U(0,1)\) independen; kasus "selalu aktif" simetris. Monte Carlo riset (100.000 neuron) memberi 8,48% dan 8,34%, sedangkan replika verifikasi (1.000.000 neuron) memberi 8,33% dan 8,28%; keduanya sesuai dengan 1/12. Dengan He dan bias nol, angkanya 0% karena setiap garis melewati titik asal.

**Mengapa LLM memakai GELU atau SiLU.** Pisahkan fakta dari tafsir:
- *Fakta bersumber.* Hendrycks & Gimpel (2016) melaporkan *"performance improvements across all considered computer vision, natural language processing, and speech tasks"* dibanding ReLU dan ELU. Ramachandran dkk. (2017) menemukan Swish \(x\cdot\sigma(\beta x)\) lewat pencarian otomatis dan melaporkan kenaikan top-1 ImageNet 0,9% (Mobile NASNet-A) dan 0,6% (Inception-ResNet-v2) dibanding ReLU.
- *Fakta konfigurasi.* GPT-2 memakai `gelu_new` (GELU tanh). Model Qwen yang dicek hari ini memakai `hidden_act: "silu"` di dalam FFN bergerbang (SwiGLU, milik M12). Encoder visi Qwen3.8-27B memakai `gelu_pytorch_tanh`.
- *Tafsir (aturan praktis).* GELU dan SiLU mulus, tidak punya titik patah di 0, dan tetap memberi gradien kecil untuk z negatif, sehingga lebih jarang "mati". Biaya komputasinya sedikit lebih mahal daripada ReLU tetapi kecil dibanding perkalian matriks. Tidak ada teorema yang menyatakan GELU/SiLU selalu lebih baik.
- *Asal nama SiLU.* Dokumentasi resmi PyTorch (`nn.SiLU`) menyatakan istilah SiLU "originally coined" di paper GELU (Hendrycks & Gimpel). Elfwing dkk. (2017) dan Ramachandran dkk. (2017) memakainya kemudian; nama "Swish" berasal dari Ramachandran dkk.

### 2.5 MLP (`s-mlp`)

**Definisi.** Multilayer perceptron = rangkaian fully connected layer dengan aktivasi di antaranya:
$$\mathbf h^{(0)}=\mathbf x,\qquad \mathbf h^{(\ell)}=\varphi\big(W^{(\ell)}\mathbf h^{(\ell-1)}+\mathbf b^{(\ell)}\big)\ (\ell=1..L-1),\qquad \hat{\mathbf y}=W^{(L)}\mathbf h^{(L-1)}+\mathbf b^{(L)}.$$
Layer selain input dan keluaran disebut **hidden layer**. Menghitung \(\hat{\mathbf y}\) dari \(\mathbf x\) disebut **forward pass**.

**Rantai shape (G6).** MLP [4, 8, 8, 3] dengan batch \(B\): `(B,4)` → Linear(4, 8) → `(B,8)` → ReLU → Linear(8, 8) → `(B,8)` → GELU → Linear(8, 3) → `(B,3)`.
- Parameter: (4·8 + 8) + (8·8 + 8) + (8·3 + 3) = 40 + 72 + 27 = **139**.
- MAC per contoh: 32 + 64 + 24 = 120. Untuk batch 5: 600.
- Semua angka ini dicocokkan antara NumPy, `nn.Linear`, dan torchinfo (§4).

**XOR diselesaikan dua neuron ReLU** (bobot dirancang tangan; [dijalankan]):
\(\mathbf h=\mathrm{ReLU}\big(\begin{bmatrix}1&1\\1&1\end{bmatrix}\mathbf x+\begin{bmatrix}0\\-1\end{bmatrix}\big)\), \(\hat y = h_1-2h_2\).

| x | \(h_1=\mathrm{ReLU}(x_1+x_2)\) | \(h_2=\mathrm{ReLU}(x_1+x_2-1)\) | \(\hat y\) |
|---|---|---|---|
| (0, 0) | 0 | 0 | 0 |
| (0, 1) | 1 | 0 | 1 |
| (1, 0) | 1 | 0 | 1 |
| (1, 1) | 2 | 1 | 0 |

Interpretasi geometris: lapis pertama memetakan keempat titik ke ruang \(\mathbf h\), yaitu (0, 0), (1, 0), (1, 0), (2, 1). Dua titik kelas 1 menyatu di (1, 0) dan menjadi terpisah linear dari (0, 0) dan (2, 1). Lapis kedua cukup satu garis. "Lapis pertama menggambar garis, lapis berikutnya menggabungkannya."

**Lebar vs kedalaman.**
- Lebar (neuron per lapis) menambah jumlah garis lipatan dalam satu langkah: wilayahnya polinomial terhadap lebar.
- Kedalaman menyusun lipatan di atas lipatan: wilayahnya bisa eksponensial terhadap kedalaman (Montúfar dkk. 2014).
- Telgarsky (2016, *Benefits of depth in neural networks*) memberi contoh fungsi yang mudah bagi jaringan dalam tetapi butuh jaringan dangkal yang sangat lebar.
- Representasi bertingkat (aturan praktis dari praktik, bukan teorema): lapis awal mendeteksi pola sederhana, lapis lanjut menggabungkannya. Data stories260K di §7 sejalan: lapis 0 adalah detektor token (median konsentrasi token teratas 0,97), lapis 3–4 jauh lebih kontekstual (median 0,39–0,40).

**Universal approximation: pernyataan dari sumber primer** (dibaca 2026-12-24):
1. **Cybenko (1989)**, *Math. Control Signals Systems* 2(4):303–314. Abstrak: kombinasi linear berhingga dari komposisi satu fungsi univariat tetap dengan fungsional affine *"can uniformly approximate any continuous function of n real variables with support in the unit hypercube; only mild conditions are imposed on the univariate function"*, khususnya *"any continuous sigmoidal nonlinearity"* dengan satu hidden layer. Bentuknya: \(G(\mathbf x)=\sum_{j=1}^{N}\alpha_j\,\sigma(\mathbf y_j^\top\mathbf x+\theta_j)\).
2. **Hornik (1991)**, *Neural Networks* 4(2):251–257. Abstrak: jaringan *"with as few as a single hidden layer and arbitrary bounded and nonconstant activation function are universal approximators with respect to \(L^p(\mu)\) performance criteria, for arbitrary finite input environment measures μ, provided only that sufficiently many hidden units are available. If the activation function is continuous, bounded and nonconstant, then continuous mappings can be learned uniformly over compact input sets."* Karena mensyaratkan **bounded**, teorema ini **tidak** mencakup ReLU.
3. **Leshno, Lin, Pinkus & Schocken (1993)**, *Neural Networks* 6(6):861–867. Abstrak: *"A standard multilayer feedforward network with a locally bounded piecewise continuous activation function can approximate any continuous function to any degree of accuracy if and only if the network's activation function is not a polynomial. We also emphasize the important role of the threshold, asserting that without it the last theorem does not hold."* ReLU locally bounded, piecewise continuous, dan bukan polinomial, jadi tercakup. Threshold di sini = bias.

Pendahulu yang sering dikutip: Hornik, Stinchcombe & White (1989), *Neural Networks* 2(5):359–366, *"Multilayer feedforward networks are universal approximators"*.

**Batas yang wajib ditulis.**
- (a) Teorema hanya menyatakan **ada** bobot yang cukup baik. Ia tidak mengatakan bagaimana menemukannya; gradient descent bisa tersangkut.
- (b) Jumlah neuron yang dibutuhkan bisa sangat besar. Barron (1993, *IEEE Trans. Inf. Theory* 39(3):930–945) memberi laju aproksimasi untuk kelas fungsi tertentu, bukan untuk semua fungsi kontinu.
- (c) Pendekatan itu berlaku pada himpunan kompak. Di luar domain data, tidak ada jaminan.
- (d) Teorema tidak membahas generalisasi dari data terbatas.

Bukti empiris dari replika lab (5 seed, Adam, full batch 200 titik; §7): XOR [2, 2, 2] gagal 5/5; lingkaran [2, 3, 2] ReLU berhasil 3/5 (dua seed macet di loss 0,36–0,38); spiral [2, 8, 2] gagal 5/5 tetapi [2, 16, 16, 2] berhasil 5/5.

### 2.6 Layer keluaran dan loss (`s-output-loss`)

Layer terakhir biasanya **linear tanpa aktivasi**. Keluarannya disebut **logit**. Rincian softmax, cross-entropy, dan stabilitas numeriknya milik M03 (`s-softmax`, `s-entropi`); di sini cukup tiga resep:

| Tugas | Keluaran | Loss PyTorch | Catatan |
|---|---|---|---|
| klasifikasi K kelas | K logit → softmax | `F.cross_entropy(logits, target)` | menerima **logit**, bukan probabilitas (jebakan M03) |
| klasifikasi biner / multi-label | 1 logit per label → sigmoid | `F.binary_cross_entropy_with_logits` | juga menerima logit |
| regresi | nilai real (linear) | `F.mse_loss` | jangan beri aktivasi yang memotong rentang target |

**Contoh angka** (lanjutan layer 3 → 2 sebagai 2 logit).
- Logit [−3,4; 1,8] → softmax = [1/(1+e^{5,2}); …] = [0,005486; 0,994514].
- Cross-entropy dengan target kelas 1: \(-\ln 0{,}994514 = 0{,}005501\). Dengan target kelas 0: \(5{,}2055\).
- Regresi: prediksi 1,8 vs target 2,0 → MSE \(0{,}2^2=0{,}04\).
- Di LLM, "kelas" adalah token, jadi layer keluarannya adalah unembedding \(d\to V\) (`s-fc-di-llm`).

### 2.7 Melihat isi layer (`s-melihat-layer`)

**Tiga hal yang bisa dilihat, masing-masing dengan alat sendiri.**
1. **Struktur** (layer apa, shape, jumlah parameter): `print(model)`, `named_parameters()`, torchinfo, torchview, Netron, Model Explorer.
2. **Bobot** (angka di dalam W): heatmap (Treescope, matplotlib), histogram (TensorBoard), norma baris dan kolom.
3. **Aktivasi** (apa yang terjadi saat data lewat): forward hook, TorchLens, dan untuk Transformer TransformerLens atau nnsight (M41).

**Tabel "ingin melihat apa → pakai tool apa"** (versi dan status per 2026-12-24; semua perintah di §4.5):

| Ingin melihat | Tool | Perintah inti | Tingkat uji |
|---|---|---|---|
| daftar layer, shape keluaran, jumlah parameter | torchinfo 1.8.0 | `summary(model, input_size=(16, 4))` | [dijalankan] |
| graf forward pass sebagai diagram | torchview 0.2.7 (+ Graphviz) | `draw_graph(model, input_size=(2, 4), save_graph=True)` | [dijalankan] |
| graf operator + shape tensor + nilai bobot per node | Netron 9.4.1 | `netron mlp_m04.onnx` | [dijalankan] tanpa membuka browser |
| graf hierarkis model besar yang bisa dilipat | Model Explorer 0.2.0 | `model_explorer.visualize_pytorch('mlp', exported_program=ep)` | [introspeksi] |
| heatmap matriks bobot di notebook | Treescope 0.1.11 | `treescope.render_array(W)` | [dijalankan] |
| histogram bobot dan gradien per langkah | TensorBoard 2.22.0 | `SummaryWriter(...).add_histogram(nama, p, step)` | [dijalankan] (log ditulis) |
| aktivasi satu layer saat forward | forward hook PyTorch | `m.register_forward_hook(fn)` | [dijalankan] |
| **semua** aktivasi antara + grafnya | TorchLens 3.0.3 | `torchlens.trace(model, x)` | [dijalankan] |
| nama dan nilai setiap tensor | `named_parameters()`, `state_dict()` | loop | [dijalankan] |

**Versi, tanggal rilis, dan lisensi tool** (metadata PyPI paket terpasang dan API GitHub, dicek agent verifikasi 2026-12-24):
- torchinfo 1.8.0 (rilis PyPI 2023-05-14, MIT); torchview 0.2.7 (2025-04-22, MIT; commit terakhir repo 2026-02-26).
- netron 9.4.1 (2026-12-18, MIT); tensorboard 2.22.0 (2026-12-03, Apache-2.0); treescope 0.1.11 (2026-11-10, Apache-2.0).
- torchlens 3.0.3 (2026-11-09, Apache-2.0); ai-edge-model-explorer 0.2.0 (2026-12-09, Apache-2.0).
- onnx 1.24.0 (2026-12-18, Apache-2.0); onnxscript 0.7.2 (MIT).
- TensorFlow Playground: repo `tensorflow/playground`, Apache-2.0.

**Yang tidak ditunjukkan tool mana pun.** Tool-tool di atas menampilkan *angka* (shape, nilai, histogram) atau *graf* (siapa terhubung ke siapa). Tidak ada yang menghubungkan **angka bobot → geometri (garis, lipatan, wilayah) → fungsi yang dihitung**. Contohnya: "baris ke-12 matriks ini adalah garis keputusan yang memisahkan token ' b'", atau "tiga baris ini melipat bidang menjadi segitiga". Lab kursus (`lab-neuron`, `lab-ruang-dilipat`, `lab-inspektur-layer`) dibangun untuk celah itu. Pesan yang sama sudah ditulis R00 untuk peta tool di M00; di sini ditunjukkan pada satu layer.

**Tiga statistik bobot yang paling informatif** (aturan praktis, dicontohkan pada `w1` lapis 0 stories260K, §7):
- **Histogram.** Bobot terlatih berekor lebih tebal: kurtosis 4,2 vs 1,8 untuk uniform acak dengan shape sama.
- **Norma baris.** Rentang 0,452–2,512 (median 0,899), dibanding 0,495–0,653 pada matriks acak. Neuron "kuat" langsung terlihat.
- **Spektrum singular.** Nilai singular terbesar 4,739 vs 1,485 pada acak: ada arah dominan.

### 2.8 Fully connected layer di dalam LLM (`s-fc-di-llm`)

**Embedding = one-hot × W.** Tabel embedding \(E\in\mathbb R^{V\times d}\). Untuk token \(t\) dengan one-hot \(\mathbf e_t\in\mathbb R^{V}\), \(\mathbf e_t^\top E = E_{t,:}\) (baris ke-\(t\)). Jadi embedding adalah layer linear tanpa bias yang inputnya one-hot. Implementasinya berupa *lookup*, karena mengalikan dengan one-hot sama dengan memilih baris dan jauh lebih murah (M07 membahas embedding sebagai representasi).

**Daftar FC dalam satu blok Transformer gaya GPT-2** (rinciannya M10, M12):

| FC | Shape (PyTorch, out × in) | Fungsi |
|---|---|---|
| proyeksi Q, K, V (`c_attn` digabung) | 3d × d | membuat query, key, value |
| proyeksi keluaran attention (`c_proj`) | d × d | menggabungkan head |
| FFN naik (`c_fc`) | 4d × d | ruang lebar untuk "fitur" |
| FFN turun (`mlp.c_proj`) | d × 4d | kembali ke residual stream |

Di luar blok ada unembedding \(V\times d\) (di GPT-2 berbagi bobot dengan tabel embedding). Model modern mengganti FFN dua matriks dengan SwiGLU tiga matriks tanpa bias (gate, up, down; milik M12). Contoh: kelas `Qwen3_5MLP` di transformers 5.27.1 berisi `gate_proj`, `up_proj`, `down_proj` = `nn.Linear(..., bias=False)` dan menghitung `down_proj(act_fn(gate_proj(x)) * up_proj(x))`.

**Hitungan GPT-2 small (wajib)**, dari `config.json` resmi (`n_embd` 768, `n_layer` 12, `n_positions` 1024, `vocab_size` 50257, `n_inner` tidak diisi = 4·768 = 3072):
- FFN satu blok: \(768\cdot3072 + 3072 + 3072\cdot768 + 768 = 2.359.296 + 3.072 + 2.359.296 + 768 = 4.722.432\). ✔ (spesifikasi benar)
- Attention linear satu blok: \(768\cdot2304+2304 = 1.771.776\) (QKV) + \(768\cdot768+768 = 590.592\) (O) = 2.362.368.
- LayerNorm satu blok: 2 × (768 + 768) = 3.072. Satu blok = 7.087.872.
- Unembedding: \(768\cdot50.257 = 38.597.376\) ✔. Tanpa bias; berbagi dengan `wte`, sehingga hanya dihitung sekali.
- Total: 12 × 7.087.872 + 38.597.376 (wte) + 786.432 (wpe) + 1.536 (ln_f) = **124.439.808**, cocok dengan FACTS.

| Bagian | Parameter | Porsi |
|---|---|---|
| FFN 12 blok | 56.669.184 | 45,54% |
| attention linear 12 blok | 28.348.416 | 22,78% |
| wte (embedding = unembedding) | 38.597.376 | 31,02% |
| wpe (posisi terlatih) | 786.432 | 0,63% |
| LayerNorm (25 buah) | 38.400 | 0,03% |
| **semua matriks FC termasuk wte** | **123.614.976** | **99,34%** |

**MAC per token** (hanya bobot FC; tanpa \(QK^\top\) dan \(AV\) yang bergantung panjang konteks, M10): 7.077.888 per blok × 12 = 84.934.656, ditambah unembedding 38.597.376 = 123.532.032 MAC ≈ 2,47 × 10⁸ FLOP per token. Ini contoh konkret aturan "±2 FLOP per parameter per token".

**Preset model modern** (`config.json` dibaca 2026-12-24):

| Model | d | d_ff | d_ff / d | Lapis | FFN per lapis (3 matriks, tanpa bias) | FFN semua lapis |
|---|---|---|---|---|---|---|
| Qwen3-0.6B (dibuat di HF 2025-04-27, Apache-2.0) | 1024 | 3072 | 3,0 | 28 | 9.437.184 | 264.241.152 |
| Qwen3.8-27B (dibuat di HF 2026-08-05, Apache-2.0) | 5120 | 17408 | 3,4 | 64 | 267.386.880 | 17.112.760.320 |
| stories260K (gaya Llama) | 64 | 172 | 2,69 | 5 | 33.024 | 165.120 |

Untuk Qwen3.8-27B, `text_config` berisi 48 lapis `linear_attention` + 16 lapis `full_attention`, `vocab_size` 248.320, dan `tie_word_embeddings: false`. Unembedding-nya saja berukuran 5120 × 248.320 = 1.271.398.400 parameter. FFN 17,1 miliar dibanding total 27,8 miliar parameter di metadata HF menurut R00 (sudah termasuk encoder visi) memberi porsi ±62%. Angka porsi ini perkiraan karena basis totalnya memuat komponen visi; tulis "±62%".

## 3. Detail arsitektur & layer

Modul ini tidak punya satu arsitektur. Bagian ini memuat lima struktur konkret yang dipakai prosa, lab, dan kode. Semua angka dihitung atau dibaca dari konfigurasi resmi.

### 3a. MLP contoh kode pendamping: [4, 8, 8, 3] (`mlp_dari_nol.py`, `mlp_torch.py`, `inspect_layer.py`)

| Nama | Operasi | Hyperparameter | Shape keluaran (batch B) | Parameter | MAC per contoh |
|---|---|---|---|---|---|
| `0` | Linear | in 4, out 8, bias | (B, 8) | 40 | 32 |
| `1` | ReLU | — | (B, 8) | 0 | 0 |
| `2` | Linear | in 8, out 8, bias | (B, 8) | 72 | 64 |
| `3` | GELU | `approximate='none'` | (B, 8) | 0 | 0 |
| `4` | Linear | in 8, out 3, bias | (B, 3) | 27 | 24 |
| **Total** | | | | **139** | **120** |

torchinfo dengan `input_size=(16, 4)` melaporkan Mult-Adds 640 / 1.152 / 432 = 16 × jumlah parameter per layer. Bias ikut dihitung, sedangkan rumus MAC kursus (16 × 32 = 512, …) tidak menghitung bias. Lihat §4.5.

### 3b. Jaringan `lab-ruang-dilipat`: 2 → 3 (ReLU) → 1, dirancang tangan

| Nama | Operasi | Nilai | Shape | Parameter |
|---|---|---|---|---|
| `W1`, `b1` | Linear 2 → 3 | baris = vektor satuan pada sudut 90°, 210°, 330°: [[0; 1], [−0,866025; −0,5], [0,866025; −0,5]]; b1 = [−0,36; −0,36; −0,36] | (3,) | 9 |
| ReLU | lipatan | — | (3,) | 0 |
| `W2`, `b2` | Linear 3 → 1 | W2 = [1; 1; 1], b2 = −0,02 | (1,) | 4 |

Arti geometris:
- Setiap baris W1 adalah garis \(\mathbf w_k\cdot\mathbf x = 0{,}36\) yang menyinggung lingkaran berjari-jari 0,36. Ketiganya membentuk segitiga sama sisi di sekeliling titik asal.
- Di dalam segitiga ketiga neuron mati, jadi keluarannya −0,02 (kelas 0). Di luar segitiga minimal satu neuron aktif.
- Data cakram r ≤ 0,35 vs cincin 0,8–1,0 terpisah dengan akurasi 100% (1.000 titik, [dijalankan]).
- Maksimum \(\max_k \mathbf w_k\cdot\mathbf x\) untuk \(|\mathbf x| = r\) minimal \(r\cos 60° = 0{,}5r\). Untuk cincin (r ≥ 0,8) nilainya ≥ 0,4 > 0,36, jadi setiap titik cincin mengaktifkan sedikitnya satu neuron. Untuk cakram (r ≤ 0,35) semua dot product ≤ 0,35 < 0,36.

### 3c. FC dalam satu blok GPT-2 small (shape `transformers` 5.27.1 vs konvensi `nn.Linear`)

| Modul HF | Kelas | `weight.shape` di HF | Setara `nn.Linear` (out, in) | Bias | Parameter |
|---|---|---|---|---|---|
| `attn.c_attn` | `Conv1D` | (768, 2304) | (2304, 768) | 2304 | 1.771.776 |
| `attn.c_proj` | `Conv1D` | (768, 768) | (768, 768) | 768 | 590.592 |
| `mlp.c_fc` | `Conv1D` | (768, 3072) | (3072, 768) | 3072 | 2.362.368 |
| `mlp.act` | `NewGELUActivation` | — | — | — | 0 |
| `mlp.c_proj` | `Conv1D` | (3072, 768) | (768, 3072) | 768 | 2.360.064 |
| `lm_head` | `nn.Linear` | (50257, 768) | (50257, 768) | tidak ada | berbagi dengan `wte` |

Diintrospeksi dari `GPT2LMHeadModel(GPT2Config(n_layer=1, ...))` berbobot acak ([dijalankan]). Pemeriksaan `lm_head.weight.data_ptr() == wte.weight.data_ptr()` → `True`.

### 3d. FFN stories260K (aset `stories260k`, format llama2.c; header dibaca dari berkas)

Header: `dim=64, hidden_dim=172, n_layers=5, n_heads=8, n_kv_heads=4, vocab_size=512, seq_len=512`; classifier berbagi bobot dengan embedding. Berkas 1.056.540 byte; 260.032 parameter terlatih (sama dengan R01).

| Nama per lapis | Operasi | Shape tersimpan (out, in) | Bias | Parameter |
|---|---|---|---|---|
| `rms_ffn_weight` | RMSNorm | (64,) | — | 64 |
| `w1` (gate) | Linear 64 → 172 | (172, 64) | tidak | 11.008 |
| `w3` (up) | Linear 64 → 172 | (172, 64) | tidak | 11.008 |
| SiLU(w1·x) ⊙ (w3·x) | SwiGLU (M12) | (172,) | — | 0 |
| `w2` (down) | Linear 172 → 64 | (64, 172) | tidak | 11.008 |

Urutan bobot di berkas: `token_embedding_table`, `rms_att_weight`, `wq`, `wk`, `wv`, `wo`, `rms_ffn_weight`, `w1`, `w2`, `w3`, `rms_final_weight`, lalu `freq_cis` warisan (2 × 512 × 4 float, tidak dipakai). `lab-inspektur-layer` memakai `w1` lapis 0: offset float = 32.768 + 5·64 + 5·4.096 + 2·5·2.048 + 5·4.096 + 5·64 = **94.848** dari awal blok float (sesudah header 28 byte), panjang 11.008 float (44.032 byte float32).

### 3e. Ringkasan FC GPT-2 small per jenis (lihat §2.8)

| Jenis | Jumlah matriks | Parameter (termasuk bias) | Porsi dari 124.439.808 |
|---|---|---|---|
| proyeksi QKV (`c_attn`) | 12 | 12 × 1.771.776 = 21.261.312 | 17,09% |
| proyeksi O (`attn.c_proj`) | 12 | 12 × 590.592 = 7.087.104 | 5,70% |
| FFN naik (`c_fc`) | 12 | 12 × 2.362.368 = 28.348.416 | 22,78% |
| FFN turun (`mlp.c_proj`) | 12 | 12 × 2.360.064 = 28.320.768 | 22,76% |
| wte = unembedding | 1 | 38.597.376 | 31,02% |
| **Jumlah matriks FC** | 49 | **123.614.976** | **99,34%** |

Offset byte `w1` lapis 0 di `stories260K.bin` = 28 + 94.848 × 4 = **379.420** (berguna bila builder mengiris aset mentah).

## 4. Kode terverifikasi & referensi fungsi

Lingkungan: `.work/venv`, Python 3.12.10, **torch 2.16.0+cpu**, transformers 5.27.1, numpy 2.5.5, torchinfo 1.8.0, torchview 0.2.7, netron 9.4.1, graphviz (Python) 0.21 + binary `dot` di `C:\Program Files\Graphviz\bin`.

Pada 2026-12-24 agent riset ini memasang ke venv bersama, sesudah `uv pip install --dry-run` menunjukkan **hanya tambahan** (tidak ada paket yang berubah): onnx 1.24.0, onnxscript 0.7.2, onnx-ir 1.2.0, ml-dtypes 0.7.0, protobuf 7.37.1, tensorboard 2.22.0, tensorboard-data-server 0.7.2, treescope 0.1.11, torchlens 3.0.3, ai-edge-model-explorer 0.2.0, plus dependensinya (grpcio 1.86.1, markdown 3.11.4, werkzeug 3.1.9, flask 3.1.3, blinker 1.9.0, dacite 1.9.3, itsdangerous 2.2.0, portpicker 1.6.0, termcolor 3.4.0, watchdog 7.1.1). `.work/venv-packages.txt` perlu dibangkitkan ulang oleh orchestrator.

### 4.1 `code/mlp_dari_nol.py` — forward NumPy [dijalankan]

```python
import math
import numpy as np

def linear(X, W, b):
    """X: (..., in), W: (out, in), b: (out,) -> (..., out). Sama dengan F.linear."""
    return X @ W.T + b

def relu(z):    return np.maximum(z, 0.0)
def sigmoid(z): return 1.0 / (1.0 + np.exp(-z))
def silu(z):    return z * sigmoid(z)
def gelu(z):    return 0.5 * z * (1.0 + np.vectorize(math.erf)(z / math.sqrt(2.0)))       # eksak
def gelu_tanh(z):
    return 0.5 * z * (1.0 + np.tanh(math.sqrt(2.0 / math.pi) * (z + 0.044715 * z**3)))  # = approximate='tanh'

AKT = {"relu": relu, "gelu": gelu, "silu": silu, "linear": lambda z: z}

def mlp_forward(X, layers, act="relu", simpan=None):
    h = X
    for i, (W, b) in enumerate(layers):
        z = linear(h, W, b)                                   # pre-activation
        h = z if i == len(layers) - 1 else AKT[act](z)        # layer terakhir tanpa aktivasi
        if simpan is not None:
            simpan.append((z, h))
    return h

def jumlah_parameter(layers): return sum(W.size + b.size for W, b in layers)
def jumlah_mac(layers, batch=1): return batch * sum(W.shape[0] * W.shape[1] for W, _ in layers)

if __name__ == "__main__":
    W = np.array([[0.5, -1.0, 2.0], [1.5, 0.0, -0.5]]); b = np.array([0.1, -0.2])
    print("y = Wx + b       :", linear(np.array([1.0, 2.0, -1.0]), W, b))
    X = np.array([[1.0, 2.0, -1.0], [0.0, 1.0, 3.0]])
    print("Y = XW^T + b     :\n", linear(X, W, b))
    print("parameter =", jumlah_parameter([(W, b)]), "| MAC per sampel =", jumlah_mac([(W, b)]))
    xor = [(np.array([[1.0, 1.0], [1.0, 1.0]]), np.array([0.0, -1.0])), (np.array([[1.0, -2.0]]), np.array([0.0]))]
    print("XOR:", mlp_forward(np.array([[0, 0], [0, 1], [1, 0], [1, 1]], float), xor).ravel())
    rng = np.random.default_rng(0); sizes = [4, 8, 8, 3]; layers = []
    for i, o in zip(sizes[:-1], sizes[1:]):
        k = 1.0 / math.sqrt(i)                                # skala sama dengan bawaan nn.Linear
        layers.append((rng.uniform(-k, k, (o, i)), rng.uniform(-k, k, o)))
    Xb = rng.standard_normal((5, 4))
    for a in ("relu", "gelu", "silu"):
        print(f"MLP {sizes} {a:4s} baris 0:", mlp_forward(Xb, layers, act=a)[0])
    print("parameter =", jumlah_parameter(layers), "| MAC (batch 5) =", jumlah_mac(layers, 5))
    np.savez("mlp_bobot.npz", X=Xb, **{f"W{i}": W for i, (W, _) in enumerate(layers)}, **{f"b{i}": b for i, (_, b) in enumerate(layers)})
```
Keluaran nyata (print diformat `np.set_printoptions(precision=4, suppress=True)`):
```text
y = Wx + b       : [-3.4  1.8]
Y = XW^T + b     :
 [[-3.4  1.8]
 [ 5.1 -1.7]]
parameter = 8 | MAC per sampel = 6
XOR: [0. 1. 1. 0.]
MLP [4, 8, 8, 3] relu baris 0: [0.0653 0.0764 0.2977]
MLP [4, 8, 8, 3] gelu baris 0: [0.0927 0.1259 0.3384]
MLP [4, 8, 8, 3] silu baris 0: [0.1082 0.1452 0.3504]
parameter = 139 | MAC (batch 5) = 600
```

### 4.2 `code/mlp_torch.py` — model sama dengan `nn.Linear`, keluaran dicocokkan [dijalankan]

```python
import numpy as np, torch, torch.nn as nn
import mlp_dari_nol as ref
AKT = {"relu": nn.ReLU, "gelu": nn.GELU, "silu": nn.SiLU}

def buat_mlp(sizes, act="relu"):
    mods = []
    for j, (i, o) in enumerate(zip(sizes[:-1], sizes[1:])):
        mods.append(nn.Linear(i, o))                 # weight: (o, i), bias: (o,)
        if j < len(sizes) - 2:
            mods.append(AKT[act]())
    return nn.Sequential(*mods)

d = np.load("mlp_bobot.npz"); sizes = [4, 8, 8, 3]
layers_np = [(d[f"W{i}"], d[f"b{i}"]) for i in range(3)]
X = torch.tensor(d["X"], dtype=torch.float64)
for act in ("relu", "gelu", "silu"):
    model = buat_mlp(sizes, act).double()
    lin = [m for m in model if isinstance(m, nn.Linear)]
    with torch.no_grad():
        for m, (W, b) in zip(lin, layers_np):
            assert tuple(m.weight.shape) == W.shape   # (out, in), bukan (in, out)
            m.weight.copy_(torch.from_numpy(W)); m.bias.copy_(torch.from_numpy(b))
        y_t = model(X).numpy()
    print(f"{act:4s} selisih maks |torch - numpy| = {np.abs(y_t - ref.mlp_forward(d['X'], layers_np, act=act)).max():.2e}")
```
Keluaran nyata:
```text
relu selisih maks |torch - numpy| = 0.00e+00
gelu selisih maks |torch - numpy| = 2.78e-17
silu selisih maks |torch - numpy| = 2.78e-17
parameter: 139 | sama dengan hitungan NumPy: True
```
Catatan builder: versi scratch mencetak `print(model)` dari iterasi terakhir (`silu`). Di berkas final cetak model ReLU supaya sesuai teks.

### 4.3 `code/inspect_layer.py` — `named_parameters`, forward hook, torchinfo [dijalankan]

```python
import torch, torch.nn as nn
from torchinfo import summary
torch.manual_seed(0)
model = nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 8), nn.GELU(), nn.Linear(8, 3))
for nama, p in model.named_parameters():
    print(f"{nama:10s} {str(tuple(p.shape)):8s} {p.numel():4d}  mean={p.mean().item():+.4f} std={p.std().item():.4f}")
rekaman = {}
def buat_hook(nama):
    def hook(modul, args, output):            # signature: hook(module, args, output)
        rekaman[nama] = output.detach().clone()
    return hook
handles = [m.register_forward_hook(buat_hook(n)) for n, m in model.named_children()]
y = model(torch.randn(256, 4))
for n, a in rekaman.items():
    print(f"modul {n} {type(model[int(n)]).__name__:6s} keluaran {tuple(a.shape)} fraksi nol={(a == 0).float().mean().item():.3f}")
print("neuron ReLU yang mati di batch ini:", (rekaman["1"] == 0).all(dim=0).nonzero().ravel().tolist())
for h in handles: h.remove()                 # selalu lepas hook sesudah dipakai
print(summary(model, input_size=(16, 4), col_names=("input_size", "output_size", "num_params", "mult_adds"), verbose=0))
```
Keluaran nyata (dipotong):
```text
0.weight   (8, 4)     32  mean=-0.0243 std=0.2794
0.bias     (8,)        8  mean=-0.0961 std=0.3389
2.weight   (8, 8)     64  mean=+0.0094 std=0.2122
...
modul 1 ReLU   keluaran (256, 8) fraksi nol=0.598
neuron ReLU yang mati di batch ini: []
Layer (type:depth-idx)                   Input Shape               Output Shape              Param #                   Mult-Adds
Sequential                               [16, 4]                   [16, 3]                   --                        --
├─Linear: 1-1                            [16, 4]                   [16, 8]                   40                        640
├─ReLU: 1-2                              [16, 8]                   [16, 8]                   --                        --
├─Linear: 1-3                            [16, 8]                   [16, 8]                   72                        1,152
├─GELU: 1-4                              [16, 8]                   [16, 8]                   --                        --
├─Linear: 1-5                            [16, 8]                   [16, 3]                   27                        432
Total params: 139
```

### 4.4 `code/export_netron.py` — ekspor ONNX untuk Netron [dijalankan]

```python
import os, torch, torch.nn as nn
torch.manual_seed(0)
model = nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 8), nn.GELU(), nn.Linear(8, 3)).eval()
x = torch.randn(2, 4)
torch.onnx.export(model, (x,), "mlp_m04.onnx", input_names=["x"], output_names=["logits"],
                  dynamic_shapes=({0: "batch"},),     # dimensi batch dinamis
                  external_data=False)                 # model kecil: satu berkas saja
print("berkas:", os.path.getsize("mlp_m04.onnx"), "byte")
import onnx
m = onnx.load("mlp_m04.onnx"); onnx.checker.check_model(m)
print("opset:", [(o.domain or "ai.onnx", o.version) for o in m.opset_import])
print("node:", [n.op_type for n in m.graph.node])
print("initializer:", [(t.name, list(t.dims)) for t in m.graph.initializer])
print("Buka:  netron mlp_m04.onnx   (atau seret berkas ke https://netron.app)")
```
Keluaran nyata (baris log `[torch.onnx] ... [OK]` dan peringatan "torchvision is not installed" dihilangkan):
```text
berkas: 7258 byte
opset: [('ai.onnx', 20)]
node: ['Gemm', 'Relu', 'Gemm', 'Gelu', 'Gemm']
initializer: [('0.weight', [8, 4]), ('0.bias', [8]), ('2.weight', [8, 8]), ('2.bias', [8]), ('4.weight', [3, 8]), ('4.bias', [3])]
input: [('x', ['batch', 4])]
```
Temuan: `nn.Linear` diekspor menjadi operator ONNX `Gemm`.
- Dicek pada node pertama: input `['x', '0.weight', '0.bias']`, atribut `transA=0, transB=1, alpha=1.0, beta=1.0`.
- `transB=1` adalah jejak konvensi `(out, in)`. Gemm menghitung \(Y = X\cdot B^\top + C\), persis \(xW^\top+b\).
- `nn.GELU` menjadi operator `Gelu` (ada di opset 20).

Pesan error yang paling sering muncul (torch 2.16.0, [dijalankan]):

| Penyebab | Pesan error |
|---|---|
| `nn.Linear(3, 2)` diberi input `(4, 5)` | `RuntimeError: addmm: mat1 and mat2 shapes cannot be multiplied (4x5 and 3x2)` |
| input `long` | `RuntimeError: mat1 and mat2 must have the same dtype, but got Long and Float` |
| input float64 ke layer float32 | `... but got Double and Float` |

Perhatikan bahwa "mat2" di pesan pertama adalah \(W^\top\) = (in, out) = 3x2, bukan `weight.shape` (2, 3).

### 4.5 Uji tool viewer (deliverable 4) [dijalankan kecuali disebut lain]

Hasil `tools_test.py` / `tools_test2.py` (scratch riset):

| Uji | Hasil nyata |
|---|---|
| torchview `draw_graph(model, input_size=(2,4), expand_nested=True, save_graph=True, filename="mlp_torchview")` | jalan; berkas `mlp_torchview` (sumber DOT) + `mlp_torchview.png`; render SVG 11.226 byte. Peringatan Pango tentang font "Linux libertine" tidak fatal |
| torchinfo, input `(2, 5, 8)` ke `Linear(8, 8)` | `total_mult_adds = 144`, padahal MAC sebenarnya 2·5·64 = 640 (720 dengan bias). Penyebab (source 1.8.0): `self.macs += self.output_size[0] * cur_params` |
| torchinfo, input `(10, 8)` | 720 = 10 × 72 (bias ikut dihitung) |
| `torch.onnx.export` bawaan (`external_data=True`) | **dua berkas**: `mlp_default.onnx` 6.935 byte + `mlp_default.onnx.data` 256 byte. Netron butuh keduanya di folder yang sama |
| `torch.onnx.export(..., dynamo=False)` | masih jalan (1.229 byte) dengan `DeprecationWarning: You are using the legacy TorchScript-based ONNX export. Starting in PyTorch 2.9, the new torch.export-based ONNX exporter has become the default.` |
| `hasattr(torch.jit, "trace")` | `False` (sejalan FACTS: frontend `torch.jit` dihapus), tetapi exporter lama dan TensorBoard `add_graph` masih memakai `torch.jit._trace` internal dengan `FutureWarning` |
| TensorBoard `SummaryWriter("tb_m04").add_histogram(n, p, 0)` lalu `add_graph(model, x)` | event file tertulis; `add_graph` jalan dengan `FutureWarning: torch.jit.trace is deprecated`. Server `tensorboard --logdir tb_m04` tidak dibuka (butuh browser) |
| Treescope `render_to_html(render_array(W))` | HTML 25.325 byte (heatmap bersisi); `render_to_html(tensor)` saja 6.333 byte |
| TorchLens `torchlens.log_forward_pass(...)` | `FacadeTeachingError: torchlens.log_forward_pass is not an active name. Remedy: use torchlens.trace(model, x) -- log_forward_pass was the pre-2.0 capture verb.` |
| TorchLens `tr = torchlens.trace(model, x)` | objek `Trace`; `tr.layer_labels` = `['input_1', 'linear_1_1', 'relu_1_2', 'linear_2_3', 'output_1']`; ringkasan: "5 layers, 3 ops ... 67 params in 4 tensors" |
| Netron `netron.start("mlp_m04.onnx", address=("localhost", 8089), browse=False)` | mencetak `Serving 'mlp_m04.onnx' at http://localhost:8089`; GET → HTTP 200 (51.507 byte); `netron.stop(("localhost", 8089))` menutup server |
| `safetensors.torch.save_file(model.state_dict(), "mlp_m04.safetensors")` | 948 byte. Netron membuka safetensors sebagai daftar tensor, bukan graf (berkas ini tidak berisi graf) |
| Model Explorer | [introspeksi] `visualize_pytorch(name, exported_program, host='localhost', port=8080, extensions=None, node_data=None, colab_height=850, settings={'const_element_count_limit': 16}, reuse_server=False, reuse_server_host='localhost', reuse_server_port=None, disable_auth=False)`. Tidak dijalankan karena membuka server dan browser |

### 4.6 Kartu fungsi (`meta.fns`)

Signature diambil dengan `inspect.signature` pada paket terpasang, kecuali disebut lain.

**`torch.nn.Linear`** — torch 2.16.0
`torch.nn.Linear(in_features: int, out_features: int, bias: bool = True, device=None, dtype=None)`

| Parameter | Tipe | Default | Arti |
|---|---|---|---|
| `in_features` | int | — | ukuran fitur input (dimensi terakhir input) |
| `out_features` | int | — | jumlah neuron keluaran |
| `bias` | bool | `True` | `False` = tanpa bias (umum di LLM modern) |
| `device`, `dtype` | — | `None` | tempat dan tipe parameter |

- Atribut: `weight` (Parameter, shape `(out_features, in_features)`) dan `bias` (`(out_features,)` atau `None`).
- Input `(*, in_features)` → keluaran `(*, out_features)`.
- `forward` = `F.linear(input, self.weight, self.bias)`.
- Inisialisasi: bobot dan bias \(U(-1/\sqrt{in}, 1/\sqrt{in})\).
- `extra_repr`: `in_features=4, out_features=8, bias=True`.
- Jebakan: (1) shape `(out, in)`; (2) input harus `float` dengan dtype yang sama dengan bobot (`long` → error); (3) bobot GPT-2 dari HF (`Conv1D`) harus di-transpose.
- Docs: https://docs.pytorch.org/docs/stable/generated/torch.nn.Linear.html

**`torch.nn.functional.linear`** — torch 2.16.0 (builtin; signature dari docstring)
`linear(input, weight, bias=None) -> Tensor`, menghitung \(y = xA^\top + b\).

| Parameter | Tipe | Default | Arti |
|---|---|---|---|
| `input` | Tensor `(*, in)` | — | data |
| `weight` | Tensor `(out, in)` | — | matriks bobot |
| `bias` | Tensor `(out,)` | `None` | opsional |

- Return `(*, out)`.
- Jebakan: `inspect.signature` gagal (builtin), jadi baca docstring. Docstring menyebut dukungan bobot 2-D sparse.
- Docs: https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.linear.html

**`torch.nn.ReLU`** — `ReLU(inplace: bool = False)`

| Parameter | Tipe | Default | Arti |
|---|---|---|---|
| `inplace` | bool | `False` | menimpa input |

- Shape tetap. Turunan di 0 = 0 (autograd).
- Jebakan: `inplace=True` bisa merusak tensor yang masih dibutuhkan (misalnya yang direkam hook).
- Docs: https://docs.pytorch.org/docs/stable/generated/torch.nn.ReLU.html

**`torch.nn.GELU`** — `GELU(approximate: str = 'none')`

| Parameter | Tipe | Default | Arti |
|---|---|---|---|
| `approximate` | str | `'none'` | `'none'` = \(x\Phi(x)\); `'tanh'` = aproksimasi tanh |

- Shape tetap. Selisih maksimum kedua mode 4,73 × 10⁻⁴.
- Jebakan: untuk mereproduksi GPT-2 (`gelu_new`) pakai `'tanh'`. Nilai lain menghasilkan error; dicek: `approximate='erf'` → `RuntimeError: approximate argument must be either none or tanh.`
- Docs: https://docs.pytorch.org/docs/stable/generated/torch.nn.GELU.html

**`torch.nn.SiLU`** — `SiLU(inplace: bool = False)`

| Parameter | Tipe | Default | Arti |
|---|---|---|---|
| `inplace` | bool | `False` | menimpa input |

- \(\mathrm{silu}(x)=x\,\sigma(x)\), disebut juga swish.
- Docstring menyebut asal nama: paper GELU (arXiv 1606.08415), lalu Elfwing dkk. (1702.03118) dan Swish (1710.05941).
- Bentuk fungsional: `F.silu(input: Tensor, inplace: bool = False) -> Tensor`.
- Docs: https://docs.pytorch.org/docs/stable/generated/torch.nn.SiLU.html

**`torch.nn.Sequential`** — `Sequential(*args)`

| Parameter | Tipe | Default | Arti |
|---|---|---|---|
| `*args` | Module… | — | modul dijalankan berurutan |

- Juga menerima satu `OrderedDict` agar modul bernama. Dicek: `nn.Sequential(OrderedDict([('fc1', …), ('act', …), ('fc2', …)]))` → nama parameter `fc1.weight`, `fc1.bias`, `fc2.weight`, `fc2.bias`.
- Return: keluaran modul terakhir.
- Jebakan: tanpa nama, parameter bernama `0.weight`, `2.weight`, …; indeks melompati modul aktivasi.
- Docs: https://docs.pytorch.org/docs/stable/generated/torch.nn.Sequential.html

**`torch.nn.Module`** — kelas dasar semua layer.
- Subkelas memanggil `super().__init__()`, mendaftarkan submodul atau `nn.Parameter` sebagai atribut, lalu mendefinisikan `forward`.
- Memanggil `model(x)` (bukan `model.forward(x)`) menjalankan hook lalu `forward`.
- Metode yang dipakai modul ini: `parameters()`, `named_parameters()`, `named_children()`, `named_modules()`, `state_dict()`, `register_forward_hook()`, `eval()`/`train()`, `to()`, `double()`.
- Jebakan: memanggil `forward` langsung melewati hook; tensor biasa (bukan `nn.Parameter`) tidak ikut `parameters()`.
- Docs: https://docs.pytorch.org/docs/stable/generated/torch.nn.Module.html

**`torch.nn.Module.named_parameters`**
`named_parameters(self, prefix: str = '', recurse: bool = True, remove_duplicate: bool = True) -> Iterator[tuple[str, Parameter]]`

| Parameter | Tipe | Default | Arti |
|---|---|---|---|
| `prefix` | str | `''` | awalan nama |
| `recurse` | bool | `True` | ikut submodul |
| `remove_duplicate` | bool | `True` | parameter berbagi (mis. embedding = unembedding) hanya muncul sekali |

- Return: iterator `(nama, Parameter)`.
- Jebakan: karena `remove_duplicate=True`, `sum(p.numel() for p in model.parameters())` GPT-2 menghitung `wte` sekali (124.439.808). Buffer seperti causal mask tidak termasuk parameter; metadata safetensors yang menyimpan buffer memberi 137.022.720 (FACTS).
- Docs: https://docs.pytorch.org/docs/stable/generated/torch.nn.Module.html#torch.nn.Module.named_parameters

**`torch.nn.Module.register_forward_hook`**
`register_forward_hook(self, hook, *, prepend: bool = False, with_kwargs: bool = False, always_call: bool = False) -> torch.utils.hooks.RemovableHandle`

| Parameter | Tipe | Default | Arti |
|---|---|---|---|
| `hook` | callable | — | `hook(module, args, output) -> None atau output baru`; bila `with_kwargs=True`: `hook(module, args, kwargs, output)` |
| `prepend` | bool | `False` | jalankan sebelum hook lain di modul ini |
| `with_kwargs` | bool | `False` | teruskan kwargs forward |
| `always_call` | bool | `False` | tetap dipanggil walau forward melempar exception |

- Return: `RemovableHandle`; panggil `.remove()`.
- Jebakan: (1) hook yang mengembalikan nilai **mengganti** keluaran (berguna untuk patching di M41, berbahaya bila tidak disengaja); (2) simpan `output.detach().clone()` agar tidak menahan graf atau ditimpa operasi inplace; (3) lupa `remove()` → hook menumpuk tiap kali sel dijalankan ulang; (4) `args` berupa tuple input posisional.
- Docs: https://docs.pytorch.org/docs/stable/generated/torch.nn.Module.html#torch.nn.Module.register_forward_hook

**`torchinfo.summary`** — torchinfo 1.8.0 (rilis 2023-05-14; repo masih menerima commit, menurut R00)
`summary(model, input_size=None, input_data=None, batch_dim=None, cache_forward_pass=None, col_names=None, col_width=25, depth=3, device=None, dtypes=None, mode=None, row_settings=None, verbose=None, **kwargs) -> ModelStatistics`

| Parameter | Tipe | Default | Arti |
|---|---|---|---|
| `model` | nn.Module | — | model |
| `input_size` | tuple / list | `None` | shape input, **termasuk batch** |
| `input_data` | Tensor | `None` | alternatif: data nyata |
| `col_names` | iterable[str] | `None` | dicek: `"input_size"`, `"output_size"`, `"num_params"`, `"mult_adds"` |
| `depth` | int | 3 | kedalaman modul bersarang |
| `verbose` | int | `None` | 0 = tidak mencetak sendiri |
| `device`, `dtypes`, `mode`, `row_settings`, `batch_dim`, `cache_forward_pass`, `col_width` | — | — | lihat README |

- Return: `ModelStatistics` (dicetak sebagai tabel; atribut `total_mult_adds`).
- Jebakan: Mult-Adds untuk Linear = `output_size[0] × jumlah_parameter`, sehingga bias ikut dihitung dan dimensi T diabaikan (§4.5). Untuk layer LLM, hitung MAC sendiri.
- Docs: https://github.com/TylerYep/torchinfo

**`torchview.draw_graph`** — torchview 0.2.7 (PyPI 2025-04-22; commit terakhir 2026-02-26 menurut R00; status "terawat, rilis jarang")
`draw_graph(model, input_data=None, input_size=None, graph_name='model', depth=3, device=None, dtypes=None, mode=None, strict=True, expand_nested=False, graph_dir=None, hide_module_functions=True, hide_inner_tensors=True, roll=False, show_shapes=True, save_graph=False, filename=None, directory='.', collect_attributes=False, **kwargs) -> ComputationGraph`

| Parameter | Tipe | Default | Arti |
|---|---|---|---|
| `input_size` / `input_data` | tuple / Tensor | `None` | input contoh |
| `depth` | int / float | 3 | kedalaman modul yang dibuka |
| `expand_nested` | bool | `False` | gambar kotak untuk modul bersarang |
| `hide_inner_tensors` | bool | `True` | sembunyikan tensor antara |
| `show_shapes` | bool | `True` | label shape di panah |
| `save_graph`, `filename`, `directory` | bool, str, str | `False`, `None`, `'.'` | simpan PNG + sumber DOT |
| `roll` | bool | `False` | gulung modul berulang (RNN) |
| `graph_dir` | str | `None` | arah tata letak Graphviz |

- Return: `ComputationGraph`; `.visual_graph` adalah `graphviz.Digraph` (bisa `.render(..., format="svg")`).
- Jebakan: butuh binary Graphviz `dot` di PATH, bukan hanya paket Python `graphviz`.
- Docs: https://github.com/mert-kurttutan/torchview

**`torch.onnx.export`** — torch 2.16.0
`export(model, args=(), f=None, *, kwargs=None, verbose=None, input_names=None, output_names=None, opset_version=None, dynamo=True, external_data=True, dynamic_shapes=None, custom_translation_table=None, report=False, optimize=True, verify=False, profile=False, dump_exported_program=False, artifacts_dir='.', export_params=True, keep_initializers_as_inputs=False, dynamic_axes=None, training=TrainingMode.EVAL, operator_export_type=OperatorExportTypes.ONNX, do_constant_folding=True, custom_opsets=None, export_modules_as_functions=False, autograd_inlining=True) -> ONNXProgram | None`

| Parameter | Tipe | Default | Arti |
|---|---|---|---|
| `model` | nn.Module / ExportedProgram | — | model (`.eval()` dulu) |
| `args` | tuple | `()` | input contoh, **tuple** |
| `f` | str / PathLike | `None` | berkas keluaran |
| `input_names`, `output_names` | list[str] | `None` | nama di graf (terlihat di Netron) |
| `opset_version` | int | `None` | dibiarkan: opset terpilih 20 pada uji |
| `dynamo` | bool | `True` | exporter berbasis `torch.export`; butuh `onnx` + `onnxscript` |
| `external_data` | bool | `True` | `True` menulis `.onnx.data` terpisah; `False` untuk satu berkas |
| `dynamic_shapes` | dict / tuple | `None` | dimensi dinamis gaya `torch.export`, mis. `({0: "batch"},)` |
| `dynamic_axes` | dict | `None` | gaya lama (untuk `dynamo=False`) |

- Return: `ONNXProgram` (mode dynamo) atau `None`.
- Jebakan: (1) tanpa onnx/onnxscript, impor gagal (venv kini memilikinya); (2) dua berkas secara bawaan; (3) log `[torch.onnx] ...` dan peringatan torchvision bukan error; (4) jalur `dynamo=False` usang.
- Docs: https://docs.pytorch.org/docs/stable/onnx_export.html

**`netron`** — `kind: 'CLI'`; netron 9.4.1 (rilis 2026-12-18)
CLI: `netron [-h] [-b] [-p PORT] [--host ADDR] [--verbosity LEVEL] [--version] [MODEL_FILE]`. Python: `netron.start(file=None, address=None, browse=True)`, `netron.serve(file, data=None, address=None, browse=False)`, `netron.stop(address=None)`, `netron.wait()`, `netron.widget(address, height=800)`.

| Argumen | Default | Arti |
|---|---|---|
| `MODEL_FILE` | — | berkas model |
| `-b`, `--browse` | mati | buka browser otomatis |
| `-p PORT`, `--port PORT` | (otomatis) | port server |
| `--host ADDR` | localhost | alamat |
| `--verbosity LEVEL` | default | `quiet`, `default`, `debug` |
| `--version` | — | mencetak `9.4.1` |

- Format didukung (README resmi hari ini): ONNX, TensorFlow Lite, PyTorch, torch.export, ExecuTorch, TorchScript, TensorFlow, Core ML, OpenVINO, Keras, Caffe, Darknet, Safetensors, NumPy. **Eksperimental**: MLIR, JAX, GGUF, RKNN, ncnn, MNN, PaddlePaddle, scikit-learn. Versi browser: https://netron.app.
- Jebakan: berkas `.onnx` dengan data eksternal harus ditemani `.onnx.data`; safetensors hanya menampilkan tensor (tanpa graf).
- Docs: https://github.com/lutzroeder/netron

## 5. Angka penting & praktik industri

**Ukuran FC tipikal** (semua dari `config.json` resmi, dibaca 2026-12-24):

| Model | d_model | d_ff | Rasio | Bias di FC? | Aktivasi FFN |
|---|---|---|---|---|---|
| GPT-2 small (2019) | 768 | 3072 | 4,0 | ya | GELU tanh (`gelu_new`) |
| stories260K (2023) | 64 | 172 | 2,69 | tidak | SiLU dalam SwiGLU |
| Qwen3-0.6B (HF 2025-04-27) | 1024 | 3072 | 3,0 | tidak (`attention_bias: false`; `Qwen3MLP` bias=False) | SiLU dalam SwiGLU |
| Qwen3.8-27B (HF 2026-08-05) | 5120 | 17408 | 3,4 | tidak (`Qwen3_5MLP` bias=False) | SiLU dalam SwiGLU |

Aturan praktis:
- Rasio 4 berlaku untuk FFN dua matriks (GPT-2).
- FFN bergerbang tiga matriks memakai d_ff lebih kecil (±2,7–3,5 × d) supaya jumlah parameternya sebanding. Alasan rincinya milik M12.

**Memori bobot = parameter × byte per elemen** (fp32 4, bf16/fp16 2, fp8/int8 1, int4 0,5; format kuantisasi rinci di M38):

| Preset | Parameter | fp32 | bf16 | int8 | int4 |
|---|---|---|---|---|---|
| FFN GPT-2 small (1 blok) | 4.722.432 | 18,89 MB | 9,44 MB | 4,72 MB | 2,36 MB |
| Unembedding GPT-2 | 38.597.376 | 154,39 MB | 77,19 MB | 38,60 MB | 19,30 MB |
| FFN stories260K (1 lapis) | 33.024 | 0,132 MB | 0,066 MB | 0,033 MB | 0,017 MB |
| FFN Qwen3-0.6B (1 lapis) | 9.437.184 | 37,75 MB | 18,87 MB | 9,44 MB | 4,72 MB |
| FFN Qwen3.8-27B (1 lapis) | 267.386.880 | 1.069,55 MB | 534,77 MB | 267,39 MB | 133,69 MB |
| Unembedding Qwen3.8-27B | 1.271.398.400 | 5.085,59 MB | 2.542,80 MB | 1.271,40 MB | 635,70 MB |

MB = 10⁶ byte. Halaman wajib menyebut satuan ini; MiB berbeda ±4,9%.

**MAC per token**:
- FFN GPT-2 small: 4.718.592 MAC per blok (9.437.184 FLOP).
- FFN Qwen3.8-27B: 267.386.880 MAC per lapis.
- Unembedding Qwen3.8-27B: 1.271.398.400 MAC per token. Satu proyeksi ke kosakata 248 ribu token setara ±4,8 lapis FFN.

**Inisialisasi dan skala** (fakta mesin): bawaan `nn.Linear` memberi std bobot \(1/\sqrt{3\,fan_{in}}\), misalnya 0,0722 untuk fan_in 64. Bobot terlatih `w1` lapis 0 stories260K ber-std 0,1271, ±1,8 kali skala inisialisasi bawaan.

**Praktik industri** (bersumber):
- **Bias dihilangkan** dari FC pada model gaya Llama dan Qwen (stories260K tanpa bias; `Qwen3_5MLP` `bias=False`; Qwen3-0.6B `attention_bias: false`). GPT-2 masih memakai bias.
- **Embedding dan unembedding berbagi bobot** pada GPT-2, stories260K, dan Qwen3-0.6B (`tie_word_embeddings: true`), tetapi **tidak** pada Qwen3.8-27B (`false`).
- **Format bertukar model**: ONNX untuk graf (opset 20 pada uji), safetensors untuk bobot (tanpa graf).

## 6. Perkembangan terbaru 2025–2026

Modul fondasi; bagian ini sengaja pendek. Semuanya relevan bagi builder karena mengubah perintah dan angka di halaman.

1. **Exporter ONNX berbasis `torch.export` menjadi default sejak PyTorch 2.9.** Sumber: teks `DeprecationWarning` resmi di torch 2.16.0. Di 2.16.0 `dynamo=True` dan `external_data=True` adalah default. Exporter lama berbasis TorchScript masih bisa dipanggil (`dynamo=False`) dengan peringatan usang. FACTS mencatat torch 2.16.0 (2026-12-17) menghapus frontend `torch.jit` publik; dicek: `hasattr(torch.jit, "trace")` = `False`.
2. **TorchLens 3.x (3.0.3, 2026-11-09 menurut R00) mengganti API.** `torchlens.trace(model, x)` menggantikan `log_forward_pass` (pesan error resmi pustaka). Tutorial lama di internet tidak lagi berjalan.
3. **Netron 9.4.1 (2026-12-18).** README resmi menambahkan MLIR ke daftar dukungan eksperimental bersama JAX, GGUF, RKNN, ncnn, MNN, PaddlePaddle, dan scikit-learn.
4. **torchinfo tidak rilis sejak 1.8.0 (2023-05-14)**, dan torchview sejak 0.2.7 (2025-04-22). Keduanya masih berjalan di torch 2.16.0 (dicek hari ini), tetapi bug lama seperti hitungan Mult-Adds pada input 3-D tetap ada. Tulis versinya di halaman.
5. **Model padat 2026 tetap didominasi matriks FC.** Qwen3.8-27B (repo HF dibuat 2026-08-05, Apache-2.0) memakai attention hibrida (48 lapis linear attention + 16 lapis full attention; milik M18), tetapi FFN SwiGLU-nya saja ±17,1 miliar parameter. Pesan modul ("hampir semua parameter LLM adalah matriks layer semacam ini") tetap berlaku untuk arsitektur 2026. Untuk MoE, porsi FC bahkan lebih besar karena setiap expert adalah FFN (M19).

## 7. Spesifikasi lab interaktif

Semua vektor uji tersedia di sidecar `research/data/R04-neuron-mlp.json` (kunci per lab). RNG lab = `IMG.rng(seed)` (mulberry32 + Box–Muller); replika Python = `vai_rng.Rng(seed)` (FOUNDATION-SPEC §3.2). Angka di halaman memakai koma desimal.

### 7.1 `lab-neuron` — Satu Neuron, Satu Garis (2D)

**Tujuan.** Pembaca merasakan dua cara pandang satu neuron sekaligus: peta warna keluaran dan garis keputusan.

**Yang harus disadari.**
- Vektor bobot selalu tegak lurus garis keputusan.
- Bias menggeser garis sejajar tanpa memutarnya.
- Mengalikan \((w,b)\) dengan konstanta positif tidak memindahkan garis, hanya mempertajam transisi.

**Data.** Tidak ada dataset; bidang \([-3,3]^2\). Opsional: dua awan titik "tantangan" (20 titik per kelas, `IMG.rng(21)`, pusat (−1, −1) dan (1, 1), simpangan 0,5).

**Algoritma.**
```text
untuk setiap piksel (x1, x2): z = w1*x1 + w2*x2 + b ; a = phi(z) ; warna = cmap(a)
garis: bila |w2| > 1e-9: x2 = (-b - w1*x1) / w2   ; selain itu bila |w1| > 1e-9: x1 = -b / w1 (vertikal)
p0 = (-b*w1, -b*w2) / (w1^2 + w2^2)                 # titik garis terdekat ke asal
panah bobot: dari p0 searah (w1, w2)/||w||, panjang tetap 1 satuan (label "w")
jarak garis ke asal = |b| / ||w|| ; jarak bertanda titik uji = z / ||w||
```

**Kontrol.**

| Kontrol | Rentang | Langkah | Default |
|---|---|---|---|
| w1 | −3…3 | 0,05 | 1 |
| w2 | −3…3 | 0,05 | 2 |
| b | −4…4 | 0,05 | −2 |
| aktivasi | linear, tangga, sigmoid, tanh, ReLU | — | sigmoid |
| skala c (kalikan w dan b) | 0,25…4 | 0,25 | 1 |
| titik uji | bisa diseret | — | (2, 1) |
| tampilkan | panah w, jarak, rumus | — | semua aktif |

**Visual.**
- Peta warna: divergen untuk linear dan tanh (biru negatif, putih 0, merah positif); sekuensial untuk sigmoid, ReLU, dan tangga.
- Garis tebal di \(z=0\); panah \(\mathbf w\); segmen putus-putus dari asal ke \(\mathbf p_0\) berlabel \(|b|/\lVert\mathbf w\rVert\).
- Kotak rumus hidup: "z = 1·2 + 2·1 + (−2) = 2 → σ(2) = 0,881".

**Vektor uji** (`lab_neuron.vektor_uji`):

| w | b | x | z | sigmoid | ReLU | tanh | jarak bertanda | jarak garis–asal | p0 |
|---|---|---|---|---|---|---|---|---|---|
| (1, 2) | −2 | (0, 0) | −2 | 0,119203 | 0 | −0,964028 | −0,894427 | 0,894427 | (0,4; 0,8) |
| (1, 2) | −2 | (2, 1) | 2 | 0,880797 | 2 | 0,964028 | 0,894427 | 0,894427 | (0,4; 0,8) |
| (1, 2) | −2 | (1; 0,5) | 0 | 0,5 | 0 | 0 | 0 | 0,894427 | (0,4; 0,8) |
| (1, 2) | 0 | (1; 0,5) | 2 | 0,880797 | 2 | 0,964028 | 0,894427 | 0 | (0, 0) |
| (−3, 1) | 1,5 | (0,5; 1) | 1 | 0,731059 | 1 | 0,761594 | 0,316228 | 0,474342 | (0,45; −0,15) |
| (0,5; −0,5) | 0,25 | (−1, 1) | −0,75 | 0,320821 | 0 | −0,635149 | −1,06066 | 0,353553 | (−0,25; 0,25) |

**Kasus tepi.**
- \(\mathbf w=(0,0)\): tidak ada garis; tampilkan "w = 0: keluaran konstan φ(b)".
- \(b=0\): garis melewati asal.
- c sangat besar: sigmoid mendekati tangga (jembatan ke perceptron).
- Aktivasi tangga di z = 0: pakai konvensi "1 bila z > 0".

### 7.2 `lab-fc-anatomi` — Anatomi Fully Connected Layer (3D)

**Tujuan.** Satu layer = banyak dot product serentak; shape dan biaya terbaca langsung.

**Yang harus disadari.**
- Setiap keluaran \(y_i\) adalah baris \(i\) dari W "ditempelkan" pada x.
- Jumlah parameter adalah \(in\cdot out+out\); biaya per contoh adalah \(in\cdot out\) MAC.
- Kolom j menunjukkan ke mana fitur j menyebar.

**Data.**
- Default (in = 3, out = 4) tetap: \(\mathbf x=[1;2;-1]\), \(W=[[0{,}5;-1;2];[1{,}5;0;-0{,}5];[-1;1;1];[0{,}2;0{,}3;-0{,}4]]\), \(\mathbf b=[0{,}1;-0{,}2;0;0{,}5]\). Dua baris pertama sama dengan contoh 3 → 2 di prosa.
- Ukuran lain: `IMG.rng(4)`, \(W_{ij}=\mathrm{round}(4(u-0{,}5))/2\in\{-1;-0{,}5;0;0{,}5;1\}\), \(x_j=\mathrm{round}(4(u-0{,}5))\in\{-2,\dots,2\}\), \(b_i=0\) (toggle "bias acak" memakai rumus yang sama dengan W). Urutan tarik RNG: W baris demi baris, lalu x, lalu b.

**Algoritma.** `y[i] = sum_j W[i][j]*x[j] + b[i]`. Mode batch: `Y[s][i] = sum_j X[s][j]*W[i][j] + b[i]`. Animasi baris i menampilkan suku-suku `W[i][j]*x[j]` satu per satu, jumlah berjalan, lalu `+ b[i]`.

**Kontrol.**

| Kontrol | Rentang | Default |
|---|---|---|
| in | 1…12 | 3 |
| out | 1…12 | 4 |
| batch B | 1…8 | 1 |
| mode sorot | baris (neuron) / kolom (fitur) | baris |
| bias | aktif/nonaktif | aktif |
| tombol | acak ulang (seed +1) | — |

**Visual (V3).**
- `v.heatPlane(W)` di tengah (out baris × in kolom, divergen).
- x berupa tumpukan kubus vertikal di kiri; b dan y berupa tumpukan kubus di kanan.
- Hover kubus y_i menyorot baris i dan membuka panel dot product. Hover kubus x_j (mode kolom) menyorot kolom j dan panah ke semua y.
- Label shape di setiap sisi: `x (3,)`, `W (4, 3)`, `b (4,)`, `y (4,)`. Mode batch: `X (B, 3)`, `Y (B, 4)`.
- Pembacaan: parameter, MAC = B·in·out, FLOP = 2·B·in·out, byte fp32 = 4·parameter.

**Vektor uji.**
- Default: y = [−3,4; 1,8; 0; 1,7]. Suku per baris: baris 0 [0,5; −2; −2] + 0,1; baris 1 [1,5; 0; 0,5] − 0,2; baris 2 [−1; 2; −1] + 0; baris 3 [0,2; 0,6; 0,4] + 0,5.
- Ukuran (parameter / MAC per contoh):
  - (3, 4) → 16 / 12
  - (3, 2) → 8 / 6
  - (2, 3) → 9 / 6
  - (64, 172) → 11.180 / 11.008 (stories260K `w1` tanpa bias: 11.008)
  - (768, 3072) → 2.362.368 / 2.359.296
  - (3072, 768) → 2.360.064 / 2.359.296
  - (768, 50257) → 38.647.633 / 38.597.376 (tanpa bias: 38.597.376)
  - (4096, 14336) → 58.734.592 / 58.720.256
- Batch: (3, 4) dengan B = 8 → 96 MAC.

**Kasus tepi.**
- in = 1: W adalah kolom; out = 1: W adalah baris (satu neuron, kembali ke `lab-neuron`).
- 12 × 12 = 144 sel masih terbaca. Batasi label angka bila sel < 18 px.

### 7.3 `lab-ruang-dilipat` — Ruang yang Dilipat (3D)

**Tujuan.** Melihat apa yang dilakukan Linear → ReLU → Linear pada seluruh bidang input, bukan hanya pada titik.

**Yang harus disadari.**
- Layer linear hanya memutar, meregangkan, dan memindahkan bidang: lembar tetap datar.
- ReLU melipat lembar ke sisi-sisi orthant positif.
- Sesudah lipatan, satu bidang datar cukup untuk memisahkan kelas yang sebelumnya melingkar.

**Data.** 300 titik: 150 "cakram" (kelas 0, biru) dengan \(r=0{,}35u_1\), \(\theta=2\pi u_2\), dan 150 "cincin" (kelas 1, oranye) dengan \(r=0{,}8+0{,}2u_1\), \(\theta=2\pi u_2\). Titik = \((r\cos\theta, r\sin\theta)\), `IMG.rng(11)`, urutan tarik \(u_1,u_2\) per titik, cakram dulu. Grid: garis \(x_1=c\) dan \(x_2=c\) untuk \(c\in\{-1{,}2; -0{,}9; \dots; 1{,}2\}\) (9 nilai), 60 sampel per garis.

**Jaringan (tetap; §3b).** \(W_1\) = baris [0; 1], [−0,866025; −0,5], [0,866025; −0,5]; \(b_1=-0{,}36\cdot\mathbf 1\); \(W_2=[1;1;1]\), \(b_2=-0{,}02\). Akurasi 100% pada cakram vs cincin.

**Algoritma.**
```text
S0(x) = (x1, x2, 0)                       # bidang input diletakkan di z = 0
S1(x) = W1 @ x + b1                       # (3,)  lembar datar miring di R^3
S2(x) = max(S1(x), 0)                     # lipatan ke sisi orthant positif
out(x) = W2 @ S2(x) + b2 ; kelas = out > 0
slider t in [0, 2]: k = floor(t) (maks 1), a = t - k
posisi(t) = (1 - a) * S_k + a * S_{k+1}
# untuk k = 1: (1-a)*z + a*max(z,0) = z - a*min(z,0)  -> komponen negatif menyusut ke 0 (animasi lipatan)
bidang keputusan (tampil saat t = 2): h1 + h2 + h3 = 0.02 di ruang S2
```

**Kontrol.**

| Kontrol | Nilai | Default |
|---|---|---|
| t | 0…2, langkah 0,01, tombol putar | 0 |
| aktivasi | ReLU / Leaky 0,1 / linear (tanpa lipatan) | ReLU |
| tampilkan | grid, titik, bidang keputusan, sisi orthant | semua aktif |
| kamera | orbit, reset | — |

**Visual (V3).**
- Sumbu h1, h2, h3. Tiga sisi orthant positif diarsir tipis. Titik berwarna kelas, garis grid abu-abu.
- Panel kecil 2D menampilkan bidang input asli dengan tiga garis lipatan (\(\mathbf w_k\cdot\mathbf x=0{,}36\)) membentuk segitiga.
- Hover titik menampilkan S1, S2, out, dan kelas.

**Mode "linear".** S2 = S1, jadi lembar tetap datar. Sebuah bidang di \(\mathbb R^3\) memotong lembar datar itu sepanjang satu garis, sehingga batasnya di ruang input selalu garis lurus dan tidak bisa memisahkan cakram dari cincin. Halaman cukup menampilkan teks ini, tanpa angka akurasi (belum dihitung).

**Vektor uji** (`lab_ruang_dilipat.vektor_uji`):

| x | S1 = W1x + b1 | S2 = ReLU | out | kelas |
|---|---|---|---|---|
| (0, 0) | (−0,36; −0,36; −0,36) | (0; 0; 0) | −0,02 | 0 |
| (0,3; 0,1) | (−0,26; −0,669808; −0,150192) | (0; 0; 0) | −0,02 | 0 |
| (0; 0,9) | (0,54; −0,81; −0,81) | (0,54; 0; 0) | 0,52 | 1 |
| (−0,8; −0,3) | (−0,66; 0,48282; −0,90282) | (0; 0,48282; 0) | 0,46282 | 1 |
| (0,6; −0,6) | (−0,96; −0,579615; 0,459615) | (0; 0; 0,459615) | 0,439615 | 1 |
| (0,36; 0) | (−0,36; −0,671769; −0,048231) | (0; 0; 0) | −0,02 | 0 |

**Kasus tepi.**
- Titik tepat di garis lipatan: \(S_1\) komponennya 0, sehingga lipatan "tidak terlihat" di titik itu.
- Mode Leaky 0,1: lembar tertekuk tetapi tidak dipipihkan; pemisahan tetap mungkin dengan bidang lain. Bidang keputusan bawaan tidak dijamin benar di mode ini, jadi sembunyikan.

### 7.4 `lab-mlp-playground` — MLP Playground (2D, training live)

**Tujuan.** Melatih MLP kecil di browser dan melihat bagaimana neuron tersembunyi menyusun batas keputusan.

**Yang harus disadari.**
- Neuron lapis pertama menggambar garis (peta aktivasinya berupa setengah bidang).
- Lapis berikutnya menggabungkan garis menjadi bentuk.
- Tanpa aktivasi, sedalam apa pun jaringannya, batasnya tetap garis.

**Library.** `NN.mlp([2, h…, 2], {act, out: 'linear', seed, init: 'he'})` lalu per langkah:
```text
net.zero(); Y = net.forward(X, n); r = NN.xent(Y, lab, 2); net.backward(r.grad); net.adam({lr})
```
Full batch 200 titik. Inisialisasi 'he': \(W\sim N(0, 2/fan_{in})\) untuk lapis tersembunyi, \(N(0,1/fan_{in})\) untuk lapis terakhir, bias 0. RNG = `IMG.rng(seed + 1)`.

**Data** (diadaptasi dari `tensorflow/playground` `src/dataset.ts`, Apache-2.0; koordinat dibagi 5; \(U(a,b)=a+(b-a)\cdot\)`rng.uniform()`):
- **XOR** (`IMG.rng(7)`, 200 titik): \(x=U(-5,5)\), lalu \(x \mathrel{+}= 0{,}3\) bila \(x>0\) selain itu \(-0{,}3\); \(y\) sama. Label 1 bila \(xy\ge0\). Titik = \((x/5, y/5)\).
- **Lingkaran** (`IMG.rng(8)`): 100 titik kelas 1 dengan \(r=U(0;2{,}5)\), \(a=U(0,2\pi)\), lalu 100 titik kelas 0 dengan \(r=U(3{,}5;5)\). Titik = \((r\sin a/5,\ r\cos a/5)\).
- **Spiral** (deterministik): untuk kelas 1 (\(\Delta=0\)) lalu kelas 0 (\(\Delta=\pi\)), \(i=1..100\): \(r=5i/100\), \(t=1{,}75\cdot2\pi\, i/100+\Delta\). Titik = \((r\sin t/5,\ r\cos t/5)\). Indeks dimulai dari 1, bukan 0 seperti aslinya, supaya tidak ada dua titik identik berlabel beda di pusat. Versi indeks-0 membuat loss minimum ln 2/100 = 0,0069 dan akurasi maksimum 99,5%.

**Kontrol.**

| Kontrol | Nilai | Default |
|---|---|---|
| dataset | XOR, lingkaran, spiral | XOR |
| hidden layer | 1, 2, 3 | sesuai preset |
| lebar | 2, 3, 4, 8, 16, 32 | sesuai preset |
| aktivasi | ReLU, tanh, sigmoid, SiLU, linear | sesuai preset |
| learning rate | 0,003; 0,01; 0,03; 0,1 | sesuai preset |
| seed | 0…9 | 0 |
| kecepatan | 1–20 langkah per frame | 5 |
| tombol | putar/jeda, satu langkah, reset | — |

**Preset teruji** (replika Python, 5 seed, float32; langkah sampai akurasi ≥ 99%, spiral ≥ 98%):

| Preset | Arsitektur | Aktivasi | lr | Hasil 5 seed | Langkah ke target |
|---|---|---|---|---|---|
| XOR | [2, 8, 2] | tanh | 0,03 | 5/5 | 53, 32, 74, 31, 48 |
| XOR (alternatif) | [2, 8, 2] | ReLU | 0,03 | 5/5 | 35, 48, 107, 29, 50 |
| Lingkaran | [2, 8, 2] | ReLU | 0,03 | 5/5 | 40, 14, 36, 29, 38 |
| Spiral | [2, 16, 16, 2] | ReLU | 0,01 | 5/5 | 192, 176, 140, 147, 149 |
| Spiral (alternatif) | [2, 16, 16, 2] | tanh | 0,01 | 5/5 | 214, 245, 294, 247, 231 |

**Konfigurasi "pelajaran"** (sengaja gagal):

| Konfigurasi | Hasil | Pelajaran |
|---|---|---|
| XOR [2, 2, 2] tanh/ReLU, 600 langkah | 0/5 (loss akhir 0,25–0,59) | terlalu sempit; dua garis lipatan hanya memberi paling banyak 4 wilayah |
| Lingkaran [2, 3, 2] ReLU, 600 langkah | 3/5 (dua seed macet di loss 0,362 dan 0,379) | tiga garis cukup secara teori (segitiga, lihat `lab-ruang-dilipat`), tetapi training bisa tersangkut |
| Spiral [2, 8, 2] ReLU lr 0,03, 1500 langkah | 0/5 (loss 0,43–0,59) | butuh lebih banyak lipatan dan kedalaman |
| Lingkaran [2, 8, 2] **linear** | 0/5; loss 0,6925, akurasi 0,53 | kolaps linear (§2.3) |

**Visual.**
- Kiri: peta batas keputusan (grid 64 × 64, dihitung ulang tiap 10 langkah) + titik data.
- Tengah: kurva loss (sumbu y log) dan akurasi.
- Kanan: *small multiples* peta aktivasi tiap neuron tersembunyi (grid 32 × 32; maksimal 16 per lapis, 2 lapis pertama) dengan skala warna per neuron.
- Tautan "bandingkan dengan TensorFlow Playground" (https://playground.tensorflow.org, masih bisa dibuka 2026-12-24).

**Vektor uji.**
- Inisialisasi seed 0, init 'he': baris 0 dan 1 \(W^{(1)}\) = [0,965974; 0,016606] dan [1,123104; −0,134353]. Sama untuk semua preset karena shape lapis pertama sama (2 → h).
- Data: XOR titik 0–2 = (−1,0366; −0,9361; 1), (1,0138; 0,4581; 1), (0,1029; −0,249; 0); jumlah label 1 = 104. Lingkaran titik 0 = (−0,0553; −0,0552; 1), titik 100 = (−0,6008; −0,5459; 0). Spiral titik 0 = (0,0011; 0,0099; 1), titik 99 = (−1,0; −0,0; 1), titik 100 = (−0,0011; −0,0099; 0).
- Loss seed 0 pada langkah 1 / 10 / 50 / 100 / 200:
  - XOR [2, 8, 2] tanh: 0,8785 / 0,6796 / 0,2875 / 0,0691 / 0,0321
  - Lingkaran [2, 8, 2] ReLU: 0,7585 / 0,5104 / 0,0982 / 0,0289 / 0,0095
  - Spiral [2, 16, 16, 2] ReLU lr 0,01: 0,7502 / 0,6595 / 0,6286 / 0,5443 / 0,0732
- Toleransi: urutan akumulasi `gemm` JS (Float32Array) berbeda dengan NumPy float32. Uji paritas memakai toleransi relatif 2% untuk loss di langkah ≤ 100 dan ±15% untuk "langkah ke target". Inisialisasi harus identik sampai 6 desimal.

**Kasus tepi.**
- lr 0,1 belum diuji untuk semua kombinasi; tandai "eksperimental".
- Aktivasi sigmoid dengan inisialisasi he bisa lambat (tidak diuji).
- Lebar 32 dengan 3 hidden layer = 2.274 parameter; jauh di bawah batas "puluhan ribu parameter" CURRICULUM §5.
- Kecepatan: satu langkah spiral [2, 16, 16, 2] ±0,5 ms di NumPy; target 200 langkah < 0,2 detik.

### 7.5 `lab-aktivasi` — Galeri Aktivasi (2D)

**Tujuan.** Membandingkan bentuk, turunan, dan daerah "berbahaya" (jenuh atau mati) tiap aktivasi.

**Yang harus disadari.**
- Sigmoid dan tanh jenuh di kedua sisi.
- ReLU mati di seluruh sisi negatif.
- GELU dan SiLU mulus, sedikit negatif, dan tidak pernah benar-benar mati.
- Menggeser distribusi pre-activation mengubah berapa banyak neuron yang berguna.

**Panel 1: kurva.**
- \(\varphi(z)\) dan \(\varphi'(z)\) untuk \(z\in[-6,6]\) (601 titik), bisa memilih beberapa fungsi.
- Slider slope Leaky α ∈ [0; 0,3], default 0,01 (bawaan PyTorch; jangan memakai 0,2 dari `NN.act('lrelu')` tanpa menyebutnya).
- Toggle GELU eksak/tanh dengan kurva selisih ×1000.

**Panel 2: histogram pre-activation.**
- 5.000 sampel \(z\sim N(\mu,\sigma^2)\) (`IMG.rng(3)`, Box–Muller) + kurva densitas eksak.
- Slider μ ∈ [−4, 4] (default 0), σ ∈ [0,1; 4] (default 1).
- Bacaan fraksi eksak:
  - ReLU mati = \(\Phi(-\mu/\sigma)\)
  - sigmoid jenuh = \(P(|z|>4{,}3565)\)
  - tanh jenuh = \(P(|z|>2{,}1783)\)
- Bacaan empiris dari sampel ditampilkan berdampingan.
- Daerah mati/jenuh diarsir pada histogram.

**Algoritma.** Rumus §2.4. GELU eksak membutuhkan erf. Aproksimasi Abramowitz–Stegun 7.1.26 di `NN` (galat ≤ 1,5 × 10⁻⁷) cukup; uji terhadap tabel di bawah dengan toleransi 1e-6.

**Vektor uji.**
- Tabel §2.4 (7 fungsi × 7 titik, nilai dan turunan).
- Fraksi histogram (`lab_aktivasi_hist.vektor_uji`):

Ambang eksak dari aturan "turunan < 5% turunan maksimum": tanh \(|z| > \operatorname{atanh}\sqrt{0{,}95} = 2{,}178272\); sigmoid \(|z| > 2\operatorname{atanh}\sqrt{0{,}95} = 4{,}356544\) (karena \(\sigma'(z)=\tfrac14(1-\tanh^2(z/2))\)). Tabel dihitung dengan ambang eksak ini (dikoreksi verifikasi 2026-12-24; versi lama memakai ambang salah 4,356456/2,178327).

| μ | σ | ReLU mati | sigmoid jenuh | tanh jenuh |
|---|---|---|---|---|
| 0 | 1 | 0,5 | 0,000013 | 0,029386 |
| −1 | 1 | 0,841345 | 0,000395 | 0,120085 |
| 2 | 1 | 0,02275 | 0,009223 | 0,429269 |
| 0 | 3 | 0,5 | 0,146451 | 0,467783 |
| −3 | 0,5 | 1,0 (0,999999999) | 0,003333 | 0,949856 |

**Kasus tepi.**
- σ = 0,1 menghasilkan histogram sempit; tetap batasi sumbu x pada [−6, 6].
- Turunan ReLU di z = 0 ditulis 0 (konvensi PyTorch), dengan catatan "secara matematis tidak terdefinisi".

### 7.6 `lab-kalkulator-layer` — Kalkulator Parameter & MAC (2D, kalkulator)

**Tujuan.** Membiasakan pembaca menghitung parameter, MAC, dan memori dari daftar layer, lalu menerapkannya pada model nyata.

**Yang harus disadari.**
- Parameter dan MAC per token hampir sama untuk layer FC (selisihnya hanya bias).
- Memori = parameter × byte per dtype.
- Unembedding model berkosakata besar setara beberapa lapis FFN.

**Algoritma.**
```text
untuk setiap baris (nama, in, out, bias, ulang n):
    p = n * (in*out + (bias ? out : 0)) ; mac = n * in*out
total_p = sum p ; mac_token = sum mac ; mac_total = mac_token * T ; flop = 2 * mac_total
memori[dtype] = total_p * byte[dtype]   (fp32 4, bf16 2, fp16 2, fp8 1, int8 1, int4 0,5) ; tampilkan MB = 1e6 byte
```
Pakai `BigInt` atau angka float64 dengan pembulatan tampilan. Semua total preset < 2⁵³, jadi float64 aman.

**Kontrol.**
- Tabel baris yang bisa ditambah/dihapus (nama, in, out, bias, ulang n).
- T (token/contoh) 1…1.000.000 (default 1).
- dtype (default bf16).
- Tombol preset.

**Preset** (`lab_kalkulator_layer.preset`; sumber `config.json` resmi, dibaca 2026-12-24):
1. FFN GPT-2 small (c_fc 768 → 3072 + bias; c_proj 3072 → 768 + bias)
2. Unembedding GPT-2 (768 → 50.257, tanpa bias)
3. FFN stories260K (w1, w3: 64 → 172; w2: 172 → 64; tanpa bias)
4. FFN Qwen3-0.6B (gate, up: 1024 → 3072; down: 3072 → 1024; tanpa bias; ulang 28 untuk semua lapis)
5. FFN Qwen3.8-27B (gate, up: 5120 → 17408; down: 17408 → 5120; ulang 64)
6. Unembedding Qwen3.8-27B (5120 → 248.320)

**Vektor uji.**

| Preset | Parameter | MAC/token | Memori bf16 |
|---|---|---|---|
| FFN GPT-2 | 4.722.432 | 4.718.592 | 9,44 MB |
| FFN GPT-2, T = 1024 | — | MAC total 4.831.838.208 | — |
| Unembedding GPT-2 | 38.597.376 | 38.597.376 | 77,19 MB |
| FFN stories260K | 33.024 | 33.024 | 0,066 MB |
| FFN Qwen3-0.6B × 28 | 264.241.152 | 264.241.152 | 528,48 MB |
| FFN Qwen3.8-27B × 1 | 267.386.880 | 267.386.880 | 534,77 MB |
| FFN Qwen3.8-27B × 64 | 17.112.760.320 | — | 34.225,52 MB (±34,2 GB) |
| Unembedding Qwen3.8-27B | 1.271.398.400 | 1.271.398.400 | 2.542,80 MB |

**Kasus tepi.**
- in atau out = 0 tidak valid.
- Bias pada layer tanpa bias (preset Qwen) mengubah parameter tetapi bukan MAC.
- Kotak "sumber dan tanggal" wajib menampilkan 2026-12-24 dan nama repo.

### 7.7 `lab-inspektur-layer` — Inspektur Layer pada Bobot Nyata (2D, aset nyata)

**Tujuan.** Membuka satu matriks hasil training dan membacanya: distribusi, neuron kuat, dan apa yang dideteksi neuron.

**Yang harus disadari.**
- Bobot hasil training bukan derau acak: ekor lebih tebal, norma baris bervariasi, dan ada arah dominan.
- Di lapis 0, baris bobot langsung "menunjuk" token yang dideteksi.
- Tidak semua neuron bersih; banyak yang campuran (pratinjau M42).

**Data.**
- Aset `stories260k` (Fase 0B; tidak perlu aset baru). Matriks: `layers.0.feed_forward.w1` (gate), shape (172, 64), tanpa bias. Offset di `stories260K.bin`: byte 379.420, 11.008 float32 (44.032 byte).
- Daftar token pengaktif teratas: **praterhitung** dari inferensi CPU (sidecar `lab_inspektur_layer.lapis`, ±15 KB untuk 2 lapis × 12 neuron).
- Korpus: 300 cerita yang dibangkitkan model sendiri, resep R01 (`numpy.random.default_rng(1948)`, suhu 1,0, maks 200 langkah, berhenti di BOS). Hasilnya 59.723 token, sama persis dengan hitungan R01. Teksnya tidak dikirim ke halaman.
- Aktivasi neuron j = \(z_j=W_1[j]\cdot\mathrm{RMSNorm}(\mathbf x)\), yaitu pre-activation gate sebelum SiLU dan perkalian dengan w3 (SwiGLU milik M12). Posisi BOS dikecualikan karena identik di semua cerita.

**Resep ekstraksi (untuk builder atau orchestrator).**
1. Baca header 7 × int32.
2. Lewati float sampai offset 94.848.
3. Ambil 172 × 64 float. Baris = neuron, karena urutan simpan llama2.c = `weight` PyTorch (out, in).
4. Untuk inferensi pakai forward §4.3 R01 atau `LM.run` dengan capture `resid_pre[0]` dan `attn_out[0]`: \(\mathbf x_{mid}=\) resid_pre + attn_out, lalu \(\mathbf z=W_1\,(\mathbf g\odot \mathbf x_{mid}/\sqrt{\mathrm{mean}(\mathbf x_{mid}^2)+10^{-5}})\), dengan \(\mathbf g\) = `rms_ffn_weight[0]`.

**12 neuron lapis 0.** Aturan pemilihan transparan: 6 neuron dengan konsentrasi token teratas tertinggi (indeks terkecil bila seri), ditambah 6 neuron acak (`numpy.random.default_rng(4)`, di luar 6 pertama). "Konsentrasi" = porsi token terbanyak di antara 50 aktivasi tertinggi. Token ditulis apa adanya; spasi di depan berarti awal kata. "Tebakan bobot" = 3 token dengan \(\big(\mathbf g\odot\mathrm{RMSNorm}(E_t)\big)\cdot W_1[j]\) terbesar.

| Neuron | Pilihan | Konsentrasi | Token di top-50 | Tebakan dari bobot saja | Contoh konteks [token] (z) |
|---|---|---|---|---|---|
| 1 | selektif | 1,00 | `i` 50 | `i`, `–`, `q` | " it even h[i]" (2,449) |
| 2 | selektif | 1,00 | `y` 50 | `y`, `u`, `e` | "vorite to[y]" (1,768) |
| 3 | selektif | 1,00 | `ot` 50 | `ot`, `ig`, `'` | "ghed and h[ot]" (2,696) |
| 9 | selektif | 1,00 | ` saw` 50 | ` saw`, `<0xC3>`, `]` | " something[ saw]" (2,04) |
| 10 | selektif | 1,00 | ` it` 50 | ` it`, `or`, ` sa` | "nd and watch[ it]" (1,89) |
| 12 | selektif | 1,00 | ` b` 50 | ` b`, `B`, ` B` | " a time, a little[ b]" (3,09) |
| 89 | acak | 0,64 | ` in` 32, ` do` 18 | ` do`, ` in`, ` o` | " a strong[ do]" (2,09) |
| 122 | acak | 0,78 | `my` 39, `y` 8, ` mom` 3 | `my`, ` mom`, `y` | "ed to a friendl[y]" (2,20) |
| 149 | acak | 1,00 | ` s` 50 | ` s`, `S`, ` fri` | "se with many[ s]" (3,36) |
| 158 | acak | 1,00 | `ar` 50 | `ar`, ` do`, `or` | " She rebe[ar]" (1,82) |
| 161 | acak | 1,00 | ` very` 50 | ` very`, ` so`, `Y` | "ouse. He was[ very]" (2,81) |
| 168 | acak | 0,58 | ` Lily` 29, ` Tim` 20, ` Timmy` 1 | ` Lily`, ` Tim`, ` Timmy` | " looked at[ Tim]" (2,29) |

Norma baris, 8 konteks teratas, dan nilai z lengkap per neuron ada di sidecar (`lab_inspektur_layer.lapis.0.neuron[*]`). Contoh norma baris: neuron 1 = 1,0901; neuron 2 = 0,6724; neuron 3 = 0,9634.

**Pembanding lapis 3** (sidecar memuat 12 neuron dengan aturan sama). Tebakan dari bobot saja hanya benar untuk 10/172 neuron. Contoh: neuron 124 hanya aktif pada ` upon` (konsentrasi 1,00, "Once[ upon]", z = 3,73), tetapi tebakan bobotnya `ver`, `it`, `ve`. Artinya neuron lapis dalam membaca konteks (" Once" sebelumnya), bukan token itu sendiri. Neuron acak lapis 3 jauh lebih campuran (konsentrasi 0,26–0,76).

**Statistik `w1` lapis 0** (vs matriks acak \(U(\pm1/8)\) ber-shape sama, yaitu inisialisasi bawaan `nn.Linear` untuk fan_in 64):

| Statistik | Terlatih | Acak |
|---|---|---|
| min / maks | −0,6792 / 0,6817 | ±0,125 |
| mean / std | −0,00025 / 0,1271 | ≈ 0 / 0,0722 |
| kurtosis | 4,2 | 1,8 |
| norma baris min / median / maks | 0,452 / 0,899 / 2,512 | 0,495 / 0,578 / 0,653 |
| nilai singular 1–5 | 4,739; 2,844; 2,689; 2,559; 2,452 | 1,485; 1,44; 1,421; 1,371; 1,357 |
| effective rank (entropi spektrum) | 58,5 | 60,7 |

Effective rank hampir sama, jadi jangan dijadikan pesan. Yang mencolok adalah nilai singular pertama dan sebaran norma. Histogram 40 bin pada rentang [−0,6817; 0,6817] ada di sidecar (`statistik_w1.histogram_40bin`).

**Kontrol.**
- Pilih lapis (0 atau 3 dengan daftar praterhitung; lapis lain hanya statistik bobot bila `LM` tersedia).
- Pilih neuron: klik baris heatmap atau batang norma; dropdown 12 neuron contoh.
- Urutkan baris heatmap: indeks / norma.
- Tampilkan pembanding acak (on/off).
- Kotak teks prompt opsional (bila `LM.run` tersedia).

**Visual.**
- Heatmap 172 × 64 (divergen simetris ±0,68).
- Histogram bobot dengan overlay distribusi uniform inisialisasi.
- 172 batang norma baris dengan pita acak 0,495–0,653.
- Panel neuron: 8 konteks teratas (token disorot), diagram batang token top-50, dan "tebakan dari bobot saja".
- Label sumber: "inferensi CPU stories260K (karpathy/tinyllamas, MIT), 2026-12-24".

**Vektor uji.**
- `W1[0][1, 0:4]` = [0,07754; 0,06826; 0,17428; −0,12219].
- Prompt "Once upon a time" → id [1, 403, 407, 261, 378]. z di posisi terakhir (token " time") untuk neuron [1, 2, 3, 9, 10, 12, 89, 122, 149, 158, 161, 168] = [0,3909; −0,2666; 0,1681; −0,3474; −0,2503; 0,1174; 0,3726; 1,392; −1,0862; 0,3524; 0,0154; −0,6748] (toleransi 1e-3; semua posisi ada di sidecar `vektor_uji_prompt.z_lapis0`).
- Token berikutnya teratas sesudah prompt itu: "," 0,9688 dan " there" 0,0287 (sama dengan R01; cek kewarasan `LM`).

**Kasus tepi.**
- Token byte `<0x0A>` ditampilkan sebagai "↵".
- Token berawalan spasi ditampilkan dengan penanda "␣".
- Neuron dengan z maksimum negatif tidak ada di 12 contoh, tetapi tangani bila pembaca memilih neuron lain secara bebas: tampilkan "neuron jarang aktif".

## 8. Spesifikasi gambar, diagram & storyboard video

Semua gambar digambar ulang sebagai SVG. Warna jenis layer mengikuti MEDIA-PLAN §6. Angka di gambar memakai koma desimal.

**G1 — Anatomi neuron buatan dengan angka contoh.**
- Dua lingkaran input \(x_1=2\), \(x_2=1\), dan satu simpul bias "1".
- Tiga panah ke simpul Σ, berlabel \(w_1=1\), \(w_2=2\), \(b=-2\). Tebal panah ∝ |bobot|; warna menurut tanda.
- Simpul Σ bertuliskan "1·2 + 2·1 + (−2) = 2" dan label "pre-activation z".
- Kotak aktivasi dengan kurva sigmoid mini dan titik di z = 2; keluaran \(a = 0{,}881\).
- Inset kanan: bidang 2D dengan garis \(x_1+2x_2=2\), panah \(\mathbf w=(1,2)\) dari titik (0,4; 0,8), dan titik input (2, 1) di sisi positif.
- Keterangan: "neuron = dot product + bias + aktivasi". Angka sama dengan vektor uji `lab-neuron` baris 2.

**G2 — Fully connected layer sebagai matriks × vektor.**
- Atas (tunggal): kisi W 4 × 3 berisi angka default `lab-fc-anatomi`, kolom x (3) di kanannya, "+" kolom b (4), "=" kolom y = [−3,4; 1,8; 0; 1,7].
- Label shape di setiap sisi: `W: (out, in) = (4, 3)`, `x: (3,)`, `b: (4,)`, `y: (4,)`. Panah kecil "in = 3" di sisi atas W dan "out = 4" di sisi kiri.
- Bawah (batch): `X (B, 3) @ Wᵀ (3, 4) + b (4,) → Y (B, 4)` dengan b di-broadcast (garis putus-putus menggandakan b ke tiap baris).
- Catatan kaki: "PyTorch menyimpan W sebagai (out, in) dan menghitung x @ W.T".

**G3 — Baris W = satu neuron; kolom W = satu fitur input.**
- Dua panel memakai W 4 × 3 yang sama.
- Kiri: baris 1 disorot, bertuliskan "neuron 1: pola yang dicari", dengan rumus \(y_1=W_{1,:}\cdot\mathbf x+b_1\).
- Kanan: kolom 2 disorot, bertuliskan "fitur x₂: pengaruhnya ke semua neuron", dengan rumus \(\mathbf y=\sum_j x_jW_{:,j}+\mathbf b\).
- Tambahan kecil: "kolom nol = fitur diabaikan".

**G4 — Tumpukan layer linear kolaps.**
- Baris atas: kotak "Linear W₁ (3→2)" → kotak "Linear W₂ (2→2)" → tanda "=" → satu kotak "Linear W′ (3→2)".
- Matriks numerik ditulis kecil: W′ = [[3,5; −1; 1]; [0,25; 1; −2,25]], b′ = [0,2; −0,2].
- Contoh x = [1; 2; −1] → [0,7; 4,3] di kedua jalur.
- Baris bawah: kotak ReLU disisipkan, tanda "≠", hasil [4,1; 0,9].
- Keterangan: "tanpa aktivasi, kedalaman tidak menambah kemampuan".

**Gambar tambahan W — Wilayah linear satu hidden layer ReLU di 2D** (untuk `s-geometri`). Spesifikasi meminta "pernyataan dan gambar" untuk jumlah maksimum wilayah linear tetapi tidak memberinya nomor G; spesifikasi gambar ini ditambahkan agent verifikasi.
- Empat panel kecil: n = 1, 2, 3, 4 garis lipatan dalam posisi umum di kotak \([-1,1]^2\). Setiap wilayah diberi warna dan nomor; jumlahnya 2, 4, 7, 11 = \(1+n+\binom n2\).
- Panel pembanding: 3 garis melalui satu titik memberi 6 wilayah; 2 garis sejajar ditambah 1 garis yang memotong keduanya juga memberi 6. Pesannya: maksimum hanya tercapai bila garis dalam posisi umum (tidak ada yang sejajar dan tidak ada tiga yang melalui satu titik).
- Panel n = 3 boleh memakai tiga garis `lab-ruang-dilipat` (\(\mathbf w_k\cdot\mathbf x = 0{,}36\)). Hasilnya 7 wilayah: segitiga tengah (pola aktif 000), 3 wilayah di sisi (satu neuron aktif), dan 3 wilayah di sudut (dua neuron aktif). Pola 111 tidak muncul, jadi \(2^3 = 8\) tidak tercapai.
- Sumber: rumus Zaslavsky (1975) seperti dikutip Pascanu dkk. 2013 (Prop. 1) dan Montúfar dkk. 2014 (§2.2). Gambar dibuat sendiri, bukan disalin dari paper.

**G5 — Galeri kurva aktivasi dan turunannya.**
- Enam panel kecil: sigmoid, tanh, ReLU, Leaky ReLU, GELU, SiLU, untuk z ∈ [−4, 4].
- Garis tegas = f, putus-putus = f′.
- Arsir merah muda untuk daerah jenuh sigmoid (|z| > 4,36) dan tanh (|z| > 2,18). Arsir abu untuk daerah ReLU mati (z < 0).
- Leaky digambar dengan α = 0,1 agar terlihat, berlabel "α diperbesar; bawaan PyTorch 0,01".
- Anotasi: σ′(0) = 0,25; tanh′(0) = 1; min GELU −0,170 di −0,75; min SiLU −0,278 di −1,28.
- Inset GELU eksak vs tanh: selisih ×1000. Kurvanya simetris (fungsi genap): dua lembah −0,47 di z ≈ ±2,7 dan tonjolan positif kecil di sekitar z = ±1 (nilai ×1000 tepat di z = ±1: +0,15).

**G6 — MLP sebagai graf dan sebagai rangkaian shape.**
- Atas: graf simpul–sisi MLP [3, 4, 4, 2], semua sisi digambar tipis; satu neuron lapis 1 disorot bersama 3 sisi masuknya ("satu baris W⁽¹⁾").
- Bawah: rangkaian `(B,4) → Linear(4,8) → (B,8) → ReLU → Linear(8,8) → (B,8) → GELU → Linear(8,3) → (B,3)`, dengan parameter di bawah tiap Linear: 40, 72, 27, total 139 (MLP kode pendamping).
- Keterangan: "lapis pertama menggambar garis, lapis berikutnya menggabungkannya".

**G7 — Peta anatomi LLM: semua FC disorot dan porsi parameternya.**
- Basis: peta anatomi kursus (M00).
- Alur: token → embedding (`wte`, 31,02%) → blok × 12 [LN → attention: QKV 17,09%, O 5,70% → LN → FFN: naik 22,78%, turun 22,76%] → LN akhir → unembedding (= `wte`, panah melengkung "bobot sama") → logit.
- Kotak FC berwarna "linear"; LN dan posisi abu-abu. wpe 0,63% dan LayerNorm 0,03% ditulis kecil.
- Batang bertumpuk di samping: "matriks FC = 99,34% dari 124.439.808".
- Sumber: `config.json` openai-community/gpt2, hitungan §2.8, "diadaptasi dari peta anatomi M00".
- Versi kecil (tanpa angka) dipakai di pembuka modul.

**G8 — Satu layer di empat tool (digambar ulang, bukan tangkapan layar).** Model: MLP [4, 8, 8, 3] kode pendamping.
- (A) **torchinfo**: tabel 5 baris (Linear 1-1 [16, 4] → [16, 8], 40, 640; ReLU; Linear 1-3 72, 1.152; GELU; Linear 1-5 27, 432) dengan catatan merah "Mult-Adds = 16 × parameter; termasuk bias".
- (B) **torchview**: kotak `input-tensor (2, 4)` → `Linear` → `ReLU` → `Linear` → `GELU` → `Linear` → `output-tensor (2, 3)`, dengan label shape di panah.
- (C) **Netron (ONNX)**: `x [batch, 4]` → `Gemm` (initializer bobot 8 × 4, bias 8; transB = 1) → `Relu` → `Gemm` → `Gelu` → `Gemm` → `logits`.
- (D) **TensorBoard**: histogram `0.weight` sebagai kurva distribusi bertumpuk per langkah (langkah 0 saja), rentang ±0,5 = ±1/√4.
- Keterangan: "tool menunjukkan angka dan graf, bukan geometri; lab kursus mengisi celah itu".

### Storyboard video kandidat `v-fc-layer` — "Satu layer linear: dari dot product sampai lipatan ruang" (90 detik)

| # | Durasi | Visual | Teks di layar / narasi | Data |
|---|---|---|---|---|
| 1 | 0–12 dtk | satu neuron: x = (2, 1), w = (1, 2), b = −2; suku-suku muncul satu per satu | "Satu neuron = jumlah berbobot + bias. 1·2 + 2·1 − 2 = 2" | vektor uji `lab-neuron` |
| 2 | 12–25 dtk | bidang 2D, garis \(x_1+2x_2=2\), panah w; b digeser → garis bergeser sejajar | "w menentukan arah garis, b menggesernya" | b: −2 → 0 → 1,5 |
| 3 | 25–42 dtk | empat neuron bertumpuk menjadi kisi W 4 × 3; baris menyala bergantian | "Satu layer = banyak dot product serentak. y = Wx + b" | default `lab-fc-anatomi`, y = [−3,4; 1,8; 0; 1,7] |
| 4 | 42–55 dtk | dua kotak Linear menyatu menjadi satu | "Tanpa aktivasi, dua layer = satu layer" | W′ dan b′ §2.3 |
| 5 | 55–75 dtk | 3D: lembar input dipetakan miring, lalu dilipat ReLU ke sisi orthant | "Aktivasi melipat ruang" | jaringan `lab-ruang-dilipat`, t: 0 → 2 |
| 6 | 75–90 dtk | bidang keputusan memotong lembar terlipat; cakram dan cincin terpisah; kilas balik ke peta anatomi LLM | "Lipatan inilah yang membuat kelas terpisah. LLM = ribuan layer seperti ini." | akurasi 100%; 99,34% parameter GPT-2 adalah matriks FC |

## 9. Kesalahan umum, miskonsepsi & tips debugging

### 9.1 Miskonsepsi wajib

| Miskonsepsi | Yang benar | Bukti di modul ini | Bagian |
|---|---|---|---|
| "Neuron buatan meniru neuron otak." | Hanya terinspirasi: \(\varphi(\mathbf w\cdot\mathbf x+b)\) tanpa spike, tanpa waktu, tanpa dendrit aktif, dan dilatih dengan backprop. | definisi §2.1; kotak batas analogi | `s-neuron` |
| "Menumpuk banyak layer linear membuat model lebih kuat." | Tanpa aktivasi, hasilnya tetap satu layer linear; rank bahkan bisa turun. | W′ dan b′ numerik §2.3; lingkaran [2, 8, 2] linear macet di loss 0,6925 (5/5 seed) | `s-geometri` |
| "Weight `nn.Linear` berukuran (in, out)." | `(out, in)`; forward = x @ W.T. Pengecualian yang membingungkan: HF GPT-2 `Conv1D` menyimpan (in, out). | `nn.Linear(3, 2).weight.shape` = (2, 3); `mlp.c_fc.weight` HF = (768, 3072); Gemm ONNX `transB=1` | `s-fc-layer` |
| "Universal approximation berarti MLP mudah mempelajari fungsi apa pun." | Teorema hanya menjamin keberadaan; tanpa batas ukuran yang kecil, tanpa jaminan optimisasi, tanpa jaminan generalisasi. | XOR [2, 2, 2] gagal 5/5; lingkaran [2, 3, 2] 3/5; Hornik 1991 bahkan tidak mencakup ReLU | `s-mlp` |
| "Satu neuron menyimpan satu konsep." | Sebagian neuron tampak bersih, banyak yang campuran (polisemantik). Representasi bisa tersebar di banyak neuron (superposition, M42). | lapis 0 stories260K: neuron 168 aktif untuk " Lily" dan " Tim", neuron 89 untuk " in" dan " do"; lapis 3: konsentrasi neuron acak 0,26–0,76 | `s-melihat-layer` |

### 9.2 Kesalahan umum lain

- **Lupa aktivasi di antara layer** (misalnya `nn.Sequential(nn.Linear(2,8), nn.Linear(8,2))`): model diam-diam linear.
- **Memberi aktivasi pada layer keluaran klasifikasi** (ReLU sebelum `cross_entropy`): logit negatif terpotong.
- **Memberi softmax lalu `F.cross_entropy`**: loss salah tanpa error (M03).
- **Menghitung MAC dengan torchinfo untuk input (B, T, d)**: kurang T kali (144 vs 640 pada uji).
- **Menganggap `parameters()` = ukuran berkas**: metadata safetensors GPT-2 memuat buffer (137.022.720 vs 124.439.808; FACTS), dan bobot yang berbagi hanya dihitung sekali oleh `named_parameters(remove_duplicate=True)`.
- **Hook yang tidak dilepas**: setiap eksekusi ulang sel menambah hook baru dan rekaman ganda.
- **GELU tidak cocok dengan referensi GPT-2** karena memakai `approximate='none'`; selisihnya ≤ 4,7 × 10⁻⁴ per elemen tetapi bisa terakumulasi.
- **`torch.onnx.export` tanpa `external_data=False`**: berkas `.onnx.data` tertinggal saat dipindahkan, lalu Netron gagal memuat bobot.

### 9.3 Tips debugging (aturan praktis)

1. **Error shape `addmm: mat1 and mat2 shapes cannot be multiplied (AxB and CxD)`.** B harus sama dengan C. Ingat bahwa CxD adalah \(W^\top\) = (in, out). Cetak `x.shape` dan `layer.weight.shape` sebelum forward.
2. **Error dtype `mat1 and mat2 must have the same dtype`.** Data integer atau float64 masuk ke layer float32: pakai `.float()`, atau `.double()` pada model.
3. **Cek kewarasan parameter:** `sum(p.numel() for p in model.parameters())` harus sama dengan hitungan tangan \(\sum(in\cdot out+out)\).
4. **Cek dead ReLU:** pasang forward hook pada modul ReLU, lalu `(act == 0).all(dim=0)` untuk neuron yang mati di satu batch, atau `(act > 0).float().mean(0)` untuk fraksi aktif per neuron.
5. **Cek skala sinyal:** RMS pre-activation per lapis lewat hook. Menyusut terus berarti vanishing; membesar terus berarti exploding (M05).
6. **Cocokkan dengan NumPy:** implementasi ulang `X @ W.T + b` pada bobot yang sama. Selisih harus ≈ 1e-16 (float64) atau ≈ 1e-7 (float32), seperti `mlp_torch.py`.
7. **Graf tidak muncul di torchview:** periksa `shutil.which("dot")`; paket Python `graphviz` saja tidak cukup.

## 10. Bank soal kuis

1. Sebuah neuron punya \(\mathbf w=(2,-1)\), \(b=0{,}5\), dan input \(\mathbf x=(1,3)\). Berapa \(z\) dan keluaran ReLU-nya?
   - Opsi: (A) z = −0,5; ReLU 0 · (B) z = 0,5; ReLU 0,5 · (C) z = −1,5; ReLU 0 · (D) z = 5,5; ReLU 5,5
   - Jawaban: indeks 0.
   - Penjelasan: \(z = 2\cdot1 + (-1)\cdot3 + 0{,}5 = -0{,}5\). ReLU dari bilangan negatif adalah 0.
2. Berapa jumlah parameter `nn.Linear(768, 3072)`?
   - Opsi: (A) 2.359.296 · (B) 2.362.368 · (C) 3.072 · (D) 4.722.432
   - Jawaban: indeks 1.
   - Penjelasan: \(768\cdot3072 + 3072 = 2.362.368\). Opsi A lupa bias; opsi D adalah FFN GPT-2 lengkap (dua layer).
3. Apa shape `nn.Linear(3, 2).weight`?
   - Opsi: (A) (3, 2) · (B) (2, 3) · (C) (2,) · (D) (3,)
   - Jawaban: indeks 1.
   - Penjelasan: PyTorch menyimpan bobot sebagai (out_features, in_features); setiap baris adalah satu neuron.
4. Berapa MAC satu forward `Linear(1024, 4096)` tanpa bias pada batch 8 contoh?
   - Opsi: (A) 4.194.304 · (B) 33.554.432 · (C) 67.108.864 · (D) 8.392.704
   - Jawaban: indeks 1.
   - Penjelasan: MAC = B · in · out = 8 · 1024 · 4096 = 33.554.432. FLOP ≈ dua kali lipatnya (opsi C).
5. Dua layer linear tanpa aktivasi: \(W_1\) berukuran (64, 768) dan \(W_2\) berukuran (768, 64). Pernyataan mana yang benar tentang gabungannya?
   - Opsi: (A) setara satu layer 768 → 768 berrank paling banyak 64 · (B) lebih kuat dari layer 768 → 768 mana pun · (C) setara layer 64 → 64 · (D) tidak bisa ditulis sebagai satu layer
   - Jawaban: indeks 0.
   - Penjelasan: \(W_2W_1\) berukuran 768 × 768 tetapi rank-nya ≤ 64. Kolaps linear plus bottleneck rank.
6. Mengapa \(\mathbf w\) tegak lurus garis keputusan \(\mathbf w\cdot\mathbf x+b=0\)?
   - Opsi: (A) karena b = 0 · (B) karena untuk dua titik p, q di garis berlaku \(\mathbf w\cdot(\mathbf p-\mathbf q)=0\) · (C) karena ‖w‖ = 1 · (D) hanya berlaku untuk sigmoid
   - Jawaban: indeks 1.
   - Penjelasan: selisih dua titik di garis adalah vektor arah garis, dan dot product-nya dengan w nol. Ini berlaku untuk b berapa pun dan aktivasi apa pun.
7. Satu hidden layer berisi 5 neuron ReLU dengan input 2D. Berapa jumlah maksimum wilayah linear?
   - Opsi: (A) 10 · (B) 16 · (C) 32 · (D) 6
   - Jawaban: indeks 1.
   - Penjelasan: \(1 + n + \binom n2 = 1 + 5 + 10 = 16\) (garis dalam posisi umum). 32 = 2⁵ hanya tercapai bila semua pola aktif mungkin, dan itu mustahil dengan 5 garis di bidang.
8. Berapa \(\sigma'(0)\) untuk sigmoid, dan berapa \(\tanh'(0)\)?
   - Opsi: (A) 0,5 dan 1 · (B) 0,25 dan 1 · (C) 0,25 dan 0,5 · (D) 1 dan 1
   - Jawaban: indeks 1.
   - Penjelasan: \(\sigma'=\sigma(1-\sigma)=0{,}5\cdot0{,}5=0{,}25\); \(\tanh'=1-\tanh^2(0)=1\).
9. Teorema mana yang mencakup ReLU?
   - Opsi: (A) Hornik 1991 (aktivasi bounded dan nonconstant) · (B) Leshno dkk. 1993 (iff bukan polinomial) · (C) Cybenko 1989 (sigmoidal kontinu) · (D) tidak satu pun
   - Jawaban: indeks 1.
   - Penjelasan: ReLU tidak bounded dan tidak sigmoidal, tetapi locally bounded, piecewise continuous, dan bukan polinomial, jadi tercakup Leshno dkk. 1993.
10. Apa arti universal approximation bagi praktik?
    - Opsi: (A) MLP satu hidden layer selalu mudah dilatih untuk fungsi apa pun · (B) ada MLP yang mendekati fungsi kontinu di domain kompak sedekat apa pun, tetapi ukuran, cara menemukan bobot, dan generalisasinya tidak dijamin · (C) MLP dalam selalu lebih baik dari MLP dangkal · (D) aktivasi tidak penting
    - Jawaban: indeks 1.
    - Penjelasan: teorema keberadaan. Bukti empiris di lab: XOR dengan 2 neuron gagal dilatih pada 5/5 seed.
11. GPT-2 small: d = 768, FFN 4d, vocab 50.257, unembedding berbagi dengan embedding. Berapa parameter FFN satu blok dan unembedding?
    - Opsi: (A) 4.722.432 dan 38.597.376 · (B) 4.718.592 dan 38.647.633 · (C) 2.362.368 dan 50.257 · (D) 9.437.184 dan 77.194.752
    - Jawaban: indeks 0.
    - Penjelasan: \(768\cdot3072+3072+3072\cdot768+768 = 4.722.432\); \(768\cdot50.257=38.597.376\) (tanpa bias). Opsi B salah menghitung bias; opsi D adalah FLOP, bukan parameter.
12. Dengan bias nol, Anda mengalikan semua bobot MLP ReLU dengan 4. Apa yang terjadi pada himpunan neuron yang mati untuk satu batch input?
    - Opsi: (A) bertambah empat kali · (B) tidak berubah; hanya besar aktivasi yang berubah · (C) semua neuron mati · (D) tidak ada lagi yang mati
    - Jawaban: indeks 1.
    - Penjelasan: ReLU homogen positif, \(\mathrm{ReLU}(cz)=c\,\mathrm{ReLU}(z)\) untuk c > 0, jadi tanda setiap pre-activation tidak berubah. Eksperimen §2.4: fraksi mati identik untuk skala 0,5–2.

## 11. Latihan & rancangan kode pendamping

### 11.1 Latihan

1. **Hitung tangan, lalu cek (15 menit).** Untuk `nn.Linear(3, 2)` dengan W dan b contoh §2.2, hitung keluaran untuk x = [0; 1; 3] (jawaban: [5,1; −1,7]), lalu tulis tiga baris PyTorch untuk memeriksanya. Lanjutan: hitung W′ dan b′ jika ditambah layer kedua \(W_2=[[1,2],[-1,0{,}5]]\), \(\mathbf b_2=[0{,}5;0]\). Jawaban W′ dan b′ ada di §2.3.
2. **XOR dengan tangan (20 menit).** Dengan `mlp_dari_nol.py`, temukan bobot lain (bukan yang di §2.5) yang menyelesaikan XOR dengan 2 neuron ReLU. Gambar keempat titik di ruang \(\mathbf h\) dan jelaskan mengapa sekarang terpisah garis. Petunjuk: \(h_1=\mathrm{ReLU}(x_1-x_2)\), \(h_2=\mathrm{ReLU}(x_2-x_1)\), \(\hat y=h_1+h_2\).
3. **Inspeksi neuron mati (20 menit).** Modifikasi `inspect_layer.py`: buat MLP 8 lapis × 256 dengan `nn.Linear` bawaan, pasang hook pada setiap ReLU, dan hitung fraksi neuron yang nol untuk semua 2.048 input acak. Bandingkan dengan tabel §2.4 (sekitar separuh di lapis 8; angka persis bergantung seed). Lalu ulangi dengan `nn.init.kaiming_normal_` dan bias nol. Ini forward saja, tanpa training.

### 11.2 Rancangan berkas `code/`

| Berkas | Tujuan | Antarmuka | Tingkat verifikasi | Keluaran yang diharapkan |
|---|---|---|---|---|
| `code/mlp_dari_nol.py` | forward NumPy: layer, aktivasi, MLP, hitung parameter/MAC | `linear(X, W, b)`, `relu`, `sigmoid`, `silu`, `gelu`, `gelu_tanh`, `mlp_forward(X, layers, act, simpan)`, `jumlah_parameter(layers)`, `jumlah_mac(layers, batch)`; menulis `mlp_bobot.npz` | [dijalankan] | §4.1 (y = [−3,4; 1,8], XOR [0 1 1 0], parameter 139) |
| `code/mlp_torch.py` | model sama dengan `nn.Linear`/`nn.Sequential`; mencocokkan keluaran | `buat_mlp(sizes, act)`; membaca `mlp_bobot.npz` | [dijalankan] | selisih ≤ 3e-17 (float64), parameter 139 |
| `code/inspect_layer.py` | `named_parameters`, forward hook, torchinfo | skrip; menerima seed | [dijalankan] | tabel parameter, fraksi nol ReLU ≈ 0,598 (seed 0), tabel torchinfo dengan Mult-Adds 640/1.152/432 |
| `code/export_netron.py` | ekspor ONNX satu berkas untuk Netron | skrip; butuh `onnx` dan `onnxscript` | [dijalankan] | `mlp_m04.onnx` 7.258 byte, opset 20, node Gemm/Relu/Gemm/Gelu/Gemm |

Catatan:
- Ukuran berkas ONNX bisa berbeda beberapa byte antar versi exporter. Uji sebaiknya memeriksa daftar node dan shape initializer, bukan ukurannya.
- `inspect_layer.py` boleh ditambah opsi `--torchview` (butuh Graphviz) dan `--torchlens` (`torchlens.trace`) sebagai bonus. Keduanya [dijalankan] di riset.

### 11.3 Berkas `project/`

M04 tidak memiliki berkas `project/` (`"project": []` di spesifikasi). Fungsi `linear`/MLP versi `llm_mini` ditulis oleh pemilik berkas model (M13). Kode pendamping M04 cukup berada di `modules/m04-neuron-mlp/code/`.

## 12. Video YouTube terverifikasi

Semua video diverifikasi dengan `tools/yt-verify.mjs` pada 2026-12-24: oEmbed 200, playability OK, embeddable. Transkrip tidak terbaca (YouTube meminta PO token), jadi kecocokan dinilai dari judul, deskripsi, dan chapter.

| ID | Judul persis | Kanal | Durasi | Tanggal | Bahasa | Bagian | Alasan cocok | Bukti |
|---|---|---|---|---|---|---|---|---|
| aircAruvnKk | But what is a neural network? \| Deep learning chapter 1 | 3Blue1Brown | 18:40 | 2017-10-05 | Inggris (banyak subtitle) | `s-neuron`, `s-fc-layer` | neuron, layer, bobot dan bias, notasi matriks, ReLU vs sigmoid; dirujuk spesifikasi | chapter "2:42 What are neurons?", "11:34 Counting weights and biases", "13:26 Notation and linear algebra", "17:03 ReLU vs Sigmoid" |
| 9-Jl0dxWQs8 | How might LLMs store facts \| Deep Learning Chapter 7 | 3Blue1Brown | 22:42 | 2024-08-31 | Inggris (subtitle id tersedia) | `s-fc-di-llm`, pratinjau M12/M42 | MLP di dalam Transformer, hitung parameter, superposition | chapter "6:07 Inside a multilayer perceptron", "15:38 Counting parameters", "17:04 Superposition" |
| CqOfi41LfDw | The Essential Main Ideas of Neural Networks | StatQuest with Josh Starmer | 18:54 | 2020-08-30 | Inggris | `s-mlp` | membangun kurva ("squiggle") dari potongan aktivasi; intuisi aproksimasi | chapter "7:54 Creating a squiggle from curved lines" |
| 0QczhVg5HaI | Why Neural Networks can learn (almost) anything | Emergent Garden | 10:30 | 2022-03-12 | Inggris | `s-mlp` (universal approximation) | intuisi aproksimasi universal; deskripsi menautkan TensorFlow Playground dan PDF Hornik dkk. | deskripsi: "Universal Function Approximation: Proof: …Hornik.pdf", "Neural network playground" |
| hfMk-kjRv4c | I Tried Coding a Neural Network to Identify Doodles | Sebastian Lague | 54:50 | 2022-08-12 | Inggris | `s-neuron`, `s-geometri` (menit 2:39–12:42 saja) | batas keputusan, bobot, bias, hidden layer, aktivasi divisualkan langsung | chapter "2:39 The decision boundary", "3:49 Weights", "5:42 Biases", "6:45 Hidden layers", "9:57 Activation functions" |

Kandidat yang lolos verifikasi tetapi tidak dipakai: `VMj-3S1tku0` (Andrej Karpathy, micrograd, 2:25:52). Isinya terutama backprop, jadi lebih cocok untuk M05.

## 13. Referensi

**Paper dan buku** (metadata dicek lewat Crossref atau arXiv API pada 2026-12-24):
- McCulloch, W. S. & Pitts, W. (1943). A logical calculus of the ideas immanent in nervous activity. *Bulletin of Mathematical Biophysics* 5(4):115–133. https://doi.org/10.1007/BF02478259 [dicek: Crossref]
- Rosenblatt, F. (1958). The perceptron: A probabilistic model for information storage and organization in the brain. *Psychological Review* 65(6):386–408. https://doi.org/10.1037/h0042519 [dicek: Crossref]
- Minsky, M. & Papert, S. (1969). *Perceptrons*. MIT Press. (buku; tidak dibuka; dipakai hanya sebagai rujukan sejarah, bukti XOR ditulis sendiri di §2.1)
- Hornik, K., Stinchcombe, M. & White, H. (1989). Multilayer feedforward networks are universal approximators. *Neural Networks* 2(5):359–366. https://doi.org/10.1016/0893-6080(89)90020-8 [dicek: Crossref]
- Cybenko, G. (1989). Approximation by superpositions of a sigmoidal function. *Mathematics of Control, Signals, and Systems* 2(4):303–314. https://doi.org/10.1007/BF02551274 [dicek: Crossref + abstrak Semantic Scholar]
- Hornik, K. (1991). Approximation capabilities of multilayer feedforward networks. *Neural Networks* 4(2):251–257. https://doi.org/10.1016/0893-6080(91)90009-T [dicek: Crossref + abstrak dari salinan PDF https://web.njit.edu/~usman/courses/cs677_spring21/hornik-nn-1991.pdf]
- Leshno, M., Lin, V. Ya., Pinkus, A. & Schocken, S. (1993). Multilayer feedforward networks with a nonpolynomial activation function can approximate any function. *Neural Networks* 6(6):861–867. https://doi.org/10.1016/S0893-6080(05)80131-5 [dicek: Crossref + abstrak dari PDF https://pinkus.net.technion.ac.il/files/2021/02/neural.pdf]
- Barron, A. R. (1993). Universal approximation bounds for superpositions of a sigmoidal function. *IEEE Trans. Information Theory* 39(3):930–945. https://doi.org/10.1109/18.256500 [dicek: Crossref]
- Nair, V. & Hinton, G. E. (2010). Rectified Linear Units Improve Restricted Boltzmann Machines. ICML 2010. https://www.cs.toronto.edu/~hinton/absps/reluICML.pdf [dicek: URL hidup, PDF]
- Glorot, X., Bordes, A. & Bengio, Y. (2011). Deep Sparse Rectifier Neural Networks. AISTATS, PMLR 15. https://proceedings.mlr.press/v15/glorot11a.html [dicek]
- Pascanu, R., Montúfar, G. & Bengio, Y. (2013). On the number of response regions of deep feed forward networks with piece-wise linear activations. arXiv:1312.6098. https://arxiv.org/abs/1312.6098 [dicek: PDF, Proposition 1]
- Montúfar, G., Pascanu, R., Cho, K. & Bengio, Y. (2014). On the Number of Linear Regions of Deep Neural Networks. arXiv:1402.1869. https://arxiv.org/abs/1402.1869 [dicek: PDF §2.2]
- Hendrycks, D. & Gimpel, K. (2016). Gaussian Error Linear Units (GELUs). arXiv:1606.08415. https://arxiv.org/abs/1606.08415 [dicek: abstrak]
- Telgarsky, M. (2016). Benefits of depth in neural networks. arXiv:1602.04485. https://arxiv.org/abs/1602.04485 [dicek: arXiv API]
- Elfwing, S., Uchibe, E. & Doya, K. (2017). Sigmoid-Weighted Linear Units for Neural Network Function Approximation in Reinforcement Learning. arXiv:1702.03118. https://arxiv.org/abs/1702.03118 [dicek: arXiv API]
- Ramachandran, P., Zoph, B. & Le, Q. V. (2017). Searching for Activation Functions. arXiv:1710.05941. https://arxiv.org/abs/1710.05941 [dicek: abstrak]
- Lu, L., Shin, Y., Su, Y. & Karniadakis, G. E. (2019). Dying ReLU and Initialization: Theory and Numerical Examples. arXiv:1903.06733. https://arxiv.org/abs/1903.06733 [dicek: arXiv API]
- Shazeer, N. (2020). GLU Variants Improve Transformer. arXiv:2002.05202. https://arxiv.org/abs/2002.05202 [dicek: arXiv API] (untuk M12)
- Geva, M., Schuster, R., Berant, J. & Levy, O. (2021). Transformer Feed-Forward Layers Are Key-Value Memories. EMNLP 2021. arXiv:2012.14913. https://arxiv.org/abs/2012.14913 [dicek: abs + komentar "EMNLP 2021"]
- Elhage, N. dkk. (2022). Toy Models of Superposition. arXiv:2209.10652. https://transformer-circuits.pub/2022/toy_model/index.html [dicek] (pratinjau M42)

**Dokumentasi dan repositori:**
- PyTorch `torch.nn.Linear`: https://docs.pytorch.org/docs/stable/generated/torch.nn.Linear.html [dicek: URL hidup; isi diambil dari docstring dan source torch 2.16.0 terpasang]
- PyTorch ONNX exporter: https://docs.pytorch.org/docs/stable/onnx_export.html [dicek: URL hidup]
- PyTorch issue #57109 (alasan `a=sqrt(5)`): https://github.com/pytorch/pytorch/issues/57109 [dicek]
- Netron README: https://github.com/lutzroeder/netron [dicek: raw README]
- torchinfo: https://github.com/TylerYep/torchinfo · torchview: https://github.com/mert-kurttutan/torchview · TorchLens: https://github.com/johnmarktaylor91/torchlens · Treescope: https://github.com/google-deepmind/treescope · Model Explorer: https://github.com/google-ai-edge/model-explorer · TensorBoard: https://github.com/tensorflow/tensorboard (versi dari paket terpasang; status dari sidecar R00 `katalog_tool_viewer`)
- TensorFlow Playground: https://playground.tensorflow.org [dicek] · sumber dataset https://raw.githubusercontent.com/tensorflow/playground/master/src/dataset.ts [dicek]
- `config.json` resmi: https://huggingface.co/openai-community/gpt2/raw/main/config.json [dicek] · https://huggingface.co/Qwen/Qwen3-0.6B/raw/main/config.json [dicek] · https://huggingface.co/Qwen/Qwen3.8-27B/raw/main/config.json [dicek] · metadata https://huggingface.co/api/models/karpathy/tinyllamas [dicek: lisensi MIT]
- Nielsen, M. *Neural Networks and Deep Learning*, bab 1 http://neuralnetworksanddeeplearning.com/chap1.html [dicek] dan bab 4 (bukti visual universalitas) http://neuralnetworksanddeeplearning.com/chap4.html [dicek]
- 3Blue1Brown, lesson *But what is a Neural Network?*: https://www.3blue1brown.com/lessons/neural-networks [dicek]

**Cara membaca paper terpenting.**
- **Cybenko (1989).** Baca abstrak dan pernyataan Theorem 2 (fungsi sigmoidal kontinu). Lewati bukti analisis fungsional (Hahn–Banach, teorema representasi Riesz) kecuali sudah akrab. Yang perlu dibawa pulang: bentuk \(\sum_j\alpha_j\sigma(\mathbf y_j^\top\mathbf x+\theta_j)\) persis MLP satu hidden layer dengan keluaran linear, dan teorema ini tidak menyebut berapa N.
- **Leshno dkk. (1993).** Paper pendek. Baca abstrak, bagian 1 (latar: ringkasan hasil Hornik), dan pernyataan teorema utama. Perhatikan dua hal: syarat "bukan polinomial" adalah syarat perlu sekaligus cukup, dan peran threshold (bias). Ini argumen kuat mengapa bias diperlukan.
- **Montúfar dkk. (2014).** Baca §2.2 (jaringan dangkal: rumus Zaslavsky) dan gambar lipatan ruang di §2.3. Bagian maxout dan bukti teorema boleh dilewati. Gambar konsep "melipat ruang input" di paper ini adalah inspirasi `lab-ruang-dilipat` (digambar ulang, bukan disalin).
- **Hendrycks & Gimpel (2016).** Baca definisi GELU, motivasi probabilistiknya (input dikalikan peluang \(\Phi(x)\) bahwa ia "lolos"), dan dua aproksimasinya. Bagian eksperimen cukup dibaca sekilas: angka tahun 2016 pada tugas kecil.
- **Geva dkk. (2021).** Untuk jembatan ke M12. Baca bagian 1–3: baris matriks FFN pertama sebagai "key", kolom matriks kedua sebagai "value". Ini perluasan langsung dari "baris W = detektor pola" di modul ini.

## 14. Glosarium modul

- **Neuron**: unit komputasi \(a=\varphi(\mathbf w\cdot\mathbf x+b)\); satu baris matriks bobot beserta bias dan aktivasinya.
- **Bobot**: parameter pengali tiap input pada neuron; dalam layer membentuk matriks \(W\) berbentuk (out, in) di PyTorch.
- **Bias**: parameter tambahan per neuron yang menggeser ambang. Secara geometris ia menggeser hyperplane tanpa memutarnya, dan diperlukan agar teorema universal approximation berlaku (Leshno dkk. 1993).
- **Fully connected layer**: layer tempat setiap neuron keluaran terhubung ke semua fitur input; \(\mathbf y=W\mathbf x+\mathbf b\) (`nn.Linear`). Disebut juga dense atau linear layer.
- **Pre-activation**: nilai \(z=\mathbf w\cdot\mathbf x+b\) sebelum fungsi aktivasi.
- **Fungsi aktivasi**: fungsi nonlinear \(\varphi\) yang dipasang setelah layer linear; tanpanya tumpukan layer kolaps menjadi satu layer linear.
- **ReLU**: \(\max(0,z)\); turunannya 1 untuk z > 0 dan 0 untuk z < 0 (PyTorch: 0 di z = 0).
- **GELU**: \(z\,\Phi(z)\) (Hendrycks & Gimpel 2016); `nn.GELU(approximate='none'|'tanh')`; GPT-2 memakai versi tanh (`gelu_new`).
- **SiLU**: \(z\,\sigma(z)\), disebut juga Swish (β = 1); dipakai di dalam FFN bergerbang (SwiGLU) model gaya Llama dan Qwen.
- **Dead ReLU**: neuron ReLU yang pre-activation-nya negatif untuk semua input yang relevan, sehingga keluaran dan gradiennya selalu nol.
- **MLP**: multilayer perceptron; rangkaian fully connected layer dengan aktivasi di antaranya.
- **Hidden layer**: layer di antara input dan keluaran yang aktivasinya tidak langsung diamati sebagai keluaran.
- **Universal approximation**: hasil teoretis bahwa MLP dengan satu hidden layer dan aktivasi yang memenuhi syarat dapat mendekati fungsi kontinu di domain kompak sedekat apa pun bila neuronnya cukup banyak; hanya menjamin keberadaan.
- **Forward pass**: perhitungan keluaran dari input dengan melewatkannya lapis demi lapis.
- **Parameter**: angka yang dipelajari model (bobot dan bias); jumlahnya untuk satu layer FC adalah \(in\cdot out+out\).
- **MAC**: multiply–accumulate, satu perkalian + satu penjumlahan. Satu layer FC butuh \(in\cdot out\) MAC per contoh (≈ \(2\cdot in\cdot out\) FLOP).
- **Hook**: fungsi yang didaftarkan ke modul PyTorch dan otomatis dipanggil saat forward (atau backward), misalnya `register_forward_hook` untuk merekam aktivasi.
- **Hyperplane**: himpunan \(\{\mathbf x:\mathbf w\cdot\mathbf x+b=0\}\); garis di 2D dan bidang di 3D. Vektor \(\mathbf w\) tegak lurus padanya.

Istilah tambahan yang dipakai modul ini (tidak dimiliki modul lain menurut OWNERSHIP; bila bentrok, ikuti OWNERSHIP):
- **Transformasi affine**: \(\mathbf x\mapsto W\mathbf x+\mathbf b\), yaitu bagian linear ditambah translasi.
- **Wilayah linear**: daerah ruang input tempat jaringan ReLU berperilaku sebagai satu fungsi affine.
- **Saturasi**: daerah aktivasi dengan turunan mendekati nol (sigmoid/tanh untuk |z| besar).
- **Logit**: keluaran layer terakhir sebelum softmax (istilah milik M03; disebut di sini hanya sebagai tautan).

## 15. Catatan ketidakpastian & koreksi

### 15.1 Belum terverifikasi atau sengaja dibatasi
- Venue Montúfar dkk. 2014 (NIPS 2014) dan Pascanu dkk. 2013 (ICLR 2014) tidak tercantum di metadata arXiv yang dibaca, sehingga dikutip sebagai arXiv saja.
- Minsky & Papert (1969) tidak dibuka. Klaim di halaman dibatasi pada "membahas batas perceptron satu lapis"; bukti XOR ditulis sendiri.
- Tampilan antarmuka Netron, TensorBoard, dan Model Explorer tidak dilihat (tidak ada browser yang dibuka). G8 digambar dari struktur graf yang diverifikasi (node ONNX, keluaran torchinfo/torchview), bukan dari tangkapan layar.
- Model Explorer hanya diintrospeksi; perintahnya belum dijalankan sampai server menyala.
- Waktu training lab di browser belum diukur. Angka 0,5 ms per langkah adalah NumPy; JavaScript bisa lebih lambat atau lebih cepat.
- Konfigurasi playground dengan lr 0,1 dan aktivasi sigmoid tidak diuji.
- Porsi FFN Qwen3.8-27B (±62%) memakai total 27,8 miliar dari R00 (metadata HF, termasuk encoder visi). Dicek ulang agent verifikasi: `safetensors.total` di API HF = 27.781.427.952, jadi porsinya 61,6%. Angka ini tetap perkiraan karena basisnya memuat encoder visi; hitungan parameter lengkap model itu milik M20.
- Angka dead ReLU (54% di lapis 8) hanya berlaku untuk setelan eksperimen (8 × 256, input N(0, I), 2.048 sampel, 3 seed) dan seed riset. Replika verifikasi dengan seed lain memberi 47,0% (bawaan) dan 4,17% (He, b = 0) di lapis 8, jadi yang aman ditulis adalah polanya, bukan angkanya.
- Daftar token pengaktif bergantung pada korpus (teks hasil sampel model itu sendiri). Pada teks TinyStories asli urutannya bisa berbeda; teks itu tidak dipakai karena berlisensi CDLA-Sharing-1.0.

### 15.2 Koreksi dan catatan terhadap spesifikasi, FACTS, dan pramuka
1. **Spesifikasi `s-fc-di-llm` "FFN \(d\to4d\to d\)"** benar untuk GPT-2 saja. Model modern memakai SwiGLU tiga matriks dengan rasio lain: Qwen3-0.6B 3,0; Qwen3.8-27B 3,4; stories260K 2,69. Tulis "GPT-2: d → 4d → d; model modern: lihat M12".
2. **Angka wajib spesifikasi terkonfirmasi:** FFN GPT-2 satu blok 4.722.432 dan unembedding 38.597.376.
3. **Netron dan GGUF.** Pramuka S4 dan R00 menulis GGUF di antara format yang didukung Netron. README resmi hari ini menempatkan GGUF (dan MLIR, JAX, RKNN, ncnn, MNN, PaddlePaddle, scikit-learn) di daftar **eksperimental**.
4. **Atribusi SiLU.** Spesifikasi menulis "Ramachandran dkk. (2017) Swish/SiLU". Dokumentasi resmi PyTorch menyatakan nama SiLU pertama kali dipakai di paper GELU (Hendrycks & Gimpel 2016), lalu Elfwing dkk. 2017 dan Ramachandran dkk. 2017. "Swish" adalah nama dari Ramachandran dkk.
5. **Hornik 1991 tidak mencakup ReLU** (syarat bounded). Untuk ReLU, kutip Leshno dkk. 1993. Hasil pencarian web sekunder menyatakan abstrak Hornik 1991 hanya tentang aktivasi mulus; abstrak asli (dibaca dari PDF) membantahnya.
6. **FACTS §2 (torch 2.16 menghapus `torch.jit`).** Benar untuk API publik (`hasattr(torch.jit, "trace")` = False). Namun `torch.onnx.export(..., dynamo=False)` dan `SummaryWriter.add_graph` masih berjalan memakai `torch.jit._trace` internal dengan peringatan usang. Builder jangan menulis "TensorBoard add_graph tidak bisa dipakai".
7. **Paket ONNX dan viewer tidak ada di venv** sebelum riset ini, padahal `torch.onnx.export` (default `dynamo=True`) membutuhkan `onnx` + `onnxscript`. Sudah dipasang (hanya tambahan, sesudah dry-run): onnx 1.24.0, onnxscript 0.7.2, onnx-ir 1.2.0, ml-dtypes 0.7.0, protobuf 7.37.1, tensorboard 2.22.0, treescope 0.1.11, torchlens 3.0.3, ai-edge-model-explorer 0.2.0 + dependensi. **Orchestrator perlu memperbarui `tools/requirements-venv.txt` dan `.work/venv-packages.txt`.**
8. **TorchLens.** Semua contoh lama `log_forward_pass` tidak berlaku di 3.0.3; pakai `torchlens.trace`.
9. **torchinfo Mult-Adds** tidak sama dengan definisi MAC kursus: bias ikut dihitung, dan hanya dimensi pertama keluaran yang dikalikan. Bila halaman menampilkan tabel torchinfo, beri catatan.
10. **Library `NN` (AI Image)**: `lrelu` memakai slope 0,2, sedangkan bawaan PyTorch 0,01. Inisialisasi `'he'` memakai \(N(0,1/fan_{in})\) untuk lapis terakhir.
11. **Dead ReLU vs skala bobot (deliverable 7).** Dengan bias nol, skala bobot tidak mengubah fraksi neuron mati. Spesifikasi lab dan prosa harus menyertakan bias agar efek skala terlihat (tabel §2.4).
12. **Spiral TensorFlow Playground** memuat dua titik identik berlabel beda di pusat (indeks 0). Resep kursus memulai indeks dari 1.

### Log verifikasi (24 December 2026)

Agent verifikasi independen. Alat: `inspect` dan source paket di venv, Python (hitung ulang), PyPI JSON, API dan `config.json` Hugging Face, API GitHub, arXiv API, ar5iv, Crossref API, raw README Netron, `tools/yt-verify.mjs`. Skrip: `.work/scratch/verifikasi-M04/cek.py` dan `cek2.py`.

| # | Klaim | Vonis | Sumber | Perubahan |
|---|---|---|---|---|
| 1 | Versi venv: Python 3.12.10, torch 2.16.0+cpu, transformers 5.27.1, numpy 2.5.5, torchinfo 1.8.0, torchview 0.2.7, netron 9.4.1, onnx 1.24.0, onnxscript 0.7.2, tensorboard 2.22.0, treescope 0.1.11, torchlens 3.0.3, ai-edge-model-explorer 0.2.0 | benar | `importlib.metadata` di venv | — |
| 2 | Signature `nn.Linear`, `ReLU`, `GELU`, `SiLU`, `Sequential`, `named_parameters`, `register_forward_hook`, `F.silu`; docstring `F.linear` | benar | `inspect.signature` dan docstring torch 2.16.0 | — |
| 3 | `reset_parameters`: `kaiming_uniform_(a=√5)`, bias \(U(\pm1/\sqrt{fan_{in}})\), komentar issue #57109; gain √(1/3) = 0,57735; std keluaran teori 0,5818 dan 0,5777 | benar | `inspect.getsource` + hitung ulang | — |
| 4 | Docstring `kaiming_uniform_` memuat `w.shape = [fan_out, fan_in]` | benar | docstring torch 2.16.0 | — |
| 5 | Signature `torch.onnx.export` (default `dynamo=True`, `external_data=True`) dan teks peringatan "Starting in PyTorch 2.9 …" | benar | `inspect` + source `torch/onnx/__init__.py` | — |
| 6 | Ekspor ONNX MLP [4, 8, 8, 3]: 7.258 byte, opset 20, Gemm/Relu/Gemm/Gelu/Gemm, Gemm `transB=1` | benar | dijalankan ulang | — |
| 7 | Error `approximate='erf'`; `hasattr(torch.jit, "trace")` = False | benar | dijalankan ulang | — |
| 8 | torchinfo: signature `summary`; baris `self.macs += self.output_size[0] * cur_params`; Mult-Adds 640/1.152/432; input (2, 5, 8) → 144 | benar | source + dijalankan ulang | — |
| 9 | torchinfo 1.8.0 rilis 2023-05-14; torchview 0.2.7 rilis 2025-04-22, commit terakhir 2026-02-26 | benar | PyPI JSON; API GitHub | ditambah ke §2.7 |
| 10 | netron 9.4.1 rilis 2026-12-18; API Python `start/serve/stop/wait/widget`; teks CLI `--help`; `--version` → 9.4.1 | benar | PyPI JSON; `inspect`; `netron.exe --help` | — |
| 11 | Daftar format Netron (didukung vs eksperimental; GGUF dan MLIR eksperimental) | benar | raw README `lutzroeder/netron` | — |
| 12 | TorchLens 3.0.3 rilis 2026-11-09; `torchlens.trace` ada | benar | PyPI JSON; introspeksi | — |
| 13 | Signature `torchview.draw_graph` dan `model_explorer.visualize_pytorch`; Treescope `render_array`/`render_to_html` ada | benar | `inspect` | — |
| 14 | Lisensi tiap tool (diminta spesifikasi, belum ada di catatan) | celah | metadata PyPI; API GitHub | ditambah ke §2.7 |
| 15 | Tabel nilai dan turunan 7 aktivasi × 7 titik | benar | autograd float64, dijalankan ulang | — |
| 16 | max \|GELU − GELU_tanh\| = 4,73 × 10⁻⁴ di z ≈ −2,70 | benar tetapi kurang lengkap: puncak kembar di ±2,70 (selisihnya fungsi genap) | grid 10⁻⁵ di [−8, 8] | §0, §2.4, G5 menulis ±2,70 |
| 17 | min GELU −0,169971 (z ≈ −0,7518); min SiLU −0,278465 (−1,2785); min GELU′ −0,128904 (−√2); min SiLU′ −0,099839 (−2,3994) | benar | dijalankan ulang | — |
| 18 | Ambang jenuh di sidecar 4,356456 (sigmoid) dan 2,178327 (tanh) | **salah**; benar 4,356544 = 2·atanh√0,95 dan 2,178272 = atanh√0,95 | bentuk tertutup + Python | sidecar dan §7.5 dikoreksi; bentuk tertutup ditambah di §2.4 |
| 19 | Fraksi histogram `lab_aktivasi_hist` (mis. tanh 0,029382; 0,120074; 0,429248) | **salah** (galat ≤ 1,1 × 10⁻⁵, akibat ambang salah) | `math.erfc` dengan ambang eksak | 8 angka dikoreksi di §7.5 dan sidecar |
| 20 | Contoh 3 → 2 (tunggal dan batch), W′ dan b′, jalur ReLU [4,1; 0,9], softmax/CE 0,005486 / 0,005501 / 5,2055, default `lab-fc-anatomi` | benar | dijalankan ulang | — |
| 21 | Vektor uji `lab-neuron` dan `lab-ruang-dilipat` (sampel 7 baris) | benar | dijalankan ulang | — |
| 22 | GPT-2: `config.json` (768, 12, 1024, 50257, `gelu_new`, `n_inner` kosong); FFN 4.722.432; unembedding 38.597.376; total 124.439.808; FC 123.614.976 = 99,34%; porsi per bagian; MAC per token 123.532.032 | benar | config.json HF + hitung ulang | — |
| 23 | GPT-2 HF: `Conv1D` (768, 2304)/(768, 768)/(768, 3072)/(3072, 768), `NewGELUActivation`, `lm_head` (50257, 768) tanpa bias dan berbagi dengan `wte` | benar | introspeksi transformers 5.27.1 | — |
| 24 | Qwen3-0.6B: config (1024, 3072, 28, vocab 151.936, tie true, `attention_bias` false); repo HF dibuat 2025-04-27; Apache-2.0 | benar | config.json + API HF | — |
| 25 | Qwen3.8-27B: repo ada, dibuat 2026-08-05, Apache-2.0, `Qwen3_5ForConditionalGeneration`; text_config 5120/17408/64 (48 linear + 16 full), vocab 248.320, tie false; visi `gelu_pytorch_tanh`; total 27,8 miliar | benar (`safetensors.total` = 27.781.427.952 → FFN 61,6%) | config.json + API HF | §15.1 diberi angka persis |
| 26 | `Qwen3MLP` dan `Qwen3_5MLP`: gate/up/down `bias=False`, `down_proj(act_fn(gate_proj(x)) * up_proj(x))` | benar | source transformers 5.27.1 | — |
| 27 | Preset FFN (Qwen3-0.6B, Qwen3.8-27B, stories260K), unembedding 1.271.398.400, tabel memori MB | benar | hitung ulang | — |
| 28 | Kutipan Montúfar dkk. 2014 §2.2 dan Pascanu dkk. 2013 Prop. 1; barisan 2, 4, 7, …, 56 | benar | ar5iv (arXiv 1402.1869, 1312.6098); hitung ulang | gambar tambahan W di §8 |
| 29 | Bibliografi Cybenko 1989, Hornik 1991, Leshno dkk. 1993, Barron 1993, Hornik–Stinchcombe–White 1989, Rosenblatt 1958, McCulloch & Pitts 1943 (jurnal, volume, nomor, halaman) | benar | Crossref API | — |
| 30 | arXiv ID, judul, penulis, tahun 10 paper; Telgarsky COLT 2016; Geva dkk. EMNLP 2021 | benar | arXiv API | — |
| 31 | Kutipan abstrak Hendrycks & Gimpel; Ramachandran dkk. +0,9% (Mobile NASNet-A) dan +0,6% (Inception-ResNet-v2) | benar | arXiv API | — |
| 32 | Docstring `nn.SiLU`: SiLU "originally coined" di paper GELU | benar | docstring torch 2.16.0 | — |
| 33 | stories260K: 1.056.540 byte, header, offset 379.420, `W1[1,0:4]`, std 0,1271, min/maks, norma baris, nilai singular, kurtosis 4,2 | benar | dibaca ulang dari berkas | — |
| 34 | Dead ReLU 8 × 256 di lapis 8: 54% (bawaan) dan 7,68% (He, b = 0) | sebagian: pola benar, angka bergantung seed (replika 47,0% dan 4,17%) | replika torch seed 0–2 | dilunakkan di §0, §2.4, §11.1, §15.1, Fakta lintas modul |
| 35 | Kotak 2D: 8,48% mati dan 8,34% selalu aktif | **salah-presisi**: nilai eksak 1/12 = 8,33% untuk keduanya (simetris) | penurunan analitik + Monte Carlo 10⁶ | §2.4 dan sidecar dikoreksi |
| 36 | Enam video (`aircAruvnKk`, `9-Jl0dxWQs8`, `CqOfi41LfDw`, `0QczhVg5HaI`, `hfMk-kjRv4c`, `VMj-3S1tku0`): judul, kanal, durasi, tanggal, chapter | benar (semua lolos) | `tools/yt-verify.mjs` | — |
| 37 | Library `NN` (AI Image): `lrelu` slope 0,2; `init` bawaan `'he'` | benar | `../AI Image/assets/js/lib/nn.js` | — |
| 38 | Lisensi `karpathy/tinyllamas` MIT; TensorFlow Playground Apache-2.0 | benar | API HF; API GitHub | — |

Celah cakupan yang ditutup: lisensi dan tanggal rilis tool (§2.7) dan spesifikasi gambar wilayah linear (§8, gambar tambahan W). Tidak diulang karena anggaran, tetap dengan label asli riset: replika `lab-mlp-playground` (langkah ke target, loss per langkah, data contoh), 12 neuron dan tebakan bobot (121/172 vs 10/172), korpus 59.723 token, vektor uji prompt "Once upon a time", ukuran berkas Treescope/torchview, dan tabel dead ReLU selain baris bawaan dan He b = 0.

### Fakta lintas modul
- `nn.Linear(in, out)` di torch 2.16.0 menyimpan `weight` berbentuk (out, in); `reset_parameters` menginisialisasi bobot dan bias dari U(−1/√in, 1/√in) (`kaiming_uniform_(a=√5)`, gain √(1/3)); std keluaran ≈ 0,577 × RMS input — source torch 2.16.0 terpasang + pengukuran [mesin], 2026-12-24
- GPT-2 small: FFN satu blok 4.722.432 parameter; unembedding 768 × 50.257 = 38.597.376 (berbagi dengan `wte`); semua matriks FC termasuk `wte` = 123.614.976 = 99,34% dari 124.439.808 — config.json openai-community/gpt2 + hitungan, 2026-12-24
- transformers 5.27.1 memodelkan GPT-2 dengan `Conv1D` berbobot (in, out) (`c_fc` = (768, 3072)); `lm_head` = `nn.Linear` (50257, 768) yang berbagi bobot dengan `wte`; aktivasi `NewGELUActivation` (`activation_function: "gelu_new"` = GELU tanh) — introspeksi [mesin] + config.json resmi, 2026-12-24
- Selisih maksimum GELU eksak vs aproksimasi tanh PyTorch = 4,73 × 10⁻⁴ di z ≈ −2,70; min GELU −0,169971 (z ≈ −0,7518); min SiLU −0,278465 (z ≈ −1,2785) — torch 2.16.0 float64 [mesin], 2026-12-24
- `torch.onnx.export` (torch 2.16.0) default `dynamo=True`, `external_data=True` (menulis `.onnx` + `.onnx.data`); butuh onnx + onnxscript; `nn.Linear` → ONNX `Gemm` dengan `transB=1`, `nn.GELU` → `Gelu` (opset 20) — uji [mesin], 2026-12-24
- Venv bersama sejak 2026-12-24 juga memuat onnx 1.24.0, onnxscript 0.7.2, tensorboard 2.22.0, treescope 0.1.11, torchlens 3.0.3, ai-edge-model-explorer 0.2.0 (dipasang riset M04 sesudah dry-run hanya-tambahan) — uv pip [mesin], 2026-12-24
- torchinfo 1.8.0: Mult-Adds Linear = `output_size[0]` × jumlah parameter (bias ikut; dimensi T diabaikan: input (2, 5, 8) ke Linear(8, 8) → 144, MAC sebenarnya 640) — source + uji [mesin], 2026-12-24
- TorchLens 3.0.3: API tangkap = `torchlens.trace(model, x)`; `log_forward_pass` menghasilkan `FacadeTeachingError` — uji [mesin], 2026-12-24
- Netron 9.4.1 mendukung ONNX, TensorFlow Lite, PyTorch, torch.export, ExecuTorch, TorchScript, TensorFlow, Core ML, OpenVINO, Keras, Caffe, Darknet, Safetensors, NumPy; GGUF, MLIR, JAX, RKNN, ncnn, MNN, PaddlePaddle, scikit-learn masih eksperimental — README github.com/lutzroeder/netron, 2026-12-24
- Jumlah maksimum wilayah linear jaringan ReLU satu hidden layer dengan n neuron dan n₀ input = Σ_{j=0}^{n₀} C(n, j); di 2D 1 + n + C(n, 2) — Montúfar dkk. 2014 §2.2 (arXiv 1402.1869) + cek numerik [mesin], 2026-12-24
- Hornik 1991 mensyaratkan aktivasi bounded dan nonconstant (tidak mencakup ReLU); Leshno dkk. 1993: aproksimasi universal iff aktivasi bukan polinomial (mencakup ReLU; threshold/bias wajib) — abstrak PDF asli, 2026-12-24
- stories260K: `w1` lapis 0 berbentuk (172, 64) di offset byte 379.420; token pengaktif teratas bisa ditebak dari bobot saja untuk 121/172 neuron lapis 0 vs 10/172 di lapis 3 — inferensi CPU [mesin], 2026-12-24
- Korpus 300 cerita stories260K (default_rng(1948), suhu 1,0, maks 200 langkah) direproduksi independen: 59.723 token, sama dengan R01 — inferensi CPU [mesin], 2026-12-24
- Qwen3.8-27B `text_config`: hidden 5120, intermediate 17408, 64 lapis (48 linear_attention + 16 full_attention), vocab 248.320, tidak berbagi embedding, tanpa expert; repo HF dibuat 2026-08-05, Apache-2.0; FFN SwiGLU 64 lapis = 17.112.760.320 parameter — config.json + API HF, 2026-12-24
- Qwen3-0.6B: hidden 1024, intermediate 3072, 28 lapis, vocab 151.936, `tie_word_embeddings: true`; repo HF dibuat 2025-04-27, Apache-2.0 — config.json + API HF, 2026-12-24
- MLP ReLU 8 × 256 dengan inisialisasi bawaan `nn.Linear` kehilangan sekitar separuh neuron (nol untuk semua input; 47–54% tergantung seed) di lapis 8 sejak inisialisasi; dengan bias nol fraksi mati tidak bergantung skala bobot — eksperimen forward [mesin], 2026-12-24
