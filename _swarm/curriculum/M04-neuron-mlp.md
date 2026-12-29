# M04 — Neuron, Fully Connected Layer & MLP

```json
{
  "code": "M04",
  "slug": "neuron-mlp",
  "title": "Neuron, Fully Connected Layer & MLP",
  "short": "Fully connected layer & MLP",
  "part": "p1",
  "level": "Dasar",
  "minutes": 180,
  "prereq": ["M02"],
  "wave": 1,
  "scope": "Anatomi satu neuron dan satu fully connected layer (y = Wx + b): shape, parameter, geometri, aktivasi, MLP, dan cara melihat isi layer dengan tool viewer. Menunjukkan bahwa hampir semua parameter LLM adalah matriks layer semacam ini.",
  "anchors": ["s-neuron", "s-fc-layer", "s-geometri", "s-aktivasi", "s-mlp", "s-output-loss", "s-melihat-layer", "s-fc-di-llm"],
  "labs": [
    { "id": "lab-neuron", "title": "Satu Neuron, Satu Garis", "kind": ["2D"] },
    { "id": "lab-fc-anatomi", "title": "Anatomi Fully Connected Layer", "kind": ["3D"] },
    { "id": "lab-ruang-dilipat", "title": "Ruang yang Dilipat", "kind": ["3D"] },
    { "id": "lab-mlp-playground", "title": "MLP Playground", "kind": ["2D", "training live"] },
    { "id": "lab-aktivasi", "title": "Galeri Aktivasi", "kind": ["2D"] },
    { "id": "lab-kalkulator-layer", "title": "Kalkulator Parameter & MAC", "kind": ["2D", "kalkulator"] },
    { "id": "lab-inspektur-layer", "title": "Inspektur Layer pada Bobot Nyata", "kind": ["2D", "aset nyata"] }
  ],
  "terms": ["Neuron", "Bobot", "Bias", "Fully connected layer", "Pre-activation", "Fungsi aktivasi", "ReLU", "GELU", "SiLU", "Dead ReLU", "MLP", "Hidden layer", "Universal approximation", "Forward pass", "Parameter", "MAC", "Hook", "Hyperplane"],
  "fns": ["torch.nn.Linear", "torch.nn.functional.linear", "torch.nn.ReLU", "torch.nn.GELU", "torch.nn.SiLU", "torch.nn.Sequential", "torch.nn.Module", "torch.nn.Module.named_parameters", "torch.nn.Module.register_forward_hook", "torchinfo.summary", "torchview.draw_graph", "torch.onnx.export", "netron"],
  "assets": ["stories260k"],
  "project": [],
  "videos": ["v-fc-layer"]
}
```

**Pertanyaan pemandu.** Apa yang sebenarnya dilakukan satu layer \(y = Wx + b\), dan bagaimana kita bisa "melihat" isinya?

Pemilik kursus meminta bagian ini dibuat sangat rinci. Fully connected layer adalah batu bata LLM: tabel embedding, proyeksi Q/K/V, FFN, dan unembedding semuanya matriks semacam ini. Modul ini membedah satu layer dari empat sudut (angka, shape, geometri, tampilan di tool) sampai pembaca bisa menggambar dan menghitungnya sendiri.

## Tujuan belajar
1. Menghitung keluaran satu neuron dan menjelaskannya sebagai detektor pola (dot product dengan vektor bobot) dan sebagai hyperplane pemisah.
2. Menulis fully connected layer dalam bentuk matriks, menyebut shape setiap tensor (konvensi `nn.Linear`: weight berukuran `(out, in)`), dan menghitung jumlah parameter serta MAC.
3. Menjelaskan makna baris W (satu neuron) dan kolom W (pengaruh satu fitur input).
4. Membuktikan bahwa tumpukan layer linear tanpa aktivasi sama dengan satu layer linear, dan menunjukkan bagaimana aktivasi "melipat" ruang.
5. Membandingkan sigmoid, tanh, ReLU, Leaky ReLU, GELU, dan SiLU: rumus, turunan, saturasi, dead ReLU, dan alasan LLM memakai GELU/SiLU.
6. Menyusun MLP, menyatakan teorema universal approximation beserta batasnya, dan menyelesaikan XOR.
7. Memeriksa layer nyata: heatmap dan histogram bobot, aktivasi per neuron lewat hook, ringkasan `torchinfo`, graf `torchview`, dan Netron.
8. Menunjukkan semua tempat fully connected layer muncul di dalam Transformer dan menghitung porsinya terhadap total parameter.

## Outline
1. `s-neuron` Neuron buatan: jumlah berbobot, bias, aktivasi. Dua cara pandang: detektor pola dan garis keputusan. Catatan singkat tentang batas analogi dengan neuron biologis.
2. `s-fc-layer` Dari satu neuron ke satu layer: \(y = Wx + b\). Shape, bentuk batch \(Y = XW^\top + b\), parameter \(in \cdot out + out\), MAC. Baris vs kolom W.
3. `s-geometri` Layer linear sebagai transformasi affine ruang. Bukti kolaps tumpukan linear. Aktivasi memecah ruang menjadi wilayah linear.
4. `s-aktivasi` Galeri aktivasi, turunan, saturasi, dead ReLU, pilihan di LLM modern.
5. `s-mlp` MLP: lebar vs kedalaman, representasi bertingkat, XOR, universal approximation dan mengapa itu tidak menjamin mudah dilatih.
6. `s-output-loss` Layer keluaran: logit → softmax → cross-entropy untuk klasifikasi; MSE untuk regresi.
7. `s-melihat-layer` Cara melihat isi layer: heatmap, histogram, hook, `torchinfo`, `torchview`, TensorBoard, Netron, Treescope (heatmap matriks bobot di notebook), TorchLens (semua aktivasi antara), Model Explorer (graf hierarkis). Tabel "ingin melihat apa → pakai tool apa", dan apa yang tidak ditunjukkan tool mana pun sehingga lab kursus ini membangunnya sendiri: hubungan angka bobot → geometri → fungsi.
8. `s-fc-di-llm` Fully connected layer di dalam LLM: embedding sebagai one-hot × W, proyeksi Q/K/V/O, FFN, unembedding \(d \to V\). FFN GPT-2 berbentuk \(d \to 4d \to d\) dengan bias; model modern memakai SwiGLU tiga matriks tanpa bias dengan rasio lebar yang berbeda-beda (mis. Qwen3-0.6B 3,0; stories260K ±2,69), rinciannya di M12. Hitungan GPT-2 small.

## Penurunan & hitungan wajib
- Contoh hitung satu layer 3 → 2 dengan angka, bentuk tunggal dan batch.
- Bukti \(W_2(W_1 x + b_1) + b_2 = W'x + b'\).
- Turunan tiap aktivasi dan nilainya di beberapa titik (vektor uji).
- Parameter FFN satu blok GPT-2 small: \(768 \cdot 3072 + 3072 + 3072 \cdot 768 + 768 = 4.722.432\). Unembedding: \(768 \cdot 50.257 = 38.597.376\). Keduanya dicek ulang saat riset.
- Jumlah maksimum wilayah linear jaringan ReLU satu hidden layer di 2D (pernyataan dan gambar).

## Lab interaktif wajib
- **`lab-neuron` Satu Neuron, Satu Garis** (2D). Slider \(w_1, w_2, b\) dan pilihan aktivasi. Bidang input diwarnai menurut keluaran; garis keputusan dan vektor bobot digambar. *Yang harus disadari:* vektor bobot tegak lurus garis keputusan, dan bias menggeser garis tanpa memutarnya.
- **`lab-fc-anatomi` Anatomi Fully Connected Layer** (3D). Vektor input, matriks W sebagai bidang heatmap, vektor bias, dan vektor output tersusun di ruang 3D. Arahkan kursor ke satu neuron output untuk menyorot barisnya dan melihat perhitungan dot product langkah demi langkah. Slider ukuran `in` dan `out` memperbarui shape, jumlah parameter, dan MAC. *Yang harus disadari:* satu layer adalah banyak dot product yang dijalankan serentak.
- **`lab-ruang-dilipat` Ruang yang Dilipat** (3D). Titik dua kelas yang tidak bisa dipisah garis melewati Linear → aktivasi → Linear. Slider interpolasi menampilkan ruang sebelum dan sesudah tiap langkah; grid ikut berubah. *Yang harus disadari:* layer linear hanya memutar dan meregangkan; aktivasi yang melipat, dan lipatan itulah yang memisahkan kelas.
- **`lab-mlp-playground` MLP Playground** (2D, training live). MLP kecil dilatih di browser pada XOR, lingkaran, dan spiral. Kontrol: jumlah layer, lebar, aktivasi, learning rate. Menampilkan batas keputusan, kurva loss, dan peta aktivasi tiap neuron tersembunyi. *Yang harus disadari:* neuron lapis pertama menggambar garis, lapis berikutnya menggabungkan garis menjadi bentuk.
- **`lab-aktivasi` Galeri Aktivasi** (2D). Kurva fungsi dan turunannya; histogram pre-activation yang bisa digeser menampilkan fraksi neuron mati atau jenuh.
- **`lab-kalkulator-layer` Kalkulator Parameter & MAC** (2D, kalkulator). Susun daftar layer; lab menghitung parameter, MAC, dan memori per dtype. Preset: FFN GPT-2 small, unembedding GPT-2, FFN model modern dari konfigurasi resmi.
- **`lab-inspektur-layer` Inspektur Layer pada Bobot Nyata** (2D, aset nyata). Memuat satu layer linear dari model publik mini (stories260K): heatmap W, histogram, norma per neuron, dan untuk neuron terpilih daftar token yang paling mengaktifkannya (hasil inferensi). *Yang harus disadari:* bobot hasil training bukan derau acak; ada struktur yang bisa dibaca.

## Gambar & diagram wajib
- G1 Anatomi neuron buatan dengan angka contoh.
- G2 Fully connected layer sebagai matriks × vektor dengan label shape di setiap sisi.
- G3 Baris W = satu neuron; kolom W = satu fitur input.
- G4 Tumpukan layer linear kolaps menjadi satu.
- G5 Galeri kurva aktivasi dan turunannya.
- G6 MLP sebagai graf dan sebagai rangkaian shape.
- G7 Peta anatomi LLM dengan semua fully connected layer disorot dan porsi parameternya.
- G8 Tampilan satu layer di empat tool (ringkasan `torchinfo`, graf `torchview`, graf Netron, histogram TensorBoard) digambar ulang sebagai diagram, bukan tangkapan layar.
- Video kandidat `v-fc-layer`: satu layer linear dari dot product sampai lipatan ruang (90 detik).

## Kode & fungsi wajib
- Kartu fungsi: `meta.fns`, termasuk perintah CLI `netron` (`kind: 'CLI'`).
- Kode pendamping: `code/mlp_dari_nol.py` (forward NumPy, dijalankan), `code/mlp_torch.py` (model yang sama dengan `nn.Linear`, keluaran dicocokkan), `code/inspect_layer.py` (hook, `named_parameters`, `torchinfo`), `code/export_netron.py` (ekspor MLP kecil ke ONNX untuk dibuka di Netron).

## Aset nyata & tool eksternal
- Aset `stories260k`: satu matriks FFN untuk `lab-inspektur-layer`.
- Tool yang didemokan dan ditautkan: Netron, torchinfo, torchview, TensorBoard, Treescope, TorchLens, Model Explorer, TensorFlow Playground (sebagai pembanding `lab-mlp-playground`). Status, lisensi, dan versi tiap tool: lihat pramuka S4 §1a, lalu cek ulang.

## Deliverable riset
1. Rumus dan vektor uji: keluaran layer, parameter, MAC, turunan aktivasi. GELU eksak vs aproksimasi tanh persis seperti di PyTorch.
2. Inisialisasi bawaan `nn.Linear` dibaca dari source versi terpasang, dan apa artinya untuk distribusi keluaran awal.
3. Pernyataan teorema universal approximation (Cybenko 1989; Hornik 1991; Leshno dkk. 1993) beserta syarat dan batasnya, dari sumber primer. Hornik 1991 mensyaratkan aktivasi terbatas sehingga tidak mencakup ReLU; untuk ReLU yang dikutip Leshno dkk. 1993.
4. Status dan perintah tool viewer per Desember 2026: versi, format yang didukung Netron (ONNX, safetensors, dan lainnya; GGUF masih di daftar eksperimental README resmi), status pemeliharaan `torchview`, cara menjalankan tiap tool pada MLP kecil. Setiap perintah dicoba di venv; yang tidak bisa dicoba diberi label.
5. Resep ekstraksi satu layer stories260K dan daftar token pengaktif teratas untuk 12 neuron (inferensi CPU), dengan ukuran berkas.
6. Konfigurasi MLP mainan yang konvergen di browser dalam beberapa detik untuk XOR, lingkaran, dan spiral (diuji di Python dengan RNG yang sama dengan lab).
7. Eksperimen forward saja: fraksi dead ReLU pada inisialisasi untuk beberapa skala bobot **dan bias**. Dengan bias nol, skala bobot saja tidak mengubah fraksi itu; efek skala baru tampak bila bias ikut diperhitungkan.

## Paper & sumber kunci
- Rosenblatt (1958); Minsky & Papert (1969) untuk XOR.
- Cybenko (1989); Hornik (1991); Leshno dkk. (1993) untuk aktivasi tak terbatas seperti ReLU; Montúfar dkk. (2014) tentang jumlah wilayah linear.
- Nair & Hinton (2010) ReLU; Hendrycks & Gimpel (2016) GELU, yang juga pertama kali memakai nama SiLU (menurut dokumentasi PyTorch); Elfwing dkk. (2017) dan Ramachandran dkk. (2017), yang terakhir memberi nama Swish.
- Geva dkk. (2021), *Transformer Feed-Forward Layers Are Key-Value Memories* (jembatan ke M12).
- 3Blue1Brown, seri *Neural networks*, bab 1; Nielsen, *Neural Networks and Deep Learning*, bab 1 dan 4.

## Miskonsepsi wajib dibahas
- "Neuron buatan meniru neuron otak."
- "Menumpuk banyak layer linear membuat model lebih kuat." Tanpa aktivasi, hasilnya tetap satu layer.
- "Weight `nn.Linear` berukuran (in, out)."
- "Universal approximation berarti MLP mudah mempelajari fungsi apa pun."
- "Satu neuron menyimpan satu konsep." Pratinjau superposition (M42).

## Batas cakupan
- Backprop, inisialisasi, dan optimizer: M05. Normalisasi dan residual connection: M12.
- FFN dengan SwiGLU dan perannya sebagai memori: M12. Jaringan konvolusi tidak dibahas; lihat kursus AI Image.
