# M05 — Backpropagation, Autograd & Optimisasi

```json
{
  "code": "M05",
  "slug": "backprop-optimisasi",
  "title": "Backpropagation, Autograd & Optimisasi",
  "short": "Backprop & optimisasi",
  "part": "p1",
  "level": "Dasar–menengah",
  "minutes": 195,
  "prereq": ["M04"],
  "wave": 1,
  "scope": "Bagaimana bobot belajar: gradien, backprop di graf komputasi, autograd dari nol, SGD sampai AdamW, learning-rate schedule, inisialisasi, vanishing/exploding gradient, regularisasi, dan cara mendiagnosis training.",
  "anchors": ["s-gradien", "s-backprop", "s-autograd", "s-optimizer", "s-schedule", "s-inisialisasi", "s-generalisasi", "s-debug-training"],
  "labs": [
    { "id": "lab-backprop-stepper", "title": "Backprop Langkah demi Langkah", "kind": ["2D"] },
    { "id": "lab-lanskap-loss-3d", "title": "Lanskap Loss & Lintasan Optimizer", "kind": ["3D"] },
    { "id": "lab-micrograd", "title": "Autograd Mini", "kind": ["2D"] },
    { "id": "lab-adam-anatomi", "title": "Anatomi Adam", "kind": ["2D"] },
    { "id": "lab-lr-schedule", "title": "Learning-Rate Schedule", "kind": ["2D", "kalkulator"] },
    { "id": "lab-inisialisasi-gradien", "title": "Inisialisasi & Aliran Gradien", "kind": ["2D", "simulasi"] },
    { "id": "lab-overfit", "title": "Overfitting & Regularisasi", "kind": ["2D", "training live"] }
  ],
  "terms": ["Loss function", "Gradien", "Gradient descent", "Learning rate", "Backpropagation", "Computational graph", "Autograd", "Chain rule kalkulus", "SGD", "Mini-batch", "Momentum", "Adam", "AdamW", "Weight decay", "Learning-rate schedule", "Warmup", "Gradient clipping", "Inisialisasi Xavier", "Inisialisasi He", "Vanishing gradient", "Exploding gradient", "Overfitting", "Regularisasi", "Dropout", "Double descent", "Grokking", "Muon", "Iterasi Newton–Schulz", "Koreksi bias", "Nesterov momentum", "RMSProp", "AMSGrad", "Early stopping", "Label smoothing", "Reverse mode", "Ambang interpolasi"],
  "fns": ["torch.Tensor.backward", "torch.autograd.grad", "torch.no_grad", "torch.Tensor.detach", "torch.optim.SGD", "torch.optim.Adam", "torch.optim.AdamW", "torch.optim.Muon", "torch.optim.lr_scheduler.LambdaLR", "torch.optim.lr_scheduler.CosineAnnealingLR", "torch.optim.lr_scheduler.SequentialLR", "torch.nn.utils.clip_grad_norm_", "torch.nn.init.xavier_uniform_", "torch.nn.init.kaiming_normal_", "torch.autograd.gradcheck", "torch.manual_seed", "torch.nn.Dropout", "torch.optim.Optimizer.zero_grad", "torch.Tensor.retain_grad", "torch.optim.lr_scheduler.LinearLR", "torch.optim.lr_scheduler.OneCycleLR", "torch.nn.init.calculate_gain", "torch.randint", "torch.isfinite", "torch.addmm"],
  "assets": [],
  "project": [],
  "videos": ["v-backprop"]
}
```

**Pertanyaan pemandu.** Bagaimana jutaan bobot tahu ke arah mana harus berubah?

## Tujuan belajar
1. Menjelaskan loss sebagai fungsi parameter dan gradient descent sebagai langkah menuruni lereng.
2. Menjalankan backprop dengan tangan pada graf komputasi kecil dan pada MLP dua layer dalam bentuk matriks, termasuk hasil \(\partial L / \partial z = p - y\) untuk softmax + cross-entropy.
3. Menulis mesin autograd skalar (gaya micrograd) dan menjelaskan padanannya di PyTorch: `requires_grad`, `.grad`, `no_grad`, `detach`, akumulasi gradien.
4. Menuliskan aturan update SGD, momentum, Adam, dan AdamW persis seperti `torch.optim`, dan menjelaskan beda weight decay terpisah dengan regularisasi L2.
5. Merancang learning-rate schedule (warmup + cosine) dan memakai gradient clipping.
6. Menurunkan varians inisialisasi Xavier dan He, lalu menjelaskan vanishing dan exploding gradient pada jaringan dalam.
7. Membaca kurva train/validation, mengenali overfitting, dan memilih regularisasi; mengenal double descent dan grokking sebagai fenomena yang terdokumentasi.
8. Mendiagnosis training yang gagal dengan daftar periksa: loss awal ≈ \(\ln V\), overfit satu batch, norma gradien, NaN.

## Outline
1. `s-gradien` Loss, turunan parsial, gradien, gradient descent, peran learning rate.
2. `s-backprop` Chain rule pada graf komputasi: forward menyimpan nilai, backward mengalikan gradien lokal. Contoh skalar, lalu MLP dua layer dalam bentuk matriks. Reverse mode vs forward mode dan biayanya.
3. `s-autograd` Autograd dari nol (kelas `Value`, urutan topologis, `backward`). Autograd PyTorch dan jebakannya (lupa `zero_grad`, operasi in-place, `.item()`).
4. `s-optimizer` SGD dan mini-batch, momentum, RMSProp, Adam (dengan koreksi bias), AdamW. Lalu **Muon**: momentum yang diortogonalkan (iterasi Newton–Schulz) untuk matriks bobot 2D, bawaan `torch.optim` sejak torch 2.9.0 (Oktober 2025). Pemakaian yang sudah terverifikasi di sumber primer: DeepSeek-V4 (laporan teknisnya) dan Kimi K2 dengan MuonClip (2025); klaim pemakaian model lain hanya ditulis bila sumber primernya dibuka. Sertakan juga hasil yang membantah besarnya klaim percepatan.
5. `s-schedule` Warmup, cosine, linear decay, OneCycle; gradient clipping; ukuran langkah efektif Adam.
6. `s-inisialisasi` Xavier dan He; vanishing dan exploding gradient; pratinjau normalisasi dan residual connection sebagai obatnya (rinci di M12).
7. `s-generalisasi` Train/validation/test, overfitting, weight decay, dropout, early stopping, label smoothing; double descent dan grokking.
8. `s-debug-training` Daftar periksa debugging, cara membaca kurva loss, reproduksibilitas (seed), catatan presisi float.

## Penurunan & hitungan wajib
- Backprop MLP 2 layer dalam bentuk matriks dengan shape di tiap langkah; contoh angka 2-2-2 yang dicek gradien numerik.
- Gradien softmax + cross-entropy.
- Koreksi bias Adam \(\hat m_t = m_t / (1 - \beta_1^t)\) dan mengapa langkah pertama berukuran ≈ lr.
- Beda Adam + L2 dengan AdamW pada satu langkah, dengan angka.
- Varians aktivasi maju untuk inisialisasi Xavier dan He.

## Lab interaktif wajib
- **`lab-backprop-stepper` Backprop Langkah demi Langkah** (2D). Graf komputasi (pilih ekspresi skalar atau MLP 2-2-1) dijalankan maju lalu mundur satu simpul per klik; tiap simpul menampilkan nilai, gradien lokal, dan gradien terkumpul. Tombol cek gradien numerik. *Yang harus disadari:* backward hanya mengalikan dan menjumlahkan angka yang sudah disimpan forward.
- **`lab-lanskap-loss-3d` Lanskap Loss & Lintasan Optimizer** (3D). Permukaan loss dua parameter (mangkuk, lembah sempit, pelana) dengan lintasan SGD, momentum, Adam, AdamW dari titik awal yang sama. Minimum permukaan **tidak** di titik asal (R05 memakai (1; 0,5)); bila minimum di titik asal, weight decay AdamW yang menarik bobot ke nol tampak sebagai keunggulan palsu. Slider learning rate. *Yang harus disadari:* learning rate terlalu besar membuat loss meledak; momentum dan Adam mengatasi lembah sempit dengan cara berbeda.
- **`lab-micrograd` Autograd Mini** (2D). Ketik ekspresi kecil; lab membangun graf, menghitung semua gradien dengan mesin autograd JavaScript, dan mencocokkannya dengan nilai PyTorch yang tersimpan.
- **`lab-adam-anatomi` Anatomi Adam** (2D). Jejak \(g_t, m_t, v_t\), koreksi bias, dan ukuran langkah untuk deret gradien yang bisa diatur (konstan, berderau, jarang). *Yang harus disadari:* Adam menormalkan skala gradien, jadi ukuran langkahnya mendekati lr berapa pun besar gradiennya.
- **`lab-lr-schedule` Learning-Rate Schedule** (2D, kalkulator). Rancang warmup + cosine/linear/OneCycle untuk jumlah langkah tertentu; lihat kurva dan luas di bawahnya.
- **`lab-inisialisasi-gradien` Inisialisasi & Aliran Gradien** (2D, simulasi). Jaringan 10–50 layer dihitung sungguhan di browser pada satu batch acak: simpangan baku aktivasi dan norma gradien per layer untuk berbagai inisialisasi, aktivasi, dengan atau tanpa residual connection dan normalisasi. Hitungan memakai float64 (`Float64Array`), karena konfigurasi N(0,1) + ReLU melampaui jangkauan aman float32 pada kedalaman besar. *Yang harus disadari:* tanpa inisialisasi yang tepat sinyal mati atau meledak secara eksponensial terhadap kedalaman.
- **`lab-overfit` Overfitting & Regularisasi** (2D, training live). Model kecil pada data sedikit: kurva train vs validation dengan weight decay, dropout, dan jumlah data yang bisa diubah; penanda early stopping. Butuh dropout di library `NN` (FOUNDATION-SPEC §3.2); bila belum ada, lab memakai rekaman `overfit_rekaman` dari sidecar R05 dan diberi label "rekaman".

## Gambar & diagram wajib
- G1 Graf komputasi dengan arah forward dan backward.
- G2 Gradien lokal × gradien dari hilir pada satu simpul.
- G3 Kotak penurunan softmax + cross-entropy.
- G4 Silsilah optimizer (SGD → momentum → RMSProp → Adam → AdamW) dengan satu baris rumus masing-masing.
- G5 Bentuk schedule yang umum.
- G6 Sinyal menghilang dan meledak terhadap kedalaman.
- G7 Empat pola kurva train/validation dan diagnosisnya.
- G8 Daftar periksa debugging sebagai diagram alir.
- Video kandidat `v-backprop`: satu langkah maju dan mundur pada graf komputasi (90 detik).

## Kode & fungsi wajib
- Kartu fungsi: `meta.fns`.
- Kode pendamping: `code/micrograd_id.py` (mesin autograd + uji terhadap PyTorch, dijalankan), `code/optimizer_dari_nol.py` (SGD, momentum, Adam, AdamW manual; tiga langkah pertama harus sama dengan `torch.optim` dalam toleransi), `code/training_loop_minimal.py` (loop lengkap MLP pada data mainan; hanya smoke test).

## Deliverable riset
1. Penurunan lengkap di atas dengan contoh angka dan vektor uji gradien.
2. Aturan update persis dari source `torch.optim` versi terpasang (letak `eps`, `weight_decay` pada Adam vs AdamW, `amsgrad`, `fused`), dengan vektor uji tiga langkah pada fungsi kuadrat.
3. Muon: aturan update persis dari source `torch.optim.Muon` versi terpasang (ada sejak torch 2.9.0; venv kursus memakai 2.16.0), signature, batasannya (hanya parameter 2D), vektor uji tiga langkah, sumber primer klaim efisiensi, dan sumber yang membantahnya. Angka kedua pihak ditulis berdampingan dengan kondisinya.
4. Fungsi permukaan loss untuk lab 3D dan titik awal yang memperlihatkan perbedaan optimizer.
5. Hasil simulasi inisialisasi (simpangan baku aktivasi dan norma gradien per layer) untuk konfigurasi lab.
6. Data bersumber untuk grafik double descent (Nakkiran dkk. 2019) dan grokking (Power dkk. 2022): kondisi eksperimen dan bentuk kurva. Kedua makalah tidak memuat tabel titik untuk kurva utamanya, jadi grafik di halaman diberi label "skematik".
7. Daftar periksa debugging yang divalidasi pada `training_loop_minimal.py` (mis. loss awal benar-benar ≈ \(\ln V\)).

## Paper & sumber kunci
- Rumelhart, Hinton & Williams (1986); Baydin dkk. (2018), survei automatic differentiation.
- Kingma & Ba (2014) Adam; Loshchilov & Hutter (2017) AdamW dan SGDR.
- Glorot & Bengio (2010); He dkk. (2015); Srivastava dkk. (2014) dropout.
- Nakkiran dkk. (2019) double descent; Power dkk. (2022) grokking.
- Karpathy, repo micrograd dan tulisan *A Recipe for Training Neural Networks* (2019); video *The spelled-out intro to neural networks and backpropagation*.

## Miskonsepsi wajib dibahas
- "Backprop adalah gradient descent." Backprop menghitung gradien; optimizer yang memakainya.
- "Weight decay di Adam sama dengan regularisasi L2."
- "Learning rate lebih besar selalu lebih cepat."
- "Loss training turun berarti model makin pintar."
- "Gradien mengalir mundur melalui data." Yang mengalir adalah turunan melalui operasi.

## Batas cakupan
- Training skala LLM, mixed precision, dan training terdistribusi: M16. LayerNorm dan RMSNorm secara rinci: M12.
- LoRA: M23. Gradien kebijakan untuk RL: M24.
