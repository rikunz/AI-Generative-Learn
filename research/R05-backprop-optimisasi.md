# R05 — Backpropagation, Autograd & Optimisasi
> Riset swarm • Tanggal: 2026-12-24 • Modul: modules/m05-backprop-optimisasi/ • Status: final

## 0. Ringkasan untuk builder

1. **Alur modul:** loss sebagai fungsi parameter → gradien → backprop (cara *menghitung* gradien) → optimizer (cara *memakai* gradien) → learning-rate schedule → inisialisasi → generalisasi → debugging. Pisahkan tegas: **backprop menghitung, optimizer melangkah.** Semua angka di catatan ini dihitung ulang di mesin pembuat (torch 2.16.0+cpu, numpy 2.5.5, Python 3.12.10) dan diberi label tingkat verifikasi. Tidak ada training sungguhan; yang ada hanya smoke test < 60 detik pada model mainan.
2. **Aha 1 — backward hanya mengalikan dan menjumlahkan angka yang sudah disimpan forward.** Graf skalar \(L = (a\cdot b + c)\cdot f\) dengan a = 2, b = −3, c = 10, f = −2 memberi L = −8 dan gradien a = 6, b = −4, c = −2, f = 4. Satu langkah gradient descent (lr 0,01) menurunkan L ke −8,7263. Pada MLP 2-2-2 (tanh, softmax, cross-entropy) loss 0,643816 turun ke 0,252930 setelah satu langkah lr 0,5; gradien manual bentuk matriks sama dengan autograd dan dengan gradien numerik beda-tengah (selisih maksimum 1,1·10⁻¹⁰).
3. **Aha 2 — \(\partial L/\partial z = p - y\).** Jacobian softmax \(\mathrm{diag}(p) - pp^\top\) dikalikan turunan \(-\ln p_y\) runtuh menjadi selisih yang sangat sederhana. Logit [2; 1; 0,1] dengan target 0 → gradien [−0,341; 0,2424; 0,0986] (sama dengan angka R03).
4. **Reverse mode murah dalam waktu, mahal dalam memori.** Untuk \(f:\mathbb{R}^n\to\mathbb{R}^m\), forward mode butuh \(n\,c\,\mathrm{ops}(f)\) dan reverse mode \(m\,c\,\mathrm{ops}(f)\) dengan \(c<6\), biasanya 2–3 (Baydin dkk. 2018, mengutip Griewank & Walther 2008). Loss bernilai skalar (m = 1), jadi satu backward ≈ beberapa kali biaya forward, berapa pun jumlah parameternya. Harganya: semua nilai antara forward harus disimpan.
5. **Autograd menjumlahkan (`+=`), tidak menimpa.** Tanpa `zero_grad`, backward kedua menggandakan gradien (rasio terukur 2,000). Simpul yang dipakai dua kali (`a*a + a`) wajib memakai `+=`; ini bug klasik yang juga dibahas Karpathy di video micrograd.
6. **Aturan update dibaca dari source torch 2.16.0** (bukan dari ingatan): SGD menambahkan L2 ke gradien; buffer momentum pada langkah pertama = gradien itu sendiri; Adam menaruh `eps` *sesudah* akar \(\hat v\) yang sudah dikoreksi bias; AdamW mengalikan parameter dengan \((1-\eta\lambda)\) sebelum update Adam; `Adam(decoupled_weight_decay=True)` identik dengan AdamW; `amsgrad` mengambil maksimum atas \(v\) yang belum dikoreksi. Vektor uji tiga langkah untuk 10 konfigurasi cocok dengan implementasi manual (< 10⁻⁹).
7. **Aha 3 — Adam menormalkan skala.** Dengan gradien konstan 0,5 atau 50, setiap langkah Adam tepat = lr. Gradien berderau (rata-rata 0,1, simpangan 1) membuat langkah rata-rata hanya 0,27 lr. Koreksi bias: tanpa koreksi, langkah pertama justru **3,16× lr**, bukan lebih kecil, karena \((1-\beta_1)/\sqrt{1-\beta_2} = 0{,}1/0{,}0316\) (Kingma & Ba §3 menyebut langkah awal "much larger").
8. **Aha 4 — weight decay di Adam bukan L2.** θ₀ = 2, lr = 0,1, λ = 0,1, gradien 0: Adam + L2 → θ₁ = 1,9 (penalti dinormalkan menjadi langkah penuh); AdamW → 1,98. Dengan gradien 0,5: 1,9 vs 1,88. Pada vektor uji tiga langkah, `Adam(weight_decay=0.1)` nyaris sama dengan Adam tanpa decay (selisih ~10⁻¹⁰), sedangkan AdamW jelas berbeda.
9. **Muon** (bawaan `torch.optim` sejak torch 2.9, 15 Okt 2025; signature dan source dicek di 2.16): momentum EMA → Nesterov → 5 iterasi Newton–Schulz **dalam bfloat16** dengan koefisien (3,4445; −4,7750; 2,0315) → weight decay terpisah → langkah dengan lr × \(\sqrt{\max(1, A/B)}\). Hanya parameter 2D (`ValueError` untuk lainnya). Implementasi manual memakai `torch.addmm` bf16 identik bit-per-bit dengan torch.
10. **Klaim Muon ditulis berdampingan dengan bantahannya:** ±2× efisiensi komputasi vs AdamW (Liu dkk. 2025, Moonlight) dan 1,35× pada NanoGPT speedrun (blog Keller Jordan, 8 Des 2024) vs speedup optimizer matriks yang turun dari 1,4× (0,1B parameter) ke 1,1× (1,2B) dengan tuning adil (Wen dkk. 2025). Fakta adopsi: Kimi K2 (MuonClip, 15,5T token tanpa loss spike) dan DeepSeek-V4 (Muon untuk sebagian besar modul; AdamW untuk embedding, prediction head, bias dan gating mHC, bobot RMSNorm).
11. **Schedule:** warmup + cosine. Jebakan nyata: `LambdaLR` dengan λ(0) = 0 (juga `get_cosine_schedule_with_warmup` transformers 5.27.1) membuat langkah pertama ber-lr 0; `LinearLR` menolak `start_factor=0`; `CosineAnnealingLR` **naik lagi** setelah `T_max`. Luas di bawah kurva (T = 1000, lr maks 10⁻³): konstan 1,0; linear ke 0 0,5005; warmup 100 + cosine ke 10⁻⁴ 0,54495.
12. **Inisialisasi:** \(\mathrm{Var}(z) = n_{in}\mathrm{Var}(w)\mathrm{Var}(x)\) → Xavier \(2/(n_{in}+n_{out})\), He \(2/n_{in}\). Default `nn.Linear` adalah \(1/(3n_{in})\): **bukan Xavier dan bukan He**. Simulasi 50 layer lebar 64: He + ReLU stabil (std 0,81 di layer 50), Xavier + ReLU 2,4·10⁻⁸, N(0,1) + ReLU 3,4·10³⁷ (mendekati batas float32), residual tanpa normalisasi meledak (2,6·10¹¹), residual + RMSNorm tumbuh pelan ≈ √L (5,1).
13. **Generalisasi (rekaman [smoke] model mainan):** 12 titik tanpa regularisasi → train MSE 0,0000, validasi 0,227 (minimum 0,145 di langkah 600); 48 titik + dropout 0,2 → validasi 0,0896, nyaris lantai noise 0,09. Double descent (Nakkiran dkk. 2019) dan grokking (Power dkk. 2022) ditulis dengan kondisi eksperimen dari PDF aslinya.
14. **Daftar periksa debugging divalidasi:** loss awal 1,379 vs ln 4 = 1,386; lapisan akhir ×100 → 8,01; overfit satu batch 1,41 → 0,0048 dalam 100 langkah; seed sama → loss identik bit-per-bit; SGD lr 50 → loss 1,38 → 7.796 dalam dua langkah.
15. **Lab paling bernilai:** `lab-backprop-stepper` (aha 1), `lab-adam-anatomi` (aha 3), `lab-inisialisasi-gradien` (sinyal mati/meledak eksponensial). Di lab 3D, lembah yang diputar 45° memperlihatkan batas normalisasi per-koordinat Adam (loss 0,088 di langkah 300 vs momentum ≈ 0 dan SGD 0,011).
16. **Jebakan terbesar builder:** (a) Muon menghitung Newton–Schulz dalam bf16, jadi uji ulang tanpa `addmm` butuh toleransi ±2·10⁻³; (b) minimum permukaan loss jangan di titik asal, kalau tidak AdamW tampak "lebih pintar" karena decay menarik ke 0; (c) lab inisialisasi wajib `Float64Array`; (d) `NN.mlp` (AI Image) belum punya dropout; (e) jangan membuat demo double descent di browser tanpa resep terverifikasi (percobaan random-features 1D saya gagal memperlihatkan turunan kedua, §15).

## 1. Urutan pengajaran yang direkomendasikan

Urutan mengikuti outline spesifikasi. Semua anchor wajib dipakai. Total ±195 menit.

| # | Anchor | Isi | Gambar / lab / video | Menit |
|---|---|---|---|---|
| 0 | (pembuka) | Pertanyaan pemandu "bagaimana jutaan bobot tahu ke arah mana harus berubah?"; peta anatomi LLM dengan *semua* kotak bobot disorot (semua bobot dilatih dengan mekanisme yang sama); tautan balik ke M04 (forward pass) dan M03 (cross-entropy) | video `v-backprop` (90 detik) | 5 |
| 1 | `s-gradien` | Loss sebagai fungsi parameter; turunan, turunan parsial, gradien sebagai arah naik tercuram; gradient descent; peran learning rate dengan contoh \((w-3)^2\) (faktor galat \(1-2\eta\), meledak bila η > 1); gradien numerik beda-tengah | `lab-lanskap-loss-3d` (pengenalan, mode SGD saja) | 20 |
| 2 | `s-backprop` | Graf komputasi; chain rule lokal; contoh skalar a, b, c, f; percabangan = penjumlahan; MLP 2-2-1 lalu 2-2-2 bentuk matriks dengan shape tiap langkah; softmax + cross-entropy → \(p-y\); reverse vs forward mode dan biayanya | G1, G2, G3, `lab-backprop-stepper` | 35 |
| 3 | `s-autograd` | Kelas `Value`, urutan topologis, `backward()`; padanan PyTorch: `requires_grad`, `.grad`, akumulasi, `zero_grad`, `no_grad`, `detach`, `autograd.grad`, `gradcheck`; jebakan in-place dan `.item()` | `lab-micrograd` | 25 |
| 4 | `s-optimizer` | SGD dan mini-batch; momentum (bentuk PyTorch vs EMA); Nesterov; RMSProp; Adam + koreksi bias; Adam + L2 vs AdamW; AMSGrad singkat; Muon (aturan persis, Newton–Schulz, batas 2D, klaim vs bantahan) | G4, `lab-adam-anatomi`, `lab-lanskap-loss-3d` (semua optimizer) | 35 |
| 5 | `s-schedule` | Warmup, cosine, linear decay, OneCycle, WSD sebagai catatan 2024–2026; gradient clipping; ukuran langkah efektif Adam (≤ lr kecuali gradien sangat jarang) | G5, `lab-lr-schedule` | 15 |
| 6 | `s-inisialisasi` | Varians maju dan mundur; Xavier; He; default `nn.Linear`; vanishing/exploding; pratinjau normalisasi dan residual (rinci di M12) | G6, `lab-inisialisasi-gradien` | 20 |
| 7 | `s-generalisasi` | Train/validation/test; overfitting; weight decay; dropout; early stopping; label smoothing; double descent; grokking | G7, `lab-overfit` | 20 |
| 8 | `s-debug-training` | Daftar periksa: loss awal ≈ ln V, overfit satu batch, norma gradien, NaN; membaca kurva loss; seed dan reproduksibilitas; catatan presisi float | G8, kode `training_loop_minimal.py` | 20 |

Alasan urutan: optimizer ditaruh sesudah autograd karena optimizer hanya membaca `.grad`. Schedule sesudah optimizer karena "ukuran langkah efektif Adam" butuh rumus Adam. Inisialisasi sesudah schedule supaya pembaca sudah tahu bahwa lr bukan satu-satunya kenop stabilitas. Generalisasi dan debugging di akhir karena keduanya membaca kurva training.

## 2. Penjelasan konsep inti

### 2.1 Loss, gradien, dan gradient descent (`s-gradien`)

**Intuisi.** Bayangkan loss sebagai ketinggian tanah dan parameter sebagai posisi kita. Gradien menunjuk ke arah tanjakan paling curam; kita melangkah ke arah sebaliknya. Learning rate adalah panjang langkah.

**Definisi.** Untuk data \(D\) dan parameter \(\theta\in\mathbb{R}^P\), loss \(L(\theta) = \frac{1}{N}\sum_{i} \ell(f_\theta(x_i), y_i)\). Gradien \(\nabla_\theta L = (\partial L/\partial\theta_1, \dots, \partial L/\partial\theta_P)\) punya shape yang sama dengan \(\theta\). Gradient descent:
$$\theta_{t+1} = \theta_t - \eta\,\nabla_\theta L(\theta_t)$$

**Penurunan peran learning rate (contoh yang bisa dihitung tangan).** \(L(w) = (w-3)^2\), \(L'(w) = 2(w-3)\). Galat \(e_t = w_t - 3\) memenuhi \(e_{t+1} = e_t - 2\eta e_t = (1-2\eta)e_t\). Dari \(w_0 = 0\):
- η = 0,1: faktor 0,8 → \(w_1 = 0{,}6\), \(w_2 = 1{,}08\), konvergen pelan.
- η = 0,5: faktor 0 → \(w_1 = 3\) dalam satu langkah.
- η = 0,9: faktor −0,8 → berosilasi tetapi konvergen.
- η = 1,0: faktor −1 → berosilasi selamanya.
- η = 1,1: faktor −1,2 → meledak.

Secara umum, untuk kuadrat dengan kelengkungan \(\lambda = L''\), gradient descent stabil bila \(\eta < 2/\lambda\). Pada permukaan dua dimensi, kelengkungan terbesar yang menentukan batas, dan kelengkungan terkecil yang menentukan kecepatan. Inilah akar masalah "lembah sempit" di lab 3D. Angka terukur [dijalankan] pada mangkuk \(x^2+y^2\) (λ = 2) dari titik (−1,5; 1): lr 1,05 meledak (loss 3,25 → 989,6 dalam 30 langkah, faktor 1,21 per langkah), lr 0,9 konvergen (loss 5·10⁻⁶ di langkah 30). Versi lab dengan minimum digeser ada di §7.2.

**Gradien numerik.** Beda-tengah \(\frac{L(\theta+h e_i) - L(\theta-h e_i)}{2h}\) punya galat \(O(h^2)\). Dengan h = 10⁻⁶ dalam float64, selisihnya terhadap backprop pada MLP 2-2-2 = 1,1·10⁻¹⁰. Biayanya 2P evaluasi loss: mustahil untuk jutaan parameter, sempurna untuk memeriksa backprop pada contoh kecil.

**Miskonsepsi.** "Learning rate lebih besar selalu lebih cepat": benar hanya sampai \(2/\lambda_{\max}\); lewat dari itu loss meledak. Lihat juga §2.8 untuk warmup.

### 2.2 Graf komputasi dan chain rule (`s-backprop`)

**Intuisi.** Setiap operasi kecil (tambah, kali, tanh) hanya tahu turunan *lokal*-nya. Backprop berjalan dari loss ke belakang dan, di setiap simpul, mengalikan "gradien dari hilir" dengan gradien lokal.

**Definisi formal.** Untuk simpul \(v = g(u_1,\dots,u_k)\) dan loss \(L\):
$$\frac{\partial L}{\partial u_i} \mathrel{+}= \frac{\partial L}{\partial v}\cdot\frac{\partial g}{\partial u_i}$$
Tanda \(+=\) penting: bila \(u_i\) dipakai di beberapa tempat, kontribusi semua jalur dijumlahkan (aturan rantai multivariat).

**Contoh skalar (angka dari video micrograd, dihitung ulang [dijalankan]).** \(e = a\cdot b\), \(d = e + c\), \(L = d\cdot f\) dengan a = 2, b = −3, c = 10, f = −2.
- Forward: e = −6, d = 4, L = −8 (nilai disimpan).
- Backward: \(\partial L/\partial L = 1\); \(\partial L/\partial d = f = -2\); \(\partial L/\partial f = d = 4\); simpul tambah meneruskan gradien apa adanya: \(\partial L/\partial c = \partial L/\partial e = -2\); simpul kali menukar: \(\partial L/\partial a = -2\cdot b = 6\), \(\partial L/\partial b = -2\cdot a = -4\).
- Satu langkah melawan gradien, lr 0,01: a = 1,94, b = −2,96, c = 10,02, f = −2,04 → L = −8,7263.

Pola tiga gerbang yang perlu dihafal: **tambah = distributor** (gradien sama ke semua input), **kali = penukar** (gradien × nilai input lain), **fungsi satu input = pengali** (gradien × turunan lokal yang memakai nilai forward, mis. \(1-\tanh^2\)).

**Miskonsepsi.** "Gradien mengalir mundur melalui data." Yang mengalir adalah turunan melalui *operasi*. Data hanya muncul sebagai angka yang disimpan forward dan dipakai sebagai faktor pengali.

### 2.3 MLP dua layer dalam bentuk matriks (penurunan wajib)

Konvensi mengikuti `nn.Linear` (M04): \(W\) ber-shape [out, in], \(y = Wx + b\).

**Forward (satu contoh):** \(a_1 = W_1x + b_1\), \(h = \tanh(a_1)\), \(z = W_2h + b_2\), \(p = \mathrm{softmax}(z)\), \(L = -\ln p_y\).

**Backward dengan shape:**

| Langkah | Rumus | Shape | Alasan |
|---|---|---|---|
| 1 | \(\delta_z = p - y\) | (2,) | §2.4 |
| 2 | \(\partial L/\partial W_2 = \delta_z h^\top\) | (2, 2) | \(z_i = \sum_j W_{2,ij}h_j\) → \(\partial z_i/\partial W_{2,ij} = h_j\) |
| 3 | \(\partial L/\partial b_2 = \delta_z\) | (2,) | turunan lokal 1 |
| 4 | \(\delta_h = W_2^\top\delta_z\) | (2,) | \(h_j\) memengaruhi semua \(z_i\) → jumlahkan (percabangan) |
| 5 | \(\delta_{a_1} = \delta_h\odot(1-h^2)\) | (2,) | tanh per elemen, memakai \(h\) yang disimpan |
| 6 | \(\partial L/\partial W_1 = \delta_{a_1}x^\top\) | (2, 2) | sama dengan langkah 2 |
| 7 | \(\partial L/\partial b_1 = \delta_{a_1}\) | (2,) | — |
| 8 | \(\delta_x = W_1^\top\delta_{a_1}\) | (2,) | hanya perlu bila ada layer sebelumnya |

Aturan praktis untuk murid: **gradien suatu parameter selalu ber-shape sama dengan parameternya**; transpos dan kalikan sampai shape-nya cocok.

**Contoh angka 2-2-2 ([dijalankan], float64; sidecar `backprop_222`).** x = [0,5; −1], \(W_1\) = [[0,1; 0,4]; [−0,3; 0,2]], \(b_1\) = [0; 0,1], \(W_2\) = [[0,7; −0,5]; [0,2; 0,6]], \(b_2\) = 0, target kelas 0.
- Forward: \(a_1\) = [−0,35; −0,25]; h = [−0,336376; −0,244919]; z = [−0,113004; −0,214226]; p = [0,525284; 0,474716]; L = 0,643816 (sedikit di bawah ln 2 = 0,6931 karena model menebak kelas 0 sedikit lebih tinggi).
- Backward: \(\delta_z\) = [−0,474716; 0,474716]; \(\partial L/\partial W_2\) = [[0,159683; 0,116267]; [−0,159683; −0,116267]]; \(\delta_h\) = [−0,237358; 0,522187]; \(1-h^2\) = [0,886851; 0,940015]; \(\delta_{a_1}\) = [−0,210501; 0,490864]; \(\partial L/\partial W_1\) = [[−0,105251; 0,210501]; [0,245432; −0,490864]]; \(\partial L/\partial b_1\) = \(\delta_{a_1}\); \(\delta_x\) = [−0,168309; 0,013972].
- Cek: sama dengan autograd PyTorch; selisih maksimum terhadap gradien numerik 1,07·10⁻¹⁰. Satu langkah GD lr 0,5 → L = 0,252930.

**Versi batch.** \(X\in\mathbb{R}^{B\times 2}\), loss rata-rata: \(H = \tanh(XW_1^\top + b_1)\), \(Z = HW_2^\top + b_2\), \(\delta_Z = (P - Y)/B\), \(\partial L/\partial W_2 = \delta_Z^\top H\), \(\partial L/\partial b_2 = \sum_{\text{baris}}\delta_Z\), \(\delta_H = \delta_Z W_2\), \(\delta_A = \delta_H\odot(1-H^2)\), \(\partial L/\partial W_1 = \delta_A^\top X\). Dengan contoh kedua x = [1; 2], kelas 1: L = 0,704983 dan \(\partial L/\partial W_1\) = [[0,012524; 0,235550]; [−0,160177; −0,811218]] (dicek autograd). Pembagian dengan B berasal dari `reduction='mean'`; lupa membaginya membuat gradien B kali lebih besar.

**MLP 2-2-1 untuk lab stepper ([dijalankan]; sidecar `stepper_221`).** x = [1; −2], \(V_1\) = [[0,5; −0,3]; [0,8; 0,2]], \(c_1\) = [0,1; −0,1], \(V_2\) = [[1; −1,5]], \(c_2\) = 0,2, target 1, loss \(\frac12(o-t)^2\). Forward: u = [1,2; 0,3], h = [0,833655; 0,291313], o = 0,596686, L = 0,081331. Backward: \(\partial L/\partial o\) = −0,403314; \(\partial L/\partial h\) = [−0,403314; 0,604971]; \(\partial L/\partial u\) = [−0,123019; 0,553632]; \(\partial L/\partial V_1\) = [[−0,123019; 0,246038]; [0,553632; −1,107264]]; \(\partial L/\partial c_1\) = [−0,123019; 0,553632]; \(\partial L/\partial V_2\) = [[−0,336225; −0,117491]]; \(\partial L/\partial c_2\) = −0,403314.

### 2.4 Gradien softmax + cross-entropy (penurunan wajib, G3)

1. \(p_i = e^{z_i}/\sum_k e^{z_k}\). Turunan: \(\partial p_i/\partial z_j = p_i(\delta_{ij} - p_j)\), yaitu Jacobian \(J = \mathrm{diag}(p) - pp^\top\).
2. \(L = -\sum_i y_i\ln p_i\) dengan \(y\) one-hot, sehingga \(\partial L/\partial p_i = -y_i/p_i\).
3. Rantai: \(\partial L/\partial z_j = \sum_i(-y_i/p_i)\,p_i(\delta_{ij}-p_j) = -y_j + p_j\sum_i y_i = p_j - y_j\), karena \(\sum_i y_i = 1\).

**Angka ([dijalankan]).** z = [2; 1; 0,1], target 0: p = [0,659001; 0,242433; 0,098566], L = 0,417030, gradien = [−0,340999; 0,242433; 0,098566]. Jacobian = [[0,224719; −0,159764; −0,064955]; [−0,159764; 0,183659; −0,023896]; [−0,064955; −0,023896; 0,088851]] dan sama persis dengan \(\mathrm{diag}(p) - pp^\top\).

**Mengapa penting.** Gradien \(p - y\) selalu terbatas di [−1, 1] per komponen, dan jumlah komponennya nol. Inilah alasan `F.cross_entropy` menerima **logit**: softmax dan log digabung supaya stabil dan gradiennya sederhana (detail stabilitas di R03 §softmax).

### 2.5 Reverse mode vs forward mode

- Forward mode membawa turunan terhadap *satu arah input* bersama perhitungan maju. Untuk Jacobian penuh \(m\times n\) butuh \(n\) lintasan.
- Reverse mode menyimpan nilai forward, lalu menyapu mundur sekali per *output*. Butuh \(m\) lintasan.
- Baydin dkk. (2018, §3): waktu forward mode \(n\,c\,\mathrm{ops}(f)\), reverse mode \(m\,c\,\mathrm{ops}(f)\), dengan \(c < 6\) dan biasanya \(c\in[2,3]\) (Griewank & Walther 2008).
- Neural network: n = jutaan sampai triliunan parameter, m = 1 (loss). Reverse mode menang mutlak. Konsekuensinya: aktivasi semua layer harus disimpan sampai backward. Teknik menukar memori dengan komputasi ulang (gradient checkpointing) milik M16.
- Sejarah singkat untuk prosa: reverse-mode untuk neural network dipopulerkan oleh Rumelhart, Hinton & Williams (1986, Nature 323:533–536; data tonggak dari R01). Gagasan reverse-mode AD sendiri lebih tua; detail sejarah AD cukup dirujuk ke survei Baydin dkk.

### 2.6 Autograd dari nol dan padanannya di PyTorch (`s-autograd`)

**Mesin skalar** (kode lengkap §4.1 dan §11): setiap `Value` menyimpan `data`, `grad`, himpunan anak, dan closure `_backward` yang mendorong gradiennya ke anak dengan `+=`. `backward()` (1) membangun urutan topologis lewat DFS, (2) mengisi `grad = 1` di akar, (3) memanggil `_backward` dalam urutan terbalik. Urutan topologis menjamin gradien sebuah simpul sudah lengkap (semua jalur hilir sudah menyumbang) sebelum ia meneruskannya.

**Padanan PyTorch** (torch 2.16.0):

| micrograd | PyTorch | Catatan |
|---|---|---|
| `Value(x)` | `torch.tensor(x, requires_grad=True)` | hanya *leaf* yang `.grad`-nya diisi; tensor antara butuh `.retain_grad()` |
| `v.grad` | `t.grad` | **diakumulasi**; awalnya `None` |
| `v.backward()` | `loss.backward()` | output non-skalar butuh argumen `gradient` |
| set ulang `grad = 0` | `opt.zero_grad()` (default `set_to_none=True`) | lupa → gradien menumpuk (rasio 2,000 terukur) |
| (tidak ada) | `with torch.no_grad():` | tidak membangun graf; dipakai untuk update manual dan evaluasi |
| (tidak ada) | `t.detach()` | tensor baru berbagi storage, tanpa riwayat |
| — | `torch.autograd.grad(out, inputs)` | mengembalikan gradien tanpa menyentuh `.grad` |
| — | `torch.autograd.gradcheck(f, inputs)` | cek beda hingga; pakai input float64 (float32 tidak ditolak, tetapi memicu peringatan dan biasanya gagal) |

**Jebakan.** (1) Lupa `zero_grad`. (2) Operasi in-place pada tensor yang dibutuhkan backward → `RuntimeError` versi tensor berubah. (3) `loss.item()` atau `float(loss)` memutus graf; pakai hanya untuk logging. (4) Mengakumulasi `total_loss += loss` tanpa `.item()` menahan seluruh graf di memori. (5) torch 2.16 memiliki argumen kata-kunci `disallow_implicit_grad_accumulation` (sejak versi berapa belum dicek, §15) pada `backward` dan `autograd.grad`: bila `True`, tensor yang dipakai lebih dari sekali di forward memicu error alih-alih akumulasi (docstring versi terpasang); default `False`.

### 2.7 Optimizer (`s-optimizer`)

Semua rumus di bawah dicocokkan dengan source `torch/optim/{sgd,adam,adamw,_muon}.py` torch 2.16.0 dan diuji tiga langkah (§4, sidecar `optimizer_3_langkah`). Notasi: η = lr, λ = weight_decay, μ = momentum, \(g_t\) gradien.

**SGD dan mini-batch.** \(\theta \leftarrow \theta - \eta g\). Mini-batch: \(g\) dihitung dari B contoh acak, jadi \(g\) adalah penaksir tak bias dari gradien penuh dengan varians ∝ 1/B. Derau ini murah dan sering membantu keluar dari titik pelana. Di PyTorch, `weight_decay` pada SGD **ditambahkan ke gradien**: \(g \leftarrow g + \lambda\theta\) (L2). Untuk SGD, L2 dan weight decay setara bila λ diskalakan dengan lr (Loshchilov & Hutter, abstrak).

**Momentum (bentuk PyTorch).** Langkah pertama \(b_1 = g_1\) (buffer di-*clone*, bukan \((1-\text{dampening})g\)); selanjutnya \(b_t = \mu b_{t-1} + (1-\text{dampening})g_t\); \(\theta \leftarrow \theta - \eta b_t\). Nesterov: \(\theta \leftarrow \theta - \eta(g_t + \mu b_t)\).
- Bentuk EMA yang sering muncul di buku, \(m_t = \mu m_{t-1} + (1-\mu)g_t\) dengan lr \(\eta'\), setara dengan bentuk PyTorch bila \(\eta' = \eta/(1-\mu)\). Dengan μ = 0,9 dan gradien konstan, \(b_t \to 10g\): **langkah efektif 10× lr**. Inilah sebabnya lr harus diturunkan saat momentum dinaikkan.
- Vektor uji: pada \(f = \frac12(\theta_1^2 + 10\theta_2^2)\) dari [1; −2], lr 0,1: SGD → [0,9; 0], [0,81; 0], [0,729; 0]; momentum 0,9 → [0,9; 0], [0,72; 1,8], [0,486; 1,62]. Koordinat kedua menunjukkan *overshoot*: SGD tepat berhenti di 0 (η·10 = 1), momentum terus melaju karena masih membawa kecepatan −18.

**RMSProp** (Tieleman & Hinton 2012, kuliah Coursera 6.5; sumber sekunder, tidak dibuka): \(v_t = \alpha v_{t-1} + (1-\alpha)g_t^2\), \(\theta \leftarrow \theta - \eta g_t/(\sqrt{v_t}+\epsilon)\). Gagasan kunci: bagi gradien per koordinat dengan akar rata-rata kuadratnya, sehingga koordinat bergradien besar melangkah lebih kecil.

**Adam** (Kingma & Ba 2014; default makalah α = 0,001, β₁ = 0,9, β₂ = 0,999, ε = 10⁻⁸, sama dengan default `torch.optim.Adam`):
$$m_t = \beta_1 m_{t-1} + (1-\beta_1)g_t,\quad v_t = \beta_2 v_{t-1} + (1-\beta_2)g_t^2$$
$$\hat m_t = \frac{m_t}{1-\beta_1^t},\quad \hat v_t = \frac{v_t}{1-\beta_2^t},\quad \theta_t = \theta_{t-1} - \eta\,\frac{\hat m_t}{\sqrt{\hat v_t}+\epsilon}$$

*Penurunan koreksi bias (wajib).* Dengan \(m_0 = 0\): \(m_t = (1-\beta_1)\sum_{i=1}^{t}\beta_1^{t-i}g_i\). Bila \(\mathbb{E}[g_i] = \mathbb{E}[g]\) konstan, \(\mathbb{E}[m_t] = \mathbb{E}[g](1-\beta_1)\sum_{i=1}^{t}\beta_1^{t-i} = \mathbb{E}[g](1-\beta_1^t)\). Membagi dengan \(1-\beta_1^t\) menghapus bias ke arah nol. Hal yang sama untuk \(v_t\) dengan \(g^2\).

*Mengapa langkah pertama ≈ lr.* \(m_1 = (1-\beta_1)g_1\), \(v_1 = (1-\beta_2)g_1^2\) → \(\hat m_1 = g_1\), \(\hat v_1 = g_1^2\) → \(\Delta\theta_1 = -\eta\,g_1/(|g_1|+\epsilon) \approx -\eta\,\mathrm{sign}(g_1)\). Angka [dijalankan]: g = 0,05 → langkah/lr = 1,000000; g = 3 → 1,000000; g = −10⁻⁴ → −0,999900 (ε mulai terasa); g = 10⁻⁹ → 0,090909 (ε mendominasi). **Tanpa koreksi**, langkah pertama = \(\eta(1-\beta_1)/\sqrt{1-\beta_2} = 3{,}162\,\eta\): justru terlalu *besar*. Faktor koreksi: \(1-\beta_1^t\) = 0,1 / 0,19 / 0,651 / ≈1 pada t = 1 / 2 / 10 / 100; \(1-\beta_2^t\) = 0,001 / 0,00996 / 0,0952 / 0,632 / 0,993 pada t = 1 / 10 / 100 / 1000 / 5000. Koreksi untuk \(v\) masih bekerja ribuan langkah.

*Letak ε di PyTorch.* `denom = sqrt(v) / sqrt(1-β₂ᵗ) + eps`; `step_size = lr / (1-β₁ᵗ)`. Jadi ε ditambahkan pada \(\sqrt{\hat v}\) yang sudah dikoreksi, sesuai Algoritma 1 makalah. Makalah §2 juga memberi bentuk "lebih efisien" \(\alpha_t = \alpha\sqrt{1-\beta_2^t}/(1-\beta_1^t)\) dengan \(\hat\epsilon\) di luar koreksi; kedua bentuk berbeda hanya dalam arti ε.

*Ukuran langkah efektif* (Kingma & Ba §2.1, ε = 0): \(|\Delta_t| \le \eta(1-\beta_1)/\sqrt{1-\beta_2}\) bila \((1-\beta_1) > \sqrt{1-\beta_2}\) (hanya pada kasus paling jarang: gradien nol di semua langkah kecuali sekarang), dan \(|\Delta_t| \le \eta\) pada kasus lain. Artinya lr Adam kira-kira adalah *jarak maksimum per langkah per koordinat*, tidak bergantung skala gradien. Angka [dijalankan] (sidecar `adam_anatomi`, lr 0,01): gradien konstan 0,5 atau 50 → setiap langkah tepat 0,01; gradien berderau (0,1 + N(0,1)) → rata-rata |langkah| 0,27 lr; gradien jarang (2 tiap 10 langkah) → 0,32 lr.

*AMSGrad* (Reddi dkk. 2018): `max_exp_avg_sq = max(max_exp_avg_sq, v)` diambil atas \(v\) yang **belum** dikoreksi, lalu dibagi \(\sqrt{1-\beta_2^t}\). Pada fungsi kuadrat tiga langkah hasilnya sama dengan Adam karena \(v\) masih naik.

**Adam + L2 vs AdamW (penurunan wajib dengan angka).**
- Adam + L2 (`Adam(weight_decay=λ)`): \(g \leftarrow g + \lambda\theta\) **sebelum** momen. Penalti ikut dinormalkan oleh \(\sqrt{\hat v}\): parameter dengan riwayat gradien besar hampir tidak ter-decay.
- AdamW (`AdamW`, atau `Adam(decoupled_weight_decay=True)`): \(\theta \leftarrow \theta(1-\eta\lambda)\) lebih dulu, lalu update Adam dengan gradien murni. Decay sama untuk semua parameter, tidak bergantung \(\hat v\).
- Satu langkah, θ₀ = 2, η = 0,1, λ = 0,1 ([dijalankan], torch 2.16):

| g | Adam + L2 | AdamW | Penjelasan |
|---|---|---|---|
| 0,5 | 1,9 | 1,88 | L2: \(g' = 0{,}7\) → langkah = η·0,7/0,7 = 0,1. AdamW: 2·0,99 = 1,98, lalu −0,1 |
| −0,5 | 2,1 | 2,08 | L2: \(g' = -0{,}3\) → naik penuh 0,1; decay tak terlihat |
| 0 | 1,9 | 1,98 | L2: penalti sendirian dinormalkan menjadi langkah penuh η; AdamW: decay ηλθ = 0,02 |

- Loshchilov & Hutter (arXiv 1711.05101, ICLR 2019) merumuskannya: L2 dan weight decay setara untuk SGD (dengan penskalaan lr), tetapi tidak untuk Adam; dengan L2, bobot yang riwayat gradiennya besar "regularized less".
- Default berbeda: `Adam` weight_decay = 0, `AdamW` weight_decay = 0,01.

**Muon** (Jordan dkk. 2024; `torch.optim.Muon` sejak torch 2.9). Untuk matriks bobot \(W\in\mathbb{R}^{A\times B}\) dengan gradien \(G_t\), source `_muon.py` torch 2.16.0 melakukan:
1. \(B_t = \mu B_{t-1} + (1-\mu)G_t\) (kode `buf.lerp_(grad, 1-momentum)`).
2. Nesterov (default): \(U_t = (1-\mu)G_t + \mu B_t\) (kode `grad.lerp(buf, momentum)`); tanpa Nesterov \(U_t = B_t\).
3. \(X_0 = \mathrm{bf16}(U_t)\), ditranspos bila A > B, lalu \(X_0 \leftarrow X_0/\max(\lVert X_0\rVert_F, \epsilon)\) dengan ε = 10⁻⁷. Norma Frobenius ≥ norma spektral, jadi semua nilai singular ≤ 1.
4. Ulangi 5×: \(S = XX^\top\), \(X \leftarrow aX + (bS + cS^2)X\) dengan (a, b, c) = (3,4445; −4,7750; 2,0315) (dua panggilan `torch.addmm`).
5. Transpos kembali → \(O_t\).
6. \(W \leftarrow W(1-\eta\lambda)\) (decay terpisah, memakai η **sebelum** penyesuaian).
7. \(W \leftarrow W - \eta r\,O_t\) dengan \(r = \sqrt{\max(1, A/B)}\) (`adjust_lr_fn=None` atau `"original"`, gaya Keller Jordan), \(r = 0{,}2\sqrt{\max(A,B)}\) (`"match_rms_adamw"`, gaya Moonshot, agar lr dan weight decay AdamW bisa dipakai ulang), atau \(r = \sqrt{A/B}\) (`"spectral_unclamped"`, Bernstein).

*Apa yang dilakukan Newton–Schulz.* Bila \(U = Q\Sigma R^\top\) (SVD), iterasi polinom ganjil bekerja per nilai singular: \(s \mapsto \varphi(s) = as + bs^3 + cs^5\) sambil mempertahankan \(Q\) dan \(R\). Tujuannya membawa semua \(s\) ke sekitar 1, sehingga \(O \approx QR^\top\) (matriks semi-ortogonal terdekat). Koefisien dipilih memaksimalkan kemiringan di nol (\(\varphi'(0) = 3{,}4445\)), dengan konsekuensi tidak konvergen tepat ke 1: \(\varphi(1) = 0{,}701\). Angka [dijalankan]: dari \(s_0\) = 0,1 → 0,340; 0,992; 0,707; 1,107; 0,712; dari \(s_0\) = 0,001 → hanya 0,4705 setelah 5 langkah. Untuk matriks Gauss acak 64×32, nilai singular keluaran berada di [0,681; 1,061] (bf16) dan [0,682; 1,042] (float32); kemiripan kosinus dengan \(QR^\top\) = 0,986. Docstring torch menyebut hasilnya \(US'V^\top\) dengan \(S'_{ii}\) kira-kira Uniform(0,5; 1,5) dan menyatakan hal ini tidak merugikan performa dibanding \(UV^\top\).

*Intuisi penulis (bukan teorema).* Blog Keller Jordan menjelaskan bahwa update momentum untuk matriks cenderung didominasi sedikit arah; ortogonalisasi menyamakan besar semua arah sehingga arah yang "langka" ikut bergerak. Pernyataan ini dikutip sebagai motivasi penulis, bukan hasil yang terbukti umum.

*Batasan (dicek di source).* Konstruktor melempar `ValueError("Muon only supports 2D parameters ...")` bila ada parameter dengan `ndim != 2`; gradien sparse dan parameter kompleks ditolak; `foreach=True` belum didukung. Embedding, bias, bobot normalisasi, dan biasanya lapisan output dilatih dengan AdamW di grup terpisah (contoh di docstring torch). Docstring menulis rumus \(B_t = \mu B_{t-1} + g_t\), sedangkan kode memakai EMA (`lerp`): keduanya berbeda faktor konstan \((1-\mu)\) yang dihapus oleh normalisasi Frobenius di langkah 3, jadi hasilnya sama.

*Klaim dan bantahan, berdampingan* (semua dibuka hari ini):

| Sumber | Klaim | Kondisi |
|---|---|---|
| Blog Keller Jordan, 8 Des 2024 | NanoGPT speedrun (3,28 val loss FineWeb) 1,35× lebih cepat; CIFAR-10 94% dari 3,3 ke 2,6 A100-detik | rekor speedrun skala kecil |
| Liu dkk. 2025, arXiv 2502.16982 (Moonshot) | "~2× computational efficiency compared to AdamW with compute optimal training" | dengan weight decay + penskalaan update per parameter; eksperimen scaling law; Moonlight MoE 3B aktif/16B total, 5,7T token |
| Wen, Hall, Ma, Liang 2025, arXiv 2509.02046 (v3 25 Okt 2026) | klaim 1,4–2× tidak bertahan dengan tuning adil; speedup optimizer berbasis matriks (Muon, Soap) turun dari 1,4× (0,1B) ke 1,1× (1,2B) | 10 optimizer, 4 skala 0,1B–1,2B, rasio data 1–8× optimum Chinchilla, dibandingkan di akhir training |
| Magakyan, Parrilo, Ozdaglar 2026, arXiv 2606.04058 | NS 5 langkah standar tetap cukup untuk sebagian besar layer, tetapi beberapa layer akhir akan masuk rezim gagal NS pada skala frontier | 77M–2,8B parameter, kuantil nilai singular buffer momentum |

Fakta adopsi (dinyatakan resmi oleh pembuat model): Kimi K2 (arXiv 2507.20534) memakai MuonClip (Muon + QK-clip) dan pretraining 15,5T token "with zero loss spike"; DeepSeek-V4 (arXiv 2606.19348) memakai Muon untuk sebagian besar modul dengan weight decay, trik Nesterov, penskalaan RMS update, dan "hybrid Newton-Schulz iterations" (10 iterasi: 8 dengan koefisien (3,4445; −4,7750; 2,0315) untuk konvergensi cepat, lalu 2 dengan (2; −1,5; 0,5) yang menstabilkan nilai singular tepat di 1, jawaban langsung atas \(\varphi(1) = 0{,}701\) di atas; QK-Clip tidak dipakai karena RMSNorm diterapkan pada query dan entri KV), sedangkan AdamW dipertahankan untuk embedding, prediction head, bias statis dan faktor gating modul mHC, serta bobot RMSNorm.

### 2.8 Learning-rate schedule dan gradient clipping (`s-schedule`)

**Warmup.** Naikkan lr dari kecil ke lr puncak selama W langkah. Alasan praktis: di awal, \(\hat v\) Adam ditaksir dari sedikit sampel dan kelengkungan bisa besar; langkah penuh berisiko meledak. Goyal dkk. (2017) memakai warmup bertahap untuk SGD minibatch besar.

**Bentuk umum** (T total langkah, W warmup, \(\eta_{\max}\), \(\eta_{\min}\)):
- cosine: \(\eta_t = \eta_{\min} + \tfrac12(\eta_{\max}-\eta_{\min})\bigl(1+\cos(\pi\frac{t-W}{T-W})\bigr)\) untuk t ≥ W (Loshchilov & Hutter, SGDR, tanpa restart);
- linear decay: \(\eta_t = \eta_{\max}(1 - \frac{t-W}{T-W})\);
- OneCycle (Smith & Topin): naik dari \(\eta_{\max}/25\) ke \(\eta_{\max}\) selama 30% langkah, lalu turun (cosine) ke \(\eta_{\max}/(25\cdot 10^4)\); momentum bergerak berlawanan 0,95 → 0,85 → 0,95 (default `OneCycleLR`);
- WSD (warmup–stable–decay): lr konstan lama lalu turun cepat di akhir; populer untuk LLM 2024–2026 karena checkpoint "stable" bisa dilanjutkan (catatan saja; detail resep milik M16).

**Angka [dijalankan]** (T = 1000, W = 100, \(\eta_{\max}\) = 10⁻³, \(\eta_{\min}\) = 10⁻⁴): η₀ = 0, η₅₀ = 5·10⁻⁴, η₁₀₀ = 10⁻³, η₅₅₀ = 5,5·10⁻⁴, η₉₉₉ = 1,000027·10⁻⁴. Luas (jumlah lr): 0,54495, dibanding konstan 1,0 dan linear ke 0 0,5005. Untuk Adam, luas ini kira-kira "anggaran jarak" total per koordinat (karena |langkah| ≲ lr).

**Gradient clipping.** \(g \leftarrow g\cdot\min\bigl(1, \frac{c}{\lVert g\rVert_2 + 10^{-6}}\bigr)\) dengan norma dihitung atas *semua* parameter sekaligus (`clip_grad_norm_`, mengembalikan norma sebelum dipotong). Arah tetap, panjang dibatasi. Dipopulerkan untuk RNN oleh Pascanu dkk. (2013). Praktik LLM: Llama 2 memakai clipping 1,0 (§5).

### 2.9 Inisialisasi, vanishing dan exploding gradient (`s-inisialisasi`)

**Penurunan varians maju (wajib).** \(z_j = \sum_{i=1}^{n_{in}} w_{ji}x_i\) dengan \(w\) dan \(x\) independen, rata-rata nol:
$$\mathrm{Var}(z_j) = n_{in}\,\mathrm{Var}(w)\,\mathrm{Var}(x)$$
- Linear/tanh di sekitar 0 (\(\tanh(z)\approx z\)): agar varians tidak berubah antar layer, \(n_{in}\mathrm{Var}(w) = 1\).
- Mundur: \(\delta x_i = \sum_j w_{ji}\delta z_j\) → \(\mathrm{Var}(\delta x) = n_{out}\mathrm{Var}(w)\mathrm{Var}(\delta z)\) → butuh \(n_{out}\mathrm{Var}(w) = 1\).
- **Xavier/Glorot** (2010) berkompromi: \(\mathrm{Var}(w) = 2/(n_{in}+n_{out})\). Versi uniform \(U(-a,a)\) punya varians \(a^2/3\), jadi \(a = \sqrt{6/(n_{in}+n_{out})}\): persis persamaan (16) "normalized initialization" di makalah.
- **He/Kaiming** (2015): untuk ReLU dan \(z\) simetris, \(\mathbb{E}[\mathrm{relu}(z)^2] = \mathrm{Var}(z)/2\). Agar \(\mathbb{E}[x^2]\) tetap, \(n_{in}\mathrm{Var}(w)\cdot\frac12 = 1\) → \(\mathrm{Var}(w) = 2/n_{in}\).

**Cek numerik [dijalankan].** \(\mathbb{E}[\mathrm{relu}(z)^2]\) untuk \(z\sim N(0,1)\) (10⁶ sampel) = 0,5019. Satu layer 512 input, \(x\sim N(0,1)\): std bobot 1 → Var(z) = 512,03; Xavier → 1,0016; He → 1,9939 dan sesudah ReLU \(\mathbb{E}[a^2]\) = 0,9975; std 0,01 → 0,0510. Fungsi PyTorch (n = 256): `xavier_uniform_` var 3,884·10⁻³ (teori 3,906·10⁻³), `kaiming_normal_` 7,876·10⁻³ (teori 7,812·10⁻³), default `nn.Linear` 1,306·10⁻³ (teori \(1/(3n)\) = 1,302·10⁻³). `calculate_gain`: relu √2, tanh 5/3, linear 1, leaky_relu(0) √2.

**Default `nn.Linear` bukan Xavier dan bukan He.** Source torch 2.16: `kaiming_uniform_(weight, a=math.sqrt(5))`, setara \(U(-1/\sqrt{n_{in}}, 1/\sqrt{n_{in}})\), varians \(1/(3n_{in})\). Ini aman untuk jaringan dangkal, tetapi sinyal mengecil pada jaringan dalam tanpa normalisasi.

**Vanishing/exploding (simulasi [dijalankan], sidecar `inisialisasi`).** 50 layer lebar 64, batch 32, tanpa bias, RNG `IMG.rng` seed 7; std aktivasi dan norma gradien \(\lVert\partial L/\partial W_l\rVert_F\) di layer 1 / 10 / 50:

| Konfigurasi | std aktivasi | norma gradien | Diagnosis |
|---|---|---|---|
| N(0,1) + tanh | 0,95 / 0,95 / 0,95 | 4,0·10¹⁵ / 8,2·10¹² / 2,9 | tanh jenuh di ±1; gradien meledak ke arah input |
| std 0,01 + tanh | 0,080 / 1,3·10⁻¹¹ / 1,4·10⁻⁵⁵ | ~2·10⁻⁵³ di semua layer | sinyal mati |
| Xavier + tanh | 0,63 / 0,25 / 0,082 | 1,09 / 1,47 / 1,00 | sinyal menyusut pelan (alasan gain 5/3 untuk tanh) |
| He + tanh | 0,72 / 0,57 / 0,55 | 58 / 33 / 4,6 | stabil maju, gradien tumbuh ke input |
| N(0,1) + ReLU | 4,7 / 2,5·10⁷ / 3,4·10³⁷ | ~10³⁸ | meledak ×5,7 per layer (\(\sqrt{64/2}\)) |
| Xavier + ReLU | 0,59 / 0,023 / 2,4·10⁻⁸ | ~4·10⁻⁷ | varians terbelah dua tiap layer |
| He + ReLU | 0,84 / 0,75 / 0,81 | 8,7 / 13,9 / 11,2 | stabil |
| Xavier + linear | 1,01 / 1,18 / 1,02 | 9,9 / 14,4 / 12,1 | stabil |
| He + ReLU + residual | 1,30 / 90,6 / 2,6·10¹¹ | 7·10¹¹ / 4·10¹¹ / 2·10¹² | residual tanpa normalisasi menggandakan varians tiap blok |
| He + ReLU + residual + RMSNorm | 1,29 / 2,94 / 5,09 | 16,3 / 8,8 / 8,3 | tumbuh ≈ √L, gradien sehat |
| std 0,01 + ReLU + RMSNorm (tanpa residual) | 0,047 / 0,034 / 0,039 | 4,44 / 3,90 / 9,59 | normalisasi membuat skala bobot nyaris tak berpengaruh pada gradien (sama dengan He + RMSNorm: 4,44 / 3,91 / 9,61) |

**Pratinjau obat (rinci di M12).** Normalisasi (LayerNorm/RMSNorm) mengembalikan skala setiap layer; residual connection memberi jalur identitas bagi gradien. Simulasi menunjukkan keduanya perlu bersama: residual saja meledak, residual + normalisasi tumbuh hanya ≈ √L.

### 2.10 Generalisasi dan regularisasi (`s-generalisasi`)

- **Train/validation/test.** Train untuk memperbarui bobot; validation untuk memilih hyperparameter dan titik berhenti; test disentuh sekali di akhir. Loss train yang turun hanya berarti model makin cocok dengan data latih.
- **Overfitting** = celah train–validation melebar. Rekaman [smoke] (sidecar `overfit_rekaman`; MLP 1-32-32-1 tanh, AdamW lr 10⁻², full batch, 3000 langkah, \(y = \sin 3x + 0{,}3\varepsilon\), lantai validasi = varians noise 0,09):

| Data latih | Regularisasi | train MSE akhir | val MSE akhir | val minimum @ langkah |
|---|---|---|---|---|
| 12 | — | 0,0000 | 0,2266 | 0,1448 @ 600 |
| 12 | dropout 0,2 | 0,0126 | 0,1673 | 0,1338 @ 1550 |
| 12 | weight decay 0,3 (AdamW) | 0,0047 | 0,1624 | 0,1410 @ 350 |
| 48 | — | 0,0387 | 0,2388 | 0,0863 @ 150 |
| 48 | dropout 0,2 | 0,0755 | 0,0896 | 0,0889 @ 2500 |
| 48 | weight decay 0,3 (AdamW) | 0,0558 | 0,1279 | 0,0871 @ 200 |

  Ini angka model mainan untuk menguji lab, bukan hasil untuk dikutip. Polanya yang diajarkan: tanpa regularisasi, validation mencapai minimum lalu naik (titik early stopping); dropout dan data lebih banyak menahan kenaikan itu.
- **Weight decay.** Menarik bobot ke 0 setiap langkah (\(\theta \leftarrow \theta(1-\eta\lambda)\)). Untuk Adam pakai AdamW (§2.7).
- **Dropout** (Srivastava dkk. 2014). Saat training setiap elemen di-nol-kan dengan peluang p dan yang tersisa dikali \(1/(1-p)\) (*inverted dropout*); saat evaluasi identitas. Cek [dijalankan]: `Dropout(0.5)` pada vektor satu, seed 0 → [0, 0, 2, 0, 0, 0, 2, 2]; mode `eval()` → [1, 1, 1]. Lupa `model.eval()` saat validasi = validasi berderau dan terlalu pesimis.
- **Early stopping.** Simpan checkpoint dengan val loss terbaik; berhenti bila tidak membaik selama k evaluasi.
- **Label smoothing.** Target \(y^{LS} = (1-\varepsilon)\,y + \varepsilon/K\). Di PyTorch `F.cross_entropy(..., label_smoothing=ε)` (parameter ada di signature torch 2.16). Loss minimum tidak lagi 0, melainkan entropi \(y^{LS}\). Diperkenalkan Szegedy dkk. (2016, Inception v3).
- **Double descent** (Nakkiran dkk. 2019, arXiv 1912.02292; istilah dari Belkin dkk. 2019). Kondisi Gambar 1: ResNet18 dengan lebar k (lebar layer [k, 2k, 4k, 8k]; k = 64 adalah ResNet18 standar), CIFAR-10 dengan 15% label noise, data augmentation, Adam selama 4K epoch. Bentuk: test error turun, naik ke puncak di sekitar **ambang interpolasi** (model baru saja mampu mencapai train error ≈ 0), lalu turun lagi untuk model lebih besar. Klaim makalah: puncak "systematically occurs at the interpolation threshold"; ada rezim di mana menambah data (bahkan empat kali) memperburuk test; fenomena serupa terjadi terhadap jumlah epoch (*epoch-wise*). Angka per titik hanya ada di gambar, jadi tidak disalin.
- **Grokking** (Power dkk. 2022, arXiv 2201.02177). Kondisi: persamaan a∘b = c sebagai token; contoh utama pembagian mod 97 dengan 50% pasangan sebagai data latih; transformer 2 layer, lebar 128, 4 head, ±4·10⁵ parameter non-embedding; AdamW lr 10⁻³, weight decay 1, β₁ = 0,9, β₂ = 0,98, warmup linear 10 update, minibatch 512 atau setengah data latih (mana yang lebih kecil), anggaran 10⁵ update untuk sebagian besar eksperimen. Bentuk Gambar 1: akurasi latih mendekati sempurna di < 10³ langkah, hampir tidak ada generalisasi sampai 10⁵ langkah, akurasi validasi mencapai level latih mendekati 10⁶ langkah. Temuan: waktu menuju 99% validasi naik cepat saat fraksi data latih turun; weight decay paling efektif meningkatkan generalisasi.
- **Miskonsepsi.** "Loss training turun berarti model makin pintar": tabel di atas menunjukkan train MSE 0,0000 bersamaan dengan val MSE yang memburuk dari 0,145 ke 0,227.

### 2.11 Debugging training (`s-debug-training`)

Daftar periksa (diadaptasi dari Karpathy 2019 *A Recipe for Training Neural Networks*: "verify loss @ init", "init well", "input-independent baseline", "overfit one batch"), divalidasi pada prototipe `training_loop_minimal.py` [smoke]:
1. **Loss awal ≈ ln K** (K kelas; untuk LM, K = V). Spiral 4 kelas, MLP 2-64-64-4: loss awal 1,379 vs ln 4 = 1,3863; lapisan akhir dinolkan → tepat 1,3863; ×10 → 1,540; ×100 → 8,015. Untuk LM: ln 512 = 6,24 (model 260K), ln 50.257 = 10,82 (GPT-2), angka dari R03.
2. **Overfit satu batch** (16 contoh, AdamW 10⁻², tanpa decay): 1,413 → 0,153 (50 langkah) → 0,0048 (100) → 0,00042 (300). Bila tidak bisa mendekati 0, ada bug di model, loss, atau label.
3. **Pantau norma gradien** (nilai yang dikembalikan `clip_grad_norm_`): pada training sehat 600 langkah nilainya ±0,34–0,45; lonjakan berarti lr terlalu besar atau data aneh.
4. **NaN/Inf**: cek `torch.isfinite(loss)` sebelum backward; SGD lr 50 membuat loss 1,379 → 6,871 → 7.796 dalam dua langkah.
5. **Reproduksibilitas**: `torch.manual_seed(0)` + generator data dengan seed → urutan loss identik bit-per-bit di CPU (dicek); seed berbeda → loss akhir 0,1952 vs 0,2224.
6. **Lupa `zero_grad`**: norma gradien persis 2× setelah backward kedua.
7. **Presisi float** (`torch.finfo`, [dijalankan]): float32 eps 1,19·10⁻⁷ dan maksimum 3,40·10³⁸ (1e8 + 1 == 1e8 bernilai `True`); bfloat16 eps 0,0078125 (256 + 1 = 256 dalam bf16) dengan maksimum ±3,39·10³⁸; float16 maksimum 65.504. Rincian mixed precision milik M16.

**Membaca kurva loss** (dasar untuk G7): train dan val turun bersama → belum konvergen, lanjutkan; train turun, val naik → overfitting; keduanya tinggi dan datar → underfitting atau lr terlalu kecil; loss naik tajam atau NaN → lr terlalu besar, init buruk, atau bug numerik.

## 3. Detail arsitektur & layer

Modul ini tidak punya arsitektur model sendiri. Struktur setara yang perlu tabel: jaringan contoh di lab dan kode, serta state optimizer.

**Jaringan contoh.**

| Nama | Dipakai di | Layer | Shape keluaran | Parameter |
|---|---|---|---|---|
| MLP 2-2-1 | `lab-backprop-stepper` | Linear(2→2) + tanh, Linear(2→1), loss MSE | (1,) | 6 + 3 = 9 |
| MLP 2-2-2 | §2.3, contoh hitung | Linear(2→2) + tanh, Linear(2→2), softmax, CE | (2,) | 6 + 6 = 12 |
| MLP 2-64-64-4 | `training_loop_minimal.py` | Linear(2→64) + ReLU, Linear(64→64) + ReLU, Linear(64→4) | (B, 4) | 192 + 4.160 + 260 = 4.612 |
| MLP 1-32-32-1 | `lab-overfit` | Linear(1→32) + tanh [+ dropout], Linear(32→32) + tanh [+ dropout], Linear(32→1) | (B, 1) | 64 + 1.056 + 33 = 1.153 |
| Tumpukan 50 × Linear(64→64) | `lab-inisialisasi-gradien` | tanpa bias; aktivasi linear/tanh/ReLU; opsi residual dan RMSNorm tanpa gain (eps 10⁻⁵) | (32, 64) | 50 × 4.096 = 204.800 |

**State optimizer per parameter** (dari `_init_group` source torch 2.16; hitungan memori skala besar milik M16):

| Optimizer | State per elemen | Nama state di `optimizer.state[p]` |
|---|---|---|
| SGD tanpa momentum | 0 | — |
| SGD + momentum | 1 | `momentum_buffer` |
| Adam / AdamW | 2 (+ `step` skalar) | `exp_avg`, `exp_avg_sq`, `step` |
| Adam/AdamW + amsgrad | 3 | + `max_exp_avg_sq` |
| Muon | 1 | `momentum_buffer` |

**Alur satu langkah training** (urutan yang harus sama di semua kode modul): `model.train()` → forward → loss → `opt.zero_grad(set_to_none=True)` → `loss.backward()` → (opsional) `clip_grad_norm_` → `opt.step()` → `sched.step()` → logging dengan `.item()`. Evaluasi: `model.eval()` + `torch.no_grad()`.

## 4. Kode terverifikasi & referensi fungsi

Lingkungan: Python 3.12.10, torch 2.16.0+cpu, numpy 2.5.5, transformers 5.27.1 (hanya untuk cek schedule HF). Skrip riset ada di `.work/scratch/riset-M05/` (`turunan.py`, `optim_uji.py`, `lanskap_schedule.py`, `simulasi.py`, `smoke.py`, `micrograd_id.py`, `sidecar.py`). Signature di kartu fungsi berasal dari `inspect.signature` pada versi terpasang.

### 4.1 Mesin autograd skalar `[dijalankan]`

Inti `code/micrograd_id.py` (versi lengkap dengan `exp`, `log`, `relu`, `__pow__`, `__truediv__` ada di skrip riset dan lolos 7 kasus uji):

```python
import math

class Value:
    """Satu angka skalar yang mengingat dari operasi apa ia dibuat."""
    def __init__(self, data, _anak=(), _op=""):
        self.data, self.grad = float(data), 0.0
        self._backward = lambda: None
        self._prev, self._op = set(_anak), _op

    def __add__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data + other.data, (self, other), "+")
        def _backward():
            self.grad += out.grad          # += : simpul bisa dipakai berkali-kali
            other.grad += out.grad
        out._backward = _backward
        return out

    def __mul__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data * other.data, (self, other), "*")
        def _backward():
            self.grad += other.data * out.grad
            other.grad += self.data * out.grad
        out._backward = _backward
        return out

    def tanh(self):
        t = math.tanh(self.data)
        out = Value(t, (self,), "tanh")
        def _backward():
            self.grad += (1 - t * t) * out.grad   # memakai t hasil forward
        out._backward = _backward
        return out

    def backward(self):
        urut, dikunjungi = [], set()
        def bangun(v):
            if v not in dikunjungi:
                dikunjungi.add(v)
                for a in v._prev:
                    bangun(a)
                urut.append(v)
        bangun(self)
        self.grad = 1.0
        for v in reversed(urut):
            v._backward()
```

Keluaran uji terhadap PyTorch (float64, toleransi 10⁻¹²):

```text
a*b + c                      = 4.000000 | grad: a=-3.000000, b=2.000000, c=1.000000 | cocok PyTorch: True
(a*b + c) * f                = -8.000000 | grad: a=6.000000, b=-4.000000, c=-2.000000, f=4.000000 | cocok PyTorch: True
tanh(x1*w1 + x2*w2 + b)      = 0.707107 | grad: x1=-1.500000, x2=0.500000, w1=1.000000, w2=0.000000, b=0.500000 | cocok PyTorch: True
a*a + a                      = 12.000000 | grad: a=7.000000 | cocok PyTorch: True
exp(a) / (exp(a) + exp(b))   = 0.268941 | grad: a=0.196612, b=-0.196612 | cocok PyTorch: True
relu(a*b) + a**2             = 4.000000 | grad: a=-4.000000, b=0.000000 | cocok PyTorch: True
log(a) * b - c / a           = -1.653426 | grad: a=1.250000, b=0.693147, c=-0.500000 | cocok PyTorch: True
SEMUA COCOK: True
```

### 4.2 Optimizer dari nol vs `torch.optim` `[dijalankan]`

Inti `code/optimizer_dari_nol.py`. Aturan disalin dari source torch 2.16.0; tiga langkah pada \(f = \frac12(\theta_1^2 + 10\theta_2^2)\) dari [1; −2] cocok dengan torch < 10⁻⁹ (float64).

```python
import math, torch

def sgd_step(th, g, buf, lr, momentum=0.0, dampening=0.0, weight_decay=0.0, nesterov=False):
    if weight_decay: g = g + weight_decay * th              # L2 masuk ke gradien
    if momentum:
        buf = g.clone() if buf is None else momentum * buf + (1 - dampening) * g
        g = g + momentum * buf if nesterov else buf
    return th - lr * g, buf

def adam_step(th, g, m, v, t, lr, b1=0.9, b2=0.999, eps=1e-8, weight_decay=0.0, decoupled=False):
    if weight_decay:
        if decoupled: th = th * (1 - lr * weight_decay)     # AdamW: decay terpisah
        else: g = g + weight_decay * th                     # Adam: L2
    m = b1 * m + (1 - b1) * g
    v = b2 * v + (1 - b2) * g * g
    denom = v.sqrt() / math.sqrt(1 - b2 ** t) + eps         # eps sesudah koreksi bias
    return th - (lr / (1 - b1 ** t)) * m / denom, m, v

def newton_schulz5(G, abc=(3.4445, -4.7750, 2.0315), steps=5, eps=1e-7):
    a, b, c = abc
    X = G.to(dtype=torch.bfloat16, copy=True)               # sama seperti torch: bf16
    tr = G.size(0) > G.size(1)
    if tr: X = X.T
    X.div_(X.norm().clamp(min=eps))
    for _ in range(steps):
        S = X @ X.T
        X = torch.addmm(X, torch.addmm(S, S, S, beta=b, alpha=c), X, beta=a)
    return X.T if tr else X

def muon_step(W, G, buf, lr=0.02, weight_decay=0.1, momentum=0.95, nesterov=True):
    buf.lerp_(G, 1 - momentum)
    U = G.lerp(buf, momentum) if nesterov else buf
    O = newton_schulz5(U)
    A, B = W.shape
    W.mul_(1 - lr * weight_decay)
    W.add_(O, alpha=-lr * math.sqrt(max(1, A / B)))         # adjust_lr_fn=None ("original")
    return W, buf
```

Keluaran nyata (torch 2.16.0+cpu; sidecar `optimizer_3_langkah`, `muon_3_langkah`):

```text
SGD lr=0.1: [[0.9, 0.0], [0.81, -0.0], [0.729, 0.0]] | manual cocok=True
SGD lr=0.1 momentum=0.9: [[0.9, 0.0], [0.72, 1.8], [0.486, 1.62]] | manual cocok=True
SGD lr=0.1 momentum=0.9 nesterov: [[0.81, 1.8], [0.5751, -0.0], [0.327321, 0.0]] | manual cocok=True
SGD lr=0.1 momentum=0.9 dampening=0.5: [[0.9, 0.0], [0.765, 1.8], [0.60525, 2.52]] | manual cocok=True
SGD lr=0.1 weight_decay=0.1: [[0.89, 0.02], [0.7921, -0.0002], [0.704969, 2e-06]] | manual cocok=True
Adam lr=0.1: [[0.900000001, -1.9], [0.8004122297, -1.8001664857], [0.7015862745, -1.7006233914]] | manual cocok=True
Adam lr=0.1 weight_decay=0.1 (L2): [[0.9000000009, -1.9], [0.8004122295, -1.8001664857], [0.7015862742, -1.7006233914]] | manual cocok=True
AdamW lr=0.1 weight_decay=0.1: [[0.890000001, -1.88], [0.781571857, -1.7614089502], [0.6751012232, -1.644368683]] | manual cocok=True
AdamW lr=0.1 (weight_decay default 0.01): [[0.899000001, -1.898], [0.7985190282, -1.7962725882], [0.6989111847, -1.6949445138]] | manual cocok=True
Adam lr=0.1 amsgrad: [[0.900000001, -1.9], [0.8004122297, -1.8001664857], [0.7015862745, -1.7006233914]] | manual cocok=True
Adam float32 default/foreach/fused: identik [0.7015862464904785, -1.7006233930587769]
Muon langkah 1..3: selisih maks manual(addmm bf16) vs torch = 0.000e+00
Muon 2x3 langkah 1: [[0.98175, 0.490055, -0.490641], [0.197286, -0.981828, 0.294283]]
Muon param 1D -> Muon only supports 2D parameters whereas we found a parameter with size: torch.Size([3])
```

Catatan resep: bila Newton–Schulz ditulis dengan `@` dan penjumlahan biasa (bukan `torch.addmm`), pembulatan bf16 berbeda dan selisihnya terhadap torch sampai 9,6·10⁻⁴ pada nilai berorde 1. Uji `code/optimizer_dari_nol.py` untuk Muon: pakai `torch.addmm` (identik) atau toleransi `atol=2e-3`.

### 4.3 Training loop minimal `[smoke]`

Prototipe `code/training_loop_minimal.py` (17 detik termasuk impor torch, lebih banyak untuk demo daftar periksa):

```python
import math, torch, torch.nn as nn, torch.nn.functional as F
torch.manual_seed(0)
K = 4                                                     # pada LM: K = V
model = nn.Sequential(nn.Linear(2, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, K))
opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.01)
steps, warm = 600, 30
sched = torch.optim.lr_scheduler.LambdaLR(
    opt, lambda t: min(1.0, (t + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(t, steps) / steps)))
g = torch.Generator().manual_seed(0)
with torch.no_grad():
    print("loss awal", F.cross_entropy(model(Xtr), Ytr).item(), "vs ln K", math.log(K))
for it in range(steps):
    idx = torch.randint(0, len(Ytr), (64,), generator=g)
    loss = F.cross_entropy(model(Xtr[idx]), Ytr[idx])
    if not torch.isfinite(loss):
        raise RuntimeError(f"loss tidak finite di langkah {it}")
    opt.zero_grad(set_to_none=True)
    loss.backward()
    gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)   # norma SEBELUM dipotong
    opt.step(); sched.step()
```

Keluaran nyata (data spiral 4 kelas, 320 latih / 80 validasi):

```text
1) loss awal vs ln K = 1.3863 | last_scale=1.0: 1.3790 | 0.0: 1.3863 | 10.0: 1.5400 | 100.0: 8.0145
2) overfit satu batch: it=0 1.41298 | it=50 0.15321 | it=100 0.00484 | it=300 0.00042
3) it=0: loss=1.3599 grad_norm=0.419 lr=2.00e-04 val_acc=0.250 | it=150: 0.6426 0.342 2.56e-03 0.850
   it=300: 0.3104 0.447 1.49e-03 0.900 | it=450: 0.2015 0.435 4.34e-04 0.938 | akhir: loss=0.2224 val_acc=0.938
4) reproduksibilitas seed sama: identik bit-per-bit = True
5) SGD lr=50: it=0 1.379 | it=1 6.871 | it=2 7796
6) lupa zero_grad: norma grad 0.02995 -> 0.05990 (rasio 2.000)
```

### 4.4 Schedule `[dijalankan]`

```python
from torch.optim.lr_scheduler import LambdaLR, LinearLR, CosineAnnealingLR, SequentialLR, OneCycleLR
T, W, lr_max, lr_min = 1000, 100, 1e-3, 1e-4
def lam(t):
    if t < W: return t / W                                # λ(0)=0 → langkah pertama lr=0
    return (lr_min + 0.5 * (lr_max - lr_min) * (1 + math.cos(math.pi * (t - W) / (T - W)))) / lr_max
s1 = LambdaLR(opt, lam)
s2 = SequentialLR(opt, [LinearLR(opt, start_factor=0.01, total_iters=W),
                        CosineAnnealingLR(opt, T_max=T - W, eta_min=lr_min)], milestones=[W])
```

```text
t=0: LambdaLR=0.000000e+00  SequentialLR=1.000000e-05
t=100: LambdaLR=1.000000e-03  SequentialLR=1.000000e-03
t=550: 5.500000e-04 (keduanya) | t=999: 1.000027e-04 (keduanya)
LinearLR start_factor=0 -> Starting multiplicative factor expected to be greater than 0 and less or equal to 1.
CosineAnnealingLR T_max=10 selama 25 langkah (×1e3): 1.0 ... 0.0245, 0.0 (t=10), 0.0245, ..., 1.0 (t=20), 0.9755 ...
OneCycleLR max_lr=1e-2 total=100: lr t0=4.0e-04, t29=1.0e-02, t99=4.0e-08; momentum 0.95 -> 0.8501 -> 0.95
transformers 5.27.1 get_cosine_schedule_with_warmup: t0=0.0, t100=1.0e-03, t999=3.046171e-09
```

`SequentialLR` tidak memunculkan peringatan di torch 2.16 (dicek dengan `warnings.catch_warnings`).

### 4.5 Kartu fungsi (torch 2.16.0+cpu)

URL dokumentasi berpola `https://docs.pytorch.org/docs/stable/generated/<nama>.html`; per 24 Des 2026 semua URL stable dialihkan ke `…/docs/2.16/…` (dicek untuk 16 fungsi; judul halaman 2.16 dicek untuk Muon, AdamW, `clip_grad_norm_`). Fungsi `nn.init` ada di `https://docs.pytorch.org/docs/stable/nn.init.html`.

**`torch.Tensor.backward`** — `backward(self, gradient=None, retain_graph=None, create_graph=False, inputs=None, *, disallow_implicit_grad_accumulation=False)`

| Parameter | Tipe | Default | Arti |
|---|---|---|---|
| `gradient` | Tensor | None | gradien hulu; wajib bila tensor bukan skalar |
| `retain_graph` | bool | None (= `create_graph`) | pertahankan graf untuk backward kedua |
| `create_graph` | bool | False | bangun graf turunan (turunan kedua) |
| `inputs` | Tensor/urutan | None | hanya akumulasi ke tensor ini |
| `disallow_implicit_grad_accumulation` | bool | False | error bila tensor dipakai >1 kali di forward |

Return `None`; efek samping: `.grad` leaf **dijumlahkan**. Jebakan: backward kedua pada graf yang sama → `RuntimeError` kecuali `retain_graph=True`; lupa `zero_grad` menggandakan gradien.

**`torch.autograd.grad`** — `grad(outputs, inputs, grad_outputs=None, retain_graph=None, create_graph=False, only_inputs=True, allow_unused=None, is_grads_batched=False, materialize_grads=False, *, disallow_implicit_grad_accumulation=False) -> tuple[Tensor, ...] | dict[str, Tensor]`

| Parameter | Tipe | Default | Arti |
|---|---|---|---|
| `outputs` | Tensor/urutan | — | yang diturunkan |
| `inputs` | Tensor/urutan/Mapping | — | terhadap apa; Mapping (mis. `dict(model.named_parameters())`) mengembalikan dict |
| `grad_outputs` | Tensor/urutan | None | gradien hulu untuk output non-skalar |
| `create_graph` | bool | False | untuk turunan orde dua |
| `allow_unused` | bool | None | izinkan input yang tidak dipakai (hasil `None`) |
| `materialize_grads` | bool | False | ganti `None` dengan nol |

Return tuple (atau dict) gradien ber-shape sama dengan input; **tidak** menyentuh `.grad`. Jebakan: input yang tak terpakai → error kecuali `allow_unused=True`.

**`torch.no_grad`** — kelas `no_grad()`; dipakai sebagai context manager atau dekorator. Di dalamnya hasil operasi `requires_grad=False`, tanpa graf, hemat memori. Jebakan: update manual parameter (`p -= lr * p.grad`) wajib di dalam `no_grad`; `optimizer.step()` sudah didekorasi `@torch.no_grad()` (terlihat di source Muon).

**`torch.Tensor.detach`** — `detach() -> Tensor` (builtin; signature dari docstring: "Returns a new Tensor, detached from the current graph."). Tensor baru berbagi storage, `requires_grad=False`. Jebakan: mengubah hasil detach secara in-place ikut mengubah tensor asal; untuk salinan independen pakai `.detach().clone()`.

**`torch.optim.SGD`** — `SGD(params, lr=0.001, momentum=0, dampening=0, weight_decay=0, nesterov=False, *, maximize=False, foreach=None, differentiable=False, fused=None)`

| Parameter | Tipe | Default | Arti |
|---|---|---|---|
| `lr` | float/Tensor | 0.001 | η |
| `momentum` | float | 0 | μ; buffer langkah pertama = g |
| `dampening` | float | 0 | buffer = μ·buf + (1 − dampening)·g |
| `weight_decay` | float/Tensor | 0 | L2: g ← g + λθ |
| `nesterov` | bool | False | g ← g + μ·buf (butuh momentum > 0, dampening 0) |
| `maximize` | bool | False | naik gradien |

State: `momentum_buffer`. Jebakan: lr efektif dengan momentum ≈ lr/(1 − μ).

**`torch.optim.Adam`** — `Adam(params, lr=0.001, betas=(0.9, 0.999), eps=1e-08, weight_decay=0, amsgrad=False, *, foreach=None, maximize=False, capturable=False, differentiable=False, fused=None, decoupled_weight_decay=False)`

| Parameter | Tipe | Default | Arti |
|---|---|---|---|
| `lr` | float/Tensor | 0.001 | η |
| `betas` | tuple | (0.9, 0.999) | β₁, β₂ |
| `eps` | float | 1e-08 | ditambahkan pada \(\sqrt{\hat v}\) yang sudah dikoreksi |
| `weight_decay` | float | 0 | **L2** (masuk gradien) kecuali `decoupled_weight_decay=True` |
| `amsgrad` | bool | False | max atas v belum dikoreksi |
| `fused` | bool | None | kernel gabungan; CPU termasuk perangkat yang didukung (`_get_fused_kernels_supported_devices`) |
| `decoupled_weight_decay` | bool | False | True = AdamW |

State: `step`, `exp_avg`, `exp_avg_sq` (+ `max_exp_avg_sq`). Default di CPU: jalur single-tensor (`foreach` hanya default di cuda/xpu/mtia). Hasil float32 default, `foreach=True`, `fused=True` identik pada uji tiga langkah.

**`torch.optim.AdamW`** — `AdamW(params, lr=0.001, betas=(0.9, 0.999), eps=1e-08, weight_decay=0.01, amsgrad=False, *, maximize=False, foreach=None, capturable=False, differentiable=False, fused=None)`. Subkelas `Adam` dengan `decoupled_weight_decay=True` (dipaksa juga saat `load_state_dict`). Beda yang sering terlewat: default `weight_decay=0.01` (Adam: 0). Decay berlaku untuk semua parameter di grup, termasuk bias dan bobot norm, kecuali dipisah ke grup `weight_decay=0`. `transformers.AdamW` sudah tidak ada (FACTS §2).

**`torch.optim.Muon`** — `Muon(params, lr=0.001, weight_decay=0.1, momentum=0.95, nesterov=True, ns_coefficients=(3.4445, -4.775, 2.0315), eps=1e-07, ns_steps=5, adjust_lr_fn=None)`

| Parameter | Tipe | Default | Arti |
|---|---|---|---|
| `lr` | float | 0.001 | η (contoh di docstring memakai 0.02) |
| `weight_decay` | float | 0.1 | decay terpisah θ ← θ(1 − ηλ) |
| `momentum` | float | 0.95 | μ untuk buffer EMA |
| `nesterov` | bool | True | update = lerp(g, buf, μ) |
| `ns_coefficients` | tuple 3 float | (3.4445, −4.775, 2.0315) | koefisien polinom Newton–Schulz |
| `eps` | float | 1e-07 | batas bawah norma Frobenius |
| `ns_steps` | int | 5 | jumlah iterasi (harus < 100) |
| `adjust_lr_fn` | str/None | None | None/"original": √max(1, A/B); "match_rms_adamw": 0,2·√max(A, B); "spectral_unclamped": √(A/B) |

Return: optimizer; state `momentum_buffer`. Jebakan: hanya parameter 2D (`ValueError` di konstruktor); Newton–Schulz dalam bf16; `foreach` belum didukung; tidak ada `maximize`. Tersedia sejak torch 2.9 (halaman dokumentasi 2.9 ada, 2.8 tidak).

**`torch.optim.lr_scheduler.LambdaLR`** — `LambdaLR(optimizer, lr_lambda, last_epoch=-1)`. lr = lr_awal × `lr_lambda(k)` dengan k = jumlah `scheduler.step()` sejauh ini (0 saat dibuat). `lr_lambda` boleh daftar fungsi, satu per param group. Jebakan: λ(0) = 0 membuat langkah optimizer pertama ber-lr 0; panggil `sched.step()` **sesudah** `opt.step()`.

**`torch.optim.lr_scheduler.CosineAnnealingLR`** — `CosineAnnealingLR(optimizer, T_max, eta_min=0.0, last_epoch=-1)`. Rumus rekursif (bisa dirantai) yang sama dengan bentuk tertutup cosine bila tidak ada pengubah lain. Jebakan: **tidak berhenti di `T_max`**; lr naik lagi dengan periode 2·T_max (uji: 0 di t = 10, kembali 1,0 di t = 20).

**`torch.optim.lr_scheduler.SequentialLR`** — `SequentialLR(optimizer, schedulers, milestones, last_epoch=-1)`. Menjalankan scheduler ke-i sampai milestone ke-i. Dengan `LinearLR(start_factor=0.01, total_iters=100)` lalu cosine: t = 0 → 10⁻⁵, t = 100 → 10⁻³, sesudahnya identik dengan `LambdaLR`. Jebakan: `LinearLR` tidak menerima `start_factor=0`; `len(milestones)` harus `len(schedulers) - 1`.

**`torch.nn.utils.clip_grad_norm_`** — `clip_grad_norm_(parameters, max_norm, norm_type=2.0, error_if_nonfinite=False, foreach=None) -> Tensor`. Mengalikan semua gradien dengan `clamp(max_norm / (total_norm + 1e-6), max=1)` (source). Return: norma total **sebelum** pemotongan (tensor skalar) — nilai ini yang dicatat untuk debugging. Jebakan: panggil sesudah `backward()` dan sebelum `step()`; dengan mixed precision gradien harus di-unscale dulu (M16).

**`torch.nn.init.xavier_uniform_`** — `xavier_uniform_(tensor, gain=1.0, generator=None) -> Tensor`. In-place \(U(-a, a)\), \(a = \text{gain}\sqrt{6/(\text{fan\_in}+\text{fan\_out})}\). Untuk `Linear.weight` [out, in]: fan_in = in, fan_out = out. Gain tanh yang disarankan `calculate_gain('tanh')` = 5/3.

**`torch.nn.init.kaiming_normal_`** — `kaiming_normal_(tensor, a=0, mode='fan_in', nonlinearity='leaky_relu', generator=None) -> Tensor`. In-place \(N(0, \sigma^2)\), \(\sigma = \text{gain}/\sqrt{\text{fan\_mode}}\), gain leaky_relu dengan a = 0 = √2 (sama dengan relu). `mode='fan_out'` menjaga varians mundur. Jebakan: default `nn.Linear` memakai `kaiming_uniform_(a=√5)` yang setara \(U(\pm1/\sqrt{n_{in}})\), bukan He.

**`torch.autograd.gradcheck`** — `gradcheck(func, inputs, *, eps=1e-06, atol=1e-05, rtol=0.001, raise_exception=True, nondet_tol=0.0, check_undefined_grad=True, check_grad_dtypes=False, check_batched_grad=False, check_batched_forward_grad=False, check_forward_ad=False, check_backward_ad=True, fast_mode=False, masked=None) -> bool`. Membandingkan Jacobian analitik dengan beda hingga. Jebakan: input sebaiknya float64 dan `requires_grad=True`; float32 tidak ditolak, tetapi memicu peringatan dan sering gagal karena pembulatan (diuji 24 Des 2026: `gradcheck(torch.sin, …)` dengan input float32 dan `raise_exception=False` → `False` + peringatan). URL kanonik: `…/generated/torch.autograd.gradcheck.gradcheck.html`.

**`torch.manual_seed`** — `manual_seed(seed) -> torch._C.Generator`. Mengatur seed RNG di semua perangkat. Jebakan: urutan data juga harus diseed (mis. `torch.Generator().manual_seed(s)` untuk `randint`/`DataLoader`); di GPU, kernel non-deterministik tetap bisa membedakan hasil.

**`torch.nn.Dropout`** — `Dropout(p=0.5, inplace=False)`. Saat `train()`: nol-kan dengan peluang p, kalikan sisanya 1/(1 − p); saat `eval()`: identitas. Input/output shape sama. Jebakan: lupa `model.eval()`.

**`torch.optim.Optimizer.zero_grad`** — `zero_grad(self, set_to_none=True) -> None`. Default menyetel `.grad = None` (hemat memori, lebih cepat). Jebakan: kode yang membaca `p.grad` sesudah `zero_grad()` akan menemui `None`, bukan tensor nol.

**`torch.Tensor.retain_grad`** — `retain_grad() -> None` (docstring torch 2.16.0+cpu; kartu ditambahkan orchestrator 25 Des 2026 setelah fungsi ini masuk `meta.fns` saat build, dicek di venv). Meminta autograd menyimpan `.grad` untuk tensor **non-leaf** (hasil operasi). Contoh: `a = tensor(2., requires_grad=True); b = a * 3; b.retain_grad(); (b ** 2).backward()` → `b.grad` = 12, `a.grad` = 36. Tanpa `retain_grad()`, `b.grad` bernilai `None` dan membacanya memicu `UserWarning` ("… not a leaf Tensor …"). Jebakan: panggil **sebelum** `backward()`; tidak berpengaruh pada leaf (leaf sudah menyimpan `.grad`). Dok: https://docs.pytorch.org/docs/stable/generated/torch.Tensor.retain_grad.html.

## 5. Angka penting & praktik industri

**Default `torch.optim` 2.16.0 (introspeksi 24 Des 2026).**

| Kelas | Default penting |
|---|---|
| `SGD` | lr 0,001; momentum 0; dampening 0; weight_decay 0; nesterov False |
| `Adam` | lr 0,001; betas (0,9; 0,999); eps 10⁻⁸; weight_decay 0 (L2); amsgrad False; decoupled_weight_decay False |
| `AdamW` | sama dengan Adam kecuali weight_decay **0,01** (decoupled) |
| `Muon` | lr 0,001; weight_decay 0,1; momentum 0,95; nesterov True; ns_steps 5; koefisien (3,4445; −4,775; 2,0315); eps 10⁻⁷ |
| `OneCycleLR` | pct_start 0,3; div_factor 25; final_div_factor 10⁴; anneal 'cos'; momentum 0,85–0,95 |
| `clip_grad_norm_` | norm_type 2,0; tanpa default max_norm (wajib diisi) |
| `TrainingArguments` (transformers 5.27.1, FACTS §2) | optim 'adamw_torch_fused'; lr_scheduler_type 'linear'; warmup_steps 0; `warmup_ratio` tidak ada lagi |

**Angka bersumber.**

| Angka | Nilai | Sumber, tanggal, kondisi |
|---|---|---|
| Default Adam di makalah | α = 0,001, β₁ = 0,9, β₂ = 0,999, ε = 10⁻⁸ | Kingma & Ba, arXiv 1412.6980 (ICLR 2015), Algoritma 1 |
| Resep pretraining Llama 2 | AdamW β₁ 0,9, β₂ 0,95, eps 10⁻⁵; cosine dengan warmup 2.000 langkah, lr akhir 10% dari puncak; weight decay 0,1; gradient clipping 1,0 | Touvron dkk., arXiv 2307.09288 (Jul 2023), §2.2 "Hyperparameters" |
| Resep grokking | AdamW lr 10⁻³, weight decay 1, β₂ 0,98, warmup 10 update, batch 512 | Power dkk., arXiv 2201.02177, Lampiran A.1 |
| Efisiensi Muon (klaim) | ~2× vs AdamW pada training compute-optimal | Liu dkk., arXiv 2502.16982 (24 Feb 2025); Moonlight 3B/16B MoE, 5,7T token |
| Speedup optimizer matriks (uji adil) | 1,4× (0,1B) → 1,1× (1,2B) | Wen dkk., arXiv 2509.02046 (v1 2 Sep 2025, v3 25 Okt 2026) |
| Muon di speedrun | NanoGPT 3,28 val loss 1,35× lebih cepat; CIFAR-10 94%: 3,3 → 2,6 A100-detik | blog Keller Jordan, 8 Des 2024 |
| Kimi K2 | MuonClip; 15,5T token "with zero loss spike"; 1T total / 32B aktif | arXiv 2507.20534 (v1 28 Jul 2025, v2 3 Feb 2026) |
| DeepSeek-V4 | Muon untuk sebagian besar modul; AdamW untuk embedding, prediction head, bias statis + gating mHC, bobot RMSNorm; hybrid Newton–Schulz; weight decay + Nesterov + penskalaan RMS mengikuti Liu dkk. 2025 | arXiv 2606.19348 (HTML dibaca 24 Des 2026) |
| Biaya reverse mode | \(m\,c\,\mathrm{ops}(f)\), c < 6, biasanya 2–3 | Baydin dkk., JMLR 2018 (arXiv 1502.05767), mengutip Griewank & Walther 2008 |

**Aturan praktis** (diberi label; bukan hasil eksperimen yang dikutip):
- Mulai dengan AdamW + warmup + cosine/linear decay + clipping 1,0; ubah satu kenop sekali waktu.
- Saat menaikkan momentum, turunkan lr (langkah efektif ≈ lr/(1 − μ)).
- β₂ < 0,999 (mis. 0,95 seperti Llama 2) membuat Adam lebih cepat beradaptasi bila skala gradien berubah selama training panjang.
- Pisahkan parameter tanpa decay (bias, bobot norm, sering juga embedding) ke grup `weight_decay=0`; untuk Muon, hanya matriks 2D di layer tersembunyi yang masuk grup Muon.
- Catat norma gradien dan lr setiap langkah; keduanya menjelaskan sebagian besar kurva loss yang aneh.

## 6. Perkembangan terbaru 2025–2026

Modul fondasi: bagian ini pendek dan berpusat pada optimizer.

| Tanggal | Peristiwa | Sumber primer | Mengapa penting |
|---|---|---|---|
| 8 Des 2024 (latar) | Blog "Muon: An optimizer for hidden layers in neural networks" | kellerjordan.github.io/posts/muon/ | definisi Muon, koefisien NS, rekor speedrun |
| 24 Feb 2025 | "Muon is Scalable for LLM Training" (Moonlight) | arXiv 2502.16982 | weight decay + penskalaan update membuat Muon jalan di skala besar; opsi `match_rms_adamw` di torch berasal dari sini |
| 28 Jul 2025 | Laporan Kimi K2: MuonClip | arXiv 2507.20534 | Muon + QK-clip, 15,5T token tanpa loss spike |
| 2 Sep 2025 | "Fantastic Pretraining Optimizers and Where to Find Them" | arXiv 2509.02046 | bantahan: dengan tuning adil speedup menyusut ke 1,1× pada 1,2B |
| 15 Okt 2025 | torch 2.9.0: `torch.optim.Muon` tercantum di dokumentasi 2.9 (halaman 2.8 tidak ada) | PyPI + docs.pytorch.org/docs/2.9/generated/torch.optim.Muon.html | Muon menjadi optimizer bawaan |
| 12 Feb 2026 | Karpathy "microgpt": 200 baris Python murni tanpa dependensi yang melatih dan menjalankan GPT, termasuk *autograd engine* | karpathy.github.io/2026/02/12/microgpt/ | jembatan dari micrograd (M05) ke GPT (M13) |
| 26 Apr 2026 (arXiv v1) | DeepSeek-V4 memakai Muon (hybrid Newton–Schulz: 8 iterasi koefisien standar lalu 2 iterasi (2; −1,5; 0,5)) + AdamW untuk modul tertentu | arXiv 2606.19348 | model terbuka besar 2026 dilatih dengan Muon (fakta resmi) |
| 2 Jun 2026 | "Spectral Scaling Laws of Muon" | arXiv 2606.04058 | NS 5 langkah mungkin tidak cukup untuk beberapa layer akhir di skala frontier |
| 17 Des 2026 | torch 2.16.0: `backward`/`autograd.grad` punya `disallow_implicit_grad_accumulation`; `Adam` punya `decoupled_weight_decay`; `Muon` dan `Adafactor` di `torch.optim` | introspeksi venv | versi terpasang kursus; versi kapan argumen baru itu muncul belum dicek |

Model tertutup: tidak ada vendor tertutup yang menyatakan optimizer model 2026-nya di sumber yang dibuka riset ini; jangan menulis optimizer GPT-6.x/Claude 5.x/Gemini 4 sebagai fakta.

## 7. Spesifikasi lab interaktif

Semua angka lab dihitung di browser dalam float64 (`Number`/`Float64Array`). RNG memakai `IMG.rng(seed)` (mulberry32 + Box–Muller dengan *spare*), replika Python-nya `vai_rng.py` dari AI Image; vektor uji di bawah dihitung dengan replika itu sehingga paritasnya bisa diuji bit-per-bit (toleransi relatif 10⁻⁹ untuk hitungan tanpa akumulasi panjang, 10⁻⁶ untuk simulasi 50 layer).

### 7.1 `lab-backprop-stepper` — Backprop Langkah demi Langkah (2D)

- **Tujuan / yang harus disadari:** backward hanya mengalikan dan menjumlahkan angka yang sudah disimpan forward.
- **Data:** dua mode. (a) Ekspresi skalar \(L = (a\cdot b + c)\cdot f\) (nilai awal a = 2, b = −3, c = 10, f = −2, bisa diedit); opsi tambahan "neuron" \(o = \tanh(x_1w_1 + x_2w_2 + b)\). (b) MLP 2-2-1 dengan bobot sidecar `stepper_221` (x = [1; −2], target 1, loss \(\frac12(o-t)^2\)).
- **Algoritma:** bangun DAG simpul operasi; `forwardStep()` mengevaluasi satu simpul per klik dalam urutan topologis dan menyimpan nilainya; `backwardStep()` memproses satu simpul per klik dalam urutan terbalik: `grad_anak += grad_simpul * lokal(anak)` dengan rumus lokal: tambah → 1; kali → nilai input lain; tanh → \(1-t^2\) (t tersimpan); kuadrat → \(2u\). Tombol "cek numerik": untuk tiap daun, \((L(\theta+h) - L(\theta-h))/2h\) dengan h = 10⁻⁵.
- **Kontrol:** pilih mode; tombol Forward ▸, Backward ◂, Reset, Jalankan semua; input angka untuk daun; toggle "tampilkan rumus lokal".
- **Visual:** graf kiri→kanan (input → loss). Tiap simpul menampilkan tiga baris: nilai (biru, saat forward), gradien lokal (abu-abu), gradien terkumpul (oranye, saat backward). Panah forward hitam; panah backward oranye putus-putus. Simpul aktif disorot.
- **Vektor uji** (float64):
  1. Skalar: e = −6, d = 4, L = −8; gradien d = −2, f = 4, c = −2, e = −2, a = 6, b = −4.
  2. Neuron (x₁ = 2, x₂ = 0, w₁ = −3, w₂ = 1, b = 6,8813735870195432): o = 0,707107; grad x₁ = −1,5, x₂ = 0,5, w₁ = 1, w₂ = 0, b = 0,5.
  3. MLP 2-2-1 forward: u = [1,2; 0,3], h = [0,833655; 0,291313], o = 0,596686, L = 0,081331.
  4. MLP 2-2-1 backward: ∂L/∂u = [−0,123019; 0,553632]; ∂L/∂V₂ = [−0,336225; −0,117491]; ∂L/∂V₁ = [[−0,123019; 0,246038]; [0,553632; −1,107264]]; ∂L/∂c₂ = −0,403314.
  5. Cek numerik h = 10⁻⁵ pada MLP 2-2-1: selisih maksimum terhadap backprop 5,5·10⁻¹⁰ (dihitung float64); ambang lulus lab 10⁻⁸.
- **Kasus tepi:** simpul yang dipakai dua kali (`a*a + a`, a = 3 → grad 7) harus menampilkan dua kontribusi yang dijumlahkan; backward sebelum forward selesai dinonaktifkan; nilai daun non-angka ditolak.

### 7.2 `lab-lanskap-loss-3d` — Lanskap Loss & Lintasan Optimizer (3D)

- **Yang harus disadari:** lr terlalu besar membuat loss meledak; momentum dan Adam mengatasi lembah sempit dengan cara berbeda (momentum menumpuk kecepatan di sepanjang lembah, Adam menormalkan per koordinat sehingga gagal bila lembahnya miring terhadap sumbu).
- **Data (sidecar `lanskap`):** minimum sengaja **digeser dari titik asal** agar efek weight decay AdamW terlihat jujur.
  - mangkuk \(f = (x-1)^2 + (y-0{,}5)^2\), awal (−1,5; 2);
  - lembah \(f = 0{,}05(x-1)^2 + 5(y-0{,}5)^2\) (rasio kelengkungan 100), awal (−3; 1,5);
  - lembah-rotasi: lembah yang sama diputar 45° di sekitar (1; 0,5), awal (−3; 1,5);
  - pelana \(f = x^2 - y^2 + 0{,}25y^4\) (titik pelana (0; 0), minimum (0; ±√2) dengan f = −1), awal (−1,5; 0,01).
- **Algoritma:** gradien analitik; update persis §4.2 (SGD; momentum PyTorch μ = 0,9; Adam β = (0,9; 0,999), ε = 10⁻⁸; AdamW = Adam + `θ *= (1 − lr·λ)` lebih dulu). Hentikan lintasan bila |x| atau |y| > 10⁶ atau non-finite, beri label "meledak".
- **Kontrol:** permukaan (4 pilihan); lr per optimizer, slider log 10⁻³–2 (default SGD 0,05; momentum 0,05; Adam 0,1; AdamW 0,1); λ AdamW 0–0,5 (default 0,1); jumlah langkah 1–500 (default 300); centang optimizer; klik permukaan untuk memilih titik awal.
- **Visual:** `V3.surface` (warna = loss, skala log untuk lembah), lintasan `V3.tube` per optimizer (SGD abu-abu, momentum biru, Adam oranye, AdamW hijau), bola di posisi terakhir; panel 2D di bawah: loss vs langkah (sumbu y log).
- **Vektor uji** (posisi (x; y) setelah t langkah, lr default):
  1. mangkuk, t = 1: SGD (−1,25; 1,85); Adam (−1,4; 1,9); AdamW (−1,385; 1,88). t = 3: momentum (−0,215; 1,229).
  2. mangkuk, t = 300: SGD, momentum, Adam → (1; 0,5); AdamW → (0,962462; 0,490893), loss 0,001492 (bias decay ke titik asal).
  3. lembah, t = 300: SGD (0,110831; 0,5) loss 0,039531 (merangkak); momentum dan Adam → (1; 0,5).
  4. lembah-rotasi, t = 300: SGD loss 0,011118; momentum → (1; 0,5); Adam (0,063032; −0,436818) loss 0,087777; AdamW loss 0,041827.
  5. pelana, langkah pertama dengan |y| > 1: SGD 52, momentum 19, Adam 11; AdamW berakhir di y = 1,406589 (bukan 1,414214).
  6. Ledakan: mangkuk dengan SGD stabil bila lr < 1 (kelengkungan 2); lr 1,05 → loss \(8{,}5\cdot 1{,}21^{t}\), di t = 30 ≈ 2.588; lembah stabil bila lr < 0,2 (lr 0,21 meledak).
- **Kasus tepi:** lr Adam besar (1–2) tidak meledak tetapi berosilasi dengan amplitudo ≈ lr; titik awal tepat di pelana (y = 0) → SGD/momentum/Adam tidak pernah lolos (gradien y nol); beri catatan.

### 7.3 `lab-micrograd` — Autograd Mini (2D)

- **Yang harus disadari:** mesin 60 baris menghasilkan gradien yang sama persis dengan PyTorch.
- **Data:** ekspresi ketikan pembaca; 7 contoh tersimpan dengan nilai PyTorch (sidecar `micrograd_kasus`).
- **Algoritma:** tokenizer + parser rekursif (presedensi: `**` > unary − > `* /` > `+ −`; fungsi `tanh, exp, log, relu`); setiap operasi membuat simpul `Value` JS dengan `_backward`; `backward()` = DFS topologis + iterasi terbalik (sama dengan §4.1). Untuk contoh tersimpan, bandingkan dengan nilai PyTorch (toleransi 10⁻⁹).
- **Kontrol:** kotak teks ekspresi; tabel nilai variabel; tombol "Bangun graf", "Backward", contoh siap pakai (dropdown 7 kasus).
- **Visual:** DAG berlapis (daun di kiri), simpul operasi berbentuk lingkaran berlabel op, simpul nilai berbentuk kotak (data/grad); badge hijau "cocok PyTorch" atau merah dengan selisih.
- **Vektor uji:** (1) `a*b + c` (2, −3, 10) → 4; grad a = −3, b = 2, c = 1. (2) `(a*b + c) * f` (f = −2) → −8; grad a = 6, b = −4, c = −2, f = 4. (3) `a*a + a` (3) → 12; grad 7. (4) `exp(a) / (exp(a) + exp(b))` (1, 2) → 0,268941; grad a = 0,196612, b = −0,196612. (5) `relu(a*b) + a**2` (−2, 3) → 4; grad a = −4, b = 0. (6) `log(a) * b - c / a` (2; 0,5; 4) → −1,653426; grad a = 1,25, b = 0,693147, c = −0,5.
- **Kasus tepi:** `log` bilangan ≤ 0 dan pembagian dengan 0 → tampilkan NaN/Inf dengan peringatan, bukan crash; `relu` di 0 → gradien 0 (sama dengan PyTorch); pangkat bukan bilangan bulat pada basis negatif → NaN; batasi ekspresi ≤ 40 simpul.

### 7.4 `lab-adam-anatomi` — Anatomi Adam (2D)

- **Yang harus disadari:** Adam menormalkan skala gradien, jadi langkahnya mendekati lr berapa pun besar gradiennya; derau dan kejarangan mengecilkan langkah.
- **Data:** deret gradien sintetis 60 langkah: konstan g = 0,5; konstan-besar g = 50; berderau g = 0,1 + 1,0·`rng.normal()` dengan `IMG.rng(3)`; jarang g = 2 bila t mod 10 = 1, selain itu 0.
- **Algoritma:** \(m, v\), \(\hat m, \hat v\), langkah = lr·\(\hat m/(\sqrt{\hat v}+\epsilon)\) persis torch; toggle "tanpa koreksi bias" memakai \(m/(\sqrt v+\epsilon)\).
- **Kontrol:** jenis deret; lr (10⁻⁴–10⁻¹, default 10⁻²); β₁ (0–0,999, default 0,9); β₂ (0,9–0,9999, default 0,999); ε (10⁻¹²–10⁻², default 10⁻⁸); toggle koreksi bias; skala gradien ×(10⁻³–10³).
- **Visual:** empat panel bertumpuk berbagi sumbu t: g_t (batang), m_t dan \(\hat m_t\), \(\sqrt{v_t}\) dan \(\sqrt{\hat v_t}\), langkah/lr dengan garis acuan 1 dan batas teoretis \((1-\beta_1)/\sqrt{1-\beta_2}\) = 3,162.
- **Vektor uji** (lr 10⁻², default β, ε; sidecar `adam_anatomi`): (1) konstan 0,5 dan konstan 50: setiap langkah = 0,01. (2) berderau: g₁ = 0,886385, langkah₁ = 0,01; g₂ = 0,294878, langkah₂ = 0,00870771; langkah₃ = 0,00916549; langkah₁₁ = 0,00372254; rata-rata |langkah|/lr = 0,2661. (3) jarang: langkah₁ = 0,01; langkah₂ = 0,00670058 (\(\hat m_2\) = 0,94736842, \(\hat v_2\) = 1,9989995); langkah₃ = 0,00517957; langkah₁₁ = 0,0046094; rata-rata 0,3202. (4) tanpa koreksi bias, t = 1: langkah/lr = 3,162 untuk g mana pun (≫ ε). (5) g = 10⁻⁹ konstan: langkah₁/lr = 0,0909 (ε mendominasi).
- **Kasus tepi:** β₁ = 0 → Adam menjadi RMSProp dengan koreksi bias; β₂ → 1 membuat koreksi \(v\) bertahan lama; ε besar (10⁻²) membuat Adam berperilaku seperti SGD dengan lr/ε untuk gradien kecil.

### 7.5 `lab-lr-schedule` — Learning-Rate Schedule (2D, kalkulator)

- **Yang harus disadari:** schedule menentukan berapa banyak "jarak" yang boleh ditempuh (luas di bawah kurva) dan kapan langkah dikecilkan.
- **Data:** rumus §2.8; tidak ada data eksternal.
- **Algoritma:** untuk t = 0…T−1 hitung lr(t) menurut bentuk terpilih; luas = Σ lr(t). Opsi "konvensi warmup": t/W (seperti `LambdaLR` dan HF: lr₀ = 0) atau (t+1)/W.
- **Kontrol:** bentuk (konstan, warmup + cosine, warmup + linear, OneCycle, WSD); T (100–100.000, default 1000); W (0–T/2, default 100); lr maks (10⁻⁵–1, default 10⁻³); lr min (0–lr maks, default 10⁻⁴); fraksi decay WSD (default 0,2); pct_start OneCycle (default 0,3); toggle "cosine tanpa clamp setelah T_max" untuk memperlihatkan jebakan `CosineAnnealingLR`.
- **Visual:** kurva lr(t) dengan area terarsir; angka luas dan luas relatif terhadap konstan; penanda W dan T; untuk OneCycle, kurva momentum di panel kedua.
- **Vektor uji:** (1) warmup + cosine (T 1000, W 100, 10⁻³ → 10⁻⁴): lr₀ = 0, lr₅₀ = 5·10⁻⁴, lr₁₀₀ = 10⁻³, lr₁₀₁ = 9,999973·10⁻⁴, lr₅₅₀ = 5,5·10⁻⁴, lr₉₉₉ = 1,000027·10⁻⁴; luas 0,54495. (2) linear ke 0 tanpa warmup: luas 0,5005; konstan: 1,0. (3) OneCycle (max 10⁻², T = 100): lr₀ = 4·10⁻⁴, lr₂₉ = 10⁻², lr₃₀ = 9,994965·10⁻³, lr₅₀ = 7,938935·10⁻³, lr₉₉ = 4·10⁻⁸; momentum 0,95 → 0,8501 (t = 30) → 0,95; luas 0,501. (4) cosine tanpa clamp, T_max = 10: lr/lr₀ = 1; 0,9755; …; 0 (t = 10); 0,0245 (t = 11); …; 1 (t = 20).
- **Kasus tepi:** W = 0 (tanpa warmup); W ≥ T (tolak); lr min > lr maks (tukar atau tolak).

### 7.6 `lab-inisialisasi-gradien` — Inisialisasi & Aliran Gradien (2D, simulasi)

- **Yang harus disadari:** tanpa inisialisasi yang tepat, sinyal mati atau meledak secara eksponensial terhadap kedalaman; residual saja tidak cukup, residual + normalisasi tumbuh hanya ≈ √L.
- **Data:** satu batch acak, dihitung sungguhan di browser. B = 32, lebar n = 64, kedalaman L = 50 (slider 10–50), tanpa bias. Urutan RNG `IMG.rng(7)`: X (B×n) lalu G (B×n) lalu \(W_1\)…\(W_{50}\) (n×n, baris = out), semua `rng.normal()` baris-utama. Bobot = mentah × std init (sehingga semua init memakai angka acak yang sama).
- **Algoritma:** plain: \(h_l = \phi(W_l h_{l-1})\); +norm: \(h_l = \phi(W_l\,\mathrm{rms}(h_{l-1}))\) dengan \(\mathrm{rms}(x) = x/\sqrt{\mathrm{mean}(x^2)+10^{-5}}\) per baris; +residual: \(h_l = h_{l-1} + [\ldots]\). Loss \(L = \sum(G\odot h_L)/B\). Backward manual (turunan RMSNorm: \(dx = (dy - y\cdot\mathrm{mean}(dy\odot y))/r\)). Catat std(h_l) atas semua elemen dan \(\lVert\partial L/\partial W_l\rVert_F\).
- **Kontrol:** init (N(0,1), kecil 0,01, Xavier std \(\sqrt{2/(n+n)}\) = 0,125, He std \(\sqrt{2/n}\) = 0,1768); aktivasi (linear, tanh, ReLU); toggle residual; toggle RMSNorm; kedalaman; seed.
- **Visual:** dua grafik garis berbagi sumbu layer: std aktivasi dan norma gradien, **sumbu y log** (rentang 10⁻⁶⁰–10⁴⁰); pita "sehat" 0,1–10; histogram aktivasi layer terpilih.
- **Vektor uji** (seed 7; layer 1 / 10 / 50; sidecar `inisialisasi` berisi 48 konfigurasi × 8 layer):
  1. Cek RNG: X[0, 0:3] = [2,759373; 1,131981; −0,068051]; G[0, 0:3] = [−0,720781; 0,125748; −1,377604]; \(W_1\) mentah [0, 0:3] = [−1,220034; −1,196517; −0,321692].
  2. He + ReLU plain: std 0,8355 / 0,7454 / 0,8077; norma gradien 8,736 / 13,86 / 11,2.
  3. Xavier + ReLU plain: std 0,5908 / 0,02329 / 2,407·10⁻⁸.
  4. N(0,1) + tanh plain: std 0,9505 / 0,9488 / 0,9508; norma gradien 3,98·10¹⁵ / 8,236·10¹² / 2,906.
  5. He + ReLU + residual tanpa norm: std 1,299 / 90,58 / 2,636·10¹¹; dengan RMSNorm: 1,294 / 2,94 / 5,089.
  6. std 0,01 + ReLU + RMSNorm plain: norma gradien 4,435 / 3,902 / 9,594 (≈ He + RMSNorm 4,442 / 3,907 / 9,61).
- **Kasus tepi:** N(0,1) + ReLU mencapai 3,4·10³⁷ di layer 50 dan norma gradien ~10³⁸, di batas float32 (3,4·10³⁸): **wajib Float64Array**; tampilkan "underflow" bila < 10⁻³⁰⁰.

### 7.7 `lab-overfit` — Overfitting & Regularisasi (2D, training live)

- **Yang harus disadari:** loss latih yang terus turun tidak menjamin model membaik; validation punya minimum (early stopping); weight decay, dropout, dan data lebih banyak menahan overfitting.
- **Data:** regresi 1D \(y = \sin 3x + 0{,}3\varepsilon\). Latih: `r = IMG.rng(5)`; semua \(x_i = 2r.\mathrm{uniform}() - 1\) dulu, lalu \(y_i = \sin 3x_i + 0{,}3\,r.\mathrm{normal}()\). Validasi: 200 titik dengan resep sama, seed 999. Lantai val MSE = 0,09 (varians noise).
- **Algoritma:** MLP 1-32-32-1 tanh (1.153 parameter) di `NN.mlp`, full batch, AdamW lr 10⁻² (weight decay terpisah = `adam({wd})` di `NN`), evaluasi tiap 10 langkah, 3000 langkah. **Dropout belum ada di `NN.mlp`**: builder menambah mask Bernoulli pada aktivasi tersembunyi saat training (skala 1/(1−p)), tanpa mask saat evaluasi. Bila `NN` tidak sempat diperluas, pakai rekaman `overfit_rekaman` berlabel "rekaman".
- **Kontrol:** jumlah data latih (6–96, default 12); weight decay (0–1, default 0); dropout (0–0,5, default 0); lr; tombol Mulai/Jeda/Reset; toggle "hentikan di minimum validasi".
- **Visual:** kiri: titik latih (biru), titik validasi (abu-abu tipis), kurva fungsi model, kurva sin 3x putus-putus; kanan: train dan val MSE vs langkah (sumbu y log), garis lantai 0,09, penanda segitiga di minimum validasi.
- **Vektor uji:** (1) data latih n = 12: x[0:3] = [0,37955; 0,545487; −0,560474], y[0:3] = [1,180243; 1,021541; −1,109555] (n = 48 memberi x pertama sama tetapi y berbeda: [1,206251; 1,013084; −1,055115], karena noise diambil sesudah semua x). (2) validasi: x[0:3] = [0,939812; 0,269559; −0,381336], y[0:3] = [−0,278839; 0,703698; −0,753898]. (3) Rekaman PyTorch [smoke] (bukan paritas bit, hanya pola): n = 12 tanpa regularisasi → train 0,0000, val akhir 0,2266, val minimum 0,1448 @ 600; n = 48 + dropout 0,2 → val akhir 0,0896. (4) Uji pola: dengan n = 12 tanpa regularisasi, val akhir harus > 1,3 × val minimum.
- **Kasus tepi:** dropout 0,5 + data sedikit → kurva latih berderau; weight decay 1 → underfitting (kurva model mendatar); jaga waktu per frame < 16 ms (1.153 parameter × 12–96 titik ringan).

## 8. Spesifikasi gambar, diagram & storyboard video

Semua gambar SVG buatan sendiri; tidak ada gambar paper yang disalin.

- **G1 — Graf komputasi dengan arah forward dan backward.** Graf \(L = (a\cdot b + c)\cdot f\): daun a, b, c, f (kotak), simpul op `*`, `+`, `*` (lingkaran), keluaran L. Tiap kotak dua baris: "nilai" (biru) dan "grad" (oranye). Angka: a = 2/6, b = −3/−4, c = 10/−2, f = −2/4, e = −6/−2, d = 4/−2, L = −8/1. Panah forward hitam di atas, panah backward oranye putus-putus di bawah. Keterangan: "forward menyimpan nilai, backward memakainya".
- **G2 — Gradien lokal × gradien dari hilir pada satu simpul.** Satu simpul `*` diperbesar dengan input u = 2 dan w = −3, keluaran v = −6. Dari kanan masuk \(\partial L/\partial v = -2\). Dua panah keluar ke kiri: \(\partial L/\partial u = -2\times(-3) = 6\), \(\partial L/\partial w = -2\times 2 = -4\). Sisipan kecil: tiga pola gerbang (tambah = distributor, kali = penukar, tanh = pengali \(1-t^2\)) dan aturan percabangan "+=".
- **G3 — Kotak penurunan softmax + cross-entropy.** Tiga baris turunan (§2.4) dalam kotak, panah ke hasil \(p - y\); di sampingnya contoh numerik z = [2; 1; 0,1] → p = [0,659; 0,242; 0,099] → gradien [−0,341; 0,242; 0,099]; batang kecil p vs y.
- **G4 — Silsilah optimizer.** Rantai SGD → momentum → RMSProp → Adam → AdamW, satu baris rumus masing-masing: \(\theta \mathrel{-}= \eta g\); \(b = \mu b + g,\ \theta \mathrel{-}= \eta b\); \(v = \alpha v + (1-\alpha)g^2,\ \theta \mathrel{-}= \eta g/\sqrt{v}\); \(\theta \mathrel{-}= \eta\hat m/(\sqrt{\hat v}+\epsilon)\); \(\theta \leftarrow \theta(1-\eta\lambda)\) lalu Adam. Cabang samping dari momentum: "Muon (2024): momentum → Newton–Schulz → matriks 2D". Tahun: Adam 2014 (arXiv), AdamW 2017 (arXiv)/ICLR 2019, Muon Des 2024, `torch.optim.Muon` torch 2.9 (Okt 2025).
- **G5 — Bentuk schedule.** Empat kurva kecil berbagi sumbu (T = 1000, lr maks 10⁻³): konstan, warmup 100 + cosine ke 10⁻⁴, warmup + linear, OneCycle; luas di bawah kurva tertulis (konstan 1,0; warmup + cosine 0,545; warmup + linear ke 0 = 0,0495 + 0,4505 = 0,500; OneCycle ≈ 0,50 relatif terhadap konstan). Sisipan: cosine tanpa clamp yang naik lagi setelah T_max (tanda bahaya).
- **G6 — Sinyal menghilang dan meledak terhadap kedalaman.** Grafik garis log-y std aktivasi vs layer (1–50) dari sidecar `inisialisasi`: N(0,1)+ReLU (naik ke 3,4·10³⁷), Xavier+ReLU (turun ke 2,4·10⁻⁸), He+ReLU (datar ±0,8), residual tanpa norm (naik ke 2,6·10¹¹), residual + RMSNorm (≈ √L, 5,1). Pita sehat 0,1–10.
- **G7 — Empat pola kurva train/validation dan diagnosisnya.** Empat panel: (1) keduanya turun → belum konvergen, lanjutkan; (2) train turun, val naik setelah minimum → overfitting, tambah regularisasi/data, early stopping; (3) keduanya tinggi datar → underfitting/lr terlalu kecil; (4) lonjakan atau NaN → lr terlalu besar/init/bug. Kurva skematik berlabel "skematik"; panel (2) boleh memakai bentuk rekaman `overfit_rekaman` (n = 12).
- **G8 — Daftar periksa debugging sebagai diagram alir.** Kotak berurutan: "Loss awal ≈ ln K?" (tidak → cek init lapisan akhir / label) → "Bisa overfit satu batch?" (tidak → bug model/loss/label) → "Norma gradien wajar? tidak NaN?" (tidak → turunkan lr, clipping, cek presisi) → "Val mengikuti train?" (tidak → regularisasi/data) → "Seed sama, hasil sama?" (tidak → seed data/loader). Angka acuan dari §2.11 di samping kotak.

**Storyboard video `v-backprop`** (90 detik, satu langkah maju dan mundur pada graf komputasi; dibuat dari G1/G2, data sidecar `stepper_221` bagian `graf_skalar`):

| # | Durasi | Visual | Narasi teks di layar |
|---|---|---|---|
| 1 | 0–10 dtk | Graf G1 kosong, daun a = 2, b = −3, c = 10, f = −2 | "Sebuah loss kecil: L = (a·b + c)·f" |
| 2 | 10–25 dtk | Nilai mengalir kiri→kanan: e = −6, d = 4, L = −8; angka "terkunci" di kotak | "Forward: hitung dan simpan setiap nilai" |
| 3 | 25–35 dtk | Di L muncul grad 1 (oranye) | "Mulai dari ujung: dL/dL = 1" |
| 4 | 35–55 dtk | Panah mundur: d mendapat −2 (= f), f mendapat 4 (= d); simpul + menyalin −2 ke e dan c | "Kali menukar nilai, tambah membagikan gradien" |
| 5 | 55–70 dtk | e meneruskan ke a: −2 × (−3) = 6, ke b: −2 × 2 = −4; nilai lama a, b disorot sebagai faktor | "Backward hanya memakai angka yang disimpan forward" |
| 6 | 70–85 dtk | Semua daun bergeser sedikit melawan gradien (lr 0,01): L −8 → −8,7263 | "Optimizer memakai gradien: satu langkah turun" |
| 7 | 85–90 dtk | Teks penutup | "Backprop menghitung. Optimizer melangkah." |

## 9. Kesalahan umum, miskonsepsi & tips debugging

**Miskonsepsi wajib.**
1. *"Backprop adalah gradient descent."* Backprop hanya menghitung \(\nabla L\). Gradient descent, momentum, Adam, AdamW, Muon adalah aturan *memakai* gradien itu. Bukti di kode: `loss.backward()` dan `opt.step()` adalah dua baris terpisah; `opt.step()` bisa diganti tanpa menyentuh backward.
2. *"Weight decay di Adam sama dengan regularisasi L2."* Setara hanya untuk SGD. Pada Adam, penalti L2 ikut dinormalkan \(\sqrt{\hat v}\): θ₀ = 2, g = 0 → Adam + L2 1,9 vs AdamW 1,98; pada vektor uji tiga langkah, L2 nyaris tidak mengubah lintasan Adam (selisih 10⁻¹⁰).
3. *"Learning rate lebih besar selalu lebih cepat."* Untuk kuadrat, stabil hanya bila η < 2/λ_max; di lab mangkuk lr 1,05 membuat loss naik 1,21× per langkah. Adam tidak meledak dengan cara yang sama, tetapi berosilasi dengan amplitudo ≈ lr.
4. *"Loss training turun berarti model makin pintar."* Rekaman n = 12: train MSE 0,0000 sementara val MSE naik dari 0,145 (langkah 600) ke 0,227.
5. *"Gradien mengalir mundur melalui data."* Yang mengalir adalah turunan melalui operasi; data hanya faktor yang tersimpan.

**Miskonsepsi tambahan yang sering muncul.**
- "Tanpa koreksi bias, langkah awal Adam terlalu kecil." Justru 3,16× lr dengan default β (karena \(v\) lebih bias ke nol daripada \(m\)).
- "`nn.Linear` memakai He/Xavier." Default-nya \(U(\pm1/\sqrt{n_{in}})\), varians \(1/(3n_{in})\).
- "Muon menggantikan AdamW sepenuhnya." Muon hanya untuk matriks 2D; embedding, head, bias, dan bobot norm tetap AdamW (contoh resmi DeepSeek-V4).
- "Momentum 0,9 tidak mengubah lr." Langkah efektif ≈ 10× lr pada gradien konstan.

**Tips debugging untuk builder dan pembaca.**
- Cek gradien manual dengan beda-tengah float64 (h ≈ 10⁻⁵–10⁻⁶) atau `torch.autograd.gradcheck` (input float64).
- Shape gradien = shape parameter; bila tidak cocok, transpos yang salah.
- Pada batch, gradien rata-rata harus dibagi B; lupa membagi = lr efektif ×B.
- `optimizer.zero_grad()` sebelum `backward()`; `model.eval()` + `torch.no_grad()` untuk validasi; `sched.step()` sesudah `opt.step()`.
- Catat `clip_grad_norm_` (norma sebelum dipotong) dan lr setiap langkah; lonjakan norma mendahului ledakan loss.
- Loss awal jauh di atas ln K → lapisan akhir terlalu besar (×100 → 8,01 vs 1,386).
- NaN: cek lr, `log` dari 0, pembagian dengan nol, overflow `exp` (gunakan `F.cross_entropy` pada logit, bukan softmax manual).
- Muon: parameter non-2D di grup Muon → `ValueError` saat konstruksi; pisahkan dengan `p.ndim == 2`.
- `CosineAnnealingLR` dengan `T_max` < jumlah langkah → lr naik lagi diam-diam.

## 10. Bank soal kuis

1. \(L(w) = (w-3)^2\), \(w_0 = 0\), lr 0,1. Berapa \(w_1\)?
   A. 0,3 · B. 0,6 · C. 0,06 · D. 6 — **jawaban: 1**. \(L'(0) = -6\), jadi \(w_1 = 0 - 0{,}1\cdot(-6) = 0{,}6\).
2. Untuk \(L(w) = (w-3)^2\), learning rate mana yang membuat gradient descent meledak?
   A. 0,1 · B. 0,5 · C. 0,9 · D. 1,1 — **jawaban: 3**. Galat dikali \(1-2\eta\); untuk η = 1,1 faktornya −1,2 (|·| > 1). η = 0,9 berosilasi tetapi konvergen.
3. Pada \(L = (a\cdot b + c)\cdot f\) dengan a = 2, b = −3, c = 10, f = −2, berapa \(\partial L/\partial a\)?
   A. −2 · B. 6 · C. −4 · D. 4 — **jawaban: 1**. \(\partial L/\partial e = f = -2\) (melewati simpul +), lalu simpul kali menukar: −2 × b = −2 × (−3) = 6.
4. Softmax memberi p = [0,7; 0,2; 0,1] dan kelas benar adalah indeks 1. Berapa \(\partial L/\partial z\) untuk cross-entropy?
   A. [0,7; −0,8; 0,1] · B. [−0,3; 0,2; 0,1] · C. [0,7; 0,2; 0,1] · D. [0,3; −0,2; −0,1] — **jawaban: 0**. Gradien = p − y dengan y = [0; 1; 0].
5. Adam dengan default β, ε = 10⁻⁸, lr = 0,001, langkah pertama, gradien g = 40. Berapa besar |Δθ|?
   A. 0,04 · B. ≈ 0,001 · C. 0,00316 · D. 4·10⁻⁵ — **jawaban: 1**. Dengan koreksi bias \(\hat m_1 = g\), \(\hat v_1 = g^2\), sehingga langkah = lr·g/|g| ≈ lr, berapa pun g.
6. Bila koreksi bias Adam dihapus (β₁ = 0,9, β₂ = 0,999), langkah pertama kira-kira…
   A. 0,1·lr · B. lr · C. 3,16·lr · D. 10·lr — **jawaban: 2**. \(m_1/\sqrt{v_1} = (1-\beta_1)/\sqrt{1-\beta_2} = 0{,}1/0{,}0316\): \(v\) lebih bias ke nol daripada \(m\), jadi langkah terlalu besar.
7. θ = 2, gradien loss 0, lr 0,1, λ = 0,1. Setelah satu langkah, berapa θ untuk AdamW dan Adam + L2?
   A. 1,98 dan 1,9 · B. 1,9 dan 1,98 · C. 2 dan 2 · D. 1,8 dan 1,8 — **jawaban: 0**. AdamW: 2·(1 − 0,01) = 1,98. Adam + L2: gradien 0,2 dinormalkan menjadi langkah penuh lr = 0,1.
8. Batas \(a\) inisialisasi Xavier uniform untuk layer dengan \(n_{in}\) = 64 dan \(n_{out}\) = 32?
   A. 0,25 · B. 0,125 · C. 0,0625 · D. 0,5 — **jawaban: 0**. \(a = \sqrt{6/96} = \sqrt{0{,}0625} = 0{,}25\).
9. Classifier 512 kelas dengan lapisan akhir diinisialisasi benar. Loss awal yang wajar?
   A. 0 · B. 2,71 · C. 6,24 · D. 9,0 — **jawaban: 2**. Prediksi hampir seragam → \(-\ln(1/512) = \ln 512 = 6{,}24\).
10. Apa yang terjadi bila bias ber-shape (64,) dimasukkan ke `torch.optim.Muon` (torch 2.16)?
   A. Dilatih seperti SGD · B. `ValueError` saat optimizer dibuat · C. Dilewati diam-diam · D. Diubah menjadi matriks 64×1 — **jawaban: 1**. Konstruktor memeriksa `p.ndim != 2` dan melempar `ValueError`.
11. SGD PyTorch dengan momentum 0,9 dan gradien konstan g. Setelah banyak langkah, ukuran langkah mendekati…
   A. 0,9·lr·g · B. lr·g · C. 10·lr·g · D. 0,1·lr·g — **jawaban: 2**. \(b = 0{,}9b + g\) konvergen ke \(g/(1-0{,}9) = 10g\).
12. Mengapa reverse mode (backprop) dipakai untuk melatih neural network, bukan forward mode?
   A. Loss bernilai skalar, jadi satu sapuan mundur memberi gradien semua parameter · B. Reverse mode tidak butuh memori tambahan · C. Forward mode tidak bisa menangani ReLU · D. Reverse mode lebih akurat — **jawaban: 0**. Biaya reverse ∝ jumlah output (m = 1), forward ∝ jumlah input (jutaan); harganya justru memori untuk menyimpan aktivasi.

## 11. Latihan & rancangan kode pendamping

**Latihan.**
1. *Backprop tangan.* Ulangi MLP 2-2-2 §2.3 dengan ReLU menggantikan tanh (x, bobot, dan target sama). Hitung \(\delta_{a_1}\) dan \(\partial L/\partial W_1\) dengan tangan, lalu cek dengan `torch.autograd.grad` dan dengan beda-tengah. Pertanyaan pemantik: unit mana yang gradiennya nol dan mengapa? (Kedua pre-aktivasi negatif, −0,35 dan −0,25, sehingga dengan ReLU **semua** gradien \(W_1\) nol: contoh "dead ReLU" dari M04.)
2. *Tambah operasi ke micrograd.* Tambahkan `sigmoid` dan `max(a, b)` ke `Value`, tulis aturan `_backward`-nya, dan uji terhadap PyTorch pada tiga ekspresi buatan sendiri. Tantangan: buat MLP 2-4-1 dari `Value` dan latih pada 4 titik XOR selama ≤ 200 langkah (smoke).
3. *Detektif optimizer.* Jalankan `optimizer_dari_nol.py`, lalu ubah `AdamW` menjadi `Adam(weight_decay=0.1)` dan jelaskan mengapa lintasan hampir tidak berubah. Ganti `lr` Muon dan `adjust_lr_fn="match_rms_adamw"`; amati bahwa lintasan matriks 2×3 dan 3×2 menjadi identik (transpos).

**Rancangan berkas `code/`** (milik M05; spesifikasi tidak menetapkan berkas `project/` untuk modul ini, jadi tidak ada berkas `project/llm_mini` yang ditulis M05):

| Berkas | Tujuan | Antarmuka | Tingkat verifikasi | Keluaran yang diharapkan |
|---|---|---|---|---|
| `code/micrograd_id.py` | mesin autograd skalar + uji terhadap PyTorch | kelas `Value(data)` dengan `+ − * / **`, `tanh`, `exp`, `log`, `relu`, `backward()`; blok `__main__` menjalankan 7 kasus §7.3 | `[dijalankan]` | 7 baris "cocok PyTorch: True" lalu "SEMUA COCOK: True" (§4.1) |
| `code/optimizer_dari_nol.py` | SGD, momentum, Nesterov, Adam, AdamW, (opsional) Muon manual; tiga langkah = `torch.optim` | fungsi `sgd_step`, `adam_step`, `newton_schulz5`, `muon_step` (§4.2); `main()` membandingkan dengan `torch.optim` (float64, `atol=1e-9`; Muon dengan `addmm` bf16 identik atau `atol=2e-3`) | `[dijalankan]` | baris "manual cocok=True" untuk tiap konfigurasi + angka lintasan sidecar `optimizer_3_langkah` / `muon_3_langkah` |
| `code/training_loop_minimal.py` | loop lengkap MLP pada data mainan + daftar periksa debugging | fungsi `spiral(n_per_class=100, K=4, noise=0.2, seed=0)`, `make_model(seed, last_scale)`, `train(seed, steps, lr, wd, warm, clip, bs)`; flag `--cek` menjalankan 6 pemeriksaan §2.11 | `[smoke]` (< 60 detik; ±17 detik di mesin pembuat termasuk impor torch) | loss awal ≈ 1,379 vs ln 4 = 1,386; overfit satu batch < 0,005 di langkah 100; val acc ±0,94; reproduksibilitas `True` |

Resep data spiral yang dipakai riset (agar angka cocok): untuk kelas k, r = `linspace(0.05, 1, 100)`, sudut t = `linspace(2πk/K, 2πk/K + 1,75π, 100)` + 0,2·N(0,1) dari `torch.Generator().manual_seed(0)`; titik (r sin t, r cos t); acak dengan `randperm` dari generator yang sama; 320 latih, 80 validasi. Model: `nn.Sequential(Linear(2,64), ReLU, Linear(64,64), ReLU, Linear(64,4))` setelah `torch.manual_seed(0)`.

## 12. Video YouTube terverifikasi

Semua lolos `tools/yt-verify.mjs` pada 24 Des 2026 (oEmbed 200, playability OK, embeddable). Transkrip tidak tersedia lewat alat; bukti dari judul, deskripsi, dan chapter.

| ID | Judul persis | Kanal | Durasi | Tanggal | Bahasa | Bagian | Alasan cocok | Bukti |
|---|---|---|---|---|---|---|---|---|
| VMj-3S1tku0 | The spelled-out intro to neural networks and backpropagation: building micrograd | Andrej Karpathy | 2:25:52 | 2022-08-16 | Inggris | `s-backprop`, `s-autograd` | sumber langsung contoh a, b, c, f dan kelas `Value`; disebut di spesifikasi | chapter 00:32:10 "manual backpropagation example #1: simple expression", 01:22:28 "fixing a backprop bug when one node is used multiple times", 01:39:31 "doing the same thing but in PyTorch" |
| IHZwWFHWa-w | Gradient descent, how neural networks learn \| Deep Learning Chapter 2 | 3Blue1Brown | 20:33 | 2017-10-16 | Inggris | `s-gradien` | intuisi visual loss dan gradien | chapter 3:01 "Cost functions", 6:55 "Gradient descent", 11:18 "More on gradient vectors" |
| Ilg3gGewQ5U | Backpropagation, intuitively \| Deep Learning Chapter 3 | 3Blue1Brown | 12:47 | 2017-11-03 | Inggris | `s-backprop` | intuisi backprop sebelum rumus; menyinggung SGD mini-batch | chapter 3:07 "Intuitive walkthrough example", 9:33 "Stochastic gradient descent" |
| tIeHLnjs5U8 | Backpropagation calculus \| Deep Learning Chapter 4 | 3Blue1Brown | 10:17 | 2017-11-03 | Inggris | `s-backprop` | chain rule pada jaringan, sensitivitas bobot | chapter 0:38 "The Chain Rule in networks", 5:39 "Sensitivity to weights/biases" |
| P6sfmUTpUmc | Building makemore Part 3: Activations & Gradients, BatchNorm | Andrej Karpathy | 1:55:57 | 2022-10-04 | Inggris | `s-inisialisasi`, `s-debug-training` | memperbaiki loss awal, tanh jenuh, Kaiming init, statistik aktivasi dan gradien | chapter 00:04:19 "fixing the initial loss", 00:27:53 "calculating the init scale: “Kaiming init”", 01:26:51 "viz #1: forward pass activations statistics" |
| q8SA3rM6ckI | Building makemore Part 4: Becoming a Backprop Ninja | Andrej Karpathy | 1:55:24 | 2022-10-11 | Inggris | `s-backprop` (lanjutan) | backprop manual bentuk tensor, termasuk cross-entropy | chapter 00:13:01 "exercise 1: backproping the atomic compute graph", 01:26:31 "exercise 2: cross entropy loss backward pass" |

Kandidat yang juga lolos tetapi tidak dipilih: `IN2XmBhILt4` "Neural Networks Pt. 2: Backpropagation Main Ideas" (StatQuest with Josh Starmer, 17:33, 2020-10-18) — cocok sebagai alternatif ringan untuk `s-backprop`. Tidak ditemukan video berbahasa Indonesia yang diverifikasi dalam riset ini.

## 13. Referensi

**Paper** (PDF/abstrak dibuka 24 Des 2026 kecuali ditandai).
- Rumelhart, D., Hinton, G., Williams, R. (1986). *Learning representations by back-propagating errors.* Nature 323:533–536. https://doi.org/10.1038/323533a0 (data tonggak dari R01; tidak dibuka ulang)
- Baydin, A. G., Pearlmutter, B., Radul, A., Siskind, J. (2018). *Automatic differentiation in machine learning: a survey.* JMLR. https://arxiv.org/abs/1502.05767 [dicek]
- Kingma, D., Ba, J. (2014/ICLR 2015). *Adam: A Method for Stochastic Optimization.* https://arxiv.org/abs/1412.6980 [dicek]
- Loshchilov, I., Hutter, F. (2017/ICLR 2019). *Decoupled Weight Decay Regularization.* https://arxiv.org/abs/1711.05101 [dicek]
- Loshchilov, I., Hutter, F. (2016/ICLR 2017). *SGDR: Stochastic Gradient Descent with Warm Restarts.* https://arxiv.org/abs/1608.03983 [dicek]
- Glorot, X., Bengio, Y. (2010). *Understanding the difficulty of training deep feedforward neural networks.* AISTATS, PMLR 9:249–256. https://proceedings.mlr.press/v9/glorot10a/glorot10a.pdf [dicek]
- He, K., Zhang, X., Ren, S., Sun, J. (2015). *Delving Deep into Rectifiers: Surpassing Human-Level Performance on ImageNet Classification.* ICCV. https://arxiv.org/abs/1502.01852 [dicek]
- Srivastava, N., Hinton, G., Krizhevsky, A., Sutskever, I., Salakhutdinov, R. (2014). *Dropout: A Simple Way to Prevent Neural Networks from Overfitting.* JMLR 15. https://jmlr.org/papers/v15/srivastava14a.html (tidak dibuka)
- Nakkiran, P., Kaplun, G., Bansal, Y., Yang, T., Barak, B., Sutskever, I. (2019). *Deep Double Descent: Where Bigger Models and More Data Hurt.* https://arxiv.org/abs/1912.02292 [dicek]
- Belkin, M., Hsu, D., Ma, S., Mandal, S. (2019). *Reconciling modern machine learning practice and the bias-variance trade-off.* PNAS. https://arxiv.org/abs/1812.11118 [dicek] (judul)
- Power, A., Burda, Y., Edwards, H., Babuschkin, I., Misra, V. (2022). *Grokking: Generalization Beyond Overfitting on Small Algorithmic Datasets.* https://arxiv.org/abs/2201.02177 [dicek]
- Reddi, S., Kale, S., Kumar, S. (2018). *On the Convergence of Adam and Beyond.* ICLR. https://openreview.net/forum?id=ryQu7f-RZ (tautan dari docstring torch; tidak dibuka)
- Pascanu, R., Mikolov, T., Bengio, Y. (2013). *On the difficulty of training Recurrent Neural Networks.* https://arxiv.org/abs/1211.5063 [dicek] (judul)
- Goyal, P. dkk. (2017). *Accurate, Large Minibatch SGD: Training ImageNet in 1 Hour.* https://arxiv.org/abs/1706.02677 [dicek] (judul)
- Smith, L., Topin, N. (2017). *Super-Convergence: Very Fast Training of Neural Networks Using Large Learning Rates.* https://arxiv.org/abs/1708.07120 [dicek] (judul)
- Szegedy, C. dkk. (2016). *Rethinking the Inception Architecture for Computer Vision* (label smoothing). https://arxiv.org/abs/1512.00567 [dicek] (judul)
- Hu, S. dkk. (2024). *MiniCPM: Unveiling the Potential of Small Language Models with Scalable Training Strategies* (schedule WSD). https://arxiv.org/abs/2404.06395 [dicek] (judul)
- Touvron, H. dkk. (2023). *Llama 2: Open Foundation and Fine-Tuned Chat Models.* https://arxiv.org/abs/2307.09288 [dicek] (§2.2 hyperparameter)
- Liu, J. dkk. (2025). *Muon is Scalable for LLM Training.* https://arxiv.org/abs/2502.16982 [dicek]
- Wen, K., Hall, D., Ma, T., Liang, P. (2025). *Fantastic Pretraining Optimizers and Where to Find Them.* https://arxiv.org/abs/2509.02046 [dicek]
- Kimi Team (2025). *Kimi K2: Open Agentic Intelligence.* https://arxiv.org/abs/2507.20534 [dicek]
- DeepSeek-AI (2026). *DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence.* https://arxiv.org/html/2606.19348 [dicek] (bagian optimizer)
- Magakyan, G., Parrilo, P., Ozdaglar, A. (2026). *Spectral Scaling Laws of Muon.* https://arxiv.org/abs/2606.04058 [dicek]

**Tulisan, dokumentasi, repositori.**
- Jordan, K. (8 Des 2024). *Muon: An optimizer for hidden layers in neural networks.* https://kellerjordan.github.io/posts/muon/ [dicek]
- Karpathy, A. (25 Apr 2019). *A Recipe for Training Neural Networks.* https://karpathy.github.io/2019/04/25/recipe/ [dicek]
- Karpathy, A. (12 Feb 2026). *microgpt.* https://karpathy.github.io/2026/02/12/microgpt/ [dicek]
- `karpathy/micrograd` (MIT; push terakhir 2026-08-03). https://github.com/karpathy/micrograd [dicek] (API GitHub)
- Dokumentasi PyTorch 2.16: https://docs.pytorch.org/docs/2.16/generated/torch.optim.Muon.html [dicek], https://docs.pytorch.org/docs/2.16/generated/torch.optim.AdamW.html [dicek], https://docs.pytorch.org/docs/2.16/generated/torch.nn.utils.clip_grad_norm_.html [dicek]; dokumentasi 2.9 Muon https://docs.pytorch.org/docs/2.9/generated/torch.optim.Muon.html [dicek]
- PyPI torch 2.9.0 (unggahan pertama 2025-10-15): https://pypi.org/pypi/torch/2.9.0/json [dicek]
- Source torch 2.16.0 terpasang: `torch/optim/{sgd,adam,adamw,_muon,lr_scheduler}.py`, `torch/nn/utils/clip_grad.py`, `torch/nn/modules/linear.py` [dicek]

**Cara membaca paper terpenting.**
- *Kingma & Ba (Adam).* Baca Algoritma 1 dan §2.1 (ukuran langkah efektif, batas \(\alpha\)) dulu, lalu §3 (koreksi bias, termasuk kalimat bahwa tanpa koreksi langkah awal "much larger"). Analisis konvergensi §4 boleh dilewati: Reddi dkk. 2018 kemudian menunjukkan masalah pada bukti aslinya. Bandingkan baris demi baris dengan `_single_tensor_adam` di torch untuk melihat letak ε.
- *Loshchilov & Hutter (AdamW).* Abstrak dan §2 sudah memuat inti: L2 ≡ weight decay hanya untuk SGD. Perhatikan argumen "weights with large historic gradient amplitudes are regularized less". Gambar hyperparameter (lr vs weight decay) menunjukkan AdamW membuat dua kenop itu lebih terpisah; jangan salin angkanya tanpa kondisinya (CIFAR-10, ResNet).
- *Glorot & Bengio (2010).* Fokus ke §4.2.1: penurunan varians maju dan mundur yang berujung pada persamaan (16). Histogram aktivasi di makalah adalah inspirasi lab inisialisasi; gambar ulang dengan simulasi sendiri.
- *Nakkiran dkk. (double descent).* Gambar 1 dan definisi *effective model complexity* (§2) adalah inti. Perhatikan syaratnya: label noise membuat puncak lebih jelas, dan puncak berada di ambang interpolasi. Jangan menggeneralisasi menjadi "model lebih besar selalu lebih baik".
- *Liu dkk. (Moonlight) dibaca berpasangan dengan Wen dkk. (Fantastic Optimizers).* Yang pertama menunjukkan cara menskalakan Muon (weight decay, penskalaan RMS) dan klaim ~2×; yang kedua menunjukkan bahwa klaim speedup sangat bergantung pada tuning baseline dan skala model. Latihan membaca kritis: catat skala model, jumlah token, dan cara baseline dituning di masing-masing.

## 14. Glosarium modul

- **Loss function**: fungsi yang mengubah prediksi dan target menjadi satu angka kesalahan; training meminimalkannya terhadap parameter.
- **Gradien**: vektor turunan parsial loss terhadap semua parameter; ber-shape sama dengan parameter dan menunjuk ke arah naik tercuram.
- **Gradient descent**: aturan \(\theta \leftarrow \theta - \eta\nabla L\); melangkah melawan gradien.
- **Learning rate**: η, pengali panjang langkah; terlalu besar membuat loss meledak (\(\eta > 2/\lambda_{\max}\) pada kuadrat), terlalu kecil membuat training lambat.
- **Backpropagation**: algoritma reverse-mode yang menghitung gradien loss terhadap semua parameter dengan chain rule dari keluaran ke masukan; tidak memperbarui bobot.
- **Computational graph**: graf berarah asiklik berisi operasi dan nilai antara; forward mengisi nilai, backward mengalirkan turunan.
- **Autograd**: sistem yang merekam graf komputasi saat forward lalu menjalankan backprop otomatis (`loss.backward()` di PyTorch).
- **Chain rule kalkulus**: turunan fungsi komposit = hasil kali turunan lokal; bila ada beberapa jalur, kontribusinya dijumlahkan.
- **SGD**: stochastic gradient descent; gradient descent dengan gradien dari sampel atau mini-batch acak.
- **Mini-batch**: sekelompok kecil contoh untuk satu langkah; gradiennya penaksir tak bias gradien penuh dengan varians ∝ 1/B.
- **Momentum**: buffer kecepatan \(b \leftarrow \mu b + g\) yang meratakan dan mempercepat langkah; langkah efektif ≈ η/(1 − μ).
- **Adam**: optimizer dengan rata-rata bergerak gradien (\(m\)) dan kuadrat gradien (\(v\)) plus koreksi bias; langkah per koordinat ≈ lr.
- **AdamW**: Adam dengan weight decay terpisah \(\theta \leftarrow \theta(1-\eta\lambda)\), bukan L2 di gradien.
- **Weight decay**: penyusutan bobot ke nol setiap langkah; setara L2 hanya pada SGD.
- **Learning-rate schedule**: aturan mengubah lr terhadap langkah (warmup, cosine, linear, OneCycle, WSD).
- **Warmup**: fase awal saat lr dinaikkan bertahap dari kecil ke puncak.
- **Gradient clipping**: membatasi norma gradien gabungan ke nilai maksimum tanpa mengubah arahnya.
- **Inisialisasi Xavier**: bobot acak dengan \(\mathrm{Var}(w) = 2/(n_{in}+n_{out})\) (Glorot & Bengio 2010), cocok untuk aktivasi simetris seperti tanh.
- **Inisialisasi He**: bobot acak dengan \(\mathrm{Var}(w) = 2/n_{in}\) (He dkk. 2015), mengompensasi ReLU yang membuang separuh sinyal.
- **Vanishing gradient**: gradien mengecil secara eksponensial terhadap kedalaman sehingga layer awal hampir tidak belajar.
- **Exploding gradient**: gradien membesar secara eksponensial terhadap kedalaman sehingga update meledak atau NaN.
- **Overfitting**: model cocok dengan data latih tetapi memburuk pada data validasi; celah train–validation melebar.
- **Regularisasi**: teknik yang menahan overfitting (weight decay, dropout, early stopping, label smoothing, data lebih banyak).
- **Dropout**: mematikan aktivasi secara acak dengan peluang p saat training (sisanya dikali 1/(1 − p)); identitas saat evaluasi.
- **Double descent**: kurva test error yang turun, naik ke puncak di ambang interpolasi, lalu turun lagi saat model (atau lama training) bertambah.
- **Grokking**: generalisasi yang muncul jauh sesudah model menghafal data latih (Power dkk. 2022).

Istilah tambahan (tidak dimiliki modul lain menurut OWNERSHIP.md):
- **Muon**: optimizer untuk matriks bobot 2D yang mengortogonalkan update momentum dengan iterasi Newton–Schulz.
- **Iterasi Newton–Schulz**: iterasi polinom matriks yang mendorong semua nilai singular ke sekitar 1 tanpa SVD.
- **Koreksi bias (Adam)**: pembagian \(m_t\) dan \(v_t\) dengan \(1-\beta^t\) untuk menghapus bias akibat inisialisasi nol.
- **Nesterov momentum**: varian momentum yang melangkah dengan \(g + \mu b\) ("melihat ke depan").
- **RMSProp**: pembagian gradien per koordinat dengan akar rata-rata bergerak kuadratnya.
- **AMSGrad**: varian Adam yang memakai maksimum historis \(v\).
- **Early stopping**: berhenti (atau memilih checkpoint) di minimum loss validasi.
- **Label smoothing**: target one-hot dicampur distribusi seragam \((1-\varepsilon)y + \varepsilon/K\).
- **Reverse mode / forward mode**: dua cara automatic differentiation; reverse murah bila output sedikit, forward murah bila input sedikit.
- **Ambang interpolasi**: ukuran model (atau lama training) saat model pertama kali mampu mencapai train error ≈ 0.

## 15. Catatan ketidakpastian & koreksi

**Belum terverifikasi / sengaja tidak ditulis sebagai fakta.**
- Versi torch saat argumen `disallow_implicit_grad_accumulation` (backward) dan `decoupled_weight_decay` (Adam) pertama kali muncul: hanya dipastikan ada di 2.16.0.
- Klaim pramuka S3 §4.1 bahwa arXiv 2606.04058 menyebut "Kimi-K2, GLM-5, and DeepSeek-V4 … were all trained with Muon": abstrak hanya menulis "recent open-source state-of-the-art models adopting Muon"; badan makalah tidak dibuka. Pemakaian Muon oleh **GLM-5** belum diverifikasi dari sumber primer dan tidak ditulis.
- Tanggal DeepSeek-V4 (diselesaikan verifikator, 24 Des 2026): halaman abstrak arXiv 2606.19348 menulis "Submitted on 26 Apr 2026" walaupun ID-nya berawalan 2606; konsisten dengan rilis repo 2026-04-22 di R01. §6 kini menulis 26 Apr 2026 (arXiv v1).
- Letak puncak double descent (nilai k) di Gambar 1 Nakkiran dkk.: angka per titik hanya ada di gambar; tidak disalin.
- RMSProp (Tieleman & Hinton 2012, slide kuliah), Polyak (1964), Nesterov (1983), dan makalah Srivastava dkk. tidak dibuka; atribusinya umum tetapi tidak dicek di sumber primer. Untuk Pascanu dkk. (clipping), Goyal dkk. (warmup bertahap), Smith & Topin (OneCycle), Szegedy dkk. (label smoothing), Belkin dkk. (istilah double descent), dan MiniCPM (WSD) yang dicek hanya judul di arXiv; kontribusi yang disebut adalah atribusi umum, bukan kutipan isi.
- Intuisi Muon ("update momentum didominasi sedikit arah") diparafrasekan dari blog Keller Jordan tanpa kutipan kata demi kata.
- WSD hanya dicek sebagai judul MiniCPM; klaim seberapa luas WSD dipakai pada 2026 tidak diverifikasi (rinci di M16).
- **Percobaan double descent random-features gagal.** Fitur ReLU acak 1D dan random Fourier features (n = 20, least squares norma minimum, median 5–10 seed) tidak menunjukkan turunan kedua sampai p = 80–100: test MSE terus naik (mis. RFF: 0,022 di p = 5 → 1,45 di p = 20 → 85,6 di p = 100) dan train MSE tidak mencapai 0, kemungkinan karena matriks fitur ber-rank efektif rendah/sakit kondisi. Jangan membuat demo double descent di browser tanpa resep yang diuji ulang; pakai deskripsi bersumber (sidecar `double_descent_sumber`).

**Koreksi terhadap spesifikasi.**
1. Spesifikasi (Deliverable 3) menyebut Muon ditemukan pramuka di torch 2.16. Muon sudah bawaan `torch.optim` **sejak torch 2.9.0 (2025-10-15)**: halaman dokumentasi 2.9 ada, 2.8 tidak (404).
2. "Dipakai melatih beberapa model terbuka terbesar 2026": benar untuk DeepSeek-V4 (resmi, 2026); Kimi K2 (MuonClip) dari 2025; klaim untuk model lain belum dicek.
3. Deliverable 6 meminta "titik data" double descent dan grokking: makalah tidak memuat tabel titik untuk kurva utama; yang tersedia adalah kondisi eksperimen dan bentuk kurva (sidecar). Grafik di halaman harus berlabel "skematik, diadaptasi dari …".
4. `lab-overfit` memerlukan dropout, tetapi `NN.mlp` dari AI Image tidak punya dropout (dicek di `nn.js`): builder harus menambah mask atau memakai rekaman.
5. `lab-inisialisasi-gradien`: konfigurasi N(0,1) + ReLU mencapai ~10³⁷–10³⁸, di batas float32; wajib float64.
6. `lab-lanskap-loss-3d`: bila minimum berada di titik asal, AdamW tampak unggul karena weight decay menarik ke 0. Minimum digeser ke (1; 0,5).
7. Docstring `torch.optim.Muon` menulis \(B_t = \mu B_{t-1} + g_t\), kode memakai EMA `lerp`. Bukan bug (beda faktor konstan dihapus normalisasi), tetapi builder jangan menyalin rumus docstring sebagai "persis seperti kode".

**Konsistensi dengan FACTS dan riset lain.** FACTS §2 (torch 2.16.0 memuat `Muon` dan `Adafactor`; `transformers.AdamW` tidak ada; default `TrainingArguments`) konsisten dengan introspeksi riset ini. Angka ln V (ln 512 = 6,24; ln 50.257 = 10,82) dan gradien softmax [−0,341; 0,2424; 0,0986] sama dengan R03. Paket `pypdf` 7.4.2 dipasang ke venv bersama untuk membaca PDF paper (dry-run: hanya menambah satu paket, tidak mengubah paket lain).

### Log verifikasi (24 December 2026)

Verifikator independen (agent verifikasi M05). Semua cek ulang dijalankan di venv kursus (Python 3.12.10, torch 2.16.0+cpu, numpy 2.5.5, transformers 5.27.1) atau dibaca dari sumber primer pada 24 Des 2026. Skrip: `.work/scratch/verifikasi-M05/` (`cek.py`, `cek2.py`, `pdfcek.py`).

| # | Klaim | Vonis | Sumber | Perubahan |
|---|---|---|---|---|
| 1 | Versi lingkungan: Python 3.12.10, torch 2.16.0+cpu, numpy 2.5.5, transformers 5.27.1 | benar | introspeksi venv | — |
| 2 | torch 2.16.0 rilis 17 Des 2026 | benar | PyPI `torch/2.16.0/json`, upload_time 2026-12-17 | — |
| 3 | `torch.optim.Muon` bawaan sejak torch 2.9.0 (15 Okt 2025) | benar | PyPI 2.9.0 upload 2025-10-15; halaman docs 2.9 Muon ada, docs 2.8 Muon 404 | — |
| 4 | Signature ke-18 fungsi `meta.fns` di §4.5 | benar | `inspect.signature` torch 2.16.0 (`detach` builtin: hanya docstring) | — |
| 5 | Aturan update Muon: EMA `lerp`, Nesterov `lerp`, NS dalam bf16, normalisasi `norm().clamp(min=eps)`, transpos bila A > B, decay memakai lr sebelum penyesuaian, tiga opsi `adjust_lr_fn` dan rumusnya, `ns_steps` < 100, docstring Uniform(0,5; 1,5) dan \(B_t = \mu B_{t-1} + g_t\) | benar | source `torch/optim/_muon.py` 2.16.0 | — |
| 6 | Vektor uji Muon tiga langkah 2×3 dan 3×2 (sidecar `muon_3_langkah`) | benar | `torch.optim.Muon` dijalankan ulang; selisih maks 4,9·10⁻⁷ (pembulatan 6 desimal) | — |
| 7 | Adam: ε sesudah \(\sqrt{v}/\sqrt{1-\beta_2^t}\), `step_size = lr/(1-β₁ᵗ)`, AMSGrad atas \(v\) belum dikoreksi, decoupled = `param.mul_(1 - lr*wd)`; AdamW memaksa `decoupled_weight_decay=True` di `__setstate__` | benar | source `adam.py`, `adamw.py` 2.16.0 | — |
| 8 | Tabel satu langkah Adam + L2 vs AdamW (1,9/1,88; 2,1/2,08; 1,9/1,98) | benar | torch float64 dijalankan ulang | — |
| 9 | Vektor uji tiga langkah SGD, momentum, Nesterov, Adam, Adam + L2, AdamW (λ 0,1 dan default) | benar | torch float64 dijalankan ulang, identik sampai 10 desimal | — |
| 10 | Faktor koreksi \(1-\beta_2^t\) di t = 10 tertulis 0,00999 | **salah** | Python: 0,009955 | diganti 0,00996 (§2.7) |
| 11 | Softmax + CE (p, L, gradien) dan MLP 2-2-2 (L 0,643816, ∂L/∂W₁, ∂L/∂W₂, L 0,252930 sesudah satu langkah) | benar | autograd float64 dijalankan ulang | — |
| 12 | Angka schedule: lr₁₀₁, lr₉₉₉, luas 0,54495 dan 0,5005, OneCycle (lr dan momentum, luas 0,501), `CosineAnnealingLR` naik lagi (0 di t = 10, 1,0 di t = 20) | benar | Python + torch dijalankan ulang | — |
| 13 | Peta skalar Newton–Schulz: φ(1) = 0,701; lintasan dari 0,1 dan 0,001 | benar | Python | — |
| 14 | Vektor uji lab 3D: mangkuk AdamW t = 300 (0,962462; 0,490893), momentum t = 3, lembah SGD t = 300, pelana 52/19/11, AdamW y = 1,406589 | benar | numpy dijalankan ulang dengan aturan §4.2 | — |
| 15 | Vektor uji Adam deret jarang (langkah 2/3/11, rata-rata 0,3202) | benar | Python | — |
| 16 | `clip_grad_norm_` (1e-6, clamp maks 1), default `nn.Linear` = `kaiming_uniform_(a=√5)`, `finfo`, `calculate_gain`, keluaran `Dropout(0.5)` seed 0, `fused` mendukung CPU | benar | source + introspeksi torch 2.16.0 | — |
| 17 | `gradcheck`: "input wajib float64" | **tidak tepat** | uji: input float32 tidak ditolak; hasil `False` + peringatan "not a double precision" | §2.6 dan §4.5 diperhalus |
| 18 | `disallow_implicit_grad_accumulation` "ditambahkan" di torch 2.16 | tak terverifikasi | hanya terbukti ada di 2.16.0 | §2.6: "menambah" → "memiliki" |
| 19 | Default Adam di makalah; kalimat "much larger" di §3 | benar | PDF arXiv 1412.6980 | — |
| 20 | AdamW: L2 membuat bobot dengan amplitudo historis besar "regularized less" | benar | PDF arXiv 1711.05101 §1 | — |
| 21 | Biaya AD: n·c·ops(f) vs m·c·ops(f), c < 6, biasanya c ∼ [2, 3] (Griewank & Walther 2008) | benar | PDF arXiv 1502.05767 | — |
| 22 | Resep pretraining Llama 2 (β₂ 0,95, eps 10⁻⁵, warmup 2.000, decay ke 10%, wd 0,1, clipping 1,0) | benar | PDF arXiv 2307.09288 §2.2 | — |
| 23 | Kondisi Gambar 1 double descent (ResNet18 lebar k, [k, 2k, 4k, 8k], CIFAR-10 15% label noise, augmentasi, Adam 4K epoch, k = 64 standar) | benar | PDF arXiv 1912.02292 | — |
| 24 | Grokking: 2 layer, lebar 128, 4 head, ±4·10⁵ parameter non-embedding; AdamW 10⁻³, wd 1, β₂ 0,98, warmup 10, batch 512; Gambar 1 pembagian mod 97, 50% data, < 10³ / 10⁵ / ≈ 10⁶ langkah | benar | PDF arXiv 2201.02177 Lampiran A.1 dan keterangan Gambar 1 | ditambah "(mana yang lebih kecil)" dan anggaran 10⁵ update (§2.10) |
| 25 | Liu dkk.: ~2× efisiensi komputasi vs AdamW, Moonlight 3B/16B MoE, 5,7T token, v1 24 Feb 2025 | benar | abstrak arXiv 2502.16982 | — |
| 26 | Wen, Hall, Ma, Liang: v1 2 Sep 2025, v3 25 Okt 2026; 10 optimizer, 4 skala 0,1B–1,2B, 1–8× Chinchilla; 1,4× → 1,1× | benar | abstrak arXiv 2509.02046 | — |
| 27 | Kimi K2: MuonClip, 15,5T token "with zero loss spike", 1T total / 32B aktif, v1 28 Jul 2025, v2 3 Feb 2026 | benar | abstrak arXiv 2507.20534 | — |
| 28 | DeepSeek-V4: judul; Muon untuk sebagian besar modul; AdamW untuk embedding, prediction head, bias statis dan gating mHC, bobot RMSNorm; weight decay, Nesterov, penskalaan RMS; NS hibrida | benar | HTML arXiv 2606.19348 §2.4 | detail NS 8 + 2 iterasi ditambahkan (§2.7, §6, fakta lintas modul) |
| 29 | Tanggal DeepSeek-V4 "Apr–Jun 2026" | tidak presisi | abstrak arXiv: "Submitted on 26 Apr 2026" | §6 dan §15 diperbarui |
| 30 | Magakyan, Parrilo, Ozdaglar: v1 2 Jun 2026; 77M–2,8B; NS 5 langkah cukup sampai layer tengah-akhir, sebagian layer akhir gagal di skala frontier | benar | abstrak arXiv 2606.04058 | — |
| 31 | Blog Keller Jordan 8 Des 2024: speedrun 3,28 val loss 1,35×; CIFAR-10 94% 3,3 → 2,6 A100-detik; koefisien NS; intuisi "rare directions" | benar | kellerjordan.github.io/posts/muon/ | — |
| 32 | microgpt 12 Feb 2026: 200 baris Python murni tanpa dependensi, berisi autograd engine | benar; nama kelas `Value` tak terverifikasi | karpathy.github.io/2026/02/12/microgpt/ | §6: "autograd `Value`" → "autograd engine" |
| 33 | `karpathy/micrograd` lisensi MIT, push terakhir 2026-08-03 | benar | API GitHub | — |
| 34 | Tujuh ID video (judul, kanal, durasi, tanggal, chapter yang dikutip) | benar | `tools/yt-verify.mjs`, 24 Des 2026: semua ok, oEmbed 200, embeddable | — |
| 35 | Default `TrainingArguments`: optim `adamw_torch_fused`, scheduler `linear`, `warmup_steps` 0, tanpa `warmup_ratio` | benar | introspeksi transformers 5.27.1 (konsisten FACTS §2) | — |

Tidak dicek ulang oleh verifikator (hasil hitungan internal riset, bukan klaim sumber luar): simulasi inisialisasi 50 layer (sidecar `inisialisasi`) dan deret Adam berderau (keduanya bergantung pada replika `IMG.rng`), serta rekaman [smoke] `overfit_rekaman` dan daftar periksa debugging. Builder sebaiknya menguji paritasnya saat membangun lab.

### Fakta lintas modul
- `torch.optim.Muon` tersedia sejak torch 2.9.0 (PyPI 2025-10-15; dokumentasi 2.9 ada, 2.8 tidak); di torch 2.16.0 signature-nya `Muon(params, lr=0.001, weight_decay=0.1, momentum=0.95, nesterov=True, ns_coefficients=(3.4445, -4.775, 2.0315), eps=1e-07, ns_steps=5, adjust_lr_fn=None)` — docs.pytorch.org + introspeksi, 2026-12-24
- `torch.optim.Muon` hanya menerima parameter 2D (`ValueError` di konstruktor), menghitung Newton–Schulz dalam bfloat16, dan menskalakan lr dengan √max(1, A/B) secara default — source `torch/optim/_muon.py` torch 2.16.0, 2026-12-24
- `torch.optim.AdamW` = subkelas `Adam` dengan `decoupled_weight_decay=True`; default weight_decay AdamW 0,01, Adam 0 (sebagai L2 di gradien) — introspeksi torch 2.16.0, 2026-12-24
- Default `nn.Linear` memakai `kaiming_uniform_(a=√5)` = U(±1/√fan_in), varians 1/(3·fan_in), bukan Xavier maupun He — source torch 2.16.0, 2026-12-24
- `LambdaLR` dengan λ(0) = 0 dan `get_cosine_schedule_with_warmup` (transformers 5.27.1) memberi lr 0 pada langkah pertama; `CosineAnnealingLR` naik lagi sesudah `T_max`; `LinearLR` menolak `start_factor=0` — dijalankan di venv kursus, 2026-12-24
- `clip_grad_norm_` mengembalikan norma total sebelum pemotongan; faktor = clamp(max_norm/(total_norm + 1e-6), max=1) — source torch 2.16.0, 2026-12-24
- Resep pretraining Llama 2: AdamW β₁ 0,9, β₂ 0,95, eps 10⁻⁵, cosine dengan warmup 2.000 langkah ke 10% lr puncak, weight decay 0,1, clipping 1,0 — arXiv 2307.09288 §2.2, dibaca 2026-12-24
- DeepSeek-V4 dilatih dengan Muon (hybrid Newton–Schulz: 8 iterasi dengan (3,4445; −4,7750; 2,0315) lalu 2 iterasi dengan (2; −1,5; 0,5)) untuk sebagian besar modul; AdamW untuk embedding, prediction head, bias statis dan gating mHC, bobot RMSNorm — arXiv 2606.19348 (v1 dikirim 26 Apr 2026), dibaca 2026-12-24
- Kimi K2 memakai MuonClip (Muon + QK-clip) dan pretraining 15,5T token tanpa loss spike — arXiv 2507.20534, dibaca 2026-12-24
- Klaim efisiensi Muon ~2× vs AdamW (Liu dkk., arXiv 2502.16982) vs speedup optimizer matriks 1,4× (0,1B) → 1,1× (1,2B) dengan tuning adil (Wen dkk., arXiv 2509.02046 v3) — abstrak arXiv, 2026-12-24
- Biaya reverse-mode AD = m·c·ops(f) dengan c < 6, biasanya 2–3 (forward mode n·c·ops(f)) — Baydin dkk. 2018 (arXiv 1502.05767), 2026-12-24
- Video micrograd Karpathy `VMj-3S1tku0` (2:25:52, terbit 2022-08-16) dan seri 3Blue1Brown `IHZwWFHWa-w`, `Ilg3gGewQ5U`, `tIeHLnjs5U8` lolos yt-verify — tools/yt-verify.mjs, 2026-12-24
