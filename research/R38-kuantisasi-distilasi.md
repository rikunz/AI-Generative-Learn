# R38 — Kuantisasi, Distilasi & Model Kecil
> Riset swarm • Tanggal: 2026-12-24 • Modul: modules/m38-kuantisasi-distilasi/ • Status: final

## 0. Ringkasan untuk builder

1. **Pertanyaan pemandu terjawab dengan angka resmi.** Llama 3.1 8B (8.030.261.248 parameter) berukuran 16,06 GB dalam BF16 dan 4,91 GB (4,58 GiB) dalam GGUF `Q4_K_M`; README `llama-quantize` mencatat Q4_K_M = 4,8944 bit per bobot dan 4,58 GiB untuk model itu. Rumus "parameter × bit ÷ 8" mereproduksi angka resmi sampai dua desimal (§2.2, §5).
2. **Rumus inti** (asimetris, mengikuti Jacob dkk. 2017/CVPR 2018): \(s = (\max(x,0) - \min(x,0))/(2^b - 1)\), \(z = \mathrm{round}(-\min/s)\), \(q = \mathrm{clip}(\mathrm{round}(x/s) + z, 0, 2^b-1)\), \(\hat x = s(q - z)\); galat ≤ s/2 di dalam rentang kisi. Vektor uji 6 angka pada 8, 4, dan 3 bit sudah dihitung (§2.2, §7).
3. **Pengukuran sendiri pada model 260K** (inferensi numpy, semua 36 matriks 2D termasuk embedding, simetris): 8 bit per kanal KL 0,00059 nats, perplexity 3,743 vs 3,745 asli, teks greedy identik; 4 bit per kanal KL 0,211, PPL 4,49, teks berubah tetapi masih lancar; 4 bit per tensor KL 2,33, PPL 36,8 (rusak); 3 bit per kanal KL 2,21, PPL 33; ternary pasca-training PPL 172–391. Inilah "aha" lab utama (§7.1).
4. **Granularitas sama pentingnya dengan jumlah bit.** Pada 4 bit, per tensor merusak model 260K sedangkan per kanal hanya menggeser. Contoh matriks 2×4: baris kecil menjadi nol semua bila skala per tensor (galat 100%), galat 5,6% bila per kanal.
5. **Model kecil jauh lebih peka daripada model besar.** Llama 3 8B `q4_K_M` hanya KLD 0,031 dan `q8_0` 0,0014 (tabel llama.cpp); model 260K dengan 4 bit per kanal KLD 0,21. Llama 3 8B sendiri lebih peka daripada Llama 2 7B (q4_K_M KLD 0,031 vs 0,013), sejalan dengan temuan Kumar dkk. (2024) bahwa degradasi kuantisasi pasca-training naik bila model dilatih dengan lebih banyak data.
6. **Kepekaan tidak merata.** Satu tensor dikuantisasi sendirian (4 bit per tensor): KL tertinggi `wk` layer 1 (0,205) dan embedding (0,192), terendah `wo` layer 2 (0,0042), rasio ±49×. Pada 3 bit per kanal embedding paling peka (0,242), `wo`/`wq` paling tahan (±0,006). Ini alasan rilis nyata memakai presisi berbeda per jenis modul (§2.5) dan alasan `llama-imatrix --dkl-probe` mengukur "degrade-one delta-KL" per tensor, persis yang dilakukan `lab-sensitivitas-layer`.
7. **Bobot menumpuk di dekat nol.** Pada model 260K, 81–85% bobot layer berada di |w| < 0,25·absmax tensornya; kurtosis 5–12,5 (normal = 3). Dengan skala absmax per tensor, kisi NF4/FP4 memberi galat relatif 0,14–0,16 vs INT4 seragam 0,22–0,25; dengan skala per blok 64 selisihnya menyempit (NF4 ±0,093, INT4 ±0,108, FP4 ±0,107).
8. **GGUF adalah format berkas, bukan algoritma.** Header `GGUF` (versi 3), jumlah tensor, jumlah pasangan metadata, metadata bertipe, info tensor (dimensi ditulis dari yang terdalam), padding ke `general.alignment` (default 32), lalu data. Berkas GGUF stories260K yang kita tulis dengan `gguf` 0.19.0: F32 1.053.984 byte, Q8_0 454.112 byte; `ffn_down` (baris 172) tidak bisa Q8_0 karena butuh kelipatan 32.
9. **Tipe GGUF dari sumbernya (`ggml-common.h`):** Q8_0 8,5 bpw; Q4_0 4,5; Q4_K 4,5; Q5_K 5,5; Q6_K 6,5625; Q3_K 3,4375; Q2_K 2,625; IQ4_XS 4,25; MXFP4 4,25; NVFP4 4,5; TQ2_0 2,0625; TQ1_0 1,6875; PTQ1_0 1,75. Akhiran `_S/_M/_L` adalah campuran tipe per tensor, karena itu Q4_K_M rata-rata 4,89 bpw, bukan 4,5.
10. **Baru di llama.cpp 2026:** `--target-bpw`/`--target-size` memilih campuran tipe otomatis dengan skor delta-KL (PR #15550, di-merge 23 Nov 2026); tipe `PTQ1_0` (ternary grup 128, id 143), `NVFP4` (40), `MXFP4` (39), `F8_E4M3` (43). Rilis stabil v1.2.0 (16 Des 2026), build harian b13683 (24 Des 2026).
11. **Format rilis vendor 2025–2026 bersifat per jenis modul:** gpt-oss MXFP4 hanya untuk expert (attention, router, embedding, `lm_head` tetap BF16), DeepSeek-V4 FP4 untuk expert + FP8 sisanya, Kimi K3 MXFP4 hasil QAT, Google merilis checkpoint QAT resmi Gemma 4 (`…-qat-q4_0-gguf`, `…-qat-w4a16-ct`, `…-qat-mobile-…`).
12. **Ternary: \(\log_2 3 \approx 1{,}585\) bit; harus dilatih begitu sejak awal.** BitNet b1.58 3B: PPL 9,91 vs 10,04 LLaMA 3B pembanding, memori 2,22 vs 7,89 GB (Tabel 1 paper, model dilatih dari nol). Kuantisasi ternary pasca-training pada model 260K menghancurkannya (PPL ratusan), dan README llama.cpp sendiri memperingatkan hal yang sama.
13. **Distilasi: soft label membawa kemiripan antar kelas.** Hinton dkk. (2015): gradien soft target berskala 1/T², maka dikali T²; MNIST: guru 67 galat, murid biasa 146, murid distilasi T = 20 hanya 74. Lab mainan kita: murid linear dengan 24 contoh, label keras puncak akurasi 0,547 lalu turun (overconfident), soft label mencapai batas Bayes 0,642.
14. **Distilasi LLM modern** bergeser ke on-policy distillation (GKD 2023, MiniLLM dengan reverse KL; DeepSeek-V4 mengganti tahap RL campuran dengan OPD), pruning + distilasi (Minitron: <3% data, sampai 40× lebih sedikit token per model turunan), dan SFT pada keluaran guru (gpt-oss: "large-scale distillation and reinforcement learning").
15. **Anti-distilasi kini terdokumentasi resmi.** Anthropic (23 Feb 2026): DeepSeek, Moonshot, MiniMax membuat >16 juta percakapan lewat ±24.000 akun palsu; (12 Okt 2026) pertahanan baru memangkas data yang dipanen 90–99%, ringkasan reasoning menurunkan nilai distilasi (SWE-bench Verified 71,8% vs 80,4%). Google GTIG (13 Feb 2026) menyebut "distillation attacks" sebagai pencurian IP. OpenAI melarang "Use Output to develop models that compete with OpenAI".
16. **API berubah:** `transformers` 5.27.1 punya 26 kelas konfigurasi kuantisasi; `GgufConfig(gguf_file=None, dequantize=False)` adalah quantizer sungguhan yang membiarkan bobot tetap dalam blok GGUF dan otomatis mendekuantisasi seluruh model bila paket `kernels` tidak ada; butuh paket `gguf` ≥ 0.10.0. `BitsAndBytesConfig` default `bnb_4bit_quant_type='fp4'` (bukan NF4, lihat M23).
17. **Jebakan paritas JS ↔ Python:** `Math.round(2.5) = 3`, `Math.round(-2.5) = -2`, sedangkan `np.round`/`torch.round` membulatkan ke genap (2 dan −2). Pakai fungsi `rne` yang sama di kedua sisi dan hitung dalam float64; pada bobot 260K, float32 vs float64 memberi 0 kode berbeda dari 259.328 bobot.
18. **Jebakan pengukuran:** PPL bisa nyaris sama sementara distribusi bergeser (8 bit per tensor: PPL 3,759 vs 3,745 tetapi top-1 berubah pada 3,2% posisi). Laporkan KL dan kesepakatan top-1, pakai teks evaluasi yang sama, dan jangan memakai teks evaluasi sebagai data kalibrasi.

## 1. Urutan pengajaran yang direkomendasikan

Total 165 menit. Urutan anchor mengikuti spesifikasi; satu perubahan kecil: konsep KL dan perplexity diperkenalkan singkat di `s-ptq` (lab pertama sudah menampilkannya), lalu dibahas tuntas di `s-mengukur-dampak`.

| # | Anchor | Isi | Lab / gambar | Menit |
|---|---|---|---|---|
| 0 | (pembuka) | Pertanyaan pemandu "16 GB → 4 GB, apa yang hilang?"; peta anatomi menyorot `ring-inferensi` dan semua matriks bobot | — | 5 |
| 1 | `s-angka-di-komputer` | Bit, int8/int4, float (tanda, eksponen, mantisa), bf16 vs fp32 (rinci di M16), FP8, E2M1; mengapa bobot tahan dibulatkan; memori = parameter × bit ÷ 8 | G1, `lab-memori-bit` | 20 |
| 2 | `s-ptq` | Kuantisasi seragam (skala, titik nol, galat s/2), simetris vs asimetris, per tensor vs per kanal vs per blok, data kalibrasi, RTN vs metode berbasis kepekaan (GPTQ, AWQ, importance matrix); KL dan PPL sekilas | G2, G3, `lab-kuantisasi-nyata` | 30 |
| 3 | `s-qat` | Fake quantization, straight-through estimator, kapan QAT dipakai (checkpoint QAT Gemma 4, MXFP4 QAT Kimi K3) | — | 10 |
| 4 | `s-format-rilis` | Format yang benar-benar dirilis vendor 2025–2026; presisi campuran per jenis modul; mesin yang membaca tiap format | G6, `lab-sensitivitas-layer` | 15 |
| 5 | `s-gguf` | Anatomi berkas, tipe legacy/k-quant/i-quant/ternary/FP4, akhiran `_S/_M/_L`, importance matrix, `--target-bpw`, penamaan berkas | G4 | 20 |
| 6 | `s-float-4bit` | FP8 berblok, MXFP4, NVFP4, NF4 (kuantil, untuk QLoRA di M23), IQ4_NL; kisi rapat di tengah | `lab-kisi-kuantisasi-3d` | 15 |
| 7 | `s-ternary` | \(\log_2 3\), pengemasan 5 trit per byte, BitNet b1.58 (absmean), matmul tanpa perkalian, mengapa harus dilatih sejak awal | — | 12 |
| 8 | `s-distilasi` | Guru–murid, soft label, temperature, T², distilasi tingkat kata vs sekuens vs on-policy, distilasi reasoning, anti-distilasi resmi | G5, `lab-distilasi` | 20 |
| 9 | `s-model-kecil` | Cara membuat model kecil (dilatih lama, distilasi, pruning); kapan cukup, kapan tidak | — | 8 |
| 10 | `s-mengukur-dampak` | PPL, KL ke model asli, kesepakatan top-1, uji tugas; tabel KLD llama.cpp; jebakan perbandingan dan klaim "lossless" | — | 10 |

Alasan penempatan lab: `lab-memori-bit` di awal karena menjawab pertanyaan pemandu dengan angka; `lab-kuantisasi-nyata` sesudah rumus agar slider bit dan granularitas sudah bermakna; `lab-sensitivitas-layer` di `s-format-rilis` karena hasilnya adalah argumen untuk presisi per jenis modul (bisa juga dirujuk dari `s-gguf` untuk `--dkl-probe`); `lab-kisi-kuantisasi-3d` di `s-float-4bit` karena membandingkan kisi INT4, NF4, dan FP4.

## 2. Penjelasan konsep inti

### 2.1 Angka di komputer (`s-angka-di-komputer`)

**Intuisi.** Komputer menyimpan angka dalam pola bit dengan panjang tetap. Makin sedikit bit, makin sedikit nilai berbeda yang bisa ditulis: 8 bit hanya punya 256 pola, 4 bit 16 pola, 2 bit 4 pola. Kuantisasi adalah keputusan "pola mana mewakili angka berapa".

**Bilangan bulat.** int8 bertanda: −128 … 127; uint8: 0 … 255; int4: −8 … 7; uint4: 0 … 15. Jarak antar nilai selalu 1, jadi presisinya seragam di seluruh rentang.

**Floating point.** Nilai = tanda × (1 + mantisa) × 2^(eksponen − bias). Bit eksponen menentukan **jangkauan**, bit mantisa menentukan **ketelitian relatif**. Tabel dari `torch.finfo` (R16 §2.2, torch 2.16.0, [dijalankan]) dipakai ulang tanpa diukur lagi:

| format | bit (tanda/eksponen/mantisa) | eps | maks | dipakai di modul ini untuk |
|---|---|---|---|---|
| fp32 | 1/8/23 | 1,19·10⁻⁷ | 3,40·10³⁸ | bobot referensi model 260K |
| bf16 | 1/8/7 | 0,0078125 | 3,39·10³⁸ | format rilis paling umum (Qwen4, Gemma 4) |
| fp16 | 1/5/10 | 0,000977 | 65.504 | skala blok GGUF (`ggml_half`) |
| FP8 E4M3 | 1/4/3 | 0,125 | 448 | bobot DeepSeek-V3 berblok 128×128 |
| FP8 E5M2 | 1/5/2 | 0,25 | 57.344 | gradien (konteks training, M16) |
| FP4 E2M1 | 1/2/1 | — | 6 | elemen MXFP4 dan NVFP4 |

**FP4 E2M1 dihitung tangan.** Bias eksponen 1. Bila e = 0 (subnormal): nilai = 0,5·m; bila e > 0: nilai = 2^(e−1)·(1 + m/2). Maka e = 0 → 0; 0,5. e = 1 → 1; 1,5. e = 2 → 2; 3. e = 3 → 4; 6. Delapan besaran {0; 0,5; 1; 1,5; 2; 3; 4; 6} dengan tanda → 15 nilai berbeda (+0 dan −0 sama). Tabel ini identik dengan `kvalues_fp4` di `ggml-common.h` (ditulis ×2: 0, 1, 2, 3, 4, 6, 8, 12, dengan komentar "e2m1 values (doubled), shared by MXFP4 and NVFP4"). Perhatikan: jarak antar nilai **melebar** menjauhi nol. Itulah "kisi rapat di tengah".

**Mengapa bobot jaringan tahan dibulatkan.** (a) Setiap keluaran neuron adalah jumlah puluhan sampai ribuan perkalian; galat pembulatan yang kecil dan bertanda acak sebagian saling meniadakan. (b) Jaringan dilatih dengan noise (SGD, dropout), sehingga tidak bergantung pada digit ke-7 sebuah bobot. (c) Bukti pada model kita: kuantisasi 8 bit per kanal mengubah bobot rata-rata 0,6% (galat relatif ‖W − Ŵ‖/‖W‖ = 0,0060) dan KL keluaran hanya 0,00059 nats. Batasnya: bila galat per bobot membesar (4 bit per tensor: 21%), keluaran rusak. Pada LLM besar ada masalah tambahan: **outlier aktivasi** yang muncul sistematis di model besar (LLM.int8(), Dettmers dkk. 2022, menamainya "emergent features" dan mengisolasinya ke perkalian 16-bit; default `llm_int8_threshold=6.0` di `BitsAndBytesConfig`).

**Memori = parameter × bit ÷ 8.** Turunannya: satu bobot b bit = b/8 byte. Untuk format berblok, bit efektif per bobot (bpw) memasukkan skala: Q4_0 menyimpan 32 bobot dalam 2 byte skala fp16 + 16 byte nibble = 18 byte → 18·8/32 = 4,5 bpw. Contoh lima format untuk Llama 3.1 8B (8.030.261.248 parameter; 1 GB = 10⁹ byte, 1 GiB = 2³⁰ byte):

| format | bpw | byte | GB | GiB |
|---|---|---|---|---|
| FP32 | 32 | 32.121.044.992 | 32,12 | 29,92 |
| BF16 | 16 | 16.060.522.496 | 16,06 | 14,96 |
| Q8_0 | 8,5 | 8.532.152.576 | 8,53 | 7,95 |
| Q4_K_M (rata-rata resmi) | 4,8944 | 4.912.913.832 (dibulatkan) | 4,91 | 4,58 |
| TQ1_0 (ternary) | 1,6875 | 1.693.883.232 | 1,69 | 1,58 |

Cek silang: README llama.cpp menulis F16 = 14,96 GiB, Q8_0 = 7,95 GiB, Q4_K_M = 4,58 GiB untuk Llama 3.1 8B, dan "Original size 32.1 GB" untuk FP32 (tabel Memory/Disk Requirements). Semua cocok. Overhead lain di luar rumus: metadata GGUF (kecil), KV cache saat inferensi (M17), aktivasi, dan runtime. **Aturan praktis** (bukan fakta bersumber): siapkan ±10–20% di atas ukuran berkas untuk konteks pendek; untuk konteks panjang hitung KV cache terpisah (M17: Llama 3.1 8B bf16 128 KiB per token).

**Miskonsepsi.** "4 bit berarti ukuran tepat seperempat bf16." Q4_K_M rata-rata 4,89 bpw karena skala blok dan tensor tertentu disimpan dengan tipe lebih tinggi; rasio nyata 16 / 4,89 = 3,27×, bukan 4×.

### 2.2 Kuantisasi seragam: skala, titik nol, galat (`s-ptq`, bagian 1)

**Intuisi.** Bentangkan penggaris berjarak sama di atas rentang bobot, lalu geser setiap bobot ke garis terdekat. Jarak garis = **skala** s. Garis yang mewakili angka 0 = **titik nol** z.

**Definisi formal (asimetris, Jacob dkk. 2017).** Paper menulis hubungan nyata–terkuantisasi sebagai \(r = S(q - Z)\) dengan q bilangan bulat tak bertanda dan Z bilangan bulat yang membuat nol nyata terwakili persis. Untuk b bit, \(q_{\min} = 0\), \(q_{\max} = 2^b - 1\). Rentang dipaksa memuat nol: \(\ell = \min(\min_i x_i, 0)\), \(h = \max(\max_i x_i, 0)\).

$$s = \frac{h - \ell}{q_{\max} - q_{\min}}, \qquad z = \mathrm{clip}\Big(\mathrm{round}\big(q_{\min} - \tfrac{\ell}{s}\big), q_{\min}, q_{\max}\Big)$$

$$q = \mathrm{clip}\big(\mathrm{round}(x/s) + z,\; q_{\min}, q_{\max}\big), \qquad \hat x = s\,(q - z)$$

**Penurunan galat.** Untuk x di dalam rentang kisi, \(\hat x = s\cdot\mathrm{round}(x/s)\), sehingga \(|x - \hat x| = s\,|x/s - \mathrm{round}(x/s)| \le s/2\), karena pembulatan memindahkan bilangan paling jauh setengah satuan. Galat rata-rata kuadrat untuk galat yang tersebar rata di \([-s/2, s/2]\) adalah \(s^2/12\). Setiap tambahan 1 bit menggandakan jumlah garis, membagi dua s, dan membagi empat galat kuadrat. Catatan tepi: karena z dibulatkan, ujung rentang bisa sedikit di luar kisi dan terpotong (`clip`); galatnya tetap kecil (contoh 4 bit di bawah: −1,30 → −1,2333).

**Varian simetris (absmax).** z = 0, \(s = \max_i |x_i| / (2^{b-1} - 1)\), \(q = \mathrm{clip}(\mathrm{round}(x/s), -(2^{b-1}-1), 2^{b-1}-1)\). Lebih sederhana (tanpa z, perkalian lebih murah) dan wajar karena bobot kira-kira simetris; kelemahannya: bila sebaran miring, separuh kisi terbuang. GPTQ di `transformers` default `sym=True`; Q4_0/Q8_0 di GGUF juga simetris dengan satu skala per blok.

**Contoh angka wajib (dihitung Python, `np.round` = pembulatan ke genap; tidak ada nilai yang tepat di .5).** x = (−1,30; −0,45; 0,07; 0,38; 0,91; 2,40).

| skema | s | z | q | \(\hat x\) | galat maks | s/2 |
|---|---|---|---|---|---|---|
| asimetris 8 bit | 3,7/255 = 0,0145098 | 90 | 0, 59, 95, 116, 153, 255 | −1,305882; −0,449804; 0,072549; 0,377255; 0,914118; 2,394118 | 0,005882 | 0,007255 |
| asimetris 4 bit | 3,7/15 = 0,246667 | 5 | 0, 3, 5, 7, 9, 15 | −1,233333; −0,493333; 0; 0,493333; 0,986667; 2,466667 | 0,113333 | 0,123333 |
| asimetris 3 bit | 3,7/7 = 0,528571 | 2 | 0, 1, 2, 3, 4, 7 | −1,057143; −0,528571; 0; 0,528571; 1,057143; 2,642857 | 0,242857 | 0,264286 |
| simetris 8 bit | 2,4/127 = 0,0188976 | 0 | −69, −24, 4, 20, 48, 127 | −1,303937; −0,453543; 0,075591; 0,377953; 0,907087; 2,4 | 0,005591 | 0,009449 |
| simetris 4 bit | 2,4/7 = 0,342857 | 0 | −4, −1, 0, 1, 3, 7 | −1,371429; −0,342857; 0; 0,342857; 1,028571; 2,4 | 0,118571 | 0,171429 |
| simetris 3 bit | 2,4/3 = 0,8 | 0 | −2, −1, 0, 0, 1, 3 | −1,6; −0,8; 0; 0; 0,8; 2,4 | 0,38 | 0,4 |

Hitung tangan untuk baris asimetris 4 bit: s = (2,40 − (−1,30))/15 = 0,246667; z = round(1,30/0,246667) = round(5,27) = 5; untuk 0,91: 0,91/s = 3,689 → 4, ditambah z → 9; \(\hat x\) = 0,246667 × (9 − 5) = 0,986667; galat 0,076667 ≤ 0,123333. Perhatikan 0,07 menjadi 0 persis pada 4 bit: nilai kecil "hilang" ke titik nol.

**Per tensor, per kanal, per blok.** Skala bisa dihitung untuk seluruh tensor, per baris keluaran ("per kanal", sumbu 0 pada layout PyTorch `(out, in)`), atau per blok berurutan (32 bobot pada Q4_0/Q8_0, 64 pada NF4 QLoRA, 256 pada super-blok k-quant). Biaya: satu skala fp16 per blok 32 = 16/32 = 0,5 bpw tambahan; per kanal pada matriks 4096 × 4096 hanya 16/4096 ≈ 0,004 bpw.

Contoh wajib per tensor vs per kanal (4 bit simetris), W = [[0,02; −0,05; 0,03; 0,01], [1,2; −0,4; 0,8; −2,0]]:
- per tensor: s = 2,0/7 = 0,285714 → baris 1 q = (0, 0, 0, 0), \(\hat W\) = 0 semua (galat relatif 100%); baris 2 q = (4, −1, 3, −7) → (1,142857; −0,285714; 0,857143; −2,0) (galat 5,6%).
- per kanal: s = (0,0071429; 0,285714) → baris 1 q = (3, −7, 4, 1) → (0,021429; −0,05; 0,028571; 0,007143) (galat 5,6%), baris 2 sama seperti di atas.

**Miskonsepsi.** "Galat pembulatan selalu kecil." Galat ≤ s/2, dan s ditentukan oleh nilai terbesar di grup itu. Satu outlier membesarkan s untuk semua anggota grup; itulah alasan granularitas halus dan penanganan outlier (LLM.int8(), AWQ, SmoothQuant).

### 2.3 Kuantisasi pasca-training dan data kalibrasi (`s-ptq`, bagian 2)

**Intuisi.** Post-training quantization (PTQ) mengkuantisasi model yang sudah jadi tanpa melatih ulang. Versi paling sederhana, round-to-nearest (RTN), hanya memakai bobot. Metode yang lebih baik memakai **data kalibrasi**: beberapa ratus sampai ribuan contoh teks yang dilewatkan ke model untuk melihat aktivasi nyata, karena yang penting adalah galat **keluaran layer**, bukan galat bobot.

**Objektif per layer.** Untuk layer linear dengan masukan kalibrasi X, cari \(\hat W\) di kisi yang meminimalkan \(\lVert WX - \hat W X\rVert^2\). Bila semua kolom masukan sama besar, ini setara meminimalkan galat bobot; bila tidak, kolom yang dikalikan aktivasi besar lebih penting.

- **GPTQ** (Frantar dkk., v1 31 Okt 2022, ICLR 2023): "one-shot weight quantization method based on approximate second-order information"; mengkuantisasi kolom demi kolom dan mengompensasi galat kolom yang sudah dibulatkan ke kolom yang belum, memakai informasi orde kedua dari data kalibrasi. Klaim abstrak: model 175 miliar parameter dalam ±4 jam GPU, turun ke 3–4 bit per bobot "with negligible accuracy degradation". Kartu `GPTQConfig` di transformers 5.27.1: `bits`, `dataset`, `group_size=128`, `damp_percent=0.1`, `desc_act=False`, `sym=True`.
- **AWQ** (Lin dkk., v1 1 Jun 2023, MLSys 2024 Best Paper): "not all weights in an LLM are equally important. Protecting only 1% salient weights can greatly reduce quantization error"; kanal penting dipilih dari **distribusi aktivasi, bukan bobot**, lalu diskalakan naik sebelum kuantisasi (transformasi ekuivalen, tanpa backprop). `AwqConfig(bits=4, group_size=128, zero_point=True, …)`.
- **SmoothQuant** (Xiao dkk., v1 18 Nov 2022): memindahkan kesulitan kuantisasi dari aktivasi ke bobot agar W8A8 (bobot dan aktivasi 8 bit) layak.
- **Importance matrix llama.cpp** (PR #4861): `llama-imatrix` menjalankan model pada teks kalibrasi (`-f calibration-data.txt`) dan menyimpan statistik aktivasi per tensor (format GGUF sejak PR #9400); `llama-quantize --imatrix` memakainya untuk membobot galat saat memilih skala. README `llama-imatrix` (opsi `--process-output`, default `false`): data untuk `output.weight` dan `token_embd.weight` (yang terakhir hanya bila embedding diikat ke output) tidak dikumpulkan secara default karena "Typically, it is better not to utilize the importance matrix when quantizing these tensors".

**Dampak nyata data kalibrasi (sumber primer, Llama 3 8B, tabel llama.cpp).** `q4_K_M`: KLD 0,031273 tanpa imatrix vs 0,028152 dengan imatrix Wikitext 10 juta token; `q2_K`: 0,445 vs 0,332; `q3_K_M`: 0,102 vs 0,084. README menambahkan: "There seems to be no consistent improvement from using more Wikitext tokens for the importance matrix" (q2_K dengan imatrix 1k sampai 10m token: KLD 0,331–0,337).

**Miskonsepsi.** "Data kalibrasi = data training." Data kalibrasi hanya dipakai untuk mengukur statistik; tidak ada bobot yang dilatih. Tetapi isinya tetap berpengaruh: kalibrasi dengan teks Inggris lalu memakai model untuk Bahasa Indonesia bisa merugikan (aturan praktis; ukur sendiri). Jangan juga mengkalibrasi dengan teks yang nanti dipakai untuk evaluasi.

### 2.4 Quantization-aware training dan straight-through estimator (`s-qat`)

**Intuisi.** PTQ membulatkan setelah training selesai; model tidak pernah "tahu" akan dibulatkan. QAT menyimulasikan pembulatan selama training sehingga bobot belajar duduk di posisi yang tetap baik setelah dibulatkan.

**Fake quantization.** Saat forward, bobot (dan kadang aktivasi) diganti \(\hat w = Q(w)\); bobot laten w tetap disimpan presisi tinggi. Masalahnya: round punya turunan nol hampir di mana-mana, sehingga gradien tidak mengalir. **Straight-through estimator** (STE; Bengio, Léonard & Courville 2013, arXiv 1308.3432) berpura-pura turunannya 1:

$$\frac{\partial L}{\partial w} \approx \frac{\partial L}{\partial \hat w}\cdot \mathbb{1}[\,w \text{ di dalam rentang}\,]$$

Di PyTorch triknya satu baris: `w + (Q(w) - w).detach()`. Diuji (§4.3): dengan STE gradien = x untuk tiap baris; tanpa STE gradien nol semua.

**Kapan dipakai (fakta 2025–2026).** Google merilis checkpoint QAT resmi Gemma 4 di Hugging Face (daftar API 24 Des 2026): antara lain `google/gemma-4-E2B-it-qat-q4_0-gguf`, `google/gemma-4-31B-it-qat-q4_0-gguf`, `google/gemma-4-12B-it-qat-w4a16-ct`, `google/gemma-4-E4B-it-qat-mobile-transformers`; Gemma 3 juga punya seri QAT (`google/gemma-3-27b-it-qat-q4_0-gguf` dan lainnya). Kimi K3 dirilis MXFP4 untuk bobot expert dengan QAT (R20, kartu model). BitNet b1.58 adalah QAT paling ekstrem: dilatih dari nol dengan bobot ternary (§2.8). Kode training QAT di modul ini `[tidak dijalankan]`; cukup ditunjukkan sebagai potongan.

**Miskonsepsi.** "QAT selalu lebih baik, jadi PTQ tidak berguna." QAT butuh pipeline training dan compute; PTQ dengan kalibrasi (GPTQ, AWQ, imatrix) sudah memadai pada 8 bit dan sering pada 4–5 bit untuk model besar (tabel KLD §5.3). QAT paling berharga di bit sangat rendah atau untuk model kecil.

### 2.5 Format rilis vendor dan presisi per jenis modul (`s-format-rilis`)

Fakta dari config, header safetensors, dan kartu model (dibedah R20; daftar QAT Gemma dibaca ulang R38 dari API Hugging Face 24 Des 2026):

| model (rilis) | format bobot rilis | per jenis modul | sumber |
|---|---|---|---|
| gpt-oss-20b/120b (Agu 2025) | MXFP4 untuk expert MoE | `modules_to_not_convert`: self_attn, router, embed_tokens, lm_head tetap BF16 | config.json (R20) |
| DeepSeek-V3 (Des 2024) | FP8 E4M3 blok 128×128 + skala | — | arXiv 2412.19437, config |
| DeepSeek-V4-Flash/Pro (Apr 2026) | "FP4 + FP8 Mixed" | expert routed FP4, sisanya FP8 (`expert_dtype: fp4`) | README + header (R20) |
| Kimi K3 (Jun 2026) | MXFP4 hasil QAT | seluruh U8 API = expert routed (cocok persis dengan rumus) | kartu + API (R20) |
| GLM-5.4 | `mxfp8` | `modules_to_not_convert` ada | config (S2, R20) |
| Mistral Large 4 | consolidated + repo NVFP4 terpisah | — | kartu (R20) |
| Gemma 4 (Mar 2026–) | BF16 + seri QAT resmi | varian `q4_0-gguf`, `w4a16-ct` (compressed-tensors), `mobile-ct`, `mobile-transformers` | API HF (R38) |
| Qwen4, Qwen3.5 | BF16 | — | API HF (R20) |

**Mengapa per jenis modul.** Pada MoE, expert adalah hampir seluruh parameter (gpt-oss-20b: blok FP4 19.110.297.600 nilai dari 20,9 miliar logis), sedangkan attention, router, dan embedding kecil tetapi peka. Menurunkan expert ke 4 bit memberi hampir semua penghematan memori; menjaga bagian kecil tetap BF16 hampir tidak menambah ukuran. Pengukuran sensitivitas pada model 260K (§7.3) mendukung pola ini: kepekaan tensor berbeda sampai ±50×.

**Mesin yang membaca format (fakta S3/R20 + R38).** GGUF → llama.cpp (dan turunannya: Ollama, LM Studio), juga `transformers` lewat `GgufConfig`; MXFP4/NVFP4/FP8/compressed-tensors → vLLM, SGLang, TensorRT-LLM (rinci M39); safetensors BF16 → semua. vLLM dan SGLang tidak punya wheel Windows (FACTS §2). Netron membuka GGUF secara eksperimental (FACTS §2).

### 2.6 GGUF: isi berkas, tipe, importance matrix, target bpw (`s-gguf`)

**Anatomi (spesifikasi `ggml/docs/gguf.md`, dibaca 24 Des 2026).**
1. Header: `magic` = byte `0x47 0x47 0x55 0x46` ("GGUF"); `version` uint32 = 3; `tensor_count` uint64; `metadata_kv_count` uint64.
2. Metadata: pasangan kunci–nilai; kunci ASCII `lower_snake_case` berhierarki titik; 13 tipe nilai (uint8 … float64, bool, string berawalan panjang uint64, array bertipe). Wajib: `general.architecture`; `general.quantization_version` bila ada tensor terkuantisasi; `general.alignment` (bila tidak ada, anggap 32). Tokenizer juga disimpan di metadata (`tokenizer.ggml.*`).
3. Info tensor: nama (≤ 64 byte), jumlah dimensi, dimensi, `ggml_type`, offset relatif terhadap awal data (kelipatan alignment).
4. Padding ke kelipatan alignment, lalu data tensor.

Jebakan: dimensi ditulis dari yang **terdalam**. Embedding stories260K berbentuk `(512, 64)` di PyTorch tetapi `[64, 512]` di GGUF (§4.4). Spesifikasi menyebut `include/ggml.h` sebagai acuan otoritatif tipe; daftar di dokumen spesifikasi belum memuat `PTQ1_0`.

**Keluarga tipe (`ggml-common.h`, master 24 Des 2026).**
- *Legacy* (blok 32): Q4_0 (skala fp16 + 16 byte nibble = 18 byte, 4,5 bpw), Q4_1 (+ min, 5,0), Q5_0 (5,5), Q5_1 (6,0), Q8_0 (2 + 32 byte = 34, 8,5).
- *k-quant* (super-blok `QK_K` = 256, sub-blok dengan skala terkuantisasi): Q2_K 84 byte (2,625 bpw; komentar kode "Effectively 2.625 bits per weight"), Q3_K 110 (3,4375), Q4_K 144 (4,5), Q5_K 176 (5,5), Q6_K 210 (6,5625).
- *i-quant*: IQ4_NL (blok 32, tabel non-linear 16 nilai −127, −104, −83, −65, −49, −35, −22, −10, 1, 13, 25, 38, 53, 69, 89, 113, 4,5 bpw), IQ4_XS (136 byte per 256, 4,25), IQ3/IQ2/IQ1 berbasis kisi kode.
- *ternary*: TQ1_0 (54 byte per 256 = 1,6875), TQ2_0 (66 byte per 256 = 2,0625), PTQ1_0 (28 byte per 128 = 1,75).
- *float 4/8 bit*: MXFP4 (1 byte skala E8M0 + 16 byte per 32 = 4,25), NVFP4 (4 skala UE4M3 + 32 byte per 64 = 4,5), F8_E4M3.
- Baru: Q1_0 (blok 128, 18 byte = 1,125 bpw) dan Q2_0 (blok 64, 18 byte = 2,25 bpw).

**Akhiran `_S`, `_M`, `_L` = campuran.** `llama-quantize` secara default memakai "k-quant mixtures": sebagian tensor diberi tipe lebih tinggi; `--pure` mematikannya. Contoh resmi README menaikkan `attn_v` dan `ffn_down` ke q5_k dan `output` ke q5_k. Akibatnya bpw berkas ≠ bpw tipe dasar (Q4_K_M 4,8944; Q3_K_M 3,9960; Q2_K 3,1593 pada Llama 3.1 8B). Bila panjang baris tensor bukan kelipatan blok, kuantizer memakai tipe cadangan (README PTQ1_0: jatuh ke Q4_0 bila habis dibagi 32, ke F16 bila tidak). Model 260K: dim 64 dan hidden 172 tidak habis dibagi 256, jadi **tidak satu pun** tensornya bisa k-quant; `ffn_down` (baris 172) bahkan tidak habis dibagi 32.

**Importance matrix dan pemilihan campuran otomatis.** `llama-imatrix -m model.gguf -f teks.txt -o imatrix.gguf`, lalu `llama-quantize --imatrix imatrix.gguf in.gguf out.gguf q4_k_m`. Sejak PR #15550 (di-merge 23 Nov 2026): `--target-bpw` atau `--target-size` memilih tipe per tensor agar mencapai target dengan galat terendah; `--target-scoring auto|estimated|measured`, dengan `measured` memakai "degrade-one delta-KL" yang disimpan `llama-imatrix --dkl-probe` ("mean Kullback-Leibler (KL) divergence from the unmodified model's output when one tensor alone is quantized to `q2_K`, or to `q4_0` if its row length is not a multiple of 256"). `--state-file` menyimpan skor agar bisa dilanjutkan.

**Penamaan berkas (konvensi spesifikasi).** `[<Sidecar>]<BaseName><SizeLabel><FineTune><Version><Encoding><Type><Shard>.gguf`, contoh resmi `Grok-100B-v1.0-Q4_0-00003-of-00009.gguf`, sidecar `mmproj-` (encoder multimodal) dan `mtp-` (kepala multi-token prediction).

### 2.7 Float 8-bit dan 4-bit berblok; kuantisasi 4-bit berbasis kuantil (`s-float-4bit`)

**Mengapa float, bukan int, pada 4 bit.** Bobot menumpuk di dekat nol (§7.2: 81–85% di |w| < 0,25·absmax). Kisi int seragam membagi rentang sama rata, sehingga banyak level dipakai untuk ekor yang jarang. Kisi E2M1 dan NF4 rapat di tengah.

**MXFP4 (Microscaling).** Blok 32 elemen E2M1 + satu skala E8M0 bersama (8 bit eksponen, tanpa mantisa, sehingga skala selalu pangkat dua). Biaya 4 + 8/32 = 4,25 bpw. Acuan: spesifikasi OCP Microscaling Formats v1.0 (dirujuk di `ggml-common.h`). Dipakai gpt-oss, Kimi K3, expert DeepSeek-V4 (R20).

**NVFP4.** Elemen E2M1 dengan skala FP8 (UE4M3) per 16 elemen; di ggml satu blok 64 = 4 skala + 32 byte = 4,5 bpw. Skala FP8 tidak terbatas pada pangkat dua, jadi lebih teliti daripada E8M0 dengan biaya sedikit lebih besar. NVIDIA melatih model 12B dengan 10T token dalam NVFP4 (abstrak arXiv 2509.25149, dibuka ulang 24 Des 2026); angka MMLU-pro 62,58% vs 62,62% baseline FP8 berasal dari R16 dan tidak terbaca ulang saat verifikasi (§15).

**FP8 berblok.** E4M3 dengan skala per blok 128×128 untuk bobot dan per ubin 1×128 untuk aktivasi (DeepSeek-V3, galat loss relatif < 0,25%; R16). Untuk inferensi, FP8 E4M3 berskala adalah "8 bit tanpa repot" pada GPU yang mendukungnya.

**NF4: kuantil distribusi normal.** QLoRA (Dettmers dkk. 2023) memilih 16 nilai dari kuantil normal standar yang dinormalisasi ke [−1, 1]: −1; −0,6962; −0,5251; −0,3949; −0,2844; −0,1848; −0,0911; 0; 0,0796; 0,1609; 0,2461; 0,3379; 0,4407; 0,5626; 0,7230; 1 (sidecar R23). Skala absmax per blok 64 + double quantization (0,5 → 0,127 bit/parameter, total ±4,127 bpw). Rincian QLoRA milik M23; di sini NF4 hanya sebagai kisi.

**Hasil pengukuran kisi pada bobot 260K** (galat relatif ‖W − Ŵ‖/‖W‖, rata-rata per tensor; kisi 4 bit; [dijalankan]):

| kelompok | kurtosis | int4 (per tensor) | NF4 (per tensor) | FP4 (per tensor) | int4 (blok 64) | NF4 (blok 64) | FP4 (blok 64) |
|---|---|---|---|---|---|---|---|
| embedding | 3,48 | 0,177 | 0,118 | 0,117 | 0,108 | 0,098 | 0,111 |
| layer 0 | 10,10 | 0,250 | 0,159 | 0,158 | 0,107 | 0,094 | 0,106 |
| layer 1 | 12,47 | 0,220 | 0,142 | 0,145 | 0,107 | 0,092 | 0,107 |
| layer 2 | 7,58 | 0,220 | 0,143 | 0,143 | 0,109 | 0,092 | 0,105 |
| layer 3 | 8,58 | 0,225 | 0,146 | 0,148 | 0,108 | 0,092 | 0,105 |
| layer 4 | 4,96 | 0,232 | 0,149 | 0,150 | 0,109 | 0,093 | 0,107 |

Bacaan: (1) dengan skala per tensor, kisi rapat di tengah memangkas galat ±35%; (2) skala per blok sendiri sudah menolong banyak, dan di sana NF4 tetap terbaik; (3) kisi "kuantil empiris" (16 kuantil titik tengah dari bobot tensor itu) justru buruk (0,22–0,24 per tensor) karena ekor menjadi kasar dan absmax tidak terwakili. Pelajaran: kisi berbasis kuantil bagus bila dirancang dengan benar (NF4 memasukkan ±1 dan 0), tetapi "kuantil" tidak otomatis berarti galat kuadrat minimum.

### 2.8 Model ternary: 1,58 bit (`s-ternary`)

**Bit per bobot.** Tiga kemungkinan nilai {−1, 0, +1} membawa informasi \(\log_2 3\) bit. Penurunan: n bobot ternary punya \(3^n\) kombinasi; bit yang dibutuhkan \(\log_2 3^n = n\log_2 3\), jadi per bobot \(\log_2 3 = \ln 3/\ln 2 = 1{,}0986/0{,}6931 = 1{,}58496\). Praktik penyimpanan: 5 trit per byte karena \(3^5 = 243 \le 256\) → 8/5 = 1,6 bit per bobot; TQ1_0 menambah skala fp16 per 256 bobot → 1,6875 bpw; PTQ1_0 skala per 128 → 1,75 bpw (README: "five trits per byte, two tail bytes at four trits per byte, then an fp16 scale"). TQ2_0 memakai 2 bit per bobot (lebih cepat didekode) → 2,0625 bpw.

**BitNet b1.58 (Ma dkk., 27 Feb 2024).** "every single parameter (or weight) of the LLM is ternary {−1, 0, 1}". Kuantisasi absmean per matriks:

$$\tilde W = \mathrm{RoundClip}\Big(\frac{W}{\gamma + \epsilon}, -1, 1\Big),\quad \gamma = \frac{1}{nm}\sum_{ij}|W_{ij}|$$

Contoh (dihitung): w = (0,31; −0,02; −0,47; 0,08; 0,15; −0,26) → γ = 0,215 → q = (1, 0, −1, 0, 1, −1) → \(\hat w\) = (0,215; 0; −0,215; 0; 0,215; −0,215).

**Matmul tanpa perkalian.** \(y_j = \gamma\big(\sum_{i: q_{ji}=+1} x_i - \sum_{i: q_{ji}=-1} x_i\big)\): hanya penjumlahan dan pengurangan, satu perkalian skala di akhir.

**Angka resmi (Tabel 1 paper, model dilatih dari nol dengan data dan token sama):** 700M: PPL 12,33 (LLaMA) vs 12,87 (BitNet b1.58); 1,3B: 11,25 vs 11,29; 3B: 10,04 vs 9,91, memori 7,89 GB vs 2,22 GB (3,55×), latensi 5,07 vs 1,87 ms; BitNet b1.58 3,9B: PPL 9,62. **BitNet b1.58 2B4T** (arXiv 2504.12285, v1 16 Apr 2025; rilis README 14 Apr 2025): "first open-source, native 1-bit LLM at the 2-billion parameter scale", 4T token, MIT. API Hugging Face: BF16 328.775.680 + U8 521.011.200 elemen; dengan anggapan 4 bobot ternary per byte, total logis 2.412.820.480 ≈ "2.4B parameters" di README `microsoft/BitNet`. Inferensi CPU resmi: `bitnet.cpp` (tipe `i2_s`, `tl1`).

**Mengapa harus dilatih sejak awal.** Bobot model biasa tidak "dirancang" untuk tiga nilai; membulatkan paksa membuang terlalu banyak informasi. Bukti kita: ternary absmean pasca-training pada model 260K memberi PPL 172 (per kanal) sampai 391 (per tensor) dari 3,745, teks greedy berulang "time time time …". README llama.cpp: "Quantizing arbitrary high-precision weights to ternary generally loses accuracy; measure model quality before deployment." Jalan tengah yang ada: melatih lanjut model biasa menuju ternary dengan banyak token (contoh repo `HF1BitLLM/Llama3-8B-1.58-100B-tokens`, didukung bitnet.cpp; namanya menyebut 100B token).

### 2.9 Distilasi pengetahuan (`s-distilasi`)

**Intuisi.** Guru (model besar) memberi murid (model kecil) bukan hanya jawaban benar, tetapi seluruh distribusi keyakinannya. Bila guru berkata "gambar ini 90% angka 3, 9% angka 8, 1% angka 7", murid belajar bahwa 3 mirip 8. Label keras hanya berkata "3".

**Definisi (Hinton, Vinyals & Dean, 9 Mar 2015).** Softmax bersuhu: \(p_i^{(T)} = \exp(z_i/T)/\sum_j \exp(z_j/T)\). T > 1 melembutkan distribusi. Loss distilasi:

$$\mathcal L_{\text{KD}} = T^2\,\mathrm{KL}\big(p^{(T)}_{\text{guru}} \,\Vert\, p^{(T)}_{\text{murid}}\big) = T^2 \sum_i p^{(T)}_{g,i}\,\log\frac{p^{(T)}_{g,i}}{p^{(T)}_{m,i}}$$

sering digabung \(\alpha\,\mathcal L_{\text{KD}} + (1-\alpha)\,\mathrm{CE}(y, p^{(1)}_{\text{murid}})\).

**Penurunan gradien dan faktor T².** Karena \(\mathrm{KL} = \sum_i p_{g,i}\log p_{g,i} - \sum_i p_{g,i}\log p_{m,i}\) dan \(\partial \log p_{m,i}/\partial z_{m,k} = (\delta_{ik} - p_{m,k})/T\), maka \(\partial\,\mathrm{KL}/\partial z_{m,k} = (p^{(T)}_{m,k} - p^{(T)}_{g,k})/T\). Untuk T besar, \(p^{(T)}\) mendekati seragam dan selisihnya sendiri berskala 1/T, sehingga gradien berskala 1/T². Hinton dkk.: "Since the magnitudes of the gradients produced by the soft targets scale as 1/T² it is important to multiply them by T² when using both hard and soft targets." Dengan faktor T²: \(\partial \mathcal L_{\text{KD}}/\partial z_{m,k} = T\,(p^{(T)}_{m,k} - p^{(T)}_{g,k})\). Paper juga menunjukkan limit suhu tinggi: \(\partial C/\partial z_i \approx (z_i - v_i)/(NT^2)\), yaitu distilasi setara mencocokkan logit yang dirata-nolkan.

**Contoh angka wajib (dihitung).** \(z_g\) = (4; 2,5; 0,5; −1), \(z_m\) = (3; 1; 1; 0), label benar kelas 0.

| T | \(p_g^{(T)}\) | \(p_m^{(T)}\) | KL | T²·KL | gradien \(T(p_m - p_g)\) |
|---|---|---|---|---|---|
| 1 | 0,7936; 0,1771; 0,0240; 0,0053 | 0,7573; 0,1025; 0,1025; 0,0377 | 0,08871 | 0,08871 | −0,0363; −0,0746; 0,0785; 0,0324 |
| 2 | 0,5786; 0,2733; 0,1006; 0,0475 | 0,5105; 0,1878; 0,1878; 0,1139 | 0,07070 | 0,28282 | −0,1363; −0,1710; 0,1745; 0,1328 |
| 4 | 0,4183; 0,2875; 0,1744; 0,1198 | 0,3724; 0,2259; 0,2259; 0,1759 | 0,02690 | 0,43036 | −0,1837; −0,2465; 0,2060; 0,2242 |

CE label keras pada T = 1: −ln 0,757313 = 0,27798. Perhatikan: label keras hanya menilai kelas 0; soft label juga "berkata" bahwa kelas 1 jauh lebih mungkin daripada kelas 3, informasi yang hilang di label keras.

**Bukti klasik.** MNIST (paper): guru besar 67 galat uji; murid 2 × 800 unit tanpa regularisasi 146 galat; murid yang sama dengan tugas tambahan mencocokkan soft target guru pada suhu 20: 74 galat.

**Distilasi pada LLM.** (1) *Tingkat token*: KL per posisi antara distribusi token berikutnya guru dan murid; butuh logit guru (mustahil lewat API frontier yang menyembunyikan logprobs, FACTS §4). (2) *Tingkat sekuens*: murid di-SFT pada teks yang dihasilkan guru; inilah "distilasi" yang paling sering dilakukan, termasuk model R1-Distill (R25) dan dataset instruksi sintetis (M22). (3) *On-policy*: murid menghasilkan jawabannya sendiri, guru menilai per token; GKD (Agarwal dkk., v1 23 Jun 2023, ICLR 2024) dan MiniLLM (Gu dkk., v1 14 Jun 2023, ICLR 2024) yang meminimalkan reverse KL; DeepSeek-V4 menggabungkan spesialis RL dengan on-policy distillation (R24). (4) *Pruning + distilasi*: Minitron (Muralidharan dkk., v1 19 Jul 2024) memangkas Nemotron-4 15B menjadi 8B dan 4B lalu melatih ulang dengan distilasi memakai "<3%" data asli dan, menurut abstrak, sampai 40× lebih sedikit token training per model turunan dibanding melatih dari nol. `trl` 1.20.0 menyediakan `DistillationTrainer` (FACTS §2; rincian trainer milik M24).

**Distilasi reasoning dan anti-distilasi (dinyatakan resmi).**
- gpt-oss: "large-scale distillation and reinforcement learning" (arXiv 2508.10925; R25).
- Anthropic, 23 Feb 2026 ("Detecting and preventing distillation attacks"): kampanye DeepSeek, Moonshot, dan MiniMax menghasilkan "over 16 million exchanges with Claude through approximately 24,000 fraudulent accounts"; satu jaringan proxy mengelola >20.000 akun; salah satu teknik meminta Claude menuliskan penalaran internal di balik jawaban "effectively generating chain-of-thought training data at scale". Anthropic juga menyatakan "Distillation is a widely used and legitimate training method"; yang dipersoalkan adalah distilasi ilegal yang melanggar ketentuan layanan. Pertahanan: classifier dan "behavioral fingerprinting", deteksi elisitasi chain-of-thought, berbagi indikator.
- Anthropic, 12 Okt 2026 ("Strengthening our defenses against distillation attacks"): "reduced the amount of data harvested by distillers by around 90 to 99%"; model yang dilatih pada transkrip dengan reasoning diringkas mencapai 71,8% SWE-bench Verified vs 80,4% dengan reasoning penuh; *preserved thinking* mencegah akun API baru (dibuat sejak 31 Agu 2026) menyunting konteks Claude sebelumnya; classifier dengan false positive rate < 0,1%; token reasoning yang terekstrak turun 10–100×.
- Google GTIG, 13 Feb 2026 (tanggal tertera di halaman blog): "model extraction attempts or 'distillation attacks,' a method of intellectual property theft that violates Google's terms of service"; laporan menyebut distilasi juga punya kegunaan sah dan Google Cloud menawarkannya sebagai layanan.
- OpenAI: ketentuan penggunaan melarang "Use Output to develop models that compete with OpenAI"; reasoning item dibuang saat pindah keluarga model dan sebagainya sebagai "safeguards against distillation" (FACTS §4). Memo OpenAI ke House Select Committee on China (12 Feb 2026) yang menuduh DeepSeek melakukan distilasi hanya dilaporkan media (Bloomberg, Reuters); dokumennya tidak saya buka → tulis sebagai "dilaporkan media".

**Miskonsepsi.** "Distilasi sama dengan menyalin bobot." Murid bisa berarsitektur dan berukuran berbeda; yang ditransfer hanyalah perilaku keluaran (logit, distribusi, atau teks). Tidak ada bobot guru yang berpindah. Karena itu pula distilasi lewat API mungkin dilakukan tanpa akses bobot, dan karena itu vendor menjaganya lewat ketentuan layanan dan deteksi.

### 2.10 Model kecil yang layak (`s-model-kecil`)

**Definisi kerja.** Small language model (SLM) tidak punya ambang resmi. Aturan praktis kursus: model yang muat dan berjalan wajar di satu perangkat konsumen (laptop, ponsel), kira-kira ratusan juta sampai beberapa miliar parameter.

**Cara membuatnya.** (1) Dilatih dari nol dengan token jauh melampaui rasio Chinchilla ±20 token per parameter (R01: sejak 2023 model dilatih melewati rasio itu karena inferensi model kecil murah); (2) distilasi dari model besar (§2.9); (3) pruning lebar/kedalaman + distilasi (Minitron); (4) kuantisasi untuk penyimpanan (modul ini). "Model kecil hanyalah model besar yang dikecilkan" keliru: kebanyakan SLM dilatih tersendiri, dan kompresi pasca-training saja tidak memberi kemampuan baru.

**Contoh bersumber (API/config Hugging Face, lihat sidecar `memori_preset`).** SmolLM2-135M 134.515.008 parameter (Apache-2.0); Qwen3-0.6B 596.049.920 unik; BitNet b1.58 2B4T ±2,41 miliar logis (MIT); SmolLM3-3B 3.075.098.624; Phi-4-mini-instruct 3.836.021.760 (MIT); `google/gemma-4-E2B-it` 5.123.178.051 elemen tersimpan BF16 (termasuk encoder multimodal; dibuat 2 Mar 2026, Apache-2.0).

**Kapan cukup, kapan tidak (bukti dari mesin kursus).** Pengukuran CPU R30 pada MMLU zero-shot 300 soal: Qwen2.5-0.5B base akurasi 0,46, SmolLM2-135M base 0,2433 (hampir sama dengan tebakan acak 0,25 untuk empat pilihan), SmolLM2-135M-Instruct 0,2667 dan memilih "A" pada 299/300 soal (FACTS-RISET). Pada sentimen 48 ulasan Indonesia, Qwen2.5-0.5B benar 42–48 tergantung format prompt (R27). Aturan praktis: SLM cukup untuk tugas sempit dan terukur (klasifikasi, ekstraksi, routing, autocomplete, privasi di perangkat), apalagi setelah fine-tuning (M23); tidak cukup untuk pengetahuan luas, reasoning panjang, dan agent berlangkah banyak. Selalu ukur pada tugasmu (M40).

### 2.11 Mengukur dampak kompresi (`s-mengukur-dampak`)

**Tiga ukuran.** (1) **Perplexity** \(\exp(-\frac1N\sum\log p(x_t\mid x_{<t}))\) pada teks yang sama (definisi milik M03/M40). (2) **KL terhadap model asli**: \(\frac1N\sum_t \mathrm{KL}(P_{\text{asli}}(\cdot\mid x_{<t})\,\Vert\,P_{\text{kuant}}(\cdot\mid x_{<t}))\) — nol hanya bila distribusi identik, peka terhadap perubahan yang tidak terlihat di PPL. (3) **Kesepakatan top-1** ("Same top p" di llama.cpp) dan uji tugas (M40).

**Mengapa KL lebih jujur daripada PPL.** PPL hanya melihat probabilitas token yang benar; kuantisasi bisa menaikkan sebagian dan menurunkan sebagian sehingga rata-rata nyaris sama. Contoh kita: 8 bit per tensor (semua matriks) PPL 3,759 vs 3,745 (+0,4%), tetapi argmax berubah pada 3,2% posisi dan KL 0,0033. llama.cpp membandingkan Llama 3 8B BF16 vs FP16 saja: PPL rasio 1,000404 dan "Same top p" 99,739%.

**Tabel acuan Llama 3 8B (llama.cpp "LLaMA 3 8b Scoreboard", revisi f364eb6f, CUDA, RTX 4090; teks Wikitext-2).** PPL FP16 6,2332; q8_0 6,2343 (KLD 0,0014); q6_K 6,2534 (0,0055); q5_K_M 6,2886 (0,0108); q4_K_M 6,4071 (0,0313; dengan imatrix 6,3829 dan 0,0282); q4_0 6,7001 (0,0719); q3_K_M 6,8885 (0,1019); q2_K 9,7516 (0,4451); iq2_XXS (imatrix WT 10m) 14,09 (0,812); iq1_S (imatrix WT 1m) 58,10 (2,211; dengan imatrix WT 10m justru 60,69).

**Jebakan perbandingan.** (a) PPL berbeda tokenizer tidak bisa dibandingkan (per token ≠ per kata); (b) panjang konteks dan teks evaluasi harus sama; (c) imatrix dan evaluasi dari sumber yang sama (Wikitext di tabel llama.cpp) bisa memperbaiki angka secara tidak adil — catat; (d) "tanpa kehilangan mutu" biasanya berarti selisih dalam galat ukur pada **satu** benchmark tertentu; (e) kecepatan bergantung kernel dan hardware: pada tabel README (Llama 3.1 8B), text generation F16 29,17 t/s, Q8_0 50,93, Q4_K_M 71,93, sedangkan prompt processing hampir sama (858–923 t/s) — decoding dibatasi bandwidth memori sehingga berkas lebih kecil lebih cepat, prefill dibatasi komputasi (hardware tabel tidak tercantum di potongan yang dibaca; bandingkan relatif saja); (f) kuantisasi KV cache adalah sumbu lain (M17, M39).

## 3. Detail arsitektur & layer

Modul ini tidak memperkenalkan arsitektur baru. Yang setara adalah (a) peta tensor model 260K dari sudut kuantisasi dan (b) tata letak byte format berblok.

### 3.1 Tensor stories260K dari sudut kuantisasi

Konfigurasi (FACTS): dim 64, hidden 172, 5 layer, 8 head, 4 KV head (head_dim 8), vocab 512, classifier berbagi bobot dengan embedding; 260.032 parameter terlatih. Nama GGUF mengikuti konvensi arsitektur `llama` (dipakai di berkas yang kita tulis, §4.4). Kepekaan = KL bila tensor itu **sendirian** dikuantisasi 4 bit simetris per tensor (12 cerita, 2.365 token), dari sidecar `sensitivitas_260k`.

| tensor (llama2.c) | nama GGUF | shape PyTorch (out, in) | parameter | baris habis dibagi 32 / 256? | KL 4 bit per tensor (rentang 5 layer) |
|---|---|---|---|---|---|
| `tok_embeddings` (= classifier) | `token_embd.weight` | (512, 64) | 32.768 | ya / tidak | 0,1916 |
| `attention_norm` | `blk.N.attn_norm.weight` | (64,) | 64 × 5 | — (tidak dikuantisasi) | — |
| `wq` | `blk.N.attn_q.weight` | (64, 64) | 4.096 × 5 | ya / tidak | 0,0129–0,0305 |
| `wk` | `blk.N.attn_k.weight` | (32, 64) | 2.048 × 5 | ya / tidak | 0,0422–0,2050 |
| `wv` | `blk.N.attn_v.weight` | (32, 64) | 2.048 × 5 | ya / tidak | 0,0048–0,0156 |
| `wo` | `blk.N.attn_output.weight` | (64, 64) | 4.096 × 5 | ya / tidak | 0,0042–0,0125 |
| `ffn_norm` | `blk.N.ffn_norm.weight` | (64,) | 64 × 5 | — | — |
| `w1` (gate) | `blk.N.ffn_gate.weight` | (172, 64) | 11.008 × 5 | ya / tidak | 0,0146–0,0389 |
| `w2` (down) | `blk.N.ffn_down.weight` | (64, 172) | 11.008 × 5 | **tidak** / tidak | 0,0221–0,0492 |
| `w3` (up) | `blk.N.ffn_up.weight` | (172, 64) | 11.008 × 5 | ya / tidak | 0,0157–0,0417 |
| `norm` | `output_norm.weight` | (64,) | 64 | — | — |

Total 2D yang dikuantisasi lab: 32.768 + 5 × (4.096 + 2.048 + 2.048 + 4.096 + 3 × 11.008) = 32.768 + 5 × 45.312 = 259.328 bobot; norm (704 angka) tetap fp32. "Baris" mengikuti ggml: blok diambil sepanjang dimensi masukan (`ne0`, kolom matriks PyTorch). `w2` punya baris 172 = 5 × 32 + 12, jadi tidak bisa Q8_0/Q4_0; tidak ada tensor yang bisa k-quant (butuh kelipatan 256).

Rata-rata KL per jenis tensor (satu tensor sendirian; dari sidecar):

| konfigurasi | emb | wq | wk | wv | wo | w1 | w2 | w3 | maks/min |
|---|---|---|---|---|---|---|---|---|---|
| 4 bit per tensor | 0,1916 | 0,0208 | 0,0919 | 0,0102 | 0,0066 | 0,0285 | 0,0327 | 0,0192 | wk1 0,2050 / wo2 0,0042 = 48,8× |
| 3 bit per tensor | 1,6849 | 0,1288 | 0,1963 | 0,0466 | 0,0370 | 0,1752 | 0,2002 | 0,1190 | emb 1,6849 / wv0 0,0241 = 69,9× |
| 2 bit per tensor | 6,0228 | 0,2865 | 0,3751 | 0,2048 | 0,2214 | 0,7826 | 0,7299 | 0,7723 | emb / wo2 = 50,8× |
| 3 bit per kanal | 0,2422 | 0,0068 | 0,0260 | 0,0186 | 0,0061 | 0,0331 | 0,0428 | 0,0329 | emb 0,2422 / wo2 0,0051 = 47,9× |

Per layer (7 matriks satu layer sekaligus, per tensor): 3 bit → L0 2,11, L1 1,41, L2 1,36, L3 1,25, L4 0,99, embedding 1,68; 2 bit → L0 3,65, L1 1,26, L2 0,75, L3 0,87, L4 0,96, embedding 6,02. Pola: embedding (yang juga classifier) dan layer pertama paling peka. Catatan jujur: llama.cpp menaikkan presisi `attn_v` dan `ffn_down` pada campuran k-quant; di model 260K, `wv` justru termasuk paling tahan, sedangkan `ffn_down` (w2) memang termasuk peka. Heuristik dari model besar tidak otomatis berlaku untuk model mungil; itulah alasan `--dkl-probe` mengukur, bukan menebak.

### 3.2 Tata letak byte format berblok (`ggml-common.h`)

| tipe | bobot per blok | isi blok | byte | bpw |
|---|---|---|---|---|
| Q8_0 | 32 | `d` fp16 + 32 × int8 | 34 | 8,5 |
| Q4_0 | 32 | `d` fp16 + 16 byte nibble | 18 | 4,5 |
| Q4_1 | 32 | `d`, `m` fp16 + 16 byte | 20 | 5,0 |
| Q5_0 | 32 | `d` + 4 byte bit tinggi + 16 byte | 22 | 5,5 |
| Q2_K | 256 | 16 byte skala+min 4-bit, 64 byte kuant, `d`, `dmin` | 84 | 2,625 |
| Q3_K | 256 | 32 byte hmask, 64 byte kuant, 12 byte skala 6-bit, `d` | 110 | 3,4375 |
| Q4_K | 256 | `d`, `dmin`, 12 byte skala+min 6-bit, 128 byte nibble | 144 | 4,5 |
| Q5_K | 256 | seperti Q4_K + 32 byte bit tinggi | 176 | 5,5 |
| Q6_K | 256 | 128 byte bit rendah, 64 byte bit tinggi, 16 skala int8, `d` | 210 | 6,5625 |
| IQ4_NL | 32 | `d` + 16 byte indeks ke tabel non-linear | 18 | 4,5 |
| IQ4_XS | 256 | `d`, 2 byte skala tinggi, 4 byte skala rendah, 128 byte | 136 | 4,25 |
| TQ1_0 | 256 | 48 byte (5 trit/byte) + 4 byte (4 trit/byte) + `d` | 54 | 1,6875 |
| TQ2_0 | 256 | 64 byte (2 bit/trit) + `d` | 66 | 2,0625 |
| PTQ1_0 | 128 | 24 byte + 2 byte + `d` | 28 | 1,75 |
| MXFP4 | 32 | 1 byte skala E8M0 + 16 byte E2M1 | 17 | 4,25 |
| NVFP4 | 64 | 4 byte skala UE4M3 (per 16) + 32 byte E2M1 | 36 | 4,5 |
| Q1_0 | 128 | `d` + 16 byte bit | 18 | 1,125 |
| Q2_0 | 64 | `d` + 16 byte | 18 | 2,25 |

Dekuantisasi Q8_0 dan Q4_0: \(\hat x = d \cdot q\); Q4_1/Q4_K: \(\hat x = d\cdot q + m\) (komentar kode: "weight is represented as x = a * q + b"); IQ4_NL: \(\hat x = d \cdot \text{tabel}[q]\); MXFP4: \(\hat x = 2^{e-127}\cdot \text{E2M1}[q]\) (E8M0 berbias 127 menurut spesifikasi OCP, belum dibuka; ggml menyimpan tabel E2M1 yang digandakan sehingga konversi skalanya harus mengompensasi faktor 2 — detail kode tidak dibaca).

### 3.3 Struktur berkas GGUF kecil yang kita tulis

`stories260K-Q8_0.gguf` (454.112 byte, gguf 0.19.0): header 24 byte (magic `GGUF`, versi 3, 47 tensor, 19 pasangan metadata) → metadata (arsitektur, hiperparameter `llama.*`, tokenizer 512 token dengan skor dan tipe, `general.quantization_version` = 2, `general.file_type` = 7) → 47 info tensor → padding → data mulai offset 13.920 (kelipatan 32). Data tensor 440.032 byte = 204.288 bobot Q8_0 × 34/32 byte (217.056) + 55.040 bobot `ffn_down` F32 (220.160) + 704 norm F32 (2.816). Versi F32: 1.053.984 byte, data mulai 13.856, data tensor 1.040.128 = 260.032 × 4.

## 4. Kode terverifikasi & referensi fungsi

Versi terpasang di venv kursus (24 Des 2026): numpy 2.5.5, torch 2.16.0+cpu, transformers 5.27.1, **gguf 0.19.0** (dipasang R38; `uv pip install --dry-run` hanya menambah 1 paket, tidak mengubah paket lain). Skrip lengkap ada di `.work/scratch/riset-M38/py/` (`q260k.py`, `q260k_sens.py`, `part2.py`, `part3.py`, `ste.py`, `build_sidecar.py`).

### 4.1 Kuantisasi seragam, per kanal, per blok, ternary `[dijalankan]`

```python
import numpy as np

def q_uniform(W, bits, scheme="sym", gran="channel", block=32):
    """W: matriks (out, in) float. Mengembalikan W_hat (dekuantisasi), float32.
    scheme: 'sym' (absmax, z=0), 'asym' (min-max + titik nol), 'ternary' (absmean BitNet b1.58).
    gran: 'tensor' | 'channel' (per baris keluaran) | 'block' (blok berurutan sepanjang dimensi masukan)."""
    X = W.astype(np.float64)                      # hitung dalam float64: paritas dengan JavaScript
    if gran == "block":
        o, i = X.shape; pad = (-i) % block
        Xp = np.pad(X, ((0, 0), (0, pad))).reshape(o, -1, block)
        return _core(Xp, bits, scheme, axis=2).reshape(o, -1)[:, :i].astype(np.float32)
    return _core(X, bits, scheme, axis=None if gran == "tensor" else 1).astype(np.float32)

def _core(X, bits, scheme, axis):
    kd = dict(axis=axis, keepdims=True) if axis is not None else {}
    if scheme == "sym":
        qmax = 2 ** (bits - 1) - 1                    # 8 bit -> ±127, 4 bit -> ±7, 3 bit -> ±3
        s = np.abs(X).max(**kd) / qmax; s = np.where(s == 0, 1.0, s)
        return s * np.clip(np.round(X / s), -qmax, qmax)
    if scheme == "asym":
        qmax = 2 ** bits - 1
        lo = np.minimum(X.min(**kd), 0.0); hi = np.maximum(X.max(**kd), 0.0)   # rentang memuat 0
        s = (hi - lo) / qmax; s = np.where(s == 0, 1.0, s)
        z = np.clip(np.round(-lo / s), 0, qmax)
        q = np.clip(np.round(X / s) + z, 0, qmax)
        return s * (q - z)
    if scheme == "ternary":
        g = np.abs(X).mean(**kd)                      # gamma = rata-rata |W|
        return g * np.clip(np.round(X / (g + 1e-8)), -1, 1)
    raise ValueError(scheme)
```

Keluaran nyata untuk vektor uji: lihat tabel §2.2 (sidecar `vektor_uji.uniform_6`). Paritas presisi: pada 259.328 bobot 260K, kode q dari perhitungan float32 dan float64 identik untuk simetris 8/4/3 bit per tensor dan per kanal (0 beda; sidecar `vektor_uji.paritas_f32_f64`).

### 4.2 Forward 260K dan metrik KL/PPL `[dijalankan]`

Forward numpy semantik llama2.c `run.c` (RMSNorm eps 1e-5, RoPE pasangan bertetangga base 10.000, GQA, SwiGLU, classifier = embedding), versi batch dengan mask kausal. Cek: "Once upon a time" → token `,` logit 17,7994, p 0,9688 (sama dengan FACTS-RISET).

```python
def logsm(z):
    z = z.astype(np.float64); m = z.max(-1, keepdims=True)
    return z - m - np.log(np.exp(z - m).sum(-1, keepdims=True))

def metrics(W_q, ids_list, W_ref):
    kl = nll = agree = n = 0.0
    for ids in ids_list:                              # ids diawali BOS = 1
        lr = logsm(forward_seq(W_ref, ids))[:-1]      # posisi 0..T-2 memprediksi ids[1:]
        lq = logsm(forward_seq(W_q, ids))[:-1]
        t = np.array(ids[1:])
        kl += (np.exp(lr) * (lr - lq)).sum()          # KL(P_asli || P_kuant), nats
        nll += -lq[np.arange(len(t)), t].sum()
        agree += (lr.argmax(-1) == lq.argmax(-1)).sum(); n += len(t)
    return dict(kl=kl / n, ppl=float(np.exp(nll / n)), top1=agree / n)
```

Keluaran nyata (40 cerita, 7.896 token; referensi PPL 3,7452):

```text
target all, sym, per kanal:  8 bit kl 0.00059 ppl 3.7429 top1 0.987 | 4 bit kl 0.21114 ppl 4.4905 top1 0.767
                             3 bit kl 2.21405 ppl 33.0103 top1 0.268 | 2 bit kl 9.74414 ppl 61649.2 top1 0.007
target all, sym, per tensor: 8 bit kl 0.00333 ppl 3.7590 top1 0.968 | 4 bit kl 2.32903 ppl 36.7904 top1 0.290
target all, ternary absmean: per kanal kl 3.83791 ppl 171.84 | per tensor kl 4.74801 ppl 391.15
target all, asym, per kanal: 4 bit kl 0.16094 ppl 4.4516 | 3 bit kl 1.22778 ppl 12.4922
```

### 4.3 Straight-through estimator `[dijalankan]`

```python
import torch
def fake_quant(w, bits=4):
    qmax = 2 ** (bits - 1) - 1
    s = w.detach().abs().amax(dim=1, keepdim=True) / qmax        # skala per kanal, tanpa gradien
    w_hat = torch.clamp(torch.round(w / s), -qmax, qmax) * s
    return w + (w_hat - w).detach()                               # maju: w_hat; mundur: identitas
w = torch.tensor([[0.31, -0.02, -0.47, 0.08], [1.20, -0.40, 0.80, -2.00]], requires_grad=True)
(fake_quant(w) @ torch.tensor([1., 2., 3., 4.])).sum().backward()
```
```text
w_hat = [[0.335714, 0.0, -0.47, 0.067143], [1.142857, -0.285714, 0.857143, -2.0]]
grad STE = [[1.0, 2.0, 3.0, 4.0], [1.0, 2.0, 3.0, 4.0]]
grad tanpa STE (round murni) = [[0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]]
torch.round([2.5, -2.5, 3.5]) = [2.0, -2.0, 4.0]
```

### 4.4 Menulis dan membaca GGUF dengan paket `gguf` 0.19.0 `[dijalankan]`

```python
import gguf, numpy as np
from gguf import GGUFWriter, GGUFReader, GGMLQuantizationType as QT
w = GGUFWriter("stories260K-Q8_0.gguf", "llama")            # (path, arch, ...)
w.add_name("stories260K"); w.add_context_length(512); w.add_embedding_length(64)
w.add_block_count(5); w.add_feed_forward_length(172); w.add_head_count(8); w.add_head_count_kv(4)
w.add_layer_norm_rms_eps(1e-5); w.add_rope_dimension_count(8); w.add_rope_freq_base(10000.0)
w.add_tokenizer_model("llama"); w.add_token_list(tokens); w.add_token_scores(scores); w.add_token_types(types)
w.add_quantization_version(gguf.GGML_QUANT_VERSION); w.add_file_type(7)   # 7 = MOSTLY_Q8_0
w.add_tensor("blk.0.attn_q.weight", gguf.quants.quantize(wq0, QT.Q8_0), raw_dtype=QT.Q8_0)
w.add_tensor("blk.0.ffn_down.weight", w2_0)                  # baris 172: tetap F32
w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()

r = GGUFReader("stories260K-Q8_0.gguf")
for t in r.tensors[:3]: print(t.name, t.tensor_type.name, list(t.shape), t.n_bytes, t.data_offset)
```
```text
magic GGUF, version 3, tensor_count 47, kv_count 19, alignment 32, data_start 13920, bytes 454112
token_embd.weight Q8_0 [64, 512] 34816 13920
blk.0.attn_norm.weight F32 [64] 256 48736
blk.0.attn_q.weight Q8_0 [64, 64] 4352 48992
cek Q8_0 blk.0.attn_q: galat maks 0.00617; galat / (d/2) maks 1.07
```
Jebakan yang terlihat: (1) shape GGUF terbalik dari PyTorch; (2) galat sedikit melebihi d/2 (rasio 1,07) karena `gguf.quants` menghitung q dengan d presisi penuh lalu menyimpan d sebagai fp16; batas s/2 hanya eksak untuk skala yang benar-benar tersimpan; (3) berkas ini belum diuji dengan `llama-cli` (binary tidak diunduh), jadi sebut "contoh struktur", bukan "model siap pakai". Signature yang dicek: `GGUFWriter(path, arch, use_temp_file=False, endianess=GGUFEndian.LITTLE, split_max_tensors=0, split_max_size=0, dry_run=False, small_first_shard=False)`; `GGUFReader(path, mode='r')`; `gguf.quants.quantize(data, qtype)` dan `dequantize(data, qtype)`; `gguf.quants` memuat kelas Q4_0 … Q8_0, Q2_K … Q6_K, IQ*, TQ1_0, TQ2_0, MXFP4, NVFP4 (tanpa PTQ1_0).

### 4.5 Kartu fungsi `llama-quantize` (kind: 'CLI') `[tidak dijalankan: binary llama.cpp tidak diunduh; sumber README tools/quantize master, 24 Des 2026]`

**Bentuk umum:** `llama-quantize [opsi] input.gguf [output.gguf] TIPE [nthreads]` (README: `./build/bin/llama-quantize gemma-4-E2B-it-bf16.gguf gemma-4-E2B-it-Q4_K_M.gguf Q4_K_M`; tanpa nama keluaran → `ggml-model-Q4_K_M.gguf`; angka terakhir = jumlah thread, contoh `8`).

| opsi | tipe | default | arti |
|---|---|---|---|
| `TIPE` (posisional) | nama/ordinal | — | mis. `Q8_0`, `Q6_K`, `Q5_K_M`, `Q4_K_M`, `Q4_0`, `IQ4_XS`, `Q3_K_M`, `Q2_K`, `IQ2_XXS`, `TQ1_0`, `PTQ1_0`, `F16`, `copy` |
| `--imatrix FILE` | path | — | importance matrix dari `llama-imatrix` |
| `--include-weights` / `--exclude-weights NAME` | string, berulang | — | tensor yang memakai/tidak memakai imatrix (tidak boleh dicampur) |
| `--pure` | flag | mati | matikan campuran k-quant; semua tensor yang bisa dikuantisasi memakai tipe sama |
| `--leave-output-tensor` | flag | mati | `output.weight` tidak dikuantisasi ulang |
| `--output-tensor-type T`, `--token-embedding-type T` | tipe | — | tipe khusus untuk output dan embedding |
| `--tensor-type REGEX=T` | string, berulang | — | tipe per tensor (regex), mis. `attn_v=q5_k` |
| `--prune-layers 20,21,22` | daftar | — | buang layer |
| `--override-kv KEY=TYPE:VAL` | string, berulang | — | ubah metadata |
| `--allow-requantize` | flag | mati | izinkan kuantisasi ulang tensor terkuantisasi (README: bisa sangat menurunkan mutu) |
| `--keep-split` | flag | mati | pertahankan pembagian shard |
| `--dry-run` | flag | mati | simulasi |
| `--max-buffer-size MiB` | int | 8192 | batas baris tensor di memori |
| `--target-bpw X` / `--target-size N` | float / ukuran (mis. `1.5g`) | — | pilih tipe per tensor otomatis untuk target bpw/ukuran |
| `--target-exclude LIST` | daftar tipe | — | tipe yang dilarang dipilih otomatis |
| `--target-scoring` | `auto`/`estimated`/`measured` | `auto` | `measured` memakai delta-KL dari `llama-imatrix --dkl-probe` |
| `--state-file FILE` | path | `<model>-<hash>.bpw_state` | simpan/lanjutkan skor |

**Return/keluaran:** berkas GGUF baru; log per tensor (termasuk peringatan fallback). **Jebakan:** (1) kuantisasi dari F32/BF16, jangan dari berkas yang sudah terkuantisasi; (2) tipe akhir per tensor bisa berbeda dari yang diminta (fallback, campuran `_M`), periksa log atau baca berkas dengan `gguf`; (3) `--pure` tidak mengkuantisasi tensor yang memang tidak bisa dikuantisasi (norm); (4) imatrix tidak dipakai untuk output/embedding secara default di `llama-imatrix`; (5) daftar tipe lengkap ada di `llama-quantize --help` versi terpasang, bukan di tabel README. **Versi:** llama.cpp master; rilis stabil v1.2.0 (2026-12-16), build b13683 (2026-12-24). **Dokumentasi dicek:** https://github.com/ggml-org/llama.cpp/blob/master/tools/quantize/README.md dan https://github.com/ggml-org/llama.cpp/blob/master/tools/imatrix/README.md.

### 4.6 Kartu fungsi `transformers.GgufConfig` `[introspeksi]`

**Signature (transformers 5.27.1):** `GgufConfig(gguf_file: str | None = None, dequantize: bool = False, **kwargs)`; subkelas `QuantizationConfigMixin`; `quant_method = QuantizationMethod.GGUF` (`'gguf'`).

| parameter | tipe | default | arti |
|---|---|---|---|
| `gguf_file` | `str \| None` | `None` | path berkas `.gguf`; boleh dikosongkan bila diberikan lewat `from_pretrained(..., gguf_file=...)` |
| `dequantize` | `bool` | `False` | `True`: buka semua bobot menjadi model padat saat dimuat (selalu benar, kehilangan penghematan memori); juga fallback otomatis bila tidak ada kernel matmul untuk tipe di berkas |

**Return:** objek konfigurasi untuk `from_pretrained(..., quantization_config=GgufConfig(...))`. Docstring: "Load a quantized GGUF checkpoint with its weights left in GGUF blocks." **Perilaku dari sumber `quantizers/quantizer_gguf.py`:** memeriksa `general.architecture` didukung (`is_gguf_arch_supported`); tanpa paket `kernels` (rentang versi tertentu) atau tanpa kernel untuk device, mencetak peringatan "Dequantizing the whole model…" dan memakai `dequantize=True`; kernel menghitung dalam float32; tidak bisa offload ke disk; `is_trainable` = False, `is_serializable` = False (tidak bisa dilatih atau disimpan ulang lewat jalur ini), `is_compileable` = True. Butuh paket `gguf` ≥ 0.10.0 (`GGUF_MIN_VERSION`). **Contoh** `[tidak dijalankan: tidak diuji pada berkas GGUF arsitektur yang didukung]`:

```python
from transformers import AutoModelForCausalLM, AutoTokenizer, GgufConfig
repo, f = "<repo-gguf>", "<nama>-Q4_K_M.gguf"
tok = AutoTokenizer.from_pretrained(repo, gguf_file=f)
model = AutoModelForCausalLM.from_pretrained(repo, gguf_file=f, quantization_config=GgufConfig(dequantize=True))
```

**Jebakan:** di transformers v4, GGUF hanya didekuantisasi lewat argumen `gguf_file`; kelas `GgufConfig` baru ada di garis v5 (5.27.1 terverifikasi). Di mesin CPU tanpa `kernels`, model akan dibuka penuh ke float, jadi memori setara model padat. **Dokumentasi:** https://huggingface.co/docs/transformers/main/en/gguf (tidak dibuka R38; signature dari introspeksi).

### 4.7 Konfigurasi kuantisasi lain di transformers 5.27.1 `[introspeksi]`

`transformers.utils.quantization_config` memuat 26 kelas `*Config` (25 diekspor di level atas; `VptqLayerConfig` tidak): `AqlmConfig, AutoRoundConfig, AwqConfig, BitNetQuantConfig, BitsAndBytesConfig, CompressedTensorsConfig, EetqConfig, FPQuantConfig, FbgemmFp8Config, FineGrainedFP8Config, FourOverSixConfig, GPTQConfig, GemmaQuantizationConfig, GgufConfig, HiggsConfig, HqqConfig, MetalConfig, Mxfp4Config, NVFP4Config, QuantoConfig, QuarkConfig, SinqConfig, SpQRConfig, TorchAoConfig, VptqConfig, VptqLayerConfig`. Nilai `QuantizationMethod`: bitsandbytes, gptq, awq, aqlm, vptq, quanto, eetq, higgs, hqq, compressed-tensors, fbgemm_fp8, torchao, gguf, bitnet, spqr, fp8, quark, fp_quant, auto-round, mxfp4, nvfp4, mxfp8, metal, fouroversix, sinq, gemma.

Signature terpilih (untuk kartu tambahan builder):
- `Mxfp4Config(modules_to_not_convert=None, dequantize=False)` — muat checkpoint MXFP4 (gpt-oss).
- `NVFP4Config(modules_to_not_convert=None)` — "on-the-fly NVFP4 weight quantization".
- `FineGrainedFP8Config(activation_scheme='dynamic', weight_block_size=(128, 128), dequantize=False, modules_to_not_convert=None, modules_to_convert=None, scale_fmt='float', expert_dtype='fp8')` — FP8 berblok gaya DeepSeek.
- `BitNetQuantConfig(modules_to_not_convert=None, linear_class='bitlinear', quantization_mode='offline', use_rms_norm=False, rms_norm_eps=1e-06)`.
- `GemmaQuantizationConfig(num_bits=4, quantize_embeddings=False, module_quant_configs=None, modules_to_not_convert=None)` — "pre-quantized Gemma checkpoints".
- `GPTQConfig(bits, tokenizer=None, dataset=None, group_size=128, damp_percent=0.1, desc_act=False, act_group_aware=True, sym=True, true_sequential=True, format='gptq', …)`; `AwqConfig(bits=4, group_size=128, zero_point=True, backend=AwqBackend.AUTO, modules_to_not_convert=None)`.
- `HqqConfig(nbits=4, group_size=64, …, skip_modules=['lm_head'])`; `SinqConfig(nbits=4, group_size=64, tiling_mode='1D', method='sinq', …)`; `QuantoConfig(weights='int8', activations=None, …)`; `TorchAoConfig(quant_type, …)`.
- `BitsAndBytesConfig(..., bnb_4bit_quant_type='fp4', bnb_4bit_use_double_quant=False, bnb_4bit_compute_dtype=None, …)` — kartu milik M23.

### 4.8 Loss distilasi `[dijalankan]`

```python
def kd_loss_and_grad(z_guru, z_murid, T):
    pg, pm = softmax(z_guru / T), softmax(z_murid / T)
    kl = (pg * np.log(pg / pm)).sum()
    return T * T * kl, T * (pm - pg)          # nilai loss T^2*KL dan gradien terhadap z_murid
# z_g=[4,2.5,0.5,-1], z_m=[3,1,1,0]:  T=1 -> 0.088712, [-0.036296,-0.074587,0.078526,0.032357]
#                                     T=4 -> 0.430358, [-0.18366,-0.246519,0.205954,0.224225]
```

### Kartu tambahan dari kode modul (orchestrator, gelombang 6)

**`torch.nn.functional.kl_div`**: `kl_div(input: torch.Tensor, target: torch.Tensor, size_average: bool | None = None, reduce: bool | None = None, reduction: str = 'mean', log_target: bool = False) -> torch.Tensor` (inspect.signature di venv kursus, torch 2.16.0+cpu; kartu ditambahkan orchestrator 26 Des 2026 setelah builder M38 memakainya). KL divergence \(\sum p_{\text{target}}(\log p_{\text{target}} - \text{input})\): `input` harus log-peluang murid, `target` peluang guru (atau log-peluang bila `log_target=True`); dipakai `code/distilasi_loss.py`. Untuk KL per contoh yang benar secara matematis pakai `reduction='batchmean'`, bukan default `'mean'`.

## 5. Angka penting & praktik industri

### 5.1 bpw format umum (lihat juga §3.2)

| format | bpw | catatan |
|---|---|---|
| FP32 / BF16 / FP8 | 32 / 16 / 8 (+ skala blok) | FP8 berblok 128×128 dengan skala F32: 8 + 32/16.384 ≈ 8,002 bpw (R20) |
| Q8_0 | 8,5 | praktis tanpa kehilangan pada Llama 3 8B (KLD 0,0014) |
| Q6_K | 6,5625 | KLD 0,0055 |
| Q5_K_M (berkas) | 5,7036 | KLD 0,0108 |
| Q4_K_M (berkas) | 4,8944 | KLD 0,031 (0,028 dengan imatrix) |
| NF4 + double quant | ±4,127 | QLoRA §3; untuk fine-tuning (M23) |
| MXFP4 / NVFP4 | 4,25 / 4,5 | format float 4-bit berblok |
| Q2_K (berkas) | 3,1593 | KLD 0,445 (0,332 dengan imatrix) |
| TQ2_0 / PTQ1_0 / TQ1_0 | 2,0625 / 1,75 / 1,6875 | ternary; hanya untuk model yang dilatih ternary |

### 5.2 Ukuran berkas Llama 3.1 8B per tipe (README `llama-quantize`)

IQ1_S 2,0042 bpw / 1,87 GiB · IQ2_XXS 2,3824 / 2,23 · IQ3_XXS 3,2548 / 3,04 · IQ4_XS 4,4597 / 4,17 · Q2_K 3,1593 / 2,95 · Q3_K_M 3,9960 / 3,74 · Q4_K_S 4,6672 / 4,36 · Q4_K_M 4,8944 / 4,58 · Q5_K_M 5,7036 / 5,33 · Q6_K 6,5633 / 6,14 · Q8_0 8,5008 / 7,95 · F16 16,0005 / 14,96. Tabel Memory/Disk README (Llama 3.1): 8B 32,1 GB → 4,9 GB (Q4_K_M); 70B 280,9 → 43,1 GB; 405B 1.625,1 → 249,1 GB. Lengkap di sidecar `gguf_llama31_8b`.

### 5.3 Mutu per format (sumber primer, kondisi tercatat)

- **Llama 3 8B, llama.cpp scoreboard** (revisi f364eb6f, CUDA, RTX 4090, Wikitext-2; acuan logit FP16): lihat §2.11 dan sidecar `kld_llama3_8b`.
- **Llama 2 7B vs Llama 3 8B** (tabel README yang sama): q4_K_M PPL rasio 1,0142 vs 1,0282, KLD 0,0127 vs 0,0313, "Same top p" 94,7% vs 91,9%; q2_K KLD 0,109 vs 0,445; q8_0 KLD 0,00037 vs 0,00136.
- **Kumar dkk. (v1 7 Nov 2024), "Scaling Laws for Precision"**: "the degradation introduced by post-training quantization increases as models are trained on more data, eventually making additional pretraining data actively harmful" (dipas pada >465 run pretraining, divalidasi sampai 1,7B parameter).
- **Huang dkk. (v1 22 Apr 2024)** mengevaluasi 10 metode PTQ dan LoRA-FT pada LLaMA3 1–8 bit dan menyorot degradasi di bit sangat rendah (abstrak).
- **BitNet b1.58** Tabel 1 (§2.8) — perbandingan model **dilatih** ternary vs FP16 pada ukuran dan token sama, bukan kuantisasi pasca-training.
- **QLoRA**: NF4 + double quant menghemat 0,373 bit/parameter dibanding konstanta fp32 (R23).
- **Pengukuran sendiri model 260K** (§4.2, sidecar `kuantisasi_260k`): skala ekstrem karena model mungil; jangan disandingkan langsung dengan angka 8B tanpa catatan.

### 5.4 Alat kuantisasi aktif dan yang diarsipkan (24 Des 2026)

| alat | status / versi | catatan |
|---|---|---|
| llama.cpp (`llama-quantize`, `llama-imatrix`) | v1.2.0 (16 Des 2026), build b13683 | GGUF; MIT |
| `gguf` (PyPI) | 0.19.0 (6 Mei 2026) | baca/tulis GGUF dari Python |
| llm-compressor (`llmcompressor`) | 0.16.0 (17 Des 2026), Apache 2.0 | keluaran compressed-tensors untuk vLLM (pramuka S3) |
| GPTQModel (`gptqmodel`) | 7.15.0 (16 Des 2026) | alternatif aktif untuk GPTQ setelah AutoGPTQ diarsipkan |
| AutoRound (`auto-round`) | 0.17.0 (26 Nov 2026) | `AutoRoundConfig` di transformers |
| bitsandbytes | 0.51.0 (11 Des 2026), MIT | NF4/FP4, LLM.int8() (M23) |
| torchao | 0.18.0 (3 Agu 2026) | melambat (rilis terakhir Agustus) |
| optimum-quanto | 0.2.7 (6 Mar 2025) | tidak ada rilis sejak Maret 2025 |
| **AutoGPTQ** | **diarsipkan 11 Apr 2025** | banner GitHub "archived by the owner" |
| **AutoAWQ** | **diarsipkan 11 Mei 2025** | banner GitHub "archived by the owner" |
| bitnet.cpp (`microsoft/BitNet`) | aktif; MIT | inferensi CPU model ternary (`i2_s`, `tl1`) |

### 5.5 Hardware dan kecepatan (bersumber, bertanggal)

Puncak B200 (JAX scaling book, dikutip R16): bf16 2,3·10¹⁵, FP8 4,5·10¹⁵, FP4 9,0·10¹⁵ FLOP/s; H100 FP8 2,0·10¹⁵. Artinya format 4-bit bukan hanya hemat memori tetapi juga, pada hardware yang mendukung, dua kali throughput FP8. DeepSeek-V4: puncak FP4×FP8 saat ini sama dengan FP8×FP8 tetapi "theoretically … 1/3 more efficient on future hardware" (R16). Pada CPU dan decoding batch kecil, yang dominan adalah bandwidth memori: tabel README Llama 3.1 8B menunjukkan text generation naik dari 29,17 t/s (F16) ke 71,93 t/s (Q4_K_M), sedangkan prompt processing tetap ±800–900 t/s (perangkat uji tidak tercantum di tabel; pakai sebagai pola relatif). **Aturan praktis**: untuk menjalankan model di laptop 16 GB, Q4_K_M model 7–8B (±4,6 GiB) masih menyisakan ruang untuk KV cache dan sistem; BF16 8B (±15 GiB) tidak muat nyaman.

## 6. Perkembangan terbaru 2025–2026

| tanggal | peristiwa | sumber primer | mengapa penting |
|---|---|---|---|
| 11 Apr 2025 / 11 Mei 2025 | AutoGPTQ dan AutoAWQ diarsipkan | banner repo GitHub | tutorial lama memakai paket ini; arahkan ke GPTQModel, llm-compressor, AutoRound |
| 14–16 Apr 2025 | BitNet b1.58 2B4T: model ternary "native" terbuka pertama skala 2B, 4T token, MIT | README `microsoft/BitNet`; arXiv 2504.12285 | bukti bahwa model ternary dilatih dari nol bisa bersaing di ukurannya |
| Agu 2025 | gpt-oss dirilis dengan MXFP4 untuk expert; dilatih dengan "large-scale distillation and reinforcement learning" | config, arXiv 2508.10925 (R20, R25) | format float 4-bit menjadi format rilis kelas satu |
| Sep 2025 | Pretraining NVFP4 12B, 10T token, setara FP8 | arXiv 2509.25149 (R16) | 4-bit untuk training, bukan hanya inferensi |
| 26 Jan 2026 | transformers v5: `load_in_4bit=` langsung dihapus, wajib `quantization_config` | R00 | kode lama rusak |
| 13 Feb 2026 | Google GTIG: "distillation attacks" sebagai pencurian IP | cloud.google.com blog GTIG | vendor ketiga yang mendokumentasikan anti-distilasi |
| 12 Feb 2026 | Memo OpenAI ke House Select Committee on China tentang distilasi oleh DeepSeek | dilaporkan Bloomberg/Reuters (memo tidak dibuka) | konteks kebijakan; tulis "dilaporkan media" |
| 23 Feb 2026 | Anthropic: kampanye distilasi DeepSeek, Moonshot, MiniMax (>16 juta percakapan, ±24.000 akun) | anthropic.com/news/detecting-and-preventing-distillation-attacks | pernyataan resmi paling rinci |
| Mar 2026– | Gemma 4 dirilis (BF16) + seri checkpoint QAT resmi (`qat-q4_0-gguf`, `qat-w4a16-ct`, `qat-mobile-…`) | API Hugging Face (`google/gemma-4-*-qat-*`) | vendor merilis sendiri model terkuantisasi hasil QAT, termasuk GGUF |
| 22 Apr 2026 | DeepSeek-V4: FP4 untuk expert + FP8 sisanya; post-training spesialis → on-policy distillation | R20, R24 (arXiv 2606.19348) | presisi per jenis modul + distilasi menggantikan RL campuran |
| 13 Jun 2026 | Kimi K3: MXFP4 dengan QAT, 2,8T parameter | R20 | QAT di skala triliunan |
| 12 Okt 2026 | Anthropic memperkuat pertahanan: data terpanen turun 90–99%; ringkasan reasoning; preserved thinking untuk akun sejak 31 Agu 2026 | anthropic.com/news/distillation-defenses | anti-distilasi teknis, dengan angka |
| 23 Nov 2026 | llama.cpp `--target-bpw`/`--target-size` (PR #15550) | GitHub PR + README | campuran tipe otomatis berbasis delta-KL |
| Des 2026 | llama.cpp v1.2.0 (16 Des), build b13683 (24 Des); tipe ggml baru: MXFP4 (39), NVFP4 (40), Q1_0 (41), Q2_0 (42), F8_E4M3 (43), PTQ1_0 (143) | GitHub releases, `ggml.h` | format float 4-bit dan ternary grup 128 masuk GGUF |
| Des 2026 | llmcompressor 0.16.0 (17 Des), gptqmodel 7.15.0 (16 Des), bitsandbytes 0.51.0 (11 Des) | PyPI | versi alat pada tanggal riset |

Pola besar 2026: (1) vendor merilis bobot langsung dalam format 4–8 bit per jenis modul, bukan BF16 lalu dikuantisasi komunitas; (2) QAT menjadi praktik rilis (Gemma 4, Kimi K3); (3) distilasi menjadi tahap resmi post-training (on-policy distillation) sekaligus ancaman yang dijaga vendor tertutup; (4) alat GGUF bergerak dari "pilih tipe" ke "pilih target bpw, biar alat memilih per tensor".

## 7. Spesifikasi lab interaktif

### 7.0 Bahan bersama

- **Aset:** `stories260k` (`VAI.weights['stories260k']`, dimuat `LM.load`). Forward harus mereproduksi cek FACTS: "Once upon a time" → `,` dengan logit 17,7994 (±0,002).
- **Teks evaluasi lab:** 3 cerita pertama `korpus260k` (dibangkitkan model 260K sendiri, R01), token ids di sidecar `kuantisasi_260k.eval_lab.ids` (3 × 199 token, 594 token diprediksi). PPL referensi fp32 = 3,6940. Menyimpan ids (bukan teks) menghindari selisih tokenizer.
- **`LM.quant(model, {bits, perChannel, scheme, target})`** (FOUNDATION-SPEC §3.2 menyebut `{bits, perChannel, scheme}`; usul tambahan `target`): kuantisasi semua matriks 2D (`target: 'all'`, default, termasuk embedding yang juga classifier) atau tanpa embedding (`'linear'`); norm tidak disentuh; `scheme ∈ {'sym', 'asym', 'ternary'}`; kembalikan model baru + statistik `{relErr, perTensor: [{name, s (min, maks), relErr}], bytes}`. Algoritma persis = §4.1, hitung dalam float64, pembulatan `rne`:

```text
rne(x):  r = Math.round(x); if (|x mod 1| == 0.5) r = 2*Math.round(x/2); return r
sym:     qmax = 2^(b-1)-1; s = max|W_grup| / qmax (s=1 bila 0); q = clip(rne(W/s), -qmax, qmax); W_hat = s*q
asym:    qmax = 2^b-1; lo = min(min W_grup, 0); hi = max(max W_grup, 0); s = (hi-lo)/qmax
         z = clip(rne(-lo/s), 0, qmax); q = clip(rne(W/s)+z, 0, qmax); W_hat = s*(q-z)
ternary: g = mean|W_grup|; q = clip(rne(W/(g+1e-8)), -1, 1); W_hat = g*q
grup:    per tensor = seluruh matriks; per kanal = tiap baris (out) pada layout (out, in)
```
- **Metrik** (§4.2): KL(P_fp32 ‖ P_q) rata-rata per posisi 0..T−2 (nats), PPL = exp(rata-rata NLL), top-1 = proporsi argmax sama. Hitung log-softmax dalam float64.

### 7.1 `lab-kuantisasi-nyata` — Mengkuantisasi Model Sungguhan (2D, aset nyata)

**Tujuan.** Pembaca memutar bit dan granularitas lalu melihat model nyata berubah. **Yang harus disadari:** 8 bit hampir tidak terasa, 4 bit mulai terlihat (dengan skala per kanal), di bawahnya model yang tidak dilatih untuk itu rusak; skala per tensor sudah merusak pada 4 bit.

**Kontrol.** bit {8, 6, 5, 4, 3, 2, ternary} (default 4); granularitas {per tensor, per kanal} (default per kanal); skema {simetris, asimetris} (default simetris; nonaktif saat ternary); toggle "embedding ikut dikuantisasi" (default aktif); tombol "jalankan teks" (greedy 40 token dari "Once upon a time").

**Visual.** Kiri: tiga kartu angka (KL, PPL dengan referensi 3,694, top-1 %) + bar ukuran berkas (bit × 259.328 bobot + skala). Tengah: dua kolom teks greedy (fp32 vs terkuantisasi), token yang berbeda disorot. Kanan: grafik garis KL (sumbu y log) terhadap bit untuk per tensor dan per kanal, titik konfigurasi aktif menyala. Opsional: histogram galat bobot.

**Algoritma.** `Wq = LM.quant(model, cfg)` → untuk tiap cerita eval: `logits_ref`, `logits_q` (forward penuh) → metrik → greedy. Cache logit referensi sekali.

**Vektor uji** (sidecar `kuantisasi_260k.rows`, kolom `*_lab`; toleransi KL ±2% relatif atau ±2·10⁻⁵, PPL ±0,01, top-1 ±0,005):

| konfigurasi (target all) | KL | PPL | top-1 |
|---|---|---|---|
| sym 8 bit per kanal | 0,00058 | 3,6857 | 0,981 |
| sym 8 bit per tensor | 0,00306 | 3,6954 | 0,965 |
| sym 6 bit per kanal | 0,00925 | 3,7272 | 0,956 |
| sym 4 bit per kanal | 0,22201 | 4,5015 | 0,764 |
| asym 4 bit per kanal | 0,15283 | 4,3884 | 0,803 |
| sym 4 bit per tensor | 2,29604 | 36,7109 | 0,279 |
| sym 3 bit per kanal | 2,28500 | 36,3592 | 0,258 |
| ternary per kanal | 3,94157 | 187,2179 | 0,067 |

Teks greedy acuan: fp32 dan 8 bit (per tensor maupun per kanal) = "Once upon a time, there was a little girl named Lily. She loved to play outside in the park. One day, she saw a big, red ball."; 4 bit per kanal = "Once upon a time, there was a boy named Timmy. Timmy loved to play outside and eat people every day. One day, Timmy's mom a"; 4 bit per tensor = "Once upon a time girl herb, there was a catard. The boarde board. …"; ternary per kanal = "Once upon a time time time time …". Teks greedy peka terhadap selisih float kecil pada 4 bit; jadikan uji lunak (cocokkan 10 token pertama), sedangkan KL/PPL adalah uji keras.

**Kasus tepi.** Baris bernilai nol semua (s = 0 → pakai 1); ternary dengan granularitas per kanal memakai γ per baris; 2 bit simetris = tiga level {−absmax, 0, +absmax}, berbeda dari ternary absmean; greedy berhenti di BOS (id 1).

### 7.2 `lab-kisi-kuantisasi-3d` — Bobot di Atas Kisi Kuantisasi (3D, aset nyata)

**Tujuan.** Melihat bentuk sebaran bobot nyata dan bagaimana tiap kisi 4-bit menempatkan levelnya. **Yang harus disadari:** bobot menumpuk di sekitar nol, sehingga kisi yang rapat di tengah (NF4, FP4) membuang lebih sedikit informasi daripada kisi seragam; skala per blok mengecilkan selisih itu.

**Data.** Sidecar `histogram_kisi_260k`: untuk 6 kelompok (emb, L0–L4) histogram 64 bin dari w/absmax_tensor di [−1, 1] (jumlah = 32.768 untuk emb, 45.312 per layer), kurtosis, fraksi |w| < 0,25 (emb 0,760; L0 0,850; L1 0,809; L2 0,812; L3 0,823; L4 0,815); kisi `int4` (15 level k/7), `nf4` (16 level), `fp4` (15 level = E2M1/6), dan `empirical_quantile_grid` per kelompok; galat relatif per kisi (`rel_err.tensor`, `rel_err.block64`). Bila pembaca ingin bobot mentah, hitung histogram langsung dari `VAI.weights` (hasil harus sama).

**Visual (3D, `V3.layerStack` atau `v.heatPlane`).** Enam irisan histogram berjajar di sumbu kedalaman (emb di depan, L4 di belakang), tinggi batang = frekuensi; garis kisi vertikal menembus semua irisan; batang diwarnai menurut jarak ke level terdekat (dekat = dingin, jauh = hangat). Panel 2D: tabel galat relatif per kelompok untuk kisi aktif, per tensor vs per blok 64.

**Kontrol.** kisi {seragam INT4, kuantil NF4, float 4-bit E2M1, kuantil empiris} (default seragam); skala {per tensor, per blok 64} (hanya mengganti angka galat; histogram tetap); sorot kelompok; rotasi/zoom.

**Algoritma.** `nearest(x, grid)` = level dengan |x − level| terkecil (seri: ambil indeks terkecil); galat relatif = ‖W − s·nearest(W/s)‖/‖W‖ dengan s = absmax tensor atau blok 64.

**Vektor uji.** nearest(0,3) → int4 0,2857 · nf4 0,3379 · fp4 0,3333; nearest(−0,05) → 0 · −0,0911 · −0,0833; nearest(0,9) → 0,8571 · 1,0 · 1,0; nearest(0,6) → 0,5714 · 0,5626 · 0,6667; nearest(−0,42) → −0,4286 · −0,3949 · −0,5. Galat relatif L1 per tensor: int4 0,2202, nf4 0,1422, fp4 0,1447; per blok 64: 0,1069; 0,0923; 0,1068 (sidecar). Jumlah hitungan histogram L0 = 45.312; bin 30–33 L0 = 3.488; 3.728; 3.749; 3.440.

**Kasus tepi.** Kisi fp4 punya −0 dan +0 yang sama (hapus duplikat); NF4 tidak simetris (8 positif, 7 negatif + nol); fallback 2D bila WebGL tidak ada.

### 7.3 `lab-sensitivitas-layer` — Layer Mana yang Paling Peka? (2D, aset nyata)

**Tujuan.** Mengkuantisasi satu tensor (atau satu layer) saja dan mengukur KL keluaran. **Yang harus disadari:** kepekaan tidak merata (±50× antara tensor paling peka dan paling tahan); embedding/classifier dan `wk` layer awal paling peka, `wo` dan `wv` paling tahan; karena itu rilis nyata memakai presisi berbeda per jenis modul, dan llama.cpp mengukur "degrade-one delta-KL" (`llama-imatrix --dkl-probe`) sebelum memilih campuran.

**Kontrol.** bit {4, 3, 2} (default 3); granularitas {per tensor, per kanal} (default per tensor); mode {per tensor (36 batang), per layer (6 batang)}; urutkan {posisi, KL}; toggle "bandingkan dengan heuristik llama.cpp" (menandai `attn_v`, `ffn_down`, `output` yang biasa dinaikkan presisinya).

**Algoritma.** Untuk setiap tensor k: salin bobot fp32, kuantisasi hanya k (§7.0), hitung KL pada teks evaluasi lab; tampilkan batang. Biaya: 36 × 3 forward ≈ beberapa detik di JS; tampilkan progres, atau pakai nilai praterhitung sidecar sebagai pratinjau dan hitung ulang di latar.

**Visual.** Batang horizontal per tensor diwarnai per jenis (emb, wq, wk, wv, wo, w1, w2, w3; warna konsisten MEDIA-PLAN), sumbu KL log; garis rata-rata per jenis; label rasio maks/min.

**Vektor uji** (sidecar `sensitivitas_260k`, kolom `kl_lab`): 4 bit per tensor: wk1 0,1886, emb 0,1853, wo2 0,0038; 3 bit per kanal: emb 0,2523, wo2 0,0046; per layer 3 bit per tensor: emb 1,6966, L0 2,1679, L1 1,4037, L2 1,3568, L3 1,2475, L4 0,9952; per layer 2 bit: emb 6,0177, L0 3,5228, L4 0,9399. Toleransi ±2% relatif.

**Kasus tepi.** Embedding berbagi bobot dengan classifier: mengkuantisasi "emb" mengubah masukan dan keluaran sekaligus (jelaskan di UI); KL sangat kecil pada 4 bit per kanal (sebagian < 0,01) → sumbu log; urutan kepekaan bisa berubah dengan bit dan granularitas (wk sangat peka per tensor, jauh berkurang per kanal) — itu pelajaran tambahan, bukan bug.

### 7.4 `lab-memori-bit` — Kalkulator Memori per Bit (2D, kalkulator)

**Tujuan.** Parameter × format → ukuran berkas/memori bobot. **Yang harus disadari:** memori bobot = parameter × bpw ÷ 8; format berblok menambah skala; berkas nyata mencampur tipe; MoE butuh memori untuk parameter **total**; GB ≠ GiB.

**Data.** Preset (sidecar `memori_preset`): stories260K 260.032; SmolLM2-135M 134.515.008; Qwen3-0.6B 596.049.920; BitNet b1.58 2B4T 2.412.820.480 (logis, anggapan dikemas 4/byte); gemma-4-E2B-it 5.123.178.051 (tersimpan); Llama 3.1 8B 8.030.261.248; gpt-oss-20b 20.914.757.184 (logis; berkas nyata 13.761.264.768 byte); Gemma 4 31B 31.273.088.876; Qwen3-32B 32.762.123.264; DeepSeek-V3 684.489.845.504 (tersimpan, termasuk MTP). Format (sidecar `memori_8b.bpw_blok_ggml` + rata-rata README): FP32 32, BF16 16, FP8 8, Q8_0 8,5, Q6_K 6,5625, Q5_K_M (rata-rata Llama 3.1 8B) 5,7036, Q4_K_M (rata-rata) 4,8944, Q4_0 4,5, IQ4_XS 4,25, NF4+DQ 4,127, MXFP4 4,25, NVFP4 4,5, Q3_K_M (rata-rata) 3,996, Q2_K (rata-rata) 3,1593, TQ2_0 2,0625, PTQ1_0 1,75, TQ1_0 1,6875, ideal log₂3 1,585.

**Kontrol.** preset atau input bebas (10³–10¹³, log); format; satuan {GB, GiB}; opsional "RAM/VRAM tersedia" (default 16 GiB) dengan indikator muat/tidak (aturan praktis: sisakan 15% untuk runtime; KV cache dihitung di M17).

**Vektor uji.** 8.030.261.248 parameter: FP32 32,121 GB (29,915 GiB); BF16 16,061 GB (14,958 GiB); Q8_0 8,532 GB (7,946 GiB); Q4_K_M 4,913 GB (4,576 GiB); TQ1_0 1,694 GB (1,578 GiB); stories260K BF16 = 520.064 byte; gpt-oss-20b BF16 logis 41,83 GB vs berkas MXFP4 nyata 13,76 GB.

**Kasus tepi.** Model tied embedding (Qwen3-0.6B tersimpan 751.632.384 tetapi unik 596.049.920, S2); hitungan API vs fisik untuk FP4 (R20); input 0 atau negatif ditolak.

### 7.5 `lab-distilasi` — Murid Meniru Guru (2D, training live)

**Tujuan.** Melatih murid kecil di browser dari label keras vs soft label guru. **Yang harus disadari:** soft label membawa informasi kemiripan antar kelas (kelas bertetangga di lingkaran mendapat peluang lebih besar daripada kelas seberang) yang tidak ada pada label keras; dengan data sedikit, murid dari soft label mendekati batas guru, murid label keras overfit dan terlalu yakin.

**Data (deterministik, sidecar `distilasi_mainan`).** 6 kelas, pusat \(\mu_c = (\cos(2\pi c/6), \sin(2\pi c/6))\), σ = 0,55. Guru = posterior Bayes eksak: \(z_c(x) = -\lVert x - \mu_c\rVert^2/(2\sigma^2)\). 24 titik latih (4 per kelas, koordinat 3 desimal) tersimpan di `Xtr`, label `ytr`. Evaluasi = grid 51 × 51 pada [−2,5; 2,5]², berbobot densitas campuran; akurasi harapan = Σ dens(x)·Σ_c p_guru(c|x)·[argmax murid = c]; batas Bayes 0,64197.

**Model & training.** Murid softmax linear (W 6×2, b 6, mulai nol); GD batch penuh, lr 0,5, 400 langkah (animasikan ±40 langkah per frame). Gradien per contoh terhadap logit: keras `softmax(z) − onehot(y)`; soft `T·(softmax(z/T) − softmax(z_guru/T))` (loss T²·KL); campuran `α·soft + (1−α)·keras`; dibagi 24.

**Kontrol.** mode {label keras, soft label, campuran} (default soft); T 0,5–10 (default 4; preset 1, 2, 4, 8); α 0–1 (default 0,5, aktif di mode campuran); tombol latih/reset; klik titik latih → bar soft label pada T aktif.

**Visual.** Bidang 2D: wilayah keputusan murid (warna per kelas), batas guru tipis putus-putus, titik latih; panel bar soft label; kurva akurasi dan KL(guru ‖ murid) terhadap langkah untuk run aktif dan run "label keras" sebagai pembanding.

**Vektor uji** (training deterministik float64; toleransi ±0,0005):
- soft label titik pertama x = (1,795; 0,076), kelas 0: T = 1 → (0,904443; 0,057856; 0,000153; 0,000006; 0,000099; 0,037442); T = 4 → (0,450075; 0,226348; 0,051347; 0,023161; 0,046054; 0,203016). Kelas 1 dan 5 (tetangga) > kelas 3 (seberang).
- label keras: akurasi langkah 10/50/100/200/400 = 0,4999/0,5402/0,5469/0,5437/0,5371; KL ke guru 0,4851/0,2164/0,1832/0,2095/0,2953; ‖W‖ langkah 400 = 9,92.
- soft T = 1: 0,5057/0,6260/0,6370/0,6406/0,6418 (KL langkah 400 = 0,0025).
- soft T = 4: 0,6142/0,6412/0,6420 (langkah 10/50/100); campuran T = 4, α = 0,5: 0,6278/0,6335/…/0,6320 (langkah 10/50/400), KL langkah 400 = 0,0218.

**Kasus tepi dan kejujuran.** Murid linear kebetulan bisa merepresentasikan guru ini persis (posterior Gaussian isotropik berbagi kovarians adalah softmax linear), sehingga soft label bisa mencapai batas Bayes dari 24 titik saja; tulis catatan "mainan: guru berada di dalam keluarga model murid". T besar dengan faktor T² memperbesar langkah efektif (T = 8 konvergen paling cepat di sini) — jangan simpulkan "T besar selalu lebih baik". Ini lab `training live` di browser (puluhan parameter, < 1 detik); angka acuan berasal dari skrip `[smoke]` 0,09 detik.

## 8. Spesifikasi gambar, diagram & storyboard video

**G1 — Garis bilangan fp32, bf16, 8 bit, 4 bit.** Empat garis horizontal sejajar di rentang [0; 2]. fp32: titik sangat rapat (tulis "jarak di sekitar 1 = 1,19·10⁻⁷"); bf16: inset zoom di sekitar 1 memperlihatkan langkah 0,0078; int8 simetris dengan absmax 2: 128 titik non-negatif berjarak 2/127 = 0,0157; int4 simetris: 8 titik non-negatif berjarak 2/7 = 0,2857; tambahan baris E2M1 diskalakan ke [0; 2] (0; 0,167; 0,333; 0,5; 0,667; 1; 1,333; 2) untuk menunjukkan jarak melebar. Label kanan: bit per angka dan jumlah nilai (2³², 2¹⁶, 256, 16). Sumber: torch.finfo (R16), `kvalues_fp4` ggml.

**G2 — Kuantisasi seragam: skala dan titik nol.** Garis bilangan −1,5 … 2,6 dengan 16 titik kisi asimetris 4 bit (s = 0,2467; z = 5 menandai 0,0); enam nilai contoh x (−1,30; −0,45; 0,07; 0,38; 0,91; 2,40) sebagai lingkaran di atas garis, panah ke titik kisi terdekat, bar galat merah dengan label (0,067; 0,043; 0,07; 0,113; 0,077; 0,067) dan garis putus "s/2 = 0,123". Di bawah: baris kode q = 0, 3, 5, 7, 9, 15. Kotak rumus: q = clip(round(x/s) + z), x̂ = s(q − z). Diadaptasi dari notasi Jacob dkk. (2017), angka sendiri.

**G3 — Per tensor vs per kanal.** Dua heatmap 2×4 dari matriks contoh §2.2: kiri "satu skala s = 0,286" → baris atas menjadi abu (semua 0, label "galat 100%"); kanan "skala per baris s = (0,0071; 0,286)" → kedua baris terwakili (galat 5,6%). Di bawah: tabel biaya bit tambahan (per tensor ≈ 0; per kanal 16/4096 bpw; per blok 32 = 0,5 bpw). Opsional strip kanan: angka model 260K 4 bit (per tensor KL 2,33 vs per kanal 0,21).

**G4 — Anatomi berkas GGUF.** Kolom vertikal berskala log dengan offset nyata berkas `stories260K-Q8_0.gguf`: header 24 byte (magic "GGUF", versi 3, tensor 47, KV 19) → metadata (contoh kunci `general.architecture = llama`, `llama.block_count = 5`, `tokenizer.ggml.tokens [512]`) → info tensor (contoh `token_embd.weight Q8_0 [64, 512] offset 0` relatif) → padding → data mulai 13.920 → tensor. Zoom satu blok Q8_0: 2 byte `d` (fp16) + 32 byte int8 = 34 byte; zoom satu blok Q4_K: 256 bobot, `d`, `dmin`, 12 byte skala, 128 byte nibble = 144 byte. Catatan merah: "dimensi ditulis dari terdalam", "alignment default 32". Diadaptasi dari spesifikasi `ggml/docs/gguf.md` (gambar ulang, bukan salinan diagram spesifikasi).

**G5 — Distilasi: guru, murid, temperature.** Kiri: kotak "guru" besar → logit (4; 2,5; 0,5; −1) → dua bar chart: T = 1 (0,79; 0,18; 0,02; 0,01) dan T = 4 (0,42; 0,29; 0,17; 0,12). Kanan: kotak "murid" kecil → logit (3; 1; 1; 0) → bar T = 4 (0,37; 0,23; 0,23; 0,18). Tengah: "loss = T² · KL(guru ‖ murid)" dengan angka T = 4: 0,430; panah gradien "T(p_murid − p_guru)". Bawah: label keras "kelas 0" sebagai one-hot pembanding dengan teks "label keras tidak tahu bahwa kelas 1 lebih mirip daripada kelas 3". Diadaptasi dari Hinton dkk. (2015).

**G6 — Peta format rilis dan mesin yang membacanya.** Matriks: baris format (BF16 safetensors; FP8 berblok; MXFP4; NVFP4; compressed-tensors w4a16; GGUF Q*/K/IQ; GGUF TQ/PTQ ternary; NF4 bitsandbytes saat dimuat), kolom mesin (llama.cpp/Ollama/LM Studio; vLLM/SGLang/TensorRT-LLM; transformers; bitnet.cpp). Sel diisi centang hanya untuk dukungan yang terdokumentasi: GGUF ↔ llama.cpp dan transformers (`GgufConfig`); MXFP4/NVFP4/FP8/compressed-tensors ↔ vLLM (README vLLM menurut pramuka S3; cek ulang M39); MXFP4 ↔ transformers (`Mxfp4Config`); NVFP4 ↔ transformers (`NVFP4Config`) dan ggml (tipe 40); ternary ↔ bitnet.cpp dan llama.cpp (TQ1_0/TQ2_0/PTQ1_0). Di tepi baris, contoh model: gpt-oss (MXFP4 expert), DeepSeek-V4 (FP4 + FP8), Kimi K3 (MXFP4 QAT), Gemma 4 (QAT q4_0 GGUF, w4a16), Mistral Large 4 (repo NVFP4), DeepSeek-V3 (FP8 128×128). Cap tanggal "24 Des 2026".

**Storyboard video.** Spesifikasi tidak memuat kandidat video (`meta.videos` kosong), jadi tidak ada id `v-…` yang wajib. Usulan opsional untuk builder (bukan kewajiban): "Dari 16 GB ke 4 GB" (±90 detik, 6 adegan): (1) 0–10 s, kartu "Llama 3.1 8B = 8.030.261.248 angka"; (2) 10–25 s, ×16 bit = 16,06 GB, animasi baterai memori penuh; (3) 25–45 s, kisi 4 bit menempel pada histogram bobot (data G1/7.2); (4) 45–60 s, skala per blok dan campuran Q4_K_M → 4,8944 bpw = 4,91 GB; (5) 60–75 s, harga yang dibayar: KLD 0,031 Llama 3 8B vs 0,21 model 260K; (6) 75–90 s, teks greedy fp32 vs 4 bit model 260K berdampingan.

## 9. Kesalahan umum, miskonsepsi & tips debugging

### 9.1 Lima miskonsepsi wajib

1. **"Kuantisasi 4-bit tidak mengurangi mutu sama sekali."** Bantahan bersumber: Llama 3 8B `q4_K_M` menaikkan PPL Wikitext-2 dari 6,2332 ke 6,4071 (+2,8%), KLD 0,031, "Same top p" 91,9% (llama.cpp). Pada model 260K, 4 bit per kanal KL 0,21 dan teks greedy berubah. Klaim "tanpa kehilangan" biasanya berarti "selisih kecil pada satu benchmark tertentu" atau berlaku untuk model yang dilatih dengan QAT. Ukur KL dan tugasmu sendiri.
2. **"Semua bagian model sama pekanya."** Pengukuran §3.1: satu tensor sendirian pada 4 bit per tensor memberi KL 0,0042 (`wo` layer 2) sampai 0,205 (`wk` layer 1), rasio ±49×; embedding/classifier paling peka di hampir semua konfigurasi. Rilis vendor mengikuti logika ini (gpt-oss membiarkan attention, router, embedding, `lm_head` di BF16).
3. **"Model apa pun bisa dijadikan 1-bit setelah dilatih."** Ternary absmean pasca-training pada model 260K: PPL 172–391 dari 3,745. BitNet b1.58 menyamai FP16 karena **dilatih** ternary dari nol (Tabel 1 paper); README llama.cpp memperingatkan kuantisasi ternary bobot sembarang "generally loses accuracy". Konversi model biasa ke ternary butuh training lanjutan dengan banyak token.
4. **"Distilasi sama dengan menyalin bobot."** Yang ditransfer hanya keluaran (distribusi, logit, atau teks); murid boleh berarsitektur lain. Itu sebabnya distilasi bisa dilakukan lewat API tanpa akses bobot, dan itu sebabnya vendor melindunginya dengan ketentuan layanan, ringkasan reasoning, dan deteksi (Anthropic Feb dan Okt 2026).
5. **"Model kecil hanyalah model besar yang dikecilkan."** Sebagian besar SLM dilatih tersendiri dengan token sangat banyak, sering dengan distilasi atau pruning + distilasi (Minitron). Kuantisasi mengecilkan **berkas**, bukan jumlah parameter atau kemampuan. SmolLM2-135M nyaris acak di MMLU (0,243, pengukuran R30) walau berkasnya kecil sekali; kemampuan datang dari parameter dan data, bukan dari format.

### 9.2 Kesalahan lain dan tips debugging

- **Pembulatan berbeda antar bahasa:** `Math.round(-2.5) = -2` tetapi `Math.round(2.5) = 3`; numpy/torch ke genap. Gejala: beda q di sedikit posisi dengan nilai tepat .5. Solusi: fungsi `rne` bersama (§7.0).
- **Menghitung skala dalam float32 di satu sisi dan float64 di sisi lain:** pada bobot 260K tidak muncul beda, tetapi pada vektor buatan dengan nilai di batas bisa. Hitung float64 di kedua sisi.
- **Lupa memasukkan nol ke rentang asimetris:** z bisa negatif atau melebihi qmax, nol tidak terwakili persis. Pakai \(\min(x,0)\), \(\max(x,0)\).
- **Salah sumbu per kanal:** PyTorch `nn.Linear.weight` berbentuk (out, in); per kanal keluaran = reduksi sepanjang dim 1 (satu skala per baris). GGUF/ggml menulis dimensi terbalik.
- **Mengkuantisasi norm atau bias:** jumlahnya kecil, kepekaannya besar; biarkan fp32/bf16.
- **Mengira tipe GGUF yang diminta = tipe yang tersimpan:** fallback dan campuran `_M` mengubah tipe per tensor. Baca berkas dengan `GGUFReader` atau log `llama-quantize`.
- **Membandingkan PPL dari tokenizer, konteks, atau teks berbeda.** Bandingkan hanya pada teks dan pengaturan yang sama; lebih baik KL terhadap model asli.
- **Mengkalibrasi dengan teks evaluasi:** angka terlihat lebih baik dari kenyataan.
- **Mengira GB = GiB:** 4,58 GiB = 4,91 GB.
- **Mengira 4 bit = 4× lebih kecil:** skala dan campuran tipe → ±3,27× untuk Q4_K_M.
- **Distilasi tanpa T²:** gradien soft target mengecil 1/T² dan kalah oleh loss label keras saat digabung.
- **Memakai keluaran API vendor untuk melatih model pesaing:** melanggar ketentuan (OpenAI: "Use Output to develop models that compete with OpenAI"); di modul, distilasi diajarkan dengan guru terbuka atau guru buatan sendiri.

## 10. Bank soal kuis

1. Vektor x = (−1,30; −0,45; 0,07; 0,38; 0,91; 2,40) dikuantisasi asimetris 4 bit (q ∈ 0..15, rentang memuat nol). Berapa skala s?
   - A) 0,1600 · B) 0,2467 · C) 0,3429 · D) 0,4933
   - Jawaban: 1 (B). s = (2,40 − (−1,30))/15 = 3,7/15 = 0,2467. Opsi C adalah skala simetris 2,4/7.
2. Dengan s dan z = 5 dari soal 1, nilai 0,91 menjadi q = ? dan x̂ = ?
   - A) q = 4; x̂ = 0,9867 · B) q = 9; x̂ = 0,9867 · C) q = 9; x̂ = 0,91 · D) q = 8; x̂ = 0,7400
   - Jawaban: 1 (B). round(0,91/0,2467) = round(3,689) = 4, ditambah z = 9; x̂ = 0,2467 × (9 − 5) = 0,9867.
3. Model 8.030.261.248 parameter disimpan Q4_0 (4,5 bpw). Ukuran bobotnya kira-kira?
   - A) 4,02 GB · B) 4,52 GB · C) 8,03 GB · D) 36,1 GB
   - Jawaban: 1 (B). 8,03·10⁹ × 4,5 / 8 = 4,52·10⁹ byte. Opsi A lupa skala blok (4 bpw).
4. Satu blok Q8_0 berisi 32 bobot int8 dan satu skala fp16. Berapa bit per bobot?
   - A) 8,0 · B) 8,25 · C) 8,5 · D) 9,0
   - Jawaban: 2 (C). (32 + 2) byte × 8 / 32 = 8,5 bpw.
5. Mengapa TQ1_0 berukuran 1,6875 bit per bobot, bukan log₂3 ≈ 1,585?
   - A) Karena memakai 2 bit per bobot · B) Karena 5 trit dikemas per byte (1,6 bit) ditambah skala fp16 per 256 bobot · C) Karena ada bit tanda terpisah · D) Karena padding alignment 32 byte
   - Jawaban: 1 (B). 3⁵ = 243 ≤ 256 → 8/5 = 1,6 bit per trit; blok 256 bobot = 54 byte termasuk skala → 1,6875.
6. Loss distilasi T²·KL. Pada T = 4, KL antara distribusi lunak guru dan murid = 0,0269. Nilai loss?
   - A) 0,0067 · B) 0,1076 · C) 0,4304 · D) 0,0269
   - Jawaban: 2 (C). 4² × 0,0269 = 0,4304. Faktor T² menyeimbangkan gradien yang mengecil 1/T².
7. Matriks 2 baris: baris pertama bernilai sekitar ±0,05, baris kedua punya nilai −2,0. Dikuantisasi 4 bit simetris **per tensor**. Apa yang terjadi pada baris pertama?
   - A) Tetap akurat karena 4 bit cukup · B) Semua menjadi 0 karena skala ditentukan oleh nilai −2,0 · C) Menjadi ±1 · D) Terpotong ke ±0,05
   - Jawaban: 1 (B). s = 2,0/7 = 0,286; |0,05/0,286| < 0,5 → q = 0. Skala per kanal menyelesaikannya.
8. Kuantisasi 8 bit per tensor model 260K: PPL 3,759 vs 3,745 asli, tetapi top-1 berubah di 3,2% posisi. Kesimpulan yang tepat?
   - A) PPL cukup; KL tidak perlu · B) Distribusi berubah walau PPL nyaris sama; KL dan kesepakatan top-1 menangkapnya · C) Model rusak · D) Evaluasi salah
   - Jawaban: 1 (B). PPL hanya melihat token benar; KL membandingkan seluruh distribusi.
9. Mengapa kuantisasi ternary pasca-training merusak model 260K, sedangkan BitNet b1.58 3B menyamai FP16?
   - A) BitNet memakai lebih banyak bit · B) BitNet dilatih ternary sejak awal sehingga bobotnya belajar bekerja dengan tiga nilai · C) Model 260K memakai RoPE · D) BitNet tidak punya embedding
   - Jawaban: 1 (B). Paper BitNet b1.58 membandingkan model yang dilatih dari nol; PTQ ternary pada bobot biasa membuang terlalu banyak informasi.
10. Apa yang dilakukan `llama-imatrix --dkl-probe`?
    - A) Melatih ulang model dengan KL · B) Mengukur KL keluaran terhadap model asli bila **satu** tensor saja dikuantisasi (q2_K, atau q4_0 bila baris bukan kelipatan 256) · C) Menghitung perplexity Wikitext · D) Mengubah GGUF ke safetensors
    - Jawaban: 1 (B). Skor "degrade-one delta-KL" ini dipakai `--target-scoring measured` saat memilih campuran tipe untuk `--target-bpw`.
11. gpt-oss menyimpan expert dalam MXFP4 tetapi attention, router, embedding, dan `lm_head` dalam BF16. Alasan paling tepat?
    - A) MXFP4 tidak mendukung matriks persegi · B) Expert adalah hampir seluruh parameter sehingga penghematan terbesar ada di sana, sedangkan bagian kecil yang peka dijaga presisi tinggi · C) BF16 lebih cepat untuk expert · D) Lisensi
    - Jawaban: 1 (B). Presisi per jenis modul: hemat memori di bagian besar, akurasi di bagian kecil yang peka.
12. Anthropic (12 Okt 2026) melaporkan model yang dilatih pada transkrip dengan reasoning yang diringkas mencapai 71,8% SWE-bench Verified vs 80,4% dengan reasoning penuh. Apa makna angka ini untuk anti-distilasi?
    - A) Ringkasan membuat Claude lebih pintar · B) Meringkas reasoning mengurangi nilai transkrip sebagai data distilasi · C) SWE-bench tidak relevan · D) Distilasi tidak mungkin dilakukan
    - Jawaban: 1 (B). Informasi yang ditahan (reasoning penuh) adalah bagian bernilai bagi murid; pertahanan menargetkan bagian itu.

## 11. Latihan & rancangan kode pendamping

### 11.1 Latihan

1. **Hitung tangan lalu buktikan.** Kuantisasi x = (0,12; −0,80; 0,33; 1,45; −0,07; 0,60) secara simetris dan asimetris pada 4 bit. Hitung s, z, q, x̂, galat maksimum, dan bandingkan dengan s/2. Jalankan `code/kuantisasi_dari_nol.py --x 0.12,-0.80,0.33,1.45,-0.07,0.60` untuk memeriksa. (Kunci dihitung oleh skrip; tidak ada training.)
2. **Merancang campuran presisi sendiri (mini `--target-bpw`).** Jalankan `sensitivity_scan` 3 bit per tensor pada model 260K, lalu buat skema: tensor paling peka (emb, wk) 8 bit, sisanya 4 bit per kanal. Hitung bpw rata-rata (bobot-tertimbang jumlah elemen) dan KL; bandingkan dengan 4 bit seragam dan 5 bit seragam. Pertanyaan: apakah campuran mengalahkan seragam pada bpw yang sama? Semua inferensi CPU, beberapa detik.
3. **Temperature dan jumlah data.** Di `lab-distilasi` (atau skrip `distilasi_mainan` yang dibangun ulang builder), bandingkan label keras vs soft label T = 1, 4 dengan 24 dan 240 titik latih. Kapan keunggulan soft label mengecil, dan mengapa?

### 11.2 Berkas proyek dan kode pendamping

**`project/llm_mini/quantize.py`** (pemilik M38; tingkat verifikasi `[dijalankan]` pada model 260K yang dimuat dengan kelas `GPT` preset llama dari M13 — FACTS-RISET: kelas itu mereproduksi logit run.c dengan |Δ| ≤ 8,6·10⁻⁶). Antarmuka yang diusulkan (nama dan signature tetap, agar M39 dan M40 bisa memakainya):

```python
def quantize_tensor(w: torch.Tensor, bits: int, scheme: str = "sym",
                    granularity: str = "channel", block: int = 32) -> tuple[torch.Tensor, dict]:
    """Kembalikan (w_hat, info). scheme: 'sym'|'asym'|'ternary'; granularity: 'tensor'|'channel'|'block'.
    info = {'scale': Tensor, 'zero_point': Tensor|None, 'q': Tensor (int), 'bits_per_weight': float}.
    Hitung dalam float64, pembulatan half-to-even (torch.round)."""
def dequantize(q: torch.Tensor, scale: torch.Tensor, zero_point: torch.Tensor | None = None) -> torch.Tensor: ...
def quantize_model(model: "GPT", bits: int, scheme: str = "sym", granularity: str = "channel",
                   include_embedding: bool = True, skip: tuple[str, ...] = ()) -> "GPT":
    """Salinan model; semua bobot nn.Linear (dan embedding bila diminta) diganti w_hat; norm tidak disentuh."""
@torch.no_grad()
def kl_to_reference(ref: "GPT", quant: "GPT", ids: torch.Tensor) -> float: """KL(P_ref || P_quant) rata-rata per posisi (nats)."""
@torch.no_grad()
def perplexity(model: "GPT", ids: torch.Tensor) -> float: ...
def sensitivity_scan(model: "GPT", ids: torch.Tensor, bits: int = 3, granularity: str = "tensor") -> list[dict]:
    """Satu tensor dikuantisasi pada satu waktu; [{'name', 'numel', 'kl'}], diurutkan menurun."""
def fake_quant_ste(w: torch.Tensor, bits: int = 4) -> torch.Tensor: """w + (Q(w) - w).detach(); untuk demo QAT."""
```
Keluaran yang diharapkan: pada 3 cerita evaluasi lab, `quantize_model(bits=8, granularity='channel')` → KL ≈ 0,00058, PPL ≈ 3,686; `bits=4` per kanal → KL ≈ 0,222, PPL ≈ 4,50; per tensor 4 bit → KL ≈ 2,30 (toleransi beberapa persen karena forward torch vs numpy). `sensitivity_scan(bits=3)` → embedding teratas. Smoke test: `project/tests/test_quantize.py` memeriksa galat ≤ s/2 dan nilai §2.2 persis.

**`code/kuantisasi_dari_nol.py`** `[dijalankan]`: mencetak tabel §2.2 (asim/sim 8, 4, 3 bit), contoh per tensor vs per kanal, contoh ternary absmean (γ = 0,215), tabel memori 8B lima format, contoh loss distilasi T = 1, 2, 4. Antarmuka: `--x` (daftar angka), `--bits`. Keluaran harus sama dengan sidecar `vektor_uji`.

**`code/paritas_kuantisasi.py`** `[dijalankan]` sisi Python: membangkitkan `paritas_vektor.json` berisi (a) vektor 6 angka, (b) vektor dengan nilai tepat di .5 setelah dibagi s (mis. x = (2,5; −2,5; 3,5; −3,5) dengan s = 1) untuk menguji `rne`, (c) matriks `wq` layer 0 dan `w2` layer 0 model 260K; untuk tiap konfigurasi menyimpan q (int) dan x̂ (float64). Sisi JS (`tools/lib-tests/` Fase 0B atau selftest lab) memanggil `LM.quant` pada data yang sama dan membandingkan: q harus identik, |Δx̂| ≤ 1e-12. Hasil R38: float32 vs float64 di Python sudah 0 beda pada bobot nyata.

**`code/gguf_baca.py`** `[dijalankan]` (gguf 0.19.0 kini terpasang di venv): bila belum ada, menulis `stories260K-F32.gguf` dan `stories260K-Q8_0.gguf` kecil dari `stories260K.bin` (resep §4.4), lalu membaca header (magic, versi, jumlah tensor, jumlah KV), metadata (tanpa mencetak 512 token), daftar tensor (nama, tipe, shape GGUF, byte, offset), bpw data, dan cek dekuantisasi Q8_0. Keluaran yang diharapkan = §3.3/§4.4 (454.112 byte, 47 tensor, 19 KV, data mulai 13.920; F32 1.053.984 byte). Peringatan di docstring: berkas contoh belum diuji dengan runtime llama.cpp.

## 12. Video YouTube terverifikasi

Semua lolos `tools/yt-verify.mjs` pada 24 Des 2026 (`ok: true`, playable, embeddable).

| ID | judul persis | kanal | durasi | tanggal | bahasa | bagian | alasan cocok | bukti |
|---|---|---|---|---|---|---|---|---|
| 0VdNflU08yA | Quantization explained with PyTorch - Post-Training Quantization, Quantization-Aware Training | Umar Jamil | 50:54 | 2023-12-11 | Inggris | `s-angka-di-komputer`, `s-ptq`, `s-qat` | representasi int/float, asimetris vs simetris dengan kode, granularitas, kalibrasi, PTQ, QAT | chapter: 03:42 Integer representation, 13:50 Asymmetric vs Symmetric, 34:40 Quantization granularity, 35:49 Post-Training Quantization, 43:05 Training-Aware Quantization |
| mNE_d-C82lI | Which Quantization Method is Right for You? (GPTQ vs. GGUF vs. AWQ) | Maarten Grootendorst | 15:50 | 2023-11-23 | Inggris | `s-format-rilis`, `s-gguf` | membedakan GPTQ, GGUF, AWQ dalam praktik memuat model | timeline: 8:42 GPTQ, 10:29 GGUF, 12:22 AWQ; catatan: API 2023 (transformers v4, AutoGPTQ/AutoAWQ yang kini diarsipkan) |
| 7hMoz9q4zv0 | 1-Bit LLM: The Most Efficient LLM Possible? | bycloud | 14:34 | 2025-06-18 | Inggris | `s-ternary` | sejarah BitNet sampai BitNet b1.58 2B4T | deskripsi menyebut rilis "bitnet b1.58 2B4T" dan sejarah 1-bit LLM; berisi segmen sponsor di awal |
| FIOigevZdDU | Knowledge Distillation Demystified: Techniques and Applications | Snorkel AI | 23:47 | 2024-10-03 | Inggris | `s-distilasi` | guru–murid, metode distilasi untuk NLP/LLM | deskripsi: "transfers knowledge from a large, complex model (the teacher) to a smaller, more efficient model (the student)" |
| 5wnvFoD-vz4 | What is Distillation? \| Geoff Hinton \| AI icons explain AI | Radical Ventures | 1:24 | 2023-12-08 | Inggris | pembuka `s-distilasi` | Hinton sendiri menjelaskan distilasi dengan analogi ulat dan kupu-kupu (klip pendek) | deskripsi: "Consider the relationship between the caterpillar and the butterfly. -- Geoff Hinton" |

Kandidat yang diperiksa tetapi tidak dipilih: `EHVRv-diCus` (ringkasan paper BitNet 7:17, kanal kecil), `OXU42ySErno` (klip 52 detik tentang QAT Gemma 4, kanal tidak dikenal), `NvOds_wEA28` (QAT 5:13, kanal tidak dikenal).

## 13. Referensi

**Paper** (semua halaman abstrak arXiv dibuka; tanggal = v1):
- Jacob, B., Kligys, S., Chen, B., dkk. (2017; CVPR 2018). *Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference.* https://arxiv.org/abs/1712.05877 [dicek]
- Frantar, E., Ashkboos, S., Hoefler, T., Alistarh, D. (2022; ICLR 2023). *GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers.* https://arxiv.org/abs/2210.17323 [dicek]
- Lin, J., Tang, J., Tang, H., dkk. (2023; MLSys 2024 Best Paper). *AWQ: Activation-aware Weight Quantization for LLM Compression and Acceleration.* https://arxiv.org/abs/2306.00978 [dicek]
- Dettmers, T., Pagnoni, A., Holtzman, A., Zettlemoyer, L. (2023). *QLoRA: Efficient Finetuning of Quantized LLMs.* https://arxiv.org/abs/2305.14314 [dicek]
- Dettmers, T., Lewis, M., Belkada, Y., Zettlemoyer, L. (2022; NeurIPS 2022). *LLM.int8(): 8-bit Matrix Multiplication for Transformers at Scale.* https://arxiv.org/abs/2208.07339 [dicek]
- Xiao, G., Lin, J., Seznec, M., dkk. (2022). *SmoothQuant.* https://arxiv.org/abs/2211.10438 [dicek]
- Wang, H., Ma, S., Dong, L., dkk. (2023). *BitNet: Scaling 1-bit Transformers for Large Language Models.* https://arxiv.org/abs/2310.11453 [dicek]
- Ma, S., Wang, H., Ma, L., dkk. (2024). *The Era of 1-bit LLMs: All Large Language Models are in 1.58 Bits.* https://arxiv.org/abs/2402.17764 [dicek; PDF dibaca untuk rumus absmean dan Tabel 1]
- Ma, S., Wang, H., Huang, S., dkk. (2025). *BitNet b1.58 2B4T Technical Report.* https://arxiv.org/abs/2504.12285 [dicek]
- Hinton, G., Vinyals, O., Dean, J. (2015; NIPS 2014 Deep Learning Workshop). *Distilling the Knowledge in a Neural Network.* https://arxiv.org/abs/1503.02531 [dicek; PDF dibaca untuk T² dan angka MNIST]
- Bengio, Y., Léonard, N., Courville, A. (2013). *Estimating or Propagating Gradients Through Stochastic Neurons for Conditional Computation.* https://arxiv.org/abs/1308.3432 [dicek]
- Agarwal, R., Vieillard, N., Zhou, Y., dkk. (2023; ICLR 2024). *On-Policy Distillation of Language Models: Learning from Self-Generated Mistakes.* https://arxiv.org/abs/2306.13649 [dicek]
- Gu, Y., Dong, L., Wei, F., Huang, M. (2023; ICLR 2024). *MiniLLM: On-Policy Distillation of Large Language Models.* https://arxiv.org/abs/2306.08543 [dicek]
- Muralidharan, S., Sreenivas, S. T., Joshi, R., dkk. (2024). *Compact Language Models via Pruning and Knowledge Distillation.* https://arxiv.org/abs/2407.14679 [dicek]
- Kumar, T., Ankner, Z., Spector, B. F., dkk. (2024). *Scaling Laws for Precision.* https://arxiv.org/abs/2411.04330 [dicek]
- Huang, W., Zheng, X., Ma, X., dkk. (2024). *An empirical study of LLaMA3 quantization: from LLMs to MLLMs* (judul versi terbaru). https://arxiv.org/abs/2404.14047 [dicek]
- NVIDIA (2025). *Pretraining Large Language Models with NVFP4.* https://arxiv.org/abs/2509.25149 (dicek R16)

**Dokumentasi dan kode:**
- llama.cpp `tools/quantize/README.md`: https://github.com/ggml-org/llama.cpp/blob/master/tools/quantize/README.md [dicek]
- llama.cpp `tools/imatrix/README.md`: https://github.com/ggml-org/llama.cpp/blob/master/tools/imatrix/README.md [dicek]
- llama.cpp `tools/perplexity/README.md` (scoreboard KLD): https://github.com/ggml-org/llama.cpp/blob/master/tools/perplexity/README.md [dicek]
- `ggml-common.h` (struktur blok): https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-common.h [dicek]
- `ggml.h` (enum tipe): https://github.com/ggml-org/llama.cpp/blob/master/ggml/include/ggml.h [dicek]
- Spesifikasi GGUF: https://github.com/ggml-org/ggml/blob/master/docs/gguf.md [dicek]
- PR #15550 target bpw: https://github.com/ggml-org/llama.cpp/pull/15550 [dicek, metadata API]
- Rilis llama.cpp: https://github.com/ggml-org/llama.cpp/releases [dicek, API]
- Paket `gguf`: https://pypi.org/project/gguf/ [dicek]
- `microsoft/BitNet` README: https://github.com/microsoft/BitNet [dicek]
- Model `microsoft/bitnet-b1.58-2B-4T`: https://huggingface.co/microsoft/bitnet-b1.58-2B-4T [dicek, API]
- Daftar checkpoint QAT Google: https://huggingface.co/api/models?author=google&search=qat [dicek]
- `google/gemma-4-E2B-it`: https://huggingface.co/google/gemma-4-E2B-it [dicek, API]
- transformers 5.27.1 `quantization_config.py`, `quantizers/quantizer_gguf.py` (introspeksi lokal) [dicek]; dokumentasi GGUF transformers https://huggingface.co/docs/transformers/main/en/gguf (tidak dibuka)
- Arsip AutoGPTQ: https://github.com/AutoGPTQ/AutoGPTQ [dicek]; AutoAWQ: https://github.com/casper-hansen/AutoAWQ [dicek]
- PyPI: https://pypi.org/project/llmcompressor/, https://pypi.org/project/gptqmodel/, https://pypi.org/project/auto-round/, https://pypi.org/project/torchao/, https://pypi.org/project/bitsandbytes/, https://pypi.org/project/optimum-quanto/ [dicek]
- Spesifikasi OCP Microscaling v1.0 (dirujuk ggml): https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1-0-spec-final-pdf (tidak dibuka)

**Pernyataan vendor tentang distilasi:**
- Anthropic (23 Feb 2026). *Detecting and preventing distillation attacks.* https://www.anthropic.com/news/detecting-and-preventing-distillation-attacks [dicek]
- Anthropic (12 Okt 2026). *Strengthening our defenses against distillation attacks.* https://www.anthropic.com/news/distillation-defenses [dicek]
- Google Threat Intelligence Group (13 Feb 2026). *GTIG AI Threat Tracker: Distillation, Experimentation, and (Continued) Integration of AI for Adversarial Use.* https://cloud.google.com/blog/topics/threat-intelligence/distillation-experimentation-integration-ai-adversarial-use [dicek]
- OpenAI. *Terms of Use* (berlaku di luar EEA): https://openai.com/policies/row-terms-of-use/ [dicek]
- Bloomberg (12 Feb 2026). *OpenAI Claims DeepSeek Distilled US Models to Gain an Edge.* https://www.bloomberg.com/news/articles/2026-02-12/openai-accuses-deepseek-of-distilling-us-models-to-gain-an-edge (sumber sekunder, tidak dibuka)

**Cara membaca paper ini.**
- *Jacob dkk. (2017).* Baca §2 (skema kuantisasi \(r = S(q - Z)\), mengapa nol harus eksak, perkalian matriks integer) dan §3 (training dengan simulasi kuantisasi). Abaikan detail kernel ARM. Petakan notasi S, Z, q ke s, z, q modul ini.
- *GPTQ (2022).* Mulai dari objektif per layer ‖WX − ŴX‖², lalu gagasan "kuantisasi satu kolom, sebarkan galatnya ke kolom sisa" (warisan OBQ/OBS). Tabel perplexity OPT/BLOOM menunjukkan RTN runtuh di 3 bit sementara GPTQ bertahan; jangan bandingkan angkanya langsung dengan tabel llama.cpp (model dan teks berbeda).
- *BitNet b1.58 (2024).* Baca rumus absmean (persamaan 1–3) dan Tabel 1–2; perhatikan bahwa semua model dilatih dari nol pada data yang sama, sehingga ini bukti "ternary yang dilatih", bukan "ternary pasca-training". Klaim efisiensi energi dan hardware adalah proyeksi penulis.
- *Hinton dkk. (2015).* Baca §2 (temperature, T², limit logit matching) dan §3 (MNIST). Bagian speech dan specialist ensemble boleh dilewati. Pertanyaan pembaca: informasi apa di soft target yang hilang dari label keras?
- *AWQ (2023).* Baca bagian pengamatan "1% bobot penting ditentukan dari aktivasi" dan penurunan skala per kanal; bandingkan dengan importance matrix llama.cpp yang juga memakai statistik aktivasi.

## 14. Glosarium modul

- **Kuantisasi**: memetakan angka presisi tinggi (bobot atau aktivasi) ke himpunan nilai kecil (mis. 16 level untuk 4 bit) dengan skala dan, bila perlu, titik nol; disimpan sebagai kode bilangan bulat + parameter skala.
- **Post-training quantization**: kuantisasi model yang sudah selesai dilatih tanpa melatih ulang; dari RTN sederhana sampai metode berbasis data kalibrasi (GPTQ, AWQ, importance matrix).
- **Quantization-aware training**: training (atau fine-tuning) dengan kuantisasi disimulasikan saat forward dan gradien diteruskan dengan straight-through estimator, agar bobot tetap baik setelah dibulatkan.
- **Bit per bobot**: rata-rata bit penyimpanan per parameter, termasuk skala blok dan campuran tipe (Q4_0 = 4,5; Q4_K_M berkas Llama 3.1 8B = 4,8944).
- **Kuantisasi per kanal**: satu skala (dan titik nol) per baris keluaran matriks, bukan satu untuk seluruh tensor; mencegah baris bernilai kecil terhapus oleh outlier di baris lain.
- **Data kalibrasi kuantisasi**: contoh masukan (teks) yang dilewatkan ke model untuk mengukur statistik aktivasi yang dipakai metode PTQ; tidak melatih bobot.
- **GGUF**: format berkas tunggal llama.cpp/ggml (versi 3) berisi header, metadata kunci–nilai bertipe (termasuk tokenizer), info tensor, dan data tensor teralign dalam banyak tipe kuantisasi.
- **Importance matrix**: statistik aktivasi per tensor dari teks kalibrasi (`llama-imatrix`) yang dipakai `llama-quantize --imatrix` untuk membobot galat kuantisasi; kini juga bisa memuat skor delta-KL per tensor (`--dkl-probe`).
- **NF4**: tipe 4-bit NormalFloat dari QLoRA: 16 nilai dari kuantil distribusi normal yang dinormalisasi ke [−1, 1], dipakai dengan skala absmax per blok 64; bukan format floating point melainkan tabel lookup.
- **Format float 4-bit**: elemen E2M1 (nilai 0; 0,5; 1; 1,5; 2; 3; 4; 6 dengan tanda) dengan skala bersama per blok: MXFP4 (blok 32, skala E8M0, 4,25 bpw) dan NVFP4 (sub-blok 16, skala FP8 UE4M3, 4,5 bpw di ggml).
- **Model ternary**: model yang bobotnya hanya −1, 0, +1 (≈ log₂3 = 1,58 bit) dengan skala per matriks; harus dilatih begitu sejak awal (BitNet b1.58).
- **Knowledge distillation**: melatih model murid meniru keluaran model guru (distribusi, logit, atau teks), bukan hanya label benar; tidak menyalin bobot.
- **Soft label**: distribusi probabilitas guru atas semua kelas/token (sering dilunakkan dengan temperature T > 1) yang dipakai sebagai target murid.
- **Small language model**: model bahasa yang cukup kecil untuk berjalan di satu perangkat konsumen (aturan praktis kursus: ratusan juta sampai beberapa miliar parameter); biasanya dilatih tersendiri, sering dengan distilasi.
- **Pruning**: membuang bobot, neuron, head, atau layer yang kurang penting lalu (biasanya) melatih ulang singkat, sering dengan distilasi (Minitron).

Istilah tambahan (tidak dimiliki modul lain menurut OWNERSHIP.md per 24 Des 2026, dicek saat lint):
- **Skala kuantisasi**: jarak antar level kisi s; galat pembulatan ≤ s/2.
- **Titik nol**: kode bilangan bulat z yang mewakili 0,0 persis pada kuantisasi asimetris.
- **Round-to-nearest (RTN)**: PTQ paling sederhana: bulatkan tiap bobot ke level terdekat tanpa data kalibrasi.
- **k-quant**: keluarga tipe GGUF bersuper-blok 256 dengan skala sub-blok terkuantisasi (Q2_K … Q6_K).
- **i-quant**: keluarga tipe GGUF IQ* berbasis tabel/kisi kode non-seragam, biasanya dipakai bersama importance matrix.
- **Straight-through estimator**: aproksimasi gradien yang memperlakukan fungsi pembulatan sebagai identitas saat backward.
- **Degrade-one delta-KL**: KL keluaran terhadap model asli bila hanya satu tensor dikuantisasi; skor kepekaan per tensor di llama.cpp.
- **Absmean**: skala BitNet b1.58 = rata-rata nilai mutlak bobot matriks.
- **Distillation attack**: istilah vendor (Anthropic, Google) untuk ekstraksi kemampuan model lewat API secara melanggar ketentuan, untuk melatih model lain.

## 15. Catatan ketidakpastian & koreksi

**Belum terverifikasi atau sengaja tidak ditulis sebagai fakta.**
1. Rumus persis importance matrix llama.cpp (umum disebut "rata-rata kuadrat aktivasi per kolom") tidak saya baca dari kode atau PR #4861; catatan menulisnya sebagai "statistik aktivasi".
2. NVFP4 versi NVIDIA disebut memakai skala FP32 tingkat tensor di samping skala UE4M3 per 16 elemen; saya hanya membaca struktur ggml (skala per 16, 4,5 bpw). Skala tingkat-tensor belum dicek.
3. Aturan persis campuran Q4_K_M (tensor mana yang dinaikkan ke Q6_K) belum dibaca dari `llama-quant.cpp`; yang pasti hanya rata-rata 4,8944 bpw dan contoh README.
4. Tanggal rilis dan klaim mutu checkpoint QAT Gemma 4 belum dibaca (hanya daftar repo API). Arti "E2B" pada Gemma 4 belum dicek.
5. Kemasan U8 BitNet 2B4T sebagai 4 bobot per byte adalah anggapan yang cocok dengan "2.4B" README, bukan dibaca dari kode.
6. Rilis BitNet-embedding (pramuka S3: 20 Jul 2026) tidak saya verifikasi.
7. Isi memo OpenAI ke House Select Committee hanya dari media; tidak dikutip sebagai pernyataan resmi.
8. Daftar format yang didukung vLLM berasal dari pramuka S3 (README vLLM), belum dibuka ulang; G6 menandainya untuk dicek M39.
9. Perangkat uji tabel kecepatan README `llama-quantize` tidak tercantum di bagian yang dibaca.
10. Berkas GGUF stories260K yang kita tulis belum dijalankan dengan `llama-cli`; `GgufConfig` belum diuji ujung-ke-ujung.
11. Lab distilasi adalah kasus terbaik yang dirancang (guru berada dalam keluarga model murid); angka tidak boleh digeneralisasi.
12. Angka tabel GPTQ/AWQ tidak dikutip (hanya abstrak dibaca).
13. NVFP4 MMLU-pro 62,58% vs 62,62% (FP8): dari R16; tidak terbaca ulang oleh verifikator 24 Des 2026 (12B dan 10T token terkonfirmasi di abstrak).
14. Nilai Llama 2 7B pada tabel perbandingan llama.cpp (KLD q4_K_M 0,0127, q2_K 0,109, q8_0 0,00037; PPL rasio 1,0142) tidak terbaca ulang oleh verifikator; "Same top p" q4_K_M 94,665% vs 91,901% dan semua nilai Llama 3 8B di tabel yang sama terkonfirmasi.
15. Versi transformers yang pertama memuat `GgufConfig` belum dicek; yang pasti kelas ini ada di 5.27.1 (introspeksi).
16. Per 24 Des 2026 sudah ada rilis titik yang lebih baru daripada model di tabel §2.5: `deepseek-ai/DeepSeek-V4.1-Flash` (dibuat 10 Sep 2026), `deepseek-ai/DeepSeek-V4.1-Flash-1214` (12 Des 2026), `moonshotai/Kimi-K3.1-Pro` (2 Nov 2026) menurut API Hugging Face. Format bobotnya belum dicek; builder jangan menyebut DeepSeek-V4 atau Kimi K3 sebagai "terbaru".

**Koreksi terhadap spesifikasi, FOUNDATION-SPEC, dan pramuka.**
- Spesifikasi `lab-kuantisasi-nyata`: pada model 260K, 4 bit **per tensor** sudah merusak (PPL 36,7); "4 bit mulai terlihat" hanya benar untuk skala per kanal. Default lab wajib per kanal; 3 bit rusak bahkan per kanal.
- Spesifikasi `lab-sensitivitas-layer` ("satu layer pada satu waktu"): granularitas per tensor (36 batang) lebih informatif; per layer tetap tersedia. Default 3 bit per tensor (pada 4 bit per kanal selisih terlalu kecil untuk terlihat).
- FOUNDATION-SPEC §3.2 `LM.quant(model, {bits, perChannel, scheme})`: usulkan opsi `target` ('all'/'linear'), skema `'ternary'`, pembulatan `rne`, dan statistik keluaran (§7.0).
- Pramuka S3 §5.3 menyebut 25 kelas konfigurasi kuantisasi di transformers 5.27.1; introspeksi: 26 kelas di modul, 25 diekspor di level atas (`VptqLayerConfig` tidak).
- Pramuka S3 §5.1 hanya menyebut build harian llama.cpp; kini ada juga rilis bersemver (v1.2.0, 16 Des 2026) di samping build b13683.
- Pramuka S4 §5b menaruh video Umar Jamil di "Kuantisasi (M34)" (penomoran lama); kini M38.
- `transformers.GgufConfig` (meta.fns) memang ada di 5.27.1, tetapi kelas ini baru; tutorial v4 hanya memakai argumen `gguf_file`.
- Koreksi verifikator (24 Des 2026): laporan GTIG bertanggal 13 Feb 2026 menurut halaman blog (catatan awal menulis 12 Feb); kutipan README `llama-imatrix` diganti dengan teks persisnya; baris iq1_S di tabel KLD diberi label imatrix WT 1m.

**Koreksi dari build dan review M38 (26 Des 2026).**
- Tidak ada angka riset yang salah. Forward torch (`llm_mini`) dan JavaScript (LM) mereproduksi numpy §7 sampai digit tercetak: KL 8 bit per kanal 0,000579 (PPL 3,6857); 4 bit per kanal KL 0,22201; 4 bit per tensor PPL 36,7109; ternary per kanal PPL 187,2178 (riset 187,2179, beda pembulatan). Histogram bin 30–33 layer 0 dan kurtosis layer 1 (12,46628) identik.
- §7.0 menyarankan `LM.quant` untuk lab. Saat build, mode per tensor `LM.quant` memakai satu skala untuk bobot bertumpuk kelima layer (4 bit per tensor KL 2,745 dan PPL 58,77, bukan 2,296 dan 36,71), dan `asym` tidak memaksa rentang memuat 0. Orchestrator memperbaikinya 26 Des 2026: kini identik (selisih 0) dengan kuantizer modul untuk sym/asym × tensor/kanal 4 bit (lihat FOUNDATION-SPEC §3.2).
- §7.3 memperkirakan 36 × 3 forward "beberapa detik" di JS. Terukur di Chrome ±14–16 detik per konfigurasi 36 tensor (±0,3–0,4 detik per forward 594 token); lab menampilkan nilai praterhitung lalu menggantinya satu per satu.
- Rasio kepekaan maks/min pada set lab (3 cerita): 50,1× untuk 4 bit per tensor (wk1/wo2) dan 73,9× untuk 3 bit per tensor (emb/wv0). Riset menulis ±49× dan 69,9× dari set 12 cerita. Halaman memakai angka set lab.
- Diverifikasi builder 26 Des 2026: opsi KV cache llama.cpp `-ctk/--cache-type-k` dan `-ctv/--cache-type-v` (f32, f16, bf16, f8_e4m3, q8_0, q4_0, q4_1, iq4_nl, q5_0, q5_1; default f16) dari README tools/server, memenuhi janji M17; contoh resmi `--target-bpw`. `GGMLQuantizationType` di gguf 0.19.0 juga tidak memuat Q2_0 dan F8_E4M3 (riset hanya menyebut PTQ1_0).
- Latihan 38.2 (pengukuran baru): emb + semua wk 8 bit dan sisanya 4 bit per kanal memberi 4,880 bpw dan KL 0,136. Lebih baik dari 4 bit seragam (4,217 bpw, KL 0,222), tetapi per bit kalah dari 5 bit seragam (5,217 bpw, KL 0,041).
- Review (62 fakta, 3 salah, semua pembulatan): tabel galat kisi 4-bit embedding NF4 per tensor 0,118 → 0,117, layer 0 NF4 0,159 → 0,158, layer 3 INT4 0,225 → 0,224 (sidecar 0,117491/0,158492/0,224478); petunjuk lab kisi "±82% bobot" → "85,0% bobot layer 0". Orchestrator mengisi KLD baris FP16 tabel Llama 3 8B dengan 0,0006 (README llama.cpp: 0,000551 ± 0,000002, hanya akibat logit acuan disimpan sebagai bilangan bulat 16-bit).

### Log verifikasi (24 December 2026)

Verifikator independen. Lint awal `ok: true` (0 error). Hitungan ulang di `.work/scratch/verifikasi-M38/` (`check1.py` angka dan introspeksi, `check2.py` PyPI/GitHub/HF/arXiv, `check3.py` forward numpy independen model 260K, hanya inferensi).

| # | klaim | putusan | sumber | perubahan |
|---|---|---|---|---|
| 1 | Llama 3.1 8B = 8.030.261.248 parameter | benar | API HF `meta-llama/Llama-3.1-8B` (BF16) | — |
| 2 | Q4_K_M 4,8944 bpw / 4,58 GiB; Q2_K 3,1593; Q3_K_M 3,9960; IQ1_S 2,0042; tabel 32,1 → 4,9 GB, 280,9 → 43,1, 1.625,1 → 249,1 | benar | README `tools/quantize` master | — |
| 3 | Ukuran blok dan bpw (Q2_K 84 B … Q6_K 210 B, IQ4_XS 136, TQ1_0 54, TQ2_0 66, PTQ1_0 28/128, MXFP4 17/32, NVFP4 36/64, Q1_0 18/128, Q2_0 18/64), `kvalues_fp4`, tabel IQ4_NL | benar | `ggml-common.h` master (static_assert, `QK1_0 128`, `QK_PTQ1_0 128`, `QK_NVFP4 64`) | — |
| 4 | Id tipe MXFP4 39, NVFP4 40, Q1_0 41, Q2_0 42, F8_E4M3 43, PTQ1_0 143 | benar | `ggml.h` master | — |
| 5 | llama.cpp v1.2.0 (16 Des 2026), build b13683 (24 Des 2026) | benar | GitHub API releases | — |
| 6 | PR #15550 di-merge 23 Nov 2026; `--target-bpw/-size/-scoring/-exclude`, `--state-file` default `<model>-<hash>.bpw_state`, `--max-buffer-size` 8192 | benar | GitHub API + README quantize | — |
| 7 | PTQ1_0: fallback Q4_0/F16, "generally loses accuracy", "five trits per byte …"; contoh `--tensor-type attn_v=q5_k`, `--output-tensor-type q5_k` | benar | README quantize | — |
| 8 | `--dkl-probe`: KL satu tensor ke q2_K, atau q4_0 bila baris bukan kelipatan 256 | benar | README imatrix | — |
| 9 | Kutipan README imatrix tentang `output.weight`/`token_embd.weight` | kurang tepat: kutipan diparafrasekan; `token_embd` hanya bila embedding diikat | README imatrix (`--process-output`) | kutipan dan syarat diperbaiki (§2.3) |
| 10 | Scoreboard Llama 3 8B: revisi f364eb6f, CUDA, RTX 4090, Wikitext-2; PPL/KLD q8_0 … iq2_XXS; q4_K_M imatrix 0,028152; q2_K imatrix 1k–10m 0,331–0,337 | benar | README perplexity | — |
| 11 | iq1_S (imatrix) 58,10 / 2,211 | benar tetapi tidak lengkap: baris WT 1m; WT 10m = 60,69 | README perplexity | label diperjelas (§2.11) |
| 12 | BF16 vs FP16: PPL rasio 1,000404, Same top p 99,739% | benar | README perplexity | — |
| 13 | Llama 2 7B vs Llama 3 8B, q4_K_M Same top p 94,7% vs 91,9% | benar; nilai KLD Llama 2 tidak terbaca ulang | README perplexity | §15 butir 14 |
| 14 | GPTQ 2210.17323 (31 Okt 2022, ICLR 2023); 175B ±4 jam GPU, 3–4 bit | benar | arXiv abs + API | — |
| 15 | AWQ 2306.00978 (1 Jun 2023, MLSys 2024 Best Paper); "1% salient weights", dari aktivasi | benar | arXiv abs | — |
| 16 | BitNet b1.58 Tabel 1 (700M 12,33/12,87; 1,3B 11,25/11,29; 3B 10,04/9,91, 7,89/2,22 GB (3,55×), 5,07/1,87 ms; 3,9B 9,62) | benar | arXiv HTML 2402.17764 | — |
| 17 | BitNet 2B4T: 2504.12285 v1 16 Apr 2025; MIT; BF16 328.775.680 + U8 521.011.200 | benar | arXiv API, API HF | — |
| 18 | Hinton dkk. 9 Mar 2015: kutipan 1/T² dan T²; MNIST 67/146/74 pada T = 20 | benar | ar5iv 1503.02531 | — |
| 19 | Anthropic 23 Feb 2026: >16 juta, ±24.000 akun, >20.000 akun satu proxy, kutipan CoT dan "legitimate training method", fingerprinting | benar | anthropic.com/news | — |
| 20 | Anthropic 12 Okt 2026: 90–99%, 71,8% vs 80,4% SWE-bench Verified, akun sejak 31 Agu 2026, FPR < 0,1%, 10–100× | benar | anthropic.com/news/distillation-defenses | — |
| 21 | Google GTIG 12 Feb 2026 | salah tanggal: halaman menulis February 13, 2026; kutipan benar | cloud.google.com blog GTIG | dikoreksi di §0, §2.9, §6, §13, Fakta lintas modul |
| 22 | OpenAI: "Use Output to develop models that compete with OpenAI" | benar | openai.com/policies/row-terms-of-use | — |
| 23 | transformers 5.27.1: `GgufConfig(gguf_file=None, dequantize=False)`, 26 kelas `*Config` (25 level atas), nilai `QuantizationMethod`, signature kartu tambahan, `bnb_4bit_quant_type='fp4'`, `llm_int8_threshold=6.0`, `quantizer_gguf` (is_trainable/serializable False, compileable True, peringatan "Dequantizing the whole model"), `GGUF_MIN_VERSION` 0.10.0 | benar | introspeksi venv | — |
| 24 | gguf 0.19.0 (PyPI 6 Mei 2026); signature `GGUFWriter`/`GGUFReader`; `gguf.quants` tanpa PTQ1_0 | benar | PyPI JSON + introspeksi | — |
| 25 | llmcompressor 0.16.0 (17 Des 2026, Apache 2.0), gptqmodel 7.15.0 (16 Des), auto-round 0.17.0 (26 Nov), bitsandbytes 0.51.0 (11 Des, MIT), torchao 0.18.0 (3 Agu), optimum-quanto 0.2.7 (6 Mar 2025), trl 1.20.0 | benar | PyPI JSON | — |
| 26 | AutoGPTQ diarsipkan 11 Apr 2025, AutoAWQ 11 Mei 2025 | benar | banner GitHub + API `archived` | — |
| 27 | Checkpoint QAT Gemma 4 (E2B, E4B, 12B, 26B-A4B, 31B; q4_0-gguf, q4_0-unquantized, w4a16-ct, mobile-*), seri QAT Gemma 3; gemma-4-E2B-it 5.123.178.051, Apache-2.0, 2 Mar 2026 | benar | API HF | — |
| 28 | Preset SLM (SmolLM2-135M, Qwen3-0.6B 751.632.384 tersimpan, SmolLM3-3B, Phi-4-mini MIT); gpt-oss-20b BF16 1.804.459.584 + U8 19.110.297.600; repo HF1BitLLM ada | benar | API HF | — |
| 29 | Kumar dkk. (7 Nov 2024): kutipan, >465 run, ≤1,7B; Minitron: <3% data, ≤40× lebih sedikit token; GKD/MiniLLM ICLR 2024; 18 arXiv ID beserta tanggal v1 dan penulis | benar | arXiv abs + API | — |
| 30 | NVFP4: 12B, 10T token; MMLU-pro 62,58% vs 62,62% | sebagian: 12B/10T benar; angka MMLU-pro tidak terbaca ulang | arXiv abs 2509.25149 | atribusi R16 di §2.7; §15 butir 13 |
| 31 | 5 video (`0VdNflU08yA`, `mNE_d-C82lI`, `7hMoz9q4zv0`, `FIOigevZdDU`, `5wnvFoD-vz4`): judul, kanal, durasi, tanggal | benar | `tools/yt-verify.mjs` (ok, playable, embeddable) | — |
| 32 | Konvensi nama GGUF (sidecar `mmproj`/`mtp`, contoh Grok) | benar | `ggml/docs/gguf.md` | — |
| 33 | Hitungan ulang: tabel kuantisasi 6 angka (asim/sim 8, 4, 3 bit), per tensor vs per kanal (100% / 5,6%), memori 8B lima format, loss distilasi T = 1/2/4, γ ternary, log₂3, E2M1, NF4, vektor uji `nearest`, label galat G2 | benar | `check1.py` | — |
| 34 | Vektor uji `lab-distilasi` (soft label x₀; akurasi/KL/‖W‖ label keras, soft T = 1 dan 4, campuran; batas Bayes 0,64197) | benar, direproduksi persis | `check1.py` (GD mainan < 1 detik) | — |
| 35 | Vektor uji `lab-kuantisasi-nyata` (PPL ref 3,6940; 8 konfigurasi KL/PPL/top-1) dan `lab-sensitivitas-layer` (wk1 0,1886; emb 0,1853; wo2 0,0038; emb 3 bit per kanal 0,2523) | benar, direproduksi persis dengan forward independen | `check3.py` (inferensi) | — |
| 36 | Kimi K3 dibuat 13 Jun 2026; DeepSeek-V4 arXiv 2606.19348 ada | benar; sudah ada rilis titik lebih baru (V4.1-Flash, K3.1-Pro) | API HF, arXiv | §15 butir 16 |

### Fakta lintas modul
- Llama 3.1 8B di GGUF: Q4_K_M 4,8944 bpw = 4,58 GiB, Q8_0 8,5008 bpw = 7,95 GiB, F16 16,0005 bpw = 14,96 GiB; FP32 32,1 GB → Q4_K_M 4,9 GB — README tools/quantize llama.cpp master, 2026-12-24
- Llama 3 8B vs FP16 (Wikitext-2, revisi f364eb6f): KLD q8_0 0,001355, q6_K 0,005452, q4_K_M 0,031273 (imatrix 0,028152), q4_0 0,071940, q2_K 0,445132; PPL FP16 6,2332 → q4_K_M 6,4071 — README tools/perplexity llama.cpp, 2026-12-24
- Llama 3 8B lebih peka kuantisasi daripada Llama 2 7B: q4_K_M KLD 0,0313 vs 0,0127, PPL rasio 1,0282 vs 1,0142 — README tools/perplexity llama.cpp, 2026-12-24
- bpw tipe GGUF dari struktur blok: Q8_0 8,5; Q4_0 4,5; Q4_K 4,5; Q5_K 5,5; Q6_K 6,5625; Q3_K 3,4375; Q2_K 2,625; IQ4_XS 4,25; MXFP4 4,25; NVFP4 4,5; TQ2_0 2,0625; PTQ1_0 1,75; TQ1_0 1,6875; Q1_0 1,125 — ggml-common.h llama.cpp master, 2026-12-24
- Id tipe ggml baru: MXFP4 39, NVFP4 40, Q1_0 41, Q2_0 42, F8_E4M3 43, PTQ1_0 143 — ggml.h llama.cpp master, 2026-12-24
- llama.cpp: rilis stabil v1.2.0 (2026-12-16), build b13683 (2026-12-24); `--target-bpw`/`--target-size` di-merge 2026-11-23 (PR #15550); `llama-imatrix --dkl-probe` mengukur degrade-one delta-KL — GitHub API + README, 2026-12-24
- GGUF: magic "GGUF", versi 3, alignment default 32, dimensi tensor ditulis dari yang terdalam (embedding (512, 64) → [64, 512]) — ggml/docs/gguf.md + gguf 0.19.0 [mesin], 2026-12-24
- Paket `gguf` 0.19.0 (PyPI 2026-05-06) dipasang ke venv kursus oleh R38; dry-run hanya menambah 1 paket — mesin, 2026-12-24
- transformers 5.27.1: 26 kelas `*Config` kuantisasi (25 di level atas); `GgufConfig(gguf_file=None, dequantize=False)` membiarkan bobot dalam blok GGUF dan mendekuantisasi seluruh model bila paket `kernels` tidak ada; butuh `gguf` ≥ 0.10.0 — introspeksi [mesin], 2026-12-24
- stories260K, semua 36 matriks 2D, simetris: 8 bit per kanal KL 0,00059 / PPL 3,743 (asli 3,745); 4 bit per kanal KL 0,211 / PPL 4,49; 4 bit per tensor KL 2,33 / PPL 36,8; ternary absmean PPL 172–391 (40 cerita korpus260k, 7.896 token) — inferensi numpy [mesin], 2026-12-24
- stories260K: kepekaan satu tensor (4 bit per tensor) berkisar KL 0,0042 (wo layer 2) sampai 0,205 (wk layer 1), embedding 0,192; 81–85% bobot layer di |w| < 0,25·absmax, kurtosis 5–12,5 — [mesin], 2026-12-24
- Paritas kuantisasi: `Math.round(-2.5) = -2`, `Math.round(2.5) = 3`, numpy/torch membulatkan ke genap; float32 vs float64 memberi 0 kode berbeda pada 259.328 bobot stories260K — [mesin], 2026-12-24
- AutoGPTQ diarsipkan 2025-04-11, AutoAWQ 2025-05-11; llmcompressor 0.16.0 (2026-12-17), gptqmodel 7.15.0 (2026-12-16), auto-round 0.17.0 (2026-11-26), torchao 0.18.0 (2026-08-03), optimum-quanto 0.2.7 (2025-03-06) — GitHub + PyPI, 2026-12-24
- Hinton dkk. 2015: gradien soft target berskala 1/T² sehingga dikali T²; MNIST guru 67 galat, murid 146, murid distilasi (T = 20) 74 — arXiv 1503.02531 (PDF), 2026-12-24
- BitNet b1.58 Tabel 1: 3B PPL 9,91 vs LLaMA 10,04, memori 2,22 vs 7,89 GB, latensi 1,87 vs 5,07 ms; absmean γ = rata-rata |W| — arXiv 2402.17764, 2026-12-24
- BitNet b1.58 2B4T: MIT, 4T token, API HF BF16 328.775.680 + U8 521.011.200, README "2.4B parameters" — HF API + github.com/microsoft/BitNet, 2026-12-24
- Google merilis checkpoint QAT resmi Gemma 4 (E2B, E4B, 12B, 26B-A4B, 31B) dalam varian `qat-q4_0-gguf`, `qat-q4_0-unquantized`, `qat-w4a16-ct`, dan `qat-mobile-*` — API Hugging Face, 2026-12-24
- Anthropic 2026-02-23: DeepSeek, Moonshot, MiniMax >16 juta percakapan lewat ±24.000 akun palsu; 2026-10-12: data terpanen turun 90–99%, reasoning diringkas 71,8% vs 80,4% SWE-bench Verified, preserved thinking untuk akun sejak 2026-08-31 — anthropic.com/news, 2026-12-24
- Google GTIG 2026-02-13 menyebut "distillation attacks" (model extraction) sebagai pencurian IP yang melanggar ketentuan Google — cloud.google.com blog GTIG, 2026-12-24
- OpenAI Terms of Use melarang "Use Output to develop models that compete with OpenAI" — openai.com/policies/row-terms-of-use, 2026-12-24
