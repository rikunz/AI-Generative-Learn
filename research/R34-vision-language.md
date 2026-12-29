# R34 — Vision–Language Models
> Riset swarm • Tanggal: 2026-12-24 • Modul: modules/m34-vision-language/ • Status: final

## 0. Ringkasan untuk builder

1. **Satu gagasan inti:** LLM tidak "melihat". Gambar dipotong menjadi patch, tiap patch menjadi vektor, vektor itu diproyeksikan ke dimensi embedding LLM, lalu disisipkan di tempat token placeholder `<image>`. Terbukti di mesin: pada SmolVLM-256M, hidden state layer 0 di 64 posisi `<image>` **identik** dengan keluaran connector (selisih maksimum 0,0) [dijalankan].
2. **Aha moment 1 (biaya):** satu gambar 512×512 di SmolVLM-256M = **64 token** tanpa ubin, tetapi **1.088 token** dengan ubin default (gambar diperbesar ke sisi panjang 2.048, dipotong 16 ubin + 1 gambar global). Bahkan thumbnail 300×200 menjadi 832 token. Di Qwen3.5 gambar 4K = 8.160 token. Di Claude tier resolusi tinggi, 3840×2160 = 4.784 token [dijalankan + dokumen vendor].
3. **Aha moment 2 (ruang yang sama, wilayah berbeda):** spesifikasi menyebut "setelah projector, patch gambar menempati ruang yang sama dengan kata". Diukur: dimensinya sama (576), tetapi **norma token gambar rata-rata 146,6 vs 3,10 untuk embedding kata (±47×)**, dan cosine token gambar ke kata mana pun paling tinggi hanya **0,188**. Token gambar tidak "berubah menjadi kata"; LLM belajar membacanya. Di layer akhir, logit lens pada sel matahari membaca "sun" dan pada sel pintu membaca "door". Lab 3D harus menunjukkan kedua fakta ini dengan jujur (koreksi spesifikasi, §15).
4. **Aha moment 3 (bisa mendeskripsikan ≠ bisa menghitung):** SmolVLM-256M menjawab benar "a house and the sun", menolak "cat" dan mengiyakan "house" (gaya POPE), membaca nilai batang B = 7, tetapi menghitung **7 titik biru sebagai 6** dan **gagal membaca "HALO 2026"** tanpa ubin; dengan ubin (1.088 token) ia membacanya. Ini bahan langsung untuk miskonsepsi wajib ke-4 [dijalankan].
5. **Kontrastif (CLIP vs SigLIP):** loss CLIP = rata-rata dua cross-entropy (baris dan kolom) atas `cos × exp(t)`; SigLIP = jumlah log-sigmoid per sel dengan label +1/−1, `logits = t·cos + b`, inisialisasi `t′ = log 10`, `b = −10`. Vektor uji batch 3 dihitung dan cocok dengan R28 (0,776024) [dijalankan].
6. **Zero-shot nyata:** CLIP ViT-B/32 LAION (MIT) mengklasifikasi 7 gambar sintetis buatan sendiri dengan label Inggris 7/7, tetapi label Indonesia hanya 5/7 ("rumah dan matahari" → "lingkaran merah"). Pelajaran: data latih menentukan bahasa yang dipahami; SigLIP 2 dirilis sebagai encoder multilingual [dijalankan + abstrak arXiv].
7. **Tiga pola penghubung:** (a) encoder → projector MLP/linear → LLM (LLaVA, SmolVLM, Qwen, Gemma 4, Mistral); (b) resampler/Q-Former dengan query terlatih (BLIP-2, Flamingo); (c) cross-attention ke fitur gambar (Flamingo). Pola (a) mendominasi semua checkpoint 2026 yang dibuka di riset ini.
8. **Projector itu kecil:** SmolVLM 7.077.888 parameter (satu Linear 12.288 → 576; 2,76% model), Qwen3.5-0.8B 12.588.544 (MLP 2 layer), Gemma 4 E2B 1.179.648 (satu Linear), Mistral Small 3.2 35.652.608 — semuanya eksak dari instansiasi `meta` [introspeksi].
9. **Resolusi dinamis + kompresi:** pola 2026 = patch 14–16 px, gabung 2×2 (`spatial_merge_size` 2: Qwen3.5/Qwen4, GLM-5.4, MiniMax-M3, Mistral/Pixtral) atau pooling 3×3 (Gemma 4, anggaran 70/140/280/560/1.120 soft token) atau pixel shuffle 4×4 (SmolVLM). Rumus `smart_resize` Qwen cocok persis dengan processor resmi pada 11 ukuran uji.
10. **M-RoPE:** teks memakai ID t = h = w (setara RoPE 1D); token gambar memakai t tetap, h = baris, w = kolom. Diukur dengan kode Qwen3.5: 6 token gambar (kisi 2×3) hanya memakan 3 ID posisi, teks sesudahnya lanjut dari 7, `rope_deltas` = −3 [dijalankan].
11. **Encoder-free kini nyata di model rilis:** Gemma 4 12B Unified (Apache-2.0) tidak punya vision tower; patch mentah 48×48×3 = 6.912 angka masuk `LayerNorm → Linear(6912→3840)` + embedding posisi 2D + proyeksi; jalur visi total 49.922.304 parameter (0,42% model). Kartu model: "encoder-free … projecting raw image patches … through lightweight linear layers".
12. **Dokumen dan video mahal** karena teks rapat butuh resolusi tinggi dan video mengalikan token per frame dengan fps × durasi. Penekan: kompresi token (merge, pooling), kompresi temporal (Qwen menggabung 2 frame), anggaran per item (Gemini `media_resolution`), video agentic (Gemini: klaim vendor hingga 88% lebih hemat), "optical compression" (DeepSeek-OCR: presisi OCR 97% pada kompresi < 10×, ±60% pada 20×).
13. **Halusinasi visual** diukur dengan CHAIR (caption), POPE (tanya ya/tidak keberadaan objek), HallusionBench (GPT-4V 31,42% akurasi pasangan pertanyaan), AMBER, MMHal-Bench. Untuk dokumen: DocVQA, ChartQA, CharXiv, OCRBench v2, OmniDocBench (dipakai kartu Gemma 4, Des 2026).
14. **Lab paling bernilai:** `lab-patch-token` (langsung terasa biayanya) dan `lab-atensi-lintas-modal` (kata "sun" memuncak di sel (0,6), tepat di wilayah matahari; "house" lebih bising). Keduanya memakai aset nyata kecil dan vektor uji di §7.
15. **Jebakan teknis terbesar:** (a) `AutoModelForVision2Seq` sudah **tidak ada** di transformers 5.27.1, pakai `AutoModelForImageTextToText`; (b) venv tanpa torchvision → processor otomatis memakai kelas `…ImageProcessorPil`, tetapi `AutoProcessor` Gemma 4 **gagal** karena video processor butuh torchvision; (c) attention eager + ubin = 17 × 12 head × 1024² × 4 byte = **855.638.016 byte** di satu layer encoder → pakai `do_image_splitting=False` untuk ekstraksi attention.
16. **Model tertutup:** yang dinyatakan resmi hanya cara menghitung token dan batas resolusi (Anthropic `⌈w/28⌉·⌈h/28⌉`; OpenAI patch 32 px × multiplier 1,2; Gemini tabel `media_resolution`). Arsitektur visi GPT-6.x, Claude, dan Gemini 4 tidak diungkap; setiap klaim lain = spekulasi.

## 1. Urutan pengajaran yang direkomendasikan

Total ±165 menit. Peta anatomi: sorot `seg-embedding` (token gambar masuk di sini) dan `seg-mixer` (attention membaca token gambar).

| # | Anchor | Isi | Lab / gambar | Menit |
|---|---|---|---|---|
| 0 | (pembuka) | Pertanyaan pemandu; demo: foto → deretan 64 vektor → jawaban "a house and the sun". Tiga miskonsepsi pembuka sebagai kuis cepat. | — | 5 |
| 1 | `s-gambar-jadi-token` | Piksel → patch → embedding patch (konvolusi stride p = Linear per patch); posisi; ViT ringkas (CLS, encoder, keluaran per patch); hitung \((H/p)(W/p)\). | G1, `lab-patch-token` | 20 |
| 2 | `s-encoder-visi` | Encoder visi dilatih kontrastif: matriks pasangan, loss softmax (CLIP) vs sigmoid (SigLIP) dengan vektor uji batch 3; zero-shot; mengapa VLM memakai encoder ini; modality gap. | G3, `lab-kemiripan-gambar-teks` | 25 |
| 3 | `s-projector` | Tiga pola: MLP/linear, resampler (query terlatih), cross-attention; hitung parameter projector; apa yang dilatih di tiap tahap (LLaVA: tahap 1 projector saja, tahap 2 projector + LLM). Bukti nyata: token gambar di layer 0 = keluaran connector; norma dan cosine. | G2, `lab-projector-3d` | 25 |
| 4 | `s-resolusi-kompresi` | Resolusi tetap vs dinamis; ubin (InternVL 1,5, SmolVLM); gabung 2×2, pooling 3×3, pixel shuffle; tabel jumlah soft token dari konfigurasi resmi 2026; harga per gambar. | G4, `lab-patch-token` (preset), `lab-anggaran-gambar` | 20 |
| 5 | `s-posisi-visual` | Posisi 1D yang dipaksakan pada gambar; RoPE 2D/aksial (Pixtral); M-RoPE (t, h, w) dengan contoh ID posisi nyata; interleaved M-RoPE (Qwen3-VL, Qwen3.5); timestamp teks untuk video. | G5 | 15 |
| 6 | `s-native-encoder-free` | Multimodal sebagai bawaan model besar 2026 (semua flagship terbuka yang dicek bertipe `…ForConditionalGeneration` dengan `vision_config`); Fuyu/EVE → Gemma 4 12B Unified; kompromi: biaya training, kompresi, skor. | G6 | 15 |
| 7 | `s-dokumen-video` | Dokumen: teks rapat, tabel, grafik, resolusi dan ubin, "optical compression"; video: sampling frame, kompresi temporal, mode agentic. Hitung token video. | `lab-anggaran-gambar` | 15 |
| 8 | `s-halusinasi-visual` | Grounding visual dan peta attention (dengan batas tafsir M10); halusinasi objek, salah hitung, salah baca teks; benchmark CHAIR, POPE, HallusionBench, AMBER, MMHal-Bench; probe nyata dari SmolVLM. | `lab-atensi-lintas-modal` | 15 |
| 9 | `s-peta-vlm` | Peta model pada 24 Des 2026: terbuka (ukuran, lisensi, encoder, skema token) dan tertutup (yang dinyatakan resmi saja). | tabel dari sidecar `peta_vlm` | 10 |

Alasan urutan: biaya token (bagian 1) dirasakan dulu sebelum training kontrastif agar pembaca tahu apa yang dikompres nanti; `lab-atensi-lintas-modal` ditaruh di `s-halusinasi-visual` karena perannya sebagai alat **grounding** (kata ↔ wilayah gambar) dan sekaligus contoh batas tafsir. Tidak ada anchor tambahan; subbagian "Di dalam LLM: apa yang terjadi pada token gambar" masuk di akhir `s-projector`.

Tautan lintas modul (1–2 kalimat saja): attention, cross-attention, dan peta attention → M10 (`Cross-attention` milik M10); RoPE → M11; InfoNCE umum dan embedding multimodal untuk retrieval → M28; halusinasi umum, kalibrasi, abstain → M30; kompresi temporal pada **generasi** video (istilah milik M36) → M36; audio dan omni → M35; aksi robot → M37; logit lens → M41.

## 2. Penjelasan konsep inti

### 2.1 Gambar menjadi token (`s-gambar-jadi-token`)

**Intuisi.** LLM hanya menerima deretan vektor berdimensi d. Teks menjadi vektor lewat tabel embedding. Gambar tidak punya "kata", jadi kita membuat "kata" sendiri: potong gambar menjadi kotak kecil (patch), lalu ubah tiap kotak menjadi satu vektor. Seperti membaca mozaik ubin satu per satu dari kiri atas ke kanan bawah.

**Definisi formal.** Gambar \(X \in \mathbb{R}^{H \times W \times C}\) dipotong menjadi \(N = (H/p)(W/p)\) patch berukuran \(p \times p \times C\). Tiap patch diratakan menjadi vektor \(x_i \in \mathbb{R}^{p^2 C}\), lalu diproyeksikan linear:
$$ z_i = E\,x_i + b + e^{\text{pos}}_i, \qquad E \in \mathbb{R}^{D \times p^2 C} $$
Di kode, proyeksi ini ditulis sebagai `Conv2d(C, D, kernel_size=p, stride=p)`: konvolusi dengan stride sama dengan kernel **tepat sama** dengan Linear yang dipakai pada tiap patch secara terpisah. ViT (Dosovitskiy dkk., 2020) lalu menjalankan Transformer encoder biasa atas \(N\) vektor itu (ditambah token `[CLS]` pada ViT klasik). Abstraknya: "a pure transformer applied directly to sequences of image patches can perform very well on image classification tasks" [abstrak arXiv 2010.11929, dicek].

**Penurunan jumlah patch.** Kisi patch punya \(H/p\) baris dan \(W/p\) kolom, jadi \(N = \frac{H}{p}\cdot\frac{W}{p} = \frac{HW}{p^2}\). Menggabungkan blok \(m \times m\) patch tetangga menjadi satu token membagi jumlahnya dengan \(m^2\):
$$ N_{\text{token}} = \frac{H}{p\,m}\cdot\frac{W}{p\,m} $$
Untuk gabung 2×2 (\(m = 2\)), jumlah token tinggal seperempat; untuk pixel shuffle 4×4 SmolVLM, seperenambelas.

**Contoh angka (wajib: tiga resolusi, p = 16, gabung 2×2).** Semua dicek dengan `Qwen2VLImageProcessorPil` resmi (Qwen3.5/Qwen4 memakai p = 16, m = 2).

| Resolusi | Patch \((H/p)(W/p)\) | Token sesudah 2×2 | Catatan |
|---|---|---|---|
| 512 × 512 | 32 × 32 = 1.024 | 256 | tidak di-resize |
| 1024 × 768 | 64 × 48 = 3.072 | 768 | tidak di-resize |
| 1920 × 1080 | 120 × 68 = 8.160 | 2.040 | tinggi dibulatkan ke 1.088 (kelipatan 32) |

Pembanding: CLIP ViT-B/32 memakai gambar tetap 224 × 224 dan p = 32 → 7 × 7 = 49 patch + 1 `[CLS]` = 50 token encoder, apa pun ukuran aslinya [dijalankan: `pixel_values` (7, 3, 224, 224)].

**Satu gambar setara berapa kata?** Teks Indonesia di tokenizer Qwen3.5 rata-rata 1,460 token per kata (FACTS-RISET, NTREX). Jadi 2.040 token gambar Full HD di Qwen3.5 ≈ 1.400 kata Indonesia, kira-kira tiga halaman. Ini aha pertama `lab-patch-token`.

**ViT secara ringkas (cukup untuk modul ini).** Keluaran encoder adalah satu vektor per patch (plus `[CLS]`). Untuk klasifikasi, ViT memakai `[CLS]`; untuk VLM, yang dipakai adalah **semua vektor patch** (sering dari layer terakhir atau beberapa layer, mis. DeepStack Qwen3-VL "leverages multi-level ViT features" [abstrak 2511.21631, dicek]). Struktur blok encoder sama dengan M12 (pre-LN, attention dua arah tanpa causal mask, MLP).

**Miskonsepsi.** "VLM melihat gambar seperti manusia." Yang diterima LLM adalah deretan vektor; urutan baris-mayor (raster) dan posisi 2D harus disuntikkan secara eksplisit (§2.5). Di SmolVLM, token ke-k mewakili blok 4×4 patch di baris \(\lfloor k/8 \rfloor\), kolom \(k \bmod 8\) (diverifikasi dengan memasukkan indeks patch ke fungsi `pixel_shuffle` resmi) [dijalankan].

### 2.2 Encoder visi dan training kontrastif (`s-encoder-visi`)

**Intuisi.** Kita punya ratusan juta pasangan (gambar, caption) dari web. Daripada melatih model menebak kategori tetap, latih dua encoder agar vektor gambar dan vektor caption pasangannya **berdekatan**, sedangkan pasangan yang salah **berjauhan**. Setelah itu, mengklasifikasi cukup dengan membandingkan vektor gambar dengan vektor teks setiap label.

**Definisi.** Untuk batch \(n\) pasangan, encoder gambar \(f\) dan teks \(g\) menghasilkan vektor ternormalisasi \(x_i = f(I_i)/\lVert f(I_i)\rVert\), \(y_j = g(T_j)/\lVert g(T_j)\rVert\). Matriks kemiripan \(S_{ij} = x_i \cdot y_j\) (cosine). Diagonal = pasangan positif; sel lain = negatif dalam batch (konsep umum InfoNCE milik M28).

**Loss softmax (CLIP; Radford dkk., 2021).** Pseudo-code paper (Gambar 3), dicek dari PDF arXiv 2103.00020v1:
```text
logits = np.dot(I_e, T_e.T) * np.exp(t)
labels = np.arange(n)
loss_i = cross_entropy_loss(logits, labels, axis=0)
loss_t = cross_entropy_loss(logits, labels, axis=1)
loss   = (loss_i + loss_t)/2
```
Dalam rumus, dengan \(s = e^{t}\):
$$ \mathcal{L}_{\text{CLIP}} = \frac{1}{2n}\sum_{i=1}^{n}\left[-\log\frac{e^{s S_{ii}}}{\sum_{j} e^{s S_{ij}}} - \log\frac{e^{s S_{ii}}}{\sum_{j} e^{s S_{ji}}}\right] $$
Suku pertama: untuk gambar i, caption mana yang benar (softmax per baris); suku kedua: untuk caption i, gambar mana yang benar (per kolom). Paper: temperatur τ diinisialisasi setara 0,07 dan dibatasi agar skala logit tidak lebih dari 100; batch 32.768; data 400 juta pasangan (dicek di PDF). Checkpoint LAION yang dipakai lab punya `logit_scale.exp()` = 100,0 persis (skala di batas atas) [dijalankan].

**Loss sigmoid (SigLIP; Zhai dkk., 2023).** Algoritma 1 paper, dicek dari PDF arXiv 2303.15343v4:
```text
t = exp(t_prime)
logits = dot(zimg, ztxt.T) * t + b
labels = 2 * eye(n) - ones(n) # -1 with diagonal 1
l = -sum(log_sigmoid(labels * logits)) / n
```
$$ \mathcal{L}_{\text{SigLIP}} = -\frac{1}{n}\sum_{i=1}^{n}\sum_{j=1}^{n}\log\sigma\big(z_{ij}\,(t\,S_{ij} + b)\big), \qquad z_{ij} = \begin{cases}+1 & i=j\\-1 & i\neq j\end{cases} $$
Setiap sel menjadi soal "cocok atau tidak" yang berdiri sendiri; tidak ada normalisasi atas seluruh baris. Paper: "the sigmoid loss operates solely on image-text pairs and does not require a global view of the pairwise similarities for normalization" dan bisa memperbesar batch sekaligus "performing better at smaller batch sizes" [abstrak, dicek]. Inisialisasi: \(t' = \log 10\) dan \(b = -10\), supaya di awal hampir semua pasangan diprediksi "tidak cocok" (sesuai prior: dari \(n^2\) sel, hanya \(n\) yang positif). Implementasi `SiglipModel` di transformers 5.27.1 sama: `logits_per_text * logit_scale.exp() + logit_bias`, lalu `logsigmoid(m1_diag1 * logits)` [introspeksi source].

**Contoh hitung wajib: batch 3.** Pakai matriks mainan yang sama dengan R28 agar konsisten:
$$ S = \begin{pmatrix}0{,}9 & 0{,}2 & 0{,}1\\ 0{,}3 & 0{,}8 & 0{,}4\\ 0{,}0 & 0{,}5 & 0{,}7\end{pmatrix} $$
*Softmax, skala s = 1.* Baris 1: \(e^{0,9}=2{,}4596\), \(e^{0,2}=1{,}2214\), \(e^{0,1}=1{,}1052\); jumlah 4,7862; \(p_{11}=0{,}5139\); \(-\ln p_{11}=0{,}6657\). Rata-rata tiga baris = 0,776024 (sama dengan R28). Kolom 1: \(e^{0,9}\), \(e^{0,3}=1{,}3499\), \(e^{0}=1\); jumlah 4,8095; \(p_{11}=0{,}5114\); \(-\ln = 0{,}6706\). Rata-rata tiga kolom = 0,775789. **Loss CLIP = (0,776024 + 0,775789)/2 = 0,775906.**
*Softmax, s = 10:* baris 0,051241; kolom 0,034830; rata-rata **0,043035**. *s = 100:* < 10⁻⁶ (diagonal sudah jauh di atas sel lain).
*Sigmoid, t = 10, b = −10.* Logit \(10S - 10\) = [[−1, −8, −9], [−7, −2, −6], [−10, −5, −3]]. Peluang "cocok" diagonal: σ(−1) = 0,26894; σ(−2) = 0,11920; σ(−3) = 0,04743 → loss sel diagonal 1,31326; 2,12693; 3,04859. Sel negatif hampir nol (0,00034; 0,00012; 0,00091; 0,00248; 0,00005; 0,00672). Jumlah ÷ 3 = **2,166461**. Dengan t = 10, b = −5: 0,466818; t = 1, b = 0: 2,030857.
*Pelajaran angka:* loss sigmoid di awal didominasi pasangan positif yang belum "cocok"; menggeser b ke atas cepat menurunkannya. Pada loss softmax, menaikkan skala membuat loss turun drastis bila diagonal sudah terbesar di barisnya. Semua angka [dijalankan: `F.cross_entropy` dan `F.logsigmoid` di torch 2.16].

**Zero-shot classification.** Untuk K label, tulis teks "a red circle", "a blue square", …, hitung \(y_k\), lalu \(p(k \mid I) = \mathrm{softmax}_k(s\,x\cdot y_k)\). Model tidak pernah dilatih dengan label itu; ia hanya membandingkan vektor. Paper CLIP: "we match the accuracy of the original ResNet-50 on ImageNet zero-shot without needing to use any of the 1.28 million training examples it was trained on" [abstrak, dicek]. Diukur di lab (7 gambar sintetis buatan sendiri): label Inggris 7/7 benar, label Indonesia 5/7 (§7.3).

**Mengapa VLM memakai encoder kontrastif?** Vektor patch encoder ini sudah "selaras bahasa": ia dilatih agar bermakna bagi teks. Projector cukup memetakan ulang, bukan mengajari visi dari nol. Contoh: SmolVLM memakai encoder bergaya SigLIP base (config `use_base_siglip: true`, 12 layer, 768-d, patch 16, 512 px); Qwen3.5/Qwen4 dan Gemma 4 31B memakai encoder 27 layer 1.152-d (dimensi khas SigLIP so400m; tafsiran dari config, kartu Gemma 4 menyebut ±550M parameter encoder). SigLIP 2 (2025) menambah "captioning-based pretraining, self-supervised losses … and online data curation" dan "much better multilingual understanding" [abstrak 2502.14786, dicek].

**Modality gap.** Liang dkk. (2022): vektor dua modalitas pada model kontrastif menempati wilayah terpisah ("cone"), disebabkan inisialisasi dan optimisasi kontrastif, dan jaraknya dipengaruhi temperatur [abstrak 2203.02053, dicek]. Di lab ini terlihat: cosine diagonal CLIP hanya 0,33–0,42, bukan mendekati 1, walau peringkatnya benar.

**Miskonsepsi.** "Cosine 0,36 berarti model ragu." Yang menentukan adalah peringkat dan skala: dengan skala 100, selisih 0,36 vs 0,25 sudah memberi peluang ≈ 1. Lalu: "SigLIP memberi peluang yang bisa dibandingkan antar-gambar." Lebih tepat: sigmoid memberi skor per pasangan tanpa normalisasi baris, jadi peluang tidak harus berjumlah 1.

### 2.3 Projector: menjembatani ke LLM (`s-projector`)

**Intuisi.** Encoder menghasilkan vektor berdimensi \(d_v\) (mis. 768), LLM mengharapkan \(d_t\) (mis. 576 atau 5.120). Butuh "adaptor colokan" yang mengubah bentuk dan makna vektor visi menjadi sesuatu yang bisa dibaca LLM.

**Tiga pola (G2).**
1. **Linear/MLP, token gambar disisipkan ke deretan input** (LLaVA, 2304.08485: "connects a vision encoder and LLM"; LLaVA-1.5, 2310.03744: "CLIP-ViT-L-336px with an MLP projection" dan "the fully-connected vision-language cross-modal connector … is surprisingly powerful and data-efficient") [abstrak, dicek]. Semua checkpoint 2026 yang dibuka di riset ini memakai pola ini, sering didahului penggabungan patch.
2. **Resampler / Q-Former: sejumlah query terlatih membaca fitur gambar lewat attention dan mengeluarkan token dalam jumlah tetap.** BLIP-2 (2301.12597): "a lightweight Querying Transformer" yang menjembatani "off-the-shelf frozen pre-trained image encoders and frozen large language models" [dicek]. Flamingo memakai Perceiver Resampler. Keunggulan: jumlah token tetap (mis. 32 atau 64) apa pun resolusinya; kelemahan: detail halus (teks kecil) mudah hilang.
3. **Cross-attention di dalam LLM** (Flamingo, 2204.14198): token teks tetap di deretan, dan layer cross-attention tambahan membaca fitur gambar; abstrak menyebut tujuan "bridge powerful pretrained vision-only and language-only models" dan menangani "arbitrarily interleaved visual and textual data" [dicek]. Panjang konteks LLM tidak bertambah oleh token gambar, tetapi arsitektur LLM berubah. Mekanisme cross-attention sendiri: M10.

**Hitungan wajib: parameter projector MLP dua layer.** MLP \(d_{in} \to d_h \to d_t\) dengan bias:
$$ P = \underbrace{d_{in} d_h + d_h}_{\text{layer 1}} + \underbrace{d_h d_t + d_t}_{\text{layer 2}} $$
*Contoh nyata Qwen3.5-0.8B* (config `vision_config`: hidden 768, `spatial_merge_size` 2, `out_hidden_size` 1.024). Gabung 2×2 menumpuk 4 vektor 768-d menjadi \(d_{in} = 3.072\); \(d_h = 3.072\); \(d_t = 1.024\):
- layer 1: 3.072 × 3.072 + 3.072 = 9.440.256
- layer 2: 3.072 × 1.024 + 1.024 = 3.146.752
- LayerNorm(768) sebelum merge: 2 × 768 = 1.536
- **total 12.588.544** = persis jumlah `model.visual.merger` dari instansiasi `meta` [introspeksi].
*Contoh LLaVA-1.5 7B* (dihitung dari rumus, dimensi dari paper: CLIP ViT-L/14-336 1.024-d → Vicuna 4.096-d, MLP dua layer): 1.024 × 4.096 + 4.096 + 4.096 × 4.096 + 4.096 = 4.198.400 + 16.781.312 = **20.979.712** [aturan rumus; checkpoint LLaVA tidak dibuka].
*Pembanding (semua [introspeksi], transformers 5.27.1):* SmolVLM-256M satu Linear 12.288 → 576 tanpa bias = 7.077.888 (12.288 = 768 × 16 karena pixel shuffle 4×4); Gemma 4 E2B Linear 768 → 1.536 = 1.179.648; Gemma 4 31B Linear 1.152 → 5.376 = 6.193.152; Qwen4-35B-A3B MLP 4.608 → 4.608 → 2.048 + LN = 30.679.808; Mistral Small 3.2 = RMSNorm 1.024 + patch merger Linear 4.096 → 1.024 (4.194.304) + Linear 1.024 → 5.120 (5.242.880) + Linear 5.120 → 5.120 (26.214.400) = 35.652.608.

**Apa yang dilatih di tiap tahap (resep umum).** LLaVA (paper dan survei turunannya): tahap 1 *alignment* — encoder dan LLM beku, hanya projector yang dilatih pada pasangan gambar–caption; tahap 2 *visual instruction tuning* — encoder beku, projector + LLM dilatih pada data instruksi multimodal (data instruksi dibangkitkan dengan "language-only GPT-4" [abstrak 2304.08485, dicek]). LLaVA-1.5: 1,2 juta data publik, "~1 day on a single 8-A100 node" untuk 13B [abstrak, dicek]. Model 2025–2026 cenderung melatih encoder juga (Qwen2.5-VL: "training a native dynamic-resolution Vision Transformer (ViT) from scratch" [abstrak 2502.13923, dicek]) dan melatih multimodal sejak pretraining (§2.6). Kode training ditulis, tidak dijalankan (kebijakan kursus).

**Di dalam LLM: apa yang terjadi pada token gambar (diukur di SmolVLM-256M, gambar `rumah_matahari`, tanpa ubin, 64 token).**
- Layer 0: hidden state di posisi `<image>` = keluaran connector persis (selisih 0,0). Token gambar adalah **soft token**: vektor kontinu yang tidak ada di tabel vocabulary.
- Norma: token gambar rata-rata 146,636 (min 84,296; maks 289,217); embedding vocabulary rata-rata 3,103 (median 3,058).
- Cosine token gambar ke 49.280 embedding vocabulary: rata-rata maksimum per token 0,158, maksimum global 0,188; tetangga terdekat berupa potongan acak ("ureth", "pinephrine"). Pembanding: cosine dua token teks acak rata-rata 0,442; antar-token gambar 0,651.
- Per layer (rata-rata cosine posisi gambar vs posisi teks sesudah gambar): L0 −0,009 → L5 0,377 → L10 0,420 → L15 0,332 → L20 0,327 → L25 0,401 → L30 (sesudah norm akhir) 0,142; cosine teks–teks pada layer yang sama 0,148 → 0,446 → 0,467 → 0,451 → 0,475 → 0,485 → 0,279. Artinya di layer tengah representasi kedua modalitas jauh lebih searah daripada di input.
- Logit lens di posisi gambar layer 30: kebanyakan token fungsi ("\n", "of"), tetapi sel (1,6) → "sun", (2,5) → "sun", (4,2) dan (5,2) → "house", (5,3) → "door" (tepat sel pintu), (0,1) dan (0,3) → "yellow" (posisi salah: langit). Ini sejalan dengan temuan Neo dkk. (2024) pada LLaVA bahwa informasi objek terlokalisasi di token gambar yang bersesuaian, dan menghapus token itu menurunkan akurasi identifikasi objek "by over 70%" [abstrak 2410.07149, dicek]. Logit lens sendiri dibahas di M41.
Semua [dijalankan], skrip §4.4, revisi model `d039ab0d4b9311b617e8ffec1d06c8464364aeb3`.

**Miskonsepsi.** "Projector menerjemahkan gambar menjadi kata." Tidak: hasilnya soft token di wilayah lain ruang embedding. "Projector besar dan mahal dilatih." Tidak: 1–36 juta parameter, < 3% model.

### 2.4 Resolusi dan kompresi token (`s-resolusi-kompresi`)

**Resolusi tetap.** CLIP dan LLaVA-1.5 me-resize setiap gambar ke persegi tetap (224 atau 336). Murah dan sederhana, tetapi dokumen A4 atau tangkapan layar lebar kehilangan detail dan rasio aspek.

**Ubin (tiling).** Gambar besar dipotong menjadi beberapa ubin beresolusi encoder, plus satu thumbnail global. InternVL 1,5: "tiles ranging from 1 to 40 of 448×448 pixels according to the aspect ratio and resolution … supports up to 4K resolution input" [abstrak 2404.16821, dicek]. SmolVLM (aturan yang cocok dengan kelima pengukuran kita): sisi panjang diskalakan ke 2.048 (naik maupun turun), sisi lain dibulatkan ke atas ke kelipatan 512, tiap ubin 512 → 64 token, ditambah 1 gambar global 512 → 64 token. 512² → 4 × 4 + 1 = 17 ubin = 1.088 token; 1024 × 768, 1920 × 1080, dan 300 × 200 → 4 × 3 + 1 = 13 ubin = 832 token [dijalankan].

**Resolusi dinamis (native).** Qwen2-VL memperkenalkan "Naive Dynamic Resolution … process images of varying resolutions into different numbers of visual tokens" [abstrak 2409.12191, dicek]. Rumus `smart_resize` (transformers 5.27.1, `image_processing_pil_qwen2_vl.py`): bulatkan H dan W ke kelipatan \(f = p \cdot m = 32\); bila luas > `max_pixels`, kecilkan dengan \(\beta = \sqrt{HW/\text{max}}\) dan bulatkan ke bawah; bila < `min_pixels`, besarkan dan bulatkan ke atas. Qwen3.5 `preprocessor_config.json`: `shortest_edge` 65.536 (= min piksel → minimal 64 token) dan `longest_edge` 16.777.216 (= maks piksel → maksimal 16.384 token per gambar). Rumus ini cocok persis dengan processor resmi pada 11 ukuran uji (§7.1).

**Kompresi token visual.** Tiga cara yang terlihat di config 2026:
- *Gabung patch 2×2 lewat MLP* (`spatial_merge_size` 2: Qwen3.5, Qwen4, GLM-5.4, MiniMax-M3, Mistral Small 3.2 / Large 4).
- *Pooling 3×3* (Gemma 4: `pooling_kernel_size` 3, `patch_size` 16; anggaran `max_soft_tokens` ∈ {70, 140, 280, 560, 1.120}, default 280; satu soft token mewakili 48 × 48 px).
- *Pixel shuffle / space-to-depth 4×4* (SmolVLM `scale_factor` 4; Llama 4 Scout `pixel_shuffle_ratio` 0,5 → 144 token per ubin 336 px, dihitung dari config).
- Riset 2025–2026 memindahkan kompresi ke **dalam** ViT agar attention encoder juga lebih murah: LLaVA-UHD v3 "Progressive Visual Compression" dan v4 "intra-ViT early compression" [abstrak 2511.21150, 2605.08985, dicek].

**Contoh Gemma 4 (anggaran 280).** 512 × 512: target piksel = 280 × 9 × 16² = 645.120; faktor \(\sqrt{645.120/262.144} = 1{,}5687\) → sisi ideal 803 → dibulatkan ke bawah ke kelipatan 48 = 768 → 48 × 48 patch = 2.304 → ÷ 9 = **256 soft token** (gambar diperbesar dari 512 ke 768). 1920 × 1080 → 264 token; 1024 × 768 → 266 [dijalankan dengan `Gemma4ImageProcessorPil`].

**Biaya.** Token gambar dibayar sebagai token input. Snapshot 24 Des 2026 untuk 1.000 gambar 1920 × 1080: Claude Opus 5.6 (tier resolusi tinggi, 2.691 token, $4/1M) = $10,76; GPT-6.3 Astra (`detail: high`, 2.448 token, $8/1M) = $19,58; Gemini Carbon (default 1.120 token, $4/1M) = $4,48. Hanya input; protokol dan mutu tidak setara, jangan dibaca sebagai peringkat (§5).

**Miskonsepsi.** "Gambar hampir gratis dalam konteks." Satu gambar Full HD = 1.120–2.691 token di API frontier, setara ±770–1.840 kata Indonesia (÷ 1,46 token per kata). "Resolusi lebih tinggi selalu lebih baik." Gemini sendiri menyarankan PDF di `medium` karena mutu OCR "typically saturates at `medium`" [dokumen media resolution, dicek].

### 2.5 Posisi 2D dan 3D (`s-posisi-visual`)

**Masalah.** Jika 2.040 token gambar diberi posisi 1D 0, 1, 2, …, maka patch tepat di bawah patch ke-5 berjarak 120 posisi (satu baris penuh), sedangkan patch di ujung kanan baris yang sama hanya berjarak beberapa posisi. Attention dengan RoPE 1D (M11) memperlakukan jarak itu secara keliru, dan video menambah sumbu ketiga (waktu).

**RoPE 2D/aksial (di encoder).** Separuh pasangan frekuensi diputar menurut baris, separuh menurut kolom. Encoder Pixtral di Mistral memakai rope aksial (S2; config Mistral Small 3.2 punya `rope_theta` di `vision_config`).

**M-RoPE (di LLM).** Qwen2-VL: "Multimodal Rotary Position Embedding (M-RoPE), facilitating the effective fusion of positional information across text, images, and videos" [abstrak, dicek]. Setiap token punya tiga ID posisi \((t, h, w)\). Pasangan frekuensi rotary dibagi tiga kelompok; kelompok t diputar dengan ID t, kelompok h dengan ID h, kelompok w dengan ID w:
$$ \text{RoPE}_{\text{M}}(q, (t,h,w)) = \big[R(\theta_{1..k_t}\,t)\;\|\;R(\theta_{k_t+1..k_t+k_h}\,h)\;\|\;R(\theta_{\dots}\,w)\big]\,q $$
- Token teks: \(t = h = w = \) indeks biasa → identik dengan RoPE 1D, jadi kemampuan teks tidak berubah.
- Token gambar: \(t\) tetap, \(h\) = offset + baris, \(w\) = offset + kolom.
- Token video: \(t\) naik per kelompok frame.
- Teks sesudah gambar: mulai dari (ID maksimum sebelumnya + 1), bukan dari jumlah token.

**Contoh nyata (dijalankan dengan `Qwen3_5Model.get_rope_index`, config Qwen3.5-0.8B).** Deret: 3 token teks, `<vision_start>`, 6 token gambar (kisi patch 1 × 4 × 6 → 1 × 2 × 3 sesudah gabung 2×2), `<vision_end>`, 2 token teks:
```text
t: [0, 1, 2, 3, 4, 4, 4, 4, 4, 4, 7, 8, 9]
h: [0, 1, 2, 3, 4, 4, 4, 5, 5, 5, 7, 8, 9]
w: [0, 1, 2, 3, 4, 5, 6, 4, 5, 6, 7, 8, 9]
rope_deltas = -3
```
13 token hanya memakai ID 0–9: enam token gambar menghabiskan 3 ID (4, 5, 6), jadi posisi "hemat" 3. Pada gambar 2.040 token (kisi 34 × 60), gambar hanya memakan 60 ID, bukan 2.040.

**Pembagian frekuensi di config 2026.** Qwen3.5/Qwen3.8/Qwen4: `mrope_section` [11, 11, 10], `mrope_interleaved` true, `partial_rotary_factor` 0,25, `head_dim` 256 → 64 dimensi berputar = 32 pasangan = 11 + 11 + 10. GLM-5.4: [8, 12, 12], `partial_rotary_factor` 1,0. "Interleaved" berarti kelompok t, h, w diselang-seling di seluruh spektrum frekuensi alih-alih tiga blok berurutan; Qwen3-VL menyebutnya "enhanced interleaved-MRoPE for stronger spatial-temporal modeling" [abstrak 2511.21631, dicek]. Untuk waktu video, Qwen2.5-VL memakai "absolute time encoding" dan Qwen3-VL beralih ke "explicit textual timestamp alignment" [abstrak, dicek].

**Miskonsepsi.** "M-RoPE memberi tiga embedding posisi terpisah yang dijumlahkan." Tidak ada penjumlahan: yang dibagi adalah pasangan dimensi Q/K yang diputar.

### 2.6 Multimodal native dan tanpa encoder (`s-native-encoder-free`)

**Multimodal native sebagai bawaan.** Di cache proyek ada 16 checkpoint dengan `vision_config`; selain SmolVLM (VLM khusus) dan Llama 4 Scout (2025), ke-14 lainnya (Qwen3.5 0.8B dan 397B, Qwen3.8-27B, Qwen4-35B-A3B, Gemma 4 E2B/26B A4B/31B, Mistral Small 3.2, Mistral Large 4, Kimi K3, MiniMax-M3, Step-5-Preview, GLM-5.4, DeepSeek-V4.1-Flash) adalah flagship atau model umum, bukan varian "-VL" terpisah. Qwen3.5-0.8B, model Qwen terkecil, pun bertipe `Qwen3_5ForConditionalGeneration` dengan encoder visi. Istilah "multimodal native" di modul ini berarti: kemampuan visi dilatih sebagai bagian dari model utama (bukan adaptor yang ditempel belakangan) dan dirilis dalam checkpoint yang sama. Seberapa dini data multimodal masuk ke pretraining hanya bisa dikutip bila laporan teknis menyebutnya; config tidak membuktikannya.

**Encoder-free.** Alih-alih ViT terpisah, patch piksel mentah diproyeksikan langsung ke embedding LLM, dan decoder yang sama belajar visi.
- Fuyu-8B (Adept, 2023) dan EVE (2406.11832) adalah perintis. EVE: "direct training without encoders results in slow convergence and large performance gaps" lalu memberi resep "Bridging vision-language representation inside one unified decoder" [abstrak, dicek]. EVEv2 (2502.06788): encoder-free "rapidly narrowing the performance gap" [abstrak, dicek].
- **Gemma 4 12B Unified** (repo dibuat 2026-05-23, Apache-2.0) adalah model rilis besar pertama yang dicek di riset ini dengan desain ini. Bukti tiga lapis: (1) kartu model: "eliminates these encoders entirely, projecting raw image patches and audio waveforms directly into the LLM's embedding space through lightweight linear layers"; tabel properti: Vision Encoder Parameters "-" (E2B/E4B ±150M, 31B ±550M); (2) config: `Gemma4UnifiedForConditionalGeneration`, `vision_config` tanpa layer, `model_patch_size` 48, `num_soft_tokens` 280; (3) introspeksi kelas: `patch_ln1` LayerNorm(6.912) → `patch_dense` Linear(6.912 → 3.840) → `patch_ln2` → `pos_embedding` (1.120, 2, 3.840) → `pos_norm` → `embedding_projection` Linear(3.840 → 3.840). Total 49.922.304 parameter. Tafsiran shape: 6.912 = 48 × 48 × 3 piksel; `pos_embedding` berdimensi tengah 2 konsisten dengan tabel posisi terpisah untuk sumbu x dan y (tafsiran, belum dibaca dari laporan teknis).

**Komprominya (yang bisa dibuktikan dan yang belum).**
- *Kompresi:* encoder + merge bisa meringkas sebelum masuk LLM; Gemma 4 12B Unified tetap memakai anggaran 280 soft token (48 px per token), jadi biaya konteks per gambar setara saudaranya.
- *Biaya training:* tanpa encoder praterlatih, decoder harus belajar visi dari data (EVE: konvergensi lambat).
- *Skor (kartu Gemma 4, model instruksi):* MMMU Pro 76,9% (31B dengan encoder) vs 69,1% (12B Unified) vs 52,6% (E4B dengan encoder); OmniDocBench 1.5 jarak edit rata-rata 0,131 / 0,164 / 0,181 (lebih kecil lebih baik). Ukuran model berbeda, jadi efek "tanpa encoder" tidak bisa dipisahkan dari efek ukuran.
- *Klaim vendor:* "reducing multimodal latency and allowing the entire model to be fine-tuned in one pass" (dinyatakan resmi; belum ada pengukuran pihak ketiga yang dicek).

**Miskonsepsi.** "Encoder visi wajib ada." Gemma 4 12B Unified membuktikan sebaliknya pada model rilis. Namun "encoder-free selalu lebih baik" juga belum terbukti.

### 2.7 Dokumen dan video (`s-dokumen-video`)

**Mengapa dokumen sulit.** Satu halaman A4 rapat bisa memuat 500–800 kata (aturan praktis); huruf 10 pt pada pindaian 130 DPI hanya ±18 px setinggi badan huruf penuh (10/72 inci × 130), huruf kecilnya belasan piksel. Encoder 224 px membuatnya kabur. Solusinya resolusi tinggi (ubin, dinamis), yang berarti ribuan token. Contoh Anthropic: pindaian A4 130 DPI = 1.075 × 1.520 px = 39 × 55 = 2.145 token; di tier standar di-resize ke 924 × 1.307 (1.551 token) [dokumen vendor, dicek; dihitung ulang].
- Uji nyata: SmolVLM tanpa ubin (64 token) gagal membaca "HALO 2026"; dengan ubin (1.088 token) membacanya [dijalankan].
- Benchmark dokumen aktif: DocVQA (2020), ChartQA (2022), CharXiv (2024; 2.323 grafik dari paper arXiv; "stress test … can deteriorate performance by up to 34.5%"), OCRBench v2 (2024; 31 skenario, 10.000 pertanyaan terverifikasi manusia; "most LMMs score below 50"), OmniDocBench (2024; sembilan sumber dokumen) [abstrak, dicek]. Kartu Gemma 4 (Des 2026) melaporkan OmniDocBench 1.5.
- **Optical compression** (DeepSeek-OCR, 2510.18234): teks panjang dirender sebagai gambar lalu dibaca kembali; "when the number of text tokens is within 10 times that of vision tokens (i.e., a compression ratio < 10x), the model can achieve decoding (OCR) precision of 97%. Even at a compression ratio of 20x, the OCR accuracy still remains at about 60%" [abstrak, dicek]. Ini membalik intuisi: dalam kondisi tertentu satu token gambar bisa memuat hingga ±10 token teks.

**Mengapa video mahal.** Video = deretan frame. Rumus wajib:
$$ N_{\text{video}} = \frac{\text{fps} \times \text{durasi (detik)} \times N_{\text{per frame}}}{k_{\text{temporal}}} $$
- Qwen3.5: `temporal_patch_size` 2 (dua frame berurutan masuk satu patch 3D, \(k_{\text{temporal}} = 2\)); 60 detik pada 2 fps, frame 448 × 448 (196 token): \(2 \times 60 \times 196 / 2 = 11.760\) token; frame 1280 × 720 (880 token setelah `smart_resize` ke 1280 × 704): 52.800 token.
- Gemini 4/3: 70 token per frame (default/low/medium), 280 pada `high`; mode *static* mengambil 1 FPS → 60 detik = 4.200 token visual (audio dihitung terpisah, 25 token per detik) [dokumen media resolution dan video understanding, dicek].
- Gemma 4: video processor default 32 frame × 70 soft token = 2.240 token [processor_config, dicek].
- Kimi K3: `sample_fps` 8, `temporal_merge_kernel_size` 4 → 2 kelompok waktu per detik (config, dihitung).
- Penekan: kurangi fps, kecilkan resolusi per frame, gabung temporal, atau biarkan model memilih segmen. Gemini 2026 punya mode *agentic* yang "dynamically navigates the video timeline" dengan klaim "Up to 88% more token-efficient and ~7% higher quality on long-form content" (dinyatakan resmi, belum diukur pihak ketiga); Gemini Helium default *auto* [dokumen, dicek]. Riset: CoVisco (2026-09-30) encoder codec-native dengan token abstrak per segmen [abstrak, dicek].
- Benchmark video: Video-MME (2405.21075): 900 video, 254 jam, 2.700 pasangan tanya-jawab, durasi 11 detik sampai 1 jam [abstrak, dicek].

**Catatan cakupan.** "Kompresi temporal" sebagai istilah glosarium milik M36 (konteks generasi video); di sini cukup dipakai dengan tautan.

### 2.8 Halusinasi visual (`s-halusinasi-visual`)

**Grounding visual.** Jawaban yang membumi = setiap klaim terhubung ke wilayah gambar yang benar. Alat paling sederhana: peta attention dari token jawaban ke token patch. Diukur di SmolVLM (rata-rata 30 layer × 9 head): kata "sun" memuncak di sel (baris 0, kolom 6) dan tiga sel teratasnya (0,6), (2,6), (7,7) — dua di wilayah matahari; "house" memuncak di (4,4) (di dalam rumah) tetapi sel kedua (0,7) ada di langit dekat matahari. Hanya ±10% massa attention token jawaban jatuh ke 64 token gambar (sisanya ke teks dan token awal). Batas tafsir dari M10 berlaku: attention ≠ penjelasan kausal; rata-rata head menyembunyikan head yang berbeda fungsi.

**Jenis halusinasi visual.**
1. *Objek yang tidak ada* (object hallucination). CHAIR (Rohrbach dkk., 2018, 1809.02156) mengukur porsi objek dalam caption yang tidak ada di anotasi gambar. POPE (Li dkk., 2023, 2305.10355): "polling-based query method" — tanya ya/tidak keberadaan objek; abstrak mencatat objek yang sering muncul atau sering muncul bersama objek di gambar "are obviously prone to be hallucinated" [dicek].
2. *Salah hitung.* SmolVLM menjawab "6" untuk 7 titik [dijalankan].
3. *Salah baca teks.* Tanpa resolusi cukup, model menebak ("The text is written in a language that is…") [dijalankan].
4. *Bahasa mengalahkan penglihatan* (prior bahasa, ilusi). HallusionBench (2310.14566) menguji "Entangled Language Hallucination and Visual Illusion" (frasa dari judul paper; abstrak: 346 gambar dan 1.129 pertanyaan buatan ahli); GPT-4V hanya 31,42% akurasi pasangan pertanyaan [abstrak, dicek].
5. *Menjawab padahal gambar tidak ada* (halusinasi input; konsep milik M30). System card GPT-5: eval CharXiv tanpa gambar, laju deceptive o3 0,87 vs gpt-5-thinking 0,09 (FACTS-RISET dari R30).

**Benchmark aktif lain.** AMBER (2311.07397, "LLM-free Multi-dimensional Benchmark"); MMHal-Bench dari LLaVA-RLHF (2309.14525) "with a special focus on penalizing hallucinations", yang juga mengusulkan RLHF untuk penyelarasan visi–bahasa [abstrak, dicek]. FACTS Leaderboard punya sub-papan Multimodal (R30).

**Miskonsepsi wajib.** "Kalau model bisa mendeskripsikan gambar, ia pasti bisa menghitung dan membaca teks kecil di dalamnya." Deskripsi kasar cukup dengan sedikit token beresolusi rendah; menghitung butuh pemisahan instans, dan membaca butuh resolusi per huruf. Bukti: tiga jawaban SmolVLM di atas pada gambar yang sama sederhana.

### 2.9 Peta VLM pada 24 Des 2026 (`s-peta-vlm`)

Ringkas (rincian di §5 dan sidecar `peta_vlm`). Terbuka, dari HF API dan config resmi: SmolVLM-256M (Apache-2.0), Qwen3.5-0.8B (Apache-2.0), Qwen3-VL-2B (Apache-2.0), Gemma 4 E2B/E4B/12B Unified/26B A4B/31B (Apache-2.0), Mistral Small 3.2 (Apache-2.0), Qwen4-35B-A3B (Apache-2.0), DeepSeek-V4.1-Flash-1214 (MIT), Llama 4 Scout (lisensi `other`, gated), Kimi K3, MiniMax-M3, Step-5-Preview, Mistral Large 4, GLM-5.4 (semua `other`/kustom). Tertutup: Claude (Fable 5.2, Mythos 5.2, Opus 5.6, Sonnet 5.6, Haiku 5.5, …; daftar `supportedModels` halaman Vision), OpenAI GPT-6.3 Astra (contoh input gambar di dokumen), Gemini 4 Carbon/Neon/Helium (`media_resolution` per item). Untuk model tertutup hanya aturan token dan batas resolusi yang dinyatakan resmi; arsitektur visinya tidak diungkap.

## 3. Detail arsitektur & layer

### 3.1 SmolVLM-256M-Instruct, layer demi layer (semua angka dijumlahkan ulang dan cocok dengan total 256.484.928)

Sumber: `config.json` revisi `d039ab0d4b9311b617e8ffec1d06c8464364aeb3` + instansiasi `meta` + shape nyata saat inferensi (transformers 5.27.1). Input 1 gambar 512 × 512 tanpa ubin.

| Bagian | Operasi | Hyperparameter | Shape keluaran | Parameter |
|---|---|---|---|---|
| Processor | resize sisi panjang ≤ 512, normalisasi mean 0,5 / std 0,5 | `do_image_splitting=False` | `pixel_values` (1, 1, 3, 512, 512) | 0 |
| Patch embedding | Conv2d 3 → 768, kernel 16, stride 16 | p = 16 | (1, 1.024, 768) | 3·16·16·768 + 768 = 590.592 |
| Posisi encoder | embedding posisi terlatih | 1.024 posisi | (1, 1.024, 768) | 1.024 × 768 = 786.432 |
| Encoder × 12 | pre-LN, MHA 12 head (q, k, v, o 768 × 768 + bias), MLP 768 → 3.072 → 768 (gelu tanh) | head_dim 64 | (1, 1.024, 768) | 7.087.872 per layer; 85.054.464 total |
| LN akhir encoder | LayerNorm | 768 | (1, 1.024, 768) | 1.536 |
| **Subtotal encoder** | | | | **86.433.024** |
| Pixel shuffle | blok 4 × 4 patch → 1 token, kanal ditumpuk | `scale_factor` 4 | (1, 64, 12.288) | 0 |
| Connector | Linear 12.288 → 576, tanpa bias | — | (1, 64, 576) | **7.077.888** |
| Sisip ke deretan | ganti 64 posisi `<image>` (id 49.190) | prompt total 76 token | (1, 76, 576) | 0 |
| Embedding teks | tabel 49.280 × 576 | vocabulary + token khusus | (1, T, 576) | 28.385.280 |
| Decoder × 30 | RMSNorm, GQA 9 head / 3 KV (q 576 × 576, k dan v 576 × 192, o 576 × 576), SwiGLU 576 → 1.536 | head_dim 64 | (1, T, 576) | 3.540.096 per layer; 106.202.880 total |
| Norm akhir | RMSNorm | 576 | (1, T, 576) | 576 |
| **Subtotal model teks** | | | | **134.588.736** |
| `lm_head` | Linear 576 → 49.280 (tidak di-tie) | `tie_word_embeddings` false | (1, T, 49.280) | 28.385.280 |
| **Total** | | | | **256.484.928** |

Rincian satu layer encoder: attention 4 × (768 × 768 + 768) = 2.362.368; MLP (768 × 3.072 + 3.072) + (3.072 × 768 + 768) = 4.722.432; dua LayerNorm 3.072. Satu layer decoder: attention 331.776 + 2 × 110.592 + 331.776 = 884.736; MLP 3 × 576 × 1.536 = 2.654.208; dua RMSNorm 1.152.

Porsi: encoder 33,7%; connector 2,76%; model teks + head 63,5%. Saat attention dikumpulkan (`output_attentions=True`), decoder memberi tensor (30, 9, T, T); untuk prompt + jawaban T = 94.

### 3.2 Jalur visi model 2026 lain (dari config resmi + instansiasi `meta`)

| Model | Encoder (config) | Penghubung | Token per gambar | Parameter jalur visi |
|---|---|---|---|---|
| Qwen3.5-0.8B (2026-02-28) | 12 blok, 768-d, patch 16, `temporal_patch_size` 2 | merger: LN + MLP 3.072 → 3.072 → 1.024 | dinamis 64–16.384 (merge 2×2) | 100.592.896 (merger 12.588.544) |
| Qwen4-35B-A3B (2026-12-03) | 27 blok, 1.152-d, patch 16 | merger MLP 4.608 → 4.608 → 2.048 | dinamis (aturan sama) | 446.571.248 (merger 30.679.808) |
| Gemma 4 E2B | 16 layer, 768-d, patch 16, pooling 3 | Linear 768 → 1.536 | anggaran 70–1.120 (default 280) | tower 167.364.608 + 1.179.648 |
| Gemma 4 31B | 27 layer, 1.152-d, patch 16, pooling 3 | Linear 1.152 → 5.376 | anggaran 70–1.120 (default 280) | tower 569.548.080 + 6.193.152 |
| Gemma 4 12B Unified | **tanpa encoder**; patch mentah 48 px | LN + Linear 6.912 → 3.840 + posisi + Linear 3.840 → 3.840 | 280 (`num_soft_tokens`) | 49.922.304 |
| Mistral Small 3.2 (2025-06) | Pixtral 24 layer, 1.024-d, patch 14, `image_size` 1.540 | RMSNorm + patch merger 2×2 + MLP 1.024 → 5.120 → 5.120 | dinamis + token `[IMG_BREAK]` per baris | tower 403.305.472 + 35.652.608 |
| Mistral Large 4 (2026-09-30) | Pixtral 30 layer, 2.048-d, patch 14 | merge 2×2, MLP | dinamis | (tidak diinstansiasi) |
| GLM-5.4 (2026-12-01) | 24 blok, 1.024-d, patch 14, merge 2, temporal 2 | MLP 10.240 hidden → 6.144 | 16–8.000 per gambar | (kelas `glm_loop` belum dikenal transformers 5.27.1) |
| DeepSeek-V4.1-Flash-1214 | 32 layer, 1.024-d, patch 14, `downsample_ratio` 3 | — | maks 1.024 (`max_image_tokens`) | 485.268.480 (R20, header) |
| Kimi K3 (2026-06-13) | MoonViT-gaya, 27 layer, 1.024-d, patch 14 | `patchmergerv2`, merge 2×2 + pooling waktu 4 | maks 65.536 patch → 16.384 token | ±401M (kartu, R20) |
| MiniMax-M3 (2026-06-02) | 32 layer, 1.280-d, patch 14, rope 3D | MLP, merge 2×2 | 576 pada 672² (= `image_seq_length`) | (tidak diinstansiasi) |
| Step-5-Preview (2026-09-20) | Perception Encoder 47 layer, lebar 1.536, patch 14, 728 px | — | (tidak dihitung) | (tidak diinstansiasi) |
| Llama 4 Scout (2025-04) | 34 layer, 1.408-d, patch 14, 336 px | pixel shuffle 0,5 + MLP | 144 per ubin 336 px (dihitung) | (tidak diinstansiasi) |

### 3.3 Alur shape Qwen3.5-0.8B untuk gambar 1024 × 768 [dijalankan untuk grid; shape lain dari config]
1. `smart_resize` → 1024 × 768 (sudah kelipatan 32). Gambar diam diduplikasi menjadi 2 frame (temporal 2).
2. Patch 3D 2 × 16 × 16 × 3 = 1.536 angka → proyeksi ke 768-d; `image_grid_thw` = [1, 48, 64] → 3.072 patch.
3. 12 blok encoder → (3.072, 768).
4. Merger: tumpuk 2 × 2 → (768, 3.072) → MLP → (768, 1.024).
5. Disisipkan antara `<vision_start>` (248.053) dan `<vision_end>` di posisi `image_token_id` 248.056; ID posisi M-RoPE (t, h, w) seperti §2.5.

## 4. Kode terverifikasi & referensi fungsi

Lingkungan: venv proyek, Python 3.12, torch 2.16.0+cpu, transformers 5.27.1, Pillow 13.0.0, **tanpa torchvision**, `torch.set_num_threads(4)`. Skrip riset lengkap ada di `.work/scratch/riset-M34/` (`smol_run1.py`, `smol_run2.py`, `smol_run3.py`, `clip_run.py`, `loss_vec.py`, `tokcount.py`, `budget.py`, `projparams.py`, `mrope.py`, `make_images.py`).

### 4.1 Kartu fungsi `transformers.AutoProcessor`

- **Versi dan sumber:** transformers 5.27.1; signature dan nama parameter dari `inspect` + docstring + source `processing_auto.py` [introspeksi]. Dokumentasi: https://huggingface.co/docs/transformers/model_doc/auto (tidak dibuka hari ini).
- **Signature:** `AutoProcessor.from_pretrained(pretrained_model_name_or_path, **kwargs)`

| Parameter | Tipe | Default | Arti |
|---|---|---|---|
| `pretrained_model_name_or_path` | str / `os.PathLike` | wajib | ID repo Hub (`HuggingFaceTB/SmolVLM-256M-Instruct`) atau folder lokal |
| `revision` | str | `None` (= `main`) | branch, tag, atau sha; kunci ke sha untuk aset kursus |
| `cache_dir` | str / PathLike | `None` | default mengikuti `HF_HOME` |
| `force_download` | bool | `False` | unduh ulang walau ada di cache |
| `proxies` | dict | `None` | proxy per protokol |
| `token` | str / bool | `None` | untuk repo gated (mis. Llama 4) |
| `trust_remote_code` | bool | `False` | wajib `True` untuk processor kode jarak jauh (`auto_map` di Kimi K3, MiniMax-M3); jangan dipakai untuk aset kursus |
| `local_files_only` | bool | `False` | dibaca di source; hanya cache lokal |
| `return_unused_kwargs` | bool | `False` | kembalikan kwargs yang tidak terpakai |
| `**kwargs` lain | — | — | diteruskan ke sub-processor saat dibuat |

- **Return:** objek processor khusus model. Untuk SmolVLM: `Idefics3Processor` dengan `.image_processor` = `Idefics3ImageProcessorPil` dan `.tokenizer`. Memanggil `processor(text=prompt, images=[img], return_tensors="pt", do_image_splitting=False)` → `BatchEncoding` berisi `input_ids` (1, 76), `attention_mask` (1, 76), `pixel_values` (1, 1, 3, 512, 512), `pixel_attention_mask`. Signature `Idefics3Processor.__call__(images=None, text=None, image_seq_len=None, **kwargs)` [introspeksi].
- **Jebakan:** (1) tanpa torchvision, `AutoProcessor` otomatis memakai kelas backend PIL (`Idefics3ImageProcessorPil`, `CLIPImageProcessorPil`); kelas "Fast" seperti `image_processing_qwen2_vl.py` langsung mengimpor torchvision dan gagal diimpor. (2) `AutoProcessor.from_pretrained("google/gemma-4-E2B-it")` gagal: `ImportError: Gemma4VideoProcessor requires the Torchvision library`; untuk gambar saja pakai `Gemma4ImageProcessorPil(max_soft_tokens=280, patch_size=16, pooling_kernel_size=3, …)`. (3) Default SmolVLM `do_image_splitting=True` memperbesar gambar ke sisi panjang 2.048 → 832–1.088 token. (4) Prompt harus dibuat dengan `processor.apply_chat_template(messages, add_generation_prompt=True)` yang memuat `{"type": "image"}`; jumlah gambar di `images` harus sama dengan jumlah placeholder. (5) Model gated mengembalikan 401 untuk `preprocessor_config.json` tanpa token (teramati pada Llama 4 Scout).

### 4.2 Kartu fungsi `transformers.AutoModelForImageTextToText`

- **Signature (inspect):** `AutoModelForImageTextToText.from_pretrained(*model_args, config=None, cache_dir=None, force_download=False, local_files_only=False, token=None, revision=None, proxies=None, subfolder='', **kwargs)`. Argumen pertama tetap `pretrained_model_name_or_path`; ia tidak tampil di `inspect.signature` karena pembungkus classmethod (catatan yang sama ada di R14). `from_config(config, **kwargs)` untuk model acak/`meta`; di 5.27.1 `inspect.signature` hanya menampilkan `(**kwargs)` karena pembungkus, tetapi `config` tetap argumen pertama [introspeksi].

| Parameter | Tipe | Default | Arti |
|---|---|---|---|
| `pretrained_model_name_or_path` | str / PathLike | wajib | repo atau folder |
| `config` | `PreTrainedConfig` / str | `None` | config pengganti |
| `revision` | str | `None` | sha untuk reprodusibilitas |
| `cache_dir`, `force_download`, `local_files_only`, `token`, `proxies`, `subfolder` | — | lihat signature | sama seperti fungsi Hub lain |
| `dtype` (kwargs) | `torch.dtype` / `"auto"` | dari checkpoint | **bukan** `torch_dtype` (transformers v5); riset memakai `torch.float32` di CPU |
| `attn_implementation` (kwargs) | str | `"sdpa"` | `"eager"` wajib untuk `output_attentions=True` |
| `trust_remote_code`, `code_revision` | bool, str | `False`, `None` | untuk arsitektur di luar library |

- **Return:** kelas konkret sesuai `model_type`; mapping `MODEL_FOR_IMAGE_TEXT_TO_TEXT_MAPPING_NAMES` berisi 106 tipe, antara lain `idefics3`, `smolvlm`, `qwen3_vl`, `qwen3_5`, `qwen4_moe`, `gemma4`, `gemma4_unified`, `mistral3`, `mistral_large4`, `llama4`, `minimax_m3_vl`, `glm5_next`, `kimi_k25`, `deepseek_ocr2` [introspeksi]. Forward SmolVLM: `logits` (1, T, 49.280); `hidden_states` 31 tensor (1, T, 576); `attentions` 30 tensor (1, 9, T, T) bila eager.
- **Jebakan:** (1) `AutoModelForVision2Seq` **tidak ada** di 5.27.1 (`hasattr` → `False`); tutorial lama patah. (2) Dengan `sdpa`, attention kosong tanpa peringatan (FACTS). (3) Eager + ubin meledakkan memori encoder: 17 ubin × 12 head × 1.024² × 4 byte = 855.638.016 byte per matriks attention (teramati sebagai `RuntimeError: … not enough memory`). (4) `model.model.get_image_features(...)` di 5.27.1 tidak mengembalikan tensor polos; resep yang terbukti: forward hook pada `model.model.connector`. (5) GLM-5.4 (`glm_loop`) belum dikenal 5.27.1 (`ValueError`). (6) Bobot BF16 di CPU: muat dengan `dtype=torch.float32` (±1 GB untuk SmolVLM-256M).

### 4.3 Kartu fungsi `PIL.Image.open`

- **Versi:** Pillow 13.0.0 [introspeksi]. Dokumentasi: https://pillow.readthedocs.io/en/stable/reference/Image.html (tidak dibuka hari ini).
- **Signature:** `Image.open(fp: StrOrBytesPath | IO[bytes], mode: Literal['r'] = 'r', formats: list[str] | tuple[str, ...] | None = None) -> ImageFile.ImageFile`

| Parameter | Tipe | Default | Arti |
|---|---|---|---|
| `fp` | path atau objek file biner | wajib | berkas gambar |
| `mode` | `'r'` | `'r'` | hanya baca (bukan mode warna) |
| `formats` | list/tuple str atau `None` | `None` | batasi format yang dicoba |

- **Return:** `ImageFile`; docstring: "This is a lazy operation; this function identifies the file, but the file remains open and the actual image data is not read from the file until you try to process the data".
- **Jebakan:** (1) PNG bisa bermode `P`, `RGBA`, atau `L` → selalu `.convert("RGB")` sebelum processor (processor Idefics3 juga punya `do_convert_rgb: true`). (2) Lazy: buka dengan `with Image.open(p) as im: img = im.convert("RGB")` agar handle tertutup. (3) Orientasi EXIF foto ponsel tidak diterapkan otomatis; pakai `ImageOps.exif_transpose(img)` (aturan praktis). (4) Mode `mode` bukan mode warna; yang keliru menulis `Image.open(p, "RGB")` mendapat error.

### 4.4 Inferensi CPU VLM + ekstraksi artefak [dijalankan]

```python
import torch, numpy as np
from PIL import Image
from transformers import AutoProcessor, AutoModelForImageTextToText
torch.set_num_threads(4)
MID = "HuggingFaceTB/SmolVLM-256M-Instruct"
REV = "d039ab0d4b9311b617e8ffec1d06c8464364aeb3"
proc = AutoProcessor.from_pretrained(MID, revision=REV)
model = AutoModelForImageTextToText.from_pretrained(
    MID, revision=REV, dtype=torch.float32, attn_implementation="eager").eval()

with Image.open("rumah_matahari.png") as im:
    img = im.convert("RGB")
msgs = [{"role": "user", "content": [{"type": "image"},
        {"type": "text", "text": "Describe this image in one sentence."}]}]
prompt = proc.apply_chat_template(msgs, add_generation_prompt=True)
x = proc(text=prompt + " In this image we can see a house and the sun.",
         images=[img], return_tensors="pt", do_image_splitting=False)

cap = {}
hook = model.model.connector.register_forward_hook(lambda m, i, o: cap.update(c=o))
with torch.no_grad():
    out = model(**x, output_attentions=True, output_hidden_states=True)
hook.remove()
img_vec = cap["c"][0].numpy()                                    # (64, 576)
ids = x["input_ids"][0]
pos = (ids == proc.tokenizer.convert_tokens_to_ids("<image>")).nonzero().flatten()
print(img_vec.shape, len(pos), float(np.abs(out.hidden_states[0][0, pos].numpy() - img_vec).max()))
print(np.linalg.norm(img_vec, axis=1).mean(),
      np.linalg.norm(model.model.text_model.get_input_embeddings().weight.detach().numpy(), axis=1).mean())
att = torch.stack([a[0] for a in out.attentions])              # (30, 9, 94, 94)
```
Keluaran nyata:
```text
(64, 576) 64 0.0
146.6357 3.1030
```
Waktu: muat 4,6 detik; ekstraksi penuh 8,0 detik; RAM ±1 GB. Generasi greedy (`max_new_tokens` 5–40) untuk 8 pertanyaan termasuk 2 dengan ubin: total 58,9 detik. Jawaban nyata di §2.8 dan sidecar `vlm_artefak_ref`.

### 4.5 Matriks kemiripan kontrastif [dijalankan]

```python
from transformers import AutoProcessor, CLIPModel
MID = "laion/CLIP-ViT-B-32-laion2B-s34B-b79K"   # sha 1a25a446712ba5ee05982a381eed697ef9b435cf, MIT
proc = AutoProcessor.from_pretrained(MID); clip = CLIPModel.from_pretrained(MID, dtype=torch.float32).eval()
with torch.no_grad():
    fi = clip.get_image_features(**proc(images=ims, return_tensors="pt"))
    ft = clip.get_text_features(**proc(text=texts, return_tensors="pt", padding=True))
# di 5.27.1 bisa berupa objek output: ambil .pooler_output bila bukan tensor
fi = fi / fi.norm(dim=-1, keepdim=True); ft = ft / ft.norm(dim=-1, keepdim=True)
S = fi @ ft.T                                   # (7, 18)
p = (100.0 * S[:, :7]).softmax(-1)              # zero-shot, logit_scale.exp() = 100
```
Keluaran nyata (diagonal cosine label Inggris): `0.360 0.362 0.387 0.335 0.394 0.417 0.341`; argmax label Inggris 7/7; label Indonesia 5/7. Waktu 6,5 detik.

### 4.6 Patchify dan kalkulator token [dijalankan]

```python
import math
def n_patch(H, W, p): return (H // p) * (W // p)
def n_token(H, W, p, m): return (H // (p * m)) * (W // (p * m))
def smart_resize(h, w, factor=32, mn=65536, mx=16777216):       # Qwen3.5 / Qwen4
    hb, wb = round(h / factor) * factor, round(w / factor) * factor
    if hb * wb > mx:
        b = math.sqrt(h * w / mx); hb = max(factor, math.floor(h / b / factor) * factor); wb = max(factor, math.floor(w / b / factor) * factor)
    elif hb * wb < mn:
        b = math.sqrt(mn / (h * w)); hb = math.ceil(h * b / factor) * factor; wb = math.ceil(w * b / factor) * factor
    return hb, wb
def smolvlm_tokens(w, h, split=True):
    if not split: return 64
    s = 2048 / max(w, h); W, H = w * s, h * s
    return (math.ceil(W / 512) * math.ceil(H / 512) + 1) * 64
print(n_patch(512, 512, 16), n_token(512, 512, 16, 2), smart_resize(1080, 1920), smolvlm_tokens(300, 200))
```
Keluaran: `1024 256 (1088, 1920) 832`. `smart_resize` dicek terhadap `Qwen2VLImageProcessorPil` pada 11 ukuran; `smolvlm_tokens` dicek terhadap processor resmi pada 5 ukuran (semuanya sama).

### 4.7 Projector MLP dari nol + hitung parameter [introspeksi]

```python
import torch, torch.nn as nn
class ProjectorMLP(nn.Module):
    """Gabung m×m patch lalu MLP dua layer: d_v*m*m -> d_h -> d_t."""
    def __init__(self, d_v=768, m=2, d_h=3072, d_t=1024):
        super().__init__(); self.m = m
        self.norm = nn.LayerNorm(d_v)
        self.fc1 = nn.Linear(d_v * m * m, d_h); self.act = nn.GELU(); self.fc2 = nn.Linear(d_h, d_t)
    def forward(self, x, gh, gw):                 # x: (gh*gw, d_v), urutan baris-mayor
        x = self.norm(x).view(gh // self.m, self.m, gw // self.m, self.m, -1)
        x = x.permute(0, 2, 1, 3, 4).reshape((gh // self.m) * (gw // self.m), -1)
        return self.fc2(self.act(self.fc1(x)))
with torch.device("meta"):
    pm = ProjectorMLP()
print(sum(p.numel() for p in pm.parameters()))   # harus 12.588.544 = merger Qwen3.5-0.8B
```
Dicek: jumlah parameter 12.588.544 sama dengan `model.visual.merger` Qwen3.5-0.8B hasil `AutoModelForImageTextToText.from_config` di `meta`; shape keluaran untuk grid 48 × 64 = (768, 1.024). Urutan penggabungan blok di kelas resmi Qwen tidak dibandingkan elemen demi elemen (cukup jumlah parameter dan shape).

### 4.8 Loss kontrastif softmax dan sigmoid [dijalankan]

```python
import torch, torch.nn.functional as F
def clip_loss(S, scale):
    L = S * scale; y = torch.arange(len(S))
    return (F.cross_entropy(L, y) + F.cross_entropy(L.T, y)) / 2
def siglip_loss(S, t, b):
    z = 2 * torch.eye(len(S)) - 1
    return -F.logsigmoid(z * (S * t + b)).sum() / len(S)
S = torch.tensor([[0.9, 0.2, 0.1], [0.3, 0.8, 0.4], [0.0, 0.5, 0.7]], dtype=torch.float64)
print(round(clip_loss(S, 1).item(), 6), round(clip_loss(S, 10).item(), 6), round(siglip_loss(S, 10, -10).item(), 6))
```
Keluaran: `0.775906 0.043035 2.166461`.

### 4.9 Hitung token API vendor [dijalankan]

Implementasi persis dari dokumen vendor (24 Des 2026): `resized_size` Anthropic (pencarian biner sepanjang sisi panjang; JS **harus** memakai pembulatan half-to-even seperti `round()` Python), langkah A–D OpenAI (patch 32 px, `shrink_factor`, `adjusted_shrink_factor`, multiplier), tabel tetap Gemini. Kode di `.work/scratch/riset-M34/budget.py`; keluaran di §7.5.

## 5. Angka penting & praktik industri

### 5.1 Token per gambar dari konfigurasi resmi (sidecar `token_per_gambar`)

| Model | Skema | 512² | 1024 × 768 | 1920 × 1080 | 3840 × 2160 | Sumber |
|---|---|---|---|---|---|---|
| CLIP ViT-B/32 (encoder saja) | tetap 224 px, p 32 | 50 | 50 | 50 | 50 | config + processor [dijalankan] |
| SmolVLM-256M | ubin 512 + global, pixel shuffle 4×4 | 1.088 (64 tanpa ubin) | 832 | 832 | 832 | processor [dijalankan] |
| Qwen3.5 / Qwen4 | dinamis, p 16, gabung 2×2, 64–16.384 | 256 | 768 | 2.040 | 8.160 | processor [dijalankan] |
| Gemma 4 (E2B/E4B/26B/31B) | anggaran 280, p 16, pooling 3×3 | 256 | 266 | 264 | 264 | processor [dijalankan] |
| Mistral Small 3.2 (Pixtral) | dinamis ≤ 1.540 px, p 14, gabung 2×2, + token baris | 342 (324 + 18) | 1.026 | 1.736 | 1.736 | `PixtralImageProcessorPil` + aturan processor Mistral3 [dijalankan] |
| MiniMax-M3 | 672 px, p 14, gabung 2×2 | 576 pada 672² | — | — | maks 1.296 pada 1.008² | config (dihitung) |
| Llama 4 Scout | ubin 336, p 14, pixel shuffle 0,5 | 144 per ubin | — | — | — | config (dihitung) |
| Claude (tier standar) | ⌈w/28⌉·⌈h/28⌉, maks 1.568 px / 1.568 token | 361 | 1.036 | 1.560 | 1.560 | dokumen vendor [dijalankan] |
| Claude (tier resolusi tinggi, Claude 4.7+) | maks 2.576 px / 4.784 token | 361 | 1.036 | 2.691 | 4.784 | dokumen vendor [dijalankan] |
| OpenAI `gpt-6-astra`, `detail: high` | patch 32, anggaran 2.500, ×1,2 | 308 | 922 | 2.448 | 2.931 | dokumen vendor [dijalankan] |
| Gemini 4 / 3 | tetap per `media_resolution` | 1.120 (default) | 1.120 | 1.120 | 1.120 | dokumen vendor |

Catatan: angka Pixtral dihitung dengan kelas transformers; Mistral resmi memakai `mistral-common`, jadi selisih kecil mungkin. DeepSeek-V4.1-Flash (`max_image_tokens` 1.024, `min_pixels` 295.936 = 544²), Kimi K3 (≤ 16.384 token), GLM-5.4 (16–8.000 token) hanya dicatat batasnya karena algoritma resize ada di kode jarak jauh atau kelas yang belum dikenal.

### 5.2 Aturan token vendor (dinyatakan resmi, dibaca 24 Des 2026)

- **Anthropic** (platform.claude.com, Vision + Vision coordinates): token = ⌈w/28⌉ × ⌈h/28⌉. Tier resolusi tinggi = "Claude 4.7 and later models": sisi panjang maks 2.576 px, maks 4.784 token visual; tier standar: 1.568 px, 1.568 token. Tabel resmi: 200 × 200 → 64; 1000 × 1000 → 1.296; 1920 × 1080 → 1.560 (standar, di-resize ke 1456 × 819) atau 2.691 (resolusi tinggi); 3840 × 2160 → 4.784 (2576 × 1449). Gambar dipad ke kelipatan 28 di kanan dan bawah. Maks 600 gambar per permintaan API, tetapi hanya 100 untuk model berkonteks 200K (mis. Haiku 4.5) dan 20 per pesan di claude.ai; batas ukuran permintaan 128 MB di Claude API first-party (platform lain lebih rendah). Contoh biaya resmi: 1.000 gambar 1000 × 1000 di Opus 5.6 ($4/1M input) ≈ $5,18; di 3840 × 2160 ≈ $19,14.
- **OpenAI** (developers.openai.com, Images and vision): model berbasis patch memakai patch 32 × 32 px; `gpt-6-astra`: `low` muat dalam 512 × 512, `high` maks 2.500 patch dan dimensi 65.535 px, `original` = ukuran asli (ditolak bila > 30.000 patch), `auto` = `original`; multiplier `gpt-6-astra` 1,2. Contoh resmi: 1024 × 1024 → 1.229 token; 2048 × 2048 → 1600 × 1600 → 3.000 token; 4096 × 512 → 2.458 token. Model lama (`gpt-4o`, `gpt-4.1`) memakai ubin 512 px: 85 token dasar + 170 per ubin.
- **Google Gemini 4 dan 3** (ai.google.dev, Media resolution): gambar `low` 280, `medium` 560, `high` 1.120, `ultra_high` 2.240 (per item saja), default 1.120; video 70 token per frame (default/low/medium), 280 (`high`); audio 25 token per detik; PDF default 560. Rekomendasi resmi: gambar `high`, PDF `medium`. Video: mode *static* 1 FPS (default sebelum Helium), *agentic*, *auto* (default Gemini Helium).

### 5.3 Harga snapshot untuk lab (input per 1 juta token, 24 Des 2026)

Claude Opus 5.6 $4 (resolusi tinggi), Sonnet 5.6 $2, Haiku 4.5 $1 (contoh tier standar di dokumen Vision), Fable 5.2 $8; GPT-6.3 Astra $8 (konteks pendek); Gemini Carbon $4, Neon $3, Helium $1,50 (FACTS-RISET dari R00/R27; Haiku 4.5 dan Opus 5.6 dari halaman Vision). Tier Claude per model: Claude 4.7 ke atas = resolusi tinggi (menurut tabel resmi), jadi Fable, Opus 5.x, Sonnet 5.x, Haiku 5.5 masuk tier resolusi tinggi bila penomoran itu berlaku untuk semuanya (tafsiran; tabel hanya menulis "Claude 4.7 and later models"; contoh biaya di halaman yang sama menyebut eksplisit "Claude Haiku 4.5 (standard tier)" dan "Claude Opus 5.6 (high-resolution tier)"). Haiku 4.5 berkonteks 200K (tabel model Anthropic), bukan 1M.

### 5.4 Angka model dan benchmark bersumber

- Gemma 4 (kartu model 12B Unified, diakses 24 Des 2026; model instruksi): MMMU Pro 31B 76,9% · 26B A4B 73,8% · 12B Unified 69,1% · E4B 52,6% · E2B 44,2% · Gemma 3 27B 49,7%. OmniDocBench 1.5 (jarak edit, lebih kecil lebih baik): 0,131 · 0,149 · 0,164 · 0,181 · 0,290 · 0,365. MATH-Vision: 85,6% · 82,4% · 79,7% · 59,5% · 52,4% · 46,0%. Encoder visi: E2B/E4B ±150M, 31B ±550M, 12B Unified tidak ada. Konteks: E2B/E4B 128K, 12B/31B 256K.
- HallusionBench (2023): GPT-4V 31,42% question-pair accuracy. OCRBench v2 (2024): sebagian besar LMM < 50/100. CharXiv (2024): stress test menurunkan performa hingga 34,5%. DeepSeek-OCR (2025): presisi 97% pada kompresi < 10×, ±60% pada 20×. Video-MME (2024): 900 video, 254 jam.
- CLIP (2021): 400 juta pasangan, batch 32.768, τ awal 0,07. SigLIP (2023): SigLiT 84,5% zero-shot ImageNet dalam dua hari dengan empat chip TPUv4. LLaVA-1.5 (2023): 1,2 juta data publik, ±1 hari di satu node 8×A100 (13B). SmolVLM (2025): versi 256M "uses less than 1GB GPU memory during inference".
- Mesin kursus: SmolVLM-256M fp32 di CPU: muat 4,6 detik, ekstraksi 8 detik, 8 jawaban 58,9 detik [dijalankan].

### 5.5 Praktik industri (aturan praktis, bukan hukum)

1. Kecilkan dan crop sendiri sebelum upload: biaya dan koordinat jadi bisa diprediksi (Anthropic menyarankan pre-resize untuk tugas koordinat).
2. Untuk OCR dan detail kecil: crop wilayah atau pakai tier/`detail` tinggi; untuk deskripsi kasar: resolusi rendah cukup.
3. Uji kemampuan secara terpisah: deskripsi, hitung, baca teks, posisi. Lulus satu tidak berarti lulus yang lain (§2.8).
4. Video: mulai dari fps rendah dan resolusi frame rendah; naikkan hanya untuk teks di frame (Gemini menyarankan `high` hanya untuk teks rapat).
5. Hitung token gambar di anggaran konteks: 600 gambar × 1.560 token ≈ 0,94 juta token, hampir satu jendela konteks penuh.
6. Kunci revisi model dan processor; jumlah token berubah bila processor berubah.

## 6. Perkembangan terbaru 2025–2026

| Tanggal | Peristiwa | Sumber primer | Mengapa penting |
|---|---|---|---|
| 2025-02-10 | EVEv2: baseline encoder-free yang menyempitkan jarak dengan model berencoder | arXiv 2502.06788 [dicek] | jalur riset menuju model tanpa encoder |
| 2025-02-19 | Qwen2.5-VL: ViT resolusi dinamis dilatih dari nol, window attention, absolute time encoding | arXiv 2502.13923 [dicek] | resolusi native + waktu absolut untuk video |
| 2025-02-20 | SigLIP 2: encoder multilingual, captioning + self-supervised + kurasi data | arXiv 2502.14786 [dicek] | encoder default banyak VLM; perbaikan bahasa non-Inggris |
| 2025-04-07 | SmolVLM: VLM 256M < 1 GB GPU | arXiv 2504.05299 [dicek] | model aset kursus; desain hemat token |
| 2025-05-11 | Seed1.5-VL technical report | arXiv 2505.07062 [dicek judul] | laporan VLM industri (detail tidak dibaca) |
| 2025-06-15 | NativeRes-LLaVA dan RC-Bench (resolusi dan rasio aspek ekstrem) | arXiv 2506.12776 [dicek] | evaluasi resolusi sebagai faktor |
| 2025-10-21 | DeepSeek-OCR: "contexts optical compression" | arXiv 2510.18234 [dicek] | satu token gambar ≈ hingga 10 token teks pada presisi 97% |
| 2025-11-26 | Qwen3-VL: interleaved-MRoPE, DeepStack, timestamp teks, 256K | arXiv 2511.21631 [dicek] | resep VLM terbuka terkini |
| 2025-11-26 | LLaVA-UHD v3: Progressive Visual Compression | arXiv 2511.21150 [dicek] | kompresi di dalam ViT |
| 2026-02-28 | Qwen3.5-0.8B: model Qwen terkecil, multimodal, M-RoPE interleaved [11, 11, 10] | HF API + config [dicek] | multimodal bahkan di < 1B |
| 2026-03-02 | Gemma 4 E2B/E4B (any-to-any, encoder visi ±150M) | HF API + kartu [dicek] | anggaran soft token 70–1.120 |
| 2026-05-09 | LLaVA-UHD v4: intra-ViT early compression | arXiv 2605.08985 [dicek] | kompresi sebelum attention encoder penuh |
| 2026-05-23 (repo) | Gemma 4 12B Unified: encoder-free | HF API + kartu + config [dicek] | encoder-free di model rilis besar |
| 2026-06 | Kimi K3 (2026-06-13), MiniMax-M3 (2026-06-02) dengan `vision_config` | HF API + config [dicek] | flagship terbuka multimodal |
| 2026-09-20 / 09-30 | Step-5-Preview (Perception Encoder 47 layer); Mistral Large 4 (Pixtral 30 layer) | HF API + config [dicek] | encoder makin besar di flagship |
| 2026-09-30 | CoVisco: encoder codec-native untuk video | arXiv 2609.39924 [dicek] | token video ditekan sejak encoder |
| 2026-12-01 … 12-12 | GLM-5.4 (M-RoPE [8, 12, 12]), Qwen4-35B-A3B (2026-12-03), DeepSeek-V4.1-Flash-1214 (vision, maks 1.024 token) | HF API + config [dicek] | lanskap terbuka pada tanggal riset |
| per 24 Des 2026 | Claude tier resolusi tinggi (Claude 4.7+): 2.576 px / 4.784 token | dokumen Anthropic [dicek] | biaya per gambar naik hingga ±3× vs tier standar |
| per 24 Des 2026 | OpenAI tokenisasi patch 32 px, `detail: original`, multiplier per model | dokumen OpenAI [dicek] | menggantikan aturan ubin 512 px era GPT-4o |
| per 24 Des 2026 | Gemini 4/3: `media_resolution` per item termasuk `ultra_high` 2.240; video agentic dan auto | dokumen Google [dicek] | kontrol biaya per gambar dan per video |
| transformers 5.x | `AutoModelForVision2Seq` dihapus; backend PIL untuk image processor tanpa torchvision | introspeksi 5.27.1 | kode tutorial 2024 tidak jalan apa adanya |

## 7. Spesifikasi lab interaktif

Semua gambar lab dibuat sendiri (bebas hak cipta), 512 × 512, latar dan koordinat persis di bawah supaya bisa digambar ulang di `<canvas>` dan dibangkitkan ulang oleh `code/vlm_cpu.py`. Koordinat (x0, y0, x1, y1) dalam piksel; warna RGB.
- `lingkaran_merah`: latar putih; elips (106, 106, 406, 406) warna (220, 30, 30).
- `kotak_biru`: persegi (116, 116, 396, 396) warna (30, 60, 220).
- `segitiga_hijau`: poligon (256, 80), (76, 420), (436, 420) warna (30, 160, 60).
- `rumah_matahari`: latar (150, 200, 255); rumput (0, 400, 511, 511) (60, 170, 60); dinding (150, 250, 330, 400) (160, 100, 50); atap poligon (130, 250), (240, 150), (350, 250) (200, 40, 40); pintu (215, 320, 265, 400) (90, 50, 20); matahari elips (380, 40, 480, 140) (250, 210, 0).
- `teks_halo`: latar putih; teks "HALO 2026" hitam, `ImageFont.load_default(size=88)` di (40, 200).
- `tujuh_titik`: 7 lingkaran radius 35 warna (30, 60, 220) berpusat di (90, 100), (250, 80), (400, 130), (150, 260), (330, 250), (100, 410), (380, 400).
- `grafik_batang`: sumbu hitam tebal 3 dari (60, 450) ke (480, 450) dan (60, 450) ke (60, 40); batang A–D tinggi 3, 7, 5, 2 × 50 px, lebar 60, x0 = 90 + 100i, warna (240, 140, 0); label dan angka huruf 40 px.

### 7.1 `lab-patch-token` — Gambar → Patch → Token (2D, kalkulator)

- **Tujuan / yang harus disadari:** satu gambar setara ratusan sampai ribuan token teks; resolusi dan skema kompresi menentukan biayanya, dan sebagian skema justru memperbesar gambar kecil.
- **Data:** gambar sintetis di atas (default `rumah_matahari`) atau unggahan pengguna (dibaca lewat `<input type=file>` + `FileReader`, aman di `file://`); preset dari config resmi (sidecar `token_per_gambar.preset`).
- **Algoritma:**
```text
input: W, H, preset atau (p, m, mode)
mode "manual":   gh = floor(H/p); gw = floor(W/p); N_patch = gh*gw; N_tok = floor(gh/m)*floor(gw/m)
mode "qwen":     (H', W') = smart_resize(H, W, factor=p*m, min=65536, max=16777216); N_tok = (H'/32)*(W'/32)
mode "gemma4":   target = budget*9*p^2; f = sqrt(target/(H*W)); H' = floor(f*H/48)*48; W' = floor(f*W/48)*48; N_tok = (H'/16)*(W'/16)/9
mode "smolvlm":  if split: s = 2048/max(W,H); N_tok = (ceil(W*s/512)*ceil(H*s/512) + 1)*64 else 64
mode "pixtral":  skala turun agar sisi panjang <= 1540 (tidak diperbesar), lalu tiap sisi dibulatkan KE ATAS ke kelipatan 14 (512 -> 518); ht = floor(H'/28); wt = floor(W'/28); N_tok = ht*wt + ht
mode "clip":     H' = W' = 224; N_tok = (224/p)^2 + 1
setara_kata = N_tok / 1.46   (token per kata Indonesia, tokenizer Qwen3.5, FACTS-RISET)
```
- **Kontrol:** dropdown gambar (7 + unggah); dropdown preset (CLIP B/32, SmolVLM tanpa ubin, SmolVLM ubin, Qwen3.5, Gemma 4 anggaran 70/140/280/560/1.120, Pixtral, manual); slider W dan H (64–4.096, langkah 16, default 512); slider p (8–64, default 16); pilihan gabung m ∈ {1, 2, 3, 4} (default 2); toggle "tampilkan urutan token".
- **Visual:** kanvas 2D dengan gambar di-resize sesuai preset; kisi patch tipis abu-abu; kisi token tebal berwarna; angka urutan token raster (0, 1, 2, … kiri atas → kanan bawah); di bawahnya "pita token" berupa kotak kecil berderet (maks 2.048 kotak, sisanya diringkas "+n"), satu kotak per token, diwarnai rata-rata warna wilayahnya. Readout besar: N_patch, N_token, "≈ k kata Indonesia", ukuran setelah resize.
- **Vektor uji** (semua [dijalankan] terhadap processor resmi):
  1. manual 512 × 512, p 16, m 2 → 1.024 patch, 256 token.
  2. qwen 1920 × 1080 → resize 1920 × 1088 → 2.040 token; qwen 300 × 200 → 320 × 224 → 70; qwen 200 × 200 → 256 × 256 → 64; qwen 3840 × 2160 → 3840 × 2176 → 8.160; qwen 2000 × 1500 → 1984 × 1504 → 2.914.
  3. gemma4 anggaran 280: 512² → 256; 1024 × 768 → 266; 1920 × 1080 → 264; 300 × 200 → 260. Anggaran 1.120: 512² → 1.089; 1920 × 1080 → 1.100. Anggaran 70: 512² → 64.
  4. smolvlm ubin: 512² → 1.088; 1024 × 768 → 832; 2048² → 1.088; 300 × 200 → 832; tanpa ubin → 64.
  5. pixtral 512² → 518 × 518 → 342 (324 + 18); 1920 × 1080 → 868 × 1540 → 1.736.
  6. clip p 32 → 50; p 16 (ViT-B/16) → 197.
- **Kasus tepi:** rasio aspek > 200 (Qwen melempar error di processor resmi → tampilkan pesan); W atau H < p → 0 patch; gemma4 untuk gambar sangat panjang (fungsi resmi menangani sisi yang terbulat ke 0 dengan memaksa satu sisi = 48 px; cukup tampilkan peringatan); unggahan sangat besar → batasi kanvas 1.024 px untuk tampilan, tetapi hitung dengan W, H asli.

### 7.2 `lab-projector-3d` — Dua Modalitas, Satu Ruang (3D, aset nyata)

- **Tujuan / yang harus disadari (versi terkoreksi):** setelah projector, patch gambar hidup di ruang **berdimensi sama** dengan kata dan diproses LLM seperti token biasa, tetapi menempati **wilayah sendiri** (norma ±47× lebih besar, cosine ke kata ≤ 0,19). LLM tidak membutuhkan token gambar "mirip kata"; ia belajar membacanya, dan di layer akhir posisi patch matahari terbaca "sun".
- **Data (aset `vlm-artefak`, dari `code/vlm_cpu.py`):** 64 vektor connector (576-d) gambar `rumah_matahari` tanpa ubin; embedding input 30 kata (" house", " sun", " door", " roof", " grass", " sky", " yellow", " red", " green", " blue", " brown", " cat", " car", " tree", " dog", " the", " a", " and", " of", ".", ",", " image", " picture", " circle", " square", " triangle", " window", " cloud", " water", " book"; semuanya satu token di tokenizer SmolVLM); hidden state di layer {0, 5, 10, 15, 20, 25, 30} untuk 64 posisi gambar dan 25 posisi teks sesudah gambar. Kirim **koordinat 3D praterhitung** (PCA di Python) per layer dan per mode, ditambah norma, top-5 kata terdekat (cosine) dari seluruh vocabulary dan dari daftar 30 kata, serta kata logit lens per sel di layer 30. Ukuran ±60–120 KB sebagai float16/teks.
- **Algoritma (Python, praterhitung):**
```text
X = vstack(img_vec[64], W_words[30])                 # layer 0
mode mentah:  P = PCA3(X - mean)
mode normal:  P = PCA3(X/||X|| - mean)
per layer L:  H_L = hidden_states[L][posisi gambar ∪ posisi teks]; P_L = PCA3(normalisasi(H_L))
NN(k) = top5_j cos(img_vec[k], E_j)                  # seluruh vocabulary 49.280
```
  Di browser: hanya menampilkan, memutar kamera, dan menyorot.
- **Kontrol:** toggle mode (mentah / dinormalisasi, default dinormalisasi); slider layer (0, 5, …, 30; default 0); klik titik gambar → sorot sel di thumbnail 8 × 8 dan daftar kata terdekat + kata logit lens; checkbox "tampilkan label kata".
- **Visual:** `V3.points`: titik gambar biru (ukuran ∝ norma pada mode mentah), titik kata oranye dengan label; thumbnail gambar 8 × 8 di pojok (sel tersorot); panel angka: norma rata-rata, cosine gambar–teks rata-rata per layer (grafik garis kecil).
- **Vektor uji** [dijalankan; builder membandingkan keluaran `vlm_cpu.py` dengan toleransi 1e-3 relatif]:
  1. `img_vec` shape (64, 576); `max |h0[img] − img_vec|` = 0,0.
  2. Norma token gambar rata-rata 146,636 (min 84,296; maks 289,217); norma embedding vocabulary rata-rata 3,103.
  3. Rata-rata cosine maksimum token gambar → vocabulary 0,1580; maksimum global 0,1876.
  4. PCA mode mentah: rasio varians 3 PC [0,3453; 0,1125; 0,0916]; jarak pusat gambar–kata 114,337; sebaran rata-rata gambar 51,829 vs kata 0,119. Mode dinormalisasi: [0,2707; 0,0901; 0,0554]; jarak pusat 0,909; sebaran 0,218 vs 0,364.
  5. Cosine rata-rata gambar–teks per layer: L0 −0,0093; L5 0,3766; L10 0,4203; L15 0,3317; L20 0,3266; L25 0,4010; L30 0,1422.
  6. Logit lens L30: sel 14 (1,6) → "sun"; sel 43 (5,3) → "door"; sel 34 (4,2) → "house".
- **Kasus tepi:** tanda PCA bisa terbalik antar-implementasi (uji memakai besaran tak bergantung tanda); jangan menghitung ulang PCA di browser; pada mode mentah titik kata menumpuk di satu titik → tampilkan inset "zoom kata".

### 7.3 `lab-kemiripan-gambar-teks` — Matriks Kemiripan Gambar–Teks (2D, aset nyata)

- **Tujuan / yang harus disadari:** model bisa mengklasifikasi kategori yang tidak pernah diberi label, hanya dengan membandingkan vektor; dan bahasa label penting (label Indonesia lebih lemah di model berbahasa dominan Inggris).
- **Data (aset `vlm-artefak`, dari `code/kontrastif_cpu.py`):** 7 vektor gambar ternormalisasi (512-d) dan bank label ternormalisasi: 7 caption Inggris ("a red circle", "a blue square", "a green triangle", "a house and the sun", "seven blue dots", "the text HALO 2026", "a bar chart"), 7 caption Indonesia ("lingkaran merah", "kotak biru", "segitiga hijau", "rumah dan matahari", "tujuh titik biru", "tulisan HALO 2026", "diagram batang"), pengecoh ("a cat", "a car", "seekor kucing", "sebuah mobil"); builder boleh menambah label lain dengan skrip yang sama. Simpan float32 atau int8 + skala; ±40 KB. `logit_scale` = 100,0.
- **Algoritma (browser):**
```text
S[i][j] = dot(img[i], txt[j])                       # sudah ternormalisasi
zero-shot(i, L) = softmax_j∈L(100 * S[i][j])
akurasi = mean_i [argmax_j∈L S[i][j] == label_benar(i)]
tampilan sigmoid (ilustrasi): sigma(t*S + b) per sel, t dan b dari slider
```
- **Kontrol:** checkbox daftar label aktif (default 7 Inggris); tombol preset "Inggris", "Indonesia", "Campur + pengecoh"; toggle softmax per baris / sigmoid per sel (sigmoid diberi label "ilustrasi: model ini dilatih dengan softmax"); slider t (1–100, default 10) dan b (−15–5, default −10) untuk mode sigmoid; klik sel → rincian angka.
- **Visual:** heatmap 7 × K dengan thumbnail gambar di kiri dan label di atas; sel argmax per baris diberi bingkai; batang peluang zero-shot untuk gambar terpilih; readout akurasi.
- **Vektor uji** [dijalankan, sha 1a25a446712ba5ee05982a381eed697ef9b435cf]:
  1. Diagonal cosine Inggris: 0,360; 0,362; 0,387; 0,335; 0,394; 0,417; 0,341 (3 desimal).
  2. Preset Inggris: akurasi 7/7; p(benar) semuanya ≥ 0,999 pada skala 100.
  3. Preset Indonesia: akurasi 5/7; `rumah_matahari` → "lingkaran merah"; `tujuh_titik` → "kotak biru"; p(benar) [0,998; 0,886; 0,990; 0,138; 0,036; 1,000; 1,000].
  4. Preset campur 18 label: argmax ketujuh gambar = caption Inggrisnya.
  5. Contoh sel: S(`teks_halo`, "the text HALO 2026") = 0,417; S(`teks_halo`, "tulisan HALO 2026") = 0,375; S(`lingkaran_merah`, "a cat") = 0,181.
- **Kasus tepi:** daftar label kosong → nonaktifkan readout; satu label → peluang selalu 1 (tampilkan catatan "zero-shot butuh ≥ 2 pilihan"); label duplikat → softmax membagi peluang.

### 7.4 `lab-atensi-lintas-modal` — Kata Ini Melihat Bagian Mana? (2D, aset nyata)

- **Tujuan / yang harus disadari:** token jawaban memang membaca token patch, dan untuk objek yang jelas (matahari) puncaknya jatuh di wilayah yang benar; tetapi peta attention bising, hanya ±10% massa jatuh ke gambar, dan tidak membuktikan sebab (batas tafsir M10).
- **Data (aset `vlm-artefak`):** prompt + jawaban tetap "In this image we can see a house and the sun." pada `rumah_matahari` tanpa ubin; attention eager (30 layer × 9 head) dari 12 posisi jawaban ke 64 posisi gambar: 12 × 30 × 9 × 64 = 207.360 angka (uint8 + skala per baris ≈ 210 KB; atau rata-rata head per layer 23.040 angka ≈ 25 KB plus per-head untuk 6 layer). Sertakan juga massa total ke gambar per posisi dan layer, serta kata logit lens per sel di layer 28 dan 30.
- **Algoritma:**
```text
A[L, h, q, k] = attentions[L][0, h, q, img_pos[k]]
peta(q, L, h) = A[L, h, q, :] reshape 8x8        (h = "rata-rata" -> mean_h; L = "rata-rata" -> mean_L)
sel k -> baris k // 8, kolom k % 8, wilayah piksel (64*kolom, 64*baris, 64*kolom+63, 64*baris+63)
normalisasi tampilan: bagi dengan maks peta (catat skala asli di readout)
```
- **Kontrol:** klik kata jawaban (default "sun"); dropdown layer (rata-rata, 0–29); dropdown head (rata-rata, 0–8); toggle "posisi prediktor" (token sebelum kata) vs "posisi kata"; slider opasitas overlay; toggle grid logit lens.
- **Visual:** gambar 512 × 512 dengan overlay heatmap 8 × 8 (warna sekuensial), bingkai sel puncak; panel "massa ke gambar" (batang per layer); panel peringatan batas tafsir yang selalu terlihat.
- **Vektor uji** [dijalankan; rata-rata 30 layer dan 9 head]:
  1. "sun", posisi kata (indeks token 92): massa ke gambar 0,0973; sel puncak 6 = (0,6); tiga teratas [6, 22, 63].
  2. "sun", posisi prediktor "the" (91): massa 0,0955; puncak (0,6); tiga teratas [6, 22, 23].
  3. "house", posisi kata (89): massa 0,1041; puncak 36 = (4,4); tiga teratas [36, 7, 38].
  4. "house", posisi prediktor "a" (88): massa 0,1194; puncak 32 = (4,0); tiga teratas [32, 36, 7].
  5. Tensor attention per layer (1, 9, 94, 94); posisi gambar 5–68.
- **Kasus tepi:** sebagian besar massa ke token awal (pola attention sink, M10/M17) → jangan menormalisasi ulang seolah 100% ke gambar; layer awal hampir seragam; jawaban yang dihasilkan ulang dengan versi berbeda bisa berbeda token → aset menyimpan jawaban tetap, bukan hasil generasi live.

### 7.5 `lab-anggaran-gambar` — Anggaran Token Gambar & Video (2D, kalkulator)

- **Tujuan / yang harus disadari:** gambar tidak gratis; video jauh lebih mahal; skema vendor berbeda bisa beda 2–4× untuk gambar yang sama; jendela konteks cepat penuh.
- **Data:** aturan resmi di §5.2; harga di §5.3 (kotak "sumber dan tanggal: dokumen vendor 24 Des 2026"); konteks: Claude 1.000.000 (kecuali Haiku 4.5: 200.000 dan maks 100 gambar per permintaan; vektor uji 6 berlaku untuk model tier standar berkonteks 1M seperti Opus 4.6/Sonnet 4.6), GPT-6.3 Astra 1.050.000, Gemini Carbon 1.000.000 (FACTS), Qwen3.5-0.8B 262.144 (S4, config), Gemma 4 E2B 131.072 (config).
- **Algoritma:**
```text
claude_tokens(w,h,tier): (w',h') = resized_size(w,h, edge, budget); return ceil(w'/28)*ceil(h'/28)
   standar: edge 1568, budget 1568; resolusi tinggi: edge 2576, budget 4784; round = half-to-even
openai_tokens(w,h): p = ceil(w/32)*ceil(h/32); if p > 2500: sf = sqrt(1024*2500/(w*h));
   adj = sf*min(floor(w*sf/32)/(w*sf/32), floor(h*sf/32)/(h*sf/32)); w' = int(w*adj); h' = int(h*adj);
   p = ceil(w'/32)*ceil(h'/32); return ceil(p*1.2)
gemini_tokens(level) = {low 280, medium 560, high 1120, ultra_high 2240, default 1120}
video_tokens = fps * detik * token_per_frame / k_temporal  (+ audio 25/detik untuk Gemini bila dicentang)
biaya = total_token * harga_input / 1e6;  porsi_konteks = total_token / konteks
```
- **Kontrol:** jumlah gambar (1–600, default 10); W × H (preset 512², 1000², 1920 × 1080, 3840 × 2160, A4 1075 × 1520, kustom); vendor/model (Claude standar, Claude resolusi tinggi, GPT-6.3 Astra high, Gemini low/medium/high/ultra, Qwen3.5, Gemma 4 280, SmolVLM); video: durasi (0–3.600 detik), fps (0,5–8), resolusi frame, `k_temporal` (1, 2, 4); toggle audio.
- **Visual:** batang bertumpuk token (teks prompt, gambar, video, audio) vs garis batas konteks; tabel perbandingan vendor untuk input yang sama; readout biaya dengan label "hanya biaya input".
- **Vektor uji** [dijalankan dengan `budget.py`]:
  1. Claude standar: 200 × 200 → 64; 1000 × 1000 → 1.296; 1920 × 1080 → 1456 × 819 → 1.560; 1075 × 1520 → 924 × 1307 → 1.551; 4096 × 512 → 1568 × 196 → 392.
  2. Claude resolusi tinggi: 1920 × 1080 → 2.691; 2000 × 1500 → 3.888; 3840 × 2160 → 2576 × 1449 → 4.784; 2048 × 2048 → 1932 × 1932 → 4.761.
  3. OpenAI `gpt-6-astra` high: 1000 × 1000 → 1.024 patch → 1.229; 2048 × 2048 → 1600 × 1600 → 3.000; 4096 × 512 → 2.458; 1920 × 1080 → 2.040 patch → 2.448; 3840 × 2160 → 2104 × 1184 → 2.442 patch → 2.931.
  4. Biaya 1.000 gambar 1920 × 1080: Opus 5.6 $10,764; Haiku 4.5 (standar) $1,56; GPT-6.3 Astra $19,584; Gemini Carbon $4,48; Gemini Helium $1,68. Contoh resmi Anthropic: 1.000 × 1000² di Opus 5.6 = $5,184.
  5. Video 60 detik: Gemini 1 fps × 70 = 4.200 (high: 16.800); Qwen3.5 2 fps, frame 448² (196) ÷ 2 = 11.760; frame 1280 × 720 (880) → 52.800; Gemma 4 default 32 frame × 70 = 2.240; SmolVLM 1 fps tanpa ubin = 3.840.
  6. 600 gambar 1920 × 1080 di Claude standar = 936.000 token = 93,6% konteks 1.000.000.
- **Kasus tepi:** Anthropic 2000 × 1500: kode referensi memberi 1270 × 952, tabel dokumen menulis 1269 × 952; token sama 1.564 (pakai kode referensi, tampilkan catatan); OpenAI > 30.000 patch pada `original` → "ditolak API"; durasi 0 → token video 0; pembulatan biaya ke sen.

## 8. Spesifikasi gambar, diagram & storyboard video

Semua SVG digambar ulang; tidak ada gambar paper yang disalin. Warna mengikuti MEDIA-PLAN; konvensi modul ini: biru = token/vektor gambar, oranye = token teks, abu = piksel mentah, hijau = parameter yang dilatih, ungu = posisi.

**G1 — Dari piksel ke token patch.** Lima panel kiri → kanan. (1) Gambar `rumah_matahari` 512 × 512 dengan kisi 32 × 32 garis tipis (p = 16). (2) Satu patch diperbesar: 16 × 16 × 3 = 768 angka, panah "ratakan". (3) Kotak "Linear / Conv2d stride 16: 768 → 768" (parameter 590.592) + "posisi" (786.432). (4) Pita 1.024 kotak biru kecil berlabel "token patch encoder". (5) Blok "12 × encoder (ViT)" lalu "pixel shuffle 4×4 → 64 token" lalu "Linear 12.288 → 576" lalu pita 64 kotak biru masuk ke deretan teks oranye `User: <image>×64 Describe …`. Angka tampil: 1.024 patch, 64 token, 576-d. Sumber: SmolVLM config + pengukuran; tata letak diadaptasi dari Gambar 1 Dosovitskiy dkk. 2020 (digambar ulang).

**G2 — Tiga pola menghubungkan visi ke LLM.** Tiga kolom berjudul. (a) "Projector + sisip": encoder → MLP (hijau) → token biru disisipkan di antara token oranye → decoder; contoh LLaVA-1.5, Qwen3.5, SmolVLM, Gemma 4; catatan "panjang konteks bertambah N token gambar". (b) "Resampler / Q-Former": kotak K query terlatih (mis. 32) menghadiri fitur gambar → K token tetap → decoder; contoh BLIP-2, Flamingo; catatan "jumlah token tetap, detail halus bisa hilang". (c) "Cross-attention": decoder teks dengan blok cross-attention berselang yang membaca fitur gambar (panah samping); contoh Flamingo; catatan "konteks tidak bertambah, arsitektur LLM berubah". Di bawah tiap kolom: ikon gembok (beku) atau api (dilatih) untuk tahap 1 dan tahap 2 resep LLaVA. Diadaptasi dari diagram LLaVA, BLIP-2, Flamingo (digambar ulang).

**G3 — Training kontrastif: matriks pasangan.** Kiri: 3 thumbnail (`lingkaran_merah`, `kotak_biru`, `segitiga_hijau`) dan 3 caption Inggris. Tengah: matriks 3 × 3 cosine nyata 4 desimal sesuai sidecar `loss_kontrastif.clip_nyata_3.S` (0,3604 0,1674 0,1508 / 0,1744 0,3619 0,1748 / 0,1572 0,1793 0,3869; loss di kanan dihitung dari angka 4 desimal ini, sedangkan pembulatan 3 desimal memberi 0,236625), diagonal hijau "positif", sel lain abu "negatif dalam batch". Kanan atas (softmax): panah baris dan kolom, rumus \(\mathcal{L}_{\text{CLIP}}\), loss nyata pada skala 10 = 0,236825. Kanan bawah (sigmoid): tiap sel diberi label +1/−1, rumus \(\mathcal{L}_{\text{SigLIP}}\), contoh mainan t = 10, b = −10 → 2,166461. Diadaptasi dari Gambar 1 CLIP dan Algoritma 1 SigLIP (digambar ulang).

**G4 — Resolusi dinamis dan penggabungan patch.** Tiga baris. (1) Resolusi tetap: dokumen A4 dipaksa jadi 224 × 224, teks kabur; label "50 token, teks tak terbaca". (2) Ubin SmolVLM: gambar 1920 × 1080 → diskalakan ke 2048 × 1152 → kisi 4 × 3 ubin 512 + thumbnail global → 13 × 64 = 832 token. (3) Dinamis Qwen3.5: 1920 × 1080 → 1920 × 1088 → kisi 120 × 68 patch → kotak 2 × 2 disorot → 60 × 34 = 2.040 token. Inset kecil: pooling 3 × 3 Gemma 4 (anggaran 280 → 264 token). Angka dari §5.1.

**G5 — M-RoPE: tiga sumbu posisi.** Deret 13 token dari contoh §2.5 sebagai kotak horizontal (oranye teks, biru gambar). Di bawahnya tiga baris angka t, h, w persis: t [0 1 2 3 4 4 4 4 4 4 7 8 9], h [0 1 2 3 4 4 4 5 5 5 7 8 9], w [0 1 2 3 4 5 6 4 5 6 7 8 9]. Di samping: kisi 2 × 3 token gambar dengan label (h, w). Panel kanan: batang 32 pasangan frekuensi Qwen3.5 diwarnai t/h/w secara interleaved (11/11/10) vs versi blok berurutan; catatan "64 dari 256 dimensi head berputar (partial 0,25)". Panel bawah (video): t naik per kelompok 2 frame. Sumber: kode `get_rope_index` + config Qwen3.5-0.8B.

**G6 — Model dengan encoder terpisah vs tanpa encoder.** Dua kolom. Kiri "Gemma 4 31B": patch 16 px → vision tower 27 layer (±550M, 569.548.080 terhitung) → pooling 3 × 3 → Linear 1.152 → 5.376 → decoder 60 layer. Kanan "Gemma 4 12B Unified": patch 48 px (6.912 angka) → LayerNorm → Linear 6.912 → 3.840 → + posisi (1.120 × 2 × 3.840) → Linear 3.840 → 3.840 → decoder 48 layer; jalur visi 49.922.304 (0,42%). Di bawah: tabel kecil skor resmi (MMMU Pro 76,9% vs 69,1%; OmniDocBench 1.5 0,131 vs 0,164) dengan catatan "ukuran model berbeda; efek encoder tidak terisolasi". Sumber: kartu model + config + introspeksi.

**Storyboard animasi opsional "Foto menjadi 64 token" (spesifikasi tidak memuat kandidat video; ini usulan, ±60 detik).**
1. (0–8 dtk) Foto rumah muncul; teks "LLM hanya membaca vektor".
2. (8–18 dtk) Kisi 32 × 32 turun menutupi gambar; penghitung "1.024 patch".
3. (18–28 dtk) Satu patch terbang, diratakan menjadi 768 angka, masuk kotak "encoder".
4. (28–38 dtk) Blok 4 × 4 patch menyatu menjadi satu token; penghitung turun ke 64.
5. (38–48 dtk) 64 token biru meluncur ke deretan teks oranye; label "norma ±47× lebih besar dari kata".
6. (48–60 dtk) Jawaban "a house and the sun" muncul; garis attention dari "sun" menyala di sel (0,6).

## 9. Kesalahan umum, miskonsepsi & tips debugging

**Miskonsepsi wajib (dengan bantahan bernomor).**
1. *"VLM melihat gambar seperti manusia."* Ia menerima deretan vektor patch (64 vektor 576-d di SmolVLM) dalam urutan raster, dengan posisi 2D yang harus disuntikkan (M-RoPE). Tidak ada "fokus mata"; resolusi per patch tetap.
2. *"Gambar hampir gratis dalam konteks."* Full HD = 1.120 (Gemini default), 2.040 (Qwen3.5), 2.448 (GPT-6.3 Astra high), 2.691 token (Claude resolusi tinggi). 600 gambar Full HD di Claude standar = 93,6% konteks 1 juta.
3. *"Encoder visi wajib ada."* Gemma 4 12B Unified tidak punya encoder: Linear dari patch mentah 48 px. EVE/EVEv2 adalah jalur risetnya.
4. *"Kalau model bisa mendeskripsikan gambar, ia pasti bisa menghitung dan membaca teks kecil."* SmolVLM: deskripsi benar, hitung 7 → 6, baca teks gagal tanpa ubin dan berhasil dengan ubin.

**Miskonsepsi tambahan.**
5. *"Setelah projector, token gambar menjadi mirip kata."* Cosine maksimum ke vocabulary 0,188, norma ±47×; logit lens baru membaca "sun"/"door" di layer akhir.
6. *"Peta attention menunjukkan apa yang dilihat model."* Hanya ±10% massa ke gambar; "house" punya sel kedua di langit. Gunakan sebagai petunjuk, bukan bukti (M10).
7. *"Resolusi makin tinggi selalu makin baik."* Vendor sendiri menyebut OCR PDF jenuh di `medium` (Gemini); biaya naik linear dengan jumlah patch.
8. *"Cosine CLIP 0,36 berarti kemiripan rendah."* Peringkat dan skala (100) yang menentukan; modality gap membuat nilai absolut kecil.
9. *"Label bahasa apa pun sama baiknya."* CLIP LAION: Inggris 7/7, Indonesia 5/7.

**Tips debugging (semua teramati di riset ini).**
- `AttributeError`/`ImportError` untuk `AutoModelForVision2Seq` → ganti `AutoModelForImageTextToText`.
- `ModuleNotFoundError: torchvision` saat mengimpor `image_processing_qwen2_vl` → impor kelas `Qwen2VLImageProcessorPil` dari `image_processing_pil_qwen2_vl`.
- `ImportError: Gemma4VideoProcessor requires the Torchvision library` → pakai `Gemma4ImageProcessorPil` langsung.
- `RuntimeError: … not enough memory: you tried to allocate 855638016 bytes` → attention eager pada 17 ubin; set `do_image_splitting=False` atau pakai sdpa untuk generasi.
- `attentions` kosong → model dimuat dengan sdpa; muat ulang dengan `attn_implementation="eager"`.
- Jumlah token gambar tidak sesuai harapan → cetak `(input_ids == image_token_id).sum()` dan `pixel_values.shape` (dimensi ke-2 = jumlah ubin).
- `get_image_features` mengembalikan objek → pasang forward hook pada `model.model.connector`.
- `get_rope_index` Qwen3.5 butuh argumen `mm_token_type_ids` (0 teks, 1 gambar) di 5.27.1.
- `UnicodeEncodeError` saat mencetak token (`Ġ`, karakter CJK) di Windows → `PYTHONIOENCODING=utf-8` dan tulis JSON dengan `encoding="utf-8"`.
- Koordinat bounding box meleset di Claude → normalisasi dengan ukuran sesudah resize, bukan sesudah padding (dokumen Anthropic).

## 10. Bank soal kuis

1. Gambar 448 × 448 dipotong patch 14 × 14 tanpa penggabungan. Berapa patch?
   - Opsi: (A) 784 (B) 1.024 (C) 256 (D) 1.600
   - Jawaban: 1. Penjelasan: 448/14 = 32 per sisi, 32 × 32 = 1.024.
2. Gambar yang sama lalu digabung 2 × 2 sebelum masuk LLM. Berapa token?
   - Opsi: (A) 512 (B) 256 (C) 1.024 (D) 128
   - Jawaban: 1. Penjelasan: penggabungan 2 × 2 membagi jumlah dengan 4: 1.024/4 = 256.
3. Video 30 detik diambil 2 fps, 256 token per frame, kompresi temporal 2. Berapa token video?
   - Opsi: (A) 15.360 (B) 7.680 (C) 3.840 (D) 30.720
   - Jawaban: 1. Penjelasan: 2 × 30 × 256 / 2 = 7.680.
4. Projector MLP dua layer 1.024 → 2.048 → 4.096 dengan bias. Berapa parameternya?
   - Opsi: (A) 10.485.760 (B) 10.491.904 (C) 6.291.456 (D) 8.392.704
   - Jawaban: 1. Penjelasan: 1.024·2.048 + 2.048 + 2.048·4.096 + 4.096 = 10.491.904; opsi A lupa bias, opsi D hanya layer 2.
5. Menurut aturan Anthropic, gambar 700 × 700 (di bawah semua batas) memakai berapa token?
   - Opsi: (A) 625 (B) 653 (C) 900 (D) 490
   - Jawaban: 0. Penjelasan: ⌈700/28⌉ = 25 per sisi, 25 × 25 = 625.
6. Zero-shot dua label dengan skala logit 100; cosine gambar ke label benar 0,36 dan ke label salah 0,25. Peluang label benar kira-kira?
   - Opsi: (A) 0,59 (B) 0,73 (C) ≈ 1,00 (D) 0,36
   - Jawaban: 2. Penjelasan: selisih logit 100 × 0,11 = 11; σ(11) ≈ 0,99998. Nilai cosine kecil tidak berarti ragu.
7. Apa beda utama loss SigLIP dibanding CLIP?
   - Opsi: (A) SigLIP tidak memakai pasangan negatif (B) SigLIP menilai tiap pasangan dengan sigmoid tanpa normalisasi atas seluruh baris (C) SigLIP butuh batch lebih besar agar bekerja (D) SigLIP memakai softmax per kolom saja
   - Jawaban: 1. Penjelasan: semua \(n^2\) sel tetap dipakai (negatif ada, label −1), tetapi tiap sel berdiri sendiri; paper melaporkan sigmoid justru lebih baik pada batch kecil.
8. Pada M-RoPE Qwen, token teks mendapat ID (t, h, w) seperti apa?
   - Opsi: (A) t = 0, h dan w naik (B) t = h = w = indeks biasa (C) hanya t yang terisi (D) h = w = 0
   - Jawaban: 1. Penjelasan: dengan tiga ID sama, rotasi identik dengan RoPE 1D, sehingga perilaku teks tidak berubah.
9. Di SmolVLM-256M, norma rata-rata token gambar setelah connector 146,6 dan embedding kata 3,10; cosine maksimum token gambar ke kata mana pun 0,188. Kesimpulan yang tepat?
   - Opsi: (A) token gambar dipetakan ke kata terdekat sebelum diproses (B) token gambar berada di ruang berdimensi sama tetapi wilayah berbeda, dan LLM belajar membacanya (C) projector gagal dilatih (D) token gambar diabaikan LLM
   - Jawaban: 1. Penjelasan: soft token tidak harus mirip kata; logit lens di layer akhir membaca "sun" dan "door" di sel yang benar.
10. SmolVLM gagal membaca "HALO 2026" dengan 64 token tetapi berhasil dengan 1.088 token. Penjelasan terbaik?
   - Opsi: (A) model teksnya lebih besar saat ubin aktif (B) ubin menaikkan resolusi efektif per huruf (C) prompt berubah (D) kebetulan sampling
   - Jawaban: 1. Penjelasan: generasi greedy, prompt sama; yang berubah hanya jumlah piksel per huruf yang sampai ke encoder.
11. Apa yang menggantikan encoder visi di Gemma 4 12B Unified?
   - Opsi: (A) Q-Former 32 query (B) LayerNorm + Linear dari patch piksel mentah 48 × 48 ke dimensi 3.840 (C) tokenizer gambar diskret VQ (D) cross-attention ke fitur CNN
   - Jawaban: 1. Penjelasan: config dan kelas `Gemma4UnifiedVisionEmbedder`: `Linear(6912 → 3840)`, 6.912 = 48 × 48 × 3; total 49.922.304 parameter.
12. Benchmark POPE mengukur halusinasi objek dengan cara apa?
   - Opsi: (A) menghitung objek fiktif dalam caption panjang (B) menanyakan ya/tidak apakah sebuah objek ada di gambar (C) mengukur jarak edit OCR (D) membandingkan jawaban dua model
   - Jawaban: 1. Penjelasan: POPE adalah "polling-based query method"; caption panjang adalah gaya CHAIR, jarak edit adalah gaya OmniDocBench.

## 11. Latihan & rancangan kode pendamping

**Latihan.**
1. *Audit biaya gambar.* Ambil 5 gambar milikmu (foto, tangkapan layar, dokumen, grafik, panorama). Hitung token di Claude standar, Claude resolusi tinggi, GPT-6.3 Astra high, Gemini default, Qwen3.5, dan Gemma 4 280 dengan `code/patchify.py`. Laporkan skema termurah dan termahal per jenis gambar, dan biaya 10.000 gambar per bulan (harga §5.3, sebut tanggalnya).
2. *Probe halusinasi kecil.* Ubah `code/vlm_cpu.py` untuk membuat gambar berisi 3, 5, 7, 9, dan 11 titik dan bertanya jumlahnya (greedy, tanpa ubin dan dengan ubin). Lalu buat 5 pertanyaan ya/tidak gaya POPE (3 objek ada, 2 tidak ada) untuk `rumah_matahari`. Catat akurasi dan bahas: apakah ubin membantu menghitung seperti ia membantu membaca? (Inferensi CPU kecil, boleh dijalankan; ±1 menit.)
3. *Template label.* Di `code/kontrastif_cpu.py`, ganti caption dengan template "a drawing of {}" / "gambar {}" dan ukur ulang akurasi zero-shot Inggris dan Indonesia. Bandingkan dengan 7/7 dan 5/7.

**Rancangan berkas `code/`** (modul tidak punya berkas `project/`; `meta.project` kosong).

| Berkas | Tujuan | Antarmuka | Tingkat verifikasi | Keluaran yang diharapkan |
|---|---|---|---|---|
| `code/patchify.py` | patch, penggabungan, dan semua kalkulator token (manual, Qwen, Gemma 4, SmolVLM, Pixtral, Claude, OpenAI, Gemini, video) + gambar kisi PNG | fungsi `n_patch`, `n_token`, `smart_resize`, `gemma4_tokens`, `smolvlm_tokens`, `pixtral_tokens`, `claude_tokens`, `openai_tokens`, `video_tokens`; CLI `--w --h --preset` | [dijalankan] (< 1 detik, tanpa torch) | tabel §5.1 dan semua vektor uji §7.1 dan §7.5 persis |
| `code/vlm_cpu.py` | bangkitkan 7 gambar sintetis, inferensi SmolVLM-256M (rev dipin), attention eager tanpa ubin, ekstraksi connector, hidden state 7 layer, logit lens, PCA → aset `vlm-artefak` (bagian projector dan atensi) | argumen `--out`, `--revision`; `torch.set_num_threads(4)`; `dtype=torch.float32` | [dijalankan] (riset: 8 detik ekstraksi, ±1 GB RAM; unduhan 513 MB sekali) | vektor uji §7.2 dan §7.4 (norma 146,636; puncak "sun" di sel 6) |
| `code/kontrastif_cpu.py` | embedding gambar dan bank label CLIP LAION B/32 → matriks kemiripan, zero-shot, sidecar/aset; plus vektor uji loss softmax dan sigmoid | argumen `--labels`, `--out` | [dijalankan] (riset: 6,5 detik; unduhan 605 MB sekali) | vektor uji §7.3 dan §2.2 |
| `code/projector_dari_nol.py` | `ProjectorMLP` (merge + MLP), `MiniResampler` (K query + cross-attention), `CrossAttnBlock` mainan; hitung parameter di `meta`; pseudo-code dua tahap training (beku/latih) | fungsi `hitung_param(model)`, `cek_shape()` | [introspeksi] (training: [tidak dijalankan: kebijakan kode saja]) | 12.588.544 parameter; shape (768, 1.024) untuk grid 48 × 64; resampler K = 64 → (64, d_t) apa pun jumlah patch |

Catatan builder: `vlm_cpu.py` sebaiknya menyimpan juga jawaban greedy dan teks prompt persis (sidecar `vlm_artefak_ref`) agar halaman bisa menampilkan "jawaban model" tanpa menjalankan model.

## 12. Video YouTube terverifikasi

Semua diverifikasi dengan `tools/yt-verify.mjs` pada 2026-12-24 (`ok: true`, playable, embeddable).

| ID | Judul persis | Kanal | Durasi | Tanggal | Bahasa | Bagian | Alasan cocok | Bukti |
|---|---|---|---|---|---|---|---|---|
| `vAmKB7iPkWw` | Coding a Multimodal (Vision) Language Model from scratch in PyTorch with full explanation | Umar Jamil | 5:46:05 | 2024-08-07 | Inggris | `s-encoder-visi`, `s-projector` | membangun SigLIP + PaliGemma dari nol, termasuk proyeksi fitur gambar | chapter "00:05:52 Contrastive Learning and CLIP", "00:23:00 SigLip", "00:29:13 Vision Transformer", "03:52:05 Image features projection" |
| `TrdevFK_am4` | An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale (Paper Explained) | Yannic Kilcher | 29:56 | 2020-10-04 | Inggris | `s-gambar-jadi-token` | membedah paper ViT | chapter "6:55 Transformers for Images", "10:40 Vision Transformer Architecture" |
| `j3VNqtJUoz0` | Vision Transformer Quick Guide - Theory and Code in (almost) 15 min | DeepFindr | 16:51 | 2023-07-04 | Inggris | `s-gambar-jadi-token` | patching dan embedding dalam kode, ringkas | chapter "01:50 Image patching", "04:13 [CODE] Patching", "06:40 Positional Embeddings" |
| `T9XSU0pKX2E` | OpenAI CLIP: ConnectingText and Images (Paper Explained) | Yannic Kilcher | 48:06 | 2021-01-12 | Inggris | `s-encoder-visi` | objektif kontrastif dan zero-shot | chapter "9:00 Building Zero-Shot Classifiers", "14:40 CLIP Contrastive Training Objective" |
| `iv-5mZ_9CPY` | But how do AI images and videos actually work? \| Guest video by Welch Labs | 3Blue1Brown | 37:20 | 2025-07-25 | Inggris | `s-encoder-visi` (menit 3:37–8:16) | visual ruang embedding bersama CLIP | chapter "3:37 CLIP", "6:25 Shared Embedding Space" |
| `mkI7EPD1vp8` | [CVPR2023 Tutorial Talk] Large Multimodal Models: Towards Building and Surpassing Multimodal GPT-4 | VLP Tutorial 2024 | 42:41 | 2023-06-20 | Inggris | `s-projector` | tutorial LLaVA oleh Chunyuan Li: membangun LMM dari encoder + LLM | deskripsi "CVPR 2023 Tutorial on Recent Advances in Vision Foundation Models … By Chunyuan Li (Microsoft)" |

Lolos verifikasi tetapi tidak dipilih: `dh8Rxhf7cLU` "OpenAI’s CLIP explained! | Examples, links to code and pretrained model" (AI Coffee Break with Letitia, 14:47, 2021-01-26; tanpa chapter, tumpang tindih dengan T9XSU0pKX2E). Catatan: tidak ada video terverifikasi yang membahas model 2026 (Gemma 4 Unified, Qwen3.5) atau tarif token gambar terkini; halaman harus menulis bahwa angka di video sudah usang.

## 13. Referensi

**Paper** (metadata dari arXiv API 2026-12-24; [dicek] = abstrak atau PDF dibuka):
- Dosovitskiy dkk. 2020. *An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale.* ICLR 2021. https://arxiv.org/abs/2010.11929 [dicek]
- Radford dkk. 2021. *Learning Transferable Visual Models From Natural Language Supervision* (CLIP). ICML 2021. https://arxiv.org/abs/2103.00020 [dicek, PDF v1 dibuka]
- Zhai, Mustafa, Kolesnikov, Beyer 2023. *Sigmoid Loss for Language Image Pre-Training* (SigLIP). ICCV 2023. https://arxiv.org/abs/2303.15343 [dicek, PDF v4 dibuka]
- Tschannen dkk. 2025. *SigLIP 2: Multilingual Vision-Language Encoders …* https://arxiv.org/abs/2502.14786 [dicek]
- Liu, Li, Wu, Lee 2023. *Visual Instruction Tuning* (LLaVA). NeurIPS 2023. https://arxiv.org/abs/2304.08485 [dicek]
- Liu dkk. 2023. *Improved Baselines with Visual Instruction Tuning* (LLaVA-1.5). https://arxiv.org/abs/2310.03744 [dicek]
- Li, Li, Savarese, Hoi 2023. *BLIP-2: Bootstrapping Language-Image Pre-training with Frozen Image Encoders and Large Language Models.* ICML 2023. https://arxiv.org/abs/2301.12597 [dicek]
- Alayrac dkk. 2022. *Flamingo: a Visual Language Model for Few-Shot Learning.* NeurIPS 2022. https://arxiv.org/abs/2204.14198 [dicek]
- Wang dkk. 2024. *Qwen2-VL: Enhancing Vision-Language Model's Perception of the World at Any Resolution.* https://arxiv.org/abs/2409.12191 [dicek]
- Bai dkk. 2025. *Qwen2.5-VL Technical Report.* https://arxiv.org/abs/2502.13923 [dicek]
- Bai dkk. 2025. *Qwen3-VL Technical Report.* https://arxiv.org/abs/2511.21631 [dicek]
- Chen dkk. 2024. *How Far Are We to GPT-4V?* (InternVL 1,5). https://arxiv.org/abs/2404.16821 [dicek]
- Laurençon dkk. 2024. *Building and better understanding vision-language models* (Idefics3). https://arxiv.org/abs/2408.12637 [dicek]
- Marafioti dkk. 2025. *SmolVLM: Redefining small and efficient multimodal models.* https://arxiv.org/abs/2504.05299 [dicek]
- Diao dkk. 2024. *Unveiling Encoder-Free Vision-Language Models* (EVE). NeurIPS 2024. https://arxiv.org/abs/2406.11832 [dicek]; Diao dkk. 2025. *EVEv2.* https://arxiv.org/abs/2502.06788 [dicek]
- Liang dkk. 2022. *Mind the Gap: Understanding the Modality Gap in Multi-modal Contrastive Representation Learning.* NeurIPS 2022. https://arxiv.org/abs/2203.02053 [dicek]
- Neo dkk. 2024. *Towards Interpreting Visual Information Processing in Vision-Language Models.* https://arxiv.org/abs/2410.07149 [dicek]
- Wei dkk. 2025. *DeepSeek-OCR: Contexts Optical Compression.* https://arxiv.org/abs/2510.18234 [dicek]
- Sun dkk. 2025 dan Fang dkk. 2026. *LLaVA-UHD v3* https://arxiv.org/abs/2511.21150 dan *v4* https://arxiv.org/abs/2605.08985 [dicek]; Liu dkk. 2026 *CoVisco* https://arxiv.org/abs/2609.39924 [dicek]; Niu dkk. 2025 *NativeRes-LLaVA* https://arxiv.org/abs/2506.12776 [dicek]
- Benchmark: Rohrbach dkk. 2018 *Object Hallucination in Image Captioning* (CHAIR) https://arxiv.org/abs/1809.02156 [dicek judul]; Li dkk. 2023 *POPE* https://arxiv.org/abs/2305.10355 [dicek]; Guan dkk. 2023 *HallusionBench* https://arxiv.org/abs/2310.14566 [dicek]; Wang dkk. 2023 *AMBER* https://arxiv.org/abs/2311.07397 [dicek judul]; Sun dkk. 2023 *LLaVA-RLHF / MMHal-Bench* https://arxiv.org/abs/2309.14525 [dicek]; Mathew dkk. 2020 *DocVQA* https://arxiv.org/abs/2007.00398 [dicek judul]; Masry dkk. 2022 *ChartQA* https://arxiv.org/abs/2203.10244 [dicek judul]; Wang dkk. 2024 *CharXiv* https://arxiv.org/abs/2406.18521 [dicek]; Fu dkk. 2024 *OCRBench v2* https://arxiv.org/abs/2501.00321 [dicek]; Ouyang dkk. 2024 *OmniDocBench* https://arxiv.org/abs/2412.07626 [dicek]; Fu dkk. 2024 *Video-MME* https://arxiv.org/abs/2405.21075 [dicek]
- Gemma Team 2025. *Gemma 3 Technical Report.* https://arxiv.org/abs/2503.19786 [dicek judul]; Guo dkk. 2025 *Seed1.5-VL Technical Report* https://arxiv.org/abs/2505.07062 [dicek judul]

**Dokumentasi vendor** (dibuka 2026-12-24):
- Anthropic Vision: https://platform.claude.com/docs/en/build-with-claude/vision [dicek]; Vision coordinates (kode referensi resize): https://platform.claude.com/docs/en/build-with-claude/vision-coordinates [dicek]
- OpenAI Images and vision: https://developers.openai.com/api/docs/guides/images-vision [dicek]
- Gemini Media resolution: https://ai.google.dev/gemini-api/docs/media-resolution [dicek]; Video understanding: https://ai.google.dev/gemini-api/docs/video-understanding [dicek]

**Model card, config, repositori** (HF API + raw, 2026-12-24):
- SmolVLM-256M-Instruct: https://huggingface.co/HuggingFaceTB/SmolVLM-256M-Instruct [dicek]
- CLIP LAION ViT-B/32: https://huggingface.co/laion/CLIP-ViT-B-32-laion2B-s34B-b79K [dicek]
- Gemma 4 12B Unified (kartu + config): https://huggingface.co/google/gemma-4-12B-it [dicek]
- Qwen3.5-0.8B: https://huggingface.co/Qwen/Qwen3.5-0.8B [dicek]; Qwen4-35B-A3B: https://huggingface.co/Qwen/Qwen4-35B-A3B [dicek]
- Kode transformers 5.27.1 terpasang: `models/idefics3`, `models/qwen2_vl/image_processing_pil_qwen2_vl.py`, `models/gemma4/image_processing_pil_gemma4.py`, `models/siglip/modeling_siglip.py`, `models/qwen3_5/modeling_qwen3_5.py` [dicek, dibaca lokal]

**Cara membaca 5 paper terpenting.**
- *CLIP (2103.00020).* Baca Gambar 1 (tiga panel: training kontrastif, membangun classifier dari teks, zero-shot) dan Gambar 3 (pseudo-code numpy 10 baris). Lalu bagian 2.3–2.5 untuk pilihan arsitektur dan temperatur. Bagian robustness dan broader impact bisa dibaca sekilas; tabel 30 dataset tidak perlu dihafal.
- *SigLIP (2303.15343).* Mulai dari Algoritma 1 (bukan Persamaan 1; lihat §15 tentang tanda b), lalu bagian "efficient implementation" yang menjelaskan mengapa sigmoid tidak butuh all-gather matriks penuh, dan grafik ukuran batch vs akurasi. Inti pesannya: kualitas jenuh di batch ±32k.
- *LLaVA (2304.08485).* Bagian 3 (data instruksi dari GPT-4 berbasis caption + kotak), bagian 4 (arsitektur: encoder CLIP + proyeksi + Vicuna; dua tahap training). Bandingkan dengan catatan LLaVA-1.5 (2310.03744): MLP menggantikan linear, resolusi 336.
- *Qwen2-VL (2409.12191).* Bagian arsitektur: Naive Dynamic Resolution (rumus jumlah token), M-RoPE (gambar dekomposisi t/h/w), dan pemrosesan video 2 frame per patch. Cocokkan dengan config Qwen3.5 di §5.1 untuk melihat apa yang bertahan sampai 2026.
- *Kartu Gemma 4 12B Unified + EVE (2406.11832).* Baca tabel properti dan paragraf "Unified" di kartu, lalu bagian metode EVE tentang mengapa training tanpa encoder lambat konvergen. Ini pasangan bukti untuk `s-native-encoder-free`: satu dari vendor, satu dari riset.

## 14. Glosarium modul

- **Vision–language model**: model yang menerima gambar (dan sering video) bersama teks dan menghasilkan teks; umumnya encoder visi + penghubung + LLM.
- **Vision encoder**: jaringan (biasanya ViT) yang mengubah gambar menjadi deretan vektor patch sebelum diteruskan ke LLM.
- **Patch gambar**: potongan persegi p × p piksel dari gambar; satuan dasar yang diubah menjadi satu vektor.
- **Vision Transformer**: Transformer encoder yang memproses deretan embedding patch gambar (ViT, Dosovitskiy dkk. 2020).
- **Projector**: modul kecil (linear atau MLP, sering didahului penggabungan patch) yang memetakan vektor encoder ke dimensi embedding LLM.
- **Resampler**: penghubung dengan sejumlah tetap query terlatih yang membaca fitur gambar lewat attention dan mengeluarkan token dalam jumlah tetap (Perceiver Resampler, Q-Former).
- **Soft token gambar**: vektor kontinu hasil projector yang disisipkan di posisi placeholder gambar; tidak ada di tabel vocabulary.
- **Resolusi dinamis**: pemrosesan gambar pada (mendekati) resolusi dan rasio aspek aslinya sehingga jumlah token mengikuti ukuran gambar, dengan batas minimum dan maksimum.
- **Kompresi token visual**: teknik mengurangi jumlah token per gambar (gabung 2×2, pooling 3×3, pixel shuffle, resampler, kompresi di dalam ViT).
- **M-RoPE**: Multimodal RoPE; setiap token punya ID posisi (t, h, w) dan pasangan frekuensi rotary dibagi ke tiga sumbu; teks memakai t = h = w.
- **Multimodal native**: kemampuan multimodal dilatih sebagai bagian dari model utama dan dirilis dalam checkpoint yang sama, bukan adaptor terpisah.
- **Encoder-free**: arsitektur VLM tanpa encoder visi terpisah; patch piksel diproyeksikan langsung ke embedding LLM (EVE, Gemma 4 12B Unified).
- **CLIP**: Contrastive Language–Image Pre-training (Radford dkk. 2021); dua encoder dilatih dengan loss softmax simetris atas matriks kemiripan batch.
- **SigLIP**: Sigmoid Loss for Language Image Pre-training (Zhai dkk. 2023); loss sigmoid per pasangan dengan temperatur dan bias terlatih.
- **Grounding visual**: keterkaitan klaim atau kata dalam jawaban dengan wilayah gambar yang benar; lawan dari halusinasi visual.

Istilah tambahan (tidak dimiliki modul lain):
- **Pixel shuffle**: penataan ulang blok r × r token patch menjadi satu token dengan kanal r² kali lebih banyak (space-to-depth); SmolVLM r = 4.
- **Ubin gambar (tiling)**: memotong gambar besar menjadi beberapa ubin beresolusi encoder plus satu thumbnail global.
- **Modality gap**: jarak sistematis antara wilayah vektor gambar dan vektor teks dalam ruang bersama (Liang dkk. 2022).
- **Q-Former**: Querying Transformer BLIP-2; resampler berbasis query terlatih di antara encoder beku dan LLM beku.
- **Logit scale**: pengali cosine sebelum softmax pada CLIP (\(e^{t}\), dibatasi maks 100); kebalikan temperatur.
- **Optical compression**: menyimpan teks sebagai gambar agar dibaca ulang dengan token visual yang lebih sedikit (DeepSeek-OCR).
- **Media resolution**: parameter Gemini yang menetapkan anggaran token per gambar, frame video, atau halaman PDF.

## 15. Catatan ketidakpastian & koreksi

**Koreksi terhadap spesifikasi M34.**
1. *Aha `lab-projector-3d`.* Spesifikasi: "setelah projector, patch gambar menempati ruang yang sama dengan kata, sehingga LLM memprosesnya seperti token biasa." Bukti (§2.3): dimensi sama, tetapi wilayah berbeda (norma 146,6 vs 3,10; cosine maks 0,188; PCA dua klaster terpisah). Usulan kalimat: "Setelah projector, patch gambar hidup di ruang berdimensi sama dengan kata dan diproses LLM seperti token lain, tetapi menempati wilayah sendiri; LLM belajar membacanya, dan di layer akhir posisi patch matahari terbaca 'sun'."
2. *Bahasa caption `lab-kemiripan-gambar-teks`.* Model kontrastif yang muat anggaran unduhan (CLIP LAION B/32, MIT, 605 MB) lemah di label Indonesia (5/7). Alternatif multilingual `google/siglip2-base-patch16-224` (Apache-2.0) berukuran 1.500.800.904 byte F32, melebihi batas ±600 MB per model di brief; `google/siglip-base-patch16-224` (813 MB) hanya Inggris. Keputusan diserahkan ke orchestrator; catatan ini memakai CLIP LAION dan menjadikan kelemahan bahasa sebagai pelajaran.
3. *"Kompresi temporal"* adalah istilah milik M36; M34 memakainya dengan tautan, tidak mendefinisikannya di glosarium.
4. *`lab-atensi-lintas-modal`* tidak punya anchor di spesifikasi; diletakkan di `s-halusinasi-visual` (alasan di §1).

**Koreksi/konfirmasi terhadap catatan pramuka (S2 §5a, S3 §8.4).**
- Terkonfirmasi dari config: Gemma 4 280 soft token; `spatial_merge_size` 2 di Mistral Small 3.2, Qwen4, GLM-5.4, MiniMax-M3; DeepSeek-V4.1 `downsample_ratio` 3 dan `max_image_tokens` 1.024; `mrope_section` di Qwen3.8/Qwen4/GLM-5.4; Gemma 4 12B encoder-free; semua flagship terbuka yang dicek punya `vision_config`.
- Belum dicek: "Gemma 3: 256" (config Gemma 3 tidak dibuka); alasan Seed1.5-VL tetap memakai encoder (laporan tidak dibaca). Koreksi verifikator (24 Des 2026): config Mistral Large 4 **memuat** `vision_config.rope_parameters.rope_theta` = 10.000 (format v5, bersarang di `rope_parameters`), setara `vision_config.rope_theta` 10.000 di Mistral Small 3.2; bahwa keduanya RoPE aksial 2D adalah tafsiran dari kelas Pixtral, belum dibaca dari laporan teknis.
- S3 §8.4: `openai/clip-vit-base-patch32` memang tanpa field lisensi di HF API (dikonfirmasi) → tidak dipakai; diganti `laion/CLIP-ViT-B-32-laion2B-s34B-b79K` (MIT).

**Sumber yang bertentangan atau janggal.**
- *SigLIP Persamaan 1 vs Algoritma 1.* Teks PDF v4 yang diekstrak menulis loss sebagai \(\log \frac{1}{1+e^{z_{ij}(-t\,x_i\cdot y_j + b)}}\), sedangkan Algoritma 1 (`logits = dot * t + b`, `log_sigmoid(labels * logits)`) setara dengan \(-b\) di eksponen. Dengan inisialisasi \(b = -10\), hanya versi Algoritma 1 yang membuat model "mulai dekat prior" seperti yang ditulis paper; implementasi transformers juga mengikuti Algoritma 1. Halaman memakai Algoritma 1.
- *Anthropic 2000 × 1500.* Tabel dokumen: 1269 × 952; kode referensi di dokumen yang sama: 1270 × 952. Token sama (1.564).
- *Tier Claude per model.* Tabel resmi menulis "Claude 4.7 and later models" untuk tier resolusi tinggi; penerapan ke tiap nama model 5.x adalah tafsiran urutan versi.
- *OpenAI multiplier.* Tabel hanya mencantumkan `gpt-6-astra` (1,2) dan seri 5.x; GPT-6.3 Astra diasumsikan mengikuti baris keluarga `gpt-6-astra`; aturan untuk GPT-6 Sol/Luna/Terra tidak tercantum di tabel yang dibaca, sehingga tidak dipakai di lab.

**Belum terverifikasi (jangan ditulis sebagai fakta tanpa cek ulang).**
- Fuyu-8B (Adept, 2023) sebagai perintis encoder-free: dari pengetahuan umum; blog Adept tidak dibuka.
- Flamingo memakai "Perceiver Resampler" dan resep dua tahap LLaVA (projector saja → projector + LLM): dari pengetahuan umum dan ringkasan sekunder; abstrak yang dibuka tidak menyebut rinciannya. Builder sebaiknya membuka bagian 4 paper LLaVA dan bagian 2 Flamingo sebelum menulis detail.
- Definisi rinci CHAIR (CHAIRᵢ, CHAIRₛ) dan tiga setelan POPE (random, popular, adversarial): dari pengetahuan umum; hanya judul/abstrak yang dibuka.
- Encoder Qwen3.5/Qwen4/Gemma 4 31B "berdimensi khas SigLIP so400m": tafsiran dari dimensi config (27 layer, 1.152-d, MLP 4.304), bukan pernyataan resmi.
- Arti `pos_embedding` (1.120, 2, 3.840) Gemma 4 12B sebagai tabel x dan y; arti `image_token_compression_threshold` 1,1 MiniMax-M3; algoritma resize DeepSeek-V4.1, Kimi K3, GLM-5.4.
- Apakah data multimodal masuk sejak awal pretraining model 2026 (selain yang dinyatakan kartu Gemma 4: data pretraining "includes web documents, code, images, audio").
- Klaim vendor Gemini agentic video (hingga 88% lebih hemat, ±7% lebih baik) dan klaim Gemma 4 Unified (latensi lebih rendah): dinyatakan resmi, belum diukur pihak ketiga.
- torchvision tidak terpasang di venv; tidak dicoba `uv pip install --dry-run torchvision` (tidak dibutuhkan aset M34). Bila builder butuh `AutoProcessor` Gemma 4 atau video Qwen, orchestrator perlu memutuskan.
- (verifikator) "Qwen3.5-0.8B = model Qwen terkecil": belum dicek terhadap daftar repo Qwen; tulis "model terkecil yang dicek di riset ini" bila tidak dicek ulang.
- (verifikator) Aturan ubin lama OpenAI (85 + 170 per ubin 512 px untuk `gpt-4o`/`gpt-4.1`) dan tiga contoh resmi (1.229; 3.000; 2.458) tidak terlihat di potongan halaman yang diambil verifikator; tabel multiplier dan langkah A–D terkonfirmasi, dan ketiga angka cocok dengan algoritma.
- (verifikator) Contoh biaya Opus 5.6 ($5,18 dan $19,14): kalimatnya terpotong saat diambil; angka cocok dengan 1.296 dan 4.784 token × $4 per 1M.
- (verifikator) GLM-5.4 "MLP 10.240 hidden" dan "min 16 token", Kimi K3 "27 layer, 1.024-d", serta Llama 4 Scout `pixel_shuffle_ratio` 0,5 (repo gated) tidak dicek ulang.

**Koreksi dari build dan review M34 (26 Des 2026).**
- Logit lens layer 30 (§0 butir 3, §2.3, §7.2 vektor uji 6, dan teks spesifikasi `lab-projector-3d`): di transformers 5.27.1 `hidden_states[30]` SmolVLM **sudah melewati norm akhir** (`logits == lm_head(hidden_states[30])` → True). Riset menerapkan norm lagi (norm ganda), sehingga mendapat 'house' di (4,2)/(5,2) dan 'door' di (5,3)/(5,5). Yang benar: L30 hanya (2,5) ' Sun'; L28 ' Sun' di (0,5), (1,7), (2,5) dan ' Sky' di (0,1). Peluang kata isi tetap terlokalisasi: p(' door') maks 0,1565 di sel pintu (5,3) pada L28, p(' sun') maks 0,2076 di (1,6). Halaman, aset, dan selftest memakai versi yang benar; bukti di `modules/m34-vision-language/code/README.md` §1 dan §3.
- Token Pixtral/Mistral (§5.1, §7.1 vektor 5, sidecar `token_per_gambar`): `PixtralProcessor` meneruskan patch 14 × `spatial_merge` 2 = 28 ke image processor, jadi sisi dibulatkan ke kelipatan 28. Riset memakai 14: 512² 342 → 380, 1024×768 1.026 → 1.064, 300×200 84 → 96; 1920×1080 tetap 1.736. Logika direplikasi dari source, karena `PixtralProcessor` butuh torchvision yang tidak ada di venv.
- G3 matriks CLIP 3×3: sel (1,2) = 0,174747 → 0,1747 (bukan 0,1748; pembulatan ganda). Loss skala 10 = 0,236789 (baris 0,236377, kolom 0,237201), bukan 0,236825. Posisi teks sesudah gambar = 24, bukan 25 (§7.2); cosine per layer riset memang dihitung dengan 24 posisi.
- Kini terverifikasi builder dari sumber primer: Fuyu-8B tanpa image encoder (kartu `adept/fuyu-8b`, CC BY-NC 4.0); resep dua tahap LLaVA (595K pasangan CC3M, tahap 1 hanya W; ar5iv 2304.08485 §4); Flamingo Perceiver Resampler dan gerbang tanh berinisialisasi 0 (ablasi −4,2%; 2204.14198); BLIP-2 32 query × 768 vs fitur 257 × 1.024; nama CHAIR_I/CHAIR_S; tiga setelan POPE (random/popular/adversarial) dari badan paper POPE.
- Dikonfirmasi dari config aset `konfig-model` (sebelumnya tafsiran): Mistral Large 4 vision `rope_type` 'axial'; Kimi K3 encoder 27 layer 1.024-d dengan merge 2×2; GLM-5.4 `projection_intermediate_size` 10.240; MiniMax-M3 penggabungan 2×2 di `img_token_compression_config`.
- Waktu CPU dengan beban paralel: ekstraksi SmolVLM 5,7–6,3 detik (riset 8 detik); jawaban dengan ubin 22,0–24,1 detik vs 1,3–1,9 detik tanpa ubin. Delapan jawaban greedy identik dengan riset. Jendela konteks Gemini Helium tidak ada di riset, jadi Lab 34.4 menampilkan "—"; konteks SmolVLM 8.192 dibaca dari `max_position_embeddings`.
- Review (54 fakta, 2 salah): (1) penjelasan kuis 9 ("logit lens di layer akhir membaca sun dan door di sel yang benar") bertentangan dengan temuan di atas dan kini memakai layer 28; (2) kalimat "model kecil dan menengah Apache-2.0 atau MIT, flagship terbesar lisensi kustom" tidak cocok dengan tabel, karena satu-satunya MIT adalah DeepSeek-V4.1-Flash (763B). Label klaim ditambah untuk harga vendor tertutup, system card GPT-5 (0,87 vs 0,09; resmi), dan GPT-4V 31,42% di HallusionBench (terukur).

### Log verifikasi (24 December 2026)

Verifikator independen; sumber primer dibuka ulang pada 24 Des 2026. Skrip di `.work/scratch/verifikasi-M34/`.

| Klaim | Verdict | Sumber | Perubahan |
|---|---|---|---|
| 36 arXiv ID: penulis pertama, tahun, judul, tanggal di §6 (termasuk 2605.08985, 2609.39924, 2511.21150, 2510.18234, 2506.12776) | benar | arXiv API (export.arxiv.org) | — |
| Kutipan abstrak ViT, CLIP, SigLIP (termasuk 84,5% dua hari empat TPUv4), SigLIP 2, LLaVA, LLaVA-1.5 (1,2M, ±1 hari 8-A100), Flamingo, Qwen2-VL, Qwen2.5-VL, Qwen3-VL, InternVL 1,5, EVE, EVEv2, Neo (70%), DeepSeek-OCR (97%, ±60%), POPE, AMBER, LLaVA-RLHF, CharXiv, OCRBench v2, OmniDocBench, Video-MME, SmolVLM | benar | abstrak via arXiv API | — |
| Kutipan BLIP-2 "frozen image encoders and frozen large language models" | salah (kutipan terpotong) | abstrak 2301.12597: "off-the-shelf frozen pre-trained image encoders and frozen large language models" | §2.3 diperbaiki |
| HallusionBench "entangled language hallucination and visual illusion" ditandai [abstrak] | sebagian salah: frasa berasal dari judul; 31,42% benar | judul + abstrak 2310.14566 | §2.8 diperbaiki, ditambah 346 gambar / 1.129 pertanyaan |
| 7 ID video (judul, kanal, durasi, tanggal, chapter, embeddable) | benar | `tools/yt-verify.mjs` | — |
| SmolVLM-256M-Instruct: Apache-2.0, sha d039ab0d…, 256.484.928 parameter, 513.028.808 byte, `scale_factor` 4, `image_token_id` 49.190, `use_base_siglip` | benar | HF API + config.json | — |
| CLIP LAION B/32 MIT dan sha 1a25a446…; `openai/clip-vit-base-patch32` tanpa lisensi; siglip2-base 1.500.800.904 byte; siglip-base 812.672.320 byte | benar | HF API | — |
| Tanggal repo dan lisensi peta VLM (Qwen3.5-0.8B 2026-02-28, Gemma 4 E2B/E4B 2026-03-02, 31B 2026-03-11, 12B 2026-05-23, Kimi K3 2026-06-13, MiniMax-M3 2026-06-02, Step-5 2026-09-20, Mistral Large 4 2026-09-30, GLM-5.4 2026-12-01, Qwen4-35B-A3B 2026-12-03, DeepSeek-V4.1-Flash-1214 2026-12-12 MIT, Llama 4 Scout gated) | benar | HF API | — |
| Kartu Gemma 4 12B Unified: kutipan "eliminates these encoders entirely…", Vision Encoder Parameters (~150M, -, ~550M), konteks 128K/256K, 48 vs 60 layer, MMMU Pro, OmniDocBench 1.5, MATH-Vision | benar | README google/gemma-4-12B-it | — |
| Config: Qwen3.5/Qwen4 `mrope_section` [11, 11, 10], interleaved, 0,25, `head_dim` 256, piksel 65.536–16.777.216, encoder 12×768 / 27×1.152; GLM-5.4 [8, 12, 12], 1,0, maks 8.000; DeepSeek-V4.1 1.024 token, `downsample_ratio` 3, `min_pixels` 295.936; Kimi K3 65.536 patch, 8 fps, kernel waktu 4; Step-5 47 layer, 1.536, 728 px; Gemma 4 `model_patch_size` 48, 280 token, video 32 × 70; Mistral Small 3.2 24 layer, 1.540 px | benar | config.json, preprocessor_config.json, processor_config.json di HF | — |
| MiniMax-M3 "672 px … maks 1.296 pada 1.008²" | benar | preprocessor_config: `size` [672, 672], `max_image_resolution` 1.008, `image_seq_length` 576 | — (catatan: `vision_config.image_size` 2.016 bukan ukuran processor) |
| §15: "config Mistral Large 4 tidak memuat `rope_theta` di `vision_config`" | salah | config.json: `vision_config.rope_parameters.rope_theta` = 10.000 | §15 diperbaiki |
| Anthropic: ⌈w/28⌉ × ⌈h/28⌉; tier 2.576 px / 4.784 (Claude 4.7+) dan 1.568 / 1.568; tabel 1000², 1920 × 1080, 2000 × 1500, 3840 × 2160; batas 128 MB; "roughly three times" | benar | platform.claude.com/docs/en/build-with-claude/vision.md | — |
| Anthropic "maks 600 gambar per permintaan" dan konteks lab "Claude 1.000.000" untuk contoh Haiku 4.5 | tidak lengkap | halaman Vision: 100 per permintaan untuk model berkonteks 200K; tabel model Anthropic (skill claude-api, cache 2026-12-10): Haiku 4.5 200K | §5.2, §5.3, §7.5, fakta lintas modul diberi catatan; sidecar `anggaran_vendor` ditambah |
| Harga input Opus 5.6 $4, Sonnet 5.6 $2, Haiku 4.5 $1, Fable 5.2 $8; Opus 5.6 tier resolusi tinggi | benar | halaman Vision (contoh biaya) + tabel model Anthropic + FACTS-RISET | §5.3 dilengkapi |
| OpenAI `gpt-6-astra`: patch 32, `high` 2.500 patch dan 65.535 px, `original` dan `auto`, tolak > 30.000 patch, multiplier 1,2 | benar | developers.openai.com/api/docs/guides/images-vision | — |
| Gemini 4/3 `media_resolution` (280/560/1.120/2.240; video 70/280; audio 25 per detik; PDF 560), PDF "typically saturates at `medium`", mode video auto/static/agentic, "Up to 88% more token-efficient and ~7% higher quality" | benar | aistudio.google.com/docs/media-resolution.md dan video-understanding.md (URL ai.google.dev kini dialihkan ke sana) | — |
| GPT-6.3 Astra $8 dan konteks 1.050.000; Gemini Carbon $4, Neon $3, Helium $1,50 | benar (konsisten) | `_swarm/FACTS-RISET.md` | — |
| Signature `AutoProcessor.from_pretrained`, `AutoModelForImageTextToText.from_pretrained`, `PIL.Image.open`, `Idefics3Processor.__call__`; `AutoModelForVision2Seq` tidak ada; mapping 106 tipe; transformers 5.27.1, Pillow 13.0.0, torch 2.16.0+cpu, tanpa torchvision | benar | `inspect` di venv | — |
| `from_config(config, **kwargs)` berlabel [introspeksi] | kurang tepat | `inspect.signature` 5.27.1 menampilkan `(**kwargs)` | §4.2 diberi catatan |
| Loss batch 3: 0,775906; 0,043035; 2,166461; 0,466818; 2,030857 | benar | dihitung ulang (torch, float64) | — |
| G3 "loss nyata pada skala 10 = 0,236825" dengan matriks 3 desimal | tidak konsisten | matriks 3 desimal memberi 0,236625; 0,236825 berasal dari matriks 4 desimal sidecar | §8 G3 memakai 4 desimal |
| Kalkulator token (Qwen `smart_resize` 9 ukuran, Gemma 4 anggaran 70/280/1.120, Pixtral, SmolVLM, Claude, OpenAI), biaya 1.000 gambar, token video, 855.638.016 byte | benar | dihitung ulang di Python | — |
| Parameter projector (12.588.544; 20.979.712; 7.077.888; 1.179.648; 6.193.152; 30.679.808; 35.652.608), total SmolVLM 256.484.928, jalur visi Gemma 4 Unified 49.922.304, visual Qwen3.5 100.592.896, soal kuis 4 | benar | dihitung ulang | — |
| "1.120–2.691 token setara 750–1.800 kata" | sedikit salah | 1.120 / 1,46 = 767; 2.691 / 1,46 = 1.843 | §2.4 diperbaiki |

### Fakta lintas modul
- `AutoModelForVision2Seq` tidak ada di transformers 5.27.1; kelas pengganti `AutoModelForImageTextToText` memetakan 106 `model_type` — introspeksi [mesin], 2026-12-24
- Tanpa torchvision, transformers 5.27.1 memakai image processor backend PIL (`Idefics3ImageProcessorPil`, `CLIPImageProcessorPil`, `Qwen2VLImageProcessorPil`); `AutoProcessor` Gemma 4 gagal karena `Gemma4VideoProcessor` butuh torchvision — dijalankan [mesin], 2026-12-24
- SmolVLM-256M-Instruct (Apache-2.0, rev d039ab0d, 513.028.808 byte BF16): 256.484.928 parameter = encoder 86.433.024 + connector 7.077.888 + model teks 134.588.736 + lm_head 28.385.280; 64 token per ubin 512; ubin default → 832–1.088 token per gambar — config + processor + meta [mesin], 2026-12-24
- SmolVLM-256M: norma token gambar sesudah connector rata-rata 146,6 vs embedding kata 3,10; cosine maksimum ke vocabulary 0,188; menghitung 7 titik sebagai 6; membaca "HALO 2026" hanya dengan ubin — dijalankan [mesin], 2026-12-24
- Anthropic: token gambar = ⌈w/28⌉·⌈h/28⌉; tier resolusi tinggi (Claude 4.7 ke atas) 2.576 px / 4.784 token, tier standar 1.568 px / 1.568 token; maks 600 gambar per permintaan (100 untuk model berkonteks 200K), batas permintaan 128 MB — platform.claude.com Vision, 2026-12-24
- OpenAI `gpt-6-astra`: patch 32 px, `detail: high` maks 2.500 patch, multiplier 1,2 (1024² → 1.229 token; 2048² → 3.000) — developers.openai.com images-vision, 2026-12-24
- Gemini 4/3 `media_resolution`: gambar 280/560/1.120/2.240 (default 1.120), video 70 token per frame (high 280), audio 25 token per detik, PDF default 560; video static 1 FPS, agentic, auto (default Gemini Helium) — ai.google.dev, 2026-12-24
- Gemma 4 12B Unified (Apache-2.0) encoder-free: `Gemma4UnifiedForConditionalGeneration`, jalur visi 49.922.304 parameter (LayerNorm + Linear 6.912 → 3.840 dari patch 48 px); MMMU Pro 69,1% vs 76,9% (31B) — kartu + config + transformers 5.27.1, 2026-12-24
- Gemma 4 image processor: `max_soft_tokens` ∈ {70, 140, 280, 560, 1.120}, default 280 (512² → 256 token); video 32 frame × 70 — transformers 5.27.1 + processor_config, 2026-12-24
- Qwen3.5/Qwen4: patch 16, gabung 2×2, temporal 2, min 65.536 / maks 16.777.216 piksel (64–16.384 token per gambar), M-RoPE `mrope_section` [11, 11, 10] interleaved, `partial_rotary_factor` 0,25, `head_dim` 256 — config + preprocessor_config, 2026-12-24
- Parameter projector eksak: Qwen3.5-0.8B 12.588.544; Qwen4-35B-A3B 30.679.808; Gemma 4 E2B 1.179.648; Gemma 4 31B 6.193.152; Mistral Small 3.2 35.652.608; SmolVLM-256M 7.077.888 — instansiasi meta transformers 5.27.1 [mesin], 2026-12-24
- CLIP: 400 juta pasangan, batch 32.768, τ awal 0,07, skala logit maks 100; SigLIP: `logits = t·cos + b`, inisialisasi t′ = log 10 dan b = −10 — PDF arXiv 2103.00020v1 dan 2303.15343v4, 2026-12-24
- CLIP LAION ViT-B/32 (MIT, sha 1a25a446): zero-shot 7 gambar sintetis, label Inggris 7/7, label Indonesia 5/7 — dijalankan [mesin], 2026-12-24
