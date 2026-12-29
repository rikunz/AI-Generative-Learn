# R36 — Generasi Gambar & Video di dalam LLM
> Riset swarm • Tanggal: 2026-12-24 • Modul: modules/m36-generasi-multimodal/ • Status: final

## 0. Ringkasan untuk builder

1. **Pertanyaan pemandu dijawab dengan tiga rancangan, bukan satu.** "LLM yang bisa menggambar" bisa berarti (a) LLM memprediksi **token gambar diskret** satu per satu, (b) LLM mengeluarkan **kondisi** dan sebuah proses diffusion/flow menghasilkan **nilai kontinu**, atau (c) LLM/VLM hanya menjadi **text encoder** bagi model diffusion terpisah. Lab 3D `lab-tiga-pola-3d` harus membuat perbedaan ini terasa dalam 30 detik.
2. **Aha pertama (s-token-gambar):** setelah kuantisasi, gambar hanyalah deretan bilangan bulat. Chameleon: gambar 512×512 → **1.024 token** dari codebook **8.192**; kosakata BPE-nya 65.536 sudah **termasuk** 8.192 kode gambar itu (arXiv 2405.09818, dicek). Hitungan \((H/f)(W/f)\) token × \(\log_2 K\) bit adalah inti hitungan wajib.
3. **Token gambar bukan piksel.** Satu token Chameleon mewakili petak 16×16 piksel (768 angka 8-bit) dengan hanya 13 bit indeks. Lab `lab-vq-gambar` menunjukkan galat rekonstruksi turun saat K naik, dan bit per gambar naik hanya \(\log_2 K\) per token.
4. **Aha kedua (s-ar-gambar):** mekanisme "prediksi token berikutnya" yang sama menghasilkan gambar; mutu ditentukan **konteks** model. Di lab n-gram kita: bigram raster hanya 4/100 gambar sah, konteks 2D (atas, kiri) 60/100, konteks 2D + nomor baris 85/100 pada T = 1 (dihitung, §7.3). Ini analogi langsung mengapa Transformer berkonteks panjang + posisi dibutuhkan.
5. **Urutan raster mahal dan tidak alami.** Gambar 1024² dengan f = 16 berarti 4.096 langkah berurutan. VAR memakai 10 langkah per skala untuk 680 token; MaskGIT ±8 langkah (fakta dari riset AI Image R16).
6. **Aha ketiga (s-kepala-diffusion):** kuantisasi membuang informasi; kepala diffusion menghindarinya dengan bayaran beberapa langkah. Di lab: grid 8×8 (6 bit) masih punya galat kuantisasi 0,0652 per titik; flow dengan velocity eksak: **1 langkah meruntuhkan semua titik ke rata-rata data (0,0)**, 5 langkah sudah dekat mode (energy distance 0,104 vs 0,198 untuk grid 8×8). MAR memakai MLP 3 blok lebar 1.024 dan ±100 langkah denoising per token (arXiv 2406.11838, dicek).
7. **Pola (b) punya dua varian yang sering tertukar:** kepala kecil per token (MAR, NextStep-1) vs diffusion **di dalam** Transformer yang sama dengan bobot bersama (Transfusion, BAGEL, HunyuanImage 3.0). HunyuanImage 3.0 berjudul "native autoregressive", tetapi token gambarnya lewat diffusion (R16 AI Image).
8. **Pola (c) adalah arus utama model gambar terbuka 2025–2026.** Text encoder bergeser CLIP → T5-XXL → LLM/VLM: Qwen-Image memakai Qwen2.5-VL-7B (denoiser 20,43 miliar parameter), FLUX.2 [dev] memakai tiga lapis Mistral Small 3 yang digabung jadi vektor 15.360-d, Z-Image dan FLUX.2 [klein] 4B memakai Qwen3-4B (angka config, R14 AI Image). Imagen (2022) adalah asal temuan ini: "generic large language models (e.g. T5) … are surprisingly effective at encoding text for image synthesis" (dicek).
9. **Disiplin vendor (s-kata-vendor) adalah pelajaran utama halaman ini.** Yang resmi dan bisa dikutip: OpenAI menyebut 4o image generation "an autoregressive model natively embedded within ChatGPT" (25 Mar 2025); laporan Gemini 1.0 menulis model "can natively output images using discrete image tokens"; Veo 3 "uses latent diffusion … applied jointly to the temporal audio latents, and the spatio-temporal video latents"; Sora: diffusion + "spacetime patches". Yang **tidak** diungkap: arsitektur GPT Image 2.x, Nano Banana 3, Gemini Omni. Semua klaim pihak ketiga tentang itu berlabel spekulasi.
10. **Claude tidak menghasilkan gambar.** Dokumentasi resmi: "Claude is an image understanding model only … it cannot generate, produce, edit, manipulate, or create images" (dicek 24 Des 2026). Contoh "LLM yang menggambar" jangan memakai Claude.
11. **Video = token × token × waktu.** \(N = T\cdot\frac{H}{r_s p}\cdot\frac{W}{r_s p}\) dengan \(T=(F-1)/r_t+1\). Klip 5 detik 720p 24 fps (f8, patch 2, r_t = 4): 121 frame → 31 frame laten → **111.600 token**; tanpa kompresi temporal 432.000 token (3,87×) dan biaya attention ±15× (dihitung, §2.7). Wan 2.1 720p 81 frame = 75.600 token, cocok dengan riset AI Image R19.
12. **Kompresi temporal bukan sekadar hemat.** Frame bertetangga hampir sama; tanpa kompresi, model membayar kuadratik untuk redundansi. Konsistensi waktu (objek tetap sama, gerak masuk akal) adalah inti kesulitan video, bukan jumlah frame.
13. **Any-to-any pada tanggal riset (24 Des 2026) masih janji yang dipenuhi sebagian.** Gemini Omni (I/O 2026) "can create anything from any input — starting with video", dengan keluaran gambar dan audio "in time". Model terbuka any-to-any ada (HyperCLOVA X 8B Omni, Dynin-Omni) tetapi kecil dan belum memimpin papan mutu.
14. **Model terpadu tidak otomatis lebih baik.** Di papan Arena T2I (16 Des 2026, R16 AI Image) model terpadu terbuka tertinggal: HunyuanImage 3.0 1152, GLM-Image 1012, BAGEL 897, sedangkan pipeline terpisah terbuka Qwen-Image-2.1 1227.
15. **Lab paling bernilai:** `lab-kepala-diffusion` (memperlihatkan rata-rata vs mode dan biaya langkah), lalu `lab-ar-gambar` (konteks menentukan mutu), lalu `lab-anggaran-video`.
16. **Jebakan terbesar builder:** (1) menulis "Nano Banana/GPT Image adalah AR + diffusion" (spekulasi); (2) menyamakan "token gambar" dengan piksel; (3) memakai urutan RNG berbeda dari resep §7 sehingga vektor uji tidak cocok; (4) menyalin angka harga/papan tanpa tanggal (semuanya bertanggal 24 Des 2026 atau sebelumnya).
17. **Rujukan silang wajib:** teori VQ/VAE, diffusion, flow matching, DiT, dan model video rinci ada di kursus AI Image (M09, M11–M14, M16, M19). Halaman ini cukup 1–2 kalimat + tautan untuk teori itu.

## 1. Urutan pengajaran yang direkomendasikan

Urutan outline spesifikasi dipertahankan. Satu penyesuaian: hitungan langkah generasi untuk ketiga pola dikumpulkan di akhir `s-kepala-diffusion` sebagai tabel pembanding, supaya pembaca membandingkan ketiganya setelah semuanya dikenal. Alokasi total 150 menit.

| # | Anchor | Isi | Lab / gambar | Menit |
|---|---|---|---|---|
| 1 | `s-tiga-pola` | Pertanyaan pemandu; tiga rancangan; kompromi mutu, kecepatan, kesatuan model; tabel contoh model terbuka per pola | **`lab-tiga-pola-3d`**, G1 | 15 |
| 2 | `s-token-gambar` | Tokenizer gambar: encoder → kuantisasi vektor → decoder; ukuran codebook; rasio kompresi; hitungan token dan bit (dua ukuran); trade-off kosakata besar (MAGVIT-v2) | **`lab-vq-gambar`**, G2 | 20 |
| 3 | `s-ar-gambar` | Token gambar masuk kosakata LLM (Chameleon); urutan raster; prediksi per skala (VAR) dan paralel (MaskGIT) dalam satu paragraf; sampling dan temperature (rujuk M26) | **`lab-ar-gambar`**, G3 | 25 |
| 4 | `s-kepala-diffusion` | Mengapa menghindari kuantisasi; regresi MSE menghasilkan rata-rata; kepala diffusion/flow per token (MAR, NextStep-1); diffusion di dalam LLM (Transfusion, BAGEL, HunyuanImage 3.0); tabel jumlah langkah tiga pola | **`lab-kepala-diffusion`**, G4 | 25 |
| 5 | `s-llm-sebagai-encoder` | Imagen dan temuan T5; CLIP → T5 → LLM/VLM; lapis mana yang diambil (FLUX.2 tiga lapis); masalah attention kausal vs dua arah (HunyuanVideo vs Wan); AR sebagai perencana (GLM-Image) sebagai jembatan pola (a) dan (c) | (lab 3D, pipeline c) | 15 |
| 6 | `s-kata-vendor` | Tabel "dipublikasikan vs tidak"; kutipan resmi; cara menulis tentang arsitektur yang tidak dipublikasikan (tiga label) | G5 | 15 |
| 7 | `s-video-generatif` | Latent spasio-temporal; VAE causal; kompresi temporal; hitungan token klip 5 detik; biaya attention; audio bersama (Veo 3, LTX-2); konsistensi waktu | **`lab-anggaran-video`**, G6 | 25 |
| 8 | `s-any-to-any` | Gemini Omni, 4o image generation, model terbuka any-to-any; batas pada 24 Des 2026; jembatan ke M37 | — | 10 |

Penanda peta anatomi: `s-token-gambar` dan `s-ar-gambar` menyorot `seg-tokenizer` dan `seg-sampling`; `s-kepala-diffusion` menyorot `seg-sampling` (kepala menggantikan softmax); `s-llm-sebagai-encoder` menyorot `seg-embedding` sampai blok berulang (keluaran LLM dipakai sebagai kondisi, tanpa sampling).

## 2. Penjelasan konsep inti

### 2.1 Tiga pola (`s-tiga-pola`)

**Intuisi.** LLM pada dasarnya mesin \(p(x_i \mid x_{<i})\) atas kosakata diskret. Ada tiga cara menyambungkan mesin itu ke piksel:

| | (a) Token diskret AR | (b) AR + kepala diffusion/flow | (c) LLM sebagai text encoder |
|---|---|---|---|
| Keluaran LLM per langkah | distribusi atas K kode gambar | vektor kondisi \(z_i\) (atau langsung prediksi derau) | **tidak ada sampling**; hanya hidden state teks |
| Siapa membuat nilai gambar | softmax LLM + decoder VQ | kepala kecil (MLP) atau Transformer yang sama, beberapa langkah denoising | model diffusion/flow terpisah (DiT/MMDiT) |
| Representasi gambar | indeks bilangan bulat | vektor kontinu (laten VAE) | laten VAE kontinu |
| Contoh terbuka | Chameleon, Emu3, Emu3.5, Janus-Pro, LlamaGen, VAR | MAR, NextStep-1 (kepala kecil); Transfusion, BAGEL, HunyuanImage 3.0 (diffusion di dalam LLM) | Qwen-Image, FLUX.2, Z-Image, HunyuanVideo, Wan |
| Kesatuan model | penuh: satu kosakata, satu loss | satu backbone, dua loss | dua model, dilatih terpisah |
| Kelemahan khas | rugi kuantisasi; N langkah berurutan | dua jenis loss/sampler; serving khusus | LLM tidak "melihat" hasil; dua sistem |

**Definisi kerja.** Pola ditentukan oleh **apa yang dikeluarkan LLM untuk gambar dan lewat loss apa**: cross-entropy atas kode diskret (a), loss diffusion/flow atas nilai kontinu dengan backbone LLM ikut menerima gradien (b), atau tidak ada loss gambar di LLM sama sekali karena LLM beku sebagai encoder (c). Kerangka "urutan apa, representasi apa, loss apa, berapa evaluasi jaringan" dipakai juga di riset AI Image R16 §2.12.

**Hibrida yang perlu disebut.** GLM-Image (Z.ai, Jan 2026, MIT): AR 9B menghasilkan token gambar ringkas sebagai rencana, lalu decoder DiT 7B merender. Ini pola (a) sebagai perencana + pola (c) sebagai perender (R16 AI Image §2.10). Batas antarpola memang kabur; tabel di atas adalah peta, bukan taksonomi resmi.

**Miskonsepsi.** "Model chat yang menggambar pasti memakai diffusion" atau "pasti autoregresif". Untuk model tertutup, bila vendor tidak menyatakannya, jawabannya **tidak diketahui** (§2.6).

### 2.2 Tokenizer gambar (`s-token-gambar`)

**Intuisi.** Sebelum LLM bisa "menulis" gambar, gambar harus punya kosakata. Tokenizer gambar memotong gambar menjadi petak, meringkas tiap petak menjadi vektor, lalu mengganti vektor itu dengan **nomor entri terdekat** di sebuah codebook. Hasilnya grid bilangan bulat, persis seperti ID token teks.

**Definisi formal (VQ-VAE, van den Oord dkk. 2017; VQGAN, Esser dkk. 2021).** Encoder \(E\) memetakan gambar \(x\in\mathbb R^{H\times W\times 3}\) ke grid laten \(z_e\in\mathbb R^{h\times w\times d}\) dengan \(h=H/f,\ w=W/f\). Codebook \(\mathcal C=\{e_1,\dots,e_K\}\subset\mathbb R^d\). Kuantisasi per posisi:
$$q_{ij}=\arg\min_k \lVert z_{e,ij}-e_k\rVert_2^2,\qquad z_{q,ij}=e_{q_{ij}}.$$
Decoder \(D\) merekonstruksi \(\hat x=D(z_q)\). Loss pelatihan (rekonstruksi + codebook + commitment dengan stop-gradient dan straight-through estimator) diturunkan lengkap di kursus AI Image M09; di sini cukup rujukan.

**Hitungan wajib 1: token dan bit.** Jumlah token dan bit indeks per gambar:
$$N=\frac{H}{f}\cdot\frac{W}{f},\qquad \text{bit}_{\text{token}}=\log_2 K,\qquad \text{bit}_{\text{gambar}}=N\log_2 K.$$
Gambar mentah RGB 8-bit butuh \(24HW\) bit, sehingga rasio kompresi indeks \(=24HW/(N\log_2K)=24f^2/\log_2K\). Contoh (dihitung `m36_vectors.py`, §4):

| Ukuran | f | K | Token N | bit/token | bit per gambar | bit mentah | rasio | model terbuka dengan konfigurasi ini |
|---|---|---|---|---|---|---|---|---|
| 256×256 | 16 | 16.384 | 256 | 14 | 3.584 | 1.572.864 | 438,9× | LlamaGen (f16, K 16.384, dim kode 8) |
| 384×384 | 16 | 16.384 | 576 | 14 | 8.064 | 3.538.944 | 438,9× | Janus / Janus-Pro |
| 512×512 | 16 | 8.192 | 1.024 | 13 | 13.312 | 6.291.456 | 472,6× | Chameleon |
| 512×512 | 8 | 32.768 | 4.096 | 15 | 61.440 | 6.291.456 | 102,4× | Emu3 (gambar) |
| 1024×1024 | 16 | 131.072 | 4.096 | 17 | 69.632 | 25.165.824 | 361,4× | Emu3.5 (IBQ) |

Cara membaca: menggandakan sisi gambar mengalikan N empat kali; menggandakan K hanya menambah **satu bit** per token. Karena itu f (kompresi spasial) jauh lebih menentukan panjang urutan daripada K.

**Miskonsepsi: "token gambar sama dengan piksel".** Satu token Chameleon mewakili petak 16×16×3 = 768 nilai 8-bit (6.144 bit) dengan indeks 13 bit. Token gambar adalah **ringkasan petak yang dipelajari**, bukan warna satu titik. Detail yang tidak tertampung codebook hilang; Chameleon sendiri mengakui tokenizer-nya lemah merekonstruksi gambar dengan banyak teks (arXiv 2405.09818 §2.1, dicek).

**Trade-off ukuran codebook.** MAGVIT-v2 (arXiv 2310.05737, dicek) menunjukkan rekonstruksi membaik saat kosakata membesar, "however, such improvement only extends to generation when the vocabulary size is small, and a very large vocabulary can actually hurt the performance of the language model". K besar = kelas softmax banyak dan jarang muncul per kelas. Ini alasan munculnya kuantizer tanpa codebook eksplisit (FSQ, LFQ) dan token bit (Infinity); rinciannya di AI Image M09/M16.

**Contoh kecil yang dihitung (lab).** Gambar sintetis 32×32, petak 4×4 (N = 64), K = 16 lewat k-means: MSE 0,002417, PSNR 26,17 dB, 256 bit per gambar (rasio 96× terhadap 24.576 bit mentah). K = 4: MSE 0,017174 (17,65 dB), 128 bit (§7.2).

### 2.3 Autoregresif atas token gambar (`s-ar-gambar`)

**Intuisi.** Begitu gambar menjadi grid N bilangan bulat, kita meratakannya menjadi urutan dan meminta LLM melanjutkannya, persis seperti teks. Aturan rantai berlaku tanpa perubahan:
$$p(q_1,\dots,q_N\mid c)=\prod_{i=1}^{N}p(q_i\mid q_{<i},c),$$
dengan \(c\) = prompt teks (token teks di awal urutan).

**Satu kosakata (Chameleon).** Chameleon menambahkan 8.192 kode gambar ke kosakata BPE sehingga totalnya 65.536 (dicek). Satu Transformer, satu softmax, satu loss cross-entropy untuk teks dan gambar. Di urutan, gambar dibungkus token pembatas awal/akhir gambar; laporan Chameleon mencatat training fusi dini ini tidak stabil dan butuh QK-Norm serta penataan ulang normalisasi (R16 AI Image §2.10).

**Urutan raster.** Urutan paling sederhana: baris demi baris, kiri ke kanan, indeks \(i = y\cdot w + x\). Konsekuensi pentingnya: tetangga **atas** sebuah token berada **w langkah** ke belakang. Model yang konteksnya pendek tidak melihatnya (lab `lab-ar-gambar`: bigram raster tidak pernah melihat token di atasnya).

**Hitungan wajib 2a: jumlah langkah raster.** Satu forward per token: N langkah berurutan. Janus-Pro 384²: 576 langkah; 1024² dengan f = 16: 4.096 langkah. Dengan KV cache tiap langkah murah (satu token baru), tetapi **latensi** sebanding N karena langkahnya tidak bisa diparalelkan (KV cache: M17; serving: M39).

**Prediksi per skala (VAR, Tian dkk. 2024, arXiv 2404.02905).** Unit autoregresi diganti dari satu token menjadi satu **peta token** per skala:
$$p(r_1,\dots,r_K)=\prod_{k=1}^{K}p(r_k\mid r_1,\dots,r_{k-1}),$$
semua token dalam satu skala diprediksi paralel. Kode resmi memakai skala 1, 2, 3, 4, 5, 6, 8, 10, 13, 16: total \(\sum p_k^2=680\) token tetapi hanya **10 langkah** (R16 AI Image §2.7, dari kode resmi). Token lebih banyak, langkah jauh lebih sedikit. Setiap skala menyimpan **koreksi residual** terhadap jumlah skala sebelumnya, bukan gambar kecil yang di-upscale.

**Paralel bertopeng (MaskGIT).** Semua token mulai tertutup; tiap langkah membuka token yang paling yakin; ±8 langkah untuk 256 token (R16 AI Image §5.4). Satu kalimat cukup di halaman ini.

**Sampling.** Distribusi \(p(q_i\mid\cdot)\) diambil sampelnya dengan temperature, top-k, top-p, persis seperti teks (M26). Di lab: T rendah membuat sampel seragam dan sering "membosankan" (2d+baris, T = 0,5: 99 dari 100 sah tetapi hanya 18 gambar unik), T tinggi merusak aturan (T = 1,5: 26 sah). Lihat §7.3.

**Miskonsepsi.** "Model AR gambar butuh mekanisme khusus." Tidak: mekanismenya identik dengan LLM teks. Yang berbeda adalah tokenizer, urutan, dan seberapa banyak konteks yang bisa dilihat model.

### 2.4 Token kontinu dan kepala diffusion/flow (`s-kepala-diffusion`)

**Masalah 1: kuantisasi membuang informasi.** Dengan grid B×B pada \([-2,2]^2\) (lebar sel \(\Delta=4/B\)), titik dipetakan ke pusat selnya. Bila titik tersebar merata di dalam sel, galat kuadrat rata-rata per dimensi \(\int_{-\Delta/2}^{\Delta/2}u^2\,du/\Delta=\Delta^2/12\), jadi per titik 2D:
$$\mathbb E\lVert x-c(x)\rVert^2\approx 2\cdot\frac{\Delta^2}{12}=\frac{\Delta^2}{6}.$$
Turunan langkah demi langkah: \(\frac{1}{\Delta}\int_{-\Delta/2}^{\Delta/2}u^2du=\frac{1}{\Delta}\left[\frac{u^3}{3}\right]_{-\Delta/2}^{\Delta/2}=\frac{1}{\Delta}\cdot\frac{2}{3}\cdot\frac{\Delta^3}{8}=\frac{\Delta^2}{12}\). Untuk mengurangi galat setengahnya per dimensi, Δ harus dikali \(1/\sqrt2\), artinya K = B² naik dua kali lipat: **setengah galat = satu bit lagi per titik**.

Pada data GMM `gauss8` lab (8 Gaussian, s = 0,09, radius 1,5), galat eksak dihitung dengan momen parsial Gaussian (rumus §7.4):

| B | K = B² | bit | Δ | galat eksak per titik | Δ²/6 | entropi kelas (bit) | sel terisi (> 10⁻⁶) |
|---|---|---|---|---|---|---|---|
| 4 | 16 | 4 | 1,0 | 0,271445 | 0,166667 | 3,7302 | 16 |
| 8 | 64 | 6 | 0,5 | 0,065210 | 0,041667 | 4,8115 | 32 |
| 16 | 256 | 8 | 0,25 | 0,010930 | 0,010417 | 4,9846 | 100 |
| 32 | 1.024 | 10 | 0,125 | 0,002604 | 0,002604 | 6,3614 | 276 |
| 64 | 4.096 | 12 | 0,0625 | 0,000651 | 0,000651 | 8,2032 | 960 |

Aproksimasi Δ²/6 (massa merata di dalam sel) sudah akurat begitu sel tidak lebih lebar dari ±1,5s: B = 32 (Δ = 0,125 ≈ 1,4s) cocok sampai 6 digit. Untuk grid kasar massa terkumpul tidak merata di dalam sel, sehingga galat eksak bisa lebih besar (B = 4, 8, 16) atau justru lebih kecil (B = 2: 0,573 vs Δ²/6 = 0,667; vektor uji §7.4).

**Masalah 2: regresi langsung menghasilkan rata-rata.** Bila LLM memprediksi nilai kontinu dengan loss MSE, prediksi optimalnya adalah **rata-rata bersyarat** \(\mathbb E[x\mid c]\). Untuk target ±1 dengan peluang sama, prediksi optimal = 0, nilai yang tidak pernah muncul (contoh R16 AI Image §2.9). Pada `gauss8`, rata-rata semua mode adalah (0,0), titik di tengah lingkaran yang tidak punya massa data sama sekali.

**Solusi: kepala diffusion per token (MAR, Li, Tian, Li, Deng & He, NeurIPS 2024, arXiv 2406.11838).** Transformer menghasilkan vektor kondisi \(z_i=f(x_{<i})\). Sebuah MLP kecil \(\varepsilon_\theta\) memodelkan \(p(x_i\mid z_i)\) sebagai proses diffusion **per token**:
$$\mathcal L(z_i,x_i)=\mathbb E_{\varepsilon,t}\left\lVert\varepsilon-\varepsilon_\theta(x_t\mid t,z_i)\right\rVert^2,\qquad x_t=\sqrt{\bar\alpha_t}\,x_i+\sqrt{1-\bar\alpha_t}\,\varepsilon.$$
Gradien mengalir ke \(z_i\), jadi loss ini melatih Transformer juga. Dari paper (dicek): MLP "consisting of a few residual blocks … By default, we use 3 blocks and a width of 1024 channels"; \(z\) ditambahkan ke embedding waktu dan masuk lewat AdaLN; "Using 100 steps is sufficient to achieve a strong generation quality". MAR = varian bertopeng dengan urutan acak.

**Varian flow.** Kepala yang sama bisa dilatih dengan flow matching: \(x_t=(1-t)x_0+t\varepsilon\), target velocity \(v=\varepsilon-x_0\), sampling dengan ODE dari t = 1 ke t = 0. NextStep-1 (arXiv 2508.10711) memakai AR 14B + flow-matching head 157M atas token kontinu 16 kanal (R16 AI Image §2.9). Teori flow matching: AI Image M14.

**Mengapa 1 langkah = rata-rata (dihitung).** Dengan velocity eksak \(v(x,t)=\mathbb E[\varepsilon-x_0\mid x_t=x]\), satu langkah Euler dari t = 1 ke t = 0:
$$x_0^{\text{1 langkah}}=x_1-v(x_1,1)=x_1-\big(x_1-\mathbb E[x_0]\big)=\mathbb E[x_0].$$
Di t = 1, \(x_1\) adalah derau murni yang tidak membawa informasi tentang \(x_0\), sehingga \(\mathbb E[x_0\mid x_1]=\mathbb E[x_0]=(0,0)\) untuk `gauss8`. Jadi kepala diffusion dengan **satu** langkah jatuh kembali ke masalah 2. Dengan lebih banyak langkah, titik bergerak ke mode: dari \(x_1\) = (0,5; −0,3), S = 2 → (0,511; −0,307), S = 5 → (1,069; −0,908), S = 100 → (1,046; −0,950), jarak 0,111 dari pusat mode terdekat (vektor uji §7.4).

**Diffusion di dalam LLM (varian b2).** Transfusion (Zhou dkk. 2024, arXiv 2408.11039): satu Transformer, \(\mathcal L=\mathcal L_{LM}+\lambda\mathcal L_{DDPM}\) dengan λ = 5; attention kausal untuk teks tetapi **dua arah di dalam satu gambar**; patch laten VAE masuk sebagai vektor kontinu. BAGEL (Mixture-of-Transformers, 7B aktif/14B total, rectified flow di laten VAE FLUX) dan HunyuanImage 3.0 (MoE 64 ahli 8 aktif, > 80B total/13B aktif) mengikuti keluarga ini (semua angka dari R16 AI Image §2.10). Rumus masker attention tunggalnya: `mask[i,j] = (j <= i) or (blok[i] == blok[j] and blok adalah gambar)`.

**Hitungan wajib 2b: jumlah langkah tiga pola.**

| Pola | Contoh | Token gambar | Forward backbone berurutan | Evaluasi tambahan |
|---|---|---|---|---|
| (a) raster | 1024², f16 (Emu3.5) | 4.096 | 4.096 (1 token/langkah, dengan KV cache) | — |
| (a) per skala | VAR 256² | 680 | 10 | — |
| (a) bertopeng | MaskGIT 256² | 256 | ±8 | — |
| (b) kepala kecil | MAR 256² | 256 | 64 langkah AR (default MAR) | 100 langkah MLP per token → 25.600 evaluasi MLP kecil |
| (b2) diffusion di dalam LLM | Transfusion/BAGEL | seluruh patch gambar | S langkah denoising, tiap langkah memproses semua patch | — |
| (c) diffusion terpisah | MMDiT 1024², f8 + patch 2 | 4.096 | 1 forward encoder LLM + S langkah DiT (mis. 50, ×2 bila CFG) | — |

Cara membaca: (a) raster murah per langkah tetapi panjang; (c) sedikit langkah tetapi tiap langkah memproses semua token; (b) memindahkan "keacakan kontinu" ke kepala kecil sehingga backbone tidak perlu kuantisasi. Angka MAR 64 langkah dari R16 AI Image §2.9.

### 2.5 LLM atau VLM sebagai text encoder (`s-llm-sebagai-encoder`)

**Intuisi.** Model diffusion butuh tahu apa yang diminta. Bagian "memahami prompt" diserahkan ke model bahasa beku: prompt → hidden state per token → dipakai sebagai kondisi (cross-attention, atau digabung ke urutan dalam MMDiT). LLM **tidak** mengambil sampel token apa pun di pola ini.

**Asal temuan (Imagen, Saharia dkk. 2022, arXiv 2205.11487, dicek).** Imagen memakai "a frozen T5-XXL encoder to map input text into a sequence of embeddings". Abstraknya: "Our key discovery is that generic large language models (e.g. T5), pretrained on text-only corpora, are surprisingly effective at encoding text for image synthesis: increasing the size of the language model in Imagen boosts both sample fidelity and image-text alignment much more than increasing the size of the image diffusion model."

**Pergeseran 2024–2026 (angka dari `config.json` resmi, dibaca riset AI Image R14 §3, 24 Des 2026):**

| Model | Text encoder | Dimensi kondisi | Denoiser (juta parameter) |
|---|---|---|---|
| SD3 Medium | CLIP-L + CLIP-bigG + T5-XXL | 4.096 | 2.028,33 |
| FLUX.1 [dev] | T5-XXL (+ CLIP-L pooled 768) | 4.096 | 11.901,41 |
| FLUX.2 [dev] | Mistral Small 3, **3 lapis digabung** | 15.360 | 32.223,28 |
| FLUX.2 [klein] 4B | Qwen3-4B, 3 lapis | 7.680 | 3.875,54 |
| FLUX 3 Image Klein | Qwen3-VL-4B, 8 lapis | 20.480 | 5.548,68 |
| Qwen-Image | Qwen2.5-VL-7B | 3.584 | 20.430,40 |
| Qwen-Image-2.1 | Qwen3-VL-8B | 4.096 | 7.115,12 |
| Z-Image / Turbo | Qwen3-4B | 2.560 | 6.154,91 |
| SANA 1.6B | Gemma 2 | 2.304 | 1.604,46 |

Qwen-Image sendiri menulis arsitekturnya "built upon three core components": MLLM sebagai "condition encoder", VAE sebagai "image tokenizer", dan MMDiT sebagai "backbone diffusion model" (arXiv 2508.02324 §2.1, dicek). Perhatikan istilahnya: VAE pun disebut *tokenizer*, padahal keluarannya kontinu.

**Mengapa beberapa lapis?** Lapis akhir LLM terspesialisasi untuk memprediksi token berikutnya; lapis tengah sering lebih kaya makna. FLUX.2 mengambil tiga lapis dan menggabungkannya (pipeline diffusers: `text_encoder_out_layers=(10, 20, 30)`, R14 AI Image §4). Ini fakta konfigurasi; alasan desainnya tidak dijelaskan resmi oleh BFL dalam sumber yang kami buka.

**Kausal vs dua arah.** LLM decoder memakai attention kausal: token awal prompt tidak melihat token akhir. HunyuanVideo (arXiv 2412.03603 §4.3, dicek) memakai MLLM decoder-only dan menulis "MLLM is based on causal attention while T5-XXL utilizes bidirectional attention that produces better text guidance for diffusion models. Therefore, we follow [55] to introduce an extra bidirectional token refiner"; token terakhir CLIP-Large dipakai sebagai panduan global. Wan (arXiv 2503.20314, dicek) justru memilih umT5 dan menulis "umT5 outperforms other unidirectional attention mechanism LLMs in composition". Dua tim, dua keputusan berlawanan: bukti bahwa "LLM terbesar = encoder terbaik" bukan hukum.

**Kompromi pola (c).** Kelebihan: tiap komponen bisa diganti dan dilatih terpisah; denoiser bisa kecil dan cepat (Z-Image 6B). Kekurangan: LLM tidak pernah "melihat" gambar yang dihasilkan, jadi edit percakapan multi-giliran dan penalaran visual harus diatur oleh sistem di luar model (penulisan ulang prompt, agent). Riset AI Image R16 §6.2 mencatat Boogu-Image-0.1 (2607.13125) sebagai contoh "unified lewat sistem".

### 2.6 Apa yang benar-benar diungkap vendor (`s-kata-vendor`)

**Aturan menulis (dipakai di seluruh halaman).** Setiap kalimat tentang model tertutup diberi satu dari tiga label (CURRICULUM §6.4): **dinyatakan resmi** (kutipan dokumen vendor, dengan tanggal), **diukur pihak ketiga** (papan voting, benchmark), atau **spekulasi** (blog, survei, analisis kebocoran, "terlihat seperti AR"). Kata kerja ikut label: "OpenAI menyatakan …" vs "beberapa pengamat menduga …".

**Yang dinyatakan resmi (semua dibuka 24 Des 2026):**
- **OpenAI, 4o image generation** — *Addendum to GPT-4o System Card: Native image generation*, 25 Mar 2025: "Unlike DALL·E, which operates as a diffusion model, 4o image generation is an autoregressive model natively embedded within ChatGPT", dan "because it is embedded natively, deep in the architecture of our omnimodal GPT-4o model". Tidak disebut: tokenizer, ukuran, ada tidaknya decoder diffusion tambahan.
- **OpenAI, ChatGPT Images 2.0** — system card, terbit 21 Apr 2026: "The new thinking mode capability introduced along with the model adds reasoning and tool use to the image generation process, allowing the system to integrate live web search data, generate multiple images from a single prompt …". Tidak ada pernyataan arsitektur. Kartu Images 2.5 (Sep 2026) menamai varian Sunburst dan Flare, juga tanpa arsitektur (R16 AI Image; ringkasan pencarian). API 2.6 punya parameter `complexity` = seberapa banyak model merencanakan sebelum merender (R16 AI Image §4.9).
- **Google, Gemini 1.0** — laporan teknis (arXiv 2312.11805): model "are multimodal from the beginning and can natively output images using discrete image tokens". Pernyataan ini tentang Gemini 1.0, bukan Nano Banana 3.
- **Google, Nano Banana 3** — blog 8 Des 2026: "our best and most precise image model yet"; kemampuan (objek terpisah, layer, latar transparan); SynthID dan C2PA Content Credentials. Tanpa arsitektur.
- **Google, Gemini Omni** — blog I/O 2026 (Koray Kavukcuoglu): "Omni is our new model that can create anything from any input — starting with video", "In time we will support output modalities like image and audio", "From the start we built Gemini to be natively multimodal from the ground up". Tanpa arsitektur.
- **Google DeepMind, Veo 3** — Veo 3 Tech Report (sumber kutipan berikut) dan model card (terbit 23 Mei 2025, diperbarui 13 Jan 2026; "covers Veo 3 and subsequent versions"): "Veo 3 uses latent diffusion, in which the diffusion process is applied jointly to the temporal audio latents, and the spatio-temporal video latents. Video and audio are encoded by respective autoencoders into compressed latent representations … During training, a transformer-based denoising network is optimized to remove noise from noisy latent vectors."
- **OpenAI, Sora (2024)** — laporan teknis *Video generation models as world simulators*: "we train text-conditional diffusion models jointly on videos and images of variable durations, resolutions and aspect ratios. We leverage a transformer architecture that operates on spacetime patches of video and image latent codes", serta "Model and implementation details are not included in this report."
- **Anthropic** — dokumentasi vision: "Claude is an image understanding model only. It can interpret and analyze images, but it cannot generate, produce, edit, manipulate, or create images."

**Yang tidak diungkap (pada 24 Des 2026):** arsitektur GPT Image 2/2.5/2.6, Nano Banana (semua versi), Gemini Omni, Veo 3.1 di luar rujukan ke kartu Veo 3, Sora 2, Midjourney, Seedream ≥ 4.5, MAI-Image, Muse Image, Grok Imagine, Kling (R16 dan R19 AI Image; pencarian kami tidak menemukan dokumen resmi baru). The Next Web melaporkan OpenAI menolak menyebut GPT Image 2 diffusion, AR, atau hibrida (sumber sekunder, dicatat pramuka S2; tidak kami buka).

**Cara menulis tentang arsitektur yang tidak dipublikasikan (aturan praktis).**
1. Mulai dari kalimat resmi terakhir dan tanggalnya; jangan memperluasnya ke versi berikutnya ("4o image generation adalah AR" **tidak** berarti "GPT Image 2.6 adalah AR").
2. Bila menyebut dugaan, sebut siapa yang menduga dan dasar dugaannya, lalu label "spekulasi".
3. Perilaku yang teramati (mis. gambar muncul bertahap dari atas ke bawah di antarmuka) **bukan** bukti arsitektur; antarmuka bisa menampilkan pratinjau apa pun.
4. Pertanyaan yang bisa dijawab tanpa arsitektur: harga, latensi, provenance (SynthID, C2PA), batas kebijakan. Tulis itu sebagai pengganti.

### 2.7 Video generatif (`s-video-generatif`)

**Intuisi.** Video adalah tensor \(F\times H\times W\times 3\) dengan redundansi waktu sangat besar: frame berurutan hampir identik. Model video modern mengompres ruang **dan** waktu ke laten, memotong laten menjadi patch ruang-waktu, lalu menjalankan diffusion/flow Transformer atas token itu (Sora, Veo 3, Wan, HunyuanVideo). Model AR diskret juga ada (Emu3), dengan token jauh lebih banyak.

**VAE causal dan rumus jumlah token.** Pada VAE video causal (konvolusi temporal hanya melihat masa lalu), frame pertama dikodekan sendiri, sehingga jumlah frame yang sah berbentuk \(F=r_t k+1\):
$$T=\frac{F-1}{r_t}+1,\qquad N=T\cdot\frac{H}{r_s\,p}\cdot\frac{W}{r_s\,p},$$
dengan \(r_s\) kompresi spasial VAE, \(r_t\) kompresi temporal, p ukuran patch DiT (diasumsikan p = 1 di sumbu waktu, seperti Wan/HunyuanVideo; rumus R19 AI Image §2.10).

**Hitungan wajib 3: klip 5 detik (dihitung, §4).**
- Wan 2.1 720p: `sample_fps = 16` di konfigurasi resmi (dicek), 81 frame ≈ 5,06 detik; \(r_s=8, p=2, r_t=4\): \(T=(81-1)/4+1=21\), \(h=720/16=45\), \(w=1280/16=80\) → **N = 21·45·80 = 75.600**. Cocok dengan R19 AI Image.
- Klip 5 detik 720p **24 fps**, konfigurasi sama: 5·24 = 120 → dibulatkan ke bentuk 4k+1 = 121 frame → T = 31 → **N = 111.600**.
- Tanpa kompresi temporal (\(r_t=1\)): 120 frame laten → **N = 432.000** (3,87× lebih banyak).
- f16 + patch 1 (gaya HunyuanVideo-1.5): token per frame sama dengan f8 + patch 2 → 111.600 juga. Yang menentukan adalah \(r_s p\).
- Gaya LTX-2 (\(r_s=32, r_t=8\), patch 1), 512×768, 121 frame: T = 16, N = 16·16·24 = **6.144** (sama dengan R19 AI Image).
- Gaya Emu3 (token diskret AR, 4×8×8, kelompok 4 frame), 512×512, 120 frame: T = 30, N = 30·64·64 = **122.880 token = 122.880 langkah AR berurutan**.

**Biaya attention.** Satu lapis self-attention penuh ≈ \(4N^2d\) FLOP (QKᵀ dan AV masing-masing \(2N^2d\)). Untuk d = 5.120: N = 111.600 → 255,07 TFLOP per lapis; N = 432.000 → 3.822 TFLOP per lapis. Rasio \((432.000/111.600)^2=14{,}98\). **Mengurangi token 3,87× memangkas attention ±15×**; itulah alasan utama kompresi temporal. Rumus \(4N^2d\) dicocokkan dengan `FlopCounterMode` oleh riset AI Image R19 §2.10.

**Audio bersama.** Veo 3 mendenoise laten audio temporal dan laten video spasio-temporal **bersama** (resmi, dikutip di §2.6). LTX-2 terbuka memakai dua aliran (video, audio) yang saling cross-attention (R19 AI Image §2.10). Akibatnya gerak bibir dan bunyi bisa selaras tanpa model terpisah.

**Miskonsepsi: "video hanyalah banyak gambar".** Bila tiap frame dibuat independen, objek berubah bentuk, warna berkedip, dan gerak tidak konsisten. Riset AI Image R19 §10.3 melatih video mini di CPU: tanpa attention temporal, setiap frame benar (100%) tetapi **0%** lintasan lurus; dengan attention penuh 85–93% (satu seed per varian). Konsistensi waktu adalah inti kesulitan video, dan itu dibayar dengan token ruang-waktu yang saling melihat.

### 2.8 Any-to-any (`s-any-to-any`)

**Definisi kerja.** Model any-to-any menerima dan menghasilkan beberapa modalitas (teks, gambar, audio, video) di dalam **satu** model, bukan lewat pipeline alat yang disambung. Ini perluasan alami pola (a) atau (b): setiap modalitas mendapat tokenizer atau kepala sendiri, tetapi backbone-nya satu.

**Status pada 24 Des 2026.**
- **Tertutup.** Gemini Omni (Google, I/O 2026): keluaran **video dulu**; gambar dan audio sebagai keluaran dijanjikan "in time" (dinyatakan resmi). 4o image generation (Mar 2025) adalah contoh resmi model omnimodal yang keluaran gambarnya disebut "natively embedded". Blog Gemini Omni menyebut Gemini Omni Flash mulai digulirkan pada hari pengumuman (I/O 2026; metadata blog `datePublished` 2026-05-19, cocok dengan TechCrunch); riset AI Image R19 mencatat versi 1.0–1.2 bertanggal 30 Jun → 5 Nov 2026 (kemungkinan tanggal versi, belum kami cocokkan; §15).
- **Terbuka.** HyperCLOVA X 8B Omni (arXiv 2601.01792, v1 5 Jan 2026, dicek): "supports text, audio, and vision as both inputs and outputs", lewat "a shared next-token prediction interface over an interleaved multimodal sequence, while vision and audio encoders inject continuous embeddings". Dynin-Omni (arXiv 2604.00007, dicek): "an open-source 8B-scale native omnimodal masked-diffusion model" untuk teks, gambar, dan suara. Model terpadu gambar (Janus-Pro, BAGEL, Show-o2, Emu3.5) bersifat "paham + buat" tetapi keluarannya hanya teks dan gambar.
- **Omni untuk suara** (Thinker–Talker, full-duplex) dibahas M35; keluaran gambarnya tidak ada.

**Batas pada tanggal riset (aturan praktis, disarikan dari data di atas).** (1) Model any-to-any terbuka masih di skala ±8B dan tidak muncul di puncak papan mutu gambar; (2) model tertutup terdepan pun meluncurkan modalitas keluaran bertahap; (3) bukti publik tentang manfaat "satu model untuk semua" masih berupa demo kemampuan (edit percakapan, konsistensi karakter), bukan perbandingan terkontrol terhadap pipeline terpisah dengan anggaran sama. Model terpadu tidak selalu lebih baik (§0 butir 14). World model interaktif (Genie 4, Cosmos 3) adalah langkah berikutnya: dibahas M37.

## 3. Detail arsitektur & layer

Modul ini membedah **alur data** tiga pipeline, bukan satu arsitektur. Tabel di bawah memakai konfigurasi resmi yang sudah dibaca (sumber per baris). Angka yang tidak bisa diverifikasi ditulis "—".

### 3.1 Pola (a): token diskret AR — contoh Janus-Pro / Chameleon

| # | Komponen | Operasi | Hyperparameter (sumber) | Shape keluaran (contoh 384² Janus) | Parameter |
|---|---|---|---|---|---|
| 1 | Prompt | tokenizer teks BPE | — | (L_teks,) id | — |
| 2 | Encoder VQ (hanya saat training/edit) | konvolusi + downsample | f = 16 (arXiv 2410.13848, dicek) | 24×24×d | — |
| 3 | Kuantisasi | argmin jarak ke codebook | K = 16.384 (dicek) | 24×24 indeks → 576 id | codebook K×d |
| 4 | Embedding gambar | lookup + adaptor MLP 2 lapis | "generation adaptor … two-layer MLPs" (dicek) | 576×d_model | — |
| 5 | LLM | Transformer kausal atas [teks; ⟨img⟩; token gambar] | Janus: DeepSeek-LLM 1,3B; Janus-Pro: 7B (R16) | (L_teks+576)×d_model | 1,3B / 7B |
| 6 | Kepala gambar | linear → logit K | K = 16.384 | 576×16.384 | d_model×K |
| 7 | Sampling | T, top-k/p, CFG (M26) | — | 576 id | — |
| 8 | Decoder VQ | lookup kode + konvolusi upsample | f = 16 | 384×384×3 | — |

Chameleon berbeda di satu hal penting: kode gambar adalah bagian dari **satu** kosakata BPE 65.536 (bukan kepala terpisah), gambar 512² = 1.024 token, K = 8.192 (dicek). Janus memisahkan encoder untuk **memahami** (SigLIP-Large-Patch16-384) dan tokenizer VQ untuk **membuat** (dicek: "For the vision encoder used in understanding tasks, we select SigLIP-Large-Patch16-384 … The generation encoder has a codebook of size 16,384 and downsamples images by a factor of 16").

### 3.2 Pola (b): AR + kepala diffusion — contoh MAR dan NextStep-1

| # | Komponen | Operasi | Hyperparameter | Shape keluaran | Catatan |
|---|---|---|---|---|---|
| 1 | Tokenizer kontinu | encoder VAE (tanpa kuantisasi) | laten per petak, mis. 16 kanal (NextStep-1, R16) | h×w×C | token = vektor, bukan id |
| 2 | Backbone | Transformer (kausal untuk AR raster; dua arah + topeng untuk MAR) | MAR-H 943M (R16) | posisi i → \(z_i\in\mathbb R^{d}\) | tidak ada softmax gambar |
| 3 | Kondisi kepala | \(z_i\) + embedding waktu t → AdaLN | "z is added to the time embedding … via AdaLN" (dicek) | — | — |
| 4 | Kepala diffusion | MLP residual: LN → Linear → SiLU → Linear | 3 blok, lebar 1.024 (dicek) | \(\hat\varepsilon\in\mathbb R^C\) | dievaluasi S kali per token |
| 5 | Sampler kepala | DDPM/DDIM atau ODE flow | ±100 langkah cukup (dicek) | \(x_i\in\mathbb R^C\) | NextStep-1: kepala flow 157M, backbone 14B (R16) |
| 6 | Decoder VAE | konvolusi upsample | — | H×W×3 | — |

**Perkiraan ukuran kepala (aturan praktis, struktur diasumsikan):** satu blok dengan dua Linear 1.024×1.024 + bias ≈ 2,1 juta parameter, ditambah modulasi AdaLN (orde 1–3 juta per blok). Tiga blok: orde ±10 juta, kira-kira 1% dari backbone 943M. Angka persis harus dibaca dari kode resmi `LTH14/mar` bila dipakai di halaman.

**Varian b2 (diffusion di dalam LLM).** Tidak ada kepala terpisah yang berarti: patch laten masuk lewat proyeksi linear/U-Net kecil, Transformer yang sama memproses token teks (kausal) dan patch gambar (dua arah dalam satu gambar), dan keluaran di posisi patch adalah prediksi derau/velocity. Tabel masker:

| Skema | teks→teks | gambar→gambar (gambar sama) | gambar→teks sebelumnya | Contoh |
|---|---|---|---|---|
| Kausal penuh | kausal | kausal | ya | Chameleon, Emu3 |
| Kausal + dua arah dalam gambar | kausal | penuh | ya | Transfusion, BAGEL, HunyuanImage 3.0 |
| Per skala | — | penuh dalam satu skala | skala sebelumnya | VAR |

(Sumber: R16 AI Image §3.4.)

### 3.3 Pola (c): LLM sebagai encoder — contoh Qwen-Image

| # | Komponen | Operasi | Hyperparameter (config resmi; R14 AI Image) | Shape keluaran (1024²) | Parameter |
|---|---|---|---|---|---|
| 1 | Prompt + template | tokenizer Qwen | — | (L,) id | — |
| 2 | Condition encoder | Qwen2.5-VL-7B, hidden state | dim 3.584 | L×3.584 | ±7B (beku) |
| 3 | Proyeksi teks | 3.584 → 3.072 (wajib ada agar joint attention berdimensi sama; bentuk persisnya di kelas `QwenImageTransformer2DModel` diffusers belum kami baca) | — | L×3.072 | — |
| 4 | Laten awal | derau Gaussian | VAE f8, 16 kanal | 128×128×16 | — |
| 5 | Patchify | 2×2 → 64 angka per token | p = 2 | 4.096×64 → 4.096×3.072 | — |
| 6 | MMDiT | 60 blok double-stream, 24 head, joint attention teks+gambar, RoPE 3 sumbu (16, 56, 56) | d = 3.072 | (L+4.096)×3.072 | 20.430,40 juta |
| 7 | Sampler | flow ODE, S langkah (mis. 50; ×2 bila CFG) | — | 128×128×16 | — |
| 8 | Decoder VAE | konvolusi | — | 1024×1024×3 | — |

Hitungan cek: \(1024/8=128\); \(128/2=64\); \(64^2=4.096\) token gambar; tiap token \(2\cdot2\cdot16=64\) angka. Text encoder dijalankan **sekali**; MMDiT dijalankan S kali (×2 dengan CFG). Untuk 50 langkah + CFG itu 100 forward atas ±4.096 + L token.

### 3.4 Video: DiT laten — contoh Wan 2.1 14B dan VAE video

Satu blok Wan 2.1 T2V-14B (dibangun dari config dan dicek persis terhadap metadata safetensors oleh R19 AI Image §3.3):

| Bagian | Operasi | Parameter |
|---|---|---|
| patch_embedding | Conv3d 16 → 5.120, kernel = stride (1, 2, 2) | 332.800 |
| condition_embedder | MLP waktu + proyeksi teks 4.096 → 5.120 (teks dari umT5) | 232.048.640 |
| attn1 | self-attention penuh ruang-waktu, RoPE 3D | 104.888.320 |
| attn2 | cross-attention ke token teks | 104.888.320 |
| ffn | 5.120 → 13.824 → 5.120 | 141.576.704 |
| per blok (termasuk norm dan tabel modulasi) | | 351.394.304 |
| 40 blok | | 14.055.772.160 |
| **total** | | **14.288.491.584** |

VAE video (faktor t, h, w dan kanal; R19 AI Image §3.4):

| VAE | (r_t, r_s, r_s) | C | Catatan |
|---|---|---|---|
| Wan 2.1 | 4, 8, 8 | 16 | causal |
| Wan 2.2 TI2V | 4, 16, 16 | 48 | patchify 2 di piksel |
| HunyuanVideo | 4, 8, 8 | 16 | — |
| HunyuanVideo-1.5 | 4, 16, 16 | 32 | — |
| LTX-Video / LTX-2 | 8, 32, 32 | 128 | encoder causal, decoder tidak |
| Cosmos 3 | 4, 16, 16 | 48 | memakai ulang VAE Wan 2.2 |
| Emu3 (token diskret) | 4, 8, 8 | K = 32.768 | "4× compression in the temporal dimension and 8×8 compression in the spatial dimension" (dicek) |
| Cosmos Tokenizer (NVIDIA) | 4 atau 8; 8 atau 16 | kontinu (CV) atau diskret (DV) | "total compression factor of up to 2048x (=8x16x16)" (README, dicek) |

## 4. Kode terverifikasi & referensi fungsi

**Kartu fungsi.** `meta.fns` modul ini kosong: tidak ada kartu fungsi wajib. Kode pendamping ditulis dengan NumPy murni (tanpa library baru), sehingga jalan di venv kursus tanpa instalasi. Semua potongan di bawah diambil dari skrip riset `.work/scratch/riset-M36/m36_vectors.py` yang dijalankan penuh di CPU (±2 detik, Python 3.12, numpy 2.5.5); RNG = `project/llm_mini/rng.py` (replika `IMG.rng`, mulberry32 + Box–Muller).

### 4.1 `code/vq_gambar_mainan.py` — gambar → token diskret `[dijalankan]`

```python
import math, numpy as np
from llm_mini.rng import Rng          # replika IMG.rng (mulberry32)

def gambar_sintetis(H=32, W=32, seed=36, amp=0.06):
    """Rumah di bukit + matahari; tekstur = 3 uniform per piksel (urutan y, x, kanal)."""
    img = np.zeros((H, W, 3)); r = Rng(seed)
    for y in range(H):
        for x in range(W):
            t = y / (H - 1); u = x / (W - 1)
            c = (0.35 + 0.25 * t, 0.55 + 0.20 * t - 0.10 * u, 0.95 - 0.15 * t)   # langit
            if (x - 23) ** 2 + (y - 8) ** 2 <= 25:            c = (1.00, 0.85, 0.25)  # matahari
            if y >= 22 + abs(x - 16) // 8:                    c = (0.30, 0.62, 0.28)  # bukit
            if 10 <= y <= 14 and abs(2*x - 19) <= 2*y - 19:   c = (0.45, 0.20, 0.18)  # atap
            if 6 <= x <= 13 and 15 <= y <= 23:                c = (0.80, 0.35, 0.30)  # dinding
            if 9 <= x <= 10 and 19 <= y <= 23:                c = (0.35, 0.22, 0.15)  # pintu
            for ch in range(3):
                img[y, x, ch] = min(1.0, max(0.0, c[ch] + amp * (r.uniform() - 0.5)))
    return img

def patches(img, p):                  # urutan raster blok, tiap patch diratakan (y, x, kanal)
    H, W, _ = img.shape
    return np.array([img[by*p:(by+1)*p, bx*p:(bx+1)*p, :].reshape(-1)
                     for by in range(H // p) for bx in range(W // p)])

def kmeans_det(X, K, iters=50):
    """Init farthest-first dari patch 0 (seri -> indeks terkecil), lalu Lloyd.
    Seri penugasan -> centroid berindeks terkecil; klaster kosong -> centroid lama."""
    C = [X[0].copy()]; d2 = ((X - C[0]) ** 2).sum(1)
    while len(C) < K:
        j = int(np.argmax(d2)); C.append(X[j].copy())
        d2 = np.minimum(d2, ((X - X[j]) ** 2).sum(1))
    C = np.array(C); assign = None
    for it in range(1, iters + 1):
        a = ((X[:, None, :] - C[None, :, :]) ** 2).sum(2).argmin(1)
        if assign is not None and np.array_equal(a, assign):
            return C, a, it - 1
        assign = a
        for k in range(K):
            if (a == k).any(): C[k] = X[a == k].mean(0)
    return C, assign, iters
# rekonstruksi = C[a] disusun kembali; MSE = rata-rata kuadrat selisih semua 3.072 nilai
```

Keluaran nyata (gambar 32×32, bit mentah 24.576):

```text
p  K   token iterasi kode  MSE        PSNR(dB)  bit/gambar  angka di codebook
4  4   64    3       4     0.0171739  17.6513   128         192
4  8   64    2       8     0.00662943 21.7852   192         384
4  16  64    1       16    0.00241697 26.1673   256         768
4  32  64    1       32    0.000164054 37.8501  320         1536
2  16  256   2       16    0.00214796 26.6797   1024        192
2  64  256   3       64    0.00020003 36.9891   1536        768
8  8   16    1       8     0.00694704 21.5820   48          1536
8  16  16    1       16    0          inf       64          3072
```

Baris terakhir adalah jebakan edukatif: K = N berarti setiap patch mendapat kode sendiri (codebook **menghafal** gambar, MSE 0). Codebook sungguhan dibagi oleh jutaan gambar, jadi K ≪ jumlah patch di data.

### 4.2 `code/ar_token_gambar.py` — n-gram atas token gambar `[dijalankan]`

```python
LANGIT, MATAHARI, AWAN, RUMPUT, DINDING, ATAP = range(6); G = 8; NOL = 6

def adegan(r):                         # urutan pemanggilan RNG TETAP (lihat §7.3)
    g = [[LANGIT] * G for _ in range(G)]
    h = 4 + r.int(0, 2)                                    # horizon 4..6
    for y in range(h, G):
        for x in range(G): g[y][x] = RUMPUT
    ada_matahari = r.uniform() < 0.7; sx = r.int(0, 7); sy = r.int(0, 1)
    if ada_matahari: g[sy][sx] = MATAHARI
    ada_awan = r.uniform() < 0.5; cx = r.int(0, 6); cy = r.int(1, 2)
    if ada_awan:
        for x in (cx, cx + 1):
            if g[cy][x] == LANGIT: g[cy][x] = AWAN
    ada_rumah = r.uniform() < 0.8; lebar = 2 + r.int(0, 1); hx = r.int(0, G - lebar)
    if ada_rumah:
        for x in range(hx, hx + lebar):
            g[h-3][x] = ATAP; g[h-2][x] = DINDING; g[h-1][x] = DINDING
    return g

def konteks(gf, i, mode, n):           # gf = token rata (raster), i = posisi
    y, x = divmod(i, G)
    if mode in ("2d", "2db"):
        atas = gf[i - G] if y > 0 else NOL; kiri = gf[i - 1] if x > 0 else NOL
        return (atas, kiri) if mode == "2d" else (y, atas, kiri)
    return tuple(gf[i - k] if i - k >= 0 else NOL for k in range(n - 1, 0, -1))

def dist(tab, c, alpha=0.05, T=1.0):   # add-alpha atas 6 token, lalu temperature
    cnt = tab.get(c, np.zeros(6)); p = (cnt + alpha) / (cnt.sum() + 6 * alpha)
    if T != 1.0: q = p ** (1.0 / T); p = q / q.sum()
    return p

def pick(p, u):                        # aturan LM.sample.pick: c > u*S
    S = p.sum(); c = 0.0
    for i, v in enumerate(p):
        c += v
        if c > u * S: return i
    return len(p) - 1

def sampel(tab, mode, n, T, r, alpha=0.05):  # 64 langkah raster, satu uniform per token
    g = [0] * (G * G); lp = 0.0
    for i in range(G * G):
        p = dist(tab, konteks(g, i, mode, n), alpha, T)
        k = pick(p, r.uniform()); g[i] = k; lp += math.log(p[k])
    return g, lp
```

Keluaran nyata (dataset 200 gambar, `Rng(36)`; 100 sampel per baris dengan `Rng(1000+s)`):

```text
hitung token: langit 6586, matahari 140, awan 154, rumput 4672, dinding 832, atap 416; dataset sah 200/200
konteks unik: 2d_baris 73, 2d 29, bigram 7, trigram 26, 9gram 415
mode       T=0.5 sah/unik   T=1.0 sah/unik   T=1.5 sah/unik
bigram       1 / 25           4 / 85           6 / 83
trigram      0 / 31           4 / 92           3 / 89
9gram        0 / 25           7 / 96           1 / 100
2d          41 / 16          60 / 75          29 / 90
2d_baris    99 / 18          85 / 96          26 / 100
```

9-gram raster sebenarnya **bisa** melihat token di atas (8 langkah ke belakang), tetapi dengan 415 konteks unik dari 200 gambar, sebagian besar konteks saat sampling belum pernah terlihat dan jatuh ke distribusi seragam. Itu argumen data-sparsity klasik untuk model neural (M03, M13).

### 4.3 `code/hitung_token_video.py` — kalkulator token video `[dijalankan]`

```python
def video(detik, fps, H, W, rs, rt, p=1, causal=True, d=None, langkah=50, cfg=2):
    F = int(round(detik * fps))
    if causal:                          # VAE causal: F berbentuk rt*k + 1
        F = rt * math.ceil((F - 1) / rt) + 1 if rt > 1 else F
        T = (F - 1) // rt + 1
    else:                               # kelompok rt frame -> 1 frame laten (gaya Emu3)
        T = math.ceil(F / rt)
    h, w = H // (rs * p), W // (rs * p); N = T * h * w
    o = dict(frame=F, T_laten=T, h=h, w=w, token=N, langkah_diffusion=langkah * cfg, langkah_AR=N)
    if d:
        o["attn_flop_per_lapis"] = 4 * N * N * d
        o["linear_flop_per_lapis_ffn4"] = 2 * (4 * N * d * d + 2 * N * d * 4 * d)
    return o
```

Keluaran nyata:

```text
konfigurasi                                   frame  T   h   w   token    attn FLOP/lapis (d)
Wan 2.1 720p, 81 f @16 fps, rs8 p2 rt4         81    21  45  80   75600   1.1705e14 (5120)
Wan 2.1 480x832, 81 f                           81    21  30  52   32760   2.1979e13 (5120)
5 s @24 fps 720p, rs8 p2 rt4                   121    31  45  80  111600   2.5507e14 (5120)
5 s @24 fps 720p, rs8 p2 rt1                   120   120  45  80  432000   3.8221e15 (5120)
5 s @24 fps 720p, rs16 p1 rt4                  121    31  45  80  111600   1.0203e14 (2048)
5 s @24 fps 512x768, rs32 p1 rt8 (gaya LTX-2)  121    16  16  24    6144   6.1848e11 (4096)
5 s @24 fps 512x512, rs8 rt4 diskret (Emu3)    120    30  64  64  122880   — (122.880 langkah AR)
```

### 4.4 Prototipe lab kepala diffusion `[dijalankan]`

```python
MU = np.array([[1.5*math.cos(k*2*math.pi/8), 1.5*math.sin(k*2*math.pi/8)] for k in range(8)])
S_ = 0.09; W_ = np.full(8, 1/8)          # = GEN.preset('gauss8')

def x0_post(x, a, b):                    # E[x0 | x_t = x] untuk x_t = a*x0 + b*eps
    v = a*a*S_*S_ + b*b
    lr = np.log(W_) - np.log(2*math.pi*v) - ((x[0]-a*MU[:,0])**2 + (x[1]-a*MU[:,1])**2)/(2*v)
    r = np.exp(lr - lr.max()); r /= r.sum()
    return (r[:, None] * (MU + (a*S_*S_/v) * (x[None, :] - a*MU))).sum(0)

def vel(x, t):                           # velocity eksak flow: E[eps - x0 | x_t]
    a, b = 1 - t, t
    if b < 1e-6: return -x
    x0 = x0_post(x, a, b); return (x - a*x0)/b - x0

def flow_euler(x, steps):                # t: 1 -> 0, sama dengan GEN.flow(shift=1, 'euler')
    x = np.array(x, float)
    for i in range(steps):
        t = 1 - i/steps; u = 1 - (i+1)/steps; x = x + (u - t) * vel(x, t)
    return x
```

`x0_post` dan `vel` identik secara matematis dengan `gmm.x0` dan `gmm.v` di `assets/js/lib/gen.js`. Galat kuantisasi eksak memakai momen parsial Gaussian (§7.4). Keluaran: lihat vektor uji §7.4.

### 4.5 Model terpadu di transformers 5.27.1 `[introspeksi]`

```python
from transformers import JanusVQVAEConfig, Emu3VQVAEConfig, ChameleonVQVAEConfig
# nilai default kelas config (bukan dari checkpoint), dibaca 24 Des 2026:
# JanusVQVAEConfig:     num_embeddings=16384, embed_dim=8,   channel_multiplier=[1,1,2,2,4]
# Emu3VQVAEConfig:      codebook_size=32768,  embed_dim=4,   temporal_downsample_factor=4, channel_multiplier=[1,2,2,4]
# ChameleonVQVAEConfig: num_embeddings=8192,  embed_dim=256, resolution=512, channel_multiplier=[1,1,2,2,4]
```

Cara membaca: panjang `channel_multiplier` = jumlah tingkat resolusi; tingkat − 1 = jumlah downsample. Lima tingkat → \(2^4=16\) (Janus, Chameleon); empat tingkat → \(2^3=8\) (Emu3). Default ini cocok dengan angka paper (f = 16/K = 16.384; f = 8/K = 32.768/temporal 4; f = 16/K = 8.192). Kelas `JanusForConditionalGeneration`, `Emu3ForConditionalGeneration`, `ChameleonForConditionalGeneration` bisa diimpor; sumber `JanusForConditionalGeneration.generate` memuat argumen `generation_mode` (mode gambar vs teks). Bobot tidak diunduh (`[tidak dijalankan: bobot 1–7B di luar anggaran mesin]`).

**API vendor.** Pemanggilan gambar OpenAI (`images.generate`, model `gpt-image-2.6-*`) dan Gemini (`interactions.create`, model `gemini-nano-banana-3`) sudah didokumentasikan lengkap di riset AI Image R16 §4.5–4.9 (dicek 24 Des 2026) dan **bukan** cakupan modul ini. Bila halaman menampilkannya, beri label `[tidak dijalankan: API berbayar]` dan tanggal.

### Kartu tambahan dari kode modul (orchestrator, gelombang 6)

**`torch.randn_like`**: `randn_like(input, *, generator=None, dtype=None, layout=None, device=None, requires_grad=False, memory_format=torch.preserve_format) -> Tensor` (baris pertama docstring, karena fungsi C, di venv kursus (torch 2.16.0+cpu, numpy 2.5.5, scipy 1.18.1, transformers 5.27.1, Python 3.12.10); kartu ditambahkan orchestrator 26 Des 2026 setelah builder M36 memakainya). Derau Gaussian baku dengan shape, dtype, dan device yang sama dengan `input`; dipakai loss kepala diffusion di `code/kepala_diffusion_torch.py` (juga `flow_matching_smoke.py` M37).

**`inspect.getsource`**: `getsource(object)` (inspect.signature di venv kursus (torch 2.16.0+cpu, numpy 2.5.5, scipy 1.18.1, transformers 5.27.1, Python 3.12.10); kartu ditambahkan orchestrator 26 Des 2026 setelah reviewer M36 menandai kartunya belum ada memakainya). Mengembalikan kode sumber modul, kelas, metode, atau fungsi sebagai satu string; dipakai untuk membaca `JanusForConditionalGeneration.generate` (194 baris di transformers 5.27.1). Fungsi bawaan C memicu `TypeError`; fungsi tanpa berkas sumber (mis. didefinisikan lewat `python -c`) memicu `OSError: could not get source code` (keduanya dicek).

## 5. Angka penting & praktik industri

### 5.1 Tokenizer gambar dan video pada model terbuka (deliverable 3)

| Tokenizer / model | Jenis | f spasial | r_t | K (kosakata) | dim kode | Token untuk contoh | Sumber |
|---|---|---|---|---|---|---|---|
| LlamaGen | VQ, kode ℓ2-normal | 16 (juga 8) | — | 16.384 | 8 | 256² → 256 | arXiv 2406.06525 (dicek) |
| Chameleon | VQ (berbasis Gafni dkk. 2022) | 16 | — | 8.192 (bagian dari BPE 65.536) | 256 (config) | 512² → 1.024 | arXiv 2405.09818 + config transformers (dicek) |
| Janus / Janus-Pro | VQ | 16 | — | 16.384 | 8 (config) | 384² → 576 | arXiv 2410.13848 + config (dicek) |
| Emu3 | VQ (MoVQGAN + residual temporal 3D) | 8 | 4 | 32.768 | 4 (config) | 512² → 4.096; 4×512² → 4.096 | arXiv 2409.18869 + config (dicek) |
| Emu3.5 | IBQ | 16 | — | 131.072 | 256 | 1024² → 4.096 | R16 AI Image §3.5 |
| VAR | residual multi-skala, satu codebook | 16 | — | 4.096 | — | 256² → 680 (10 skala) | R16 AI Image §2.7 |
| MAGVIT-v2 | LFQ (tanda per kanal) | — | — | \(2^d\) | d bit | — | arXiv 2310.05737 (dicek; angka d tidak kami kutip) |
| TiTok | 1D, token laten dipelajari | — | — | — | — | 256² → 32 token | R09 AI Image |
| Cosmos Tokenizer | kontinu (CV/CI) atau diskret (DV/DI) | 8 atau 16 | 4 atau 8 | — | — | kompresi total sampai 2.048× | README NVIDIA (dicek) |
| VAE laten (pola b, c) | kontinu | 8 (FLUX, SD3, Qwen-Image) atau 16 (Qwen-Image-2.1) | 4 (video) | tak terbatas (kontinu) | 16–128 kanal | 1024², f8 p2 → 4.096 | R14/R19 AI Image |

**Pola yang terlihat (aturan praktis dari tabel):** model AR diskret memakai f = 16 dan K 8K–131K, karena panjang urutan adalah biaya utama; model diffusion memakai f = 8 + patch 2 (atau f = 16 + patch 1) sehingga sama-sama ±16×16 piksel per token. Token diskret per petak 16×16 berisi 13–17 bit; token kontinu per petak 16×16 berisi 64 angka float (f8, 16 kanal, patch 2), jauh lebih banyak informasi.

### 5.2 Model video dan world model terbuka pada 24 Des 2026 (deliverable 4)

Semua baris dari riset AI Image R19 §6.2–6.4 (sumber primer dibuka 24 Des 2026); kolom "pola" ditambahkan di sini.

| Tanggal | Model | Ukuran | Durasi / resolusi | Audio | Lisensi | Pola |
|---|---|---|---|---|---|---|
| 2024-12-03 | HunyuanVideo | 12,8B | 720×1280, 129 frame | — | Tencent Community | (c): MLLM decoder-only + refiner dua arah |
| 2025-02-25 (HF) | Wan 2.1 | 1,42B / 14,3B | 480p/720p, 81 frame @16 fps | — | Apache-2.0 | (c): umT5 |
| 2025-07-28 | Wan 2.2 | 2×14,3B (MoE noise tinggi/rendah); 5B | 720p 24 fps (5B) | varian S2V | Apache-2.0 | (c) |
| 2025-11 | HunyuanVideo-1.5 | 8,33B | 480p/720p, 121 frame | — | Tencent Community | (c) |
| 2026-01-06 | LTX-2 | 18,9B | 512×768 default, 24 fps, 1–20 s | ya, bersama | LTX-2 Community | (c), dua aliran audio–video |
| 2026-07-23 (HF) | LTX-2.5 | 22B | multi-shot | ya | LTX-2.x Community | (c) |
| 2026-07-28 (HF) | MiniMax H3 | 33,1B | 768p dasar, 4–15 s, 24 fps | ya, stereo 32 kHz | MiniMax H3 Community | (c) |
| 2026-01-26 (HF) | LingBot-World (v2 Jul 2026) | — | video interaktif | — | v1 Apache-2.0; v2 CC BY-NC-SA 4.0 | world model (M37) |
| 2026-05/06 | Cosmos 3 (Super 64,6B; Edge 4B) | 64,6B | video, audio, aksi | ya | OpenMDW-1.1 | world model (M37) |
| 2026-04-16 | HY-World 2.0 | — | 3D: rekonstruksi, generasi | — | komunitas, EU ditutup | world model 3D (M37) |

**Jangan salah:** Wan 2.5, 2.6, 2.7, dan 3.0 **tidak** punya bobot publik; klaim "Wan 2.7 Apache 2.0" di beberapa situs keliru menurut pemeriksaan R19 AI Image. Model video tertutup akhir 2026 umumnya 30 detik ke atas dengan audio (Seedance 2.5 sampai 30 s; Kling 4.5 Preview sampai 45 s), sedangkan yang terbuka 15–20 s (R19 AI Image §6.3).

### 5.3 Snapshot mutu dan harga gambar (bertanggal; R16 AI Image §5.1–5.2)

| Model | Pola (dinyatakan) | Arena T2I (16 Des 2026) | Harga per gambar 1K (pengaturan bawaan) |
|---|---|---|---|
| GPT Image 2.5 Sunburst (OpenAI) | tidak diungkap | 1428 | $0,2107 (kualitas max) |
| GPT Image 2.6 Sunburst | tidak diungkap | 1415 | $0,2107 (max); medium $0,0435 |
| Nano Banana 3 (Google) | tidak diungkap | 1341 | $0,0336 |
| Qwen-Image-2.1 (terbuka, nonkomersial) | (c) | 1227 | — |
| HunyuanImage 3.0 (terbuka) | (b2) | 1152 | — |
| FLUX.2 [dev] (terbuka, nonkomersial) | (c) | 1145 | $0,0120 |
| Qwen-Image-2512 (terbuka, Apache-2.0) | (c) | 1124 | — |
| GLM-Image (terbuka, MIT) | hibrida AR + DiT | 1012 | $0,015 (API Z.ai) |
| BAGEL (terbuka, Apache-2.0) | (b2) | 897 | — |

Cara membaca skor Elo: selisih Δ → peluang menang \(1/(1+10^{-\Delta/400})\); Δ = 201 ≈ 76% (R16 AI Image §2.13). Skor antarpapan (Arena vs Artificial Analysis) tidak boleh dibandingkan langsung.

### 5.4 Aturan praktis industri

1. **Pilih pola menurut kebutuhan produk, bukan mode** (aturan praktis): edit percakapan multi-giliran dan teks-dalam-gambar yang perlu "pemahaman" condong ke model terpadu atau sistem dengan LLM perencana; throughput tinggi dan biaya rendah condong ke pipeline (c) yang bisa didistilasi ke 4–8 langkah.
2. **Biaya video didominasi attention** pada resolusi tinggi: di Wan 14B 720p attention ±76% FLOP per lapis (R19 AI Image §5.4, dengan FFN Wan 13.824; kalkulator `lab-anggaran-video` memakai FFN 4× generik sehingga memberi 71%). Tiga tuas: kurangi token (VAE lebih kuat, kompresi temporal), kurangi langkah (distilasi), hapus CFG (×½).
3. **Provenance wajib**: OpenAI menyematkan metadata C2PA ("C2PA metadata on all assets", addendum 4o, 25 Mar 2025) dan Google menyematkan SynthID (Nano Banana 3: SynthID + C2PA; Gemini Omni: SynthID); semuanya dinyatakan resmi. Bobot terbuka yang dijalankan sendiri tidak otomatis memberi watermark (R16 AI Image §4.8). Keamanan dan penyalahgunaan: M43.

## 6. Perkembangan terbaru 2025–2026

Kolom "sumber": **dicek** = dibuka sesi ini; **R16/R19/R14** = riset AI Image bertanggal 24 Des 2026 yang membuka sumber primernya.

| Tanggal | Rilis / riset | Mengapa penting untuk modul ini | Sumber |
|---|---|---|---|
| 2025-03-25 | 4o image generation (OpenAI) | satu-satunya pernyataan resmi vendor frontier bahwa generator gambarnya **autoregresif** dan menyatu di model omnimodal | addendum system card (dicek) |
| 2025-05-20 | BAGEL (ByteDance) | model terpadu terbuka (MoT, 7B aktif) dengan rectified flow di dalam backbone: varian b2 | R16 |
| 2025-05-23 | Veo 3 model card (diperbarui 13 Jan 2026) | vendor menyatakan latent diffusion dengan audio dan video didenoise bersama | model card + tech report (dicek) |
| 2025-08-04 | Qwen-Image (arXiv 2508.02324) | pola (c) dengan VLM 7B sebagai condition encoder dan MMDiT 20B; kuat di teks dalam gambar | arXiv (dicek) |
| 2025-09-28 | HunyuanImage 3.0 | judul "native autoregressive", gambar lewat diffusion di dalam LLM MoE 80B+ | R16 |
| 2025-09-30 | Sora 2 | video + audio; API dimatikan 24 Sep 2026 tanpa pengganti satu-banding-satu | R19 (halaman deprecations OpenAI) |
| 2025-10 | Emu3.5 | AR diskret murni skala 34B; DiDA mempercepat ±20× | R16 |
| 2025-11-25 | FLUX.2 [dev] | text encoder pindah ke VLM Mistral Small 3 (3 lapis) | R14/R16 |
| 2026-01 | GLM-Image (MIT) | AR 9B sebagai perencana + DiT 7B sebagai perender | R16 |
| 2026-01-05 | HyperCLOVA X 8B Omni | any-to-any terbuka (teks, audio, visi sebagai masukan dan keluaran) | arXiv 2601.01792 (dicek) |
| 2026-01-06 | LTX-2 | video + audio bersama berbobot terbuka | R19 |
| 2026-03-09 (v1) | Dynin-Omni | omnimodal **masked diffusion** 8B terbuka: any-to-any tanpa AR | arXiv 2604.00007 (dicek) |
| 2026-04-21 | ChatGPT Images 2.0 (`gpt-image-2`) | "thinking mode" menambah penalaran dan tool use ke generasi gambar; arsitektur tetap tidak diungkap | system card (dicek) |
| 2026-05-19 | Gemini Omni (I/O 2026) | "create anything from any input — starting with video" | blog Google (dicek; `datePublished` 2026-05-19) |
| 2026-05/06 | Cosmos 3 (NVIDIA) | world model terbuka 64,6B dengan aksi (OpenMDW-1.1) | R19 |
| 2026-09-08 | GPT Image 2.5 (Sunburst, Flare) | memimpin Arena T2I per 16 Des 2026 | R16 |
| 2026-09-14 | Qwen-Image-2.1 | encoder Qwen3-VL-8B, VAE f16 c64; terbuka terbaik di Arena T2I (lisensi nonkomersial) | R14/R16 |
| 2026-10-27 | Genie 4 (Google DeepMind) | world model real-time dengan audio; di Gemini API sejak 19 Nov 2026 | R19 (M37) |
| 2026-11-04 | GPT Image 2.6 | parameter `complexity` (berapa banyak perencanaan sebelum render) | R16 |
| 2026-11-25 | ScanAR (arXiv 2611.33761) | AR gambar dari HW langkah menjadi H+W langkah; 13,8× pada Emu3.5 512² | R16 |
| 2026-12-08 | Nano Banana 3 | edit per objek, layer, latar transparan; tanpa pernyataan arsitektur | blog Google (dicek) |

**Tiga tren yang perlu diajarkan (disarikan dari tabel):**
1. **Gambar di dalam LLM kebanyakan memakai diffusion/flow, bukan token AR** (Transfusion → BAGEL → HunyuanImage 3.0), kecuali sedikit model AR murni (Emu3.5, ARM 7B arXiv 2606.11188 menurut R16).
2. **Penalaran sebelum merender** menjadi fitur produk tertutup (`complexity` OpenAI, "thinking" Nano Banana) tanpa rincian arsitektur.
3. **Video dan audio menyatu** (Veo 3, LTX-2, MiniMax H3), dan model generasi bergerak menuju world model interaktif (Genie 4, Cosmos 3; M37).

**Pencarian yang tidak menghasilkan sumber primer (bukan bukti ketiadaan):** dokumen resmi arsitektur GPT Image 2.x, Nano Banana 3, Gemini Omni; system card khusus GPT Image 2.6.

## 7. Spesifikasi lab interaktif

Semua angka acak memakai `IMG.rng(seed)` (mulberry32 + Box–Muller dengan spare) yang direplikasi bit-per-bit oleh `project/llm_mini/rng.py`. Vektor uji dihitung dengan Python (`m36_vectors.py`) dan disimpan di sidecar `research/data/R36-generasi-multimodal.json`. Toleransi: hitungan bilangan bulat harus persis; nilai float64 ±1e-9 kecuali disebut lain; nilai yang melewati `Float32Array` di `GEN` ±1e-4 (titik) atau ±0,003 (energy distance).

**Nama API (dicek terhadap aset 24 Des 2026).** `V3.box`, `V3.label`, `V3.tube` di bawah adalah metode instance `v` dari `V3.create(...)` dan sudah ada. `v.flow` (paket beranimasi), `Plot.tokens`, dan `LM.sample.pick` **belum ada** di `assets/js/lib/`; ketiganya direncanakan FOUNDATION-SPEC (§2, §3.3). `GEN.preset/flow/diffuse/schedule/timesteps/energy/randn`, metode `gmm` (`vBatch`, `epsBatch`, `sample`, `x0`, `v`), dan `IMG.rng` sudah ada di `gen.js`/`img.js`.

### 7.1 `lab-tiga-pola-3d` — Tiga Pola Generasi Gambar (3D)

**Tujuan.** Pembaca melihat tiga pipeline berdampingan dan menyadari bahwa "LLM yang bisa menggambar" bisa berarti tiga rancangan yang sangat berbeda: di mana LLM berhenti, siapa yang menghasilkan nilai gambar, dan berapa kali tiap jaringan dijalankan.

**Data (statis, dari §2–§3).** Tiga baris balok di sepanjang sumbu x (aliran data kiri → kanan), dipisah di sumbu z:

| Baris | Balok (kiri → kanan) | Warna peran |
|---|---|---|
| (a) diskret AR | Prompt → Tokenizer teks → **LLM** → Kepala logit K → Sampling → (loop ke LLM) → Decoder VQ → Gambar | LLM ungu; tokenizer/decoder abu bergaris; kepala/sampling oranye |
| (b) AR + kepala diffusion | Prompt → **LLM** → \(z_i\) → **Kepala diffusion** (loop S langkah, balok kecil) → \(x_i\) kontinu → (loop ke LLM) → Decoder VAE → Gambar | kepala hijau |
| (c) LLM sebagai encoder | Prompt → **LLM/VLM beku** (sekali) → hidden state L×d → **DiT/MMDiT** (loop S langkah, balok besar) ← derau laten → Decoder VAE → Gambar | DiT hijau tua; LLM ungu pucat ("beku") |

Panel klik per balok berisi: peran (1–2 kalimat), shape masukan/keluaran untuk resolusi terpilih, contoh model terbuka dan sumbernya. Isi panel (contoh 384²/1024²):
- (a) LLM: "Transformer kausal; satu forward per token gambar"; contoh Janus-Pro 7B (VQ f16, K 16.384, 384² = 576 token), Chameleon (512² = 1.024 token, K 8.192), Emu3.5 (1024² = 4.096 token).
- (a) Kepala logit: "softmax atas K kode"; shape \(1\times K\).
- (b) Kepala diffusion: "MLP 3 blok lebar 1.024, dikondisikan \(z_i\) lewat AdaLN; ±100 langkah" (MAR); NextStep-1 (kepala flow 157M, backbone 14B).
- (c) LLM: "dijalankan sekali; tidak mengambil sampel"; Qwen2.5-VL-7B → L×3.584 (Qwen-Image); Qwen3-4B → L×2.560 (Z-Image).
- (c) DiT: "memproses semua token gambar tiap langkah"; Qwen-Image MMDiT 20,43 miliar parameter, 1024² → 4.096 token × 64 angka.

**Algoritma penghitung (tampil di bawah adegan).**
```
input: res ∈ {256, 512, 1024}, S ∈ [1, 100] (default 50), cfg ∈ {0,1}
(a) N_a = (res/16)^2 ;  forward_LLM_a = N_a ; langkah_berurutan_a = N_a
(b) N_b = (res/16)^2 ;  langkah_AR_b = 64 (mode MAR) atau N_b (mode raster)
    evaluasi_kepala_b = N_b * S
(c) N_c = (res/16)^2 (f8 + patch 2) ; forward_encoder = 1
    forward_DiT = S * (cfg ? 2 : 1) ; token_per_forward_DiT = N_c + L
```

**Kontrol.** Resolusi (256/512/1024, default 1024); langkah S (1–100, default 50); CFG (aktif); mode kepala (b) {MAR 64 langkah, raster}; tombol "Jalankan" yang menganimasikan paket (`V3.flow`) dengan kecepatan sebanding jumlah evaluasi; tombol "Bandingkan" yang menampilkan batang horizontal "forward berurutan" untuk ketiga pola (skala log).

**Visual.** `V3.box` untuk balok (volume ∝ log parameter bila diketahui; bila tidak, ukuran standar dengan label "ukuran tidak dipublikasikan" tidak relevan di sini karena semua contoh terbuka), `V3.flow` untuk paket, `V3.label` untuk shape. Loop digambar sebagai busur kembali (`V3.tube`). Kamera awal miring 30°, tombol reset.

**Vektor uji (dihitung).**
1. res 1024, S 50, CFG aktif → (a) N = 4.096, forward LLM 4.096; (b) N = 4.096, langkah AR 64 (MAR), evaluasi kepala 204.800; (c) N = 4.096, forward encoder 1, forward DiT 100.
2. res 256, S 100, mode MAR → (b) N = 256, langkah AR 64, evaluasi kepala 25.600 (angka MAR, §2.4).
3. res 384 bukan pilihan slider; panel Janus menampilkan teks tetap "384² → 576 token".
4. res 512, S 1, CFG mati → (a) 1.024; (c) forward DiT 1 (catat di panel: "1 langkah = rata-rata/kabur", tautan ke `lab-kepala-diffusion`).

**Kasus tepi.** S = 1 diperbolehkan dan memicu catatan; resolusi tidak habis dibagi 16 tidak mungkin (pilihan diskret).

### 7.2 `lab-vq-gambar` — Gambar menjadi Token Diskret (2D)

**Tujuan.** Melatih codebook dengan k-means di browser, mengganti tiap patch dengan indeks, dan melihat bahwa setelah kuantisasi **gambar hanyalah deretan bilangan bulat** seperti teks. Yang harus disadari: galat turun saat K naik, tetapi bit hanya naik \(\log_2 K\) per token; ukuran patch mengubah jumlah token secara kuadratik.

**Data (resep sintetis, harus persis).** `gambar_sintetis(H=32, W=32, seed=36, amp=0.06)` di §4.1. Urutan: untuk y = 0..31, x = 0..31: hitung warna dasar c lewat aturan berurutan (langit → matahari → bukit → atap → dinding → pintu; aturan belakangan menimpa), lalu untuk kanal 0, 1, 2: `v = c[ch] + 0.06·(rng.uniform() − 0.5)`, dijepit ke [0, 1]. Pembagian `abs(x−16)//8` adalah pembagian bulat ke bawah (`Math.floor(Math.abs(x-16)/8)`).

**Algoritma.**
```
X = patches(img, p)                  # N = (32/p)^2 baris, 3p^2 kolom, urutan raster blok, isi (y,x,kanal)
C = [X[0]]; d2 = ||X - X[0]||^2      # farthest-first
while |C| < K: j = argmax(d2) (indeks terkecil bila seri); C.push(X[j]); d2 = min(d2, ||X - X[j]||^2)
ulang ≤ 50 kali:
   a_i = argmin_k ||X_i - C_k||^2 (indeks terkecil bila seri)
   bila a sama dengan putaran sebelumnya: berhenti
   C_k = rata-rata X_i dengan a_i = k (klaster kosong: tetap)
rekonstruksi = C[a]; MSE = mean((rek - img)^2) atas 3.072 nilai; PSNR = 10 log10(1/MSE)
bit_gambar = N · log2 K ; rasio = 24.576 / bit_gambar
```

**Kontrol.** Patch p ∈ {2, 4, 8} (default 4); K ∈ {2, 4, 8, 16, 32, 64} (default 16), dijepit ke ≤ N dengan peringatan "K ≥ N/2: codebook mulai menghafal gambar ini"; tombol "Latih (langkah demi langkah)" untuk melihat Lloyd per iterasi; toggle "Tampilkan indeks".

**Visual (2D).** Empat panel: (1) gambar asli diperbesar 8×; (2) rekonstruksi; (3) peta indeks (angka di tiap sel, warna = kode); (4) strip codebook (K miniatur patch). Di bawahnya **pita token**: indeks dalam urutan raster ditampilkan seperti ID token teks (`Plot.tokens`), 16 pertama ditebalkan. Readout: N, bit/token, bit per gambar, rasio, MSE, PSNR, kode terpakai, iterasi, "angka di codebook = K·3p²".

**Vektor uji.**
1. Piksel (y, x) = (0, 0) → (0,377370; 0,576561; 0,935289); (8, 23) → (0,986660; 0,867713; 0,258872); (12, 9) → (0,465943; 0,186896; 0,152388); (20, 9) → (0,379337; 0,214603; 0,139872); (31, 0) → (0,279629; 0,592402; 0,286075). Rata-rata kanal (0,462265; 0,577127; 0,607328).
2. p = 4, K = 4 → N = 64, 3 iterasi, 4 kode terpakai, MSE 0,0171739, PSNR 17,6513 dB, 128 bit.
3. p = 4, K = 16 → 1 iterasi, MSE 0,00241697, PSNR 26,1673 dB, 256 bit, rasio 96×.
4. p = 2, K = 16 → N = 256, 2 iterasi, MSE 0,00214796, PSNR 26,6797 dB, 1.024 bit.
5. p = 2, K = 64 → 3 iterasi, MSE 0,00020003, PSNR 36,9891 dB, 1.536 bit; 8 token pertama [0, 0, 0, 50, 50, 50, 32, 32].
6. p = 8, K = 8 → N = 16, MSE 0,00694704, PSNR 21,5820 dB, 48 bit; 8 token pertama [0, 0, 5, 0, 0, 6, 2, 3]. Kasus tepi p = 8, K = 16 → MSE 0 (K = N, menghafal).

**Kasus tepi.** MSE = 0 → tampilkan PSNR "∞". K > N dilarang.

### 7.3 `lab-ar-gambar` — Menggambar Token demi Token (2D, simulasi)

**Tujuan.** Model n-gram kecil atas token gambar menghasilkan gambar baru token demi token dalam urutan raster. Yang harus disadari: mekanisme prediksi token berikutnya yang sama menghasilkan gambar; **mutu bergantung pada konteks model** (dan tokenizer), bukan pada mekanisme khusus. Konteks 2D + posisi baris mengalahkan n-gram raster panjang.

**Data (resep, urutan RNG tetap).** Kosakata 6 token: 0 langit, 1 matahari, 2 awan, 3 rumput, 4 dinding, 5 atap; token konteks 6 = "kosong" (di luar gambar). Grid 8×8. `dataset(n=200, seed=36)`: satu `rng = IMG.rng(36)` dipakai berurutan untuk 200 adegan. Per adegan (§4.2): `h = 4 + rng.int(0,2)`; isi rumput baris h..7; `ada_matahari = rng.uniform() < 0.7`; `sx = rng.int(0,7)`; `sy = rng.int(0,1)` (selalu dipanggil); `ada_awan = rng.uniform() < 0.5`; `cx = rng.int(0,6)`; `cy = rng.int(1,2)`; awan di (cy, cx) dan (cy, cx+1) hanya bila sel itu langit; `ada_rumah = rng.uniform() < 0.8`; `lebar = 2 + rng.int(0,1)`; `hx = rng.int(0, 8 − lebar)`; rumah: atap baris h−3, dinding baris h−2 dan h−1, kolom hx..hx+lebar−1. `rng.int(a,b) = a + floor(uniform·(b−a+1))`.

**Model.** Tabel hitungan `konteks → hitungan 6 token` dari 200 × 64 posisi. Mode konteks: `bigram`, `trigram`, `9gram` (n−1 token raster sebelumnya, "kosong" bila sebelum awal), `2d` = (atas, kiri), `2d_baris` = (y, atas, kiri). Peluang: add-α dengan α = 0,05; temperature: \(p_T\propto p^{1/T}\) (T = 1 tanpa perubahan). Sampling: tepat satu `rng.uniform()` per token, aturan `pick`: kumulatif c, pilih indeks pertama dengan \(c>u\cdot S\).

**Pseudo-code generasi.**
```
g = [0]*64; logp = 0
for i in 0..63:                      # urutan raster
    p = dist(tabel, konteks(g, i, mode), α, T)
    k = pick(p, rng.uniform()); g[i] = k; logp += log p[k]
sah(g): tiap kolom punya blok rumput kontigu sampai baris 7, horizon sama di semua kolom;
        dinding hanya di atas dinding/rumput; atap hanya tepat di atas dinding
```

**Kontrol.** Mode konteks (5 pilihan, default `2d`); T (0,1–2,0, default 1,0); seed (bilangan bulat, default 7); tombol "Langkah", "Putar" (animasi 64 langkah), "100 sampel" (statistik sah/unik; seed 1000..1099). Toggle "tunjukkan konteks": sel atas/kiri disorot pada langkah aktif.

**Visual.** Kiri: grid 8×8 terisi bertahap (warna per token, ikon kecil opsional). Kanan: grafik batang distribusi 6 token untuk langkah aktif (`Plot.bars`), token terpilih ditandai; di bawah: pita urutan raster 64 token. Readout: langkah i/64, p(token terpilih), log p kumulatif, status "sah/tidak sah" dengan alasan pertama yang gagal.

**Vektor uji.**
1. Hitungan token dataset: langit 6.586, matahari 140, awan 154, rumput 4.672, dinding 832, atap 416 (total 12.800); 200/200 adegan sah. Konteks unik: `2d_baris` 73, `2d` 29, bigram 7, trigram 26, 9gram 415.
2. Adegan 0 = 6 baris langit + 2 baris rumput (horizon 6, tanpa matahari, awan, rumah). Adegan 1: matahari di (1, 0), awan di (2, 6) dan (2, 7), horizon 5, tanpa rumah.
3. Peluang `2d`: (atas = dinding, kiri = dinding) → dinding 0,999013 (lainnya 0,000197); (atas = atap, kiri = kosong) → dinding 0,98927; (atas = langit, kiri = rumput) → rumput 0,999752. Bigram: prev = langit → [0,870451; 0,017924; 0,011243; 0,027185; 0,049201; 0,023997].
4. Seed 7, T = 1: `2d` → 16 token awal [0,0,1,0,0,0,0,0,0,0,0,0,0,0,0,0], log p −24,285741, tidak sah; `bigram` → [0,0,5,5,5,5,5,0,0,0,0,0,0,0,0,0] (atap di baris 0), log p −21,669781, tidak sah; `2d_baris` → sah, log p −10,368359, 64 token = matahari di (0, 2), atap (2, 3), dinding (3, 3), (4, 3), (5, 3), rumput baris 6–7, sisanya langit.
5. Statistik 100 sampel (sah / unik): T = 1: bigram 4/85, trigram 4/92, 9gram 7/96, `2d` 60/75, `2d_baris` 85/96; `2d_baris` T = 0,5: 99/18; T = 1,5: 26/100.

Catatan untuk prosa: sampel `2d_baris` seed 7 sah menurut aturan, padahal rumah selebar 1 kolom dengan 3 baris dinding **tidak pernah ada** di data (rumah data selebar 2–3, dinding 2 baris). Model menggabungkan pola lokal menjadi gambar baru: kebaruan dan kesalahan datang dari mekanisme yang sama.

**Kasus tepi.** Konteks tak pernah terlihat → distribusi seragam 1/6 (tampilkan label "konteks baru"). T sangat kecil (0,1) → hampir greedy: gambar seragam (mis. semua langit di `2d`), contoh bahwa greedy menghasilkan gambar "rata-rata" yang tidak sah.

### 7.4 `lab-kepala-diffusion` — Token Diskret vs Kepala Diffusion (2D, simulasi)

**Tujuan.** Sasaran berupa distribusi titik 2D kontinu. Bandingkan (A) mendiskretkan ke grid lalu memilih kelas, dengan (B) kepala diffusion/flow yang men-denoise dari derau memakai score/velocity eksak. Yang harus disadari: kepala diffusion menghindari rugi kuantisasi dengan bayaran beberapa langkah; dengan satu langkah ia jatuh ke rata-rata.

**Data.** `GEN.preset('gauss8')`: 8 Gaussian isotropik di lingkaran radius 1,5 (\(\mu_k=(1{,}5\cos\frac{2\pi k}{8},1{,}5\sin\frac{2\pi k}{8})\)), s = 0,09, bobot 1/8. Sampel acuan n = 400 dengan `gmm.sample(400, IMG.rng(12))`.

**Algoritma A (diskret).**
```
grid B×B di [-2,2]^2, Δ = 4/B, pusat c_i = -2 + (i+0.5)Δ; sel tepi diperpanjang ke ±∞
peluang sel (iy, ix), indeks j = iy*B + ix:
   P_j = Σ_k w_k [Φ((hi_x-μx)/s) - Φ((lo_x-μx)/s)] · [Φ((hi_y-μy)/s) - Φ((lo_y-μy)/s)]
galat eksak per titik = Σ_k w_k (e_x(k) + e_y(k)),
   e_x(k) = Σ_i ∫_{lo_i}^{hi_i} (x - c_i)^2 N(x; μx, s^2) dx
   dengan z = (x-μ)/s, m = μ - c:  ∫(sz+m)^2 φ = s^2[Φ - zφ] + 2sm[-φ] + m^2[Φ] (dievaluasi di batas; zφ → 0 di ±∞)
sampel: rng = IMG.rng(11); untuk 400 titik: j = pick(P, rng.uniform()); keluaran = (c_ix, c_iy)
```
Φ dihitung dengan erf (implementasi Abramowitz–Stegun 7.1.26 cukup untuk tampilan; untuk lolos vektor uji ±1e-6 pakai erf presisi ganda, mis. deret/continued fraction).

**Algoritma B (kepala diffusion/flow).**
```
rng = IMG.rng(11); X = GEN.randn(800, rng)           # 400 titik derau, urutan x0,y0,x1,y1,...
flow:  GEN.flow({ model: (X,n,t) => gmm.vBatch(X,n,t), x: X, steps: S, method: 'euler' })
DDIM:  sc = GEN.schedule('linear', 1000); ts = GEN.timesteps(1000, S, 'trailing')
       GEN.diffuse({ model: (X,n,a,b) => gmm.epsBatch(X,n,a,b), x: X, acp: sc.acp, ts, method: 'ddim', eta: 0 })
metrik: GEN.energy(hasil, acuan)  (akar energy distance, cap 400)
```
Catatan: velocity eksak di t = 1 adalah \(v=x-\mathbb E[x_0]\), sehingga S = 1 memetakan semua titik ke \(\mathbb E[x_0]=(0,0)\).

**Kontrol.** Panel A: B ∈ {2, 4, 8, 16, 32, 64} (default 8). Panel B: S ∈ {1, 2, 3, 5, 10, 20, 50, 100} (default 5), metode {flow-Euler (default), DDIM}. Toggle "lintasan" (30 titik pertama digambar sebagai polyline per langkah). Tombol "acak ulang" mengganti seed derau (seed default 11).

**Visual (2D).** Dua scatter berdampingan pada [−2,2]²: A dengan heatmap peluang sel (opasitas ∝ P_j) dan titik di pusat sel; B dengan titik akhir dan lintasan. Lingkaran tipis menandai 8 pusat mode di kedua panel. Grafik bawah: energy distance terhadap "biaya" — sumbu x kiri untuk A = bit (\(\log_2K\)), untuk B = langkah S; garis horizontal putus-putus = data vs data (0,06514).

**Vektor uji.**
1. Galat kuantisasi eksak per titik (penjumlahan 2 dimensi): B = 2 → 0,573070; B = 4 → 0,271445; B = 8 → 0,065210; B = 16 → 0,010930; B = 32 → 0,002604; B = 64 → 0,000651. Entropi kelas (bit): 2,0000; 3,7302; 4,8115; 4,9846; 6,3614; 8,2032.
2. Flow-Euler dari (0,5; −0,3): S = 1 → (0, 0); S = 2 → (0,511219; −0,306732); S = 5 → (1,068519; −0,907565); S = 20 → (1,044399; −0,953409); S = 100 → (1,045930; −0,950481) (jarak ke pusat mode terdekat 0,111159). Toleransi ±1e-4 (Float32Array).
3. Flow-Euler dari (−1,2; 0,8): S = 2 → (−0,901339; 0,601154); S = 5 → (−1,079501; 1,023295); S = 100 → (−1,130286; 1,040954). Dari (2, 2): S = 5 → (1,097849; 1,097849); S = 100 → (1,195826; 1,195826).
4. DDIM (linear 1.000, trailing; S = 5 → timestep [999, 799, 599, 399, 199]) dari (0,5; −0,3): S = 1 → (0,003599; −0,002160); S = 5 → (0,870340; −0,522318); S = 50 → (1,049249; −0,969031).
5. Energy distance terhadap acuan (n = 400): flow S = 1 → 1,04957; S = 2 → 0,41808; S = 5 → 0,10438; S = 10 → 0,09058; S = 20 → 0,08651; S = 50 → 0,08537. Diskret: B = 4 → 0,26411; B = 8 → 0,19763; B = 16 → 0,12387; B = 32 → 0,10188. Data vs data (`IMG.rng(13)` vs acuan) → 0,06514. Toleransi ±0,003.

**Kasus tepi.** Titik awal tepat (0, 0) tetap di (0, 0) untuk semua S (titik pelana karena simetri): tampilkan sebagai contoh "derau yang tidak memilih mode". B = 64 menghasilkan 4.096 kelas dengan hanya ±960 sel bermassa > 10⁻⁶: ilustrasi kosakata besar yang sebagian besar tak terpakai (§2.2, MAGVIT-v2).

### 7.5 `lab-anggaran-video` — Anggaran Token Video (2D, kalkulator)

**Tujuan.** Durasi, resolusi, laju frame, kompresi spasial dan temporal → jumlah token dan perkiraan biaya komputasi relatif. Yang harus disadari: kompresi temporal memangkas token secara linear dan attention secara kuadratik; model AR diskret membayar jumlah token yang sama dalam **langkah berurutan**.

**Rumus (persis seperti `video()` §4.3).**
```
F0 = round(detik · fps)
causal (default): F = rt·ceil((F0-1)/rt) + 1 (bila rt > 1, selain itu F = F0); T = (F-1)/rt + 1
non-causal (mode AR diskret gaya Emu3): F = F0; T = ceil(F/rt)
h = floor(H/(rs·p)), w = floor(W/(rs·p)), N = T·h·w
attention/lapis = 4·N²·d ; linear/lapis (Q,K,V,O + FFN 4×) = 24·N·d²
porsi attention = attn/(attn+linear); relatif vs gambar 1024² (4.096 token) = (N/4096)²
langkah berurutan: diffusion = S·(cfg?2:1) ; AR = N
```
Pembulatan JS: `Math.round` membulatkan .5 ke atas, Python `round` ke genap terdekat; durasi × fps di slider selalu bilangan bulat, jadi aman. Catat bila builder menambah fps pecahan.

**Kontrol.** Durasi 1–60 s (default 5); fps {8, 12, 16, 24, 30} (24); resolusi {480×832, 512×768, 720×1280, 1080×1920} (720×1280); r_s {4, 8, 16, 32} (8); r_t {1, 2, 4, 8} (4); patch {1, 2} (2); d {1.536, 2.048, 3.072, 4.096, 5.120} (5.120); mode {diffusion laten, AR diskret}; S 1–100 (50); CFG (aktif). Preset tombol: "Wan 2.1 720p", "LTX-2", "gaya Emu3".

**Visual.** Kartu angka besar (N, attention/lapis dalam TFLOP, langkah berurutan); balok 3D-semu atau grid 2D T × h × w yang mengecil saat r_t naik; grafik garis N terhadap durasi untuk r_t ∈ {1, 4, 8} (skala log); batang bertumpuk attention vs linear.

**Vektor uji.**
1. Preset Wan 2.1 720p: 81/16 s @16 fps, 720×1280, r_s 8, p 2, r_t 4, d 5.120 → F 81, T 21, 45×80, **N 75.600**, attention 1,17051e14 FLOP/lapis, linear 4,75634e13, porsi attention 0,7111, relatif gambar 340,66×.
2. 5 s @24 fps, 720p, sama → F 121, T 31, **N 111.600**, attention 2,55069e14, porsi 0,7841, relatif 742,35×.
3. Sama tetapi r_t = 1 → F 120, T 120, **N 432.000**, attention 3,82206e15 (14,98× kasus 2), porsi 0,9336.
4. r_s 16, p 1, d 2.048 → N 111.600 (sama dengan kasus 2), attention 1,02028e14, porsi 0,9008.
5. Preset LTX-2: 5 s @24 fps, 512×768, r_s 32, p 1, r_t 8, d 4.096 → F 121, T 16, 16×24, **N 6.144**, attention 6,18475e11, porsi 0,2000, relatif 2,25×.
6. Preset gaya Emu3 (AR diskret): 5 s @24 fps, 512×512, r_s 8, p 1, r_t 4, non-causal → F 120, T 30, 64×64, **N 122.880**, langkah berurutan 122.880 (vs diffusion 100 dengan S 50 + CFG).

**Kasus tepi.** r_t > F (klip sangat pendek) → T = 1 (gambar = video satu frame pada VAE causal). Resolusi tidak habis dibagi r_s·p → floor, tampilkan peringatan "dipotong". Durasi 60 s 1080p → N sangat besar; format angka eksponensial.

## 8. Spesifikasi gambar, diagram & storyboard video

Semua gambar digambar ulang sebagai SVG (`figure.fig > svg.dg`) dengan warna dari variabel tema (MEDIA-PLAN): LLM/attention ungu, kepala/sampling oranye, diffusion/DiT hijau, tokenizer/VAE abu bergaris, data/teks biru. Tidak ada gambar paper yang disalin.

**G1 — Tiga pola berdampingan.** Tiga lajur horizontal bertumpuk (a, b, c), masing-masing alur kiri → kanan:
- (a) "Prompt" → [Tokenizer teks] → [**LLM**] ⟲ (busur kembali berlabel "N kali, 1 token gambar per langkah") → [softmax K] → [Decoder VQ] → ikon gambar. Label di bawah: "Chameleon, Emu3, Janus-Pro · token = bilangan bulat · loss = cross-entropy".
- (b) "Prompt" → [**LLM**] → \(z_i\) → [Kepala diffusion kecil] ⟲ ("S langkah per token") → \(x_i\in\mathbb R^C\) → [Decoder VAE] → gambar. Label: "MAR, NextStep-1 · token = vektor · loss = diffusion/flow". Sisipan kecil: varian b2 "diffusion di dalam LLM (Transfusion, BAGEL, HunyuanImage 3.0)".
- (c) "Prompt" → [**LLM/VLM beku**] ("sekali") → L×d → [**DiT/MMDiT**] ⟲ ("S langkah, semua token") ← "derau laten" → [Decoder VAE] → gambar. Label: "Qwen-Image, FLUX.2, Z-Image · LLM tidak mengambil sampel".
Kolom kanan kecil: tiga pertanyaan "Apa yang keluar dari LLM? Lewat loss apa? Berapa langkah?". Kaki gambar: "Diadaptasi dari kerangka R16 kursus AI Image dan diagram arsitektur Chameleon (2405.09818), MAR (2406.11838), Qwen-Image (2508.02324)."

**G2 — Tokenizer gambar: encode, kuantisasi, decode.** Kiri: gambar 512×512 dengan grid 32×32 tipis. Panah "Encoder E (f = 16)" → kubus laten 32×32×d. Satu vektor disorot → ruang 2D kecil berisi titik-titik codebook (K = 8.192, gambar 12 titik saja sebagai ilustrasi) dengan garis ke titik terdekat dan label "argmin jarak → indeks 4721" (angka ilustratif, diberi label "contoh"). Panah ke grid 32×32 bilangan bulat ("1.024 token, 13 bit/token = 13.312 bit"). Panah "lookup codebook" → kubus \(z_q\) → "Decoder D" → gambar rekonstruksi (sedikit kabur, teks kecil hilang). Bawah: baris hitungan \(N=(H/f)(W/f)\), \(\log_2K\), rasio 472,6×. Kaki: "Diadaptasi dari van den Oord dkk. (2017) dan Esser dkk. (2021); angka Chameleon (2405.09818)."

**G3 — Urutan raster dan prediksi per skala.** Dua panel. Kiri "raster": grid 8×8 dengan angka urutan 1…64 dan panah zig-zag baris demi baris; satu sel (baris 3, kolom 4) disorot beserta sel di atasnya, label "tetangga atas = 8 langkah ke belakang". Kanan "per skala (VAR)": piramida peta 1×1, 2×2, 3×3, 4×4, …, 16×16 (gambar 5 tingkat pertama + elipsis + 16×16), label "10 langkah, 680 token; semua token satu skala sekaligus; tiap skala = koreksi residual". Pita bawah: "MaskGIT: ±8 langkah, buka token paling yakin". Kaki: "Diadaptasi dari Tian dkk. (2024), Gambar 2; angka skala dari kode resmi VAR (R16 kursus AI Image)."

**G4 — Kepala diffusion pada keluaran LLM.** Tumpukan Transformer (balok ungu) dengan urutan token di bawah: token teks (biru) lalu token gambar kontinu \(x_1\dots x_{i-1}\) (hijau muda). Dari posisi i keluar panah \(z_i\) ke kotak "MLP kecil (3 blok × 1.024, AdaLN)". Di samping kotak, strip horizontal 5 sampel antara: \(x_T\) (derau) → … → \(x_0\) (vektor token), berlabel "S ≈ 100 langkah per token (MAR)". Sisipan "tanpa kepala": panah dari \(z_i\) langsung ke "MSE → rata-rata" dengan ikon titik di tengah dua bukit (±1 → 0). Kaki: "Diadaptasi dari Li dkk. (2024), Gambar 1 (arXiv 2406.11838)."

**G5 — Tabel "dipublikasikan vs tidak" untuk model gambar tertutup.** Tabel bergambar, baris = model, kolom = "Pernyataan resmi (kutipan + tanggal)", "Yang tidak diungkap", "Label". Baris: 4o image generation (resmi: AR, 25 Mar 2025); GPT Image 2/2.5/2.6 (resmi: thinking mode + tool use; arsitektur tidak diungkap); Gemini 1.0 (resmi: token gambar diskret, 2023); Nano Banana 3 (resmi: kemampuan, SynthID + C2PA; arsitektur tidak diungkap); Gemini Omni (resmi: any input → video dulu); Veo 3 (resmi: latent diffusion audio+video, denoiser Transformer); Sora 2024 (resmi: diffusion Transformer atas spacetime patches; detail tidak disertakan); Claude (resmi: tidak menghasilkan gambar); Midjourney/Seedream/MAI-Image/Muse Image/Grok Imagine (tidak ada pernyataan arsitektur yang ditemukan). Ikon label: centang hijau "dinyatakan resmi", tanda tanya abu "tidak diungkap", awan "spekulasi pihak ketiga" (kolom ini sengaja kosong di tabel resmi). Badge "per 24 Des 2026". Kaki: "Sumber: dokumen vendor yang dikutip di R36 §2.6."

**G6 — Latent video spasio-temporal.** Kiri: tumpukan 121 frame (digambar ±12 lembar bertumpuk) 720×1280. Panah "VAE causal (r_t = 4, r_s = 8)" → balok laten 31 × 90 × 160 × 16 dengan frame pertama disorot ("frame 1 dikodekan sendiri → (F−1)/4 + 1"). Panah "patch 1×2×2" → balok token 31 × 45 × 80 = 111.600 kubus kecil. Satu kubus disorot dengan garis ke kubus di frame lain ("attention penuh ruang-waktu: \(4N^2d\)"). Sisipan perbandingan: balok tanpa kompresi temporal 120 × 45 × 80 = 432.000 ("3,87× token, ±15× attention"). Opsional: jalur audio tipis di bawah (Veo 3, LTX-2) dengan label "didenoise bersama". Kaki: "Diadaptasi dari laporan teknis Sora (2024) dan konfigurasi Wan 2.1; angka dihitung R36 §2.7."

**Storyboard video.** Spesifikasi modul tidak memuat kandidat video `v-…` (meta `videos` kosong), jadi tidak ada storyboard wajib. Bila builder ingin animasi pendek, adegan paling bernilai adalah G6 yang "dikompres" bertahap (r_t 1 → 4 → 8) dengan angka N dan attention berubah di layar; datanya vektor uji §7.5.

## 9. Kesalahan umum, miskonsepsi & tips debugging

### 9.1 Miskonsepsi wajib (dari spesifikasi)

| Miskonsepsi | Yang benar | Bukti untuk halaman |
|---|---|---|
| "Model chat yang menggambar pasti memakai diffusion" atau "pasti autoregresif" | Ada tiga pola. Untuk model tertutup, bila vendor tidak menyatakannya, kita **tidak tahu**. Satu-satunya pernyataan resmi vendor frontier yang eksplisit: 4o image generation = autoregresif (Mar 2025); GPT Image 2.x dan Nano Banana tidak diungkap. | §2.6, G5, `lab-tiga-pola-3d` |
| "Token gambar sama dengan piksel" | Satu token Chameleon = petak 16×16×3 (6.144 bit mentah) diringkas menjadi indeks 13 bit; isinya ringkasan yang dipelajari, detail halus hilang. | §2.2, `lab-vq-gambar` (PSNR naik dengan K) |
| "Model terpadu selalu lebih baik daripada pipeline terpisah" | Pada papan Arena T2I 16 Des 2026 model terpadu terbuka (HunyuanImage 3.0 1152, GLM-Image 1012, BAGEL 897) di bawah pipeline terpisah terbuka (Qwen-Image-2.1 1227). Keunggulan terpadu yang diklaim ada di edit percakapan dan penalaran, bukan T2I murni. | §5.3, R16 AI Image |
| "Video hanyalah banyak gambar" | Frame independen tidak konsisten. Video mini R19 AI Image: tanpa attention temporal tiap frame benar tetapi 0% lintasan lurus. Konsistensi waktu dibayar dengan token ruang-waktu yang saling melihat. | §2.7, G6, `lab-anggaran-video` |

### 9.2 Miskonsepsi tambahan

- **"Kosakata gambar lebih besar selalu lebih baik."** Rekonstruksi membaik, tetapi generasi bisa memburuk karena kelas makin jarang (MAGVIT-v2). Di `lab-kepala-diffusion`, B = 64 memberi 4.096 kelas dengan hanya ±960 sel bermassa.
- **"Kepala diffusion = model diffusion besar."** Kepala MAR hanya MLP 3 blok; Transformer tetap memikul struktur gambar. Yang dipindahkan ke kepala adalah distribusi kontinu **per token**.
- **"HunyuanImage 3.0 adalah AR untuk gambar"** karena judulnya "native autoregressive". Laporannya: teks AR, gambar diffusion (R16 AI Image).
- **"VAR = membuat gambar kecil lalu super-resolution."** Tiap skala adalah koreksi residual terhadap jumlah skala sebelumnya.
- **"Text encoder LLM terbesar pasti terbaik."** Wan memilih umT5 karena mengalahkan LLM berattention satu arah dalam komposisi; HunyuanVideo memakai MLLM tetapi menambah refiner dua arah (§2.5).
- **"Gemini Omni menghasilkan gambar dan audio."** Pada peluncuran keluarannya video; gambar dan audio sebagai keluaran dijanjikan "in time" (dinyatakan resmi).
- **"Gambar yang muncul bertahap dari atas ke bawah di aplikasi membuktikan AR."** Antarmuka bisa menampilkan pratinjau parsial dari proses apa pun (OpenAI API punya `partial_images`, R16 AI Image). Bukan bukti arsitektur.

### 9.3 Tips debugging untuk builder dan pembaca kode

| Gejala | Penyebab paling mungkin | Perbaikan |
|---|---|---|
| Vektor uji `lab-vq-gambar` meleset sedikit di semua piksel | urutan pemanggilan `rng.uniform()` beda (mis. kanal di luar loop x) atau lupa jepit [0, 1] | ikuti urutan y → x → kanal; jepit setelah menambah derau |
| k-means JS memberi kode berbeda tetapi MSE sama | aturan seri berbeda (argmin/argmax harus indeks terkecil) | pakai `<` ketat saat mencari minimum, `>` ketat saat mencari maksimum |
| Dataset `lab-ar-gambar` beda dari vektor uji | `rng.int` dipanggil hanya bila objek ada | panggil `sx, sy, cx, cy, lebar, hx` **selalu**, sesuai resep |
| Sampel AR beda di langkah pertama | aturan `pick` memakai ≥ alih-alih > atau mengambil dua uniform | satu uniform per token, `c > u*S` |
| Flow S = 1 tidak runtuh ke (0, 0) | velocity di t = 1 dihitung dengan b = 0 atau bobot GMM tidak dinormalisasi | di t = 1: a = 0, b = 1; cek `gmm.v(x, y, 1) = (x, y)` |
| Energy distance berbeda ±0,01 | jumlah titik bukan 400 atau cap berbeda | `GEN.energy(A, B, 400)`; derau dari `IMG.rng(11)`, acuan `IMG.rng(12)` |
| Jumlah token video selisih satu frame laten | lupa bentuk \(F=r_tk+1\) pada VAE causal | `F = rt*ceil((F0-1)/rt)+1`, `T=(F-1)/rt+1` |
| Kode Python `ar_token_gambar.py` gagal impor `llm_mini` | `project/` tidak ada di `sys.path` | tambahkan `Path(__file__).resolve().parents[3] / "project"` ke `sys.path` |

## 10. Bank soal kuis

Format: pertanyaan, opsi A–D, indeks jawaban benar (0-based), penjelasan. Soal 1, 2, 3, 5, 6, dan 11 adalah soal hitungan.

1. Gambar 512×512 di-tokenisasi dengan faktor kompresi f = 16 dan codebook K = 8.192 (konfigurasi Chameleon). Berapa token gambar yang dihasilkan? A) 1.024 · B) 4.096 · C) 8.192 · D) 262.144. **Jawaban: 0.** \((512/16)^2=32^2=1.024\); K tidak memengaruhi jumlah token.
2. Untuk gambar di soal 1, berapa bit indeks per gambar? A) 8.192 · B) 13.312 · C) 16.384 · D) 6.291.456. **Jawaban: 1.** \(1.024\times\log_2 8.192=1.024\times13=13.312\) bit; 6.291.456 adalah bit gambar mentah.
3. Codebook diperbesar dari 8.192 menjadi 16.384 sementara f tetap 16. Berapa tambahan bit untuk gambar 512×512? A) 1 · B) 1.024 · C) 8.192 · D) 13.312. **Jawaban: 1.** \(\log_2K\) naik tepat 1 bit per token; 1.024 token → 1.024 bit.
4. Model mana yang paling tepat disebut pola "LLM/VLM sebagai text encoder + diffusion terpisah"? A) Chameleon · B) MAR · C) Qwen-Image · D) Emu3. **Jawaban: 2.** Qwen-Image memakai Qwen2.5-VL sebagai condition encoder dan MMDiT sebagai backbone diffusion; Chameleon dan Emu3 memprediksi token diskret, MAR memakai kepala diffusion.
5. Klip 5 detik, 24 fps, 720×1280, VAE causal \(r_s=8\), \(r_t=4\), patch 2. Berapa token? A) 75.600 · B) 108.000 · C) 111.600 · D) 432.000. **Jawaban: 2.** 120 frame → bentuk 4k+1 = 121 → T = 31; \(31\cdot45\cdot80=111.600\). 432.000 adalah tanpa kompresi temporal.
6. Kompresi temporal memangkas token 4×. Kira-kira berapa kali biaya self-attention penuh turun? A) 2× · B) 4× · C) 8× · D) 16×. **Jawaban: 3.** Attention ∝ \(N^2\); \(4^2=16\). Komponen linear hanya turun 4×.
7. Kepala flow dengan velocity eksak dijalankan hanya **satu** langkah Euler dari t = 1 ke t = 0 pada data `gauss8`. Ke mana semua titik pergi? A) ke mode terdekat · B) ke rata-rata data (0, 0) · C) tetap di tempat · D) menyebar seragam. **Jawaban: 1.** Di t = 1 derau tidak membawa informasi, jadi \(x_1-v=\mathbb E[x_0]\): sama dengan masalah regresi MSE.
8. Apa yang dinyatakan resmi oleh OpenAI tentang 4o image generation (Mar 2025)? A) model diffusion seperti DALL·E · B) model autoregresif yang tertanam native di ChatGPT · C) AR + decoder diffusion · D) tidak ada pernyataan arsitektur. **Jawaban: 1.** Addendum system card: "4o image generation is an autoregressive model natively embedded within ChatGPT"; ada tidaknya decoder tambahan tidak dijelaskan.
9. Per 24 Des 2026, pernyataan mana yang benar tentang arsitektur Nano Banana 3? A) AR atas token diskret · B) diffusion terpisah dengan Gemini sebagai encoder · C) hibrida AR + diffusion · D) tidak diungkap Google. **Jawaban: 3.** Blog peluncuran hanya menjelaskan kemampuan dan provenance; laporan Gemini 1.0 tentang token diskret tidak boleh diperluas ke Nano Banana 3.
10. Mengapa n-gram raster pendek gagal menjaga horizon tetap lurus di `lab-ar-gambar`? A) temperature terlalu rendah · B) tetangga atas berada w langkah ke belakang sehingga di luar konteks · C) codebook terlalu kecil · D) urutan raster melarang rumput. **Jawaban: 1.** Pada grid lebar 8, sel di atas adalah token ke-8 sebelumnya; bigram dan trigram tidak pernah melihatnya.
11. VAR memakai skala 1, 2, 3, 4, 5, 6, 8, 10, 13, 16. Berapa token total dan berapa langkah? A) 256 token, 256 langkah · B) 680 token, 10 langkah · C) 680 token, 680 langkah · D) 256 token, 10 langkah. **Jawaban: 1.** \(\sum p_k^2=680\); satu langkah per skala → 10 langkah. Lebih banyak token, jauh lebih sedikit langkah.
12. HunyuanVideo memakai MLLM decoder-only sebagai text encoder, tetapi menambah "bidirectional token refiner". Mengapa? A) MLLM terlalu kecil · B) attention kausal membuat token awal prompt tidak melihat token akhir, sedangkan T5 dua arah memberi panduan lebih baik · C) untuk mengompres video · D) untuk menghapus CFG. **Jawaban: 1.** Paper menulis MLLM "is based on causal attention while T5-XXL utilizes bidirectional attention that produces better text guidance".

## 11. Latihan & rancangan kode pendamping

### 11.1 Latihan

1. **Codebook yang harus menggeneralisasi (30 menit, `[dijalankan]` di CPU < 5 detik).** Ubah `vq_gambar_mainan.py`: bangkitkan 12 gambar dengan `seed = 36..47` dan posisi matahari/rumah digeser oleh `rng.int`. Latih codebook K = 16, p = 4 pada 10 gambar pertama (640 patch), lalu ukur MSE pada 2 gambar sisanya. Bandingkan dengan MSE "latih = uji" (0,002417). Pertanyaan: mengapa MSE uji lebih besar, dan mengapa codebook nyata dilatih pada jutaan gambar?
2. **Konteks lain untuk n-gram gambar (30 menit).** Tambahkan mode `(atas, kiri, kiri-atas)` dan mode urutan **kolom** (atas → bawah, kiri → kanan) di `ar_token_gambar.py`. Ukur sah/unik pada 100 sampel, T = 1. Prediksi dulu: urutan kolom membuat horizon mudah atau sulit? (Petunjuk: pada urutan kolom, tetangga kiri yang menentukan horizon menjadi 8 langkah ke belakang.)
3. **Anggaran klip 10 detik (20 menit).** Dengan `hitung_token_video.py`, cari konfigurasi \((r_s, p, r_t)\) yang membuat klip 10 detik 1080×1920 @24 fps berada di bawah 120.000 token. Laporkan N, attention per lapis untuk d = 3.072, dan rasio terhadap gambar 1024². Diskusikan apa yang dikorbankan (detail spasial atau gerak cepat).

### 11.2 Rancangan berkas `code/` (modul tidak memiliki berkas `project/`)

Semua berkas Python murni + NumPy, tanpa unduhan, jalan dari folder mana pun. Impor RNG: `sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "project"))` lalu `from llm_mini.rng import Rng` (`llm_mini` saat ini berupa namespace package tanpa `__init__.py`; impor tetap berhasil di Python 3.12).

| Berkas | Tujuan | Antarmuka | Tingkat verifikasi | Keluaran yang diharapkan |
|---|---|---|---|---|
| `code/vq_gambar_mainan.py` | gambar sintetis → patch → k-means → indeks → rekonstruksi | `python vq_gambar_mainan.py [--p 4] [--K 16] [--seed 36] [--semua]`; fungsi `gambar_sintetis`, `patches`, `unpatch`, `kmeans_det`, `bit_gambar` | `[dijalankan]` (< 1 detik) | tabel §4.1 persis (MSE 0,00241697 untuk p 4, K 16); 16 token pertama sebagai deret bilangan bulat |
| `code/ar_token_gambar.py` | dataset adegan 8×8 → tabel n-gram (5 mode) → sampel raster → cek sah | `python ar_token_gambar.py [--mode 2d] [--T 1.0] [--seed 7] [--statistik]`; fungsi `adegan`, `dataset`, `konteks`, `latih`, `dist`, `pick`, `sampel`, `sah`; cetak grid ASCII (`.` langit, `o` matahari, `~` awan, `"` rumput, `#` dinding, `^` atap) | `[dijalankan]` (< 2 detik untuk statistik penuh) | angka §4.2 dan vektor uji §7.3 (mis. `2d_baris` T 1: 85 sah dari 100) |
| `code/hitung_token_video.py` | kalkulator token dan FLOP video | `python hitung_token_video.py --detik 5 --fps 24 --res 720x1280 --rs 8 --rt 4 --p 2 --d 5120 [--ar]`; fungsi `video(...)` §4.3; `--preset wan21|ltx2|emu3` | `[dijalankan]` (instan) | tabel §4.3 (75.600 / 111.600 / 432.000 / 6.144 / 122.880 token) |

Catatan: ketiga skrip adalah turunan langsung dari `m36_vectors.py` yang sudah dijalankan; builder cukup memecah dan menambah CLI. Tidak ada training neural dalam modul ini (k-means dan n-gram adalah hitungan non-neural, diizinkan CURRICULUM §5).

## 12. Video YouTube terverifikasi

Semua diverifikasi dengan `node tools/yt-verify.mjs` pada 24 Des 2026: `ok: true`, playable, embeddable. Transkrip tidak dapat diunduh (YouTube meminta PO token), jadi kecocokan dinilai dari judul, deskripsi, dan chapter.

| ID | Judul persis | Kanal | Durasi | Tanggal | Bahasa | Bagian | Alasan cocok | Bukti |
|---|---|---|---|---|---|---|---|---|
| `iv-5mZ_9CPY` | But how do AI images and videos actually work? \| Guest video by Welch Labs | 3Blue1Brown | 37:20 | 2025-07-25 | Inggris | `s-tiga-pola`, `s-llm-sebagai-encoder`, `s-video-generatif` | latar diffusion + kondisi teks (CLIP) yang dirujuk pola (c); visual terbaik untuk pembaca baru | chapter 3:37 CLIP, 8:16 Diffusion Models & DDPM, 26:37 Conditioning, 30:02 Guidance; deskripsi menaut Wan2.1 dan Veo |
| `yQvELPjmyn0` | Vector-Quantized Variational Autoencoders (VQ-VAEs) | DeepBean | 17:39 | 2024-08-14 | Inggris | `s-token-gambar` | kuantisasi ke codebook dan prior AR atas kode | chapter 02:42 Quantization, 07:06 Learned prior for sampling, 11:50 Codebook loss, 14:33 Benefits of quantization |
| `yJ396Ksiv2s` | Visual AutoRegressive Modeling:Scalable Image Generation via Next-Scale Prediction | Gabriel Mongaras | 36:59 | 2024-04-21 | Inggris | `s-ar-gambar` | dari AR raster ke prediksi per skala; residual multi-skala | chapter 04:06 Autoregressive Image Transformers, 06:23 Tokenization problem with AR ViTs, 16:42 Visual Autoregressive Modeling, 25:16 Residual Modeling |
| `JoxCUetOADc` | Autoregressive Image Generation without Vector Quantization | Soroush Mehraban | 21:43 | 2024-10-15 | Inggris | `s-kepala-diffusion` | MAR dan diffusion loss persis materi bagian ini | chapter 04:19 Switching into images, 07:39 Autoregression in continuous space, 15:00 Unifying Autoregressive and Masked Generative Models |
| `2f3K43FHRKo` | 4o Image Generation in ChatGPT and Sora | OpenAI | 16:07 | 2025-03-25 | Inggris | `s-kata-vendor` | presentasi vendor sendiri; dipakai untuk membedakan demo (bukan bukti arsitektur) dari system card (bukti resmi) | deskripsi: "Sam Altman, Gabriel Goh, Prafulla Dhariwal, Lu Liu, Allan Jabri, and Mengchao Zhong introduce and demo 4o image generation." |
| `KAYYo3lNOHY` | Video Generation with Diffusion Transformers \| Generative AI | ExplainingAI | 47:46 | 2024-11-20 | Inggris | `s-video-generatif` | patch video, attention spasial/temporal, varian DiT video | chapter 03:50 Patch embedding for Video generation model, 08:48 Spatial and Temporal Attention for Video Generation, 12:40 Variants of Latent Diffusion Transformer for Video |

**Cadangan terverifikasi (sama, 24 Des 2026):** `HDSLNhpINUA` (*Chameleon Paper Explained: Early-Fusion Multimodal Models*, What's AI by Louis-François Bouchard, 9:50, 2024-06-14; tanpa chapter, deskripsi menaut artikel Chameleon); `j4xgkjWlfL4` (*OpenAI DALL·E: Creating Images from Text (Blog Post Explained)*, Yannic Kilcher, 55:45, 2021-01-06; chapter 13:20 VQ-VAE, 21:00 Combining VQ-VAE with GPT-3); `wcqLFDXaDO8` (*VQ-GAN | Paper Explanation*, Outlier, 14:00, 2022-02-16; chapter 0:42 Idea & Theory). Tidak ditemukan video berbahasa Indonesia yang layak. Kandidat awal dipilih dari daftar terverifikasi riset AI Image R09, R16, R19 lalu diverifikasi ulang.

## 13. Referensi

**Paper (urut tahun; judul, penulis pertama, dan tanggal kirim v1 dibaca dari halaman abstrak arXiv 24 Des 2026).**
- van den Oord, Vinyals & Kavukcuoglu (2017, v1 2 Nov 2017). *Neural Discrete Representation Learning* (VQ-VAE). https://arxiv.org/abs/1711.00937 [dicek]
- Esser, Rombach & Ommer (2020, v1 17 Des 2020; v3 2021). *Taming Transformers for High-Resolution Image Synthesis* (VQGAN). https://arxiv.org/abs/2012.09841 [dicek]
- Saharia dkk. (2022). *Photorealistic Text-to-Image Diffusion Models with Deep Language Understanding* (Imagen). https://arxiv.org/abs/2205.11487 [dicek]
- Gemini Team (2023). *Gemini: A Family of Highly Capable Multimodal Models*. https://arxiv.org/abs/2312.11805 [dicek]
- Yu dkk. (2023, v1 9 Okt 2023). *Language Model Beats Diffusion -- Tokenizer is Key to Visual Generation* (MAGVIT-v2). https://arxiv.org/abs/2310.05737 [dicek]
- Tian dkk. (2024, v1 3 Apr 2024). *Visual Autoregressive Modeling: Scalable Image Generation via Next-Scale Prediction* (VAR). https://arxiv.org/abs/2404.02905 [dicek]
- Chameleon Team (2024). *Chameleon: Mixed-Modal Early-Fusion Foundation Models*. https://arxiv.org/abs/2405.09818 [dicek]
- Sun dkk. (2024, 10 Jun 2024). *Autoregressive Model Beats Diffusion: Llama for Scalable Image Generation* (LlamaGen). https://arxiv.org/abs/2406.06525 [dicek]
- Li, Tian, Li, Deng & He (2024). *Autoregressive Image Generation without Vector Quantization* (MAR). NeurIPS 2024. https://arxiv.org/abs/2406.11838 [dicek]
- Zhou dkk. (2024, 20 Agu 2024). *Transfusion: Predict the Next Token and Diffuse Images with One Multi-Modal Model*. https://arxiv.org/abs/2408.11039 [dicek]
- Wang dkk. (2024, 27 Sep 2024). *Emu3: Next-Token Prediction is All You Need*. https://arxiv.org/abs/2409.18869 [dicek]
- Wu dkk. (2024, 17 Okt 2024). *Janus: Decoupling Visual Encoding for Unified Multimodal Understanding and Generation*. https://arxiv.org/abs/2410.13848 [dicek]
- Kong dkk. (2024, v1 3 Des 2024). *HunyuanVideo: A Systematic Framework For Large Video Generative Models*. https://arxiv.org/abs/2412.03603 [dicek]
- Chen dkk. (2025, 29 Jan 2025). *Janus-Pro: Unified Multimodal Understanding and Generation with Data and Model Scaling*. https://arxiv.org/abs/2501.17811 [dicek]
- Team Wan (2025, v1 26 Mar 2025). *Wan: Open and Advanced Large-Scale Video Generative Models*. https://arxiv.org/abs/2503.20314 [dicek]
- Deng dkk. (2025, v1 20 Mei 2025). *Emerging Properties in Unified Multimodal Pretraining* (BAGEL). https://arxiv.org/abs/2505.14683 [dicek]
- Wu dkk. (2025, 4 Agu 2025). *Qwen-Image Technical Report*. https://arxiv.org/abs/2508.02324 [dicek]
- NextStep Team (2025, v1 14 Agu 2025). *NextStep-1: Toward Autoregressive Image Generation with Continuous Tokens at Scale*. https://arxiv.org/abs/2508.10711 [dicek]
- Tencent Hunyuan Foundation Model Team (2025, v1 28 Sep 2025; v3 26 Jun 2026). *HunyuanImage 3.0 Technical Report*. https://arxiv.org/abs/2509.23951 [dicek]
- NAVER Cloud HyperCLOVA X Team (2026, v1 5 Jan 2026; v2 23 Nov 2026). *HyperCLOVA X 8B Omni*. https://arxiv.org/abs/2601.01792 [dicek]
- Kim dkk. (2026, v1 9 Mar 2026; v2 26 Nov 2026). *Dynin-Omni: Omnimodal Unified Large Diffusion Language Model*. https://arxiv.org/abs/2604.00007 [dicek]

Untuk paper yang hanya dicek judul dan penulisnya (VQ-VAE, VQGAN, VAR, Transfusion, Janus-Pro, BAGEL, NextStep-1, HunyuanImage 3.0), angka teknis di catatan ini berasal dari riset AI Image R16/R09 yang membuka isinya. Verifikasi 24 Des 2026 menambah cek primer untuk λ = 5 (HTML Transfusion), skala VAR (kode resmi FoundationVision/VAR), dan 14B + 157M (abstrak NextStep-1).

**Dokumen vendor.**
- OpenAI (25 Mar 2025). *Addendum to GPT-4o System Card: Native image generation*. https://cdn.openai.com/11998be9-5319-4302-bfbf-1167e093f1fb/Native_Image_Generation_System_Card.pdf [dicek]
- OpenAI (21 Apr 2026). *ChatGPT Images 2.0* system card. https://deploymentsafety.openai.com/chatgpt-images-2-0 [dicek]
- OpenAI (2024). *Video generation models as world simulators*. https://openai.com/index/video-generation-models-as-world-simulators/ [dicek]
- Google DeepMind (2025). *Veo 3 Tech Report*. https://storage.googleapis.com/deepmind-media/veo/Veo-3-Tech-Report.pdf [dicek]
- Google DeepMind (23 Mei 2025, diperbarui 13 Jan 2026). *Veo 3 Model Card*. https://storage.googleapis.com/deepmind-media/Model-Cards/Veo-3-Model-Card.pdf [dicek]
- Google (19 Mei 2026, I/O 2026). *Introducing Gemini Omni*. https://blog.google/innovation-and-ai/models-and-research/gemini-models/gemini-omni/ [dicek]
- Google (8 Des 2026). *Nano Banana 3 brings precise creative control to your images*. https://blog.google/innovation-and-ai/models-and-research/gemini-models/nano-banana-3/ [dicek]
- Anthropic. *Vision* (Claude API docs). https://platform.claude.com/docs/en/build-with-claude/vision [dicek]

**Repositori dan konfigurasi.**
- Wan2.1 `wan/configs/shared_config.py` (`sample_fps = 16`). https://raw.githubusercontent.com/Wan-Video/Wan2.1/main/wan/configs/shared_config.py [dicek]
- NVIDIA Cosmos Tokenizer README. https://raw.githubusercontent.com/NVIDIA/Cosmos-Tokenizer/main/README.md [dicek]
- transformers 5.27.1 (`JanusVQVAEConfig`, `Emu3VQVAEConfig`, `ChameleonVQVAEConfig`), introspeksi venv kursus [dicek]
- Liputan tanggal Gemini Omni: TechCrunch, 19 Mei 2026. https://techcrunch.com/2026/05/19/googles-gemini-omni-turns-images-audio-and-text-into-video-and-thats-just-the-start/ (hanya untuk tanggal; tidak dibuka penuh)

**Riset kursus tetangga (dibaca, tidak diubah):** `../AI Image/research/R16-autoregressive-multimodal.md` (lanskap, harga, papan, model terpadu), `R14-flow-matching-dit.md` (text encoder dan parameter dari config), `R19-generative-3d-video.md` (model video, VAE, token video), `R09-vae-vq.md` (VQ, FSQ, LFQ), `../AI Image/_swarm/FACTS.md`.

**Cara membaca paper terpenting.**
- **Chameleon (2405.09818).** Baca §2.1 (tokenizer gambar dan BPE gabungan) untuk angka 1.024 token dan K 8.192, lalu bagian stabilitas training (QK-Norm). Pertanyaan pemandu: apa yang harus berubah pada LLM supaya gambar dan teks berbagi satu softmax? Lewati evaluasi panjang di akhir.
- **MAR (2406.11838).** Baca abstrak, Gambar 1, dan subbab "Denoising MLP" serta "Sampling steps of Diffusion Loss". Inti yang dicari: loss diffusion per token yang gradiennya mengalir ke \(z\). Bagian MAR vs MaskGIT cukup dibaca sekilas.
- **Imagen (2205.11487).** Baca abstrak dan bagian ablation ukuran text encoder: bukti awal bahwa skala LLM sebagai encoder lebih penting daripada skala denoiser, akar pola (c).
- **Qwen-Image (2508.02324).** Baca §2.1–§2.3 (tiga komponen) untuk melihat istilah "condition encoder" dan VAE sebagai "image tokenizer"; bagian data teks-dalam-gambar opsional.
- **Veo 3 Tech Report + Sora report.** Dua dokumen vendor yang benar-benar menyebut desain tingkat tinggi. Latihan membaca: tandai setiap kalimat sebagai "arsitektur", "kemampuan", atau "keamanan"; hitung berapa kalimat yang benar-benar arsitektur.

## 14. Glosarium modul

- **Token gambar diskret**: bilangan bulat dari 0 sampai K−1 yang menunjuk entri codebook dan mewakili satu petak gambar (mis. 16×16 piksel); deretan token ini bisa diproses LLM seperti ID token teks.
- **Tokenizer gambar**: jaringan encoder–kuantisasi–decoder (VQ-VAE/VQGAN dan turunannya) yang mengubah gambar menjadi grid token diskret dan sebaliknya; istilah ini kadang dipakai juga untuk VAE kontinu (Qwen-Image).
- **Generasi gambar autoregresif**: menghasilkan token gambar satu per satu (atau skala demi skala) dengan \(p(q_i\mid q_{<i},c)\), memakai mekanisme prediksi token berikutnya yang sama dengan LLM teks.
- **Urutan raster**: cara meratakan grid token baris demi baris, kiri ke kanan; tetangga atas sebuah token berada w langkah ke belakang.
- **Kepala diffusion**: jaringan kecil (mis. MLP 3 blok pada MAR) yang menerima kondisi \(z_i\) dari LLM dan menghasilkan nilai token kontinu lewat beberapa langkah denoising atau ODE flow, sehingga kuantisasi tidak diperlukan.
- **Model terpadu**: satu model (satu backbone) yang memahami dan menghasilkan lebih dari satu modalitas, mis. teks dan gambar (Chameleon, Janus-Pro, BAGEL, HunyuanImage 3.0).
- **Any-to-any**: model terpadu yang menerima dan menghasilkan banyak modalitas (teks, gambar, audio, video) di dalam satu model, bukan lewat rantai alat.
- **LLM sebagai text encoder**: pola ketika LLM/VLM beku hanya mengubah prompt menjadi hidden state yang mengondisikan model diffusion terpisah; LLM tidak mengambil sampel token.
- **Kompresi temporal**: pengurangan jumlah frame di ruang laten (faktor \(r_t\), mis. 4) oleh VAE video, memanfaatkan redundansi antar-frame; mengurangi token secara linear dan attention secara kuadratik.
- **Latent video**: tensor laten berukuran \(T\times\frac{H}{r_s}\times\frac{W}{r_s}\times C\) hasil VAE video, tempat diffusion/flow bekerja sebelum didecode menjadi frame.

Istilah tambahan (tidak dimiliki modul lain menurut `OWNERSHIP.md`):
- **Codebook**: himpunan K vektor yang dipelajari; kuantisasi memilih vektor terdekat.
- **Kuantisasi vektor (VQ)**: mengganti vektor kontinu dengan entri codebook terdekat (argmin jarak).
- **Rugi kuantisasi**: galat \(\mathbb E\lVert x-c(x)\rVert^2\) akibat pembulatan ke codebook atau grid; ±Δ²/6 per titik 2D untuk sel kecil.
- **Prediksi per skala (next-scale prediction)**: unit autoregresi berupa satu peta token per resolusi (VAR), bukan satu token.
- **Fusi dini (early fusion)**: token gambar dan teks dimasukkan ke urutan yang sama sejak lapis pertama (Chameleon).
- **Spacetime patch**: potongan laten video yang mencakup beberapa frame dan petak spasial, unit token pada model video (istilah laporan Sora).
- **VAE causal**: VAE video yang konvolusi temporalnya hanya melihat masa lalu, sehingga frame pertama dikodekan sendiri dan \(T=(F-1)/r_t+1\).
- **Condition encoder**: istilah Qwen-Image untuk MLLM yang mengubah prompt menjadi kondisi bagi MMDiT.

## 15. Catatan ketidakpastian & koreksi

**Belum terverifikasi atau sengaja tidak dikutip.**
- Tanggal Gemini Omni: 19 Mei 2026, terverifikasi saat verifikasi dari metadata blog resmi (`datePublished` 2026-05-19T17:45:00Z; teks blog sendiri tidak menampilkan tanggal), cocok dengan TechCrunch. Riset AI Image R19 mencatat "Gemini Omni Flash 1.0–1.2 (2026-06-30 → 11-05)" yang tampak bertentangan dengan blog ("rolling out today" saat I/O); kemungkinan itu tanggal versi, belum dicocokkan.
- Lisensi HyperCLOVA X 8B Omni dan Dynin-Omni tidak dibaca (ringkasan pencarian menyebut lisensi kustom komersial bersyarat untuk HyperCLOVA X). Halaman arXiv 2604.00007 menulis v1 dikirim 9 Mar 2026 padahal awalan ID 2604; dicatat apa adanya.
- Ukuran persis kepala MLP MAR (parameter) tidak dibaca dari kode; §3.2 memberi perkiraan berlabel.
- Bentuk proyeksi teks di `QwenImageTransformer2DModel` tidak dibaca (§3.3).
- Lisensi kode MAR (`LTH14/mar`): MIT (berkas LICENSE, dicek saat verifikasi 24 Des 2026); lisensi bobot tidak dibaca terpisah.
- Kartu ChatGPT Images 2.5 tidak kami buka; isinya (Sunburst, Flare) dari ringkasan pencarian dan R16 AI Image.
- Klaim The Next Web bahwa OpenAI menolak menyebut arsitektur GPT Image 2: sekunder, dari pramuka S2, tidak dibuka.
- Default Janus `num_patches = 32` di `JanusVQVAEConfig` tidak kami tafsirkan (bukan angka paper 384² → 24×24).

**Koreksi terhadap pramuka S2 §5c–5d dan spesifikasi.**
- S2 menaruh Transfusion dan HunyuanImage 3.0 dalam satu baris "AR + head kontinu/diffusion". Lebih tepat dibagi dua varian: kepala kecil per token (MAR, NextStep-1) vs diffusion di dalam backbone bersama (Transfusion, BAGEL, HunyuanImage 3.0). Spesifikasi menyebut pola kedua sebagai "kepala kecil"; halaman perlu menyebut varian b2 agar HunyuanImage 3.0/BAGEL tidak salah tempat.
- S2: "Nano Banana 2 = Gemini 3.1 Flash Image (2026-02-26, R)". R16 AI Image memakai ID API `gemini-3.1-flash-image` dan `gemini-nano-banana-2.1` sebagai model berbeda; halaman ini tidak memakai pemetaan nama S2 itu.
- S2 menyebut "Gemini Omni Flash (Google I/O, 2026-05-19): any-to-any, keluaran klip video sekitar 10 detik dengan audio (R)". Blog resmi yang kami buka hanya menjamin keluaran video dan menjanjikan gambar/audio "in time"; durasi 10 detik tidak kami temukan di blog.
- S2: "VAR 2404.02905" tercantum di baris AR diskret: benar, tetapi VAR adalah AR **per skala**, bukan raster; spesifikasi sudah menyebutnya.
- Spesifikasi "Paper & sumber kunci" menulis "Zhou dkk. (2024), Transfusion" dan "Li dkk. (2024), MAR": cocok. VQGAN (Esser, Rombach & Ommer 2021) dan VQ-VAE (2017) cocok dengan arXiv.
- FACTS §4 "Arsitektur … model tertutup tidak dipublikasikan" perlu nuansa untuk modul ini: ada pernyataan arsitektur **tingkat tinggi** yang resmi (4o image generation = autoregresif; Veo 3 = latent diffusion dengan denoiser Transformer; Sora 2024 = diffusion Transformer atas spacetime patches). Rincian (ukuran, tokenizer, data) tetap tidak dipublikasikan.

**Sumber yang bertentangan.** Engadget menyebut Gemini Omni "langkah berikutnya" dari Nano Banana/Veo, Decrypt menyebutnya menggabungkan Veo, Nano Banana, dan Genie (ringkasan pencarian). Keduanya sekunder; blog resmi tidak menyebut komposisi internal. Halaman tidak boleh memilih salah satu.

**Koreksi dari build dan review M36 (26 Des 2026).**
- Ukuran kepala diffusion MAR: §3.2 memperkirakan "3 blok ±10 juta, ±1% dari backbone 943M". Builder membaca kode resmi `LTH14/mar` (`models/diffloss.py` kelas `SimpleMLPAdaLN`, `main_mar.py`, README) pada 26 Des 2026: model rilis memakai kepala lebih besar, MAR-B 6×1.024, MAR-L 8×1.280, MAR-H 12×1.536. Dengan struktur resmi itu kepala MAR-H = 151.206.944 parameter (±16% dari 943M, karena 943M di README sudah termasuk kepala), dan kepala default paper 3×1.024 (z 1.024) = 20.261.920. Angka ini hitungan kita dari struktur kode, bukan dari metadata checkpoint.
- Langkah AR MAR: default `--num_iter` di `main_mar.py` memang 64, tetapi perintah evaluasi model rilis di README memakai `--num_iter 256`. Halaman menyebut keduanya.
- Tabel tiga pola §2.1 menulis Transfusion sebagai "contoh terbuka", padahal sidecar `tabel_generasi` mencatat bobotnya tidak ditemukan. Halaman menulis "paper; bobot tidak ditemukan riset".
- Jarak ke pusat mode terdekat dengan S = 100: dari (0,5; −0,3) 0,111160 (riset 0,111159) dan dari (2, 2) 0,191154 (riset 0,191153). Selisihnya datang dari koordinat yang dibulatkan 6 desimal di riset.
- §7.4 "(0, 0) tetap di (0, 0) untuk semua S" tidak persis: flow-Euler S = 100 bergeser ke (0; −0,000797) karena asimetri numerik. Halaman menulis "hampir tidak bergerak".
- Ukuran varian Cosmos 3 bertentangan dengan R37 (§5.2: Super 64,6B dan Edge 4B; R37: Nano 15,75B dan Super 64,6B, sedangkan Edge tanpa ukuran di siaran pers). Halaman tidak menyebut ukuran varian. BAGEL: §2.4 menulis 7B aktif/14B total, sidecar 14,7B; halaman menulis "7 miliar aktif dari ±14 miliar".
- Review (50 fakta, 1 salah): petunjuk Lab 36.1 menyebut 25.600 langkah sebagai "angka yang sama dengan hitungan paper MAR", padahal paper tidak menulis 25.600. Kini: "256 token × 100 langkah (setelan paper MAR)". Label klaim resmi ditambah untuk durasi model tertutup (Seedance 2.5 30 detik, Kling 4.5 Preview 45 detik; sumber AI Image R19), parameter `complexity` GPT Image 2.6, `partial_images`, dan dua ID Gemini API.
- Lab 36.5 menampilkan FLOP attention 4N²d dengan label "bila N diproses sekaligus" (rumus §7.5). Total attention AR dengan KV cache (Σ 4·i·d ≈ 2N²d) tidak dibahas. Lisensi HyperCLOVA X 8B Omni dan Dynin-Omni tetap belum dibaca.

### Log verifikasi (24 December 2026)

Agent verifikasi independen; skrip dan unduhan di `.work/scratch/verifikasi-M36/`. Verdict: **benar** = cocok dengan sumber primer; **diperjelas** = benar tetapi kalimatnya disempurnakan.

| Klaim | Verdict | Sumber | Perubahan |
|---|---|---|---|
| Chameleon 512² → 1.024 token, K 8.192, BPE 65.536 termasuk 8.192 kode | benar | arXiv 2405.09818 HTML §2.1 | — |
| MAR: MLP 3 blok × 1.024, LN→Linear→SiLU→Linear, z ditambah ke time embedding → AdaLN; "Using 100 steps is sufficient" | benar | arXiv 2406.11838 HTML | — |
| MAR: penulis Li, Tian, Li, Deng, He; NeurIPS 2024 | benar | API arXiv; Comments "Neurips 2024 (Spotlight)" | — |
| Lisensi kode MAR (sebelumnya "belum dicek") | MIT | LICENSE github.com/LTH14/mar | §15 dan sidecar diperbarui |
| Transfusion λ = 5 | benar | arXiv 2408.11039 HTML ("We set the λ coefficient … to 5") | — |
| VAR: skala 1…16 → 680 token, 10 langkah, K 4.096 | benar | FoundationVision/VAR `models/__init__.py`, `utils/arg_util.py`; Σp² = 680 (Python) | — |
| Janus: SigLIP-Large-Patch16-384, codebook 16.384, f 16, adaptor MLP 2 lapis | benar | arXiv 2410.13848 HTML | — |
| LlamaGen: kode ℓ2-normal, K 16.384 | benar | arXiv 2406.06525 HTML | — |
| Emu3: 4.096 token, K 32.768, 4× temporal, 8×8 spasial, berbasis MoVQGAN | benar | arXiv 2409.18869 HTML | — |
| Kutipan MAGVIT-v2, HunyuanVideo (refiner dua arah), Wan (umT5), Qwen-Image (tiga komponen), Imagen | benar, persis | arXiv HTML/abs masing-masing | — |
| Gemini 1.0 "natively output images using discrete image tokens" | benar | arXiv 2312.11805 HTML §2 | — |
| HyperCLOVA X 8B Omni dan Dynin-Omni: kutipan, tanggal v1/v2 | benar | arXiv abs + API | — |
| NextStep-1: AR 14B + flow matching head 157M | benar | arXiv 2508.10711 abs | — |
| Tanggal v1 dan penulis pertama 21 paper §13 | benar | export.arxiv.org API | — |
| Addendum GPT-4o 25 Mar 2025: dua kutipan; metadata C2PA | benar | PDF cdn.openai.com | §5.4 diperjelas (OpenAI = C2PA, bukan SynthID) |
| ChatGPT Images 2.0 system card terbit 21 Apr 2026; kutipan thinking mode | benar | deploymentsafety.openai.com | — |
| Gemini Omni: tiga kutipan, Koray Kavukcuoglu, Omni Flash "rolling out" hari itu, SynthID | benar | blog.google | — |
| Tanggal Gemini Omni 19 Mei 2026 (sebelumnya hanya TechCrunch) | benar, kini dari sumber primer | metadata blog `datePublished` 2026-05-19T17:45:00Z | §2.8, §6, §13, §15 diperbarui |
| Nano Banana 3: "best and most precise image model yet", layer, latar transparan, SynthID + C2PA, 8 Des 2026 | benar | blog.google (`datePublished` 2026-12-08; "Last updated" 9 Des) | — |
| Veo 3: kutipan latent diffusion; model card 23 Mei 2025, diperbarui 13 Jan 2026 | benar; kutipan ada di Tech Report | PDF Tech Report + Model Card | §2.6 atribusi diperjelas |
| Sora 2024: dua kutipan | benar | openai.com | — |
| Claude: "image understanding model only …" | benar | platform.claude.com/docs vision | — |
| Wan2.1 `sample_fps = 16`; Cosmos Tokenizer "up to 2048x (=8x16x16)" | benar | GitHub raw | — |
| transformers 5.27.1, numpy 2.5.5; default config VQVAE Janus/Emu3/Chameleon; `generation_mode` di `generate` Janus | benar | introspeksi venv | — |
| 9 ID video (judul, kanal, durasi, tanggal) | benar, semua `ok: true` | tools/yt-verify.mjs | — |
| Tabel token/bit §2.2; token, FLOP, porsi, relatif §4.3/§7.5; parameter Wan 14B §3.4; Elo Δ 201 → 76% | benar | hitung ulang Python independen | — |
| Galat kuantisasi eksak, entropi, sel terisi (B 2–64); vektor flow-Euler §7.4 | benar | implementasi Python independen (momen parsial Gaussian, velocity eksak) | — |
| Resep §7.2/§7.3 (piksel, k-means 6 kasus, hitungan token dataset, adegan 0/1); replika RNG Python ↔ `IMG.rng` | benar | implementasi ulang dari teks catatan + node | — |
| "Δ²/6 hanya tepat bila Δ ≪ s; grid kasar → galat eksak lebih besar" | salah sebagian | hitungan sendiri: B = 2 → 0,573 < 0,667; B = 32 (Δ ≈ 1,4s) sudah sama 6 digit | §2.4 dikoreksi |
| "Attention ±76% FLOP per lapis" (§5.4) vs porsi 0,7111 di lab | keduanya benar, asumsi FFN beda | R19 (FFN 13.824) vs rumus lab (FFN 4×) | §5.4 diberi catatan |
| Nama API lab `v.flow`, `Plot.tokens`, `LM.sample.pick` | belum ada di aset; direncanakan FOUNDATION-SPEC | `assets/js/lib/*.js`, FOUNDATION-SPEC §2, §3.3 | catatan di §7 |
| Angka Arena/harga §5.3, model video §5.2, text encoder §2.5 | konsisten dengan sumber yang dirujuk; sumber primer tidak dibuka ulang | grep R14/R16/R19 AI Image | — |

### Fakta lintas modul
- OpenAI menyatakan resmi "4o image generation is an autoregressive model natively embedded within ChatGPT" (Addendum GPT-4o System Card: Native image generation, 25 Mar 2025); tokenizer, ukuran, dan ada tidaknya decoder tambahan tidak dijelaskan — cdn.openai.com Native_Image_Generation_System_Card.pdf, 2026-12-24
- System card ChatGPT Images 2.0 (terbit 21 Apr 2026): "thinking mode" menambah penalaran dan tool use (pencarian web, beberapa gambar per prompt) ke generasi gambar; tidak ada pernyataan arsitektur — deploymentsafety.openai.com/chatgpt-images-2-0, 2026-12-24
- Dokumentasi Claude: "Claude is an image understanding model only … it cannot generate, produce, edit, manipulate, or create images" — platform.claude.com/docs/en/build-with-claude/vision, 2026-12-24
- Gemini Omni (blog I/O 2026, Koray Kavukcuoglu): "Omni is our new model that can create anything from any input — starting with video"; keluaran gambar dan audio "in time"; semua video ber-SynthID; arsitektur tidak diungkap — blog.google gemini-omni, 2026-12-24
- Nano Banana 3 (blog Google 8 Des 2026): edit per objek, layer, latar transparan, SynthID + C2PA; arsitektur tidak diungkap — blog.google nano-banana-3, 2026-12-24
- Veo 3 Tech Report dan model card (23 Mei 2025, diperbarui 13 Jan 2026): latent diffusion, laten audio temporal dan laten video spasio-temporal didenoise bersama oleh denoiser berbasis Transformer — storage.googleapis.com/deepmind-media, 2026-12-24
- Laporan teknis Sora (2024): diffusion model berkondisi teks atas "spacetime patches of video and image latent codes"; "Model and implementation details are not included" — openai.com/index/video-generation-models-as-world-simulators, 2026-12-24
- Laporan Gemini 1.0 (arXiv 2312.11805): model "can natively output images using discrete image tokens" (pernyataan Gemini 1.0, bukan Nano Banana) — arxiv.org, 2026-12-24
- Tokenizer gambar terbuka: Chameleon 512² → 1.024 token, K 8.192 (bagian dari BPE 65.536); Janus f16, K 16.384 (384² → 576 token); Emu3 K 32.768, kompresi 4×8×8 (512² → 4.096 token); LlamaGen f16, K 16.384, dim kode 8 — arXiv 2405.09818, 2410.13848, 2409.18869, 2406.06525 + config transformers 5.27.1, 2026-12-24
- MAR: kepala diffusion MLP 3 blok lebar 1.024, \(z\) masuk lewat AdaLN; "Using 100 steps is sufficient" — arXiv 2406.11838, 2026-12-24
- Imagen: "generic large language models (e.g. T5), pretrained on text-only corpora, are surprisingly effective at encoding text for image synthesis" — arXiv 2205.11487, 2026-12-24
- HunyuanVideo memakai MLLM decoder-only sebagai text encoder plus "bidirectional token refiner" dan token akhir CLIP-L sebagai panduan global; Wan memakai umT5 karena "outperforms other unidirectional attention mechanism LLMs in composition" — arXiv 2412.03603, 2503.20314, 2026-12-24
- Wan 2.1 `sample_fps = 16` (81 frame ≈ 5,06 detik); 720p → 21×45×80 = 75.600 token (VAE 4×8×8, patch 2) — GitHub Wan2.1 + hitungan, 2026-12-24
- Klip 5 detik 720p @24 fps, VAE causal r_s 8, patch 2, r_t 4: 121 frame → 31 frame laten → 111.600 token; tanpa kompresi temporal 432.000 token (attention ±14,98×) — dihitung m36_vectors.py, 2026-12-24
- Cosmos Tokenizer (NVIDIA): kompresi spasial 8× atau 16×, temporal 4× atau 8×, total sampai 2.048×; varian kontinu (CV/CI) dan diskret (DV/DI) — README NVIDIA/Cosmos-Tokenizer, 2026-12-24
- Any-to-any terbuka 2026: HyperCLOVA X 8B Omni (arXiv 2601.01792, v1 5 Jan 2026; teks, audio, visi sebagai masukan dan keluaran) dan Dynin-Omni (arXiv 2604.00007; masked diffusion 8B omnimodal) — arxiv.org, 2026-12-24
- Video lolos yt-verify untuk M36: iv-5mZ_9CPY, yQvELPjmyn0, yJ396Ksiv2s, JoxCUetOADc, 2f3K43FHRKo, KAYYo3lNOHY (cadangan HDSLNhpINUA, j4xgkjWlfL4, wcqLFDXaDO8) — tools/yt-verify.mjs, 2026-12-24
