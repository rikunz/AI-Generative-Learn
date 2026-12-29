# R42 — Interpretability II: Superposition, SAE, Attribution Graph & Steering
> Riset swarm • Tanggal: 2026-12-24 • Modul: modules/m42-interp-fitur/ • Status: final

## 0. Ringkasan untuk builder

1. **Pesan inti modul:** satuan makna di dalam model kemungkinan besar adalah **arah** di ruang aktivasi ("fitur"), bukan neuron. Karena fitur yang berguna jauh lebih banyak daripada dimensi, model menumpuknya sebagai arah yang hampir ortogonal (**superposition**), dengan harga interferensi. Alat M42 (SAE, transcoder, attribution graph, steering) adalah upaya membaca dan memakai arah-arah itu. Per Desember 2026, alat-alat ini berguna tetapi jelas belum cukup. Kedua lab terbesar sudah menggeser prioritasnya ke arah yang lebih pragmatis (§2.8).
2. **Aha moment #1 (lab-toy-superposition):** lima fitur dipaksa masuk dua dimensi. Saat fitur padat, model hanya menyimpan 2 fitur terpenting, persis seperti PCA. Saat fitur jarang, kelima fitur muncul sebagai **pentagon beraturan**. Semua ini direproduksi kursus ini [dijalankan, §2.2]: p = 1 → 2 fitur; p = 0,3 → dua pasang antipodal; p ≤ 0,1 → pentagon (cos antarfitur ≈ 0,31 dan −0,81, bias ≈ −0,24).
3. **Hitungan tangan yang membuktikan peran kejarangan:** dua fitur berkepentingan sama dalam satu dimensi. Menyimpan keduanya secara antipodal lebih murah daripada membuang satu fitur bila kepadatan \(p < 4/7\). Secara umum ambangnya \(p^* = 4I_2/(2+5I_2)\). Rumus ini diturunkan di §2.2 dan dicek dengan Monte Carlo 2 juta sampel.
4. **Aha moment #2 (lab-fitur-3d):** delapan fitur di 3D. p = 0,3 menghasilkan oktahedron (3 pasang antipodal, 2 fitur dibuang). p ≤ 0,2 menghasilkan **antiprisma persegi** (8 fitur, dimensionalitas ≈ 3/8). Sumbu koordinat tidak istimewa: memutar solusi tidak mengubah loss. Inilah arti "neuron hanyalah bayangan beberapa arah".
5. **SAE** = autoencoder lebar dan jarang: \(f=\mathrm{act}(W_e(x-b_d)+b_e)\), \(\hat x=W_d f+b_d\), loss \(\lVert x-\hat x\rVert^2+\lambda\lVert f\rVert_1\) atau TopK. Jumlah parameternya \(2dk+d+k\): SAE GPT-2 publik yang dipakai aset = 37.774.080 parameter (cocok dengan berkas 151.096.640 byte), SAE mini kursus = 33.088 parameter.
6. **Jebakan teknis terbesar (aset):** TransformerLens 4.x **menghapus `HookedTransformer`**. Penggantinya `TransformerBridge.boot_transformers("gpt2")` lalu `enable_compatibility_mode()`. SAE `gpt2-small-res-jb` dilatih pada residual stream TransformerLens yang **tersentral** (rata-rata antar-dimensi = 0). Hidden state mentah Hugging Face harus dikurangi rata-ratanya per token dulu, kalau tidak nilai L0 dan rekonstruksi akan kacau.
7. **sae-lens 6.59.1:** `SAE.from_pretrained(release, sae_id, device='cpu', dtype='float32', force_download=False, converter=None, fold_W_dec_norm=False)` kini mengembalikan **hanya objek SAE**. Bentuk tuple lama dipindah ke `from_pretrained_with_cfg_and_sparsity`. Tutorial 2024 yang menulis `sae, cfg, sparsity = SAE.from_pretrained(...)` akan gagal.
8. **Aset `sae-fitur-publik` sudah diuji ujung ke ujung [dijalankan]:** GPT-2 small (MIT) + SAE `jbloom/GPT2-Small-SAEs-Reformatted` lapis 8 `hook_resid_pre` (MIT, 24.576 latent). Korpusnya 144 lanjutan GPT-2 dari 48 prompt tulisan sendiri (7.698 token, bebas lisensi pihak ketiga). Hasilnya L0 rata-rata 64,4 dan FVU 0,154. Isinya 65 latent (45 acak, 15 "bersih", 5 sangat padat) + 10 neuron MLP lapis 7 sebagai pembanding, total 195 KB JSON (sidecar `fitur_gpt2_res8`). Setiap latent punya tautan Neuronpedia untuk indeks yang sama.
9. **Aha moment #3 (lab-penjelajah-fitur):** latent seperti `<title` (maks 37,3), "football" sesudah "favorite", atau durasi ("2 business days", "a year") tampak jauh lebih bersih daripada neuron MLP. Neuron yang aktif pada 64% token jelas campuran. Namun banyak latent acak sulit ditafsirkan, dan kelompok "padat" (aktif pada 18–29% token) nyaris tak bermakna. Label selalu tafsiran, tidak pernah fakta.
10. **lab-sae-mini, ditulis jujur:** SAE 64 → 256 TopK-8 pada aktivasi nyata model 260K (resid_pre lapis 3) mencapai FVU 0,14 dalam 1.500 langkah dan memulihkan 95,7% loss (relatif terhadap ablasi nol) [smoke]. Namun latent yang didapat hampir semua **fitur identitas token/subkata** (" p", "n", " the", "my" di "Amy"). Model sekecil itu tidak memberi fitur konseptual yang menarik, dan halaman harus mengatakannya.
11. **lab-steering [dijalankan, numpy semantik run.c]:** vektor "happy − sad" (selisih rata-rata resid_pre lapis 3 dari 5 pasang kalimat, norma 1,2246) ditambahkan ke posisi hasil generasi. Pada α = 1–3 muncul "She was very happy…" dan teks tetap lancar. Pada α = 6 (penambahan ≈ 96% norma residual) teks rusak. Arah negatif **tidak** memunculkan kata sedih. Steering itu tidak simetris dan tidak presisi.
12. **lab-graf-atribusi:** jaringan rancangan tangan di atas dunia Bahasa Mini (nama → hewan peliharaan → suara). Untuk "suara hewan budi", kontribusi tepi = aktivasi × bobot. Jalur budi → anjing → katakan-menggonggong menyumbang 2,6 ke logit (total 3,1, p = 0,724). Mematikan simpul "anjing" menurunkan p menjadi 0,149. Menukar anjing dengan kucing membalik jawaban menjadi "mengeong" (p = 0,584), sejalan dengan eksperimen Dallas → Texas → Austin di Lindsey dkk. (2025).
13. **Kritik wajib ditulis seimbang (§2.8):** GDM menurunkan prioritas riset SAE (26 Mar 2025) setelah SAE kalah dari linear probe, lalu beralih ke "pragmatic interpretability" (1 Des 2025). AxBench menemukan prompting mengalahkan semua metode steering dan SAE tidak kompetitif. SAE yang sebagian dibekukan acak menyamai SAE terlatih (0,87 vs 0,90). Neuron MLP ternyata sejarang SAE (Arora dkk. 2026). Anthropic sendiri (3 Des 2026) kini lebih banyak mempelajari neuron dan attention head asli daripada model pengganti jarang.
14. **Introspeksi:** pada Claude Opus 4.1, injeksi konsep terdeteksi hanya **±20%** percobaan pada lapis dan kekuatan terbaik, dengan nol false positive di model produksi. Penulisnya sendiri menyebut kemampuan ini "highly unreliable" dan menegaskan bahwa ini bukan klaim kesadaran. NLA (7 Mei 2026) menerjemahkan aktivasi ke teks dan dipakai dalam audit, tetapi penjelasannya bisa memuat klaim palsu.
15. **Batas cakupan:** logit lens, patching, probing, dan induction head milik M41 (cukup tautan). Hampir-ortogonal dan JL milik M02. Safety dan alignment milik M43: bahas monitoring white-box sekadar sebagai motivasi riset.
16. **Label tingkat verifikasi wajib tampil:** angka paper = "dinyatakan penulis"; angka lab = "dihitung kursus ini" (§4 memuat skrip dan keluarannya). Model tertutup (Claude 3 Sonnet, Claude 3.5 Haiku, Opus 4.x): arsitektur dan `d_model` tidak dipublikasikan, jadi jangan menghitung parameter SAE mereka.

## 1. Urutan pengajaran yang direkomendasikan

Total ±195 menit. Peta anatomi: sorot `seg-mixer` dan `seg-ffn`, plus pita "residual stream". Semua anchor wajib dipertahankan dengan urutan sesuai spesifikasi. Ada dua tambahan kecil (ditandai).

| # | Anchor | Judul bagian | Menit | Isi inti | Lab / gambar |
|---|---|---|---|---|---|
| 0 | (pembuka) | Pertanyaan pemandu | 5 | "Satu neuron menyala untuk kucing, mobil, dan tanda kurung" → apa satuan makna? Ulang singkat residual stream dan hook (tautan M41 `s-ruang-residual`; batas metode M41 di `s-batas-metode`). | peta anatomi |
| 1 | `s-polisemantik` | Neuron polisemantik | 15 | bukti (InceptionV1 "Zoom In", model 1 lapis Bricken 2023, contoh stories260K dari M04), privileged basis, mengapa neuron bukan satuan yang tepat; nuansa 2026 | G1 |
| 2 | `s-superposition` | Superposition | 30 | hipotesis, toy model + loss berbobot, hitungan 2-fitur-1-dimensi (ambang 4/7), fase dan geometri (digon, pentagon, oktahedron, antiprisma), dimensionalitas fitur, kaitan hampir-ortogonal M02 | G2, `lab-toy-superposition`, `lab-fitur-3d` |
| 3 | `s-sae` | Sparse autoencoder | 30 | dictionary learning, rumus, hitung parameter, L1 vs TopK vs JumpReLU vs Gated, normalisasi decoder, latent mati, ukuran kamus, metrik (MSE/FVU, L0, loss dipulihkan), feature splitting/absorption | G3, `lab-sae-mini` |
| 4 | `s-membaca-fitur` | Dasbor fitur dan label otomatis | 20 | contoh pengaktif teratas, histogram, logit yang didorong (\(W_d^{(i)}W_U\)), auto-interpretability (explain–simulate–score), apa yang bisa salah | `lab-penjelajah-fitur` |
| 5 | `s-transcoder-graf` | Transcoder, crosscoder, attribution graph | 30 | transcoder, CLT, crosscoder; model pengganti lokal; tepi \(A_{s\to t}=a_s w_{s\to t}\); Dallas → Texas → Austin; validasi dengan inhibisi dan tukar; batas (±25% prompt, attention dibekukan, error node) | G4, `lab-graf-atribusi` |
| 6 | `s-steering` | Steering dan vektor persona | 25 | \(x\leftarrow x+\alpha v\), ActAdd, CAA, clamp fitur SAE, persona vectors, assistant axis; pembanding sederhana (prompting, DiffMean) dan AxBench | G5, `lab-steering` |
| 7 | `s-introspeksi` | Model melaporkan keadaan internalnya | 15 | concept injection (±20%), membedakan "pikiran" dari teks, deteksi prefill, NLA, global workspace; apa yang **tidak** ditunjukkan | — |
| 8 | `s-kritik` | Hasil negatif dan pergeseran prioritas | 15 | pembanding acak, tugas hilir, sirkuit di basis neuron, "dead salmon", kausalitas, pivot GDM dan Anthropic | G6 |
| 9 | `s-tool-fitur` | Library, platform, aset terbuka | 7 | SAELens, TransformerLens 4 (Bridge), Neuronpedia, circuit-tracer, Gemma Scope 2, Qwen-Scope, interp-engine; status per 24 Des 2026 | tabel |
| 10 | `s-peta-riset` | Peta pertanyaan terbuka | 3 | Sharkey dkk. 2025 + daftar pertanyaan 2026 | — |

Tambahan yang disarankan, keduanya **di dalam** anchor yang ada (tanpa anchor baru):
- Kotak "Satu fakta, satu tempat" di awal `s-steering`: steering di M42 = intervensi aditif pada residual. Activation patching (mengganti aktivasi) milik M41.
- Kotak "Model tertutup" di `s-transcoder-graf` dan `s-introspeksi`: semua eksperimen pada Claude adalah **dinyatakan Anthropic**. Pihak luar tidak bisa mereproduksinya karena bobotnya tertutup. Reproduksi terbuka memakai Gemma-2-2B, Llama-3.2-1B, dan Qwen3 lewat circuit-tracer.

## 2. Penjelasan konsep inti

### 2.1 Neuron polisemantik (`s-polisemantik`)

**Intuisi.** Kalau satu neuron = satu konsep, membaca model cukup dengan memberi nama tiap neuron. Kenyataannya, banyak neuron menyala untuk hal-hal yang tidak berhubungan.

**Bukti, dari yang paling tua:**
- Vision: Olah dkk. (2020, *Zoom In*, Distill) mencatat bahwa "Neural networks often contain 'polysemantic neurons' that respond to multiple unrelated inputs." [dicek]
- Bahasa: Bricken dkk. (2023) memakai transformer **satu lapis** dengan MLP **512 neuron**. Neuron-neuronnya sulit ditafsirkan, sedangkan SAE di atas aktivasi yang sama menemukan ribuan fitur yang jauh lebih bersih. Satu kalimat kunci mereka: "Just 512 neurons can represent tens of thousands of features." [dicek]
- Di kursus ini sendiri (R04, M04): pada lapis 0 stories260K, neuron 168 aktif untuk " Lily" dan " Tim", neuron 89 untuk " in" dan " do". Pada lapis 3, konsentrasi token pengaktif neuron acak hanya 0,26–0,76. Neuron makin campuran di lapis dalam. [mesin, dikutip dari R04]
- Lab aset M42 (GPT-2 small, §7.3): 10 neuron MLP lapis 7 yang diambil acak aktif (> 0) pada 4,8%–64% token. Contoh pengaktif teratasnya campuran, misalnya neuron 2549 menyala untuk " WHERE" di SQL sekaligus kata "where" biasa. [dijalankan]

**Definisi formal.** Sebuah unit (neuron) disebut *monosemantik* bila aktivasinya pada dasarnya fungsi dari **satu** fitur masukan, dan *polisemantik* bila ia merespons beberapa fitur yang tidak berhubungan. *Fitur* adalah sifat masukan yang direpresentasikan model, misalnya "teks ini kode Python" atau "token ini nama kota". Elhage dkk. (2022) sengaja tidak mengunci definisi. Definisi yang mereka pegang: fitur adalah sifat yang akan mendapat neuron sendiri pada model yang "cukup besar".

**Privileged basis.** Sebuah basis disebut istimewa bila arsitektur membuat sumbu-sumbunya berbeda dari arah sembarang. Nonlinearitas per elemen (ReLU/GELU/SwiGLU pada neuron MLP) membuat basis neuron istimewa: memutar ruang sebelum ReLU mengubah fungsi. Sebaliknya, residual stream, query, key, dan value **tidak** punya basis istimewa (Elhage dkk. 2021, sudah tercatat di FACTS-RISET R02). Jadi:
- di residual stream, mencari "neuron yang bermakna" tidak masuk akal sejak awal; yang bermakna adalah **arah**;
- di MLP, basis neuron istimewa, tetapi superposition (§2.2) tetap memaksa beberapa fitur berbagi neuron.

**Mengapa neuron bukan satuan yang tepat.** (a) Jumlah fitur yang berguna (nama orang, bahasa, gaya kode, topik, sintaks, …) jauh melampaui jumlah neuron. (b) Representasi bisa tersebar di banyak neuron sekaligus. (c) Di residual stream tidak ada basis istimewa.

**Nuansa 2026 (wajib, agar halaman tidak terdengar usang).** Arora dkk. (Jan 2026) menunjukkan bahwa neuron MLP "are as sparse a feature basis as SAEs". Sekitar 10² neuron cukup mengendalikan perilaku subject–verb agreement. Pada tugas kota → negara bagian → ibu kota, sekelompok kecil neuron menyandi langkah penalaran yang bisa disetir. Anthropic (3 Des 2026) menulis "recent work suggests that many neurons in modern models are more interpretable than was previously appreciated". Kesimpulan yang aman untuk halaman: "neuron sering polisemantik, tetapi tidak selalu tak terbaca. Neuron vs fitur adalah soal unit analisis yang paling berguna, bukan dikotomi mutlak."

**Miskonsepsi.** "Model menyimpan satu konsep per neuron" (sudah dibantah di M04). Kebalikannya, "neuron sama sekali tak berguna", juga keliru (lihat nuansa 2026).

### 2.2 Superposition (`s-superposition`)

**Intuisi.** Di ruang berdimensi m hanya muat m arah yang benar-benar tegak lurus, tetapi muat jauh lebih banyak arah yang **hampir** tegak lurus (M02 `s-dimensi-tinggi`: "exp(n) many 'almost orthogonal' vectors", Elhage dkk. 2022). Bila tiap fitur jarang aktif, dua fitur yang arahnya sedikit bertabrakan jarang aktif bersamaan. Interferensinya jarang terjadi, jadi model "untung" menyimpan lebih banyak fitur daripada dimensi.

**Toy model (Elhage dkk. 2022, arXiv 2209.10652; terbit di transformer-circuits.pub 14 Sep 2022) [dicek].**
- Data: \(x\in\mathbb R^n\), tiap \(x_i=0\) dengan peluang \(S_i\) (kejarangan) dan selain itu \(x_i\sim U[0,1]\). Kepadatan \(p_i = 1-S_i\). Di kebanyakan eksperimen \(S_i=S\).
- Model linear: \(h=Wx\), \(x'=W^\top W x+b\). Model ReLU-output: $$x'=\mathrm{ReLU}(W^\top W x+b),\qquad W\in\mathbb R^{m\times n},\ m<n.$$ Kolom \(W_i\in\mathbb R^m\) adalah **arah fitur i** di ruang tersembunyi. Matriks yang sama dipakai untuk menurunkan dan menaikkan dimensi.
- Loss berbobot kepentingan: $$L=\sum_x\sum_i I_i\,(x_i-x'_i)^2.$$ Notebook resmi merata-ratakan atas batch **dan** fitur, lalu menjumlahkan atas instance.
- Konfigurasi notebook resmi (`toy_models.ipynb`, MIT, dicek): `n_features=5`, `n_hidden=2`, `n_instances=10`, kepentingan `0.9**arange(5)`, kepadatan `20 ** -linspace(0, 1, 10)` (1 → 0,05), init `xavier_normal_` untuk W, b = 0, `AdamW(lr=1e-3)`, batch 1024, 10.000 langkah.

**Penurunan: dua gaya yang bertarung.** Uraikan keluaran fitur i:
$$x'_i=\mathrm{ReLU}\Big(\underbrace{\lVert W_i\rVert^2 x_i}_{\text{sinyal}}+\underbrace{\textstyle\sum_{j\ne i}(W_i\!\cdot\! W_j)\,x_j}_{\text{interferensi}}+b_i\Big).$$
- *Feature benefit:* membuat \(\lVert W_i\rVert\approx 1\) memulihkan fitur i. Untuk model linear, paper memakai analisis Saxe dkk. (x Gaussian) dan memperoleh suku berbentuk \(\sum_i I_i(1-\lVert W_i\rVert^2)^2\).
- *Interferensi:* setiap pasangan dengan \(W_i\cdot W_j\ne 0\) mencemari keluaran, dengan suku \(\sum_{i\ne j} I_j (W_j\cdot W_i)^2\) pada model linear. Teks paper menyebut suku interferensi ini \(\sum_{i\ne j}|W_i\cdot W_j|^2\) dan membandingkannya dengan *coherence* di compressed sensing (\(\max_{i\ne j}|W_i\cdot W_j|\)). Elhage dkk. menamai kedua gaya ini "feature benefit" dan "interference".
- Untuk model ReLU, paper memecah loss menurut pola kejarangan: \(L=(1-S)^nL_n+\dots+(1-S)S^{n-1}L_1+S^nL_0\). Saat \(S\to1\), suku \(L_1\) (vektor dengan satu fitur aktif) dan \(L_0\) (penalti \(\sum_i\mathrm{ReLU}(b_i)^2\)) mendominasi.
- Pada model **linear**, semua interferensi selalu terbayar penuh, jadi optimumnya hanya menyimpan m fitur terpenting secara ortogonal, seperti PCA. Pada model **ReLU**, interferensi negatif "gratis" bila hanya satu fitur aktif, karena ReLU memotongnya ke 0. Bias negatif bisa membuang interferensi positif yang kecil. Itulah sebabnya superposition hanya muncul dengan nonlinearitas dan kejarangan.

**Hitungan tangan wajib: 2 fitur, 1 dimensi (hitungan kursus ini; dicek Monte Carlo).** Bandingkan dua solusi untuk \(n=2, m=1\), \(I_1=1\), \(I_2\) bebas, kepadatan p:
1. *Abaikan fitur 2:* \(W=[1,0]\), \(b=(0,\,p/2)\). Fitur 1 sempurna. Untuk fitur 2, konstanta terbaik adalah \(E[x_2]=p/2\), sehingga loss = \(I_2\,\mathrm{Var}(x_2)=I_2\,(p/3-p^2/4)\), karena \(E[x_2^2]=p/3\).
2. *Antipodal (superposition):* \(W=[1,-1]\), \(b=0\). Bila hanya satu fitur aktif, rekonstruksi sempurna (fitur lain menerima \(-x\), lalu ReLU → 0). Bila keduanya aktif (peluang \(p^2\)), keluaran = \(\mathrm{ReLU}(x_1-x_2)\) dan \(\mathrm{ReLU}(x_2-x_1)\), jadi galat tiap fitur = \(\min(x_1,x_2)\). Karena \(E[\min(U_1,U_2)^2]=\int_0^1 2(1-t)t^2\,dt=1/6\), loss = \(p^2(I_1+I_2)/6\).
3. Antipodal menang bila \(p^2(1+I_2)/6 < I_2(p/3-p^2/4)\). Bagi dengan p: $$p<p^*=\frac{4I_2}{2+5I_2}.$$ Untuk \(I_2=1\): \(p^*=4/7\approx0{,}571\), artinya superposition terjadi saat kejarangan \(S>3/7\). Untuk \(I_2=0{,}5\): 0,444. Untuk \(I_2=0{,}1\): 0,16. Fitur yang kurang penting butuh kejarangan lebih ekstrem sebelum layak disimpan.
4. Contoh angka [dijalankan, 2 juta sampel]: \(p=0{,}5,\ I_2=1\): abaikan 0,10413 (teori 0,10417) vs antipodal 0,08338 (teori 0,08333), jadi antipodal menang. \(p=0{,}6\): abaikan 0,11014 vs antipodal 0,11991, jadi abaikan menang. Pergantian solusi yang tiba-tiba ini adalah versi mini dari "phase change" di paper (yang memakai tiga solusi dan diagram I × S).

**Reproduksi kursus ini (gradien manual + AdamW semantik torch, batch 256, lr 0,003, 2.000–4.000 langkah, 4 restart, solusi loss terkecil dipilih) [dijalankan; model mainan 15 parameter, setiap run < 10 detik]:**

| n, m, kepentingan | kepadatan p | fitur terwakili (‖W_i‖ > 0,5) | geometri | dimensionalitas D_i | bias |
|---|---|---|---|---|---|
| 5, 2, 0,9^i | 1,0 | 2 | dua sumbu ortogonal (PCA) | [1, 1, 0, 0, 0] | fitur tak terwakili ≈ +0,47…0,5 (= nilai rata-rata) |
| 5, 2, 0,9^i | 0,5 | 4 | campuran tak beraturan | 0,57 / 0,51 / 0,49 / 0,43 | ≈ +0,1 |
| 5, 2, 0,9^i | 0,3 | 4 | 2 pasang antipodal (cos −1), saling ortogonal; fitur ke-5 dibuang | 0,5 × 4 | ≈ +0,02 |
| 5, 2, 0,9^i | 0,1 / 0,05 / 0,02 | 5 | **pentagon beraturan**: 5 pasang cos ≈ +0,31 (72°), 5 pasang ≈ −0,81 (144°) | ≈ 0,40 (= 2/5) | ≈ −0,20 / −0,24 / −0,26 |
| 6, 3, seragam | ≤ 0,3 | 6 | **oktahedron** (3 pasang antipodal, sisanya ortogonal) | 0,5 | ≈ 0 |
| 8, 3, seragam | 0,3 | 6 | oktahedron + 2 fitur dibuang | 0,5 / 0 | +0,15 untuk yang dibuang |
| 8, 3, seragam | ≤ 0,2 | 8 | **antiprisma persegi**: cos 8 pasang ≈ 0,28 (tetangga satu persegi), 8 ≈ 0,22, 4 ≈ −0,43 (berseberangan satu persegi), 8 ≈ −0,79 | ≈ 0,37 (≈ 3/8) | ≈ −0,14…−0,26 |
| 4, 3, seragam | ≤ 0,3 | 4 | 2 fitur di sumbu sendiri + 1 pasang antipodal (bukan tetrahedron) | [1, 1, 0,5, 0,5] | ≈ 0 |

Pola antiprisma dicek secara analitik. Untuk antiprisma persegi pada bola satuan dengan tinggi \(h^2=0{,}285\) dan \(r^2=0{,}715\), kosinusnya \(h^2=0{,}285\), \(r^2\cos45°-h^2=0{,}22\), \(h^2-r^2=-0{,}43\), dan \(-r^2\cos45°-h^2=-0{,}79\), cocok dengan keempat kelompok di atas. Dimensionalitas saja **tidak** cukup untuk membedakan kubus dari antiprisma: setiap "tight frame" 8 vektor di 3D memberi D = 3/8. Yang membedakan adalah ada tidaknya pasangan cos = −1.

**Dimensionalitas fitur (Elhage dkk. 2022):** $$D_i=\frac{\lVert W_i\rVert^2}{\sum_j(\hat W_i\cdot W_j)^2}.$$ D = 1 berarti fitur punya dimensi sendiri, ½ berarti pasangan antipodal, 0 berarti tidak dipelajari. Paper melaporkan garis "lengket" di ¾ (tetrahedron), ⅔ (segitiga), ½, ⅖ (pentagon), ⅜ (antiprisma persegi), dan 0. Jumlah \(D_i\) ≈ m bila fitur "dikemas efisien". Reproduksi kursus: jumlah D = 2,000 (pentagon) dan 2,96–2,98 (antiprisma).

**Contoh angka pentagon** (seed terbaik, p = 0,05): ‖W_i‖ ≈ 1,11–1,14 dan b ≈ −0,24. Bias negatif membuang interferensi positif kecil (0,31 × x_j). Bobot sedikit > 1 mengompensasi potongan itu. Paper menulis bahwa model memasang "a slight negative bias to cut off noise" dan memperpanjang bobotnya.

**Catatan reimplementasi (dinyatakan paper):** optimisasi di ruang 2 dimensi "really challenging", sehingga mereka melatih beberapa kali lalu mengambil loss terkecil. Lab wajib memakai beberapa restart.

**Miskonsepsi.**
- "Superposition = model kurang kapasitas, jadi tinggal perbesar model." Paper membuka kemungkinan bahwa superposition tetap ada bahkan saat model diperbesar, dan menyebutnya pertanyaan terbuka.
- "Superposition pasti terjadi di LLM." Toy model memperlihatkan bahwa superposition **bisa** terjadi dan kapan. Di LLM nyata ini tetap hipotesis yang didukung bukti tidak langsung (keberhasilan sebagian SAE), bukan fakta yang diukur langsung.

### 2.3 Sparse autoencoder (`s-sae`)

**Intuisi.** Kalau aktivasi \(x\in\mathbb R^d\) adalah jumlah sedikit fitur aktif dari kamus besar, \(x\approx\sum_i f_i\,\mathbf d_i\), kita bisa mencoba **menemukan kamus itu** (*dictionary learning*). Caranya: latih autoencoder yang lebih **lebar** daripada d dengan hukuman agar hanya sedikit latent aktif.

**Rumus (bentuk kanonis dari spesifikasi; sesuai StandardSAE di sae-lens 6.59.1, yang menyimpan `W_enc` (d, k), `b_enc` (k), `W_dec` (k, d), `b_dec` (d)):**
$$f=\mathrm{act}\big(W_e(x-b_d)+b_e\big)\in\mathbb R^k,\qquad \hat x=W_d f+b_d,$$
$$\mathcal L=\lVert x-\hat x\rVert_2^2+\lambda\lVert f\rVert_1\quad(\text{ReLU}),\qquad\text{atau } f=\mathrm{TopK}(\cdot)\text{ tanpa suku L1}.$$
- Kolom ke-i dari \(W_d\) (\(\mathbf d_i\)) adalah **arah fitur i**. Kolom-kolom ini dinormalkan ke norma 1 setelah setiap langkah. Tanpa itu, model bisa menipu L1 dengan mengecilkan f dan membesarkan \(\mathbf d_i\).
- \(b_d\) dikurangkan sebelum encoder ("pre-encoder bias"). Bricken dkk.: "We constrain the pre-encoder bias to equal the negative of the post-decoder bias and initialize it to the geometric median of the dataset." Konfigurasi SAE GPT-2 publik juga mencatat `b_dec_init_method: geometric_median`. Lab kursus memakai rata-rata data agar sederhana.

**Hitungan parameter untuk kamus berukuran k:** $$P=\underbrace{kd}_{W_e}+\underbrace{k}_{b_e}+\underbrace{dk}_{W_d}+\underbrace{d}_{b_d}=2dk+d+k\ (+k\ \text{untuk ambang JumpReLU}).$$
- SAE mini kursus: d = 64, k = 256 → 2·64·256 + 64 + 256 = **33.088** (kira-kira 1/8 dari model 260K yang dibacanya).
- SAE GPT-2 publik (`gpt2-small-res-jb`, lapis 8): d = 768, k = 24.576 (ekspansi 32×) → 37.748.736 + 768 + 24.576 = **37.774.080**. Dengan float32 = 151.096.320 byte, cocok dengan berkas `sae_weights.safetensors` 151.096.640 byte (selisih 320 byte = header safetensors) [dijalankan]. SAE untuk **satu** lapis lebih besar dari 1/4 model GPT-2 small (124.439.808 parameter, FACTS).

**Penurunan gradien (dipakai lab di browser; dicek dengan beda hingga, §4).** Untuk batch B, \(e=\hat x-x\):
- \(\partial\mathcal L/\partial \hat x = 2e/B\); \(\nabla W_d=(2e/B)^\top f\); \(\nabla f = (2e/B)W_d+\lambda/B\);
- \(\nabla\text{pre}=\nabla f\odot[\text{aktif}]\) (ReLU: pre > 0; TopK: termasuk k terbesar dan > 0);
- \(\nabla W_e=\nabla\text{pre}^\top(x-b_d)\), \(\nabla b_e=\sum\nabla\text{pre}\), \(\nabla b_d=\sum(2e/B)-\sum\nabla\text{pre}\,W_e\).

**Varian fungsi aktivasi (sumber primer):**

| Varian | Ide | Sumber | Catatan |
|---|---|---|---|
| ReLU + L1 | hukuman L1 mendorong kejarangan | Cunningham dkk. 2023 (2309.08600); Bricken dkk. 2023 | L1 menyebabkan *shrinkage* (aktivasi diremehkan secara sistematis) |
| Gated | pisahkan "fitur mana aktif" dari "seberapa besar"; L1 hanya pada gerbang | Rajamanoharan dkk. 2024 (2404.16014) | "half as many firing features" untuk rekonstruksi setara |
| TopK | simpan k pra-aktivasi terbesar; kejarangan dikendalikan langsung | Gao dkk. 2024 (2406.04093), berbasis k-sparse AE Makhzani & Frey 2013 | tanpa λ; sedikit latent mati dengan modifikasi; hukum skala bersih |
| JumpReLU | \(f=z\cdot H(z-\theta)\) dengan ambang θ per latent; dilatih dengan straight-through estimator; L0 dilatih langsung | Rajamanoharan dkk. 2024 (2407.14435) | dipakai Gemma Scope |
| BatchTopK, Matryoshka | varian kelas sae-lens (`BatchTopKTrainingSAE`, `MatryoshkaBatchTopKTrainingSAE`) | dokumentasi sae-lens 6.59.1 (introspeksi) | Gemma Scope 2 memakai "Matryoshka training" (dinyatakan GDM) |

**Latent mati (dead latent):** latent yang tidak pernah aktif pada jendela data yang besar. Datanya:
- Bricken dkk. (2023), run A/1 (4.096 fitur): 168 mati (tidak aktif pada 100 juta contoh) dan 292 "ultralow density".
- Templeton dkk. (2024), Claude 3 Sonnet: mati ≈ 2% (SAE 1M), 35% (4M), 65% (34M), diukur pada 10⁷ token.
- Gao dkk. (2024) melaporkan modifikasi yang menekan latent mati "even at the largest scales".
- Pelajarannya: kamus makin besar, makin banyak kapasitas yang terbuang tanpa trik khusus (resampling, AuxK, inisialisasi terikat \(W_e=W_d^\top\)).

**Ukuran kamus dan feature splitting.** Kamus yang lebih besar memecah satu fitur kasar menjadi beberapa fitur halus (Bricken dkk. 2023, "feature splitting"; SAE GPT-2 punya rilis eksperimen `gpt2-small-res-jb-feature-splitting` dengan lebar 768 sampai 98.304 di lapis 8). Chanin dkk. (2024, 2409.14507, "A is for Absorption") menunjukkan *absorption*: fitur umum "bolong" karena kasus khususnya diserap fitur lain. Akibatnya, "fitur" bergantung pada ukuran kamus. Inilah alasan utama miskonsepsi "SAE menemukan fitur sebenarnya" keliru.

**Metrik evaluasi:**
- *Rekonstruksi:* MSE, atau **FVU** = \(\sum\lVert x-\hat x\rVert^2/\sum\lVert x-\bar x\rVert^2\) (1 − explained variance).
- *Kejarangan:* **L0** = rata-rata jumlah latent aktif per token.
- *Loss model yang dipulihkan:* sisipkan \(\hat x\) ke forward model, lalu \(\text{recovered}=\frac{CE_{\text{ablasi}}-CE_{\text{SAE}}}{CE_{\text{ablasi}}-CE_{\text{bersih}}}\). Bricken dkk.: 79% pengurangan loss log-likelihood MLP dipulihkan untuk A/1. Templeton dkk.: SAE menjelaskan ≥ 65% varians dengan L0 < 300.
- *Tafsir:* skor auto-interp (§2.4).
- *Tugas hilir:* probing, steering, unlearning (lihat kritik §2.8).

**Contoh angka SAE mini kursus (resid_pre lapis 3 stories260K, 39.989 token latih dari 200 cerita korpus260k, 7.859 token evaluasi dari 40 cerita; dinormalkan agar rata-rata ‖x‖ = √64; skala 1,15340) [smoke, 1.500 langkah, ±10–16 detik per run]:**

| konfigurasi | FVU awal → akhir | L0 akhir | latent mati | CE (nat/token) |
|---|---|---|---|---|
| TopK k = 8 | 0,714 → **0,140** | 8,0 | 0% | bersih 1,2775 · sisip SAE 1,6752 · ablasi rata-rata 5,8468 · ablasi nol 10,4483 → dipulihkan 95,7% (vs nol), 91,3% (vs rata-rata) |
| ReLU + L1 λ = 1 | 2,823 → 0,151 | 31,0 | 0% | — |
| ReLU + L1 λ = 3 | 2,825 → 0,391 | 8,8 | 0% | — |

Ada tiga pelajaran yang wajib tampil:
- (i) Pada L0 yang hampir sama (≈ 8–9), TopK merekonstruksi jauh lebih baik daripada L1 (FVU 0,14 vs 0,39). Inilah efek shrinkage L1.
- (ii) FVU 0,14 tetap menambah CE +0,40 nat/token. Rekonstruksi "bagus" tidak berarti perilaku model terjaga.
- (iii) Dengan 256 latent dan 1.500 langkah, tidak ada latent mati. Untuk memperlihatkan latent mati, lab menyediakan preset kamus 2.048 dengan TopK k = 4: mati 24% pada langkah 1.500. Kamus 1.024 dengan k = 8 hanya 0,5%, sedangkan λ L1 yang besar justru membuat rekonstruksi kolaps tanpa latent mati (§7.4).

**Miskonsepsi.** "SAE menemukan fitur sebenarnya." SAE menemukan **satu** dekomposisi yang jarang. Dekomposisi itu bergantung pada lebar kamus, data, λ/k, dan seed. Korznikov dkk. (2026) melaporkan bahwa pada data sintetis dengan fitur kebenaran yang diketahui, SAE hanya memulihkan 9% fitur sejati meski explained variance 71%.

### 2.4 Membaca fitur: dasbor dan label otomatis (`s-membaca-fitur`)

**Komponen dasbor** (pola Bricken 2023 → SAEDashboard → Neuronpedia):
1. **Contoh pengaktif teratas**: potongan teks dengan aktivasi tertinggi, token diberi warna sesuai aktivasi.
2. **Histogram aktivasi** (bukan nol) dan **frekuensi** (fraksi token dengan f > 0).
3. **Logit yang didorong/ditekan**: \(W_d^{(i)}\cdot W_U\), yaitu arah fitur dikalikan matriks unembedding. Ini efek langsung fitur pada logit, dengan mengabaikan lapis-lapis berikutnya dan normalisasi akhir. Untuk aset GPT-2, `W_U` diambil dari TransformerBridge mode kompatibilitas (unembed tersentral). Selisih logit antartoken tidak berubah oleh pemusatan itu.
4. Opsional: contoh pada rentang aktivasi menengah ("interval sampling"). Bricken dkk. mencatat fitur makin tidak spesifik saat aktivasi melemah.

**Auto-interpretability.** Bills dkk. (OpenAI, 2023, *Language models can explain neurons in language models*) memakai pola **explain → simulate → score**: model besar menulis penjelasan dari contoh pengaktif, model lain menyimulasikan aktivasi dari penjelasan itu, lalu korelasi simulasi vs aktivasi nyata menjadi skor. Paulo dkk. (2024, 2410.13928) menskalakan pendekatan ini ke jutaan fitur SAE dengan skor deteksi dan fuzzing.

**Apa yang bisa salah:**
- (a) Label dibuat dari contoh **teratas**, padahal sebagian besar aktivasi berada di rentang lemah, tempat makna fitur bisa berbeda.
- (b) Label bisa terlalu luas atau terlalu sempit, dan *sensitivity* (apakah fitur aktif di semua teks yang cocok dengan label) sulit diukur. Templeton dkk. mengakui "more difficulty in quantifying feature sensitivity".
- (c) Heap dkk. (2025) menemukan bahwa skor auto-interp dan metrik rekonstruksi SAE yang dilatih pada transformer **berbobot acak** bisa mirip dengan model terlatih. Skor agregat tinggi tidak menjamin fitur komputasional.
- (d) Korpus kecil memberi bukti lemah. Aset kursus hanya 7.698 token, jadi banyak latent cuma punya 3–10 contoh (§7.3).
- (e) Fitur "token tunggal" (aktif pada satu token tertentu) mudah dilabeli tetapi kurang informatif. Pada SAE mini 260K, hampir semua latent seperti itu.

**Miskonsepsi.** "Label fitur otomatis bisa dipercaya begitu saja." Label adalah hipotesis yang harus diuji dengan intervensi (steering/ablasi) dan contoh tandingan.

### 2.5 Transcoder, crosscoder, attribution graph (`s-transcoder-graf`)

**Mengapa SAE belum cukup untuk sirkuit.** Fitur SAE di residual stream adalah kombinasi linear banyak neuron. Menelusuri pengaruh fitur di lapis ℓ ke fitur di lapis ℓ+1 harus melewati MLP yang padat dan nonlinear. Dunefsky dkk. (2024) menulis bahwa hal ini menghasilkan sirkuit yang "intractably large" atau gagal memisahkan perilaku lokal dan global.

**Transcoder** (Dunefsky, Chlenski, Nanda 2024, 2406.11944): sebuah "MLP lebar yang jarang" dilatih meniru **keluaran** MLP dari **masukannya**: $$f=\mathrm{act}(W_e\,x_{\text{mlp-in}}+b_e),\qquad \widehat{\mathrm{MLP}(x)}=W_d f+b_d.$$ Hubungan antarfitur lewat MLP lalu terurai menjadi suku yang bergantung masukan dan suku yang tidak (bobot). Transcoder dilatih pada model 120M, 410M, dan 1,4B, dengan hasil "at least on par with SAEs" dalam kejarangan, kesetiaan, dan keterbacaan.

**Cross-layer transcoder (CLT)** (Ameisen dkk. 2025): fitur di lapis ℓ membaca residual stream di ℓ dan menulis ke keluaran MLP **semua** lapis ℓ … L, yang menurut penulis "greatly simplifies the resulting circuits". Gagasan "cross-layer superposition" sendiri berasal dari catatan crosscoder (di bawah). Mereka melatih CLT berukuran 300K–10M fitur pada model 18 lapis, dan 300K–30M fitur pada Claude 3.5 Haiku. CLT 18L terbesar menyamai token teratas model asli pada 50% prompt bergaya pretraining.

**Crosscoder** (Lindsey dkk., 25 Okt 2024, catatan riset): membaca dan menulis ke **banyak lapis**, bahkan ke **banyak model**. Kegunaannya: fitur lintas lapis, penyederhanaan sirkuit, dan *model diffing* (fitur yang muncul atau hilang setelah fine-tuning). Anthropic menyebutnya "preliminary work".

**Attribution graph pada satu prompt (Ameisen dkk. 2025, metode):**
1. Bangun **model pengganti lokal**: MLP diganti CLT; **pola attention dan penyebut normalisasi dibekukan** dari forward asli; galat rekonstruksi tiap MLP dimasukkan sebagai **error node**. Hasilnya, keluaran model pengganti lokal **sama persis** dengan model asli pada prompt itu.
2. Simpul: fitur aktif, embedding token, error node, dan logit keluaran. Logit hanya untuk token yang mencapai 95% massa peluang, maksimal 10.
3. Tepi: $$A_{s\to t}=a_s\,w_{s\to t},$$ yaitu aktivasi sumber × bobot virtual (jumlah semua jalur linear lewat residual dan OV attention yang dibekukan). Karena semua nonlinearitas diberi stop-gradient, pra-aktivasi \(h_t=\sum_s A_{s\to t}\).
4. Pangkas graf: jumlah simpul turun ≈ 10× sementara perilaku yang dijelaskan hanya turun ≈ 20%. Kelompokkan fitur sejenis menjadi **supernode**.
5. **Validasi pada model asli**: inhibisi (jepit fitur ke kelipatan negatif) atau tukar fitur, lalu lihat keluaran.

**Contoh komputasi bertahap (Lindsey dkk. 2025, Claude 3.5 Haiku; dinyatakan Anthropic).** Prompt "Fact: the capital of the state containing Dallas is" → "Austin". Graf memperlihatkan Dallas → fitur Texas, lalu Texas + "say a capital" → "say Austin", ditambah jalan pintas langsung Dallas → say Austin. Inhibisi fitur Dallas menurunkan fitur Texas dan say Austin, dan model mengeluarkan ibu kota negara bagian lain. Mengganti fitur Texas dengan fitur California (dari prompt "Oakland") menghasilkan "Sacramento". Contoh tukar lain: Georgia → Atlanta, British Columbia → Victoria, China → Beijing, Byzantine → Constantinople. Paper yang sama memuat perencanaan rima pada puisi (kata rima dipilih sebelum baris ditulis), sirkuit multibahasa, aritmetika, halusinasi dan pengenalan entitas, penolakan, jailbreak, kesetiaan chain-of-thought, dan model dengan tujuan tersembunyi.

**Hitungan wajib: atribusi pada jaringan dua lompatan (lab-graf-atribusi, angka [dijalankan]).** Prompt "suara hewan budi". Dunia Bahasa Mini: budi memelihara anjing.
- Aktivasi: tok:budi = 1, tok:suara = 1 → hewan:anjing = ReLU(1,0 × 1) = **1,0**; konteks:katakan-suara = **1,0**.
- katakan:menggonggong = ReLU(1,2 × 1,0 + 0,8 × 1,0 + 0,3 × 1 (pintas budi) − 1,0) = ReLU(1,3) = **1,3**.
- Kontribusi tepi ke logit "menggonggong": katakan:menggonggong → logit = 1,3 × 2,0 = **2,6**; hewan:anjing → logit (langsung) = 1,0 × 0,5 = **0,5**; total logit **3,1**.
- Softmax atas 8 keluaran (4 suara + 4 nama hewan; logit "anjing" = 0,2 × 2 + 0,5 = 0,9; enam lainnya 0): p(menggonggong) = e^{3,1}/(e^{3,1}+e^{0,9}+6) = 22,198/30,657 = **0,724**.
- Jalur dua lompatan: budi →(1,0) anjing →(1,2) katakan:menggonggong →(2,6) logit. Ada juga jalur pintas budi →(0,3) katakan:menggonggong dan jalur langsung anjing →(0,5) logit, analog "Dallas → say Austin".
- Ablasi hewan:anjing → katakan:menggonggong = ReLU(0 + 0,8 + 0,3 − 1) = 0,1 → logit 0,2 → p turun ke **0,149** (hampir seragam 1/8 = 0,125). Tukar anjing → kucing → keluaran **mengeong** (p 0,584).

**Batas yang wajib ditulis (dinyatakan penulis):**
- graf memberi "satisfying insight for about a quarter of the prompts we've tried";
- graf menggambarkan **model pengganti**, jadi hanya menghasilkan hipotesis tentang model asli;
- pengaruh lewat **pola attention** (sirkuit QK) tidak tercakup karena attention dibekukan;
- error node menandai bagian yang tidak dijelaskan.

Prioritas Anthropic per Des 2026 menyebut hambatan "interference weights" dan "multiplicity of mechanisms".

**Ketersediaan terbuka.** Anthropic membuka `circuit-tracer` pada 29 Mei 2025. Proyek ini dipimpin peserta Anthropic Fellows bersama Decode Research. Repo kini `decoderesearch/circuit-tracer` (dialihkan dari `safety-research/…`), lisensi MIT, v0.5.5 (25 Nov 2026). Viewer-nya di Neuronpedia. Transcoder yang didukung (README, 24 Des 2026): Gemma-2-2B (PLT GemmaScope, CLT 426K dan 2,5M), Llama-3.2-1B, Qwen3 0,6B–14B, GPT-OSS-20B (CLT), PLT Gemma 3 dari Gemma Scope 2 (270M–27B), dan Llama 3.1 8B Instruct. Gemma-2-2B "is possible with relatively limited GPU resources" (Colab 15 GB). Ini tidak praktis di CPU mesin kursus, jadi kursus memakai lab simulasi dan tautan ke Neuronpedia.

### 2.6 Steering dan vektor persona (`s-steering`)

**Intuisi.** Bila sebuah konsep kira-kira berupa arah \(u\) di residual stream, menambah \(\alpha u\) ke aktivasi seharusnya membuat model "lebih memikirkan" konsep itu, **tanpa mengubah satu bobot pun**.

**Definisi.** Pada lapis ℓ dan posisi yang dipilih: $$x_\ell\leftarrow x_\ell+\alpha\,v,\qquad v=\frac1{|A|}\sum_{a\in A}\bar x_\ell(a)-\frac1{|B|}\sum_{b\in B}\bar x_\ell(b),$$ dengan \(\bar x_\ell(\cdot)\) rata-rata aktivasi di posisi-posisi prompt, A kelompok "positif", dan B kelompok "negatif".

**Mengapa selisih rata-rata?** Andaikan \(x=c\,u+\text{(bagian lain)}\), dengan c = 1 untuk A dan 0 untuk B, dan bagian lain rata-ratanya sama di kedua kelompok (prompt berpasangan yang hanya berbeda di konsep). Maka \(E_A[x]-E_B[x]=u\). Derau yang tidak berkaitan dengan konsep saling menghapus saat dirata-ratakan. Di dunia nyata, "bagian lain" tidak pernah benar-benar sama, jadi v ikut membawa konsep lain. Contohnya ada di eksperimen kursus: steering di **semua** posisi dari prompt "Once upon a time" dengan α = −4 di lapis 2–4 membuat cerita dimulai "a little boy named …", padahal tanpa steering "a little girl named Lily". Padahal kalimat A dan B sama-sama memuat nama dan "girl" dengan seimbang (sidecar `steering_v_L3.generasi_semua_posisi`; satu eksperimen, jangan digeneralisasi).

**Sumber primer:**
- **ActAdd** (Turner dkk., 20 Agu 2023; 2308.10248): satu pasang prompt, misalnya "Love" vs "Hate", tanpa optimisasi. Penulis mengklaim SOTA untuk pergeseran sentimen dan detoksifikasi pada LLaMA-3 dan OPT, "while preserving performance on off-target tasks".
- **CAA** (Panickssery dkk., 9 Des 2023; 2312.06681): rata-rata selisih atas **banyak** pasangan contoh positif/negatif, ditambahkan "at all token positions after the user's prompt" dengan koefisien positif atau negatif, pada Llama 2 Chat.
- **Clamp fitur SAE** (Templeton dkk. 2024): menjepit fitur Golden Gate Bridge ke 10× aktivasi maksimumnya membuat model "self-identify as the Golden Gate Bridge". Menjepit fitur bug kode ke nilai positif memunculkan pesan error halusinasi.
- **Persona vectors** (Chen, Arditi, Sleight, Evans, Lindsey; 29 Jul 2025; 2507.21509): arah untuk sifat seperti *evil*, *sycophancy*, dan kecenderungan halusinasi. Pipeline ekstraksinya otomatis dari deskripsi sifat dalam bahasa alami. Vektor dipakai untuk (1) memantau fluktuasi kepribadian saat deployment, (2) memprediksi dan mencegah pergeseran sifat akibat fine-tuning ("preventative steering"), dan (3) menandai data latih bermasalah per dataset maupun per sampel.
- **Assistant axis** (blog Anthropic 19 Jan 2026; paper Lu, Gallagher, Michala, Fish, Lindsey, arXiv 2601.10387, v1 15 Jan 2026): memetakan "persona space". Satu sumbu mengendalikan kerentanan terhadap pergeseran persona, dipakai melawan jailbreak berbasis persona, dan mengamati "persona drift" yang terjadi alami.

**Pembanding sederhana dan hasil yang tidak memihak SAE.** AxBench (Wu dkk., Jan 2025; Gemma-2-2B/9B): "prompting outperforms all existing methods, followed by finetuning". Untuk deteksi konsep, "difference-in-means" terbaik; SAE "not competitive" di kedua evaluasi. Sebaliknya, Qwen-Scope (Mei 2026, laporan vendor) mengklaim fitur SAE berguna untuk steering bahasa, konsep, dan preferensi. Itu klaim pengembang dan belum dibandingkan dengan baseline AxBench di sumber yang sama. Halaman wajib menampilkan keduanya.

**Contoh angka (lab-steering, model 260K, numpy semantik run.c) [dijalankan].**
- A = 5 kalimat bahagia, B = 5 kalimat sedih berpasangan (§7.5). Untuk ℓ = 3, ‖v‖ = 1,2246, sedangkan norma residual rata-rata di lapis 3 pada prompt uji ≈ 7,686.
- Prompt uji "Once upon a time, there was a girl named Lily. She felt very": tanpa steering P(" happy") = 0,054 (top-1 " p" 0,1165).
- Steering lapis 3 di semua posisi: α = +2 → P(" happy") = 0,167 dan menjadi top-1; α = +4 → 0,248; α = +8 → top-1 berubah jadi potongan tak bermakna "ce".
- Selisih logit(" happy") − logit(" sa") (token pertama " sad") naik monoton dari −3,56 (α = −8) ke +4,70 (α = +16), padahal teksnya sudah rusak jauh sebelum itu.
- Generasi greedy dengan steering hanya pada posisi hasil (mulai posisi 18): α = 1–3 menambah "She was very happy…" dan teks masih lancar; α = 6 rusak; α negatif tidak menghasilkan kata sedih sama sekali.

**Kekuatan dan efek samping.** Steering murah, bisa dibalik, dan tidak menyentuh bobot. Namun:
- (a) kekuatan berlebih merusak kefasihan; ini juga terlihat pada introspeksi: kekuatan tinggi → "brain damage";
- (b) vektor membawa konsep sampingan;
- (c) efeknya tidak simetris dan sangat bergantung pada lapis;
- (d) evaluasi yang adil harus membandingkan dengan prompting.

**Miskonsepsi.** "Steering adalah cara aman dan presisi untuk mengendalikan model." Bukti di atas menunjukkan sebaliknya: steering adalah alat riset dan pemantauan yang kasar, bukan pengaman produksi.

### 2.7 Riset introspeksi (`s-introspeksi`)

**Pertanyaannya:** apakah laporan model tentang "pikirannya" berasal dari keadaan internalnya, atau hanya karangan yang masuk akal? Lindsey (29 Okt 2025, *Emergent Introspective Awareness in Large Language Models*; dinyatakan Anthropic) menjawabnya dengan **concept injection**: vektor konsep disuntikkan ke aktivasi, lalu model ditanya apakah ia mendeteksi "pikiran yang disuntikkan". Contoh "all caps" memakai selisih aktivasi prompt berhuruf kapital dan prompt kontrol. Sebaliknya, 50 vektor konsep untuk uji sistematis dibuat dengan membandingkan satu contoh positif dengan rata-rata banyak prompt lain (dinyatakan penulis).

**Yang ditunjukkan (kutipan dan angka penulis):**
- Opus 4.1 dan Opus 4 mendeteksi dan mengidentifikasi konsep yang disuntikkan "about 20% of the time" bila penyuntikan dilakukan pada lapis dan kekuatan yang tepat. Lapis paling efektif berada sekitar dua pertiga kedalaman model. Uji sistematis 50 konsep memakai lapis itu dengan kekuatan 2.
- Tanpa injeksi, model produksi "consistently denies detecting an injected thought" (0 false positive dari 100 percobaan). Varian "helpful-only" kadang memberi false positive.
- Model dapat membedakan "pikiran" yang disuntikkan dari teks masukan pada posisi token yang sama, dan memakai keadaan internal untuk menolak keluaran yang di-prefill secara tidak wajar.
- Opus 4 dan 4.1 paling baik. Di antara model lain, kinerja "does not strongly correlate with model capability".
- Vektor acak kurang efektif: butuh norma setara kekuatan 8 dan hanya 9/100 percobaan.

**Yang TIDAK ditunjukkan (kata penulis sendiri):**
- "highly unreliable; failures of introspection remain the norm";
- mekanismenya tidak dipastikan dan "could still be rather shallow and narrowly specialized";
- protokolnya tidak alami;
- "may not have the same philosophical significance they do in humans".

**Penerjemahan keadaan internal ke bahasa alami:**
- **NLA** (Fraser-Taliente, Kantamneni, Ong dkk., 7 Mei 2026): dua modul LLM, *activation verbalizer* (aktivasi → teks) dan *activation reconstructor* (teks → aktivasi), dilatih bersama dengan RL untuk merekonstruksi aktivasi residual. Dalam audit pra-rilis Claude Opus 4.6, NLA mengungkap "unverbalized evaluation awareness". Anthropic juga mengakui penjelasannya bisa memuat klaim keliru.
- **Global workspace** (Gurnee, Sofroniew, …, Lindsey; 6 Jul 2026): sekumpulan kecil representasi yang bisa diverbalisasi membentuk semacam "ruang kerja global". Gagasan ini mengilhami metode "mind-reading" lain (Jacobian lens, template lens, oracle lens), menurut catatan prioritas 3 Des 2026.
- Status per Des 2026 (dinyatakan Anthropic): metode white-box ini dipakai di pipeline pemantauan produksi, tetapi "not yet reliable enough to serve as a primary line of defense".

**Miskonsepsi.** "Model yang melaporkan keadaan internalnya berarti sadar." Penulis sendiri menolak tafsiran itu. Yang diuji adalah kesadaran **fungsional** yang sempit (ada hubungan kausal antara keadaan internal dan laporan), bukan pengalaman subjektif.

### 2.8 Kritik dan hasil negatif (`s-kritik`)

Setiap butir: sumber primer → pernyataan inti.
1. **GDM, "Negative Results for SAEs On Downstream Tasks and Deprioritising SAE Research"** (26 Mar 2025): pada deteksi niat berbahaya yang out-of-distribution, "SAEs underperformed linear probes". SAE khusus data chat hanya menutup ±setengah selisihnya. GDM "deprioritising fundamental SAE research for the moment", meski SAE tetap ada di kotak alat.
2. **AxBench** (Wu dkk., 2501.17148): untuk steering, prompting > finetuning > semua metode representasi; untuk deteksi, DiffMean terbaik; SAE tidak kompetitif.
3. **Sparse probing** (Kantamneni dkk., 2502.16681): dalam empat rezim sulit (data langka, kelas tak seimbang, label berderau, pergeseran kovariat), ensembel SAE + baseline tidak konsisten mengalahkan ensembel baseline saja.
4. **Pembanding acak** (Heap dkk., 2501.17727): SAE pada transformer berbobot acak menghasilkan skor auto-interp dan rekonstruksi yang mirip model terlatih. **Korznikov dkk.** (2602.14111, v1 15 Feb 2026, v2 2 Nov 2026): pada data sintetis, SAE memulihkan 9% fitur sejati pada explained variance 71%; baseline dengan arah atau pola aktivasi acak menyamai SAE terlatih: interpretabilitas 0,87 vs 0,90, sparse probing 0,69 vs 0,72, causal editing 0,73 vs 0,72. Ada tanggapan kritis di LessWrong ("Sanity Checks for Sanity Checks for Sparse Autoencoders", 31 Okt 2026), jadi tulis sebagai temuan yang masih diperdebatkan.
5. **"The Dead Salmons of AI Interpretability"** (Méloux dkk., 2512.18792): atribusi, probing, SAE, bahkan analisis kausal bisa memberi penjelasan meyakinkan untuk jaringan **acak**. Usulan mereka: perlakukan metode interpretability sebagai estimator statistik dan uji terhadap hipotesis alternatif.
6. **"Language Model Circuits Are Sparse in the Neuron Basis"** (Arora dkk., 2601.22594): neuron MLP "as sparse a feature basis as SAEs". Sirkuit ±10² neuron mengendalikan perilaku; tanpa biaya melatih SAE.
7. **"Causality is Key for Interpretability Claims to Generalise"** (Joshi dkk., 2602.16698): dengan tangga kausal Pearl, observasi hanya mendukung asosiasi dan intervensi hanya mendukung klaim rata-rata atas sekumpulan prompt. Klaim kontrafaktual per prompt "remain largely unverifiable".
8. **Batas dari Anthropic sendiri:** graf atribusi memuaskan untuk ±25% prompt; error node; attention dibekukan.
9. **Pergeseran prioritas:**
   - GDM, "A Pragmatic Vision for Interpretability" (1 Des 2025): pivot "from ambitious reverse-engineering to a focus on pragmatic interpretability". Mereka memakai "North Star" dan **proxy task** sebagai umpan balik empiris, serta "method minimalism" (mulai dari prompting, steering, probing, membaca CoT).
   - Anthropic, "Interpretability team priorities update" (Jack Lindsey, 3 Des 2026): prioritas bergeser ke riset yang berdampak bagi safety dalam 6–18 bulan, yaitu white-box monitoring, root-causing perilaku bermasalah, *mechanistic localization*, ilmu generalisasi, dan metamodel (NLA, oracle lens). Untuk localization, "we are mostly studying the model's native components, such as neurons and attention heads, rather than training sparse replacement models". Alasannya: dengan bantuan asisten AI, "the benefit of working with the sparsest possible decomposition is significantly reduced". Global mechanistic understanding "has proven difficult".
10. **Jalan lain: model yang terbaca sejak dilatih.** OpenAI (Gao dkk., 17 Nov 2025, 2511.13653) melatih transformer berbobot jarang yang sirkuitnya terbaca. Ada trade-off kapabilitas vs keterbacaan, dan skala di atas puluhan juta parameter tak-nol "remains a challenge".

**Cara menyajikan:** kritik ini **tidak** berarti fitur dan superposition "salah". Kritik ini mengatakan bahwa SAE sebagai alat belum terbukti lebih unggul dari baseline sederhana di banyak tugas, dan bahwa klaim interpretability perlu pembanding acak, intervensi, dan statistik.

**Miskonsepsi.** "Interpretability sudah bisa menjelaskan seluruh model." Anthropic sendiri menulis bahwa pemahaman mekanistik global "has proven difficult". Graf atribusi hanya memuaskan pada sebagian prompt.

### 2.9 Tool dan aset (`s-tool-fitur`) dan 2.10 peta riset (`s-peta-riset`)

Status tool per 24 Des 2026 ada di §5 (tabel). Peta pertanyaan terbuka di bawah disusun riset ini. Kerangkanya mengikuti abstrak Sharkey dkk. 2025 (*Open Problems in Mechanistic Interpretability*, 2501.16496): metode perlu perbaikan konseptual dan praktis, cara menerapkannya pada tujuan tertentu harus ditemukan, dan ada tantangan sosio-teknis. Butir-butir 2026 ditambahkan dari sumber §6.
1. Apa definisi "fitur" yang bisa diuji? Dekomposisi mana yang "benar" bila SAE bergantung pada ukuran kamus (splitting/absorption)?
2. "Dark matter": bagian aktivasi yang tidak terjelaskan (FVU, error node) dan bagaimana menguranginya.
3. Sirkuit attention (QK) dan komputasi yang melintasi banyak token sampel. Anthropic: "most behaviors of interest route through sampling many tokens".
4. Validasi: ground truth, pembanding acak, statistik (dead salmon), kausalitas.
5. Metamodel (NLA, oracle lens): seberapa bisa dipercaya penjelasan dari model lain?
6. Monitoring penalaran yang tidak diverbalisasi saat CoT kurang bisa dipantau. Contoh pernyataan resmi: catatan prioritas menyebut Claude Mythos 5.2 jauh lebih mampu memecahkan soal tanpa memverbalisasi penalarannya, dan OpenAI melaporkan CoT GPT-6 Astra kurang bisa dimonitor daripada GPT-5.6 Sol.
7. Melatih model yang interpretable sejak awal (weight-sparse) vs membedah model padat.
8. Unit analisis: neuron asli vs fitur jarang vs representasi tingkat tinggi (workspace).

## 3. Detail arsitektur & layer

Modul ini tidak memperkenalkan arsitektur LLM baru. Yang dibedah adalah **struktur alat**. Semua angka di bawah dihitung atau dibaca dari konfigurasi resmi.

### 3.1 Toy model of superposition (lab 2D dan 3D)

| nama | operasi | hyperparameter | shape keluaran | parameter |
|---|---|---|---|---|
| data | \(x_i=U[0,1]\) bila \(g_i<p\), selain itu 0 | n = 5 (2D) / 8 atau 6 (3D); p ∈ [0,01; 1] | (B, n) | — |
| turun | \(h=Wx\) | W ∈ ℝ^{m×n}, m = 2 / 3 | (B, m) | mn = 10 / 24 |
| naik + bias | \(z=W^\top h+b\) | bobot dipakai ulang (transpos), b ∈ ℝ^n | (B, n) | n = 5 / 8 |
| ReLU | \(x'=\max(z,0)\) | — | (B, n) | 0 |
| loss | mean\(_{b,i}\,I_i(x_i-x'_i)^2\) | \(I_i=r^i\) (r = 0,9 untuk 2D; 1,0 untuk 3D) | skalar | — |
| **total** | | | | **15** (2D) / **32** (3D, n = 8) |

### 3.2 Sparse autoencoder

| nama | operasi | SAE mini (lab) | SAE publik GPT-2 (aset) | shape | parameter (mini / GPT-2) |
|---|---|---|---|---|---|
| masukan | aktivasi hook | stories260K `resid_pre[3]`, d = 64, dinormalkan × 1,1534 | GPT-2 small `blocks.8.hook_resid_pre`, d = 768, tersentral | (B, d) | — |
| pra-bias | \(x-b_d\) | b_d init = rata-rata data | b_d init median geometris (cfg) | (B, d) | 64 / 768 |
| encoder | \(W_e(\cdot)+b_e\) | k = 256 | k = 24.576 (ekspansi 32) | (B, k) | 16.640 / 18.898.944 |
| aktivasi | TopK-8 (default) atau ReLU + L1 | — | ReLU, L1 koef. 8e-5 (cfg) | (B, k) jarang | 0 |
| decoder | \(W_d f+b_d\), kolom W_d norma 1 | — | — | (B, d) | 16.448 / 18.875.136 |
| **total** | \(2dk+d+k\) | | | | **33.088 / 37.774.080** |

Rincian: encoder = kd + k (mini 16.384 + 256; GPT-2 18.874.368 + 24.576), decoder = dk + d (mini 16.384 + 64; GPT-2 18.874.368 + 768).

Konfigurasi training SAE GPT-2 (dibaca dari `cfg.json` repo, 24 Des 2026): dataset `Skylion007/openwebtext`, `context_size` 128, `total_training_tokens` 300.000.000, `train_batch_size` 4096, `lr` 4e-4, `lr_warm_up_steps` 5000, `dead_feature_window` 5000, `dead_feature_threshold` 1e-8, `d_sae` 24.576, `run_name` "24576-L1-8e-05-LR-0.0004-Tokens-3.000e+08".

### 3.3 Transcoder, CLT, crosscoder: apa dibaca dan apa ditulis

| alat | membaca | merekonstruksi | dipakai untuk |
|---|---|---|---|
| SAE (residual) | residual stream lapis ℓ | residual stream lapis ℓ yang sama | "fitur apa yang ada" |
| Transcoder (PLT) | masukan MLP lapis ℓ | **keluaran** MLP lapis ℓ | sirkuit lewat MLP; bobot antarfitur |
| Cross-layer transcoder (CLT) | residual lapis ℓ | keluaran MLP lapis ℓ, ℓ+1, …, L (decoder terpisah per lapis tujuan) | attribution graph (Ameisen dkk. 2025) |
| Crosscoder | beberapa lapis (atau beberapa model) | beberapa lapis atau model | fitur lintas lapis, model diffing |
| Skip-transcoder | masukan MLP + jalan pintas linear | keluaran MLP | varian di Gemma Scope 2 dan sae-lens (`SkipTranscoder`, `JumpReLUSkipTranscoder`) |

### 3.4 Model pengganti lokal → attribution graph

| simpul | asal | punya tepi masuk? | tepi keluar ke |
|---|---|---|---|
| embedding token | token prompt | tidak | fitur, logit |
| fitur aktif (lapis ℓ, posisi c) | pra-aktivasi CLT > 0 | ya: \(h_t=\sum_s a_s w_{s\to t}\) | fitur di lapis/posisi berikutnya, logit |
| error node | sisa MLP yang tidak dijelaskan CLT | **tidak** | fitur, logit |
| logit keluaran | token yang mencapai 95% massa (maks 10) | ya | — |

Bobot virtual \(w_{s\to t}\) = jumlah semua jalur linear (residual + OV attention dengan pola **beku**) dari decoder fitur s ke encoder fitur t. Pola attention dan penyebut normalisasi diambil dari forward asli, jadi tepinya linear dan terdefinisi.

### 3.5 Jaringan rancangan tangan lab-graf-atribusi

| lapis | simpul | aturan | bobot |
|---|---|---|---|
| L0 token | tok:budi, tok:sari, tok:made, tok:ucok, tok:dewi, tok:agus, tok:suara, tok:adalah | one-hot dari prompt | — |
| L1 fitur hewan | hewan:anjing, hewan:kambing, hewan:ayam, hewan:kucing | ReLU(Σ W_NH · tok:nama) mengikuti tabel dunia Bahasa Mini | W_NH = 1,0 |
| L1 konteks | konteks:katakan-suara, konteks:katakan-hewan | ReLU(W_Q · tok:suara), ReLU(W_Q · tok:adalah) | W_Q = 1,0 |
| L2 "katakan" | katakan:menggonggong/mengembik/berkokok/mengeong; katakan:anjing/kambing/ayam/kucing | ReLU(W_HS · hewan + W_CS · konteks + B_S [+ W_SHORT · tok:nama pemilik, hanya untuk suara]) | W_HS = 1,2; W_CS = 0,8; B_S = −1,0; W_SHORT = 0,3 |
| L3 logit | 4 suara + 4 nama hewan | W_SL · katakan + W_HL · hewan (langsung) | W_SL = 2,0; W_HL = 0,5 |

Tabel dunia dikutip dari FOUNDATION-SPEC §4: budi → anjing, sari → kambing, made → anjing, ucok → ayam, dewi → kucing, agus → ayam. Suara mengikuti leksikon Bahasa Mini: anjing menggonggong, kambing mengembik, ayam berkokok, kucing mengeong. Kata "suara" **bukan** token Bahasa Mini v1. Lab ini simulasi yang terinspirasi dunia itu, bukan model Bahasa Mini terlatih.

### 3.6 Titik hook yang dipakai

| model | hook | arti | shape per token |
|---|---|---|---|
| stories260K (LM.js / numpy) | `resid_pre[l]`, l = 0…5 (`resid_pre[5]` = sesudah blok terakhir, sebelum norm akhir) | residual stream masuk blok l | 64 |
| GPT-2 small (TransformerBridge, mode kompatibilitas) | `blocks.8.hook_resid_pre` | residual masuk blok 8 (= keluaran blok 7), tersentral | 768 |
| GPT-2 small | `blocks.7.mlp.hook_post` | neuron MLP lapis 7 sesudah GELU (pembanding neuron) | 3.072 |

Norma residual stories260K pada prompt uji steering [dijalankan]: lapis 0…5 = 2,02 / 4,17 / 5,84 / 7,69 / 10,79 / 13,47. Norma tumbuh per lapis, jadi α harus dibandingkan dengan norma di lapis yang sama.

## 4. Kode terverifikasi & referensi fungsi

Lingkungan: semua kode yang memakai sae-lens/TransformerLens dijalankan di **venv sekali-pakai** `.work/scratch/riset-M42/venv`, karena keduanya bentrok dengan pin transformers 5.27.1 venv bersama (FACTS). Isi venv itu: Python 3.12, torch 2.16.0+cpu, sae-lens 6.59.1, transformer-lens 4.5.0, transformers 5.23.0. Kode numpy murni (toy model, stories260K, graf atribusi) juga jalan di venv bersama.

### 4.1 Kartu fungsi `sae_lens.SAE.from_pretrained` [introspeksi + dijalankan]

- Versi: **sae-lens 6.59.1** (PyPI 2026-12-22, MIT, Python ≥ 3.10, < 4.0; meminta `transformer-lens<5.0.0,>=3.0.0`, `transformers<6.0.0,>=4.38.1`). Repo pindah ke `decoderesearch/SAELens` (URL lama `jbloomAus/SAELens` dialihkan).
- Dokumentasi yang dicek: https://decoderesearch.github.io/SAELens/ (mengalihkan ke `latest/`). `jbloomaus.github.io/SAELens` kini 404.
- Signature (dari `inspect.signature`):
```text
SAE.from_pretrained(release: str, sae_id: str, device: str = 'cpu', dtype: str = 'float32',
                    force_download: bool = False,
                    converter: PretrainedSaeHuggingfaceLoader | None = None,
                    fold_W_dec_norm: bool = False) -> T_SAE
```

| parameter | tipe | default | arti |
|---|---|---|---|
| `release` | str | — | nama rilis di direktori `pretrained_saes.yaml` (mis. `"gpt2-small-res-jb"`); dipetakan ke repo Hugging Face |
| `sae_id` | str | — | id SAE di dalam rilis (mis. `"blocks.8.hook_resid_pre"`; untuk Gemma Scope `"layer_12/width_16k/canonical"`) |
| `device` | str | `'cpu'` | perangkat tujuan |
| `dtype` | str | `'float32'` | tipe data bobot (string, bukan `torch.dtype`) |
| `force_download` | bool | False | unduh ulang walau ada di cache |
| `converter` | loader atau None | None | pemuat kustom; None = disimpulkan dari rilis |
| `fold_W_dec_norm` | bool | False | panggil `fold_W_dec_norm()` sesudah memuat (tidak didukung semua arsitektur) |

- **Return:** objek SAE (subkelas `SAE`; untuk rilis ini `StandardSAE`) dengan parameter `W_enc` (768, 24576), `b_enc` (24576,), `W_dec` (24576, 768), `b_dec` (768,). Atributnya: `sae.cfg.d_in` = 768, `sae.cfg.d_sae` = 24576, `sae.cfg.metadata.hook_name` = `"blocks.8.hook_resid_pre"`. Metode `encode(x) -> (…, d_sae)`, `decode(f) -> (…, d_in)`, `forward(x) -> (…, d_in)`.
- **Jebakan:**
  - (1) **Return berubah**: di v6 hanya SAE. Tuple `(sae, cfg_dict, sparsity)` kini lewat `SAE.from_pretrained_with_cfg_and_sparsity(...)` dengan parameter yang sama.
  - (2) Waktu impor + muat ±30 detik di mesin kursus (impor sae-lens menarik transformer-lens dan transformers).
  - (3) Unduhan memakai cache Hugging Face. Dengan `HF_HOME` ke cache kursus dan `HF_HUB_OFFLINE=1`, pemuatan berjalan offline [dijalankan].
  - (4) SAE ini dilatih pada aktivasi TransformerLens yang diproses (`fold_ln`, `center_writing_weights`). Masukan dari hidden state Hugging Face mentah harus dikurangi rata-rata per token (lihat 4.4).
  - (5) Direktori rilis memuat 171 entri, antara lain `gpt2-small-res-jb` (13 SAE: `blocks.0–11.hook_resid_pre` + `blocks.11.hook_resid_post`), `gpt2-small-res-jb-feature-splitting` (lebar 768–98.304), `gemma-scope-2-270m-pt-res`, `pythia-70m-deduped-res-sm`, `qwen-scope-3.5-2b-base-w32k-l50`, dan `mwhanna-qwen3-0.6b-transcoders-lowl0`.
  - (6) `expected_var_explained` di direktori bernilai 0,999 untuk semua lapis `gpt2-small-res-jb`. Itu metadata, bukan ukuran nyata; kursus mengukur FVU 0,154 pada korpusnya (4.4).

### 4.2 Toy model of superposition: referensi numpy [dijalankan]

```python
# code/toy_superposition.py (inti) — gradien manual = algoritma yang ditiru lab JavaScript
import numpy as np
def latih_toy(n=5, m=2, p=0.05, r_imp=0.9, steps=2000, B=256, lr=3e-3, wd=0.01, K=4, seed=0):
    rng = np.random.default_rng(seed); imp = r_imp ** np.arange(n)
    W = rng.normal(0, np.sqrt(2 / (n + m)), (K, m, n)); b = np.zeros((K, n))     # K restart sekaligus
    mW, vW, mb, vb = (np.zeros_like(W), np.zeros_like(W), np.zeros_like(b), np.zeros_like(b))
    for t in range(1, steps + 1):
        v, g = rng.random((K, B, n)), rng.random((K, B, n)); x = np.where(g < p, v, 0.0)
        h = np.einsum('kmn,kbn->kbm', W, x); z = np.einsum('kmn,kbm->kbn', W, h) + b[:, None]
        r = np.maximum(z, 0) - x
        gz = 2 * imp * r / (B * n) * (z > 0)                                   # dL/dz, loss = mean_{b,i} I_i r^2
        gW = np.einsum('kbm,kbn->kmn', h, gz) + np.einsum('kbm,kbn->kmn', np.einsum('kmn,kbn->kbm', W, gz), x)
        gb = gz.sum(1)
        for P, G, M, V in ((W, gW, mW, vW), (b, gb, mb, vb)):                 # AdamW persis torch
            P *= 1 - lr * wd; M[:] = .9 * M + .1 * G; V[:] = .999 * V + .001 * G * G
            P -= lr / (1 - .9 ** t) * M / (np.sqrt(V) / np.sqrt(1 - .999 ** t) + 1e-8)
    return W, b
def dimensionalitas(Wk):
    nrm = np.linalg.norm(Wk, axis=0); Wh = Wk / np.maximum(nrm, 1e-12)
    return nrm ** 2 / np.maximum(((Wh.T @ Wk) ** 2).sum(1), 1e-12)
```
Keluaran nyata (konfigurasi di §2.2; 4 restart, dievaluasi pada 20.000 sampel segar):
```text
n5 m2 p0.05: L=0.00136 norms=[1.14, 1.14, 1.13, 1.13, 1.11] D=[0.404, 0.407, 0.403, 0.397, 0.389] | cos berpasangan = [-0.83, -0.82, -0.82, -0.79, -0.79, 0.29, 0.3, 0.31, 0.31, 0.34] | sum D = 2.000
n5 m2 p0.3:  L=0.02009 norms=[1.01, 1.0, 1.01, 1.0, 0.01] D=[0.504, 0.496, 0.504, 0.495, 0.0] | cos = [-1.0, -1.0, ...] | sum D = 2.000
n6 m3 p0.1:  L=0.00168 D=[0.501, 0.501, 0.5, 0.499, 0.5, 0.499] | 3 pasang cos -1.0, sisanya 0
n8 m3 p0.03: L=0.00085 D≈0.363–0.377 | cos: 8×≈-0.79, 4×≈-0.44, 16× antara 0.22 dan 0.29 | sum D = 2.958
```
Gradien manual dicek dengan beda hingga: dW[1,3] numerik −0,01201178 = analitik −0,01201178; db[2] 0,00093495 = 0,00093495 [dijalankan].

### 4.3 SAE minimal: rancangan `project/llm_mini/sae.py` [smoke]

```python
import torch, torch.nn as nn
class SAE(nn.Module):
    """f = act(W_e (x - b_d) + b_e);  x_hat = W_d f + b_d.  W_e: (k, d); W_d: (d, k), kolom norma 1."""
    def __init__(self, d, k, mode="topk", topk=8, l1=1.0, seed=0):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        Wd = torch.randn(d, k, generator=g); Wd = Wd / Wd.norm(dim=0, keepdim=True)
        self.W_d = nn.Parameter(Wd); self.W_e = nn.Parameter(Wd.T.clone())   # inisialisasi terikat
        self.b_e = nn.Parameter(torch.zeros(k)); self.b_d = nn.Parameter(torch.zeros(d))
        self.mode, self.topk, self.l1 = mode, topk, l1
    def encode(self, x):
        pre = (x - self.b_d) @ self.W_e.T + self.b_e
        if self.mode == "topk":
            v, i = pre.topk(self.topk, dim=-1)
            return torch.zeros_like(pre).scatter(-1, i, torch.relu(v))
        return torch.relu(pre)
    def decode(self, f): return f @ self.W_d.T + self.b_d
    def forward(self, x):
        f = self.encode(x); x_hat = self.decode(f)
        rec = (x_hat - x).pow(2).sum(-1).mean()
        l1 = f.abs().sum(-1).mean() if self.mode == "l1" else torch.zeros(())
        return x_hat, f, rec + self.l1 * l1, {"rec": rec.item(), "l0": (f > 0).float().sum(-1).mean().item()}
    @torch.no_grad()
    def normalize_decoder(self): self.W_d.data /= self.W_d.data.norm(dim=0, keepdim=True).clamp_min(1e-8)

@torch.no_grad()
def dead_latents(sae, X, batch=4096):
    fired = torch.zeros(sae.b_e.shape[0], dtype=torch.bool)
    for a in range(0, X.shape[0], batch): fired |= (sae.encode(X[a:a + batch]) > 0).any(0)
    return torch.nonzero(~fired).flatten()
```
Smoke (300 langkah, Adam 1e-3, batch 128, aktivasi nyata stories260K, torch 2.16.0+cpu), keluaran nyata:
```text
awal  FVU eval 0.7273 | mati 0
langkah 1: loss 37.4369 rec 37.4369 L0 8.0
langkah 100: loss 19.8280 rec 19.8280 L0 8.0
langkah 300: loss 11.4260 rec 11.4260 L0 8.0
akhir FVU eval 0.2446 | mati 0 | 0.6 dtk
norma kolom W_d (min, maks): 0.99999982 1.00000012
```
Jebakan: (a) `normalize_decoder()` wajib dipanggil **sesudah** `opt.step()`. (b) TopK dengan `scatter` hanya mengalirkan gradien ke k latent terpilih (sesuai definisi). (c) Mengukur latent mati di batch kecil melebih-lebihkan jumlahnya; ukur pada ribuan token.

### 4.4 Ekstraksi fitur SAE publik → JSON dasbor (`code/ekstrak_fitur_sae.py`) [dijalankan]

Langkah inti (skrip lengkap di `.work/scratch/riset-M42/code/ekstrak_fitur_sae.py`, ±185 detik pada CPU 4 thread):
```python
os.environ["HF_HOME"] = ".../.work/cache/hf"; os.environ["HF_HUB_OFFLINE"] = "1"
from transformers import GPT2LMHeadModel, AutoTokenizer        # 1) korpus: lanjutan GPT-2 dari 48 prompt sendiri
out = hf.generate(ids, do_sample=True, top_k=40, temperature=0.9, max_new_tokens=48,
                  num_return_sequences=3, pad_token_id=tok.eos_token_id)   # torch.manual_seed(1000 + i) per prompt
from transformer_lens.model_bridge import TransformerBridge     # 2) HookedTransformer DIHAPUS di TL 4.0
bridge = TransformerBridge.boot_transformers("gpt2", device="cpu")
bridge.enable_compatibility_mode(disable_warnings=True)          #    fold_ln + center_writing_weights + center_unembed
from sae_lens import SAE
sae = SAE.from_pretrained("gpt2-small-res-jb", "blocks.8.hook_resid_pre", device="cpu")
_, cache = bridge.run_with_cache(torch.tensor([seq]),            # seq diawali <|endoftext|> sebagai BOS
             names_filter=lambda n: n in ("blocks.8.hook_resid_pre", "blocks.7.mlp.hook_post"))
f = sae.encode(x)                                                # 3) per 2048 token; posisi BOS dibuang
logit_effect = sae.W_dec[i] @ bridge.W_U.detach()               # 4) token yang didorong / ditekan
```
Keluaran nyata:
```text
korpus: 144 urutan, 7698 token (tanpa BOS); dibuang: 0
aktivasi (7698, 768) rata-rata mean_d(x) (0 bila tersentral): 3.75e-08
L0 rata-rata 64.4 (median 64); FVU 0.1543; latent hidup (>=1 aktif) 21734/24576; >=3 aktif 17278
W_out7 (3072, 768)
selesai: 75 unit; 195 KB
```
Jebakan yang ditemukan: (1) `transformer_lens.HookedTransformer` → `ImportError: 'HookedTransformer' was removed in TransformerLens 4.0. Use TransformerBridge.boot_transformers(name), then enable_compatibility_mode() …`; bahkan `hasattr(transformer_lens, "HookedTransformer")` memicu ImportError. (2) `bridge.W_U` membawa `requires_grad`, jadi wajib `.detach()` sebelum `.numpy()`. (3) Bobot keluaran neuron lapis 7 tersedia sebagai `bridge.W_out[7]` (3072, 768). (4) Generasi 144 lanjutan memakan ±130 detik (porsi terbesar). Skrip menyimpan `korpus_gpt2.json` sebagai cache agar run berikutnya cepat. (5) Pemilihan latent "bersih" menyortir (konsentrasi, indeks), sehingga seri condong ke indeks besar (24xxx). Builder sebaiknya memecah seri secara acak.

### 4.5 Steering pada model 260K (`code/steering_cpu.py`) [dijalankan]

```python
# s260k.py: forward numpy semantik llama2.c run.c (RMSNorm eps 1e-5, RoPE pasangan bertetangga, GQA 8/4, SwiGLU)
def forward(ids, steer=None, capture=False):
    T = len(ids); x = W["emb"][ids].astype(np.float32).copy(); res = []
    for l in range(L + 1):
        if steer is not None and steer[0] == l:                 # steer = (lapis, v, alpha, posisi_mulai)
            st = steer[3] if len(steer) > 3 else 0
            x[st:] = x[st:] + np.float32(steer[2]) * steer[1].astype(np.float32)
        if capture: res.append(x.copy())                       # res[l] = resid_pre[l]
        if l == L: break
        x = blok(l, x)                                          # attention + FFN seperti run.c
    logits = rms(x, W["rms_final"]) @ W["wcls"].T
    return (logits, res) if capture else logits
A = ["Lily was very happy.", "Tom smiled and laughed.", "The girl was so happy and she smiled.",
     "They laughed and played all day.", "Ben felt happy and excited."]
B = ["Lily was very sad.", "Tom cried and cried.", "The girl was so sad and she cried.",
     "They were sad and cried all day.", "Ben felt sad and scared."]
def mean_resid(texts, l):                                       # rata-rata posisi tanpa BOS, lalu rata-rata kalimat
    return np.mean([forward(encode(t), capture=True)[1][l][1:].mean(0) for t in texts], 0)
v = mean_resid(A, 3) - mean_resid(B, 3)                          # ||v|| = 1.2246
```
Keluaran nyata (lapis 3, prompt "Once upon a time, there was a girl named Lily. One day,", greedy 50 token, steering mulai posisi 18):
```text
L3 a= -6 (|a v|/|x| = 0.96) happy=0 sad=0 | ' she would caadddddddddddddddddd…'
L3 a= -2 (|a v|/|x| = 0.32) happy=0 sad=0 | ' she went to the park with her mommy. They saw a big broken toy car. …'
L3 a=  0 (|a v|/|x| = 0.00) happy=0 sad=0 | " she went to the park with her mommy. They saw a big, red ball. Lily wanted to play with it, …"
L3 a=  1 (|a v|/|x| = 0.16) happy=1 sad=0 | ' she went to the park with her mom. She saw a big, red ball. She was very happy and wanted to play with it.…'
L3 a=  2 (|a v|/|x| = 0.32) happy=2 sad=0 | ' she went to the park with her mom. She saw a big tree with a big tree. She was very happy. …'
L3 a=  6 (|a v|/|x| = 0.96) happy=0 sad=0 | ' she was deteraited her neighter. She was inceeritenthering and …'
```

### 4.6 Graf atribusi mini (`graf_atribusi.py`) [dijalankan]

Kode lengkap (±60 baris) di scratch. Keluaran inti:
```text
P1 suara hewan budi | argmax: menggonggong | p top: menggonggong 0.7241, anjing 0.0802, mengembik 0.0326 | logit 3.1, 0.9
P1 + ablasi hewan:anjing | menggonggong 0.1486, anjing 0.1216 | logit 0.2, 0.0
P1 + tukar anjing->kucing | mengeong 0.5839, kucing 0.1179 | logit 2.5, 0.9
P1 + ablasi konteks:katakan-suara | menggonggong 0.3463, anjing 0.1901 | logit 1.5, 0.9
P2 hewan budi adalah | anjing 0.5375, menggonggong 0.1977 | logit 2.5, 1.5
P3 suara hewan dewi | mengeong 0.7241 ;  P4 suara hewan ucok | berkokok 0.7241
```

## 5. Angka penting & praktik industri

### 5.1 Skala SAE di literatur (dinyatakan penulis)

| karya | model | hook | ukuran kamus | data | angka kunci |
|---|---|---|---|---|---|
| Bricken dkk., 4 Okt 2023 | transformer 1 lapis, MLP 512 neuron | aktivasi MLP | 512 (1×) … 131.072 (256×) | 8 miliar titik data | A/1 = 4.096 fitur: 168 mati, 292 ultralow; 79% pengurangan loss MLP dipulihkan |
| Cunningham dkk., Sep 2023 (2309.08600) | Pythia-70M dan Pythia-410M | residual stream | — | — | fitur lebih monosemantik daripada metode alternatif (skor otomatis); sirkuit IOI lebih halus |
| Templeton dkk., 21 Mei 2024 | Claude 3 Sonnet (tertutup) | residual "middle layer" | 1.048.576 / 4.194.304 / 33.554.432 | — | L0 < 300; ≥ 65% varians; mati ≈ 2% / 35% / 65% |
| Gao dkk., 6 Jun 2024 (2406.04093) | GPT-4 (tertutup); juga autoencoder GPT-2 small | — | 16 juta latent (GPT-4) | 40 miliar token | TopK; hukum skala bersih; sedikit latent mati; kode + SAE untuk model terbuka dirilis |
| Lieberum dkk., 9 Agu 2024 (2408.05147) Gemma Scope | Gemma 2 2B dan 9B (semua lapis dan sublapis); sebagian 27B | res, att, mlp | 16k … 1M (direktori sae-lens) | — | JumpReLU |
| GDM, 19 Des 2025, Gemma Scope 2 | semua Gemma 3 (270M–27B), PT dan IT | SAE + transcoder setiap lapis, skip-transcoder, CLT | — | ±110 PB data disimpan; > 1 triliun parameter dilatih | "largest ever open-source release of interpretability tools by an AI lab" (klaim GDM) |
| Deng dkk., 12 Mei 2026 (2605.11887) Qwen-Scope | 7 varian Qwen3/Qwen3.5 (dense dan MoE) | residual | mis. 32k, 64k, 80k, 128k (nama rilis sae-lens) | — | 14 kelompok SAE; dipakai untuk steering, analisis evaluasi, data, post-training |
| jbloom (Joseph Bloom) GPT-2 res-jb (aset kursus) | GPT-2 small | `hook_resid_pre` lapis 0–11 + `resid_post` 11 | 24.576 | 300 juta token OpenWebText | L1 8e-5; diukur kursus: L0 64,4, FVU 0,154 (7.698 token) |

**Tidak dipublikasikan:** `d_model`, jumlah lapis, dan jumlah parameter Claude 3 Sonnet dan Claude 3.5 Haiku. Karena itu parameter SAE mereka tidak bisa dihitung, dan halaman tidak boleh menebaknya.

### 5.2 Attribution graph (Ameisen dkk. dan Lindsey dkk., 27 Mar 2025)

- CLT: 300K–10M fitur (model 18 lapis "18L") dan 300K–30M fitur (Claude 3.5 Haiku).
- CLT 18L terbesar menyamai token teratas model asli pada 50% prompt bergaya pretraining.
- Pemangkasan: simpul berkurang ≈ 10×, perilaku yang dijelaskan berkurang ≈ 20%. Graf terpangkas tetap memuat "hundreds of nodes and tens of thousands of edges".
- Graf memuaskan untuk "about a quarter of the prompts we've tried".

### 5.3 Steering dan introspeksi

- CAA: ditambahkan di **semua posisi sesudah prompt pengguna**. ActAdd: **satu pasang** prompt cukup.
- Golden Gate (Templeton 2024): clamp **10×** aktivasi maksimum.
- Introspeksi (Lindsey 2025): lapis paling efektif ≈ 2/3 kedalaman; uji 50 konsep memakai kekuatan 2; ±20% berhasil (Opus 4.1 dan 4); 0/100 false positive pada model produksi; vektor acak 9/100 pada norma setara kekuatan 8.
- Aturan praktis (dari lab kursus, bukan sumber): ukur α relatif terhadap norma residual di lapis itu. Penambahan ≳ 50% norma residual biasanya mulai merusak kefasihan model kecil.

### 5.4 Status tool per 24 Des 2026 (GitHub API / PyPI, dicek hari ini)

| tool | versi / status | lisensi | catatan |
|---|---|---|---|
| SAELens (`sae-lens`) | 6.59.1 (2026-12-22) | MIT | repo `decoderesearch/SAELens`; 171 rilis SAE di direktori; kelas Standard, TopK, BatchTopK, Matryoshka, JumpReLU, Gated, Transcoder, SkipTranscoder, MatchingPursuit, Temporal |
| TransformerLens (`transformer-lens`) | 4.5.0 (PyPI 2026-12-06) | MIT | `HookedTransformer` dihapus sejak 4.0 → `TransformerBridge`; meminta `transformers<5.24,>=5.9.0` (bentrok dengan venv kursus) |
| Neuronpedia | v2.27.14 (2026-12-24 01:59 UTC) | Apache-2.0 | dasbor fitur, steering, viewer attribution graph; butuh internet; R00 mencatat v2.27.11 sehari sebelumnya, jadi rilisnya hampir harian |
| circuit-tracer | v0.5.5 (2026-11-25) | MIT | repo kini `decoderesearch/circuit-tracer`; Gemma-2-2B, Llama-3.2-1B, Qwen3, GPT-OSS-20B, Gemma 3 PLT |
| interp-engine (Decode Research) | v1.20.4 (2026-12-22) | Apache-2.0 | mesin di balik Neuronpedia |
| attribution-graphs-frontend (Anthropic) | **diarsipkan**, push terakhir 2025-03-27 | MIT (GitHub API) | snapshot viewer paper Biology |
| nnsight | 0.8.4 (PyPI 2026-11-23) | MIT (PyPI) | alternatif hook untuk model HF apa pun; menurut README circuit-tracer, backend ini wajib untuk PLT Gemma 3 |
| Gemma Scope 2 | rilis 2025-12-19 | CC-BY-4.0 (HF API `google/gemma-scope-2-270m-pt`) | model Gemma 3 sendiri memakai Gemma Terms; jangan kirim irisan bobot model |
| Qwen-Scope | rilis 2026 (arXiv 12 Mei 2026) | pramuka S4: `other: qwen` (kustom; belum dicek ulang) | jangan dikirim tanpa telaah lisensi |
| SAE GPT-2 `jbloom/GPT2-Small-SAEs-Reformatted` | lastModified 2024-08-02 | MIT (HF API) | dasar aset `sae-fitur-publik` |

### 5.5 Praktik industri yang bisa dikutip (dinyatakan resmi)

- Anthropic: metode white-box (NLA, oracle lens) "currently employed in our production monitoring pipelines". Hasilnya muncul di system card, tetapi metode ini "not yet reliable enough to serve as a primary line of defense" (3 Des 2026).
- Anthropic: NLA dipakai dalam audit pra-rilis Claude Opus 4.6 dan menemukan "unverbalized evaluation awareness" (7 Mei 2026).
- GDM: fokus "pragmatic interpretability" dengan "North Star" dan proxy task. Contoh proxy task yang mereka sebut: menafsirkan tujuan tersembunyi sebuah model organism, menghentikan emergent misalignment tanpa mengubah data latih, dan memprediksi perubahan prompt yang menghentikan perilaku tak diinginkan. Contoh pembuka tulisan itu adalah steering melawan evaluation awareness (1 Des 2025).
- Alibaba/Qwen: SAE sebagai antarmuka pengembangan, misalnya mengurangi code-switching dan repetisi lewat sinyal SAE di SFT/RL (klaim vendor, Mei 2026).
- Aturan praktis untuk pembaca: mulai dari metode paling sederhana (prompting, probing, selisih rata-rata) sebelum SAE. Ini sejalan dengan "method minimalism" GDM dan hasil AxBench.

## 6. Perkembangan terbaru 2025–2026

| tanggal | rilis / riset | sumber primer | mengapa penting |
|---|---|---|---|
| 27 Jan 2025 | Sharkey dkk., *Open Problems in Mechanistic Interpretability* | arXiv 2501.16496 | peta masalah yang ditulis banyak peneliti lintas lembaga |
| 28 Jan 2025 | AxBench | arXiv 2501.17148 | prompting > semua steering; SAE tidak kompetitif |
| 29 Jan 2025 | Auto-interp tidak membedakan transformer terlatih vs acak | arXiv 2501.17727 | pembanding acak wajib |
| 23 Feb 2025 | SAE untuk sparse probing | arXiv 2502.16681 | SAE tidak konsisten mengalahkan baseline |
| 26 Mar 2025 | GDM menurunkan prioritas riset SAE | alignmentforum.org/posts/4uXCAJNuPKtKBsi28 | kalah dari linear probe pada deteksi niat berbahaya OOD |
| 27 Mar 2025 | Circuit tracing + *On the Biology of a Large Language Model* | transformer-circuits.pub/2025/attribution-graphs/ | attribution graph pada Claude 3.5 Haiku |
| 29 Mei 2025 | circuit-tracer dibuka | anthropic.com/research/open-source-circuit-tracing | reproduksi pada model terbuka + Neuronpedia |
| 29 Jul 2025 | Persona vectors | arXiv 2507.21509 | memantau dan mencegah pergeseran sifat |
| 29 Okt 2025 | Emergent introspective awareness | transformer-circuits.pub/2025/introspection/ | concept injection, ±20% |
| 17 Nov 2025 | Weight-sparse transformers (OpenAI) | arXiv 2511.13653 | alternatif: latih model yang terbaca |
| 1 Des 2025 | GDM "A Pragmatic Vision for Interpretability" | alignmentforum.org/posts/StENzDcD3kpfGJssR | pivot dari reverse-engineering ambisius |
| 19 Des 2025 | Gemma Scope 2 | deepmind.google/blog/gemma-scope-2-… | SAE + transcoder untuk semua Gemma 3, CC-BY-4.0 |
| 21 Des 2025 | *The Dead Salmons of AI Interpretability* | arXiv 2512.18792 | interpretability sebagai inferensi statistik |
| 19 Jan 2026 | The assistant axis | anthropic.com/research/assistant-axis; arXiv 2601.10387 (v1 15 Jan 2026) | ruang persona, drift, pertahanan jailbreak persona |
| 30 Jan 2026 | Sirkuit LM jarang di basis neuron | arXiv 2601.22594 | neuron sejarang SAE |
| 15 Feb 2026 | Sanity checks SAE vs pembanding acak | arXiv 2602.14111 (v2 2 Nov 2026; poster NeurIPS 2026 menurut pencarian) | baseline acak menyamai SAE |
| 18 Feb 2026 | Causality is key | arXiv 2602.16698 | tangga kausal Pearl untuk klaim interpretability |
| 2 Apr 2026 | Emotion concepts in an LLM (Sofroniew dkk.) | transformer-circuits.pub/2026/emotions/ | representasi emosi; dikritik di arXiv 2604.13466 (9 Apr 2026) |
| 7 Mei 2026 | Natural Language Autoencoders | transformer-circuits.pub/2026/nla/ | aktivasi → teks; audit Opus 4.6; confabulation diakui |
| 12 Mei 2026 | Qwen-Scope | arXiv 2605.11887 | SAE resmi vendor untuk Qwen3/3.5 |
| 6 Jul 2026 | Verbalizable representations form a global workspace | transformer-circuits.pub/2026/workspace/ | dasar metode "mind-reading" baru |
| 25 Nov 2026 | circuit-tracer v0.5.5 | GitHub | dukungan Gemma 3 PLT, Qwen3, GPT-OSS |
| 3 Des 2026 | Anthropic interpretability priorities update | transformer-circuits.pub/2026/priorities-update/ | fokus monitoring white-box, root-cause, komponen asli; menjauh dari model pengganti jarang |
| 22–24 Des 2026 | SAELens 6.59.1, interp-engine 1.20.4, Neuronpedia 2.27.14 | GitHub/PyPI | status tool pada hari riset |

## 7. Spesifikasi lab interaktif

Semua lab berjalan dari `file://`. Lab `training live` melatih model mainan di browser pembaca dengan aritmetika float64 JavaScript dan gradien manual (rumus di §2 dan §4, dicek dengan beda hingga). RNG memakai mulberry32 kursus (`IMG.rng` / `project/llm_mini/rng.py`). Bila `NN` belum punya gradien tambahan untuk L1 (FOUNDATION-SPEC §3.2, prioritas 2), kedua lab training cukup ditulis dengan loop JS biasa karena modelnya hanya puluhan sampai puluhan ribu parameter. Jalan mundurnya: **rekaman run** dari skrip Python di §4, diberi label "rekaman".

### 7.1 `lab-toy-superposition` — Toy Model of Superposition (2D, training live)

**Tujuan / yang harus disadari:** saat fitur jarang, model menjejalkan lebih banyak fitur daripada dimensi, dengan harga interferensi. Dengan fitur padat, hasilnya seperti PCA: hanya fitur terpenting yang disimpan.

**Data (sintetis, dihitung di browser):** n = 5 fitur, m = 2 dimensi. Per sampel per fitur ambil tepat **dua** `rng.uniform()` berurutan: `v`, lalu `g`; \(x_i = v\) bila \(g<p\), selain itu 0. Kepentingan \(I_i = r^i\) (i = 0…4).

**Algoritma (pseudo-code persis):**
```text
init: sigma = sqrt(2/(n+m)); W[k][j] = sigma * rng.normal()  (urutan baris k = 0..m-1, kolom j = 0..n-1); b = 0
untuk t = 1..steps:
  batch X (B × n) seperti di atas; gW = 0; gb = 0; loss = 0
  untuk tiap x:
    h_k = Σ_j W[k][j] x_j ; z_i = Σ_k W[k][i] h_k + b_i ; y_i = max(z_i, 0)
    d_i = y_i − x_i ; loss += I_i d_i² / (B n)
    gz_i = (z_i > 0) ? 2 I_i d_i / (B n) : 0
    gh_k = Σ_i W[k][i] gz_i
    gW[k][j] += h_k gz_j + gh_k x_j ;  gb_i += gz_i
  AdamW (torch): p *= (1 − lr·wd); m = .9m + .1g; v = .999v + .001g²; p −= (lr/(1−.9^t)) · m / (sqrt(v)/sqrt(1−.999^t) + 1e-8)
ulangi untuk K restart (seed berbeda); tampilkan restart dengan loss evaluasi terkecil (20.000 sampel segar)
```
**Kontrol:**
- kepadatan p (= 1 − S, slider log, 1 → 0,01, default **0,05**);
- dasar kepentingan r (0,5–1,0, default **0,9**);
- langkah (500–4.000, default **2.000**), batch **256**, lr **0,003**, wd 0,01, restart K (1–8, default **4**);
- tombol "Latih", "Sapu kepadatan" (6 panel kecil: 1; 0,5; 0,3; 0,2; 0,1; 0,05, meniru figur paper), dan "Tampilkan model linear" (sama tanpa ReLU).

**Anggaran waktu (deliverable "konvergen ≤ 20 detik"):** satu langkah = B × ±100 operasi per restart, jadi 2.000 langkah × 256 × 4 restart ≈ 2·10⁸ operasi. Aturan praktis: perkiraannya < 2 detik di JavaScript dan < 10 detik untuk sapuan 6 panel. Versi numpy tervektorisasi butuh ±3 detik per konfigurasi di mesin kursus [dijalankan]. Jalankan loop per 50 langkah dengan `NN.tick()` agar kurva bisa digambar langsung. Konvergensi praktis sudah tercapai di langkah 1.000–1.500 untuk semua konfigurasi §2.2 (loss di checkpoint 1.000/2.000/4.000 hampir identik).

**Visual:**
- bidang 2D dengan 5 panah \(W_i\) dari titik asal, warna menurut kepentingan (gelap = penting); lingkaran satuan putus-putus;
- panel kanan: heatmap \(W^\top W\) (5 × 5; diagonal = ‖W_i‖², luar diagonal = interferensi) dan batang bias b;
- di bawahnya: batang dimensionalitas \(D_i\) dengan garis acuan 1, ½, ⅖, serta kurva loss;
- hover panah → nilai ‖W_i‖, D_i, dan kosinus terhadap tetangga.

**Vektor uji (dihitung Python):**
1. *Paritas langkah demi langkah* (seed mulberry32 42, n = 5, m = 2, p = 0,1, r = 0,9, B = 4, lr 0,003, wd 0,01):
   - W awal = [[−0,51109, 0,172154, −0,145939, −0,264414, −0,984391], [−0,166026, −0,609827, −0,607873, −0,282994, 0,049726]];
   - loss langkah 1/2/3 = 0,0216143246 / 0,0213966721 / 0,0005280826; gW[0][0] langkah 1 = 0,0059801709; gb[0] langkah 1 = −0,0271565888;
   - W sesudah 3 langkah = [[−0,51579814, 0,16666472, −0,13929508, −0,25752002, −0,97755432], [−0,17073388, −0,61338106, −0,60719294, −0,27518519, 0,05747857]]; b = [0,00430317, 0,00281699, −0,00095701, −0,00817318, −0,00783313].
   - Toleransi 1e-9 bila urutan loop sama persis; data lengkap di sidecar `paritas_toy`.
2. p = 1, r = 0,9 (2.000+ langkah, 4 restart): tepat 2 fitur dengan ‖W_i‖ > 0,5, yaitu fitur 0 dan 1, dengan D ≈ 1 dan saling tegak lurus (|cos| < 0,05); fitur tak terwakili punya b ≈ 0,47–0,5.
3. p = 0,3: 4 fitur terwakili sebagai 2 pasang antipodal (cos ≈ −1,00), antarpasangan |cos| < 0,06, D ≈ 0,5; loss evaluasi ≈ 0,0201.
4. p = 0,05: 5 fitur; kosinus berpasangan terurut ≈ [−0,83, −0,82, −0,82, −0,79, −0,79, 0,29, 0,30, 0,31, 0,31, 0,34] (pentagon: cos 72° = 0,309, cos 144° = −0,809); D ≈ 0,39–0,41; b ≈ −0,24 ± 0,03; loss ≈ 0,00136 ± 10%.
5. Hitungan tangan (panel "2 fitur, 1 dimensi"): p = 0,5 → loss abaikan 0,10417, antipodal 0,08333; p = 0,6 → 0,11000 vs 0,12000; ambang \(p^*=4I_2/(2+5I_2)\): I₂ = 1 → 0,5714; I₂ = 0,5 → 0,4444; I₂ = 0,1 → 0,16.

**Kasus tepi:** restart bisa terjebak di solusi lokal (paper sendiri mengakuinya), jadi selalu ambil loss terkecil. Pada p sangat kecil (< 0,02), gradien jarang dan konvergensi butuh lebih banyak langkah. Pada r = 1 dan p = 1, solusi tidak unik (rotasi bebas). Model linear selalu menghasilkan ≤ 2 fitur tegak lurus, berapa pun p-nya.

### 7.2 `lab-fitur-3d` — Fitur sebagai Arah di Ruang 3D (3D, training live)

**Tujuan / yang harus disadari:** "fitur" adalah **arah**, bukan sumbu. Fitur membentuk susunan geometris teratur seiring kejarangan naik. Neuron (sumbu koordinat) hanyalah bayangan beberapa arah sekaligus.

**Data dan algoritma:** sama dengan 7.1, dengan m = 3 dan kepentingan seragam (r = 1). Preset n = **8** (default) atau n = 6.

**Kontrol:**
- p (slider log 1 → 0,03, default 0,1); n ∈ {6, 8}; langkah default 2.000; restart 4;
- tombol "Putar acak": mengalikan W dengan matriks rotasi acak. Loss tidak berubah (dihitung ulang dan ditampilkan) dan bayangan di sumbu berubah;
- toggle "Tampilkan sumbu-neuron".

**Visual (V3):**
- `v.arrows` untuk n panah dari titik asal plus bola satuan transparan;
- garis antara pasangan tetangga terdekat (cos > 0,15) membentuk kerangka polyhedron; pasangan antipodal (cos < −0,95) diberi garis putus-putus melewati titik asal;
- toggle sumbu menampilkan 3 sumbu koordinat dan "bayangan" tiap fitur pada sumbu terpilih sebagai batang \(W_{k,i}\). Satu sumbu selalu menerima bayangan dari banyak fitur, artinya polisemantik;
- label otomatis: "oktahedron (3 pasang antipodal)", "antiprisma persegi", "campuran/PCA". Aturannya di bawah.

**Klasifikasi geometri (algoritma label):**
- hitung r = #fitur dengan ‖W_i‖ > 0,5, a = #pasangan cos < −0,95;
- r ≤ 3 dan a = 0 → "basis/PCA";
- a = r/2 dan r ≥ 4 → "pasangan antipodal" (r = 6: oktahedron; r = 4 di 2D: dua digon);
- r = 8, a = 0, dan kosinus mengelompok di ≈ {0,28; 0,22; −0,43; −0,79} → "antiprisma persegi";
- selain itu "tak beraturan".

**Vektor uji (Python, 2.000–3.000 langkah, 4 restart):**
1. n = 8, p = 1 → 3–5 fitur terwakili, tak beraturan (loss ≈ 0,052).
2. n = 8, p = 0,3 → 6 fitur = 3 pasang antipodal (D = 0,5) + 2 fitur ≈ 0 dengan b ≈ 0,15; loss ≈ 0,0299.
3. n = 8, p = 0,1 → 8 fitur; kosinus 8× ≈ −0,79, 4× ≈ −0,42, 16× di 0,19–0,31; D ≈ 0,36–0,38; jumlah D ≈ 2,98; b ≈ −0,21; loss ≈ 0,0061.
4. n = 6, p = 0,1 → oktahedron: 3 pasang cos −1,0, sisanya |cos| < 0,02; D = 0,50; loss ≈ 0,00168.
5. Invariansi rotasi: untuk W apa pun dan rotasi R (3 × 3 ortogonal), \(L(RW,b)=L(W,b)\) persis (uji numerik selisih < 1e-12 pada batch tetap).

**Kasus tepi:** n = 4 di 3D tidak membentuk tetrahedron dalam pengaturan ini, melainkan [1; 1; 0,5; 0,5] (dua sumbu + satu pasang antipodal). Tampilkan sebagai catatan jujur bahwa tidak semua n memberi polyhedron cantik. Kamera harus bisa diputar, dan label tidak boleh bergantung pada orientasi.

### 7.3 `lab-penjelajah-fitur` — Penjelajah Fitur SAE (2D, aset nyata)

**Tujuan / yang harus disadari:** banyak fitur jauh lebih bersih daripada neuron, tetapi tidak semuanya, dan label adalah tafsiran.

**Data:** aset `sae-fitur-publik` dari sidecar `fitur_gpt2_res8` (dibuat ulang builder dengan `code/ekstrak_fitur_sae.py`).
- Isi: 65 latent SAE GPT-2 lapis 8 dan 10 neuron MLP lapis 7. Tiap unit memuat `jenis`, `id`, `kelompok` (acak/bersih/padat/neuron), `frek`, `n_aktif`, `maks`, `hist` (12 bin), `contoh` (≤ 12 potongan: `tokens`, `pos`, `act`, `acts` per token), `logit_naik` dan `logit_turun` (8 token + nilai), dan `neuronpedia` (URL latent dengan indeks sama).
- Metadata: `korpus_token` 7.698, `L0_rata2` 64,4, `FVU` 0,1543, 48 prompt.
- Ukuran 195 KB JSON. Sebagai skrip aset ± 200–270 KB, di bawah anggaran 1,5 MB.

**Alur interaksi:**
1. Kartu acak ditampilkan tanpa label. Pembaca melihat contoh (token diwarnai menurut `acts / maks`), histogram, dan logit.
2. Pembaca mengetik tebakan label atau memilih "tidak bisa ditafsirkan".
3. Tombol "Bandingkan" membuka label tafsiran kursus (ditulis builder dari contoh, ditandai "tafsiran manusia") **dan** tautan Neuronpedia (butuh internet; label otomatis di sana juga tafsiran).
4. Filter kelompok dan toggle "neuron vs latent" menampilkan dua kartu berdampingan.

**Algoritma pemilihan (sudah dijalankan; ulangi bila korpus diperbesar):**
- latent hidup = aktif ≥ 3 kali (17.278 dari 24.576);
- 45 acak (`default_rng(42)`);
- 15 "bersih" = konsentrasi token tertinggi di 10 contoh teratas, minimal 8 aktivasi, token dominan berbeda-beda; pecah seri secara acak (lihat §4.4);
- 5 "padat" = frekuensi tertinggi;
- 10 neuron acak dari 3.072.

**Kontrol:** filter kelompok; urutkan (frekuensi, maks); kotak tebakan; tombol bandingkan; slider ambang pewarnaan.

**Visual:** pita token berwarna (`Plot.tokens`), histogram kecil, dua kolom logit (hijau naik, merah turun), lencana frekuensi.

**Vektor uji (dari keluaran nyata, harus muncul identik bila builder memakai korpus cache yang sama):**
1. Latent 10763 (acak): 7 aktivasi, maks ≈ 37,3, semua contoh teratas pada token `title` sesudah `<` (tag HTML `<title>`).
2. Latent 21136 (acak): maks ≈ 22,2 pada " football" sesudah "My favorite"; logit naik " balls", " ball", " club", " clubs".
3. Latent 2180 (acak): durasi (" days" sesudah "2 business", " minutes", " year", " weeks"); logit naik " elapsed", " longer".
4. Latent 13635 (acak): 5 aktivasi pada "aran" di "Lebaran". Contoh bagus fitur token tunggal pada kata Indonesia; logitnya sufiks nama ("erous", "owski", "iewicz") tidak bermakna.
5. Neuron 2755 (lapis 7): aktif (> 0) pada 64,1% token, contoh campuran; neuron 2549: " WHERE" (SQL) dan "where". Pembanding: latent 'padat' 16021 aktif 29,05% token, juga campuran.
6. Statistik global: L0 rata-rata 64,4 (median 64), FVU 0,1543, 21.734 latent aktif ≥ 1 kali.

**Kasus tepi:**
- latent dengan 3–5 contoh (bukti lemah; beri lencana "bukti tipis");
- token spasi atau baris baru (tampilkan simbol ⏎ dan ␣);
- neuron GELU bisa bernilai negatif kecil, jadi frekuensi "> 0" melebih-lebihkan;
- tautan Neuronpedia mati saat offline (tampilkan pesan, jangan error).

### 7.4 `lab-sae-mini` — Melatih SAE Mini (2D, training live, aset nyata)

**Tujuan / yang harus disadari:** trade-off rekonstruksi vs kejarangan, munculnya latent mati, dan bahwa pada model 260K fitur yang didapat kebanyakan fitur token/subkata. Itu ditulis jujur.

**Data (aset nyata):**
- aktivasi `resid_pre[3]` model `stories260k` via `LM.load(...).run(ids, {capture: ['resid_pre[3]']})` pada cerita korpus260k. Aset `korpus260k` milik M01 perlu masuk daftar aset M42 (lihat §15);
- cerita 0–199 untuk latih (39.989 token tanpa BOS), 200–239 untuk evaluasi (7.859 token);
- dinormalkan: skala = √64 / rata-rata ‖x‖ latih (rata-rata ‖x‖ = 6,9360 → skala 1,15340);
- bila `LM` belum siap: rekaman run Python (§2.3 tabel) berlabel "rekaman".

**Algoritma:** persis §2.3 dan §4.3.
- d = 64, k = 256 (pilihan 1.024 dan 2.048), mode TopK k = 8 (default) atau ReLU + λ L1;
- inisialisasi: kolom W_d acak `rng.normal()` lalu dinormalkan, \(W_e = W_d^\top\), b_e = 0, b_d = rata-rata data;
- batch 128 diambil acak, Adam (β 0,9/0,999, ε 1e-8, lr 1e-3); kolom W_d dinormalkan ulang tiap langkah;
- evaluasi tiap 250 langkah: MSE, FVU, L0, fraksi latent mati (tidak pernah aktif di 7.859 token evaluasi).

**Kontrol:** mode (TopK/L1), k (1–32, default 8), λ (0,1–10, default 1), ukuran kamus (256/1.024/2.048), langkah (250–1.500), tombol "Latih", "Sisipkan ke model" (hitung CE dengan `opts.patch`), dan preset "Buat latent mati" (TopK, kamus 2.048, k = 4, 750 langkah).

**Visual:**
- tiga grafik garis (FVU, L0, % latent mati) per langkah;
- kurva Pareto FVU vs L0 untuk run-run yang pernah dicoba (titik per run);
- daftar 10 latent: token pengaktif teratas + konteks (`Plot.tokens`);
- panel CE: bersih vs sisip vs ablasi.

**Vektor uji:**
1. *Paritas gradien* (seed mulberry32 7, d = 4, k = 6, B = 3, λ = 0,5; data, W_d, dan urutan pengambilan di sidecar `paritas_sae`): loss = 3,1508497132 (rec 2,4235190458 + L1 0,7273306674); L0 = 2,6667; gbe = [0,34770022, 0,35596944, 0,49809312, −0,42322697, 0,35212626, 0,72645873]; gbd = [0,0093051, −0,57318888, 0,29974811, −0,37094771]. Beda hingga cocok (mis. ∂L/∂W_e[1][0] = −0,4494562).
2. *Paritas aktivasi* (cerita 0 korpus260k, ids awal [1, 385, 328, 432, 383, 286, 261, 268]): `resid_pre[3]` posisi 1 (" One") norma 9,08787, empat dimensi pertama [−0,56003, −0,24912, 0,08818, −2,60386]; posisi 2 (" day") norma 7,77756; rata-rata norma cerita 0 = 6,98699.
3. *Hasil run (rekaman Python, seed numpy 0):* TopK-8: FVU 0,714 (langkah 1) → 0,140 (1.500), L0 8, mati 0%. L1 λ = 1: FVU 0,151, L0 31,0. L1 λ = 3: FVU 0,391, L0 8,8. Run JS dengan RNG berbeda harus berada dalam ±20% dari angka ini.
4. *Latent mati:* TopK kamus 2.048, k = 4: mati 5,8% (langkah 250) → 12,1% (750) → 24,1% (1.500), FVU 0,109 di 1.500.
5. *Loss dipulihkan (TopK-8, 20 cerita evaluasi):* CE bersih 1,2775; sisip SAE 1,6752; ablasi rata-rata 5,8468; ablasi nol 10,4483 → dipulihkan 95,7% (vs nol) dan 91,3% (vs rata-rata).
6. *Fitur yang didapat (jujur):* 10 latent contoh = token " a"/"A", "my" (di "Amy"), " p", akhiran "ce"/"or" ("dance"), "n" (sesudah " a" → "an"), " the", "j", "i", "t", " k". Hampir semuanya identitas token/subkata.

**Kasus tepi:**
- λ terlalu besar (≥ 6) membuat L0 runtuh ke ≈ 0,6–2,5 dan FVU > 1, artinya lebih buruk daripada memprediksi rata-rata. Tampilkan peringatan;
- tanpa normalisasi decoder, L1 "dicurangi" (norma W_d membesar);
- latent mati dihitung pada set evaluasi penuh, bukan batch.

### 7.5 `lab-steering` — Menyetir Model dengan Sebuah Vektor (2D, aset nyata)

**Tujuan / yang harus disadari:** perilaku bisa digeser tanpa mengubah satu bobot pun, dan kekuatan berlebih merusak kefasihan.

**Data:** bobot `stories260k`; kelompok kalimat A/B (§4.5, persis lima pasang); vektor dihitung **di browser** dengan `capture: resid_pre[l]` (rata-rata posisi tanpa BOS, lalu rata-rata kalimat, lalu selisih A − B).

**Algoritma:** `model.run(ids, {steer: {layer: l, vec: v, alpha: α, start: s}})` menambahkan α·v ke `resid_pre[l]` pada posisi ≥ s. **Parameter `start` belum ada di FOUNDATION-SPEC** (§15). Generasi greedy 50 token; steering pada posisi hasil saja (s = panjang prompt) secara default.

**Kontrol:**
- lapis l (0–5, default 3); α (−8…+16, langkah 0,5, default 0); mode posisi ("hanya teks baru" default / "semua posisi");
- pilihan pasangan konsep: happy–sad (default), plus satu pasangan bebas yang diketik pembaca (maks 5 kalimat per kelompok);
- prompt (default "Once upon a time, there was a girl named Lily. One day,").

**Visual:**
- teks hasil berdampingan: α = 0 vs α pilihan, dengan kata kunci ditandai;
- batang P(" happy") dan P(" sa") pada prompt uji "…She felt very";
- meter "rasio penambahan" \(|\alpha|\lVert v\rVert/\overline{\lVert x_l\rVert}\) dengan zona hijau (< 0,3), kuning (0,3–0,6), merah (> 0,6);
- grafik selisih logit vs α untuk semua lapis.

**Vektor uji (numpy semantik run.c; logit JS harus cocok ±1e-4):**
1. ids prompt uji = [1, 403, 407, 261, 378, 432, 383, 286, 261, 298, 315, 421, 395, 317, 426, 338, 272, 411, 421, 413, 399]; tanpa steering top-5 = " p" 0,1165, " c" 0,0902, " s" 0,0863, " " 0,0697, " happy" 0,0540; logit(" happy" id 393) − logit(" sa" id 296) = 0,0499.
2. v lapis 3 (64 angka di sidecar `steering_v_L3`) dengan norma **1,2246**; v[:4] = [0,194, −0,1541, 0,0211, 0,0311].
3. Steering lapis 3 semua posisi, α = 2: top-5 = " happy" 0,1670, " p" 0,1650, " e" 0,1144, " l" 0,0511, " g" 0,0499; selisih logit 1,5047. α = 4: P(" happy") 0,2477. α = 8: top-1 "ce".
4. Selisih logit vs α di lapis 3: −3,562 (−8), −2,337 (−4), −1,298 (−2), 0,050 (0), 1,505 (2), 2,123 (4), 3,094 (8), 4,699 (16).
5. Generasi greedy lapis 3, start 18: α = 0 → " she went to the park with her mommy. They saw a big, red ball. Lily wanted to play with it, but she didn't want to play with it.\nLily's mom"; α = 1 → "… She saw a big, red ball. She was very happy and wanted to play with it.\n\"Look, Mommy, can I play with it"; α = 6 → " she was deteraited her neighter. …" (rusak). Teks lengkap di sidecar.

**Kasus tepi:**
- greedy bisa berbeda karena seri hampir sama (selisih logit < 1e-4); bandingkan per token dengan toleransi;
- token " sad" terdiri dari 2 token (" sa" + "d"), jadi pakai token pertama sebagai proksi dan beri catatan;
- vektor dari kalimat ketikan pembaca yang terlalu pendek atau identik → norma ≈ 0 → tampilkan peringatan.

### 7.6 `lab-graf-atribusi` — Graf Atribusi Mini (2D, simulasi)

**Tujuan / yang harus disadari:** attribution graph menjawab "lewat jalur mana jawaban ini dihitung" untuk **satu prompt**, bukan untuk semua.

**Data:** bobot rancangan tangan §3.5 (non-neural, dihitung di browser).

**Algoritma:**
- forward lapis demi lapis dengan ReLU, kontribusi tepi \(A_{s\to t}=a_s w_{s\to t}\);
- tampilkan hanya tepi dengan \(a_s>0\) **dan** target aktif (\(a_t>0\)) atau target logit. Bias digambar sebagai lencana di simpul, bukan tepi;
- ablasi: set aktivasi simpul = 0 (atau nilai lain untuk "tukar"), lalu hitung ulang lapis sesudahnya;
- softmax atas 8 logit.

**Kontrol:**
- pilihan prompt: "suara hewan budi/sari/made/ucok/dewi/agus" dan "hewan budi adalah";
- klik simpul = matikan/hidupkan; mode "tukar" (seret nilai satu fitur hewan ke fitur hewan lain);
- slider W_SHORT (0–1) untuk memperlihatkan jalur pintas;
- slider ambang tampilan tepi (default 0,1).

**Visual:**
- graf berlapis kiri → kanan (`v.graph` 2D atau SVG): token → fitur hewan/konteks → "katakan …" → logit;
- tebal garis ∝ |A|, warna oranye positif; simpul diberi angka aktivasi;
- di kanan, batang peluang 8 keluaran;
- panel "jalur": daftar jalur terurut menurut hasil kali kontribusi.

**Vektor uji (Python, persis):**
1. "suara hewan budi": aktivasi hewan:anjing 1,0; konteks:katakan-suara 1,0; katakan:menggonggong 1,3; katakan:anjing 0,2. Logit menggonggong 3,1, anjing 0,9, lainnya 0 → p(menggonggong) 0,7241, p(anjing) 0,0802, setiap lainnya 0,0326.
2. Tepi aktif "suara hewan budi" (yang targetnya aktif): budi → anjing 1,0; suara → katakan-suara 1,0; anjing → katakan:menggonggong 1,2; katakan-suara → katakan:menggonggong 0,8; budi → katakan:menggonggong 0,3; anjing → katakan:anjing 1,2; katakan:menggonggong → logit:menggonggong 2,6; anjing → logit:menggonggong 0,5; katakan:anjing → logit:anjing 0,4; anjing → logit:anjing 0,5.
3. Ablasi hewan:anjing → logit menggonggong 0,2 → p 0,1486 (argmax masih menggonggong, nyaris seri dengan logit 0 lainnya).
4. Tukar anjing → kucing (anjing = 0, kucing = 1) → argmax "mengeong", p 0,5839 (logit 2,5); "menggonggong" turun ke 0,0585.
5. Ablasi konteks:katakan-suara → p(menggonggong) 0,3463, p(anjing) 0,1901.
6. "hewan budi adalah" → argmax "anjing" p 0,5375 (logit 2,5), "menggonggong" 0,1977. Logit 1,5 itu berasal dari katakan:menggonggong yang ikut aktif 0,5 (= 1,2 dari anjing + 0,3 jalan pintas − 1) dikali 2,0, ditambah jalur langsung anjing 0,5. Fitur hewan:anjing yang **sama** dipakai di dua prompt, tetapi grafnya berbeda.

**Kasus tepi:** prompt tanpa nama (hanya "suara") → semua katakan:* = ReLU(0,8 − 1) = 0, sehingga p seragam 1/8. Dua nama sekaligus tidak didukung (tampilkan peringatan). Bias negatif membuat AND lunak: hewan saja (tanpa konteks) memberi katakan = ReLU(1,2 − 1) = 0,2 ("kebocoran" kecil yang realistis).

## 8. Spesifikasi gambar, diagram & storyboard video

Semua gambar digambar ulang sebagai SVG. Gambar paper tidak disalin. Gaya warna mengikuti MEDIA-PLAN: residual stream abu-abu, fitur oranye, neuron biru.

**G1 — Neuron polisemantik vs fitur.**
- Kiri: satu lingkaran biru "neuron 2549 (GPT-2, MLP lapis 7)" dengan tiga kartu masukan yang menyalakannya: " WHERE" (SQL), "where" (teks biasa), dan satu contoh lain dari aset (data nyata §7.3), plus label "aktif pada 38,4% token".
- Kanan: tiga lingkaran oranye "latent 10763: `<title>`", "latent 21136: football", "latent 2180: durasi", masing-masing hanya disambung ke satu jenis masukan.
- Di bawah, pita kecil "stories260K lapis 0: neuron 168 = ' Lily' + ' Tim'" (data R04).
- Teks: "Neuron = sumbu yang dibagi banyak fitur; fitur = arah." Sitasi: data dari aset kursus; konsep diadaptasi dari Olah dkk. 2020 dan Bricken dkk. 2023.

**G2 — Lima fitur dalam dua dimensi.**
- Tiga panel bidang 2D dengan lingkaran satuan:
  - (a) p = 1: dua panah tegak lurus panjang 1 (fitur 0 dan 1), tiga titik di asal;
  - (b) p = 0,3: dua pasang antipodal tegak lurus, satu titik di asal;
  - (c) p = 0,05: pentagon beraturan, panah ‖W‖ ≈ 1,13, dengan label sudut 72°.
- Warna panah menurut kepentingan 0,9^i. Di bawah tiap panel: heatmap \(W^\top W\) 5 × 5 dan batang D_i.
- Angka W memakai sidecar `toy_geometri` (W hasil latih kursus untuk p = 0,05 dan 0,3; panel p = 1 memakai solusi ideal [1, 0, 0, 0, 0; 0, 1, 0, 0, 0] berlabel "ideal").
- Sitasi: "diadaptasi dari Elhage dkk. 2022, figur 'Toy Models of Superposition'; angka dari reproduksi kursus".

**G3 — Arsitektur sparse autoencoder.**
- Alur kiri → kanan: kotak "x (d = 64 / 768)" → "− b_d" → matriks "W_e (k × d)" → "+ b_e" → kotak aktivasi "ReLU / TopK / JumpReLU" → vektor lebar "f (k = 256 / 24.576; hanya L0 ≈ 8 / 64 menyala)" (sel kecil, sebagian oranye) → "W_d (d × k), kolom ‖·‖ = 1" → "+ b_d" → "x̂".
- Di atas: rumus loss \(\lVert x-\hat x\rVert^2+\lambda\lVert f\rVert_1\). Di bawah: hitungan parameter 2dk + d + k → 33.088 / 37.774.080.
- Inset: "kolom W_d ke-i = arah fitur i".
- Sitasi: diadaptasi dari Bricken dkk. 2023 dan dokumentasi SAELens.

**G4 — Dari SAE ke transcoder ke attribution graph.**
- Tiga panel bertingkat pada diagram residual stream vertikal (lapis ℓ, ℓ+1, ℓ+2):
  1. SAE membaca dan menulis ke titik yang sama di residual;
  2. transcoder membaca masukan MLP ℓ dan menulis keluaran MLP ℓ; CLT menulis ke MLP ℓ … L (panah bercabang);
  3. attribution graph untuk satu prompt: simpul "Dallas" → "Texas" → "say Austin" → logit "Austin", jalan pintas Dallas → say Austin, simpul "say a capital", error node abu-abu bergaris, dan catatan "attention dibekukan".
- Versi kursus di sebelahnya: budi → anjing → katakan:menggonggong (angka tepi 1,0; 1,2; 2,6; pintas 0,3; langsung 0,5).
- Sitasi: diadaptasi dari Ameisen dkk. 2025 dan Lindsey dkk. 2025.

**G5 — Steering pada residual stream.**
- Garis residual horizontal melewati blok 0–4 model 260K dengan norma tertulis (2,0 → 13,5).
- Di depan blok 3, panah oranye "+ α·v" dengan \(v=\bar x_3(A)-\bar x_3(B)\) (inset: 5 kalimat bahagia vs 5 sedih, ‖v‖ = 1,22).
- Di kanan: tiga gelembung teks untuk α = 0 ("…a big, red ball…"), α = 1 ("…She was very happy…"), α = 6 ("…deteraited her neighter…"), plus meter rasio |α|‖v‖/‖x‖ (0; 0,16; 0,96).
- Sitasi: konsep diadaptasi dari Turner dkk. 2023 dan Panickssery dkk. 2023; angka dari lab kursus.

**G6 — Garis waktu riset dan kritik 2022–2026.** Dua lajur horizontal:
- **Metode dan rilis:** Toy Models (Sep 2022), Cunningham SAE dan Towards Monosemanticity (Sep/Okt 2023), ActAdd (Agu 2023), CAA (Des 2023), Gated SAE (Apr 2024), Scaling Monosemanticity (Mei 2024), TopK/OpenAI (Jun 2024), Transcoder (Jun 2024), JumpReLU (Jul 2024), Gemma Scope (Agu 2024), Crosscoder (Okt 2024), Circuit tracing + Biology (Mar 2025), circuit-tracer terbuka (Mei 2025), Persona vectors (Jul 2025), Introspeksi (Okt 2025), Weight-sparse (Nov 2025), Gemma Scope 2 (Des 2025), Assistant axis (Jan 2026), Emotions (Apr 2026), NLA (Mei 2026), Qwen-Scope (Mei 2026), Global workspace (Jul 2026).
- **Kritik dan pivot:** AxBench dan auto-interp vs acak (Jan 2025), sparse probing (Feb 2025), GDM menurunkan prioritas SAE (Mar 2025), GDM Pragmatic Vision (Des 2025), Dead Salmons (Des 2025), sirkuit di basis neuron (Jan 2026), sanity checks SAE dan Causality is Key (Feb 2026), prioritas Anthropic (Des 2026).
- Setiap titik bisa diklik → sumber + tanggal (data dari tabel §6). Garis vertikal tipis "Des 2026: tanggal riset kursus".

**Storyboard video (opsional; spesifikasi tidak meminta kandidat `v-…`).** Animasi pendek "Lima fitur, dua dimensi" (±75 detik), dibuat dari data lab:
1. (0–10 s) Lima panah acak di bidang. Teks: "5 fitur, 2 dimensi. Mana yang disimpan?"
2. (10–25 s) p = 1: dua panah memanjang, tiga mengecil ke titik asal. Teks: "Fitur padat → simpan yang terpenting (seperti PCA)."
3. (25–40 s) p turun ke 0,3: dua pasang antipodal terbentuk. Teks: "Dua fitur berbagi satu arah, berlawanan tanda."
4. (40–60 s) p = 0,05: pentagon terbentuk, bias turun ke −0,24. Teks: "Fitur jarang → semua masuk, interferensi dibuang ReLU."
5. (60–75 s) Putar seluruh pentagon. Teks: "Loss sama. Sumbu tidak istimewa: fitur adalah arah."

Data: W per checkpoint dari skrip §4.2 (rekam tiap 100 langkah).

## 9. Kesalahan umum, miskonsepsi & tips debugging

**Miskonsepsi wajib (dengan bantahan bersumber):**

| miskonsepsi | yang benar | bukti | bagian |
|---|---|---|---|
| "SAE menemukan fitur 'sebenarnya' di dalam model." | SAE memberi **satu** dekomposisi jarang yang bergantung pada lebar kamus, λ/k, data, dan seed; fitur bisa pecah (splitting) atau terserap (absorption). | Bricken 2023 (splitting), Chanin 2024 (absorption), Korznikov 2026 (9% fitur sejati pada 71% explained variance) | `s-sae` |
| "Label fitur otomatis bisa dipercaya begitu saja." | Label adalah hipotesis dari contoh teratas; sensitivitas sulit diukur; skor auto-interp bisa tinggi bahkan untuk transformer acak. | Templeton 2024, Heap 2025 | `s-membaca-fitur` |
| "Interpretability sudah bisa menjelaskan seluruh model." | Graf memuaskan ±25% prompt, attention dibekukan, error node; Anthropic: pemahaman global "has proven difficult". | Lindsey 2025; prioritas 3 Des 2026 | `s-kritik` |
| "Steering adalah cara aman dan presisi untuk mengendalikan model." | Prompting mengalahkan steering di AxBench; kekuatan berlebih merusak; vektor membawa konsep sampingan; efek tak simetris. | AxBench 2025; lab kursus (α = 6 rusak, arah "sad" tak menghasilkan kata sedih) | `s-steering` |
| "Model yang melaporkan keadaan internalnya berarti sadar." | Yang diuji adalah kesadaran introspektif **fungsional** yang sempit dan "highly unreliable" (±20%); penulis menolak makna filosofis setara manusia. | Lindsey 2025 | `s-introspeksi` |

**Kesalahan teknis yang sering terjadi:**
1. Memakai `HookedTransformer` (TL ≤ 3) di TL 4.x → ImportError. Pakai `TransformerBridge.boot_transformers(...)` + `enable_compatibility_mode()`.
2. Memberi SAE `gpt2-small-res-jb` hidden state HF mentah. Wajib kurangi rata-rata per token, atau pakai bridge dalam mode kompatibilitas. Gejala: L0 dan FVU tidak masuk akal.
3. `sae, cfg, sparsity = SAE.from_pretrained(...)` di sae-lens 6 → error unpacking. Pakai `from_pretrained_with_cfg_and_sparsity`.
4. Lupa membuang posisi BOS saat menghitung statistik fitur. Aktivasi BOS jauh lebih besar dan mendominasi contoh teratas.
5. Lupa menormalkan kolom decoder, sehingga L1 "dicurangi".
6. Membandingkan α steering antarlapis tanpa melihat norma residual (norma 260K naik 2 → 13 dari lapis 0 ke 5).
7. Memilih λ L1 terlalu besar → kolaps (L0 < 1, FVU > 1). Terlalu kecil → L0 puluhan, padahal rekonstruksi tidak jauh lebih baik.
8. Mengukur latent mati pada batch kecil.
9. Membaca geometri toy model dari satu restart saja; 2D sulit dioptimasi (dinyatakan paper).
10. Mengira D_i = 3/8 berarti antiprisma. Kubus juga memberi 3/8; periksa pasangan antipodal.
11. Menghitung parameter SAE model tertutup dari tebakan `d_model`.

**Tips debugging:**
- Cek gradien manual dengan beda hingga (§4.2, §7.4 vektor uji 1).
- Untuk aset GPT-2, cek bahwa `x.mean(-1)` ≈ 0 (kursus: 3,75e-08) sebelum `sae.encode`.
- Cek bahwa L0 rata-rata di kisaran puluhan (kursus: 64,4) dan FVU < 0,3.
- Untuk steering, cetak norma v dan norma residual lapis itu, lalu mulai dari rasio 0,1–0,3.

## 10. Bank soal kuis

1. Toy model dengan 5 fitur dan 2 dimensi dilatih pada fitur **padat** (p = 1) dengan kepentingan menurun. Apa yang disimpan model ReLU-output?
   - A. Kelima fitur sebagai pentagon
   - B. Dua fitur terpenting, saling tegak lurus
   - C. Lima fitur dengan norma 0,5
   - D. Tidak ada fitur
   - **Jawaban: 1 (B).** Tanpa kejarangan, interferensi selalu mahal, jadi solusinya seperti PCA: m fitur terpenting secara ortogonal (dikonfirmasi lab: D = [1, 1, 0, 0, 0]).
2. Dua fitur berkepentingan sama disimpan dalam satu dimensi dengan W = [1, −1], b = 0. Masukan x = (0,7; 0). Berapa keluaran \(x'\)?
   - A. (0,7; 0)
   - B. (0,7; −0,7)
   - C. (0,35; 0,35)
   - D. (0; 0,7)
   - **Jawaban: 0 (A).** h = 0,7; \(W^\top h\) = (0,7; −0,7); ReLU memotong −0,7 menjadi 0, sehingga rekonstruksi sempurna saat hanya satu fitur aktif.
3. Masih W = [1, −1], b = 0, tetapi x = (0,7; 0,4). Berapa jumlah kuadrat galat?
   - A. 0
   - B. 0,16
   - C. 0,32
   - D. 0,49
   - **Jawaban: 2 (C).** h = 0,3 → x' = (0,3; 0). Galat (0,4)² + (0,4)² = 0,32. Harga interferensi muncul saat dua fitur aktif bersamaan.
4. Untuk dua fitur berkepentingan sama, superposition antipodal mengalahkan "buang satu fitur" bila kepadatan p kurang dari …
   - A. 1/2
   - B. 4/7
   - C. 3/7
   - D. 1/6
   - **Jawaban: 1 (B).** \(p^2\cdot 2/6 < p/3-p^2/4 \iff p<4/7\) (Monte Carlo kursus: p = 0,5 antipodal menang, p = 0,6 kalah).
5. Berapa jumlah parameter SAE dengan d = 768 dan kamus k = 24.576 (encoder, decoder, dua bias)?
   - A. 18.874.368
   - B. 37.748.736
   - C. 37.774.080
   - D. 75.497.472
   - **Jawaban: 2 (C).** 2dk + d + k = 37.748.736 + 768 + 24.576. Ini cocok dengan berkas 151.096.640 byte float32.
6. Dimensionalitas fitur \(D_i\) untuk fitur yang menjadi anggota **pasangan antipodal** (keduanya norma 1, ortogonal terhadap fitur lain) adalah …
   - A. 1
   - B. 1/2
   - C. 2/5
   - D. 0
   - **Jawaban: 1 (B).** Penyebutnya \(1^2+(-1)^2=2\), jadi D = 1/2.
7. Mengapa SAE berbasis L1 melaporkan aktivasi fitur yang secara sistematis terlalu kecil?
   - A. Karena decoder dinormalkan
   - B. Karena *shrinkage*: L1 menghukum besarnya aktivasi, bukan hanya keberadaannya
   - C. Karena TopK
   - D. Karena b_d dikurangkan
   - **Jawaban: 1 (B).** Gated dan JumpReLU dirancang untuk mengatasi shrinkage. Di lab, TopK-8 mencapai FVU 0,14 vs L1 0,39 pada L0 serupa.
8. SAE mini menghasilkan CE bersih 1,28; sisip SAE 1,68; ablasi nol 10,45. Berapa fraksi loss yang dipulihkan (relatif ablasi nol)?
   - A. 0,04
   - B. 0,84
   - C. 0,96
   - D. 1,00
   - **Jawaban: 2 (C).** (10,45 − 1,68)/(10,45 − 1,28) = 8,77/9,17 ≈ 0,956. Tetap saja CE naik +0,4 nat, jadi "dipulihkan 96%" tidak berarti perilaku identik.
9. Pada attribution graph, tepi dari fitur s ke fitur t didefinisikan sebagai …
   - A. korelasi aktivasi s dan t di seluruh dataset
   - B. \(a_s\cdot w_{s\to t}\), aktivasi sumber kali bobot virtual dengan attention dibekukan
   - C. gradien loss terhadap bobot model
   - D. cosine similarity arah decoder
   - **Jawaban: 1 (B).** Didefinisikan untuk satu prompt pada model pengganti lokal (Ameisen dkk. 2025).
10. Di lab graf atribusi, logit "menggonggong" = 2,0 × katakan:menggonggong + 0,5 × hewan:anjing. Jika katakan:menggonggong = 1,3 dan hewan:anjing = 1,0, berapa kontribusi jalur "katakan" terhadap logit?
    - A. 0,5
    - B. 1,3
    - C. 2,6
    - D. 3,1
    - **Jawaban: 2 (C).** 1,3 × 2,0 = 2,6. Totalnya 3,1 setelah jalur langsung 0,5.
11. Pernyataan mana yang paling sesuai dengan hasil AxBench (2025)?
    - A. SAE terbaik untuk steering
    - B. Prompting mengalahkan semua metode steering yang diuji; SAE tidak kompetitif
    - C. Steering selalu lebih baik daripada fine-tuning
    - D. DiffMean gagal total untuk deteksi konsep
    - **Jawaban: 1 (B).** Untuk deteksi konsep, difference-in-means justru terbaik.
12. Studi introspeksi Anthropic (Okt 2025) pada Claude Opus 4.1 menemukan bahwa …
    - A. model selalu mendeteksi konsep yang disuntikkan
    - B. model sadar secara fenomenal
    - C. deteksi konsep yang disuntikkan berhasil sekitar 20% percobaan pada pengaturan terbaik, dengan nol false positive pada model produksi
    - D. vektor acak paling mudah dideteksi
    - **Jawaban: 2 (C).** Penulis menyebut kemampuan itu "highly unreliable" dan menolak klaim makna filosofis setara manusia.
13. Pada model 260K, vektor steering lapis 3 punya norma 1,22 dan rata-rata norma residual lapis 3 ≈ 7,7. Berapa rasio penambahan untuk α = 6, dan apa yang terjadi?
    - A. 0,16; teks tak berubah
    - B. 0,32; sedikit lebih ceria
    - C. ≈ 0,96; teks rusak
    - D. 6,0; model menolak
    - **Jawaban: 2 (C).** 6 × 1,22/7,7 ≈ 0,95. Penambahan hampir sebesar residual itu sendiri merusak kefasihan.
14. Mengapa Anthropic (Des 2026) kini lebih banyak mempelajari neuron dan attention head asli untuk *mechanistic localization*?
    - A. Karena SAE dilarang
    - B. Karena dengan bantuan asisten AI, manfaat dekomposisi paling jarang berkurang dan pengujian langsung pada model asli tidak terganggu kesalahan model pengganti
    - C. Karena neuron selalu monosemantik
    - D. Karena transcoder tidak bisa dilatih
    - **Jawaban: 1 (B).** Mereka juga mengutip temuan bahwa banyak neuron lebih terbaca daripada dugaan sebelumnya.

## 11. Latihan & rancangan kode pendamping

**Latihan praktik:**
1. *Ambang superposition (kertas + Python).* Turunkan \(p^*=4I_2/(2+5I_2)\). Lalu jalankan `code/toy_superposition.py --n 2 --m 1 --imp-list 1,0.5` dan sapu p dari 0,2 sampai 0,7. Temukan p tempat solusi terlatih berganti dari "buang" ke "antipodal" dan bandingkan dengan 0,444.
2. *Steering yang adil.* Dengan `code/steering_cpu.py`, bandingkan tiga cara membuat cerita "lebih bahagia": (a) steering α = 2 di lapis 3; (b) menambahkan kalimat "Lily was very happy." ke prompt (prompting); (c) steering di lapis 1. Ukur jumlah kata bahagia dan kefasihan (jumlah token yang mengulang). Tulis kesimpulan yang tidak memihak.
3. *Uji label.* Pilih 5 latent dari `lab-penjelajah-fitur`, tulis label, lalu cari 2 contoh tandingan di korpus (aktivasi tinggi yang tidak cocok label). Hitung berapa label yang bertahan.

**Rancangan berkas:**

| berkas | tujuan | antarmuka | tingkat verifikasi | keluaran yang diharapkan |
|---|---|---|---|---|
| `project/llm_mini/sae.py` (pemilik M42) | SAE minimal untuk `llm_mini` | `class SAE(nn.Module)` dengan `__init__(d, k, mode="topk", topk=8, l1=1.0, seed=0)`, `encode(x)`, `decode(f)`, `forward(x) -> (x_hat, f, loss, info)`, `normalize_decoder()`; fungsi `dead_latents(sae, X, batch=4096) -> LongTensor`, `fvu(sae, X) -> float`, dan `collect_activations(model, idx_batches, layer)`, yaitu hook forward `resid_pre[layer]` pada `GPT` M13. Hanya torch + numpy (FOUNDATION-SPEC §3.4) | [smoke] ≤ 60 dtk: 300 langkah pada aktivasi model `mini` atau stories260K | FVU turun (kursus: 0,727 → 0,245 dalam 300 langkah, 0,6 dtk); norma kolom W_d = 1 ± 1e-6 |
| `project/tests/test_smoke_sae.py` | uji kecil | 100 langkah pada data acak berstruktur (fitur jarang sintetis n = 16 dalam d = 8) | [smoke] | loss turun > 30%; `dead_latents` mengembalikan tensor 1D |
| `modules/m42-interp-fitur/code/toy_superposition.py` | reproduksi toy model + sapuan p | CLI `--n --m --p --imp (dasar r) --imp-list (daftar eksplisit) --steps --restarts`; mencetak norma, D_i, kosinus berpasangan, bias | [dijalankan] (model 15–32 parameter, < 10 dtk per konfigurasi) | tabel §2.2 (pentagon p ≤ 0,1; antipodal p = 0,3; antiprisma n = 8, p ≤ 0,2) |
| `modules/m42-interp-fitur/code/ekstrak_fitur_sae.py` | aset `sae-fitur-publik` | venv TL/sae-lens terpisah; menulis JSON (skema §7.3) dan cache korpus | [dijalankan] ±185 dtk | 65 latent + 10 neuron, ±195 KB, L0 ≈ 64, FVU ≈ 0,15 |
| `modules/m42-interp-fitur/code/steering_cpu.py` | steering numpy model 260K + vektor paritas | `forward(ids, steer=(layer, v, alpha, start))`, `mean_resid(texts, layer)`, `greedy(prompt, n, steer)` | [dijalankan] < 2 dtk | vektor uji §7.5 (‖v‖ = 1,2246; logit probe; teks α = 0/1/6) |
| `modules/m42-interp-fitur/code/graf_atribusi.py` (tambahan opsional) | sumber kebenaran angka lab graf | `run(prompt_tokens, ablate, set_)` | [dijalankan] | vektor uji §7.6 |

`collect_activations` di `sae.py` sebaiknya memakai hook PyTorch (`register_forward_pre_hook` pada blok ke-l) atau `project/llm_mini/hooks.py` milik M41 bila sudah ada. Jangan menduplikasi logika hook M41. Bila M41 sudah menyediakan fungsi tangkap aktivasi, `sae.py` cukup memanggilnya (satu fakta, satu tempat).

## 12. Video YouTube terverifikasi

Semua video lolos `node tools/yt-verify.mjs` pada 24 Des 2026: `ok: true` dan embeddable. Sembilan kandidat diverifikasi; lima terbaik dipilih.

| ID | judul persis | kanal | durasi | tanggal | bahasa | bagian | alasan cocok | bukti |
|---|---|---|---|---|---|---|---|---|
| Bj9BD2D3DzA | Tracing the thoughts of a large language model | Anthropic | 2:55 | 2025-03-27 | Inggris | `s-transcoder-graf` | ringkasan resmi dua paper circuit tracing (perencanaan rima, sirkuit) dari penulisnya; disebut di spesifikasi | deskripsi: "With two new papers, Anthropic's researchers have taken significant steps towards understanding the circuits…"; "plan what it will say many words ahead" |
| fGKNUvivvnc | Interpretability: Understanding how AI models think | Anthropic | 59:02 | 2025-08-15 | Inggris (judul dilokalkan otomatis di hasil pencarian) | `s-transcoder-graf`, `s-introspeksi`, `s-peta-riset` | diskusi Josh Batson, Emmanuel Ameisen, Jack Lindsey tentang "biologi" model, kepercayaan pada penjelasan diri model, halusinasi, perencanaan | daftar bagian di deskripsi: "The biology of AI models [01:37]", "Can we trust what a model claims it's thinking? [20:39]", "Why do AI models hallucinate? [25:17]", "AI models planning ahead [34:15]", "The future of interpretability [53…]" |
| UGO_Ehywuxc | The Dark Matter of AI [Mechanistic Interpretability] | Welch Labs | 24:09 | 2024-12-23 | Inggris | `s-polisemantik`, `s-sae` | visual kuat tentang polisemantik, SAE, dan bagian yang tak terjelaskan ("dark matter"); memakai Gemma (notebook ditautkan) | judul + deskripsi ("My Gemma walkthrough notebook") |
| 9-Jl0dxWQs8 | How might LLMs store facts \| Deep Learning Chapter 7 | 3Blue1Brown | 22:42 | 2024-08-31 | Inggris (subtitle id tersedia, menurut R02/R04) | `s-superposition` (menit 17:04–akhir) | penjelasan geometris hampir-ortogonal dan superposition; jembatan dari M02/M12 | chapter "17:04 - Superposition", "15:38 - Counting parameters" |
| zPraUzY9P_M | Sparse Autoencoders: Finding the Features Hidden in a Neural Network | DataMListic | 10:43 | 2026-12-05 | Inggris | `s-sae`, `s-kritik` | memakai toy model 5 fitur dalam 2 neuron seperti lab kursus, lalu λ, shrinkage, TopK, latent mati, steering, dan hasil kritis 2025–26 | chapter "00:37 - The Toy From Superposition", "02:36 - Charging for Every Unit That Fires", "04:28 - Tuning Lambda"; deskripsi menyebut "shrinkage and the TopK fix, units that merge or die, steering, and the 2025-26 results that question how much these units tell us" |

Kandidat yang lolos verifikasi tetapi tidak dipilih (kanal kurang dikenal atau tumpang tindih): `jH4HR3LTDds` (Math Obsession, 15:49, 2026-06-13, toy model), `TKozVZoXAYs` (Papers Are Wonderful, 5:27, 2024-12-08), `LLEQLi2Ay7o` (Paper Explained, 15:15, 2026-10-08, Scaling Monosemanticity), `oH0EKCeWPKY` (Oran Danon, 11:06, 2025-10-06, persona vectors).

## 13. Referensi

**Paper dan catatan riset (urut topik):**
- Olah, C. dkk. (2020). Zoom In: An Introduction to Circuits. *Distill*. https://distill.pub/2020/circuits/zoom-in/ [dicek]
- Elhage, N., Hume, T., Olsson, C., Schiefer, N., … Wattenberg, M., Olah, C. (2022). Toy Models of Superposition. Transformer Circuits Thread (terbit 14 Sep 2022); arXiv 2209.10652. https://transformer-circuits.pub/2022/toy_model/index.html [dicek] · https://arxiv.org/abs/2209.10652 [dicek] · notebook: https://github.com/anthropics/toy-models-of-superposition (MIT) [dicek]
- Elhage, N. dkk. (2021). A Mathematical Framework for Transformer Circuits. https://transformer-circuits.pub/2021/framework/index.html (fakta privileged basis dikutip dari FACTS-RISET R02; tidak dibuka ulang)
- Cunningham, H., Ewart, A., Riggs, L., Huben, R., Sharkey, L. (2023). Sparse Autoencoders Find Highly Interpretable Features in Language Models. arXiv 2309.08600. https://arxiv.org/abs/2309.08600 [dicek]
- Bricken, T., Templeton, A., Batson, J., Chen, B., Jermyn, A. dkk. (4 Okt 2023). Towards Monosemanticity: Decomposing Language Models With Dictionary Learning. https://transformer-circuits.pub/2023/monosemantic-features/index.html [dicek]
- Templeton, A., Conerly, T. dkk. (21 Mei 2024). Scaling Monosemanticity: Extracting Interpretable Features from Claude 3 Sonnet. https://transformer-circuits.pub/2024/scaling-monosemanticity/index.html [dicek]
- Gao, L., Dupré la Tour, T., Tillman, H., Goh, G., Troll, R., Radford, A., Sutskever, I., Leike, J., Wu, J. (2024). Scaling and evaluating sparse autoencoders. arXiv 2406.04093. https://arxiv.org/abs/2406.04093 [dicek]
- Rajamanoharan, S., Conmy, A., Smith, L. dkk. (2024). Improving Dictionary Learning with Gated Sparse Autoencoders. arXiv 2404.16014. https://arxiv.org/abs/2404.16014 [dicek]
- Rajamanoharan, S., Lieberum, T., Sonnerat, N., Conmy, A., Varma, V., Kramár, J., Nanda, N. (2024). Jumping Ahead: Improving Reconstruction Fidelity with JumpReLU Sparse Autoencoders. arXiv 2407.14435. https://arxiv.org/abs/2407.14435 [dicek]
- Lieberum, T. dkk. (2024). Gemma Scope: Open Sparse Autoencoders Everywhere All At Once on Gemma 2. arXiv 2408.05147. https://arxiv.org/abs/2408.05147 [dicek]
- Google DeepMind (19 Des 2025). Gemma Scope 2. https://deepmind.google/blog/gemma-scope-2-helping-the-ai-safety-community-deepen-understanding-of-complex-language-model-behavior/ [dicek]
- Deng, B. dkk. (2026). Qwen-Scope: Turning Sparse Features into Development Tools for Large Language Models. arXiv 2605.11887. https://arxiv.org/abs/2605.11887 [dicek]
- Chanin, D. dkk. (2024). A is for Absorption: Studying Feature Splitting and Absorption in Sparse Autoencoders. arXiv 2409.14507. https://arxiv.org/abs/2409.14507 [dicek]
- Bills, S., Cammarata, N., Mossing, D., Tillman, H., Gao, L., Goh, G., Sutskever, I., Leike, J., Wu, J., Saunders, W. (2023). Language models can explain neurons in language models. https://openaipublic.blob.core.windows.net/neuron-explainer/paper/index.html [dicek]
- Paulo, G., Mallen, A., Juang, C., Belrose, N. dkk. (2024). Automatically Interpreting Millions of Features in Large Language Models. arXiv 2410.13928. https://arxiv.org/abs/2410.13928 [dicek]
- Dunefsky, J., Chlenski, P., Nanda, N. (2024). Transcoders Find Interpretable LLM Feature Circuits. arXiv 2406.11944. https://arxiv.org/abs/2406.11944 [dicek]
- Marks, S., Rager, C., Michaud, E. J., Belinkov, Y., Bau, D., Mueller, A. (2024). Sparse Feature Circuits. arXiv 2403.19647. https://arxiv.org/abs/2403.19647 [dicek]
- Lindsey, J., Templeton, A., Marcus, J., Conerly, T., Batson, J., Olah, C. (25 Okt 2024). Sparse Crosscoders for Cross-Layer Features and Model Diffing. https://transformer-circuits.pub/2024/crosscoders/index.html [dicek]
- Ameisen, E., Lindsey, J., Pearce, A., Gurnee, W., Turner, N. L., Chen, B., Citro, C. dkk. (27 Mar 2025). Circuit Tracing: Revealing Computational Graphs in Language Models. https://transformer-circuits.pub/2025/attribution-graphs/methods.html [dicek]
- Lindsey, J., Gurnee, W., Ameisen, E. dkk. (27 Mar 2025). On the Biology of a Large Language Model. https://transformer-circuits.pub/2025/attribution-graphs/biology.html [dicek]
- Anthropic (29 Mei 2025). Open-sourcing circuit tracing tools. https://www.anthropic.com/research/open-source-circuit-tracing [dicek]
- Turner, A. M., Thiergart, L., Leech, G., Udell, D., Vazquez, J. J., Mini, U., MacDiarmid, M. (2023). Steering Language Models With Activation Engineering. arXiv 2308.10248. https://arxiv.org/abs/2308.10248 [dicek]
- Panickssery, N., Gabrieli, N., Schulz, J., Tong, M., Hubinger, E., Turner, A. M. (2023). Steering Llama 2 via Contrastive Activation Addition. arXiv 2312.06681. https://arxiv.org/abs/2312.06681 [dicek]
- Chen, R., Arditi, A., Sleight, H., Evans, O., Lindsey, J. (2025). Persona Vectors: Monitoring and Controlling Character Traits in Language Models. arXiv 2507.21509. https://arxiv.org/abs/2507.21509 [dicek]
- Anthropic (19 Jan 2026). The assistant axis: situating and stabilizing the character of large language models. https://www.anthropic.com/research/assistant-axis [dicek] · paper: Lu, C., Gallagher, J., Michala, J., Fish, K., Lindsey, J. (2026). The Assistant Axis: Situating and Stabilizing the Default Persona of Language Models. arXiv 2601.10387 (v1 15 Jan 2026). https://arxiv.org/abs/2601.10387 [dicek: metadata arXiv API]
- Lindsey, J. (29 Okt 2025). Emergent Introspective Awareness in Large Language Models. https://transformer-circuits.pub/2025/introspection/index.html [dicek]
- Fraser-Taliente, K., Kantamneni, S., Ong, E. dkk. (7 Mei 2026). Natural Language Autoencoders Produce Unsupervised Explanations of LLM Activations. https://transformer-circuits.pub/2026/nla/index.html [dicek]
- Gurnee, W., Sofroniew, N. dkk., Lindsey, J. (6 Jul 2026). Verbalizable Representations Form a Global Workspace in Language Models. https://transformer-circuits.pub/2026/workspace/index.html [dicek]
- Sofroniew, N., Kauvar, I., Saunders, W., Chen, R. dkk., Lindsey, J. (2 Apr 2026). Emotion Concepts and their Function in a Large Language Model. https://transformer-circuits.pub/2026/emotions/index.html [dicek]; kritik: Peiris, H. V. (2026), arXiv 2604.13466. https://arxiv.org/abs/2604.13466 [dicek]
- Lindsey, J. (3 Des 2026). Interpretability team priorities update. https://transformer-circuits.pub/2026/priorities-update/index.html [dicek]
- GDM Mech Interp Team (26 Mar 2025). Negative Results for SAEs On Downstream Tasks and Deprioritising SAE Research. https://www.alignmentforum.org/posts/4uXCAJNuPKtKBsi28 [dicek]
- GDM Mech Interp Team (1 Des 2025). A Pragmatic Vision for Interpretability. https://www.alignmentforum.org/posts/StENzDcD3kpfGJssR [dicek]
- Wu, Z., Arora, A., Geiger, A. dkk., Manning, C. D., Potts, C. (2025). AxBench: Steering LLMs? Even Simple Baselines Outperform Sparse Autoencoders. arXiv 2501.17148. https://arxiv.org/abs/2501.17148 [dicek]
- Kantamneni, S., Engels, J., Rajamanoharan, S., Tegmark, M., Nanda, N. (2025). Are Sparse Autoencoders Useful? A Case Study in Sparse Probing. arXiv 2502.16681. https://arxiv.org/abs/2502.16681 [dicek]
- Heap, T., Lawson, T., Farnik, L., Aitchison, L. (2025). Automated Interpretability Metrics Do Not Distinguish Trained and Random Transformers. arXiv 2501.17727. https://arxiv.org/abs/2501.17727 [dicek]
- Korznikov, A., Galichin, A., Dontsov, A., Rogov, O., Oseledets, I., Tutubalina, E. (2026). Sanity Checks for Sparse Autoencoders: Do SAEs Beat Random Baselines? arXiv 2602.14111. https://arxiv.org/abs/2602.14111 [dicek]; tanggapan: Nightingale, C. (31 Okt 2026), "Sanity Checks for Sanity Checks for Sparse Autoencoders", https://www.lesswrong.com/posts/EC5H7xakTgxxNXm5g [dicek, judul dan tanggal saja]
- Méloux, M., Dirupo, G., Portet, F., Peyrard, M. (2025). The Dead Salmons of AI Interpretability. arXiv 2512.18792. https://arxiv.org/abs/2512.18792 [dicek]
- Arora, A., Wu, Z., Steinhardt, J., Schwettmann, S. (2026). Language Model Circuits Are Sparse in the Neuron Basis. arXiv 2601.22594. https://arxiv.org/abs/2601.22594 [dicek]
- Joshi, S., Mueller, A., Klindt, D., Brendel, W., Reizinger, P., Sridhar, D. (2026). Causality is Key for Interpretability Claims to Generalise. arXiv 2602.16698. https://arxiv.org/abs/2602.16698 [dicek]
- Sharkey, L., Chughtai, B., Batson, J., Lindsey, J. dkk. (2025). Open Problems in Mechanistic Interpretability. arXiv 2501.16496. https://arxiv.org/abs/2501.16496 [dicek]
- Gao, L., Rajaram, A., Coxon, J., Govande, S. V., Baker, B., Mossing, D. (2025). Weight-sparse transformers have interpretable circuits. arXiv 2511.13653. https://arxiv.org/abs/2511.13653 [dicek]

**Dokumentasi, repositori, aset:**
- SAELens: https://decoderesearch.github.io/SAELens/ [dicek] · https://github.com/decoderesearch/SAELens [dicek: API, README] · https://pypi.org/project/sae-lens/ [dicek: JSON 6.59.1]
- TransformerLens: https://github.com/TransformerLensOrg/TransformerLens · PyPI `transformer-lens` 4.5.0 [dicek: JSON + introspeksi]
- Neuronpedia: https://github.com/hijohnnylin/neuronpedia [dicek: API] · https://www.neuronpedia.org/gpt2-small/8-res-jb (pola URL dari direktori sae-lens; halaman tidak dibuka)
- circuit-tracer: https://github.com/decoderesearch/circuit-tracer [dicek: README, API]
- interp-engine: https://github.com/decoderesearch/interp-engine [dicek: API]
- attribution-graphs-frontend (diarsipkan): https://github.com/anthropics/attribution-graphs-frontend [dicek: API]
- SAE GPT-2: https://huggingface.co/jbloom/GPT2-Small-SAEs-Reformatted [dicek: API, cfg.json, unduhan lapis 8]
- Gemma Scope 2 (contoh repo): https://huggingface.co/google/gemma-scope-2-270m-pt [dicek: API lisensi]
- GPT-2: https://huggingface.co/openai-community/gpt2 (dari cache lokal; lisensi MIT per FACTS/S4)

**Cara membaca paper ini (5 terpenting):**
- *Toy Models of Superposition.* Baca "Demonstrating Superposition" (model, data, loss) dan "Superposition as a Phase Change" dulu. Lalu loncat ke "Feature Dimensionality" dan "Non-Uniform Superposition" (pentagon, n = 5, m = 2). Lewati bagian adversarial dan komputasi pada bacaan pertama. Jalankan notebook resmi atau `code/toy_superposition.py` sambil membaca. Setiap figur bisa direproduksi dalam hitungan detik.
- *Towards Monosemanticity → Scaling Monosemanticity.* Dari yang pertama, ambil desain SAE dan cara mengevaluasi fitur (contoh, logit, latent mati). Dari yang kedua, ambil skala (1M/4M/34M), latent mati, dan feature steering (Golden Gate). Selalu tandai bahwa model target tertutup.
- *Circuit Tracing + Biology.* Mulai dari contoh Dallas → Austin di Biology, lalu baca bagian "Local Replacement Model" dan "Constructing an Attribution Graph" di Methods untuk definisi \(A_{s\to t}=a_s w_{s\to t}\). Akhiri dengan bagian Limitations di kedua paper. Coba graf yang sama di Neuronpedia (Gemma-2-2B).
- *AxBench + Sanity Checks.* Baca tabel hasil dan desain baseline. Pertanyaan kuncinya: "dibandingkan dengan apa?". Lalu baca tanggapan LessWrong untuk melihat bagaimana kritik pun dikritik.
- *Emergent Introspective Awareness.* Baca daftar caveat di pendahuluan sebelum hasil. Perhatikan angka ±20%, kontrol false positive, dan bagian "Defining Introspection". Bandingkan dengan klaim di media populer.

## 14. Glosarium modul

**Istilah milik M42 (`meta.terms`):**
- **Polisemantik**: sifat unit (neuron) yang aktif untuk beberapa fitur yang tidak berhubungan; lawannya monosemantik.
- **Superposition**: representasi lebih banyak fitur daripada dimensi dengan memakai arah-arah yang hampir ortogonal, dengan harga interferensi; layak bila fitur jarang aktif.
- **Fitur**: sifat masukan yang direpresentasikan model sebagai arah di ruang aktivasi (bukan harus satu neuron); definisi pastinya masih diperdebatkan.
- **Sparse autoencoder**: autoencoder yang lebih lebar daripada aktivasi masukan dan dilatih agar hanya sedikit latent aktif (L1, TopK, JumpReLU), untuk menguraikan aktivasi menjadi fitur.
- **Dictionary learning**: mencari kamus arah \(\mathbf d_i\) sehingga setiap aktivasi ≈ kombinasi jarang dari arah-arah itu; SAE adalah salah satu caranya.
- **Latent mati**: latent SAE yang tidak pernah aktif pada sampel data besar; kapasitas yang terbuang.
- **Transcoder**: lapis jarang yang dilatih meniru **keluaran** MLP dari **masukan** MLP, sehingga sirkuit antarfitur bisa ditelusuri melewati MLP.
- **Crosscoder**: varian SAE/transcoder yang membaca dan menulis ke beberapa lapis atau beberapa model sekaligus; dipakai untuk fitur lintas lapis dan *model diffing*.
- **Attribution graph**: graf simpul (token, fitur aktif, error node, logit) dan tepi kontribusi \(a_s w_{s\to t}\) yang menjelaskan komputasi model pengganti lokal untuk **satu prompt**.
- **Steering vector**: vektor yang ditambahkan ke residual stream saat inferensi (\(x\leftarrow x+\alpha v\)) untuk menggeser perilaku tanpa mengubah bobot; sering berupa selisih rata-rata aktivasi dua kelompok prompt.
- **Vektor persona**: steering vector untuk sifat karakter model (mis. *evil*, *sycophancy*, halusinasi) yang dipakai untuk memantau, mencegah, dan menandai pergeseran sifat (Chen dkk. 2025).
- **Introspeksi model**: kemampuan model melaporkan keadaan internalnya secara akurat dan terhubung kausal dengan keadaan itu; diuji dengan concept injection; terbukti terbatas dan tidak andal.
- **Auto-interpretability**: memakai model bahasa untuk menulis dan menilai penjelasan unit (neuron/latent) secara otomatis (explain → simulate → score).

**Istilah tambahan (tidak dimiliki modul lain):**
- **Monosemantik**: unit yang aktivasinya pada dasarnya fungsi satu fitur.
- **Privileged basis**: basis yang dibuat istimewa oleh arsitektur (mis. nonlinearitas per elemen); residual stream tidak memilikinya.
- **Interferensi**: pencemaran keluaran fitur i oleh fitur lain lewat \(W_i\cdot W_j\ne 0\).
- **Pasangan antipodal**: dua fitur dengan arah berlawanan (\(W_j=-W_i\)) yang berbagi satu dimensi.
- **Dimensionalitas fitur**: \(D_i=\lVert W_i\rVert^2/\sum_j(\hat W_i\cdot W_j)^2\), yaitu "berapa bagian dimensi" yang dimiliki fitur i.
- **TopK SAE**: SAE yang hanya menyimpan k pra-aktivasi terbesar per token.
- **JumpReLU**: aktivasi \(z\cdot H(z-\theta)\) dengan ambang per latent, dilatih dengan straight-through estimator.
- **Shrinkage**: aktivasi fitur yang diremehkan secara sistematis akibat hukuman L1.
- **L0 (SAE)**: rata-rata jumlah latent aktif per token.
- **FVU**: *fraction of variance unexplained*, \(\sum\lVert x-\hat x\rVert^2/\sum\lVert x-\bar x\rVert^2\).
- **Loss dipulihkan**: fraksi kenaikan loss akibat ablasi yang dipulihkan saat aktivasi diganti rekonstruksi SAE.
- **Feature splitting / absorption**: fitur pecah menjadi beberapa fitur halus saat kamus diperbesar / fitur umum "bolong" karena kasus khususnya diserap fitur lain.
- **Cross-layer transcoder (CLT)**: transcoder yang fiturnya menulis ke keluaran MLP semua lapis sesudahnya.
- **Model pengganti lokal**: model pengganti (CLT) dengan attention dan normalisasi dibekukan serta error node, yang persis sama dengan model asli pada satu prompt.
- **Error node**: simpul yang mewakili bagian keluaran MLP yang tidak dijelaskan transcoder.
- **Supernode**: kelompok fitur sejenis yang digabung untuk membaca attribution graph.
- **Clamp fitur**: menjepit aktivasi fitur SAE ke nilai tertentu (mis. 10× maksimum) untuk menguji efeknya.
- **Concept injection**: menyuntikkan vektor konsep ke aktivasi untuk menguji apakah model "menyadarinya".
- **Natural Language Autoencoder (NLA)**: pasangan model verbalizer–reconstructor yang menerjemahkan aktivasi ke teks dan kembali, dilatih dengan RL.

## 15. Catatan ketidakpastian & koreksi

**Koreksi terhadap spesifikasi dan rencana:**
1. **`opts.steer` di FOUNDATION-SPEC** (`{layer, vec, alpha}`) tidak bisa memilih posisi. Lab steering butuh `start` (tambah hanya pada posisi ≥ start). Tanpa itu, steering di semua posisi termasuk prompt merusak teks lebih cepat (§4.5). Usul: `{layer, vec, alpha, start = 0}` dengan semantik "tambahkan ke `resid_pre[layer]`; layer = L berarti sebelum norm akhir".
2. **`lab-sae-mini` butuh korpus**: aset `korpus260k` dimiliki M01, sedangkan daftar aset M42 hanya `stories260k` dan `sae-fitur-publik`. Usul: tambahkan `korpus260k` ke aset M42. Alternatifnya, lab membangkitkan cerita sendiri dengan model 260K (lebih lambat, butuh paritas sampler R26).
3. **Tool di spesifikasi dan pramuka S4 §1c sudah berubah:** repo SAELens dan circuit-tracer pindah ke organisasi `decoderesearch`; Neuronpedia kini v2.27.14 (S4: v2.27.10); attribution-graphs-frontend diarsipkan; **TransformerLens 4.x menghapus `HookedTransformer`**. Ini berdampak juga ke M41: kode TL lama tidak jalan.
4. **Kepemilikan berkas uji:** OWNERSHIP hanya mencantumkan `project/llm_mini/sae.py` untuk M42. Usulan `project/tests/test_smoke_sae.py` perlu konfirmasi orchestrator.
5. Pramuka S2 §6 menulis bahwa kritik "wajib masuk M38". Itu penomoran lama; isinya kini milik M42 `s-kritik`.
6. Pramuka S2 §6 menyebut "activation oracles (alignment.anthropic.com/2025/activation-oracles/, 2025-12)". Halaman itu **tidak** dibuka riset ini. Catatan prioritas 3 Des 2026 menyebut "oracle lens", jadi "activation oracles" tidak ditulis sebagai fakta di catatan ini.

**Belum terverifikasi / perlu hati-hati:**
- Lisensi Qwen-Scope (`other: qwen` menurut pramuka S4) tidak dicek ulang hari ini. Sebelum memakai aset apa pun dari Qwen-Scope, buka model card resminya.
- Status "poster NeurIPS 2026 / ICML 2026" untuk Korznikov dkk. hanya dari hasil pencarian. Yang dicek hanya halaman arXiv (v2, 2 Nov 2026). Tanggapan LessWrong hanya dicek judul, penulis, dan tanggalnya.
- Arsitektur dan `d_model` Claude 3 Sonnet, Claude 3.5 Haiku, dan Opus 4.x tidak dipublikasikan, jadi semua angka tentang mereka adalah "dinyatakan Anthropic".
- Bentuk berbobot kepentingan suku linear \(\sum_i I_i(1-\lVert W_i\rVert^2)^2+\sum_{i\ne j}I_j(W_j\cdot W_i)^2\) ada di persamaan bergambar di paper Toy Models. Teks HTML yang terbaca hanya memuat suku interferensi tanpa bobot (\(\sum_{i\ne j}|W_i\cdot W_j|^2\)). Builder sebaiknya menampilkan versi tanpa bobot bila ragu.
- Hitungan ambang \(p^*=4I_2/(2+5I_2)\) adalah **turunan kursus ini** (dicek Monte Carlo) untuk dua solusi kandidat dengan bias tetap. Paper memakai analisis "toy model of the toy model" dengan tiga solusi dan diagram fase; angka ambangnya tidak dikutip dari paper.
- n = 4 di 3D tidak menghasilkan tetrahedron pada pengaturan lab kursus (lr 0,003, 2.000–4.000 langkah, 4 restart). Paper melaporkan garis ¾ (tetrahedron) pada pengaturan n = 400, m = 30. Jangan menjanjikan tetrahedron di lab.
- Ukuran SAE mini kursus (256 latent, 1.500 langkah) tidak menghasilkan latent mati. Angka latent mati di lab berasal dari preset kamus 2.048, k = 4.
- Korpus aset GPT-2 hanya 7.698 token, jadi contoh pengaktif teratas jauh lebih lemah daripada dasbor Neuronpedia yang memakai korpus besar. Builder boleh memperbesar korpus (cache korpus di skrip) dengan menjaga satu proses ≤ 3 menit.
- Teks lanjutan GPT-2 di aset adalah keluaran model, bukan teks pihak ketiga. Filter kata kasar membuang 0 dari 144 urutan, tetapi builder tetap wajib membaca semua contoh sebelum dikirim.
- Vektor uji steering bergantung pada float32 numpy. Greedy JS bisa menyimpang pada seri yang sangat dekat; bandingkan logit dengan toleransi.
- (verifikasi) Versi awal §5.5 menyebut bahwa tulisan GDM "A Pragmatic Vision" menjadikan Sonnet 4.5 "salah satu proxy terbaik yang tersedia". Verifikator tidak menemukannya di bagian yang dibaca, jadi detail itu dihapus. Yang sudah dicek: contoh pembuka "Steering Against Evaluation Awareness", North Star, proxy task, dan method minimalism.
- (verifikasi) Versi awal §2.7 dan §5.3 menyebut bahwa kekuatan injeksi 2 dan 4 "hampir seri sebagai yang terbaik". Pernyataan itu tidak ditemukan di halaman introspeksi, jadi diganti dengan yang sudah dicek: uji 50 konsep memakai kekuatan 2 pada lapis paling efektif.
- (verifikasi) Tanggal catatan Emotions (2 Apr 2026) dan tanggal tanggapan LessWrong (31 Okt 2026) tidak terbaca ulang. Penulis dan judulnya cocok. Kutipan "brain damage" untuk kekuatan injeksi tinggi di §2.6 juga tidak dicek ulang.
- (verifikasi) Daftar transcoder circuit-tracer di §2.5 baru dicek sebagian: PLT Gemma 3 270M–27B (PT dan IT, backend nnsight), PLT TopK Llama 3.1 8B Instruct, `max_n_logits` = 10, dan `desired_logit_prob` = 0,95. Entri Gemma-2-2B CLT 426K/2,5M, Llama-3.2-1B, Qwen3, dan GPT-OSS-20B tidak dibaca ulang.

**Koreksi dari build dan review M42 (26 Des 2026).**
- Data SAE mini: 39.971 token latih / 7.855 evaluasi (teks aset korpus260k di-encode ulang) vs riset 39.989 / 7.859 (korpus id token riset); FVU akhir tetap 0,140 (Node 0,1399; browser 0,140; Python `sae_mini.py` 1.500 langkah 0,1415).
- Ablasi rata-rata memakai rata-rata data latih: CE 5,4321 (riset memakai b_d SAE: 5,8468), sehingga "dipulihkan vs rata-rata" 90,7% (Python) / 90,9% (browser) vs riset 91,3%; vs ablasi nol 95,8% / 95,9% (riset 95,7%).
- Toy p = 0,5 adalah wilayah transisi: NumPy kursus memberi 2 pasang antipodal + 1 fitur dibuang, sapuan browser 1 pasang antipodal + 1 fitur sendiri; halaman menyebutnya campuran dan tidak lagi menulis "geometrinya sama" untuk p ini. Loss toy p = 0,05: NumPy 0,00145, browser 0,00155–0,00158 (evaluasi ulang dengan sampel sendiri) vs riset 0,00136. 3D n = 8, p = 0,2 tidak selalu antiprisma pada seed kursus; p = 0,1 andal (ΣD 2,978) dan jadi bawaan lab.
- **LM menerapkan `steer.layer` di akhir blok layer (= `resid_pre[layer+1]`)**, bukan di `resid_pre[layer]` seperti usul §7.5/§15. Lab memakai layer = l − 1 (paritas persis dengan NumPy: ‖v‖ 1,2246, P(happy) 0,054 → 0,167) dan hanya menawarkan lapis 1–5. Kini tercatat di JSDoc `model.run`.
- Fakta baru yang diverifikasi builder: Gao dkk. 2024 (arXiv 2406.04093 HTML) menekan latent mati dengan encoder berinisialisasi transpos decoder + suku AuxK, "only 7% of latents are dead" pada autoencoder 16 juta latent; Zoom In (distill.pub) neuron 4e:55 InceptionV1 menyala untuk wajah kucing, bagian depan mobil, dan kaki kucing; contoh absorption Chanin dkk. ('math' → 'algebra', 'geometry'). Kutipan "brain damage" (§2.6, belum dicek ulang) tidak dipakai. Contoh "semua posisi α = −4 → a little boy named Maan" hanya berlaku untuk prompt "Once upon a time".
- Lab tambahan di luar spesifikasi: `lab-dua-fitur` (kalkulator ambang p* = 4I₂/(2+5I₂), dicek Monte Carlo). Label 75 unit aset `sae-fitur-publik` adalah tafsiran builder (45 latent acak: 12 jelas/18 sebagian/15 tidak; 10 neuron: 0/5/5).
- Review (62 fakta, 2 salah): "15 tidak bisa ditafsirkan (10 di antaranya ≤ 5 aktivasi)" menjadi 6 (angka 10 adalah hitungan dari seluruh 45 latent acak); petunjuk graf atribusi p = 0,537 menjadi 0,538 (e^2,5/(e^2,5 + e^1,5 + 6) = 0,53752). Perapian lain: batas klaim geometri p = 0,5, penjelasan kuis α = 6 (6 × 1,2246/7,686 ≈ 0,96), label klaim resmi untuk pemantauan white-box Anthropic. Orchestrator menambah tautan glosarium Straight-through estimator (M38), definisi geometric median, keterangan "dievaluasi ulang di browser" pada readout loss toy, dan menyelaraskan docstring `toy_superposition.py` dan `sae_mini.py`.

### Log verifikasi (24 December 2026)

Verifikator independen. Sumber dibuka lewat PyPI JSON, GitHub API, Hugging Face API, arXiv API, dan `tools/fetch-text.mjs`. Signature diperiksa dengan `inspect` pada sae-lens 6.59.1 terpasang, tanpa menulis apa pun ke venv itu. Hitungan diulang dengan Python (`.work/scratch/verifikasi-M42/`). Video dicek dengan `tools/yt-verify.mjs`.

| klaim | verdict | sumber | perubahan |
|---|---|---|---|
| sae-lens 6.59.1: PyPI 2026-12-22, MIT, Python ≥ 3.10 < 4.0, `transformer-lens<5.0.0,>=3.0.0`, `transformers<6.0.0,>=4.38.1` | benar | pypi.org/pypi/sae-lens/json | — |
| Signature `SAE.from_pretrained(...)`; tuple lewat `from_pretrained_with_cfg_and_sparsity` | benar | `inspect.signature`, sae-lens 6.59.1 terpasang | — |
| 171 rilis di direktori; `gpt2-small-res-jb` = 13 SAE | benar | `get_pretrained_saes_directory()` | — |
| transformer-lens 4.5.0 (2026-12-06, MIT, `transformers<5.24,>=5.9.0`); ImportError `HookedTransformer`; default `enable_compatibility_mode` | benar | PyPI JSON + introspeksi | — |
| SAE `jbloom/GPT2-Small-SAEs-Reformatted` lapis 8: MIT, lastModified 2024-08-02, 151.096.640 byte, isi `cfg.json` (24.576; L1 8e-5; lr 4e-4; 300 juta token; konteks 128; geometric_median) | benar | HF API + cfg.json | — |
| Parameter SAE 37.774.080 / 33.088; float32 151.096.320 byte | benar | Python | — |
| circuit-tracer v0.5.5 (2026-11-25, MIT); Neuronpedia v2.27.14 (2026-12-24 01:59 UTC, Apache-2.0); interp-engine v1.20.4 (2026-12-22, Apache-2.0); attribution-graphs-frontend diarsipkan (push 2025-03-27) | benar | GitHub API | lisensi attribution-graphs-frontend diisi (MIT) |
| nnsight 0.8.4, lisensi | benar (MIT); sebelumnya hanya bersumber pramuka | PyPI JSON | lisensi dan tanggal diisi di §5.4 |
| Gemma Scope 2: 19 Des 2025; 270M–27B; ±110 PB; > 1 triliun parameter; "largest ever open-source release…"; CC-BY-4.0 | benar | blog deepmind.google + HF API | — |
| Qwen-Scope 2605.11887 (12 Mei 2026; Deng dkk.; 14 kelompok SAE; 7 varian Qwen3/Qwen3.5, dense dan MoE) | benar | arXiv API | — |
| Toy Models 2209.10652; notebook resmi MIT | benar (arXiv v1 21 Sep 2022; situs 14 Sep 2022) | arXiv API + GitHub API | — |
| Bricken 2023: MLP 512 neuron, 8 miliar titik data, 1×–256×, "Just 512 neurons…", A/1: 168 mati / 292 ultralow, 79% loss dipulihkan | benar | transformer-circuits.pub/2023/monosemantic-features | — |
| Templeton 2024: 1M/4M/34M; L0 < 300; ≥ 65% varians; mati ≈ 2/35/65% (10⁷ token); Golden Gate 10×; kutipan "feature sensitivity" | benar | transformer-circuits.pub/2024/scaling-monosemanticity | — |
| Gao 2024: 16 juta latent, 40 miliar token, sedikit latent mati | benar | arXiv API | — |
| Gated "half as many firing features"; JumpReLU 2407.14435; Gemma Scope (2B, 9B, sebagian 27B) | benar | arXiv API | — |
| Transcoder: Dunefsky, Chlenski, Nanda; 120M/410M/1,4B; "at least on par with SAEs" | benar | arXiv API | — |
| Circuit tracing: CLT 300K–10M (18L) / 300K–30M (Haiku); ±50%; logit 95% massa, maks 10; attention dan penyebut normalisasi dibekukan; pangkas 10× simpul / 20% perilaku; QK tidak tercakup | benar | …/2025/attribution-graphs/methods.html | — |
| Biology: Dallas → Texas → Austin; tukar → Sacramento, Atlanta, Victoria, Beijing, Constantinople | benar | …/2025/attribution-graphs/biology.html | — |
| circuit-tracer README: "relatively limited GPU resources" (Colab 15 GB); PLT Gemma 3; Llama 3.1 8B Instruct | benar (daftar dicek sebagian) | README raw GitHub | catatan backend nnsight di §5.4 |
| ActAdd (20 Agu 2023; LLaMA-3, OPT; satu pasang data) dan CAA (9 Des 2023; Llama 2 Chat) | benar | arXiv API | — |
| Persona vectors 2507.21509 (29 Jul 2025; Chen, Arditi, Sleight, Evans, Lindsey) | benar | arXiv API | — |
| Assistant axis: blog 19 Jan 2026; arXiv 2601.10387 | benar; paper v1 15 Jan 2026 dengan judul berbeda dari blog | anthropic.com + arXiv API | metadata paper ditambahkan di §2.6, §6, §13 |
| AxBench, sparse probing, Heap dkk., Dead Salmons, weight-sparse, Open Problems: ID, tanggal, kutipan | benar | arXiv API | — |
| Korznikov 2602.14111: v1 15 Feb, v2 2 Nov 2026; 9% / 71%; 0,87/0,90; 0,69/0,72; 0,73/0,72 | benar | arXiv API (abstrak penuh) | — |
| Arora 2601.22594 (≈ 10² neuron; kota → negara bagian → ibu kota); Joshi 2602.16698 ("remain largely unverifiable") | benar | arXiv API | — |
| Introspeksi: 29 Okt 2025; ≈ 2/3 kedalaman; 0/100 false positive; helpful-only; "does not strongly correlate"; vektor acak 9/100 pada norma setara kekuatan 8; kutipan caveat | benar | transformer-circuits.pub/2025/introspection | — |
| Introspeksi: kutipan "about 20% of trials" | salah kutip; teks asli "about 20% of the time", untuk Opus 4.1 dan 4 | idem | §2.7 diperbaiki |
| Introspeksi: vektor konsep = "selisih aktivasi dua prompt" | kurang tepat; itu hanya contoh all caps, sedangkan 50 vektor konsep = satu contoh positif dibandingkan rata-rata banyak prompt | idem | §2.7 diperbaiki |
| Introspeksi: "kekuatan 2 dan 4 hampir seri terbaik" | tidak terverifikasi | idem | §2.7 dan §5.3 diganti dengan yang dicek; dicatat di atas |
| NLA: 7 Mei 2026; AV/AR dilatih RL; audit Claude Opus 4.6; "unverbalized evaluation awareness"; confabulation diakui | benar | transformer-circuits.pub/2026/nla | — |
| Global workspace: 6 Jul 2026; Gurnee dan Sofroniew; mengilhami Jacobian, template, dan oracle lens | benar | …/2026/workspace + priorities-update | — |
| Priorities update: 3 Des 2026, Jack Lindsey; 6–18 bulan; Claude Mythos 5.2; GPT-6 Astra vs GPT-5.6 Sol; komponen asli; "currently employed in our production monitoring pipelines"; "not yet reliable enough…"; "has proven difficult" | benar | transformer-circuits.pub/2026/priorities-update | — |
| GDM: negative results (26 Mar 2025) dan pragmatic vision (1 Des 2025; pivot, North Star, proxy task, method minimalism) | benar | alignmentforum.org | — |
| GDM: "Sonnet 4.5 sebagai salah satu proxy terbaik" | tidak terverifikasi | idem | dihapus dari §5.5, diganti contoh proxy task yang dicek |
| 9 ID video (5 dipilih + 4 cadangan): judul, kanal, durasi, tanggal | benar (semua `ok: true`, embeddable) | `tools/yt-verify.mjs` | — |
| Hitungan: p* (4/7; 0,444; 0,16); loss 0,10417/0,08333 dan 0,11/0,12 (Monte Carlo 1 juta sampel); softmax graf atribusi (0,7241; 0,1486; 0,5839; 0,3463; 0,5375); loss dipulihkan 95,7%/91,3%; rasio steering 0,96; kosinus antiprisma | benar | Python (`num_check.py`) | — |
| Vektor uji `paritas_sae` (loss, rec, L1, L0, gbe, gbd, ∂L/∂W_e[1][0]) dihitung ulang dari sidecar | benar (cocok sampai 1e-8) | Python | — |
| Reproduksi toy model dengan kode §4.2 (n5 m2 p 0,05 dan 0,3; n8 m3 p 0,1 dan 0,3) | benar: geometri, D, bias, dan kosinus identik; loss dalam ±7% karena seed evaluasi berbeda | Python (`toy_rerun.py`) | — |
| Neuron 2549 aktif 38,4% (G1); rentang neuron 4,8–64,1%; kelompok padat 18–29% | benar | sidecar `fitur_gpt2_res8` | — |

### Fakta lintas modul
- TransformerLens 4.x (4.5.0) menghapus `HookedTransformer`: impor memicu ImportError "Use TransformerBridge.boot_transformers(name), then enable_compatibility_mode()…"; bahkan `hasattr(transformer_lens, "HookedTransformer")` memicu ImportError; pengganti `transformer_lens.model_bridge.TransformerBridge.boot_transformers("gpt2")` + `enable_compatibility_mode()` (fold_ln, center_writing_weights, center_unembed default True) — introspeksi venv sekali-pakai [mesin], 2026-12-24
- sae-lens 6.59.1 (PyPI 2026-12-22, MIT): `SAE.from_pretrained(release, sae_id, device='cpu', dtype='float32', force_download=False, converter=None, fold_W_dec_norm=False)` mengembalikan hanya SAE; tuple (sae, cfg, sparsity) lewat `from_pretrained_with_cfg_and_sparsity`; direktori 171 rilis — introspeksi [mesin], 2026-12-24
- Venv sekali-pakai untuk M41/M42: `uv pip install sae-lens==6.59.1 --extra-index-url https://download.pytorch.org/whl/cpu --index-strategy unsafe-best-match` me-resolve transformer-lens 4.5.0 + transformers 5.23.0 + torch 2.16.0+cpu dan berjalan di mesin kursus — [mesin], 2026-12-24
- Repo SAELens dan circuit-tracer kini di organisasi `decoderesearch` (URL lama dialihkan); Neuronpedia v2.27.14 (2026-12-24, Apache-2.0); circuit-tracer v0.5.5 (2026-11-25, MIT); interp-engine v1.20.4 (2026-12-22, Apache-2.0); anthropics/attribution-graphs-frontend diarsipkan — GitHub API, 2026-12-24
- SAE `jbloom/GPT2-Small-SAEs-Reformatted` lapis 8 `hook_resid_pre`: MIT, d_sae 24.576 (ekspansi 32), L1 8e-5, lr 4e-4, 300 juta token OpenWebText, konteks 128; `sae_weights.safetensors` 151.096.640 byte = 37.774.080 parameter float32 + header — HF API + cfg.json + unduhan, 2026-12-24
- SAE GPT-2 lapis 8 pada 7.698 token lanjutan GPT-2 (TransformerBridge mode kompatibilitas): L0 rata-rata 64,4, FVU 0,154; residual tersentral (rata-rata antar-dimensi 3,8e-8); input HF mentah wajib dikurangi rata-rata per token — dijalankan [mesin], 2026-12-24
- Toy model of superposition (n = 5, m = 2, kepentingan 0,9^i): p = 1 → 2 fitur; p = 0,3 → 2 pasang antipodal; p ≤ 0,1 → pentagon (cos ≈ 0,31/−0,81, b ≈ −0,24); n = 8, m = 3, p ≤ 0,2 → antiprisma persegi (D ≈ 3/8) — dijalankan [mesin], 2026-12-24
- Konfigurasi notebook resmi Toy Models: 5 fitur, 2 dimensi, 10 instance, kepentingan 0.9**i, kepadatan 20**-linspace(0,1,10), xavier_normal, AdamW lr 1e-3, batch 1024, 10.000 langkah; repo MIT — github.com/anthropics/toy-models-of-superposition, 2026-12-24
- stories260K: norma rata-rata `resid_pre[l]` (cerita 0 korpus260k, tanpa BOS) lapis 0…5 = 1,98 / 3,53 / 5,12 / 6,99 / 9,58 / 12,78 — dijalankan [mesin], 2026-12-24
- SAE TopK-8 64 → 256 pada `resid_pre[3]` stories260K (1.500 langkah): FVU 0,140, loss dipulihkan 95,7% vs ablasi nol (CE 1,2775 → 1,6752); latent hampir semua identitas token — smoke [mesin], 2026-12-24
- Anthropic "Interpretability team priorities update" (Jack Lindsey, 3 Des 2026): fokus white-box monitoring, root-cause, mechanistic localization pada komponen asli (neuron, attention head) alih-alih model pengganti jarang; metode white-box (NLA, oracle lens) dipakai di pipeline produksi tetapi "not yet reliable enough to serve as a primary line of defense"; menyebut Claude Mythos 5.2 lebih mampu memecahkan soal tanpa verbalisasi dan laporan OpenAI bahwa CoT GPT-6 Astra kurang monitorable daripada GPT-5.6 Sol — transformer-circuits.pub/2026/priorities-update, 2026-12-24
- GDM menurunkan prioritas riset SAE fundamental (26 Mar 2025; SAE kalah dari linear probe untuk deteksi niat berbahaya OOD) dan beralih ke "pragmatic interpretability" (1 Des 2025) — alignmentforum.org, 2026-12-24
- Introspeksi (Lindsey, 29 Okt 2025): Claude Opus 4.1 mendeteksi concept injection ±20% percobaan pada lapis (≈ 2/3 kedalaman) dan kekuatan terbaik; 0/100 false positive pada model produksi; "highly unreliable" — transformer-circuits.pub/2025/introspection, 2026-12-24
- NLA (7 Mei 2026): verbalizer + reconstructor dilatih RL untuk merekonstruksi aktivasi residual; dipakai dalam audit pra-rilis Claude Opus 4.6 ("unverbalized evaluation awareness"); confabulation diakui — transformer-circuits.pub/2026/nla, 2026-12-24
- Gemma Scope 2 (19 Des 2025): SAE + transcoder setiap lapis semua Gemma 3 (270M–27B), skip- dan cross-layer transcoder, Matryoshka; ±110 PB data, > 1 triliun parameter dilatih; lisensi bobot SAE CC-BY-4.0 — deepmind.google blog + HF API, 2026-12-24
- Attribution graph (Ameisen dkk. 2025): tepi \(A_{s\to t}=a_s w_{s\to t}\) pada model pengganti lokal (attention dan normalisasi dibekukan, error node); pemangkasan ≈ 10× simpul dengan kehilangan ≈ 20% perilaku; graf memuaskan untuk ±25% prompt (Lindsey dkk. 2025) — transformer-circuits.pub/2025/attribution-graphs, 2026-12-24
