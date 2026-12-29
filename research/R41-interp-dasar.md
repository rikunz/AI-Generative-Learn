# R41 — Interpretability I: Lens, Probing, Patching & Circuit
> Riset swarm • Tanggal: 2026-12-24 • Modul: modules/m41-interp-dasar/ • Status: final

## 0. Ringkasan untuk builder

Semua angka di bawah berasal dari inferensi CPU yang benar-benar dijalankan pada 24 Des 2026 (skrip di `.work/scratch/riset-M41/py/`, data di sidecar `research/data/R41-interp-dasar.json`), kecuali yang diberi sumber paper.

1. **Model 260K adalah meja bedah yang cukup.** Logit lens, direct logit attribution (DLA), ablasi head, activation patching, dan probe semuanya memberi hasil yang jelas pada stories260K. Implementasi acuan R41 cocok dengan kelas GPT R13 sampai |Δlogit| ≤ 1,7·10⁻⁵ dan dengan angka R01/R13 ("Once upon a time" → `,` 0,9688).
2. **Aha logit lens:** untuk "Lily was very happy because", peluang ` she` di posisi akhir naik bertahap 0 → 0 → 0,050 → 0,205 → 0,259 → 0,576 (embedding, sesudah blok 0…4), peringkatnya 96 → 9 → 3 → 2 → 1 → 1. Prediksi tidak muncul tiba-tiba di layer terakhir.
3. **Jebakan layer awal yang terukur:** karena unembedding = embedding (tied), lens di titik embedding menebak *token input itu sendiri* pada 1.289 dari 1.289 token korpus uji (100%). Baris pertama tabel lens bukan "prediksi"; ia cermin input.
4. **DLA eksak untuk RMSNorm** bila skala norm akhir dibekukan: 11 komponen (embedding + 5 attention + 5 MLP) berjumlah tepat 1,42001 = selisih logit ` she` − ` he`. Attention lapis 4 menyumbang +2,369 (head 4.2 sendiri +1,239), MLP lapis 4 −1,143.
5. **Aha patching:** pasangan bersih/rusak "Lily …" vs "Tim was very happy because" berbeda satu token. Menambal residual dari run bersih memulihkan metrik 100% hanya di posisi nama untuk lapis 0–2, dan hanya di posisi akhir sesudah blok 4. Informasi gender berpindah ke posisi akhir **di lapis 4** (attention lapis 4 di posisi akhir memulihkan 0,958; head 4.2 saja 0,713). Pada pasangan "…named Lily/Tim. One day," perpindahan terjadi di lapis 2 (head 2.6: 0,762).
6. **Aha ablasi:** terhadap loss korpus, semua 40 head kecil (ablasi nol: median Δloss 0,0076 nat, maksimum 0,047). Terhadap perilaku spesifik, segelintir head menentukan: nol-kan 4.2 → p(` she`) 0,576 → 0,340; nol-kan 4.2 dan 4.0 → prediksi **berbalik** ke ` he` (0,396 vs 0,216). "Penting" selalu berarti "penting untuk metrik apa".
7. **Pembanding ablasi mengubah peringkat:** head 0.1 memberi Δloss 0,008 (nol), 0,020 (rata-rata), 0,034 (resample). Median resample (0,017) dua kali median nol. Jadi "nol" bukan pembanding netral.
8. **Deliverable 3 terjawab: stories260K tidak punya induction head.** Skor induction maksimum 0,016 (40 head); loss ulangan kedua sekuens acak hanya turun 12,07 → 11,85 nat; tiga uji ketahanan (rentang token, panjang 20, kata berspasi) memberi skor maksimum ≤ 0,060. Ia punya head previous-token (3.6: 0,739). Lab induction memakai GPT-2 small (praterhitung) + checkpoint Pythia-14m (aset `checkpoint-training` dari M16); panel 260K tetap ditampilkan sebagai kontras "tidak ada".
9. **GPT-2 small (aset `gpt2-induction`):** induction head 5.5 (0,941), 6.9 (0,931), 7.10 (0,921), 5.1 (0,917), 7.2 (0,851); previous-token 4.11 (0,989); duplicate-token 3.0 (0,677). Loss ulangan kedua jatuh 12,32 → 0,42 nat. TransformerLens 3.9.0, TransformerLens 4.5.0, dan HF transformers 5.27.1 memberi angka sama (sekuens pertama: 5.5 = 0,9394).
10. **Skor pola ≠ kepentingan kausal:** ablasi rata-rata per head pada GPT-2 paling merusak di head 0.3 (+0,732 nat) dan 5.1 (+0,683); head 5.5 (skor pola tertinggi) tidak masuk delapan besar. Induction head saling mencadangkan.
11. **Pythia-14m sepanjang training (data R16):** head 3.3 berskor 0,013 di langkah 1.000 lalu 0,765 di langkah 2.000 (2,1 → 4,2 miliar token); loss ulangan kedua 12,65 → 7,74 → 1,84. Jendela ini sejalan dengan "2.5e9 to 5e9 token window" Olsson dkk. 2022.
12. **Probe + tugas kontrol:** probe "token berada di dalam kutipan" pada residual 260K. Selektivitas (akurasi uji asli − akurasi uji kontrol) negatif di embedding (−0,062) karena embedding menyandikan identitas token (tugas kontrol 0,898), lalu positif di lapis akhir (+0,109 dan +0,096). Probe MLP 256 unit menghafal tugas kontrol sampai 0,997 → selektivitas −0,155. Baseline mayoritas uji 0,829 wajib selalu tampil.
13. **Dari korelasi ke pemakaian:** menghapus arah beda-rata-rata "di dalam kutipan" di residual sesudah blok 2 menaikkan loss token penutup kutipan 0,872 → 1,572 nat; menghapus arah acak: 0,844. Probe saja tidak membuktikan pemakaian; intervensi ini yang membuktikan.
14. **Koreksi API besar (wajib dibaca builder):** TransformerLens 4.0.0 (21 Sep 2026) **menghapus** `HookedTransformer`; jalur resminya kini `TransformerBridge.boot_transformers(name)` + `enable_compatibility_mode()`. TransformerLens 4.5.0 meminta `transformers<5.24` (bentrok dengan pin kursus 5.27.1), sedangkan TransformerLens 3.9.0 masih punya `HookedTransformer` dan dry-run di venv bersama hanya menambah 16 paket. nnsight 0.8.0 (16 Okt 2026) men-deprecate `LanguageModel`; penggantinya `TransformersModel(repo, task="text-generation")`.
15. **Lensa 2026:** Anthropic memperkenalkan Jacobian lens (6 Jul 2026), penerus logit lens dan tuned lens: \(\mathrm{lens}_l(h)=\mathrm{unembed}(J_l h)\) dengan \(J_l\) rata-rata Jacobian; versi J++ (Okt 2026). Demo resmi di Neuronpedia.
16. **Kebutuhan library `LM` yang belum ada di FOUNDATION-SPEC §3.2:** titik tangkap dan tambal **per head** `z[l]` (T × H × 8), skala RMSNorm akhir untuk DLA, dan patch dari cache run lain (untuk ablasi resample dan patching per head). `opts.ablate` sudah mendukung ablasi head mode nol/rata-rata, tetapi tidak menyebut distribusi asal rata-rata (lab memakai rata-rata korpus uji). Tanpa tambahan ini mode resample di `lab-ablasi-head` dan mode per head di `lab-patching` tidak bisa dibangun.
17. **Lab paling bernilai:** `lab-patching` (peta panas 6 × 10 yang memperlihatkan "lompatan" informasi dari posisi nama ke posisi akhir) dan `lab-ablasi-head` dengan dua metrik berdampingan (loss korpus vs p(` she`)).
18. **Jebakan terbesar:** (a) menyimpulkan "head ini tidak penting" dari satu metrik; (b) mengira baris embedding logit lens adalah prediksi; (c) membaca akurasi probe tanpa baseline mayoritas dan tanpa tugas kontrol; (d) menyalin tutorial `HookedTransformer` lama ke TransformerLens 4.x (ImportError).

## 1. Urutan pengajaran yang direkomendasikan

| # | Anchor | Isi | Lab / gambar | Menit |
|---|---|---|---|---|
| 0 | (pembuka) | pertanyaan pemandu "punya semua bobot, mengapa belum paham?"; peta anatomi dengan semua segmen disorot tipis; janji "tiga pertanyaan per metode" | — | 5 |
| 1 | `s-kenapa-interp` | sains, debugging, keselamatan; mechanistic interpretability vs melihat peta attention; tabel "apa yang dihitung / boleh disimpulkan / tidak boleh" yang terisi bertahap sepanjang modul | G6 (versi kosong) | 10 |
| 2 | `s-ruang-residual` | residual stream sebagai jumlah kontribusi; dekomposisi per sublayer dan per head; basis tidak istimewa; norma tumbuh 1,96 → 13,12 | G1, `lab-geometri-residual-3d` | 20 |
| 3 | `s-logit-lens` | logit lens, DLA (penurunan eksak), tuned lens, Jacobian lens; jebakan layer awal dan tied embedding | G2, `lab-logit-lens` | 25 |
| 4 | `s-analisis-head` | membaca pola attention dengan pertanyaan yang tepat: dari posisi mana, ke mana, skor prev-token/induction, sink BOS; pola ≠ kontribusi | (pola head 4.2 dan 4.0 di `lab-patching`) | 15 |
| 5 | `s-ablasi` | nol, rata-rata, resample; mengapa pembanding penting; self-repair | G3, `lab-ablasi-head` | 20 |
| 6 | `s-patching` | denoising vs noising; metrik ternormalisasi; per posisi, per komponen, per head; causal tracing; STR vs noise Gaussian; sekilas path dan attribution patching | G4, `lab-patching` | 30 |
| 7 | `s-probing` | linear probe; korelasi vs pemakaian; tugas kontrol dan selektivitas; kapasitas probe; uji kausal arah | `lab-probing` | 20 |
| 8 | `s-induction-head` | [A][B]…[A]→[B]; previous-token head + induction head; skor; fase pembentukan selama training; 260K tidak punya | G5, `lab-induction` | 20 |
| 9 | `s-sirkuit` | definisi sirkuit; studi kasus IOI di GPT-2 small (26 head, 7 kelas); kriteria faithfulness/completeness/minimality; kritik | (tabel IOI) | 15 |
| 10 | `s-tool-interp` | TransformerLens 4.x vs 3.x, nnsight, CircuitsVis, Neuronpedia, pyvene; menulis hook sendiri (`project/llm_mini/hooks.py`) | kartu fungsi | 10 |
| 11 | `s-batas-metode` | G6 lengkap: korelasional vs kausal; empat miskonsepsi; tautan ke M42 | G6 | 5 |

**Alasan urutan.** Residual stream dulu karena semua metode lain membaca atau menulis ke sana. Logit lens dan DLA sebelum ablasi karena keduanya murah dan korelasional, sehingga kontras dengan metode kausal (ablasi, patching) terasa. Ablasi sebelum patching karena patching adalah "ablasi dengan pembanding yang dipilih cermat". Probing sesudah patching supaya pembaca sudah punya alat kausal untuk menguji temuan probe (uji arah §2.7). Induction head dan sirkuit di akhir karena memakai semua alat sebelumnya. Total ±195 menit sesuai spesifikasi.

**Tambahan (dengan alasan):** satu kotak "Lensa 2026" di akhir `s-logit-lens` (Jacobian lens) karena pembaca akan menemuinya di Neuronpedia; satu kotak "Mengapa TransformerLens tutorial lama gagal" di `s-tool-interp` karena API berubah besar pada September 2026. Tidak ada anchor wajib yang hilang.

## 2. Penjelasan konsep inti

Notasi seluruh modul: \(T\) panjang sekuens, \(d\) dimensi residual (260K: 64; GPT-2 small: 768), \(L\) jumlah blok (260K: 5), \(H\) head per blok (260K: 8, dimensi head 8, 4 KV head/GQA), \(V\) ukuran vocabulary (260K: 512). \(x_l^{(t)}\) = residual di posisi \(t\) *sebelum* blok \(l\) (nama TransformerLens: `blocks.l.hook_resid_pre`); \(x_L\) = residual sesudah blok terakhir.

### 2.1 Untuk apa membuka model (`s-kenapa-interp`)

**Intuisi.** Kita memegang setiap bobot dan bisa mencatat setiap aktivasi, tetapi angka mentah itu tidak memberi tahu *algoritma* apa yang dijalankan model. Situasinya mirip memegang biner program tanpa kode sumber: semua bit terlihat, logikanya tidak.

**Definisi.** *Mechanistic interpretability* adalah upaya merekayasa balik komputasi jaringan menjadi komponen dan mekanisme yang bisa dipahami manusia, lalu menguji penjelasan itu secara kausal. Bedanya dengan "melihat peta attention": peta attention hanya menunjukkan *ke mana* sebuah head membaca; ia tidak menunjukkan *apa* yang ditulis head itu, *apakah* tulisan itu dipakai, atau *apa yang terjadi* bila head itu diubah.

**Tiga alasan praktis.**
1. *Sains:* menjawab "bagaimana model melakukan X?" (contoh M41: bagaimana stories260K tahu harus menulis ` she` sesudah "Lily").
2. *Debugging:* menemukan komponen penyebab perilaku salah (contoh: head yang membawa informasi nama yang keliru).
3. *Keselamatan:* audit perilaku yang tidak terlihat dari keluaran (rinciannya milik M43; fitur dan attribution graph milik M42).

**Disiplin modul ini.** Setiap metode diperkenalkan dengan tiga pertanyaan: *apa yang dihitung*, *apa yang boleh disimpulkan*, *apa yang tidak boleh*. Tabel G6 diisi bertahap dan lengkap di `s-batas-metode` (§2.11).

### 2.2 Residual stream sebagai ruang kerja (`s-ruang-residual`)

**Intuisi.** Residual stream adalah papan tulis bersama. Embedding menulis isi awal; setiap attention dan MLP membaca papan (lewat norm), lalu *menambahkan* tulisannya. Tidak ada yang menghapus; yang ada hanya penjumlahan. (Dasar residual dan norm ada di M12 `s-residual`; di sini kita memakainya sebagai alat bedah.)

**Definisi formal (pre-norm, gaya Llama/stories260K).**
$$x_0 = E[\text{token}],\qquad x_{l}' = x_l + \mathrm{Attn}_l(\mathrm{norm}(x_l)),\qquad x_{l+1} = x_l' + \mathrm{MLP}_l(\mathrm{norm}(x_l')).$$
Karena tiap langkah hanya menambah, residual akhir adalah **jumlah semua kontribusi**:
$$x_L \;=\; x_0 \;+\; \sum_{l=0}^{L-1} a_l \;+\; \sum_{l=0}^{L-1} m_l,\qquad a_l=\mathrm{Attn}_l(\cdot),\; m_l=\mathrm{MLP}_l(\cdot).$$
Keluaran attention pun bisa dipecah per head. Bila \(z_{l,h}\in\mathbb{R}^{8}\) adalah keluaran head \(h\) (bobot attention × value), dan \(W_O^{(l)}\) dipotong menjadi blok kolom \(W_O^{(l,h)}\in\mathbb{R}^{d\times 8}\):
$$a_l = W_O^{(l)}\,[z_{l,0};\dots;z_{l,H-1}] = \sum_{h} W_O^{(l,h)} z_{l,h}.$$
Jadi \(x_L = x_0 + \sum_{l,h} W_O^{(l,h)} z_{l,h} + \sum_l m_l\): untuk 260K itu 1 + 40 + 5 = 46 suku.

**Basis yang tidak istimewa.** Elhage dkk. 2021 menulis bahwa residual stream adalah "communication channel" yang "deeply linear" dan tidak punya *privileged basis*: tidak ada alasan arsitektural bagi sebuah fitur untuk sejajar dengan satu sumbu koordinat (berbeda dengan neuron MLP sesudah aktivasi nonlinear). Akibat praktis: jangan menafsirkan "dimensi ke-17 residual" sebagai konsep; yang bermakna adalah **arah** (kombinasi linear), misalnya arah unembedding sebuah token atau arah hasil probe (§2.7).

**Contoh angka (stories260K, "Lily was very happy because", rata-rata atas 10 posisi) [dijalankan].** Norma residual: embedding 1,96 → sesudah blok 0: 4,22 → 5,99 → 7,63 → 10,58 → sesudah blok 4: 13,12. Norma tumbuh hampir 7×; karena itulah setiap sublayer membaca lewat RMSNorm dan karena itulah lab 3D menormalkan vektor sebelum diproyeksikan (§7.2). Kosinus antara residual (sesudah bobot norm akhir) di posisi terakhir dan baris unembedding token yang akhirnya diprediksi (` she`) naik 0,108 → 0,304 → 0,339 → 0,356 → 0,360 → 0,387: representasi bergeser sedikit demi sedikit ke arah token yang akan diprediksi.

**Contoh hitung tangan (d = 2, untuk prosa).** \(x_0=(1{,}0;\,0)\); attention lapis 0 menulis \((0;\,0{,}5)\); MLP lapis 0 menulis \((0{,}2;\,-0{,}1)\). Maka \(x_1=(1{,}2;\,0{,}4)\). Bila arah unembedding token target \(w=(0;\,1)\), kontribusi masing-masing ke logit (tanpa norm) adalah 0, 0,5, dan −0,1, totalnya 0,4: setiap penulis bisa ditagih bagiannya. Itulah DLA (§2.3).

**Miskonsepsi.** "Tiap layer menyerahkan hasil olahan sepenuhnya ke layer berikutnya." Yang diteruskan adalah papan berisi *semua* tulisan sebelumnya, termasuk embedding asli; buktinya, patching residual di posisi nama lapis 0–2 memulihkan 100% metrik (§2.6) karena informasi nama masih utuh di posisi itu.

### 2.3 Logit lens, DLA, tuned lens, dan Jacobian lens (`s-logit-lens`)

**Intuisi.** Model hanya "berbicara" di ujung: residual akhir dinormalkan lalu dikalikan unembedding. Logit lens bertanya: *bagaimana kalau kita memaksa model berbicara lebih awal?* Ambil residual di tengah, perlakukan seolah-olah sudah residual akhir.

**Definisi (nostalgebraist, 31 Agustus 2020, LessWrong/Alignment Forum, pada GPT-2).**
$$\mathrm{LogitLens}(x_l) \;=\; W_U\,\mathrm{norm}_{\text{akhir}}(x_l),\qquad p_l=\mathrm{softmax}(\mathrm{LogitLens}(x_l)).$$
Untuk stories260K (RMSNorm, tanpa bias, \(W_U = W_E\) tied):
$$\mathrm{norm}_{\text{akhir}}(x) = g\odot\frac{x}{s(x)},\qquad s(x)=\sqrt{\tfrac{1}{d}\textstyle\sum_i x_i^2+\varepsilon},\;\varepsilon=10^{-5}.$$
Di lapis terakhir lens identik dengan logit model (selisih terukur 0,0). Sumber asli menyebutnya "lens" karena hanya satu cara membaca: "The logit lens show us some of what is going on, not all of it."

**Contoh angka (stories260K) [dijalankan].** P(token target di posisi terakhir) per titik baca (embedding, sesudah blok 0…4):

| prompt (target) | embed | b0 | b1 | b2 | b3 | b4 (= model) |
|---|---|---|---|---|---|---|
| "Lily was very happy because" (` she`) | 0,0000 | 0,0000 | 0,0498 | 0,2048 | 0,2591 | 0,5756 |
| peringkat ` she` | 96 | 9 | 3 | 2 | 1 | 1 |
| "Once upon a time, there was a little kid named Lily. One day," (` Lily`) | 0,0000 | 0,0000 | 0,0044 | 0,0740 | 0,2614 | 0,6116 |
| "Once upon a time" (`,`) | 0,0000 | 0,0000 | 0,0001 | 0,6644 | 0,8874 | 0,9688 |

Angka "Once upon a time" cocok dengan R12 (0,664; 0,887; 0,969). Top-1 lens di posisi terakhir prompt pertama: ` because`→ token `se` sendiri (embed, b0), lalu ` it` (b1, b2), ` she` (b3, b4).

**Jebakan layer awal (terukur).** Pada model tied, jalur langsung embedding → unembedding memberi logit \(g\odot e_t/s \cdot e_{t'}\); untuk \(t'=t\) nilainya besar, sehingga lens di titik embedding hampir selalu menebak token input itu sendiri. Pada korpus uji (1.289 token) hal ini terjadi **100%**; sesudah blok 0 pun sebagian besar posisi masih menebak dirinya sendiri (tabel §7.1). Elhage dkk. 2021 menyebut suku \(W_U W_E\) sebagai "direct path" yang hanya bisa menyumbang statistik bigram. Jadi baris awal tabel lens adalah *cermin input*, bukan pikiran model.

**Jebakan lain.** (a) Logit lens "often brittle" (Belrose dkk. 2023, abstrak): pada sebagian model lapis tengah tidak memakai basis yang sama dengan lapis akhir sehingga lens menipu. (b) Pada model multibahasa, lens bisa menampilkan token bahasa Inggris di lapis tengah walaupun prompt dan jawaban bukan bahasa Inggris: Wendler dkk. 2024 (Llama-2) melaporkan tiga fase, dan di fase tengah "higher probability to its version in English than in the input language". Relevan bagi pembaca Indonesia; tidak diuji pada 260K (model hanya bahasa Inggris). (c) Lens memakai skala norm dari residual itu sendiri; memakai skala dari lapis akhir memberi angka berbeda (aturan praktis: selalu tulis skala mana yang dipakai).

**Tuned lens (Belrose dkk. 2023, arXiv 2303.08112).** Untuk tiap blok dilatih satu *affine probe* (translator) \(A_l x + b_l\) pada model beku, sehingga
$$\mathrm{TunedLens}_l(x_l)=W_U\,\mathrm{norm}_{\text{akhir}}(A_l x_l + b_l),$$
dilatih dengan *distillation loss*: "transform the hidden state so that its image under the unembedding matches the final layer logits as closely as possible" (distribusi lapis akhir sebagai soft label; KL). Abstraknya: "more predictive, reliable and unbiased than the logit lens", diuji sampai 20B parameter; "the tuned lens uses similar features to the model itself" (eksperimen kausal). Versi arXiv v6 (11 Nov 2025) menambahkan bahwa melatih lens dengan Muon alih-alih SGD "dramatically accelerates training". Biaya: harus dilatih per model; paket `tuned-lens` 0.2.0 terakhir rilis 18 Jul 2023. Di M41 tuned lens dijelaskan, **tidak** dilatih (kebijakan kode).

**Kotak "Lensa 2026": Jacobian lens.** Anthropic (Gurnee, Sofroniew, …, Lindsey; "Verbalizable Representations Form a Global Workspace in Language Models", terbit 6 Juli 2026) memperkenalkan J-lens: residual di lapis mana pun "diangkut" ke basis lapis akhir dengan rata-rata Jacobian, lalu di-decode dengan unembedding model:
$$\mathrm{lens}_l(h)=\mathrm{unembed}(J_l h),\qquad J_l=\mathbb{E}\!\left[\partial h_{\text{final}}/\partial h_l\right].$$
Logit lens = kasus \(J_l = I\); tuned lens = affine yang dilatih; J-lens = linear yang diestimasi dari gradien. Pembaruan Oktober 2026 (Ayonrinde & Lindsey) memperkenalkan J++ lens (Jacobian per klaster aktivasi) yang "can be used as a drop-in replacement". Kode `jlens` berstatus "Reference implementation. Not maintained"; demo di Neuronpedia. Detail fitur dan workspace milik M42.

#### Direct logit attribution (DLA): penurunan

Karena RMSNorm akhir hanya membagi dengan skalar \(s=s(x_L)\) lalu mengalikan elemen dengan \(g\), dan \(x_L=\sum_i c_i\) (§2.2):
$$\text{logit}_t = w_t\cdot\Big(g\odot\frac{x_L}{s}\Big) = \sum_i \underbrace{w_t\cdot\Big(g\odot\frac{c_i}{s}\Big)}_{\text{DLA}(c_i\to t)}.$$
Langkahnya: (1) bekukan \(s\) dari run asli; (2) karena perkalian elemen dan perkalian titik linear terhadap \(c_i\), jumlah bisa dikeluarkan; (3) hasilnya **eksak**, bukan aproksimasi. Untuk selisih dua token cukup ganti \(w_t\) dengan \(w_a-w_b\). Pada LayerNorm (GPT-2) tiap komponen juga harus dipusatkan (\(c_i-\bar c_i\)), dan bias LayerNorm menjadi suku konstan sendiri.

**Contoh angka [dijalankan]** ("Lily was very happy because", \(a\)=` she`, \(b\)=` he`, skala beku \(s\)=1,5425; jumlah 8 head tiap lapis sama dengan attn lapis itu sampai 10⁻⁴): embed −0,200; attn0 −0,176; mlp0 +0,232; attn1 +0,126; mlp1 +0,572; attn2 +0,164; mlp2 −0,523; attn3 +0,442; mlp3 −0,442; **attn4 +2,369**; mlp4 −1,143; jumlah **1,42001** = logit diff asli 1,42001. Per head: 4.2 +1,239; 4.0 +0,676; 4.4 +0,343. Untuk "Tim was very happy because" jumlahnya −2,916, dengan mlp4 −2,677 dan head 4.2 −0,870. Contoh salin nama ("…named Lily. One day,", ` Lily` − ` Tim`): attn2 +1,884 (head 2.6 +1,269), total 6,374.

**Boleh disimpulkan:** komponen mana yang *langsung* mendorong logit di posisi akhir. **Tidak boleh:** komponen yang bekerja tidak langsung (menulis informasi yang dibaca komponen lain) bisa ber-DLA nol tetapi sangat penting; DLA juga mengabaikan efek komponen pada skala norm. Head 2.6 di prompt she/he punya DLA kecil tetapi patching menunjukkan peran (§2.6).

### 2.4 Membaca pola attention dengan pertanyaan yang tepat (`s-analisis-head`)

**Intuisi.** Peta attention menjawab satu pertanyaan sempit: *dari posisi ini, head membaca posisi mana?* Pertanyaan yang lebih berguna:
1. *Dari posisi mana?* Pola di posisi akhir (tempat prediksi dibuat) lebih relevan daripada rata-rata semua posisi.
2. *Polanya generik atau bergantung isi?* Previous-token head (selalu \(t-1\)), duplicate-token head (kemunculan sebelumnya token yang sama), induction head (token *sesudah* kemunculan sebelumnya), sink BOS.
3. *Apa yang ditulis?* Bobot attention ke BOS yang besar biasanya berarti "tidak menulis apa-apa" (attention sink, M17); yang menentukan adalah nilai \(W_O^{(l,h)}z_{l,h}\).

**Skor pola yang dipakai lab (definisi persis).** Pada sekuens BOS + \(n\) token acak diulang dua kali (panjang \(2n+1\), posisi ulangan kedua \(q=n+1,\dots,2n\)):
$$S_{\text{induksi}}(h)=\frac{1}{n}\sum_{q=n+1}^{2n} A_h[q,\,q-n+1],\quad S_{\text{dup}}(h)=\frac{1}{n}\sum_{q} A_h[q,\,q-n],\quad S_{\text{prev}}(h)=\frac{1}{2n-1}\sum_{q=2}^{2n}A_h[q,\,q-1].$$
\(A_h[q,k]\) = bobot attention head \(h\) dari query \(q\) ke key \(k\), dirata-rata juga atas beberapa sekuens.

**Contoh angka stories260K [dijalankan].** Dari posisi akhir "because": head 4.2 memberi 0,872 ke ` Lily`; head 4.4 0,731 ke ` Lily`; head 4.0 memberi 0,721 ke BOS dan hanya 0,200 ke ` Lily`, tetapi DLA-nya +0,676 dan patching-nya 0,225: bobot kecil ke posisi yang tepat bisa lebih penting daripada bobot besar ke sink. Previous-token head 260K: 3.6 (0,739), 1.3 (0,627), 1.6 (0,511).

**Contoh GPT-2 (R10, FACTS-RISET).** Pada prompt IOI, head 10.7 memberi bobot 0,825 ke nama yang benar tetapi kontribusi langsungnya −2,25 (menekan), sedangkan 9.9 dan 9.6 memberi bobot ±0,67 dengan kontribusi +2,13/+2,11. Pola yang mirip, efek yang berlawanan; McDougall dkk. 2023 menyebut perilaku 10.7 *copy suppression*.

**Miskonsepsi wajib: "Peta attention sudah menjelaskan model."** Tiga bantahan: (1) pola tidak memberi tahu apa yang ditulis (contoh 10.7 di atas); (2) Jain & Wallace 2019 menemukan bobot attention "frequently uncorrelated with gradient-based measures of feature importance" dan distribusi attention yang sangat berbeda bisa memberi prediksi setara (lihat juga tanggapan Wiegreffe & Pinter 2019, "Attention is not not Explanation"); (3) head yang tampak paling "induktif" di GPT-2 (5.5) bukan yang paling merusak bila diablasi (§2.8). Pola adalah *hipotesis*, bukan penjelasan.

### 2.5 Tiga jenis ablasi (`s-ablasi`)

**Intuisi.** Untuk tahu apakah komponen penting, matikan lalu lihat apa yang rusak. Masalahnya: "mati" harus diganti *dengan apa*?

**Definisi** (untuk keluaran head \(z_{l,h}^{(t)}\); berlaku sama untuk sublayer):
- **Ablasi nol:** \(z\leftarrow 0\).
- **Ablasi rata-rata:** \(z\leftarrow \bar z=\frac{1}{N}\sum_{\text{data, posisi}} z\) (rata-rata atas distribusi acuan; lab: 1.289 posisi korpus uji).
- **Ablasi resample:** \(z\leftarrow z(\text{input lain})\) pada posisi yang sama (lab: cerita \((i+4)\bmod 8\), posisi \(p\bmod\) panjang sumber).

Efek diukur sebagai \(\Delta = \text{metrik}(\text{ablasi})-\text{metrik}(\text{bersih})\).

**Mengapa pembanding penting.** Nol bisa berada jauh di luar distribusi aktivasi yang pernah dilihat lapis berikutnya (misalnya bila rata-rata \(z\) jauh dari nol), sehingga kerusakan yang terukur sebagian berasal dari "input aneh", bukan dari hilangnya informasi. Rata-rata menghapus informasi spesifik-input sambil tetap di dalam distribusi; resample mengganti informasi dengan informasi lain yang realistis. Miller dkk. 2024 menemukan skor faithfulness sirkuit "highly sensitive to seemingly insignificant changes in the ablation methodology".

**Contoh angka stories260K [dijalankan]** (loss korpus bersih 1,41325 nat/token, 1.281 prediksi):

| ringkasan 40 head | nol | rata-rata | resample |
|---|---|---|---|
| median Δloss | 0,0076 | 0,0067 | 0,0174 |
| head dengan Δ < 0,01 | 24/40 | 29/40 | 8/40 |
| maksimum (head) | 0,047 (4.3) | 0,046 (4.3) | 0,065 (4.3) |
| tiga teratas | 4.3, 4.2, 2.6 | 4.3, 4.2, 2.6 | 4.3, 4.2, 0.1 |

Head 0.1: nol 0,008 (peringkat menengah), rata-rata 0,020, resample 0,034 (peringkat 3). Head 2.6: nol 0,031, rata-rata 0,020. Ablasi nol satu *lapis* penuh jauh lebih besar: attention 0,11–0,30, MLP 0,41–0,74 nat.

**Metrik spesifik mengubah cerita.** Pada prompt she/he, ablasi nol head 4.2 mengubah logit diff 1,420 → 0,242 (p(` she`) 0,576 → 0,340); nol 4.2 + 4.0 → −0,606 (prediksi teratas menjadi ` he` 0,396); nol 4.2 + 4.0 + 4.4 → −1,287. Ada juga head yang *menekan* ` she`: nol-kan 3.1 menaikkan logit diff +0,938. Greedy 20 token tetap sama sesudah ablasi 4.2 saja (` she loved to play with her toys…`), karena ` she` masih argmax: lab harus menampilkan distribusi, bukan hanya teks.

**Self-repair.** McGrath dkk. 2023 (*Hydra effect*): "ablations of one attention layer of a language model cause another layer to compensate", bahkan pada model tanpa dropout. Akibatnya ablasi bisa *meremehkan* kepentingan komponen.

**Miskonsepsi wajib: "Mengablasi dengan nol adalah pembanding yang netral."** Nol adalah intervensi tersendiri dengan asumsinya sendiri; angka 0.1 di atas dan studi Miller dkk. 2024 menunjukkan peringkat komponen berubah menurut pembanding. Tulis selalu pembanding mana yang dipakai.

### 2.6 Activation patching (`s-patching`)

**Intuisi.** Ablasi bertanya "apa yang rusak bila komponen dihapus". Patching bertanya lebih tajam: "komponen mana yang membawa *perbedaan* antara dua input?" Kita membuat dua prompt yang hanya berbeda pada satu hal (nama Lily vs Tim), lalu memindahkan aktivasi dari satu run ke run lain.

**Definisi.**
- Run **bersih** (clean): input \(X_c\), jawaban benar \(a\) (` she`).
- Run **rusak** (corrupt): \(X_r\), jawaban \(b\) (` he`); sebaiknya *in-distribution* (Zhang & Nanda 2023 menyebutnya symmetric token replacement, STR).
- Run **tambal** (patched): jalankan satu input, tetapi pada titik \((\text{komponen}, \text{posisi})\) aktivasinya diganti dengan aktivasi dari run lain.
- **Denoising** (bersih → rusak): run rusak ditambal dari bersih. Pemulihan tinggi = komponen itu *cukup* membawa informasi yang menentukan.
- **Noising** (rusak → bersih): run bersih ditambal dari rusak. Kerusakan besar = komponen itu *perlu*. Heimersheim & Nanda 2024 membahas bahwa keduanya menjawab pertanyaan berbeda dan tidak simetris bila ada redundansi (sirkuit "OR" vs "AND").

**Metrik ternormalisasi (penurunan).** Logit difference \(\mathrm{LD}(X)=\text{logit}_a(X)-\text{logit}_b(X)\) di posisi akhir. Normalkan supaya 0 = perilaku run rusak dan 1 = perilaku run bersih:
$$\text{pemulihan}=\frac{\mathrm{LD}_{\text{tambal}}-\mathrm{LD}_{\text{rusak}}}{\mathrm{LD}_{\text{bersih}}-\mathrm{LD}_{\text{rusak}}}.$$
Cek batas: tambal tanpa efek → \(\mathrm{LD}_{\text{tambal}}=\mathrm{LD}_{\text{rusak}}\) → 0; tambal seluruh residual akhir di posisi akhir → logit identik dengan run bersih → 1. Zhang & Nanda 2023 merekomendasikan logit difference karena "capable of detecting negative modules" (nilai < 0 atau > 1 bermakna), dan STR karena "in-distribution corrupted prompts".

**Contoh angka stories260K [dijalankan].** \(\mathrm{LD}_{\text{bersih}}=1{,}42001\), \(\mathrm{LD}_{\text{rusak}}=-2{,}91582\) (penyebut 4,33583). Denoising residual (baris = titik, kolom = posisi; hanya kolom yang tidak nol):

| titik | pos 1 ` Lily` | pos 9 `se` (akhir) | posisi lain |
|---|---|---|---|
| resid_pre 0 (embedding) | 1,0000 | 0,0000 | 0 |
| resid_pre 1 | 1,0005 | −0,0016 | \|·\| ≤ 0,011 |
| resid_pre 2 | 1,0007 | 0,0004 | \|·\| ≤ 0,011 |
| resid_pre 3 | 0,9572 | 0,0660 | \|·\| ≤ 0,005 |
| resid_pre 4 | 0,9607 | 0,0616 | \|·\| ≤ 0,004 |
| resid_post 4 | 0,0000 | 1,0000 | 0 |

Lompatan terjadi di blok 4: komponen attention lapis 4 di posisi akhir memulihkan 0,958, MLP lapis 4 di posisi akhir 0,355; tambal \(z\) head 4.2 saja di posisi akhir 0,713, head 4.0 0,225, head 4.4 0,092. Noising memberi gambar cermin (pos 1 pada lapis 0–2 → 0; posisi lain ≈ 1).

Pasangan kedua ("…named Lily. One day," vs "…named Tim. One day,", \(a\)=` Lily`, \(b\)=` Tim`; LD 6,374 vs −2,714): pada resid_pre 3 pemulihan sudah terbagi: pos 13 (nama) 0,322, pos 14 (`.`) 0,124, posisi akhir 0,640. Head 2.6 memulihkan 0,762 bila \(z\)-nya ditambal di semua posisi (0,595 di posisi akhir saja). Informasi nama berpindah di lapis 2, sebagian lewat token titik sesudah nama.

**Per posisi, per komponen, per head.** Urutan kerja yang disarankan (aturan praktis, sejalan dengan Heimersheim & Nanda 2024): residual × posisi dulu (di mana dan kapan informasi berada), lalu attn_out/mlp_out × posisi (siapa memindahkan), lalu \(z\) per head (head mana).

**Causal tracing (Meng dkk. 2022, ROME).** Varian patching yang populer untuk fakta: run rusak dibuat dengan menambah noise Gaussian ke embedding token subjek, \(\nu = 3\sigma_t\) ("three times larger than the observed standard deviation of token embeddings"); efek total \(\mathrm{TE}=\mathbb{P}[o]-\mathbb{P}_*[o]\), efek tidak langsung (IE) satu keadaan = selisih peluang saat keadaan itu dipulihkan, dirata-rata atas 1.000 pernyataan fakta (AIE). Temuan: "middle-layer feed-forward modules" di token subjek. Zhang & Nanda 2023 menunjukkan noise Gaussian bisa membawa model ke luar distribusi dan menyarankan STR bila memungkinkan; Hase dkk. 2023 menemukan lokasi hasil causal tracing tidak memprediksi lapis mana yang paling baik untuk diedit.

**Sekilas varian lanjut (cukup disebut).** *Path patching* (Wang dkk. 2022) menambal hanya jalur tertentu antar komponen. *Attribution patching* mengaproksimasi semua patching sekaligus dengan satu backward: \(\Delta m \approx (a_c - a_r)\cdot\nabla_a m\,\big|_{a_r}\) (Syed dkk. 2023 melaporkan metode ini mengungguli ACDC; varian AtP*, Kramár dkk. 2024). MIB (Mueller dkk. 2025) menemukan "attribution and mask optimization methods perform best on circuit localization".

**Boleh disimpulkan:** komponen/posisi yang membawa perbedaan antara *pasangan prompt ini* untuk *metrik ini*. **Tidak boleh:** bahwa komponen itu satu-satunya jalur (redundansi), bahwa temuannya berlaku untuk tugas lain, atau bahwa subruang hasil patching adalah "fitur" (Makelov dkk. 2023: efek patching subruang bisa dicapai lewat "dormant parallel pathway").

### 2.7 Probing, korelasi vs pemakaian, dan tugas kontrol (`s-probing`)

**Intuisi.** Probe adalah classifier kecil yang dilatih membaca sifat \(y\) dari aktivasi \(x\). Bila probe linear berhasil, informasi \(y\) *terbaca secara linear* di sana. Itu belum berarti model *memakainya*.

**Definisi.** Linear probe (Alain & Bengio 2016, "linear classifier probes"): regresi logistik \(\hat p=\sigma(w^\top x+b)\) dilatih dengan cross-entropy pada aktivasi beku. Hewitt & Liang 2019 menambah **tugas kontrol**: tiap *word type* diberi label acak (tetap per tipe), sehingga tugas itu "can only be learned by the probe itself" dengan menghafal identitas token. **Selektivitas**:
$$\text{selektivitas} = \text{akurasi}_{\text{tugas asli}} - \text{akurasi}_{\text{tugas kontrol}}.$$
Probe yang baik "should be selective, achieving high linguistic task accuracy and low control task accuracy". Mereka juga menemukan dropout tidak efektif untuk menaikkan selektivitas MLP probe, sedangkan bentuk regularisasi lain efektif, dan bahwa lapis ELMo dengan akurasi sedikit lebih rendah bisa jauh lebih selektif.

**Rancangan R41 (dijalankan).** Sifat: "token berada di dalam kutipan dialog" (jumlah karakter `"` sebelum token ganjil). Data: residual 260K di 6 titik untuk 1.281 token korpus uji (8 cerita orisinal); latih cerita 0–5 (959 token, 25,2% positif), uji cerita 6–7 (322 token, 17,1% positif; baseline mayoritas 0,829). Fitur: residual dibagi RMS-nya sendiri. Label kontrol: tiap ID token 0…511 diberi 1 bila `Rng(41).uniform() < 0,2523` (berurutan); 96,3% tipe token uji muncul di data latih. Probe: GD penuh, \(w=0,b=0\), lr 1,0, 500 epoch, L2 \(10^{-3}\).

| titik | asli (uji) | kontrol (uji) | selektivitas | MLP-256 asli | MLP-256 kontrol | selektivitas MLP |
|---|---|---|---|---|---|---|
| embedding | 0,835 | 0,898 | −0,062 | 0,842 | 0,997 | −0,155 |
| sesudah blok 0 | 0,798 | 0,910 | −0,112 | 0,814 | 0,988 | −0,174 |
| sesudah blok 1 | 0,876 | 0,832 | +0,044 | 0,832 | 0,929 | −0,096 |
| sesudah blok 2 | 0,860 | 0,832 | +0,028 | 0,891 | 0,894 | −0,003 |
| sesudah blok 3 | 0,922 | 0,814 | +0,109 | 0,913 | 0,898 | +0,016 |
| sesudah blok 4 | 0,926 | 0,829 | +0,096 | 0,966 | 0,879 | +0,087 |

**Tafsir (aha).** Embedding menyandikan *identitas token* dengan baik (kontrol 0,898; MLP menghafalnya 0,997) tetapi tidak menyandikan konteks "di dalam kutipan" (asli ≈ baseline 0,835 vs 0,829). Di lapis akhir sebaliknya: sifat kontekstual naik ke 0,92–0,93 dan kemampuan menghafal tipe turun ke sekitar baseline. Probe yang lebih kuat (MLP) menaikkan akurasi kontrol di semua lapis awal, sehingga selektivitasnya lebih buruk: akurasi tinggi bisa milik probe, bukan representasi.

**Korelasi vs pemakaian: uji arah [dijalankan].** Arah \(u\) = beda rata-rata fitur (di dalam − di luar kutipan) di residual sesudah blok 2, dinormalkan. Proyeksikan keluar di semua posisi (\(x \leftarrow x-(x\cdot u)u\)) lalu ukur loss: loss token penutup kutipan (25 token) 0,872 → **1,572**, loss semua token 1,413 → 1,519; menghapus arah acak: 0,844 dan 1,443. Arah itu dipakai model untuk memprediksi kutipan penutup. Ini versi sederhana gagasan *amnesic probing* (Elazar dkk. 2021): hapus informasinya, lihat apakah perilaku berubah.

**Miskonsepsi wajib: "Kalau probe bisa membaca X, model memakai X."** Probe mengukur keberadaan informasi yang bisa didekode, bukan pemakaian; Ravichander dkk. 2021 menunjukkan probe bisa menemukan sifat yang tidak relevan dengan tugas model, dan Belinkov 2022 merangkum keterbatasan ini. Bukti pemakaian butuh intervensi (patching, ablasi arah). Probe yang terlalu kuat juga menemukan apa saja (tabel MLP di atas).

### 2.8 Induction head (`s-induction-head`)

**Intuisi.** Bila teks memuat "… Harry Potter … Harry", tebakan bagus berikutnya adalah "Potter". Induction head adalah head attention yang mengerjakan aturan \([A][B]\dots[A]\rightarrow[B]\): dari \([A]\) kedua, ia mencari kemunculan \([A]\) sebelumnya, melihat token sesudahnya (\([B]\)), dan menyalinnya.

**Definisi (Olsson dkk. 2022).** Dua sifat: *prefix matching* ("the head attends back to previous tokens that were followed by the current and/or recent tokens") dan *copying* ("the head's output increases the logit corresponding to the attended-to token"). Secara empiris: head yang menaikkan peluang \([B]\) pada "a repeated sequence of completely random tokens". Mekanismenya dua head berantai (Elhage dkk. 2021): **previous-token head** di lapis awal menulis "token sebelumku adalah \([A]\)" ke posisi \([B]\); **induction head** di lapis lebih akhir memakai informasi itu sebagai *key* (K-composition), sehingga query "\([A]\)" cocok dengan posisi \([B]\), lalu OV-nya menyalin identitas \([B]\).

**Skor induction** = \(S_{\text{induksi}}\) di §2.4: rata-rata attention dari tiap posisi ulangan kedua ke posisi sesudah kemunculan sebelumnya. Protokol Olsson sedikit berbeda (25 token acak tanpa token paling umum/jarang, diulang 4 kali, diawali token awal, rata-rata 10 contoh), jadi angkanya tidak dibandingkan langsung. Versi tutorial TransformerLens mengambil diagonal offset \(-(n-1)\) penuh, yang ikut memasukkan 2 entri dari ulangan pertama: pada GPT-2 head 5.5 memberi 0,920 alih-alih 0,941.

**Contoh angka GPT-2 small [dijalankan]** (BOS + 50 token acak ID 1.000–19.999, mulberry32 seed 1948, 8 sekuens): induction 5.5 0,941; 6.9 0,931; 7.10 0,921; 5.1 0,917; 7.2 0,851; lalu 10.1 0,514; 9.6 0,506; 9.9 0,504 (11 head > 0,4). Previous-token 4.11 0,989. Loss ulangan pertama 12,32 nat (token acak tak terduga), ulangan kedua **0,42 nat**. Ablasi rata-rata per head (efek pada loss ulangan kedua): 0.3 +0,732; 5.1 +0,683; 4.11 +0,218; 1.10 +0,133; 1.4 +0,131; 5.5 tidak masuk delapan besar. Ablasi nol 5.1 di TransformerLens: loss ulangan kedua 0,4235 → 1,0038.

**Kapan muncul selama training.** Olsson dkk.: "induction heads develop at precisely the same point as a sudden sharp increase in in-context learning ability, visible as a bump in the training loss", pada jendela "2.5e9 to 5e9 token" untuk model mereka. Data Pythia-14m (R16, definisi skor sama): head 3.3 0,013 (langkah 1.000; 2,10 miliar token) → 0,765 (langkah 2.000; 4,19 miliar) → 0,913 (4.000) → 0,946 (143.000); head 3.1 ikut naik (0,675 di langkah 2.000). Loss ulangan kedua 12,65 → 7,74 → 3,98 → 1,84 nat. *In-context learning score* Olsson = loss token ke-500 dikurangi loss token ke-50.

**stories260K: tidak ada induction head [dijalankan].** Skor maksimum 0,016 (head 4.0) pada protokol yang sama (token ID 259–511); loss ulangan 12,07 → 11,85 nat; ulangan teks alami (cerita pertama diulang) malah menaikkan loss 0,683 → 0,948. Uji ketahanan: rentang ID 3–511 (maks 0,014), panjang 20 (maks 0,060), kata berspasi (maks 0,021). Model punya previous-token head (3.6: 0,739) dan head penyalin nama yang bergantung isi (2.6, §2.6), tetapi tidak punya mekanisme salin-sekuens-umum. Penyebabnya **tidak diketahui**; dugaan (spekulasi, belum diuji): kapasitas sangat kecil (d = 64, head 8 dimensi) dan data cerita anak pendek yang jarang mengulang sekuens panjang. Aoyama dkk. (2025/2026, ICML 2026) melaporkan bahwa frekuensi dan keandalan pengulangan bigram di data serta ukuran batch dan konteks memprediksi kapan induction head terbentuk; ini relevan sebagai bacaan, bukan bukti untuk 260K.

**Nuansa 2025.** Yin & Steinhardt 2025 (ICML 2025, 12 model): "few-shot ICL performance depends primarily on FV heads", dan banyak function-vector head "start as induction heads during training". Jadi induction head penting untuk menyalin dari konteks, tetapi bukan penjelasan tunggal semua in-context learning.

### 2.9 Sirkuit (`s-sirkuit`)

**Definisi.** Sirkuit adalah subgraf komponen (head, MLP, dan jalur di antaranya) yang bersama-sama mengerjakan satu perilaku pada satu distribusi input, dan yang penjelasannya bisa diuji secara kausal. Induction circuit (previous-token head → induction head) adalah sirkuit dua komponen.

**Studi kasus terdokumentasi: Indirect Object Identification (Wang dkk. 2022, GPT-2 small).** Tugas: "When Mary and John went to the store, John gave a drink to" → " Mary". Abstrak: penjelasan "encompasses 26 attention heads grouped into 7 main classes", ditemukan dengan intervensi kausal (path patching, knockout), dan dievaluasi dengan tiga kriteria: *faithfulness*, *completeness*, *minimality*. Kelas utama dan head-nya (dari teks paper; dicatat R10): name mover 9.6, 9.9, 10.0; negative name mover 10.7, 11.10; S-inhibition 7.3, 7.9, 8.6, 8.10; induction 5.5, 6.9; duplicate token 0.1, 3.0; previous token 2.2, 4.11 (ditambah backup name mover). Algoritmanya: deteksi nama yang berulang (duplicate/induction), tekan nama berulang itu (S-inhibition), salin nama yang tersisa ke posisi akhir (name mover).

**Replikasi kecil R41 [dijalankan, nnsight 0.8.4].** LD(" Mary" − " John") bersih 2,006, rusak (subjek kedua diganti Mary) −1,789. Menambal keluaran blok \(l\) di posisi akhir dari run bersih (lapis yang diuji: 0, 3, 6, 7, 8, 9, 10, 11): lapis 0, 3, 6 ≤ 0,04; lapis 7: 0,389; lapis 8: 0,995; lapis 9–11 ≈ 1. Informasi "siapa objek tak langsung" tiba di posisi akhir di lapis 7–8, sejalan dengan letak S-inhibition (7–8) dan name mover (9–10). Head-head yang ditemukan pada GPT-2 untuk tugas ini juga muncul di skor induction R41 (5.5, 6.9; previous-token 4.11; duplicate 3.0).

**Bukti dan kritik.**
- Kriteria Wang dkk. sendiri "point to remaining gaps".
- Miller dkk. 2024: skor faithfulness sirkuit sangat bergantung pada metodologi ablasi; "the task a circuit is required to perform depends on the ablation used to test it".
- Bayat Makou dkk. 2026 (TMLR; arXiv 2606.06267): sirkuit yang ditemukan untuk tugas yang sama tampak berbeda struktur bila frekuensi token diubah, padahal komputasinya sama (*phantom specialization*); algoritma penemuan sirkuit "sample from an equivalence class of valid subgraphs rather than recovering a unique mechanism".
- Lieberum dkk. 2023 (Chinchilla 70B): logit attribution, pola attention, dan patching "naturally scale", tetapi penjelasan semantik head hanya "partial explanation" pada distribusi yang lebih umum.
- Tigges dkk. 2024 (Pythia 70M–2,8B): kemampuan dan komponen fungsional muncul pada jumlah token yang mirip lintas skala, dan algoritma tetap walaupun head pelaksananya berganti selama training.

**Miskonsepsi wajib: "Sirkuit yang ditemukan pada model kecil pasti berlaku pada model besar."** Bukti campuran: Tigges dkk. 2024 menemukan konsistensi lintas skala *dalam satu keluarga* (Pythia) untuk tugas sederhana; Lieberum dkk. 2023 menemukan penjelasan parsial di 70B. Contoh R41 sendiri: GPT-2 small punya induction head, stories260K tidak. Klaim sirkuit berlaku untuk model, tugas, distribusi, dan metode ablasi tertentu.

### 2.10 Library dan menulis hook sendiri (`s-tool-interp`)

**Menulis hook sendiri (inti yang harus dipahami sebelum library).** PyTorch menyediakan `module.register_forward_hook(fn)` (fn menerima `(module, input, output)` dan boleh mengembalikan output pengganti) dan `register_forward_pre_hook(fn)` (fn menerima `(module, args)` dan boleh mengembalikan args pengganti). Dengan dua fungsi ini kita bisa membaca (cache), mengganti (ablasi), atau menyalin dari run lain (patching) tanpa mengubah kode model. Prototipe `hooks.py` R41 untuk kelas GPT proyek memasang 31 titik hook pada stories260K; uji "tanpa hook keluaran tidak berubah" lolos dengan `torch.equal` = True (§4.9). Hook yang lupa dilepas adalah bug paling umum; bungkus dengan context manager.

**Library (status 24 Des 2026; rincian versi di §4 dan sidecar `pustaka_hook`).**
- **TransformerLens** (MIT; dibuat Neel Nanda, dipelihara Bryce Meyer dan Jonah Larson). 4.5.0 (6 Des 2026). Versi 4.0.0 (21 Sep 2026) menghapus `HookedTransformer`; README kini menyebut 15.000+ model dari 140+ keluarga arsitektur lewat `TransformerBridge`. Nama titik hook klasik (`blocks.5.attn.hook_pattern`, `hook_z`, `hook_resid_pre`) tetap tersedia di bridge (493 kunci cache untuk GPT-2). `HookedRootModule` dan `HookPoint` dipertahankan untuk menambah hook gaya TL ke modul apa pun.
- **nnsight** (MIT; NDIF). 0.8.4 (23 Nov 2026). Gaya "tulis intervensi di dalam `with model.trace(...)`"; bisa menjalankan trace yang sama di model besar NDIF dengan `remote=True` (butuh API key, internet). `LanguageModel` deprecated sejak 0.8.0.
- **CircuitsVis** (MIT): komponen visual pola attention dan token; rilis PyPI terakhir 1.43.3 (18 Des 2024).
- **Neuronpedia** (Apache-2.0, open source): platform dashboard fitur, steering, circuit tracer, Jacobian lens; halaman depan per 24 Des 2026 menampilkan Jacobian Lens, Natural Language Autoencoders, Assistant Axis, Circuit Tracer, dan interp-engine. Isi fitur/SAE milik M42.
- Lainnya: **pyvene** (Apache-2.0, 0.1.8, intervensi terdeklarasi), **nnterp** (2.0.0, antarmuka seragam di atas nnsight), **tuned-lens** (0.2.0).

### 2.11 Yang ditunjukkan dan tidak ditunjukkan tiap metode (`s-batas-metode`)

| metode | jenis | yang dihitung | boleh disimpulkan | tidak boleh disimpulkan | literatur batas |
|---|---|---|---|---|---|
| peta attention | korelasional | bobot softmax per head | ke mana head membaca | apa yang ditulis, apakah dipakai | Jain & Wallace 2019 |
| logit lens | korelasional | \(W_U\mathrm{norm}(x_l)\) | apa yang "siap diucapkan" bila dibaca dengan basis akhir | apa yang "dipikirkan" model di lapis itu; lapis awal = cermin input | Belrose dkk. 2023 |
| tuned / J-lens | korelasional | translator per lapis (dilatih / Jacobian) | prediksi laten yang lebih andal | kausalitas tanpa uji tambahan | Belrose 2023; Gurnee dkk. 2026 |
| DLA | korelasional (eksak secara aljabar) | kontribusi langsung tiap komponen ke logit | siapa mendorong logit secara langsung | peran tidak langsung; efek pada skala norm | Elhage 2021 |
| probe linear | korelasional | akurasi classifier pada aktivasi | informasi bisa didekode linear | model memakai informasi itu | Hewitt & Liang 2019; Belinkov 2022 |
| ablasi | kausal | Δmetrik saat komponen diganti | komponen perlu (di bawah pembanding itu) | tidak penting bila Δ kecil (self-repair, metrik salah) | McGrath 2023; Miller 2024 |
| activation patching | kausal | pemulihan metrik antar pasangan prompt | komponen membawa perbedaan pasangan itu | mekanisme unik, berlaku umum, subruang = fitur | Zhang & Nanda 2023; Makelov 2023 |
| sirkuit | kausal + interpretasi | subgraf + kriteria | penjelasan teruji untuk tugas & distribusi itu | satu-satunya mekanisme; berlaku di model lain | Miller 2024; Bayat Makou 2026 |

Superposition, SAE, attribution graph, dan steering (M42) menjawab keterbatasan yang tersisa: komponen (head, neuron) sering bukan satuan makna yang tepat.

## 3. Detail arsitektur & layer

Modul ini tidak memperkenalkan arsitektur baru; "arsitektur"-nya adalah **peta titik hook** pada model yang dibedah. Konfigurasi stories260K dibaca dari header `stories260K.bin` (dim 64, hidden 172, 5 lapis, 8 head, 4 KV head, vocab 512, konteks 512, unembedding = embedding) [dijalankan]; cocok dengan FACTS §3.

### 3.1 Titik hook stories260K (T token, satu sekuens)

| # | titik (nama gaya TransformerLens) | operasi | shape | parameter yang terlibat |
|---|---|---|---|---|
| 0 | `hook_embed` = `blocks.0.hook_resid_pre` | baris embedding token (tanpa embedding posisi; posisi lewat RoPE) | (T, 64) | 512 × 64 = 32.768 |
| 1 | `blocks.l.attn.hook_q` / `hook_k` / `hook_v` | RMSNorm(`rms_att[l]`) lalu Q (64→64), K dan V (64→32), RoPE pada Q,K | (T, 8, 8) / (T, 4, 8) / (T, 4, 8) | 4.096 + 2.048 + 2.048 + norm 64 |
| 2 | `blocks.l.attn.hook_pattern` | softmax(QKᵀ/√8 + mask causal); head h memakai KV head ⌊h/2⌋ | (8, T, T) | — |
| 3 | `blocks.l.attn.hook_z` | pola × V per head (titik ablasi/patching per head) | (T, 8, 8) | — |
| 4 | `blocks.l.hook_attn_out` | \(W_O\) (64→64) atas gabungan z | (T, 64) | 4.096 |
| 5 | `blocks.l.hook_resid_mid` | x + attn_out | (T, 64) | — |
| 6 | `blocks.l.mlp.hook_pre` / `hook_post` | RMSNorm(`rms_ffn[l]`), gerbang \(W_1\) (64→172), SiLU(gerbang) ⊙ \(W_3\)x | (T, 172) | 11.008 + 11.008 + norm 64 |
| 7 | `blocks.l.hook_mlp_out` | \(W_2\) (172→64) | (T, 64) | 11.008 |
| 8 | `blocks.l.hook_resid_post` | x + mlp_out (= `resid_pre` lapis l+1) | (T, 64) | — |
| 9 | `ln_final.hook_scale` / `hook_normalized` | skala RMS \(s\) dan \(g\odot x/s\) | (T, 1) / (T, 64) | 64 |
| 10 | logit | \(W_E^\top\) (tied) | (T, 512) | (dibagi dengan #0) |

Per blok: attention 12.288 + MLP 33.024 + 2 norm 128 = 45.440 parameter; 5 blok = 227.200; + embedding 32.768 + norm akhir 64 = **260.032** (sama dengan FACTS §3) [dijalankan].

### 3.2 Padanan nama titik di empat dunia

| makna | `LM` kursus (FOUNDATION-SPEC §3.2) | TransformerLens (3.x dan 4.x bridge) | nnsight (GPT-2 HF) | GPT proyek M13 (`hooks.py` R41) |
|---|---|---|---|---|
| residual masuk blok l | `resid_pre[l]` | `blocks.l.hook_resid_pre` | `model.transformer.h[l].input` | pre-hook `transformer.h[l]` |
| keluaran per head | **belum ada** (usul: `z[l]`) | `blocks.l.attn.hook_z` (batch, pos, head, d_head) | `model.transformer.h[l].attn.c_proj.input` (gabungan) | pre-hook `h[l].attn.c_proj` → (B, T, H, hd) |
| pola attention | `attn_pattern[l]` | `blocks.l.attn.hook_pattern` (batch, head, q, k) | perlu `attn_implementation="eager"` + `output_attentions` | dihitung ulang dari `attn.hook_qkv` (model memakai SDPA) |
| keluaran attention | `attn_out[l]` | `blocks.l.hook_attn_out` | `model.transformer.h[l].attn.output[0]` (tuple `(tensor, None)` di transformers 5.23, dicek) | forward hook `h[l].attn` |
| keluaran MLP | `mlp_out[l]` | `blocks.l.hook_mlp_out` | `model.transformer.h[l].mlp.output` | forward hook `h[l].mlp` |
| residual keluar blok l | `resid_post[l]` | `blocks.l.hook_resid_post` | `model.transformer.h[l].output` (tensor di transformers 5.23) | forward hook `h[l]` |
| norm akhir | `final_norm` | `ln_final.hook_normalized` (+ `hook_scale`) | `model.transformer.ln_f.output` | forward hook `transformer.ln_f` |

Catatan dari introspeksi: `transformer_lens.utilities.get_act_name("z", 3)` → `blocks.3.attn.hook_z` (fungsi ini pindah dari `transformer_lens.utils` di 4.0). Di bridge GPT-2 ada 493 kunci cache, termasuk alias baru seperti `blocks.5.attn.q.hook_in`, `blocks.5.hook_out`, `blocks.5.attn.hook_attn_scores`.

### 3.3 Struktur data aset yang dipakai lab

| aset | pemilik | isi untuk M41 | ukuran perkiraan |
|---|---|---|---|
| `stories260k` | Fase 0B | bobot + tokenizer; semua lab langsung | ±1,06 MB |
| `gpt2-induction` | **M41** | 12 × 12 skor induction/prev/duplicate + Δloss ablasi rata-rata + loss ulangan + pola attention 101 × 101 untuk 5 head (5.5, 6.9, 5.1, 4.11, 3.0) sekuens pertama, uint8 | ≤ 80 KB |
| `checkpoint-training` | M16 | 12 checkpoint Pythia-14m: `skor_induksi_per_head` (24 head), `skor_prev_per_head`, `induksi_loss_ulangan1/2` | ±60 KB |
| korpus uji 260K | M41 (di `data.js`) | 8 cerita orisinal + ID token (sidecar `korpus_uji_260k`) | ±8 KB |

## 4. Kode terverifikasi & referensi fungsi

Lingkungan: venv proyek (torch 2.16.0+cpu, transformers 5.27.1, numpy 2.5.5, scikit-learn 1.10.0) untuk semua kode 260K dan GPT-2 HF; venv sekali-pakai `.work/scratch/riset-M41/venv` (transformer-lens 4.5.0, nnsight 0.8.4, transformers 5.23.0, torch 2.16.0) dan `venv39` (transformer-lens 3.9.0, transformers 5.27.1) untuk kartu fungsi library. Semua skrip lengkap di `.work/scratch/riset-M41/py/`.

### 4.1 Forward acuan dengan titik hook (stories260K) [dijalankan]

Inti `m41lib.py` (±150 baris; semantik `run.c` llama2.c). Setiap titik melewati `hp(nama, tensor)`, yang menjalankan fungsi hook (bila ada) lalu menyalin ke cache:
```python
def run(self, ids, hooks=None, cache=None):
    def hp(name, t):
        if name in hooks:
            r = hooks[name](t, name)
            if r is not None: t = r
        if cache is not None: cache[name] = t.detach().clone()
        return t
    x = hp("hook_embed", W["emb"][torch.tensor(ids)].clone())
    for l in range(L):
        p = f"blocks.{l}."
        x = hp(p + "hook_resid_pre", x)
        xb, _ = self.rms(x, W["rms_att"][l])
        q = hp(p + "attn.hook_q", self.rope((xb @ W["wq"][l].T).view(n, H, hs)))
        k = hp(p + "attn.hook_k", self.rope((xb @ W["wk"][l].T).view(n, KV, hs)))
        v = hp(p + "attn.hook_v", (xb @ W["wv"][l].T).view(n, KV, hs))
        kk, vv = k.repeat_interleave(H // KV, 1).transpose(0, 1), v.repeat_interleave(H // KV, 1).transpose(0, 1)
        att = hp(p + "attn.hook_pattern", torch.softmax((q.transpose(0, 1) @ kk.transpose(1, 2)) / math.sqrt(hs) + mask, -1))
        z = hp(p + "attn.hook_z", (att @ vv).transpose(0, 1))            # (T, H, hs): titik ablasi per head
        x = hp(p + "hook_resid_mid", x + hp(p + "hook_attn_out", z.reshape(n, d) @ W["wo"][l].T))
        xb, _ = self.rms(x, W["rms_ffn"][l])
        a = hp(p + "mlp.hook_post", F.silu(hp(p + "mlp.hook_pre", xb @ W["w1"][l].T)) * (xb @ W["w3"][l].T))
        x = hp(p + "hook_resid_post", x + hp(p + "hook_mlp_out", a @ W["w2"][l].T))
    s = hp("ln_final.hook_scale", torch.sqrt((x * x).mean(-1, keepdim=True) + 1e-5))
    return hp("ln_final.hook_normalized", W["rms_final"] * (x / s)) @ W["wcls"].T
```
Keluaran nyata: "Once upon a time" → ids `[1, 403, 407, 261, 378]`, top-5 `,` 0,9688 · ` there` 0,0287 · ` in` 0,0003 · ` on` 0,0003 · `ut` 0,0002 (sama dengan R01). RoPE: pasangan bertetangga (2i, 2i+1), frekuensi \(10000^{-2i/8}\) per head (konvensi terkunci FOUNDATION-SPEC §3.4).

### 4.2 Logit lens dan DLA [dijalankan]
```python
def lens(self, resid):                      # RMSNorm akhir dengan skala dari resid itu sendiri, lalu unembedding
    xn, _ = self.rms(resid, self.W["rms_final"]); return xn @ self.W["wcls"].T
R = torch.stack([cache["blocks.0.hook_resid_pre"]] + [cache[f"blocks.{l}.hook_resid_post"] for l in range(5)])
P = torch.softmax(M.lens(R), -1)            # (6, T, 512)
# DLA: skala beku s dari residual akhir; arah selisih logit
s = cache["ln_final.hook_scale"][-1]; g = W["rms_final"]; u = W["wcls"][a] - W["wcls"][b]
contrib = lambda v: float(((g * v / s) * u).sum())
comps = {"embed": contrib(cache["hook_embed"][-1])} | {f"attn{l}": contrib(cache[f"blocks.{l}.hook_attn_out"][-1]) for l in range(5)} \
        | {f"mlp{l}": contrib(cache[f"blocks.{l}.hook_mlp_out"][-1]) for l in range(5)}
head_result = torch.einsum("thk,dhk->thd", cache[f"blocks.{l}.attn.hook_z"], W["wo"][l].view(64, 8, 8))   # per head
```
```text
LENS 'Lily was very happy because' p_target per layer [0.0, 0.0, 0.0498, 0.2048, 0.2591, 0.5756] rank [96, 9, 3, 2, 1, 1] embed=input 1.0
embed lens top1 == current token on corpus: 1289 / 1289
DLA 'Lily was very happy because' {'embed': -0.2002, 'attn0': -0.1756, 'mlp0': 0.2321, 'attn1': 0.1264, 'mlp1': 0.5717, 'attn2': 0.1635,
  'mlp2': -0.5227, 'attn3': 0.4415, 'mlp3': -0.4422, 'attn4': 2.3689, 'mlp4': -1.1434} sum 1.42001 actual 1.42001
   top heads [('4.2', 1.2388), ('4.0', 0.6756), ('4.4', 0.3428), ('3.0', 0.2955), ('3.5', -0.2737), ('3.1', 0.2709)]
```

### 4.3 Activation patching [dijalankan]
```python
def patch_run(ids_target, src_cache, name, pos, head=None):
    def f(t, nm):
        t = t.clone()
        if head is None: t[pos] = src_cache[nm][pos]          # residual/komponen di satu posisi
        else:            t[pos, head] = src_cache[nm][pos, head]   # z satu head
        return t
    return M.run(ids_target, hooks={name: f})
LD = lambda lg: float(lg[-1, she] - lg[-1, he])
pemulihan = (LD(patch_run(ir, cache_bersih, nm, p)) - LDr) / (LDc - LDr)     # denoising
kerusakan = (LD(patch_run(ic, cache_rusak, nm, p)) - LDr) / (LDc - LDr)       # noising (nilai rendah = perlu)
```
```text
PATCH 'Lily was very happy because' LDc 1.4200124740600586 LDr -2.915818214416504 diffpos [1]
   den blocks.3.hook_resid_pre [0.0, 0.9572, -0.0042, -0.0005, -0.0016, 0.0015, -0.001, -0.0002, 0.0005, 0.066]
   den blocks.4.hook_resid_post [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]
   head_last top [('4.2', 0.7128), ('4.0', 0.2245), ('4.4', 0.0922), ('2.6', 0.0762), ('4.1', -0.03), ('4.3', 0.0077)]
```
Waktu seluruh eksperimen A (lens, DLA, 2 × (120 + 100 + 80) patching, geometri): 4,8 detik CPU.

### 4.4 Ablasi head [dijalankan]
```python
zmean = {l: torch.cat([c[f"blocks.{l}.attn.hook_z"] for c in caches], 0).mean(0) for l in range(5)}  # (H, hs) dari korpus
def nol(t, _, h):      t = t.clone(); t[:, h] = 0.0;          return t
def rata(t, _, h, l):  t = t.clone(); t[:, h] = zmean[l][h];  return t
def resample(t, _, h, src):                                   # src: hook_z run cerita (i+4) mod 8
    t = t.clone(); t[:, h] = src[torch.arange(t.shape[0]) % src.shape[0], h]; return t
```
```text
corpus tokens 1289 predicted 1281 loss 1.4132495436418997
ABL zero: median 0.0076 | <0.01: 24/40 | >0.05: 0 | max 0.0474 | top [('4.3', 0.04739), ('4.2', 0.035), ('2.6', 0.03134), ...]
ABL mean: median 0.0067 | <0.01: 29/40 | >0.05: 0 | max 0.0464 | top [('4.3', 0.04642), ('4.2', 0.03357), ('2.6', 0.02034), ('0.1', 0.02015), ...]
ABL resample: median 0.0174 | <0.01: 8/40 | >0.05: 2 | max 0.0649 | top [('4.3', 0.06485), ('4.2', 0.05075), ('0.1', 0.03374), ...]
SHE/HE zero [('4.2', -1.1782), ('0.3', -0.8279), ('1.5', -0.6826), ('4.0', -0.6616), ('1.4', -0.6158)]
```

### 4.5 Skor induction (260K dan GPT-2) [dijalankan]
```python
r = Rng(1948)                                   # project/llm_mini/rng.py = replika IMG.rng (mulberry32)
s = [r.int(1000, 19999) for _ in range(50)]     # 260K: r.int(259, 511)
ids = [BOS] + s + s                             # GPT-2 BOS 50256; 260K BOS 1
q = np.arange(51, 101)
skor_induksi = A[:, q, q - 49].mean(-1)          # A: pola (H, T, T) satu lapis
skor_dup     = A[:, q, q - 50].mean(-1)
skor_prev    = A[:, np.arange(2, 101), np.arange(1, 100)].mean(-1)
```
```text
GPT2 loss rep1 12.319136619567871 rep2 0.42391663789749146
GPT2 induction top [('5.5', 0.9408), ('6.9', 0.9313), ('7.10', 0.9213), ('5.1', 0.9166), ('7.2', 0.8512), ('10.1', 0.5137), ('9.6', 0.5062), ('9.9', 0.5035)]
GPT2 prev top [('4.11', 0.9886), ('3.7', 0.5334), ('6.8', 0.4941), ('2.2', 0.4847), ...]
GPT2 mean-ablation d(loss rep2) top [('0.3', 0.732), ('5.1', 0.6833), ('4.11', 0.2177), ('1.10', 0.1333), ('1.4', 0.1305), ...]
IND260K top [('4.0', 0.016), ('2.6', 0.013), ('0.5', 0.013), ...] | loss rep1 12.066393 rep2 11.846656
PREV260K top [('3.6', 0.739), ('1.3', 0.627), ('1.6', 0.511), ('2.0', 0.472), ...]
```
GPT-2 dimuat `AutoModelForCausalLM.from_pretrained("openai-community/gpt2", attn_implementation="eager", dtype=torch.float32)`; tanpa `eager`, `output_attentions` kosong (FACTS §2). Waktu termasuk 144 run ablasi batch 8 × 101: 438 detik (sebagian antre slot torch).

### 4.6 Probe dan tugas kontrol [dijalankan]
```python
def gd_probe(X, y, lr=1.0, epochs=500, lam=1e-3):          # regresi logistik, GD penuh, deterministik
    w = np.zeros(X.shape[1]); b = 0.0
    for _ in range(epochs):
        g = 1 / (1 + np.exp(-(X @ w + b))) - y
        w -= lr * (X.T @ g / len(y) + lam * w); b -= lr * g.mean()
    return w, b
rc = Rng(41); ctrl_of = np.array([1 if rc.uniform() < p_pos else 0 for _ in range(512)])   # label kontrol per ID token
y_ctrl = ctrl_of[token_ids]
```
Keluaran per titik ada di tabel §2.7; pembanding `LogisticRegression(C=1.0)` scikit-learn memberi akurasi uji asli identik di 3 dari 6 titik (embedding, blok 2, blok 4); selisih terbesar 0,047 di blok 0 (GD 0,798 vs 0,845). Pola selektivitas (negatif di awal, positif di akhir) sama pada keduanya. Waktu 28,9 detik termasuk MLP probe (`MLPClassifier(hidden_layer_sizes=(256,), max_iter=3000, random_state=0, alpha=1e-4)`).

### 4.7 TransformerLens: API lama (3.9.0) dan baru (4.5.0) [dijalankan]
```python
# TL 3.9.0 (cabang lama; DeprecationWarning "HookedTransformer is deprecated and will be removed in 4.0")
from transformer_lens import HookedTransformer
model = HookedTransformer.from_pretrained("gpt2", device="cpu")
logits, cache = model.run_with_cache(toks)                       # toks: (1, 101)
pat = cache["pattern", 5]                                         # = cache["blocks.5.attn.hook_pattern"], (1, 12, 101, 101)
def zero_head(z, hook, h=1):                                      # z: (batch, pos, head, d_head)
    z[:, :, h, :] = 0.0
    return z
logits2 = model.run_with_hooks(toks, fwd_hooks=[("blocks.5.attn.hook_z", zero_head)])

# TL 4.5.0 (satu-satunya jalur sejak 4.0.0)
from transformer_lens.model_bridge import TransformerBridge
bridge = TransformerBridge.boot_transformers("gpt2", device="cpu")
bridge.enable_compatibility_mode(disable_warnings=True)           # = pemrosesan bobot default HookedTransformer
logits, cache = bridge.run_with_cache(toks)
logits2 = bridge.run_with_hooks(toks, fwd_hooks=[("blocks.5.attn.hook_z", zero_head)])
```
```text
TL3.9 induction (seq 1): {'5.5': 0.9394, '6.9': 0.9343, '7.10': 0.9257, '5.1': 0.925, '7.2': 0.8536, '4.11': 0.0}
TL3.9 loss rep1 12.3645 rep2 0.4235 | zero-ablate 5.1 -> loss rep2 1.0038
TL4 induction (seq 1): {'5.5': 0.9394, '6.9': 0.9343, '7.10': 0.9257, '5.1': 0.925, '7.2': 0.8536, '4.11': 0.0}
TL4 loss rep1 12.364530563354492 rep2 0.4235377013683319 | zero-ablate 5.1 -> loss rep2 1.003760576248169
TL4 hook_z shape (1, 101, 12, 64) | pattern shape (1, 12, 101, 101) | n cache keys 493
```
Di TL 4.5.0, `from transformer_lens import HookedTransformer` melempar: *ImportError: 'HookedTransformer' was removed in TransformerLens 4.0. Use TransformerBridge.boot_transformers(name), then enable_compatibility_mode() for HookedTransformer-equivalent numerics. See docs/source/content/migrating_to_v4.md.* `from transformer_lens.hook_points import HookedRootModule` juga gagal (impor dari `transformer_lens`).

### 4.8 nnsight 0.8.4 [dijalankan]
```python
import nnsight
from nnsight import TransformersModel                 # pengganti LanguageModel sejak 0.8.0
model = TransformersModel("openai-community/gpt2", task="text-generation", dispatch=True)   # dispatch: bobot nyata langsung dimuat
with model.trace(prompt):                              # bersih: simpan keluaran semua blok
    clean_h = nnsight.save([model.transformer.h[l].output for l in range(12)])   # wadah harus di-save
    clean_logits = model.output.logits.save()
with model.trace(corrupt):                             # denoising: tambal posisi akhir lapis l
    model.transformer.h[l].output[0, -1, :] = clean_h[l][0, -1, :]
    patched = model.output.logits.save()
with model.trace(prompt):                              # logit lens: modul dipanggil di luar urutan
    lens = nnsight.save([model.lm_head(model.transformer.ln_f(model.transformer.h[l].output))[0, -1].argmax(-1) for l in range(12)])
```
```text
nnsight IOI LD clean 2.0064 corrupt -1.7889 | block output Tensor (1, 14, 768)
nnsight denoise resid_post(l) at final pos -> normalized: {0: 0.0009, 3: 0.0034, 6: 0.0393, 7: 0.3887, 8: 0.9946, 9: 1.0177, 10: 0.9994, 11: 1.0}
nnsight logit lens top1 per layer: [' get', ' get', ' be', ' fill', ' drink', ' drink', ' accompany', ' the', ' them', ' them', ' Mary', ' Mary']
```
Jebakan nnsight 0.8 yang terukur: (a) daftar biasa `[... .save() for ...]` di dalam trace → `NameError` sesudah blok; pakai `nnsight.save([...])`; (b) akses harus mengikuti urutan eksekusi model: meminta `mlp.output` lalu `attn.c_proj.input` di lapis sama → `OutOfOrderError: ... was requested but the model already ran past it`; (c) `attn.output` GPT-2 berupa tuple `(tensor, None)`, sedangkan `h[l].output` tensor.

### 4.9 Prototipe `project/llm_mini/hooks.py` dan ujinya [dijalankan]

Prototipe `.work/scratch/riset-M41/py/hooks_proto.py` (±170 baris, hanya torch) memakai hook modul PyTorch pada kelas GPT acuan R13 (salinan `gpt_m13.py`, preset `stories260k`, bobot dari `stories260K.bin`). API: `hook_points(model)`, context manager `hooks(model, fwd=None, cache=None, names=None)`, `run_with_cache`, `run_with_hooks`, `ablate_head(head, mode, mean, source)`, `patch_from(src_cache, pos, head)`, `logit_lens`, `attention_pattern(model, qkv, layer)`, `induction_scores(...)`, `direct_logit_attribution(...)`.
```text
"parity_vs_m41lib_maxabs": 1.7166e-05, "no_change_with_all_hooks": true, "n_hook_points": 31,
"ablate_4.2_parity_maxabs": 1.6212e-05, "LD_clean": 1.42, "LD_ablate_4.2": 0.2418,
"patch_resid_pre4_pos1_norm": 0.9607, "patch_z4.2_last_norm": 0.7128, "pattern_parity_maxabs": 1.1623e-06,
"dla_sum": 1.42, "dla_attn4": 2.3689, "dla_mlp4": -1.1434, "induction_max": 0.0161,
"induction_parity_vs_exp_b": 4.5661e-05, "lens_last_equals_logits": 0.0
```
Perbaikan untuk berkas final: bungkus `direct_logit_attribution` dengan `torch.no_grad()` (prototipe memicu `UserWarning: Converting a tensor with requires_grad=True to a scalar`).

### 4.10 Kartu fungsi (`meta.fns`)

**`transformer_lens.HookedTransformer`** — *dihapus* di TransformerLens 4.0.0 (21 Sep 2026); terakhir tersedia di cabang 3.x (3.9.0, 12 Sep 2026) dengan `DeprecationWarning`. Dok: https://transformerlensorg.github.io/TransformerLens/content/migrating_to_v4.html [dicek 200].
```text
# TL 3.9.0 (introspeksi venv39)
HookedTransformer.__init__(self, cfg: Union[HookedTransformerConfig, Dict], tokenizer: Optional[PreTrainedTokenizerBase] = None,
                           move_to_device: bool = True, default_padding_side: Optional[Literal['left','right']] = None)
HookedTransformer.from_pretrained(model_name: str, fold_ln: bool = True, center_writing_weights: bool = True, center_unembed: bool = True,
    refactor_factored_attn_matrices: bool = False, checkpoint_index: Optional[int] = None, checkpoint_value: Optional[int] = None,
    checkpoint_label: Optional[int] = None, hf_model: Optional[PreTrainedModel] = None, device=None, n_devices: int = 1, tokenizer=None,
    move_to_device: bool = True, fold_value_biases: bool = True, default_prepend_bos: Optional[bool] = None, default_padding_side=None,
    dtype='float32', first_n_layers: Optional[int] = None, n_ctx: Optional[int] = None, **from_pretrained_kwargs) -> T
```
| parameter (from_pretrained) | tipe | default | arti |
|---|---|---|---|
| `model_name` | str | — | nama/alias model yang didukung (mis. `"gpt2"`) |
| `fold_ln` | bool | True | lipat bobot LayerNorm ke matriks berikutnya |
| `center_writing_weights` | bool | True | pusatkan bobot yang menulis ke residual |
| `center_unembed` | bool | True | pusatkan unembedding (logit bergeser konstan, softmax sama) |
| `checkpoint_index` / `checkpoint_value` | int | None | pilih checkpoint training (mis. Pythia) |
| `device` / `dtype` | str/torch | None / `'float32'` | perangkat dan presisi |
| `n_ctx` | int | None | batasi konteks |

Return: model `HookedTransformer` (subkelas `HookedRootModule`); forward → logits (batch, pos, d_vocab). Jebakan: pemrosesan bobot default membuat bobot berbeda dari bobot HF mentah (logit sama sampai konstanta); di 4.x pemrosesan setara harus diminta lewat `enable_compatibility_mode()`. **Pengganti di 4.5.0** (introspeksi venv):
```text
TransformerBridge.boot_transformers(model_name: str, hf_config_overrides: dict | None = None, device=None, dtype=None, tokenizer=None,
    load_weights: bool = True, trust_remote_code: bool = False, model_class=None, hf_model=None, n_ctx=None, revision=None,
    code_revision=None, checkpoint_index=None, checkpoint_value=None, device_map=None, n_devices=None, max_memory=None,
    offload_folder=None) -> TransformerBridge
TransformerBridge.enable_compatibility_mode(self, disable_warnings: bool = False, no_processing: bool = False, fold_ln: bool = True,
    center_writing_weights: bool = True, center_unembed: bool = True, fold_value_biases: bool = True,
    refactor_factored_attn_matrices: bool = False) -> None
```
Versi: TL 4.5.0 (6 Des 2026) meminta `transformers>=5.9.0,<5.24` dan `torch>=2.6`; tidak bisa dipasang di venv bersama (transformers 5.27.1). TL 3.9.0 meminta `transformers>=5.9.0` tanpa batas atas; dry-run ke venv bersama hanya menambah 16 paket (beartype, jaxtyping, wandb, dll.).

**`transformer_lens.HookedTransformer.run_with_cache`**
```text
# 3.9.0 (didefinisikan di HookedTransformer; kwargs diteruskan ke HookedRootModule.run_with_cache)
run_with_cache(self, *model_args, return_cache_object=True, remove_batch_dim=False, **kwargs)
   -> Tuple[logits | loss | (logits, loss) | None, ActivationCache | Dict[str, Tensor]]
# kwargs HookedRootModule: names_filter=None, device=None, incl_bwd=False, reset_hooks_end=True, clear_contexts=False, pos_slice=None
# 4.5.0 bridge (BridgeCore)
run_with_cache(self, input: str | List[str] | Tensor, return_cache_object: bool = True, remove_batch_dim: bool = False,
    names_filter: str | List[str] | Callable[[str], bool] | None = None, stop_at_layer: int | None = None, start_at_layer: int | None = None,
    pos_slice=None, incl_bwd: bool = False, reset_hooks_end: bool = True, clear_contexts: bool = False, **kwargs)
```
| parameter | tipe | default | arti |
|---|---|---|---|
| input / `*model_args` | str, list[str], atau tensor token | — | prompt atau token (batch, pos) |
| `return_cache_object` | bool | True | `ActivationCache` (bisa `cache["pattern", 5]`) atau dict biasa |
| `remove_batch_dim` | bool | False | buang dimensi batch (hanya bila batch = 1) |
| `names_filter` | str/list/callable | None (semua) | batasi titik yang disimpan — hemat memori |
| `stop_at_layer` | int | None | (bridge) berhenti sebelum lapis itu |
| `pos_slice` | slice | None | simpan sebagian posisi saja |
| `incl_bwd` | bool | False | ikut simpan gradien |

Return: (keluaran model, cache). Shape: `hook_pattern` (batch, head, q, k); `hook_z` (batch, pos, head, d_head); residual (batch, pos, d_model). Jebakan: cache semua titik GPT-2 untuk 1.024 token memakan ratusan MB; pakai `names_filter`. Dok: https://transformerlensorg.github.io/TransformerLens/ [dicek 200].

**`transformer_lens.HookedTransformer.run_with_hooks`**
```text
# 3.9.0 (didefinisikan di HookedRootModule)
run_with_hooks(self, *model_args, fwd_hooks: list[tuple[str | Callable, Callable]] = [], bwd_hooks: list[...] = [],
               reset_hooks_end: bool = True, clear_contexts: bool = False, **model_kwargs)
# 4.5.0 bridge
run_with_hooks(self, input, fwd_hooks=[], bwd_hooks=[], reset_hooks_end=True, clear_contexts=False, return_type='logits',
               stop_at_layer=None, start_at_layer=None, remove_batch_dim=False, **kwargs)
```
| parameter | tipe | default | arti |
|---|---|---|---|
| `fwd_hooks` | list[(nama atau filter, fungsi)] | [] | fungsi `f(aktivasi, hook)` → aktivasi baru atau None |
| `bwd_hooks` | sama | [] | hook pada gradien |
| `reset_hooks_end` | bool | True | lepas hook sesudah run (False = hook menempel, sumber bug) |
| `return_type` | str | `'logits'` | (bridge) `'logits'`, `'loss'`, dll. |

Return: keluaran forward. Jebakan: fungsi hook yang mengubah tensor in-place dan juga mengembalikannya aman di TL; di PyTorch murni, ubah salinan (`t.clone()`) bila tensor yang sama dipakai di cache. Nama hook bisa dibentuk dengan `transformer_lens.utilities.get_act_name("z", 5)` (4.x; dulu `utils`).

**`nnsight.LanguageModel`** — *deprecated* sejak nnsight 0.8.0 (16 Okt 2026; di 0.7.0 belum, dicek dari wheel). Dok: https://nnsight.net/ [dicek 200]; README https://github.com/ndif-team/nnsight [dicek].
```text
# nnsight 0.8.4 (introspeksi)
LanguageModel.__init__(self, *args, tokenizer_kwargs: Optional[dict] = None, **kwargs) -> None
   # memancarkan NNsightDeprecationWarning (subkelas FutureWarning, jadi tampil secara default): "LanguageModel is deprecated; use TransformersModel(repo_id, task='text-generation') instead."
TransformersModel.__init__(self, repo_id, *args, task: Optional[str] = None, tokenizer=None, processor=None, image_processor=None,
    feature_extractor=None, peft: Optional[str] = None, autocast_adapter_dtype: bool = True, **kwargs) -> None
trace(self, *inputs, fn=None, **kwargs) | generate(self, *inputs, **kwargs) | scan(self, *inputs, fn=None, **kwargs)
edit(self, *, inplace: bool = False, backend=None) | session(self, backend=None, remote: bool | str = False, blocking: bool = True, ...)
nnsight.save(value, _=None)
```
| parameter | tipe | default | arti |
|---|---|---|---|
| `repo_id` | str atau modul | — | repo Hugging Face (mis. `"openai-community/gpt2"`) |
| `task` | str | None (ditebak dari checkpoint) | pipeline transformers; `LanguageModel` memaksa `"text-generation"` |
| `tokenizer` | tokenizer | None | pakai tokenizer sendiri |
| `peft` | str | None | adapter PEFT |
| `dispatch` (kwargs) | bool | — | True = muat bobot nyata sekarang; bila tidak, model dibangun di meta device dan bobot dimuat saat run pertama |
| `remote` (di `trace`) | bool | False | jalankan di NDIF (butuh API key + internet) |

Return: objek model ber-*envoy*; `model.transformer.h[l].output` dsb. dapat dibaca/ditulis di dalam `trace`. Jebakan: lihat §4.8 (save wadah, urutan eksekusi, tuple attention). Hirarki kelas 0.8.4: `LanguageModel → TransformersModel → HuggingFaceModel → Remotable → Meta → Loadable → Envoy`.

### Kartu tambahan dari kode modul (orchestrator, gelombang 7)

**`torch.nn.Module.register_forward_pre_hook`**: `register_forward_pre_hook(self, hook, *, prepend: bool = False, with_kwargs: bool = False) -> torch.utils.hooks.RemovableHandle` (inspect.signature di venv kursus (Python 3.12.10, scipy 1.18.1, torch 2.16.0+cpu); kartu ditambahkan orchestrator 26 Des 2026 setelah builder M41 memakainya). Mendaftarkan fungsi yang dipanggil **sebelum** forward sebuah modul dengan argumen masukannya; dipakai `llm_mini.hooks` untuk titik masukan seperti residual yang masuk blok dan z per head yang masuk `c_proj` (W_O).

**`llm_mini.hooks.capture`**: `capture(model, points: list[str], layers: list[int] | None = None)` (inspect.signature `project/llm_mini/hooks.py`, 26 Des 2026). Antarmuka gaya LM JavaScript: menangkap aktivasi per titik dan lapis selama satu forward; dict hasilnya baru terisi sesudah blok `with` selesai. Dipakai `sae.py` M42.

## 5. Angka penting & praktik industri

### 5.1 Angka bersumber

| besaran | nilai | sumber (dicek 24 Des 2026) |
|---|---|---|
| sirkuit IOI GPT-2 small | 26 head dalam 7 kelas utama; dievaluasi dengan faithfulness, completeness, minimality | Wang dkk. 2022, abstrak arXiv 2211.00593 |
| head IOI per kelas | name mover 9.6, 9.9, 10.0; negative 10.7, 11.10; S-inhibition 7.3, 7.9, 8.6, 8.10; induction 5.5, 6.9; duplicate 0.1, 3.0; previous token 2.2, 4.11 | teks arXiv 2211.00593 (dicatat R10, FACTS-RISET) |
| causal tracing | noise Gaussian pada embedding subjek, \(\nu = 3\sigma_t\); AIE atas 1.000 pernyataan fakta | Meng dkk. 2022, arXiv 2202.05262v5 §2 dan Lampiran B.1 |
| rekomendasi patching | korupsi STR (in-distribution) bila mungkin; metrik logit difference; patching satu lapis dulu, sliding window hanya bila efek per lapis kecil | Zhang & Nanda 2023 (ICLR 2024), arXiv 2309.16042v2 §6 |
| fase induction head | jendela "2.5e9 to 5e9 token"; ICL score = loss token ke-500 − loss token ke-50 | Olsson dkk. 2022, transformer-circuits.pub (terbit 8 Mar 2022) |
| protokol prefix matching Olsson | 25 token acak (tanpa token paling umum/jarang) diulang 4×, diawali token awal; rata-rata 10 contoh | idem, bagian head evaluator |
| Pythia-14m | head 3.3: 0,013 (langkah 1.000) → 0,765 (2.000) → 0,946 (143.000); 1 langkah = 2.097.152 token | sidecar R16 `checkpoint_training` (inferensi CPU) |
| tuned lens | diuji sampai 20B parameter | Belrose dkk. 2023, abstrak |
| Chinchilla | analisis sirkuit pada 70B (pilihan ganda) | Lieberum dkk. 2023, abstrak |
| konsistensi sirkuit | Pythia 70M–2,8B, 300 miliar token | Tigges dkk. 2024 (NeurIPS 2024), abstrak |
| phantom specialization | 75 sirkuit dari 5 model Pythia (70M–1,4B); inti bersama memulihkan ≥ 99% performa di model > 70M | Bayat Makou dkk. 2026, abstrak arXiv 2606.06267v2 |
| MIB | 2 track, 4 tugas, 5 model; attribution dan mask optimization terbaik untuk lokalisasi sirkuit; DAS terbaik untuk variabel kausal; fitur SAE tidak lebih baik dari neuron | Mueller dkk. 2025 (ICML 2025), abstrak |
| FV vs induction | 12 model; ICL few-shot terutama bergantung pada FV head | Yin & Steinhardt 2025 (ICML 2025), abstrak |
| cakupan TransformerLens | "15,000+ open source language models across 140+ architecture families" | README TransformerLens (main), dibaca 24 Des 2026 |

### 5.2 Angka terukur R41 (CPU, 24 Des 2026)

| besaran | nilai |
|---|---|
| loss stories260K pada korpus uji (1.281 prediksi) | 1,41325 nat/token |
| Δloss ablasi nol satu head: median / maks | 0,0076 / 0,047 (4.3) |
| Δloss ablasi nol satu lapis attention / MLP | 0,11–0,30 / 0,41–0,74 |
| GPT-2: loss ulangan pertama → kedua | 12,32 → 0,42 nat |
| GPT-2: head dengan skor induction > 0,4 / > 0,2 | 11 / 18 dari 144 |
| 260K: loss ulangan pertama → kedua | 12,07 → 11,85 nat (ln 512 = 6,24: token acak lebih buruk dari tebakan seragam) |
| biaya patching residual 260K | 2 arah × 6 titik × T posisi forward; T = 10 → 120 forward; seluruh eksperimen A 4,8 detik |
| biaya ablasi 144 head GPT-2 (batch 8 × 101 token) | 438 detik termasuk antre slot torch |

### 5.3 Praktik yang dianjurkan (aturan praktis, berlabel)

- *Aturan praktis:* selalu tulis **pembanding** (nol/rata-rata/resample), **metrik** (logit difference, loss, peluang), **distribusi** (prompt apa), dan **arah** patching (denoising/noising). Tanpa empat hal ini angka tidak bisa dibandingkan.
- *Aturan praktis:* untuk patching gunakan pasangan prompt **sepanjang token sama** dan berbeda sesedikit mungkin (STR). Pada 260K, nama satu-token (` Lily` 317, ` Tim` 326, ` Timmy`) memudahkan; ` Tom`, ` Ben`, ` Max` terpecah dua token atau lebih.
- *Aturan praktis:* rata-ratakan atas banyak pasangan prompt sebelum menyimpulkan; satu pasangan (seperti di lab) adalah demonstrasi, bukan bukti.
- *Aturan praktis:* untuk probe tampilkan baseline mayoritas, tugas kontrol, dan selektivitas; pakai probe linear sebagai default; pisahkan data latih/uji per dokumen.
- *Aturan praktis:* skor pola (induction, prev-token) hanya menyaring kandidat; konfirmasi dengan ablasi atau patching.
- *Praktik industri yang terdokumentasi:* eksekusi jarak jauh untuk model besar (NDIF lewat nnsight `remote=True`), platform bersama (Neuronpedia: dashboard, steering, circuit tracer, Jacobian lens), dan lens/SAE yang dirilis bersama paper. Praktik internal lab frontier di luar yang dipublikasikan **tidak diketahui**; jangan diklaim.

## 6. Perkembangan terbaru 2025–2026

| tanggal | peristiwa | sumber primer | mengapa penting untuk M41 |
|---|---|---|---|
| 27 Jan 2025 | *Open Problems in Mechanistic Interpretability* (Sharkey, Chughtai, Batson, Lindsey, +25) | arXiv 2501.16496 | peta masalah terbuka: metode perlu perbaikan konseptual dan praktis; bahan `s-batas-metode` |
| 19 Feb 2025 | Yin & Steinhardt, *Which Attention Heads Matter for In-Context Learning?* (ICML 2025) | arXiv 2502.14010 | ICL few-shot bergantung terutama pada FV head; banyak FV head bermula sebagai induction head |
| 27 Mar 2025 | Anthropic "Tracing the thoughts of a large language model" (attribution graph) | video resmi `Bj9BD2D3DzA` | jembatan ke M42 (attribution graph milik M42) |
| 17 Apr 2025 | MIB: *A Mechanistic Interpretability Benchmark* (ICML 2025) | arXiv 2504.13151 | benchmark bersama untuk metode lokalisasi; attribution patching dan mask optimization unggul |
| 21 Jul 2025 → 17 Apr 2026 | TransformerLens 3.0 (alpha → rilis): `TransformerBridge` di atas model HF | PyPI riwayat rilis | pergeseran dari reimplementasi arsitektur ke "bridge" di atas transformers |
| 21 Agu 2025 → 16 Okt 2026 | nnsight 0.5.0 → 0.8.0; `LanguageModel` deprecated di 0.8.0 | PyPI + wheel 0.7.0/0.8.0 | kode tutorial lama memancarkan peringatan; pakai `TransformersModel` |
| 2 Nov 2025 | Musat dkk., *On the Emergence of Induction Heads for In-Context Learning* (rev. 8 Jan 2026) | arXiv 2511.01033 | teori pembentukan induction head pada Transformer 2 lapis |
| 21 Nov 2025 | Aoyama, Wilcox, Schneider, *Predicting the Emergence of Induction Heads in Language Model Pretraining* (ICML 2026) | arXiv 2511.16893v3 | ukuran batch + konteks memprediksi titik munculnya IH; frekuensi/keandalan bigram berpengaruh |
| 4 Jun 2026 | Bayat Makou dkk., *Many Circuits, One Mechanism* (TMLR 2026) | arXiv 2606.06267 | *phantom specialization*: beda struktur sirkuit ≠ beda mekanisme |
| 6 Jul 2026 | Anthropic, *Verbalizable Representations Form a Global Workspace in Language Models* (Jacobian lens) | transformer-circuits.pub/2026/workspace | penerus logit/tuned lens; kode `jlens` (tidak dipelihara) dan demo Neuronpedia |
| 21 Sep 2026 | TransformerLens 4.0.0: seluruh tumpukan `Hooked*` dihapus | PyPI + `migrating_to_v4.md` | kartu fungsi `meta.fns` M41 harus memakai jalur bridge |
| Okt 2026 | J++ lens (Ayonrinde & Lindsey), Anthropic Fellows | transformer-circuits.pub/2026/october-update | lens per klaster; "drop-in replacement" J-lens |
| 6 Des 2026 | TransformerLens 4.5.0 (versi terbaru per 24 Des 2026) | PyPI | meminta transformers < 5.24 |
| Des 2026 | Neuronpedia: halaman depan menampilkan Jacobian Lens (Qwen 3.6 27B), NLA, Assistant Axis, Circuit Tracer, interp-engine; pos blog Desember "Looped Transformers: Inkling 2 Mini" | neuronpedia.org (dibaca 24 Des 2026) | platform tempat pembaca bisa mencoba lens dan sirkuit pada model besar tanpa GPU |

**Yang belum diverifikasi dan tidak ditulis sebagai fakta:** detail isi fitur NLA dan Assistant Axis (milik M42), dan klaim performa J-lens di luar yang tertulis di README/pembaruan Oktober.

## 7. Spesifikasi lab interaktif

Semua lab 260K memakai `LM.load(VAI.weights['stories260k'])`. Prasyarat library (usulan tambahan untuk FOUNDATION-SPEC §3.2, lihat §15): `opts.capture` menerima `z[l]` (T × 8 × 8) dan `final_scale` (T); `opts.patch` menerima `{point, pos|null, head|null, value}` termasuk `z[l]`; `opts.ablate` menerima `{layer, head, mode: 'zero'|'mean'|'resample', mean, source}`. Toleransi paritas JS (float32) ↔ Python: logit ±2·10⁻⁴, peluang ±0,002, metrik ternormalisasi ±0,003, akurasi probe ±1 token uji (±0,0031).

### 7.1 `lab-logit-lens` — Logit Lens (2D, aset nyata)

- **Tujuan / yang harus disadari:** prediksi tidak muncul tiba-tiba di layer terakhir; ia dibentuk bertahap. Baris embedding adalah cermin input, bukan prediksi.
- **Data:** aset `stories260k`; tiga prompt bawaan ("Lily was very happy because", "Once upon a time, there was a little kid named Lily. One day,", "Once upon a time") + kotak teks bebas.
- **Algoritma:**
```text
ids = tok.encode(prompt)                         // BOS 1 + spasi dummy + BPE greedy (aturan llama2.c)
{logits, acts} = model.run(ids, {capture: ['resid_pre[0]','resid_post[0..4]']})
for l in 0..5: X = (l==0 ? acts.resid_pre[0] : acts.resid_post[l-1])          // (T, 64)
   for t: s = sqrt(mean(X[t]^2) + 1e-5); h = g_final ⊙ X[t] / s; p = softmax(h · W_E^T)
          top1[l][t] = argmax p; benar[t] = (t < T-1) ? ids[t+1] : argmax(logits[T-1])
          warna[l][t] = p[benar[t]]
```
- **Kontrol:** kotak prompt (maks. 120 token; lebih → potong + pesan); pilihan warna "p token benar" (default) / "p top-1"; klik sel → panel top-5 token di lapis itu; tombol "sembunyikan baris embedding".
- **Visual:** tabel 6 baris (embed, b0…b4) × T kolom; isi sel = token top-1 (spasi tampil sebagai `␣`), latar = skala sekuensial 0…1. Panel kanan: garis p(token benar di posisi terpilih) terhadap lapis. Label baris embedding: "cermin input (tied embedding)".
- **Vektor uji** (Python, dijalankan):
  1. "Once upon a time" → ids `[1, 403, 407, 261, 378]`; warna kolom terakhir (`,`) per lapis `[0.0, 0.0, 0.0001, 0.6644, 0.8874, 0.9688]`; baris b4 top-1 `[' Once',' upon',' a',' time',',']`; baris warna lengkap: embed `[0,0.0003,0,0,0]`, b0 `[0.7476,0.0005,0,0,0]`, b1 `[0.9115,0.0252,0,0.0001,0.0001]`, b2 `[0.7245,0.0957,0,0.0004,0.6644]`, b3 `[0.5229,0.9313,0.0004,0.0564,0.8874]`, b4 `[0.7837,0.9826,0.988,0.9993,0.9688]`.
  2. "Lily was very happy because" → kolom terakhir p(` she`) `[0, 0, 0.0498, 0.2048, 0.2591, 0.5756]`, peringkat `[96, 9, 3, 2, 1, 1]`; baris warna b4 `[0.0111, 0.1525, 0.0626, 0.0224, 0.0877, 0.9573, 0.9993, 0.9993, 0.9998, 0.5756]`.
  3. Baris embedding: top-1 = token input di setiap posisi (100% pada 8 cerita korpus uji, 1.289/1.289).
  4. Baris b4 = logit model: selisih maksimum 0.
- **Kasus tepi:** prompt kosong → hanya BOS (1 kolom, warna pakai argmax); karakter non-ASCII → token byte `<0xNN>` (tampilkan apa adanya); teks > 512 token → tolak.

### 7.2 `lab-geometri-residual-3d` — Lintasan Token di Residual Stream (3D, aset nyata)

- **Tujuan / yang harus disadari:** layer menggeser representasi sedikit demi sedikit ke arah token yang akan diprediksi; norma tumbuh, jadi geometri harus dibaca sesudah normalisasi.
- **Data:** prompt bawaan "Lily was very happy because" (10 token) + kotak teks (≤ 24 token).
- **Algoritma:**
```text
R[l][t] = resid di titik l (embed, b0..b4), dibagi RMS-nya sendiri: R[l][t] / sqrt(mean(R^2)+1e-5)
X = stack semua 6T vektor (64-d); mu = mean(X); [U,S,V] = svd(X - mu); P = (X - mu) · V[:3]^T
tanda: untuk tiap PC k, bila komponen |terbesar| V[k] negatif → kalikan V[k] dan P[:,k] dengan -1
evr = S^2 / sum(S^2)
target = W_E[argmax logits[t]] (opsional, dinormalkan dan diproyeksikan dengan mu, V yang sama)
```
- **Kontrol:** slider "sampai lapis" (0–5) yang menganimasikan lintasan; pilihan "normalisasi RMS" on/off (off memperlihatkan dominasi norma); toggle "tampilkan arah token target"; klik token → sorot lintasannya dan tampilkan kosinus ke target per lapis.
- **Visual:** `V3.points` + `V3.tube` per token (warna urut posisi, viridis), label token di titik akhir, panah tipis ke titik target bila aktif; panel 2D kecil: batang norma per lapis dan garis kosinus. Teks peringatan tetap: "3 komponen utama hanya menjelaskan 38,9% variansi".
- **Vektor uji:**
  1. EVR tiga PC: `[0.1679, 0.1119, 0.1094]`.
  2. Koordinat token terakhir (`se`) per lapis: embed `[-3.0013, 3.573, -1.7602]`, b0 `[-0.2846, 1.8154, -0.9092]`, b1 `[1.8138, -1.2049, 0.5456]`, b2 `[2.3312, -1.4171, 0.559]`, b3 `[3.0463, -0.9224, 0.8242]`, b4 `[3.0326, -0.6254, 1.1178]` (toleransi ±0,01; float32).
  3. Norma rata-rata (tanpa normalisasi) per lapis: `[1.961, 4.223, 5.985, 7.626, 10.577, 13.124]`.
  4. Kosinus \(g\odot\hat x\) posisi akhir ke \(W_E[\text{` she`}]\): `[0.1079, 0.3039, 0.3388, 0.3556, 0.3602, 0.3872]`.
- **Kasus tepi:** T = 1 (hanya BOS) → 6 titik saja; SVD dengan T kecil tetap jalan (6T ≥ 3); perbedaan tanda PC antar implementasi diatasi aturan tanda di atas.

### 7.3 `lab-ablasi-head` — Mematikan Head Satu per Satu (2D, aset nyata)

- **Tujuan / yang harus disadari:** sebagian besar head bisa dimatikan tanpa banyak akibat pada loss umum; segelintir sangat menentukan untuk perilaku tertentu; pilihan pembanding mengubah peringkat.
- **Data:** korpus uji (8 cerita, sidecar `korpus_uji_260k`, 1.289 token, 1.281 prediksi) untuk loss; prompt "Lily was very happy because" untuk metrik tugas (` she` vs ` he`).
- **Algoritma:**
```text
saat muat: untuk tiap cerita jalankan model, simpan z[l] (T×8×8); zmean[l][h] = rata-rata z[l][:,h] atas semua posisi semua cerita (termasuk BOS)
loss(A) = rata-rata NLL token berikutnya atas 8 cerita dengan himpunan ablasi A
  ablasi 'zero': z[l][:,h] = 0 ; 'mean': z[l][:,h] = zmean[l][h] ; 'resample': z[l][:,h] = z_src[p mod T_src][h], src = cerita (i+4) mod 8
LD(A) = logit(' she') - logit(' he') di posisi akhir prompt; tampilkan juga top-5
peta latar: Δloss satu head (40 nilai) per mode — dihitung saat muat (40 × 8 forward per mode) atau diambil dari sidecar
```
- **Kontrol:** kisi 5 × 8 yang bisa diklik (multi-pilih); mode nol/rata-rata/resample; tombol reset; pilihan metrik latar (Δloss / ΔLD); tombol "urutkan".
- **Visual:** heatmap Δloss satu head sebagai latar (skala 0…0,07), sel terpilih bergaris tebal; panel: angka loss korpus dan Δ, batang p(` she`)/p(` he`), top-5, dan teks greedy 20 token (berubah hanya bila argmax berubah — tulis ini di UI).
- **Vektor uji** (loss bersih 1,41325):
  1. nol {4.3} → Δloss +0,04739; rata-rata {4.3} → +0,04642; resample {4.3} → +0,06485.
  2. nol {0.1} → +0,00789; rata-rata {0.1} → +0,02015; resample {0.1} → +0,03374 (pembanding mengubah peringkat).
  3. Metrik tugas: bersih LD 1,4200, p(` she`) 0,5756, p(` he`) 0,1391; nol {4.2} → LD 0,2418, p(` she`) 0,3399; nol {4.2, 4.0} → LD −0,6058, top-1 ` he` 0,3962; nol {4.2, 4.0, 4.4} → LD −1,2868.
  4. nol 8 head lapis 4 → LD −1,2064, top-3 ` he` 0,3937 · ` it` 0,1828 · ` she` 0,1178.
  5. zmean lapis 4 head 2: `[-0.137653, -0.023433, -0.223886, 0.056549, -0.026269, -0.00324, -0.077498, 0.018746]`.
- **Kasus tepi:** semua 40 head diablasi (model tetap jalan; loss naik besar); waktu: tiap klik = 8 forward korpus + 1 forward prompt; bila > 300 ms, hitung loss di Web Worker atau tunda dengan indikator.

### 7.4 `lab-patching` — Activation Patching (2D, aset nyata)

- **Tujuan / yang harus disadari:** informasi yang menentukan jawaban berpindah dari posisi kata kunci ke posisi akhir pada lapis tertentu (260K: lapis 4 untuk gender, lapis 2 untuk salin nama).
- **Data:** dua pasangan bawaan (sidecar `patching_260k`) + pasangan kustom (harus sama panjang token; tolak dengan pesan bila tidak).
  - A: "Lily was very happy because" / "Tim was very happy because", a = ` she`, b = ` he`.
  - B: "Once upon a time, there was a little kid named Lily. One day," / "…named Tim. One day,", a = ` Lily`, b = ` Tim`.
- **Algoritma:**
```text
run bersih dan rusak dengan capture semua titik; LDc, LDr
untuk tiap titik P (resid_pre[0..4], resid_post[4]) dan posisi t:
   denoise: jalankan rusak dengan patch {P, t, nilai = bersih.P[t]};  m = (LD - LDr) / (LDc - LDr)
   noise:   jalankan bersih dengan patch {P, t, nilai = rusak.P[t]};  m dengan rumus yang sama
mode komponen: P ∈ {attn_out[l], mlp_out[l]}; mode head: P = z[l], head h, posisi semua atau akhir
```
- **Kontrol:** pilihan pasangan; arah (denoising default / noising); granularitas (residual / komponen / head); metrik (ternormalisasi default / LD mentah); klik sel → tampilkan top-5 run tambal dan pola attention head terpilih dari posisi akhir.
- **Visual:** heatmap 6 × T (residual), 10 × T (komponen), 5 × 8 (head); skala divergen −0,2…1,2 dengan 0 putih dan 1 biru; token di sumbu x, token yang berbeda disorot; panah anotasi otomatis pada sel dengan pemulihan ≥ 0,5 yang pertama kali muncul di posisi akhir ("di sinilah informasi tiba").
- **Vektor uji:**
  1. A: LDc 1,42001, LDr −2,91582; denoise resid_pre[3] = `[0, 0.9572, -0.0042, -0.0005, -0.0016, 0.0015, -0.001, -0.0002, 0.0005, 0.066]`; resid_post[4] = `[0,…,0, 1.0]`.
  2. A: denoise attn_out[4] posisi akhir 0,9584; mlp_out[4] posisi akhir 0,3554; z head 4.2 posisi akhir 0,7128; 4.0 0,2245; z head 2.6 semua posisi 0,1334.
  3. A: noise resid_pre[4] = `[1.0, 0.0581, 1.0017, 1.0004, 1.0012, 0.9985, 0.9999, 1.0001, 0.9998, 0.9594]`.
  4. B: LDc 6,37364, LDr −2,71444; denoise resid_pre[3] posisi 13/14/17 = 0,3221 / 0,1235 / 0,6402; z head 2.6 semua posisi 0,7621, posisi akhir 0,5945.
  5. Pola dari posisi akhir (bersih A): head 4.2 → ` Lily` 0,872; head 4.0 → BOS 0,721, ` Lily` 0,200.
- **Kasus tepi:** LDc = LDr (prompt identik) → pembagi nol, tampilkan "pasangan tidak berbeda"; nilai < 0 atau > 1 tetap ditampilkan (komponen negatif/penguat) dengan catatan; pasangan beda panjang → tolak.

### 7.5 `lab-probing` — Linear Probe & Tugas Kontrol (2D, training live, aset nyata)

- **Tujuan / yang harus disadari:** akurasi probe tinggi belum membuktikan model memakai informasi itu; tugas kontrol memisahkan "informasi ada di representasi" dari "probe menghafal".
- **Data:** aktivasi nyata 260K pada korpus uji (dihitung di browser saat muat: 6 titik × 1.281 token × 64). Label asli: token di dalam kutipan (hitung karakter `"` pada teks token sebelum posisi t; ganjil = di dalam); BOS dibuang. Label kontrol: `r = Rng(41)`; untuk ID 0…511 berurutan `ctrl[id] = r.uniform() < 0.2523 ? 1 : 0` (0,2523 = fraksi positif data latih). Latih = cerita 0–5 (959 token), uji = cerita 6–7 (322 token).
- **Algoritma (training live, deterministik):**
```text
fitur x = resid / sqrt(mean(resid^2) + 1e-5)        // float64
w = 0 (64), b = 0; ulangi 500 epoch: p = σ(Xw + b); g = p - y
   w ← w - 1.0 · (Xᵀg / n + 0.001 · w);  b ← b - 1.0 · mean(g)
akurasi = mean((σ(Xw+b) > 0.5) == y); selektivitas = akurasi_uji(asli) - akurasi_uji(kontrol)
```
- **Kontrol:** pilihan titik (6); tombol "latih asli", "latih kontrol", "latih semua lapis"; kurva loss per epoch hidup; centang "baseline mayoritas"; pilihan probe linear (live) / MLP-256 (angka rekaman sidecar, berlabel "rekaman Python").
- **Visual:** batang per lapis (asli, kontrol, garis baseline 0,829); garis selektivitas; pita token cerita uji dengan warna label benar vs prediksi; panel opsional "uji kausal" (angka sidecar).
- **Vektor uji:**
  1. Data: n 1.281; latih 959 (positif 0,2523); uji 322 (positif 0,1708; mayoritas 0,8292); kontrol: positif latih 0,2106, mayoritas uji 0,8354.
  2. Label kontrol ID 0–19: `[0,0,0,0,0,0,0,0,1,0,0,0,0,0,0,1,0,0,0,0]`.
  3. Akurasi uji GD (asli / kontrol): embed 0,8354 / 0,8975; b0 0,7981 / 0,9099; b1 0,8758 / 0,8323; b2 0,8602 / 0,8323; b3 0,9224 / 0,8137; b4 0,9255 / 0,8292.
  4. Probe b4 asli: ‖w‖ 3,6405, b −2,7487 (toleransi ±0,01).
  5. MLP-256 (rekaman): kontrol uji embed 0,9969 → selektivitas −0,1553; b4 asli 0,9658, kontrol 0,8789 → +0,0870.
  6. Uji kausal (rekaman): hapus arah beda-rata-rata di b2 → loss penutup kutipan 0,8717 → 1,5723; arah acak 0,8438; loss semua token 1,4132 → 1,5189 / 1,4430.
- **Kasus tepi:** token berisi lebih dari satu `"` (hitung semua karakter); kelas tak seimbang (selalu tampilkan baseline); jangan acak urutan data (determinisme); 500 epoch × 6 titik × 2 tugas ≈ 6 × 10⁸ operasi ringan → jalankan per titik dengan progres.

### 7.6 `lab-induction` — Mencari Induction Head (2D, aset nyata)

- **Tujuan / yang harus disadari:** kemampuan menyalin pola dari konteks dikerjakan oleh head tertentu yang muncul pada titik tertentu selama training; model 260K tidak punya head itu.
- **Data:** tiga tab. (1) **260K live:** sekuens dibangkitkan di browser. (2) **GPT-2 small:** aset `gpt2-induction` (12 × 12 skor induction/prev/duplicate, Δloss ablasi rata-rata, loss per posisi, pola 101 × 101 lima head). (3) **Pythia-14m sepanjang training:** aset `checkpoint-training` (M16): `skor_induksi_per_head` dan `skor_prev_per_head` (24 head), `induksi_loss_ulangan1/2` untuk 12 checkpoint.
- **Algoritma (tab 1):**
```text
r = Rng(seed); s = [r.int(259, 511) for n kali]; ids = [1] + s + s     // BOS 1
for 8 sekuens: run dengan capture attn_pattern[l]; A = pola (8, 2n+1, 2n+1)
skor_induksi[l][h] = mean_q A[h][q][q-n+1], q = n+1..2n ;  skor_dup: q-n ;  skor_prev: A[h][q][q-1], q = 2..2n
loss per posisi = -log p(ids[i+1]); bandingkan rata-rata ulangan 1 (i = 1..n-1) dan ulangan 2 (i = n..2n-1)
```
- **Kontrol:** tab model; (tab 1) seed (default 1948), panjang n (10–100, default 50); jenis skor (induction/prev/duplicate); klik head → pola attention dengan garis diagonal offset −(n−1) disorot; (tab 3) slider checkpoint 12 posisi dengan label token dilihat.
- **Visual:** heatmap L × H skor; matriks attention head terpilih; kurva loss per posisi dengan pita "ulangan 1" dan "ulangan 2"; tab 3: heatmap 6 × 4 per checkpoint + garis skor head 3.3 dan loss ulangan 2 terhadap log(token).
- **Vektor uji:**
  1. 260K, seed 1948, n 50, 8 sekuens: sekuens pertama `[1, 329, 457, 491, 477, 269, 498, 320, 281, 333, 367, 364, …]`; skor induction maksimum 0,0161 (head 4.0); loss ulangan 1/2 12,0664 / 11,8467; prev 3.6 0,739; duplicate maksimum 0,0167.
  2. GPT-2 (sidecar): induction 5.5 0,9408; 6.9 0,9313; prev 4.11 0,9886; duplicate 3.0 0,6771; loss ulangan 1/2 12,3191 / 0,4239; loss per posisi indeks 50/51/52 = 9,958 / 2,162 / 1,611 (indeks 50 = token pertama ulangan kedua, belum bisa ditebak).
  3. GPT-2 Δloss ablasi rata-rata: 0.3 +0,732; 5.1 +0,6833; 4.11 +0,2177.
  4. Pythia-14m head 3.3: langkah 1.000 → 0,0127; 2.000 → 0,7653; 143.000 → 0,9463; loss ulangan 2: 12,6526 → 7,7407 → 1,8436.
- **Kasus tepi:** n kecil (10) memberi skor lebih bising; posisi \(q=2n\) menunjuk token pertama ulangan kedua (benar menurut definisi); GPT-2 tidak berjalan di browser (hanya angka praterhitung; tulis ini di UI).

## 8. Spesifikasi gambar, diagram & storyboard video

Semua digambar ulang sebagai SVG; tidak ada gambar paper yang disalin.

**G1 — Residual stream sebagai jumlah kontribusi.** Garis tebal vertikal (stream) dari "embedding ` Lily`…" di bawah ke "unembedding" di atas. Di kanan, lima blok; tiap blok punya dua kotak (Attn l dengan 8 sub-kotak head kecil, MLP l) yang membaca dari stream lewat panah tipis berlabel "RMSNorm" dan menulis kembali lewat simbol ⊕. Di kiri, persamaan \(x_L = x_0+\sum_{l,h}W_O^{(l,h)}z_{l,h}+\sum_l m_l\) dengan hitungan "1 + 40 + 5 = 46 suku". Inset batang: norma stream per titik (1,96; 4,22; 5,99; 7,63; 10,58; 13,12). Inset kedua: batang DLA 11 komponen untuk ` she` − ` he` (−0,200; −0,176; +0,232; +0,126; +0,572; +0,164; −0,523; +0,442; −0,442; +2,369; −1,143), jumlah 1,420. Diadaptasi dari gagasan "residual stream as communication channel" (Elhage dkk. 2021).

**G2 — Logit lens: proyeksi tiap layer ke vocabulary.** Stream vertikal yang sama; dari enam titik baca (embed, b0…b4) keluar cabang horizontal "RMSNorm akhir → \(W_U\)" ke kartu kecil berisi top-3 token dan p(` she`): 0,000 / 0,000 / 0,050 / 0,205 / 0,259 / 0,576. Kartu embed diberi cap "cermin input". Kotak kecil di bawah membandingkan tiga lensa: logit lens (\(J=I\)), tuned lens (\(A_l x+b_l\) dilatih), Jacobian lens (\(J_l=\mathbb{E}[\partial h_{\text{final}}/\partial h_l]\)). Diadaptasi dari nostalgebraist 2020, Belrose dkk. 2023, Gurnee dkk. 2026.

**G3 — Tiga jenis ablasi.** Tiga panel berdampingan, masing-masing satu head dengan keluaran \(z\) (vektor 8 kotak berwarna sesuai nilai): (a) nol: kotak abu-abu "0"; (b) rata-rata: kotak berisi \(\bar z\) (warna rata-rata, ikon "Σ/N"); (c) resample: kotak berisi \(z\) dari prompt lain (miniatur prompt kedua). Di bawah tiap panel: Δloss head 0.1 = 0,008 / 0,020 / 0,034, dan kalimat "peringkat berubah karena pembanding berubah". Pita bawah: histogram 40 nilai Δloss (nol) memperlihatkan banyak head di dekat 0 dan ekor kecil (4.3, 4.2, 2.6).

**G4 — Activation patching: run bersih, run rusak, run tambal.** Tiga baris horizontal run (token "Lily/Tim was very happy because" di bawah tiap baris, 5 blok bertumpuk). Baris bersih biru, rusak oranye, tambal oranye dengan satu sel biru (resid_pre[3] di posisi ` Lily`) dan panah biru dari baris bersih ke sel itu. Di kanan tiap baris: kartu p(` she`)/p(` he`) dan LD (1,420; −2,916; terpulih 0,957). Di bawah: rumus metrik ternormalisasi dan mini-heatmap 6 × 10 (dua kolom terang: posisi nama di lapis 0–4 dan posisi akhir di b4). Label sisi: "denoising = cukup? · noising = perlu?". Diadaptasi dari skema Heimersheim & Nanda 2024 dan Zhang & Nanda 2023.

**G5 — Mekanisme induction head (dua head bekerja berantai).** Barisan token "… Harry Potter … Harry ?" (atau token acak A B … A ?). Lapis awal: previous-token head menggambar panah dari "Potter" ke "Harry" sebelumnya dan menulis "token sebelumku = Harry" ke posisi "Potter" (kotak catatan kecil). Lapis akhir: induction head di posisi "Harry" kedua; query "Harry" mencocokkan key "token sebelumku = Harry" (label K-composition), panah attention ke "Potter", lalu OV menyalin "Potter" ke logit. Inset: heatmap pola GPT-2 head 5.5 dengan garis diagonal offset −49 dan angka skor 0,941; inset kedua: kurva skor head 3.3 Pythia-14m terhadap token (0,013 → 0,765 antara 2,1 dan 4,2 miliar token). Diadaptasi dari Elhage dkk. 2021 dan Olsson dkk. 2022.

**G6 — Peta metode: korelasional vs kausal.** Bidang dua sumbu: x = "biaya komputasi" (murah → mahal), y = "kekuatan klaim" (korelasional → kausal). Titik: peta attention, logit lens, DLA, probe (bawah kiri); tuned/J-lens (bawah tengah); ablasi, activation patching, attribution patching (atas tengah); sirkuit dengan kriteria faithfulness (atas kanan). Tiap titik membawa label "boleh: … / tidak boleh: …" singkat (isi tabel §2.11). Panah putus-putus dari probe ke "uji arah (amnesic)" menunjukkan cara naik dari korelasi ke kausal. Pojok kanan atas: "→ M42: fitur, SAE, attribution graph".

**Storyboard video:** spesifikasi modul tidak menetapkan kandidat video (`videos: []`), jadi tidak ada storyboard wajib. Usulan opsional (60–90 detik, untuk builder bila ada waktu) "Satu informasi, lima lapis": (1) 0–10 s prompt "Lily was very happy because" dan tebakan ` she` 58%; (2) 10–25 s logit lens per lapis, angka 0 → 0,05 → 0,20 → 0,26 → 0,58; (3) 25–45 s ganti Lily → Tim, tebakan ` he` 73%; (4) 45–70 s heatmap patching mengisi sel demi sel, panah "informasi tiba di lapis 4"; (5) 70–90 s matikan head 4.2 dan 4.0 → ` he` menang; teks "dua dari 40 head". Data: sidecar `logit_lens_260k`, `patching_260k`, `ablasi_head_260k`.

## 9. Kesalahan umum, miskonsepsi & tips debugging

### 9.1 Miskonsepsi wajib (spesifikasi) dan bantahannya

| miskonsepsi | bantahan singkat | bukti di modul |
|---|---|---|
| "Peta attention sudah menjelaskan model." | Pola hanya menunjukkan ke mana head membaca; apa yang ditulis dan apakah dipakai butuh DLA/ablasi/patching. | Head 4.0 260K: 0,721 ke BOS tetapi DLA +0,676; GPT-2 10.7: bobot 0,825 ke nama benar, kontribusi −2,25 (R10); 5.5 skor tertinggi tetapi bukan yang paling merusak bila diablasi. |
| "Kalau probe bisa membaca X, model memakai X." | Probe mengukur keterbacaan; pemakaian butuh intervensi. Probe kuat bisa menghafal. | Tugas kontrol embedding 0,898 (MLP 0,997); uji arah: menghapus arah "di dalam kutipan" menaikkan loss penutup kutipan 0,872 → 1,572. |
| "Mengablasi dengan nol adalah pembanding yang netral." | Nol bisa di luar distribusi; rata-rata dan resample memberi angka dan peringkat lain. | Head 0.1: 0,008 / 0,020 / 0,034; median resample 2× median nol; Miller dkk. 2024. |
| "Sirkuit yang ditemukan pada model kecil pasti berlaku pada model besar." | Bukti campuran; berlaku untuk model, tugas, distribusi, dan metode tertentu. | GPT-2 punya induction head, 260K tidak; Lieberum 2023 (70B: parsial); Tigges 2024 (konsisten dalam Pythia); Bayat Makou 2026 (struktur sirkuit tidak unik). |

### 9.2 Miskonsepsi tambahan

- *"Logit lens menunjukkan apa yang dipikirkan model di tiap lapis."* Ia menunjukkan apa yang terbaca bila residual dipaksa memakai basis lapis akhir; di lapis awal model tied hasilnya cermin input (100% pada korpus uji).
- *"Head dengan Δloss kecil tidak penting."* Penting untuk *apa*? Head 4.2 hanya +0,035 nat pada loss korpus, tetapi bersama 4.0 membalik ` she` → ` he`. Self-repair (Hydra effect) juga menyembunyikan kepentingan.
- *"DLA menangkap semua kepentingan."* DLA hanya jalur langsung ke logit; komponen yang menyiapkan informasi untuk komponen lain bisa ber-DLA kecil.
- *"Hasil patching satu pasangan prompt berlaku umum."* Satu pasangan = demonstrasi; rata-ratakan atas banyak pasangan dan uji distribusi lain.
- *"Induction head = seluruh in-context learning."* Yin & Steinhardt 2025: ICL few-shot terutama bergantung pada FV head; Olsson dkk. sendiri menyebut bukti untuk model besar "correlational".
- *"Subruang yang berhasil di-patch adalah fitur yang dipakai model."* Makelov dkk. 2023: efeknya bisa lewat jalur paralel yang dorman.

### 9.3 Tips debugging (terukur atau dari dokumentasi)

1. **Hook tidak dilepas** → run berikutnya ikut termodifikasi. Pakai context manager (`hooks_proto.hooks`) atau `reset_hooks_end=True` (default TL). Uji wajib `hooks.py`: tanpa hook, logit identik (`torch.equal`).
2. **Mengubah tensor in-place yang juga disimpan di cache** → cache ikut berubah. Selalu `t = t.clone()` di fungsi hook PyTorch murni.
3. **Peta attention kosong di transformers 5.27.1** kecuali `attn_implementation="eager"` (FACTS §2). TL dan nnsight punya jalur sendiri; model proyek M13 memakai SDPA sehingga pola harus dihitung ulang dari Q/K (`attention_pattern`, paritas 1,2·10⁻⁶).
4. **fp16 + eager di CPU memberi NaN** (Pythia step 143.000, R16): muat dengan `dtype=torch.float32`.
5. **BOS:** TransformerLens menambahkan BOS secara default (`prepend_bos`), tokenizer GPT-2 HF tidak; posisi bergeser satu dan skor induction berubah. Skor R41 selalu memakai BOS eksplisit (50256 untuk GPT-2, 1 untuk 260K).
6. **Nama multi-token** merusak metrik satu-token: di tok512, ` Lily` (317) dan ` Tim` (326) satu token, tetapi ` Tom` = ` T` + `om`, ` Ben` = ` B` + `en`. Cek dengan tokenizer sebelum membuat pasangan.
7. **Pasangan beda panjang** membuat posisi tidak sejajar; patching per posisi menjadi tidak bermakna.
8. **DLA pada LayerNorm** harus memusatkan tiap komponen dan membekukan skala; bias LayerNorm adalah suku terpisah.
9. **GQA:** pada 260K dua query head berbagi satu KV head (head h memakai KV ⌊h/2⌋). Untuk mengablasi satu head, ubah `z` head itu, bukan K/V (yang akan mengenai dua head).
10. **RoPE 260K memakai pasangan bertetangga** (FOUNDATION-SPEC §3.4); kode gaya HF (`rotate_half`) memberi pola salah tanpa error.
11. **TL 4.x tanpa `enable_compatibility_mode()`** memakai bobot HF mentah; angka per komponen berbeda dari tutorial lama (logit diff sama, karena pemusatan unembedding hanya menggeser konstanta).
12. **nnsight 0.8:** simpan wadah dengan `nnsight.save([...])`; akses modul sesuai urutan eksekusi (`OutOfOrderError`); `attn.output` GPT-2 berupa tuple.
13. **Rata-rata untuk ablasi** harus dihitung pada distribusi yang disebutkan (R41: semua posisi 8 cerita termasuk BOS); mengubah distribusi mengubah angka.
14. **Toleransi JS vs Python:** model 260K di JS float32; jangan membandingkan pada 6 desimal. Toleransi lab §7.

## 10. Bank soal kuis

1. (Hitungan) Pada patching, LD bersih = 1,42, LD rusak = −2,92. Sesudah menambal satu titik, LD = −0,06. Berapa pemulihan ternormalisasi?
   - A. 0,04 · B. 0,66 · C. 0,34 · D. 1,00
   - **Jawaban: 1 (B).** (−0,06 − (−2,92)) / (1,42 − (−2,92)) = 2,86 / 4,34 = 0,659.
2. (Hitungan) DLA untuk ` she` − ` he`: attention lapis 4 menyumbang +2,37, MLP lapis 4 −1,14, dan sembilan komponen lain berjumlah +0,19. Berapa logit diff di posisi akhir (skala norm dibekukan)?
   - A. 3,70 · B. 1,42 · C. −1,42 · D. 1,04
   - **Jawaban: 1 (B).** DLA eksak bila skala dibekukan, jadi jumlahnya sama dengan logit diff: 2,37 − 1,14 + 0,19 = 1,42.
3. (Hitungan) Probe mencapai akurasi uji 0,92 pada tugas asli dan 0,81 pada tugas kontrol; baseline mayoritas 0,83. Berapa selektivitasnya, dan apakah akurasi asli jauh di atas baseline?
   - A. 0,11; ya, 0,09 di atas baseline · B. 0,09; tidak · C. 0,11; tidak, sama dengan baseline · D. −0,11; ya
   - **Jawaban: 0 (A).** Selektivitas = 0,92 − 0,81 = 0,11; 0,92 − 0,83 = 0,09 di atas baseline. Kedua angka harus dilaporkan bersama.
4. (Hitungan) Sekuens BOS A B C D A B C D (posisi 0–8, n = 4). Induction head yang sempurna, pada query posisi 7 (C kedua), memberi attention terbesar ke posisi berapa?
   - A. 3 · B. 4 · C. 6 · D. 2
   - **Jawaban: 1 (B).** Posisi sesudah kemunculan sebelumnya: q − n + 1 = 7 − 4 + 1 = 4 (token D), yang akan disalin sebagai tebakan.
5. (Hitungan) Satu blok attention stories260K: Q 64→64, K dan V 64→32 (GQA, 4 KV head × 8), O 64→64, tanpa bias. Berapa parameternya?
   - A. 16.384 · B. 12.288 · C. 8.192 · D. 45.440
   - **Jawaban: 1 (B).** 4.096 + 2.048 + 2.048 + 4.096 = 12.288. (45.440 adalah satu blok lengkap termasuk MLP dan norm.)
6. Mengapa baris "embedding" pada logit lens stories260K menebak token input itu sendiri di 100% posisi?
   - A. Model rusak · B. Unembedding = embedding (tied), sehingga jalur langsung memberi skor terbesar pada token itu sendiri · C. RoPE belum diterapkan · D. Softmax temperature terlalu tinggi
   - **Jawaban: 1 (B).** Suku \(e_t\cdot e_t\) mendominasi; Elhage dkk. menyebut \(W_UW_E\) "direct path". Baris ini cermin input, bukan prediksi.
7. Dalam denoising (run rusak ditambal dari run bersih), pemulihan 0,96 pada residual di posisi nama lapis 3 berarti…
   - A. Komponen itu perlu untuk perilaku · B. Aktivasi di titik itu cukup membawa informasi yang menentukan jawaban · C. Model memakai head lapis 3 · D. Lapis 3 tidak penting
   - **Jawaban: 1 (B).** Denoising menguji kecukupan; kebutuhan diuji dengan noising (dan bisa berbeda bila ada redundansi).
8. Head 0.1 stories260K memberi Δloss 0,008 (nol), 0,020 (rata-rata), 0,034 (resample). Kesimpulan terbaik?
   - A. Ablasi nol paling akurat · B. Kepentingan bergantung pada pembanding; laporkan pembandingnya · C. Head 0.1 tidak penting · D. Resample selalu salah
   - **Jawaban: 1 (B).** Tiap pembanding adalah intervensi berbeda; nol bisa di luar distribusi, resample menyuntikkan informasi lain.
9. Pada GPT-2 small, head 5.5 punya skor induction tertinggi (0,941), tetapi ablasi rata-ratanya tidak termasuk delapan efek terbesar; head 5.1 (+0,683) masuk. Penjelasan paling masuk akal?
   - A. Skor induction salah hitung · B. Beberapa induction head saling mencadangkan; skor pola tidak sama dengan kepentingan kausal · C. Head 5.5 adalah previous-token head · D. Ablasi rata-rata tidak berlaku untuk GPT-2
   - **Jawaban: 1 (B).** Ada lima head dengan skor > 0,85; redundansi dan self-repair membuat efek ablasi tunggal tidak sebanding dengan skor pola.
10. Loss ulangan kedua sekuens acak: GPT-2 small 12,32 → 0,42 nat; stories260K 12,07 → 11,85 nat. Apa kesimpulan yang sah?
   - A. Kedua model punya induction head · B. stories260K tidak punya mekanisme salin-sekuens-umum; GPT-2 punya · C. stories260K overfitting · D. GPT-2 menghafal token acak saat training
   - **Jawaban: 1 (B).** Skor induction 260K maksimum 0,016 dan loss hampir tidak turun; GPT-2 menyalin dari konteks.
11. Probe linear pada embedding 260K mencapai 0,898 pada tugas kontrol (label acak per tipe token), tetapi hanya 0,835 pada sifat "di dalam kutipan" (baseline 0,829). Artinya…
   - A. Embedding menyandikan konteks kutipan · B. Embedding menyandikan identitas token sehingga label per tipe bisa dihafal, tetapi belum menyandikan konteks · C. Probe gagal dilatih · D. Tugas kontrol lebih mudah dari semua tugas
   - **Jawaban: 1 (B).** Selektivitas negatif (−0,062) di embedding; di lapis akhir sifat kontekstual naik ke 0,92 dan kontrol turun ke baseline.
12. Kode tutorial lama `from transformer_lens import HookedTransformer` gagal di TransformerLens 4.5.0. Pengganti resminya?
   - A. `HookedTransformer.from_pretrained_no_processing` · B. `TransformerBridge.boot_transformers(name)` lalu `enable_compatibility_mode()` · C. `nnsight.LanguageModel` · D. `transformers.AutoModel` dengan `output_attentions=True`
   - **Jawaban: 1 (B).** TransformerLens 4.0.0 menghapus tumpukan `Hooked*`; panduan migrasi resmi memakai bridge + mode kompatibilitas.
13. (Hitungan) Causal tracing Meng dkk. menambah noise Gaussian dengan \(\nu=3\sigma_t\) ke embedding subjek. Bila simpangan baku embedding terukur \(\sigma_t = 0{,}15\), berapa \(\nu\)?
   - A. 0,05 · B. 0,15 · C. 0,45 · D. 0,90
   - **Jawaban: 2 (C).** 3 × 0,15 = 0,45. Zhang & Nanda 2023 mengingatkan noise seperti ini bisa membawa aktivasi ke luar distribusi; STR lebih disarankan bila memungkinkan.

## 11. Latihan & rancangan kode pendamping

### 11.1 Latihan

1. **Pasangan prompt sendiri.** Cari pasangan bersih/rusak baru pada 260K dengan nama satu-token (` Lily`, ` Tim`, ` Timmy`) dan jawaban satu-token, mis. "One day, Lily saw a big dog. Then" vs "One day, Tim saw a big dog. Then" (p(` she`) 0,072 vs p(` he`) 0,076 — efek lebih lemah). Jalankan `patching_cpu.py --pair kustom`, temukan lapis tempat informasi tiba di posisi akhir, dan bandingkan dengan pasangan A. Keluaran yang diharapkan: heatmap 6 × T dan satu kalimat "informasi tiba di lapis …"; bila LD bersih dan rusak berdekatan, metrik ternormalisasi menjadi bising (pelajaran tentang memilih pasangan).
2. **Seberapa berbeda peringkat ablasi?** Dengan `ablasi_head_260k` (atau menjalankan ulang), hitung korelasi peringkat Spearman antara Δloss nol, rata-rata, dan resample untuk 40 head; sebutkan tiga head yang paling berpindah peringkat (petunjuk: 0.1, 2.6, 3.0). Tingkat verifikasi: [dijalankan], < 30 detik.
3. **Kapasitas probe vs selektivitas.** Ulangi §2.7 dengan MLP probe 16, 64, 256 unit dan dengan L2 lebih besar; plot selektivitas per lapis. Hipotesis yang diuji: kapasitas naik → akurasi kontrol naik → selektivitas turun (Hewitt & Liang 2019 juga melaporkan dropout tidak efektif, regularisasi lain efektif).

### 11.2 Rancangan berkas `code/` (venv proyek; tidak butuh TransformerLens/nnsight)

| berkas | tujuan | antarmuka | tingkat | keluaran yang diharapkan |
|---|---|---|---|---|
| `code/logit_lens_cpu.py` | logit lens + DLA 260K; opsional GPT-2 | `python logit_lens_cpu.py --prompt "Once upon a time" [--model gpt2] [--json out.json]` | [dijalankan] < 10 detik (260K) | tabel 6 × T top-1; p(`,`) 0,0000/0,0000/0,0001/0,6644/0,8874/0,9688; DLA jumlah = LD; JSON vektor paritas §7.1 |
| `code/patching_cpu.py` | patching residual/komponen/head pada pasangan A dan B (dan kustom) | `--pair A|B|kustom --clean "..." --corrupt "..." --a " she" --b " he" --dir denoise|noise` | [dijalankan] < 10 detik | angka §7.4 (resid_pre[3] pos 1 = 0,9572; z 4.2 akhir = 0,7128); opsi `--gpt2-ioi` dengan hook HF: lapis 8 posisi akhir ≈ 0,995 |
| `code/induction_cpu.py` | skor induction/prev/duplicate 260K dan GPT-2 + ablasi rata-rata + aset `gpt2-induction` | `--model 260k|gpt2 --n 50 --seqs 8 --seed 1948 [--asset out.js]` | [dijalankan] 260K < 20 detik; GPT-2 skor < 30 detik, + ablasi 144 head ±5–7 menit (opsi `--skip-ablation`) | 260K maks 0,0161; GPT-2 5.5 0,9408, 4.11 prev 0,9886; loss 12,32 → 0,42; aset berisi pola 5 head (uint8) |
| `code/probe_kontrol.py` | probe asli vs kontrol per lapis + uji arah | `--epochs 500 --lr 1.0 --l2 1e-3 [--mlp 256]` | [dijalankan] < 60 detik | tabel §2.7; uji arah 0,872 → 1,572 |

Pemuatan bobot di semua skrip: `huggingface_hub.hf_hub_download("karpathy/tinyllamas", "stories260K/stories260K.bin")` dan `tok512.bin` dengan `HF_HOME` proyek (atau path aset lokal). Semua skrip memakai `llm_mini.rng.Rng` untuk sekuens acak agar identik dengan JS.

### 11.3 Rancangan `project/llm_mini/hooks.py` (pemilik M41)

- **Tujuan:** hook, cache aktivasi, ablasi, dan patching untuk kelas `GPT` proyek (M13) tanpa mengubah model; hanya bergantung pada `torch` (+ `llm_mini.rng` untuk skor induction).
- **Antarmuka (dari prototipe §4.9):**
  - `hook_points(model) -> list[str]` — 31 titik untuk preset stories260k (6 per blok + `blocks.0.hook_resid_pre` dan `ln_final.hook_normalized`).
  - `hooks(model, fwd=None, cache=None, names=None)` — context manager; `fwd[nama] = f(t, nama) -> t | None`; `hook_z` diberikan sebagai (B, T, H, hd).
  - `run_with_cache(model, idx, names=None) -> (logits, cache)`; `run_with_hooks(model, idx, fwd) -> logits`.
  - `ablate_head(head, mode="zero"|"mean"|"resample", mean=None, source=None)`; `patch_from(src_cache, pos=None, head=None)`.
  - `logit_lens(model, resid)`; `attention_pattern(model, qkv, layer)`; `induction_scores(model, seq_len=50, n_seq=8, seed=1948, lo=None, hi=None, bos=1)`; `direct_logit_attribution(model, cache, tok_a, tok_b, pos=-1)` (dibungkus `torch.no_grad()`).
- **Uji `project/tests/test_hooks.py` [dijalankan pada prototipe]:** (1) tanpa hook: logit identik (`torch.equal`); (2) ablasi nol head 4.2 = ablasi manual (|Δ| ≤ 2·10⁻⁵) dan LD 1,4200 → 0,2418; (3) patch `blocks.4.hook_resid_pre` posisi 1 dari run bersih ke rusak → 0,9607; (4) pola yang dihitung ulang = pola eksplisit (|Δ| ≤ 10⁻⁵); (5) jumlah DLA = LD; (6) lens lapis terakhir = logit. Waktu < 10 detik CPU.
- **Ketergantungan antar modul:** memakai nama modul `transformer.h[l].attn.c_attn/c_proj`, `.mlp`, `transformer.ln_f`, `lm_head`, `rope_cos/sin` dari `model.py` M13 (R13 §4.1). Bila M13 mengganti nama, hanya `_targets()` yang perlu disesuaikan.

## 12. Video YouTube terverifikasi

Semua dicek dengan `node tools/yt-verify.mjs` pada 24 Des 2026 (oEmbed 200, playable, embeddable; transkrip tidak tersedia sehingga bukti dari judul, deskripsi, dan chapter).

| ID | judul persis | kanal | durasi | tanggal | bahasa | bagian | alasan cocok | bukti |
|---|---|---|---|---|---|---|---|---|
| `KV5gbOmHbjU` | A Walkthrough of A Mathematical Framework for Transformer Circuits | Neel Nanda | 2:50:13 | 2022-10-13 | Inggris | `s-ruang-residual`, `s-analisis-head`, `s-induction-head` | rekan penulis membedah Elhage dkk. 2021 | chapter "0:26:10 The Residual Stream is a big deal!", "0:56:20 How to think about Attention Heads", "2:10:00 Q, K and V Composition", "2:26:40 Induction Heads" |
| `dCkQQYwPxdM` | A Walkthrough of In-Context Learning and Induction Heads Part 1 of 2 (w/ Charles Frye) | Neel Nanda | 1:03:51 | 2022-11-22 | Inggris | `s-induction-head` | membahas enam argumen Olsson dkk. dan fase pembentukan | chapter "Ch1d: Phase transitions…", "Ch2a: Argument 1 - Macroscopic Co-occurrence", "Ch3c: Figure - Induction heads from in phase change" |
| `gzwj0jWbvbo` | A Walkthrough of Interpretability in the Wild Part 1/2: Overview (w/ authors Kevin, Arthur, Alex) | Neel Nanda | 57:20 | 2022-11-07 | Inggris | `s-sirkuit` | penulis IOI menjelaskan algoritma dan sirkuit 26 head | deskripsi "reversing engineering a 26(!) head circuit in GPT-2 Small"; chapter "Ch1a: Backup Name Mover Heads", "Ch1b: Causal Interventions" |
| `b9xfYBKIaX4` | A Walkthrough of Interpretability in the Wild Part 2/2: Deep Dive (w/ authors Kevin, Arthur & Alex) | Neel Nanda | 1:46:05 | 2022-11-07 | Inggris | `s-patching`, `s-sirkuit` | rincian metrik logit difference, knockout, path patching, kriteria sirkuit | chapter "23:17 Ch3e: Logit Difference Metric", "27:17 Ch3f: Knockout", "41:36 Ch4b: Path Patching", "01:37:07 Ch4g: Completeness & Minimality" |
| `0704iLc55Fs` | An Introduction to Mechanistic Interpretability – Neel Nanda \| IASEAI 2025 | International Association for Safe & Ethical AI | 25:12 | 2025-08-12 | Inggris | `s-kenapa-interp`, `s-batas-metode` | ringkasan bidang, kemajuan dan batas metode, oleh peneliti Google DeepMind | deskripsi "explores the progress so far, the limits of current approaches" |
| `UGO_Ehywuxc` | The Dark Matter of AI [Mechanistic Interpretability] | Welch Labs | 24:09 | 2024-12-23 | Inggris | `s-batas-metode` (jembatan ke M42) | animasi tentang apa yang belum dijelaskan metode komponen; isi utamanya SAE (milik M42) | deskripsi merujuk "Dark Matter of Neural Networks" (transformer-circuits 2024 July update), Gemma Scope, Neuronpedia, toy models of superposition |

Kandidat yang dicek tetapi tidak dipilih: `Bj9BD2D3DzA` "Tracing the thoughts of a large language model" (Anthropic, 2:55, 2025-03-27; attribution graph, lebih cocok M42) dan `sHkx5IVC5S0` "What is Activation Patching?" (kanal Standarity, 4:19, 2026-07-21; kanal tidak dikenal reputasinya).

## 13. Referensi

### 13.1 Paper dan tulisan primer
Metadata semua arXiv dicek lewat API arXiv (judul, penulis, tanggal) pada 24 Des 2026; [dicek] = halaman/abstrak/teks benar-benar dibaca.
- Elhage, Nanda, Olsson, dkk. (2021). *A Mathematical Framework for Transformer Circuits*. Transformer Circuits Thread, terbit 22 Des 2021. https://transformer-circuits.pub/2021/framework/index.html [dicek]
- Olsson, Elhage, Nanda, dkk. (2022). *In-context Learning and Induction Heads*. Transformer Circuits Thread (8 Mar 2022); arXiv 2209.11895. https://transformer-circuits.pub/2022/in-context-learning-and-induction-heads/index.html [dicek]
- Wang, Variengien, Conmy, Shlegeris, dkk. (2022). *Interpretability in the Wild: a Circuit for Indirect Object Identification in GPT-2 small*. arXiv 2211.00593. https://arxiv.org/abs/2211.00593 [dicek, abstrak]
- Meng, Bau, Andonian, Belinkov (2022). *Locating and Editing Factual Associations in GPT* (ROME). NeurIPS 2022. https://arxiv.org/abs/2202.05262 [dicek, teks HTML v5]
- nostalgebraist (2020, 31 Agu). *interpreting GPT: the logit lens*. LessWrong / AI Alignment Forum. https://www.lesswrong.com/posts/AcKRB8wDpdaN6v6ru/interpreting-gpt-the-logit-lens [dicek]
- Belrose, Ostrovsky, McKinney, Furman, dkk. (2023). *Eliciting Latent Predictions from Transformers with the Tuned Lens*. arXiv 2303.08112 (v6, 11 Nov 2025). https://arxiv.org/abs/2303.08112 [dicek, abstrak]
- Hewitt & Liang (2019). *Designing and Interpreting Probes with Control Tasks*. EMNLP 2019. https://arxiv.org/abs/1909.03368 [dicek, abstrak]
- Zhang & Nanda (2023). *Towards Best Practices of Activation Patching in Language Models: Metrics and Methods*. ICLR 2024. https://arxiv.org/abs/2309.16042 [dicek, teks HTML v2]
- Heimersheim & Nanda (2024). *How to use and interpret activation patching*. arXiv 2404.15255. https://arxiv.org/abs/2404.15255 [dicek, abstrak]
- Vig, Gehrmann, Belinkov, dkk. (2020). *Causal Mediation Analysis for Interpreting Neural NLP: The Case of Gender Bias*. arXiv 2004.12265. https://arxiv.org/abs/2004.12265 [dicek, abstrak]
- Alain & Bengio (2016). *Understanding intermediate layers using linear classifier probes*. arXiv 1610.01644. https://arxiv.org/abs/1610.01644 [dicek, metadata]
- Belinkov (2022). *Probing Classifiers: Promises, Shortcomings, and Advances*. Computational Linguistics; arXiv 2102.12452. https://arxiv.org/abs/2102.12452 [dicek, metadata]
- Ravichander, Belinkov, Hovy (2021). *Probing the Probing Paradigm*. EACL 2021; arXiv 2005.00719. [dicek, metadata]
- Elazar, Ravfogel, Jacovi, Goldberg (2021). *Amnesic Probing*. TACL; arXiv 2006.00995. [dicek, metadata]
- Jain & Wallace (2019). *Attention is not Explanation*. NAACL 2019; arXiv 1902.10186. https://arxiv.org/abs/1902.10186 [dicek, abstrak]
- Wiegreffe & Pinter (2019). *Attention is not not Explanation*. EMNLP 2019; arXiv 1908.04626. [dicek, metadata]
- McGrath, Rahtz, Kramár, Mikulik, dkk. (2023). *The Hydra Effect: Emergent Self-repair in Language Model Computations*. arXiv 2307.15771. [dicek, abstrak]
- Miller, Chughtai, Saunders (2024). *Transformer Circuit Faithfulness Metrics are not Robust*. CoLM 2024; arXiv 2407.08734. [dicek, abstrak]
- Makelov, Lange, Nanda (2023). *Is This the Subspace You Are Looking for? An Interpretability Illusion for Subspace Activation Patching*. arXiv 2311.17030. [dicek, abstrak]
- Hase, Bansal, Kim, Ghandeharioun (2023). *Does Localization Inform Editing?* NeurIPS 2023; arXiv 2301.04213. [dicek, metadata]
- Conmy dkk. (2023). *Towards Automated Circuit Discovery for Mechanistic Interpretability* (ACDC). NeurIPS 2023; arXiv 2304.14997. [dicek, metadata]
- Syed, Rager, Conmy (2023). *Attribution Patching Outperforms Automated Circuit Discovery*. arXiv 2310.10348. [dicek, metadata]
- Kramár, Lieberum, Shah, Nanda (2024). *AtP\**. arXiv 2403.00745. [dicek, metadata]
- Lieberum dkk. (2023). *Does Circuit Analysis Interpretability Scale? Evidence from Multiple Choice Capabilities in Chinchilla*. arXiv 2307.09458. [dicek, abstrak]
- Tigges, Hanna, Yu, Biderman (2024). *LLM Circuit Analyses Are Consistent Across Training and Scale*. NeurIPS 2024; arXiv 2407.10827. [dicek, abstrak]
- McDougall dkk. (2023). *Copy Suppression*. arXiv 2310.04625 (dicatat R10). 
- Wendler, Veselovsky, Monea, West (2024). *Do Llamas Work in English?* arXiv 2402.10588. [dicek, abstrak]
- Mueller, Geiger, Wiegreffe, dkk. (2025). *MIB: A Mechanistic Interpretability Benchmark*. ICML 2025; arXiv 2504.13151. https://mib-bench.github.io [dicek]
- Sharkey, Chughtai, Batson, Lindsey, dkk. (2025). *Open Problems in Mechanistic Interpretability*. arXiv 2501.16496. [dicek, abstrak]
- Yin & Steinhardt (2025). *Which Attention Heads Matter for In-Context Learning?* ICML 2025; arXiv 2502.14010. [dicek, abstrak]
- Aoyama, Wilcox, Schneider (2025/2026). *Predicting the Emergence of Induction Heads in Language Model Pretraining*. ICML 2026; arXiv 2511.16893. [dicek, abstrak]
- Musat dkk. (2025). *On the Emergence of Induction Heads for In-Context Learning*. arXiv 2511.01033. [dicek, metadata]
- Singh, Moskovitz, Hill, Chan, dkk. (2024). *What needs to go right for an induction head?* arXiv 2404.07129. [dicek, metadata]
- Bayat Makou, Niu, Dutta, Gurevych (2026). *Many Circuits, One Mechanism*. TMLR 2026; arXiv 2606.06267. [dicek, abstrak]
- Gurnee, Sofroniew, …, Lindsey (2026, 6 Jul). *Verbalizable Representations Form a Global Workspace in Language Models*. https://transformer-circuits.pub/2026/workspace/index.html [dicek, judul/penulis/tanggal]
- Ayonrinde & Lindsey (Okt 2026). *Anthropic Fellows Program: The J++ Lens*. https://transformer-circuits.pub/2026/october-update/index.html [dicek]
- Fiotto-Kaufman dkk. (2024). *NNsight and NDIF*. arXiv 2407.14561. [dicek, metadata]
- Wu, Geiger, Arora, dkk. (2024). *pyvene*. arXiv 2403.07809. [dicek, metadata]
- Biderman dkk. (2023). *Pythia*. arXiv 2304.01373 (dicek R16).

### 13.2 Dokumentasi, repositori, model
- TransformerLens docs: https://transformerlensorg.github.io/TransformerLens/ [dicek 200]; panduan migrasi 4.0: https://transformerlensorg.github.io/TransformerLens/content/migrating_to_v4.html [dicek 200]; README: https://github.com/TransformerLensOrg/TransformerLens [dicek]
- nnsight: https://nnsight.net/ [dicek 200]; README https://github.com/ndif-team/nnsight [dicek]; rilis https://github.com/ndif-team/nnsight/releases [dicek]
- CircuitsVis: https://github.com/TransformerLensOrg/CircuitsVis [dicek 200]
- Neuronpedia: https://www.neuronpedia.org/ [dicek]; repo https://github.com/hijohnnylin/neuronpedia (LICENSE Apache-2.0) [dicek]; J-lens demo https://www.neuronpedia.org/qwen3.6-27b/jlens [dicek 200]
- Jacobian lens: https://github.com/anthropics/jacobian-lens [dicek README]
- tuned-lens: https://github.com/AlignmentResearch/tuned-lens [dicek 200]; pyvene: https://github.com/stanfordnlp/pyvene [dicek 200]
- PyPI JSON: transformer-lens, nnsight, circuitsvis, tuned-lens, nnterp, pyvene, sae-lens (https://pypi.org/pypi/<pkg>/json) [dicek]
- Model: https://huggingface.co/karpathy/tinyllamas [dicek 200]; https://huggingface.co/openai-community/gpt2 [dicek 200]; https://huggingface.co/EleutherAI/pythia-14m [dicek 200]
- ROME: https://rome.baulab.info/ [dicek 200]

### 13.3 Cara membaca paper terpenting
- **Elhage dkk. 2021 (Framework).** Baca bagian "Virtual Weights and the Residual Stream as a Communication Channel" dulu; itu dasar §2.2. Lalu "Zero-Layer" (direct path \(W_UW_E\) = bigram; menjelaskan jebakan logit lens) dan "Two-Layer Attention-Only" (K-composition, induction head). Lewati turunan tensor-product pada bacaan pertama; pegang gagasan "setiap komponen membaca dan menulis subruang residual".
- **Olsson dkk. 2022 (Induction Heads).** Mulai dari "Key Concepts" (definisi prefix matching dan copying), lalu Argumen 1 (fase pembentukan bersamaan dengan lonjakan ICL). Perhatikan bahwa bukti kausal kuat hanya untuk model kecil attention-only; untuk model dengan MLP buktinya korelasional. Bagian evaluator head memberi protokol skor yang bisa dibandingkan dengan definisi lab.
- **Wang dkk. 2022 (IOI).** Baca dulu diagram sirkuit dan definisi tugas (IO, S1, S2), lalu metrik logit difference dan distribusi ABC untuk ablasi rata-rata. Bagian path patching adalah teknik inti. Akhiri dengan faithfulness/completeness/minimality dan perhatikan kalimat penulis sendiri tentang "remaining gaps"; bandingkan dengan kritik Miller dkk. 2024.
- **Zhang & Nanda 2023 + Heimersheim & Nanda 2024 (praktik patching).** Baca bagian rekomendasi Zhang & Nanda (STR, logit difference, lapis tunggal dulu) sebagai daftar periksa, lalu Heimersheim & Nanda untuk tafsir denoising vs noising. Keduanya adalah "manual pengguna" untuk `lab-patching`.
- **Hewitt & Liang 2019 (Control Tasks).** Pahami konstruksi tugas kontrol (label acak per tipe kata) dan definisi selektivitas; lalu temuan bahwa lapis dengan akurasi sedikit lebih rendah bisa jauh lebih selektif — persis pola embedding vs lapis akhir di §2.7.

## 14. Glosarium modul

Istilah milik M41 (`meta.terms`):
- **Mechanistic interpretability**: upaya merekayasa balik komputasi jaringan menjadi komponen dan mekanisme yang bisa dipahami, lalu mengujinya secara kausal.
- **Logit lens**: membaca residual di lapis tengah dengan norm akhir dan unembedding, \(W_U\,\mathrm{norm}(x_l)\), seolah-olah sudah lapis terakhir (nostalgebraist 2020).
- **Tuned lens**: logit lens dengan translator affine \(A_lx+b_l\) per lapis yang dilatih agar distribusinya mendekati lapis akhir (Belrose dkk. 2023).
- **Ablasi**: mengganti keluaran komponen dengan nol, rata-rata, atau aktivasi input lain (resample) untuk mengukur kepentingannya terhadap suatu metrik.
- **Activation patching**: menyalin aktivasi dari satu run (mis. bersih) ke run lain (mis. rusak) pada komponen dan posisi tertentu untuk melihat seberapa besar perilaku pulih (denoising) atau rusak (noising).
- **Causal tracing**: varian activation patching Meng dkk. 2022: embedding subjek dirusak dengan noise Gaussian (\(3\sigma\)), lalu keadaan tersembunyi dipulihkan satu per satu untuk mengukur efek tidak langsungnya.
- **Probing**: melatih model kecil (probe) untuk membaca suatu sifat dari aktivasi beku.
- **Linear probe**: probe berupa classifier linear (mis. regresi logistik); berhasil berarti sifat itu terbaca secara linear.
- **Tugas kontrol**: tugas tiruan yang memberi label acak tetap per tipe token, sehingga hanya bisa dipecahkan dengan menghafal identitas token (Hewitt & Liang 2019); pembanding untuk menghitung selektivitas.
- **Induction head**: head attention yang menjalankan \([A][B]\dots[A]\rightarrow[B]\): memperhatikan token sesudah kemunculan sebelumnya dari token saat ini lalu menyalinnya.
- **Sirkuit**: subgraf komponen (head, MLP, jalur antar-keduanya) yang bersama mengerjakan satu perilaku pada distribusi tertentu, diuji dengan kriteria seperti faithfulness, completeness, minimality.
- **Direct logit attribution**: pemecahan logit (atau selisih logit) menjadi kontribusi langsung tiap komponen residual, eksak bila skala norm akhir dibekukan.
- **Hook point**: titik bernama di dalam forward pass tempat aktivasi bisa dibaca, disimpan, atau diganti (mis. `blocks.4.attn.hook_z`).

Istilah tambahan (tidak dimiliki modul lain menurut OWNERSHIP.md):
- **Denoising / noising**: dua arah patching; denoising menambal run rusak dari run bersih (uji kecukupan), noising menambal run bersih dari run rusak (uji kebutuhan).
- **Logit difference (LD)**: logit jawaban benar dikurangi logit jawaban pembanding di posisi akhir; metrik baku patching.
- **Selektivitas probe**: akurasi tugas asli dikurangi akurasi tugas kontrol.
- **Previous-token head**: head yang hampir selalu memperhatikan posisi \(t-1\); komponen awal sirkuit induksi.
- **Duplicate-token head**: head yang memperhatikan kemunculan sebelumnya dari token yang sama.
- **Skor induction**: rata-rata attention dari posisi ulangan kedua ke posisi sesudah kemunculan sebelumnya pada sekuens acak yang diulang.
- **Self-repair (Hydra effect)**: komponen lain mengompensasi ketika satu komponen diablasi, sehingga efek ablasi tampak lebih kecil.
- **Symmetric token replacement (STR)**: membuat prompt rusak dengan mengganti token kunci dengan token sejenis sehingga prompt tetap wajar (in-distribution).
- **Path patching**: patching yang hanya mengganti aktivasi di sepanjang jalur tertentu antar komponen.
- **Attribution patching**: aproksimasi gradien orde satu dari semua hasil patching sekaligus, \(\Delta m\approx(a_c-a_r)\cdot\nabla_a m\).
- **Jacobian lens**: lensa yang memetakan residual lapis \(l\) ke basis lapis akhir dengan rata-rata Jacobian sebelum unembedding (Anthropic 2026).
- **Basis istimewa (privileged basis)**: sifat aktivasi yang sumbu koordinatnya bermakna karena arsitektur (mis. sesudah ReLU); residual stream tidak memilikinya.

## 15. Catatan ketidakpastian & koreksi

### 15.1 Koreksi terhadap spesifikasi modul
1. **`meta.fns` memuat API yang sudah dihapus.** `transformer_lens.HookedTransformer`, `.run_with_cache`, `.run_with_hooks` tidak ada lagi di TransformerLens ≥ 4.0.0 (21 Sep 2026; versi terbaru 4.5.0, 6 Des 2026). Bukti: `ImportError: 'HookedTransformer' was removed in TransformerLens 4.0…` saat impor di venv TL 4.5.0, dan `migrating_to_v4.md`. Usul untuk orchestrator: ganti atau tambah kartu `transformer_lens.model_bridge.TransformerBridge.boot_transformers`, `TransformerBridge.run_with_cache`, `TransformerBridge.run_with_hooks` (kartu §4.10 sudah memuat keduanya: signature lama dari 3.9.0 dan baru dari 4.5.0).
2. **`nnsight.LanguageModel` deprecated** sejak nnsight 0.8.0 (16 Okt 2026); pengganti `nnsight.TransformersModel(repo_id, task="text-generation")`. Usul: kartu `nnsight.TransformersModel` di samping kartu lama.
3. **`lab-induction`:** stories260K tidak punya induction head (Deliverable 3) — sesuai jalan mundur yang sudah disebut spesifikasi; lab memakai GPT-2 small dan Pythia-14m, dengan panel 260K sebagai kontras.
4. **`lab-ablasi-head` "segelintir sangat menentukan":** benar untuk metrik perilaku (she/he), tidak untuk loss korpus (head terbesar hanya +0,047 nat ≈ 3,4% loss). Usul kalimat: "…segelintir sangat menentukan **untuk perilaku tertentu**; seberapa penting bergantung pada metrik."
5. **FOUNDATION-SPEC §3.2 (`LM`)** belum mendaftar titik per head `z[l]`, skala norm akhir, ablasi resample, dan patch per head. `opts.ablate` sudah menyebut ablasi head atau sublayer dengan mode nol atau rata-rata, tetapi tidak menetapkan dari distribusi mana rata-rata diambil. Tanpa tambahan ini `lab-ablasi-head` (mode resample, dan mode rata-rata atas korpus uji yang dipakai vektor uji §7.3) dan `lab-patching` (mode head) tidak bisa dibangun. Usul tambahan ada di pembuka §7.
6. **CircuitsVis** masih ditautkan, tetapi rilis PyPI terakhirnya 1.43.3 (18 Des 2024); sebut sebagai alat visual lama yang stabil, bukan alat utama.
7. **Video kandidat S4 "The Dark Matter of AI"** isinya terutama SAE/superposition (deskripsi merujuk Gemma Scope dan toy models); dipakai hanya sebagai jembatan ke M42.

### 15.2 Koreksi kecil terhadap FACTS / catatan lain
- FACTS-RISET (R16) menulis "head induction 3.3 skor 0,017 (1.000)". Sidecar R16 memberi 0,0127 untuk head 3.3 di langkah 1.000; 0,017 adalah skor maksimum semua head di langkah itu (head 4.0). Arah kesimpulan tidak berubah.
- Pramuka S4 menulis TransformerLens v4.5.0 "(2026-12-07)"; PyPI mencatat unggahan 2026-12-06T11:59:49 (UTC). Selisih zona waktu/tanggal rilis GitHub; dipakai tanggal PyPI.
- FACTS §2 tentang bentrok TL 4.5.0 ↔ transformers 5.27.1 **benar**. Tambahan: TL 3.9.0 tidak bentrok (dry-run ke venv bersama hanya menambah 16 paket, tidak mengubah paket yang ada) dan demo GPT-2 berjalan dengan transformers 5.27.1 di venv sekali-pakai. Keputusan memasangnya ke venv bersama diserahkan ke orchestrator (tidak dipasang oleh R41).

### 15.3 Yang belum pasti
- **Mengapa 260K tidak punya induction head** tidak diketahui; penjelasan kapasitas/data di §2.8 berlabel spekulasi.
- **Ukuran sampel kecil:** probe memakai 1.281 token (uji 322; 25 token penutup kutipan untuk uji kausal). Selisih akurasi ±0,01 ≈ 3 token uji; jangan menafsirkan perbedaan kecil antar-lapis berdekatan.
- **Satu pasangan prompt per demonstrasi patching**; hasil belum dirata-rata atas banyak pasangan (lab menyatakannya sebagai demonstrasi).
- **Skor induction bergantung protokol** (rentang token, BOS, panjang, jumlah sekuens); angka R41 dan R16 memakai definisi sama, tetapi R16 membangkitkan token acak dengan `torch.Generator` (seed 1948), R41 dengan mulberry32 (seed 1948). Angka Olsson dkk. memakai protokol lain dan tidak dibandingkan langsung.
- **J-lens / J++:** hanya klaim di README, halaman paper (judul, penulis, tanggal), dan pembaruan Oktober yang dicek; isi eksperimen paper tidak dibaca lengkap.
- **Label tanggal di halaman depan Neuronpedia** ("MAY 26", "JAN 26", "APR 26") tidak dipakai sebagai fakta.
- **Arti opsi `dispatch` nnsight** diambil dari docstring modul `meta` dan README, bukan dari halaman dokumentasi API.
- **Venue Wang dkk. 2022** tidak dicantumkan karena tidak terlihat di metadata arXiv yang dibaca.

### 15.4 Koreksi dari build dan review M41 (26 Des 2026)
- Pembulatan ganda di riset: norma residual sesudah blok 1 = 5,98468 → 5,98 (bukan 5,99, §2.2/G1); selektivitas probe sesudah blok 1 = 14/322 = 0,0435 → +0,043 (bukan +0,044, §2.7); akurasi probe sesudah blok 4 = 298/322 = 0,92547 → 0,925 (bukan 0,926). Dihitung ulang di PyTorch (`llm_mini.hooks`) dan JS (LM).
- Signature jalur TransformerBridge 4.x dan `nnsight.TransformersModel` dicek ulang 26 Des 2026 di venv riset (TransformerLens 4.5.0, nnsight 0.8.4) dan identik dengan §4.10; teks ImportError `HookedTransformer` cocok. TransformerLens 4.5.0 meminta transformers<5.24, jadi tidak dipasang di venv bersama.
- Aset `gpt2-induction` memuat pola 8 head (5.5, 6.9, 7.10, 5.1, 7.2, 4.11, 3.0, 0.3), bukan 5 seperti perkiraan; semua angka identik dengan sidecar (selisih 0).
- Lab tambahan di luar spesifikasi: `lab-dla` (DLA 11 komponen + 40 head, dihitung langsung). Penomoran otomatis: `lab-patching` = Lab 41.5, `lab-probing` = Lab 41.6.
- Celah LM yang diakali M41 dengan patch z bertingkat (eksak; selftest cocok PyTorch untuk ablasi rata-rata {0.1, 4.2} = 0,05421 dan resample {0.1, 4.3} = 0,09583): `ablate` 'mean' tanpa vektor dari luar dan tanpa 'resample', `patch` tanpa irisan per head, capture `final_scale` = 1/s, `attn_pattern` dialokasikan L×H×T×T. Kini tercatat di JSDoc `model.run`.
- Review (48 fakta, 0 salah): kotak sumber · tanggal untuk `lab-dla`; angka petunjuk lab induction diselaraskan dengan readout (12,32 → 0,42); label klaim resmi untuk Chinchilla 70B (Lieberum dkk. 2023); ACDC dijelaskan (Conmy dkk. 2023, arXiv 2304.14997); kotak teks opak di heatmap patching dihapus. Paritas LM ↔ PyTorch terukur reviewer: maks |Δlogit| 1,6·10⁻⁵ (prompt Lily) dan 9,8·10⁻⁶ (prompt salin nama).
- Lisensi nnterp dan tuned-lens (sebelumnya tidak dicek): MIT, dari API GitHub `ndif-team/nnterp` dan `AlignmentResearch/tuned-lens`, dicek orchestrator 26 Des 2026.

### Log verifikasi (24 December 2026)

Verifikator independen. Skrip dan keluaran: `.work/scratch/verifikasi-M41/` (`meta_check.py`, `abs_check.py`, `introspect.py`, `numcheck.py`, `probecheck.py`, `yt.json`). Angka 260K dicek dengan forward llama2.c yang ditulis ulang dari nol (tidak memakai `m41lib.py`); angka GPT-2 dengan transformers 5.27.1 (eager, float32) di venv bersama.

| klaim | putusan | sumber | perubahan |
|---|---|---|---|
| TL 4.0.0 (2026-09-21) menghapus tumpukan `Hooked*`; jalur `boot_transformers` + `enable_compatibility_mode()` | benar | PyPI JSON (unggah 2026-09-21); `migrating_to_v4.md` (GitHub raw) | — |
| TL 4.5.0 (2026-12-06) terbaru; meminta `transformers>=5.9.0,<5.24` dan `torch>=2.6` | benar | PyPI JSON (`info.version`, `requires_dist`) | — |
| TL 3.9.0 (2026-09-12) rilis 3.x terakhir; `transformers>=5.9.0` tanpa batas atas; dry-run ke venv bersama menambah 16 paket | benar | PyPI JSON; `uv pip install --dry-run` ("Would install 16 packages", tanpa mengubah paket lama) | — |
| TL 3.0: alpha 2025-07-21 → 3.0.0 2026-04-17 | benar | PyPI JSON (3.0.0a2, 3.0.0) | — |
| README TL: 15.000+ model, 140+ keluarga arsitektur; dipelihara Bryce Meyer dan Jonah Larson; dibuat Neel Nanda; MIT | benar | README `main` (GitHub raw); PyPI | — |
| Signature TL 4.5.0 (`boot_transformers`, `enable_compatibility_mode`, `run_with_cache`, `run_with_hooks`), pesan ImportError, `utilities.get_act_name`, `HookedRootModule` (top-level) dan `HookPoint` (`hook_points`) tetap ada | benar | `inspect.signature` di venv riset (TL 4.5.0) | kutipan ImportError §4.7 dilengkapi kalimat terakhirnya |
| Signature TL 3.9.0 (`from_pretrained`, `run_with_cache`, `run_with_hooks`, kwargs `HookedRootModule.run_with_cache`) dan teks DeprecationWarning | benar | `inspect.signature` di venv39 + grep sumber | — |
| nnsight 0.5.0 (2025-08-21), 0.8.0 (2026-10-16), 0.8.4 (2026-11-23, terbaru); MIT | benar | PyPI JSON | — |
| `LanguageModel` deprecated beserta teks peringatannya; signature `TransformersModel`, `nnsight.save`, MRO, `trace`/`session` | benar | sumber `nnsight/modeling/language.py` + `inspect` (0.8.4) | §4.10: dicatat bahwa `NNsightDeprecationWarning` subkelas `FutureWarning` |
| CircuitsVis 1.43.3 (2024-12-18, MIT); tuned-lens 0.2.0 (2023-07-18); pyvene 0.1.8 (2025-05-26, Apache-2.0); nnterp 2.0.0 (2026-11-18) | benar | PyPI JSON | — |
| Neuronpedia Apache-2.0; halaman depan (Jacobian Lens Qwen3.6-27B, NLA, Assistant Axis, Circuit Tracer, interp-engine; pos Desember 2026 "Looped Transformers: Inkling 2 Mini") | benar | LICENSE (GitHub raw); neuronpedia.org dan `/qwen3.6-27b/jlens` (200) | — |
| J-lens: judul, penulis (Gurnee*, Sofroniew*, …, Lindsey*†), terbit 6 Jul 2026; README "Reference implementation. Not maintained"; transport linear ke basis lapis akhir lalu unembedding | benar | transformer-circuits.pub/2026/workspace; README anthropics/jacobian-lens | — |
| J++ lens (Ayonrinde & Lindsey, Okt 2026): Jacobian per klaster aktivasi, "drop-in replacement" | benar | transformer-circuits.pub/2026/october-update | — |
| Tuned lens: v6 11 Nov 2025; Muon "dramatically accelerates training"; kutipan abstrak ("often brittle", 20B, "more predictive, reliable and unbiased", "similar features") | benar | arXiv API + arxiv.org/html/2303.08112v6 | — |
| Bayat Makou dkk.: arXiv 2606.06267 (4 Jun 2026; v2), TMLR 2026; 75 sirkuit, 5 model Pythia 70M–1,4B, inti ≥ 99%; kutipan "equivalence class" | benar | arXiv API (abstrak, journal_ref) | — |
| Aoyama, Wilcox, Schneider: arXiv 2511.16893 (21 Nov 2025; v3), ICML 2026; batch + konteks; frekuensi/keandalan bigram | benar | arXiv API | — |
| Musat dkk.: arXiv 2511.01033 (2 Nov 2025; v2 8 Jan 2026); induction head pada Transformer dua lapis | benar | arXiv API | — |
| Yin & Steinhardt: arXiv 2502.14010 (19 Feb 2025), ICML 2025, 12 model, dua kutipan | benar | arXiv API | — |
| MIB: arXiv 2504.13151 (17 Apr 2025), ICML 2025; 2 track, 4 tugas, 5 model; temuan attribution/mask, DAS, SAE | benar | arXiv API | — |
| Open Problems: arXiv 2501.16496 (27 Jan 2025), 29 penulis | benar | arXiv API | — |
| Olsson dkk.: "2.5e9 to 5e9 token window"; "precisely the same point…"; ICL score token ke-500 − ke-50; protokol 25 token acak × 4 + token awal, "averaged over 10 examples"; bukti model besar korelasional | benar | transformer-circuits.pub (teks) + abstrak arXiv 2209.11895 | — |
| Meng dkk.: \(\nu=3\sigma_t\), kutipan "three times larger than the observed standard deviation"; AIE atas 1.000 pernyataan fakta | benar | arxiv.org/html/2202.05262v5 (§2.1, Lampiran B.1) | — |
| nostalgebraist: 31 Agu 2020; kutipan "some of what is going on, not all of it" | benar | LessWrong | — |
| Zhang & Nanda: ICLR 2024; kutipan STR dan "capable of detecting negative modules" | benar | arXiv API + HTML v2 | — |
| IOI (26 head, 7 kelas, kriteria, "remaining gaps"); Hydra; Miller dkk. (CoLM 2024); Lieberum dkk.; Tigges dkk. (NeurIPS 2024): kutipan abstrak dan venue | benar | arXiv API | — |
| Delapan ID video (§12 + dua kandidat yang tidak dipilih) | benar: 8/8 ok, playable, embeddable; judul, kanal, durasi, tanggal cocok | `tools/yt-verify.mjs` | — |
| 260K (forward independen): 260.032 parameter; "Once upon a time" `,` 0,9688; lens p(` she`) dan peringkat; LD 1,42001 / −2,91582; DLA 11 komponen, skala 1,5425, head 4.2 +1,2388; patching resid_pre[3] 0,9572 / 0,066, attn_out[4] 0,9584, z 4.2 0,7128, z 4.0 0,2245; ablasi nol 4.2, 4.2+4.0, 4.2+4.0+4.4 | benar (identik sampai 4–5 desimal) | `numcheck.py` | — |
| Probe §2.7/§7.5: data (1.281/959/322, fraksi positif, mayoritas), label kontrol ID 0–19, akurasi asli/kontrol 6 titik, ‖w‖ dan b lapis 4 | benar (identik) | `probecheck.py` | — |
| GPT-2 (HF eager, mulberry32 seed 1948): induction 5.5 0,9408 … 10.1 0,5137; 11 / 18 head > 0,4 / > 0,2; prev 4.11 0,9886; dup 3.0 0,6771; loss 12,3191 → 0,4239; loss per posisi 9,958 / 2,162 / 1,611; IOI LD 2,0064 / −1,7889, pemulihan keluaran blok 6/7/8 0,039 / 0,389 / 0,995 | benar | `numcheck.py` | — |
| Pythia-14m head 3.3: 0,0127 → 0,7653 → 0,9463; maksimum langkah 1.000 = 0,017 (head 4.0); token 2.097.152.000 / 4.194.304.000 | benar (koreksi R41 terhadap FACTS-RISET terkonfirmasi) | sidecar R16 `checkpoint_training` | — |
| Versi lingkungan §4 (venv bersama, venv riset, venv39) | benar | `__version__` / `importlib.metadata` | — |
| Hitungan kuis 1–5 dan 13 | benar | hitung ulang | — |
| FOUNDATION-SPEC §3.2 belum memungkinkan ablasi head mode rata-rata | salah sebagian: `opts.ablate` sudah menyebut head/sublayer dengan mode nol atau rata-rata; yang belum ada: `z[l]` di `capture`, skala norm akhir, resample, patch per head, dan distribusi asal rata-rata | `_swarm/FOUNDATION-SPEC.md` (butir `model.run`) | §0 butir 16 dan §15.1 butir 5 diperhalus |
| Tidak dijalankan ulang (tetap berlabel [dijalankan] dari skrip riset): 493 kunci cache bridge, angka TL per sekuens, Δloss ablasi rata-rata 144 head GPT-2, probe MLP-256, uji kausal arah, Δloss ablasi per lapis, uji ketahanan induction 260K, status `LanguageModel` di 0.7.0, NaN fp16 Pythia (R16), daftar head IOI (R10) | tidak dicek ulang | — | — |

### Fakta lintas modul
- TransformerLens 4.0.0 (2026-09-21) menghapus `HookedTransformer` dan seluruh tumpukan `Hooked*`; jalur resmi `TransformerBridge.boot_transformers(name)` + `enable_compatibility_mode()`; `transformer_lens.utils` menjadi `transformer_lens.utilities`; `HookedRootModule` dan `HookPoint` dipertahankan — migrating_to_v4.md + introspeksi TL 4.5.0 [mesin], 2026-12-24
- TransformerLens 4.5.0 (unggah PyPI 2026-12-06) meminta `transformers>=5.9.0,<5.24`; TransformerLens 3.9.0 (2026-09-12, cabang 3.x terakhir) masih punya `HookedTransformer` dengan DeprecationWarning, meminta `transformers>=5.9.0` tanpa batas atas, dan dry-run ke venv bersama hanya menambah 16 paket — PyPI JSON + uv dry-run [mesin], 2026-12-24
- TL 3.9.0 `HookedTransformer` dan TL 4.5.0 `TransformerBridge` (mode kompatibilitas) memberi angka identik pada GPT-2: skor induction head 5.5 = 0,9394 (satu sekuens), loss ulangan kedua 0,4235, ablasi nol head 5.1 → 1,0038 — dijalankan [mesin], 2026-12-24
- nnsight 0.8.0 (2026-10-16) men-deprecate `LanguageModel` (NNsightDeprecationWarning) dan mengekspor `TransformersModel(repo_id, task=...)`; 0.8.4 (2026-11-23) terbaru; di dalam `trace` akses harus urut eksekusi (`OutOfOrderError`) dan wadah list harus `nnsight.save([...])`; `attn.output` GPT-2 berupa tuple `(tensor, None)` — wheel 0.7.0/0.8.0 + introspeksi [mesin], 2026-12-24
- stories260K tidak punya induction head: skor maksimum 0,016 (40 head) pada BOS + 50 token acak (ID 259–511) diulang, loss ulangan kedua 12,07 → 11,85 nat; punya previous-token head 3.6 (0,739) — inferensi CPU [mesin], 2026-12-24
- GPT-2 small (BOS + 50 token acak ID 1.000–19.999, mulberry32 seed 1948, 8 sekuens, eager float32): induction 5.5 0,941; 6.9 0,931; 7.10 0,921; 5.1 0,917; 7.2 0,851; previous-token 4.11 0,989; duplicate 3.0 0,677; loss ulangan 12,32 → 0,42 nat — inferensi CPU [mesin], 2026-12-24
- GPT-2 small: ablasi rata-rata per head paling menaikkan loss ulangan kedua di head 0.3 (+0,732) dan 5.1 (+0,683); head 5.5 (skor pola tertinggi) tidak masuk delapan besar — inferensi CPU [mesin], 2026-12-24
- stories260K logit lens "Lily was very happy because": p(` she`) 0 / 0 / 0,050 / 0,205 / 0,259 / 0,576 (embed, sesudah blok 0–4); lens di titik embedding menebak token input itu sendiri pada 1.289/1.289 token korpus uji — inferensi CPU [mesin], 2026-12-24
- stories260K DLA ` she` − ` he` eksak (skala RMSNorm beku 1,5425): jumlah 11 komponen 1,42001 = logit diff; attn lapis 4 +2,369 (head 4.2 +1,239), MLP lapis 4 −1,143 — inferensi CPU [mesin], 2026-12-24
- stories260K patching "Lily/Tim was very happy because": informasi gender pindah ke posisi akhir di blok 4 (attn_out lapis 4 posisi akhir memulihkan 0,958; z head 4.2 0,713) — inferensi CPU [mesin], 2026-12-24
- stories260K ablasi satu head pada loss korpus uji (1,41325 nat): median Δ 0,0076 (nol) / 0,0067 (rata-rata) / 0,0174 (resample), maksimum 0,047 (head 4.3); nol-kan head 4.2 + 4.0 membalik ` she` (0,576) menjadi ` he` (0,396) — inferensi CPU [mesin], 2026-12-24
- Probe linear "di dalam kutipan" pada residual stories260K: selektivitas −0,062 (embedding; tugas kontrol 0,898) sampai +0,109 (sesudah blok 3); probe MLP 256 unit menghafal tugas kontrol 0,997 di embedding — dijalankan [mesin], 2026-12-24
- Jacobian lens (J-lens) diperkenalkan Anthropic dalam "Verbalizable Representations Form a Global Workspace in Language Models" (terbit 2026-07-06); J++ lens di pembaruan Oktober 2026; kode `jlens` berstatus "Reference implementation. Not maintained" — transformer-circuits.pub + README GitHub, 2026-12-24
- Zhang & Nanda 2023 merekomendasikan korupsi STR (in-distribution) dan metrik logit difference untuk activation patching — arXiv 2309.16042v2 §6, 2026-12-24
- Causal tracing Meng dkk. 2022: noise Gaussian \(\nu = 3\sigma_t\) pada embedding subjek; AIE dirata-rata atas 1.000 pernyataan fakta — arXiv 2202.05262v5, 2026-12-24
- Olsson dkk. 2022: fase pembentukan induction head pada jendela 2,5–5 miliar token; ICL score = loss token ke-500 − loss token ke-50; protokol prefix matching 25 token acak × 4 ulangan + token awal, rata-rata 10 contoh — transformer-circuits.pub (terbit 2022-03-08), 2026-12-24
- Sirkuit IOI GPT-2 small: 26 head dalam 7 kelas, dievaluasi faithfulness, completeness, minimality — arXiv 2211.00593 (abstrak), 2026-12-24
- Status alat per 24 Des 2026: CircuitsVis rilis PyPI terakhir 1.43.3 (2024-12-18); tuned-lens 0.2.0 (2023-07-18); pyvene 0.1.8 (2025-05-26); nnterp 2.0.0 (2026-11-18); Neuronpedia berlisensi Apache-2.0 — PyPI JSON + LICENSE GitHub, 2026-12-24
- MIB (ICML 2025): attribution dan mask optimization terbaik untuk lokalisasi sirkuit; DAS terbaik untuk lokalisasi variabel kausal; fitur SAE tidak lebih baik dari neuron — arXiv 2504.13151 (abstrak), 2026-12-24
