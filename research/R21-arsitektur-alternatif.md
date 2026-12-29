# R21 — Di Luar Transformer Autoregresif: SSM, Diffusion LM, Loop & Memori
> Riset swarm • Tanggal: 2026-12-24 • Modul: modules/m21-arsitektur-alternatif/ • Status: final

## 0. Ringkasan untuk builder

1. **Kerangka modul: enam sumbu perubahan.** Setiap keluarga alternatif mengubah tepat satu hal dari "Transformer autoregresif": (1) *mixer urutan* (attention → SSM/RNN), (2) *arah generasi* (kiri-ke-kanan → diffusion paralel), (3) *kedalaman* (tumpukan tetap → loop), (4) *memori* (KV cache → memori yang belajar saat inferensi), (5) *satuan masukan* (token subword → byte/patch), (6) *objektif* (prediksi token → prediksi di ruang embedding). Model 2026 yang dikirim **menggabungkan** satu-dua sumbu dengan Transformer; tidak ada yang menggantinya utuh.
2. **Aha SSM, diukur di mesin ini:** model Mamba mini acak (transformers 5.27.1) menyimpan cache **5.122 elemen baik pada T = 16 maupun T = 64**, sedangkan Llama mini menyimpan KV **2.048 → 8.192 elemen** (naik linear). Harga state tetap: informasi lama meluruh. Dengan gerbang \(a=e^{-\Delta\lambda}\), waktu paruh = \(\ln 2/(\Delta\lambda)\): a = 0,9 → 6,58 langkah; a = 0,99 → 68,97; a = 0,999 → 692,8.
3. **SSM murni tidak dipakai flagship; SSM hibrida dikirim.** Bukti dari `config.json` resmi: Granite-4.0-H-Small 36 layer Mamba + 4 attention; Nemotron-Labs-Cascade-3-30B-A3B (repo 18 Des 2026) 23 Mamba + 23 MoE + 6 attention; Falcon-H1 hibrida paralel; Jamba (2024). Perbandingan adil terbaik (Waleffe dkk., 8B, data sama s.d. 3,5T token): SSM murni tertinggal di tugas menyalin/ICL (MMLU 5-shot, Phonebook); hibrida 43% Mamba-2 + 7% attention + 50% MLP unggul di 12 tugas standar (+2,65 poin rata-rata).
4. **Diffusion LM dari dasar:** proses maju me-*mask* tiap token **secara independen** dengan peluang t; objektif LLaDA = cross-entropy hanya pada token ter-mask dengan bobot \(1/t\), dan ini **batas atas NLL**. Kami membuktikan numerik bahwa dengan denoiser eksak batas itu **ketat**: kalimat Bahasa Mini "hewan budi adalah anjing ." → NELBO 3,657357 nat = \(-\log p(x\mid L{=}5)\) persis.
5. **Aha terpenting modul (lab-denoise-teks):** denoiser *sempurna* pun gagal bila membuka banyak token sekaligus, karena token diambil **terpisah** dari marginalnya. Kalimat Bahasa Mini panjang 5: buka semua dalam 1 langkah → hanya **4,08%** hasil sah; 2 langkah → 30,6% (urutan acak) / 54,1% (paling yakin); 5 langkah → 100%. Ukuran kebergantungan = *total correlation* (L = 5: 4,43 nat; L = 3: 0 nat, sehingga 1 langkah pun 100% sah).
6. **Sampler entropy-bound** (dipakai DiffusionGemma; Ben-Hamu dkk., arXiv 2505.24857): terima token berentropi terendah selama \(\sum H-\max H\le\gamma\). Pada Bahasa Mini L = 5: γ ≤ 1 → 100% sah dengan rata-rata 3,4–3,8 langkah (bukan 5); γ = 2 → 77,1%; γ = 3 → 54,1%. Ini tombol kecepatan↔kualitas yang nyata.
7. **"Diffusion selalu lebih cepat" itu keliru.** Diffusion menurunkan jumlah forward berurutan (k, bukan N), tetapi tiap langkah memproses seluruh blok, sehingga FLOP token naik k kali. Untung saat *memory-bound* (batch kecil). Google sendiri menulis DiffusionGemma ditujukan untuk pemakaian lokal/konkurensi rendah dan kualitasnya di bawah Gemma 4 26B A4B (MMLU Pro 77,6% vs 82,6%; AIME 2026 69,1% vs 88,3%; LiveCodeBench v6 69,1% vs 77,1%).
8. **Angka LLaDA 8B yang "setara LLaMA3 8B" diperoleh dengan jumlah langkah = panjang jawaban** (satu token per langkah). Itu klaim kualitas, bukan klaim kecepatan.
9. **DiffusionGemma bukan masked diffusion:** laporan teknisnya (arXiv 2608.00146) dan kode `transformers` 5.27.1 memakai diffusion **uniform** (kanvas acak), encoder autoregresif + decoder dua arah atas kanvas **256 token**, maksimal 48 langkah, ±20 token per forward pass, ±1.500 token/detik di satu H100 (laporan). Token yang sudah diterima bisa diperbaiki lagi.
10. **Loop: kedalaman efektif = prelude + loop × siklus + coda; parameter tidak bertambah.** GLM-5.4: 26 + 28 × 2 + 24 = **106** aplikasi layer dari **78** layer unik (config resmi). Inkling 2 Mini: 6 + 12 × 3 + 6 = **48** dari **24** (Thinking Machines: "48 layer applications per token from 24 stored layers").
11. **Loop menambah penalaran, bukan pengetahuan.** Thinking Machines: skor pengetahuan (AA-Omniscience, SimpleQA Verified) tidak naik dengan pass tambahan; Ouro: keunggulan "not from increased knowledge capacity, but from superior knowledge manipulation".
12. **Recurrent depth mungil: klaim dan kritik harus berdampingan.** HRM (27M) diklaim kuat di ARC; ARC Prize memverifikasi 32% (ARC-AGI-1) dan 2% (ARC-AGI-2) di set semi-privat, dan menemukan arsitektur hierarkis berdampak minimal; pendorongnya *outer-loop refinement* dan augmentasi, dan model transduktif (`puzzle_id`). TRM (7M, 2 layer) 45%/8% dan URM 53,8%/16,0% adalah klaim penulis.
13. **Memori saat inferensi ≠ konteks.** Konteks menyimpan token apa adanya (KV tumbuh); Titans menulis ke **bobot** memori lewat gradien "surprise" saat inferensi: \(\mathcal M_t=(1-\alpha_t)\mathcal M_{t-1}+S_t\), \(S_t=\eta_tS_{t-1}-\theta_t\nabla\ell\). Status: riset; tidak ditemukan produk.
14. **Byte dan ruang embedding:** BLT memotong byte menjadi patch dinamis berdasarkan entropi byte berikutnya, mengklaim menyamai Llama 3 (kontrol FLOP training) dengan hingga 50% lebih sedikit FLOP inferensi; bobot 1B/7B dirilis April 2025 (gated). LCM, LLM-JEPA, CALM memprediksi vektor, bukan token: semuanya riset.
15. **Disiplin status:** "dikirim" berarti ada bobot terbuka atau produk yang bisa dipakai, bukan berarti menang. Arsitektur model tertutup tidak dipublikasikan; klaim media "OpenAI memakai loop sejak GPT-6 Astra" (The Decoder) **tidak** didukung sumber resmi yang kami temukan.
16. **Lab paling bernilai:** `lab-denoise-teks` + `lab-ar-vs-diffusion-3d`, keduanya memakai marginal eksak Bahasa Mini yang sama (semua angka di halaman dihitung, bukan animasi).
17. **Jebakan builder:** (a) `diffllama` di transformers = *differential attention*, bukan diffusion; (b) jangan bandingkan token/detik vendor lintas hardware; (c) spesifikasi menulis \(y_t=Ch_t\), padahal di Mamba \(C_t\) juga bergantung masukan; (d) `glm_loop` (GLM-5.4) dan `rwkv7` **tidak** ada di transformers 5.27.1.

## 1. Urutan pengajaran yang direkomendasikan

Total ±165 menit. Anchor wajib dipertahankan persis; satu kotak tambahan diusulkan di dalam `s-status`.

1. **`s-peta-alternatif`** (±15 mnt) — Pertanyaan pemandu, lalu G1 (enam sumbu). Tabel "keluarga → sumbu yang diubah → yang tetap Transformer". Tautan balik ke peta anatomi (segmen `seg-mixer`, `seg-sampling`) dan ke M18 (linear attention, pemilik delta rule).
2. **`s-ssm`** (±30 mnt) — Sistem linear kontinu → diskretisasi → rekurensi → selektivitas (Δ, B, C bergantung masukan) → G2 → `lab-ssm-state` → waktu paruh dan "state tetap ≠ ingatan tanpa batas" → Mamba-2/Mamba-3 → hibrida dengan attention dan MoE (data config) → perbandingan adil Waleffe dkk.
3. **`s-rnn-baru`** (±15 mnt) — Apa yang rusak di LSTM (M08) dan bagaimana RWKV dan xLSTM memperbaikinya: training paralel, gerbang eksponensial, memori matriks; status rilis (RWKV-7 2026, xLSTM 7B).
4. **`s-diffusion-lm`** (±40 mnt) — Mengapa teks lebih sulit dari gambar → D3PM dan masking → proses maju (G3) → objektif berbobot 1/t (penurunan + cek numerik) → proses balik dan remasking → `lab-ar-vs-diffusion-3d` → `lab-denoise-teks` (inti aha) → sampler entropy-bound → penyempurnaan per blok (Block Diffusion, DiffusionGemma) → kualitas vs kecepatan dengan angka bersumber.
5. **`s-loop`** (±25 mnt) — Universal Transformer → rumus kedalaman efektif (G4) → `lab-loop-kedalaman` → Huginn dan Ouro → HRM/TRM: klaim di kiri, kritik di kanan → loop di model besar (Inkling 2 Mini, GLM-5.4) → isu monitorability (rujuk M25 dan M43).
6. **`s-memori-inferensi`** (±12 mnt) — TTT → Titans (rumus surprise, momentum, lupa) → Miras/ATLAS/Hope → tabel "konteks vs memori vs fine-tuning".
7. **`s-byte-jepa`** (±13 mnt) — BLT (patch berbasis entropi) dan H-Net; lalu prediksi di ruang embedding: JEPA, LLM-JEPA, Large Concept Model, CALM. Rujuk M06 (tokenisasi) dan M37 (world model, V-JEPA 2).
8. **`s-status`** (±15 mnt) — G5 + `lab-peta-status` (aset `tabel-alternatif`), daftar periksa membaca klaim arsitektur baru, dan **kotak tambahan "Model tertutup"** (alasan: pembaca sering bertanya apakah GPT/Claude/Gemini memakai arsitektur ini; jawabannya harus berlabel resmi vs spekulasi).

## 2. Penjelasan konsep inti

### 2.1 Peta enam sumbu (`s-peta-alternatif`)

**Intuisi.** Transformer autoregresif adalah satu titik dalam ruang desain: attention penuh sebagai mixer, satu token per langkah dari kiri, tumpukan layer yang dilewati sekali, memori berupa KV cache, satuan token subword, dan objektif prediksi token berikutnya. Setiap "arsitektur alternatif" menggeser satu koordinat.

| Sumbu | Transformer AR baku | Alternatif | Keluarga di modul ini | Sudah dikirim? (24 Des 2026) |
|---|---|---|---|---|
| Mixer urutan | attention penuh, KV tumbuh | rekurensi berstate tetap | SSM (Mamba 1–3), RWKV, xLSTM; linear attention (M18) | hibrida: ya; murni: hanya bobot riset |
| Arah generasi | kiri-ke-kanan, 1 token/langkah | penyempurnaan paralel | masked/uniform diffusion LM | ya (Mercury API, DiffusionGemma, LLaDA2.0), kualitas di bawah AR induk |
| Kedalaman | L layer, sekali jalan | layer yang sama diulang | recurrent depth, Loop Transformer | ya (Inkling 2 Mini, GLM-5.4) |
| Memori | konteks + KV cache | bobot yang diperbarui saat inferensi | TTT, Titans, Hope | belum |
| Satuan masukan | token subword | byte, patch dinamis | BLT, H-Net | belum (bobot riset) |
| Objektif | prediksi token berikutnya | prediksi vektor/embedding | JEPA, LCM, CALM | belum |

**Miskonsepsi.** "Arsitektur X menggantikan Transformer." Yang terjadi: hibrida. Kolom terakhir tabel ini adalah bukti terkuat: setiap baris "ya" adalah model yang masih memuat attention.

### 2.2 State-space model selektif (`s-ssm`)

**Intuisi.** Bayangkan buku catatan berukuran tetap. Attention menyimpan fotokopi setiap halaman yang pernah dibaca (KV cache), jadi biayanya naik dengan panjang teks. SSM hanya punya satu buku catatan: setiap token boleh *menulis* sedikit dan *menghapus* sebagian isi lama. Biayanya tetap per token, tetapi isinya ringkasan yang hilang-hilangan.

**Definisi formal: dari sistem kontinu ke rekurensi.** SSM klasik (S4, Gu dkk. 2021) memetakan sinyal \(x(t)\) ke \(y(t)\) lewat state \(h(t)\in\mathbb R^N\):
$$h'(t)=A\,h(t)+B\,x(t),\qquad y(t)=C\,h(t).$$
Untuk data diskret dengan langkah \(\Delta\), *zero-order hold* (masukan dianggap konstan selama satu langkah) memberi
$$h_t=\bar A\,h_{t-1}+\bar B\,x_t,\qquad \bar A=e^{\Delta A},\qquad \bar B=(\Delta A)^{-1}\left(e^{\Delta A}-I\right)\Delta B .$$
Penurunan singkat: solusi eksak \(h(t_0+\Delta)=e^{\Delta A}h(t_0)+\int_0^{\Delta}e^{(\Delta-\tau)A}B\,x\,d\tau\); dengan \(x\) konstan, integralnya \(A^{-1}(e^{\Delta A}-I)Bx\). Untuk \(\Delta\) kecil, \(e^{\Delta A}\approx I+\Delta A\) sehingga \(\bar B\approx\Delta B\). Implementasi Mamba di `transformers` 5.27.1 memakai kombinasi ini: \(\bar A=\exp(\Delta A)\) (ZOH) dan \(\bar B=\Delta B\) (Euler).

Bila \(A,B,C,\Delta\) tetap (LTI, seperti S4), rekurensi bisa dibuka menjadi konvolusi dengan kernel \(\bar K=(C\bar B, C\bar A\bar B, C\bar A^2\bar B,\dots)\), sehingga training paralel.

**Selektivitas (Mamba, Gu & Dao 2023).** Kelemahan LTI: semua token diperlakukan sama, tidak bisa "memilih". Mamba membuat parameter bergantung masukan:
$$\Delta_t=\mathrm{softplus}\big(\text{Param}+s_\Delta(x_t)\big),\quad B_t=s_B(x_t),\quad C_t=s_C(x_t),$$
$$h_t=\exp(\Delta_tA)\,h_{t-1}+\Delta_tB_t\,x_t,\qquad y_t=C_t\,h_t+D\,x_t .$$
Dengan notasi spesifikasi, \(A_t=\exp(\Delta_tA)\) dan \(B_t^{\text{spek}}=\Delta_tB_t\). **Catatan koreksi:** spesifikasi menulis \(y_t=Ch_t\); di Mamba \(C_t\) juga fungsi masukan. Karena parameter berubah tiap langkah, trik konvolusi hilang; Mamba memakai *parallel scan* yang sadar memori GPU. \(A\) diagonal dan negatif (disimpan sebagai `A_log`, \(A=-\exp(A_{\log})\)), jadi \(\exp(\Delta_tA)\in(0,1)\) per kanal. Jalur PyTorch di transformers 5.27.1 menulis, bila indeks broadcasting dibuang, `discrete_A = torch.exp(A * dt)` dan `discrete_B = dt * B`; baris aslinya `discrete_A = torch.exp(A[None, :, None, :] * dt[:, :, :, None])` dan `discrete_B = dt[:, :, :, None] * B[:, None, :, :].float()` (`modeling_mamba.py`, baris 270–271).

**Arti Δ.** \(\Delta_t\) besar → \(\exp(\Delta_tA)\to0\) (state lama dihapus) dan \(\Delta_tB_t\) besar (token ini ditulis kuat): "token penting, reset". \(\Delta_t\) kecil → state dipertahankan dan token diabaikan: "lewati". Inilah "update bergantung masukan".

**Contoh angka (skalar, λ = −A = 1, bobot tulis \(b_t=\Delta_t\))** `[dijalankan]`. Bobot kontribusi token j di state akhir \(h_5\) adalah \(b_j\prod_{s>j}a_s\):

| Pola Δ (6 token) | gerbang \(a_t\) | bobot token 0…5 di \(h_5\) |
|---|---|---|
| seragam 0,1 | 0,9048 semua | 0,0607 · 0,0670 · 0,0741 · 0,0819 · 0,0905 · 0,1000 |
| token-0 penting [2, 0,05 ×5] | 0,1353; 0,9512 ×5 | **1,5576** · 0,0409 · 0,0430 · 0,0452 · 0,0476 · 0,0500 |
| token-4 menimpa [2, 0,05, 0,05, 0,05, 3, 0,05] | …; 0,0498 di t = 4 | 0,0815 · 0,0021 · 0,0023 · 0,0024 · **2,8537** · 0,0500 |
| Δ besar semua (1,0) | 0,3679 semua | 0,0067 · 0,0183 · 0,0498 · 0,1353 · 0,3679 · 1,0000 |

Baris ketiga adalah pelajaran inti: satu token dengan Δ besar **menghapus** ingatan tentang token 0 (1,5576 → 0,0815).

**Memori konstan terhadap panjang.** Per layer, state Mamba = \(E\cdot d\cdot N\) angka SSM + \(E\cdot d\cdot(k_{conv})\) angka buffer konvolusi, tidak bergantung T. Untuk mini kami (d = 64, E = 2, N = 16, kernel 4): 2.048 + 512 = 2.560 per layer. Sebagai pembanding, KV cache per token = \(2\cdot L\cdot n_{kv}\cdot d_{head}\cdot\text{byte}\): Llama-3.1-8B (32 layer, 8 KV head, 128) = 131.072 byte/token di bf16, 16 GiB pada 131.072 token (cocok dengan FACTS/pramuka S2 §3C).

**Waktu paruh.** Dengan gerbang konstan a, kontribusi token setelah n langkah = \(a^n\); paruh tercapai saat \(a^n=1/2\), jadi \(n_{1/2}=\ln 0{,}5/\ln a=\ln2/(\Delta\lambda)\). Angka `[dijalankan]`: a = 0,9 → 6,58 langkah, sisa 0,00515 setelah 50 langkah; a = 0,99 → 68,97; a = 0,999 → 692,8 (sisa 0,368 setelah 1.000 langkah). Model memilih Δ kecil untuk informasi yang perlu bertahan, tetapi kapasitas \(E\cdot d\cdot N\) tetap terbatas.

**Miskonsepsi: "state berukuran tetap berarti mengingat tanpa batas."** Jelassi dkk. (arXiv 2402.01032) membuktikan Transformer 2 layer bisa menyalin string sepanjang eksponensial, sedangkan model berstate tetap ("GSSM") secara fundamental dibatasi ukuran state-nya; secara empiris LLM Transformer jauh lebih baik menyalin dan mengambil informasi dari konteks. Waleffe dkk. (arXiv 2406.07887) menemukan hal sama pada 8B: Mamba/Mamba-2 murni tertinggal di MMLU 5-shot dan Phonebook. TTT (Sun dkk., arXiv 2407.04620) melaporkan Mamba berhenti menurunkan perplexity setelah ±16k konteks.

**Penerus.** Mamba-2 (Dao & Gu, 2405.21060): *state space duality*, A berupa skalar × identitas per head, inti layer 2–8× lebih cepat. Mamba-3 (Lahoti dkk., 2603.15569, 16 Mar 2026, ICLR 2026): rekurensi dari diskretisasi yang lebih ekspresif, update state bernilai kompleks (untuk *state tracking*), dan formulasi MIMO; pada skala 1,5B akurasi hilir +0,6 poin di atas Gated DeltaNet dan +1,8 poin untuk varian MIMO, serta perplexity setara Mamba-2 dengan separuh ukuran state (abstrak).

**Hibrida dengan attention dan MoE.** Logikanya: segelintir layer attention menangani penyalinan dan pengambilan tepat; layer SSM menangani sisanya dengan state tetap; MoE menambah kapasitas tanpa menambah komputasi aktif (M19). Bukti dari konfigurasi resmi ada di §3.3. Hasil adil yang bisa dikutip: hibrida 8B Waleffe dkk. (43% Mamba-2, 7% attention, 50% MLP) melampaui Transformer 8B di semua 12 tugas standar (+2,65 poin rata-rata) dan diprediksi hingga 8× lebih cepat saat generasi. Nemotron-H (2504.03624) mengganti mayoritas self-attention dengan Mamba dan mengklaim hingga 3× lebih cepat pada akurasi setara Qwen-2.5/Llama-3.1 sekelas. Nemotron 3 (2512.20856): "Mixture-of-Experts hybrid Mamba-Transformer", konteks hingga 1M token.

### 2.3 RNN generasi baru: RWKV dan xLSTM (`s-rnn-baru`)

**Apa yang rusak di LSTM (rincian di M08).** (1) Training harus berurutan langkah demi langkah, jadi tidak memanfaatkan paralelisme GPU seperti Transformer; (2) memori sel berupa vektor, kapasitas kecil; (3) gerbang sigmoid sulit "merevisi" keputusan menyimpan.

**xLSTM (Beck dkk., 2405.04517).** Dua sel baru: *sLSTM* (memori skalar, gerbang eksponensial, pencampuran memori) dan *mLSTM* (memori **matriks** dengan aturan update kovarians, sepenuhnya bisa diparalelkan). Bentuk mLSTM, diringkas dari paper: \(C_t=f_tC_{t-1}+i_t\,v_tk_t^{\top}\), \(n_t=f_tn_{t-1}+i_tk_t\), keluaran \(h_t=o_t\odot C_tq_t/\max(|n_t^{\top}q_t|,1)\), dengan gerbang input eksponensial \(i_t=\exp(\tilde i_t)\) dan stabilisasi numerik. xLSTM 7B (2503.13427, 17 Mar 2025): performa hilir "comparable" dengan LLM seukuran, inferensi lebih cepat dari model berbasis Llama dan Mamba (klaim penulis); bobot terbuka `NX-AI/xLSTM-7b` (lisensi "other"). FACTS-RISET (R08): xLSTM 7B masih model xLSTM skala LLM terbaru per 24 Des 2026.

**RWKV (Peng dkk.).** RWKV-4 (2305.13048) memadukan training paralel ala Transformer dengan inferensi ala RNN (time-mixing mirip linear attention dengan peluruhan per kanal). Eagle/Finch RWKV-5/6 (2404.05892) memakai state bernilai matriks dan rekurensi dinamis. RWKV-7 "Goose" (2503.14456, 18 Mar 2025) memperkenalkan *generalized delta rule* dengan gating bernilai vektor dan laju belajar in-context; model 0,19–2,9B dilatih pada korpus multibahasa 3,1T token, Apache-2.0; klaim: bisa melakukan *state tracking* dan mengenali semua bahasa reguler. Delta rule sendiri diajarkan di M18. Rilis terbaru yang kami cek: `RWKV/RWKV7-2.9B-20260805` (repo HF 6 Agu 2026, Apache-2.0, `model_type` `rwkv7`). README RWKV-LM menaut dokumen desain RWKV-8, tetapi rilis RWKV-8 tidak ditemukan.

**Yang perlu disadari pembaca.** RWKV, xLSTM, Mamba, dan linear attention berdelta (Gated DeltaNet, KDA) kini satu keluarga besar "RNN berstate matriks dengan gerbang bergantung masukan". Bedanya pada aturan update, bukan pada gagasan dasar.

### 2.4 Diffusion language model (`s-diffusion-lm`)

**Intuisi.** Autoregresi menulis kalimat seperti mengetik: satu kata, lalu kata berikutnya. Diffusion LM mulai dari kanvas yang seluruhnya tertutup (atau acak), menebak semua posisi sekaligus, menerima yang paling yakin, lalu mengulang. Satu langkah bisa membuka banyak token.

**Mengapa teks lebih sulit daripada gambar.** (1) Token diskret: tidak ada derau Gaussian kecil yang "sedikit mengubah" kata; korupsi harus berupa transisi antar kategori. D3PM (Austin dkk. 2021) merumuskannya dengan matriks transisi (uniform, mirip kernel Gaussian, tetangga di ruang embedding, atau dengan keadaan menyerap [MASK]); abstraknya menyebut pilihan matriks transisi sebagai keputusan desain penting dan keadaan menyerap sebagai jembatan ke model autoregresif dan berbasis mask. (2) Kebergantungan antar token sangat kuat (tata bahasa, fakta), sehingga menebak posisi secara terpisah mudah menghasilkan kombinasi tak sah (§2.4.5). (3) Panjang keluaran bervariasi, sedangkan diffusion polos memakai kanvas berpanjang tetap. (4) Trik efisiensi AR (KV cache, causal mask) tidak langsung berlaku untuk attention dua arah. (5) Likelihood hanya bisa dihitung sebagai batas.

**2.4.1 Proses maju (masking).** Untuk tiap token \(x^i\) secara independen:
$$q(z_t^i\mid x^i)=\alpha_t\,\mathbb 1[z_t^i=x^i]+(1-\alpha_t)\,\mathbb 1[z_t^i=\mathrm M],$$
dengan \(\alpha_t\) turun dari 1 (t = 0) ke 0 (t = 1). Jadwal linear \(\alpha_t=1-t\) (LLaDA): **peluang token ter-mask pada waktu t adalah t**; jumlah token ter-mask berdistribusi Binomial(L, t), rata-rata Lt, varians Lt(1−t). Contoh: L = 256, t = 0,3 → rata-rata 76,8 token ter-mask, simpangan baku \(\sqrt{256\cdot0{,}3\cdot0{,}7}=7{,}33\).

**2.4.2 Objektif rekonstruksi berbobot.** LLaDA (Nie dkk. 2025, Pers. 3), sama dengan bentuk MDLM untuk jadwal linear:
$$\mathcal L(\theta)=-\mathbb E_{t\sim U[0,1],\,x_0,\,x_t}\left[\frac1t\sum_{i=1}^{L}\mathbb 1[x_t^i=\mathrm M]\log p_\theta(x_0^i\mid x_t)\right]\;\ge\;-\mathbb E\log p_\theta(x_0).$$
MDLM (Sahoo dkk. 2024) menulis bentuk umum untuk jadwal apa pun: \(\mathcal L_{\text{NELBO}}=\mathbb E_q\int_0^1\frac{\alpha_t'}{1-\alpha_t}\sum_\ell\log\langle x_\theta^\ell(z_t),x^\ell\rangle\,dt\); untuk \(\alpha_t=1-t\), \(\alpha'_t/(1-\alpha_t)=-1/t\), kembali ke rumus LLaDA. Perhatikan: ini "campuran loss masked language modeling" dengan rasio mask acak; BERT memakai rasio tetap dan tanpa bobot 1/t, MaskGIT juga tanpa 1/t, sehingga keduanya bukan model generatif berbasis likelihood (LLaDA §2).

**Mengapa bobot 1/t? Penurunan lewat pandangan "urutan acak".** Ambil kalimat dengan L token. Pada waktu t, peluang himpunan ter-mask tertentu M berukuran k adalah \(t^k(1-t)^{L-k}\). Integrasikan bobot 1/t:
$$\int_0^1\frac1t\,t^k(1-t)^{L-k}\,dt=B(k,\,L-k+1)=\frac{(k-1)!\,(L-k)!}{L!}.$$
Sekarang bayangkan model autoregresif yang membuka token dalam **urutan acak seragam**. Peluang bahwa token i diprediksi tepat ketika himpunan terbuka adalah \(U=M^c\) (ukuran L−k) juga \(\frac{(L-k)!\,(k-1)!}{L!}\): urutkan U dulu ((L−k)! cara), lalu i, lalu sisa k−1 token ((k−1)! cara), dari L! urutan. Jadi
$$\mathcal L=\mathbb E_{\sigma}\Big[\sum_{j=1}^{L}-\log p_\theta\big(x_{\sigma(j)}\mid x_{\sigma(<j)}\big)\Big],$$
yaitu rata-rata loss autoregresif atas semua urutan. Untuk denoiser **eksak**, setiap urutan memberi faktorisasi aturan rantai yang sama, sehingga \(\mathcal L=-\log p(x)\): batasnya ketat. **Cek numerik `[dijalankan]`** dengan denoiser eksak Bahasa Mini (bersyarat panjang L):

| kalimat | L | NELBO eksak (nat) | \(-\log p(x\mid L)\) |
|---|---|---|---|
| hewan budi adalah anjing . | 5 | 3,657357 | 3,657357 |
| budi tidur di pasar . | 5 | 6,969759 | 6,969759 |
| kucing besar itu tidur . | 5 | 10,342786 | 10,342786 |
| budi makan nasi . | 4 | 5,523931 | 5,523931 |

Pada model terlatih, celah antara NELBO dan NLL sebenarnya muncul karena denoiser tidak eksak (dan tidak konsisten antar urutan). Literatur menamai hasil terkait: RADD (Ou dkk., 2406.03736) menunjukkan absorbing diffusion sebenarnya memodelkan distribusi bersyarat data bersih, sehingga input waktu t tidak diperlukan; MD4 (Shi dkk., 2406.04329) memberi bentuk umum yang serupa.

**2.4.3 Proses balik (generasi).** LLaDA: mulai dari respons yang seluruhnya [MASK] sepanjang L (hiperparameter); pada langkah dari t ke s < t, model memprediksi semua token ter-mask sekaligus, lalu "me-*remask*" s/t dari prediksi itu (secara harapan) agar konsisten dengan proses maju. Remasking murni acak adalah versi berprinsip; LLaDA memakai **low-confidence remasking** (token dengan keyakinan terendah dikembalikan ke mask), yang di ablation-nya konsisten lebih baik. Jumlah token yang dibuka per langkah di kode LLaDA dibagi rata: \(\lfloor n/k\rfloor\) ditambah 1 untuk \(n \bmod k\) langkah pertama (dipakai juga di lab ini: L = 5, k = 2 → [3, 2]; k = 3 → [2, 2, 1]).

**2.4.4 Jumlah evaluasi model (NFE) dan biaya.** Untuk N token:
- AR: N forward berurutan; dengan KV cache tiap forward memproses 1 token baru → total "token-pass" N.
- Diffusion satu kanvas, k langkah: k forward berurutan, tiap forward memproses seluruh N posisi → token-pass kN.
- Diffusion per blok B (semi-AR): (N/B) blok × \(k_b\) langkah; token-pass per blok \(k_bB\).

Contoh blok 256 `[dijalankan]`: k = 16 → 16 forward berurutan (16× lebih sedikit dari AR) tetapi 4.096 token-pass (16× lebih banyak FLOP token); k = 256 (satu token per langkah) → tidak ada untung urutan sama sekali dan 256× FLOP token. Pada batch kecil, decoding dibatasi bandwidth memori (bobot dibaca ulang tiap forward), sehingga yang menentukan latensi adalah jumlah forward berurutan; pada batch besar, FLOP tambahan mulai merugikan. Itu sebabnya klaim kecepatan diffusion selalu menyebut kondisi: DiffusionGemma ±20 token per forward pass dan ±1.500 token/detik di satu H100 (laporan teknis, rata-rata seluruh suite evaluasi); model card menyebut 15–20 token per forward pass dan > 1.100 token/detik (H100, FP8, batch kecil).

**2.4.5 Masalah independensi (inti `lab-denoise-teks`).** Denoiser memberi **marginal** per posisi \(p(x^i\mid x_{\text{terbuka}})\). Bila beberapa posisi dibuka dalam satu langkah, token diambil **saling bebas** dari marginal masing-masing, padahal distribusi gabungannya tidak terfaktorisasi. Fast-dLLM (Wu dkk., 2505.22618) menyebut ini akar penurunan kualitas decoding paralel: "disruption of token dependencies under the conditional independence assumption". Contoh eksak Bahasa Mini L = 5, semua tertutup: posisi 0 bisa "hewan" (0,1548) atau nama (0,0789 masing-masing); posisi 3 bisa "sawah" (0,1272) atau "merah" (0,0976). Mengambil terpisah mudah menghasilkan "hewan budi berwarna sawah ." yang tidak sah. Sebaliknya, setelah "hewan budi" terbuka, posisi 2 dan 3 **pasti** "adalah anjing" (peluang 1): di sini membuka dua token sekaligus gratis. EB-Sampler (Ben-Hamu dkk., 2505.24857) memanfaatkan persis pengamatan ini: "a given sequence of partially masked tokens determines the values of multiple unknown tokens deterministically".

Ukuran yang tepat adalah **total correlation** \(TC=\sum_iH(X_i)-H(X_1,\dots,X_L)\) (= 0 bila token independen). Angka `[dijalankan]` untuk Bahasa Mini bersyarat panjang:

| L | kalimat | H gabungan (nat) | Σ H marginal (nat) | TC (nat) | P(sah) bila semua dibuka 1 langkah |
|---|---|---|---|---|---|
| 3 | 42 | 3,7002 | 3,7002 | 0,0000 | 1,0000 |
| 4 | 546 | 5,6385 | 7,1745 | 1,5360 | 0,3699 |
| 5 | 4.116 | 5,9285 | 10,3563 | 4,4279 | 0,0408 |
| 6 | 9.648 | 8,2447 | 11,2029 | 2,9582 | 0,1176 |

P(sah) untuk satu langkah dihitung eksak sebagai \(\sum_{s\in S_L}\prod_i m_i(s_i)\), karena hanya kombinasi yang membentuk kalimat sah yang dihitung.

**2.4.6 Sampler adaptif entropy-bound.** Kode `transformers` 5.27.1 (`EntropyBoundSampler.accept_canvas` milik DiffusionGemma) memilih k token berentropi terendah sehingga \(\sum_{i\le k}H_i-\max(H_1..H_k)\le\gamma\); docstring-nya menyebut ruas kiri sebagai "upper bound on the joint mutual information between these tokens". Token berentropi nol (mis. "." di akhir kalimat Bahasa Mini) selalu gratis. Hasil eksak di §7.2.

**2.4.7 Penyempurnaan per blok.** Block Diffusion / BD3-LM (Arriola dkk., 2503.09573): autoregresif antar blok, diffusion di dalam blok; mendukung panjang fleksibel dan KV cache untuk blok yang selesai. LLaDA juga mendukung "semi-autoregressive remasking" tanpa training ulang; di ablation LLaDA 8B Instruct, sampling per blok memberi GSM8K 78,6 dan Math 42,2 (vs 69,4 dan 31,9 dengan low-confidence murni), karena padding |EOS| di data SFT. LLaDA2.0 (2512.15745) mengonversi model AR menjadi dLLM dengan jadwal blok WSD tiga fase (blok membesar → diffusion penuh → blok kecil lagi), menghasilkan LLaDA2.0-mini (16B) dan -flash (100B) MoE.

**DiffusionGemma (cara kerja menurut sumber primer).** Model card: encoder autoregresif memproses prompt dan mengisi KV cache; decoder memakai attention dua arah atas kanvas 256 token dan membaca konteks lewat cross-attention; setelah satu kanvas selesai, kanvas itu diproses encoder dan ditambahkan ke KV cache, lalu kanvas berikutnya dibuat ("block-autoregressive multi-canvas sampling"). Laporan teknis: proses maju mengganti token dengan token **acak seragam** (bukan [MASK]); "Our denoising iteration … uses multinomial (or uniform) diffusion rather than masked diffusion … the model can continuously correct its own errors". Parameter sampler di model card: maksimal 48 langkah, γ = 0,1, token yang tidak terpilih dirender acak ulang, berhenti bila rata-rata entropi kanvas < 0,005 atau prediksi teratas tidak berubah dua langkah berturut-turut. Dilatih dengan fine-tuning Gemma 4 26B A4B memakai < 10% anggaran token model AR asalnya (SFT dua arah, lalu RL + distilasi sampler).

**2.4.8 Kualitas vs autoregresi (dengan kondisi).** Lihat §5.2. Ringkasnya: (a) LLaDA 8B Base (2,3T token) bersaing dengan LLaMA3 8B Base (15T) pada MMLU 65,9 vs 65,4 tetapi kalah pada BBH 49,7 vs 62,1 dan HellaSwag 70,5 vs 79,1, dan unggul pada GSM8K 70,3 vs 48,7; (b) DiffusionGemma di bawah Gemma 4 26B A4B pada hampir semua benchmark yang ditampilkan Google (kecuali HLE tanpa tool 11,0% vs 8,7%); (c) LLaDA MoE v2 (30B-A3B, 23,5T token) "approaches Qwen3" dengan ±65% token pretraining. **Satu keunggulan kualitatif yang konsisten:** LLaDA tidak terkena *reversal curse* pada tugas melengkapi puisi Tionghoa (496 pasangan), mengungguli GPT-4o di arah mundur (klaim penulis).

**Miskonsepsi: "Diffusion LM selalu lebih cepat."** Kecepatan = f(jumlah langkah, ukuran blok, batch, hardware, kualitas yang dituntut). Dengan langkah = panjang (setting benchmark utama LLaDA), tidak ada untung urutan. Dengan langkah sedikit, kualitas turun (lab ini membuktikannya bahkan untuk denoiser sempurna).

### 2.5 Recurrent depth dan loop (`s-loop`)

**Intuisi.** Kedalaman (jumlah layer berurutan) membatasi berapa langkah komputasi serial yang bisa dilakukan sebelum satu token keluar. Loop menambah langkah serial dengan memakai ulang bobot yang sama, seperti menjalankan subrutin beberapa kali.

**Rumus.** Untuk prelude P layer, blok loop R layer yang diulang c siklus, dan coda K layer:
$$D_{\text{eff}}=P+R\cdot c+K,\qquad \#\text{layer unik}=P+R+K,\qquad \text{FLOP/token}\;\propto\;D_{\text{eff}} .$$
Parameter tidak bertambah dengan c; komputasi (dan latensi serial) bertambah linear. Contoh: GLM-5.4 (P, R, c, K) = (26, 28, 2, 24) → 78 layer unik, 106 efektif, rasio 1,359. Inkling 2 Mini (6, 12, 3, 6) → 24 unik, 48 efektif. Huginn-0125 (2, 4, r, 2) dengan r = 32 (rata-rata rekurensi di config) → 8 unik, 132 efektif. Ouro-1.4B (seluruh 24 layer diulang 4 kali) → 96 efektif.

**Akar sejarah.** Universal Transformer (Dehghani dkk. 2018, 1807.03819) sudah mengulang blok yang sama. Saunshi dkk. (2502.17416, ICLR 2025): untuk banyak masalah penalaran sintetis, Transformer k layer yang di-loop L kali "nearly matches" model kL layer tanpa loop, dan model loop secara implisit menghasilkan "latent thoughts".

**Huginn / recurrent depth LM (Geiping dkk., 2502.05171).** Prelude–blok rekuren–coda; jumlah rekurensi diacak saat training sehingga bisa diperdalam saat inferensi. Proof-of-concept 3,5B parameter, 800B token; performa penalaran naik hingga beban komputasi setara 50B parameter (abstrak). Config `tomg-group-umd/huginn-0125`: `n_layers_in_prelude` 2, `n_layers_in_recurrent_block` 4, `n_layers_in_coda` 2, `mean_recurrence` 32, `n_embd` 5.280.

**Ouro (Zhu dkk., 2510.25741, ByteDance Seed).** LoopLM 1,4B dan 2,6B, 7,7T token, objektif dengan regularisasi entropi untuk alokasi kedalaman (keluar lebih awal); menyamai LLM hingga 12B (klaim). Config: 24 dan 48 layer, `total_ut_steps` 4, `early_exit_threshold` 1,0.

**Jaringan mungil untuk teka-teki: klaim dan kritik berdampingan.**

| Klaim penulis | Pemeriksaan independen |
|---|---|
| HRM (Wang dkk., 2506.21734): dua modul rekuren (lambat-abstrak dan cepat-rinci), 27M parameter, ±1.000 contoh latih, tanpa pretraining/CoT; hampir sempurna di Sudoku sulit dan labirin; mengungguli model jauh lebih besar di ARC | ARC Prize (15 Agu 2025): 32% ARC-AGI-1 dan 2% ARC-AGI-2 pada set semi-privat; "The 'hierarchical' architecture had minimal performance impact when compared to a similarly sized transformer" (selisih ±5 poin tanpa tuning); "the refinement outer loop is an essential driver" (+±13 poin dari 1 ke 2 loop); 300 augmentasi sudah hampir maksimal; model transduktif: hanya bisa dipakai pada `puzzle_id` yang dilihat saat training |
| TRM (Jolicoeur-Martineau, 2510.04871): satu jaringan 2 layer, 7M parameter, 45% ARC-AGI-1, 8% ARC-AGI-2; kedalaman efektif per langkah supervisi \(T(n+1)\,n_{layers}=3\cdot7\cdot2=42\), hingga \(N_{sup}=16\) langkah | Studi lanjutan (judul dari arXiv): Ge dkk. "Hierarchical Reasoning Models: Perspectives and Misconceptions" (2510.00355); Roye-Azar dkk. "Tiny Recursive Models on ARC-AGI-1: Inductive Biases, Identity Conditioning, and Test-Time Compute" (2512.11847); McGovern "Test-time Adaptation of Tiny Recursive Models" (2511.02886). TRM sendiri mengutip analisis ARC Prize: *deep supervision* menggandakan akurasi 19% → 39% |
| URM (Gao dkk., 2512.14693): perbaikan pada UT berasal dari bias induktif rekuren dan nonlinearitas kuat; 53,8% pass@1 ARC-AGI-1, 16,0% ARC-AGI-2 | belum ditemukan pemeriksaan independen per 24 Des 2026 |

Pelajaran: bandingkan dengan baseline seukuran, pisahkan efek arsitektur dari efek prosedur (loop luar, augmentasi, data uji yang ikut dilatih), dan perhatikan set evaluasi (publik vs semi-privat).

**Loop di model besar.** *Inkling 2 Mini* (Thinking Machines Lab, 20 Nov 2026, Apache-2.0): MoE 26,4B total, 3,4B aktif, dan "5.4B weight activations per token to account for looping"; 24 layer dalam 4 blok × 6; dua blok tengah dijalankan tiga kali; motivasi: layer tengah membawa penalaran abstrak; me-loop 12 layer tengah lebih baik daripada 12 layer akhir pada 27 dari 28 evaluasi. Setiap pass dimulai dari keluaran prelude; pass kedua dan ketiga juga membaca keluaran blok tengah pass sebelumnya ("message") lewat gerbang yang awalnya menutup total (jadi awal training identik dengan model tanpa loop). Kode `Inkling2LoopTextModel.forward` di transformers 5.27.1 mengonfirmasi: pass ke-2 dan ke-3 me-*reset* `hidden_states` ke keadaan pra-loop dan menerima `messages`, dan **tiap pass punya salinan KV cache sendiri** (cache diperpanjang `num_hidden_layers + (passes − 1) × num_loop_layers`). Hitungan turunan dari angka resmi: (5,4 − 3,4)/2 ≈ 1,0B parameter aktif per pass di 12 layer loop. Klaim efisiensi: model tanpa loop 7,5% lebih murah dilatih, tetapi butuh > 1,5× compute training untuk menyamai loss versi loop; pada langkah 2.000, gain setara compute 1,51–1,91× (loop tengah) vs 1,24–1,36× (loop akhir).

*GLM-5.4* (Z.ai): dokumentasi resmi menyebutnya model flagship pertama "built on the Loop Transformer architecture", yang "reuses 28 layers of the GLM-5 base model across two iterations", dengan klaim kecerdasan setara model 2T–3T parameter dan konteks 1M. Config resmi `zai-org/GLM-5.4` (repo 1 Des 2026, lisensi "other", 753.985.860.610 parameter tersimpan): `loop_prelude_layers` 26, `loop_layers` 28, `loop_cycles` 2, `loop_coda_layers` 24, `loop_swa_window` 128, `num_hidden_layers` 78, dan dua modul `loop_damp_gates`. Bagian "The Loop Architecture" di dokumen resmi yang sama (dibaca ulang 24 Des 2026) merinci empat hal. (1) GLM-5.4 **tidak** dilatih dari nol: base model GLM-5 dikonversi menjadi Loop Transformer lewat *continued training*, karena menurut Z.ai model loop yang dilatih dari nol masih tertinggal dari model tanpa berbagi bobot pada compute pretraining yang sama; arsitektur divalidasi bertahap pada base 1B, 4B, 30B, dan 750B. (2) *Gated Progressive Updates*: gerbang per token yang terpisah untuk tiap iterasi menulis pembaruan ke residual stream secara proporsional; pass pertama menulis hati-hati (gerbang kecil), pass kedua memakai ulang state itu untuk menyempurnakan keluaran (gerbang terbuka). Jadi siklus kedua **melanjutkan** state siklus pertama, tidak mulai ulang dari keluaran prelude seperti Inkling. (3) *Hybrid KV Cache*: loop kedua memakai ulang KV jarang yang dipilih pass pertama dan hanya menyimpan KV barunya sendiri dalam jendela geser, sehingga satu loop tambahan hanya menambah satu jendela geser KV, bukan cache konteks penuh. (4) *Sparse Attention Index Reuse*: loop kedua memakai ulang indeks attention dari indexer pass pertama. Pemetaan ke nama field config (`loop_damp_gates` = gerbang per iterasi; `loop_swa_window` 128 = ukuran jendela geser KV pass kedua) adalah **inferensi** dari kecocokan nama dan jumlah, bukan pernyataan resmi. `model_type` `glm_loop` meminta transformers 5.28.0, tidak tersedia di venv kursus (5.27.1).

**Loop dan pengawasan.** Thinking Machines menulis bahwa loop menaikkan kedalaman serial sehingga sebagian penalaran tidak perlu ditulis sebagai chain-of-thought; pada varian `TML-d24-varloop-research` (1–5 pass), horizon tanpa CoT naik dari 16 detik (1 pass) ke 37 detik (3 pass), CoT memendek tetapi tetap terbaca, dan tidak ada tren kenaikan pada uji sabotase agentik. Rujuk M25 (penalaran laten, Coconut) dan M43 (monitorability).

**Miskonsepsi.** "Loop = model lebih besar." Tidak: kapasitas penyimpanan pengetahuan mengikuti parameter total; loop menambah komputasi per token.

### 2.6 Memori saat inferensi (`s-memori-inferensi`)

**Intuisi.** Konteks adalah meja kerja: semua dokumen terhampar, mahal bila panjang. Memori saat inferensi adalah buku catatan yang *dipelajari*: model menulis ringkasan ke bobot kecil miliknya selama membaca, dengan aturan "catat yang mengejutkan".

**TTT (Sun dkk., 2407.04620).** Hidden state adalah model ML (linear atau MLP 2 layer), dan aturan update-nya satu langkah *self-supervised learning*, bahkan pada urutan uji. Pada 125M–1,3B, TTT-Linear dan TTT-MLP terus menurunkan perplexity dengan konteks lebih panjang, sedangkan Mamba tidak setelah 16k.

**Titans (Behrouz, Zhong, Mirrokni; 2501.00663).** Memori jangka panjang \(\mathcal M\) adalah jaringan yang dilatih *online* dengan loss asosiatif \(\ell(\mathcal M_{t-1};x_t)=\lVert\mathcal M_{t-1}(k_t)-v_t\rVert_2^2\). "Surprise" = gradien loss itu:
$$S_t=\eta_t\,S_{t-1}-\theta_t\,\nabla\ell(\mathcal M_{t-1};x_t),\qquad \mathcal M_t=(1-\alpha_t)\,\mathcal M_{t-1}+S_t .$$
Suku pertama adalah *past surprise* (momentum, peluruhan \(\eta_t\) bergantung data), suku kedua *momentary surprise*, dan \(\alpha_t\in[0,1]\) gerbang lupa (α → 1 menghapus memori). Penulis menyebutnya setara gradient descent dengan momentum dan weight decay. Attention berperan sebagai memori jangka pendek; tiga varian (MAC, MAG, MAL) memasang memori secara berbeda; klaim: skala ke > 2M konteks dengan akurasi needle-in-haystack lebih tinggi dari baseline.

**Penerus.** Miras (2504.13173) membingkai ulang Transformer, Titans, dan RNN modern sebagai memori asosiatif dengan pilihan *attentional bias*, retensi, dan algoritme optimasi online. ATLAS (2505.23735) belajar mengingat konteks secara optimal saat uji. *Nested Learning* dan arsitektur **Hope** (NeurIPS 2025; blog Google Research 7 Nov 2025): model sebagai optimasi bersarang dengan frekuensi update berbeda; Hope adalah varian Titans dengan *continuum memory system*; klaim blog: perplexity lebih rendah dari RNN modern dan Transformer standar.

| | Konteks / KV cache | Memori saat inferensi | Fine-tuning |
|---|---|---|---|
| Disimpan di | aktivasi K, V per token | bobot modul memori | bobot model |
| Ukuran | tumbuh linear dengan panjang | tetap | tetap |
| Kapan ditulis | setiap token, tanpa memilih | setiap token, ditimbang surprise dan gerbang lupa | sebelum dipakai, pada dataset |
| Ketelitian | eksak (dalam jendela) | terkompresi, bisa lupa | umum, bukan per dokumen |
| Status 24 Des 2026 | standar | riset (tidak ditemukan produk) | standar (M23) |

### 2.7 Model tingkat byte dan prediksi di ruang embedding (`s-byte-jepa`)

**Byte Latent Transformer (Pagnoni dkk., Meta, 2412.09871).** Tanpa tokenizer: byte dikelompokkan menjadi **patch berukuran dinamis**; batas patch ditentukan entropi byte berikutnya menurut model byte kecil, sehingga bagian yang mudah ditebak menjadi patch panjang dan bagian sulit mendapat lebih banyak komputasi. Arsitektur tiga bagian: encoder lokal (byte → patch), *latent global transformer* atas patch, decoder lokal (patch → byte). Klaim: studi scaling terkontrol FLOP pertama untuk model byte sampai 8B parameter dan 4T byte; menyamai Llama 3 dengan hingga 50% lebih sedikit FLOP inferensi; ukuran patch dan model bisa dinaikkan bersama pada biaya inferensi tetap. Bobot `facebook/blt-1b` dan `facebook/blt-7b` dibuat 15 Apr 2025, lisensi "other", akses gated manual. Transformers 5.27.1 memuat `BltConfig` (`vocab_size` 260, `patching_mode` "entropy", `patching_threshold` 1,3354…).

**H-Net (Hwang, Wang, Gu; 2507.07955).** *Dynamic chunking* yang dipelajari ujung-ke-ujung menggantikan pipeline tokenisasi; H-Net satu tingkat di level byte mengungguli Transformer BPE pada compute dan data setara, dan keunggulannya membesar untuk bahasa/modalitas dengan heuristik tokenisasi lemah (Tionghoa, kode, DNA). Relevan untuk Bahasa Indonesia sebagai pertanyaan terbuka (tokenizer Inggris-sentris; lihat M06), bukan klaim yang sudah diuji.

**Prediksi di ruang embedding.** Gagasan JEPA (LeCun): prediksi representasi abstrak target, bukan isi mentahnya (I-JEPA 2301.08243 untuk gambar; V-JEPA 2 2506.09985 untuk video, dibahas di M37). Untuk bahasa: **LLM-JEPA** (Huang, LeCun, Balestriero; 2509.14252) menambah objektif JEPA pada training LLM dan mengklaim unggul "by a significant margin" pada NL-RX, GSM8K, Spider, RottenTomatoes lintas Llama3, OpenELM, Gemma2, OLMo. **Large Concept Model** (Meta, 2412.08821): memprediksi kalimat berikutnya di ruang embedding SONAR (200 bahasa); 1,6B/1,3T token, lalu 7B/2,7T token. **CALM** (Shao dkk., 2510.27688): autoencoder memampatkan K token menjadi satu vektor kontinu (rekonstruksi > 99,9%), sehingga langkah generatif berkurang K kali. VL-JEPA (2512.10942) untuk vision-language. Semua ini riset per 24 Des 2026.

### 2.8 Membaca klaim arsitektur baru (`s-status`)

Daftar periksa (aturan praktis kursus):
1. **Baseline seukuran dan data sama?** (Waleffe dkk. adalah contoh baik; ARC Prize menunjukkan HRM vs Transformer seukuran.)
2. **Skala?** Hasil 125M–1,5B sering tidak bertahan di 8B+.
3. **Yang diukur kualitas atau kecepatan, dan dengan pengaturan apa?** (LLaDA: langkah = panjang; token/detik vendor: hardware dan batch berbeda.)
4. **Efek arsitektur atau efek prosedur?** (Loop luar dan augmentasi pada HRM.)
5. **Ada bobot dan kode?** (Bobot terbuka memungkinkan verifikasi; "demo eksperimental" belum.)
6. **Siapa yang mengukur?** Pisahkan klaim penulis, pengukuran pihak ketiga, dan spekulasi.
7. **Tanggal.** Status berubah dalam hitungan bulan; setiap baris tabel status bertanggal.

**Miskonsepsi: "Kalau belum dipakai flagship, berarti idenya gagal."** Mamba murni tidak di flagship, tetapi gagasannya hidup di hibrida (Nemotron, Granite) dan di linear attention berdelta (M18); diffusion LM baru 2025–2026 masuk bobot terbuka lab besar; loop baru masuk flagship terbuka akhir 2026, sekitar delapan tahun setelah Universal Transformer (arXiv Juli 2018).

## 3. Detail arsitektur & layer

### 3.1 Blok Mamba mini, layer demi layer `[dijalankan]`

Konfigurasi: `MambaConfig(vocab_size=128, hidden_size=64, state_size=16, num_hidden_layers=2, expand=2, conv_kernel=4)`; `time_step_rank='auto'` → \(\lceil 64/16\rceil=4\). Total terukur `sum(p.numel())` = **73.664**, cocok dengan hitungan tangan (embedding di-*tie* ke LM head).

| Nama (per layer) | Operasi | Hyperparameter | Shape keluaran (B, T, ·) | Parameter |
|---|---|---|---|---|
| `norm` | RMSNorm | d = 64 | (B, T, 64) | 64 |
| `in_proj` | Linear d → 2Ed (cabang x dan gerbang z) | E = 2 | (B, T, 256) | 64 × 256 = 16.384 |
| `conv1d` | konvolusi kausal depthwise | kernel 4, 128 kanal, bias | (B, 128, T) | 128 × 4 + 128 = 640 |
| `x_proj` | Linear Ed → (R + 2N): Δ mentah, B_t, C_t | R = 4, N = 16 | (B, T, 36) | 128 × 36 = 4.608 |
| `dt_proj` | Linear R → Ed, lalu softplus | bias | (B, T, 128) | 4 × 128 + 128 = 640 |
| `A_log` | \(A=-\exp(A_{\log})\), diagonal | Ed × N | — | 128 × 16 = 2.048 |
| `D` | skip \(D\,x_t\) | Ed | — | 128 |
| scan selektif | \(h_t=e^{\Delta_tA}h_{t-1}+\Delta_tB_tx_t\), \(y_t=C_th_t+Dx_t\), lalu × SiLU(z) | — | (B, T, 128) | 0 |
| `out_proj` | Linear Ed → d | — | (B, T, 64) | 128 × 64 = 8.192 |
| **per layer** | | | | **32.704** |
| total | 2 layer + embedding 128 × 64 + norm akhir 64 | | logits (B, T, 128) | 65.408 + 8.192 + 64 = **73.664** |

State inferensi per layer: `ssm_states` (B, 128, 16) = 2.048 + `conv_states` (B, 128, 4) = 512.

### 3.2 Ukuran cache vs panjang urutan, model mini acak `[dijalankan]`

torch 2.16.0+cpu, transformers 5.27.1, bobot acak (seed 0), `use_cache=True`, satu forward. Elemen cache dihitung dengan menelusuri semua tensor di objek cache.

| Model mini | Konfigurasi ringkas | Parameter | Cache T = 16 | Cache T = 64 | Sifat |
|---|---|---|---|---|---|
| `LlamaForCausalLM` | d 64, 2 layer, 4 head, 2 KV head | 107.328 | 2.048 | 8.192 | KV = 2 × 2 layer × 2 head × 16 dim × T = 128T |
| `MambaForCausalLM` | §3.1 | 73.664 | 5.122 | 5.122 | tetap (2 × 2.560 state + 2 penghitung) |
| `Mamba2ForCausalLM` | d 64, N 16, 8 head × 16, chunk 16 | 72.752 | 5.378 | 5.378 | tetap |
| `RwkvForCausalLM` | d 64, 2 layer | 91.776 | 640 | 640 | tetap |
| `xLSTMForCausalLM` | d 64, 4 head, 2 blok, `qk_dim_factor=1.0` | 132.560 | 2.185 | 2.185 | tetap |
| `JambaForCausalLM` | 4 layer: 1 attention (offset 2, periode 4), 3 Mamba, MoE 4 expert tiap 2 layer | 373.548 | 8.707 | 11.779 | hanya layer attention yang tumbuh: +64 per token (11.779 − 8.707 = 3.072 = 64 × 48) |

### 3.3 Pola layer hibrida dari `config.json` resmi (dibaca 24 Des 2026)

| Model (repo dibuat; lisensi) | Layer | Komposisi | Rincian lain |
|---|---|---|---|
| `ibm-granite/granite-4.0-h-small` (2025-09-16; apache-2.0) | 40 | 36 `mamba` + 4 `attention` (9 : 1) | hidden 4.096, `mamba_d_state` 128, 128 head Mamba, 32/8 head attention, MoE top-10, konteks 131.072; total 32.207.337.984 |
| `nvidia/Nemotron-Labs-Cascade-3-30B-A3B` (2026-12-18; other) | 52 | pola `MEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEM*EMEMEMEME`: 23 M (Mamba-2), 23 E (MoE), 6 * (attention) | hidden 2.688, `ssm_state_size` 128, 64 head × 64, attention 32 Q / 2 KV, 128 expert top-6, konteks 1.048.576; total 31.577.937.344 |
| `tiiuae/Falcon-H1-34B-Instruct` (2025-05-01; other) | 72 | hibrida **paralel**: attention dan SSM dalam satu layer (paper "hybrid-head") | hidden 5.120, `mamba_d_state` 256, attention 20 Q / 4 KV, konteks 262.144; total 33.642.516.224 |
| Jamba (AI21, 2403.19887) | — | blok Transformer dan Mamba berselang + MoE di sebagian layer; muat di satu GPU 80 GB; konteks 256K | rasio rinci tidak dibaca di sesi ini |

Huruf pola NemotronH: konvensi `M`/`E`/`*` diturunkan dari kecocokan jumlah dengan field config (`mamba_*`, `n_routed_experts`, `num_attention_heads`), bukan dari dokumen resmi (lihat §15).

### 3.4 Diffusion LM: konfigurasi nyata

| Model | Basis | Layer / hidden | Attention | FFN / MoE | Vocab; token mask | Konteks | Total tersimpan | Lisensi |
|---|---|---|---|---|---|---|---|---|
| LLaDA-8B-Base (GSAI-ML, 2025-02-19) | dari nol, blok gaya Llama, tanpa bias, **dua arah** | 32 / 4.096 | 32 head, MHA (`n_kv_heads` 32) | SwiGLU 12.288 | 126.464; `mask_token_id` 126.336 | 4.096 | 8.015.581.184 | MIT |
| Dream-v0-Instruct-7B (2025-04-03) | inisialisasi Qwen2.5-7B | 28 / 3.584 | 28 Q / 4 KV | 18.944 | 152.064; mask 151.666 | 131.072 | 7.615.616.512 | Apache-2.0 |
| DiffusionGemma 26B A4B it (2026-06-09) | fine-tune Gemma 4 26B A4B | 30 / 2.816 | 25 sliding (1.024) + 5 full; 16 Q / 8 KV | 128 expert | 262.144 | 262.144 (`max_position_embeddings`; card: hingga 256K) | 25.823.778.864 | Apache-2.0 |
| LLaDA2.0-mini / -flash (inclusionAI, 2025-11-25) | konversi dari AR | — | — | MoE | — | — | 16.255.643.392 / 102.889.705.216 | Apache-2.0 |
| LLaDA-MoE-v2-30B-A3B-Base (2026-08-17) | dari nol, 23,5T token | — | — | MoE 30B-A3B | — | — | 31.781.497.856 | Apache-2.0 |
| Nemotron-Labs-Diffusion-14B (2026-04-22) | tiga mode: AR, diffusion, self-speculation | — | — | — | — | — | 13.506.073.600 | other (`license_name` nvidia-nemotron-open-model-license, API HF) |

**Cek hitungan LLaDA-8B `[dijalankan]`:** per layer \(4d^2+3d\cdot12.288+2d=67.108.864+150.994.944+8.192=218.112.000\); × 32 = 6.979.584.000; embedding + LM head tidak di-tie 2 × 126.464 × 4.096 = 1.035.993.088; norm akhir 4.096. Total **8.015.581.184** = `safetensors.total` API HF persis. Pelajaran: denoiser masked diffusion adalah Transformer biasa tanpa causal mask; perbedaannya ada pada data masukan (token [MASK]) dan objektif.

### 3.5 Model loop: struktur dari config dan kode

| Model | Layer unik | Prelude / loop / coda | Siklus | Kedalaman efektif | Sumber struktur | Catatan |
|---|---|---|---|---|---|---|
| GLM-5.4 (Z.ai; 2026-12-01; other) | 78 | 26 / 28 / 24 | 2 | 106 | config resmi + dokumen Z.ai | 78 `indexed_attention`, MoE 256 expert top-8 + 1 shared, MTP 1, `loop_swa_window` 128, 2 `loop_damp_gates`; menurut dokumen Z.ai siklus 2 melanjutkan state siklus 1 lewat gerbang per iterasi dan KV pass 2 = KV jarang pass 1 + jendela geser sendiri (pemetaan ke field config = inferensi) |
| Inkling 2 Mini (Thinking Machines; 2026-11-17; apache-2.0) | 24 | 6 / 12 / 6 (layer 6–17 diulang) | 3 | 48 | blog resmi + kode `inkling2_loop` transformers 5.27.1 | hidden 2.304, 24 Q / 8 KV, 128 expert top-8 (dipangkas dari 384), attention residual per blok 6 layer, `loop_gate_rank` 64; tiap pass mulai dari keluaran prelude; KV cache per pass |
| TML-d24-varloop-research (2026-11-18; apache-2.0) | 24 | 6 / 12 / 6 | 1–5 saat training; diuji sampai 10 | 24–72 (10 pass → 132) | blog resmi | untuk riset monitorability; blog: kinerja penalaran serial terus naik sampai 10 loop, "twice as many as it was trained with" |
| Huginn-0125 (2025-01-08; apache-2.0) | 8 | 2 / 4 / 2 | acak saat training; `mean_recurrence` 32 | 132 pada r = 32 | config | n_embd 5.280; total tersimpan 3.911.400.096 |
| Ouro-1.4B / 2.6B (2025-10-28; apache-2.0) | 24 / 48 | 0 / semua / 0 | 4 (`total_ut_steps`) | 96 / 192 | config | early exit (`early_exit_threshold` 1,0) |
| TRM (2510.04871) | 2 | jaringan 2 layer, n = 6 update laten + 1 update jawaban, T = 3 | per langkah supervisi | 42 per langkah supervisi, ≤ 16 langkah | paper Tabel 1 | 7M parameter; bukan LLM |

### 3.6 BLT di transformers 5.27.1 `[introspeksi]`

`BltConfig` membawa empat sub-config (`patcher_config`, `encoder_config`, `decoder_config`, `global_config`) dan default `vocab_size=260` (256 byte + token khusus), `patch_size=4`, `patching_mode='entropy'`, `patching_threshold=1.335442066192627`, `max_patch_length=None`, `local_attention_window_len=512`, `cross_attn_k=2`, `encoder_hash_byte_group_vocab=500002`. Struktur: patcher (model entropi byte kecil) → encoder lokal (byte → patch, cross-attention) → latent global transformer (atas patch) → decoder lokal (patch → byte).

## 4. Kode terverifikasi & referensi fungsi

Spesifikasi tidak mewajibkan kartu fungsi (`fns: []`). Riset menemukan kelas arsitektur alternatif di `transformers` 5.27.1, jadi kartu ringkas ditambahkan di §4.4. Semua kode di bawah dijalankan dengan `.work/venv/Scripts/python.exe` (Python 3.12, torch 2.16.0+cpu, transformers 5.27.1, numpy 2.5.5) pada 24 Des 2026.

### 4.1 Daftar kelas arsitektur alternatif di transformers 5.27.1 `[introspeksi]`

`CONFIG_MAPPING_NAMES` (849 tipe) memuat, antara lain: `mamba`, `mamba2`, `falcon_mamba`, `jamba`, `zamba`, `zamba2`, `bamba`, `falcon_h1`, `granitemoehybrid`, `nemotron_h`, `recurrent_gemma`, `rwkv`, `xlstm`, `lfm2`, `lfm2_moe`, `lfm3`, `qwen3_next`, `kimi_linear`, `minimax`, `blt`, `diffusion_gemma`, `inkling2_loop`, `glm5_next`. **Tidak ada**: `llada`, `Dream`, `glm_loop` (GLM-5.4 meminta transformers 5.28.0), `rwkv7`, `ouro`, `huginn_raven`, `nemotron_labs_diffusion` — model ini memakai `trust_remote_code` atau versi lebih baru. **Jebakan:** `diffllama` adalah Llama dengan *differential attention*, bukan diffusion LM.

```python
# [introspeksi] .work/scratch/riset-M21/introspect_cfg.py (ringkas)
import re
from transformers.models.auto.configuration_auto import CONFIG_MAPPING_NAMES
pat = re.compile(r"mamba|jamba|zamba|bamba|rwkv|xlstm|recurrent|falcon_h|nemotron_h|granitemoehybrid|lfm|qwen3_next|kimi_linear|blt|diffusion|loop", re.I)
print([k for k in sorted(CONFIG_MAPPING_NAMES) if pat.search(k)])
```

### 4.2 Model mini acak dan ukuran cache `[dijalankan]`

Bahan untuk `code/introspeksi_alternatif.py`. Tidak ada training; hanya instansiasi bobot acak dan satu forward.

```python
# [dijalankan] torch 2.16.0+cpu, transformers 5.27.1 — cuplikan inti
import torch
from transformers import (LlamaConfig, LlamaForCausalLM, MambaConfig, MambaForCausalLM,
                          xLSTMConfig, xLSTMForCausalLM)
torch.manual_seed(0); V = 128
models = {
  "llama": LlamaForCausalLM(LlamaConfig(vocab_size=V, hidden_size=64, intermediate_size=172,
             num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2)),
  "mamba": MambaForCausalLM(MambaConfig(vocab_size=V, hidden_size=64, state_size=16,
             num_hidden_layers=2, expand=2, conv_kernel=4)),
  "xlstm": xLSTMForCausalLM(xLSTMConfig(vocab_size=V, hidden_size=64, embedding_dim=64, num_heads=4,
             num_blocks=2, num_hidden_layers=2, qk_dim_factor=1.0, v_dim_factor=1.0)),
}
def n_elem(obj, d=0):                      # jumlah elemen semua tensor di objek cache
    if torch.is_tensor(obj): return obj.numel()
    if d > 5: return 0
    if isinstance(obj, (list, tuple)): return sum(n_elem(x, d+1) for x in obj)
    if isinstance(obj, dict): return sum(n_elem(x, d+1) for x in obj.values())
    if hasattr(obj, "__dict__"): return sum(n_elem(x, d+1) for x in vars(obj).values())
    return 0
for name, m in models.items():
    m.eval()
    for T in (16, 64):
        with torch.no_grad():
            out = m(torch.randint(0, V, (1, T)), use_cache=True)
        cache = getattr(out, "past_key_values", None) or getattr(out, "cache_params", None)
        print(name, T, n_elem(cache))
```
Keluaran nyata (ringkas; tabel lengkap di §3.2):
```text
llama 16 2048 | llama 64 8192
mamba 16 5122 | mamba 64 5122
xlstm 16 2185 | xlstm 64 2185
```
Catatan versi: transformers 5.27.1 mencetak `past_key_values/cache_params are deprecated. Use cache instead` dan memakai implementasi PyTorch referensi untuk scan selektif bila `mamba_ssm`/`causal_conv1d` tidak terpasang (benar tetapi lambat). `use_mamba_kernels=False` sudah tidak berpengaruh. **Jebakan terukur:** xLSTM mini dengan `qk_dim_factor=0.5` (nilai bawaan) gagal saat forward `use_cache=True` dengan `ValueError: matC_old has wrong shape, got torch.Size([1, 4, 16, 16])`; dengan `qk_dim_factor=1.0` berjalan.

### 4.3 Denoiser eksak Bahasa Mini `[dijalankan]`

Bahan untuk `code/masked_diffusion_mini.py`. Memakai enumerator acuan R03 (`bahasa_mini_ref.enumerate_language()`, 120.377 kalimat, ±1,5 detik). Denoiser **eksak**: marginal tiap posisi tertutup = jumlah peluang kalimat sepanjang L yang cocok dengan token terbuka.

```python
# [dijalankan] inti denoiser eksak + peluang eksak kalimat sah
import itertools, numpy as np
from collections import defaultdict
import bahasa_mini_ref as bm              # di proyek: llm_mini.bahasa_mini
Lang, _ = bm.enumerate_language(); V = bm.VOCAB; idx = {w: i for i, w in enumerate(V)}
bylen = defaultdict(list)
for s, p in Lang.items(): bylen[len(s)].append((s, p))

class Canvas:                              # distribusi eksak p(x | |x| = L)
    def __init__(self, L):
        self.L = L
        self.S = np.array([[idx[w] for w in s] for s, _ in bylen[L]], dtype=np.int16)
        p = np.array([p for _, p in bylen[L]]); self.p = p / p.sum()
    def mask(self, rev):                   # rev: tuple (posisi, id_token) yang sudah terbuka
        m = np.ones(len(self.p), bool)
        for i, t in rev: m &= self.S[:, i] == t
        return m
    def marg(self, rev):                   # denoiser eksak: marginal tiap posisi tertutup
        m = self.mask(rev); Z = self.p[m].sum(); opened = dict(rev)
        return {i: np.bincount(self.S[m, i], weights=self.p[m], minlength=len(V)) / Z
                for i in range(self.L) if i not in opened}, m

def schedule(n, k):                        # pembagian token per langkah gaya LLaDA
    b, r = divmod(n, k); return [b + 1 if j < r else b for j in range(k)]

def p_valid(cv, k, order):                 # P(kalimat akhir sah), token per langkah diambil saling bebas
    sc, memo = schedule(cv.L, k), {}
    def V_(rev, j):
        if len(rev) == cv.L: return 1.0
        if (rev, j) in memo: return memo[(rev, j)]
        mg, m = cv.marg(rev); masked = sorted(mg); c = sc[j]
        if order == "kiri-kanan": subs = [(tuple(masked[:c]), 1.0)]
        elif order == "yakin":
            rk = sorted(masked, key=lambda i: (-mg[i].max(), i)); subs = [(tuple(sorted(rk[:c])), 1.0)]
        else:
            cm = list(itertools.combinations(masked, c)); subs = [(x, 1 / len(cm)) for x in cm]
        tot = 0.0
        for cmb, w in subs:                # hanya kombinasi yang konsisten dengan kalimat sah
            for combo in np.unique(cv.S[m][:, list(cmb)], axis=0):
                pr = np.prod([mg[i][t] for i, t in zip(cmb, combo)])
                new = tuple(sorted(rev + tuple(zip(cmb, map(int, combo)))))
                tot += w * pr * V_(new, j + 1)
        memo[(rev, j)] = tot; return tot
    return V_(tuple(), 0)

cv = Canvas(5)
print({k: {o: round(p_valid(cv, k, o), 6) for o in ("acak", "kiri-kanan", "yakin")} for k in (1, 2, 3, 5)})
```
Keluaran nyata:
```text
{1: {'acak': 0.040827, 'kiri-kanan': 0.040827, 'yakin': 0.040827},
 2: {'acak': 0.305552, 'kiri-kanan': 0.11901, 'yakin': 0.540929},
 3: {'acak': 0.565558, 'kiri-kanan': 0.532878, 'yakin': 0.88324},
 5: {'acak': 1.0, 'kiri-kanan': 1.0, 'yakin': 1.0}}
```
Waktu: L ≤ 5 di bawah 15 detik total; L = 6 dengan urutan acak k = 6 ±49 detik (rekursi atas semua himpunan posisi). Untuk berkas `code/`, batasi L ≤ 5 atau pakai Monte Carlo.

### 4.4 Kartu kelas (ditemukan di library terpasang) `[introspeksi]`

Sumber yang dicek: berkas sumber terpasang `transformers/models/<nama>/configuration_*.py` dan `generation_diffusion_gemma.py` (versi 5.27.1); tidak ada halaman dokumentasi web yang dibuka.

**`MambaConfig`** — parameter yang relevan (default): `vocab_size`, `hidden_size=768`, `state_size=16` (N), `num_hidden_layers=32`, `expand=2` (E), `conv_kernel=4`, `time_step_rank='auto'` (= ⌈d/16⌉), `time_step_min=0.001`, `time_step_max=0.1`. Pasangan model: `MambaForCausalLM` → `logits` (B, T, V) dan cache berukuran tetap. Jebakan: tanpa paket `mamba_ssm` jalur PyTorch dipakai (lambat).

**`Mamba2Config`** — `num_heads=128`, `head_dim=64`, `hidden_size=4096`, `state_size=128`, `num_hidden_layers=64`, `expand=2`, `conv_kernel=4`, `n_groups=8`, `chunk_size=256`. Jebakan: `num_heads × head_dim` harus sama dengan `expand × hidden_size` (mini kami: 8 × 16 = 2 × 64).

**`RwkvConfig`** — `hidden_size=4096`, `num_hidden_layers=32`, `attention_hidden_size=None` (= hidden). Ini RWKV-4; RWKV-7 (`rwkv7`) tidak ada di 5.27.1.

**`xLSTMConfig`** — `hidden_size=4096`, `embedding_dim=None`, `num_hidden_layers=32`, `num_blocks=None`, `num_heads=8`, `qk_dim_factor=0.5`, `v_dim_factor=1.0`, `chunkwise_kernel='chunkwise--native_autograd'`, `mode='inference'`, `chunk_size=64`, `gate_soft_cap=15.0`. Jebakan: lihat §4.2 (`qk_dim_factor=0.5` pada mini gagal dengan cache).

**`NemotronHConfig`** — `layers_block_type=None` (pola layer), `ssm_state_size=128`, `mamba_num_heads=128`, `mamba_head_dim=64`, `n_groups=8`, `conv_kernel=4`, `chunk_size=128`, `mlp_hidden_act='relu2'`, `n_routed_experts=8`, `num_experts_per_tok=2`, `moe_latent_size=None`, `num_nextn_predict_layers=0`, `mamba_ssm_cache_dtype='float32'`. Config repo memakai `hybrid_override_pattern` berupa string huruf.

**`BltConfig`** — lihat §3.6.

**`DiffusionGemmaGenerationConfig`** dan **`EntropyBoundSamplerConfig`** — default generasi: `max_denoising_steps=48`, `sampler_config=EntropyBoundSamplerConfig(entropy_bound=0.1)`, `stability_threshold=1`, `confidence_threshold=0.005`; penjadwal suhu linear \(t=t_{min}+(t_{max}-t_{min})\cdot n/N\) dengan `cur_step` = langkah **tersisa**. Kelas `EntropyBoundSampler(config, canvas_length, vocab_size, max_denoising_steps)`:
- `initialize_canvas(batch_size, device)` → `LongTensor` (B, canvas_length) token acak seragam;
- `accept_canvas(current_canvas, denoiser_canvas, logits, cur_step)` → kanvas (B, C): urutkan entropi naik, terima selama `cumsum − entropi ≤ entropy_bound`;
- `renoise_canvas(accepted_canvas, cur_step)` → token yang tidak diterima diganti token acak.
Model: `DiffusionGemmaForBlockDiffusion`, `DiffusionGemmaConfig(canvas_length=256, …)`.

```python
# [dijalankan] logika accept_canvas, disalin dari transformers 5.27.1 dan diuji pada entropi Bahasa Mini
import torch
H = torch.tensor([[2.599, 2.792, 2.190, 2.776, 0.0]])   # entropi marginal L=5, semua tertutup (nat)
s, order = torch.sort(H, dim=-1)
sel = (torch.cumsum(s, -1) - s) <= 0.1                    # entropy_bound = 0.1
mask = torch.zeros_like(sel).scatter(-1, order, sel)
print(mask)   # tensor([[False, False,  True, False,  True]]) -> terima posisi 2 dan 4 ('.')
```

**`Inkling2LoopTextConfig`** — `num_hidden_layers=24`, `hidden_size=2304`, `n_layers_per_attn_res_block=6`, `loop_layer_index_start=6`, `loop_layer_index_end=18`, `loop_num_passes=3`, `loop_gate_rank=64`, `sliding_window_size=1024`, `n_routed_experts=128`, `num_experts_per_tok=8`, `final_logit_softcapping=30.0`. Validasi: start dan end harus kelipatan `n_layers_per_attn_res_block`; `loop_num_passes ≥ 1`. Dekorator `@auto_docstring(checkpoint="thinkingmachines/Inkling-2-Mini")`.

### 4.5 Rekurensi SSM skalar `[dijalankan]`

Bahan `code/ssm_rekurensi.py`:
```python
# [dijalankan] h_t = a_t h_{t-1} + b_t x_t, a_t = exp(-delta_t*lam), b_t = delta_t
import math
def bobot_token(deltas, lam=1.0):
    a = [math.exp(-d * lam) for d in deltas]
    return [deltas[j] * math.prod(a[j+1:]) for j in range(len(deltas))]
print([round(w, 4) for w in bobot_token([2.0, 0.05, 0.05, 0.05, 3.0, 0.05])])
# [0.0815, 0.0021, 0.0023, 0.0024, 2.8537, 0.05]
for a in (0.9, 0.99, 0.999): print(a, round(math.log(0.5) / math.log(a), 2))   # 6.58, 68.97, 692.8
```

### 4.6 Kartu tambahan dari kode modul (orchestrator)

Kelas dan fungsi berikut dipakai `code/introspeksi_alternatif.py` dan kode M21, lalu kartunya dibuat builder M21. Signature dicek ulang di venv. M21 menjadi pemiliknya.

**`transformers.Mamba2ForCausalLM`**: `Mamba2ForCausalLM(config: Mamba2Config)` (docstring/inspect di venv torch 2.16.0+cpu, transformers 5.27.1, numpy 2.5.5; kartu ditambahkan orchestrator 25 Des 2026 setelah builder M21 memakainya). Model bahasa Mamba-2 dengan kepala LM. State rekuren dikembalikan di `cache_params` (5.27.1 mencetak pesan deprecation yang menyarankan `cache`). Model mini bobot acak M21: 5.378 elemen cache pada T 16 maupun 64, jadi tetap (`code/introspeksi_alternatif.py`).

**`transformers.RwkvForCausalLM`**: `RwkvForCausalLM(config: RwkvConfig)`. Model bahasa RWKV-4. State rekurennya ada di `out.state` (list 5 tensor), bukan `past_key_values` atau `cache_params` (temuan builder M21, lihat FACTS).

**`transformers.JambaConfig`**: 43 parameter. Kunci hibrida beserta default-nya: `attn_layer_period=8`, `attn_layer_offset=4` (satu layer attention tiap 8 layer, mulai indeks 4), `expert_layer_period=2`, `expert_layer_offset=1`, `num_experts=16`, `num_experts_per_tok=2`, `mamba_d_state=16`, `mamba_d_conv=4`, `mamba_expand=2`. `use_mamba_kernels=True` deprecated di 5.27.1 dan tidak berpengaruh di CPU.

**`transformers.JambaForCausalLM`**: `JambaForCausalLM(config: JambaConfig)`. Model hibrida Mamba + attention + MoE. Cache dibaca dari `past_key_values` dan bersifat gabungan: KV tumbuh di layer attention, state tetap di layer Mamba. Model mini M21 (373.548 parameter): 8.707 → 11.779 elemen dari T 16 ke 64.

**`torch.full_like`**: `full_like(input, fill_value, *, dtype=None, layout=torch.strided, device=None, requires_grad=False, memory_format=torch.preserve_format) -> Tensor`. Tensor berbentuk sama dengan `input` yang semua elemennya `fill_value`; dipakai untuk kanvas token mask pada diffusion teks.

## 5. Angka penting & praktik industri

### 5.1 SSM dan RNN baru

| Fakta | Angka | Sumber (dibuka 24 Des 2026) |
|---|---|---|
| Mamba-3B vs Transformer | mengungguli Transformer seukuran, menyamai Transformer 2× ukurannya; throughput inferensi 5× | abstrak 2312.00752 |
| Mamba-2 | inti layer 2–8× lebih cepat dari Mamba | abstrak 2405.21060 |
| Mamba-3 (1,5B) | +0,6 poin akurasi hilir vs Gated DeltaNet; MIMO +1,2 lagi (total +1,8); perplexity setara Mamba-2 dengan separuh state | abstrak 2603.15569 |
| Perbandingan adil 8B (Waleffe dkk.) | data sama s.d. 3,5T token; hibrida 43% Mamba-2/7% attention/50% MLP: +2,65 poin rata-rata di 12 tugas, prediksi hingga 8× lebih cepat saat generasi; SSM murni kalah di MMLU 5-shot dan Phonebook | abstrak 2406.07887 |
| Nemotron-H | 8B dan 56B/47B; hingga 3× lebih cepat dari Transformer setara | abstrak 2504.03624 |
| Falcon-H1 | 0,5B–34B, hibrida paralel; 34B diklaim setara/mengungguli model hingga 70B | abstrak 2507.22448 |
| Granite 4.0-H-Small | 36 Mamba : 4 attention | config resmi |
| RWKV-7 Goose | 0,19–2,9B, korpus 3,1T token multibahasa, Apache-2.0 | abstrak 2503.14456 |
| xLSTM 7B | "fastest and most efficient 7B LLM" (klaim) | abstrak 2503.13427 |
| KV cache Llama-3.1-8B | 128 KiB/token bf16; 16 GiB pada 131.072 token | hitung dari config (cocok FACTS) |

### 5.2 Diffusion LM: kualitas dan kecepatan (dengan kondisi)

**LLaDA 8B Base vs LLaMA3 8B Base** (Tabel 1 LLaDA; angka dalam kurung = shot; protokol penulis):

| Benchmark | LLaDA 8B (2,3T token) | LLaMA3 8B (15T) | LLaMA2 7B (2T) |
|---|---|---|---|
| MMLU (5) | 65,9 | 65,4 | 45,9 |
| BBH (3) | 49,7 | 62,1 | 39,4 |
| ARC-C (0) | 45,9 | 53,1 | 46,3 |
| HellaSwag (0) | 70,5 | 79,1 | 76,0 |
| TruthfulQA (0) | 46,1 | 44,0 | 39,0 |
| WinoGrande (5) | 74,8 | 77,3 | 72,5 |
| PIQA (0) | 73,6 | 80,6 | 79,1 |
| GSM8K (4) | 70,3 | 48,7 | 13,1 |
| Math (4) | 31,4 | 16,0 | 4,3 |
| GPQA (5) | 25,2 | 25,9 | 25,7 |

Kondisi: pretraining 2,3T token, 0,13 juta jam GPU H800; untuk benchmark berbasis generasi, panjang generasi dan langkah = 1.024 (Base), jadi satu token per langkah. Pada GSM8K dan Math, LLaDA 8B Base disebut setara LLaMA3 8B Base dengan throughput 1,5× dan 1,8× lebih tinggi (Lampiran B: satu A100-80GB, batch 1, bf16, panjang keluaran LLaDA tetap 256 token, jumlah langkah diatur; LLaMA3 memakai KV cache, LLaDA tanpa optimasi inferensi).

**DiffusionGemma 26B A4B vs Gemma 4 26B A4B** (model card resmi; instruction-tuned; sampler EB yang direkomendasikan):

| Benchmark | DiffusionGemma | Gemma 4 26B A4B |
|---|---|---|
| MMLU Pro | 77,6% | 82,6% |
| AIME 2026 tanpa tool | 69,1% | 88,3% |
| LiveCodeBench v6 | 69,1% | 77,1% |
| Codeforces ELO | 1.429 | 1.718 |
| GPQA Diamond | 73,2% | 82,3% |
| Tau2 (rata-rata 3) | 56,2% | 68,2% |
| HLE tanpa tool | 11,0% | 8,7% |
| HLE dengan pencarian | 11,9% | 17,2% |
| BigBench Extra Hard | 47,6% | 64,8% |
| MMMLU | 81,5% | 86,3% |
| MMMU Pro | 54,3% | 73,8% |
| MRCR v2 8 needle 128k | 32,0% | 44,1% |

Kecepatan DiffusionGemma: ±20 token per forward pass dan ±1.500 token/detik pada satu H100 (abstrak laporan, rata-rata suite); model card: 15–20 token per forward pass, > 1.100 token/detik per pengguna pada batch kecil (H100, FP8). Blog Google (10 Jun 2026): hingga 4× lebih cepat di GPU khusus, ditujukan untuk konkurensi rendah; parameter aktif disebut ±3,8B (laporan dan blog) dan ±4B (dokumentasi developer).

**Lainnya.**
- Mercury Coder Mini dan Small: 1.109 dan 737 token/detik pada H100, diukur Artificial Analysis (abstrak 2506.17298, Jun 2025); API publik Inception.
- Fast-dLLM: hingga 27,6× throughput pada LLaDA dan Dream dengan KV cache blok + decoding paralel berambang keyakinan (abstrak).
- EB-Sampler: ±2–3× lebih cepat pada benchmark kode dan matematika tanpa kehilangan performa (abstrak 2505.24857).
- LLaDA MoE v2: 30B-A3B, 23,5T token (±65% token pretraining Qwen3), "approaches Qwen3" pada beberapa benchmark (abstrak 2608.03457).
- Seed Diffusion Preview (ByteDance, 2508.02193) dan Gemini Diffusion (DeepMind, demo eksperimental sejak Mei 2025) ada, tetapi angka kecepatannya tidak dicek ulang di sesi ini.

**Aturan praktis** (label: aturan praktis). Bandingkan kecepatan hanya pada hardware, presisi, dan batch yang sama; laporkan jumlah langkah dan ukuran blok bersama skor.

### 5.3 Loop

| Model | Klaim / angka | Sumber |
|---|---|---|
| Inkling 2 Mini | 26,4B total, 3,4B aktif, 5,4B aktivasi bobot per token; memori ±20 GB (NVFP4, 4 layer terakhir MXFP8); DeepSWE v1.1 48,2%, Vals Index v2.2 46,5% (laporan vendor) | thinkingmachines.ai, 20 Nov 2026 |
| Inkling 2 Mini, efisiensi | tanpa loop 7,5% lebih murah dilatih tetapi butuh > 1,5× compute untuk menyamai loss; gain setara compute 1,51–1,91× (loop tengah) vs 1,24–1,36× (loop akhir) | sda. |
| GLM-5.4 | "comparable to 2T–3T parameter models" (klaim); 753,99B parameter tersimpan; konteks 1M | docs.z.ai + API HF |
| Huginn-3.5B | 800B token; perbaikan hingga komputasi setara 50B parameter | abstrak 2502.05171 |
| Ouro 1.4B / 2.6B | 7,7T token; setara model hingga 12B | abstrak 2510.25741 |
| HRM | 27M parameter, ±1.000 contoh; ARC Prize: 32% / 2% (semi-privat) | abstrak 2506.21734; arcprize.org |
| TRM | 7M, 2 layer, 45% / 8% | abstrak 2510.04871 |
| URM | 53,8% / 16,0% pass@1 | abstrak 2512.14693 |

### 5.4 Memori, byte, embedding

- Titans: > 2M konteks dengan akurasi needle-in-haystack lebih tinggi dari baseline (klaim, abstrak 2501.00663).
- TTT: 125M–1,3B; Mamba berhenti membaik setelah 16k konteks (abstrak 2407.04620).
- BLT: sampai 8B parameter dan 4T byte; hingga 50% lebih sedikit FLOP inferensi pada performa setara Llama 3 (paper §1).
- LCM: 1,6B/1,3T token; 7B/2,7T token (abstrak 2412.08821).
- CALM: K token → 1 vektor, rekonstruksi > 99,9% (abstrak 2510.27688).

## 6. Perkembangan terbaru 2025–2026

Urut tanggal; tanggal arXiv = versi pertama (API arXiv, dicek 24 Des 2026); tanggal repo HF = `createdAt`.

| Tanggal | Peristiwa | Sumber primer | Mengapa penting |
|---|---|---|---|
| 2025-01-08 / 2025-02-07 | Huginn-0125 (repo) / paper recurrent depth 3,5B | HF `tomg-group-umd/huginn-0125`; arXiv 2502.05171 | loop dengan rekurensi acak, kedalaman diatur saat inferensi |
| 2025-02-14 | LLaDA 8B | arXiv 2502.09992; HF GSAI-ML (MIT) | diffusion LM dari nol skala 8B setara LLaMA3 8B di beberapa tugas |
| 2025-03-12 | Block Diffusion (BD3-LM) | arXiv 2503.09573 | dasar penyempurnaan per blok |
| 2025-03-17 / 18 | xLSTM 7B; RWKV-7 Goose | arXiv 2503.13427; 2503.14456 | RNN generasi baru skala LLM |
| 2025-04-04 | Nemotron-H | arXiv 2504.03624 | hibrida Mamba-Transformer dari vendor besar |
| 2025-04-15 | Bobot BLT 1B/7B (gated) | HF `facebook/blt-*` | model byte bisa diuji publik |
| 2025-05-28 / 30 | Fast-dLLM; EB-Sampler | arXiv 2505.22618; 2505.24857 | menjelaskan dan mengatasi masalah independensi decoding paralel |
| 2025-06-17 | Mercury (laporan) | arXiv 2506.17298 | diffusion LM komersial lewat API |
| 2025-06-26 / 2025-08-15 | HRM / analisis ARC Prize | arXiv 2506.21734; arcprize.org/blog/hrm-analysis | pola klaim–kritik |
| 2025-07-10 | H-Net | arXiv 2507.07955 | chunking dinamis byte ujung-ke-ujung |
| 2025-07-30 | Falcon-H1 | arXiv 2507.22448 | hibrida paralel 0,5B–34B |
| 2025-08-21 | Dream 7B | arXiv 2508.15487 | diffusion LM dari inisialisasi AR (Qwen2.5) |
| 2025-09-11 | LLM-JEPA | arXiv 2509.14252 | objektif ruang embedding untuk LLM |
| 2025-09-16 | Granite 4.0-H (repo) | HF `ibm-granite/granite-4.0-h-small` | hibrida 9:1 Apache-2.0 |
| 2025-10-06 | TRM | arXiv 2510.04871 | recurrent depth 7M |
| 2025-10-29 | Ouro LoopLM | arXiv 2510.25741 | loop pada pretraining 7,7T token |
| 2025-10-31 | CALM | arXiv 2510.27688 | prediksi vektor kontinu |
| 2025-11-07 | Nested Learning / Hope | blog Google Research | memori kontinuum, NeurIPS 2025 |
| 2025-11-25 / 2025-12-10 | LLaDA2.0-mini/-flash (repo) / laporan | HF inclusionAI; arXiv 2512.15745 | dLLM MoE 100B dari konversi AR |
| 2025-12-16 | URM | arXiv 2512.14693 | UT + konvolusi pendek, klaim 53,8% ARC-AGI-1 |
| 2025-12-24 | Nemotron 3 (white paper) | arXiv 2512.20856 | MoE hybrid Mamba-Transformer, konteks 1M |
| 2026-03-16 | Mamba-3 | arXiv 2603.15569 | state kompleks + MIMO |
| 2026-03-16 | Attention Residuals (Kimi) | arXiv 2603.15031 | dipakai Inkling 2 Mini untuk "message" antar loop |
| 2026-04-22 | Nemotron-Labs-Diffusion-14B | HF `nvidia/…` | satu model tiga mode decoding (AR, diffusion, self-speculation) |
| 2026-06-09 / 10 | DiffusionGemma (repo / blog) | HF `google/diffusiongemma-26B-A4B-it`; blog.google | diffusion LM terbuka dari lab frontier |
| 2026-07-31 | Laporan teknis DiffusionGemma | arXiv 2608.00146 | uniform diffusion, sampler EB, ±1.500 tok/s |
| 2026-08-04 / 17 | LLaDA MoE v2 (paper / repo) | arXiv 2608.03457; HF GSAI-ML | scaling law dLLM MoE, 23,5T token |
| 2026-08-06 | RWKV7-2.9B-20260805 | HF `RWKV/…` | RWKV-7 masih dirilis; RWKV-8 belum |
| 2026-11-17 / 20 | Inkling 2 Mini (repo / pengumuman) | HF `thinkingmachines/Inkling-2-Mini`; thinkingmachines.ai | loop di model terbuka yang berjalan di laptop |
| 2026-11 (akhir) / 2026-12-01 | GLM-5.4 (pengumuman menurut liputan / repo HF) | docs.z.ai; HF `zai-org/GLM-5.4` | flagship terbuka pertama dengan Loop Transformer |
| 2026-12-18 | Nemotron-Labs-Cascade-3-30B-A3B | HF `nvidia/…` | hibrida Mamba + MoE + attention terbaru |

Model tertutup: tidak ditemukan dokumen resmi OpenAI, Anthropic, atau Google yang menyatakan arsitektur alternatif tertentu pada GPT-6.x, Claude 5.x, atau Gemini 4.x. Liputan The Decoder menulis "OpenAI has used a similar architecture since GPT-6 Astra" (loop); klaim ini **belum terverifikasi** dan tidak boleh ditulis sebagai fakta.

## 7. Spesifikasi lab interaktif

Semua lab memakai `TXT.mini` (Bahasa Mini v1) bila butuh bahasa, `Plot` untuk 2D, `V3` untuk 3D. Untuk denoiser eksak, browser butuh daftar kalimat per panjang; dua jalan (pilih salah satu, catat di `NOTICE`): (a) enumerasi di browser dengan program generatif yang sama dengan enumerator Python (depth-first atas pilihan; harus menghasilkan jumlah per panjang di tabel 7.0); (b) aset praterhitung kecil: kalimat L = 3–6 (42 + 546 + 4.116 + 9.648 = 14.352 kalimat; ±80 ribu id token uint8 + peluang float32 ≈ 140 KB sebelum gzip) dibangkitkan oleh `code/masked_diffusion_mini.py`. Vektor uji di bawah dan di sidecar `denoiser_bahasa_mini`.

**Tabel 7.0 (vektor uji enumerasi).** Jumlah kalimat dan massa per panjang (token, termasuk "." dan tanpa `</s>`): L3 42 / 0,041383 · L4 546 / 0,114616 · L5 4.116 / 0,322990 · L6 9.648 / 0,078824 · L7 27.481 / 0,240892 · L8 37.884 / 0,051000 · L9 28.312 / 0,150274 · L10 12.348 / 0,000022. Total 120.377.

### 7.1 `lab-ar-vs-diffusion-3d` — Kiri-ke-Kanan vs Menyempurnakan Sekaligus (3D, simulasi)

**Tujuan.** Melihat bahwa diffusion menukar jumlah langkah dengan paralelisme. *Yang harus disadari:* sedikit langkah = cepat tetapi kurang teliti; AR selalu butuh L langkah.

**Data.** Dihitung di browser dari distribusi eksak \(p(x\mid L)\) Bahasa Mini (bukan model terlatih). Keyakinan posisi i = \(\max_w p(x_i=w\mid\text{token terbuka})\); posisi terbuka = 1.

**Algoritma.**
```
input: L (4..6), k langkah diffusion (1..L), seed (mulberry32), urutan diffusion ('yakin' | 'acak')
AR: rev = {}; untuk j = 0..L-1: m = marg(rev); x_j ~ m[j]; rev[j] = x_j; catat tinggi[j_langkah][i] = (i<=j ? 1 : max m'[i] setelah update)
DIFF: rev = {}; jadwal = schedule(L, k)
  untuk langkah s = 0..k-1: m = marg(rev); catat tinggi[s][i] = (i in rev ? 1 : max m[i])
     pilih jadwal[s] posisi (urutan 'yakin': max m[i] terbesar, seri → indeks kecil)
     untuk tiap posisi terpilih, ambil token SALING BEBAS dari m[i]; tambahkan ke rev
     jika massa kalimat yang cocok dengan rev = 0: tandai "tidak sah" (warna merah), hentikan
  catat tinggi[k][*] = 1 bila sah
```
**Kontrol.** Slider "jumlah langkah diffusion" k (1…L, default 2); slider L (4–6, default 5); tombol seed (default 1948); pilihan urutan; tombol "putar" (animasi per langkah) dan "acak ulang".
**Visual.** Dua permukaan berdampingan (`V3.surface` atau `v.heatPlane` bertumpuk): sumbu x = posisi token (0…L−1), sumbu z = langkah (0…k untuk diffusion, 0…L untuk AR), tinggi y = keyakinan 0–1. Token yang terbuka ditempel sebagai `V3.label` di puncak kolomnya. Biru = AR, oranye = diffusion, merah = kombinasi tak sah. Teks di layar: "AR: L forward berurutan · Diffusion: k forward berurutan, masing-masing memproses L posisi".
**Vektor uji** (dihitung Python dengan denoiser eksak; toleransi 1e-4):
1. L = 5, semua tertutup → keyakinan posisi 0…4 = 0,1548; 0,1548; 0,3150; 0,1272; 1,0000.
2. L = 5, terbuka {0: hewan} → posisi 1…4 = 0,1667; 1,0000 (adalah); 0,3333 (anjing/ayam seri); 1,0000.
3. L = 5, terbuka {0: hewan, 1: budi} → posisi 2, 3, 4 = 1; 1; 1 (adalah, anjing, .).
4. Lintasan AR pada "hewan budi adalah anjing .": peluang terbuka per langkah 0,1548; 0,1667; 1; 1; 1; −Σlog = 3,657357 nat.
5. P(akhir sah), L = 5, urutan 'yakin': k = 1 → 0,040827; k = 2 → 0,540929; k = 3 → 0,883240; k = 5 → 1.
**Kasus tepi.** k = L (setara ancestral sampling, selalu sah); L = 3 (total correlation 0: k = 1 pun selalu sah, pakai sebagai "kontrol"); seri keyakinan (urut indeks); semua massa nol (berhenti, tampilkan merah).

### 7.2 `lab-denoise-teks` — Diffusion Teks dengan Denoiser Eksak (2D)

**Tujuan.** Membuktikan bahwa decoding paralel merusak koherensi walaupun denoiser sempurna. *Yang harus disadari:* masalahnya bukan denoiser, tetapi pengambilan token yang saling bebas; urutan pembukaan dan jumlah langkah menentukan kualitas.

**Data.** Kalimat Bahasa Mini (pengguna memilih atau mengambil acak dengan `TXT.mini.sample`), jadwal mask maju, denoiser eksak (marginal bersyarat), semua di browser.

**Algoritma.**
```
PROSES MAJU (panel atas): untuk t pada slider [0,1]: tiap token di-mask independen dengan peluang t
   (u_i < t dengan u_i dari RNG tetap per posisi agar animasi monoton); tampilkan E[#mask] = L·t
PROSES BALIK (panel bawah): seperti DIFF di 7.1 dengan pilihan urutan:
   'acak' | 'kiri-kanan' | 'paling yakin' | 'entropy-bound γ'
   EB: H_i = entropi marginal; urutkan naik; terima i selama (Σ H − H_i_terbesar_sejauh_ini) ≤ γ
METRIK (panel kanan, dihitung eksak, bukan Monte Carlo):
   P(sah) = rekursi p_valid (§4.3) untuk (L, k, urutan), atau versi EB; tampilkan juga TC = ΣH_i − H_gabungan
   Monte Carlo opsional: 1.000 sampel, tampilkan % sah dengan interval
```
**Kontrol.** Pilih panjang L (3–6, default 5); k (1…L, default 2); urutan (default 'paling yakin'); γ (0,01–3,0, default 0,1, hanya untuk EB); slider t proses maju (default 0,5); tombol "denoise satu langkah" dan "jalankan semua".
**Visual.** Pita token (`Plot.tokens`): abu = [MASK], hijau = terbuka dan masih konsisten, merah = membuat kalimat tak sah. Di bawah tiap posisi tertutup: bar 3 kandidat teratas dengan peluang. Grafik kecil P(sah) terhadap k untuk tiga urutan (garis), titik EB di bidang (langkah rata-rata, P(sah)).
**Vektor uji** (eksak, Python, toleransi 1e-6):

| L | k | jadwal | acak | kiri-kanan | paling yakin |
|---|---|---|---|---|---|
| 3 | 1, 2, 3 | — | 1 | 1 | 1 |
| 4 | 1 | [4] | 0,369880 | 0,369880 | 0,369880 |
| 4 | 2 | [2, 2] | 0,767884 | 0,847164 | 0,984369 |
| 4 | 3 | [2, 1, 1] | 0,854083 | 0,847164 | 1,000000 |
| 5 | 1 | [5] | 0,040827 | 0,040827 | 0,040827 |
| 5 | 2 | [3, 2] | 0,305552 | 0,119010 | 0,540929 |
| 5 | 3 | [2, 2, 1] | 0,565558 | 0,532878 | 0,883240 |
| 6 | 1 | [6] | 0,117640 | 0,117640 | 0,117640 |
| 6 | 2 | [3, 3] | 0,512795 | 0,145168 | 0,261073 |
| 6 | 3 | [2, 2, 2] | 0,732600 | 0,573101 | 0,987824 |
| semua | k = L | [1,…,1] | 1 | 1 | 1 |

Sampler EB (eksak; "langkah" = harapan jumlah forward, lintasan gagal dihitung berhenti saat gagal): L = 4: γ ∈ {0,01; 0,1; 0,5; 1,0} → P(sah) 1, langkah 2,6808; γ = 2,0 → 1, 2,3192; γ = 3,0 → 0,847164, 1,8472. L = 5: γ ∈ {0,01; 0,1} → 1, 3,7678; γ = 0,5 → 1, 3,6810; γ = 1,0 → 1, 3,4342; γ = 2,0 → 0,771437, 2,7284; γ = 3,0 → 0,540929, 1,5920. Langkah pertama EB, L = 5, γ = 0,1: entropi (nat) posisi 0…4 = 2,599; 2,792; 2,190; 2,776; 0 → diterima posisi 4 dan 2.

**Kasus tepi.** Temuan berlawanan intuisi yang **harus** ditampilkan apa adanya: pada L = 6, k = 2, urutan 'paling yakin' (0,261) lebih buruk daripada 'acak' (0,513); heuristik keyakinan bukan jaminan. L = 3: semua 1 karena token independen bersyarat panjang. Kalimat T4 (L = 9) tidak tersedia di pilihan L ≤ 6.

### 7.3 `lab-ssm-state` — State Selektif (2D, simulasi)

**Tujuan.** Merasakan bahwa state tetap = ringkasan yang memilih dan melupakan; attention menyimpan semuanya. *Yang harus disadari:* satu token dengan Δ besar bisa menghapus ingatan; memori SSM tidak tumbuh, memori attention tumbuh linear.

**Data.** Sintetis di browser: urutan 12–24 token (kata Bahasa Mini), tiap token punya Δ yang bisa diatur.
**Algoritma.**
```
a_t = exp(-Δ_t · λ);  b_t = Δ_t                       (SSM skalar per kanal, Euler untuk B)
h_t = a_t·h_{t-1} + b_t·x_t
bobot token j di h_t: w(j,t) = b_j · Π_{s=j+1..t} a_s          (nol untuk j > t)
retensi j: r(j,t) = Π_{s=j+1..t} a_s;  waktu paruh (a konstan) = ln2/(Δλ)
mode "gerbang otomatis": Δ_t = softplus(w·e(x_t) + c), e = skor kata (mis. nama = 2, kata fungsi = -3)
memori: SSM = N_state angka (konstan); attention = 2·L·n_kv·d_head·t angka (linear)
```
**Kontrol.** Slider Δ per token (0,01–5, default 0,1); slider λ (0,1–3, default 1); preset "seragam", "token-0 penting", "token-4 menimpa", "Δ besar semua"; tombol mode otomatis; slider T (12–24).
**Visual.** Heatmap \(w(j,t)\) (sumbu x = waktu t, y = token j; `Plot.matrix`); kurva retensi token terpilih vs t (garis) dengan garis horizontal 0,5; panel kanan: dua batang memori (SSM datar, attention naik) terhadap t.
**Vektor uji** (λ = 1, enam token; bobot di \(h_5\)):
1. Δ = 0,1 semua → a = 0,9048; bobot 0,0607 / 0,0670 / 0,0741 / 0,0819 / 0,0905 / 0,1000.
2. Δ = [2; 0,05 ×5] → bobot 1,5576 / 0,0409 / 0,0430 / 0,0452 / 0,0476 / 0,0500.
3. Δ = [2; 0,05; 0,05; 0,05; 3; 0,05] → bobot 0,0815 / 0,0021 / 0,0023 / 0,0024 / 2,8537 / 0,0500.
4. Δ = 1 semua → bobot 0,0067 / 0,0183 / 0,0498 / 0,1353 / 0,3679 / 1,0000.
5. Waktu paruh: a = 0,9 → 6,58; a = 0,99 → 68,97; a = 0,999 → 692,80 langkah.
6. Memori: Llama-3.1-8B KV = 131.072 byte/token (bf16) → 16 GiB pada 131.072 token; Mamba mini state 2.560 angka/layer tetap.
**Kasus tepi.** Δ → 0 (a → 1, token diabaikan: bobot b = Δ → 0); Δ sangat besar (a → 0: state = token terakhir); λ = 0 (tanpa lupa, akumulasi tak terbatas → tampilkan peringatan "tidak stabil").

### 7.4 `lab-loop-kedalaman` — Kedalaman dari Pengulangan (2D, kalkulator)

**Tujuan.** Menghitung kedalaman efektif, parameter, dan biaya. *Yang harus disadari:* parameter tetap, komputasi dan latensi serial naik linear dengan siklus; loop tidak menambah kapasitas pengetahuan.

**Data.** Preset dari config/kode/blog resmi (sidecar `loop_preset`), plus mode bebas.
**Algoritma.**
```
unik = P + R + K;  efektif = P + R·c + K;  rasio = efektif / unik
param_layer = masukan pengguna (atau dari preset); parameter_total ≈ unik·param_layer + param_embedding
FLOP_forward/token ≈ 2·(param_aktif_layer·efektif + d·V_unembedding)
KV per token (gaya Inkling, KV per pass): 2·n_kv·d_head·byte·(P_attn + R_attn·c + K_attn)
KV gaya GLM-5.4 (dokumen Z.ai; W = loop_swa_window 128 adalah inferensi): KV tanpa loop + (c−1)·R_attn·2·n_kv·d_head·byte·min(W, T)
   (turunan dari deskripsi resmi "an extra loop only costs one sliding window of KV cache"; beri label "dihitung")
bar "aktivasi bobot per token" = aktif_non_loop + aktif_loop·c
```
**Kontrol.** Input angka P, R, K (0–100), slider c (1–8), dropdown preset, input parameter per layer (opsional).
**Visual.** Menara layer (`v.tower` 2D/isometrik atau `Plot.bars`): prelude hijau, blok loop oranye dengan label "×c", coda biru; tiga angka besar (unik, efektif, rasio); grafik FLOP relatif vs c.
**Preset dan vektor uji:**

| Preset | (P, R, c, K) | unik | efektif | rasio | status verifikasi |
|---|---|---|---|---|---|
| GLM-5.4 | (26, 28, 2, 24) | 78 | 106 | 1,359 | struktur dari config resmi; semantik siklus dan KV dari dokumen Z.ai (siklus 2 melanjutkan siklus 1; KV pass 2 hanya jendela geser); pemetaan ke field config = inferensi |
| Inkling 2 Mini | (6, 12, 3, 6) | 24 | 48 | 2,000 | blog resmi + kode transformers 5.27.1 |
| Huginn-0125, r = 32 | (2, 4, 32, 2) | 8 | 132 | 16,5 | config; r bisa diubah saat inferensi (r = 4 → 20; r = 64 → 260) |
| Ouro-1.4B | (0, 24, 4, 0) | 24 | 96 | 4,0 | config |
| Ouro-2.6B | (0, 48, 4, 0) | 48 | 192 | 4,0 | config |
| TRM (bukan LLM) | 2 layer × T(n+1) = 3 × 7 | 2 | 42 per langkah supervisi | 21 | paper Tabel 1 |

Vektor uji aktivasi Inkling: aktif 3,4B dengan loop dihitung sekali; 5,4B bila dihitung per pass → aktif per pass di 12 layer loop = (5,4 − 3,4)/(3 − 1) = 1,0B (turunan, beri label "dihitung dari angka resmi").
**Kasus tepi.** c = 1 (efektif = unik); R = 0 (tanpa loop); P = K = 0 (seluruh stack di-loop seperti Ouro); input negatif ditolak.

### 7.5 `lab-peta-status` — Riset atau Sudah Dikirim? (2D, aset nyata)

**Tujuan.** Menilai status tiap keluarga dengan bukti bertanggal. *Yang harus disadari:* "dikirim" hampir selalu berarti hibrida atau eksperimental; ketiadaan di flagship tidak berarti gagal.
**Data.** Aset `tabel-alternatif` = sidecar `tabel_status` (setiap baris: keluarga, sumbu, gagasan satu kalimat, paper kunci + arXiv + tanggal, status, bukti, URL primer, tanggal cek).
**Algoritma.** Filter (sumbu, status, rentang tahun, teks bebas) → render tabel; klik baris → panel bukti dengan tautan keluar; ringkasan hitungan per status.
**Kontrol.** Dropdown sumbu (6 + "semua"), chip status (`riset`, `bobot-terbuka-riset`, `dikirim-hibrida`, `dikirim-api`, `dikirim-bobot-terbuka`, `eksperimental`, `tidak-diketahui`), pencarian teks.
**Visual.** Tabel + strip linimasa (tahun paper kunci → tahun status) per baris; warna per status; badge "dinyatakan resmi" / "klaim penulis" / "spekulasi".
**Vektor uji** (dihitung dari sidecar `tabel_status`, 24 Des 2026): total 16 baris; per status: `bobot-terbuka-riset` 5, `dikirim-bobot-terbuka` 3, `riset` 3, `dikirim-hibrida` 2 (SSM hibrida, linear attention berdelta), `dikirim-api` 1, `eksperimental` 1, `tidak-diketahui` 1; filter sumbu "arah generasi" → 4 baris; sumbu "memori" → 1 baris; pencarian teks "loop" pada kolom keluarga/gagasan/bukti → 2 baris (`recurrent-depth-mungil`, `loop-transformer-besar`). Builder wajib menghitung ulang dari sidecar final bila baris berubah.
**Kasus tepi.** URL tanpa koneksi internet (halaman `file://`): tampilkan URL sebagai teks yang bisa disalin; baris "model tertutup" berstatus `tidak-diketahui`, tanpa tautan arsitektur.

## 8. Spesifikasi gambar, diagram & storyboard video

Semua gambar digambar ulang sebagai SVG sendiri; tidak ada gambar paper yang disalin.

**G1 Peta enam sumbu perubahan.** Diagram radial: lingkaran pusat "Transformer autoregresif (2017–2026)" dengan enam jari-jari berlabel: *mixer urutan*, *arah generasi*, *kedalaman*, *memori*, *satuan masukan*, *objektif*. Di tiap jari-jari, 1–3 kotak keluarga: mixer → "SSM (Mamba 1–3)", "RWKV · xLSTM", "linear attention (M18)"; arah → "masked/uniform diffusion"; kedalaman → "recurrent depth", "Loop Transformer"; memori → "Titans · TTT · Hope"; satuan → "BLT · H-Net"; objektif → "JEPA · LCM · CALM". Warna kotak = status (hijau "dikirim, hibrida/eksperimental", kuning "bobot riset", abu "riset"), sama dengan legenda G5. Catatan kecil di pusat: "Model yang dikirim 2026 menggeser 1–2 sumbu dan tetap memuat attention". Sumber: tabel §2.1; tanggal 24 Des 2026.

**G2 Rekurensi state-space vs attention.** Dua panel. Kiri (SSM): rantai kotak \(h_{t-1}\to h_t\to h_{t+1}\); di tiap panah, gerbang "× \(e^{\Delta_tA}\)" (lupa) dan masukan "+ \(\Delta_tB_tx_t\)" (tulis); keluaran \(y_t=C_th_t\). Di bawahnya batang "memori = N_state" berukuran sama untuk t = 16 dan t = 64 dengan angka nyata **5.122 elemen** (Mamba mini). Kanan (attention): tumpukan K,V yang memanjang; panah query ke semua posisi; batang memori **2.048 → 8.192 elemen** (Llama mini). Kotak bawah: "Δ besar = tulis kuat + hapus lama; Δ kecil = lewati". Diadaptasi gagasannya dari Gu & Dao (2023) Gambar 1 (digambar ulang, tidak disalin).

**G3 Proses maju dan balik diffusion teks.** Baris atas (maju): kalimat "hewan budi adalah anjing ." pada t = 0; 0,25; 0,5; 0,75; 1, dengan token yang ter-mask (kotak abu "[M]") memakai u_i tetap sehingga mask hanya bertambah; label "tiap token di-mask independen, P(mask) = t". Baris bawah (balik, k = 3, urutan 'paling yakin', jadwal [2, 2, 1]): kanvas penuh [M] → buka "." dan "di/adalah"… dengan bar marginal kecil di bawah tiap [M] (angka dari §7.1 vektor uji 1–3). Panel samping: rumus objektif berbobot \(1/t\) dan "NFE = k (AR: L)". Sumber: LLaDA Pers. 3; angka dihitung R21.

**G4 Blok loop dan kedalaman efektif.** Menara vertikal: prelude (hijau, P layer) → blok loop (oranye, R layer, label "× c") → coda (biru, K layer). Dua contoh berdampingan dengan angka resmi: GLM-5.4 26 / 28 × 2 / 24 → "78 layer unik, 106 aplikasi layer" dan Inkling 2 Mini 6 / 12 × 3 / 6 → "24 unik, 48 aplikasi". Untuk Inkling, gambar tiga lajur pass: tiap pass menerima panah dari keluaran prelude; pass 2 dan 3 menerima panah putus-putus "message" dari pass sebelumnya melalui gerbang; tulis "KV cache per pass". Rumus besar di bawah: \(D_{eff}=P+R\cdot c+K\); "parameter ∝ P + R + K; FLOP/token ∝ D_eff". Untuk GLM-5.4, gambar siklus 2 melanjutkan keluaran siklus 1 lewat gerbang per iterasi (dokumen Z.ai, "Gated Progressive Updates"; berbeda dari Inkling yang mulai ulang dari prelude) dan tulis "KV pass 2 = KV jarang pass 1 + jendela geser"; catatan kecil: "pemetaan ke field config = inferensi". Diadaptasi dari diagram blog Thinking Machines (20 Nov 2026), digambar ulang.

**G5 Tabel status bertanggal.** Render statis dari sidecar `tabel_status` (16 baris): kolom keluarga, sumbu, tahun paper kunci, status (badge berwarna), bukti singkat, tanggal cek "24 Des 2026". Legenda status tujuh nilai. Footer: "Model tertutup: arsitektur tidak dipublikasikan; klaim media tidak dihitung sebagai bukti."

**Storyboard video.** Spesifikasi tidak memuat kandidat video buatan sendiri (`videos: []`), jadi tidak ada storyboard yang wajib. Video eksternal terverifikasi ada di §12.

## 9. Kesalahan umum, miskonsepsi & tips debugging

**Empat miskonsepsi wajib (dengan jawaban berbukti).**
1. *"Arsitektur baru X sudah menggantikan Transformer."* Semua model alternatif yang dikirim per 24 Des 2026 memuat attention: Granite 4.0-H (4 dari 40 layer attention), Nemotron-Labs-Cascade-3 (6 dari 52), DiffusionGemma (Transformer Gemma 4 dengan attention dua arah), Inkling 2 Mini dan GLM-5.4 (Transformer yang di-loop). Hibrida, bukan pengganti.
2. *"Diffusion LM selalu lebih cepat."* Jumlah forward berurutan turun dari N ke k, tetapi FLOP token naik k kali; dengan k = N tidak ada untung. Benchmark utama LLaDA memakai satu token per langkah. Google menyebut DiffusionGemma cocok untuk konkurensi rendah. Lab `lab-denoise-teks` menunjukkan k kecil merusak koherensi bahkan dengan denoiser sempurna.
3. *"State berukuran tetap berarti mengingat tanpa batas."* Retensi meluruh eksponensial (waktu paruh \(\ln2/\Delta\lambda\)); bukti teoretis dan empiris Jelassi dkk. dan Waleffe dkk.; TTT: Mamba berhenti membaik setelah 16k konteks.
4. *"Kalau belum dipakai flagship, berarti idenya gagal."* Mamba hidup di hibrida dan di linear attention berdelta; loop butuh sekitar 8 tahun dari Universal Transformer (2018) ke GLM-5.4 dan Inkling 2 Mini (2026).

**Miskonsepsi tambahan.**
- *"Diffusion LM = BERT."* BERT memakai rasio mask tetap dan tidak punya bobot 1/t, jadi bukan model generatif berbasis likelihood (LLaDA §2).
- *"Diffusion LM selalu masked."* DiffusionGemma memakai uniform diffusion dan bisa mengoreksi token yang sudah diterima.
- *"Loop menambah pengetahuan."* Thinking Machines: benchmark pengetahuan tidak naik dengan pass tambahan.
- *"HRM membuktikan model mungil mengalahkan LLM dalam penalaran umum."* HRM dan TRM dilatih per tugas teka-teki; HRM transduktif terhadap `puzzle_id`; skor ARC-AGI-2 terverifikasi 2%.
- *"Titans = RAG."* RAG mengambil dokumen eksternal ke konteks; Titans menulis ke bobot memori internal lewat gradien saat inferensi.
- *"BLT adalah tokenizer baru."* BLT menghapus tokenizer; patch ditentukan model entropi dan dilatih bersama model.
- *"`DiffLlama` di transformers adalah diffusion LM."* Itu differential attention.

**Tips debugging (untuk kode pendamping dan lab).**
- **Cek denoiser eksak:** jumlah marginal tiap posisi = 1; NELBO eksak harus sama dengan \(-\log p(x\mid L)\) sampai 1e-9 (vektor §2.4.2). Bila tidak sama, kemungkinan kondisi panjang L lupa diterapkan.
- **Kondisikan pada panjang.** Kanvas berpanjang tetap; distribusi yang dipakai \(p(x\mid L)\), bukan \(p(x)\). Tanpa ini, marginal posisi terakhir tidak selalu ".".
- **Seri dan determinisme.** Urutan 'paling yakin' harus memecah seri dengan indeks terkecil (dipakai di semua vektor uji). RNG mulberry32 bersama untuk paritas JS–Python.
- **Entropi dengan p = 0.** Lewati suku p = 0 (\(0\log0=0\)).
- **Gerbang SSM.** Hitung \(\prod a_s\) dalam log (\(\sum\log a_s=-\lambda\sum\Delta_s\)) agar tidak underflow untuk T panjang.
- **transformers 5.27.1:** peringatan `past_key_values/cache_params are deprecated` normal; jalur PyTorch Mamba lambat tanpa `mamba_ssm` (tidak ada wheel Windows CPU yang diperlukan untuk lab); xLSTM mini butuh `qk_dim_factor=1.0`; `glm_loop`, `rwkv7`, `llada` tidak tersedia (jangan memanggil `trust_remote_code` di kode kursus; kursus bekerja offline dan kode remote harus dibaca dulu).
- **Angka vendor.** Selalu tulis hardware, presisi, batch, dan langkah di samping token/detik.

## 10. Bank soal kuis

1. Sebuah SSM skalar memakai gerbang konstan a = 0,99. Setelah berapa langkah kontribusi sebuah token tinggal separuh?
   - A. 6,6 · B. 69,0 · C. 99,0 · D. 693
   - **Jawaban: 1 (B).** \(n=\ln0{,}5/\ln0{,}99\approx68{,}97\).
2. Model Mamba mini dan Llama mini dijalankan pada T = 16 lalu T = 64. Pernyataan yang sesuai pengukuran?
   - A. Keduanya tumbuh 4× · B. Mamba tetap, Llama tumbuh 4× · C. Mamba tumbuh, Llama tetap · D. Keduanya tetap
   - **Jawaban: 1 (B).** Mamba 5.122 elemen di kedua panjang; Llama 2.048 → 8.192.
3. Dalam masked diffusion dengan jadwal linear, kalimat 256 token pada t = 0,25 memiliki rata-rata berapa token ter-mask?
   - A. 25,6 · B. 64 · C. 128 · D. 192
   - **Jawaban: 1 (B).** Tiap token di-mask independen dengan peluang t: 256 × 0,25 = 64.
4. Mengapa objektif LLaDA memberi bobot \(1/t\) pada loss token ter-mask?
   - A. Supaya loss pada t kecil tidak hilang dan objektif menjadi batas atas NLL · B. Supaya training lebih cepat · C. Supaya model tidak overfit · D. Karena BERT memakainya
   - **Jawaban: 0 (A).** Bobot 1/t membuat \(\mathcal L\) menjadi batas atas −log p (setara rata-rata loss AR atas semua urutan); BERT tidak memakainya.
5. Blok 256 token didenoise dalam k = 16 langkah. Dibanding AR dengan KV cache, berapa forward berurutan dan token-pass diffusion?
   - A. 16 dan 256 · B. 256 dan 4.096 · C. 16 dan 4.096 · D. 1 dan 256
   - **Jawaban: 2 (C).** 16 forward, masing-masing memproses 256 posisi = 4.096 token-pass (AR: 256 dan 256).
6. Dengan denoiser eksak Bahasa Mini (L = 5), membuka kelima token dalam satu langkah menghasilkan kalimat sah dengan peluang 4,08%. Penyebab utamanya?
   - A. Denoiser kurang akurat · B. Token diambil saling bebas dari marginal, padahal saling bergantung · C. Jadwal mask salah · D. Kosakata terlalu besar
   - **Jawaban: 1 (B).** Denoiser eksak; kerusakan berasal dari asumsi independensi bersyarat (total correlation 4,43 nat).
7. Untuk L = 3, P(sah) = 1 untuk k berapa pun. Mengapa?
   - A. Kalimatnya pendek · B. Total correlation = 0: token independen bersyarat panjang, distribusi terfaktorisasi · C. Hanya ada satu kalimat · D. Titik selalu di akhir
   - **Jawaban: 1 (B).** Ada 42 kalimat; ΣH marginal = H gabungan = 3,7002 nat.
8. GLM-5.4 punya prelude 26, loop 28 layer × 2 siklus, coda 24. Berapa kedalaman efektif dan layer unik?
   - A. 78 dan 78 · B. 106 dan 78 · C. 134 dan 106 · D. 106 dan 106
   - **Jawaban: 1 (B).** 26 + 56 + 24 = 106; unik 26 + 28 + 24 = 78.
9. Inkling 2 Mini: 3,4B parameter aktif bila loop dihitung sekali dan 5,4B bila dihitung per pass (3 pass). Berapa parameter aktif per pass di blok loop?
   - A. 0,67B · B. 1,0B · C. 1,8B · D. 2,0B
   - **Jawaban: 1 (B).** (5,4 − 3,4) / (3 − 1) = 1,0B.
10. Temuan utama ARC Prize tentang HRM?
   - A. Arsitektur hierarkis adalah sumber utama skor · B. Loop penyempurnaan luar dan augmentasi adalah pendorong; arsitektur hierarkis berdampak minimal dibanding Transformer seukuran · C. HRM mencapai 40% ARC-AGI-2 · D. HRM tidak membutuhkan data latih
   - **Jawaban: 1 (B).** Skor terverifikasi 32% ARC-AGI-1 dan 2% ARC-AGI-2.
11. Bedanya memori Titans dengan KV cache?
   - A. Titans menyimpan semua token apa adanya · B. Titans menulis ringkasan ke bobot memori lewat gradien "surprise" saat inferensi, ukuran tetap · C. Titans hanya dipakai saat training · D. Tidak ada beda
   - **Jawaban: 1 (B).** \(\mathcal M_t=(1-\alpha_t)\mathcal M_{t-1}+S_t\), \(S_t=\eta_tS_{t-1}-\theta_t\nabla\ell\).
12. Sampler entropy-bound dengan γ = 0,1 melihat entropi posisi 0…4 = 2,599; 2,792; 2,190; 2,776; 0 nat. Posisi mana yang diterima pada langkah pertama?
   - A. Hanya posisi 4 · B. Posisi 4 dan 2 · C. Posisi 4, 2, dan 0 · D. Semua
   - **Jawaban: 1 (B).** Urut naik: 0 (pos 4), 2,190 (pos 2): ΣH − maxH = 0 ≤ 0,1; menambah 2,599 memberi 2,190 > 0,1.
13. Klaim "OpenAI memakai Loop Transformer sejak GPT-6 Astra" sebaiknya diberi label apa di kursus ini?
   - A. Dinyatakan resmi · B. Diukur pihak ketiga · C. Klaim media, belum terverifikasi · D. Fakta umum
   - **Jawaban: 2 (C).** Hanya ditemukan di liputan sekunder; tidak ada dokumen resmi.

## 11. Latihan & rancangan kode pendamping

**Latihan 1 (hitung tangan → kode).** Untuk L = 4, hitung P(sah) bila semua token dibuka dalam satu langkah dengan rumus \(\sum_{s\in S_4}\prod_im_i(s_i)\), lalu cocokkan dengan 0,369880. Tanyakan: mengapa urutan 'paling yakin' dengan k = 3 mencapai 1,0?

**Latihan 2 (implementasi).** Tulis sampler entropy-bound untuk denoiser eksak dan reproduksi tabel γ di §7.2. Lalu buat varian "ambang keyakinan" gaya Fast-dLLM (buka semua posisi dengan max peluang ≥ τ, minimal satu) dan bandingkan kurva P(sah) vs langkah.

**Latihan 3 (bedah config).** Dari `config.json` GLM-5.4 dan dokumentasi Inkling 2 Mini, hitung kedalaman efektif, rasio FLOP terhadap model tanpa loop, dan tulis daftar hal yang *tidak* bisa dipastikan dari config saja.

**Rancangan berkas `code/` (milik M21).**

| Berkas | Tujuan | Antarmuka | Tingkat verifikasi | Keluaran yang diharapkan |
|---|---|---|---|---|
| `code/masked_diffusion_mini.py` | jadwal mask + denoiser eksak Bahasa Mini; P(sah) eksak; sampler EB; cek NELBO | `Canvas(L)` dengan `marg(rev)`; `schedule(n, k)`; `forward_mask(tokens, t, rng)`; `denoise(L, k, order, rng)`; `p_valid(L, k, order)`; `eb_exact(L, gamma)`; `nelbo_exact(kalimat)`; CLI `--L 5 --k 2 --order yakin`, opsi `--ekspor-aset` (kalimat L = 3–6 untuk lab) | `[dijalankan]` | tabel §7.2 persis; NELBO = −log p (§2.4.2); runtime < 20 detik untuk L ≤ 5 |
| `code/ssm_rekurensi.py` | rekurensi SSM selektif skalar/diagonal di numpy; bobot token dan retensi; scan paralel (prefix product) = loop berurutan; memori SSM vs KV | `selective_scan(x, delta, A, B, C)`, `bobot_token(deltas, lam)`, `waktu_paruh(a)`, `scan_paralel(a, b)` (asosiatif: \((a_1,b_1)\circ(a_2,b_2)=(a_1a_2,\,a_2b_1+b_2)\)) | `[dijalankan]` | vektor §7.3; galat scan paralel vs berurutan < 1e-12 |
| `code/introspeksi_alternatif.py` | model mini acak dari kelas arsitektur alternatif di transformers 5.27.1; hitung parameter dan ukuran cache vs T; cetak daftar `model_type` alternatif | fungsi `buat_mini(nama)`, `ukuran_cache(model, T)`; daftar model: Llama, Mamba, Mamba2, RWKV, xLSTM (`qk_dim_factor=1.0`), Jamba | `[introspeksi]` untuk daftar kelas; bagian forward bobot acak boleh diberi label `[dijalankan]` (bukan training) | tabel §3.2 persis (seed 0) |

**Berkas `project/`.** Modul ini tidak memiliki berkas `project/` (`project: []` di spesifikasi); `llm_mini` tidak diubah. Kode pendamping memakai `llm_mini.bahasa_mini` (milik orchestrator, Fase 0B) bila sudah ada, atau enumerator acuan R03 sebagai cadangan.

## 12. Video YouTube terverifikasi

Semua lolos `node tools/yt-verify.mjs` pada 24 Des 2026 (`ok: true`, playable, `embeddable: true`). Transkrip tidak tersedia lewat alat (YouTube meminta PO token), jadi bukti = judul, deskripsi, dan chapter.

| ID | Judul persis | Kanal | Durasi | Tanggal | Bahasa | Bagian | Alasan cocok | Bukti |
|---|---|---|---|---|---|---|---|---|
| `8Q_tqwpTpVU` | Mamba and S4 Explained: Architecture, Parallel Scan, Kernel Fusion, Recurrent, Convolution, Math | Umar Jamil | 1:14:29 | 2024-01-06 | Inggris | `s-ssm` | penurunan diskretisasi, rekurensi vs konvolusi, selective scan; kandidat dari spesifikasi | chapter "13:53 Discretization", "23:08 Recurrent computation", "46:56 Selective Scan algorithm", "54:24 Parallel Scan" |
| `9dSkvxS2EB0` | Mamba: Linear-Time Sequence Modeling with Selective State Spaces (Paper Explained) | Yannic Kilcher | 40:40 | 2023-12-24 | Inggris | `s-ssm` | versi lebih pendek, fokus paper dan arsitektur | chapter "12:30 Selective State Space Models", "17:55 The Mamba architecture", "34:05 … parallel scans" |
| `WjAUX23vgfg` | Simple Diffusion Language Models | Sasha Rush | 15:07 | 2024-07-03 | Inggris | `s-diffusion-lm` | tutorial singkat masked diffusion (MDLM) dari salah satu penulis; ditautkan dari halaman proyek MDLM | deskripsi: "Short tutorial on text diffusion. Simple and Effective Masked Diffusion Language Models – arxiv 2406.07524" |
| `loaTGpqfctI` | Byte Latent Transformer: Patches Scale Better Than Tokens (Paper Explained) | Yannic Kilcher | 36:14 | 2024-12-24 | Inggris | `s-byte-jepa` | membedah patch dinamis BLT vs tokenisasi | deskripsi: "operates on dynamically sized 'patches' instead of tokens … tradeoff between model size and FLOPs" |
| `DvZ8jZ-laj4` | Reasoning without Language - Deep Dive into 27 mil parameter Hierarchical Reasoning Model | John Tan Chong Min | 1:38:41 | 2025-08-04 | Inggris | `s-loop` | HRM rinci, termasuk keraguan soal augmentasi data (cocok untuk panel klaim–kritik) | chapter "3:38 Impressive results on ARC-AGI, Sudoku and Maze", "38:20 Performance for HRM could be due to data augmentation" |

Video tidak ditemukan/diverifikasi untuk: RWKV/xLSTM, Titans, loop di model besar (Inkling 2 Mini, GLM-5.4), DiffusionGemma. Untuk topik itu andalkan blog resmi dan paper.

## 13. Referensi

Penanda: **[dicek]** = dibuka di sesi ini (isi HTML, abstrak lewat API arXiv, config/API Hugging Face, halaman resmi, atau kode sumber terpasang); tanpa penanda = hanya dikutip dari sumber lain. Tanggal arXiv = versi pertama.

**SSM dan RNN baru**
- Gu, A., Goel, K., Ré, C. (2021). Efficiently Modeling Long Sequences with Structured State Spaces (S4). ICLR 2022. https://arxiv.org/abs/2111.00396 [dicek]
- Gu, A., Dao, T. (2023). Mamba: Linear-Time Sequence Modeling with Selective State Spaces. https://arxiv.org/abs/2312.00752 [dicek]
- Dao, T., Gu, A. (2024). Transformers are SSMs: Generalized Models and Efficient Algorithms Through Structured State Space Duality (Mamba-2). https://arxiv.org/abs/2405.21060 [dicek]
- Lahoti, A. dkk. (2026). Mamba-3: Improved Sequence Modeling using State Space Principles. ICLR 2026. https://arxiv.org/abs/2603.15569 [dicek]
- Waleffe, R. dkk. (2024). An Empirical Study of Mamba-based Language Models. https://arxiv.org/abs/2406.07887 [dicek]
- Jelassi, S. dkk. (2024). Repeat After Me: Transformers are Better than State Space Models at Copying. https://arxiv.org/abs/2402.01032 [dicek]
- Lieber, O. dkk. (2024). Jamba: A Hybrid Transformer-Mamba Language Model. https://arxiv.org/abs/2403.19887 [dicek]
- NVIDIA (2025). Nemotron-H. https://arxiv.org/abs/2504.03624 [dicek]; NVIDIA (2025). NVIDIA Nemotron 3: Efficient and Open Intelligence. https://arxiv.org/abs/2512.20856 [dicek]
- Zuo, J. dkk. (2025). Falcon-H1. https://arxiv.org/abs/2507.22448 [dicek]
- Peng, B. dkk. (2023). RWKV: Reinventing RNNs for the Transformer Era. https://arxiv.org/abs/2305.13048 [dicek]; (2024) Eagle and Finch. https://arxiv.org/abs/2404.05892 [dicek]; (2025) RWKV-7 "Goose". https://arxiv.org/abs/2503.14456 [dicek]
- Beck, M. dkk. (2024). xLSTM: Extended Long Short-Term Memory. NeurIPS 2024. https://arxiv.org/abs/2405.04517 [dicek]; (2025) xLSTM 7B. https://arxiv.org/abs/2503.13427 [dicek]
- Config resmi: https://huggingface.co/ibm-granite/granite-4.0-h-small [dicek] · https://huggingface.co/nvidia/Nemotron-Labs-Cascade-3-30B-A3B [dicek] · https://huggingface.co/RWKV/RWKV7-2.9B-20260805 [dicek]

**Diffusion LM**
- Austin, J. dkk. (2021). Structured Denoising Diffusion Models in Discrete State-Spaces (D3PM). NeurIPS 2021. https://arxiv.org/abs/2107.03006 [dicek]
- Lou, A., Meng, C., Ermon, S. (2023). Discrete Diffusion Modeling by Estimating the Ratios of the Data Distribution (SEDD). https://arxiv.org/abs/2310.16834 [dicek]
- Sahoo, S. S. dkk. (2024). Simple and Effective Masked Diffusion Language Models (MDLM). https://arxiv.org/abs/2406.07524 [dicek]
- Shi, J. dkk. (2024). Simplified and Generalized Masked Diffusion for Discrete Data. https://arxiv.org/abs/2406.04329 [dicek]
- Ou, J. dkk. (2024). Your Absorbing Discrete Diffusion Secretly Models the Conditional Distributions of Clean Data. https://arxiv.org/abs/2406.03736 [dicek]
- Nie, S. dkk. (2025). Large Language Diffusion Models (LLaDA). https://arxiv.org/abs/2502.09992 [dicek, isi HTML]
- Arriola, M. dkk. (2025). Block Diffusion. ICLR 2025. https://arxiv.org/abs/2503.09573 [dicek]
- Inception Labs (2025). Mercury: Ultra-Fast Language Models Based on Diffusion. https://arxiv.org/abs/2506.17298 [dicek]
- Ye, J. dkk. (2025). Dream 7B. https://arxiv.org/abs/2508.15487 [dicek]
- Wu, C. dkk. (2025). Fast-dLLM. https://arxiv.org/abs/2505.22618 [dicek]
- Ben-Hamu, H. dkk. (2025). Accelerated Sampling from Masked Diffusion Models via Entropy Bounded Unmasking. https://arxiv.org/abs/2505.24857 [dicek]
- Bie, T. dkk. (2025). LLaDA2.0. https://arxiv.org/abs/2512.15745 [dicek]; Zhu, F. dkk. (2026). LLaDA MoE v2. https://arxiv.org/abs/2608.03457 [dicek]
- DiffusionGemma Team (2026). DiffusionGemma Technical Report. https://arxiv.org/abs/2608.00146 [dicek, isi HTML]; model card https://gemma.ai/models/diffusiongemma/model-card/ [dicek]; repo https://huggingface.co/google/diffusiongemma-26B-A4B-it [dicek]
- Li, T. dkk. (2025). A Survey on Diffusion Language Models. https://arxiv.org/abs/2508.10875 [dicek]
- Song, Y. dkk. (2025). Seed Diffusion. https://arxiv.org/abs/2508.02193 [dicek]
- Repo: https://huggingface.co/GSAI-ML/LLaDA-8B-Base [dicek] · https://huggingface.co/nvidia/Nemotron-Labs-Diffusion-14B [dicek]

**Loop dan recurrent depth**
- Dehghani, M. dkk. (2018). Universal Transformers. https://arxiv.org/abs/1807.03819 [dicek]
- Geiping, J. dkk. (2025). Scaling up Test-Time Compute with Latent Reasoning: A Recurrent Depth Approach. https://arxiv.org/abs/2502.05171 [dicek]; config https://huggingface.co/tomg-group-umd/huginn-0125 [dicek]
- Saunshi, N. dkk. (2025). Reasoning with Latent Thoughts: On the Power of Looped Transformers. https://arxiv.org/abs/2502.17416 [dicek]
- Zhu, R.-J. dkk. (2025). Scaling Latent Reasoning via Looped Language Models (Ouro). https://arxiv.org/abs/2510.25741 [dicek]
- Bae, S. dkk. (2025). Mixture-of-Recursions. https://arxiv.org/abs/2507.10524 [dicek]
- Wang, G. dkk. (2025). Hierarchical Reasoning Model. https://arxiv.org/abs/2506.21734 [dicek]; ARC Prize Team (15 Agu 2025). The Hidden Drivers of HRM's Performance on ARC-AGI. https://arcprize.org/blog/hrm-analysis [dicek]
- Jolicoeur-Martineau, A. (2025). Less is More: Recursive Reasoning with Tiny Networks (TRM). https://arxiv.org/abs/2510.04871 [dicek, isi HTML]
- Gao, Z. dkk. (2025). Universal Reasoning Model. https://arxiv.org/abs/2512.14693 [dicek]
- Ge, R. dkk. (2025) https://arxiv.org/abs/2510.00355 [dicek] (komentar arXiv v2: "Found errors in some results of v1. Removed them and changed conclusions"; kutip versi terbaru saja); Roye-Azar, A. dkk. (2025) https://arxiv.org/abs/2512.11847 [dicek]; McGovern, R. K. (2025) https://arxiv.org/abs/2511.02886 [dicek] (judul dan tanggal saja)
- Thinking Machines Lab (20 Nov 2026). Introducing Inkling 2 Mini. https://thinkingmachines.ai/news/inkling-2-mini/ [dicek]; repo https://huggingface.co/thinkingmachines/Inkling-2-Mini [dicek]
- Z.ai. GLM-5.4 (dokumentasi). https://docs.z.ai/guides/llm/glm-5.4 [dicek]; config https://huggingface.co/zai-org/GLM-5.4 [dicek]
- Kimi Team (2026). Attention Residuals. https://arxiv.org/abs/2603.15031 [dicek]
- Gould, D. dkk. (2026). Think Fast: Estimating No-CoT Task-Completion Time Horizons of Frontier AI Models. https://arxiv.org/abs/2606.07157 [dicek]
- Hao, S. dkk. (2024). Coconut. https://arxiv.org/abs/2412.06769 [dicek] (rincian di M25)

**Memori saat inferensi**
- Sun, Y. dkk. (2024). Learning to (Learn at Test Time): RNNs with Expressive Hidden States. https://arxiv.org/abs/2407.04620 [dicek]
- Behrouz, A., Zhong, P., Mirrokni, V. (2024). Titans: Learning to Memorize at Test Time. https://arxiv.org/abs/2501.00663 [dicek, isi HTML]
- Behrouz, A. dkk. (2025). It's All Connected (Miras). https://arxiv.org/abs/2504.13173 [dicek]; ATLAS. https://arxiv.org/abs/2505.23735 [dicek]
- Google Research (7 Nov 2025). Introducing Nested Learning. https://research.google/blog/introducing-nested-learning-a-new-ml-paradigm-for-continual-learning (hanya ringkasan hasil pencarian)

**Byte dan ruang embedding**
- Pagnoni, A. dkk. (2024). Byte Latent Transformer: Patches Scale Better Than Tokens. https://arxiv.org/abs/2412.09871 [dicek, isi HTML]
- Hwang, S., Wang, B., Gu, A. (2025). Dynamic Chunking for End-to-End Hierarchical Sequence Modeling (H-Net). https://arxiv.org/abs/2507.07955 [dicek]
- Xue, L. dkk. (2021). ByT5. https://arxiv.org/abs/2105.13626 [dicek]; Yu, L. dkk. (2023). MEGABYTE. https://arxiv.org/abs/2305.07185 [dicek]
- Assran, M. dkk. (2023). I-JEPA. https://arxiv.org/abs/2301.08243 [dicek]; (2025) V-JEPA 2. https://arxiv.org/abs/2506.09985 [dicek]
- Huang, H., LeCun, Y., Balestriero, R. (2025). LLM-JEPA. https://arxiv.org/abs/2509.14252 [dicek]; Chen, D. dkk. (2025). VL-JEPA. https://arxiv.org/abs/2512.10942 [dicek]
- LCM team (2024). Large Concept Models. https://arxiv.org/abs/2412.08821 [dicek]; Shao, C. dkk. (2025). CALM. https://arxiv.org/abs/2510.27688 [dicek]

**Kode sumber terpasang (transformers 5.27.1)** [dicek]: `models/mamba/modeling_mamba.py`, `models/inkling2_loop/{configuration,modeling}_inkling2_loop.py`, `models/diffusion_gemma/generation_diffusion_gemma.py`, `models/blt/configuration_blt.py`, `models/nemotron_h/configuration_nemotron_h.py`, `models/glm5_next/configuration_glm5_next.py`.

**Cara membaca 4 paper terpenting.**
- *Mamba (2312.00752).* Baca §3.1–3.3 (motivasi selektivitas lewat tugas *selective copying* dan *induction heads*), lalu Algoritma 2 (S6) dengan pensil: tulis shape setiap tensor (B, L, D, N). Lewati rincian kernel GPU (§3.3.2) pada bacaan pertama; kembali ke Gambar 3 untuk arsitektur blok. Bandingkan dengan tabel §3.1 catatan ini.
- *LLaDA (2502.09992).* Baca §2.1 (Pers. 3 dan klaim batas atas), §2.4 (sampling dan remasking), lalu Lampiran B.4–B.6 untuk pengaturan langkah dan ablation; di sinilah terlihat bahwa benchmark utama memakai satu token per langkah. Tabel 1 dibaca dengan kolom "training tokens" di kepala.
- *DiffusionGemma Technical Report (2608.00146).* Bandingkan §2 (uniform vs masked) dan bagian sampler entropy-bound dengan kode `generation_diffusion_gemma.py`; lalu baca evaluasi dengan pertanyaan "berapa token per forward pass, di hardware apa".
- *ARC Prize: The Hidden Drivers of HRM's Performance* bersama paper HRM. Baca paper HRM dulu untuk klaimnya, lalu analisis ARC Prize untuk ablation (hierarki vs Transformer, loop luar, augmentasi, `puzzle_id`). Latihan baca kritis terbaik di modul ini.

## 14. Glosarium modul

**Istilah milik M21 (`meta.terms`).**
- **State-space model**: model urutan dengan state tersembunyi berukuran tetap yang diperbarui per langkah, \(h_t=\bar Ah_{t-1}+\bar Bx_t\), \(y_t=Ch_t\); diturunkan dari sistem linear kontinu lewat diskretisasi.
- **Mamba**: SSM selektif (Gu & Dao, 2023) yang membuat Δ, B, C bergantung masukan dan dihitung dengan parallel scan sadar memori; penerus Mamba-2 (2024) dan Mamba-3 (2026).
- **RWKV**: keluarga RNN yang dilatih paralel seperti Transformer dan dijalankan rekuren saat inferensi; RWKV-7 "Goose" memakai generalized delta rule.
- **xLSTM**: perluasan LSTM dengan gerbang eksponensial (sLSTM) dan memori matriks yang bisa diparalelkan (mLSTM); skala terbesar terbuka 7B.
- **Diffusion language model**: model bahasa yang menghasilkan teks dengan menyempurnakan banyak posisi secara berulang dari kanvas tertutup atau acak, bukan kiri-ke-kanan.
- **Masked diffusion**: diffusion diskret dengan keadaan menyerap [MASK]; proses maju me-mask tiap token independen dengan peluang naik terhadap t; objektif = cross-entropy berbobot (1/t untuk jadwal linear) pada token ter-mask.
- **Generasi non-autoregresif**: menghasilkan beberapa token dalam satu langkah tanpa faktorisasi kiri-ke-kanan; rawan inkoherensi karena token diambil saling bebas.
- **Loop Transformer**: Transformer yang menjalankan blok layer yang sama beberapa kali per token (prelude → loop × c → coda), contoh GLM-5.4 dan Inkling 2 Mini.
- **Recurrent depth**: menambah kedalaman efektif dengan mengulang blok rekuren yang bobotnya sama, jumlah ulangannya bisa diatur saat inferensi (Huginn, Ouro, HRM/TRM).
- **Memori saat inferensi**: modul yang bobotnya diperbarui selama inferensi (mis. dengan gradien "surprise") untuk menyimpan ringkasan konteks; berbeda dari KV cache dan fine-tuning.
- **Model tingkat byte**: model yang membaca byte mentah tanpa tokenizer subword, biasanya mengelompokkan byte menjadi patch (BLT) atau chunk (H-Net).
- **JEPA**: Joint-Embedding Predictive Architecture; memprediksi representasi target di ruang embedding, bukan isi mentahnya; untuk bahasa: LLM-JEPA.

**Istilah tambahan (tidak dimiliki modul lain).**
- **Selective scan**: algoritma scan paralel untuk rekurensi linear bervariasi waktu pada Mamba.
- **Kedalaman efektif**: jumlah aplikasi layer berurutan per token, \(P+R\cdot c+K\).
- **Prelude / coda**: layer sebelum dan sesudah blok loop yang dijalankan sekali.
- **Message (loop)**: keluaran blok loop pass sebelumnya yang dicampur ke pass berikutnya lewat gerbang (Inkling 2 Mini).
- **Total correlation**: \(\sum_iH(X_i)-H(X_1..X_L)\); nol bila token independen; ukuran kerugian decoding paralel.
- **Sampler entropy-bound**: sampler adaptif yang membuka token berentropi terendah selama \(\sum H-\max H\le\gamma\).
- **Uniform diffusion**: diffusion diskret yang merusak token menjadi token acak seragam (DiffusionGemma), sehingga token yang sudah diterima masih bisa diganti.
- **Remasking**: mengembalikan sebagian token terprediksi ke [MASK] pada langkah balik (acak atau berkeyakinan rendah).
- **Kanvas**: blok posisi yang didenoise bersama (DiffusionGemma: 256 token).
- **NFE**: number of function evaluations, jumlah forward pass berurutan untuk menghasilkan keluaran.
- **Surprise (Titans)**: gradien loss memori asosiatif terhadap token baru; menentukan seberapa kuat token ditulis ke memori.
- **Patch dinamis**: kelompok byte yang panjangnya ditentukan entropi byte berikutnya (BLT).
- **SSM hibrida**: model yang mencampur layer SSM (dan MoE) dengan sedikit layer attention.

**Istilah tambahan (definisi builder M21 di `data.js`, bersumber catatan ini; dicatat orchestrator 25 Des 2026).**
- **Selective scan**: Algoritma untuk rekurensi linear yang berubah tiap langkah, \(h_t=a_th_{t-1}+b_t\). Operator \((a_1,b_1)\circ(a_2,b_2)=(a_1a_2,\;a_2b_1+b_2)\) asosiatif, jadi T langkah bisa digabung dalam \(\lceil\log_2 T\rceil\) ronde paralel.
- **Zero-order hold**: Diskretisasi yang menganggap masukan konstan selama satu langkah \(\Delta\): \(\bar A=e^{\Delta A}\), \(\bar B=(\Delta A)^{-1}(e^{\Delta A}-I)\Delta B\). Untuk \(\Delta\) kecil \(\bar B\approx\Delta B\) (Euler); jalur PyTorch Mamba di transformers 5.27.1 memakai ZOH untuk A dan Euler untuk B.
- **Total correlation**: \(TC=\sum_i H(X_i)-H(X_1,\dots,X_L)\): nol bila token saling bebas, besar bila token saling menentukan. Ukuran kerugian decoding paralel. Bahasa Mini bersyarat panjang: L = 3 → 0 nat, L = 5 → 4,43 nat.
- **Sampler entropy-bound**: Sampler adaptif (Ben-Hamu dkk., 2025) yang di tiap langkah membuka token berentropi terendah selama \(\sum H-\max H\le\gamma\). Ruas kiri adalah batas atas informasi bersama token-token itu. Dipakai DiffusionGemma (γ = 0,1).
- **Uniform diffusion**: Diffusion diskret yang merusak token menjadi token acak seragam, bukan [MASK]. Kanvas awalnya acak, dan token yang sudah diterima masih bisa diganti di langkah berikutnya. Dipakai DiffusionGemma.
- **Remasking**: Pada langkah balik, mengembalikan sebagian token yang baru diprediksi ke [MASK] supaya konsisten dengan proses maju. LLaDA membandingkan remasking acak dan berkeyakinan rendah; yang kedua lebih baik di ablation-nya.
- **Kanvas diffusion**: Blok posisi yang didenoise bersama dalam satu proses diffusion. DiffusionGemma memakai kanvas 256 token; kanvas yang selesai dimasukkan ke KV cache, lalu kanvas berikutnya dibuat.
- **NFE**: Number of function evaluations: jumlah forward pass berurutan untuk menghasilkan keluaran. AR dengan KV cache: N untuk N token; diffusion satu kanvas: k langkah, tetapi tiap langkah memproses seluruh kanvas.
- **Kedalaman efektif**: Jumlah aplikasi layer berurutan per token. Untuk prelude P layer, blok loop R layer yang diulang c siklus, dan coda K layer: \(D_{\text{eff}}=P+R\cdot c+K\), sedangkan layer unik tetap \(P+R+K\).
- **Surprise (Titans)**: Di Titans: gradien loss memori asosiatif \(\lVert\mathcal M(k_t)-v_t\rVert^2\) terhadap token baru. Surprise besar berarti token belum tersimpan dan ditulis kuat; token yang sudah diingat menghasilkan surprise nol.
- **Patch dinamis**: Kelompok byte yang panjangnya ditentukan entropi byte berikutnya menurut model byte kecil (BLT): bagian yang mudah ditebak menjadi patch panjang, bagian sulit dipecah sehingga mendapat lebih banyak komputasi.
- **SSM hibrida**: Model yang mencampur banyak layer SSM (sering juga MoE) dengan segelintir layer attention. Contoh config resmi: Granite 4.0-H-Small 36 Mamba + 4 attention; Nemotron-Labs-Cascade-3-30B-A3B 23 Mamba + 23 MoE + 6 attention.

## 15. Catatan ketidakpastian & koreksi

**Belum terverifikasi.**
- **GLM-5.4:** semantik loop kini dijelaskan dokumen resmi Z.ai (bagian "The Loop Architecture", dibaca 24 Des 2026: konversi dari GLM-5 base, gerbang per iterasi, hybrid KV cache dengan jendela geser, reuse indeks sparse attention; lihat §2.5). Yang **masih inferensi**: pemetaan nama field config (`loop_damp_gates`, `loop_swa_window` 128) ke mekanisme itu, karena README model tidak terbaca (fetch gagal) dan `glm_loop` tidak ada di transformers 5.27.1. Tanggal pengumuman: liputan sekunder menyebut 23 Nov 2026 (belum terverifikasi); repo HF dibuat 1 Des 2026.
- **Klaim loop pada model OpenAI:** The Decoder menulis "OpenAI has used a similar architecture since GPT-6 Astra"; pencarian tidak menemukan dokumen resmi. Jangan ditulis sebagai fakta; label "klaim media".
- **Mercury 2** (24 Feb 2026, ±1.000 token/detik, harga $0,25/$0,75 per juta token): hanya dari hasil pencarian/media; siaran pers BusinessWire tidak terbaca.
- **Gemini Diffusion:** status "experimental demo" dari ringkasan pencarian halaman DeepMind; halaman tidak dibuka di sesi ini.
- **Huruf pola NemotronH** (M = Mamba, E = MoE, * = attention): diturunkan dari kecocokan jumlah dan nama field config, bukan dari dokumentasi.
- **Rumus mLSTM** di §2.3 diringkas dari ingatan tentang paper xLSTM (strukturnya standar); agen verifikasi (24 Des 2026) juga belum berhasil mencocokkannya baris demi baris dengan HTML 2405.04517 (pencarian teks rumus tidak cocok). Builder: tulis sebagai "diringkas dari Beck dkk. 2024" dan jangan menambah rincian di luar bentuk ini.
- **RWKV-8:** "dokumen desain di README RWKV-LM" berasal dari ringkasan pencarian; README tidak dibuka.
- **HRM 40,3% ARC-AGI-1** (angka paper asli, sering dikutip media) tidak dicek dari paper. ARC Prize menyebut skor klaim HRM pada set Public Evaluation 41% dan turun 9 poin ke 32% di Semi-Private ("on the high side of normal variation"). Yang dipakai catatan ini hanya angka verifikasi ARC Prize (32% / 2%).
- **Nemotron 3 Super/Ultra:** status rilis tidak dicek; white paper (Des 2025) menyebut keduanya menyusul.
- **iLLaDA-8B** (disebut pramuka S2) tidak ditemukan oleh pencarian; jangan dicantumkan.
- **Nested Learning/Hope:** hanya blog (lewat ringkasan pencarian); paper NeurIPS tidak dibuka.
- Angka E[langkah] sampler EB untuk γ ≥ 2 sedikit di bawah nilai sebenarnya karena lintasan gagal dihitung berhenti saat gagal (dicatat di sidecar).

**Sumber yang bertentangan.**
- Parameter aktif DiffusionGemma: ±3,8B (laporan teknis dan blog) vs ±4B (dokumentasi developer); laporan juga menyebut 25,2B total, API HF 25,82B tersimpan.
- Kecepatan DiffusionGemma: ±1.500 token/detik (abstrak laporan, rata-rata suite, satu H100) vs > 1.100 token/detik (model card, FP8, batch kecil) vs "lebih dari 1000" (blog). Ketiganya kondisi berbeda; kutip bersama kondisinya.
- Panjang konteks DiffusionGemma: `max_position_embeddings` 262.144 vs model card "up to 256K"; sliding window config 1.024 (repo) vs default kelas 512.
- Huginn: paper menyebut 3,5B parameter; API HF menghitung 3.911.400.096 tersimpan (selisih kemungkinan embedding/head; tidak diselidiki).
- GLM-5.4: "750B scale" (dokumen resmi Z.ai, angka bulat; juga media) vs 753.985.860.610 tersimpan (API HF).

**Koreksi terhadap spesifikasi.**
1. Rumus wajib menulis \(y_t=Ch_t\); di Mamba \(C_t\) juga bergantung masukan (\(y_t=C_th_t+Dx_t\)). Bentuk spesifikasi berlaku untuk SSM LTI.
2. Spesifikasi membingkai diffusion teks sebagai masked diffusion; itu benar untuk LLaDA/Dream/LLaDA2.0, tetapi DiffusionGemma (model diffusion terbuka terbesar dari lab frontier) memakai **uniform diffusion**. Halaman perlu kotak "masked vs uniform".
3. `code/introspeksi_alternatif.py` diberi label `[introspeksi]`; bagian forward model mini bobot acak sebenarnya bisa dan sudah dijalankan (bukan training), jadi usul label campuran (`[introspeksi]` untuk daftar kelas, `[dijalankan]` untuk ukuran cache).
4. "Loop di model besar" di spesifikasi hanya merujuk pramuka S2 (GLM-5.4). Per 24 Des 2026 ada model kedua dengan semantik yang **terverifikasi dari kode**: Inkling 2 Mini (Thinking Machines, 20 Nov 2026). Jadikan preset utama lab loop.

**Koreksi terhadap pramuka S2.**
- Mamba-3: angka "+0,6 dan +1,2 poin" kini terverifikasi dari abstrak (MIMO +1,2 di atas Mamba-3 biasa, total +1,8 vs Gated DeltaNet).
- TRM 45% / 8%: kini terverifikasi dari abstrak (sebelumnya R).
- DiffusionGemma "di bawah Gemma 4 pada enam benchmark (R)": kini dari model card resmi (12 benchmark dikutip di §5.2); ada pengecualian HLE tanpa tool (11,0% vs 8,7%).
- GLM-5.4: dokumentasi resmi mengonfirmasi "reuses 28 layers … across two iterations"; bagian "The Loop Architecture" di dokumen yang sama juga menjelaskan gerbang per iterasi dan hybrid KV cache (§2.5); hanya pemetaan ke field config yang masih inferensi.

**Konsistensi dengan FACTS.** Angka KV cache Llama-3.1-8B (16 GiB pada 131.072 token) sama dengan pramuka S2 §3C. xLSTM 7B sebagai rilis xLSTM terbaru sejalan dengan FACTS-RISET M08. Tidak ada butir FACTS yang bertentangan.

### Log verifikasi (24 December 2026)

Agen verifikasi independen; skrip di `.work/scratch/verifikasi-M21/` (`check_local.py`, `check_web.py`). Lint awal: 0 error. Tidak ada training yang dijalankan.

| Klaim | Verdict | Sumber | Perubahan |
|---|---|---|---|
| Versi terpasang: transformers 5.27.1, torch 2.16.0+cpu, numpy 2.5.5, Python 3.12 | benar | `__version__` di venv | — |
| `CONFIG_MAPPING_NAMES` 849 tipe; ada `mamba` … `inkling2_loop`, `glm5_next`, `diffllama`; tidak ada `llada`, `Dream`, `glm_loop`, `rwkv7`, `ouro`, `huginn_raven`, `nemotron_labs_diffusion` | benar | introspeksi 5.27.1 | — |
| Kode Mamba "persis" `discrete_A = torch.exp(A * dt)`, `discrete_B = dt * B` (baris 270–271) | kurang tepat: baris asli memakai indeks broadcasting dan `.float()` | `modeling_mamba.py` L270–271 | §2.2: baris asli dikutip |
| Mamba mini 73.664 parameter, cache 5.122 tetap; Llama 107.328, 2.048 → 8.192; xLSTM 132.560, 2.185; xLSTM `qk_dim_factor=0.5` gagal `matC_old has wrong shape` | benar (dijalankan ulang, seed 0) | skrip verifikasi | — |
| Default `DiffusionGemmaGenerationConfig` (48 langkah, γ 0,1, `stability_threshold` 1, `confidence_threshold` 0,005), aturan dan docstring `accept_canvas`, `canvas_length` 256, signature `EntropyBoundSampler` | benar | `generation_diffusion_gemma.py` 5.27.1 | — |
| `Inkling2LoopTextConfig` default; pass 2–3 mulai ulang dari state pra-loop dan menerima `messages`; cache ditambah (passes − 1) salinan layer loop | benar | `modeling_inkling2_loop.py` L1467, L1507 | — |
| Default `MambaConfig`, `Mamba2Config`, `RwkvConfig`, `xLSTMConfig`, `NemotronHConfig`, `BltConfig` | benar | introspeksi 5.27.1 | — |
| Enumerasi Bahasa Mini per panjang (Tabel 7.0, total 120.377) | benar | enumerator R03, dijalankan ulang | — |
| Vektor uji P(sah) L = 4 dan L = 5, tiga urutan, k = 1–3 | benar | kode §4.3 dijalankan ulang | — |
| Sampler EB L = 5 (γ 0,1 / 1 / 2 / 3 → P(sah) dan E[langkah]); entropi 2,599 / 2,792 / 2,190 / 2,776 / 0; keyakinan vektor uji 7.1 no. 1–2 | benar | implementasi eksak ulang | — |
| NELBO = −log p(x∣L) = 3,657357 nat; TC L = 3 → 0, L = 5 → 4,4279 | benar | idem | — |
| Bobot SSM empat pola, waktu paruh 6,58 / 68,97 / 692,8, sd Binomial 7,33, KV Llama-3.1-8B 16 GiB, parameter LLaDA 8.015.581.184 | benar | Python | — |
| Mamba-3: 2603.15569, 16 Mar 2026, Lahoti dkk., ICLR 2026, +0,6 / total +1,8 poin, perplexity setara Mamba-2 dengan separuh state | benar | API arXiv | — |
| DiffusionGemma TR 2608.00146 (31 Jul 2026): blok 256, 3,8B aktif / 25,2B total, ±20 token per forward, ±1.500 tok/s di satu H100, < 10% anggaran token AR, SFT lalu RL + distilasi sampler | benar | abstrak arXiv | — |
| Model card DiffusionGemma: 12 baris benchmark §5.2, 15–20 token per forward, > 1.100 tok/s (H100, FP8, batch kecil), maksimal 48 langkah, ambang entropi 0,005, stabil dua langkah, 256K | benar | gemma.ai model card | §15: "15 benchmark" (tidak terhitung) → "12 benchmark dikutip" |
| LLaDA Tabel 1 (MMLU … GSM8K; Math 31,4), 2,3T token, 0,13 juta jam H800, 78,6 / 42,2 vs 69,4 / 31,9, 496 pasangan puisi, throughput 1,5× / 1,8×, panjang generasi 1.024 untuk Base | benar | HTML arXiv 2502.09992 | §5.2: kondisi throughput (A100-80GB, batch 1, keluaran 256) ditambahkan |
| LLaDA MoE v2 (2608.03457): 30B-A3B, 23,5T token, ±65% token Qwen3; LLaDA2.0 (2512.15745): WSD tiga fase, mini 16B / flash 100B | benar | API arXiv | — |
| Waleffe dkk.: 3,5T token, 43% / 7% / 50%, +2,65 poin di 12 tugas, hingga 8×, SSM murni kalah di MMLU 5-shot dan Phonebook | benar | API arXiv | — |
| Mercury Coder Mini / Small 1.109 / 737 tok/s di H100 (Artificial Analysis) | benar | API arXiv | — |
| TRM 7M, 2 layer, 45% / 8%; URM 53,8% / 16,0% pass@1 | benar | API arXiv | — |
| ARC Prize: HRM 32% / 2% semi-privat, hierarki berdampak minimal, loop luar pendorong utama, 300 augmentasi, terbit 15 Agu 2025 | benar | arcprize.org/blog/hrm-analysis | §15: klaim publik HRM 41% (menurut ARC Prize) ditambahkan |
| Inkling 2 Mini: 26,4B / 3,4B / 5,4B; "48 layer applications per token from 24 stored layers"; 27 dari 28 evaluasi; gerbang message awalnya menutup; 7,5% lebih murah, > 1,5×; 1,51–1,91× vs 1,24–1,36×; ±20 GB NVFP4 + MXFP8; DeepSWE 48,2%, Vals 46,5%; 16 → 37 detik; 20 Nov 2026 | benar | thinkingmachines.ai/news/inkling-2-mini | — |
| TML-d24-varloop-research "dilatih terutama 3" | tidak terverifikasi; blog: kinerja naik sampai 10 loop, "twice as many as it was trained with" | blog resmi | §3.5 diganti sesuai blog |
| Semantik loop GLM-5.4 "belum dipublikasikan" (awal siklus 2, `loop_swa_window`, `loop_damp_gates`, KV) | keliru: dokumen resmi menjelaskan continued training dari GLM-5 base, gerbang per iterasi (siklus 2 melanjutkan siklus 1), hybrid KV dengan jendela geser, reuse indeks sparse attention | docs.z.ai/guides/llm/glm-5.4 | §2.5, §3.5, §7.4, §8 G4, §15, dan sidecar `loop_preset` diperbarui; pemetaan ke field config diberi label inferensi |
| GLM-5.4 di dokumen resmi: flagship pertama berbasis Loop Transformer, setara 2T–3T, 28 layer × 2 iterasi, konteks 1M, skala 750B | benar | docs.z.ai | §15: "750B" bukan hanya media |
| Repo HF (`createdAt`, lisensi, total parameter): GLM-5.4, Inkling 2 Mini, DiffusionGemma, Granite 4.0-H-Small, Nemotron-Labs-Cascade-3, RWKV7-2.9B-20260805, LLaDA-8B-Base, Huginn-0125, LLaDA2.0, LLaDA-MoE-v2, Dream, Falcon-H1-34B, Ouro-1.4B, BLT-1B, xLSTM-7b | benar; `license_name`: Cascade-3 `openmdw-1.1`, Falcon-H1 `falcon-llm-license`, BLT `fair-noncommercial-research-license` | API HF | — |
| Config resmi: GLM-5.4 26 / 28 / 2 / 24, `loop_swa_window` 128, 78 `indexed_attention`, `glm_loop`, 5.28.0; Granite 36 : 4; pola Cascade 23 M / 23 E / 6 *; Huginn 2 / 4 / 2, r 32; Ouro `total_ut_steps` 4; LLaDA 32 layer, 4.096, mask 126.336 | benar | `config.json` resmi | — |
| Lisensi Nemotron-Labs-Diffusion-14B "menurut pencarian" | kini terverifikasi: `license_name` nvidia-nemotron-open-model-license | API HF | §3.4 diperbarui; dihapus dari daftar belum terverifikasi |
| Nama varian Titans MAC / MAG / MAL "dari ingatan" | benar | HTML arXiv 2501.00663 (Gambar 2, Gambar 4, §4.3) | dihapus dari daftar belum terverifikasi |
| Rumus mLSTM §2.3 | tidak terverifikasi (pencarian teks rumus di HTML gagal) | arXiv 2405.04517 | tetap di §15, dengan instruksi untuk builder |
| "Loop butuh tujuh tahun dari Universal Transformer (2018)" | keliru: Juli 2018 → akhir 2026 ≈ 8 tahun | arXiv 1807.03819 | §2.8 dan §9 diperbaiki |
| Judul Think Fast (2606.07157) | terpotong; judul lengkap "… of Frontier AI Models" (5 Jun 2026) | API arXiv | §13 diperbaiki |
| Ge dkk. 2510.00355 | benar, tetapi v2 mencabut sebagian hasil v1 | komentar API arXiv | §13 diberi catatan |
| RWKV-7 (0,19–2,9B, 3,1T, Apache-2.0, bahasa reguler); xLSTM 7B ("fastest and most efficient 7B LLM"); Nemotron 3 (MoE hibrida, 1M); Ouro (7,7T, setara 12B); Falcon-H1 (0,5–34B, ≈ 70B); EB-Sampler (2–3×); Attention Residuals (Kimi, 16 Mar 2026) | benar | API arXiv | — |
| Lima video YouTube §12 | lolos (ok, embeddable; judul, kanal, durasi, tanggal cocok) | tools/yt-verify.mjs | — |
| Hitungan sidecar `tabel_status` (16 baris, per status, filter sumbu dan teks "loop") | benar | Python atas sidecar | — |

### Fakta lintas modul
- GLM-5.4 (Z.ai): dikonversi dari base GLM-5 lewat continued training; 28 layer di-loop 2 iterasi dengan gerbang per token per iterasi; loop kedua memakai ulang KV jarang dan indeks sparse attention pass pertama sehingga hanya menambah satu jendela geser KV; divalidasi pada base 1B, 4B, 30B, 750B — docs.z.ai/guides/llm/glm-5.4, 2026-12-24
- transformers 5.27.1 memuat `mamba`, `mamba2`, `jamba`, `bamba`, `zamba2`, `falcon_h1`, `granitemoehybrid`, `nemotron_h`, `rwkv` (v4), `xlstm`, `blt`, `diffusion_gemma`, `inkling2_loop`; tidak memuat `glm_loop` (GLM-5.4, meminta 5.28.0), `rwkv7`, `llada`, `Dream`, `ouro`; `diffllama` = differential attention, bukan diffusion — introspeksi CONFIG_MAPPING_NAMES [mesin], 2026-12-24
- Cache model mini acak (transformers 5.27.1, use_cache, T 16 → 64): Llama 2.048 → 8.192 elemen; Mamba 5.122 tetap; Mamba-2 5.378 tetap; RWKV 640 tetap; xLSTM 2.185 tetap; Jamba (1 dari 4 layer attention) 8.707 → 11.779 — dijalankan [mesin], 2026-12-24
- xLSTM mini dengan `qk_dim_factor=0.5` (bawaan) gagal saat forward `use_cache=True` (`ValueError: matC_old has wrong shape`); `qk_dim_factor=1.0` berjalan — dijalankan transformers 5.27.1 [mesin], 2026-12-24
- Jalur PyTorch Mamba di transformers 5.27.1: `discrete_A = exp(A·dt)` (ZOH) dan `discrete_B = dt·B` (Euler) — modeling_mamba.py baris 270–271, 2026-12-24
- GLM-5.4 (`zai-org/GLM-5.4`, repo 2026-12-01, lisensi other, 753.985.860.610 parameter tersimpan): `loop_prelude_layers` 26, `loop_layers` 28, `loop_cycles` 2, `loop_coda_layers` 24 (78 layer unik, 106 aplikasi layer), `loop_swa_window` 128, `model_type` glm_loop, `transformers_version` 5.28.0 — config.json + API HF, 2026-12-24
- Inkling 2 Mini (Thinking Machines, 20 Nov 2026, Apache-2.0): MoE 26,4B total / 3,4B aktif / 5,4B aktivasi bobot per token; 24 layer, layer 6–17 dijalankan 3× (48 aplikasi layer); tiap pass mulai dari keluaran prelude + "message" bergerbang; KV cache per pass (kode `inkling2_loop`) — thinkingmachines.ai + transformers 5.27.1, 2026-12-24
- DiffusionGemma 26B A4B (repo 2026-06-09, Apache-2.0): uniform diffusion (bukan masked), kanvas 256, encoder AR + decoder dua arah, sampler entropy-bound γ 0,1, maks 48 langkah; MMLU Pro 77,6% vs Gemma 4 26B A4B 82,6%, AIME 2026 69,1% vs 88,3% — arXiv 2608.00146 + model card + generation_diffusion_gemma.py, 2026-12-24
- LLaDA 8B: 2,3T token, 0,13 juta jam GPU H800; parameter 8.015.581.184 = 32 × 218.112.000 + 2 × 126.464 × 4.096 + 4.096; benchmark utama memakai langkah = panjang generasi — arXiv 2502.09992 + API HF, 2026-12-24
- Bahasa Mini v1 per panjang (token termasuk "."): L3 42, L4 546, L5 4.116, L6 9.648, L7 27.481, L8 37.884, L9 28.312, L10 12.348 kalimat; total correlation L5 4,4279 nat — dihitung R21, 2026-12-24
- Denoiser eksak Bahasa Mini, L = 5: P(kalimat sah) bila 5 token dibuka sekaligus 0,040827; k = 2 urutan paling yakin 0,540929; NELBO masked diffusion = −log p(x|L) persis (3,657357 nat untuk "hewan budi adalah anjing .") — dihitung R21, 2026-12-24
- Granite-4.0-H-Small: 36 layer Mamba + 4 attention; Nemotron-Labs-Cascade-3-30B-A3B (repo 2026-12-18): 52 layer = 23 Mamba + 23 MoE + 6 attention — config.json resmi, 2026-12-24
- ARC Prize memverifikasi HRM 32% (ARC-AGI-1) dan 2% (ARC-AGI-2) pada set semi-privat; arsitektur hierarkis berdampak minimal dibanding Transformer seukuran — arcprize.org/blog/hrm-analysis (15 Agu 2025), 2026-12-24
- Mamba-3 (arXiv 2603.15569, 16 Mar 2026, ICLR 2026): +0,6 poin vs Gated DeltaNet pada 1,5B, MIMO total +1,8; perplexity setara Mamba-2 dengan separuh state — abstrak arXiv, 2026-12-24
- RWKV-7 masih dirilis: `RWKV/RWKV7-2.9B-20260805` (repo 2026-08-06, Apache-2.0, `rwkv7`); rilis RWKV-8 tidak ditemukan — API HF + pencarian, 2026-12-24
- Video lolos yt-verify: `8Q_tqwpTpVU` (Umar Jamil, Mamba & S4, 1:14:29), `9dSkvxS2EB0` (Yannic Kilcher, Mamba, 40:40), `WjAUX23vgfg` (Sasha Rush, Simple Diffusion Language Models, 15:07), `loaTGpqfctI` (Yannic Kilcher, BLT, 36:14), `DvZ8jZ-laj4` (John Tan Chong Min, HRM, 1:38:41) — tools/yt-verify.mjs, 2026-12-24
