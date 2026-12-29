# R12 — Blok Transformer: Residual Stream, Normalisasi & FFN
> Riset swarm • Tanggal: 2026-12-24 • Modul: modules/m12-blok-transformer/ • Status: final

## 0. Ringkasan untuk builder

1. **Kalimat inti modul:** satu blok = dua kali pola "baca dari stream → hitung → tambahkan kembali ke stream": \(x \leftarrow x + \mathrm{Attn}(\mathrm{Norm}(x))\), lalu \(x \leftarrow x + \mathrm{FFN}(\mathrm{Norm}(x))\). Stream tidak pernah diganti, hanya ditambahi. Semua lab dan diagram harus memperlihatkan ini.
2. **Aha 1 (residual stream sebagai jumlah):** keluaran akhir = embedding + jumlah semua keluaran sublayer. Pada stories260K, logit token yang benar bisa dipecah persis menjadi 11 suku (embedding + 5 attention + 5 FFN); jumlahnya sama dengan logit asli sampai galat float32 7,6 × 10⁻⁶ [dijalankan, §2.10].
3. **Aha 2 (attention bukan bagian terbesar):** GPT-2 small: FFN 45,5% parameter, embedding 31,6% (token + posisi), attention 22,8%, LayerNorm 0,03%. Llama-3.1-8B: FFN 70,2%. Ini jawaban untuk miskonsepsi "attention mengerjakan hampir semuanya". Pada stories260K, mematikan FFN menaikkan loss jauh lebih besar daripada mematikan attention di lapis yang sama (§2.10).
4. **Aha 3 (FFN = memori key → value):** baris \(W_1\) (dan \(W_3\)) = "key" pendeteksi pola; kolom \(W_2\) = "value" yang ditulis ke stream. Bukti nyata stories260K: neuron L3 n14 menyala pada "remem**b**" dan value-nya mendorong token `er`; L2 n16 menyala pada "H**er**" dan mendorong ` mom`, ` friend`. Wajib disertai statistik jujur: median skor kecocokan 860 neuron hanya 0,06 (peluang acak 0,02), naik dari 0,01 di lapis 0 ke 0,19 di lapis 4 (§2.3).
5. **Rumus parameter GPT-2 (wajib cocok persis):** per blok attention \(4d^2+4d\), FFN \(8d^2+5d\), dua LayerNorm \(4d\) → \(12d^2+13d = 7.087.872\) untuk \(d=768\). Total \(Vd + Td + 12(12d^2+13d) + 2d = 124.439.808\). Dicek terhadap shape tensor resmi dan `num_parameters()` [dijalankan].
6. **Jebakan edukatif hitung parameter (3 kasus nyata, semuanya diverifikasi):** (a) GPT-2: metadata safetensors melaporkan 137.022.720 karena ikut menyimpan 12 buffer `attn.bias` (mask causal 1×1×1024×1024 = 1.048.576 elemen per lapis); (b) Qwen3-0.6B: API HF 751.632.384, padahal parameter unik 596.049.920, karena `lm_head` tersimpan terpisah walau `tie_word_embeddings: true`; (c) stories260K: `state_dict` di `.pt` berisi 292.800 elemen karena `output.weight` (tied) ikut tersimpan, padahal parameter terlatih 260.032.
7. **Rumus kalkulator gaya Llama cocok persis untuk 8 model** (GPT-2, stories260K, SmolLM2-135M, Qwen3-0.6B, Llama-3.1-8B, Mistral-7B-v0.3, OLMo-2-1124-7B, Qwen3-8B). Dua koreksi kecil: Qwen3 punya `q_norm`/`k_norm` (2 × head_dim per lapis); OLMo 2 menormalkan seluruh vektor q dan k (H·hd + KV·hd per lapis).
8. **SwiGLU:** \(\mathrm{FFN}(x)=W_2(\mathrm{SiLU}(W_1x)\odot W_3x)\). Tiga matriks \(d\times d_{ff}\) setara dua matriks rasio 4 bila \(3d\,d_{ff} = 8d^2\), yaitu \(d_{ff}=\tfrac{8}{3}d\). Untuk \(d=768\) hasilnya tepat 2.048 (kesetaraan eksak); llama2.c membulatkan ke kelipatan `multiple_of` (stories260K: 170,67 → 172). Rasio nyata di config resmi: 2,67 (SmolLM2), 3,0 (Qwen3), 3,5 (Llama 3.1, Mistral), 4,0 (Gemma 4, GeGLU).
9. **Pre-LN vs post-LN:** Xiong dkk. (2020) membuktikan bahwa pada post-LN gradien parameter dekat keluaran besar saat inisialisasi, sehingga butuh warmup; pre-LN tidak. Simulasi mainan 24 lapis kita mereproduksi polanya (post-LN: norma gradien naik ke arah keluaran, rasio lapis 24/lapis 1 = 1,03–2,91; pre-LN: 0,34–0,70) [dijalankan, §7 `lab-norm`].
10. **LayerNorm ≠ BatchNorm:** LayerNorm menghitung statistik per token di sepanjang \(d\) dan melakukan komputasi yang sama saat training dan inferensi (Ba dkk. 2016). RMSNorm membuang pengurangan rata-rata dan bias: \(d\) parameter, bukan \(2d\).
11. **Letak \(\epsilon\):** di dalam akar pada PyTorch, HF Llama/T5, llama2.c, dan Gemma. Gemma mengalikan dengan \((1+w)\), bobot diinisialisasi nol. `torch.nn.RMSNorm(eps=None)` memakai epsilon tipe komputasi (opmath): `torch.finfo(torch.float32).eps` ≈ 1,19 × 10⁻⁷ untuk input fp16/bf16/fp32 (fp64: eps float64), bukan 1e-5 atau 1e-6 dari config: selalu set `eps` eksplisit.
12. **Dropout:** Vaswani 2017 memakai residual dropout 0,1; GPT-2 config `*_pdrop` 0,1; PaLM dilatih tanpa dropout (dropout 0,1 hanya untuk finetuning); Liu, Bauer & Manning (Findings ACL 2025) menemukan bahwa membuang dropout lebih baik pada pretraining satu epoch. Kontras menarik: stories260K sendiri dilatih dengan `dropout=0.05` (README resmi + checkpoint).
13. **Weight tying tidak universal:** tied = GPT-2, stories260K, SmolLM2, Qwen3-0.6B, Gemma 4, Phi-4-mini, SmolLM3; untied = Llama-3.1-8B, Mistral-7B, Qwen3-8B, OLMo-2-7B, DeepSeek-V3, DeepSeek-V4-Flash, Kimi K3, Qwen4-35B-A3B, gpt-oss-20b (semua dari `config.json` hari ini).
14. **FLOPs forward per token:** \(\approx 2N\) (matmul) + suku attention + \(2dV\) (unembedding). `FlopCounterMode` pada GPT-2 small T=1.024: 284.812.800 FLOPs per token, cocok persis dengan rumus; unembedding saja 27,1%; attention 13,3% (dihitung penuh T×T, mask causal tidak mengurangi hitungan) [dijalankan].
15. **Sepanjang kedalaman (data nyata):** norma residual naik monoton: stories260K 1,99 → 12,75; GPT-2 small 5,1 → 438 (posisi ≥ 1), dengan "massive activation" di posisi 0 (±3.000). Logit lens GPT-2 pada "…The capital of Italy is": " Rome" baru jadi top-1 sesudah blok 8 (p 0,16), lalu 0,76 sesudah blok 9, dan 0,44 di keluaran akhir.
16. **Residual 2026 (paling mudah berubah):** mHC (DeepSeek, arXiv 2512.24880; dipakai DeepSeek-V4, `hc_mult` 4), Attention Residuals (Kimi, arXiv 2603.15031; dipakai Kimi K3, `attn_res_block_size` 12), Gated Residual (Qwen, arXiv 2608.30320; Qwen4-35B-A3B "4 branches, bottleneck rank 256"). Ajarkan sebagai "gagasan + rumus inti + model pemakai", bukan resep.
17. **Lab paling bernilai:** `lab-residual-stream` (DLA + ablasi pada model nyata, semua angka bisa dicek) dan `lab-kalkulator-param` (preset 8 model yang cocok persis + tiga jebakan).
18. **Jebakan terbesar builder:** (a) di transformers 5.27.1, memanggil `GPT2Block` langsung tanpa `attention_mask` menghasilkan attention **dua arah** pada backend `eager` (atau bila backend belum di-set), tetapi **causal** pada `sdpa` (yang memasang `is_causal` otomatis bila mask kosong); mask causal dibuat di level model, jadi untuk uji blok selalu kirim mask causal 4D [dijalankan, dicek ulang verifikator]; (b) GPT-2 HF memakai `Conv1D` berbobot (in, out), bukan (out, in); (c) di model tied, logit lens lapis awal menebak token input itu sendiri; (d) isi attention (M10), RoPE (M11), MoE (M19), logit lens sebagai metode (M41) cukup ditautkan.

## 1. Urutan pengajaran yang direkomendasikan

Pembuka: peta anatomi LLM dengan segmen `seg-ffn` dan jalur residual disorot, lalu pertanyaan pemandu "Selain attention, apa lagi isi satu blok, dan mengapa urutannya begitu?". Lab 3D `lab-blok-3d` muncul di awal halaman (setelah pembuka) sebagai peta yang dijelajahi ulang di tiap bagian.

| # | Anchor | Isi | Lab / gambar | Menit |
|---|---|---|---|---|
| 1 | `s-residual-stream` | \(x \leftarrow x + f(x)\); jumlah berjalan; jalan raya gradien; kanal komunikasi dan subruang (Elhage dkk. 2021) | G2, `lab-blok-3d` | 20 |
| 2 | `s-normalisasi` | LayerNorm vs BatchNorm; RMSNorm; invarian skala; letak ε; post-LN vs pre-LN dan warmup; norm akhir; catatan QK-norm | G3, G1, `lab-norm` | 30 |
| 3 | `s-ffn` | dua matriks rasio 4; ReLU → GELU → SwiGLU; bukti \(d_{ff}=\tfrac83 d\); FFN sebagai memori key → value; kritik "knowledge neuron" | G4, `lab-swiglu`, `lab-ffn-memori` | 30 |
| 4 | `s-dropout` | dropout terbalik; tiga letak (embedding, attention, residual); praktik LLM besar | — | 10 |
| 5 | `s-masuk-keluar` | embedding token + posisi; norm akhir; `lm_head`; weight tying; logit | G5 | 15 |
| 6 | `s-hitung-parameter` | rumus per komponen; rincian GPT-2 small per tensor; FLOPs per token; memori bobot per dtype; tiga jebakan | G6, `lab-kalkulator-param`, `lab-menara-llm-3d` | 30 |
| 7 | `s-tiga-keluarga` | encoder-only, decoder-only, encoder–decoder: blok dan mask | G7 | 10 |
| 8 | `s-blok-modern` | empat generasi blok, satu tabel baris demi baris | G1, G8 | 20 |
| 9 | `s-residual-2026` | HC → mHC, Attention Residuals, Gated Residual: gagasan, rumus inti, model pemakai | G8 (baris "jalur residual") | 10 |
| 10 | `s-sepanjang-kedalaman` | norma residual, kontribusi attention vs FFN, DLA, ablasi, prediksi per lapis | `lab-residual-stream` | 20 |

Alasan urutan: residual dulu karena semua bagian lain "menempel" pada stream; normalisasi sebelum FFN karena norm adalah gerbang baca setiap sublayer; hitung parameter sesudah semua komponen dikenal; keluarga arsitektur dan blok modern sesudah pembaca bisa menghitung, sehingga tabel G8 bisa dibaca sebagai angka; `s-sepanjang-kedalaman` terakhir karena memakai semua konsep sebelumnya pada model nyata. Total ±195 menit sesuai spesifikasi. Penutup: ringkasan "ambil `config.json` apa pun → gambar bloknya → hitung parameternya" dengan tautan ke M13 (merakit GPT), M17 (GQA, KV cache), M19 (MoE sebagai pengganti FFN), M20 (bedah model), M41 (logit lens, patching).

## 2. Penjelasan konsep inti

Notasi tetap (MEDIA-PLAN §2): B batch, T panjang sekuens, d = `d_model`, h head, V vocabulary, L lapis, \(d_{ff}\) lebar FFN. Satu "sublayer" = attention atau FFN beserta norm-nya.

### 2.1 Residual connection dan residual stream (`s-residual-stream`)

**Intuisi.** Bayangkan papan tulis bersama selebar d kolom per token. Setiap sublayer membaca papan (lewat norm), menghitung sesuatu, lalu **menambahkan** catatannya ke papan. Tidak ada sublayer yang menghapus papan dan menulis ulang dari nol.

**Definisi.** Residual connection (He dkk. 2016) membungkus fungsi \(f\) menjadi \(x \mapsto x + f(x)\). Dalam blok pre-LN:
$$x_{\ell+\frac12} = x_\ell + \mathrm{Attn}_\ell(\mathrm{Norm}(x_\ell)),\qquad x_{\ell+1} = x_{\ell+\frac12} + \mathrm{FFN}_\ell(\mathrm{Norm}(x_{\ell+\frac12})).$$
Bila diurai, keluaran lapis terakhir adalah **jumlah**:
$$x_L = x_0 + \sum_{\ell=0}^{L-1}\big(a_\ell + m_\ell\big),$$
dengan \(x_0\) = embedding, \(a_\ell\) keluaran attention, \(m_\ell\) keluaran FFN. Elhage dkk. (2021): "The residual stream is simply the sum of the output of all the previous layers and the original embedding. We generally think of the residual stream as a communication channel". Mereka juga mencatat bahwa informasi yang sudah ditambahkan menetap di sebuah subruang sampai ada lapis lain yang aktif menghapusnya, sehingga dimensi stream berperan seperti "memory" atau "bandwidth".

**Jalan raya gradien.** Untuk satu blok \(x_{\ell+1}=x_\ell+f(x_\ell)\): \(\frac{\partial x_{\ell+1}}{\partial x_\ell} = I + J_f\). Sepanjang banyak lapis:
$$\frac{\partial x_L}{\partial x_\ell} = \prod_{k=\ell}^{L-1}(I+J_k) = I + \sum_k J_k + \sum_{k<k'} J_{k'}J_k + \dots$$
Suku \(I\) menjamin sinyal gradien dari loss sampai ke lapis awal tanpa harus melewati perkalian banyak Jacobian (yang bisa mengecil atau membesar, M05). Karena keluaran L lapis dijumlahkan, variansnya tumbuh dengan kedalaman; GPT-2 karena itu menskalakan bobot "residual layers" saat inisialisasi dengan \(1/\sqrt{N}\), N = jumlah residual layer (paper GPT-2 §2.3).

**Contoh angka (hitung tangan, d = 2).** \(x_0=(1{,}0;\ 0)\). Attention lapis 0 menulis \((0;\ 0{,}5)\) → \(x=(1{,}0;\ 0{,}5)\). FFN lapis 0 menulis \((0{,}2;\ 0)\) → \(x=(1{,}2;\ 0{,}5)\). Komponen kedua "milik" attention, sebagian komponen pertama "milik" embedding; karena operasinya penjumlahan, siapa menulis apa bisa ditelusuri kembali. Inilah dasar direct logit attribution (§2.10) dan logit lens (M41).

**Contoh angka (model nyata, [dijalankan]).** Pada stories260K (5 lapis, d = 64), rata-rata norma stream di 23.992 posisi korpus (BOS dikecualikan): 1,99 (embedding) → 3,51 → 5,08 → 6,93 → 9,56 → 12,75 (sesudah lapis 4). Stream terus membesar karena setiap sublayer menambah, bukan mengganti.

**Miskonsepsi.**
- *"Residual connection hanya trik agar training stabil."* Ia juga menentukan **struktur komputasi**: model menjadi jumlah kontribusi yang bisa dipisah, sublayer berkomunikasi lewat subruang bersama, dan lapis mana pun bisa membaca hasil lapis mana pun sebelumnya. Varian 2026 (§2.9) justru mengubah jalur ini untuk menambah kemampuan, bukan hanya stabilitas.
- *"Tiap layer mengolah lalu menyerahkan hasil sepenuhnya ke layer berikutnya."* Yang diserahkan adalah stream yang sudah berisi embedding asli dan semua tulisan sebelumnya. Bukti: kontribusi langsung embedding ke logit token benar rata-rata 0,70 dari total ±14,8 (stories260K, §2.10), dan logit lens lapis 0–1 masih menebak token input itu sendiri.

### 2.2 Normalisasi (`s-normalisasi`)

**Intuisi.** Sublayer bekerja paling baik bila inputnya berskala stabil. Norm "menyetel volume" vektor setiap token sebelum dibaca, tanpa mengubah arah informasinya terlalu banyak.

**LayerNorm (Ba, Kiros & Hinton 2016).** Untuk satu token \(x\in\mathbb R^d\):
$$\mu=\frac1d\sum_i x_i,\qquad \sigma^2=\frac1d\sum_i (x_i-\mu)^2,\qquad y=\gamma\odot\frac{x-\mu}{\sqrt{\sigma^2+\epsilon}}+\beta.$$
Varians memakai penaksir bias (pembagi d), setara `torch.var(input, correction=0)` (dokumentasi `nn.LayerNorm` torch 2.16.0). Parameter: \(\gamma,\beta\in\mathbb R^d\), jadi \(2d\) per norm (`LayerNorm(768)` = 1.536; dengan `bias=False` 768).

**RMSNorm (Zhang & Sennrich 2019).** Membuang pengurangan rata-rata dan \(\beta\):
$$\mathrm{rms}(x)=\sqrt{\frac1d\sum_i x_i^2+\epsilon},\qquad y=\gamma\odot\frac{x}{\mathrm{rms}(x)}.$$
Penulisnya berhipotesis bahwa "re-centering invariance in LayerNorm is dispensable", dan melaporkan waktu jalan turun 7%–64% pada berbagai model dengan performa sebanding. Parameter: \(d\) per norm.

**Contoh angka (ε = 10⁻⁵; dicek dengan `nn.LayerNorm`/`nn.RMSNorm` float64 [dijalankan]).** \(x=[1,2,3,4]\):
- LayerNorm: \(\mu=2{,}5\), \(\sigma^2=1{,}25\), \(\sqrt{1{,}25001}=1{,}118038\) → \(y=[-1{,}341635;\ -0{,}447212;\ 0{,}447212;\ 1{,}341635]\). Rata-rata keluaran 0, rata-rata kuadrat 0,999992 (bukan tepat 1 karena ε).
- RMSNorm: \(\overline{x^2}=7{,}5\), \(\sqrt{7{,}50001}=2{,}738615\) → \(y=[0{,}365148;\ 0{,}730296;\ 1{,}095444;\ 1{,}460593]\).
- Dengan \(\gamma=[1;2;0{,}5;1]\), \(\beta=[0;0;1;-1]\): LayerNorm → \([-1{,}341635;\ -0{,}894424;\ 1{,}223606;\ 0{,}341635]\); RMSNorm (tanpa β) → \([0{,}365148;\ 1{,}460593;\ 0{,}547722;\ 1{,}460593]\).

**Sifat invarian (uji dengan vektor yang sama).**
- Skala: \(x=[10,20,30,40]\) memberi LayerNorm \(\pm1{,}341641,\ \pm0{,}447214\) dan RMSNorm identik dengan \([1,2,3,4]\): keduanya **invarian skala** (selisih kecil hanya akibat ε).
- Geser: \(x=[11,12,13,14]\) memberi LayerNorm identik dengan \([1,2,3,4]\), tetapi RMSNorm \([0{,}876501;\ 0{,}956183;\ 1{,}035865;\ 1{,}115547]\): hanya LayerNorm yang **invarian geser**.
- Vektor konstan \([3,3,3,3]\): LayerNorm → semua 0 (informasi hilang); RMSNorm → semua ±1 (0,999999).
- Vektor nol: keduanya → 0; ε mencegah pembagian dengan nol.

**LayerNorm ≠ BatchNorm.** BatchNorm menormalkan **setiap fitur di sepanjang batch** (dan posisi), sehingga hasil satu token bergantung pada contoh lain di batch dan inferensi memakai statistik berjalan. LayerNorm menormalkan **setiap token di sepanjang d**; Ba dkk.: "layer normalization performs exactly the same computation at training and test times". Untuk sekuens berpanjang beda, padding, dan generasi satu token per langkah dengan batch 1, hanya LayerNorm/RMSNorm yang masuk akal. Ini menjawab miskonsepsi "LayerNorm sama dengan BatchNorm".

**Letak ε dan detail implementasi (deliverable 1; sumber dibaca dari kode terpasang atau repositori resmi, 24 Des 2026).**

| Implementasi | Rumus persis | ε bawaan | Catatan |
|---|---|---|---|
| `torch.nn.LayerNorm` (torch 2.16.0) | \(\gamma\odot(x-\mu)/\sqrt{\sigma^2+\epsilon}+\beta\), varians bias | 1e-5 | `elementwise_affine`, `bias` bisa dimatikan |
| `torch.nn.RMSNorm` (torch 2.16.0) | \(\gamma\odot x/\sqrt{\epsilon+\overline{x^2}}\) | `None` → epsilon tipe komputasi (opmath): `torch.finfo(torch.float32).eps` = 1,19 × 10⁻⁷ untuk fp16/bf16/fp32; fp64 memakai eps float64 | tidak memakai ε config model; set eksplisit |
| HF `LlamaRMSNorm` (transformers 5.27.1) | hitung di float32: `x * rsqrt(mean(x²) + eps)`, cast ke dtype input, **lalu** kali `weight` | dari config (`rms_norm_eps`) | docstring: "equivalent to T5LayerNorm" |
| HF `GemmaRMSNorm`/`Gemma3RMSNorm` | `x * rsqrt(mean(x²) + eps)` lalu kali **(1 + weight)** di float32, baru cast | 1e-6 | `weight` diinisialisasi **nol** |
| HF `T5LayerNorm` | RMS tanpa rata-rata dan tanpa bias | 1e-6 | komentar kode: "also known as Root Mean Square Layer Normalization" |
| llama2.c `model.py` | `x * rsqrt(x.pow(2).mean(-1) + eps)` di float, `type_as(x)`, kali `weight` | `norm_eps` 1e-5 | `run.c`: `ss = Σx²/n + 1e-5; ss = 1/sqrt(ss)` |

Pada semua implementasi di atas ε berada **di dalam akar**. Pada vektor kecil \([10^{-4}; -2\cdot10^{-4}; 3\cdot10^{-4}; 0]\) pilihan ε mengubah hasil drastis (RMSNorm float32: ε = 1e-5 → 0,0316 untuk komponen pertama; 1e-6 → 0,0983; `None` → 0,2547) [dijalankan]. Jadi port JavaScript wajib memakai ε persis dari config.

**Post-LN vs pre-LN.**
$$\text{post-LN (2017): } x_{\ell+1}=\mathrm{LN}\big(x_\ell+F(x_\ell)\big),\qquad \text{pre-LN (GPT-2 dst.): } x_{\ell+1}=x_\ell+F\big(\mathrm{LN}(x_\ell)\big).$$
Pada post-LN, stream itu sendiri dinormalkan setiap sublayer, sehingga jalur identitas murni terputus. Xiong dkk. (ICML 2020) membuktikan dengan mean field theory bahwa saat inisialisasi, pada post-LN "the expected gradients of the parameters near the output layer are large", sehingga learning rate besar membuat training tidak stabil dan warmup diperlukan. Pada pre-LN gradien "well-behaved at initialization", dan mereka menunjukkan pre-LN tanpa warmup mencapai hasil sebanding dengan waktu training lebih singkat. Gambar mereka: saat jumlah lapis bertambah, norma gradien FFN terakhir tetap pada post-LN dan menurun pada pre-LN (nilai persis di gambar belum diverifikasi, §15). Wang dkk. (ACL 2019) menunjukkan pre-norm memungkinkan encoder dalam (30/25 lapis) yang mengungguli Transformer-Big/Base 6 lapis sebesar 0,4–2,4 BLEU, 1,6× lebih kecil dan 3× lebih cepat dilatih daripada Transformer-Big.

**Norm akhir.** Pada pre-LN, stream tidak pernah dinormalkan di jalur utama, jadi perlu satu norm sesudah blok terakhir sebelum unembedding. GPT-2: "an additional layer normalization was added after the final self-attention block" (`ln_f`).

**Variasi letak norm pada model terbuka (dibaca dari kode transformers 5.27.1).** Gemma 3: empat norm per blok (`input_layernorm`, `post_attention_layernorm`, `pre_feedforward_layernorm`, `post_feedforward_layernorm`), yaitu norm sebelum **dan** sesudah sublayer, di dalam cabang residual. OLMo 2: norm hanya pada **keluaran** sublayer (`x + Norm(Attn(x))`), dengan QK-norm. Kim dkk. (ICML 2025) menamai pola "norm di sekeliling sublayer" sebagai Peri-LN dan mencatat bahwa beberapa model terbuka sudah memakainya "silently".

**Catatan QK-norm (1–2 kalimat di halaman; isi attention milik M10).** QK-norm menormalkan q dan k sebelum dot product (Henry dkk., Findings EMNLP 2020). Qwen3 memakai RMSNorm per head (2 × head_dim parameter per lapis); Gemma 3 mengganti soft-capping Gemma 2 dengan QK-norm (FACTS-RISET M02).

**Miskonsepsi.** "Pre-LN selalu lebih baik": pre-LN membuat stream tumbuh tanpa batas dengan kedalaman, dan Sun dkk. (NeurIPS 2025, *The Curse of Depth*) mengaitkan pre-LN dengan temuan bahwa hampir separuh lapis LLM populer kurang efektif; mereka mengusulkan LayerNorm Scaling (skala varians keluaran norm dengan \(1/\sqrt{\text{kedalaman}}\)). Ini juga motivasi varian residual 2026.

### 2.3 Feed-forward network (`s-ffn`)

**Dua matriks, rasio 4.** Untuk setiap token secara terpisah:
$$\mathrm{FFN}(x)=W_2\,\phi(W_1x+b_1)+b_2,\qquad W_1\in\mathbb R^{d_{ff}\times d},\ W_2\in\mathbb R^{d\times d_{ff}}.$$
Transformer 2017 base: d = 512, \(d_{ff}\) = 2.048. GPT-2 small: 768 → 3.072. Parameter: \(2d\,d_{ff}+d_{ff}+d = 8d^2+5d\) untuk \(d_{ff}=4d\).

**Aktivasi.** ReLU \(\max(0,z)\) (2017) → GELU \(z\,\Phi(z)\) (Hendrycks & Gimpel 2016; GPT-2 memakai aproksimasi tanh `gelu_new`: \(0{,}5z(1+\tanh(\sqrt{2/\pi}(z+0{,}044715z^3)))\)) → SiLU \(z\,\sigma(z)\) di dalam gerbang (SwiGLU). Nilai uji (float64, dicek terhadap `F.gelu` dan `F.silu`): GELU(1) = 0,841345 (tanh 0,841192); GELU(−1) = −0,158655; SiLU(1) = 0,731059; SiLU(−1) = −0,268941; SiLU(−3) = −0,142278. Selisih maksimum GELU eksak vs tanh 4,73 × 10⁻⁴ di z ≈ ±2,70; selisihnya simetris karena kedua bentuk memenuhi GELU(−z) = GELU(z) − z (FACTS-RISET M04 menyebut −2,70).

**SwiGLU (Shazeer 2020).**
$$\mathrm{FFN}_{\mathrm{SwiGLU}}(x)=W_2\big(\mathrm{SiLU}(W_1x)\odot W_3x\big),\quad W_1,W_3\in\mathbb R^{d_{ff}\times d},\ W_2\in\mathbb R^{d\times d_{ff}},\ \text{tanpa bias}.$$
\(W_1\) = gate (`gate_proj`), \(W_3\) = up (`up_proj`), \(W_2\) = down (`down_proj`); HF `LlamaMLP.forward` = `down_proj(act_fn(gate_proj(x)) * up_proj(x))` [introspeksi]. Shazeer melaporkan GEGLU dan SwiGLU memberi perplexity terbaik di antara varian yang diuji. LLaMA (Touvron dkk. 2023) memakai SwiGLU "[PaLM]" dengan dimensi \(\tfrac23 4d\), bukan 4d.

**Bukti kesetaraan parameter (penurunan wajib).** FFN rasio 4 tanpa bias: \(2\cdot d\cdot 4d = 8d^2\). SwiGLU: \(3\cdot d\cdot d_{ff}\). Setarakan:
$$3d\,d_{ff}=8d^2\ \Rightarrow\ d_{ff}=\tfrac{8}{3}d=\tfrac23(4d).$$
FLOPs per token juga sama, karena FLOPs matmul = 2 × jumlah bobot (§2.6). Shazeer sendiri menulis: "To keep the number of parameters and the amount of computation constant, we reduce the number of hidden units \(d_{ff}\) … by a factor of 2/3". Contoh: d = 768 → \(d_{ff}\) = 2.048 tepat, \(3\cdot768\cdot2048 = 4.718.592 = 8\cdot768^2\). d = 4.096 → 10.922,67, tidak bulat; llama2.c membulatkan ke atas ke kelipatan `multiple_of`:
```python
hidden_dim = 4 * dim
hidden_dim = int(2 * hidden_dim / 3)
hidden_dim = multiple_of * ((hidden_dim + multiple_of - 1) // multiple_of)
```
(kode `FeedForward` llama2.c, dibaca 24 Des 2026). Hasil: d = 4.096, `multiple_of` 256 → 11.008 (rasio 2,6875); d = 64, `multiple_of` 4 → 172 (stories260K, `model_args.multiple_of = 4` di checkpoint). Model modern tidak lagi terikat 8/3: rasio \(d_{ff}/d\) dari config resmi = 2,667 (SmolLM2-135M), 2,6875 (OLMo-2-7B), 3,0 (Qwen3-0.6B, Qwen3-8B), 3,5 (Llama-3.1-8B, Mistral-7B-v0.3), 4,0 (Gemma 4 31B, GeGLU `gelu_pytorch_tanh`).

**Intuisi gerbang.** \(\mathrm{SiLU}(a)\cdot b\): bila \(a\ll0\), gerbang ≈ 0 dan neuron diam; bila \(a\gg0\), gerbang ≈ a dan neuron meneruskan \(a\cdot b\). Karena b linear, hasilnya bisa negatif. Nilai uji: (a, b) = (1, 1) → 0,731059; (−1, 2) → −0,537883; (2, −0,5) → −0,880797; (0, 5) → 0; (3, 3) → 8,573167; (−3, −3) → 0,426833.

**FFN sebagai memori key → value (Geva dkk., EMNLP 2021).** Tulis ulang FFN sebagai jumlah per neuron:
$$\mathrm{FFN}(x)=\sum_{j=1}^{d_{ff}} \underbrace{\phi(k_j\cdot x)}_{\text{koefisien memori}}\ v_j,\qquad k_j=\text{baris } j \text{ dari } W_1,\ v_j=\text{kolom } j \text{ dari } W_2.$$
Geva dkk.: setiap key berkorelasi dengan pola tekstual di data training, setiap value menginduksi distribusi atas vocabulary; "lower layers tend to capture shallow patterns, while upper layers learn more semantic ones"; value cenderung memusatkan probabilitas pada token yang muncul tepat sesudah pola itu. Mereka juga menulis bahwa FFN "constitute two-thirds of a transformer model's parameters": benar untuk parameter **non-embedding** (\(8d^2/12d^2 = 2/3\)); untuk GPT-2 small termasuk embedding angkanya 45,5%. Pada SwiGLU, koefisiennya \(\mathrm{SiLU}(w_{1,j}\cdot x)(w_{3,j}\cdot x)\) dan bisa negatif, sehingga neuron bisa menulis \(-v_j\). Geva dkk. (EMNLP 2022) melanjutkan: setiap pembaruan FFN bisa diurai menjadi "sub-updates" per vektor parameter, masing-masing "promoting concepts" yang sering bisa dibaca manusia.

**Bukti di stories260K [dijalankan, sidecar `ffn_neuron_260k`].** Aktivasi neuron j di lapis ℓ: \(a_j=\mathrm{SiLU}(w_{1,j}\cdot\hat x)(w_{3,j}\cdot\hat x)\), \(\hat x\) = RMSNorm FFN dari stream. Proyeksi value ke vocabulary: \(E\,(g_{\mathrm{final}}\odot w_{2,:,j})\) (E = tabel embedding = unembedding, karena tied). Skor `agree10` = fraksi 50 posisi teraktif yang token berikutnya masuk 10 besar proyeksi value (acak: 10/512 = 0,0195).

| Neuron | Konteks teratas (… **token** → berikutnya) | Value mendorong | agree10 |
|---|---|---|---|
| L0 n132 | "I f**ou**" → `nd` | `ou`, `9`, `se`, `nd` | 1,00 |
| L0 n140 | "a dog **named**" → ` S`/` T` | ` named`, ` upon`, ` S`, ` B`, ` M` | 0,84 |
| L2 n16 | "H**er**" → ` mom` | ` mom`, ` her`, ` c`, ` p`, ` friend` | 0,90 |
| L2 n160 | "wil**l**" → ` be` | ` f`, ` play`, ` be` | 0,70 |
| L3 n73 | "\"O**k**" → `ay` | `a`, `ay`, ` up` | 1,00 |
| L3 n14 | "remem**b**" → `er` | `et`, `er`, `ime` | 0,98 |
| L3 n133 | "brig**h**" → `t` | `t`, `n`, `f` | 1,00 |
| L4 n53 | "beauti**f**", "pic**t**" → `u` | `u`, `$`, `z` | 1,00 |

Statistik jujur untuk **semua** 860 neuron: median agree10 0,06, rata-rata 0,18, persentil 90 = 0,58; median per lapis 0,01 / 0,04 / 0,04 / 0,12 / 0,19 (lapis 0 → 4). Jumlah token input berbeda di 50 posisi teraktif (median per lapis): 2 / 4,5 / 7 / 8 / 9. Artinya: neuron lapis awal adalah detektor token tunggal; neuron lapis dalam merespons konteks yang lebih beragam dan value-nya lebih sering selaras dengan token berikutnya. **24 neuron di lab dipilih justru karena mudah dibaca** (agree10 tertinggi di antara neuron beraktivasi maksimum ≥ median lapisnya); halaman wajib menyebut bias seleksi ini.

**Kritik "knowledge neuron".** Dai dkk. (ACL 2022) mengusulkan "knowledge neurons" di FFN yang menyimpan fakta. Niu dkk. (ICLR 2024 Spotlight) berargumen bahwa modul MLP "do not store knowledge, but rather complex 'token expression patterns'", dan bahwa ROME gagal pada kriteria simetri dan sinonimi yang mereka usulkan. Hase dkk. (NeurIPS 2023) melaporkan perbedaan mengejutkan antara lokalisasi berbasis kausalitas dan keberhasilan knowledge editing. Pesan untuk halaman: "key → value" adalah **lensa yang berguna**, bukan bukti bahwa satu neuron = satu fakta. Superposition dan fitur milik M42.

**Miskonsepsi.** "FFN hanya MLP pelengkap": FFN adalah mayoritas parameter dan, pada stories260K, penyumbang terbesar logit token benar (§2.10).

### 2.4 Dropout (`s-dropout`)

**Definisi (dropout terbalik).** Saat training: \(y = m\odot x/(1-p)\), \(m_i\sim\mathrm{Bernoulli}(1-p)\); saat inferensi \(y=x\). Pembagian \(1-p\) menjaga \(\mathbb E[y]=x\). Contoh: p = 0,1, x = [1, 2, 3, 4], m = [1, 0, 1, 1] → y = [1,111; 0; 3,333; 4,444]. (`NN` mendapat dropout terbalik di Fase 0B, FOUNDATION-SPEC §3.2.)

**Tiga letak di Transformer.**
1. **Residual dropout** pada keluaran setiap sublayer sebelum ditambahkan: Vaswani dkk.: "We apply dropout to the output of each sub-layer, before it is added to the sub-layer input and normalized", plus pada jumlah embedding dan positional encoding; \(P_{drop}=0{,}1\) untuk model base.
2. **Attention dropout** pada matriks probabilitas attention: GPT-2 config `attn_pdrop` 0,1; llama2.c `attn_dropout` (atau `dropout_p` di SDPA).
3. **Embedding dropout**: GPT-2 `embd_pdrop` 0,1; llama2.c `h = self.dropout(h)` sesudah embedding. llama2.c juga memasang dropout sesudah `w2` di FFN dan sesudah `wo` (`resid_dropout`).

**Praktik LLM besar.** PaLM (Chowdhery dkk. 2022): "The model was trained without dropout, although dropout of 0.1 is used for finetuning in most cases." Liu, Bauer & Manning (Findings ACL 2025, *Drop Dropout on Single-Epoch Language Model Pretraining*) menguji BERT-base dan Pythia 160M/1,4B: tanpa dropout lebih baik pada pretraining satu epoch. Config model terbuka yang dibuka hari ini semuanya `attention_dropout: 0.0` (SmolLM2, Qwen3, Llama-3.1-8B, Mistral-7B-v0.3, OLMo-2-7B, DeepSeek-V3/V4-Flash, Qwen4, Gemma 4, gpt-oss; Phi-4-mini `resid_pdrop: 0.0`). Alasan yang lazim (aturan praktis): bila setiap token data hanya dilihat sekali, overfitting bukan masalah utama, dan dropout hanya membuang sinyal. Kontras: stories260K dilatih dengan `dropout=0.05` (README resmi `stories260K/readme.md` dan `model_args` di checkpoint).

**Miskonsepsi.** "Dropout aktif saat inferensi": tidak; `model.eval()` mematikannya. Lupa `eval()` adalah sumber umum keluaran yang berubah-ubah.

### 2.5 Masuk dan keluar (`s-masuk-keluar`)

**Masuk.** \(x_0[t] = E[\text{token}_t] + P[t]\) dengan \(E\in\mathbb R^{V\times d}\) dan, untuk GPT-2, tabel posisi terlatih \(P\in\mathbb R^{1024\times d}\) (`wpe`). Model gaya Llama tidak punya tabel posisi; posisi masuk lewat RoPE di dalam attention (M11). Vaswani dkk. mengalikan bobot embedding dengan \(\sqrt{d_{model}}\).

**Keluar.** \(h = \mathrm{Norm}_{final}(x_L)\), lalu \(\text{logits} = W_U h\) dengan \(W_U\in\mathbb R^{V\times d}\) (`lm_head`), lalu softmax (M03, M26). Karena ada norm akhir, logit hanya bergantung pada **arah** \(x_L\) (dan \(\gamma_{final}\)), bukan panjangnya.

**Weight tying.** \(W_U = E\) (Press & Wolf, EACL 2017; Inan dkk. 2016). Press & Wolf melaporkan tying menurunkan perplexity berbagai language model dan bisa memangkas model terjemahan hingga kurang dari separuh ukuran tanpa merugikan performa. Vaswani dkk. juga berbagi satu matriks antara dua embedding dan transformasi pre-softmax. Penghematan = \(Vd\): GPT-2 38.597.376 (31% total); bila Llama-3.1-8B di-tie, hemat 525.336.576 (6,5%). Karena itu tying lazim di model kecil (porsi embedding besar) dan jarang di model besar.

**Status tying per model (`tie_word_embeddings` di config.json, 24 Des 2026).** True: GPT-2 (bawaan `GPT2Config`, `lm_head` berbagi `wte`), stories260K (`vocab_size` positif di header; llama2.c `self.tok_embeddings.weight = self.output.weight`), SmolLM2-135M, Qwen3-0.6B, SmolLM3-3B, Phi-4-mini, Gemma 4 31B. False: Llama-3.1-8B, Mistral-7B-v0.3, Qwen3-8B, OLMo-2-1124-7B, DeepSeek-V3, DeepSeek-V4-Flash, Kimi K3, Qwen4-35B-A3B, gpt-oss-20b. Ini menjawab miskonsepsi "Weight tying selalu dipakai".

**Akibat tying yang terlihat di lab.** Jalur langsung embedding → unembedding memberi logit \(e_t\cdot e_{t'}\); untuk \(t'=t\) nilainya \(\|e_t\|^2\), biasanya terbesar. Maka di model tied, logit lens lapis awal menebak token input itu sendiri (stories260K: sesudah embedding, lapis 0, dan lapis 1, top-1 untuk prompt "…a time" tetap ` time`; baru sesudah lapis 2 berganti ke `,` dengan p 0,664).

### 2.6 Menghitung parameter, FLOPs, dan memori (`s-hitung-parameter`)

**GPT-2 per blok (penurunan wajib).** GPT-2 menggabungkan Q, K, V dalam satu matriks `c_attn`:
- Attention: \(W_{qkv}\in\mathbb R^{d\times3d}\) + bias \(3d\) + \(W_o\in\mathbb R^{d\times d}\) + bias \(d\) = \(3d^2+3d+d^2+d = 4d^2+4d\).
- FFN: \(W_{fc}\in\mathbb R^{d\times4d}\) + bias \(4d\) + \(W_{proj}\in\mathbb R^{4d\times d}\) + bias \(d\) = \(8d^2+5d\).
- Dua LayerNorm: \(2\times(\gamma+\beta) = 4d\).
- Satu blok: \(12d^2+13d\).

Untuk d = 768 (\(d^2\) = 589.824): attention 2.362.368; FFN 4.722.432; LayerNorm 3.072; blok 7.087.872. Model:
$$N = \underbrace{Vd}_{38.597.376} + \underbrace{Td}_{786.432} + 12\times\underbrace{(12d^2+13d)}_{7.087.872} + \underbrace{2d}_{1.536} = 124.439.808.$$
Angka ini cocok persis dengan penjumlahan shape tensor di `model.safetensors` resmi dan dengan `GPT2LMHeadModel(GPT2Config()).num_parameters()` [dijalankan]. Paper GPT-2 menulis 117M untuk model terkecil; README repositori `openai/gpt-2` menyatakan "our original parameter counts were wrong due to an error … you may have seen small referred to as 117M and medium referred to as 345M".

**Kaplan dkk. (2020) mendefinisikan N tanpa embedding:** \(N\approx 2d_{model}n_{layer}(2d_{attn}+d_{ff}) = 12\,n_{layer}d_{model}^2\) (bias dan suku kecil diabaikan). GPT-2 small: \(12\cdot12\cdot768^2 = 84.934.656\). Bandingkan `num_parameters(exclude_embeddings=True)` = 85.056.000 (mengecualikan `wte` dan `wpe`, tetapi bias dan LayerNorm ikut). Dua definisi berbeda; halaman harus menyebut mana yang dipakai.

**Gaya Llama per lapis.** Dengan h head query, \(h_{kv}\) head key/value, head_dim \(d_h\):
$$P_{attn}=d\,h\,d_h + 2\,d\,h_{kv}d_h + h\,d_h\,d,\qquad P_{FFN}=3\,d\,d_{ff},\qquad P_{norm}=2d\ (+2d_h\ \text{bila QK-norm per head}).$$
$$N = Vd\,(\times2\ \text{bila tidak tied}) + L\,(P_{attn}+P_{FFN}+P_{norm}) + d.$$
Contoh Llama-3.1-8B (d 4.096, h 32, \(h_{kv}\) 8, \(d_h\) 128, \(d_{ff}\) 14.336, V 128.256, L 32, untied): \(P_{attn}\) = 16.777.216 + 8.388.608 + 16.777.216 = 41.943.040; \(P_{FFN}\) = 176.160.768; \(P_{norm}\) = 8.192; per lapis 218.112.000; ×32 = 6.979.584.000; embedding ×2 = 1.050.673.152; norm akhir 4.096 → **8.030.261.248**, sama persis dengan `safetensors.total` API HF. Tabel lengkap 8 model di §3 dan sidecar `preset_model`.

**FLOPs forward per token (penurunan wajib).** Perkalian vektor \(1\times n\) dengan matriks \(n\times m\) = \(nm\) perkalian + \(nm\) penjumlahan ≈ \(2nm\) FLOPs. Maka setiap bobot matriks menyumbang 2 FLOPs per token:
$$C_{\text{token}} \approx \underbrace{2\sum(\text{bobot matmul per lapis})\cdot L}_{\text{linear}} + \underbrace{4\,L\,T_{ctx}\,d_{attn}}_{QK^\top \text{ dan } AV} + \underbrace{2\,d\,V}_{\text{unembedding}}.$$
Suku attention: skor \(q\cdot k\) dengan \(T_{ctx}\) key = \(2T_{ctx}d_{attn}\), lalu penjumlahan berbobot value = \(2T_{ctx}d_{attn}\). Kaplan dkk. (pers. 2.2): \(C_{forward}\approx 2N + 2n_{layer}n_{ctx}d_{model}\), tanpa unembedding; suku attention mereka setara dengan rata-rata konteks causal \(n_{ctx}/2\) dalam rumus di atas (pengamatan kita, bukan kutipan). Untuk GPT-2 small, suku FFN = \(2\cdot8d^2\) = 9.437.184 FLOPs per token per lapis dan suku proyeksi attention = \(2\cdot4d^2\) = 4.718.592.

Verifikasi [dijalankan] dengan `torch.utils.flop_counter.FlopCounterMode` pada `GPT2LMHeadModel` (bobot acak, batch 1):

| T | Total FLOPs | linear (`addmm`) | `lm_head` (`mm`) | attention (`bmm`) | per token |
|---|---|---|---|---|---|
| 128 | 32.228.179.968 | 21.743.271.936 (67,5%) | 9.880.928.256 (30,7%) | 603.979.776 (1,9%) | 251.782.656 |
| 1.024 | 291.648.307.200 | 173.946.175.488 (59,6%) | 79.047.426.048 (27,1%) | 38.654.705.664 (13,3%) | 284.812.800 |

Semua angka sama persis dengan rumus \(T\cdot L\cdot 24d^2 + T\cdot 2dV + L\cdot 4T^2d\). Kaplan per token (T = 1.024): 188.743.680 tanpa unembedding. Pelajaran: (1) pada model kecil dengan vocabulary besar, unembedding memakan hampir sepertiga FLOPs; (2) penghitung FLOPs PyTorch menghitung attention penuh T×T walaupun separuhnya dimask; (3) bias, LayerNorm, GELU, dan softmax tidak dihitung (bukan matmul). Aturan praktis: training ≈ 3 × forward ≈ 6N FLOPs per token; rinciannya milik M16.

**Memori bobot.** Byte = N × byte per parameter (fp32 4, bf16 2, int8 1, int4 0,5). GPT-2 small fp32: 497.759.232 byte ≈ 474,7 MiB; bf16 ≈ 237,4 MiB. Llama-3.1-8B bf16: 16.060.522.496 byte ≈ 14,96 GiB; int4 ≈ 3,74 GiB (belum termasuk skala kuantisasi, M38). Memori aktivasi dan KV cache milik M16 dan M17; di sini cukup: stream satu token = d angka per lapis.

**Tiga jebakan hitung (diverifikasi hari ini).** (1) GPT-2: 160 tensor di `model.safetensors`, 137.022.720 elemen, termasuk 12 buffer `h.N.attn.bias` berbentuk [1, 1, 1024, 1024] (`get_safetensors_metadata` melaporkan `parameter_count={'F32': 137022720}`). (2) Qwen3-0.6B: 751.632.384 tersimpan vs 596.049.920 unik. (3) stories260K `.pt`: 48 tensor, 292.800 elemen vs 260.032 parameter. Ditambah jebakan definisi: hitung dengan atau tanpa embedding (Kaplan) dan hitung tied sekali atau dua kali.

### 2.7 Tiga keluarga arsitektur (`s-tiga-keluarga`)

| Keluarga | Blok | Mask self-attention | Contoh | Objektif (M14) |
|---|---|---|---|---|
| Encoder-only | self-attention + FFN | penuh (dua arah) | BERT (post-LN: HF `BertSelfOutput` = `LayerNorm(hidden + input)`) | masked LM |
| Decoder-only | self-attention bermask + FFN | causal (segitiga bawah) | GPT-2, Llama, semua flagship 2026 | next-token |
| Encoder–decoder | encoder: seperti encoder-only; decoder: self-attention causal + **cross-attention** ke keluaran encoder + FFN (3 sublayer, 3 norm) | encoder penuh; decoder causal; cross penuh \(T_{dec}\times T_{enc}\) | Transformer 2017, T5 (HF `T5LayerNorm`: RMS tanpa rata-rata dan bias; `T5LayerFF`: \(x+\text{dropout}(\mathrm{FF}(\mathrm{Norm}(x)))\), jadi pre-norm) | seq2seq |

Dari sisi **blok**, encoder dan decoder-only hampir identik; bedanya hanya mask. `torch.nn.TransformerEncoderLayer` dengan `norm_first=True` dan mask causal persis sama dengan blok decoder-only pre-LN buatan sendiri (selisih maksimum 3,6 × 10⁻⁷) [dijalankan]. Perhatikan bawaannya: `norm_first=False` (post-LN), `activation=relu`, `dropout=0.1`, `dim_feedforward=2048`. Mengapa decoder-only menang milik M14.

### 2.8 Blok modern: empat generasi (`s-blok-modern`)

Tabel baris demi baris ada di §3.4 (dasar G1 dan G8). Ringkasan evolusi:
1. **Transformer 2017:** post-LN, ReLU, \(d_{ff}=4d\), bias di mana-mana, posisi sinusoidal, dropout 0,1, embedding dibagi tiga.
2. **GPT-2 2019:** pre-LN + norm akhir, GELU tanh, posisi terlatih 1.024, inisialisasi residual \(1/\sqrt N\), dropout 0,1, tied.
3. **Gaya Llama 2023–2025:** pre-RMSNorm (ε 1e-5 atau 1e-6), RoPE (M11), SwiGLU atau GeGLU (rasio 2,67–4), GQA (M17), tanpa bias, dropout 0, tied hanya di model kecil; kadang QK-norm (Qwen3, OLMo 2), norm di sekeliling sublayer (Gemma 3, OLMo 2), logit soft-capping (Gemma 4 `final_logit_softcapping: 30`, dicek di config hari ini; Mistral Large 4 menurut pramuka S2 §1).
4. **Flagship terbuka akhir 2026:** mixer urutan hibrida (linear attention Gated DeltaNet/KDA berselang dengan attention penuh, atau attention jarang terindeks; M18), MoE sangat jarang menggantikan FFN (M19), RMSNorm tetap, dan jalur residual yang tidak lagi polos (§2.9).

### 2.9 Jalur residual 2026 (`s-residual-2026`)

**Hyper-Connections (HC; Zhu dkk., arXiv 2409.19606).** Stream dilebarkan dari d menjadi \(n\times d\) (n = expansion rate). Rumus satu lapis (pers. 3 di paper mHC):
$$\mathbf x_{l+1}=\mathcal H^{res}_l\,\mathbf x_l+\mathcal H^{post\top}_l\,\mathcal F\big(\mathcal H^{pre}_l\mathbf x_l,\ \mathcal W_l\big),$$
\(\mathcal H^{res}_l\in\mathbb R^{n\times n}\) mencampur cabang, \(\mathcal H^{pre}_l\in\mathbb R^{1\times n}\) mengumpulkan n cabang menjadi input sublayer, \(\mathcal H^{post}_l\in\mathbb R^{1\times n}\) menyebar keluaran kembali. Residual biasa adalah kasus n = 1, semua H = 1.

**mHC (Xie dkk., DeepSeek; arXiv 2512.24880, v1 31 Des 2025, v2 5 Jan 2026).** Masalah HC menurut penulis: perkalian \(\prod\mathcal H^{res}\) tidak menjaga rata-rata fitur sehingga sinyal bisa membesar atau mengecil tanpa batas. Solusi: proyeksikan \(\mathcal H^{res}_l\) ke **Birkhoff polytope** (matriks doubly stochastic: entri non-negatif, setiap baris dan kolom berjumlah 1) dengan algoritma Sinkhorn–Knopp. Karena itu \(\mathcal H^{res}\mathbf x\) adalah kombinasi konveks, rata-rata fitur terjaga, dan perkalian matriks doubly stochastic tetap doubly stochastic. Klaim penulis: overhead waktu tambahan hanya 6,7% untuk n = 4 (training internal skala besar). Contoh Sinkhorn yang bisa dihitung tangan: \(A=\begin{pmatrix}2&1\\1&1\end{pmatrix}\) → normalisasi baris → kolom → baris … konvergen ke \(\begin{pmatrix}0{,}5858&0{,}4142\\0{,}4142&0{,}5858\end{pmatrix}\) (penskalaan diagonal menjaga rasio silang \(A_{11}A_{22}/(A_{12}A_{21})=2\), sehingga \(p/(1-p)=\sqrt2\), \(p=0{,}585786\)). Pemakai: DeepSeek-V4 (abstrak menyebut mHC; config V4-Flash `hc_mult: 4`, `hc_sinkhorn_iters: 20`, `hc_eps: 1e-06`). Paper Qwen3.8-Next mencatat mHC memakai gerbang sigmoid untuk suku yang bergantung data.

**Attention Residuals (AttnRes; Kimi Team, arXiv 2603.15031, 16 Mar 2026).** Gagasan: residual biasa menjumlahkan semua keluaran lapis dengan bobot 1, yang menurut penulis "causes uncontrolled hidden-state growth with depth, progressively diluting each layer's contribution" (PreNorm dilution). AttnRes mengganti jumlah itu dengan **softmax attention di sepanjang kedalaman**. Rumus (laporan teknis Kimi K3 §2.2, pers. 8–9): untuk lapis l, pseudo-query \(\mathbf q_l=\mathbf w_l\in\mathbb R^d\) (parameter terlatih, satu vektor per lapis); key = value = \(\mathbf h_1\) (embedding token) untuk i = 0 dan \(f_i(\mathbf h_i)\) (keluaran lapis i) untuk \(1\le i\le l-1\);
$$\phi(\mathbf q,\mathbf k)=\exp\big(\mathbf q^\top\mathrm{RMSNorm}(\mathbf k)\big),\qquad \alpha_{i\to l}=\frac{\phi(\mathbf q_l,\mathbf k_i)}{\sum_{j=0}^{l-1}\phi(\mathbf q_l,\mathbf k_j)},\qquad \mathbf h_l=\sum_{i=0}^{l-1}\alpha_{i\to l}\,\mathbf v_i.$$
RMSNorm di dalam \(\phi\) mencegah lapis berkeluaran besar mendominasi bobot. **Block AttnRes**: L lapis dibagi N blok berisi S = L/N lapis; di dalam blok keluaran dijumlahkan (\(\mathbf b_n=\sum_{j\in\mathcal B_n}f_j(\mathbf h_j)\), \(\mathbf b_0=\mathbf h_1\)); attention hanya atas N ringkasan blok, sehingga memori turun dari O(Ld) ke O(Nd). Klaim penulis: Block AttnRes menyamai loss baseline yang dilatih dengan compute 1,25× lebih besar; overhead latensi inferensi < 2%; diuji pada Kimi Linear 48B total / 3B aktif dengan 1,4T token. Pemakai: Kimi K3 (laporan teknis arXiv 2607.24653 memakai Block AttnRes; config `attn_res_block_size: 12`). K3 mengklaim KDA + AttnRes + Stable LatentMoE + perbaikan data dan resep bersama-sama memberi efisiensi scaling ±2,5× Kimi K2; kontribusi AttnRes sendiri tidak dipisahkan dalam kalimat itu.

**Gated Residual (GR; Qiu dkk., Qwen, arXiv 2608.30320, 31 Agu 2026).** Paper arsitektur Qwen3.8-Flash-Next: "The residual stream is widened to four branches and read through an elementwise gate". Dibanding HC/mHC: bobot baca (read) diperhalus menjadi satu bobot per cabang **per kanal**, bobot tulis tetap skalar per cabang, dan operator pencampur cabang \(\mathcal H^{res}\) dibuang demi efisiensi memori; operator = suku statis + suku bergantung data \(\lambda\odot\phi(\bar R W)\), dan gerbang sigmoid lebih baik daripada tanh. Ablasi Tabel 5 (MoE 25B-A3B, 560B token, \(n_r=4\)): loss pre-norm 1,617 (rata-rata benchmark 50,91); mHC statis 1,596 (52,49); mHC dinamis 1,594 (54,47); GR 1,590 (54,66). Pemakai: Qwen4-35B-A3B (model card: "Gated Residual: Number of Branches: 4, Bottleneck Rank: 256"; config `hc_count: 4`, `hc_lowrank: 256`).

**Cara mengajarkannya.** Satu gambar tiga panel: (a) residual polos = jumlah dengan bobot 1; (b) mHC/GR = stream lebar n cabang dengan bobot baca/tulis/campur; (c) AttnRes = attention atas keluaran lapis-lapis sebelumnya. Tekankan: ini pengetahuan Desember 2026 yang paling mudah berubah; klaim angka adalah klaim penulis.

### 2.10 Apa yang berubah sepanjang kedalaman (`s-sepanjang-kedalaman`)

**Direct logit attribution (DLA).** Dengan RMSNorm akhir, skala \(s=\sqrt{\overline{x_L^2}+\epsilon}\) dihitung dari stream lengkap; bila s dibekukan, logit token t adalah fungsi linear dari stream, sehingga
$$\text{logit}_t = \sum_{c\,\in\,\{\text{emb}, a_0, m_0, \dots\}} \Big(\frac{g_{final}\odot c}{s}\Big)\cdot E[t].$$
Untuk LayerNorm (GPT-2), setiap komponen juga dikurangi rata-ratanya sendiri dan \(\beta\) menjadi suku tetap; tetap linear bila σ dibekukan. Pemeriksaan: jumlah 11 suku = logit asli, galat maksimum 7,6 × 10⁻⁶ (float32) [dijalankan].

**stories260K, 120 cerita korpus (23.992 posisi) [dijalankan].**

| Komponen | emb | attn0 | mlp0 | attn1 | mlp1 | attn2 | mlp2 | attn3 | mlp3 | attn4 | mlp4 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Norma keluaran rata-rata | 1,99 | 1,29 | 1,67 | 1,17 | 2,20 | 1,32 | 2,86 | 2,03 | 4,06 | 2,59 | 6,18 |
| DLA ke token benar (rata-rata) | 0,70 | 0,71 | 0,96 | 0,33 | 1,32 | 0,54 | 1,78 | 0,66 | 2,83 | 0,74 | 4,27 |
| Loss bila dinolkan (dasar 1,2815) | — | 1,596 | 1,989 | 1,711 | 2,078 | 1,431 | 1,819 | 1,503 | 1,894 | 1,502 | 2,022 |

(Baris pertama kolom emb = norma embedding.) Dari total DLA ±14,83: FFN 11,16 (75%), attention 2,97 (20%), embedding 0,70 (5%). Di setiap lapis, mematikan FFN merusak lebih banyak daripada mematikan attention. Sublayer paling penting menurut ablasi: mlp1, mlp4, mlp0; paling tidak penting: attn2. Peringatan: DLA hanya mengukur efek **langsung**; attention lapis awal penting secara tidak langsung (menyiapkan informasi untuk FFN berikutnya). Ini pratinjau M41, bukan klaim umum untuk semua LLM.

**Satu prompt, satu token (vektor uji lab).** Prompt "Once upon a time" (ids [1, 403, 407, 261, 378]) → P(`,`) = 0,9688, logit 17,799 = emb 0,428 + attn0 0,513 + mlp0 1,387 + attn1 0,201 + mlp1 3,003 + attn2 0,786 + mlp2 1,965 + attn3 1,119 + mlp3 4,175 + attn4 −0,249 + mlp4 4,472. Ablasi: mematikan mlp0 menjatuhkan P(`,`) ke 0,039 (top-1 berganti ` a`, 0,392); mlp3 → 0,606; mlp4 → 0,796; sublayer lain mengubahnya < 0,06 (attn1, attn2, attn4 malah sedikit menaikkannya). Norma stream di posisi terakhir: 2,736 → 4,019 → 5,484 → 7,332 → 10,628 → 12,686.

**GPT-2 small, bobot resmi (4 kalimat Inggris, 77 posisi selain posisi 0) [dijalankan].** Norma stream rata-rata: 5,06 (embedding) → 55,9 sesudah blok 0 → 57,7 → 62,5 → 68,2 → 73,9 → 80,7 → 90,5 → 104,5 → 126,5 → 157,8 → 243,0 → 438,4 (sebelum `ln_f`). Posisi 0 berbeda jauh: 10,2 → 130,9 → 634 → 2.569 → … → 3.115 (blok 10), lalu 376 di akhir. Ini mirip fenomena "massive activations" yang dilaporkan Sun dkk. (COLM 2024); dimensi mana yang membesar tidak kami periksa, dan pembahasannya milik M41/M42. Norma keluaran FFN > attention di 10 dari 12 blok (blok 1–10); pengecualian blok 0 (attention 31,4 vs FFN 31,1) dan blok 11 (230,2 vs 83,1). Logit lens (terapkan `ln_f` + `lm_head` pada stream setiap lapis; metode milik M41) pada "The capital of France is Paris. The capital of Japan is Tokyo. The capital of Italy is": top-1 lapis 1–7 adalah kata fungsi (" not", " also", " now"); " Rome" pertama kali top-1 sesudah blok 8 (p 0,158), 0,764 sesudah blok 9, 0,561 sesudah blok 10, turun ke 0,346 sesudah blok 11 (" Milan" 0,533), dan 0,443 di keluaran akhir. Prediksi dibangun bertahap dan bisa naik-turun.

**Pesan untuk halaman.** (1) Stream tumbuh; norm membuat setiap sublayer tetap membaca skala yang wajar. (2) Kontribusi lapis tidak sama; beberapa sublayer jauh lebih penting. (3) Jawaban "ditemukan" di lapis tengah lalu dipoles; ini membuka jalan ke M41.

## 3. Detail arsitektur & layer

### 3.1 GPT-2 small per tensor (dari `model.safetensors` resmi, 160 tensor; T = panjang input)

| Nama tensor | Operasi | Hyperparameter | Shape keluaran | Parameter |
|---|---|---|---|---|
| `wte.weight` (50257, 768) | lookup token | V 50.257, d 768 | (B, T, 768) | 38.597.376 |
| `wpe.weight` (1024, 768) | lookup posisi, ditambahkan | n_positions 1.024 | (B, T, 768) | 786.432 |
| per blok ×12: `ln_1.weight`, `ln_1.bias` | LayerNorm pre-attention | eps 1e-5 | (B, T, 768) | 1.536 |
| `attn.c_attn.weight` (768, 2304) + `.bias` (2304) | Conv1D → Q, K, V | 12 head × 64 | (B, T, 2304) | 1.771.776 |
| `attn.c_proj.weight` (768, 768) + `.bias` | proyeksi keluaran attention | — | (B, T, 768) | 590.592 |
| `attn.bias` (1, 1, 1024, 1024) | **buffer** mask causal, bukan parameter | — | — | 0 (1.048.576 elemen tersimpan) |
| (tambah ke stream) | \(x + a\) | — | (B, T, 768) | 0 |
| `ln_2.weight`, `ln_2.bias` | LayerNorm pre-FFN | eps 1e-5 | (B, T, 768) | 1.536 |
| `mlp.c_fc.weight` (768, 3072) + `.bias` | Conv1D naik + GELU tanh | \(d_{ff}\) 3.072 | (B, T, 3072) | 2.362.368 |
| `mlp.c_proj.weight` (3072, 768) + `.bias` | Conv1D turun | — | (B, T, 768) | 2.360.064 |
| (tambah ke stream) | \(x + m\) | — | (B, T, 768) | 0 |
| subtotal satu blok | | | | 7.087.872 |
| `ln_f.weight`, `ln_f.bias` | LayerNorm akhir | eps 1e-5 | (B, T, 768) | 1.536 |
| `lm_head` (tidak ada di berkas) | Linear 768 → 50.257, berbagi `wte` | tied | (B, T, 50257) | 0 |
| **Total** | | | | **124.439.808** |

Catatan bentuk: `Conv1D` HF menyimpan bobot sebagai (in, out); `nn.Linear` sebagai (out, in). Saat menyalin ke implementasi sendiri, transpos dulu (dicek di §4.2).

### 3.2 stories260K per tensor (header `stories260K.bin`; nama mengikuti `state_dict` llama2.c)

| Nama | Operasi | Hyperparameter | Shape keluaran | Parameter |
|---|---|---|---|---|
| `tok_embeddings.weight` (512, 64) | lookup | V 512, d 64 | (T, 64) | 32.768 |
| per lapis ×5: `attention_norm.weight` | RMSNorm | eps 1e-5 | (T, 64) | 64 |
| `attention.wq` (64, 64) | Q | 8 head × 8 | (T, 64) | 4.096 |
| `attention.wk`, `attention.wv` (32, 64) | K, V | 4 KV head (GQA, 2 head berbagi) | (T, 32) | 2.048 + 2.048 |
| RoPE + attention causal | rotasi pasangan, softmax | θ 10.000, skala \(1/\sqrt8\) | (T, 64) | 0 |
| `attention.wo` (64, 64) | proyeksi | — | (T, 64) | 4.096 |
| `ffn_norm.weight` | RMSNorm | eps 1e-5 | (T, 64) | 64 |
| `feed_forward.w1`, `w3` (172, 64) | gate, up | \(d_{ff}\) 172 (rasio 2,6875) | (T, 172) | 11.008 + 11.008 |
| `feed_forward.w2` (64, 172) | down | — | (T, 64) | 11.008 |
| subtotal satu lapis | | | | 45.440 |
| `norm.weight` | RMSNorm akhir | — | (T, 64) | 64 |
| `output.weight` | = `tok_embeddings.weight` (tied) | — | (T, 512) | 0 (tersimpan lagi di `.pt`) |
| **Total** | | | | **260.032** |

Porsi: embedding 12,6%, attention 23,6%, FFN 63,5%, norm 0,27%. Berkas `.bin`: 28 byte header (7 × int32) + 264.128 float32, termasuk 4.096 float tabel `freq_cis` warisan yang tidak dipakai (R01 §3a). Urutan blok float: embedding, `rms_att`(5), `wq`(5), `wk`(5), `wv`(5), `wo`(5), `rms_ffn`(5), `w1`(5), `w2`(5), `w3`(5), `rms_final`, `freq_cis_real`, `freq_cis_imag`.

**Tokenizer `tok512.bin` (ditambahkan verifikator; forward numpy independen dengan encoder ini mereproduksi semua id dan logit §7.3).** Format: int32 `max_token_length`, lalu untuk setiap 512 token: float32 skor, int32 panjang, byte UTF-8. Encode gaya llama2.c `run.c` untuk teks ASCII: id BOS 1, lalu token spasi " " sebagai dummy prefix bila teks tidak kosong, lalu satu token per karakter, lalu ulangi: gabungkan pasangan bertetangga yang hasil gabungannya ada di vocabulary dengan skor tertinggi, sampai tidak ada pasangan lagi. Id 1 didekode sebagai `\n<s>\n`. Vektor uji: "Once upon a time" → [1, 403, 407, 261, 378]; "Tom had a red ball" → [1, 274, 287, 381, 261, 352, 266, 268, 388]; "Lily and Ben went to the park" → [1, 317, 269, 368, 302, 263, 377, 267, 265, 282, 295, 433].

### 3.3 Blok gaya Llama: Llama-3.1-8B per tensor (nama kelas HF Llama, shape dari config resmi)

| Nama | Operasi | Shape bobot | Shape keluaran | Parameter |
|---|---|---|---|---|
| `model.embed_tokens.weight` | lookup | (128256, 4096) | (B, T, 4096) | 525.336.576 |
| per lapis ×32: `input_layernorm.weight` | RMSNorm | (4096) | (B, T, 4096) | 4.096 |
| `self_attn.q_proj` | Q, 32 head × 128 | (4096, 4096) | (B, T, 4096) | 16.777.216 |
| `self_attn.k_proj`, `v_proj` | K, V, 8 KV head × 128 | (1024, 4096) | (B, T, 1024) | 4.194.304 + 4.194.304 |
| RoPE + attention (GQA) | θ 500.000 (M11, M17) | — | (B, T, 4096) | 0 |
| `self_attn.o_proj` | proyeksi | (4096, 4096) | (B, T, 4096) | 16.777.216 |
| `post_attention_layernorm.weight` | RMSNorm pre-FFN | (4096) | (B, T, 4096) | 4.096 |
| `mlp.gate_proj`, `mlp.up_proj` | gate, up (SiLU) | (14336, 4096) | (B, T, 14336) | 58.720.256 × 2 |
| `mlp.down_proj` | down | (4096, 14336) | (B, T, 4096) | 58.720.256 |
| subtotal satu lapis | | | | 218.112.000 |
| `model.norm.weight` | RMSNorm akhir | (4096) | (B, T, 4096) | 4.096 |
| `lm_head.weight` | unembedding, **tidak** tied | (128256, 4096) | (B, T, 128256) | 525.336.576 |
| **Total** | | | | **8.030.261.248** |

Nama `post_attention_layernorm` menyesatkan: di Llama ia adalah norm **sebelum** FFN (pre-norm), bukan sesudah attention seperti di OLMo 2 atau Gemma 3 (§2.2).

### 3.4 Evolusi blok baris demi baris (bahan G1 dan G8)

| Komponen | Transformer 2017 (base) | GPT-2 2019 (small) | Gaya Llama 2023–2025 | Flagship terbuka akhir 2026 |
|---|---|---|---|---|
| Mixer urutan | MHA 8 head, encoder–decoder | MHA 12 head, causal | GQA (Llama-3.1-8B 32/8), kadang sliding window | hibrida: linear attention (Gated DeltaNet/KDA) berselang dengan attention penuh, atau attention jarang terindeks (M18) |
| Posisi | sinusoidal ditambahkan ke embedding | tabel terlatih 1.024 | RoPE di q, k (M11) | RoPE parsial; sebagian lapis tanpa posisi (S2 §1) |
| Letak norm | post-LN \(\mathrm{LN}(x+F(x))\) | pre-LN + `ln_f` | pre-norm; Gemma 3 norm di sekeliling sublayer; OLMo 2 norm di keluaran sublayer | pre-norm RMSNorm |
| Jenis norm (ε) | LayerNorm | LayerNorm 1e-5 | RMSNorm 1e-5 atau 1e-6 | RMSNorm 1e-6 (DeepSeek-V4-Flash, Qwen4), 1e-5 (Kimi K3) |
| QK-norm | tidak | tidak | Qwen3, OLMo 2, Gemma 3 | sebagian model (mis. MiniMax-M3 menurut S2 §1) |
| FFN | ReLU, \(d_{ff}=4d\) (2.048) | GELU tanh, 4d (3.072) | SwiGLU/GeGLU, rasio 2,67–4 | MoE sangat jarang (M19); pada sebagian model beberapa lapis awal tetap FFN padat (S2 §2B) |
| Bias | ya | ya | tidak | tidak |
| Dropout | 0,1 | 0,1 (`*_pdrop`) | 0 | 0 |
| Tying | ya (×\(\sqrt{d}\)) | ya | model kecil ya, besar tidak | tidak (DeepSeek-V4-Flash, Kimi K3, Qwen4) |
| Jalur residual | \(x+F\), lalu LN | \(x+F(\mathrm{LN}(x))\) | sama | polos, atau mHC (DeepSeek-V4), Block AttnRes (Kimi K3), Gated Residual 4 cabang (Qwen4) |
| Pengatur logit | — | — | soft-capping (Gemma 4: 30) | — |
| Angka contoh | 65M parameter (base) | 124.439.808 | 8.030.261.248 | ratusan miliar–triliunan total (FACTS §4) |

### 3.5 Delapan preset yang cocok persis (rumus §2.6 vs angka resmi)

| Preset | d | L | h / \(h_{kv}\) | \(d_{ff}\) (rasio) | V | tied | ε | Total rumus = resmi | Embedding (+ unemb.) | Attention | FFN |
|---|---|---|---|---|---|---|---|---|---|---|---|
| GPT-2 small | 768 | 12 | 12/12 | 3.072 (4,0) | 50.257 | ya | 1e-5 | 124.439.808 | 31,0% (+0,6% posisi) | 22,8% | 45,5% |
| stories260K | 64 | 5 | 8/4 | 172 (2,69) | 512 | ya | 1e-5 | 260.032 | 12,6% | 23,6% | 63,5% |
| SmolLM2-135M | 576 | 30 | 9/3 | 1.536 (2,67) | 49.152 | ya | 1e-5 | 134.515.008 | 21,0% | 19,7% | 59,2% |
| Qwen3-0.6B | 1.024 | 28 | 16/8 (\(d_h\) 128) | 3.072 (3,0) | 151.936 | ya* | 1e-6 | 596.049.920* | 26,1% | 29,6% | 44,3% |
| Llama-3.1-8B | 4.096 | 32 | 32/8 | 14.336 (3,5) | 128.256 | tidak | 1e-5 | 8.030.261.248 | 6,5% + 6,5% | 16,7% | 70,2% |
| Mistral-7B-v0.3 | 4.096 | 32 | 32/8 | 14.336 (3,5) | 32.768 | tidak | 1e-5 | 7.248.023.552 | 1,9% + 1,9% | 18,5% | 77,8% |
| OLMo-2-1124-7B | 4.096 | 32 | 32/32 | 11.008 (2,69) | 100.352 | tidak | 1e-6 | 7.298.617.344 | 5,6% + 5,6% | 29,4% | 59,3% |
| Qwen3-8B | 4.096 | 36 | 32/8 (\(d_h\) 128) | 12.288 (3,0) | 151.936 | tidak | 1e-6 | 8.190.735.360 | 7,6% + 7,6% | 18,4% | 66,4% |

\* Qwen3-0.6B: `safetensors.total` = 751.632.384 karena `lm_head` disimpan terpisah; angka resmi untuk parameter unik = 596.049.920. Sumber: `config.json` dan `https://huggingface.co/api/models/<repo>` (24 Des 2026); Llama config dibaca dari mirror `unsloth/Meta-Llama-3.1-8B` karena repo resmi gated, total dari API repo resmi. Di semua preset FFN adalah bagian terbesar; attention tidak pernah terbesar.

## 4. Kode terverifikasi & referensi fungsi

Lingkungan: `.work/venv` Python 3.12, torch 2.16.0+cpu, transformers 5.27.1, safetensors 0.8.0, huggingface_hub 2.8.0 (FACTS §2). Skrip lengkap ada di `.work/scratch/riset-M12/py/`.

### 4.1 LayerNorm dan RMSNorm dari rumus — [dijalankan]
```python
import torch
def layer_norm(x, g, b, eps=1e-5):
    mu = x.mean(-1, keepdim=True)
    var = ((x - mu) ** 2).mean(-1, keepdim=True)          # penaksir bias (correction=0)
    return g * (x - mu) / torch.sqrt(var + eps) + b       # eps DI DALAM akar
def rms_norm(x, g, eps=1e-5):
    return g * x / torch.sqrt((x * x).mean(-1, keepdim=True) + eps)
x = torch.tensor([1., 2., 3., 4.], dtype=torch.float64)
print(layer_norm(x, 1, 0))   # tensor([-1.3416, -0.4472,  0.4472,  1.3416])
print(rms_norm(x, 1))        # tensor([0.3651, 0.7303, 1.0954, 1.4606])
# sama dengan torch.nn.LayerNorm(4, eps=1e-5) dan torch.nn.RMSNorm(4, eps=1e-5) sampai 1e-12
```

### 4.2 Blok pre-LN dari nol, dicocokkan dengan dua implementasi acuan — [dijalankan]
```python
import torch, torch.nn as nn, torch.nn.functional as F
class MLP(nn.Module):                       # GPT-2: d -> 4d -> d, GELU tanh
    def __init__(s, d, dff): super().__init__(); s.fc = nn.Linear(d, dff); s.proj = nn.Linear(dff, d)
    def forward(s, x): return s.proj(F.gelu(s.fc(x), approximate="tanh"))
class Block(nn.Module):                     # x = x + attn(ln1(x)); x = x + mlp(ln2(x))
    def __init__(s, d, h, dff):
        super().__init__(); s.h = h
        s.ln1, s.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        s.qkv, s.o, s.mlp = nn.Linear(d, 3 * d), nn.Linear(d, d), MLP(d, dff)
    def attn(s, x):
        B, T, d = x.shape
        q, k, v = (t.view(B, T, s.h, d // s.h).transpose(1, 2) for t in s.qkv(x).split(d, -1))
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return s.o(y.transpose(1, 2).reshape(B, T, d))
    def forward(s, x):
        x = x + s.attn(s.ln1(x))            # stream tidak diganti, hanya ditambahi
        return x + s.mlp(s.ln2(x))
# Salin bobot dari transformers GPT2Block (Conv1D (in,out) -> Linear (out,in): .T) lalu bandingkan.
```
Keluaran nyata (d 64, h 4, \(d_{ff}\) 256, T 10, bobot acak σ 0,2):
```text
GPT2Block(+mask causal 4D) vs Block dari nol: max|diff| = 3.814697265625e-06
GPT2Block(tanpa attention_mask) vs Block dua arah: max|diff| = 4.76837158203125e-06 | vs Block causal: 12.345785140991211
TransformerEncoderLayer(norm_first=True, causal) vs Block dari nol: max|diff| = 3.5762786865234375e-07
LlamaMLP vs SwiGLU dari nol: 0.0 | LlamaRMSNorm vs RMSNorm dari nol: 0.0 | nn.RMSNorm(eps=1e-5) vs dari nol: 0.0
params mine 49984 ref 49984 12d^2+13d (dff=4d) 49984
```
Temuan: di transformers 5.27.1, mask causal GPT-2 dibuat di level model; `GPT2Block` yang dipanggil sendiri tanpa `attention_mask` melakukan attention dua arah pada backend `eager` (dan bila `config._attn_implementation` belum di-set, seperti di skrip ini). Dengan `sdpa`, blok yang sama justru causal karena `sdpa_attention_forward` memasang `is_causal` bila mask kosong (uji ulang verifikator: mengganggu token terakhir mengubah keluaran posisi 0 sebesar 0,0043 pada eager dan 0,0 pada sdpa). Untuk uji blok, kirim mask aditif 4D `(1, 1, T, T)` berisi `-inf` di atas diagonal. `nn.TransformerEncoderLayer` memakai GELU eksak bila `activation="gelu"`.

### 4.3 Hitung parameter dari metadata, tanpa mengunduh bobot — [dijalankan]
```python
from huggingface_hub import get_safetensors_metadata
m = get_safetensors_metadata("openai-community/gpt2")        # hanya membaca header lewat HTTP
print(m.sharded, m.parameter_count)                          # False {'F32': 137022720}
info = m.files_metadata["model.safetensors"]
print(len(info.tensors), info.tensors["h.0.attn.bias"])
# 160 TensorInfo(dtype='F32', shape=[1, 1, 1024, 1024], data_offsets=(94833664, 99027968), parameter_count=1048576)
buffers = sum(t.parameter_count for k, t in info.tensors.items() if k.endswith(".attn.bias"))
print(m.parameter_count["F32"] - buffers)                    # 124439808
```
Jebakan: `k.endswith("attn.bias")` juga cocok dengan `c_attn.bias`; pakai `".attn.bias"` dengan titik di depan (kesalahan ini sempat terjadi di skrip riset dan memberi 124.412.160).

### 4.4 FLOPs dengan `FlopCounterMode` — [dijalankan]
```python
import torch, transformers
from torch.utils.flop_counter import FlopCounterMode
cfg = transformers.GPT2Config(); cfg._attn_implementation = "eager"
model = transformers.GPT2LMHeadModel(cfg).eval()             # bobot acak cukup untuk menghitung FLOPs
ids = torch.randint(0, cfg.vocab_size, (1, 1024))
with torch.no_grad(), FlopCounterMode(display=False) as fc:
    model(ids)
print(fc.get_total_flops())                                  # 291648307200
print({str(k): v for k, v in fc.get_flop_counts()["Global"].items()})
# {'aten.addmm': 173946175488, 'aten.bmm': 38654705664, 'aten.mm': 79047426048}
```
Dengan `attn_implementation` bawaan (sdpa), op attention tercatat sebagai `aten._scaled_dot_product_flash_attention_for_cpu` dengan angka yang sama (603.979.776 pada T = 128).

### 4.5 Residual stream stories260K: norma, DLA, ablasi — [dijalankan]
Inti forward (semantik llama2.c, float32; paritas dengan forward numpy KV-cache R01: selisih logit maksimum 9,5 × 10⁻⁶):
```python
def run(ids, ablate=()):
    x = E[ids].clone(); cap = {"embed": x.clone(), "attn": [], "mlp": []}
    for l in range(5):
        a = attention(rms(x, rms_att[l]), l)          # RoPE + GQA + causal softmax, lalu wo
        if ("attn", l) in ablate: a = torch.zeros_like(a)
        x = x + a; cap["attn"].append(a)
        h = rms(x, rms_ffn[l])
        m = (F.silu(h @ w1[l].T) * (h @ w3[l].T)) @ w2[l].T
        if ("mlp", l) in ablate: m = torch.zeros_like(m)
        x = x + m; cap["mlp"].append(m)
    s = torch.sqrt((x * x).mean(-1, keepdim=True) + 1e-5)      # skala norm akhir (dibekukan untuk DLA)
    return (g_final * x / s) @ E.T, cap, s
# DLA komponen c ke token t: ((c * g_final / s) * E[t]).sum(-1); jumlah semua komponen = logit_t
```
Keluaran nyata dan semua angka ada di §2.10 dan sidecar `stories260k`.

### 4.6 Kartu fungsi (`meta.fns`)

**`torch.nn.LayerNorm`** — torch 2.16.0 · https://docs.pytorch.org/docs/stable/generated/torch.nn.LayerNorm.html [dicek]
`LayerNorm(normalized_shape: int | list[int] | torch.Size, eps: float = 1e-05, elementwise_affine: bool = True, bias: bool = True, device=None, dtype=None)`

| Parameter | Tipe | Default | Arti |
|---|---|---|---|
| `normalized_shape` | int/list/Size | — | dimensi terakhir yang dinormalkan (biasanya d) |
| `eps` | float | 1e-5 | ditambahkan ke varians **di dalam** akar |
| `elementwise_affine` | bool | True | buat \(\gamma\) (dan \(\beta\)) yang dilatih |
| `bias` | bool | True | buat \(\beta\); False → hanya \(\gamma\) |

Return: tensor shape sama dengan input. Parameter: \(2d\) (atau \(d\) bila `bias=False`). Jebakan: varians bias (pembagi d), bukan pembagi d−1; menormalkan dimensi **terakhir**, jadi input harus (…, d).

**`torch.nn.RMSNorm`** — torch 2.16.0 · https://docs.pytorch.org/docs/stable/generated/torch.nn.RMSNorm.html [dicek]
`RMSNorm(normalized_shape: int | list[int] | torch.Size, eps: float | None = None, elementwise_affine: bool = True, device=None, dtype=None)`

| Parameter | Tipe | Default | Arti |
|---|---|---|---|
| `normalized_shape` | int/list/Size | — | dimensi terakhir |
| `eps` | float atau None | None | None → epsilon tipe komputasi (opmath); docstring 2.16.0: "fp16/bf16 and fp32 inputs use `torch.finfo(torch.float32).eps`, while fp64 inputs use `torch.finfo(torch.float64).eps`" |
| `elementwise_affine` | bool | True | buat \(\gamma\) |

Return: shape sama. Parameter: \(d\). Bentuk fungsional: `F.rms_norm(input, normalized_shape, weight=None, eps=None)`. Jebakan: default ε **bukan** 1e-5/1e-6; untuk mencocokkan Llama/Qwen/llama2.c set `eps` dari config. Uji kami: input bf16 dengan `eps=None` memberi hasil sama dengan `eps=1e-6` pada vektor \([0{,}01; -0{,}02; 0{,}03; 0]\), jadi ε efektif bukan 0,0078 (finfo bf16); ini sesuai docstring: ε bawaan = `finfo(float32).eps` (hasil bf16 identik dengan `eps=1.1920929e-07`, dicek verifikator). Urutan cast juga berbeda dari HF Llama (HF kali `weight` sesudah cast ke dtype input).

**`torch.nn.TransformerEncoderLayer`** — torch 2.16.0 · https://docs.pytorch.org/docs/stable/generated/torch.nn.TransformerEncoderLayer.html [dicek]
`TransformerEncoderLayer(d_model: int, nhead: int, dim_feedforward: int = 2048, dropout: float = 0.1, activation: str | Callable = relu, layer_norm_eps: float = 1e-05, batch_first: bool = False, norm_first: bool = False, bias: bool = True, device=None, dtype=None)`; `forward(src, src_mask=None, src_key_padding_mask=None, is_causal=False)`

| Parameter | Default | Arti |
|---|---|---|
| `d_model`, `nhead` | — | d dan jumlah head |
| `dim_feedforward` | 2048 | \(d_{ff}\) |
| `dropout` | 0.1 | dropout residual, FFN, dan attention |
| `activation` | relu | `"gelu"` = GELU eksak |
| `layer_norm_eps` | 1e-5 | ε |
| `batch_first` | False | False → input (T, B, d)! |
| `norm_first` | False | False = **post-LN**; True = pre-LN |
| `bias` | True | bias di Linear dan LayerNorm |

Return: (B, T, d) atau (T, B, d). Submodul: `self_attn`, `linear1`, `dropout`, `linear2`, `norm1`, `norm2`, `dropout1`, `dropout2`. `TransformerEncoderLayer(512, 8, 2048)` = 3.152.384 parameter = attention 1.050.624 + FFN 2.099.712 + norm 2.048 [dijalankan]. Jebakan: bawaan post-LN dan sequence-first; tanpa `src_mask` causal ia encoder dua arah; tidak ada norm akhir.

**`torch.utils.flop_counter.FlopCounterMode`** — torch 2.16.0 · sumber: https://github.com/pytorch/pytorch/blob/main/torch/utils/flop_counter.py [dicek]
`FlopCounterMode(mods: Module | list[Module] | None = None, depth: int = 2, display: bool = True, custom_mapping: dict | None = None, skip_unsupported: bool = False)`; metode `get_total_flops()`, `get_flop_counts()`, `get_table()`, `get_unsupported_ops()`.

| Parameter | Default | Arti |
|---|---|---|
| `mods` | None | modul yang dilacak (boleh dibiarkan None) |
| `depth` | 2 | kedalaman hierarki modul di tabel |
| `display` | True | cetak tabel saat keluar konteks |
| `custom_mapping` | None | rumus FLOPs untuk op tambahan |
| `skip_unsupported` | False | lewati op tanpa rumus |

Return: dipakai sebagai context manager; `get_total_flops()` → int. Jebakan: hanya op matmul/konvolusi/SDPA yang dihitung (2·M·N·K); attention dihitung penuh T×T; tampilkan `display=False` agar keluaran bersih.

**`transformers.GPT2LMHeadModel`** — transformers 5.27.1 · https://huggingface.co/docs/transformers/model_doc/gpt2 [dicek]
`GPT2LMHeadModel(config: GPT2Config)`; `forward(input_ids=None, cache=None, attention_mask=None, token_type_ids=None, position_ids=None, inputs_embeds=None, encoder_hidden_states=None, encoder_attention_mask=None, labels=None, use_cache=None, logits_to_keep=0, **kwargs) -> CausalLMOutputWithCrossAttentions`

| Parameter | Arti |
|---|---|
| `input_ids` | (B, T) id token |
| `cache` | KV cache; di kode blok 5.27.1 nama lama `past_key_values` diberi dekorator `deprecate_kwarg(..., "5.40.0", new_name="cache")` |
| `labels` | bila diberi, loss next-token dihitung (geser internal) |
| `logits_to_keep` | 0 = logit semua posisi; n = hanya n terakhir |
| `output_hidden_states` (kwarg) | kembalikan 13 tensor (embedding + 12 blok); **tensor terakhir sudah melewati `ln_f`** |

Return: `logits` (B, T, 50257), `loss`, `hidden_states`. Muat bobot resmi: `GPT2LMHeadModel.from_pretrained("openai-community/gpt2", attn_implementation="eager")`. Jebakan: `Conv1D` (in, out); `lm_head.weight` dan `transformer.wte.weight` tensor yang sama (tied); `hidden_states[-1]` bukan stream mentah.

**`transformers.PreTrainedModel.num_parameters`** — transformers 5.27.1 · https://huggingface.co/docs/transformers/main_classes/model [dicek]
`num_parameters(self, only_trainable: bool = False, exclude_embeddings: bool = False) -> int`

| Parameter | Default | Arti |
|---|---|---|
| `only_trainable` | False | hanya parameter `requires_grad` |
| `exclude_embeddings` | False | buang modul `nn.Embedding` (GPT-2: `wte` dan `wpe`) |

GPT-2 small: 124.439.808; `exclude_embeddings=True` → 85.056.000 [dijalankan]. Jebakan: bobot tied dihitung sekali; definisi "tanpa embedding" berbeda dari N Kaplan (84.934.656).

**`safetensors.torch.load_file`** — safetensors 0.8.0 · https://huggingface.co/docs/safetensors/api/torch (koneksi ditolak saat dicek; URL dari pola dokumentasi resmi)
`load_file(filename: str | os.PathLike, device: str | int = 'cpu', *, backend: str = 'mmap') -> Dict[str, torch.Tensor]`

| Parameter | Default | Arti |
|---|---|---|
| `filename` | — | path berkas `.safetensors` |
| `device` | 'cpu' | perangkat tujuan |
| `backend` | 'mmap' | cara membaca berkas (keyword-only, ada di signature 0.8.0 terpasang) |

Return: dict nama → tensor. Untuk membaca shape tanpa memuat data: `safe_open(path, framework="pt")` lalu `f.get_slice(k).get_shape()` (dipakai di riset). Jebakan: buffer (mis. `attn.bias` GPT-2) ikut tersimpan; bobot tied bisa tersimpan sekali (GPT-2) atau dua kali (Qwen3-0.6B).

**`huggingface_hub.get_safetensors_metadata`** — huggingface_hub 2.8.0 · https://huggingface.co/docs/huggingface_hub/package_reference/hf_api (koneksi ditolak saat dicek)
`get_safetensors_metadata(repo_id: str, *, repo_type: str | None = None, revision: str | None = None, token: bool | str | None = None, timeout: float | None = 10) -> SafetensorsRepoMetadata`

Return: objek dengan atribut `metadata`, `sharded`, `weight_map`, `files_metadata` (dict nama berkas → objek ber-atribut `metadata`, `parameter_count`, `tensors`), `parameter_count` (dict dtype → jumlah) [introspeksi + dijalankan]. Jebakan: menghitung **elemen tersimpan** (buffer dan salinan tied ikut); repo gated butuh token; butuh jaringan.

## 5. Angka penting & praktik industri

**Hyperparameter blok (semua dari config/paper resmi, dibaca 24 Des 2026).**

| Besaran | Nilai tipikal | Sumber |
|---|---|---|
| \(d_{ff}/d\), FFN dua matriks | 4 | Vaswani 2017 (512 → 2.048); GPT-2 (768 → 3.072) |
| \(d_{ff}/d\), FFN bergerbang | 2,67–3,5; Gemma 4 GeGLU 4,0 | config SmolLM2, OLMo 2, Qwen3, Llama 3.1, Mistral, Gemma 4 |
| ε norm | 1e-5 (GPT-2, Llama 3.1, Mistral, SmolLM2, stories260K, Kimi K3); 1e-6 (Qwen3, OLMo 2, Gemma, DeepSeek-V4-Flash, Qwen4) | config.json |
| Dropout pretraining | 0,1 (2017, GPT-2); 0 (PaLM; semua config modern yang dibuka) | Vaswani §5.4; GPT-2 config; PaLM §5 |
| Inisialisasi | GPT-2: `initializer_range` 0,02, bobot residual × \(1/\sqrt N\) | GPT-2 config; paper GPT-2 §2.3 |
| Bias | ya (2017, GPT-2, BERT); tidak (Llama dan penerusnya; `attention_bias: false`) | config.json |
| Norm per blok | 2 (pre-LN); 4 (Gemma 3) | kode transformers 5.27.1 |

**FLOPs forward per token dari rumus §2.6 (sidecar `preset_model`; attention dihitung penuh atas T key).**

| Preset | T | Linear | Unembedding | Attention | Total | Total / 2N |
|---|---|---|---|---|---|---|
| GPT-2 small | 1.024 | 169.869.312 | 77.194.752 | 37.748.736 | 284.812.800 (= `FlopCounterMode`) | 1,14 |
| GPT-2 small | 4.096 (hipotetis) | sama | sama | 150.994.944 | 398.059.008 | 1,60 |
| stories260K | 512 | 453.120 | 65.536 | 655.360 | 1.174.016 | 2,26 |
| Llama-3.1-8B | 1.024 | 13.958.643.712 | 1.050.673.152 | 536.870.912 | 15.546.187.776 | 0,97 |
| Llama-3.1-8B | 4.096 | sama | sama | 2.147.483.648 | 17.156.800.512 | 1,07 |
| Qwen3-8B | 4.096 | 13.891.534.848 | 1.244.659.712 | 2.415.919.104 | 17.552.113.664 | 1,07 |

Aturan praktis "forward ≈ 2N FLOPs per token" cukup tepat untuk model 7–8B pada konteks ±1.000 token (0,96–1,02), tetapi meleset untuk model kecil dan konteks panjang: pada stories260K suku attention sudah lebih besar dari semua matmul pada T = 512. Tabel embedding (lookup) tidak memakan FLOPs walaupun dihitung di N; karena itu rasio Llama sedikit di bawah 1.

**Memori bobot (N × byte).** GPT-2 small: fp32 474,7 MiB, bf16 237,4 MiB. Qwen3-0.6B (unik): bf16 1,11 GiB. Llama-3.1-8B: fp32 29,9 GiB, bf16 14,96 GiB, int4 ±3,74 GiB (tanpa skala). Qwen3-8B bf16 15,26 GiB. Mesin pembuat kursus (16 GB RAM) karena itu hanya menjalankan model sampai ratusan juta parameter.

**Klaim efisiensi komponen (klaim penulis, kondisi masing-masing).** RMSNorm: waktu jalan −7% sampai −64% vs LayerNorm pada model di paper 2019. mHC: overhead waktu +6,7% pada n = 4 (training internal DeepSeek). Block AttnRes: setara baseline dengan compute 1,25×; overhead latensi inferensi < 2%. GR vs mHC dinamis: loss 1,590 vs 1,594 (MoE 25B-A3B, 560B token, Tabel 5 paper Qwen3.8-Next). Angka dari protokol berbeda ini **tidak boleh** dibandingkan satu sama lain dalam satu grafik.

**Praktik industri ringkas.** Semua flagship terbuka 2026 yang dibuka konfigurasinya memakai RMSNorm pre-norm, FFN bergerbang (sebagian besar di dalam expert MoE), tanpa bias, dropout 0, dan unembedding tidak tied. Variasi yang masih aktif diteliti: letak norm tambahan (QK-norm, norm di keluaran sublayer), jalur residual (mHC, AttnRes, GR), dan aktivasi baru di config (`situ` di Kimi K3 = SiTU-GLU, laporan K3 bagian Stable LatentMoE: \(\big[\beta_1\tanh(W_gx/\beta_1)\odot\sigma(W_gx)\big]\odot\big[\beta_2\tanh(W_ux/\beta_2)\big]\) dengan \(\beta_1=4\), \(\beta_2=25\), sesuai config `activation_situ_beta` 4,0 dan `activation_situ_linear_beta` 25,0; keluarannya terbatas \(|f|\le\beta_1\beta_2=100\) untuk menekan ledakan aktivasi, sedangkan SwiGLU tidak terbatas).

## 6. Perkembangan terbaru 2025–2026

| Tanggal (v1 arXiv) | Rilis/riset | Sumber primer | Mengapa penting untuk M12 |
|---|---|---|---|
| 4 Feb 2025 | Peri-LN (Kim dkk.; ICML 2025) | arXiv 2502.02732 | menamai pola "norm di sekeliling sublayer" yang diam-diam dipakai model terbuka; analisis varians dan gradien sampai 3,2B parameter |
| 9 Feb 2025 | The Curse of Depth (Sun dkk.; NeurIPS 2025) | arXiv 2502.05795 | pre-LN membuat varians keluaran tumbuh eksponensial dengan kedalaman; hampir separuh lapis LLM populer kurang efektif; usul LayerNorm Scaling |
| 13 Mar 2025 | Transformers without Normalization / DyT (Zhu, Chen, He, LeCun, Liu; CVPR 2025) | arXiv 2503.10622 | \(\mathrm{DyT}(x)=\tanh(\alpha x)\) sebagai pengganti norm, "mostly without hyperparameter tuning" |
| 30 Mei 2025 | Drop Dropout (Liu, Bauer, Manning; Findings ACL 2025) | arXiv 2505.24788 | bukti eksperimen bahwa dropout merugikan pretraining satu epoch |
| 31 Des 2025 | mHC (DeepSeek) | arXiv 2512.24880 | residual lebar dengan matriks campur doubly stochastic; dipakai DeepSeek-V4 (Apr 2026, `hc_mult` 4) |
| 16 Mar 2026 | Attention Residuals (Kimi Team) | arXiv 2603.15031 | softmax attention di sepanjang kedalaman; Block AttnRes |
| 27 Jul 2026 | Kimi K3 tech report | arXiv 2607.24653 | flagship terbuka yang memakai Block AttnRes (config `attn_res_block_size` 12) |
| 31 Agu 2026 | Qwen3.8-Next architecture (Qwen) | arXiv 2608.30320 | Gated Residual 4 cabang; ablasi pre-norm vs mHC vs GR |
| Des 2026 | Qwen4-35B-A3B (repo HF dibuat 3 Des 2026, Apache-2.0) | model card + config | GR "4 branches, bottleneck rank 256" di model terbuka berlisensi permisif |

Untuk modul fondasi, cukup satu kotak "Kabar 2026" di `s-residual-2026` dan satu kalimat DyT di `s-normalisasi`. Klaim angka dari tabel ini adalah klaim penulis.

## 7. Spesifikasi lab interaktif

Semua angka acuan ada di sidecar `research/data/R12-blok-transformer.json`. Warna mengikuti MEDIA-PLAN §2: stream cyan, attention ungu, FFN hijau, norm abu bergaris, logit jingga.

### 7.1 `lab-blok-3d` — Anatomi Satu Blok (3D)

- **Tujuan / yang harus disadari:** stream tidak pernah diganti, hanya ditambahi; norm adalah gerbang baca (pre-LN) atau gerbang pada stream itu sendiri (post-LN).
- **Data:** dihitung di browser dari konfigurasi. Default GPT-2 small (d 768, h 12, \(d_{ff}\) 3.072, T tampilan 8). Preset kedua: stories260K (d 64, h 8, \(h_{kv}\) 4, \(d_{ff}\) 172).
- **Visual:** `V3.layerStack`/`v.tower` vertikal, bawah → atas. Stream = tabung cyan lurus (`v.tube`). Di kiri tabung: kotak norm (abu bergaris) → kotak attention (ungu); panah "baca" dari tabung ke norm, panah "tulis" dari attention ke simpul ⊕ di tabung. Di atasnya pola yang sama untuk FFN (hijau). `v.flow` mengalirkan paket sepanjang tabung; di setiap ⊕ paket membesar sedikit (penjumlahan). Mode post-LN: kotak norm pindah **ke atas tabung** sesudah ⊕, sehingga paket melewati norm (stream dinormalkan). Mode SwiGLU: kotak FFN pecah menjadi dua cabang paralel (gate dengan simbol SiLU, up) yang bertemu di ⊙, lalu down.
- **Interaksi:** klik komponen → panel: shape masuk/keluar `(B, T, d)`, jumlah parameter, rumus (KaTeX). Tombol: pre-LN/post-LN, LayerNorm/RMSNorm, GELU/SwiGLU, bias on/off; tombol kembali ke sudut awal; fallback teks bila WebGL tidak ada.
- **Algoritma (pseudo-code):**
```text
hd = d / h ; attn = d*h*hd + 2*d*hkv*hd + h*hd*d + (bias ? h*hd + 2*hkv*hd + d : 0)
if GELU:   ffn = 2*d*dff + (bias ? dff + d : 0)
if SwiGLU: dff_s = (dff == 4d) ? round(8*d/3) : dff_input ; ffn = 3*d*dff_s + (bias ? 2*dff_s + d : 0)
norms = 2 * (LayerNorm ? (bias ? 2*d : d) : d)
total = attn + ffn + norms     // post/pre tidak mengubah jumlah parameter, hanya letak norm
```
- **Vektor uji** (d 768, h 12; dihitung Python): LN + GELU + bias → attention 2.362.368, FFN 4.722.432, norm 3.072, **7.087.872**; RMSNorm + GELU + bias → 7.086.336; RMSNorm + SwiGLU(2.048) + bias → 7.087.360; RMSNorm + SwiGLU(2.048) tanpa bias → **7.079.424** (= RMSNorm + GELU tanpa bias, bukti kesetaraan \(8d^2\)); LN + SwiGLU(2.048) + bias → 7.088.896. stories260K satu lapis → 45.440.
- **Kasus tepi:** d tidak habis dibagi h → tampilkan peringatan dan nonaktifkan; \(8d/3\) tidak bulat → bulatkan ke atas ke kelipatan 4 dan tampilkan nilai sebelum pembulatan; label tidak bertumpuk di 390 px (sembunyikan label shape, tampilkan saat klik).

### 7.2 `lab-menara-llm-3d` — Menara LLM: Peta Parameter (3D, kalkulator)

- **Tujuan / yang harus disadari:** tabel embedding dan FFN mendominasi; attention bukan bagian terbesar; di model besar porsi embedding mengecil.
- **Data:** 8 preset sidecar `preset_model.preset` (input + total resmi); dihitung ulang di browser dengan rumus §2.6.
- **Visual:** `v.tower(layers, {volume})`: lempeng embedding di dasar, L lantai, lempeng unembedding di puncak (bila tied: lempeng transparan dengan garis putus ke dasar dan label "berbagi bobot"). Setiap lantai berisi kotak attention (ungu) dan FFN (hijau) dengan **volume ∝ parameter** (sisi = akar pangkat tiga, dinormalkan per preset); norm sebagai lapisan tipis abu. Readout: total rumus, total resmi, ✓ bila sama, dan diagram batang porsi (embedding / attention / FFN / norm).
- **Kontrol:** pilih preset; slider "lantai yang ditampilkan" untuk model 32–36 lapis (tampilkan semua, tetapi label hanya tiap 4 lantai); toggle "skala sama antar preset" (log) untuk membandingkan GPT-2 vs Llama.
- **Algoritma:** fungsi `calc()` §7.6; volume_i = P_i / P_total × V_menara.
- **Vektor uji (porsi dari sidecar):** GPT-2 small embedding 0,3102 + posisi 0,0063, attention 0,2278, FFN 0,4554; Llama-3.1-8B embedding 0,0654 + unembedding 0,0654, attention 0,1671, FFN 0,7020; Qwen3-0.6B embedding 0,2610, attention 0,2955, FFN 0,4433; Mistral-7B-v0.3 FFN 0,7777; stories260K FFN 0,6350.
- **Kasus tepi:** Qwen3-0.6B tampilkan dua total (unik 596.049.920 vs tersimpan 751.632.384) dengan penjelasan; preset tanpa posisi terlatih tidak punya lempeng posisi.

### 7.3 `lab-residual-stream` — Menelusuri Residual Stream (2D, aset nyata)

- **Tujuan / yang harus disadari:** prediksi dibangun bertahap; beberapa sublayer jauh lebih penting daripada yang lain; stream adalah jumlah yang bisa dipecah.
- **Data:** aset `stories260k` via `LM.load(VAI.weights['stories260k'])`; `model.run(ids, {capture: ['embed','resid_pre[l]','attn_out[l]','mlp_out[l]','resid_post[l]','final_norm'], ablate})`. Tiga panel:
  1. **Heatmap norma** lapis (embed, post0 … post4) × token, skala warna cyan.
  2. **DLA**: batang per komponen (11 batang) untuk posisi terpilih dan token target (default: token berikutnya di teks; di posisi terakhir: token top-1).
  3. **Logit lens**: garis P(target) sesudah tiap lapis (`model.lens`).
- **Algoritma:**
```text
s = sqrt(mean(x_L[p]^2) + 1e-5)                    // x_L = resid_post[4] di posisi p
for c in [embed, attn_out[0], mlp_out[0], ..., attn_out[4], mlp_out[4]]:
    dla[c] = dot(g_final * c[p] / s, E[target])     // E = embedding (tied)
check: sum(dla) == logits[p][target]  (toleransi 1e-4)
ablasi: opts.ablate = [{kind:'attn'|'mlp', layer:l, mode:'zero'}] lalu run ulang
```
- **Kontrol:** kotak teks (default "Once upon a time", maks 64 token); klik token untuk memilih posisi; 10 tombol ablasi (attn0 … mlp4); tombol reset.
- **Vektor uji** (Python float32; toleransi ±0,002):
  - "Once upon a time" → ids [1, 403, 407, 261, 378]; P(`,`) = 0,9688; logit `,` = 17,799; top-5: `,` 0,9688, ` there` 0,0287, ` in` 0,0003, ` on` 0,0003, `ut` 0,0002.
  - DLA ke `,` di posisi terakhir: emb 0,428; attn0 0,513; mlp0 1,387; attn1 0,201; mlp1 3,003; attn2 0,786; mlp2 1,965; attn3 1,119; mlp3 4,175; attn4 −0,249; mlp4 4,472 (jumlah 17,799).
  - Ablasi (nol) → P(`,`): attn0 0,9164; mlp0 0,0392 (top-1 ` a` 0,3918); attn1 0,9868; mlp1 0,9253; attn2 0,9698; mlp2 0,9460; attn3 0,9188; mlp3 0,6056; attn4 0,9873; mlp4 0,7958.
  - Norma stream posisi terakhir: embed 2,736; post0 4,019; post1 5,484; post2 7,332; post3 10,628; post4 12,686.
  - Logit lens P(`,`) di posisi terakhir: embed 0,0; post0 0,0; post1 0,0001; post2 0,6643; post3 0,8874; post4 0,9688.
  - Logit uji paritas dua prompt lain (posisi terakhir): "Tom had a red ball" → `.` 12,218 (p 0,6127), ` named` 10,1812, ` in` 9,7605; "Lily and Ben went to the park" → `.` 14,3161 (p 0,5978), ` with` 13,3291, ` to` 12,5572.
- **Kasus tepi:** posisi BOS (norma besar, 8,2 sesudah lapis 0) ditandai "khusus"; teks kosong = hanya BOS; ablasi semua sublayer → logit = jalur embedding saja (bigram).

### 7.4 `lab-norm` — LayerNorm vs RMSNorm (2D)

- **Tujuan / yang harus disadari:** LayerNorm memusatkan lalu menskalakan; RMSNorm hanya menskalakan; keduanya invarian skala, hanya LayerNorm invarian geser; pre-LN menjaga gradien rata, post-LN memusatkan gradien di dekat keluaran.
- **Bagian A (vektor yang bisa diedit):** d = 4 (bisa sampai 16), slider per komponen [−10, 10]; tombol "×10" dan "+10"; ε (1e-5 default; 1e-6; 0). Tampilkan batang input, keluaran LN, keluaran RMSNorm; readout mean, varians, rata-rata kuadrat sebelum/sesudah.
- **Vektor uji A** (ε 1e-5): [1,2,3,4] → LN [−1,341635; −0,447212; 0,447212; 1,341635], RMS [0,365148; 0,730296; 1,095444; 1,460593]; [10,20,30,40] → RMS sama, LN ±1,341641/±0,447214; [11,12,13,14] → LN sama dengan [1,2,3,4], RMS [0,876501; 0,956183; 1,035865; 1,115547]; [2; −1; 0,5; 4,5] → LN [0,246183; −1,230913; −0,492365; 1,477096], RMS [0,792117; −0,396059; 0,198029; 1,782264]; [3,3,3,3] → LN 0, RMS 0,999999.
- **Bagian B (simulasi gradien, bukan training):** tumpukan L lapis acak, sublayer \(F(x)=\mathrm{ReLU}(xW_1^\top)W_2^\top\).
```text
rng = IMG.rng(seed)                       // = llm_mini.rng.Rng (mulberry32 + Box–Muller)
X  = randn(N, d)                           // urutan tarik: X, lalu per lapis W1 (dff×d) dan W2 (d×dff), lalu r (d)
W1[l] = randn(dff, d) / sqrt(d) ; W2[l] = randn(d, dff) / sqrt(dff) ; r = randn(d)
pre : h = h + relu(LN(h) W1ᵀ) W2ᵀ  (L kali) ; out = LN(h)
post: h = LN(h + relu(h W1ᵀ) W2ᵀ)  (L kali) ; out = h
loss = mean_n(out_n · r)                   // LN tanpa affine, eps 1e-5, float64
backward manual: LN: dx = (g − mean(g) − y·mean(g⊙y)) / sqrt(var+eps) per baris
                 linear: dW2 = Gᵀ·relu(z), dz = (G W2) ⊙ [z>0], dW1 = dzᵀ·u, du = dz W1
tampilkan ‖dL/dW2[l]‖_F per lapis (batang), untuk pre dan post berdampingan
```
- **Kontrol:** seed (1–10), L (6, 12, 24, 48), d (16/32/64), tombol pre/post/keduanya.
- **Vektor uji B** (torch autograd float64):
  - seed 7, d 4, dff 4, N 2, L 2 → X[0] = [2,759373; 1,131981; −0,068051; −0,205172], W1[0] baris 0 = [−0,068781; −0,539605; 0,458675; 0,683647], r = [0,9941; −0,229625; −0,245159; −0,077226]; pre: loss 1,37135, ‖dW2‖ = [0,772119; 1,506441], ‖dW1‖ = [1,067417; 0,909684]; post: loss 0,779449, ‖dW2‖ = [2,504135; 0,902392], ‖dW1‖ = [3,570795; 1,252866].
  - seed 1, d 32, dff 64, N 8, L 24 → ‖dW2‖ pre: lapis 1 10,828322; 6 6,329658; 12 7,821621; 18 8,689996; 24 7,182522; post: 9,134504; 9,048844; 10,583847; 22,396637; 25,610529. Loss pre 0,875826; post 0,391202.
  - Rasio lapis 24/lapis 1, seed 1–10: pre 0,34–0,70; post 1,03–2,91.
  - Lapis terakhir vs L (rata-rata seed 1–5): L 6 → pre 10,97 / post 17,59; L 12 → 8,48 / 19,84; L 24 → 6,79 / 24,97; L 48 → 4,94 / 24,91 (pre menurun, post datar di L besar; sejalan dengan gambar Xiong dkk.).
- **Kasus tepi:** vektor konstan (LN → 0); ε = 0 dengan vektor nol → tampilkan "tak terdefinisi"; label "simulasi mainan, bukan training".

### 7.5 `lab-ffn-memori` — FFN sebagai Memori (2D, aset nyata)

- **Tujuan / yang harus disadari:** neuron FFN mengenali pola di input (key) lalu menulis arah tertentu ke stream (value) yang mendorong token tertentu.
- **Data:** praterhitung `ffn_neuron_260k.neurons` (24 neuron: lapis 0–3 lima, lapis 4 empat; per neuron 8 konteks teratas dengan `left`, `tok`, `next`, `act`; 8 token value teratas dan 5 terbawah; agree10; statistik). Live: `model.run(ids, {capture: ['mlp_act[l]']})`, dengan definisi `mlp_act = SiLU(w1·x̂) ⊙ (w3·x̂)` (vektor 172 per token); wajib sama dengan definisi riset.
- **Visual:** kiri: daftar neuron (L·n, skor); tengah: kartu "key" = 8 konteks, token pemicu disorot hijau, token berikutnya abu, angka aktivasi; kanan: kartu "value" = batang horizontal 8 token yang didorong (jingga) dan 5 yang ditekan; bawah: pita token teks pengguna dengan intensitas hijau = aktivasi neuron terpilih. Kotak kecil: histogram agree10 860 neuron per lapis + kalimat "neuron di sini dipilih karena mudah dibaca".
- **Kontrol:** pilih neuron; kotak teks; toggle "tampilkan aktivasi negatif".
- **Algoritma (ringkasan definisi §2.3, ditambahkan verifikator):**
```text
x_mid = resid_pre[l][p] + attn_out[l][p]           // stream sesudah attention lapis l
xh = rmsnorm(x_mid, rms_ffn[l], eps 1e-5)
act[j] = silu(dot(w1[l][j], xh)) * dot(w3[l][j], xh)   // = mlp_act[l][p][j]
value_logit = E @ (g_final ⊙ w2[l][:, j])          // proyeksi value neuron j ke 512 token (tied)
top8 = argsort(-value_logit)[:8] ; bottom5 = argsort(value_logit)[:5]
agree10 (praterhitung) = fraksi 50 posisi teraktif yang token berikutnya ∈ top10(value_logit)   // acak = 10/512
```
- **Vektor uji (aktivasi maksimum, posisi BOS dikecualikan):** "Once upon a time, Lily saw a beautiful bird." → L4 n53 = 7,196 di token `f` (be·a·ut·i·**f**·u·l); L0 n66 = 1,433 di ` Once`. 'Her mom said, "Okay, you can go outside."' → L2 n16 = 3,441 di `er`; L3 n73 = 10,221 di `k`; L4 n16 = 5,865 di `s` (out·**s**·id·e). "Tom will be happy to remember the bright sun." → L2 n160 = 2,752 di `l` (wil·**l**); L3 n14 = 8,657 di `b`; L3 n133 = 8,276 di `h`.
- **Kasus tepi:** token BOS memberi aktivasi besar pada beberapa neuron (L0 n66: 5,69) dan dikecualikan dari "maks"; teks tanpa pola → aktivasi kecil di semua posisi.

### 7.6 `lab-kalkulator-param` — Kalkulator Parameter & FLOPs (2D, kalkulator)

- **Tujuan / yang harus disadari:** dari tujuh angka config, jumlah parameter, FLOPs, dan memori bisa dihitung persis; angka "resmi" yang berbeda selalu punya penjelasan.
- **Input:** V, d, L, h, \(h_{kv}\) (default = h), head_dim (default d/h), \(d_{ff}\), T, posisi (terlatih/RoPE), norm (LayerNorm/RMSNorm), FFN (2 matriks/bergerbang), bias, tying, QK-norm (tidak/per head/penuh). Preset: 8 model §3.5.
- **Algoritma:**
```text
embed = V*d ; pos = (posisi terlatih) ? T*d : 0
attn  = d*h*hd + 2*d*hkv*hd + h*hd*d + (bias ? h*hd + 2*hkv*hd + d : 0)
ffn   = (gated ? 3 : 2)*d*dff + (bias ? (gated ? 2*dff : dff) + d : 0)
norm  = 2*(LN ? 2*d : d) ; qk = perHead ? 2*hd : (penuh ? h*hd + hkv*hd : 0)
total = embed + pos + L*(attn + ffn + norm + qk) + (LN ? 2*d : d) + (tied ? 0 : V*d)
flops_token = 2*L*(d*h*hd + 2*d*hkv*hd + h*hd*d + (gated?3:2)*d*dff) + 2*d*V + 4*L*T*h*hd
kaplan_token = 2*L*(…matmul…) + 2*L*T*h*hd
bytes = total * {fp32:4, bf16:2, int8:1, int4:0.5}
```
- **Jebakan edukatif (toggle "angka seperti di berkas"):** GPT-2 → + L × n_positions² buffer = 137.022.720; tied tersimpan dua kali → + V·d (Qwen3-0.6B 751.632.384; stories260K `.pt` 292.800).
- **Vektor uji:** semua 8 preset = angka resmi §3.5; GPT-2 small T = 1.024 → FLOPs per token 284.812.800 (linear 169.869.312, unembedding 77.194.752, attention 37.748.736), Kaplan 188.743.680; T = 128 → 251.782.656; memori fp32 497.759.232 byte; Llama-3.1-8B bf16 16.060.522.496 byte.
- **Kasus tepi:** h tidak membagi d tanpa head_dim eksplisit; \(h_{kv}\) tidak membagi h → peringatan; angka > 2⁵³ tidak terjadi (maks ±10¹³), Number JS aman.

### 7.7 `lab-swiglu` — GELU vs SwiGLU (2D)

- **Tujuan / yang harus disadari:** GELU dan SiLU mirip ReLU yang dihaluskan dan sedikit negatif; SwiGLU adalah perkalian gerbang × nilai linear; \(d_{ff}=\tfrac83d\) menjaga parameter setara.
- **Panel 1 (kurva):** ReLU, GELU eksak, GELU tanh, SiLU di x ∈ [−4, 4]; titik minimum ditandai (GELU −0,169971 di −0,7518; SiLU −0,278465 di −1,2785; FACTS-RISET M04).
- **Panel 2 (permukaan gerbang):** heatmap 2D \(\mathrm{SiLU}(a)\cdot b\) (opsi \(\mathrm{GELU}(a)\cdot b\)) untuk a, b ∈ [−4, 4], kontur 0; klik titik → nilai.
- **Panel 3 (kalkulator kesetaraan):** input d, `multiple_of`; keluaran \(8d/3\), \(d_{ff}\) gaya llama2.c, parameter FFN rasio 4 (\(8d^2\)) vs SwiGLU (\(3d\,d_{ff}\)), selisih %.
- **Vektor uji:** GELU(−3, −1, −0,5, 0,5, 1, 3) = −0,00405; −0,158655; −0,154269; 0,345731; 0,841345; 2,99595. GELU tanh(1) = 0,841192. SiLU(−3, −1, 1, 3) = −0,142278; −0,268941; 0,731059; 2,857722. Gerbang: (1,1) 0,731059; (−1,2) −0,537883; (2,−0,5) −0,880797; (3,3) 8,573167; (−3,−3) 0,426833. Kesetaraan: d 64, m 4 → 170,67 → 172, 32.768 vs 33.024; d 576, m 64 → 1.536 (sama persis); d 768, m 256 → 2.048 (4.718.592 = 4.718.592); d 4.096, m 256 → 11.008, 134.217.728 vs 135.266.304.
- **Kasus tepi:** `multiple_of` 1 → \(\lfloor 8d/3\rfloor\) (int() memotong); d sangat kecil (d = 1) tetap valid.

## 8. Spesifikasi gambar, diagram & storyboard video

Semua digambar ulang sebagai SVG (`figure.fig > svg.dg`), arah kedalaman bawah → atas.

- **G1 — Tiga blok berdampingan.** Tiga kolom: (a) "Transformer 2017 (post-LN)": x → [Multi-Head Attention] → ⊕ (dari x) → [LayerNorm] → [FFN ReLU 4d] → ⊕ → [LayerNorm]; norm berada **di jalur utama**. (b) "GPT-2 2019 (pre-LN)": jalur utama lurus cyan; cabang: [LayerNorm] → [MHA causal] → ⊕; [LayerNorm] → [FFN GELU 4d] → ⊕; di puncak tumpukan [LayerNorm akhir]. (c) "LLM modern (2023–2025)": cabang [RMSNorm] → [GQA + RoPE] → ⊕; [RMSNorm] → [SwiGLU: gate ⊙ up → down] → ⊕; label kecil "tanpa bias", "QK-norm (opsional)". Angka di bawah tiap kolom: parameter satu blok untuk d = 768 (7.087.872 / 7.087.872 / 7.079.424 dengan SwiGLU 2.048 tanpa bias, h = h_kv = 12). Diadaptasi dari Xiong dkk. 2020 (Gbr. 1) dan Vaswani dkk. 2017 (Gbr. 1).
- **G2 — Residual stream sebagai jalan raya.** Jalan tol horizontal (cyan) dari "embedding" ke "norm akhir → logit". Di sepanjangnya 2L jalan masuk/keluar bernomor (attn0, mlp0, …). Tiap simpang: panah turun "baca (Norm)" dan panah naik "tulis (+)". Satu mobil (paket vektor) membesar sedikit di setiap simpang; label kutipan Elhage: "communication channel". Inset: \(x_L=x_0+\sum(a_\ell+m_\ell)\). Diadaptasi dari Elhage dkk. 2021.
- **G3 — Kotak rumus LayerNorm dan RMSNorm.** Dua kartu berdampingan dengan rumus (KaTeX), jumlah parameter (2d vs d), dan contoh x = [1, 2, 3, 4] → keluaran (angka §2.2). Baris bawah: tabel kecil "invarian skala ✓/✓, invarian geser ✓/✗". Catatan letak ε "di dalam akar".
- **G4 — FFN sebagai memori key–value.** Kiri: matriks \(W_1\) dengan satu baris disorot (key \(k_j\)) bertanda "pola: …remem**b**"; tengah: lingkaran neuron dengan nilai aktivasi 8,66; kanan: kolom \(W_2\) disorot (value \(v_j\)) → panah ke pita vocabulary dengan token `er` menyala. Rumus \(\mathrm{FFN}(x)=\sum_j \phi(k_j\cdot x)\,v_j\). Catatan kaki: "contoh dipilih karena mudah dibaca; median skor 0,06". Diadaptasi dari Geva dkk. 2021 (Gbr. 1).
- **G5 — Weight tying.** Matriks E (V × d) di bawah (lookup baris = embedding) dan matriks yang **sama** di atas (dikalikan dengan h → logit). Garis penghubung bertanda "tensor yang sama". Angka: GPT-2 hemat 38.597.376 parameter (31%); Llama-3.1-8B tidak tied (dua tabel 525.336.576). Catatan Vaswani: embedding × \(\sqrt{d_{model}}\).
- **G6 — Treemap parameter GPT-2 small.** Petak sebanding: `wte` 38.597.376 (31,0%); `wpe` 786.432 (0,6%); FFN 56.669.184 (45,5%: `c_fc` 28.348.416, `mlp.c_proj` 28.320.768); attention 28.348.416 (22,8%: `c_attn` 21.261.312, `attn.c_proj` 7.087.104); LayerNorm 38.400 (0,03%). Total 124.439.808. Petak terpisah bergaris "bukan parameter: 12 buffer `attn.bias` = 12.582.912 elemen" di luar total.
- **G7 — Tiga keluarga dan mask.** Tiga panel: encoder-only (mask penuh 5×5), decoder-only (segitiga bawah), encoder–decoder (encoder penuh, decoder segitiga, cross-attention persegi \(T_{dec}\times T_{enc}\)). Di bawah tiap panel: contoh model (BERT; GPT-2/Llama; T5/Transformer 2017) dan objektif (tautan M14).
- **G8 — Tabel evolusi blok 2017 → 2026.** Tabel visual dari §3.4 (kolom = generasi, baris = komponen), sel yang berubah dari kolom sebelumnya disorot. Baris "jalur residual" untuk 2026 berisi tiga ikon kecil: mHC (stream lebar n = 4), AttnRes (busur attention ke lapis sebelumnya), GR (4 cabang + gerbang). Sumber per sel = config/paper di §13.

**Storyboard `v-perjalanan-token` (±2:50, tanpa suara, teks Indonesia, angka nyata stories260K).**

| Adegan | Waktu | Visual | Teks di layar | Data |
|---|---|---|---|---|
| 1 | 0:00–0:15 | Teks "Once upon a time" → tokenizer memotong → 5 kotak kuning | "Satu kalimat. Lima token." | ids [1, 403, 407, 261, 378] |
| 2 | 0:15–0:35 | Baris 378 matriks E menyala, keluar menjadi vektor cyan 64 kotak | "Token ' time' menjadi 64 angka: titik awal residual stream." | norma 2,736 |
| 3 | 0:35–1:05 | Blok 0 diperbesar: RMSNorm membaca → busur attention ke 4 token sebelumnya → ⊕; neuron FFN menyala → ⊕ | "Setiap sublayer membaca, menghitung, lalu menambahkan. Tidak ada yang dihapus." | norma 2,736 → 4,019 |
| 4 | 1:05–1:35 | Blok 1–4 dipercepat; batang norma tumbuh; kotak "tebakan sementara" di samping | "Tebakan berubah: ' time' … ' time' … ',' (66%) … (89%) … (97%)." | norma 5,484; 7,332; 10,628; 12,686; logit lens §7.3 |
| 5 | 1:35–1:55 | Stream akhir dipecah menjadi 11 segmen berwarna, ditumpuk jadi batang logit | "Logit ',' = jumlah 11 sumbangan. Terbesar: FFN lapis 4 dan 3." | DLA §7.3 (17,80) |
| 6 | 1:55–2:15 | RMSNorm akhir → matriks E yang sama (garis tying) → batang probabilitas | "Unembedding memakai matriks embedding yang sama." | `,` 0,9688; ` there` 0,0287 |
| 7 | 2:15–2:35 | ',' dipilih, ditempel ke teks, panah kembali ke awal | "Lalu semuanya diulang untuk token berikutnya." | — |
| 8 | 2:35–2:50 | Menara mengecil di samping menara Llama-3.1-8B (32 lantai, d 4.096) | "Kerangka yang sama, 30.000 kali lebih besar." | 260.032 vs 8.030.261.248 (rasio ±30.882) |

Semua angka adegan dihasilkan `LM` yang sama dengan lab, sehingga video dan lab konsisten.

## 9. Kesalahan umum, miskonsepsi & tips debugging

**Miskonsepsi wajib (jawaban singkat untuk kotak "Mitos vs fakta").**
1. *"Attention mengerjakan hampir semuanya."* → FFN = 45,5% parameter GPT-2 small, 70,2% Llama-3.1-8B; pada stories260K FFN menyumbang 75% logit langsung token benar dan ablasinya lebih merusak di setiap lapis.
2. *"LayerNorm sama dengan BatchNorm."* → beda sumbu (per token di sepanjang d vs per fitur di sepanjang batch) dan beda perilaku train/inferensi.
3. *"Residual connection hanya trik agar training stabil."* → ia menjadikan model jumlah kontribusi yang bisa diurai (DLA cocok sampai 7,6 × 10⁻⁶) dan kanal komunikasi antarlapis.
4. *"Tiap layer mengolah lalu menyerahkan hasil sepenuhnya."* → embedding asli tetap ada di stream sampai akhir; lapis menambah delta.
5. *"Weight tying selalu dipakai."* → tidak di Llama-3.1-8B, Mistral, Qwen3-8B, OLMo 2, DeepSeek-V3/V4-Flash, Kimi K3, Qwen4, gpt-oss.

**Kesalahan implementasi yang sering muncul (dan cara mendeteksinya).**
- **ε di luar akar** (`x / (sqrt(var) + eps)`): hasil berbeda pada vektor kecil; uji dengan [1e-4, −2e-4, 3e-4, 0].
- **Varians tak bias** (`torch.var` bawaan correction=1) di LayerNorm buatan sendiri: selisih faktor \(\sqrt{d/(d-1)}\); uji [1, 2, 3, 4] harus memberi ±1,341635.
- **Normalisasi sumbu salah**: LayerNorm atas T atau B, bukan d. Gejala: keluaran bergantung panjang sekuens.
- **Lupa norm akhir** pada pre-LN: logit membesar mengikuti norma stream (GPT-2: 438 sebelum `ln_f`).
- **Post-LN tanpa warmup** dengan learning rate besar: loss meledak di awal (Xiong dkk.). Bukan untuk dijalankan di kursus; cukup dijelaskan.
- **Conv1D vs Linear** saat memuat bobot GPT-2: lupa transpos → shape cocok untuk matriks persegi (`c_proj` 768×768) sehingga tidak ada error, tetapi hasil salah. Uji paritas blok wajib.
- **Memanggil `GPT2Block` tanpa mask** (transformers 5.27.1): pada backend `eager` attention dua arah tanpa peringatan, pada `sdpa` causal. Hasil uji blok jadi bergantung backend; selalu kirim mask causal 4D.
- **`nn.TransformerEncoderLayer` bawaan**: post-LN, ReLU, dropout 0,1, `batch_first=False`. Untuk decoder-only pre-LN: `norm_first=True, batch_first=True, dropout=0.0` + mask causal.
- **SwiGLU urutan matriks**: `w2(silu(w1 x) * w3 x)`; menukar w1 dan w3 mengubah hasil (gerbang vs nilai).
- **`d_ff` SwiGLU = 4d** karena menyalin GPT-2: parameter FFN naik 1,5×; kalkulator harus menunjukkan selisihnya.
- **Lupa `model.eval()`**: dropout aktif, keluaran acak di model yang dilatih dengan dropout (stories260K checkpoint `.pt` memakai `dropout=0.05`; `.bin` tidak menyimpan dropout karena hanya bobot).
- **Menghitung parameter tied dua kali** (`sum(p.numel() for p in state_dict.values())`) atau menghitung buffer: bandingkan dengan `model.parameters()` yang menghapus duplikat.
- **`hidden_states[-1]` GPT-2 HF** sudah melewati `ln_f`; untuk norma stream mentah, rekonstruksi dari keluaran attention dan MLP (selisih 0,0 dengan `hidden_states[:12]` di riset).
- **DLA dengan LayerNorm** tanpa memusatkan komponen: jumlah suku tidak sama dengan logit; cek selalu "jumlah = logit".

**Tips debugging.** (1) Uji satu blok terhadap acuan dengan bobot yang disalin (pola §4.2), toleransi ±1e-5 float32. (2) Cetak norma stream per lapis: harus naik monoton pada pre-LN. (3) Hitung parameter dari rumus dulu, baru bandingkan dengan `num_parameters()` dan metadata safetensors; selisih selalu punya penjelasan (buffer, tied, bias, QK-norm). (4) Untuk port JavaScript, mulai dari vektor uji §7 sebelum membuat visual.

## 10. Bank soal kuis

1. (hitungan) GPT-2 memakai bias di semua Linear, dua LayerNorm per blok, dan \(d_{ff}=4d\). Berapa parameter satu blok untuk d = 768?
   - A. 7.077.888 · B. 7.087.872 · C. 4.722.432 · D. 9.437.184
   - Jawaban: **1** (B). \(12d^2+13d = 7.077.888 + 9.984\). A adalah \(12d^2\) tanpa bias dan norm; C hanya FFN; D adalah FLOPs FFN per token.
2. (hitungan) LayerNorm tanpa affine (abaikan ε) diterapkan pada x = [2, 4, 6, 8]. Hasilnya ≈
   - A. [0,365; 0,730; 1,095; 1,461] · B. [−1,342; −0,447; 0,447; 1,342] · C. [−3; −1; 1; 3] · D. [0,2; 0,4; 0,6; 0,8]
   - Jawaban: **1** (B). LayerNorm invarian skala, jadi hasilnya sama dengan [1, 2, 3, 4]. A adalah RMSNorm; C hanya pemusatan tanpa pembagian.
3. (hitungan) Sebuah FFN rasio 4 (dua matriks, tanpa bias) pada d = 1.536 akan diganti SwiGLU dengan jumlah parameter sama. \(d_{ff}\) SwiGLU = ?
   - A. 6.144 · B. 4.096 · C. 3.072 · D. 2.048
   - Jawaban: **1** (B). \(3d\,d_{ff}=8d^2 \Rightarrow d_{ff}=8\cdot1536/3=4.096\).
4. (hitungan) Model 8.030.261.248 parameter disimpan dalam bf16. Ukuran bobotnya kira-kira
   - A. 8,0 GB · B. 16,1 GB · C. 32,1 GB · D. 4,0 GB
   - Jawaban: **1** (B). 2 byte × 8,03 miliar = 16,06 GB (≈ 14,96 GiB). C = fp32, D = int4.
5. (hitungan) Berapa FLOPs unembedding per token pada GPT-2 small (d = 768, V = 50.257)?
   - A. 38.597.376 · B. 77.194.752 · C. 154.389.504 · D. 0 karena tied
   - Jawaban: **1** (B). Matmul 768 × 50.257 = 2 FLOPs per bobot. Tying menghemat parameter, bukan komputasi.
6. Metadata safetensors GPT-2 small melaporkan 137.022.720, sedangkan jumlah parameter 124.439.808. Mengapa?
   - A. Berkas menyimpan `lm_head` terpisah · B. Berkas menyimpan 12 buffer mask causal 1×1×1024×1024 · C. Berkas memakai float16 · D. Posisi 2.048 disimpan
   - Jawaban: **1** (B). 12 × 1.048.576 = 12.582.912 elemen buffer `attn.bias`; `lm_head` justru tidak disimpan karena tied.
7. Menurut Xiong dkk. (2020), mengapa Transformer post-LN butuh warmup learning rate?
   - A. Karena LayerNorm tidak punya parameter · B. Karena gradien parameter dekat keluaran besar saat inisialisasi · C. Karena dropout terlalu besar · D. Karena residual connection dimatikan
   - Jawaban: **1** (B). Pre-LN memberi gradien yang "well-behaved" sehingga warmup bisa dihapus.
8. Apa yang dinormalkan LayerNorm pada tensor (B, T, d)?
   - A. Setiap fitur di sepanjang batch · B. Setiap token di sepanjang d · C. Setiap posisi di sepanjang T · D. Seluruh tensor sekaligus
   - Jawaban: **1** (B). A adalah BatchNorm; LayerNorm tidak bergantung pada contoh lain sehingga sama saat training dan inferensi.
9. Pada blok pre-LN, keluaran lapis terakhir (sebelum norm akhir) sama dengan
   - A. keluaran FFN lapis terakhir saja · B. embedding + jumlah semua keluaran attention dan FFN · C. rata-rata keluaran semua lapis · D. hasil kali keluaran semua lapis
   - Jawaban: **1** (B). Inilah "residual stream sebagai jumlah" yang memungkinkan DLA.
10. Model mana yang **tidak** memakai weight tying menurut config.json resminya?
   - A. GPT-2 small · B. SmolLM2-135M · C. Llama-3.1-8B · D. Qwen3-0.6B
   - Jawaban: **2** (C). `tie_word_embeddings: false` di Llama-3.1-8B; tiga lainnya true.
11. Dalam lensa "FFN sebagai memori key–value", value neuron j adalah
   - A. baris j matriks gate \(W_1\) · B. kolom j matriks down \(W_2\) · C. bias neuron j · D. bobot attention head j
   - Jawaban: **1** (B). Key = baris \(W_1\) (dan \(W_3\) pada SwiGLU) yang mendeteksi pola; value = kolom \(W_2\) yang ditulis ke stream dengan koefisien aktivasi.
12. Sifat mana yang dimiliki LayerNorm tetapi **tidak** dimiliki RMSNorm?
   - A. Invarian terhadap perkalian skala positif · B. Invarian terhadap penambahan konstanta ke semua komponen · C. Memakai ε di dalam akar · D. Punya parameter skala \(\gamma\)
   - Jawaban: **1** (B). [11, 12, 13, 14] memberi LayerNorm sama dengan [1, 2, 3, 4], tetapi RMSNorm berbeda.

## 11. Latihan & rancangan kode pendamping

**Latihan praktik.**
1. *Cocokkan angka resmi.* Ambil `config.json` Qwen3-0.6B, hitung parameter dengan rumus §2.6 (ingat `q_norm`/`k_norm`), lalu jelaskan mengapa `safetensors.total` = 751.632.384 sedangkan rumus memberi 596.049.920. Target: selisih = 155.582.464 = V·d.
2. *Invarian norm.* Implementasikan LayerNorm dan RMSNorm dari rumus; buktikan secara numerik invarian skala keduanya dan invarian geser LayerNorm dengan vektor uji §7.4; lalu ganti ε dan lihat efeknya pada vektor kecil.
3. *Siapa yang paling penting?* Jalankan `residual_stream_stories.py`, nolkan setiap sublayer bergantian pada 120 cerita korpus, urutkan menurut kenaikan loss, dan bandingkan dengan urutan DLA. Diskusikan mengapa keduanya tidak harus sama (efek langsung vs tidak langsung).

**Rancangan berkas `modules/m12-blok-transformer/code/`.**

| Berkas | Tujuan | Antarmuka | Tingkat | Keluaran yang diharapkan |
|---|---|---|---|---|
| `blok_transformer.py` | blok pre-LN dari nol (gaya GPT-2 dan gaya Llama) dan uji paritas | `python blok_transformer.py` | [dijalankan] < 10 detik | GPT2Block (+mask) vs blok: ≤ 1e-5; `nn.TransformerEncoderLayer(norm_first=True)` + mask causal vs blok: ≤ 1e-6; LlamaMLP/LlamaRMSNorm vs SwiGLU/RMSNorm: 0,0; peringatan bila `GPT2Block` dipanggil tanpa mask |
| `hitung_parameter.py` | rumus vs jumlah nyata: GPT-2 small (shape safetensors + `num_parameters()`), Llama-3.1-8B dan Qwen3-0.6B (config + API HF) | `python hitung_parameter.py [--offline]` | [dijalankan] butuh jaringan kecuali `--offline` (pakai config tersimpan) | 124.439.808 ✓ (137.022.720 dengan buffer); 8.030.261.248 ✓; 596.049.920 ✓ (751.632.384 tersimpan); FLOPs GPT-2 dari rumus = `FlopCounterMode` (284.812.800 per token pada T = 1.024) |
| `residual_stream_stories.py` | inferensi CPU stories260K: norma per lapis, DLA, ablasi, logit lens | `python residual_stream_stories.py --prompt "Once upon a time"` | [dijalankan] < 30 detik (unduh 1,06 MB sekali lewat `hf_hub_download`) | angka §7.3: P(`,`) 0,9688, DLA 11 suku berjumlah 17,799, ablasi mlp0 → 0,0392 |

**`project/llm_mini/blocks.py` (milik M12).**
```python
class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5): ...      # weight = ones(dim); hitung di float32, cast, kali weight
class MLP(nn.Module):                                         # gaya GPT-2: Linear(d, dff) -> GELU(tanh) -> Linear(dff, d)
    def __init__(self, dim: int, hidden_dim: int | None = None, bias: bool = True, dropout: float = 0.0): ...
class SwiGLU(nn.Module):                                      # w2(silu(w1 x) * w3 x), tanpa bias
    def __init__(self, dim: int, hidden_dim: int | None = None, multiple_of: int = 4, dropout: float = 0.0): ...
    # hidden_dim None -> aturan llama2.c: int(2*4*dim/3) dibulatkan ke atas ke kelipatan multiple_of (dim 64 -> 172)
class Block(nn.Module):                                       # pre-norm: x = x + attn(norm1(x)); x = x + mlp(norm2(x))
    def __init__(self, dim: int, n_heads: int, n_kv_heads: int | None = None, hidden_dim: int | None = None,
                 norm: str = "rms", mlp: str = "swiglu", eps: float = 1e-5, dropout: float = 0.0,
                 attn: nn.Module | None = None): ...
    def forward(self, x, freqs=None, mask=None) -> torch.Tensor: ...   # (B, T, d) -> (B, T, d)
```
Ketergantungan: modul attention diambil dari `llm_mini/attention.py` (milik M10) dan RoPE dari `llm_mini/rope.py` (milik M11); nama kelasnya mengikuti stub orchestrator, dan argumen `attn` memungkinkan injeksi bila stub belum final. Hanya torch. Smoke test di `project/tests/`: (a) `Block(64, 8, 4, 172)` mempertahankan shape (2, 10, 64); (b) jumlah parameter `Block` tanpa attention = 33.024 + 128; (c) `RMSNorm` cocok dengan `F.rms_norm(x, (d,), w, 1e-5)`; (d) `SwiGLU(64).w1.weight.shape == (172, 64)`. Tingkat: [smoke] untuk forward acak; tidak ada training.

## 12. Video YouTube terverifikasi

Semua lolos `node tools/yt-verify.mjs` pada 24 Des 2026 (ok, playable, embeddable). Transkrip tidak bisa diambil (YouTube meminta PO token), jadi bukti berasal dari judul, deskripsi, dan chapter.

| ID | Judul persis | Kanal | Durasi | Tanggal | Bahasa | Bagian | Alasan cocok | Bukti |
|---|---|---|---|---|---|---|---|---|
| kCc8FmEb1nY | Let's build GPT: from scratch, in code, spelled out. | Andrej Karpathy | 1:56:20 | 2023-01-17 | Inggris | `s-residual-stream`, `s-normalisasi`, `s-ffn`, `s-dropout`, `s-tiga-keluarga` | membangun blok langkah demi langkah: FFN, residual, LayerNorm (dibandingkan dengan BatchNorm), dropout, encoder vs decoder | chapter "01:24:25 feedforward layers of transformer block", "01:26:48 residual connections", "01:32:51 layernorm (and its relationship to our previous batchnorm)", "01:37:49 … adding dropout", "01:42:39 encoder vs. decoder vs. both (?) Transformers" |
| 9-Jl0dxWQs8 | How might LLMs store facts \| Deep Learning Chapter 7 | 3Blue1Brown | 22:42 | 2024-08-31 | Inggris (subtitle id tersedia) | `s-ffn` | MLP di dalam Transformer sebagai tempat fakta, hitung parameter, superposition | chapter "6:07 Inside a multilayer perceptron", "15:38 Counting parameters", "17:04 Superposition" |
| wjZofJX0v4M | Transformers, the tech behind LLMs \| Deep Learning Chapter 5 | 3Blue1Brown | 27:14 | 2024-04-01 | Inggris (subtitle id tersedia) | `s-masuk-keluar` | embedding, unembedding, softmax: jalur masuk dan keluar | chapter "12:27 Word embeddings", "20:22 Unembedding", "22:22 Softmax with temperature" |
| Mn_9W1nCFLo | LLaMA explained: KV-Cache, Rotary Positional Embedding, RMS Norm, Grouped Query Attention, SwiGLU | Umar Jamil | 1:10:54 | 2023-08-24 | Inggris | `s-normalisasi`, `s-blok-modern` | blok gaya Llama vs Transformer asli: RMSNorm dan SwiGLU | chapter "00:02:20 Transformer vs LLaMA", "00:08:52 Normalization & RMSNorm", "01:04:07 SwiGLU Activation function" |
| l8pRSuU81PU | Let's reproduce GPT-2 (124M) | Andrej Karpathy | 4:01:26 | 2024-06-09 | Inggris | `s-masuk-keluar`, `s-hitung-parameter` | memuat checkpoint resmi, tying `wte`–`lm_head`, inisialisasi residual | chapter "00:03:39 exploring the GPT-2 (124M) OpenAI checkpoint", "01:06:14 parameter sharing wte and lm_head", "01:13:47 model initialization: std 0.02, residual init" |
| KV5gbOmHbjU | A Walkthrough of A Mathematical Framework for Transformer Circuits | Neel Nanda | 2:50:13 | 2022-10-13 | Inggris | `s-residual-stream` (pengayaan) | pembacaan panjang paper Elhage dkk. 2021, sumber kerangka residual stream | judul dan kanal penulis pendamping paper |

Video kursus sendiri `v-perjalanan-token` belum ada (storyboard §8).

## 13. Referensi

**Paper** (metadata arXiv dicek dari halaman abs pada 24 Des 2026; isi kunci dibaca dari ar5iv/HTML/PDF bila ditandai "isi").
- He, Zhang, Ren, Sun (2015/2016). Deep Residual Learning for Image Recognition. arXiv 1512.03385. https://arxiv.org/abs/1512.03385 [dicek]
- Vaswani dkk. (2017). Attention Is All You Need. NeurIPS 2017. arXiv 1706.03762. https://arxiv.org/abs/1706.03762 [dicek, isi: residual dropout, tying ×√d]
- Ba, Kiros, Hinton (2016). Layer Normalization. arXiv 1607.06450. https://arxiv.org/abs/1607.06450 [dicek, isi]
- Zhang, Sennrich (2019). Root Mean Square Layer Normalization. NeurIPS 2019. arXiv 1910.07467. https://arxiv.org/abs/1910.07467 [dicek, isi]
- Xiong dkk. (2020). On Layer Normalization in the Transformer Architecture. ICML 2020. arXiv 2002.04745. https://arxiv.org/abs/2002.04745 [dicek, isi]
- Wang dkk. (2019). Learning Deep Transformer Models for Machine Translation. ACL 2019. arXiv 1906.01787. https://arxiv.org/abs/1906.01787 [dicek, isi]
- Liu dkk. (2020). Understanding the Difficulty of Training Transformers. EMNLP 2020. arXiv 2004.08249. https://arxiv.org/abs/2004.08249 [dicek: metadata]
- Shazeer (2020). GLU Variants Improve Transformer. arXiv 2002.05202. https://arxiv.org/abs/2002.05202 [dicek, isi]
- Hendrycks, Gimpel (2016). Gaussian Error Linear Units (GELUs). arXiv 1606.08415. https://arxiv.org/abs/1606.08415 [dicek: metadata]
- Press, Wolf (2016/2017). Using the Output Embedding to Improve Language Models. EACL 2017. arXiv 1608.05859. https://arxiv.org/abs/1608.05859 [dicek, isi]
- Inan, Khosravi, Socher (2016). Tying Word Vectors and Word Classifiers. arXiv 1611.01462. https://arxiv.org/abs/1611.01462 [dicek: metadata]
- Radford dkk. (2019). Language Models are Unsupervised Multitask Learners. https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf [dicek, isi §2.3]
- Kaplan dkk. (2020). Scaling Laws for Neural Language Models. arXiv 2001.08361. https://arxiv.org/abs/2001.08361 [dicek, isi pers. 2.1–2.2]
- Touvron dkk. (2023). LLaMA: Open and Efficient Foundation Language Models. arXiv 2302.13971. https://arxiv.org/abs/2302.13971 [dicek, isi §2.2]
- Chowdhery dkk. (2022). PaLM: Scaling Language Modeling with Pathways. arXiv 2204.02311. https://arxiv.org/abs/2204.02311 [dicek, isi: dropout]
- Liu, Bauer, Manning (2025). Drop Dropout on Single-Epoch Language Model Pretraining. Findings ACL 2025. arXiv 2505.24788. https://arxiv.org/abs/2505.24788 [dicek, isi]
- Geva, Schuster, Berant, Levy (2021). Transformer Feed-Forward Layers Are Key-Value Memories. EMNLP 2021. arXiv 2012.14913. https://arxiv.org/abs/2012.14913 [dicek, isi]
- Geva, Caciularu, Wang, Goldberg (2022). Transformer Feed-Forward Layers Build Predictions by Promoting Concepts in the Vocabulary Space. EMNLP 2022. arXiv 2203.14680. https://arxiv.org/abs/2203.14680 [dicek, isi]
- Dai dkk. (2021/2022). Knowledge Neurons in Pretrained Transformers. ACL 2022. arXiv 2104.08696. https://arxiv.org/abs/2104.08696 [dicek: metadata]
- Niu, Liu, Zhu, Penn (2024). What does the Knowledge Neuron Thesis Have to do with Knowledge? ICLR 2024. arXiv 2405.02421. https://arxiv.org/abs/2405.02421 [dicek, isi]
- Hase, Bansal, Kim, Ghandeharioun (2023). Does Localization Inform Editing? NeurIPS 2023. arXiv 2301.04213. https://arxiv.org/abs/2301.04213 [dicek: metadata]
- Elhage dkk. (2021). A Mathematical Framework for Transformer Circuits. https://transformer-circuits.pub/2021/framework/index.html [dicek, isi]
- Henry dkk. (2020). Query-Key Normalization for Transformers. Findings EMNLP 2020. arXiv 2010.04245. https://arxiv.org/abs/2010.04245 [dicek: metadata]
- Kim dkk. (2025). Peri-LN: Revisiting Normalization Layer in the Transformer Architecture. ICML 2025. arXiv 2502.02732. https://arxiv.org/abs/2502.02732 [dicek: abstrak]
- Sun dkk. (2025). The Curse of Depth in Large Language Models. NeurIPS 2025. arXiv 2502.05795. https://arxiv.org/abs/2502.05795 [dicek: abstrak]
- Zhu, Chen, He, LeCun, Liu (2025). Transformers without Normalization. CVPR 2025. arXiv 2503.10622. https://arxiv.org/abs/2503.10622 [dicek: abstrak]
- Sun, Chen, Kolter, Liu (2024). Massive Activations in Large Language Models. COLM 2024. arXiv 2402.17762. https://arxiv.org/abs/2402.17762 [dicek: metadata]
- Zhu dkk. (2024). Hyper-Connections. arXiv 2409.19606. https://arxiv.org/abs/2409.19606 [dicek: metadata]
- Xie dkk. (2025). mHC: Manifold-Constrained Hyper-Connections. arXiv 2512.24880. https://arxiv.org/abs/2512.24880 [dicek, isi HTML]
- Kimi Team (2026). Attention Residuals. arXiv 2603.15031. https://arxiv.org/abs/2603.15031 [dicek, isi PDF]
- Kimi Team (2026). Kimi K3: Open Frontier Intelligence. arXiv 2607.24653. https://arxiv.org/abs/2607.24653 [dicek, isi HTML §2.2]
- Qiu dkk. (2026). On the Design of Qwen3.8-Next Architecture: Evaluation, Efficiency, and Training Stability. arXiv 2608.30320. https://arxiv.org/abs/2608.30320 [dicek, isi PDF §2.2]
- Wang dkk. (2022). DeepNet: Scaling Transformers to 1,000 Layers. arXiv 2203.00555. https://arxiv.org/abs/2203.00555 [dicek: metadata]
- OLMo Team (2024). 2 OLMo 2 Furious. arXiv 2501.00656. https://arxiv.org/abs/2501.00656 [dicek: metadata]
- Gemma Team (2024). Gemma 2. arXiv 2408.00118. https://arxiv.org/abs/2408.00118 [dicek: metadata]

**Dokumentasi, konfigurasi, repositori.**
- PyTorch `nn.LayerNorm`, `nn.RMSNorm`, `nn.TransformerEncoderLayer`: https://docs.pytorch.org/docs/stable/generated/torch.nn.LayerNorm.html, https://docs.pytorch.org/docs/stable/generated/torch.nn.RMSNorm.html, https://docs.pytorch.org/docs/stable/generated/torch.nn.TransformerEncoderLayer.html [dicek]
- `torch/utils/flop_counter.py`: https://github.com/pytorch/pytorch/blob/main/torch/utils/flop_counter.py [dicek]
- Transformers GPT-2 dan `PreTrainedModel`: https://huggingface.co/docs/transformers/model_doc/gpt2, https://huggingface.co/docs/transformers/main_classes/model [dicek]
- safetensors dan huggingface_hub API: https://huggingface.co/docs/safetensors/api/torch, https://huggingface.co/docs/huggingface_hub/package_reference/hf_api (koneksi ditolak saat dicek; signature dari paket terpasang)
- llama2.c `model.py`: https://raw.githubusercontent.com/karpathy/llama2.c/master/model.py [dicek]
- stories260K readme: https://huggingface.co/karpathy/tinyllamas/raw/main/stories260K/readme.md [dicek]; API repo (lisensi MIT): https://huggingface.co/api/models/karpathy/tinyllamas [dicek]
- README `openai/gpt-2` (koreksi 117M/345M): https://raw.githubusercontent.com/openai/gpt-2/master/README.md [dicek]
- config.json dan API: https://huggingface.co/openai-community/gpt2, https://huggingface.co/HuggingFaceTB/SmolLM2-135M, https://huggingface.co/Qwen/Qwen3-0.6B, https://huggingface.co/Qwen/Qwen3-8B, https://huggingface.co/mistralai/Mistral-7B-v0.3, https://huggingface.co/allenai/OLMo-2-1124-7B, https://huggingface.co/meta-llama/Llama-3.1-8B (config dari mirror unsloth), https://huggingface.co/Qwen/Qwen4-35B-A3B, https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash, https://huggingface.co/moonshotai/Kimi-K3 [dicek]
- Tool yang ditautkan: LLM Visualization https://bbycroft.net/llm, Transformer Explainer https://poloclub.github.io/transformer-explainer/, Netron https://netron.app/ [dicek: HTTP 200]

**Cara membaca paper terpenting.**
- *Xiong dkk. 2020.* Mulai dari Gambar 1 (dua blok) dan abstrak; lompati bukti mean field, baca pernyataan Teorema 1 (skala gradien lapis terakhir post-LN vs pre-LN) dan gambar norma gradien per lapis; tutup dengan eksperimen "tanpa warmup". Pertanyaan pegangan: di mana norm diletakkan, dan apa akibatnya pada gradien saat inisialisasi?
- *Geva dkk. 2021.* Bagian 2 berisi penulisan ulang FFN sebagai memori (cukup satu persamaan); bagian 3 cara mencari pola pemicu key; bagian 4 proyeksi value ke vocabulary. Bandingkan langsung dengan `lab-ffn-memori`, dan perhatikan bahwa model yang mereka pakai berbeda dari stories260K.
- *Elhage dkk. 2021.* Baca "Transformer Overview" dan "Virtual Weights and the Residual Stream as a Communication Channel"; abaikan dulu sirkuit attention. Kosakata "membaca/menulis ke subruang" dari sini.
- *Shazeer 2020.* Empat halaman: definisi GLU dan varian (bagian 2), tabel perplexity (bagian 3). Kalimat "reduce the number of hidden units by a factor of 2/3" adalah inti `lab-swiglu`.
- *Laporan Kimi K3 §2.2 + paper Qwen3.8-Next §2.2.* Untuk `s-residual-2026`, baca persamaan AttnRes (K3 pers. 8–10) dan Tabel 5 Qwen (pre-norm vs mHC vs GR); jangan menyimpulkan lebih dari klaim penulis.

## 14. Glosarium modul

**Istilah milik M12 (`meta.terms`).**
- **Residual connection**: pembungkus \(x\mapsto x+f(x)\) yang menambahkan keluaran sublayer ke inputnya, sehingga ada jalur identitas untuk sinyal dan gradien (He dkk. 2016).
- **Residual stream**: vektor berdimensi d per token yang mengalir dari embedding sampai norm akhir dan merupakan jumlah embedding serta semua keluaran sublayer; kanal tempat setiap sublayer membaca dan menulis.
- **Layer normalization**: normalisasi per token di sepanjang dimensi fitur: kurangi rata-rata, bagi dengan simpangan baku (ε di dalam akar), lalu skala γ dan geser β; LayerNorm.
- **RMSNorm**: varian LayerNorm tanpa pengurangan rata-rata dan tanpa β; membagi dengan root mean square vektor; d parameter per norm.
- **Pre-LN**: letak norm di awal cabang sublayer, \(x+F(\mathrm{Norm}(x))\); jalur residual tetap polos; butuh norm akhir.
- **Post-LN**: letak norm sesudah penjumlahan residual, \(\mathrm{Norm}(x+F(x))\); dipakai Transformer 2017 dan BERT; butuh warmup.
- **Feed-forward network**: sublayer per token \(d\to d_{ff}\to d\) dengan aktivasi (ReLU, GELU, atau gerbang SwiGLU); FFN atau MLP blok.
- **SwiGLU**: FFN bergerbang \(W_2(\mathrm{SiLU}(W_1x)\odot W_3x)\) dengan tiga matriks dan tanpa bias (Shazeer 2020).
- **Unembedding**: matriks \(W_U\in\mathbb R^{V\times d}\) (`lm_head`) yang mengubah stream ternormalisasi menjadi logit vocabulary.
- **Weight tying**: memakai matriks yang sama untuk embedding input dan unembedding (\(W_U=E\)); menghemat V·d parameter.
- **Encoder-only**: arsitektur tumpukan blok self-attention dua arah tanpa mask causal (mis. BERT).
- **Decoder-only**: arsitektur tumpukan blok self-attention dengan mask causal untuk prediksi token berikutnya (GPT, Llama).
- **d_model**: lebar residual stream, d; dimensi embedding dan keluaran setiap sublayer.
- **d_ff**: lebar lapis tengah FFN (`intermediate_size`); 4d pada FFN dua matriks, ±2,67–3,5d pada FFN bergerbang.
- **FLOPs**: jumlah operasi floating-point; satu perkalian matriks–vektor \(n\times m\) ≈ 2nm FLOPs; forward LLM ≈ 2 FLOPs per parameter per token ditambah suku attention.

**Istilah tambahan (tidak dimiliki modul lain).**
- **QK-norm**: normalisasi q dan k sebelum dot product attention untuk stabilitas (Henry dkk. 2020; Qwen3, OLMo 2, Gemma 3).
- **GEGLU**: varian GLU dengan GELU sebagai gerbang; dipakai Gemma (`gelu_pytorch_tanh`).
- **Norm akhir**: norm sesudah blok terakhir pada pre-LN, sebelum unembedding (`ln_f`, `model.norm`).
- **BatchNorm**: normalisasi per fitur di sepanjang batch dengan statistik berjalan saat inferensi; tidak dipakai di LLM.
- **Hyper-connections**: residual stream dilebarkan menjadi n cabang dengan matriks baca, tulis, dan campur yang dilatih.
- **mHC**: hyper-connections dengan matriks campur dibatasi doubly stochastic lewat Sinkhorn–Knopp (DeepSeek).
- **Attention Residuals (AttnRes)**: penjumlahan residual diganti softmax attention atas keluaran lapis-lapis sebelumnya dengan pseudo-query per lapis (Kimi).
- **Gated Residual (GR)**: stream 4 cabang yang dibaca lewat gerbang elementwise dan ditulis dengan skalar per cabang (Qwen).
- **Peri-LN**: norm diletakkan di sekeliling sublayer (input dan keluaran).
- **Logit soft-capping**: membatasi logit dengan \(c\tanh(z/c)\) (Gemma 2; Gemma 4 `final_logit_softcapping` 30).
- **Knowledge neuron**: klaim bahwa neuron FFN tertentu menyimpan fakta tertentu; diperdebatkan (Niu dkk. 2024).
- **Massive activation**: nilai sangat besar di beberapa dimensi stream pada posisi tertentu (mis. posisi 0 GPT-2).

## 15. Catatan ketidakpastian & koreksi

**Belum terverifikasi atau hanya sebagian.**
1. Persamaan lengkap Gated Residual: yang dibaca hanya deskripsi, pers. 21–28 (bentuk umum HC di paper Qwen3.8-Next) dan Tabel 5 dari ekstraksi teks PDF; bentuk persis gerbang GR (dimensi `hc_lowrank`, letak norm grup) belum dibaca utuh.
2. Batasan \(\mathcal H^{pre}\) dan \(\mathcal H^{post}\) di mHC: hanya \(\mathcal H^{res}\) (doubly stochastic) yang dibaca dari paper mHC; "sigmoid" berasal dari paper Qwen yang mengutip mHC.
3. Arti `attn_res_block_size: 12` di config Kimi K3 (S = 12 lapis per blok, atau satuan lain) belum dicocokkan dengan teks laporan K3.
4. (Terjawab saat verifikasi) Definisi aktivasi `situ` Kimi K3 = SiTU-GLU dengan \(\beta_1\) = 4 dan \(\beta_2\) = 25 (laporan K3, bagian Stable LatentMoE); lihat §5.
5. (Terjawab saat verifikasi) `torch.nn.RMSNorm(eps=None)` untuk input bf16: docstring torch 2.16.0 menyatakan ε bawaan = epsilon tipe komputasi (opmath), yaitu `finfo(float32).eps` untuk fp16/bf16/fp32; uji bf16 identik dengan `eps=1.1920929e-07`.
6. Rumus soft-capping \(c\tanh(z/c)\) di glosarium tidak dibaca ulang dari paper Gemma 2 hari ini (hanya nilai config Gemma 4 = 30 yang dicek).
7. Venue dan afiliasi Hyper-Connections (arXiv 2409.19606) tidak dicek; hanya judul, penulis pertama, dan tanggal.
8. Tafsir suku attention Kaplan sebagai "rata-rata konteks causal" adalah pengamatan riset ini, bukan pernyataan Kaplan dkk.
9. Nilai `ffn_dim_multiplier`/`multiple_of` Llama 3 tidak dibuka; yang dipakai hanya rasio 3,5 dari config.
10. "Training ≈ 6N FLOPs per token" dicantumkan sebagai aturan praktis; rinciannya milik M16.
11. Halaman dokumentasi safetensors dan huggingface_hub menolak koneksi saat dicek; signature diambil dari paket terpasang.
12. ID video kuliah CS336 2025 "Lec. 3: Architectures, Hyperparameters" tidak ditemukan dari halaman playlist, jadi tidak dicantumkan.
13. Angka "4 kalimat, 77 posisi" untuk norma GPT-2 adalah sampel kecil; pola naik monoton dan massive activation posisi 0 konsisten, tetapi angka persis bergantung kalimat.
14. Nilai norma gradien FFN terakhir post-LN "±1,6" pada gambar Xiong dkk. (2020) tidak bisa dicek dari teks (hanya terbaca di gambar); dihapus dari §2.2 saat verifikasi. Pola kualitatifnya (post-LN tetap, pre-LN menurun saat L bertambah) tetap dipakai.

**Koreksi dan catatan terhadap spesifikasi.**
1. Outline `s-ffn` menulis "\(d_{ff}\approx\tfrac83 d\)": benar untuk kesetaraan parameter, tetapi model terbuka memakai rasio 2,67–4 (Llama 3.1 dan Mistral 3,5; Qwen3 3,0; Gemma 4 GeGLU 4,0). Halaman sebaiknya menulis "8/3 untuk kesetaraan; model nyata memilih rasio lain".
2. `lab-ffn-memori`: dengan tokenizer 512 token, neuron lapis awal stories260K hampir semuanya detektor potongan kata tunggal; pola kontekstual baru muncul di lapis 3–4. Bila lab hanya menampilkan 24 neuron pilihan tanpa statistik, pembaca akan menyimpulkan berlebihan. Statistik semua neuron (median agree10 0,06) wajib ditampilkan.
3. Definisi titik tangkap `mlp_act[l]` di `LM` (FOUNDATION-SPEC §3.2) belum ditetapkan. R04 memakai pre-activation gate \(z=W_1\hat x\) untuk `lab-inspektur-layer`, M12 memakai \(\mathrm{SiLU}(W_1\hat x)\odot W_3\hat x\). Usul untuk Fase 0B: dua titik tangkap, `mlp_pre[l]` (gate sebelum SiLU) dan `mlp_act[l]` (sesudah perkalian gerbang).
4. `lab-norm` "simulasi norma gradien pada tumpukan 24 layer acak": prediksi Xiong dkk. adalah gradien post-LN membesar ke arah keluaran dan gradien lapis terakhir pre-LN mengecil saat L bertambah; pre-LN di simulasi kita tidak datar sempurna (lapis 1 sedikit lebih besar). Halaman harus menyebut ini simulasi mainan.
5. FACTS §3 "GPT-2 small: 124.439.808; metadata 137.022.720" kini terverifikasi di mesin (bukan hanya hitungan pramuka): naikkan ke [mesin].
6. Paper GPT-2 menyebut 117M untuk model terkecil; angka yang benar 124M (README resmi mengakui kesalahan hitung). Modul lain yang mengutip "GPT-2 117M" perlu catatan.
7. Pramuka S2 §3C benar soal Qwen3-0.6B (lm_head tersimpan walau tied) dan rumus gaya Llama; tambahan dari riset ini: OLMo 2 butuh QK-norm atas seluruh proyeksi (H·hd + KV·hd), bukan per head.
8. Nama `post_attention_layernorm` di kelas HF Llama adalah norm sebelum FFN (pre-norm); jangan dibaca sebagai post-LN.

### Log verifikasi (24 December 2026)

Verifikator independen; alat: `inspect.signature` dan uji ulang di `.work/venv` (torch 2.16.0+cpu, transformers 5.27.1, safetensors 0.8.0, huggingface_hub 2.8.0), HF API dan `config.json`, halaman abs/HTML arXiv, teks PDF yang diunduh riset, `tools/yt-verify.mjs`, serta forward numpy stories260K yang ditulis ulang dari nol. Skrip: `.work/scratch/verifikasi-M12/`.

| Klaim | Verdict | Sumber | Perubahan |
|---|---|---|---|
| mHC: arXiv 2512.24880, Xie dkk., v1 31 Des 2025, v2 5 Jan 2026; overhead waktu 6,7% pada n = 4; Sinkhorn–Knopp ke Birkhoff polytope | benar | arxiv.org/abs dan /html/2512.24880 | — |
| DeepSeek-V4-Flash: `hc_mult` 4, `hc_sinkhorn_iters` 20, `hc_eps` 1e-6, ε 1e-6, tidak tied, `attention_dropout` 0; repo dibuat 22 Apr 2026; README menyebut mHC | benar | HF API, config.json, README | — |
| Attention Residuals: arXiv 2603.15031, Kimi Team, 16 Mar 2026; Kimi Linear 48B/3B, 1,4T token; setara compute 1,25×; latensi inferensi < 2%; pseudo-query \(w_l\) per lapis + RMSNorm | benar | arxiv abs + teks PDF | — |
| Kimi K3: arXiv 2607.24653 (27 Jul 2026); config `attn_res_block_size` 12, ε 1e-5, tidak tied, `hidden_act` situ, `activation_situ_beta` 4,0; ±2,5× efisiensi scaling vs K2 sebagai efek gabungan | benar | arxiv abs, config.json, teks HTML laporan | definisi SiTU-GLU ditambahkan (§5, §15 butir 4) |
| Qwen3.8-Next: arXiv 2608.30320, Qiu dkk., 31 Agu 2026; "four branches … elementwise gate"; Tabel 5 loss 1,617 / 1,596 / 1,594 / 1,590 dan rata-rata 50,91 / 52,49 / 54,47 / 54,66; sigmoid lebih baik daripada tanh | benar | arxiv abs + teks PDF | — |
| Qwen4-35B-A3B: repo dibuat 3 Des 2026, Apache-2.0; model card "Gated Residual: Number of Branches: 4, Bottleneck Rank: 256"; `hc_count` 4, `hc_lowrank` 256, ε 1e-6, tidak tied, `partial_rotary_factor` 0,25 | benar | HF API, config.json, README | — |
| Gemma 4 31B: `final_logit_softcapping` 30, tied, `gelu_pytorch_tanh`, \(d_{ff}/d\) = 21.504/5.376 = 4,0, ε 1e-6 | benar | config `google/gemma-4-31B` dan `-it` | — |
| Peri-LN: arXiv 2502.02732, Kim dkk., 4 Feb 2025, ICML 2025, "silently adopting", eksperimen sampai 3,2B | benar | arxiv abs + html | — |
| Curse of Depth: arXiv 2502.05795, Sun dkk., 9 Feb 2025, NeurIPS 2025, "nearly half of the layers" | benar | arxiv abs | — |
| DyT: arXiv 2503.10622, Zhu, Chen, He, LeCun, Liu, 13 Mar 2025, CVPR 2025 | benar | arxiv abs | — |
| Drop Dropout: arXiv 2505.24788, Liu, Bauer, Manning, 30 Mei 2025, Findings ACL | benar | arxiv abs | — |
| GPT-2 small 124.439.808; metadata safetensors 137.022.720; `num_parameters(exclude_embeddings=True)` 85.056.000 | benar | HF API + dijalankan ulang | — |
| Rumus gaya Llama = `safetensors.total`: SmolLM2-135M, Qwen3-8B, Mistral-7B-v0.3, OLMo-2-1124-7B, Llama-3.1-8B; Qwen3-0.6B 596.049.920 unik vs 751.632.384 tersimpan | benar | HF API + config.json, dihitung ulang | — |
| `tie_word_embeddings` untuk 15 model §2.5 dan `attention_dropout` 0,0 | benar | config.json | — |
| `FlopCounterMode` GPT-2 T = 128 dan 1.024 (32.228.179.968; 291.648.307.200; rincian addmm/mm/bmm) | benar | dijalankan ulang | — |
| Tabel FLOPs §5 dan rasio terhadap 2N (0,97; 1,07; rentang 0,96–1,02) | benar | dihitung ulang Python | — |
| Signature 8 fungsi `meta.fns` dan versi paket | benar | `inspect.signature` di venv | — |
| `nn.RMSNorm(eps=None)` = `finfo(x.dtype).eps` | **salah** | docstring torch 2.16.0: epsilon tipe komputasi (opmath), fp16/bf16/fp32 → `finfo(float32).eps`; uji bf16 identik dengan `eps=1.1920929e-07` | diperbaiki di §0, §2.2, §4.6, §15 butir 5, Fakta |
| `GPT2Block` tanpa `attention_mask` = attention dua arah | **sebagian salah** | uji ulang (gangguan acak pada token terakhir): eager/backend belum di-set → keluaran posisi 0 berubah 0,0043 (dua arah); sdpa → 0,0 (causal) | diperbaiki di §0, §4.2, §9, Fakta |
| RMSNorm vektor kecil, `eps=None` → 0,2546 | **salah kecil** (pembulatan) | torch float32: 0,254652 → 0,2547 | diperbaiki di §2.2 |
| Vektor uji LayerNorm/RMSNorm §2.2 dan §7.4 (termasuk affine, invarian skala/geser) | benar | NumPy + torch float64 | — |
| Vektor uji stories260K: ids, P(`,`) 0,9688, logit 17,7994, top-5, 11 suku DLA, ablasi, norma, dua prompt lain | benar | forward numpy independen dari `stories260K.bin` + `tok512.bin` | format tokenizer dan id dua prompt ditambahkan di §3.2 |
| GELU/SiLU, minimum, gerbang, selisih GELU eksak–tanh 4,73 × 10⁻⁴ | benar | dihitung ulang | catatan simetri ±2,70 di §2.3 |
| Contoh Sinkhorn → 0,585786 | benar | dihitung ulang | — |
| 6 video §12 (judul, kanal, durasi, tanggal, chapter) | benar | `tools/yt-verify.mjs` (ok, playable, embeddable) | — |
| Wang dkk. 2019 (30/25 lapis, 0,4–2,4 BLEU, 1,6×, 3×); RMSNorm "dispensable", 7%–64%; kutipan abstrak Xiong dkk. | benar | arxiv abs | — |
| Niu dkk.: ICLR 2024 Spotlight; kutipan "do not store knowledge, but rather complex 'token expression patterns'" | benar | arxiv abs + html | — |
| Xiong dkk.: norma gradien FFN terakhir post-LN "±1,6" | tidak terverifikasi (hanya terbaca di gambar) | — | dihapus dari §2.2; §15 butir 14 |
| Lisensi `karpathy/tinyllamas` MIT; `.bin` = 264.128 float (260.032 + 4.096 `freq_cis`) | benar | HF API + header berkas | — |

### Fakta lintas modul

- GPT-2 small: per blok 7.087.872 (attention 2.362.368, FFN 4.722.432, dua LayerNorm 3.072); total 124.439.808; metadata safetensors 137.022.720 = parameter + 12 buffer `attn.bias` [1, 1, 1024, 1024]; `num_parameters(exclude_embeddings=True)` = 85.056.000 — model.safetensors resmi + transformers 5.27.1 [mesin], 2026-12-24
- Rumus gaya Llama = `safetensors.total` API HF: SmolLM2-135M 134.515.008; Llama-3.1-8B 8.030.261.248; Mistral-7B-v0.3 7.248.023.552; OLMo-2-1124-7B 7.298.617.344 (QK-norm atas seluruh proyeksi); Qwen3-8B 8.190.735.360; Qwen3-0.6B 596.049.920 unik vs 751.632.384 tersimpan — config.json + huggingface.co/api/models, 2026-12-24
- `tie_word_embeddings` true: GPT-2, SmolLM2-135M, SmolLM3-3B, Qwen3-0.6B, Phi-4-mini, Gemma 4 31B; false: Llama-3.1-8B, Mistral-7B-v0.3, Qwen3-8B, OLMo-2-1124-7B, DeepSeek-V3, DeepSeek-V4-Flash, Kimi K3, Qwen4-35B-A3B, gpt-oss-20b — config.json, 2026-12-24
- stories260K `.pt`: `model_args` dropout 0,05 dan multiple_of 4; batch 128, lr 1e-3, max_iters 100.000, weight_decay 0,01, beta2 0,99, warmup 1.000, grad_clip 1,0, bfloat16; iter_num 98.000; best_val_loss 1,2968; state_dict 48 tensor = 292.800 elemen (output.weight tied ikut tersimpan) — stories260K.pt + readme resmi [mesin], 2026-12-24
- stories260K pada 120 cerita korpus260k: loss 1,2815; DLA ke token benar FFN 75%, attention 20%, embedding 5%; ablasi nol FFN menaikkan loss lebih banyak daripada attention di setiap lapis — inferensi CPU [mesin], 2026-12-24
- stories260K "Once upon a time": logit `,` 17,7994 (p 0,9688), DLA 11 suku berjumlah sama (galat 7,6e-6); nolkan mlp0 → P(`,`) 0,0392 — inferensi CPU [mesin], 2026-12-24
- FlopCounterMode GPT-2 small T = 1.024: 291.648.307.200 FLOPs = addmm 173.946.175.488 + mm lm_head 79.047.426.048 + bmm attention 38.654.705.664, sama dengan T·L·24d² + 2dV·T + 4LT²d; attention dihitung penuh walau causal — torch 2.16.0 [mesin], 2026-12-24
- transformers 5.27.1: `GPT2Block` yang dipanggil tanpa `attention_mask` melakukan attention dua arah pada backend `eager` (dan bila backend belum di-set), tetapi causal pada `sdpa`; mask causal dibuat di level model — dijalankan [mesin], 2026-12-24
- torch 2.16.0 `nn.TransformerEncoderLayer` bawaan: dim_feedforward 2048, dropout 0,1, activation relu, layer_norm_eps 1e-5, batch_first False, norm_first False (post-LN), bias True — introspeksi [mesin], 2026-12-24
- torch 2.16.0 `nn.RMSNorm(eps=None)` memakai epsilon tipe komputasi (opmath): finfo(float32).eps = 1,19e-7 untuk fp16/bf16/fp32 (fp64: eps float64), bukan ε config; HF LlamaRMSNorm menghitung di float32, cast, lalu × weight; Gemma memakai (1 + weight) dengan weight diinisialisasi nol — introspeksi [mesin], 2026-12-24
- GPT-2 small bobot resmi: norma residual stream 5,06 → 438,4 (posisi ≥ 1); posisi 0 sampai ±3.115; norma FFN > attention di blok 1–10 — inferensi CPU [mesin], 2026-12-24
- PaLM dilatih tanpa dropout (0,1 untuk finetuning); Liu, Bauer & Manning (Findings ACL 2025): tanpa dropout lebih baik pada pretraining satu epoch — arXiv 2204.02311, 2505.24788, 2026-12-24
- Xiong dkk. (ICML 2020): post-LN → gradien besar dekat keluaran saat inisialisasi sehingga butuh warmup; pre-LN bisa tanpa warmup — ar5iv 2002.04745, 2026-12-24
- mHC (arXiv 2512.24880): H_res diproyeksikan ke matriks doubly stochastic dengan Sinkhorn–Knopp; overhead 6,7% pada n = 4; config DeepSeek-V4-Flash `hc_mult` 4, `hc_sinkhorn_iters` 20, `hc_eps` 1e-6 — arXiv + config.json, 2026-12-24
- Attention Residuals (arXiv 2603.15031): \(h_l=\sum_i\alpha_{i\to l}v_i\) dengan α = softmax dari \(w_l^\top\mathrm{RMSNorm}(k_i)\); Block AttnRes O(Ld) → O(Nd), setara compute 1,25×, latensi inferensi < 2%; Kimi K3 memakai Block AttnRes (`attn_res_block_size` 12) — arXiv 2603.15031, 2607.24653, 2026-12-24
- Gated Residual (arXiv 2608.30320): 4 cabang, baca elementwise, tulis skalar per cabang, tanpa H_res; Tabel 5 loss pre-norm 1,617, mHC dinamis 1,594, GR 1,590; Qwen4-35B-A3B "Gated Residual: 4 branches, bottleneck rank 256" (`hc_count` 4, `hc_lowrank` 256) — arXiv + model card + config, 2026-12-24
- README `openai/gpt-2`: "our original parameter counts were wrong" (small pernah disebut 117M, medium 345M) — raw.githubusercontent.com/openai/gpt-2, 2026-12-24
- llama2.c `FeedForward`: hidden_dim = multiple_of × ceil(int(2·4d/3) / multiple_of) (stories260K 64 → 172); tying `tok_embeddings.weight = output.weight`; dropout di attention, wo, w2, dan embedding — github karpathy/llama2.c model.py, 2026-12-24
- Kaplan dkk. 2020: \(N\approx2d_{model}n_{layer}(2d_{attn}+d_{ff})=12n_{layer}d_{model}^2\) tanpa embedding; \(C_{forward}\approx2N+2n_{layer}n_{ctx}d_{model}\) — arXiv 2001.08361 (PDF), 2026-12-24
