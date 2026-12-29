# R18 — Attention untuk Konteks Sejuta Token: Sparse, Linear & Compressed
> Riset swarm • Tanggal: 2026-12-24 • Modul: modules/m18-attention-sejuta-token/ • Status: final

## 0. Ringkasan untuk builder

1. **Satu kalimat modul:** konteks sejuta token tidak dicapai dengan "attention yang lebih cepat", tetapi dengan **tiga gagasan tahan lama**: (a) *pilih sebagian* (attention jarang ber-indexer), (b) *mampatkan* (KV dimampatkan di sepanjang urutan), (c) *ganti dengan state berukuran tetap* (linear attention delta rule). Model 2026 menyusun ketiganya per layer.
2. **Hitungan pembuka (wajib, aha #1):** attention penuh pada \(T = 10^6\) = \(10^{12}\) pasangan per head per layer; satu matriks skor fp16 = 2 TB (1.862,6 GiB). Pada model hipotetis 60 layer dengan \(n_h d_h = 4096\) dan 17 miliar parameter aktif, FLOPs attention saat prefill 1M token ≈ **28,9×** FLOPs seluruh parameternya (10⁴ token: 0,29×; 10⁵: 2,9×). Di bawah ±30 ribu token parameter mendominasi; di atas itu attention mendominasi.
3. **Attention jarang = skor murah lalu top-k.** DeepSeek Sparse Attention (DSA, DeepSeek-V3.2): \(I_{t,s}=\sum_{j=1}^{H^I} w^I_{t,j}\,\mathrm{ReLU}(q^I_{t,j}\cdot k^I_s)\), lalu attention MLA hanya atas **2.048 token** dengan skor tertinggi. Indexer dilatih dengan **KL ke distribusi attention utama** (warm-up 2,1 miliar token, lalu 943,7 miliar token sparse), bukan lewat loss bahasa.
4. **Aha #2 (paling bernilai): indexer itu sendiri masih kuadratik.** Hitungan teoretis \(T\cdot k\cdot B\) vs \(T^2\) memberi 488× lebih sedikit pasangan pada 1M token (kB = 2.048). Klaim MiniMax hanya **28,4×**. Model biaya kami dengan dimensi MiniMax-M3 (64 head × 128 utama, 4 head × 128 indexer) memberi **28,3×** rata-rata prefill 1M, karena skor indexer atas semua token tetap \(O(T^2)\). Angka vendor masuk akal, dan sekaligus menunjukkan batas berikutnya.
5. **Attention terkompresi memampatkan di sumbu urutan.** DeepSeek-V4: CSA memampatkan tiap **4** token menjadi satu entri KV (dengan jendela tumpang-tindih) lalu memilih top-k entri (512 di Flash, 1.024 di Pro); HCA memampatkan tiap **128** token dan attention padat atas semuanya; keduanya ditambah jendela geser 128 token mentah. Bedakan dari MLA (M17), yang memampatkan per token di sumbu fitur.
6. **Sparse ≠ hemat memori.** MSA (MiniMax-M3) dan QSA (Qwen4) tetap menyimpan seluruh K dan V; yang berkurang hanya komputasi dan byte yang dibaca per token. Cache MiniMax-M3 pada 1M token ±134 GiB (bf16, hitungan kami). Yang mengecilkan cache adalah kompresi (DeepSeek-V4 ±5,3 GiB) dan state tetap (layer linear).
7. **Delta rule = memori asosiatif yang bisa menimpa.** \(S_t = S_{t-1}(I-\beta_t k_t k_t^\top)+\beta_t v_t k_t^\top\), \(o_t=S_t q_t\). Untuk key ternormalisasi: \(S_t k_t=(1-\beta_t)S_{t-1}k_t+\beta_t v_t\). Contoh dua pasangan (§2.4) menunjukkan simpan–ambil yang eksak untuk key ortogonal, interferensi untuk key tidak ortogonal, dan penimpaan nilai yang eksak (linear attention biasa malah menjumlahkan).
8. **Kapasitas (aha #3):** state \(d\times d\) hanya muat ±d pasangan ber-key ortogonal tanpa interferensi. Percobaan kami (d = 16): key ortogonal galat 0 sampai N = 16, lalu naik (N = 20: 0,38); key acak sudah berinterferensi sejak N = 2; softmax attention yang menyimpan semuanya tetap ±0 (N = 64: 0,017) tetapi memorinya tumbuh dengan N. **Linear attention bukan attention yang dipercepat; ia mekanisme memori berbeda.**
9. **Gating** (Mamba-2, Gated DeltaNet): faktor \(\alpha_t\in(0,1)\) melupakan semua isi state sekaligus; delta rule menimpa satu asosiasi. Gated DeltaNet (Yang, Kautz & Hatamizadeh, ICLR 2025) menggabungkan keduanya; KDA (Kimi Linear) mengganti \(\alpha_t\) skalar per head dengan gerbang per kanal \(\mathrm{Diag}(\boldsymbol\alpha_t)\).
10. **Pola hibrida 3:1** terbaca langsung di config: Qwen3-Next, Qwen3.5, Qwen4 (`layer_types`, `full_attention_interval` 4), Kimi Linear dan Kimi K3 (`linear_attn_config`), MiniMax-M1 7:1 (`attn_type_list`). Bukti: ablasi Kimi Linear (3:1 terbaik; 7:1 validasi lebih buruk; 1:1 loss serupa tetapi lebih mahal) dan studi pihak ketiga 72 model (arXiv 2507.06457: recall naik tajam bila layer penuh lebih rapat dari 3:1; rekomendasi 3:1 sampai 6:1).
11. **Kode yang terbukti:** bentuk rekuren gated delta rule = bentuk paralelnya (galat 7,8·10⁻¹⁶ float64; 3,0·10⁻⁷ float32) dan = fungsi referensi `torch_recurrent_gated_delta_rule`/`torch_chunk_gated_delta_rule` transformers 5.27.1 (galat ≤ 7,5·10⁻⁸). Smoke test layer mini 600 langkah, 18 detik CPU, loss 2,66 → 1,13.
12. **Pola "model mini acak dari konfigurasi"** (kartu fungsi modul ini): `AutoConfig.for_model(model_type, **kwargs)` + `AutoModelForCausalLM.from_config(cfg)` membangun Qwen3.5, Kimi Linear, DeepSeek-V3.2, DeepSeek-V4, Gemma 4, gpt-oss berukuran ratusan ribu parameter dalam < 1 detik (gpt-oss pertama ±7 detik karena impor). transformers 5.27.1 menerjemahkan `compress_ratios` DeepSeek-V4 menjadi `layer_types` (`sliding_attention`, `compressed_sparse_attention`, `heavily_compressed_attention`).
13. **Klaim vendor wajib tampil sebagai klaim:** DeepSeek-V4-Pro "27% of single-token inference FLOPs and 10% of KV cache compared with DeepSeek-V3.2" pada 1M token. Model kasar kami: rasio FLOPs 0,26 pada 1M, **0,55 pada 128K, 0,96 pada 4K**. Pada konteks pendek V4-Pro (49B aktif) sama mahalnya dengan V3.2 (37B aktif). Misconception "27% berlaku di semua beban kerja" dibantah dengan angka.
14. **Batas klaim:** hampir semua angka efisiensi dan "setara attention penuh" berasal dari vendor sendiri. MiniMax (29 Okt 2025) menjelaskan mengapa M2 kembali ke attention penuh: hibrida lightning yang tampak setara di benchmark kecil punya "clear deficits in complex, multi-hop reasoning tasks" pada skala besar, infrastrukturnya belum matang, dan linear attention "far more sensitive to numerical precision". Tujuh bulan kemudian (Juni 2026) MiniMax-M3 memakai attention jarang (MSA), bukan linear.
15. **"Transformer murni masih arsitektur semua LLM terbaik" keliru untuk model terbuka 2026:** dari 16 config resmi yang dibaca, hanya MiniMax-M2 yang seluruh layernya attention penuh biasa. Untuk model tertutup (GPT-6.x, Claude, Gemini) arsitekturnya **tidak diketahui**.
16. **Lab paling bernilai:** `lab-linear-attention` (kapasitas terasa) dan `lab-indexer` (selama indexer menemukan blok yang benar, galat keluaran 0,036; bila meleset, galat 1,30 dan jawaban hilang). Keduanya memakai generator `Rng` bersama, sehingga vektor uji Python bisa dicocokkan di JavaScript.
17. **Jebakan terbesar:** (a) mengira sparse attention mengecilkan KV cache; (b) lupa biaya indexer \(O(T^2)\); (c) membaca indeks `kda_layers`/`full_attn_layers` Kimi sebagai berbasis 0 (berbasis **1**); (d) lupa entri terakhir `compress_ratios` DeepSeek-V4 adalah layer MTP; (e) konvensi state: paper GDN memakai \(S\in\mathbb{R}^{d_v\times d_k}\), kode HF dan Kimi memakai \(d_k\times d_v\) (transpos).

## 1. Urutan pengajaran yang direkomendasikan

| # | Anchor | Isi | Gambar / lab | Menit |
|---|---|---|---|---|
| 1 | `s-kenapa-sejuta` | Hitungan pasangan, memori matriks, FLOPs prefill vs parameter, KV cache per token (tautan M17); untuk apa konteks sejuta token; tiga gagasan tahan lama | G1, pengantar `lab-pola-sparsity-3d` | 20 |
| 2 | `s-sparse-indexed` | Jendela geser sebagai sparsity tetap (tautan M17), lalu sparsity terpelajar: lightning indexer, top-k token (DSA), top-k blok per grup (MSA), micro-blok (QSA), indexer bersama antar-layer; cara melatih indexer (KL); biaya \(T\cdot k\cdot B\) + indexer \(O(T^2)\) | G2, `lab-indexer`, `lab-pola-sparsity-3d` | 30 |
| 3 | `s-compressed` | Memampatkan KV di sumbu urutan: CSA (rasio 4, tumpang-tindih, lalu top-k), HCA (rasio 128, padat), jendela 128, layer berselang; beda dengan MLA | G3, `lab-pola-sparsity-3d` | 20 |
| 4 | `s-linear-delta` | Attention sebagai memori asosiatif → linear attention → delta rule (penurunan SGD, contoh dua pasangan) → kapasitas → gating (GDN) → KDA; bentuk rekuren vs paralel; kerabat SSM (tautan M21) | G4, `lab-linear-attention` | 35 |
| 5 | `s-hibrida` | Mengapa tidak semua layer linear; bukti rasio 3:1; peran layer penuh yang tersisa (pencarian eksak, NoPE di Kimi Linear); hibrida ganda Qwen4 (linear + sparse) | G5 | 15 |
| 6 | `s-pola-layer` | Membaca `layer_types`, `full_attention_interval`, `linear_attn_config`, `compress_ratios`, `attn_type_list`, `sparse_attention_config`, `indexer_types`, `hybrid_override_pattern`; pola model mini acak | `lab-peta-layer` | 20 |
| 7 | `s-biaya-nyata` | Rumus cache dan FLOPs per skema; tabel preset 4K/128K/1M; klaim vendor sebagai klaim; cek ulang 27%, 28,4×, 2% | `lab-biaya-sejuta` | 25 |
| 8 | `s-batas-klaim` | Yang sudah dan belum diverifikasi pihak ketiga; studi kasus MiniMax M1 → M2 → M3; bukti dan kritik kualitas linear attention; pertanyaan terbuka; garis waktu | G6 | 15 |

Alasan urutan: biaya dulu (motivasi), lalu tiga gagasan dari yang paling mudah dibayangkan (memilih) ke yang paling asing (state tetap), lalu cara menyusunnya (hibrida), cara membacanya di config, berapa biayanya, dan apa yang belum terbukti. Tidak ada anchor tambahan. Peta anatomi menyorot `seg-mixer`. Total 180 menit sesuai spesifikasi.

## 2. Penjelasan konsep inti

### 2.1 Mengapa sejuta token memaksa perubahan (`s-kenapa-sejuta`)

**Intuisi.** Attention penuh membandingkan setiap token dengan setiap token sebelumnya. Melipatgandakan konteks 10× melipatgandakan pasangan 100×. Pada sejuta token, bahkan menyimpan *satu* matriks skor saja tidak mungkin.

**Definisi dan hitungan wajib.** Untuk konteks T, satu head di satu layer:
$$ \text{pasangan penuh}=T^2,\qquad \text{pasangan causal}=\frac{T(T+1)}{2},\qquad \text{memori matriks fp16}=2T^2\ \text{byte}. $$

| T | \(T^2\) | causal | matriks fp16 per head per layer |
|---|---|---|---|
| 10.000 | 1,0·10⁸ | 5,0·10⁷ | 200 MB (190,7 MiB) |
| 100.000 | 1,0·10¹⁰ | 5,0·10⁹ | 20 GB (18,6 GiB) |
| 1.000.000 | 1,0·10¹² | 5,0·10¹¹ | 2 TB (1.862,6 GiB) |
| 1.048.576 (2²⁰) | 1,1·10¹² | 5,5·10¹¹ | 2 TiB (sama dengan FACTS-RISET R10) |

FlashAttention (M17) menghindari *menyimpan* matriks ini, tetapi tidak menghindari *menghitungnya*. FLOPs skor + campur value per layer saat prefill: \(4\,n_h d_h T^2\) (dua matmul; versi causal kira-kira separuhnya). FLOPs parameter: \(2N_{\text{aktif}}\) per token.

**Contoh angka (model hipotetis 60 layer, \(n_h d_h = 4096\), 17 miliar parameter aktif, non-causal):**

| T | FLOPs attention prefill (60 layer) | FLOPs parameter \(2N T\) | rasio |
|---|---|---|---|
| 10⁴ | 9,83·10¹³ | 3,40·10¹⁴ | 0,29 |
| 10⁵ | 9,83·10¹⁵ | 3,40·10¹⁵ | 2,89 |
| 10⁶ | 9,83·10¹⁷ | 3,40·10¹⁶ | 28,9 |

Saat decode, satu token baru di posisi \(T=10^6\) butuh 9,83·10¹¹ FLOPs attention vs 3,4·10¹⁰ FLOPs parameter (rasio sama, 28,9). Selain itu decode harus membaca seluruh KV cache (M17 `s-kv-cache-memori`): Llama 3.1 8B memakai 128 KiB per token, jadi 1M token = 128 GiB per sekuens (hipotetis; konteks resminya 131.072).

**Untuk apa konteks sepanjang itu (kata vendor, bukan bukti kegunaan):** abstrak MSA menyebut "agentic workflows, repository-scale code reasoning, and persistent memory"; DeepSeek-V4 menulis konteks 1M membuat "long-horizon tasks and further test-time scaling more feasible"; Kimi K3 menyebut "million-token agentic RL with persistent rollout and sandbox states". Konteks berisi riwayat agent, repositori kode, dokumen panjang, dan rantai penalaran panjang.

**Tiga gagasan tahan lama (bahan G1).**
| Gagasan | Pertanyaan yang dijawab | Teknik 2025–2026 | Yang dikorbankan |
|---|---|---|---|
| Pilih sebagian | token mana yang layak dihitung penuh? | DSA, MSA, QSA, `indexed_attention` | token yang tidak terpilih tidak terlihat sama sekali di layer itu |
| Mampatkan | bisakah banyak token diringkas jadi satu entri? | CSA (4×), HCA (128×) | detail di dalam satu entri melebur |
| Ganti dengan state tetap | bisakah masa lalu diringkas jadi matriks berukuran tetap? | Gated DeltaNet, KDA, lightning attention (dan SSM, M21) | kapasitas terbatas, interferensi |

**Miskonsepsi.** "Konteks sejuta token berarti model memperhatikan semua token." Di DeepSeek-V3.2 setiap query di setiap layer hanya melihat 2.048 token; di MiniMax-M3 16 blok × 128 = 2.048 token per grup; di layer HCA DeepSeek-V4 sejuta token dilebur menjadi 8.192 entri; di layer linear tidak ada token yang disimpan sama sekali, hanya state. "Konteks 1M" adalah janji bahwa token mana pun *bisa* memengaruhi keluaran, bukan bahwa semua pasangan dihitung.

### 2.2 Attention jarang dengan indexer (`s-sparse-indexed`)

**Dari sparsity tetap ke sparsity terpelajar.** Jendela geser (M17 `s-sliding-window`) adalah sparsity *geometris*: polanya ditentukan posisi. Attention jarang ber-indexer adalah sparsity *terpelajar*: polanya ditentukan isi, per query. Pendahulunya: NSA (Yuan dkk., arXiv 2502.11089, 16 Feb 2025, ACL 2025) dengan tiga cabang "coarse-grained token compression", "fine-grained token selection", dan jendela; MoBA (Moonshot, arXiv 2502.13189, 18 Feb 2025) dengan pemilihan blok.

**Definisi (DSA, DeepSeek-V3.2, arXiv 2512.02556 §2.1).** Untuk query token \(h_t\) dan token sebelumnya \(h_s\):
$$ I_{t,s}=\sum_{j=1}^{H^I} w^I_{t,j}\cdot \mathrm{ReLU}\!\left(q^I_{t,j}\cdot k^I_s\right),\qquad u_t=\mathrm{Attn}\big(h_t,\{c_s \mid I_{t,s}\in \mathrm{Top\text{-}k}(I_{t,:})\}\big). $$
- \(H^I\) head indexer (V3.2: 64), dimensi \(d^I\) (128), satu key indexer per token (gaya MQA), bobot per head \(w^I_{t,j}\) bergantung pada query. Paper: "We choose ReLU as the activation function for throughput consideration" dan indexer "can be implemented in FP8".
- Top-k: 2.048 token per query (config `index_topk` 2048). Attention utama tetap MLA (M17) atas entri terpilih.
- Kode transformers 5.27.1 (`DeepseekV32Indexer`) menulis rumus yang sama dengan skala eksplisit: `index_score = Σ_h weight·ReLU(softmax_scale·(q·k))`, `softmax_scale` = \(d_I^{-1/2}\), bobot dikali \(H_I^{-1/2}\); transform Hadamard dan kernel FP8 versi referensi dilewati karena ortogonal ("Hq·Hk = q·k").

**Apa yang dilatih dan bagaimana (paper §2.1.1).** Top-k tidak terdiferensialkan, jadi indexer tidak bisa belajar dari loss bahasa.
1. *Dense warm-up*: attention tetap padat, semua parameter dibekukan kecuali indexer. Target \(p_{t,:}\) = skor attention utama dijumlah atas head lalu dinormalisasi L1. Loss \(\mathcal{L}^I=\sum_t D_{KL}(p_{t,:}\,\|\,\mathrm{Softmax}(I_{t,:}))\). lr 10⁻³, 1.000 langkah × 16 sekuens × 128K token = **2,1 miliar token**.
2. *Sparse training*: pemilihan top-k aktif, semua parameter dilatih; KL hanya atas himpunan terpilih \(\mathcal{S}_t\); indexer hanya menerima gradien dari \(\mathcal{L}^I\), model utama hanya dari loss bahasa. lr 7,3·10⁻⁶, 15.000 langkah × 480 × 128K = **943,7 miliar token**. Titik awal: DeepSeek-V3.1-Terminus; satu-satunya perubahan arsitektur adalah DSA.

MSA (arXiv 2606.13392) memakai resep serupa: KL dengan teacher di-*stopgrad*, warm-up indexer saat attention masih penuh, dan **blok lokal selalu dipilih** untuk stabilitas.

**Varian yang terlihat di model rilis.**
| Varian | Unit yang dipilih | Parameter (config) | Model |
|---|---|---|---|
| DSA | token | indexer 64 × 128, top-2048 | DeepSeek-V3.2; GLM-5 ("adopts DSA", abstrak 2602.15763) |
| `indexed_attention` + indexer bersama | token | indexer 32 × 128, top-2048; `indexer_types` full/shared | Mistral Large 4 (44 full / 28 shared), GLM-5.4 (21 / 57) |
| MSA | blok 128 token, per grup GQA | 4 head indexer × 128, top-16 blok, 1 blok lokal, skor blok = max | MiniMax-M3 (57 dari 60 layer) |
| QSA | micro-blok 4 token (key indexer dirata-rata) | 4 head × 128, 1 key head, anggaran 2.048 token = 512 blok | Qwen4-35B-A3B (10 layer), Qwen3.8-Flash-Next |
| CSA | entri KV terkompresi (4 token) | 64 × 128, top-512/1.024 | DeepSeek-V4 (§2.3) |

"Shared" (kode `MistralLarge4TextAttention`): layer bertipe `shared` memakai ulang top-k dari layer `full` sebelumnya (`skip_topk`), jadi indexer tidak dihitung di setiap layer.

**Biaya (penurunan wajib).** Dengan blok berukuran B dan k blok terpilih, tiap query menghitung \(\min(T, kB)\) pasangan:
$$ \text{pasangan sparse}=T\cdot\min(T,kB)\quad\text{vs}\quad T^2,\qquad \text{rasio}=\frac{T}{\min(T,kB)}. $$
Untuk \(kB = 2048\) (MiniMax-M3 16 × 128, juga DSA top-2048): 4,9× lebih sedikit pada 10⁴ token, 48,8× pada 10⁵, **488×** pada 10⁶. Tetapi indexer menilai *semua* token: \(2H_I d_I T\) FLOPs per query, tetap \(O(T^2)\) untuk seluruh sekuens. Paper DSA menulisnya terang: "Although the lightning indexer still has a complexity of \(\mathcal{O}(L^2)\), it requires much less computation compared with MLA in DeepSeek-V3.1-Terminus."

**Contoh angka (cek klaim 28,4×).** Per query di posisi \(t = 10^6\), satu layer, dimensi MiniMax-M3 (64 head × 128; indexer 4 × 128; 2.048 kunci):
- penuh \(4\cdot64\cdot128\cdot10^6 = 3{,}28\cdot10^{10}\); utama \(4\cdot64\cdot128\cdot2048=6{,}71\cdot10^{7}\); indexer \(2\cdot4\cdot128\cdot10^6=1{,}02\cdot10^{9}\);
- penuh / (utama + indexer) = **30,0×**; dirata-rata atas semua posisi prefill 1M: **28,3×** (T = 10⁶; 28,4× bila T = 2²⁰, dicek ulang verifikator); tanpa indexer 488×.
Klaim paper: "reducing per-token attention compute by 28.4x at 1M context" (model 109B; konfigurasi model itu tidak kami cek, jadi kecocokan ini indikatif). Untuk DSA (MLA 128 head, mode absorbed) per query pada 128K: padat 3,65·10¹⁰, utama 5,70·10⁸, indexer 2,15·10⁹ → 13,4× (22,2× bila FLOPs FP8 indexer dihitung separuh).

**Miskonsepsi.** "Indexer membuat attention linear." Tidak: inti attention menjadi \(O(Tk)\), tetapi pemilihan tetap \(O(T^2)\) dengan konstanta kecil. Pada 1M token, hitungan di atas menunjukkan indexer sudah memakan ±94% FLOPs attention MSA per query (1,02·10⁹ dari 1,09·10⁹).

### 2.3 Attention terkompresi (`s-compressed`)

**Intuisi.** Daripada memilih token, ringkas setiap kelompok m token berturut-turut menjadi satu entri KV. Pada m = 4, cache dan pasangan tinggal seperempat; pada m = 128, sejuta token tinggal 8.192 entri.

**Definisi (DeepSeek-V4, arXiv 2606.19348 §2.3; kode `DeepseekV4Compressor`).** Dari hidden state \(H\), proyeksikan entri KV \(C=H W^{KV}\) dan bobot kompresi \(Z=H W^{Z}\) (dimensi c = 512). Untuk kelompok \(g\) berisi m token:
$$ C^{\text{Comp}}_g=\sum_{j\in g}\mathrm{softmax}_{j\in g}\big(Z_j+B_{j \bmod m}\big)\odot C_j , $$
softmax dihitung per kanal atas token di dalam kelompok, \(B\) bias posisi terlatih (`position_bias` berbentuk \(m\times\) dimensi). Kode: `compressed = (kv * gate.softmax(dim=2)).sum(dim=2)`, lalu RMSNorm dan RoPE di posisi awal kelompok.

| | CSA (Compressed Sparse Attention) | HCA (Heavily Compressed Attention) |
|---|---|---|
| rasio | m = 4 | m′ = 128 |
| tumpang-tindih | ya: dua deret \(C^a, C^b\); entri g menggabungkan \(C^a\) jendela sebelumnya dan \(C^b\) jendela sekarang | tidak |
| pemilihan | lightning indexer (64 × 128) atas key indexer yang juga dimampatkan; top-k entri (Flash 512, Pro 1.024) | tidak ada: attention padat atas semua entri yang sudah lengkap |
| inti attention | MQA: satu entri menjadi K **dan** V sekaligus | sama |
| tambahan | jendela geser 128 token mentah; attention sink; RoPE parsial (64 dimensi terakhir); RMSNorm per head | sama |

Paper: "CSA ... first compresses the KV cache of every m tokens into one entry, and then applies DeepSeek Sparse Attention ... HCA ... consolidating the KV cache of every m′ (≫ m) tokens into a single entry." Kausalitas: query hanya melihat kelompok yang **sudah lengkap**; token di kelompok yang belum lengkap dilihat lewat cabang jendela ("In order to strictly preserve causality in CSA and HCA, each query attends to only preceding compressed KV blocks").

**Susunan layer (config + paper §4).** V4-Flash: 2 layer jendela murni, lalu CSA dan HCA berselang (21 CSA + 20 HCA). V4-Pro: 2 layer HCA, lalu berselang (30 CSA + 31 HCA). `compress_ratios` berisi satu entri lebih banyak dari jumlah layer: entri terakhir (0) untuk layer MTP.

**Contoh angka (T = 2²⁰).** CSA menyimpan 262.144 entri per layer dan memilih 1.024 (Pro) + 128 entri jendela per query. HCA menyimpan 8.192 entri dan memakai semuanya + 128. Format simpan: "BF16 precision is used for the rotary positional embedding (RoPE) dimensions, while FP8 precision is applied to the remaining dimensions" (±separuh dari bf16 murni): 64 × 2 + 448 × 1 = 576 byte per entri.

**Bedakan tiga jenis "kompresi KV".**
| Teknik | Sumbu yang dimampatkan | Jumlah entri cache | Modul |
|---|---|---|---|
| MLA | fitur (per token: laten 512 + 64) | T | M17 |
| CSA/HCA | urutan (m token → 1 entri) | T/4 atau T/128 | M18 |
| QSA | hanya key **indexer** (rata-rata 4 token); KV utama utuh | T (+ T/4 key indexer) | M18 |
| kuantisasi cache | bit per angka | T | M38 |

**Miskonsepsi.** "Kompresi = membuang token." CSA/HCA tidak membuang token; semua token ikut menyumbang ke ringkasan, dengan bobot terpelajar. Yang hilang adalah kemampuan membedakan token di dalam satu kelompok, sehingga DeepSeek tetap memasang jendela 128 token mentah dan memakai layer CSA (rasio kecil) berselang dengan HCA (rasio besar).

### 2.4 Linear attention dan delta rule (`s-linear-delta`)

**Langkah 1: attention sebagai memori asosiatif.** Softmax attention menyimpan semua pasangan (key, value) dan membacanya dengan query. Bila \(\exp(q\cdot k)\) diganti hasil kali fitur \(\phi(q)^\top\phi(k)\) (Katharopoulos dkk., "Transformers are RNNs", arXiv 2006.16236, ICML 2020), jumlah atas masa lalu bisa diringkas:
$$ o_t=\sum_{i\le t} v_i\,\phi(k_i)^\top\phi(q_t)=\Big(\underbrace{\sum_{i\le t} v_i\phi(k_i)^\top}_{S_t}\Big)\phi(q_t),\qquad S_t=S_{t-1}+v_t\phi(k_t)^\top . $$
\(S_t\) berukuran \(d_v\times d_k\), **tidak tumbuh** dengan t: biaya per token konstan, inilah "Transformer sebagai RNN". (Normalisasi penyebut di paper asli diabaikan di sini; model 2025–2026 menormalisasi q dan k dengan L2 sebagai gantinya.)

**Langkah 2: kapasitas (penurunan wajib).** Pembacaan dengan key \(k_j\): \(S k_j = \sum_i v_i (k_i^\top k_j) = v_j\|k_j\|^2 + \sum_{i\ne j} v_i (k_i^\top k_j)\). Suku kedua adalah *crosstalk*. Ia nol hanya bila semua key saling ortogonal, dan di ruang \(\mathbb{R}^{d}\) paling banyak ada **d** vektor saling ortogonal. Jadi state \(d\times d\) menyimpan paling banyak ±d pasangan tanpa interferensi. Schlag, Irie & Schmidhuber (arXiv 2102.11174, ICML 2021) menurunkan batas ini dari kesetaraan linear attention dengan *fast weight memories*; paper Gated DeltaNet merangkumnya: "the number of orthogonal key-value pairs they can store is bounded by the model's dimensionality ... 'memory collisions' become inevitable."

**Langkah 3: delta rule (tulis–hapus).** Alih-alih menambah buta, tulis hanya *koreksi*: berapa jauh memori sekarang meleset untuk key ini.
$$ S_t=S_{t-1}-\beta_t\,(S_{t-1}k_t-v_t)\,k_t^\top=S_{t-1}\big(I-\beta_t k_t k_t^\top\big)+\beta_t v_t k_t^\top,\qquad o_t=S_t q_t . $$
Penurunan sebagai SGD: loss regresi daring \(\mathcal{L}(S)=\tfrac12\|S k_t-v_t\|^2\) punya gradien \(\nabla_S\mathcal{L}=(S k_t-v_t)k_t^\top\). Satu langkah SGD dengan laju \(\beta_t\) memberi persis rumus di atas (paper GDN: "the delta rule optimizing the online regression objective ... via test-time stochastic gradient descent"). Sifat kunci untuk \(\|k_t\|=1\):
$$ S_t k_t = S_{t-1}k_t(1-\beta_t)+\beta_t v_t . $$
Dengan \(\beta_t=1\), key yang baru ditulis diambil kembali **eksak**; dengan \(\beta_t<1\), prediksi lama dan nilai baru diinterpolasi.

**Contoh angka wajib (dijalankan, `delta_rule.py`).** \(S_0=0\), \(\beta=1\).
1. Simpan \(k_1=[1,0]\), \(v_1=[1,2]\): \(S_1=v_1k_1^\top=\begin{bmatrix}1&0\\2&0\end{bmatrix}\).
2. Simpan \(k_2=[0,1]\), \(v_2=[3,-1]\): \(S_2=S_1(I-k_2k_2^\top)+v_2k_2^\top=\begin{bmatrix}1&3\\2&-1\end{bmatrix}\).
3. Ambil: \(S_2k_1=[1,2]=v_1\) ✓, \(S_2k_2=[3,-1]=v_2\) ✓ (key ortogonal: eksak, juga untuk linear attention biasa).
4. **Key tidak ortogonal** \(k_2=[0{,}6;0{,}8]\): linear attention biasa \(S=\begin{bmatrix}2{,}8&2{,}4\\1{,}4&-0{,}8\end{bmatrix}\) mengambil \(k_1\to[2{,}8;1{,}4]\) dan \(k_2\to[3{,}6;0{,}2]\) (keduanya salah). Delta rule \(S=\begin{bmatrix}2{,}44&1{,}92\\0{,}68&-1{,}76\end{bmatrix}\): \(k_2\to[3;-1]\) eksak, \(k_1\to[2{,}44;0{,}68]\) (tertimpa sebagian, karena \(k_1\cdot k_2=0{,}6\)).
5. **Menimpa nilai** untuk \(k_1\) menjadi \([-2;5]\) dari \(S_2\): delta rule mengambil \([-2;5]\) dan \(k_2\) tetap \([3;-1]\); linear attention biasa mengambil \([-1;7]\) (jumlah lama + baru).
6. \(\beta=0{,}5\) saat menimpa: ambil \(k_1\to[-0{,}5;3{,}5]=0{,}5[1;2]+0{,}5[-2;5]\) (sesuai sifat kunci).
7. Gating \(\alpha=0{,}5\) saat menulis \(k_2\) (dari \(S_1\)): \(k_1\to[0{,}5;1]\) (semua isi lama melemah separuh), \(k_2\to[3;-1]\).

**Langkah 4: gating.** Mamba-2 (Dao & Gu, arXiv 2405.21060) memakai \(S_t=\alpha_tS_{t-1}+v_tk_t^\top\): satu faktor melupakan semua asosiasi sekaligus. Delta rule menimpa satu asosiasi tetapi tidak bisa cepat "mengosongkan" memori. **Gated delta rule** (Yang, Kautz & Hatamizadeh, arXiv 2412.06464, ICLR 2025):
$$ S_t=S_{t-1}\Big(\alpha_t\big(I-\beta_t k_t k_t^\top\big)\Big)+\beta_t v_t k_t^\top,\qquad \alpha_t\in(0,1). $$
Paper: "gating enables rapid memory erasure while the delta rule facilitates targeted updates"; \(\alpha_t\to0\) mengosongkan, \(\alpha_t\to1\) kembali ke delta rule murni.

**KDA (Kimi Delta Attention, arXiv 2510.26692).** Konvensi Kimi \(S\in\mathbb{R}^{d_k\times d_v}\):
$$ S_t=\big(I-\beta_tk_tk_t^\top\big)\mathrm{Diag}(\boldsymbol\alpha_t)S_{t-1}+\beta_tk_tv_t^\top,\qquad o_t=S_t^\top q_t . $$
Bedanya: \(\boldsymbol\alpha_t\in\mathbb{R}^{d_k}\), laju lupa per kanal fitur ("each feature dimension maintains an independent forgetting rate"), bukan satu skalar per head.

**Parametrisasi nyata (kode `Qwen3_5GatedDeltaNet`, transformers 5.27.1).** `in_proj_qkv` → konvolusi kausal depthwise kernel 4 + SiLU → pecah q, k, v → normalisasi L2 untuk q dan k → q dikali \(d_k^{-1/2}\); \(\beta_t=\sigma(b_t)\); \(\log\alpha_t=g_t=-\exp(A_{\log})\cdot\mathrm{softplus}(a_t+\text{dt\_bias})\) (gaya diskretisasi Mamba); keluaran lewat RMSNorm bergerbang dengan \(z_t\) (`in_proj_z`) lalu `out_proj`. Head key boleh lebih sedikit dari head value (Qwen3.5-397B: 16 head key, 64 head value; gaya GQA terbalik).

**Langkah 5: bentuk rekuren = bentuk paralel (dasar `project/llm_mini/linear_attention.py`).** Misalkan \(u_t=\beta_t(v_t-\alpha_tS_{t-1}k_t)\); maka \(S_t=\alpha_tS_{t-1}+u_tk_t^\top\) dan \(S_t=\sum_{i\le t}\frac{\gamma_t}{\gamma_i}u_ik_i^\top\) dengan \(\gamma_t=\prod_{j\le t}\alpha_j\). Substitusi memberi sistem segitiga bawah:
$$ (I+\mathrm{diag}(\beta)A)\,U=\mathrm{diag}(\beta)V,\quad A_{ti}=\tfrac{\gamma_t}{\gamma_i}k_t^\top k_i\ (i<t);\qquad O=\big((QK^\top)\odot\Gamma\odot M\big)U, $$
\(\Gamma_{ti}=\gamma_t/\gamma_i\), M mask causal termasuk diagonal. Bentuk paralel ini dipakai untuk training (versi chunk: sistem diselesaikan per potongan 64 token, "UT transform"/representasi WY; Yang dkk. 2024, arXiv 2406.06484). Saat decode yang dipakai bentuk rekuren: satu langkah per token, state tetap.

**Langkah 6: kapasitas terukur (dijalankan, d = 16, seed 18).** Galat = rata-rata \(\|Sk_i-v_i\|^2/\|v_i\|^2\):
| N pasangan | linear biasa | delta (β 1) | delta, key ortogonal | gated α 0,95 | softmax s = 8 |
|---|---|---|---|---|---|
| 4 | 0,143 | 0,071 | 0,000 | 0,079 | 0,000 |
| 8 | 0,434 | 0,407 | 0,000 | 0,423 | 0,001 |
| 16 | 1,145 | 0,733 | 0,000 | 0,736 | 0,003 |
| 20 | 1,314 | 0,772 | 0,381 | 0,756 | 0,003 |
| 32 | 2,523 | 1,069 | 1,007 | 0,884 | 0,006 |
| 64 | 3,998 | 1,723 | 1,659 | 1,269 | 0,017 |
Bacaan: key ortogonal sempurna sampai N = d = 16, lalu galat muncul begitu key ke-17 tidak bisa lagi ortogonal. Softmax hampir sempurna untuk semua N karena menyimpan N vektor (memori tumbuh). Pada N = 24 galat delta per posisi: 6 pasangan terakhir < 0,1, pasangan awal 1,1–1,9 (yang lama tertimpa). Metrik "dikenali" (argmax kosinus ke value yang benar) pada N = 32: linear 0,69, delta 0,44, delta-ortogonal 0,59, gated 0,34, softmax 1,00. Delta rule dengan β = 1 terlalu agresif menimpa untuk key acak; β terpelajar per token (σ(b)) yang membuatnya berguna. Pada N = 16: galat β 0,25 / 0,5 / 1 = 0,689 / 0,561 / 0,733.

**Hubungan dengan state-space model (cukup 2 kalimat, rinci di M21).** Mamba-2 adalah linear attention dengan peluruhan skalar (\(S_t=\alpha_tS_{t-1}+v_tk_t^\top\)); Gated DeltaNet = aturan Mamba-2 + koreksi delta (judul paper: "Improving Mamba2 with Delta Rule"). Mamba (Gu & Dao, arXiv 2312.00752) dan SSM lain dibahas di M21.

**Miskonsepsi.** "Linear attention adalah attention yang dipercepat." Ia bukan aproksimasi softmax yang makin tepat bila dihitung cepat; ia memori berukuran tetap yang *meringkas* masa lalu dengan kapasitas ±d pasangan per head. Karena itu ia dipasang bersama layer attention penuh.

### 2.5 Pola hibrida 3:1 (`s-hibrida`)

**Intuisi.** Layer linear murah dan menyimpan ringkasan; layer attention penuh mahal tetapi bisa mengambil token mana pun dengan tepat. Sedikit layer penuh di sela banyak layer linear memberi "jalur pencarian eksak" berkala.

**Pola di config resmi (24 Des 2026).**
| Model | Pola | Layer penuh berupa |
|---|---|---|
| MiniMax-M1 (2025-06) | 7 lightning : 1 softmax (80 layer: 70 + 10) | softmax GQA |
| Qwen3-Next-80B-A3B (2025-09) | 3 GDN : 1 (48 = 36 + 12) | gated attention, 2 KV head × 256 |
| Kimi-Linear-48B-A3B (2025-10) | 3 KDA : 1 (27 = 20 + 7) | MLA tanpa RoPE |
| Qwen3.5-397B-A17B (2026-02) | 3 GDN : 1 (60 = 45 + 15) | gated attention |
| Kimi K3 (2026-06) | 69 KDA + 24 MLA | MLA tanpa RoPE (`mla_use_nope`) |
| Qwen4-35B-A3B (2026-12) | 3 GDN : 1 (40 = 30 + 10) | **QSA** (attention jarang): hibrida ganda |

**Bukti untuk rasio.**
- Ablasi Kimi Linear (penulis sendiri): "the 3:1 ratio ... yielded the best results, achieving the lowest training and validation losses ... a higher ratio (e.g., 7:1) produced a comparable training loss but led to significantly worse validation performance, while a lower ratio (e.g., 1:1) maintained a similar validation loss but at the cost of increased inference overhead ... the pure full-attention baseline (0:1) performed poorly."
- Studi sistematis pihak ketiga (arXiv 2507.06457; 72 model: 36 berukuran 340M/20B token dan 36 berukuran 1,3B/100B token, enam varian linear × lima rasio): "While language modeling remains stable across linear-to-full attention ratios, recall significantly improves with increased full attention layers, particularly below a 3:1 ratio"; rekomendasi "HGRN-2 or GatedDeltaNet with a linear-to-full ratio between 3:1 and 6:1".

**Peran layer penuh yang tersisa.** Kimi Linear: "Long-context retrieval remains the primary bottleneck for pure linear attention, we therefore hybridize KDA with a small number of full global-attention (Full MLA) layers." Layer MLA itu tanpa RoPE (NoPE); informasi posisi diserahkan ke KDA (FACTS-RISET R11), dan NoPE memungkinkan konversi ke MQA murni saat inferensi. Di Qwen3.8-Flash-Next (model Qwen Agustus 2026 yang juga memakai GDN + QSA), layer penuh itu diganti QSA saat continued pretraining (arXiv 2608.30320: "at continued-pretraining time those full-attention layers are replaced by Qwen Sparse Attention (QSA)"); model card Qwen4-35B-A3B hanya menyebut "a hybrid of linear attention and sparse attention" tanpa merinci cara melatihnya.

**Biaya hibrida.** Cache hanya tumbuh di layer penuh: Qwen3.5-397B pada 1M token: 15 layer × 2 × 2 × 256 × 2 byte × T ≈ 30 GiB, ditambah state tetap 45 layer × (64 × 128 × 128 × 4 byte) ≈ 180 MiB. Bandingkan 60 layer penuh dengan dimensi sama: ±120 GiB.

**Miskonsepsi.** "Hibrida = kompromi yang selalu lebih buruk dari attention penuh." Menurut penulis Kimi Linear, hibrida 3:1 mereka melampaui MLA penuh pada resep training identik (klaim penulis; belum direplikasi pihak ketiga, §2.8).

### 2.6 Membaca pola dari konfigurasi (`s-pola-layer`)

Tidak ada nama field standar. Daftar yang ditemukan di 16 config resmi (dibuka 24 Des 2026; sidecar `peta_layer`):
| Field | Arti | Model |
|---|---|---|
| `layer_types` | daftar jenis per layer: `sliding_attention`, `full_attention`, `linear_attention`, `indexed_attention` | gpt-oss, Gemma 4, Qwen3.5, Qwen4, Mistral Large 4, GLM-5.4, Step-5 |
| `full_attention_interval` | tiap layer ke-n penuh, sisanya linear | Qwen3-Next (4), juga ada di Qwen3.5/Qwen4 |
| `linear_attn_config.kda_layers` / `full_attn_layers` | nomor layer **berbasis 1** | Kimi Linear, Kimi K3 |
| `compress_ratios` | 0 = jendela saja, 4 = CSA, 128 = HCA; entri terakhir = layer MTP | DeepSeek-V4 |
| `index_topk`, `index_n_heads`, `index_head_dim` | ukuran indexer | DeepSeek-V3.2/V4, Mistral Large 4, GLM-5.4 |
| `indexer_types` | `full` menghitung indexer, `shared` memakai ulang top-k layer full sebelumnya | Mistral Large 4, GLM-5.4 |
| `sparse_attention_config` | `sparse_block_size` 128, `sparse_topk_blocks` 16, `sparse_num_index_heads` 4, `sparse_local_block` 1, `sparse_attention_freq` per layer | MiniMax-M3 |
| `indexer_budget`, `indexer_compress_ratio` | anggaran token (2.048) dan ukuran micro-blok (4) | Qwen4 |
| `attn_type_list` | 0 = lightning (linear), 1 = softmax | MiniMax-M1, M2 |
| `hybrid_override_pattern` | string huruf: M Mamba-2, E MoE, * attention | Nemotron-H (M21) |

**transformers 5.27.1 menormalkan** banyak field lama menjadi `layer_types` saat config dimuat (diintrospeksi): `compress_ratios` DeepSeek-V4 → `sliding_attention` / `compressed_sparse_attention` / `heavily_compressed_attention` + `compress_rates` `{csa: 4, hca: 128}`; MiniMax-M3 → 3 `full_attention` + 57 `indexed_attention` (+ `index_block_size` 128, `index_topk_blocks` 16, `index_local_blocks` 1); Qwen4 → 30 `linear_attention` + 10 `indexed_attention`; Kimi K3 → 69 `linear_attention` + 24 `full_attention`; Nemotron-H → huruf M dipetakan ke `linear_attention`. Jadi untuk lab, baca config.json mentah (yang dipublikasikan vendor) dan tampilkan juga tafsiran transformers sebagai catatan.

**Pola "model mini acak dari konfigurasi"** (kartu fungsi §4): buat config kecil dengan field pola yang sama, bangun model berbobot acak, lalu cetak kelas mixer per layer. Hasil terukur ada di §4.3.

### 2.7 Biaya nyata per skema (`s-biaya-nyata`)

**Rumus (per layer, satu sekuens, decode satu token di posisi T; b byte per angka).**
| Skema | Cache | FLOPs mixer per token |
|---|---|---|
| penuh (GQA) | \(2n_{kv}d_hbT\) | \(4n_hd_hT\) |
| jendela W | \(2n_{kv}d_hb\min(T,W)\) | \(4n_hd_h\min(T,W)\) |
| MLA | \((d_c+d_r)bT\) | \(2n_h(2d_c+d_r)T\) |
| DSA | MLA + \(d_I b_I T\) | \(2n_h(2d_c+d_r)\min(T,k)+2H_Id_IT\) |
| CSA | \(\frac{T}{m}(576+d_Ib_I)+576\min(T,128)\) byte | \(4n_hc(\min(\frac{T}{m},k)+\min(T,128))+2H_Id_I\frac{T}{m}\) |
| HCA | \(576(\frac{T}{m'}+\min(T,128))\) byte | \(4n_hc(\frac{T}{m'}+\min(T,128))\) |
| MSA | penuh + \(d_IbT\) | \(4n_hd_h\min(T,kB)+2H_Id_IT\) |
| QSA | penuh + \(d_Ib\frac{T}{m}\) | \(4n_hd_h\min(T,\text{anggaran})+2H_Id_I\frac{T}{m}\) |
| linear (GDN/KDA) | \(H_vd_kd_v\cdot4\) byte (fp32), **tetap** | \(\approx7H_vd_kd_v\), **tetap** |

**Tabel preset (hitungan kami; hanya mixer urutan + \(2N_{\text{aktif}}\) bila resmi diketahui).**
| Preset (config resmi) | Cache 4K | Cache 128K | Cache 1M | FLOPs mixer/token 1M | Total FLOPs/token 1M |
|---|---|---|---|---|---|
| Llama 3.1 8B, GQA penuh (acuan) | 0,50 GiB | 16,0 GiB | 128,0 GiB | 5,50·10¹¹ | 5,66·10¹¹ |
| Gemma 4 31B, 50 jendela + 10 penuh | 1,09 | 10,78 | 80,78 | 6,89·10¹¹ | — |
| Qwen3.5-397B-A17B, 45 GDN + 15 penuh | 0,30 | 3,93 | 30,18 | 5,16·10¹¹ | 5,50·10¹¹ |
| Qwen4-35B-A3B, 30 GDN + 10 QSA | 0,14 | 2,64 | 20,68 | 3,13·10⁹ | 9,13·10⁹ |
| Kimi-Linear-48B-A3B, 20 KDA + 7 MLA | 0,07 | 1,03 | 7,92 | 5,11·10¹¹ | 5,17·10¹¹ |
| DeepSeek-V3.2, 61 DSA | 0,30 | 9,53 | 76,25 | 1,08·10¹² | 1,16·10¹² |
| DeepSeek-V4-Pro, 30 CSA + 31 HCA | 0,025 | 0,67 | 5,30 | 2,06·10¹¹ | 3,04·10¹¹ |
| DeepSeek-V4-Flash, 2 jendela + 21 CSA + 20 HCA | 0,017 | 0,47 | 3,70 | 1,14·10¹¹ | 1,40·10¹¹ |
| MiniMax-M3, 3 penuh + 57 MSA | 0,52 | 16,78 | 134,25 | 1,68·10¹¹ | — |
Asumsi byte: KV bf16; state linear fp32 (`mamba_ssm_dtype` float32 di config Qwen); kunci indexer DSA/CSA 1 byte per dimensi (asumsi FP8; catatan verifikator: paper DeepSeek-V4 menulis jalur QK indexer CSA "cached, loaded, and multiplied entirely in FP4", jadi untuk V4 asumsi ini melebihkan: dengan 0,5 byte per dimensi cache V4-Pro pada 1M ±4,83 GiB, bukan 5,30; vektor uji tetap memakai 1 byte agar cocok dengan sidecar); entri DeepSeek-V4 576 byte (paper). N aktif: 8,03B; 17B; 3B; 3B; 37B; 49B; 13B. Kimi Linear masih mahal di FLOPs pada 1M karena 7 layer MLA penuh (32 head); cache-nya kecil karena laten MLA.

**Klaim vendor diuji dengan model ini (bahan `lab-biaya-sejuta`).**
| T | V4-Pro / V3.2 FLOPs | V4-Pro / V3.2 cache | V4-Flash / V3.2 FLOPs | V4-Flash / V3.2 cache |
|---|---|---|---|---|
| 4.096 | 0,96 | 0,08 | 0,25 | 0,06 |
| 131.072 | 0,55 | 0,07 | 0,18 | 0,05 |
| 1.048.576 | **0,26** (klaim 0,27) | 0,07; 0,12 bila cache V3.2 FP8 | **0,12** (klaim 0,10) | 0,05; 0,08 bila FP8 (klaim 0,07) |
V4-Pro vs GQA 8 KV head × 128 bf16 (61 layer) pada 1M: **2,17%** (klaim "approximately 2%"). Kecocokan ini hanya menunjukkan klaim konsisten dengan arsitektur yang diumumkan; paper mengukur dalam "equivalent FP8 FLOPs" yang konversinya tidak kami tiru.

**Miskonsepsi.** "Kalau vendor bilang 27% biaya, pasti berlaku di semua beban kerja." Angka itu untuk FLOPs satu token pada konteks 1M dibanding V3.2. Pada prompt 4K tabel di atas memberi 0,96 (tidak hemat), karena parameter aktif V4-Pro (49B) lebih besar daripada V3.2 (37B) dan biaya attention kecil. Biaya API juga keputusan bisnis: DeepSeek memotong harga "50%+" saat V3.2-Exp rilis, angka yang tidak sama dengan rasio FLOPs mana pun.

### 2.8 Batas klaim (`s-batas-klaim`)

**Yang sudah terverifikasi (oleh siapa).**
| Klaim | Status |
|---|---|
| Rumus dan susunan layer (DSA, CSA/HCA, MSA, QSA, GDN, KDA) | terbaca di paper + config + kode inferensi publik (transformers 5.27.1); konsisten satu sama lain |
| Rasio efisiensi (27%, 10%, 28,4×, 75%, 6×, 10×) | klaim vendor; konsisten dengan hitungan kasar kami; pengukuran independen tidak ditemukan |
| "Setara / lebih baik dari attention penuh" | hanya dari penulis (DeepSeek, MiniMax, Moonshot, Qwen); Kimi Linear menyebut "fair comparisons" dengan resep identik 1,4T token |
| Rasio hibrida 3:1–6:1 untuk recall | studi pihak ketiga pada model ≤ 1,3B (arXiv 2507.06457) |

**Bukti dan kritik kualitas linear attention.**
- *Teori dan sintetis:* batas kapasitas ±d (Schlag dkk. 2021); Zoology (arXiv 2312.04927, 2023) mengukur kelemahan recall model efisien; "Repeat After Me" (arXiv 2402.01032, 2024): "Transformers are Better than State Space Models at Copying".
- *Studi kasus vendor, MiniMax (29 Okt 2025):* hibrida lightning tampak setara di MMLU, BBH, MATH, LongBench, tetapi "The price paid became obvious at a larger scale: the model had clear deficits in complex, multi-hop reasoning tasks"; "Compared to full attention, the infrastructure for linear and sparse attention is much less mature"; "Linear attention is currently far more sensitive to numerical precision than full attention"; percobaan mengubah model menjadi hibrida SWA lewat continued pretraining gagal ("Performance degraded noticeably as context length grew") karena "many global attention patterns (like retrieval head and induction head) were already established early during pre-training." Alur MiniMax: M1 hibrida linear 7:1 (Jun 2025) → M2 penuh (Okt 2025) → M3 attention jarang MSA (Jun 2026).
- *Bukti pendukung:* Kimi Linear (klaim penulis, 1,4T token): MMLU-Pro 51,0 (4K), RULER 84,3 (128K) dengan percepatan 3,98×; DeepSeek-V3.2 "on par" dengan V3.1-Terminus; MSA "performs on par with GQA" pada model 109B dari nol (3T token).

**Pertanyaan terbuka (tulis sebagai pertanyaan, bukan jawaban).**
1. Apakah kesetaraan di benchmark bertahan pada tugas agent berjam-jam dan penalaran multi-langkah? (Kekhawatiran MiniMax; belum ada uji independen skala besar yang ditemukan.)
2. Seberapa sering indexer melewatkan token penting? DeepSeek-V4 melaporkan recall 99,7% atas entri KV setelah skor indexer dikuantisasi ke BF16, yaitu recall relatif terhadap indexer FP32, bukan terhadap "token yang sebenarnya penting".
3. Biaya indexer \(O(T^2)\) menjadi hambatan berikutnya: apakah akan muncul indexer hierarkis atau berbasis kompresi (QSA, CSA sudah menilai entri terkompresi)?
4. Presisi numerik state linear saat RL dan inferensi berpresisi rendah.
5. Model tertutup: arsitektur GPT-6.x, Claude, Gemini tidak dipublikasikan. Tidak ada dasar untuk menyebut mereka memakai teknik mana pun dari modul ini.

**Miskonsepsi.** "Transformer murni masih merupakan arsitektur semua LLM terbaik." Untuk model terbuka teratas 2026 tidak benar: DeepSeek-V4 (CSA/HCA), Kimi K3 (KDA + MLA), Qwen4 (GDN + QSA), MiniMax-M3 (MSA), Mistral Large 4 dan GLM-5.4 (`indexed_attention`). Tetapi semuanya masih *keluarga Transformer* (blok residual, attention softmax di sebagian layer, MoE). Yang berubah adalah mixer urutannya. Untuk model tertutup: tidak diketahui.

## 3. Detail arsitektur & layer

### 3.1 Mixer urutan di config resmi (dibuka 24 Des 2026)

Sumber: `https://huggingface.co/<repo>/raw/main/config.json` + API `huggingface.co/api/models/<repo>` (tanggal = `createdAt` repo, bukan tanggal pengumuman). Data lengkap per layer di sidecar `peta_layer`.

| Model (repo, dibuat, lisensi) | L | Hidden | Mixer (field) | Parameter mixer kunci |
|---|---|---|---|---|
| gpt-oss-20b (2025-08-04, apache-2.0) | 24 | 2.880 | 12 jendela + 12 penuh berselang (`layer_types`) | W 128; 64 Q / 8 KV × 64 |
| Gemma 4 31B-it (2026-03-11, apache-2.0) | 60 | 5.376 | 50 jendela + 10 penuh, 5:1 (`text_config.layer_types`) | W 1.024; lokal 16 KV × 256, global 4 KV × 512 |
| Qwen3-Next-80B-A3B-Instruct (2025-09-09, apache-2.0) | 48 | 2.048 | 36 GDN + 12 penuh (`full_attention_interval` 4) | GDN 16 head key / 32 head value × 128; attention 16 Q / 2 KV × 256 |
| Qwen3.5-397B-A17B (2026-02-16, apache-2.0) | 60 | 4.096 | 45 GDN + 15 penuh (`layer_types`) | GDN 16 / 64 × 128; attention 32 Q / 2 KV × 256, `attn_output_gate` |
| Qwen4-35B-A3B (2026-12-03, apache-2.0) | 40 | 2.048 | 30 GDN + 10 QSA (`layer_types` mentah: 30 `linear_attention` + 10 `full_attention`; layer `full_attention` menjadi QSA karena field `indexer_*`) | GDN 16 / 32 × 128; attention 16 Q / 2 KV × 256; indexer 4 × 128, 1 key head, rasio 4, anggaran 2.048 |
| Kimi-Linear-48B-A3B-Instruct (2025-10-30, mit) | 27 | 2.304 | 20 KDA + 7 MLA (`linear_attn_config`, berbasis 1) | KDA 32 head × 128; MLA `kv_lora_rank` 512, NoPE |
| Kimi K3 (2026-06-13, other) | 93 | 7.168 | 69 KDA + 24 MLA | KDA 96 head × 128, `gate_lower_bound` −5; MLA 96 head, `mla_use_nope` |
| DeepSeek-V3.2 (2025-12-01, mit; Exp 2025-09-29) | 61 | 7.168 | 61 DSA di atas MLA (`index_*`) | indexer 64 × 128, top-2.048; MLA 128 head |
| DeepSeek-V4-Pro (2026-04-22, mit) | 61 | 7.168 | 2 HCA, lalu CSA/HCA berselang: 30 CSA + 31 HCA (`compress_ratios`) | 128 head × 512, 1 KV head (K = V); W 128; top-1.024; `o_groups` 16 |
| DeepSeek-V4-Flash (2026-04-22, mit) | 43 | 4.096 | 2 jendela, lalu 21 CSA + 20 HCA | 64 head × 512; W 128; top-512; `o_groups` 8 |
| MiniMax-M1-80k (2025-06-13, apache-2.0) | 80 | 6.144 | 70 lightning + 10 softmax, 7:1 (`attn_type_list`) | 64 Q / 8 KV × 128 |
| MiniMax-M2 (2025-10-22, other) | 62 | 3.072 | 62 penuh (`attn_type_list` semua 1) | 48 Q / 8 KV × 128 |
| MiniMax-M3 (2026-06-02, other) | 60 | 6.144 | 3 penuh + 57 MSA (`sparse_attention_config`) | 64 Q / 4 KV × 128; blok 128, top-16, 4 head indexer × 128 |
| Mistral-Large-4-1T-A52B (2026-09-30, other) | 72 | 6.144 | 72 `indexed_attention` (indexer 44 full / 28 shared) | MLA 512; indexer 32 × 128, top-2.048; NoPE tiap layer ke-4 |
| GLM-5.4 (2026-12-01, other) | 78 | 6.144 | 78 `indexed_attention` (indexer 21 full / 57 shared) + field `loop_*` | MLA 512; indexer 32 × 128, top-2.048 |
| Nemotron-Labs-Cascade-3-30B-A3B (2026-12-18, other) | 52 | 2.688 | 23 Mamba-2 + 23 MoE + 6 attention (`hybrid_override_pattern`) | attention 32 Q / 2 KV × 128 (SSM: M21) |

Catatan: Step-5-Preview (2026-09-20) juga punya `layer_types` (72 jendela 512 + 23 penuh dalam 95 entri, padahal `num_hidden_layers` 92) dan `sparse_config` (`compression_method` "csa_block_compress", `topk` 512, `apply_to_layer_types` full); arti selisih 3 entri dan field `sparse_*` belum dibaca dari kode (§15), jadi tidak dimasukkan ke lab.

### 3.2 Layer demi layer (parameter dihitung dengan model di `torch.device("meta")`, transformers 5.27.1)

**(a) Qwen3.5-397B-A17B, layer Gated DeltaNet (input (B, T, 4096)).**
| Nama | Operasi | Hyperparameter | Shape keluaran | Parameter |
|---|---|---|---|---|
| `in_proj_qkv` | Linear | 4096 → 2·(16 × 128) + 64 × 128 = 12.288 | (B, T, 12288) | 50.331.648 |
| `conv1d` | konvolusi kausal depthwise + SiLU | kernel 4, 12.288 kanal, tanpa bias | (B, T, 12288) | 49.152 |
| pecah + L2-norm | q, k (16 head × 128), v (64 head × 128); q × 128^−½ | head key diulang 4× untuk 64 head value | (B, T, 64, 128) | 0 |
| `in_proj_b` → β | Linear + sigmoid | 4096 → 64 | (B, T, 64) | 262.144 |
| `in_proj_a` → α | Linear; \(g=-e^{A_{\log}}\,\mathrm{softplus}(a+\text{dt\_bias})\) | 4096 → 64; `A_log` 64, `dt_bias` 64 | (B, T, 64) | 262.144 + 128 |
| gated delta rule | rekuren (decode) / chunk 64 (prefill) | state 64 × 128 × 128 per sekuens | (B, T, 64, 128) | 0 |
| `in_proj_z` + `norm` | RMSNorm bergerbang z | 4096 → 8192; norm 128 | (B, T, 8192) | 33.554.432 + 128 |
| `out_proj` | Linear | 8192 → 4096 | (B, T, 4096) | 33.554.432 |
| **Total** | | | | **118.014.208** |
State: 64 × 128 × 128 × 4 byte (fp32) = 4 MiB per layer per sekuens, tidak tumbuh dengan T; ditambah state konvolusi 12.288 × 3.

**(b) Qwen3.5-397B-A17B, layer gated attention.** `q_proj` 4096 → 32 × 256 × 2 (query + gerbang keluaran) 67.108.864; `k_proj` dan `v_proj` 4096 → 2 × 256 masing-masing 2.097.152; `q_norm`, `k_norm` 256 + 256; `o_proj` 8192 → 4096 33.554.432; **total 104.858.112**. Cache 2 × 2 × 256 × 2 byte = 2 KiB per token per layer.

**(c) DeepSeek-V4-Pro, satu layer attention (input (B, T, 7168)).**
| Nama | Operasi | Hyperparameter | Parameter |
|---|---|---|---|
| `q_a_proj` + `q_a_norm` | query low-rank | 7168 → 1536 | 11.010.048 + 1.536 |
| `q_b_proj` (+ RMSNorm tanpa bobot) | | 1536 → 128 × 512 | 100.663.296 |
| `kv_proj` + `kv_norm` | satu KV head bersama (K = V), RoPE 64 dim terakhir | 7168 → 512 | 3.670.016 + 512 |
| `o_a_proj` (grouped, 16 grup) + `o_b_proj` | keluaran low-rank per grup | 4096 → 1024 per grup; 16.384 → 7168 | 67.108.864 + 117.440.512 |
| `sinks` | attention sink per head | 128 | 128 |
| subtotal bersama | | | 299.894.912 |
| compressor HCA | `kv_proj`, `gate_proj` 7168 → 512; `position_bias` 128 × 512; `kv_norm` 512 | m′ = 128 | 7.406.080 → layer HCA **307.300.992** |
| compressor CSA | `kv_proj`, `gate_proj` 7168 → 1024 (deret \(C^a\), \(C^b\)); `position_bias` 4 × 1024; `kv_norm` 512 | m = 4 | 14.684.672 |
| indexer CSA | `kv_proj`/`gate_proj` 7168 → 256, `position_bias` 4 × 256, `kv_norm` 128, `q_b_proj` 1536 → 64 × 128, `weights_proj` 7168 → 64 | 64 × 128, top-1.024 | 16.712.832 → layer CSA **331.292.416** |

**(d) DeepSeek-V3.2, indexer DSA.** `wq_b` 1536 → 64 × 128 (12.582.912; memakai laten query MLA), `wk` 7168 → 128 (917.504), `k_norm` LayerNorm 128 (256), `weights_proj` 7168 → 64 (458.752): **13.959.424**, ±6,9% dari attention MLA satu layer (201.066.752).

**(e) MiniMax-M3, indexer MSA.** `q_proj` 6144 → 4 × 128 (3.145.728), `k_proj` 6144 → 128 (786.432), dua RMSNorm 128: **3.932.416**, ±3,5% dari attention satu layer (110.887.424). Indexer sangat ramping; biayanya ada di komputasi \(O(T)\) per query, bukan parameter.

**(f) Kimi-Linear-48B-A3B, layer KDA (input (B, T, 2304)).** `q_proj`, `k_proj`, `v_proj` 2304 → 4096 (masing-masing 9.437.184); `conv1d` 12.288 × 4; gerbang lupa low-rank per kanal `f_a_proj` 2304 → 128 dan `f_b_proj` 128 → 4096, `dt_bias` 4096, `A_log` 32; `b_proj` 2304 → 32 (β); gerbang keluaran `g_a_proj`/`g_b_proj`; `o_norm` 128; `o_proj` 4096 → 2304: **39.514.272**. State 32 × 128 × 128 × 4 byte = 2 MiB per layer.

### 3.3 Alur data satu langkah decode (bahan G2–G5)

| Skema | Yang dibaca dari cache per token baru | Yang ditulis ke cache |
|---|---|---|
| penuh | semua T pasangan K,V | 1 pasang K,V |
| DSA / `indexed_attention` | semua T key indexer (128 dim) + 2.048 entri MLA terpilih | 1 laten MLA + 1 key indexer |
| MSA | semua T key indexer + 16 blok × 128 K,V | 1 pasang K,V + 1 key indexer |
| CSA | T/4 key indexer + k entri terkompresi + 128 entri jendela | ke "ekor" kelompok; 1 entri terkompresi tiap 4 token |
| HCA | T/128 entri + 128 entri jendela | 1 entri tiap 128 token |
| linear (GDN/KDA) | state \(H_v\times d_k\times d_v\) | state yang sama (ditimpa) |

transformers 5.27.1 punya kelas cache khusus untuk ini (diintrospeksi dari `transformers.cache_utils`): `DynamicCompressedLayer`, `DynamicSlidingWindowCompressedLayer`, `StaticCompressedLayer`, `LinearAttentionLayer`, `LinearAttentionAndFullAttentionLayer`, `LinearAttentionAndSlidingWindowAttentionLayer`, dan varian statisnya. Docstring `DeepseekV32Indexer` menyatakan key indexer disimpan di `DynamicCompressedLayer` ("With a group size of 1, each valid token is stored without compression"). Pemetaan lengkap model → kelas cache tidak diperiksa satu per satu.

## 4. Kode terverifikasi & referensi fungsi

Lingkungan: transformers **5.27.1**, torch **2.16.0+cpu**, numpy 2.5.5, Python 3.12 (venv kursus). Semua skrip ada di `.work/scratch/riset-M18/code/` dan menjadi bahan berkas `code/` builder.

### 4.1 Kartu fungsi `transformers.AutoConfig.for_model`

- **Signature (introspeksi 5.27.1):** `AutoConfig.for_model(model_type: str, *args, **kwargs) -> PreTrainedConfig` (classmethod).
- **Isi sumber (lengkap):** bila `model_type` ada di `CONFIG_MAPPING`, kembalikan `config_class(*args, **kwargs)`; selain itu `ValueError("Unrecognized model identifier: …")`. Tidak ada docstring; tidak ada akses jaringan.

| Parameter | Tipe | Default | Arti |
|---|---|---|---|
| `model_type` | str | wajib | kunci registri, mis. `"qwen3_5_text"`, `"kimi_linear"`, `"deepseek_v4"` (849 kunci di 5.27.1) |
| `*args` | — | — | diteruskan ke konstruktor kelas config |
| `**kwargs` | — | — | field config: `hidden_size`, `num_hidden_layers`, `layer_types`, `linear_attn_config`, `compress_ratios`, `index_topk`, … |

- **Return:** instance kelas config spesifik (mis. `Qwen3_5TextConfig`, `DeepseekV4Config`).
- **Jebakan:**
  1. `model_type` harus terdaftar di versi terpasang: `glm_loop` (GLM-5.4, `transformers_version` 5.28.0 di config-nya) dan `kimi_k3`, `step5`, `minimax_m1` **tidak** ada di 5.27.1. Untuk Kimi K3 pakai `text_config` (`kimi_linear`).
  2. Pakai tipe **teks** untuk model kausal: `qwen3_5_text`, `gemma4_text`, `qwen4_moe_text`, `minimax_m3_vl_text`, `mistral_large4_text`, bukan tipe multimodal induknya.
  3. Default token id bisa melebihi `vocab_size` kecil: Kimi Linear (pad 163.839) → `AssertionError: Padding_idx must be within num_embeddings` saat model dibuat. Set `pad_token_id`, `bos_token_id`, `eos_token_id`.
  4. Beberapa kelas memvalidasi isi: Qwen4 menolak QSA tanpa kelima field `indexer_*`, `indexer_kv_heads ≠ 1`, atau anggaran yang tidak habis dibagi rasio kompresi (`ValueError`).
  5. Config dinormalkan: `compress_ratios` DeepSeek-V4 menjadi `layer_types` + `compress_rates`; `sparse_attention_config` MiniMax-M3 menjadi `index_block_size`, `index_topk_blocks`, dll. Membaca `cfg.layer_types` sesudah `for_model` ≠ membaca config.json mentah.
- **Dokumentasi:** halaman Auto Classes `https://huggingface.co/docs/transformers/model_doc/auto` (tidak bisa dibuka dari mesin ini, fetch gagal; signature diambil dari introspeksi paket terpasang).

### 4.2 Kartu fungsi `transformers.AutoModelForCausalLM.from_config`

- **Signature:** `inspect.signature(AutoModelForCausalLM.from_config)` mencetak `(**kwargs)` karena pembungkus dokumentasi; fungsi aslinya `_BaseAutoModelClass.from_config(cls, config, **kwargs)` (classmethod).
- **Docstring terpasang:** "Instantiates one of the model classes of the library (with a causal language modeling head) from a configuration. Note: Loading a model from its configuration file does **not** load the model weights."

| Parameter | Tipe | Default | Arti |
|---|---|---|---|
| `config` | `PreTrainedConfig` | wajib | menentukan kelas model lewat registri |
| `trust_remote_code` | bool \| None | None | dipop; hanya relevan bila config punya `auto_map` (kode jarak jauh; jangan dipakai di kursus tanpa meninjau kode) |
| `attn_implementation` | str | `"sdpa"` bila tersedia | `"eager"` untuk mendapatkan peta attention (FACTS) |
| `dtype` | torch.dtype \| str | float32 | dtype bobot (`torch_dtype` masih diterima sebagai alias lama) |
| `experts_implementation` | str | — | backend MoE (diteruskan ke `_from_config`) |

- **Return:** model berbobot **acak** (diinisialisasi `_init_weights`), shape mengikuti config. Untuk config komposit, bila kelas model memakai `text_config`, config teks yang dipakai.
- **Jebakan:** (1) config ukuran asli mengalokasikan semua bobot: DeepSeek-V4-Pro (1,6T parameter) mustahil di RAM; kecilkan dulu, atau bungkus dengan `with torch.device("meta"):` untuk menghitung parameter tanpa memori (§4.6). (2) Keluaran model acak tidak bermakna; pola ini hanya untuk struktur, shape, dan jumlah parameter. (3) Layer linear tanpa paket `flash-linear-attention` mencetak peringatan "falling back to its reference PyTorch implementation"; hasilnya benar tetapi lambat. (4) Model dengan MoE dan indexer kecil butuh `num_experts_per_tok ≤` jumlah expert dan `index_topk` kecil agar bermakna pada T pendek.

**`torch.nn.functional.softplus`** — `softplus(input, beta=1, threshold=20) -> Tensor` (docstring torch 2.16.0+cpu; kartu ditambahkan orchestrator 25 Des 2026 setelah builder M18 memakainya di kode modul, dicek di venv). Menghitung \((1/\beta)\log(1 + e^{\beta x})\), versi halus ReLU yang selalu positif; dipakai untuk membuat gerbang atau laju peluruhan bernilai positif (mis. Δt/α pada gated delta rule). Contoh: softplus([−20, 0, 1, 25]) = [2,1·10⁻⁹, 0,693147, 1,313262, 25,0]. Jebakan: di atas `threshold` (dalam satuan βx) fungsi kembali linear (x apa adanya) demi stabilitas numerik. Dokumentasi: https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.softplus.html

### 4.3 Kode: model mini acak dari konfigurasi modern (`code/introspeksi_arsitektur.py`) `[dijalankan]`

Spesifikasi meminta label `[introspeksi]`; karena forward model acak < 1 detik dan bukan training, skrip ini dijalankan penuh.
```python
from transformers import AutoConfig, AutoModelForCausalLM
SMALL = dict(hidden_size=64, intermediate_size=128, vocab_size=256, max_position_embeddings=4096)
cfg = AutoConfig.for_model("qwen3_5_text", **SMALL, num_hidden_layers=8, num_attention_heads=4,
        num_key_value_heads=2, head_dim=16, linear_num_key_heads=2, linear_num_value_heads=4,
        linear_key_head_dim=16, linear_value_head_dim=16,
        layer_types=(["linear_attention"] * 3 + ["full_attention"]) * 2)
model = AutoModelForCausalLM.from_config(cfg)
for i, layer in enumerate(model.model.layers):
    mixer = layer.linear_attn if getattr(layer, "linear_attn", None) is not None else layer.self_attn
    print(i, cfg.layer_types[i], type(mixer).__name__)
```
Keluaran nyata (ringkas; enam tipe):
```text
[gpt_oss] GptOssForCausalLM: 482,656 parameter, logits (1, 24, 256), 7.38s
  layer_types: ['sliding_attention', 'full_attention', 'sliding_attention', 'full_attention']
[gemma4_text] Gemma4ForCausalLM: 251,680 parameter, logits (1, 24, 256), 0.21s
  layer_types: 5x 'sliding_attention' + 'full_attention'
[qwen3_5_text] Qwen3_5ForCausalLM: 367,888 parameter, logits (1, 24, 256), 0.15s
  mixer per layer: ['Qwen3_5GatedDeltaNet' x3, 'Qwen3_5Attention', 'Qwen3_5GatedDeltaNet' x3, 'Qwen3_5Attention']
[kimi_linear] KimiLinearForCausalLM: 432,472 parameter, logits (1, 24, 256), 0.20s
  mixer per layer: ['KimiLinearDeltaAttention' x3, 'KimiLinearAttention', ... ]
[deepseek_v32] DeepseekV32ForCausalLM: 211,072 parameter, logits (1, 24, 256), 0.11s
  layer_types: 4x 'indexed_attention'; index_topk 8
[deepseek_v4] DeepseekV4ForCausalLM: 965,825 parameter, logits (1, 24, 256), 0.16s
  layer_types: ['sliding_attention', 'sliding_attention', 'compressed_sparse_attention',
                'heavily_compressed_attention', 'compressed_sparse_attention', 'heavily_compressed_attention']
  compress_rates: {'compressed_sparse_attention': 4, 'heavily_compressed_attention': 128}
```
Kwargs per tipe yang berhasil (salin ke berkas builder): gpt-oss `num_local_experts=4, num_experts_per_tok=2, sliding_window=8`; Gemma 4 `global_head_dim=32, num_global_key_value_heads=1, hidden_size_per_layer_input=0`; Kimi `kv_lora_rank=16, q_lora_rank=None, qk_nope_head_dim=16, qk_rope_head_dim=8, v_head_dim=16, moe_intermediate_size=32, num_experts=4, num_experts_per_token=2, first_k_dense_replace=1, pad_token_id=0, bos_token_id=1, eos_token_id=2, linear_attn_config={...}`; DeepSeek-V3.2 `n_routed_experts=4, n_group=1, topk_group=1, index_n_heads=2, index_head_dim=16, index_topk=8`; DeepSeek-V4 `head_dim=32, o_lora_rank=16, o_groups=2, num_hash_layers=0, compress_ratios=[0, 0, 4, 128, 4, 128, 0]` (7 entri untuk 6 layer: entri terakhir untuk MTP).

Tafsiran transformers 5.27.1 atas config.json **resmi** (hanya config, tanpa model): DeepSeek-V4-Pro 31 HCA + 30 CSA; V4-Flash 2 jendela + 21 CSA + 20 HCA; V3.2 61 `indexed_attention`; Kimi K3 69 linear + 24 penuh; MiniMax-M3 3 penuh + 57 `indexed_attention`; Mistral Large 4 72 `indexed_attention` (`indexer_types` full 44 / shared 28); Qwen4-35B-A3B 30 linear + 10 `indexed_attention`; Qwen3-Next 36 + 12; Nemotron Cascade-3 23 `linear_attention` (Mamba) + 23 `moe` + 6 penuh.

### 4.4 Kode: gated delta rule rekuren vs paralel + paritas dengan transformers (`project/llm_mini/linear_attention.py`) `[dijalankan]` + `[smoke]`

```python
import math, torch, torch.nn.functional as F

def gated_delta_recurrent(q, k, v, alpha, beta, S0=None):
    """q,k: (B,H,T,dk) ternormalisasi; v: (B,H,T,dv); alpha, beta: (B,H,T).
    S (B,H,dv,dk): S_t = S_{t-1}(alpha_t (I - beta_t k k^T)) + beta_t v k^T ; o_t = S_t q_t"""
    B, H, T, dk = k.shape; dv = v.shape[-1]
    S = torch.zeros(B, H, dv, dk, dtype=q.dtype) if S0 is None else S0.clone()
    outs = []
    for t in range(T):
        kt, vt, qt = k[:, :, t], v[:, :, t], q[:, :, t]
        S = alpha[:, :, t, None, None] * S                                    # lupa (gating)
        pred = torch.einsum("bhvk,bhk->bhv", S, kt)                           # yang diingat untuk kt
        S = S + beta[:, :, t, None, None] * torch.einsum("bhv,bhk->bhvk", vt - pred, kt)  # tulis koreksi
        outs.append(torch.einsum("bhvk,bhk->bhv", S, qt))
    return torch.stack(outs, 2), S

def gated_delta_parallel(q, k, v, alpha, beta):
    """(I + diag(beta) A) U = diag(beta) V ; A_ti = (g_t/g_i) k_t.k_i (i<t) ; O = ((Q K^T) * G * tril) U"""
    T = k.shape[2]
    logg = torch.cumsum(torch.log(alpha), dim=-1)
    G = torch.exp(logg[..., :, None] - logg[..., None, :])
    strict = torch.tril(torch.ones(T, T, dtype=torch.bool), -1)
    incl = torch.tril(torch.ones(T, T, dtype=torch.bool))
    A = (k @ k.transpose(-1, -2)) * G * strict
    M = torch.eye(T, dtype=q.dtype) + beta[..., :, None] * A
    U = torch.linalg.solve_triangular(M, beta[..., None] * v, upper=False)
    return ((q @ k.transpose(-1, -2)) * G * incl) @ U
```
Keluaran nyata (B 2, H 3, T 37, \(d_k\) 16, \(d_v\) 8; α = σ(N(0,1)+3), β = σ(N(0,1))):
```text
float64 max|rekuren - paralel| = 7.771561172376096e-16
float32 max|rekuren - paralel| = 2.980232238769531e-07
transformers 5.27.1 : max|kita - HF rekuren| = 5.960464477539063e-08 | max|kita - HF chunk(16)| = 7.450580596923828e-08
state: max|S_kita^T - S_HF| = 2.980232238769531e-07
smoke 150 langkah: loss 2.937 -> 2.717 dalam 4.2 s          (d 32; baru mencapai lantai unigram ln 15 = 2,708)
smoke d 64, 600 langkah: 2.661 (langkah 100) -> 1.128 (langkah 600), 18.4 s, 19.096 parameter
cek mode: max|parallel - recurrent| logits = 1.1920928955078125e-06
```
Pemetaan ke API HF (`torch_recurrent_gated_delta_rule(query, key, value, g, beta, initial_state=None, output_final_state=False, use_qk_l2norm_in_kernel=False)` dan `torch_chunk_gated_delta_rule(..., chunk_size=64, ...)` di `transformers.models.qwen3_5.modeling_qwen3_5`): input berbentuk (B, T, H, d); `g` = log α (harus ≤ 0); state berbentuk (B, H, \(d_k\), \(d_v\)) (transpos dari konvensi paper); query **diskalakan \(d_k^{-1/2}\) di dalam fungsi**, jadi keluaran kita dibagi √\(d_k\) sebelum dibandingkan. Catatan verifikator: di 5.27.1 `inspect.signature` kedua fungsi ini (juga setelah `inspect.unwrap`) hanya mengembalikan `(*args, **kwargs)`; daftar parameter di atas tidak terkonfirmasi lewat introspeksi signature, jadi kartu dan kode builder harus mencocokkannya dengan kode sumber terpasang. Smoke test: tugas menyalin (paruh kedua = paruh pertama, kosakata 16), AdamW lr 3e-3, batch 64, dua blok pre-RMSNorm.

### 4.5 Kode: contoh delta rule dua pasangan (`code/delta_rule.py`) `[dijalankan]`

```python
import numpy as np
def delta_step(S, k, v, beta=1.0, alpha=1.0):
    return S @ (alpha * (np.eye(len(k)) - beta * np.outer(k, k))) + beta * np.outer(v, k)
k1, v1 = np.array([1., 0.]), np.array([1., 2.]); k2, v2 = np.array([0., 1.]), np.array([3., -1.])
S2 = delta_step(delta_step(np.zeros((2, 2)), k1, v1), k2, v2)
print(S2, S2 @ k1, S2 @ k2)
```
```text
S2 = [[ 1.  3.] [ 2. -1.]]   S2 k1 = [1. 2.]   S2 k2 = [ 3. -1.]
key2=[0.6,0.8]: linear ambil k1=[2.8 1.4] k2=[3.6 0.2] | delta ambil k1=[2.44 0.68] k2=[ 3. -1.]
timpa k1 -> [-2,5]: delta ambil k1 = [-2.  5.]  k2 = [ 3. -1.] | linear ambil k1 = [-1.  7.]
beta=0.5: ambil k1 = [-0.5  3.5] ; alpha=0.5 saat menulis k2: ambil k1 = [0.5 1. ]  ambil k2 = [ 3. -1.]
```
Percobaan kapasitas (tabel §2.4) memakai `Rng(18)` dari `project/llm_mini/rng.py`; empat normal pertama `Rng(18)`: −1,080655019435; −0,820961284544; 0,357349004008; 1,075249090234 (untuk cek paritas JavaScript).

### 4.6 Kode: hitung parameter tanpa memori (`with torch.device("meta")`) `[dijalankan]`

```python
import torch
from transformers import AutoConfig
from transformers.models.qwen3_5_moe import modeling_qwen3_5_moe as q35
cfg = AutoConfig.for_model("qwen3_5_moe_text", **text_config_dari_config_json)
with torch.device("meta"):
    gdn = q35.Qwen3_5MoeGatedDeltaNet(cfg, 0)
print(sum(p.numel() for p in gdn.parameters()))   # 118014208
```
Hasil lain: `Qwen3_5MoeAttention` 104.858.112; DeepSeek-V4-Pro layer CSA 331.292.416, layer HCA 307.300.992; `DeepseekV32Indexer` 13.959.424; `MiniMaxM3VLIndexer` 3.932.416; `KimiLinearDeltaAttention` 39.514.272. `PreTrainedModel._from_config(config, **kwargs)` memakai kwargs `attn_implementation`, `dtype`, `torch_dtype`, `experts_implementation`.

### 4.7 Kode: indexer + top-k blok pada tugas sintetis (`code/sparse_attention_mini.py`) `[dijalankan]`

Inti algoritma (generator lengkap di §7.2):
```python
def run(task, B=64, k=4, dI=4, pool="max", local=True, s=16.0):
    q, K, V, T = task["q"], task["K"], task["V"], task["T"]
    P = task["P"][:dI]                                    # indexer murah: proyeksi dI dimensi
    o_full, w_full = attend(q, K, V, np.arange(T), s)     # attention penuh sebagai acuan
    sc = (K @ P.T) @ (P @ q)                              # skor indexer per token
    nb = math.ceil(T / B)
    bs = np.array([sc[b*B:(b+1)*B].max() for b in range(nb)])   # skor blok = max (gaya MSA)
    if local: bs[nb - 1] = np.inf                         # blok lokal selalu dipilih
    sel = np.argsort(-bs, kind="stable")[:k]
    idx = np.concatenate([np.arange(b*B, min((b+1)*B, T)) for b in sorted(sel)])
    o_sp, _ = attend(q, K, V, idx, s)                     # attention penuh di dalam blok terpilih
    return o_full, o_sp
```
Keluaran nyata: seed 7, T 4.096, B 64, k 4: dengan \(d_I\) 4 blok terpilih [29, 31, 44, 63], blok jarum 19 **terlewat**, galat relatif 1,302; dengan \(d_I\) 16 terpilih [19, 23, 30, 63], **kena**, galat 0,036, padahal hanya 6,25% kunci yang dihitung. Attention penuh memberi bobot 0,962 pada jarum.

### 4.8 Kode: model biaya per skema (`code/biaya_sejuta.py`, berbasis `biaya_model.py`) `[dijalankan]`

Rumus §2.7 sebagai fungsi Python (`full_layer`, `sliding_layer`, `mla_layer`, `dsa_layer`, `csa_layer`, `hca_layer`, `msa_layer`, `qsa_layer`, `gdn_layer`) dan `preset(nama, T)` yang menyusun layer sesuai config. Keluaran nyata tercantum di tabel §2.7 dan vektor uji sidecar `biaya_skema`. Contoh satu baris: `deepseek_v4_pro L=61 cache=5.297 GiB attnFLOPs/tok=2.055e+11 total=3.035e+11` pada T = 1.048.576.

## 5. Angka penting & praktik industri

**Hyperparameter tipikal (config resmi, 24 Des 2026).**
| Keputusan | Nilai yang terlihat | Contoh |
|---|---|---|
| Rasio linear : penuh | 3:1 (dominan), 7:1, 69:24 | Qwen3-Next/3.5/4, Kimi Linear; MiniMax-M1; Kimi K3 |
| Anggaran attention jarang per query | 2.048 token (atau setara) | DSA top-2048; MSA 16 × 128; QSA 2.048; Mistral Large 4 dan GLM-5.4 top-2048 |
| Top-k entri terkompresi | 512 (Flash), 1.024 (Pro) | DeepSeek-V4 (V3.2: 2.048 token) |
| Head indexer × dimensi | 64 × 128; 32 × 128; 4 × 128 | DeepSeek; Mistral/GLM; MiniMax-M3 dan Qwen4 |
| Rasio kompresi | 4 (CSA, QSA), 128 (HCA) | DeepSeek-V4, Qwen4 |
| Jendela pendamping | 128 token | DeepSeek-V4 (juga gpt-oss sliding 128) |
| Dimensi head linear | 128 (key dan value) | semua GDN/KDA yang dicek |
| Kernel konvolusi pendek | 4 | `linear_conv_kernel_dim`, `short_conv_kernel_size` |
| Dtype state linear | float32 | `mamba_ssm_dtype` di config Qwen3.5/Qwen4 |
| `max_position_embeddings` 1.048.576 | DeepSeek-V4, Kimi K3, Qwen4-35B-A3B, MiniMax-M3, Mistral Large 4, GLM-5.4, Nemotron Cascade-3 | Qwen3.5-397B: 262.144 ("extensible up to 1,010,000" menurut model card) |

**Biaya training transisi (sumber bertanggal).** DSA ditambahkan ke DeepSeek-V3.1-Terminus lewat continued pretraining 2,1 miliar + 943,7 miliar token (paper V3.2). MSA juga mendukung "near-lossless conversion from pretrained GQA checkpoints" (klaim paper). MiniMax gagal mengonversi ke hibrida SWA lewat continued pretraining (blog Okt 2025). Qwen3.8-Flash-Next mengganti layer penuh dengan QSA saat continued pretraining (arXiv 2608.30320).

**Hardware dan kernel (klaim bertanggal).** Biaya DSA diestimasi dari layanan nyata di H800 dengan sewa \$2 per GPU-jam (paper V3.2 Gambar 3). Kernel sparse FlashMLA: "up to 640 TFlops during prefilling and 410 TFlops during decoding" (README FlashMLA, rilis 29 Sep 2025); per 30 Sep 2026 FlashMLA menghapus dukungan Hopper dan model lama (V3/V3.2/V4.0) serta mengganti format cache FP8/FP4 (README). MSA: 14,2× prefill dan 7,6× decode di H800 dengan kernel sendiri. Kimi Linear: TPOT 1,84 ms vs 11,48 ms (MLA) pada 1M token.

**Praktik industri yang aman ditulis.**
- Model terbuka teratas 2026 menyimpan attention softmax di sebagian layer; tidak ada flagship yang seluruhnya linear (dari 16 config; aturan praktis, bukan sensus).
- Vendor memadukan teknik: DeepSeek-V4 = kompresi + sparse + jendela + sink + MQA bersama; Qwen4 = linear + sparse; Mistral Large 4 = MLA + indexer bersama + NoPE berkala.
- Engine serving untuk model ini adalah SGLang, vLLM, TokenSpeed (model card Qwen4; nama TokenSpeed belum bisa dicek ulang verifikator, §15; Qwen3.5: SGLang, KTransformers, vLLM); model card Qwen3-Next: "The efficiency or throughput improvement depends highly on the implementation." Jalur ini tidak berjalan di mesin pembuat (FACTS: vLLM dan SGLang tanpa wheel Windows).
- Aturan praktis: di bawah ±30 ribu token, biaya per token didominasi parameter (MoE), bukan mixer urutan (tabel §2.1); penghematan mixer baru terasa pada konteks panjang.

## 6. Perkembangan terbaru 2025–2026

| Tanggal | Peristiwa | Sumber primer (dibuka) | Mengapa penting |
|---|---|---|---|
| 16 Feb 2025 | NSA: kompresi + seleksi + jendela, dilatih native | arXiv 2502.11089 (ACL 2025) | sparse attention terpelajar yang benar-benar dilatih |
| 18 Feb 2025 | MoBA (Moonshot): attention atas blok terpilih | arXiv 2502.13189 | pemilihan blok ala MoE untuk attention |
| 16 Jun 2025 | MiniMax-M1: 1 softmax tiap 7 lightning | arXiv 2506.13585 | hibrida linear skala 456B |
| 8 Jul 2025 | Studi sistematis 72 model hibrida linear | arXiv 2507.06457 (v2 Jun 2026) | bukti pihak ketiga untuk rasio 3:1–6:1 |
| 9 Sep 2025 | Qwen3-Next-80B-A3B: GDN + gated attention 3:1 | repo HF, model card | hibrida delta rule pertama di model besar Qwen |
| 29 Sep 2025 | DeepSeek-V3.2-Exp: DSA; harga API turun "50%+" | api-docs.deepseek.com news250929 | lightning indexer + top-k token |
| 29 Okt 2025 | MiniMax: "Why Did M2 End Up as a Full Attention Model?" | minimax.io/news | kritik vendor terhadap hibrida linear |
| 30 Okt 2025 | Kimi Linear: KDA, 3:1 dengan MLA tanpa RoPE | arXiv 2510.26692 | klaim pertama "outperforms full attention under fair comparisons" |
| 2 Des 2025 | Laporan DeepSeek-V3.2 (DSA, resep training indexer) | arXiv 2512.02556 | definisi dan resep KL yang bisa dikutip |
| 16–17 Feb 2026 | Qwen3.5-397B-A17B (45 GDN + 15 penuh) | repo HF; blog Alibaba Cloud 17 Feb 2026 | hibrida 3:1 di flagship terbuka |
| 17 Feb 2026 | GLM-5 "adopts DSA" | arXiv 2602.15763 | DSA dipakai vendor lain |
| 26 Apr 2026 | DeepSeek-V4: CSA + HCA, konteks 1M | arXiv 2606.19348 (repo 22 Apr) | kompresi KV di sumbu urutan |
| 11 Jun 2026 | MiniMax Sparse Attention (MSA), dirilis di MiniMax-M3 | arXiv 2606.13392 (repo M3 2 Jun) | blok-jarang per grup GQA; MiniMax memilih sparse, bukan linear |
| 13 Jun / 27 Jul 2026 | Kimi K3: 69 KDA + 24 MLA, 2,8T parameter | repo HF; arXiv 2607.24653 | KDA di skala triliun parameter |
| 31 Agu 2026 | Desain Qwen3.8-Flash-Next: GDN + QSA | arXiv 2608.30320 | indexer micro-blok terkompresi |
| 30 Sep 2026 | Mistral Large 4: `indexed_attention` + indexer bersama | repo HF config | indexer tidak dihitung di setiap layer |
| 30 Sep 2026 | Survei "The Evolution of Attention in LLMs" | arXiv 2609.39661 | lensa lima dimensi memori kontekstual (bacaan lanjut) |
| 1 Des 2026 | GLM-5.4: 78 `indexed_attention` + struktur loop | repo HF config | indexer bersama di model loop |
| 3 Des 2026 | Qwen4-35B-A3B: 30 GDN + 10 QSA, konteks 1.048.576 | repo HF, model card | hibrida ganda linear + sparse di model Apache-2.0 |
| 18 Des 2026 | Nemotron-Labs-Cascade-3: hibrida Mamba-2 | repo HF config | SSM hibrida (M21) dengan konteks 1M |

## 7. Spesifikasi lab interaktif

Semua angka acuan ada di sidecar `research/data/R18-attention-sejuta-token.json` (kunci disebut per lab). RNG: `IMG.rng(seed)` di JavaScript = `Rng(seed)` di `project/llm_mini/rng.py` (mulberry32 + Box–Muller dengan spare). Semua lab dihitung di browser; tidak ada model yang dimuat.

### 7.1 `lab-pola-sparsity-3d` — Pola Attention: Penuh, Jarang, Terkompresi (3D)

**Tujuan dan yang harus disadari.** Semua skema membuang sebagian besar pasangan; bedanya pada *cara memilih* yang dipertahankan: posisi (jendela), isi (top-k blok), atau ringkasan (terkompresi).

**Data.** Grid causal \(T_{vis}\times T_{vis}\) dengan \(T_{vis}\in\{64,128,256\}\) untuk gambar; readout pasangan untuk T nyata (1K–1M, skala log) memakai rumus tertutup. Pilihan blok top-k di grid memakai skor sintetis: untuk tiap query i dan blok b < blok(i), skor = `rng.uniform()` dengan `Rng(seed=18)` dibangkitkan baris demi baris (query 0..T−1, blok 0..nb−1); blok lokal selalu terpilih. Label "pola pemilihan ilustratif; jumlah pasangan eksak".

**Algoritma (per skema, query i berbasis 1).**
```text
penuh:            kunci(i) = {1..i}
jendela(W):       kunci(i) = {max(1, i-W+1) .. i}                          # W kunci termasuk dirinya
topk_blok(B,k):   lokal = blok berisi i (sampai i); lain = (k-1) blok lengkap dengan skor tertinggi
terkompresi(m,W): entri(i) = grup lengkap g = 1..floor(i/m) (tiap grup = m kolom dilebur jadi satu balok lebar)
                  + jendela W token mentah
terkompresi+topk(m,kc,W): entri(i) = min(floor(i/m), kc) grup terbaik + jendela W
pasangan_dihitung = jumlah atas i dari |kunci(i)| (grup terkompresi dihitung 1 entri)
```

**Kontrol.** Skema (5 tombol: penuh, jendela, top-k blok, terkompresi, terkompresi + top-k; default top-k blok); \(T_{vis}\) (64/128/256, default 64); W (4–64, default 8); B (4–32, default 8); k (1–8, default 2); m (2–16, default 4); \(k_c\) (1–16, default 4); slider "T nyata" (1.024 → 1.048.576, log, default 1.048.576) untuk readout.

**Visual.** `V3` permukaan balok: sumbu x = posisi key, y = posisi query, tinggi balok = 1 untuk pasangan yang dihitung (warna per skema: penuh abu-abu, jendela biru, top-k hijau, terkompresi oranye dengan balok selebar m kolom), segitiga atas kosong (causal). Readout: "pasangan dihitung / pasangan penuh" untuk grid dan untuk T nyata dengan parameter nyata (W 128, B 128, k 16, m 4, \(k_c\) 1.024, m′ 128). Hover pada balok: "query i melihat key j karena …".

**Vektor uji** (sidecar `lab_pola_sparsity.jumlah_pasangan`):
| Input | penuh | jendela | top-k blok | terkompresi (HCA) | terkompresi + top-k (CSA) |
|---|---|---|---|---|---|
| T 64, W 8, B 8, k 2, m 4, \(k_c\) 4 | 2.080 | 484 | 736 | 980 | 704 |
| T 256, W 32, B 16, k 4, m 8, \(k_c\) 8 | 32.896 | 7.696 | 12.928 | 11.696 | 9.464 |
| T 4.096, W 128, B 128, k 16, m 4, \(k_c\) 512 | 8.390.656 | 516.160 | 6.162.432 | 2.612.288 | 2.088.512 |
Readout per query saat decode di posisi T (parameter nyata): T = 1.048.576 → penuh 1.048.576; jendela 128; top-k blok 2.048; CSA 1.024 + 128 = 1.152; HCA 8.192 + 128 = 8.320 (rasio 8.192×, 512×, 910×, 126×). T = 4.096 → 4.096; 128; 2.048; 1.152; 160.

**Kasus tepi.** k·B ≥ i: top-k blok = penuh untuk query itu; i < m: belum ada grup lengkap, hanya jendela; W ≥ T: jendela = penuh; k = 1: hanya blok lokal (= jendela blok).

### 7.2 `lab-indexer` — Indexer Memilih Blok (2D, simulasi)

**Tujuan dan yang harus disadari.** Selama indexer menemukan blok yang benar, keluaran hampir sama dengan attention penuh dengan biaya jauh lebih kecil; bila meleset, informasinya hilang (tidak "sedikit lebih buruk", tetapi salah).

**Data (resep sintetis, wajib identik dengan Python `sparse_attention_mini.py`).** D = 32, DV = 8, DIMAX = 32, `Rng(seed)`:
```text
1) q = D normal; q /= ||q||
2) untuk j = 0..T-1:  k_j = D normal, dinormalisasi;  v_j = DV normal
3) z = D normal;  p = floor(0,3·T);  k_p = normalisasi(q + 0,35·z/√D);  v_p = [3, 0, …, 0]
4) P = DIMAX baris × D normal (baris demi baris), semua dibagi √D; indexer memakai d_I baris pertama
```
Cek generator seed 7 (T 4.096): q[0..2] = 0,427028; 0,175180; −0,010531. K[0][0..2] = 0,156251; −0,033908; 0,155505. P[0][0..2] = −0,174379; −0,056327; 0,073306.

**Algoritma.**
```text
attend(idx): w = softmax(16 · K[idx]·q);  o = Σ w·V[idx]
o_full = attend(0..T-1)
skor_j = (P_dI k_j)·(P_dI q)                     # indexer murah berdimensi d_I
skor_blok_b = max_j∈b skor_j   (opsi: mean)       # gaya MSA: max-pool
blok terakhir (berisi query) diberi +∞ (blok lokal selalu dipilih)
terpilih = k blok dengan skor tertinggi (urut stabil)
o_sparse = attend(semua token di blok terpilih)
readout: kena? (blok ⌊p/B⌋ ∈ terpilih), galat ||o_sparse − o_full|| / ||o_full||, kunci dihitung = k·B, fraksi = kB/T
```
**Kontrol.** seed (1–999, default 7); T (1.024/2.048/4.096, default 4.096); B (16/32/64/128, default 64); k (1–64, default 4); \(d_I\) (1/2/4/8/16/32, default 4); skor blok (max/mean, default max); preset "parameter nyata": MiniMax-M3 (B 128, k 16 → 2.048 kunci), DSA (B 1, k 2.048), QSA (B 4, k 512). Catatan di layar: pada T 4.096, anggaran 2.048 kunci = 50% (tidak jarang); pada T 1M = 0,2%.

**Visual.** (1) Pita horizontal T token yang dikelompokkan per blok: tinggi batang = skor indexer blok, blok terpilih hijau, blok jarum ditandai bintang merah; (2) dua batang 8 dimensi `o_full` vs `o_sparse`; (3) panel statistik "peluang kena" dari sidecar `lab_indexer.kurva_hit` (heatmap \(d_I\) × k). Penjelasan: indexer nyata dilatih dengan KL agar meniru attention utama; di sini kualitasnya diwakili dimensi proyeksi \(d_I\).

**Vektor uji** (sidecar `lab_indexer.vektor_uji`; bobot attention penuh pada jarum: seed 7 = 0,962; seed 11 = 0,934; seed 3 = 0,978):
| seed, T, B, k, \(d_I\), skor | blok jarum | terpilih | kena | galat relatif |
|---|---|---|---|---|
| 7, 4.096, 64, 4, 4, max | 19 | [29, 31, 44, 63] | tidak | 1,302099 |
| 7, 4.096, 64, 4, 16, max | 19 | [19, 23, 30, 63] | ya | 0,036203 |
| 7, 4.096, 64, 1, 4, max | 19 | [63] | tidak | 1,116242 |
| 7, 4.096, 64, 64, 4, max | 19 | semua 64 | ya | 0,000000 |
| 11, 4.096, 128, 16, 2, max | 9 | 16 blok tanpa 9 | tidak | 1,123301 |
| 3, 2.048, 32, 8, 4, max | 19 | [13, 25, 29, 34, 37, 43, 62, 63] | tidak | 1,199027 |
`o_full[0..2]` seed 7 = 2,888639; −0,005139; −0,002813; `o_sparse` (\(d_I\) 16) = 2,993062; −0,001029; −0,000606. Kurva peluang kena (100 seed, T 2.048, B 64): \(d_I\) 32 → k 2: 0,95, k 4: 0,99; \(d_I\) 16 → 0,49 / 0,78 / 0,90 (k 8) / 0,99 (k 16); \(d_I\) 4 → 0,04 / 0,12 / 0,28 / 0,61; k = 1 selalu 0 (slot satu-satunya dipakai blok lokal).

**Kasus tepi.** Jarum di blok lokal (p di blok terakhir): selalu kena; k ≥ jumlah blok: sparse = penuh, galat 0; skor blok mean melemahkan jarum tunggal (rata-rata 64 token); \(d_I\) = 1: skor nyaris acak.

### 7.3 `lab-linear-attention` — Linear Attention sebagai Memori Berukuran Tetap (2D, simulasi)

**Tujuan dan yang harus disadari.** Memori tetap berarti kapasitas terbatas (±d pasangan ortogonal); delta rule bisa menimpa dengan tepat; gating melupakan yang lama; softmax attention mengingat semua tetapi memorinya tumbuh. Karena itu layer linear tidak berdiri sendiri.

**Data.** `Rng(seed)`; untuk i = 0..N−1 berselang: \(k_i\) = d normal lalu dinormalisasi, \(v_i\) = \(d_v\) normal (menambah N tidak mengubah pasangan lama). Mode key "ortogonal": Gram–Schmidt berurutan atas \(k_1..k_d\); key ke-(d+1) dan seterusnya tetap acak ternormalisasi.

**Algoritma.**
```text
linear biasa:   S = α·S + v kᵀ
delta / gated:  S = α·S;  S = S + β (v − S k) kᵀ          # α = 1 → delta murni
softmax:        R_i = Σ_j softmax_j(s · k_i·k_j) v_j       # menyimpan semua N pasangan
galat_i = ||S k_i − v_i||² / ||v_i||²;   dikenali_i = [argmax_j cos(S k_i, v_j) = i]
memori: state d×d_v angka (tetap) vs softmax N·(d + d_v) angka (tumbuh)
```
**Kontrol.** d = \(d_v\) (4/8/16/32, default 16); N (1–64, default 16, juga tombol "simpan satu lagi" untuk animasi); mode (linear / delta / gated / softmax, default delta); β (0,1–1, default 1); α (0,8–1, default 1 kecuali mode gated 0,95); s softmax (1–16, default 8); key acak / ortogonal; seed (default 18).

**Visual.** (1) Heatmap state S (d × d) yang berubah tiap penyimpanan, dengan suku tulis \(\beta(v-Sk)k^\top\) disorot; (2) kurva galat rata-rata vs N untuk keempat mode dengan garis vertikal N = d berlabel "kapasitas ±d"; (3) batang galat per posisi (yang lama vs yang baru); (4) penghitung memori (angka disimpan) per mode.

**Vektor uji.** Contoh dua pasangan (§2.4, sidecar `lab_linear_attention.dua_pasangan_ortonormal`, `dua_pasangan_tidak_ortogonal`, `timpa`, `beta_setengah`, `gating_alpha_setengah`): \(S_2=[[1,3],[2,-1]]\); key [0,6; 0,8]: linear [2,8; 1,4] / [3,6; 0,2], delta [2,44; 0,68] / [3; −1]; timpa → delta [−2; 5], linear [−1; 7]; β 0,5 → [−0,5; 3,5]; α 0,5 → [0,5; 1] dan [3; −1]. Kapasitas d = 16, seed 18 (`kapasitas_d16_seed18`): N 16 → linear 1,1454; delta 0,7334; delta-ortogonal 0,0000; gated 0,95 0,7358; softmax 0,0031. N 20 → 1,3135; 0,7722; 0,3814; 0,7559; 0,0033. N 64 → 3,9978; 1,7228; 1,6588; 1,2686; 0,0172. Dikenali N 32: 0,6875; 0,4375; 0,59375; 0,34375; 1,0. Per posisi N 24 (delta): posisi 23 → 0,0; posisi 0 → 1,205. β (N 16): 0,25 → 0,6887; 0,5 → 0,5609; 1 → 0,7334. Cek RNG: `Rng(18)` normal pertama = −1,080655019435.

**Kasus tepi.** N = 1: semua mode galat 0; key identik dua kali: delta menimpa (galat value lama 1 terhadap dirinya), linear menjumlah; α = 0: hanya pasangan terakhir yang tersisa; β = 0: tidak ada yang tersimpan (galat 1).

### 7.4 `lab-peta-layer` — Peta Jenis Layer dari Konfigurasi (2D, aset nyata)

**Tujuan dan yang harus disadari.** Model 2026 adalah susunan beberapa jenis layer, bukan tumpukan blok seragam; dan vendor menamai field dengan cara berbeda.

**Data.** Sidecar `peta_layer.model` (16 config resmi: repo, sha 7 karakter, tanggal repo, lisensi, field sumber, string `pola`, `hitungan`, `legenda`, catatan; Mistral Large 4 dan GLM-5.4 juga `indexer_types` sebagai string f/s). Aset `konfig-model` (milik bersama M17–M20, resep R20) boleh dipakai bila sudah ada; lab ini cukup dengan sidecar. Legenda huruf: S jendela, F penuh, L linear GDN, K linear KDA, N lightning, I attention ber-indexer, C CSA, H HCA, W jendela 128 saja, M Mamba-2, E MoE tanpa mixer, * attention (Nemotron).

**Algoritma.** Untuk tiap model: gambar pita 1 baris berisi `jumlah_layer` sel (lebar sama), warna per huruf; urutkan model menurut tanggal; ringkasan rasio di kanan (mis. "45 L : 15 F = 3 : 1"). Hover sel: nomor layer (tampilkan berbasis 0 **dan** catat bila config aslinya berbasis 1), jenis, arti, field sumber, parameter kunci (mis. "top-16 blok × 128"). Filter: "tampilkan hanya model konteks 1M" (`max_position_embeddings` 1.048.576).

**Kontrol.** Daftar model (centang, default semua); urutan (tanggal / jumlah layer / vendor); toggle "tafsiran transformers 5.27.1" (mengganti label dengan `layer_types` hasil normalisasi, mis. M → `linear_attention`).

**Visual.** Pita berwarna 2D (`Plot.tokens` cocok), satu baris per model, label repo + tanggal + lisensi; kotak sumber dan tanggal (24 Des 2026).

**Vektor uji** (hitungan dari sidecar): gpt-oss-20b S 12 / F 12 (berselang, mulai S); Gemma 4 31B S 50 / F 10 (layer 5, 11, … penuh); Qwen3.5-397B L 45 / F 15 (layer 3, 7, … penuh); Qwen4-35B L 30 / I 10 (config mentah menulis 10 `full_attention`; huruf I berasal dari field `indexer_*`); Kimi-Linear K 20 / F 7 (layer berbasis 0: 3, 7, 11, 15, 19, 23, 26); Kimi K3 K 69 / F 24 (dua layer terakhir F); DeepSeek-V3.2 I 61; DeepSeek-V4-Pro H 31 / C 30 (mulai "HHCH"); V4-Flash W 2 / C 21 / H 20 (mulai "WWCH"); MiniMax-M1 N 70 / F 10; M2 F 62; M3 F 3 / I 57; Mistral Large 4 I 72 (indexer f 44 / s 28); GLM-5.4 I 78 (f 21 / s 57); Nemotron M 23 / E 23 / * 6.

**Kasus tepi.** Model dengan > 90 layer (Kimi K3 93) harus tetap terbaca di 390 px (sel minimal 2 px atau gulir horizontal); Kimi `full_attn_layers` berisi 92 dan 93 (dua penuh berturut-turut) adalah data, bukan galat.

### 7.5 `lab-biaya-sejuta` — Biaya Sejuta Token (2D, kalkulator)

**Tujuan dan yang harus disadari.** Cache dan komputasi per token tiap skema pada panjang konteks yang dipilih; sparse menghemat komputasi tetapi belum tentu memori; kompresi dan state tetap menghemat memori; klaim vendor ditampilkan terpisah dengan sumber dan tanggal.

**Data.** Rumus §2.7 dan preset sidecar `biaya_skema.preset` (9 preset dari config resmi). Panel klaim: sidecar `klaim_vendor.klaim` (7 klaim, kutipan persis, kondisi, tanggal, URL, status pengukuran pihak ketiga, cek hitungan R18).

**Algoritma.** Untuk T terpilih, jumlahkan cache dan FLOPs per layer sesuai susunan preset (fungsi `full_layer` … `gdn_layer` di §4.8, porting langsung ke JS). Tampilkan juga \(2N_{\text{aktif}}\) bila tersedia dan rasio mixer : parameter. Mode banding: dua preset berdampingan dengan rasio (mis. V4-Pro / V3.2).

**Kontrol.** Preset (dropdown, default DeepSeek-V4-Pro vs DeepSeek-V3.2); T (1.024 → 1.048.576, log, default 1.048.576); batch (1–64, default 1; cache dikali batch); byte KV (bf16/fp8, default bf16; tidak berlaku untuk entri DeepSeek-V4 yang sudah campuran).

**Visual.** Dua grafik log–log terhadap T: cache (GiB) dan FLOPs mixer per token, satu garis per preset; titik T terpilih ditandai; kartu klaim vendor di bawahnya berlabel "klaim vendor" dengan warna berbeda dari hasil hitungan.

**Vektor uji** (sidecar `biaya_skema.vektor_uji`, batch 1):
| Preset | T | cache (GiB) | FLOPs mixer/token | total FLOPs/token |
|---|---|---|---|---|
| llama31_8b | 131.072 | 16,0000 | 6,872·10¹⁰ | 8,478·10¹⁰ |
| qwen35_397b | 1.048.576 | 30,1789 | 5,157·10¹¹ | 5,497·10¹¹ |
| deepseek_v32 | 1.048.576 | 76,2500 | 1,083·10¹² | 1,157·10¹² |
| deepseek_v4_pro | 1.048.576 | 5,2967 | 2,055·10¹¹ | 3,035·10¹¹ |
| deepseek_v4_pro | 4.096 | 0,0249 | 1,086·10¹⁰ | 1,089·10¹¹ |
| minimax_m3 | 1.048.576 | 134,2500 | 1,681·10¹¹ | — |
Rasio V4-Pro / V3.2 total FLOPs: 0,964 (4K), 0,553 (128K), 0,262 (1M).

**Kasus tepi.** T < W atau T < m: jendela = penuh, belum ada entri terkompresi; T tidak habis dibagi m: pakai floor (grup lengkap saja); preset tanpa \(N_{\text{aktif}}\) resmi (Gemma 4, MiniMax-M3): sembunyikan total dan tulis alasannya; T di atas konteks resmi model (mis. Llama 3.1 8B > 131.072): tampilkan peringatan "hipotetis".

## 8. Spesifikasi gambar, diagram & storyboard video

Semua gambar SVG buatan sendiri; jangan menyalin gambar paper. Sitasi di bawah gambar memakai pola "diadaptasi dari …".

**G1 — Tiga gagasan: pilih sebagian, mampatkan, ganti dengan state.** Tiga panel berjajar di atas satu deret 32 kotak token (kotak terakhir = query, warna aksen). Panel 1 "Pilih sebagian": garis dari query hanya ke 2 kelompok kotak berwarna hijau (blok terpilih) + kelompok lokal; label "indexer: skor murah → top-k". Panel 2 "Mampatkan": kotak dikelompokkan per 4, tiap kelompok mengecil menjadi satu kotak oranye lebar; label "4 token → 1 entri KV". Panel 3 "Ganti dengan state": semua kotak mengalir ke satu matriks kecil 4 × 4 (state), query membaca matriks; label "state berukuran tetap, d × d". Angka di bawah: "dilihat per query pada 1M token: 2.048 token | 1.152 entri (CSA) | 0 token, 1 state". Contoh model per panel: DeepSeek-V3.2 / MiniMax-M3; DeepSeek-V4; Qwen3.5 / Kimi K3. Sumber: hitungan modul + config resmi.

**G2 — Indexer dan attention atas blok terpilih.** Alur kiri→kanan: hidden state \(h_t\) → cabang atas tipis "indexer" (proyeksi kecil \(q^I\), \(k^I\), ReLU, bobot per head \(w^I\)) → batang skor per blok (16 blok, 4 tertinggi hijau) → "top-k" → cabang bawah tebal "attention utama" yang hanya menerima K,V dari blok hijau + blok lokal. Rumus di samping: \(I_{t,s}=\sum_j w^I_{t,j}\mathrm{ReLU}(q^I_{t,j}\cdot k^I_s)\). Anotasi biaya: indexer \(O(T)\) per query (masih kuadratik total), inti attention \(O(k)\). Garis putus-putus "KL ke distribusi attention utama (hanya melatih indexer)". Diadaptasi dari arXiv 2512.02556 (Gambar 2) dan arXiv 2606.13392 (Gambar 1).

**G3 — Attention terkompresi dua tingkat.** Satu deret 32 token di atas. Baris tengah "CSA, m = 4": kelompok 4 token dengan jendela tumpang-tindih (setiap entri menggabungkan separuh dari jendela sebelumnya), panah softmax-bobot per kanal ke 8 entri oranye; di atasnya indexer memilih 3 entri (bingkai hijau). Baris bawah "HCA, m′ = 128": 1 entri merah besar per 128 token (skala dipadatkan, beri tanda "≈"). Kanan: query menerima (a) entri CSA terpilih + 128 token jendela di layer CSA, (b) semua entri HCA + 128 token jendela di layer HCA. Tabel kecil angka 1M token: CSA 262.144 entri tersimpan, 1.024 dipakai (Pro); HCA 8.192 tersimpan, semua dipakai; entri 576 byte (64 dim bf16 + 448 dim FP8). Pita layer V4-Pro "HHCHCH…" di bawahnya. Diadaptasi dari arXiv 2606.19348 (Gambar 3–4).

**G4 — Delta rule sebagai tulis–hapus pada memori asosiatif.** Empat langkah berjajar memakai angka §2.4: (1) \(S_1\) heatmap 2 × 2 setelah menulis \((k_1,v_1)\); (2) baca \(S_1k_2\) = "prediksi" (kotak abu-abu); (3) "koreksi" \(\beta(v_2-S_1k_2)\) (kotak merah) ditulis sepanjang arah \(k_2\); (4) \(S_2=[[1,3],[2,-1]]\), baca \(k_1\to[1,2]\) dan \(k_2\to[3,-1]\) dengan centang. Panel bawah perbandingan "linear attention biasa: tambah" vs "delta rule: koreksi" pada key [0,6; 0,8] (angka §2.4 butir 4). Pita kecil gating: α mengecilkan seluruh heatmap. Rumus: \(S_t=S_{t-1}(\alpha_t(I-\beta_tk_tk_t^\top))+\beta_tv_tk_t^\top\). Diadaptasi dari arXiv 2412.06464 (Tabel 1, sudut pandang online learning).

**G5 — Pola hibrida tiga banding satu.** Menara 12 blok (dari bawah): L L L F berulang 3 kali; blok L hijau bertuliskan "Gated DeltaNet / KDA: state tetap", blok F biru "attention penuh: KV cache tumbuh"; setiap blok diikuti MoE (abu-abu tipis). Di kanan: dua batang memori pada 1M token untuk 60 layer berdimensi Qwen3.5: "semua penuh ≈ 120 GiB" vs "3:1 ≈ 30 GiB + 180 MiB state". Catatan bawah: Qwen4 mengganti F dengan QSA (jarang), Kimi memakai MLA tanpa RoPE di F. Sumber: config resmi Qwen3.5-397B-A17B, Kimi-Linear-48B-A3B, Qwen4-35B-A3B; hitungan modul.

**G6 — Garis waktu teknik 2025–2026 dengan sumber.** Sumbu waktu Feb 2025 → Des 2026, tiga jalur warna (jarang / terkompresi / linear-hibrida) + satu jalur "kritik & studi": NSA, MoBA (Feb 2025) • MiniMax-M1 (Jun 2025) • studi 72 model (Jul 2025) • Qwen3-Next (Sep 2025) • DeepSeek-V3.2-Exp DSA (29 Sep 2025) • blog MiniMax M2 (29 Okt 2025) • Kimi Linear (30 Okt 2025) • Qwen3.5 (Feb 2026) • GLM-5 DSA (Feb 2026) • DeepSeek-V4 CSA/HCA (Apr 2026) • MSA/MiniMax-M3 (Jun 2026) • Kimi K3 (Jun–Jul 2026) • QSA Qwen3.8-Flash-Next (Agu 2026) • Mistral Large 4 indexer bersama (Sep 2026) • GLM-5.4, Qwen4 (Des 2026). Tiap titik membawa ID arXiv atau "repo HF" dan tanggal dari tabel §6. Label kaki: "tanggal repo HF = tanggal repo dibuat, bukan pengumuman".

**Video kandidat `v-attention-jarang` — "Dari attention penuh ke indexer + blok terpilih" (90 detik).**
| Adegan | Durasi | Visual | Narasi teks di layar | Data |
|---|---|---|---|---|
| 1 | 0–12 s | Matriks causal 64 × 64 terisi penuh, lalu kamera mundur ke "1.000.000 × 1.000.000" | "Sejuta token: 10¹² pasangan per head per layer. Satu matriks fp16 = 2 TB." | §2.1 |
| 2 | 12–25 s | Diagonal tipis tersisa (jendela 8) | "Jendela geser: murah, tetapi buta pada yang jauh." | pola §7.1, W 8 |
| 3 | 25–42 s | Muncul cabang kecil "indexer": batang skor per blok, 2 blok tertinggi menyala | "Indexer: skor murah untuk setiap blok. Pilih top-k." | rumus DSA |
| 4 | 42–58 s | Attention penuh hanya di blok terpilih + blok lokal; jarum (bintang) di blok jauh tertangkap | "Attention penuh hanya di blok terpilih. Jarum tertangkap: galat 0,036." | §7.2 seed 7, \(d_I\) 16 |
| 5 | 58–72 s | Ulangi dengan indexer kasar: jarum terlewat, keluaran berubah merah | "Bila indexer meleset, informasinya hilang: galat 1,30." | §7.2 seed 7, \(d_I\) 4 |
| 6 | 72–90 s | Penghitung: 488× (teori) → 28× (dengan indexer); logo "klaim MiniMax 28,4×" | "Indexer masih menilai semua token. Hemat 28×, bukan 488×." | §2.2 |

## 9. Kesalahan umum, miskonsepsi & tips debugging

**Miskonsepsi wajib (spesifikasi) dan bantahannya.**
1. *"Konteks sejuta token berarti model memperhatikan semua token."* Tiap query DeepSeek-V3.2 melihat 2.048 token per layer; HCA melebur sejuta token menjadi 8.192 entri; layer linear tidak menyimpan token sama sekali. Konteks panjang = token mana pun *bisa* berpengaruh, bukan semua pasangan dihitung (§2.1).
2. *"Linear attention adalah attention yang dipercepat."* Ia memori berukuran tetap dengan kapasitas ±d pasangan per head; softmax attention menyimpan semuanya (§2.4, tabel kapasitas: N 64 → delta 1,72 vs softmax 0,017).
3. *"Kalau vendor bilang 27% biaya, pasti berlaku di semua beban kerja."* Kutipan aslinya: 27% FLOPs inferensi satu token pada konteks 1M dibanding V3.2. Model kasar: 0,96 pada 4K. Harga API pun keputusan bisnis (V3.2-Exp: "50%+" lebih murah) (§2.7).
4. *"Transformer murni masih merupakan arsitektur semua LLM terbaik."* Dari 16 config resmi, hanya MiniMax-M2 yang seluruhnya attention penuh biasa; model tertutup tidak diketahui (§2.8).

**Miskonsepsi tambahan.**
5. *"Sparse attention mengecilkan KV cache."* MSA dan QSA menyimpan semua K,V (cache MiniMax-M3 ±134 GiB pada 1M, bf16); yang mengecil adalah komputasi dan byte yang dibaca. Kompresi (CSA/HCA) dan state tetap yang mengecilkan cache.
6. *"Indexer membuat biaya linear."* Skor indexer atas semua token tetap \(O(T^2)\) (±94% FLOPs attention MSA per query pada 1M).
7. *"Delta rule menjamin tanpa interferensi selama N ≤ d."* Hanya untuk key ortogonal. Dengan key acak dan β = 1, galat sudah 0,41 pada N = 8 (d = 16).
8. *"MLA dan CSA sama-sama 'kompresi KV', jadi sama."* MLA memampatkan fitur per token (jumlah entri tetap T); CSA/HCA memampatkan urutan (T/4, T/128).
9. *"Hibrida 3:1 berarti 25% biaya."* Cache memang ±¼ (bila dimensi layer penuh sama), tetapi FLOPs pada konteks panjang tetap didominasi layer penuh yang tersisa (Kimi Linear: 5,1·10¹¹ FLOPs/token pada 1M dari 7 layer MLA).

**Tips debugging untuk builder.**
- **Konvensi state:** paper GDN \(S\in\mathbb{R}^{d_v\times d_k}\), \(o=Sq\); kode HF dan Kimi \(S\in\mathbb{R}^{d_k\times d_v}\), \(o=S^\top q\). Saat membandingkan, transpos state (uji §4.4: selisih 3,0·10⁻⁷).
- **Skala query:** fungsi HF mengalikan q dengan \(d_k^{-1/2}\) di dalam; jangan mengalikan dua kali.
- **`g` adalah log α** (≤ 0), bukan α. Memberi α langsung membuat state meledak (exp(α) > 1).
- **Bentuk paralel butuh α > 0**: log α untuk α = 0 → −∞; jepit α ≥ 1e-6 atau pakai bentuk rekuren.
- **float32 cukup** untuk T pendek (galat 3·10⁻⁷); untuk T panjang dengan α kecil, \(\gamma_t/\gamma_i\) bisa underflow: hitung di ruang log seperti kode HF (`cum_decay` lalu `exp(cum_i − cum_j)` dengan mask).
- **Indeks Kimi berbasis 1**; `compress_ratios` DeepSeek-V4 berisi L + 1 entri (MTP); Step-5 `layer_types` 95 entri untuk 92 layer (jangan dipotong tanpa catatan).
- **Peringatan fallback** "`chunk_gated_delta_rule` is falling back to its reference PyTorch implementation" normal di mesin tanpa `flash-linear-attention`.
- **Lab indexer:** bila galat kecil padahal "tidak kena", periksa bobot attention penuh pada jarum (harus ±0,93–0,98); bila jarum tidak dominan, tugasnya terlalu sulit (resep D 32, noise 0,35/√D, s 16).
- **JS vs Python:** uji `Rng(18)` normal pertama = −1,080655019435 sebelum membandingkan vektor uji.

## 10. Bank soal kuis

1. Satu matriks skor attention (fp16, satu head, satu layer) untuk T = 100.000 token berukuran berapa?
   - A. 200 MB · B. 2 GB · C. 20 GB · D. 200 GB
   - Jawaban: **2** (C). \(T^2 = 10^{10}\) pasangan × 2 byte = 2·10¹⁰ byte = 20 GB. Sepuluh kali konteks berarti seratus kali memori.
2. Attention jarang memakai blok B = 128 dan k = 16 blok per query. Pada T = 10⁶, berapa kali lebih sedikit pasangan inti dibanding attention penuh (abaikan indexer)?
   - A. 16× · B. 128× · C. ±488× · D. 2.048×
   - Jawaban: **2** (C). Tiap query menghitung kB = 2.048 pasangan, bukan 10⁶; 10⁶ / 2.048 ≈ 488.
3. MiniMax mengklaim MSA mengurangi komputasi attention per token 28,4× pada 1M token, jauh di bawah ±488×. Penjelasan paling tepat?
   - A. Kernel GPU belum dioptimalkan · B. Indexer masih menilai semua token sehingga biayanya tetap \(O(T^2)\) · C. Blok lokal selalu dipilih · D. Tiga layer awal memakai attention penuh
   - Jawaban: **1** (B). Dengan dimensi MiniMax-M3, indexer (4 head × 128 atas semua token) memakan ±94% FLOPs per query; hitungan kami memberi 28,3× rata-rata prefill.
4. Pada delta rule dengan \(\|k\|=1\), memori lama memprediksi \(S_{t-1}k=[1;2]\). Nilai baru \(v=[-2;5]\), \(\beta=0{,}5\). Berapa \(S_tk\)?
   - A. [−2; 5] · B. [−0,5; 3,5] · C. [−1; 7] · D. [1; 2]
   - Jawaban: **1** (B). \(S_tk=(1-\beta)S_{t-1}k+\beta v=0{,}5[1;2]+0{,}5[-2;5]\). Jawaban C adalah perilaku linear attention biasa (menjumlah).
5. Satu layer Gated DeltaNet punya 64 head value, \(d_k=d_v=128\), state disimpan fp32. Berapa memori state per sekuens?
   - A. 4 MiB · B. 1 MiB · C. 64 KiB · D. 16 MiB
   - Jawaban: **0** (A). 64 × 128 × 128 × 4 byte = 4.194.304 byte = 4 MiB, dan ukuran ini sama pada 1K maupun 1M token.
6. State linear attention berukuran \(d\times d\). Berapa pasangan key–value maksimum yang bisa diambil kembali tanpa interferensi, bila key dipilih sebaik mungkin?
   - A. \(d^2\) · B. d · C. \(\sqrt d\) · D. tak terbatas
   - Jawaban: **1** (B). Crosstalk nol hanya bila key saling ortogonal, dan di \(\mathbb{R}^d\) paling banyak ada d vektor saling ortogonal (percobaan: galat 0 sampai N = 16 untuk d = 16).
7. Teknik mana yang benar-benar mengecilkan KV cache pada konteks 1M?
   - A. MSA (MiniMax-M3) · B. QSA (Qwen4) · C. CSA/HCA (DeepSeek-V4) · D. DSA (DeepSeek-V3.2)
   - Jawaban: **2** (C). MSA, QSA, dan DSA memilih entri yang dihitung tetapi tetap menyimpan semua K,V (DSA malah menambah key indexer); CSA/HCA menyimpan T/4 dan T/128 entri.
8. Config Kimi-Linear-48B-A3B (27 layer) berisi `full_attn_layers` [4, 8, 12, 16, 20, 24, 27], berbasis 1. Dalam indeks berbasis 0, layer attention penuh terakhir adalah?
   - A. 27 · B. 26 · C. 24 · D. 23
   - Jawaban: **1** (B). Layer ke-27 berbasis 1 = indeks 26; mengira berbasis 0 membuat indeks 27 di luar jangkauan.
9. Layer CSA DeepSeek-V4-Pro: rasio kompresi 4, top-k 1.024, jendela 128. Berapa entri yang dilihat satu query di posisi T = 1.048.576?
   - A. 262.144 · B. 1.152 · C. 1.024 · D. 8.320
   - Jawaban: **1** (B). 1.024 entri terkompresi terpilih + 128 token jendela. 262.144 adalah jumlah entri yang tersimpan; 8.320 milik layer HCA.
10. DeepSeek menulis V4-Pro butuh "27% of single-token inference FLOPs ... compared with DeepSeek-V3.2". Kondisi yang benar?
    - A. Berlaku di semua panjang konteks · B. Konteks 1M, FLOPs satu token · C. Biaya API per juta token · D. Biaya training
    - Jawaban: **1** (B). Pada 4K token model kasar memberi rasio ±0,96 karena parameter aktif V4-Pro (49B) lebih besar dari V3.2 (37B).
11. Apa peran gerbang \(\alpha_t\) pada Gated DeltaNet?
    - A. Mengatur seberapa kuat value baru ditulis · B. Melupakan seluruh isi state secara seragam · C. Memilih top-k token · D. Menormalkan query
    - Jawaban: **1** (B). \(\alpha_t\) mengalikan seluruh state; kekuatan tulis diatur \(\beta_t\). Paper: "gating enables rapid memory erasure while the delta rule facilitates targeted updates".
12. Mengapa model hibrida mempertahankan satu layer attention penuh tiap tiga layer linear?
    - A. Agar training stabil saja · B. Layer linear tidak bisa diparalelkan · C. Pencarian eksak pada konteks panjang adalah titik lemah linear attention · D. RoPE hanya bekerja di layer penuh
    - Jawaban: **2** (C). Kimi Linear: "Long-context retrieval remains the primary bottleneck for pure linear attention"; studi 72 model: recall naik tajam bila layer penuh lebih rapat dari 3:1. Layer linear justru bisa diparalelkan (bentuk chunk).

## 11. Latihan & rancangan kode pendamping

**Latihan praktik.**
1. *Hitung sendiri (kertas + Python):* untuk Qwen4-35B-A3B dari config, hitung cache pada T = 262.144 dan 1.048.576 (10 layer × 2 × 2 × 256 × 2 byte × T + key indexer 10 × 128 × 2 byte × T/4 + state 30 × 32 × 128 × 128 × 4 byte). Harapan: 5,21 GiB dan 20,68 GiB dengan rumus di atas (`code/biaya_sejuta.py` juga menghitung state konvolusi bf16, sehingga 5,216 dan 20,685 GiB). Jelaskan mengapa QSA tidak mengecilkan cache.
2. *Kapasitas:* jalankan `code/delta_rule.py` dengan d = 8 dan d = 32; temukan N di mana galat mode ortogonal pertama kali > 0 (harapan: N = d + 1) dan bandingkan dengan softmax. Tulis satu paragraf: apa arti "memori tetap" bagi dokumen 1M token?
3. *Indexer:* di `code/sparse_attention_mini.py`, ubah skor blok dari max ke mean dan ukur peluang kena untuk \(d_I\) 16, k 4 (100 seed). Jelaskan mengapa max-pool (MSA) cocok untuk "jarum" tunggal.

**Rancangan berkas.**
| Berkas | Tujuan | Antarmuka | Tingkat | Keluaran yang diharapkan |
|---|---|---|---|---|
| `project/llm_mini/linear_attention.py` (milik M18) | layer delta rule bergating versi rekuren + bentuk paralel + uji kesetaraan | `gated_delta_recurrent(q, k, v, alpha, beta, S0=None) -> (o, S)`; `gated_delta_parallel(q, k, v, alpha, beta) -> o`; `class GatedDeltaNet(nn.Module)(d_model, n_heads, d_head, use_conv=False, use_out_gate=False)` dengan `forward(x, mode="parallel"\|"recurrent", state=None) -> (y, state)`; konvensi state (B, H, \(d_v\), \(d_k\)) didokumentasikan | `[dijalankan]` uji + `[smoke]` | rekuren vs paralel ≤ 1e-5 (float32; terukur 3,0e-7); bila transformers ada, paritas dengan `torch_recurrent_gated_delta_rule` ≤ 1e-6 (terukur 6,0e-8); hanya torch + numpy |
| `project/tests/test_linear_attention.py` | uji kesetaraan + smoke ≤ 60 s | pytest; seed 0; B 2, H 3, T 37, \(d_k\) 16, \(d_v\) 8 | `[dijalankan]`, `[smoke]` | dua uji lulus; smoke: TinyLM d 64, 2 layer, 19.096 parameter, 600 langkah tugas menyalin, ±18 s, loss turun di bawah ln 15 = 2,708 |
| `code/sparse_attention_mini.py` | indexer + top-k blok pada tugas sintetis | `make_task(seed, T)`, `run(task, B, k, dI, pool, local, s)`; CLI mencetak vektor uji §7.2 dan kurva peluang kena | `[dijalankan]` | 7 vektor uji identik §7.2; kurva 100 seed ±35 s |
| `code/delta_rule.py` | contoh dua pasangan, timpa, β, α, kapasitas, metrik dikenali | fungsi `delta_step`, `gen_pairs`, `store`, `rel_err`, `recog` | `[dijalankan]` | angka §2.4 dan tabel kapasitas |
| `code/introspeksi_arsitektur.py` | model mini acak dari 6 config modern + tafsiran config resmi | `AutoConfig.for_model` + `AutoModelForCausalLM.from_config`; config resmi dibaca dari aset `konfig-model` atau salinan lokal (tanpa jaringan) | `[introspeksi]` (forward model acak dijalankan, < 10 s) | daftar mixer per layer seperti §4.3 |
| `code/biaya_sejuta.py` (usulan tambahan, opsional) | model biaya §2.7 untuk 9 preset | `preset(nama, T) -> dict` | `[dijalankan]` | tabel §2.7 |

Catatan antarmuka: `CausalSelfAttention` milik M10 tidak diubah; layer linear berdiri sendiri dan bisa dipasang di blok M12 sebagai pengganti mixer. Bentuk chunk (seperti `torch_chunk_gated_delta_rule`) cukup dijelaskan dan ditautkan; bentuk paralel penuh \(T\times T\) sudah cukup untuk uji kesetaraan pada sekuens pendek.

## 12. Video YouTube terverifikasi

Semua lolos `node tools/yt-verify.mjs` (ok: true, playable, embeddable) pada 24 Des 2026. Transkrip tidak tersedia ("YouTube may require PO token"); kecocokan dinilai dari judul, deskripsi, dan chapter, isi tidak ditonton.

| ID | Judul persis | Kanal | Durasi | Tanggal | Bahasa | Bagian | Alasan cocok | Bukti |
|---|---|---|---|---|---|---|---|---|
| `hAooAOFRsYc` | Transformers are RNNs: Fast Autoregressive Transformers with Linear Attention (Paper Explained) | Yannic Kilcher | 48:05 | 2020-07-04 | Inggris | `s-linear-delta` | paper Katharopoulos 2020: linear attention = RNN | chapter 20:40 "Linear Attention", 33:55 "Connecting Autoregressive Transformers and RNNs" |
| `RSSVWpBak6s` | Linear Transformers Are Secretly Fast Weight Memory Systems (Machine Learning Paper Explained) | Yannic Kilcher | 51:38 | 2021-02-26 | Inggris | `s-linear-delta` | paper Schlag dkk.: kapasitas dan perbaikan aturan update (delta) | chapter 27:50 "Capacity Limitations of Linear Attention", 31:50 "Improving the Update Rule" |
| `RTJKXK5L8gw` | Lecture 60: Optimizing Linear Attention | GPU MODE | 1:07:38 | 2025-06-07 | Inggris | `s-linear-delta` (lanjutan) | pembicara Songlin Yang, penulis DeltaNet/Gated DeltaNet; algoritma chunk | deskripsi "Speaker: Songlin Yang" |
| `90JZy6ydEW8` | DeepSeek After V3 Lecture 1: Sparse Attention and the Lightning Indexer | Vizuara | 26:49 | 2026-12-22 | Inggris | `s-sparse-indexed` | rumus skor indexer, ReLU, top-k, setelan V3.2 | chapter 09:42 "The index score formula", 17:17 "Dot products, ReLU and top-k", 23:55 "The savings at real scale" |
| `9s79zX71gu0` | DeepSeek Sparse Attention Explained: How It Makes Long Context Cheaper | Visual AI | 24:24 | 2026-11-08 | Inggris | `s-sparse-indexed` | jendela → NSA → DSA → DSA dengan MLA, beranimasi | chapter 07:00 "Native Sparse Attention (NSA)", 15:40 "DeepSeek Sparse Attention (DSA)" |
| `4Djv3cWi5qE` | How is Deepseek V4 so cheap (A deep dive into Sparse Attention) | Neural Breakdown with AVB | 20:57 | 2026-04-30 | Inggris | `s-compressed` | CSA, jendela, HCA DeepSeek-V4 | chapter 6:08 "Compressed Sparse Attention (CSA)", 12:41 "Heavily Compressed Attention (HCA)" |

Cadangan (juga lolos verifikasi): `HEFM4NXsWpQ` "ML Performance Reading Group Session 18: Kimi Delta Attention" (EleutherAI, 1:22:27, 2025-11-30; paper 2510.26692); `Id4iCsRYvlk` "Hybrid Attention Explained: Gated DeltaNet + Full Attention" (Agent Engineering, 12:21, 2026-09-24; chapter "Why keep full attention", "Kimi Linear and Qwen4"); `OIZPhp33NMQ` "Hybrid Attention Explained (Qwen3-Next and Gated DeltaNet)" (Softmaxedd, 10:12, 2026-10-06). Kanal kecil (Vizuara, Visual AI, AVB, Agent Engineering, Softmaxedd) dipilih karena chapter-nya tepat; reputasi kanal tidak setara Yannic Kilcher atau GPU MODE.

## 13. Referensi

**Paper (urut topik).**
- Katharopoulos, Vyas, Pappas & Fleuret (2020). *Transformers are RNNs: Fast Autoregressive Transformers with Linear Attention.* ICML 2020. https://arxiv.org/abs/2006.16236 [dicek]
- Schlag, Irie & Schmidhuber (2021). *Linear Transformers Are Secretly Fast Weight Programmers.* ICML 2021. https://arxiv.org/abs/2102.11174 [dicek]
- Yang, Wang, Zhang, Shen & Kim (2024). *Parallelizing Linear Transformers with the Delta Rule over Sequence Length.* arXiv v1 10 Jun 2024, v6 "Final camera ready" 15 Jan 2025 (venue tidak dicek). https://arxiv.org/abs/2406.06484 [dicek: judul, penulis, tanggal]
- Yang, Kautz & Hatamizadeh (2024; ICLR 2025). *Gated Delta Networks: Improving Mamba2 with Delta Rule.* https://arxiv.org/abs/2412.06464 [dicek]
- Gu & Dao (2023). *Mamba: Linear-Time Sequence Modeling with Selective State Spaces.* https://arxiv.org/abs/2312.00752 [dicek: judul dan tanggal]
- Dao & Gu (2024). *Transformers are SSMs: Generalized Models and Efficient Algorithms Through Structured State Space Duality.* https://arxiv.org/abs/2405.21060 [dicek: judul dan tanggal]
- Kimi Team (2025). *Kimi Linear: An Expressive, Efficient Attention Architecture.* https://arxiv.org/abs/2510.26692 [dicek]
- MiniMax (2025). *MiniMax-M1: Scaling Test-Time Compute Efficiently with Lightning Attention.* https://arxiv.org/abs/2506.13585 [dicek]
- Yuan dkk. (2025). *Native Sparse Attention: Hardware-Aligned and Natively Trainable Sparse Attention.* ACL 2025. https://arxiv.org/abs/2502.11089 [dicek]
- Lu dkk. / Moonshot (2025). *MoBA: Mixture of Block Attention for Long-Context LLMs.* https://arxiv.org/abs/2502.13189 [dicek: abstrak]
- DeepSeek-AI (2025). *DeepSeek-V3.2: Pushing the Frontier of Open Large Language Models.* https://arxiv.org/abs/2512.02556 [dicek]
- DeepSeek-AI (2026). *DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence.* https://arxiv.org/abs/2606.19348 [dicek]
- Lai dkk. / MiniMax (2026). *MiniMax Sparse Attention.* https://arxiv.org/abs/2606.13392 [dicek]
- Kimi Team (2026). *Kimi K3: Open Frontier Intelligence.* https://arxiv.org/abs/2607.24653 [dicek: abstrak]
- Qiu dkk. / Qwen (2026). *On the Design of Qwen3.8-Next Architecture: Evaluation, Efficiency, and Training Stability.* https://arxiv.org/abs/2608.30320 [dicek: abstrak]
- GLM-5-Team (2026). *GLM-5: from Vibe Coding to Agentic Engineering.* https://arxiv.org/abs/2602.15763 [dicek: abstrak]
- Wang, Zhu, Abreu dkk. (2025; v2 24 Jun 2026). *A Systematic Analysis of Hybrid Linear Attention.* https://arxiv.org/abs/2507.06457 [dicek: abstrak, penulis] — pihak ketiga (bukan vendor model flagship).
- Cerruti, Rieder, Rowlands, Jin & Schlag (2026). *Linear Attention Architectures: Mechanisms, Trade-offs, and Cross-Layer Routing.* https://arxiv.org/abs/2607.07953 [dicek: abstrak, penulis] — studi 350M/15B token; KDA + Muon loss validasi terendah.
- Arora dkk. (2023). *Zoology: Measuring and Improving Recall in Efficient Language Models.* https://arxiv.org/abs/2312.04927 [dicek: judul dan tanggal]
- Jelassi dkk. (2024). *Repeat After Me: Transformers are Better than State Space Models at Copying.* https://arxiv.org/abs/2402.01032 [dicek: judul dan tanggal]
- Nawrot dkk. (2025; v3 2026). *The Sparse Frontier: Sparse Attention Trade-offs in Transformer LLMs.* https://arxiv.org/abs/2504.17768 [dicek: judul dan tanggal]
- Tan, Shen, Li, Liu, Wu & Ye (30 Sep 2026). *The Evolution of Attention in Large Language Models: Mechanisms, Trade-offs, and Emerging Trends.* https://arxiv.org/abs/2609.39661 [dicek: abstrak, penulis] — survei bacaan lanjut yang diminta spesifikasi (lensa lima dimensi: Memory Representation, Memory Update, Access, Readout, Integration).

**Dokumen vendor dan config.**
- DeepSeek, "Introducing DeepSeek-V3.2-Exp" (29 Sep 2025). https://api-docs.deepseek.com/news/news250929 [dicek]
- MiniMax, "Why Did M2 End Up as a Full Attention Model?" (29 Okt 2025). https://www.minimax.io/news/why-did-m2-end-up-as-a-full-attention-model [dicek]
- Model card Qwen3-Next-80B-A3B-Instruct https://huggingface.co/Qwen/Qwen3-Next-80B-A3B-Instruct [dicek]; Qwen3.5-397B-A17B https://huggingface.co/Qwen/Qwen3.5-397B-A17B [dicek]; Qwen4-35B-A3B https://huggingface.co/Qwen/Qwen4-35B-A3B [dicek]
- Blog Qwen3.5 (Alibaba Cloud, 17 Feb 2026) https://www.alibabacloud.com/blog/602894 [dicek: teks; angka throughput tidak ditemukan]
- 16 config.json resmi (URL dan sha di sidecar `peta_layer`), mis. https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro/raw/main/config.json [dicek]
- FlashMLA README https://github.com/deepseek-ai/FlashMLA [dicek]
- Kode transformers 5.27.1 terpasang: `models/deepseek_v32`, `deepseek_v4`, `minimax_m3_vl`, `qwen3_5`, `qwen4`, `kimi_linear`, `mistral_large4`, `masking_utils.py`, `cache_utils.py` [dicek, introspeksi lokal]

**Sumber sekunder (penunjuk jalan).**
- Raschka, *The Big LLM Architecture Comparison* (pembaruan terakhir 2 Apr 2026). https://magazine.sebastianraschka.com/p/the-big-llm-architecture-comparison [dicek]
- Raschka, LLM Architecture Gallery, halaman "Hybrid Attention" (pembaruan 23 Des 2026). https://sebastianraschka.com/llm-architecture-gallery/hybrid-attention/ [dicek]
- The Batch, "Alibaba's new model uses hybrid attention layers …" (17 Sep 2025). https://www.deeplearning.ai/the-batch/alibabas-new-model-uses-hybrid-attention-layers-and-a-sparse-moe-architecture-for-speed-and-performance [dicek]

**Cara membaca 5 paper terpenting.**
- *Gated DeltaNet (2412.06464).* Baca §2 (linear attention → Mamba2 → DeltaNet dalam satu notasi \(S\in\mathbb{R}^{d_v\times d_k}\)) dan §3.1 (rumus gated delta rule + Tabel 1 online learning). Lompati dulu §3.3 dan Lampiran A (representasi WY); kembali ke sana setelah memahami bentuk paralel §2.4 modul ini. Perhatikan studi S-NIAH §3.2 sebagai bukti sintetis, bukan bukti skala besar.
- *DeepSeek-V3.2 (2512.02556).* Bacaan wajib hanya §2.1 (rumus indexer, dua tahap training dengan angka token) dan §2.3 (biaya: \(O(L^2)\to O(Lk)\), indexer tetap kuadratik, biaya diestimasi di H800). Sisanya tentang RL dan agent (M24, M32).
- *DeepSeek-V4 (2606.19348).* Baca §2.3 (CSA, HCA, indexer, jendela, sink) bersama tabel konfigurasi di bagian setelan model; cocokkan setiap angka dengan `compress_ratios` di config. Pisahkan angka efisiensi (Gambar 1 kanan, abstrak) yang merupakan klaim estimasi vendor.
- *Kimi Linear (2510.26692).* Baca §3 (KDA dan konvensi \(S\in\mathbb{R}^{d_k\times d_v}\)), §4 (arsitektur 3:1, NoPE), lalu ablasi rasio di §5.2. Saat membaca "fair comparisons", catat bahwa pembandingnya MLA penuh yang dilatih penulis sendiri.
- *MiniMax Sparse Attention (2606.13392).* Baca §3 (blok, top-k per grup GQA, blok lokal, KL dengan stopgrad) dan bagian kernel hanya sekilas. Bandingkan klaim 28,4× dengan hitungan §2.2 modul ini.

## 14. Glosarium modul

- **Sparse attention**: attention yang untuk tiap query hanya menghitung sebagian pasangan (query, key); polanya bisa tetap (jendela) atau terpelajar (indexer).
- **Indexed attention**: attention jarang yang pemilihan entrinya ditentukan indexer per query; nama tipe layer `indexed_attention` di config Mistral Large 4, GLM-5.4, dan tafsiran transformers untuk DeepSeek-V3.2, MiniMax-M3, Qwen4.
- **Indexer**: modul kecil (mis. 64 head × 128 dimensi, ReLU) yang memberi skor murah ke setiap token atau blok, lalu memilih top-k; dilatih dengan KL ke distribusi attention utama karena top-k tidak terdiferensialkan.
- **Compressed attention**: attention atas entri KV yang masing-masing meringkas m token berturut-turut (CSA m = 4 + top-k; HCA m′ = 128, padat).
- **Linear attention**: mixer urutan yang mengganti \(\exp(q\cdot k)\) dengan hasil kali fitur sehingga masa lalu diringkas menjadi matriks state; biaya per token konstan.
- **Delta rule**: aturan tulis \(S_t=S_{t-1}(I-\beta_tk_tk_t^\top)+\beta_tv_tk_t^\top\), satu langkah SGD pada \(\tfrac12\|Sk_t-v_t\|^2\); menulis koreksi, sehingga bisa menimpa asosiasi lama.
- **Gated DeltaNet**: delta rule + gerbang lupa skalar \(\alpha_t\) per head (Yang, Kautz & Hatamizadeh, ICLR 2025); dipakai Qwen3-Next, Qwen3.5, Qwen4.
- **State berukuran tetap**: memori layer linear (mis. 64 head × 128 × 128) yang ukurannya tidak bergantung panjang konteks; kapasitasnya ±d pasangan ortogonal per head.
- **Mixer urutan hibrida**: susunan layer yang mencampur jenis mixer (mis. 3 linear : 1 attention penuh, atau linear + sparse) dalam satu model.
- **Kompresi KV**: mengurangi ukuran cache dengan meringkas entri di sumbu urutan (CSA/HCA); dibedakan dari laten per token (MLA, M17) dan kuantisasi (M38).
- **Lightning indexer**: nama DeepSeek untuk indexer DSA/CSA (\(I_{t,s}=\sum_jw_{t,j}\mathrm{ReLU}(q_{t,j}\cdot k_s)\)).
- **DSA (DeepSeek Sparse Attention)**: lightning indexer + top-2.048 token di atas MLA (DeepSeek-V3.2).
- **CSA / HCA**: Compressed Sparse Attention dan Heavily Compressed Attention DeepSeek-V4.
- **MSA (MiniMax Sparse Attention)**: attention blok-jarang di atas GQA; top-16 blok × 128 token per grup, blok lokal selalu dipilih.
- **QSA (Qwen Sparse Attention)**: indexer atas micro-blok 4 token (key dirata-rata), anggaran 2.048 token.
- **KDA (Kimi Delta Attention)**: Gated DeltaNet dengan gerbang lupa per kanal \(\mathrm{Diag}(\boldsymbol\alpha_t)\).
- **Indexer bersama**: layer `shared` yang memakai ulang top-k dari layer `full` sebelumnya (Mistral Large 4, GLM-5.4).
- **Crosstalk (interferensi)**: sumbangan pasangan lain saat membaca memori dengan key yang tidak ortogonal.
- **Fast weights**: tafsir state linear attention sebagai matriks bobot yang ditulis saat inferensi (Schlag dkk. 2021).
- **Bentuk chunk**: algoritma training linear attention yang memproses potongan (mis. 64 token) secara paralel dan meneruskan state antar-potongan.

## 15. Catatan ketidakpastian & koreksi

**Koreksi dan catatan terhadap spesifikasi.**
1. *Kapasitas.* Pernyataan "state \(d\times d\) menyimpan paling banyak sekitar d pasangan key ortogonal tanpa interferensi" benar, tetapi jangan dibaca "N ≤ d berarti aman": untuk key acak (tidak ortogonal) interferensi muncul sejak N = 2, dan delta rule dengan β = 1 pada key acak bahkan kalah dari linear attention biasa pada metrik "dikenali" (N = 32: 0,44 vs 0,69). Lab memakai mode key ortogonal untuk menunjukkan batas d secara bersih.
2. *Label `code/introspeksi_arsitektur.py`.* Spesifikasi menulis `[introspeksi]`; forward model mini acak < 10 detik dan tidak melatih apa pun, jadi skrip bisa dijalankan penuh. Label yang diusulkan: `[introspeksi]` untuk bagian config resmi, `[dijalankan]` untuk forward model mini.
3. *`lab-indexer` "parameter contoh diambil dari konfigurasi nyata".* Pada T yang layak dihitung di browser (≤ 4.096), anggaran nyata 2.048 kunci = 50% konteks, jadi tidak jarang. Spesifikasi lab §7.2 menampilkan preset nyata sekaligus rasio kB/T dan default B 64, k 4 (6,25%).
4. *Miskonsepsi "27% biaya".* Kutipan vendor adalah "27% of single-token inference FLOPs" (bukan biaya), diukur dalam "equivalent FP8 FLOPs" pada konteks 1M. Halaman wajib memakai kutipan persis.
5. *Kartu fungsi.* `inspect.signature(AutoModelForCausalLM.from_config)` mencetak `(**kwargs)`; signature fungsi aslinya `(cls, config, **kwargs)`. Kartu harus menyebut keduanya agar pembaca tidak bingung.
6. *Batas cakupan.* Mamba/SSM hanya disebut sebagai kerabat (M21); Nemotron-H masuk `lab-peta-layer` sebagai contoh pola, tanpa penjelasan SSM.
7. *Koreksi orchestrator (25 Des 2026), §2.2 "tanpa indexer 488×".* Angka 488× adalah rasio per query di posisi \(t = 10^6\) (\(T/kB\)), bukan rata-rata prefill. Bila dirata-rata atas seluruh posisi prefill 1M, rasio tanpa indexer adalah \(\sum t / \sum \min(t, 2048)\) = 244× (2²⁰: 256×). Pasangan yang sebanding: per query 488× → 30,0× dengan indexer; rata-rata prefill 244× → 28,3× (2²⁰: 28,4×). Storyboard video §8 adegan 6 ("488× → 28×") dikoreksi begitu di `v-attention-jarang`.

**Koreksi kecil terhadap pramuka.** S2 §1 menyebut CSA "top-k blok"; yang dipilih adalah entri terkompresi (masing-masing meringkas 4 token, dengan jendela tumpang-tindih). Rincian mekanisme CSA/HCA di S2 bertanda R (blog HF); kini sudah dicek ke paper dan kode. Angka S2 untuk MiniMax-M3 (blok 128, top-16, 57/60 layer), Kimi K3 (69/93), Qwen4 (anggaran 2.048), DeepSeek-V4 (`compress_ratios`, `index_topk`), dan GLM-5.4 (21 full + 57 shared) cocok dengan config.

**Belum terverifikasi atau sengaja tidak dimasukkan.**
- Arti `sparse_disable_index_value` dan `sparse_init_block` di config MiniMax-M3; paper MSA menulis Index Branch memakai "a single lightweight head", sedangkan config punya `sparse_num_index_heads` 4 (= jumlah KV head). Tafsiran kami: satu head indexer per grup GQA (sesuai kode HF yang memilih blok per head indexer lalu mengulang ke query head).
- Semantik loop GLM-5.4 (`loop_prelude_layers` 26, `loop_layers` 28, `loop_cycles` 2, `loop_coda_layers` 24, `loop_swa_window` 128) dan dampaknya pada cache; `glm_loop` belum ada di transformers 5.27.1 (config meminta 5.28.0).
- Step-5-Preview: 95 entri `layer_types` untuk 92 layer, dan arti `sparse_config` (`csa_block_compress`, `region_block_size` 8, `sparse_indexer_softmax_variant` "ssmax").
- Format cache asli: presisi key indexer DSA/CSA (kami asumsikan 1 byte per dimensi) dan format FP8 cache V3.2 di FlashMLA lama (README kini hanya untuk V4.1; format lama di commit terdahulu tidak dibuka). Karena itu rasio cache V4/V3.2 ditulis sebagai rentang (0,07–0,12).
- Model biaya §2.7 mengabaikan proyeksi Q/K/V/O, softmax, seleksi top-k, MTP, dan bobot presisi FP8/FP4; layer MLA Kimi Linear (NoPE) diasumsikan tetap menyimpan 512 + 64 elemen per token.
- Klaim throughput Qwen3.5 (8,6×/19,0× vs Qwen3-Max pada 32K/256K; 3,5×/7,2× vs Qwen3-235B-A22B) hanya muncul di ringkasan pencarian dan halaman pihak ketiga; tidak ditemukan di teks blog Alibaba Cloud maupun model card. Tidak dimasukkan ke lab.
- Angka The Batch untuk Qwen3-Next (3× pada input 4.000, 10× pada 128.000 dibanding Qwen3-32B): asal pengukuran tidak dijelaskan; diperlakukan sebagai sekunder.
- Parameter aktif MiniMax-M3 (pramuka: ±23B dari ±428B menurut model card): model card gagal dibuka hari ini, jadi total FLOPs preset M3 dikosongkan.
- Paper NeurIPS 2026 "Multi-layer Indexer" (indexer mendominasi waktu decode pada konteks panjang) dan halaman NVIDIA "Sparse Attention Still Has a Dense Problem" hanya terlihat di hasil pencarian; tidak dibuka.
- Kritik The Kaitchup ("baseline full attention Kimi Linear lemah") hanya dari ringkasan pencarian; tidak dikutip di halaman.
- Halaman dokumentasi `huggingface.co/docs/transformers` dan blog HF MiniMax gagal di-fetch dari mesin ini; dipakai docstring paket terpasang dan salinan blog di minimax.io / platform.minimax.io.
- Isi video tidak ditonton (transkrip tidak tersedia); kecocokan dari chapter dan deskripsi.
- Koreksi verifikator (24 Des 2026), presisi key indexer: paper DeepSeek-V4 menulis jalur QK indexer CSA "cached, loaded, and multiplied entirely in FP4" (MXFP4). Untuk V4, 0,5 byte per dimensi lebih tepat daripada asumsi 1 byte: cache V4-Pro 1M ±4,83 GiB (rasio ke V3.2 bf16 ±0,063), bukan 5,30. Presisi key indexer DSA V3.2 tetap asumsi (paper hanya menulis indexer "can be implemented in FP8").
- Tidak bisa dicek ulang oleh verifikator (model card Qwen4-35B-A3B gagal di-fetch 24 Des 2026): nama engine "TokenSpeed" dan kutipan "a hybrid of linear attention and sparse attention". Jangan tampilkan nama engine itu tanpa cek ulang. Kalimat model card Qwen3-Next "The efficiency or throughput improvement depends highly on the implementation" juga tidak muncul di potongan README yang dibaca verifikator.
- Kutipan sidecar `klaim_vendor` DeepSeek-V3.2-Exp dipangkas menjadi "API prices cut by 50%+!": kalimat "Benchmarks show V3.2-Exp performs on par with V3.1-Terminus" tidak ditemukan di teks halaman news250929 (klaim paritas tetap bersumber dari paper V3.2 §2.2 "Parity Evaluation").
- README FlashMLA menyebut DeepSeek-V4.1 (kernel attention dirilis 10 Sep 2026; Q-norm "only used in V4, not V4.1"). Arsitektur V4.1 tidak diriset di catatan ini dan tidak ada di garis waktu §6/G6.

### Log verifikasi (24 December 2026)

Verifikator independen. Lint awal ok (0 error). 43 klaim atau kelompok klaim dicek terhadap sumber primer (arXiv API/HTML, config.json dan API Hugging Face, README GitHub, halaman vendor), introspeksi paket terpasang, dan hitungan ulang Python. Vektor uji `lab-indexer` dan tabel kapasitas diimplementasi ulang dari teks §7.2–§7.3 (bukan dari skrip riset) dan cocok sampai digit terakhir.

| # | Klaim | Verdict | Sumber | Perubahan |
|---|---|---|---|---|
| 1 | transformers 5.27.1, torch 2.16.0+cpu, numpy 2.5.5, Python 3.12 | benar | introspeksi venv | — |
| 2 | `AutoConfig.for_model(model_type: str, *args, **kwargs) -> PreTrainedConfig`; isi sumber; 849 kunci registri | benar | `inspect.signature`, `inspect.getsource` | — |
| 3 | `AutoModelForCausalLM.from_config`: terlihat `(**kwargs)`, asli `(cls, config, **kwargs)`; docstring | benar | `inspect` | — |
| 4 | `glm_loop`, `kimi_k3`, `step5`, `minimax_m1` tidak terdaftar; `qwen3_5_text`, `qwen4_moe_text`, `minimax_m3_vl_text`, `mistral_large4_text`, `deepseek_v4` terdaftar | benar | `CONFIG_MAPPING_NAMES` | — |
| 5 | daftar parameter `torch_recurrent_gated_delta_rule(query, key, value, g, beta, …)` | sebagian: `inspect.signature` (juga setelah `inspect.unwrap`) hanya memberi `(*args, **kwargs)` | `inspect` | catatan di §4.4 |
| 6 | DeepSeek-V3.2: arXiv 2512.02556, 2 Des 2025, judul | benar | arXiv API | — |
| 7 | DSA: kutipan ReLU dan FP8; warm-up 1.000 × 16 × 128K = 2,1B token (lr 10⁻³); sparse 15.000 × 480 × 128K = 943,7B token (lr 7,3·10⁻⁶); 2.048 token per query | benar | arXiv HTML 2512.02556 §2.1 | — |
| 8 | kutipan "Although the lightning indexer … compared with MLA." | terpotong: kalimat asli berakhir "… compared with MLA in DeepSeek-V3.1-Terminus." | arXiv HTML 2512.02556 | kutipan di §2.2 dilengkapi |
| 9 | biaya DSA diestimasi dari layanan H800, 2 USD per GPU-jam | benar | arXiv HTML 2512.02556 | — |
| 10 | DeepSeek-V4: arXiv 2606.19348 (tanggal publikasi 26 Apr 2026), 1,6T/49B dan 284B/13B, kutipan 27% FLOPs dan 10% KV | benar | arXiv API + HTML | — |
| 11 | V4-Flash 10% FLOPs dan 7% KV; FLOPs dalam "equivalent FP8 FLOPs" | benar | arXiv HTML 2606.19348 | — |
| 12 | susunan V4: Flash 2 jendela, top-512, 64 head; Pro 2 HCA, top-1.024, 128 head; m 4, m′ 128, indexer 64 × 128, c 512 | benar | arXiv HTML + config.json | — |
| 13 | entri KV BF16 (RoPE) + FP8; recall 99,7% setelah skor indexer FP32 → BF16; kutipan kausalitas CSA/HCA | benar | arXiv HTML 2606.19348 | — |
| 14 | asumsi key indexer CSA 1 byte per dimensi | bertentangan dengan paper: QK indexer CSA di-cache dalam FP4 | arXiv HTML 2606.19348 | catatan di §2.7 dan §15; vektor uji tidak diubah |
| 15 | config V4-Pro/Flash: 61/43 layer; `compress_ratios` L + 1 entri (terakhir 0); 30 C + 31 H dan 2 W + 21 C + 20 H; `o_groups` 16/8; dibuat 2026-04-22; MIT | benar | HF API + config.json | — |
| 16 | MSA: arXiv 2606.13392, Lai dkk., 11 Jun 2026; 109B; 28,4×; 14,2× / 7,6× di H800; "on par with GQA"; kutipan kegunaan konteks panjang | benar | arXiv API + HTML | — |
| 17 | MSA: 3T token dari nol; "near-lossless conversion from pretrained GQA checkpoints"; "single lightweight head"; KL dengan stopgrad; blok lokal selalu dipilih | benar | arXiv HTML 2606.13392 | — |
| 18 | config MiniMax-M3: 60 layer, 64 Q / 4 KV × 128, blok 128, top-16, 4 head indexer × 128, blok lokal 1, 3 + 57; dibuat 2026-06-02 | benar | HF API + config.json | — |
| 19 | Kimi Linear: "fair comparisons", KV −75%, MMLU-Pro 51,0, RULER 84,3, 3,98×, TPOT 1,84 vs 11,48 ms, 1,4T token, kutipan "primary bottleneck" | benar | arXiv API + HTML 2510.26692 | — |
| 20 | kutipan sidecar Kimi Linear "up to 6x decoding throughput" | kata keliru: abstrak menulis "up to 6 times decoding throughput" | arXiv API | sidecar diperbaiki |
| 21 | kutipan ablasi rasio Kimi Linear (3:1, 7:1, 1:1, 0:1) | sebagian: baris 7:1 ada di tabel; kalimat persis tidak dicek ulang | arXiv HTML 2510.26692 | — |
| 22 | config Kimi-Linear-48B-A3B: 27 layer, `full_attn_layers` [4, 8, …, 24, 27] berbasis 1, 20 KDA, 32 head × 128, MIT, 2025-10-30 | benar | HF API + config.json | — |
| 23 | Kimi K3: arXiv 2607.24653 (v1 27 Jul 2026), 2,8T, kutipan "million-token agentic RL …"; config 93 layer, 69 KDA + 24 penuh (92 dan 93 berurutan), 96 head, dibuat 2026-06-13 | benar | arXiv API + HF | — |
| 24 | Qwen3.8-Next: arXiv 2608.30320, Qiu dkk., 31 Agu 2026; kutipan QSA saat continued pretraining | benar | arXiv API | — |
| 25 | GLM-5 (arXiv 2602.15763) "adopts DSA" | benar | arXiv API | — |
| 26 | survei 2609.39661 (Tan dkk., 30 Sep 2026, lensa lima dimensi); 2607.07953 (Cerruti dkk., 350M/15B token, KDA + Muon loss terendah) | benar | arXiv API | — |
| 27 | studi 2507.06457: Wang, Zhu, Abreu dkk.; 72 model (340M/20B dan 1,3B/100B); kutipan recall dan rasio 3:1–6:1; v2 24 Jun 2026 | benar | arXiv API | — |
| 28 | config Qwen4-35B-A3B: 2026-12-03, apache-2.0, 40 layer, 16 Q / 2 KV × 256, GDN 16/32, `indexer_budget` 2048, rasio 4, `indexer_kv_heads` 1, konteks 1.048.576 | benar; tetapi `layer_types` mentah berisi 10 `full_attention`, bukan `indexed_attention` | HF config.json | klarifikasi di §3.1 dan §7.4 |
| 29 | config Qwen3.5-397B, Qwen3-Next, Gemma 4 31B, Mistral Large 4, GLM-5.4 (`transformers_version` 5.28.0), Nemotron Cascade-3, MiniMax-M1/M2: tanggal repo, lisensi, jumlah layer, pola | benar | HF API + config.json | — (gpt-oss-20b: fetch gagal, tidak dicek ulang) |
| 30 | lima kutipan blog MiniMax tentang M2 | benar (tanggal blog tidak dicek ulang) | minimax.io/news | — |
| 31 | FlashMLA: 640 / 410 TFlops (rilis 29 Sep 2025); perubahan 30 Sep 2026 (Hopper, V3/V3.2/V4.0, format cache FP8/FP4) | benar | README GitHub FlashMLA | — |
| 32 | DeepSeek-V3.2-Exp "API prices cut by 50%+" | benar; kalimat kedua kutipan sidecar tidak ditemukan di halaman | api-docs.deepseek.com/news/news250929 | kutipan sidecar dipangkas |
| 33 | Qwen3-Next: "10% of the total training cost … 10 times inference throughput for context over 32K tokens" | benar | README HF | — |
| 34 | engine "TokenSpeed" dan kutipan model card Qwen4-35B-A3B | tidak bisa dicek ulang (fetch gagal) | — | ditandai di §5 dan §15 |
| 35 | 9 ID video §12 | benar: ok, playable, embeddable; judul, kanal, durasi, tanggal cocok | `tools/yt-verify.mjs` | — |
| 36 | lini model tertutup "GPT-6.x" | konsisten dengan FACTS-RISET | `_swarm/FACTS-RISET.md` | — |
| 37 | tabel §2.1; 488×; 30,0×; 28,3×; ±94%; DSA 13,4× / 22,2× | benar (28,3× untuk T = 10⁶; 28,4× untuk T = 2²⁰) | Python | catatan kecil di §2.2 |
| 38 | vektor uji `lab-indexer` (6 baris, cek generator, `o_full`/`o_sparse`, bobot jarum) | benar, identik | Python + `project/llm_mini/rng.py` | — |
| 39 | tabel kapasitas (N 4, 16, 20, 64) dan empat normal pertama `Rng(18)` | benar, identik | Python | — |
| 40 | vektor `lab-pola-sparsity-3d` (3 baris + readout decode) dan contoh delta rule §2.4 | benar | dihitung ulang dengan rumus tertutup | — |
| 41 | vektor uji §7.5: cache deepseek_v4_pro 1M = 5,2974; qwen35_397b 1M = 30,1791 | salah: sidecar dan rumus memberi 5,2967 dan 30,1789 | Python + sidecar `biaya_skema` | diperbaiki |
| 42 | §2.7 cache Qwen4-35B-A3B 1M = 20,69 | pembulatan ganda (nilai 20,68497) | sidecar `biaya_skema` | menjadi 20,68 |
| 43 | §11 harapan cache Qwen4 pada T = 262.144 = 5,17 GiB | salah: rumus latihan memberi 5,21 (5,216 dengan state konvolusi) | Python | diperbaiki |
| 44 | klaim V4 KV cache "approximately 2%" dari baseline GQA8 d128 bf16 (dan cek 2,17%) | tidak dicek ulang: kalimat tidak muncul di potongan HTML yang dibaca verifikator (angka 2,17% sendiri konsisten dengan rumus §2.7) | arXiv HTML 2606.19348 (potongan) | — |

Catatan panjang: catatan ini ±19.400 kata, di atas target brief (7.000–12.000). Builder sebaiknya memadatkan prosa, bukan memotong vektor uji atau kutipan bersumber.

### Fakta lintas modul
- DSA (DeepSeek-V3.2): \(I_{t,s}=\sum_j w^I_{t,j}\mathrm{ReLU}(q^I_{t,j}\cdot k^I_s)\), indexer 64 head × 128, top-2.048 token di atas MLA; warm-up indexer 1.000 langkah × 16 × 128K = 2,1 miliar token (lr 1e-3, KL), sparse 15.000 langkah × 480 × 128K = 943,7 miliar token (lr 7,3e-6); inti \(O(L^2)\to O(Lk)\), indexer tetap \(O(L^2)\) — arXiv 2512.02556 + config.json, 2026-12-24
- DeepSeek-V4: CSA rasio 4 (tumpang-tindih) + lightning indexer 64 × 128, top-k 512 (Flash) / 1.024 (Pro); HCA rasio 128 padat; jendela 128; Flash 2 layer jendela + 21 CSA + 20 HCA, Pro 2 HCA + 30 CSA + 29 HCA lain (total 31 HCA); entri KV 64 dim bf16 + 448 dim FP8; `compress_ratios` berisi L + 1 entri (terakhir = MTP) — arXiv 2606.19348 + config.json, 2026-12-24
- DeepSeek-V4 klaim: pada konteks 1M, Pro butuh 27% FLOPs inferensi satu token dan 10% KV cache vs V3.2; Flash 10% dan 7%; KV ≈ 2% dari baseline GQA8 d128 bf16 — arXiv 2606.19348, 2026-12-24
- MSA (MiniMax-M3): blok 128, top-16 blok per grup GQA, 4 head indexer × 128, 1 blok lokal selalu dipilih, di 57 dari 60 layer; klaim 28,4× komputasi attention per token pada 1M, 14,2× prefill dan 7,6× decode di H800 (model 109B, 3T token) — arXiv 2606.13392 + config.json, 2026-12-24
- Kimi Linear: KDA \(S_t=(I-\beta_tk_tk_t^\top)\mathrm{Diag}(\alpha_t)S_{t-1}+\beta_tk_tv_t^\top\); 3:1 KDA : MLA tanpa RoPE; klaim KV −75% dan throughput decode sampai 6× pada 1M (TPOT 1,84 vs 11,48 ms); ablasi 3:1 terbaik, 7:1 validasi lebih buruk — arXiv 2510.26692, 2026-12-24
- Gated DeltaNet (Yang, Kautz & Hatamizadeh; arXiv 2412.06464, ICLR 2025): \(S_t=S_{t-1}(\alpha_t(I-\beta_tk_tk_t^\top))+\beta_tv_tk_t^\top\), \(S\in\mathbb{R}^{d_v\times d_k}\), \(o_t=S_tq_t\) — arXiv HTML, 2026-12-24
- Pola layer config: Qwen3-Next 36 GDN + 12 penuh; Qwen3.5-397B 45 + 15; Qwen4-35B-A3B 30 GDN + 10 QSA (indexer 4 × 128, rasio 4, anggaran 2.048); Kimi-Linear-48B 20 KDA + 7 MLA (indeks berbasis 1); Kimi K3 69 + 24; MiniMax-M1 70 lightning + 10 softmax; M2 62 penuh; M3 3 penuh + 57 MSA; Mistral Large 4 72 indexed (indexer full 44 / shared 28); GLM-5.4 78 indexed (21 / 57) — huggingface.co config.json, 2026-12-24
- transformers 5.27.1 menormalkan `compress_ratios` DeepSeek-V4 menjadi `layer_types` (`sliding_attention`, `compressed_sparse_attention`, `heavily_compressed_attention`) + `compress_rates`; MiniMax-M3 dan Qwen4 menjadi `indexed_attention`; `glm_loop` (GLM-5.4), `kimi_k3`, `step5`, `minimax_m1` tidak terdaftar — introspeksi [mesin], 2026-12-24
- transformers 5.27.1: `AutoConfig.for_model(model_type: str, *args, **kwargs) -> PreTrainedConfig`; `AutoModelForCausalLM.from_config` = `_BaseAutoModelClass.from_config(cls, config, **kwargs)` (signature terlihat `(**kwargs)`), kwargs `_from_config`: `attn_implementation`, `dtype`, `torch_dtype`, `experts_implementation` — introspeksi [mesin], 2026-12-24
- Gated delta rule rekuren = bentuk paralel (galat 7,8e-16 float64, 3,0e-7 float32) dan = `torch_recurrent_gated_delta_rule` / `torch_chunk_gated_delta_rule` transformers 5.27.1 (≤ 7,5e-8; fungsi HF menskala q dengan \(d_k^{-1/2}\) dan menyimpan state (B, H, \(d_k\), \(d_v\))) — dijalankan [mesin], 2026-12-24
- Parameter per layer (meta device): Qwen3.5-397B GatedDeltaNet 118.014.208, gated attention 104.858.112; DeepSeek-V4-Pro layer CSA 331.292.416, HCA 307.300.992; indexer DSA V3.2 13.959.424; indexer MSA M3 3.932.416; KDA Kimi Linear 39.514.272 — transformers 5.27.1 [mesin], 2026-12-24
- MiniMax (29 Okt 2025): hibrida lightning yang setara di benchmark kecil menunjukkan "clear deficits in complex, multi-hop reasoning tasks" pada skala besar; infrastruktur linear/sparse kurang matang; linear attention "far more sensitive to numerical precision"; konversi ke hibrida SWA lewat continued pretraining gagal — minimax.io/news, 2026-12-24
- Studi 72 model hibrida linear (340M/20B token dan 1,3B/100B token, 6 varian × 5 rasio): LM stabil antar-rasio, recall naik tajam di bawah 3:1; rekomendasi GatedDeltaNet atau HGRN-2 dengan rasio 3:1–6:1 — arXiv 2507.06457 (abstrak v2), 2026-12-24
- Qwen3-Next-80B-A3B model card: "10% of the total training cost and with 10 times inference throughput for context over 32K tokens" vs Qwen3-32B; DeepSeek-V3.2-Exp: "API prices cut by 50%+" (29 Sep 2025) — huggingface.co, api-docs.deepseek.com, 2026-12-24
- Model biaya R18 (hanya mixer + 2N aktif): V4-Pro / V3.2 FLOPs per token 0,96 (4K), 0,55 (128K), 0,26 (1M); cache 1M: V4-Pro 5,3 GiB, V3.2 76,3 GiB, MiniMax-M3 134,3 GiB, Qwen3.5-397B 30,2 GiB, Qwen4-35B 20,7 GiB (bf16, state fp32) — hitungan, 2026-12-24
- MSA 28,4× konsisten dengan indexer \(O(T^2)\): dengan dimensi MiniMax-M3, rata-rata prefill 1M = 28,3× (tanpa indexer 488×) — hitungan, 2026-12-24
- Video M18 lolos yt-verify: hAooAOFRsYc, RSSVWpBak6s, RTJKXK5L8gw, 90JZy6ydEW8, 9s79zX71gu0, 4Djv3cWi5qE (cadangan HEFM4NXsWpQ, Id4iCsRYvlk, OIZPhp33NMQ) — tools/yt-verify.mjs, 2026-12-24
