# R19 — Mixture of Experts
> Riset swarm • Tanggal: 2026-12-24 • Modul: m19-mixture-of-experts • Status: final

## 0. Ringkasan untuk builder

1. **Satu kalimat inti.** Layer MoE mengganti FFN di blok Transformer dengan E sub-jaringan (expert) dan sebuah router linear yang memilih k expert per token; keluaran = jumlah berbobot keluaran k expert itu. Formula Mixtral yang dicek: \(y=\sum_i \mathrm{Softmax}(\mathrm{Top2}(x W_g))_i \cdot \mathrm{SwiGLU}_i(x)\) (arXiv 2401.04088).
2. **Aha moment 1 — parameter vs komputasi berpisah.** Mixtral 8x7B: 46.702.792.704 parameter tersimpan, tetapi hanya 12,88 miliar dipakai per token (paper: "47B … 13B active"). Kimi K3: 2,8T total, 104B aktif (kartu model + paper 2607.24653). Memori mengikuti total, compute mengikuti aktif.
3. **Aha moment 2 — hampir semua parameter flagship adalah expert routed.** Metadata HF memisahkan dtype: pada Kimi K3, jumlah parameter ber-dtype `U8` (MXFP4) = 2.722.740.830.208 = persis 92 layer × 896 expert × 3·3584·3072. Artinya 97,9% parameter K3 adalah expert routed. Pola sama pada DeepSeek-V4-Pro (`I8` = 62 × 384 × 3·7168·3072, 98,4%) dan gpt-oss-120b (`U8` = 36 × 128 × 3·2880·2880).
4. **Hitungan wajib sudah cocok persis** dengan `safetensors.total` untuk 13 model (Mixtral 8x7B/8x22B, DeepSeekMoE 16B, Qwen1.5-MoE, DeepSeek-V2/V2-Lite/V3+MTP, OLMoE, Qwen3-30B-A3B/235B-A22B, gpt-oss-20b/120b, Granite 3.1 1B-A400M). Skrip `code/hitung_aktif.py` dirancang di §4.2 dan §11.
5. **Konvensi "aktif" berbeda antar vendor.** Qwen3 (3,3B), Mixtral (13B), OLMoE (1,3B) cocok dengan hitungan *termasuk* embedding; gpt-oss (5,13B dan 3,61B) cocok persis dengan hitungan *tanpa* embedding input tetapi dengan unembedding; Mistral Large 4 menyebut keduanya (49B tanpa, 52B dengan embedding+output). Ajarkan pembaca membaca catatan kaki, bukan hanya angka.
6. **Porsi aktif turun tajam (lab tren).** Porsi expert aktif k/E: Mixtral 25% (Des 2023) → DeepSeek-V3 3,1% → Kimi K2 2,1% → Qwen3.5/3.8 2,0% → Kimi K3 1,8% → DeepSeek-V4-Pro 1,6% (Apr 2026). Porsi parameter aktif resmi: 27,6% → 3–5% pada flagship 2026.
7. **Expert collapse nyata, bukan teori.** Model publik `HuggingFaceTB/nanowhale-100m` (Apache-2.0) dilatih tanpa penyeimbang: semua bias router di 8 layer bernilai 0 dan kodenya tidak punya auxiliary loss. Hasil inferensi kami (419 token): di layer 2 expert #2 **tidak pernah** terpilih dan expert #1 terpilih oleh hampir setiap token (99,5%); di layer 7 dua expert menerima 1,3% dan 5,8% pilihan. Ini contoh collapse sungguhan untuk lab dan prosa.
8. **Dua keluarga obat.** (a) Auxiliary loss Switch \(\alpha N\sum_i f_iP_i\) dengan α = 10⁻² (paper Switch); (b) bias dinamis tanpa loss: \(b_i \leftarrow b_i + u\,\mathrm{sign}(\bar c - c_i)\), u = 0,001 (Wang dkk. 2024), dipakai DeepSeek-V3 (γ = 0,001 untuk 14,3T token pertama, plus loss per sekuens α = 0,0001). Generasi 2026: Kimi K3 memakai **Quantile Balancing** (bias dihitung dari kuantil skor).
9. **Bias hanya memilih, tidak membobot.** Di DeepSeek-V3, V4, Kimi, MiniMax-M3, bias ditambahkan ke skor untuk Top-k, tetapi bobot gating dihitung dari skor asli. Kode `transformers` 5.27.1 menegaskan ini (`scores.gather(1, topk_indices)` setelah memilih dengan `scores + e_score_correction_bias`).
10. **Skor router bergeser:** softmax (Mixtral, Qwen, OLMoE, Gemma 4) → sigmoid (DeepSeek-V3, Kimi K2/K3, GLM-5.4, MiniMax-M3) → `sqrtsoftplus` (DeepSeek-V4, nanowhale). DeepSeek-V4 menambah 3 layer awal dengan **hash routing** (expert dipilih dari tabel `tid2eid` berdasarkan ID token).
11. **Shared expert + expert kecil-kecil** (DeepSeekMoE, 2024): memecah N expert menjadi mN dan mengaktifkan mK, ditambah Ks expert yang selalu aktif. Contoh kombinatorik: C(16,2) = 120 kombinasi vs C(64,8) = 4.426.165.368.
12. **LatentMoE** (Elango dkk., NVIDIA, arXiv 2601.18089, Jan 2026): expert routed bekerja di dimensi laten ℓ < d. Kimi K3: d = 7168, ℓ = 3584, 896 expert, 16 aktif, 2 shared expert lebar penuh, RMSNorm sebelum proyeksi naik (paper K3 Eq. 11).
13. **Lab paling bernilai:** `lab-kalkulator-moe` (angka harus cocok persis dengan safetensors) dan `lab-load-balancing` (collapse terlihat dalam < 1 detik komputasi; resep di §7.2). `lab-router-3d` memakai data routing nanowhale nyata (artefak ±58 KB).
14. **Spesialisasi: lemah tetapi nyata, bukan per topik.** Literatur: Mixtral tidak menemukan expert per domain, tetapi token sintaksis (`self`, indentasi) konsisten ke expert yang sama. Pengukuran kami pada nanowhale: NMI kategori-token × expert 0,022–0,112, semuanya di atas batas acak permutasi (p95 0,008–0,015); spesialisasi terkuat pada angka dan tanda baca.
15. **Jebakan terbesar builder:** (a) kelas native `DeepseekV4ForCausalLM` di transformers 5.27.1 tidak mereproduksi nanowhale (loss 11,62, R17); forward pass tulis-ulang kami memberi loss 2,95 — pakai resep §4.4; (b) fungsi `load_balancing_loss_func` di transformers bernilai k (bukan 1) saat seimbang; (c) nama field config berbeda antar keluarga (`num_experts` vs `num_local_experts` vs `n_routed_experts`; K3 memakai `num_experts_per_token`, bukan `_tok`).
16. **Miskonsepsi wajib** (dibahas di §2 dan §9): "expert = dokter spesialis per topik", "1T parameter = compute 1T per token", "MoE menghemat memori", "MoE = ensemble".

## 1. Urutan pengajaran yang direkomendasikan

Peta anatomi kursus di awal halaman menyorot segmen `FFN/MoE` (konvensi R00).

| # | Anchor | Isi | Alasan urutan |
|---|---|---|---|
| 1 | `s-gagasan` | Pertanyaan pemandu ("2 triliun parameter tetapi beberapa persen per token"), *conditional computation*, sejarah 1991 → 2017 → 2020 → 2021 → Mixtral 2023; G6 garis waktu | Membuka dengan teka-teki angka nyata, lalu memberi nama gagasannya |
| 2 | `s-router` | Router linear, skor, top-k, normalisasi, jumlah berbobot; contoh angka 4 expert top-2; letak layer MoE di blok (G1, G2); varian skor | Mekanisme inti harus bisa dihitung tangan sebelum masalah-masalahnya |
| 3 | `s-load-balancing` | Expert collapse (bukti nanowhale), aux loss Switch, kapasitas & token dropping, z-loss, bias tanpa loss, Quantile Balancing (G3); `lab-load-balancing` | Masalah pertama yang muncul begitu router dilatih |
| 4 | `s-shared-expert` | Expert kecil-kecil (fine-grained) dan shared expert, kombinatorik, G4 | Jawaban desain atas redundansi dan spesialisasi |
| 5 | `s-sangat-jarang` | Tren 2024–2026: 128–896 expert, 4–16 aktif, sigmoid/sqrtsoftplus, hash routing, LatentMoE; `lab-tren-sparsity` | Membawa pembaca ke arsitektur 2026 |
| 6 | `s-total-vs-aktif` | Rumus total/aktif, konvensi vendor, membaca nama `…B-A…B`, porsi routed ±98%; `lab-kalkulator-moe` | Sesudah komponen lengkap, hitungan menyeluruh bisa cocok persis |
| 7 | `s-training-moe` | Stabilitas, all-to-all, routing terbatas per node/grup, dropless vs capacity | Dampak sistem setelah konsep matang |
| 8 | `s-serving-moe` | Memori vs compute (G5), kuantisasi per jenis modul, beban expert saat batch | Pasangan dari training |
| 9 | `s-spesialisasi` | Bukti literatur + pengukuran nanowhale; `lab-router-3d` (eksplorasi) dan `lab-spesialisasi` | Ditutup dengan sikap kritis terhadap klaim populer |

Penempatan lab: `lab-router-3d` boleh diletakkan di `s-router` sebagai pengantar visual (aliran token) lalu dirujuk kembali di `s-spesialisasi`. `lab-kalkulator-moe` di `s-total-vs-aktif`; `lab-tren-sparsity` di `s-sangat-jarang`; `lab-load-balancing` di `s-load-balancing`; `lab-spesialisasi` di `s-spesialisasi`. Tidak ada anchor tambahan; subbagian "kapasitas & token dropping" dan "z-loss" cukup sebagai h3 di dalam `s-load-balancing`.

## 2. Penjelasan konsep inti

### 2.1 Gagasan: conditional computation (`s-gagasan`)

**Intuisi.** Di model dense, setiap token melewati semua parameter. Di MoE, setiap token hanya melewati sebagian kecil yang dipilih untuknya. Kapasitas (jumlah parameter) bisa tumbuh tanpa compute per token ikut tumbuh. Istilah umumnya *conditional computation*: bagian jaringan yang dihitung bergantung pada input. Judul paper GShard memakai frasa ini ("Scaling Giant Models with Conditional Computation and Automatic Sharding", arXiv 2006.16668).

**Definisi formal (bentuk Transformer modern).** Untuk hidden state token \(x\in\mathbb R^d\), E expert \(E_1..E_E\) (masing-masing FFN), dan router \(W_r\in\mathbb R^{E\times d}\):
$$ s = \phi(W_r x),\qquad \mathcal T=\mathrm{TopK}(s + b,\,k),\qquad g_i=\frac{s_i}{\sum_{j\in\mathcal T}s_j}\ (i\in\mathcal T),\qquad y=\sum_{i\in\mathcal T} g_i\,E_i(x)\ [+\ \textstyle\sum_j E^{\text{shared}}_j(x)] $$
dengan \(\phi\) = softmax, sigmoid, atau sqrt(softplus); \(b\) bias penyeimbang (0 pada model berbasis aux loss); bagian shared opsional. Mixtral menulis versi softmax sebagai \(G(x)=\mathrm{Softmax}(\mathrm{TopK}(x W_g))\), dengan TopK memberi −∞ pada logit di luar k terbesar (dicek di paper).

**Garis waktu (G6; semua tanggal dicek di arXiv API atau DOI).**
- 1991 — Jacobs, Jordan, Nowlan & Hinton, "Adaptive Mixtures of Local Experts" (*Neural Computation* 3(1):79–87): jaringan gating membagi kasus ke expert yang bersaing. Expert di sini adalah jaringan utuh dan semua expert dievaluasi (belum jarang).
- 1994 — Jordan & Jacobs, "Hierarchical Mixtures of Experts and the EM Algorithm" (*Neural Computation* 6(2)): gating bertingkat, dilatih dengan EM.
- 2017-01-23 — Shazeer dkk., "Outrageously Large Neural Networks: The Sparsely-Gated Mixture-of-Experts Layer" (1701.06538): **noisy top-k gating** \(G(x)=\mathrm{Softmax}(\mathrm{KeepTopK}(H(x),k))\), \(H(x)_i=(xW_g)_i+\mathrm{StandardNormal}()\cdot\mathrm{Softplus}((xW_{noise})_i)\); layer MoE di antara LSTM.
- 2020-06-30 — Lepikhin dkk., GShard (2006.16668): MoE menggantikan **setiap FFN kedua** di Transformer encoder–decoder, gating top-2, kapasitas expert O(N/E), dispatch per grup lokal, auxiliary loss.
- 2021-01-11 — Fedus, Zoph & Shazeer, Switch Transformer (2101.03961): routing **top-1**, kapasitas expert = (token per batch / jumlah expert) × capacity factor, aux loss sederhana α·N·Σ fᵢPᵢ.
- 2022-02-17 — Zoph dkk., ST-MoE (2202.08906): resep stabilitas, **router z-loss** (c_z = 0,001).
- 2023-12 / 2024-01-08 — Mixtral 8x7B (repo HF dibuat 2023-12-01; paper 2401.04088): MoE open-weight populer pertama, 8 expert SwiGLU, top-2.
- 2024-01-11 — DeepSeekMoE (2401.06066): expert kecil-kecil + shared expert.
- 2024-08-28 — Wang dkk., Auxiliary-Loss-Free Load Balancing (2408.15664).
- 2024-12-27 — DeepSeek-V3 (2412.19437): 256 + 1 expert, sigmoid, bias tanpa aux loss, 671B/37B.
- 2025 — Qwen3-MoE, Llama 4, Kimi K2 (1T), GLM-4.5, gpt-oss, Qwen3-Next: MoE menjadi bentuk default model terbuka besar.
- 2026 — LatentMoE (2601.18089), Qwen3.5, Gemma 4 26B-A4B, DeepSeek-V4 (1,6T), MiniMax-M3, Kimi K3 (2,8T, 896 expert), Qwen3.8 (2,4T), Step-5, Mistral Large 4 (~1T), GLM-5.4, Qwen4, DeepSeek-V4.1, Nemotron Cascade-3.

**Miskonsepsi "MoE = ensemble".** Ensemble menjalankan beberapa model utuh dan merata-ratakan prediksi akhirnya. MoE memilih sub-jaringan **di dalam setiap layer, per token**: token "kucing" dan "2024" di kalimat yang sama bisa memakai expert berbeda, dan di layer berikutnya pilihannya berubah lagi. Expert bukan model mandiri: ia tidak punya embedding, attention, atau unembedding sendiri, dan dilatih bersama sisa jaringan. Mixtral sendiri menulis "the selected experts can be different at each timestep".

### 2.2 Router, top-k, normalisasi (`s-router`)

**Letak di blok (G1).** Blok pre-norm gaya Llama: `x → RMSNorm → attention → + → RMSNorm → [FFN atau MoE] → +`. MoE menggantikan FFN dan dihitung **per token secara independen** (Mixtral: "the MoE layer is applied independently per token and replaces the feed-forward (FFN) sub-block"). Variasi letak dari config resmi: semua layer MoE (Mixtral, Qwen3, gpt-oss); beberapa layer awal tetap dense (`first_k_dense_replace` 3 pada DeepSeek-V3 dan GLM-5.4, 1 pada Kimi K2/K3, DeepSeek-V2, Mistral Large 4; `moe_layer_freq` berisi 3 nilai 0 (layer dense) dan 57 nilai 1 pada MiniMax-M3); berselang (Llama 4 Maverick `interleave_moe_layer_step` 2, MoE hanya di 24 dari 48 layer; GShard "every other feed-forward layer").

**Contoh angka wajib: satu token, 4 expert, top-2** (dihitung `vektor_uji.py`, `[dijalankan]`). Supaya bisa dihitung tangan, d = 2 dan expert berupa matriks linear (di model nyata expert adalah SwiGLU).
- Token \(x = [1, 2]\). Router \(W_r\) baris per expert: e0 [0,5; 0,1], e1 [−0,3; 0,4], e2 [0,2; −0,1], e3 [0,0; 0,3].
- **Skor (logit)** \(z = W_r x\) = [0,5+0,2; −0,3+0,8; 0,2−0,2; 0+0,6] = **[0,7; 0,5; 0,0; 0,6]**.
- **Softmax:** \(e^{z}\) = [2,0138; 1,6487; 1,0000; 1,8221], jumlah 6,4846 → p = **[0,3105; 0,2543; 0,1542; 0,2810]**.
- **Pilih top-2:** e0 (0,3105) dan e3 (0,2810). Expert e1 dan e2 **tidak dihitung sama sekali** (di sinilah hemat compute).
- **Normalisasi bobot:** 0,3105/0,5915 = **0,525**; 0,2810/0,5915 = **0,475**.
- **Keluaran expert:** E0 = identitas → [1; 2]; E3 = [[0,0],[1,1]] → [0; 3].
- **Jumlah berbobot:** y = 0,525·[1; 2] + 0,475·[0; 3] = **[0,525; 2,475]**.
- **Kesetaraan dua resep:** Mixtral dan gpt-oss menghitung softmax hanya atas 2 logit terpilih: softmax([0,7; 0,6]) = [0,525; 0,475], sama persis dengan "softmax penuh lalu dinormalisasi ulang". Qwen1.5-MoE dan OLMoE (`norm_topk_prob` false) memakai bobot [0,3105; 0,2810] tanpa normalisasi; jumlahnya 0,59, bukan 1.
- **Versi sigmoid** (gaya DeepSeek-V3): σ(z) = [0,6682; 0,6225; 0,5000; 0,6457]; top-2 tetap {e0, e3}; bobot ternormalisasi [0,5086; 0,4914]. Sigmoid tidak memaksa skor expert saling bersaing (jumlah skor tidak harus 1).
- **Versi dengan bias penyeimbang** b = [0; 0; 0,2; 0]: skor+bias = [0,6682; 0,6225; 0,7000; 0,6457] → top-2 berubah menjadi {e2, e0}; bobot dari skor **asli**: 0,5/1,1682 = 0,4280 dan 0,6682/1,1682 = 0,5720; y = 0,428·[2; 0] + 0,572·[1; 2] = [1,428; 1,144]. Bias mengubah *siapa* yang dipilih, bukan *seberapa besar* bobotnya.

**Varian skor di config dan kode terpasang (transformers 5.27.1, `[introspeksi]`).**

| Keluarga | Kelas router | Skor | Pemilihan | Bobot |
|---|---|---|---|---|
| Mixtral | `MixtralTopKRouter` | softmax (fp32) | top-k atas prob | dinormalisasi ulang |
| Qwen2-MoE/Qwen3-MoE/Qwen3-Next/Qwen4 | `Qwen3MoeTopKRouter`, `Qwen4MoeTextTopKRouter` | softmax | top-k | dinormalisasi hanya bila `norm_topk_prob` |
| gpt-oss | `GptOssTopKRouter` (linear **dengan bias**) | logit | top-k atas logit | softmax atas k logit terpilih |
| Gemma 4 | `Gemma4TextRouter` | RMSNorm(x)·scale·d^-0,5 → proj → softmax | top-k | dinormalisasi, lalu × `per_expert_scale` |
| DeepSeek-V3, Kimi (kelas `KimiLinearTopkRouter`) | `DeepseekV3TopkRouter` | sigmoid (fp32) | top-k atas skor + `e_score_correction_bias`, dibatasi grup | skor asli, dinormalisasi, × `routed_scaling_factor` |
| DeepSeek-V4 | `DeepseekV4TopKRouter`, `DeepseekV4HashRouter` | `sqrtsoftplus` = \(\sqrt{\mathrm{softplus}(z)}\) | top-k atas skor + bias; layer hash: `tid2eid[input_ids]` | skor asli dinormalisasi × `routed_scaling_factor` |
| MiniMax-M3 | `MiniMaxM3VLTopKRouter` | sigmoid | top-k atas skor + bias | dinormalisasi |

`routed_scaling_factor` (2,5 di DeepSeek-V3; 1,5 di V4-Flash dan nanowhale; 2,827 di Kimi K2) mengalikan bobot routed setelah normalisasi, sehingga jumlah bobot routed = faktor itu, bukan 1. Tujuannya menyeimbangkan skala keluaran routed terhadap shared expert; paper yang menjelaskan nilai-nilai ini tidak dibuka (lihat §15).

**Gradien router.** Top-k tidak terdiferensialkan, tetapi bobot g terdiferensialkan terhadap skor expert terpilih, sehingga router belajar lewat g. Shazeer 2017 mencatat: bila k > 1, nilai gate top-k punya turunan tak-nol terhadap bobot gating. Konsekuensi: pada top-1 dengan normalisasi ulang, g = 1 selalu dan router tidak menerima gradien; karena itu Switch memakai \(g=p_i\) tanpa normalisasi.

### 2.3 Parameter layer MoE: total dan aktif

**Penurunan.** Satu expert SwiGLU punya tiga matriks: gate \(d\times f\), up \(d\times f\), down \(f\times d\) → \(3df\) parameter (tanpa bias). Router \(W_r\) berukuran \(E\times d\). Untuk satu layer MoE:
$$ N_{\text{layer,total}} = E\cdot 3df + n_s\cdot 3df_s + dE\ [+E\ \text{bila ada bias pemilihan}] $$
$$ N_{\text{layer,aktif}} = k\cdot 3df + n_s\cdot 3df_s + dE\ [+E] $$
Router dihitung "aktif" karena dievaluasi untuk setiap token (semua E skor dihitung, walau hanya k expert dijalankan).

**Contoh angka (dicek `[dijalankan]`).**
- Mixtral 8x7B (d = 4096, f = 14336, E = 8, k = 2): satu expert 3·4096·14336 = 176.160.768; total layer = 8 × 176.160.768 + 32.768 = **1.409.318.912**; aktif = 2 × 176.160.768 + 32.768 = **352.354.304** (25,0%).
- Qwen3-30B-A3B (d = 2048, f = 768, E = 128, k = 8): expert 4.718.592; total layer **604.241.920**; aktif **38.010.880** (6,3%).
- DeepSeek-V3 (d = 7168, f = 2048, E = 256, k = 8, 1 shared, bias 256): expert 44.040.192; total layer **11.320.164.608**; aktif **398.196.992** (3,5%).

### 2.4 Expert collapse dan obatnya (`s-load-balancing`)

**Intuisi collapse.** Router dan expert dilatih bersamaan. Expert yang kebetulan menerima lebih banyak token di awal belajar lebih cepat, sehingga keluarannya lebih baik, sehingga router makin sering memilihnya. Expert yang jarang dipilih hampir tidak menerima gradien dan tetap buruk. Lingkaran ini ("rich get richer") berakhir dengan sebagian expert mati. Akibatnya kapasitas terbuang, dan pada training terdistribusi GPU pemegang expert populer menjadi leher botol.

**Bukti nyata (pengukuran kami, `[dijalankan]`).** nanowhale-100m (4 expert routed + 1 shared, top-2, skor sqrtsoftplus, `topk_method: noaux_tc`) menyimpan `gate.bias` untuk penyeimbang, tetapi **ke-8 bias bernilai 0**. Kode `modeling_deepseek_v4.py` rev 6a3bed5 memakai bias hanya di Top-k (tidak terdiferensialkan, jadi tidak menerima gradien) dan tidak punya aturan pembaruan bias maupun aux loss. Jadi model ini praktis dilatih tanpa penyeimbang (5.000 langkah pretraining, ±2,6B token FineWeb-Edu, lalu SFT; kartu model). Beban per expert pada 419 token korpus uji kami (porsi dari 838 pilihan):

| Layer | e0 | e1 | e2 | e3 | Catatan |
|---|---|---|---|---|---|
| 0 | 0,266 | 0,297 | 0,186 | 0,251 | cukup seimbang |
| 1 | 0,379 | 0,415 | 0,110 | 0,095 | timpang |
| 2 | 0,232 | 0,498 | **0,000** | 0,271 | e2 mati; e1 dipilih 99,5% token |
| 4 | 0,259 | 0,136 | 0,161 | 0,444 | timpang |
| 7 | 0,058 | **0,013** | 0,437 | 0,492 | hampir runtuh ke 2 expert |

Model mini berbobot acak (arsitektur sama, seed 0) memberi beban 0,15–0,35 per expert di semua layer: ketimpangan di atas adalah hasil training, bukan bawaan arsitektur.

**Obat 1 — auxiliary loss gaya Switch (penurunan).** Untuk N expert dan batch berisi T token (paper Switch, Eq. 4–6, dicek):
$$ \mathcal L_{\text{aux}} = \alpha\cdot N\cdot \sum_{i=1}^{N} f_i\,P_i,\qquad f_i=\frac1T\sum_{x\in\mathcal B}\mathbb 1\{\arg\max p(x)=i\},\qquad P_i=\frac1T\sum_{x\in\mathcal B}p_i(x) $$
- \(f_i\) = porsi token yang benar-benar dikirim ke expert i (tidak terdiferensialkan); \(P_i\) = rata-rata probabilitas router untuk expert i (terdiferensialkan). Gradien hanya lewat P.
- Mengapa dikali N: saat seragam \(f_i=P_i=1/N\), \(\sum_i f_iP_i = N\cdot\frac1{N^2}=\frac1N\), sehingga \(N\sum f_iP_i = 1\) berapa pun jumlah expert (kutipan paper: "to keep the loss constant as the number of experts varies").
- Mengapa produk f·P menghukum ketimpangan: gradien terhadap \(P_i\) sebanding dengan \(f_i\); expert yang kelebihan token mendapat dorongan terbesar untuk menurunkan probabilitasnya.
- Switch memakai α = 10⁻² setelah menyapu 10⁻¹ sampai 10⁻⁵.

**Vektor angka (α = 1, N = 4, top-1, 4 token; `[dijalankan]`):**

| Kasus | f | P | \(N\sum f_iP_i\) |
|---|---|---|---|
| seimbang (tiap token condong ke expert berbeda, p = 0,7) | [0,25; 0,25; 0,25; 0,25] | [0,25; 0,25; 0,25; 0,25] | **1,0** |
| setengah (2 expert dipakai) | [0,5; 0,5; 0; 0] | [0,45; 0,45; 0,05; 0,05] | **1,8** |
| runtuh (semua token ke e0, p = [0,7; 0,1; 0,1; 0,1]) | [1; 0; 0; 0] | [0,7; 0,1; 0,1; 0,1] | **2,8** |

Catatan halus: bila P seragam persis, nilainya 1 untuk f apa pun (karena \(N\sum f_i/N = \sum f_i = 1\)); loss bekerja karena P dan f bergerak bersama.

**Top-k dan versi Hugging Face.** Untuk k > 1, normalisasi f bervariasi antar kode. Fungsi `load_balancing_loss_func` di transformers 5.27.1 (dicek dari kode) menghitung f sebagai jumlah penugasan top-k dibagi jumlah token (sehingga Σf = k), lalu `overall_loss * num_experts`. Akibatnya nilai seimbang = **k** (2,0 untuk top-2), runtuh top-2 = 3,2, "setengah" = 3,6. Bila f dibagi T·k (Σf = 1), nilai seimbang kembali 1 dan runtuh top-2 = 1,6. Builder harus menyebut konvensi yang dipakai lab. Model mini acak di introspeksi kami (E = 4, top-2) memberi `aux_loss` 2,00–2,08, sesuai nilai seimbang k = 2.

**Kapasitas expert dan token dropping.** Pada implementasi berbentuk statis (TPU/Mesh-TF), tiap expert punya slot tetap (Switch Eq. 3):
$$ \text{capacity} = \frac{\text{token per batch}}{\text{jumlah expert}}\times \text{capacity factor} $$
Token yang melebihi kapasitas expert-nya **dibuang dari layer itu** dan diteruskan lewat koneksi residual. Capacity factor > 1 memberi ruang cadangan dengan biaya compute dan memori. Switch melaporkan token terbuang biasanya < 1% dengan aux loss yang cukup kuat. Contoh: 4.096 token, 64 expert, factor 1,25 → kapasitas 80 token per expert. DeepSeek-V3 memilih "No Token-Dropping" (paper §2.1.2); kernel modern (MegaBlocks, dikutip Mixtral) menangani beban tak sama tanpa membuang token.

**Router z-loss (ST-MoE).** Menghukum logit router yang besar agar softmax float32 tetap stabil:
$$ \mathcal L_z=\frac1B\sum_{j=1}^{B}\Big(\log\sum_{i=1}^{N}e^{x_{j,i}}\Big)^2,\qquad \mathcal L=\mathcal L_{CE}+c_B\mathcal L_B+c_z\mathcal L_z,\ c_z=0{,}001 $$
(simbol B = jumlah token, N = jumlah expert, x = logit router; nilai c_z dicek di paper). Vektor uji: logit [[1,0,0,0],[0,1,0,0]] → \(\mathcal L_z\) = 3,0404; [[10,0,0,0],[0,10,0,0]] → 100,0027; [[11,1,1,1],[1,11,1,1]] → 121,003. Kasus ketiga memberi softmax yang sama persis dengan kasus kedua, tetapi z-loss lebih besar: z-loss menghukum besaran mutlak, yang tidak terlihat oleh softmax.

**Batasan per perangkat (DeepSeek-V2/V3).** DeepSeekMoE memakai expert-level dan device-level balance loss (judul subbagian §3.3 paper, dicek). Config DeepSeek-V2: `topk_method` `group_limited_greedy`, `n_group` 8, `topk_group` 3 (expert dibagi 8 grup, token hanya boleh memilih dari 3 grup). DeepSeek-V3: `n_group` 8, `topk_group` 4; paper: tiap token dikirim ke paling banyak M = 4 node (expert routed tiap layer disebar ke 64 GPU di 8 node). Kode `DeepseekV3TopkRouter` menghitung skor grup sebagai jumlah 2 skor tertinggi di grup itu, memilih `topk_group` grup, lalu memilih top-k di dalamnya.

**Obat 2 — penyeimbangan tanpa auxiliary loss (Wang dkk. 2024, 2408.15664).** Aux loss menambah gradien yang tidak berhubungan dengan tugas utama; α besar menyeimbangkan tetapi merusak perplexity. Resep loss-free (Algoritma 1, dicek):
1. Pilih expert dengan skor berbias: \(\mathcal T=\mathrm{TopK}(s_i+b_i)\); bobot gating tetap dari \(s_i\).
2. Hitung jumlah token tiap expert \(c_i\) pada batch, dan rata-ratanya \(\bar c\).
3. \(e_i=\bar c-c_i\); perbarui \(b_i\leftarrow b_i+u\cdot\mathrm{sign}(e_i)\) dengan u = 0,001 (u = 0,0001 terlalu lambat; u = 0,01 berfluktuasi).
4. Pembaruan memakai batch yang sudah lewat, sehingga tidak membocorkan token masa depan.

Ukuran keseimbangan paper: \(\mathrm{MaxVio}=\frac{\max_i \mathrm{Load}_i-\overline{\mathrm{Load}}}{\overline{\mathrm{Load}}}\). Vektor uji: beban [50; 30; 15; 5], rata-rata 25 → e = [−25; −5; 10; 20] → b baru = [−0,001; −0,001; +0,001; +0,001]; MaxVio = (50−25)/25 = 1,0. DeepSeek-V3 (§4.2, dicek): γ = 0,001 untuk 14,3T token pertama lalu 0,0 untuk 500B token sisa; ditambah loss seimbang **per sekuens** dengan α = 0,0001 ("just to avoid extreme imbalance within any single sequence").

**Global-batch vs micro-batch.** Qiu dkk. (Qwen, 2501.11873, "Demons in the Detail") mencatat kerangka training menghitung f per micro-batch yang hanya berisi sedikit sekuens, sehingga LBL hampir menjadi tingkat sekuens dan memaksa token tersebar rata *di dalam setiap sekuens*; mereka mengusulkan menghitung LBL atas global batch agar expert bebas berspesialisasi per domain.

**Quantile Balancing (Kimi K3, 2026; paper §2.3.3, dicek).** Pada 896 expert, langkah tetap γ·sign(·) sulit dijaga stabil. QB memakai skor sigmoid, memilih Top-(k+1) pada skor berbias untuk mendapat ambang potong \(\alpha_i\) tiap token, lalu menetapkan bias tiap expert sebagai negatif kuantil-(1−k/n) dari margin \(s_{i,j}-\alpha_i\) sehingga tepat q = mk/n token melewati ambang; bias dirata-nolkan, dan berlaku mulai langkah berikutnya. Untuk modul ini cukup intuisi: bias tidak lagi digeser sedikit demi sedikit, tetapi dihitung langsung dari distribusi skor agar beban target tercapai.

### 2.5 Expert kecil-kecil dan shared expert (`s-shared-expert`)

**Masalah yang diatasi (DeepSeekMoE, dicek di abstrak/bagian 3).** Dengan sedikit expert besar, satu expert terpaksa menampung pengetahuan yang beragam (*knowledge hybridity*), dan pengetahuan umum diduplikasi di banyak expert (*knowledge redundancy*). Dua strategi: (1) memecah expert menjadi mN yang lebih kecil dan mengaktifkan mK (compute tetap); (2) mengisolasi Ks expert sebagai **shared expert** yang selalu aktif untuk pengetahuan umum.

**Kombinatorik (hitungan sendiri, ilustrasi gagasan fine-grained).** 16 expert top-2 → C(16,2) = 120 kombinasi. Pecah tiap expert jadi 4 (64 expert top-8, parameter dan compute sama) → C(64,8) = 4.426.165.368 kombinasi. Kimi K3 (896 pilih 16) → C(896,16) ≈ 7,2 × 10³³.

**Bentuk di config.**
- DeepSeek/Kimi/GLM/Mistral Large 4/Nemotron: `n_shared_experts` (atau `num_shared_experts` pada K3) dengan ukuran = `moe_intermediate_size` × jumlah shared.
- Qwen (1.5-MoE, Next, 3.5, 3.8, 4): `shared_expert_intermediate_size`, ditambah gerbang sigmoid skalar per token (`shared_expert_gate`, d → 1 parameter; terbukti dari hitungan Qwen1.5-MoE yang cocok persis bila +d per layer).
- Step-5: `share_expert_dim` 1536.
- Llama 4: satu shared expert berukuran sama dengan expert routed. Dengan asumsi ini hitungan Scout dan Maverick menyisakan selisih yang sama persis, 871.932.416 parameter, konsisten dengan encoder vision bersama yang tidak dihitung skrip (tafsir, belum dicek per tensor).

**Tren kembalinya shared expert.** Qwen3-30B-A3B dan Qwen3-235B-A22B tanpa shared expert (config); Qwen3-Next, Qwen3.5, Qwen3.8, Qwen4 punya 1 (config `shared_expert_intermediate_size`; kartu Qwen3.8 "10 Routed + 1 Shared", kartu Qwen4 "8 Routed + 1 Shared"). Kimi K3 memakai 2 shared expert lebar penuh.

**Gemma 4 26B-A4B** memakai `num_experts` 128, `top_k_experts` 8, `moe_intermediate_size` 704, dan juga `intermediate_size` 2112 dengan `enable_moe_block` true. Kelas `Gemma4TextMLP` dan `Gemma4TextExperts` sama-sama ada. Tafsir "cabang MLP padat paralel" kini terkonfirmasi dari kode `Gemma4TextDecoderLayer.forward` (transformers 5.27.1, `[introspeksi]`, dicek saat verifikasi): MLP padat (`self.mlp`, `intermediate_size` 2112) dihitung dari `pre_feedforward_layernorm(x)`; bila `enable_moe_block`, router membaca residual (hidden state sebelum MLP), expert membaca `pre_feedforward_layernorm_2(residual)`, lalu keluaran kedua cabang dijumlahkan (`post_feedforward_layernorm_1(mlp) + post_feedforward_layernorm_2(moe)`). Secara fungsi cabang ini mirip shared expert yang selalu aktif, tetapi config tidak menamainya shared expert, jadi kolom shared di tabel tetap 0.

### 2.6 MoE sangat jarang dan dimensi laten (`s-sangat-jarang`)

**Definisi kerja (aturan praktis kursus):** MoE sangat jarang = ratusan expert routed per layer dengan porsi expert aktif k/E sekitar ≤ 3% dan porsi parameter aktif ≤ 5%. Contoh: DeepSeek-V3 8/256, Kimi K2 8/384, Qwen3-Next/3.5/3.8 10/512, DeepSeek-V4-Pro 6/384, Kimi K3 16/896.

**Tiga inovasi 2025–2026 yang terlihat di config dan kode:**
1. **Skor bukan-softmax.** Sigmoid (DeepSeek-V3, Kimi K2/K3, GLM-5.4, MiniMax-M3) dan `sqrtsoftplus` (DeepSeek-V4, V4.1): skor tiap expert tidak bergantung pada expert lain, cocok dengan bias penyeimbang. Contoh nanowhale layer 0 token "The": skor sqrtsoftplus [1,2126; 0,3552; 0,2966; 0,751] → top-2 {e0, e3} → bobot [0,9263; 0,5737] (jumlah 1,5 = `routed_scaling_factor`).
2. **Hash routing di layer awal (DeepSeek-V4).** Config: `num_hash_layers` 3. Kode `DeepseekV4HashRouter`: `indices = self.tid2eid[input_ids]`. Expert dipilih oleh tabel tetap berdasarkan ID token; skor router tetap dipakai untuk bobot. Gagasan routing berbasis hash sudah ada di literatur (Roller dkk. 2021, "Hash Layers for Large Sparse Models"; tidak dibuka dalam riset ini).
3. **LatentMoE.** Elango dkk. (NVIDIA, arXiv 2601.18089, 26 Jan 2026), "LatentMoE: Toward Optimal Accuracy per FLOP and Parameter in Mixture of Experts". Kimi K3 (paper Eq. 11, dicek):
$$ u=\sum_{i\in\mathcal T_k(x)}p_i\,E_i^{\text{routed}}(W^{\downarrow}x),\qquad y=\sum_{j=1}^{N_s}E_j^{\text{shared}}(x)+W^{\uparrow}\,\mathrm{RMSNorm}(u) $$
Expert routed bekerja di ruang \(\ell\) = 3584 (config `routed_expert_hidden_size`), separuh d = 7168; shared expert tetap lebar penuh. Manfaat yang dinyatakan: lalu lintas komunikasi dan bobot expert per token mengecil karena yang dikirim vektor ℓ-dimensi. RMSNorm sebelum \(W^{\uparrow}\) dan aktivasi SiTU-GLU (β₁ = 4, β₂ = 25) ditambahkan K3 untuk menahan ledakan aktivasi. Klaim vendor: Stable LatentMoE (16 dari 896) menyumbang "approximate 2.5× improvement in overall scaling efficiency over Kimi K2" bersama KDA dan AttnRes (kartu model; belum direplikasi pihak lain).

**Miskonsepsi "1T parameter butuh compute 1T per token".** Compute maju per token ≈ 2·N_aktif FLOP (aturan praktis, abaikan attention atas konteks): gpt-oss-120b ≈ 10,3 GFLOP; DeepSeek-V3 ≈ 74 GFLOP; Kimi K3 ≈ 208 GFLOP; model dense 671B ≈ 1.342 GFLOP.

### 2.7 Total vs aktif dan membaca nama (`s-total-vs-aktif`)

**Rumus seluruh model.**
$$ N_{\text{total}} = N_{\text{bersama}} + L_{\text{moe}}\cdot E\cdot N_{\text{expert}},\qquad N_{\text{aktif}} = N_{\text{bersama}} + L_{\text{moe}}\cdot k\cdot N_{\text{expert}} $$
\(N_{\text{bersama}}\) = embedding, unembedding (bila tidak tied), attention, norm, layer dense, router, shared expert. Porsi aktif \(=N_{\text{aktif}}/N_{\text{total}}\).

**Hitungan yang cocok persis** (§4.2; `[dijalankan]`; angka resmi dari kartu/paper):

| Model | total hitung = `safetensors.total` | aktif hitung (+emb / −emb) | aktif resmi |
|---|---|---|---|
| Mixtral 8x7B | 46.702.792.704 | 12,880B / 12,749B | 13B |
| Qwen3-30B-A3B | 30.532.122.624 | **3,353B** / 3,042B | 3,3B |
| gpt-oss-20b | 20.914.757.184 | 4,187B / **3,608B** | 3,6B |
| gpt-oss-120b | 116.829.156.672 | 5,712B / **5,133B** | 5,1B |
| DeepSeek-V3 | 671.026.419.200 utama + 13.463.426.304 MTP = 684.489.845.504 | 37,55B / 36,63B | 37B |
| Kimi K2 | 1.026.408.232.448 (API: …235.864, selisih 3.416) | 32,86B / 31,69B | 32B |
| OLMoE-1B-7B | 6.919.161.856 | 1,282B / 1,179B | "1B" (kartu), 1,3B (paper, tidak dibuka) |

README DeepSeek-V3 (dicek): "685B, which includes 671B of the Main Model weights and 14B of the Multi-Token Prediction (MTP) Module weights". Modul MTP di checkpoint menyimpan ulang embedding dan head (2 × 129.280 × 7168), sehingga 13,46B.

**Konvensi nama.**
- `Qwen3-30B-A3B` = total 30B, aktif 3B (kartu: 30,5B/3,3B). `Qwen4-35B-A3B` = 35B/3B **ditambah** 20B n-gram embedding dan 2B MTP di luar angka itu (kartu); `safetensors.total` 56.823.261.843.
- `Mistral-Large-4-1T-A52B`: A52B *termasuk* embedding dan layer keluaran; 49B tanpa (kartu).
- `Llama-4-Maverick-17B-128E`: 17B aktif dan 128 expert; total 400B hanya di kartu.
- `Mixtral-8x7B`: "8 × 7B" **bukan** 56B. Atensi, embedding, dan norm dipakai bersama; total sebenarnya 46,7B.
- `granite-3.1-1b-a400m`: 1,33B total, ±0,43B aktif termasuk embedding tied.

**Porsi parameter routed** (hitung): Mixtral 96,6%; Qwen3-30B-A3B 95,0%; gpt-oss-120b 98,2%; DeepSeek-V3 97,4%; Kimi K2 98,9%; DeepSeek-V4-Pro 98,4%; Kimi K3 97,9%.

### 2.8 Training MoE (`s-training-moe`)

Expert parallelism sebagai skema distribusi milik M16 (§`expert parallelism` di R16); di sini cukup dampaknya pada desain MoE.
- **Komunikasi all-to-all.** Dengan expert tersebar di GPU, tiap layer MoE butuh dua all-to-all: *dispatch* (kirim token ke GPU pemilik expert) dan *combine* (kembalikan hasil). Volume ∝ token × k × d. Inilah alasan routing dibatasi per node (DeepSeek-V3 M = 4; NVLink 160 GB/s vs IB 50 GB/s, paper) dan alasan LatentMoE mengirim vektor ℓ < d.
- **Ketimpangan = waktu menunggu.** GPU yang memegang expert populer bekerja paling lama; seluruh langkah menunggu GPU paling lambat. Mixtral mencatat lokalitas: token berurutan sering ke expert yang sama, yang bisa menyebabkan *over-subscription* saat expert parallelism.
- **Stabilitas.** Router dihitung dalam float32 (kode DeepSeek-V3, Kimi, Mistral Large 4: `_keep_in_fp32_modules_strict`); z-loss (ST-MoE); pembatas SwiGLU (`swiglu_limit` 7 pada gpt-oss dan MiniMax-M3; Step-5 memakai `swiglu_limits`, daftar per layer bernilai 7,0; `swiglu_limit` 10 pada DeepSeek-V4); SiTU-GLU (K3); DeepSeek-V4 melaporkan *Anticipatory Routing* dan *SwiGLU Clamping* untuk lonjakan loss berulang (dari R16, arXiv 2606.19348).
- **Dense di awal.** Layer awal sering dense (DeepSeek-V3: 3). Satu alasan yang lazim dikemukakan: representasi layer awal masih dekat ke token mentah sehingga keseimbangan beban sulit (aturan praktis; alasan resmi tiap vendor tidak dibaca).
- **Capacity vs dropless.** Pilihan capacity factor menukar compute terbuang dengan token terbuang; kerangka modern dan DeepSeek-V3 memilih dropless.
- **Biaya optimizer.** State optimizer mengikuti parameter total, bukan aktif; ini dibahas angka-angkanya di M16.

### 2.9 Serving MoE (`s-serving-moe`)

- **Memori mengikuti total (miskonsepsi "MoE menghemat memori").** Semua expert harus siap di memori karena token berikutnya bisa memilih expert mana pun. Bobot bf16: Mixtral 93,4 GB; Qwen3-30B-A3B 61,1 GB; DeepSeek-V3 (671B) 1.342 GB; pada fp8 separuhnya. Model dense setara aktif Qwen3-30B-A3B (±3,3B) cukup ±6,7 GB bf16.
- **Compute mengikuti aktif.** Pada decoding batch kecil, kecepatan ditentukan oleh bobot yang dibaca per token: k expert + bagian bersama. Karena itu MoE cepat per token dibanding dense seukuran totalnya.
- **Batch besar membangunkan banyak expert.** Untuk batch B token, expert yang dipakai kira-kira \(E\,[1-(1-k/E)^{B}]\) bila routing acak seragam (hitungan sendiri; aturan praktis). Qwen3-30B-A3B (k/E = 1/16): B = 1 → 8 expert, B = 16 → ±82 dari 128, B = 64 → ±126. Penghematan bandwidth MoE menyusut saat batch besar; compute tetap ∝ aktif.
- **Kuantisasi per jenis modul (config resmi).** gpt-oss: `quant_method` `mxfp4`, `modules_to_not_convert` = attention, router, embedding, `lm_head` (README: "post-trained with MXFP4 quantization of the MoE weights", gpt-oss-120b muat di satu GPU 80 GB; perkiraan kami 60,9 GB expert + 4,3 GB bf16). Kimi K3: `mxfp4-pack-quantized` untuk Linear kecuali `self_attn`, `shared_experts`, MLP dense, `lm_head`, vision (perkiraan bobot ±1,45 TB expert + ±0,11 TB bf16 ≈ 1,56 TB, dengan asumsi 4,25 bit per nilai MXFP4). DeepSeek-V4: "MoE expert parameters use FP4 precision; most other parameters use FP8" (README). GLM-5.4: `mxfp8` (blok 1×32). Pola: expert routed — bagian terbesar dan paling jarang dipakai — dikuantisasi paling agresif; router, attention, embedding dipertahankan presisi tinggi. Rincian format: M38.
- **Router di serving.** Mesin inferensi butuh kernel MoE (grouped GEMM) dan keseimbangan beban antar GPU; kartu Step-5 menunjukkan opsi `--moe-backend` dan kombinasi TEP/DEP (tensor/data + expert parallel). Rincian serving: M39.

### 2.10 Apakah expert spesialis? (`s-spesialisasi`)

**Bukti literatur (dicek).**
- **Mixtral (§5):** penulis mencari expert per domain (matematika, biologi, filsafat) dan tidak menemukan pola jelas pada The Pile; tetapi kata seperti `self` (Python) dan `Question` (Inggris) sering ke expert yang sama, token indentasi kode "always assigned to the same experts" terutama di layer pertama dan terakhir, dan token berurutan sering mendapat expert sama (lebih sering dari acak di layer atas).
- **OLMoE (§5.3–5.4):** menganalisis *domain specialization* dan *vocabulary specialization* (judul subbagian dicek). Rincian angkanya tidak dibuka dalam riset ini.
- **Qwen "Demons in the Detail":** LBL micro-batch menekan spesialisasi per domain; global-batch LBL membiarkannya muncul.
- **OpenMoE (Xue dkk., 2402.01739):** judul dicek; temuan "routing ditentukan terutama oleh ID token" dikenal dari paper ini tetapi tidak dibuka ulang (§15).

**Pengukuran sendiri pada nanowhale** (`[dijalankan]`; 22 kalimat buatan sendiri, 419 token, 8 kategori). NMI = informasi mutual(kategori; expert) / entropi(kategori). Uji permutasi 200 kali (label kategori diacak):

| Layer | NMI nyata | MI nyata (nats) | MI acak rata-rata | MI acak p95 | NMI bobot acak |
|---|---|---|---|---|---|
| 0 | 0,032 | 0,063 | 0,009 | 0,014 | 0,019 |
| 1 | 0,022 | 0,044 | 0,008 | 0,014 | 0,006 |
| 2 | 0,059 | 0,116 | 0,004 | 0,008 | 0,022 |
| 3 | 0,089 | 0,176 | 0,009 | 0,013 | 0,011 |
| 4 | **0,112** | 0,221 | 0,009 | 0,015 | 0,011 |
| 5 | 0,096 | 0,189 | 0,009 | 0,014 | 0,015 |
| 6 | 0,092 | 0,182 | 0,009 | 0,014 | 0,009 |
| 7 | 0,030 | 0,059 | 0,009 | 0,015 | 0,008 |

Tafsir jujur: (1) keterkaitan nyata di semua layer (MI jauh di atas p95 acak), terkuat di layer tengah; (2) tetapi lemah: NMI ≤ 0,11, artinya kategori hanya menjelaskan sebagian kecil ketidakpastian pilihan expert; (3) spesialisasi bersifat **jenis token**, bukan topik. Layer 4: semua token angka memilih e0 dan e3 (porsi 0,5/0,5, yaitu selalu); tanda baca memilih e1 pada 43,2% pilihan, sedangkan kategori lain hanya ≤ 9,4%. Kata Indonesia dan kata Inggris di layer 4 berbeda sedikit (e0: 0,086 vs 0,254); (4) model berbobot acak pun memberi NMI 0,006–0,022 (di atas null), karena router acak tetap deterministik per ID token: token sama → expert sama. Spesialisasi "per token" bisa muncul tanpa belajar apa pun. Batas: hanya 4 expert, korpus kecil, model mini 2,6B token; jangan digeneralisasi ke model besar.

**Miskonsepsi "tiap expert menangani satu topik seperti dokter spesialis".** Data di atas dan Mixtral menunjukkan pola sintaksis dan jenis token, bukan domain; dan pilihan berubah dari layer ke layer, jadi tidak ada "expert biologi" yang utuh. Bahkan nama "expert" adalah warisan 1991, bukan klaim tentang keahlian.

## 3. Detail arsitektur & layer

### 3.1 Satu blok decoder Qwen3-30B-A3B (config resmi; `[dijalankan]` hitungan)

d = 2048, 32 head Q, 4 head KV, head_dim 128, 128 expert, top-8, f_expert 768, vocab 151.936, 48 layer, tidak tied.

| Nama | Operasi | Hyperparameter | Shape keluaran (T token) | Parameter |
|---|---|---|---|---|
| `input_layernorm` | RMSNorm | eps 1e-6 | T×2048 | 2.048 |
| `self_attn.q_proj` | Linear | 2048 → 32×128 | T×4096 | 8.388.608 |
| `self_attn.k_proj`, `v_proj` | Linear | 2048 → 4×128 | T×512 (masing-masing) | 2 × 1.048.576 |
| `q_norm`, `k_norm` | RMSNorm per head | 128 | — | 2 × 128 |
| `self_attn.o_proj` | Linear | 4096 → 2048 | T×2048 | 8.388.608 |
| `post_attention_layernorm` | RMSNorm | — | T×2048 | 2.048 |
| `mlp.gate` (`Qwen3MoeTopKRouter`) | Linear tanpa bias + softmax + top-8 + normalisasi | `num_experts` 128, `num_experts_per_tok` 8, `norm_topk_prob` true | T×128 logit; T×8 indeks; T×8 bobot | 262.144 |
| `mlp.experts` (`Qwen3MoeExperts`) | 128 × SwiGLU, tensor gabungan `gate_up_proj` (E, 2f, d) dan `down_proj` (E, d, f) | `moe_intermediate_size` 768 | T×2048 | 603.979.776 (aktif 37.748.736) |
| Total per layer | | | | 623.120.640 (aktif 56.889.600) |

Ditambah embedding 311.164.928, `lm_head` 311.164.928, norm akhir 2.048: total 30.532.122.624; aktif 3.353.032.704.

### 3.2 Blok MoE DeepSeek-V3 (config resmi)

| Komponen | Hyperparameter | Parameter per layer MoE |
|---|---|---|
| router `gate.weight` | 256 × 7168, skor sigmoid, `n_group` 8, `topk_group` 4, top-8, `norm_topk_prob` true, `routed_scaling_factor` 2,5 | 1.835.008 |
| `e_score_correction_bias` | 256 (disimpan F32; API: F32 total 15.104 = 59 × 256) | 256 |
| 256 expert routed | SwiGLU, f = 2048 | 11.274.289.152 |
| 1 shared expert | SwiGLU, f = 2048 | 44.040.192 |
| Layer 0–2 | FFN dense f = 18432 | 396.361.728 per layer |

58 layer MoE + 3 dense + MLA attention 187.107.328 per layer (dihitung dari `q_lora_rank` 1536, `kv_lora_rank` 512, 128 head, nope 128 + rope 64, v 128) + embedding/head 2 × 926.679.040 = 671.026.419.200.

### 3.3 nanowhale-100m (dipakai untuk data routing)

`DeepseekV4ForCausalLM` miniatur: d = 320, 8 layer, 8 head Q, 1 head KV (K = V, 96 dim, RoPE 32), `q_lora_rank` 160, `o_lora_rank` 80, `o_groups` 2, `hc_mult` 4 (hyper-connections, Sinkhorn 2 iterasi), MoE 4 routed + 1 shared, top-2, `moe_intermediate_size` 640, `scoring_func` sqrtsoftplus, `routed_scaling_factor` 1,5, vocab 129.280, konteks 2.048. Total 110.369.621 parameter fp32 (`model.safetensors` 441.507.028 byte, R17).

| Komponen per layer | Shape | Parameter |
|---|---|---|
| `ffn.gate.weight` + `ffn.gate.bias` | 4 × 320 + 4 | 1.284 |
| `ffn.experts.{0..3}.w1/w2/w3` | 3 × 320 × 640 per expert | 4 × 614.400 = 2.457.600 |
| `ffn.shared_expert.w1/w2/w3` | 3 × 320 × 640 | 614.400 |
| Layer MoE total / aktif per token | | 3.073.284 / 1.844.484 (60%) |

nanowhale tidak sangat jarang (k/E = 50%): pakai untuk *melihat* routing nyata, bukan untuk mengajarkan porsi aktif.

### 3.4 Tabel MoE per model (ringkas; data lengkap di sidecar `tabel_moe`, 29 model)

| Model (repo HF dibuat) | E | k | shared | dim expert | skor / penyeimbang | total / aktif resmi | k/E | aktif/total |
|---|---|---|---|---|---|---|---|---|
| Mixtral 8x7B (2023-12-01) | 8 | 2 | 0 | 14336 | softmax / aux 0,02 (config) | 46,7B / 12,9B (hitung) | 25,0% | 27,6% |
| DeepSeekMoE 16B (2024-01-08) | 64 | 6 | 2 | 1408 | softmax / aux | 16,4B (hitung) / 2,83B (hitung) | 9,4% | 17,3% |
| Qwen1.5-MoE-A2.7B (2024-02-29) | 60 | 4 | 1 (=4×1408) | 1408 | softmax tanpa norm / aux 0,001 | 14,3B / 2,7B | 6,7% | 18,9% |
| DeepSeek-V2 (2024-04-22) | 160 | 6 | 2 | 1536 | softmax, 3 dari 8 grup / aux per sekuens | 236B / 21B | 3,8% | 8,9% |
| OLMoE-1B-7B (2024-07-20) | 64 | 8 | 0 | 1024 | softmax tanpa norm / aux 0,01 | 7B / 1B (kartu) | 12,5% | 14,3% |
| DeepSeek-V3 (2024-12-25) | 256 | 8 | 1 | 2048 | sigmoid, 4 dari 8 grup / bias + seq-aux | 671B / 37B | 3,1% | 5,5% |
| Qwen3-30B-A3B (2025-04-27) | 128 | 8 | 0 | 768 | softmax+norm / aux 0,001 | 30,5B / 3,3B | 6,3% | 10,8% |
| Qwen3-235B-A22B (2025-04-27) | 128 | 8 | 0 | 1536 | softmax+norm / aux 0,001 | 235B / 22B | 6,3% | 9,4% |
| Llama 4 Scout (2025-04-05, mirror) | 16 | 1 | 1 | 8192 | — / aux 0,001 (config) | 109B / 17B | 6,3% | 15,6% |
| Llama 4 Maverick (2025-04-06, mirror) | 128 | 1 | 1 | 8192 | — | 400B / 17B | 0,8% | 4,3% |
| Kimi K2 (2025-07-11) | 384 | 8 | 1 | 2048 | sigmoid / `noaux_tc` | 1T / 32B | 2,1% | 3,2% |
| GLM-4.5 (2025-07-20) | 160 | 8 | 1 | 1536 | — | 355B / 32B | 5,0% | 9,0% |
| gpt-oss-120b (2025-08-04) | 128 | 4 | 0 | 2880 | top-k logit → softmax / tidak diungkap | 117B / 5,1B | 3,1% | 4,4% |
| gpt-oss-20b (2025-08-04) | 32 | 4 | 0 | 2880 | sama | 21B / 3,6B | 12,5% | 17,1% |
| Qwen3-Next-80B-A3B (2025-09-09) | 512 | 10 | 1 | 512 | softmax+norm / aux 0,001 | 80B / 3B | 2,0% | 3,8% |
| Qwen3.5-397B-A17B (2026-02-16) | 512 | 10 | 1 | 1024 | softmax+norm / aux 0,001 | 397B / 17B | 2,0% | 4,3% |
| Gemma 4 26B-A4B (2026-03-11) | 128 | 8 | 0 (+ MLP padat 2112 paralel) | 704 | softmax + skala per expert | 25,2B / 3,8B | 6,3% | 15,1% |
| DeepSeek-V4-Pro (2026-04-22) | 384 | 6 | 1 | 3072 | sqrtsoftplus + 3 layer hash / `noaux_tc` | 1,6T / 49B | 1,6% | 3,1% |
| DeepSeek-V4-Flash (2026-04-22) | 256 | 6 | 1 | 2048 | sama | 284B / 13B | 2,3% | 4,6% |
| MiniMax-M3 (2026-06-02) | 128 | 4 | 1 | 3072 | sigmoid + bias koreksi | ~428B / ~23B | 3,1% | 5,4% |
| Kimi K3 (2026-06-13) | 896 | 16 | 2 | 3072 (laten 3584) | sigmoid / Quantile Balancing | 2,8T / 104B | 1,8% | 3,7% |
| Qwen3.8-2.4T-A95B (2026-08-08) | 512 | 10 | 1 | 2048 | softmax+norm / aux 0,001 | 2,4T / 95B | 2,0% | 4,0% |
| Step-5-Preview (2026-09-20) | 352 | 8 | 1 | 1536 | router ber-bias | 600B / 27B | 2,3% | 4,5% |
| Mistral Large 4 (2026-09-30) | 128 | 4 | 1 | 6144 | — | ~1T / 49B (52B) | 3,1% | 4,9% |
| GLM-5.4 (2026-12-01) | 256 | 8 | 1 | 2048 | sigmoid / `noaux_tc` | 754B tersimpan / tidak dinyatakan | 3,1% | — |
| Qwen4-35B-A3B (2026-12-03) | 256 | 8 | 1 | 512 | softmax+norm / aux 0,001 | 35B / 3B (+20B n-gram, +2B MTP) | 3,1% | 8,6% |
| DeepSeek-V4.1-Flash-1214 (2026-12-12) | 384 | 6 | 1 | 2304 | sqrtsoftplus / `noaux_tc` | 763B tersimpan / tidak dinyatakan | 1,6% | — |
| Nemotron-Labs-Cascade-3-30B-A3B (2026-12-18) | 128 | 6 | 1 | 1856 | — | 31,6B / ~3B (nama) | 4,7% | 9,5% |

Kolom "aktif/total" memakai angka resmi kecuali ditandai "hitung". `repo dibuat` = `createdAt` HF, bukan tanggal pengumuman.

## 4. Kode terverifikasi & referensi fungsi

Versi terpasang: torch 2.16.0+cpu, transformers 5.27.1, safetensors 0.8.0, numpy 2.5.5 (FACTS §2). Modul ini tidak punya `meta.fns`; spesifikasi meminta **kartu `kind: 'config'`** (§4.5).

### 4.1 Layer MoE dari nol (contoh angka) — `[dijalankan]`

```python
import numpy as np
x  = np.array([1.0, 2.0])
Wr = np.array([[0.5, 0.1], [-0.3, 0.4], [0.2, -0.1], [0.0, 0.3]])
We = [np.eye(2), np.array([[0, 1], [1, 0]]), np.array([[2, 0], [0, 0]]), np.array([[0, 0], [1, 1]])]
z = Wr @ x                                   # [0.7 0.5 0.  0.6]
p = np.exp(z - z.max()); p /= p.sum()        # [0.3105 0.2543 0.1542 0.281 ]
top = np.argsort(-p)[:2]                     # [0 3]
g = p[top] / p[top].sum()                    # [0.525 0.475]
y = sum(gi * (We[i] @ x) for gi, i in zip(g, top))
print(y.round(4))                            # [0.525 2.475]
```

### 4.2 Hitung total dan aktif dari config — `[dijalankan]`

Inti skrip (versi lengkap mendukung `mixtral`, `qwen2_moe`, `qwen3_moe`, `olmoe`, `deepseek`, `deepseek_v2`, `deepseek_v3`, `kimi_k2`, `gpt_oss`, `glm4_moe`, `llama4_text`, `granitemoe`; config dibaca dari `https://huggingface.co/<repo>/raw/main/config.json`, total pembanding dari `https://huggingface.co/api/models/<repo>` field `safetensors.total`):

```python
def swiglu(d, f, bias=False):            # gate + up + down
    return 3 * d * f + ((2 * f + d) if bias else 0)

def moe_block(d, E, k, f, n_shared=0, f_shared=None, router_bias=0, expert_bias=False):
    expert = swiglu(d, f, expert_bias)
    shared = n_shared * swiglu(d, f_shared or f)
    router = d * E + router_bias          # + E untuk e_score_correction_bias (noaux_tc) atau bias gpt-oss
    return E * expert + shared + router, k * expert + shared + router

# total = emb (+ lm_head bila tidak tied) + norm akhir + Σ_layer [2·d norm + attention + FFN/MoE] (+ MTP)
```

Keluaran nyata (24 Des 2026): `Mixtral-8x7B total=46,702,792,704 st=46,702,792,704 diff=0 aktif(+emb)=12.880B`; `Qwen3-30B-A3B total=30,532,122,624 diff=0 aktif(+emb)=3.353B`; `gpt-oss-20b diff=0 aktif(-emb)=3.608B`; `gpt-oss-120b diff=0 aktif(-emb)=5.133B`; `DeepSeek-V3 total=671,026,419,200 +mtp=684,489,845,504 diff=0 aktif(+emb)=37.552B`; `Kimi-K2 diff=-3416`; `Llama-4-Scout diff=-871,932,416` (encoder vision tidak dihitung skrip).

Jebakan yang ditemukan saat mencocokkan:
- gpt-oss: bias pada q/k/v/o, bias expert (gate_up 2f, down d per expert), bias router (E), dan `sinks` 1 per head.
- Qwen1.5-MoE: bias q/k/v (tanpa bias o) dan `shared_expert_gate` d → 1.
- OLMoE: QK-norm atas seluruh proyeksi (bobot `q_norm` 2048 dan `k_norm` 2048), bukan per head.
- DeepSeek-V3/Kimi K2: `e_score_correction_bias` ikut disimpan (F32).
- GLM-4.5: config tidak menyebut `topk_method`, tetapi checkpoint menyimpan bias koreksi F32 14.400 = 90 × 160; modul MTP menyimpan ulang embedding dan head. Total stored 358.337.791.296 = hitung utama 352.797.814.784 + MTP 3.988.069.632 + 2 × 775.946.240 + 14.400.

### 4.3 Introspeksi kelas MoE transformers 5.27.1 — `[introspeksi]`

Model mini acak dari config (vocab 128, d 32, 2 layer), forward < 0,1 detik kecuali impor pertama:

| `model_type` | Kelas blok | Router | Expert | `router_logits` (7 token) | `aux_loss` |
|---|---|---|---|---|---|
| `mixtral` | `MixtralSparseMoeBlock` | `MixtralTopKRouter` (`weight` 4×32) | `MixtralExperts` (`gate_up_proj` 4×128×32, `down_proj` 4×32×64) | 2 × (7, 4) | 2,0817 |
| `qwen3_moe` | `Qwen3MoeSparseMoeBlock` | `Qwen3MoeTopKRouter` | `Qwen3MoeExperts` | 2 × (7, 8) | 2,0491 |
| `deepseek_v3` | `DeepseekV3MoE` (+ `DeepseekV3MLP` untuk layer dense) | `DeepseekV3TopkRouter` (buffer `e_score_correction_bias`) | `DeepseekV3Experts` | 1 × (7, 8) | None |
| `gpt_oss` | `GptOssMLP` | `GptOssTopKRouter` | `GptOssExperts` | 2 × (7, 4) | 2,0031 |
| `olmoe` | `OlmoeSparseMoeBlock` | `OlmoeTopKRouter` | `OlmoeExperts` | 2 × (7, 8) | 2,0432 |
| `qwen2_moe` | `Qwen2MoeSparseMoeBlock` (+ `shared_expert` = `Qwen2MoeMLP`) | `Qwen2MoeTopKRouter` | `Qwen2MoeExperts` | — | 2,0498 |
| `granitemoe` | `GraniteMoeMoE` (atribut `block_sparse_moe`) | `GraniteMoeTopKRouter` | `GraniteMoeExperts` | — | 2,0036 |
| `glm4_moe` | `Glm4MoeMoE` | `Glm4MoeTopkRouter` | `Glm4MoeExperts` | — | None |
| `qwen3_next` | `Qwen3NextSparseMoeBlock` (+ `shared_expert`) | `Qwen3NextTopKRouter` | `Qwen3NextExperts` | — | 2,0214 |

Kelas lain yang ada (dicek lewat `inspect`): `DeepseekV4TopKRouter`, `DeepseekV4HashRouter`, `DeepseekV4SparseMoeBlock`, `KimiLinearTopkRouter`, `KimiLinearMoE`, `Gemma4TextRouter`, `Gemma4TextExperts`, `Qwen4MoeTextTopKRouter`, `Qwen4MoeTextSparseMoeBlock`, `MiniMaxM3VLTopKRouter`, `MistralLarge4TextTopkRouter`. `CONFIG_MAPPING` memuat antara lain `mixtral`, `qwen3_moe`, `qwen3_5_moe`, `qwen4_moe`, `deepseek_v3`, `deepseek_v4`, `kimi_linear`, `kimi_k25`, `gpt_oss`, `glm4_moe`, `minimax_m3_vl`, `mistral_large4`, `nemotron_h`, `llama4`, `gemma4`, `switch_transformers`, `nllb-moe`.

Signature yang dicek: `MixtralTopKRouter.forward(self, hidden_states)` → `(router_logits, router_scores, router_indices)`; `load_balancing_loss_func(gate_logits: torch.Tensor | tuple[torch.Tensor] | None, num_experts: int | None = None, top_k=2, attention_mask: torch.Tensor | None = None) -> torch.Tensor | int` (mengembalikan 0 bila `gate_logits` bukan tuple). Jebakan: (1) `aux_loss` hanya dihitung bila `output_router_logits=True` diberikan saat forward atau di config; (2) DeepSeek-V3/GLM-4.5 di transformers tidak menghitung aux loss (None) karena penyeimbangnya bias; (3) config DeepSeek-V4 di JSON memakai `n_routed_experts`, sedangkan kode router membaca `config.num_local_experts` (alias lewat kelas config); K3 menulis `num_experts_per_token`.

### 4.4 Ekstraksi routing nanowhale (resep yang berhasil) — `[dijalankan]`

R17 menemukan kelas native `DeepseekV4ForCausalLM` (transformers 5.27.1) tidak mereproduksi checkpoint (loss 11,62). Resep kami: **tulis ulang forward pass sendiri** (±120 baris torch) dari pembacaan `modeling_deepseek_v4.py` rev `6a3bed5ff8f3ffa23238e146caa003191e6f3c0a`, tanpa `trust_remote_code` dan tanpa mengimpor berkas unduhan; bobot dibaca dengan `safetensors.torch.load_file` dari cache HF lokal.

Detail yang wajib persis (sumber: kode rev 6a3bed5):
- Q low-rank (`wq_a` → `q_norm` → `wq_b`), lalu RMS per head tanpa bobot; KV satu head (`wkv` → `kv_norm`), K = V.
- RoPE pada 32 dimensi terakhir dengan rumus `[x1·cos + x2·sin, −x1·sin + x2·cos]`, keluaran attention di-"de-rotate" dengan sin dinegasikan.
- `attn_sink` diabaikan (kode asli juga mengabaikannya di jalur SDPA); mask causal penuh.
- Proyeksi O berkelompok (`wo_a` per grup via einsum, lalu `wo_b`).
- Hyper-connections: `hc_pre` (RMS atas 4·d, `hc_*_fn`, Sinkhorn `hc_sinkhorn_iters` = 2) dan `hc_post` (`post·y + comb @ residual`); `hc_head` di akhir.
- Gate: `scores = sqrt(softplus(x·Wᵀ))`; `idx = topk(scores + bias, 2)`; `w = scores[idx] / Σ · 1,5`; shared expert ditambahkan tanpa bobot.

Validasi (keluaran nyata): `loss teks contoh: 2.9495 (T=33, ppl=19.1)`; greedy `'Water is made of a variety of materials, including paper, paper, …'`; `'def add(a, b):\n    return (1, 2)\n```…'`. Ekstraksi 22 kalimat (419 token) + mode bobot acak selesai 8,0 detik; artefak JSON 57.761 byte.

```python
def moe(x, l, rec):                                   # potongan inti, rekam keputusan routing
    p = f"model.layers.{l}.ffn."
    xf = x.reshape(-1, D)
    scores = F.softplus(F.linear(xf, W[p + "gate.weight"])).sqrt()
    idx = (scores + W[p + "gate.bias"]).topk(2, dim=-1).indices      # bias hanya untuk memilih
    w = scores.gather(1, idx); w = w / (w.sum(-1, keepdim=True) + 1e-20) * 1.5
    rec.append(dict(layer=l, scores=scores.tolist(), idx=idx.tolist(), w=w.tolist()))
    ...                                               # jalankan expert terpilih + shared expert
```

### 4.5 Kartu `kind: 'config'` (nama persis dari config.json resmi, dibaca 24 Des 2026)

| Konsep | Nama field (keluarga → contoh nilai) | Arti | Jebakan |
|---|---|---|---|
| Jumlah expert routed | `num_local_experts` (Mixtral 8, gpt-oss 128, Llama 4 16/128, Granite 32, MiniMax-M3 128) · `num_experts` (Qwen 128/512/256, OLMoE 64, Gemma 4 128, Kimi K3 896) · `n_routed_experts` (DeepSeek 64–384, Kimi K2 384, GLM 160/256, Mistral Large 4 128, Nemotron 128) · `moe_num_experts` (Step-5 352) | E per layer MoE | tiga nama untuk konsep sama; kelas config memetakan alias |
| Expert per token | `num_experts_per_tok` (hampir semua) · `experts_per_token` (gpt-oss, duplikat) · `top_k_experts` (Gemma 4 8) · `num_experts_per_token` (Kimi K3 16) · `moe_top_k` (Step-5 8) | k | K3 memakai `_token`; `top_k` 50 di config K3 adalah parameter sampling lama, bukan routing |
| Shared expert | `n_shared_experts` (DeepSeek 1–2, GLM, MiniMax-M3, Nemotron) · `num_shared_experts` (K3 2) · `shared_expert_intermediate_size` (Qwen) · `share_expert_dim` (Step-5) · `moe_shared_expert_intermediate_size` (Nemotron 3712) | jumlah/ukuran shared | Qwen menyebut ukuran, bukan jumlah |
| Ukuran expert | `moe_intermediate_size` (DeepSeek, Qwen MoE, K3 3072) · `intermediate_size` (Mixtral, gpt-oss, Granite, OLMoE, Llama 4 = expert) · `routed_expert_hidden_size` (K3 3584 = dimensi laten) | f | di Llama 4 `intermediate_size_mlp` = FFN dense |
| Koefisien aux loss | `router_aux_loss_coef` (Mixtral 0,02; Qwen/Llama 4/Granite 0,001; OLMoE 0,01; gpt-oss 0,9) · `aux_loss_alpha` (DeepSeek-V2 0,001; Kimi K2 0,001) + `seq_aux` | α | nilai di config HF tidak selalu sama dengan resep training asli (gpt-oss tidak mengungkap metodenya) |
| Normalisasi top-k | `norm_topk_prob` (Qwen3 true; Qwen1.5/OLMoE false) · `moe_renormalize` (K3) · `norm_expert_weight` (Step-5) | bobot dijumlah 1 | — |
| Skor dan metode | `scoring_func` (`softmax`/`sigmoid`/`sqrtsoftplus`) · `moe_router_activation_func` (K3 `sigmoid`) · `topk_method` (`greedy`, `group_limited_greedy`, `noaux_tc`) · `use_moe_router_bias` (Step-5) | fungsi skor, metode pemilihan | `noaux_tc` = top-k dengan bias koreksi, tanpa aux loss |
| Pembatasan grup | `n_group`, `topk_group` (DeepSeek-V3 8/4) · `num_expert_group`, `use_grouped_topk` (K3) | routing terbatas grup/node | nilai 1/1 = tanpa pembatasan |
| Skala bobot | `routed_scaling_factor` (V3 2,5; V4-Flash 1,5; K2 2,827; MiniMax-M3 2,0) · `moe_router_scaling_factor` (Step-5 3,0) | pengali bobot routed | — |
| Letak layer MoE | `first_k_dense_replace`, `moe_layer_freq` · `decoder_sparse_step`, `mlp_only_layers` (Qwen) · `interleave_moe_layer_step`, `moe_layers` (Llama 4) · `mlp_layer_types` (GLM-5.4, Mistral Large 4) · `moe_layers_enum` (Step-5) · `hybrid_override_pattern` huruf `E` (Nemotron) | layer mana yang MoE | — |
| Hash routing | `num_hash_layers` (DeepSeek-V4 3; nanowhale 0) | layer dengan tabel `tid2eid` | — |
| Keluaran router | `output_router_logits` | kembalikan logit router + aux loss saat forward | default false |

### 4.6 Kartu tambahan dari kode modul (orchestrator)

Fungsi berikut dipakai `project/llm_mini/moe.py` dan skrip M19, lalu kartunya dibuat builder M19 di `data.js`. Signature dicek ulang di venv. M19 menjadi pemiliknya supaya modul sesudahnya menautkan kartu ini, bukan menulis ulang.

**`torch.where`**: `where(condition, input, other, *, out=None) -> Tensor` (docstring/inspect di venv torch 2.16.0+cpu, transformers 5.27.1, numpy 2.5.5; kartu ditambahkan orchestrator 25 Des 2026 setelah builder M19 memakainya). Memilih elemen `input` bila `condition` benar dan `other` bila salah. Bentuk satu argumen `torch.where(condition)` mengembalikan tuple indeks (setara `nonzero(as_tuple=True)`); itulah cara mengambil posisi token yang memilih satu expert.

**`torch.Tensor.index_add_`**: `index_add_(dim, index, source, *, alpha=1) -> Tensor`. Menambahkan baris `source` ke baris-baris `self` yang ditunjuk `index` di dimensi `dim`, di tempat. Dipakai untuk mengumpulkan keluaran expert kembali ke posisi token (combine). Indeks boleh berulang; nilainya dijumlahkan.

**`torch.zeros_like`**: `zeros_like(input, *, dtype=None, layout=None, device=None, requires_grad=False, memory_format=torch.preserve_format) -> Tensor`. Tensor nol dengan bentuk, dtype, dan device yang sama dengan `input`; wadah awal untuk jumlahan keluaran expert.

**`torch.Tensor.chunk`**: `chunk(chunks, dim=0) -> List of Tensors`. Memotong tensor menjadi `chunks` bagian sepanjang `dim`; bagian terakhir bisa lebih kecil. Dipakai untuk memisah proyeksi gabungan (gate dan up SwiGLU).

**`torch.nn.Module.register_buffer`**: `register_buffer(self, name: str, tensor: torch.Tensor | None, persistent: bool = True) -> None`. Mendaftarkan tensor yang ikut `state_dict` dan pindah device bersama modul tetapi bukan parameter (tidak dilatih optimizer). Dipakai untuk bias penyeimbang tanpa aux loss, yang diperbarui dengan aturan tanda, bukan gradien.

## 5. Angka penting & praktik industri

**Hyperparameter penyeimbang (bersumber).**

| Resep | Nilai | Sumber |
|---|---|---|
| Switch aux α | 10⁻² (disapu 10⁻¹–10⁻⁵) | arXiv 2101.03961 §2.2 |
| ST-MoE router z-loss c_z | 0,001 | arXiv 2202.08906 §3 |
| Loss-free u | 0,001 (baseline aux α = 0,001) | arXiv 2408.15664 |
| DeepSeek-V3 γ / α_seq | 0,001 untuk 14,3T token, lalu 0 / 0,0001 | arXiv 2412.19437 §4.2 |
| DeepSeek-V3 routing per node | maks. 4 node; expert routed per layer di 64 GPU, 8 node | idem |
| Koefisien di config HF | Mixtral 0,02; OLMoE 0,01; Qwen/Llama 4/Granite 0,001; gpt-oss 0,9 | config.json |
| Switch capacity factor, token terbuang | token terbuang biasanya < 1% | arXiv 2101.03961 |

**Ukuran dan porsi** (tabel §3.4; data di sidecar). Rentang 2026 (aturan praktis dari tabel): 128–896 expert routed, 4–16 aktif, 1–2 shared, porsi expert aktif 1,6–3,1%, porsi parameter aktif 3–5% pada flagship, 8–15% pada model kecil (Qwen4-35B-A3B 8,6%; Gemma 4 26B-A4B 15,1%).

**Memori bobot (perkiraan dari total, tanpa KV cache).** Mixtral 8x7B bf16 93,4 GB / fp8 46,7 GB; Qwen3-30B-A3B bf16 61,1 GB; gpt-oss-120b MXFP4 expert ±65 GB total (README: muat di satu GPU 80 GB); DeepSeek-V3 fp8 ±671 GB; Kimi K3 ±1,56 TB dengan expert MXFP4.

**Praktik industri (dari config & kartu, Desember 2026).**
- Hampir semua flagship terbuka adalah MoE dengan shared expert dan skor sigmoid/softplus + bias (DeepSeek, Kimi, GLM, MiniMax); keluarga Qwen tetap softmax + aux loss 0,001.
- Expert routed dikuantisasi paling agresif (FP4/MXFP4), router dan attention dipertahankan presisi tinggi.
- Model MoE kecil (A3B: Qwen3-30B, Qwen4-35B, Nemotron Cascade-3) menjadi kelas "lokal": total ±30B, aktif ±3B.
- Kartu Step-5 menyarankan konfigurasi expert parallel (TEP4, DEP4) saat serving.

**Biaya compute per token (aturan praktis 2·N_aktif).** gpt-oss-120b 10,3 GFLOP; DeepSeek-V3 74 GFLOP; Kimi K3 208 GFLOP vs dense 671B 1.342 GFLOP. Jangan memakai N total untuk MFU (R16 §MFU).

## 6. Perkembangan terbaru 2025–2026

| Tanggal | Rilis / riset | Inti MoE | Sumber primer |
|---|---|---|---|
| 2025-01-21 | "Demons in the Detail" (Qwen) | LBL global-batch untuk spesialisasi | arXiv 2501.11873 |
| 2025-04 | Qwen3-30B-A3B, 235B-A22B (repo 27 Apr; laporan 14 Mei) | 128 expert, top-8, tanpa shared | kartu model, arXiv 2505.09388 |
| 2025-04 | Llama 4 Scout/Maverick | 16E/128E, top-1 + shared, MoE berselang | kartu model (mirror) |
| 2025-07 | Kimi K2 (repo 11 Jul; laporan 28 Jul) | 384 expert, 8 aktif, 1T/32B, Muon | kartu, arXiv 2507.20534 |
| 2025-07 | GLM-4.5 | 355B/32B, 160 expert | kartu model |
| 2025-08 | gpt-oss-120b/20b (repo 4 Agu; kartu 8 Agu) | 128/32 expert top-4, bobot MoE MXFP4 | kartu, arXiv 2508.10925 |
| 2025-09 | Qwen3-Next-80B-A3B | 512 expert, 10 aktif + 1 shared, hibrida Gated DeltaNet | kartu model |
| 2026-01-26 | LatentMoE (NVIDIA) | expert routed di dimensi laten | arXiv 2601.18089 |
| 2026-02 | Qwen3.5-397B-A17B | 512/10+1 | kartu model |
| 2026-03 | Gemma 4 26B-A4B | varian MoE keluarga Gemma 4 (128/8, aktif 3,8B) | kartu model |
| 2026-04-26 | DeepSeek-V4 (Pro 1,6T/49B, Flash 284B/13B) | sqrtsoftplus, hash routing 3 layer, expert FP4 | README, arXiv 2606.19348 |
| 2026-06 | MiniMax-M3 | 128/4+1, sigmoid + bias | kartu model |
| 2026-06/07 | Kimi K3 (repo 13 Jun; laporan 27 Jul) | Stable LatentMoE 16/896, Quantile Balancing, SiTU-GLU | kartu, arXiv 2607.24653 |
| 2026-08 | Qwen3.8-2.4T-A95B | 512/10+1 | kartu model |
| 2026-09 | Step-5-Preview; Mistral Large 4 | 352/8+1; 128/4+1 | kartu model |
| 2026-12 | GLM-5.4; Qwen4-35B-A3B; DeepSeek-V4.1-Flash-1214; Nemotron-Labs-Cascade-3-30B-A3B | 256/8+1; 256/8+1 (+n-gram embedding); 384/6+1 (+Engram); 128/6+1 hibrida Mamba | config + kartu |

Mengapa penting: (1) jumlah expert naik ±100× dalam tiga tahun (8 → 896) sementara expert aktif hanya 2 → 16; (2) penyeimbang bergeser dari loss ke bias, lalu ke bias yang dihitung (QB); (3) dimensi laten dan hash routing menunjukkan routing kini dirancang bersama sistem komunikasi; (4) "conditional memory" (Engram, n-gram embedding) disebut sebagai sumbu sparsity pelengkap MoE (R01/M20).

## 7. Spesifikasi lab interaktif

### 7.1 `lab-router-3d` — Token Mengalir ke Expert (3D, aset nyata)

**Tujuan & yang harus disadari.** Tiap token hanya membangunkan sebagian expert, token berbeda membangunkan expert berbeda, dan pilihan berubah antar layer.

**Data.** Sidecar `routing_nanowhale`: `kalimat_uji` (4 kalimat: Inggris, Indonesia, kode, campuran) dengan `tokens` ([token BPE, teks, kategori]), `idx[layer][token]` (2 expert), `w[layer][token]` (bobot, jumlah 1,5), `scores[layer][token]` (4 skor sqrtsoftplus); `kalimat_uji_acak` (arsitektur sama, bobot acak seed 0) untuk mode pembanding; `bias_per_layer` (semua 0).

**Algoritma.** Tidak ada hitungan model di browser; lab memvisualkan keputusan tersimpan. Ketebalan aliran = `w / 1.5`. Shared expert digambar selalu menyala dengan aliran tetap.

**Kontrol.** Pilih kalimat (4); mode `nyata | acak`; slider layer 0–7 atau "semua layer bertumpuk"; toggle shared expert; tombol "putar token" (animasi token satu per satu); klik expert → panel daftar token yang memilihnya beserta bobot; toggle "skala ke model nyata" yang menampilkan panel statis 384 expert dengan 6 menyala (DeepSeek-V4-Pro, label "ilustrasi porsi, bukan data routing").

**Visual.** Token sebagai bola berlabel di bawah; 8 lantai layer (`V3`), tiap lantai 4 kubus expert routed (warna e0–e3) + 1 kubus shared (abu); aliran berupa tabung/partikel `v.flow` dari token ke 2 kubus. Kubus yang tidak terpilih redup.

**Vektor uji** (kalimat 1, "The cat sat on the mat. …", mode nyata):
1. Layer 0, token `The` → idx [0, 3], w [0,9263; 0,5737], scores [1,2126; 0,3552; 0,2966; 0,751].
2. Layer 0, token `Ġcat` → idx [1, 2], w [1,0743; 0,4257].
3. Layer 3, token `Ġcat` → idx [3, 0], w [1,1122; 0,3878] (pilihan berubah antar layer).
4. Layer 7, token `Ġsat` → idx [2, 3], w [0,9768; 0,5232].
5. Untuk setiap token dan layer: `w[0] + w[1]` = 1,5 ± 1e-4.

**Kasus tepi.** Token spasi/indentasi (kalimat kode) punya teks kosong: tampilkan "␣" atau "↵". Token BPE dengan awalan `Ġ` ditampilkan tanpa awalan. Bila dua bobot hampir sama (layer 0 `Ġon`: 0,7545 vs 0,7455), urutan gambar mengikuti `idx`.

### 7.2 `lab-load-balancing` — Keseimbangan Beban & Expert Collapse (2D, training live)

**Tujuan & yang harus disadari.** Tanpa penyeimbang, sebagian expert mati; dengan aux loss atau bias dinamis, beban merata dan loss tugas tidak memburuk (sering membaik).

**Data sintetis.** RNG `mulberry32(seed)` + Box-Muller (kode Python `sim_lb.py` sudah memakai urutan panggilan yang sama). C = 8 klaster: pusat μ_c ~ N(0, 2²·I₈); target tiap klaster peta linear acak \(W^*_c\) (4×8, entri N(0,1)/√8). Token: pilih klaster seragam, x = μ_c + 0,3·ε. Target y = \(W^*_c\)x.

**Model.** E = 8 expert linear (4×8), router \(R\) (8×8, init N(0, 0,01²)). Skor softmax atau sigmoid; top-k pada skor + bias; gate g = skor terpilih dinormalisasi (k = 2) atau skor mentah (k = 1, gaya Switch). ŷ = Σ g_j W_j x; loss = ½‖ŷ − y‖² rata-rata batch.

**Pseudo-code satu langkah** (B = 64 token):
```
Z = X Rᵀ; S = softmax(Z) atau sigmoid(Z)
T_i = argtopk(S_i + bias, k)
untuk tiap token i: g = S_i[T_i] (/ jumlah bila normalize); ŷ_i = Σ_j g_j W_{T_ij} x_i; err = ŷ_i − y_i
   gW[e] += g_j · err x_iᵀ ; dg_j = (W_e x_i)·err
   softmax: dS[T]=dg, dz = S_i ⊙ (dS − ⟨dS,S_i⟩)   | sigmoid: dz[T] = dg ⊙ S(1−S)   (gate tak-normalisasi; versi normalisasi: kode §11)
   gR += dz x_iᵀ ; load[e] += 1
bila aux: f = load/(B·k); gp = α·E·f; softmax: dz = S_i ⊙ (gp − ⟨gp,S_i⟩); sigmoid: dz = S(1−S)/ΣS ⊙ (gp − ⟨gp, S/ΣS⟩); gR += dz x_iᵀ
W −= lr_e·gW/B ; R −= lr_r·gR/B
bila bias: bias += u · sign(mean(load) − load)
```

**Kontrol.** Mode penyeimbang `tanpa | aux | bias`; skor `softmax | sigmoid`; k `1 | 2`; α 0–0,3 (default 0,1); u 0,001–0,05 (default 0,01); lr router 0,1–2 (default 1,0); seed (default 7); tombol jalan/jeda/reset; langkah maks 300.

**Visual.** Histogram 8 batang beban per expert (bergerak tiap langkah, garis putus 1/E); kurva MSE; kurva MaxVio; untuk mode bias, batang kecil nilai bias per expert. Expert dengan beban < 2% diberi tanda "mati".

**Konfigurasi yang terbukti (simulasi Python, 300 langkah, init expert N(0, 0,05²), lr_e 0,1, lr_r 1,0; ±2,5 detik per run di Python, jauh di bawah anggaran 20 detik; data lengkap dan riwayat seed 7 di sidecar `sim_load_balancing.preset`):**

| Preset | Seed 7 | Seed 1 | Seed 2 |
|---|---|---|---|
| A: tanpa penyeimbang, softmax, k = 2 | 1 mati, MaxVio 1,312, MSE 0,154 | 3 mati, 1,872, 0,187 | 3 mati, 1,752, 0,222 |
| B: aux α = 0,1, softmax, k = 2 | **0 mati**, 1,312, 0,156 | **0 mati**, 1,752, 0,182 | **0 mati**, 1,064, 0,192 |
| C: bias u = 0,01, sigmoid, k = 2 | **0 mati**, 0,504, 0,155 | 1 mati, 0,816, 0,208 | **0 mati**, 1,128, 0,176 |
| C₀: tanpa penyeimbang, sigmoid, k = 2 | 1 mati, 1,184, 0,299 | 0 mati, 1,376, 0,204 | 1 mati, 2,000, 0,198 |
| D: ekstrem — tanpa penyeimbang, k = 1 gate Switch, expert init 0, 200 langkah | 4 mati | 6 mati | 6 mati (seed 3: 5) |

**Vektor uji.** (1) Preset D seed 7: beban akhir [0; 0,406; 0,234; 0; 0,297; 0,062; 0; 0], MSE 0,1945; langkah 0 MSE 12,63 dengan beban [0,062; 0,281; 0,078; 0,188; 0,016; 0,125; 0,172; 0,078]. (2) Preset B harus mencapai 0 expert mati pada seed 7, 1, 2. (3) Mode bias satu langkah: beban [50; 30; 15; 5], u = 0,001 → bias [−0,001; −0,001; 0,001; 0,001]. (4) Aux Switch (N = 4, top-1): kasus runtuh f = [1; 0; 0; 0], P = [0,7; 0,1; 0,1; 0,1] → 2,8.

**Kasus tepi dan catatan jujur.** Hasil per seed bisa bergeser di JS karena urutan operasi floating point; yang harus stabil adalah pola (A/D collapse, B membaik). Dalam simulasi kami, bias dengan skor **softmax** kurang efektif (2–3 mati) karena skor softmax kecil (±1/E) dan router cepat jenuh; dengan sigmoid efektif. Ini sejalan dengan praktik (DeepSeek-V3 memadukan sigmoid + bias), tetapi itu temuan mainan, bukan bukti. Tampilkan catatan "simulasi mainan; angka model nyata di §5".

### 7.3 `lab-kalkulator-moe` — Kalkulator Total vs Aktif (2D, kalkulator)

**Tujuan.** Pembaca menghitung total, aktif, porsi aktif, memori per dtype, dan pembanding dense; dengan preset nyata, angkanya cocok persis dengan `safetensors.total`.

**Rumus.**
```
N_expert = 3·d·f (+ bias expert bila dicentang: 2f + d)
N_total  = N_bersama + L_moe·E·N_expert
N_aktif  = N_bersama + L_moe·k·N_expert          (opsi: kurangi V·d embedding input)
porsi_expert = k/E ; porsi_param = N_aktif/N_total
memori(dtype) = N_total × {bf16: 2, fp8: 1, MXFP4 expert: 4,25/8} byte
dense_setara = model dense dengan N = N_aktif → memori N_aktif × byte
```
Mode bebas: input d, L_moe, E, k, n_shared, f, f_shared, vocab V, tied, plus "bersama lain" (attention + dense) diisi manual atau dari preset.

**Preset (hitung `[dijalankan]`):**

| Preset | d | L_moe | E | k | N_expert | N_bersama | total | aktif (+emb) | emb input |
|---|---|---|---|---|---|---|---|---|---|
| Mixtral 8x7B | 4096 | 32 | 8 | 2 | 176.160.768 | 1.605.636.096 | 46.702.792.704 | 12.879.925.248 | 131.072.000 |
| Qwen3-30B-A3B | 2048 | 48 | 128 | 8 | 4.718.592 | 1.541.093.376 | 30.532.122.624 | 3.353.032.704 | 311.164.928 |
| Qwen3-235B-A22B | 4096 | 94 | 128 | 8 | 18.874.368 | 7.997.238.784 | 235.093.634.560 | 22.190.763.520 | 622.329.856 |
| gpt-oss-20b | 2880 | 24 | 32 | 4 | 24.891.840 | 1.797.824.064 | 20.914.757.184 | 4.187.440.704 | 579.133.440 |
| gpt-oss-120b | 2880 | 36 | 128 | 4 | 24.891.840 | 2.127.557.952 | 116.829.156.672 | 5.711.982.912 | 579.133.440 |
| DeepSeek-V3 (tanpa MTP) | 7168 | 58 | 256 | 8 | 44.040.192 | 17.117.648.384 | 671.026.419.200 | 37.552.297.472 | 926.679.040 |
| Kimi K2 | 7168 | 60 | 384 | 8 | 44.040.192 | 11.722.208.768 | 1.026.408.232.448 | 32.861.500.928 | 1.174.405.120 |
| OLMoE-1B-7B | 2048 | 16 | 64 | 8 | 6.291.456 | 476.710.912 | 6.919.161.856 | 1.282.017.280 | 103.022.592 |
| DeepSeek-V2 | 5120 | 59 | 160 | 6 | 23.592.960 | 13.023.892.480 | 235.741.434.880 | 21.375.800.320 | 524.288.000 |

**Vektor uji.** (1) Mixtral: total 46.702.792.704, aktif 12.879.925.248, porsi 27,58%, bf16 93,4 GB. (2) Qwen3-30B-A3B: aktif 3.353.032.704 (kartu: 3,3B), porsi expert 6,25%. (3) gpt-oss-120b tanpa embedding input: 5.132.849.472 (kartu: 5,1B). (4) DeepSeek-V3: aktif 37.552.297.472 (README 37B); total + MTP 684.489.845.504. (5) Mode bebas E = 64, k = 4, N_bersama 2B, L_moe·N_expert total 96B → total 98B, aktif 8B (contoh mainan R00; harus konsisten).

**Kasus tepi.** k > E → galat; k = E → "dense ber-router" (porsi 100%); E = 1 → dense biasa; masukan negatif → galat. Preset 2026 tanpa hitungan penuh (K3, V4-Pro, Qwen3.8) memakai angka resmi + porsi routed hitung (§2.7) dengan label "sebagian dari kartu model".

### 7.4 `lab-tren-sparsity` — Makin Jarang dari Tahun ke Tahun (2D, aset nyata)

**Tujuan & yang harus disadari.** Porsi aktif turun dari seperempat menjadi beberapa persen dalam ±3 tahun.

**Data.** Sidecar `tabel_moe.baris`: `repo_dibuat`, `porsi_expert_aktif` (k/E dari config), `porsi_param_aktif_resmi` (aktif/total resmi), E, k, lisensi.

**Algoritma.** Scatter waktu (x) × porsi (y, skala log opsional); dua seri: k/E (lingkaran) dan aktif/total (segitiga). Garis tren opsional: median bergerak per kuartal (bukan regresi yang diklaim bermakna).

**Kontrol.** Toggle seri; toggle skala log; filter "flagship ≥ 200B total" vs "semua"; hover → kartu model (E, k, shared, skor, sumber, tanggal repo).

**Vektor uji.** (1) Mixtral 8x7B: 2023-12-01, k/E 0,25, param 0,2762. (2) DeepSeek-V3: 2024-12-25, 0,03125, 0,0551. (3) Kimi K3: 2026-06-13, 0,01786, 0,0371. (4) DeepSeek-V4-Pro: 2026-04-22, 0,015625, 0,0306. (5) GLM-5.4 dan DeepSeek-V4.1-Flash tanpa aktif resmi → hanya titik k/E.

**Kasus tepi.** Model tanpa angka aktif resmi tidak boleh diberi titik param. Tanggal = tanggal repo HF (label wajib di sumbu x).

### 7.5 `lab-spesialisasi` — Apakah Expert Benar-benar Spesialis? (2D, aset nyata)

**Tujuan.** Menilai klaim "expert = spesialis" dengan data routing nyata, termasuk kemungkinan hasilnya lemah.

**Data.** Sidecar `routing_nanowhale.statistik_nyata[layer].matrix` (8 kategori × 4 expert, hitungan pilihan), `statistik_acak` (bobot acak), `uji_permutasi`, `token_per_kategori` (kata Inggris 71, tanda baca/simbol 88, spasi/indentasi 40, angka 49, kata benda 47, kata Indonesia 64, kode 51, kata campuran 9).

**Algoritma.** Heatmap P(expert | kategori) = baris dinormalisasi; NMI dihitung di browser dari matriks: \(P=M/\sum M\), \(I=\sum P\log\frac{P}{P_cP_e}\), NMI = I / H(C). Pembanding: matriks acak dan null permutasi tersimpan.

**Kontrol.** Slider layer 0–7; toggle nyata/acak; toggle "normalisasi per kategori/per expert"; tampilkan NMI dan batas p95 null.

**Vektor uji.** (1) Layer 4 nyata: NMI 0,112; baris angka [0,5; 0; 0; 0,5]; baris tanda baca [0,278; 0,432; 0; 0,29]. (2) Layer 2 nyata: kolom e2 semua 0; kolom e1 = 0,5 untuk semua kategori kecuali kata Inggris 0,493 dan kode 0,49. (3) Layer 1 nyata NMI 0,022 vs acak 0,006. (4) Uji permutasi layer 4: MI 0,221 vs null p95 0,015.

**Kasus tepi.** Kategori dengan < 10 token (kata campuran, 9) diberi tanda "sampel kecil". Teks penutup lab wajib menyebut batas: 4 expert, 419 token, model 110M.

## 8. Spesifikasi gambar, diagram & storyboard video

**G1 — Blok Transformer dengan FFN diganti MoE.** Dua kolom berdampingan: kiri blok dense (RMSNorm → attention → + → RMSNorm → FFN SwiGLU → +), kanan blok MoE dengan kotak FFN diganti: router (kotak kecil ungu) → 8 kotak expert (2 menyala oranye) + 1 shared (abu, selalu menyala) → Σ. Label shape: x (T×d), logit router (T×E), indeks (T×k). Catatan bawah: "attention, norm, embedding dipakai bersama semua token". Diadaptasi dari diagram Switch Transformer (Fedus dkk. 2021, Gambar 2) dan Mixtral (Jiang dkk. 2024, Gambar 1).

**G2 — Router: skor → top-k → bobot → jumlah.** Empat panel kiri-ke-kanan dengan angka contoh §2.2: logit [0,7; 0,5; 0,0; 0,6] → softmax [0,3105; 0,2543; 0,1542; 0,2810] → top-2 {e0, e3}, e1/e2 dicoret → bobot [0,525; 0,475] → y = [0,525; 2,475]. Panel sisipan: versi sigmoid + bias (top-2 berubah menjadi {e2, e0}).

**G3 — Expert collapse dan dua obatnya.** Tiga histogram beban 8 expert: (a) tanpa penyeimbang (preset D seed 7: [0; 0,41; 0,23; 0; 0,30; 0,06; 0; 0], expert mati bertanda ✕); (b) aux loss: rumus α·N·Σ fᵢPᵢ dengan panah gradien menekan expert penuh; (c) bias dinamis: batang bias naik untuk expert kurang beban (rumus b ← b + u·sign(c̄ − c)). Panel kecil keempat: data nyata nanowhale layer 2 (e2 = 0). Diadaptasi dari Wang dkk. 2024 (Gambar 1) untuk panel (c).

**G4 — Shared expert + routed expert.** Kiri: 16 expert besar, top-2 (120 kombinasi). Tengah: 64 expert kecil, top-8 (4.426.165.368 kombinasi). Kanan: + shared expert selalu aktif (garis tebal), routed kecil-kecil menyala 8. Label "compute tetap". Tambahan opsional: LatentMoE (W↓ ke ℓ = 3584, expert, RMSNorm, W↑ ke d = 7168; shared lebar penuh). Diadaptasi dari DeepSeekMoE (Dai dkk. 2024, Gambar 2) dan Kimi K3 (Gambar 2).

**G5 — Memori mengikuti total, komputasi mengikuti aktif.** Dua batang per model (Mixtral 8x7B, Qwen3-30B-A3B, DeepSeek-V3, Kimi K3): batang memori (total, bf16/fp8/FP4 berlapis) dan batang compute per token (2·N_aktif). Contoh angka: DeepSeek-V3 memori 671 GB fp8 vs compute 74 GFLOP; dense 671B = 1.342 GFLOP. Ikon GPU dengan expert yang "tidur" tetapi tetap di memori.

**G6 — Garis waktu MoE 1991–2026.** Sumbu waktu non-linear: 1991 Jacobs dkk. → 1994 HME → 2017 sparsely-gated (ribuan expert di antara LSTM) → 2020 GShard (top-2, tiap FFN kedua) → 2021 Switch (top-1) → 2022 ST-MoE (z-loss) → Des 2023 Mixtral (8 pilih 2) → Jan 2024 DeepSeekMoE (shared + kecil-kecil) → Agu 2024 loss-free → Des 2024 DeepSeek-V3 (256 pilih 8) → 2025 Qwen3, Llama 4, Kimi K2, gpt-oss → Jan 2026 LatentMoE → Apr 2026 DeepSeek-V4 (384 pilih 6, hash) → Jun 2026 Kimi K3 (896 pilih 16). Di bawah tiap titik 2023+: lencana "E pilih k".

**Storyboard `v-router-moe` (±90 detik; satu kalimat melewati router MoE).** Data: kalimat uji 2 ("Kucing itu duduk di atas tikar. Pada tahun 2024, harga naik 15%.") dari `routing_nanowhale.kalimat_uji[1]`.

| Adegan | Durasi | Visual | Teks di layar |
|---|---|---|---|
| 1 | 0–12 dtk | Kalimat muncul, dipecah menjadi token | "Satu kalimat, belasan token. Tiap token berjalan sendiri." |
| 2 | 12–25 | Token "Kucing" masuk blok; FFN membuka menjadi 4 expert + 1 shared | "Di layer MoE, FFN diganti beberapa expert dan sebuah router." |
| 3 | 25–40 | Router menghitung 4 skor (angka nyata layer 0), dua tertinggi menyala | "Router memberi skor; hanya 2 dari 4 expert dijalankan." |
| 4 | 40–52 | Dua aliran dengan ketebalan = bobot; shared selalu menyala; Σ | "Keluaran = jumlah berbobot + shared expert." |
| 5 | 52–68 | Semua token sekaligus; angka "2024" dan "15%" memilih pasangan expert yang berbeda dari kata | "Token berbeda membangunkan expert berbeda; pilihannya berubah di tiap layer." |
| 6 | 68–80 | Zoom out: 384 expert, 6 menyala (DeepSeek-V4-Pro) | "Model 2026: 6 dari 384 expert per token — 1,6%." |
| 7 | 80–90 | Dua batang: memori (semua expert) vs compute (yang menyala) | "Memori mengikuti total. Komputasi mengikuti yang aktif." |

## 9. Kesalahan umum, miskonsepsi & tips debugging

**Miskonsepsi wajib.**
1. *"Tiap expert menangani satu topik, seperti dokter spesialis."* Bukti tandingan: Mixtral §5 tidak menemukan spesialisasi domain; pengukuran nanowhale menunjukkan spesialisasi lemah (NMI ≤ 0,11) dan berbasis jenis token (angka, tanda baca), dan router acak pun memberi pola per token. Pilihan berubah antar layer.
2. *"Model 1 triliun parameter butuh komputasi 1 triliun parameter per token."* Kimi K2: 1T total, 32B aktif; compute ≈ 2·32B FLOP per token.
3. *"MoE menghemat memori."* Semua expert harus dimuat; memori mengikuti total (DeepSeek-V3 fp8 ±671 GB walau aktif 37B). Yang dihemat compute dan bandwidth per token.
4. *"MoE sama dengan ensemble."* Pemilihan per token per layer di dalam satu jaringan; expert tidak punya embedding/attention sendiri dan dilatih bersama.

**Kesalahan hitung dan baca.**
- Membaca "8x7B" sebagai 56B (benar: 46,7B).
- Lupa router dan bias koreksi (kecil, tetapi membuat hitungan tidak cocok persis).
- Lupa layer dense awal (`first_k_dense_replace`) atau MoE berselang (Llama 4 Maverick).
- Membandingkan angka aktif lintas vendor tanpa melihat konvensi embedding.
- Menghitung modul MTP sebagai bagian model utama (DeepSeek-V3 671B vs 685B).
- Mengira k/E = porsi parameter aktif (Mixtral: k/E 25%, parameter 27,6% karena bagian bersama).

**Kesalahan implementasi (tips debugging).**
- Bias penyeimbang ikut masuk bobot gating → keluaran bergeser; bias hanya untuk Top-k.
- Bias didefinisikan sebagai `nn.Parameter` tanpa aturan pembaruan → tidak pernah berubah (kasus nanowhale: semua 0). Periksa `gate.bias` checkpoint: bila nol semua, model dilatih tanpa penyeimbang bias.
- Top-1 dengan normalisasi ulang → bobot selalu 1, router tidak belajar.
- Aux loss dihitung per micro-batch kecil → memaksa keseimbangan per sekuens (lihat 2501.11873).
- Softmax router di bf16 → tidak stabil; hitung router di float32 (praktik transformers & ST-MoE).
- Statistik beban: ukur porsi pilihan (count/(T·k)), bukan porsi token; untuk top-2 satu token dihitung dua kali.
- `output_router_logits` tidak dinyalakan → `aux_loss` None di transformers.
- Memuat nanowhale dengan kelas native → loss ±11,6 (R17); periksa loss teks sederhana (< 4) sebelum mengekstrak routing.
- Mencetak token BPE di Windows → `PYTHONIOENCODING=utf-8` (FACTS §1); di mode `python -I` variabel itu diabaikan, pakai `sys.stdout.reconfigure(encoding="utf-8")`.

## 10. Bank soal kuis

1. Layer MoE punya E = 8 expert, top-2. Logit router satu token [0,7; 0,5; 0,0; 0,6; −1; −1; −1; −1]. Expert mana yang dijalankan?
   - A) e0 dan e1 · B) e0 dan e3 · C) semua expert dengan bobot softmax · D) e3 saja
   - Jawaban: 1 (B). Dua logit tertinggi 0,7 (e0) dan 0,6 (e3); expert lain tidak dihitung.
2. Pada soal 1, bobot ternormalisasi e0 (dua angka desimal) adalah …
   - A) 0,31 · B) 0,50 · C) 0,53 · D) 0,70
   - Jawaban: 2 (C). softmax([0,7; 0,6]) = [0,525; 0,475].
3. Satu expert SwiGLU dengan d = 4096 dan f = 14336 punya berapa parameter?
   - A) 58.720.256 · B) 117.440.512 · C) 176.160.768 · D) 234.881.024
   - Jawaban: 2 (C). 3·4096·14336 = 176.160.768 (gate, up, down).
4. Qwen3-30B-A3B: 48 layer MoE, 128 expert, k = 8, N_expert = 4.718.592, N_bersama = 1.541.093.376. Parameter aktif?
   - A) 3,35B · B) 3,04B · C) 30,5B · D) 1,81B
   - Jawaban: 0 (A). 1.541.093.376 + 48·8·4.718.592 = 3.353.032.704 (kartu: 3,3B).
5. Aux loss Switch (α = 1, N = 4) untuk f = [1; 0; 0; 0] dan P = [0,7; 0,1; 0,1; 0,1] bernilai …
   - A) 0,7 · B) 1,0 · C) 2,8 · D) 4,0
   - Jawaban: 2 (C). 4·(1·0,7) = 2,8; nilai seimbang = 1.
6. Mengapa aux loss Switch dikalikan N?
   - A) Agar gradien f terdiferensialkan · B) Agar nilai seimbang tetap 1 berapa pun jumlah expert · C) Agar router memilih lebih banyak expert · D) Agar loss selalu negatif
   - Jawaban: 1 (B). Saat seragam Σ fᵢPᵢ = 1/N; dikali N menjadi 1.
7. Pada penyeimbangan tanpa aux loss (DeepSeek-V3), bias per expert dipakai untuk …
   - A) memilih expert (Top-k) saja, bobot tetap dari skor asli · B) mengalikan keluaran expert · C) menambah loss · D) menggantikan router
   - Jawaban: 0 (A). Bias menggeser pemilihan; gating value tetap dari skor asli (paper V3).
8. Beban empat expert [50; 30; 15; 5], u = 0,001. Bias e3 setelah satu langkah (dari 0)?
   - A) −0,001 · B) 0 · C) +0,001 · D) +0,020
   - Jawaban: 2 (C). c̄ = 25 > 5 → sign(+) → +u.
9. Model "Mixtral-8x7B" menyimpan berapa parameter?
   - A) 56B · B) 46,7B · C) 12,9B · D) 7B
   - Jawaban: 1 (B). Attention, embedding, norm dipakai bersama; total 46.702.792.704.
10. Pernyataan mana yang paling tepat tentang serving MoE?
   - A) Memori mengikuti parameter aktif · B) Memori mengikuti parameter total, compute per token mengikuti aktif · C) MoE tidak butuh memori untuk expert yang tidak dipilih · D) Compute mengikuti total
   - Jawaban: 1 (B). Expert mana pun bisa dipilih token berikutnya, jadi semuanya harus dimuat.
11. Kimi K3 mengaktifkan 16 dari 896 expert routed. Porsi expert aktif ≈ …
   - A) 0,18% · B) 1,8% · C) 3,7% · D) 18%
   - Jawaban: 1 (B). 16/896 = 1,79%; 3,7% adalah porsi parameter aktif (104B/2,8T).
12. Pengukuran routing nanowhale memberi NMI kategori-token × expert maksimal 0,112, di atas batas acak. Kesimpulan yang tepat?
   - A) Tiap expert menguasai satu topik · B) Ada spesialisasi lemah berbasis jenis token, bukan topik · C) Routing murni acak · D) Expert tidak terpakai
   - Jawaban: 1 (B). Keterkaitan nyata tetapi kecil; terkuat pada angka dan tanda baca.
13. Batch berisi B token di Qwen3-30B-A3B (k/E = 1/16), routing dianggap acak seragam. Untuk B = 16, perkiraan expert yang terpakai di satu layer?
   - A) 8 · B) 16 · C) ±82 · D) 128
   - Jawaban: 2 (C). 128·[1 − (15/16)^16] = 128·(1 − 0,356) ≈ 82,4.

## 11. Latihan & rancangan kode pendamping

**Latihan.**
1. *Cocokkan persis.* Ambil `config.json` OLMoE-1B-7B dan hitung total sampai sama dengan 6.919.161.856. Petunjuk: QK-norm atas seluruh proyeksi. Lalu hitung aktif dengan dan tanpa embedding, dan bandingkan dengan "1B aktif" di kartu.
2. *Router dengan tangan.* Untuk x = [2; −1] dan \(W_r\) §2.2, hitung skor softmax, top-2, bobot, dan ulangi dengan sigmoid + bias b = [0; 0,3; 0; 0]. Apakah pilihan berubah? Apakah bobot berubah?
3. *Collapse sendiri.* Jalankan `project/llm_mini/moe.py` pada data klaster mainan selama ≤ 60 detik dengan `balance="none"`, `"aux"`, `"bias"`; catat statistik beban dan MaxVio. Ini smoke test, bukan training sungguhan.

**`code/moe_dari_nol.py`** — `[dijalankan]`. Tujuan: contoh angka modul (§2.2, §2.4). Antarmuka: fungsi `router(x, Wr, k, skor="softmax"|"sigmoid", bias=None)` → (indeks, bobot); `moe_forward(x, Wr, experts, k)`; `switch_aux(probs, k)`; `z_loss(logits)`; `lossfree_update(bias, load, u)`. Keluaran harus sama dengan vektor uji sidecar `vektor_uji` (y = [0,525; 2,475]; aux 1,0/1,8/2,8; z-loss 3,0404/100,0027/121,003; bias [−0,001; −0,001; 0,001; 0,001]).

**`code/hitung_aktif.py`** — `[dijalankan]`. Tujuan: total dan aktif dari config resmi, dicocokkan dengan `safetensors.total`. Antarmuka: `python code/hitung_aktif.py <repo> [...]` → baris per model: total, selisih vs metadata, aktif (+emb/−emb), porsi. Dukung tipe pada §4.2. Membaca config dari cache lokal bila ada (`konfig-model`) atau dari URL raw HF. Keluaran yang diharapkan: selisih 0 untuk 13 model §0.4.

**`code/ekstrak_routing.py`** — `[dijalankan]`. Tujuan: inferensi CPU nanowhale-100m (rev terkunci `6a3bed5…`, ±441 MB, Apache-2.0) → artefak routing. Antarmuka: forward pass tulis-ulang sendiri (§4.4; tanpa `trust_remote_code`), cek loss teks contoh (≈ 2,95), lalu tulis JSON `{kalimat_uji, kalimat_uji_acak, statistik_nyata, statistik_acak, uji_permutasi}`. Waktu ±8 detik + muat bobot; RAM ±1 GB. Kalimat uji (ditulis sendiri, bebas lisensi): "The cat sat on the mat. In 2024, the price rose by 15%." · "Kucing itu duduk di atas tikar. Pada tahun 2024, harga naik 15%." · "def tambah(a, b):\n    return a + b  # jumlah" · "Jalankan pip install torch==2.16 lalu print(3 * 7) menghasilkan 21." Ukuran artefak 57.761 byte.

**`code/moe_mini_introspeksi.py`** — `[introspeksi]`. Tujuan: model MoE mini acak dari config (Mixtral, Qwen3-MoE, DeepSeek-V3, gpt-oss) → cetak nama kelas router/expert, shape bobot (`gate_up_proj` (E, 2f, d)), `router_logits` per layer, `aux_loss`, dan sumber `forward` router. Keluaran yang diharapkan: tabel §4.3.

**`project/llm_mini/moe.py`** (pemilik M19) — `[smoke]`. Rancangan:
```python
class MoE(nn.Module):
    def __init__(self, d, f, n_experts, k, n_shared=0, score="softmax", balance="aux",   # "none" | "aux" | "bias"
                 aux_coef=0.01, z_coef=0.0, bias_rate=1e-3, norm_topk=True): ...
    def forward(self, x):            # x: (B, T, d) -> y: (B, T, d); simpan self.last_stats
        ...
    def aux_loss(self): ...          # α·E·Σ f_i P_i (f dari top-k, dibagi T·k) + z-loss opsional
    @torch.no_grad()
    def update_bias(self): ...       # b += u·sign(mean(load) − load); dipanggil sesudah optimizer.step()
    def load_stats(self): ...        # {"load": tensor(E), "maxvio": float, "dead": int}
```
Expert disimpan sebagai tensor gabungan `w_gate_up` (E, d, 2f) dan `w_down` (E, f, d) supaya mudah dibandingkan dengan `MixtralExperts`; bias pemilihan sebagai buffer (bukan parameter) agar tidak tersentuh optimizer. Smoke test (`project/tests/` milik modul lain; cukup blok `if __name__ == "__main__":`): d = 32, E = 8, k = 2, data klaster mainan, ≤ 60 detik, cetak loss awal/akhir dan `load_stats()` untuk ketiga mode. Integrasi: blok di `blocks.py` (M12) bisa memanggil `MoE` sebagai pengganti `SwiGLU` melalui flag config.

## 12. Video YouTube terverifikasi

Semua diverifikasi `tools/yt-verify.mjs` pada 24 Des 2026 (oEmbed 200, playability OK).

| ID | Judul persis | Kanal | Durasi | Tanggal | Bahasa | Bagian | Alasan cocok | Bukti |
|---|---|---|---|---|---|---|---|---|
| sOPDGQjFcuM | A Visual Guide to Mixture of Experts (MoE) in LLMs | Maarten Grootendorst | 19:44 | 2024-11-18 | Inggris | `s-router`, `s-load-balancing`, `s-total-vs-aktif` | visual router, top-k, aux loss, kapasitas, hitung parameter Mixtral | chapter 3:05 The Router · 5:35 Load Balancing · 7:48 Auxiliary Loss · 9:23 Expert Capacity · 10:40 Counting Parameters with Mixtral |
| LPv1KfUXLCo | Stanford CS336 Language Modeling from Scratch \| Spring 2025 \| Lecture 4: Mixture of experts | Stanford Online | 1:22:04 | 2025-04-24 | Inggris | seluruh modul (pendalaman) | kuliah universitas khusus MoE | judul; **tidak bisa di-embed** (embeddable false) → tautan saja |
| U8J32Z3qV8s | Stanford CS25: V1 I Mixture of Experts (MoE) paradigm and the Switch Transformer | Stanford Online | 1:05:44 | 2022-07-14 | Inggris | `s-gagasan`, `s-load-balancing` | konteks era Switch/sparse expert | deskripsi: "sparsely-activated model … constant computational cost" |
| RcJ1YXHLv5o | Stanford CS25: V4 I Demystifying Mixtral of Experts | Stanford Online | 1:04:32 | 2024-05-16 | Inggris | `s-gagasan`, `s-spesialisasi` | pembicara Albert Jiang (Mistral AI), penulis pertama paper Mixtral | deskripsi: "Speaker: Albert Jiang, Mistral AI / University of Cambridge" |
| KnSIZ83iPKs | How DeepSeek rewrote Mixture of Experts (MoE)? | Vizuara | 53:48 | 2025-05-11 | Inggris | `s-load-balancing`, `s-shared-expert` | loss-free balancing, shared expert isolation, fine-grained segmentation | deskripsi menyebut ketiganya |
| UiX8K-xBUpE | Mistral / Mixtral Explained: Sliding Window Attention, Sparse Mixture of Experts, Rolling Buffer | Umar Jamil | 1:26:21 | 2023-12-26 | Inggris | `s-router` | penjelasan + kode SMoE Mixtral | chapter 00:57:00 Sparse Mixture of Experts (SMoE) |

Lolos verifikasi tetapi tidak dipilih: `8V1p30vtTuI` "Mixture of Experts (MoE) Explained: Routing and Load Balancing" (Softmaxedd, 9:32, 2026-10-14; isi sangat sesuai tetapi kanal kecil, 232 tayangan) dan `pGn7h86V230` "DeepSeek-V3: Architecture and Design" (YanAITalk, 48:07, chapter 13:00 DeepSeek MoE).

## 13. Referensi

**Paper (metadata dicek lewat arXiv API 24 Des 2026; [dicek] = isi relevan dibuka).**
- Jacobs, Jordan, Nowlan, Hinton (1991). Adaptive Mixtures of Local Experts. *Neural Computation* 3(1):79–87. https://doi.org/10.1162/neco.1991.3.1.79 (dicek R01)
- Jordan & Jacobs (1994). Hierarchical Mixtures of Experts and the EM Algorithm. *Neural Computation* 6(2). https://doi.org/10.1162/neco.1994.6.2.181
- Shazeer, Mirhoseini, Maziarz, Davis dkk. (2017). Outrageously Large Neural Networks: The Sparsely-Gated Mixture-of-Experts Layer. https://arxiv.org/abs/1701.06538 [dicek]
- Lepikhin, Lee, Xu, Chen dkk. (2020). GShard: Scaling Giant Models with Conditional Computation and Automatic Sharding. https://arxiv.org/abs/2006.16668 [dicek]
- Fedus, Zoph, Shazeer (2021). Switch Transformers: Scaling to Trillion Parameter Models with Simple and Efficient Sparsity. https://arxiv.org/abs/2101.03961 [dicek]
- Zoph, Bello, Kumar, Du dkk. (2022). ST-MoE: Designing Stable and Transferable Sparse Expert Models. https://arxiv.org/abs/2202.08906 [dicek]
- Fedus, Dean, Zoph (2022). A Review of Sparse Expert Models in Deep Learning. https://arxiv.org/abs/2209.01667 (metadata)
- Jiang, Sablayrolles, Roux, Mensch dkk. (2024). Mixtral of Experts. https://arxiv.org/abs/2401.04088 [dicek]
- Dai, Deng, Zhao, Xu dkk. (2024). DeepSeekMoE: Towards Ultimate Expert Specialization in Mixture-of-Experts Language Models. https://arxiv.org/abs/2401.06066 [dicek]
- Xue, Zheng, Fu, Ni dkk. (2024). OpenMoE: An Early Effort on Open Mixture-of-Experts Language Models. https://arxiv.org/abs/2402.01739 (metadata)
- DeepSeek-AI (2024). DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model. https://arxiv.org/abs/2405.04434 (metadata)
- Wang, Gao, Zhao, Sun dkk. (2024). Auxiliary-Loss-Free Load Balancing Strategy for Mixture-of-Experts. https://arxiv.org/abs/2408.15664 [dicek]
- Muennighoff, Soldaini, Groeneveld, Lo dkk. (2024). OLMoE: Open Mixture-of-Experts Language Models. https://arxiv.org/abs/2409.02060 [dicek]
- DeepSeek-AI (2024). DeepSeek-V3 Technical Report. https://arxiv.org/abs/2412.19437 [dicek]
- Qiu, Huang, Zheng, Wen dkk. (2025). Demons in the Detail: On Implementing Load Balancing Loss for Training Specialized Mixture-of-Expert Models. https://arxiv.org/abs/2501.11873 [dicek]
- Yang dkk. (2025). Qwen3 Technical Report. https://arxiv.org/abs/2505.09388 (metadata)
- Kimi Team (2025). Kimi K2: Open Agentic Intelligence. https://arxiv.org/abs/2507.20534 (metadata)
- OpenAI (2025). gpt-oss-120b & gpt-oss-20b Model Card. https://arxiv.org/abs/2508.10925 (metadata)
- Elango, Bhatia, Waleffe dkk. (NVIDIA, 2026). LatentMoE: Toward Optimal Accuracy per FLOP and Parameter in Mixture of Experts. https://arxiv.org/abs/2601.18089 (metadata; dikutip paper K3)
- DeepSeek-AI (2026). DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence. https://arxiv.org/abs/2606.19348 (metadata; isi via R16)
- Kimi Team (2026). Kimi K3: Open Frontier Intelligence. https://arxiv.org/abs/2607.24653 [dicek §2.3]

**Kartu model, config, metadata (dibuka 24 Des 2026) [dicek].**
- https://huggingface.co/mistralai/Mixtral-8x7B-v0.1 · https://huggingface.co/Qwen/Qwen3-30B-A3B · https://huggingface.co/deepseek-ai/DeepSeek-V3 · https://huggingface.co/openai/gpt-oss-120b · https://huggingface.co/moonshotai/Kimi-K2-Instruct · https://huggingface.co/moonshotai/Kimi-K3 · https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro · https://huggingface.co/Qwen/Qwen4-35B-A3B · https://huggingface.co/mistralai/Mistral-Large-4-1T-A52B · https://huggingface.co/zai-org/GLM-4.5 · https://huggingface.co/HuggingFaceTB/nanowhale-100m [dicek]
- Pola config dan metadata untuk 34 repo di sidecar: `https://huggingface.co/<repo>/raw/main/config.json`, `https://huggingface.co/api/models/<repo>` [dicek]
- Kode nanowhale rev 6a3bed5: https://huggingface.co/HuggingFaceTB/nanowhale-100m/raw/6a3bed5ff8f3ffa23238e146caa003191e6f3c0a/modeling_deepseek_v4.py [dicek]
- transformers 5.27.1 terpasang: `transformers/models/{mixtral,qwen3_moe,deepseek_v3,deepseek_v4,gpt_oss,kimi_linear,gemma4,qwen4_moe,minimax_m3_vl,mistral_large4}` (introspeksi) [dicek]
- Ringkasan dokumentasi: https://huggingface.co/docs/transformers/model_doc/mixtral (tidak dibuka; signature dari introspeksi)

**Cara membaca paper terpenting.**
- *Switch Transformer (2101.03961).* Baca §2.1–2.2 (routing top-1, kapasitas Eq. 3, aux loss Eq. 4–6) dan Gambar 3. Lewati bagian distilasi dan skala T5 bila waktu terbatas. Pertanyaan saat membaca: mengapa f tidak terdiferensialkan tetapi loss tetap bekerja?
- *Mixtral (2401.04088).* Pendek. §2.1 (rumus gating, SwiGLU, K = 2) dan §5 Routing analysis adalah bahan utama modul; perhatikan bahwa hasilnya negatif untuk spesialisasi domain.
- *DeepSeekMoE (2401.06066).* §3.1–3.3: fine-grained segmentation, shared expert isolation, balance loss tingkat expert dan device. Bandingkan dengan tabel config §4.5.
- *Loss-free balancing (2408.15664).* Algoritma 1 dan Gambar 4 (efek u). Perhatikan alasan kausalitas: bias dihitung dari batch sebelumnya.
- *DeepSeek-V3 (2412.19437) §2.1.2 + §4.2.* Sigmoid + normalisasi, bias γ, loss per sekuens α, node-limited routing, no token-dropping. Ini resep yang diwarisi Kimi, GLM, MiniMax.

## 14. Glosarium modul

- **Mixture of Experts**: arsitektur yang menyimpan banyak sub-jaringan (expert) dan memakai router untuk memilih sebagian kecil per input; di LLM menggantikan FFN di blok Transformer.
- **Expert**: satu sub-jaringan di layer MoE, biasanya FFN SwiGLU dengan bobot sendiri; bukan model mandiri.
- **Router**: lapisan linear kecil (\(E\times d\)) yang memberi skor setiap expert untuk setiap token, lalu memilih top-k; disebut juga gate.
- **Top-k routing**: aturan memilih k expert berskor tertinggi per token dan menjalankan hanya mereka.
- **Load balancing loss**: loss tambahan (mis. α·N·Σ fᵢPᵢ gaya Switch) yang mendorong token tersebar merata ke semua expert.
- **Loss-free balancing**: penyeimbangan tanpa loss tambahan: bias per expert ditambahkan ke skor untuk pemilihan dan diperbarui sesudah tiap langkah menurut beban (u·sign(c̄ − cᵢ)).
- **Shared expert**: expert yang selalu dijalankan untuk setiap token di samping expert routed, menampung pengetahuan umum.
- **Routed expert**: expert yang hanya dijalankan bila dipilih router.
- **Expert collapse**: keadaan ketika router hanya memakai sebagian kecil expert dan expert lain hampir tidak pernah terpilih (mati), biasanya akibat lingkaran "rich get richer".
- **MoE sangat jarang**: MoE dengan ratusan expert per layer dan porsi aktif beberapa persen (k/E ≲ 3%), bentuk flagship terbuka 2025–2026.
- **LatentMoE**: varian MoE yang memproyeksikan token ke dimensi laten ℓ < d sebelum diproses expert routed dan memproyeksikan balik sesudahnya (NVIDIA 2026; Kimi K3 ℓ = 3584).
- **Conditional computation**: prinsip bahwa bagian jaringan yang dihitung bergantung pada input, sehingga kapasitas bisa tumbuh tanpa compute per token ikut tumbuh.
- **Capacity factor**: pengali yang menentukan jumlah slot token per expert (token per batch / E × factor); token berlebih dibuang dari layer itu.
- **Token dropping**: token yang tidak diproses expert karena kapasitas penuh dan hanya diteruskan lewat residual.
- **Router z-loss**: loss \(\frac1B\sum(\log\sum e^{x})^2\) yang menekan besar logit router demi stabilitas (ST-MoE).
- **Fine-grained expert**: expert berukuran kecil dalam jumlah banyak, dengan k lebih besar pada compute yang sama (DeepSeekMoE).
- **Node-limited routing**: pembatasan agar token hanya dikirim ke expert di sejumlah kecil node/grup (DeepSeek-V3 M = 4).
- **Hash routing**: pemilihan expert dengan tabel tetap berdasarkan ID token, bukan skor router (DeepSeek-V4, 3 layer awal).
- **Quantile Balancing**: penyeimbang Kimi K3 yang menetapkan bias tiap expert dari kuantil margin skor sehingga beban target tercapai.
- **MaxVio**: ukuran ketimpangan beban \((\max_i \text{Load}_i-\overline{\text{Load}})/\overline{\text{Load}}\).
- **Parameter aktif**: istilah milik M00; di modul ini: parameter yang dipakai per token = bagian bersama + k expert routed (+ shared).

## 15. Catatan ketidakpastian & koreksi

**Belum terverifikasi atau sengaja tidak ditulis sebagai fakta.**
1. Alasan resmi nilai `routed_scaling_factor` (2,5; 1,5; 2,827) dan alasan layer awal dense: tidak dibaca dari paper.
2. Gemma 4 26B-A4B: **terjawab saat verifikasi** — `Gemma4TextDecoderLayer.forward` (transformers 5.27.1) menjalankan MLP padat (`intermediate_size` 2112) paralel dengan blok MoE dan menjumlahkan keduanya bila `enable_moe_block` (§2.5). Yang belum dicek: berapa bagian dari 3,8B aktif yang berasal dari cabang padat.
3. GLM-4.5, Mistral Large 4, Nemotron Cascade-3, Llama 4: jenis skor router dan metode penyeimbang tidak dicek (kolom "—"/"tidak dicek" di sidecar).
4. Qwen3: klaim "global-batch load balancing loss" di laporan teknis Qwen3 berasal dari pramuka S2 dan tidak dibuka ulang; yang dicek hanya paper 2501.11873.
5. OLMoE: angka 1,3B aktif / 6,9B total dari ingatan paper (tidak dibuka); kartu menyebut "1B active and 7B total"; hitungan kami 1,282B / 6,919B.
6. OpenMoE "routing ditentukan ID token": paper tidak dibuka; hanya metadata. Hash Layers (Roller dkk. 2021) disebut tanpa membuka paper dan tanpa arXiv ID.
7. GLM-5.4 dan DeepSeek-V4.1-Flash-1214: parameter aktif tidak dinyatakan di kartu; jangan diberi titik di lab tren.
8. Selisih Kimi K2 3.416 parameter antara hitungan dan metadata tidak diselidiki (≈ 3·10⁻⁹ relatif).
9. Perkiraan ukuran bobot Kimi K3 (±1,56 TB) dan gpt-oss-120b (±65 GB) memakai asumsi MXFP4 = 4,25 bit per nilai (blok 32 + skala 8 bit); spesifikasi format tidak dibuka di riset ini (M38).
10. Simulasi `lab-load-balancing`: pola stabil, angka per seed bisa berbeda di JS. Mode bias dengan skor softmax kurang efektif dalam mainan ini.
11. nanowhale: kesimpulan "dilatih tanpa penyeimbang" disimpulkan dari bias nol + kode; repositori training `github.com/huggingface/nanowhale` tidak dibuka.
12. LatentMoE: afiliasi NVIDIA disimpulkan dari nama penulis (Patwary, Shoeybi, Rouhani) di daftar pustaka paper K3; halaman arXiv 2601.18089 hanya dicek judul dan tanggalnya.

**Koreksi terhadap spesifikasi, FACTS, dan catatan pramuka.**
1. **Spesifikasi `lab-router-3d`:** model publik kecil yang layak (nanowhale-100m) hanya punya 4 expert dengan top-2 (k/E = 50%). Lab tetap bernilai untuk melihat routing nyata, tetapi "sebagian kecil jaringan" harus ditunjukkan lewat panel skala model nyata. Model MoE publik lain ≤ 600 MB tidak ditemukan; Granite 3.1 1B-A400M (32 expert) 2,67 GB bf16 dan OLMoE 6,9B melebihi anggaran unduhan.
2. **Resep `nanowhale-artefak` (R17 §15 butir 2) kini terpecahkan tanpa kode jarak jauh:** forward pass tulis-ulang sendiri memberi loss 2,95 vs 11,62 kelas native. Usul untuk orchestrator: M17 bisa memakai skrip yang sama untuk K (= V) dan peta attention.
3. **Pramuka S2 §2B:** Llama 4 "shared: lihat §9" → dengan asumsi 1 shared expert berukuran sama per layer MoE, hitungan Scout dan Maverick menyisakan selisih identik 871.932.416 (konsisten dengan encoder vision); "Gemma 4 shared: cabang dense paralel" kini terkonfirmasi dari kode (MLP padat yang selalu aktif, bukan shared expert menurut config; §2.5). Kimi K2 aktif = 32B kini dicek di kartu model.
4. **Pramuka S2 §3C** "gpt-oss-20b 3,61B aktif (attention + 4 expert + router + unembedding)": benar; konvensi OpenAI = tanpa embedding input (5,133B untuk 120b cocok persis).
5. **FACTS §4/R01:** "Porsi parameter aktif Qwen3.8 3,9% (aktif dari nama repo)" kini didukung kartu model ("2.4T in total and 95B activated") → 3,96%.
6. **Spesifikasi deliverable 1 meminta "jenis skor router dan metode penyeimbang" untuk ≥ 14 model:** untuk sebagian model 2025–2026 nilai itu tidak dipublikasikan; sidecar menulis "tidak diungkap"/"tidak dicek" alih-alih menebak.
7. Istilah "LatentMoE" berasal dari NVIDIA (2601.18089), bukan Moonshot; Kimi K3 menyebut variannya "Stable LatentMoE".

**Koreksi dari build M19 (25 Des 2026, dicatat orchestrator).**
- Korpus routing nanowhale berisi **20 kalimat**, bukan 22 (§2.10, §4.4); jumlah token tetap 419. Aset `nanowhale-artefak`, `code/ekstrak_routing.py`, dan halaman memakai 20.
- GLM-4.5 cocok persis dengan `safetensors.total` (358.337.791.296) bila bias koreksi F32 dan modul MTP (termasuk salinan embedding dan head) ikut dihitung, jadi **14 model** cocok persis, bukan 13 (§0.4). Sidecar `tabel_moe` masih menulis `cocok_safetensors: false` untuk baris ini.
- Aturan kategori token (§2.10, dan aset `nanowhale-artefak`) menggabungkan token BPE berawalan spasi dengan kata sebelumnya, sehingga "kata benda" kurang terhitung (47 token; aturan diperbaiki: 97). NMI dengan aturan diperbaiki 0,022–0,125 (layer 4: 0,125, bukan 0,112); kesimpulan tetap. Aturan perbaikan: `modules/m19-mixture-of-experts/code/cek_kategori.py`.
- Angka Mixtral 8x7B 46,7B / 12,9B dan porsi 27,6% adalah **hitungan** dari `config.json` (cocok persis dengan `safetensors.total`); paper arXiv 2401.04088 menulis 47B / 13B. Field sidecar `porsi_param_aktif_resmi` untuk baris Mixtral berisi hitungan itu. Halaman memberi label demikian; preset kalkulator memakai 47 / 13 sebagai angka resmi.

### Log verifikasi (24 December 2026)

Verifikator independen. Sumber dibuka ulang pada 24 Des 2026; angka dihitung ulang dengan Python (`.work/scratch/verifikasi-M19/`). Tidak ada training; simulasi mainan lab hanya diimpor dan dijalankan ±1 detik per run tanpa menulis berkas.

| # | Klaim | Verdikt | Sumber | Perubahan |
|---|---|---|---|---|
| 1 | arXiv ID, tanggal v1, dan penulis 19 paper di §13 (termasuk LatentMoE 2601.18089, 26 Jan 2026, Elango dkk.; DeepSeek-V4 2606.19348, v1 2026-04-26; Kimi K3 2607.24653, 27 Jul 2026; Demons 2501.11873, 21 Jan 2025) | benar | arXiv API | — |
| 2 | Switch: α = 10⁻², sapuan 10⁻¹–10⁻⁵, token terbuang biasanya < 1%, dikali N agar loss konstan | benar | ar5iv 2101.03961 §2.2 | — |
| 3 | ST-MoE: c_z = 0,001; L = L_CE + c_B·L_B + c_z·L_z | benar | ar5iv 2202.08906 | — |
| 4 | Loss-free: u = 0,001 terbaik; 0,0001 lambat; 0,01 berfluktuasi; baseline α = 0,001 | benar | arxiv.org/html/2408.15664 §4.3 | — |
| 5 | DeepSeek-V3: γ = 0,001 untuk 14,3T token lalu 0 untuk 500B; α = 0,0001; ≤ 4 node; expert routed di 64 GPU / 8 node; NVLink 160 GB/s vs IB 50 GB/s; no token-dropping | benar | arxiv.org/html/2412.19437 | — |
| 6 | Mixtral: 47B / 13B aktif; `self`, `Question`, indentasi, token berurutan; "applied independently per token" | benar | arxiv.org/html/2401.04088 | — |
| 7 | `safetensors.total`, `createdAt`, lisensi, E, k, shared, dim expert untuk 29 repo tabel + nanowhale-100m (Apache-2.0, sha 6a3bed5, 110.369.621 parameter) | benar | API + config.json HF | — |
| 8 | Hitungan total/aktif Mixtral, Qwen3-30B-A3B (per layer dan seluruh model), DeepSeek-V3 (671.026.419.200 + MTP 13.463.426.304), 9 preset kalkulator | benar (dihitung ulang) | Python | — |
| 9 | Dtype expert: Kimi K3 `U8` = 92 × 896 × 3·3584·3072 (97,9%); DeepSeek-V4-Pro `I8` (98,4%); V4-Flash `I8`; gpt-oss-120b `U8` | benar | API HF + Python | — |
| 10 | Kimi K3: 2,8T / 104B, 16 dari 896 expert, "approximate 2.5× improvement" | benar | kartu model | — |
| 11 | Kimi K3: Eq. 11 (RMSNorm sebelum W↑), SiTU-GLU β₁ = 4, β₂ = 25, Quantile Balancing §2.3.3; config `top_k` 50, `use_grouped_topk`, `moe_renormalize` | benar | arxiv.org/html/2607.24653, config.json | — |
| 12 | DeepSeek-V4-Pro 1,6T / 49B, V4-Flash 284B / 13B, catatan "MoE expert parameters use FP4 precision; most other parameters use FP8" | benar | README | — |
| 13 | Qwen3.8: "2.4T in total and 95B activated", "10 Routed + 1 Shared" | benar | kartu model | — |
| 14 | Qwen4-35B-A3B: 35B / 3B + 20B n-gram embedding + 2B MTP | benar; tetapi kartu Qwen4 menulis "8 Routed + 1 Shared", bukan "10 Routed + 1 Shared" seperti tersirat di §2.5 | kartu model | §2.5 diperjelas |
| 15 | Mistral Large 4: 49B aktif, 52B termasuk embedding + layer keluaran | benar | kartu model | — |
| 16 | Gemma 4 26B-A4B 25,2B / 3,8B; MiniMax-M3 ~428B / ~23B; Step-5 600B / 27B, TEP4/DEP4, `--moe-backend`; Nemotron Cascade-3 31.577.937.344 total, ±3B aktif dari nama, 23 Mamba / 23 MoE / 6 attention | benar | kartu model | — |
| 17 | Gemma 4: MLP 2112 berjalan paralel dengan MoE (sebelumnya "belum diverifikasi") | benar (kini terkonfirmasi) | `Gemma4TextDecoderLayer.forward`, transformers 5.27.1 `[introspeksi]` | §2.5, §3.4, §15 diperbarui |
| 18 | `swiglu_limit` 7 pada Step-5 | salah nama field: Step-5 memakai `swiglu_limits` (daftar per layer, nilai 7,0) dan `swiglu_limits_shared` | config.json Step-5-Preview | §2.8 dikoreksi |
| 19 | Nama field kartu config §4.5 (Step-5 `moe_router_scaling_factor` 3,0, `use_moe_router_bias`, `norm_expert_weight`, `moe_layers_enum`; GLM-5.4/Mistral Large 4 `mlp_layer_types`; Nemotron `hybrid_override_pattern`; Llama 4 `moe_layers`, `intermediate_size_mlp`, `interleave_moe_layer_step`; Qwen `decoder_sparse_step`, `mlp_only_layers`; DeepSeek-V2 `seq_aux`; gpt-oss `modules_to_not_convert`) | benar | config.json | — |
| 20 | DeepSeek-V4.1-Flash-1214 "+Engram"; GLM-5.4 `mxfp8` blok 1×32; kartu GLM-5.4 dan V4.1 tidak menyebut total/aktif | benar (Engram terlihat dari field `engram_*` di config; README V4.1 tidak menyebutnya) | config.json + README | — |
| 21 | transformers 5.27.1: signature `load_balancing_loss_func` dan `MixtralTopKRouter.forward`; Σf = top_k; `scores.gather(1, topk_indices)` setelah memilih dengan bias; `tid2eid`; alias `num_local_experts` → `n_routed_experts`; router gpt-oss ber-bias; semua kelas §4.3 dan kunci `CONFIG_MAPPING` ada; versi torch 2.16.0+cpu, safetensors 0.8.0, numpy 2.5.5 | benar | introspeksi | — |
| 22 | Porsi aktif Qwen1.5-MoE-A2.7B 18,8% | salah pembulatan: 2,7 / 14,316 = 18,86% → 18,9% | Python | §3.4 dikoreksi |
| 23 | Statistik routing nanowhale (NMI, MI, null permutasi, NMI bobot acak, vektor uji `lab-router-3d` dan `lab-spesialisasi`, Σw = 1,5) | benar | sidecar `routing_nanowhale`, dihitung ulang | — |
| 24 | Beban per expert §2.4: layer 1 (0,380 dan 0,096), layer 7 (0,059); §0 "5,9%" | selisih pembulatan terhadap matriks sidecar (838 pilihan): 0,379 dan 0,095; 0,058 (5,8%) | sidecar + Python | §0 dan §2.4 diselaraskan |
| 25 | Preset `lab-load-balancing`: D seed 7 beban akhir [0; 0,406; 0,234; 0; 0,297; 0,062; 0; 0], MSE 0,1945, MSE langkah 0 12,63; D seed 1 6 mati; A/B/C seed 7 | benar (direproduksi) | `sim_lb.simulate` milik riset | — |
| 26 | 8 ID video (6 terpilih + 2 cadangan): judul, kanal, durasi, tanggal; CS336 tidak bisa di-embed | benar | tools/yt-verify.mjs | — |
| 27 | Contoh angka: router 4 expert (softmax, sigmoid, bias), aux 1,0/1,8/2,8, versi HF 3,2/3,6, z-loss 3,0404/100,0027/121,003, C(64,8), C(896,16) ≈ 7,2 × 10³³, ekspektasi expert per batch, memori, FLOP | benar (dihitung ulang) | Python | — |

Tidak dicek ulang dalam verifikasi ini (tetap seperti ditulis peneliti): rincian training nanowhale (5.000 langkah, ±2,6B token), loss 2,9495 forward tulis-ulang (perlu memuat bobot ±441 MB), tafsir selisih Llama 4 871.932.416 sebagai encoder vision, rumus router Gemma 4 di tabel §2.2, judul subbagian OLMoE §5.3–5.4 dan DeepSeekMoE §3.3, kutipan README DeepSeek-V3 "685B".

### Fakta lintas modul
- Hitungan parameter dari config cocok persis dengan `safetensors.total` HF untuk Mixtral-8x7B (46.702.792.704), Mixtral-8x22B (140.620.634.112), Qwen3-30B-A3B (30.532.122.624), Qwen3-235B-A22B (235.093.634.560), gpt-oss-20b (20.914.757.184), gpt-oss-120b (116.829.156.672), OLMoE-1B-7B (6.919.161.856), DeepSeek-V2 (235.741.434.880), DeepSeek-V3 (671.026.419.200 utama + 13.463.426.304 MTP = 684.489.845.504) — config.json + API HF, hitung [mesin], 2026-12-24
- Konvensi "parameter aktif" berbeda: Qwen3-30B-A3B 3,3B dan Mixtral 13B cocok dengan hitungan termasuk embedding; gpt-oss 5,1B/3,6B cocok persis dengan hitungan tanpa embedding input (5,133B/3,608B); Mistral Large 4 menyebut 49B tanpa dan 52B dengan embedding+output — kartu model + hitung [mesin], 2026-12-24
- Metadata HF memisahkan dtype expert routed: Kimi K3 `U8` = 2.722.740.830.208 = 92 × 896 × 3·3584·3072 (97,9% dari total); DeepSeek-V4-Pro `I8` = 62 × 384 × 3·7168·3072; DeepSeek-V4-Flash `I8` = 44 × 256 × 3·4096·2048 — API HF + hitung [mesin], 2026-12-24
- nanowhale-100m (rev 6a3bed5): semua `gate.bias` di 8 layer bernilai 0 dan kode tidak punya aux loss; pada 419 token uji, layer 2 expert #2 tidak pernah terpilih dan expert #1 dipilih 99,5% token — inferensi CPU dengan forward tulis-ulang (loss 2,95) [mesin], 2026-12-24
- Forward pass nanowhale tulis-ulang sendiri dari `modeling_deepseek_v4.py` rev 6a3bed5 (tanpa trust_remote_code) memberi loss 2,9495 pada teks contoh R17, vs 11,62 kelas native transformers 5.27.1 — [mesin], 2026-12-24
- DeepSeek-V3: bias update speed γ = 0,001 untuk 14,3T token pertama lalu 0; loss seimbang per sekuens α = 0,0001; token dikirim ke ≤ 4 node; expert routed per layer di 64 GPU / 8 node — arXiv 2412.19437 §2.1.2 dan §4.2, 2026-12-24
- Loss-free balancing: b_i ← b_i + u·sign(c̄ − c_i), u = 0,001 (0,0001 terlalu lambat, 0,01 berfluktuasi) — arXiv 2408.15664, 2026-12-24
- Switch Transformer: aux loss α·N·Σ fᵢPᵢ dengan α = 10⁻²; expert capacity = (token per batch / jumlah expert) × capacity factor — arXiv 2101.03961, 2026-12-24
- ST-MoE router z-loss \(\frac1B\sum(\log\sum e^x)^2\), c_z = 0,001 — arXiv 2202.08906, 2026-12-24
- transformers 5.27.1 `load_balancing_loss_func` menormalisasi f sehingga Σf = top_k; nilai seimbang = top_k (2,0 untuk top-2), bukan 1 — introspeksi [mesin], 2026-12-24
- transformers 5.27.1: `DeepseekV4HashRouter` memilih expert dari buffer `tid2eid[input_ids]`; `DeepseekV4TopKRouter` memakai `scoring_func` (sqrtsoftplus) + `e_score_correction_bias` untuk pemilihan saja — introspeksi [mesin], 2026-12-24
- Kimi K3: Stable LatentMoE (expert routed di ℓ = 3584, d = 7168, 2 shared expert lebar penuh, RMSNorm sebelum W↑), SiTU-GLU β₁ = 4, β₂ = 25, Quantile Balancing; LatentMoE berasal dari Elango dkk. (NVIDIA) arXiv 2601.18089 (26 Jan 2026) — arXiv 2607.24653 §2.3, config, 2026-12-24
- gpt-oss config: `quant_method` mxfp4 dengan `modules_to_not_convert` = self_attn, router, embed_tokens, lm_head; `router_aux_loss_coef` 0,9 di config — config.json + README, 2026-12-24
- Porsi expert aktif k/E dari config: Mixtral 25% (2023-12) → DeepSeek-V3 3,1% → Kimi K2 2,1% → Qwen3.5/3.8 1,95% → Kimi K3 1,79% → DeepSeek-V4-Pro 1,56% (2026-04) — config.json, 2026-12-24
- Mixtral §5: tidak ada spesialisasi domain yang jelas; `self`, indentasi, dan token berurutan cenderung ke expert sama — arXiv 2401.04088, 2026-12-24
