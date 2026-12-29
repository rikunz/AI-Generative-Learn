# R16 — Training Skala Besar & Scaling Laws
> Riset swarm • Tanggal: 2026-12-24 • Modul: modules/m16-training-skala/ • Status: final

## 0. Ringkasan untuk builder

1. **Satu kalimat modul:** training loop M13 tidak berubah; yang berubah saat skala naik adalah *akuntansi* (memori, FLOPs, komunikasi, uang) dan *kestabilan*. Ajarkan setiap bagian sebagai hitungan yang bisa diulang pembaca dengan kalkulator, lalu cocokkan dengan angka resmi.
2. **Aha memori (dijalankan di mesin ini):** dengan AdamW, *setiap* parameter memakan 16 byte state, baik fp32 murni (4 + 4 + 8) maupun bf16 campuran (2 + 2 + 4 master + 4 + 4). Presisi campuran **tidak** menghemat memori state; yang dihemat adalah aktivasi dan waktu. Diukur langsung dari tensor optimizer: AdamW 8,0 byte/parameter state, SGD-momentum 4,0, Muon (+ AdamW untuk embedding/bias) 4,66, Adafactor 0,07 (§4.2).
3. **Aha aktivasi:** rumus Korthikanti dkk. (2022) \(sbh(34 + 5as/h)\) per lapis. Pengukuran kita dengan `saved_tensors_hooks` cocok sampai 0,1% (versi fp32 tanpa dropout: \(64sbh + 4as^2b\) byte). Dengan `scaled_dot_product_attention` (kernel flash di CPU), suku \(s^2\) hilang: 64,2 sbh. *Gradient checkpointing* memangkas byte tersimpan 118,3 MB → 8,9 MB dengan waktu per langkah +26% dan gradien identik (§4.2).
4. **Aha FLOPs:** `FlopCounterMode` memberi rasio (forward+backward)/forward = **3,00 persis** pada tiga ukuran model; GPT-2 small T = 1.024: 874,9 GFLOPs per sekuens vs \(6ND\) = 764,6 GFLOPs. Selisih 14% adalah attention (\(\propto T\)) yang tidak masuk \(6N\). Untuk model besar dengan konteks pendek selisih ini kecil; untuk konteks panjang tidak.
5. **Rantai biaya:** FLOPs = 6ND → GPU-jam = FLOPs ÷ (puncak × MFU × 3.600) → biaya = GPU-jam × harga sewa. Cek silang yang meyakinkan: Llama 2 70B (2T token, 1.720.320 GPU-jam A100 resmi) memberi MFU implisit **43,5%**, sejalan dengan MFU 38–43% yang dilaporkan Llama 3. Pakai ini sebagai "aha" bahwa rumus kasar bekerja.
6. **Miskonsepsi biaya:** "$5,576 juta" DeepSeek-V3 adalah 2,788 juta GPU-jam H800 × $2 asumsi sewa untuk *run resmi*; paper sendiri menulis angka itu tidak mencakup riset dan ablasi sebelumnya. Epoch AI: perangkat keras 47–64%, staf R&D 29–49%, energi 2–6% dari biaya pengembangan model frontier.
7. **Scaling law adalah fit, bukan hukum alam — dan lab bisa membuktikannya.** Dengan konstanta Approach 3 Hoffmann yang dibulatkan (E 1,69; A 406,4; B 410,7; α 0,34; β 0,28), anggaran Gopher 5,76·10²³ FLOPs memberi N* = 32,2 miliar dan D* = 2,98 triliun (D/N ≈ 93), *bukan* 67B/1,5T dari Tabel 3 (Approach 1). Fit ulang Epoch (Besiroglu dkk. 2024: E 1,8172; A 482,01; B 2085,43; α 0,3478; β 0,3658) memberi 72,3B/1,33T (D/N ≈ 18). Tampilkan dua preset konstanta di `lab-chinchilla`; perbedaan itu sendiri adalah pelajarannya.
8. **"20 token per parameter"** berasal dari Approach 1–2 dan pasangan Chinchilla 70B/1,4T, bukan dari konstanta Approach 3 yang dibulatkan. Praktik 2024–2026 sengaja *melatih berlebih* model kecil (Llama 3 405B 15,6T token = 38,5 token/parameter; nanochat memakai `--target-param-data-ratio` ±8) karena biaya inferensi ikut dihitung.
9. **Lima skema paralel memindahkan hambatan**: DDP (memori penuh per GPU, all-reduce gradien 2(N−1)/N·Ψ), FSDP/ZeRO-3 (memori /N, komunikasi 1,5× DDP menurut paper ZeRO), tensor parallel (2 all-reduce forward + 2 backward per lapis, butuh NVLink), pipeline (gelembung \((p-1)/(m+p-1)\) dari total waktu), expert parallel (all-to-all token; rinci di M19).
10. **Lab paling bernilai:** `lab-memori-training` (pembaca langsung melihat kenapa 7B tidak muat di satu GPU 80 GB untuk training penuh: 107,8 GB state saja) dan `lab-menonton-belajar` (aset nyata dari 12 checkpoint Pythia-14m yang kita evaluasi sendiri).
11. **Aha dinamika training (aset nyata, dijalankan):** Pythia-14m pada teks tetap 226 token: langkah 0 loss 11,05 ≈ ln 50.304; langkah 16–256 loss turun tetapi teks yang diacak urutannya hampir sama sulitnya (model hanya tahu frekuensi kata: "the, the, the"); langkah 512–1.000 selisih urut-vs-acak melompat 0,58 → 3,27 nat (susunan lokal) dan head *previous-token* 2.2 muncul; langkah 1.000 → 2.000 head *induction* 3.3 terbentuk (skor 0,017 → 0,765) dan loss pada ulangan kedua urutan acak jatuh 14,49 → 7,74 nat, lalu 3,99 di langkah 4.000. Satu langkah Pythia = 2.097.152 token.
12. **Jebakan dtype yang kita temukan:** transformers 5.27.1 memuat checkpoint fp16 Pythia dalam dtype tersimpan (`torch.float16`) bila `dtype` tidak diberikan. Dengan `attn_implementation="eager"` di CPU, checkpoint akhir (step143000) menghasilkan NaN pada teks 226 token; dengan sdpa bawaan hasilnya 3,5216 dan dengan float32 3,5198. Selalu `from_pretrained(..., dtype=torch.float32)` untuk evaluasi CPU (§4.5).
13. **Muon di skala frontier (dinyatakan resmi):** Moonlight (klaim ±2× efisiensi compute vs AdamW), Kimi K2 (MuonClip, 15,5T token tanpa loss spike), DeepSeek-V4 (Muon momentum 0,95, wd 0,1, RMS update 0,18; AdamW untuk embedding, head, RMSNorm). **Bantahan:** Wen dkk. (2509.02046) — dengan tuning adil speedup optimizer alternatif turun ke 1,1× pada 1,2B parameter. Ajarkan keduanya berdampingan.
14. **Smoke DDP nyata di Windows:** `torchrun --standalone --nproc_per_node=2` dengan backend gloo jalan (peringatan SIGHUP/SIGQUIT tidak berbahaya); gradien DDP rata-rata 2 rank = gradien batch gabungan sampai 2,98·10⁻⁸; checksum bobot dua rank identik setelah 20 langkah (§4.4).
15. **API yang berubah (introspeksi torch 2.16.0, transformers 5.27.1, accelerate 1.16.0):** `checkpoint` tanpa `use_reentrant` memberi peringatan bahwa versi mendatang akan error; `torch.amp.GradScaler()` tanpa argumen = `"cuda"` (di mesin CPU otomatis nonaktif dengan peringatan); `fully_shard(reshard_after_forward=None)` berarti True untuk modul non-root dan False untuk root; DDP `broadcast_buffers` deprecated sejak 2.13 (ganti `forward_sync_buffers`); `TrainingArguments` tidak punya `fp8`, `save_safetensors`, `split_batches`, `dispatch_batches`, `include_tokens_per_second`, `half_precision_backend`, `fp16_backend`, `use_mps_device`, `torchdynamo`, dan lainnya (daftar lengkap §4.8).
16. **Jebakan terbesar untuk builder:** jangan menulis biaya model tertutup (GPT-6, Claude, Gemini) sebagai angka; vendor tidak mempublikasikannya. Yang resmi hanya pernyataan kualitatif (mis. Anthropic: sebagian besar model Claude rilisan 2026 dilatih < 10²⁶ FLOPs — klaim vendor, R01).
17. **Kurva antar-generasi 2026** (R01, terverifikasi): OpenAI "Perplexity and Intelligence" (22 Nov 2026) log-perplexity base model GPT-3.5 ≈ 0,99, GPT-4 ≈ 0,91, terbaru < 0,8 pada data held-out internal; Anthropic (4 Des 2026): RL skala besar membawa lonjakan kemampuan hampir tanpa perubahan pretraining loss. Inilah bukti miskonsepsi "loss sama = kemampuan sama".

## 1. Urutan pengajaran yang direkomendasikan

Peta anatomi: sorot `ring-training` (seluruh loop) dan, di `s-memori`/`s-distribusi`, seluruh menara blok sebagai "yang harus muat". Urutan disusun dari yang bisa dihitung di satu GPU ke yang butuh ribuan GPU, lalu ke "apa yang dibeli dengan compute itu".

| # | Anchor | Isi inti | Lab / gambar | Alasan urutan |
|---|---|---|---|---|
| 0 | (pembuka) | Pertanyaan pemandu; loop M13 diulang dalam 6 baris; "yang berubah hanya akuntansi" | G1 | jembatan dari M13 |
| 1 | `s-resep-optimisasi` | AdamW vs Muon; kelompok parameter; warmup + cosine/WSD; clipping; weight decay; batch dalam token; hukum hyperparameter DeepSeek LLM; Muon di skala frontier + bantahan | — | resep dulu, karena semua hitungan memori bergantung pada optimizer |
| 2 | `s-presisi` | fp32/bf16/fp16/FP8 dari `torch.finfo`; autocast; GradScaler hanya untuk fp16; FP8 DeepSeek-V3 (ubin 1×128, blok 128×128, galat loss relatif < 0,25%); NVFP4 | — | presisi menentukan byte per angka |
| 3 | `s-memori` | 16 byte/parameter; aktivasi Korthikanti; checkpointing; akumulasi; ZeRO 1/2/3 | `lab-memori-training`, G2 | hitungan paling "terasa" |
| 4 | `s-distribusi` | DDP, FSDP2, TP, PP, EP; all-reduce ring; gelembung; komunikasi sebagai hambatan; 4D parallelism Llama 3 | `lab-topologi-3d`, G3 | memori yang tidak muat memaksa distribusi |
| 5 | `s-flops` | 2N + 4N = 6N; attention term; MFU vs HFU (PaLM 46,2% vs 57,8%); token/detik | G4 (separuh pertama) | dari "muat" ke "berapa lama" |
| 6 | `s-scaling-laws` | Kaplan → Chinchilla → replikasi Epoch → rekonsiliasi (Porian, Pearce); turunan optimum; batas ekstrapolasi; over-training | `lab-chinchilla`, G5 | butuh FLOPs untuk sumbu C |
| 7 | `s-biaya` | GPU-jam → uang; tabel model nyata; yang tidak tercakup | `lab-biaya-training`, G4, G6 | menyatukan FLOPs + MFU + harga |
| 8 | `s-kurva-loss` | membaca kurva: skala log, smoothing, train vs val, lonjakan; speedrun 45 menit → 39,9 detik; kurva antar-generasi 2026 | `lab-kurva-loss` | dari angka ke kurva |
| 9 | `s-dinamika-training` | frekuensi → susunan lokal → induction/ICL, ditonton dari 12 checkpoint Pythia-14m | `lab-menonton-belajar`, G7 | "menonton" sebagai ganti menjalankan |
| 10 | `s-kestabilan` | loss spike, NaN, plateau; z-loss, QK-norm, QK-Clip, rollback + skip batch, Anticipatory Routing dan SwiGLU Clamping DeepSeek-V4 | `lab-kurva-loss` (galeri pola bermasalah) | penutup: hal yang membuat run mahal gagal |
| 11 | (penutup) | ringkasan + tautan ke M19 (EP rinci), M22–M24 (post-training), M39 (serving), M45 (harga inferensi) | kuis | — |

Tidak ada anchor tambahan wajib. Usulan opsional: kotak `s-proyek` di akhir `s-distribusi` untuk `train_ddp.py` dan `project/configs/README.md` (bisa juga sebagai subbagian, tanpa anchor baru).

## 2. Penjelasan konsep inti

### 2.1 Resep optimisasi pretraining (`s-resep-optimisasi`)

**Intuisi.** Resep pretraining hampir seragam di semua lab terbuka: AdamW (atau Muon untuk matriks), learning rate naik pelan (warmup), bertahan atau turun mulus, gradien dipotong normanya, weight decay hanya untuk matriks, dan ukuran batch dihitung dalam **token**, bukan contoh. Dasar optimizer ada di M05; loop dasar dan kelompok parameter di M13. Di sini kita melihat angka resep nyata.

**Resep bersumber (dibuka 24 Des 2026).**

| Model | Optimizer | LR puncak → akhir | Warmup | Jadwal | Batch (token/langkah) | Sumber |
|---|---|---|---|---|---|---|
| Llama 3 405B | AdamW | 8·10⁻⁵ → 8·10⁻⁷ | 8.000 langkah linear | cosine sampai 1.200.000 langkah | 4M (seq 4.096) → 8M (seq 8.192) sesudah 252M token → 16M sesudah 2,87T token | arXiv 2407.21783 §3.4.1 |
| DeepSeek-V3 | AdamW | 2,2·10⁻⁴ konstan sampai 10T token → cosine ke 2,2·10⁻⁵ dalam 4,3T token (lalu 7,3·10⁻⁶ untuk 167B token terakhir) | 2K langkah | "konstan lalu turun" (gaya WSD) | 3.072 → 15.360 sekuens × 4K selama 469B token pertama (12,6M → 62,9M token) | arXiv 2412.19437 §4.2 |
| DeepSeek-V4-Flash / -Pro | Muon (momentum 0,95, wd 0,1, RMS update diskalakan ke 0,18) + AdamW (β 0,9/0,95, ε 10⁻²⁰, wd 0,1) untuk embedding, prediction head, bias statis dan gating mHC, RMSNorm | Flash: 2,7·10⁻⁴ → 2,7·10⁻⁵; Pro: 2,0·10⁻⁴ → 2,0·10⁻⁵ | 2.000 langkah linear (Flash; Pro "largely the same") | konstan hampir sepanjang training, lalu cosine ke LR akhir | naik sampai 75,5M (Flash) / maks 94,4M token (Pro); 32T / 33T token | arXiv 2606.19348 §4.2.2 |
| Pythia (semua ukuran) | Adam (GPT-NeoX) | — | — | — | 1.024 × 2.048 = 2.097.152 token; 143.000 langkah = 299.892.736.000 token | arXiv 2304.01373 |
| Llama 2 | AdamW β₁ 0,9 β₂ 0,95 eps 10⁻⁵, wd 0,1, clip 1,0 | — → 10% puncak | 2.000 | cosine | — | FACTS (R05) |

**Kelompok parameter.** Bobot berdimensi ≥ 2 diberi weight decay; bias dan gain norm tidak (M13). OLMo 2 menambah satu aturan: **embedding juga tanpa weight decay**, karena decay pada embedding membuat normanya terus menyusut (arXiv 2501.00656 §3.4.2). Dengan Muon, pembagian kelompok juga menentukan *optimizer*: Muon untuk matriks tersembunyi 2D, AdamW untuk embedding, head, dan vektor (`torch.optim.Muon` menolak parameter non-2D; FACTS R05).

**Batch dalam token dan jumlah langkah (hitungan wajib).**
$$\text{token per langkah} = B_{seq}\times T \times K_{akum}\times N_{dp},\qquad S = \frac{D}{\text{token per langkah}}$$
- Pythia: 1.024 × 2.048 = 2.097.152 token/langkah; \(S = 299.892.736.000 / 2.097.152 = 143.000\) persis.
- DeepSeek-V3 fase batch penuh: 15.360 × 4.096 = 62.914.560 token/langkah; bila seluruh 14,8T token dengan batch ini, \(S \approx 235.240\) (batas atas kasar; batch awal lebih kecil).
- Llama 3 405B: 16M token = 16.777.216 token/langkah → 15,6T token ≈ 929.832 langkah bila seluruhnya pada 16M; paper menulis jadwal cosine 1.200.000 langkah karena batch awal 4M dan 8M (hitungan kita, menunjukkan konsistensi orde besar).

**Mengapa batch naik bertahap?** McCandlish dkk. (2018) menunjukkan *gradient noise scale* memprediksi batch terbesar yang masih berguna; di awal training gradien "searah" sehingga batch kecil cukup, lalu batch kritis membesar saat loss turun. Kaplan dkk. memformalkannya sebagai \(B_{crit}(L) = B_*/L^{1/\alpha_B}\) dengan \(B_*\approx 2\cdot10^8\) token dan \(\alpha_B\approx 0{,}21\). Llama 3 menulis alasan praktisnya: batch kecil di awal "to improve training stability", lalu dinaikkan "to improve efficiency".

**Hukum hyperparameter.** DeepSeek LLM (arXiv 2401.02954) mem-fit hyperparameter optimal terhadap compute: \(\eta_{opt} = 0{,}3118\cdot C^{-0{,}1250}\) dan \(B_{opt} = 0{,}2920\cdot C^{0{,}3271}\) (C dalam FLOPs, B dalam token). Contoh dihitung: C = 10²⁰ → η 9,86·10⁻⁴, B 1,02M token; C = 10²⁴ → η 3,12·10⁻⁴, B 20,7M token. *Pelajaran:* makin besar anggaran, LR turun pelan dan batch naik cepat. Ini fit pada data dan arsitektur mereka (aturan praktis lintas lab, bukan konstanta universal).

**Jadwal: cosine vs WSD.** Cosine butuh panjang run diketahui di awal. Alternatif *warmup–stable–decay* (konstan lalu *cooldown*) "scales predictably and reliably similar to cosine" dan memungkinkan memakai satu run untuk banyak panjang training (Hägele dkk. 2024, arXiv 2405.18392). DeepSeek-V3 memakai pola konstan-lalu-turun; speedrun modded-nanogpt menaikkan porsi cooldown sebagai rekor (#26, "increase cooldown frac to .45").

**Muon di skala besar (deliverable 3).**
- *Gagasan:* momentum \(M_t = \mu M_{t-1} + G_t\) untuk matriks bobot diubah menjadi matriks "ortogonal terdekat" (semua nilai singular ≈ 1) lewat beberapa iterasi Newton–Schulz, lalu dipakai sebagai update. Akibatnya setiap arah singular bergerak dengan laju setara; AdamW mengatur laju per elemen.
- *Asal:* lahir di speedrun modded-nanogpt — rekor #3 "Introduced the Muon optimizer" (24,9 menit, 4 Okt 2024; README modded-nanogpt).
- *Klaim efisiensi (dinyatakan resmi):* Moonlight/Moonshot (arXiv 2502.16982): dua kunci penskalaan = weight decay dan penyesuaian skala update per parameter; "Muon achieves ∼2× computational efficiency compared to AdamW with compute optimal training"; Moonlight 3B/16B MoE dilatih 5,7T token.
- *Dipakai di skala frontier (dinyatakan resmi):* Kimi K2 — MuonClip = Muon + QK-Clip, "pre-trained on 15.5 trillion tokens with zero loss spike", τ = 100 (arXiv 2507.20534); DeepSeek-V4 — Muon untuk sebagian besar modul, iterasi Newton–Schulz hibrida (FACTS R05), AdamW untuk embedding/head/RMSNorm (arXiv 2606.19348 §2.4, §4.2.2).
- *Bantahan:* Wen, Hall, Ma, Liang (arXiv 2509.02046 v3, "Fantastic Pretraining Optimizers and Where to Find Them"): sepuluh optimizer, 0,1B–1,2B parameter, rasio data 1–8× optimum Chinchilla; dengan tuning adil "the actual speedup of many proposed optimizers over well-tuned baselines is lower than claimed and decreases with model size to only 1.1× for 1.2B parameter models"; optimizer tercepat (Muon, Soap) memakai preconditioner berbentuk matriks; membandingkan checkpoint tengah bisa menyesatkan karena peringkat terbalik saat LR turun.
- *Pertanyaan terbuka 2026:* Magakyan, Parrilo, Ozdaglar (arXiv 2606.04058, 2 Jun 2026) mengukur spektrum nilai singular buffer momentum Muon pada model 77M–2,8B: sebagian besar lapis berskala lunak (≈ \(M^{-0,25}\)) sehingga 5 langkah NS tetap cukup, tetapi beberapa lapis akhir berskala sampai \(M^{-0,96}\) dan "will fall into the NS failure regime at frontier scale" kecuali iterasi ditambah. Ini menjelaskan mengapa DeepSeek-V4 memakai 10 iterasi hibrida.
- *Cara mengajarkan:* klaim 2× dan bantahan 1,1× **sama-sama** hasil fit pada setup tertentu; yang pasti adalah adopsi di model terbuka besar 2025–2026.

**Miskonsepsi.** "Batch makin besar selalu makin baik." Di atas batch kritis, menggandakan batch hampir tidak mengurangi jumlah langkah, jadi compute terbuang (McCandlish dkk. 2018).

### 2.2 Presisi: fp32, bf16, fp16, FP8 (`s-presisi`)

**Intuisi.** Angka floating point = tanda × mantisa × 2^eksponen. Bit eksponen menentukan *jangkauan*, bit mantisa menentukan *ketelitian*. bf16 memotong mantisa fp32 tetapi mempertahankan eksponennya; fp16 sebaliknya mempertahankan lebih banyak mantisa tetapi jangkauannya sempit.

**Tabel dari `torch.finfo` (torch 2.16.0, [dijalankan]).**

| dtype | bit (S/E/M) | eps | maks | normal terkecil |
|---|---|---|---|---|
| float32 | 1/8/23 | 1,19·10⁻⁷ | 3,40·10³⁸ | 1,18·10⁻³⁸ |
| bfloat16 | 1/8/7 | 0,0078125 | 3,39·10³⁸ | 1,18·10⁻³⁸ |
| float16 | 1/5/10 | 0,000977 | 65.504 | 6,10·10⁻⁵ |
| float8_e4m3fn | 1/4/3 | 0,125 | 448 | 0,015625 |
| float8_e5m2 | 1/5/2 | 0,25 | 57.344 | 6,10·10⁻⁵ |

Contoh pembulatan nyata: 70.000 → fp16 `inf`, bf16 70.144; 10⁻⁸ → fp16 0, bf16 1,0012·10⁻⁸; 1 + 2⁻⁸ → bf16 1,0 (hilang), fp16 1,0039; 257 → bf16 256; 500 → e4m3 448 (jenuh), 0,3 → e4m3 0,3125. torch 2.16 juga mengenal `float4_e2m1fn_x2` dan `float8_e8m0fnu` (skala gaya MX).

**Mixed precision.** Forward dan backward dalam bf16/fp16, *master weights* dan update optimizer dalam fp32. Di PyTorch: `torch.amp.autocast(device_type, dtype)` memilih dtype per operasi (matmul dalam bf16, reduksi sensitif tetap fp32). Kartu `torch.amp.autocast` milik M13; di sini kita pakai.

**Mengapa fp16 butuh loss scaling (Micikevicius dkk. 2017).** Nilai di bawah \(2^{-24}\) menjadi nol di fp16; pada contoh paper, ±5% gradien bobot punya eksponen < −24. Solusi: kalikan loss dengan faktor S sebelum backward (gradien ikut ×S, keluar dari zona nol), lalu bagi lagi sebelum update. Paper melatih dengan faktor konstan 8 sampai 32K; tanpa scaling, perplexity fp16 sebuah LM besar menyimpang sesudah 300K iterasi, faktor 128 memulihkannya. `torch.amp.GradScaler` melakukan versi *dinamis*: mulai dari `init_scale=65536`, kalikan `growth_factor=2` tiap `growth_interval=2000` langkah tanpa overflow, kalikan `backoff_factor=0,5` dan lewati langkah bila ada inf/NaN (default dari introspeksi). **bf16 tidak membutuhkan GradScaler** karena jangkauannya sama dengan fp32. Pythia (2023) masih dilatih dalam fp16 dengan loss scaling dinamis (konfigurasi `fp16.loss-scale 0`, `initial-scale-power 12`, `loss-scale-window 1000` di paper).

**FP8.** Dua format (Micikevicius dkk. 2022): E4M3 (maks 1,75·2⁸ = 448) untuk ketelitian dan E5M2 (maks 1,75·2¹⁵ = 57.344) untuk jangkauan. Praktik lama: E4M3 di forward, E5M2 di gradien. DeepSeek-V3 memakai **E4M3 untuk semua tensor** dengan skala halus: aktivasi per ubin 1×128 (per token per 128 kanal), bobot per blok 128×128, akumulasi presisi tinggi; galat loss relatif terhadap baseline BF16 "consistently below 0.25%" (arXiv 2412.19437 §3.3). DeepSeek-V4: bobot routed expert dalam FP4; puncak FP4×FP8 saat ini sama dengan FP8×FP8 tetapi "theoretically … 1/3 more efficient on future hardware" (arXiv 2606.19348). NVIDIA (arXiv 2509.25149): model 12B dilatih 10T token dalam NVFP4, MMLU-pro 62,58% vs 62,62% baseline FP8. Speedrun modded-nanogpt memakai FP8 untuk head (#19, Jan 2025) lalu MLP (#84, #89, #90).

**Kapan presisi rendah merusak.** (a) fp16 tanpa scaler: gradien kecil hilang; (b) akumulasi jumlah panjang (softmax, norm, loss) dalam bf16: eps 0,0078 berarti menambah 1 ke 256 tidak mengubah apa pun (contoh 257 → 256 di atas); (c) FP8 tanpa skala halus: outlier aktivasi jenuh di 448; (d) evaluasi CPU dalam fp16 — temuan kita: checkpoint akhir Pythia-14m memberi NaN bila dimuat fp16, normal di fp32 (§4.5).

**Miskonsepsi.** "Presisi lebih rendah selalu merusak kualitas." Bukti tandingan resmi: FP8 DeepSeek-V3 < 0,25% galat loss relatif; NVFP4 12B hampir sama dengan FP8. Syaratnya: skala halus, master weights presisi tinggi, dan sebagian operasi tetap fp32.

### 2.3 Matematika memori training (`s-memori`)

**Intuisi.** Memori GPU saat training berisi empat kelompok: bobot, gradien, state optimizer, aktivasi. Tiga pertama sebanding jumlah parameter Ψ; aktivasi sebanding token per micro-batch dan jumlah lapis.

**Penurunan byte per parameter (hitungan wajib).**
- fp32 murni + AdamW: bobot 4 + gradien 4 + m 4 + v 4 = **16 byte/parameter**.
- bf16 campuran + AdamW (ZeRO menyebutnya "mixed-precision Adam", K = 12): bobot bf16 2 + gradien bf16 2 + (master fp32 4 + m 4 + v 4) = 2Ψ + 2Ψ + 12Ψ = **16Ψ byte** (Rajbhandari dkk. 2020).
- bf16 campuran + Muon: 2 + 2 + (4 + 4) = 12 byte (satu buffer momentum).
- Contoh: 7B → 112 GB state; Llama-2-7B (6,74B) → 13,48 + 13,48 + 80,88 = 107,8 GB; 70B → 1,12 TB. Inilah alasan training penuh 7B tidak muat di satu GPU 80 GB, bahkan sebelum aktivasi.
- **Diukur [dijalankan]:** pada GPT mini 470.528 parameter, `sum(numel × element_size)` atas state optimizer sesudah satu langkah: AdamW 8,0002 byte/parameter (sisa 0,0002 = tensor `step`), total 16,0; SGD-momentum 4,0 (total 12); Muon untuk matriks tersembunyi + AdamW untuk sisanya 4,66 (total 12,66); `torch.optim.Adafactor` 0,073 (momen kedua difaktorkan, tanpa momentum).

**Aktivasi (Korthikanti dkk. 2022, arXiv 2205.05198).** Per lapis transformer gaya GPT dengan aktivasi 16-bit dan dropout:
$$M_{act}^{lapis} = sbh\left(34 + 5\frac{as}{h}\right)\ \text{byte}$$
(s panjang sekuens, b micro-batch, h hidden, a jumlah head). Rinciannya: blok attention \(11sbh + 5as^2b\) (input QKV 2sbh, Q dan K 4sbh, softmax 2as²b, mask dropout softmax as²b, keluaran dropout 2as²b dan V 2sbh, input proyeksi 2sbh, mask dropout sbh), MLP 19sbh (input 2sbh, input GELU 8sbh, input linear kedua 8sbh, mask sbh), dua LayerNorm 4sbh. Tanpa dropout tinggal \(32sbh + 2as^2b\).
- **Diukur [dijalankan]:** `torch.autograd.graph.saved_tensors_hooks` menghitung byte unik yang disimpan untuk backward. Setelah dikurangi bobot yang hanya dirujuk (bukan memori baru) dan mask causal, empat konfigurasi (L 4, h 256–512, a 8, s 128–256, b 4–8) cocok dengan versi fp32 tanpa dropout \(64sbh + 4as^2b\) dalam 0,06–0,12%. Dengan `F.scaled_dot_product_attention` (kernel flash di CPU) per lapis menjadi 64,1–64,2 sbh: **suku \(s^2\) hilang**, sisa hanya logsumexp kecil.
- **Logit.** Tensor logit \(s\cdot b\cdot V\) dalam fp32 untuk loss bisa besar: GPT-2 small b 8, s 1.024: 1,65 GB, lebih besar dari bobot + gradien + state (2,0 GB) digabung. Aturan praktis: hitung logit terpisah.

**Gradient checkpointing.** Simpan hanya input tiap lapis (2sbh per lapis dalam 16-bit), hitung ulang isi lapis saat backward. Biaya: satu forward tambahan ≈ +33% compute (forward = 1/3 dari forward+backward). Diukur [dijalankan] (L 4, h 256, s 256, b 4): byte tersimpan 118,3 MB → 8,9 MB; waktu per langkah 0,448 → 0,564 detik (+26%; embedding dan head tidak dihitung ulang); loss dan norma gradien identik. Korthikanti dkk. memperkenalkan *selective recomputation*: hanya bagian attention yang besar tetapi murah (suku 5as/h) yang dihitung ulang; bersama sequence parallelism, aktivasi turun ±5× dan overhead jauh lebih kecil dari checkpointing penuh. FlashAttention pada dasarnya melakukan hal serupa di dalam kernel.

**Akumulasi gradien.** K micro-batch, loss tiap micro-batch dibagi K (penurunan di M13). Memori aktivasi ditentukan micro-batch b, bukan batch efektif; waktu tetap sebanding total token.

**ZeRO (Rajbhandari dkk. 2020).** Dengan N_d GPU data-parallel:
$$\text{baseline } (2+2+K)\Psi,\quad P_{os}: 4\Psi + \frac{K\Psi}{N_d},\quad P_{os+g}: 2\Psi + \frac{(2+K)\Psi}{N_d},\quad P_{os+g+p}: \frac{(2+2+K)\Psi}{N_d}$$
Contoh paper (Ψ = 7,5B, N_d = 64, K = 12): 120 GB → 31,4 GB → 16,6 GB → 1,9 GB; dihitung ulang: 120; 31,406; 16,641; 1,875 GB. FSDP (dan FSDP2 `fully_shard`) adalah implementasi PyTorch untuk tingkat 3.

**Miskonsepsi.** "Kalau model 7B (14 GB dalam bf16) muat untuk inferensi, berarti muat untuk training." Training penuh butuh ±8× lebih banyak untuk state saja (16 vs 2 byte/parameter), belum aktivasi.

### 2.4 Dari satu GPU ke ribuan (`s-distribusi`)

**Intuisi.** Kalau model muat tetapi lambat: bagi *data* (DDP). Kalau tidak muat: bagi *state* (FSDP/ZeRO), bagi *matriks* (tensor parallel), bagi *lapis* (pipeline), atau bagi *expert* (expert parallel). Setiap pilihan menukar memori dengan komunikasi atau waktu menganggur.

**DDP.** Setiap GPU memegang salinan penuh, memproses data berbeda, lalu gradien dirata-rata dengan all-reduce. PyTorch DDP (Li dkk. 2020) memakai tiga teknik: *bucketing* gradien (default 25 MiB, introspeksi), *overlap* komunikasi dengan backward, dan *skip sync* saat akumulasi (`no_sync`). **Ring all-reduce** mengirim \(2\frac{N-1}{N}\cdot S\) byte per GPU untuk tensor S byte (reduce-scatter lalu all-gather, masing-masing \(\frac{N-1}{N}S\)). Contoh: 7B gradien bf16 (14 GB), N = 8: 24,5 GB per GPU per langkah; pada ±450 GB/s egress NVLink per H100 (JAX scaling book) ±0,054 detik bila ideal. Bukti kesetaraan: gradien DDP 2 rank = gradien satu proses atas batch gabungan (selisih 2,98·10⁻⁸, §4.4).

**FSDP / ZeRO-3.** Parameter, gradien, dan state dipecah ke N GPU; sebelum forward/backward tiap lapis, bobotnya di-*all-gather*, sesudah backward gradien di-*reduce-scatter*. Volume komunikasi 3Ψ vs 2Ψ = **1,5× DDP** (paper ZeRO). FSDP2 (`fully_shard`) memecah per parameter sebagai DTensor; `reshard_after_forward` mengatur apakah bobot dilepas sesudah forward (hemat memori, tambah all-gather saat backward).

**Tensor parallelism (Megatron-LM, Shoeybi dkk. 2019).** Matriks MLP pertama dipecah per kolom, kedua per baris, sehingga satu lapis hanya butuh "two all-reduces in the forward path and two in the backward path". Volume per lapis per langkah ≈ \(4\cdot 2\frac{t-1}{t}\cdot bsh\cdot 2\) byte; b 1, s 4.096, h 4.096, t 8: 0,235 GB per lapis — terlalu sering untuk jaringan antar-node, jadi TP dipakai *di dalam* node NVLink. Hasil paper: 8,3B parameter di 512 GPU V100, 15,1 PFLOPs, efisiensi skala 76% terhadap baseline satu GPU 39 TFLOPs (30% puncak).

**Pipeline parallelism.** Lapis dibagi ke p tahap; batch dipecah menjadi m micro-batch. Penurunan gelembung (GPipe): tahap terakhir baru mulai sesudah p − 1 slot, dan tahap pertama menganggur p − 1 slot di ujung; total slot \(m + p - 1\), slot berguna m:
$$\text{fraksi gelembung dari total} = \frac{p-1}{m+p-1},\qquad \frac{t_{gelembung}}{t_{ideal}} = \frac{p-1}{m}\ \text{(Narayanan dkk. 2021)}$$
p = 4: m = 1 → 75%; m = 8 → 27,3%; m = 32 → 8,6%. GPipe: overhead "negligible when M ≥ 4 × K". Jadwal *interleaved* Narayanan membagi gelembung dengan v (jumlah potongan model per GPU) dan menaikkan throughput "10+%"; kombinasi PTD-P mencapai 502 PFLOP/s untuk model 1T di 3.072 GPU A100 (163 TFLOP/s per GPU, 52% puncak).

**Expert parallelism.** Expert MoE ditempatkan di GPU berbeda; token dikirim ke expert-nya lewat all-to-all lalu dikembalikan (rinci di M19). DeepSeek-V3: expert routed tiap lapis disebar merata ke 64 GPU; DeepSeek-V4 menyeimbangkan komunikasi EP dengan Anticipatory Routing (§2.10).

**4D parallelism nyata (Llama 3 405B, Tabel 4 paper).**

| GPU | TP | CP | PP | DP | panjang sekuens | token/batch | TFLOPs/GPU | MFU BF16 |
|---|---|---|---|---|---|---|---|---|
| 8.192 | 8 | 1 | 16 | 64 | 8.192 | 16M | 430 | 43% |
| 16.384 | 8 | 1 | 16 | 128 | 8.192 | 16M | 400 | 41% |
| 16.384 | 8 | 16 | 16 | 8 | 131.072 | 16M | 380 | 38% |

Penurunan MFU dari 43% ke 41% saat GPU digandakan dijelaskan paper: batch per grup DP mengecil karena token per batch global dipertahankan. Infrastruktur: hingga 16K H100 700 W HBM3 80 GB; selama 54 hari terjadi 466 interupsi job (47 terencana), ±78% gangguan tak terduga terkait perangkat keras.

**Miskonsepsi.** "Menambah GPU dua kali membuat training dua kali lebih cepat." Bukti: Megatron 76% efisiensi skala; Llama 3 MFU turun 43% → 41% saat 8K → 16K GPU; komunikasi all-reduce per GPU *tidak* turun saat N naik (\(2\frac{N-1}{N}S\) mendekati 2S).

### 2.5 FLOPs, MFU, dan token per detik (`s-flops`)

**Penurunan 6N (hitungan wajib).** Satu parameter bobot w dalam perkalian matriks dipakai sekali per token: satu perkalian + satu penjumlahan = **2 FLOPs per parameter per token** di forward → \(C_{fwd}\approx 2N\) per token. Backward menghitung dua hal per matmul: gradien terhadap input (\(\partial L/\partial x = W^\top \delta\), 2N) dan gradien terhadap bobot (\(\partial L/\partial W = \delta x^\top\), 2N) → \(C_{bwd}\approx 4N\). Total per token \(6N\); untuk D token:
$$C_{train}\approx 6ND$$
Kaplan dkk. menulis \(C\approx 6NBS\) dengan N non-embedding, B batch, S langkah, dan \(C_{fwd}\approx 2N + 2n_{layer}n_{ctx}d_{model}\) (suku attention; FACTS R12). PF-day = 10¹⁵ × 24 × 3.600 = 8,64·10¹⁹ FLOPs.

**Cek numerik [dijalankan, `FlopCounterMode`].**

| model | N | token | forward | fwd+bwd | rasio | fwd+bwd ÷ 6ND |
|---|---|---|---|---|---|---|
| mini (L 2, d 32, V 88, T 32) | 29.312 | 512 | 32.243.712 | 96.731.136 | 3,00 | 1,074 |
| d 256, L 4, V 512, T 256 | 3.356.160 | 1.024 | 7.784.628.224 | 23.353.884.672 | 3,00 | 1,133 |
| GPT-2 small, T 1.024 (meta device) | 124.439.808 | 1.024 | 291.648.307.200 | 874.944.921.600 | 3,00 | 1,144 |

Forward GPT-2 sama persis dengan angka R12 (291.648.307.200). Kelebihan di atas 6ND adalah attention (\(4LTd\) per token di forward) yang tidak sebanding N.

**Contoh: GPT-3 dan Chinchilla.** GPT-3 175B: Tabel D.1 paper menulis 3,14·10²³ FLOPs = 3,64·10³ PF-days untuk 174.600M parameter dan 300B token; 6ND = 6 × 174,6·10⁹ × 300·10⁹ = 3,143·10²³ ✓. Chinchilla 70B × 1,4T: 6ND = 5,88·10²³ (paper: anggaran Gopher 5,76·10²³).

**MFU.** *Model FLOPs Utilization* = FLOPs model yang berguna per detik ÷ FLOPs puncak (Chowdhery dkk. 2022, PaLM). Contoh resmi PaLM 540B: \((238{,}3\text{K token/s} \times 6 \times 540\text{B}) / (275\text{ TFLOPS} \times 6144) = 45{,}7\%\) tanpa self-attention, 46,2% dengan; HFU (termasuk FLOPs rematerialisasi) 57,8%. MFU tidak menghitung recomputation sebagai kerja berguna, sehingga bisa dibandingkan antar implementasi.

**Token per detik.** \(\text{token/s} = \text{MFU}\times\text{puncak}\times N_{gpu} / (6N)\). nanoGPT menghitung MFU dengan `flops_per_token = 6*N + 12*L*H*Q*T` dan puncak A100 bf16 312 TFLOPS (kode `model.py`).

**Puncak bf16 dense per GPU** (tabel `get_peak_flops` nanochat yang mengutip torchtitan; JAX scaling book 2025): A100 312 TFLOPS; H100 SXM 989 TFLOPS (book: 9,9·10¹⁴; fp8 2,0·10¹⁵); B200 2,25 PFLOPS (book: 2,3·10¹⁵; fp8 4,5·10¹⁵; fp4 9,0·10¹⁵); TPU v4 275 TFLOPS (paper PaLM).

### 2.6 Scaling laws (`s-scaling-laws`)

**Intuisi.** Pada rentang yang diamati, loss turun seperti garis lurus di skala log-log terhadap parameter, data, atau compute. Garis lurus di log-log = hukum pangkat \(L\propto X^{-\alpha}\). Karena compute tetap memaksa pilihan antara model besar (sedikit token) dan model kecil (banyak token), ada titik optimum.

**Kaplan dkk. 2020 (OpenAI; arXiv 2001.08361; WebText2, vocab 50.257, konteks 1.024).**
- \(L(N) = (N_c/N)^{\alpha_N}\), \(\alpha_N\sim0{,}076\), \(N_c\sim8{,}8\cdot10^{13}\) (parameter non-embedding)
- \(L(D) = (D_c/D)^{\alpha_D}\), \(\alpha_D\sim0{,}095\), \(D_c\sim5{,}4\cdot10^{13}\) token
- \(L(C_{min}) = (C_c^{min}/C_{min})^{\alpha_C^{min}}\), \(\alpha_C^{min}\sim0{,}050\), \(C_c^{min}\sim3{,}1\cdot10^8\) PF-days
- \(L(N,D) = \left[(N_c/N)^{\alpha_N/\alpha_D} + D_c/D\right]^{\alpha_D}\) dengan fit Tabel 2: \(\alpha_N\) 0,076, \(\alpha_D\) 0,103, \(N_c\) 6,4·10¹³, \(D_c\) 1,8·10¹³
- Alokasi optimal: \(N\propto C^{0{,}73}\), \(B\propto C^{0{,}24}\), \(S\propto C^{0{,}03}\), \(D\sim C^{0{,}27}\) → "habiskan compute terutama untuk model lebih besar".
- Contoh hitung: \(L(N=10^9)\) = (8,8·10¹³/10⁹)^0,076 = 2,376 nat.

**Hoffmann dkk. 2022 (DeepMind, Chinchilla; arXiv 2203.15556).** Lebih dari 400 model 70M–16B, 5–500B token, tiga pendekatan:
1. *Envelope* kurva training (4 panjang cosine per ukuran): a = 0,50, b = 0,50.
2. *IsoFLOP* (untuk tiap anggaran, cari lembah loss): a = 0,49, b = 0,51.
3. *Fit parametrik*: \(\hat L(N,D) = E + \frac{A}{N^\alpha} + \frac{B}{D^\beta}\) dengan Huber loss (δ = 10⁻³) + L-BFGS; E = 1,69, A = 406,4, B = 410,7, α = 0,34, β = 0,28; a = 0,46, b = 0,54.

Tafsir suku: E = loss tak tereduksi (entropi teks), A/N^α = penalti model terbatas, B/D^β = penalti data terbatas.

**Penurunan optimum (hitungan wajib).** Dengan \(C = 6ND\) → \(D = C/(6N)\):
$$L(N) = E + AN^{-\alpha} + B\left(\frac{6N}{C}\right)^{\beta}$$
$$\frac{dL}{dN} = -\alpha A N^{-\alpha-1} + \beta B\left(\frac{6}{C}\right)^\beta N^{\beta-1} = 0 \;\Rightarrow\; N^{\alpha+\beta} = \frac{\alpha A}{\beta B}\left(\frac{C}{6}\right)^{\beta}$$
$$N_{opt} = G\left(\frac{C}{6}\right)^{\frac{\beta}{\alpha+\beta}},\quad D_{opt} = G^{-1}\left(\frac{C}{6}\right)^{\frac{\alpha}{\alpha+\beta}},\quad G = \left(\frac{\alpha A}{\beta B}\right)^{\frac{1}{\alpha+\beta}}$$
(persamaan 4 paper). Syarat optimum dalam kata-kata: pada titik terbaik, menambah sedikit N mengurangi suku model sebanyak yang ditambahkannya pada suku data lewat D yang mengecil. Karena α > β pada konstanta bulat, eksponen a = 0,28/0,62 = 0,4516.

**Angka dihitung [dijalankan] — tiga set konstanta, anggaran Gopher C = 5,76·10²³:**

| konstanta | N* | D* | D*/N* | L* |
|---|---|---|---|---|
| Hoffmann dibulatkan (1,69; 406,4; 410,7; 0,34; 0,28) | 32,2B | 2,98T | 92,7 | 1,931 |
| Hoffmann nilai TeX (E 1,6934; α 0,3392; β 0,2849) | 40,3B | 2,38T | 59,1 | 1,918 |
| Besiroglu dkk. 2024 (1,8172; 482,01; 2085,43; 0,3478; 0,3658) | 72,3B | 1,33T | 18,4 | 1,974 |
| Tabel 3 paper (Approach 1) | 67B | 1,5T | ≈ 22 | — |

Kurva isoFLOP di C = 10²¹ (konstanta bulat): N = 10⁸ → 2,620; 3·10⁸ → 2,434; 10⁹ → 2,340; 3·10⁹ → 2,336; 10¹⁰ → 2,416 — lembah datar di sekitar 1,8·10⁹. *Aha:* model 5× lebih kecil atau besar dari optimum hanya rugi beberapa persen loss; itulah sebabnya lab mau "melatih berlebih" model kecil.

**Replikasi dan rekonsiliasi.**
- Besiroglu, Erdil, Barnett, You (Epoch AI, arXiv 2404.10102): estimasi Approach 3 Hoffmann "inconsistent with their first two estimation methods, fail at fitting the extracted data, and report implausibly narrow confidence intervals" (butuh > 600.000 eksperimen, padahal kemungkinan < 500); penyebab: optimizer berhenti sebelum konvergen dan pembulatan konstanta di badan paper. Fit ulang mereka cocok dengan Approach 1–2.
- Kaplan vs Chinchilla (\(C^{0{,}73}\) vs \(C^{0{,}50}\)): Pearce & Song (arXiv 2406.12907) — sebagian besar karena Kaplan menghitung parameter *non-embedding* dan bekerja di skala kecil; Porian dkk. (arXiv 2406.19146) — tiga faktor: biaya komputasi lapis terakhir, durasi warmup, dan tuning optimizer yang bergantung skala; setelah dikoreksi "excellent agreement" dengan Chinchilla, dan peluruhan LR yang teliti ternyata tidak esensial.
- Tabel 3 Hoffmann (Approach 1): 400M → 1,92·10¹⁹ FLOPs, 8,0B token; 1B → 1,21·10²⁰, 20,2B; 10B → 1,23·10²², 205,1B; 67B → 5,76·10²³, 1,5T; 175B → 3,85·10²⁴, 3,7T; 280B → 9,90·10²⁴, 5,9T; 520B → 3,43·10²⁵, 11,0T; 1T → 1,27·10²⁶, 21,2T; 10T → 1,30·10²⁸, 216,2T.

**Batas ekstrapolasi.** (1) Konstanta bergantung data, tokenizer, arsitektur, optimizer: E = 1,69 berlaku untuk MassiveText dengan tokenizer Chinchilla, bukan teks Indonesia atau tokenizer lain. (2) Rentang fit 70M–16B; titik 10T parameter adalah ekstrapolasi 3 orde besar. (3) Loss ≠ kemampuan hilir: Llama 3 memakai metode dua tahap (compute → NLL pada tugas hilir → akurasi) dari kurva isoFLOP 6·10¹⁸–10²² FLOPs dengan batch tetap 250K–4M token per skala. (4) Law dense tidak langsung berlaku untuk MoE (N aktif vs total; M19). (5) Hanya biaya training; bila inferensi besar, model lebih kecil dengan data lebih banyak lebih murah total (Llama 3 405B: 38,5 token/parameter; 8B/70B jauh lebih tinggi).

**Miskonsepsi.** "Scaling law adalah hukum alam." Ia hasil fit pada rentang tertentu; tiga set konstanta di atas memberi optimum yang berbeda 2× untuk anggaran yang sama.

### 2.7 Biaya training (`s-biaya`)

**Rantai konversi (hitungan wajib).**
$$\text{GPU-jam} = \frac{\text{FLOPs}}{\text{puncak (FLOP/s)}\times\text{MFU}\times 3.600},\qquad \text{biaya} = \text{GPU-jam}\times\text{harga sewa per GPU-jam}$$
Hari dinding = GPU-jam ÷ (jumlah GPU × 24).

**Contoh dihitung [dijalankan].**
- Llama 2 70B: 6 × 70·10⁹ × 2·10¹² = 8,4·10²³ FLOPs; paper: 1.720.320 GPU-jam A100-80GB → MFU implisit = 8,4·10²³ / (1.720.320 × 3.600 × 312·10¹²) = **43,5%**. Pada $2/GPU-jam (asumsi kita, meniru asumsi DeepSeek) ≈ $3,44 juta.
- Llama 3 405B: 3,79·10²⁵ FLOPs (paper: 3,8·10²⁵); pada H100 989 TFLOPS dan MFU 40%: 26,6 juta GPU-jam; 16.384 GPU → 67,7 hari. Kartu model Llama 3.1 menulis 30,84 juta GPU-jam untuk 405B (total keluarga 39,3 juta, H100-80GB) → "MFU efektif" ≈ 34,5% termasuk segala gangguan.
- DeepSeek-V3: 6 × 37·10⁹ (aktif) × 14,8·10¹² = 3,29·10²⁴; pretraining 2.664K GPU-jam → 3,43·10¹⁴ FLOP/s per GPU = 34,6% dari 989 TFLOPS bf16 atau 17,3% dari puncak FP8 (hitungan kita; paper tidak menulis MFU dan tidak menyebut puncak H800).
- nanochat (2026): `total_training_flops` 4,33·10¹⁹ dalam 10.949 detik di 8×H100 → 4,94·10¹⁴ FLOP/s per GPU (±50% puncak bf16); 24,3 GPU-jam ≈ $73 pada $3/GPU-jam (README menyebut ±$48 untuk rekor 1,65 jam per FACTS R13).

**Yang tidak tercakup angka "biaya training".** Run gagal dan restart, eksperimen ablation dan scaling-law, data (lisensi, kurasi, anotasi), staf, post-training dan RL, inferensi evaluasi, infrastruktur jaringan dan penyimpanan, depresiasi vs sewa. Epoch AI (arXiv 2405.21015): biaya perangkat keras teramortisasi + energi untuk *run final* model frontier tumbuh 2,4×/tahun sejak 2016 (abstrak arXiv versi terkini: 90% CI 2,0–2,9×; halaman ringkasan epoch.ai masih menulis 95% CI 2,0–3,1×); metode harga sewa cloud memberi laju serupa, 2,5×/tahun (90% CI 2,1–3,1×), tetapi angkanya rata-rata ±2× lebih tinggi; komposisi biaya pengembangan (GPT-3, OPT-175B, GPT-4, Gemini Ultra; staf termasuk ekuitas): perangkat keras 47–64%, staf R&D 29–49%, energi 2–6% (tanpa ekuitas porsi staf turun ke 19–33%).

**Miskonsepsi.** "Biaya training = harga sewa GPU untuk run terakhir." Paper DeepSeek-V3 sendiri: "the aforementioned costs include only the official training of DeepSeek-V3, excluding the costs associated with prior research and ablation experiments".

### 2.8 Membaca kurva loss (`s-kurva-loss`)

**Cara membaca.** (1) Sumbu x: langkah, token, atau FLOPs — bandingkan run hanya pada sumbu token/FLOPs. (2) Sumbu y log atau linear; hukum pangkat terlihat lurus di log-log. (3) Smoothing (EMA) menyembunyikan lonjakan pendek; lihat juga kurva mentah. (4) Train vs validasi: celah yang melebar = overfitting (jarang pada pretraining satu epoch, sering pada data kecil berulang). (5) Lantai: loss tidak bisa di bawah entropi data (Bahasa Mini v1: 1,071977 nat/token, FACTS); di bawah lantai pada validasi = kebocoran. (6) Akhir jadwal: loss turun tajam saat LR meluruh (cooldown); membandingkan checkpoint tengah run yang jadwalnya berbeda menyesatkan (Wen dkk. 2025). (7) Benjolan kecil awal = pembentukan induction head (Olsson dkk. 2022: "visible as a bump in the training loss").

**Speedrun sebagai studi kasus efisiensi.** Tugas tetap: "Train a neural network to ≤3.28 validation loss on FineWeb using 8x NVIDIA H100s" (modded-nanogpt; target dari reproduksi GPT-2 small llm.c). Deret rekor (README, 24 Des 2026): 45 menit (llm.c, 28 Mei 2024) → 31,4 menit (LR + rotary, 6 Jun 2024) → 24,9 (Muon, 4 Okt 2024) → 15,2 (arsitektur modern: ReLU², QK-norm, 14 Okt 2024) → 7,8 (bf16 activations, 8 Nov 2024) → 5,03 (FlexAttention 64K, 19 Nov 2024) → 2,992 (16 Jan 2025) → 2,203 (batch size schedule, 29 Nov 2025) → 1,894 (31 Des 2025; ±114 detik, angka "akhir 2025" Epoch) → 1,328 (20 Mei 2026) → 1,126 (6 Agu 2026) → **0,665 menit = 39,9 detik** (30 Agu 2026; sampled softmax, FP8 MLP penuh, tabel n-gram hash 84,6M baris, stack optimizer ANVIL). Epoch AI (diperbarui 6 Okt 2026): 2.700 detik → 114 detik sampai akhir 2025; 40 detik per Agustus 2026; rekor 30 Agustus saja memangkas 41%; waktu sesudah rekor 21 memuat ±4 detik tambahan karena aturan pengukuran berubah; beberapa pemegang rekor mengakui bantuan asisten AI. Track 2 (GPT-2 medium): 5,8 jam (llm.c 350M) → 29,3 menit (Jan 2025) → 17,35 menit (31 Des 2025). **Catatan pedagogis:** speedrun mengukur waktu ke loss tertentu pada data dan perangkat tetap; sebagian trik (mis. memanfaatkan dokumen FineWeb, aturan validasi) tidak otomatis berlaku di skala besar.

**Kurva antar-generasi (2026).** OpenAI "Perplexity and Intelligence" (22 Nov 2026): log-perplexity base model GPT-3.5 ≈ 0,99, GPT-4 ≈ 0,91, terbaru < 0,8 pada dataset held-out internal; METR (24 Nov 2026): sejak awal 2026 pretraining loss OpenAI turun ±4–10× lebih cepat daripada 2022–2025, tafsir masih diperdebatkan staf METR; Anthropic (4 Des 2026): RL skala besar membawa lonjakan kemampuan hampir tanpa perubahan pretraining loss, sebagian besar model Claude rilisan 2026 dilatih < 10²⁶ FLOPs (klaim vendor). Semua dari R01/FACTS-RISET; data mentah kurva tidak dirilis, jadi lab memakai titik bersumber + deskripsi kualitatif.

**Miskonsepsi.** "Loss pretraining yang hampir sama berarti kemampuan sama." Post-training (RL) mengubah kemampuan tanpa mengubah loss (Anthropic 2026); loss juga dihitung pada distribusi data tertentu.

### 2.9 Apa yang dipelajari lebih dulu (`s-dinamika-training`)

**Data kita [dijalankan, inferensi CPU]:** 12 checkpoint `EleutherAI/pythia-14m` (6 lapis, d 128, 4 head, vocab 50.304, 14.067.712 parameter, Apache-2.0), teks Inggris tetap 226 token yang ditulis sendiri, plus urutan acak 50 token yang diulang dua kali.

| langkah | token dilihat | loss teks | loss teks diacak | selisih | loss ulangan-1 | loss ulangan-2 | skor induction maks (head) | skor prev-token maks (head) | greedy "Once upon a time, there was a" |
|---|---|---|---|---|---|---|---|---|---|
| 0 | 0 | 11,05 | 11,04 | −0,01 | 11,07 | 11,06 | 0,015 (1.0) | 0,042 (3.0) | " hydrodynamic fus434991rimination…" |
| 16 | 33,6M | 10,94 | 10,95 | 0,01 | 11,05 | 11,04 | 0,015 | 0,042 | acak |
| 64 | 134M | 10,21 | 10,29 | 0,08 | 10,94 | 10,94 | 0,017 | 0,048 | spasi kosong |
| 128 | 268M | 9,30 | 9,54 | 0,24 | 10,83 | 10,84 | 0,016 | 0,052 | ", the, the, the, the…" |
| 256 | 537M | 7,19 | 7,76 | 0,58 | 11,12 | 11,14 | 0,014 | 0,048 | ",,,,,,,,,,,," |
| 512 | 1,07B | 5,38 | 7,68 | 2,30 | 11,71 | 11,73 | 0,015 | 0,110 (2.2) | " little." |
| 1.000 | 2,10B | 4,50 | 7,76 | 3,27 | 12,75 | 12,65 | 0,017 | 0,255 (2.2) | " little more than a few of the time, and the other hand, and the" |
| 2.000 | 4,19B | 4,00 | 7,95 | 3,95 | 14,49 | **7,74** | **0,765 (3.3)** | 0,692 (2.2) | " lot of the first-time. The first-time was a single" |
| 4.000 | 8,39B | 3,76 | 8,05 | 4,29 | 14,54 | 3,99 | 0,913 (3.3) | 0,768 | " very good thing to do with the The fact that the evidence is that" |
| 10.000 | 21,0B | 3,67 | 8,02 | 4,34 | 14,76 | 3,61 | 0,878 | 0,885 | " way to get the first time, and the first time, the first time," |
| 33.000 | 69,2B | 3,57 | 8,08 | 4,51 | 14,96 | 3,92 | 0,855 | 0,907 | " time of time, and the following day, the day of the day, and" |
| 143.000 | 299,9B | 3,52 | 8,23 | 4,71 | 14,05 | **1,84** | 0,946 (3.3) | 0,905 (2.2) | " number of people who had been in the city, and they had been in t…" |

Semua angka dari run float32 (sidecar `checkpoint_training`); run pertama yang memuat bobot dalam dtype tersimpan fp16 dengan attention `eager` memberi angka identik sampai ±0,002 untuk langkah 0–33.000 tetapi **NaN** di langkah 143.000 (§4.5).

**Tafsir (aha):**
1. *Frekuensi dulu.* Sampai ±256 langkah (0,5B token) loss turun 11 → 7,2 tetapi teks yang diacak urutannya hampir sama sulit: model hanya mempelajari distribusi unigram ("the", ","). Greedy mengulang token tersering.
2. *Susunan lokal.* Langkah 512–1.000: selisih urut-vs-acak melonjak ke 2,3–3,3 nat; head *previous-token* (2.2) muncul; teks greedy berbentuk frasa bahasa Inggris lokal.
3. *Pola jarak jauh / menyalin dari konteks.* Antara 1.000 dan 2.000 langkah (2,1–4,2B token) head *induction* (3.3) terbentuk dan loss ulangan kedua urutan acak jatuh 14,5 → 7,7 → 4,0 nat, lalu 1,84 nat di akhir training. Ini fase "in-context learning" Olsson dkk. 2022 ("induction heads develop at precisely the same point as a sudden sharp increase in in-context learning ability").
4. *Paradoks yang bagus untuk kuis:* loss ulangan pertama *naik* (11 → 15 nat) karena model makin yakin pada teks alami sehingga token acak makin "mengejutkan".

**Literatur pendukung.** Belrose dkk. 2024 (ICML; arXiv 2402.04362, memakai Pythia): *distributional simplicity bias* — jaringan "learn low-order moments of the data distribution first", performa baik pada distribusi maksimum-entropi yang mencocokkan statistik orde rendah muncul awal lalu hilang; diperluas ke token n-gram pada LLM. Olsson dkk. 2022 (arXiv 2209.11895): fase pembentukan induction head. Biderman dkk. 2023: Pythia dirancang untuk riset seperti ini — 154 checkpoint per model (inisialisasi, tiap 1.000 langkah, plus langkah 1, 2, 4, …, 512).

### 2.10 Ketidakstabilan dan obatnya (`s-kestabilan`)

| Gejala | Penyebab umum | Obat bersumber |
|---|---|---|
| Loss spike lalu pulih atau tidak | data buruk/berulang, LR terlalu tinggi, logit attention tumbuh, outlier aktivasi | PaLM: ±20 spike; restart dari checkpoint ±100 langkah sebelum spike dan lewati ±200–500 batch (arXiv 2204.02311); OLMo 2 membuang dokumen dengan n-gram berulang ≥ 32 |
| Logit attention meledak | norma Q/K membesar (Muon lebih rentan; Kimi K2 Lampiran E) | QK-norm (OLMo 2, Gemma 3, Qwen3), QK-Clip τ = 100 (Kimi K2), "qk-layernorm" (Wortsman dkk. 2023) |
| Logit keluaran divergen | log Z softmax keluaran tumbuh | z-loss: PaLM koefisien 10⁻⁴·log²Z; OLMo 2 bobot z-loss 10⁻⁵ |
| NaN | overflow fp16 tanpa scaler, LR terlalu tinggi, pembagian nol, data korup | bf16 atau GradScaler, clipping 1,0, deteksi NaN + rollback, determinisme untuk debugging (DeepSeek-V4 §3.3) |
| Spike berulang pada MoE | outlier di lapis MoE diperparah routing | DeepSeek-V4: Anticipatory Routing (indeks routing dihitung dengan parameter \(\theta_{t-\Delta t}\)) dan SwiGLU Clamping; "simple rollbacks … do not prevent the recurrence of loss spikes" |
| Plateau di awal | LR terlalu kecil, inisialisasi buruk, warmup terlalu panjang | sapu LR pada model kecil (Wortsman dkk.: ketidakstabilan bisa direproduksi pada model kecil dengan LR tinggi) |
| Embedding norm menyusut | weight decay pada embedding | OLMo 2: matikan weight decay embedding |

Wortsman dkk. 2023 (arXiv 2309.14322) memakai *small-scale proxies*: dua ketidakstabilan skala besar — pertumbuhan logit attention dan divergensi logit keluaran — muncul pada model kecil ber-LR tinggi, dan mitigasinya (qk-layernorm, z-loss) sama efektifnya di sana. Ini cara murah mendiagnosis tanpa membakar compute besar.

## 3. Detail arsitektur & layer

Modul ini tidak memperkenalkan arsitektur baru. Yang setara dengan "tabel layer" adalah (a) isi memori per komponen, (b) tangga konfigurasi untuk `project/configs/README.md`, (c) arsitektur model aset Pythia-14m, dan (d) alur satu langkah training terdistribusi.

### 3.1 Isi memori per komponen (per parameter atau per lapis)

| Komponen | Rumus byte | dtype | Contoh Llama-2-7B (6,74B; L 32, h 4.096, a 32, s 4.096, b 1) | Bisa dikurangi dengan |
|---|---|---|---|---|
| Bobot | 2Ψ (bf16) atau 4Ψ (fp32) | bf16 | 13,48 GB | FSDP/ZeRO-3 (÷N), TP, PP |
| Gradien | 2Ψ atau 4Ψ | bf16 | 13,48 GB | ZeRO-2 (÷N) |
| Master fp32 + m + v | 12Ψ (AdamW), 8Ψ (Muon) | fp32 | 80,88 GB | ZeRO-1 (÷N), Muon, Adafactor, optimizer 8-bit |
| Aktivasi per lapis | \(sbh(34 + 5as/h)\) | 16-bit | 3,25 GB/lapis → 104,2 GB untuk 32 lapis | FlashAttention (→ 34sbh = 0,57 GB/lapis, 18,3 GB total), checkpointing penuh (→ 2sbh/lapis + 1 lapis = 1,64 GB), micro-batch lebih kecil, sequence/context parallel |
| Logit untuk loss | \(s\cdot b\cdot V\cdot 4\) | fp32 | 0,52 GB (V 32.000) | loss terfusi/berpotongan (chunked) |

Semua angka di kolom contoh dihitung oleh `vektor_uji.py` [dijalankan] (sidecar `memori_vektor_uji`); konfigurasi Llama-2-7B adalah konfigurasi umum (L 32, h 4.096, a 32, V 32.000) yang dipakai sebagai contoh hitungan, bukan pengukuran.

### 3.2 Tangga konfigurasi `project/configs/README.md`

Rumus parameter gaya GPT-2 dengan embedding diikat (M12): \(N = Vd + Td + L(12d^2 + 13d) + 2d\).

| Nama | L | d | H | T | V | Parameter (dihitung) | Sumber angka |
|---|---|---|---|---|---|---|---|
| `smoke` | 2 | 16 | 2 | 16 | 88 | 8.256 | FOUNDATION-SPEC §3.4 (R13) |
| `mini` | 2 | 32 | 2 | 32 | 88 | 29.312 | FOUNDATION-SPEC §3.4 (R13) |
| `stories260k` (gaya Llama, GQA 4 KV) | 5 | 64 | 8 | 512 | 512 | 260.032 | FACTS (R01/R13) |
| `gpt2` (small) | 12 | 768 | 12 | 1.024 | 50.257 | 124.439.808 | config resmi; FACTS (R02/R12) |
| `gpt2-medium` | 24 | 1.024 | 16 | 1.024 | 50.257 | 354.823.168 | rumus di atas (konfigurasi GPT-2 medium) |
| `gpt2-large` | 36 | 1.280 | 20 | 1.024 | 50.257 | 774.030.080 | rumus di atas |
| `gpt2-xl` | 48 | 1.600 | 25 | 1.024 | 50.257 | 1.557.611.200 | rumus di atas |

Untuk tiap baris README sebaiknya menulis juga: 6N FLOPs per token, memori state AdamW (16 byte × N), dan perkiraan GPU-jam untuk "20 token per parameter" pada H100 dengan MFU 40% (aturan praktis, diberi label). Contoh `gpt2`: 20 × 124,4M = 2,49B token → 6ND = 1,86·10¹⁸ FLOPs → 1,3 GPU-jam H100 pada MFU 40%. Catatan wajib di README: paper GPT-2 menulis 117M dan 345M; README `openai/gpt-2` mengakui hitungan awal keliru (FACTS §3). Head count medium/large/xl (16/20/25) mengikuti konfigurasi GPT-2 yang umum dipakai; builder memverifikasi dari `config.json` resmi bila menautkan.

### 3.3 Arsitektur model aset: `EleutherAI/pythia-14m` (config dibaca transformers 5.27.1)

| Bagian | Operasi | Hyperparameter | Shape keluaran (B, T) | Parameter |
|---|---|---|---|---|
| `embed_in` | lookup | V 50.304, d 128 | (B, T, 128) | 6.438.912 |
| 6 × blok GPT-NeoX | LN → attention (QKV terfusi, RoPE pada 25% dimensi head: `partial_rotary_factor` 0,25, θ 10.000) ∥ LN → MLP 128→512→128 (residual paralel) | 4 head × 32 | (B, T, 128) | 198.272 per blok (QKV 49.536; dense 16.512; MLP 66.048 + 65.664; 2 LN 512) |
| `final_layer_norm` | LayerNorm | 128 | (B, T, 128) | 256 |
| `embed_out` | Linear tanpa bias, **tidak** diikat | 128 → 50.304 | (B, T, 50.304) | 6.438.912 |
| **Total** | | konteks 2.048 | | **14.067.712** (cocok dengan `sum(p.numel())`) |

Catatan untuk builder: 91,5% parameter Pythia-14m ada di dua tabel embedding; parameter non-embedding hanya ±1,19M. Ini contoh nyata mengapa Kaplan menghitung N non-embedding.

### 3.4 Alur satu langkah training terdistribusi (DDP, K micro-batch)

| # | Tahap | Data yang bergerak | Hambatan |
|---|---|---|---|
| 1 | data loader per rank | potongan batch berbeda per rank (seed berbeda) | I/O, tokenisasi |
| 2 | forward (autocast bf16) | aktivasi disimpan | memori aktivasi |
| 3 | backward micro-batch 1…K−1 di `no_sync()` | gradien menumpuk lokal | — |
| 4 | backward micro-batch K | bucket 25 MiB di-all-reduce sambil backward berjalan | bandwidth jaringan |
| 5 | `clip_grad_norm_` | norma lokal (DDP: gradien sudah sama di semua rank) | — |
| 6 | `optimizer.step()` | update lokal identik di semua rank | memori state |
| 7 | log (rank 0), checkpoint (rank 0) | — | penyimpanan |

FSDP menambah all-gather bobot sebelum forward/backward tiap unit dan reduce-scatter gradien sesudah backward; TP menambah all-reduce di dalam tiap lapis; PP mengganti langkah 2–4 dengan jadwal micro-batch antar tahap.

## 4. Kode terverifikasi & referensi fungsi

Versi terpasang di venv kursus (introspeksi 24 Des 2026): torch 2.16.0+cpu, transformers 5.27.1, accelerate 1.16.0. Semua skrip ada di `.work/scratch/riset-M16/py/` sebagai acuan builder.

### 4.1 `code/hitung_flops.py` — 6ND vs penghitung FLOPs [dijalankan]

```python
import torch
from torch.utils.flop_counter import FlopCounterMode      # kartu fungsi milik M12
def flops_fwd_bwd(model, idx):
    with FlopCounterMode(display=False) as fc:
        _, loss = model(idx, idx)
    fwd = fc.get_total_flops()
    with FlopCounterMode(display=False) as fc2:
        _, loss = model(idx, idx); loss.backward()
    return fwd, fc2.get_total_flops()
# GPT-2 small di device "meta": hanya shape, tanpa alokasi memori
with torch.device("meta"):
    m = GPT(Cfg(vocab_size=50257, block_size=1024, n_layer=12, n_head=12, n_embd=768))
    idx = torch.randint(0, 50257, (1, 1024))
fwd, tot = flops_fwd_bwd(m, idx)
N = sum(p.numel() for p in m.parameters())
print(fwd, tot, tot / fwd, tot / (6 * N * 1024))
```
Keluaran nyata: `291648307200 874944921600 3.0 1.1443797791780586`. Tabel tiga ukuran ada di §2.5. Bagian kedua berkas mengubah FLOPs menjadi GPU-jam dan biaya dengan argumen `--N --D --peak --mfu --harga` (rumus §2.7). Jebakan: `FlopCounterMode` hanya menghitung matmul/konvolusi (softmax, norm, aktivasi tidak), dan menghitung attention penuh walau causal (FACTS R12).

### 4.2 `code/memori_training.py` — rumus vs pengukuran [dijalankan]

```python
def saved_bytes(model, idx, tgt):
    seen = {}
    def pack(t):                                   # dipanggil untuk tiap tensor yang disimpan autograd
        st = t.untyped_storage(); seen[(st.data_ptr(), st.nbytes())] = st.nbytes()
        return t
    with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
        _, loss = model(idx, tgt)
    return sum(seen.values())                      # byte unik (storage yang sama dihitung sekali)

def state_bytes(opt):                              # state optimizer sesudah satu langkah
    return sum(v.numel() * v.element_size() for st in opt.state.values() for v in st.values() if torch.is_tensor(v))
```
Keluaran nyata (GPT mini gaya GPT-2 pre-LN, GELU, tanpa dropout, fp32):
```text
manual L4 d256 H8 T128 B4: per lapis 13.660.160 B; dikurangi bobot (3.145.728) dan mask (16.384) = 10.498.048 vs rumus 64sbh+4as²b = 10.485.760 (+0,12%)
manual L4 d256 H8 T256 B4: 25.186.304 vs 25.165.824 (+0,08%) | B8: 50.368.512 vs 50.331.648 (+0,07%) | d512: 41.967.616 vs 41.943.040 (+0,06%)
sdpa  (kernel flash CPU): 64,2 sbh per lapis (suku s² hilang)
checkpoint: tanpa 118.337.540 B, 0,448 s/langkah | dengan 8.941.572 B, 0,564 s/langkah | loss dan norma gradien identik (18,8972)
AdamW 8,0002 B/param state | SGD-momentum 4,0 | Muon+AdamW 4,657 | Adafactor 0,073 | (N = 470.528, param + grad = 8 B/param fp32)
```
Penjelasan untuk builder: "bobot yang dirujuk" muncul di hook karena backward `Linear` menyimpan referensi ke `weight`; itu bukan memori baru, jadi dikurangkan. Loss 173 pada uji checkpointing berasal dari inisialisasi bawaan `nn.Embedding` N(0,1) yang diikat ke head; tidak memengaruhi pengukuran memori.

### 4.3 Kerangka FSDP2 [smoke: 2 proses CPU gloo, 5 langkah]

```python
import torch, torch.distributed as dist
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import fully_shard, FSDPModule
dist.init_process_group("gloo")                          # GPU: "nccl"
mesh = init_device_mesh("cpu", (dist.get_world_size(),)) # GPU: init_device_mesh("cuda", (n,))
model = GPT(GPTConfig(vocab_size=88, block_size=16, n_layer=2, n_head=2, n_embd=16))
for blk in model.h:
    fully_shard(blk, mesh=mesh)                          # tiap blok = satu unit all-gather/reduce-scatter
fully_shard(model, mesh=mesh)                            # root terakhir
opt = torch.optim.AdamW(model.parameters(), lr=1e-2)     # optimizer dibuat SESUDAH fully_shard
```
Keluaran nyata (`torchrun --standalone --nproc_per_node=2`): `isinstance FSDPModule: True | tipe parameter: DTensor | placements: (Shard(dim=0),) | elemen lokal rank0 4128 dari 8256`, lalu loss 4,2932 → 4,2627 → 4,0720 → 3,9400 → 3,8378. Mixed precision di GPU: `fully_shard(blk, mesh=mesh, mp_policy=MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32))` [introspeksi: kelas dan field ada; tidak dijalankan karena CPU].

### 4.4 `project/llm_mini/train_ddp.py` [smoke: 2 proses CPU, Windows, gloo]

Acuan lengkap: `.work/scratch/riset-M16/py/train_ddp_ref.py` (±130 baris, berbasis `train_ref.py` R13). Inti yang berbeda dari `train.py`:
```python
ddp = int(os.environ.get("RANK", -1)) != -1                      # torchrun mengisi RANK/LOCAL_RANK/WORLD_SIZE
if ddp:
    backend = "nccl" if torch.cuda.is_available() else "gloo"     # Windows/CPU: hanya gloo
    dist.init_process_group(backend=backend)
    rank, local_rank, world = dist.get_rank(), int(os.environ["LOCAL_RANK"]), dist.get_world_size()
    device = f"cuda:{local_rank}" if backend == "nccl" else "cpu"
grad_accum = a.total_batch_tokens // (a.batch_size * a.block_size * world)   # token/langkah GLOBAL tetap
torch.manual_seed(1948 + rank)                                    # data beda per rank; bobot disamakan DDP (init_sync)
model = DDP(GPT(cfg).to(device), device_ids=[local_rank] if device.startswith("cuda") else None)
raw_model = model.module                                          # simpan & clip dari sini
for micro in range(grad_accum):
    sync = model.no_sync() if micro < grad_accum - 1 else nullcontext()   # all-reduce hanya micro terakhir
    with sync:
        _, loss = model(X, Y); (loss / grad_accum).backward()
...
if master: torch.save({...}, "ckpt.pt")                            # hanya rank 0
dist.destroy_process_group()
```
Keluaran nyata (24 Des 2026, `torchrun --standalone --nproc_per_node=2 train_ddp_ref.py --max_iters 20 --n_embd 16 --block_size 16 --check_equivalence`):
```text
world 2 | backend gloo | micro-batch 8x16 | grad_accum 2 | token/langkah 512
kesetaraan gradien DDP vs batch gabungan: max|selisih| = 2.98e-08 (norma 1.2834)
iter 0: train 4.4871 | val 4.4833
iter 10: train 3.7702 | val 3.7620
iter 20: train 3.4241 | val 3.4204
checksum bobot per rank: ['74.3266930157', '74.3266930157'] | sinkron: True
```
Waktu dinding 39 detik termasuk antrean slot torch mesin ini. Peringatan yang muncul di Windows dan aman diabaikan: `Failed to register signal handler for SIGHUP` / `SIGQUIT` (modul `signal` Windows tidak punya sinyal itu). Run ulang dengan rumus token/detik yang diperbaiki memberi angka loss, selisih gradien, dan checksum yang identik (deterministik) serta `iter 10: loss 3.7729 | lr 6.28e-03 | norm 0.996 | 11039 tok/s` (CPU, model 8.256 parameter, termasuk evaluasi). Metode `FSDPModule` yang ada (introspeksi): `unshard`, `reshard`, `set_requires_gradient_sync`, `set_reshard_after_backward`, `set_is_last_backward`, `set_modules_to_backward_prefetch`.

### 4.5 `code/evaluasi_checkpoint.py` — checkpoint publik → sidecar [dijalankan]

```python
from transformers import AutoTokenizer, GPTNeoXForCausalLM
from huggingface_hub import hf_hub_download
REPO = "EleutherAI/pythia-14m"
for s in [0, 16, 64, 128, 256, 512, 1000, 2000, 4000, 10000, 33000, 143000]:
    hf_hub_download(REPO, "model.safetensors", revision=f"step{s}")              # 28.143.920 byte per checkpoint
    model = GPTNeoXForCausalLM.from_pretrained(REPO, revision=f"step{s}",
                attn_implementation="eager", dtype=torch.float32).eval()          # eager: agar attentions terisi
    ...  # loss teks, loss teks diacak, loss ulangan 1/2, skor head induction & prev-token, greedy, top-5
```
Fakta nyata: repo punya 155 branch (`main` + 154 `stepN`); 12 checkpoint = 337.727.040 byte, ±4–5 detik per checkpoint (±6 MB/s saat itu); seluruh evaluasi < 1 menit sesudah unduhan. **Jebakan yang terukur:** tanpa `dtype`, model termuat `torch.float16` (dtype tersimpan); fp16 + `eager` → semua loss NaN di step143000; fp16 + sdpa bawaan → 3,5216; float32 → 3,5198.

### 4.6 Kartu fungsi (`meta.fns`)

**`torch.distributed.fsdp.fully_shard`** (torch 2.16.0; dok: https://docs.pytorch.org/docs/stable/distributed.fsdp.fully_shard.html [dicek 200])
```text
fully_shard(module, *, mesh=None, reshard_after_forward=None, shard_placement_fn=None,
            mp_policy=MixedPrecisionPolicy(param_dtype=None, reduce_dtype=None, output_dtype=None, cast_forward_inputs=True, param_dtype_override_fn=None),
            offload_policy=OffloadPolicy(), ignored_params=None, dp_mesh_dims=None)
```
| parameter | tipe | default | arti |
|---|---|---|---|
| module | `nn.Module` (atau list) | — | modul yang parameternya dipecah; dipanggil dari dalam ke luar, root terakhir |
| mesh | `DeviceMesh \| None` | None | mesh data-parallel; None → mesh 1D seluruh world |
| reshard_after_forward | `bool \| int \| None` | None | True: lepas bobot sesudah forward (all-gather lagi di backward); False: simpan; None: True untuk non-root, False untuk root; int: reshard ke ukuran world lebih kecil |
| shard_placement_fn | callable | None | atur dimensi shard per parameter (default `Shard(0)`) |
| mp_policy | `MixedPrecisionPolicy` | semua None | dtype parameter, reduksi, dan keluaran |
| offload_policy | `OffloadPolicy` | `OffloadPolicy()` | `CPUOffloadPolicy` untuk memindah state ke CPU |
| ignored_params | `set[nn.Parameter] \| None` | None | parameter yang tidak dipecah |
| dp_mesh_dims | `DataParallelMeshDims \| None` | None | dimensi mesh untuk DP pada mesh multi-dimensi (baru) |

Return: modul yang sama, kelasnya diubah dinamis menjadi subkelas `FSDPModule` (metode `unshard`, `reshard`, `set_requires_gradient_sync`, dsb.); parameter menjadi `DTensor` dengan placement `Shard(dim=0)` (terverifikasi smoke). Jebakan: buat optimizer **sesudah** `fully_shard`; `state_dict()` berisi DTensor (pakai API `torch.distributed.checkpoint`); jangan bungkus hanya root karena seluruh model akan di-all-gather sekaligus; FSDP1 (`FullyShardedDataParallel`) masih diekspor tetapi FSDP2 adalah jalur baru.

**`torch.nn.parallel.DistributedDataParallel`** (torch 2.16.0; dok: https://docs.pytorch.org/docs/stable/generated/torch.nn.parallel.DistributedDataParallel.html [dicek 200])
```text
DistributedDataParallel(module, device_ids=None, output_device=None, dim=0, broadcast_buffers=None, init_sync=True,
    process_group=None, bucket_cap_mb=None, find_unused_parameters=False, check_reduction=False,
    gradient_as_bucket_view=False, static_graph=False, delay_all_reduce_named_params=None,
    param_to_hook_all_reduce=None, mixed_precision=None, device_mesh=None, skip_all_reduce_unused_params=False,
    bucket_cap_mb_list=None, batched_grad_copy=False, forward_sync_buffers=None, lazy_bucket_allocation=False)
```
| parameter | tipe | default | arti |
|---|---|---|---|
| module | `nn.Module` | — | model di device rank ini |
| device_ids | `list[int] \| None` | None | GPU tunggal: `[local_rank]`; CPU: None |
| broadcast_buffers | `bool \| None` | None | **deprecated sejak 2.13** → `forward_sync_buffers` |
| init_sync | bool | True | sinkron awal: cek shape, siarkan parameter dan buffer rank 0 |
| bucket_cap_mb | `int \| None` | None | ukuran bucket gradien; None = 25 MiB |
| find_unused_parameters | bool | False | True bila sebagian parameter tidak dipakai di forward (lebih lambat) |
| gradient_as_bucket_view | bool | False | gradien menjadi view bucket (hemat memori) |
| static_graph | bool | False | graf tetap antar iterasi → optimasi tambahan |
| skip_all_reduce_unused_params | bool | False | lewati reduksi parameter tak terpakai (harus konsisten antar rank) |
| bucket_cap_mb_list, batched_grad_copy, forward_sync_buffers, lazy_bucket_allocation | — | None/False | opsi baru 2.x; `lazy_bucket_allocation` mengalokasi bucket saat gradien siap |

Return: modul pembungkus; `model.module` = model asli. Metode: `no_sync()` (konteks tanpa all-reduce, untuk akumulasi), `join()`, `register_comm_hook()`. Jebakan: simpan/clip dari `model.module`; semua rank wajib menjalankan forward/backward dengan jumlah langkah sama (atau `join()`), kalau tidak macet; set seed data berbeda per rank; DDP merata-rata gradien (bukan menjumlah), jadi LR tidak perlu dibagi world size.

**`torch.utils.checkpoint.checkpoint`** (torch 2.16.0; dok: https://docs.pytorch.org/docs/stable/checkpoint.html [dicek 200])
```text
checkpoint(function=None, *args, use_reentrant: bool | None = None, preserve_rng_state: bool = True,
           context_fn=noop_context_fn, determinism_check: str = 'default', debug: bool = False,
           early_stop: bool = True, respect_saved_tensors_hooks: bool | None = None, **kwargs)
```
| parameter | tipe | default | arti |
|---|---|---|---|
| function | callable | — | fungsi/modul yang aktivasinya tidak disimpan |
| *args | tensor | — | input; inilah yang disimpan |
| use_reentrant | `bool \| None` | None | **wajib diisi eksplisit**; tanpa itu muncul peringatan "In a future release, calling checkpoint without use_reentrant will raise an exception. use_reentrant=False is recommended" (terverifikasi) |
| preserve_rng_state | bool | True | simpan state RNG agar dropout sama saat dihitung ulang |
| context_fn | callable | noop | dipakai untuk selective checkpointing (kebijakan operasi yang disimpan) |
| determinism_check | str | 'default' | cek metadata tensor hasil hitung ulang sama |
| debug, early_stop, respect_saved_tensors_hooks | — | False/True/None | diagnostik; berhenti hitung ulang sesudah tensor yang dibutuhkan didapat |

Return: keluaran `function(*args)`. Jebakan: dengan `use_reentrant=True` input harus `requires_grad` atau gradien hilang; jangan checkpoint lapis yang memakai state mutable; `checkpoint_sequential(functions, segments, input, use_reentrant=None)` untuk Sequential.

**`torch.amp.GradScaler`** (torch 2.16.0; dok: https://docs.pytorch.org/docs/stable/amp.html [dicek 200])
```text
GradScaler(device: str | None = None, init_scale: float = 65536.0, growth_factor: float = 2.0,
           backoff_factor: float = 0.5, growth_interval: int = 2000, enabled: bool = True)
```
| parameter | tipe | default | arti |
|---|---|---|---|
| device | `str \| None` | None | None berperilaku seperti "cuda" (terverifikasi: di mesin CPU muncul "GradScaler is enabled, but CUDA is not available. Disabling."); `GradScaler("cpu")` aktif |
| init_scale | float | 65536.0 | faktor skala awal (2¹⁶) |
| growth_factor | float | 2.0 | pengali sesudah `growth_interval` langkah tanpa inf/NaN |
| backoff_factor | float | 0.5 | pengali saat inf/NaN (langkah dilewati) |
| growth_interval | int | 2000 | jumlah langkah bersih sebelum skala naik |
| enabled | bool | True | False → semua metode menjadi no-op (pola `enabled=(dtype == "float16")`) |

Pola: `scaler.scale(loss).backward(); scaler.unscale_(opt); clip_grad_norm_(...); scaler.step(opt); scaler.update()`. Jebakan: hanya perlu untuk float16; `torch.cuda.amp.GradScaler(...)` memicu peringatan deprecated (terverifikasi); `unscale_` wajib sebelum clipping.

**`accelerate.Accelerator`** (accelerate 1.16.0; dok: https://huggingface.co/docs/accelerate/package_reference/accelerator [dicek 200])
```text
Accelerator(device_placement=True, split_batches=<sentinel>, mixed_precision=None, gradient_accumulation_steps=1, cpu=False,
    dataloader_config=None, deepspeed_plugin=None, fsdp_plugin=None, torch_tp_plugin=None, megatron_lm_plugin=None,
    rng_types=None, log_with=None, project_dir=None, project_config=None, gradient_accumulation_plugin=None,
    step_scheduler_with_optimizer=True, kwargs_handlers=None, dynamo_backend=None, dynamo_plugin=None,
    deepspeed_plugins=None, parallelism_config=None)
```
| parameter | tipe | default | arti |
|---|---|---|---|
| mixed_precision | `str \| None` | None | "no", "fp16", "bf16", "fp8" (None = dari konfigurasi/env) |
| gradient_accumulation_steps | int | 1 | dipakai `accelerate.accumulate(model)` |
| cpu | bool | False | paksa CPU |
| fsdp_plugin / deepspeed_plugin / torch_tp_plugin / megatron_lm_plugin | plugin | None | backend distribusi |
| parallelism_config | `ParallelismConfig \| None` | None | konfigurasi paralelisme gabungan (baru) |
| split_batches | (sentinel) | — | nilai default berupa objek penanda; atur lewat `dataloader_config` |

Metode terverifikasi ada: `prepare`, `backward`, `accumulate`, `autocast`, `clip_grad_norm_(parameters, max_norm, norm_type=2)`, `gather`, `gather_for_metrics`, `save_state`, `load_state`, `wait_for_everyone`, `print`, `unwrap_model`, `no_sync`, `end_training`, `free_memory`. Smoke [dijalankan]: `Accelerator(cpu=True, gradient_accumulation_steps=2)` → device cpu, `num_processes` 1, `mixed_precision` "no", `DistributedType.NO`; `sync_gradients` bergantian False/True. Jebakan: `prepare` mengembalikan objek dalam urutan yang sama dengan argumen; panggil `accelerator.backward(loss)`, bukan `loss.backward()`; peluncuran multi-proses lewat `accelerate launch` atau `torchrun`.

**`torchrun`** (= `python -m torch.distributed.run`, torch 2.16.0; dok: https://docs.pytorch.org/docs/stable/elastic/run.html [dicek 200]). Opsi penting dari introspeksi parser (default): `--nnodes` ('1:1'), `--nproc-per-node`/`--nproc_per_node` ('1'), `--standalone` (False; rendezvous lokal otomatis), `--rdzv-backend` ('static'), `--rdzv-endpoint` (''), `--rdzv-id` ('none'), `--node-rank` (0), `--master-addr` ('127.0.0.1'), `--master-port` (None), `--max-restarts` (0), `--monitor-interval` (0.1), `--start-method` ('spawn'), `--log-dir` (None), `-r/--redirects` ('0'), `-t/--tee` ('0'), `--local-ranks-filter` (''), `--numa-binding` (None), `--signals-to-handle` ('SIGTERM,SIGINT,SIGHUP,SIGQUIT'), `--virtual-local-rank` (False). Lingkungan untuk worker: `RANK`, `LOCAL_RANK`, `WORLD_SIZE`, `MASTER_ADDR`, `MASTER_PORT`. Jebakan Windows: peringatan SIGHUP/SIGQUIT tidak berbahaya; backend gloo; satu node: `torchrun --standalone --nproc_per_node=8 train.py`; multi-node: `--nnodes=2 --node-rank=… --rdzv-backend=c10d --rdzv-endpoint=host:port`.

**`transformers.TrainingArguments`** (transformers 5.27.1; dok: https://huggingface.co/docs/transformers/main_classes/trainer [dicek 200]). 114 field dataclass. Default relevan (introspeksi): `per_device_train_batch_size` 8, `num_train_epochs` 3.0, `max_steps` −1, `learning_rate` 5e-05, `lr_scheduler_type` 'linear', `warmup_steps` 0, `optim` 'adamw_torch_fused', `weight_decay` 0.0, `adam_beta1` 0.9, `adam_beta2` 0.999, `adam_epsilon` 1e-08, `max_grad_norm` 1.0, `gradient_accumulation_steps` 1, `bf16` False, `fp16` False, `gradient_checkpointing` None, `torch_compile` False, `logging_steps` 500, `report_to` 'none', `eval_strategy` 'no', `save_strategy` 'steps', `seed` 42, `average_tokens_across_devices` True, `include_num_input_tokens_seen` 'no', `fsdp` None, `ddp_backend` None.
- **Nama parameter yang sudah dihapus di versi terpasang** (cek `dataclasses.fields`): `evaluation_strategy` (→ `eval_strategy`), `warmup_ratio` (TypeError terverifikasi; pakai `warmup_steps`), `no_cuda` (→ `use_cpu`), `overwrite_output_dir`, `logging_dir`, `group_by_length`, `fp8`, `half_precision_backend`, `fp16_backend`, `per_gpu_train_batch_size`, `use_mps_device`, `torchdynamo`, `save_safetensors`, `include_tokens_per_second`, `tpu_num_cores`, `jit_mode_eval`, `use_ipex`, `fp16_opt_level`, `ray_scope`, `push_to_hub_token`, `dispatch_batches`, `split_batches`, `include_inputs_for_metrics`.
- Ada dan relevan untuk modul ini: `bf16`, `fp16`, `tf32`, `gradient_checkpointing`, `gradient_checkpointing_kwargs`, `fsdp`, `fsdp_config`, `deepspeed`, `ddp_backend`, `ddp_find_unused_parameters`, `torch_compile`, `accelerator_config`, `parallelism_config`, `use_liger_kernel`, `average_tokens_across_devices`.
- Jebakan: dengan `warmup_steps` > 0 dan scheduler cosine, LR langkah pertama = 0 (terverifikasi pada smoke: log langkah 1 `learning_rate 0`; FACTS R05).

**`transformers.Trainer`** (transformers 5.27.1)
```text
Trainer(model=None, args=None, data_collator=None, train_dataset=None, eval_dataset=None, processing_class=None,
        model_init=None, compute_loss_func=None, compute_metrics=None, callbacks=None, optimizers=(None, None),
        optimizer_cls_and_kwargs=None, preprocess_logits_for_metrics=None)
Trainer.train(resume_from_checkpoint=None, trial=None, ignore_keys_for_eval=None) -> TrainOutput
```
| parameter | tipe | default | arti |
|---|---|---|---|
| model | `PreTrainedModel \| nn.Module` | None | model yang mengembalikan `loss` saat diberi `labels` |
| args | `TrainingArguments` | None | None → `TrainingArguments(output_dir="tmp_trainer")` (source terpasang) |
| data_collator | callable | None | penggabung batch |
| train_dataset / eval_dataset | Dataset | None | data |
| processing_class | tokenizer/processor | None | pengganti argumen lama `tokenizer` |
| compute_loss_func | callable | None | loss kustom |
| optimizers | (optimizer, scheduler) | (None, None) | override optimizer/scheduler |
| optimizer_cls_and_kwargs | (kelas, kwargs) | None | buat optimizer dengan kelas kustom (mis. `torch.optim.Muon` untuk eksperimen) |

Return `train()`: `TrainOutput(global_step, training_loss, metrics)`. Smoke [dijalankan]: GPT-2 acak 2 lapis, 4 langkah, `use_cpu=True`, batch 4 × akumulasi 2: loss 4,339 → 4,336, `global_step` 4, ±0,5 detik; `metrics['total_flos']` = 156.499.968 = 6 × 25.472 (parameter non-embedding) × 1.024 token, persis konvensi Kaplan. Jebakan: argumen `tokenizer` sudah diganti `processing_class`; `total_flos` tidak memasukkan attention dan embedding.

## 5. Angka penting & praktik industri

### 5.1 Compute dan biaya model nyata (deliverable 2; sidecar `model_nyata_compute`)

| Model (tahun) | N | Token D | Compute | Perangkat & waktu | Biaya resmi | Sumber (dibuka 24 Des 2026) |
|---|---|---|---|---|---|---|
| GPT-2 1.5B (2019) | 1,5B | — | — | 32 TPU v3 × 168 jam | ≈ $43K (estimasi Karpathy, $8/jam/TPUv3) | nanochat `dev/LEADERBOARD.md` |
| GPT-3 175B (2020) | 174,6B | 300B | 3,14·10²³ FLOPs (3,64·10³ PF-days) | tidak dirinci | tidak dinyatakan | arXiv 2005.14165 Tabel D.1 |
| Chinchilla 70B (2022) | 70B | 1,4T | = anggaran Gopher 5,76·10²³ | TPUv3/TPUv4 | tidak dinyatakan | arXiv 2203.15556 |
| PaLM 540B (2022) | 540B | 780B | 2,56·10²⁴ | 6.144 TPU v4; MFU 46,2%, HFU 57,8% | tidak dinyatakan | arXiv 2204.02311 |
| Llama 2 70B (2023) | 70B | 2T | 8,4·10²³ (6ND, hitungan kita) | 1.720.320 GPU-jam A100-80GB | tidak dinyatakan; keluarga 3.311.616 GPU-jam, 539 tCO₂eq | arXiv 2307.09288 Tabel 2 |
| Llama 3 405B (2024) | 405B | 15,6T | 3,8·10²⁵ | hingga 16K H100; MFU 38–43%; 30,84M GPU-jam | tidak dinyatakan | arXiv 2407.21783; kartu model Llama 3.1 |
| DeepSeek-V3 (Des 2024) | 671B total / 37B aktif | 14,8T | 3,29·10²⁴ (6·N_aktif·D, hitungan kita) | 2.048 H800; 2,788M GPU-jam (pretrain 2.664K, konteks 119K, post 5K) | $5,576M **dengan asumsi sewa $2/GPU-jam**, hanya run resmi | arXiv 2412.19437 Tabel 1 |
| DeepSeek-V4-Pro / Flash (Apr 2026) | 1,6T / 49B aktif; 284B / 13B aktif | 33T / 32T | tidak dinyatakan | tidak dinyatakan | tidak dinyatakan | arXiv 2606.19348 (FACTS R00/R01) |
| nanochat setara GPT-2 (2026) | tidak dicek | — | 4,33·10¹⁹ (`total_training_flops`) | 8×H100; 3,04 jam → 1,65 jam (14 Mar 2026) | ±$48 | nanochat README/LEADERBOARD (FACTS R13) |
| Model tertutup 2026 (GPT-6.x, Claude 5.x, Gemini 4) | tidak dipublikasikan | tidak dipublikasikan | Anthropic: sebagian besar model Claude rilisan 2026 < 10²⁶ FLOPs (**klaim vendor**) | tidak dipublikasikan | tidak dipublikasikan | R01 / FACTS §4 |

Peringatan cakupan wajib di halaman: semua angka adalah run akhir resmi atau hitungan 6ND; tidak termasuk riset, ablation, data, staf (Epoch: 29–49%), run gagal, dan post-training kecuali disebut. Ukuran model nanochat untuk rekor itu tidak saya verifikasi; jangan tampilkan N untuk baris itu tanpa membuka `nanochat/gpt.py` atau log run.

### 5.2 Perangkat keras dan harga

- **Puncak bf16 dense:** A100 312 TFLOPS, H100 SXM 989 TFLOPS, B200 2,25 PFLOPS, GB200 2,5 PFLOPS, TPU v4 275 TFLOPS (sidecar `gpu_puncak`). FP8 H100 2,0·10¹⁵, B200 4,5·10¹⁵; FP4 B200 9,0·10¹⁵ (JAX scaling book).
- **Jaringan:** H100 ±450 GB/s egress per GPU di domain NVLink; tiap node ±400 GB/s ke InfiniBand (JAX scaling book). Aturan praktis: TP di dalam node, DP/PP antar node.
- **Harga sewa publik 1 GPU B200, 28 Mar 2026 (situs CS336):** Modal $6,25/jam; Lambda $6,69; RunPod $4,99; Nebius $5,50 ($3,05 preemptible); Together $7,49 (minimal 8 GPU). H100 ±$3/GPU-jam (README nanochat, FACTS R13); H800 $2/GPU-jam (asumsi paper DeepSeek-V3). Harga ini berubah bulanan; tampilkan dengan tanggal.

### 5.3 Hyperparameter tipikal (bersumber; sisanya aturan praktis)

| Hal | Nilai | Sumber/label |
|---|---|---|
| AdamW β | (0,9; 0,95) untuk pretraining | Llama 2 (FACTS R05); nanoGPT (R13) |
| weight decay | 0,1 (matriks saja; OLMo 2 juga tanpa embedding) | Llama 2; OLMo 2; DeepSeek-V4 (AdamW dan Muon) |
| clipping | 1,0 | Llama 2, DeepSeek-V3 |
| warmup | 2.000 (Llama 2, DeepSeek-V3: 2K langkah), 8.000 (Llama 3 405B) | paper |
| LR akhir | 10% puncak (Llama 2, DeepSeek-V4-Pro; DeepSeek-V3 10% lalu 3,3% untuk 167B token terakhir), 1% (Llama 3 405B) | paper |
| batch | 2M token (Pythia) → 16M (Llama 3) → 62,9M (DeepSeek-V3) → 94,4M (DeepSeek-V4-Pro) | paper |
| z-loss | 10⁻⁴·log²Z (PaLM); bobot 10⁻⁵ (OLMo 2) | paper |
| presisi | bf16 + master fp32 (umum); FP8 (DeepSeek-V3, nanochat `--fp8`); FP4 untuk bobot expert (DeepSeek-V4) | paper/README |
| MFU yang "baik" | 38–46% di ribuan GPU (Llama 3, PaLM) | aturan praktis dari angka resmi |
| token per parameter | ±20 (Chinchilla optimal); 38,5 (Llama 3 405B); jauh lebih tinggi untuk model kecil | paper; aturan praktis |

### 5.4 Keandalan cluster

Llama 3 405B, 54 hari: 466 interupsi job (47 terencana); ±78% interupsi tak terduga dikaitkan dengan masalah perangkat keras terkonfirmasi atau terduga. DeepSeek-V3: "we did not experience any irrecoverable loss spikes or perform any rollbacks". DeepSeek-V4: rollback sederhana tidak mencegah spike berulang; dua teknik baru (Anticipatory Routing, SwiGLU Clamping) dan kernel deterministik untuk debugging. Konsekuensi untuk kurikulum: checkpoint berkala, resume otomatis, dan deteksi anomali adalah bagian dari "training skala besar", bukan tambahan.

## 6. Perkembangan terbaru 2025–2026

| Tanggal | Peristiwa | Sumber primer | Mengapa penting untuk modul ini |
|---|---|---|---|
| Feb 2025 | Moonlight: Muon diskalakan (wd + skala update), klaim ±2× efisiensi compute | arXiv 2502.16982 | awal adopsi Muon di skala besar |
| Jul 2025 | Kimi K2: MuonClip, 15,5T token tanpa loss spike | arXiv 2507.20534 | Muon + teknik stabilitas di skala triliunan parameter |
| Sep 2025 | Wen dkk.: speedup optimizer alternatif hanya 1,1× pada 1,2B dengan tuning adil | arXiv 2509.02046 | bantahan klaim efisiensi |
| Sep 2025 | NVIDIA: pretraining NVFP4 12B, 10T token, setara FP8 | arXiv 2509.25149 | presisi 4-bit untuk training |
| Okt–Des 2025 | speedrun: NorMuon (#41), batch size schedule (#46), MTP (#53); rekor 1,940 menit (26 Des 2025) | README modded-nanogpt | efisiensi algoritmik yang terukur |
| Jan–Mar 2026 | nanochat time-to-GPT-2 3,04 → 1,65 jam di 8×H100 (sebagian dari "autoresearch" oleh agent) | README/LEADERBOARD nanochat (FACTS R13) | biaya mencapai GPT-2 ±$48 |
| 26 Apr 2026 | DeepSeek-V4: Muon + AdamW, FP4 expert, batch hingga 94,4M token, 32–33T token, Anticipatory Routing, SwiGLU Clamping, determinisme | arXiv 2606.19348 | resep frontier terbuka paling rinci 2026 |
| Spring 2026 | CS336 Spring 2026: kuliah Parallelism (dua bagian) dan Scaling Laws terekam | YouTube Stanford Online (§12) | sumber belajar terbaru |
| 2 Jun 2026 | Hukum spektral Muon: lapis akhir masuk zona gagal Newton–Schulz di skala frontier | arXiv 2606.04058 | menjelaskan iterasi NS lebih banyak |
| 30 Agu 2026 | speedrun 0,665 menit (39,9 detik), satu rekor memangkas 41% | README; Epoch AI (6 Okt 2026) | deret waktu efisiensi untuk `s-kurva-loss` |
| 22 Nov – 4 Des 2026 | OpenAI "Perplexity and Intelligence", METR (percepatan loss 2026), Anthropic (RL tanpa perubahan loss) | R01 / FACTS-RISET | kurva loss antar-generasi dan batas "loss = kemampuan" |
| 17 Des 2026 | torch 2.16.0 menyediakan `fully_shard` (FSDP2; smoke CPU berhasil di §4.3) dan `torch.optim.Muon` (ada sejak 2.9) | FACTS §2 + introspeksi | API kartu fungsi modul ini |

Yang **belum** terjadi/tidak ditemukan: angka compute resmi model tertutup 2026; GPU-jam DeepSeek-V4.

## 7. Spesifikasi lab interaktif

Semua lab dihitung di browser dari rumus di §2 atau dimuat dari sidecar `research/data/R16-training-skala.json` (dikemas builder sebagai skrip klasik). Vektor uji dihitung `vektor_uji.py` [dijalankan]; toleransi relatif 10⁻³ kecuali disebut.

### 7.1 `lab-chinchilla` — Kalkulator Scaling Law (2D, kalkulator)

- **Tujuan / yang harus disadari:** untuk anggaran tetap ada ukuran model terbaik; lembahnya datar; dan konstanta yang berbeda memberi jawaban berbeda (scaling law = fit).
- **Data:** `scaling_law_konstanta` (tiga preset: Hoffmann dibulatkan, Hoffmann TeX, Besiroglu 2024; plus Kaplan untuk perbandingan \(N\propto C^{0{,}73}\)) dan `vektor_uji_chinchilla.model_nyata` (GPT-3, Gopher, Chinchilla, Llama 2 70B, Llama 3 405B, Pythia 12B, DeepSeek-V3 dengan N aktif + label "MoE: di luar cakupan fit dense").
- **Algoritma:** `L(N,D)=E+A/N^α+B/D^β`; `G=(αA/(βB))^(1/(α+β))`; `Nopt=G·(C/6)^(β/(α+β))`; `Dopt=(C/6)/Nopt`. Kontur: grid log N ∈ [10⁷, 10¹³] × log D ∈ [10⁹, 10¹⁴], 120 × 120 titik, garis isoFLOP \(D = C/(6N)\) untuk C terpilih, garis optimum (lokus Nopt, Dopt untuk C 10¹⁸–10²⁷). Panel kedua: kurva isoFLOP L vs log N untuk C terpilih dengan titik lembah.
- **Kontrol:** C (slider log 10¹⁸–10²⁷, default 5,76·10²³ = anggaran Gopher); preset konstanta (default Hoffmann dibulatkan); toggle "tampilkan model nyata"; toggle "garis Kaplan" (N ∝ C^0,73 dikalibrasi lewat titik Chinchilla, label "ilustrasi kemiringan").
- **Visual:** kontur log-log dengan skala warna sekuensial; titik model berlabel; panel angka (Nopt, Dopt, D/N, L*, FLOPs, PF-days = C/8,64·10¹⁹).
- **Vektor uji:**
  1. Hoffmann bulat, C = 10²¹ → Nopt 1,824·10⁹, Dopt 9,136·10¹⁰, D/N 50,08, L* 2,3289, a 0,4516.
  2. Hoffmann bulat, C = 5,76·10²³ → 3,219·10¹⁰; 2,982·10¹²; 92,65; 1,9307.
  3. Besiroglu, C = 5,76·10²³ → 7,225·10¹⁰; 1,329·10¹²; 18,39; 1,9744.
  4. Hoffmann TeX, C = 3,8·10²⁵ → 2,729·10¹¹; 2,321·10¹³; 85,06; 1,8110.
  5. Isoflop Hoffmann bulat C = 10²¹: L(10⁸) 2,6198; L(10⁹) 2,3400; L(10¹⁰) 2,4160.
  6. Model nyata (bulat): Chinchilla 70B/1,4T → C 5,88·10²³, L 1,9366; GPT-3 175B/300B → L 2,0023 (L* pada C sama 1,9541).
- **Kasus tepi:** C < 10¹⁸ atau > 10²⁷ → tampilkan "ekstrapolasi jauh di luar rentang fit (70M–16B parameter)"; D/N < 1 → peringatan; MoE → ikon peringatan.

### 7.2 `lab-memori-training` — Ke Mana Perginya Memori GPU (2D, kalkulator)

- **Yang harus disadari:** state optimizer mendominasi pada batch kecil, aktivasi mendominasi pada sekuens panjang; presisi campuran tidak mengurangi 16 byte/parameter; FlashAttention dan checkpointing menyerang aktivasi; ZeRO/FSDP menyerang state.
- **Data:** rumus §2.3; preset konfigurasi: GPT-2 small (124,44M; L 12, h 768, a 12, V 50.257), "7B gaya Llama-2" (6,74B; 32; 4.096; 32; 32.000), "70B" (70B; 80; 8.192; 64; 32.000 — konfigurasi contoh, label "ilustrasi"), plus kustom.
- **Algoritma:**
  - `bw = (fp32?4:2)`, `bg = bw`, `master = (campuran?4:0)`, `kopt = {adamw:8, muon:4, sgdm:4, adafactor:0}` (bf16 murni: kopt × 0,5).
  - `W=N·bw`, `G=N·bg`, `O=N·(master+kopt)`; ZeRO tahap ≥ 1: `O/=Nd`; ≥ 2: `G/=Nd`; 3/FSDP: `W/=Nd`.
  - `sbh=s·b·h`; `lapis = sbh·(34 + (flash?0:5·a·s/h))` byte; aktivasi: tanpa = `L·lapis`; selektif = `L·sbh·34`; penuh = `L·2·sbh + lapis`.
  - `logit = s·b·V·4`. Total vs VRAM.
- **Kontrol:** N (atau preset), presisi {fp32, bf16 campuran, bf16 murni}, optimizer, b (1–64), s (128–131.072, log), checkpointing {tanpa, selektif, penuh}, flash on/off, Nd (1–1.024), tahap ZeRO {0,1,2,3}, VRAM {24, 40, 80, 141, 192 GB}.
- **Visual:** batang bertumpuk lima warna (bobot, gradien, state, aktivasi, logit) dengan garis VRAM merah; teks "muat / tidak muat"; tooltip byte per parameter.
- **Vektor uji** (GB = 10⁹ byte):
  1. 7B gaya Llama-2, b 1, s 4.096, bf16 campuran, AdamW, tanpa flash/ckpt → bobot 13,48; gradien 13,48; state 80,88; aktivasi 104,153; logit 0,524; total 212,517.
  2. Sama + flash → aktivasi 18,254; total 126,618.
  3. Sama + flash + ckpt penuh → aktivasi 1,644; total 110,008.
  4. GPT-2 small fp32, b 8, s 1.024 → 0,498 / 0,498 / 0,996 / 8,607 / logit 1,647 / total 12,245.
  5. ZeRO Ψ 7,5B, Nd 64 → tahap 0: 120,0; 1: 31,406; 2: 16,641; 3: 1,875 (cocok paper: 120 / 31,4 / 16,6 / 1,9).
- **Kasus tepi:** b = 0 → aktivasi 0; Nd = 1 → ZeRO tidak berpengaruh; s sangat besar tanpa flash → tampilkan suku s² dominan.

### 7.3 `lab-topologi-3d` — Training Terdistribusi (3D, simulasi)

- **Yang harus disadari:** setiap skema memindahkan hambatan: DDP → memori; FSDP → komunikasi 1,5×; TP → komunikasi sangat sering (butuh NVLink); PP → gelembung; EP → all-to-all tak seimbang.
- **Visual 3D (`V3`):** n GPU (2–16, default 8) sebagai kotak di dua "node" (4 per node); tiap kotak berisi menara mini (`v.tower`) yang tingginya = memori per GPU berwarna per komponen; jalur data animasi `v.flow` (paket kecil): biru = data/aktivasi, oranye = gradien, hijau = parameter, ungu = token MoE. Kabel NVLink tebal di dalam node, IB tipis antar node. Timeline 2D di bawah (`v.lanes`): per GPU, blok forward/backward/komunikasi/menganggur.
- **Algoritma per skema** (Ψ parameter, bf16 2 byte, N GPU, t derajat TP, p tahap PP, m micro-batch):
  - DDP: memori/GPU 16Ψ; komunikasi/GPU per langkah \(2\frac{N-1}{N}\cdot2\Psi\) byte (all-reduce).
  - FSDP: memori 16Ψ/N (+ satu unit unsharded); komunikasi \(3\frac{N-1}{N}\cdot2\Psi\).
  - TP: memori 16Ψ/t; komunikasi per lapis \(4\cdot2\frac{t-1}{t}\cdot bsh\cdot2\).
  - PP: memori 16Ψ/p; aktivasi antar tahap bsh·2 byte per micro-batch; gelembung \((p-1)/(m+p-1)\).
  - EP: token per GPU dikirim ke top-k expert: dispatch + combine ≈ \(2\cdot T_{gpu}\cdot k\cdot h\cdot2\cdot\frac{N-1}{N}\) byte (perkiraan kasar; rinci M19).
  - Waktu komunikasi = byte ÷ bandwidth (NVLink 450 GB/s, IB 50 GB/s per GPU — angka IB adalah 400 GB/s per node ÷ 8, aturan praktis).
- **Kontrol:** skema (5 tombol), N, Ψ (preset 124M/7B/70B), t, p, m, k; tombol "putar satu langkah".
- **Vektor uji:**
  1. DDP Ψ 7B, N 8 → 24,500 GB/GPU; waktu ideal pada 450 GB/s 0,0544 s.
  2. FSDP Ψ 7B, N 8 → 36,750 GB/GPU; N 64 → 41,344 GB.
  3. PP p 4: m 1 → gelembung 75,00%; m 4 → 42,86%; m 8 → 27,27%; m 32 → 8,57%; p 8 m 32 → 17,95%.
  4. TP b 1, s 4.096, h 4.096, t 8 → 0,2349 GB per lapis per langkah.
  5. DDP Ψ 124,44M, N 2 → 0,249 GB (sesuai smoke `train_ddp.py` skala GPT-2 small).
- **Kasus tepi:** N = 1 → komunikasi 0; m < p → peringatan "gelembung > 50%"; TP lintas node → bandwidth IB dan peringatan.

### 7.4 `lab-biaya-training` — Estimator Biaya Training (2D, kalkulator)

- **Yang harus disadari:** biaya run final dapat dihitung kasar dengan empat angka (N, D, MFU, harga), tetapi itu bukan total biaya model.
- **Data:** `model_nyata_compute`, `gpu_puncak`, `harga_sewa_b200_2026_03_28`.
- **Algoritma:** `F = 6·N·D` (opsi + attention: `F += 6·L·T·d·D` mengikuti suku Kaplan ×3, label "opsional"); `GPUjam = F / (puncak·MFU·3600)`; `biaya = GPUjam·harga`; `hari = GPUjam/(nGPU·24)`; mode terbalik: masukkan GPU-jam resmi → MFU implisit.
- **Kontrol:** N (10⁶–10¹³ log), D (10⁹–10¹⁴ log), GPU {A100, H100, H200, B200, GB200, TPU v4}, MFU (10–60%, default 40%), harga ($0,5–$10/GPU-jam, default $2), nGPU (1–100.000), preset model.
- **Visual:** rantai kotak G4 (FLOPs → GPU-jam → hari → $) dengan angka hidup; batang perbandingan preset; kotak peringatan merah "biaya run final, bukan total riset (Epoch: staf 29–49%)".
- **Vektor uji:**
  1. Llama 2 70B mode terbalik: N 70·10⁹, D 2·10¹², A100 312 TFLOPS, GPU-jam 1.720.320 → MFU 0,4347; biaya pada $2 = $3,441 juta.
  2. Llama 3 405B: 405·10⁹ × 15,6·10¹², H100 989, MFU 0,40 → F 3,791·10²⁵; GPU-jam 2,662·10⁷; $5,324·10⁷ pada $2; 67,69 hari dengan 16.384 GPU.
  3. DeepSeek-V3 mode terbalik: 37·10⁹ × 14,8·10¹², 2.664.000 GPU-jam → 3,426·10¹⁴ FLOP/s/GPU; MFU 0,3464 (puncak bf16 989 TFLOPS) atau 0,1732 (puncak FP8 diambil 2 × 989 = 1.978 TFLOPS).
  4. GPT-3: 174,6·10⁹ × 300·10⁹, A100, MFU 0,40 → 3,143·10²³ FLOPs; 6,995·10⁵ GPU-jam; $1,399 juta (contoh hipotetis, bukan biaya resmi).
  5. nanochat: F 4,3308·10¹⁹, 8 GPU × 10.949 s → 4,944·10¹⁴ FLOP/s/GPU, MFU 0,4999 (puncak 989); 24,33 GPU-jam; $72,99 pada $3.
- **Kasus tepi:** MFU = 0 → blok; MFU > 0,7 → peringatan "di atas yang pernah dilaporkan"; MoE → minta N aktif.

### 7.5 `lab-menonton-belajar` — Menonton Model Belajar (2D, aset nyata)

- **Yang harus disadari:** model belajar frekuensi kata dulu, lalu susunan lokal, baru kemudian ketergantungan jarak jauh (menyalin dari konteks).
- **Data:** sidecar `checkpoint_training` (aset `checkpoint-training`; dipakai juga M41): 12 checkpoint Pythia-14m, per checkpoint: `step`, `token_dilihat`, `loss_teks`, `loss_acak`, `selisih_urutan`, `loss_16_awal`, `loss_100_akhir`, `entropi_prediksi`, `induksi_loss_ulangan1/2`, `skor_induksi_per_head` dan `skor_prev_per_head` (24 head), `greedy` (3 prompt × 16 token), `top5`. Ukuran ±60 KB.
- **Algoritma:** tidak ada inferensi di browser; slider memilih indeks checkpoint; kurva digambar dari array. Sumbu x log(token + 1).
- **Kontrol:** slider langkah (12 posisi, label token dilihat), pilihan prompt (3), toggle "teks diacak".
- **Visual:** (a) dua kurva loss (teks vs teks diacak) dengan area selisih diarsir "informasi urutan"; (b) dua kurva induksi (ulangan 1 vs 2); (c) heatmap 6 × 4 head untuk skor induction/prev-token pada checkpoint terpilih; (d) kartu teks greedy dan top-5; (e) tiga label fase muncul otomatis: "frekuensi" (≤ 256), "susunan lokal" (512–1.000), "menyalin dari konteks" (≥ 2.000).
- **Vektor uji (float32, dari sidecar):**
  1. step 0 → loss_teks 11,0495 (ln 50.304 = 10,8258), selisih −0,008, entropi 10,626.
  2. step 256 → 7,1860 vs acak 7,7639 (selisih 0,5779); greedy ",,,,,,,,,,,,,,,,".
  3. step 1.000 → 4,4970 vs 7,7645; prev-token head 2.2 = 0,2556; induksi ulangan 2 = 12,6526.
  4. step 2.000 → induksi ulangan 2 = 7,7407; head 3.3 = 0,7653.
  5. step 143.000 → 3,5198 vs 8,2292; ulangan 2 = 1,8436; head 3.3 = 0,9463.
- **Kasus tepi:** token non-ASCII di keluaran greedy awal (mis. "ρέ", "↑") harus dirender aman (escape HTML); baris kosong/newline di keluaran step 64 ditampilkan sebagai "⏎".

### 7.6 `lab-kurva-loss` — Membaca Kurva Loss (2D)

- **Yang harus disadari:** bentuk kurva memberi diagnosis; loss yang sama tidak berarti kemampuan sama.
- **Data:** galeri 8 kurva. Kurva bersumber: (i) speedrun `speedrun_rekor` (waktu rekor vs tanggal, log-y); (ii) Pythia `checkpoint_training` (loss vs token, dengan benjolan induction); (iii) titik antar-generasi OpenAI (`kurva_antar_generasi`). Kurva sintetis berlabel **"ilustrasi"** dibangkitkan deterministik: \(L(t) = 2 + 3(1 + t/50)^{-0{,}5}\) sebagai dasar sehat, t = 0…2.000, lalu modifikasi:
  1. *Sehat* (dasar).
  2. *Loss spike pulih*: tambah \(1{,}2\,e^{-(t-800)/15}\) untuk t ≥ 800.
  3. *Divergen ke NaN*: dari t = 600 kali \(e^{(t-600)/60}\), putus (NaN) di t = 900.
  4. *Plateau awal (LR terlalu kecil)*: ganti t dengan t/20.
  5. *Overfitting*: train = dasar − 0,0004·max(0, t−700); val = dasar + 0,0006·max(0, t−700).
  6. *Di bawah lantai* (validasi turun di bawah E = 2 → kebocoran data).
  7. *Cooldown WSD*: LR konstan lalu turun di t ≥ 1.600; loss turun ekstra 0,15·(t−1.600)/400.
  8. *Loss sama, kemampuan beda*: dua model berloss akhir sama, satu dengan RL (kutipan Anthropic 2026).
- **Interaksi:** pembaca memilih diagnosis dari 4 opsi per kurva, lalu jawaban + sumber terbuka.
- **Vektor uji:** dasar L(0) = 5,0000; L(50) = 4,1213; L(2.000) = 2,4685; spike L(800) = dasar(800) + 1,2 = 2,7276 + 1,2 = 3,9276; plateau L(400) = dasar(20) = 4,5355; overfit val(1.000) = dasar(1.000) + 0,18 = 2,6547 + 0,18 = 2,8347.
- **Kasus tepi:** sumbu log tidak boleh menerima nilai ≤ 0; NaN digambar sebagai putus garis + ikon.

## 8. Spesifikasi gambar, diagram & storyboard video

Semua gambar digambar ulang sebagai SVG; tidak menyalin gambar paper.

- **G1 — Training loop skala besar dibanding M13.** Lingkaran loop M13 (batch → forward → loss → backward → step) di tengah berwarna abu; komponen tambahan berwarna di sekelilingnya dengan nomor: ① data loader terdistribusi (shard per rank), ② autocast bf16/FP8, ③ gradient checkpointing (ikon "hitung ulang"), ④ akumulasi K micro-batch, ⑤ all-reduce/reduce-scatter (panah antar-GPU), ⑥ clipping + log norma, ⑦ optimizer (AdamW/Muon) dengan state 12 byte/param, ⑧ jadwal LR (warmup + cosine/WSD), ⑨ checkpoint berkala + resume, ⑩ deteksi spike/NaN + rollback. Teks kecil: "loop tidak berubah; akuntansinya berubah".
- **G2 — Susunan memori GPU saat training.** Satu batang vertikal 80 GB untuk contoh 7B gaya Llama-2 (b 1, s 4.096, flash on): bobot 13,48 / gradien 13,48 / master+m+v 80,88 / aktivasi 18,25 / logit 0,52 → total 126,6 GB menembus garis 80 GB; batang kedua dengan ZeRO-3 di 8 GPU: (13,48 + 13,48 + 80,88)/8 = 13,48 GB state + aktivasi 18,25 + logit 0,52 = 32,25 GB → muat. Label byte/parameter di sisi (2 + 2 + 12 = 16). Sumber: rumus §2.3 (Korthikanti 2022; ZeRO 2020).
- **G3 — Lima skema paralel berdampingan.** Lima panel, masing-masing 4 GPU: DDP (model utuh ×4, panah all-reduce gradien), FSDP (model dipotong 4 irisan horizontal per parameter, panah all-gather/reduce-scatter), TP (satu matriks dipotong kolom lalu baris, dua all-reduce per lapis), PP (lapis 1–3/4–6/7–9/10–12 per GPU, diagram waktu dengan gelembung segitiga, rumus \((p-1)/(m+p-1)\)), EP (expert E1…E8 tersebar, panah all-to-all token). Baris bawah tiap panel: "hambatan: memori / komunikasi 1,5× / bandwidth intra-node / gelembung / ketidakseimbangan".
- **G4 — Dari FLOPs ke rupiah.** Rantai kotak: N, D → `6ND` FLOPs → ÷ (puncak × MFU) → detik → ÷ 3.600 → GPU-jam → × harga ($/GPU-jam) → USD → × kurs → rupiah (kurs diisi builder dengan tanggal dan sumbernya, mis. kurs referensi Bank Indonesia pada hari build; jangan hard-code dari ingatan). Contoh angka di bawah: Llama 2 70B: 8,4·10²³ → 1.720.320 GPU-jam (resmi) → MFU implisit 43,5%. Kotak samping merah: "tidak termasuk: eksperimen, data, staf 29–49% (Epoch), run gagal".
- **G5 — Kontur scaling law dan garis optimum.** Kontur L(N, D) log-log (konstanta Hoffmann dibulatkan), tiga garis isoFLOP (10²¹, 5,76·10²³, 3,8·10²⁵), garis optimum biru, titik Chinchilla, Gopher, GPT-3, Llama 3 405B; garis putus-putus oranye: optimum Besiroglu 2024 untuk menunjukkan perbedaan. "Diadaptasi dari Hoffmann dkk. 2022, Gambar 4 kiri" (gaya, bukan salinan).
- **G6 — Garis waktu biaya training model terkenal.** Sumbu x tahun 2017–2026, sumbu y log (FLOPs atau GPU-jam). Titik: Transformer big (3,5 hari pada 8 P100, FACTS R01), GPT-2 1.5B (32 TPU v3 × 168 jam, ±$43K), GPT-3 (3,14·10²³), PaLM (2,56·10²⁴), Llama 2 70B (1,72M GPU-jam), Llama 3 405B (3,8·10²⁵; 30,84M GPU-jam), DeepSeek-V3 (2,788M GPU-jam; $5,576M asumsi), nanochat (4,33·10¹⁹; ±$48). Garis tren Epoch 2,4×/tahun sebagai anotasi (bukan fit kita). Model tertutup 2026: kotak abu "tidak dipublikasikan".
- **G7 — Urutan hal yang dipelajari model.** Sumbu x log token (Pythia-14m), tiga pita fase: frekuensi (≤ 0,5B token), susunan lokal (±1–2B), menyalin dari konteks/induction (±2–8B), dengan mini-kurva loss teks vs acak dan skor head 2.2 dan 3.3 dari sidecar; contoh teks greedy di atas tiap fase (",, the, the" → "little more than a few of the time" → "number of people who had been in the city"). Sumber: data kita + Olsson dkk. 2022 + Belrose dkk. 2024.

### Storyboard video kandidat `v-flops-ke-rupiah` (opsional, 90 detik; spesifikasi tidak mewajibkan video)

| Adegan | Durasi | Visual | Teks di layar | Data |
|---|---|---|---|---|
| 1 | 10 s | loop M13 berputar | "Loop yang sama, seribu kali lebih besar" | — |
| 2 | 15 s | batang memori 7B menembus garis 80 GB | "16 byte per parameter" | §3.1 |
| 3 | 15 s | batang dipecah ke 8 GPU (ZeRO-3) | "Pecah state, bayar dengan komunikasi" | 1,5× DDP |
| 4 | 15 s | kotak 2N + 4N = 6N | "Forward 2, backward 4" | `FlopCounterMode` rasio 3,00 |
| 5 | 15 s | rantai G4 dengan angka Llama 2 70B | "MFU implisit 43,5%" | §2.7 |
| 6 | 20 s | kontur G5, titik Chinchilla vs Gopher | "Anggaran sama, model 4× lebih kecil, data 4× lebih banyak" | Hoffmann 2022 |

## 9. Kesalahan umum, miskonsepsi & tips debugging

### 9.1 Lima miskonsepsi wajib (dengan bukti)
1. **"Biaya training = harga sewa GPU untuk run terakhir."** DeepSeek-V3 menulis $5,576M hanya untuk run resmi dan secara eksplisit tidak mencakup riset dan ablation; Epoch: staf R&D 29–49%, perangkat keras 47–64%, energi 2–6%; Llama 3 mencatat 466 interupsi dalam 54 hari.
2. **"Scaling law adalah hukum alam."** Fit pada 70M–16B parameter dan satu dataset; konstanta Approach 3 dibulatkan, nilai TeX, dan fit ulang Epoch memberi N* 32B / 40B / 72B untuk anggaran yang sama (§2.6); Kaplan dan Chinchilla berbeda (C^0,73 vs C^0,50) karena cara menghitung parameter, warmup, dan tuning.
3. **"Presisi lebih rendah selalu merusak kualitas."** FP8 DeepSeek-V3: galat loss relatif < 0,25%; NVFP4 12B/10T: MMLU-pro 62,58% vs 62,62% FP8. Yang merusak adalah presisi rendah tanpa skala dan akumulasi yang benar (fp16 tanpa GradScaler, eager fp16 di CPU → NaN).
4. **"Menambah GPU dua kali membuat training dua kali lebih cepat."** Megatron 76% efisiensi skala di 512 GPU; Llama 3 MFU 43% → 41% saat 8K → 16K GPU; volume all-reduce per GPU mendekati 2S berapa pun N; gelembung pipeline tidak hilang.
5. **"Loss pretraining yang hampir sama berarti kemampuan sama."** Anthropic (Des 2026): RL skala besar menaikkan kemampuan hampir tanpa perubahan loss; loss juga bergantung tokenizer dan data evaluasi (log-perplexity OpenAI dihitung pada data held-out internal).

### 9.2 Miskonsepsi tambahan
- "Mixed precision menghemat memori state." Tidak: 16 byte/parameter tetap (master fp32).
- "Gradient accumulation = batch besar gratis." Memori aktivasi turun, waktu tidak.
- "Chinchilla-optimal = model terbaik untuk dipakai." Optimal untuk *training compute*; bila inferensi besar, model lebih kecil yang dilatih lebih lama lebih ekonomis.
- "MFU 100% mungkin." Tidak ada laporan resmi di atas ±50% pada ribuan GPU; MFU 38–46% sudah sangat baik.
- "Speedrun 40 detik berarti GPT-2 kini dilatih 40 detik oleh siapa pun." Target loss tetap pada dataset tetap dengan 8×H100 dan banyak trik spesifik.

### 9.3 Kesalahan kode dan gejalanya
| Gejala | Penyebab | Perbaikan |
|---|---|---|
| Training DDP macet (hang) | satu rank melewatkan forward/backward atau jumlah batch berbeda | samakan jumlah langkah; `join()`; `destroy_process_group()` di akhir |
| Semua rank menghasilkan loss identik persis | seed data sama di semua rank | `torch.manual_seed(base + rank)` atau `DistributedSampler` |
| Checkpoint DDP gagal dimuat (kunci `module.`) | menyimpan `model.state_dict()` pembungkus | simpan `model.module.state_dict()` |
| `RuntimeError` gradien hilang dengan checkpoint | `use_reentrant=True` dan input tanpa `requires_grad` | `use_reentrant=False` (dianjurkan dok) |
| Loss NaN di fp16 | overflow tanpa GradScaler; eager attention fp16 | GradScaler, bf16, atau float32 untuk evaluasi CPU |
| `TypeError: unexpected keyword argument 'warmup_ratio'` | tutorial lama `TrainingArguments` | `warmup_steps` |
| Peringatan `torch.cuda.amp.GradScaler(...) is deprecated` | API lama | `torch.amp.GradScaler("cuda", ...)` |
| Optimizer FSDP tidak memperbarui apa pun | optimizer dibuat sebelum `fully_shard` | buat optimizer sesudah sharding |
| MFU tampak > 100% | FLOPs dihitung dengan N total MoE atau ganda dengan recompute | pakai N aktif; MFU tanpa recompute (HFU terpisah) |
| Peringatan SIGHUP/SIGQUIT di Windows | modul `signal` Windows | abaikan (tidak berbahaya) |

### 9.4 Tips debugging skala besar
- Uji dulu di model kecil (Wortsman dkk.: ketidakstabilan bisa direproduksi kecil dengan LR tinggi).
- Log norma gradien (nilai kembali `clip_grad_norm_`), logit attention maksimum (Kimi K2 memantau max logit), dan norma embedding (OLMo 2).
- Simpan checkpoint cukup sering untuk rollback ±100 langkah (praktik PaLM).
- Determinisme membantu menemukan penyebab spike (DeepSeek-V4 §3.3).
- Uji kesetaraan DDP vs satu proses (§4.4) sebelum run panjang.

## 10. Bank soal kuis

1. Model 10B dilatih dengan AdamW dan presisi campuran bf16 (master fp32). Berapa memori untuk bobot + gradien + state optimizer saja?
   - A. 20 GB · B. 40 GB · C. 120 GB · D. 160 GB
   - **Jawaban: 3 (D).** 16 byte/parameter (2 + 2 + 4 + 4 + 4) × 10·10⁹ = 160 GB.
2. Mengapa mixed precision bf16 tetap menyimpan salinan fp32 bobot?
   - A. bf16 tidak bisa dipakai di backward · B. update kecil hilang bila ditambahkan ke bobot bf16 (eps 0,0078) · C. agar GradScaler bekerja · D. karena NCCL hanya mengirim fp32
   - **Jawaban: 1 (B).** Contoh: 1 + 2⁻⁸ dibulatkan bf16 menjadi 1,0; akumulasi update butuh mantisa fp32.
3. Model 1B dilatih pada 20B token. Berapa FLOPs training menurut aturan 6ND?
   - A. 1,2·10²⁰ · B. 2·10¹⁹ · C. 6·10¹⁸ · D. 1,2·10²¹
   - **Jawaban: 0 (A).** 6 × 10⁹ × 2·10¹⁰ = 1,2·10²⁰ (sejalan dengan Tabel 3 Hoffmann: 1B → 1,21·10²⁰).
4. Lanjutan soal 3: dengan H100 (989 TFLOPS bf16) pada MFU 40%, berapa GPU-jam yang dibutuhkan (dibulatkan)?
   - A. ±8 · B. ±84 · C. ±840 · D. ±8.400
   - **Jawaban: 1 (B).** 1,2·10²⁰ / (989·10¹² × 0,4 × 3.600) = 84,3 GPU-jam.
5. Pipeline parallel dengan p = 4 tahap dan m = 8 micro-batch (jadwal GPipe). Berapa fraksi waktu total yang menganggur (gelembung)?
   - A. 12,5% · B. 27,3% · C. 37,5% · D. 50%
   - **Jawaban: 1 (B).** (p−1)/(m+p−1) = 3/11 = 27,3% (relatif waktu ideal: 3/8 = 37,5%).
6. Dibanding DDP, berapa volume komunikasi per langkah ZeRO-3/FSDP menurut paper ZeRO?
   - A. sama · B. 1,5× · C. 2× · D. N× (N = jumlah GPU)
   - **Jawaban: 1 (B).** all-gather forward + all-gather backward + reduce-scatter = 3Ψ vs all-reduce 2Ψ.
7. Kapan `torch.amp.GradScaler` benar-benar diperlukan?
   - A. selalu saat memakai autocast · B. saat forward/backward dalam float16 · C. saat bf16 · D. saat memakai FSDP
   - **Jawaban: 1 (B).** fp16 punya jangkauan sempit (nilai < 2⁻²⁴ menjadi nol); bf16 berjangkauan sama dengan fp32.
8. Dengan konstanta Hoffmann yang dibulatkan (α 0,34; β 0,28), eksponen a pada \(N_{opt}\propto C^a\) adalah…
   - A. 0,50 · B. 0,4516 · C. 0,5484 · D. 0,73
   - **Jawaban: 1 (B).** a = β/(α+β) = 0,28/0,62 = 0,4516 (paper menulis 0,46).
9. Pythia-14m: antara langkah 1.000 dan 2.000, loss pada ulangan kedua urutan token acak turun 12,65 → 7,74 nat, sementara loss teks alami hanya 4,50 → 4,00. Apa penjelasan terbaik?
   - A. overfitting · B. terbentuknya induction head (menyalin dari konteks) · C. LR warmup selesai · D. data diacak ulang
   - **Jawaban: 1 (B).** Skor head 3.3 naik 0,0127 → 0,765 pada interval yang sama (Olsson dkk. 2022). (Koreksi orchestrator 24 Des 2026 dari sidecar: 0,017 adalah skor maksimum langkah 1.000 milik head 4.0, bukan head 3.3.)
10. Paper DeepSeek-V3 menyebut biaya $5,576M. Pernyataan mana yang benar?
    - A. total biaya membuat model · B. 2,788M GPU-jam H800 × asumsi sewa $2, hanya run resmi · C. termasuk gaji tim · D. biaya pembelian 2.048 GPU
    - **Jawaban: 1 (B).** Paper sendiri mengecualikan riset dan ablation sebelumnya.
11. Llama 2 70B: 2T token, 1.720.320 GPU-jam A100 (312 TFLOPS bf16). Berapa MFU implisitnya?
    - A. ±12% · B. ±25% · C. ±43% · D. ±80%
    - **Jawaban: 2 (C).** 8,4·10²³ / (1.720.320 × 3.600 × 312·10¹²) = 0,435.
12. Sebuah run menunjukkan loss turun mulus, lalu melonjak tajam di langkah 50.000 dan tidak kembali turun walau clipping aktif. Langkah pertama yang paling masuk akal (praktik PaLM)?
    - A. naikkan LR · B. restart dari checkpoint ±100 langkah sebelum lonjakan dan lewati batch di sekitar lonjakan · C. matikan clipping · D. tambah GPU
    - **Jawaban: 1 (B).** PaLM: restart ±100 langkah sebelum spike dan lewati ±200–500 batch; lalu cek data, LR, dan logit (QK-norm/z-loss).
13. Mengapa `FlopCounterMode` memberi fwd+bwd lebih dari 6ND (rasio 1,144) untuk GPT-2 small pada T = 1.024?
    - A. backward lebih mahal dari 2× forward · B. suku attention ∝ T tidak termasuk 6N · C. embedding dihitung dua kali · D. dropout
    - **Jawaban: 1 (B).** Rasio backward/forward tepat 3,00; kelebihan berasal dari QKᵀ dan AV (4LTd per token di forward).

## 11. Latihan & rancangan kode pendamping

### 11.1 Latihan praktik
1. **Anggaran kursus.** Dengan $100 dan B200 $6,25/jam (Modal, 28 Mar 2026), MFU 35%: berapa FLOPs yang terbeli, dan berapa N* menurut konstanta Hoffmann dibulatkan vs Besiroglu? *Kunci:* 16 GPU-jam × 2,25·10¹⁵ × 0,35 × 3.600 = 4,54·10¹⁹ FLOPs; jalankan rumus §2.6 (pembaca menghitung sendiri; tunjukkan bahwa dua konstanta berbeda ±1,3×). Tingkat: [dijalankan] (hitungan non-neural).
2. **Memori 1B di laptop.** Pakai `memori_training.py` untuk model 1B fp32 vs bf16 campuran, b 1, s 2.048: kapan aktivasi melebihi state? *Kunci:* state 16 GB untuk keduanya; aktivasi tergantung L, h — pembaca memilih konfigurasi (mis. L 16, h 2.048).
3. **Kesetaraan DDP.** Jalankan `train_ddp.py --check_equivalence` dengan 2 proses lalu ubah satu rank agar memakai seed data sama dengan rank lain: apa yang berubah? *Kunci:* kesetaraan gradien tetap (batch gabungan tetap rata-rata), tetapi efektif data terduplikasi; loss train kedua rank identik.

### 11.2 Berkas proyek milik M16

| Berkas | Tujuan | Antarmuka | Tingkat | Keluaran yang diharapkan |
|---|---|---|---|---|
| `project/llm_mini/train_ddp.py` | versi DDP dari `train.py` M13 | CLI sama dengan `train.py` + `--total_batch_tokens` (global), `--check_equivalence`; dijalankan `torchrun --standalone --nproc_per_node=N -m llm_mini.train_ddp …`; tanpa torchrun berjalan 1 proses; impor `from llm_mini.model import GPT, GPTConfig`; menulis `out_dir/ckpt.pt` hanya dari rank 0 dengan kunci `model, model_args, iter_num, world_size` (+ `optimizer`, `best_val_loss` seperti M13) | [smoke] 2 proses CPU gloo (Windows) ±40 detik; cabang NCCL/GPU [tidak dijalankan: tanpa GPU] | log persis §4.4: `world 2 | backend gloo …`, selisih gradien ±3·10⁻⁸, `sinkron: True` |
| `project/configs/README.md` | konfigurasi berlabel dari mini sampai GPT-2 XL | tabel §3.2 + kolom 6N/token, memori state 16N, GPU-jam "20 token/parameter" (aturan praktis), sumber tiap angka, catatan 117M/345M | [dijalankan] (hitungan parameter; builder mencocokkan dengan `GPT(cfg).num_params()`) | parameter persis: 8.256; 29.312; 260.032; 124.439.808; 354.823.168; 774.030.080; 1.557.611.200 |

### 11.3 Kode pendamping (`modules/m16-training-skala/code/`)

| Berkas | Tujuan | Tingkat | Keluaran |
|---|---|---|---|
| `hitung_flops.py` | `FlopCounterMode` fwd vs fwd+bwd pada mini, d256, GPT-2 (meta device) + kalkulator GPU-jam/biaya | [dijalankan] ±5 detik | rasio 3,00; 1,074 / 1,133 / 1,144 × 6ND; tabel biaya §7.4 |
| `memori_training.py` | rumus vs pengukuran: saved tensors, state optimizer, checkpointing | [dijalankan] ±30 detik, < 1 GB RAM | tabel §4.2 |
| `evaluasi_checkpoint.py` | 12 checkpoint Pythia-14m → JSON sidecar `checkpoint_training` | [dijalankan] inferensi CPU; unduhan 337,7 MB sekali (cache HF proyek) | tabel §2.9; vektor uji §7.5 |

Catatan builder: semua skrip memakai `torch.set_num_threads(4)`; `evaluasi_checkpoint.py` wajib `dtype=torch.float32` dan `attn_implementation="eager"`; set `HF_HOME` ke cache proyek; dengan `HF_HUB_OFFLINE=1` skrip berjalan dari cache (terverifikasi).

## 12. Video YouTube terverifikasi

Semua lolos `node tools/yt-verify.mjs` pada 24 Des 2026 (ok, playability OK). Video Stanford Online `embeddable=false` (oEmbed 401) → tampilkan sebagai tautan keluar, bukan embed. Transkrip tidak terbaca otomatis; kecocokan dari judul, deskripsi, dan chapter.

| ID | Judul persis | Kanal | Durasi | Tanggal | Bahasa | Bagian | Alasan cocok | Bukti |
|---|---|---|---|---|---|---|---|---|
| `toUSzwR0EV8` | Distributed Data Parallel (DDP) with PyTorch: complete tutorial with cloud infrastructure and code | Umar Jamil | 1:12:53 | 2023-12-18 | Inggris | `s-distribusi` | DDP, akumulasi gradien, all-reduce, torchrun, bucketing; embeddable | chapter "00:06:25 Gradient accumulation", "00:32:39 All-Reduce", "00:49:00 Distributed Training with TorchRun", "01:10:50 Bucketing" |
| `l8pRSuU81PU` | Let's reproduce GPT-2 (124M) | Andrej Karpathy | 4:01:26 | 2024-06-09 | Inggris | `s-presisi`, `s-resep-optimisasi`, `s-distribusi` | TF32/bf16/GradScaler, FlashAttention, AdamW + clipping, warmup + cosine, akumulasi, DDP | chapter "01:39:38 float16, gradient scalers, bfloat16", "02:21:06 learning rate scheduler", "02:34:09 gradient accumulation", "02:46:52 distributed data parallel (DDP)" |
| `msHyYioAyNE` | Stanford CS336 Language Modeling from Scratch \| Spring 2025 \| Lec. 2: Pytorch, Resource Accounting | Stanford Online | 1:19:22 | 2025-04-10 | Inggris | `s-memori`, `s-flops` | akuntansi memori dan FLOPs | judul; deskripsi menautkan silabus CS336 2025 |
| `l1RJcDjzK8M` | Stanford CS336 Language Modeling from Scratch \| Spring 2025 \| Lecture 7: Parallelism 1 | Stanford Online | 1:24:42 | 2025-05-06 | Inggris | `s-distribusi` | kuliah paralelisme | judul |
| `6Q-ESEmDf4Q` | Stanford CS336 Language Modeling from Scratch \| Spring 2025 \| Lecture 9: Scaling laws 1 | Stanford Online | 1:05:18 | 2025-05-15 | Inggris | `s-scaling-laws` | Kaplan, Chinchilla | judul |
| `Q15rhEWZPQ4` | Stanford CS336 Language Modeling from Scratch \| Spring 2026 \| Lecture 9: Scaling Laws | Stanford Online | 1:17:57 | 2026-04-30 | Inggris | `s-scaling-laws` | versi 2026 | judul |
| `SzpOcwdIL0Y` | Stanford CS336 Language Modeling from Scratch \| Spring 2026 \| Lecture 7: Parallelism | Stanford Online | 1:21:02 | 2026-04-28 | Inggris | `s-distribusi` | versi 2026 | judul |

Lolos verifikasi tetapi tidak dipilih: `LHpr5ytssLo` (CS336 2025 Lecture 8: Parallelism 2, 1:15:10), `OSYuUqGBQxw` (CS336 2025 Lecture 11: Scaling laws 2, 1:18:13), `6-cXp-aOmdg` (CS336 2026 Lecture 8: Parallelism, 1:20:10), `kuYAsz7zspQ` (CS336 2026 Lecture 2: PyTorch (einops) — fokus einops), `9vM4p9NN0Ts` (Stanford CS229 Building LLMs, 1:44:31, 2024-08-27; chapter "Systems Component" singkat, embeddable=false). Tidak ada video berbahasa Indonesia yang ditemukan untuk topik ini (sejalan dengan S4 §5c).

## 13. Referensi

### 13.1 Paper
- Kaplan dkk. 2020, *Scaling Laws for Neural Language Models*, arXiv — https://arxiv.org/abs/2001.08361 [dicek, via ar5iv]
- Hoffmann dkk. 2022, *Training Compute-Optimal Large Language Models*, NeurIPS 2022 — https://arxiv.org/abs/2203.15556 [dicek, via ar5iv]
- Besiroglu, Erdil, Barnett, You 2024, *Chinchilla Scaling: A replication attempt* — https://arxiv.org/abs/2404.10102 [dicek]
- Pearce & Song 2024, *Reconciling Kaplan and Chinchilla Scaling Laws* — https://arxiv.org/abs/2406.12907 [dicek, abstrak]
- Porian dkk. 2024, *Resolving Discrepancies in Compute-Optimal Scaling of Language Models* — https://arxiv.org/abs/2406.19146 [dicek]
- Rajbhandari dkk. 2020, *ZeRO: Memory Optimizations Toward Training Trillion Parameter Models*, SC20 — https://arxiv.org/abs/1910.02054 [dicek]
- Shoeybi dkk. 2019, *Megatron-LM* — https://arxiv.org/abs/1909.08053 [dicek]
- Narayanan dkk. 2021, *Efficient Large-Scale Language Model Training on GPU Clusters Using Megatron-LM*, SC21 — https://arxiv.org/abs/2104.04473 [dicek]
- Huang dkk. 2019, *GPipe* — https://arxiv.org/abs/1811.06965 [dicek]
- Korthikanti dkk. 2022, *Reducing Activation Recomputation in Large Transformer Models* — https://arxiv.org/abs/2205.05198 [dicek]
- Li dkk. 2020, *PyTorch Distributed: Experiences on Accelerating Data Parallel Training*, VLDB — https://arxiv.org/abs/2006.15704 [dicek]
- Zhao dkk. 2023, *PyTorch FSDP: Experiences on Scaling Fully Sharded Data Parallel*, VLDB — https://arxiv.org/abs/2304.11277 [dicek, daftar isi]
- Micikevicius dkk. 2017, *Mixed Precision Training*, ICLR 2018 — https://arxiv.org/abs/1710.03740 [dicek]
- Micikevicius dkk. 2022, *FP8 Formats for Deep Learning* — https://arxiv.org/abs/2209.05433 [dicek]
- NVIDIA 2025, *Pretraining Large Language Models with NVFP4* — https://arxiv.org/abs/2509.25149 [dicek]
- Chowdhery dkk. 2022, *PaLM* — https://arxiv.org/abs/2204.02311 [dicek]
- Brown dkk. 2020, *Language Models are Few-Shot Learners* (GPT-3) — https://arxiv.org/abs/2005.14165 [dicek, Tabel D.1]
- Touvron dkk. 2023, *Llama 2* — https://arxiv.org/abs/2307.09288 [dicek]
- Llama Team 2024, *The Llama 3 Herd of Models* — https://arxiv.org/abs/2407.21783 [dicek]
- DeepSeek-AI 2024, *DeepSeek-V3 Technical Report* — https://arxiv.org/abs/2412.19437 [dicek]
- DeepSeek-AI 2026, DeepSeek-V4 technical report — https://arxiv.org/abs/2606.19348 [dicek]
- DeepSeek-AI 2024, *DeepSeek LLM* — https://arxiv.org/abs/2401.02954 [dicek]
- Liu dkk. 2025, *Muon is Scalable for LLM Training* (Moonlight) — https://arxiv.org/abs/2502.16982 [dicek]
- Kimi Team 2025, *Kimi K2* — https://arxiv.org/abs/2507.20534 [dicek]
- Wen, Hall, Ma, Liang 2025, *Fantastic Pretraining Optimizers and Where to Find Them* — https://arxiv.org/abs/2509.02046 [dicek]
- Magakyan, Parrilo, Ozdaglar 2026, *Spectral Scaling Laws of Muon* — https://arxiv.org/abs/2606.04058 [dicek, abstrak]
- McCandlish dkk. 2018, *An Empirical Model of Large-Batch Training* — https://arxiv.org/abs/1812.06162 [dicek]
- Hägele dkk. 2024, *Scaling Laws and Compute-Optimal Training Beyond Fixed Training Durations* — https://arxiv.org/abs/2405.18392 [dicek]
- Wortsman dkk. 2023, *Small-scale proxies for large-scale Transformer training instabilities* — https://arxiv.org/abs/2309.14322 [dicek]
- OLMo Team 2024, *2 OLMo 2 Furious* — https://arxiv.org/abs/2501.00656 [dicek]
- Biderman dkk. 2023, *Pythia*, ICML 2023 — https://arxiv.org/abs/2304.01373 [dicek]
- Olsson dkk. 2022, *In-context Learning and Induction Heads* — https://arxiv.org/abs/2209.11895 [dicek, abstrak]
- Belrose dkk. 2024, *Neural Networks Learn Statistics of Increasing Complexity*, ICML 2024 — https://arxiv.org/abs/2402.04362 [dicek]
- Cottier dkk. 2024 (Epoch AI), *The rising costs of training frontier AI models* — https://arxiv.org/abs/2405.21015 (ringkasan: https://epoch.ai/publications/how-much-does-it-cost-to-train-frontier-ai-models [dicek])

### 13.2 Dokumentasi, data, repositori
- FSDP2 `fully_shard` — https://docs.pytorch.org/docs/stable/distributed.fsdp.fully_shard.html [dicek]
- DDP — https://docs.pytorch.org/docs/stable/generated/torch.nn.parallel.DistributedDataParallel.html [dicek]; tutorial https://docs.pytorch.org/tutorials/intermediate/ddp_tutorial.html [dicek]
- Checkpointing — https://docs.pytorch.org/docs/stable/checkpoint.html [dicek]; AMP — https://docs.pytorch.org/docs/stable/amp.html [dicek]; torchrun — https://docs.pytorch.org/docs/stable/elastic/run.html [dicek]
- Accelerate — https://huggingface.co/docs/accelerate/package_reference/accelerator [dicek]; Trainer — https://huggingface.co/docs/transformers/main_classes/trainer [dicek]
- modded-nanogpt README — https://github.com/KellerJordan/modded-nanogpt [dicek]; Epoch AI speedrun — https://epoch.ai/data/nanogpt-speedrun-record-time [dicek]
- nanochat `dev/LEADERBOARD.md` dan `nanochat/common.py` — https://github.com/karpathy/nanochat [dicek]; nanoGPT `model.py` — https://github.com/karpathy/nanoGPT [dicek]
- Pythia checkpoint — https://huggingface.co/EleutherAI/pythia-14m [dicek, API refs + unduhan]
- Kartu model Llama 3.1 — https://github.com/meta-llama/llama-models/blob/main/models/llama3_1/MODEL_CARD.md [dicek]
- Stanford CS336 — https://cs336.stanford.edu/ [dicek]
- JAX *How to Scale Your Model* (bab GPU) — https://jax-ml.github.io/scaling-book/gpus/ [dicek]; HF *Ultra-Scale Playbook* — https://huggingface.co/spaces/nanotron/ultrascale-playbook [dicek HTTP 200; isi tidak dibaca]

### 13.3 Cara membaca paper terpenting
- **Hoffmann dkk. 2022.** Baca §3 sebagai tiga eksperimen berbeda untuk satu pertanyaan; bandingkan Tabel 2 (eksponen) dengan Tabel 3 (contoh). Lalu baca Besiroglu dkk. 2024 berdampingan: ia contoh bagus "membaca paper secara kritis" (cek apakah angka yang dilaporkan bisa mereproduksi klaim).
- **Rajbhandari dkk. 2020 (ZeRO).** Fokus pada §3 (dari mana 16Ψ) dan Gambar 1 (empat batang 120/31,4/16,6/1,9 GB). Lewati detail implementasi; kerjakan ulang hitungan Ψ = 7,5B.
- **Narayanan dkk. 2021.** Baca §2.2 (gelembung GPipe vs 1F1B vs interleaved) dengan pensil; turunkan \((p-1)/m\) sendiri sebelum melihat rumus.
- **Korthikanti dkk. 2022.** Tabel/perhitungan §4 (asal 34 dan 5as/h) cukup; cocokkan dengan pengukuran §4.2 catatan ini.
- **Llama 3 §3.3–3.4.** Contoh terbaik laporan infrastruktur: tabel 4D parallelism, MFU, jadwal batch, dan statistik kegagalan.

## 14. Glosarium modul

- **Scaling law**: hubungan empiris berbentuk hukum pangkat antara loss dan parameter, data, atau compute, hasil fit pada rentang tertentu.
- **Chinchilla**: model 70B DeepMind (2022) yang dilatih 1,4T token dengan compute sama dengan Gopher 280B; juga nama aturan alokasi compute-optimal (±20 token per parameter).
- **Compute budget**: total FLOPs yang tersedia untuk training, \(C\approx6ND\).
- **MFU**: Model FLOPs Utilization; FLOPs model berguna per detik dibagi FLOPs puncak perangkat (tanpa recompute).
- **Mixed precision**: training dengan komputasi 16/8-bit dan master weights serta update optimizer fp32.
- **bf16**: bfloat16; 1 bit tanda, 8 eksponen, 7 mantisa; jangkauan sama dengan fp32, eps 0,0078.
- **FP8**: format 8-bit E4M3 (maks 448) dan E5M2 (maks 57.344) untuk training/inferensi dengan skala per ubin/blok.
- **Gradient checkpointing**: menyimpan hanya input lapis dan menghitung ulang aktivasi saat backward; tukar memori dengan ±33% compute.
- **DDP**: Distributed Data Parallel; salinan model penuh per GPU, gradien dirata-rata dengan all-reduce.
- **FSDP**: Fully Sharded Data Parallel; parameter, gradien, dan state optimizer dipecah ke semua GPU (setara ZeRO-3); versi kedua: `fully_shard`.
- **Tensor parallelism**: memecah matriks satu lapis ke beberapa GPU (kolom/baris, gaya Megatron).
- **Pipeline parallelism**: membagi lapis-lapis model ke tahap-tahap di GPU berbeda dan mengalirkan micro-batch.
- **Expert parallelism**: menempatkan expert MoE di GPU berbeda dan mengirim token lewat all-to-all.
- **Throughput token**: jumlah token training yang diproses per detik (per GPU atau seluruh cluster).
- **Speedrun**: kompetisi waktu tercepat mencapai target loss tetap pada data dan perangkat tetap (mis. val loss 3,28 FineWeb di 8×H100).
- **Pretraining loss**: cross-entropy prediksi token berikutnya pada data pretraining atau held-out, dalam nat/token.
- *Tambahan:* **HFU** (hardware FLOPs utilization, termasuk recompute) · **ZeRO** (Zero Redundancy Optimizer, tahap 1/2/3) · **all-reduce / reduce-scatter / all-gather** (kolektif komunikasi) · **gelembung pipeline** (waktu menganggur tahap) · **loss scaling** (perkalian loss agar gradien fp16 tidak nol) · **z-loss** (penalti log²Z softmax keluaran) · **QK-norm / QK-Clip** (penstabil logit attention) · **WSD** (warmup–stable–decay) · **batch kritis** (batas atas batch yang masih efisien) · **induction head** (head yang menyalin token sesudah kemunculan sebelumnya).

## 15. Catatan ketidakpastian & koreksi

### 15.1 Belum terverifikasi
- Angka dense vs "dengan sparsity" di datasheet NVIDIA (halaman NVIDIA ber-JavaScript tidak terbaca); puncak yang dipakai berasal dari tabel torchtitan/nanochat dan JAX scaling book (konsisten satu sama lain).
- Puncak H800: nanochat memetakan "h800" ke 756 TFLOPS dan "h800 nvl" ke 989; MFU implisit DeepSeek-V3 (34,6%) memakai 989 sebagai asumsi.
- Ukuran model nanochat untuk rekor time-to-GPT-2 dan detail run 10.949 detik (FLOPs 4,33·10¹⁹ dari contoh log di LEADERBOARD).
- Isi HF Ultra-Scale Playbook (hanya status HTTP).
- Tafsir mekanistik NaN Pythia fp16+eager (diamati, penyebab persis tidak dilacak).
- Head count konfigurasi GPT-2 medium/large/xl (16/20/25) belum dibuka dari `config.json` resmi pada sesi ini.

### 15.2 Koreksi terhadap spesifikasi dan pramuka
- Spesifikasi (Aset nyata): kandidat "keluarga Pythia" tepat; **`EleutherAI/pythia-14m` punya 155 branch** (main + 154 step) dan safetensors fp16 28,1 MB per checkpoint — lebih cocok daripada 70M (166 MB). Catatan S4 "createdAt 2026-02-24, cek branch" sudah dicek: branch lengkap.
- Spesifikasi butir FLOPs "forward ≈ 2N, backward ≈ 4N" benar untuk matmul, tetapi halaman perlu menyebut suku attention (∝ T): pada GPT-2 small T = 1.024 total 14% di atas 6ND (terukur).
- S3 §4.2: "Llama 3 405B: s.d. 16K H100" benar; tambahkan GPU-jam 30,84M dari kartu model Llama 3.1. "nanochat 4,9e14 FLOP/dtk efektif per GPU" konsisten dengan hitungan kita (4,94·10¹⁴).
- S3 §4.1 menyebut arXiv 2606.04058 "(MIT, Jun 2026): Kimi-K2, GLM-5, DeepSeek-V4 … trained with Muon": abstrak yang saya buka hanya menyatakan "recent open-source state-of-the-art models adopting Muon"; daftar model itu tidak saya lihat di abstrak, jadi untuk Kimi K2 dan DeepSeek-V4 saya kutip paper teknis masing-masing, dan **GLM-5 + Muon belum diverifikasi**.
- Rekor speedrun di S3 ("114 dtk akhir 2025 → 40 dtk Agu 2026") cocok dengan README: rekor #56 tanggal 31 Des 2025 = 1,894 menit = 113,6 detik; #92 tanggal 30 Agu 2026 = 0,665 menit = 39,9 detik.
- Hoffmann dkk. menulis a = 0,46 untuk Approach 3, tetapi β/(α+β) dengan konstanta yang dibulatkan = 0,4516 dan selang kepercayaan paper (0,454; 0,455): ketidakkonsistenan yang juga disorot Besiroglu dkk.
- `TrainingArguments`: FACTS §2 sudah mencatat sebagian field yang dihapus; daftar lengkap introspeksi di §4.6 menambah `fp8`, `save_safetensors`, `split_batches`, `dispatch_batches`, `include_tokens_per_second`, `half_precision_backend`, `fp16_backend`, `use_mps_device`, `torchdynamo`, dan lainnya.

### 15.3 Catatan untuk FACTS
- Tidak ada yang bertentangan dengan FACTS. Tambahan penting: `torch.amp.GradScaler()` tanpa argumen berperilaku sebagai "cuda"; `checkpoint` tanpa `use_reentrant` memberi peringatan masa depan; transformers 5.27.1 memuat bobot dalam dtype tersimpan bila `dtype` tidak diberikan.

### Log verifikasi (24 December 2026)

Verifikator independen. Lint awal `ok: true`, tanpa error. Cakupan terhadap spesifikasi lengkap: 6 lab (masing-masing algoritma + ≥ 3 vektor uji), G1–G7, 8 kartu fungsi, 16 istilah, 8 deliverable riset, 5 butir "Penurunan & hitungan wajib", 5 miskonsepsi wajib. Dua cek numerik diulang di Python (`.work/scratch/verifikasi-M16/check.py`) dan signature diintrospeksi ulang (`introspect.py`).

| Klaim | Vonis | Sumber | Perubahan |
|---|---|---|---|
| DeepSeek-V4 (2606.19348): judul, diajukan 26 Apr 2026, Pro 1,6T/49B aktif, Flash 284B/13B, 33T/32T token, bobot routed expert FP4, "1/3 more efficient" | benar | arxiv.org/abs + /html | — |
| DeepSeek-V4: Muon momentum 0,95, wd 0,1, RMS 0,18; batch 75,5M (Flash) / maks 94,4M (Pro); LR Pro 2,0·10⁻⁴ → 2,0·10⁻⁵; NS hibrida 10 iterasi | benar, tetapi kurang lengkap | arXiv html §2.4, §4.2.2 | tabel §2.1 ditambah LR Flash 2,7·10⁻⁴ → 2,7·10⁻⁵, warmup 2.000 langkah, AdamW (β 0,9/0,95, ε 10⁻²⁰, wd 0,1) juga untuk bias statis/gating mHC |
| Magakyan, Parrilo, Ozdaglar (2606.04058) *Spectral Scaling Laws of Muon*, 2 Jun 2026; 77M–2,8B; \(M^{-0,25}\) vs \(M^{-0,96}\); "NS failure regime at frontier scale" | benar | abstrak arXiv (v2) | — |
| Wen, Hall, Ma, Liang (2509.02046 v3): 10 optimizer, 0,1–1,2B, 1–8× Chinchilla, speedup turun ke 1,1× pada 1,2B, Muon/Soap preconditioner matriks, peringkat terbalik saat LR turun | benar | abstrak arXiv | — |
| Moonlight (2502.16982): "∼2× computational efficiency"; 3B/16B MoE, 5,7T token | benar | abstrak arXiv | — |
| Kimi K2 (2507.20534): 15,5T token "zero loss spike"; QK-Clip τ = 100 | benar | abstrak + html | — |
| NVFP4 (2509.25149): 12B, 10T token; MMLU-pro 62,58 / 62,62 | benar | abstrak + tabel html | — |
| Speedrun modded-nanogpt: target ≤ 3,28; #1 45 menit (28 Mei 2024), #2 31,4, #3 24,9 Muon (4 Okt 2024), #5 15,2, #10 7,8, #19 FP8 head, #20 2,992 (16 Jan 2025), #21 ditimer ulang, #26 cooldown 0,45, #41 NorMuon, #46 batch schedule, #53 MTP, #54 1,940, #56 1,894 (31 Des 2025), #83 1,328, #84/#89/#90 FP8 MLP, #91 1,126, #92 0,665 (30 Agu 2026); track 2: 5,8 jam → 29,3 → 17,35 menit | benar (5,03 menit FlexAttention tidak dicek ulang) | README raw GitHub | — |
| Epoch AI speedrun: diperbarui 6 Okt 2026; 2.700 → 114 detik (akhir 2025); 40 detik per Agustus 2026; rekor 30 Agu −41%; bantuan asisten AI | benar | epoch.ai/data/nanogpt-speedrun-record-time | — |
| Epoch AI biaya (2405.21015): laju 2,4×/tahun | benar | abstrak arXiv + ringkasan epoch.ai | — |
| Epoch: "95% CI 2,0–3,1×" dikutip sebagai arXiv 2405.21015 | sebagian: itu angka halaman ringkasan; abstrak arXiv terkini 90% CI 2,0–2,9× | abstrak arXiv; epoch.ai | §2.7 dan Fakta lintas modul menyebut keduanya |
| Epoch: metode sewa cloud "2,6×/tahun" | **salah** → 2,5×/tahun (90% CI 2,1–3,1×), biaya ±2× lebih tinggi | arXiv html 2405.21015 | §2.7 dan Fakta dikoreksi |
| Epoch: komposisi "perangkat keras 47–67%" | **salah** → 47–64% (staf 29–49% termasuk ekuitas, energi 2–6%; tanpa ekuitas staf 19–33%) | arXiv html 2405.21015 | dikoreksi di §0, §2.7, §9.1, Fakta |
| Harga B200 28 Mar 2026: Modal 6,25; Lambda 6,69; RunPod 4,99; Nebius 5,50 (3,05 preemptible); Together 7,49 (min 8 GPU) | benar | cs336.stanford.edu | — |
| Kartu model Llama 3.1: 405B 30,84M GPU-jam, total 39,3M H100-80GB | benar | MODEL_CARD.md | — |
| Llama 3: 3,8·10²⁵ FLOPs; MFU 38–43%, 41% (16K, DP 128) vs 43% (8K, DP 64); 466 interupsi (47 terencana), ±78% perangkat keras, 54 hari; LR puncak 8·10⁻⁵ | benar (jadwal batch 252M/2,87T dan 1,2M langkah tidak tertangkap grep, tidak dicek ulang) | arXiv html 2407.21783 | — |
| DeepSeek-V3: 2,788M GPU-jam (2.664K + 119K + 5K), $5,576M pada asumsi $2, tanpa riset/ablation; 2.048 H800; FP8 < 0,25%; LR 2,2·10⁻⁴ (warmup 2K) konstan sampai 10T; tanpa rollback | benar | arXiv html 2412.19437 | — |
| Hoffmann: Huber δ 10⁻³ + L-BFGS; a 0,46 / b 0,54, CI (0,454; 0,455); Tabel 3 (1,21·10²⁰; 205,1B; 5,76·10²³; 3,85·10²⁴; 9,90·10²⁴; 3,43·10²⁵; 1,27·10²⁶; 1,30·10²⁸) | benar | ar5iv 2203.15556 | — |
| Besiroglu dkk.: E 1,8172, A 482,01, B 2085,43, α 0,3478, β 0,3658; nilai TeX 1,6934 / 0,3392 / 0,2849 | benar | arXiv html 2404.10102 | — |
| DeepSeek LLM: \(\eta_{opt} = 0{,}3118\,C^{-0{,}1250}\), \(B_{opt} = 0{,}2920\,C^{0{,}3271}\) | benar | arXiv html 2401.02954 | — |
| nanochat `--target-param-data-ratio=8` untuk d24 (default skrip 12; komentar "compute optimal 10.5") | benar | runs/speedrun.sh, scripts/base_train.py | — |
| Pythia-14m: 155 branch (main, step0…step143000), Apache-2.0 | benar | HF API refs + model | — |
| Signature torch 2.16.0+cpu / transformers 5.27.1 / accelerate 1.16.0: `fully_shard`, DDP, `checkpoint`, `GradScaler`, `Accelerator`, `Trainer`, `Trainer.train`; default torchrun; `TrainingArguments` 114 field, 23 nama terhapus memang tidak ada; DDP `.. deprecated:: 2.13`, `_DEFAULT_BUCKET_CAP_MB = 25`; metode `FSDPModule` | benar | introspeksi venv | — |
| dtype: tabel `torch.finfo`; 70.000 → bf16 70.144; 10⁻⁸ → 1,0012·10⁻⁸; 1 + 2⁻⁸ → 1,0; 257 → 256; 500 → e4m3fn 448 (jenuh di torch 2.16); 0,3 → 0,3125; `float4_e2m1fn_x2`, `float8_e8m0fnu` ada | benar | Python (dijalankan) | — |
| Cek numerik ulang: optimum Chinchilla (3 set konstanta), isoFLOP 10²¹, Kaplan L(10⁹) = 2,376, vektor uji memori (212,517 / 126,618 / 110,008 / 12,245; ZeRO 120 / 31,406 / 16,641 / 1,875), MFU Llama 2 43,47%, Llama 3 26,6M GPU-jam / 67,69 hari / 34,5%, DeepSeek-V3 34,64% / 17,32%, nanochat 49,99%, PaLM 45,7%, gelembung, TP 0,2349 GB, DDP 24,5 GB, FSDP 36,75 / 41,344 GB, kurva L(t), parameter GPT-2, langkah Pythia, kuis 4 (84,3 GPU-jam), latihan 1 (4,54·10¹⁹; rasio N* ±1,3×) | benar | `check.py` | — |
| Video: toUSzwR0EV8, l8pRSuU81PU, msHyYioAyNE, l1RJcDjzK8M, 6Q-ESEmDf4Q, Q15rhEWZPQ4, SzpOcwdIL0Y (judul, kanal, durasi, tanggal cocok; Stanford `embeddable=false`) | benar | `tools/yt-verify.mjs` | — |
| FACTS-RISET: OpenAI 22 Nov 2026, METR 24 Nov 2026, Anthropic 4 Des 2026 (< 10²⁶ FLOPs, klaim vendor); nanochat 3,04 → 1,65 jam, ±$48 | konsisten (sumber primer tidak dibuka ulang) | `_swarm/FACTS-RISET.md` | — |

Tidak dicek ulang (anggaran; tidak ditemukan tanda salah): detail Micikevicius 2017 (±5% gradien, faktor 8–32K, 300K iterasi, faktor 128), konfigurasi loss scaling Pythia, nomor bagian OLMo 2 (§3.4.2) serta z-loss 10⁻⁵ dan filter n-gram ≥ 32, estimasi GPT-2 1.5B ±$43K (LEADERBOARD nanochat), angka JAX scaling book, kutipan Megatron/Narayanan/GPipe. Catatan untuk builder: 10 dari 13 soal kuis berkunci indeks 1. Acak urutan opsi saat membangun `data.js`.

### Fakta lintas modul
- torch 2.16.0: `fully_shard(module, *, mesh=None, reshard_after_forward=None, shard_placement_fn=None, mp_policy=MixedPrecisionPolicy(...), offload_policy=OffloadPolicy(), ignored_params=None, dp_mesh_dims=None)`; `reshard_after_forward=None` = True untuk non-root, False untuk root; smoke 2 proses CPU gloo berhasil, parameter menjadi DTensor `Shard(dim=0)` — introspeksi + smoke [mesin], 2026-12-24
- torch 2.16.0: DDP `bucket_cap_mb=None` = 25 MiB; `broadcast_buffers` deprecated sejak 2.13 (ganti `forward_sync_buffers`); parameter baru `init_sync`, `skip_all_reduce_unused_params`, `bucket_cap_mb_list`, `batched_grad_copy`, `lazy_bucket_allocation` — docstring terpasang [mesin], 2026-12-24
- torch 2.16.0: `torch.utils.checkpoint.checkpoint` tanpa `use_reentrant` memberi peringatan "In a future release … will raise an exception. use_reentrant=False is recommended" — dijalankan [mesin], 2026-12-24
- torch 2.16.0: `torch.amp.GradScaler(device=None, init_scale=65536.0, growth_factor=2.0, backoff_factor=0.5, growth_interval=2000, enabled=True)`; tanpa argumen device berperilaku "cuda" (nonaktif otomatis di mesin tanpa CUDA) — introspeksi + dijalankan [mesin], 2026-12-24
- torchrun (torch 2.16.0) di Windows: `--standalone --nproc_per_node=2` dengan backend gloo berjalan; peringatan SIGHUP/SIGQUIT tidak berbahaya; default `--start-method` 'spawn' — smoke [mesin], 2026-12-24
- transformers 5.27.1: `TrainingArguments` 114 field; tidak ada `fp8`, `save_safetensors`, `split_batches`, `dispatch_batches`, `include_tokens_per_second`, `half_precision_backend`, `fp16_backend`, `use_mps_device`, `torchdynamo`, `tpu_num_cores`, `use_ipex`, `jit_mode_eval`, `fp16_opt_level`, `ray_scope`, `push_to_hub_token`, `include_inputs_for_metrics`, `per_gpu_train_batch_size`; `warmup_ratio` → TypeError — introspeksi [mesin], 2026-12-24
- transformers 5.27.1: `Trainer(..., processing_class=None, compute_loss_func=None, optimizer_cls_and_kwargs=None, ...)` tanpa argumen `tokenizer`; `args=None` → `output_dir="tmp_trainer"`; `total_flos` = 6 × parameter non-embedding × token (smoke: 156.499.968) — introspeksi + smoke [mesin], 2026-12-24
- transformers 5.27.1 memuat checkpoint dalam dtype tersimpan bila `dtype` tidak diberikan (Pythia-14m → float16); fp16 + `attn_implementation="eager"` di CPU memberi NaN pada step143000 — dijalankan [mesin], 2026-12-24
- accelerate 1.16.0: `Accelerator(cpu=True, gradient_accumulation_steps=2)` → `mixed_precision` "no", `DistributedType.NO`; ada `parallelism_config`, `torch_tp_plugin` — introspeksi + smoke [mesin], 2026-12-24
- Byte state optimizer terukur per parameter (fp32): AdamW 8,0; SGD-momentum 4,0; Muon (matriks) + AdamW (sisa) 4,66; Adafactor 0,073 — dijalankan [mesin], 2026-12-24
- Aktivasi per lapis GPT-2-gaya fp32 tanpa dropout = 64sbh + 4as²b byte (cocok ≤ 0,12%); dengan SDPA (flash CPU) 64,2 sbh; versi Korthikanti 16-bit dengan dropout sbh(34 + 5as/h) — dijalankan + arXiv 2205.05198, 2026-12-24
- FlopCounterMode: (forward+backward)/forward = 3,00; GPT-2 small T 1.024: 874.944.921.600 FLOPs fwd+bwd = 1,144 × 6ND — dijalankan [mesin], 2026-12-24
- EleutherAI/pythia-14m: 155 branch (main + step0, step1…512 log, step1000…143000); model.safetensors fp16 28.143.920 byte per checkpoint; 14.067.712 parameter; Apache-2.0 — HF API + unduhan, 2026-12-24
- Pythia-14m (float32, teks 226 token): loss 11,05 (step 0) → 7,19 (256) → 4,50 (1.000) → 4,00 (2.000) → 3,52 (143.000); head induction 3.3 skor 0,0127 (1.000; maksimum langkah itu 0,017 milik head 4.0) → 0,765 (2.000); loss ulangan kedua urutan acak 12,65 → 7,74 → 1,84 — inferensi CPU [mesin], 2026-12-24
- Pythia: 154 checkpoint per model; batch 1.024 × 2.048 = 2.097.152 token; 143.000 langkah = 299.892.736.000 token; dilatih fp16 dengan loss scaling dinamis — arXiv 2304.01373, 2026-12-24
- Kaplan 2020: α_N 0,076, N_c 8,8·10¹³; α_D 0,095, D_c 5,4·10¹³; α_C^min 0,050, C_c^min 3,1·10⁸ PF-days; N ∝ C^0,73; PF-day = 8,64·10¹⁹ FLOPs — arXiv 2001.08361, 2026-12-24
- Hoffmann 2022: E 1,69, A 406,4, B 410,7, α 0,34, β 0,28; a = 0,50 / 0,49 / 0,46 (Approach 1/2/3); Chinchilla 70B, 1,4T token, anggaran Gopher 5,76·10²³ FLOPs — arXiv 2203.15556, 2026-12-24
- Besiroglu dkk. 2024 (Epoch): E 1,8172, A 482,01, B 2085,43, α 0,3478, β 0,3658; nilai TeX Hoffmann E 1,6934, α 0,3392, β 0,2849 — arXiv 2404.10102, 2026-12-24
- ZeRO: mixed-precision Adam 16Ψ byte (K = 12); Ψ 7,5B, N_d 64: 120 → 31,4 → 16,6 → 1,9 GB; ZeRO-3 komunikasi 1,5× DDP — arXiv 1910.02054, 2026-12-24
- Korthikanti 2022: aktivasi per lapis sbh(34 + 5as/h) byte (attention 11sbh + 5as²b, MLP 19sbh, LN 4sbh) — arXiv 2205.05198, 2026-12-24
- PaLM 540B: 6.144 TPU v4 (275 TFLOPS), 780B token, 2,56·10²⁴ FLOPs, MFU 46,2% (45,7% tanpa self-attention), HFU 57,8%; ±20 loss spike, restart ±100 langkah sebelumnya + lewati 200–500 batch; z-loss 10⁻⁴·log²Z — arXiv 2204.02311, 2026-12-24
- Llama 3 405B: 3,8·10²⁵ FLOPs, 15,6T token, MFU BF16 38–43% (430/400/380 TFLOPs/GPU), batch 4M → 8M → 16M token, LR 8·10⁻⁵ → 8·10⁻⁷, warmup 8.000, 466 interupsi dalam 54 hari; kartu Llama 3.1: 30,84M GPU-jam (total 39,3M) — arXiv 2407.21783 + MODEL_CARD.md, 2026-12-24
- Llama 2: 70B 1.720.320 GPU-jam A100-80GB; keluarga 3.311.616 GPU-jam, 539 tCO₂eq; MFU implisit 70B (6ND, 312 TFLOPS) 43,5% — arXiv 2307.09288 + hitungan, 2026-12-24
- DeepSeek-V3: 2,788M GPU-jam H800 (2.664K + 119K + 5K), $5,576M dengan asumsi $2/GPU-jam, hanya run resmi; FP8 E4M3 ubin 1×128 / blok 128×128, galat loss relatif < 0,25%; batch 3.072 → 15.360 sekuens dalam 469B token — arXiv 2412.19437, 2026-12-24
- DeepSeek-V4: Flash 32T token (batch sampai 75,5M token), Pro 33T token (batch maks 94,4M, LR 2,0·10⁻⁴ → 2,0·10⁻⁵); Muon momentum 0,95, wd 0,1, RMS update 0,18; bobot routed expert FP4; Anticipatory Routing + SwiGLU Clamping; GPU-jam tidak dinyatakan — arXiv 2606.19348, 2026-12-24
- Muon: Moonlight klaim ±2× efisiensi compute (arXiv 2502.16982); Kimi K2 MuonClip 15,5T token tanpa loss spike, τ 100 (arXiv 2507.20534); Wen dkk.: speedup 1,1× pada 1,2B dengan tuning adil (arXiv 2509.02046) — 2026-12-24
- Speedrun modded-nanogpt (val loss 3,28 FineWeb, 8×H100): 45 menit (2024-05-28) → 24,9 (Muon, 2024-10-04) → 2,992 (2025-01-16) → 1,894 (2025-12-31) → 0,665 menit (2026-08-30); track GPT-2 medium 5,8 jam → 17,35 menit (2025-12-31) — README modded-nanogpt + Epoch AI, 2026-12-24
- Harga publik 1 GPU B200 per 28 Mar 2026: Modal $6,25/jam, Lambda $6,69, RunPod $4,99, Nebius $5,50 ($3,05 preemptible), Together $7,49 (min 8 GPU) — cs336.stanford.edu, 2026-12-24
- Puncak bf16 dense: A100 312, H100 SXM 989, B200 2.250, GB200 2.500 TFLOPS (nanochat `get_peak_flops`, mengutip torchtitan); H100 ±450 GB/s egress NVLink — nanochat common.py + JAX scaling book, 2026-12-24
- Epoch AI: biaya hardware teramortisasi + energi run final frontier 2,4×/tahun sejak 2016 (ringkasan epoch.ai: 95% CI 2,0–3,1×; abstrak arXiv 2405.21015 versi terkini: 90% CI 2,0–2,9×); metode harga sewa cloud 2,5×/tahun dengan biaya ±2× lebih tinggi; biaya pengembangan (staf termasuk ekuitas): hardware 47–64%, staf 29–49%, energi 2–6% — epoch.ai + arXiv 2405.21015, 2026-12-24
- Video lolos yt-verify: toUSzwR0EV8, l8pRSuU81PU, msHyYioAyNE, l1RJcDjzK8M, 6Q-ESEmDf4Q, Q15rhEWZPQ4, SzpOcwdIL0Y (video Stanford Online tidak bisa di-embed) — tools/yt-verify.mjs, 2026-12-24
