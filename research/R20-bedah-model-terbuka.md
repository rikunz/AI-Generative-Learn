# R20 — Bedah Model Terbuka: dari config.json ke Diagram
> Riset swarm • Tanggal: 2026-12-24 • Modul: modules/m20-bedah-model-terbuka/ • Status: final

## 0. Ringkasan untuk builder

1. **Kalimat inti modul:** satu `config.json` (2–6 KB teks) cukup untuk menggambar seluruh menara layer dan menghitung parameter sampai satuan; selisih terhadap angka resmi **selalu** punya penjelasan yang bisa ditunjuk ke tensor tertentu. Semua angka di catatan ini dihitung ulang dari berkas resmi yang diunduh 24 Des 2026 (tanpa bobot: hanya `config.json`, API Hub, dan header safetensors lewat HTTP range).
2. **Cocok persis untuk 15 checkpoint** (12 lewat rumus dari config, 3 lewat dekomposisi shape header; dibandingkan dengan `safetensors.total` API Hub, selisih akhir 0): GPT-2 small, SmolLM2-135M, Qwen3-0.6B, Llama 3.1 8B, Mistral 7B v0.3, Mixtral 8x7B, OLMoE-1B-7B, Qwen3-30B-A3B, gpt-oss-20b, gpt-oss-120b, DeepSeek-V3, Kimi K2, plus dekomposisi header Qwen4-35B-A3B, DeepSeek-V4-Flash, dan DeepSeek-V4.1-Flash-1214 [dijalankan, §4].
3. **Aha 1 — "angka API" bukan "jumlah parameter":** API Hub menghitung **elemen logis**: bobot FP4 yang dikemas dua per byte dihitung ×2, tensor skala kuantisasi (F8_E8M0, `*_scales`, `weight_scale_inv`) dibuang, buffer I64 ikut dihitung, tensor berdimensi nol dihitung 0. `get_safetensors_metadata` (huggingface_hub 2.8.0) justru menghitung elemen fisik. Contoh gpt-oss-20b: API 20.914.757.184, header 11.956.805.184 (U8 10.152.345.600 = blok MXFP4 9.555.148.800 + skala 597.196.800).
4. **Katalog 12 jebakan nyata** (semua diverifikasi, §2.4): buffer mask causal GPT-2 (+12.582.912); `lm_head` tersimpan ganda Qwen3-0.6B (+155.582.464); salinan embedding dan head di modul MTP DeepSeek-V3 (+1.853.358.080); buffer RoPE `inv_freq` Kimi K2 (+3.416); tabel hash token→expert I64 DeepSeek-V4-Flash (+2.327.040); 35 konstanta hash I64 Qwen4; norm tambahan (`q_norm`/`k_norm` Qwen3, QK-norm penuh OLMoE); bias tersembunyi dan attention sink gpt-oss; 928 tensor skalar Gemma 4 E2B yang dihitung 0 oleh API; vision/audio encoder di dalam checkpoint.
5. **Aha 2 — angka vendor memakai konvensi sendiri:** DeepSeek-V3 "671B" = model utama 671.026.419.200, sedangkan checkpoint berisi 684.489.845.504 karena modul MTP (13.463.426.304, termasuk dua salinan tabel 926.679.040). README resmi menulis "685B = 671B + 14B MTP". DeepSeek-V4-Flash "284B" = 290.944.616.402 − 6.610.048.891 (MTP) = 284.334.567.511.
6. **Aha 3 — dua model "sama ukuran" bisa berbeda total, dan sebaliknya:** blok Llama 3.1 8B dan Mistral 7B v0.3 identik (4.096 / 32 layer / 32 head / 8 KV / FFN 14.336); selisih total 782.237.696 seluruhnya dari vocabulary (128.256 vs 32.768) × 4.096 × 2. Sebaliknya Qwen3-30B-A3B dan Nemotron-Labs-Cascade-3-30B-A3B sama "30B-A3B" di nama tetapi yang satu 48 layer attention penuh, yang lain 23 Mamba + 23 MoE + 6 attention.
7. **Objek bedah utama (deliverable 3):** dua model berlisensi permisif dengan tata letak layer terpublikasi: **gpt-oss-20b** (Apache-2.0; 12 layer window 128 berselang dengan 12 layer penuh; MoE 32 expert top-4; MXFP4) dan **Qwen4-35B-A3B** (Apache-2.0; kartu model menulis `10 × (3 × (Gated DeltaNet → MoE) → 1 × (Qwen Sparse Attention → MoE))`). Dua flagship: **DeepSeek-V4-Flash/Pro** (MIT; dibedah persis dari header) dan **Kimi K3** (Kimi K3 License; hanya config, kartu, dan dtype API, tetapi massa expert-nya tetap bisa dicocokkan persis: 92 × 896 × 3 × 3.584 × 3.072 = 2.722.740.830.208 = angka U8 API).
8. **N-gram embedding (Engram) adalah komponen terbesar kedua di dua model 2026:** Qwen4-35B-A3B menyimpan tabel n-gram 20.480.458.752 parameter = **36,04%** dari 56.823.261.843 (inilah "model yang sepertiga bobotnya tabel n-gram"); DeepSeek-V4.1-Flash-1214 menyimpan dua tabel Engram FP8 berjumlah 196.613.849.600 = 25,76%. Sumber primer: Cheng dkk., arXiv 2601.07372 (12 Jan 2026), "Conditional Memory via Scalable Lookup".
9. **Cara kerja Engram yang terbaca dari kode resmi** (transformers 5.27.1, `modeling_qwen4_moe.py`): bigram dan trigram dari token saat ini dan sebelumnya → hash perkalian-XOR dengan pengali ganjil 64-bit → modulo 16 tabel berukuran bilangan prima (10.000.019 … 10.000.339) → 16 vektor × 128 = 2.048 dimensi → gerbang σ(⟨RMSNorm(h), RMSNorm(W_K e)⟩/√d) per cabang residual → konvolusi kausal kernel 4 → ditambahkan ke stream di layer 2. Vektor uji hash ada di §7.4.
10. **Multi-token prediction:** paper asal Gloeckle dkk. (arXiv 2404.19737, 30 Apr 2024; n kepala paralel, sampai 3× lebih cepat saat inferensi). DeepSeek-V3 memakai modul berurutan dan menyatakan modul MTP "can also be used for speculative decoding". Bukti pemakaian sebagai **draft head** yang eksplisit: kartu Mistral Large 4 (draft head DSpark: 3 layer MLA dense BF16, blok 3 token, sampai 1,9× throughput) dan kartu Qwen4 (pembaruan MTP 7 Des 2026 "to improve generation speed"; transformers mengabaikan bobot `mtp.` saat memuat).
11. **Field yang ditulis ulang oleh `AutoConfig`:** `layer_types` Qwen4 di berkas berbunyi `full_attention`, tetapi objek `Qwen4MoeTextConfig` mengembalikan `indexed_attention`; `seed` hash n-gram (1234) tidak ada di `config.json` (default kelas); `n_inner: null` GPT-2 berarti 4 × 768 dari kode. Pelajaran: baca berkas mentah **dan** kodenya.
12. **Tiga kegagalan `AutoConfig` yang wajib diajarkan:** repo gated → `OSError` 401 (Llama 3.1); kode kustom → `ValueError` minta `trust_remote_code` (Kimi K3; kebijakan kursus: jangan); `model_type` belum dikenal → `ValueError` (GLM-5.4 `glm_loop`). Jalan aman: `hf_hub_download(repo, "config.json")` + `json.load`.
13. **Lisensi dicatat per checkpoint, bukan per keluarga:** DeepSeek-V3 (Des 2024) memakai DeepSeek License Agreement v1.0 untuk bobot + MIT untuk kode, sedangkan DeepSeek-V3-0324 dan seluruh V4 MIT. Lisensi kustom 2026 seragam polanya: MIT/Apache-like + ambang pendapatan atau pengguna (Kimi K3: MaaS > US$20 juta/12 bulan, tampilan nama > 100 juta MAU; GLM-5.4: MaaS > US$1 miliar → security review; Mistral Large 4: semua bisnis MaaS butuh lisensi komersial).
14. **Model tertutup:** yang resmi hampir kosong. Kartu Gemini 4 Argon: "a large scale sparse mixture-of-experts (MoE)" tanpa angka; system card GPT-6.3 Astra §1.1 hanya data dan RL; Transparency Hub Anthropic punya heading "Model architecture and training methodology" yang isinya hanya "pretrained on large, diverse datasets … substantial post-training". Ajarkan template kalimat "dinyatakan resmi / diukur pihak ketiga / spekulasi".
15. **Lab paling bernilai:** `lab-hitung-persis` (selisih turun ke 0 lewat jebakan nyata) dan `lab-penampil-config-3d` (menara dari config, termasuk 21 preset resmi di sidecar `paket_konfigurasi`).
16. **Jebakan builder terbesar:** (a) jangan menghitung FP4/MXFP4 dari jumlah elemen header tanpa ×2; (b) jangan menebak arti field baru (`compress_ratios` bernilai {0,1,2} di V4.1, `dspark_*`, `loop_*` GLM-5.4, `kv_source_layer_ids`): tandai "belum terverifikasi"; (c) M12 sudah memiliki kalkulator blok dense (`lab-kalkulator-param`); M20 membahas config utuh, MoE, hibrida 2026, metadata, dan selisih; (d) unduhan HF di Windows tanpa Developer Mode menyalin berkas (peringatan symlink), jadi jangan pernah mengunduh bobot besar untuk modul ini.

## 1. Urutan pengajaran yang direkomendasikan

Pembuka: peta anatomi LLM dengan semua segmen menyala (modul ini membaca keseluruhan model), pertanyaan pemandu "Diberi sebuah `config.json`, bisakah kamu menggambar modelnya dan menghitung parameternya sampai angka terakhir?", lalu `lab-penampil-config-3d` dengan preset GPT-2 sebagai peta yang akan dibuka ulang di setiap bagian.

| # | Anchor | Isi | Lab / gambar | Menit |
|---|---|---|---|---|
| 1 | `s-baca-config` | Anatomi `config.json`: field inti (dimensi, layer, head, KV head, FFN atau expert, vocabulary, konteks, posisi, jenis layer), field khas keluarga, `text_config` bersarang; model card dan konvensi nama (A3B, E2B, 671B vs 685B); konfigurasi vs kode (`AutoConfig` menulis ulang field, default yang tidak ada di berkas); tiga kegagalan `AutoConfig` | G1, `lab-penampil-config-3d` | 25 |
| 2 | `s-hitung-persis` | Rumus per komponen (gaya GPT-2, gaya Llama, MoE, MLA); metadata safetensors (header vs API); aturan hitung logis (FP4 ×2, skala dibuang, buffer, tensor skalar); katalog jebakan; total vs aktif; porsi embedding | G2, `lab-hitung-persis`, `lab-porsi-embedding` | 35 |
| 3 | `s-objek-bedah` | Bedah berurutan: GPT-2 small → SmolLM2-135M (dan Llama 3.1 vs Mistral 7B) → gpt-oss-20b → Qwen4-35B-A3B → DeepSeek-V4-Flash/Pro → Kimi K3; apa yang benar-benar berbeda; batas informasi tiap model | G3, `lab-banding-model`, `lab-tebak-model` | 40 |
| 4 | `s-engram` | N-gram embedding sebagai memori bersyarat: hash multi-kepala, gerbang kontekstual, konvolusi pendek, letak di layer awal, offload ke memori host, hukum skala bentuk U; angka Qwen4 dan V4.1 | G4 | 20 |
| 5 | `s-mtp` | MTP sebagai objektif tambahan (kepala paralel vs modul berurutan), menghitung parameternya, draft head untuk speculative decoding (rinci di M26 dan M39) | G5 | 15 |
| 6 | `s-lisensi-format` | Kelas lisensi (permisif, modified MIT, kustom berambang, komunitas gated), format rilis (BF16, FP8 blok, MXFP4/FP4 per modul, consolidated, repo NVFP4/GGUF terpisah), resmi vs mirror | G6 | 15 |
| 7 | `s-yang-tak-terlihat` | Yang dipublikasikan vendor tertutup (kutipan), apa yang tidak, mengapa perilaku tidak membuka arsitektur, template kalimat tanpa spekulasi | — | 10 |
| 8 | `s-latihan-bedah` | Latihan terpandu OLMoE-1B-7B (Apache-2.0) dari berkas resmi sampai diagram dan 6.919.161.856; tantangan Gemma 4 E2B (PLE + 928 tensor skalar) | `lab-hitung-persis` (mode latihan) | 20 |

Total 180 menit, sesuai spesifikasi. Alasan urutan: membaca dulu, lalu menghitung, karena hitungan butuh kosakata field; bedah model baru masuk sesudah pembaca bisa menghitung, supaya setiap perbedaan langsung terlihat sebagai angka; Engram dan MTP dibahas sesudah bedah karena keduanya muncul sebagai "tensor aneh" di objek bedah (tabel 20 miliar di Qwen4, `mtp.*` di DeepSeek); lisensi dan model tertutup di akhir karena keduanya soal batas: apa yang boleh dipakai dan apa yang tidak bisa diketahui. `lab-porsi-embedding` diletakkan di `s-hitung-persis` karena memakai hasil hitungan yang sama; `lab-tebak-model` menutup `s-objek-bedah` sebagai latihan ingatan pola.

Penutup modul: kartu "resep bedah 6 langkah" (unduh config → tandai field per grup → gambar menara → hitung per komponen → cocokkan dengan header dan API → tulis daftar selisih dan sumbernya), dengan tautan ke M12 (rumus blok), M17–M18 (jenis attention), M19 (MoE), M21 (arsitektur di luar Transformer autoregresif), M26 dan M39 (speculative decoding), M38 (format bobot), M44 (mengapa model frontier kuat).

## 2. Penjelasan konsep inti

### 2.1 Anatomi `config.json` (`s-baca-config`)

**Intuisi.** `config.json` adalah denah, bukan bangunannya. Ia menyebut ukuran setiap ruangan (dimensi, jumlah layer, jumlah head) tetapi tidak menyebut cara pintu dipasang; itu ada di kode model. Membaca model nyata berarti membaca keduanya.

**Definisi.** Berkas JSON di akar repositori model Hugging Face yang berisi hyperparameter arsitektur. `transformers` memilih kelas konfigurasi lewat field `model_type`, lalu kelas model lewat `architectures`. Model multimodal 2025–2026 menaruh bagian teks di `text_config` (Qwen4, Gemma 4, Kimi K3, GLM-5.4, Mistral Large 4, DeepSeek-V4.1) dan encoder lain di `vision_config`/`audio_config`.

**Field inti dan nama-namanya per keluarga** (semua dibaca dari berkas resmi, 24 Des 2026):

| Makna | GPT-2 | gaya Llama/Qwen/Mistral | DeepSeek | Catatan |
|---|---|---|---|---|
| lebar residual d | `n_embd` 768 | `hidden_size` | `hidden_size` 7.168 (V3) | |
| jumlah layer L | `n_layer` 12 | `num_hidden_layers` | `num_hidden_layers` 61 | `AutoConfig` GPT-2 menyediakan alias `num_hidden_layers` |
| head query H | `n_head` 12 | `num_attention_heads` | 128 (V3), 64 (V4) | |
| KV head K | (tidak ada = MHA) | `num_key_value_heads` | MLA: `kv_lora_rank` 512; V4: 1 KV head berdimensi 512 | K = H berarti MHA; K = 1 berarti MQA |
| dimensi head | d/H | `head_dim` (bila tidak ada: d/H) | `qk_nope_head_dim` + `qk_rope_head_dim`, `v_head_dim` | Qwen4 sparse attention 256; gpt-oss 64 |
| FFN | `n_inner` (null → 4d dari kode) | `intermediate_size` | dense `intermediate_size`, expert `moe_intermediate_size` | |
| expert | — | `num_experts` / `num_local_experts`, `num_experts_per_tok` | `n_routed_experts`, `n_shared_experts`, `first_k_dense_replace` | nama berbeda untuk makna sama |
| vocabulary V | `vocab_size` 50.257 | `vocab_size` | `vocab_size` 129.280 | |
| konteks | `n_positions` 1.024 (posisi terlatih) | `max_position_embeddings` | 1.048.576 (V4) | |
| posisi | (tabel `wpe`, dari kode) | `rope_theta`/`rope_scaling` → di transformers 5.27.1 objek `rope_parameters` | `rope_scaling` YaRN | rinci di M11 |
| tying | default true | `tie_word_embeddings` | false | menentukan apakah `lm_head` dihitung |
| pola jenis layer | — | `layer_types`, `sliding_window`, `full_attention_interval` | `compress_ratios` (V4) | rinci §2.1 bawah |

**Pola jenis layer** ditulis dengan setidaknya lima cara di berkas resmi 2026: (1) daftar string `layer_types` (gpt-oss: `sliding_attention`/`full_attention` berselang; Gemma 4 31B: 5 sliding : 1 full; Qwen3.5/Qwen4: 3 `linear_attention` : 1 `full_attention`); (2) daftar angka `compress_ratios` (DeepSeek-V4-Flash: `[0, 0, 4, 128, 4, 128, …, 4, 0]`, 44 entri untuk 43 layer + 1 MTP); (3) daftar indeks dalam objek (`linear_attn_config.full_attn_layers` Kimi K3: 24 layer MLA, `kda_layers` 69 layer); (4) string huruf (`hybrid_override_pattern` Nemotron: M = linear_attention/Mamba, E = moe, `*` = full_attention, `-` = mlp, menurut peta di `NemotronHConfig` transformers 5.27.1); (5) daftar biner (`moe_layer_freq` MiniMax-M3 `[0,0,0,1,…]`, `no_rope_layers` Mistral Large 4). Lab menara 3D harus menormalkan kelimanya ke satu skema (§7.1).

**Konfigurasi vs kode (diverifikasi dengan `AutoConfig`, transformers 5.27.1).**
- `n_inner: null` di GPT-2: lebar FFN 3.072 berasal dari kode (`4 * n_embd`), bukan dari berkas.
- Qwen4-35B-A3B: berkas menulis `"full_attention"` di setiap layer ke-4, tetapi `AutoConfig(...).text_config.layer_types[:4]` mengembalikan `['linear_attention', 'linear_attention', 'linear_attention', 'indexed_attention']`. Kelas konfigurasi menulis ulang nilai.
- Qwen4: hash n-gram memakai `seed` = 1234 yang **tidak ada** di `config.json`; nilainya default kelas `Qwen4MoeTextConfig`.
- DeepSeek-V4-Flash: berkas punya `rope_theta` 10.000 dan `rope_scaling` YaRN; objek `DeepseekV4Config` memecahnya menjadi `rope_parameters = {'main': {..., 'partial_rotary_factor': 0.125}, 'compress': {..., 'rope_theta': 160000, ...}}`. Nilai 0,125 = 64/512 diturunkan oleh kode. Kelas ini masih punya atribut `rope_theta`, sedangkan `LlamaConfig` tidak (bandingkan FACTS §2).
- Kesimpulan untuk pembaca: angka arsitektur yang "tidak ada di config" sering ada di kode; angka di objek `AutoConfig` bisa berbeda dari berkas mentah. Untuk audit, simpan keduanya.

**Model card.** Memberi angka utama (total, aktif), tata letak layer (Qwen4, Kimi K3 menulis tabel arsitektur), presisi rilis, dan lisensi. Konvensi nama yang harus dibaca: "A3B" = parameter aktif ±3B (Qwen); "E2B" = "effective" 2,3B, 5,1B dengan embedding (kartu Gemma 4); "1T-A52B" = total ±1T, aktif 52B termasuk embedding dan layer keluaran (kartu Mistral Large 4: 49B tanpa keduanya).

### 2.2 Metode hitung per komponen (`s-hitung-persis`)

**Intuisi.** Setiap matriks berbentuk (keluaran × masukan); jumlah parameternya hasil kali dua dimensi itu, ditambah bias bila ada. Model = jumlah matriks. Tidak ada keajaiban: yang sulit hanyalah tahu matriks apa saja yang ada.

**Rumus gaya Llama (wajib).** Dengan d = `hidden_size`, H = `num_attention_heads`, K = `num_key_value_heads`, \(d_h\) = `head_dim`, \(d_{ff}\) = `intermediate_size`, V = `vocab_size`, L = `num_hidden_layers`:

$$P_{attn} = \underbrace{d\,(H d_h)}_{W_Q} + \underbrace{2\,d\,(K d_h)}_{W_K,\,W_V} + \underbrace{(H d_h)\,d}_{W_O}$$

$$P_{FFN} = 3\,d\,d_{ff}\quad(\text{SwiGLU: gate, up, down}),\qquad P_{norm} = 2d\quad(\text{dua RMSNorm per layer})$$

$$P_{total} = V d \;+\; L\,(P_{attn}+P_{FFN}+P_{norm}) \;+\; d \;+\; [\,V d\ \text{bila tidak tied}\,]$$

*Penurunan singkat:* \(W_Q\) memetakan d ke H kepala berdimensi \(d_h\), jadi (H·\(d_h\)) × d; \(W_K\) dan \(W_V\) hanya punya K kepala (GQA), jadi masing-masing (K·\(d_h\)) × d; \(W_O\) kembali dari H·\(d_h\) ke d. SwiGLU punya tiga matriks d × \(d_{ff}\). RMSNorm hanya punya bobot skala d (tanpa bias). Norm akhir menambah d. Embedding V × d; `lm_head` V × d hanya bila `tie_word_embeddings` false.

*Contoh angka 1 — SmolLM2-135M* (d 576, L 30, H 9, K 3, \(d_h\) 64, \(d_{ff}\) 1.536, V 49.152, tied):
- \(P_{attn}\) = 576·576 + 2·576·192 + 576·576 = 331.776 + 221.184 + 331.776 = 884.736
- \(P_{FFN}\) = 3·576·1.536 = 2.654.208; \(P_{norm}\) = 1.152 → per layer **3.540.096**
- total = 49.152·576 + 30·3.540.096 + 576 = 28.311.552 + 106.202.880 + 576 = **134.515.008** = `safetensors.total` [dijalankan].

*Contoh angka 2 — Llama 3.1 8B* (d 4.096, L 32, H 32, K 8, \(d_h\) 128, \(d_{ff}\) 14.336, V 128.256, untied): \(P_{attn}\) = 16.777.216 + 8.388.608 + 16.777.216 = 41.943.040; \(P_{FFN}\) = 176.160.768; \(P_{norm}\) = 8.192 → per layer 218.112.000; × 32 = 6.979.584.000; + 2 × 525.336.576 + 4.096 = **8.030.261.248** (config dibaca dari mirror `unsloth/Meta-Llama-3.1-8B` karena repo resmi gated; total dari API repo resmi `meta-llama/Llama-3.1-8B`).

**Perluasan yang dibutuhkan model nyata.**
- QK-norm per head (Qwen3): + 2\(d_h\) per layer (Qwen3-0.6B: +256).
- QK-norm atas seluruh proyeksi (OLMo 2, OLMoE): + (H\(d_h\) + K\(d_h\)) per layer.
- Bias attention (gpt-oss, Qwen2): + H\(d_h\) + 2K\(d_h\) + d.
- Attention sink gpt-oss: + H per layer (64).
- MoE: router E·d (+ bias E bila ada), expert E·3·d·\(d_e\), shared expert S·3·d·\(d_e\); layer dense awal memakai \(d_{ff}\) dense.
- MLA DeepSeek-V3 per layer: \(d\,r_q + r_q + r_q H(d_{nope}+d_{rope}) + d(r_{kv}+d_{rope}) + r_{kv} + r_{kv}H(d_{nope}+d_v) + H d_v d\), dengan \(r_q\) = `q_lora_rank` 1.536, \(r_{kv}\) = `kv_lora_rank` 512 → 187.107.328 per layer.

**GPT-2 small sampai 124.439.808 (wajib).** d 768, L 12, \(d_{ff}\) = 4d = 3.072, V 50.257, T 1.024, LayerNorm (bobot + bias), semua linear berbias, tied:
- attention per blok: `c_attn` d·3d + 3d = 1.771.776; `c_proj` d·d + d = 590.592 → 2.362.368 = 4d² + 4d
- FFN per blok: `c_fc` d·4d + 4d = 2.362.368; `c_proj` 4d·d + d = 2.360.064 → 4.722.432 = 8d² + 5d
- dua LayerNorm per blok: 4d = 3.072 → blok **7.087.872** = 12d² + 13d
- total = Vd + Td + 12·7.087.872 + 2d = 38.597.376 + 786.432 + 85.054.464 + 1.536 = **124.439.808**.

**Mengapa metadata melaporkan 137.022.720.** Berkas `model.safetensors` resmi (160 tensor, F32) masih menyimpan 12 buffer `h.N.attn.bias` berbentuk [1, 1, 1.024, 1.024]: mask causal segitiga bawah, bukan parameter terlatih. 12 × 1.048.576 = 12.582.912; 124.439.808 + 12.582.912 = 137.022.720 = API = header [dijalankan; sama dengan R12 dan FACTS §3]. Paper GPT-2 menulis 117M; README `openai/gpt-2` mengakui hitungan awal keliru (FACTS §3).

### 2.3 Metadata safetensors: header vs API

**Definisi.** Berkas `.safetensors` diawali 8 byte panjang header, lalu header JSON yang memuat nama, dtype, shape, dan offset setiap tensor; bobot menyusul. Karena header di depan, metadata bisa dibaca lewat HTTP range tanpa mengunduh bobot. Ada dua angka "resmi":
1. **Header** (`huggingface_hub.get_safetensors_metadata`, kartu fungsi milik M12): jumlah elemen **fisik** per dtype, persis seperti tersimpan.
2. **API Hub** (`model_info(...).safetensors.total`, kartu fungsi M20): jumlah **logis** hasil olahan server.

**Aturan yang terbukti dari pencocokan (24 Des 2026).** Semuanya disimpulkan dari selisih yang persis sama; dokumentasi resmi aturan ini tidak ditemukan (§15).

| Kasus | Header | API | Aturan yang cocok persis |
|---|---|---|---|
| gpt-oss-20b (MXFP4) | BF16 1.804.459.584; U8 10.152.345.600 | BF16 1.804.459.584; U8 19.110.297.600 | blok FP4 ×2, tensor `*_scales` (U8) dibuang |
| DeepSeek-V4-Flash (FP4 + FP8) | … I8 141.733.920.768; F8_E8M0 8.858.737.664; I64 2.327.040 | I8 283.467.841.536; tanpa F8_E8M0; I64 2.327.040 | I8 ×2, skala E8M0 dibuang, buffer I64 dihitung |
| DeepSeek-V3 (FP8) | header tidak diambil; index memuat 45.808 tensor `weight_scale_inv` (F32) | F32 hanya 15.104 | skala F32 `weight_scale_inv` dibuang; 15.104 = 59 × 256 bias koreksi router |
| Gemma 4 E2B | 5.123.178.979 | 5.123.178.051 | 928 tensor berdimensi nol (shape `[]`) dihitung 0 |
| Mistral Large 4 | — | `safetensors: None` | bobot format `consolidated.safetensors` tidak diurai API |

*Hitungan cek MXFP4 gpt-oss-20b:* expert 24 layer × 32 expert × (2.880·5.760 + 2.880·2.880) = 19.110.297.600 nilai FP4. Blok 32 nilai disimpan 16 byte + 1 byte skala: 19.110.297.600/2 = 9.555.148.800 byte blok + 19.110.297.600/32 = 597.196.800 byte skala = 10.152.345.600 = U8 header persis.

### 2.4 Katalog jebakan: setiap selisih punya nama

| # | Jebakan | Model nyata | Selisih (elemen) | Cara mengenali |
|---|---|---|---|---|
| 1 | buffer mask causal ikut tersimpan | GPT-2 small | +12.582.912 | tensor `h.N.attn.bias` [1,1,T,T] |
| 2 | `lm_head` tersimpan walau tied | Qwen3-0.6B | +155.582.464 (= V·d) | `tie_word_embeddings: true` tetapi ada `lm_head.weight` |
| 3 | salinan embedding & head di modul MTP | DeepSeek-V3 | +926.679.040 × 2 | `model.layers.61.embed_tokens`, `shared_head.head` |
| 4 | buffer RoPE `inv_freq` ikut tersimpan | Kimi K2 Instruct | +3.416 (61 tensor × 56) | `self_attn.rotary_emb.inv_freq`; BF16 API 2.514.970.968 vs rumus 2.514.967.552 |
| 5 | buffer tabel hash token→expert | DeepSeek-V4-Flash | +2.327.040 = 3 × 129.280 × 6 (I64) | `ffn.gate.tid2eid` di 3 layer (`num_hash_layers` 3) |
| 6 | konstanta hash n-gram | Qwen4-35B-A3B | +35 (I64: 3 + 16 + 16) | `layer_multipliers`, `ngram_heads_offsets`, `ngram_heads_vocab_sizes` |
| 7 | norm tambahan | Qwen3 (`q_norm`/`k_norm`), OLMoE (QK-norm penuh) | +2\(d_h\) atau +(H+K)\(d_h\) per layer | tensor `self_attn.q_norm.weight` |
| 8 | bias dan sink tersembunyi | gpt-oss-20b | bias q/k/v/o, router, expert; sink 64 per layer | tensor `*_bias`, `self_attn.sinks` |
| 9 | FP4 dikemas dan tensor skala | gpt-oss, DeepSeek-V4, Kimi K3 | header ≈ setengah angka API | dtype U8/I8 + tensor skala |
| 10 | tensor skalar dihitung 0 oleh API | Gemma 4 E2B | −928 | 928 tensor `input_max`/`output_min`… shape `[]` |
| 11 | encoder lain di checkpoint yang sama | Qwen4 (vision 446.571.248), Gemma 4 E2B (audio 304.825.088, vision 167.365.056) | + ratusan juta | awalan `model.visual.`, `audio_tower` |
| 12 | modul MTP dihitung API, tidak oleh angka vendor | DeepSeek-V3, V4-Flash | 13,46B; 6,61B | awalan `mtp.` atau layer indeks L |

### 2.5 Total vs aktif pada MoE (hitungan wajib)

**Definisi.** Parameter **total** = semua yang tersimpan. Parameter **aktif** per token = parameter yang benar-benar dikalikan untuk satu token: semua bagian non-expert + k expert terpilih + shared expert + `lm_head`. Tabel embedding masukan hanya di-lookup (bukan perkalian), jadi vendor berbeda-beda: Mistral menulis "49B aktif (52B termasuk embedding dan layer keluaran)". Paper Engram mendefinisikan \(P_{tot}\) "excluding vocabulary embedding and LM head". Selalu sebutkan konvensinya.

**Contoh angka — gpt-oss-20b** (d 2.880, L 24, H 64, K 8, \(d_h\) 64, E 32, k 4, \(d_e\) 2.880, V 201.088):
- attention + bias per layer: 4.096·2.880 + 4.096 + 2·(512·2.880 + 512) + 2.880·4.096 + 2.880 = 26.550.080; sink 64; dua norm 5.760; router 32·2.880 + 32 = 92.192
- satu expert (gate_up + down + bias) = 2.880·5.760 + 5.760 + 2.880·2.880 + 2.880 = 24.891.840; 32 expert = 796.538.880
- per layer total 823.186.976; × 24 + embedding 579.133.440 + `lm_head` 579.133.440 + norm 2.880 = **20.914.757.184** (= API)
- aktif: per layer 26.550.080 + 64 + 5.760 + 92.192 + 4 × 24.891.840 = 126.215.456; × 24 + `lm_head` + norm = **3.608.307.264** ≈ "3.6B active" di README resmi. Dengan embedding masukan: 4.187.440.704.

**Contoh angka — DeepSeek-V3 vs kartu.** Model utama (61 layer MLA, 3 dense, 58 MoE 256 + 1 shared, untied) = 671.026.419.200 → "671B". Aktif (k = 8 + 1 shared, tanpa embedding masukan, tanpa MTP) = 36.625.618.432 → "37B". Checkpoint = 684.489.845.504 karena modul MTP.

Hasil lain (semua dihitung dari config, total = API persis):

| Model | Total | Aktif tanpa embedding masukan | Angka vendor |
|---|---|---|---|
| Mixtral 8x7B | 46.702.792.704 | 12.748.853.248 | "13B" (paper) |
| OLMoE-1B-7B-0924 | 6.919.161.856 | 1.178.994.688 | "1B" (nama) |
| Qwen3-30B-A3B | 30.532.122.624 | 3.041.867.776 | "A3B" |
| gpt-oss-120b | 116.829.156.672 | 5.132.849.472 | "117B / 5.1B" |
| DeepSeek-V4-Flash | 290.944.616.402 (main 284.334.567.511) | 13.270.101.591 | "284B / 13B" |
| Qwen4-35B-A3B | 56.823.261.843 | 3.323.425.920 (tanpa vision dan MTP) | "35B, 3B aktif, + 20B n-gram + 2B MTP" |

**Porsi expert aktif** (hitungan pengayaan, aturan baca): gpt-oss-20b 4/32 = 12,5%; Qwen3-30B-A3B 8/128 = 6,25%; DeepSeek-V4-Flash 6/256 = 2,3%; Kimi K3 16/896 = 1,8%.

### 2.6 Porsi embedding (hitungan wajib, ≥ 5 model)

Porsi = (tabel embedding token + `lm_head` bila untied + tabel n-gram/PLE) ÷ total. Semua dari §4 [dijalankan]:

| Model | Total (basis) | Embedding token (+ head) | Tabel n-gram / PLE | Porsi |
|---|---|---|---|---|
| GPT-2 small | 124.439.808 (unik) | 38.597.376 + `wpe` 786.432 (tied) | — | 31,02% (+0,63% posisi) |
| SmolLM2-135M | 134.515.008 | 28.311.552 (tied) | — | 21,05% |
| Qwen3-0.6B | 596.049.920 (unik) | 155.582.464 (tied) | — | 26,10% |
| Llama 3.1 8B | 8.030.261.248 | 2 × 525.336.576 | — | 13,08% |
| gpt-oss-20b | 20.914.757.184 | 2 × 579.133.440 | — | 5,54% |
| DeepSeek-V3 | 684.489.845.504 | 4 × 926.679.040 (termasuk salinan MTP) | — | 0,54% |
| Gemma 4 E2B | 5.123.178.051 | 402.653.184 (tied) | PLE 2.348.810.240 | 7,86% + 45,85% |
| DeepSeek-V4.1-Flash-1214 | 763.205.315.794 | 2 × 661.913.600 | Engram 196.613.849.600 | 0,17% + 25,76% |
| Qwen4-35B-A3B | 56.823.261.843 | 2 × 508.559.360 | n-gram 20.480.458.752 | 1,79% + 36,04% |

Pola yang harus dirasakan: pada model kecil embedding menelan seperlima sampai sepertiga model; pada model besar tabel token mengecil sampai di bawah 1%, lalu pada 2026 "embedding" kembali besar dalam bentuk baru: tabel per layer (PLE Gemma 4) dan tabel n-gram (Qwen4, DeepSeek-V4.1).

### 2.7 N-gram embedding / Engram (`s-engram`)

**Intuisi.** Banyak potongan teks bersifat statis dan lokal: nama orang, istilah baku, pola kode. Transformer biasa "menyusun ulang" potongan seperti itu dengan beberapa layer awal setiap kali bertemu. Engram memberi model sebuah lemari arsip raksasa: dua sampai empat token terakhir dipakai sebagai kunci, satu baris tabel diambil dalam waktu O(1), lalu model memutuskan lewat gerbang apakah isi arsip itu cocok dengan konteks.

**Definisi (sumber primer).** Cheng dkk. (DeepSeek-AI; kode resmi di github.com/deepseek-ai/Engram), "Conditional Memory via Scalable Lookup: A New Axis of Sparsity for Large Language Models", arXiv 2601.07372, v1 12 Jan 2026, v2 12 Jul 2026. Abstrak: Engram adalah "a module that modernizes classic N-gram embedding for O(1) lookup"; MoE = *conditional computation*, Engram = *conditional memory*.

**Rumus (paper §2.2–§2.4).**
1. *Tokenizer compression:* fungsi surjektif \(\mathcal{P}: V \to V'\) menyatukan token yang setara setelah normalisasi (NFKC, huruf kecil); pada tokenizer 128k mengurangi kosakata efektif 23%. (Config DeepSeek-V4.1: `engram_compressed_vocab_size` 99.092 dari `vocab_size` 129.280, turun 23,35%.)
2. *Multi-head hashing:* untuk orde n dan kepala k, \(z_{t,n,k} = \varphi_{n,k}(g_{t,n})\), \(\mathbf{e}_{t,n,k} = \mathbf{E}_{n,k}[z_{t,n,k}]\), tabel berukuran prima \(M_{n,k}\); hash "multiplicative-XOR"; \(\mathbf{e}_t = \Vert_{n=2}^{N}\Vert_{k=1}^{K}\mathbf{e}_{t,n,k}\).
3. *Gerbang kontekstual:* \(\mathbf{k}_t = W_K\mathbf{e}_t,\ \mathbf{v}_t = W_V\mathbf{e}_t,\ \alpha_t = \sigma\!\big(\mathrm{RMSNorm}(\mathbf{h}_t)^\top\mathrm{RMSNorm}(\mathbf{k}_t)/\sqrt{d}\big)\), \(\tilde{\mathbf{v}}_t = \alpha_t\mathbf{v}_t\).
4. *Konvolusi pendek:* \(\mathbf{Y} = \mathrm{SiLU}(\mathrm{Conv1D}(\mathrm{RMSNorm}(\tilde{\mathbf{V}}))) + \tilde{\mathbf{V}}\), kernel 4, dilasi = orde n-gram maksimum; lalu \(\mathbf{H}^{(\ell)} \leftarrow \mathbf{H}^{(\ell)} + \mathbf{Y}\).
5. *Multi-cabang (mHC, M = 4):* satu tabel dan satu \(W_V\) dibagi semua cabang, M matriks \(W_K^{(m)}\) berbeda, sehingga semua proyeksi dilebur jadi satu perkalian FP8.

**Hasil yang diklaim paper (kondisi: model riset DeepSeek, bukan produk).** Bentuk U pada pembagian anggaran parameter tidak aktif: memindahkan ±20–25% anggaran expert ke Engram memberi loss terbaik (rezim 10B: 1,7248 → 1,7109 di ρ ≈ 80%); Engram-27B mengungguli MoE-27B iso-parameter dan iso-FLOPs (MMLU +3,4; BBH +5,0; HumanEval +3,0; Multi-Query NIAH 84,2 → 97,0); tabel 100B parameter yang di-offload ke memori host menambah overhead < 3% karena indeks diketahui sebelum forward pass.

**Implementasi resmi yang bisa dibaca: Qwen4-35B-A3B** (kode `modeling_qwen4_moe.py`, transformers 5.27.1; config resmi):
- `ngram_size` 3 → orde 2 dan 3; `heads_per_ngram` 8 → 16 kepala; `ple_embed_dim` 2.048 → 128 dimensi per kepala; `ple_layer_ids` [2] → disuntikkan di layer 2.
- ukuran tabel per kepala = bilangan prima ke-(i+1) sesudah `ngram_vocab_size_base` − 1 = 16 prima berurutan 10.000.019 … 10.000.339; total 160.003.086 baris, dibulatkan ke kelipatan `make_ngram_vocab_size_divisible_by` 512 = 160.003.584 = 128 shard (`split_ngram_parts`) × 1.250.028 baris; × 128 dimensi = **20.480.458.752** parameter (sama persis dengan jumlah 128 tensor `ngram_embedding.shard_K.weight`).
- hash: \(m = t_0 \cdot a_0 \oplus t_1 \cdot a_1\) (bigram) atau \(\oplus\, t_2 \cdot a_2\) (trigram) dalam int64, \(a\) = pengali ganjil dari splitmix64 dengan `seed` 1234; indeks = \(m \bmod p_k\) + offset kepala.
- gerbang per cabang residual (4 cabang `hc_count`): kunci \(\mathrm{RMSNorm}(W_K e)\) (2.048 → 8.192), nilai \(W_V e\) (2.048 → 2.048), skor dibagi \(\sqrt{2048}\), diberi akar bertanda sebelum sigmoid (tambahan Qwen di atas paper), lalu konvolusi kausal depthwise kernel 4 dilasi 3 dengan SiLU.
- kartu model: "N-gram Embedding: 10,000,000 (bigrams/trigrams at layer 2)". Angka 10 juta adalah **ukuran dasar tabel per kepala**, bukan jumlah n-gram yang dikenal.

**DeepSeek-V4.1-Flash-1214** (config + header): `engram_layer_ids` [1, 14]; `engram_max_ngram_size` 4 (orde 2–4); `engram_n_heads` 8 × 3 orde = 24 kepala × `engram_head_dim` 256 = 6.144 dimensi; dua tabel berbaris 384.006.168 dan 384.016.682 (`engram_num_embeddings`, ±16 juta per kepala sesuai `engram_vocab_size` 16.000.000) × 256 dalam FP8 E4M3 dengan skala E8M0 per 32 nilai; proyeksi lebur `engram.wkv` (25.600 × 6.144) = 5 × 5.120 keluaran, cocok dengan "4 kunci per cabang + 1 nilai bersama" di paper §2.4 (tafsir dari shape). Kartu model tidak menjelaskan Engram; detail di luar shape ditandai belum terverifikasi.

**Contoh angka (lookup).** Per token Qwen4 mengambil 16 baris × 128 = 2.048 angka dari tabel 20,5 miliar: compute hampir nol, memori besar. Inilah alasan Engram disebut sumbu sparsity kedua: total parameter naik tanpa FLOPs per token naik (selain proyeksi gerbang 21.028.864 parameter).

**Miskonsepsi.** (1) "N-gram embedding = n-gram model M03": bukan; tabelnya dilatih bersama model dan keluarannya disaring gerbang kontekstual. (2) "Hash collision membuat tabel tidak berguna": paper memakai beberapa kepala berukuran prima berbeda dan gerbang yang menekan isi yang bertentangan dengan konteks. (3) "Tabel itu dipakai di setiap layer": hanya di layer tertentu (Qwen4: layer 2; DeepSeek-V4.1: layer 1 dan 14).

### 2.8 Multi-token prediction dan draft head (`s-mtp`)

**Intuisi.** Next-token prediction hanya menilai tebakan satu langkah ke depan. MTP meminta model juga menebak token kedua, ketiga, dan seterusnya dari posisi yang sama. Sinyal belajar bertambah, dan kepala tambahan itu bisa dipakai saat inferensi sebagai "penebak cepat" yang tebakannya diverifikasi model utama.

**Dua bentuk.**
1. *Kepala paralel* (Gloeckle dkk. 2024, arXiv 2404.19737, Meta): n kepala keluaran independen di atas satu batang bersama; loss = jumlah cross-entropy n token ke depan. Diklaim: model 13B memecahkan 12% lebih banyak soal HumanEval dan 17% lebih banyak MBPP; model 4-token "up to 3 times faster at inference" lewat self-speculative decoding.
2. *Modul berurutan* (DeepSeek-V3, arXiv 2412.19437 §2.2): D modul berurutan, masing-masing menggabungkan representasi layer sebelumnya dengan embedding token berikutnya (proyeksi `eh_proj` d × 2d), satu blok Transformer, lalu kepala keluaran yang dibagi dengan model utama; menjaga rantai kausal. Paper: "we can directly discard the MTP modules … Additionally, we can also repurpose these MTP modules for speculative decoding".

**Menghitung parameter MTP (DeepSeek-V3, D = 1).** Satu layer MoE penuh 11.507.286.272 (MLA 187.107.328 + dua norm 14.336 + MoE 11.320.164.608) + `enorm`/`hnorm` 14.336 + `eh_proj` 7.168 × 14.336 = 102.760.448 + norm kepala 7.168 = 11.610.068.224 unik, ditambah salinan `embed_tokens` dan `shared_head.head` (2 × 926.679.040) = 13.463.426.304 ≈ "14B" di README. Qwen4-35B-A3B: tensor `mtp.*` = 858.624.768; kartu menulis "2B MTP" (selisih ±1,02B sama dengan embedding + `lm_head` yang dipakai bersama; tafsir, §15).

**Pemakai MTP menurut config resmi** (24 Des 2026): DeepSeek-V3 dan V3-0324 (`num_nextn_predict_layers` 1), DeepSeek-V4-Flash dan V4-Pro (1), DeepSeek-V4.1-Flash-1214 (3, plus field `dspark_*`), Qwen3.5-397B-A17B dan Qwen4-35B-A3B (`mtp_num_hidden_layers` 1), GLM-5.4 (1), MiniMax-M3 (`num_mtp_modules` 7 dan `num_nextn_predict_layers` 1). Kimi K2 dan Kimi K3: `num_nextn_predict_layers` 0, jadi tidak ada MTP di checkpoint.

**Bukti pemakaian sebagai draft head (dipisah tegas).**
- *Eksplisit di dokumen resmi:* kartu Mistral Large 4: "The checkpoint ships a DSpark draft head next to the target weights: 3 dense MLA draft layers in BF16 that propose a block of 3 tokens with a recurrent Markov head", vLLM `--speculative-config '{"method": "dspark", "num_speculative_tokens": 3}'`, "up to 1.9x higher throughput". Kartu Qwen4-35B-A3B (pembaruan 2026/12/07): "The Multi-Token Prediction (MTP) module has been updated to improve generation speed; the main model weights remain unchanged". Paper DeepSeek-V3: bisa dipakai untuk speculative decoding.
- *Tafsir nama field/tensor (jangan ditulis sebagai fakta):* DeepSeek-V4.1-Flash-1214 punya `dspark_block_size` 5, `dspark_target_layer_ids` [37, 38, 39], `dspark_markov_rank` 256, `dspark_n_routed_experts` 128 dan tensor `mtp.N.markov_head.*`, `mtp.N.confidence_head.proj`, `mtp.N.main_proj` (5.120 × 15.360 = 3 × 5.120 masukan). Kemiripan dengan uraian DSpark di kartu Mistral kuat, tetapi kartu DeepSeek tidak menjelaskannya.

**Hitungan pengayaan (rinci di M26/M39).** Bila setiap token tebakan diterima dengan peluang α dan draft mengusulkan k token, harapan token per langkah verifikasi = \((1-\alpha^{k+1})/(1-\alpha)\) (Leviathan dkk. 2023). Ilustrasi: α = 0,8, k = 3 → (1 − 0,4096)/0,2 = 2,952 token per langkah.

### 2.9 Lisensi dan format rilis (`s-lisensi-format`)

**Lisensi model** = syarat hukum pemakaian bobot, terpisah dari lisensi kode. Empat kelas yang terlihat di checkpoint yang dibuka:
1. *Permisif:* MIT (GPT-2, DeepSeek-V3-0324, V4, V4.1), Apache-2.0 (Mistral 7B, Mixtral, OLMoE, SmolLM2, Qwen3, Qwen3.5, Qwen4-35B-A3B, Qwen3.8-27B, gpt-oss, Gemma 4).
2. *Modified MIT* (Kimi K2): MIT + kewajiban tampilan nama untuk produk sangat besar.
3. *Kustom berambang* 2026: Kimi K3 License, GLM-5.4 License, Qwen3.8-Max License, Mistral Ecosystem Open-Weight License, MiniMax Community License, StepFun Model License 1.0. Polanya: izin luas ala MIT, ditambah ambang pendapatan atau pengguna untuk bisnis Model-as-a-Service.
4. *Komunitas dan gated:* Llama 3.1 Community License, repo `gated: manual` (perlu persetujuan sebelum berkas bisa diunduh; metadata API tetap terbaca).

**Mengapa dicatat per checkpoint:** keluarga yang sama berganti lisensi. DeepSeek-V3 (repo 2024-12-25) punya `LICENSE-MODEL` "DEEPSEEK LICENSE AGREEMENT Version 1.0, 23 October 2023" + `LICENSE-CODE` MIT, sedangkan DeepSeek-V3-0324 (repo 2025-03-24) berlisensi MIT. Qwen3.8-27B Apache-2.0, Qwen3.8-2.4T-A95B lisensi kustom. Gemma 3 dulu berlisensi Gemma dan gated (pramuka S2), Gemma 4 Apache-2.0.

**Format rilis** (dari dtype API, header, `quantization_config`, kartu): BF16 penuh (Qwen4, Gemma 4, Qwen3.5); FP8 E4M3 blok 128×128 + skala (DeepSeek-V3, Step-5, GLM-5.4 dengan `modules_to_not_convert`); FP4 hanya untuk expert + FP8 untuk sisanya (DeepSeek-V4: "FP4 + FP8 Mixed"); MXFP4 untuk bobot expert MoE (gpt-oss, "post-trained with MXFP4"); MXFP4 bobot / MXFP8 aktivasi dengan quantization-aware training (Kimi K3); format consolidated Mistral + repo NVFP4 terpisah (Mistral Large 4). Rincian format: M38.

**Resmi vs mirror.** Repo resmi = di bawah organisasi vendor (`meta-llama`, `deepseek-ai`, `Qwen`, `google`, `openai`, `mistralai`, `moonshotai`, `zai-org`, `MiniMaxAI`). Mirror (mis. `unsloth/Meta-Llama-3.1-8B`) berguna untuk membaca config repo gated, tetapi lisensi dan angka total wajib dicek di repo resmi (FOUNDATION-SPEC §5). Repo GPT-2 resmi yang dipakai kursus berada di org `openai-community` (`openai-community/gpt2`).

### 2.10 Model tertutup: yang tidak terlihat (`s-yang-tak-terlihat`)

**Dinyatakan resmi (dibuka 24 Des 2026):**
- Google, kartu Gemini 4 Argon: "Gemini 4 Argon is a large scale sparse mixture-of-experts (MoE)"; kartu Gemini 4 Carbon: "Gemini 4 Carbon is based on Gemini 4 Argon" dan merujuk ke kartu Argon untuk arsitektur, data, dan hardware. Tidak ada jumlah parameter, layer, atau expert.
- OpenAI, system card GPT-6.3 Astra §1.1 "Model Data and Training": "trained on diverse datasets that were processed and filtered to reduce the amount of personal information"; "OpenAI reasoning models are trained to reason through reinforcement learning". Tidak ada arsitektur.
- Anthropic, Transparency Hub: di bawah heading "Model architecture and training methodology" isinya hanya "pretrained on large, diverse datasets to acquire language capabilities … underwent substantial post-training" (contoh entri Claude Sonnet 5.5, Haiku 5.5, Opus 5.5); data: "a proprietary mix of publicly available information …, public and private datasets, and other sources, such as synthetic data generated by other models".
- Yang juga resmi tetapi bukan arsitektur: tokenizer Anthropic sejak Opus 4.7 menghasilkan ±30% lebih banyak token (FACTS-RISET R00/R01).

**Tidak dipublikasikan:** jumlah parameter total dan aktif, jumlah layer, dimensi, jenis attention, jumlah expert, panjang konteks training, komposisi data, compute (FACTS §4).

**Mengapa perilaku tidak membuka arsitektur.** Model berarsitektur berbeda bisa dilatih (atau didistilasi) sampai perilakunya mirip; latensi dan tokens/detik bergantung pada hardware, batching, kuantisasi, dan speculative decoding; API frontier menyembunyikan logprobs dan parameter sampling (FACTS §4). Yang bisa diukur pihak ketiga hanyalah perilaku dan biaya, bukan bentuk jaringan.

**Template kalimat.** "Menurut [dokumen, tanggal], [vendor] menyatakan [kutipan]. [Hal X] tidak dipublikasikan. Angka [Y] yang beredar berasal dari [sumber pihak ketiga] dan berstatus spekulasi."

### 2.11 Miskonsepsi wajib

1. **"Jumlah parameter di nama model selalu sama dengan isi berkasnya."** Bantahan dengan angka: "671B" vs 684.489.845.504 (DeepSeek-V3, MTP); "284B" vs 290.944.616.402 (V4-Flash, MTP); "35B" vs 56.823.261.843 (Qwen4, + n-gram + MTP + vision); GPT-2 "117M" di paper vs 124.439.808; "0.6B" vs 751.632.384 tersimpan.
2. **"Dua model berukuran sama pasti berarsitektur sama."** Qwen3-30B-A3B vs Nemotron-Labs-Cascade-3-30B-A3B (attention penuh vs hibrida Mamba); sebaliknya Llama 3.1 8B dan Mistral 7B v0.3 berblok identik tetapi totalnya berbeda 782.237.696.
3. **"Ringkasan blog cukup; tidak perlu membuka konfigurasi."** Contoh nyata: ringkasan "MTP 2B" Qwen4 tidak cocok dengan 858.624.768 tensor MTP; klaim "Kimi K3 memakai drafter EAGLE-3" (pramuka S2, sumber sekunder) tidak didukung config (`num_nextn_predict_layers` 0) maupun kartu; arti "10 juta n-gram" baru jelas dari kode.
4. **"Arsitektur model tertutup bisa disimpulkan dari perilakunya."** §2.10.

## 3. Detail arsitektur & layer

Semua angka dari `config.json` dan header safetensors resmi (24 Des 2026), dicek ulang dengan skrip §4. Shape ditulis (keluaran, masukan) seperti tersimpan.

### 3.1 gpt-oss-20b (Apache-2.0; objek bedah permisif 1)

| Nama | Operasi | Hyperparameter | Shape tersimpan | Parameter (logis) |
|---|---|---|---|---|
| `embed_tokens` | lookup | V 201.088, d 2.880 | (201088, 2880) BF16 | 579.133.440 |
| per layer × 24: `input_layernorm` | RMSNorm | eps 1e-5 | (2880,) | 2.880 |
| `self_attn.q_proj` + bias | linear | 64 head × 64 | (4096, 2880) + (4096) | 11.800.576 |
| `k_proj`, `v_proj` + bias | linear | 8 KV head × 64 (GQA 8:1) | (512, 2880) + (512) masing-masing | 2 × 1.475.072 |
| `o_proj` + bias | linear | | (2880, 4096) + (2880) | 11.799.360 |
| `self_attn.sinks` | sink per head | 64 | (64,) | 64 |
| jenis attention | `layer_types` | 12 `sliding_attention` (window 128) berselang 12 `full_attention` | — | — |
| `post_attention_layernorm` | RMSNorm | | (2880,) | 2.880 |
| `mlp.router` + bias | linear | 32 expert, top-4 | (32, 2880) + (32) | 92.192 |
| `experts.gate_up_proj` + bias | SwiGLU (dengan clamp `swiglu_limit` 7) | 32 × (2880 → 2 × 2880) | blok (32, 5760, 90, 16) U8 + skala (32, 5760, 90) U8; bias (32, 5760) | 530.841.600 + 184.320 |
| `experts.down_proj` + bias | linear | 32 × (2880 → 2880) | blok (32, 2880, 90, 16) U8 + skala; bias (32, 2880) | 265.420.800 + 92.160 |
| = per layer | | | | 823.186.976 |
| `norm` | RMSNorm | | (2880,) | 2.880 |
| `lm_head` | linear (untied) | | (201088, 2880) | 579.133.440 |
| **Total** | | | | **20.914.757.184** (aktif 3.608.307.264) |

### 3.2 Qwen4-35B-A3B (Apache-2.0; objek bedah permisif 2, model 2026)

Teks: d 2.048, 40 layer = 10 × (3 Gated DeltaNet + 1 Qwen Sparse Attention), semua FFN MoE, residual 4 cabang, tanpa RMSNorm per layer biasa (normalisasi di modul residual).

| Komponen | Hyperparameter (config) | Shape per layer | Per layer | × layer | Total |
|---|---|---|---|---|---|
| embedding token | V 248.320 | (248320, 2048) | — | 1 | 508.559.360 |
| Gated DeltaNet (`linear_attn`) | 16 kepala QK × 128, 32 kepala V × 128, conv 4 | qkv (8192, 2048), z (4096, 2048), a/b (32, 2048), conv (8192, 1, 4), out (2048, 4096), `A_log`/`dt_bias` 32, norm 128 | 33.718.464 | 30 | 1.011.553.920 |
| Qwen Sparse Attention | 16 Q × 256 (q_proj selebar 2 × 4.096; tafsir dari shape dan `output_gate_type: sigmoid`: separuhnya gerbang keluaran), 2 KV × 256, RoPE parsial 0,25 | q (8192, 2048), k/v (512, 2048), o (2048, 4096), q/k_norm 256 | 27.263.488 | 10 | 272.634.880 |
| indexer | 4 kepala query + 1 kunci × 128, anggaran 2.048 token | (640, 2048) + 2 norm 128 | 1.310.976 | 10 | 13.109.760 |
| router | 256 expert | (256, 2048) | 524.288 | 40 | 20.971.520 |
| expert routed | top-8, \(d_e\) 512 | gate_up (256, 1024, 2048), down (256, 2048, 512) | 805.306.368 | 40 | 32.212.254.720 |
| shared expert + gerbang | \(d_s\) 512 | 3 × 1.048.576 + (1, 2048) | 3.147.776 | 40 | 125.911.040 |
| gated residual | 4 cabang, rank 256 | 2 modul × (norm 8.192 + 2 × 2.097.152 + inject 32.768) | 8.470.528 | 40 | 338.821.120 (+ mixer model 4.202.496) |
| tabel n-gram | 16 kepala prima ≈ 10 juta × 128 | 128 shard (1250028, 128) | — | layer 2 | 20.480.458.752 |
| proyeksi & gerbang n-gram | kunci 2.048 → 8.192, nilai 2.048 → 2.048, conv 4 dilasi 3 | | — | layer 2 | 21.028.864 (+ 35 buffer I64) |
| `lm_head` | untied | (248320, 2048) | — | 1 | 508.559.360 |
| MTP | 1 layer sparse attention + MoE | awalan `mtp.` | — | 1 | 858.624.768 |
| vision encoder | 27 blok, d 1.152 | awalan `model.visual.` | — | 1 | 446.571.248 |
| **Total** | | | | | **56.823.261.843** |

Pembagian versi kartu: backbone teks (tanpa n-gram, MTP, vision) 35.016.578.176 ≈ "35B"; n-gram 20,5B ≈ "20B"; aktif 3.323.425.920 ≈ "3B".

### 3.3 DeepSeek-V4-Flash (MIT; flagship 1, dibedah dari header)

d 4.096, 43 layer, 64 head × 512, satu KV head 512 (laten bersama), `q_lora_rank` 1.024, keluaran berkelompok (`o_groups` 8 × `o_lora_rank` 1.024), MoE 256 expert top-6 + 1 shared (\(d_e\) 2.048), 3 layer pertama MoE ber-hash, mHC 4 cabang, konteks 1.048.576.

| Komponen | Shape | Per layer | Layer | Total (logis) |
|---|---|---|---|---|
| embedding / head (untied) | (129280, 4096) × 2 | — | — | 1.059.061.760 |
| attention: `wq_a`, `q_norm`, `wq_b`, `wkv`, `kv_norm`, `wo_a`, `wo_b`, `attn_sink` | (1024, 4096), 1024, (32768, 1024), (512, 4096), 512, (8192, 4096), (4096, 8192), 64 | 106.956.352 | 43 | 4.599.123.136 |
| kompresor KV rasio 4 (CSA) | wkv/wgate (1024, 4096), ape (4, 1024), norm 512 | 8.393.216 | 21 | 176.257.536 |
| kompresor KV rasio 128 (HCA) | wkv/wgate (512, 4096), ape (128, 512), norm 512 | 4.260.352 | 20 | 85.207.040 |
| indexer (hanya layer rasio 4) | wq_b (8192, 1024), weights_proj (64, 4096), kompresor sendiri | 10.749.056 | 21 | 225.730.176 |
| layer 0–1 | rasio 0 = hanya sliding window 128 | — | 2 | — |
| router + bias koreksi | (256, 4096) + 256 (40 layer) | 1.048.576 | 43 | 45.099.008 |
| buffer hash `tid2eid` | (129280, 6) I64 | — | 3 | 2.327.040 |
| expert routed (FP4) | 256 × 3 × (2048 × 4096) | 6.442.450.944 | 43 | 277.025.390.592 |
| shared expert (FP8) | 3 × (2048 × 4096) | 25.165.824 | 43 | 1.082.130.432 |
| mHC (`hc_*_fn` 24 × 16.384 = n² + 2n untuk n = 4) | | 786.486 | 43 | 33.884.439 (dengan kepala) |
| norm | 2 × 4.096 per layer + akhir | | | 356.352 |
| MTP (1 layer) | awalan `mtp.0.` | | 1 | 6.610.048.891 |
| **Total** | | | | **290.944.616.402** (tanpa MTP 284.334.567.511; aktif 13.270.101.591) |

DeepSeek-V4-Pro (config + API saja): d 7.168, 61 layer (31 HCA + 30 CSA), 384 expert × \(d_e\) 3.072, total API 1.598.839.674.782; massa expert I8 logis 1.572.763.336.704 = 62 layer (61 + MTP) × 384 × 3 × 7.168 × 3.072, persis.

### 3.4 Kimi K3 (Kimi K3 License; flagship 2, batas informasi)

Dari config, kartu, dan dtype API (header tidak diambil): 93 layer (69 KDA + 24 Gated MLA, `mla_use_nope` true), d 7.168, 96 head, 1 layer dense (`intermediate_size` 33.792), 92 layer MoE: 896 expert top-16 + 2 shared, `moe_intermediate_size` 3.072, expert bekerja di dimensi laten `routed_expert_hidden_size` 3.584 ("Stable LatentMoE"), aktivasi `situ` (SiTU-GLU), Attention Residuals `attn_res_block_size` 12, V 163.840, konteks 1.048.576, MXFP4. API: F32 11.122.432 + BF16 57.179.884.544 + U8 2.722.740.830.208 = 2.779.931.837.184 ("2.8T"). **Cocok persis:** 92 × 896 × 3 × 3.584 × 3.072 = 2.722.740.830.208 = U8 API, jadi seluruh bobot berpresisi 4-bit adalah expert routed. Perkiraan aktif: 16 expert × 92 layer × 33.030.144 = 48.620.371.968 + semua BF16/F32 selain embedding masukan dan vision encoder (kartu: 401M) ≈ 104,2B, konsisten dengan "104B" di kartu (perkiraan, mengasumsikan semua bagian BF16 non-embedding aktif). Yang **tidak** bisa dipastikan tanpa header: pembagian 57,18B BF16 antara KDA, MLA, shared expert, proyeksi laten, dan vision.

### 3.5 G3: enam model dalam skala yang sama (angka untuk gambar)

| Model (tahun) | Lisensi | L | d | Mixer | FFN | Total tersimpan | Aktif |
|---|---|---|---|---|---|---|---|
| GPT-2 small (2019) | MIT | 12 | 768 | 12 MHA penuh | dense GELU | 124,4 juta (+12,6 juta buffer) | sama |
| SmolLM2-135M (2024) | Apache-2.0 | 30 | 576 | 30 GQA 9:3 | SwiGLU | 134,5 juta | sama |
| gpt-oss-20b (2025) | Apache-2.0 | 24 | 2.880 | 12 window 128 + 12 penuh | MoE 32/4 | 20,91 miliar | 3,61 miliar |
| Qwen4-35B-A3B (2026) | Apache-2.0 | 40 | 2.048 | 30 Gated DeltaNet + 10 sparse | MoE 256/8+1, n-gram di layer 2 | 56,82 miliar | 3,32 miliar |
| DeepSeek-V4-Flash (2026) | MIT | 43 | 4.096 | 2 window + 21 CSA + 20 HCA | MoE 256/6+1 (3 hash) | 290,94 miliar | 13,27 miliar |
| Kimi K3 (2026) | Kimi K3 License | 93 | 7.168 | 69 KDA + 24 MLA | 1 dense + 92 LatentMoE 896/16+2 | 2.779,93 miliar | ±104 miliar (kartu) |

Rentang total 124 juta → 2,78 triliun = faktor ±22.000; gambar G3 wajib memakai skala log untuk volume, atau skala linear dengan GPT-2 sebagai titik hampir tak terlihat (keduanya diberi label).

## 4. Kode terverifikasi & referensi fungsi

Lingkungan: `.work/venv` (Python 3.12), transformers 5.27.1, huggingface_hub 2.8.0, safetensors 0.8.0, torch 2.16.0+cpu; `HF_HOME` = `.work/cache/hf`; tanpa token HF (permintaan anonim). Skrip riset di `.work/scratch/riset-M20/` (`fetch.py`, `headers.py`, `hitung.py`, `dekomposisi.py`, `unduh_config_demo.py`, `autoconfig_demo.py`, `sidecar.py`). Tidak ada bobot yang diunduh; hanya `config.json`, `model.safetensors.index.json`, `generation_config.json`, README, LICENSE, dan header safetensors (HTTP range).

### 4.1 Ambil config dan metadata tanpa bobot [dijalankan]

```python
import json
from huggingface_hub import model_info, hf_hub_download

p = hf_hub_download("HuggingFaceTB/SmolLM2-135M", "config.json")          # path lokal (str)
cfg = json.load(open(p, encoding="utf-8"))
dr = hf_hub_download("HuggingFaceTB/SmolLM2-135M", "model.safetensors", dry_run=True)
mi = model_info("HuggingFaceTB/SmolLM2-135M",
                expand=["safetensors", "cardData", "gated", "createdAt", "sha"])
print(type(p).__name__, sorted(cfg)[:3])
print(type(dr).__name__, dr.file_size, dr.will_download)
print(mi.safetensors.total, mi.safetensors.parameters, mi.card_data.get("license"), mi.gated, mi.created_at, mi.sha[:7])
```

Keluaran nyata (24 Des 2026):
```text
str ['architectures', 'attention_bias', 'attention_dropout']
DryRunFileInfo 269060552 False
134515008 {'BF16': 134515008} apache-2.0 False 2024-10-31 00:46:04+00:00 93efa2f
```
`DryRunFileInfo` berisi `commit_hash`, `file_size`, `filename`, `is_cached`, `local_path`, `will_download`. Di Windows tanpa Developer Mode, setiap unduhan pertama mencetak peringatan symlink (cache menyalin berkas); tidak fatal.

### 4.2 `AutoConfig`: objek tervalidasi, tiga kegagalan, field yang ditulis ulang [dijalankan]

```python
from transformers import AutoConfig
c = AutoConfig.from_pretrained("HuggingFaceTB/SmolLM2-135M")
print(type(c).__name__, c.rope_parameters, hasattr(c, "rope_theta"))
q = AutoConfig.from_pretrained("Qwen/Qwen4-35B-A3B").text_config
print(type(q).__name__, q.ngram_size, q.seed, q.layer_types[:4])
for repo in ["meta-llama/Llama-3.1-8B", "moonshotai/Kimi-K3", "zai-org/GLM-5.4"]:
    try:
        AutoConfig.from_pretrained(repo)
    except Exception as e:
        print(repo, type(e).__name__, str(e)[:90])
```

Keluaran nyata (dipotong):
```text
LlamaConfig {'rope_theta': 100000, 'rope_type': 'default'} False
Qwen4MoeTextConfig 3 1234 ['linear_attention', 'linear_attention', 'linear_attention', 'indexed_attention']
meta-llama/Llama-3.1-8B OSError You are trying to access a gated repo. Make sure to have access to it at https://hugg
moonshotai/Kimi-K3 ValueError The repository moonshotai/Kimi-K3 contains custom code which must be executed to correct
zai-org/GLM-5.4 ValueError The checkpoint you are trying to load has model type `glm_loop` but Transformers does not re
```
Catatan: berkas `config.json` Qwen4 menulis `"full_attention"` dan tidak memuat `seed`; keduanya berasal dari kelas `Qwen4MoeTextConfig`. `DeepseekV4Config` mengembalikan `rope_parameters` bertingkat `{'main': …, 'compress': …}` dengan `partial_rotary_factor` 0,125.

### 4.3 Rumus inti gaya Llama dan GPT-2 [dijalankan]

```python
def count_llama(c, qk_norm=False):
    d, L, H = c["hidden_size"], c["num_hidden_layers"], c["num_attention_heads"]
    K = c.get("num_key_value_heads", H); hd = c.get("head_dim") or d // H
    f, V = c["intermediate_size"], c["vocab_size"]
    attn = d*H*hd + 2*d*K*hd + H*hd*d + (2*hd if qk_norm else 0)
    per_layer = attn + 3*d*f + 2*d
    total = V*d + L*per_layer + d + (0 if c.get("tie_word_embeddings") else V*d)
    return per_layer, total

def count_gpt2(c):
    V, T, d, L = c["vocab_size"], c["n_positions"], c["n_embd"], c["n_layer"]
    f = c.get("n_inner") or 4*d                      # null di config -> 4d dari kode
    block = (d*3*d + 3*d) + (d*d + d) + (d*f + f) + (f*d + d) + 4*d
    return V*d + T*d + L*block + 2*d, L*T*T           # (parameter, buffer mask)
```
Hasil (semua = `safetensors.total` API): SmolLM2-135M (3.540.096; 134.515.008); Llama 3.1 8B (218.112.000; 8.030.261.248); Mistral 7B v0.3 (218.112.000; 7.248.023.552); Qwen3-0.6B dengan `qk_norm=True`: 596.049.920 + `lm_head` tersimpan 155.582.464 = 751.632.384; GPT-2: (124.439.808, 12.582.912) → 137.022.720. Rumus MoE, gpt-oss, MLA ada di `hitung.py`; hasilnya di tabel §2.5 dan baris berikut:

```text
### DeepSeek-V3 (deepseek-ai/DeepSeek-V3)
  = parameter unik                                 682,636,487,424
  + MTP: salinan embed_tokens                          926,679,040
  + MTP: salinan shared_head.head                      926,679,040
  = hitungan                                       684,489,845,504   API safetensors.total = 684,489,845,504  selisih = 0
  [main_model] 671,026,419,200
### Kimi K2 Instruct  = hitungan 1,026,408,232,448   API = 1,026,408,235,864  selisih = 3,416   <- buffer inv_freq 61 x (56,)
```

### 4.4 Dekomposisi dari header dengan aturan hitung logis [dijalankan]

```python
def logical_count(name, dtype, shape):
    n = math.prod(shape)                       # shape [] -> 1 (header); API menghitung 0
    if dtype == "F8_E8M0" or name.endswith("_scales"):
        return 0                               # skala kuantisasi: tidak dihitung API
    return n * (2 if dtype in ("I8", "U8") else 1)   # FP4 dikemas dua nilai per byte
```
Header diambil dengan `get_safetensors_metadata(repo)` (kartu fungsi milik M12): gpt-oss-20b 459 tensor (1,3 detik), Qwen4-35B-A3B 1.466 tensor, DeepSeek-V4-Flash 69.187 tensor (4,4 detik), DeepSeek-V4.1-Flash-1214 96.085 tensor, Kimi K2 139.644 tensor (9,6 detik). Keluaran nyata (dipotong):
```text
### Qwen/Qwen4-35B-A3B
  expert routed                                  32,212,254,720  56.688%
  tabel n-gram (Engram-style)                    20,480,458,752  36.042%
  Gated DeltaNet (30 layer)                       1,011,553,920   1.780%
  MTP (1 layer)                                     858,624,768   1.511%
  ...
  BUFFER konstanta hash n-gram (I64)                         35   0.000%
  = total logis (tanpa skala)                    56,823,261,843   API total 56,823,261,843  selisih 0
### deepseek-ai/DeepSeek-V4-Flash
  header fisik per dtype: {'F32': 36168018, 'BF16': 1415259264, 'F8_E8M0': 8858737664, 'F8_E4M3': 6023020544, 'I8': 141733920768, 'I64': 2327040}
  expert routed                                 277,025,390,592  95.216%
  MTP (1 layer)                                   6,610,048,891   2.272%
  = total logis (tanpa skala)                   290,944,616,402   API total 290,944,616,402  selisih 0
  skala kuantisasi (tidak dihitung API): 8,858,737,664; buffer I64: 2,327,040
### deepseek-ai/DeepSeek-V4.1-Flash-1214
  tabel Engram (n-gram)                         196,613,849,600  25.762%
  = total logis (tanpa skala)                   763,205,315,794   API total 763,205,315,794  selisih 0
```
Kasus tensor skalar: header Gemma 4 E2B 5.123.178.979 (928 tensor shape `[]`), API 5.123.178.051.

### 4.5 Hash n-gram Qwen4 dari kode resmi [dijalankan]

```python
import math, torch
from transformers.models.qwen4_moe.modeling_qwen4_moe import _build_layer_multipliers, _find_nth_prime_after
sizes = [_find_nth_prime_after(10_000_000 - 1, i + 1) for i in range(16)]   # 16 kepala
offs = [sum(sizes[:i]) for i in range(16)]
m = _build_layer_multipliers(248320, 3, 0, 1234)          # vocab, ngram_size, ple_layer_index, seed
t0, t1, t2 = torch.tensor([1000]), torch.tensor([2000]), torch.tensor([3000])  # token t, t-1, t-2
bigram = t0 * m[0] ^ t1 * m[1]
trigram = bigram ^ t2 * m[2]
rows_bi = [int(torch.remainder(bigram, s)) + o for s, o in zip(sizes[:8], offs[:8])]
print(sizes[0], sizes[-1], math.ceil(sum(sizes) / 512) * 512, m.tolist(), rows_bi[:3])
```
Keluaran nyata: `10000019 10000339 160003584 [23703573157769, 20109073645365, 8052911324071] [234253, 12936375, 27259071]`; trigram 40.251.242.644.188.208 → baris kepala 8–10: 81.494.330; 91.840.552; 103.052.658. Perkalian int64 meluap (wraparound) secara sengaja; replika Python murni harus memakai `& (2**64 - 1)` lalu tafsir bertanda, JavaScript wajib `BigInt` (§7, §9).

### 4.6 Kartu fungsi

**`transformers.AutoConfig.from_pretrained`** — transformers 5.27.1 · docstring dari paket terpasang (halaman https://huggingface.co/docs/transformers/model_doc/auto tidak dibuka)
`AutoConfig.from_pretrained(pretrained_model_name_or_path: str | os.PathLike[str], **kwargs)`

| Parameter | Tipe | Default | Arti |
|---|---|---|---|
| `pretrained_model_name_or_path` | str / PathLike | wajib | id repo Hub, folder hasil `save_pretrained`, atau path berkas JSON |
| `cache_dir` | str / PathLike | None | folder cache selain bawaan |
| `force_download` | bool | False | unduh ulang walau ada di cache |
| `proxies` | dict[str, str] | None | proxy per protokol |
| `revision` | str | `"main"` | cabang, tag, atau hash commit (pakai sha untuk reprodusibilitas) |
| `return_unused_kwargs` | bool | False | bila True kembalikan `(config, unused_kwargs)` |
| `trust_remote_code` | bool | False | izinkan kode kustom dari repo; **kursus: tetap False** |
| `**kwargs` lain | — | — | nilai atribut konfigurasi untuk menimpa isi berkas |

Return: instance subkelas `PreTrainedConfig` yang dipilih dari `model_type` (mis. `LlamaConfig`, `Qwen4MoeConfig` dengan `text_config`, `DeepseekV4Config`), atau tuple bila `return_unused_kwargs=True`. Jebakan: (1) repo gated → `OSError` (401); (2) repo berkode kustom tanpa `trust_remote_code` → `ValueError`; (3) `model_type` yang belum dikenal versi terpasang → `ValueError` (GLM-5.4 `glm_loop`); (4) nilai bisa berbeda dari berkas mentah (Qwen4 `full_attention` → `indexed_attention`) dan default kelas muncul walau tidak ada di berkas (`seed` 1234); (5) `rope_theta` + `rope_scaling` digabung ke `rope_parameters` untuk sebagian kelas, tetapi `DeepseekV4Config` tetap punya `rope_theta` (FACTS §2 perlu nuansa ini); (6) `n_inner=None` GPT-2 tidak berarti nol.

**`huggingface_hub.model_info`** — huggingface_hub 2.8.0 · docstring terpasang (https://huggingface.co/docs/huggingface_hub/package_reference/hf_api tidak dibuka)
`model_info(repo_id: str, *, revision: str | None = None, timeout: float | None = None, securityStatus: bool | None = None, files_metadata: bool = False, expand: list[ExpandModelProperty_T] | None = None, token: bool | str | None = None) -> ModelInfo`

| Parameter | Tipe | Default | Arti |
|---|---|---|---|
| `repo_id` | str | wajib | `org/nama` |
| `revision` | str | None | revisi yang ditanyakan |
| `timeout` | float | None | batas waktu permintaan |
| `securityStatus` | bool | None | sertakan status keamanan (`security_repo_status`) |
| `files_metadata` | bool | False | ukuran dan info LFS tiap berkas |
| `expand` | list[str] | None | hanya properti ini: antara lain `author`, `cardData`, `config`, `createdAt`, `downloads`, `gated`, `lastModified`, `library_name`, `safetensors`, `sha`, `siblings`, `tags`, `usedStorage`; tidak boleh digabung dengan `securityStatus`/`files_metadata` |
| `token` | bool / str | None | token; `False` untuk menonaktifkan autentikasi |

Return: `ModelInfo` dengan field `id`, `author`, `sha`, `created_at`, `last_modified`, `gated` (`False`, `"auto"`, `"manual"`), `card_data` (mis. `license`, `license_name`, `license_link`), `safetensors` (`SafeTensorsInfo(parameters: dict[str, int], total: int)`), `siblings`, `tags`, `library_name`, `used_storage`, dan lainnya. Jebakan: (1) `safetensors.total` adalah hitungan **logis** server (FP4 ×2, skala dibuang, buffer ikut, tensor skalar 0; §2.3); (2) `safetensors` bernilai `None` untuk format non-safetensors standar (Mistral Large 4 consolidated); (3) `created_at` = tanggal repo dibuat, bukan tanggal rilis; (4) repo gated tetap memberi metadata (Llama 3.1: total 8.030.261.248) walau berkas 401; (5) lisensi kustom muncul sebagai `license: other` + `license_name` (mis. `kimi-k3`, `minimax-community`), kadang tanpa nama (GLM-5.4, Mistral Large 4) sehingga berkas LICENSE harus dibaca.

**`huggingface_hub.hf_hub_download`** — huggingface_hub 2.8.0 · docstring terpasang
`hf_hub_download(repo_id: str, filename: str, *, subfolder: str | None = None, repo_type: str | None = None, revision: str | None = None, library_name: str | None = None, library_version: str | None = None, cache_dir: str | Path | None = None, local_dir: str | Path | None = None, user_agent: dict | str | None = None, force_download: bool = False, etag_timeout: float = 10, token: bool | str | None = None, local_files_only: bool = False, headers: dict[str, str] | None = None, endpoint: str | None = None, tqdm_class: type[tqdm] | None = None, dry_run: bool = False) -> str | DryRunFileInfo`

| Parameter | Tipe | Default | Arti |
|---|---|---|---|
| `repo_id`, `filename` | str | wajib | repo dan nama berkas (mis. `"config.json"`) |
| `subfolder` | str | None | folder di dalam repo |
| `repo_type` | str | None | `None`/`"model"`, `"dataset"`, `"space"`, `"kernel"` |
| `revision` | str | None | cabang, tag, atau hash commit |
| `cache_dir` / `local_dir` | str / Path | None | lokasi cache; `local_dir` mereplikasi struktur repo |
| `force_download` | bool | False | abaikan cache |
| `etag_timeout` | float | 10 | batas waktu mengambil ETag |
| `token` | bool / str | None | token akses |
| `local_files_only` | bool | False | hanya dari cache (offline) |
| `headers`, `endpoint`, `user_agent`, `library_name`, `library_version`, `tqdm_class` | — | None | header tambahan, endpoint Hub, identitas klien, bilah progres |
| `dry_run` | bool | False | jangan unduh; kembalikan `DryRunFileInfo` |

Return: path lokal (str) di cache `HF_HOME`, atau `DryRunFileInfo` (`commit_hash`, `file_size`, `filename`, `is_cached`, `local_path`, `will_download`). Jebakan: (1) repo gated → `GatedRepoError`/401; (2) unduhan bobot besar tanpa sengaja: selalu pakai `dry_run=True` dulu untuk berkas `.safetensors`; (3) jaringan Hub kadang memutus koneksi (`ConnectError [WinError 10054]` teramati 3 kali saat riset): bungkus dengan retry; (4) pin `revision` ke sha untuk aset `konfig-model` agar angka tidak berubah diam-diam (contoh: kartu Qwen4 menyebut MTP diperbarui 7 Des 2026).

**Tool yang ditautkan (bukan kartu fungsi):** Netron (github.com/lutzroeder/netron; mendukung Safetensors, FACTS-RISET M04) dan Model Explorer (`ai-edge-model-explorer` 0.2.0 terpasang di venv bersama) untuk melihat graf; galeri arsitektur Raschka sebagai pembanding diagram (sekunder).

## 5. Angka penting & praktik industri

### 5.1 Angka vendor vs isi berkas (semua dibaca 24 Des 2026)

| Checkpoint (repo dibuat) | Angka vendor (sumber) | `safetensors.total` API | Penjelasan selisih |
|---|---|---|---|
| GPT-2 small (2022-03-02; model 2019) | 117M (paper; README mengakui keliru) | 137.022.720 | 124.439.808 parameter + 12.582.912 buffer mask |
| Qwen3-0.6B (2025-04-27) | 0.6B (nama) | 751.632.384 | 596.049.920 unik + `lm_head` tersimpan 155.582.464 |
| Llama 3.1 8B (2024-07-14) | 8B | 8.030.261.248 | cocok persis |
| Mixtral 8x7B (2023-12-01) | 47B total / 13B aktif (abstrak paper Mixtral arXiv 2401.04088: "access to 47B parameters, but only uses 13B active parameters"; dicek verifikator 24 Des 2026) | 46.702.792.704 | aktif 12.748.853.248 tanpa embedding masukan |
| DeepSeek-V3 (2024-12-25) | 671B / 37B; "685B = 671B + 14B MTP" (README) | 684.489.845.504 | utama 671.026.419.200; MTP 13.463.426.304 (termasuk dua salinan tabel) |
| Kimi K2 Instruct (2025-07-11) | 1T / 32B (README resmi: "32 billion activated parameters and 1 trillion total parameters"; dicek verifikator 24 Des 2026) | 1.026.408.235.864 | rumus 1.026.408.232.448 + buffer `inv_freq` 3.416; aktif dihitung 31.687.095.808 |
| gpt-oss-20b (2025-08-04) | 21B / 3.6B aktif (README) | 20.914.757.184 | aktif 3.608.307.264; header fisik 11.956.805.184 |
| gpt-oss-120b (2025-08-04) | 117B / 5.1B aktif (README) | 116.829.156.672 | aktif 5.132.849.472 |
| Qwen3.5-397B-A17B (2026-02-16) | 397B / A17B (nama) | 403.397.928.944 | tidak didekomposisi (vision + MTP diduga; belum dicek) |
| Gemma 4 E2B (2026-03-02) | 2.3B effective, 5.1B dengan embedding (kartu) | 5.123.178.051 | header 5.123.178.979 (928 tensor skalar); PLE 2.348.810.240 |
| Gemma 4 31B (2026-03-11) | 30.7B (kartu) | 31.273.088.876 | termasuk vision encoder (belum didekomposisi) |
| DeepSeek-V4-Flash (2026-04-22) | 284B / 13B (README) | 290.944.616.402 | MTP 6.610.048.891; aktif 13.270.101.591 |
| DeepSeek-V4-Pro (2026-04-22) | 1.6T / 49B (README) | 1.598.839.674.782 | massa expert 1.572.763.336.704 (persis); sisanya tidak didekomposisi |
| Kimi K3 (2026-06-13) | 2.8T / 104B (kartu) | 2.779.931.837.184 | expert 4-bit 2.722.740.830.208 (persis); aktif ±104,2B (perkiraan) |
| MiniMax-M3 (2026-06-02) | ~428B / ~23B (kartu) | 427.040.140.160 | tidak didekomposisi |
| Mistral Large 4 (2026-09-30) | ~1T / 49B (52B dengan embedding dan keluaran) | tidak ada (`None`) | format consolidated |
| GLM-5.4 (2026-12-01) | (kartu tidak menulis angka) | 753.985.860.610 | tidak didekomposisi |
| Qwen4-35B-A3B (2026-12-03) | 35B / 3B + 20B n-gram + 2B MTP (kartu) | 56.823.261.843 | backbone 35.016.578.176; n-gram 20.501.487.651 dengan proyeksi; MTP 858.624.768; vision 446.571.248 |
| DeepSeek-V4.1-Flash-1214 (2026-12-12) | (kartu tidak menulis angka) | 763.205.315.794 | Engram 196.613.849.600; MTP/DSpark 14.225.362.530; vision 485.268.480 |

### 5.2 Lisensi per checkpoint (G6)

| Kelas | Checkpoint (lisensi API → nama berkas) | Syarat penting (dibaca dari LICENSE resmi) |
|---|---|---|
| Permisif | GPT-2 (`mit`); DeepSeek-V3-0324, V4-Flash, V4-Pro, V4.1-Flash-1214 (`mit`); Mistral 7B v0.3, Mixtral, OLMoE, SmolLM2, Qwen3, Qwen3.5-397B, Qwen3.8-27B, Qwen4-35B-A3B, gpt-oss, Gemma 4 (`apache-2.0`; Gemma 4 dengan `license_link` ke halaman lisensi Gemma 4 Google) | atribusi standar |
| Modified MIT | Kimi K2 (`other`/`modified-mit`) | MIT + kewajiban tambahan (teks lengkap tidak dikutip) |
| Kustom berambang | Kimi K3 (`kimi-k3`) | MaaS > US$20 juta per 12 bulan: perjanjian terpisah; produk > 100 juta MAU atau > US$20 juta per bulan: tampilkan "Kimi K3"; pemakaian internal dikecualikan |
| | GLM-5.4 (`other`, tanpa nama) | MaaS dengan pendapatan > US$1 miliar per 12 bulan wajib lolos security review Z.AI |
| | Qwen3.8-2.4T-A95B (`qwen3.8-max`) | MaaS/AI Work Assistant > US$50 juta per 12 bulan: lisensi terpisah; produk > 100 juta MAU atau > US$20 juta per bulan: tampilkan nama model |
| | Mistral Large 4 (`other`, tanpa nama) | "Mistral Ecosystem Open-Weight License", MIT termodifikasi: setiap bisnis MaaS wajib lisensi komersial terpisah |
| | MiniMax-M3 (`minimax-community`) | dasar non-komersial; komersial wajib "Built with MiniMax M3" + pemberitahuan, otorisasi bila > US$20 juta per tahun; larangan tujuan militer |
| | Step-5-Preview (`other`) | StepFun Model License 1.0: atribusi; kewajiban tambahan di atas 100 juta pengguna aktif atau US$20 juta per bulan; produsen perangkat keras butuh lisensi terpisah |
| | Nemotron-Labs-Cascade-3 (`openmdw-1.1`) | teks lisensi tidak dibaca (§15) |
| Kustom (lama) | DeepSeek-V3 2024-12 (field kosong; `LICENSE-MODEL` + `LICENSE-CODE`) | DeepSeek License Agreement v1.0 (23 Okt 2023) untuk bobot, MIT untuk kode |
| Komunitas, gated | Llama 3.1 8B (`llama3.1`, `gated: manual`) | perlu persetujuan; berkas 401 tanpa token |

Pola industri (aturan praktis dari tabel ini, bukan klaim vendor): model kecil–menengah dan seluruh lini DeepSeek berlisensi permisif; flagship triliunan parameter dari lab lain cenderung memakai lisensi kustom berambang MaaS. Lisensi bukan nasihat hukum; kursus hanya mengutip teks.

### 5.3 Format rilis dan ukuran memori (aturan praktis berlabel)

| Format | Byte per parameter | Contoh nyata |
|---|---|---|
| F32 | 4 | GPT-2 resmi (`model.safetensors` 137.022.720 × 4 byte) |
| BF16 | 2 | Qwen4-35B-A3B, Gemma 4, Qwen3.5 |
| FP8 E4M3 blok 128×128 + skala F32/E8M0 | 1 + 4/16.384 (atau 1/16.384) | DeepSeek-V3, Step-5, GLM-5.4, bagian non-expert V4 |
| FP8 blok 32×32 + skala E8M0 | 1 + 1/1.024 | DeepSeek-V4.1-Flash-1214 |
| MXFP4 / FP4 blok 32 + skala 1 byte | 0,5 + 1/32 = 0,53125 (4,25 bit) | expert gpt-oss, expert DeepSeek-V4, Kimi K3 |

Cek dengan angka nyata [dijalankan]: gpt-oss-20b ≈ 19.110.297.600 × 0,53125 + 1.804.459.584 × 2 = 10,15 GB + 3,61 GB = 13,76 GB, sejalan dengan README "run within 16GB of memory". DeepSeek-V4-Flash: jumlah byte fisik dari header = 159.609.485.896 byte, hampir sama dengan `usedStorage` repo 159.641.337.663 byte. Jebakan: `usedStorage` menghitung semua berkas dan revisi repo; OLMoE-1B-7B-0924 punya `usedStorage` 3.445.840.965.128 byte (±3,4 TB) untuk model 6,9B parameter, jadi jangan dipakai sebagai ukuran bobot.

### 5.4 Praktik industri saat membedah model (aturan praktis)

- Simpan `sha` commit bersama angka (Qwen4: `c93e56b`; DeepSeek-V4-Flash: `60d8d70`; lengkap di sidecar). Kartu dan bobot bisa diperbarui sesudah rilis (Qwen4 MTP 7 Des 2026).
- Cocokkan tiga sumber: config (rumus), header (fisik), API (logis). Bila dua sumber cocok dan satu tidak, selisihnya adalah pelajaran.
- Untuk model 2026, rumus "gaya Llama" hanya cocok untuk model dense klasik; hibrida (Gated DeltaNet, CSA/HCA, mHC, n-gram) harus didekomposisi dari header atau dari kode resmi.
- Tulis konvensi aktif: "tanpa embedding masukan", "tanpa MTP", "tanpa vision encoder".

## 6. Perkembangan terbaru 2025–2026

Tanggal = `createdAt` repo HF (tanggal repo dibuat, bukan selalu tanggal pengumuman) kecuali disebut lain; semua dibuka 24 Des 2026.

| Tanggal | Peristiwa | Sumber primer | Mengapa penting untuk modul ini |
|---|---|---|---|
| 2025-04-27 | Qwen3 (0.6B, 30B-A3B, …), Apache-2.0; `q_norm`/`k_norm` | config + API | contoh jebakan norm tambahan dan `lm_head` tersimpan ganda |
| 2025-07-11 | Kimi K2 Instruct, Modified MIT; 384 expert, MLA | config + header | jebakan buffer `inv_freq` (3.416) |
| 2025-08-04 | gpt-oss-20b/120b, Apache-2.0, MXFP4 untuk expert | README + header | satu-satunya arsitektur OpenAI yang terbuka; header fisik ≠ API |
| 2026-01-12 | Engram (arXiv 2601.07372; v2 2026-07-12) | abstrak + HTML paper | definisi n-gram embedding modern, hukum skala bentuk U |
| 2026-01-26 | transformers v5 (FACTS) | — | `rope_parameters`, `AutoConfig` menulis ulang field |
| 2026-02-16 | Qwen3.5-397B-A17B, Apache-2.0; 45 linear + 15 full attention | config | pola 3:1 masuk flagship |
| 2026-03-02 / 03-11 | Gemma 4 E2B, 26B-A4B, 31B, Apache-2.0 (sebelumnya Gemma berlisensi sendiri) | kartu + config | PLE ("E" = effective), MoE, 5 sliding : 1 full |
| 2026-04-22 | DeepSeek-V4-Pro dan V4-Flash, MIT; FP4 + FP8 | README + config + header | CSA/HCA, mHC, layer hash `tid2eid`, MTP; "284B" vs 290,9B |
| 2026-06-02 | MiniMax-M3, MiniMax Community License; 7 modul MTP | config + kartu | MSA pada 57 dari 60 layer |
| 2026-06-13 | Kimi K3, Kimi K3 License; 2,8T / 104B; MXFP4 QAT | kartu + config + API | LatentMoE 3.584; massa expert cocok persis dengan U8 API |
| 2026-09-30 | Mistral Large 4, Mistral Ecosystem Open-Weight License; draft head DSpark | kartu + LICENSE | bukti eksplisit draft head di checkpoint; API tanpa total |
| 2026-12-01 | GLM-5.4, GLM-5.4 License; `model_type` `glm_loop` | config + LICENSE | field loop (semantik belum terverifikasi); belum dikenal transformers 5.27.1 |
| 2026-12-03 | Qwen4-35B-A3B, Apache-2.0; n-gram 20B, MTP, gated residual; pembaruan MTP 2026-12-07 | kartu + config + kode transformers | implementasi Engram terbaca; sepertiga bobot adalah tabel n-gram |
| 2026-12-12 | DeepSeek-V4.1-Flash-1214, MIT; Engram di layer 1 dan 14, field `dspark_*` | config + header | Engram FP8 196,6B; tidak ada angka parameter di kartu |
| 2026-12-18 | Nemotron-Labs-Cascade-3-30B-A3B, OpenMDW-1.1 | config | "30B-A3B" yang berarsitektur hibrida Mamba |

Catatan versi alat: transformers 5.27.1 sudah mengenal `qwen4_moe`, `deepseek_v4`, `mistral_large4`, `gemma4`, `minimax_m3_vl`, `nemotron_h`, `muse_spark`, tetapi tidak `kimi_k3` (butuh kode kustom) dan `glm_loop`.

## 7. Spesifikasi lab interaktif

Data bersama semua lab: sidecar `research/data/R20-bedah-model-terbuka.json` (±195 KB) → aset `konfig-model` (FOUNDATION-SPEC §5; dikemas orchestrator sebelum gelombang 3, dipakai juga M17, M18, M19, M34). Kunci: `paket_konfigurasi.model[]` (21 checkpoint: `config` resmi utuh, URL, tanggal unduh, `sha`, lisensi, gated, total dan dtype API, `pola_layer`, `hitung`), `porsi_embedding`, `lisensi`, `banding_model`, `tebak_model`, `penampil_3d_vektor_uji`, `vektor_uji`. Bila ukuran aset perlu dipangkas di bawah 1,5 MB, field `config` boleh dibuang dari model yang tidak dipakai lab, tetapi `pola_layer` dan `hitung` dipertahankan. Semua lab menampilkan kotak "sumber dan tanggal: huggingface.co, 24 Des 2026, sha …".

### 7.1 `lab-penampil-config-3d` — Dari config.json ke Menara 3D (3D, aset nyata, kalkulator)

**Tujuan.** Pembaca memilih preset atau menempel `config.json`; lab membangun menara layer 3D dan tabel parameter per komponen. *Yang harus disadari:* seluruh arsitektur bisa direkonstruksi dari satu berkas teks pendek, dan model 2026 tidak lagi "satu blok diulang L kali" melainkan pola campuran.

**Data.** 21 preset dari `paket_konfigurasi` (default: `gpt2-small`; urutan dropdown menurut tahun). Mode tempel: JSON bebas.

**Algoritma (pseudo-code).**
```text
t = cfg.text_config ?? cfg
L = t.num_hidden_layers ?? t.n_layer
mixer[i] untuk i < L, urutan deteksi pertama yang ada:
  1. t.layer_types[i]: sliding_attention->local, full_attention->full, linear_attention->linear, indexed_attention->sparse
     (catatan: berkas Qwen4 menulis full_attention untuk layer sparse; bila t.indexer_budget atau index_topk ada, petakan full->sparse)
  2. t.compress_ratios[i]: 0->local, 4->sparse (CSA), 128->compressed (HCA)      // entri ke-L dst = MTP
  3. t.linear_attn_config: (i+1) di full_attn_layers -> full (MLA), di kda_layers -> linear   // indeks mulai 1
  4. t.hybrid_override_pattern[i]: M->linear, *->full, E/- -> (layer FFN saja)
  5. t.sparse_attention_config.sparse_attention_freq[i]: 1->sparse, 0->full
  6. bila t.kv_lora_rank ada -> mla; selain itu -> full
ffn[i]: moe bila jumlah expert > 0 dan i >= first_k_dense_replace (atau mlp_layer_types[i]=="sparse", moe_layer_freq[i]==1); selain itu dense;
        i < num_hash_layers -> moe-hash
param: keluarga dikenal (gpt2, llama/mistral/qwen3/smollm, mixtral/qwen3_moe/olmoe, gpt_oss, deepseek_v3/kimi_k2) -> rumus §2.2/§2.5;
       model lain -> komponen prakomputasi dari sidecar (label "dari header, prakomputasi")
tambahan: blok n-gram di samping layer ple_layer_ids/engram_layer_ids; blok MTP di atas menara bila num_nextn_predict_layers/mtp_num_hidden_layers > 0
```

**Kontrol.** Dropdown preset (21); textarea "tempel config.json" + tombol Bangun; toggle volume ∝ parameter (skala log, default aktif) vs tinggi seragam; toggle tampilkan n-gram/MTP/vision; slider "renggang" 0–1 (default 0,3); klik layer → panel shape dan parameter komponen.

**Visual.** `V3.tower(layers, {volume})`: tiap layer dua lempeng (mixer bawah, FFN atas). Warna mixer: full biru, local biru muda, linear hijau, sparse oranye, compressed ungu, MLA biru tua bergaris; FFN: dense abu, MoE merah, moe-hash merah bergaris. Tabel n-gram = balok besar di samping menara pada tinggi layer penyuntikan, volumenya proporsional (Qwen4: 36% dari total). Legenda menyebut sumber tiap warna (nama field).

**Vektor uji** (dihitung Python, sidecar `penampil_3d_vektor_uji`):

| Preset | L | Mixer | FFN | Total |
|---|---|---|---|---|
| `gpt2-small` | 12 | full 12 | dense 12 | 124.439.808 (+ buffer 12.582.912) |
| `smollm2-135m` | 30 | full 30 | dense 30 | 134.515.008 |
| `gpt-oss-20b` | 24 | local 12, full 12 (berselang, mulai local) | moe 24 | 20.914.757.184 |
| `qwen4-35b-a3b` | 40 | linear 30, sparse 10 (indeks 3, 7, …, 39) | moe 40; n-gram di layer 2 | 56.823.261.843 (API) |
| `deepseek-v4-flash` | 43 | local 2 (layer 0–1), sparse 21, compressed 20 | moe-hash 3, moe 40 | 290.944.616.402 (API) |
| `kimi-k3` | 93 | linear 69, full 24 | dense 1, moe 92 | 2.779.931.837.184 (API) |

**Kasus tepi.** `head_dim` tidak ada → d/H; `n_inner: null` → 4d; `text_config` bersarang; `compress_ratios` 44 entri untuk 43 layer (entri terakhir = MTP); indeks Kimi K3 mulai dari 1; field tidak dikenal → daftar "field belum dipetakan" (jangan ditebak); JSON tidak sah → pesan galat dengan posisi karakter; config Mistral Large 4/GLM-5.4 tanpa rumus → tampilkan menara tanpa angka parameter dan label "rumus tidak tersedia".

### 7.2 `lab-hitung-persis` — Harus Cocok Sampai Satuan (2D, kalkulator, aset nyata)

**Tujuan.** Pembaca menyusun hitungan per komponen; lab menampilkan selisih terhadap angka resmi sampai nol. *Yang harus disadari:* selisih kecil selalu punya penjelasan, dan mencarinya mengajarkan arsitektur lebih baik daripada membaca ringkasan.

**Data.** Preset (urut naik kesulitan): GPT-2 small, Qwen3-0.6B, gpt-oss-20b, DeepSeek-V3, Kimi K2, Gemma 4 E2B (tantangan), OLMoE-1B-7B (mode latihan `s-latihan-bedah`). Target ganda: "API (logis)" dan, untuk gpt-oss, "header (fisik)".

**Algoritma.**
```text
komponen = daftar {nama, rumus simbolik, nilai} dari §2.2/§2.5 (sidecar vektor_uji.hitung_persis + paket_konfigurasi[*].hitung)
jebakan  = daftar {nama, nilai, petunjuk}   // tersembunyi sampai pembaca menekan "cari selisih"
jumlah   = Σ komponen yang dicentang + Σ jebakan yang dibuka
selisih  = target - jumlah ; tampilkan juga selisih / target dalam persen
bila selisih == 0 -> konfeti kecil + ringkasan "x komponen, y jebakan"
petunjuk bertingkat: (1) besar selisih; (2) faktor prima/kelipatan (mis. 12.582.912 = 12 x 1024^2; 3.416 = 61 x 56); (3) nama tensor
```

**Kontrol.** Dropdown model; centang komponen; input angka bebas untuk baris "komponen saya"; tombol "cari selisih" (buka petunjuk bertingkat); toggle target API/header.

**Visual.** Batang horizontal bertumpuk menuju garis target; batang selisih merah mengecil; tabel rumus di sampingnya (KaTeX inline).

**Vektor uji** (sidecar `vektor_uji.hitung_persis`):
1. GPT-2: komponen 124.439.808 → selisih 12.582.912 → buka "buffer `attn.bias`" → 0.
2. Qwen3-0.6B: rumus Llama tanpa QK-norm = 596.042.752 (kurang 28 × 256 = 7.168); + `q_norm`/`k_norm` → 596.049.920; selisih 155.582.464 = V·d → buka "`lm_head` tersimpan" → 751.632.384.
3. gpt-oss-20b: rumus tanpa bias dan sink = 20.907.927.360 → selisih 6.829.824 → buka "bias tersembunyi" (attention 24 × 8.000 = 192.000; router 768; expert 24 × 32 × (5.760 + 2.880) = 6.635.520) dan "attention sink" (1.536) → 20.914.757.184 (jumlah tensor `*bias` + `sinks` di header = 6.829.824, dicek). Mode fisik: target header 11.956.805.184; jumlah logis expert 19.110.297.600 harus diubah ke blok 9.555.148.800 + skala 597.196.800.
4. DeepSeek-V3: model utama 671.026.419.200 + MTP unik 11.610.068.224 = 682.636.487.424; selisih 1.853.358.080 = 2 × 926.679.040 → "salinan embed & head di MTP" → 684.489.845.504.
5. Kimi K2: 1.026.408.232.448 → selisih 3.416 → "buffer `inv_freq` 61 × 56" → 1.026.408.235.864.
6. Gemma 4 E2B: header 5.123.178.979 vs API 5.123.178.051 → selisih −928 → "928 tensor skalar dihitung 0 oleh API".

**Kasus tepi.** Input negatif atau desimal ditolak; angka besar memakai `BigInt` atau `Number` (aman sampai 2^53 ≈ 9,007·10^15; semua target < 3·10^12, jadi `Number` cukup); pemisah ribuan titik di tampilan.

### 7.3 `lab-banding-model` — Apa Bedanya Dua Model Ini? (2D, aset nyata)

**Tujuan.** Dua konfigurasi berdampingan; hanya field yang berbeda disorot, dikelompokkan (mixer urutan, posisi, FFN atau MoE, tokenizer, konteks, lain). *Yang harus disadari:* "ukuran sama" tidak berarti arsitektur sama, dan perbedaan total sering datang dari satu field.

**Data.** Dua preset bebas dari `paket_konfigurasi`; peta grup di `banding_model.grup_field`.

**Algoritma.**
```text
flat(cfg): ratakan objek bersarang dengan awalan (text_config.hidden_size, rope_scaling.factor, ...);
           daftar panjang diringkas RLE (mis. "linear_attention x3, full_attention" x10)
untuk setiap kunci di gabungan(A, B): status = sama | beda | hanya-A | hanya-B
grup(kunci) = grup pertama di grup_field yang memuat kunci (atau akhiran kunci); selain itu "lain"
tampilkan hanya beda/hanya-* ; hitung juga Δ total parameter dan Δ aktif bila keduanya punya angka
```

**Kontrol.** Dua dropdown; toggle "tampilkan field yang sama"; toggle "abaikan field administratif" (`transformers_version`, `_name_or_path`, `torch_dtype`, `unsloth_fixed`).

**Visual.** Dua kolom berwarna per grup; baris beda diberi latar kuning; kartu ringkas di atas: "blok sama, beda di tokenizer dan posisi".

**Vektor uji.**
1. `llama-3.1-8b` vs `mistral-7b-v0.3`: sama = `hidden_size` 4.096, `num_hidden_layers` 32, `num_attention_heads` 32, `num_key_value_heads` 8, `intermediate_size` 14.336, `hidden_act` silu, `rms_norm_eps` 1e-5, `tie_word_embeddings` false; beda (administratif disembunyikan) = `vocab_size` 128.256 vs 32.768, `rope_theta` 500.000 vs 1.000.000, `rope_scaling` llama3 (factor 8, asal 8.192) vs tidak ada, `max_position_embeddings` 131.072 vs 32.768, `bos/eos_token_id` 128000/128001 vs 1/2, `architectures` (`LlamaForCausalLM` vs `MistralForCausalLM`), `model_type` (`llama` vs `mistral`), `head_dim`, `attention_bias`, `mlp_bias`, `pretraining_tp` (1) hanya di Llama, `sliding_window` null hanya di Mistral; mirror menambah `unsloth_fixed: true` dan `pad_token_id` 128004 (ajarkan sebagai tanda mirror). Daftar ini dicek ulang verifikator dengan diff penuh kedua config di sidecar: selain itu hanya `_name_or_path` dan `transformers_version` (administratif) yang berbeda. Δ total = 782.237.696 = (128.256 − 32.768) × 4.096 × 2.
2. `qwen3-30b-a3b` vs Nemotron-Labs-Cascade-3-30B-A3B (config di sidecar `banding_model`): mixer 48 attention penuh (GQA 32/4) vs 23 M + 6 `*` + 23 E dari pola 52 huruf; expert 128 top-8 tanpa shared vs 128 top-6 + 1 shared; aktivasi silu vs relu2; konteks 40.960 vs 1.048.576; vocab 151.936 vs 131.072.
3. `gemma-4-31b-it` vs `gemma-4-e2b-it`: sama keluarga, beda pola (5:1 vs 4:1 sliding:full), E2B punya `hidden_size_per_layer_input` 256 dan `num_kv_shared_layers` 20.

**Kasus tepi.** Model sama di kedua sisi → "tidak ada beda"; field array beda panjang; satu sisi multimodal (`text_config`) dan sisi lain tidak → bandingkan `text_config.*` dengan akar.

### 7.4 `lab-porsi-embedding` — Porsi Embedding (2D, aset nyata)

**Tujuan.** Batang porsi embedding, mixer, FFN atau MoE, dan komponen lain untuk beberapa model, termasuk model yang sepertiga bobot tersimpannya adalah tabel n-gram. *Yang harus disadari:* embedding mengecil relatif pada model besar, lalu kembali besar pada 2026 dalam bentuk tabel per layer dan tabel n-gram.

**Data** (persen dari total basis, sidecar `porsi_embedding` + dekomposisi §3):

| Model | Embedding + head | n-gram / PLE | Mixer | FFN / MoE (+ router) | Lain |
|---|---|---|---|---|---|
| GPT-2 small (unik) | 31,65 (termasuk `wpe` 0,63) | — | 22,78 | 45,54 | norm 0,03 |
| SmolLM2-135M | 21,05 | — | 19,73 | 59,20 | 0,03 |
| Llama 3.1 8B | 13,08 | — | 16,71 | 70,20 | 0,00 |
| gpt-oss-20b | 5,54 | — | 3,05 | 91,41 | 0,00 |
| Gemma 4 E2B | 7,86 | 45,85 (PLE) | (layer decoder 37,01 gabungan) | — | audio 5,95; vision 3,27 |
| DeepSeek-V4-Flash | 0,36 | — | 1,75 | 95,60 | MTP 2,27; mHC+norm+buffer 0,01 |
| DeepSeek-V4.1-Flash-1214 | 0,17 | 25,76 (+ proyeksi 0,04) | 0,67 | 71,42 | MTP/DSpark 1,86; vision 0,06 |
| Qwen4-35B-A3B | 1,79 | 36,04 (+ proyeksi 0,04) | 2,28 | 56,95 | residual 0,60; MTP 1,51; vision 0,79 |

**Algoritma.** Persen = nilai komponen / total basis × 100 (basis: parameter unik untuk GPT-2/Qwen3-0.6B, API untuk lainnya); tampilkan juga angka absolut saat hover.

**Kontrol.** Pilih model (centang, default 6 model: GPT-2, SmolLM2, Llama 3.1 8B, gpt-oss-20b, DeepSeek-V4-Flash, Qwen4); toggle "hitung `lm_head` terpisah"; toggle skala persen vs absolut log.

**Visual.** Batang horizontal 100% bertumpuk; warna embedding biru, n-gram/PLE ungu tebal (menonjol), mixer oranye, FFN/MoE merah, lain abu.

**Vektor uji.** GPT-2 wte 38.597.376 / 124.439.808 = 31,02%; Llama 3.1 8B 1.050.673.152 / 8.030.261.248 = 13,08%; gpt-oss-20b 1.158.266.880 / 20.914.757.184 = 5,54%; Qwen4 n-gram 20.480.458.752 / 56.823.261.843 = 36,04%; V4.1 Engram 196.613.849.600 / 763.205.315.794 = 25,76%; Gemma 4 E2B PLE 2.348.810.240 / 5.123.178.051 = 45,85%.

**Kasus tepi.** Model tied: embedding dihitung sekali; total yang memuat duplikat (Qwen3-0.6B tersimpan) diberi catatan; persen dibulatkan dua desimal sehingga jumlah bisa 99,99–100,01.

### 7.5 `lab-tebak-model` — Tebak Model dari Konfigurasinya (2D, aset nyata)

**Tujuan.** Kuis: potongan konfigurasi tanpa nama; pembaca menebak keluarga dan generasinya, lalu melihat petunjuk yang membedakannya. *Yang harus disadari:* setiap generasi meninggalkan "sidik jari" field.

**Data.** 12 soal di sidecar `tebak_model.soal` (potongan 4–5 field resmi + jawaban + petunjuk).

**Algoritma.** Acak urutan soal (seed tetap per sesi); 4 opsi: jawaban + 3 pengecoh dari soal lain, diutamakan generasi berdekatan; setelah menjawab, sorot field pembeda dan tampilkan baris "sidik jari"; skor akhir + daftar field yang paling sering keliru.

**Kontrol.** Tombol mulai, opsi A–D, tombol "petunjuk" (mengurangi poin), tombol lanjut.

**Visual.** Kartu JSON dengan pewarnaan sintaks; setelah menjawab, field pembeda bercahaya dan mini-menara (dari lab 7.1) muncul di samping.

**Vektor uji** (potongan → jawaban):
1. `{"n_embd": 768, "n_layer": 12, "n_positions": 1024, "activation_function": "gelu_new"}` → GPT-2 small (2019).
2. `{"num_attention_heads": 32, "num_key_value_heads": 8, "rope_theta": 500000.0, "vocab_size": 128256}` → Llama 3.1 8B.
3. `{"num_local_experts": 8, "num_experts_per_tok": 2, "vocab_size": 32000}` → Mixtral 8x7B.
4. `{"kv_lora_rank": 512, "n_routed_experts": 256, "first_k_dense_replace": 3, "num_nextn_predict_layers": 1}` → DeepSeek-V3.
5. `{"sliding_window": 128, "num_local_experts": 32, "swiglu_limit": 7.0, "vocab_size": 201088}` → gpt-oss-20b.
6. `{"ngram_size": 3, "ngram_vocab_size_base": 10000000, "hc_count": 4, "full_attention_interval": 4}` → Qwen4-35B-A3B.
Sisanya (Gemma 4 E2B, DeepSeek-V4, Kimi K3, GLM-5.4, DeepSeek-V4.1-Flash-1214, SmolLM2-135M) di sidecar.

**Kasus tepi.** Pengecoh tidak boleh sama dengan jawaban; soal GLM-5.4 harus menyebut "semantik loop belum terverifikasi" di petunjuk.

## 8. Spesifikasi gambar, diagram & storyboard video

Semua gambar digambar ulang sebagai SVG sendiri. Tidak ada gambar paper yang disalin; bila struktur mengikuti paper, sitasi "diadaptasi dari …".

**G1 — Peta field `config.json` ke bagian arsitektur.** Kiri: potongan `config.json` SmolLM2-135M (field nyata: `vocab_size` 49152, `hidden_size` 576, `num_hidden_layers` 30, `num_attention_heads` 9, `num_key_value_heads` 3, `head_dim` 64, `intermediate_size` 1536, `rms_norm_eps` 1e-05, `rope_theta` 100000, `max_position_embeddings` 8192, `tie_word_embeddings` true). Kanan: diagram blok (embedding → [RMSNorm → attention GQA → +] → [RMSNorm → SwiGLU → +] × 30 → RMSNorm → lm_head). Garis penghubung berwarna dari tiap field ke bagian yang ia tentukan (mis. `num_key_value_heads` → lebar K/V; `tie_word_embeddings` → panah lm_head ke embedding). Inset kecil kanan bawah: tiga field "khas 2026" (`layer_types`, `compress_ratios`, `ngram_size`) dengan panah ke legenda menara. Label bawah: "field yang tidak ada di config: fungsi aktivasi gerbang, letak norm, inisialisasi — ada di kode".

**G2 — Alur hitung parameter dan titik rawan selisih.** Diagram alir kiri ke kanan: `config.json` → rumus per komponen → jumlah → bandingkan dengan (a) header safetensors (fisik) dan (b) API Hub (logis). Di setiap panah ditempel ikon segitiga peringatan dengan label jebakan: buffer (GPT-2 +12.582.912; Kimi K2 +3.416; DeepSeek-V4 `tid2eid` +2.327.040), simpanan ganda (Qwen3-0.6B +155.582.464; MTP DeepSeek-V3 +1.853.358.080), parameter tambahan (QK-norm, bias, sink), FP4 dikemas (×2), skala dibuang, tensor skalar (−928), modul ekstra (MTP, vision, n-gram). Kotak akhir hijau "selisih = 0". Angka contoh: GPT-2 124.439.808 → 137.022.720.

**G3 — Enam model berdampingan dalam skala yang sama.** Enam menara (GPT-2 small, SmolLM2-135M, gpt-oss-20b, Qwen4-35B-A3B, DeepSeek-V4-Flash, Kimi K3) dengan tinggi = jumlah layer (12, 30, 24, 40, 43, 93) pada skala sama, lebar = d (768, 576, 2.880, 2.048, 4.096, 7.168), warna lempeng sesuai jenis mixer/FFN (palet lab 7.1). Di bawah tiap menara: total tersimpan (124,4 juta; 134,5 juta; 20,91 miliar; 56,82 miliar; 290,94 miliar; 2.779,93 miliar), aktif, lisensi, tahun. Lingkaran kecil di samping tiap menara berluas sebanding log10(total) sebagai skala volume; catatan "skala volume logaritmik". Data: tabel §3.5.

**G4 — N-gram embedding sebagai jalur lookup di samping jalur token.** Diadaptasi dari paper Engram (arXiv 2601.07372, Figure 1) dan kode `modeling_qwen4_moe.py`. Baris token "… t−2, t−1, t" di bawah. Jalur kiri (biasa): embedding token → layer 0 → layer 1 → … Jalur kanan (lookup): token t−1, t (bigram) dan t−2, t−1, t (trigram) → kotak "hash ×–XOR (pengali ganjil 64-bit)" → 16 tabel prima (≈10.000.019 baris × 128) → gabung 2.048 dimensi → gerbang σ(⟨RMSNorm(h), RMSNorm(W_K e)⟩/√d) yang menerima h dari stream → konvolusi kausal (kernel 4, dilasi 3) → "+" ke stream di layer 2 (Qwen4). Anotasi: "20.480.458.752 parameter, 36% dari model; per token hanya 2.048 angka dibaca"; "DeepSeek-V4.1: layer 1 dan 14, orde 2–4, FP8, 196,6 miliar parameter". Kotak catatan: "MoE = conditional computation; Engram = conditional memory".

**G5 — Multi-token prediction dan draft head.** Dua panel. Panel A (training, diadaptasi dari Gloeckle dkk. 2024 dan DeepSeek-V3 §2.2): batang bersama → kepala token t+1; modul MTP berurutan (proyeksi gabungan [h; emb(t+1)] → 1 blok → kepala bersama) → t+2; label "loss utama + λ · loss MTP". Panel B (inferensi): draft head mengusulkan 3 token (blok DSpark Mistral Large 4: "3 dense MLA draft layers … block of 3 tokens") → model utama memverifikasi dalam satu forward → token diterima hijau, ditolak merah, lanjut dari token koreksi. Angka di panel: "sampai 1,9× throughput (kartu Mistral Large 4)", "harapan token per langkah (1−α^{k+1})/(1−α): α 0,8, k 3 → 2,95 (ilustrasi)". Catatan kaki: rinci di M26 dan M39.

**G6 — Peta lisensi model terbuka.** Sumbu horizontal: tanggal repo (2019 → Des 2026); sumbu vertikal: kelas lisensi (permisif MIT/Apache; modified MIT; kustom berambang; komunitas/gated; kustom lama). Titik = checkpoint dari tabel §5.2 (GPT-2, Mixtral, Mistral 7B, Llama 3.1 8B, DeepSeek-V3, DeepSeek-V3-0324, Qwen3, Kimi K2, gpt-oss, Qwen3.5, Gemma 4, DeepSeek-V4, MiniMax-M3, Kimi K3, Qwen3.8-2.4T, Step-5, Mistral Large 4, GLM-5.4, Qwen4, DeepSeek-V4.1, Nemotron Cascade-3). Ukuran titik ∝ log total parameter. Panah dari DeepSeek-V3 (kustom) ke V3-0324 (MIT) dengan label "lisensi per checkpoint". Kotak samping: ringkasan ambang (Kimi K3 US$20 juta/12 bulan MaaS; GLM-5.4 US$1 miliar; Qwen3.8-Max US$50 juta; Mistral Large 4: semua MaaS). Penanda "gated" untuk Llama 3.1.

**Storyboard video.** Spesifikasi modul tidak memuat kandidat video buatan sendiri (`videos: []`), jadi tidak ada storyboard yang wajib. Usulan opsional bila orchestrator menambahkannya (±70 detik, 5 adegan): (1) 0–10 dtk: berkas `config.json` SmolLM2 muncul, teks "Berkas 800 byte ini = seluruh denah model"; (2) 10–25 dtk: field menyala satu per satu dan menara 30 layer terbangun (data §7.1); (3) 25–40 dtk: penghitung naik ke 134.515.008, badge "cocok dengan Hub"; (4) 40–55 dtk: preset ganti ke GPT-2, penghitung berhenti di 124.439.808, selisih 12.582.912 berkedip lalu label "buffer mask"; (5) 55–70 dtk: menara Qwen4 dengan balok n-gram besar di layer 2, teks "36% model ini adalah tabel n-gram".

## 9. Kesalahan umum, miskonsepsi & tips debugging

| Gejala | Penyebab | Perbaikan |
|---|---|---|
| Hitunganmu GPT-2 kurang 12.582.912 dari metadata | buffer mask `attn.bias` ikut tersimpan | hitung buffer terpisah; bukan parameter |
| Hitungan Qwen3-0.6B kurang 155.582.464 | `lm_head` tersimpan walau tied | cek daftar tensor, bukan hanya `tie_word_embeddings` |
| Kurang kelipatan 2·hd per layer | `q_norm`/`k_norm` (Qwen3) | tambahkan 2\(d_h\)·L |
| Kurang ±6,8 juta pada gpt-oss-20b | lupa bias q/k/v/o, router, expert, dan sink | §7.2 vektor 3 |
| Header gpt-oss/DeepSeek-V4 hampir setengah angka API | FP4 dikemas dua per byte; skala dihitung terpisah | hitung logis: ×2 untuk U8/I8 bobot, buang tensor skala |
| Selisih kecil aneh (ribuan) | buffer `inv_freq`, konstanta hash | cari tensor non-`weight` (`inv_freq`, `tid2eid`, `*_offsets`) |
| API lebih kecil dari header beberapa ratus | tensor skalar dihitung 0 oleh API (Gemma 4 E2B) | hitung tensor shape `[]` |
| Angka vendor lebih kecil dari API miliaran | modul MTP, vision encoder, tabel n-gram | pisahkan per awalan nama tensor (`mtp.`, `visual`, `ngram`) |
| `OSError … gated repo` | repo gated | baca config dari mirror untuk struktur saja; lisensi dan total dari repo resmi via `model_info` |
| `ValueError … custom code` | model butuh kode kustom (Kimi K3) | jangan aktifkan `trust_remote_code`; baca JSON mentah |
| `ValueError … model type glm_loop` | transformers belum mengenal arsitektur | baca JSON mentah; catat versi |
| Nilai config di objek berbeda dari berkas | kelas config menulis ulang atau menambah default | simpan berkas mentah dan objek; laporkan keduanya |
| `ConnectError [WinError 10054]` | koneksi Hub diputus | retry dengan jeda 2 detik; tetap tanpa unduhan bobot |
| Hash n-gram di JavaScript tidak cocok dengan Python | perkalian int64 meluap; `Number` JS hanya 53 bit | pakai `BigInt` dan `BigInt.asIntN(64, …)`; operasi `%` pada nilai negatif mengikuti `torch.remainder` (hasil bertanda pembagi) |
| Persen porsi tidak berjumlah 100 | pembulatan dan basis total berbeda | sebut basisnya; tampilkan dua desimal |

**Miskonsepsi tambahan.** (1) "`safetensors.total` = jumlah parameter": bukan; ia hitungan logis server dengan aturan sendiri. (2) "Model card selalu benar": kartu Qwen4 menulis "2B MTP" sedangkan tensor MTP 0,86B; tanyakan konvensinya. (3) "Mirror sama dengan resmi": mirror Llama 3.1 menambah `unsloth_fixed` dan `pad_token_id`. (4) "Field yang tidak dikenal boleh ditebak dari namanya": `compress_ratios` bernilai {0, 1, 2} di V4.1 tidak sama artinya dengan {0, 4, 128} di V4; tulis "belum terverifikasi".

**Tips debugging.** Urutkan tensor menurut jumlah elemen dan kelompokkan nama dengan mengganti angka layer menjadi `N` (skrip `patterns.py`); faktorkan selisih (12.582.912 = 12 × 1.024²; 3.416 = 61 × 56; 2.327.040 = 3 × 129.280 × 6); cocokkan per dtype dulu, baru total.

## 10. Bank soal kuis

1. Berapa parameter satu blok GPT-2 small (d = 768, FFN 4d, semua linear dan LayerNorm berbias)?
   Opsi: (A) 7.077.888 (B) 7.087.872 (C) 5.898.240 (D) 9.437.184. **Jawaban: 1 (B).** Attention 4d² + 4d = 2.362.368, FFN 8d² + 5d = 4.722.432, dua LayerNorm 4d = 3.072; total 12d² + 13d. 7.077.888 = 12d² tanpa bias.
2. Metadata safetensors GPT-2 small melaporkan 137.022.720, padahal parameternya 124.439.808. Mengapa?
   Opsi: (A) `lm_head` disimpan terpisah (B) 12 buffer mask causal 1.024 × 1.024 ikut tersimpan (C) embedding posisi disimpan dua kali (D) state optimizer ikut tersimpan. **Jawaban: 1 (B).** 12 × 1.048.576 = 12.582.912 = selisihnya persis.
3. Model gaya Llama dengan d = 4.096, H = 32, K = 8, \(d_h\) = 128. Berapa \(P_{attn}\) per layer?
   Opsi: (A) 50.331.648 (B) 41.943.040 (C) 33.554.432 (D) 67.108.864. **Jawaban: 1 (B).** 4.096·4.096 + 2·4.096·1.024 + 4.096·4.096 = 41.943.040; 67.108.864 adalah MHA penuh (4d²).
4. Llama 3.1 8B dan Mistral 7B v0.3 punya blok identik (4.096 / 32 layer / 32 head / 8 KV / FFN 14.336), keduanya untied. Vocab 128.256 vs 32.768. Berapa selisih total parameternya?
   Opsi: (A) 0 (B) 391.118.848 (C) 782.237.696 (D) 1.050.673.152. **Jawaban: 2 (C).** (128.256 − 32.768) × 4.096 × 2 (embedding + lm_head).
5. API Hub melaporkan U8 19.110.297.600 untuk gpt-oss-20b, sedangkan header melaporkan U8 10.152.345.600. Penjelasan yang benar?
   Opsi: (A) API menghitung nilai FP4 logis (dua per byte) dan membuang tensor skala (B) header tidak memuat expert (C) API menyertakan state optimizer (D) header dihitung dalam bit. **Jawaban: 0 (A).** 19.110.297.600/2 + 19.110.297.600/32 = 10.152.345.600.
6. DeepSeek-V4-Flash: 43 layer, tiap layer 256 expert routed (top-6) + 1 shared, satu expert 25.165.824 parameter. Berapa parameter expert yang aktif per token?
   Opsi: (A) 6.492.782.592 (B) 7.574.913.024 (C) 277.025.390.592 (D) 1.082.130.432. **Jawaban: 1 (B).** 43 × (6 + 1) × 25.165.824; (A) lupa shared expert, (C) semua expert routed.
7. Pernyataan yang benar tentang n-gram embedding (Engram)?
   Opsi: (A) n-gram token terakhir di-hash ke tabel besar, lalu hasilnya digerbang oleh hidden state (B) tabelnya dibangun ulang setiap token (C) ia menggantikan attention (D) biaya lookup sebanding ukuran tabel. **Jawaban: 0 (A).** Lookup O(1) dengan hash multi-kepala; gerbang kontekstual menekan isi yang tidak cocok.
8. Qwen4-35B-A3B menyimpan tabel n-gram 20.480.458.752 parameter dari total 56.823.261.843. Porsinya kira-kira?
   Opsi: (A) 12% (B) 24% (C) 36% (D) 50%. **Jawaban: 2 (C).** 20,48/56,82 = 36,04%.
9. DeepSeek menyebut V3 "671B", tetapi checkpoint berisi 684.489.845.504 parameter. Penyebabnya?
   Opsi: (A) modul MTP ikut tersimpan, termasuk salinan embedding dan head (B) vision encoder (C) skala FP8 dihitung (D) state optimizer. **Jawaban: 0 (A).** README: "685B = 671B main + 14B MTP".
10. Apa peran draft head pada speculative decoding?
    Opsi: (A) mengusulkan beberapa token yang lalu diverifikasi model utama, sehingga keluaran tidak berubah (B) menggantikan model utama untuk prompt pendek (C) menaikkan kualitas jawaban (D) hanya dipakai saat training. **Jawaban: 0 (A).** Kartu Mistral Large 4: DSpark mempercepat "without changing the target model's outputs".
11. Mengapa lisensi model dicatat per checkpoint, bukan per keluarga?
    Opsi: (A) checkpoint satu keluarga bisa berlisensi berbeda, mis. DeepSeek-V3 (lisensi model DeepSeek) vs DeepSeek-V3-0324 (MIT) (B) Hub mewajibkannya (C) lisensi menentukan jumlah parameter (D) agar ukuran berkas kecil. **Jawaban: 0 (A).** Dua checkpoint arsitektur sama, berkas lisensi berbeda.
12. Apa yang dinyatakan resmi Google tentang arsitektur Gemini 4 Argon (kartu model, dibaca 24 Des 2026)?
    Opsi: (A) "large scale sparse mixture-of-experts", tanpa angka ukuran (B) 1,8T parameter dengan 16 expert (C) Transformer dense 120 layer (D) tidak ada keterangan arsitektur sama sekali. **Jawaban: 0 (A).** Kartu Carbon merujuk ke kartu Argon; angka (B)/(C) adalah contoh spekulasi yang tidak boleh ditulis.

## 11. Latihan & rancangan kode pendamping

**Latihan 1 — Bedah terpandu OLMoE-1B-7B-0924 (`s-latihan-bedah`, Apache-2.0, AI2).** Langkah: (a) `hf_hub_download("allenai/OLMoE-1B-7B-0924", "config.json")`; (b) tandai field: d 2.048, L 16, H = K = 16, 64 expert top-8, `intermediate_size` 1.024, V 50.304, untied; (c) gambar menara: 16 × [attention penuh MHA + MoE]; (d) hitung per layer: attention 4 × 2.048² = 16.777.216 + QK-norm penuh 4.096; router 131.072; expert 64 × 3 × 2.048 × 1.024 = 402.653.184; dua norm 4.096 → 419.569.664; (e) total = 16 × 419.569.664 + 2 × 103.022.592 + 2.048 = **6.919.161.856** = API; (f) aktif = 16 × (16.781.312 + 131.072 + 8 × 6.291.456 + 4.096) + 103.022.592 + 2.048 = **1.178.994.688** (1,28B dengan embedding masukan). Kunci jebakan: tanpa QK-norm penuh, hitungan kurang 65.536.

**Latihan 2 — Tantangan Gemma 4 E2B.** Jelaskan (a) mengapa header 5.123.178.979 tetapi API 5.123.178.051 (928 tensor skalar), (b) hitung PLE = 262.144 × 35 × 256 = 2.348.810.240 dari `vocab_size_per_layer_input`, `num_hidden_layers`, `hidden_size_per_layer_input`, (c) periksa "2.3B effective": 5.123.178.051 − 402.653.184 − 2.348.810.240 = 2.371.714.627.

**Latihan 3 — Tulis laporan bedah satu halaman** untuk MiniMax-M3 atau GLM-5.4 dari config dan kartu: pola layer, MoE, MTP, lisensi, dan daftar field yang belum bisa dijelaskan (wajib ada; contoh GLM-5.4 `loop_*`).

**Rancangan berkas.**

| Berkas | Tujuan | Antarmuka | Tingkat verifikasi | Keluaran yang diharapkan |
|---|---|---|---|---|
| `project/llm_mini/inspect_config.py` (pemilik M20) | config → rincian parameter per komponen + pola layer + perbandingan dengan metadata | `load_config(source: str) -> dict` (path lokal atau id repo; JSON mentah, `text_config` digabung); `detect_family(cfg) -> str`; `count_params(cfg) -> dict[str, int]`; `expected_extras(cfg) -> dict[str, int]` (buffer, simpanan ganda yang diketahui); `active_params(cfg) -> int`; `layer_pattern(cfg) -> list[tuple[str, str]]`; `compare_with_hub(repo) -> dict` (impor `huggingface_hub` secara malas di dalam fungsi, karena inti `llm_mini` hanya boleh bergantung pada torch, numpy, regex); CLI `python -m llm_mini.inspect_config <repo|path>` | [dijalankan] | stories260K 260.032 (config llama2.c: d 64, L 5, H 8, K 4, hidden 172, V 512, tied); GPT-2 124.439.808 + 12.582.912 = 137.022.720; SmolLM2-135M 134.515.008; Llama 3.1 8B 8.030.261.248; Mixtral 46.702.792.704; gpt-oss-20b 20.914.757.184 (aktif 3.608.307.264); DeepSeek-V3 684.489.845.504 (utama 671.026.419.200) |
| `code/unduh_config.py` | ambil `config.json`, `model_info` (lisensi, gated, total, dtype, sha), opsional header, untuk daftar preset; tanpa bobot | `python unduh_config.py --out konfig/ [--header]`; retry 3 kali; tulis sha dan tanggal | [dijalankan] | 21 berkas JSON; ringkasan tabel lisensi dan total |
| `code/bedah_gpt2.py` | GPT-2 langkah demi langkah | `assert` blok 7.087.872, total 124.439.808, + buffer = 137.022.720 | [dijalankan] | tabel komponen |
| `code/bedah_smollm2.py` | model kecil gaya Llama + perbandingan Llama 3.1 vs Mistral | `assert` 134.515.008; selisih 782.237.696 | [dijalankan] | |
| `code/bedah_gpt_oss_20b.py` | MoE kecil permisif; bias, sink, MXFP4 | `assert` 20.914.757.184; aktif 3.608.307.264; header U8 10.152.345.600 (bila `--header`) | [dijalankan] | |
| `code/bedah_qwen4_35b_a3b.py` | hibrida 2026 + n-gram + MTP dari header | `assert` jumlah 13 komponen = 56.823.261.843; tabel n-gram 20.480.458.752; ukuran kepala prima | [dijalankan] (butuh jaringan untuk header; cache JSON disertakan) | |
| `code/bedah_deepseek_v4_flash.py` | flagship MIT dari header; aturan logis | `assert` 290.944.616.402; MTP 6.610.048.891; buffer 2.327.040 | [dijalankan] | |
| `code/bedah_kimi_k3.py` | flagship dengan informasi terbatas | `assert` dtype API berjumlah 2.779.931.837.184; expert 92 × 896 × 3 × 3.584 × 3.072 = U8 API; cetak daftar "tidak bisa dipastikan" | [dijalankan] | |
| `code/bedah_olmoe.py` | latihan terpandu | `assert` 6.919.161.856; aktif 1.178.994.688 | [dijalankan] | |

Catatan builder: semua skrip `bedah_*.py` sebaiknya bisa jalan offline dari cache JSON di `code/konfig/` (hasil `unduh_config.py`) supaya halaman tetap reprodusibel; mode online hanya untuk memperbarui.

## 12. Video YouTube terverifikasi

Semua lolos `node tools/yt-verify.mjs` pada 24 Des 2026 (oEmbed 200, playability OK, embeddable). Transkrip tidak tersedia untuk semua (YouTube meminta PO token), jadi kecocokan dinilai dari judul, deskripsi, dan chapter.

| ID | Judul persis | Kanal | Durasi | Tanggal | Bahasa | Bagian | Alasan cocok | Bukti |
|---|---|---|---|---|---|---|---|---|
| rNlULI-zGcw | The Big LLM Architecture Comparison | Sebastian Raschka | 1:26:37 | 2025-09-10 | Inggris | `s-objek-bedah` | membedah keputusan arsitektur DeepSeek V3, Qwen3, SmolLM3, Kimi 2, GPT-OSS satu per satu | chapter 00:01:52 DeepSeek V3/R1, 00:50:03 Qwen3, 01:05:03 Kimi 2, 01:08:19 GPT-OSS |
| CepbWmGie0E | A Visual Tour of Modern LLM Architectures | Sebastian Raschka | 38:37 | 2026-03-27 | Inggris | `s-baca-config`, G3 | galeri arsitektur yang "connect the diagrams back to papers, configs, and code" | deskripsi; chapter 07:03 GPT2 XL as the baseline, 18:40 MLA, 30:24 Hybrid Attention and Qwen3-Next |
| l8pRSuU81PU | Let's reproduce GPT-2 (124M) | Andrej Karpathy | 4:01:26 | 2024-06-09 | Inggris | `s-hitung-persis` | membuka checkpoint GPT-2 resmi dan membahas weight tying wte–lm_head | chapter 00:03:39 exploring the GPT-2 (124M) OpenAI checkpoint, 01:06:14 parameter sharing wte and lm_head |
| l8gWQlrVOKQ | How LLMs Get Faster Without Changing Their Outputs \| Speculative Decoding | Jia-Bin Huang | 24:34 | 2026-08-28 | Inggris | `s-mtp` | draft dan verifikasi, MTP, EAGLE-3, DFlash | chapter 0:51 Draft and verify, 12:44 MTP: Multi-token prediction, 17:19 EAGLE-3 |
| raTbhtKZTZA | OpenAI vs. Deepseek vs. Qwen: Comparing Open Source LLM Architectures | Y Combinator | 12:31 | 2025-08-29 | Inggris | `s-objek-bedah` (ringkas) | perbandingan singkat gpt-oss, Qwen3, DeepSeek V3 termasuk ukuran model | chapter 02:37 Under The Hood of GPT OSS, 08:39 Attention Mechanism (MLA), 09:39 Comparing Model Sizes |

Kandidat lolos verifikasi tetapi tidak dipilih: `Y6APnyZT6XU` (podcast Vanishing Gradients dengan Raschka, 1:18:02, lebih banyak opini tren), `Y_Pf5u9yrC0` (1:51, kanal kecil, terlalu dangkal), `wgDryFT9ZXI` (judul klaim "85% faster" tanpa sumber).

## 13. Referensi

**Paper.**
- Cheng, X., Tian, R., Zeng, W., Dai, D., … Liang, W. (2026). *Conditional Memory via Scalable Lookup: A New Axis of Sparsity for Large Language Models*. arXiv 2601.07372 (v1 12 Jan 2026, v2 12 Jul 2026). https://arxiv.org/abs/2601.07372 [dicek] · HTML https://arxiv.org/html/2601.07372v2 [dicek] · kode https://github.com/deepseek-ai/Engram
- Gloeckle, F., Youbi Idrissi, B., Rozière, B., Lopez-Paz, D., Synnaeve, G. (2024). *Better & Faster Large Language Models via Multi-token Prediction*. arXiv 2404.19737. https://arxiv.org/abs/2404.19737 [dicek]
- DeepSeek-AI (2024). *DeepSeek-V3 Technical Report*. arXiv 2412.19437 (v2 18 Feb 2025). https://arxiv.org/html/2412.19437v2 [dicek] (bagian §2.2 MTP)
- DeepSeek-AI (2026). *DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence*. arXiv 2606.19348 (v1 26 Apr 2026 menurut API arXiv). https://arxiv.org/abs/2606.19348 [dicek verifikator: metadata + abstrak "1.6T parameters (49B activated) … 284B parameters (13B activated)"]
- Moonshot AI (2026). *Kimi K3: Open Frontier Intelligence*. arXiv 2607.24653 (versi terbaru v2, 7 Agu 2026). https://arxiv.org/abs/2607.24653 [dicek verifikator: metadata + abstrak "2.8T parameter … 104 billion activated parameters … 16 of 896 routed experts"]
- Jiang, A. Q., dkk. (Mistral AI) (2024). *Mixtral of Experts*. arXiv 2401.04088 (v1 8 Jan 2024). https://arxiv.org/abs/2401.04088 [dicek verifikator: abstrak "47B parameters, but only uses 13B active parameters"; daftar penulis tidak dibuka]
- Radford, A., dkk. (2019). *Language Models are Unsupervised Multitask Learners* (GPT-2), laporan OpenAI (dibuka R13; tidak dibuka ulang).
- Touvron, H., dkk. (2023). *LLaMA: Open and Efficient Foundation Language Models*. arXiv 2302.13971 (tidak dibuka di riset ini).
- Leviathan, Y., Kalman, M., Matias, Y. (2023). *Fast Inference from Transformers via Speculative Decoding*. ICML 2023 (oral); arXiv 2211.17192 (v1 30 Nov 2022). Rumus harapan token tidak dibuka di riset ini (milik M26); judul, penulis, dan tanggal dicek verifikator lewat API arXiv.

**Model card, config, dan lisensi (semua dibuka 24 Des 2026).**
- Qwen4-35B-A3B: https://huggingface.co/Qwen/Qwen4-35B-A3B [dicek] · config https://huggingface.co/Qwen/Qwen4-35B-A3B/raw/main/config.json [dicek]
- DeepSeek-V4-Flash: https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash [dicek]; DeepSeek-V4.1-Flash-1214: https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214 [dicek]; DeepSeek-V3 (README "685B", `LICENSE-MODEL`): https://huggingface.co/deepseek-ai/DeepSeek-V3 [dicek]
- Mistral Large 4 (DSpark, lisensi): https://huggingface.co/mistralai/Mistral-Large-4-1T-A52B [dicek]
- Kimi K3 (tabel arsitektur, MXFP4, lisensi): https://huggingface.co/moonshotai/Kimi-K3 [dicek]; Kimi K2 Instruct: https://huggingface.co/moonshotai/Kimi-K2-Instruct [dicek]
- gpt-oss-20b: https://huggingface.co/openai/gpt-oss-20b [dicek]; Gemma 4 31B: https://huggingface.co/google/gemma-4-31B-it [dicek]; MiniMax-M3: https://huggingface.co/MiniMaxAI/MiniMax-M3 [dicek]; GLM-5.4: https://huggingface.co/zai-org/GLM-5.4 [dicek]
- Lisensi: https://huggingface.co/zai-org/GLM-5.4/blob/main/LICENSE [dicek]; https://huggingface.co/Qwen/Qwen3.8-2.4T-A95B/blob/main/LICENSE [dicek]; https://huggingface.co/stepfun-ai/Step-5-Preview/blob/main/LICENSE.txt [dicek]
- Pola API metadata: https://huggingface.co/api/models/openai/gpt-oss-20b [dicek] (dan 30 repo lain di sidecar)

**Model tertutup.**
- Google DeepMind, kartu Gemini 4 Argon: https://deepmind.google/models/model-cards/gemini-4-argon/ [dicek]; Gemini 4 Carbon: https://deepmind.google/models/model-cards/gemini-4-carbon/ [dicek]; indeks: https://deepmind.google/models/model-cards/ [dicek]
- OpenAI, GPT-6.3 Astra System Card: https://deploymentsafety.openai.com/gpt-6-3-astra [dicek]
- Anthropic, Transparency Hub: https://www.anthropic.com/transparency [dicek]

**Kode dan alat.**
- transformers 5.27.1 terpasang: `transformers/models/qwen4_moe/modeling_qwen4_moe.py` (kelas `Qwen4MoeTextNGramEmbedding`, `Qwen4MoeTextPLELayer`) dan `nemotron_h/configuration_nemotron_h.py` [dicek, sumber lokal]
- huggingface_hub 2.8.0 terpasang (docstring `model_info`, `hf_hub_download`, `get_safetensors_metadata`) [dicek, sumber lokal]
- Raschka, *The Big LLM Architecture Comparison* (diperbarui 2 Apr 2026): https://magazine.sebastianraschka.com/p/the-big-llm-architecture-comparison (sekunder; hanya hasil pencarian) · LLM Architecture Gallery: https://sebastianraschka.com/llm-architecture-gallery/ (tidak dibuka)
- Netron: https://github.com/lutzroeder/netron (FACTS-RISET M04)

**Cara membaca paper-paper terpenting.**
- *Engram (2601.07372).* Baca abstrak, lalu §2 (arsitektur, empat sub-bagian pendek dengan persamaan 1–6) sambil membuka kode Qwen4 `Qwen4MoeTextNGramEmbedding` di sebelahnya: setiap persamaan punya padanan baris kode. §3.1 (hukum bentuk U) cukup dibaca definisi ρ dan paragraf hasil. Lewati tabel benchmark pada putaran pertama; kembali ke §6 (analisis mekanistik) bila ingin tahu "mengapa layer awal lega".
- *Gloeckle dkk. (2404.19737).* Gambar arsitektur dan definisi loss di awal paper adalah inti; bagian kecepatan inferensi menjelaskan self-speculative decoding. Perhatikan bahwa kepala-kepalanya paralel dan independen, berbeda dengan modul berurutan DeepSeek.
- *DeepSeek-V3 (2412.19437).* Untuk modul ini cukup §2.2 (MTP Modules, Training Objective, MTP in Inference) dan tabel konfigurasi di bagian arsitektur; cocokkan setiap dimensi dengan `config.json` dan dengan hitungan §2.2 catatan ini (MLA 187.107.328 per layer).
- *Kartu model Qwen4-35B-A3B.* Bukan paper, tetapi dokumen arsitektur terbaik untuk latihan: blok "Model Overview" bisa dicocokkan baris demi baris dengan config dan header (§3.2).

## 14. Glosarium modul

- **config.json**: berkas JSON di akar repo model yang memuat hyperparameter arsitektur (dimensi, layer, head, KV head, FFN atau expert, vocabulary, konteks, posisi, pola jenis layer); `transformers` memakainya untuk memilih kelas konfigurasi lewat `model_type`. Bukan seluruh arsitektur: sebagian keputusan ada di kode.
- **Metadata safetensors**: informasi yang dibaca tanpa mengunduh bobot, yaitu header berkas `.safetensors` (nama, dtype, shape, offset tiap tensor; jumlah elemen fisik) dan ringkasan API Hub `safetensors.total`/`parameters` (jumlah logis per dtype menurut aturan server).
- **Buffer**: tensor yang tersimpan bersama model tetapi tidak dilatih, mis. mask causal GPT-2 (`attn.bias`), frekuensi RoPE (`inv_freq`), tabel hash token→expert (`tid2eid`), konstanta hash n-gram; membuat jumlah tersimpan lebih besar daripada jumlah parameter.
- **N-gram embedding**: tabel embedding besar yang diindeks dengan hash dari beberapa token terakhir (bigram, trigram, …) dan ditambahkan ke stream setelah digerbang konteks; versi modernnya (Engram) disebut memori bersyarat, pelengkap MoE.
- **Multi-token prediction**: objektif training yang meminta model menebak beberapa token ke depan dari satu posisi, lewat kepala paralel (Gloeckle 2024) atau modul berurutan (DeepSeek-V3); modulnya bisa dibuang saat inferensi atau dipakai sebagai draft head.
- **Draft head**: kepala atau modul kecil yang menempel pada model utama dan mengusulkan beberapa token sekaligus untuk diverifikasi model utama pada speculative decoding (contoh resmi: DSpark di Mistral Large 4); keluaran akhir tidak berubah.
- **Lisensi model**: syarat hukum pemakaian bobot sebuah checkpoint (MIT, Apache-2.0, modified MIT, lisensi kustom berambang, lisensi komunitas); bisa berbeda antar-checkpoint satu keluarga dan berbeda dari lisensi kode.
- **Model gated**: repo yang berkasnya hanya bisa diunduh setelah pengguna menyetujui syarat (API `gated: "manual"` atau `"auto"`); metadata tetap terbaca, unduhan tanpa izin memberi 401.
- **Pola jenis layer**: urutan jenis mixer dan FFN per layer dalam satu model (mis. 3 linear attention : 1 full attention; window 128 berselang dengan penuh; dense di layer awal lalu MoE), ditulis di config lewat `layer_types`, `compress_ratios`, daftar indeks, string huruf, atau daftar biner.
- **Hitungan logis vs fisik** (tambahan): fisik = elemen yang benar-benar tersimpan (header); logis = nilai bobot yang diwakili (FP4 dikemas dua per byte dihitung dua, skala tidak dihitung).
- **Tensor skala kuantisasi** (tambahan): tensor kecil yang menyimpan faktor skala blok untuk bobot FP8/FP4 (`weight_scale_inv`, `*_scales`, dtype F8_E8M0); bukan parameter model.
- **Mirror** (tambahan): salinan repo resmi oleh pihak lain; boleh dipakai untuk membaca struktur repo gated, tetapi bisa menambah field (mis. `unsloth_fixed`) dan tidak menentukan lisensi.
- **Tokenizer compression** (tambahan): pemetaan surjektif token-token yang setara setelah normalisasi (NFKC, huruf kecil) ke satu ID kanonik sebelum hashing n-gram (Engram; −23% kosakata efektif pada tokenizer 128k).
- **Per-Layer Embedding (PLE)** (tambahan): tabel embedding tambahan yang memberi setiap layer decoder vektor kecil per token (Gemma 4 E2B: 262.144 × 35 × 256); alasan huruf "E" (effective) pada nama model.
- **Lisensi kustom berambang** (tambahan): lisensi bergaya MIT dengan kewajiban tambahan di atas ambang pendapatan atau pengguna, terutama untuk bisnis Model-as-a-Service (Kimi K3, GLM-5.4, Qwen3.8-Max, Mistral Ecosystem).

## 15. Catatan ketidakpastian & koreksi

**Belum terverifikasi atau hanya disimpulkan.**
- Aturan hitung API Hub (FP4 ×2, skala dibuang, buffer I64 dihitung, tensor skalar = 0) **disimpulkan** dari selisih yang cocok persis pada gpt-oss-20b, DeepSeek-V3, DeepSeek-V4-Flash, DeepSeek-V4.1-Flash-1214, Gemma 4 E2B; dokumentasi resmi aturan ini tidak dicari/ditemukan. Bisa berubah tanpa pengumuman.
- `safetensors.total` tidak selalu sama dengan jumlah `safetensors.parameters` per dtype (temuan verifikator, 24 Des 2026): Nemotron-Labs-Cascade-3-30B-A3B memberi `parameters` {BF16 31.577.937.344, F32 2.944} tetapi `total` 31.577.937.344, jadi F32 2.944 tidak ikut `total`. Sebabnya belum diketahui (header tidak didekomposisi). Untuk semua repo lain yang dikutip catatan ini, jumlah per dtype = `total`. Builder: pakai `total` sebagai target lab dan jangan menjumlahkan `parameters` sendiri tanpa catatan.
- Qwen4-35B-A3B "2B MTP" (kartu) vs 858.624.768 tensor `mtp.*`: tafsir "termasuk embedding + `lm_head` yang dipakai bersama (1,02B)" belum dikonfirmasi.
- Kimi K2: alasan `inv_freq` berpanjang 56 (bukan 32 = `qk_rope_head_dim`/2) tidak diketahui. Angka resmi 1T total / 32B aktif kini sudah dicek di README resmi (verifikator, 24 Des 2026); hitungan aktif kita 31.687.095.808 (tanpa embedding masukan).
- Kimi K3: perkiraan aktif ±104,2B mengasumsikan semua bobot BF16 non-embedding dan non-vision aktif per token; 401M vision encoder dari kartu. Header K3 tidak diambil.
- DeepSeek-V4.1-Flash-1214: arti `compress_ratios` {0,1,2}, `kv_source_layer_ids`, `index_source_layer_ids`, `candidate_*`, `dspark_*`, `bias_vl`, serta pemetaan Engram di luar shape; parameter aktif resmi tidak ada (perkiraan kita 16.130.588.784 tanpa embedding masukan, MTP, dan vision, belum divalidasi). Lab memberi label "tebakan berlabel" pada pemetaan warna V4.1.
- GLM-5.4: semantik `loop_prelude_layers` 26, `loop_layers` 28, `loop_cycles` 2, `loop_coda_layers` 24 (26 + 28 + 24 = 78 layer fisik; kedalaman efektif bila loop diulang dua kali belum dikonfirmasi) dan `indexer_types` full/shared.
- Mistral Large 4: total parameter tidak tersedia dari API; perkiraan dari config (71 × 128 expert × 3 × 6.144²) ≈ 1,03T tidak dicetak sebagai fakta.
- Teks lengkap OpenMDW-1.1 (Nemotron) dan Modified MIT Kimi K2 tidak dibaca sampai habis; tabel hanya menyebut nama.
- Tanggal laporan DeepSeek-V4: API arXiv (dicek verifikator 24 Des 2026) memang mencatat 2606.19348v1 `published` 2026-04-26T14:49:33Z, sesuai FACTS-RISET R05, walau awalan ID 2606 biasanya berarti Juni 2026. Ketidakcocokan ID dan tanggal ini tidak bisa dijelaskan dari sumber; untuk tanggal rilis model, catatan tetap memakai tanggal repo 2026-04-22.
- Klaim "Gemma 3 berlisensi Gemma dan gated" berasal dari pramuka S2, tidak dibuka ulang.
- Kartu Gemini 4 Argon hanya dibaca bagian Architecture; bagian data dan hardware tidak dikutip.

**Koreksi dan nuansa terhadap spesifikasi, FACTS, dan pramuka.**
1. Spesifikasi "rumus parameter per layer gaya Llama" benar, tetapi hanya cocok untuk model dense klasik; untuk model 2026 (Gated DeltaNet, CSA/HCA, mHC, n-gram) dekomposisi harus dari header atau kode. Lab 7.1 memakai komponen prakomputasi untuk keluarga itu.
2. Spesifikasi `lab-penampil-config-3d` menyebut jenis layer "attention penuh, lokal, linear, jarang"; model nyata butuh dua kategori tambahan: **compressed** (HCA DeepSeek-V4, rasio 128) dan **MLA** (varian penuh dengan KV laten), serta **moe-hash**.
3. FACTS §2 "`config.rope_theta` tidak ada lagi" berlaku untuk `LlamaConfig`, tetapi `DeepseekV4Config` (transformers 5.27.1) masih punya atribut `rope_theta` dan `rope_parameters` bertingkat.
4. Pramuka S2: "Qwen4 … n-gram embedding 10.000.000 (20B param)": 10 juta adalah ukuran dasar tabel per kepala (16 kepala prima ≈ 10 juta baris), bukan jumlah n-gram.
5. Pramuka S2: "Kimi K3 menjadikannya drafter EAGLE-3 (R: Raschka)": config K3 `num_nextn_predict_layers` 0 dan kartu tidak menyebut MTP/EAGLE; jangan dipakai.
6. Pramuka S1: "Mistral Large 4 … draft head DSpark": **terkonfirmasi** di kartu (3 layer MLA dense BF16, blok 3 token, sampai 1,9×).
7. FACTS-RISET R01 "DeepSeek-V4-Flash 290,94B" vs README "284B": selisih kini dijelaskan = modul MTP 6.610.048.891.
8. FACTS-RISET R00 "Metadata safetensors HF … gemma-4-E4B-it ±8,0": angka API bisa berbeda dari header untuk Gemma 4 (tensor skalar); untuk E2B selisihnya 928.
9. FOUNDATION-SPEC §5 menyebut `konfig-model` berisi "12–16 model"; sidecar memuat 21 checkpoint (16 cukup untuk lab; 5 tambahan untuk M17–M19 dan latihan). Orchestrator boleh memangkas.
10. Mirror `unsloth/Meta-Llama-3.1-8B` menambah `unsloth_fixed: true` dan `pad_token_id` 128004 ke config; contoh nyata "mirror ≠ resmi".

**Koreksi dari build M20 (25 Des 2026, dicatat orchestrator).**
- §4.5 dan §9 menulis perkalian hash n-gram Qwen4 "meluap int64 secara sengaja", sehingga replika Python harus memakai `& (2**64−1)`. Ini keliru. `_build_layer_multipliers` (transformers 5.27.1, `modeling_qwen4_moe.py` baris 764–773) membatasi pengali di bawah ((1<<63)−1)//vocab_size, jadi untuk token sah t·a < 2⁶³ (maksimum 5.886.047.582.964.040.311; `modules/m20-bedah-model-terbuka/code/hash_ngram_qwen4.py`). JavaScript tetap memerlukan BigInt.
- Belum ada di catatan ini: n-gram tidak melintasi batas dokumen. Di awal dokumen dan sesudah EOS, token sebelumnya diganti ID EOS 248044 (`_shift_right_ignore_eos`); terbukti lewat forward kelas resmi `Qwen4MoeTextNGramEmbedding` (3.200 posisi cocok).
- "Layer 2" (`ple_layer_ids` [2]) dihitung dari 0, jadi itu layer ketiga dari bawah.

### Log verifikasi (24 December 2026)

Verifikator independen. Skrip di `.work/scratch/verifikasi-M20/` (`v1_api.py`, `v2_hitung.py` dengan rumus yang ditulis ulang dari nol, `v3_kode.py`, `v4_cfg.py`). Tanpa unduhan bobot. Lint sebelum dan sesudah perbaikan: `"ok": true`.

| # | Klaim | Verdict | Sumber | Perubahan |
|---|---|---|---|---|
| 1 | Versi terpasang: transformers 5.27.1, huggingface_hub 2.8.0, safetensors 0.8.0, torch 2.16.0, ai-edge-model-explorer 0.2.0 | benar | `importlib.metadata` di `.work/venv` | — |
| 2 | Signature `AutoConfig.from_pretrained`, `model_info`, `hf_hub_download` (§4.6) | benar, persis | `inspect.signature` versi terpasang | — |
| 3 | `safetensors.total` dan rincian per dtype 27 repo (GPT-2 137.022.720 … DeepSeek-V4.1 763.205.315.794; V4-Pro 1.598.839.674.782 dengan I8 1.572.763.336.704) | benar | `model_info(expand=["safetensors", …])` | — |
| 4 | `createdAt` repo di §5.1 dan §6 | benar | `model_info` | — |
| 5 | Lisensi API (mit, apache-2.0, llama3.1 + `gated: manual`, modified-mit, kimi-k3, minimax-community, qwen3.8-max, openmdw-1.1; `other` tanpa nama untuk GLM-5.4, Mistral Large 4, Step-5; DeepSeek-V3 kosong) | benar | `model_info` `cardData` | — |
| 6 | Hitungan dari config: GPT-2, SmolLM2, Qwen3-0.6B, Llama 3.1 8B, Mistral 7B, Mixtral (total, aktif), OLMoE, Qwen3-30B-A3B, gpt-oss-20b/120b, DeepSeek-V3 (MLA 187.107.328, utama, aktif, MTP), Kimi K2 (+3.416), stories260K 260.032 | benar, dihitung ulang | `v2_hitung.py` + config di sidecar | — |
| 7 | gpt-oss-20b: 19.110.297.600 nilai FP4 → U8 header 10.152.345.600; bias + sink 6.829.824; memori 13,76 GB | benar | Python | — |
| 8 | Massa expert Kimi K3 = U8 API; V4-Pro = I8 API; expert V4-Flash; kuis no. 6 | benar | Python + API | — |
| 9 | Porsi embedding (§2.6, §7.4) | benar | Python | — |
| 10 | Gemma 4 E2B: header 5.123.178.979, 928 tensor skalar, PLE `embed_tokens_per_layer` [262144, 8960] | benar | `get_safetensors_metadata` | — |
| 11 | Hash n-gram Qwen4 (prima 10.000.019 dan 10.000.339, 160.003.584 baris, pengali, baris bigram dan trigram) | benar | kode §4.5 dijalankan ulang | — |
| 12 | `AutoConfig`: Qwen4 `indexed_attention` dan `seed` 1234 (tidak ada di berkas); `DeepseekV4Config` punya `rope_theta` dan `partial_rotary_factor` 0,125; `LlamaConfig` tanpa `rope_theta`; tiga kegagalan; daftar `model_type` yang dikenal | benar | dijalankan ulang | — |
| 13 | Field config: Nemotron 52 huruf (23 M, 23 E, 6 `*`), 128 top-6 + 1 shared, relu2, 1.048.576, V 131.072; MiniMax-M3 7 modul MTP, MSA 57/60; GLM-5.4 loop 26/28/2/24; Qwen3.5 45 + 15; Gemma 4 5:1 dan 4:1; Kimi K3 896/16/2 shared | benar | config sidecar dan Hub | — |
| 14 | Vektor uji 1 `lab-banding-model` (diff Llama 3.1 8B vs Mistral 7B v0.3) | tidak lengkap: `architectures`, `model_type`, `pretraining_tp` tidak disebut | diff penuh kedua config | §7.3 dilengkapi; sidecar `banding_model.pasangan[0]` diberi `beda_lain`, `hanya_a`, `hanya_b` |
| 15 | Engram arXiv 2601.07372: judul, penulis, v1 12 Jan 2026, v2 12 Jul 2026, kutipan abstrak, MMLU +3,4, BBH +5,0, HumanEval +3,0, NIAH 84,2 → 97,0 | benar | API dan abstrak arXiv | — |
| 16 | Isi Engram: −23% kosakata efektif pada tokenizer 128k (NFKC), loss 1,7248 → 1,7109 di ρ ≈ 80%, tabel 100B di-offload < 3% | benar | arXiv HTML v2 | — |
| 17 | Gloeckle dkk. 2404.19737: judul, 30 Apr 2024, +12% HumanEval, +17% MBPP, "up to 3 times faster" | benar (daftar penulis tidak dicek ulang) | API dan abstrak arXiv | — |
| 18 | DeepSeek-V3 2412.19437 v2 18 Feb 2025; README "685B = 671B + 14B MTP" | benar | API arXiv; README resmi | — |
| 19 | DeepSeek-V4 arXiv 2606.19348 (judul, v1 26 Apr 2026, 1.6T/49B, 284B/13B) | benar | API arXiv | §13 diberi judul dan [dicek]; butir tanggal di §15 dituntaskan |
| 20 | Kimi K3 arXiv 2607.24653 (judul, 2.8T/104B, 16 dari 896 expert) | benar | API arXiv | §13 diberi judul dan [dicek] |
| 21 | Mixtral 47B/13B (sebelumnya "menurut pramuka, tidak dibuka ulang") | benar | abstrak arXiv 2401.04088 | §5.1 diperbarui; referensi ditambahkan di §13 |
| 22 | Kimi K2 1T/32B (sebelumnya hanya dari pramuka) | benar | README resmi | §5.1 dan §15 diperbarui |
| 23 | Leviathan dkk. 2211.17192 | benar (penulis); "2023" = ICML 2023, v1 arXiv Nov 2022 | API arXiv | §13 diperjelas |
| 24 | Kartu Qwen4: pembaruan MTP 2026/12/07, "35B with 3B activated, plus 20B n-gram embedding and 2B MTP", "N-gram Embedding: 10,000,000 (bigrams/trigrams at layer 2)", tata letak 10 × (3 + 1) | benar | README resmi | — |
| 25 | Kartu Mistral Large 4: DSpark (3 layer MLA dense BF16, blok 3 token, kepala Markov rekuren), `num_speculative_tokens` 3, "up to 1.9x", "without changing the target model's outputs", 49B aktif (52B dengan embedding dan output), MIT termodifikasi dengan lisensi komersial untuk MaaS | benar | README resmi | — |
| 26 | Kartu Kimi K3 (2.8T, 104B, 401M, MXFP4/MXFP8 QAT); gpt-oss (21B/3.6B, 117B/5.1B, MXFP4, 16GB); DeepSeek-V4-Flash (284B/13B, "FP4 + FP8 Mixed"); Gemma 4 ("2.3B effective (5.1B with embeddings)", 30.7B) | benar | README resmi | — |
| 27 | Lisensi: Kimi K3 (US$20 juta MaaS; 100 juta MAU atau US$20 juta per bulan; pengecualian internal), GLM-5.4 (US$1 miliar per 12 bulan, security review), Qwen3.8 (US$50 juta per 12 bulan; 100 juta MAU atau US$20 juta per bulan), MiniMax-M3 (non-komersial, "Built with MiniMax M3", US$20 juta per tahun, larangan militer), Step-5 (100 juta pengguna atau US$20 juta per bulan; produsen perangkat keras), DeepSeek License v1.0 23 Okt 2023 | benar; jendela "12 bulan" Kimi K3 tidak terlihat di potongan yang dibaca | berkas LICENSE resmi | — |
| 28 | Model tertutup: kutipan Gemini 4 Argon dan Carbon, GPT-6.3 Astra §1.1, Transparency Hub Anthropic | benar, kutipan persis | halaman resmi | — |
| 29 | Video rNlULI-zGcw, CepbWmGie0E, l8pRSuU81PU, l8gWQlrVOKQ, raTbhtKZTZA (+3 cadangan) | benar: semua lolos; judul, kanal, durasi, tanggal, dan chapter cocok | `tools/yt-verify.mjs` | — |
| 30 | Asumsi implisit `total` = jumlah `parameters` per dtype | ada pengecualian (Nemotron, F32 2.944) | `model_info` | butir baru di §15 |

### Fakta lintas modul
- Rumus dari config cocok persis dengan `safetensors.total` API untuk GPT-2 (124.439.808 + buffer 12.582.912 = 137.022.720), SmolLM2-135M 134.515.008, Qwen3-0.6B (596.049.920 + `lm_head` 155.582.464), Llama 3.1 8B 8.030.261.248, Mistral 7B v0.3 7.248.023.552, Mixtral 8x7B 46.702.792.704, OLMoE-1B-7B-0924 6.919.161.856, Qwen3-30B-A3B 30.532.122.624, gpt-oss-20b 20.914.757.184, gpt-oss-120b 116.829.156.672, DeepSeek-V3 684.489.845.504 — config.json + huggingface.co/api/models, 2026-12-24
- API Hub `safetensors.total` adalah hitungan logis: bobot FP4 dikemas (U8/I8) dihitung ×2, tensor skala (F8_E8M0, `*_scales`, F32 `weight_scale_inv`) tidak dihitung, buffer I64 dihitung, tensor berdimensi nol dihitung 0; `get_safetensors_metadata` (huggingface_hub 2.8.0) menghitung elemen fisik — disimpulkan dari pencocokan persis 5 repo, 2026-12-24
- gpt-oss-20b: header fisik BF16 1.804.459.584 + U8 10.152.345.600 (blok MXFP4 9.555.148.800 + skala 597.196.800) vs API 20.914.757.184; aktif 3.608.307.264 tanpa embedding masukan — header safetensors + API, 2026-12-24
- DeepSeek-V3: model utama 671.026.419.200 + modul MTP 13.463.426.304 (termasuk salinan `embed_tokens` dan `shared_head.head` 2 × 926.679.040) = 684.489.845.504; README: "685B = 671B + 14B MTP"; aktif 36.625.618.432 — config + API + README, 2026-12-24
- DeepSeek-V4-Flash: API 290.944.616.402 = model utama 284.334.567.511 ("284B") + MTP 6.610.048.891; buffer `tid2eid` I64 3 × 129.280 × 6 = 2.327.040; aktif 13.270.101.591 — header + README, 2026-12-24
- Kimi K2 Instruct menyimpan 61 buffer `rotary_emb.inv_freq` berbentuk (56,) = 3.416 elemen BF16; rumus DeepSeek-V3 memberi 1.026.408.232.448 vs API 1.026.408.235.864 — header, 2026-12-24
- Kimi K3: expert 4-bit 92 × 896 × 3 × 3.584 × 3.072 = 2.722.740.830.208 = U8 API persis; total API 2.779.931.837.184 (kartu 2.8T / 104B); `num_nextn_predict_layers` 0 — config + API + kartu, 2026-12-24
- Qwen4-35B-A3B: tabel n-gram 20.480.458.752 (36,04% dari 56.823.261.843) = 16 kepala berukuran prima 10.000.019…10.000.339 (dipad 160.003.584 baris = 128 shard × 1.250.028) × 128; disuntikkan di layer 2; seed hash 1234 dari kelas config (tidak ada di config.json); MTP 858.624.768; vision 446.571.248; backbone 35.016.578.176 — config + header + transformers 5.27.1, 2026-12-24
- DeepSeek-V4.1-Flash-1214: dua tabel Engram FP8 (384.006.168 dan 384.016.682 baris × 256) = 196.613.849.600 (25,76% dari 763.205.315.794) di layer 1 dan 14; `num_nextn_predict_layers` 3; field `dspark_*` — config + header, 2026-12-24
- Gemma 4 E2B: header 5.123.178.979 vs API 5.123.178.051 (928 tensor skalar); PLE `embed_tokens_per_layer` 262.144 × 8.960 = 2.348.810.240 (45,85%) — header + API, 2026-12-24
- Engram (arXiv 2601.07372, 12 Jan 2026): hash multi-kepala multiplicative-XOR ke tabel berukuran prima, gerbang σ(RMSNorm(h)·RMSNorm(W_K e)/√d), konvolusi kernel 4; tokenizer compression −23% pada tokenizer 128k; alokasi optimal ±20–25% anggaran sparse ke Engram; Engram-27B; offload tabel 100B < 3% overhead — arXiv HTML v2, 2026-12-24
- Gloeckle dkk. (arXiv 2404.19737, 30 Apr 2024): n kepala independen di atas batang bersama; 13B +12% HumanEval, +17% MBPP; sampai 3× lebih cepat saat inferensi — abstrak arXiv, 2026-12-24
- Mistral Large 4 menyertakan draft head DSpark (3 layer MLA dense BF16, blok 3 token, kepala Markov rekuren; sampai 1,9× throughput); API Hub tidak memberi `safetensors` (format consolidated) — kartu model, 2026-12-24
- transformers 5.27.1 `AutoConfig`: repo gated → OSError 401; Kimi K3 → ValueError (butuh kode kustom); GLM-5.4 → ValueError (`glm_loop` belum dikenal); Qwen4 `layer_types` berkas `full_attention` dikembalikan sebagai `indexed_attention` — dijalankan, 2026-12-24
- Peta huruf `hybrid_override_pattern` di `NemotronHConfig` transformers 5.27.1: M = linear_attention, E = moe, * = full_attention, - = mlp; Nemotron-Labs-Cascade-3-30B-A3B = 23 M + 23 E + 6 * — kode terpasang + config, 2026-12-24
- Lisensi kustom 2026: Kimi K3 (MaaS > US$20 juta/12 bulan perjanjian terpisah; > 100 juta MAU atau > US$20 juta/bulan tampilkan "Kimi K3"); GLM-5.4 (MaaS > US$1 miliar/12 bulan security review); Qwen3.8-Max (> US$50 juta/12 bulan lisensi terpisah); Mistral Ecosystem Open-Weight (semua MaaS butuh lisensi komersial) — berkas LICENSE resmi, 2026-12-24
- DeepSeek-V3 (repo 2024-12-25) berlisensi DeepSeek License Agreement v1.0 untuk bobot + MIT untuk kode; DeepSeek-V3-0324 dan V4/V4.1 MIT — berkas LICENSE + API, 2026-12-24
- Model tertutup: kartu Gemini 4 Argon menyatakan "large scale sparse mixture-of-experts" tanpa angka (Carbon "based on Gemini 4 Argon"); system card GPT-6.3 Astra §1.1 hanya data dan RL; Transparency Hub Anthropic di bawah "Model architecture and training methodology" hanya pretraining + post-training — dokumen resmi, 2026-12-24
- Video lolos yt-verify untuk M20: rNlULI-zGcw, CepbWmGie0E, l8pRSuU81PU, l8gWQlrVOKQ, raTbhtKZTZA — tools/yt-verify.mjs, 2026-12-24
