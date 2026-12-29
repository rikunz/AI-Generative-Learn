# R17 — Efisiensi Attention: KV Cache, GQA, MLA & FlashAttention
> Riset swarm • Tanggal: 2026-12-24 • Modul: modules/m17-efisiensi-attention/ • Status: final

## 0. Ringkasan untuk builder

1. **Dua biaya yang berbeda sifat.** Skor attention berbiaya komputasi \(O(T^2)\) per layer (terasa saat prefill dan training). KV cache berbiaya **memori** \(O(T)\) per layer per sekuens, dan seluruh isinya dibaca ulang pada **setiap** langkah decode. Decode dibatasi bandwidth memori, bukan FLOPs: intensitas aritmetika attention saat decode hanya \(n_h/n_{kv}\) FLOP per byte (bf16), yaitu 1 untuk MHA. Shazeer (2019) menulis bahwa kapasitas hitung GPU/TPU "can be two orders of magnitude higher than the memory bandwidth".
2. **Rumus inti** (bf16): byte per token \(= 2 \times L \times n_{kv} \times d_{head} \times 2\). Rumus ini **diverifikasi dengan mengukur tensor cache nyata** `DynamicCache` di transformers 5.27.1: cocok sampai byte (256.000 / 128.000 / 32.000 byte untuk 8 / 4 / 1 KV head, model mini T = 100, float32).
3. **Aha moment utama:** Llama 3.1 8B memakai 128 KiB per token. Pada 131.072 token itu **16 GiB**, lebih besar daripada bobotnya sendiri dalam bf16 (14,96 GiB), untuk **satu** sekuens. Batch 8 pada 32.768 token juga 32 GiB.
4. **GQA dan MQA hanya membagi K dan V.** Jumlah query head, dan karena itu jumlah pola attention, tidak berubah. Llama 3.1 8B: 32 query head, 8 KV head, cache 4× lebih kecil daripada MHA berdimensi sama (512 → 128 KiB per token). Model 260K kursus: 8 query head, 4 KV head.
5. **Kualitas menurut paper, bukan menurut intuisi:** MQA sedikit lebih buruk (WMT14 BLEU dev 26,7 → 26,5; perplexity LM1B 29,9 → 30,2), tetapi decoding 46 → 3,8 µs per token (Shazeer 2019). GQA-8 hasil uptraining T5-XXL: skor rata-rata 47,1 vs MHA 47,2 vs MQA 46,6, waktu 0,28 vs 1,51 vs 0,24 detik per sampel (Ainslie dkk. 2023). DeepSeek-V2 Lampiran D: pada model dense 7B yang dilatih dari awal, MHA > GQA > MQA di empat benchmark sulit. GQA adalah kompromi, bukan makan siang gratis.
6. **MLA menyimpan laten, bukan K dan V.** Per token per layer: \(d_c + d_h^R = 512 + 64 = 576\) elemen. DeepSeek-V3: 68,6 KiB per token vs ±4,77 MiB bila MHA berdimensi sama (71×). Klaim paper DeepSeek-V2: KV cache −93,3% dibanding DeepSeek 67B, throughput maksimum 5,76×, "setara GQA dengan hanya 2,25 grup".
7. **Mengapa RoPE dipisah di MLA**, dengan bukti angka buatan sendiri: pada stories260K, memampatkan K **sebelum** RoPE ke rank 16 dari 32 memberi galat keluaran attention 13–20%; memampatkan K **sesudah** RoPE ke rank yang sama memberi 55–78%. Rotasi posisi merusak struktur low-rank.
8. **API yang berubah (penting untuk kode):** di transformers 5.27.1 argumen `past_key_values` sudah diganti `cache` (alias lama berlaku sampai 5.40.0) dan keluaran model memakai field `.cache`. Cache DeepSeek-V3 di HF kini **menyimpan laten MLA** (shape `(B, 1, T, kv_lora_rank)` + `(B, 1, T, qk_rope_head_dim)`), bukan K/V penuh.
9. **FlashAttention menghitung hal yang sama dengan urutan lain.** Tiling + softmax daring, sehingga matriks T × T tidak pernah ditulis ke memori besar (HBM). Paper: HBM R/W 40,3 → 4,4 GB dan runtime 41,7 → 7,3 ms, walau GFLOPs **naik** 66,6 → 75,2 (GPT-2 medium, A100). Di CPU mesin pembuat: backend `FLASH_ATTENTION` torch 2.16 = 70,7 ms vs `MATH` 211,3 ms (T = 2.048; ulang verifikasi 67,4 vs 190,5 ms, waktu bergantung beban mesin), keluaran berbeda orde 10⁻⁷ (float32; 4·10⁻⁷ dan 7,7·10⁻⁷ pada dua acakan berbeda, jadi jangan ditulis sebagai batas umum).
10. **Softmax daring dua blok** (contoh wajib): skor [1, 3, 2, 5] dipecah [1, 3] | [2, 5]. Maksimum 3 → 5, faktor koreksi \(e^{-2} = 0{,}135335\), penyebut 1,135335 → 1,203438, keluaran [1,718495; 0,153828] = hasil softmax penuh.
11. **Sliding window:** query melihat W key terakhir (konvensi transformers: termasuk dirinya; cache menyimpan W − 1). Jangkauan teoretis setelah L layer: \(L(W-1)\), dibulatkan "\(W \times k\)" di paper Mistral (32 × 4.096 ≈ 131K). Pola nyata dari config: Mistral 7B v0.1 semua lokal; Gemma 2 dan gpt-oss berselang 1:1 (W 4.096 dan 128); Gemma 3 dan Gemma 4 lima lokal satu global (W 1.024).
12. **Attention sink, diukur sendiri** pada aset `gpt2-attn` (GPT-2 small, 16 kalimat): 60,6% massa attention (query i ≥ 1) jatuh ke token pertama, padahal baseline seragam hanya 16,9%; 102 dari 144 head di atas 0,5. Tanpa BOS hasilnya hampir sama (60,7%): yang menjadi sink adalah **posisi pertama**, bukan token tertentu. Norma value token 0 hanya ±0,1× token lain di layer 6–11, jadi attention yang "diparkir" di sana hampir tidak menambah apa-apa.
13. **Sink sebagai parameter:** gpt-oss memberi tiap head "a learned bias in the denominator of the softmax" (model card), di kode HF berupa `sinks` berbentuk `(num_attention_heads,)`. Rumusnya \(p_j = e^{s_j}/(e^{b} + \sum_k e^{s_k})\). Kode HF DeepSeek-V4 juga punya `sinks`.
14. **Koreksi spesifikasi terbesar:** `HuggingFaceTB/nanowhale-100m` **bukan** contoh MLA laten. Config-nya tidak punya `kv_lora_rank`; attention-nya satu KV head dengan K = V (96 dimensi) dan hanya Q yang low-rank. Kode aslinya tidak memakai `attn_sink` dan tidak menegakkan sliding window. Kelas native transformers 5.27.1 tidak mereproduksinya (loss 11,6 pada kalimat Inggris sederhana). Lab MLA memakai stories260K dan konfigurasi MLA resmi (§7.3, §15).
15. **Lab paling bernilai:** `lab-kalkulator-kv` (cache melampaui bobot) dan `lab-flash` (hasil identik, puncak memori beda). Keduanya murni hitungan di browser dengan vektor uji Python di sidecar.
16. **Jebakan terbesar:** GiB vs GB; lupa faktor 2 (K **dan** V); lupa dtype dan batch; konvensi W off-by-one; menghitung layer global seolah lokal; mengira MLA otomatis menghemat FLOPs; mengira FlashAttention mengurangi FLOPs atau mendekati hasil.

## 1. Urutan pengajaran yang direkomendasikan

| # | Anchor | Isi | Gambar / lab | Menit |
|---|---|---|---|---|
| 1 | `s-biaya-attention` | Dua biaya: FLOPs skor \(O(T^2)\) vs memori dan bandwidth KV cache \(O(T)\); prefill vs decode; intensitas aritmetika; mengapa decode dibatasi bandwidth memori | G1, pengantar `lab-kalkulator-kv` | 20 |
| 2 | `s-kv-cache-memori` | Rumus memori, bukti ukuran tensor nyata, tabel model nyata, kasus 8B pada 131.072 token, batch dan dtype | `lab-kalkulator-kv` | 25 |
| 3 | `s-mqa-gqa` | MQA (1 KV head), GQA (beberapa), `num_key_value_heads`, peta head → KV head, uptraining, dampak kualitas menurut paper | G2, `lab-gqa-3d` | 25 |
| 4 | `s-mla` | Proyeksi ke laten, cache laten, rekonstruksi dan absorpsi, RoPE terpisah, angka konfigurasi, uji low-rank sendiri | G3, `lab-mla` | 25 |
| 5 | `s-flash` | Hierarki memori GPU, tiling, softmax daring dua blok, IO complexity, FA2/FA3/FA4, backend SDPA di PyTorch | G4, `lab-flash` | 25 |
| 6 | `s-sliding-window` | Mask jendela, jangkauan setelah L layer, pola lokal–global dari config, rolling buffer, ukuran cache | G5, `lab-sliding-window` | 20 |
| 7 | `s-attention-sink` | Fenomena, penjelasan, StreamingLLM, sink sebagai parameter (gpt-oss) | G6, `lab-attention-sink` | 15 |
| 8 | `s-tak-diadopsi` | Kotak ringkas varian yang tidak terlihat di config flagship dan batas kesimpulannya | — | 10 |

Alasan urutan: biaya dulu (motivasi), lalu tiga cara memperkecil cache dari yang paling sederhana (berbagi head) ke yang paling cerdik (laten), lalu FlashAttention yang tidak mengubah cache sama sekali tetapi mengubah cara menghitung, lalu dua teknik "panjang konteks" (jendela dan sink) yang saling terkait (StreamingLLM = sink + jendela). Tidak ada anchor tambahan; peta anatomi menyorot `seg-mixer`.

## 2. Penjelasan konsep inti

### 2.1 Dua biaya attention (`s-biaya-attention`)

**Intuisi.** Attention punya dua tagihan. Tagihan pertama adalah hitungan: setiap query dibandingkan dengan setiap key, jadi untuk T token ada \(T^2\) skor per head per layer. Tagihan kedua adalah gudang: saat menghasilkan teks token demi token, K dan V semua token lama harus disimpan (KV cache, dasar di M13 `s-kv-cache`), dan **setiap langkah membaca ulang seluruh gudang itu** hanya untuk menghasilkan satu token.

**Definisi formal.** Untuk satu layer dengan \(n_h\) query head, \(n_{kv}\) KV head, dimensi head \(d_h\), dan konteks T:
- Prefill (seluruh prompt sekaligus): FLOPs skor dan campuran value \(\approx 4\,n_h d_h T^2\) (dua matmul, masing-masing \(2 n_h d_h T^2\)); implementasi standar menghitung matriks penuh walau causal (FACTS: FlopCounterMode GPT-2 menghitung attention penuh).
- Decode (satu token baru): FLOPs \(\approx 4\,n_h d_h T\); byte yang dibaca dari cache \(= 2\,n_{kv} d_h T\,b\) (b = byte per elemen).

**Penurunan intensitas aritmetika decode.** Intensitas = FLOPs / byte:
$$ I = \frac{4\,n_h d_h T}{2\,n_{kv} d_h T\, b} = \frac{2}{b}\cdot\frac{n_h}{n_{kv}} \;\xrightarrow{\;b=2\;}\; \frac{n_h}{n_{kv}} \text{ FLOP/byte}. $$
- MHA (\(n_{kv} = n_h\)): 1 FLOP per byte.
- GQA Llama 3.1 8B (32/8): 4 FLOP per byte.
- MQA (32/1): 32 FLOP per byte.
Panjang konteks T **menghilang** dari rasio: konteks panjang tidak membuat decode "lebih efisien", hanya lebih berat. GPU modern butuh ratusan FLOP per byte agar unit hitungnya sibuk (aturan praktis; Shazeer 2019 menyebut selisih kapasitas hitung dan bandwidth "two orders of magnitude"). Karena itu decode attention hampir selalu menunggu memori.

**Contoh angka (bf16, batch 1).** Satu langkah decode Llama 3.1 8B harus membaca seluruh bobot (8.030.261.248 parameter × 2 byte = 16,06 GB) **plus** cache. Pada 32.768 token cache = 4 GiB (4,29 GB); pada 131.072 token = 16 GiB (17,18 GB). Pada konteks panjang, membaca cache lebih mahal daripada membaca bobot. Batching membagi biaya baca bobot ke banyak sekuens, tetapi **tidak** membagi cache: setiap sekuens punya cache sendiri.

**Siapa menyerang apa (bahan G1).**
| Biaya | Teknik di modul ini | Teknik di modul lain |
|---|---|---|
| Memori dan bandwidth cache | MQA, GQA, MLA, sliding window, berbagi KV antar-layer (Gemma 4 E2B) | kuantisasi cache (M38), paged KV dan prefix caching (M39), KV terkompresi (M18) |
| Lalu lintas memori saat menghitung skor | FlashAttention (tiling, softmax daring) | — |
| FLOPs \(O(T^2)\) | sliding window (jendela tetap → \(O(TW)\)) | attention jarang dan linear (M18) |

**Miskonsepsi.** "Attention lambat karena FLOPs-nya kuadratik." Saat decode, yang membatasi justru byte yang harus dibaca; saat prefill panjang, FLOPs memang dominan. Dua masalah, dua obat.

### 2.2 Memori KV cache (`s-kv-cache-memori`)

**Intuisi.** Untuk setiap token, setiap layer menyimpan satu vektor key dan satu vektor value **per KV head**. Kalikan semua.

**Penurunan.** Per token per layer: K berukuran \(n_{kv} \times d_h\), V juga \(n_{kv} \times d_h\) → \(2 n_{kv} d_h\) elemen. Untuk L layer dan b byte per elemen:
$$ M_{\text{token}} = 2 \cdot L \cdot n_{kv} \cdot d_h \cdot b, \qquad M_{\text{total}} = M_{\text{token}} \cdot T \cdot B $$
(B = batch). Untuk bf16, \(b = 2\), sehingga \(M_{\text{token}} = 2 \times L \times n_{kv} \times d_{head} \times 2\) byte seperti di spesifikasi.

**Contoh wajib: model 8B pada 131.072 token** (config Llama 3.1 8B: L = 32, \(n_{kv}\) = 8, \(d_h\) = 128):
- \(M_{\text{token}} = 2 \cdot 32 \cdot 8 \cdot 128 \cdot 2 = 131.072\) byte = 128 KiB.
- \(M_{\text{total}} = 131.072 \cdot 131.072 = 17.179.869.184\) byte = **16 GiB** (17,18 GB).
- Bobot bf16: 8.030.261.248 × 2 = 16.060.522.496 byte = 14,96 GiB. **Cache > bobot.**
- fp32: 32 GiB; fp8 (kuantisasi cache, M38): 8 GiB.
- Qwen3-8B (L 36, 8 KV head, \(d_h\) 128): 144 KiB per token → 18 GiB pada 131.072 token. Config resminya menulis `max_position_embeddings` 40.960, sehingga 131.072 token hanya mungkin lewat perpanjangan RoPE (klaim kartu model tidak dicek ulang di riset ini); contoh utama tetap Llama 3.1 8B yang `max_position_embeddings`-nya 131.072.

**Verifikasi dengan tensor nyata** `[dijalankan]` (transformers 5.27.1, model Llama mini acak d = 64, L = 5, H = 8, \(d_h\) = 8, T = 100, float32):
| n_kv | shape `layers[0].keys` | byte terukur | rumus \(2 L n_{kv} d_h T \cdot 4\) |
|---|---|---|---|
| 8 (MHA) | (1, 8, 100, 8) | 256.000 | 256.000 |
| 4 (GQA) | (1, 4, 100, 8) | 128.000 | 128.000 |
| 1 (MQA) | (1, 1, 100, 8) | 32.000 | 32.000 |
| 4, bf16 | (1, 4, 100, 8) | 64.000 | 64.000 |
`StaticCache(max_cache_len=512)` pada T = 100 bf16 memakai 327.680 byte: memori dipesan penuh untuk 512 token sejak awal.

**Tabel model nyata** (bf16, dihitung dari `config.json` resmi 24 Des 2026; sidecar `kv_presets`):
| Model | Jenis | KiB/token (semua layer) | 4K | 32K | 128K | Bobot bf16 |
|---|---|---|---|---|---|---|
| stories260K | GQA 8/4 | 0,625 | — | — | — | 0,5 MB |
| GPT-2 small | MHA 12/12 | 36 | (maks 1.024: 36 MiB) | — | — | 0,23 GiB |
| Llama 2 7B | MHA 32/32 | 512 | 2 GiB | (maks 4.096) | — | 12,55 GiB |
| Llama 3.1 8B | GQA 32/8 | 128 | 0,5 GiB | 4 GiB | 16 GiB | 14,96 GiB |
| Qwen3-8B | GQA 32/8 | 144 | 0,56 GiB | 4,5 GiB | 18 GiB* | 15,26 GiB |
| Mistral 7B v0.1 | GQA + SWA 4.096 | 128 | 0,5 GiB | 0,5 GiB | 0,5 GiB* | 13,49 GiB |
| Mistral 7B v0.3 | GQA (tanpa SWA) | 128 | 0,5 GiB | 4 GiB | — | 13,5 GiB |
| SmolLM2-135M | GQA 9/3 | 22,5 | 0,088 GiB | (maks 8.192) | — | 0,25 GiB |
| Qwen3-235B-A22B | GQA 64/4 | 188 | 0,73 GiB | 5,88 GiB | 23,5 GiB* | 437,9 GiB |
| Gemma 3 27B | GQA 32/16, 5:1, W 1.024 | 496 bila semua global | 0,72 GiB | 2,91 GiB | 10,41 GiB | — |
| Gemma 4 31B | GQA, 5:1, W 1.024, global 4 KV × 512 | 880 bila semua global | 1,09 GiB | 3,28 GiB | 10,78 GiB | 58,25 GiB |
| gpt-oss-20b | GQA 64/8, 1:1, W 128 | 48 bila semua global | 0,097 GiB | 0,75 GiB | 3,0 GiB | 38,96 GiB† |
| gpt-oss-120b | GQA 64/8, 1:1, W 128 | 72 bila semua global | 0,145 GiB | 1,13 GiB | 4,5 GiB | 217,6 GiB† |
| DeepSeek-V2 | MLA 512 + 64 | 67,5 | 0,26 GiB | 2,11 GiB | 8,44 GiB | 439,6 GiB† |
| DeepSeek-V3 | MLA 512 + 64 | 68,625 | 0,27 GiB | 2,14 GiB | 8,58 GiB | 1.249,8 GiB† |
| Kimi K2 | MLA 512 + 64 | 68,625 | 0,27 GiB | 2,14 GiB | 8,58 GiB | — |

\* Melewati `max_position_embeddings` config: Qwen3 40.960 (hanya lewat perpanjangan RoPE); Mistral 7B v0.1 32.768 (di luar konteks resmi; angka hanya menunjukkan bahwa cache berjendela berhenti tumbuh). † Bobot dirilis dalam format lebih kecil (gpt-oss: MXFP4 untuk expert; DeepSeek-V3: FP8), jadi kolom bf16 hanya pembanding. "—" = tidak relevan atau parameter tidak dicek. Kolom "bila semua global" untuk model berjendela hanya batas atas; angka konteks memakai \(\min(T, W)\) untuk layer lokal.

**Miskonsepsi wajib.** "KV cache kecil dibanding bobot model." Pada 4K token Llama 3.1 8B memang 0,5 GiB (3% dari bobot). Pada 131K token cache **melampaui** bobot. Pada serving, cache dikalikan jumlah pengguna serentak, sedangkan bobot dimuat sekali.

### 2.3 MQA dan GQA (`s-mqa-gqa`)

**Intuisi.** Banyak head bertanya dengan cara berbeda (query berbeda), tetapi boleh membaca "katalog" yang sama (key dan value yang sama). MQA: semua head berbagi satu katalog. GQA: head dikelompokkan, tiap kelompok satu katalog.

**Definisi.** Dengan \(n_h\) query head dan \(n_{kv}\) KV head (\(n_h\) habis dibagi \(n_{kv}\)), ukuran grup \(g = n_h / n_{kv}\). Query head ke-h memakai KV head ke-\(\lfloor h/g \rfloor\):
$$ \text{head}_h = \operatorname{softmax}\!\Big(\frac{Q_h K_{\lfloor h/g\rfloor}^{\top}}{\sqrt{d_h}} + M\Big) V_{\lfloor h/g\rfloor}. $$
MHA: \(n_{kv} = n_h\). MQA: \(n_{kv} = 1\) (Shazeer 2019: "the different heads share a single set of keys and values"). GQA-g di paper Ainslie dkk. dinamai menurut **jumlah grup** G (= \(n_{kv}\)); GQA-1 = MQA, GQA-H = MHA.

**Di config.** Field `num_key_value_heads` (gaya Llama; di config GPT-2 tidak ada karena MHA). Contoh dari config resmi: Llama 3.1 8B 32/8; Qwen3-8B 32/8; Qwen3-235B-A22B 64/4; SmolLM2-135M 9/3; gpt-oss 64/8; Gemma 4 E2B 8/1 (MQA); stories260K 8/4. Di transformers 5.27.1, `LlamaConfig(num_key_value_heads=None)` → sama dengan `num_attention_heads` (diintrospeksi).

**Parameter yang ikut menyusut.** Proyeksi K dan V berukuran \(d \times n_{kv} d_h\). Llama 3.1 8B per layer: \(W_Q\) 4.096 × 4.096 (16.777.216) + \(W_K\), \(W_V\) masing-masing 4.096 × 1.024 (4.194.304) + \(W_O\) 16.777.216 = 41.943.040; MHA akan 67.108.864. stories260K: 4.096 + 2.048 + 2.048 + 4.096 = 12.288 per layer (MHA 16.384).

**Penghematan untuk model yang sama** (dimensi Llama 3.1 8B, bf16; sidecar `kv_varian_llama8b`):
| Varian | KV head | KiB/token | 131.072 token |
|---|---|---|---|
| MHA | 32 | 512 | 64 GiB |
| GQA-8 (yang dirilis) | 8 | 128 | 16 GiB |
| GQA-4 | 4 | 64 | 8 GiB |
| MQA | 1 | 16 | 2 GiB |
| MLA hipotetis (\(d_c\) = 512, \(d_R\) = 64) | — | 36 | 4,5 GiB |

**Klaim kualitas dari paper asli.**
- Shazeer 2019, Tabel 1 (WMT14 EN–DE, h = 8, \(d_k = d_v\) = 128): MHA ln(PPL) 1,424, BLEU dev 26,7, BLEU test 27,7 / 28,4 (beam 1 / 4); MQA 1,439, 26,5, 27,5 / 28,5. Agar jumlah parameter setara, \(d_{ff}\) MQA dinaikkan 4.096 → 5.440. Tabel 2 (µs TPUv2 per token): training 13,2 vs 13,0; inferensi enc + dec 1,7 + 46 vs 1,5 + 3,8; beam-4 2,0 + 203 vs 1,6 + 32. Tabel 3 (Billion-Word): dev-PPL 29,9 vs 30,2.
- Ainslie dkk. 2023, Tabel 1: T5-XXL MHA 1,51 s / rata-rata 47,2; MQA (uptrained) 0,24 s / 46,6; GQA-8 0,28 s / 47,1. Resep uptraining: K dan V tiap grup di-**mean-pool** dari head MHA, lalu pretraining lanjutan α = 5% (±600 TPUv3 chip-days); mean-pool lebih baik daripada mengambil satu head atau inisialisasi acak.
- DeepSeek-V2 Tabel 8 (7B dense, 1,33T token, parameter disamakan ±7B lewat jumlah layer): BBH 33,2 / 35,6 / 37,0; MMLU 37,9 / 41,2 / 45,2; C-Eval 30,0 / 37,7 / 42,9; CMMLU 34,6 / 38,4 / 43,5 untuk MQA / GQA-8 / MHA. Pesan: penghematan cache dibayar sedikit kualitas, dan besarnya bergantung pada tugas.

**Miskonsepsi wajib.** "GQA mengurangi jumlah head attention." Jumlah query head tetap; setiap head tetap punya pola attention sendiri karena query-nya sendiri. Yang berkurang hanya jumlah key dan value yang disimpan. Uji di lab: GQA dengan KV head = query head identik dengan MHA (selisih 0,0 di prototipe §4.5).

### 2.4 Multi-head latent attention (`s-mla`)

**Intuisi.** Daripada menyimpan K dan V lengkap untuk semua head, simpan satu "ringkasan" pendek per token, lalu bangun ulang K dan V dari ringkasan itu saat diperlukan. Karena K dan V nyata jauh dari acak (lihat uji SVD di bawah), ringkasan pendek memadai bila proyeksinya **dilatih bersama model**.

**Definisi formal (DeepSeek-V2 §2.1.2).** Untuk token t dengan hidden \(\mathbf{h}_t \in \mathbb{R}^d\):
$$ \mathbf{c}^{KV}_t = W^{DKV}\mathbf{h}_t \in \mathbb{R}^{d_c}, \qquad \mathbf{k}^C_t = W^{UK}\mathbf{c}^{KV}_t, \qquad \mathbf{v}^C_t = W^{UV}\mathbf{c}^{KV}_t, $$
dengan \(d_c \ll d_h n_h\). Hanya \(\mathbf{c}^{KV}_t\) yang disimpan: \(d_c\, l\) elemen per token. Query juga dimampatkan (\(\mathbf{c}^Q_t = W^{DQ}\mathbf{h}_t\)), tetapi itu hanya menghemat aktivasi training, **bukan** cache ("even if it cannot reduce the KV cache").

**Trik absorpsi.** Skor head i: \(\mathbf{q}_{t,i}^{\top}\mathbf{k}^C_{j,i} = \mathbf{q}_{t,i}^{\top} W^{UK}_i \mathbf{c}^{KV}_j = (W^{UK\top}_i \mathbf{q}_{t,i})^{\top}\mathbf{c}^{KV}_j\). Matriks \(W^{UK}\) bisa diserap ke \(W^Q\), dan \(W^{UV}\) ke \(W^O\): saat inferensi K dan V tidak perlu dibentuk ("we even do not need to compute keys and values out"). Diverifikasi numerik di prototipe §4.5: skor naif vs skor terserap berselisih 1,5·10⁻⁷.

**Mengapa posisi perlu jalur terpisah (decoupled RoPE).** RoPE mengalikan key dengan matriks rotasi \(R_j\) yang bergantung posisi: \(\mathbf{q}^{\top} R_t^{\top} R_j W^{UK}\mathbf{c}_j\). Matriks \(R\) terjepit di antara \(W^Q\) dan \(W^{UK}\), dan perkalian matriks tidak komutatif, sehingga \(W^{UK}\) tidak bisa diserap; key semua token lama harus dihitung ulang setiap langkah ("significantly hinder the inference efficiency"). Solusi DeepSeek-V2: tambahkan query RoPE per head \(\mathbf{q}^R_{t,i}\) dan **satu key RoPE bersama** \(\mathbf{k}^R_t = \mathrm{RoPE}(W^{KR}\mathbf{h}_t) \in \mathbb{R}^{d_h^R}\), lalu
$$ \mathbf{q}_{t,i} = [\mathbf{q}^C_{t,i};\, \mathbf{q}^R_{t,i}], \quad \mathbf{k}_{t,i} = [\mathbf{k}^C_{t,i};\, \mathbf{k}^R_t], \quad \mathbf{o}_{t,i} = \sum_{j\le t}\operatorname{softmax}_j\!\Big(\frac{\mathbf{q}_{t,i}^{\top}\mathbf{k}_{j,i}}{\sqrt{d_h + d_h^R}}\Big)\mathbf{v}^C_{j,i}. $$
Key RoPE bersama ikut disimpan: total \((d_c + d_h^R)\, l\) elemen per token.

**Hitungan wajib: laten vs K dan V penuh.** DeepSeek-V2 Tabel 1 (elemen per token): MHA \(2 n_h d_h l\); GQA \(2 n_g d_h l\); MQA \(2 d_h l\); MLA \((d_c + d_h^R) l \approx \tfrac{9}{2} d_h l\), karena \(d_c = 4 d_h\) dan \(d_h^R = d_h/2\) ("equal to GQA with only 2.25 groups"). Dengan angka config DeepSeek-V3 (L = 61, 128 head, \(d_c\) = 512, \(d_h^R\) = 64, K konten 128 + RoPE 64 = 192, V 128):
- MLA: \(61 \times 576 \times 2 = 70.272\) byte = 68,6 KiB per token.
- MHA berdimensi sama: \(61 \times 128 \times (192 + 128) \times 2 = 4.997.120\) byte = 4,77 MiB per token. Rasio 71×.
- Catatan pramuka S2 §3C menulis "≈ 3,8 MiB" karena memakai 128 dimensi untuk K; dengan \(d_{qk}\) = 192 yang benar 4,77 MiB.
- Pada 131.072 token: MLA 8,58 GiB vs MHA-setara ±610 GiB.

**Klaim dari paper.** Abstrak DeepSeek-V2 (236B total, 21B aktif, konteks 128K, 8,1T token): dibanding DeepSeek 67B, "saves 42.5% of training costs, reduces the KV cache by 93.3%, and boosts the maximum generation throughput to 5.76 times". Tabel 9 (MoE kecil ±16B, 1,33T token; MoE besar ±250B, 420B token): cache per token 110,6K vs 15,6K elemen (kecil) dan 860,2K vs 34,6K (besar) untuk MHA vs MLA; MLA lebih baik di BBH (37,9 → 39,0; 46,6 → 50,7), MMLU (48,7 → 50,0; 57,5 → 59,0), CMMLU, dan C-Eval besar (C-Eval kecil turun 51,6 → 50,9). Ini klaim vendor pada model mereka sendiri.

**Konfigurasi MLA dari config resmi** (24 Des 2026; sidecar `mla_konfig`): DeepSeek-V2 (60 layer, 128 head), DeepSeek-V2-Lite (27, 16, tanpa `q_lora_rank`), DeepSeek-V3 (61, 128), Kimi K2 (61, 64), Kimi K3 (24 layer full-attention gaya MLA, `mla_use_nope` true), GLM-5.4 (78, 64, \(d_{nope}\) 192, \(d_v\) 256), Mistral Large 4 (72, 64, \(d_{nope}\) 64, tanpa `q_lora_rank`). Semuanya `kv_lora_rank` 512 dan `qk_rope_head_dim` 64; GLM-5.4 dan Mistral Large 4 menggabungkannya dengan `indexed_attention` (bahan M18).

**Uji sendiri: K dan V nyata jauh dari acak** `[dijalankan]` (stories260K, 256 token greedy dari "Once upon a time", SVD tanpa centering; sidecar `kv_lowrank_260k`):
| Layer | rank 90% / 99% energi K pra-RoPE | K pasca-RoPE | V | matriks Gauss acak 256 × 64 |
|---|---|---|---|---|
| 0 | 1 / 7 | 4 / 16 | 16 / 27 | 49 / 62 |
| 2 | 1 / 9 | 4 / 17 | 17 / 27 | 49 / 62 |
| 4 | 1 / 10 | 4 / 18 | 19 / 29 | 49 / 62 |
Galat relatif keluaran attention layer itu (\(\lVert O_r - O\rVert_F / \lVert O\rVert_F\)) bila hanya K atau hanya V yang dimampatkan ke rank r (dari 32):
| Mode | r = 4 | 8 | 16 | 24 |
|---|---|---|---|---|
| K pra-RoPE, layer 0 / 2 / 4 | 0,31 / 0,52 / 0,45 | 0,23 / 0,52 / 0,34 | 0,13 / 0,19 / 0,20 | 0,08 / 0,13 / 0,13 |
| K pasca-RoPE, layer 0 / 2 / 4 | 1,05 / 0,91 / 0,80 | 0,78 / 0,86 / 0,74 | 0,64 / 0,78 / 0,55 | 0,56 / 0,58 / 0,41 |
| V, layer 0 / 2 / 4 | 0,74 / 0,79 / 0,77 | 0,55 / 0,61 / 0,62 | 0,28 / 0,34 / 0,38 | 0,12 / 0,14 / 0,20 |
Bacaan: (1) K jauh lebih "low-rank" daripada matriks acak; (2) RoPE menyebar energi K sehingga pemampatan **sesudah** RoPE jauh lebih merusak, inilah alasan jalur posisi dipisah; (3) di model 260K, V kurang bisa dimampatkan daripada K. Batas: model sangat kecil (\(d_h\) = 8), SVD pasca-latih; MLA sungguhan melatih proyeksinya dari awal. Konversi pasca-latih ke MLA (TransMLA, arXiv 2502.07864; MHA2MLA, arXiv 2502.14837) memerlukan fine-tuning untuk memulihkan kualitas (judul dan tanggal dicek; isi tidak dirangkum di sini).

**Miskonsepsi.** "MLA mengurangi FLOPs." Tidak otomatis: absorpsi memindahkan hitungan ke ruang laten berdimensi \(d_c\) per head, dan proyeksi naik tetap ada saat prefill. Yang pasti mengecil adalah cache dan byte yang dibaca per langkah decode.

### 2.5 FlashAttention (`s-flash`)

**Intuisi.** Attention standar menulis matriks skor T × T ke memori besar yang lambat, membacanya lagi untuk softmax, menulis hasil softmax, lalu membacanya lagi untuk dikalikan V. FlashAttention memotong Q, K, V menjadi ubin kecil yang muat di memori kecil yang cepat, menghitung skor, softmax, dan perkalian dengan V **di tempat**, lalu hanya menulis keluaran akhirnya. Kuncinya: softmax bisa dihitung **bertahap** tanpa melihat seluruh baris sekaligus.

**Hierarki memori (paper FlashAttention, A100):** HBM 40–80 GB dengan bandwidth 1,5–2,0 TB/s; SRAM on-chip 192 KB per SM × 108 SM dengan bandwidth ±19 TB/s. SRAM "an order of magnitude faster than HBM but many orders of magnitude smaller in size".

**Softmax daring: penurunan.** Satu baris skor \(s_1,\dots,s_N\) dipecah menjadi blok. Simpan tiga statistik berjalan: maksimum \(m\), penyebut \(\ell = \sum e^{s_j - m}\), dan pembilang keluaran \(\mathbf{o} = \sum e^{s_j - m}\mathbf{v}_j\). Saat blok baru dengan skor \(s^{(b)}\) datang:
$$ m' = \max\big(m,\ \max_j s^{(b)}_j\big), \quad \alpha = e^{m - m'}, \quad \ell' = \alpha\,\ell + \sum_j e^{s^{(b)}_j - m'}, \quad \mathbf{o}' = \alpha\,\mathbf{o} + \sum_j e^{s^{(b)}_j - m'}\mathbf{v}_j. $$
Setelah blok terakhir: keluaran \(= \mathbf{o}/\ell\). Mengapa benar: setiap suku lama yang disimpan relatif terhadap \(m\) dikalikan \(e^{m-m'}\) menjadi relatif terhadap \(m'\); hasil akhirnya sama dengan \(\sum_j e^{s_j - m_{\max}}\mathbf{v}_j / \sum_j e^{s_j - m_{\max}}\), yaitu softmax yang dikurangi maksimum (stabil). Teknik penyebut daring berasal dari Milakov & Gimelshein (2018, arXiv 1805.02867).

**Contoh angka dua blok (wajib)** `[dijalankan]`: skor [1, 3, 2, 5]; value [1, 0], [0, 1], [1, 1], [2, 0].
| Langkah | m | α | \(e^{s-m}\) blok | ℓ | o (belum dinormalkan) |
|---|---|---|---|---|---|
| Blok 1 = [1, 3] | 3 | — | [0,135335; 1] | 1,135335 | [0,135335; 1] |
| Blok 2 = [2, 5] | 5 | \(e^{-2}\) = 0,135335 | [0,049787; 1] | 0,135335 · 1,135335 + 1,049787 = 1,203438 | [2,068103; 0,185122] |
Keluaran = o / ℓ = **[1,718495; 0,153828]**. Softmax penuh: [0,015219; 0,112457; 0,041371; 0,830953] → keluaran yang sama.

**Algoritma (gaya FlashAttention-2: blok baris di luar).**
```text
untuk setiap blok baris Q_i (Br baris):
    m = -inf (Br), l = 0 (Br), O_i = 0 (Br x d)
    untuk setiap blok kolom K_j, V_j (Bc baris):
        bila causal dan blok j seluruhnya di kanan diagonal: lewati
        S = Q_i K_j^T / sqrt(d)            # Br x Bc, hanya di SRAM
        (bila causal: S[r,c] = -inf untuk kolom > baris)
        m_baru = max(m, max_baris(S)); P = exp(S - m_baru)
        l = exp(m - m_baru) * l + jumlah_baris(P)
        O_i = exp(m - m_baru) * O_i + P V_j ; m = m_baru
    O_i = O_i / l ; simpan juga logsumexp m + log l untuk backward
```
FlashAttention-1 memakai urutan loop terbalik (blok K/V di luar); FlashAttention-2 menukarnya dan mengurangi operasi non-matmul.

**Kompleksitas IO (Teorema 2 paper):** standar \(\Theta(Nd + N^2)\) akses HBM; FlashAttention \(\Theta(N^2 d^2 M^{-1})\) dengan M ukuran SRAM (\(d \le M \le Nd\)). Untuk d = 64–128 dan M ±100 KB, \(d^2\) jauh lebih kecil dari M. Backward menghitung ulang S dan P dari Q, K, V dan statistik softmax yang disimpan, sehingga hanya butuh memori ekstra \(O(N)\). Gambar 2 paper (GPT-2 medium, T = 1.024, d = 64, 16 head, batch 64, A100): GFLOPs 66,6 → 75,2, HBM R/W 40,3 → 4,4 GB, runtime 41,7 → 7,3 ms. **FLOPs naik, waktu turun 5,7×**: bukti bahwa yang mahal adalah memindahkan byte.

**Klaim paper:** BERT-large (T = 512) 15% lebih cepat dari rekor MLPerf 1.1; GPT-2 (T = 1K) 3× lebih cepat dari HuggingFace/Megatron-LM; long-range arena 2,4×; konteks lebih panjang memberi perplexity GPT-2 0,7 lebih baik. Generasi berikutnya: FlashAttention-2 (Dao, Juli 2023) ±2× FA1, mencapai 50–73% FLOPs/s teoretis A100 (FA1: 25–40%) dan sampai 225 TFLOPs/s per A100 (72% model FLOPs utilization) saat melatih model gaya GPT; FlashAttention-3 (Shah dkk., Juli 2024) untuk H100: 1,5–2,0× dengan FP16 sampai 740 TFLOPs/s (75% utilisasi); FlashAttention-4 (Zadouri dkk., arXiv 2603.05451, 5 Maret 2026) untuk Blackwell: sampai 1,3× cuDNN 9.13 dan 2,7× Triton di B200 BF16, sampai 1.613 TFLOPs/s (71% utilisasi), ditulis dalam CuTe-DSL. Sejalan tetapi berbeda: Rabe & Staats (Desember 2021, arXiv 2112.05682) membuktikan attention tidak butuh memori \(O(n^2)\).

**Di PyTorch terpasang** `[dijalankan]` (torch 2.16.0+cpu): `F.scaled_dot_product_attention` memilih backend otomatis; di CPU backend `FLASH_ATTENTION` dan `MATH` jalan, `EFFICIENT_ATTENTION`, `CUDNN_ATTENTION`, `OVERRIDEABLE` gagal ("No viable backend"). Pada T = 2.048, d = 64, 8 head, causal: FLASH 70,7 ms vs MATH 211,3 ms per panggilan (4 thread). `torch.nn.attention.list_flash_attention_impls()` mengembalikan `['FA3', 'FA4']` (implementasi GPU yang bisa didaftarkan dan diaktifkan, beta).

**Miskonsepsi wajib.** "FlashAttention adalah attention pendekatan." Paper menyebutnya "exact attention algorithm"; lab membuktikan selisihnya ≤ 2,2·10⁻¹⁶ (float64) dan ≤ 1,3·10⁻⁷ (float32). Yang pendekatan adalah **block-sparse** FlashAttention, ekstensi terpisah di paper yang sama.

### 2.6 Sliding window lokal–global (`s-sliding-window`)

**Intuisi.** Setiap token hanya membaca W tetangga terakhir. Seperti estafet: informasi dari jauh tetap bisa sampai lewat beberapa layer, tetapi tiap layer hanya bisa melompat sejauh jendelanya. Menyisipkan layer global sesekali memberi "jalan tol".

**Definisi.** Mask jendela (konvensi transformers 5.27.1, `sliding_window_overlay`): key j boleh dilihat query i bila \(j \le i\) dan \(j > i - W\), jadi tepat W key termasuk dirinya. Cache layer lokal cukup menyimpan W − 1 token lama (`DynamicSlidingWindowLayer` menyimpan `sliding_window - 1`, terukur shape (1, 2, 15, 8) untuk W = 16). Paper Mistral memakai rumusan "posisi antara i − W dan i" (W + 1 posisi). Selisih satu ini harus ditulis jelas di halaman.

**Jangkauan efektif setelah L layer (wajib).** Satu layer lokal menggeser informasi paling jauh W − 1 posisi. Komposisi L layer: posisi i di layer L bergantung pada posisi \(\ge i - L(W-1)\) di input:
$$ R(L, W) = L\,(W - 1) \quad\text{(konvensi transformers)}, \qquad R \approx L \cdot W \quad\text{(paper Mistral)}. $$
Contoh: L = 32, W = 4.096 → 131.040 (konvensi transformers) vs "approximately 131K" (paper). L = 5, W = 4 → 15. Satu layer global saja membuat jangkauan seluruh prefiks. Kata "teoretis" penting: jalur sepanjang itu ada, tetapi tidak menjamin model memakainya.

**Ukuran cache.** Layer lokal: \(\min(T, W)\) token; layer global: T token. Mistral 7B v0.1 (semua 32 layer lokal, W = 4.096): pada 32K token cache 8× lebih kecil ("reduces the cache memory usage by 8x, without impacting the model quality"), dengan **rolling buffer**: token i disimpan di slot \(i \bmod W\).

**Pola dari config resmi (deliverable 4; sidecar `sliding_presets`):**
| Model | W | Pola | Bukti |
|---|---|---|---|
| Mistral 7B v0.1 | 4.096 | semua lokal (32 layer) | config `sliding_window` 4096; v0.3: `null` |
| Gemma 2 9B | 4.096 | 1:1, mulai lokal (21 + 21) | `layer_types`; paper: global span 8.192 |
| Gemma 3 4B / 27B | 1.024 | 5:1 mulai lokal (34 layer: global 5, 11, …, 29; 62 layer: 10 global) | `sliding_window_pattern` 6; paper "5 local layers for every global layer" |
| Gemma 4 31B | 1.024 | 50 lokal + 10 global (5:1); layer global 4 KV head × 512 dim | `layer_types`, `num_global_key_value_heads`, `global_head_dim` |
| Gemma 4 E2B | 512 | 28 lokal + 7 global (4:1); 20 layer terakhir memakai ulang KV | `num_kv_shared_layers` 20 |
| gpt-oss-20b / 120b | 128 | 1:1 mulai lokal (12 + 12; 18 + 18) | config; model card "alternate between banded window and fully dense patterns … bandwidth is 128 tokens" |

**Bukti kualitas bersumber.** Gemma 3 §5: rasio lokal:global 1:1 vs 5:1 memberi "minimal impact on perplexity"; jendela bisa dikecilkan "without impacting perplexity"; konfigurasi global-only memakan overhead memori KV 60% pada konteks 32K, turun ke < 15% dengan 1:3 dan W = 1.024. Gemma 2 Tabel 10 (9B): mengganti jendela saat inferensi 4.096 / 2.048 / 1.024 → perplexity 1,63 / 1,63 / 1,64.

**Varian lain yang terlihat di config:** Llama 4 Scout punya `attention_chunk_size` 8192 (attention per potongan tetap, bukan jendela bergeser) dan `no_rope_layers` berpola [1, 1, 1, 0] (mirror unsloth; repo resmi gated). Longformer (2020) menggabungkan jendela lokal dengan atensi global "task motivated" pada token tertentu dan varian dilated; pola global-per-token dan dilated tidak terlihat di config decoder 2025–2026.

**Miskonsepsi wajib.** "Sliding window membuat model buta terhadap token jauh." Kedalaman memperluas jangkauan (L(W − 1)), dan layer global berselang memberi akses langsung. Yang benar: akses ke token jauh menjadi tidak langsung atau terbatas pada layer global, dan kualitas mengambil fakta jauh harus diuji, bukan diasumsikan.

### 2.7 Attention sink (`s-attention-sink`)

**Fenomena.** Banyak head menaruh sebagian besar attention-nya pada token pertama, walau token itu tidak bermakna. Xiao dkk. (2023) menamainya **attention sink**: "strong attention scores towards initial tokens as a 'sink' even if they are not semantically important".

**Pengukuran sendiri pada GPT-2 small** `[dijalankan]` (aset `gpt2-attn`, 16 kalimat dengan `<|endoftext|>` di depan; porsi = rata-rata \(A_{i,0}\) untuk query \(i \ge 1\); sidecar `sink_gpt2`):
- Rata-rata semua 144 head: **0,606** (dari nilai uint8 aset: 0,606; selisih ≤ 0,0005). Baseline bila attention seragam: 0,169. Query \(i \ge 4\) saja: 0,553.
- Per layer (rata-rata 12 head, uint8): 0,282; 0,406; 0,343; 0,503; 0,554; 0,709; 0,690; 0,793; 0,735; 0,816; 0,790; 0,653. Sink menguat di layer tengah–akhir.
- 102 dari 144 head > 0,5; 35 head > 0,8.
- **Tanpa BOS** (kalimat mentah): rata-rata 0,607; korelasi per head tinggi. Sink pindah ke token pertama apa pun isinya.
- Norma value token 0 dibagi rata-rata token lain (median 12 head, kalimat "panjang"): 0,85; 0,65; 0,40; 0,37; 0,18; 0,22; 0,11; 0,09; 0,09; 0,09; 0,12; 0,13 untuk layer 0–11. Norma residual posisi 0 ±3.000 vs ±60–250 posisi lain di layer 2–10 (sejalan FACTS: posisi 0 sampai ±3.115).

**Penjelasan (bertingkat keyakinan).**
1. *Bersumber:* softmax memaksa bobot berjumlah 1; bila sebuah head tidak menemukan apa pun yang relevan, massa harus dibuang ke suatu tempat. Token pertama terlihat oleh semua query di model causal, sehingga menjadi tempat buang yang konsisten (argumen StreamingLLM; juga "SoftMax-Off-by-One", Miller 2023).
2. *Diukur di sini:* value token sink kecil, jadi membuang massa ke sana hampir setara "tidak melakukan apa-apa" (no-op).
3. *Literatur lanjutan (judul dan tanggal dicek):* "Massive Activations in Large Language Models" (Sun dkk., arXiv 2402.17762) dan "When Attention Sink Emerges in Language Models: An Empirical View" (Gu dkk., arXiv 2410.10781). Gated attention (Qiu dkk., arXiv 2505.06708, FACTS) dilaporkan mengurangi sink.

**StreamingLLM (penerapan).** Window attention murni gagal begitu teks melewati cache: Llama-2-13B pada buku pertama PG19 (65K token) perplexity 5.158,07 dengan 0 + 1.024 token (jendela saja), pulih ke 5,40 dengan 4 token awal + 1.020 token terakhir, dan 5,60 bila 4 token awal diganti "\n". Dengan 4 token sink + jendela, Llama-2, MPT, Falcon, dan Pythia stabil sampai 4 juta token; 22,2× lebih cepat daripada jendela dengan rekomputasi. Paper juga melatih model dengan satu token sink khusus sejak pretraining.

**Sink sebagai parameter.** gpt-oss model card: "Each attention head has a learned bias in the denominator of the softmax, similar to off-by-one attention and attention sinks, which enables the attention mechanism to pay no attention to any tokens." Di transformers 5.27.1, `GptOssAttention` punya `sinks = nn.Parameter(num_attention_heads)` (terukur: `model.layers.0.self_attn.sinks` shape (8,) pada config mini). Rumusnya, dengan \(b_h\) logit sink head h:
$$ p_{ij} = \frac{e^{s_{ij}}}{e^{b_h} + \sum_{k\le i} e^{s_{ik}}}, \qquad \text{sisa} = \frac{e^{b_h}}{e^{b_h} + \sum_k e^{s_{ik}}} \text{ dibuang (tidak mengalikan value apa pun)}. $$
Implementasinya: logit sink ditempel sebagai kolom tambahan, softmax, lalu kolom itu dibuang. Contoh angka (sidecar `sink_parameter_mainan`): skor [2, 1, 0] tanpa sink → [0,6652; 0,2447; 0,0900]; b = 0 → [0,6103; 0,2245; 0,0826], sisa 0,0826; b = 3 → [0,2369; 0,0871; 0,0321], sisa 0,6439; skor [−4, −5, −6] dengan b = 0 → sisa 0,9732 (head bisa "diam"). DeepSeek-V4 di transformers 5.27.1 juga punya `sinks` per head dan meneruskannya sebagai `s_aux`.

**Miskonsepsi.** "Token pertama penting secara makna." Tanpa BOS pun sink tetap di posisi pertama; value-nya kecil. Pola ini adalah mekanisme numerik, bukan pemahaman.

### 2.8 Varian yang tidak terlihat di config flagship (`s-tak-diadopsi`)

**Himpunan yang dicek (24 Des 2026):** config resmi atau mirror GPT-2, Llama 2 7B, Llama 3.1 8B, Llama 4 Scout (mirror), Qwen3-8B, Qwen3-235B-A22B, Qwen4-35B-A3B, Mistral 7B v0.1/v0.3, Mistral Large 4, SmolLM2-135M, Gemma 2/3/4, gpt-oss-20b/120b, DeepSeek-V2/V2-Lite/V3/V4-Flash, Kimi K2/K3, GLM-5.4, MiniMax-M3, nanowhale-100m.

**Tidak terlihat sebagai field atau kelas attention di himpunan itu:**
| Varian | Sumber (dicek) | Catatan |
|---|---|---|
| ALiBi | Press dkk., arXiv 2108.12409 (Agustus 2021) | dipakai model 2022–2023 di luar himpunan ini; tidak ada di config 2025–2026 yang dicek (posisi: M11) |
| Differential attention | Ye dkk., arXiv 2410.05258 (Oktober 2024) | tidak ada field-nya |
| Linformer, Performer, Reformer (LSH) | arXiv 2006.04768, 2009.14794, 2001.04451 (2020) | aproksimasi kernel/proyeksi/hashing; linear attention yang **terlihat** adalah keluarga delta rule (M18), bukan ini |
| Sparse Transformer pola tetap | Child dkk., arXiv 1904.10509 (April 2019) | turunannya terlihat: gpt-oss mengutip GPT-3 untuk pola banded berselang |
| Token global Longformer, jendela dilated | Beltagy dkk., arXiv 2004.05150 | hanya jendela polos yang terlihat |
| Cross-layer attention (CLA) | Brandon dkk., arXiv 2405.12981 (Mei 2024) | gagasan berbagi KV antar-layer **terlihat** dalam bentuk lain: Gemma 4 E2B `num_kv_shared_layers` 20 |

**Batas kesimpulan (wajib ditulis di kotak):**
1. "Tidak terlihat" berarti tidak ada field atau kelas yang menyatakannya di config dan kode inferensi yang dirilis, bukan bukti tidak berguna.
2. Model tertutup (GPT-6.x, Claude, Gemini) tidak merilis config: tentang mereka kita **tidak tahu**.
3. Kernel dan detail serving (FlashAttention, paged KV) tidak tampak di config sama sekali, padahal dipakai luas.
4. Nama field berbeda antar vendor; varian bisa tersembunyi di nama generik (`indexed_attention`, `attention_k_eq_v`). Baca kodenya sebelum menyimpulkan.
5. Himpunan contoh kecil dan bias ke model terbuka besar.

## 3. Detail arsitektur & layer

### 3.1 Field attention di config resmi (24 Des 2026)

| Model (repo) | L | Q head | KV head | \(d_h\) | Field khusus |
|---|---|---|---|---|---|
| GPT-2 (`openai-community/gpt2`) | 12 | 12 | 12 (MHA, tanpa field) | 64 | `n_positions` 1024 |
| stories260K (`karpathy/tinyllamas`, header .bin) | 5 | 8 | 4 | 8 | `seq_len` 512 |
| Llama 3.1 8B (mirror `unsloth/Meta-Llama-3.1-8B`) | 32 | 32 | 8 | 128 | `max_position_embeddings` 131072 |
| Qwen3-8B (`Qwen/Qwen3-8B`) | 36 | 32 | 8 | 128 | `use_sliding_window` false, `max_window_layers` 36 |
| Mistral 7B v0.1 | 32 | 32 | 8 | 128 | `sliding_window` 4096 |
| Gemma 4 31B (`google/gemma-4-31B-it`) | 60 | 32 | 16 lokal / 4 global | 256 lokal / 512 global | `attention_k_eq_v` true, `layer_types` |
| gpt-oss-20b (`openai/gpt-oss-20b`) | 24 | 64 | 8 | 64 | `sliding_window` 128, `layer_types` berselang |
| DeepSeek-V3 (`deepseek-ai/DeepSeek-V3`) | 61 | 128 | (MLA) | 128 + 64 | `kv_lora_rank` 512, `q_lora_rank` 1536 |
| nanowhale-100m (`HuggingFaceTB/nanowhale-100m`) | 8 | 8 | 1 (K = V) | 96 (RoPE 32) | `q_lora_rank` 160, `o_lora_rank` 80, `o_groups` 2, `sliding_window` 128, `compress_ratios` semua 0 |

### 3.2 Layer demi layer: tiga desain attention

**Llama 3.1 8B (GQA), satu layer, input (B, T, 4096):**
| Nama | Operasi | Hyperparameter | Shape keluaran | Parameter |
|---|---|---|---|---|
| `q_proj` | Linear | 4096 → 32 × 128 | (B, 32, T, 128) | 16.777.216 |
| `k_proj` | Linear | 4096 → 8 × 128 | (B, 8, T, 128) | 4.194.304 |
| `v_proj` | Linear | 4096 → 8 × 128 | (B, 8, T, 128) | 4.194.304 |
| RoPE | rotasi Q, K | θ 500.000 (`llama3`) | sama | 0 |
| cache | simpan K, V | per token 2 × 8 × 128 | (B, 8, T_total, 128) × 2 | 0 |
| SDPA (GQA) | head h ↔ KV head h // 4 | `enable_gqa=True` | (B, 32, T, 128) | 0 |
| `o_proj` | Linear | 4096 → 4096 | (B, T, 4096) | 16.777.216 |
| Total | | | | 41.943.040 |

**DeepSeek-V3 (MLA), satu layer, input (B, T, 7168)** (dihitung dari config; nama modul transformers 5.27.1):
| Nama | Operasi | Hyperparameter | Shape keluaran | Parameter |
|---|---|---|---|---|
| `q_a_proj` + `q_a_layernorm` | Linear + RMSNorm | 7168 → 1536 | (B, T, 1536) | 11.010.048 + 1.536 |
| `q_b_proj` | Linear | 1536 → 128 × 192 | (B, 128, T, 128 + 64) | 37.748.736 |
| `kv_a_proj_with_mqa` | Linear | 7168 → 512 + 64 | laten (B, 1, T, 512) + k_rot (B, 1, T, 64) | 4.128.768 |
| `kv_a_layernorm` | RMSNorm | 512 | (B, 1, T, 512) | 512 |
| cache | **laten + k_rot** | 576 elemen per token | (B, 1, T, 512) dan (B, 1, T, 64) | 0 |
| `kv_b_proj` | Linear | 512 → 128 × (128 + 128) | K konten dan V per head | 16.777.216 |
| `o_proj` | Linear | 128 × 128 → 7168 | (B, T, 7168) | 117.440.512 |
| Total | | | | 187.107.328 |

**stories260K (GQA 8/4), satu layer:** `wq` 64 → 64 (4.096), `wk` 64 → 32 (2.048), `wv` 64 → 32 (2.048), `wo` 64 → 64 (4.096); total 12.288; lima layer 61.440 dari 260.032 parameter. Cache per token per layer 2 × 4 × 8 = 64 elemen (fp32 256 byte).

**gpt-oss-20b, satu layer:** q 2880 → 4096 (+ bias), k dan v 2880 → 512 (+ bias), o 4096 → 2880 (+ bias), `sinks` 64 → 26.550.144 parameter (dihitung; sesuai catatan S2 "64 parameter ekstra per layer = 1 per head").

### 3.3 Struktur data cache di transformers 5.27.1 (terukur)

| Kasus | Kelas layer cache | Shape keys / values |
|---|---|---|
| attention penuh | `DynamicLayer` | (B, n_kv, T, d_h) dua tensor |
| layer jendela (W) | `DynamicSlidingWindowLayer` | (B, n_kv, min(T, W − 1), d_h) |
| `StaticCache` | `StaticLayer` | (B, n_kv, max_cache_len, d_h), dipesan di awal |
| DeepSeek-V3 (MLA) | `DynamicLayer` | keys = laten (B, 1, T, 512); values = k_rot (B, 1, T, 64) |
| Gemma 4, layer global `attention_k_eq_v` | `DynamicLayer` | tetap dua tensor (K ber-RoPE dan ber-norm, V hanya ber-norm) |
| Gemma 4 E2B, layer berbagi KV | `DummyLayer` | tidak menyimpan apa pun |
| DeepSeek-V4 / nanowhale (K = V) | `DynamicSlidingWindowLayer` | dua tensor berisi sama (`torch.equal` True, objek berbeda) |

## 4. Kode terverifikasi & referensi fungsi

Versi: torch 2.16.0+cpu, transformers 5.27.1, numpy 2.5.5 (venv kursus, 24 Des 2026).

### 4.1 Kartu fungsi `transformers.DynamicCache`

```python
DynamicCache(ddp_cache_data=None, config=None, offloading=False, offload_only_non_sliding=False)
```
| Parameter | Tipe | Default | Arti |
|---|---|---|---|
| `ddp_cache_data` | `Iterable[tuple[Tensor | None, ...]] | None` | `None` | isi awal (dari `torch.distributed`); harus argumen pertama |
| `config` | `PreTrainedConfig | None` | `None` | bila diberikan, layer jendela/hibrida dikenali → cache layer lokal dibatasi W − 1 token |
| `offloading` | `bool` | `False` | pindahkan layer ke CPU untuk hemat memori GPU |
| `offload_only_non_sliding` | `bool` | `False` | bila offloading, hanya layer non-jendela |

- **Isi:** `cache.layers[i].keys`, `.values` berbentuk `(batch, num_kv_heads, seq_len, head_dim)`. Metode: `update(key_states, value_states, layer_idx, *args, **kwargs) -> (keys, values)`, `get_seq_length(layer_idx=0) -> int`, `get_mask_sizes(query_length, layer_idx)`, `crop(tokens_to_remove)`, `reset()`, `reorder_cache(beam_idx)`, `batch_repeat_interleave(repeats)`, `offload(layer_idx, only_non_sliding=True)`, `prefetch(...)`, `early_initialization(batch_size, num_heads, head_dim, dtype, device)`.
- **Return/shape:** `model(input_ids, cache=cache, use_cache=True).cache` adalah objek yang sama, sudah terisi.
- **Jebakan:** (1) argumen bernama `cache`, bukan `past_key_values` (alias deprecated sampai 5.40.0); field keluaran `.cache`. (2) `DynamicCache()` **tanpa** `config` pada model berjendela menyimpan semua token: terukur `DynamicLayer (1, 2, 40, 8)` vs `DynamicSlidingWindowLayer (1, 2, 7, 8)` dengan config (W = 8, T = 40); keluaran tetap benar karena mask, hanya boros memori. (3) Untuk MLA, "keys" berisi laten dan "values" berisi kunci RoPE: jangan menghitung memori dengan rumus K/V biasa. (4) Default model generatif: bila `use_cache=True` tanpa objek cache, model membuat `DynamicCache` dengan config-nya.
- Dokumentasi: https://huggingface.co/docs/transformers/en/cache_explanation (signature di atas dari `inspect.signature` versi terpasang).

### 4.2 Kartu fungsi `transformers.StaticCache`

```python
StaticCache(config, max_cache_len, offloading=False, offload_only_non_sliding=True, **kwargs)
```
| Parameter | Tipe | Default | Arti |
|---|---|---|---|
| `config` | `PreTrainedConfig` | wajib | dipakai untuk mendeteksi layer jendela/hibrida |
| `max_cache_len` | `int` | wajib | jumlah token maksimum yang dipesan |
| `offloading` | `bool` | `False` | offload ke CPU |
| `offload_only_non_sliding` | `bool` | `True` | offload hanya layer non-jendela |

- **Tujuan:** shape tetap untuk `torch.compile` dan `torch.export`. Memori dipesan penuh: terukur 327.680 byte untuk `max_cache_len=512` (5 layer × 2 × 4 × 8 × 512 × 2 byte bf16) walau baru 100 token terisi; `get_seq_length()` mengembalikan `tensor(100)`.
- **Jebakan:** `max_cache_len` harus ≥ prompt + token baru; memori tidak "tumbuh" sehingga ukuran salah langsung boros atau gagal. Pada Windows tanpa MSVC, `torch.compile` default gagal (FACTS), jadi manfaat kecepatan StaticCache tidak bisa didemokan di mesin pembuat.

### 4.3 Kartu fungsi `torch.nn.attention.sdpa_kernel`

```python
torch.nn.attention.sdpa_kernel(backends: list[SDPBackend] | SDPBackend, set_priority: bool = False)
```
| Parameter | Tipe | Default | Arti |
|---|---|---|---|
| `backends` | `SDPBackend` atau daftarnya | wajib | backend yang diizinkan di dalam blok `with` |
| `set_priority` | `bool` | `False` | bila True, urutan daftar = urutan prioritas |

- **Enum `SDPBackend`** (terpasang): `ERROR` −1, `MATH` 0, `FLASH_ATTENTION` 1 (CUDA default memakai FlashAttention-2), `EFFICIENT_ATTENTION` 2 (memory-efficient, xFormers), `CUDNN_ATTENTION` 3, `OVERRIDEABLE` 4.
- **Return:** context manager; setelah keluar, status flag sebelumnya dipulihkan.
- **Fungsi yang dipengaruhi:** `F.scaled_dot_product_attention(query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False, scale=None, enable_gqa=False)` (FACTS R10). `enable_gqa=True` menerima K/V dengan head lebih sedikit; terukur jalan di CPU pada `MATH` dan `FLASH_ATTENTION`, selisih vs `repeat_interleave` ≤ 3·10⁻⁷.
- **Jebakan:** (1) di CPU hanya `MATH` dan `FLASH_ATTENTION` yang tersedia; memaksa backend lain → `RuntimeError: No viable backend for scaled_dot_product_attention was found`. (2) Docstring menandai fungsi ini **beta**. (3) Backend FLASH tidak mendukung `output_attentions`; untuk peta attention di HF pakai `attn_implementation="eager"` (FACTS). (4) API baru di 2.16: `list_flash_attention_impls()` → `['FA3', 'FA4']`, `activate_flash_attention_impl(impl)`, `restore_flash_attention_impl()`, `register_flash_attention_impl(impl, *, register_fn)`; untuk GPU, tidak bisa diuji di sini.
- Dokumentasi: https://docs.pytorch.org/docs/stable/generated/torch.nn.attention.sdpa_kernel.html (signature dari introspeksi).

### 4.4 Kartu config: `num_key_value_heads` dan `sliding_window`

| Field | Tipe | Default di kelas config 5.27.1 | Arti | Jebakan |
|---|---|---|---|---|
| `num_key_value_heads` | int | `LlamaConfig`: `None` → = `num_attention_heads` (MHA); `MistralConfig` 8; `GptOssConfig` 8 | jumlah KV head; harus membagi `num_attention_heads` | GPT-2 tidak punya field ini; Gemma 4 punya pasangan `num_global_key_value_heads` untuk layer global; MLA (`kv_lora_rank`) membuat field ini tidak menentukan ukuran cache (DeepSeek-V3 menulis 128) |
| `sliding_window` | int atau null | `MistralConfig` 4096; `Gemma2Config` 4096; `Gemma3TextConfig` 4096; `GptOssConfig` 128; `Qwen3Config` None (`use_sliding_window` False) | lebar jendela layer lokal (termasuk token sendiri) | hanya berlaku pada layer yang `layer_types`-nya `sliding_attention`; config Gemma 3 resmi masih memuat `sliding_window_pattern` 6 yang oleh 5.27.1 diubah menjadi `layer_types`; Qwen menulis `sliding_window` tetapi mematikannya |

### 4.5 Kode: prototipe `attention_variants` dan uji kesetaraan `[dijalankan]`

```python
def sliding_window_mask(T_q, T_k, window, device=None):
    """True = boleh dilihat. Query ke-i (posisi absolut T_k-T_q+i) melihat key j bila 0 <= pos_i - j < window."""
    pos_q = torch.arange(T_k - T_q, T_k, device=device)[:, None]
    pos_k = torch.arange(T_k, device=device)[None, :]
    d = pos_q - pos_k
    return (d >= 0) & (d < window if window is not None else torch.ones_like(d, dtype=torch.bool))

class VariantAttention(nn.Module):
    """n_kv_head: n_head = MHA, 1 = MQA, di antaranya = GQA. window=None = attention penuh (causal)."""
    def __init__(self, d, n_head, n_kv_head=None, window=None):
        super().__init__()
        self.h, self.k = n_head, (n_kv_head or n_head); self.hd = d // n_head; self.window = window
        assert self.h % self.k == 0
        self.c_attn = nn.Linear(d, (self.h + 2 * self.k) * self.hd, bias=False)
        self.c_proj = nn.Linear(d, d, bias=False)
    def forward(self, x, cache=None):
        B, T, C = x.shape
        q, k, v = self.c_attn(x).split([self.h * self.hd, self.k * self.hd, self.k * self.hd], -1)
        q = q.view(B, T, self.h, self.hd).transpose(1, 2)
        k = k.view(B, T, self.k, self.hd).transpose(1, 2); v = v.view(B, T, self.k, self.hd).transpose(1, 2)
        if cache is not None:                                  # cache bergulir: simpan maksimal W-1 token
            if "k" in cache: k, v = torch.cat([cache["k"], k], 2), torch.cat([cache["v"], v], 2)
            keep = k.size(2) if self.window is None else min(k.size(2), self.window - 1)
            cache["k"], cache["v"] = k[:, :, -keep:], v[:, :, -keep:]
        mask = sliding_window_mask(T, k.size(2), self.window, x.device)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, enable_gqa=(self.k != self.h))
        return self.c_proj(y.transpose(1, 2).reshape(B, T, C))
```
Uji (d = 64, H = 8, T = 12, plus `MiniMLA` tanpa RoPE dengan \(d_c\) = 16 untuk trik absorpsi), keluaran nyata:
```text
uji 1  GQA(n_kv=H) vs MHA causal: max|Δ| = 0.0
uji 2  SWA(W=T) vs penuh: max|Δ| = 0.0
uji 3  SWA decode bergulir (W=4) vs forward penuh: max|Δ| = 2.384185791015625e-07 | token di cache: 3
uji 4  n_kv=8: elemen cache/token/layer = 128
uji 4  n_kv=4: elemen cache/token/layer = 64
uji 4  n_kv=2: elemen cache/token/layer = 32
uji 4  n_kv=1: elemen cache/token/layer = 16
uji 5  MLA skor naif vs absorb: max|Δ| = 1.4901161193847656e-07 | cache laten/token = 16 vs MHA 128
```
Catatan: uji 3 membuktikan cache bergulir W − 1 benar karena query saat decode ikut menambah dirinya sendiri; selisih 2,4·10⁻⁷ adalah pembulatan float32.

### 4.6 Kode: rumus vs tensor cache nyata (`code/kv_cache_hitung.py`) `[dijalankan]`

```python
import torch
from transformers import LlamaConfig, LlamaForCausalLM, DynamicCache
T = 100; ids = torch.randint(0, 512, (1, T))
for nkv in (8, 4, 1):
    cfg = LlamaConfig(vocab_size=512, hidden_size=64, intermediate_size=172, num_hidden_layers=5,
                      num_attention_heads=8, num_key_value_heads=nkv, max_position_embeddings=512)
    model = LlamaForCausalLM(cfg).eval()                      # bobot acak: yang diukur hanya ukuran
    with torch.no_grad():
        out = model(ids, cache=DynamicCache(config=cfg), use_cache=True)
    nbytes = sum(l.keys.numel() * l.keys.element_size() + l.values.numel() * l.values.element_size()
                 for l in out.cache.layers)
    print(nkv, tuple(out.cache.layers[0].keys.shape), nbytes, 2 * 5 * nkv * 8 * T * 4)
```
Keluaran: `8 (1, 8, 100, 8) 256000 256000` · `4 (1, 4, 100, 8) 128000 128000` · `1 (1, 1, 100, 8) 32000 32000`.

### 4.7 Kode: softmax daring = softmax biasa (`code/flash_blok.py`) `[dijalankan]`

```python
import numpy as np
def flash(Q, K, V, Br, Bc, causal):
    T, d = Q.shape; O = np.zeros_like(Q)
    for i0 in range(0, T, Br):
        q = Q[i0:i0+Br]; br = q.shape[0]
        m = np.full(br, -np.inf); l = np.zeros(br); acc = np.zeros((br, d))
        for j0 in range(0, T, Bc):
            if causal and j0 > i0 + br - 1: continue          # blok di kanan diagonal dilewati
            S = q @ K[j0:j0+Bc].T / np.sqrt(d)
            if causal:
                ii = np.arange(i0, i0+br)[:, None]; jj = np.arange(j0, j0+S.shape[1])[None, :]
                S = np.where(jj <= ii, S, -np.inf)
            m_new = np.maximum(m, S.max(1)); alpha = np.where(np.isfinite(m), np.exp(m - m_new), 0.0)
            P = np.exp(S - m_new[:, None])
            l = alpha * l + P.sum(1); acc = alpha[:, None] * acc + P @ V[j0:j0+Bc]; m = m_new
        O[i0:i0+Br] = acc / l[:, None]
    return O
```
Hasil terhadap attention naif (Q, K, V dari `Rng(seed)`): selisih maksimum 1,1·10⁻¹⁶ sampai 3,3·10⁻¹⁶ (float64), 5·10⁻⁸ sampai 1,3·10⁻⁷ (float32). Versi lengkap juga memanggil `F.scaled_dot_product_attention` di bawah `sdpa_kernel(SDPBackend.MATH)` dan `sdpa_kernel(SDPBackend.FLASH_ATTENTION)` dan mencetak waktu (70,7 vs 211,3 ms pada T = 2.048).

### 4.8 Kode: SVD key dan value model kecil (`code/mla_lowrank.py`) `[dijalankan]`

Inti: memuat `stories260K.bin` (header 7 int32: 64, 172, 5, 8, 4, 512, 512; lalu 260.032 float bobot + 4.096 float `freq_cis` warisan), forward numpy semantik `run.c` (RoPE pasangan bertetangga, GQA h → h // 2, SwiGLU), menangkap K pra-RoPE, K pasca-RoPE, V per layer, lalu `np.linalg.svd`. Pemeriksaan kewarasan: logit maksimum untuk ids `[1, 403, 407, 261, 378]` = 17,7994 di token 432 (p 0,9688), sama dengan FACTS. Keluaran: tabel §2.4 dan sidecar `kv_lowrank_260k`.

## 5. Angka penting & praktik industri

**Pilihan desain yang terbaca di config resmi (24 Des 2026).**
| Keputusan | Nilai tipikal | Contoh (config) |
|---|---|---|
| KV head pada model dense 7–8B | 8 (grup 4) | Llama 3.1 8B 32/8, Qwen3-8B 32/8, Mistral 7B 32/8 |
| KV head pada MoE besar bergaya GQA | 4–8 | Qwen3-235B-A22B 64/4, MiniMax-M3 64/4, gpt-oss 64/8 |
| MQA | 1 KV head | Gemma 4 E2B 8/1; DeepSeek-V4-Flash 64 head, 1 KV head, `head_dim` 512; nanowhale 8/1 |
| MLA | `kv_lora_rank` 512 + `qk_rope_head_dim` 64 | DeepSeek-V2/V3, Kimi K2/K3, GLM-5.4, Mistral Large 4 |
| Lebar jendela | 4.096 (2023–2024) → 1.024 / 512 / 128 (2025–2026) | Mistral v0.1, Gemma 2 → Gemma 3/4, Gemma 4 E2B, gpt-oss / DeepSeek-V4 |
| Rasio lokal : global | 1:1, 4:1, 5:1 | Gemma 2 dan gpt-oss; Gemma 4 E2B; Gemma 3 dan Gemma 4 31B |

**Titik impas cache = bobot** (aturan praktis, batch 1, bf16): \(T^* = \text{byte bobot} / M_{\text{token}}\). Llama 3.1 8B: 16.060.522.496 / 131.072 ≈ 122.532 token. Qwen3-8B: 16.381.470.720 / 147.456 ≈ 111.094 token. Llama 2 7B (MHA): 13.476.831.232 / 524.288 ≈ 25.705 token, jauh di bawah karena MHA. Dengan batch B, titik impas dibagi B.

**Perangkat keras (dari paper, bertanggal).** A100: HBM 40–80 GB, 1,5–2,0 TB/s; SRAM 192 KB × 108 SM, ±19 TB/s (FlashAttention, 2022). FlashAttention-3: H100 FP16 sampai 740 TFLOPs/s = 75% utilisasi (2024). FlashAttention-4: B200 BF16 sampai 1.613 TFLOPs/s = 71% (2026). Angka spesifikasi vendor lain tidak dicek di riset ini; bila builder menampilkan rasio FLOPs/bandwidth GPU tertentu, beri label "spesifikasi vendor, tanggal …".

**Byte per elemen cache.** fp32 4, bf16/fp16 2, fp8 1, 4-bit 0,5 (kuantisasi cache dibahas M38). Cache paged dan prefix caching di M39.

**Angka terukur di mesin pembuat (CPU i7-12700H, 4 thread, torch 2.16.0).** SDPA causal T = 2.048, d = 64, 8 head: FLASH 70,7 ms, MATH 211,3 ms. Unduhan `nanowhale-100m/model.safetensors` 441.507.028 byte dalam 41,2 detik (±10,7 MB/s, 24 Des 2026).

**Praktik industri yang aman ditulis.**
- Model terbuka 2024–2026 hampir semuanya memakai GQA, MQA, atau MLA; MHA murni hanya tersisa di model lama atau sangat kecil (dari tabel config §3.1 dan §2.2; aturan praktis, bukan sensus).
- Kernel attention (FlashAttention dan turunannya, cuDNN) dipilih otomatis oleh framework; di PyTorch lewat SDPA. Pengguna jarang memanggil FlashAttention langsung.
- Model berjendela memerlukan cache yang tahu jendelanya: transformers memakai `DynamicSlidingWindowLayer` bila `config` diberikan; Mistral memakai rolling buffer \(i \bmod W\).

## 6. Perkembangan terbaru 2025–2026

| Tanggal | Peristiwa | Sumber primer | Mengapa penting |
|---|---|---|---|
| Feb 2025 | TransMLA (arXiv 2502.07864) dan MHA2MLA (arXiv 2502.14837): konversi model GQA/MHA ke MLA | abstrak arXiv (judul, tanggal dicek) | MLA keluar dari keluarga DeepSeek; konversi butuh fine-tuning |
| Mar 2025 | Gemma 3 Technical Report (arXiv 2503.19786): lokal:global 5:1, W = 1.024, overhead KV 60% → < 15% | arXiv HTML §5 | bukti terukur pola lokal–global pada model rilis |
| Mei 2025 | Gated attention (Qiu dkk., arXiv 2505.06708) mengurangi attention sink; Qwen3.5 punya `attn_output_gate: true` (FACTS-RISET); config Qwen4-35B-A3B tidak menuliskan field ini (dicek 24 Des 2026; default kelas config tidak dicek) | FACTS-RISET (R10) + config.json | alternatif arsitektural untuk sink |
| Agu 2025 | gpt-oss model card (arXiv 2508.10925): GQA 64/8, banded 128 berselang dense, sink terlatih per head | arXiv HTML §2.2 | satu-satunya model terbuka besar yang menyatakan sink sebagai parameter di model card |
| 2025 | Kimi K2 memakai MLA dengan 64 head (DeepSeek-V3: 128) | config.json | MLA diadopsi vendor lain |
| 26 Jan 2026 | transformers v5; per 5.27.1 argumen cache bernama `cache`, kelas layer cache per jenis attention (jendela, terkompresi, linear, `DummyLayer` untuk berbagi KV), DeepSeek-V3 menyimpan laten | FACTS + introspeksi | kode modul harus memakai API baru |
| 5 Mar 2026 | FlashAttention-4 (arXiv 2603.05451) untuk Blackwell; CuTe-DSL | abstrak arXiv | kernel mengikuti perangkat keras baru: tensor core naik 2×, unit eksponensial tidak |
| 2026 | Gemma 4: layer global 4 KV head × 512 dim dengan `attention_k_eq_v`; E2B: MQA + `num_kv_shared_layers` 20 | config.json | berbagi K = V dan berbagi KV antar-layer muncul di model rilis |
| 2026 | DeepSeek-V4: satu KV head bersama dengan K = V (`head_dim` 512), jendela 128, sink per head, plus KV terkompresi CSA/HCA | config.json + kode transformers 5.27.1 ("Shared-KV attention with sliding-window and optional compressed KV states, plus attention sinks") | puncak tren "kecilkan cache"; mekanisme kompresi dibahas M18 |
| 2026 | Kimi K3 (MLA di 24 layer penuh), GLM-5.4 dan Mistral Large 4 (MLA + `indexed_attention`) | config.json | MLA menjadi bahan dasar attention jarang (M18) |
| 17 Des 2026 | torch 2.16.0: `torch.nn.attention.list_flash_attention_impls()` → FA3, FA4 bisa didaftarkan | introspeksi | backend FlashAttention generasi baru masuk PyTorch inti |

## 7. Spesifikasi lab interaktif

Semua lab membaca angka acuan dari sidecar `research/data/R17-efisiensi-attention.json` (kunci disebut per lab). RNG: `IMG.rng(seed)` di JavaScript = `Rng(seed)` di `project/llm_mini/rng.py` (mulberry32 + Box–Muller).

### 7.1 `lab-kalkulator-kv` — Kalkulator KV Cache (2D, kalkulator)

- **Tujuan / yang harus disadari:** pada konteks panjang cache bisa lebih besar daripada bobot; GQA, MLA, dan jendela menyerang faktor yang berbeda dalam rumus.
- **Data:** sidecar `kv_presets.rows` (18 model; tiap baris `groups` = daftar `[jumlah_layer, n_kv, d_k, d_v, W atau null]` atau `mla` = `[L, d_c, d_R]`, plus `bobot_bf16_GiB`, `ctx`, `sumber`). Varian hipotetis di `kv_varian_llama8b`.
- **Algoritma:**
```text
bytes(dtype): fp32 4 | bf16 2 | fp8 1 | int4 0.5
cache(model, T, dtype, B):
  if model.mla: return B * T * L * (d_c + d_R) * bytes
  total = 0
  for (n, kv, dk, dv, W) in model.groups:
      t = (W == null or abaikanJendela) ? T : min(T, W)
      total += n * kv * (dk + dv) * t
  return B * total * bytes
bobot = param * bytes_bobot   (default bf16; tampilkan "asumsi")
T_impas = bobot / cache(model, 1, dtype, B)    (abaikan jendela)
```
- **Kontrol:** model (dropdown 18 preset, default Llama 3.1 8B); T (slider logaritmik 256 … 1.048.576, default 131.072); dtype cache (fp32 / bf16 / fp8 / 4-bit, default bf16); batch 1–64 (default 1); tombol varian "MHA setara / GQA asli / MQA / MLA hipotetis" (hanya untuk preset GQA; mengganti `kv` atau beralih ke rumus MLA dengan \(d_c = 4 d_h\), \(d_R = d_h/2\)); toggle "abaikan jendela" untuk model berjendela; satuan GiB/GB.
- **Visual:** (1) dua batang berdampingan "bobot" vs "KV cache" dengan label angka; (2) kurva cache vs T (sumbu x log) dengan garis vertikal `max_position_embeddings` dan titik impas \(T^*\); (3) baris rumus yang menyala sesuai faktor yang diubah. Warna: bobot netral, cache aksen; varian hipotetis bergaris putus-putus dengan label "hipotetis".
- **Vektor uji** (dihitung Python):
  1. Llama 3.1 8B, T = 131.072, bf16, B = 1 → 17.179.869.184 byte = 16 GiB; bobot 14,96 GiB → cache > bobot; \(T^*\) ≈ 122.532.
  2. Llama 3.1 8B varian MHA → 64 GiB; MQA → 2 GiB; MLA hipotetis → 4,5 GiB (36.864 byte/token).
  3. GPT-2 small, T = 1.024, bf16 → 37.748.736 byte = 36 MiB.
  4. DeepSeek-V3 (MLA), T = 131.072, bf16 → 9.210.691.584 byte = 8,578 GiB; per token 70.272 byte.
  5. Mistral 7B v0.1 (W = 4.096) vs v0.3 pada T = 32.768 → 0,5 GiB vs 4 GiB (8×, sama dengan klaim paper).
  6. gpt-oss-20b, T = 131.072, bf16 → 12 × 8 × 128 × 2 × 131.072 + 12 × 8 × 128 × 2 × 128 = 3.224.371.200 byte = 3,003 GiB; dengan "abaikan jendela" 6 GiB.
  7. Llama 3.1 8B, T = 32.768, B = 8 → 32 GiB.
- **Kasus tepi:** T melewati `max_position_embeddings` → beri peringatan "melewati konteks resmi"; bobot tidak diketahui (`null`) → sembunyikan batang bobot; model MoE → catatan "bobot = parameter total, bukan aktif"; 4-bit → hasil pecahan byte dibulatkan ke atas per tensor (cukup catatan).

### 7.2 `lab-gqa-3d` — MHA → GQA → MQA (3D)

- **Tujuan / yang harus disadari:** yang dibagi hanya K dan V; cache menyusut tanpa mengurangi jumlah pola attention.
- **Data:** konfigurasi stories260K (d = 64, 5 layer, 8 query head, \(d_h\) = 8, aslinya 4 KV head). Opsi "aset nyata": pola attention 8 head layer terpilih dari `LM.load(VAI.weights['stories260k'])` dengan `capture: ['attn_pattern[l]']` untuk prompt "Once upon a time" (konfigurasi asli 4 KV head saja; slider lain hanya mengubah gambar balok dan angka memori, bukan pola).
- **Algoritma:**
```text
g = 8 / n_kv                      # n_kv ∈ {8, 4, 2, 1}
peta[h] = floor(h / g)            # query head h memakai KV head peta[h]
elemen_cache_per_token_per_layer = 2 * n_kv * 8
byte_per_token = 5 * elemen * bytes(dtype)
param_KV_per_layer = 2 * 64 * n_kv * 8
pola_attention_per_layer = 8      # tidak berubah
```
- **Kontrol:** slider KV head (8 / 4 / 2 / 1, default 4 = konfigurasi asli); dtype (fp32 / bf16); T (1–512, default 512); toggle "tampilkan pola nyata".
- **Visual (3D, `V3.box`, `V3.line`, `V3.label`):** 8 balok query berwarna di kiri, n_kv balok K dan n_kv balok V di kanan; garis dari tiap balok Q ke balok K/V grupnya; saat slider turun, balok K/V beranimasi menyatu (warna dicampur); panel teks: "pola attention: 8 per layer (tetap)", "cache per token: …", "parameter W_K + W_V per layer: …". Tinggi balok K/V sebanding T untuk menunjukkan cache tumbuh dengan T.
- **Vektor uji:**
  1. n_kv = 8: peta [0,1,2,3,4,5,6,7]; 128 elemen/token/layer; fp32 2.560 byte/token; T = 512 → 1.310.720 byte. Terukur `DynamicCache` T = 100: 256.000 byte.
  2. n_kv = 4: peta [0,0,1,1,2,2,3,3]; 64 elemen; 1.280 byte/token; T = 512 → 655.360 byte. Terukur T = 100: 128.000 byte. bf16: 640 byte/token.
  3. n_kv = 2: peta [0,0,0,0,1,1,1,1]; 32 elemen; 640 byte/token; T = 512 → 327.680 byte.
  4. n_kv = 1: peta semua 0; 16 elemen; 320 byte/token; T = 512 → 163.840 byte. Terukur T = 100: 32.000 byte.
  5. Parameter W_K + W_V per layer: 8.192 / 4.096 / 2.048 / 1.024 untuk n_kv 8 / 4 / 2 / 1.
- **Kasus tepi:** n_kv yang tidak membagi 8 (3, 5, 6, 7) dinonaktifkan dengan tooltip "harus membagi jumlah query head"; teks peringatan bila pengguna mengira pola berkurang.

### 7.3 `lab-mla` — KV Laten Low-rank (2D, aset nyata)

- **Tujuan / yang harus disadari:** key dan value nyata jauh dari acak, sehingga bisa disimpan lebih ringkas; RoPE merusak struktur itu, maka MLA memisahkan jalur posisi.
- **Data (aset nyata):** stories260K di browser. Urutan token = 256 ids di sidecar `kv_lowrank_260k.ids` (greedy dari [1, 403, 407, 261, 378], reproduksi dengan `LM`). Untuk layer l: \(x = \mathrm{RMSNorm}(\text{resid\_pre}[l])\), \(K_{pre} = x W_k^{\top}\) (256 × 32), \(V = x W_v^{\top}\), \(Q\) = \(x W_q^{\top}\), lalu RoPE pasangan bertetangga (θ basis 10.000, frekuensi per posisi dalam head \(1/10000^{(i \bmod 8)/8}\) untuk i genap). Bila `LM` belum mengekspos `q/k/v`, minta titik tangkap tambahan `k_pre[l]`, `k[l]`, `v[l]`, `q[l]` ke orchestrator (lihat §15); jalan mundur: hitung dari bobot model yang sudah dimuat.
- **Algoritma:**
```text
M ∈ {K_pre, K_post, V, [K_pre | V]}
SVD via eigen dekomposisi M^T M (32x32 atau 64x64, Jacobi)  ->  σ_1 ≥ ... ≥ σ_n
energi(r) = Σ_{i≤r} σ_i² / Σ σ_i²
M_r = U_r Σ_r V_r^T ;  galat_rekonstruksi = ||M - M_r||_F / ||M||_F
mode "K pra-RoPE": K' = RoPE(K_pre_r);   mode "K pasca-RoPE": K' = (K_post)_r;   mode "V": V' = V_r
O_r = attention causal per head (GQA h -> h//2) dengan K' atau V' ; galat_keluaran = ||O_r - O||_F / ||O||_F
memori: r elemen per token per layer vs 2 * n_kv * d_h = 64
```
- **Kontrol:** layer 0–4 (default 0); matriks (K pra-RoPE / K pasca-RoPE / V / gabung, default K pra-RoPE); rank r 1–32 (gabung 1–64; default 8); toggle "bandingkan dengan matriks acak" (Gauss 256 × 64 dari `IMG.rng(0)`); panel "MLA sungguhan": DeepSeek-V3 576 elemen vs MHA-setara 40.960 elemen per layer per token, dan catatan "proyeksi MLA dilatih dari awal".
- **Visual:** spektrum nilai singular (batang, sumbu y log) untuk matriks nyata vs acak; kurva energi kumulatif dengan penanda 90% dan 99%; dua heatmap kecil (asli vs rekonstruksi, 256 × 32); tiga angka besar: galat rekonstruksi, galat keluaran attention, memori.
- **Vektor uji** (Python float64; toleransi ±0,01 untuk galat bila browser float32):
  1. Rank 90% / 99%: layer 0 K pra 1 / 7, K pasca 4 / 16, V 16 / 27; layer 4 K pra 1 / 10, K pasca 4 / 18, V 19 / 29.
  2. Galat keluaran, layer 0, mode K pra-RoPE, r = 8 → 0,228; r = 16 → 0,126.
  3. Galat keluaran, layer 0, mode K pasca-RoPE, r = 16 → 0,635 (bandingkan dengan 0,126).
  4. Galat keluaran, layer 2, mode V, r = 16 → 0,343; r = 24 → 0,137.
  5. r = 32 (penuh) → galat 0 untuk semua mode.
  6. Matriks Gauss 256 × 64 (numpy `default_rng(0)`): rank 90% / 99% = 49 / 62; dengan `IMG.rng(0)` nilainya akan sedikit berbeda (harapan 48–50 / 61–63).
- **Kasus tepi:** r = 0 dilarang; SVD Jacobi harus konvergen untuk matriks Gram 64 × 64 (iterasi maks 100 sapuan); tampilkan catatan "model 260K sangat kecil; angka bukan klaim tentang model besar".

### 7.4 `lab-sliding-window` — Jendela Lokal & Layer Global (2D)

- **Tujuan / yang harus disadari:** jendela lokal tidak membuat model buta jarak jauh; kedalaman dan layer global memperluas jangkauan, sedangkan cache layer lokal berhenti tumbuh.
- **Data:** sintetis; preset pola dari sidecar `sliding_presets` (Mistral 7B v0.1 semua lokal; Gemma 2 dan gpt-oss 1:1; Gemma 3 dan Gemma 4 31B 5:1; Gemma 4 E2B 4:1). Angka cache model nyata dari `kv_presets`.
- **Algoritma:**
```text
mask_lokal(W)[i][j] = (j <= i) && (i - j < W)        # W kunci termasuk diri sendiri
mask_global[i][j]   = (j <= i)
R0 = identitas (T x T)
untuk layer l = 1..L:  R_l = (M_l · R_{l-1}) > 0      # boolean matmul
jangkauan(i) = i - min{ j : R_L[i][j] }
cache_layer = lokal ? min(T, W) : T                    # transformers menyimpan W-1 di antara langkah
```
- **Kontrol:** T 16–64 (default 32); W 1–16 (default 4); L 1–12 (default 4); pola (preset atau string bebas seperti `LLLLLG`); query i (default T − 1); toggle konvensi "transformers (W kunci)" vs "paper Mistral (W + 1 posisi)".
- **Visual:** grid segitiga T × T untuk mask layer terpilih dan untuk \(R_L\) (warna = layer pertama saat sel menjadi terjangkau); kolom "tangga" per layer menunjukkan perluasan jangkauan query i; panel cache: batang per layer (lokal pendek, global panjang) dan total untuk model preset pada T pilihan.
- **Vektor uji:**
  1. T = 16, W = 4, semua lokal: query 15 menjangkau j ≥ 12 (L = 1), ≥ 9 (L = 2), ≥ 6 (L = 3), ≥ 3 (L = 4), ≥ 0 (L = 5).
  2. T = 32, W = 4, L = 4 semua lokal: query 31 menjangkau j ≥ 19 (jangkauan 12 = 4 × 3).
  3. T = 32, W = 4, pola 1:1 (L, G): setelah layer 1 query 31 menjangkau ≥ 28; setelah layer 2 ≥ 0.
  4. W ≥ T: \(R_1\) = mask causal penuh.
  5. Rumus: L = 32, W = 4.096 → 131.040 (konvensi transformers) / 131.072 (paper); L = 12, W = 128 → 1.524.
  6. Cache Mistral 7B v0.1 pada T = 32.768: 0,5 GiB vs 4 GiB tanpa jendela.
- **Kasus tepi:** W = 1 → hanya diri sendiri (jangkauan 0 selamanya tanpa layer global); pola diawali layer global; T kecil dari W.

### 7.5 `lab-flash` — Hasil Sama, Urutan Hitung Beda (2D, simulasi)

- **Tujuan / yang harus disadari:** FlashAttention bukan pendekatan; ia menghitung hal yang sama dengan cara yang ramah memori.
- **Data:** \(Q, K, V \in \mathbb{R}^{T\times d}\) dari `IMG.rng(seed)`: Q dulu, lalu K, lalu V, baris demi baris, masing-masing lewat `normal()`. Skala \(1/\sqrt d\).
- **Algoritma:** naif = S penuh → softmax baris → S·V; flash = pseudo-code §2.5 (blok baris luar, statistik m dan ℓ per baris, blok di kanan diagonal dilewati bila causal).
- **Kontrol:** seed (default 1); T 4–16 (default 8); d 2–8 (default 4); Br dan Bc 1–T (default 4); causal (default mati); tombol "langkah" (satu blok) dan "jalankan"; toggle presisi float64 / float32 (`Math.fround` di setiap operasi).
- **Visual:** panel kiri: matriks S naif terisi penuh (penghitung "memori kerja = T² sel"); panel kanan: hanya ubin Br × Bc yang menyala, vektor m dan ℓ berubah per langkah, baris O terisi dan dinormalkan di akhir blok baris; angka besar "maks |O_naif − O_flash|"; contoh dua blok §2.5 sebagai mode "satu baris" dengan angka langkah demi langkah.
- **Memori kerja** (di luar Q, K, V, O): naif \(T^2\); flash \(B_r B_c + 2B_r\).
- **Vektor uji** (sidecar `flash_vektor_uji`):
  1. Mode satu baris: skor [1, 3, 2, 5], V [[1,0],[0,1],[1,1],[2,0]] → setelah blok 1: m 3, ℓ 1,135335, o [0,135335; 1]; setelah blok 2: m 5, α 0,135335, ℓ 1,203438, o [2,068103; 0,185122]; keluaran [1,718495; 0,153828].
  2. seed 1, T 8, d 4, Br = Bc = 4, non-causal: Q[0][0] = 0,965974; O baris 0 = [−0,056908; 0,024144; 0,452111; 0,766074]; O baris 7 = [−0,004993; −0,062430; 0,098731; 0,195265]; memori 64 vs 24; 4 blok; selisih float64 1,1·10⁻¹⁶, float32 5,0·10⁻⁸.
  3. seed 1, Br = Bc = 2: O sama; memori 64 vs 8; 16 blok.
  4. seed 7, T 8, d 4, Br = Bc = 3, causal: Q[0][0] = 2,759373; O baris 0 = [0,805431; −0,443594; −2,034825; −0,387224]; O baris 7 = [1,139225; −0,219710; −0,346876; −0,216217]; memori 64 vs 15; 6 blok dihitung, 3 dilewati.
  5. seed 42, T 12, d 4, Br = Bc = 4, causal: Q[0][0] = −0,956162; O baris 0 = [0,573507; −0,390939; −2,150402; 0,335166]; O baris 11 = [0,282537; −0,327448; −0,019211; 0,271082]; memori 144 vs 24; 6 dihitung, 3 dilewati. Dengan Br = Bc = 12: memori 168 (> 144: satu blok besar tidak menghemat).
  6. seed 2026, T 16, d 8, Br 4, Bc 8: Q[0][0] = −0,450678; memori 256 vs 40; 8 blok.
- **Kasus tepi:** blok terakhir tidak penuh (T tidak habis dibagi B); baris causal pertama hanya punya diagonal (tidak pernah semua −∞); presisi float32 memberi selisih ±10⁻⁷, bukan 0, dan itu bukan "pendekatan".

### 7.6 `lab-attention-sink` — Ke Mana Attention Dibuang (2D, aset nyata)

- **Tujuan / yang harus disadari:** banyak head "memarkir" attention di satu token saat tidak ada yang perlu dicari; value token itu kecil, jadi parkir hampir tidak menambah apa-apa.
- **Data:** aset `gpt2-attn` (pemilik M10; R10 §7.2): 16 kalimat dengan BOS, uint8 skala 1/255, indeks `((l·12 + h)·T(T+1)/2) + i(i+1)/2 + j`. Data pembanding dari sidecar `sink_gpt2`: matriks 12 × 12 tanpa BOS (inferensi kita, diberi label), rasio norma value per layer.
- **Algoritma:**
```text
untuk setiap kalimat s, layer l, head h:
    porsi[s][l][h] = rata_i≥i0 ( q[l][h][i][0] / 255 )         # i0 = 1 (default) atau 4
peta[l][h] = rata_s porsi[s][l][h]
baseline = rata_s rata_i≥i0 1/(i+1)
mainan: p_j = exp(s_j) / (exp(b) + Σ exp(s_k)) ; sisa = exp(b) / (...)
```
- **Kontrol:** kalimat (semua / satu dari 16); i0 (1 atau 4); ambang head sink 0–1 (default 0,5); toggle "dengan BOS (aset) / tanpa BOS (data pembanding)"; klik sel heatmap → tampilkan peta attention head itu dari aset dengan kolom 0 disorot; panel mainan "sink sebagai parameter": tiga skor (−6…6) dan logit sink b (−∞, −4…6).
- **Visual:** heatmap 12 × 12 (layer × head) porsi ke token pertama; garis per layer (rata-rata head) beserta garis baseline seragam; garis kedua: rasio norma value token 0 per layer; panel mainan dengan batang p dan batang "dibuang".
- **Vektor uji:**
  1. Semua kalimat, dengan BOS, i0 = 1, dari uint8: rata-rata 144 head 0,6061 (float 0,6061).
  2. Per layer (uint8): 0,2820; 0,4055; 0,3432; 0,5029; 0,5539; 0,7090; 0,6895; 0,7926; 0,7348; 0,8157; 0,7904; 0,6533.
  3. Jumlah head > 0,5: 102; > 0,8: 35 (float; uint8 dapat berbeda paling banyak satu-dua head di dekat ambang).
  4. Baseline seragam: 0,1687; i0 = 4: 0,5529 (float).
  5. Tanpa BOS: rata-rata 0,6074; per layer 0,2263; 0,3918; 0,3903; 0,5201; 0,5768; 0,7150; 0,6960; 0,7814; 0,7326; 0,8171; 0,7912; 0,6497.
  6. Mainan, skor [2, 1, 0]: b = −∞ → [0,665241; 0,244728; 0,090031]; b = 0 → [0,610296; 0,224515; 0,082595], sisa 0,082595; b = 3 → [0,236883; 0,087144; 0,032059], sisa 0,643914. Skor [−4, −5, −6], b = 0 → sisa 0,973205.
- **Kasus tepi:** query i = 0 selalu 1 (dikecualikan); kalimat pendek membesarkan porsi (tampilkan baseline per kalimat); nilai uint8 baris tidak tepat berjumlah 1 (catatan R10).

## 8. Spesifikasi gambar, diagram & storyboard video

**G1 — Dua biaya attention dan teknik yang menyerang masing-masing.** Dua panel. Kiri "komputasi": tiga grid skor T × T (T = 4, 8, 16) yang membesar kuadratik, label "FLOPs ≈ 4·n_h·d_h·T² per layer (prefill)". Kanan "memori": rak per layer berisi pasangan balok K/V yang memanjang linear dengan T, panah melingkar "dibaca ulang tiap langkah decode", label "byte = 2·L·n_kv·d_h·T·b". Di bawah: tabel tiga baris dari §2.1 (memori cache → MQA, GQA, MLA, jendela, berbagi KV; lalu lintas memori → FlashAttention; FLOPs → jendela, dan M18). Angka yang tampil: Llama 3.1 8B 16 GiB cache vs 14,96 GiB bobot pada 131.072 token; intensitas decode 1 / 4 / 32 FLOP per byte (MHA / GQA-8 / MQA). Tanpa sumber yang diadaptasi (diagram sendiri).

**G2 — MHA, GQA, dan MQA berdampingan.** Tiga kolom. Tiap kolom: 8 balok query berwarna di atas; di bawah 8 / 4 / 1 pasang balok K dan V; garis dari tiap query ke K/V grupnya (warna K/V = campuran warna query grupnya). Label bawah: "cache per token per layer: 128 / 64 / 16 elemen" (dimensi stories260K) dan "pola attention per layer: 8 / 8 / 8". Catatan kecil: "GQA-1 = MQA, GQA-H = MHA". Diadaptasi dari Ainslie dkk. (2023) Gambar 2.

**G3 — MLA: jalur laten dan jalur posisi.** Alur dari \(\mathbf{h}_t\) (7168). Jalur konten: \(W^{DKV}\) → \(\mathbf{c}^{KV}_t\) (512, ikon cache, warna aksen) → \(W^{UK}\) → \(\mathbf{k}^C_{t,i}\) (128 per head) dan \(W^{UV}\) → \(\mathbf{v}^C_{t,i}\) (128 per head). Jalur posisi: \(W^{KR}\) → RoPE → \(\mathbf{k}^R_t\) (64, satu untuk semua head, ikon cache). Jalur query: \(W^{DQ}\) → \(\mathbf{c}^Q_t\) (1536) → \(W^{UQ}\) → \(\mathbf{q}^C\), dan \(W^{QR}\) → RoPE → \(\mathbf{q}^R\). Penggabungan [konten; posisi] lalu attention. Kotak angka: "cache 576 elemen per token per layer; MHA setara 40.960; DeepSeek-V3 68,6 KiB vs 4,77 MiB per token". Panah putus-putus "diserap ke \(W^Q\)" dan "diserap ke \(W^O\)". Diadaptasi dari DeepSeek-AI (2024) Gambar 3 dan Lampiran C.

**G4 — FlashAttention: pemrosesan per blok.** Kotak besar HBM (lambat, 40–80 GB, 1,5–2,0 TB/s) dan kotak kecil SRAM (cepat, 192 KB per SM, ±19 TB/s). Ubin \(Q_i\) (Br baris) dan \(K_j, V_j\) (Bc baris) berpindah ke SRAM; di dalam SRAM: ubin S, vektor m dan ℓ, akumulator \(O_i\); hanya \(O_i\) final yang kembali ke HBM. Panah loop luar (blok baris) dan loop dalam (blok kolom). Panel kanan angka Gambar 2 paper: GFLOPs 66,6 vs 75,2; HBM R/W 40,3 vs 4,4 GB; runtime 41,7 vs 7,3 ms. Diadaptasi dari Dao dkk. (2022) Gambar 1 dan 2.

**G5 — Pola layer lokal–global beberapa model.** Enam strip horizontal, satu sel per layer (L = lokal, abu-abu; G = global, aksen): Mistral 7B v0.1 (32 L, W 4.096); Gemma 2 9B (42, L G berselang, W 4.096); Gemma 3 27B (62, LLLLLG, W 1.024); Gemma 4 31B (60, LLLLLG, W 1.024; sel G lebih tebal = 4 KV head × 512); Gemma 4 E2B (35, LLLLG, W 512; 20 sel terakhir diarsir "memakai ulang KV"); gpt-oss-20b (24, L G, W 128). Di kanan tiap strip: KV cache bf16 pada 131.072 token dari sidecar `kv_presets` (0,5; 21,66; 10,41; 10,78; 0,76; 3,0 GiB). Gemma 2 9B (konteks resmi 8.192, `ctx` di sidecar) dan Mistral 7B v0.1 (`max_position_embeddings` 32.768) tidak mendukung 131.072 token: beri label "melewati konteks resmi" atau tampilkan angka pada konteks resminya (Gemma 2 9B pada 8.192: 1,97 GiB; Mistral 7B v0.1 pada 32.768: 0,5 GiB). Sumber: config resmi/mirror 24 Des 2026.

**G6 — Attention sink pada peta attention nyata.** Heatmap peta attention GPT-2 small dari aset `gpt2-attn` (kalimat "panjang", T = 16) untuk head dengan porsi sink tertinggi di layer 9 (builder memilih dari matriks sidecar `sink_gpt2.dengan_bos_uint8`), kolom token pertama disorot. Panel samping: garis porsi sink per layer (0,28 → 0,82 → 0,65) dengan baseline seragam 0,17, dan garis rasio norma value token 0 (0,85 → 0,09). Pengukuran sendiri; konsep dari Xiao dkk. (2023).

**Storyboard video `v-kv-cache` — KV cache dan GQA dalam 90 detik** (tanpa suara, teks di layar; visual dari library lab yang sama):
| Adegan | Durasi | Visual | Teks di layar | Data |
|---|---|---|---|---|
| 1 | 0–12 s | Kalimat dibangkitkan token demi token; tiap token baru menambah sepasang balok K/V di rak setiap layer | "Setiap token baru menyimpan key dan value di setiap layer." | 4 layer mainan |
| 2 | 12–27 s | Rumus muncul suku demi suku: 2 × L × n_kv × d_head × 2 byte; angka Llama 3.1 8B masuk | "2 × 32 × 8 × 128 × 2 = 131.072 byte = 128 KiB per token" | config Llama 3.1 8B |
| 3 | 27–42 s | Slider T bergerak ke 131.072; batang cache tumbuh melewati batang bobot | "131.072 token → 16 GiB. Bobotnya sendiri 14,96 GiB." | `kv_presets` |
| 4 | 42–60 s | 32 balok query tetap; 32 pasang K/V menyatu menjadi 8, lalu 1; batang cache 64 → 16 → 2 GiB | "Query tetap 32. Hanya key dan value yang dibagi: GQA, lalu MQA." | `kv_varian_llama8b` |
| 5 | 60–78 s | Satu langkah decode: panah membaca seluruh rak untuk satu token; meteran "FLOP per byte = n_h / n_kv" | "Tiap langkah membaca seluruh cache. Yang membatasi: bandwidth memori." | intensitas 1 / 4 / 32 |
| 6 | 78–90 s | Tiga kenop: n_kv (GQA/MQA), d_c (MLA), W (jendela); tautan ke lab | "Tiga cara memperkecil cache. Coba sendiri di kalkulator." | — |

## 9. Kesalahan umum, miskonsepsi & tips debugging

**Miskonsepsi wajib (dengan bukti di modul).**
1. "GQA mengurangi jumlah head attention." Salah: query head tetap; pola tetap 8 per layer di stories260K; GQA dengan n_kv = n_head identik dengan MHA (uji 1, selisih 0,0).
2. "FlashAttention adalah attention pendekatan." Salah: selisih ≤ 2,2·10⁻¹⁶ (float64); paper menyebutnya "exact".
3. "KV cache kecil dibanding bobot model." Salah pada konteks panjang dan batch besar: Llama 3.1 8B 16 GiB > 14,96 GiB pada 131.072 token.
4. "Sliding window membuat model buta terhadap token jauh." Salah: jangkauan L(W − 1) dan layer global berselang.

**Kesalahan hitung yang sering terjadi.**
- GiB vs GB: 16 GiB = 17,18 GB. Tulis satuan di setiap angka.
- Lupa faktor 2 (K **dan** V), atau memakai jumlah query head alih-alih KV head.
- Menghitung \(d_h\) sebagai hidden / jumlah head: salah untuk Gemma 3 4B (2.560 / 8 = 320, padahal `head_dim` 256) dan Gemma 4 (256 lokal, 512 global). Selalu baca `head_dim`.
- Menerapkan \(\min(T, W)\) pada semua layer: hanya layer `sliding_attention` (lihat `layer_types`).
- Memakai `num_key_value_heads` untuk model MLA: config DeepSeek-V3 menulis 128, tetapi cache ditentukan `kv_lora_rank` + `qk_rope_head_dim`.
- Lupa layer berbagi KV (Gemma 4 E2B: hanya 15 dari 35 layer menyimpan cache).
- Lupa batch: cache × B, bobot × 1.

**Debugging kode.**
- `TypeError` atau peringatan saat memberi `past_key_values=` di transformers 5.27.1: ganti dengan `cache=`; baca `out.cache`.
- `output_attentions=True` mengembalikan tuple kosong: model dimuat dengan `sdpa`; pakai `attn_implementation="eager"` (FACTS).
- Cache model berjendela terlalu besar: `DynamicCache()` dibuat tanpa `config`.
- Decode dengan cache memberi hasil berbeda dari forward penuh: periksa mask saat \(T_q \ne T_k\). `is_causal=True` pada SDPA memakai mask rata kiri atas (FACTS); pakai mask eksplisit atau `torch.nn.attention.bias.causal_lower_right`.
- Pemetaan GQA salah: head h harus memakai KV head \(\lfloor h/g \rfloor\) (`repeat_interleave`, bukan `repeat`/tile yang memberi \(h \bmod n_{kv}\)); bobot terlatih hanya benar dengan pemetaan yang sama seperti saat dilatih.
- RoPE pada MLA: rotasi hanya untuk dimensi `qk_rope_head_dim`; menerapkannya pada laten membuat absorpsi tidak valid.
- Hasil FlashAttention berbeda 10⁻⁷ dari naif di float32: urutan penjumlahan berbeda, bukan bug dan bukan pendekatan.
- Konvensi jendela: transformers W kunci termasuk diri sendiri (cache W − 1); paper Mistral i − W … i. Selaraskan sebelum membandingkan angka.
- Mengukur sink: kecualikan query i = 0 (selalu 1), bandingkan dengan baseline seragam, waspadai kalimat pendek.
- Memuat nanowhale dengan kelas native: laporan "MISSING ... shared_experts" dan "hc_head" berarti bobot itu diinisialisasi acak; hasil tidak bermakna (§15).

## 10. Bank soal kuis

1. Sebuah model punya L = 32, 8 KV head, \(d_{head}\) = 128, cache bf16. Berapa memori KV cache per token?
   - A. 32 KiB · B. 64 KiB · C. 128 KiB · D. 512 KiB
   - Jawaban: **2** (C). \(2 \times 32 \times 8 \times 128 \times 2 = 131.072\) byte = 128 KiB. 512 KiB adalah hasil bila memakai 32 query head (MHA).
2. Model yang sama pada 131.072 token, batch 1. Berapa total cache?
   - A. 4 GiB · B. 8 GiB · C. 16 GiB · D. 64 GiB
   - Jawaban: **2** (C). 128 KiB × 131.072 = 16 GiB; lebih besar daripada bobot 8B dalam bf16 (±14,96 GiB).
3. Llama 3.1 8B punya 32 query head dan 8 KV head. Berapa pola attention berbeda per layer?
   - A. 1 · B. 4 · C. 8 · D. 32
   - Jawaban: **3** (D). Setiap query head punya query sendiri, sehingga polanya sendiri; yang dibagi hanya K dan V.
4. Pada GQA dengan 8 query head dan 2 KV head (`repeat_interleave`), query head 5 memakai KV head nomor berapa?
   - A. 0 · B. 1 · C. 2 · D. 5
   - Jawaban: **1** (B). Ukuran grup 4, \(\lfloor 5/4 \rfloor = 1\).
5. DeepSeek-V3: 61 layer, `kv_lora_rank` 512, `qk_rope_head_dim` 64, bf16. Berapa byte cache per token?
   - A. 62.464 · B. 70.272 · C. 140.544 · D. 4.997.120
   - Jawaban: **1** (B). \(61 \times (512 + 64) \times 2 = 70.272\). Pilihan D adalah MHA berdimensi sama.
6. Mengapa MLA memakai kunci RoPE terpisah yang dibagi semua head?
   - A. Agar jumlah parameter lebih kecil · B. Karena RoPE di antara \(W^Q\) dan \(W^{UK}\) mencegah absorpsi sehingga key lama harus dihitung ulang · C. Karena RoPE tidak bekerja untuk value · D. Agar FlashAttention bisa dipakai
   - Jawaban: **1** (B). Rotasi bergantung posisi terjepit di antara dua matriks dan perkalian matriks tidak komutatif.
7. Softmax daring: setelah blok pertama m = 3 dan ℓ = 1,135335. Blok kedua punya maksimum 5. Dengan faktor berapa ℓ lama dikalikan?
   - A. \(e^{2}\) · B. \(e^{-2}\) · C. \(e^{-5}\) · D. 1
   - Jawaban: **1** (B). \(\alpha = e^{m - m'} = e^{3-5} = 0{,}135335\).
8. Mengapa FlashAttention lebih cepat walau jumlah FLOPs-nya sama atau sedikit lebih banyak?
   - A. Ia melewati sebagian skor yang kecil · B. Ia memakai presisi lebih rendah · C. Ia jauh mengurangi baca-tulis ke HBM dengan tiling dan softmax daring · D. Ia mengganti softmax dengan fungsi linear
   - Jawaban: **2** (C). Contoh paper: HBM R/W 40,3 → 4,4 GB, runtime 41,7 → 7,3 ms, GFLOPs 66,6 → 75,2.
9. Model dengan 32 layer semuanya lokal, W = 4.096 (konvensi transformers: W kunci termasuk diri sendiri). Berapa jarak maksimum informasi bisa merambat ke token terakhir?
   - A. 4.096 · B. 32.768 · C. 131.040 · D. tak terbatas
   - Jawaban: **2** (C). \(L(W-1) = 32 \times 4.095 = 131.040\); paper Mistral membulatkannya "approximately 131K".
10. Mistral 7B v0.1 (W = 4.096, semua layer lokal) memproses 32.768 token. Dibanding tanpa jendela, cache-nya:
    - A. sama · B. 2× lebih kecil · C. 8× lebih kecil · D. 32× lebih kecil
    - Jawaban: **2** (C). Tiap layer menyimpan paling banyak 4.096 token: 32.768 / 4.096 = 8; sama dengan klaim paper.
11. Sebuah head gaya gpt-oss punya skor [2, 1, 0] dan logit sink b = 3. Berapa porsi massa yang "dibuang" ke sink?
    - A. 0,08 · B. 0,24 · C. 0,64 · D. 0,97
    - Jawaban: **2** (C). \(e^3 / (e^3 + e^2 + e^1 + e^0) = 20{,}09 / 31{,}19 = 0{,}644\).
12. Pada GPT-2 small, ±61% massa attention jatuh ke token pertama, baik dengan maupun tanpa BOS. Kesimpulan yang paling tepat?
    - A. Token pertama paling penting secara makna · B. Banyak head memakai posisi pertama sebagai tempat membuang attention ketika tidak ada yang perlu dicari · C. Model rusak · D. Ini akibat FlashAttention
    - Jawaban: **1** (B). Sink pindah ke token pertama apa pun isinya, dan value-nya kecil (±0,1× token lain di layer akhir).
13. Sebuah varian attention tidak terlihat di config model terbuka mana pun yang dicek. Kesimpulan yang sah?
    - A. Varian itu terbukti buruk · B. Model tertutup pasti tidak memakainya · C. Belum ada bukti adopsi di model terbuka yang dicek; tentang model tertutup kita tidak tahu · D. Varian itu dipatenkan
    - Jawaban: **2** (C). Ketiadaan field di config bukan bukti tidak berguna, dan model tertutup tidak merilis config.

## 11. Latihan & rancangan kode pendamping

**Latihan 1 — Hitung dari config.json (kertas + Python).** Unduh `config.json` SmolLM2-135M. Hitung cache bf16 per token dan pada 8.192 token. Jawaban: 30 × 3 × 64 × 2 × 2 = 23.040 byte (22,5 KiB); 8.192 token = 188.743.680 byte = 180 MiB. Lanjutan: ulangi untuk Gemma 3 4B dan jelaskan mengapa \(d_h\) bukan 2.560 / 8.

**Latihan 2 — GQA ke MHA.** Dengan `project/llm_mini/attention_variants.py`, buat `VariantAttention(d=64, n_head=8, n_kv_head=8)` dan bandingkan dengan MHA causal biasa (bobot sama). Harapan: selisih 0,0. Lalu ubah ke `n_kv_head=1` dan ukur ukuran cache per token per layer: 16 elemen.

**Latihan 3 — Softmax daring tiga blok.** Skor [0, 4, 1, 3, 2, 6] dalam blok berukuran 2. Hitung m, α, ℓ setiap langkah dengan tangan, lalu cocokkan dengan `code/flash_blok.py`. Harapan: m 4 → 4 → 6; keluaran = softmax penuh.

**Rancangan berkas.**
| Berkas | Tujuan | Antarmuka | Tingkat verifikasi | Keluaran yang diharapkan |
|---|---|---|---|---|
| `code/kv_cache_hitung.py` | rumus vs tensor cache nyata; tabel model dari config | `python code/kv_cache_hitung.py [--model llama31-8b] [--T 131072] [--dtype bf16]` | `[dijalankan]` (model mini acak; tanpa unduhan bobot) | baris `8 (1, 8, 100, 8) 256000 256000` … dan tabel §2.2 |
| `code/mla_lowrank.py` | SVD K pra/pasca-RoPE dan V stories260K; galat keluaran attention per rank | `python code/mla_lowrank.py [--layer 0] [--rank 8]`; unduh `stories260K.bin` (1.056.540 byte) lewat `hf_hub_download` | `[dijalankan]` (numpy, < 30 detik) | kewarasan logit 17,7994; tabel rank dan galat §2.4 |
| `code/flash_blok.py` | softmax daring = softmax biasa; blok vs naif; backend SDPA | `python code/flash_blok.py [--T 8 --d 4 --Br 4 --Bc 4 --seed 1 --causal]` | `[dijalankan]` | contoh dua blok, vektor §7.5, waktu MATH vs FLASH |
| `project/llm_mini/attention_variants.py` | GQA, MQA, sliding window sebagai opsi di atas `CausalSelfAttention` (M10); MLA mini dengan RoPE terpisah | `sliding_window_mask(T_q, T_k, window, device=None)`; `class VariantAttention` (atau subkelas `CausalSelfAttention` dengan argumen `window`); `class LatentAttention(d, n_head, d_c, d_rope)` dengan cache laten; `make_attention(cfg)` membaca `cfg.attn_variant` ∈ {`mha`, `gqa`, `mqa`, `swa`, `mla`} | `[dijalankan]` uji forward saja (≤ 1 detik); tidak ada training | lima uji §4.5: selisih 0,0; 0,0; ≤ 3·10⁻⁷; ukuran cache 128/64/32/16; absorpsi ≤ 2·10⁻⁷ |

Catatan antarmuka: FOUNDATION-SPEC §3.4 menetapkan `CausalSelfAttention` (M10) sudah menerima `n_kv_head`, `rope`, `cache`, `start_pos`. Berkas M17 menambah varian **tanpa** mengubah tanda tangan itu: argumen baru `window` (default `None`) dan kelas `LatentAttention` terpisah. Uji wajib dari spesifikasi: "GQA dengan KV head = head sama dengan MHA" (uji 1). Usul uji tambahan di `project/tests/` (bila orchestrator mengizinkan berkas uji): rolling cache = forward penuh (uji 3) dan absorpsi MLA (uji 5).

## 12. Video YouTube terverifikasi

Semua lolos `node tools/yt-verify.mjs` pada 24 Des 2026 (`ok: true`, playable, embeddable). Transkrip tidak tersedia lewat alat (YouTube meminta PO token); bukti = judul, deskripsi, chapter.

| ID | Judul persis | Kanal | Durasi | Tanggal | Bahasa | Bagian | Alasan cocok | Bukti |
|---|---|---|---|---|---|---|---|---|
| `80bIUggRJf4` | The KV Cache: Memory Usage in Transformers | Efficient NLP | 8:33 | 2023-07-21 | Inggris | `s-kv-cache-memori` | penjelasan pendek cara kerja dan memori KV cache dengan contoh hitungan | chapter "4:07 How the KV cache works", "5:55 Memory usage and example" |
| `o68RRGxAtDo` | Multi-Head Attention (MHA), Multi-Query Attention (MQA), Grouped Query Attention (GQA) Explained | DataMListic | 7:24 | 2024-01-02 | Inggris | `s-mqa-gqa` | tiga varian berdampingan dalam 7 menit | chapter "00:37 MHA", "01:45 MQA", "03:36 GQA", "05:04 MHA vs MQA vs GQA" |
| `Mn_9W1nCFLo` | LLaMA explained: KV-Cache, Rotary Positional Embedding, RMS Norm, Grouped Query Attention, SwiGLU | Umar Jamil | 1:10:54 | 2023-08-24 | Inggris | `s-kv-cache-memori`, `s-mqa-gqa` | penurunan KV cache dan GQA pada Llama dengan slide | chapter "00:40:22 KV Cache", "00:54:00 Grouped Multi-Query Attention" |
| `0VLAoVGf_74` | How DeepSeek Rewrote the Transformer [MLA] | Welch Labs | 18:09 | 2025-03-05 | Inggris | `s-mla` | animasi MLA, laten, dan alasan KV cache | judul "[MLA]"; deskripsi "MLA/DeepSeek Poster at 17:12" |
| `eJn6zsbrqUM` | Flash Attention: The Fastest Attention Mechanism? | Tales Of Tensors | 8:43 | 2025-11-27 | Inggris | `s-flash` | memory-bound, HBM vs SRAM, tiling, softmax daring, FA1–FA3 | chapter "01:12 GPU Memory Hierarchy: HBM vs. SRAM", "02:49 Insight 2: Online Softmax for Incremental Updates" |
| `UiX8K-xBUpE` | Mistral / Mixtral Explained: Sliding Window Attention, Sparse Mixture of Experts, Rolling Buffer | Umar Jamil | 1:26:21 | 2023-12-26 | Inggris | `s-sliding-window` | sliding window, jangkauan berlapis, rolling buffer cache | chapter "00:08:25 Sliding Window Attention", "00:33:44 KV-Cache with Rolling Buffer Cache" |

Cadangan yang juga lolos: `TvRqn9sASvU` "Attention, KV Cache, MQA & GQA — A Visual Guide" (TechWithSid, 17:37, 2026-04-13); `pVP0bu8QA2w` "Variants of Multi-head attention: Multi-query (MQA) and Grouped-query attention (GQA)" (Machine Learning Studio, 8:12, 2023-10-29); `lpBJHUU4w6k` "ELI5 FlashAttention Algorithm and Online Normalizer Calculation for Softmax (NVIDIA Paper) - part 3" (Sachin Kalsi, 44:24, 2023-10-09). Tidak ditemukan video attention sink yang diverifikasi.

## 13. Referensi

**Paper.**
- Shazeer, N. (2019). Fast Transformer Decoding: One Write-Head is All You Need. arXiv 1911.02150. https://arxiv.org/abs/1911.02150 [dicek]
- Ainslie, J., Lee-Thorp, J., de Jong, M., Zemlyanskiy, Y., Lebrón, F., Sanghai, S. (2023). GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints. EMNLP 2023. https://arxiv.org/abs/2305.13245 [dicek]
- DeepSeek-AI (2024). DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model. https://arxiv.org/abs/2405.04434 [dicek]
- Dao, T., Fu, D. Y., Ermon, S., Rudra, A., Ré, C. (2022). FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness. https://arxiv.org/abs/2205.14135 [dicek]
- Dao, T. (2023). FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning. https://arxiv.org/abs/2307.08691 [dicek]
- Shah, J., Bikshandi, G., Zhang, Y., Thakkar, V., Ramani, P., Dao, T. (2024). FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-precision. https://arxiv.org/abs/2407.08608 [dicek]
- Zadouri, T., Hoehnerbach, M., Shah, J., Liu, T., Thakkar, V., Dao, T. (2026). FlashAttention-4: Algorithm and Kernel Pipelining Co-Design for Asymmetric Hardware Scaling. https://arxiv.org/abs/2603.05451 [dicek]
- Milakov, M., Gimelshein, N. (2018). Online normalizer calculation for softmax. https://arxiv.org/abs/1805.02867 [dicek]
- Rabe, M. N., Staats, C. (2021). Self-attention Does Not Need O(n²) Memory. https://arxiv.org/abs/2112.05682 [dicek]
- Beltagy, I., Peters, M. E., Cohan, A. (2020). Longformer: The Long-Document Transformer. https://arxiv.org/abs/2004.05150 [dicek]
- Jiang, A. Q., dkk. (2023). Mistral 7B. https://arxiv.org/abs/2310.06825 [dicek]
- Xiao, G., Tian, Y., Chen, B., Han, S., Lewis, M. (2023). Efficient Streaming Language Models with Attention Sinks. https://arxiv.org/abs/2309.17453 [dicek]
- OpenAI (2025). gpt-oss-120b & gpt-oss-20b Model Card. https://arxiv.org/abs/2508.10925 [dicek]
- Gemma Team (2025). Gemma 3 Technical Report. https://arxiv.org/abs/2503.19786 [dicek]
- Gemma Team (2024). Gemma 2: Improving Open Language Models at a Practical Size. https://arxiv.org/abs/2408.00118 [dicek]
- Ye, T., dkk. (2024). Differential Transformer. https://arxiv.org/abs/2410.05258 [dicek, judul dan tanggal]
- Wang, S., dkk. (2020). Linformer: Self-Attention with Linear Complexity. https://arxiv.org/abs/2006.04768 [dicek, judul dan tanggal]
- Choromanski, K., dkk. (2020). Rethinking Attention with Performers. https://arxiv.org/abs/2009.14794 [dicek, judul dan tanggal]
- Kitaev, N., Kaiser, Ł., Levskaya, A. (2020). Reformer: The Efficient Transformer. https://arxiv.org/abs/2001.04451 [dicek, judul dan tanggal]
- Child, R., Gray, S., Radford, A., Sutskever, I. (2019). Generating Long Sequences with Sparse Transformers. https://arxiv.org/abs/1904.10509 [dicek, judul dan tanggal]
- Brandon, W., dkk. (2024). Reducing Transformer Key-Value Cache Size with Cross-Layer Attention. https://arxiv.org/abs/2405.12981 [dicek, judul dan tanggal]
- Meng, F., dkk. (2025). TransMLA: Multi-Head Latent Attention Is All You Need. https://arxiv.org/abs/2502.07864 [dicek, judul dan tanggal]
- Ji, T., dkk. (2025). Towards Economical Inference: Enabling DeepSeek's Multi-Head Latent Attention in Any Transformer-based LLMs. https://arxiv.org/abs/2502.14837 [dicek, judul dan tanggal]
- Gu, X., dkk. (2024). When Attention Sink Emerges in Language Models: An Empirical View. https://arxiv.org/abs/2410.10781 [dicek, judul dan tanggal]
- Sun, M., dkk. (2024). Massive Activations in Large Language Models. https://arxiv.org/abs/2402.17762 [dicek, judul dan tanggal]
- Press, O., Smith, N. A., Lewis, M. (2021). Train Short, Test Long: Attention with Linear Biases Enables Input Length Extrapolation. https://arxiv.org/abs/2108.12409 [dicek, judul dan tanggal]
- Miller, E. (2023). Attention Is Off By One (blog, dikutip model card gpt-oss dan StreamingLLM). https://www.evanmiller.org/attention-is-off-by-one.html

Catatan: untuk entri bertanda "judul dan tanggal", yang dicek hanya judul dan tanggal di halaman abstrak arXiv; nama penulis ditulis dari ingatan dan belum dicocokkan. Builder cukup mengutip judul + arXiv ID.

**Konfigurasi dan kartu model (dibuka 24 Des 2026).**
- https://huggingface.co/openai-community/gpt2/raw/main/config.json [dicek]
- https://huggingface.co/unsloth/Meta-Llama-3.1-8B/raw/main/config.json (mirror; repo meta-llama gated) [dicek]
- https://huggingface.co/NousResearch/Llama-2-7b-hf/raw/main/config.json (mirror) [dicek]
- https://huggingface.co/Qwen/Qwen3-8B/raw/main/config.json dan Qwen3-235B-A22B [dicek]
- https://huggingface.co/mistralai/Mistral-7B-v0.1/raw/main/config.json dan v0.3 [dicek]
- https://huggingface.co/unsloth/gemma-2-9b, unsloth/gemma-3-4b-it, unsloth/gemma-3-27b-it (mirror; repo google gated) [dicek]
- https://huggingface.co/google/gemma-4-31B-it/raw/main/config.json dan gemma-4-E2B-it [dicek]
- https://huggingface.co/openai/gpt-oss-20b/raw/main/config.json dan gpt-oss-120b [dicek]
- https://huggingface.co/deepseek-ai/DeepSeek-V3/raw/main/config.json, DeepSeek-V2, DeepSeek-V2-Lite [dicek]
- https://huggingface.co/moonshotai/Kimi-K2-Instruct/raw/main/config.json [dicek]
- https://huggingface.co/HuggingFaceTB/SmolLM2-135M/raw/main/config.json [dicek]
- https://huggingface.co/HuggingFaceTB/nanowhale-100m (kartu, config, `modeling_deepseek_v4.py` rev 6a3bed5) [dicek]
- https://huggingface.co/api/models/HuggingFaceTB/nanowhale-100m?blobs=true [dicek]

**Dokumentasi dan kode.**
- transformers 5.27.1 terpasang: `transformers/cache_utils.py`, `masking_utils.py`, `models/deepseek_v3`, `models/deepseek_v4`, `models/gemma4`, `models/gpt_oss` (dibaca lewat `inspect`) [dicek]
- torch 2.16.0 terpasang: `torch.nn.attention` (docstring `sdpa_kernel`, `SDPBackend`) [dicek]
- https://huggingface.co/docs/transformers/en/cache_explanation
- https://docs.pytorch.org/docs/stable/generated/torch.nn.attention.sdpa_kernel.html
- https://github.com/mit-han-lab/streaming-llm

**Cara membaca paper kunci.**
- *DeepSeek-V2 (2405.04434).* Baca §2.1 utuh (MHA → kompresi KV gabungan → decoupled RoPE → Tabel 1), lalu Lampiran C (rumus lengkap MLA) dan Lampiran D (Tabel 8: MHA vs GQA vs MQA; Tabel 9: MLA vs MHA). Lewati bagian MoE (milik M19) dan evaluasi. Pertanyaan pemandu: elemen apa saja yang masuk cache, dan mengapa \(W^{UK}\) bisa diserap hanya bila RoPE dipisah?
- *FlashAttention (2205.14135).* Mulai dari Gambar 1 dan §2.1 (hierarki memori), lalu Algoritma 0 (standar) vs Algoritma 1, lalu Teorema 2 dan Gambar 2. Lampiran B.5 membandingkan dengan Rabe & Staats. Jangan berhenti di "lebih cepat": cari di mana FLOPs justru naik.
- *GQA (2305.13245).* Pendek (±5 halaman). Gambar 1 (mean-pool), Gambar 2 (MHA/GQA/MQA), Tabel 1, lalu Gambar 4–6 (konversi, lama uptraining, jumlah grup). Perhatikan: hasil utama adalah model **uptrained** (5% compute), bukan dilatih dari awal.
- *StreamingLLM (2309.17453).* Gambar 1 (empat strategi cache) dan Tabel 1 (5.158 vs 5,40) cukup untuk intuisi; §3.1 menjelaskan mengapa sink muncul; §4.2 percobaan token sink saat pretraining.
- *Mistral 7B (2310.06825).* Hanya §2: Gambar 1 (jendela berlapis), rolling buffer (Gambar 2), prefill dan chunking (Gambar 3). Dua halaman yang paling sering dikutip untuk sliding window.

## 14. Glosarium modul

- **Multi-query attention**: varian multi-head attention di mana semua query head berbagi satu key head dan satu value head (Shazeer 2019); cache per token per layer \(2 d_h\) elemen.
- **Grouped-query attention**: query head dibagi ke G grup, tiap grup berbagi satu key head dan satu value head (Ainslie dkk. 2023); G = 1 sama dengan MQA, G = jumlah head sama dengan MHA.
- **Multi-head latent attention**: attention DeepSeek-V2 yang menyimpan vektor laten berdimensi rendah per token (plus satu kunci RoPE bersama) dan membangun ulang key/value per head dari laten itu; disingkat MLA.
- **FlashAttention**: algoritma attention eksak yang memproses Q, K, V per blok di memori cepat dengan softmax daring sehingga matriks T × T tidak pernah ditulis ke HBM.
- **Sliding-window attention**: attention lokal di mana setiap query hanya melihat W key terakhir; sering diselingi layer attention penuh (global).
- **Attention sink**: token (biasanya yang pertama) yang menerima porsi attention besar walau tidak bermakna, tempat head "membuang" massa softmax; juga nama parameter logit tambahan per head (gpt-oss) yang menjalankan fungsi itu.
- **KV head**: satu set proyeksi key dan value; jumlahnya (`num_key_value_heads`) menentukan ukuran KV cache, terpisah dari jumlah query head.
- **Bandwidth memori**: laju pemindahan data antara memori dan unit hitung (byte per detik); pembatas utama decode karena seluruh bobot dan KV cache dibaca setiap langkah.
- **Softmax daring (online softmax)**: menghitung softmax blok demi blok dengan menyimpan maksimum dan penyebut berjalan lalu mengoreksinya dengan \(e^{m - m'}\).
- **Intensitas aritmetika**: FLOPs per byte yang dipindahkan; untuk attention saat decode \(n_h/n_{kv}\) (bf16).
- **Tiling**: memotong matriks menjadi ubin yang muat di memori cepat (SRAM) agar data dipakai ulang sebelum dikembalikan.
- **HBM / SRAM**: memori GPU besar tetapi lambat (high bandwidth memory) vs memori on-chip kecil tetapi cepat.
- **Decoupled RoPE**: dalam MLA, informasi posisi dibawa oleh query dan satu key RoPE terpisah agar matriks up-projection key bisa diserap ke proyeksi query.
- **Absorpsi matriks (MLA)**: menggabungkan \(W^{UK}\) ke \(W^Q\) dan \(W^{UV}\) ke \(W^O\) sehingga attention dihitung langsung terhadap laten.
- **Rolling buffer cache**: cache berukuran tetap W; token i disimpan di slot \(i \bmod W\) dan menimpa token lama (Mistral 7B).
- **Jangkauan efektif (sliding window)**: jarak maksimum informasi bisa merambat setelah L layer berjendela W, \(L(W-1)\) dalam konvensi transformers.
- **Uptraining**: melanjutkan pretraining singkat (mis. 5% compute) setelah mengubah arsitektur checkpoint, seperti konversi MHA → GQA.
- **StreamingLLM**: kerangka inferensi yang menyimpan beberapa token sink awal plus jendela token terakhir agar model berjalan pada teks sangat panjang tanpa fine-tuning.

## 15. Catatan ketidakpastian & koreksi

**Koreksi terhadap spesifikasi, FOUNDATION-SPEC, dan catatan pramuka.**
1. **nanowhale bukan MLA laten.** Spesifikasi ("miniatur publik arsitektur DeepSeek yang memakai MLA"), FOUNDATION-SPEC §5 ("MoE + MLA"), dan pramuka S4 §3a mengikuti kartu model nanowhale ("MLA … q_lora_rank=160"). Bukti: config tanpa `kv_lora_rank`; `num_key_value_heads` 1, `head_dim` 96; kode `modeling_deepseek_v4.py` rev 6a3bed5 menulis "Direct KV projection (wkv -> kv_norm) - no kv_lora_rank" dan memakai tensor yang sama sebagai K dan V. Yang low-rank hanya Q (`q_lora_rank` 160) dan O (`o_lora_rank` 80, `o_groups` 2). Selain itu `attn_sink` ada tetapi "omitted in SDPA path" (bernilai 0 di checkpoint), dan tidak ada penegakan `sliding_window` (attention causal penuh). Usul: `lab-mla` memakai stories260K (aset nyata yang sudah dimuat) + angka config MLA resmi; nanowhale hanya sebagai contoh "MQA ekstrem dengan K = V".
2. **Resep `nanowhale-artefak` (deliverable 6) belum bisa dijalankan dengan aman memakai kelas native.** Fakta terukur: unduhan `model.safetensors` 441.507.028 byte (41,2 detik), `tokenizer.json` 10.071.664 byte, kode 28.764 byte; 270 tensor fp32 (110.369.621 parameter; tanpa bobot MTP walau `num_nextn_predict_layers` 1). `DeepseekV4ForCausalLM.from_pretrained` di transformers 5.27.1 memuat dengan konversi nama, tetapi `shared_experts` (8 layer) dan `hc_head` dilaporkan MISSING; setelah ditambal manual dan sink dimatikan, loss kalimat Inggris sederhana tetap 11,62 dan greedy "and and and…". Kesimpulan: semantik kelas native berbeda dari kode asli. Pilihan untuk orchestrator: (a) memakai `trust_remote_code=True` pada revisi terkunci `6a3bed5ff8f3ffa23238e146caa003191e6f3c0a` setelah meninjau isi berkas kode (riset ini tidak mengeksekusi kode jarak jauh); (b) venv sekali-pakai dengan `transformers==5.6.2` (versi di config; tersedia di PyPI, diunggah 23 Apr 2026, dicek verifikator 24 Des 2026; kecocokan hasilnya dengan kode asli belum diuji). Isi artefak yang diusulkan untuk M17: K (= V) per layer 8 × T × 96 fp16 untuk 1–2 prompt (T = 64 → ±98 KB) dan peta attention 8 × 8 × T × T uint8 (T = 64 → ±262 KB); M19 menambah routing. Perkiraan < 400 KB, di bawah anggaran 1,5 MB.
3. **Rumus spesifikasi perlu diperluas** untuk: MLA \((d_c + d_R)\,L\); layer jendela \(\min(T, W)\); Gemma 4 layer global (`num_global_key_value_heads`, `global_head_dim`); layer berbagi KV (0). Lab dan sidecar sudah memakai bentuk umum ini.
4. **Pramuka S2 §3C** "MHA setara ≈ 3,8 MiB" untuk DeepSeek-V3 memakai \(d_k\) 128; dengan \(d_{qk}\) = 192 dan \(d_v\) = 128 hasilnya 4,77 MiB per token (rasio 71×). Angka per token lain di S2 §3C cocok dengan hitungan ulang (GPT-2 36 KiB, SmolLM2 22,5 KiB, gpt-oss-20b 48 KiB, Llama 3.1 8B 128 KiB, Qwen3-235B 188 KiB, Llama 3.1 8B 16 GiB pada 131.072).
5. **FOUNDATION-SPEC §3.2 `LM`:** daftar titik tangkap belum memuat q, k (pra/pasca-RoPE), dan v. `lab-mla` membutuhkannya; usul tambah `q[l]`, `k_pre[l]`, `k[l]`, `v[l]`, atau builder menghitungnya dari `resid_pre[l]` dan bobot.
6. **Model card gpt-oss vs config:** model card menyebut "banded window"; config menamainya `sliding_attention` dengan `sliding_window` 128. Konsisten secara makna; nama berbeda.

**Belum terverifikasi atau sengaja tidak dimasukkan.**
- Semantik `attention_chunk_size` Llama 4 (layer mana yang chunked; hubungan dengan `no_rope_layers`) tidak dibaca dari kode; config dari mirror unsloth.
- GLM-5.4 punya struktur loop (`loop_cycles` 2, `loop_swa_window` 128); dampaknya pada ukuran cache tidak dianalisis, jadi GLM-5.4 tidak dimasukkan ke preset kalkulator. Arti `kv_source_layers` Mistral Large 4 tidak dibaca.
- Cache DeepSeek-V4 (CSA/HCA, `compress_ratios`) tidak dihitung; milik M18.
- Gemma 4 `attention_k_eq_v`: secara teori satu tensor cukup, tetapi transformers 5.27.1 tetap menyimpan dua tensor (K ber-RoPE, V hanya ber-norm). Implementasi lain (llama.cpp, vLLM) tidak dicek.
- Angka puncak FLOPs dan bandwidth GPU selain yang tertulis di paper FlashAttention tidak dicek; rumus intensitas mengabaikan softmax, proyeksi, dan overhead kernel (penyederhanaan untuk pengajaran).
- Isi TransMLA dan MHA2MLA (hasil, besaran fine-tuning) tidak dirangkum; hanya judul dan tanggal.
- Nilai sink terlatih gpt-oss tidak diekstrak (perlu membaca shard safetensors parsial); lab memakai contoh mainan.
- Pengukuran sink GPT-2 memakai kalimat pendek (T 10–19); baseline seragam dicantumkan agar perbandingan adil. Daftar head per head ada di sidecar; hasil pada teks panjang bisa berbeda.
- Video `eJn6zsbrqUM` berasal dari kanal kecil; kecocokan dinilai dari chapter, isi tidak ditonton.
- FlashAttention-4 sebagai makalah MLSys 2026 (dulu tertulis di §6): halaman abstrak arXiv 2603.05451 tidak memuat kolom Comments atau venue, jadi venue belum terverifikasi dan dihapus dari §6.
- `deepseek-ai/DeepSeek-V4.1-Flash` (dan varian `-1214`) ada di HF: 40 layer, 64 head, 1 KV head, `head_dim` 512, `sliding_window` 128, `kv_source_layer_ids`. Tidak dianalisis di riset ini; himpunan §2.8 memakai DeepSeek-V4-Flash.
- Default `attn_output_gate` di kelas `Qwen4MoeTextConfig` (transformers 5.27.1) tidak dicek; yang dicek hanya bahwa config.json Qwen4-35B-A3B tidak menuliskannya.

### Log verifikasi (24 December 2026)

Verifikator independen. Alat: `tools/lint-research.mjs`, `tools/yt-verify.mjs`, `tools/fetch-text.mjs` (arXiv abs/HTML, ar5iv), API dan config HF, PyPI JSON, introspeksi serta hitungan ulang di venv (torch 2.16.0+cpu, transformers 5.27.1, numpy 2.5.5). Skrip ada di `.work/scratch/verifikasi-M17/`.

| # | Klaim | Vonis | Sumber | Perubahan |
|---|---|---|---|---|
| 1 | FlashAttention-4: arXiv 2603.05451, 5 Mar 2026, 6 penulis; 1,3× cuDNN 9.13, 2,7× Triton, 1.613 TFLOPs/s (71%) di B200 BF16; CuTe-DSL | benar | abstrak arXiv | — |
| 2 | FlashAttention-4 "MLSys 2026" | tidak terverifikasi | halaman abstrak arXiv tanpa Comments/venue | dihapus dari §6, dicatat di atas |
| 3 | FlashAttention-3: 1,5–2,0×, FP16 740 TFLOPs/s (75%), penulis, Juli 2024 | benar | abstrak arXiv 2407.08608v2 | — |
| 4 | FlashAttention-2: ±2× FA1, 50–73% (FA1 25–40%), 225 TFLOPs/s (72% MFU), Juli 2023 | benar | abstrak arXiv 2307.08691 | — |
| 5 | FlashAttention: "exact attention algorithm"; 15% BERT-large vs MLPerf 1.1, 3× GPT-2, 2,4× LRA, perplexity 0,7 lebih baik | benar | abstrak arXiv 2205.14135 | — |
| 6 | FlashAttention Gambar 2 (66,6/75,2 GFLOPs; 40,3/4,4 GB; 41,7/7,3 ms) dan hierarki A100 (1,5–2,0 TB/s, 192 KB × 108 SM, ±19 TB/s, "order of magnitude faster") | benar | ar5iv 2205.14135 | — |
| 7 | DeepSeek-V2: 236B/21B aktif, 128K, 8,1T token; −42,5% biaya training, −93,3% KV cache, throughput 5,76× | benar | abstrak arXiv 2405.04434 | — |
| 8 | DeepSeek-V2: "GQA with only 2.25 groups", "cannot reduce the KV cache", Tabel 8 (1,33T token; 41,2/42,9/43,5…) dan Tabel 9 (110,6K/15,6K/860,2K/34,6K; 50,7/59,0/50,9) | benar | arXiv HTML 2405.04434 | — |
| 9 | Shazeer 2019: "two orders of magnitude", \(d_{ff}\) 4.096 → 5.440, Tabel 1–3 (1,424/1,439; BLEU 26,7/26,5; 13,2 µs; 2,0 + 203; PPL 29,9) | benar | ar5iv 1911.02150 | — |
| 10 | Ainslie dkk. 2023: Tabel 1 (1,51 s/47,2; 0,24 s/46,6; 0,28 s), α = 0,05 ≈ 600 TPUv3 chip-days, mean-pool, penamaan GQA-g | benar | arXiv HTML 2305.13245 | — |
| 11 | StreamingLLM: PPL 5.158,07 / 5,40 / 5,60; 4 juta token; 22,2× | benar | arXiv HTML 2309.17453 | — |
| 12 | gpt-oss model card: kutipan bias sink di penyebut softmax, banded 128, 64 query head (d 64), 8 KV head | benar | arXiv HTML 2508.10925 | — |
| 13 | Gemma 3: 5 lokal : 1 global mulai lokal, "minimal impact on perplexity", overhead KV 60% → < 15% (1:3, sw 1.024) | benar | arXiv HTML 2503.19786 | — |
| 14 | Gemma 2: jendela 4.096, span global 8.192; Tabel 10 (9B) perplexity 1,63/1,63/1,64 | benar | arXiv HTML 2408.00118 | — |
| 15 | Mistral 7B: "approximately 131K", cache 8× lebih kecil pada 32k, rolling buffer | benar | arXiv HTML 2310.06825 | — |
| 16 | Llama 3.1 8B: 32 layer, 32/8 head, \(d_h\) 128, `max_position_embeddings` 131.072, θ 500.000; 8.030.261.248 parameter | benar | config + API HF (mirror unsloth) | — |
| 17 | Gemma 4 31B: 60 layer (50 lokal + 10 global, mulai LLLLLG), 16 KV × 256 / 4 KV × 512, W 1.024, `attention_k_eq_v`; 31.273.088.876 parameter (58,25 GiB bf16); Apache-2.0 | benar | config + API HF `google/gemma-4-31B-it` | — |
| 18 | Gemma 4 E2B: 35 layer (28 + 7, pola 4:1), W 512, 1 KV head, `num_kv_shared_layers` 20 | benar | config HF | — |
| 19 | gpt-oss-20b: 24 layer, 64/8 head, \(d_h\) 64, W 128, 12 + 12 mulai lokal | benar | config HF | — |
| 20 | Config MLA DeepSeek-V2 (60, 128), V2-Lite (27, 16, tanpa `q_lora_rank`), V3 (61, 128), Kimi K2 (61, 64); semua 512 + 64 | benar | config HF | — |
| 21 | Model 2026: Kimi K3 (93 layer, 96 head, 24 layer full-attention MLA, `mla_use_nope`), GLM-5.4 (78, 64, 192/256, `indexed_attention`, loop), Mistral Large 4 (72, 64, nope 64, tanpa `q_lora_rank`), DeepSeek-V4-Flash (64 head, 1 KV head, `head_dim` 512, W 128), MiniMax-M3 64/4, Qwen4-35B-A3B | benar | config + pencarian API HF | — |
| 22 | "Qwen3.5/Qwen4 punya `attn_output_gate`" | salah sebagian: config Qwen4-35B-A3B tidak memuat field itu (top-level maupun `text_config`); Qwen3.5 menurut FACTS-RISET | config HF `Qwen/Qwen4-35B-A3B` | §6 diperbaiki |
| 23 | nanowhale-100m: 8 layer, 8 head, 1 KV head, `head_dim` 96, RoPE 32, `q_lora_rank` 160, `o_lora_rank` 80, `o_groups` 2, W 128, tanpa `kv_lora_rank`, `compress_ratios` 0, `transformers_version` 5.6.2; 441.507.028 / 10.071.664 byte; 110.369.621 parameter; Apache-2.0; rev 6a3bed5 | benar | config + API HF `?blobs=true` | — |
| 24 | transformers 5.27.1: signature `DynamicCache`/`StaticCache` dan metodenya; kwarg `cache` + `deprecate_kwarg("past_key_values", "5.40.0")`; default `LlamaConfig`; mask `kv_idx > q_idx - sliding_window`; `DynamicSlidingWindowLayer` W − 1; tanpa config (1, 2, 40, 8) vs dengan config (1, 2, 7, 8); `StaticCache` 327.680 byte; `sinks` GptOss/DeepSeek-V4 dan kutipan docstring V4 | benar | introspeksi + dijalankan ulang | — |
| 25 | torch 2.16.0: signature `sdpa_kernel`, nilai `SDPBackend`, `list_flash_attention_impls()` → `['FA3', 'FA4']` dan tiga fungsi sejenis, docstring "beta", backend CPU (MATH dan FLASH jalan; tiga lainnya "No viable backend"), `enable_gqa` selisih 0,0 | benar | introspeksi + dijalankan ulang | — |
| 26 | "keluaran FLASH vs MATH berbeda ≤ 4·10⁻⁷" (§0) | salah sebagai batas umum: acakan lain memberi 7,7·10⁻⁷; waktu ulang 67,4 vs 190,5 ms (konsisten) | dijalankan ulang (T 2.048, d 64, 8 head, causal) | §0 butir 9 diperbaiki |
| 27 | Rilis: torch 2.16.0 (17 Des 2026), transformers 5.0.0 (26 Jan 2026); `transformers==5.6.2` ada di PyPI | benar | PyPI JSON | §15 butir 2 dilengkapi |
| 28 | 9 video (6 utama + 3 cadangan): judul, kanal, durasi, tanggal | benar (ok, embeddable) | `tools/yt-verify.mjs` | — |
| 29 | Hitungan KV: 131.072 byte/token, 16 GiB, bobot 14,96 GiB, \(T^*\) 122.532; DeepSeek-V3 70.272 vs 4.997.120 byte (71×); gpt-oss-20b 3.224.371.200 byte; Gemma 3 27B 0,72/2,91/10,41 GiB; Gemma 4 31B 10,78; E2B 0,76; SmolLM2 180 MiB; GPT-2 36 MiB; L(W − 1) 131.040 dan 1.524; `DynamicCache` 256.000/128.000/32.000 byte | benar | Python, dijalankan ulang | — |
| 30 | Softmax daring dua blok, sink mainan, vektor uji `lab-flash` seed 1 (Q[0][0] 0,965974; O baris 0 dan 7) | benar | Python + `project/llm_mini/rng.py` | — |
| 31 | Angka di luar konteks resmi tanpa tanda: GPT-2 pada 4K (`n_positions` 1.024) dan Mistral 7B v0.1 pada 128K (32.768) di tabel §2.2; Gemma 2 9B (8.192) dan Mistral 7B v0.1 di G5 pada 131.072 | menyesatkan (hitungan benar, tanda konteks hilang) | config HF + laporan Gemma 2 | tabel §2.2 dan G5 diberi tanda |
| 32 | Llama 4 Scout: `attention_chunk_size` 8192, `no_rope_layers` [1, 1, 1, 0, …] | benar | config mirror unsloth | — |

### Fakta lintas modul
- transformers 5.27.1: argumen cache pada forward model bernama `cache` (alias `past_key_values` deprecated sampai 5.40.0), field keluaran `.cache` — introspeksi `LlamaForCausalLM.forward` dan `deprecate_kwarg`, 2026-12-24
- transformers 5.27.1: ukuran `DynamicCache` cocok persis dengan 2·L·n_kv·d_h·T·byte (256.000 / 128.000 / 32.000 byte untuk n_kv 8/4/1; mini L 5, H 8, d_h 8, T 100, fp32); `StaticCache(max_cache_len=512)` memesan 327.680 byte bf16 sejak awal — dijalankan [mesin], 2026-12-24
- transformers 5.27.1: layer jendela memakai mask `kv_idx > q_idx − W` (W kunci termasuk diri sendiri) dan `DynamicSlidingWindowLayer` menyimpan W − 1 token; `DynamicCache()` tanpa `config` pada model berjendela menyimpan semua token — source + dijalankan [mesin], 2026-12-24
- transformers 5.27.1: cache DeepSeek-V3 menyimpan laten MLA (B, 1, T, kv_lora_rank) dan k_rot (B, 1, T, qk_rope_head_dim); Gemma 4 layer berbagi KV memakai `DummyLayer` (0 byte) — dijalankan [mesin], 2026-12-24
- Llama 3.1 8B (L 32, 8 KV head, d_h 128): KV cache bf16 128 KiB per token, 16 GiB pada 131.072 token, melebihi bobot bf16 14,96 GiB; titik impas ±122.532 token — config.json mirror unsloth + hitungan, 2026-12-24
- DeepSeek-V3 MLA: 61 × (512 + 64) × 2 = 70.272 byte per token (68,6 KiB) vs MHA berdimensi sama (K 192, V 128) 4.997.120 byte (4,77 MiB), rasio 71× — config.json + hitungan, 2026-12-24
- DeepSeek-V2 (arXiv 2405.04434): vs DeepSeek 67B KV cache −93,3%, biaya training −42,5%, throughput maksimum 5,76×; MLA (d_c + d_h^R)·l ≈ 4,5·d_h·l elemen = GQA 2,25 grup; Tabel 8 (7B dense): MMLU MQA 37,9 / GQA-8 41,2 / MHA 45,2 — arXiv HTML, 2026-12-24
- Shazeer 2019 (arXiv 1911.02150): decoder MHA 46 µs vs MQA 3,8 µs per token (TPUv2); BLEU dev WMT14 26,7 vs 26,5; LM1B dev-PPL 29,9 vs 30,2 — arXiv HTML Tabel 1–3, 2026-12-24
- Ainslie dkk. 2023 (arXiv 2305.13245, EMNLP 2023): T5-XXL MHA 1,51 s / 47,2; MQA 0,24 s / 46,6; GQA-8 0,28 s / 47,1; uptraining 5% ≈ 600 TPUv3 chip-days; mean-pool K/V terbaik — arXiv HTML, 2026-12-24
- FlashAttention (arXiv 2205.14135) Gambar 2, GPT-2 medium A100: GFLOPs 66,6 → 75,2, HBM R/W 40,3 → 4,4 GB, runtime 41,7 → 7,3 ms; IO Θ(N²d²/M) vs Θ(Nd + N²) — arXiv HTML, 2026-12-24
- FlashAttention-4 (arXiv 2603.05451, 5 Mar 2026): sampai 1,3× cuDNN 9.13 dan 2,7× Triton di B200 BF16, 1.613 TFLOPs/s (71% utilisasi), CuTe-DSL — abstrak arXiv, 2026-12-24
- torch 2.16.0+cpu: SDPA di CPU hanya backend MATH dan FLASH_ATTENTION (EFFICIENT, CUDNN, OVERRIDEABLE "No viable backend"); T 2.048, d 64, 8 head causal: 70,7 ms vs 211,3 ms; `list_flash_attention_impls()` → ['FA3', 'FA4'] — dijalankan [mesin], 2026-12-24
- Mistral 7B (arXiv 2310.06825): W 4.096 × 32 layer ≈ 131K jangkauan teoretis; rolling buffer menghemat cache 8× pada 32K; config v0.1 `sliding_window` 4096, v0.3 `null` — arXiv HTML + config.json, 2026-12-24
- Gemma 3 report (arXiv 2503.19786): 5 lokal : 1 global, W 1.024, mulai lokal; overhead memori KV global-only 60% → < 15% (32K); Gemma 2 (arXiv 2408.00118): lokal 4.096 / global 8.192 berselang, PPL 1,63 / 1,63 / 1,64 untuk W 4.096 / 2.048 / 1.024 — arXiv HTML, 2026-12-24
- gpt-oss model card (arXiv 2508.10925): GQA 64 query / 8 KV head (d 64), banded window 128 berselang dense, bias sink terlatih per head di penyebut softmax; config 12 + 12 (20b) dan 18 + 18 (120b) layer — arXiv HTML + config.json, 2026-12-24
- Gemma 4 31B: 50 layer sliding (16 KV × 256) + 10 full (4 KV × 512, `attention_k_eq_v` true), W 1.024; Gemma 4 E2B: 28 + 7, W 512, 1 KV head, `num_kv_shared_layers` 20 — config.json, 2026-12-24
- StreamingLLM (arXiv 2309.17453): Llama-2-13B PPL 5.158,07 (jendela 1.024) → 5,40 (4 sink + 1.020); stabil sampai 4 juta token; 22,2× vs jendela dengan rekomputasi — arXiv HTML, 2026-12-24
- GPT-2 small (rev 607a30d, 16 kalimat aset gpt2-attn, query i ≥ 1): 60,6% massa attention ke token pertama (baseline seragam 16,9%), tanpa BOS 60,7%, 102/144 head > 0,5; norma value token 0 ±0,09–0,13× token lain di layer 6–11 — inferensi CPU [mesin], 2026-12-24
- nanowhale-100m (rev 6a3bed5, Apache-2.0): `DeepseekV4ForCausalLM`, 8 layer, 8 head, 1 KV head dengan K = V (96 dim, RoPE 32), `q_lora_rank` 160, tanpa `kv_lora_rank`; `attn_sink` tidak dipakai kode aslinya; model.safetensors 441.507.028 byte; kelas native transformers 5.27.1 tidak mereproduksinya (loss 11,62) — kartu, config, kode, dijalankan [mesin], 2026-12-24
- MLA di config resmi: `kv_lora_rank` 512 + `qk_rope_head_dim` 64 pada DeepSeek-V2, DeepSeek-V3, Kimi K2, Kimi K3, GLM-5.4, Mistral Large 4 — config.json, 2026-12-24
- stories260K (forward numpy semantik run.c, 256 token greedy): rank 90% energi K pra-RoPE 1, K pasca-RoPE 4, V 16–19 (dari 32); galat keluaran attention rank 16: K pra-RoPE 0,13–0,20 vs K pasca-RoPE 0,55–0,78 — dijalankan [mesin], 2026-12-24
- Video M17 lolos yt-verify: 80bIUggRJf4, o68RRGxAtDo, Mn_9W1nCFLo, 0VLAoVGf_74, eJn6zsbrqUM, UiX8K-xBUpE (cadangan TvRqn9sASvU, pVP0bu8QA2w, lpBJHUU4w6k) — tools/yt-verify.mjs, 2026-12-24
