# R13 — GPT dari Nol: Model, Training Loop & Sampling
> Riset swarm • Tanggal: 2026-12-24 • Modul: modules/m13-gpt-dari-nol/ • Status: final

## 0. Ringkasan untuk builder

1. **Modul puncak gelombang 2, kode lengkap, training tidak dijalankan.** Kebenaran kode dibuktikan dengan tiga cara yang semuanya sudah dijalankan di mesin pembuat (torch 2.16.0+cpu, transformers 5.27.1): (a) smoke test 8.256 parameter pada Bahasa Mini, 20 langkah dalam ±0,2 detik, loss 4,48 → 3,2–3,4 untuk tiga seed; (b) bobot GPT-2 resmi dimuat ke kelas sendiri, logit cocok dengan `GPT2LMHeadModel` sampai |Δ| ≤ 4,6·10⁻⁵ di semua posisi; (c) checkpoint `stories260K.pt` dimuat ke preset gaya Llama, logit cocok dengan inferensi numpy semantik `run.c` (R01) sampai |Δ| ≤ 8,6·10⁻⁶.
2. **Satu kelas, dua preset — dan memang hanya empat komponen yang berganti.** GPT-2 → gaya Llama = embedding posisi terlatih → RoPE, LayerNorm → RMSNorm, MLP GELU → SwiGLU, MHA → GQA (ditambah bias dimatikan). Kelas acuan R13 (`gpt_m13.py`, §4.1) memuat kedua checkpoint tanpa kelas kedua. Ini "aha" arsitektural modul.
3. **Aha data:** satu baris sepanjang T memberi T contoh training sekaligus (target = input bergeser satu). Training memprediksi semua posisi paralel; generasi berjalan token demi token. `lab-batch-target` memperlihatkannya dengan vektor uji nyata.
4. **Aha pemeriksaan kewarasan:** loss awal ≈ \(\ln V\): 4,4773 (Bahasa Mini, V = 88), 6,2383 (stories260K, V = 512), 10,8249 (GPT-2, V = 50.257). Koreksi kecil \(+\sigma^2/2\) dengan \(\sigma \approx 0{,}02\sqrt{d}\) menjelaskan mengapa model acak GPT-2 terukur 10,99, bukan 10,82 (§2.10).
5. **Aha KV cache:** token hasil generasi **identik** dengan dan tanpa cache (diuji pada stories260K dan GPT-2); logit sama sampai galat pembulatan float32 (≤ 2·10⁻⁵ pada 260K, ≤ 1,8·10⁻⁴ pada GPT-2). Jumlah skor attention turun dari \(\sum t^2\) ke \(\sum t\) (rasio 341,7 untuk N = 512), tetapi waktu terukur di Python hanya turun 5× (11,5 → 2,3 detik untuk 511 token) karena model kecil didominasi overhead. Jangan menjanjikan "341× lebih cepat".
6. **Lab paling bernilai: `lab-telusur-token-3d`.** Model 260 ribu parameter berjalan di browser dan setiap tensor bisa diklik. Sidecar memuat vektor paritas tiga prompt (512 logit posisi terakhir, top-10, argmax tiap posisi, peta attention lapis 0, shape tiap tensor daun).
7. **Jebakan pemuatan stories260K:** kunci di `stories260K.pt` berawalan `_orig_mod.` (model disimpan dari modul hasil `torch.compile`), dan `output.weight` ikut tersimpan walaupun identik dengan `tok_embeddings.weight` (weight tying). Isi state dict 292.800 angka, parameter unik 260.032.
8. **Jebakan pemuatan GPT-2:** empat bobot per blok (`c_attn`, `attn.c_proj`, `c_fc`, `mlp.c_proj`) adalah `Conv1D` berbentuk (in, out) dan harus ditranspos (48 tensor). Berkas safetensors juga memuat 12 buffer `h.N.attn.bias` (1, 1, 1024, 1024) yang harus dilewati; itulah sebab metadata melaporkan 137.022.720 angka, bukan 124.439.808.
9. **`torch.compile` default gagal di mesin Windows tanpa MSVC:** `InductorError: InvalidCxxCompiler: Compiler: cl is not found` (setelah ±50 detik). Backend `"eager"` berjalan, tetapi `state_dict()` modul hasil compile mendapat awalan `_orig_mod.`, persis sumber jebakan nomor 7. Kode kursus wajib punya `compile = False` sebagai default di CPU/Windows.
10. **`torch.load` default `weights_only=True`:** checkpoint berisi dict, angka, string, dan tensor dimuat tanpa masalah (termasuk `stories260K.pt`), tetapi menyimpan objek dataclass konfigurasi memicu `UnpicklingError: Weights only load failed`. Simpan `dataclasses.asdict(cfg)`, bukan objeknya.
11. **API yang usang di tutorial:** `torch.cuda.amp.GradScaler(...)` dan `torch.cuda.amp.autocast(...)` masih ada di torch 2.16.0 tetapi memicu peringatan deprecated; pakai `torch.amp.GradScaler("cuda", ...)` dan `torch.amp.autocast("cuda", ...)`. `train.py` nanoGPT masih memakai bentuk lama.
12. **Pilihan acuan (koreksi pramuka S3):** nanochat dijadikan acuan *tahapan dan skala*, bukan tulang punggung kode M13. `gpt.py` nanochat di commit `92d63d4` (2026-07-03) sudah sangat disetel untuk speedrun: smear, backout, value embedding, `x0_lambdas`, logit softcap 15, QK-norm, ReLU², pola sliding window `"SSSL"`, Muon, dan tanpa `torch.amp.autocast`. Kode M13 mengikuti gaya nanoGPT/minGPT untuk preset GPT-2 dan `model.py` llama2.c untuk preset Llama; microgpt dipakai sebagai "seluruh algoritma dalam satu halaman".
13. **Format data Bahasa Mini:** aliran `kata … </s>` per kalimat (peran `</s>` sama dengan `<|endoftext|>` GPT-2), disimpan `uint16`. `corpus(20000, seed 1)` → 142.615 token, sama persis dengan angka FOUNDATION-SPEC §4; `train.bin` 285.230 byte.
14. **`lab-gpt-mainan-live` punya konfigurasi dan rekaman:** GPT 2 layer, d = 32, 2 head, konteks 32 = **29.312 parameter**. Rekaman Python (≤ 60 detik, berlabel "rekaman") 3.000 langkah dalam 39,8 detik: NLL validasi per token 4,53 → 1,106, sedangkan lantai oracle pada kalimat yang sama 1,074. Pola menyalin (T4) terbentuk ±300 langkah; ketergantungan jarak jauh (T3, "kucing … mengeong") baru terbentuk antara langkah 1.000 dan 3.000. Head lapis 1 menunjuk "buku" pertama.
15. **Angka publik bertanggal untuk `s-hasil-publik`:** nanoGPT 124M ±4 hari di 8×A100 40GB (loss ±2,85); llm.c 124M ±90 menit, ±$20 (2024-05-28); stories260K val loss 1,297 (config asli 13 Agu 2023: batch 128 × 512, 100.000 iterasi, lr 10⁻³); nanochat "time to GPT-2" 3,04 → 1,65 jam di 8×H100 (Jan–Mar 2026, ±$48). Semua bersumber di §5.
16. **Lima miskonsepsi wajib** punya bukti angka sendiri: model tanpa state (konteks dikirim ulang), training paralel, loss rendah ≠ model bagus (overfit satu batch mencapai loss 0,0001), KV cache tidak mengubah keluaran, dan model kecil memakai arsitektur yang sama dengan model besar (empat komponen yang sama dengan Llama).
17. **Batas cakupan:** decoding lanjut (top-p, min-p, beam) ke M26; GQA/MQA dan matematika memori cache lanjutan ke M17; training terdistribusi dan scaling ke M16; format chat ke M22. Di M13 cukup temperature, top-k, dan KV cache dasar.

## 1. Urutan pengajaran yang direkomendasikan

Total ±210 menit. Urutan mengikuti spesifikasi; dua subbagian ditambahkan di dalam anchor yang ada (bukan anchor baru), karena keduanya prasyarat langsung bagian berikutnya.

| # | Anchor | Isi | Lab / gambar | Menit |
|---|---|---|---|---|
| 0 | (pembuka, tanpa anchor) | Pertanyaan pemandu, peta anatomi dengan seluruh segmen menyala, janji modul: "±300 baris, setiap baris dimengerti", label tingkat verifikasi | — | 5 |
| 1 | `s-rakit-model` | `GPTConfig` → embedding → `ModuleList` blok → norm akhir → `lm_head` → `forward` mengembalikan `(logits, loss)`. Satu kelas dua preset; tabel "empat komponen yang berganti". Inisialisasi 0,02 dan skala residual \(1/\sqrt{2L}\). Penelusuran shape ID → logit. Hitungan parameter keempat konfigurasi | G1, `lab-shape-tracer` | 35 |
| 2 | `s-data-batch` | Teks → ID → `train.bin`/`val.bin` (`uint16`, `np.memmap`); `get_batch`; target bergeser; T contoh per baris; teacher forcing paralel dan causal mask | G2, `lab-batch-target` | 20 |
| 3 | `s-training-loop` | Loop lengkap beranotasi per blok berlabel: kelompok parameter (decay hanya untuk tensor ≥ 2 dimensi), AdamW, warmup + cosine, akumulasi gradien, clipping, autocast + GradScaler, evaluasi, checkpoint, logging. Subbagian tambahan **"token per langkah, total token, epoch"** (hitungan wajib) | G3, `lab-anatomi-training` | 35 |
| 4 | `s-sanity-check` | Daftar pemeriksaan kewarasan beserta angka harapan: loss awal \(\ln V\) (+σ²/2), overfit satu batch, smoke test turun, paritas logit. Apa yang dibuktikan dan tidak | `lab-gpt-mainan-live` | 20 |
| 5 | `s-hasil-publik` | Seperti apa training sungguhan: tabel angka bersumber dan bertanggal (nanoGPT, llm.c, tinyllamas, nanochat, microgpt); membaca kurva loss train vs val | tabel bersumber | 15 |
| 6 | `s-generasi` | Loop generasi: potong konteks ke `block_size`, ambil logit terakhir, temperature, top-k, `multinomial`; model tanpa state | G4, `lab-pembangkit-teks` | 20 |
| 7 | `s-kv-cache` | Apa yang disimpan per layer, \(\sum t^2\) vs \(\sum t\), memori \(2 L\, n_{kv}\, d_{head}\, T\) byte, bukti token identik, mengapa waktu nyata tidak turun sebesar rasio operasi | G5, `lab-kv-cache` | 20 |
| 8 | `s-muat-gpt2` | Pemetaan nama bobot HF → kelas sendiri, transpose `Conv1D`, buffer mask yang dilewati, weight tying, pencocokan logit dengan toleransi. Subbagian tambahan **"memuat stories260K"** (awalan `_orig_mod.`, kunci duplikat) karena dibutuhkan bagian 9 | — | 15 |
| 9 | `s-telusur` | Model 260 ribu parameter di browser: telusuri satu token menembus lima blok; setiap tensor bisa diklik | `lab-telusur-token-3d` (lab utama) | 15 |
| 10 | `s-repo-acuan` | Peta implementasi acuan (minGPT, nanoGPT, nanochat, llm.c, llama2.c, microgpt, buku Raschka, CS336 tugas 1) + apa yang berubah dari 260 ribu ke 124 juta ke miliaran parameter (jembatan ke M16–M20) | G6, G7 | 10 |

Catatan urutan:
- `lab-shape-tracer` diletakkan di `s-rakit-model` (bukan di akhir) supaya pembaca memegang shape sebelum membaca training loop.
- `lab-gpt-mainan-live` ditempatkan di `s-sanity-check`: lab ini adalah "smoke test yang bisa ditonton" (loss awal ≈ ln 88, lalu turun menuju lantai).
- Video kandidat `v-training-loop` (90–120 detik) ditaruh di akhir `s-training-loop`.

## 2. Penjelasan konsep inti

Semua angka di bagian ini berasal dari skrip R13 yang dijalankan di mesin pembuat (torch 2.16.0+cpu, numpy 2.5.5, transformers 5.27.1, 24 Des 2026) atau dari sumber yang disebut. Skrip: `.work/scratch/riset-M13/py/` (`gpt_m13.py`, `verify_260k.py`, `verify_gpt2.py`, `smoke_mini.py`, `toy_live.py`, `build_sidecar.py`).

### 2.1 Apa itu GPT, dalam satu rumus

**Intuisi.** GPT adalah mesin tebak-token-berikutnya. Ia membaca deretan token, lalu mengeluarkan satu distribusi peluang untuk token berikutnya. Teks panjang dibangkitkan dengan mengulang tebakan itu.

**Definisi formal.** GPT (*Generative Pre-trained Transformer*) adalah Transformer **decoder-only** (M12) dengan causal mask (M10) yang dilatih memaksimalkan peluang teks:
$$p(x_1,\dots,x_T)=\prod_{t=1}^{T} p_\theta(x_t \mid x_{<t}),\qquad \mathcal{L}(\theta)=-\frac{1}{BT}\sum_{b=1}^{B}\sum_{t=1}^{T}\ln p_\theta\big(y_{b,t}\mid x_{b,1},\dots,x_{b,t}\big)$$
dengan \(y_{b,t}=x_{b,t+1}\). Nama "GPT" berasal dari Radford dkk. (2018); arsitektur yang dirakit di modul ini mengikuti GPT-2 (Radford dkk., 2019), yaitu GPT-1 dengan LayerNorm dipindah ke depan tiap sub-blok, LayerNorm tambahan sesudah blok terakhir, vocabulary 50.257, dan konteks 1.024 (dikutip dari paper GPT-2 §2.3, dicek di PDF).

**Contoh angka.** Model 260K yang diberi "Once upon a time" (ID `[1, 403, 407, 261, 378]`) mengeluarkan distribusi untuk token ke-6: `','` 0,9688; `' there'` 0,0287; `' in'` 0,0003 (dijalankan; sama dengan R01).

**Miskonsepsi.** "GPT memahami seluruh kalimat lalu menjawab." Secara mekanis, satu forward hanya menghasilkan satu distribusi per posisi; jawaban panjang adalah rantai tebakan (§2.11).

### 2.2 Konfigurasi dan kelas model: satu kelas, dua preset

**Intuisi.** Semua GPT modern adalah satu resep yang sama dengan beberapa "bumbu" berbeda. Kelas kursus dibuat sekali, lalu dua preset memilih bumbunya.

**Definisi.** `GPTConfig` memuat: `vocab_size` (V), `block_size` (konteks maksimum), `n_layer` (L), `n_head` (H), `n_kv_head` (K, sama dengan H berarti MHA), `n_embd` (d), `d_ff`, `style` (`"gpt2"` atau `"llama"`), `bias`, `dropout`, `norm_eps`, `rope_theta`, `tie_weights`. Kelas `GPT` berisi `transformer = ModuleDict(wte, [wpe], drop, h = ModuleList(Block × L), ln_f)` dan `lm_head`.

| Komponen | Preset `gpt2` (GPT-2 2019) | Preset `llama` (stories260K, gaya Llama) | Modul pemilik konsep |
|---|---|---|---|
| Posisi | `wpe`: embedding posisi terlatih, ditambahkan ke `wte` | RoPE pada q dan k, pasangan bertetangga (konvensi llama2.c) | M11 |
| Normalisasi | `nn.LayerNorm` (eps 1e-5) | `nn.RMSNorm` (eps 1e-5) | M12 |
| FFN | `c_fc` → GELU (tanh) → `c_proj`, d_ff = 4d | SwiGLU: `w2(silu(w1 x) * w3 x)`, d_ff = 172 untuk 260K | M12 |
| Attention | MHA (K = H) | GQA (H = 8 query head, K = 4 KV head) | M10, M17 |
| Bias | ya | tidak | M12 |
| Weight tying | ya | ya | M12 |

Empat baris pertama adalah "empat komponen yang berganti". Kelas acuan R13 memakai satu proyeksi gabungan `c_attn` berukuran \((H + 2K)\cdot d_{head}\): 2.304 untuk GPT-2 (3 × 768) dan 128 untuk 260K (64 + 2 × 32). Konsekuensinya, memuat GPT-2 cukup dengan transpose, dan memuat 260K cukup dengan menyambung `wq`, `wk`, `wv` sepanjang sumbu keluaran.

**`forward(idx, targets=None) -> (logits, loss)`.** `idx` bertipe `long` berbentuk (B, T). Bila `targets` diberikan, loss dihitung dengan `F.cross_entropy(logits.view(-1, V), targets.view(-1), ignore_index=-1)`. nanoGPT menghemat memori saat inferensi dengan hanya menghitung `lm_head(x[:, [-1], :])`; kelas kursus menghitung semua posisi agar lab penelusuran dan uji paritas bisa membaca logit di setiap posisi.

**Miskonsepsi.** "Model modern adalah arsitektur yang sama sekali lain." Tabel di atas memperlihatkan bahwa yang berganti hanya isi beberapa kotak; urutan kotaknya tetap.

### 2.3 Inisialisasi: 0,02 dan skala residual

**Intuisi.** Residual stream (M12) adalah jumlahan: setiap sub-blok menambahkan sesuatu. Kalau setiap tambahan berukuran wajar, jumlah 24 tambahan menjadi terlalu besar. GPT-2 mengecilkan tambahan sejak awal.

**Definisi.** GPT-1: "a simple weight initialization of N(0, 0.02) was sufficient" (paper GPT-1 §4.1). GPT-2: "We scale the weights of residual layers at initialization by a factor of \(1/\sqrt{N}\) where N is the number of residual layers" (§2.3). Karena satu blok punya dua jalur residual (attention dan FFN), \(N = 2L\). nanoGPT dan transformers 5.27.1 (`GPT2PreTrainedModel._init_weights`, dibaca dari source terpasang) memakai:
- `nn.Linear`/`Conv1D` dan `nn.Embedding`: \(\mathcal{N}(0, 0{,}02^2)\), bias nol;
- proyeksi yang menulis ke residual (`attn.c_proj`, `mlp.c_proj`): \(\mathcal{N}\big(0, (0{,}02/\sqrt{2L})^2\big)\).

**Penurunan.** Misalkan \(x_{2L} = x_0 + \sum_{i=1}^{2L} f_i\), dengan tiap \(f_i\) kira-kira saling bebas dan berragam \(v\). Maka \(\mathrm{Var}(x_{2L}) = \mathrm{Var}(x_0) + 2L\,v\): ragam tumbuh linear dengan kedalaman. Bila bobot proyeksi terakhir tiap sub-blok dikali \(1/\sqrt{2L}\), ragam keluarannya dikali \(1/(2L)\), sehingga total tambahan tetap \(v\), tidak bergantung pada L.

**Contoh angka.** GPT-2 small (L = 12): \(0{,}02/\sqrt{24} = 0{,}004082\). Konfigurasi mini (L = 2): \(0{,}02/\sqrt{4} = 0{,}01\).

**Catatan preset Llama.** `model.py` llama2.c menerapkan skala itu pada `wo.weight` dan **`w3.weight`** (proyeksi "up" SwiGLU), bukan `w2` (proyeksi yang menulis ke residual) — dibaca dari source, baris `if pn.endswith('w3.weight') or pn.endswith('wo.weight')`. Kelas R13 memakai `c_proj` dan `w2` sesuai logika GPT-2. Untuk memuat checkpoint perbedaan ini tidak berpengaruh; ia hanya relevan bila melatih dari nol.

**Miskonsepsi.** "0,02 itu angka ajaib." Itu aturan praktis dari GPT-1 untuk d = 768 (\(1/\sqrt{768} \approx 0{,}036\)). nanochat 2026 sudah memakai skema lain: `wte` N(0; 0,8), `lm_head` N(0; 0,001), proyeksi residual nol (dibaca dari `gpt.py` commit `92d63d4`). Itu resep lanjutan, bukan bahan M13.

### 2.4 Menghitung parameter dari rumus M12

Rumus M12 untuk preset GPT-2 (bias, weight tying): \(N = Vd + T_{max}d + L(12d^2 + 13d) + 2d\), dengan per blok attention \(4d^2+4d\), FFN \(8d^2+5d\), dua LayerNorm \(4d\). Untuk preset Llama tanpa bias, dengan GQA dan tying: \(N = Vd + L\big(d(H+2K)d_{head} + d^2 + 3d\,d_{ff} + 2d\big) + d\).

| Konfigurasi | V | T_max | L | H/K | d | d_ff | Rincian | Total |
|---|---|---|---|---|---|---|---|---|
| `smoke` (uji asap) | 88 | 16 | 2 | 2/2 | 16 | 64 | 1.408 + 256 + 2 × 3.280 + 32 | **8.256** |
| `mini` (lab live + rekaman) | 88 | 32 | 2 | 2/2 | 32 | 128 | 2.816 + 1.024 + 2 × 12.704 + 64 | **29.312** |
| stories260K | 512 | 512 | 5 | 8/4 | 64 | 172 | 32.768 + 5 × 45.440 + 64 | **260.032** |
| GPT-2 small | 50.257 | 1.024 | 12 | 12/12 | 768 | 3.072 | 38.597.376 + 786.432 + 12 × 7.087.872 + 1.536 | **124.439.808** |

Keempat total dicocokkan dengan `sum(p.numel() for p in model.parameters())` kelas R13 [dijalankan]; `parameters()` menghitung tensor berbagi sekali. Rincian blok mini: attention \(4\cdot32^2 + 4\cdot32 = 4.224\), FFN \(8\cdot32^2+5\cdot32 = 8.352\), norm 128. Rincian blok 260K: `c_attn` 64 × 128 = 8.192, `wo` 4.096, `w1`+`w2`+`w3` = 3 × 11.008 = 33.024, dua RMSNorm 128.

**Jebakan angka resmi.** Paper GPT-2 menulis model terkecil "117M" (Tabel 2), padahal penjumlahan shape bobot resmi memberi 124.439.808. `get_num_params()` nanoGPT secara default mengurangi `wpe` (123.653.376).

### 2.5 Menelusuri shape dari ID sampai logit

Untuk GPT-2 small dengan B = 1, T = 8 (dijalankan dengan hook pada kelas R13; angka 260K untuk T = 5 terekam di sidecar `paritas_260k.shape_daun_prompt0`):

| Langkah | GPT-2 small | stories260K (T = 5) |
|---|---|---|
| `idx` | (1, 8) long | (1, 5) |
| `wte(idx)` (+ `wpe(pos)`) | (1, 8, 768) | (1, 5, 64), tanpa `wpe` |
| `ln_1(x)` | (1, 8, 768) | (1, 5, 64) |
| `c_attn(x)` | (1, 8, 2304) | (1, 5, 128) |
| q / k / v sesudah `view` + `transpose` | (1, 12, 8, 64) ×3 | q (1, 8, 5, 8); k, v (1, 4, 5, 8) → diulang jadi (1, 8, 5, 8) |
| skor `q @ kᵀ / √d_head` | (1, 12, 8, 8) | (1, 8, 5, 5) |
| `att @ v` → gabung head | (1, 8, 768) | (1, 5, 64) |
| `c_proj` + residual | (1, 8, 768) | (1, 5, 64) |
| FFN dalam | `c_fc` (1, 8, 3072) | `w1`, `w3` (1, 5, 172) |
| FFN keluar + residual | (1, 8, 768) | (1, 5, 64) |
| `ln_f` | (1, 8, 768) | (1, 5, 64) |
| `lm_head` → logits | (1, 8, 50257) | (1, 5, 512) |

**Pola yang harus disadari.** Lebar d tidak pernah berubah di sepanjang residual stream; yang berubah hanya di dalam sub-blok (3d atau \((H+2K)d_{head}\) di attention, d_ff di FFN) dan di ujung (V).

### 2.6 Data: dari teks ke `train.bin` dan batch `(x, y)`

**Intuisi.** Seluruh korpus menjadi satu pita angka panjang. Batch adalah beberapa potongan pita yang diambil acak; targetnya potongan yang sama digeser satu langkah ke kanan.

**Definisi.** `prepare_mini.py` (pola nanoGPT): teks → token ID → `np.array(ids, dtype=np.uint16).tofile("train.bin")`. `uint16` cukup selama V < 65.536 (GPT-2: token maksimum 50.256; Bahasa Mini: 88 sehingga `uint8` pun cukup, tetapi `uint16` dipakai agar kode sama untuk semua tokenizer). `get_batch` nanoGPT:
```python
data = np.memmap('train.bin', dtype=np.uint16, mode='r')       # dibuat ulang tiap batch (menghindari kebocoran memori)
ix = torch.randint(len(data) - block_size, (batch_size,))
x = torch.stack([torch.from_numpy(data[i:i+block_size].astype(np.int64)) for i in ix])
y = torch.stack([torch.from_numpy(data[i+1:i+1+block_size].astype(np.int64)) for i in ix])
```

**Format Bahasa Mini (usulan R13).** Setiap kalimat ditulis sebagai `kata … .` lalu `</s>` (ID 1). Karena kalimat berikutnya selalu dimulai sesudah `</s>`, token ini sekaligus menjadi penanda awal, persis peran `<|endoftext|>` di GPT-2. `<s>` tidak dimasukkan ke aliran: kalau dimasukkan, prediksi `<s>` sesudah `</s>` selalu benar (loss nol) dan rata-rata loss turun di bawah lantai entropy secara semu. `corpus(20000, seed 1)` → **142.615 token** (sama dengan "142.615 token terprediksi" di FOUNDATION-SPEC §4), `train.bin` 285.230 byte, 0,26 detik; validasi `corpus(2000, seed 2)` → 14.229 token [dijalankan].

**Mengapa satu baris memberi T contoh.** Baris `x = [., </s>, ayam, agus, berwarna, hitam, ., </s>]` (vektor uji §7.3) dengan `y = [</s>, ayam, agus, berwarna, hitam, ., </s>, anjing]` memuat delapan soal sekaligus: "sesudah `.` → `</s>`", "sesudah `. </s>` → `ayam`", …, "sesudah seluruh 8 token → `anjing`". Causal mask (M10) memastikan posisi t hanya melihat \(x_{\le t}\), sehingga kedelapan soal itu sah dikerjakan dalam satu forward.

**Teacher forcing paralel.** Selama training, posisi t selalu diberi token **benar** \(x_{\le t}\), bukan tebakan model sebelumnya. Karena itu semua posisi bisa dihitung paralel. Saat generasi, token benar tidak ada, sehingga model harus memakan tebakannya sendiri satu per satu.

**Miskonsepsi.** "Training berjalan token demi token seperti generasi." Satu forward training menghitung B × T prediksi sekaligus. Nuansa: microgpt (Karpathy, 2026-02-12) memang memproses token satu per satu dengan KV cache *selama training* demi kesederhanaan; blognya menegaskan hasilnya setara, dan implementasi produksi memproses semua posisi sekaligus.

### 2.7 Training loop produksi mini

**Intuisi.** Satu iterasi = ambil batch → forward → loss → backward → rapikan gradien → langkah optimizer → catat. Sisanya adalah bumbu yang membuat loop itu stabil, cepat, dan bisa dilanjutkan.

**Blok demi blok** (urutan `train.py` nanoGPT; kode lengkap di §4.3):
1. **Kelompok parameter.** Tensor berdimensi ≥ 2 (bobot `Linear`, embedding) mendapat weight decay; tensor 1 dimensi (bias, gain norm) tidak. Smoke config: 7.808 parameter decay dan 448 tanpa decay. GPT-2 small: 124.318.464 decay dan 121.344 tanpa decay (bias + LayerNorm: 12 × 9.984 + 1.536) [dijalankan/dihitung]. Weight decay pada gain norm akan menarik skala norm ke nol tanpa alasan.
2. **Optimizer.** `torch.optim.AdamW` (M05) dengan β = (0,9; 0,95) dan weight decay 0,1 (nanoGPT GPT-2); argumen `fused=True` hanya di CUDA.
3. **Learning rate: warmup linear + cosine** (nanoGPT `get_lr`):
$$\eta(t)=\begin{cases}\eta_{max}\,\dfrac{t+1}{w+1} & t<w\\[4pt] \eta_{min}+\tfrac12\big(1+\cos(\pi r)\big)(\eta_{max}-\eta_{min}),\; r=\dfrac{t-w}{t_{decay}-w} & w\le t\le t_{decay}\\[4pt] \eta_{min} & t>t_{decay}\end{cases}$$
Angka GPT-2 nanoGPT (\(\eta_{max}=6\cdot10^{-4}\), w = 2.000, \(t_{decay}\) = 600.000, \(\eta_{min}=6\cdot10^{-5}\)): η(0) = 2,9985·10⁻⁷; η(1.999) = 5,997·10⁻⁴; η(2.000) = 6·10⁻⁴; η(301.000) = 3,3·10⁻⁴ (tepat di tengah); η(600.000) = 6·10⁻⁵. llama2.c memakai varian \(\eta_{max}\,t/w\) (mulai tepat dari 0) dan \(\eta_{min}=0\).
4. **Gradient accumulation.** Bila batch yang diinginkan tidak muat di memori, jalankan K micro-batch dan jumlahkan gradien. Penurunan: loss batch besar \(\mathcal{L}=\frac{1}{K}\sum_k \mathcal{L}_k\) (tiap \(\mathcal{L}_k\) rata-rata atas micro-batch berukuran sama), jadi \(\nabla\mathcal{L}=\sum_k \nabla(\mathcal{L}_k/K)\). Karena `.backward()` **menjumlahkan** ke `.grad`, setiap loss micro-batch harus dibagi K. Uji R13 (16 contoh vs 4 × 4): selisih gradien maksimum 3·10⁻⁸; tanpa pembagian, norma gradien tepat 4,0× [dijalankan]. Dengan AdamW, faktor skala itu sebagian besar hilang di normalisasi Adam, tetapi clipping dan epsilon ikut berubah — bug yang sulit terlihat.
5. **Clipping.** `torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)` mengembalikan norma total *sebelum* dipotong (FACTS R05); catat nilainya, karena lonjakan norma adalah tanda awal instabilitas.
6. **Presisi campuran.** Di GPU: `ctx = torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16)` membungkus forward dan loss; `float16` membutuhkan `torch.amp.GradScaler("cuda")`. Di CPU nanoGPT memakai `nullcontext()`. `torch.set_float32_matmul_precision("high")` mengizinkan TF32 untuk matmul float32 di GPU yang mendukungnya.
7. **Evaluasi.** `estimate_loss()` dengan `@torch.no_grad()`, `model.eval()`, rata-rata `eval_iters` batch untuk split train dan val, lalu `model.train()`.
8. **Checkpoint.** `torch.save({'model': …, 'optimizer': …, 'model_args': dict, 'iter_num': int, 'best_val_loss': …, 'config': dict}, 'ckpt.pt')`, disimpan bila val loss membaik.
9. **Logging.** loss, lr, waktu per iterasi, token per detik, dan MFU (nanoGPT `estimate_mfu`).

**Miskonsepsi.** "Batch besar = model lebih pintar." Yang menentukan adalah total token dan jadwal lr; akumulasi gradien hanya meniru batch besar dengan memori kecil, dengan biaya waktu yang sama.

### 2.8 Token per langkah, total token, epoch (hitungan wajib)

$$\text{token per langkah} = B \times T \times K_{akum} \times N_{gpu},\qquad \text{total token} = \text{token per langkah}\times\text{langkah},\qquad \text{epoch} = \frac{\text{total token}}{\text{token dataset}}$$

| Run | B | T | K × GPU | Token/langkah | Langkah | Total token | Token dataset | Epoch |
|---|---|---|---|---|---|---|---|---|
| nanoGPT GPT-2 124M | 12 | 1.024 | 5 × 8 | 491.520 | 600.000 | 294.912.000.000 | 9.035.582.198 (OWT train) | 32,64 |
| llm.c GPT-2 124M | 64 | 1.024 | 1 × 8 | 524.288 | 19.073 | 9.999.745.024 | 10B (FineWeb sampel) | ≈ 1 |
| nanoGPT shakespeare_char | 64 | 256 | 1 × 1 | 16.384 | 5.000 | 81.920.000 | 1.003.854 | 81,61 |
| stories260K (config asli) | 128 | 512 | 1 × 1 | 65.536 | 100.000 | 6.553.600.000 | tidak diverifikasi | — |
| mini kursus (rekaman R13) | 16 | 32 | 1 × 1 | 512 | 3.000 | 1.536.000 | 142.615 | 10,77 |

Sumber: `config/train_gpt2.py`, `data/openwebtext/prepare.py` ("train has ~9B tokens (9,035,582,198)"), `config/train_shakespeare_char.py`, `data/shakespeare_char/prepare.py` (nanoGPT); llm.c Discussion #481; `stories260K.pt['config']`. Jumlah langkah llm.c (19.073) **diturunkan** sebagai ⌊10¹⁰ / 524.288⌋ (10 miliar token sampel FineWeb dibagi token per langkah), bukan angka yang dikutip dari Discussion #481. Komentar config nanoGPT sendiri menulis "this makes total number of tokens be 300B" (pembulatan dari 294,9 miliar).

**Aha.** GPT-2 124M versi nanoGPT melihat setiap token OpenWebText ±33 kali; llm.c melihat 10 miliar token FineWeb sekitar sekali dan tetap melampaui GPT-2 di HellaSwag (29,9 vs 29,4). Data yang lebih baik bisa menggantikan pengulangan (detail di M15–M16).

### 2.9 Pemeriksaan kewarasan dan smoke test

Lihat daftar lengkap dengan angka harapan di §9.3. Tiga yang wajib diajarkan:

**(a) Loss awal ≈ \(\ln V\).** *Intuisi:* model acak belum tahu apa-apa, jadi tebakannya hampir seragam atas V token; cross-entropy distribusi seragam adalah \(\ln V\). *Penurunan:* dengan inisialisasi 0,02 dan weight tying, logit \(z_i = h\cdot w_i\) dengan \(h\) keluaran norm akhir (ragam per komponen ≈ 1) dan \(w_i \sim \mathcal{N}(0, 0{,}02^2)\), sehingga \(z_i\) kira-kira \(\mathcal{N}(0,\sigma^2)\) dengan \(\sigma = 0{,}02\sqrt{d}\). Maka
$$\mathbb{E}[\mathcal{L}_0] = \mathbb{E}\Big[\ln\sum_{j=1}^{V} e^{z_j}\Big] - \mathbb{E}[z_y] \approx \ln\big(V\,\mathbb{E}[e^{z}]\big) = \ln V + \frac{\sigma^2}{2}.$$
*Angka* (model acak 1 blok, token acak; [dijalankan]):

| d | V | \(\ln V\) | σ terukur (0,02√d) | \(\ln V+\sigma^2/2\) | loss terukur |
|---|---|---|---|---|---|
| 16 | 88 | 4,4773 | 0,0849 (0,08) | 4,4809 | 4,4835 |
| 64 | 512 | 6,2383 | 0,1630 (0,16) | 6,2516 | 6,2496 |
| 768 | 50.257 | 10,8249 | 0,5548 (0,5543) | 10,9788 | 10,9934 |

Smoke test Bahasa Mini (tiga seed): loss langkah pertama 4,4855; 4,4821; 4,4742. *Aturan praktis:* loss awal di atas \(\ln V + 1\) berarti skala logit atau inisialisasi keliru; di bawah \(\ln V - 0{,}5\) berarti ada kebocoran target (mis. mask causal hilang).

**(b) Overfit satu batch.** Latih berulang pada satu batch tetap (B = 4, T = 16, lr 10⁻², tanpa weight decay): loss 4,4944 (langkah 0) → 1,3498 (25) → 0,1113 (50) → 0,0042 (100) → 0,0001 (299), total 1,81 detik [smoke]. Model yang tidak bisa menghafal satu batch pasti punya bug (gradien tidak mengalir, lr nol, mask salah).

**(c) Smoke test turun.** Config `smoke` (8.256 parameter), 20 langkah, B = 16, T = 16, AdamW lr 10⁻², clipping 1,0: loss 4,49 → 3,38 (seed 0), 3,22 (seed 1), 3,33 (seed 2), masing-masing ±0,2 detik [smoke].

**Apa yang dibuktikan dan tidak.** Smoke test membuktikan: kode jalan ujung ke ujung, shape cocok, gradien mengalir, optimizer mengubah bobot ke arah yang benar. Smoke test **tidak** membuktikan: hyperparameter bagus, model mencapai loss rendah, tidak ada overfitting, atau kode cepat di GPU. Paritas logit dengan checkpoint resmi (GPT-2, 260K) adalah bukti kuat bahwa **forward** benar, bukan bahwa **training** benar.

### 2.10 Loss rendah ≠ model bagus

Overfit satu batch mencapai loss 0,0001, tetapi model itu tidak berguna. Pada Bahasa Mini, loss validasi model sempurna adalah lantai entropy 1,071977 nat/token (v1); loss di bawah lantai pada data **validasi** mustahil, dan loss train di bawah lantai berarti model menghafal kalimat train. Rekaman R13 (§7.7) mengukur NLL per token pada 2.000 kalimat validasi (`corpus(2000, seed 2)`); lantai oracle untuk kalimat-kalimat itu \(\sum_s -\ln P(s) / \sum_s (|s|+1) = 1{,}07417\) (dihitung eksak dari enumerasi 120.377 kalimat; bedanya dari 1,071977 adalah variasi sampel).

### 2.11 Loop generasi autoregresif

**Intuisi.** Tebak satu token, tempelkan, ulangi. Model tidak mengingat apa pun di antara langkah; ia membaca ulang seluruh konteks setiap kali.

**Algoritma** (nanoGPT `generate`, ditambah KV cache opsional):
1. `idx_cond = idx[:, -block_size:]` (konteks dipotong; token di luar jendela benar-benar hilang).
2. `logits = model(idx_cond)[0][:, -1, :]` (hanya posisi terakhir).
3. `logits / temperature`; bila top-k, set logit di bawah peringkat k menjadi \(-\infty\).
4. `probs = softmax(logits)`; `next = torch.multinomial(probs, 1)` (temperature 0 → argmax).
5. `idx = torch.cat([idx, next], dim=1)`; berhenti bila token akhir (untuk 260K: token berikutnya = BOS id 1, R01) atau batas langkah.

**Contoh angka.** Greedy 260K dari "Once upon a time" → "Once upon a time, there was a little girl named Lily. She loved to play outside in the park. …" (identik R01). Sampling T = 0,8, top-k 20, `torch.Generator().manual_seed(1948)` → "Once upon a time, there was a girl named Lily. She loved to play with her toys and race. …" (perilaku acuan; RNG JavaScript tidak akan mereplikasi urutan PyTorch).

**Miskonsepsi.** "Model mengingat percakapan sebelumnya." `forward` adalah fungsi murni dari `idx`. Aplikasi chat mengirim ulang seluruh riwayat setiap giliran (atau menyimpan KV cache-nya di server); begitu riwayat terpotong melewati `block_size`, informasinya hilang. Bukti di lab: dua panggilan dengan konteks sama dan seed sama memberi distribusi identik, apa pun yang dibangkitkan sebelumnya.

### 2.12 KV cache

**Intuisi.** Pada langkah t, kunci (K) dan nilai (V) semua token lama tidak berubah, karena causal mask membuat token lama tidak pernah melihat token baru. Jadi simpan saja; yang dihitung baru hanya q, k, v untuk token terbaru.

**Apa yang disimpan.** Per layer: tensor K dan V berbentuk \((B, K, T_{cache}, d_{head})\). Query lama tidak perlu disimpan.

**Penurunan jumlah operasi.** Hitung skor \(q\cdot k\) saat membangkitkan N token mulai dari konteks 1 token:
- Tanpa cache, langkah t menjalankan forward penuh pada t token. Implementasi standar menghitung matriks skor t × t lalu memask-nya: \(\sum_{t=1}^{N} t^2 = \frac{N(N+1)(2N+1)}{6}\) (yang benar-benar terpakai segitiga bawah: \(\sum t(t+1)/2 = \frac{N(N+1)(N+2)}{6}\)).
- Dengan cache, langkah t menghitung 1 query terhadap t key: \(\sum_{t=1}^{N} t = \frac{N(N+1)}{2}\).
- Rasio \(\sum t^2 / \sum t = (2N+1)/3\). Untuk proyeksi linear (bagian terbesar FLOPs), tanpa cache diproses \(\sum t = N(N+1)/2\) token, dengan cache hanya N token: rasio \((N+1)/2\).

| N | \(\sum t^2\) | \(\sum t\) | rasio |
|---|---|---|---|
| 64 | 89.440 | 2.080 | 43,0 |
| 256 | 5.625.216 | 32.896 | 171,0 |
| 512 | 44.870.400 | 131.328 | 341,7 |

**Biaya memori.** \(\text{byte} = 2 \times L \times K \times d_{head} \times T \times B \times \text{byte per angka}\). stories260K: 2 × 5 × 4 × 8 × 4 = 1.280 byte per token (fp32), 655.360 byte (640 KiB) pada konteks penuh 512; tanpa GQA (8 KV head) dua kali lipat. GPT-2 small: 73.728 byte per token fp32 (36.864 fp16), 75.497.472 byte (72 MiB) pada 1.024 token fp32. Mini: 512 byte per token.

**Bukti keluaran identik** [dijalankan]: greedy 64 token dari tiga prompt pada 260K — urutan token identik, |Δlogit| maksimum 1,3–1,9·10⁻⁵; GPT-2 24 token — identik, |Δlogit| maksimum 1,8·10⁻⁴. Selisih bukan nol karena urutan penjumlahan floating point berbeda (matriks berbeda bentuk); karena itu uji di lab memakai toleransi, bukan `===`.

**Waktu nyata** (Python, torch CPU 4 thread, 260K, dari BOS): 64 token 0,40 s vs 0,30 s; 256 token 2,87 s vs 1,21 s; 511 token 11,51 s vs 2,31 s. Rasio waktu (5×) jauh di bawah rasio operasi, karena pada model 260K biaya per langkah didominasi overhead pemanggilan, bukan aritmetika.

**Batas.** Dengan embedding posisi terlatih, cache tidak bisa "digeser" melewati `block_size`; kelas R13 berhenti di batas itu (versi tanpa cache justru memotong konteks dan menghitung ulang). Prefill prompt dijalankan sekaligus (satu forward dengan causal mask), lalu decode satu token per langkah.

**Miskonsepsi.** "KV cache mengubah keluaran." Ia hanya mengubah biaya; matematikanya sama karena causal mask.

### 2.13 Memuat GPT-2 resmi ke kelas sendiri

**Intuisi.** Bobot hanyalah kamus `nama → tensor`. Memuat = mencocokkan nama dan bentuk, lalu menyalin.

**Pemetaan** (berkas `model.safetensors` `openai-community/gpt2`, 160 tensor termasuk buffer):

| Kunci HF (safetensors) | Kunci kelas kursus | Perlakuan |
|---|---|---|
| `wte.weight` (50257, 768) | `transformer.wte.weight` (= `lm_head.weight`) | salin |
| `wpe.weight` (1024, 768) | `transformer.wpe.weight` | salin |
| `h.N.ln_1.{weight,bias}`, `h.N.ln_2.*`, `ln_f.*` | sama, dengan awalan `transformer.` | salin |
| `h.N.attn.c_attn.weight` (768, 2304) | `…attn.c_attn.weight` (2304, 768) | **transpose** |
| `h.N.attn.c_proj.weight`, `h.N.mlp.c_fc.weight`, `h.N.mlp.c_proj.weight` | sama | **transpose** |
| semua bias `c_attn`, `c_proj`, `c_fc` | sama | salin |
| `h.N.attn.bias` (1, 1, 1024, 1024) | — | **lewati** (buffer causal mask) |

Hasil [dijalankan]: 148 tensor disalin, 48 di antaranya ditranspos, 12 buffer dilewati. `Conv1D` (transformers `pytorch_utils.py`) menyimpan `weight` sebagai `(nx, nf)` = (in, out) dan menghitung `torch.addmm(bias, x, weight)`, sedangkan `nn.Linear` menyimpan (out, in). Di transformers 5.27.1, `state_dict()` `GPT2LMHeadModel` berisi 149 kunci (148 parameter + `lm_head.weight` yang berbagi dengan `wte`), tanpa buffer mask; buffer di berkas diabaikan lewat `_keys_to_ignore_on_load_unexpected = ["attn.bias", "crossattention.bias"]`.

**Pencocokan logit** dengan `GPT2LMHeadModel.from_pretrained` (attention default `sdpa`) untuk "Hello, my name is", "The capital of Indonesia is", "Saya suka makan nasi goreng": |Δ| maksimum 4,58·10⁻⁵ di semua posisi, rata-rata ±10⁻⁵, argmax sama di setiap posisi; rentang logit ±[−130, −28]. Toleransi yang wajar: 10⁻³ (logit GPT-2 bernilai puluhan sampai ratusan).

**Satu jebakan yang tidak terlihat:** nanoGPT memakai `vocab_size = 50304` (dibulatkan ke kelipatan 64) saat melatih dari nol, tetapi `from_pretrained` memaksa 50.257. Kelas yang dibuat dengan 50.304 tidak bisa menerima bobot resmi tanpa penyesuaian.

### 2.14 Memuat stories260K (format llama2.c)

`stories260K.pt` (1.061.090 byte) dimuat dengan `torch.load` default `weights_only=True` di torch 2.16.0 **tanpa error**. Isinya: `model` (48 tensor), `model_args` = `{dim: 64, n_layers: 5, n_heads: 8, n_kv_heads: 4, vocab_size: 512, multiple_of: 4, max_seq_len: 512, dropout: 0.05}`, `iter_num` = 98.000, `best_val_loss` = tensor(1,2968), dan `config` training (batch 128, `max_seq_len` 512, lr 10⁻³, `max_iters` 100.000, warmup 1.000, weight decay 0,01, β = (0,9; 0,99), clip 1,0, dtype bfloat16, `compile: True`, nama run `run2023_08_13_17_52_04`) [dijalankan]. `d_ff` 172 = \(4\lceil \lfloor 2\cdot 4\cdot 64/3\rfloor / 4\rceil\) = 4 × ⌈170/4⌉ (rumus `FeedForward` llama2.c dengan `multiple_of` 4).

Pemetaan ke preset Llama: buang awalan `_orig_mod.`; `tok_embeddings` → `wte` (= `lm_head`); `wq`, `wk`, `wv` → disambung jadi `c_attn` (128, 64); `wo` → `c_proj`; `feed_forward.w1/w2/w3` → `mlp.w1/w2/w3`; `attention_norm` → `ln_1`; `ffn_norm` → `ln_2`; `norm` → `ln_f`. `output.weight` identik dengan `tok_embeddings.weight` (`torch.equal` → True) sehingga cukup diabaikan. Bobot `.pt` dan `.bin` identik (selisih 0).

**Paritas** dengan inferensi numpy `run.c` (R01) pada tiga prompt: |Δlogit| maksimum 8,6·10⁻⁶, 6,7·10⁻⁶, 7,2·10⁻⁶. Top-1 berikutnya: "Once upon a time" → `,` (0,9688); "Tom had a red ball" → `.` (0,6127); "Lily and Ben were" → ` play` (0,3593).

### 2.15 Dari 260 ribu ke 124 juta ke miliaran parameter

Yang **tetap**: token → embedding → L blok (norm → attention → residual → norm → FFN → residual) → norm → unembedding → sampling; objektif tebak-token-berikutnya; loop training yang sama. Yang **berubah** saat skala naik (cukup disebut, detail di modul pemilik): data (M15), presisi bf16/fp8 dan optimizer seperti Muon (M16; nanochat memakai `MuonAdamW`), paralelisme banyak GPU (M16), efisiensi attention dan cache (GQA, sliding window, FlashAttention; M17–M18), MoE (M19), dan trik stabilitas (QK-norm, logit softcap; nanochat memakai softcap 15). Lab G7 membandingkan tiga titik bertanggal: stories260K (2023), GPT-2 124M (2019; ulang 2024 dengan llm.c), dan model miliaran parameter yang dibahas M20.

## 3. Detail arsitektur & layer

Nama variabel di tabel sama dengan kelas acuan R13 (dan dengan nanoGPT untuk preset GPT-2), supaya G1 dan `lab-shape-tracer` memakai label yang sama dengan kode. Shape ditulis untuk batch B dan panjang T. Semua jumlah parameter dicocokkan dengan `numel()` [dijalankan].

### 3.1 Preset `gpt2`: GPT-2 small (config resmi `openai-community/gpt2`: n_embd 768, n_head 12, n_layer 12, n_ctx 1024, vocab 50257, `layer_norm_epsilon` 1e-5, `activation_function` "gelu_new")

| Nama | Operasi | Hyperparameter | Shape keluaran | Parameter |
|---|---|---|---|---|
| `transformer.wte` | lookup embedding token | V = 50.257, d = 768 | (B, T, 768) | 38.597.376 |
| `transformer.wpe` | lookup posisi, ditambahkan | 1.024 × 768 | (B, T, 768) | 786.432 |
| `transformer.drop` | dropout | p = 0 (inferensi) | (B, T, 768) | 0 |
| `h[i].ln_1` | LayerNorm | eps 1e-5 | (B, T, 768) | 1.536 |
| `h[i].attn.c_attn` | Linear 768 → 2.304 (q, k, v) | 12 head × 64 | (B, T, 2304) | 1.771.776 |
| (dalam attn) | skor + causal mask + softmax | skala 1/√64 | (B, 12, T, T) | 0 |
| `h[i].attn.c_proj` | Linear 768 → 768 | init 0,02/√24 | (B, T, 768) | 590.592 |
| `h[i].ln_2` | LayerNorm | eps 1e-5 | (B, T, 768) | 1.536 |
| `h[i].mlp.c_fc` | Linear 768 → 3.072 | — | (B, T, 3072) | 2.362.368 |
| `h[i].mlp.gelu` | GELU tanh | `approximate="tanh"` | (B, T, 3072) | 0 |
| `h[i].mlp.c_proj` | Linear 3.072 → 768 | init 0,02/√24 | (B, T, 768) | 2.360.064 |
| subtotal satu blok | | \(12d^2+13d\) | | 7.087.872 |
| 12 blok | | | | 85.054.464 |
| `transformer.ln_f` | LayerNorm | | (B, T, 768) | 1.536 |
| `lm_head` | Linear 768 → 50.257, tanpa bias | berbagi dengan `wte` | (B, T, 50257) | 0 (berbagi) |
| **Total** | | | | **124.439.808** |

### 3.2 Preset `llama`: stories260K (`model_args` di `stories260K.pt`)

| Nama | Operasi | Hyperparameter | Shape keluaran | Parameter |
|---|---|---|---|---|
| `transformer.wte` | lookup | V = 512, d = 64 | (B, T, 64) | 32.768 |
| `h[i].ln_1` | RMSNorm | eps 1e-5 | (B, T, 64) | 64 |
| `h[i].attn.c_attn` | Linear 64 → 128 (q 64, k 32, v 32), tanpa bias | H = 8, K = 4, d_head = 8 | (B, T, 128) | 8.192 |
| (dalam attn) | RoPE pada q, k (θ = 10.000, pasangan (2i, 2i+1)) | — | q (B, 8, T, 8); k (B, 4, T, 8) | 0 |
| (dalam attn) | GQA: k, v diulang 2× (`repeat_interleave`) | head h ↔ KV head h // 2 | (B, 8, T, 8) | 0 |
| (dalam attn) | skor + causal mask + softmax | skala 1/√8 | (B, 8, T, T) | 0 |
| `h[i].attn.c_proj` | Linear 64 → 64 (`wo`) | — | (B, T, 64) | 4.096 |
| `h[i].ln_2` | RMSNorm | eps 1e-5 | (B, T, 64) | 64 |
| `h[i].mlp.w1`, `w3` | Linear 64 → 172 (gate, up) | `multiple_of` 4 | (B, T, 172) | 11.008 + 11.008 |
| (dalam FFN) | `silu(w1 x) * w3 x` | — | (B, T, 172) | 0 |
| `h[i].mlp.w2` | Linear 172 → 64 (down) | — | (B, T, 64) | 11.008 |
| subtotal satu blok | | | | 45.440 |
| 5 blok | | | | 227.200 |
| `transformer.ln_f` | RMSNorm | | (B, T, 64) | 64 |
| `lm_head` | Linear 64 → 512 | berbagi dengan `wte` | (B, T, 512) | 0 (berbagi) |
| **Total** | | | | **260.032** |

Berkas `stories260K.bin` (format llama2.c) = header 7 × int32 + 264.128 float32, termasuk 4.096 float tabel `freq_cis` warisan yang tidak dipakai (R01). Berkas `.pt` menyimpan 292.800 angka karena `output.weight` ikut tersimpan.

### 3.3 Konfigurasi `mini` (lab live) dan `smoke` (uji)

| Nama | `mini` (V 88, T 32, L 2, H 2, d 32) | `smoke` (V 88, T 16, L 2, H 2, d 16) |
|---|---|---|
| `wte` | (B, T, 32) — 2.816 | (B, T, 16) — 1.408 |
| `wpe` | 1.024 | 256 |
| `ln_1` + `ln_2` per blok | 128 | 64 |
| `attn.c_attn` per blok | (B, T, 96) — 3.168 | (B, T, 48) — 816 |
| `attn.c_proj` per blok | 1.056 | 272 |
| `mlp.c_fc` per blok | (B, T, 128) — 4.224 | (B, T, 64) — 1.088 |
| `mlp.c_proj` per blok | 4.128 | 1.040 |
| subtotal blok × 2 | 12.704 × 2 = 25.408 | 3.280 × 2 = 6.560 |
| `ln_f` | 64 | 32 |
| `lm_head` | (B, T, 88), berbagi | (B, T, 88), berbagi |
| **Total** | **29.312** | **8.256** |
| d_head; KV cache per token fp32 | 16; 512 byte | 8; 256 byte |

### 3.4 Alur satu iterasi training (struktur data yang setara dengan "layer" untuk loop)

| Tahap | Objek | Shape / nilai (mini, B = 16, T = 32) |
|---|---|---|
| `get_batch` | `x`, `y` (`int64`) | (16, 32) masing-masing |
| forward | `logits` | (16, 32, 88) |
| loss | skalar rata-rata 512 cross-entropy | awal ≈ 4,48 |
| backward | `.grad` di 29.312 parameter | — |
| clipping | norma total sebelum potong | dicatat |
| optimizer | AdamW: 2 tensor state per parameter | 58.624 angka state |
| scheduler | lr untuk iterasi berikutnya | warmup 50 → 3·10⁻³ → cosine → 3·10⁻⁴ |

## 4. Kode terverifikasi & referensi fungsi

Lingkungan: `.work/venv` (Python 3.12, torch 2.16.0+cpu, numpy 2.5.5, transformers 5.27.1, safetensors 0.8.0), `torch.set_num_threads(4)`, 24 Des 2026. Berkas acuan lengkap ada di `.work/scratch/riset-M13/py/`; builder memecahnya ke berkas proyek sesuai OWNERSHIP (komponen attention/blok milik M10/M12 diimpor, lihat §11.3).

### 4.1 `model.py` — satu kelas, dua preset [dijalankan]

Diverifikasi lewat: jumlah parameter keempat konfigurasi, paritas logit GPT-2 (|Δ| ≤ 4,6·10⁻⁵) dan stories260K (|Δ| ≤ 8,6·10⁻⁶), uji KV cache, smoke test. Versi ringkas (berkas lengkap: `gpt_m13.py`, ±230 baris dengan pemuat bobot):
```python
@dataclass
class GPTConfig:
    vocab_size: int = 88; block_size: int = 32; n_layer: int = 2; n_head: int = 2
    n_kv_head: int | None = None      # None -> = n_head (MHA); lebih kecil -> GQA
    n_embd: int = 32; d_ff: int | None = None
    style: str = "gpt2"                # "gpt2" | "llama"
    bias: bool = True; dropout: float = 0.0; norm_eps: float = 1e-5
    rope_theta: float = 10000.0; tie_weights: bool = True
    def __post_init__(self):
        if self.n_kv_head is None: self.n_kv_head = self.n_head
        if self.d_ff is None:          # gpt2: 4d; llama2.c: int(2*4d/3) dibulatkan ke kelipatan 4
            h = int(2 * 4 * self.n_embd / 3)
            self.d_ff = 4 * self.n_embd if self.style == "gpt2" else 4 * ((h + 3) // 4)

def apply_rope(x, cos, sin):           # x: (B, H, T, hd); pasangan (0,1),(2,3),... seperti llama2.c
    x1, x2 = x[..., 0::2], x[..., 1::2]
    return torch.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1).flatten(-2)

class CausalSelfAttention(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.n_head, self.n_kv_head, self.hd = cfg.n_head, cfg.n_kv_head, cfg.n_embd // cfg.n_head
        self.c_attn = nn.Linear(cfg.n_embd, (cfg.n_head + 2 * cfg.n_kv_head) * self.hd, bias=cfg.bias)
        self.c_proj = nn.Linear(cfg.n_embd, cfg.n_embd, bias=cfg.bias)
        self.use_rope = cfg.style == "llama"
    def forward(self, x, rope=None, cache=None, start_pos=0):
        B, T, C = x.shape
        q, k, v = self.c_attn(x).split([self.n_head * self.hd, self.n_kv_head * self.hd, self.n_kv_head * self.hd], dim=-1)
        q = q.view(B, T, self.n_head, self.hd).transpose(1, 2)          # (B, H, T, hd)
        k = k.view(B, T, self.n_kv_head, self.hd).transpose(1, 2)       # (B, K, T, hd)
        v = v.view(B, T, self.n_kv_head, self.hd).transpose(1, 2)
        if self.use_rope:
            cos, sin = rope[0][start_pos:start_pos + T], rope[1][start_pos:start_pos + T]
            q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        if cache is not None:                                           # KV cache: sambung K, V lama + baru
            if cache.get("k") is not None:
                k, v = torch.cat([cache["k"], k], 2), torch.cat([cache["v"], v], 2)
            cache["k"], cache["v"] = k, v
        if self.n_kv_head != self.n_head:                               # GQA: head h -> KV head h // rep
            rep = self.n_head // self.n_kv_head
            k, v = k.repeat_interleave(rep, 1), v.repeat_interleave(rep, 1)
        Tk = k.size(2)
        if Tk == T:
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        else:                                                           # query i melihat key j <= Tk-T+i
            mask = torch.ones(T, Tk, dtype=torch.bool, device=x.device).tril(diagonal=Tk - T)
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        return self.c_proj(y.transpose(1, 2).contiguous().view(B, T, C))

class GPT(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        mods = dict(wte=nn.Embedding(cfg.vocab_size, cfg.n_embd))
        if cfg.style == "gpt2":
            mods["wpe"] = nn.Embedding(cfg.block_size, cfg.n_embd)
        mods.update(drop=nn.Dropout(cfg.dropout),
                    h=nn.ModuleList([Block(cfg) for _ in range(cfg.n_layer)]),   # Block: pre-norm, attn + MLP/SwiGLU
                    ln_f=make_norm(cfg))                                          # LayerNorm atau RMSNorm
        self.transformer = nn.ModuleDict(mods)
        self.lm_head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)
        if cfg.tie_weights:
            self.transformer.wte.weight = self.lm_head.weight                    # weight tying
        if cfg.style == "llama":
            cos, sin = rope_cache(cfg.n_embd // cfg.n_head, cfg.block_size, cfg.rope_theta)
            self.register_buffer("rope_cos", cos, persistent=False)
            self.register_buffer("rope_sin", sin, persistent=False)
        self.apply(self._init_weights)                                           # N(0, 0.02), bias nol
        for pn, p in self.named_parameters():                                    # scaled residual init
            if pn.endswith("c_proj.weight") or pn.endswith("w2.weight"):
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * cfg.n_layer))
    def forward(self, idx, targets=None, cache=None):
        B, T = idx.shape
        start = cache["pos"] if cache is not None else 0
        assert start + T <= self.cfg.block_size
        x = self.transformer.wte(idx)                                            # (B, T, d)
        if self.cfg.style == "gpt2":
            x = x + self.transformer.wpe(torch.arange(start, start + T, device=idx.device))
        x = self.transformer.drop(x)
        rope = (self.rope_cos, self.rope_sin) if self.cfg.style == "llama" else None
        for i, block in enumerate(self.transformer.h):
            x = block(x, rope, cache["layers"][i] if cache is not None else None, start)
        logits = self.lm_head(self.transformer.ln_f(x))                          # (B, T, V)
        loss = None if targets is None else F.cross_entropy(
            logits.view(-1, logits.size(-1)), targets.view(-1), ignore_index=-1)
        if cache is not None:
            cache["pos"] += T
        return logits, loss
```
Keluaran pemeriksaan (dijalankan): `num_params()` gpt2-small 124439808 · stories260k 260032 · mini 29312 · smoke 8256.

### 4.2 `prepare_mini.py` dan `get_batch` [dijalankan]

```python
from llm_mini.bahasa_mini import VOCAB, corpus          # Fase 0B: salinan bahasa_mini_ref.py (R03)
EOS = VOCAB.index("</s>"); stoi = {w: i for i, w in enumerate(VOCAB)}
def to_stream(sents):                                   # kata ... . </s>  (tanpa <s>)
    return [t for s in sents for t in [stoi[w] for w in s] + [EOS]]
train_ids, val_ids = to_stream(corpus(20000, 1)), to_stream(corpus(2000, 2))
np.array(train_ids, dtype=np.uint16).tofile(os.path.join(out, "train.bin"))
np.array(val_ids, dtype=np.uint16).tofile(os.path.join(out, "val.bin"))
```
```text
train_tokens 142615 | val_tokens 14229 | train.bin 285230 byte | 0,26 detik
20 token pertama: budi membeli pintu . dia melihat pintu itu . </s> satu tambah lima sama dengan enam . </s> agus membeli
ID: [4, 55, 22, 2, 75, 58, 22, 69, 2, 1, 44, 82, 48, 83, 84, 49, 2, 1, 9, 55]
```

### 4.3 `train.py` beranotasi [smoke] (cabang GPU: [tidak dijalankan: mesin tanpa GPU])

Berkas acuan `train_ref.py` (±130 baris) dijalankan sebagai smoke test 20 iterasi dengan config `smoke`. Cabang `autocast` bf16/fp16, `GradScaler` aktif, `fused=True`, dan `--compile` tidak dijalankan (tanpa GPU; inductor gagal tanpa MSVC, §4.9 kartu `torch.compile`). Inti loop:
```python
torch.set_float32_matmul_precision("high")
ctx = nullcontext() if device_type == "cpu" or dtype == "float32" else torch.amp.autocast(device_type=device_type, dtype=ptdtype)
scaler = torch.amp.GradScaler(device_type, enabled=(dtype == "float16"))     # bukan torch.cuda.amp.GradScaler
decay    = [p for p in model.parameters() if p.dim() >= 2]                    # bobot matriks + embedding
no_decay = [p for p in model.parameters() if p.dim() < 2]                     # bias + gain norm
optimizer = torch.optim.AdamW([{"params": decay, "weight_decay": 0.1},
                               {"params": no_decay, "weight_decay": 0.0}], lr=lr, betas=(0.9, 0.95),
                              fused=(device_type == "cuda"))
raw_model = model
if compile: model = torch.compile(model)                                      # default False di CPU/Windows
X, Y = get_batch("train")
for it in range(max_iters + 1):
    for g in optimizer.param_groups: g["lr"] = get_lr(it)                     # warmup + cosine
    if it % eval_interval == 0 or it == max_iters:
        ev = estimate_loss()                                                  # no_grad, eval(), rata-rata eval_iters batch
        if ev["val"] < best_val and it > 0:
            best_val = ev["val"]
            torch.save({"model": raw_model.state_dict(), "optimizer": optimizer.state_dict(),
                        "model_args": dataclasses.asdict(cfg),                # dict, bukan objek dataclass
                        "iter_num": it, "best_val_loss": best_val}, os.path.join(out_dir, "ckpt.pt"))
    if it == max_iters: break
    for micro in range(grad_accum):
        with ctx:
            _, loss = model(X, Y)
            loss = loss / grad_accum                                          # akumulasi: bagi K
        X, Y = get_batch("train")                                             # prefetch batch berikutnya
        scaler.scale(loss).backward()
    if grad_clip > 0:
        scaler.unscale_(optimizer)                                            # wajib sebelum clipping bila fp16
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)  # norma SEBELUM dipotong
    scaler.step(optimizer); scaler.update()
    optimizer.zero_grad(set_to_none=True)
```
Keluaran smoke nyata (`--max_iters 20 --n_embd 16 --block_size 16 --lr 1e-2 --warmup_iters 2`):
```text
parameter: 8,256 | token per iterasi: 256
iter 0: train 4.4865 | val 4.4855
iter 0: loss 4.4917 | lr 3.33e-03 | norm 1.266 | 31.7 ms/iter
iter 10: train 3.8113 | val 3.8083
iter 20: train 3.5882 | val 3.5975
```
Perubahan terhadap `train.py` nanoGPT yang diperlukan untuk torch 2.16: `torch.cuda.amp.GradScaler(enabled=...)` → `torch.amp.GradScaler("cuda", enabled=...)` (yang lama memicu peringatan deprecated); `compile = True` → default `False` di CPU/Windows; checkpoint menyimpan `dict`, bukan objek; `torch.load` tidak perlu `weights_only=False` untuk checkpoint semacam ini.

### 4.4 `sample.py` dan `generate` dengan KV cache [dijalankan]

```python
@torch.inference_mode()
def generate(model, idx, max_new_tokens, temperature=1.0, top_k=None, use_cache=False, generator=None):
    model.eval()
    if not use_cache:
        for _ in range(max_new_tokens):
            idx_cond = idx if idx.size(1) <= model.cfg.block_size else idx[:, -model.cfg.block_size:]
            logits, _ = model(idx_cond)                                   # forward penuh tiap langkah
            idx = torch.cat([idx, sample_next(logits[:, -1, :], temperature, top_k, generator)], dim=1)
        return idx
    assert idx.size(1) + max_new_tokens <= model.cfg.block_size + 1   # posisi terlatih tidak bisa digeser
    cache = {"pos": 0, "layers": [dict() for _ in range(model.cfg.n_layer)]}
    logits, _ = model(idx, cache=cache)                                   # prefill: seluruh prompt sekaligus
    for i in range(max_new_tokens):
        nxt = sample_next(logits[:, -1, :], temperature, top_k, generator)
        idx = torch.cat([idx, nxt], dim=1)
        if i < max_new_tokens - 1:
            logits, _ = model(nxt, cache=cache)                           # decode: hanya token baru
    return idx

def sample_next(logits, temperature=1.0, top_k=None, generator=None):
    if temperature == 0:
        return logits.argmax(dim=-1, keepdim=True)
    logits = logits / temperature
    if top_k is not None:
        v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
        logits = logits.masked_fill(logits < v[:, [-1]], float("-inf"))
    return torch.multinomial(F.softmax(logits, dim=-1), num_samples=1, generator=generator)
```
`sample_ref.py` (memuat `ckpt.pt` hasil smoke dengan `torch.load` default, `--kv_cache`): `</s> nasi tambah lari dapur di . </s> agus </s> satu roti ucok` — kacau, sesuai harapan sesudah 20 iterasi.

### 4.5 `code/muat_gpt2.py` [dijalankan]

```python
from safetensors.torch import load_file
from transformers import AutoTokenizer, GPT2LMHeadModel
TRANSPOSED = ("attn.c_attn.weight", "attn.c_proj.weight", "mlp.c_fc.weight", "mlp.c_proj.weight")
hf_sd = load_file(snapshot_dir + "model.safetensors")       # 160 tensor, 137.022.720 angka
model = GPT(GPTConfig(**PRESETS["gpt2-small"])); sd = model.state_dict()
for k, v in hf_sd.items():
    if k.endswith(".attn.bias") or k.endswith(".attn.masked_bias"):
        continue                                            # buffer mask (1,1,1024,1024), bukan parameter
    kk = "transformer." + k
    sd[kk].copy_(v.t() if kk.endswith(TRANSPOSED) else v)    # Conv1D (in,out) -> Linear (out,in)
hf = GPT2LMHeadModel.from_pretrained(snapshot_dir).eval()   # atau "openai-community/gpt2"
with torch.inference_mode():
    d = (hf(ids).logits - model(ids)[0]).abs().max()
```
```text
own_num_params 124439808 | hf.num_parameters() 124439808 | lm_head berbagi dengan wte: True
load: 148 disalin, 48 ditranspos, 12 buffer dilewati | HF c_attn: Conv1D weight [768, 2304] | attn impl: sdpa
'Hello, my name is'            max|Δ| 4.58e-05  argmax sama di semua posisi  top-5: ' John' 0.0099, ' K' 0.0082, ' J' 0.0076
'The capital of Indonesia is'  max|Δ| 4.58e-05  argmax sama                  top-5: ' the' 0.0965, ' a' 0.0541, ' now' 0.0365
'Saya suka makan nasi goreng'  max|Δ| 4.58e-05  argmax sama                  top-5: '.' 0.0551, 'i' 0.0321, 'a' 0.0265
KV cache GPT-2 (greedy 24 token): token identik, max|Δlogit| 1.83e-04
"Hello, my name is John. I'm a writer, and I'm a writer. I'm a writer. I'm a writer. I"
```
Memori: `load_file` ±550 MB + model sendiri ±500 MB; model HF dimuat sesudah model sendiri dihapus agar puncak ±1,1 GB (aman di batas 3 GB per proses). Unduhan pertama 548 MB (`model.safetensors`); di mesin pembuat sudah ada di cache HF.

### 4.6 `code/stories260k_torch.py` [dijalankan]

```python
ck = torch.load("stories260K/stories260K.pt", map_location="cpu")    # default weights_only=True: berhasil
sd0 = {k.removeprefix("_orig_mod."): v for k, v in ck["model"].items()}   # awalan dari torch.compile
model = GPT(GPTConfig(**PRESETS["stories260k"])); sd = model.state_dict()
with torch.no_grad():
    sd["transformer.wte.weight"].copy_(sd0["tok_embeddings.weight"])   # = lm_head; output.weight diabaikan
    for i in range(5):
        p, q = f"layers.{i}.", f"transformer.h.{i}."
        sd[q + "attn.c_attn.weight"].copy_(torch.cat([sd0[p + "attention.wq.weight"],
                                                      sd0[p + "attention.wk.weight"],
                                                      sd0[p + "attention.wv.weight"]], dim=0))  # (128, 64)
        sd[q + "attn.c_proj.weight"].copy_(sd0[p + "attention.wo.weight"])
        for w in ("w1", "w2", "w3"):
            sd[q + f"mlp.{w}.weight"].copy_(sd0[p + f"feed_forward.{w}.weight"])
        sd[q + "ln_1.weight"].copy_(sd0[p + "attention_norm.weight"])
        sd[q + "ln_2.weight"].copy_(sd0[p + "ffn_norm.weight"])
    sd["transformer.ln_f.weight"].copy_(sd0["norm.weight"])
```
```text
DEFAULT LOAD OK; keys: ['model', 'model_args', 'iter_num', 'best_val_loss', 'config']
tied_equal True | awalan _orig_mod. True | num_params 260032 | numel di .pt 292800
Once upon a time   [1, 403, 407, 261, 378]                 max|Δ| vs numpy run.c 8.6e-06  top: ',' 0.968794, ' there' 0.028729
Tom had a red ball [1, 274, 287, 381, 261, 352, 266, 268, 388]  6.7e-06  top: '.' 0.612654, ' named' 0.079914
Lily and Ben were  [1, 317, 269, 368, 302, 382, 276]       7.2e-06  top: ' play' 0.359289, ' t' 0.200742
```
Skrip menulis vektor paritas untuk JavaScript (`paritas_260k` di sidecar). Tokenizer memakai `tok512.bin` dengan semantik `run.c` (R01: BOS id 1, spasi dummy-prefix, merge berdasarkan skor); `sentencepiece` 0.2.3 dan `tok512.model` (7.645 byte) juga tersedia sebagai pembanding.

### 4.7 `code/kv_cache_uji.py` [dijalankan]

```python
a, la = generate(model, ids, 64, temperature=0, use_cache=False, return_logits=True)
b, lb = generate(model, ids, 64, temperature=0, use_cache=True,  return_logits=True)
assert torch.equal(a, b)                                            # token identik
assert max((x - y).abs().max() for x, y in zip(la, lb)) < 1e-4       # logit sama s.d. pembulatan float32
```
```text
Once upon a time   identik True  max|Δlogit| 1.91e-05
Tom had a red ball identik True  max|Δlogit| 1.34e-05
Lily and Ben were  identik True  max|Δlogit| 1.74e-05
waktu dari BOS (Python, 4 thread): N=64 0.397s vs 0.297s | N=256 2.868s vs 1.214s | N=511 11.513s vs 2.307s
```

### 4.8 `project/tests/test_smoke_pretrain.py` [dijalankan]

Empat uji (berkas acuan `test_smoke_pretrain_ref.py`, bisa dijalankan dengan pytest atau `python` langsung): jumlah parameter = 8.256; loss awal dalam ±0,1 dari ln 88; rata-rata 5 loss terakhir dari 20 langkah < loss pertama − 0,5 dan < 60 detik; generasi greedy dengan dan tanpa cache identik.
```text
LULUS test_param_count
LULUS test_initial_loss_near_lnV
LULUS test_loss_decreases_20_steps
LULUS test_kv_cache_identical
total 4.76 dtk
```

### 4.9 Kartu fungsi (`meta.fns`)

Signature dibaca dengan `inspect.signature` di venv kursus [introspeksi]; perilaku yang disebut "diuji" sudah dijalankan. URL dokumentasi PyTorch `docs.pytorch.org/docs/stable/...` dialihkan ke `.../docs/2.16/...` (dicek 24 Des 2026).

**`torch.nn.ModuleList`** — torch 2.16.0
- Signature: `torch.nn.ModuleList(modules: Iterable[Module] | None = None)`.

| Parameter | Tipe | Default | Arti |
|---|---|---|---|
| `modules` | iterable `Module` | `None` | daftar submodul awal |

- Return: kontainer berindeks; mendukung `append`, `extend`, `insert`, iterasi, `len`, indeks. Submodul **terdaftar**: parameternya ikut `model.parameters()`, `state_dict()` (kunci `h.0.…`, `h.1.…`), dan `.to(device)`.
- Jebakan: list Python biasa (`self.h = [Block() …]`) tidak mendaftarkan apa pun; optimizer tidak melihat parameternya dan `state_dict` kosong. `ModuleList` tidak punya `forward`; loop ditulis sendiri.
- Dok: https://docs.pytorch.org/docs/stable/generated/torch.nn.ModuleList.html

**`torch.nn.ModuleDict`** — torch 2.16.0
- Signature: `torch.nn.ModuleDict(modules: Mapping[str, Module] | None = None)`.

| Parameter | Tipe | Default | Arti |
|---|---|---|---|
| `modules` | mapping `str → Module` | `None` | submodul bernama |

- Return: kontainer berkunci string yang mempertahankan urutan sisipan; nama kunci menjadi awalan `state_dict` (`transformer.wte.weight`).
- Jebakan: nilai `None` tidak bisa disimpan; modul opsional (mis. `wpe` hanya untuk preset GPT-2) ditambahkan secara kondisional. Kunci harus string (nanochat memakai `str(i)` untuk value embedding per layer). Nama kunci menentukan kecocokan dengan checkpoint lain; nama `transformer.h.N.attn.c_attn` dipilih agar sama dengan nanoGPT/HF.
- Dok: https://docs.pytorch.org/docs/stable/generated/torch.nn.ModuleDict.html

**`torch.amp.autocast`** — torch 2.16.0
- Signature: `torch.amp.autocast(device_type: str, dtype: torch.dtype | None = None, enabled: bool = True, cache_enabled: bool | None = None)`; dipakai sebagai context manager atau dekorator.

| Parameter | Tipe | Default | Arti |
|---|---|---|---|
| `device_type` | str | wajib | `"cuda"`, `"cpu"`, `"xpu"`, … |
| `dtype` | `torch.dtype` | `None` (default perangkat) | `torch.bfloat16` atau `torch.float16` |
| `enabled` | bool | `True` | mematikan tanpa mengubah kode |
| `cache_enabled` | bool | `None` | cache salinan bobot ter-cast di dalam region |

- Return: context manager; operasi di dalamnya berjalan dalam dtype yang dipilih per operasi (matmul turun ke dtype pilihan; sebagian operasi tetap float32 sesuai daftar "Autocast Op Reference" di dokumentasi — daftar persisnya tidak disalin di sini).
- Jebakan: bungkus **forward + loss saja**, bukan backward (docstring: "Backward passes under autocast are not recommended"). `float16` butuh `torch.amp.GradScaler`; `bfloat16` tidak. `torch.cuda.amp.autocast(...)` masih ada tetapi memicu peringatan deprecated (diuji). nanochat sengaja tidak memakai autocast: README-nya menyatakan presisi dikelola eksplisit lewat `COMPUTE_DTYPE` dan `Linear` kustom yang meng-cast bobot.
- Dok: https://docs.pytorch.org/docs/stable/amp.html

**`torch.compile`** — torch 2.16.0
- Signature: `torch.compile(model=None, *, fullgraph=False, dynamic=None, backend=None, mode=None, options=None, name=None, disable=False, recompile_limit=None, isolate_recompiles=False, dynamic_shapes=None)`.

| Parameter | Tipe | Default | Arti |
|---|---|---|---|
| `model` | callable / `nn.Module` | `None` | yang dikompilasi; `None` → dipakai sebagai dekorator |
| `fullgraph` | bool | `False` | `True` → error bila ada graph break |
| `dynamic` | bool \| None | `None` | shape dinamis (otomatis bila None) |
| `backend` | str \| callable \| None | `None` | `None` = `"inductor"` (docstring: `"inductor" is the default backend`); `"eager"`, `"aot_eager"` untuk debug |
| `mode` | str \| None | `None` | mis. `"reduce-overhead"`, `"max-autotune"` |
| `options` | dict | `None` | opsi backend |
| `disable` | bool | `False` | jadikan no-op |
| `name`, `recompile_limit`, `isolate_recompiles`, `dynamic_shapes` | — | — | parameter baru di 2.16 (tidak dibahas di M13) |

- Return: `OptimizedModule` yang membungkus modul asli (`._orig_mod`).
- Jebakan (diuji): (1) di Windows tanpa MSVC, `torch.compile(model)` lalu forward → `InductorError: InvalidCxxCompiler: Compiler: cl is not found` (±50 detik); README nanoGPT sendiri menyarankan `--compile=False` di platform tanpa dukungan. (2) `state_dict()` modul ter-compile berawalan `_orig_mod.` (backend `"eager"` dan `"aot_eager"` diuji), sumber awalan di `stories260K.pt`; simpan `raw_model.state_dict()`. (3) Kompilasi pertama lambat (5,6 detik untuk backend eager pada model 8K parameter). (4) `torch.jit.script/trace` sudah dihapus di 2.16 (FACTS); `torch.compile` dan `torch.export` penggantinya.
- Dok: https://docs.pytorch.org/docs/stable/generated/torch.compile.html (→ 2.16, judul halaman "torch.compile — PyTorch 2.16 documentation")

**`numpy.memmap`** — numpy 2.5.5
- Signature: `numpy.memmap(filename, dtype=numpy.uint8, mode='r+', offset=0, shape=None, order='C')`.

| Parameter | Tipe | Default | Arti |
|---|---|---|---|
| `filename` | str / path / file | wajib | berkas biner |
| `dtype` | dtype | `uint8` | **harus** sama dengan saat menulis (`uint16` di kursus) |
| `mode` | str | `'r+'` | `'r'` baca saja, `'r+'` baca-tulis, `'w+'` buat baru, `'c'` copy-on-write |
| `offset` | int | 0 | byte awal (melewati header) |
| `shape` | tuple | `None` | `None` → 1D sepanjang berkas |
| `order` | str | `'C'` | urutan memori |

- Return: subkelas `ndarray` yang membaca dari disk sesuai kebutuhan; irisan `data[i:i+T]` hanya memuat bagian itu.
- Jebakan: default `mode='r+'` bisa **mengubah berkas data** bila array ditulisi; pakai `mode='r'`. Default `dtype=uint8` membaca `train.bin` `uint16` sebagai byte, sehingga panjang ganda dan ID kacau tanpa error. nanoGPT membuat ulang memmap setiap batch untuk menghindari kebocoran memori (komentar di `get_batch`). Irisan harus di-`astype(np.int64)` sebelum `torch.from_numpy` karena embedding butuh `long`.
- Dok: https://numpy.org/doc/stable/reference/generated/numpy.memmap.html

**`torch.save`** — torch 2.16.0
- Signature: `torch.save(obj, f, pickle_module=pickle, pickle_protocol=2, _use_new_zipfile_serialization=True, _disable_byteorder_record=False)`.

| Parameter | Tipe | Default | Arti |
|---|---|---|---|
| `obj` | objek | wajib | biasanya dict checkpoint |
| `f` | path / file-like | wajib | tujuan |
| `pickle_module` | modul | `pickle` | — |
| `pickle_protocol` | int | 2 | — |

- Return: `None`; berkas zip berisi pickle + storage tensor. Tensor yang berbagi storage disimpan sekali dan pembagiannya dipertahankan.
- Jebakan (diuji): `state_dict()` model dengan weight tying memuat **dua kunci** (`transformer.wte.weight` dan `lm_head.weight`); sesudah `load_state_dict`, pembagian tetap utuh (`data_ptr` sama). Menyimpan objek non-primitif (dataclass, `argparse.Namespace`) membuat berkas tidak bisa dimuat dengan `weights_only=True`; simpan `dataclasses.asdict(cfg)`.
- Dok: https://docs.pytorch.org/docs/stable/generated/torch.save.html

**`torch.load`** — torch 2.16.0
- Signature: `torch.load(f, map_location=None, pickle_module=None, *, weights_only=None, mmap=None, **pickle_load_args)`; docstring: `weights_only=True` adalah perilaku default.

| Parameter | Tipe | Default | Arti |
|---|---|---|---|
| `f` | path / file-like | wajib | sumber |
| `map_location` | str / device / dict / callable | `None` | mis. `"cpu"` untuk checkpoint GPU |
| `weights_only` | bool \| None | `None` → True | batasi unpickler ke tensor dan tipe primitif |
| `mmap` | bool \| None | `None` | petakan storage dari disk alih-alih menyalin |

- Return: objek yang disimpan.
- Jebakan (diuji): `stories260K.pt` dan checkpoint dict R13 dimuat dengan default; checkpoint berisi objek dataclass → `UnpicklingError: Weights only load failed…`. `weights_only=False` hanya untuk berkas tepercaya (pickle bisa mengeksekusi kode). Default berubah sejak torch 2.6 (rilis 2025-01-29 menurut `upload_time` PyPI; tanggal ini tidak tercantum di FACTS). Arsip TorchScript tidak bisa dimuat lagi di 2.16 (FACTS).
- Dok: https://docs.pytorch.org/docs/stable/generated/torch.load.html; https://docs.pytorch.org/docs/stable/notes/serialization.html

**`torch.inference_mode`** — torch 2.16.0
- Signature: `torch.inference_mode(mode: bool = True)`; context manager atau dekorator.

| Parameter | Tipe | Default | Arti |
|---|---|---|---|
| `mode` | bool | `True` | `False` → tidak berefek |

- Return: context manager yang mematikan autograd **dan** pelacakan view/version counter (lebih hemat dari `no_grad`).
- Jebakan: tensor yang dibuat di dalam `inference_mode` tidak bisa dipakai di komputasi yang direkam autograd sesudahnya (docstring: "more restrictive"); untuk `estimate_loss()` di tengah training, `torch.no_grad()` lebih aman (pola nanoGPT). Tidak mengganti `model.eval()`: dropout tetap aktif kalau model masih mode train. nanochat memakai `@torch.inference_mode()` pada `generate`.
- Dok: https://docs.pytorch.org/docs/stable/generated/torch.autograd.grad_mode.inference_mode.html

**`transformers.GPT2LMHeadModel.from_pretrained`** — transformers 5.27.1
- Signature: `from_pretrained(pretrained_model_name_or_path, *model_args, config=None, cache_dir=None, ignore_mismatched_sizes=False, force_download=False, local_files_only=False, token=None, revision='main', use_safetensors=None, weights_only=True, fusion_config=None, disable_mmap=None, **kwargs)`.

| Parameter | Tipe | Default | Arti |
|---|---|---|---|
| `pretrained_model_name_or_path` | str / path | wajib | `"openai-community/gpt2"` atau folder snapshot |
| `config` | config / path | `None` | config pengganti |
| `cache_dir` | path | `None` | default `HF_HOME` |
| `local_files_only` | bool | `False` | tanpa jaringan |
| `token`, `revision` | — | `None`, `'main'` | akses dan versi (pin commit untuk reprodusibilitas) |
| `use_safetensors` | bool | `None` | utamakan safetensors |
| `weights_only` | bool | `True` | berlaku untuk berkas `.bin` pickle |
| `**kwargs` | — | — | mis. `dtype=…` (v5 mengganti `torch_dtype`), `attn_implementation="eager"` |

- Return: `GPT2LMHeadModel` dalam mode eval; `num_parameters()` = 124.439.808; `lm_head.weight` berbagi dengan `transformer.wte.weight`; `c_attn` bertipe `Conv1D` dengan weight (768, 2304) [diuji].
- Jebakan: attention default `sdpa` (peta attention kosong bila `output_attentions=True`; pakai `attn_implementation="eager"`, FACTS); `transformer.h[i].attn.c_attn.weight` berorientasi (in, out); pakai nama repo kanonik `openai-community/gpt2` (dipakai FACTS dan cache HF mesin pembuat); v5 hanya mendukung backend torch.
- Dok: https://huggingface.co/docs/transformers/model_doc/gpt2

**`torch.set_float32_matmul_precision`** — torch 2.16.0
- Signature: `torch.set_float32_matmul_precision(precision: str) -> None`; pasangannya `torch.get_float32_matmul_precision()` (default `"highest"`, diuji).

| Parameter | Tipe | Default | Arti |
|---|---|---|---|
| `precision` | str | — | `"highest"` (float32 penuh), `"high"` (TF32 atau dua bfloat16 bila tersedia), `"medium"` (bfloat16 bila tersedia) |

- Return: `None`; pengaturan global proses.
- Jebakan: hanya memengaruhi matmul **float32**; tidak berpengaruh pada region autocast bf16. Di CPU tanpa kernel yang sesuai, docstring menyatakan perhitungan diperlakukan seperti "highest". torch 2.16 juga punya API per-backend `torch.backends.cuda.matmul.fp32_precision` (default `"ieee"`) dan `torch.backends.mkldnn.matmul.fp32_precision` (diintrospeksi); nanoGPT memakai flag lama `torch.backends.cuda.matmul.allow_tf32 = True` yang masih bisa dibaca/ditulis tanpa peringatan di 2.16.0 (diuji).
- Dok: https://docs.pytorch.org/docs/stable/generated/torch.set_float32_matmul_precision.html

## 5. Angka penting & praktik industri

### 5.1 Hyperparameter acuan (semua dari sumber primer yang dibuka 24 Des 2026)

| Run | Arsitektur | Batch (token/langkah) | lr / jadwal | Lain-lain | Sumber |
|---|---|---|---|---|---|
| GPT-1 (2018) | 12 layer, d 768, 12 head, FFN 3.072, posisi terlatih, GELU | 64 × 512 = 32.768 | Adam, maks 2,5·10⁻⁴, warmup linear 2.000 update lalu cosine ke 0; 100 epoch | init N(0; 0,02); BPE 40.000 merge; dropout 0,1; BooksCorpus (>7.000 buku) | paper GPT-1 §4.1 (PDF) |
| GPT-2 (2019) | pre-LN + LN akhir; 117M/345M/762M/1542M menurut Tabel 2 (L 12/24/36/48; d 768/1024/1280/1600) | batch 512, konteks 1.024 | tidak dirinci di paper | skala residual 1/√N; vocab 50.257 | paper GPT-2 §2.3 (PDF) |
| nanoGPT `train_gpt2.py` | GPT-2 124M | 12 × 1.024 × 40 = 491.520 | 6·10⁻⁴, warmup 2.000, cosine ke 6·10⁻⁵ pada 600.000 | AdamW β (0,9; 0,95), wd 0,1, clip 1,0, bf16 bila didukung | `config/train_gpt2.py`, `train.py` |
| nanoGPT shakespeare_char | 6L, 6H, d 384, konteks 256, dropout 0,2 | 64 × 256 = 16.384 | 10⁻³, warmup 100, cosine ke 10⁻⁴ pada 5.000 | β₂ 0,99 ("tokens per iter is small") | `config/train_shakespeare_char.py` |
| stories260K (llama2.c, 13 Agu 2023) | d 64, 5L, 8H, 4 KV head, konteks 512, `multiple_of` 4, dropout 0,05 | 128 × 512 = 65.536 | 10⁻³, warmup 1.000, cosine ke 0 pada 100.000 | AdamW β (0,9; 0,99), wd 0,01, clip 1,0, bf16, `compile: True` | `stories260K.pt['config']` |
| llm.c GPT-2 124M (2024-05-28) | GPT-2 124M | 64 × 1.024 × 8 GPU = 524.288 | lr 6·10⁻⁴ (`-l 0.0006`), warmup 700 (`-u 700`), meluruh ke 0 di akhir training (`-q 0.0`; usage `train_gpt2.cu`: "learning rate decay: final fraction, at end of training") | wd 0,1 (`-c 0.1`), ZeRO-1, recompute GeLU; 10B token FineWeb | Discussion #481 |
| nanochat speedrun (commit `92d63d4`) | d24, rotary, QK-norm, ReLU², untied, GQA, sliding window `"SSSL"`, softcap 15 | total 1M token (entri leaderboard #3, 5 Feb 2026) | MuonAdamW (Muon lr matriks 0,02; AdamW untuk embedding/lm_head/skalar) | `--target-param-data-ratio=8`, `--fp8`, `--device-batch-size=16` | `runs/speedrun.sh`, `nanochat/gpt.py`, README |
| nanochat `runcpu.sh` (disetel 17 Jan 2026) | depth 6, head-dim 64, window L, seq 512 | total 16.384 | 5.000 iterasi | ±30 menit di MacBook Pro M3 Max | `runs/runcpu.sh` |

**Aturan praktis tertulis** (README llama2.c, "brief training guide"): total batch per update "somewhere around 100K tokens for medium-sized applications", "for large training (e.g. GPTs/LLamas) it is usually ~0.5M"; lr "as high as your training allows", "3e-4 is a safe choice in most medium-sized applications", jaringan sangat kecil bisa memakai 10⁻³ atau lebih. Ini aturan praktis penulis repo, bukan hukum.

### 5.2 Hasil training yang dipublikasikan (untuk `s-hasil-publik`)

| Repo / run | Hasil | Perangkat keras dan lama | Tanggal sumber |
|---|---|---|---|
| nanoGPT GPT-2 124M di OpenWebText | loss ±2,85 | 1 node 8×A100 40GB, ±4 hari | README (catatan "Update Nov 2025") |
| Baseline checkpoint OpenAI di OWT (nanoGPT) | train/val: 124M 3,11/3,12; 350M 2,85/2,84; 774M 2,66/2,67; 1558M 2,56/2,54 | evaluasi saja | README |
| nanoGPT shakespeare_char | val terbaik 1,4697 | 1 A100, ±3 menit | README |
| nanoGPT shakespeare_char versi CPU (4L/4H/128d, konteks 64, 2.000 iterasi) | loss 1,88 | CPU, ±3 menit | README |
| llm.c GPT-2 124M | melampaui checkpoint OpenAI pada val FineWeb; HellaSwag 29,9 (GPT-2 124M: 29,4; GPT-3 Small: 33,7 dengan 300B token) | 1 node 8×A100 80GB SXM, ±90 menit, ±$14/jam → ±$20, MFU hingga ±60% | 2024-05-28 |
| stories260K | val loss 1,297 (checkpoint: 1,2968 pada iterasi 98.000) | seri tinyllamas: "a few hours" di 4×A100 40GB (model 110M ±24 jam) | README llama2.c; config run 2023-08-13 |
| nanochat "time to GPT-2" (CORE > 0,256525 = skor CORE GPT-2 **1.6B** menurut README, bukan GPT-2 124M) | 3,04 jam (#1, 29 Jan 2026) → 2,91 (2 Feb, +fp8) → 2,76 (5 Feb, batch 1M) → 2,02 (4 Mar, data ClimbMix) → 1,80 (9 Mar) → 1,65 jam (#6, 14 Mar 2026, "autoresearch round 2") | 1 node 8×H100; ±$3/GPU/jam → ±$24/jam → "so 2 hours is ~$48"; spot ±$15; GPT-2 2019 ±$43.000 (klaim README) | README commit `92d63d4` |
| nanochat speedrun model | "a 4e19 FLOPs capability model … a bit like talking to a kindergartener" | — | README |
| microgpt | 1.000 langkah: loss ±3,3 → ±2,37 (nama, vocab 27, 4.192 parameter) | ±1 menit di MacBook | 2026-02-12 |

Cara membaca: angka-angka ini **tidak bisa dibandingkan langsung** — dataset (OWT, FineWeb, TinyStories, nama), tokenizer (50.257, 32.768, 512, 27 karakter), dan metrik (loss nat per token, `val_bpb`, CORE, HellaSwag) berbeda. Loss stories260K 1,297 tidak "lebih baik" daripada GPT-2 3,11; teks cerita anak dengan vocabulary 512 jauh lebih mudah ditebak. nanochat memakai `val_bpb` (bit per byte) justru karena tidak bergantung pada ukuran vocabulary.

### 5.3 Biaya dan perangkat keras (praktik industri skala kecil)

- Harga sewa yang dikutip repo: 8×A100 80GB ±$14/jam (Lambda, Mei 2024, llm.c #481); 8×H100 ±$24/jam (±$3/GPU/jam, README nanochat 2026). Angka ini milik penulis repo pada tanggalnya, bukan harga pasar terkini.
- Throughput turunan (dihitung dari angka llm.c: 10B token / 90 menit): ±1,85 juta token/detik pada 8×A100 untuk model 124M. Dipakai `lab-anatomi-training` sebagai preset "llm.c 2024" dengan label "diturunkan".
- Mesin pembuat kursus (CPU i7-12700H, 4 thread torch): model `mini` 29.312 parameter, B × T = 512 token per langkah → 3.000 langkah dalam 39,8 detik (±38.600 token/detik). Ini batas atas wajar untuk demo CPU; browser akan lebih lambat (§7.7).
- *Aturan praktis* biaya ≈ 6 × parameter × token FLOPs untuk training adalah milik M12/M16 (hitungan FLOPs); M13 hanya menautnya.

## 6. Perkembangan terbaru 2025–2026

Modul ini fondasi; bagian ini sengaja pendek dan hanya memuat perubahan yang memengaruhi kode atau rujukan modul.

| Tanggal | Peristiwa | Sumber primer | Mengapa penting untuk M13 |
|---|---|---|---|
| 2025-01-29 | torch 2.6.0: `torch.load` default `weights_only=True` | PyPI (`upload_time` 2025-01-29) + perilaku diuji di 2.16 | checkpoint harus berupa dict tensor + tipe primitif; `stories260K.pt` lolos |
| 2025-10-13 | nanochat dibuat; README: "covers all major LLM stages including tokenization, pretraining, finetuning, evaluation, and inference" (ada juga `scripts/chat_rl.py`) | GitHub API `created_at`; README | acuan tahapan dan skala; bukan kode M13 |
| 2025-11-12 | nanoGPT diberi catatan "very old and deprecated", mengarahkan ke nanochat | commit `3adf61e` dan README | nanoGPT tetap acuan pedagogis paling mudah dibaca, tetapi tidak dirawat |
| 2026-01-26 | transformers v5 (hanya torch; `torch_dtype` → `dtype`) | FACTS/R00 | `GPT2LMHeadModel` 5.27.1: 149 kunci `state_dict`, buffer mask diabaikan saat memuat |
| 2026-01-29 → 2026-03-14 | nanochat "time to GPT-2" turun 3,04 → 1,65 jam (fp8, batch 1M token, dataset NVIDIA ClimbMix, dua putaran "autoresearch") | README leaderboard | angka biaya/waktu untuk `s-hasil-publik` dan G7 |
| 2026-02-01 | Panduan "Beating GPT-2 for <<$100: the nanochat journey" (Discussion #481 repo nanochat) | daftar Guides di README | bacaan lanjutan `s-repo-acuan` |
| 2026-02-12 | microgpt: 200 baris Python murni tanpa dependensi (dataset, tokenizer, autograd, GPT mirip GPT-2 dengan RMSNorm/ReLU/tanpa bias, Adam, loop training dan inferensi) | blog karpathy.github.io + gist | "seluruh algoritma dalam satu halaman"; memakai KV cache bahkan saat training |
| 2026-07-03 | commit terakhir nanochat `92d63d4` ("clean up fragile code"); `gpt.py` memuat smear, backout, value embedding, `resid_lambdas`/`x0_lambdas`, softcap 15, QK-norm, ReLU², window `"SSSL"`, RoPE base 100.000 | GitHub API + `gpt.py` | menunjukkan seberapa jauh resep speedrun 2026 dari GPT-2 polos (bahan G7) |
| 2026 (Spring) | CS336 tetap memakai Tugas 1 "Basics" (tokenizer, arsitektur, optimizer, train LM minimal; data TinyStories + sampel OWT); commit terakhir repo A1 2026-04-07 | cs336.stanford.edu, GitHub | jalur lanjutan tingkat riset |
| 2026-12-17 | torch 2.16.0: frontend `torch.jit` dihapus; `torch.compile` punya parameter baru (`name`, `recompile_limit`, `isolate_recompiles`, `dynamic_shapes`; `backend` default `None` = inductor); API `fp32_precision` per backend; `torch.cuda.amp.*` deprecated | introspeksi venv | kartu fungsi §4.9 |

Buku Raschka (Manning, 2024) terus diperluas di repositorinya: bonus Bab 4 kini memuat KV cache, GQA, MLA, sliding window attention, Gated DeltaNet, DeepSeek Sparse Attention, cross-layer KV sharing, dan MoE; bonus Bab 5 memuat implementasi dari nol Llama 3.2, Qwen3, Gemma 3, Olmo 3, Tiny Aya, Qwen3.5, dan Gemma 4 E2B/E4B (README, dibuka 24 Des 2026). Ini jembatan alami dari M13 ke M17–M20.

## 7. Spesifikasi lab interaktif

Semua data lab berasal dari tiga sumber: aset nyata `stories260k` (Fase 0B, dimuat `LM.load(VAI.weights['stories260k'])`), hitungan di browser (`TXT.mini`, rumus), atau sidecar `research/data/R13-gpt-dari-nol.json` (dikemas builder ke `data.js` lewat `VAI.registerModule('m13', {...})`). Tidak ada `fetch`. Setiap angka bersumber menampilkan kotak "sumber · tanggal".

### 7.1 `lab-telusur-token-3d` — Menelusuri Satu Token Menembus Model (3D, aset nyata; lab utama kursus)

**Tujuan.** Pembaca mengetik prompt bahasa Inggris, lalu melihat setiap tahap forward model 260K di ruang 3D: embedding → lima blok (RMSNorm → q/k/v → RoPE → pola attention per head → `wo` → residual → RMSNorm → `w1`/`w3` → SwiGLU → `w2` → residual) → norm akhir → logit → sampling. *Yang harus disadari:* tidak ada langkah tersembunyi; seluruh "kecerdasan" adalah rangkaian perkalian matriks yang bisa diikuti, dan prediksi token berikutnya terbentuk bertahap di residual stream.

**Data.** `VAI.weights['stories260k']` + tokenizer tok512 (encode semantik `run.c`: BOS 1, spasi dummy-prefix, merge berdasarkan skor; piece BOS di vocabulary tertulis `"\n<s>\n"`, tampilkan sebagai `<s>`). Prompt default: "Once upon a time" (bahasa Inggris; model hanya mengenal TinyStories, jelaskan di UI seperti R01).

**Algoritma.**
```text
ids = tok.encode(prompt)                         // [1, 403, 407, 261, 378]
cap = model.run(ids, {capture: ['embed','resid_pre[l]','attn_pattern[l]','attn_out[l]','mlp_act[l]','mlp_out[l]','resid_post[l]','final_norm']})
logits = cap.logits[T-1]; probs = softmax(logits / temperature)
scene: 1 kolom per posisi token (T kolom), 1 lantai per tahap; tiap tensor = heatPlane (nilai) atau tower (norma)
mode langkah: highlight tahap s, s+1, ...; mode berjalan: animasi v.flow sepanjang jalur residual
klik tensor -> panel: nama variabel kode (mis. transformer.h.2.attn.c_attn), shape, 8 nilai pertama, norma, min/maks
klik head -> peta attention T x T (v.arcs pada token) dan rumus softmax(q·k/sqrt(8))
akhir: Plot.bars top-10 token berikutnya; tombol "ambil token" menambahkannya ke prompt (loop generasi)
```

**Kontrol.** prompt (teks, maks 64 token); mode (langkah | berjalan); lapis fokus 0–4 (default semua); head 0–7; temperature 0–2 (default 1); tampilkan "argmax tiap posisi" (on/off).

**Visual.** 3D: lantai berwarna per jenis layer (warna MEDIA-PLAN §6); residual stream sebagai tabung vertikal per posisi; sub-blok sebagai kotak di samping tabung yang "membaca dan menulis"; GQA divisualkan dengan 8 head query yang berbagi 4 pasang tabung K/V (garis penghubung). 2D pendamping: bar top-10 dan peta attention.

**Vektor uji** (dari `paritas_260k`, dijalankan dengan PyTorch dan dicocokkan dengan numpy `run.c`, toleransi |Δlogit| ≤ 10⁻³, |Δprob| ≤ 2·10⁻³):
1. "Once upon a time" → ids `[1, 403, 407, 261, 378]`; top-3 berikutnya `','` 0,968794, `' there'` 0,028729, `' in'` 0,000297; logit `','` = 17,7994.
2. "Tom had a red ball" → ids `[1, 274, 287, 381, 261, 352, 266, 268, 388]`; top-1 `'.'` 0,612654 (logit 12,21803); argmax per posisi: `' Once', 'om', ' and', ' a', ' big', 'ed', ' b', 'all', '.'` (posisi " a" menebak " big", bukan " red": prediksi ≠ token yang benar-benar datang).
3. "Lily and Ben were" → ids `[1, 317, 269, 368, 302, 382, 276]`; top-1 `' play'` 0,359289, kedua `' t'` 0,200742.
4. Pola attention lapis 0 head 0 untuk prompt 1 (baris = query, kolom = key): `[1]`, `[0,5692; 0,4308]`, `[0,5274; 0,1930; 0,2796]`, `[0,1342; 0,0295; 0,0912; 0,7451]`, `[0,0256; 0,0161; 0,0457; 0,3095; 0,6031]` (segitiga atas nol).
5. Shape untuk prompt 1 (T = 5): `c_attn` (1, 5, 128), `w1`/`w3` (1, 5, 172), `lm_head` (1, 5, 512).

**Kasus tepi.** Prompt kosong → hanya BOS; model tetap memprediksi (greedy dari BOS identik dengan cerita "Once upon a time", R01). Karakter di luar vocabulary → token byte `<0xNN>`. Prompt > 512 token → potong dari kiri dan tampilkan peringatan "konteks dipotong". Tombol "ambil token" berhenti bila token berikutnya = BOS (id 1).

### 7.2 `lab-pembangkit-teks` — Pembangkit Teks 260K (2D, aset nyata)

**Tujuan.** Generator dengan temperature, top-k, dan seed; di setiap langkah menampilkan 10 token teratas beserta probabilitasnya dan kecepatan token per detik. *Yang harus disadari:* temperature dan top-k tidak mengubah model, hanya cara memilih dari distribusinya; seed yang sama + konteks yang sama = keluaran yang sama (model tanpa state).

**Data.** Aset `stories260k`; sampling `LM.sample.process(logits, {temperature, topK})` lalu `LM.sample.pick(probs, rng)` dengan RNG mulberry32 (`IMG.rng`/`vai_rng.py`).

**Algoritma.**
```text
ids = encode(prompt); cache = new KV cache; logits = model.run(ids) (prefill)
for step in 1..maxTokens:
    p = softmax(logits / T); if topK>0: nolkan semua di luar k terbesar, normalisasi ulang
    show top10(p) di panel langkah; next = (T == 0) ? argmax(logits) : pick(p, rng)
    if next == 1 (BOS): stop
    ids.push(next); logits = model.step(next, cache)
tok/s = token dibangkitkan / waktu (performance.now)
```

**Kontrol.** prompt (default "Once upon a time"); temperature 0–2 langkah 0,05 (default 0,8); top-k 0 (mati) – 512 (default 20); seed bilangan bulat (default 1948); maks token 16–400 (default 120); tombol "ulang dengan seed sama".

**Visual.** Teks berwarna per token (`Plot.tokens`), warna = probabilitas token terpilih; panel samping `Plot.bars` top-10 untuk langkah yang disorot; angka tok/s.

**Vektor uji** (logit posisi terakhir prompt "Once upon a time" dari sidecar; dihitung Python):
1. T = 1,0 → top-3 0,9688 / 0,0287 / 0,0003; entropy 0,1564 nat.
2. T = 0,5 → `','` 0,9991, `' there'` 0,0009; entropy 0,0071 nat.
3. T = 2,0 → `','` 0,6384, `' there'` 0,1099, `' in'` 0,0112; entropy 2,0033 nat.
4. T = 1, top-k 5 → dinormalisasi ulang: `','` 0,9705, `' there'` 0,0288, `' in'` 0,0003, `' on'` 0,0003, `'ut'` 0,0002.
5. T = 0 (greedy), 64 token → "Once upon a time, there was a little girl named Lily. She loved to play outside in the park. One day, she saw a big, red …" (identik dengan dan tanpa cache).

**Kasus tepi.** T = 0 → argmax (jangan membagi dengan nol). top-k ≥ 512 → sama dengan mati. top-k = 1 → greedy. Seed sama → teks sama (uji di browser: dua kali jalan, bandingkan string). Urutan acak JS tidak sama dengan `torch.multinomial`; jangan menjanjikan teks identik dengan Python untuk T > 0.

### 7.3 `lab-batch-target` — Dari Teks ke Batch (x, y) (2D)

**Tujuan.** Teks Bahasa Mini → ID → pita panjang → jendela acak → matriks x dan y. Menyorot satu baris memperlihatkan T pasangan "konteks → target". *Yang harus disadari:* satu baris sepanjang T memberi T contoh training; target hanyalah input yang digeser satu.

**Data.** `TXT.mini.corpus(20000, 1)` → aliran `kata … . </s>` (ID `</s>` = 1; `<s>` tidak dipakai); N = 142.615 token.

**Algoritma.**
```text
stream = concat(sentence_ids + [1]) untuk tiap kalimat
rng = mulberry32(seed)
for b in 0..B-1: start[b] = floor(rng.uniform() * (N - T))
x[b] = stream[start[b] : start[b]+T];  y[b] = stream[start[b]+1 : start[b]+1+T]
highlight baris b: untuk t in 0..T-1 tampilkan "x[b][0..t] -> y[b][t]"
```

**Kontrol.** B 1–8 (default 4); T 4–32 (default 8); seed (default 1948); tombol "acak ulang"; klik sel x[b][t] untuk melihat konteks yang terlihat oleh posisi itu (causal).

**Visual.** Pita token bergulir di atas (`Plot.tokens`), jendela terpilih berupa bingkai; dua matriks berlabel (`Plot.matrix`) x dan y dengan panah diagonal "geser satu"; daftar T pasangan untuk baris yang disorot.

**Vektor uji** (`batch_target` di sidecar; mulberry32 seed 1948, B = 4, T = 8):
1. start = `[39668, 112148, 130936, 123366]`.
2. Baris 0: x = `. </s> ayam agus berwarna hitam . </s>` = `[2, 1, 14, 9, 79, 39, 2, 1]`; y = `</s> ayam agus berwarna hitam . </s> anjing` = `[1, 14, 9, 79, 39, 2, 1, 13]`.
3. Baris 2: x = `membeli sepeda . dia melihat sepeda itu .` = `[55, 24, 2, 75, 58, 24, 69, 2]`; y = `[24, 2, 75, 58, 24, 69, 2, 1]` (pasangan "… dia melihat → sepeda" adalah contoh menyalin T4 di dalam satu baris).
4. 20 token pertama aliran: `budi membeli pintu . dia melihat pintu itu . </s> satu tambah lima sama dengan enam . </s> agus membeli` = `[4, 55, 22, 2, 75, 58, 22, 69, 2, 1, 44, 82, 48, 83, 84, 49, 2, 1, 9, 55]`.
5. B × T = 32 contoh per batch (default); N − T = 142.607 posisi awal yang mungkin.

**Kasus tepi.** T ≥ N → tolak. Jendela yang memotong kalimat di tengah → posisi awal punya konteks terpotong (jelaskan: inilah sebab loss posisi awal lebih tinggi). Seed sama → batch sama.

### 7.4 `lab-shape-tracer` — Shape Tracer Baris demi Baris (2D, kalkulator)

**Tujuan.** Kode `forward` ditampilkan; pembaca memilih konfigurasi; setiap baris yang disorot menampilkan shape tensor dan jumlah parameter modul terkait. *Yang harus disadari:* lebar d konstan sepanjang residual stream; hanya bagian dalam sub-blok dan ujung V yang melebar; parameter terbesar ada di embedding (bila V besar) dan FFN.

**Data.** Preset dari `konfigurasi.preset` sidecar: `gpt2-small`, `stories260k`, `mini`, `smoke`, plus "isi sendiri" (V, T_max, L, H, K, d, d_ff, style, bias, B, T).

**Algoritma.** Setiap baris kode punya ekspresi shape dan parameter simbolik; evaluasi dengan nilai konfigurasi:
```text
idx                -> (B, T)
wte(idx)           -> (B, T, d)               params V*d
wpe(pos) [gpt2]    -> (T, d)                  params Tmax*d
ln_1(x)            -> (B, T, d)               params 2d (LN) | d (RMS)
c_attn(x)          -> (B, T, (H+2K)*hd)       params d*(H+2K)*hd (+ (H+2K)*hd bila bias)
q / k, v           -> (B, H, T, hd) / (B, K, T, hd)
att = q@k^T/sqrt(hd) -> (B, H, T, T)
y = att@v          -> (B, T, d)
c_proj(y)          -> (B, T, d)               params d*d (+ d)
mlp in             -> (B, T, d_ff)            params d*d_ff (+d_ff) [x2 untuk SwiGLU: w1, w3]
mlp out            -> (B, T, d)               params d_ff*d (+ d)
ln_f(x)            -> (B, T, d)
lm_head(x)         -> (B, T, V)               params 0 bila tying, V*d bila tidak
total              = rumus §2.4
```
Validasi input: d habis dibagi H, H habis dibagi K, T ≤ T_max.

**Kontrol.** preset (4 + isi sendiri); B 1–64 (default 1); T 1–T_max (default 8); sorot baris dengan klik atau tombol naik/turun.

**Visual.** Kode di kiri (baris yang disorot), di kanan kotak shape bertingkat (balok 3D datar atau kotak 2D berproporsi) dan bilah parameter kumulatif.

**Vektor uji** (dihitung/diukur, §2.4–§2.5):
1. GPT-2 small, B = 1, T = 8: `c_attn` (1, 8, 2304); skor (1, 12, 8, 8); `c_fc` (1, 8, 3072); logits (1, 8, 50257); total 124.439.808.
2. stories260K, B = 1, T = 5: `c_attn` (1, 5, 128); q (1, 8, 5, 8); k (1, 4, 5, 8); skor (1, 8, 5, 5); `w1` (1, 5, 172); logits (1, 5, 512); total 260.032.
3. mini, B = 16, T = 32: logits (16, 32, 88); per blok 12.704; total 29.312.
4. smoke: total 8.256.
5. Isi sendiri GPT-2 dengan V = 50.304 (padding nanoGPT): total 124.475.904 (selisih 47 × 768 = 36.096).

**Kasus tepi.** `tie_weights` mati → tambah V·d. K > H atau H tidak membagi d → pesan kesalahan. T > T_max → merah ("konteks melebihi block_size").

### 7.5 `lab-anatomi-training` — Anatomi Jadwal Training (2D, kalkulator; bukan training)

**Tujuan.** Dari batch, panjang konteks, akumulasi, jumlah GPU, jumlah langkah, warmup, lr, ukuran dataset, dan throughput bersumber, lab menghitung kurva lr, token yang dilihat, epoch, durasi, dan biaya. *Yang harus disadari:* "langkah" tidak berarti apa-apa tanpa "token per langkah"; GPT-2 nanoGPT melihat OWT ±33 kali, llm.c melihat FineWeb sekali.

**Data.** Preset `jadwal_training.baris` di sidecar (nanoGPT GPT-2, llm.c, shakespeare_char, stories260K, mini), masing-masing dengan `_sumber`.

**Algoritma.**
```text
tps = B*T*K*G; total = tps*steps; epoch = total / dataset_tokens
lr(it) = rumus nanoGPT (§2.7) [pilihan: varian llama2.c lr*it/w]
durasi = total / throughput; biaya = durasi_jam * harga_per_jam_node
plot lr(it) untuk it in [0, steps]; tandai warmup dan titik tengah cosine
```

**Kontrol.** preset; B, T, K, G (bilangan bulat); langkah; warmup; lr_max, lr_min (skala log); token dataset; throughput (token/detik); harga per jam; varian rumus lr (nanoGPT | llama2.c).

**Visual.** Kurva lr (`Plot`), bilah "token dilihat" vs "ukuran dataset" (berlapis per epoch), kartu durasi dan biaya dengan label "perkiraan dari throughput bersumber".

**Vektor uji** (`jadwal_training` di sidecar):
1. nanoGPT GPT-2: B 12, T 1.024, K 5, G 8 → 491.520 token/langkah; 600.000 langkah → 294.912.000.000 token; dataset 9.035.582.198 → 32,639 epoch; lr(0) = 2,9985·10⁻⁷, lr(1.999) = 5,997·10⁻⁴, lr(2.000) = 6·10⁻⁴, lr(301.000) = 3,3·10⁻⁴, lr(600.000) = 6·10⁻⁵.
2. llm.c: 64 × 1.024 × 1 × 8 = 524.288; 19.073 langkah → 9.999.745.024 token; throughput 1.851.852 token/s (= 10⁹·10/5.400) → 1,50 jam; × $14/jam → $21,00.
3. shakespeare_char: 16.384 token/langkah; 5.000 langkah → 81.920.000; dataset 1.003.854 → 81,605 epoch; lr(100) = 10⁻³, lr(2.550) = 5,5·10⁻⁴, lr(5.000) = 10⁻⁴.
4. stories260K (rumus llama2.c): 65.536 token/langkah; 100.000 langkah → 6.553.600.000; lr(0) = 0, lr(1.000) = 10⁻³, lr(50.500) = 5·10⁻⁴, lr(100.000) = 0.
5. mini: 512 token/langkah; 3.000 langkah → 1.536.000; dataset 142.615 → 10,770 epoch.

**Kasus tepi.** warmup ≥ langkah → kurva hanya naik; dataset kosong → epoch "—"; throughput 0 → durasi "—". Untuk llm.c, lr_min 0 bersumber dari flag `-q 0.0` (fraksi lr akhir = 0, Discussion #481); rumus warmup persis llm.c tidak diverifikasi, sehingga lab memakai rumus nanoGPT dan menandainya "asumsi lab".

### 7.6 `lab-kv-cache` — KV Cache: Jangan Hitung Ulang (2D, aset nyata)

**Tujuan.** Membangkitkan N token pada stories260K dengan dan tanpa cache; menampilkan jumlah operasi kumulatif, waktu terukur, memori cache, dan bukti logit identik. *Yang harus disadari:* keluaran sama persis (sampai pembulatan float); yang berubah hanya biaya.

**Data.** Aset `stories260k`; `model.step(token, cache)` dan forward penuh `model.run(ids)`; penghitung operasi bawaan `LM` (FOUNDATION-SPEC: "penghitung operasi dengan dan tanpa cache").

**Algoritma.**
```text
A (tanpa cache): for t in 1..N: logitsA[t] = model.run(ids[0..t-1]).logits[t-1]; opsA += t*t (skor penuh) ; projA += t
B (dengan cache): prefill(prompt); for t: logitsB[t] = model.step(ids[t-1], cache); opsB += t; projB += 1
maxdiff = max_t max_i |logitsA[t][i] - logitsB[t][i]|; identik = (argmax sama di semua t)
memori = 2 * L * K * hd * t * 4 byte  (Float32Array)
waktu: performance.now() per mode
```

**Kontrol.** N 8–511 (default 128); prompt (default BOS); mode urutan (A dulu / B dulu); tombol "jalankan keduanya".

**Visual.** Dua kurva kumulatif (Σt² vs Σt, sumbu log opsional); bilah waktu terukur; pengukur memori cache yang tumbuh per token; tabel K/V per layer (5 baris × t kolom) yang terisi; badge "token identik ✓" dan angka |Δlogit| maks.

**Vektor uji.**
1. N = 64 → Σt² = 89.440; Σt = 2.080; rasio 43,0.
2. N = 256 → 5.625.216 vs 32.896 (171,0); N = 512 → 44.870.400 vs 131.328 (341,7).
3. Memori 260K: 1.280 byte per token fp32; N = 100 → 128.000 byte; konteks penuh 512 → 655.360 byte.
4. Greedy 64 token dari "Once upon a time" (PyTorch): token identik, |Δlogit| maks 1,91·10⁻⁵ → toleransi lab 10⁻⁴.
5. Waktu acuan Python (bukan target JS): N = 511 → 11,51 s tanpa cache vs 2,31 s dengan cache.

**Kasus tepi.** N + panjang prompt > 512 → hentikan (cache dengan RoPE secara teori bisa diperpanjang, tetapi model dilatih sampai 512). Pada N kecil, waktu dengan cache bisa hampir sama dengan tanpa cache; tampilkan apa adanya dan jelaskan overhead.

### 7.7 `lab-gpt-mainan-live` — GPT Mainan Belajar (2D, training live)

**Tujuan.** GPT 2 layer dilatih di browser pembaca ≤ 30 detik pada Bahasa Mini; loss turun dari ±ln 88 menuju lantai entropy eksak, dan pola attention terbentuk. *Yang harus disadari:* training hanyalah loop forward–loss–backward–update; pola menyalin muncul lebih dulu, ketergantungan jarak jauh belakangan; loss tidak pernah bisa menembus lantai di data validasi.

**Konfigurasi (usulan R13).** `mini`: V 88, T 32, L 2, H 2, d 32, d_ff 128, gaya GPT-2, bias, tying → **29.312 parameter**; AdamW lr 3·10⁻³ (warmup 50, cosine ke 3·10⁻⁴), β (0,9; 0,95), wd 0,1 pada tensor ≥ 2D, clip 1,0, B = 16. Di browser boleh B = 8 untuk menggandakan langkah per detik.

**Data.** `TXT.mini.corpus(20000, 1)` untuk train (aliran `… </s>`), `TXT.mini.corpus(2000, 2)` untuk validasi per kalimat; lantai: `TXT.mini.entropyRate()` = 1,071977 (v1) dan lantai oracle sampel validasi 1,07417 (Σ −ln P(s) / Σ(|s|+1)).

**Algoritma.**
```text
model = LM.tiny({vocab:88, d:32, layers:2, heads:2, ctx:32, seed:1948})
for step in 1..maxSteps while waktu < 30 s:
    batch = jendela acak (mulberry32) dari aliran train; loss = model.trainStep(batch, {lr: lr(step)})
    plot loss; tiap 100 langkah: evalKalimat() dan perbarui peta attention probe
evalKalimat: tiap kalimat validasi s: input [</s>] + s, target s + [</s>]; NLL rata-rata per token
probe: "budi membeli buku . dia membaca buku itu ." (T4) dan "kucing yang melihat ayam itu mengeong ." (T3)
```
Bila `LM.tiny` belum tersedia (Prioritas 2 di FOUNDATION-SPEC), tampilkan **rekaman** `rekaman_mainan` dari sidecar dengan label "rekaman run acuan (Python, CPU, 24 Des 2026)", diputar ulang dengan kecepatan yang bisa diatur.

**Kontrol.** mulai/jeda; lr maks (10⁻⁴–10⁻², log, default 3·10⁻³); B 4–16; seed; mode (live | rekaman).

**Visual.** Kurva loss train (abu-abu, per langkah) dan NLL validasi (biru, per 100 langkah) dengan garis lantai 1,072 dan garis ln 88 = 4,477; panel peta attention 2 layer × 2 head untuk probe T4 dengan baris "membaca" disorot; bilah P(token benar) per posisi probe.

**Vektor uji** (rekaman R13, torch 2.16 CPU, seed 1948; JS tidak akan sama per langkah, jadi uji dengan rentang):
1. Parameter = 29.312; loss langkah pertama 4,5351 (rentang wajar 4,45–4,55; ln 88 = 4,4773).
2. NLL validasi per kalimat: langkah 0 = 4,5294; 100 = 1,7247; 300 = 1,2983; 1.000 = 1,2079; 3.000 = 1,1062; lantai oracle 1,07417 (selisih akhir 0,032).
3. Pola menyalin T4: P("buku" kedua | … "membaca") = 0,0127 (langkah 0) → 0,3613 (100) → 0,9289 (300) → 0,9934 (3.000). Head lapis 1 head 1 pada baris "membaca" memberi bobot 0,689 ke "buku" pertama di langkah 1.000 (seragam ±0,14 di langkah 0).
4. Ketergantungan jarak jauh T3: P("mengeong" | "kucing yang melihat ayam itu") = 0,0124 (0) → 0,1631 (300) → 0,1569 (1.000) → 0,9966 (3.000): baru terbentuk antara langkah 1.000 dan 3.000.
5. P("membaca" | … "dia") ≈ 0,46–0,56 (nilai benar 0,5: "buku" cocok dengan {membaca, melihat}).
6. Durasi rekaman: 1.500 langkah 19,4 detik; 3.000 langkah 39,8 detik (Python). Browser: perkirakan 5–20× lebih lambat; target realistis ±300–600 langkah dalam 30 detik (NLL ±1,3), cukup untuk melihat pola menyalin, belum untuk T3. Jelaskan ini di UI.

**Kasus tepi.** lr terlalu besar (10⁻²) → loss bisa berosilasi; tampilkan apa adanya. Tab browser tidak aktif → jeda otomatis. Loss train di bawah lantai mungkin terjadi pada batch tertentu (noise, kalimat sangat umum); NLL validasi tidak boleh menembus lantai oracle secara konsisten — bila terjadi, ada bug kebocoran target.

## 8. Spesifikasi gambar, diagram & storyboard video

Semua gambar digambar ulang sebagai SVG sendiri; label memakai nama variabel kode kursus. Tidak ada gambar paper yang disalin.

**G1 — Arsitektur GPT lengkap dengan nama variabel kode.** Kolom vertikal dari bawah ke atas: `idx (B, T)` → `transformer.wte` (+ `transformer.wpe` dengan tanda "hanya preset gpt2") → `transformer.drop` → kotak berulang "× n_layer" berisi `ln_1` → `attn.c_attn` → (q, k, v; RoPE "hanya llama") → "softmax(q·kᵀ/√d_head) + causal mask" → `attn.c_proj` → ⊕ → `ln_2` → `mlp.c_fc`/GELU/`mlp.c_proj` (atau `w1`, `w3`, SiLU⊙, `w2`) → ⊕ → `transformer.ln_f` → `lm_head` (garis putus-putus ke `wte`: "berbagi bobot") → `logits (B, T, V)` → `F.cross_entropy(…, targets)` → `loss`. Jalur residual sebagai garis tebal lurus di kiri dengan dua ⊕ per blok. Sisi kanan: shape untuk tiga preset dalam tiga kolom kecil (GPT-2 small, stories260K, mini). Tombol/legenda "empat komponen yang berganti" menyorot empat kotak (posisi, norm, FFN, attention). Diadaptasi dari struktur `model.py` nanoGPT dan `model.py` llama2.c.

**G2 — Jalur data: teks → biner → batch.** Tiga panel kiri ke kanan: (1) kalimat Bahasa Mini "budi membeli pintu . dia melihat pintu itu ." → (2) deret ID `[4, 55, 22, 2, 75, 58, 22, 69, 2, 1]` → berkas `train.bin` digambar sebagai pita byte (`uint16`, 2 byte per token; 142.615 token = 285.230 byte) dengan `np.memmap` sebagai "jendela baca" → (3) dua matriks B × T, x dan y, dengan panah diagonal "y = x digeser 1" dan satu baris disorot memperlihatkan T pasangan konteks → target. Angka: B = 4, T = 8, start dari vektor uji §7.3.

**G3 — Diagram alir training loop dengan nomor baris.** Flowchart vertikal dengan nomor baris `train_ref.py` acuan: [setup: seed, `set_float32_matmul_precision`, `ctx`, `scaler`] → [model + AdamW dua kelompok] → [opsional `torch.compile`] → loop: `get_lr(it)` → (bila `it % eval_interval == 0`) `estimate_loss()` → (bila val membaik) `torch.save(ckpt)` → loop micro-step ×K: `with ctx: loss = model(X, Y)/K` → `get_batch` (prefetch) → `scaler.scale(loss).backward()` → `scaler.unscale_` → `clip_grad_norm_` → `scaler.step` → `scaler.update` → `zero_grad(set_to_none=True)` → log. Warna: hijau = dijalankan di smoke test; abu = cabang GPU tidak dijalankan. Di samping: kurva lr mini (warmup 50 → cosine).

**G4 — Loop generasi autoregresif.** Lingkaran berpanah: konteks `[… token]` → (potong ke `block_size`) → `model(idx_cond)` → `logits[:, -1, :]` → `/ temperature` → top-k → `softmax` → `multinomial` → token baru → ditempel ke konteks → kembali. Kotak catatan: "model tidak menyimpan apa pun di antara putaran". Contoh angka di panah: 260K, "Once upon a time" → `,` (0,9688).

**G5 — KV cache: apa yang disimpan per layer.** Lima baris (layer 0–4 stories260K), tiap baris dua pita K dan V berbentuk (4 KV head × t × 8) yang memanjang satu sel per token; token baru (kolom kanan) menghasilkan q (8 head) yang menatap seluruh pita K. Di bawah: dua grafik kecil Σt² vs Σt (N = 0–512) dan pengukur memori "1.280 byte/token → 640 KiB di 512". Catatan: "q lama tidak disimpan; GQA: 8 query head berbagi 4 KV head → cache setengah".

**G6 — Peta repositori acuan dan hubungannya.** Graf berarah bertanggal: minGPT (±300 baris, semi-arsip Jan 2023) → nanoGPT (rewrite "prioritizes teeth over education", deprecated Nov 2025) → nanochat (Okt 2025–2026, semua tahap, leaderboard); nanoGPT → llm.c (C/CUDA, 2024; `train_gpt2.py` = nanoGPT yang sedikit diubah); nanoGPT → llama2.c (2023, gaya Llama, tinyllamas termasuk stories260K); micrograd/makemore/nanoGPT → microgpt (Feb 2026, 200 baris); modded-nanogpt → nanochat (meminjam ide speedrun). Cabang terpisah: buku Raschka (Manning 2024; repo Apache-2.0) dan CS336 Tugas 1 (Stanford). Setiap simpul: lisensi, status pemeliharaan, "pakai untuk apa" (tabel §13.3).

**G7 — Apa yang berubah dari 260 ribu ke 124 juta ke miliaran parameter.** Tiga kolom (stories260K 2023 | GPT-2 124M 2019/llm.c 2024 | model miliaran parameter, ditautkan ke M20) dengan baris: parameter (260.032 | 124.439.808 | miliar–triliun), d / L / H (64/5/8 | 768/12/12 | …), vocab (512 | 50.257 | 32.768 nanochat … ±150–250 ribu model 2026, angka persis di M20), konteks (512 | 1.024 | ≥ 1 juta pada flagship 2026, FACTS), data (TinyStories, 6,55 miliar token dilihat | OWT ±295 miliar / FineWeb 10 miliar | triliunan), komputasi (4×A100 "a few hours" | 8×A100 4 hari → 90 menit | ribuan GPU, M16), komponen yang sama (embedding, blok, norm, unembedding, loop training) dan komponen baru (GQA → MLA, sliding window, MoE, Muon, fp8). Garis bawah tegas: **komponen inti tidak berubah**.

### Storyboard video kandidat `v-training-loop` (90–120 detik)

Tujuan: satu iterasi training GPT dari batch sampai update bobot, memakai angka konfigurasi `mini`.

| Adegan | Durasi | Visual | Teks di layar / narasi | Data |
|---|---|---|---|---|
| 1 | 0:00–0:12 | Pita token Bahasa Mini bergulir; jendela 16 × 32 dicomot acak | "Satu iterasi dimulai dari batch: 16 potongan × 32 token." | aliran `train.bin`, 142.615 token |
| 2 | 0:12–0:27 | Matriks x dan y; y = x geser 1; satu baris memecah jadi 32 pasangan | "Satu baris = 32 soal tebak-token sekaligus. Total 512 soal." | vektor uji §7.3 |
| 3 | 0:27–0:45 | Forward: x mengalir menembus 2 blok (G1 versi mini) → logits (16, 32, 88) | "Forward: 29.312 parameter mengubah ID menjadi skor untuk 88 kemungkinan." | shape §3.3 |
| 4 | 0:45–0:58 | Softmax di satu posisi; batang token benar disorot; −ln p dihitung | "Loss = rata-rata −ln p(token benar). Di awal ±ln 88 = 4,48." | loss langkah 1 = 4,5351 (rekaman) |
| 5 | 0:58–1:15 | Backward: panah merah mengalir mundur, setiap matriks mendapat `.grad` | "Backward: setiap bobot tahu arah yang menurunkan loss." | — |
| 6 | 1:15–1:30 | Clipping (norma digambar sebagai panjang panah) lalu AdamW memperbarui; lr dari kurva warmup | "Potong gradien yang terlalu panjang, lalu langkah AdamW dengan lr saat ini." | lr warmup 50 → 3·10⁻³ |
| 7 | 1:30–1:45 | Kurva loss rekaman 3.000 langkah turun menuju garis lantai 1,07 | "Ulangi 3.000 kali: 4,53 → 1,11. Lantai Bahasa Mini 1,07 tidak bisa ditembus." | `rekaman_mainan.eval_kalimat` |
| 8 | 1:45–1:55 | Peta attention "membaca → buku" menyala | "Pola menyalin muncul sendiri. Tidak ada yang memprogramnya." | snapshot langkah 1.000 |

Label wajib di adegan 7: "rekaman run acuan (Python, CPU), bukan training di video".

## 9. Kesalahan umum, miskonsepsi & tips debugging

### 9.1 Lima miskonsepsi wajib (dengan bukti dari modul)

| Miskonsepsi | Yang benar | Bukti yang ditampilkan |
|---|---|---|
| "Model mengingat percakapan sebelumnya." | `forward` adalah fungsi murni dari konteks; tanpa konteks yang dikirim ulang, tidak ada ingatan. KV cache hanyalah salinan hitungan atas konteks yang sama. | `lab-pembangkit-teks`: seed + konteks sama → teks sama; konteks di luar `block_size` hilang (G4) |
| "Training berjalan token demi token seperti generasi." | Training menghitung B × T prediksi paralel berkat teacher forcing + causal mask. | `lab-batch-target`: satu baris = T contoh; smoke test 512 prediksi per langkah |
| "Loss training rendah berarti modelnya bagus." | Loss train bisa ditekan ke ±0 dengan menghafal; yang penting loss validasi dan perilaku. | overfit satu batch: 4,49 → 0,0001 dalam 300 langkah; Bahasa Mini: val tidak bisa < lantai 1,074 |
| "KV cache mengubah keluaran." | Matematikanya identik; hanya biaya yang berubah. Selisih logit ±10⁻⁵ adalah pembulatan float. | `lab-kv-cache`: token identik, |Δlogit| ≤ 1,9·10⁻⁵ |
| "Model sekecil itu tidak relevan." | stories260K memakai keempat komponen Llama (RoPE, RMSNorm, SwiGLU, GQA); GPT-2 124M dan model miliaran parameter memakai blok yang sama. | G7; tabel "empat komponen" §2.2 |

Miskonsepsi tambahan:
- "Angka di paper selalu benar." Paper GPT-2 menulis 117M untuk model yang parameternya 124.439.808.
- "Temperature membuat model lebih pintar/kreatif." Temperature hanya meratakan atau menajamkan distribusi yang sama (T = 2: entropy 0,16 → 2,00 nat pada prompt yang sama).
- "Loss stories260K 1,297 lebih baik dari GPT-2 3,11." Dataset, tokenizer, dan metrik berbeda; angka tidak sebanding (§5.2).
- "Weight tying berarti `state_dict` hanya punya satu kunci." `state_dict` menyimpan kedua nama; `torch.save` menyimpan storage sekali.

### 9.2 Kesalahan kode yang paling sering (dan gejalanya)

| Gejala | Penyebab | Perbaikan |
|---|---|---|
| Loss awal ≫ ln V (mis. 15 untuk V = 88) | logit terlalu besar: init default `nn.Linear`/`nn.Embedding` (N(0,1) untuk embedding) tanpa `_init_weights` | terapkan N(0; 0,02) dan skala residual |
| Loss awal ≪ ln V, lalu turun ke ±0 cepat sekali | target bocor: causal mask hilang (`is_causal=False`), atau y tidak digeser | cek `y[:, :-1] == x[:, 1:]`; cek mask |
| `RuntimeError: Expected tensor for argument #1 'indices' to have … Long` | ID dari `memmap` masih `uint16` | `.astype(np.int64)` sebelum `torch.from_numpy` |
| Data terbaca dua kali lebih panjang, ID aneh | `np.memmap` tanpa `dtype=np.uint16` (default `uint8`) | sebut dtype eksplisit; `mode='r'` |
| `optimizer` tidak mengubah sebagian bobot | blok disimpan di list Python biasa | `nn.ModuleList` / `nn.ModuleDict` |
| `Missing key(s)… Unexpected key(s) "_orig_mod.…"` | checkpoint dari model hasil `torch.compile` | buang awalan `_orig_mod.`; simpan `raw_model.state_dict()` |
| `size mismatch for …c_attn.weight: copying a param with shape torch.Size([768, 2304])` | bobot `Conv1D` HF belum ditranspos | transpose empat bobot per blok |
| `Unexpected key(s) "h.0.attn.bias"` | buffer causal mask di safetensors GPT-2 | lewati kunci berakhiran `.attn.bias` |
| `UnpicklingError: Weights only load failed` | checkpoint berisi objek Python (dataclass, Namespace) | simpan `asdict(cfg)`; `weights_only=False` hanya untuk berkas tepercaya |
| `InductorError: InvalidCxxCompiler: Compiler: cl is not found` | `torch.compile` default di Windows tanpa MSVC | `compile=False` (atau backend `"eager"` untuk demo) |
| Peringatan "`torch.cuda.amp.GradScaler(args...)` is deprecated" | API lama | `torch.amp.GradScaler("cuda", …)` |
| Loss meledak sesudah ratusan langkah | lr terlalu tinggi, tanpa warmup/clipping, atau fp16 tanpa GradScaler | warmup, clip 1,0, bf16 atau GradScaler |
| Akumulasi gradien memberi hasil berbeda dari batch besar | loss micro-batch tidak dibagi K | `loss = loss / K` |
| Generasi dengan cache error sesudah 512 token | posisi melebihi `block_size` | hentikan atau prefill ulang (versi tanpa cache memotong konteks) |
| Peta attention kosong dari model HF | `sdpa` tidak mengembalikan attention | `attn_implementation="eager"` (FACTS) |
| Vocab 50.304 vs 50.257 | konfigurasi nanoGPT dari nol vs bobot resmi | pakai 50.257 untuk memuat bobot OpenAI |

### 9.3 Daftar pemeriksaan kewarasan dengan angka harapan

| Pemeriksaan | Angka harapan | Status di R13 |
|---|---|---|
| Jumlah parameter = rumus | mini 29.312; smoke 8.256; 260K 260.032; GPT-2 124.439.808 | [dijalankan] |
| `y` = `x` digeser satu | `torch.equal(y[:, :-1], x[:, 1:])` | [dijalankan] |
| Loss awal | ln V ± 0,1 (+σ²/2): 4,48 (V 88), 6,24–6,25 (V 512), 10,8–11,0 (V 50.257) | [dijalankan] |
| Overfit satu batch | < 0,01 dalam ≤ 150 langkah (B 4, T 16, lr 10⁻²) | 0,0011 di langkah 150 [smoke] |
| Smoke 20 langkah | turun ≥ 0,5 nat; < 60 detik | 4,49 → 3,2–3,4; 0,2 detik [smoke] |
| Akumulasi = batch besar | |Δgrad| ≤ 10⁻⁶ | 3·10⁻⁸ [dijalankan] |
| Paritas logit GPT-2 | |Δ| ≤ 10⁻³ (terukur 4,6·10⁻⁵) | [dijalankan] |
| Paritas logit 260K | |Δ| ≤ 10⁻⁴ (terukur 8,6·10⁻⁶) | [dijalankan] |
| KV cache | token identik; |Δlogit| ≤ 10⁻⁴ (260K) / 10⁻³ (GPT-2) | [dijalankan] |
| Checkpoint pulang-pergi | `torch.load` default berhasil; tying tetap (`data_ptr` sama) | [dijalankan] |
| Val loss vs lantai (Bahasa Mini) | tidak pernah < 1,074 secara konsisten | rekaman: 1,106 [smoke] |

### 9.4 Tips debugging

1. **Mulai dari yang paling kecil:** config `smoke` (8.256 parameter) di CPU sebelum apa pun; bug shape muncul dalam detik.
2. **Cetak shape sekali di setiap baris `forward`** (inilah `lab-shape-tracer`), atau pasang `register_forward_hook` pada semua modul daun seperti skrip R13.
3. **Bandingkan dengan acuan:** logit vs `transformers` untuk GPT-2; logit vs numpy `run.c` untuk 260K. Selisih ≥ 10⁻² hampir pasti bug (transpose, RoPE pasangan vs separuh, eps norm).
4. **RoPE:** llama2.c memutar pasangan bertetangga (0,1), (2,3), …; implementasi HF Llama memakai `rotate_half` (separuh pertama vs kedua) dengan bobot yang dipermutasi. Mencampur keduanya memberi logit salah tanpa error.
5. **Catat norma gradien** dari `clip_grad_norm_`; lonjakan mendahului loss meledak.
6. **Seed segalanya** (`torch.manual_seed`, `torch.Generator` untuk `randint` dan `multinomial`) agar bug bisa diulang.

## 10. Bank soal kuis

1. **(hitung)** Model GPT acak dilatih pada Bahasa Mini (V = 88). Berapa loss awal yang diharapkan (nat per token)?
   - A. 88 · B. 4,48 · C. 1,07 · D. 6,24
   - Jawaban: **1** (B). Penjelasan: model acak menebak hampir seragam, jadi cross-entropy ≈ ln 88 = 4,477. 1,07 adalah lantai entropy Bahasa Mini; 6,24 = ln 512 (stories260K).

2. **(hitung)** B = 16, T = 32, akumulasi gradien K = 4, satu GPU. Berapa token yang diproses per langkah optimizer?
   - A. 512 · B. 2.048 · C. 128 · D. 8.192
   - Jawaban: **1** (B). Penjelasan: 16 × 32 × 4 = 2.048. Akumulasi menambah token per langkah tanpa menambah memori.

3. **(hitung)** Membangkitkan N = 64 token. Berapa kali lebih banyak skor q·k yang dihitung tanpa KV cache (matriks penuh tiap langkah) dibanding dengan cache?
   - A. 64 · B. 43 · C. 2 · D. 4.096
   - Jawaban: **1** (B). Penjelasan: Σt² = 89.440, Σt = 2.080, rasio (2N+1)/3 = 43.

4. **(hitung)** stories260K: 5 layer, 4 KV head, d_head = 8, float32. Berapa byte KV cache per token?
   - A. 640 · B. 1.280 · C. 2.560 · D. 260.032
   - Jawaban: **1** (B). Penjelasan: 2 (K dan V) × 5 × 4 × 8 × 4 byte = 1.280. Tanpa GQA (8 KV head) 2.560.

5. **(hitung)** GPT-2 small (12 layer) memakai skala residual \(0{,}02/\sqrt{2L}\). Berapa simpangan baku awal `c_proj`?
   - A. 0,02 · B. 0,0017 · C. 0,0041 · D. 0,0058
   - Jawaban: **2** (C). Penjelasan: 0,02/√24 = 0,00408. Faktor 2 karena setiap blok punya dua jalur residual (attention dan FFN).

6. **(hitung)** nanoGPT melatih GPT-2 124M dengan 491.520 token per langkah selama 600.000 langkah pada OpenWebText (±9,04 miliar token). Kira-kira berapa epoch?
   - A. 1 · B. 3,3 · C. 32,6 · D. 326
   - Jawaban: **2** (C). Penjelasan: 491.520 × 600.000 = 294,9 miliar token; dibagi 9,04 miliar ≈ 32,6.

7. Satu baris training sepanjang T = 8 token memberi berapa contoh "konteks → target"?
   - A. 1 · B. 7 · C. 8 · D. 64
   - Jawaban: **2** (C). Penjelasan: y = x digeser satu, sehingga setiap posisi t (0–7) punya target sendiri; causal mask membuat kedelapan soal sah dihitung paralel.

8. Saat memuat bobot GPT-2 dari Hugging Face, mengapa kunci `h.N.attn.bias` dilewati?
   - A. Karena bias attention tidak dipakai GPT-2 · B. Karena itu buffer causal mask (1, 1, 1024, 1024), bukan parameter terlatih · C. Karena bias harus ditranspos dulu · D. Karena hanya ada di GPT-2 medium
   - Jawaban: **1** (B). Penjelasan: 12 buffer itu membuat berkas berisi 137.022.720 angka, padahal parameter sebenarnya 124.439.808. Bias `c_attn.bias` yang asli tetap disalin.

9. Mengapa loss tiap micro-batch dibagi K pada gradient accumulation?
   - A. Supaya lr efektif lebih besar · B. Karena `.backward()` menjumlahkan gradien, sehingga tanpa pembagian gradien K kali lebih besar daripada batch besar · C. Agar memori turun · D. Karena AdamW mewajibkannya
   - Jawaban: **1** (B). Penjelasan: uji R13: dengan pembagian, selisih gradien terhadap batch besar 3·10⁻⁸; tanpa pembagian, norma tepat 4× untuk K = 4.

10. Greedy decoding dengan dan tanpa KV cache pada model yang sama memberi…
    - A. Token berbeda karena cache menyimpan konteks lama · B. Token identik; logit sama sampai galat pembulatan float · C. Token identik hanya bila temperature 1 · D. Token berbeda bila prompt pendek
    - Jawaban: **1** (B). Penjelasan: causal mask membuat K dan V token lama tidak berubah; selisih logit ±10⁻⁵ berasal dari urutan penjumlahan floating point.

11. `stories260K.pt` memiliki kunci seperti `_orig_mod.layers.0.attention.wq.weight`. Dari mana awalan `_orig_mod.`?
    - A. Format llama2.c untuk GQA · B. Model disimpan dari modul hasil `torch.compile` (`OptimizedModule`) · C. Penanda bobot terkuantisasi · D. Awalan wajib `torch.save`
    - Jawaban: **1** (B). Penjelasan: config checkpoint memuat `compile: True`; uji R13 menunjukkan `state_dict()` modul ter-compile selalu berawalan `_orig_mod.`. Simpan `raw_model.state_dict()`.

12. Pemeriksaan mana yang paling kuat membuktikan bahwa **forward** kelas buatan sendiri benar?
    - A. Loss turun selama 20 langkah smoke test · B. Loss awal ≈ ln V · C. Logit cocok dengan checkpoint resmi (mis. GPT-2 di `transformers`) sampai ±10⁻⁴ · D. Model bisa overfit satu batch
    - Jawaban: **2** (C). Penjelasan: A, B, D bisa lolos walau ada bug (mis. RoPE salah konvensi tetap bisa dilatih). Kecocokan logit dengan bobot resmi menguji setiap operasi forward.

## 11. Latihan & rancangan kode pendamping

### 11.1 Latihan praktik

1. **Empat saklar.** Mulai dari preset `gpt2` dengan d = 64, L = 5, H = 8, V = 512, lalu nyalakan satu per satu: RoPE (hapus `wpe`), RMSNorm (bias norm hilang), SwiGLU (d_ff 172), GQA (K = 4), bias mati. Catat jumlah parameter setelah tiap saklar sampai tepat 260.032. *Kunci:* hitung dengan rumus §2.4; urutan saklar boleh bebas, hasil akhir sama. Tingkat: [dijalankan] di mesin pembaca (inisialisasi model saja, < 1 detik).
2. **Loss vs lantai.** Tulis `eval_kalimat(model)` yang menghitung NLL per token pada `corpus(2000, 2)` dengan konteks `[</s>] + kalimat`, lalu bandingkan dengan lantai oracle Σ −ln P(s) / Σ(|s|+1) dari `enumerate_language()`. *Kunci:* untuk model acak ±4,5; untuk rekaman R13 sesudah 3.000 langkah 1,106 vs 1,074. Tingkat: [dijalankan] (inferensi saja) — training model sendiri dibiarkan sebagai pilihan pembaca.
3. **Jebakan RoPE.** Muat stories260K, tetapi ganti `apply_rope` dengan konvensi `rotate_half` (separuh pertama/kedua). Bandingkan top-1 untuk "Once upon a time". *Kunci* [dijalankan, `rope_trap.py`]: |Δlogit| maksimum 10,97 (bukan ±10⁻⁵); top-1 tetap `','` tetapi turun dari 0,9688 ke 0,8054 dan peringkat kedua berubah dari `' there'` (0,0287) menjadi `' she'` (0,0969). Kode jalan tanpa error dan teksnya masih tampak wajar; hanya paritas logit yang menangkap bug ini.

### 11.2 Berkas proyek milik M13 (`project/`)

| Berkas | Tujuan | Antarmuka | Tingkat verifikasi | Keluaran yang diharapkan |
|---|---|---|---|---|
| `project/llm_mini/model.py` | kelas GPT dua preset + generate | `GPTConfig` (dataclass, field §4.1), `PRESETS`, `GPT.forward(idx, targets=None, cache=None) -> (logits, loss)`, `GPT.num_params()`, `GPT.new_cache()`, `generate(model, idx, max_new_tokens, temperature=1.0, top_k=None, use_cache=False, generator=None)` (antarmuka inti FOUNDATION-SPEC §3.4: `generate(model, idx, **opts)`) | [dijalankan] (paritas + uji) | `num_params()` sesuai tabel §2.4 |
| `project/llm_mini/train.py` | training loop produksi mini beranotasi | CLI argparse (default config `mini`, Bahasa Mini, CPU, `--compile` mati); menulis `out_dir/ckpt.pt` | [smoke] (20 iterasi); cabang GPU [tidak dijalankan: tanpa GPU] | log "iter 0: train 4.48…", ckpt dengan kunci `model, optimizer, model_args, iter_num, best_val_loss` |
| `project/llm_mini/sample.py` | memuat ckpt dan membangkitkan teks | CLI: `--out_dir --start "</s>" --max_new_tokens --temperature --top_k --seed --kv_cache` | [dijalankan] | teks Bahasa Mini + token/detik |
| `project/llm_mini/prepare_mini.py` | Bahasa Mini → `train.bin`/`val.bin` | `python -m llm_mini.prepare_mini --out data/bahasa_mini --n_train 20000 --n_val 2000` | [dijalankan] | 142.615 / 14.229 token; 285.230 byte |
| `project/tests/test_smoke_pretrain.py` | uji asap pretraining | empat fungsi `test_*` (§4.8), pytest atau `python` langsung | [dijalankan] | 4 LULUS, ±5 detik |

### 11.3 Kode pendamping modul (`modules/m13-gpt-dari-nol/code/`)

| Berkas | Tujuan | Tingkat | Keluaran |
|---|---|---|---|
| `muat_gpt2.py` | bobot `openai-community/gpt2` → kelas sendiri; logit vs `GPT2LMHeadModel` | [dijalankan] (inferensi CPU, unduhan 548 MB bila belum ada di cache) | |Δ| maks ±4,6·10⁻⁵, argmax sama, top-5 tiga prompt |
| `stories260k_torch.py` | memuat `stories260K.pt`, paritas vs inferensi numpy `run.c`, menulis vektor uji JSON untuk `LM` di browser | [dijalankan] | |Δ| ≤ 10⁻⁵; berkas JSON `paritas_260k` |
| `kv_cache_uji.py` | generasi dengan/tanpa cache pada 260K (dan opsional GPT-2), operasi Σt²/Σt, waktu | [dijalankan] | "identik True", |Δlogit| ±10⁻⁵, tabel waktu |

### 11.4 Koordinasi antarmuka dengan modul lain (penting untuk builder)

- OWNERSHIP menetapkan `attention.py` milik M10 (`CausalSelfAttention`), `blocks.py` milik M12 (`RMSNorm`, `MLP`, `SwiGLU`, `Block`), `rope.py` milik M11, dan `attention_variants.py` (GQA, MQA, sliding window) milik M17. Preset Llama M13 **membutuhkan GQA sekarang** untuk memuat stories260K (4 KV head), dan membutuhkan KV cache di dalam attention. Usulan: `CausalSelfAttention` di M10 menerima `n_kv_head` (default = `n_head`), argumen `rope` opsional, serta `cache`/`start_pos`; M17 kemudian memperluasnya (MQA, sliding window) tanpa mengubah tanda tangan. Bila M10 tidak menyediakan, `model.py` memuat subkelas lokal minimal (±15 baris, seperti §4.1) dengan komentar "detail GQA di M17".
- `Block.forward` di M12 sebaiknya meneruskan `rope, cache, start_pos` ke attention (pola §4.1).
- Konvensi RoPE: pasangan bertetangga (llama2.c), karena itulah yang membuat bobot stories260K benar. Ini harus sama di `rope.py` (M11) dan `LM` (JavaScript).
- `bahasa_mini.py` (Fase 0B) menyediakan `VOCAB`, `corpus(n, seed)`, dan `enumerate_language()`; `prepare_mini.py` hanya memakainya.

## 12. Video YouTube terverifikasi

Semua lolos `node tools/yt-verify.mjs` pada 24 Des 2026 (oEmbed 200, playability OK, embeddable true). Transkrip tidak terbaca otomatis ("caption fetch returned empty"), sehingga kecocokan dinilai dari judul, deskripsi, dan chapter resmi.

| ID | Judul persis | Kanal | Durasi | Tanggal | Bahasa | Bagian | Alasan cocok | Bukti |
|---|---|---|---|---|---|---|---|---|
| `kCc8FmEb1nY` | Let's build GPT: from scratch, in code, spelled out. | Andrej Karpathy | 1:56:20 | 2023-01-17 | Inggris | `s-rakit-model`, `s-data-batch`, `s-generasi` | membangun GPT karakter dari nol, termasuk data loader batch, loss, generasi, dan penelusuran nanoGPT | chapter "00:14:27 data loader: batches of chunks of data", "00:22:11 simplest baseline: bigram language model, loss, generation", "01:46:22 super quick walkthrough of nanoGPT" |
| `l8pRSuU81PU` | Let's reproduce GPT-2 (124M) | Andrej Karpathy | 4:01:26 | 2024-06-09 | Inggris | `s-muat-gpt2`, `s-training-loop`, `s-hasil-publik` | memuat bobot HF ke kelas sendiri, init 0,02 + residual, mixed precision, `torch.compile`, warmup + cosine, gradient accumulation, hasil run | chapter "00:28:08 loading the huggingface/GPT-2 parameters", "01:13:47 model initialization: std 0.02, residual init", "02:21:06 learning rate scheduler: warmup + cosine decay", "02:34:09 gradient accumulation", "03:43:05 SECTION 4: results in the morning!" |
| `Mn_9W1nCFLo` | LLaMA explained: KV-Cache, Rotary Positional Embedding, RMS Norm, Grouped Query Attention, SwiGLU | Umar Jamil | 1:10:54 | 2023-08-24 | Inggris | `s-rakit-model` (preset llama), `s-kv-cache` | tepat keempat komponen yang berganti + KV cache | chapter "00:08:52 Normalization & RMSNorm", "00:24:31 Rotary Positional Embeddings", "00:40:22 KV Cache", "00:54:00 Grouped Multi-Query Attention", "01:04:07 SwiGLU Activation function" |
| `80bIUggRJf4` | The KV Cache: Memory Usage in Transformers | Efficient NLP | 8:33 | 2023-07-21 | Inggris | `s-kv-cache` | pendek dan fokus: cara kerja cache + hitungan memori | chapter "4:07 How the KV cache works", "5:55 Memory usage and example" |
| `wjZofJX0v4M` | Transformers, the tech behind LLMs \| Deep Learning Chapter 5 | 3Blue1Brown | 27:14 | 2024-04-01 | Inggris | `s-generasi` | intuisi "predict, sample, repeat", unembedding, softmax dengan temperature | chapter "0:00 - Predict, sample, repeat", "20:22 - Unembedding", "22:22 - Softmax with temperature" |
| `7xTGNNLPyMI` | Deep Dive into LLMs like ChatGPT | Andrej Karpathy | 3:31:23 | 2025-02-05 | Inggris | `s-hasil-publik`, `s-repo-acuan` | segmen training dan inferensi GPT-2 sebagai gambaran "training sungguhan" bagi pemula | chapter "00:26:01 inference", "00:31:09 GPT-2: training and inference" |

Kandidat lain yang lolos verifikasi tetapi tidak dipilih: `zjkBMFhNj_g` "[1hr Talk] Intro to Large Language Models" (Andrej Karpathy, 59:48, 2023-11-22) — terlalu umum untuk modul ini, lebih cocok M00/M14.

## 13. Referensi

Tanda [dicek] = dibuka langsung pada 24 Des 2026 (halaman, berkas, API, atau PDF).

### 13.1 Paper dan buku

- Radford, A., Narasimhan, K., Salimans, T., Sutskever, I. (2018). *Improving Language Understanding by Generative Pre-Training*. OpenAI. https://cdn.openai.com/research-covers/language-unsupervised/language_understanding_paper.pdf — [dicek via salinan PDF riset R01; kutipan §4.1 di-grep]
- Radford, A., Wu, J., Child, R., Luan, D., Amodei, D., Sutskever, I. (2019). *Language Models are Unsupervised Multitask Learners*. OpenAI. https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf — [dicek via salinan PDF riset R01; kutipan §2.3 dan Tabel 2 di-grep]
- Eldan, R., Li, Y. (2023). *TinyStories: How Small Can Language Models Be and Still Speak Coherent English?* arXiv:2305.07759 (v1 12 Mei 2023, v2 24 Mei 2023). https://arxiv.org/abs/2305.07759 [dicek]
- Vaswani, A. dkk. (2017). *Attention Is All You Need*. NeurIPS. https://arxiv.org/abs/1706.03762 (dirujuk lewat FACTS/R01)
- Rush, A. (2018). *The Annotated Transformer* (versi diperbarui 2022). https://nlp.seas.harvard.edu/annotated-transformer/ [dicek: halaman aktif]
- Raschka, S. (2024). *Build a Large Language Model (From Scratch)*. Manning. ISBN 9781633437166. Kode: https://github.com/rasbt/LLMs-from-scratch (Apache-2.0: isi `LICENSE.txt` adalah teks Apache License 2.0, walau API GitHub menampilkan `spdx_id` `NOASSERTION`) [dicek]

### 13.2 Repositori, dokumentasi, data

- nanochat (MIT; commit acuan `92d63d4e8bb4df75c3b71618f31ddde2378b2bcd`, 2026-07-03): https://github.com/karpathy/nanochat — README, `nanochat/gpt.py`, `runs/speedrun.sh`, `runs/runcpu.sh` [dicek]
- nanoGPT (MIT; commit terakhir `3adf61e`, 2025-11-12): https://github.com/karpathy/nanoGPT — README, `train.py`, `model.py`, `config/train_gpt2.py`, `config/train_shakespeare_char.py`, `data/*/prepare.py` [dicek]
- minGPT (MIT menurut README; "semi-archived" sejak Jan 2023): https://github.com/karpathy/minGPT [dicek]
- llm.c (MIT, GitHub API): https://github.com/karpathy/llm.c dan Discussion #481 https://github.com/karpathy/llm.c/discussions/481 [dicek]
- llama2.c (MIT menurut README): https://github.com/karpathy/llama2.c — README, `model.py`, `train.py` [dicek]
- tinyllamas (stories260K: `stories260K.pt`, `stories260K.bin`, `tok512.bin`, `tok512.model`): https://huggingface.co/karpathy/tinyllamas [dicek: diunduh]; lisensi repo bobot: tag `license:mit` di API HF (dicek verifikasi 24 Des 2026; sama dengan R12). Dataset pelatihnya, TinyStories, bertag `license:cdla-sharing-1.0` (API HF dataset, dicek)
- microgpt (blog 2026-02-12 + gist): https://karpathy.github.io/2026/02/12/microgpt/ [dicek]
- Stanford CS336 *Language Modeling from Scratch*: https://cs336.stanford.edu/ dan https://github.com/stanford-cs336/assignment1-basics [dicek]
- GPT-2 resmi di Hub: https://huggingface.co/openai-community/gpt2 (config, tokenizer, `model.safetensors` di cache lokal) [dicek]
- Dataset TinyStories (tag lisensi `cdla-sharing-1.0`): https://huggingface.co/datasets/roneneldan/TinyStories [dicek: API]
- Dokumentasi: https://docs.pytorch.org/docs/stable/generated/torch.compile.html, https://docs.pytorch.org/docs/stable/generated/torch.load.html, https://docs.pytorch.org/docs/stable/amp.html, https://numpy.org/doc/stable/reference/generated/numpy.memmap.html, https://huggingface.co/docs/transformers/model_doc/gpt2 (serta URL kartu §4.9) [dicek]
- Tool yang ditautkan: LLM Visualization https://bbycroft.net/llm [dicek]; Transformer Explainer https://poloclub.github.io/transformer-explainer/ [dicek]

### 13.3 Peta implementasi acuan (untuk `s-repo-acuan` dan G6)

| Repo | Lisensi | Status per 24 Des 2026 | Pakai untuk apa di kursus | Perubahan untuk torch 2.16 |
|---|---|---|---|---|
| minGPT | MIT (README) | semi-arsip sejak Jan 2023 | sejarah; "±300 baris" pertama | — (tidak dipakai sebagai kode) |
| nanoGPT | MIT | deprecated (Nov 2025), kode tetap terbaca | **acuan gaya kode M13**: `model.py`/`train.py` ±300 baris, `from_pretrained` GPT-2 | `torch.amp.GradScaler("cuda")`; `compile=False` di Windows/CPU; simpan dict |
| llama2.c | MIT (README) | tidak aktif (push terakhir 2024-08-06) | preset Llama (`model.py`), sumber stories260K, inferensi `run.c` | buang `_orig_mod.`; `torch.load` default sudah cukup |
| nanochat | MIT | aktif (commit 2026-07-03) | tahapan lengkap (tokenizer → pretraining → SFT → eval → chat), leaderboard biaya/waktu, jembatan ke M16 | kode sudah modern (uv, FA3/SDPA fallback, tanpa autocast) |
| llm.c | MIT | push terakhir 2025-06-26 | bukti "GPT-2 dalam 90 menit / $20"; C/CUDA | — |
| microgpt | gist (lisensi tidak tercantum di blog) | 2026-02-12 | "seluruh algoritma dalam satu halaman" (Python murni) | tidak memakai torch |
| Buku Raschka | Apache-2.0 | aktif | urutan pedagogis bab demi bab; memuat bobot GPT-2; bonus KV cache/GQA | lihat repo |
| CS336 Tugas 1 | MIT (GitHub API `spdx_id`, dicek verifikasi 24 Des 2026) | Spring 2026 berjalan; README repo masih berjudul "Spring 2025" | jalur lanjutan tingkat riset | — |

### 13.4 Cara membaca paper-paper terpenting

**GPT-2 (Radford dkk., 2019).** Jangan mencari "arsitektur baru": bagian modelnya hanya satu paragraf di §2.3 ("Model"). Baca paragraf itu kalimat demi kalimat dan cocokkan tiap klausa dengan baris kode: LayerNorm dipindah ke input sub-blok (pre-LN), LayerNorm tambahan sesudah blok terakhir (`ln_f`), skala residual \(1/\sqrt{N}\) (`c_proj` init), vocabulary 50.257, konteks 1.024, batch 512. Lalu lihat Tabel 2 dan bandingkan "117M" dengan 124.439.808 hasil hitungan sendiri — latihan skeptisisme yang baik. Sisa paper (zero-shot, WebText) adalah bahan M14–M15.

**GPT-1 (Radford dkk., 2018).** Baca §3.1 (objektif LM tanpa label) dan §4.1 "Model specifications": ini resep training paling ringkas yang pernah ditulis — 12 layer, 768 dimensi, 12 head, FFN 3.072, Adam 2,5·10⁻⁴, warmup 2.000 lalu cosine, batch 64 × 512, N(0; 0,02), dropout 0,1, GELU, posisi terlatih. Semua angka itu muncul lagi di kode M13. Bagian fine-tuning (§3.2) cukup dibaca sekilas untuk M22.

**TinyStories (Eldan & Li, 2023).** Baca abstrak dan bagian pembangkitan data: klaim utamanya adalah bahwa model < 10 juta parameter, bahkan satu blok, bisa menulis cerita koheren bila datanya sederhana (kosakata anak 3–4 tahun, dibangkitkan GPT-3.5/GPT-4). Inilah alasan model 260 ribu parameter kursus menghasilkan kalimat yang masuk akal. Perhatikan bahwa dataset berlisensi CDLA-Sharing-1.0: cuplikan teksnya ikut lisensi itu (FACTS).

**The Annotated Transformer (Rush, 2018/2022).** Bacaan pendamping, bukan paper baru: paper Transformer 2017 ditulis ulang sebagai notebook berkomentar baris demi baris. Gunakan untuk membandingkan encoder–decoder 2017 dengan decoder-only M13; jangan menyalin gaya kodenya (post-LN, encoder–decoder) ke `model.py`.

## 14. Glosarium modul

Istilah milik M13 (`meta.terms`):
- **GPT**: *Generative Pre-trained Transformer*; Transformer decoder-only dengan causal mask yang dilatih menebak token berikutnya (Radford dkk., 2018; arsitektur yang dirakit di M13 mengikuti GPT-2, 2019).
- **Context window**: jumlah token terbanyak yang bisa dilihat model dalam satu forward; token di luar jendela tidak memengaruhi prediksi sama sekali. Untuk GPT-2 1.024, stories260K 512.
- **Block size**: nama variabel nanoGPT untuk panjang konteks maksimum (`block_size`); menentukan ukuran tabel `wpe` dan panjang jendela `get_batch`. Context window = block size pada model dengan posisi terlatih.
- **nanoGPT**: repositori Karpathy (MIT) berisi `model.py` dan `train.py` ±300 baris yang mereproduksi GPT-2 124M; sejak Nov 2025 dinyatakan usang dan diarahkan ke nanochat, tetapi tetap acuan gaya kode M13.
- **KV cache**: penyimpanan tensor key dan value semua token sebelumnya per layer saat generasi, sehingga tiap langkah hanya menghitung q, k, v token baru; keluaran identik, biaya skor turun dari \(\sum t^2\) ke \(\sum t\), memori \(2LKd_{head}T\) angka.
- **Checkpoint**: berkas berisi keadaan training yang cukup untuk melanjutkan atau memakai model: `state_dict` model, keadaan optimizer, konfigurasi (`model_args`), nomor iterasi, val loss terbaik; disimpan dengan `torch.save`.
- **Gradient accumulation**: menjalankan K micro-batch dan menjumlahkan gradiennya sebelum satu langkah optimizer, dengan loss tiap micro-batch dibagi K, untuk meniru batch K kali lebih besar dengan memori yang sama.
- **Generasi autoregresif**: membangkitkan teks satu token per langkah, setiap token baru ditempel ke konteks dan dipakai untuk memprediksi token berikutnya.
- **Scaled residual init**: inisialisasi GPT-2 yang mengecilkan bobot proyeksi penulis residual (`c_proj`) dengan faktor \(1/\sqrt{2L}\) (std \(0{,}02/\sqrt{2L}\)) agar ragam residual stream tidak tumbuh dengan kedalaman.
- **TinyStories**: dataset cerita pendek sintetis berkosakata anak 3–4 tahun yang dibangkitkan GPT-3.5 dan GPT-4 (Eldan & Li, 2023; lisensi CDLA-Sharing-1.0); dipakai melatih model tinyllamas, termasuk stories260K.
- **Smoke test**: uji singkat (di kursus ≤ 60 detik CPU, model dan data mainan) yang membuktikan kode berjalan ujung ke ujung dan loss turun; tidak membuktikan kualitas model.

Istilah tambahan (tidak dimiliki modul lain):
- **Paritas logit**: uji bahwa dua implementasi (mis. kelas sendiri vs `transformers`, PyTorch vs JavaScript) menghasilkan logit yang sama dalam toleransi tertentu untuk input yang sama; bukti terkuat bahwa forward benar.
- **Overfit satu batch**: pemeriksaan kewarasan dengan melatih berulang pada satu batch tetap; model yang benar harus bisa menekan loss mendekati nol.
- **Epoch**: satu kali lintasan penuh atas dataset; jumlah epoch = total token yang dilihat / token dataset.
- **Token per langkah**: B × T × K × jumlah GPU; ukuran batch sesungguhnya dalam token untuk satu langkah optimizer.
- **Cosine decay**: jadwal lr yang turun mengikuti setengah gelombang kosinus dari lr maksimum ke lr minimum sesudah warmup.
- **Conv1D (Hugging Face)**: layer di `transformers` yang bekerja seperti `nn.Linear` tetapi menyimpan bobot berbentuk (in, out); dipakai GPT-2 sehingga bobotnya harus ditranspos saat dipindah ke `nn.Linear`.
- **Rekaman run acuan**: deret angka (loss, attention) dari run mainan Python ≤ 60 detik yang disimpan sebagai data berlabel "rekaman", dipakai lab bila training di browser belum tersedia.

Istilah milik modul lain yang dipakai (tautkan, jangan definisikan ulang): Teacher forcing (M08), Logit, Cross-entropy, Temperature (M03), Learning rate, Warmup, Weight decay, Gradient clipping, Overfitting (M05), Decoder-only, Residual stream, Weight tying, RMSNorm, SwiGLU (M12), RoPE (M11), Causal mask (M10), Top-k sampling, Greedy decoding (M26), Mixed precision, MFU, Speedrun, Throughput token (M16), Prefill (M22).

## 15. Catatan ketidakpastian & koreksi

### 15.1 Belum terverifikasi

- **Epoch stories260K:** jumlah token TinyStories dengan tokenizer tok512 tidak diketahui (dataset tidak diunduh), sehingga epoch dari 6,55 miliar token yang dilihat tidak dihitung. Lama training model 260K sendiri juga tidak disebut; README hanya menyebut seri tinyllamas "a few hours" di 4×A100 40GB (110M ±24 jam).
- **Jadwal lr llm.c:** lr 6·10⁻⁴, warmup 700, wd 0,1, dan lr akhir 0 (`-q 0.0`) dibaca dari Discussion #481 (lr akhir 0 dikoreksi oleh verifikasi; versi awal catatan menyebutnya asumsi). Rumus warmup persis llm.c tidak diverifikasi; preset lab memakai rumus nanoGPT (ditandai di sidecar). Jumlah langkah 19.073 diturunkan dari 10¹⁰ / 524.288, bukan dikutip.
- **Lisensi microgpt:** blog tidak menyebut lisensi gist. (Koreksi verifikasi: API GitHub repo `stanford-cs336/assignment1-basics` melaporkan `spdx_id` MIT, jadi lisensi CS336 Tugas 1 sudah terverifikasi.) README repo A1 masih berjudul "CS336 Spring 2025 Assignment 1: Basics" walau kursus Spring 2026 sedang berjalan; handout 2026 tidak dibuka.
- **Kecepatan JavaScript `lab-gpt-mainan-live`:** perkiraan "5–20× lebih lambat dari torch CPU" adalah aturan praktis, belum diukur. Builder wajib mengukur dan menyesuaikan langkah/batch.
- **Angka GPT-2 2019** (±$43.000, 168 jam) adalah klaim README nanochat, bukan pernyataan OpenAI. Penyebab angka "117M" di paper GPT-2 (vs 124.439.808) tidak dijelaskan paper; jangan menulis penyebabnya sebagai fakta.
- **Tiga angka waktu nanochat** tidak saling bertentangan tetapi mengukur hal berbeda: leaderboard 1,65 jam (waktu sampai CORE GPT-2), komentar `speedrun.sh` "approximately 1.5 hours", dan judul README "$48 (~2 hours of 8XH100)". `pushed_at` repo (2026-09-07) lebih baru daripada commit terakhir `master` (2026-07-03); penyebabnya tidak diselidiki.
- **Daftar op autocast** (mana yang tetap float32) tidak disalin karena halaman dokumentasi tidak terbaca utuh oleh `fetch-text`.

### 15.2 Koreksi dan usulan terhadap spesifikasi M13

1. **Tulang punggung kode (Deliverable 1, petunjuk pramuka S3 §2).** nanochat **tidak** disarankan sebagai tulang punggung kode M13. `gpt.py` commit `92d63d4` memuat banyak trik speedrun (smear, backout, value embedding, `resid_lambdas`/`x0_lambdas`, softcap 15, QK-norm, ReLU², sliding window `"SSSL"`, RoPE base 100.000, inisialisasi khusus, Muon) dan mensyaratkan FA3/SDPA fallback; ini bahan M16–M20, bukan GPT pertama pembaca. Usulan: gaya kode nanoGPT (preset GPT-2) + `model.py` llama2.c (preset Llama), nanochat dipin di commit `92d63d4` sebagai acuan tahapan dan angka, microgpt sebagai "satu halaman".
2. **"Bukti logit identik" untuk KV cache** harus dibaca "token identik; logit sama sampai pembulatan float32" (terukur ≤ 1,9·10⁻⁵ pada 260K, ≤ 1,8·10⁻⁴ pada GPT-2). Lab dan uji wajib memakai toleransi.
3. **"Konfigurasi mini kursus" belum didefinisikan di mana pun.** Usulan R13: `mini` (V 88, T 32, L 2, H 2, d 32; 29.312 parameter) sebagai config `lab-gpt-mainan-live`, default `train.py`, dan preset `lab-shape-tracer`; `smoke` (d 16, T 16; 8.256 parameter) untuk `test_smoke_pretrain.py` ("±10 ribu parameter" di spesifikasi).
4. **Format data Bahasa Mini untuk training:** aliran `kata … </s>` tanpa `<s>` (alasan §2.6). Usul dicatat di FOUNDATION-SPEC §4 atau di antarmuka `prepare_mini.py`.
5. **`lab-gpt-mainan-live` "loss turun menuju lantai dalam ≤ 30 detik":** rekaman Python membutuhkan 3.000 langkah (39,8 detik torch CPU) untuk mencapai 1,106 (lantai 1,074). Di browser, 30 detik realistis hanya ±300–600 langkah (NLL ±1,3). Harapan di halaman perlu disesuaikan ("mendekati", bukan "mencapai"), dan rekaman 3.000 langkah dipakai untuk memperlihatkan sisa perjalanan.
6. **Ketergantungan antarmodul:** preset Llama butuh GQA dan KV cache di attention sejak M13, sedangkan OWNERSHIP menaruh GQA di `attention_variants.py` milik M17. Usulan: `CausalSelfAttention` (M10) menerima `n_kv_head`, `rope`, `cache`, `start_pos` sejak awal (§11.4). Perlu keputusan orchestrator sebelum build M10/M12/M13.
7. **Jebakan pemuatan tambahan** untuk `s-muat-gpt2` (spesifikasi hanya menyebut transpose `Conv1D`): lewati 12 buffer `h.N.attn.bias`; untuk stories260K buang awalan `_orig_mod.` dan abaikan `output.weight` duplikat.
8. **Konvensi RoPE** harus dikunci di Fase 0B: pasangan bertetangga (llama2.c), bukan `rotate_half` HF; salah konvensi tetap berjalan tetapi menggeser logit sampai 10,97 (§11.1 latihan 3).

### 15.3 Catatan terhadap FACTS dan pramuka

- FACTS §3 "GPT-2 small: 124.439.808 parameter; metadata safetensors melaporkan 137.022.720 karena menghitung 12 buffer causal mask" kini terbukti [mesin]: `load_file` memberi 160 tensor dengan total 137.022.720 angka, termasuk 12 tensor `h.N.attn.bias` (1, 1, 1024, 1024).
- FACTS §2 "`torch.load` default menolak objek Python sembarang" — dipertegas: dict berisi tensor, angka, string (termasuk `stories260K.pt`) lolos; objek dataclass ditolak.
- Pramuka S3 §2: semua butir yang dipakai M13 cocok dengan sumber (nanochat MIT, dibuat 2025-10-13, commit 2026-07-03, push 2026-09-07, leaderboard 1,65 jam, $48, spot $15, nanoGPT deprecated Nov 2025, microgpt 200 baris, Raschka Apache-2.0, `runcpu.sh`), kecuali rekomendasi "nanochat sebagai tulang punggung" (koreksi 15.2 nomor 1). Klaim S3 "GPT-2 asli 2019 = 32 TPU v3 × 168 jam" — angka "32 TPU v3" tidak ditemukan di README nanochat yang dibuka; yang ada hanya baris leaderboard "168 hours".

### Log verifikasi (24 December 2026)

Verifikator independen: lint, cakupan spesifikasi, 30 klaim berisiko. Alat: introspeksi venv, forward numpy independen untuk stories260K, inferensi CPU GPT-2, `fetch-text` ke sumber primer, `yt-verify`. Cakupan spesifikasi lengkap (7 lab dengan algoritma dan ≥ 3 vektor uji, G1–G7, 10 kartu fungsi, 11 istilah, Deliverable 1–8, empat hitungan wajib, lima miskonsepsi); satu celah kecil, yaitu lisensi bobot stories260K (Deliverable 3), sudah ditutup.

| # | Klaim | Verdict | Sumber | Perubahan |
|---|---|---|---|---|
| 1 | Versi venv: torch 2.16.0+cpu, numpy 2.5.5, transformers 5.27.1, safetensors 0.8.0 | benar | introspeksi venv | — |
| 2 | Signature 10 kartu fungsi §4.9 | benar (`torch.inference_mode` terbaca `(mode=True)` tanpa anotasi tipe; tidak material) | `inspect.signature` di venv | — |
| 3 | `torch.cuda.amp.GradScaler/autocast` memicu peringatan deprecated | benar (FutureWarning, teks menyarankan `torch.amp.*('cuda', …)`) | dijalankan | — |
| 4 | Kutipan docstring `torch.compile` "inductor is the default backend" | salah kutip kecil: teks asli `"inductor" is the default backend` | `inspect.getdoc(torch.compile)` | kutipan §4.9 diperbaiki |
| 5 | `get_float32_matmul_precision()` default `"highest"`; tanpa kernel yang sesuai dihitung seperti "highest" | benar | docstring + dijalankan | — |
| 6 | transformers 5.27.1: `_keys_to_ignore_on_load_unexpected = ["attn.bias", "crossattention.bias"]`; init `c_proj` std = 0,02/√(2·n_layer) | benar | source terpasang `modeling_gpt2.py` | — |
| 7 | `stories260K.pt`: 1.061.090 byte, 48 tensor, 292.800 angka, 260.032 unik, awalan `_orig_mod.`, `output.weight` = `tok_embeddings.weight`, `model_args`, iter 98.000, best_val_loss 1,2968, config (batch 128, lr 10⁻³, warmup 1.000, wd 0,01, β₂ 0,99, bf16, compile True, run 2023-08-13) | benar | `torch.load` default dijalankan ulang | — |
| 8 | Vektor paritas 260K tiga prompt (ID token, top-k, logit 17,7994 dan 12,21803, argmax per posisi) dan peta attention lapis 0 head 0 | benar | forward numpy float64 yang ditulis ulang secara independen dari state dict + `sentencepiece` `tok512.model` | — |
| 9 | Vektor uji temperature/top-k/entropy §7.2, greedy "Once upon a time…", jebakan `rotate_half` §11.1 (10,97; 0,8054; `' she'` 0,0969) | benar | forward independen yang sama | — |
| 10 | GPT-2: 160 tensor, 137.022.720 angka, config resmi, 124.439.808 parameter, 149 kunci `state_dict`, `sdpa`, tying, top-3 "Hello, my name is" dan "The capital of Indonesia is" | benar | header safetensors + `GPT2LMHeadModel` (inferensi CPU) | — |
| 11 | Jumlah parameter smoke 8.256, mini 29.312, 260K 260.032, GPT-2 124.439.808, varian V 50.304 = 124.475.904; d_ff 172; 121.344 parameter tanpa decay | benar | dihitung ulang di Python | — |
| 12 | ln V (4,4773; 6,2383; 10,8249), σ = 0,02√d, Σt² dan Σt (rasio 43,0/171,0/341,7), memori KV cache (1.280 B/token; 655.360 B; 73.728 B/token; 72 MiB) | benar | dihitung ulang di Python | — |
| 13 | Jadwal lr nanoGPT (2,9985·10⁻⁷ … 6·10⁻⁵) dan shakespeare_char, epoch 32,639/81,605/10,770, throughput llm.c 1.851.852 token/s → 1,50 jam → $21,00 | benar | dihitung ulang di Python | — |
| 14 | Bahasa Mini: 142.615/14.229 token, 20 token pertama, start batch seed 1948 `[39668, 112148, 130936, 123366]`, baris 0 | benar | `bahasa_mini_ref.py` (R03) + `project/llm_mini/rng.py` | — |
| 15 | README nanoGPT: "Update Nov 2025 … very old and deprecated", ±4 hari 8×A100 40GB, loss ±2,85, tabel baseline 3,11/3,12 … 2,56/2,54, shakespeare_char 1,4697 (±3 menit), versi CPU 1,88 | benar | raw README nanoGPT | — |
| 16 | llm.c #481: 90 menit, $20, ±$14/jam, 8×A100 80GB SXM, MFU ±60%, HellaSwag 29,9 vs 29,4 (GPT-3 Small 33,7), 10B token FineWeb, 28 Mei 2024, flag `-l 0.0006 -u 700 -c 0.1` | benar | github.com/karpathy/llm.c/discussions/481 | — |
| 17 | lr minimum llm.c ditulis "asumsi" | salah status: perintah resmi memuat `-q 0.0` (fraksi lr akhir 0) | Discussion #481 + usage `train_gpt2.cu` | §5.1, §7.5, §15.1 dan sidecar `jadwal_training` diperbarui |
| 18 | llm.c 19.073 langkah | tidak dikutip dari sumber; diturunkan ⌊10¹⁰ / 524.288⌋ | hitungan | label "diturunkan" di §2.8, §15.1, sidecar |
| 19 | Leaderboard nanochat 3,04 → 2,91 → 2,76 → 2,02 → 1,80 → 1,65 jam (29 Jan – 14 Mar 2026), CORE 0,256525, $48, ±$3/GPU/jam, $24/jam, spot ±$15, ±$43.000, 168 jam, "4e19 FLOPs … kindergartener", tanpa autocast/`COMPUTE_DTYPE` | benar; tetapi target CORE adalah GPT-2 **1.6B**, dan kutipan asli "so 2 hours is ~$48" | raw README nanochat | klarifikasi + kutipan diperbaiki di §5.2 |
| 20 | Panduan "Beating GPT-2 for <<$100: the nanochat journey" = Discussion #481 repo nanochat (1 Feb 2026) | benar (nomornya kebetulan sama dengan llm.c #481) | README "Guides" + judul halaman diskusi | — |
| 21 | nanochat `gpt.py` commit `92d63d4` (2026-07-03, "clean up fragile code"): QK-norm, untied, ReLU², `"SSSL"`, `MuonAdamW`, smear, backout, value embedding, `resid_lambdas`/`x0_lambdas`, softcap 15, RoPE base 100.000, init `wte` 0,8 / `lm_head` 0,001 / proyeksi nol, `Linear` yang meng-cast bobot, FA3 + SDPA fallback; `speedrun.sh` d24, ratio 8, fp8, device batch 16, ±1,5 jam; `runcpu.sh` (17 Jan 2026, ±30 menit M3 Max, depth 6, head-dim 64, window L, 512, 16.384, 5.000 iterasi) | benar | berkas raw di commit pin + GitHub API commits | — |
| 22 | Tanggal dan lisensi repo: nanochat dibuat 2025-10-13, push 2026-09-07, MIT; nanoGPT `3adf61e` 2025-11-12, MIT; llm.c push 2025-06-26, MIT; llama2.c push 2024-08-06, MIT; minGPT MIT, "semi-archived" (Jan 2023), ±300 baris | benar | GitHub API + README | — |
| 23 | Lisensi CS336 Tugas 1 "tidak terdeteksi API GitHub" | salah: `spdx_id` MIT; README masih "CS336 Spring 2025 Assignment 1: Basics", commit terakhir 2026-04-07 (benar) | GitHub API + raw README | §13.3 dan §15.1 diperbaiki |
| 24 | Raschka: Apache-2.0, ISBN 9781633437166, daftar bonus Bab 4/5 | benar; API GitHub `NOASSERTION` tetapi isi berkas Apache 2.0; daftar bonus Bab 5 juga memuat Tiny Aya | `LICENSE.txt` + README | catatan lisensi §13.1 dan Tiny Aya §6 ditambahkan |
| 25 | microgpt: 12 Feb 2026, 200 baris tanpa dependensi, 32.000 nama, vocab 27, 4.192 parameter, RMSNorm/tanpa bias/ReLU, 1.000 langkah ±3,3 → ±2,37, ±1 menit di MacBook, KV cache saat training | benar | karpathy.github.io/2026/02/12/microgpt/ | — |
| 26 | llama2.c: skala init pada `w3.weight`/`wo.weight`, rumus `hidden_dim`, warmup `learning_rate * it / warmup_iters`, `min_lr = 0.0`, "a few hours" di 4×A100 40GB, 110M ±24 jam, val loss 260K 1,297, kutipan "brief training guide" | benar | `model.py`, `train.py`, README | — |
| 27 | TinyStories arXiv 2305.07759 (v1 12 Mei 2023, v2 24 Mei 2023), kosakata anak 3–4 tahun, GPT-3.5/GPT-4; dataset `cdla-sharing-1.0` | benar | arXiv abs + API HF dataset | — |
| 28 | torch 2.6.0 rilis 2025-01-29 "(FACTS/R00)" | tanggal benar, atribusi salah (tidak ada di FACTS) | PyPI `upload_time` | atribusi diganti PyPI di §4.9 dan §6 |
| 29 | Enam video §12 + satu kandidat cadangan | benar: semua ok, embeddable, judul/kanal/durasi/tanggal/chapter cocok | `tools/yt-verify.mjs` 24 Des 2026 | — |
| 30 | Lisensi bobot tinyllamas (Deliverable 3, sebelumnya tidak disebut) | benar: tag API HF `license:mit` (cocok dengan R12) | `huggingface.co/api/models/karpathy/tinyllamas` | lisensi ditambahkan di §13.2 (Deliverable 3) |
| 31 | Kutipan paper GPT-1 §4.1 dan GPT-2 §2.3/Tabel 2 | tidak dicek ulang oleh verifikasi (bersumber salinan PDF R01) | — | — |

### Fakta lintas modul

- stories260K.pt dimuat `torch.load` default (weights_only=True) di torch 2.16.0; kunci berawalan `_orig_mod.`; `output.weight` = `tok_embeddings.weight` (292.800 angka tersimpan, 260.032 unik); model_args dim 64, n_layers 5, n_heads 8, n_kv_heads 4, vocab 512, multiple_of 4, max_seq_len 512, dropout 0,05; iter 98.000, best_val_loss 1,2968 — mesin, 2026-12-24
- Config training stories260K: batch 128 × 512 (65.536 token/iterasi), max_iters 100.000, lr 1e-3, warmup 1.000, cosine ke 0, wd 0,01, β (0,9; 0,99), clip 1,0, bf16, compile True, run 2023-08-13 — stories260K.pt['config'] + llama2.c train.py, 2026-12-24
- Kelas GPT R13 preset llama (RoPE pasangan bertetangga) mereproduksi logit numpy run.c stories260K dengan |Δ| ≤ 8,6e-6; top-1 "Tom had a red ball" → "." 0,6127, "Lily and Ben were" → " play" 0,3593 — mesin, 2026-12-24
- GPT-2 safetensors: 160 tensor, 137.022.720 angka (12 buffer h.N.attn.bias); kelas sendiri dengan 48 transpose Conv1D cocok dengan GPT2LMHeadModel transformers 5.27.1 sampai |Δlogit| ≤ 4,6e-5; state_dict HF v5 149 kunci — mesin, 2026-12-24
- transformers 5.27.1 GPT2PreTrainedModel._init_weights: std 0,02 dan c_proj std 0,02/√(2·n_layer); `_keys_to_ignore_on_load_unexpected = ["attn.bias", "crossattention.bias"]` — source terpasang, 2026-12-24
- torch 2.16.0: torch.compile default (inductor) gagal di Windows tanpa MSVC ("InvalidCxxCompiler: Compiler: cl is not found"); backend "eager"/"aot_eager" jalan; state_dict modul ter-compile berawalan `_orig_mod.` — mesin, 2026-12-24
- torch 2.16.0: torch.cuda.amp.GradScaler/autocast memicu peringatan deprecated (pakai torch.amp.GradScaler("cuda"), torch.amp.autocast("cuda")); torch.compile menambah parameter name, recompile_limit, isolate_recompiles, dynamic_shapes, backend default None (= inductor) — introspeksi, 2026-12-24
- KV cache: token greedy identik dengan/tanpa cache; |Δlogit| ≤ 1,9e-5 (stories260K) dan ≤ 1,8e-4 (GPT-2) karena pembulatan float32 — mesin, 2026-12-24
- Loss awal model acak ≈ ln V + σ²/2 dengan σ ≈ 0,02√d (d 768, V 50.257 → terukur 10,99; ln V = 10,825) — mesin, 2026-12-24
- Bahasa Mini aliran "kata … </s>" tanpa <s>: corpus(20000, seed 1) = 142.615 token (train.bin uint16 285.230 byte); corpus(2000, seed 2) = 14.229 token; lantai oracle sampel validasi 1,07417 — mesin, 2026-12-24
- Konfigurasi `mini` (V 88, T 32, L 2, H 2, d 32) = 29.312 parameter; `smoke` (d 16, T 16) = 8.256 — mesin, 2026-12-24
- Rekaman mini 3.000 langkah (B 16, lr 3e-3, 39,8 detik CPU): NLL validasi 4,53 → 1,106; pola menyalin T4 terbentuk ±300 langkah, ketergantungan T3 antara langkah 1.000 dan 3.000 — mesin (rekaman), 2026-12-24
- nanoGPT README: "Update Nov 2025 … very old and deprecated"; GPT-2 124M ±4 hari 8×A100 40GB, loss ±2,85; baseline OWT gpt2 3,11/3,12; shakespeare_char val 1,4697 (±3 menit, 1 A100) — github.com/karpathy/nanoGPT, 2026-12-24
- nanoGPT config GPT-2: 12 × 1.024 × 40 = 491.520 token/iterasi, 600.000 iterasi (294,9 miliar token); OWT train 9.035.582.198 token (≈ 32,6 epoch) — config/train_gpt2.py + data/openwebtext/prepare.py, 2026-12-24
- llm.c: GPT-2 124M ±90 menit di 8×A100 80GB (±$14/jam ≈ $20), 10B token FineWeb, total batch 524.288, HellaSwag 29,9 vs GPT-2 29,4 — github.com/karpathy/llm.c/discussions/481 (2024-05-28), 2026-12-24
- nanochat (MIT, commit 92d63d4 2026-07-03): time-to-GPT-2 3,04 jam (2026-01-29) → 1,65 jam (2026-03-14) di 8×H100, ±$48; gpt.py: rotary base 100000, QK-norm, ReLU², untied, softcap 15, window "SSSL", MuonAdamW, tanpa torch.amp.autocast — README + nanochat/gpt.py, 2026-12-24
- microgpt (2026-02-12): 200 baris Python murni, 4.192 parameter, 32.000 nama, vocab 27, RMSNorm/tanpa bias/ReLU, 1.000 langkah loss ±3,3 → ±2,37 (±1 menit) — karpathy.github.io/2026/02/12/microgpt, 2026-12-24
- GPT-1: 12 layer, d 768, 12 head, FFN 3.072, Adam 2,5e-4, warmup 2.000 + cosine, batch 64 × 512, 100 epoch, N(0; 0,02), BPE 40.000 merge; GPT-2: pre-LN + LN akhir, skala residual 1/√N, vocab 50.257, konteks 1.024, batch 512, Tabel 2 menulis 117M — PDF paper GPT-1/GPT-2, 2026-12-24
- llama2.c model.py menerapkan skala residual 0,02/√(2L) pada wo dan w3 (bukan w2); hidden_dim = multiple_of · ceil(int(8d/3)/multiple_of) — github.com/karpathy/llama2.c model.py, 2026-12-24
- Video M13 lolos yt-verify: kCc8FmEb1nY, l8pRSuU81PU, Mn_9W1nCFLo, 80bIUggRJf4, wjZofJX0v4M, 7xTGNNLPyMI — tools/yt-verify.mjs, 2026-12-24
- CS336 `assignment1-basics`: lisensi MIT (GitHub API `spdx_id`), commit terakhir 2026-04-07, README masih berjudul "CS336 Spring 2025 Assignment 1: Basics" — api.github.com + raw README, 2026-12-24
- llm.c Discussion #481: perintah resmi memakai `-l 0.0006 -u 700 -q 0.0 -c 0.1 -b 64 -t 1024 -d 524288` (lr meluruh ke 0 di akhir; `-q` = fraksi lr akhir menurut usage `train_gpt2.cu`) — github.com/karpathy/llm.c/discussions/481, 2026-12-24
