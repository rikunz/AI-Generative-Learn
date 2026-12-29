# Spesifikasi Fondasi (Fase 0)

> Apa yang harus ada sebelum riset dan build modul bisa berjalan. Dikerjakan **orchestrator** (satu sesi, tanpa swarm). Agent riset membaca dokumen ini untuk tahu alat apa yang tersedia bagi lab; builder membaca versi API final di `_swarm/AUTHORING-GUIDE.md` §7 yang diisi setelah Fase 0B selesai.
> Status tiap butir dicatat di `_swarm/STATUS.md` (bagian Fondasi).

## 1. Dua tahap

| Tahap | Isi | Harus selesai sebelum | Perkiraan |
|---|---|---|---|
| **0A — prasyarat riset** | venv verifikasi, tool riset, folder kerja | riset gelombang 1 | ±30 menit |
| **0B — fondasi halaman** | design system, runtime, library lab, aset inti, template modul, tool QA, kerangka `project/` | build gelombang 1 | ±1–2 hari kerja orchestrator |

Riset gelombang 1 boleh berjalan bersamaan dengan 0B.

## 2. Fase 0A — prasyarat riset

1. **Venv** `.work/venv` (Python 3.12, CPU) dengan `uv`. Wheel sudah ada di cache `uv` dari kursus tetangga, jadi pemasangan cepat. Daftar paket dipin di `tools/requirements-venv.txt`:
   - inti: `torch` (CPU), `transformers`, `tokenizers` (pin ke versi yang teruji bersama `transformers`; pramuka S3 mencatat `tokenizers` 1.0.0 baru rilis dan belum teruji), `datasets`, `accelerate`, `peft`, `trl`, `safetensors`, `huggingface_hub`, `sentencepiece`, `tiktoken`, `einops`, `torchinfo`, `numpy`, `scipy`, `scikit-learn`, `pytest`;
   - teks dan retrieval: `sentence-transformers`, `faiss-cpu`, `bm25s`, `gensim`, `umap-learn`, `datasketch`, `sacrebleu`, `nltk`, `jsonschema`;
   - interpretability dan viewer: `transformer-lens`, `sae-lens`, `nnsight`, `captum`, `bertviz`, `netron`, `torchview`;
   - serving dan evaluasi: `fastapi`, `uvicorn`, `lm-eval`.
   Paket yang bentrok dipasang di venv sekali-pakai di `.work/scratch/`, bukan di venv bersama.
2. **Antrean proses.** Pasang pembatas seperti di AI Image (`sitecustomize.py`: paling banyak 4 proses `torch` bersamaan di seluruh mesin, prioritas CPU rendah). RAM 16 GB pernah habis saat 8 agent bekerja.
3. **Cache Hugging Face** di `.work/cache/hf` (drive D:). Jangan memakai drive C:.
4. **Tool riset**: `tools/fetch-text.mjs`, `tools/yt-verify.mjs` (sudah ada), `tools/lint-research.mjs`, `tools/status.mjs`.
5. **Uji 0A**: `python project/check_env.py` versi awal mencetak versi paket; `node tools/plan.mjs check` 0 error; `node tools/test-workflows.mjs` lolos.

## 3. Fase 0B — fondasi halaman

### 3.1 Diadaptasi dari `../AI Image` (salin, lalu sesuaikan; sumber tidak diubah)

| Berkas | Asal | Penyesuaian |
|---|---|---|
| `assets/css/course.css` | AI Image | judul kursus; warna jenis layer (§6 MEDIA-PLAN) |
| `assets/js/core/course.js` (runtime `VAI`) | AI Image | awalan penyimpanan `aigen.`; teks antarmuka |
| `assets/js/lib/plot2d.js` (`Plot`) | AI Image | tambah `Plot.tokens` (pita token berwarna), `Plot.matrix` (matriks berlabel), `Plot.bars` untuk distribusi token |
| `assets/js/lib/viz3d.js` (`V3`) | AI Image | tambah pembantu di 3.3 |
| `assets/js/lib/nn.js` (`NN`) | AI Image | dipakai untuk MLP dan training mainan; kernel WASM ikut |
| `assets/js/lib/img.js` (`IMG`) | AI Image | dipakai untuk aljabar linear (`IMG.la`), RNG, dan lab gambar di M34 dan M36 |
| `assets/js/lib/gen.js` (`GEN`) | AI Image | score eksak GMM untuk M36 |
| `assets/vendor/` (three.js, KaTeX) | AI Image | — |
| `assets/js/pages/*.js`, `pages/*.html`, `index.html` | AI Image | fase integrasi |
| `tools/check-page.mjs`, `probe.mjs`, `qa-server.mjs`, `browser.mjs`, `build-index.mjs` | AI Image `_swarm/tools/` | path baru (`tools/`, `.work/qa/`) |
| `_swarm/templates/module-template/` | AI Image | contoh lab diganti lab teks (3.5) |

### 3.2 Library baru

Semua library berupa skrip klasik (tanpa ES module, tanpa `fetch`), mendaftarkan satu global, dan diuji silang terhadap Python (`tools/lib-tests/`). RNG bersama: mulberry32 + Box–Muller dengan replika Python bit-per-bit (salin `vai_rng.py` dari AI Image ke `project/llm_mini/rng.py`).

**`TXT`** (`assets/js/lib/txt.js`) — teks, token, dan language model klasik
- `TXT.utf8(str)` → code point, byte, bentuk normalisasi.
- `TXT.bpe.train(text, {merges, byteLevel})` → `{merges, vocab, trace}`; `TXT.bpe.encode/decode`; `TXT.bpe.step()` untuk training satu merge per klik. Aturan seri harus meniru `tokenizers` 0.23.3 (R06): pasangan dengan hitungan terbesar, lalu (ID kiri, ID kanan) terkecil; ID dasar byte-level = 256 karakter `bytes_to_unicode` urut code point (`!` = 0, `Ġ` = 220), token baru mendapat ID 256, 257, …; hitungan pasangan ikut menghitung kemunculan yang tumpang-tindih, dan penggantian dilakukan kiri ke kanan. Vektor uji di R06 §7.2.
- `TXT.tok.load(VAI.assets['tok-…'])` → `encode`, `decode`, `tokens` untuk tokenizer nyata yang dibundel (`tok-gpt2` = r50k, `tok-modern` = o200k). Aset berformat panjang tiap token (uint8) lalu byte token bersambung urut peringkat, di-gzip lalu base64, jadi `load` harus mendekompresi gzip (inflate di JS, atau `DecompressionStream` yang asinkron). Algoritma acuan: `.work/scratch/riset-M06/code/tok_ref.mjs` (algoritma tiktoken; regex o200k mengganti `(?i:…)` dengan kelas eksplisit, regex r50k memakai pola asli GPT-2); vektor paritas 1.513 baris di `.work/scratch/riset-M06/out/js/vectors.json`.
- `TXT.ngram(order, {level: 'char'|'word', smoothing})` → `fit`, `prob`, `nextDist`, `sample`, `perplexity`, `stats`.
- `TXT.mini` — Bahasa Mini (§4): `sample(rng)`, `corpus(n, seed)`, `nextDist(prefixTokens)` (eksak), `logprob(tokens)`, `entropyRate()` (nilai eksak praterhitung beserta versinya, bukan Monte Carlo), `vocab`, `world`, `qa(n, seed)`.
- `TXT.entropy`, `TXT.crossEntropy`, `TXT.kl`, `TXT.softmax(logits, T)`, `TXT.logsumexp`.
- `TXT.zipf(tokens)`, `TXT.bm25(docs)`, `TXT.minhash(shingles, k)`, `TXT.bleu(cand, refs, {maxN, lowercase, tokenize, smooth, effectiveOrder, corpus})` dengan semantik persis sacreBLEU, supaya vektor uji R09 §7.6 lolos.

**`LM`** (`assets/js/lib/lm.js`) — Transformer mini di browser
- `LM.load(VAI.weights['stories260k'])` → `model` dengan `cfg`, `tok`. Tokenizer mengikuti llama2.c persis (R01 builder notes dan §4): encode = BOS id 1, token spasi dummy-prefix, lalu merge BPE greedy menurut skor; decode membuang spasi awal sesudah BOS, memetakan `<0xNN>` ke byte mentah, dan berhenti bila token berikutnya BOS. Vektor uji: teks greedy "Once upon a time" (96 langkah) dan top-5 token berikutnya (toleransi ±0,002) di R01; ids `[1, 403, 407, 261, 378]` dan nilai z untuk prompt yang sama di R04.
- Arsitektur yang didukung: gaya Llama (RMSNorm, RoPE, SwiGLU, GQA) dan gaya GPT-2 (LayerNorm, posisi terlatih, GELU).
- `model.run(ids, opts)` → `{logits, acts}`; `opts.capture` (daftar titik: `embed`, `resid_pre[l]`, `q[l]`, `k_pre[l]` (sebelum RoPE), `k[l]`, `v[l]` (dipakai M17 `lab-mla`), `attn_pattern[l]`, `attn_out[l]`, `mlp_pre[l]` (pre-activation gate, dipakai M04), `mlp_act[l]` (sesudah perkalian gerbang SwiGLU, dipakai M12), `mlp_out[l]`, `resid_post[l]`, `final_norm`), `opts.ablate` (head atau sublayer; nol atau rata-rata; ablasi per head bekerja pada titik tangkap `z[l]` per head sebelum proyeksi O), `opts.patch` (ganti aktivasi di layer dan posisi), `opts.steer` (`{layer, vec, alpha, start}`; `start` = posisi pertama yang disetir, default sesudah prompt, karena steering di semua posisi merusak teks jauh lebih cepat; R42). Titik tangkap tambahan dari R41: `z[l]` (keluaran per head) dan `final_scale` (faktor skala norm akhir untuk atribusi logit langsung).
- `model.step(tokenId, cache)` untuk generasi dengan KV cache; penghitung operasi dengan dan tanpa cache.
- `model.lens(resid)` → logit lens.
- `LM.sample.process(logits, {bias, repetitionPenalty, frequencyPenalty, presencePenalty, mask, temperature, topK, topP, minP})`, `LM.sample.pick(probs, rng)`, `LM.beam(model, ids, {width, steps})`, `LM.tree(model, ids, {depth, branch})`. Algoritma normatif di R26 §7.0: urutan bias → repetition → frequency/presence → mask → (T = 0 → argmax) → temperature → top-k (nilai seri disimpan) → top-p (kumulatif menaik, simpan ≥ 1) → min-p (argmax selalu disimpan) → softmax. `pick` memakai aturan `c > u·S` (setara `searchsorted(side='right')`) dengan tepat satu `rng.uniform()` per token. Enam vektor paritas JS↔Python di R26 §7.1 dan sidecar `paritas_js`.
- `LM.quant(model, {bits, perChannel, scheme, target, rounding})` → model terkuantisasi + statistik galat (M38). `target` 'all' atau 'linear'; `scheme` termasuk 'ternary'; pembulatan round-half-to-even (rne) seperti PyTorch; keluaran memuat statistik galat per tensor. Per tensor (`perChannel: false`) = satu skala per matriks per layer, bukan satu skala untuk bobot bertumpuk semua layer; `asym` memaksa rentang memuat 0 dan menjepit titik nol (diperbaiki orchestrator 26 Des 2026 setelah QA M38; kini identik dengan kuantizer `VAI.m38.quantModel`). Default lab per-channel: pada model 260K, 4-bit per-tensor sudah merusak (PPL 36,7 pada set evaluasi lab) dan 3-bit merusak bahkan per-channel (R38).
- `LM.tiny({vocab, d, layers, heads, ctx, seed})` → model mainan dengan `trainStep(batch, {lr})` (backward manual, diuji terhadap gradien PyTorch). **Prioritas 2**: bila tidak selesai di Fase 0B, lab `training live` yang bergantung padanya memakai rekaman run acuan berlabel.
- Kecepatan terukur (Fase 0B, Node 24 di mesin pembuat): forward model 260 ribu parameter pada 64 token ±30–35 ms; generasi dengan KV cache ±1.900 token per detik. Target awal 20 ms adalah perkiraan; JS polos di mesin ini hanya ±400–500 juta kali-tambah per detik. Lab yang menjalankan ulang forward pada setiap gerakan slider memakai debounce atau cache hasil.

**`VEC`** (`assets/js/lib/vec.js`) — vektor dan pencarian
- `VEC.unpack(VAI.assets['…'])` → tabel vektor terkuantisasi + label.
- `VEC.cos`, `VEC.dot`, `VEC.norm`, `VEC.knn(table, q, k, metric)`, `VEC.analogy(table, a, b, c, {method})`.
- `VEC.pca(X, k)`, `VEC.tsne(X, {perplexity, iters})` untuk ≤ 500 titik, `VEC.kmeans`.
- `VEC.hnsw.build(X, {M, efConstruction})`, `VEC.hnsw.search(q, {ef})` dengan jejak kunjungan; `VEC.pq.train/encode/decode`.
- `VEC.sgns(corpus, {dim, window, negatives})` → training word2vec mainan dengan `step()`.

**`SIM`** (`assets/js/lib/sim.js`) — simulator
- `SIM.lanes({tasks, lanes, stages, failRate, limit})` → antrean jalur (M33) dan `SIM.batching` (M39).
- `SIM.bt(votes)` Bradley–Terry + bootstrap; `SIM.ci` interval kepercayaan; `SIM.calib` (ECE, diagram reliabilitas, risiko–cakupan).
- `SIM.agent(graph, policy)` mesin keadaan agent; `SIM.reliability(p, n, opts)`.
- `SIM.router` (MoE mainan dengan training), `SIM.bandit`, `SIM.dpo`, `SIM.grpo` (kebijakan mainan untuk M24).

**Tambahan pada `NN` untuk lab `training live`** (17 lab memakainya). Yang sudah ada di `NN` dari AI Image: MLP dengan `forward`, `backward(dY)`, `adam`, `sgd`, dan loss kustom lewat gradien keluaran. Yang perlu ditambah:

| Kebutuhan | Dipakai lab | Prioritas |
|---|---|---|
| Dropout terbalik: mask Bernoulli dengan skala \(1/(1-p)\), hanya aktif saat training (R05: `NN.mlp` AI Image belum punya) | M05 `lab-overfit` | 1 |
| Slope leaky ReLU bisa diatur, default 0,01 seperti PyTorch (`NN` AI Image memakai 0,2) | M04 `lab-mlp-playground`, `lab-aktivasi` | 1 |
| RNN/GRU/LSTM kecil dengan BPTT (`NN.rnn`; sel LSTM dibutuhkan bila `lab-ketergantungan-panjang` menghitung LSTM secara live, R08) | M08 `lab-char-rnn`, `lab-ketergantungan-panjang`; M09 `lab-bottleneck` | 2 |
| Gradien tambahan pada aktivasi tersembunyi (untuk penalti L1) | M42 `lab-sae-mini`, `lab-toy-superposition` | 2 |
| Layer linear beku + adapter low-rank yang dilatih | M23 `lab-lora-live` | 2 |
| Transformer mainan yang bisa dilatih (`LM.tiny`) | M10 `lab-attention-belajar`, M13 `lab-gpt-mainan-live` | 2 |

Prioritas 1 = wajib ada sebelum build gelombang yang memakainya. Prioritas 2 = diusahakan; bila tidak selesai, lab terkait menampilkan **rekaman run mainan**: deret angka (loss, pola attention, posisi titik) yang dihasilkan skrip Python modul itu dalam batas smoke test (model mainan, ≤ 60 detik di CPU), disimpan sebagai data dan diberi label "rekaman". Batas smoke test tidak dilonggarkan untuk keperluan ini. Spesifikasi modul sudah menyebut jalan mundur ini untuk tiap lab terkait.

### 3.3 Pembantu 3D baru di `V3`
`v.arrows(vectors, {labels})` (panah dari titik asal), `v.arcs(points, weights)` (busur attention), `v.graph(nodes, edges, {layout})`, `v.tree(root, {onClick})`, `v.flow(path, {packets})` (paket beranimasi di sepanjang jalur), `v.heatPlane(matrix, {pos, size, cmap})`, `v.tower(layers, {volume})` (menara layer dengan volume sebanding parameter), `v.lanes(tracks)` (jalur paralel sepanjang waktu). Yang sudah ada dan dipakai ulang: `points`, `spheres`, `surface`, `layerStack`, `label`, `box`, `line`, `tube`.

### 3.4 Kerangka `project/`
```text
project/
├─ README.md            peta berkas → modul pemilik (M00)
├─ check_env.py         (M00)
├─ pyproject.toml       paket llm_mini, tanpa dependensi selain torch dan numpy untuk inti
├─ llm_mini/__init__.py, rng.py, bahasa_mini.py   ← ditulis orchestrator di Fase 0B
├─ llm_mini/<berkas>.py                           ← ditulis builder modul pemiliknya (daftar di OWNERSHIP.md)
├─ configs/             (M16)
├─ tests/               smoke test per tahap
└─ capstone/            (M46)
```
Orchestrator menulis **antarmuka** tiap berkas sebagai stub berdokumentasi (nama kelas dan fungsi, signature, docstring, `raise NotImplementedError`) supaya builder modul berbeda memakai nama yang sama. Antarmuka inti: `GPTConfig`, `GPT.forward(idx, targets=None) -> (logits, loss)`, `Tokenizer.encode/decode`, `generate(model, idx, **opts)`.

**Keputusan antarmuka dari riset gelombang 2** (orchestrator, 24 Des 2026):
- `CausalSelfAttention` (pemilik M10) sejak awal menerima `n_kv_head` (GQA; `n_kv_head == n_head` = MHA klasik), `rope` (opsional), `cache` dan `start_pos` (KV cache), karena preset Llama di M13 sudah membutuhkannya (R13). `attention_variants.py` (M17) menambah varian lain (MQA eksplisit, MLA, sliding window, sparse) di atas antarmuka itu, bukan menggantinya.
- **Konvensi RoPE dikunci: pasangan bertetangga** seperti llama2.c (elemen 2i dan 2i+1 diputar bersama), bukan `rotate_half` gaya Hugging Face; hanya dengan konvensi ini bobot stories260K benar di Python (`rope.py`, M11) maupun JavaScript (`LM`). Saat memuat bobot HF ke kode kursus, permutasi Q/K dijelaskan di modul pemakainya.
- **Konfigurasi kursus** (R13): `mini` = V 88, T 32, L 2, H 2, d 32 → 29.312 parameter (default `train.py`, `lab-gpt-mainan-live`, preset shape tracer); `smoke` = d 16, T 16 → 8.256 parameter (`tests/test_smoke_pretrain.py`).
- Inti `llm_mini` boleh bergantung pada `torch`, `numpy`, dan `regex` (regex pra-tokenisasi gaya GPT-2 butuh kelas `\p{L}`; R06).

**Keputusan antarmuka dari riset gelombang 4** (orchestrator, 24 Des 2026):
- `GPT.forward(idx, targets)` (pemilik M13) memakai **`ignore_index=-100`**, konvensi PyTorch dan Hugging Face/trl, bukan −1 gaya nanoGPT. Dengan −1, label −100 dari SFT M22 memicu `IndexError: Target -100 is out of bounds` (diuji R22).
- `generate(model, idx, **opts)` milik M26 (gelombang 5), sedangkan `grpo.py` M24 dibangun lebih dulu di gelombang 4. Karena itu `grpo.py` memakai loop sampling minimal miliknya sendiri, dan nanti boleh beralih ke `generate` M26 tanpa mengubah hasilnya.

### 3.5 Template modul
`_swarm/templates/module-template/` (`index.html`, `data.js`, `labs.js`) dengan empat lab contoh yang lolos QA: (1) kalkulator softmax 2D (`TXT`), (2) panah vektor 3D (`V3.arrows`), (3) model 260 ribu parameter menghasilkan teks dengan logit lens (`LM`, aset nyata), (4) training live MLP (`NN`). Template juga memuat komponen baru: penanda peta anatomi, label tingkat verifikasi pada blok kode, dan kotak "sumber dan tanggal" untuk data bertanggal. Penanda peta anatomi memakai id segmen tetap yang diusulkan R00 §8 (`seg-tokenizer`, `seg-embedding`, `seg-mixer`, `seg-ffn`, `seg-sampling`, `ring-training`, …), supaya modul cukup menyebut id segmen yang aktif.

### 3.6 Uji terima Fase 0B
- `tools/lib-tests/`: paritas JavaScript ↔ Python untuk `TXT.bpe`, `TXT.ngram`, `TXT.mini` (korpus dan `nextDist` identik), `LM` (logit model 260 ribu parameter untuk tiga prompt dalam toleransi), sampler, `VEC.pca` dan `VEC.knn`, `SIM.bt`.
- Template lolos `check-page` (0 error, 0 warning, tanpa overflow di 390 px, tema gelap dan terang) dan `selftest`.
- `node tools/plan.mjs sync --assets` menulis `assets/data/curriculum.js`.
- `_swarm/AUTHORING-GUIDE.md` §7 diisi dengan API final.

## 4. Bahasa Mini v1

Bahasa buatan kecil berbahasa Indonesia yang dibangkitkan **automaton berbobot**: kalimat dipilih dari templat berbobot, slot diisi dari leksikon dengan batasan makna. Karena prosesnya terdefinisi penuh, peluang setiap kalimat dan distribusi token berikutnya bisa dihitung eksak.

> **Status v1: parameter lengkap diadopsi orchestrator pada 24 Des 2026 dari usulan R03 §3B** (riset M03, terverifikasi). Sebelumnya beberapa parameter belum ditetapkan (peluang lokasi, preposisi per kata kerja, kelas subjek, seed dunia, urutan pengambilan RNG). Semua angka acuan di bawah dan di catatan riset R03 berlaku untuk v1 ini.

**Token.** 84 kata + `.` + `?` + `<s>` + `</s>` = **88 token**. Urutan vocab: `<s>`, `</s>`, `.`, `?`, lalu kata menurut urutan kelas di tabel leksikon (NAMA termasuk `rina` dan `joko`; "ikan" hanya sekali). Sembilan token tidak pernah muncul di korpus T1–T6 (`?`, dan, sangat, tidak, lalu, karena, siapa, apa, mana); token itu disiapkan untuk bentuk tanya–jawab M22 dan seterusnya.

**Leksikon.**
| Kelas | Isi |
|---|---|
| NAMA | budi, sari, made, ucok, dewi, agus |
| HEWAN | kucing, anjing, ayam, burung, ikan, kambing |
| BENDA | buku, bola, kursi, meja, pintu, kunci, sepeda, payung |
| MAKANAN | nasi, roti, pisang, sate, ikan |
| TEMPAT | pasar, sekolah, dapur, taman, rumah, sawah |
| SIFAT | besar, kecil, merah, hitam, putih, tua, baru |
| ANGKA | nol … sembilan |
| Kata kerja transitif | makan, membaca, membeli, mengejar, membuka, melihat |
| Kata kerja intransitif | tidur, lari, duduk, pergi |
| Suara hewan | mengeong (kucing), menggonggong (anjing), berkokok (ayam), berkicau (burung), mengembik (kambing) |
| Kata fungsi | yang, itu, di, ke, dan, sangat, tidak, dia, lalu, karena, adalah, berwarna, tinggal, hewan, tambah, sama, dengan, siapa, apa, mana |

"ikan" sengaja ada di dua kelas (hewan dan makanan) sebagai kata bermakna ganda.

**Batasan makna** (membuat distribusi tidak seragam dan bisa dipelajari): `makan` hanya dengan objek MAKANAN; `membaca` hanya `buku`; `membuka` hanya `pintu`; `mengejar` dengan subjek HEWAN atau NAMA dan objek HEWAN atau `bola`; suara hewan hanya untuk hewannya.

**Templat** (bobot awal; dibekukan setelah Fase 0B):
| Id | Bobot | Bentuk | Yang diuji |
|---|---|---|---|
| T1 | 0,28 | FN kerja-transitif FN [di TEMPAT] . | urutan kata, batasan makna |
| T2 | 0,17 | FN kerja-intransitif [di TEMPAT \| ke TEMPAT] . | pilihan preposisi |
| T3 | 0,15 | HEWAN yang kerja-transitif FN itu suara-hewan . | **ketergantungan jarak jauh**: kata terakhir ditentukan kata pertama |
| T4 | 0,15 | NAMA membeli BENDA . dia kerja-yang-cocok BENDA itu . | **menyalin dari konteks**: benda kedua = benda pertama |
| T5 | 0,15 | fakta dunia: "hewan NAMA adalah HEWAN ." · "HEWAN NAMA berwarna SIFAT-warna ." · "NAMA tinggal di TEMPAT ." | **pengetahuan**: jawaban hanya ada di tabel dunia |
| T6 | 0,10 | ANGKA tambah ANGKA sama dengan ANGKA . (jumlah ≤ 9) | **aturan vs hafalan** |

FN (frasa nomina) = kata benda, dengan peluang 0,3 diikuti satu SIFAT, dan peluang 0,2 diikuti `itu`.

**Parameter v1** (dari R03 §3B):

| Bagian | Aturan |
|---|---|
| NAMA untuk T1, T2, T4 | 8 nama (6 nama dunia + `rina`, `joko`); nama tidak diberi sifat atau "itu" |
| FN benda/hewan/makanan | kata benda, lalu SIFAT dengan peluang 0,3 (seragam atas 7), lalu "itu" dengan peluang 0,2; keduanya independen, jadi FN ∈ {N, N S, N itu, N S itu} = 0,56 / 0,24 / 0,14 / 0,06 |
| Pilihan dari gabungan kelas | seragam atas daftar gabungan (multiset); "ikan" di HEWAN + MAKANAN mendapat bobot dua kali |
| T1 | kata kerja seragam atas 6; subjek NAMA untuk makan/membaca/membeli/membuka/melihat, NAMA ∪ HEWAN (14 entri, HEWAN ber-FN) untuk mengejar; objek: makan → MAKANAN, membaca → buku, membuka → pintu, mengejar → HEWAN + bola, membeli → BENDA + MAKANAN, melihat → HEWAN + BENDA + MAKANAN (19 entri); "di TEMPAT" dengan peluang 0,3 |
| T2 | subjek NAMA ∪ HEWAN (14 entri); kata kerja seragam atas 4; pergi → "ke TEMPAT" (1,0); tidur, duduk → "di TEMPAT" 0,6 / tanpa 0,4; lari → di 0,3 / ke 0,3 / tanpa 0,4 |
| T3 | hanya HEWAN bersuara (kucing, anjing, ayam, burung, kambing; "ikan" tidak punya suara); kata kerja seragam atas {makan, mengejar, melihat}; objek ber-FN **tanpa** "itu" opsional, karena templat sudah memuat "itu" (mencegah "itu itu") |
| T4 | NAMA (8) dan BENDA (8) seragam; kerja-yang-cocok: buku → {membaca, melihat}, pintu → {membuka, melihat}, bola → {mengejar, melihat}, lainnya → {melihat}; benda tanpa sifat |
| T5 | tiga bentuk seragam (1/3 masing-masing); NAMA seragam atas 6 nama dunia |
| T6 | pasangan (a, b) seragam atas 55 pasangan dengan a + b ≤ 9 |
| RNG | mulberry32 (replika `vai_rng.py` AI Image, sama dengan `IMG.rng`); **setiap pilihan memakai tepat satu `rng.uniform()`**: seragam = `opts[floor(u·n)]`, berbobot = kumulatif, Bernoulli = `u < p` |
| Urutan pengambilan | templat → T1: kata kerja → subjek → objek → lokasi; T2: subjek → kata kerja → preposisi → tempat; T3: hewan → kata kerja → objek; T4: nama → benda → kerja; T5: bentuk → nama; T6: pasangan |

**Dunia.** Tabel tetap yang dibangkitkan dari `WORLD_SEED = 1948`: untuk tiap nama dunia berurutan, hewan = `HEWAN[rng.int(0,5)]`, warna = `WARNA[rng.int(0,2)]` dengan `WARNA = [merah, hitam, putih]` (SIFAT-warna di T5), tempat = `TEMPAT[rng.int(0,5)]`; `rng.int(a,b) = a + floor(u·(b−a+1))`. Dua nama tambahan (`rina`, `joko`) muncul di templat T1, T2, dan T4 tetapi **tidak punya baris di tabel dunia**: dipakai untuk lab halusinasi (pertanyaan yang jawabannya tidak ada).

| nama | hewan | warna | tempat |
|---|---|---|---|
| budi | anjing | putih | sawah |
| sari | kambing | merah | sawah |
| made | anjing | merah | sekolah |
| ucok | ayam | hitam | dapur |
| dewi | kucing | merah | dapur |
| agus | ayam | hitam | sawah |

Tidak ada nama yang memelihara burung atau ikan.

**Format percakapan v1** (untuk M22 dan seterusnya; diadopsi orchestrator 24 Des 2026 dari R22 §7.3, normatif):
- Token baru di akhir vocab: `<|user|>` = 88, `<|asisten|>` = 89, `<|akhir|>` = 90 → vocab 91.
- Render per pasang: `<|user|>` + kata pertanyaan + `<|asisten|>` + kata jawaban + `<|akhir|>`; satu percakapan berisi 1 atau 2 pasang, tanpa `<s>`/`</s>` di dalamnya. Mask loss = 1 pada kata jawaban dan `<|akhir|>`, 0 pada `<|user|>`, pertanyaan, dan `<|asisten|>`.
- `qa(n, seed)`: `r = mulberry32(seed)`; tiap percakapan `k = 2 if u < 0,3 else 1` (satu `uniform`), lalu k kali tanya–jawab. Aturan RNG sama dengan §4 (satu `uniform` per pilihan). Jenis berbobot A 0,20 · B 0,15 · C 0,15 · D 0,15 · E 0,15 · F 0,20:
  - A (salin konteks, T4): n ~ NAMA(8), b ~ BENDA(8): "n membeli b . siapa yang membeli b ?" → "n ."
  - B (dunia, hewan): n ~ NAMA dunia(6): "hewan n apa ?" → "hewan n adalah HEWAN[n] ."
  - C (dunia, tempat): "n tinggal di mana ?" → "n tinggal di TEMPAT[n] ."
  - D (dunia, warna): "HEWAN[n] n berwarna apa ?" → "HEWAN[n] n berwarna WARNA[n] ."
  - E (aturan, T6): (a, b) ~ 55 pasangan: "A tambah B sama dengan apa ?" → "A tambah B sama dengan A+B ."
  - F (salin objek, T1): v ~ [makan, membaca, membeli, membuka, melihat], n ~ NAMA(8), o ~ OBJ[v] (multiset): "n v o . n v apa ?" → "n v o ."
- `rina` dan `joko` hanya muncul di A dan F (jawaban ada di konteks); pertanyaan dunia tentang mereka sengaja tidak dibuat, karena dipakai M30 untuk menguji halusinasi.
- Vektor uji: `qa(5, 22)[2]` → ids `[88, 4, 55, 19, 2, 85, 68, 55, 19, 3, 89, 4, 2, 90]`, porsi dilatih 3/13; `qa(5, 22)[0]` → ids `[88, 81, 5, 86, 3, 89, 81, 5, 78, 17, 2, 90]`; `qa(1000, 7)` → 17.319 target, 7.148 dilatih (41,27%). Kembar Python: `project/llm_mini/chat_template.py`.

**Distribusi eksak.** Bahasa v1 terbatas: tepat 120.377 kalimat berbeda. Dua cara setara:
- **Python (acuan, offline ±1 detik):** satu program generatif dipakai bersama oleh sampler dan enumerator. Enumerator menelusuri semua barisan pilihan secara depth-first dan menjumlahkan peluang kalimat identik (derivasi ganda karena "ikan"). Massa prefiks `pref[prefix]` = jumlah peluang kalimat yang diawali prefix; `nextDist(prefix)[w] = pref[prefix+w] / pref[prefix]`.
- **Browser:** algoritme forward atas keadaan aktif (templat, posisi slot, variabel terikat), diperbarui token demi token; kumpulan keadaan selalu kecil karena variabel terikat ditentukan token yang sudah terbaca. Daftar 120.377 kalimat tidak dikirim ke browser.

`entropyRate()` mengembalikan **nilai eksak praterhitung** \(-\sum_s p\ln p / \sum_s p(|s|+1)\) beserta versinya. Estimasi Monte Carlo 20.000 kalimat (meleset +0,014% sampai +0,51% tergantung seed) hanya ditampilkan sebagai ilustrasi konvergensi.

**Angka acuan v1** (`[dijalankan]` di R03, dipakai uji paritas):

| Besaran | Nilai |
|---|---|
| kalimat berbeda | 120.377 (massa templat persis 0,28 / 0,17 / 0,15 / 0,15 / 0,15 / 0,10) |
| panjang kalimat | 3–10 kata (+ `</s>`) |
| entropy per kalimat | 7,629720 nat = 11,007359 bit |
| entropy rate | 1,071977 nat/token = 1,546536 bit/token |
| lantai perplexity | 2,921149 |
| `corpus(20000, seed 1)` | 142.615 token terprediksi; 4.673 kalimat unik menutup 85,8% massa bahasa |

**Implementasi acuan.** `.work/scratch/riset-M03/bm/bahasa_mini_ref.py` (sampler mulberry32 dan enumerator eksak dalam satu program generatif) dan `analyze.py` (semua angka R03, ±18 detik). Di Fase 0B salinannya menjadi `project/llm_mini/bahasa_mini.py`; vektor paritas JS ↔ Python ada di R03 §7.5 dan sidecar `research/data/R03-probabilitas-ngram.json`.

**Kembar.** Implementasi JavaScript (`TXT.mini`) dan Python (`project/llm_mini/bahasa_mini.py`) memakai RNG yang sama dan urutan pengambilan yang sama; korpus dengan seed sama harus identik per token.

**Format aliran untuk training** (R13): kalimat disambung sebagai `… </s> … </s>` **tanpa** `<s>` di dalam aliran. Bila `<s>` ikut dalam aliran, token itu selalu tertebak sesudah `</s>` dan loss rata-rata turun di bawah lantai perplexity secara semu.

**Versi.** Perubahan leksikon, templat, atau bobot menaikkan nomor versi. Angka di halaman selalu menyebut versinya.

## 5. Registri aset

Aset adalah data nyata yang dimuat lab sebagai skrip klasik: `assets/models/<id>.js` mengisi `VAI.weights['<id>']` atau `VAI.assets['<id>']`, disertai `assets/models/<id>.NOTICE.md` (sumber, lisensi, tanggal, cara dibuat, perubahan). Aset berlisensi share-alike disimpan di `assets/models/sa/` dengan berkas lisensinya sendiri.

**Aturan produksi**
- Setiap aset punya **satu modul pemilik** = modul bernomor terkecil yang memakainya (`_swarm/OWNERSHIP.md`). Riset modul pemilik menulis resepnya; builder modul pemilik membuatnya.
- **Pengecualian "pra-gelombang"**: aset yang dipakai modul-modul berdekatan (bisa dibangun bersamaan di dua jalur) dibuat orchestrator sebelum build gelombang itu dimulai, dari resep di riset.
- Builder modul pemakai yang tidak menemukan aset mengembalikan status `aset-belum-ada`; ia tidak membuat aset milik modul lain.
- Anggaran ukuran: ≤ 1,5 MB per aset, ≤ 4 MB per halaman modul (total skrip aset yang dimuat).
- Sumber tanpa lisensi yang jelas tidak dipakai. Lisensi dicek di repositori resmi, bukan di mirror.

| Aset | Isi | Dibuat oleh | Dipakai |
|---|---|---|---|
| `stories260k` | bobot model 260 ribu parameter (publik, lisensi permisif; pramuka S4 §3a) + tokenizer 512 token | **Fase 0B** | M01, M04, M12, M13, M17, M23, M26, M38, M41, M42 |
| `konfig-model` | `config.json` dan metadata bobot resmi 16 model untuk lab (+5 tambahan opsional di sidecar R20) + tanggal unduh | **pra-gelombang 3** (resep: R20, dibantu R12) | M17, M18, M19, M20, M34 |
| `nanowhale-artefak` | artefak inferensi CPU `HuggingFaceTB/nanowhale-100m` (Apache-2.0): routing per token dan K (= V) contoh. Miniatur ini **bukan MLA laten**: MoE gaya DeepSeek-V4 (sqrtsoftplus, noaux_tc, 1 shared expert, 4 expert top-2) dengan attention 1 KV head (K = V, 96 dimensi) dan proyeksi Q/O low-rank. Dibuat dengan forward tulis-ulang R19 (loss 2,95); kelas native transformers 5.27.1 gagal mereproduksinya dan `trust_remote_code` tidak dipakai | **pra-gelombang 3** (resep: R19, dipakai juga R17) | M17, M19 |
| `korpus-mini-id` | ±300 paragraf pendek Indonesia yang sengaja **fiktif** (dunia "Kota Arunika", rata-rata 24,6 kata), sehingga bebas fakta keliru dan isinya pasti tidak ada di bobot LLM, + embedding int8 berskala (granite-311m Matryoshka; granite-97m sebagai pembanding) + pertanyaan uji | **pra-gelombang 5** (resep: R28) | M28, M29 |
| `gpt2-attn` | peta attention GPT-2 small, 12–20 kalimat, 8-bit | builder M10 | M10, M17 |
| `checkpoint-training` | metrik per checkpoint training publik | builder M16 | M16, M41 |
| `leaderboard-snapshot` | snapshot papan publik bertanggal, **hanya dari sumber berlisensi terbuka**: dataset Arena `lmarena-ai/leaderboard-dataset` (CC BY 4.0) dan ECI Epoch AI (CC BY 4.0), ditambah harga daftar dari halaman harga resmi vendor. Angka Artificial Analysis dan ARC Prize tidak boleh dibundel (ToS-nya melarang reproduksi; cukup dikutip di prosa dengan tautan), begitu juga papan tanpa lisensi yang dinyatakan (R40/R44/R45; aturan ini juga berlaku untuk tabel M44) | builder M40 | M40, M45 |
| aset lain (satu pemakai) | lihat `OWNERSHIP.md` | builder modul pemakainya | — |

Aset yang berupa **tabel bersumber** (`tabel-*`, `*-snapshot`, `*-data`) berasal langsung dari sidecar riset `research/data/RNN-*.json`; builder hanya mengemasnya. Setiap baris membawa URL dan tanggal.

## 6. Yang sengaja tidak dibangun

- Tidak ada notebook. Kode pendamping berupa skrip di `modules/<folder>/code/` dan paket `project/llm_mini`.
- Tidak ada training oleh agent (lihat `CURRICULUM.md` §5).
- Tidak ada runtime model besar di browser (ONNX/WebGPU): halaman harus jalan dari `file://` tanpa unduhan. Model di atas beberapa MB hanya hadir sebagai artefak praterhitung.
- Tidak ada ketergantungan CDN.
