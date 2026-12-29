# R10 — Self-Attention & Multi-Head Attention
> Riset swarm • Tanggal: 2026-12-24 • Modul: modules/m10-self-attention/ • Status: final

## 0. Ringkasan untuk builder

Semua angka di bawah dihitung atau diintrospeksi di mesin pembuat pada 24 Des 2026 (torch 2.16.0+cpu, transformers 5.27.1, bertviz 1.4.1, GPT-2 small `openai-community/gpt2` revisi `607a30d783dfa663caf39e06633721c8d4cfcd7e`), kecuali yang diberi sumber lain. Skrip ada di `.work/scratch/riset-M10/`.

1. **Inti modul dalam satu baris:** \(\mathrm{Attention}(Q,K,V)=\mathrm{softmax}(QK^\top/\sqrt{d_k})\,V\). Setiap keluaran adalah **rata-rata berbobot value**; bobotnya ditentukan kecocokan query–key. Pembaca harus bisa menghitung contoh 3 token, \(d=4\) di §2.2 dengan tangan (angkanya bulat: skor \([1,0,2]\), bobot \([0{,}3072;\ 0{,}1863;\ 0{,}5065]\)).
2. **Aha moment 1 (shape):** `(B, T, d)` → proyeksi → `(B, h, T, d_head)` → skor `(B, h, T, T)` → campur → gabung → `(B, T, d)`. Matriks `T × T` adalah satu-satunya tempat token "berbicara" satu sama lain. Gambar G2 wajib memuat semua shape ini.
3. **Aha moment 2 (√d_k):** bila komponen q dan k bebas dengan mean 0 dan varians 1, \(\mathrm{Var}(q\cdot k)=d_k\) (dicek: 4,00 / 64,49 / 1.023,46 untuk \(d_k\) = 4 / 64 / 1.024). Simulasi lab (16 key, 200 percobaan, RNG kursus seed 2017): pada \(d_k=1.024\) **tanpa** pembagi, simpangan baku skor 32,2, entropy softmax 0,125 nat (maksimum ln 16 = 2,773), 69% baris jenuh (bobot maks > 0,99); **dengan** pembagi entropy 2,366 nat dan 0% jenuh.
4. **Aha moment 3 (causal):** pada GPT-2, baris attention untuk " it" di "The animal didn't cross the street because it was too **tired**." identik dengan versi "... too **wide**." (head 4.3 memberi 0,922 ke " animal" di keduanya), karena kata sesudah " it" belum terlihat. Contoh "it → animal/street" yang terkenal berasal dari encoder dua arah; di decoder kausal ia tidak bisa diselesaikan pada posisi " it".
5. **Konvensi mask bertolak belakang** dan ini jebakan nomor satu: di `F.scaled_dot_product_attention` mask boolean `True` = **boleh dilihat**; di `nn.MultiheadAttention` `True` = **dilarang**. Docstring torch 2.16.0 menulisnya eksplisit. `NN.F.attention` di library kursus memakai konvensi SDPA (truthy = boleh).
6. **Jebakan senyap `nn.MultiheadAttention(is_causal=True)` tanpa `attn_mask`:** pada mode `eval()` + `no_grad` (jalur cepat) argumen itu **diabaikan diam-diam**: keluaran sama persis dengan tanpa mask (selisih 0,0 terhadap versi tanpa mask, 0,68 terhadap versi kausal). Pada mode training ia melempar `RuntimeError: Need attn_mask if specifying the is_causal hint`. Selalu berikan `attn_mask` sungguhan.
7. **Baris ter-mask penuh:** `softmax` manual pada baris berisi \(-\infty\) semua → NaN. `F.scaled_dot_product_attention` di torch 2.16.0 CPU (backend MATH maupun FLASH) mengembalikan **0** untuk baris itu dan gradiennya 0. `nn.MultiheadAttention` dengan `key_padding_mask` penuh `True` → NaN di jalur cepat (eval + no_grad) **dan** di mode training dengan `need_weights=True` (default); hanya mode training dengan `need_weights=False` (jalur SDPA) yang memberi 0 (dikoreksi verifikasi 24 Des 2026).
8. **Parameter multi-head = \(4d^2+4d\), tidak bergantung pada h** (dicek: `nn.MultiheadAttention(16, h)` = 1.088 untuk h = 1, 4, 16; GPT-2 small 2.362.368 per blok). Yang **bergantung** pada h adalah memori matriks attention: \(h\cdot T^2\) elemen.
9. **Head GPT-2 sungguhan (inferensi CPU di mesin ini) cocok dengan literatur:** 4.11 = previous-token head (rata-rata bobot ke token sebelumnya 0,983, peringkat 1 dari 144); 5.5 dan 6.9 = induction head (skor induksi 0,917 dan 0,887, peringkat 1 dan 2); 3.0 = duplicate-token head (0,637). Daftar Wang dkk. (2022) dan McDougall dkk. (2023) ada di §5.4.
10. **Pelajaran membaca peta paling kuat:** pada prompt IOI "When Mary and John went to the store, John gave a drink to", head 9.9 melihat " Mary" dengan bobot 0,665 dan menyumbang **+2,13** ke selisih logit Mary − John, sedangkan head 10.7 melihat " Mary" lebih kuat (0,825) tetapi menyumbang **−2,25**. Bobot attention memberi tahu *ke mana* head melihat (sirkuit QK), bukan *apa* yang ditulisnya (sirkuit OV).
11. **transformers 5.27.1:** model dimuat default `sdpa`; `output_attentions=True` saat forward mengembalikan tuple kosong `()` **tanpa peringatan yang jelas**: pada verbositas default hanya muncul satu baris log menyesatkan `The following generation flags are not valid and may be ignored: ['output_attentions']`, yang tidak menyebut sdpa (dikoreksi verifikasi). Tiga jalan keluar yang terbukti: `from_pretrained(..., attn_implementation="eager")`, `model.set_attn_implementation("eager")`, atau `from_pretrained(..., output_attentions=True)` (otomatis menjadi eager). BertViz yang diberi tuple kosong gagal dengan pesan menyesatkan `RuntimeError: stack expects a non-empty TensorList`.
12. **Aset `gpt2-attn`:** 16 kalimat terkurasi (§7.2), `<|endoftext|>` di depan sebagai BOS, segitiga bawah 12 layer × 12 head, uint8 dengan skala 1/255 → 278.208 byte mentah, ±371 KB base64; galat dekuantisasi maksimum 0,00196 (= 1/510). Jauh di bawah anggaran 1,5 MB.
13. **`lab-attention-belajar` punya kejutan yang layak dipertahankan:** konfigurasi A ("ambil label dari kunci yang cocok", 1 head, 492 parameter) konvergen dalam ±50 langkah dan bobot ke posisi yang cocok rata-rata 0,937. Konfigurasi B ("sebut posisi yang cocok") mencapai akurasi 100% tetapi bobot ke posisi yang cocok hanya 0,0025: model melihat semua token *kecuali* yang cocok lalu membaca "posisi yang hilang". Gradien manual numpy identik dengan autograd PyTorch (selisih ≤ 4·10⁻¹⁷).
14. **`lab-multihead-subruang`:** bobot rancangan tangan \(d=10\) (4 token + 6 posisi), \(h=2\), \(d_\text{head}=5\), 400 parameter = \(4d^2\); head 1 = token sebelumnya (bobot ≥ 0,996), head 2 = salinan paling awal dari token yang sama. Disalin ke `nn.MultiheadAttention` hasilnya identik (selisih ≤ 1,2·10⁻⁷).
15. **Biaya kuadratik:** memori satu matriks attention fp16 per head per sekuens = 2 MiB (T = 1.024), 128 MiB (8.192), 32 GiB (131.072), 2 TiB (1.048.576). FLOPs satu layer ≈ \(8Td^2\) (proyeksi) + \(4T^2d\) (skor + campur); keduanya sama besar pada \(T=2d\) (GPT-2: T = 1.536).
16. **"Transformer hampir seluruhnya attention" keliru:** GPT-2 small: attention 33,33% parameter blok, FFN 66,63%. Qwen3-8B: FFN 78,3% per layer. Model 260K: attention 12.288 dari 45.440 parameter per layer (27,0%).
17. **BertViz butuh internet:** HTML-nya memuat require.js, jQuery, dan d3 dari cdnjs. Halaman kursus (offline, `file://`) tidak bisa menyematkannya; lab membangun tampilan gaya BertViz sendiri dari aset `gpt2-attn`.
18. **Jebakan terbesar untuk pembaca:** (a) membaca bobot attention sebagai "kepentingan"; (b) lupa mask atau memakai konvensi mask terbalik; (c) mengira multi-head = salinan; (d) mengira attention tahu urutan.

## 1. Urutan pengajaran yang direkomendasikan

Urutan mengikuti outline spesifikasi; semua anchor wajib ada. Waktu total ±195 menit.

| No | Anchor | Isi | Lab | Gambar | Menit |
|---|---|---|---|---|---|
| 1 | `s-dari-rnn` | Rekap M09 (attention di atas RNN, query = state decoder). Langkah konseptual: setiap posisi menjadi query terhadap semua posisi di barisan yang sama. Apa yang hilang (rekurensi, urutan) dan apa yang didapat (paralel, jalur O(1)). Cikal bakal: intra-attention Cheng dkk. 2016, Lin dkk. 2017. | — | G1 | 12 |
| 2 | `s-qkv` | Q, K, V sebagai tiga proyeksi linear dari vektor yang sama. Skor → softmax → rata-rata berbobot. Contoh angka 3 token, \(d=4\) (Bahasa Mini "budi makan nasi"). | `lab-qkv-kalkulator` | G1, G2 | 25 |
| 3 | `s-skala` | Penurunan \(\mathrm{Var}(q\cdot k)=d_k\); saturasi softmax; Jacobian softmax; gradien hilang. | `lab-akar-d` | — | 18 |
| 4 | `s-mask` | Causal mask (segitiga bawah), padding mask, \(-\infty\) sebelum softmax, baris ter-mask penuh, mask dipakai saat training. Contoh " it" GPT-2. | `lab-causal-mask` | G3 | 20 |
| 5 | `s-multihead` | Bagi \(d\) menjadi h head, hitung paralel, gabung, \(W_O\). Hitungan \(4d^2\). Tabel 3 Vaswani (jumlah head). Head yang bisa dipangkas (Voita, Michel). | `lab-multihead-subruang` | G4 | 22 |
| 6 | `s-cross` | Self vs cross-attention; encoder (dua arah), decoder (kausal), encoder–decoder. Matriks cross-attention tidak persegi. | — | G6 | 10 |
| 7 | `s-sifat` | Ekuivarian permutasi (bukti + angka), kompleksitas waktu dan memori, panjang jalur, Tabel 1 Vaswani. | `lab-kompleksitas` | G7 | 18 |
| 8 | `s-sirkuit` | Residual stream sebagai ruang baca–tulis; \(W_{QK}\) dan \(W_{OV}\); contoh head 9.9 vs 10.7. | `lab-attention-arcs-3d` (galeri head) | G5 | 20 |
| 9 | `s-implementasi` | Loop → matriks → `F.scaled_dot_product_attention` → `nn.MultiheadAttention`; konvensi mask; `CausalSelfAttention` untuk `llm_mini`. | `lab-attention-belajar` | G2 | 25 |
| 10 | `s-membaca-peta` | Aturan membaca peta attention; Jain & Wallace vs Wiegreffe & Pinter; norma value; head 4.3; konfigurasi B lab belajar. | `lab-attention-arcs-3d` (mode bebas) | — | 25 |

**Penyesuaian yang disarankan (dengan alasan):**
- `lab-attention-arcs-3d` dipecah dua tempat: galeri head berpola terkenal di `s-sirkuit` (pembaca sudah tahu QK/OV, jadi bisa diajak membandingkan 9.9 dan 10.7), lalu mode bebas di `s-membaca-peta`. Pengenalan pertamanya cukup satu tangkapan di `s-qkv` ("ini peta attention model sungguhan").
- `lab-attention-belajar` ditaruh di `s-implementasi`, bukan di `s-qkv`: pembaca perlu kode SDPA dan gradien dulu. Konfigurasi B-nya dirujuk ulang di `s-membaca-peta` sebagai bukti bahwa "model benar ≠ peta attention menunjuk jawaban".
- Kotak "peta anatomi LLM": segmen aktif `seg-mixer` (usulan id segmen R00 §8).

## 2. Penjelasan konsep inti

### 2.1 Dari attention di atas RNN ke self-attention (`s-dari-rnn`)

**Intuisi.** Di M09, attention adalah jembatan: state decoder \(s_{t}\) bertanya ke semua anotasi encoder \(h_j\), lalu mengambil campuran berbobotnya. Langkah ke self-attention hanya satu: biarkan **setiap posisi di barisan yang sama** bertanya ke **semua posisi di barisan itu**. Tidak ada lagi state yang diteruskan langkah demi langkah; setiap token langsung "melihat" token lain.

**Apa yang hilang.** Rekurensi. RNN membawa urutan secara implisit (state ke-t lahir dari state ke-(t−1)). Self-attention murni memperlakukan input sebagai **himpunan**: tanpa informasi posisi ia tidak tahu urutan (§2.7; solusinya di M11).

**Apa yang didapat.** (1) Semua posisi dihitung paralel dalam satu perkalian matriks; RNN butuh T langkah berurutan. (2) Jalur antara dua posisi mana pun hanya satu langkah attention, bukan T langkah (Vaswani dkk. 2017, Tabel 1: panjang jalur maksimum O(1) vs O(n)). Gradien tidak perlu melewati rantai panjang yang memudar (M08).

**Sejarah singkat (bersumber).** Vaswani dkk. §2: "Self-attention, sometimes called intra-attention is an attention mechanism relating different positions of a single sequence in order to compute a representation of the sequence", dan sudah dipakai untuk reading comprehension, abstractive summarization, textual entailment, dan representasi kalimat sebelum 2017. Dua contoh yang diminta spesifikasi:
- Cheng, Dong & Lapata (arXiv 1601.06733, 25 Jan 2016; EMNLP 2016): LSTM-Network dengan attention di dalam satu barisan (detail di R09).
- Lin dkk. (arXiv 1703.03130, 9 Mar 2017; ICLR 2017): "A Structured Self-attentive Sentence Embedding": embedding kalimat berupa **matriks 2-D**, "with each row of the matrix attending on a different part of the sentence". Ini cikal bakal gagasan "beberapa pola attention sekaligus" yang menjadi multi-head.
- Yang baru di Transformer: attention menjadi **satu-satunya** mekanisme pencampur antar-posisi ("the first transduction model relying entirely on self-attention", §2).

**Miskonsepsi.** "Self-attention ditemukan oleh paper Transformer." Bantahan: intra-attention sudah ada sejak 2016; yang baru adalah membuang rekurensi dan konvolusi sepenuhnya (R09 membahas garis waktunya).

### 2.2 Query, key, value (`s-qkv`)

**Intuisi: pencarian lunak.** Bayangkan katalog perpustakaan. Setiap buku punya **label** (key) dan **isi** (value). Kamu datang dengan **pertanyaan** (query). Pencarian keras memilih satu buku yang labelnya paling cocok. Attention melakukan pencarian **lunak**: semua buku diambil, tetapi isinya dicampur dengan takaran sebanding kecocokan label dengan pertanyaan. Pada self-attention, setiap token berperan tiga kali sekaligus: sebagai penanya, sebagai label, dan sebagai isi.

**Definisi formal.** Input \(X\in\mathbb{R}^{T\times d}\) (T token, tiap baris satu vektor residual stream). Tiga proyeksi linear dengan bobot terlatih:
$$Q = XW_Q,\quad K = XW_K,\quad V = XW_V,\qquad W_Q,W_K\in\mathbb{R}^{d\times d_k},\ W_V\in\mathbb{R}^{d\times d_v}.$$
Skor kecocokan query i dengan key j adalah dot product \(s_{ij}=q_i\cdot k_j\). Dalam bentuk matriks:
$$S = \frac{QK^\top}{\sqrt{d_k}}\in\mathbb{R}^{T\times T},\qquad A=\mathrm{softmax}_{\text{baris}}(S),\qquad O = AV\in\mathbb{R}^{T\times d_v}.$$
\(A_{ij}=\dfrac{e^{S_{ij}}}{\sum_{j'}e^{S_{ij'}}}\) disebut **attention weight**; setiap baris \(A\) berjumlah 1 dan nonnegatif. Jadi \(o_i=\sum_j A_{ij}v_j\) adalah **kombinasi konveks** value: ia selalu berada di dalam "selubung" titik-titik value.

**Mengapa tiga matriks, bukan satu.** Bila \(Q=K=V=X\), skor \(x_i\cdot x_j\) simetris dan setiap token paling cocok dengan dirinya sendiri. Proyeksi terpisah memungkinkan relasi **tidak simetris** ("kata kerja mencari subjeknya" tidak sama dengan "subjek mencari kata kerjanya") dan memisahkan "apa yang dicari" dari "apa yang diberikan".

**Contoh angka (hitungan wajib: 3 token, \(d=4\)).** Tiga token Bahasa Mini "budi makan nasi". Agar bisa dihitung tangan, Q, K, V diberikan langsung (di lab bisa diedit; dalam model nyata mereka hasil \(XW\)):

| | Q | K | V |
|---|---|---|---|
| budi | [1, 0, 1, 0] | [1, 0, 0, 0] | [2, 0, 0, 1] |
| makan | [0, 1, 0, 1] | [0, 1, 0, 1] | [0, 2, 0, 1] |
| nasi | [1, 1, 0, 0] | [1, 0, 1, 0] | [0, 0, 2, 1] |

Langkah 1, skor \(QK^\top\): baris budi = [1·1+0+1·0+0, 0, 1·1+1·1] → **[1, 0, 2]**; makan → **[0, 2, 0]**; nasi → **[1, 1, 1]**.
Langkah 2, bagi \(\sqrt{d_k}=\sqrt4=2\): [0,5; 0; 1], [0; 1; 0], [0,5; 0,5; 0,5].
Langkah 3, softmax per baris. Baris budi: \(e^{0,5}=1{,}6487\), \(e^0=1\), \(e^1=2{,}7183\), jumlah 5,3670 → **[0,3072; 0,1863; 0,5065]**. Baris makan: [1; 2,7183; 1] / 4,7183 → **[0,2119; 0,5761; 0,2119]**. Baris nasi: seragam **[⅓; ⅓; ⅓]**.
Langkah 4, \(O=AV\): budi = 0,3072·[2,0,0,1] + 0,1863·[0,2,0,1] + 0,5065·[0,0,2,1] = **[0,6144; 0,3726; 1,0130; 1,0000]**; makan = **[0,4239; 1,1522; 0,4239; 1]**; nasi = **[0,6667; 0,6667; 0,6667; 1]**.
Kolom terakhir V sengaja diisi 1 untuk semua token: keluarannya selalu 1, bukti bahwa bobot berjumlah 1.

**Dengan causal mask** (budi hanya melihat dirinya, makan melihat budi dan makan): skor ter-mask = [[0,5; −∞; −∞], [0; 1; −∞], [0,5; 0,5; 0,5]] → bobot **[1; 0; 0]**, **[0,2689; 0,7311; 0]**, **[⅓; ⅓; ⅓]** → keluaran budi = **[2; 0; 0; 1]** (= value-nya sendiri), makan = **[0,5379; 1,4621; 0; 1]**, nasi tidak berubah (token terakhir memang melihat semua). Semua angka ini `[dijalankan]` dan identik dengan `F.scaled_dot_product_attention(..., is_causal=True)` (selisih 1,1·10⁻¹⁶).

**Miskonsepsi.** "Query, key, value adalah tiga jenis token." Bukan: ketiganya tiga **proyeksi** dari vektor yang sama.

### 2.3 Pembagi \(\sqrt{d_k}\) (`s-skala`)

**Intuisi.** Dot product menjumlahkan \(d_k\) suku. Makin banyak suku, makin lebar sebaran jumlahnya. Skor yang lebar membuat softmax "berteriak": satu bobot mendekati 1, sisanya mendekati 0. Pada keadaan itu sinyal gradien hampir mati.

**Penurunan (hitungan wajib).** Misalkan komponen \(q_i\) dan \(k_i\) (i = 1…\(d_k\)) saling bebas, mean 0, varians 1 (asumsi Vaswani dkk., catatan kaki 4). Untuk satu suku \(q_ik_i\):
$$\mathbb{E}[q_ik_i]=\mathbb{E}[q_i]\,\mathbb{E}[k_i]=0,\qquad \mathrm{Var}(q_ik_i)=\mathbb{E}[q_i^2k_i^2]-0=\mathbb{E}[q_i^2]\,\mathbb{E}[k_i^2]=1\cdot1=1.$$
Suku-suku untuk i berbeda saling bebas, sehingga variansnya dijumlahkan:
$$\mathrm{Var}(q\cdot k)=\sum_{i=1}^{d_k}\mathrm{Var}(q_ik_i)=d_k,\qquad \mathrm{Var}\!\left(\frac{q\cdot k}{\sqrt{d_k}}\right)=\frac{d_k}{d_k}=1.$$
Cek numerik (20.000 pasangan Gaussian) `[dijalankan]`: Var(q·k) = 4,00 / 64,49 / 1.023,46 untuk \(d_k\) = 4 / 64 / 1.024; setelah dibagi: 1,0010 / 1,0077 / 0,9995.

**Akibat pada softmax dan gradien.** Jacobian softmax: \(\dfrac{\partial p_i}{\partial s_j}=p_i(\delta_{ij}-p_j)\), atau \(J=\mathrm{diag}(p)-pp^\top\). Bila \(p\) mendekati one-hot (\(p_k\approx1\)), setiap entri \(J\) mendekati 0: \(p_k(1-p_k)\approx0\) dan \(p_ip_j\approx0\) untuk yang lain. Gradien dari loss ke skor (dan ke \(W_Q, W_K\)) praktis hilang. Catatan jujur: \(\|J\|_F\) juga kecil untuk softmax yang sangat rata (p seragam di 16 posisi → 0,2421), karena gradien terbesar ada di keadaan "setengah yakin". Masalah yang dicegah pembagi adalah **saturasi**, bukan kerataan.

**Angka untuk lab** (`[dijalankan]`, RNG kursus `Rng(2017)` di-reset per \(d_k\), 200 percobaan × 16 key, q dan k ~ N(0, 1)):

| \(d_k\) | sd skor mentah | H tanpa pembagi (nat) | p_maks tanpa | ‖J‖_F tanpa | % jenuh tanpa | H dengan pembagi | p_maks dengan | ‖J‖_F dengan | % jenuh dengan |
|---|---|---|---|---|---|---|---|---|---|
| 4 | 2,037 | 1,7413 | 0,438 | 0,3208 | 0,5 | 2,3732 | 0,239 | 0,2980 | 0 |
| 16 | 3,914 | 0,9362 | 0,670 | 0,2930 | 4 | 2,3891 | 0,233 | 0,3017 | 0 |
| 64 | 8,106 | 0,3898 | 0,855 | 0,1630 | 31 | 2,3370 | 0,255 | 0,3068 | 0 |
| 256 | 15,830 | 0,2230 | 0,907 | 0,1178 | 58,5 | 2,3656 | 0,244 | 0,3039 | 0 |
| 1.024 | 32,223 | 0,1250 | 0,949 | 0,0714 | 69 | 2,3656 | 0,236 | 0,3063 | 0 |

"% jenuh" = persen percobaan dengan bobot maksimum > 0,99. Entropy maksimum = ln 16 = 2,7726 nat. Tabel lengkap 9 nilai \(d_k\) di sidecar (`akar_d`).

**Konteks tambahan (bersumber).** Vaswani dkk. §3.2.1: "additive attention outperforms dot product attention without scaling for larger values of \(d_k\)" (mengutip Britz dkk. 2017, arXiv 1703.03906) dan "We suspect that for large values of \(d_k\), the dot products grow large in magnitude, pushing the softmax function into regions where it has extremely small gradients". Kata "suspect" penting: paper menyajikannya sebagai dugaan beralasan, bukan teorema. Asumsi varians 1 juga hanya kira-kira benar saat inisialisasi; selama training norma q dan k bisa tumbuh. Karena itu model 2025–2026 menambah pengendali lain: QK-norm (Gemma 3, Qwen3) dan QK-clip di MuonClip (Kimi K2) (fakta R02/R05; rinciannya bukan milik modul ini).

**Hubungan dengan temperature.** \(\mathrm{softmax}(s/\tau)\): \(\sqrt{d_k}\) berperan sebagai temperature tetap. Di M09, lebar kernel σ memainkan peran yang sama; di M26 temperature muncul lagi pada sampling.

**Miskonsepsi.** "Pembagi \(\sqrt{d_k}\) adalah normalisasi agar bobot berjumlah 1." Bukan; yang membuat bobot berjumlah 1 adalah softmax. Pembagi mengatur **ketajaman**.

### 2.4 Causal mask dan padding mask (`s-mask`)

**Causal mask.** Language model memprediksi token t+1 dari token ≤ t. Saat training, semua posisi diprediksi sekaligus dari satu barisan (teacher forcing paralel, M13). Agar posisi i tidak menyontek token sesudahnya, skor \(S_{ij}\) untuk \(j>i\) diganti \(-\infty\) **sebelum** softmax:
$$\tilde S_{ij}=\begin{cases}S_{ij} & j\le i\\ -\infty & j>i\end{cases},\qquad A=\mathrm{softmax}(\tilde S).$$
Karena \(e^{-\infty}=0\), bobot ke masa depan tepat 0 dan sisa bobot otomatis dinormalisasi ulang. Bentuk mask: segitiga bawah (`torch.tril(torch.ones(T, T))`), diagonal ikut (token boleh melihat dirinya). Vaswani §3.2.3: "We implement this inside of scaled dot-product attention by masking out (setting to \(-\infty\)) all values in the input of the softmax which correspond to illegal connections."

**Mengapa sebelum softmax, bukan sesudah.** Bila bobot dinolkan sesudah softmax, baris tidak lagi berjumlah 1 dan token masa depan sudah ikut memengaruhi penyebut. Mengalikan bobot dengan mask lalu menormalkan ulang memang setara secara matematis, tetapi \(-\infty\) sebelum softmax lebih murah dan stabil.

**Bukti kausalitas pada model nyata** `[dijalankan]`. GPT-2 small, head 4.3, posisi " it":

| kalimat | bobot " it" → " animal" |
|---|---|
| "The animal didn't cross the street because it was too tired." | 0,922 |
| "The animal didn't cross the street because it was too wide." | 0,922 (identik) |

Baris " it" tidak bisa bergantung pada "tired"/"wide" yang datang sesudahnya. (Catatan untuk prosa: head 4.3 juga menunjuk " keys" dari " are" (0,800) dan " weather" dari " is" (0,955); itu pola menarik tetapi **bukan** bukti "head koreferensi". Lihat §2.10.)

**Padding mask.** Dalam batch, kalimat pendek diisi token padding sampai panjang sama. Key padding harus di-mask agar tidak ikut dirata-rata: \(\tilde S_{ij}=-\infty\) bila token j padding. Padding mask berbentuk `(B, S)` dan disiarkan ke semua query. Causal + padding digabung dengan OR pada posisi terlarang.

**Baris ter-mask penuh.** Bila semua key sebuah query terlarang (mis. query di posisi padding pada model dengan mask kiri-kanan tertentu), baris berisi \(-\infty\) semua; softmax naif menghasilkan \(0/0=\) NaN, dan NaN menular ke seluruh batch lewat backprop. Perilaku terverifikasi di §4.1. Solusi praktis: pastikan setiap baris punya minimal satu posisi sah (diagonal pada causal mask selalu sah), atau pakai SDPA yang mengembalikan 0.

**"Causal mask hanya dipakai saat inferensi" (miskonsepsi wajib).** Kebalikannya: mask paling penting saat **training**, ketika semua posisi dihitung paralel. Saat generasi token demi token dengan KV cache (M13, M17), query baru hanya satu dan key yang ada memang semuanya masa lalu, sehingga mask segitiga sering tidak dibutuhkan untuk langkah itu (tetapi tetap dibutuhkan saat memproses prompt sekaligus). Tanpa mask saat training, loss turun palsu karena model menyalin token berikutnya (`lab-causal-mask`).

### 2.5 Multi-head attention (`s-multihead`)

**Intuisi.** Satu head menghasilkan satu distribusi bobot per query: satu "cara melihat". Bahasa butuh banyak relasi sekaligus (token sebelumnya, subjek, tanda kutip pembuka, kemunculan sebelumnya dari kata yang sama). Vaswani §3.2.2: "Multi-head attention allows the model to jointly attend to information from different representation subspaces at different positions. With a single attention head, averaging inhibits this."

**Definisi.**
$$\mathrm{head}_i=\mathrm{Attention}(XW_Q^{(i)},XW_K^{(i)},XW_V^{(i)}),\qquad \mathrm{MultiHead}(X)=\mathrm{Concat}(\mathrm{head}_1,\dots,\mathrm{head}_h)\,W_O,$$
dengan \(W_Q^{(i)},W_K^{(i)},W_V^{(i)}\in\mathbb{R}^{d\times d_\text{head}}\), \(W_O\in\mathbb{R}^{h\,d_\text{head}\times d}\), dan lazimnya \(d_\text{head}=d/h\). Dalam implementasi, h proyeksi digabung menjadi satu matriks \(d\times d\) lalu hasilnya di-*reshape*: `(B, T, d)` → `(B, T, h, d_head)` → `transpose` → `(B, h, T, d_head)`. Semua head dihitung dalam satu operasi batch.

**Hitungan parameter (hitungan wajib).** \(W_Q, W_K, W_V\): masing-masing \(h\) blok \(d\times d_\text{head}\) = \(d\times(h\,d_\text{head}) = d\times d\). \(W_O\): \((h\,d_\text{head})\times d=d\times d\). Total bobot \(4d^2\); dengan bias \(3d+d=4d\):
$$N_\text{MHA}=4d^2+4d.$$
h tidak muncul: menambah head hanya memecah \(d\) yang sama menjadi potongan lebih kecil. Cek `[dijalankan]`: `nn.MultiheadAttention(16, h)` = 1.088 = 4·16² + 4·16 untuk h = 1, 4, 16; `(768, 12)` dan `(768, 1)` = 2.362.368; `(512, 8)` = 1.050.624 (Transformer base). FLOPs juga tidak bergantung pada h: skor semua head \(h\cdot T^2\cdot d_\text{head}=T^2d\). Yang bergantung pada h: **jumlah matriks attention** (\(h\cdot T^2\) elemen yang harus disimpan bila tidak memakai kernel fused, M17).

**Bukti empiris jumlah head** (Vaswani dkk., Tabel 3 baris A, dev newstest2013, komputasi dijaga tetap): h = 1 (\(d_k=512\)): PPL 5,29, BLEU 24,9; h = 4 (128): 5,00 / 25,5; h = 8 (64, base): 4,92 / 25,8; h = 16 (32): 4,91 / 25,8; h = 32 (16): 5,01 / 25,4. "While single-head attention is 0.9 BLEU worse than the best setting, quality also drops off with too many heads."

**Tidak semua head penting.** Voita dkk. (arXiv 1905.09418, ACL 2019): memangkas 38 dari 48 head encoder (En–Ru WMT) hanya menurunkan 0,15 BLEU; head yang terspesialisasi paling akhir dipangkas. Michel, Levy & Neubig (arXiv 1905.10650, NeurIPS 2019): banyak head bisa dibuang saat test, "some layers can even be reduced to a single head".

**Peran head yang terdokumentasi pada GPT-2 small** (Wang dkk. 2022; McDougall dkk. 2023; diukur ulang di mesin ini): previous-token (2.2, 4.11), duplicate-token (0.1, 3.0), induction (5.5, 6.9), S-inhibition (7.3, 7.9, 8.6, 8.10), name mover (9.6, 9.9, 10.0), negative name mover / copy suppression (10.7, 11.10). Tabel lengkap dengan angka di §5.4.

**Model modern tidak selalu \(h\,d_\text{head}=d\)** (dibaca dari `config.json`): Qwen3-8B 32 × 128 = 4.096 = hidden 4.096; Qwen3.5-0.8B 8 × 256 = 2.048 ≠ hidden 1.024; Qwen4-35B-A3B 16 × 256 = 4.096 ≠ hidden 2.048. Rumus \(4d^2\) berlaku untuk bentuk klasik; bentuk umum \(2\,d\,h\,d_\text{head} + 2\,d\,h_{kv}\,d_\text{head}\) (Q, O, lalu K, V dengan \(h_{kv}\) KV head) dibahas di M17 (GQA) dan M20.

**Miskonsepsi wajib: "Multi-head adalah beberapa salinan attention yang sama."** Setiap head punya \(W_Q, W_K, W_V\) sendiri dan bekerja di subruang berbeda; pola terukurnya sangat berbeda (4.11 hampir selalu ke token sebelumnya; 5.7 ke token pertama; 5.5 ke token sesudah kemunculan sebelumnya). Bila semua head diinisialisasi sama persis, gradiennya juga sama dan mereka tetap salinan selamanya: inisialisasi acak yang memecah simetri.

### 2.6 Self-attention vs cross-attention; encoder vs decoder (`s-cross`)

| Jenis | Q dari | K, V dari | Mask | Shape matriks bobot | Contoh |
|---|---|---|---|---|---|
| Self-attention encoder (dua arah) | barisan X | barisan X yang sama | hanya padding | T × T, penuh | BERT, encoder Transformer 2017 |
| Self-attention decoder (kausal) | barisan Y | barisan Y yang sama | causal + padding | T × T, segitiga bawah | GPT-2, semua LLM decoder-only |
| Cross-attention | decoder (Y) | keluaran encoder (X) | hanya padding sumber, **tanpa causal** | \(T_\text{dec}\times T_\text{enc}\), tidak persegi | decoder Transformer 2017, T5, Whisper |

Vaswani §3.2.3 menyebut tiga pemakaian: "encoder-decoder attention" ("the queries come from the previous decoder layer, and the memory keys and values come from the output of the encoder"), self-attention encoder, dan self-attention decoder yang di-mask. Cross-attention adalah attention Bahdanau/Luong (M09) yang dijalankan dengan Q, K, V berproyeksi dan multi-head. Satu-satunya perbedaan rumus: K dan V dihitung dari barisan lain. `nn.MultiheadAttention(query, key, value)` menerima ketiganya terpisah; `kdim`/`vdim` untuk dimensi sumber yang berbeda.

Cross-attention tidak butuh causal mask karena seluruh kalimat sumber sudah diketahui sebelum decoding. Pada model multimodal, token teks bisa cross-attend ke token gambar (M34). Keluarga encoder-only, decoder-only, dan encoder–decoder dibahas di M14.

### 2.7 Sifat-sifat (`s-sifat`)

**Ekuivarian permutasi.** Misalkan \(P\) matriks permutasi (menukar urutan baris). Tanpa mask dan tanpa posisi:
$$\mathrm{SA}(PX)=\mathrm{softmax}\!\Big(\frac{PXW_Q(PXW_K)^\top}{\sqrt{d_k}}\Big)PXW_V=P\,\mathrm{softmax}\!\Big(\frac{QK^\top}{\sqrt{d_k}}\Big)P^\top P\,V=P\,\mathrm{SA}(X),$$
karena softmax per baris tidak peduli urutan kolom (\(\mathrm{softmax}(PSP^\top)=P\,\mathrm{softmax}(S)\,P^\top\)) dan \(P^\top P=I\). Artinya: mengacak kata hanya mengacak keluaran dengan cara yang sama. "budi makan nasi" dan "nasi makan budi" menghasilkan keluaran yang sama untuk setiap kata. Cek `[dijalankan]` (T = 5, d = 8, permutasi [2, 0, 4, 1, 3]): \(\max|\mathrm{SA}(PX)-P\,\mathrm{SA}(X)|\) = 1,8·10⁻¹⁵ tanpa mask; dengan causal mask 4,43 (kesetaraan rusak).

**Miskonsepsi wajib: "Self-attention sudah tahu urutan kata."** Tanpa informasi posisi, tidak. Itu alasan M11 ada. Nuansa yang jujur: causal mask sendiri merusak simetri, dan Haviv dkk. (arXiv 2203.16634, 2022) menunjukkan LM kausal tanpa positional encoding eksplisit tetap kompetitif dan secara implisit mempelajari posisi absolut; mereka menduga "causal attention enables the model to infer the number of predecessors that each token can attend to". Encoder dua arah tanpa posisi benar-benar buta urutan.

**Kompleksitas (Vaswani dkk. 2017, Tabel 1, disalin apa adanya; n = panjang barisan, d = dimensi, k = lebar kernel, r = lebar lingkungan).**

| Layer | Kompleksitas per layer | Operasi sekuensial | Panjang jalur maksimum |
|---|---|---|---|
| Self-Attention | \(O(n^2\cdot d)\) | \(O(1)\) | \(O(1)\) |
| Recurrent | \(O(n\cdot d^2)\) | \(O(n)\) | \(O(n)\) |
| Convolutional | \(O(k\cdot n\cdot d^2)\) | \(O(1)\) | \(O(\log_k(n))\) |
| Self-Attention (restricted) | \(O(r\cdot n\cdot d)\) | \(O(1)\) | \(O(n/r)\) |

Catatan untuk prosa: angka \(O(n^2d)\) hanya untuk skor dan pencampuran; proyeksi Q, K, V, O menambah \(O(nd^2)\). Paper sendiri menulis self-attention lebih cepat daripada recurrent "when the sequence length n is smaller than the representation dimensionality d". Baris "restricted" adalah cikal bakal sliding-window attention (M17).

**Hitungan FLOPs dan memori (dihitung, aturan hitung: satu perkalian-tambah = 2 FLOPs).** Per layer per sekuens: proyeksi \(4\times 2Td^2=8Td^2\); skor \(QK^\top\) \(2T^2d\); campur \(AV\) \(2T^2d\); total \(8Td^2+4T^2d\). RNN Elman satu layer: dua perkalian \(d\times d\) per langkah → \(4Td^2\). Contoh: T = 1.024, d = 768 → proyeksi 4,83·10⁹, skor + campur 3,22·10⁹; T = 8.192 → 3,87·10¹⁰ vs 2,06·10¹¹ (suku kuadratik 5,3× proyeksi). Titik impas \(4T^2d=8Td^2\) ⇔ \(T=2d\).

**Memori matriks attention (hitungan wajib, fp16 = 2 byte per elemen, satu head, satu sekuens):**

| T | elemen \(T^2\) | byte | satuan mudah | × 144 head GPT-2 small |
|---|---|---|---|---|
| 1.024 | 1.048.576 | 2.097.152 | 2 MiB | 0,28 GiB |
| 8.192 | 67.108.864 | 134.217.728 | 128 MiB | 18 GiB |
| 131.072 | 17.179.869.184 | 34.359.738.368 | 32 GiB | 4.608 GiB |
| 1.048.576 | 1.099.511.627.776 | 2.199.023.255.552 | 2 TiB (2.048 GiB) | 294.912 GiB |

Angka ini untuk matriks yang benar-benar ditulis ke memori. FlashAttention (M17) menghitung hasil yang sama tanpa pernah menyimpan matriks utuh; konteks sejuta token (M18) butuh perubahan algoritma, bukan hanya kernel.

### 2.8 Sirkuit QK dan OV (`s-sirkuit`)

**Residual stream.** Elhage dkk. (2021) memandang Transformer sebagai aliran residual yang dibaca dan ditulis komponen: "Both the attention and MLP layers each 'read' their input from the residual stream (by performing a linear projection), and then 'write' their result to the residual stream by adding a linear projection back in." Blok lengkap dibahas M12; di sini cukup: attention membaca dari semua posisi dan menulis ke posisi query.

**Dua sirkuit per head.** Dengan konvensi vektor baris (\(x\) baris, seperti PyTorch):
$$s_{ij}=\frac{(x_iW_Q)(x_jW_K)^\top}{\sqrt{d_\text{head}}}=\frac{x_i\,\underbrace{W_QW_K^\top}_{W_{QK}\ (d\times d)}\,x_j^\top}{\sqrt{d_\text{head}}},\qquad \Delta r_i=\sum_jA_{ij}\,x_j\underbrace{W_V^{(h)}W_O^{(h)}}_{W_{OV}\ (d\times d)},$$
dengan \(W_O^{(h)}\) = blok baris \(W_O\) milik head h. Elhage dkk. menulisnya dalam konvensi kolom sebagai \(W_Q^\top W_K\) dan \(W_OW_V\); isinya sama. Kutipan kunci: "Attention heads can be understood as having two largely independent computations: a QK ('query-key') circuit which computes the attention pattern, and an OV ('output-value') circuit which computes how each token affects the output if attended to." Kedua matriks ber-rank paling tinggi \(d_\text{head}\) (64 di GPT-2, dari 768): head hanya membaca dan menulis subruang sempit. Elhage dkk. juga mencatat bahwa query, key, value dapat dipandang sebagai hasil antara dari matriks low-rank \(W_Q^TW_K\) dan \(W_OW_V\).

**Contoh angka pada model nyata** `[dijalankan]`. Prompt IOI (Wang dkk. 2022): "When Mary and John went to the store, John gave a drink to". GPT-2 memberi " Mary" 0,677 dan " John" 0,0235; selisih logit Mary − John = 3,362. Pada posisi terakhir:

| Head | Peran menurut literatur | bobot → " Mary" (IO) | bobot → " John" kedua (S2) | kontribusi langsung ke logit(Mary) − logit(John) |
|---|---|---|---|---|
| 9.9 | name mover | 0,665 | 0,061 | +2,125 |
| 9.6 | name mover | 0,672 | 0,027 | +2,105 |
| 10.0 | name mover | 0,332 | 0,053 | +0,838 |
| 10.7 | negative name mover / copy suppression | **0,825** | 0,027 | **−2,248** |
| 11.10 | negative name mover | 0,533 | 0,108 | −0,803 |
| 8.6 | S-inhibition | 0,030 | 0,788 | (tidak dihitung) |

Kontribusi langsung = keluaran head di posisi akhir dikalikan \(W_O^{(h)}\), dinormalkan dengan skala LayerNorm akhir yang dibekukan, diproyeksikan ke \(W_U[\text{Mary}]-W_U[\text{John}]\) (metode "direct logit attribution"; metodenya milik M41, angka ini cukup sebagai ilustrasi). Pelajarannya: QK 9.9 dan 10.7 sama-sama menunjuk Mary; OV 9.9 **menyalin** Mary, OV 10.7 **menekan** Mary. McDougall dkk. (2023): "If components in earlier layers predict a certain token, and this token appears earlier in the context, the head suppresses it", dan menyebut head 10.7 (L10H7).

**Attention memindahkan informasi; FFN mengolah di tempat.** Attention adalah satu-satunya sublayer yang memindahkan informasi antar posisi; FFN bekerja per posisi (M12). Induction head (Olsson dkk. 2022, arXiv 2209.11895) adalah contoh komposisi dua head: previous-token head menulis "token sebelumnya adalah A" ke posisi B, lalu induction head mencari posisi yang "sebelumnya A" dan menyalin B. Pembahasan lengkap sirkuit di M41.

### 2.9 Implementasi (`s-implementasi`)

Empat tingkat, semuanya menghasilkan angka yang sama:
1. **Loop Python** (dua loop: query i, key j; softmax manual dengan pengurangan maksimum). Untuk pemahaman; O(T²·d) operasi Python.
2. **Matriks** (`S = Q @ K.transpose(-2, -1) / math.sqrt(d_k)`; `S.masked_fill(~tril, float('-inf'))`; `torch.softmax(S, dim=-1) @ V`). Tiga baris inti.
3. **`F.scaled_dot_product_attention(q, k, v, is_causal=True)`**: satu panggilan; memilih kernel otomatis (C++ math, FlashAttention CPU, dll.).
4. **`nn.MultiheadAttention`**: termasuk proyeksi \(W_Q,W_K,W_V,W_O\) dan pemecahan head.

Hasil kesetaraan `[dijalankan]` (5 token, \(d=8\)): float32 loop vs matriks 1,2·10⁻⁷, matriks vs SDPA 2,4·10⁻⁷; float64 2,8·10⁻¹⁶ dan 2,2·10⁻¹⁶; sama dengan dan tanpa causal mask. Modul `MyMHA` (qkv `nn.Linear(d, 3d)` + SDPA + `proj`) vs `nn.MultiheadAttention` dengan bobot disalin: 1,5·10⁻⁷ (tanpa mask), 1,2·10⁻⁷ (kausal). Penyalinan: `qkv.weight ← in_proj_weight` (shape `(3d, d)`), `qkv.bias ← in_proj_bias`, `proj.weight ← out_proj.weight`.

**Konvensi mask (tabel wajib di halaman):**

| API | mask boolean `True` berarti | mask float | causal bawaan |
|---|---|---|---|
| `F.scaled_dot_product_attention` (`attn_mask`) | **ikut** attention | ditambahkan ke skor | `is_causal=True` (tidak boleh bersamaan dengan `attn_mask`) |
| `nn.MultiheadAttention` (`attn_mask`, `key_padding_mask`) | **dilarang** | ditambahkan ke skor | `is_causal` hanya *hint*; `attn_mask` tetap wajib |
| `Tensor.masked_fill(mask, v)` | posisi yang **diisi** v | — | — |
| `NN.F.attention` (library kursus) | truthy = **boleh** | — | — |

### 2.10 Membaca peta attention (`s-membaca-peta`)

**Attention map** adalah matriks \(A\) satu head pada satu layer untuk satu input. Aturan membaca yang diajarkan:
1. **Satu baris = satu query.** "Dari token ini" = baris; "ke token ini" = kolom. Kolom tidak berjumlah 1.
2. **Bobot ≠ kontribusi.** Keluaran head adalah \(\sum_jA_{ij}v_j\); value bisa kecil atau searah dengan sesuatu yang lalu ditekan. Kobayashi dkk. (arXiv 2004.10102, EMNLP 2020) menunjukkan "attention weights alone are only one of the two factors"; analisis norma \(\|A_{ij}v_jW_O\|\) mengubah kesimpulan (mis. BERT "pays poor attention to special tokens" bila norma diperhitungkan). Contoh 10.7 di §2.8 menunjukkan bobot besar dengan kontribusi negatif.
3. **Bobot ≠ penjelasan kausal.** Jain & Wallace (arXiv 1902.10186, NAACL 2019): bobot attention "frequently uncorrelated with gradient-based measures of feature importance", dan distribusi attention yang sangat berbeda bisa memberi prediksi setara. Wiegreffe & Pinter (arXiv 1908.04626, EMNLP 2019) membantah sebagian: klaim itu bergantung pada definisi "explanation"; mereka mengusulkan empat uji dan menyimpulkan "prior work does not disprove the usefulness of attention mechanisms for explainability". Sikap yang diajarkan: peta attention adalah **petunjuk untuk hipotesis**, bukan bukti; bukti datang dari intervensi (ablasi, patching, M41).
4. **Informasi sudah tercampur antar layer.** Pada layer dalam, "token j" sudah berisi informasi dari token lain. Abnar & Zuidema (arXiv 2005.00928, 2020): "attention weights unreliable as explanations probes"; mereka mengusulkan attention rollout dan attention flow.
5. **Banyak bobot ke token pertama bukan berarti token pertama penting.** Head 5.7 GPT-2 rata-rata 0,934 ke `<|endoftext|>` di awal. Clark dkk. (arXiv 1906.04341) melihat pola serupa pada BERT ("attending to delimiter tokens"). Fenomena ini disebut attention sink (milik M17).
6. **Model yang benar bisa punya peta yang "aneh".** Konfigurasi B `lab-attention-belajar`: akurasi 100% dengan bobot ke jawaban 0,0025.
7. **Satu kalimat bukan bukti peran head.** Head 4.3 menunjuk " animal" dari " it", tetapi juga " keys" dari " are"; untuk kalimat pasif "The street was not crossed by the animal because it..." ia memberi " animal" 0,683 dan " street" 0,180. Polanya mungkin "kata benda utama sebelumnya", mungkin hal lain. Literatur yang mengklaim peran head memakai ratusan contoh dan intervensi.

Clark dkk. (2019) juga melaporkan pola yang **bisa** dibaca dengan hati-hati: head BERT yang memperhatikan "the direct objects of verbs, determiners of nouns, objects of prepositions, and coreferent mentions with remarkably high accuracy", serta head dengan "specific positional offsets". Vaswani §4: "Not only do individual attention heads clearly learn to perform different tasks, many appear to exhibit behavior related to the syntactic and semantic structure of the sentences."

**Miskonsepsi wajib: "Bobot attention menunjukkan token mana yang penting bagi jawaban."** Bantahan tiga lapis: (1) bobot bukan kontribusi (contoh 10.7: bobot 0,825, kontribusi −2,25); (2) prediksi bisa tetap sama dengan distribusi attention yang berbeda (Jain & Wallace 2019); (3) model bisa menyelesaikan tugas tanpa melihat jawabannya (konfigurasi B).

**Miskonsepsi wajib: "Transformer hampir seluruhnya attention."** Hitungan `[dijalankan]`: GPT-2 small per blok attention 2.362.368, FFN 4.722.432, LayerNorm 3.072 → FFN 66,63%, attention 33,33%. Qwen3-8B (config: hidden 4.096, 32 head, 8 KV head, head_dim 128, intermediate 12.288): attention 41.943.296 (termasuk QK-norm), FFN 150.994.944 → FFN 78,3%. Model 260K: attention 12.288 dari 45.440 per layer. Attention adalah satu-satunya tempat token berkomunikasi, tetapi sebagian besar parameter ada di FFN (M12).

## 3. Detail arsitektur & layer

### 3.1 Sublayer attention GPT-2 small, langkah demi langkah

Konfigurasi resmi (`config.json` `openai-community/gpt2`): `n_embd` 768, `n_head` 12, `n_layer` 12, `n_positions` 1.024, `attn_pdrop` 0,1, `resid_pdrop` 0,1, `layer_norm_epsilon` 1e-05. Modul transformers 5.27.1: `GPT2Attention` dengan parameter `c_attn.weight (768, 2304)`, `c_attn.bias (2304,)`, `c_proj.weight (768, 768)`, `c_proj.bias (768,)`; atribut `head_dim` 64, `scale_attn_weights` True, `is_causal` True; **tidak ada buffer** mask di modul (berbeda dengan berkas `model.safetensors` rev 607a30d yang masih memuat 12 buffer `h.N.attn.bias` berbentuk [1, 1, 1024, 1024] F32, ±48 MiB dari 548.105.171 byte; dibaca dari header safetensors oleh verifikasi 24 Des 2026, tidak tercatat di FACTS). `Conv1D` GPT-2 menyimpan bobot berbentuk (in, out), kebalikan `nn.Linear`.

| # | Nama | Operasi | Hyperparameter | Shape keluaran | Parameter |
|---|---|---|---|---|---|
| 0 | input | `ln_1(x)` (milik blok, M12) | ε = 1e-05 | (B, T, 768) | (1.536, dihitung di M12) |
| 1 | `c_attn` | \(xW+b\), W (768, 2304) | gabungan \(W_Q\|W_K\|W_V\) | (B, T, 2304) | 1.769.472 + 2.304 = 1.771.776 |
| 2 | split | potong 3 × 768 | — | 3 × (B, T, 768) | 0 |
| 3 | pecah head | `view(B, T, 12, 64).transpose(1, 2)` | h = 12, \(d_\text{head}\) = 64 | (B, 12, T, 64) | 0 |
| 4 | skor | \(QK^\top/\sqrt{64}\) | skala 1/8 = 0,125 | (B, 12, T, T) | 0 |
| 5 | mask | posisi j > i → nilai sangat negatif | kausal | (B, 12, T, T) | 0 |
| 6 | softmax | per baris (dim −1) | — | (B, 12, T, T) | 0 |
| 7 | dropout attention | hanya saat training | p = 0,1 | (B, 12, T, T) | 0 |
| 8 | campur | \(AV\) | — | (B, 12, T, 64) | 0 |
| 9 | gabung head | `transpose(1, 2).contiguous().view(B, T, 768)` | — | (B, T, 768) | 0 |
| 10 | `c_proj` | \(W_O\), (768, 768) + bias | — | (B, T, 768) | 589.824 + 768 = 590.592 |
| 11 | dropout residual | hanya saat training | p = 0,1 | (B, T, 768) | 0 |
| | **Total sublayer** | | | | **2.362.368 = 4·768² + 4·768** |

Seluruh model: 12 sublayer attention = 28.348.416 parameter dari 124.439.808 (22,8%); FFN 12 × 4.722.432 = 56.669.184 (45,5%); sisanya embedding token dan posisi plus LayerNorm (rincian M12/M13).

### 3.2 Model lain yang dipakai di modul

| Model | d | h | \(d_\text{head}\) | KV head | Parameter attention per layer | Sumber |
|---|---|---|---|---|---|---|
| Transformer base (2017) | 512 | 8 | 64 | 8 | 1.048.576 bobot (+ bias 2.048 bila ada) | Vaswani dkk., §3.2.2 dan Tabel 3 |
| Transformer big (2017) | 1.024 | 16 | 64 | 16 | 4.194.304 bobot | Vaswani dkk., Tabel 3 baris "big" |
| GPT-2 small | 768 | 12 | 64 | 12 | 2.362.368 (dengan bias) | config.json + introspeksi |
| Model 260K (stories260K) | 64 | 8 | 8 | 4 (GQA) | 64·64 + 2·64·32 + 64·64 = 12.288 (tanpa bias) | FACTS §3; cocok dengan 45.440 per layer = 12.288 + FFN 33.024 + norm 128 |
| Qwen3-8B | 4.096 | 32 | 128 | 8 | 41.943.296 (termasuk QK-norm 256) | config.json (FACTS R02) |
| `lab-multihead-subruang` | 10 | 2 | 5 | 2 | 400 (tanpa bias) | rancangan §7.5 |
| `lab-attention-belajar` A | 19 | 1 | 8 | 1 | \(W_Q,W_K,W_V\) 456 + readout 36 = 492 | rancangan §7.7 |

### 3.3 Alur data dan shape lengkap (bahan G2)

```text
x            (B, T, d)            residual stream (sesudah LayerNorm di model pre-LN)
qkv = x@W    (B, T, 3d)           satu matmul untuk ketiga proyeksi
q, k, v      3 × (B, T, d)
reshape      (B, T, h, d_head) -> transpose -> (B, h, T, d_head)
S = q@kᵀ/√d_head                 (B, h, T, T)     <- satu-satunya tempat antar-token
S + mask (−∞ di j > i)           (B, h, T, T)
A = softmax(S, dim=-1)           (B, h, T, T)     baris berjumlah 1
O = A@v                          (B, h, T, d_head)
merge        transpose -> (B, T, h, d_head) -> view (B, T, d)   (butuh .contiguous())
y = O@W_O    (B, T, d)            ditambahkan ke residual stream (M12)
cross-attention: q dari (B, T_dec, d), k/v dari (B, T_enc, d) -> S (B, h, T_dec, T_enc)
```

## 4. Kode terverifikasi & referensi fungsi

Versi: torch 2.16.0+cpu, transformers 5.27.1, bertviz 1.4.1 (venv proyek, 24 Des 2026). Dokumentasi PyTorch sekarang di `docs.pytorch.org` (FACTS §2).

### 4.1 Tiga implementasi yang identik `[dijalankan]`

```python
import math, torch, torch.nn.functional as F

def attn_loop(Q, K, V, causal=False):           # Q, K, V: (T, d)
    T, dk = Q.shape
    out = torch.zeros(T, V.shape[1], dtype=Q.dtype)
    for i in range(T):
        scores = []
        for j in range(T):
            s = sum(Q[i, a] * K[j, a] for a in range(dk)) / math.sqrt(dk)
            scores.append(float('-inf') if (causal and j > i) else s)
        m = max(scores); ex = [math.exp(s - m) for s in scores]; Z = sum(ex)
        for j in range(T):
            out[i] += (ex[j] / Z) * V[j]
    return out

def attn_mat(Q, K, V, causal=False):
    S = Q @ K.T / math.sqrt(Q.shape[-1])
    if causal:
        T = S.shape[0]
        S = S.masked_fill(~torch.tril(torch.ones(T, T, dtype=torch.bool)), float('-inf'))
    return torch.softmax(S, dim=-1) @ V

torch.manual_seed(0)
for dt in (torch.float32, torch.float64):
    Q, K, V = (torch.randn(5, 8, dtype=dt) for _ in range(3))
    for c in (False, True):
        a, b = attn_loop(Q, K, V, c), attn_mat(Q, K, V, c)
        s = F.scaled_dot_product_attention(Q[None], K[None], V[None], is_causal=c)[0]
        print(dt, c, (a - b).abs().max().item(), (b - s).abs().max().item())
```
Keluaran nyata:
```text
torch.float32 False 1.1920928955078125e-07 2.384185791015625e-07
torch.float32 True 1.1920928955078125e-07 2.384185791015625e-07
torch.float64 False 2.7755575615628914e-16 2.220446049250313e-16
torch.float64 True 2.220446049250313e-16 2.220446049250313e-16
```
Toleransi yang disarankan untuk `code/attention_dari_nol.py`: `atol=1e-6` (float32), `1e-12` (float64).

**Perilaku tepi terverifikasi `[dijalankan]`:**
```text
SDPA, baris dengan mask boolean semua False      -> [0, 0, 0, 0]   (backend MATH dan FLASH_ATTENTION, CPU)
SDPA, baris mask float semua -inf                -> [0, 0, 0, 0]
torch.softmax manual pada baris semua -inf       -> [nan, nan, nan]
grad Q untuk baris itu (SDPA)                    -> 0
SDPA(attn_mask=..., is_causal=True)              -> RuntimeError: _scaled_dot_product_attention: Explicit attn_mask should not be set when is_causal=True
SDPA is_causal, L=2, S=5 (V = identitas)         -> [[1,0,0,0,0],[0.8088,0.1912,0,0,0]]   (rata kiri atas)
SDPA attn_mask=causal_lower_right(2, 5)          -> baris 0 melihat key 0..3, baris 1 melihat semua (rata kanan bawah)
default scale = 1/sqrt(E)                        -> selisih 0.0 terhadap scale=0.25 untuk E = 16
torch.backends.mha.get_fastpath_enabled()        -> True
```
Implikasi: `is_causal=True` dengan query lebih pendek dari key (prefill sebagian, KV cache) **salah** bila yang dimaksud "query adalah posisi terakhir"; pakai `torch.nn.attention.bias.causal_lower_right(L, S)` atau mask eksplisit. Rinciannya milik M17.

### 4.2 Multi-head buatan sendiri = `nn.MultiheadAttention` `[dijalankan]`

```python
import torch, torch.nn as nn, torch.nn.functional as F

class MyMHA(nn.Module):
    def __init__(self, d, h):
        super().__init__(); assert d % h == 0
        self.d, self.h, self.dh = d, h, d // h
        self.qkv = nn.Linear(d, 3 * d)       # baris 0..d-1 = W_Q, d..2d-1 = W_K, 2d.. = W_V (konvensi (out, in))
        self.proj = nn.Linear(d, d)          # W_O
    def forward(self, x, causal=False):
        B, T, d = x.shape
        q, k, v = self.qkv(x).split(d, dim=-1)
        q, k, v = (t.view(B, T, self.h, self.dh).transpose(1, 2) for t in (q, k, v))
        y = F.scaled_dot_product_attention(q, k, v, is_causal=causal)
        return self.proj(y.transpose(1, 2).contiguous().view(B, T, d))

d, h, B, T = 16, 4, 2, 5
ref, mine = nn.MultiheadAttention(d, h, batch_first=True).eval(), MyMHA(d, h).eval()
with torch.no_grad():
    mine.qkv.weight.copy_(ref.in_proj_weight); mine.qkv.bias.copy_(ref.in_proj_bias)
    mine.proj.weight.copy_(ref.out_proj.weight); mine.proj.bias.copy_(ref.out_proj.bias)
    x = torch.randn(B, T, d)
    cm = torch.triu(torch.ones(T, T, dtype=torch.bool), diagonal=1)   # MHA: True = DILARANG
    y_ref, w = ref(x, x, x, attn_mask=cm, need_weights=True, average_attn_weights=False)
    print((y_ref - mine(x, causal=True)).abs().max().item(), tuple(w.shape))
```
Keluaran: `1.1920928955078125e-07 (2, 4, 5, 5)`; tanpa mask 1,49·10⁻⁷. Hasil lain dari skrip yang sama: mask float (−∞) = mask boolean (selisih 1,2·10⁻⁷); `need_weights=False` mengembalikan bobot `None` dan keluaran identik; memberi mask gaya SDPA (`~cm`) ke MHA tidak error tetapi membalik arti (baris 0 justru melihat semua token **kecuali** dirinya: bobot [0, 0,330, 0,230, 0,271, 0,169]).

### 4.3 `CausalSelfAttention` untuk `llm_mini` `[smoke]`

Rancangan `project/llm_mini/attention.py` (gaya nanoGPT; field konfigurasi `n_embd`, `n_head`, `dropout`, `bias`). Diuji: forward cepat vs eksplisit 1,2·10⁻⁷; 16.640 parameter = \(4C^2+4C\) untuk C = 64; mengubah token terakhir tidak mengubah keluaran posisi lain (selisih 0,0); backward satu langkah berjalan (0,013 detik). Kode lengkap di §11.2.

### 4.4 Ekstraksi attention GPT-2 `[dijalankan]`

```python
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
tok = AutoTokenizer.from_pretrained("openai-community/gpt2")
model = AutoModelForCausalLM.from_pretrained("openai-community/gpt2",
                                             attn_implementation="eager").eval()   # WAJIB
ids = [tok.eos_token_id] + tok("When Mary and John went to the store, John gave a drink to")["input_ids"]
with torch.no_grad():
    out = model(torch.tensor([ids]), output_attentions=True)
A = torch.stack(out.attentions)[:, 0]        # (12 layer, 12 head, T, T), baris berjumlah 1
print(len(out.attentions), tuple(A.shape), A[9, 9, -1, 2].item())   # head 9.9: END -> " Mary"
```
Keluaran: `12 (12, 12, 15, 15) 0.665...`. Tanpa `attn_implementation="eager"`: `out.attentions == ()` (tuple kosong; pada verbositas default hanya muncul log menyesatkan `[transformers] The following generation flags are not valid and may be ignored: ['output_attentions']`, tanpa menyebut sdpa). Model default `sdpa` dan model eager memberi logit yang sama dalam 6,1·10⁻⁵. Memuat model ±1,6 detik; satu forward kalimat < 0,1 detik di CPU.

### 4.5 Kartu fungsi

#### `torch.nn.functional.scaled_dot_product_attention`
- **Signature (torch 2.16.0, docstring):** `scaled_dot_product_attention(query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False, scale=None, enable_gqa=False) -> Tensor`. `scale` dan `enable_gqa` hanya keyword (memberi 7 argumen posisi → `TypeError`, dicek verifikasi). Docstring masih memuat peringatan "This function is beta and subject to change."
- **Dokumentasi:** https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html [dicek HTTP 200]

| Parameter | Tipe | Default | Arti |
|---|---|---|---|
| `query` | Tensor | — | \((N,\dots,H_q,L,E)\) |
| `key` | Tensor | — | \((N,\dots,H,S,E)\) |
| `value` | Tensor | — | \((N,\dots,H,S,E_v)\) |
| `attn_mask` | Tensor bool/float atau None | None | bisa disiarkan ke \((N,\dots,H_q,L,S)\); bool `True` = **ikut** attention; float = ditambahkan ke skor |
| `dropout_p` | float | 0.0 | dropout pada bobot; **selalu diterapkan** bila > 0, juga saat `eval()`. Pola resmi: `dropout_p=(self.p if self.training else 0.0)` |
| `is_causal` | bool | False | mask segitiga bawah **rata kiri atas** bila L ≠ S; error bila bersamaan dengan `attn_mask` |
| `scale` | float atau None | None | None → \(1/\sqrt{E}\) |
| `enable_gqa` | bool | False | K/V dengan H lebih kecil diulang (`repeat_interleave`) untuk GQA (M17) |

- **Return:** Tensor \((N,\dots,H_q,L,E_v)\). Tidak mengembalikan bobot; untuk bobot hitung eksplisit.
- **Jebakan:** (1) konvensi mask boolean kebalikan MHA (docstring: "If migrating from MHA, ensure you invert your boolean mask"); (2) dropout tidak mati otomatis saat eval; (3) `is_causal` rata kiri atas untuk L ≠ S; (4) baris ter-mask penuh → 0 (bukan NaN) di torch 2.16 CPU, berbeda dengan softmax manual; (5) hasil bisa sedikit berbeda antar kernel ("Due to the nature of fusing floating point operations"); pakai float64 dan backend MATH untuk vektor uji presisi.

#### `torch.nn.MultiheadAttention`
- **Signature:** `nn.MultiheadAttention(embed_dim, num_heads, dropout=0.0, bias=True, add_bias_kv=False, add_zero_attn=False, kdim=None, vdim=None, batch_first=False, device=None, dtype=None)`. `forward(query, key, value, key_padding_mask=None, need_weights=True, attn_mask=None, average_attn_weights=True, is_causal=False) -> tuple[Tensor, Tensor | None]`.
- **Dokumentasi:** https://docs.pytorch.org/docs/stable/generated/torch.nn.MultiheadAttention.html [dicek HTTP 200]. Docstring 2.16 menyebut layer ini "a reference implementation for foundational understanding" dan menyarankan membangun layer efisien dari blok dasar untuk arsitektur baru.

| Parameter | Tipe | Default | Arti |
|---|---|---|---|
| `embed_dim` | int | — | d; dibagi rata ke head (`embed_dim // num_heads`) |
| `num_heads` | int | — | h |
| `dropout` | float | 0.0 | dropout pada bobot attention |
| `bias` | bool | True | bias pada proyeksi masuk dan keluar |
| `add_bias_kv`, `add_zero_attn` | bool | False | fitur lama; mematikan jalur cepat |
| `kdim`, `vdim` | int/None | None | dimensi key/value sumber (cross-attention) |
| `batch_first` | bool | **False** | False: `(T, B, E)`; True: `(B, T, E)`. Diabaikan untuk input tanpa batch |
| `key_padding_mask` (forward) | Tensor `(N, S)` | None | bool `True` = key **diabaikan** (padding) |
| `need_weights` | bool | **True** | kembalikan bobot; set False untuk memakai SDPA teroptimasi |
| `attn_mask` | Tensor `(L, S)` atau `(N·h, L, S)` | None | bool `True` = **tidak boleh** dilihat; float ditambahkan |
| `average_attn_weights` | bool | True | True: bobot dirata-rata atas head `(N, L, S)`; False: per head `(N, h, L, S)`; hanya berpengaruh bila `need_weights=True` |
| `is_causal` | bool | False | **hint** bahwa `attn_mask` adalah mask kausal; bukan pengganti mask |

- **Parameter internal:** `in_proj_weight (3E, E)` (urutan Q, K, V), `in_proj_bias (3E,)`, `out_proj.weight (E, E)`, `out_proj.bias (E,)` → \(4E^2+4E\).
- **Return:** `(attn_output, attn_output_weights)`; shape keluaran `(N, L, E)` bila `batch_first=True`.
- **Jebakan (terverifikasi):** (1) `batch_first=False` default: memberi `(B, T, E)` tanpa sadar tidak error bila B dan T bisa ditukar, tetapi salah; (2) mask boolean `True` = dilarang (kebalikan SDPA); (3) `is_causal=True` tanpa `attn_mask`: di jalur cepat (eval + no_grad) **diabaikan diam-diam**, di training → `RuntimeError: Need attn_mask if specifying the is_causal hint. You may use the Transformer module method generate_square_subsequent_mask to create this mask.`; (4) jalur cepat aktif hanya bila self-attention (query, key, value tensor yang sama), input batched 3D dengan `batch_first=True`, autograd mati atau tidak ada tensor yang butuh gradien, `.eval()`, tanpa `add_bias_kv`/`add_zero_attn`, `kdim = vdim = embed_dim`, autocast mati (daftar dari docstring 2.16); (5) `key_padding_mask` penuh `True` untuk satu contoh → NaN di jalur cepat, dan juga di mode training bila `need_weights=True` (default); hanya mode training dengan `need_weights=False` (jalur SDPA) yang memberi 0; (6) default `need_weights=True` mengembalikan rata-rata atas head, yang menyembunyikan perbedaan head.

#### `torch.tril`
- **Signature:** `torch.tril(input, diagonal=0, *, out=None) -> Tensor`. Dokumentasi: https://docs.pytorch.org/docs/stable/generated/torch.tril.html [dicek HTTP 200].

| Parameter | Tipe | Default | Arti |
|---|---|---|---|
| `input` | Tensor (≥ 2D) | — | matriks atau batch matriks |
| `diagonal` | int | 0 | 0 = diagonal utama ikut; +k ikut k diagonal di atasnya; −k membuang k diagonal di bawahnya |
| `out` | Tensor | None | keluaran opsional |

- **Return:** tensor shape sama, elemen di atas diagonal = 0. Untuk mask: `torch.tril(torch.ones(T, T, dtype=torch.bool))`.
- **Jebakan:** `tril` mengembalikan **nilai** (0 di atas diagonal), bukan −∞; untuk skor harus `masked_fill`. `diagonal=-1` membuat token tidak bisa melihat dirinya (dan baris pertama ter-mask penuh → NaN pada softmax manual). Pasangan `torch.triu(..., diagonal=1)` memberi posisi terlarang langsung (dipakai untuk MHA).

#### `torch.Tensor.masked_fill`
- **Signature:** `Tensor.masked_fill(mask, value) -> Tensor` (versi in-place `masked_fill_`). Dokumentasi: https://docs.pytorch.org/docs/stable/generated/torch.Tensor.masked_fill.html [dicek HTTP 200].

| Parameter | Tipe | Default | Arti |
|---|---|---|---|
| `mask` | BoolTensor | — | posisi `True` **diisi**; harus bisa disiarkan ke shape tensor |
| `value` | float | — | nilai pengisi, mis. `float('-inf')` |

- **Return:** tensor baru. **Jebakan:** arti `True` di sini adalah "isi dengan −∞" = dilarang, sehingga mask yang dioper adalah `~tril` atau `triu(diagonal=1)`; mengoper `tril` langsung justru melarang masa lalu. Untuk fp16, `-inf` aman di softmax PyTorch, tetapi nilai pengganti seperti `-1e9` meluap di fp16 (batas ±65.504); `torch.finfo(dtype).min` lebih aman bila tidak memakai −∞ (aturan praktis).

#### `bertviz.head_view`
- **Signature (bertviz 1.4.1, `inspect.signature`):** `head_view(attention=None, tokens=None, sentence_b_start=None, prettify_tokens=True, layer=None, heads=None, encoder_attention=None, decoder_attention=None, cross_attention=None, encoder_tokens=None, decoder_tokens=None, include_layers=None, html_action='view')`.
- **Dokumentasi:** README https://github.com/jessevig/bertviz [dicek via GitHub API]; docstring di paket terpasang.

| Parameter | Tipe | Default | Arti |
|---|---|---|---|
| `attention` | list/tuple tensor per layer | None | tiap tensor `(1, h, T, T)` (batch harus 1) |
| `tokens` | list[str] | None | label token |
| `sentence_b_start` | int | None | indeks awal kalimat B (pasangan kalimat) |
| `prettify_tokens` | bool | True | buang karakter khusus seperti `Ġ` |
| `layer` | int | None | layer awal yang dipilih (0-based) |
| `heads` | list[int] | None | head awal; default semua |
| `encoder_attention`, `decoder_attention`, `cross_attention`, `encoder_tokens`, `decoder_tokens` | — | None | untuk model encoder–decoder |
| `include_layers` | list[int] | None | batasi layer (lebih responsif) |
| `html_action` | str | `'view'` | `'view'` tampil di notebook; `'return'` mengembalikan objek `IPython.display.HTML` |

- **Return:** None (`'view'`) atau `IPython.core.display.HTML` (`'return'`; untuk prompt IOI 14 token: 799.795 karakter HTML).
- **Jebakan (terverifikasi):** (1) butuh `attn_implementation="eager"`; diberi tuple kosong → `RuntimeError: stack expects a non-empty TensorList`; (2) HTML memuat require.js 2.3.6, jQuery 2.0.0, d3 5.7.0 dari cdnjs → **butuh internet**, tidak bisa disematkan di halaman offline; (3) di luar notebook, `'view'` hanya mencetak repr objek; (4) metadata paket: lisensi "Apache 2.0", dependensi termasuk `boto3`, `sentencepiece`, `IPython>=7.14`.

## 5. Angka penting & praktik industri

### 5.1 Hyperparameter attention pada model nyata

| Model | Tahun | d | h | \(d_\text{head}\) | KV head | \(h\cdot d_\text{head}\) vs d | Sumber, tanggal dicek |
|---|---|---|---|---|---|---|---|
| Transformer base | 2017 | 512 | 8 | 64 | 8 | = | arXiv 1706.03762 §3.2.2, 24 Des 2026 |
| Transformer big | 2017 | 1.024 | 16 | 64 | 16 | = | arXiv 1706.03762 Tabel 3, 24 Des 2026 |
| GPT-2 small | 2019 | 768 | 12 | 64 | 12 | = | config.json openai-community/gpt2, 24 Des 2026 |
| Model 260K | — | 64 | 8 | 8 | 4 | = | FACTS §3 (header stories260K.bin) |
| Qwen3-8B | 2025 (repo HF 2025-04-27) | 4.096 | 32 | 128 | 8 | = | config.json (FACTS R02), 24 Des 2026 |
| Qwen3.5-0.8B | 2026 (repo HF 2026-02-28, Apache-2.0) | 1.024 | 8 | 256 | 2 | 2.048 > 1.024 | config.json (`text_config`), salinan cache HF proyek; createdAt dari API HF, 24 Des 2026 |
| Qwen4-35B-A3B | 2026 (repo HF 2026-12-03, Apache-2.0) | 2.048 | 16 | 256 | 2 | 4.096 > 2.048 | config.json, salinan cache HF proyek, 24 Des 2026 |

Aturan praktis (bukan hukum): \(d_\text{head}\) 64 lazim pada model 2017–2020, 128 lazim pada model 2023–2025, dan beberapa model hibrida 2026 memakai 256 di layer full attention. Jumlah KV head lebih kecil dari jumlah query head adalah GQA (M17).

### 5.2 Ringkasan angka biaya (dari §2.7)

- Memori satu matriks attention fp16: \(2T^2\) byte per head per sekuens: 2 MiB / 128 MiB / 32 GiB / 2 TiB untuk T = 1.024 / 8.192 / 131.072 / 1.048.576.
- FLOPs per layer: \(8Td^2+4T^2d\); suku kuadratik menyamai proyeksi pada \(T=2d\) (GPT-2 small: 1.536; d = 4.096: 8.192).
- Panjang jalur: attention O(1), RNN O(n), konvolusi dilatasi O(log_k n) (Vaswani Tabel 1).
- Parameter: \(4d^2+4d\) per sublayer MHA; tidak bergantung pada h. Porsi FFN per blok: GPT-2 66,63%, Qwen3-8B 78,3%.

### 5.3 Bukti empiris dari paper asli (Vaswani dkk. 2017, Tabel 3, dev newstest2013 En→De)

| Variasi | h | \(d_k=d_v\) | PPL dev | BLEU dev | Parameter |
|---|---|---|---|---|---|
| base | 8 | 64 | 4,92 | 25,8 | 65 juta |
| (A) | 1 | 512 | 5,29 | 24,9 | — |
| (A) | 4 | 128 | 5,00 | 25,5 | — |
| (A) | 16 | 32 | 4,91 | 25,8 | — |
| (A) | 32 | 16 | 5,01 | 25,4 | — |
| (B) | 8 | \(d_k\) = 16 | 5,16 | 25,1 | 58 juta |
| (B) | 8 | \(d_k\) = 32 | 5,01 | 25,4 | 60 juta |

Baris (B) mengecilkan \(d_k\) saja; paper menyimpulkan "determining compatibility is not easy and that a more sophisticated compatibility function than dot product may be beneficial". PPL di tabel ini per wordpiece dan tidak boleh dibandingkan dengan PPL per kata.

### 5.4 Head GPT-2 small yang perannya terdokumentasi (deliverable 3)

Notasi `L.H` = layer.head, 0-based. Kolom "terukur" = inferensi CPU di mesin ini, 24 Des 2026, model `openai-community/gpt2`, `<|endoftext|>` di depan.

| Head | Peran | Sumber klaim | Terukur di mesin ini |
|---|---|---|---|
| 2.2, 4.11 | previous-token head | Wang dkk. 2022, App. D ("4.11 and 2.2. These heads pay primary attention to the previous token") | skor previous-token (rata-rata bobot ke t−1 pada 8 barisan acak berulang): 4.11 = 0,983 (peringkat 1/144), 2.2 = 0,485 (peringkat 4); ' engineers' → ' tired' 0,9998 (4.11) |
| 0.1, 3.0 | duplicate-token head | Wang dkk. 2022, App. C ("Duplicate Token Heads (3.0 and 0.1)") | skor duplikat (bobot ke kemunculan sebelumnya): 3.0 = 0,637, 0.1 = 0,382; head 0.5 (0,612) juga tinggi tetapi tidak disebut paper |
| 0.10 | fuzzy duplicate-token head | Wang dkk. 2022, App. C | 0,127 |
| 5.5, 6.9 | induction head | Wang dkk. 2022, App. H ("5.5 and 6.9 are among the 5 heads with the highest induction score"); konsep: Olsson dkk. 2022 | skor induksi (bobot ke token sesudah kemunculan sebelumnya, N = 25 token acak diulang): 5.5 = 0,917 (peringkat 1), 6.9 = 0,887 (2); berikutnya 7.10 = 0,877, 5.1 = 0,872, 7.2 = 0,782 |
| 5.8, 5.9 | fuzzy induction head | Wang dkk. 2022, App. C | (tidak diukur) |
| 7.3, 7.9, 8.6, 8.10 | S-inhibition head | Wang dkk. 2022 §3.2 ("Heads 7.3, 7.9, 8.6, 8.10 directly influence the Name Mover Heads' queries"); rata-rata attention END→S2 0,51 | prompt IOI: END→S2 = 0,134 / 0,408 / 0,788 / 0,458 |
| 9.6, 9.9, 10.0 | name mover head | Wang dkk. 2022 §3.1 (rata-rata attention ke IO 0,59) | END→IO 0,672 / 0,665 / 0,332; kontribusi logit +2,105 / +2,125 / +0,838 |
| 10.7, 11.10 | negative name mover | Wang dkk. 2022 §3.1 ("10.7 and 11.10 ... contribute negatively") | END→IO 0,825 / 0,533; kontribusi −2,248 / −0,803 |
| 10.7 | copy suppression | McDougall dkk. 2023 (abstrak: "Attention Head 10.7 (L10H7) suppresses naive copying behavior"; menjelaskan 76,9% dampak L10H7) | lihat baris di atas |
| 9.0, 10.1, 10.10, 10.6 | backup name mover (mirip name mover) | Wang dkk. 2022, App. F | kontribusi 10.10 = +0,582 (peringkat 4 positif) |
| 11.2 | backup, lebih memperhatikan S1 dan menulis ke arah S | Wang dkk. 2022, App. F | — |
| 10.2, 11.9 | backup, perhatian setara ke S1 dan IO, menyalin keduanya | Wang dkk. 2022, App. F (delapan backup name mover: 9.0, 9.7, 10.1, 10.2, 10.6, 10.10, 11.2, 11.9) | — |
| 9.7 | backup, melihat S2 dan menulis negatif | Wang dkk. 2022, App. F | — |

Head berpola terkenal yang **tidak** diklaim literatur tetapi terukur dan berguna untuk galeri (beri label "pola terukur, bukan peran terdokumentasi"): 5.7 (rata-rata 0,934 ke token pertama), 8.4 (0,889 ke token pertama), 0.3 (0,974 ke dirinya sendiri), 4.3 (pola "kata benda sebelumnya", §2.10).

### 5.5 Status tool attention per 24 Des 2026 (deliverable 6)

| Tool | URL | Lisensi | Status | Catatan pakai |
|---|---|---|---|---|
| BertViz (Vig) | https://github.com/jessevig/bertviz | Apache-2.0 (GitHub API; metadata PyPI "Apache 2.0") | rilis PyPI terakhir 1.4.1 (file diunggah 2025-06-01); push terakhir repo 2026-01-08; tidak diarsipkan; 8.235 bintang | butuh notebook dan internet (cdnjs); butuh model eager |
| Transformer Explainer (Polo Club, Georgia Tech) | https://poloclub.github.io/transformer-explainer/ | MIT | push terakhir 2026-06-06; 9.328 bintang | GPT-2 berjalan di browser; ditautkan saja |
| LLM Visualization (B. Bycroft) | https://bbycroft.net/llm | MIT (GitHub API repo `bbycroft/llm-viz`) | push terakhir 2026-08-10; 5.634 bintang | 3D per operasi nano-GPT; ditautkan saja |
| CircuitsVis | https://github.com/TransformerLensOrg/CircuitsVis | MIT | push terakhir 2026-04-30; 379 bintang | komponen pola attention untuk notebook; alternatif BertViz |

Status "aktif" di atas hanya tanggal push GitHub (aturan praktis); ketiganya bukan bagian runtime halaman, cukup ditautkan dan didemokan lewat tangkapan layar milik kursus sendiri (jangan menyalin screenshot pihak lain).

## 6. Perkembangan terbaru 2025–2026

Modul ini fondasi; rumus 2017 tetap berlaku. Yang berubah adalah bungkusnya:

1. **Gated attention (Qiu dkk., Qwen; arXiv 2505.06708, dikirim 10 Mei 2025).** Abstrak: "a simple modification-applying a head-specific sigmoid gate after the Scaled Dot-Product Attention (SDPA)-consistently improves performance", diuji pada 30 varian MoE 15B dan dense 1,7B dengan 3,5 triliun token; gerbang ini juga "mitigates 'attention sink'". `config.json` Qwen3.5-0.8B memuat `"attn_output_gate": true`. Relevansi M10: bentuk \(\mathrm{Concat}(\text{heads})W_O\) di produksi kini bisa punya gerbang per head sebelum \(W_O\). Cukup satu paragraf "di model 2026"; detail arsitektur milik M17/M20.
2. **Pengendali besar skor (logit).** Pembagi \(\sqrt{d_k}\) tidak cukup saat norma q dan k tumbuh selama training. Gemma 3 dan Qwen3 memakai QK-norm, Kimi K2 memakai QK-clip di MuonClip (FACTS-RISET M02/M05). Ini kelanjutan langsung dari §2.3.
3. **Layer full attention menjadi minoritas di model hibrida.** Qwen3.5-0.8B dan Qwen4-35B-A3B: `layer_types` berpola tiga `linear_attention` lalu satu `full_attention` (`full_attention_interval` 4). Attention softmax yang dipelajari di modul ini tetap ada, tetapi hanya di seperempat layer; sisanya mixer linear (M18).
4. **Toolchain.** torch 2.16.0 masih menandai SDPA "beta", menyediakan `enable_gqa` dan `torch.nn.attention.bias` (`causal_lower_right`, `causal_upper_left`, `CausalBias`), dan docstring `nn.MultiheadAttention` kini menyebutnya implementasi acuan untuk pemahaman. transformers v5 memuat model dengan `sdpa` secara default dan menyediakan `set_attn_implementation`; konsekuensinya jebakan peta attention kosong (§0 butir 11).
5. **Visualisasi.** LLM Visualization berlisensi MIT (repo push terakhir 2026-08-10); Transformer Explainer aktif sampai pertengahan 2026; BertViz tidak merilis versi baru sejak Juni 2025. Tren yang dicatat pramuka S4 (dari pola attention ke fitur dan sirkuit) milik M41–M42.

## 7. Spesifikasi lab interaktif

Semua angka acuan ada di sidecar `research/data/R10-self-attention.json` (kunci disebut per lab). RNG: `IMG.rng(seed)` di JavaScript = `Rng(seed)` di `project/llm_mini/rng.py`. Untuk paritas bit-per-bit pakai `rng.normal()` satu per satu; `rng.randn(n)` mengembalikan `Float32Array` (dibulatkan ke float32), sedangkan replika Python mengembalikan float64.

### 7.1 `lab-qkv-kalkulator` — Kalkulator Q, K, V (2D)

- **Tujuan / yang harus disadari:** keluaran tiap token adalah campuran value token lain, dengan takaran yang ditentukan kecocokan query–key.
- **Data:** default = contoh §2.2 (kunci sidecar `contoh_qkv`): token "budi", "makan", "nasi"; Q, K, V 3 × 4 bilangan bulat. Tombol "tambah token" sampai 5 token (baris baru diisi nol); setiap sel bisa diedit (rentang −5…5, langkah 0,5).
- **Algoritma:**
```text
S = Q·Kᵀ                         (T×T)       langkah 1
S' = S / sqrt(d)  (toggle "skala")            langkah 2
if causal: S'[i][j] = -Inf untuk j > i        langkah 3
A[i] = softmax(S'[i])  (kurangi maks baris; bila semua -Inf → baris 0)   langkah 4
O = A·V                                        langkah 5
```
- **Kontrol:** toggle "causal mask" (default mati), toggle "bagi √d" (default hidup), slider "pengali Q" 0–10 (default 1; menunjukkan efek temperature), tombol "langkah berikut" untuk menampilkan langkah 1–5 berurutan.
- **Visual:** lima panel matriks berlabel (`Plot.matrix`), panel bobot sebagai heatmap dengan angka; klik baris i → panah dari setiap value \(v_j\) ke \(o_i\) dengan tebal ∝ \(A_{ij}\); kolom terakhir V (isi 1) diberi catatan "bobot berjumlah 1".
- **Vektor uji** (dari Python):
  1. default, tanpa mask: A baris 0 = [0,307196; 0,186324; 0,506480], O baris 0 = [0,614392; 0,372647; 1,012961; 1].
  2. default, causal: A baris 1 = [0,268941; 0,731059; 0], O baris 0 = [2; 0; 0; 1].
  3. Q = 0 (semua sel): setiap baris A = [⅓; ⅓; ⅓]; O baris 0 = [0,6667; 0,6667; 0,6667; 1].
  4. pengali Q = 10: A baris 0 = [0,006693; 0,000045; 0,993262] (hampir one-hot).
  5. 4 token causal (Q = [[1,0,0,1],[0,1,1,0],[1,1,0,0],[0,0,1,1]], K = [[1,1,0,0],[0,1,0,1],[1,0,1,0],[0,0,1,1]], V = I): A baris 2 = [0,4519; 0,2741; 0,2741; 0], baris 3 = [0,1425; 0,2350; 0,2350; 0,3875].
- **Kasus tepi:** baris ter-mask penuh tidak mungkin terjadi pada causal mask (diagonal sah); bila pengguna mematikan diagonal (opsi lanjutan), tampilkan "baris kosong → keluaran 0 (perilaku SDPA), softmax naif → NaN".

### 7.2 `lab-attention-arcs-3d` — Busur Attention GPT-2 (3D, aset nyata)

- **Tujuan / yang harus disadari:** head berbeda punya pola sangat berbeda, dan banyak di antaranya posisional (token sebelumnya, token pertama, diri sendiri).
- **Data — resep aset `gpt2-attn` (deliverable 3):**
  - Model `openai-community/gpt2` (MIT; 124.439.808 parameter), dimuat dengan `attn_implementation="eager"`, CPU, `torch.no_grad()`.
  - Input: `[50256] + tok(text)["input_ids"]` (`<|endoftext|>` sebagai BOS, mengikuti kebiasaan analisis interpretability; tampilkan sebagai "⟨awal⟩").
  - 16 kalimat (kunci sidecar `gpt2_attn_kalimat`; T termasuk BOS): koreferensi (14), ioi (15), induksi (16), nama-berulang (14), hari (10), angka (16), kesesuaian (13), kutip (16), kode (16), daftar (15), bahasa-mini (19), indonesia (19), ibukota (14), fakta (11), panjang (16), pengulangan-acak (14). Teks lengkap dan token hasil decode ada di sidecar. Dua kalimat Indonesia sengaja dimasukkan: "budi membeli buku . dia membaca buku itu ." menjadi 18 token GPT-2 (`'b','udi',' mem','bel','i',' bu','ku',…`), penghubung ke M06.
  - Simpan segitiga bawah saja: untuk tiap layer l, head h, baris i, kolom j ≤ i (urutan l → h → i → j), nilai `q = round(255·a)` sebagai uint8. Dekuantisasi `a ≈ q/255`; galat maks 1/510 = 0,00196; baris tidak lagi tepat berjumlah 1 (tampilkan apa adanya atau normalkan ulang untuk busur).
  - Ukuran: Σ 144·T(T+1)/2 = 278.208 byte; sebagai base64 di `assets/models/gpt2-attn.js` ±371 KB (anggaran 1,5 MB). Struktur: `VAI.assets['gpt2-attn'] = {version, model, revision, bos: true, layers: 12, heads: 12, quant: {type: 'uint8', scale: 1/255}, sentences: [{key, text, tokens, T, data: '<base64>'}]}` + `gpt2-attn.NOTICE.md` (model card GPT-2, lisensi MIT, tanggal, resep ini).
  - Indeks: offset kalimat; dalam kalimat `((l·12 + h)·T(T+1)/2) + i(i+1)/2 + j`.
- **Algoritma tampilan:** token berjajar di sumbu x (V3), busur dari token i ke j untuk \(A_{ij}\) > ambang; tinggi busur ∝ |i − j|, tebal dan opasitas ∝ bobot.
- **Kontrol:** pilih kalimat (16), layer 0–11, head 0–11 (atau "semua head": 12 warna), mode "dari token ini" (baris i) / "ke token ini" (kolom j; beri catatan "kolom tidak berjumlah 1"), ambang 0–0,5 (default 0,05), toggle tampilan 2D gaya BertViz (dua kolom token, garis antar-kolom).
- **Galeri head (tombol cepat, dengan label sumber):** 4.11 previous-token; 5.5 induction (kalimat induksi); 3.0 duplicate (nama-berulang); 8.6 S-inhibition dan 9.9 name mover (ioi); 10.7 copy suppression (ioi; tampilkan juga kontribusi −2,25 dari `ioi_dla`); 5.7 "token pertama" (label: pola terukur, terkait attention sink M17); 4.3 "kata benda sebelumnya?" (label: pengamatan, bukan peran terdokumentasi).
- **Vektor uji** (kunci `gpt2_vektor_uji`; nilai uint8 baris query, kolom 0…i):
  1. panjang, 4.11, i = 9 (' engineers'): `[0,0,0,0,0,0,0,0,255,0]` (→ ' tired').
  2. induksi, 5.5, i = 12 (' quick' kedua): `[8,0,0,232,1,0,0,0,0,13,0,0,0]` (→ ' brown').
  3. ioi, 9.9, i = 14 (' to' akhir): `[46,4,170,1,18,0,0,0,0,0,15,0,0,0,0]` (→ ' Mary').
  4. ioi, 8.6, i = 14: `[34,0,8,1,8,0,0,1,1,0,201,0,1,1,0]` (→ ' John' kedua).
  5. nama-berulang, 3.0, i = 10 (' Alice' kedua): `[25,224,0,0,0,1,0,0,0,0,5]`.
  6. pengulangan-acak, 5.5, i = 10 (' piano' kedua): `[8,1,0,2,244,0,0,0,0,0,1]` (→ ' cloud').
- **Kasus tepi:** token spasi di kalimat kode (`' '` tiga kali) harus terlihat (render "␣"); `\n` tampilkan "↵". Kalimat terpanjang T = 19.

### 7.3 `lab-akar-d` — Mengapa Dibagi Akar d (2D, simulasi)

- **Tujuan / yang harus disadari:** tanpa pembagi, softmax menjadi hampir one-hot dan gradien hilang.
- **Data:** sintetis di browser. `rng = IMG.rng(2017)` di-reset setiap kali \(d_k\) berubah; untuk tiap percobaan ambil q (\(d_k\) kali `rng.normal()`) lalu 16 key baris demi baris.
- **Algoritma:**
```text
untuk t in 1..200:
  q ~ N(0,1)^dk ; K ~ N(0,1)^(16×dk)
  s = K·q
  untuk mode in {mentah: s, skala: s/sqrt(dk)}:
     p = softmax(mode)
     H = -Σ p ln p ; pmax = max p ; J = diag(p) - p pᵀ ; Jn = sqrt(Σ J²)
rata-ratakan H, pmax, Jn; frac = proporsi pmax > 0,99; sd = simpangan baku semua s
```
  Biaya terbesar 200·16·1.024 ≈ 3,3 juta normal: ±0,1 detik di JS; boleh dihitung ulang saat slider dilepas.
- **Kontrol:** slider \(d_k\) ∈ {4, 8, 16, 32, 64, 128, 256, 512, 1.024} (skala log, default 64); toggle "tampilkan tanpa pembagi"; satu contoh percobaan ditampilkan sebagai batang 16 bobot.
- **Visual:** histogram skor (mentah vs skala, sumbu x tetap ±100 untuk mentah), batang entropy (garis putus ln 16), batang ‖J‖_F, angka "% baris jenuh".
- **Vektor uji** (kunci `akar_d.per_dk`): paritas `IMG.rng(2017)` lima normal pertama = 0,71617201131; 0,061789826125; −0,384444721827; 0,229256267386; −1,124299669028. \(d_k\) = 64: sd mentah 8,106, H mentah 0,3898, H skala 2,3370, frac mentah 0,31. \(d_k\) = 1.024: sd 32,223, H mentah 0,1250, pmax mentah 0,9493, Jn mentah 0,0714, frac 0,69; H skala 2,3656, Jn skala 0,3063, frac 0. Toleransi ±1e-3 (urutan penjumlahan float).
- **Kasus tepi:** \(d_k\) = 4 tanpa pembagi sudah 0,5% jenuh; jelaskan bahwa ‖J‖_F softmax seragam (0,2421) lebih kecil dari softmax "setengah yakin" (±0,30) sehingga pembaca tidak salah menyimpulkan "makin rata makin baik".

### 7.4 `lab-causal-mask` — Causal Mask & Kebocoran Masa Depan (2D)

- **Tujuan / yang harus disadari:** tanpa mask, model bisa menyontek token berikutnya: loss training turun di bawah batas yang mungkin, lalu runtuh saat generasi.
- **Data:** rantai Markov 3 token {a, b, c} dengan \(P\) = [[0,1; 0,6; 0,3], [0,5; 0,1; 0,4], [0,3; 0,3; 0,4]] (kunci `causal_markov`). Distribusi stasioner π = [0,304348; 0,326087; 0,369565]; entropy rate eksak \(H=-\sum_i\pi_i\sum_jP_{ij}\ln P_{ij}\) = 0,983321 nat/token: inilah loss terbaik yang **jujur**. (Mode lanjutan opsional: Bahasa Mini dengan `TXT.mini`, lantai 1,071977 nat/token, FOUNDATION-SPEC §4.)
- **Model:** "model jujur" memberi \(P(\cdot\mid x_t)\). Head penyontek dengan bobot \(w\) ke posisi t+1 (diagonal atas) mencampur: \(p = w\cdot\mathrm{onehot}(x_{t+1}) + (1-w)\,P(\cdot\mid x_t)\). Dengan mask, bobot ke t+1 dipaksa 0.
- **Algoritma (eksak, tanpa sampling):**
```text
loss_train(w) = -Σ_i π_i Σ_j P_ij · ln( w + (1-w)·P_ij )            (target = x_{t+1} = j)
loss_generasi(w) = -Σ_i π_i Σ_j P_ij · ln( w·[i==j] + (1-w)·P_ij )   (masa depan tak ada → bobot w jatuh ke diri sendiri)
```
  Plus tampilan barisan sampel 12 token (`IMG.rng(10)`) dengan matriks skor 12 × 12: sel di atas diagonal abu-abu (mask) atau berwarna (tanpa mask).
- **Kontrol:** toggle "causal mask" (default hidup); slider w 0–0,99 (aktif hanya bila mask mati); tombol "coba generasi".
- **Visual:** matriks skor dan bobot 12 × 12 (diagonal atas menyala saat menyontek); grafik loss vs w dengan garis horizontal "lantai jujur 0,983"; panel "generasi" menunjukkan loss melonjak.
- **Vektor uji:** loss_train(0) = 0,983321; (0,5) = 0,359445; (0,9) = 0,061698; (0,99) = 0,005993. loss_generasi(0,5) = 1,340105; (0,9) = 2,534839; (0,99) = 4,338246. Semua di bawah lantai jujur saat training, semua di atasnya saat generasi.
- **Kasus tepi:** w = 1 → loss_train 0 dan loss_generasi tak hingga (ln 0); batasi slider ke 0,99. Teks lab wajib menyebut "mask dipakai saat training, bukan hanya saat inferensi".

### 7.5 `lab-multihead-subruang` — Head Berbeda, Tugas Berbeda (2D, bobot rancangan tangan; deliverable 4)

- **Tujuan / yang harus disadari:** beberapa head memungkinkan beberapa jenis pencarian berjalan bersamaan; tiap head bekerja di subruangnya sendiri.
- **Data:** token {A, B, C, D}, panjang maks 6. Embedding tetap \(x_t\) = [onehot(token) (dimensi 0–3); onehot(posisi) (dimensi 4–9)], d = 10. Default barisan "A B C A B D"; pengguna bisa mengetik barisan sendiri (1–6 huruf A–D).
- **Bobot (W berbentuk (in = 10, out = 10), \(Q=XW_Q\); kolom 0–4 = head 1, kolom 5–9 = head 2; tanpa bias; \(W_O=I\)):**
  - Head 1 "token sebelumnya": \(W_Q[4+t,\ t-1]=\beta_1=16\) untuk t = 1…5; \(W_K[4+j,\ j]=1\) untuk j = 0…4; \(W_V[a,\ a]=1\) untuk token a = 0…3. Maka skor \(q_t\cdot k_j=\beta_1[j=t-1]\): dimensi head ke-(t−1) "dimiliki" bersama posisi query t dan posisi key t−1.
  - Head 2 "salinan paling awal dari token yang sama": \(W_Q[a,\ 5+a]=\beta_2=48\) dan \(W_Q[a,\ 9]=1\) untuk a = 0…3; \(W_K[a,\ 5+a]=1\); \(W_K[4+j,\ 9]=-\gamma j\) dengan \(\gamma=8\) untuk j = 0…5; \(W_V[4+j,\ 5+j]=1\) untuk j = 0…4. Skor \(=\beta_2[\text{token}_j=\text{token}_t]-\gamma j\).
- **Mengapa bekerja:** setelah dibagi \(\sqrt5\): head 1 memberi 7,155 untuk j = t−1 dan 0 untuk lainnya → bobot ≥ 0,996. Head 2: salinan lebih awal mengalahkan diri sendiri dengan margin \(\gamma(t-j)/\sqrt5\ge3{,}58\) dan mengalahkan token lain dengan margin \(\ge(\beta_2-4\gamma)/\sqrt5=7{,}16\); tanpa salinan, diri sendiri menang (\(48-8t>0\) untuk t ≤ 5). Konsekuensi yang harus dijelaskan: suku \(-\gamma j\) membuat head 2 memilih salinan **paling awal**, bukan yang terbaru. Keluaran head 1 = token sebelumnya (one-hot); keluaran head 2 = posisi salinan (one-hot posisi 0–4).
- **Algoritma:** MHA standar dengan causal mask (sama dengan `nn.MultiheadAttention(10, 2, bias=False)`; parameter 400 = \(4d^2\)).
- **Kontrol:** input barisan; slider β₁ (0–24), β₂ (0–64), γ (0–16) untuk melihat pola rusak; toggle "matikan head 1/2"; pilih baris t untuk melihat skor mentah, skor/√5, dan bobot.
- **Visual:** dua heatmap 6 × 6 berdampingan (warna per head), tabel skor yang bisa ditelusuri, keluaran Y dipisah dua blok berlabel ("token sebelumnya", "posisi salinan").
- **Vektor uji** (kunci `multihead_bobot.tests`):
  1. "ABCABD", head 1, baris 3: bobot [0,0008; 0,0008; 0,9977; 0,0008; 0; 0]; skor/√5 baris 3 = [0; 0; 7,1554; 0].
  2. "ABCABD", head 2, baris 3 (A kedua): skor mentah [48; −8; −16; 24] → /√5 [21,4663; −3,5777; −7,1554; 10,7331] → bobot [1; 0; 0; 0].
  3. "ABCABD", head 2, baris 5 (D, tanpa salinan): bobot [0,0272; 0,0008; 0; 0; 0; 0,9721].
  4. "AABB", head 2, baris 1: [0,9728; 0,0272; 0; 0]; baris 3: [0; 0; 0,9728; 0,0272].
  5. "DCBAD", head 2, baris 4: [1; 0; 0; 0; 0].
- **Kasus tepi:** barisan 1 huruf → kedua head melihat dirinya (bobot 1). β₂ < 4γ (mis. β₂ = 24, γ = 8) → token lain di posisi 0 menyaingi salinan: tunjukkan sebagai "rancangan rusak".

### 7.6 `lab-kompleksitas` — Biaya Kuadratik Attention (2D, kalkulator)

- **Tujuan / yang harus disadari:** memori dan FLOPs attention tumbuh kuadratik terhadap T; pada konteks panjang suku \(T^2\) mendominasi semua biaya lain.
- **Data:** rumus §2.7 (kunci `kompleksitas`). Byte per elemen: fp32 4, fp16/bf16 2, fp8 1.
- **Algoritma:**
```text
elemen = h · T²                         (per layer, per sekuens)
memori_attn = elemen · byte · B · L     (bila semua matriks disimpan, mis. training naif)
flops_layer = 8·T·d² + 4·T²·d
flops_rnn   = 4·T·d²   ; langkah_sekuensial: attention 1, RNN T
rasio = 4T²d / 8Td² = T / (2d)
```
- **Kontrol:** slider T (log, 16 … 1.048.576; default 1.024), d (64 … 8.192; default 768), h (1 … 128; default 12), L layer (1 … 128; default 12), B (1 … 64; default 1), presisi.
- **Visual:** grafik log-log memori vs T dengan penanda T = 1.024 / 8.192 / 131.072 / 1.048.576 dan garis pembanding "RAM laptop 16 GB", "GPU 80 GB"; batang bertumpuk FLOPs (proyeksi vs skor+campur vs RNN); angka T impas = 2d.
- **Vektor uji:** (T = 1.024, h = 1, fp16) → 2.097.152 byte; (8.192) → 134.217.728; (131.072) → 34.359.738.368; (1.048.576) → 2.199.023.255.552. FLOPs (T = 1.024, d = 768): proyeksi 4.831.838.208, skor+campur 3.221.225.472, RNN 2.415.919.104. (T = 8.192, d = 768): 38.654.705.664 / 206.158.430.208. T = 1.536, d = 768 → kedua suku 7.247.757.312 (impas). GPT-2 small, T = 1.024, h = 12, L = 12, fp16 → 301.989.888 byte (0,28 GiB).
- **Kasus tepi:** pada kombinasi slider ekstrem hasil melampaui 2⁵³ ≈ 9·10¹⁵ (maks 128 · (2²⁰)² · 4 · 64 · 128 ≈ 4,6·10¹⁸), sehingga bilangan bulat JS kehilangan presisi → hitung sebagai float dan tampilkan notasi ilmiah (atau pakai `BigInt` untuk tampilan byte persis). Catatan wajib: FlashAttention tidak menyimpan matriks (M17); angka ini untuk implementasi naif.

### 7.7 `lab-attention-belajar` — Attention Belajar Mencari (2D, training live; deliverable 7)

- **Tujuan / yang harus disadari:** peta attention terbentuk selama training; dan (mode kejutan) model yang benar tidak wajib menunjuk jawaban.
- **Konfigurasi A — "ambil label" (utama, kunci `belajar_A`):** kosakata kunci V = 8, label NL = 4, konteks L = 6 posisi + 1 posisi query, T = 7. Contoh: pilih 6 kunci berbeda (Fisher–Yates parsial: untuk i = 0…5, `j = rng.int(i, 7)`, tukar), label tiap posisi `rng.int(0, 3)`, posisi target `m = rng.int(0, 5)`; urutan tarikan persis itu. \(x_t\) = [onehot(kunci) (8); onehot(label) (4); onehot(posisi) (7)], d = 19; posisi query berisi kunci \(k_m\) dan posisinya saja (tanpa label). Target = label di posisi m.
- **Model:** satu head, \(d_\text{head}\) = 8: \(q=x_{6}W_Q\), \(K=XW_K\), \(V=XW_V\) (masing-masing 19 × 8), \(s=Kq/\sqrt8\) atas 7 posisi (query boleh melihat dirinya), \(a=\mathrm{softmax}(s)\), \(o=\sum a_jv_j\), logit \(z=oW_\text{out}+b\) (8 × 4 + 4), loss cross-entropy. 492 parameter.
- **Gradien manual (untuk JS; dicek identik dengan autograd, selisih ≤ 4·10⁻¹⁷):**
```text
dz = (softmax(z) - onehot(y)) / B ; dWout = oᵀ dz ; db = Σ dz ; do = dz Woutᵀ
da_j = v_j · do ; dV_j = a_j do ; ds = a ⊙ (da - Σ_j a_j da_j)
dq = (Σ_j ds_j k_j)/√8 ; dK_j = ds_j q /√8
dWQ = x_qᵀ dq ; dWK = Σ_j x_jᵀ dK_j ; dWV = Σ_j x_jᵀ dV_j
```
- **Training:** inisialisasi `IMG.rng(7)`: \(W_Q\), \(W_K\), \(W_V\) (baris demi baris), lalu \(W_\text{out}\), tiap entri `normal()·0,3`; b = 0. Data `IMG.rng(8)`, batch 32, Adam (lr 0,05; β 0,9 / 0,999; ε 1e-8; koreksi bias), 400 langkah. Probe tetap 4 contoh dari `IMG.rng(9)`; evaluasi 1.000 contoh `IMG.rng(123)`.
- **Hasil smoke test (`[smoke]`, numpy, 0,59 detik CPU):** loss langkah 1 = 1,4188; langkah 20 = 1,1845; langkah 50 = 0,0101; langkah 100 ke atas < 5·10⁻⁵ (tercetak 0,0). Probe 0 (kunci [1, 6, 2, 7, 0, 3], target posisi 1): bobot langkah 1 = [0,139; 0,145; 0,155; 0,121; 0,165; 0,140; 0,135] → langkah 50 = [0,003; **0,798**; 0,019; 0,018; 0,095; 0,006; 0,061] → langkah 400 = [0,001; **0,901**; 0,008; 0,006; 0,037; 0,001; 0,046]. Evaluasi: akurasi 1,0; bobot rata-rata ke posisi cocok 0,9365; ke dirinya sendiri 0,0181. Rekaman lengkap (41 titik × 4 probe) di sidecar: dipakai sebagai "rekaman run acuan" bila `LM.tiny`/NN belum mendukung training attention (FOUNDATION-SPEC §3.2 prioritas 2), dengan label "rekaman".
- **Konfigurasi B — "sebut posisi" (mode kejutan, kunci `belajar_B`):** tanpa label; \(x_t\) = [onehot(kunci) (8); onehot(posisi) (7)], d = 15; target = posisi m (6 kelas); 414 parameter; 300 langkah, lr dan seed sama. Hasil `[smoke]` (0,25 detik): akurasi evaluasi 1,0, loss 0,0017, tetapi **bobot rata-rata ke posisi yang cocok 0,0025**: probe 0 langkah 300 = [0,199; 0,003; 0,195; 0,202; 0,199; 0,201; 0,001]. Model membaca "posisi mana yang hilang" dari rata-rata value posisi lain. Teks lab: "Bobot attention menunjukkan cara model menghitung, bukan jawabannya."
- **Kontrol:** pilih A/B; tombol mulai/jeda/reset; slider lr (0,005–0,2; default 0,05); kecepatan (langkah per frame); pilih contoh probe.
- **Visual:** kurva loss; heatmap 7 kolom × langkah untuk probe terpilih (peta "terbentuk" dari kiri ke kanan); batang bobot saat ini dengan posisi target ditandai.
- **Vektor uji:** paritas data `IMG.rng(8)` contoh pertama A: kunci [1, 5, 3, 6, 2, 4], label [3, 0, 2, 0, 2, 0], m = 3 (target label 0). Paritas init `IMG.rng(7)`: \(W_Q[0][0..2]\) = 0,827811896; 0,339594336; −0,020415407. Loss awal A = 1,4188 (batch pertama `IMG.rng(8)`), B = 1,8073. Sesudah training A: akurasi probe 4/4 sejak langkah 50.
- **Kasus tepi:** lr 0,2 bisa berosilasi (belum diuji; tandai "eksperimen pembaca"). Bila hasil JS berbeda dari rekaman di digit ketiga, penyebab paling mungkin urutan penjumlahan float; bentuk kurva harus sama.

## 8. Spesifikasi gambar, diagram & storyboard video

Semua gambar digambar ulang sebagai SVG milik kursus; warna konsisten: query = biru, key = oranye, value = hijau, bobot = skala abu → ungu, mask = abu bergaris.

**G1 — Self-attention sebagai pencarian lunak.** Satu token query (biru, "makan") di kiri; enam kartu key–value di kanan (oranye label, hijau isi) untuk "budi makan nasi di rumah ."; garis dari query ke tiap key dengan angka skor; kolom bobot softmax (batang); di bawah, vektor keluaran sebagai campuran warna hijau dengan proporsi bobot. Inset kecil: "pencarian keras (one-hot) vs lunak (softmax)". Angka bobot boleh dari contoh §2.2 (baris makan: 0,2119 / 0,5761 / 0,2119) untuk tiga kartu pertama; tandai sisanya ilustratif. Diadaptasi dari gagasan "attention as differentiable lookup" (D2L §10.1, lihat R09) dan Vaswani §3.2.

**G2 — Diagram shape lengkap.** Alur vertikal dari `x (B, T, d)` → `qkv (B, T, 3d)` → tiga cabang `(B, T, d)` → reshape `(B, h, T, d_head)` → `S (B, h, T, T)` → mask → softmax → `O (B, h, T, d_head)` → merge `(B, T, d)` → `W_O` → `(B, T, d)`. Tiap kotak menampilkan contoh angka GPT-2 small (B = 1, T = 15, d = 768, h = 12, d_head = 64) dan jumlah parameter di sampingnya (1.771.776 untuk `c_attn`, 590.592 untuk `c_proj`). Sorot kotak `(B, h, T, T)` sebagai "satu-satunya tempat token bertukar informasi". Diadaptasi dari kode `GPT2Attention` (transformers 5.27.1) dan §3.3.

**G3 — Causal mask segitiga.** Matriks 6 × 6 untuk "budi makan nasi di rumah ." dengan sel di atas diagonal bergaris abu dan tulisan "−∞"; panel kanan sesudah softmax (sel ter-mask = 0, baris berjumlah 1). Panah keterangan: "baris 0 hanya melihat dirinya", "baris terakhir melihat semua". Inset: kalimat " it ... tired/wide" dengan bobot 0,922 yang sama. Sumber angka inset: §2.4.

**G4 — Multi-head: bagi, hitung, gabung.** Vektor d = 768 dipotong menjadi 12 pita warna (64 dimensi); tiap pita menjalankan attention sendiri (12 heatmap mini berpola berbeda: gunakan pola nyata dari aset `gpt2-attn` layer 4 atau 5, mis. 4.11 diagonal bawah, 5.7 kolom pertama); pita digabung kembali lalu masuk `W_O`. Catatan bawah: "parameter 4d² + 4d berapa pun h". Diadaptasi dari Vaswani Gambar 2 (kanan) dan 3Blue1Brown bab 6 (gagasan visual, bukan salinan).

**G5 — Sirkuit QK dan OV.** Residual stream digambar sebagai pita horizontal (posisi token di sumbu x). Sebuah head membaca dua posisi: jalur atas "QK" (\(x_iW_QW_K^\top x_j^\top\) → bobot, "ke mana melihat") dan jalur bawah "OV" (\(x_jW_VW_O\) → tulisan ke posisi i, "apa yang dipindahkan"). Contoh berangka di sisi kanan: head 9.9 (bobot 0,665 ke Mary, OV +2,13) vs head 10.7 (bobot 0,825, OV −2,25). Diadaptasi dari Elhage dkk. (2021) bagian "Splitting Attention Head terms into Query-Key and Output-Value Circuits".

**G6 — Encoder, decoder, cross-attention berdampingan.** Tiga panel: (a) encoder, matriks penuh T × T (dua arah); (b) decoder, segitiga bawah; (c) cross-attention, matriks \(T_\text{dec}\times T_\text{enc}\) persegi panjang, query dari decoder (biru), key/value dari encoder (oranye/hijau). Label contoh: "BERT", "GPT-2", "decoder Transformer 2017 / T5". Diadaptasi dari Vaswani Gambar 1 dan §3.2.3.

**G7 — Tabel kompleksitas.** Tabel 1 Vaswani (4 baris, 3 kolom) sebagai grafik bergaya, ditambah baris angka konkret untuk T = 8.192, d = 768: FLOPs skor+campur 2,06·10¹¹ vs proyeksi 3,87·10¹⁰; RNN 1,93·10¹⁰ dengan 8.192 langkah berurutan. Ikon jalur: graf penuh (attention, 1 lompatan), rantai (RNN, n lompatan), pohon (konvolusi dilatasi, log_k n). Sumber: Vaswani dkk. 2017 Tabel 1 + hitungan §2.7.

### Storyboard video kandidat `v-self-attention` (90–120 detik): "Satu langkah self-attention, angka demi angka"

Data: contoh §2.2 (kunci sidecar `contoh_qkv`). Gaya: animasi matriks bersih, tanpa narasi suara (teks di layar), dirender dari kode kursus.

| Adegan | Durasi | Visual | Teks di layar |
|---|---|---|---|
| 1 | 0:00–0:12 | tiga token "budi makan nasi" muncul, masing-masing vektor 4 angka | "Setiap token akan bertanya ke semua token." |
| 2 | 0:12–0:30 | vektor bercabang menjadi Q (biru), K (oranye), V (hijau); tabel Q, K, V | "Tiga proyeksi dari vektor yang sama: query, key, value." |
| 3 | 0:30–0:48 | sel demi sel \(QK^\top\) terisi: [1,0,2], [0,2,0], [1,1,1] | "Skor = dot product query dengan setiap key." |
| 4 | 0:48–1:00 | matriks dibagi 2 | "Bagi √d = 2 agar skor tidak terlalu besar." |
| 5 | 1:00–1:18 | softmax baris budi: 0,307 / 0,186 / 0,506; batang tumbuh | "Softmax: skor menjadi bobot yang berjumlah 1." |
| 6 | 1:18–1:36 | tiga value hijau dicampur menjadi keluaran [0,614; 0,373; 1,013; 1] | "Keluaran = rata-rata berbobot value." |
| 7 | 1:36–1:50 | sel di atas diagonal menjadi abu "−∞"; baris budi menjadi [1,0,0] | "Causal mask: token tidak boleh melihat masa depan." |
| 8 | 1:50–2:00 | ringkasan rumus softmax(QKᵀ/√d)V | "Itu satu langkah self-attention." |

## 9. Kesalahan umum, miskonsepsi & tips debugging

### 9.1 Miskonsepsi (lima wajib dari spesifikasi, plus tambahan)

| Miskonsepsi | Yang benar | Bukti untuk halaman |
|---|---|---|
| "Bobot attention menunjukkan token mana yang penting bagi jawaban." | Bobot = ke mana head melihat; kontribusi bergantung juga pada value dan \(W_O\); prediksi bisa invarian terhadap distribusi attention | head 10.7: bobot 0,825 ke Mary, kontribusi −2,25 (§2.8); Jain & Wallace 2019; konfigurasi B lab belajar (bobot ke jawaban 0,0025) |
| "Multi-head adalah beberapa salinan attention yang sama." | Tiap head punya \(W_Q,W_K,W_V\) sendiri dan subruang sendiri; pola terukur berbeda jauh | skor head §5.4 (4.11 vs 5.5 vs 5.7); `lab-multihead-subruang` |
| "Self-attention sudah tahu urutan kata." | Tanpa informasi posisi ia ekuivarian permutasi | cek numerik 1,8·10⁻¹⁵ (§2.7); nuansa Haviv dkk. 2022 untuk model kausal |
| "Causal mask hanya dipakai saat inferensi." | Paling penting saat training paralel; tanpa mask loss turun palsu | `lab-causal-mask`: loss 0,006 (w = 0,99) di bawah lantai 0,983, lalu 4,34 saat generasi |
| "Transformer hampir seluruhnya attention." | FFN ±2/3 parameter blok klasik, lebih besar pada model modern | GPT-2 66,63%, Qwen3-8B 78,3% |
| "√d_k membuat bobot berjumlah 1." | Softmax yang menormalkan; √d_k mengatur ketajaman | §2.3 |
| "Lebih banyak head = lebih banyak parameter." | \(4d^2+4d\) tetap; yang naik memori matriks attention | `nn.MultiheadAttention(16, h)` = 1.088 untuk semua h |
| "Head yang menunjuk kata benda dari ' it' adalah head koreferensi." | Satu contoh bukan bukti; butuh banyak contoh dan intervensi | head 4.3 pada " are" → " keys", kalimat pasif (§2.10) |

### 9.2 Tips debugging (aturan praktis, terverifikasi di torch 2.16.0)

1. **NaN di keluaran attention:** cari baris ter-mask penuh (padding kiri, `diagonal=-1`, `key_padding_mask` semua True). SDPA langsung → 0; softmax manual, MHA jalur cepat, dan MHA training dengan `need_weights=True` (default) → NaN.
2. **Hasil "terlalu bagus" saat training, sampah saat generasi:** mask terlupa atau konvensi terbalik. Uji kausalitas: ubah token terakhir, pastikan keluaran posisi sebelumnya tidak berubah (selisih harus 0,0 seperti §4.3).
3. **Mask terbalik:** di MHA `True` = dilarang, di SDPA `True` = boleh. Gejala: baris 0 melihat semua token kecuali dirinya (§4.2).
4. **`is_causal=True` di MHA tanpa efek:** cek apakah model di `eval()` + `no_grad`; hint diabaikan tanpa `attn_mask`.
5. **Shape salah tanpa error:** `nn.MultiheadAttention` default `batch_first=False`. Bila B = T, kesalahan tidak terdeteksi.
6. **`view` gagal sesudah `transpose`:** pakai `.contiguous().view(...)` atau `.reshape(...)` (pesan error "view size is not compatible with input tensor's size and stride", FACTS-RISET M02).
7. **Peta attention kosong dari transformers:** muat dengan `attn_implementation="eager"`; BertViz menampilkan error `stack expects a non-empty TensorList`.
8. **Dropout aktif saat evaluasi:** `F.scaled_dot_product_attention(dropout_p=0.1)` tetap dropout di `eval()`; pakai `dropout_p=self.dropout if self.training else 0.0`.
9. **Selisih kecil antara implementasi:** float32 ±1e-7 normal; untuk vektor uji presisi pakai float64 (±1e-16).
10. **KV cache dengan `is_causal=True` dan L < S:** mask rata kiri atas membuat query terakhir hanya melihat key awal; pakai `causal_lower_right` atau tanpa mask untuk satu query (M17).

## 10. Bank soal kuis

Indeks jawaban 0-based. Soal hitungan: 1, 2, 4, 5, 6, 10, 11.

1. Query \(q=[1,2,0,1]\), key \(k=[2,0,1,2]\), \(d_k=4\). Berapa skor sesudah dibagi \(\sqrt{d_k}\)?
   - Opsi: (0) 4 · (1) 2 · (2) 1 · (3) 8
   - Jawaban: **1**. \(q\cdot k=2+0+0+2=4\); \(4/\sqrt4=2\).
2. Berapa parameter `nn.MultiheadAttention(512, 8)` dengan bias?
   - Opsi: (0) 1.050.624 · (1) 8.404.992 · (2) 131.328 · (3) 2.099.200
   - Jawaban: **0**. \(4\cdot512^2+4\cdot512=1.048.576+2.048\). Jumlah head tidak memengaruhi hitungan.
3. d tetap 768, jumlah head dinaikkan dari 12 ke 24. Apa yang berubah?
   - Opsi: (0) parameter attention berlipat dua · (1) \(d_\text{head}\) turun dari 64 ke 32, parameter tetap, jumlah matriks attention berlipat dua · (2) FLOPs proyeksi berlipat dua · (3) attention tidak bisa lagi kausal
   - Jawaban: **1**. \(4d^2\) tidak bergantung pada h; yang bertambah adalah \(h\cdot T^2\) bobot yang harus dihitung atau disimpan.
4. Satu matriks attention fp16 untuk T = 4.096 (satu head, satu sekuens) butuh berapa memori?
   - Opsi: (0) 8 MiB · (1) 16 MiB · (2) 32 MiB · (3) 64 MiB
   - Jawaban: **2**. \(4.096^2\times2=33.554.432\) byte = 32 MiB.
5. Skor yang sudah diskala untuk dua key adalah \([0,\ \ln3]\); value \(v_1=[4,0]\), \(v_2=[0,4]\). Berapa keluarannya?
   - Opsi: (0) [2, 2] · (1) [1, 3] · (2) [3, 1] · (3) [0, 4]
   - Jawaban: **1**. Softmax → \([1/4,\ 3/4]\); keluaran \(0{,}25\cdot[4,0]+0{,}75\cdot[0,4]=[1,3]\).
6. Komponen q dan k bebas, mean 0, varians 1, \(d_k=256\). Berapa simpangan baku \(q\cdot k\) **tanpa** pembagi?
   - Opsi: (0) 1 · (1) 16 · (2) 256 · (3) 0,0625
   - Jawaban: **1**. Varians \(d_k=256\), simpangan baku \(\sqrt{256}=16\); sesudah dibagi 16 menjadi 1.
7. Mask `m = torch.tril(torch.ones(T, T, dtype=torch.bool))` yang benar untuk `F.scaled_dot_product_attention` dipakai apa adanya sebagai `attn_mask` di `nn.MultiheadAttention`. Apa akibatnya?
   - Opsi: (0) hasil sama · (1) MHA melempar error tipe · (2) artinya terbalik: token hanya boleh melihat masa depan, dan baris terakhir ter-mask penuh · (3) MHA mengabaikan mask boolean
   - Jawaban: **2**. Di MHA `True` = dilarang; segitiga bawah termasuk diagonal menjadi terlarang, baris terakhir seluruhnya `True`.
8. Self-attention tanpa informasi posisi dan tanpa mask memproses "budi makan nasi" dan "nasi makan budi". Bagaimana keluaran untuk token "makan"?
   - Opsi: (0) identik · (1) berbeda karena urutan berubah · (2) nol · (3) tidak terdefinisi
   - Jawaban: **0**. Self-attention ekuivarian permutasi: \(\mathrm{SA}(PX)=P\,\mathrm{SA}(X)\); "makan" melihat himpunan token yang sama.
9. Pada prompt IOI, head 10.7 GPT-2 memberi bobot 0,825 ke " Mary" tetapi kontribusi langsungnya ke logit(Mary) − logit(John) adalah −2,25. Kesimpulan yang tepat?
   - Opsi: (0) bobot attention salah dihitung · (1) head melihat Mary tetapi sirkuit OV-nya menulis arah yang menekan Mary; bobot tidak menunjukkan tanda kontribusi · (2) Mary tidak penting bagi model · (3) head 10.7 rusak dan harus dipangkas
   - Jawaban: **1**. QK menentukan ke mana melihat, OV menentukan apa yang ditulis; head ini dikenal sebagai copy suppression (McDougall dkk. 2023).
10. Untuk d = 1.024, pada T berapa FLOPs skor + campur (\(4T^2d\)) sama dengan FLOPs proyeksi (\(8Td^2\))?
    - Opsi: (0) 512 · (1) 1.024 · (2) 2.048 · (3) 4.096
    - Jawaban: **2**. \(4T^2d=8Td^2\Leftrightarrow T=2d=2.048\).
11. Cross-attention: query dari decoder (T_dec = 5), key/value dari encoder (T_enc = 8), h = 4, batch B. Shape bobot attention per head?
    - Opsi: (0) (B, 4, 8, 8) · (1) (B, 4, 5, 5) · (2) (B, 4, 5, 8) · (3) (B, 4, 8, 5)
    - Jawaban: **2**. Baris = query (5), kolom = key (8); matriks cross-attention tidak persegi.
12. Mengapa causal mask wajib saat training language model?
    - Opsi: (0) supaya training lebih cepat · (1) semua posisi diprediksi paralel; tanpa mask posisi t bisa menyalin token t+1 sehingga loss turun palsu · (2) supaya softmax stabil · (3) hanya untuk menghemat memori
    - Jawaban: **1**. Di `lab-causal-mask`, head penyontek w = 0,99 memberi loss 0,006, jauh di bawah lantai jujur 0,983, lalu 4,34 saat generasi.

## 11. Latihan & rancangan kode pendamping

### 11.1 Latihan

1. **Hitung tangan, lalu cek.** Ganti V contoh §2.2 menjadi identitas 3 × 3 (tambah kolom nol). Tunjukkan bahwa keluaran sama dengan matriks bobot A. Jalankan `code/attention_dari_nol.py` dengan matriks itu. Pertanyaan: mengapa "V = I" adalah cara cepat membaca bobot dari fungsi yang hanya mengembalikan keluaran (trik yang juga dipakai di §4.1 untuk `is_causal` dengan L ≠ S)?
2. **Cari previous-token head sendiri.** Dengan `code/ekstrak_attention_gpt2.py`, hitung rata-rata \(A_{l,h}[t, t-1]\) atas semua posisi t ≥ 2 untuk kalimat "panjang". Bandingkan peringkatnya dengan skor acuan di §5.4 (4.11 = 0,983 pada barisan acak). Diskusikan mengapa angka pada kalimat alami bisa berbeda dari angka pada token acak.
3. **Padding mask.** Tambahkan argumen `key_padding_mask (B, T)` ke `CausalSelfAttention`, gabungkan dengan mask kausal (pakai jalur SDPA dengan `attn_mask` boolean konvensi SDPA). Uji: batch dua kalimat panjang 5 dan 3 (dipadding ke 5) harus memberi keluaran yang sama untuk token asli dengan menjalankan tiap kalimat sendirian (toleransi 1e-6). Catat apa yang terjadi pada posisi padding.

### 11.2 Rancangan berkas

**`code/attention_dari_nol.py`** — `[dijalankan]` wajib.
- Tujuan: tiga implementasi (loop, matriks, SDPA) + contoh §2.2.
- Antarmuka: `attn_loop(Q, K, V, causal=False)`, `attn_mat(Q, K, V, causal=False)`, `attn_sdpa(Q, K, V, causal=False)`; `main()` mencetak contoh §2.2 (skor, bobot, keluaran, dengan dan tanpa mask) lalu tabel selisih untuk float32/float64.
- Keluaran yang diharapkan: bobot baris budi `[0.3072, 0.1863, 0.5065]`, selisih float32 ≤ 2,4·10⁻⁷, float64 ≤ 2,8·10⁻¹⁶ (persis seperti §4.1), dan demonstrasi baris ter-mask penuh: softmax manual NaN vs SDPA 0.
- Waktu < 2 detik CPU.

**`code/multihead.py`** — `[dijalankan]`.
- Tujuan: `MyMHA` (§4.2) identik dengan `nn.MultiheadAttention` setelah bobot disalin; tabel parameter untuk beberapa (d, h); demonstrasi jebakan `is_causal` (eval vs train) dan mask terbalik; memuat bobot rancangan tangan `lab-multihead-subruang` dari sidecar dan mencetak vektor uji §7.5.
- Keluaran yang diharapkan: selisih ≤ 1,5·10⁻⁷; 1.088 parameter untuk d = 16 di semua h; pesan `RuntimeError: Need attn_mask if specifying the is_causal hint...` pada mode training; selisih 0,0 (diabaikan) pada mode eval.

**`code/ekstrak_attention_gpt2.py`** — `[dijalankan]` (logika inti dijalankan riset ini; berkas final dijalankan builder).
- Tujuan: inferensi CPU GPT-2 small → `assets/models/gpt2-attn.js` + `NOTICE.md`.
- Antarmuka: `python code/ekstrak_attention_gpt2.py --out assets/models/gpt2-attn.js [--check]`. Kalimat diambil dari daftar 16 kalimat §7.2 (salin dari sidecar `gpt2_attn_kalimat`, jangan diubah agar vektor uji berlaku). `--check` mencetak 6 vektor uji §7.2 dan membandingkan dengan sidecar.
- Langkah: muat tokenizer + model (`attn_implementation="eager"`, `HF_HOME` proyek; unduhan pertama ±548 MB, 34 detik pada jaringan saat riset) → untuk tiap kalimat: ids `[50256] + ids`, forward `output_attentions=True`, `torch.stack(...)[:, 0]` → ambil segitiga bawah → uint8 → base64 → tulis JS.
- Keluaran yang diharapkan: total 278.208 byte uint8; berkas JS ±371 KB; waktu ±10 detik CPU.

**`project/llm_mini/attention.py`** — `[smoke]` (benang merah; dipakai M12/M13).

```python
"""Multi-head causal self-attention untuk llm_mini (pemilik: M10)."""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class CausalSelfAttention(nn.Module):
    """(B, T, C) -> (B, T, C). config butuh: n_embd, n_head, dropout, bias."""

    def __init__(self, config):
        super().__init__()
        assert config.n_embd % config.n_head == 0, "n_embd harus habis dibagi n_head"
        self.n_head, self.n_embd = config.n_head, config.n_embd
        self.c_attn = nn.Linear(config.n_embd, 3 * config.n_embd, bias=config.bias)  # W_Q | W_K | W_V
        self.c_proj = nn.Linear(config.n_embd, config.n_embd, bias=config.bias)      # W_O
        self.attn_dropout = nn.Dropout(config.dropout)
        self.resid_dropout = nn.Dropout(config.dropout)
        self.dropout = config.dropout

    def forward(self, x, return_attn: bool = False):
        B, T, C = x.shape
        q, k, v = self.c_attn(x).split(self.n_embd, dim=2)                      # 3 × (B, T, C)
        hs = C // self.n_head
        q, k, v = (t.view(B, T, self.n_head, hs).transpose(1, 2) for t in (q, k, v))  # (B, h, T, hs)
        if return_attn:                                   # jalur eksplisit: untuk lab dan interpretability
            att = (q @ k.transpose(-2, -1)) / math.sqrt(hs)                      # (B, h, T, T)
            mask = torch.tril(torch.ones(T, T, dtype=torch.bool, device=x.device))
            att = att.masked_fill(~mask, float("-inf")).softmax(dim=-1)
            y = self.attn_dropout(att) @ v
        else:                                             # jalur cepat
            att = None
            y = F.scaled_dot_product_attention(
                q, k, v, attn_mask=None,
                dropout_p=self.dropout if self.training else 0.0, is_causal=True)
        y = y.transpose(1, 2).contiguous().view(B, T, C)                         # gabung head
        y = self.resid_dropout(self.c_proj(y))
        return (y, att) if return_attn else y
```
Uji smoke (`project/tests/test_attention.py` yang disarankan): shape `(2, 10, 64)` dan bobot `(2, 4, 10, 10)`; jalur cepat vs eksplisit ≤ 1e-6; 16.640 parameter untuk C = 64; kausalitas (mengubah token terakhir tidak mengubah posisi 0–8, selisih 0,0); backward berjalan. Semua lolos pada riset ini (§4.3). Catatan antarmuka: nama `c_attn`/`c_proj` sengaja sama dengan GPT-2 supaya M13 bisa memuat bobot GPT-2 (dengan transpose karena `Conv1D` menyimpan (in, out)). Bila orchestrator menulis stub dengan nama lain di Fase 0B, stub yang menang.

## 12. Video YouTube terverifikasi

Semua lolos `node tools/yt-verify.mjs` pada 24 Des 2026 (`ok: true`, dapat disematkan). Transkrip tidak terbaca (YouTube meminta PO token), sehingga bukti diambil dari judul, deskripsi, dan chapter resmi.

| ID | Judul persis | Kanal | Durasi | Tanggal | Bahasa | Bagian | Alasan cocok | Bukti |
|---|---|---|---|---|---|---|---|---|
| `eMlx5fFNoYc` | Attention in transformers, step-by-step \| Deep Learning Chapter 6 | 3Blue1Brown | 26:09 | 2024-04-07 | Inggris | `s-qkv`, `s-mask`, `s-multihead`, `s-cross`, `s-sirkuit` | visual terbaik untuk pola attention, masking, hitung parameter, cross-attention, multi-head, dan pandangan value–output sebagai satu peta low-rank | chapter 4:29 The attention pattern, 11:08 Masking, 15:44 Counting parameters, 18:21 Cross-attention, 19:19 Multiple heads, 22:16 The output matrix; deskripsi menyebut Transformer Circuits |
| `kCc8FmEb1nY` | Let's build GPT: from scratch, in code, spelled out. | Andrej Karpathy | 1:56:20 | 2023-01-17 | Inggris | `s-implementasi`, `s-skala`, `s-cross` | dari rata-rata dengan loop ke perkalian matriks ke self-attention dan multi-head, persis alur `s-implementasi` | chapter 42:13 version 1 (for loops), 47:11 matrix multiply as weighted aggregation, 1:02:00 version 4: self-attention, 1:12:46 attention operates over sets, 1:15:39 attention vs self-attention vs cross-attention, 1:16:56 why divide by sqrt(head_size), 1:21:59 multi-headed; ralat penulis di deskripsi: 57:00 ("tokens from the _future_ cannot communicate") dan 1:20:05 (normalisasi harus memakai head_size, bukan C) |
| `UPtG_38Oq8o` | The math behind Attention: Keys, Queries, and Values matrices | Luis Serrano Academy | 36:16 | 2023-08-31 | Inggris | `s-qkv` | intuisi geometris matriks Q, K, V untuk pemula | chapter 20:46 The Keys and Queries Matrices, 25:02 The Values Matrix, 28:41 Self and Multi-head attention |
| `bQ5BoolX9Ag` | Decoder-Only Transformers, ChatGPTs specific Transformer, Clearly Explained!!! | StatQuest with Josh Starmer | 36:44 | 2023-08-27 | Inggris | `s-mask` | masked self-attention langkah demi langkah dengan angka | chapter 10:10 Masked Self-Attention, an Autoregressive method; 28:46 Masked Self-Attention while generating the output |
| `yGTUuEx3GkA` | Rasa Algorithm Whiteboard - Transformers & Attention 1: Self Attention | Rasa | 14:32 | 2020-04-20 | Inggris | `s-dari-rnn`, `s-qkv` | penjelasan papan tulis singkat tentang self-attention tanpa bobot terlatih | judul (tanpa chapter) |
| `KJtZARuO3JY` | Visualizing transformers and attention \| Talk for TNG Big Tech Day '24 | Grant Sanderson | 57:44 | 2024-11-20 | Inggris | pengayaan | ceramah panjang tentang visualisasi attention oleh pembuat video 3Blue1Brown | judul (tanpa chapter) |

Terverifikasi tetapi tidak dipilih: `OxCpWwDCDFQ` "The Attention Mechanism in Large Language Models" (Luis Serrano Academy, 21:01, 2023-07-25; lebih konseptual, tumpang tindih dengan `UPtG_38Oq8o`) dan `zxQyTK8quyY` "Transformer Neural Networks, ChatGPT's foundation, Clearly Explained!!!" (StatQuest, 36:15, 2023-07-23; seluruh Transformer, cocok untuk M12/M14). Tidak ada video berbahasa Indonesia yang dicari pada riset ini.

Untuk video kandidat milik kursus `v-self-attention`, storyboard di §8.

## 13. Referensi

**Paper**
- Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., Kaiser, Ł., Polosukhin, I. (2017). *Attention Is All You Need*. NeurIPS 2017 (per R01). https://arxiv.org/abs/1706.03762 [dicek: HTML v7, §2, §3.2, §4 Tabel 1, §6 Tabel 3]
- Cheng, J., Dong, L., Lapata, M. (2016). *Long Short-Term Memory-Networks for Machine Reading*. EMNLP 2016. https://arxiv.org/abs/1601.06733 (dicek R09)
- Lin, Z., dkk. (2017). *A Structured Self-attentive Sentence Embedding*. ICLR 2017. https://arxiv.org/abs/1703.03130 [dicek: abstrak + komentar]
- Britz, D., Goldie, A., Luong, M.-T., Le, Q. (2017). *Massive Exploration of Neural Machine Translation Architectures*. https://arxiv.org/abs/1703.03906 [dicek: abstrak]
- Elhage, N., dkk. (2021). *A Mathematical Framework for Transformer Circuits*. Transformer Circuits Thread. https://transformer-circuits.pub/2021/framework/index.html [dicek]
- Clark, K., Khandelwal, U., Levy, O., Manning, C. D. (2019). *What Does BERT Look At? An Analysis of BERT's Attention*. BlackBoxNLP 2019. https://arxiv.org/abs/1906.04341 [dicek: abstrak]
- Voita, E., Talbot, D., Moiseev, F., Sennrich, R., Titov, I. (2019). *Analyzing Multi-Head Self-Attention: Specialized Heads Do the Heavy Lifting, the Rest Can Be Pruned*. ACL 2019. https://arxiv.org/abs/1905.09418 [dicek: abstrak]
- Michel, P., Levy, O., Neubig, G. (2019). *Are Sixteen Heads Really Better than One?* NeurIPS 2019. https://arxiv.org/abs/1905.10650 [dicek: abstrak]
- Jain, S., Wallace, B. C. (2019). *Attention is not Explanation*. NAACL 2019. https://arxiv.org/abs/1902.10186 [dicek: abstrak]
- Wiegreffe, S., Pinter, Y. (2019). *Attention is not not Explanation*. EMNLP 2019. https://arxiv.org/abs/1908.04626 [dicek: abstrak]
- Vig, J. (2019). *A Multiscale Visualization of Attention in the Transformer Model*. ACL 2019 System Demonstrations. https://arxiv.org/abs/1906.05714 [dicek: abstrak]
- Kobayashi, G., Kuribayashi, T., Yokoi, S., Inui, K. (2020). *Attention is Not Only a Weight: Analyzing Transformers with Vector Norms*. EMNLP 2020. https://arxiv.org/abs/2004.10102 [dicek: abstrak]
- Abnar, S., Zuidema, W. (2020). *Quantifying Attention Flow in Transformers*. https://arxiv.org/abs/2005.00928 [dicek: abstrak]
- Haviv, A., Ram, O., Press, O., Izsak, P., Levy, O. (2022). *Transformer Language Models without Positional Encodings Still Learn Positional Information*. Findings of EMNLP 2022. https://arxiv.org/abs/2203.16634 [dicek: abstrak + HTML v2; kutipan "predecessors" ada di isi paper, bukan di abstrak]
- Olsson, C., dkk. (2022). *In-context Learning and Induction Heads*. https://arxiv.org/abs/2209.11895 [dicek: abstrak]
- Wang, K., Variengien, A., Conmy, A., Shlegeris, B., Steinhardt, J. (2022). *Interpretability in the Wild: a Circuit for Indirect Object Identification in GPT-2 small*. https://arxiv.org/abs/2211.00593 [dicek: abstrak + HTML §3, App. C, D, F, H]
- McDougall, C., Conmy, A., Rushing, C., McGrath, T., Nanda, N. (2023). *Copy Suppression: Comprehensively Understanding an Attention Head*. https://arxiv.org/abs/2310.04625 [dicek: abstrak]
- Qiu, Z., dkk. (2025). *Gated Attention for Large Language Models: Non-linearity, Sparsity, and Attention-Sink-Free*. https://arxiv.org/abs/2505.06708 [dicek: abstrak]

**Dokumentasi dan repositori**
- PyTorch `torch.nn.functional.scaled_dot_product_attention`: https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html [dicek: HTTP 200 + docstring 2.16.0]
- PyTorch `torch.nn.MultiheadAttention`: https://docs.pytorch.org/docs/stable/generated/torch.nn.MultiheadAttention.html [dicek]
- PyTorch `torch.tril`: https://docs.pytorch.org/docs/stable/generated/torch.tril.html [dicek]
- PyTorch `torch.Tensor.masked_fill`: https://docs.pytorch.org/docs/stable/generated/torch.Tensor.masked_fill.html [dicek]
- PyTorch `torch.nn.attention.bias`: https://docs.pytorch.org/docs/stable/nn.attention.bias.html [dicek]
- BertViz: https://github.com/jessevig/bertviz [dicek: GitHub API] · https://pypi.org/project/bertviz/ (versi terpasang 1.4.1)
- Transformer Explainer: https://poloclub.github.io/transformer-explainer/ · repo https://github.com/poloclub/transformer-explainer [dicek: GitHub API]
- LLM Visualization: https://bbycroft.net/llm · repo https://github.com/bbycroft/llm-viz [dicek: GitHub API]
- CircuitsVis: https://github.com/TransformerLensOrg/CircuitsVis [dicek: GitHub API]
- GPT-2 small: https://huggingface.co/openai-community/gpt2 [dicek: unduhan config.json dan model.safetensors, revisi 607a30d]
- Qwen3.5-0.8B: https://huggingface.co/Qwen/Qwen3.5-0.8B [dicek: API createdAt + config cache]
- Alammar, J. *The Illustrated Transformer*: https://jalammar.github.io/illustrated-transformer/ [dicek: halaman terbuka]

**Cara membaca 4 paper terpenting**
- **Vaswani dkk. 2017.** Untuk modul ini cukup §3.2 (persamaan 1, catatan kaki 4 tentang varians, multi-head, tiga pemakaian attention) dan §4 (Tabel 1). Lalu Tabel 3 baris A dan B untuk bukti jumlah head dan \(d_k\). Abaikan dulu detail training (§5) dan hasil terjemahan (§6.1); itu milik M09/M14. Perhatikan bahasa hati-hati paper ("We suspect", "could yield more interpretable models").
- **Elhage dkk. 2021.** Baca ringkasan "Key findings", bagian "High-Level Architecture" (residual stream), lalu "Splitting Attention Head terms into Query-Key and Output-Value Circuits". Lewati model attention-only dua layer dulu; induction head kembali di M41. Ingat konvensi vektor kolom (\(W_Q^TW_K\), \(W_OW_V\)) berbeda dari PyTorch.
- **Wang dkk. 2022 (IOI).** Baca Gambar 2 dan §3 untuk daftar kelas head, lalu Appendix C, D, H untuk head duplicate, previous-token, induction. Pahami bahwa klaim peran datang dari **path patching** (intervensi), bukan dari pola attention saja: tepat pelajaran `s-membaca-peta`.
- **Jain & Wallace 2019 + Wiegreffe & Pinter 2019.** Baca berpasangan: abstrak dan bagian eksperimen utama masing-masing. Fokus pada definisi "explanation" yang dipakai tiap paper; kedua paper menguji model RNN + attention, bukan Transformer besar, jadi kesimpulannya diterapkan ke Transformer dengan hati-hati.

## 14. Glosarium modul

- **Self-attention**: attention di mana query, key, dan value berasal dari barisan yang sama; setiap posisi menghitung rata-rata berbobot dari representasi semua posisi (atau posisi sebelumnya bila kausal).
- **Query**: vektor \(q_i=x_iW_Q\) yang mewakili "apa yang dicari" oleh posisi i; dibandingkan dengan semua key lewat dot product.
- **Key**: vektor \(k_j=x_jW_K\) yang mewakili "label" posisi j; kecocokannya dengan query menentukan bobot.
- **Value**: vektor \(v_j=x_jW_V\) yang berisi informasi yang benar-benar diambil dari posisi j bila posisi itu diperhatikan.
- **Scaled dot-product attention**: \(\mathrm{softmax}(QK^\top/\sqrt{d_k})V\); dot product dibagi \(\sqrt{d_k}\) agar varians skor tetap ±1 dan softmax tidak jenuh.
- **Attention weight**: entri \(A_{ij}\) hasil softmax skor; nonnegatif, berjumlah 1 per query; menunjukkan takaran value j dalam keluaran i, bukan kepentingan kausal.
- **Attention head**: satu set \(W_Q, W_K, W_V\) (dan potongan \(W_O\)-nya) yang menjalankan scaled dot-product attention di subruang berdimensi \(d_\text{head}\).
- **Multi-head attention**: h head paralel yang keluarannya digabung lalu diproyeksikan \(W_O\); parameter \(4d^2+4d\) berapa pun h.
- **Causal mask**: mask segitiga bawah yang memberi \(-\infty\) pada skor ke posisi masa depan sebelum softmax; wajib saat training language model autoregresif.
- **Cross-attention**: attention dengan query dari satu barisan (mis. decoder) dan key/value dari barisan lain (mis. keluaran encoder atau token gambar); matriks bobotnya tidak harus persegi.
- **Permutation equivariance**: sifat \(f(PX)=Pf(X)\): mengacak urutan input hanya mengacak urutan keluaran; dimiliki self-attention tanpa posisi dan tanpa mask.
- **QK circuit**: bagian head yang menentukan pola attention, \(W_{QK}=W_QW_K^\top\) (konvensi baris) berukuran \(d\times d\) ber-rank ≤ \(d_\text{head}\): "ke mana melihat".
- **OV circuit**: bagian head yang menentukan apa yang ditulis ke residual stream dari posisi yang diperhatikan, \(W_{OV}=W_VW_O^{(h)}\): "apa yang disalin atau ditekan".
- **Attention map**: matriks bobot \(A\) satu head pada satu layer untuk satu input, biasa digambar sebagai heatmap atau busur; petunjuk untuk hipotesis, bukan bukti.

Istilah tambahan yang dipakai tetapi tidak dimiliki modul lain menurut `OWNERSHIP.md` (definisi singkat di halaman ini):
- **Padding mask (key padding mask)**: mask yang mencegah query memperhatikan token padding di batch.
- **Previous-token head**: head yang hampir selalu memperhatikan token tepat sebelumnya (GPT-2: 4.11).
- **Duplicate-token head**: head yang memperhatikan kemunculan sebelumnya dari token yang sama (GPT-2: 3.0, 0.1).

Istilah yang dipakai tetapi dimiliki modul lain (cukup ditaut): Attention, Seq2seq, Encoder–decoder (M09); Residual stream, LayerNorm, FFN (M12); Attention sink, FlashAttention, Grouped-query attention, KV head (M17); Linear attention (M18); induction head dan activation patching (M41).

## 15. Catatan ketidakpastian & koreksi

**Belum terverifikasi atau sengaja tidak diklaim**
- Head successor pada GPT-2 small: Gould dkk. (arXiv 2312.09230, 14 Des 2023) menemukan successor head di banyak model, tetapi nomor head GPT-2 small tidak ditemukan pada bagian yang dibaca. Tidak dimasukkan ke galeri.
- Lisensi MIT LLM Visualization "sejak 2026-08-10" berasal dari pramuka S4; riset ini hanya memastikan field lisensi MIT dan push terakhir 2026-08-10 lewat GitHub API, bukan isi commit-nya.
- (Ditutup oleh verifikasi 24 Des 2026) bertviz 1.4.1 adalah rilis PyPI terakhir: `info.version` = 1.4.1, berkas terbaru diunggah 2025-06-01, tiga rilis terakhir 1.3.0 → 1.4.0 → 1.4.1.
- Konfigurasi `lab-attention-belajar` dengan lr 0,2 atau seed lain belum diuji; hanya seed 7/8/9/123 dan lr 0,05.
- Peran head 4.3 ("kata benda sebelumnya") hanya pengamatan pada enam kalimat; tidak ada sumber literatur.
- Angka kontribusi langsung (direct logit attribution) memakai skala LayerNorm akhir yang dibekukan pada satu prompt; nilainya bisa sedikit berbeda dengan implementasi TransformerLens (tidak dipasang di venv bersama, FACTS §2).

**Koreksi terhadap spesifikasi, FACTS, dan catatan pramuka**
1. **Jebakan transformers v5 (deliverable 3, S3 §1.3, FACTS §2):** dicek ulang pada transformers 5.27.1. Benar bahwa `sdpa` default mengembalikan tuple kosong untuk `output_attentions=True`, tetapi peringatan yang dikutip S3 ("sdpa attention does not support output_attentions=True") **tidak** muncul. Verifikasi ulang (proses baru, verbositas default) hanya melihat satu baris log yang menyesatkan: `The following generation flags are not valid and may be ignored: ['output_attentions']`. Tambahan: `from_pretrained(..., output_attentions=True)` otomatis memilih `eager`, dan `model.set_attn_implementation("eager")` bekerja sesudah model dimuat.
2. **Spesifikasi `s-mask` "baris yang ter-mask penuh":** perilakunya bergantung API. SDPA torch 2.16.0 CPU → 0 (bukan NaN); softmax manual → NaN; MHA jalur cepat → NaN; MHA mode training → NaN bila `need_weights=True` (default), 0 bila `need_weights=False`. Halaman jangan menulis "selalu NaN".
3. **Spesifikasi "Kode & fungsi wajib" untuk `nn.MultiheadAttention`:** perlu ditambah jebakan `is_causal` (hint yang diabaikan diam-diam di jalur cepat tanpa `attn_mask`). Ini lebih berbahaya daripada `batch_first`.
4. **Spesifikasi `lab-attention-belajar` ("peta attention terbentuk selama training"):** benar untuk tugas "ambil label" (konfigurasi A), tetapi untuk tugas "temukan posisi yang cocok" model menemukan solusi tanpa melihat jawaban (konfigurasi B). Spesifikasi sebaiknya menyebut tugas A secara eksplisit dan menjadikan B mode kejutan.
5. **Tujuan belajar 5 "jumlah parameter \(4d^2\) (+ bias)":** benar untuk bentuk klasik; model 2026 seperti Qwen3.5-0.8B dan Qwen4-35B-A3B punya \(h\cdot d_\text{head}\ne d\) dan KV head lebih sedikit, sehingga rumus umum berbeda (M17/M20). Perlu satu kalimat peringatan di halaman.
6. **Spesifikasi "Tool yang didemokan": BertViz** tidak bisa didemokan offline (butuh cdnjs). Usul: demo lewat tangkapan layar milik sendiri + tautan; lab `gpt2-attn` menggantikan fungsi tampilan.
7. **Miskonsepsi "sekitar dua pertiga parameter blok ada di FFN":** tepat untuk GPT-2 (66,63%); untuk model modern lebih besar (Qwen3-8B 78,3%; model 260K 72,7%). Usul kata "setidaknya dua pertiga".
8. **R09 §2 (catatan 6 di §15 R09):** M09 memperkenalkan query, key, value secara informal; glosarium tetap di M10 (dipakai di §14 catatan ini).

### Log verifikasi (24 December 2026)

Agent verifikasi independen; skrip di `.work/scratch/verifikasi-M10/` (`sem.py`, `num.py`, `gpt2.py`, `api.py`). Lint sebelum dan sesudah perbaikan: `ok: true`. Cakupan terhadap spesifikasi lengkap: 7 lab dengan algoritma dan ≥ 3 vektor uji, G1–G7, 5 kartu fungsi, 14 istilah, deliverable 1–7, empat hitungan wajib, lima miskonsepsi wajib.

| Klaim | Vonis | Sumber | Perubahan |
|---|---|---|---|
| Versi torch 2.16.0+cpu, transformers 5.27.1, bertviz 1.4.1; GPT-2 rev 607a30d | benar | introspeksi venv; `refs/main` cache HF; API HF (`sha`) | — |
| Signature SDPA, label "beta", kalimat "invert your boolean mask", `scale` keyword-only | benar | docstring torch 2.16.0; panggilan dengan 7 argumen posisi → `TypeError` | §4.5: `enable_gqa` juga keyword-only |
| Signature `nn.MultiheadAttention` (init + forward), "reference implementation for foundational understanding", syarat jalur cepat | benar | `inspect.signature` + docstring 2.16.0 | — |
| SDPA baris ter-mask penuh → 0 (MATH dan FLASH_ATTENTION) dengan gradien 0; softmax manual NaN; error `attn_mask` + `is_causal`; `is_causal` rata kiri atas; `causal_lower_right` | benar | dijalankan ulang (`sem.py`) | — |
| MHA `is_causal=True` tanpa `attn_mask`: diabaikan di eval + no_grad, `RuntimeError` di training | benar | dijalankan ulang; pesan asli memakai backtick di sekitar `generate_square_subsequent_mask` | — |
| MHA `key_padding_mask` penuh True: NaN di jalur cepat, "tidak NaN di jalur training" | **salah sebagian** | dijalankan ulang: training + `need_weights=True` (default) → NaN; training + `need_weights=False` → 0 | §0 butir 7, §4.5 jebakan 5, §9.2 butir 1, §15 koreksi 2, Fakta lintas modul |
| transformers 5.27.1: `sdpa` default; `output_attentions=True` → `()` "tanpa peringatan" | **salah sebagian** | dijalankan ulang di proses baru: muncul log `[transformers] The following generation flags are not valid and may be ignored: ['output_attentions']` | §0 butir 11, §4.4, §15 koreksi 1, Fakta lintas modul |
| `from_pretrained(..., output_attentions=True)` → eager; `GPT2Attention` tanpa buffer, `head_dim` 64; logit sdpa vs eager 6,1·10⁻⁵; 124.439.808 parameter | benar | `gpt2.py` | — |
| "12 tensor `attn.bias` di safetensors, lihat FACTS §3" | fakta benar, rujukan salah | header `model.safetensors`: 12 buffer [1, 1, 1024, 1024] F32, cocok dengan ukuran 548.105.171 byte; FACTS §3 tidak memuatnya | §3.1: rujukan diganti |
| IOI: P(Mary) 0,677, P(John) 0,0235, selisih logit 3,362; bobot dan kontribusi langsung 9.9 / 9.6 / 10.0 / 10.7 / 11.10 / 10.10 / 8.6 | benar (identik 3 desimal) | inferensi CPU ulang (DLA dengan pemusatan + γ LayerNorm akhir) | — |
| Head 4.3 " it" → " animal" 0,922 di kalimat "tired" dan "wide" | benar (0,9221 keduanya) | inferensi CPU ulang | — |
| 9 vektor uji `gpt2_vektor_uji` (uint8) dan T tiap kalimat | benar (9/9 identik) | inferensi CPU ulang terhadap sidecar | — |
| Contoh §2.2 (dengan dan tanpa mask) dan vektor uji `lab-qkv-kalkulator` 1–5 | benar | `num.py` | — |
| ‖J‖_F softmax seragam 16 posisi = 0,2421 | benar | `num.py` | — |
| `lab-causal-mask`: π, H = 0,983321, tujuh nilai loss_train / loss_generasi | benar | `num.py` | — |
| Vektor uji `lab-multihead-subruang` 1–5 | benar | `num.py` (bobot dibangun ulang dari §7.5) | — |
| Paritas `Rng(2017)` dan `Rng(7)`; angka `lab-akar-d` untuk d_k = 64 dan 1.024 | benar | `num.py` dengan `project/llm_mini/rng.py` | — |
| Parameter MHA (1.088 / 2.362.368 / 1.050.624), porsi FFN GPT-2 66,63%, Qwen3-8B 78,3%, model 260K 27,0% / 72,7% | benar | dijalankan + hitung ulang | — |
| Memori fp16 (2 MiB … 2 TiB, × 144 head) dan FLOPs §2.7 / §7.6; ukuran aset 278.208 byte | benar | hitung ulang | — |
| Vaswani Tabel 3 (base, A, B); kutipan "We suspect", "additive attention outperforms…", "0.9 BLEU worse", "more interpretable models" | benar | arXiv HTML v7 | — |
| Kutipan dan angka Voita (38 dari 48 head, 0,15 BLEU), Michel, Kobayashi, Jain & Wallace, Wiegreffe & Pinter, Abnar & Zuidema, Lin, Clark, Elhage | benar | abstrak arXiv; transformer-circuits.pub | — |
| Kutipan Haviv dkk. "predecessors" | benar, tetapi di isi paper | arXiv HTML 2203.16634v2 | §13: penanda [dicek] diperjelas |
| McDougall dkk. (76,9%, L10H7); Qiu dkk. (10 Mei 2025, 30 varian, 3,5T token); Gould dkk. (14 Des 2023); tanggal Cheng, Lin | benar | abstrak arXiv | — |
| Wang dkk.: daftar head per kelas, 0,59, 0,51, lokasi App. C / D / F / H | benar | ar5iv 2211.00593 | §5.4: backup name mover dilengkapi (10.2, 11.9, 9.7) |
| 8 ID video (6 terpilih + 2 cadangan): judul, kanal, durasi, tanggal, chapter | benar | `tools/yt-verify.mjs`, semua `ok: true` | — |
| BertViz: CDN require.js 2.3.6 / jQuery 2.0.0 / d3 5.7.0; PyPI 1.4.1, "Apache 2.0", unggahan 2025-06-01 | benar | berkas paket terpasang; JSON PyPI | §15: ketidakpastian versi PyPI ditutup |
| GitHub: bertviz, transformer-explainer, llm-viz, CircuitsVis (lisensi, push terakhir, bintang, tidak diarsipkan) | benar | api.github.com | — |
| Qwen3.5-0.8B (2026-02-28, Apache-2.0, config), Qwen4-35B-A3B (config), Qwen3-8B (createdAt 2025-04-27) | benar | API HF + `raw/main/config.json` | §5.1: tanggal repo Qwen4-35B-A3B ditambahkan |

Tidak diverifikasi ulang (di luar anggaran; tetap angka riset): skor previous-token 4.11 = 0,983 dan skor induksi (butuh resep barisan acak riset), skor head 5.7 / 8.4 / 0.3, angka smoke `lab-attention-belajar` selain paritas RNG, dan cek Var(q·k) dengan 20.000 sampel.

### Fakta lintas modul
- torch 2.16.0: `F.scaled_dot_product_attention(query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False, scale=None, enable_gqa=False)`; mask boolean True = ikut attention (kebalikan `nn.MultiheadAttention`); docstring masih berlabel beta — docstring torch 2.16.0 terpasang, 2026-12-24
- torch 2.16.0 CPU: SDPA mengembalikan 0 (bukan NaN) untuk baris yang ter-mask penuh, di backend MATH dan FLASH_ATTENTION, dengan gradien 0; softmax manual memberi NaN — dijalankan [mesin], 2026-12-24
- torch 2.16.0: `nn.MultiheadAttention(..., is_causal=True)` tanpa `attn_mask` diabaikan diam-diam di jalur cepat (eval + no_grad) dan melempar RuntimeError "Need attn_mask if specifying the is_causal hint" saat training — dijalankan [mesin], 2026-12-24
- torch 2.16.0: `nn.MultiheadAttention` dengan `key_padding_mask` penuh True memberi NaN di jalur cepat (eval + no_grad) dan di mode training dengan `need_weights=True` (default); hanya mode training dengan `need_weights=False` (jalur SDPA) memberi 0 — dijalankan [mesin, verifikasi], 2026-12-24
- torch 2.16.0: `is_causal=True` pada SDPA dengan L ≠ S memakai mask rata kiri atas; `torch.nn.attention.bias.causal_lower_right` tersedia untuk rata kanan bawah — docstring + dijalankan [mesin], 2026-12-24
- `nn.MultiheadAttention(d, h)` = 4d² + 4d parameter berapa pun h (16 → 1.088; 768 → 2.362.368; 512 → 1.050.624) — dijalankan [mesin], 2026-12-24
- transformers 5.27.1: GPT-2 dimuat dengan `sdpa`; `output_attentions=True` mengembalikan `()` tanpa peringatan yang jelas (hanya log menyesatkan "generation flags ... may be ignored: ['output_attentions']"); `attn_implementation="eager"`, `set_attn_implementation("eager")`, atau `from_pretrained(..., output_attentions=True)` (otomatis eager) memberi 12 tensor (1, 12, T, T) — dijalankan [mesin], 2026-12-24
- transformers 5.27.1: `GPT2Attention` tidak lagi punya buffer mask; parameter `c_attn` (768, 2304) dan `c_proj` (768, 768) dengan bias = 2.362.368 per blok; FFN 4.722.432 (66,63% blok) — introspeksi [mesin], 2026-12-24
- GPT-2 small (`openai-community/gpt2` rev 607a30d): previous-token head 4.11 (skor 0,983, peringkat 1/144), induction head 5.5 dan 6.9 (0,917 dan 0,887, peringkat 1–2), duplicate-token head 3.0 (0,637) pada token acak berulang dengan BOS — inferensi CPU [mesin], 2026-12-24
- GPT-2 small, prompt IOI: P(" Mary") 0,677; head 9.9 dan 9.6 memberi bobot ±0,67 ke Mary dan kontribusi langsung +2,13/+2,11; head 10.7 bobot 0,825 tetapi kontribusi −2,25 — inferensi CPU [mesin], 2026-12-24
- Wang dkk. 2022 (arXiv 2211.00593): name mover 9.6, 9.9, 10.0; negative name mover 10.7, 11.10; S-inhibition 7.3, 7.9, 8.6, 8.10; induction 5.5, 6.9; duplicate token 0.1, 3.0; previous token 2.2, 4.11 — arXiv HTML, 2026-12-24
- McDougall dkk. 2023 (arXiv 2310.04625): head 10.7 GPT-2 small melakukan copy suppression; menjelaskan 76,9% dampak L10H7 — abstrak arXiv, 2026-12-24
- Vaswani dkk. 2017 Tabel 3 (dev newstest2013): h = 1 BLEU 24,9 vs h = 8/16 BLEU 25,8 vs h = 32 BLEU 25,4 pada komputasi tetap — arXiv 1706.03762 HTML, 2026-12-24
- Memori satu matriks attention fp16 per head per sekuens: 2 MiB (T = 1.024), 128 MiB (8.192), 32 GiB (131.072), 2 TiB (1.048.576) — hitungan, 2026-12-24
- bertviz 1.4.1: `head_view(attention=None, tokens=None, sentence_b_start=None, prettify_tokens=True, layer=None, heads=None, encoder_attention=None, decoder_attention=None, cross_attention=None, encoder_tokens=None, decoder_tokens=None, include_layers=None, html_action='view')`; HTML memuat require.js/jQuery/d3 dari cdnjs (butuh internet); lisensi Apache-2.0 — introspeksi + GitHub API, 2026-12-24
- Status repo per 2026-12-24 (GitHub API): bertviz Apache-2.0, push terakhir 2026-01-08; transformer-explainer MIT, 2026-06-06; llm-viz MIT, 2026-08-10; CircuitsVis MIT, 2026-04-30 — api.github.com, 2026-12-24
- Qwen3.5-0.8B (repo HF 2026-02-28, Apache-2.0): hidden 1.024, 8 head × head_dim 256, 2 KV head, `attn_output_gate: true`, pola 3 linear_attention : 1 full_attention; Qwen4-35B-A3B: hidden 2.048, 16 × 256, 2 KV head — config.json + API HF, 2026-12-24
- Gated attention (Qiu dkk., arXiv 2505.06708, 10 Mei 2025): gerbang sigmoid per head sesudah SDPA, diuji pada 30 varian (MoE 15B, dense 1,7B, 3,5T token), mengurangi attention sink — abstrak arXiv, 2026-12-24
- Unduhan `model.safetensors` GPT-2 small ke HF cache proyek: 34 detik pada 24 Des 2026 (jaringan ±7,9 MB/s saat itu, jauh di atas ±290 KB/s yang dicatat FACTS §1) — [mesin], 2026-12-24
