# R11 — Informasi Posisi: Sinusoidal sampai RoPE
> Riset swarm • Tanggal: 2026-12-24 • Modul: modules/m11-posisi/ • Status: final

## 0. Ringkasan untuk builder

1. **Aha pertama: attention buta urutan.** Tanpa informasi posisi, self-attention bersifat *permutation-equivariant*: mengacak urutan token mengacak keluaran dengan cara yang persis sama, dan ringkasan apa pun yang tidak bergantung urutan (rata-rata) tidak berubah. Vektor uji §7.1 dengan "anjing menggigit orang" vs "orang menggigit anjing" memberi keluaran per token identik (hanya berpindah baris). `[dijalankan]`
2. **Causal mask sudah membocorkan sedikit posisi.** Token pertama hanya bisa melihat dirinya sendiri, token ke-n melihat n token. Haviv dkk. (2022) menunjukkan LM causal tanpa positional encoding (NoPE) tetap kompetitif dan secara implisit mempelajari posisi absolut; Kazemnejad dkk. (2023) menemukan NoPE unggul dalam generalisasi panjang pada tugas penalaran sintetis berskala kecil. Jangan digeneralisasi menjadi "posisi eksplisit tidak perlu" untuk LLM besar.
3. **Sinusoidal (Vaswani dkk. 2017 §3.5)**: \(PE_{(pos,2i)}=\sin(pos/10000^{2i/d})\), \(PE_{(pos,2i+1)}=\cos(pos/10000^{2i/d})\). Panjang gelombang membentuk deret geometrik dari \(2\pi\) sampai mendekati \(10000\cdot 2\pi\) (d = 512: dimensi terakhir 60.611 token; batas 62.832). Sifat kunci: \(PE(pos+k)=M_k\,PE(pos)\) dengan \(M_k\) blok rotasi 2×2 yang **tidak bergantung pada pos** (galat numerik 6,6·10⁻¹⁵), dan \(PE(m)\cdot PE(n)=\sum_i\cos(\omega_i(m-n))\) hanya bergantung jarak.
4. **Embedding posisi terlatih** (GPT-2 `wpe` 1024 × 768 = 786.432 parameter; BERT 512 baris): batas keras. Pada GPT-2 berkonfigurasi `n_positions=8`, input 9 token langsung `IndexError: index out of range in self` `[dijalankan]`. Vaswani dkk. melaporkan versi terlatih dan sinusoidal memberi hasil "nearly identical" (Tabel 3 baris E).
5. **Aset nyata paling bernilai: PCA tabel `wpe` GPT-2.** Tiga komponen utama menjelaskan **90,4%** varians (33,4% + 32,4% + 24,6%; 91,1% bila posisi 0 dibuang); PC1 dan PC2 masing-masing berganti tanda 7 kali, PC3 hanya sekali → **heliks**. Ini mereplikasi temuan Yedidia (LessWrong, 21 Jul 2023: "a three-dimensional subspace is enough to explain 90% of the variance"). Posisi 0 adalah pencilan (norma 9,88 vs median 3,37) dan **posisi 1023 hampir tidak terlatih (norma 0,118)**. `[dijalankan]`
6. **Skema relatif menyuntikkan posisi di logit attention, bukan di input.** Shaw dkk. (2018): vektor relatif terlatih untuk jarak terpotong \(\mathrm{clip}(j-i,k)\), 2k+1 label, k = 16 (base) / 8 (big); +1,3 BLEU EN–DE dan +0,3 EN–FR. T5: satu skalar per bucket per head, **32 bucket, jarak maksimum 128**, dipakai bersama di semua layer; setengah bucket eksak, setengah logaritmik (fungsi persis dari source `transformers`, §2.4). ALiBi (Press dkk. 2022): bias \(-m\cdot\)jarak, kemiringan tetap \(2^{-8/n}, 2^{-16/n},\dots\) (8 head: 1/2 … 1/256); dilatih 1024 dan diuji 2048 menyamai sinusoidal yang dilatih 2048, 11% lebih cepat dan 11% lebih hemat memori.
7. **RoPE diturunkan, bukan dihafal.** Syarat: \(\langle f(q,m), f(k,n)\rangle\) hanya bergantung pada \(m-n\). Di 2D (bilangan kompleks) solusinya \(f(x,m)=x\,e^{im\theta}\), sehingga skor \(=\mathrm{Re}[q\bar{k}e^{i(m-n)\theta}]\). Untuk d dimensi: d/2 bidang dengan \(\theta_i=\text{base}^{-2i/d}\). Vektor uji: skor (1,0) = (3,2) = (13,12) = (103,102) = 1,346446; norma tetap (galat 8,9·10⁻¹⁶).
8. **RoPE memutar Q dan K di setiap layer, setelah proyeksi; V tidak diputar dan tidak ada vektor yang ditambahkan ke residual stream.** Pada model 36 layer seperti SmolLM3-3B, posisi disuntikkan di 27 layer (9 layer NoPE).
9. **Dua konvensi pemasangan dimensi**: berselang (pasangan (2i, 2i+1); RoFormer, kode Llama asli Meta dengan `torch.view_as_complex`, GPT-J `rotate_every_two`) dan separuh-separuh (pasangan (i, i+d/2); `rotate_half` di `transformers`, GPT-NeoX). Keduanya setara **asalkan baris W_q dan W_k dipermutasi**; mencampur konvensi tanpa permutasi adalah bug senyap (skor uji −4,677 menjadi −5,801, tanpa error). `[dijalankan]`
10. **API berubah (koreksi spesifikasi):** di transformers 5.27.1, `rope_theta` dan `rope_scaling` **digabung** menjadi `config.rope_parameters` (TypedDict `RopeParameters`); `config.rope_theta` tidak lagi ada sebagai atribut, `config.rope_scaling` hanya alias. `PretrainedConfig` adalah alias dari kelas `PreTrainedConfig`. Berkas `config.json` lama tetap terbaca dan dinormalisasi otomatis. Kartu `kind: 'config'` harus menjelaskan kedua bentuk.
11. **Mengapa ekstrapolasi gagal:** pasangan berfrekuensi rendah tidak pernah menyelesaikan satu putaran selama training. Untuk head_dim 128, base 10⁴, L = 4096: **18 dari 64 pasangan** punya panjang gelombang > L (mulai pasangan ke-46), jadi di atas 4096 token mereka menghasilkan sudut yang belum pernah dilihat.
12. **Tiga resep perpanjangan konteks (sumber primer):** Position Interpolation \(g(m)=m/s\) (Chen dkk. 2023; sampai 32.768 token dalam ≤ 1000 langkah fine-tuning); NTK-aware \(b'=b\cdot s^{D/(D-2)}\) (frekuensi tertinggi tetap, terendah dibagi tepat s; D = 128, s = 8 → b' = 82.684,6); YaRN = NTK-by-parts (ramp \(\gamma\) atas \(r=L/\lambda\), α = 1, β = 32) + suhu \(\sqrt{1/t}=0{,}1\ln s+1\) (s = 32 → 1,3466). Llama 3.1 memakai tipe `llama3` (factor 8, 8192 → 131.072): 29 frekuensi tetap, 29 dibagi 8, 6 dihaluskan.
13. **Nuansa implementasi YaRN:** paper mendefinisikan ramp linear terhadap r, sedangkan kode `transformers` (dan kode rujukan) membuat ramp linear terhadap **indeks pasangan** di antara dua batas. Titik ujungnya sama, nilai di pita transisi berbeda (pasangan 12 pada konfigurasi gpt-oss: γ 0,209 vs 0,580). Lab memakai versi kode (yang dijalankan model sungguhan) dan menyebut perbedaannya.
14. **Praktik 2025–2026 terbaca dari `config.json`:** θ dari 10⁴ (DeepSeek-V3/V4, Mistral Large 4) sampai **10⁹ (Mistral Small 3.2)**; YaRN di DeepSeek-V3 (×40), DeepSeek-V4-Flash (×16 dari 65.536 ke 1.048.576), gpt-oss (×32), Kimi K2 (×32); **NoPE tiap layer ke-4** di SmolLM3 (9/36), Llama 4 Scout (12/48), Mistral Large 4 (18/72); **NoPE di semua layer attention penuh** pada Kimi Linear dan Kimi K3 (`mla_use_nope: true`, tanpa `rope_theta`); **partial rotary** 0,25 (GPT-NeoX sejak 2022, Qwen3.5, Qwen4), 0,5 (MiniMax-M3), 0,75 (Phi-4-mini); Gemma 4 memakai tipe baru `proportional` di layer global: hanya 64 pasangan frekuensi tertinggi dari 256 yang diputar, panjang gelombang terpanjang ±188 token.
15. **Lab paling bernilai:** `lab-rope-3d` (jarum jam, menit, detik: tiap bidang berputar dengan kecepatan sendiri; skor hanya bergantung selisih posisi) dan `lab-ekstrapolasi` (sudut baru per frekuensi pada 2×–8× panjang training dan cara PI/NTK/YaRN mengubah frekuensi efektif). `lab-gpt2-posisi-nyata` memakai aset nyata `gpt2-wpe`.
16. **Jebakan terbesar untuk builder:** (a) konvensi pasangan dimensi tertukar; (b) memutar V atau menambahkan RoPE ke embedding; (c) `torch.view_as_complex` menolak bfloat16 (`NotImplementedError`), jadi hitung RoPE kompleks dalam float32; (d) tanda komponen PCA sembarang, maka konvensi tanda harus ditetapkan (§7.5); (e) nama parameter YaRN di `transformers` terbalik terhadap intuisi: `beta_fast=32` adalah β paper (batas "tanpa interpolasi"), `beta_slow=1` adalah α paper.
17. **Klaim relatif "selalu lebih baik" itu keliru:** Shaw dkk. hanya melaporkan selisih kecil, Vaswani dkk. menemukan sinusoidal ≈ terlatih, ALiBi memiliki bias kedekatan (bagus untuk perplexity, belum tentu untuk retrieval jarak jauh), dan model 2025–2026 justru mencampur RoPE dengan layer NoPE.

## 1. Urutan pengajaran yang direkomendasikan

Total 150 menit. Urutan mengikuti outline spesifikasi; semua anchor wajib ada. Peta anatomi: sorot segmen `seg-embedding` (posisi absolut) dan `seg-mixer` (bias relatif dan RoPE di dalam attention) — gunakan id segmen tetap dari R00 §8.

| # | Anchor | Isi | Lab / gambar | Menit |
|---|---|---|---|---|
| 0 | (pembuka) | Pertanyaan pemandu: "Attention tidak tahu urutan. Bagaimana model tahu kata mana yang lebih dulu?" Tautan ke M10 `s-…` untuk rumus attention (tidak diulang). | peta anatomi | 3 |
| 1 | `s-buta-urutan` | Ekuivarian permutasi: bukti satu baris \(\mathrm{Attn}(PX)=P\,\mathrm{Attn}(X)\); contoh "anjing menggigit orang"; causal mask sebagai sumber posisi implisit (NoPE) | `lab-tanpa-posisi`, G1 | 15 |
| 2 | `s-sinusoidal` | Rumus, frekuensi geometrik, panjang gelombang \(2\pi\) … \(10000\cdot2\pi\); bukti sifat pergeseran dengan identitas penjumlahan sudut; dot product hanya bergantung jarak | `lab-sinusoidal`, G2 | 20 |
| 3 | `s-learned` | Tabel `wpe`, `max_position_embeddings`/`n_positions`; IndexError di luar batas; perbandingan Vaswani (hampir identik) | (pratinjau `lab-gpt2-posisi-nyata`) | 10 |
| 4 | `s-relatif` | Shaw dkk. (clip k), bucket logaritmik T5 dengan tabel angka, ALiBi dan rumus kemiringan; taksonomi tempat penyuntikan | G3, G5, panel ALiBi di `lab-peta-kemiripan` | 20 |
| 5 | `s-rope` | Penurunan d = 2 dengan bilangan kompleks → matriks rotasi → blok-diagonal d dimensi; penerapan Q/K di setiap layer; sifat relatif dan menjaga norma; dua konvensi (berselang vs separuh) dan uji kesetaraan | `lab-rope-3d`, G4 | 35 |
| 6 | `s-ekstrapolasi` | Sudut yang belum pernah dilihat; PI, NTK-aware, Dynamic NTK, NTK-by-parts, YaRN (+ suhu), `llama3`, LongRoPE | `lab-ekstrapolasi`, G6 | 20 |
| 7 | `s-posisi-nyata` | PCA `wpe` GPT-2: heliks, 90,4% varians di 3 komponen, posisi 0 dan 1023 yang aneh; bandingkan dengan rancangan sinusoidal | `lab-gpt2-posisi-nyata`, `lab-peta-kemiripan` | 12 |
| 8 | `s-peta-skema` | Tabel model → skema posisi dibaca dari `config.json` (2018–2026); field `rope_parameters`, `partial_rotary_factor`, `no_rope_layers`; NoPE tiap layer ke-4; pratinjau M-RoPE (tautan M34) | G7, kartu config | 15 |

Catatan urutan:
- **Alternatif yang dipertimbangkan:** memindahkan `s-posisi-nyata` tepat sesudah `s-learned` (keduanya tentang tabel `wpe`). Tidak direkomendasikan: penempatan di akhir membuat pembaca membandingkan struktur hasil belajar GPT-2 dengan dua rancangan manusia (sinusoidal dan RoPE) yang sudah mereka pahami. Cukup beri tautan maju di `s-learned`.
- `lab-peta-kemiripan` paling efektif ditempatkan di `s-posisi-nyata` karena memuat keempat skema (sinusoidal, GPT-2, RoPE, ALiBi) berdampingan; panel ALiBi boleh dibuka lebih awal dari `s-relatif`.
- Batas cakupan: KV cache dan MLA (decoupled RoPE `qk_rope_head_dim`) cukup 1–2 kalimat + tautan M17; konteks sejuta token dan attention terkompresi (`compress_rope_theta` DeepSeek-V4) tautan M18; M-RoPE untuk gambar/video tautan M34.

## 2. Penjelasan konsep inti

### 2.1 Attention buta urutan (`s-buta-urutan`)

**Intuisi.** Attention menghitung kemiripan setiap pasangan token lalu mencampur value. Tidak ada satu pun langkah yang membaca "token ini ada di urutan ke berapa". Bagi attention tanpa posisi, kalimat adalah **kantong kata** (bag of words): "anjing menggigit orang" dan "orang menggigit anjing" berisi kantong yang sama.

**Definisi formal.** Misalkan \(X\in\mathbb{R}^{n\times d}\) (n token) dan \(P\) matriks permutasi \(n\times n\). Fungsi \(F\) disebut *permutation-equivariant* bila \(F(PX)=P\,F(X)\).

**Bukti (tanpa mask).** \(Q=XW_Q,\;K=XW_K,\;V=XW_V\). Untuk input teracak: \(Q'=PQ,\;K'=PK,\;V'=PV\). Matriks skor
$$S'=\frac{Q'K'^{\top}}{\sqrt{d_k}}=\frac{PQK^{\top}P^{\top}}{\sqrt{d_k}}=P\,S\,P^{\top}.$$
Softmax per baris hanya menukar baris dan kolom secara konsisten, jadi \(\mathrm{softmax}(PSP^{\top})=P\,\mathrm{softmax}(S)\,P^{\top}=PAP^{\top}\). Keluarannya \(PAP^{\top}\,PV=PA V\) karena \(P^{\top}P=I\). Terbukti: \(\mathrm{Attn}(PX)=P\,\mathrm{Attn}(X)\). Akibatnya rata-rata keluaran semua token **tidak berubah sama sekali**.

**Contoh angka** (`[dijalankan]`, embedding 4 dimensi buatan; \(W_Q=W_K=W_V=I\)): anjing = (1,0,1,0), menggigit = (0,1,0,1), orang = (1,1,0,0).
- Urutan "anjing menggigit orang" → keluaran baris: anjing (0,81368; 0,49352; 0,50648; 0,18632), menggigit (0,49352; 0,81368; 0,18632; 0,50648), orang (0,72593; 0,72593; 0,27407; 0,27407).
- Urutan "orang menggigit anjing" → baris yang sama persis, hanya urutannya terbalik. Keluaran "menggigit" identik di kedua kalimat: model tidak tahu siapa menggigit siapa.
- Setelah sinusoidal (d = 4) ditambahkan ke input, keluaran "menggigit" menjadi (1,06014; 1,27686; 0,17975; 1,65068) vs (0,97527; 1,54407; 0,08348; 1,59212): kedua kalimat kini terbedakan.

**Causal mask memberi posisi implisit (NoPE).** Dengan mask, token ke-i hanya melihat token 1…i; mengacak urutan mengubah *siapa yang terlihat*, jadi ekuivarian rusak. Ilustrasi buatan kami (bukan dari paper): bila sebuah head memberi attention seragam dan hanya token pertama (mis. BOS) yang punya value 1, keluaran di posisi i bernilai \(1/i\) = 1; 0,5; 0,333; 0,25 … — sebuah sinyal posisi. Haviv dkk. (2022) menduga mekanisme serupa: "causal attention enables the model to infer the number of predecessors that each token can attend to". Mereka menunjukkan LM causal tanpa positional encoding "still competitive" dan probing menemukan pengetahuan posisi absolut di seluruh jaringan. Kazemnejad dkk. (2023) membandingkan APE, bias relatif T5, ALiBi, Rotary, dan NoPE pada tugas penalaran dan matematika sintetis: NoPE paling baik dalam generalisasi panjang, dan secara teoretis NoPE bisa merepresentasikan posisi absolut maupun relatif. Encoder dua arah (BERT) **tidak** punya jalan pintas ini: tanpa posisi ia benar-benar kantong kata.

**Miskonsepsi.** "Attention memproses token berurutan dari kiri ke kanan seperti RNN." Tidak: semua posisi dihitung paralel; urutan hanya ada bila disuntikkan atau dibocorkan mask.

### 2.2 Sinusoidal positional encoding (`s-sinusoidal`)

**Intuisi.** Beri setiap posisi "sidik jari" berupa banyak gelombang dengan kecepatan berbeda, seperti jarum detik, menit, dan jam. Gelombang cepat membedakan tetangga dekat; gelombang lambat membedakan posisi yang berjauhan.

**Definisi (Vaswani dkk. 2017 §3.5).**
$$PE_{(pos,2i)}=\sin\!\left(\frac{pos}{10000^{2i/d_{\text{model}}}}\right),\qquad PE_{(pos,2i+1)}=\cos\!\left(\frac{pos}{10000^{2i/d_{\text{model}}}}\right)$$
Tulis \(\omega_i=10000^{-2i/d}\), \(i=0,\dots,d/2-1\). Panjang gelombang \(\lambda_i=2\pi/\omega_i=2\pi\cdot 10000^{2i/d}\). Paper: "The wavelengths form a geometric progression from \(2\pi\) to \(10000\cdot 2\pi\)." Untuk d = 512: \(\lambda_0=6{,}2832\), \(\lambda_1=6{,}5134\), \(\lambda_{128}=628{,}32\), \(\lambda_{255}=60.611{,}48\); batas atas \(10000\cdot2\pi=62.831{,}85\) tidak pernah tercapai tepat (eksponen maksimum \((d-2)/d\)). Vektor PE **ditambahkan** ke embedding token di input (Vaswani §3.4: bobot embedding dikalikan \(\sqrt{d_{\text{model}}}\)).

**Contoh angka** d = 8 (`[dijalankan]`, urutan komponen sin, cos per pasangan; \(\omega\) = 1; 0,1; 0,01; 0,001):

| pos | PE |
|---|---|
| 0 | (0, 1, 0, 1, 0, 1, 0, 1) |
| 1 | (0,841471; 0,540302; 0,099833; 0,995004; 0,010000; 0,999950; 0,001000; 1,000000) |
| 2 | (0,909297; −0,416147; 0,198669; 0,980067; 0,019999; 0,999800; 0,002000; 0,999998) |
| 5 | (−0,958924; 0,283662; 0,479426; 0,877583; 0,049979; 0,998750; 0,005000; 0,999988) |
| 50 | (−0,262375; 0,964966; −0,958924; 0,283662; 0,479426; 0,877583; 0,049979; 0,998750) |

Perhatikan: komponen pasangan ke-0 untuk pos 50 sama dengan pasangan ke-1 untuk pos 5, karena \(50\cdot0{,}1=5\cdot1\): frekuensi geometrik membuat pola berulang antarskala.

**Bukti sifat pergeseran (wajib).** Ambil satu pasangan dengan frekuensi \(\omega\). Identitas penjumlahan sudut:
$$\sin(\omega(p+k))=\sin(\omega p)\cos(\omega k)+\cos(\omega p)\sin(\omega k)$$
$$\cos(\omega(p+k))=\cos(\omega p)\cos(\omega k)-\sin(\omega p)\sin(\omega k)$$
Dalam bentuk matriks:
$$\begin{pmatrix}\sin(\omega(p+k))\\ \cos(\omega(p+k))\end{pmatrix}=\underbrace{\begin{pmatrix}\cos\omega k & \sin\omega k\\ -\sin\omega k & \cos\omega k\end{pmatrix}}_{M_k^{(\omega)}}\begin{pmatrix}\sin\omega p\\ \cos\omega p\end{pmatrix}$$
\(M_k^{(\omega)}\) hanya bergantung pada k dan \(\omega\), **tidak pada p**. Menumpuk d/2 blok memberi \(PE(p+k)=M_k\,PE(p)\) dengan \(M_k\) blok-diagonal. Inilah yang dimaksud Vaswani: "for any fixed offset k, \(PE_{pos+k}\) can be represented as a linear function of \(PE_{pos}\)". Cek numerik d = 16, p ∈ {0, 7, …, 196}, k ∈ {1, 3, 10, 77}: galat maksimum 6,6·10⁻¹⁵ `[dijalankan]`. Perhatikan bahwa \(M_k\) adalah **rotasi**: benih gagasan RoPE.

**Dot product hanya bergantung jarak.**
$$PE(m)\cdot PE(n)=\sum_{i}\big[\sin\omega_i m\sin\omega_i n+\cos\omega_i m\cos\omega_i n\big]=\sum_{i=0}^{d/2-1}\cos\big(\omega_i(m-n)\big).$$
d = 64: k = 0 → 32 (= d/2); 1 → 30,917; 2 → 28,304; 4 → 23,934; 8 → 22,414; 16 → 19,373; 32 → 19,554; 64 → 13,906; 128 → 9,083 `[dijalankan]`. Menurun secara umum, **tetapi tidak monoton** (16 → 32 naik sedikit). Simetris: \(PE(m)\cdot PE(n)=PE(n)\cdot PE(m)\), jadi dot product murni ini tidak tahu arah (kiri/kanan).

**Batas penting.** Skor attention sesungguhnya adalah \((x_m+p_m)W_QW_K^{\top}(x_n+p_n)^{\top}\), yang memuat empat suku (isi–isi, isi–posisi, posisi–isi, posisi–posisi). Sifat "hanya bergantung jarak" hanya berlaku untuk suku posisi–posisi **dan** hanya bila \(W_QW_K^{\top}\) tidak merusaknya. RoPE menyelesaikan ini dengan membuat seluruh skor relatif (§2.5).

**Miskonsepsi.** "Sinusoidal otomatis bisa dipakai jauh di luar panjang training." Vaswani dkk. hanya menulis "may allow the model to extrapolate"; Press dkk. (ALiBi) menguji dan menyimpulkan metode posisi yang ada (termasuk sinusoidal) "do not allow for efficient extrapolation".

### 2.3 Embedding posisi terlatih (`s-learned`)

**Definisi.** Tabel parameter \(W_{pos}\in\mathbb{R}^{N_{\max}\times d}\); baris ke-p ditambahkan ke embedding token di posisi p: \(h_0=W_{tok}[\text{id}]+W_{pos}[p]\). Dipakai ConvS2S (Gehring dkk. 2017; rujukan [9] di Vaswani untuk "learned positional embeddings"), BERT, dan GPT-2.

**Angka.** GPT-2 small: `wpe` (1024, 768) = 786.432 parameter, `n_positions` 1024 di `config.json`; BERT-base: `max_position_embeddings` 512 → 393.216 parameter; RoBERTa-base: 514, karena kode `transformers` memberi nomor posisi mulai dari `padding_idx + 1` ("Position numbers begin at padding_idx+1"), sehingga dua baris pertama tidak dipakai untuk token biasa.

**Batas keras.** Tidak ada baris ke-1024 di GPT-2. Uji `[dijalankan]`: `GPT2LMHeadModel(GPT2Config(n_positions=8, …))` menerima 8 token, sedangkan 9 token memunculkan `IndexError: index out of range in self`. Satu-satunya cara memperpanjang adalah menambah baris baru dan melatihnya (baris baru berisi nilai acak, tidak "tahu" apa-apa).

**Apakah lebih buruk dari sinusoidal?** Tidak di dalam panjang training: Vaswani dkk. "found that the two versions produced nearly identical results" (Tabel 3 baris E) dan memilih sinusoidal hanya karena *mungkin* lebih mudah diekstrapolasi.

**Ketidakseimbangan training per posisi.** Posisi awal muncul di setiap contoh; posisi akhir hanya pada contoh yang panjang, dan posisi terakhir sebuah jendela causal bahkan tidak pernah dilihat oleh token lain. Pada tabel GPT-2 kami mengukur norma baris 1023 hanya 0,118, sedangkan median 3,37 (§2.8). Penjelasan bahwa baris terakhir hampir tidak menerima gradien adalah **dugaan kami** (lihat §15).

### 2.4 Posisi relatif: Shaw, bucket T5, ALiBi (`s-relatif`)

**Intuisi.** Untuk banyak keputusan bahasa yang penting adalah "kata itu dua langkah di kiriku", bukan "kata itu di posisi 517". Skema relatif menyuntikkan informasi jarak **di dalam attention** (logit atau key/value), bukan di input.

**Shaw, Uszkoreit & Vaswani (2018).** Untuk pasangan (i, j) dipelajari vektor \(a^K_{ij}=w^K_{\mathrm{clip}(j-i,k)}\) dan \(a^V_{ij}=w^V_{\mathrm{clip}(j-i,k)}\) dengan \(\mathrm{clip}(x,k)=\max(-k,\min(k,x))\):
$$e_{ij}=\frac{x_iW^Q\,(x_jW^K+a^K_{ij})^{\top}}{\sqrt{d_z}},\qquad z_i=\sum_j\alpha_{ij}\,(x_jW^V+a^V_{ij}).$$
Ada 2k+1 label jarak. Hipotesis paper: "precise relative position information is not useful beyond a certain distance", dan pemotongan memungkinkan generalisasi ke panjang yang belum dilihat. Pengaturan: k = 16 (model base, representasi unik per layer dan per head), k = 8 (model big). Hasil WMT 2014: +1,3 BLEU EN–DE dan +0,3 BLEU EN–FR dibanding posisi absolut; menggabungkan relatif + absolut "yields no further improvement". Untuk k ≥ 2 BLEU hampir tidak berubah.

**T5 (Raffel dkk. 2020).** Kutipan paper: setiap "embedding" adalah "simply a scalar that is added to the corresponding logit"; parameter dipakai bersama di semua layer ("share the position embedding parameters across all layers"), tetapi tiap head punya skalar sendiri; "we use 32 embeddings for all of our models with ranges that increase in size logarithmically up to an offset of 128". Di `transformers` hanya layer pertama tiap stack yang punya `relative_attention_bias` (Embedding(32, n_heads)) dan bias itu diteruskan ke layer berikutnya.

Fungsi bucket (source `transformers` 5.27.1, `T5Attention._relative_position_bucket`, diadaptasi dari Mesh TensorFlow). Masukannya `relative_position = memory_position − query_position` (key − query):
1. Bila dua arah (encoder): bagi 32 bucket menjadi dua × 16; jarak positif (key di kanan) mendapat offset +16; ambil nilai mutlak. Bila causal (decoder): \(n=-\min(rp,0)\) (key di kanan dianggap jarak 0) dan semua 32 bucket dipakai.
2. Dengan B bucket tersisa (16 atau 32), `max_exact` = B/2. Bila \(n<\) `max_exact`: bucket = n (eksak).
3. Selain itu: \(\text{bucket}=\text{max\_exact}+\left\lfloor\dfrac{\ln(n/\text{max\_exact})}{\ln(128/\text{max\_exact})}\,(B-\text{max\_exact})\right\rfloor\), dipotong ke B − 1.

Contoh tangan (dua arah, B = 16, max_exact = 8): n = 16 → \(8+\lfloor(\ln 2/\ln 16)\cdot 8\rfloor=8+\lfloor 2\rfloor=10\); n = 20 → \(8+\lfloor 0{,}3305\cdot8\rfloor=10\); n = 32 → 12; n = 64 → 14; n = 100 → \(8+\lfloor0{,}9110\cdot8\rfloor=15\); n ≥ 128 → 15. Causal (B = 32, max_exact = 16): n = 20 → \(16+\lfloor(\ln1{,}25/\ln8)\cdot16\rfloor=16+\lfloor1{,}717\rfloor=17\). Tabel lengkap hasil fungsi pustaka ada di §7.4 dan sidecar; implementasi manual dan pustaka identik untuk 29 nilai uji `[dijalankan]`. Paper T5 juga mencatat bahwa satu layer tidak peka jarak > 128, tetapi layer-layer berikutnya bisa membangun kepekaan lebih jauh dengan menggabungkan informasi lokal.

**ALiBi (Press, Smith & Lewis 2022, "Train Short, Test Long").** Tidak ada embedding posisi di bawah jaringan; skor attention token i ditambah bias linear:
$$\mathrm{softmax}\big(q_iK^{\top}+m\cdot[-(i-1),\dots,-2,-1,0]\big).$$
m adalah skalar per head yang "set and not learned". Untuk 8 head: \(1/2^1,1/2^2,\dots,1/2^8\); untuk n head umum: deret geometrik yang dimulai di \(2^{-8/n}\) dengan rasio yang sama (16 head dimulai \(1/\sqrt2\)). Kemiringan terlatih sempat dicoba tetapi "did not yield strong extrapolation results" dan memperlambat training 3%. Untuk jumlah head bukan pangkat 2, kode BLOOM di `transformers` mengambil kemiringan pangkat dua terdekat di bawahnya lalu menambah kemiringan bernomor ganjil dari deret 2n: 12 head → 1/2 … 1/256 lalu 0,707107; 0,353553; 0,176777; 0,088388 `[dijalankan]`. Matriks bias causal untuk m = 1/2 dan 5 token:
$$\begin{pmatrix}0&-\infty&-\infty&-\infty&-\infty\\-0{,}5&0&-\infty&-\infty&-\infty\\-1&-0{,}5&0&-\infty&-\infty\\-1{,}5&-1&-0{,}5&0&-\infty\\-2&-1{,}5&-1&-0{,}5&0\end{pmatrix}$$
Klaim utama paper: model 1,3 miliar parameter yang dilatih pada L = 1024 dan diuji pada 2048 menyamai perplexity model sinusoidal yang dilatih pada 2048, "11% faster and using 11% less memory"; performa memuncak di sekitar 2× panjang training namun tetap kuat sampai 10.000 token. ALiBi punya "inductive bias towards recency": head dengan m besar praktis lokal, head dengan m kecil hampir global. Di antara `config.json` yang kami buka, hanya BLOOM (2022) yang memakai ALiBi; tidak ada model 2025–2026 di tabel §5 yang memakainya.

### 2.5 RoPE: penurunan lengkap (`s-rope`)

**Tujuan.** Kita ingin query di posisi m dan key di posisi n diberi posisi lewat fungsi \(f\), sedemikian sehingga
$$\langle f_q(x_m,m),\,f_k(x_n,n)\rangle=g(x_m,x_n,m-n).$$
Artinya: skor hanya boleh bergantung pada isi kedua token dan **selisih** posisinya. Tidak ada vektor yang ditambahkan; yang dicari adalah *transformasi* q dan k.

**Langkah 1 — dua dimensi sebagai bilangan kompleks.** Identifikasi vektor 2D \((a_1,a_2)\) dengan \(a=a_1+ia_2\). Untuk dua bilangan kompleks berlaku \(\langle a,b\rangle_{\mathbb{R}^2}=a_1b_1+a_2b_2=\mathrm{Re}[a\,\bar b]\). Cek: \(a\bar b=(a_1+ia_2)(b_1-ib_2)=(a_1b_1+a_2b_2)+i(a_2b_1-a_1b_2)\).

**Langkah 2 — tebak bentuk solusi (garis besar §3.4.1 RoFormer).** Tulis \(f\) dalam bentuk polar \(f(x,m)=R(x,m)\,e^{i\Theta(x,m)}\) dan syarat awal \(f_q(x,0)=q\), \(f_k(x,0)=k\). Syarat relatif memaksa (i) modulus tidak bergantung posisi, \(R(x,m)=\|q\|\) — panjang vektor tidak berubah; (ii) fase berbentuk \(\Theta(x,m)=\theta_x+\varphi(m)\) dengan \(\varphi(m+1)-\varphi(m)\) konstan, sehingga \(\varphi\) deret aritmetika \(\varphi(m)=m\theta+\gamma\). Dengan \(\gamma=0\):
$$f_q(x_m,m)=(W_qx_m)\,e^{im\theta},\qquad f_k(x_n,n)=(W_kx_n)\,e^{in\theta}.$$

**Langkah 3 — verifikasi.**
$$\langle f_q,f_k\rangle=\mathrm{Re}\big[q\,e^{im\theta}\,\overline{k\,e^{in\theta}}\big]=\mathrm{Re}\big[q\,\bar k\,e^{im\theta}e^{-in\theta}\big]=\mathrm{Re}\big[q\,\bar k\,e^{i(m-n)\theta}\big].$$
Posisi absolut m dan n hilang; yang tersisa hanya \(m-n\). RoFormer menulis: RoPE "encodes the absolute position with a rotation matrix and meanwhile incorporates the explicit relative position dependency".

**Langkah 4 — bentuk matriks.** Mengalikan dengan \(e^{im\theta}\) sama dengan memutar vektor 2D sebesar \(m\theta\):
$$f(x,m)=\begin{pmatrix}\cos m\theta&-\sin m\theta\\ \sin m\theta&\cos m\theta\end{pmatrix}\begin{pmatrix}q_1\\q_2\end{pmatrix},\qquad R(m\theta)^{\top}R(n\theta)=R\big((n-m)\theta\big).$$
Jadi \(q_m^{\top}k_n=q^{\top}R(m\theta)^{\top}R(n\theta)k=q^{\top}R((n-m)\theta)k\), persis bentuk RoFormer \(R^d_{\Theta,n-m}=(R^d_{\Theta,m})^{\top}R^d_{\Theta,n}\).

**Langkah 5 — d dimensi.** Bagi d dimensi menjadi d/2 bidang dan putar tiap bidang dengan frekuensinya sendiri; matriksnya blok-diagonal:
$$R^d_{\Theta,m}=\mathrm{diag}\big(R(m\theta_1),R(m\theta_2),\dots,R(m\theta_{d/2})\big),\qquad \Theta=\{\theta_i=10000^{-2(i-1)/d},\;i\in[1,\dots,d/2]\}.$$
(Kode memakai indeks 0: \(\theta_i=\text{base}^{-2i/d}\), \(i=0,\dots,d/2-1\); base = `rope_theta`.) Skor menjadi jumlah kontribusi per bidang:
$$q_m^{\top}k_n=\mathrm{Re}\Big[\sum_{i=0}^{d/2-1}\tilde q_i\,\overline{\tilde k_i}\,e^{i(m-n)\theta_i}\Big],\qquad \tilde q_i=q_{2i}+i\,q_{2i+1}.$$
Karena \(R\) sangat jarang (blok 2×2), RoFormer menghitungnya elemen demi elemen: \(R^d_{\Theta,m}x=x\odot\cos(m\Theta)+\mathrm{rot}(x)\odot\sin(m\Theta)\), dengan \(\mathrm{rot}(x)=(-x_2,x_1,-x_4,x_3,\dots)\).

**Contoh angka (wajib, `[dijalankan]`).** d = 4, base 10⁴ → \(\theta=(1;\,0{,}01)\); \(q=(1,0,0{,}5,-0{,}5)\), \(k=(0,1,1,0)\).
- Hitung tangan untuk (m, n) = (1, 0): bidang 0: \(\tilde q=1\), \(\tilde k=i\), \(\tilde q\bar{\tilde k}=-i\), \(-i\,e^{i}=\sin1-i\cos1\) → Re = 0,841471. Bidang 1: \(\tilde q=0{,}5-0{,}5i\), \(\tilde k=1\) → \(\mathrm{Re}[(0{,}5-0{,}5i)e^{0{,}01i}]=0{,}5\cos0{,}01+0{,}5\sin0{,}01=0{,}504975\). Total **1,346446**.
- Skor (3, 2) = (13, 12) = (103, 102) = 1,346446 (selisih sama → skor sama). Skor (5, 2) = 0,655893, tetapi (2, 5) = 0,343657: RoPE peka **arah** (selisih bertanda), berbeda dari dot product sinusoidal murni yang simetris. Skor (0, 0) = q·k = 0,5.
- Norma: \(\|R_mx\|-\|x\|\) maksimum 8,9·10⁻¹⁶ untuk m sampai 100.000 (rotasi ortogonal).

**Sifat yang harus diajarkan.**
1. *Relatif:* skor hanya bergantung \(m-n\) (di atas).
2. *Menjaga norma:* rotasi ortogonal, "ensures stability during the process of encoding position information" (RoFormer).
3. *Multiplikatif, bukan aditif:* tidak ada vektor posisi yang ditambahkan ke embedding atau residual stream.
4. *Disuntikkan di setiap layer:* di setiap blok, sesudah proyeksi Q dan K dan sebelum \(QK^{\top}\). V tidak diputar, sehingga keluaran attention tidak membawa rotasi.
5. *Peluruhan jangka panjang:* RoFormer §3.4.3 membuktikan batas atas skor yang mengecil saat jarak relatif membesar (dengan \(\theta_i=10000^{-2i/d}\)). Barbero dkk. (2024) berargumen peluruhan ini "unlikely to be the core reason" RoPE berguna: pada Gemma 7B, frekuensi tertinggi dipakai untuk pola attention posisional, sedangkan frekuensi terendah lebih disukai dan diduga membawa informasi semantik.
6. *Kernel jarak:* untuk \(q=k=(1,0,1,0,\dots)\) skor RoPE \(=\sum_i\cos((m-n)\theta_i)\) — **fungsi yang sama** dengan dot product sinusoidal murni. Dinormalisasi (d = 64, base 10⁴): Δ = 0 → 1; 1 → 0,966; 2 → 0,885; 5 → 0,735; 10 → 0,658; 50 → 0,490; 100 → 0,559; 500 → 0,201; 1000 → 0,279; 2000 → 0,020. Untuk d = 128 pada Δ = 4000: 0,008 (base 10⁴) vs 0,280 (base 10⁶): base besar = resolusi jarak jauh lebih panjang.

**Dua konvensi pemasangan dimensi (deliverable 1).**

| Konvensi | Pasangan yang diputar bersama | Contoh implementasi |
|---|---|---|
| Berselang (*interleaved*) | (0,1), (2,3), …, (d−2, d−1) | RoFormer; kode Llama asli Meta (`meta-llama/llama` `model.py`: `precompute_freqs_cis(dim, end, theta=10000.0)` dengan `torch.polar`, lalu `apply_rotary_emb` dengan `torch.view_as_complex(xq.float().reshape(*xq.shape[:-1], -1, 2))` dan `torch.view_as_real(...).flatten(3)`; dicek); llama2.c `run.c` sehingga juga model 260K (dicek); GPT-J `rotate_every_two` (dicek di `transformers` 5.27.1); config GLM-5.4 `rope_interleave: true` |
| Separuh-separuh (*half-split*, NeoX) | (0, d/2), (1, d/2+1), …, (d/2−1, d−1) | `rotate_half` + `apply_rotary_pos_emb` di `transformers` (Llama, Qwen, Mistral, dll.); `cos`/`sin` dibentuk `torch.cat((freqs, freqs))` |

Kesetaraan: bila \(P\) adalah permutasi yang memindahkan indeks genap ke separuh pertama dan indeks ganjil ke separuh kedua, maka \(\mathrm{RoPE}_{half}(Px)=P\,\mathrm{RoPE}_{int}(x)\) (galat 2,2·10⁻¹⁶) dan, karena \(P\) ortogonal, skor \(q^{\top}k\) sama. Uji d = 64, posisi (37, 5): berselang −4,676571; separuh pada vektor terpermutasi −4,676571; **separuh tanpa permutasi −5,800673** `[dijalankan]`. Itulah sebabnya bobot Llama Meta harus dipermutasi barisnya saat dikonversi ke format `transformers` (fungsi `permute` di skrip konversi; skrip itu tidak ikut terpasang di wheel 5.27.1, jadi tidak dicek di sini).

**Partial rotary.** Hanya sebagian dimensi head yang diputar; sisanya tidak membawa posisi (NoPE per dimensi). `transformers`: `dim = int(head_dim * partial_rotary_factor)` lalu \(\theta_i=\text{base}^{-2i/\text{dim}}\) atas dimensi yang diputar saja. GPT-NeoX-20B (repo 2022) dan Pythia memakai `rotary_pct` 0,25. Gemma 4 memakai tipe `proportional`: frekuensi dihitung seolah seluruh head (\(\text{base}^{-2i/\text{head\_dim}}\)), lalu hanya `int(0.25*head_dim//2)` pasangan **frekuensi tertinggi** yang diputar dan sisanya diberi frekuensi 0. Untuk head global 512 dimensi dan θ = 10⁶: 64 dari 256 pasangan diputar, panjang gelombang terpanjang 188,3 token; bandingkan partial biasa ala Qwen3.5 (head 256, faktor 0,25, θ = 10⁷): 32 pasangan, panjang gelombang terpanjang ±3,8·10⁷ token `[dijalankan]`. Desain `proportional` sejalan dengan temuan Barbero dkk. bahwa frekuensi rendah lebih berguna sebagai kanal semantik (keterkaitan resmi tidak dinyatakan; kesimpulan kami dari kode).

**Miskonsepsi.** "RoPE menambahkan vektor posisi ke embedding" → salah, RoPE memutar q dan k. "RoPE hanya dipasang di layer pertama" → salah, di setiap layer attention (kecuali layer yang sengaja NoPE).

### 2.6 Ekstrapolasi dan perpanjangan konteks (`s-ekstrapolasi`)

**Mengapa gagal.** (1) *Terlatih:* tidak ada baris. (2) *Sinusoidal/RoPE:* tiap pasangan i berputar \(\theta_i\) radian per token. Pasangan dengan \(\lambda_i<L\) sudah melihat semua sudut selama training. Pasangan dengan \(\lambda_i>L\) hanya pernah melihat busur \([0, L\theta_i]\); di atas L muncul sudut baru → kombinasi fitur yang belum pernah dilihat layer berikutnya. Head_dim 128, base 10⁴, L = 4096: 18 pasangan (indeks 46–63) berada di zona ini; panjang gelombang terpanjang 54.410 token `[dijalankan]`. (3) *Entropi attention:* makin panjang konteks, makin banyak key yang bersaing di softmax sehingga distribusi melebar; inilah motivasi suhu YaRN dan "temperature tuning" Llama 4.

**Position Interpolation (Chen dkk. 2023).** Alih-alih ekstrapolasi, perkecil indeks posisi agar masuk rentang training:
$$f'(x,m)=f\!\left(x,\frac{mL}{L'}\right),\qquad s=\frac{L'}{L},\quad g(m)=m/s.$$
Contoh: L = 2048, L′ = 8192 → s = 4; posisi 6000 diperlakukan sebagai 1500. Klaim abstrak: konteks LLaMA 7B–65B diperpanjang "up to 32768 with minimal fine-tuning (within 1000 steps)"; batas atas interpolasi "at least ∼600× smaller than that of extrapolation". Kelemahannya (YaRN §3.1): semua frekuensi diperlambat sama rata, sehingga frekuensi tinggi kehilangan resolusi untuk membedakan token yang berdekatan.

**NTK-aware (bloc97, Reddit 2023; dirumuskan di YaRN §3.1).** Ubah base, bukan posisi:
$$g(m)=m,\qquad h(\theta_d)=b'^{-2d/|D|},\qquad b'=b\cdot s^{\frac{|D|}{|D|-2}}.$$
Akibatnya \(\theta'_d=\theta_d\cdot s^{-2d/(|D|-2)}\): pasangan d = 0 tidak berubah, pasangan terakhir \(d=|D|/2-1\) dibagi tepat s. Contoh `[dijalankan]` |D| = 128, b = 10⁴, s = 8: b′ = 82.684,6; rasio \(\theta'/\theta\) = 1,000 (i = 0); 0,968 (1); 0,590 (16); 0,348 (32); 0,205 (48); 0,125 (63). YaRN mencatat NTK-aware unggul tanpa fine-tuning tetapi sebagian dimensi "slightly extrapolated to out-of-bound values" (pada contoh ini 17 dari 18 pasangan zona lambat masih melihat sudut baru di 2×–8× bila s = faktor perpanjangan). Code Llama memakai gagasan ini dengan menaikkan base ke 1 juta (YaRN §3.1).

**Dynamic scaling (emozilla, Reddit 2023; YaRN §3.3).** Faktor dihitung ulang dari panjang sekarang, \(s=\max(1,l'/L)\), sehingga model tidak berubah di dalam L dan menurun perlahan di luar. Dikombinasikan dengan NTK-aware disebut "Dynamic NTK"; YaRN mencatat Qwen 7B memakainya. Di `transformers` (tipe `dynamic`): base = base·((factor·seq_len/max_pos) − (factor − 1))^{dim/(dim−2)}.

**NTK-by-parts dan YaRN (Peng dkk. 2023/2024).** Gunakan rasio \(r(d)=L/\lambda_d\) (berapa putaran penuh pasangan d selama training) dan ramp
$$\gamma(r)=\begin{cases}0,&r<\alpha\\ 1,&r>\beta\\ \dfrac{r-\alpha}{\beta-\alpha},&\text{lainnya}\end{cases}\qquad h(\theta_d)=\big(1-\gamma(r(d))\big)\frac{\theta_d}{s}+\gamma(r(d))\,\theta_d .$$
Pasangan yang berputar lebih dari β kali (frekuensi tinggi) tidak disentuh; pasangan yang berputar kurang dari α kali diinterpolasi penuh seperti PI. Untuk keluarga Llama: α = 1, β = 32. YaRN menambahkan suhu pada logit:
$$\mathrm{softmax}\!\left(\frac{q_m^{\top}k_n}{t\sqrt{|D|}}\right),\qquad \sqrt{1/t}=0{,}1\ln s+1 .$$
Implementasi tanpa biaya: kalikan cos/sin RoPE dengan \(\sqrt{1/t}\) sehingga q dan k sama-sama terskala. Contoh s = 32: \(\sqrt{1/t}=1{,}34657\), logit dikali 1,81326. `transformers` (`_compute_yarn_parameters`) mengembalikan `attention_factor` = 1,3465735902799727 untuk factor 32 dan mengalikannya ke cos dan sin `[dijalankan]`. YaRN melaporkan Llama 2 yang di-fine-tune dengan s = 32 pada data 64k tetap menurunkan perplexity sampai 128k, dan passkey > 99% di seluruh jendela 128k untuk 7B/13B.

**Perbedaan paper vs kode (penting untuk lab).** Kode menghitung dua batas indeks dengan `find_correction_dim(num_rotations, dim, base, L)` \(=\dfrac{\dim\cdot\ln\!\big(L/(2\pi\,\text{num\_rotations})\big)}{2\ln \text{base}}\) — invers dari \(r(d)=L/\lambda_d\) — lalu ramp linear **terhadap indeks** di antara batas itu. Pada konfigurasi gpt-oss (head 64, base 150.000, s = 32, L = 4096, `truncate: false`) batasnya pasangan 8,09 dan 17,40; nilai γ:

| pasangan | r | γ paper | γ kode |
|---|---|---|---|
| 8 | 33,125 | 1,0000 | 1,0000 |
| 9 | 22,825 | 0,7040 | 0,9025 |
| 12 | 7,467 | 0,2086 | 0,5801 |
| 15 | 2,443 | 0,0465 | 0,2577 |
| 17 | 1,160 | 0,0052 | 0,0428 |
| 18 | 0,799 | 0,0000 | 0,0000 |

**Tipe `llama3` (Llama 3.1).** Dibaca dari kode `_compute_llama3_parameters`: dengan L_orig = 8192, `low_freq_factor` 1 dan `high_freq_factor` 4, panjang gelombang < 8192/4 = 2048 tidak diubah; > 8192/1 = 8192 dibagi `factor` 8; di antaranya dihaluskan dengan \(s_f=(L_{orig}/\lambda-1)/(4-1)\) dan \(\theta'=(1-s_f)\theta/8+s_f\theta\). Untuk Llama 3.1 8B (θ = 500.000, head 128): 29 frekuensi tetap, 29 dibagi 8, 6 dihaluskan `[dijalankan]`. Llama 4 Scout (mirror unsloth) memakai tipe yang sama dengan factor 16, low = high = 1, L_orig 8192.

**LongRoPE (Ding dkk. 2024).** Faktor skala **per dimensi** hasil pencarian (`short_factor`, `long_factor`); `long_factor` dipakai bila panjang > L_orig. Phi-4-mini: 48 faktor (head 128 × partial 0,75 = 96 dimensi diputar = 48 pasangan), L_orig 4096, `max_position_embeddings` 131.072. Faktor attention bawaan \(\sqrt{1+\ln s/\ln L_{orig}}\) = \(\sqrt{1+\ln32/\ln4096}=\sqrt{17/12}=1{,}1902\) (dari kode `_compute_longrope_parameters`).

**Ringkasan ekstrapolasi per skema.** Terlatih: tidak bisa. Sinusoidal: secara teknis bisa dihitung, praktiknya buruk. T5: bucket terakhir menampung semua jarak ≥ 128, jadi tidak ada nilai baru (tetapi resolusi jarak jauh hilang). ALiBi: dirancang untuk ekstrapolasi, puncak ±2× L. RoPE: perlu PI/NTK/YaRN/`llama3`/LongRoPE, biasanya disertai fine-tuning pendek atau perpanjangan bertahap saat pretraining. NoPE: tidak ada sudut baru, tetapi pola attention tetap bisa rusak di panjang baru (Kazemnejad dkk. melaporkan NoPE paling baik di tugas sintetis, bukan bebas masalah).

### 2.7 Apa yang dipelajari GPT-2 (`s-posisi-nyata`)

Analisis `[dijalankan]` atas `wpe.weight` dari `openai-community/gpt2` (safetensors, float32, dibaca dengan `safe_open` tanpa memuat model):
- **Varians dijelaskan PCA (dipusatkan):** PC1 33,41%, PC2 32,35%, PC3 24,63%, PC4 3,49%, PC5 1,95%; tiga komponen = **90,39%**; sepuluh = 99,10%. Tanpa posisi 0: 33,69 / 32,61 / 24,75 → 91,06%. Hanya posisi 0–511: 47,67 / 33,98 / 9,95 → 91,60%.
- **Bentuk kurva:** PC1 dan PC2 masing-masing berganti tanda 7 kali sepanjang 1024 posisi (dua osilasi bergeser fase seperti sin/cos), PC3 hanya sekali (sumbu yang bergerak lambat) → heliks. Ini sejalan dengan Yedidia (2023), yang juga mencatat posisi 0 "always an outlier", heliks muncul di hampir semua varian GPT-2 kecuali gpt2-xl, dan pengamatan lebih awal tentang pola mirip sinus serta kemiripan cosine yang periodik. Makalah 2025 (arXiv 2511.21594, abstrak dicek) menyebutnya "high-dimensional helical structure": heliksnya tidak berhenti di tiga komponen, sejalan dengan 9% varians yang tersisa di luar PC1–PC3.
- **Norma baris:** posisi 0 = 9,876 (maksimum), posisi 1 = 5,192, posisi 2 = 4,585, median 3,372, posisi 1020 = 3,887, **posisi 1023 = 0,118** (minimum).
- **Cosine antar posisi:** cos(100, 101) = 0,9990; cos(100, 110) = 0,9844; cos(100, 200) = 0,3505; cos(100, 500) = 0,3085; cos(100, 1000) = −0,4120. Rata-rata cosine menurut jarak (posisi 1 ke atas): 1 → 0,9978; 10 → 0,9874; 20 → 0,9608; 50 → 0,8181; 100 → 0,4712; 200 → −0,2221; 400 → −0,1703; 800 → −0,6695.
- **Pesan untuk pembaca:** model yang hanya diberi tabel bebas menemukan sendiri representasi halus dan periodik — tetangga hampir identik, kemiripan meluruh dan berosilasi — mirip rancangan sinusoidal, tetapi dengan sangat sedikit "frekuensi" efektif (tiga dimensi menjelaskan 90%).

### 2.8 Membaca skema posisi dari konfigurasi (`s-peta-skema`)

Field yang dicari, dari yang paling tua ke paling baru:
- Posisi terlatih: `n_positions`/`n_ctx` (GPT-2), `max_position_embeddings` + `position_embedding_type: "absolute"` (BERT).
- Bias relatif: `relative_attention_num_buckets` (T5; `relative_attention_max_distance` default 128 bila tidak tertulis).
- ALiBi: tipe model (BLOOM) atau flag `alibi` (Falcon-7B: `alibi: false`, artinya memakai rotary).
- RoPE gaya lama: `rope_theta`, `rope_scaling` (`type`/`rope_type`, `factor`, `original_max_position_embeddings`, `beta_fast`, `beta_slow`, `mscale`, `mscale_all_dim`, `truncate`, `low_freq_factor`, `high_freq_factor`, `short_factor`, `long_factor`), `partial_rotary_factor`, `rotary_pct`/`rotary_emb_base` (GPT-NeoX), `rotary_dim` (MiniMax-M3), `rope_interleaved`/`rope_interleave`.
- RoPE gaya transformers v5: `rope_parameters` (bisa bersarang per `layer_types`, mis. Gemma 4: `full_attention` dan `sliding_attention`).
- NoPE: `no_rope_layers` (1 = pakai RoPE, 0 = NoPE; dibaca dari kode SmolLM3/Llama 4: `self.use_rope = config.no_rope_layers[layer_idx]`), `no_rope_layer_interval`, `mla_use_nope` (Kimi K3).
- MLA: `qk_rope_head_dim` + `qk_nope_head_dim` (decoupled RoPE, rincian di M17).
- M-RoPE: `mrope_section`, `mrope_interleaved` (rincian di M34).

`max_position_embeddings` pada model RoPE **bukan** ukuran tabel; ia batas panjang yang dinyatakan pembuat (atau target setelah scaling). Model RoPE secara teknis bisa diberi token lebih panjang, tetapi kualitasnya tidak dijamin.

## 3. Detail arsitektur & layer

### 3.1 Di mana posisi disuntikkan (dasar untuk G3)

| Skema | Tempat penyuntikan | Operasi | Hyperparameter | Shape | Parameter terlatih |
|---|---|---|---|---|---|
| Sinusoidal (Transformer 2017) | input, sekali | \(h_0=\sqrt{d}\,E[\text{id}]+PE[p]\) | base 10.000, d_model | PE (T, d) | 0 |
| Terlatih absolut (GPT-2) | input, sekali | \(h_0=W_{te}[\text{id}]+W_{pe}[p]\) | `n_positions` 1024 | `wpe` (1024, 768) | 786.432 |
| Terlatih absolut (BERT-base) | input, sekali | sama, + segment embedding | `max_position_embeddings` 512 | (512, 768) | 393.216 |
| Relatif Shaw (base) | key dan value di tiap layer | \(x_jW^K+a^K_{ij}\), \(x_jW^V+a^V_{ij}\) | k = 16, d_z = 64 | \(w^K,w^V\): (2k+1, d_z) | 2 × 33 × 64 = 4.224 per head per layer |
| Bias relatif T5 (t5-small) | logit attention, dihitung sekali per stack, dipakai di semua layer | skor + bias[bucket(j−i), head] | 32 bucket, jarak 128, 8 head | bias (1, 8, T_q, T_k) | Embedding(32, 8) = 256 per stack |
| ALiBi (BLOOM-560m) | logit attention, semua layer | skor − m_h·jarak | 16 head, m tetap | (B·16, 1, T) di kode BLOOM | 0 |
| RoPE (Llama-style) | Q dan K di **setiap** layer | rotasi blok 2×2 | `rope_theta`, `rope_parameters` | cos/sin (B, T, head_dim) | 0 (buffer `inv_freq` non-persisten) |
| NoPE | tidak ada | — | — | — | 0 |

### 3.2 Alur tensor GPT-2 small (posisi terlatih)

| Langkah | Operasi | Shape keluaran | Parameter |
|---|---|---|---|
| ids | token id | (B, T), T ≤ 1024 | — |
| `wte` | lookup token | (B, T, 768) | 38.597.376 (berbagi dengan `lm_head`) |
| `wpe` | lookup `arange(T)` | (T, 768) → broadcast | 786.432 |
| tambah + dropout | \(h_0=\text{wte}+\text{wpe}\) | (B, T, 768) | — |
| 12 blok | attention + MLP **tanpa** posisi baru | (B, T, 768) | — |

Posisi hanya masuk sekali; selanjutnya ia menumpang di residual stream (M12) dan harus "bertahan" melewati 12 blok.

### 3.3 Alur tensor satu layer attention Llama 3.1 8B (RoPE)

Konfigurasi resmi (mirror unsloth, `config.json`): hidden 4096, 32 head, 8 KV head, `head_dim` 128, 32 layer, `rope_theta` 500.000, `rope_scaling` tipe `llama3` (factor 8, low 1, high 4, L_orig 8192), `max_position_embeddings` 131.072.

| Langkah | Operasi | Shape | Catatan |
|---|---|---|---|
| `inv_freq` | \(\theta_i\) lalu diskalakan `llama3` | (64,) | dihitung sekali saat model dibuat |
| `rotary_emb(x, position_ids)` | freqs = pos ⊗ inv_freq; emb = cat(freqs, freqs) | cos, sin: (B, T, 128) | dihitung sekali per forward, dipakai semua layer |
| proyeksi | q = xW_q, k = xW_k, v = xW_v | q (B, 32, T, 128); k, v (B, 8, T, 128) | |
| `apply_rotary_pos_emb` | q·cos + rotate_half(q)·sin; sama untuk k | sama | **v tidak diputar** |
| skor | \(qk^{\top}/\sqrt{128}\) (+ mask) | (B, 32, T, T) | k diulang per grup GQA (M17) |
| ×32 layer | ulangi | | posisi disuntikkan 32 kali |

Dengan KV cache (M17), key disimpan **sesudah** diputar dengan posisinya sendiri; query baru diputar dengan posisi barunya. Skor tetap relatif karena kedua rotasi memakai indeks absolut yang konsisten.

### 3.4 Varian per layer pada model 2025–2026 (dibaca dari `config.json`)

| Model | Layer | Pola posisi per layer |
|---|---|---|
| SmolLM3-3B | 36 | `no_rope_layers` pola [1, 1, 1, 0]: 27 layer RoPE (θ 5·10⁶), 9 layer NoPE (indeks 3, 7, …, 35) |
| Llama 4 Scout (mirror) | 48 | 36 RoPE + 12 NoPE (tiap ke-4); `attention_chunk_size` 8192; temperature tuning di layer NoPE |
| Mistral Large 4 | 72 | 54 RoPE (YaRN) + 18 NoPE (tiap ke-4); attention MLA-like `qk_rope_head_dim` 64 + `qk_nope_head_dim` 64 |
| Gemma 4 31B | 60 | 50 `sliding_attention` (window 1024; RoPE default θ 10⁴, head 256) + 10 `full_attention` (θ 10⁶, `proportional`, faktor 0,25, `global_head_dim` 512) |
| gpt-oss-20b / 120b | 24 / 36 | berselang sliding (window 128) dan full; semua RoPE θ 150.000 + YaRN ×32 |
| Qwen3.5-0.8B, Qwen4-35B-A3B | 24 / 40 | 3 linear attention : 1 full attention; RoPE hanya relevan di layer full: θ 10⁷, partial 0,25, `mrope_section` [11, 11, 10] |
| Kimi K3 | 93 | 69 KDA (linear attention) + 24 attention penuh gaya MLA dengan `mla_use_nope: true` (tanpa RoPE); posisi dari layer KDA |
| DeepSeek-V4-Flash | 43 | `compress_ratios` per layer (list berisi 44 entri untuk 43 layer; arti entri tambahan belum dicek); RoPE θ 10⁴ + YaRN ×16 (L_orig 65.536); `compress_rope_theta` 160.000 (arti persis: M18) |
| GLM-5.4 | 78 | `indexed_attention`; θ 8·10⁶, `qk_rope_head_dim` 64, `rope_interleave: true`, `mrope_section` [8, 12, 12] |

Hitungan dimensi yang diputar per head: Qwen3.5/Qwen4 (head 256 × 0,25) = 64 dimensi = 32 pasangan; MiniMax-M3 (`head_dim` 128, `rotary_dim` 64, faktor 0,5) = 32 pasangan; Phi-4-mini (128 × 0,75) = 96 dimensi = 48 pasangan (cocok dengan panjang `long_factor` 48); Gemma 4 global (512, `proportional` 0,25) = 64 pasangan berfrekuensi tinggi + 192 pasangan berfrekuensi 0.

## 4. Kode terverifikasi & referensi fungsi

Lingkungan: venv proyek, torch 2.16.0+cpu, transformers 5.27.1, numpy 2.5.5, safetensors 0.8.0 (FACTS §2). Semua skrip riset ada di `.work/scratch/riset-M11/` (`compute.py`, `compute2.py`, `compute3.py`, `configs.py`, `meta.py`).

### 4.1 Kartu fungsi `torch.polar`

- **Signature (docstring torch 2.16.0; fungsi builtin sehingga `inspect.signature` tidak tersedia):** `torch.polar(abs, angle, *, out=None) -> Tensor`
- **Arti:** membangun tensor kompleks \(\text{abs}\cdot\cos(\text{angle})+\text{abs}\cdot\sin(\text{angle})\cdot j\). Bukan dekomposisi polar seperti `cmath.polar`.

| Parameter | Tipe | Default | Arti |
|---|---|---|---|
| `abs` | Tensor float/double | wajib | modulus; perilaku tak terdefinisi bila negatif atau NaN |
| `angle` | Tensor, dtype sama dengan `abs` | wajib | sudut (radian); tak terdefinisi bila tak hingga |
| `out` | Tensor | `None` | complex64 untuk input float32, complex128 untuk float64 |

- **Return:** tensor kompleks shape sama (broadcast). Dipakai untuk `freqs_cis = torch.polar(torch.ones_like(freqs), freqs)` → complex64 (T, d/2).
- **Jebakan `[dijalankan]`:** dtype `abs` dan `angle` harus sama (float32 + float64 → `RuntimeError: Expected object of scalar type Float but got scalar type Double for second argument`); float16 diterima tetapi menghasilkan ComplexHalf dengan peringatan "ComplexHalf support is experimental".
- **Dokumentasi:** https://docs.pytorch.org/docs/stable/generated/torch.polar.html (dibuka: status 200, halaman pengalihan); sumber utama kartu ini adalah docstring terpasang.

### 4.2 Kartu fungsi `torch.view_as_complex`

- **Signature:** `torch.view_as_complex(input) -> Tensor`
- **Arti:** memandang tensor real berukuran (…, 2) sebagai tensor kompleks (…); dimensi terakhir = (real, imag). **View**, bukan salinan.

| Parameter | Tipe | Default | Arti |
|---|---|---|---|
| `input` | Tensor real, dimensi terakhir berukuran 2, stride terakhir 1, stride lain genap | wajib | pasangan (real, imag) |

- **Return:** tensor kompleks shape `input.shape[:-1]`, berbagi memori (uji: menulis `c[0] = 5+6j` mengubah tensor asal menjadi `[5.0, 6.0]`).
- **Jebakan `[dijalankan]`:** dimensi terakhir ≠ 2 → `RuntimeError: Tensor must have a last dimension of size 2`; stride terakhir ≠ 1 (mis. sesudah slicing/transpose) → `RuntimeError: Tensor must have a last dimension with stride 1` (perbaiki dengan `.contiguous()`); **bfloat16 → `NotImplementedError: view_as_complex is only supported for half, float and double tensors`** — model bf16 harus meng-cast q/k ke float32 sebelum jalur kompleks (seperti `xq.float()` di kode Llama asli). Docstring masih menyebut "only supported for float64 and float32", padahal float16 diterima di 2.16.0.
- **Pasangan yang dibentuk:** `x.reshape(..., d//2, 2)` memasangkan dimensi (0,1), (2,3), … → konvensi **berselang**.
- **Dokumentasi:** https://docs.pytorch.org/docs/stable/generated/torch.view_as_complex.html (status 200, halaman pengalihan).

### 4.3 Kartu fungsi `torch.view_as_real`

- **Signature:** `torch.view_as_real(input) -> Tensor`
- **Arti:** kebalikan `view_as_complex`: tensor kompleks (…) → real (…, 2). View, berbagi memori.

| Parameter | Tipe | Default | Arti |
|---|---|---|---|
| `input` | Tensor kompleks | wajib | hanya dtype kompleks |

- **Return:** shape `(*input.shape, 2)`; dtype float32 untuk complex64. Biasanya diikuti `.flatten(-2)` untuk kembali ke (…, d).
- **Jebakan:** memanggil pada tensor real → `TypeError: view_as_real is only supported for complex tensors` `[dijalankan]` (docstring: "only supported for tensors with complex dtypes"); hasilnya view, jadi operasi in-place memengaruhi tensor kompleks asal.
- **Dokumentasi:** https://docs.pytorch.org/docs/stable/generated/torch.view_as_real.html (status 200, halaman pengalihan).

### 4.4 Kartu fungsi `transformers.PretrainedConfig`

- **Fakta versi `[dijalankan]`:** di transformers 5.27.1 kelasnya bernama `PreTrainedConfig` (modul `transformers.configuration_utils`); `transformers.PretrainedConfig is transformers.PreTrainedConfig` → `True` (alias lama dipertahankan). Kartu sebaiknya memakai nama baru dan menyebut alias.
- **Signature `__init__`:** `PreTrainedConfig(transformers_version: str | None = None, architectures: list[str] | None = None, output_hidden_states: bool | None = False, return_dict: bool | None = True, dtype: str | torch.dtype | None = None, chunk_size_feed_forward: int = 0, is_encoder_decoder: bool = False, id2label=None, label2id=None, problem_type=None)`. Field arsitektur (mis. `hidden_size`, `max_position_embeddings`, `rope_parameters`) didefinisikan di subkelas sebagai argumen keyword-only, contoh `LlamaConfig(..., *, vocab_size=32000, hidden_size=4096, ..., max_position_embeddings=2048, ..., rope_parameters: RopeParameters | dict | None = None, ..., head_dim=None)`.
- **Metode utama:** `from_pretrained(pretrained_model_name_or_path, cache_dir=None, force_download=False, local_files_only=False, token=None, revision='main', **kwargs)`; `to_dict()`; `to_json_string(use_diff=True)`; `save_pretrained(save_directory, push_to_hub=False, **kwargs)`; `from_dict(config_dict, **kwargs)`; `get_text_config(decoder=None, encoder=None)` — penting untuk model multimodal 2026 yang menyimpan field teks di `text_config` (Gemma 4, Qwen3.5/4, Kimi K3, Mistral Large 4, GLM-5.4, MiniMax-M3).

| Parameter `from_pretrained` | Tipe | Default | Arti |
|---|---|---|---|
| `pretrained_model_name_or_path` | str / PathLike | wajib | repo id atau folder berisi `config.json` |
| `cache_dir` | str / PathLike / None | None | lokasi cache (kursus: `HF_HOME`) |
| `force_download` | bool | False | unduh ulang |
| `local_files_only` | bool | False | hanya cache lokal (dipakai di riset ini) |
| `token` | str / bool / None | None | untuk repo gated (Llama resmi) |
| `revision` | str | `'main'` | branch/tag/commit |

- **Jebakan:** (1) model multimodal: `config.max_position_embeddings` bisa tidak ada di level atas; pakai `config.get_text_config()`. (2) `config.rope_theta` **tidak ada** di v5 (lihat kartu config di bawah). (3) Muat config tidak mengunduh bobot; aman untuk lab "baca skema posisi".
- **Dokumentasi:** https://huggingface.co/docs/transformers/main_classes/configuration (tidak terbaca dari mesin ini saat riset; kartu disusun dari introspeksi).

### 4.5 Kartu `kind: 'config'`

**`max_position_embeddings`** (alias lama GPT-2: `n_positions`, `n_ctx`).
- Posisi terlatih: jumlah baris tabel (batas keras). RoPE/NoPE/ALiBi: panjang maksimum yang dinyatakan pembuat (sering = panjang sesudah scaling, mis. Llama 3.1 131.072 = 8 × 8192). Bukan ukuran tensor apa pun di model RoPE.
- Untuk tipe `yarn`/`longrope`/`llama3`, `transformers` memakai `max_position_embeddings` sebagai `original_max_position_embeddings` bila field itu tidak ada, dan memperingatkan agar `factor` diisi eksplisit.

**`rope_theta`** (gaya ≤ v4) → `rope_parameters["rope_theta"]` (v5).
- Base \(b\) dalam \(\theta_i=b^{-2i/d}\). Default `default_theta` = 10.000 (`RotaryEmbeddingConfigMixin`).
- `[dijalankan]` `LlamaConfig()` → `rope_parameters = {'rope_theta': 10000.0, 'rope_type': 'default'}`, `hasattr(config, 'rope_theta')` → `False`. Memuat `config.json` lama (gpt-oss-20b, SmolLM3-3B, Phi-4-mini, DeepSeek-V3) dengan `AutoConfig.from_pretrained(..., local_files_only=True)` memindahkan `rope_theta` ke dalam `rope_parameters`.
- Nilai nyata: §5.

**`rope_scaling`** (gaya ≤ v4) → digabung ke `rope_parameters` (v5); `config.rope_scaling` masih ada sebagai alias yang mengembalikan dict yang sama.
- Kunci `RopeParameters` (TypedDict, 5.27.1): `rope_theta`, `rope_type` (`default`, `linear`, `dynamic`, `yarn`, `longrope`, `llama3`, `proportional`, `axial`), `partial_rotary_factor`, `factor`, `original_max_position_embeddings`, `attention_factor`, `beta_fast`, `beta_slow`, `short_factor`, `long_factor`, `low_freq_factor`, `high_freq_factor`, `mscale`, `mscale_all_dim`, `truncate`, `mrope_section`.
- Kunci lama `type` diterjemahkan menjadi `rope_type` (`standardize_rope_params`). Bisa bersarang per jenis layer (Gemma 4).
- Contoh hasil normalisasi `[dijalankan]`: gpt-oss-20b → `{'beta_fast': 32.0, 'beta_slow': 1.0, 'factor': 32.0, 'original_max_position_embeddings': 4096, 'rope_type': 'yarn', 'truncate': False, 'rope_theta': 150000}`; DeepSeek-V3 → `{'beta_fast': 32, 'beta_slow': 1, 'factor': 40, 'mscale': 1.0, 'mscale_all_dim': 1.0, 'original_max_position_embeddings': 4096, 'type': 'yarn', 'rope_theta': 10000, 'rope_type': 'yarn'}`.

**`partial_rotary_factor`** (kartu tambahan yang disarankan): fraksi dimensi head yang diputar; gaya lama GPT-NeoX `rotary_pct`, MiniMax-M3 juga menulis `rotary_dim`. Di v5 dipindah ke `rope_parameters`.

**`no_rope_layers`** (kartu tambahan yang disarankan): daftar per layer, 1 = RoPE, 0 = NoPE (`self.use_rope = config.no_rope_layers[layer_idx]` di kode SmolLM3 dan Llama 4). Biasanya disertai `no_rope_layer_interval` 4.

### 4.6 Kode: sinusoidal `[dijalankan]`

```python
import math, numpy as np
def pe_sin(pos, d, base=10000.0):
    pe = np.zeros(d)
    for i in range(d // 2):
        w = base ** (-2 * i / d)          # omega_i
        pe[2 * i], pe[2 * i + 1] = math.sin(pos * w), math.cos(pos * w)
    return pe

def M(k, d, base=10000.0):                # PE(pos+k) = M(k) @ PE(pos)
    Mk = np.zeros((d, d))
    for i in range(d // 2):
        w = base ** (-2 * i / d); c, s = math.cos(k * w), math.sin(k * w)
        Mk[2*i:2*i+2, 2*i:2*i+2] = [[c, s], [-s, c]]
    return Mk

print(np.round(pe_sin(1, 8), 6))
err = max(np.abs(M(k, 16) @ pe_sin(p, 16) - pe_sin(p + k, 16)).max()
          for p in range(0, 200, 7) for k in [1, 3, 10, 77])
print(err)
```
Keluaran nyata:
```text
[0.841471 0.540302 0.099833 0.995004 0.01     0.99995  0.001    1.      ]
6.5503158452884236e-15
```

### 4.7 Kode: RoPE kompleks vs sin/cos, dua konvensi `[dijalankan]`

```python
import torch
def rope_complex(x, pos, base=10000.0):            # x: (T, d) float32, konvensi berselang
    T, d = x.shape
    inv_freq = 1.0 / base ** (torch.arange(0, d, 2, dtype=torch.float32) / d)
    freqs = torch.outer(pos.float(), inv_freq)       # (T, d/2)
    cis = torch.polar(torch.ones_like(freqs), freqs) # complex64 (T, d/2)
    xc = torch.view_as_complex(x.float().reshape(T, d // 2, 2))
    return torch.view_as_real(xc * cis).flatten(-2)  # (T, d)

def rotate_half(x):                                   # konvensi separuh (transformers)
    x1, x2 = x[..., : x.shape[-1] // 2], x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)

def rope_half(x, pos, base=10000.0):
    d = x.shape[-1]
    inv_freq = 1.0 / base ** (torch.arange(0, d, 2, dtype=torch.float32) / d)
    freqs = torch.outer(pos.float(), inv_freq)
    emb = torch.cat((freqs, freqs), dim=-1)
    return x * emb.cos() + rotate_half(x) * emb.sin()
```
Hasil uji (versi numpy float64 dan torch float32 di `compute.py`):
```text
complex vs sincos interleaved max err: 2.220446049250313e-16
norm preserved max diff: 8.881784197001252e-16
interleaved score: -4.676571258122178  half-split on permuted: -4.67657125812218  half-split WITHOUT permute: -5.800673221274893
rope_half(P x) == P rope_int(x) max err: 2.220446049250313e-16
torch polar path vs numpy max err (fp32): 1.905987432326839e-07 dtypes: torch.complex64 torch.complex64 torch.float32
HF apply_rotary_pos_emb vs manual half-split max err: 2.2315593239952136e-07 | cos shape (1, 5, 64)
```
Baris terakhir membandingkan `LlamaRotaryEmbedding` + `apply_rotary_pos_emb` dari `transformers` 5.27.1 dengan `rope_half` manual (float32).

Snippet torch di atas juga dijalankan persis seperti tertulis (`snippets.py`, T = 6, d = 64, seed 0):
```text
4.7 snippet: max|rope_half(Pq) - P rope_complex(q)| = 2.384185791015625e-07
4.7 snippet: scores equal: 3.814697265625e-06
4.7 snippet: relative scores (m, m-2): [-2.40354, -2.40354, -2.4036]
4.7 snippet: norm change: 4.76837158203125e-07
```
Skor relatif pada m = 500 bergeser di digit kelima: sudut \(m\theta\) yang dihitung dalam float32 kehilangan presisi saat m besar. Karena itu `LlamaRotaryEmbedding.forward` di 5.27.1 menghitung `freqs = position_ids[..., None].float() * self.inv_freq.to(device=x.device, dtype=torch.float)` secara eksplisit dalam float32, baru kemudian meng-cast `cos`/`sin` ke dtype input; jangan pernah menghitung sudut RoPE dalam bfloat16.

### 4.8 Kode: bucket T5 dan kemiringan ALiBi dari pustaka `[dijalankan]`

```python
import torch
from transformers.models.t5.modeling_t5 import T5Attention
from transformers.models.bloom.modeling_bloom import _get_alibi_slopes
rel = torch.tensor([-200, -128, -100, -20, -8, -7, -1, 0, 1, 7, 8, 20, 100, 128, 200])
print(T5Attention._relative_position_bucket(rel, bidirectional=True, num_buckets=32, max_distance=128).tolist())
print(T5Attention._relative_position_bucket(rel, bidirectional=False, num_buckets=32, max_distance=128).tolist())
print([round(v, 6) for v in _get_alibi_slopes(12, torch.device("cpu")).tolist()])
```
```text
[15, 15, 15, 10, 8, 7, 1, 0, 17, 23, 24, 26, 31, 31, 31]
[31, 31, 30, 17, 8, 7, 1, 0, 0, 0, 0, 0, 0, 0, 0]
[0.5, 0.25, 0.125, 0.0625, 0.03125, 0.015625, 0.007812, 0.003906, 0.707107, 0.353553, 0.176777, 0.088388]
```
(`_get_alibi_slopes` adalah fungsi privat BLOOM; untuk kode pendamping lebih aman menulis ulang rumusnya.)

### 4.9 Kode: frekuensi efektif PI / NTK / YaRN / llama3 `[dijalankan]`

```python
from transformers import LlamaConfig
from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS
cfg = LlamaConfig(hidden_size=512, num_attention_heads=8, head_dim=64, max_position_embeddings=131072,
                  rope_parameters={"rope_type": "yarn", "factor": 32.0, "original_max_position_embeddings": 4096,
                                   "rope_theta": 150000.0, "beta_fast": 32.0, "beta_slow": 1.0, "truncate": False})
inv_freq, attention_factor = ROPE_INIT_FUNCTIONS["yarn"](cfg)   # (32,), float
print(attention_factor, inv_freq[:4].tolist(), inv_freq[-4:].tolist())
```
```text
1.3465735902799727 [1.0, 0.6890442967414856, 0.4747820496559143, 0.32714587450027466] [9.242089618055616e-07, 6.368209142237902e-07, 4.38797854940276e-07, 3.023511396804679e-07]
```
`ROPE_INIT_FUNCTIONS` di 5.27.1 berisi `linear`, `dynamic`, `yarn`, `longrope`, `llama3`, `proportional`; tipe `default` dihitung oleh `compute_default_rope_parameters` di kelas rotary tiap model. Fungsi-fungsi ini privat (awalan `_`), jadi kode pendamping menuliskan rumusnya sendiri dan memakai pustaka hanya sebagai pembanding.

### 4.10 Kode: PCA tabel posisi GPT-2 di CPU `[dijalankan]`

```python
import glob, numpy as np
from safetensors import safe_open
f = glob.glob(".work/cache/hf/hub/models--openai-community--gpt2/snapshots/*/model.safetensors")[0]
with safe_open(f, framework="numpy") as sf:
    W = sf.get_tensor("wpe.weight").astype(np.float64)        # (1024, 768), hanya tensor ini yang dibaca
Xc = W - W.mean(0)
U, S, Vt = np.linalg.svd(Xc, full_matrices=False)
ev = S**2 / np.sum(S**2)
Z = Xc @ Vt[:3].T                                              # (1024, 3)
Z *= np.sign(Z[0])                                             # konvensi tanda: posisi 0 positif di tiap PC
Wn = W / np.linalg.norm(W, axis=1, keepdims=True); C = Wn @ Wn.T
print(np.round(ev[:5], 4), ev[:3].sum())
```
```text
[0.3341 0.3235 0.2463 0.0349 0.0195] 0.9038842850295394
```
Nama tensor di safetensors resmi adalah `wpe.weight` (tanpa awalan `transformer.`). Builder yang tidak punya cache bisa memakai `hf_hub_download("openai-community/gpt2", "model.safetensors")` (±523 MiB sekali unduh) atau, lebih hemat, membaca header safetensors lalu mengambil rentang byte `wpe.weight` saja (3 MiB) — resep kedua belum diuji di sini.

### 4.11 Kode: membaca skema posisi dari konfigurasi `[dijalankan]`

```python
from transformers import AutoConfig
c = AutoConfig.from_pretrained("openai/gpt-oss-20b", local_files_only=True)
tc = c.get_text_config()
print(type(c).__name__, tc.max_position_embeddings, tc.rope_parameters, getattr(tc, "layer_types", None)[:4])
```
Keluaran nyata (dipotong): `GptOssConfig 131072 {'beta_fast': 32.0, 'beta_slow': 1.0, 'factor': 32.0, 'original_max_position_embeddings': 4096, 'rope_type': 'yarn', 'truncate': False, 'rope_theta': 150000} ['sliding_attention', 'full_attention', 'sliding_attention', 'full_attention']`. Saat memuat, `transformers` mencetak peringatan agar `factor` dipakai alih-alih `original_max_position_embeddings`; peringatan ini normal.

## 5. Angka penting & praktik industri

### 5.1 Tabel model → skema posisi (deliverable 2 dan 6; bahan G7 dan preset `lab-rope-3d`)

Dibaca dari `config.json` di repo Hugging Face (cache proyek atau unduhan sesi ini) pada **24 Des 2026**; tanggal repo dari `HfApi().model_info(...).created_at` (repo lama 2022-03-02 adalah tanggal migrasi HF, jadi kolom tahun memakai tahun paper/rilis). "—" = field tidak ada. Model multimodal dibaca dari `text_config`.

| Model (repo) | Tahun / repo dibuat | Skema | θ | Scaling | Partial | Layer NoPE | max posisi |
|---|---|---|---|---|---|---|---|
| BERT-base (`google-bert/bert-base-uncased`) | 2018 | terlatih absolut | — | — | — | — | 512 |
| GPT-2 small (`openai-community/gpt2`) | 2019 | terlatih absolut (`wpe`) | — | — | — | — | 1024 (`n_positions`) |
| T5-small (`google-t5/t5-small`) | 2019 | bias relatif, 32 bucket (jarak maks. bawaan 128) | — | — | — | — | 512 (`n_positions`, nominal) |
| BLOOM-560m (`bigscience/bloom-560m`) | 2022-05-19 | ALiBi, 16 head | — | — | — | — | — |
| GPT-NeoX-20B (`EleutherAI/gpt-neox-20b`) | 2022-04-07 | RoPE | 10.000 (`rotary_emb_base`) | — | 0,25 (`rotary_pct`) | — | 2048 |
| Llama 2 7B (mirror `NousResearch/Llama-2-7b-hf`) | 2023-07-18 | RoPE | 10.000 (bawaan; field tidak ada) | null | — | — | 4096 |
| Mistral 7B v0.1 (`mistralai/Mistral-7B-v0.1`) | 2023-09-20 | RoPE (+ sliding window 4096) | 10.000 | — | — | — | 32.768 |
| Llama 3.1 8B Instruct (mirror `unsloth/…`) | 2024-07-23 | RoPE | 500.000 | `llama3`: factor 8, low 1, high 4, L_orig 8192 | — | — | 131.072 |
| Qwen2.5-7B (`Qwen/Qwen2.5-7B`) | 2024-09-15 | RoPE | 1.000.000 | — | — | — | 131.072 |
| DeepSeek-V3 (`deepseek-ai/DeepSeek-V3`) | 2024-12-25 | RoPE di 64 dim/head (MLA decoupled) | 10.000 | YaRN: factor 40, L_orig 4096, β 32/1, mscale 1/1 | `qk_rope_head_dim` 64 + nope 128 | — | 163.840 |
| Phi-4-mini-instruct (`microsoft/Phi-4-mini-instruct`) | 2025-02-19 | RoPE | 10.000 | `longrope`, L_orig 4096, 48 faktor | 0,75 | — | 131.072 |
| Llama 4 Scout 17B-16E (mirror `unsloth/…`; resmi gated, dibuat 2025-04-02) | 2025-04-05 | RoPE + NoPE | 500.000 | `llama3`: factor 16, low 1, high 1, L_orig 8192 | — | 12 dari 48 (tiap ke-4) + temperature tuning | 10.485.760 |
| Qwen3-8B (`Qwen/Qwen3-8B`) | 2025-04-27 | RoPE | 1.000.000 | null | — | — | 40.960 |
| Mistral Small 3.2 24B (`mistralai/Mistral-Small-3.2-24B-Instruct-2506`) | 2025-06-19 | RoPE | **1.000.000.000** | — | — | — | 131.072 |
| SmolLM3-3B (`HuggingFaceTB/SmolLM3-3B`) | 2025-07-08 | RoPE + NoPE | 5.000.000 | null (blog: sampai 128k dengan YaRN) | — | 9 dari 36 (tiap ke-4) | 65.536 |
| Kimi K2 Instruct (`moonshotai/Kimi-K2-Instruct`) | 2025-07-11 | RoPE (MLA) | 50.000 | YaRN: factor 32, L_orig 4096, β 1/1, mscale 1/1 | rope 64 + nope 128 | — | 131.072 |
| gpt-oss-20b (`openai/gpt-oss-20b`) | 2025-08-04 | RoPE (+ sliding 128 berselang) | 150.000 | YaRN: factor 32, L_orig 4096, β 32/1, `truncate` false | — | — | 131.072 |
| Qwen3.5-0.8B (`Qwen/Qwen3.5-0.8B`) | 2026-02-28 | RoPE di layer full (3:1 hibrida) | 10.000.000 | — (M-RoPE [11, 11, 10], interleaved) | 0,25 | — | 262.144 |
| Gemma 4 31B-it (`google/gemma-4-31B-it`) | 2026-03-11 | RoPE per jenis layer | sliding 10.000; full 1.000.000 | full: `proportional` | full 0,25 | — | 262.144 |
| DeepSeek-V4-Flash (`deepseek-ai/DeepSeek-V4-Flash`) | 2026-04-22 | RoPE (64 dim) | 10.000 (`compress_rope_theta` 160.000) | YaRN: factor 16, L_orig 65.536, β 32/1 | `qk_rope_head_dim` 64 dari head 512 | — | 1.048.576 |
| MiniMax-M3 (`MiniMaxAI/MiniMax-M3`) | 2026-06-02 | RoPE | 5.000.000 | — | 0,5 (`rotary_dim` 64 dari 128) | — | 1.048.576 |
| Kimi K3 (`moonshotai/Kimi-K3`) | 2026-06-13 | **NoPE** di 24 layer MLA; posisi dari 69 layer KDA | — | — | — | semua layer attention penuh (`mla_use_nope` true) | 1.048.576 |
| Mistral Large 4 (`mistralai/Mistral-Large-4-1T-A52B`) | 2026-09-30 | RoPE + NoPE | 10.000 | YaRN: factor 2048, L_orig 512, `attention_factor` 1,0 | rope 64 + nope 64 | 18 dari 72 (tiap ke-4) | 1.048.576 |
| GLM-5.4 (`zai-org/GLM-5.4`) | 2026-12-01 | RoPE berselang | 8.000.000 | — (M-RoPE [8, 12, 12]) | 1,0; `qk_rope_head_dim` 64 dari 256 | — | 1.048.576 |
| Qwen4-35B-A3B (`Qwen/Qwen4-35B-A3B`) | 2026-12-03 | RoPE di layer full (3:1 hibrida) | 10.000.000 | — (M-RoPE [11, 11, 10], interleaved) | 0,25 | — | 1.048.576 |

Pengamatan dari tabel (semua dicek dengan hitung):
- **YaRN: factor × L_orig = `max_position_embeddings` persis** untuk DeepSeek-V3 (40 × 4096 = 163.840), gpt-oss (32 × 4096 = 131.072), Kimi K2 (32 × 4096), DeepSeek-V4-Flash (16 × 65.536 = 1.048.576), Mistral Large 4 (2048 × 512 = 1.048.576). **Tipe `llama3` tidak:** Llama 3.1 8 × 8192 = 65.536 ≠ 131.072; Llama 4 Scout 16 × 8192 = 131.072 ≠ 10.485.760. Jangan menurunkan faktor dari rasio panjang untuk tipe ini.
- Nilai Mistral Large 4 (L_orig 512, factor 2048) tidak lazim; ditulis apa adanya dari `config.json`. Apakah itu mencerminkan panjang pretraining sungguhan belum diverifikasi (§15).
- **θ besar dan YaRN adalah dua strategi berbeda.** Keluarga DeepSeek dan Mistral Large 4 mempertahankan θ = 10⁴ lalu memakai YaRN; Qwen, Gemma, MiniMax, GLM, SmolLM3 menaikkan θ (10⁶–10⁷) dan memperpanjang konteks saat pretraining.
- Panjang gelombang pasangan paling lambat (head 128): θ 10⁴ → 54.410 token; 5·10⁵ → 2,56 juta; 10⁶ → 5,06 juta; 10⁷ → 48,8 juta; 10⁹ → 4,5 miliar `[dijalankan]`.

### 5.2 Angka acuan lain

| Besaran | Nilai | Sumber |
|---|---|---|
| Panjang gelombang sinusoidal | 2π sampai mendekati 10000·2π; d = 512: 6,28 … 60.611 | Vaswani §3.5 + hitung |
| Shaw: jarak potong | k = 16 (base), k = 8 (big); +1,3 / +0,3 BLEU | arXiv 1803.02155 |
| T5: bucket | 32 skalar per head, logaritmik sampai 128, dipakai bersama semua layer | arXiv 1910.10683 §2.1 + kode |
| ALiBi: biaya | memori mask n × L × L (paper: sampai ±100 MB ekstra); kecepatan dalam 1% (training) dan 3% (inferensi) dari sinusoidal | arXiv 2108.12409 |
| PI | sampai 32.768 token, ≤ 1000 langkah fine-tuning; LLaMA 7B–65B | arXiv 2306.15595 |
| YaRN | α = 1, β = 32 untuk Llama; \(\sqrt{1/t}=0{,}1\ln s+1\); Llama 2 s = 16 dan 32 → 64k/128k, fine-tuning 400 langkah (s = 16) + 200 langkah (s = 32) | arXiv 2309.00071 |
| Code Llama | base RoPE dinaikkan ke 1 juta; menurut YaRN setara s ≈ 88,6 (konteks 355k) | dikutip dari YaRN §4 |
| GPT-2 `wpe` | 90,4% varians di 3 PC; norma posisi 0 = 9,88, posisi 1023 = 0,118 | §2.7 `[dijalankan]` |

**Aturan praktis** (pola dari tabel, bukan hukum): (1) θ naik seiring target konteks, kecuali pada model yang memilih YaRN; (2) satu layer NoPE per empat layer adalah pola 2025–2026 yang paling sering terlihat; (3) partial rotary 0,25–0,75 umum pada model 2026; (4) perpanjangan konteks hampir selalu disertai fine-tuning atau pretraining tahap akhir pada data panjang — metode skala frekuensi saja jarang cukup.

**Biaya komputasi.** Positional encoding hampir tidak berpengaruh pada FLOPs: RoPE menambah beberapa perkalian elemen per Q/K per layer, YaRN tanpa biaya tambahan saat inferensi (cos/sin dihitung sekali), ALiBi menambah satu penjumlahan per skor. Dampak praktis terbesar ada pada **memori dan kernel**: ALiBi butuh bias per head; decoupled RoPE pada MLA (M17) memisahkan bagian yang diputar agar KV laten bisa di-cache.

## 6. Perkembangan terbaru 2025–2026

Dicek 24 Des 2026. Tanggal model = tanggal repo HF dibuat (bukan tanggal pengumuman).

| Tanggal | Perkembangan | Sumber primer | Mengapa penting |
|---|---|---|---|
| 30 Jan 2025 (v2 22 Okt 2025) | **"Rope to Nope and Back Again: A New Hybrid Attention Strategy"** (Yang dkk., Cohere): analisis RoPE, NoPE, QK-Norm untuk konteks panjang; arsitektur hibrida attention global + lokal; terdaftar di proceedings NeurIPS 2025 menurut hasil pencarian (halaman venue tidak dibuka) | arXiv 2501.18795 (abstrak dicek) | dasar pola "NoPE di sebagian layer" yang kemudian muncul di config |
| 19 Feb 2025 | Phi-4-mini: LongRoPE + partial rotary 0,75 | config.json | contoh LongRoPE di model terbuka |
| 2 Apr 2025 | Llama 4 Scout: `no_rope_layers` 12/48, `attn_temperature_tuning` (skala query di layer NoPE: \(\log(1+\lfloor (pos+1)/8192\rfloor)\cdot0{,}1+1\), dibaca dari kode `transformers`), `max_position_embeddings` 10.485.760 | config (mirror) + kode `modeling_llama4.py` 5.27.1 | NoPE + suhu sebagai resep konteks sangat panjang; halaman blog Meta tidak terbaca dari mesin ini |
| 19 Jun 2025 | Mistral Small 3.2: θ = 10⁹ | config.json | batas atas θ yang terlihat di config terbuka |
| 8 Jul 2025 | SmolLM3: NoPE dari Yang dkk. 2025, "selectively removing rotary position embeddings from every 4th layer"; konteks "up to 128k with NoPE and using YaRN" | blog HF smollm3 (markdown resmi di GitHub) + config | resep terbuka yang terdokumentasi lengkap |
| 4 Agu 2025 | gpt-oss: θ 150.000 + YaRN ×32 dengan `truncate: false` | config.json | YaRN di model OpenAI terbuka |
| 30 Okt 2025 | **Kimi Linear**: "we apply NoPE to all full attention (MLA) layers"; posisi diserahkan ke layer KDA; NoPE memungkinkan konversi MLA ke MQA saat inferensi dan menghindari penyetelan base/YaRN | arXiv 2510.26692 (HTML dicek) | NoPE penuh di layer global pada model hibrida |
| 2026 (≤ 5.27.1; v5.0.0 terbit 26 Jan 2026, versi persis pengenalan belum dicek) | transformers v5: `rope_theta` + `rope_scaling` → `rope_parameters`; tipe baru `proportional`, `axial`; parameter RoPE bisa bersarang per `layer_types` | introspeksi 5.27.1 (tanggal v5 dari FACTS) | kartu config dan kode pendamping harus memakai bentuk baru |
| 28 Feb 2026 – 3 Des 2026 | Qwen3.5 → Qwen4: θ 10⁷, partial 0,25, M-RoPE interleaved [11, 11, 10] di layer attention penuh model hibrida 3:1 | config.json | partial rotary + θ besar sebagai standar keluarga Qwen |
| 11 Mar 2026 | Gemma 4: RoPE per jenis layer; layer global `proportional` (hanya 25% frekuensi tertinggi diputar) | config.json + kode `_compute_proportional_rope_parameters` | sejalan dengan analisis Barbero dkk. tentang frekuensi rendah sebagai kanal semantik |
| 22 Apr 2026 | DeepSeek-V4: YaRN ×16 dari 65.536 ke 1.048.576; `compress_rope_theta` 160.000 untuk jalur terkompresi | config.json | perpanjangan konteks pada flagship sejuta token (detail M18) |
| 2 Jun – 30 Sep 2026 | MiniMax-M3 (partial 0,5), Kimi K3 (`mla_use_nope`), Mistral Large 4 (NoPE 18/72 + YaRN) | config.json | tiga resep berbeda di flagship terbuka |
| 1 Des 2026 | GLM-5.4: θ 8·10⁶, RoPE berselang, M-RoPE [8, 12, 12] | config.json | konvensi berselang masih hidup di 2026 |

**Riset 2025–2026 (abstrak dicek, klaim belum direplikasi):**
- *RoPE++ / "Beyond Real: Imaginary Extension of Rotary Position Embeddings for Long-Context LLMs"* (arXiv 2512.07525, 8 Des 2025): skor attention standar hanya memakai bagian real \(\mathrm{Re}[q\bar k e^{i\Delta\theta}]\); paper memasukkan kembali bagian imajiner sebagai skor kedua. Cocok sebagai kotak "tahukah kamu" di `s-rope` karena langsung menyambung ke penurunan.
- *MrRoPE: Mixed-radix Rotary Position Embedding* (arXiv 2601.22181, 28 Jan 2026): menyatukan metode perpanjangan RoPE sebagai konversi radiks; klaim tanpa fine-tuning >85% recall Needle-in-a-Haystack 128K.
- *CoPE: Clipped RoPE as A Scalable Free Lunch for Long Context LLMs* (arXiv 2602.05258, 5 Feb 2026): "soft clipping low-frequency components of RoPE".
- YaRN direvisi ke v3 pada 6 Feb 2026 (arXiv 2309.00071).

Pesan untuk halaman: pada 2026 pertanyaannya bukan lagi "RoPE atau ALiBi?", melainkan **berapa θ, berapa fraksi dimensi yang diputar, layer mana yang NoPE, dan resep perpanjangan apa** — semuanya terbaca dari `config.json`.

## 7. Spesifikasi lab interaktif

Semua angka lab dihitung di browser dari rumus di bawah, kecuali `lab-gpt2-posisi-nyata` (aset nyata). Semua vektor uji ada juga di sidecar `research/data/R11-posisi.json` (kunci disebut per lab). Notasi: \(\theta_i=\text{base}^{-2i/d}\), i berbasis 0.

### 7.1 `lab-tanpa-posisi` — Attention Tanpa Posisi (2D)

- **Tujuan / yang harus disadari:** "anjing menggigit orang" dan "orang menggigit anjing" tak terbedakan tanpa posisi: baris keluaran hanya berpindah tempat dan rata-ratanya sama persis. Begitu posisi (sinusoidal atau RoPE) diaktifkan — atau causal mask dinyalakan — keluaran "menggigit" berbeda di kedua kalimat.
- **Data:** embedding 4D buatan (diberi label "ilustratif"): anjing (1,0,1,0), menggigit (0,1,0,1), orang (1,1,0,0); opsional kucing (0,0,1,1), itu (0,0,0,1). \(W_Q=W_K=W_V=I\) agar perhitungan bisa diikuti tangan.
- **Algoritma:**
```text
X = embed(tokens)                               # (n, 4)
if posisi == "sinusoidal": X = X + PE[0..n-1]   # PE d=4, base 1e4
S = X @ X.T / sqrt(4)
if posisi == "rope": S[i][j] = rope(X[i], i) · rope(X[j], j) / sqrt(4)
if causal: S[i][j] = -inf untuk j > i
A = softmax_baris(S);  Y = A @ X
tampilkan A (heatmap), Y (batang per token), mean(Y)
```
- **Kontrol:** pilihan kalimat (preset 1 "anjing menggigit orang", preset 2 "orang menggigit anjing", tombol "acak urutan"); posisi ∈ {tidak ada (default), sinusoidal, RoPE}; checkbox causal mask (default mati); sorot token (default "menggigit").
- **Visual:** dua kolom berdampingan (kalimat A, kalimat B); heatmap A 3×3 dengan label token; vektor keluaran sebagai 4 batang per token; baris "menggigit" disorot; kotak "sama persis?" yang menyala hijau bila \(\max|Y_A[\text{menggigit}]-Y_B[\text{menggigit}]|<10^{-9}\).
- **Vektor uji** (`lab_tanpa_posisi`, `[dijalankan]`):
  1. Tanpa posisi, kalimat 1 → Y: anjing (0,81368; 0,49352; 0,50648; 0,18632); menggigit (0,49352; 0,81368; 0,18632; 0,50648); orang (0,72593; 0,72593; 0,27407; 0,27407).
  2. Tanpa posisi, kalimat 2 → baris sama dengan urutan terbalik; mean kedua kalimat sama.
  3. Sinusoidal d = 4 (PE baris 0: (0, 1, 0, 1); baris 1: (0,841471; 0,540302; 0,0100; 0,99995); baris 2: (0,909297; −0,416147; 0,019999; 0,9998)) → "menggigit" kalimat 1 (1,06014; 1,27686; 0,17975; 1,65068) vs kalimat 2 (0,97527; 1,54407; 0,08348; 1,59212).
  4. Causal, tanpa posisi → "menggigit" kalimat 1 (0,26894; 0,73106; 0,26894; 0,73106) vs kalimat 2 (0,37754; 1,0; 0,0; 0,62246); A kalimat 1 baris 2 = (0,26894; 0,73106; 0).
- **Kasus tepi:** token kembar ("anjing menggigit anjing") → dua baris identik tanpa posisi; satu token → A = [[1]]; n > 5 dibatasi.

### 7.2 `lab-sinusoidal` — Gelombang Sinusoidal (2D)

- **Yang harus disadari:** dimensi awal berosilasi cepat, dimensi akhir hampir konstan; dot product antar posisi hanya bergantung jarak dan meluruh tidak monoton; pergeseran k adalah rotasi yang sama untuk semua posisi.
- **Algoritma:** `PE[p][2i] = sin(p·θ_i)`, `PE[p][2i+1] = cos(p·θ_i)`, θ_i = base^(−2i/d). Panel kernel: `K(k) = Σ_i cos(k·θ_i) / (d/2)`. Panel bukti: pilih p dan k, tampilkan \(M_k PE(p)\) dan \(PE(p+k)\) berdampingan beserta galat.
- **Kontrol:** d ∈ {8, 16, 32, 64, 128, 256, 512} (default 64); base log-slider 10²–10⁶ (default 10⁴); panjang L 16–1024 (default 128); dimensi yang dikurvakan (multi-pilih, default 0, 1, 10, 30); p 0–L, k 0–L.
- **Visual:** heatmap posisi (sumbu y) × dimensi (sumbu x), skala divergen −1…1; di bawahnya kurva 3–4 dimensi terpilih; panel kanan kurva K(k) dengan titik k terpilih; label panjang gelombang \(\lambda_i\) saat hover.
- **Vektor uji** (`sinusoidal_vektor_uji`): d = 8 → PE(1) = (0,841471; 0,540302; 0,099833; 0,995004; 0,010000; 0,999950; 0,001000; 1,000000), PE(50) = (−0,262375; 0,964966; −0,958924; 0,283662; 0,479426; 0,877583; 0,049979; 0,998750); d = 64 → PE(0)·PE(k) = 32 / 30,9168 / 28,3039 / 23,9344 / 22,4139 / 19,3728 / 19,554 / 13,9061 / 9,0833 untuk k = 0, 1, 2, 4, 8, 16, 32, 64, 128 (kernel ternormalisasi = nilai/32); d = 512 → \(\lambda_0\) = 6,2832, \(\lambda_{255}\) = 60.611,48; galat pergeseran ≤ 10⁻¹².
- **Kasus tepi:** d ganjil tidak diizinkan; base < 2 dikunci; float64 di JS cukup.

### 7.3 `lab-rope-3d` — RoPE: Memutar Vektor (3D)

- **Yang harus disadari:** skor hanya bergantung selisih posisi (tombol "geser keduanya +Δ" tidak mengubah readout), dan tiap bidang berputar dengan kecepatan berbeda seperti jarum detik, menit, jam.
- **Data:** dua mode.
  - *Mode mainan:* d = 6 (3 bidang), \(\theta=(1;\;0{,}0464159;\;0{,}00215443)\) untuk base 10⁴.
  - *Mode model 260K:* stories260K punya head_size 64/8 = 8 → tepat 4 bidang dengan θ = (1; 0,1; 0,01; 0,001) (base 10⁴, konvensi berselang `run.c`), konteks 512; panjang gelombang 6,28 / 62,8 / 628 / 6.283 token, jadi dua bidang terlambat tidak pernah berputar penuh dalam 512 token. Preset ini menautkan lab ke model yang dipakai sepanjang kursus.
  - *Mode head nyata:* 3 bidang wakil dari head_dim 128 — pasangan i = 0, 32, 63 — dengan preset θ dari §5.1: 10⁴ (Llama 2, DeepSeek-V3/V4, Mistral Large 4), 5·10⁴ (Kimi K2), 10⁵ (SmolLM2-135M, config.json dicek; `rope_interleaved: false`), 1,5·10⁵ (gpt-oss), 5·10⁵ (Llama 3.1, Llama 4), 10⁶ (Qwen2.5, Qwen3, Gemma 4 global), 5·10⁶ (SmolLM3, MiniMax-M3), 8·10⁶ (GLM-5.4), 10⁷ (Qwen3.5, Qwen4), 10⁹ (Mistral Small 3.2). Base 10⁴ → θ = (1; 0,01; 1,1548·10⁻⁴), panjang gelombang 6,283 / 628,319 / 54.410 token; base 5·10⁵ → (1; 1,4142·10⁻³; 2,4551·10⁻⁶), 6,283 / 4.442,9 / 2.559.195,5.
- **Algoritma:**
```text
for plane i in 0..2:
   qi = q[2i] + j*q[2i+1]; ki = k[2i] + j*k[2i+1]
   q_rot_i = qi * exp(j*m*theta_i);  k_rot_i = ki * exp(j*n*theta_i)
   contrib_i = Re(q_rot_i * conj(k_rot_i))    # = Re(qi*conj(ki)*exp(j*(m-n)*theta_i))
score = sum_i contrib_i
heliks bidang i: titik (Re, Im, z=p) dari qi*exp(j*p*theta_i) untuk p = 0..P
```
- **Kontrol:** m 0–2000 (default 10), n 0–2000 (default 0); tombol "geser keduanya +Δ" (Δ 1–1000); mode (mainan/nyata); preset base; q dan k (preset u = (1,0,1,0,1,0); preset q2 = (0,6; 0,8; 1; 0; 0; 1), k2 = (1; 0; 0,6; 0,8; 0; 1)); jumlah posisi heliks P 50–2000; animasi putar.
- **Visual:** tiga lingkaran satuan bertumpuk sepanjang sumbu posisi (sumbu z), masing-masing dengan heliks tipis jejak ujung vektor; panah q (biru) di posisi m dan k (oranye) di posisi n; readout batang kontribusi per bidang + total; teks "skor bergantung pada m − n = …".
- **Vektor uji** (`rope_vektor_uji.d6_lab3d`, `[dijalankan]`), mode mainan, base 10⁴:
  1. u, (m, n) = (0, 0) → 3,0; (1, 0) → 2,539223; (2, 0) → 1,579538; (10, 0) → 1,054895.
  2. u, (100, 0) → 1,76846 dan (110, 10) → 1,76846 (geser keduanya +10: sama).
  3. u, (1000, 0) → −0,748348.
  4. q2/k2: (0, 0) → 2,2; (5, 3) → 0,69444; (7, 5) → 0,69444; (3, 5) → 2,000998 (arah penting).
  5. Sudut pada m = 10: (10; 0,464159; 0,021544) rad; putaran pada m = 1000: 159,15 / 7,387 / 0,343.
  6. Mode nyata, u, kernel 3 bidang: base 10⁴ Δ = 0/10/1000/100.000 → 3,0 / 1,155932 / 0,716647 / 0,087619; base 5·10⁵ → 3,0 / 1,160828 / 1,71832 / −1,028114.
- **Kasus tepi:** m atau n sangat besar (≥ 10⁶) → hitung sudut dengan `(m*theta) % (2π)` dalam float64; bidang dengan θ sangat kecil terlihat diam (itu pesan, bukan bug).

### 7.4 `lab-peta-kemiripan` — Peta Kemiripan Posisi (2D)

- **Yang harus disadari:** tiap skema menghasilkan "sidik jari" berbeda: sinusoidal/RoPE berupa pita Toeplitz berosilasi (hanya bergantung m − n), GPT-2 mirip tetapi tidak sempurna (dipelajari), ALiBi berupa gradien linear ke kiri bawah (causal), dan di luar panjang training: GPT-2 tidak terdefinisi, sinusoidal/RoPE tetap terhitung tetapi melewati wilayah yang belum pernah dilihat, ALiBi tetap linear.
- **Algoritma per panel (N × N, N default 256):**
```text
sin/RoPE:  S[m][n] = Σ_i cos((m-n)·θ_i) / (d/2)            # q=k=u per bidang
RoPE+isi:  S[m][n] = rope(q, m) · rope(k, n)  (q, k acak ber-seed)  # opsional
ALiBi:     S[m][n] = -slope_h · (m - n)  untuk n ≤ m, kosong untuk n > m
GPT-2:     S = cos64 (posisi 0, 16, …, 1008) dari aset; area ≥ 1024 diarsir abu "tidak ada baris"
garis putus: L_train (sin/RoPE/ALiBi), 1024 (GPT-2)
```
- **Kontrol:** skema (4 tab atau 2 × 2 grid); N 64–2048; d 16–256 (default 64); base (default 10⁴); head ALiBi 1–8 (slope 1/2…1/256); L_train 64–1024; toggle "RoPE dengan isi acak".
- **Visual:** heatmap simetris (sin, RoPE-u, GPT-2) atau segitiga (ALiBi); di bawahnya potongan satu baris (m tetap) sebagai kurva.
- **Vektor uji** (`kernel_posisi`, `alibi`, `gpt2_wpe.cos_samples`):
  1. Kernel d = 64, base 10⁴: Δ = 0 → 1; 1 → 0,96615; 2 → 0,8845; 5 → 0,7345; 10 → 0,65786; 50 → 0,48981; 100 → 0,55858; 500 → 0,20057; 1000 → 0,27894; 2000 → 0,02012.
  2. ALiBi head 1 dari 8 (slope 0,5): S[4][0] = −2, S[4][3] = −0,5; head 8 (slope 0,00390625): S[1000][0] = −3,90625.
  3. GPT-2 cos: (0, 16) = 0,4068; (96, 112) = 0,9619; (96, 608) = 0,4489; (100, 101) = 0,9990; (100, 1000) = −0,4120.
  4. Kernel d = 128 pada Δ = 4000: base 10⁴ → 0,00826; base 10⁶ → 0,2795.
- **Kasus tepi:** N besar → hitung kernel 1D sekali (fungsi Δ saja) lalu isi matriks Toeplitz; ALiBi n > m dibiarkan kosong (bukan 0).

### 7.5 `lab-gpt2-posisi-nyata` — Embedding Posisi GPT-2 Sungguhan (3D, aset nyata)

- **Yang harus disadari:** model menemukan sendiri struktur halus dan periodik (heliks) yang mirip rancangan sinusoidal; tiga arah saja menjelaskan 90% varians.
- **Aset `gpt2-wpe`** (resep untuk builder M11; data siap pakai ada di sidecar `gpt2_wpe`): sumber `openai-community/gpt2` (lisensi MIT) tensor `wpe.weight` (1024 × 768, float32). Langkah: pusatkan per kolom → SVD → koordinat 3 PC; **konvensi tanda: kalikan tiap PC dengan tanda koordinat posisi 0** (posisi 0 selalu positif); bulatkan 3 desimal. Juga: varians dijelaskan 10 PC, norma 1024 baris, matriks cosine 64 × 64 (posisi 0, 16, …, 1008; 2 desimal), dan 7 baris cosine penuh untuk posisi jangkar 0, 1, 100, 256, 512, 768, 1023 (3 desimal). Ukuran ±114 KB untuk seluruh sidecar; aset JS ±60–80 KB. NOTICE: "Diturunkan dari bobot GPT-2 (OpenAI), MIT; dihitung 24 Des 2026".
- **Algoritma lab:** gambar 1024 titik (atau tanpa posisi 0/1023) dengan warna gradasi posisi, garis penghubung berurutan; klik titik p → kurva cosine(p, ·) (dari `cos_rows_anchor` bila p jangkar, atau dari `cos64` untuk resolusi kasar); panel kecil batang varians PC1–PC10.
- **Kontrol:** toggle sembunyikan posisi 0 dan 1023 (default: posisi 0 tampil tetapi dengan label "pencilan"); rentang posisi (0–1023); pilih posisi jangkar; tombol "bandingkan dengan sinusoidal" (PCA 3D dari PE d = 768, dihitung di browser dengan `VEC.pca`).
- **Vektor uji** (`gpt2_wpe.samples`, `[dijalankan]`): varians 10 PC = 0,33411; 0,32350; 0,24628; 0,03485; 0,01949; 0,01038; 0,00755; 0,00684; 0,00466; 0,00337 (jumlah 3 = 0,90388). Koordinat (tanda konvensi): pos 0 (0,4448; 0,991; 3,1319); pos 1 (0,1455; 0,0061; 2,4226); pos 100 (2,1211; 0,7713; 1,9667); pos 512 (1,3301; 2,831; −0,5971); pos 768 (0,463; −3,1413; −0,8899); pos 1023 (−0,0358; −0,0178; −0,0824). Norma: pos 0 9,876; pos 1 5,192; median 3,372; pos 1023 0,118.
- **Kasus tepi:** builder yang menghitung ulang PCA dengan pustaka lain bisa mendapat tanda berbeda → wajib terapkan konvensi tanda; nilai varians tidak bergantung tanda.

### 7.6 `lab-ekstrapolasi` — Melampaui Panjang Training (2D)

- **Yang harus disadari:** di atas panjang training hanya pasangan berfrekuensi rendah yang menghasilkan sudut baru; PI menghapus semua sudut baru tetapi memampatkan semua frekuensi; NTK-aware melindungi frekuensi tinggi tetapi masih sedikit mengekstrapolasi; YaRN memilah per frekuensi dan menambah suhu.
- **Algoritma:**
```text
theta_i = base^(-2i/D), lambda_i = 2π/theta_i, i = 0..D/2-1
seen_i  = L * theta_i                         # sudut maks saat training
method none : theta'_i = theta_i
method PI   : theta'_i = theta_i / s
method NTK  : theta'_i = (base * s^(D/(D-2)))^(-2i/D)
method YaRN : r_i = L / lambda_i; gamma = ramp(r_i; alpha, beta)       # mode "paper"
              atau gamma_kode = 1 - clip((i - low)/(high - low), 0, 1),
                   low = D*ln(L/(beta*2π))/(2 ln base), high = D*ln(L/(alpha*2π))/(2 ln base)
              theta'_i = (1-gamma)*theta_i/s + gamma*theta_i;  suhu = 0.1*ln(s)+1
method llama3 (factor f, low_ff, high_ff, L): lambda < L/high_ff -> tetap; > L/low_ff -> /f; lainnya halus
new_i = k * L * theta'_i
pasangan "sudut baru" bila new_i > seen_i dan seen_i < 2π
```
- **Kontrol:** D ∈ {64, 128} (default 128); base preset (default 10⁴); L ∈ {2048, 4096 (default), 8192}; pengali k ∈ {1, 2, 4, 8} (default 4); metode ∈ {tanpa, PI, NTK-aware, YaRN, llama3}; s (default = k); α, β YaRN (default 1, 32); mode ramp YaRN (kode/paper).
- **Visual:** panel atas: batang log per pasangan (seen vs new), pasangan "sudut baru" merah; garis vertikal di pasangan pertama dengan λ > L; panel tengah: rasio θ′/θ per pasangan untuk semua metode (overlay); panel bawah: kurva γ paper vs kode.
- **Vektor uji** (`scaling_vektor_uji`, `[dijalankan]`):
  1. D = 128, base 10⁴, L = 4096: 18 pasangan λ > L, pertama i = 46, λ_63 = 54.410,14.
  2. Pasangan "sudut baru" untuk k = 2, 4, 8 (s = k): tanpa 18; PI 0; NTK 17.
  3. NTK D = 128, s = 8: b′ = 82.684,6226; rasio θ′/θ pada i = 0, 16, 32, 48, 63: 1,0; 0,5897; 0,3478; 0,2051; 0,125.
  4. YaRN konfigurasi gpt-oss (D 64, base 150.000, s 32, L 4096, kode, `truncate` false): batas 8,0928 dan 17,3980; θ′ empat pertama 1,0; 0,6890443; 0,4747820; 0,3271459; empat terakhir 9,2421·10⁻⁷; 6,3682·10⁻⁷; 4,3880·10⁻⁷; 3,0235·10⁻⁷; suhu 1,3465736.
  5. llama3 (Llama 3.1): 29 tetap, 29 dibagi 8, 6 dihaluskan.
- **Kasus tepi:** s ≤ 1 → tidak ada skala; D < 4 dilarang (eksponen D/(D−2)); `low == high` pada mode kode → tambah 0,001 (seperti `linear_ramp_factor`).

## 8. Spesifikasi gambar, diagram & storyboard video

Semua gambar digambar ulang sebagai SVG; angka diambil dari §2, §5, dan sidecar.

**G1 — Masalah kantong kata.** Dua baris ubin token: "anjing | menggigit | orang" dan "orang | menggigit | anjing". Panah dari kedua baris masuk ke satu "kantong" bertuliskan "self-attention tanpa posisi", keluar menjadi tiga vektor yang sama (gambar batang kecil identik, angka "menggigit = (0,49; 0,81; 0,19; 0,51)" dari §7.1). Panel kanan: ubin yang sama diberi label posisi 1, 2, 3 (warna gradasi) → dua keluaran berbeda. Teks: "Attn(PX) = P·Attn(X)". Sumber: contoh buatan modul.

**G2 — Tumpukan gelombang sinusoidal.** Enam kurva \(\sin(p\,\theta_i)\) untuk d = 64, base 10⁴, dimensi pasangan i = 0, 1, 4, 8, 16, 31, sumbu x posisi 0–200, ditumpuk vertikal; label kanan tiap kurva: \(\lambda_i\) = 6,28; 8,38; 19,87; 62,83; 628,3; 47.117 (dari \(2\pi\cdot10000^{2i/64}\); hitung ulang di skrip builder). Garis vertikal di pos 37 memotong semua kurva, titik potongnya membentuk "barcode" posisi 37. Diadaptasi dari gagasan Vaswani dkk. (2017) §3.5.

**G3 — Pohon taksonomi dan tempat penyuntikan.** Akar "Informasi posisi" → empat cabang:
- *Absolut di input* (sekali): sinusoidal (2017), terlatih (ConvS2S 2017, BERT 2018, GPT-2 2019).
- *Relatif di attention:* Shaw 2018 (key/value), bias T5 2019 (logit), ALiBi 2021/2022 (logit, tanpa parameter).
- *Rotary di Q/K setiap layer:* RoPE 2021 → partial rotary (GPT-NeoX 2022 … Qwen4 2026), skala konteks (PI, NTK, YaRN, llama3, LongRoPE), `proportional` (Gemma 4), M-RoPE (→ M34).
- *Tanpa posisi eksplisit (NoPE):* causal mask (Haviv 2022); NoPE di sebagian layer (SmolLM3, Llama 4, Mistral Large 4) atau semua layer global (Kimi Linear, Kimi K3).
Di sisi kanan, sketsa satu blok Transformer dengan tiga penanda: ① di embedding (absolut), ② di matriks skor (relatif/ALiBi), ③ di panah q dan k sebelum \(QK^\top\) (RoPE). Diadaptasi dari survei konsep di Su dkk. (2021) §2.

**G4 — Rotasi RoPE.** Kiri: bidang 2D, vektor q (biru) diputar sebesar \(m\theta\), k (oranye) sebesar \(n\theta\); busur sudut antara keduanya berlabel \((m-n)\theta\); catatan "panjang tidak berubah". Kanan: matriks \(R^8_{\Theta,m}\) 8 × 8 blok-diagonal dengan empat blok \(\begin{smallmatrix}\cos m\theta_i & -\sin m\theta_i\\ \sin m\theta_i & \cos m\theta_i\end{smallmatrix}\), sel nol abu-abu; di bawahnya baris kecil yang menunjukkan dua konvensi: berselang (0,1)(2,3)(4,5)(6,7) vs separuh (0,4)(1,5)(2,6)(3,7). Diadaptasi dari Su dkk. (2021) Gambar 1.

**G5 — Matriks bias ALiBi.** Dua heatmap 6 × 6 causal: head 1 (m = 1/2: nilai 0, −0,5, …, −2,5) dan head 8 (m = 1/256: hampir nol semua); segitiga atas diarsir "masked". Di bawah: rumus \(\mathrm{softmax}(q_iK^\top+m\cdot[-(i-1),\dots,0])\) dan deret kemiringan untuk 8 head. Diadaptasi dari Press dkk. (2022) Gambar 3.

**G6 — Penskalaan frekuensi.** Sumbu x pasangan i = 0…63 (head 128, base 10⁴, L = 4096, s = 8); sumbu y log₂(θ′/θ) dari 0 sampai −3. Kurva: PI (datar di −3), NTK (dari 0 turun ke −3 di i = 63), YaRN versi kode (0 sampai pasangan dengan r = 32, ramp, −3 untuk r < 1), llama3 dengan parameter Llama 3.1 (tiga zona). Garis vertikal "λ = L" di i = 46. Anotasi: "frekuensi tinggi: jangan diganggu", "frekuensi rendah: interpolasi". Diadaptasi dari Peng dkk. (2023) §3.

**G7 — Tabel model → skema posisi.** Linimasa 2018–2026 berisi 12–16 kartu model dari §5.1 (BERT, GPT-2, T5, BLOOM, GPT-NeoX, Llama 2, Llama 3.1, DeepSeek-V3, Phi-4-mini, Llama 4 Scout, Mistral Small 3.2, SmolLM3, gpt-oss, Gemma 4, Kimi K3, Mistral Large 4, Qwen4). Tiap kartu: ikon skema (tabel / bucket / garis miring / jam), θ, scaling, partial, NoPE, max posisi. Footer: "dibaca dari config.json, 24 Des 2026".

### Storyboard video kandidat `v-rope` — "RoPE memutar vektor untuk menyandikan jarak" (90 detik)

| Adegan | Durasi | Visual | Teks di layar / narasi | Data |
|---|---|---|---|---|
| 1 | 0–12 s | Dua kalimat berubin bertukar posisi, keluaran attention identik | "Tanpa posisi, attention tidak tahu siapa menggigit siapa." | §7.1 |
| 2 | 12–25 s | Satu vektor q di bidang 2D; posisi m bertambah, panah berputar \(m\theta\) | "RoPE tidak menambah apa-apa. Ia memutar." | θ = 1 |
| 3 | 25–42 s | q di m = 3 dan k di n = 1; lalu keduanya digeser ke 13 dan 11; busur \((m-n)\theta\) tetap; readout skor 1,346446 tidak berubah | "Geser keduanya: skor sama. Yang dihitung hanya jarak." | §2.5 contoh d = 4 |
| 4 | 42–60 s | Tiga bidang bertumpuk dengan kecepatan berbeda (jarum detik, menit, jam); heliks terbentuk sepanjang sumbu posisi | "Tiap pasang dimensi punya kecepatan sendiri: dekat diukur jarum cepat, jauh diukur jarum lambat." | mode nyata base 10⁴: λ 6,3 / 628 / 54.410 |
| 5 | 60–75 s | Jarum paling lambat melewati busur yang belum pernah ia capai saat training (merah) | "Di luar panjang training, jarum lambat masuk wilayah baru." | 18 dari 64 pasangan |
| 6 | 75–90 s | Tiga tombol PI / NTK / YaRN mengubah kecepatan jarum lambat; teks penutup | "Karena itu konteks diperpanjang dengan memperlambat jarum yang tepat." | §7.6 |

Video ini dibuat sebagai animasi halaman (canvas/SVG) dari data lab; bila video YouTube dipakai sebagai pendamping, pilih dari §12.

## 9. Kesalahan umum, miskonsepsi & tips debugging

### 9.1 Miskonsepsi wajib (spesifikasi) dan tambahan

| Miskonsepsi | Koreksi | Bukti untuk halaman |
|---|---|---|
| "Positional encoding ditambahkan sekali di awal lalu selesai." | Itu hanya benar untuk sinusoidal dan tabel terlatih. RoPE disuntikkan **di setiap layer** attention, pada Q dan K. Pada model dengan NoPE berselang, di 3 dari 4 layer. | §3.3 (Llama 3.1: 32 kali), §3.4 (SmolLM3: 27 dari 36) |
| "RoPE menambahkan vektor posisi ke embedding." | RoPE **memutar** q dan k; tidak ada penjumlahan, residual stream tidak berisi posisi dari RoPE. | §2.5; norma tetap (galat 10⁻¹⁶) |
| "Embedding posisi terlatih bisa dipakai untuk posisi yang lebih panjang." | Tidak ada barisnya: `IndexError` di posisi ≥ `n_positions`. Menambah baris = parameter baru yang belum dilatih. | §2.3 `[dijalankan]` |
| "Skema relatif selalu lebih baik." | Hasilnya bergantung tugas dan skala: Shaw +1,3 / +0,3 BLEU (kecil), Vaswani: terlatih ≈ sinusoidal, ALiBi unggul di ekstrapolasi perplexity tetapi bias kedekatannya bisa merugikan pengambilan jarak jauh, Kazemnejad: NoPE mengalahkan semuanya di tugas sintetis, dan model 2025–2026 mencampur RoPE dengan NoPE. | §2.4, §2.1, §6 |
| "Tanpa positional encoding model sama sekali tidak tahu posisi." | Decoder causal mendapat posisi implisit dari mask (Haviv dkk. 2022). Encoder dua arah memang tidak. | §2.1 |
| "`max_position_embeddings` pada model RoPE adalah ukuran tabel." | Hanya batas yang dinyatakan; RoPE tidak punya tabel. | §2.8 |
| "RoPE juga memutar V." | Tidak; hanya Q dan K. | kode `apply_rotary_pos_emb(q, k, cos, sin)` |
| "Dot product sinusoidal turun monoton dengan jarak." | Menurun secara umum tetapi berosilasi (d = 64: k = 16 → 19,37; k = 32 → 19,55). | §2.2 |
| "θ makin besar makin bagus." | θ besar memperlambat hampir semua pasangan; tanpa training pada konteks panjang, pasangan lambat jarang berputar sehingga tetap "baru" bagi model. θ dipilih bersama panjang training (pola tabel §5.1). | §5.1 |
| "YaRN hanya mengubah frekuensi." | YaRN = NTK-by-parts **plus** suhu attention \(\sqrt{1/t}=0{,}1\ln s+1\). | §2.6 |
| "RoPE bekerja karena meluruhkan skor dengan jarak." | Peluruhan dibuktikan RoFormer, tetapi Barbero dkk. (2024) berargumen itu bukan alasan inti. | §2.5 |

### 9.2 Tips debugging

1. **Uji relatif sebagai unit test:** `score(m, n) ≈ score(m+Δ, n+Δ)`. Toleransi float32 membesar dengan m (m = 500 sudah bergeser di digit kelima; §4.7). Uji di float64 untuk logika, float32 untuk presisi produksi.
2. **Uji norma:** \(\|R_mx\|=\|x\|\). Bila gagal, kemungkinan cos/sin tertukar atau tanda `rotate_half` salah (harus `cat((-x2, x1))`).
3. **Konvensi tertukar** (gejala: model hasil konversi menghasilkan teks kacau tanpa error): bandingkan keluaran fungsimu dengan `transformers.models.llama.modeling_llama.apply_rotary_pos_emb` pada q acak; bila beda, terapkan permutasi genap/ganjil → separuh pada baris W_q dan W_k (atau ganti konvensi).
4. **`view_as_complex` gagal:** bfloat16 → `NotImplementedError` (cast ke float32 dulu); stride → `.contiguous()`; dimensi terakhir harus 2 (`reshape(..., d//2, 2)`).
5. **Partial rotary:** di `transformers` (GPT-NeoX) bagian yang diputar adalah `q[..., :rotary_dim]` dan sisanya `q[..., rotary_dim:]` diteruskan apa adanya; memutar bagian yang salah menghasilkan model rusak tanpa error. Untuk tipe `proportional` (Gemma 4) panjang `inv_freq` tetap head_dim/2 dengan nol di ekor.
6. **Offset posisi saat generasi:** dengan KV cache, posisi token baru = panjang cache, bukan 0 (rincian M17). Dengan padding kiri dalam batch, `position_ids` harus dihitung dari `attention_mask` (pola `cumsum − 1`, juga dipakai BLOOM untuk ALiBi: `arange_tensor = ((attention_mask.cumsum(dim=-1) - 1) * attention_mask)[:, None, :]` di `modeling_bloom.py` 5.27.1).
7. **Nama parameter YaRN:** `beta_fast` (bawaan 32) adalah batas "jangan interpolasi" = β paper; `beta_slow` (bawaan 1) = α paper. Kimi K2 memakai `beta_fast` = `beta_slow` = 1, sehingga ramp-nya nyaris tangga (kode menambah 0,001 bila batas sama; pengamatan dari config, efeknya belum dianalisis).
8. **T5:** `relative_position = memory − query`; di decoder, key di masa depan dipetakan ke bucket 0 (tetapi tetap tertutup mask). Jangan membalik tanda.
9. **PCA:** tanda komponen sembarang; terapkan konvensi tanda sebelum membandingkan dengan vektor uji.
10. **Membaca config multimodal:** field posisi ada di `text_config`; gunakan `config.get_text_config()`.

## 10. Bank soal kuis

Format: pertanyaan; opsi A–D; **jawaban** = indeks 0-based; penjelasan. Soal hitungan ditandai (H). Semua angka dicek dengan Python.

1. (H) Pada sinusoidal dengan d = 512 dan base 10.000, berapa panjang gelombang pasangan dimensi i = 128?
   - A. 62,83 · B. 628,3 · C. 6.283 · D. 60.611
   - **Jawaban: 1.** \(\lambda=2\pi\cdot10000^{2\cdot128/512}=2\pi\cdot100=628{,}3\) token.
2. Self-attention tanpa informasi posisi dan tanpa mask menerima urutan token yang diacak. Apa yang terjadi pada keluarannya?
   - A. Tidak berubah sama sekali · B. Baris-baris keluaran teracak dengan permutasi yang sama · C. Berubah acak · D. Hanya token pertama yang berubah
   - **Jawaban: 1.** \(\mathrm{Attn}(PX)=P\,\mathrm{Attn}(X)\): isi tiap baris sama, hanya posisinya berpindah; rata-ratanya identik.
3. (H) RoPE dengan d = 2, θ = 1, q = (1, 0), k = (1, 0). Berapa skor \(q_m^\top k_n\) untuk m = 3, n = 1?
   - A. 0,540 · B. −0,416 · C. 1,000 · D. 0,909
   - **Jawaban: 1.** Skor \(=\cos((m-n)\theta)=\cos 2=-0{,}416\).
4. (H) Kemiringan ALiBi untuk model dengan 4 head adalah …
   - A. 1/2, 1/4, 1/8, 1/16 · B. 1/4, 1/16, 1/64, 1/256 · C. 1/4, 1/8, 1/16, 1/32 · D. 1, 1/2, 1/4, 1/8
   - **Jawaban: 1.** Deret geometrik mulai \(2^{-8/n}=2^{-2}=1/4\) dengan rasio yang sama: 0,25; 0,0625; 0,015625; 0,00390625.
5. (H) Di decoder T5 (32 bucket, jarak maksimum 128), key berada 20 token di kiri query (relative_position = −20). Bucket-nya?
   - A. 10 · B. 17 · C. 20 · D. 26
   - **Jawaban: 1.** Causal memakai 32 bucket, max_exact 16; \(16+\lfloor\ln(20/16)/\ln(128/16)\cdot16\rfloor=16+\lfloor1{,}72\rfloor=17\) (sama dengan keluaran pustaka).
6. (H) NTK-aware dengan head_dim 128, base 10.000, faktor s = 4. Berapa base baru?
   - A. 40.000 · B. ±40.890 · C. 160.000 · D. 10.000
   - **Jawaban: 1.** \(b'=10000\cdot4^{128/126}=40.889{,}9\). Bukan sekadar \(b\cdot s\), karena eksponen \(D/(D-2)\) membuat pasangan terakhir dibagi tepat s.
7. (H) YaRN dengan s = 16. Dengan berapa q dan k masing-masing dikalikan (lewat cos/sin) untuk menerapkan suhu?
   - A. 1,277 · B. 1,631 · C. 2,773 · D. 1,000
   - **Jawaban: 0.** \(\sqrt{1/t}=0{,}1\ln16+1=1{,}2773\); logit total terkalikan \(1{,}2773^2=1{,}631\).
8. GPT-2 small diberi input 1.500 token tanpa modifikasi. Apa yang terjadi?
   - A. Berjalan normal · B. Posisi di atas 1023 memakai baris terakhir · C. Error karena tabel `wpe` hanya punya 1024 baris · D. Posisi diulang dari 0 otomatis
   - **Jawaban: 2.** Embedding terlatih tidak punya baris di luar `n_positions`; lookup gagal (`IndexError`).
9. Pernyataan mana yang benar tentang RoPE di model gaya Llama?
   - A. Vektor posisi ditambahkan ke embedding token sekali di awal · B. Q, K, dan V diputar di layer pertama saja · C. Q dan K diputar di setiap layer attention, V tidak · D. Hanya K yang diputar
   - **Jawaban: 2.** `apply_rotary_pos_emb(q, k, cos, sin)` dipanggil di setiap layer; V tidak disentuh.
10. Bobot Llama asli Meta (konvensi berselang) dimuat langsung ke implementasi `rotate_half` (separuh-separuh) tanpa mempermutasi baris W_q dan W_k. Akibatnya?
   - A. Error shape saat memuat · B. Hasil identik karena RoPE relatif · C. Skor attention salah secara senyap; teks menjadi buruk tanpa error · D. Hanya kecepatan yang turun
   - **Jawaban: 2.** Shape sama, tetapi pasangan yang diputar berbeda; uji §2.5: −4,677 menjadi −5,801.
11. (H) DeepSeek-V4-Flash memakai YaRN dengan `factor` 16 dan `original_max_position_embeddings` 65.536. Berapa `max_position_embeddings` yang konsisten?
   - A. 655.360 · B. 1.048.576 · C. 4.194.304 · D. 262.144
   - **Jawaban: 1.** 16 × 65.536 = 1.048.576, sama dengan nilai di config. (Hubungan ini tidak berlaku untuk tipe `llama3`.)
12. PCA tiga dimensi dari tabel `wpe` GPT-2 menjelaskan ±90% varians dan PC1/PC2 berosilasi bergeser fase sementara PC3 bergerak lambat. Bentuk apa yang terlihat?
   - A. Garis lurus · B. Lingkaran tertutup · C. Heliks · D. Awan acak
   - **Jawaban: 2.** Dua komponen periodik + satu komponen monoton = heliks (sejalan dengan Yedidia 2023).

## 11. Latihan & rancangan kode pendamping

### 11.1 Latihan

1. **Bukti dan angka sinusoidal.** Tulis \(M_k\) untuk d = 4, cek \(M_3PE(5)=PE(8)\), lalu cari k ∈ [1, 200] dengan maksimum lokal pertama \(PE(0)\cdot PE(k)\) untuk d = 64. Tujuan: melihat kernel yang tidak monoton. Tingkat: `[dijalankan]`, < 1 detik.
2. **Dua konvensi RoPE.** Implementasikan RoPE berselang (`torch.polar` + `view_as_complex`) dan separuh-separuh (`rotate_half`), buktikan setara setelah permutasi, lalu ulangi di bfloat16 dan catat (a) error `view_as_complex`, (b) galat skor relatif pada m = 10⁴. Tingkat: `[dijalankan]`.
3. **Detektif config.** Untuk tiga repo (mis. `openai/gpt-oss-20b`, `HuggingFaceTB/SmolLM3-3B`, `google/gemma-4-31B-it`), muat `AutoConfig`, cetak `rope_parameters`, hitung panjang gelombang pasangan paling lambat, jumlah layer NoPE, dan cek apakah factor × L_orig = `max_position_embeddings`. Tingkat: `[dijalankan]` (hanya `config.json`, ±beberapa KB).

### 11.2 Berkas `code/` (modul M11)

| Berkas | Tujuan | Antarmuka | Tingkat | Keluaran yang diharapkan |
|---|---|---|---|---|
| `code/pe_sinusoidal.py` | tabel PE, matriks geser, kernel jarak | `pe_table(L, d, base=10000.0) -> np.ndarray (L, d)`; `shift_matrix(k, d, base) -> (d, d)`; `kernel(delta, d, base) -> float`; `main()` mencetak vektor uji | `[dijalankan]` | PE(1) d = 8 = `[0.841471 0.540302 0.099833 0.995004 0.01 0.99995 0.001 1.]`; galat geser ≈ 6,6e-15; dot d = 64 untuk k = 0, 1, 2, 4, 8 = 32; 30,9168; 28,3039; 23,9344; 22,4139 |
| `code/rope.py` | RoPE versi kompleks dan sin/cos, dua konvensi, uji sifat | `rope_complex(x, pos, base)`; `rope_half(x, pos, base)`; `rope_interleaved_sincos(x, pos, base)`; `interleaved_to_half_perm(d) -> LongTensor`; `test_equivalence()`, `test_relative()`, `test_norm()`, `test_against_transformers()` | `[dijalankan]` (< 5 detik, CPU) | galat kompleks vs sin/cos ≤ 1e-6 (float32) / ≈ 2e-16 (float64); skor (1,0) = (3,2) = (13,12) = 1,346446 untuk vektor uji d = 4; galat vs `apply_rotary_pos_emb` ≈ 2e-7 |
| `code/analisis_wpe_gpt2.py` | PCA tabel posisi GPT-2 di CPU + ekspor aset | `load_wpe(repo="openai-community/gpt2") -> (1024, 768)` lewat `safe_open`; `pca(W, k=10)`; `export_asset(path)` (koordinat 3D bertanda konvensi, varians, norma, cos 64 × 64, baris cos jangkar) | `[dijalankan]` (< 10 detik bila bobot sudah di cache; unduhan pertama ±523 MiB) | varians PC1–3 = 0,33411 / 0,32350 / 0,24628 (jumlah 0,90388); norma pos 0 = 9,876, pos 1023 = 0,118 |

Catatan builder: `code/rope.py` sebaiknya **mengimpor** fungsi dari `project/llm_mini/rope.py` setelah berkas itu ada, supaya satu implementasi dipakai di dua tempat; bila belum ada, salin dengan komentar "sinkron dengan project/llm_mini/rope.py".

### 11.3 Proyek benang merah `project/llm_mini/rope.py` (milik M11)

Status per 24 Des 2026: `project/llm_mini/` baru berisi `rng.py`; stub antarmuka dari orchestrator (FOUNDATION-SPEC §3.4) belum ada. Usulan antarmuka (dipakai M13 untuk GPT gaya Llama, M17 untuk KV cache, M38/M39 bila perlu):

```python
# project/llm_mini/rope.py — hanya bergantung pada torch
def rope_inv_freq(head_dim: int, base: float = 10000.0, partial_rotary_factor: float = 1.0,
                  scaling: dict | None = None) -> torch.Tensor:
    """(rot_dim // 2,) frekuensi theta_i; scaling meniru kunci rope_parameters transformers:
    {"rope_type": "linear"|"dynamic"|"yarn"|"llama3", "factor": ..., "original_max_position_embeddings": ...,
     "beta_fast": 32, "beta_slow": 1, "low_freq_factor": 1, "high_freq_factor": 4}."""

def build_rope_cache(seq_len: int, head_dim: int, base: float = 10000.0, partial_rotary_factor: float = 1.0,
                     scaling: dict | None = None, device=None) -> tuple[torch.Tensor, torch.Tensor]:
    """cos, sin berbentuk (seq_len, rot_dim), dihitung dalam float32; konvensi separuh (cat(freqs, freqs));
    untuk YaRN, cos/sin sudah dikalikan attention_factor."""

def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, positions: torch.Tensor | None = None,
               rot_dim: int | None = None) -> torch.Tensor:
    """x: (B, H, T, head_dim). Memutar x[..., :rot_dim], meneruskan sisanya. positions (B, T) atau None (= arange(T)).
    Untuk KV cache, positions = offset + arange(T_baru)."""

class RotaryEmbedding(torch.nn.Module):
    def __init__(self, head_dim: int, max_seq_len: int, base: float = 10000.0, partial_rotary_factor: float = 1.0,
                 scaling: dict | None = None): ...
    def forward(self, q: torch.Tensor, k: torch.Tensor, positions: torch.Tensor | None = None
                ) -> tuple[torch.Tensor, torch.Tensor]: ...
```

- **Tingkat verifikasi:** `[dijalankan]` — fungsi murni non-training; uji mandiri di `if __name__ == "__main__":` atau `project/tests/` (smoke test): kesetaraan dengan `transformers.apply_rotary_pos_emb` (≤ 1e-5), uji relatif (float64), uji norma, dan frekuensi YaRN/llama3 vs `ROPE_INIT_FUNCTIONS` (vektor uji §7.6).
- **Keputusan desain:** konvensi separuh dipilih agar bobot `transformers` (termasuk stories260K bila dikonversi lewat format HF) bisa dimuat tanpa permutasi; fungsi `interleaved_to_half_perm` disediakan untuk checkpoint gaya Meta/llama2.c. Model 260K (stories260K) memakai konvensi **berselang**: `run.c` llama2.c (dibaca 24 Des 2026, baris 270–281) menghitung `freq = 1.0f / powf(10000.0f, head_dim / (float)head_size)` dengan `head_dim = i % head_size` lalu memutar `vec[i]` dan `vec[i+1]`. Jadi `LM` (assets/js/lib/lm.js) dan `llm_mini` harus memakai permutasi bila memuat bobot itu ke fungsi separuh-separuh.
- Tidak ada training; berkas ini tidak butuh GPU.

## 12. Video YouTube terverifikasi

Semua lolos `node tools/yt-verify.mjs … --grep "rotary|RoPE|position|positional"` pada 24 Des 2026 (oEmbed 200, playability OK, embeddable). Transkrip tidak bisa diambil (YouTube meminta PO token), jadi bukti dari judul, deskripsi, dan chapter.

| ID | Judul persis | Kanal | Durasi | Tanggal | Bahasa | Bagian | Alasan cocok | Bukti |
|---|---|---|---|---|---|---|---|---|
| `o29P0Kpobz0` | Rotary Positional Embeddings: Combining Absolute and Relative | Efficient NLP | 11:17 | 2023-08-08 | Inggris | `s-relatif`, `s-rope` | absolut → relatif → RoPE → formulasi matriks → implementasi, persis alur modul | chapter 1:22 Absolute, 3:19 Relative, 5:51 Rotary, 7:56 Matrix formulation, 9:31 Implementation; deskripsi merujuk arXiv 2104.09864 dan blog EleutherAI |
| `GQPOtyITy54` | RoPE (Rotary positional embeddings) explained: The positional workhorse of modern LLMs | DeepLearning Hero | 14:06 | 2023-08-02 | Inggris | `s-sinusoidal`, `s-rope`, `s-ekstrapolasi` | membahas kelemahan sinusoidal, RoPE 2D lalu d dimensi, dan merujuk Position Interpolation | chapter 4:52 Sinusoidal embeddings, 5:53 Problem with sinusoidal, 8:50 Rope embeddings, 10:20 Rope beyond 2D; deskripsi merujuk arXiv 1706.03762, 2104.09864, 2306.15595 |
| `SMBkImDWOyQ` | How Rotary Position Embedding Supercharges Modern LLMs [RoPE] | Jia-Bin Huang | 13:39 | 2024-10-19 | Inggris | `s-buta-urutan`, `s-rope`, `s-ekstrapolasi` | dari "mengapa attention tidak cukup" sampai teknik generalisasi dan perpanjangan konteks | deskripsi: "1) Why attention mechanism in transformers is not sufficient … 3) Rotary position embedding, and 4) Techniques for long-context generalization and extension" |
| `1biZfFLPRSY` | Positional embeddings in transformers EXPLAINED \| Demystifying positional encodings. | AI Coffee Break with Letitia | 9:39 | 2021-07-12 | Inggris | `s-buta-urutan`, `s-sinusoidal` | pengantar ringan mengapa posisi dibutuhkan dan arti sinus–kosinus | chapter 00:00 What are positional embeddings?, 03:39 Requirements, 04:23 Sines, cosines explained |
| `dichIcUZfOw` | Visual Guide to Transformer Neural Networks - (Episode 1) Position Embeddings | Hedu AI by Batool Haider | 12:23 | 2020-12-08 | Inggris | `s-sinusoidal` | visualisasi intuitif embedding posisi sinusoidal untuk pemula | judul + deskripsi seri "Episode 1 - Position Embeddings" |

Kandidat yang dicari tetapi tidak dipakai: `ZMxVe-HK174` (CodeEmporium, "Positional Encoding in Transformer Neural Networks Explained", lolos verifikasi) — tumpang tindih dengan dua video sinusoidal di atas dan lebih banyak berisi kode notebook. Tidak ada video khusus YaRN/NTK yang dicari di sesi ini.

## 13. Referensi

### Paper
- Vaswani, A. dkk. (2017). *Attention Is All You Need*. NeurIPS 2017. https://arxiv.org/abs/1706.03762 — §3.4, §3.5, Tabel 3 baris (E) dibaca di https://ar5iv.labs.arxiv.org/html/1706.03762 [dicek]
- Gehring, J., Auli, M., Grangier, D., Yarats, D., Dauphin, Y. N. (2017). *Convolutional Sequence to Sequence Learning*. https://arxiv.org/abs/1705.03122 [dicek] (abstrak/metadata)
- Shaw, P., Uszkoreit, J., Vaswani, A. (2018). *Self-Attention with Relative Position Representations*. https://arxiv.org/abs/1803.02155 [dicek] (abstrak + isi ar5iv: clip k, k = 16/8, +1,3/+0,3 BLEU)
- Raffel, C. dkk. (2020). *Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer* (venue jurnal tidak dicek di sesi ini). https://arxiv.org/abs/1910.10683 [dicek] (§2.1 posisi, ar5iv)
- Su, J., Lu, Y., Pan, S., Murtadha, A., Wen, B., Liu, Y. (2021). *RoFormer: Enhanced Transformer with Rotary Position Embedding*. https://arxiv.org/abs/2104.09864 [dicek] (v5 8 Nov 2023; §3.2–3.4 ar5iv)
- Press, O., Smith, N. A., Lewis, M. (2022). *Train Short, Test Long: Attention with Linear Biases Enables Input Length Extrapolation*. https://arxiv.org/abs/2108.12409 [dicek] (HTML: kemiringan, biaya, 1024 → 2048)
- Haviv, A., Ram, O., Press, O., Izsak, P., Levy, O. (2022). *Transformer Language Models without Positional Encodings Still Learn Positional Information*. https://arxiv.org/abs/2203.16634 [dicek] (abstrak)
- Chen, S., Wong, S., Chen, L., Tian, Y. (2023). *Extending Context Window of Large Language Models via Positional Interpolation*. https://arxiv.org/abs/2306.15595 [dicek] (abstrak)
- Kazemnejad, A., Padhi, I., Natesan Ramamurthy, K., Das, P., Reddy, S. (2023). *The Impact of Positional Encoding on Length Generalization in Transformers*. https://arxiv.org/abs/2305.19466 [dicek] (abstrak)
- Peng, B., Quesnelle, J., Fan, H., Shippole, E. (2023; v3 6 Feb 2026). *YaRN: Efficient Context Window Extension of Large Language Models*. https://arxiv.org/abs/2309.00071 [dicek] (HTML v2: §2.3, §3.1–3.4, §4)
- Ding, Y. dkk. (2024). *LongRoPE: Extending LLM Context Window Beyond 2 Million Tokens*. https://arxiv.org/abs/2402.13753 [dicek] (metadata)
- Barbero, F., Vitvitskyi, A., Perivolaropoulos, C., Pascanu, R., Veličković, P. (2024; v3 13 Mei 2025). *Round and Round We Go! What makes Rotary Positional Encodings useful?* https://arxiv.org/abs/2410.06205 [dicek] (abstrak)
- Yang, B., Venkitesh, B., Talupuru, D., Lin, H., Cairuz, D., Blunsom, P., Locatelli, A. (2025). *Rope to Nope and Back Again: A New Hybrid Attention Strategy*. https://arxiv.org/abs/2501.18795 [dicek] (abstrak)
- Kimi Team (2025). *Kimi Linear* (arXiv 2510.26692), bagian "No Position Encoding (NoPE) for MLA Layers" dan "NoPE vs. RoPE". https://arxiv.org/html/2510.26692 [dicek]
- Liu, X., Song, Y., Liu, Z., Huang, Z., Guo, Q., Liu, Z., Lian, S., dkk. (2025). *Beyond Real: Imaginary Extension of Rotary Position Embeddings for Long-Context LLMs*. https://arxiv.org/abs/2512.07525 [dicek] (abstrak)
- Tian, Q., Zhu, W., Liu, X., Wang, X., Wang, R. (2026). *MrRoPE: Mixed-radix Rotary Position Embedding*. https://arxiv.org/abs/2601.22181 [dicek] (abstrak)
- Li, H., Ren, S., Yuille, A., Wang, F. (2026). *CoPE: Clipped RoPE as A Scalable Free Lunch for Long Context LLMs*. https://arxiv.org/abs/2602.05258 [dicek] (abstrak)
- Ning, A., Rangaraju, V., Kuo, Y.-L. (2025; v3 10 Jun 2026). *Visualizing LLM Latent Space Geometry Through Dimensionality Reduction*. https://arxiv.org/abs/2511.21594 [dicek] (abstrak)
- Nakanishi, K. M. (2025). *Scalable-Softmax Is Superior for Attention*. https://arxiv.org/abs/2501.19399 [dicek] (metadata saja; dirujuk komentar kode Llama 4 di `transformers` 5.27.1 untuk temperature tuning)

### Tulisan lain dan dokumentasi
- Yedidia, A. (21 Jul 2023). *GPT-2's positional embedding matrix is a helix*. LessWrong. https://www.lesswrong.com/posts/qvWP3aBDBaqXvPNhS/gpt-2-s-positional-embedding-matrix-is-a-helix [dicek]
- Hugging Face (2025). *SmolLM3* blog (markdown resmi). https://raw.githubusercontent.com/huggingface/blog/main/smollm3.md [dicek]
- bloc97 (2023). "NTK-Aware Scaled RoPE …", r/LocalLLaMA — dikutip lewat referensi [6] YaRN; tidak dibuka.
- Kode `transformers` 5.27.1 terpasang: `modeling_rope_utils.py`, `models/llama/modeling_llama.py`, `models/t5/modeling_t5.py`, `models/bloom/modeling_bloom.py`, `models/gptj/modeling_gptj.py`, `models/gpt_neox/modeling_gpt_neox.py`, `models/llama4/modeling_llama4.py`, `models/smollm3/modeling_smollm3.py` [dicek, lokal]
- llama2.c `run.c` (RoPE berselang). https://raw.githubusercontent.com/karpathy/llama2.c/master/run.c [dicek]
- Meta, `meta-llama/llama` `llama/model.py` (`precompute_freqs_cis`, `apply_rotary_emb`). https://raw.githubusercontent.com/meta-llama/llama/main/llama/model.py [dicek]
- PyTorch: https://docs.pytorch.org/docs/stable/generated/torch.polar.html, https://docs.pytorch.org/docs/stable/generated/torch.view_as_complex.html, https://docs.pytorch.org/docs/stable/generated/torch.view_as_real.html [dicek: status 200, halaman pengalihan; isi kartu dari docstring terpasang]
- Hugging Face config: https://huggingface.co/openai-community/gpt2/blob/main/config.json, https://huggingface.co/openai/gpt-oss-20b/blob/main/config.json, https://huggingface.co/HuggingFaceTB/SmolLM3-3B/blob/main/config.json, https://huggingface.co/google/gemma-4-31B-it/blob/main/config.json, https://huggingface.co/mistralai/Mistral-Small-3.2-24B-Instruct-2506/blob/main/config.json, https://huggingface.co/unsloth/Llama-4-Scout-17B-16E-Instruct/blob/main/config.json, https://huggingface.co/unsloth/Meta-Llama-3.1-8B-Instruct/raw/main/config.json, https://huggingface.co/NousResearch/Llama-2-7b-hf/raw/main/config.json, dan repo lain di §5.1 [dicek; sebagian dari cache proyek yang diunduh agent lain hari yang sama]

### Cara membaca paper terpenting
- **RoFormer (Su dkk. 2021).** Baca §3.1 (tujuan: skor sebagai fungsi m − n), §3.2 (kasus 2D dengan bilangan kompleks — inti modul), §3.4.1 (penurunan bentuk polar), lalu persamaan bentuk efisien (elemen demi elemen). Lewati eksperimen bahasa Mandarin pada bacaan pertama. Hati-hati: indeks θ di paper berbasis 1, di kode berbasis 0.
- **YaRN (Peng dkk. 2023).** Baca §2.3 (notasi g(m), h(θ), λ), lalu §3.1–3.4 sebagai urutan sejarah PI → NTK-aware → NTK-by-parts → Dynamic → YaRN. Persamaan 16, 18, 20, 21, 22 adalah yang dipakai lab. Bandingkan dengan `_compute_yarn_parameters` untuk melihat ramp atas indeks.
- **ALiBi (Press dkk. 2022).** §2 (mengapa sinusoidal/rotary/T5 gagal ekstrapolasi, Gambar 1), §3 (rumus dan kemiringan — dua paragraf), lalu §4 untuk angka. Perhatikan bahwa "ekstrapolasi" diukur dengan perplexity, bukan tugas pengambilan informasi.
- **Vaswani dkk. 2017 §3.5.** Hanya satu paragraf; baca bersama Tabel 3 baris (E). Kalimat "linear function of PE_pos" adalah bahan bukti pergeseran.
- **Haviv dkk. 2022 + Kazemnejad dkk. 2023.** Baca abstrak dan bagian probing/teori; catat skala eksperimennya sebelum menarik kesimpulan untuk LLM besar.

## 14. Glosarium modul

Istilah milik M11 (`meta.terms`, ditulis persis):
- **Positional encoding**: cara apa pun menyuntikkan informasi urutan ke Transformer, karena self-attention sendiri buta urutan (permutation-equivariant). Bisa di input (absolut), di logit attention (relatif), atau pada Q/K (rotary).
- **Sinusoidal positional encoding**: vektor posisi tetap \(PE_{(pos,2i)}=\sin(pos/10000^{2i/d})\), \(PE_{(pos,2i+1)}=\cos(\cdot)\), ditambahkan ke embedding token; panjang gelombang geometrik, dan \(PE(pos+k)\) adalah rotasi linear dari \(PE(pos)\) (Vaswani dkk. 2017).
- **Learned positional embedding**: tabel parameter berukuran (posisi maksimum × d) yang barisnya ditambahkan ke embedding token (GPT-2 `wpe` 1024 × 768); tidak bisa dipakai di luar jumlah barisnya.
- **Relative position bias**: skalar terlatih yang ditambahkan ke logit attention berdasarkan jarak key–query, biasanya lewat bucket (T5: 32 bucket, logaritmik sampai 128, per head, dipakai bersama di semua layer).
- **RoPE**: Rotary Position Embedding (Su dkk. 2021): memutar tiap pasangan dimensi q dan k sebesar \(m\theta_i\) dengan \(\theta_i=\text{base}^{-2i/d}\), sehingga skor attention hanya bergantung pada selisih posisi; diterapkan di setiap layer, menjaga norma.
- **ALiBi**: Attention with Linear Biases (Press dkk. 2022): menambah bias \(-m_h\cdot\text{jarak}\) ke logit attention dengan kemiringan tetap per head (\(2^{-8/n}\), …); tanpa embedding posisi, dirancang untuk ekstrapolasi.
- **NoPE**: No Positional Encoding: model (atau layer) tanpa posisi eksplisit; pada decoder causal posisi tetap bisa disimpulkan dari mask. Dipakai sebagian (tiap layer ke-4) atau di semua layer global pada model 2025–2026.
- **Position interpolation**: memperkecil indeks posisi dengan faktor s = L′/L agar konteks panjang dipetakan ke rentang posisi training (Chen dkk. 2023), \(f'(x,m)=f(x,mL/L')\).
- **YaRN**: "Yet another RoPE extensioN" (Peng dkk. 2023): interpolasi NTK-by-parts (frekuensi tinggi dibiarkan, rendah diinterpolasi, ramp di antaranya) ditambah suhu attention \(\sqrt{1/t}=0{,}1\ln s+1\).
- **Length extrapolation**: kemampuan model bekerja pada urutan lebih panjang dari yang dilihat saat training, tanpa (atau dengan sedikit) training tambahan.

Istilah tambahan (tidak dimiliki modul lain):
- **Permutation equivariance**: sifat \(F(PX)=P\,F(X)\); attention tanpa posisi dan tanpa mask memilikinya.
- **Panjang gelombang (wavelength) RoPE**: \(\lambda_i=2\pi/\theta_i\), jumlah token untuk satu putaran penuh pasangan i.
- **`rope_theta` / base**: konstanta b dalam \(\theta_i=b^{-2i/d}\); di transformers v5 disimpan di `rope_parameters["rope_theta"]`.
- **`rope_parameters`**: dict konfigurasi RoPE gaya transformers v5 (gabungan `rope_theta` + `rope_scaling`), bisa bersarang per jenis layer.
- **NTK-aware scaling**: perpanjangan konteks dengan mengganti base \(b'=b\cdot s^{D/(D-2)}\); frekuensi tertinggi tetap, terendah dibagi s.
- **Dynamic NTK**: NTK-aware dengan faktor yang dihitung ulang dari panjang input saat inferensi.
- **NTK-by-parts**: interpolasi per frekuensi berdasarkan rasio \(r=L/\lambda\) dengan batas α dan β; komponen frekuensi YaRN.
- **Partial rotary**: hanya fraksi `partial_rotary_factor` dari dimensi head yang diputar; sisanya tanpa posisi.
- **Proportional RoPE**: tipe `proportional` di transformers (Gemma 4): frekuensi dihitung atas seluruh head lalu hanya fraksi frekuensi tertinggi yang diputar, sisanya berfrekuensi nol.
- **LongRoPE**: perpanjangan konteks dengan faktor skala per dimensi hasil pencarian (`short_factor`, `long_factor`); dipakai Phi-4-mini.
- **Skala `llama3`**: aturan tiga zona Llama 3.1/4 (frekuensi tinggi tetap, rendah dibagi factor, tengah dihaluskan).
- **Konvensi berselang vs separuh-separuh**: dua cara memasangkan dimensi untuk diputar ((2i, 2i+1) vs (i, i+d/2)); setara bila bobot dipermutasi.
- **Suhu attention (YaRN)**: faktor pengali logit \(1/t\) untuk mengimbangi entropi attention yang naik di konteks panjang.

## 15. Catatan ketidakpastian & koreksi

### Koreksi terhadap spesifikasi M11
1. **Kartu `kind: 'config'` untuk `rope_theta` dan `rope_scaling`** — di transformers 5.27.1 kedua field digabung menjadi `rope_parameters` (TypedDict `RopeParameters`); `config.rope_theta` tidak ada sebagai atribut, `config.rope_scaling` hanya alias. `config.json` lama tetap terbaca (dinormalisasi `standardize_rope_params`). Usul: kartu config bernama "`rope_parameters` (dulu `rope_theta` + `rope_scaling`)", ditambah kartu `partial_rotary_factor` dan `no_rope_layers`. Bukti: introspeksi `LlamaConfig()` dan `AutoConfig` (§4.5).
2. **`transformers.PretrainedConfig`** — nama kelas kini `PreTrainedConfig`; `PretrainedConfig` alias yang identik (`is` → True). Kartu sebaiknya memakai nama baru dan menyebut alias.
3. **"Panjang gelombang dari \(2\pi\) sampai \(10000\cdot2\pi\)"** — kalimat paper bersifat pendekatan; panjang gelombang maksimum sebenarnya \(2\pi\cdot10000^{(d-2)/d}\) (d = 512: 60.611, bukan 62.832). Halaman boleh mengutip paper sambil memberi angka tepat.
4. **Outline `s-peta-skema` "partial rotary"** — Gemma 4 bukan partial rotary biasa: tipe `proportional` memutar 25% frekuensi **tertinggi** dari spektrum head penuh (panjang gelombang maksimum ±188 token di layer global), berbeda dari Qwen3.5/Qwen4/MiniMax-M3 yang menghitung frekuensi atas dimensi yang diputar saja.
5. **Deliverable 5 "rujukan bila ada analisis terbit sebelumnya"** — ada: Yedidia (LessWrong, 2023) dan arXiv 2511.21594 (2025); angka kami mereplikasi klaim "90% varians di 3D".

### Koreksi terhadap catatan pramuka S2
- "NoPE di sebagian layer — pengusul tidak diverifikasi": kini terverifikasi bahwa SmolLM3 mengutip Yang dkk. 2025 (Cohere, arXiv 2501.18795) untuk NoPE tiap layer ke-4.
- "`mla_use_nope` Kimi K3": artinya sejalan dengan Kimi Linear ("NoPE to all full attention (MLA) layers"); config K3 tidak memuat `rope_theta` sama sekali.
- "Partial rotary 0,25 (Gemma 4, Qwen3.5+)": benar untuk Qwen3.5+, tetapi Gemma 4 memakai `proportional` (lihat koreksi 4).
- S2 tidak menyebut YaRN Mistral Large 4 secara angka: `factor` 2048 dengan L_orig 512 (lihat ketidakpastian di bawah).
- "ALiBi tidak ada di cfg yang dibuka": benar untuk model 2023–2026 yang dibuka; BLOOM (2022) memakai ALiBi.

### Belum terverifikasi / sumber bertentangan
- **Norma 0,118 untuk posisi 1023 GPT-2**: angka nyata, tetapi penjelasan "baris terakhir tidak pernah menerima gradien karena tidak ada token yang melihatnya dan prediksinya tidak punya target dalam jendela 1024" adalah dugaan kami; Yedidia juga mencatat keanehan posisi terakhir tanpa menjelaskannya.
- **Mistral Large 4 `factor` 2048, `original_max_position_embeddings` 512**: ditulis apa adanya dari config; apakah ini panjang pretraining nyata atau konvensi implementasi belum dicek di model card/laporan teknis.
- **`compress_rope_theta` DeepSeek-V4 (160.000)**: arti persisnya (θ untuk jalur KV terkompresi?) belum dibaca dari laporan teknis; serahkan ke M18.
- **Llama 4**: halaman blog Meta tidak terbaca dari mesin ini; config dibaca dari mirror unsloth (repo resmi gated). Nama "iRoPE" hanya terlihat di sumber sekunder pada hasil pencarian; jangan dipakai sebagai istilah resmi tanpa membuka sumber Meta. Mekanisme temperature tuning dibaca dari kode `transformers`; komentar di `modeling_llama4.py` 5.27.1 merujuk https://huggingface.co/papers/2501.19399 (metadata arXiv dicek verifikator: Nakanishi, *Scalable-Softmax Is Superior for Attention*, 31 Jan 2025; isi paper belum dibaca).
- **Gemma 4 `proportional` = p-RoPE Barbero dkk.?** Mekanismenya serupa (memotong frekuensi rendah), tetapi keterkaitan resmi tidak ditemukan.
- **Llama 2 / Llama 3.1 / Llama 4** dibaca dari mirror (NousResearch, unsloth); nilai cocok dengan catatan pramuka S2, tetapi bukan repo resmi.
- **NTK-aware asli** (posting Reddit bloc97) dan **Dynamic NTK** (posting Reddit emozilla) tidak dibuka; rumus diambil dari perumusan di paper YaRN.
- **Venue** beberapa paper (YaRN, ALiBi, Kazemnejad, T5 JMLR, RoPE++, MrRoPE, dan NeurIPS 2025 untuk Yang dkk. "Rope to Nope" yang disebut di §6) tidak dicek di halaman venue; tulis tahun arXiv saja di halaman.
- **Hasil Kazemnejad dkk.** berasal dari model kecil dan tugas sintetis; jangan digeneralisasi ke LLM produksi.
- **Dokumentasi HF `main_classes/configuration`** tidak terbaca dari mesin ini; kartu disusun dari introspeksi.
- **Resep unduh rentang byte `wpe.weight` saja** (tanpa mengunduh 523 MiB) belum diuji.

### Log verifikasi (24 December 2026)

Verifikator independen. Lint awal `ok: true` (0 error, 0 peringatan). Cakupan terhadap spesifikasi lengkap: 6 lab masing-masing dengan algoritma dan ≥ 3 vektor uji; G1–G7 plus storyboard `v-rope`; empat kartu `meta.fns` dengan signature dari versi terpasang (torch 2.16.0+cpu, transformers 5.27.1); kartu config `max_position_embeddings`/`rope_theta`/`rope_scaling`; 10 istilah; 7 deliverable; 4 penurunan wajib; 4 miskonsepsi wajib. Skrip pemeriksa ada di `.work/scratch/verifikasi-M11/` (`configs.py`, `numeric.py`, `extra.py`). Tidak ada training yang dijalankan.

| # | Klaim | Verdict | Sumber | Perubahan |
|---|---|---|---|---|
| 1 | Signature `torch.polar(abs, angle, *, out=None)`, `view_as_complex(input)`, `view_as_real(input)`; pesan galat bf16, stride, dimensi terakhir, dtype `polar`; float16 diterima (complex32) | benar | docstring + uji torch 2.16.0+cpu | tambah pesan `TypeError` `view_as_real` pada tensor real (§4.3) |
| 2 | Signature `PreTrainedConfig.__init__`, `from_pretrained`, `to_json_string`, `save_pretrained`, `get_text_config`; `PretrainedConfig is PreTrainedConfig` | benar | `inspect.signature`, transformers 5.27.1 | — |
| 3 | `LlamaConfig()` → `rope_parameters` {'rope_theta': 10000.0, 'rope_type': 'default'}, tanpa atribut `rope_theta`, `rope_scaling` alias; 16 kunci `RopeParameters`; isi `ROPE_INIT_FUNCTIONS`; `default_theta = 10_000.0` di `RotaryEmbeddingConfigMixin`; tipe `axial` dikenal | benar | introspeksi + source 5.27.1 | — |
| 4 | Kutipan baris `freqs` di `LlamaRotaryEmbedding.forward` | salah kutip (minor) | source 5.27.1: `freqs = position_ids[..., None].float() * self.inv_freq.to(device=x.device, dtype=torch.float)` | kutipan §4.7 diperbaiki |
| 5 | Kutipan pola `cumsum` untuk `position_ids`/ALiBi di BLOOM | salah kutip (minor, makna sama) | `modeling_bloom.py` 5.27.1 | kutipan §9.2 butir 6 diperbaiki |
| 6 | Keluaran bucket T5 (15 nilai dua arah dan causal), hitungan tangan n = 16/20/32/64/100, causal −20 → 17 | benar | `T5Attention._relative_position_bucket` dijalankan ulang | — |
| 7 | Kemiringan ALiBi 12 head versi BLOOM (`_get_alibi_slopes(num_heads, device)`) | benar | dijalankan ulang | — |
| 8 | YaRN konfigurasi gpt-oss: `attention_factor` 1,3465735902799727, θ′ empat pertama/terakhir, batas 8,0928/17,398, tabel γ paper vs kode | benar | `ROPE_INIT_FUNCTIONS["yarn"]` + hitung ulang Python | — |
| 9 | `llama3` (Llama 3.1): 29 tetap, 29 dibagi 8, 6 dihaluskan | benar | `ROPE_INIT_FUNCTIONS["llama3"]` | — |
| 10 | Vektor uji sinusoidal (PE d = 8 untuk pos 1/2/5/50, dot d = 64, λ d = 512, λ G2) | benar | hitung ulang Python | — |
| 11 | Vektor uji RoPE d = 4 (1,346446; 0,655893; 0,343657), d = 6 mode mainan, mode nyata 3 bidang, kernel d = 64 dan d = 128 | benar | hitung ulang Python | — |
| 12 | Vektor uji `lab-tanpa-posisi` (tanpa posisi, sinusoidal d = 4, causal) | benar | hitung ulang Python | — |
| 13 | NTK b′ (s = 8: 82.684,6; s = 4: 40.889,9), rasio θ′/θ, suhu YaRN s = 32/16, faktor LongRoPE 1,1902, 18 pasangan tak terlihat (mulai 46, λ₆₃ = 54.410), panjang gelombang terlambat per θ, Gemma 4 `proportional` (64 pasangan, 188,3 token; frekuensi atas `head_dim` penuh, sisanya nol) | benar | hitung ulang Python + source `_compute_proportional_rope_parameters` | — |
| 14 | PCA `wpe` GPT-2: 10 varians, 3 PC = 90,39%, tanpa posisi 0 = 91,06%, norma (9,876 / 0,118 / median 3,372), cosine, koordinat bertanda, pergantian tanda 7/7/1; sidecar `gpt2_wpe` cocok | benar | safetensors di cache proyek + numpy | — |
| 15 | GPT-2 `n_positions=8` + 9 token → `IndexError: index out of range in self` | benar | dijalankan ulang | — |
| 16 | config.json 2018–2024: BERT 512, GPT-2 1024, T5 32 bucket, BLOOM-560m 16 head, GPT-NeoX-20B (`rotary_pct` 0,25, base 10⁴), Llama 2 (tanpa `rope_theta`), Mistral 7B, Llama 3.1 (`llama3`), Qwen2.5, DeepSeek-V3 (YaRN ×40), Falcon-7B `alibi: false`, RoBERTa 514, SmolLM2-135M θ 10⁵; tanggal repo | benar | huggingface.co `raw/main/config.json` + API `createdAt` | — |
| 17 | config.json 2025: Phi-4-mini (longrope, 48 faktor, partial 0,75), Llama 4 Scout (mirror; repo resmi dibuat 2025-04-02, gated), Qwen3-8B, Mistral Small 3.2 θ 10⁹, SmolLM3 (NoPE 9/36), Kimi K2 (β 1/1), gpt-oss-20b/120b | benar | idem | — |
| 18 | config.json 2026: Qwen3.5-0.8B, Gemma 4 31B-it, DeepSeek-V4-Flash, MiniMax-M3, Kimi K3 (69 KDA + 24 MLA, `mla_use_nope`), Mistral Large 4 (NoPE 18/72, YaRN ×2048 dari 512), GLM-5.4, Qwen4-35B-A3B: θ, scaling, partial, NoPE, jumlah layer, tanggal repo | benar | idem | §3.4: catatan bahwa `compress_ratios` DeepSeek-V4-Flash berisi 44 entri untuk 43 layer |
| 19 | arXiv ID, judul, penulis, dan tahun 19 paper (termasuk 2501.18795, 2510.26692, 2512.07525, 2601.22181, 2602.05258, 2511.21594, 2501.19399); tanggal versi RoFormer v5 (8 Nov 2023), Barbero v3 (13 Mei 2025), Yang v2 (22 Okt 2025), YaRN v3 (6 Feb 2026), 2511.21594 v3 (10 Jun 2026) | benar | halaman abs arXiv | penulis ditambahkan untuk 4 entri 2025–2026 di §13 |
| 20 | Shaw: k = 16 (base, representasi unik per layer dan head), k = 8 (big), +1,3/+0,3 BLEU, "no further improvement", k ≥ 2 tanpa banyak variasi | benar | ar5iv 1803.02155 | — |
| 21 | ALiBi: 1,3B dilatih 1024 = sinusoidal 2048 pada uji 2048, 11% lebih cepat dan hemat memori; m "set and not learned"; slope terlatih "did not yield strong extrapolation results" dan 3% lebih lambat; selisih kecepatan 1% (training) / 3% (inferensi); 100 MB memori ekstra; puncak ±2× L, tetap kuat sampai 10.000 token | benar | ar5iv 2108.12409 | — |
| 22 | YaRN: fine-tuning 400 langkah (s = 16) + 200 langkah (s = 32); Code Llama s ≈ 88,6 (355k); passkey > 99% di seluruh 128k untuk 7B/13B; NTK-aware sebagian dimensi "out-of-bound"; Qwen 7B memakai Dynamic NTK | benar | arxiv.org/html/2309.00071v2 | — |
| 23 | PI: sampai 32768 token, ≤ 1000 langkah, LLaMA 7B–65B, batas ∼600× lebih kecil | benar | abs 2306.15595 | — |
| 24 | Vaswani: "nearly identical" (Tabel 3 baris E), panjang gelombang 2π … 10000·2π, "linear function of PE_pos", "may allow the model to extrapolate" | benar | ar5iv 1706.03762 | — |
| 25 | Haviv ("still competitive", "number of predecessors"); Kazemnejad (NoPE mengungguli PE eksplisit, bisa merepresentasikan PE absolut dan relatif); Barbero ("unlikely to be the core reason", Gemma 7B, frekuensi tertinggi vs terendah) | benar | abs arXiv | — |
| 26 | Yedidia (21 Jul 2023): "90% of the variance" di gpt2-small, posisi 0 dan 1023 pencilan, heliks di semua varian kecuali gpt2-xl; 2511.21594: "high-dimensional helical structure" | benar | LessWrong + abs arXiv | — |
| 27 | Kimi Linear "we apply NoPE to all full attention (MLA) layers"; SmolLM3 "every 4th layer" (mengutip Yang dkk. 2025) dan "up to 128k with NoPE and using YaRN" | benar | arXiv HTML 2510.26692; blog `smollm3.md` | — |
| 28 | Temperature tuning Llama 4 (`log1p(floor((pos+1)/floor_scale))*attn_scale+1`, `floor_scale` 8192, `attn_scale` 0,1) dan rujukan arXiv 2501.19399 | benar (sebelumnya "belum dibuka") | source `modeling_llama4.py` 5.27.1 + config mirror + metadata arXiv | §15 dan §13 diperbarui |
| 29 | Video `o29P0Kpobz0`, `GQPOtyITy54`, `SMBkImDWOyQ`, `1biZfFLPRSY`, `dichIcUZfOw` (dan cadangan `ZMxVe-HK174`): judul, kanal, durasi, tanggal | benar; semua lolos (oEmbed 200, playability OK, embeddable) | `tools/yt-verify.mjs` | — |
| 30 | Lisensi GPT-2 MIT; `project/llm_mini/` baru berisi `rng.py`; model 260K: 8 head, head 8, konteks 512 | benar | API HF; isi folder; FACTS.md | — |
| 31 | Yang dkk. terbit di NeurIPS 2025 | tidak bisa diverifikasi (halaman venue tidak dibuka) | — | ditambahkan ke daftar venue belum dicek di atas |

Ringkasan: 31 kelompok klaim diperiksa (±150 nilai individual); tidak ada kesalahan substansi; 2 salah kutip kode minor sudah diperbaiki; 1 klaim venue tetap belum terverifikasi. Belum dicek ulang (risiko rendah): nomor baris `run.c` (270–281), teks peringatan `ComplexHalf`, kalimat docstring `view_as_complex` tentang float64/float32, varians PCA posisi 0–511 saja, alasan NoPE Kimi Linear (konversi ke MQA, tanpa penyetelan base/YaRN), dan peringatan `original_max_position_embeddings` saat memuat config.

### Fakta lintas modul
- transformers 5.27.1: `rope_theta` + `rope_scaling` digabung menjadi `config.rope_parameters` (TypedDict `RopeParameters`); `hasattr(LlamaConfig(), "rope_theta")` → False, `config.rope_scaling` alias; `PretrainedConfig is PreTrainedConfig` → True — introspeksi [mesin], 2026-12-24
- transformers 5.27.1 `ROPE_INIT_FUNCTIONS` = linear, dynamic, yarn, longrope, llama3, proportional; `RopeParameters.rope_type` juga mengenal `default` dan `axial`; `LlamaRotaryEmbedding` menghitung `freqs` eksplisit dalam float32 lalu meng-cast cos/sin ke dtype input — source terpasang [mesin], 2026-12-24
- torch 2.16.0: `torch.view_as_complex` menolak bfloat16 (`NotImplementedError`), menerima float16, mensyaratkan dimensi terakhir 2 dengan stride 1; `torch.polar` mensyaratkan dtype `abs` dan `angle` sama — dijalankan [mesin], 2026-12-24
- GPT-2 `wpe` (1024 × 768): PCA 3 komponen = 90,39% varians (33,41 / 32,35 / 24,63%); norma posisi 0 = 9,876, median 3,372, posisi 1023 = 0,118 — safetensors openai-community/gpt2 + numpy [mesin], 2026-12-24
- GPT-2 dengan `n_positions=8` menolak input 9 token dengan `IndexError: index out of range in self` — dijalankan transformers 5.27.1 [mesin], 2026-12-24
- `rope_theta` di config.json: Llama 2 10⁴ (bawaan), Llama 3.1 5·10⁵ (`llama3` factor 8, L_orig 8192), Llama 4 Scout 5·10⁵ (`llama3` factor 16), Qwen2.5/Qwen3 10⁶, Mistral Small 3.2 10⁹, SmolLM3 5·10⁶, gpt-oss 150.000 (YaRN ×32, L_orig 4096), Kimi K2 50.000 (YaRN ×32), DeepSeek-V3 10⁴ (YaRN ×40), DeepSeek-V4-Flash 10⁴ (YaRN ×16, L_orig 65.536), Qwen3.5/Qwen4 10⁷ (partial 0,25), MiniMax-M3 5·10⁶ (partial 0,5), GLM-5.4 8·10⁶ (berselang), Mistral Large 4 10⁴ (YaRN ×2048, L_orig 512) — huggingface.co config.json, 2026-12-24
- Layer NoPE di config: SmolLM3-3B 9/36, Llama 4 Scout 12/48 (mirror), Mistral Large 4 18/72 (semua tiap layer ke-4, `no_rope_layers` 0 = NoPE); Kimi K3 `mla_use_nope: true` tanpa `rope_theta` — huggingface.co config.json, 2026-12-24
- Gemma 4 (31B, E2B): `rope_parameters` per jenis layer — sliding θ 10⁴ `default`, full θ 10⁶ `proportional` faktor 0,25; di head global 512 hanya 64 dari 256 pasangan berputar (panjang gelombang maks. 188,3 token) — config.json + transformers 5.27.1, 2026-12-24
- Untuk YaRN di DeepSeek-V3, gpt-oss, Kimi K2, DeepSeek-V4-Flash, Mistral Large 4: factor × L_orig = `max_position_embeddings` persis; untuk tipe `llama3` (Llama 3.1, Llama 4 Scout) tidak — hitung dari config.json, 2026-12-24
- Bucket T5 (32 bucket, jarak 128): dua arah 16 + 16, 8 eksak + 8 logaritmik; causal −20 → 17, −100 → 30, ≤ −128 → 31; dua arah +1 → 17, +100 → 31 — transformers 5.27.1 `_relative_position_bucket` [mesin], 2026-12-24
- ALiBi: kemiringan \(2^{-8/n}\) berderet geometrik (8 head 1/2 … 1/256), tetap; model 1,3B dilatih 1024 menyamai sinusoidal dilatih 2048 pada uji 2048, 11% lebih cepat dan hemat memori — arXiv 2108.12409, 2026-12-24
- YaRN: ramp α = 1, β = 32 (Llama), \(\sqrt{1/t}=0{,}1\ln s+1\); `transformers` meramp atas indeks pasangan (bukan atas r seperti paper) dan mengalikan cos/sin dengan `attention_factor` (s = 32 → 1,3466) — arXiv 2309.00071 + transformers 5.27.1, 2026-12-24
- Position Interpolation: LLaMA 7B–65B sampai 32.768 token dengan ≤ 1000 langkah fine-tuning; batas interpolasi ±600× lebih kecil dari ekstrapolasi — arXiv 2306.15595, 2026-12-24
- Shaw dkk. 2018: clip k = 16 (base), 8 (big); +1,3 BLEU EN–DE, +0,3 EN–FR; relatif + absolut tidak menambah — arXiv 1803.02155, 2026-12-24
- Vaswani dkk. 2017: embedding posisi terlatih vs sinusoidal "nearly identical results" (Tabel 3 baris E) — ar5iv 1706.03762, 2026-12-24
- Kimi Linear: NoPE di semua layer MLA; posisi diserahkan ke KDA — arXiv 2510.26692, 2026-12-24
- SmolLM3: NoPE tiap layer ke-4 mengikuti Yang dkk. 2025; konteks sampai 128k dengan YaRN — blog HF (markdown resmi), 2026-12-24
- Model 260K (llama2.c `run.c`): RoPE berselang, base 10.000; head 8 → θ = 1; 0,1; 0,01; 0,001 — github.com/karpathy/llama2.c run.c, 2026-12-24
- Video RoPE/posisi lolos yt-verify: `o29P0Kpobz0` (Efficient NLP, 11:17), `GQPOtyITy54` (DeepLearning Hero, 14:06), `SMBkImDWOyQ` (Jia-Bin Huang, 13:39), `1biZfFLPRSY` (AI Coffee Break, 9:39), `dichIcUZfOw` (Hedu AI, 12:23) — tools/yt-verify.mjs, 2026-12-24
