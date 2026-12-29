# R29 — Retrieval-Augmented Generation
> Riset swarm • Tanggal: 2026-12-24 • Modul: modules/m29-rag/ • Status: final

## 0. Ringkasan untuk builder

1. **Inti modul dalam satu kalimat:** RAG memindahkan pengetahuan dari bobot (memori parametrik) ke teks yang dicari saat pertanyaan datang (memori non-parametrik), sehingga model bisa menjawab tentang dokumen pribadi dan baru serta menunjukkan sumbernya. Rumus asli Lewis dkk. (2020) dipakai sebagai jembatan matematis: \(p(y\mid x)\approx\sum_{z\in\text{top-}k}p_\eta(z\mid x)\,p_\theta(y\mid x,z)\) (§2.2).
2. **Korpus lab = dokumen fiktif "Perpustakaan Kota Arunika"** (10 dokumen, 1.701 kata, 2.988 token o200k, 50 pertanyaan uji termasuk 6 yang tak terjawab), ditulis sendiri oleh riset ini dan disimpan di sidecar `research/data/R29-rag.json`. Sengaja fiktif: model mana pun tidak mungkin tahu isinya dari bobot. Ada dokumen lama (denda Rp1.000, 2024) dan pengumuman baru (denda Rp500 sejak 1 Des 2026) supaya konflik versi bisa dialami. Lihat §15 tentang hubungannya dengan `korpus-mini-id` milik M28.
3. **Aha 1 — rantai terlemah.** Pada 10 jawaban nyata Qwen2.5-0.5B (base, CPU, greedy) dengan 3 chunk teratas: 4 benar penuh, 1 sebagian, 5 salah. Salahnya tersebar di tahap berbeda: Q07 salah karena chunk "mahasiswa = anggota pelajar" tidak masuk 3 chunk teratas (peringkat 2 sesudah RRF, lalu didorong keluar oleh reranker); Q35 salah walau chunk renovasi ada di konteks (generasi); Q02 mengutip sitasi valid tetapi mencampur jam ruang anak 16.00 (sintesis). Lab 3D harus memperlihatkan ini per stasiun.
4. **Aha 2 — skor mirip ≠ menjawab.** Untuk pertanyaan tak terjawab "parkir sepeda motor?", logit reranker tertinggi 3,18 (median pertanyaan terjawab 4,32) karena chunk parkir mobil/sepeda sangat relevan topiknya. Kalimat halusinasi "perpustakaan menyediakan parkir sepeda motor gratis" punya cosine 0,93 terhadap chunk yang disitasinya. Semua kalimat jawaban (didukung atau tidak) ber-cosine 0,77–0,97 → cosine tidak bisa dipakai sebagai detektor dukungan.
5. **Aha 3 — reranker tidak tahu tanggal.** Untuk "denda saat ini", BM25 menaruh pengumuman 2026 di peringkat 1, tetapi reranker mmarco menaikkan peraturan 2024 (Rp1.000) ke peringkat 1. Kebaruan harus ditangani metadata (tanggal, status "digantikan"), bukan relevansi.
6. **Hasil chunking terukur (BM25, 44 pertanyaan terjawab, k=3):** chunk tetap 16 kata tanpa tumpang-tindih → hanya 27% pertanyaan yang buktinya utuh di suatu chunk, temuan 20%; 32 kata → 64%, dengan tumpang-tindih 16 → 89%; 256 kata → 100% tetapi ±528 kata (±927 token) masuk prompt, hampir sepertiga korpus. Chunk kecil memotong bukti; chunk besar membuang token.
7. **Rumus wajib chunk:** \(N=1+\lceil (D-c)/(c-o)\rceil\) chunk dan \(T=D+(N-1)\,o\) token indeks (dicek dengan simulasi). Default OpenAI file search 800/400 → indeks ≈ 2× korpus (D = 1 juta → 2.499 chunk, 1.999.200 token).
8. **Rerank pada korpus lab:** RRF(BM25, dense) → 20 kandidat → cross-encoder `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1` (Apache-2.0, 117,6 juta parameter, dilatih mMARCO yang memuat Bahasa Indonesia): hit@1 0,841 → 0,886; MRR@20 0,917 → 0,939. Lima pertanyaan naik, tiga turun: reranker membantu rata-rata, tidak selalu.
9. **Evaluasi dua tingkat** dengan definisi Ragas (docs, Ragas 0.4.4): context precision@K \(=\sum_k(\text{Precision@}k\cdot v_k)/\#\text{relevan di top-}K\); context recall = klaim acuan yang didukung konteks / total klaim acuan; faithfulness = klaim jawaban yang didukung konteks / total klaim jawaban. Contoh lima chunk [1,0,1,0,0] → 0,8333; [0,0,1,0,1] → 0,3667.
10. **RAG vs konteks panjang = perhitungan, bukan ideologi.** Titik impas marginal \(D^*=k\,c\,p_{in}/p_{read}\): Sonnet 5.6 (cache hit 0,05×) dengan k=5, c=400 → 40.000 token. Korpus lebih kecil: masukkan semuanya + cache bisa lebih murah per pertanyaan; lebih besar: RAG hampir selalu lebih murah. Pada 800K token, 100 pertanyaan: RAG ±US$0,83 vs konteks panjang ber-cache ±US$10,24 (Sonnet 5.6) atau ±US$20,32 (GPT-6.2 Sol, karena tarif "Long" > 272K token).
11. **Jebakan harga 2026 yang wajib muncul di kalkulator:** OpenAI GPT-6.x menggandakan harga input (dan 1,5× output) bila input > 272.000 token; Claude Haiku 5.5 naik 5× bila prompt > 100.000 token; Claude 4.6+ lainnya flat sampai 1M; Gemini 4 hanya cache implisit, dan mulai 12 Jan 2027 tulis cache dikenai 1,25×. Snapshot wajib bertanggal 24 Des 2026.
12. **Fitur sitasi API (dicek 24 Des 2026):** Anthropic Citations (dokumen dipecah per kalimat; `cited_text` tidak dihitung token output; tidak kompatibel dengan structured outputs → 400) dan blok `search_result` (GA 8 Agu 2025); OpenAI `file_search` (anotasi `file_citation`, `max_num_results` 1–50, bobot hybrid); Gemini File Search (rilis 6 Nov 2025, anotasi `file_citation`, penyimpanan gratis) dan Grounding with Google Search (anotasi `url_citation`).
13. **Contextual retrieval (Anthropic, 19 Sep 2024):** konteks 50–100 token per chunk menurunkan kegagalan top-20 5,7% → 3,7% (−35%); + BM25 kontekstual → 2,9% (−49%); + rerank → 1,9% (−67%). Sebutkan kondisinya (rata-rata domain, embedding Gemini Text 004, metrik 1 − recall@20).
14. **2026: "agentic search".** Dua paper Mei 2026 (arXiv 2605.15184, 2605.05242) melaporkan grep/akses korpus langsung oleh agent sering mengalahkan retrieval vektor pada benchmark mereka. Ajarkan sebagai pergeseran dari "satu kali top-k" ke loop pencarian, bukan "vektor sudah mati".
15. **Lab paling bernilai:** `lab-cek-dukungan` (jawaban nyata model kecil + jawaban rancangan, label emas vs pemeriksa heuristik vs cosine) dan `lab-rerank` (slider ambang abstain dari logit reranker: pada t = 0, 10/44 pertanyaan terjawab salah ditolak dan hanya 2/6 tak terjawab ditolak dengan benar).
16. **Jebakan teknis bagi builder:** `bm25s` metode `lucene` tidak memakai faktor \((k_1+1)\) (skor 0,4× versi Robertson pada k1 = 1,5, peringkat sama); granite r2 termuat bf16 di CPU (lambat) → `model_kwargs={'dtype': torch.float32}`; `SentenceSplitter` llama-index memotong "08.00" karena titik dianggap akhir kalimat, dan metadata ikut memakan jatah `chunk_size`.
17. **Tingkat verifikasi:** semua angka korpus lab `[dijalankan]` di CPU (inferensi, tanpa training). API vendor `[tidak dijalankan: API berbayar]`; kode llama-index `[smoke]` dengan embedding/LLM tiruan.

## 1. Urutan pengajaran yang direkomendasikan

Peta anatomi: segmen yang disorot adalah **konteks/prompt** (`seg-tokenizer` sebagai pintu masuk teks hasil ambil) dan cincin luar "pengetahuan eksternal"; tidak ada bagian model yang diubah. Pertanyaan pemandu dibuka di atas: "Model tidak tahu isi dokumen kantormu…".

| # | Anchor | Isi | Lab / gambar | Menit |
|---|---|---|---|---|
| 1 | `s-kenapa-rag` | Memori parametrik vs non-parametrik; empat alasan (pengetahuan pribadi, kebaruan, sitasi, biaya); yang tidak diselesaikan retrieval; rumus RAG-Sequence/RAG-Token dengan contoh angka | video IBM (opsional) | 15 |
| 2 | `s-pipeline-rag` | Tahap indeks vs tahap query; keputusan di tiap stasiun; anatomi jawaban gagal | **G1**, `lab-pipeline-rag-3d` | 25 |
| 3 | `s-chunking` | Rumus N dan T; tetap vs struktur vs semantik vs late chunking; default vendor/framework; jebakan Bahasa Indonesia ("08.00") | **G2**, `lab-chunking` | 20 |
| 4 | `s-query` | Query rewriting, HyDE, multi-query + RRF, dekomposisi; biaya tambahan per query | **G3** (bagian kiri) | 12 |
| 5 | `s-rerank` | Ambil banyak lalu urutkan ulang; hasil terukur; reranker ≠ kebenaran/kebaruan; ambang abstain | `lab-rerank` | 15 |
| 6 | `s-jawaban-bersitasi` | Template prompt bersumber; instruksi sitasi & abstain; fitur sitasi API tiga vendor; cek dukungan | `lab-cek-dukungan` | 20 |
| 7 | `s-rag-lanjutan` | Contextual retrieval (angka resmi), metadata & tanggal, GraphRAG, RAG agentic, agentic search 2026 | **G3** (bagian kanan), **G4** | 18 |
| 8 | `s-evaluasi-rag` | Dua tingkat metrik; definisi persis + contoh lima chunk; kumpulan uji; juri model dan batasnya | **G5** | 15 |
| 9 | `s-rag-vs-konteks-panjang` | Rumus biaya, titik impas Q* dan D*, ambang harga konteks panjang, bukti mutu dari literatur | `lab-rag-vs-panjang` | 15 |
| 10 | `s-kegagalan-rag` | Tujuh titik gagal Barnett dkk. + tambahan (versi, izin akses, injeksi lewat dokumen); prosedur diagnosis | **G6** | 10 |

Alasan urutan: `lab-pipeline-rag-3d` diletakkan di depan (bagian 2) sebagai peta yang dipakai ulang; tiap bagian berikutnya "membuka" satu stasiun. `s-rerank` sebelum `s-jawaban-bersitasi` karena ambang reranker adalah jembatan ke abstain. Evaluasi diletakkan sesudah semua teknik supaya metrik punya objek. Tidak ada anchor tambahan; subjudul "Metadata dan tanggal" masuk di dalam `s-rag-lanjutan` (dibutuhkan oleh temuan Aha 3).

Tautan wajib ke modul lain (1–2 kalimat saja): embedding, BM25, cross-encoder, RRF, HNSW → M28 (`s-late-interaction`, `s-hybrid`, `s-evaluasi-retrieval`); lost in the middle, prompt caching, context rot → M27; halusinasi, abstain, kalibrasi → M30; tool pencarian dan loop agent → M31–M32; injeksi prompt lewat dokumen → M43; evaluasi umum dan juri model → M40; arsitektur produk dan keputusan prompt/RAG/fine-tuning → M46.

## 2. Penjelasan konsep inti

### 2.1 Kenapa RAG (`s-kenapa-rag`)

**Intuisi.** Bobot LLM adalah ringkasan yang sangat terkompresi dari data training sampai *knowledge cutoff*. Tiga hal tidak ada di sana: dokumen pribadi (SOP kantor, kontrak, tiket internal), kejadian sesudah cutoff, dan alamat sumber untuk tiap fakta. RAG menambahkan "buku terbuka": sebelum menjawab, sistem mencari potongan teks yang relevan lalu menaruhnya di prompt.

**Definisi formal (Lewis dkk., 2020, NeurIPS; arXiv 2005.11401).** Paper itu menggabungkan *parametric memory* (model seq2seq BART-large, 400 juta parameter) dengan *non-parametric memory* (indeks vektor padat Wikipedia dump Desember 2018 yang dipotong menjadi potongan 100 kata tanpa tumpang-tindih, total 21 juta dokumen, dicari dengan Maximum Inner Product Search memakai FAISS). Model dilatih dengan 5 atau 10 dokumen terambil. Dua formulasi:

$$p_{\text{RAG-Seq}}(y\mid x)\approx\sum_{z\in\text{top-}k}p_\eta(z\mid x)\prod_{i}p_\theta(y_i\mid x,z,y_{<i})$$

$$p_{\text{RAG-Tok}}(y\mid x)\approx\prod_{i}\sum_{z\in\text{top-}k}p_\eta(z\mid x)\,p_\theta(y_i\mid x,z,y_{<i})$$

\(p_\eta(z\mid x)\) = peluang dokumen \(z\) relevan (retriever), \(p_\theta\) = generator. RAG-Sequence memakai satu dokumen untuk seluruh jawaban lalu menjumlahkan (marginalisasi) atas dokumen; RAG-Token boleh berganti dokumen per token.

**Contoh angka** (`[dijalankan]`). Dua dokumen, \(p(z_1\mid x)=0{,}7\), \(p(z_2\mid x)=0{,}3\); jawaban dua token dengan \(p(y_1,y_2\mid x,z_1)=0{,}9\cdot0{,}8=0{,}72\) dan \(p(\cdot\mid x,z_2)=0{,}2\cdot0{,}5=0{,}10\).
- RAG-Sequence: \(0{,}7\cdot0{,}72+0{,}3\cdot0{,}10=0{,}534\).
- RAG-Token: \((0{,}7\cdot0{,}9+0{,}3\cdot0{,}2)\cdot(0{,}7\cdot0{,}8+0{,}3\cdot0{,}5)=0{,}69\cdot0{,}71=0{,}4899\).
Pesan untuk pembaca: retriever yang memberi bobot tinggi pada dokumen yang salah langsung menurunkan peluang jawaban benar. Mutu retrieval masuk ke rumus sebagai faktor perkalian.

**Praktik 2023–2026.** Sistem produksi hampir tidak pernah melatih retriever dan generator bersama seperti Lewis dkk. Pola yang dominan adalah LLM beku + teks hasil ambil disisipkan ke prompt; "marginalisasi" diganti oleh model yang membaca beberapa chunk sekaligus di konteks. Rumus di atas tetap berguna sebagai model mental.

**Empat alasan memakai retrieval** (bahan prosa):
1. *Pengetahuan pribadi:* isi dokumen yang tidak pernah ada di data training (korpus Arunika adalah contohnya).
2. *Kebaruan:* dokumen bisa diperbarui hari ini tanpa melatih ulang; pengumuman 15 Nov 2026 di korpus lab terbit sesudah knowledge cutoff model mana pun yang dirilis sebelum itu (cutoff resmi GPT-6.3 Astra 18 Mei 2026, Claude Opus 5.6 Okt 2026; R00).
3. *Sitasi dan audit:* setiap kalimat bisa ditautkan ke sumber yang bisa diperiksa manusia.
4. *Biaya dan kendali akses:* hanya potongan yang relevan yang dikirim (token lebih sedikit), dan dokumen bisa difilter per pengguna sebelum masuk prompt.

**Yang TIDAK diselesaikan retrieval:** dokumen yang memang tidak memuat jawaban (Barnett FP1), dokumen yang saling bertentangan atau usang, penalaran yang salah atas dokumen yang benar, serta kecenderungan model untuk tetap menjawab ketika bukti tidak ada. Jawaban nyata di §7.4 menunjukkan model 0,5B menjawab "Perpustakaan tidak meminjamkan laptop" padahal korpus tidak menyebut laptop sama sekali.

**Miskonsepsi: "RAG menghilangkan halusinasi."** RAG mengubah sumber halusinasi, tidak menghapusnya. Model bisa (a) mengabaikan konteks dan memakai pengetahuan parametriknya, (b) menggabungkan dua chunk secara keliru (Q02: jam Sabtu 09.00–16.00 dengan sitasi valid, padahal 16.00 adalah jam ruang anak), (c) mengutip sumber usang dengan setia (Q19 memakai denda Rp1.000 dari peraturan 2024), (d) menjawab pertanyaan yang buktinya tidak ada. Paper ALCE (Gao dkk., 2023, EMNLP) mencatat bahwa pada dataset ELI5 "even the best models lack complete citation support 50% of the time". Detail mekanisme halusinasi milik M30.

### 2.2 Pipeline RAG dan titik keputusannya (`s-pipeline-rag`)

**Dua fase.**
- *Tahap indeks (offline, sekali per perubahan dokumen):* muat dan urai dokumen (PDF, HTML, tabel) → bersihkan → **chunking** → tambahkan metadata (judul, tanggal, pemilik, izin) → embedding dan/atau indeks leksikal (BM25) → simpan.
- *Tahap query (online, tiap pertanyaan):* (opsional) tulis ulang query → retrieval (leksikal, dense, atau hybrid dengan RRF) → filter metadata → **rerank** → pilih k sesuai anggaran token → susun prompt bersumber → generasi dengan sitasi → (opsional) cek dukungan dan abstain.

**Titik keputusan per stasiun** (tabel untuk prosa dan G1):

| Stasiun | Keputusan | Gagal bila salah pilih |
|---|---|---|
| Urai | parser PDF/tabel, OCR | tabel jadi teks acak; angka lepas dari headernya |
| Chunk | ukuran c, tumpang-tindih o, ikut struktur atau tidak | bukti terbelah (c terlalu kecil) atau token boros (c terlalu besar) |
| Indeks | model embedding, BM25, metadata | istilah langka (kode, nama) hilang di dense; sinonim hilang di BM25 |
| Query | tulis ulang, HyDE, multi-query | query pendek/ambigu tidak cocok dengan gaya dokumen |
| Retrieve | top-n kandidat, hybrid | chunk benar tidak masuk kandidat (Barnett FP2) |
| Rerank | model, ambang | chunk benar di luar top-k akhir; dokumen usang naik |
| Susun prompt | urutan, k, instruksi sitasi/abstain | bukti ada tetapi "tenggelam" (FP3; lost in the middle, M27) |
| Generasi | model, format sitasi | tidak terekstrak (FP4), format salah (FP5), tidak lengkap (FP7) |
| Verifikasi | cek dukungan, ambang abstain | kalimat tak didukung lolos ke pengguna |

**Pipeline acuan lab** (dijalankan pada korpus Arunika, angka di §3): chunk struktur ≤ 64 kata dengan judul dokumen di depan (46 chunk) → BM25 (Lucene, k1 1,5, b 0,75) + dense `ibm-granite/granite-embedding-97m-multilingual-r2` (384 dimensi) → RRF k = 60 atas top-50 tiap daftar → 20 kandidat → rerank mmarco → 3 chunk teratas → prompt few-shot (dua contoh) → Qwen2.5-0.5B (base).

**Aturan praktis** (diberi label): mulai dari pipeline paling sederhana yang bisa diukur (BM25 + dense + RRF), siapkan 40–100 pertanyaan uji berlabel dulu, baru menambah komponen satu per satu sambil mengukur. Ini juga pesan Barnett dkk. (2024): "validation of a RAG system is only feasible during operation" dan "the robustness of a RAG system evolves rather than designed in at the start".

### 2.3 Chunking (`s-chunking`)

**Intuisi.** Retrieval memilih potongan, bukan dokumen. Potongan terlalu kecil: kalimat bukti terbelah dan chunk kehilangan konteks ("dendanya Rp500" tanpa keterangan denda apa). Potongan terlalu besar: satu vektor harus mewakili banyak topik sehingga kurang tajam, dan setiap chunk terambil menghabiskan banyak token.

**Penurunan jumlah chunk dan token indeks (wajib).** Korpus satu dokumen panjang \(D\) token, ukuran chunk \(c\), tumpang-tindih \(o\) (\(0\le o<c\)), langkah \(s=c-o\). Chunk ke-\(i\) mulai di \(i\,s\). Chunk terakhir adalah chunk pertama yang mencapai ujung: \(i\,s+c\ge D\). Jadi indeks terakhir \(i^*=\lceil (D-c)/s\rceil\) dan

$$N=1+\left\lceil\frac{D-c}{c-o}\right\rceil\quad(D>c),\qquad N=1\ (D\le c).$$

Setiap chunk selain yang terakhir panjangnya \(c\); chunk terakhir panjangnya \(D-(N-1)s\). Total token yang di-embed:

$$T=(N-1)\,c+D-(N-1)(c-o)=D+(N-1)\,o,\qquad \frac{T}{D}\approx\frac{c}{c-o}\ \text{untuk } D\gg c.$$

**Contoh angka** (`[dijalankan]`, dicocokkan dengan simulasi per token):

| D | c | o | N | T (token indeks) | T/D |
|---|---|---|---|---|---|
| 1.000.000 | 800 | 400 | 2.499 | 1.999.200 | 1,9992 |
| 1.000.000 | 512 | 0 | 1.954 | 1.000.000 | 1,0000 |
| 1.000.000 | 512 | 128 | 2.604 | 1.333.184 | 1,3332 |
| 10.000 | 256 | 64 | 52 | 13.264 | 1,3264 |
| 2.988 | 200 | 50 | 20 | 3.938 | 1,3179 |
| 100 | 128 | 32 | 1 | 100 | 1,0000 |

Baris pertama adalah default OpenAI file search ("By default, `max_chunk_size_tokens` is set to `800` and `chunk_overlap_tokens` is set to `400`"): biaya embedding dan penyimpanan indeks menjadi ±2× ukuran korpus. Untuk korpus berisi banyak dokumen, rumus berlaku per dokumen lalu dijumlahkan (chunk tidak melintasi batas dokumen).

**Strategi chunking** (fakta bersumber dan aturan praktis dibedakan):
- *Tetap (fixed-size) per token/kata, dengan tumpang-tindih.* Sederhana, mudah dihitung. Default yang dicek: OpenAI file search 800/400 token (batas `max_chunk_size_tokens` 100–4096, `chunk_overlap_tokens` ≤ setengahnya); llama-index-core 0.14.26 `TokenTextSplitter` 1024/20; Gemini File Search memberi `max_tokens_per_chunk` dan `max_overlap_tokens` di `chunking_config` tanpa menyebut default di dokumentasi.
- *Ikut struktur (heading → paragraf → kalimat).* `SentenceSplitter` llama-index (default `chunk_size=1024`, `chunk_overlap=200`, `paragraph_separator='\n\n\n'`) memecah per paragraf lalu kalimat; splitter rekursif framework lain bekerja serupa.
- *Semantik:* memotong di titik ketika embedding kalimat berurutan berubah tajam. Qu, Tu & Bao (2024, arXiv 2410.13070): "the computational costs associated with semantic chunking are not justified by consistent performance gains".
- *Late chunking* (Günther dkk., 2024, arXiv 2409.04701): seluruh dokumen di-embed dulu dengan model konteks panjang, pemotongan dilakukan sesudah transformer dan sebelum mean pooling, sehingga tiap vektor chunk "melihat" seluruh dokumen.
- *Judul/konteks di depan chunk:* versi murah dari contextual retrieval (§2.7). Di korpus lab, menambah judul dokumen tidak mengubah temuan BM25 pada c = 64 (0,909 di k=3) tetapi menambah ±20 kata per 3 chunk; manfaatnya terlihat pada dense dan pada keterbacaan sitasi.
- *Satuan granularitas sitasi berbeda dari satuan retrieval:* Anthropic Citations memecah dokumen teks dan PDF per kalimat untuk keperluan sitasi; dokumen "custom content" tidak dipecah lagi.

**Hasil pengukuran pada korpus Arunika** (`[dijalankan]`, BM25, 44 pertanyaan terjawab; "batas atas" = fraksi pertanyaan yang semua span buktinya utuh di salah satu chunk; "temuan@k" = semua span bukti utuh di chunk top-k):

| Mode | c (kata) | o | Chunk | Kata indeks | Batas atas | Temuan@1 | @3 | @5 | Kata prompt @3 |
|---|---|---|---|---|---|---|---|---|---|
| tetap | 16 | 0 | 111 | 1.701 | 0,273 | 0,136 | 0,205 | 0,205 | 47 |
| tetap | 16 | 8 | 206 | 3.269 | 0,500 | 0,250 | 0,409 | 0,455 | 48 |
| tetap | 32 | 0 | 58 | 1.701 | 0,727 | 0,591 | 0,636 | 0,659 | 93 |
| tetap | 32 | 16 | 101 | 3.157 | 1,000 | 0,591 | 0,886 | 0,932 | 94 |
| tetap | 64 | 0 | 31 | 1.701 | 0,841 | 0,636 | 0,795 | 0,818 | 185 |
| tetap | 64 | 16 | 37 | 2.133 | 1,000 | 0,750 | 0,909 | 1,000 | 180 |
| tetap | 128 | 0 | 17 | 1.701 | 0,955 | 0,795 | 0,955 | 0,955 | 327 |
| tetap | 256 | 0 | 10 | 1.701 | 1,000 | 0,864 | 1,000 | 1,000 | 528 |
| struktur | 32 | 0 | 74 | 1.718 | 0,864 | 0,705 | 0,818 | 0,841 | 79 |
| struktur | 64 | 0 | 46 | 1.649 | 1,000 | 0,795 | 0,909 | 0,977 | 115 |
| struktur+judul | 64 | 0 | 46 | 1.945 | 1,000 | 0,795 | 0,909 | 0,977 | 134 |

Cara membaca untuk pembaca: (1) tumpang-tindih menaikkan batas atas karena kalimat yang terbelah di satu chunk utuh di chunk tetangganya (c = 32: 0,727 → 1,000), dengan harga indeks hampir 2×; (2) chunk struktur 64 kata mencapai temuan@3 yang sama dengan chunk tetap 64/16, tetapi dengan prompt 115 kata vs 180 kata, karena batasnya mengikuti bagian dokumen; (3) korpus ini kecil (1.701 kata), sehingga chunk 256 kata = satu dokumen penuh dan "menang". Pada korpus ribuan dokumen, chunk besar mulai kalah karena lebih banyak chunk "setengah relevan" bersaing; jangan menggeneralisasi angka ini.

**Rasio token Bahasa Indonesia:** korpus lab = 1.701 kata = 2.988 token o200k (tiktoken 0.14.0), yaitu 1,757 token per kata. Pakai rasio ini untuk mengubah "kata" di lab menjadi perkiraan token (rasio untuk teks dan tokenizer lain berbeda; M06).

**Jebakan khusus Bahasa Indonesia** (`[dijalankan]`, llama-index-core 0.14.26; resep diperbaiki agen verifikasi 24 Des 2026): kalimat "Perpustakaan buka pukul 08.00 sampai 20.00 setiap Senin sampai Jumat." = 29 token tokenizer bawaan llama-index, sehingga `SentenceSplitter(chunk_size=32, chunk_overlap=8).split_text(kalimat)` **tidak** memotong (kalimat muat utuh). Pemotongan terjadi begitu kalimat melebihi jatah chunk: `split_text` dengan `chunk_size` 20–28 (mis. 24, `chunk_overlap=8`) menghasilkan `'Perpustakaan buka pukul 08.00 sampai 20.'` dan `'00 sampai 20.00 setiap Senin sampai Jumat.'`; `chunk_size=16` memotong di `'Perpustakaan buka pukul 08.'`. Titik pada penulisan jam dan ribuan Indonesia (08.00, Rp25.000) dianggap akhir kalimat oleh regex sekunder `[^,.;。？！]+[,.;。？！]?` saat kalimat harus dipecah. Metadata ikut memakan jatah `chunk_size` bila `include_metadata=True`: `get_nodes_from_documents` dengan `chunk_size=32` pada `Document` berisi kalimat yang sama dan metadata {judul, tanggal} memotongnya menjadi `'Perpustakaan buka pukul 08.'` + `'00 sampai 20.00 …'`, disertai peringatan "Metadata length (15) is close to chunk size (32)".

**Miskonsepsi:** "Overlap selalu memperbaiki retrieval." Overlap memperbaiki batas yang terbelah, tetapi menambah token indeks \((N-1)o\) dan membuat chunk tetangga hampir duplikat sehingga top-k terisi salinan yang sama (pada c = 16, o = 8, BM25 sering mengembalikan dua chunk bertumpuk untuk kalimat yang sama).

### 2.4 Perbaikan di sisi query (`s-query`)

Masalahnya: pertanyaan pengguna pendek, bergaya lisan, dan memakai kata yang berbeda dari dokumen ("bulan puasa" vs "Ramadan", "anjing" vs "hewan peliharaan", "internet" vs "Wi-Fi").

- **Query rewriting.** LLM menulis ulang query menjadi bentuk yang cocok dengan gaya dokumen atau mandiri dari riwayat percakapan ("yang itu berapa?" → "berapa denda keterlambatan buku?"). OpenAI Retrieval API menyediakan parameter `rewrite_query=true` ("automatically rewrite your queries for optimal performance"). Biaya: satu panggilan LLM tambahan per query.
- **HyDE — Hypothetical Document Embeddings** (Gao, Ma, Lin & Callan, 2022, arXiv 2212.10496; ACL 2023). Klaim persis dari abstrak: LLM instruksi (mis. InstructGPT) menulis *dokumen hipotetis* yang menjawab query; dokumen itu "captures relevance patterns but is unreal and may contain false details"; encoder kontrastif tanpa supervisi (Contriever) meng-encode dokumen tersebut, dan vektornya dipakai mencari dokumen nyata; "the encoder's dense bottleneck filtering out the incorrect details". Hasil: jauh lebih baik dari Contriever tanpa supervisi dan "comparable to fine-tuned retrievers" pada beberapa tugas dan bahasa (sw, ko, ja). Kondisi: dirancang untuk **zero-shot** tanpa label relevansi; untuk embedder modern yang sudah dilatih pada pasangan query–dokumen, manfaatnya perlu diukur ulang (aturan praktis).
- **Multi-query dan RAG-Fusion.** Buat beberapa variasi query, ambil kandidat untuk masing-masing, gabungkan dengan RRF (rumus RRF milik M28). Rackauckas (2024, arXiv 2402.03367) mengevaluasi secara manual di Infineon: jawaban lebih lengkap, tetapi "some answers strayed off topic when the generated queries' relevance to the original query is insufficient".
- **Dekomposisi dan step-back.** Pertanyaan multi-hop (Q19: pelajar + Desember + denda) dipecah menjadi sub-pertanyaan; tiap sub-pertanyaan diambil terpisah.

**Perbaikan di sisi indeks** (bagian kanan G3): metadata (tanggal terbit, status "digantikan", departemen, izin) untuk filter sebelum ranking; judul/konteks di depan chunk; contextual retrieval (§2.7); indeks ganda (BM25 + dense).

Kapan tidak perlu: bila hybrid BM25 + dense sudah menemukan chunk benar di top-20 dan reranker menaikkannya (keadaan sebagian besar pertanyaan di korpus lab), query rewriting hanya menambah latensi. Ukur dulu.

### 2.5 Ambil banyak, urutkan ulang (`s-rerank`)

**Intuisi.** Bi-encoder (embedding) cepat karena dokumen di-encode sekali, tetapi query dan dokumen tidak pernah "saling melihat". Cross-encoder membaca pasangan (query, chunk) sekaligus sehingga lebih teliti, tetapi harus dijalankan per pasangan saat query datang. Maka: ambil n kandidat dengan murah (n = 20–150), urutkan ulang dengan cross-encoder, ambil k teratas (k = 3–20). Arsitektur cross-encoder milik M28 (`s-late-interaction`).

**Biaya.** Jumlah forward cross-encoder per query = n. Pada korpus lab, 1.000 pasangan (50 query × 20 kandidat) dengan model 117,6 juta parameter selesai dalam ±102 detik di CPU 4 thread, termasuk unduh ±470 MB pertama kali (`[dijalankan]`; angka kasar, bukan benchmark).

**Hasil terukur** (`[dijalankan]`, 44 pertanyaan terjawab, chunk acuan 46 buah; relevan = chunk memuat ≥ 1 span bukti utuh):

| Metode | hit@1 | hit@3 | hit@5 | MRR@20 |
|---|---|---|---|---|
| BM25 | 0,841 | 0,932 | 1,000 | 0,902 |
| Dense granite r2 | 0,773 | 0,955 | 1,000 | 0,863 |
| RRF(BM25, dense), k = 60 | 0,841 | 1,000 | 1,000 | 0,917 |
| RRF top-20 + rerank mmarco | **0,886** | 1,000 | 1,000 | **0,939** |

Pada korpus sekecil ini dense tidak mengalahkan BM25 (banyak pertanyaan memuat kata persis dokumen). Rerank memperbaiki Q05, Q07, Q08, Q09, Q14 (misalnya Q08 "Dokumen apa yang dibutuhkan pelajar untuk mendaftar?": peringkat BM25 4 → rerank 1), tetapi memperburuk Q19, Q24, Q28. Contoh terburuk Q17 "Berapa denda keterlambatan per buku per hari saat ini?": BM25 menaruh D09-00 (pengumuman 2026, skor 13,01) di atas D03-02 (peraturan 2024, 11,50), tetapi logit reranker D03-02 6,06 > D09-00 5,76. Reranker menilai "seberapa relevan", bukan "seberapa berlaku".

**Skor reranker bukan peluang.** Logit mmarco tidak terkalibrasi (rentang di korpus lab −6,4 sampai 10,6). Dipakai sebagai ambang abstain, hasilnya kompromi (§7.3): t = 0 menolak 10/44 pertanyaan yang sebenarnya terjawab dan hanya 2/6 pertanyaan tak terjawab; t = 4 menolak semua 6 tak terjawab tetapi juga 22/44 yang terjawab.

**Angka resmi industri:** Anthropic (contextual retrieval, 2024) mengambil top-150 lalu rerank ke top-20 dengan reranker Cohere; reranking + contextual embeddings + contextual BM25 menurunkan kegagalan top-20 dari 5,7% ke 1,9%.

**Miskonsepsi: "Skor kemiripan tinggi berarti dokumennya menjawab pertanyaan."** Skor kemiripan (cosine) dan skor relevansi (reranker) mengukur kedekatan topik. Bukti di korpus lab: (a) cosine granite antara query dan chunk yang *tidak* relevan sering 0,85–0,94 (anisotropi; nilai absolut tidak bermakna, hanya urutan); (b) pertanyaan "parkir sepeda motor" mendapat logit 3,18 pada chunk parkir mobil/sepeda yang tidak menjawab; (c) kalimat halusinasi bercosine 0,93 dengan chunk yang disitasinya.

### 2.6 Menyusun prompt dan jawaban bersitasi (`s-jawaban-bersitasi`)

**Template acuan** (dipakai `rag.py` dan stasiun "susun prompt"):

```text
[instruksi] Jawab hanya berdasarkan sumber. Akhiri setiap kalimat dengan ID sumber dalam kurung siku.
Bila sumber bertentangan, pakai sumber dengan tanggal terbaru dan sebutkan perubahannya.
Bila jawabannya tidak ada di sumber, jawab: "Tidak ada di dokumen."
[sumber]
[D09-00] (2026-11-15) Pengumuman Perubahan Layanan | Denda keterlambatan yang baru Mulai 1 Desember 2026, ...
[D03-02] (2024-07-01) Peraturan Peminjaman ... | Denda keterlambatan Keterlambatan pengembalian dikenai denda Rp1.000 ...
[pertanyaan] Berapa denda keterlambatan per buku per hari saat ini?
```

Elemen yang wajib dijelaskan: ID stabil per chunk (bukan nomor urut di prompt), tanggal dokumen di prompt (agar model bisa memilih versi), instruksi abstain yang eksplisit, dan urutan chunk (bukti penting di awal atau akhir; fenomena lost in the middle milik M27). Model kecil tidak patuh: pada 10 jawaban Qwen2.5-0.5B dengan dua contoh few-shot, hanya 2 yang menyertakan sitasi.

**Fitur sitasi dan grounding di API vendor (dicek 24 Des 2026, dokumentasi resmi).**

*Anthropic Messages API* (header contoh `anthropic-version: 2026-10-21`):
- **Citations** (rilis 23 Jan 2025): blok `document` dengan `"citations": {"enabled": true}`; sumber teks, PDF, atau *custom content*. Teks dan PDF "automatically chunked into sentences"; custom content tidak dipecah lagi. Lokasi sitasi: `char_location` (indeks karakter 0-based, ujung eksklusif), `page_location` (halaman 1-based, ujung eksklusif), `content_block_location` (indeks blok 0-based). "`cited_text` does not count toward your output tokens" dan tidak dihitung sebagai input saat dikirim balik. "Citations are guaranteed to contain valid pointers to the provided documents" — penunjuknya valid, **bukan** jaminan klaimnya benar. Tidak bisa digabung dengan structured outputs: memakai `output_config.format` bersama citations → error 400. Didukung semua model aktif (termasuk `claude-fable-5-2`, `claude-opus-5-6`, `claude-sonnet-5-6`, `claude-haiku-5-5`). Saran resmi untuk RAG: taruh tiap chunk sebagai dokumen teks bila ingin sitasi per kalimat, atau sebagai custom content bila tidak ingin dipecah lagi.
- **Search result content blocks** (beta 3 Jul 2025, GA di Claude API dan Vertex AI 8 Agu 2025, Bedrock 21 Nov 2025): blok `{"type": "search_result", "source": ..., "title": ..., "content": [...]}` dikirim di `tool_result` atau langsung di pesan user, sehingga Claude mengutip hasil RAG milikmu dengan cara yang sama seperti hasil web search. Di Managed Agents hanya diterima di tool result.
- **Web search tool** (rilis 7 Mei 2025): US$10 per 1.000 pencarian + token hasil pencarian.

*OpenAI Responses API*: tool `file_search` atas *vector store*; keluaran berupa item `file_search_call` dan pesan dengan anotasi `file_citation`. `max_num_results` 1–50; `ranking_options.hybrid_search` dengan `embedding_weight` dan `text_weight`; hasil mentah hanya dikirim bila `include=["file_search_call.results"]`. Retrieval API langsung: `rewrite_query`, filter atribut, `ranking_options.score_threshold` (0–1), `ranker` default `auto`. Harga: penyimpanan US$0,10/GB/hari (1 GB pertama gratis), US$2,50 per 1.000 panggilan tool; batas 5.000.000 token per berkas, berkas maks 512 MB.

*Google Gemini API* (dokumentasi kini dialihkan ke `aistudio.google.com/docs`, contoh kode memakai Interactions API): **File Search** (diumumkan 6 Nov 2025; multimodal sejak 5 Mei 2026) mengimpor, memecah, dan mengindeks berkas; embedding `gemini-embedding-001` (teks) dan `gemini-embedding-2` (multimodal); anotasi `file_citation` (dengan `page_number` untuk sitasi halaman); `metadata_filter`; `chunking_config` (`max_tokens_per_chunk`, `max_overlap_tokens`). Harga: embedding saat indeks dibayar, "Storage is free of charge", embedding saat query gratis, token dokumen terambil dibayar sebagai token konteks. Tidak bisa digabung dengan Grounding with Google Search atau URL Context. **Grounding with Google Search**: anotasi `url_citation` dengan `start_index`/`end_index`; 5.000 permintaan gratis per bulan (Gemini 3 ke atas) lalu US$14 per 1.000 (batas harian 1.500).

**Cek dukungan sederhana** (dipakai `rag.py` dan `lab-cek-dukungan`): untuk tiap kalimat jawaban, ambil chunk yang disitasi (atau semua chunk konteks bila tanpa sitasi); hitung *recall konten* = fraksi token isi kalimat (tanpa kata fungsi) yang muncul di chunk; periksa angka: semua angka di kalimat harus ada di chunk. Label "didukung" bila recall ≥ 0,6 dan angka cocok. Hasilnya pada 19 kalimat rancangan (§7.4): menangkap 3 dari 5 kalimat tak didukung, meloloskan 2 (halusinasi parkir motor; "Mahasiswa membayar Rp20.000" yang angkanya ada di chunk tetapi untuk anggota umum), dan salah menolak 2 kalimat benar (parafrase; tanggal 13 Januari yang terletak di rentang 5–19 Januari). Pelajaran: dukungan butuh pengikatan entitas–angka dan penalaran, sehingga produksi memakai NLI atau LLM-juri, yang juga tidak sempurna.

### 2.7 RAG lanjutan (`s-rag-lanjutan`)

**Contextual retrieval** (Anthropic, 19 Sep 2024, sumber primer dibuka). Masalah: chunk "The company's revenue grew by 3% over the previous quarter." tidak menyebut perusahaan atau periode. Solusi: untuk tiap chunk, LLM menulis konteks singkat (biasanya 50–100 token) berdasarkan seluruh dokumen, lalu konteks itu ditaruh di depan chunk sebelum embedding (*Contextual Embeddings*) dan sebelum indeks BM25 (*Contextual BM25*). Prompt resmi: "Please give a short succinct context to situate this chunk within the overall document for the purposes of improving search retrieval of the chunk. Answer only with the succinct context and nothing else." Hasil (rata-rata lintas domain: codebase, fiksi, paper arXiv, paper sains; embedding terbaik Gemini Text 004; metrik 1 − recall@20): kegagalan 5,7% → 3,7% (−35%) dengan contextual embeddings; → 2,9% (−49%) dengan tambahan contextual BM25; → 1,9% (−67%) dengan tambahan reranking. Biaya satu kali yang dinyatakan: "$1.02 per million document tokens" dengan asumsi chunk 800 token, dokumen 8k token, instruksi 50 token, konteks 100 token per chunk, memakai prompt caching. Rekonstruksi dengan harga Claude Haiku 5.5 hari ini (input US$0,10; tulis cache US$0,125; baca US$0,01; output US$0,50 per 1M), 10 chunk per dokumen: tulis 8.000 × 0,125 + baca 10 × 8.000 × 0,01 + input 10 × 850 × 0,10 + output 10 × 100 × 0,50 = 3.150 µUS$ per dokumen 8k → **±US$0,39 per juta token dokumen** (hitungan riset ini, bukan klaim vendor). Posting yang sama: bila basis pengetahuan < 200.000 token (±500 halaman), "you can just include the entire knowledge base in the prompt".

**Metadata dan tanggal** (subjudul dalam `s-rag-lanjutan`). Konflik versi (Q17, Q18, Q02) tidak diselesaikan relevansi. Tiga mekanisme: (1) filter sebelum ranking (`filters` OpenAI, `metadata_filter` Gemini, `where` pada vector DB); (2) menandai chunk yang digantikan (`digantikan_oleh: D09-00`) saat indeks; (3) menaruh tanggal di prompt dan menginstruksikan model memilih yang terbaru. Hanya (1) dan (2) yang deterministik.

**GraphRAG** (Edge dkk., 2024, arXiv 2404.16130 v2 Feb 2025; Microsoft Research). Masalah: pertanyaan global atas seluruh korpus ("Apa tema utama dataset ini?") adalah *query-focused summarization*, bukan retrieval; top-k chunk tidak bisa menjawabnya. Metode: (1) LLM mengekstrak graf entitas–relasi dari chunk; (2) deteksi komunitas (Leiden) dan ringkasan per komunitas yang dibuat lebih dulu; (3) saat query, tiap ringkasan komunitas menghasilkan jawaban parsial (map), lalu jawaban parsial diringkas menjadi jawaban global (reduce). Klaim: untuk pertanyaan *global sensemaking* atas dataset ±1 juta token (transkrip podcast dan artikel berita; 125 pertanyaan per perbandingan), GraphRAG memberi "substantial improvements over a conventional RAG baseline for both the comprehensiveness and diversity of generated answers". Kondisi: biaya indeks besar (banyak panggilan LLM untuk ekstraksi dan ringkasan) dan keunggulan diukur pada pertanyaan global, bukan pertanyaan fakta tunggal. Paket `graphrag` 3.3.0 (PyPI, 8 Okt 2026, MIT).

**RAG agentic** (G4). Model memutuskan *kapan* mencari, *apa* query-nya, dan *kapan* berhenti: loop pikir → panggil tool pencarian → baca hasil → cari lagi atau jawab. Garis keturunannya: Self-RAG (Asai dkk., 2023, arXiv 2310.11511) melatih model memakai *reflection tokens* untuk mengambil "on-demand" dan mengkritik hasilnya; Search-R1 (Jin dkk., 2025, arXiv 2503.09516) melatih model dengan RL untuk membuat beberapa query di tengah penalaran ("improves performance by 41% (Qwen2.5-7B) and 20% (Qwen2.5-3B) over various RAG baselines under the same setting"). Di API: web search tool Anthropic, `file_search` OpenAI, File Search Gemini dipanggil oleh model sebagai tool (loop tool milik M31–M32). **Agentic search 2026:** Sen dkk. (14 Mei 2026, arXiv 2605.15184) membandingkan grep dan retrieval vektor pada 116 pertanyaan LongMemEval dengan harness Chronos, Claude Code, Codex, dan Gemini CLI: "grep generally yields higher accuracy than vector retrieval in our comparisons", dengan hasil yang sangat bergantung pada harness. Li dkk. (3 Mei 2026, arXiv 2605.05242) melaporkan agent yang mencari korpus mentah dengan grep, baca berkas, dan skrip ("direct corpus interaction", tanpa embedding atau indeks) "substantially outperforms strong sparse, dense, and reranking baselines on several BRIGHT and BEIR datasets". Bacaan seimbang: bukti ini menunjukkan retrieval satu langkah top-k adalah leher botol bagi tugas agentic; ia tidak menunjukkan indeks vektor tidak berguna untuk korpus prosa besar dengan pertanyaan berparafrase.

### 2.8 Evaluasi RAG (`s-evaluasi-rag`)

**Dua tingkat** (G5). Tingkat retrieval: apakah konteks yang masuk prompt memuat bukti, dan seberapa bersih? Tingkat jawaban: apakah jawaban setia pada konteks dan menjawab pertanyaan? Kegagalan di tingkat pertama membuat metrik tingkat kedua tidak bermakna.

**Definisi persis (dokumentasi Ragas, docs.ragas.io, dibuka 24 Des 2026; paket `ragas` 0.4.4, 14 Nov 2026):**

$$\text{Context Precision@}K=\frac{\sum_{k=1}^{K}\left(\text{Precision@}k\times v_k\right)}{\text{jumlah item relevan di top-}K},\qquad \text{Precision@}k=\frac{TP@k}{TP@k+FP@k},$$

dengan \(v_k\in\{0,1\}\) indikator relevansi pada peringkat k. Metrik ini menghukum chunk relevan yang berada di peringkat bawah.

$$\text{Context Recall}=\frac{\text{klaim pada jawaban acuan yang didukung konteks terambil}}{\text{total klaim pada jawaban acuan}}$$

Varian tanpa LLM: `NonLLMContextRecall` = konteks relevan terambil / total konteks acuan (perbandingan string); `IDBasedContextRecall` = ID konteks acuan yang ditemukan / total ID acuan.

$$\text{Faithfulness}=\frac{\text{klaim pada jawaban yang didukung konteks terambil}}{\text{total klaim pada jawaban}}$$

$$\text{Answer Relevancy}=\frac{1}{N}\sum_{i=1}^{N}\cos\left(E_{g_i},E_o\right)$$

\(E_o\) = embedding pertanyaan asli, \(E_{g_i}\) = embedding pertanyaan yang dibangkitkan LLM dari jawaban; \(N\) default 3 (parameter `strictness`); dokumentasi mencatat nilainya "usually" 0–1 tetapi tidak dijamin karena cosine berada di −1 sampai 1.

**Contoh lima chunk (wajib, `[dijalankan]`):**
- Relevansi [1,0,1,0,0]: Precision@1 = 1, Precision@3 = 2/3 → \((1+2/3)/2=0{,}8333\).
- [0,0,1,0,1]: \((1/3+2/5)/2=0{,}3667\) — chunk relevan sama banyak, urutan buruk, skor turun drastis.
- [1,1,0,0,0] → 1,0; [0,1,0,0,0] → 0,5; [0,0,0,0,0] → 0 (didefinisikan 0 bila tidak ada yang relevan).
- Context recall: jawaban acuan "Rp500 per buku per hari; paling banyak Rp20.000; berlaku sejak 1 Desember 2026" = 3 klaim. Bila lima chunk hanya memuat D03-02 (Rp1.000) dan D09-01 (Desember Membaca), klaim yang didukung 0 → recall 0. Bila D09-00 ikut terambil, ketiga klaim didukung → 1,0. Contoh angka lain: 3 klaim 2 didukung → 0,6667; 4 klaim 1 didukung → 0,25.

**Metrik retrieval berbasis label** (lebih murah dan deterministik, dipakai `code/evaluasi_rag.py`): hit@k, recall span bukti, MRR (definisi recall@k, MRR, nDCG milik M28 `s-evaluasi-retrieval`). Korpus lab menyediakan `bukti` sebagai substring persis sehingga label relevansi chunk dihitung otomatis untuk chunking apa pun.

**Kumpulan uji.** Minimal: pertanyaan + span bukti/ID chunk relevan + jawaban acuan; campuran jenis (fakta, angka, parafrase, multi-hop, bergantung waktu) dan **pertanyaan tak terjawab** (korpus lab: 6 dari 50) untuk mengukur abstain. Aturan praktis: 40–100 pertanyaan cukup untuk membandingkan konfigurasi bila selisihnya besar; untuk selisih kecil butuh lebih banyak dan uji berpasangan (statistik milik M40).

**Juri model dan batasnya.** Ragas faithfulness memakai LLM untuk memecah jawaban menjadi klaim dan memutuskan dukungan; paper Ragas (Es dkk., 2023; EACL 2024 demo) menekankan evaluasi *reference-free*. Batas yang wajib disebut: juri bisa salah pada angka dan negasi (persis kegagalan pemeriksa heuristik di §7.4), skor bergantung pada model juri dan prompt-nya, dan juri harus dikalibrasi terhadap sampel label manusia. Bias juri model umum milik M40. Alat lain: ARES, TruLens (*RAG triad*), DeepEval 4.3.7, RAGChecker — disebut saja, tanpa kartu fungsi.

### 2.9 RAG atau masukkan semuanya ke konteks panjang? (`s-rag-vs-konteks-panjang`)

**Model biaya (wajib).** Notasi per pertanyaan: korpus \(D\) token, instruksi \(s\), pertanyaan \(q\), jawaban \(a\), chunk \(k\times c\); harga per token: input \(p_{in}\), output \(p_{out}\), tulis cache \(p_w\), baca cache \(p_r\), embedding \(p_e\).

$$C_{\text{RAG}}(Q)=\underbrace{T\,p_e}_{\text{indeks, sekali}}+Q\left[(s+q+k\,c)\,p_{in}+a\,p_{out}\right]$$

$$C_{\text{LC}}(Q)=\underbrace{(s+D)\,p_w+q\,p_{in}+a\,p_{out}}_{\text{pertanyaan pertama}}+(Q-1)\left[(s+D)\,p_r+q\,p_{in}+a\,p_{out}\right]$$

(bila semua pertanyaan datang selagi cache hangat). Selisih biaya marginal per pertanyaan: \((s+D)\,p_r\) vs \((s+k\,c)\,p_{in}\). Mengabaikan \(s\):

$$D^*=\frac{k\,c\,p_{in}}{p_r}$$

Korpus \(D<D^*\): sesudah biaya tulis cache awal terbayar, konteks panjang lebih murah per pertanyaan; titik impas jumlah pertanyaan

$$Q^*=\left\lfloor X\right\rfloor+1,\qquad X=\frac{(s+D)(p_w-p_r)-T\,p_e}{(s+k c)\,p_{in}-(s+D)\,p_r},$$

yaitu bilangan bulat terkecil yang lebih besar dari \(X\) (suku \(q\) dan \(a\) saling hapus). Cek: Sonnet 5.6, D = 20.000, T = D (o = 0): \(X=0{,}0488/0{,}00295=16{,}54\) → \(Q^*=17\), sama dengan pencarian brute force.

Korpus \(D>D^*\): RAG lebih murah untuk setiap \(Q\).

**Contoh angka** (`[dijalankan]`; s = 500, q = 50, a = 300, k = 5, c = 400, embedding US$0,02/1M; harga 24 Des 2026):

| Model | D | RAG per tanya | LC hangat per tanya | LC tanya pertama | Q* (LC lebih murah mulai) | Total 100 tanya RAG / LC |
|---|---|---|---|---|---|---|
| claude-sonnet-5-6 | 20.000 | 0,00810 | 0,00515 | 0,05435 | 17 | 0,81 / 0,56 |
| claude-sonnet-5-6 | 50.000 | 0,00810 | 0,00815 | 0,12935 | tidak pernah | 0,81 / 0,94 |
| claude-sonnet-5-6 | 800.000 | 0,00810 | 0,08315 | 2,00435 | tidak pernah | 0,83 / 10,24 |
| claude-haiku-5-5 | 20.000 | 0,000405 | 0,00036 | 0,00272 | 44 | 0,041 / 0,038 |
| claude-haiku-5-5 | 200.000 | 0,000405 | 0,0108 | 0,1261 | tidak pernah | 0,045 / 1,20 |
| gpt-6.2-sol | 800.000 | 0,00810 | 0,1648 | 4,0072 | tidak pernah | 0,83 / 20,32 |
| gemini-4-neon | 20.000 | 0,01215 | 0,00773 | 0,06615 | 14 | 1,22 / 0,83 |

\(D^*\) (k = 5, c = 400): Sonnet 5.6, GPT-6.2 Sol, Gemini Neon 40.000 token (rasio \(p_{in}/p_r=20\)); Haiku 5.5 20.000 token (rasio 10, cache hit 0,1×). Haiku 5.5 dan GPT-6.2 Sol pada D besar terkena **tarif konteks panjang** (prompt > 100.000 dan > 272.000 token): harga baca cache pun naik (Haiku 0,01 → 0,05; Sol 0,10 → 0,20).

**Cache harus hangat.** Cache Anthropic bertahan 5 menit (atau 1 jam dengan harga tulis 2×) dan disegarkan oleh setiap hit; OpenAI 30 menit (default, tulis 1,25×) atau 12 jam (2,5×). Bila pertanyaan datang acak (Poisson) dengan laju \(\lambda\) per jam dan TTL \(\tau\) jam, peluang pertanyaan berikutnya masih mengenai cache \(\approx 1-e^{-\lambda\tau}\): 2 per jam dengan TTL 5 menit → 0,15; 12 per jam → 0,63; 60 per jam → 0,99; 2 per jam dengan TTL 1 jam → 0,86 (`[dijalankan]`; asumsi Poisson = model sederhana, bukan perilaku vendor).

**Latensi.** Konteks panjang tanpa cache harus *prefill* seluruh D setiap kali (waktu ∝ D); dengan cache, prefill bagian yang di-cache jauh lebih murah. RAG menambah langkah retrieval (embedding query + pencarian + rerank) tetapi prefill hanya \(s+kc\). Vendor tidak menerbitkan kecepatan prefill per model di halaman yang dibuka; kalkulator memakai slider "token/detik prefill" berlabel ilustratif.

**Mutu: bukti dari literatur** (kondisi berbeda, jangan digabung menjadi satu angka):
- Li dkk. (2024, EMNLP industry, arXiv 2407.16833): "when resourced sufficiently, LC consistently outperforms RAG in terms of average performance. However, RAG's significantly lower cost remains a distinct advantage"; Self-Route merutekan query ke RAG atau LC berdasarkan refleksi model.
- Leng dkk. (Databricks, 2024, arXiv 2411.03538; 20 LLM, konteks 2.000–128.000 token, 2 juta bila bisa): "only a handful of the most recent state of the art LLMs can maintain consistent accuracy at long context above 64k tokens".
- Jin dkk. (2024, arXiv 2410.05983): mutu naik lalu turun saat jumlah passage terambil bertambah, karena *hard negatives*; pengurutan ulang passage membantu.
- LaRA (Li dkk., 2025, arXiv 2502.09977; 2.326 kasus uji, 11 LLM): pilihan terbaik "depends on a complex interplay of factors" — "No Silver Bullet".
- Anthropic (2024): basis pengetahuan < 200.000 token bisa dimasukkan langsung.
Model 2026 menyediakan konteks 1M (Claude 4.6+, GPT-6.x 1.050.000 dengan input maks 922.000, Gemini Carbon 1M; R00), tetapi itu batas kapasitas, bukan jaminan mutu di seluruh panjang (context rot, M27).

**Kapan masing-masing unggul (ringkasan untuk prosa):** konteks panjang + cache unggul untuk korpus kecil (≲ D*), pertanyaan beruntun dalam satu sesi, tugas yang butuh pandangan menyeluruh (merangkum, membandingkan seluruh dokumen), dan bila pipeline retrieval belum ada. RAG unggul untuk korpus besar atau terus tumbuh, banyak pengguna dengan izin akses berbeda, kebutuhan sitasi per potongan, dan pertanyaan jarang/acak (cache dingin). Hibrida (Self-Route, RAG untuk mempersempit lalu konteks panjang untuk dokumen terpilih) sering paling masuk akal.

**Miskonsepsi: "Konteks panjang membuat RAG usang."** Tiga bantahan berangka: biaya (800K token: RAG US$0,83 vs LC US$10,24 per 100 pertanyaan pada Sonnet 5.6), batas fisik (korpus perusahaan sering jauh melampaui 1M token), dan mutu yang menurun di konteks sangat panjang. Sebaliknya juga benar: untuk korpus 20.000 token, RAG bisa menjadi rekayasa berlebihan.

### 2.10 Pola kegagalan RAG (`s-kegagalan-rag`)

**Tujuh titik gagal** (Barnett, Kurniawan, Thudumu, Brannelly & Abdelrazek, 2024, CAIN 2024, arXiv 2401.05856; laporan pengalaman tiga studi kasus: riset, pendidikan, biomedis):

| FP | Nama (persis) | Tahap | Contoh di korpus lab | Diagnosis |
|---|---|---|---|---|
| 1 | Missing Content | indeks/korpus | Q45 parkir motor, Q48 laptop | pertanyaan tak terjawab di set uji; ukur laju abstain |
| 2 | Missed the Top Ranked Documents | retrieve/rerank | Q24 setelah rerank (chunk e-book turun ke peringkat 3) | hit@k dengan label bukti; lihat peringkat chunk emas |
| 3 | Not in Context — Consolidation strategy Limitations | rerank/susun prompt | Q07: chunk D02-00 peringkat 2 sesudah RRF, tetapi reranker menurunkannya sehingga tidak masuk 3 chunk prompt | bandingkan kandidat vs isi prompt akhir |
| 4 | Not Extracted | generasi | Q35: chunk renovasi ada di prompt, model tetap jawab "ruang anak" | faithfulness + jawaban benar/salah dengan konteks emas |
| 5 | Wrong Format | generasi | model tidak memberi sitasi walau diminta (8 dari 10 jawaban) | validasi format/sitasi otomatis |
| 6 | Incorrect Specificity | generasi | Q40 "Tidak boleh" tanpa pengecualian hewan pendamping | rubrik jawaban acuan |
| 7 | Incomplete | generasi | Q19 menyalin aturan denda umum, melewatkan Desember Membaca | context recall + kelengkapan klaim |

Tambahan yang tidak ada di tujuh FP Barnett tetapi wajib disebut: **konflik versi/kebaruan** (Q17, Q18 — reranker memilih aturan 2024), **batas chunk** (bukti terbelah, §2.3), **izin akses** (dokumen yang tidak boleh dilihat pengguna terambil), dan **injeksi lewat dokumen** (teks di dokumen yang berisi instruksi; bahas dari sisi pertahanan di M43).

**Prosedur diagnosis** (urut dari hulu): (1) apakah jawaban ada di korpus? (2) apakah chunk emas masuk kandidat top-n? (3) apakah masuk top-k akhir dan prompt? (4) dengan konteks emas yang diberikan langsung, apakah model menjawab benar? (5) apakah setiap kalimat didukung? Langkah 4 memisahkan masalah retrieval dari masalah generasi dengan satu eksperimen.

**Miskonsepsi: "Cukup tambah vector database, masalah selesai."** Vector database hanya stasiun "indeks/retrieve". Di korpus lab, dari 5 jawaban salah model, hanya 1 (Q07) yang berakar di retrieval/rerank, dan itu pun karena reranker menurunkan chunk yang sudah ditemukan; sisanya di sintesis dan generasi. Untuk korpus ribuan dokumen, pencarian eksak di memori pun cukup (M28).

## 3. Detail arsitektur & layer

RAG tidak menambah layer pada model; "arsitekturnya" adalah alur data. Tabel 3A = pipeline acuan lab yang benar-benar dijalankan; tabel 3B = padanan skala produksi (hitungan, bukan pengukuran).

**3A. Pipeline acuan pada korpus Arunika** (`[dijalankan]` 24 Des 2026; CPU, torch 2.16.0, sentence-transformers 6.3.0, transformers 5.27.1)

| Tahap | Operasi | Hyperparameter | Bentuk/ukuran keluaran | Parameter / biaya |
|---|---|---|---|---|
| Korpus | 10 dokumen fiktif ber-heading | tanggal per dokumen | 1.701 kata; 2.988 token o200k | — |
| Chunking | `chunk_struktur`: per bagian `## `, kemas paragraf ≤ c kata, judul dokumen di depan | c = 64 kata, o = 0, judul = ya | 46 chunk, 21–69 kata | — |
| Indeks leksikal | BM25 Lucene atas token `[0-9a-zà-ÿ]+` huruf kecil | k1 1,5; b 0,75; avgdl 42,39 | 46 vektor jarang | — |
| Indeks dense | `ibm-granite/granite-embedding-97m-multilingual-r2`, pooling CLS, dinormalisasi | — | matriks 46 × 384 | 97.441.152 parameter (API HF), bobot 194,9 MB |
| Query | sama dengan indeks (tanpa prefix) | — | 1 × 384; token BM25 unik | — |
| Retrieve | skor BM25 + cosine; RRF atas top-50 tiap daftar | k_RRF = 60 | 46 skor → urutan gabungan | — |
| Kandidat | 20 teratas RRF | n = 20 | 20 chunk | — |
| Rerank | cross-encoder `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1`, logit mentah (`activation_fn=Identity`) | `max_length=512`, batch 32 | 20 logit (−6,4 … 10,6) | 117.641.603 parameter, safetensors 470.592.698 byte |
| Susun prompt | instruksi + 2 contoh few-shot + 3 chunk teratas + pertanyaan | k = 3 | 488 dan 485 token prompt untuk Q45 dan Q48 (tokenizer Qwen) | — |
| Generasi | `Qwen/Qwen2.5-0.5B` (base) greedy, potong di baris baru | `max_new_tokens` 80/48, bf16 | 1 baris jawaban | 494.032.768 parameter (R25), ±40 dtk/jawaban di CPU bf16 |
| Cek dukungan | recall konten ≥ 0,6 + angka ⊂ chunk | ambang 0,6 | label per kalimat | — |

Catatan bentuk: skor BM25 tidak dinormalisasi (contoh Q17: 13,01 dan 11,50), cosine granite berada di rentang sempit 0,8–0,97 untuk hampir semua pasangan, logit reranker tidak terbatas. Tiga skala berbeda ini alasan RRF memakai peringkat, bukan skor (M28).

**3B. Skala produksi: korpus 1.000.000 token** (hitungan dari rumus §2.3; harga 24 Des 2026)

| Komponen | Pilihan | Hitungan | Hasil |
|---|---|---|---|
| Chunk | c = 512, o = 128 | N = 1 + ⌈999.488/384⌉ | 2.604 chunk; 1.333.184 token di-embed |
| Chunk (default OpenAI) | c = 800, o = 400 | N = 1 + ⌈999.200/400⌉ | 2.499 chunk; 1.999.200 token |
| Embedding indeks | `text-embedding-3-small` US$0,02/1M | 1.333.184 × 0,02/10⁶ | ±US$0,027 sekali |
| Vektor float32 384 dimensi | 4 byte × 384 | 2.604 × 1.536 byte | ±4,0 MB (memori vektor milik M28) |
| Retrieval per query | top-50 BM25 + top-50 dense → RRF → 20 kandidat | — | milidetik (indeks kecil) |
| Rerank per query | 20 pasangan cross-encoder | 20 forward | orde ±2 dtk di CPU 4 thread (terukur kasar di korpus lab: 1.000 pasangan ±102 dtk termasuk unduh model); di GPU/API jauh lebih cepat |
| Prompt per query | s 500 + q 50 + 5 × 512 | — | 3.110 token input |
| Biaya per query (Sonnet 5.6) | 3.110 × 2 + 300 × 10 (per 10⁶) | — | ±US$0,0092 |
| Alternatif: seluruh korpus di konteks | 1.000.500 token prefix | melampaui input maks GPT-6.x (922.000) dan sedikit melampaui konteks 1M token Claude (belum termasuk output) | tidak muat |

## 4. Kode terverifikasi & referensi fungsi

`meta.fns` modul ini kosong. Spesifikasi mengizinkan kartu `kind: 'api'` untuk fitur sitasi/pencarian vendor; tiga kartu API ada di §4.6. Semua kode lokal dijalankan di venv proyek (Python 3.12.10, torch 2.16.0+cpu, sentence-transformers 6.3.0, transformers 5.27.1, bm25s 0.3.17, tiktoken 0.14.0, llama-index-core 0.14.26 yang dipasang riset ini; `uv pip install --dry-run` hanya menambah 20 paket tanpa mengubah paket yang ada).

### 4.1 Rumus chunk + simulasi `[dijalankan]`

```python
import math
def n_chunks(D, c, o):
    return 1 if D <= c else 1 + math.ceil((D - c) / (c - o))
def idx_tokens(D, c, o):
    return D if D <= c else D + (n_chunks(D, c, o) - 1) * o
def simulate(D, c, o):              # jalankan jendela geser token demi token
    s = tot = n = 0
    while True:
        n += 1; tot += min(c, D - s)
        if s + c >= D: break
        s += c - o
    return n, tot
for D, c, o in [(1_000_000, 800, 400), (1_000_000, 512, 128), (2988, 200, 50)]:
    assert (n_chunks(D, c, o), idx_tokens(D, c, o)) == simulate(D, c, o)
    print(D, c, o, n_chunks(D, c, o), idx_tokens(D, c, o))
# 1000000 800 400 2499 1999200
# 1000000 512 128 2604 1333184
# 2988 200 50 20 3938
```

### 4.2 BM25 dua varian dan `bm25s` `[dijalankan]`

```python
import math, re
from collections import Counter
TOK = re.compile(r'[0-9a-zà-ÿ]+')
def tok(s): return TOK.findall(s.lower())
def bm25(docs, query, k1=1.5, b=0.75, plus_one=True):
    D = [Counter(tok(d)) for d in docs]; L = [sum(c.values()) for c in D]
    N, avg = len(D), sum(L) / len(D)
    df = Counter(t for c in D for t in c)
    idf = {t: math.log(1 + (N - n + 0.5) / (n + 0.5)) for t, n in df.items()}
    out = []
    for c, l in zip(D, L):
        s = 0.0
        for t in set(tok(query)):                      # suku query unik
            f = c.get(t, 0)
            if f:
                num = f * (k1 + 1) if plus_one else f      # Lucene/bm25s: tanpa (k1+1)
                s += idf[t] * num / (f + k1 * (1 - b + b * l / avg))
        out.append(s)
    return out
docs = ["denda keterlambatan rp500 per buku per hari", "buku koleksi umum dipinjam 14 hari", "denda e-book tidak ada"]
print([round(x, 6) for x in bm25(docs, "denda buku")])                 # [0.874425, 0.470004, 0.508112]
print([round(x, 6) for x in bm25(docs, "denda buku", plus_one=False)]) # [0.34977, 0.188001, 0.203245]
```

Keluaran `bm25s.BM25(method='lucene', k1=1.5, b=0.75)` dengan token yang sama (lewat `bm25s.tokenization.Tokenized(ids=..., vocab=...)`): `[0.34977, 0.188001, 0.203245]` → identik dengan varian tanpa \((k_1+1)\), yaitu 0,4× varian Robertson; peringkat sama. Jebakan: `bm25s.tokenize` bawaan memakai pola token sendiri (membuang token satu huruf seperti "e" pada "e-book"), sehingga skor via API `retrieve` sedikit berbeda (0,340003 / 0,21668 / 0,183153). Lab harus memakai tokenisasi yang ditulis eksplisit. Rumus BM25 resmi kursus milik M28; lab M29 mengikuti versi `TXT.bm25` yang ditetapkan di sana, dan vektor uji §7 memberi kedua varian.

### 4.3 Dense + rerank di CPU (`code/rerank_cpu.py`, inti) `[dijalankan]`

```python
import torch
from sentence_transformers import SentenceTransformer, CrossEncoder
torch.set_num_threads(4)
emb = SentenceTransformer('ibm-granite/granite-embedding-97m-multilingual-r2', device='cpu',
                          model_kwargs={'dtype': torch.float32})   # tanpa ini termuat bf16: lambat di CPU
E = emb.encode(chunks, normalize_embeddings=True, batch_size=32)            # (46, 384)
Qe = emb.encode(questions, normalize_embeddings=True, batch_size=32)        # (50, 384)
dense = Qe @ E.T                                                             # cosine
ce = CrossEncoder('cross-encoder/mmarco-mMiniLMv2-L12-H384-v1', device='cpu', max_length=512)
logits = ce.predict(pairs, batch_size=32, activation_fn=torch.nn.Identity())  # logit mentah
```

Signature terpasang (sentence-transformers 6.3.0, `inspect.signature`):
`CrossEncoder.predict(self, inputs: Sequence[PairInput] | PairInput, prompt_name: str | None = None, prompt: str | None = None, batch_size: int = 32, show_progress_bar: bool | None = None, activation_fn: Callable | None = None, apply_softmax: bool | None = False, convert_to_numpy: bool = True, convert_to_tensor: bool = False, device: str | list[str | torch.device] | None = None, pool: dict[Literal['input', 'output', 'processes'], Any] | None = None, chunk_size: int | None = None, **kwargs) -> list[torch.Tensor] | np.ndarray | torch.Tensor` (bagian akhir dilengkapi agen verifikasi dengan `inspect.signature`, 24 Des 2026). Kartu `CrossEncoder`, `SentenceTransformer`, dan `encode` dimiliki M28; di M29 cukup tautan.

Catatan model aset:
- `ibm-granite/granite-embedding-97m-multilingual-r2`: Apache-2.0; 97.441.152 parameter; 384 dimensi; pooling CLS; konteks 32.768 token; Bahasa Indonesia (id) termasuk 52 bahasa "enhanced support" (README resmi); repo dibuat 2026-04-20, snapshot `d0638e6`. Sudah ada di cache HF proyek (211 MB). **Bila M28 memilih model embedding lain untuk `korpus-mini-id`, builder M29 memakai model M28 supaya angka dense konsisten** dan menjalankan ulang `rerank_cpu.py`.
- `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1`: Apache-2.0; 117.641.603 parameter; base `nreimers/mMiniLMv2-L12-H384-distilled-from-XLMR-Large`; dilatih mMARCO (MS MARCO diterjemahkan mesin ke 14 bahasa); kode bahasa di kartu memuat `in` (kode ISO lama untuk Bahasa Indonesia); snapshot `1427fd6`; unggahan 470,6 MB (di bawah pedoman 600 MB).
- Alternatif yang dicek (API HF, 24 Des 2026): `BAAI/bge-reranker-v2-m3` (Apache-2.0, 567.755.777 parameter, 2,27 GB — terlalu besar), `Alibaba-NLP/gte-multilingual-reranker-base` (Apache-2.0), `Horizon-Labs/multilingual-reranker-small` (Apache-2.0, 140,6 juta, base mmBERT-small, dibuat 2026-10-01), `jinaai/jina-reranker-v2-base-multilingual` dan `jina-reranker-v3` (CC-BY-NC-4.0 → tidak permisif, tidak dipakai).

### 4.4 Metrik evaluasi (`code/evaluasi_rag.py`, inti) `[dijalankan]`

```python
def context_precision(rel):          # rel: daftar 0/1 menurut peringkat (definisi Ragas)
    hits = acc = 0
    for k, r in enumerate(rel, 1):
        if r: hits += 1; acc += hits / k
    return acc / hits if hits else 0.0
def context_recall(n_klaim_didukung, n_klaim_acuan): return n_klaim_didukung / n_klaim_acuan
def hit_at_k(ranked_ids, relevant, k): return any(i in relevant for i in ranked_ids[:k])
def mrr(ranked_ids, relevant, n=20):
    for r, i in enumerate(ranked_ids[:n], 1):
        if i in relevant: return 1 / r
    return 0.0
print(context_precision([1,0,1,0,0]), context_precision([0,0,1,0,1]))   # 0.8333333333333333 0.36666666666666664
```

### 4.5 Satu framework aktif: llama-index-core 0.14.26 (`code/rag_framework.py`) `[smoke]` + `[introspeksi]`

Signature terpasang (`inspect.signature`):
- `SentenceSplitter(separator=' ', chunk_size=1024, chunk_overlap=200, tokenizer=None, paragraph_separator='\n\n\n', chunking_tokenizer_fn=None, secondary_chunking_regex='[^,.;。？！]+[,.;。？！]?|[,.;。？！]', callback_manager=None, include_metadata=True, include_prev_next_rel=True, id_func=None)`
- `TokenTextSplitter(chunk_size=1024, chunk_overlap=20, tokenizer=None, callback_manager=None, separator=' ', backup_separators=['\n'], keep_whitespaces=False, include_metadata=True, include_prev_next_rel=True, id_func=None)`
- `VectorStoreIndex.from_documents(documents, storage_context=None, show_progress=False, callback_manager=None, transformations=None, **kwargs)`; `as_retriever(**kwargs)`; `as_query_engine(llm=None, **kwargs)`
- `Settings.chunk_size` = 1024, `Settings.chunk_overlap` = 200 (default global)
- `MockEmbedding(embed_dim: int)`, `MockLLM(max_tokens=None, …)` untuk uji tanpa jaringan.

```python
from llama_index.core import Document, VectorStoreIndex, Settings, MockEmbedding
from llama_index.core.llms import MockLLM
from llama_index.core.node_parser import SentenceSplitter
Settings.embed_model = MockEmbedding(embed_dim=8)     # ganti dengan embedding sungguhan di luar smoke test
Settings.llm = MockLLM(max_tokens=16)
docs = [Document(text=teks, metadata={"judul": judul, "tanggal": tgl}) for judul, tgl, teks in KORPUS]
nodes = SentenceSplitter(chunk_size=256, chunk_overlap=32).get_nodes_from_documents(docs)
index = VectorStoreIndex(nodes)
hasil = index.as_retriever(similarity_top_k=3).retrieve("Jam buka hari Sabtu?")
jawab = index.as_query_engine(similarity_top_k=3).query("Jam buka hari Sabtu?")
print(type(jawab).__name__, len(jawab.source_nodes))   # Response 2 (pada smoke 1 dokumen, top_k=2)
```

Hasil smoke (1 dokumen, `chunk_size=32`, `chunk_overlap=8`): 3 node; potongan pertama `'Perpustakaan buka pukul 08.00 sampai 20.'` (jebakan titik pada jam, §2.3; letak potongan bergantung pada jatah efektif chunk dan panjang metadata, jadi `rag_framework.py` memakai resep yang direproduksi di §2.3: `split_text` dengan `chunk_size=24`, bukan 32); `MockEmbedding` memberi skor 1,0 untuk semua node sehingga urutan tidak bermakna; `MockLLM` mengembalikan teks "text text …". Label kode di halaman: `[smoke]` untuk potongan ini, `[introspeksi]` untuk signature. Pemakaian embedding sungguhan (`llama-index-embeddings-huggingface`) dan LLM API tidak dipasang/dijalankan.

### 4.6 Kartu `kind: 'api'` (dokumentasi resmi, 24 Des 2026) `[tidak dijalankan: API berbayar]`

**Kartu 1 — Anthropic Citations (Messages API).**
```python
client.messages.create(model="claude-opus-5-6", max_tokens=1024, messages=[{"role": "user", "content": [
  {"type": "document", "source": {"type": "text", "media_type": "text/plain", "data": "<chunk D09-00>"},
   "title": "D09-00 Pengumuman Perubahan Layanan", "context": "Diterbitkan 15 November 2026", "citations": {"enabled": True}},
  {"type": "text", "text": "Berapa denda keterlambatan per buku per hari saat ini?"}]}])
```
| Field | Tipe | Arti |
|---|---|---|
| `document.source.type` | `"text"` \| PDF \| `"content"` | teks/PDF dipecah per kalimat; custom content tidak dipecah |
| `document.title`, `document.context` | string | metadata dokumen (tidak dikutip) |
| `citations.enabled` | bool | menyalakan sitasi per dokumen |
| keluaran `citations[].type` | `char_location` / `page_location` / `content_block_location` | indeks 0-based (karakter, blok) atau halaman 1-based; ujung eksklusif |
| keluaran `cited_text` | string | kutipan persis; tidak dihitung token output |
Jebakan: tidak kompatibel dengan `output_config.format` (400); `cache_control` dipasang pada blok dokumen, bukan pada blok sitasi; indeks dokumen 0-based lintas seluruh pesan. URL: https://platform.claude.com/docs/en/build-with-claude/citations

**Kartu 2 — Anthropic search result blocks.** Blok `{"type": "search_result", "source": "kb://D09-00", "title": "Pengumuman Perubahan Layanan", "content": [{"type": "text", "text": "..."}], "citations": {"enabled": true}}` di dalam `tool_result` dari tool pencarian buatanmu atau langsung di pesan user. `source` = "any stable string … a URL, or an internal identifier such as `kb://article-1234`". URL: https://platform.claude.com/docs/en/build-with-claude/search-results

**Kartu 3 — OpenAI `file_search` (Responses API).**
```python
client.responses.create(model="gpt-6.3-astra", input="Berapa denda keterlambatan saat ini?",
    tools=[{"type": "file_search", "vector_store_ids": ["<vs_id>"], "max_num_results": 5,
            "ranking_options": {"hybrid_search": {"embedding_weight": 0.7, "text_weight": 0.3}}}],
    include=["file_search_call.results"])
```
| Parameter | Nilai | Arti |
|---|---|---|
| `max_num_results` | 1–50 | batas hasil (Retrieval API langsung: default 10) |
| `ranking_options.hybrid_search` | bobot ≥ 0, minimal satu > 0 | campuran semantik vs kata kunci (hanya di tool, tidak di pencarian langsung) |
| `include` | `["file_search_call.results"]` | sertakan chunk mentah (default tidak) |
| `chunking_strategy.static` (saat menambah berkas) | `max_chunk_size_tokens` 100–4096 (default 800), `chunk_overlap_tokens` ≤ setengahnya (default 400) | pemecahan dokumen |
Keluaran: item `file_search_call` + pesan dengan anotasi `file_citation`. Bobot 0,7/0,3 di contoh = nilai ilustratif, bukan rekomendasi vendor. URL: https://developers.openai.com/api/docs/guides/tools-file-search dan …/guides/retrieval

**Kartu 4 (pembanding singkat) — Gemini File Search.** `file_search_store_names`, `metadata_filter` (sintaks filter daftar, contoh `'author="Robert Graves"'`), saat unggah `config={'chunking_config': {'white_space_config': {'max_tokens_per_chunk': 200, 'max_overlap_tokens': 20}}}` (contoh Python dokumentasi), embedding store `models/gemini-embedding-2`, anotasi `file_citation` (+`page_number`). Model yang didukung termasuk `gemini-4-carbon`, `gemini-4-neon`, `gemini-helium`, `gemini-4-hydrogen`. URL: https://ai.google.dev/gemini-api/docs/file-search (dialihkan ke aistudio.google.com/docs/file-search). Catatan: struktur dibaca dari contoh kode, bukan dari referensi API; default ukuran chunk tidak disebut.

## 5. Angka penting & praktik industri

**5.1 Harga untuk kalkulator (USD per 1 juta token, tarif standar, dibuka 24 Des 2026)**

| Model | Input | Tulis cache | Baca cache | Output | Ambang konteks panjang | Sumber |
|---|---|---|---|---|---|---|
| claude-fable-5-2 | 8,00 | 10,00 (5 mnt) / 16,00 (1 jam) | 0,20 (0,025×) | 40,00 | tidak ada (flat 1M) | platform.claude.com pricing |
| claude-opus-5-6 | 4,00 | 5,00 / 8,00 | 0,20 (0,05×) | 20,00 | tidak ada | idem |
| claude-sonnet-5-6 | 2,00 | 2,50 / 4,00 | 0,10 (0,05×) | 10,00 | tidak ada | idem |
| claude-haiku-5-5 (≤ 100K) | 0,10 | 0,125 / 0,20 | 0,01 (0,1×) | 0,50 | > 100.000 token: 0,50 / 0,625 / 1,00 / 0,05 / 2,50 | idem |
| gpt-6.3-astra | 8,00 | 10,00 (30 mnt) / 20,00 (12 jam) | 0,40 | 40,00 | > 272.000 token: 16 / 20 / 40 / 0,80 / 60 | developers.openai.com pricing |
| gpt-6.2-sol | 2,00 | 2,50 / 5,00 | 0,10 | 10,00 | > 272.000: 4 / 5 / 10 / 0,20 / 15 | idem |
| gpt-6-luna | 0,10 | 0,125 / 0,25 | 0,01 | 0,50 | > 272.000: 0,20 / 0,25 / 0,50 / 0,02 / 0,75 | idem |
| gemini-4-carbon | 4,00 | (implisit) | 0,20 | 20,00 | tidak disebut | ai.google.dev pricing |
| gemini-4-neon | 3,00 | (implisit) | 0,15 | 15,00 | tidak disebut | idem |
| gemini-helium | 1,50 | (implisit) | 0,075 | 7,50 | tidak disebut | idem |
| text-embedding-3-small | 0,02 | — | — | — | — | OpenAI pricing |

Aturan yang tertulis di halaman resmi: Anthropic "The 5-minute cache saves money after one read, and the 1-hour cache after two"; Claude 4.6+ (kecuali Haiku 5.5) "include the full 1M token context window at standard pricing"; OpenAI "Above 272,000 input tokens, Long rates apply to all input and output tokens in that request" dan tarif tulis cache "are total write rates, not surcharges"; minimum prefix yang bisa di-cache OpenAI 1.024 token untuk GPT-5.6 ke atas; Gemini 4 "Implicit caching only (explicit caching is not supported)" dan peringatan: "Starting January 12, 2027, cache writes on all Gemini 4 models cost 1.25x … with a default minimum 5-minute TTL for the 95% read discount (0.05x)".

**5.2 Default chunking (fakta bersumber)**

| Sistem | Ukuran | Tumpang-tindih | Batas | Sumber |
|---|---|---|---|---|
| OpenAI vector store | 800 token | 400 token | 100–4096; overlap ≤ ukuran/2 | developers.openai.com retrieval guide |
| llama-index-core 0.14.26 `SentenceSplitter` | 1024 token | 200 | — | introspeksi |
| llama-index-core 0.14.26 `TokenTextSplitter` | 1024 token | 20 | — | introspeksi |
| Gemini File Search | tidak disebut | tidak disebut | contoh kode 200/20 | ai.google.dev file-search |
| Anthropic Citations | per kalimat (granularitas sitasi) | — | custom content tidak dipecah | platform.claude.com citations |
| Lewis dkk. 2020 | 100 kata | 0 (disjoint) | 21 juta dokumen | arXiv 2005.11401 |
| Contextual retrieval (Anthropic) | contoh biaya 800 token | — | konteks 50–100 token per chunk | anthropic.com, 2024 |

Aturan praktis (bukan fakta bersumber): mulai dari chunk 256–512 token yang mengikuti struktur, tumpang-tindih 10–20%, top-k 5–20 sesudah rerank, lalu ukur dengan kumpulan uji; jangan meniru angka dari tutorial tanpa mengukur pada korpusmu.

**5.3 Angka hasil yang bisa dikutip halaman**
- Contextual retrieval: −35% / −49% / −67% kegagalan top-20 (5,7% → 3,7% / 2,9% / 1,9%); top-150 → rerank → top-20; 5, 10, 20 chunk dicoba, 20 terbaik di eksperimen mereka; US$1,02 per juta token dokumen (asumsi Anthropic 2024).
- Search-R1: +41% (Qwen2.5-7B) dan +20% (Qwen2.5-3B) dibanding baseline RAG "under the same setting".
- ALCE: model terbaik tanpa dukungan sitasi lengkap ±50% kasus ELI5.
- Leng dkk.: hanya sedikit model mempertahankan akurasi di atas 64K token (2024; model 2024).
- Ukuran konteks 2026 (R00): Claude 4.6+ 1M token; GPT-6.x 1.050.000 (input maks 922.000); Gemini Carbon 1M.
- Batas layanan terkelola: OpenAI berkas ≤ 512 MB dan ≤ 5.000.000 token, penyimpanan US$0,10/GB/hari sesudah 1 GB, US$2,50/1.000 panggilan; Gemini File Search berkas ≤ 100 MB, total store 1 GB (gratis) / 10 GB / 100 GB / 1 TB per tier, saran < 20 GB per store, ukuran store ≈ 3× input (memuat embedding).

**5.4 Versi alat (PyPI, 24 Des 2026)**: ragas 0.4.4 (2026-11-14), llama-index-core 0.14.26 (2026-11-13), langchain-text-splitters 1.2.0 (2026-11-23), langchain-core 1.9.6 (2026-12-21), haystack-ai 3.6.0 (2026-12-10), deepeval 4.3.7 (2026-12-01), graphrag 3.3.0 (2026-10-08), lightrag-hku 1.5.8 (2026-11-23), chonkie 1.7.0 (2026-07-07), bm25s 0.3.17 (2026-11-27), faiss-cpu 1.16.1 (2026-12-04), anthropic 2.25.0 (2026-12-22), openai 3.76.1 (2026-12-23), google-genai 3.12.0 (2026-12-18).

**5.5 Praktik industri (berlabel)**
- Hybrid BM25 + dense + rerank adalah konfigurasi awal yang lazim; layanan terkelola mengemasnya (OpenAI `hybrid_search`, Gemini File Search, Anthropic merekomendasikan contextual BM25 + embeddings + reranking). *Fakta bersumber untuk ketiga vendor; "lazim" = aturan praktis.*
- RAG terkelola (OpenAI file search, Gemini File Search) memindahkan chunking dan indeks ke vendor: cepat dibangun, tetapi chunking, model embedding, dan reranker tidak sepenuhnya bisa diatur; evaluasi tetap tanggung jawab pengembang. *Aturan praktis.*
- Agent pengodean 2026 banyak memakai pencarian teks (grep/ripgrep) + baca berkas alih-alih indeks vektor; bukti akademik awal (Mei 2026) mendukung pada benchmark tertentu. *Status: tren, bukan konsensus.*

## 6. Perkembangan terbaru 2025–2026

| Tanggal | Peristiwa | Sumber primer (dibuka) | Mengapa penting |
|---|---|---|---|
| 2025-01-23 | Anthropic merilis Citations di API | release notes Anthropic | sitasi dengan penunjuk yang dijamin valid, `cited_text` tanpa biaya output |
| 2025-02-14 | LaRA: RAG vs konteks panjang, "No Silver Bullet" | arXiv 2502.09977 | bukti bahwa pilihan bergantung pada model, tugas, panjang |
| 2025-02-19 | GraphRAG paper v2 | arXiv 2404.16130v2 | versi terkini metode graf + ringkasan komunitas |
| 2025-03-12 | Search-R1: RL untuk belajar memanggil mesin pencari | arXiv 2503.09516 | RAG agentic sebagai keterampilan yang dilatih |
| 2025-05-07 | Web search tool Anthropic di API | release notes | grounding web sebagai tool bawaan |
| 2025-07-03 / 2025-08-08 | Search result content blocks: beta, lalu GA (Claude API, Vertex AI); Bedrock 2025-11-21 | release notes | sitasi alami untuk hasil RAG milik sendiri |
| 2025-07-07 | Late chunking v3 | arXiv 2409.04701v3 | konteks dokumen ke dalam vektor chunk tanpa LLM |
| 2025-11-06 | Gemini API File Search (RAG terkelola; penyimpanan gratis, bayar embedding saat indeks) | blog.google | RAG terkelola dari vendor model ketiga |
| 2026-04-20 | `ibm-granite/granite-embedding-97m-multilingual-r2` (Apache-2.0, Indonesia termasuk enhanced support) | huggingface.co API + README | embedder multibahasa kecil untuk CPU; dipakai aset lab |
| 2026-05-03 | "Direct corpus interaction": agent dengan grep/baca berkas mengalahkan baseline sparse/dense/rerank di beberapa dataset BRIGHT/BEIR | arXiv 2605.05242 | pergeseran ke agentic search |
| 2026-05-05 | Gemini File Search multimodal (dengan `gemini-embedding-2`) | blog.google | sitasi halaman (`page_number`) dan metadata |
| 2026-05-14 | "Is Grep All You Need?": grep umumnya lebih akurat dari vektor di harness yang diuji | arXiv 2605.15184 | hasil bergantung harness (M33) |
| 2026-10-01 s/d 11-13 | Reranker baru di HF: `Horizon-Labs/multilingual-reranker-small` (Apache-2.0), `hindsight-ai/hs-rerank-1` (MIT, 8 bahasa tanpa Indonesia), `nvidia/Nemotron-3.5-Rerank-1B-BF16` (lisensi "other") | huggingface.co API | pilihan reranker bergerak cepat; cek lisensi dan bahasa |
| 2026-10-08 / 11-14 | `graphrag` 3.3.0; `ragas` 0.4.4 | PyPI | versi alat yang dikutip |
| 2026-12-24 | Harga: GPT-6.x tarif "Long" > 272K token; Claude 4.6+ flat 1M; Haiku 5.5 naik > 100K; Gemini 4 cache implisit, tulis cache 1,25× mulai 2027-01-12 | halaman harga resmi | menentukan hasil `lab-rag-vs-panjang` |

Yang **belum** berubah per tanggal riset: tidak ada vendor yang menerbitkan angka resmi "akurasi RAG" untuk layanan terkelolanya; evaluasi tetap di tangan pengembang. Klaim komunitas bahwa "RAG sudah mati" karena konteks 1M tidak didukung angka biaya (§2.9) dan baru didukung sebagian oleh bukti agentic search untuk kasus agent.

## 7. Spesifikasi lab interaktif

Data bersama: sidecar `research/data/R29-rag.json` → aset `rag-praterhitung` (kunci `korpus_arunika`, `pertanyaan_uji`, `chunks_acuan`, `kandidat_rerank`, `grid_chunking_bm25`, `jawaban_contoh`, `harga_snapshot`, `uji_vektor`). Ukuran sidecar ±253 KB setelah verifikasi menambah dua baris harga (di bawah anggaran 1,5 MB per aset). Fungsi yang harus identik di JavaScript dan Python:

```text
docPlain(doc): untuk tiap baris teks, buang awalan /^#+\s*/; gabung baris tak kosong dengan spasi; ciutkan spasi.
tokBM25(s): s.toLowerCase().match(/[0-9a-zà-ÿ]+/g) || []
chunkTetap(doc, c, o): w = docPlain(doc).split(' '); s = 0; ulang { ambil w[s : s+c]; jika s+c >= |w| berhenti; s += c-o }
chunkStruktur(doc, c, judul): bagian dipisah baris '## '; kata heading = kata judul bagian;
   room = max(c - |heading|, 8); kemas paragraf utuh selama |cur|+|par| <= room (kalau lebih, simpan cur, mulai baru);
   paragraf > room dipecah jendela room kata (tanpa overlap); setiap chunk = heading + isi;
   judul=true → awali dengan "<judul dokumen H1> | ".
BM25(chunks): idf = ln(1 + (N - df + 0.5)/(df + 0.5)); suku query UNIK;
   skor = Σ idf·f·(k1+1)/(f + k1·(1 - b + b·L/avgdl)), k1 = 1.5, b = 0.75 (varian Lucene = tanpa (k1+1), peringkat sama)
urutan: skor menurun, seri → indeks chunk lebih kecil dulu.
tercakup(span, chunk): chunk.text mengandung span sebagai substring persis (spasi tunggal).
```

### 7.1 `lab-pipeline-rag-3d` — Pipeline RAG dari Ujung ke Ujung (3D, aset nyata)

**Tujuan.** Satu pertanyaan mengalir sebagai paket melewati tujuh stasiun 3D: (1) Pertanyaan → (2) Query (token BM25 + "embedding" praterhitung) → (3) Indeks & cari (BM25 live atas 46 chunk acuan; dense dari aset; RRF) → (4) Urutkan ulang (logit aset) → (5) Susun prompt (template §2.6, hitung token ≈ kata × 1,757) → (6) Jawaban bersitasi (aset) → (7) Cek dukungan (algoritma §7.4). *Yang harus disadari:* mutu jawaban dibatasi tahap terlemah, dan itu sering retrieval/rerank, bukan model — tetapi tidak selalu (Q35 gagal di generasi walau konteks benar).

**Data.** `chunks_acuan` (46), `pertanyaan_uji` (50), `kandidat_rerank` (20 kandidat per pertanyaan dengan `bm25`, `dense`, `rrf`, `rerank`, `rel`), `jawaban_contoh.jawaban_model` (10 jawaban nyata Qwen2.5-0.5B untuk Q02, Q07, Q17, Q19, Q24, Q27, Q35, Q40, Q45, Q48), `jawaban` acuan (tulisan manusia) untuk semua 50.

**Algoritma.**
```text
q = pertanyaan terpilih
bm = BM25(chunks_acuan).skor(q.teks)                 # live
dense = dari aset hanya untuk 20 kandidat; chunk lain tampil abu-abu "tidak dihitung"
mode ∈ {BM25, dense, hybrid}: daftar = urut(bm) | urut(dense kandidat) | kandidat dalam urutan rrf aset
rerank on → urut ulang 20 kandidat menurut logit; off → pakai daftar
konteks = k teratas; tandai chunk relevan (q.chunk_relevan) hijau
readout per stasiun: hit (ada chunk relevan di top-k?), recall span, token prompt
jawaban: bila (mode=hybrid, rerank=on, k=3) dan q ada di jawaban_model → tampilkan jawaban model + label emas;
         selain itu tampilkan jawaban acuan berlabel "acuan manusia (bukan keluaran model)"
```

**Kontrol.** Dropdown pertanyaan (50; default Q17), mode retrieval {BM25, dense, hybrid} (default hybrid), sakelar rerank (default on), k ∈ {1,…,5} (default 3), sakelar "tampilkan tanggal dokumen". Klik stasiun → panel samping memperlihatkan masukan/keluaran (token query, 5 skor teratas, prompt lengkap, jawaban, label dukungan).

**Visual.** `V3.flow(path, {packets})` sepanjang jalur melengkung tujuh stasiun (kotak `V3.box` berlabel); di stasiun 3, 46 chunk sebagai bola kecil (`V3.spheres`) yang tingginya = skor dan warnanya = dokumen (10 warna); chunk relevan bercincin hijau. Paket berubah warna saat melewati stasiun yang "gagal" (merah bila chunk relevan hilang dari daftar). Mode 2D cadangan untuk layar 390 px: jalur horizontal.

**Vektor uji** (`[dijalankan]`, chunk acuan, BM25 dengan faktor (k1+1); dalam kurung varian Lucene):
1. Q17 "Berapa denda keterlambatan per buku per hari saat ini?" → token unik [berapa, buku, denda, hari, ini, keterlambatan, per, saat]; top-3 BM25: D09-00 13,0056 (5,2023), D03-02 11,5041 (4,6017), D09-01 7,7065 (3,0826). Sesudah rerank: D03-02 (logit 6,0558) di atas D09-00 (5,7574).
2. Q25 "Apa nama jaringan Wi-Fi perpustakaan?" → D04-03 17,0053 (6,8021), D10-00 4,1795, D01-00 1,2396.
3. Query bebas "parkir motor" → D05-05 5,7206 (2,2882); semua chunk lain 0 (token "motor" tidak ada di korpus).
4. Statistik indeks: N = 46, avgdl = 42,3913 token BM25; idf("denda") = 1,7101 (df 8); idf("perpustakaan") = 0,6515 (df 24).
5. Q07, hybrid + rerank, k = 3 → konteks [D02-02, D06-04, D02-01]; chunk relevan D02-00 tidak ada (sebelum rerank ia peringkat 2); jawaban model "Mahasiswa harus membayar untuk menjadi anggota." (salah).
6. Q35, k = 3 → konteks [D06-01, D09-02, D06-00] memuat kedua bukti; jawaban model "Di ruang anak." (salah: generasi).

**Kasus tepi.** Pertanyaan tak terjawab (Q45–Q50): tidak ada chunk hijau; stasiun 6 menyorot apakah jawaban abstain (Q45: "Tidak ada di dokumen." benar; Q48: "Perpustakaan tidak meminjamkan laptop kepada pengunjung." karangan). Mode dense untuk chunk di luar 20 kandidat: tampil sebagai "tidak praterhitung", jangan diisi nol diam-diam.

### 7.2 `lab-chunking` — Ukuran Chunk & Tumpang-tindih (2D, aset nyata)

**Tujuan.** Pembaca menggeser ukuran chunk dan tumpang-tindih; lab memotong 10 dokumen secara live, membangun BM25, menjalankan 44 pertanyaan terjawab, dan menampilkan tingkat temuan serta token yang masuk prompt. *Yang harus disadari:* chunk kecil mudah ditemukan tetapi kehilangan konteks dan memotong bukti; chunk besar sebaliknya (bukti utuh, token boros).

**Data.** `korpus_arunika.dokumen`, `pertanyaan_uji` (span `bukti`), `grid_chunking_bm25` (untuk kurva latar dan validasi).

**Algoritma.**
```text
chunks = ⋃_doc (mode=='tetap' ? chunkTetap(doc,c,o) : chunkStruktur(doc,c,judul))
bm = BM25(chunks)
untuk q di 44 pertanyaan terjawab:
   top = k chunk teratas bm.skor(q.teks)
   cover = [any(span ⊂ t) for span in q.bukti]   (t ∈ top)
   temuan += all(cover); spanRecall += mean(cover); kataPrompt += Σ |t|
batasAtas = fraksi q yang semua span-nya ⊂ suatu chunk (berapa pun peringkatnya)
tokenPrompt ≈ kataPrompt × 1.757 (rasio o200k korpus ini)
kataIndeks = Σ |chunk|; teori satu dokumen: N = 1 + ceil((D-c)/(c-o)), T = D + (N-1)o
```

**Kontrol.** Mode {tetap, struktur} (default tetap); c ∈ {16, 24, 32, 48, 64, 96, 128, 192, 256} kata (default 64); o ∈ {0, 12,5%, 25%, 50%} dari c, dibulatkan (default 25% = 16); sakelar "judul dokumen di depan chunk" (hanya mode struktur); k ∈ {1,…,10} (default 3); dropdown dokumen untuk pita visual.

**Visual.** (a) Pita dokumen terpilih: kata sebagai garis tipis, batas chunk sebagai kurung berwarna bergantian, daerah tumpang-tindih diarsir; span bukti hijau bila utuh dalam satu chunk, merah bila terbelah. (b) Dua grafik `Plot`: temuan@k dan batas atas vs c (garis per o; titik konfigurasi aktif), serta "kata prompt @k" vs c. (c) Kartu angka: jumlah chunk, kata indeks (dan rasio terhadap 1.701), temuan@k, span recall, token prompt.

**Vektor uji** (`[dijalankan]`; k = 3 kecuali disebut):
1. tetap, c = 16, o = 0 → 111 chunk; kata indeks 1.701; batas atas 0,2727; temuan@3 0,2045; kata prompt rata-rata 47,1.
2. tetap, c = 32, o = 0 → 58 chunk; batas atas 0,7273; temuan@1 0,5909, @3 0,6364, @5 0,6591.
3. tetap, c = 32, o = 16 → 101 chunk; kata indeks 3.157; batas atas 1,0; temuan@3 0,8864.
4. tetap, c = 64, o = 16 → 37 chunk; kata indeks 2.133; temuan@3 0,9091, @5 1,0; kata prompt @3 180,0.
5. struktur, c = 64 → 46 chunk; kata indeks 1.649; temuan@3 0,9091; kata prompt @3 114,5; dengan judul → kata indeks 1.945, kata prompt @3 134,3, temuan sama.
6. tetap, c = 256 (berapa pun o ≤ 128) → 10 chunk (satu per dokumen; dokumen terpanjang 200 kata); temuan@3 1,0; kata prompt @3 527,9.

**Kasus tepi.** o ≥ c dilarang (slider o dibatasi < c; untuk c = 16 dan 50% → o = 8). c lebih besar dari dokumen → 1 chunk per dokumen (rumus N = 1). Pertanyaan multi-bukti (Q02, Q07, Q35, Q40) hanya "ditemukan" bila semua span tercakup di top-k.

### 7.3 `lab-rerank` — Ambil Banyak, Urutkan Ulang (2D, aset nyata)

**Tujuan.** Melihat 20 kandidat teratas (RRF BM25 + dense) beserta logit reranker, perubahan urutannya, dan metrik sebelum–sesudah. *Yang harus disadari:* reranker menaikkan chunk yang benar-benar menjawab dalam banyak kasus, tetapi skornya bukan peluang dan tidak mengenal tanggal; ambang abstain dari skor reranker selalu berupa kompromi.

**Data.** `kandidat_rerank.pertanyaan[*].kandidat` (20 baris: `chunk`, `bm25`, `dense`, `rrf`, `rerank`, `rel`), `urutan_rerank`, `metrik`, `rerank_maks`.

**Algoritma.**
```text
sebelum = kandidat dalam urutan rrf (atau bm25/dense sesuai pilihan, HANYA di antara 20 kandidat)
sesudah = kandidat diurut logit rerank menurun (seri → urutan sebelum)
per pertanyaan: hit@1, hit@3, MRR@20 (relevan = rel==1)
agregat atas 44 pertanyaan terjawab
ambang t: abstain jika max(logit) < t → hitung salah-abstain (terjawab) dan benar-abstain (tak terjawab)
```

**Kontrol.** Dropdown pertanyaan (default Q08); urutan "sebelum" {RRF, BM25, dense}; slider ambang t ∈ [−6, 11] langkah 0,5 (default 0); sakelar "sorot pertanyaan bergantung waktu" (Q02, Q17, Q18).

**Visual.** *Slope chart*: kolom kiri = peringkat sebelum, kanan = sesudah, garis menghubungkan chunk yang sama (hijau = relevan, abu = tidak); teks chunk muncul saat hover. Panel agregat: tabel empat metode (§2.5). Panel ambang: histogram max logit per pertanyaan (44 terjawab biru, 6 tak terjawab oranye) dengan garis t.

**Vektor uji** (`[dijalankan]`):
1. Agregat: RRF hit@1 0,8409 / hit@3 1,0 / MRR@20 0,9167 → rerank 0,8864 / 1,0 / 0,9394; BM25 0,8409 / 0,9318 / 0,9023; dense 0,7727 / 0,9545 / 0,8625.
2. Q08: RRF [D02-03, D02-01, D02-00, …] (relevan D02-01 peringkat 2) → rerank [D02-01, D10-00, D07-02, …] (peringkat 1).
3. Q17: RRF peringkat 1 = D03-02 (seri RRF 0,032522 dengan D09-00, pecah oleh indeks chunk); rerank tetap D03-02 (6,0558) > D09-00 (5,7574) → hit@1 = 0 sebelum dan sesudah.
4. Q24: RRF [D04-01 (relevan), D03-02, …] → rerank [D03-02, D09-00, D04-01] (turun ke 3).
5. Ambang: t = −2 → 4/44 salah-abstain, 1/6 benar-abstain; t = 0 → 10/44, 2/6; t = 2 → 16/44, 5/6; t = 4 → 22/44, 6/6.
6. Max logit tak terjawab: Q45 3,184; Q46 0,689; Q47 0,318; Q48 −4,279; Q49 −1,638; Q50 0,243. Max logit terjawab terendah: Q07 −3,96; Q09 −3,44; Q33 −2,50.

**Kasus tepi.** Untuk tak terjawab, hit tidak didefinisikan (tampilkan "—"). Urutan "BM25" di lab ini adalah urutan BM25 di antara 20 kandidat RRF, bukan top-20 BM25 global: beri catatan kecil.

### 7.4 `lab-cek-dukungan` — Kalimat Ini Didukung Sumber Mana? (2D, aset nyata)

**Tujuan.** Jawaban dipecah per kalimat; tiap kalimat ditautkan ke chunk pendukung atau ditandai tidak didukung. Tiga "penilai" berdampingan: label emas manusia, pemeriksa heuristik (live), dan cosine kalimat–chunk (praterhitung). *Yang harus disadari:* retrieval yang benar tidak menjamin jawaban setia; sitasi yang valid tidak menjamin klaim benar; kemiripan tinggi tidak sama dengan dukungan.

**Data.** `jawaban_contoh.jawaban_rancang` (10 jawaban, 19 kalimat, label emas) dan `jawaban_contoh.jawaban_model` (10 jawaban nyata Qwen2.5-0.5B, 13 kalimat; label emas ditulis builder dari tabel di bawah).

**Algoritma pemeriksa (identik dengan `rag.py`).**
```text
STOP = {yang dan di ke dari untuk dengan pada adalah itu ini atau juga bila oleh dalam secara akan sebagai para setiap}
       ("tidak" sengaja TIDAK dibuang: negasi bermakna)
konten(s) = [t ∈ tokBM25(s) | t ∉ STOP]
angka(s)  = { n.replace('.','').replace(',','') : n ∈ s.match(/\d+(?:[.,]\d+)*/g) }
pecah(jawaban): split pada /(?<=[.!?\]])\s+(?=[A-Z])/
untuk tiap kalimat: sitasi = semua [Dxx-yy]; kalimat bersih = tanpa sitasi
   kandidat chunk = sitasi, atau 3 chunk konteks bila tanpa sitasi
   recall = |{t ∈ konten(kalimat) : t ∈ konten(chunk)}| / |konten(kalimat)|
   label = 'didukung' jika recall ≥ θ dan angka(kalimat) ⊆ angka(chunk);
           'angka tidak cocok' jika angka tidak ⊆; selain itu 'tidak didukung'
   pilih chunk dengan label terbaik, lalu recall tertinggi
kalimat abstain (cocok /tidak (ada|disebut) di dokumen/i) → label 'abstain' (lewati pemeriksaan)
```

**Kontrol.** Daftar jawaban (default "Q45 halusinasi"); slider θ ∈ [0,3; 0,9] langkah 0,05 (default 0,6); sakelar "tampilkan token yang cocok" (token kalimat hijau bila ada di chunk, merah bila tidak; angka ditandai kotak); sakelar "tampilkan cosine".

**Visual.** Dua kolom: kiri kalimat-kalimat jawaban dengan chip sitasi; kanan chunk yang dirujuk dengan sorotan token yang cocok. Garis penghubung kalimat → chunk; warna garis = label heuristik; ikon kecil = label emas; ketidaksepakatan diberi tanda seru. Ringkasan bawah: "faithfulness heuristik" = didukung/total vs "faithfulness emas".

**Vektor uji** (`[dijalankan]`, θ = 0,6):
1. "Ya, perpustakaan menyediakan parkir sepeda motor gratis di halaman depan [D05-05]." → recall 0,7778; angka cocok (tidak ada angka); heuristik **didukung**; emas **tidak didukung**; cosine 0,9278.
2. "Mahasiswa membayar Rp20.000 per tahun [D02-02]." → token konten [mahasiswa, membayar, rp20, 000, per, tahun], 4/6 ada → recall 0,6667; angka {20000} ⊆ {25000, 20000, 15000}; heuristik didukung; emas bertentangan; cosine 0,8542.
3. "Pada 13 Januari 2027 sesi Dongeng Anak diadakan di aula karena ruang anak sedang direnovasi [D09-02]." → recall 0,6923; angka {13, 2027} ⊄ {5, 19, 2027} → **angka tidak cocok**; emas didukung (13 ada di rentang 5–19).
4. "Denda dapat dihapus bila anggota menyumbangkan satu buku baru [D07-01]." → recall 0,25 → tidak didukung (emas sama: sitasi tidak memuat klaim); cosine 0,8373.
5. Jawaban model Q02 "Jam perpustakaan buka pada hari Sabtu adalah 09.00 sampai 16.00 [D01-02]." → recall 1,0; angka {0900, 1600} ⊆ chunk → heuristik didukung; emas **salah** (16.00 milik ruang anak; jam Sabtu 09.00–15.00, mulai 2027-01-01 09.00–17.00).
6. Jawaban model Q48 "Perpustakaan tidak meminjamkan laptop kepada pengunjung." (tanpa sitasi, konteks [D04-01, D10-00, D08-02]) → recall 0,3333 → tidak didukung (emas: karangan; seharusnya abstain).

Label emas untuk 10 jawaban model (ditulis riset ini): Q02 salah (campur jam ruang anak), Q07 salah (bertentangan), Q17 benar tanpa sitasi, Q19 salah (aturan 2024 + melewatkan Desember Membaca; kalimat terakhir terpotong "Rp50."), Q24 benar tanpa sitasi, Q27 benar tanpa sitasi, Q35 salah (abaikan renovasi), Q40 sebagian (tanpa pengecualian hewan pendamping), Q45 benar (abstain), Q48 karangan. Heuristik vs emas pada 19 kalimat rancangan: dari 10 kalimat emas-didukung, 8 lolos; dari 5 kalimat tak didukung/bertentangan, 3 tertangkap dan 2 lolos; 2 kalimat sumber usang dinilai didukung (sesuai definisi faithfulness, tetapi jawabannya salah per 24 Des 2026); 1 kalimat abstain.

**Kasus tepi.** Kalimat tanpa sitasi → periksa terhadap semua chunk konteks dan beri ikon "tanpa sitasi". Sitasi ke ID yang tidak ada di konteks → label "sitasi tidak valid". Angka dengan titik ribuan dan jam ("20.000", "16.00") dinormalisasi dengan membuang titik/koma, sehingga "16.00" dan "1600" dianggap sama (keterbatasan yang disengaja dan disebut di teks).

### 7.5 `lab-rag-vs-panjang` — RAG atau Masukkan Semuanya? (2D, kalkulator)

**Tujuan.** Ukuran korpus, jumlah pertanyaan, harga, dan cache → biaya serta latensi dua pendekatan dan titik impasnya. *Yang harus disadari:* jawabannya bergantung angka: korpus kecil + pertanyaan beruntun → konteks panjang ber-cache bisa menang; korpus besar → RAG menang telak; ambang harga konteks panjang dan TTL cache sering menentukan.

**Data.** `harga_snapshot` (dengan tanggal 2026-12-24 dan URL; tampilkan kotak "sumber dan tanggal"); rumus §2.9.

**Algoritma.**
```text
masukan: model, D, Q, k, c, s, q, a, p_e, ttl ∈ {pendek, panjang}, λ (pertanyaan/jam), prefillRate (ilustratif)
harga(model, panjangPrompt): pakai tarif 'panjang' bila panjangPrompt > ambang model
RAG: prompt = s+q+k·c; perQ = prompt·p_in + a·p_out; indeks = D·p_e (o=0) ; total = indeks + Q·perQ
LC: prompt = s+D+q; jika s+D > batas konteks/input model → tandai "tidak muat"
    first = (s+D)·p_w + q·p_in + a·p_out ; warm = (s+D)·p_r + q·p_in + a·p_out
    h = 1 - exp(-λ·TTL)            (Poisson; TTL 5 mnt/1 jam Anthropic, 30 mnt/12 jam OpenAI, 5 mnt Gemini 2027)
    total = first + (Q-1)·(h·warm + (1-h)·first)
Q* = bilangan bulat terkecil dengan totalLC(Q) < totalRAG(Q) (atau "tidak pernah" bila marginal LC ≥ RAG)
D* = k·c·p_in/p_r
latensi (ilustratif): RAG ≈ t_retrieval + (s+q+kc)/prefillRate ; LC dingin ≈ (s+D)/prefillRate ; LC hangat: bagian cache dianggap jauh lebih cepat (faktor slider, ilustratif)
```

**Kontrol.** Model (dropdown 10 model LLM di `harga_snapshot.model`; baris `text-embedding-3-small` hanya sumber \(p_e\), bukan pilihan model; default claude-sonnet-5-6); D log-slider 1.000–2.000.000 (default 50.000); Q 1–100.000 (default 100); k 1–20 (5); c 100–2.000 (400); s (500), q (50), a (300); harga embedding (0,02); jenis TTL; λ 0,1–600/jam (default 60, artinya cache selalu hangat); prefillRate (ilustratif, default 10.000 token/detik, berlabel "asumsi, bukan angka vendor").

**Visual.** Grafik garis biaya kumulatif vs Q (dua garis, titik impas ditandai); grafik biaya per pertanyaan vs D (log-x) dengan garis vertikal D* dan pita "melewati ambang tarif panjang"/"tidak muat konteks"; kartu angka. Mode Gemini: catatan "harga tulis cache berubah 12 Jan 2027".

**Vektor uji** (`[dijalankan]`; s 500, q 50, a 300, k 5, c 400, p_e 0,02, cache selalu hangat):
1. Sonnet 5.6, D 20.000, Q 100 → RAG per tanya 0,0081, indeks 0,0004, total 0,8104; LC pertama 0,05435, hangat 0,00515, total 0,5642; Q* = 17.
2. Sonnet 5.6, D 50.000 → LC hangat 0,00815 > RAG 0,0081 → Q* "tidak pernah"; total 100: 0,811 vs 0,9362.
3. Sonnet 5.6, D 800.000 → RAG 0,826; LC 10,2362.
4. Haiku 5.5, D 200.000 (prompt > 100K → tarif panjang) → LC pertama 0,126087, hangat 0,0108; RAG per tanya 0,000405.
5. GPT-6.2 Sol, D 800.000 (> 272K → Long) → LC pertama 4,0072, hangat 0,1648, total 100 = 20,3224.
6. Gemini Neon, D 20.000 → Q* = 14; D* (semua model rasio 20) = 40.000; Haiku 5.5 D* = 20.000. Peluang hangat: λ 2/jam TTL 5 mnt → 0,1535; 12/jam → 0,6321; 60/jam → 0,9933; λ 2/jam TTL 1 jam → 0,8647.

**Kasus tepi.** D > input maks (GPT-6.x 922.000; Claude 1M termasuk instruksi) → LC "tidak muat"; Q = 1 → LC tanpa manfaat cache (bayar tulis); model tanpa tulis cache eksplisit (Gemini sebelum 2027-01-12) → p_w = p_in; λ kecil → h → 0, LC kembali membayar tulis setiap pertanyaan.

## 8. Spesifikasi gambar, diagram & storyboard video

**G1 — Pipeline RAG dasar.** Dua jalur horizontal: atas "tahap indeks (sekali)" — Dokumen → Urai → Chunk → Embed + BM25 → Indeks (silinder); bawah "tahap query (tiap pertanyaan)" — Pertanyaan → (Tulis ulang) → Cari (leksikal + dense, RRF) → Urutkan ulang → Susun prompt → LLM → Jawaban bersitasi → (Cek dukungan). Garis putus-putus dari Indeks ke Cari. Angka contoh di bawah kotak dari pipeline acuan: "10 dokumen · 46 chunk", "20 kandidat", "3 chunk", "±485 token prompt". Sitasi: "diadaptasi dari Lewis dkk. (2020) dan Barnett dkk. (2024)".

**G2 — Chunking dengan tumpang-tindih pada dokumen berstruktur.** Dokumen D03 digambar sebagai halaman dengan dua heading ("Lama peminjaman", "Denda keterlambatan"). Kiri: chunk tetap c = 32, o = 8 kata (kurung berwarna bergantian, daerah tumpang-tindih diarsir), satu kalimat bukti terbelah ditandai merah. Kanan: chunk struktur (satu kurung per bagian), kalimat bukti utuh hijau. Bawah: rumus \(N=1+\lceil (D-c)/(c-o)\rceil\), \(T=D+(N-1)o\) dengan contoh "1 juta token, 800/400 → 2.499 chunk, 1.999.200 token". Tanpa sitasi eksternal (gambar asli kursus).

**G3 — Perbaikan sisi query dan sisi indeks.** Dua panel berhadapan dengan indeks di tengah. Kiri (query): query asli "jam buka saat bulan puasa?" → Query rewriting ("jam layanan selama Ramadan"), HyDE (paragraf hipotetis berlabel "boleh salah detail"), Multi-query (3 varian → RRF). Kanan (indeks): chunk asli "Denda untuk satu buku paling banyak Rp30.000." → dengan konteks "Dari peraturan peminjaman 2024 (digantikan pengumuman 15 Nov 2026)…" (contextual retrieval) + metadata {tanggal, status}. Angka di pojok: "Anthropic 2024: −35% / −49% / −67% kegagalan top-20". Sitasi: "diadaptasi dari Gao dkk. (2022) dan Anthropic (2024)".

**G4 — RAG agentic sebagai loop.** Lingkaran empat simpul: Pikir (rencana sub-pertanyaan) → Cari (tool: indeks lokal / web / grep) → Baca & nilai (cukup? bertentangan?) → kembali ke Pikir, dengan panah keluar "Jawab + sitasi" saat cukup dan "Abstain" saat anggaran habis tanpa bukti. Contoh jejak Q19: (1) cari "denda keterlambatan" → aturan 2024 + pengumuman 2026; (2) cari "pelajar Desember" → Desember Membaca; (3) jawab Rp0. Label kecil: Self-RAG (2023), Search-R1 (2025), agentic search (2026). Sitasi: "diadaptasi dari Asai dkk. (2023), Jin dkk. (2025)".

**G5 — Dua tingkat evaluasi RAG.** Diagram segitiga/tiga simpul: Pertanyaan, Konteks terambil, Jawaban (+ Jawaban acuan di samping). Sisi Pertanyaan→Konteks: context precision (urutan) dan context recall (vs acuan); sisi Konteks→Jawaban: faithfulness; sisi Jawaban→Pertanyaan: answer relevancy. Di bawah, contoh lima chunk [1,0,1,0,0] → 0,833 dan [0,0,1,0,1] → 0,367 sebagai deretan kotak hijau/abu. Sitasi: "diadaptasi dari Es dkk. (2023) dan dokumentasi Ragas".

**G6 — Peta titik gagal.** Pipeline G1 versi ringkas dengan tujuh penanda bernomor FP1–FP7 pada tahapnya (FP1 di korpus, FP2 di retrieve/rerank, FP3 di susun prompt, FP4–FP7 di generasi) + tiga penanda tambahan berwarna lain (versi/kebaruan di indeks dan rerank, batas chunk di chunking, injeksi lewat dokumen di korpus). Tiap penanda memuat satu contoh dari korpus lab (Q45, Q24, Q07, Q35, sitasi hilang, Q40, Q19, Q17). Sitasi: "diadaptasi dari Barnett dkk. (2024)".

**Storyboard video `v-alur-rag` (90 detik; satu pertanyaan melewati pipeline).** Dibuat dari data `kandidat_rerank` dan `jawaban_contoh` untuk Q17.

| Adegan | Durasi | Visual | Narasi/teks di layar | Data |
|---|---|---|---|---|
| 1 | 0–10 dtk | Pengguna mengetik pertanyaan; model "beku" dengan label cutoff | "Model tidak tahu aturan denda yang berubah 1 Desember 2026." | teks Q17 |
| 2 | 10–22 dtk | Pertanyaan dipecah menjadi token BM25 dan sebuah vektor | "Pertanyaan diubah jadi kata kunci dan vektor." | 8 token unik Q17 |
| 3 | 22–38 dtk | 46 chunk naik turun menurut skor; dua kandidat teratas menyala | "Pencarian: pengumuman 2026 skor 13,0; peraturan 2024 skor 11,5." | skor BM25 |
| 4 | 38–52 dtk | Reranker menukar posisi dua chunk teratas | "Reranker menilai relevansi, bukan tanggal: aturan lama naik ke atas." | logit 6,06 vs 5,76 |
| 5 | 52–66 dtk | Prompt dirakit: instruksi + chunk bertanggal + pertanyaan | "Tanggal di prompt dan instruksi 'pakai yang terbaru' adalah pengaman." | template §2.6 |
| 6 | 66–80 dtk | Jawaban muncul kalimat demi kalimat, tiap kalimat tersambung ke sumber | "Rp500 per buku per hari [D09-00]." | jawaban rancangan "setia" |
| 7 | 80–90 dtk | Peta pipeline dengan stasiun terlemah berkedip | "Jawaban hanya sekuat tahap terlemah." | — |

## 9. Kesalahan umum, miskonsepsi & tips debugging

**Empat miskonsepsi wajib** (bahan kotak "Miskonsepsi" di halaman):
1. *"RAG menghilangkan halusinasi."* — Tidak. Bukti lab: model 0,5B dengan konteks benar tetap menjawab "Di ruang anak" (Q35) dan mengarang "tidak meminjamkan laptop" (Q48); jawaban bersitasi valid bisa salah (Q02). Literatur: ALCE, model terbaik tanpa dukungan sitasi lengkap ±50% kasus ELI5. RAG mengurangi *jenis tertentu* halusinasi (fakta yang tidak diketahui model) bila retrieval benar dan model patuh; detail di M30.
2. *"Cukup tambah vector database, masalah selesai."* — Vector database hanya satu stasiun dari sembilan (tabel §2.2). Chunking, metadata/tanggal, rerank, prompt, dan generasi masing-masing bisa gagal; 4 dari 5 jawaban salah di lab bukan masalah pencarian. Untuk korpus kecil, pencarian eksak di memori atau BM25 sudah cukup.
3. *"Konteks panjang membuat RAG usang."* — Biaya per pertanyaan pada korpus 800K token: RAG ±US$0,008 vs konteks panjang ber-cache ±US$0,083 (Sonnet 5.6) atau ±US$0,165 (GPT-6.2 Sol, tarif Long); korpus > 1M tidak muat; mutu menurun pada konteks sangat panjang (Leng dkk. 2024). Tetapi untuk korpus ≲ 40.000 token dan pertanyaan beruntun, masukkan semuanya bisa lebih murah dan lebih sederhana.
4. *"Skor kemiripan tinggi berarti dokumennya menjawab pertanyaan."* — Cosine granite 0,85–0,94 untuk chunk tak relevan; logit reranker 3,18 untuk pertanyaan tak terjawab "parkir motor"; kalimat halusinasi bercosine 0,93. Kemiripan = topik sama, bukan jawaban ada.

**Kesalahan umum lain.**
- *Mengevaluasi hanya jawaban akhir.* Tanpa label chunk relevan, tidak bisa membedakan gagal retrieval vs gagal generasi. Simpan `bukti` sebagai span persis supaya label chunk bisa dihitung ulang untuk chunking apa pun (cara korpus lab).
- *Metrik "ada satu yang relevan" menyembunyikan pertanyaan multi-bukti.* Q07: hit@1 naik sesudah rerank (D02-02 di atas), tetapi chunk kedua yang dibutuhkan (D02-00) keluar dari top-3 → jawaban salah. Pakai recall span/klaim, bukan hanya hit.
- *Tidak menyertakan pertanyaan tak terjawab di set uji.* Sistem yang selalu menjawab terlihat bagus pada metrik retrieval.
- *Mengabaikan tanggal dan versi dokumen.* Reranker menaikkan aturan lama (Q17). Simpan tanggal dan status "digantikan" sebagai metadata; filter sebelum ranking.
- *Membandingkan skor lintas model/retriever.* Skor BM25, cosine, dan logit berbeda skala; gabungkan dengan RRF atau normalisasi eksplisit.
- *Overlap besar tanpa menghitung biaya indeks.* 800/400 menggandakan token indeks.
- *Splitter berbasis titik pada teks Indonesia.* "08.00", "Rp25.000", "No. 12" terpotong; uji splitter pada dokumen nyata sebelum indeks.
- *Metadata ikut memakan jatah `chunk_size`* (peringatan llama-index) sehingga chunk efektif lebih kecil dari yang dikira.
- *Memuat embedder bf16 di CPU* (granite r2 bawaan bf16): lambat; set `dtype` float32 untuk CPU.
- *Menganggap `cited_text`/sitasi API = verifikasi.* Penunjuknya valid, klaimnya tetap harus dicek.
- *Menyatukan citations Anthropic dengan structured outputs* → error 400; pilih salah satu atau pasca-proses.

**Tips debugging (urutan kerja).**
1. Ambil 10 pertanyaan gagal; untuk tiap pertanyaan cetak 20 kandidat dengan skor BM25, dense, RRF, rerank, dan label relevan (format `kandidat_rerank`).
2. Bila chunk emas tidak ada di 20 kandidat → masalah chunking/indeks/query (cek batas chunk, istilah, query rewriting).
3. Bila ada di kandidat tetapi tidak di top-k → masalah rerank/k (naikkan k, cek tanggal, coba tanpa rerank).
4. Bila ada di prompt tetapi jawaban salah → berikan konteks emas saja; bila tetap salah → masalah generasi (model, instruksi, urutan).
5. Bila jawaban benar tetapi sitasi hilang/salah → validasi format, pakai fitur sitasi API.
6. Catat setiap perubahan dengan metrik set uji yang sama (sebelum–sesudah), jangan pakai satu-dua contoh.

## 10. Bank soal kuis

1. Korpus satu dokumen 10.000 token dipotong dengan c = 256, o = 64. Berapa jumlah chunk?
   A) 39 · B) 40 · C) 52 · D) 53 — **jawaban: 2**. \(N=1+\lceil(10.000-256)/192\rceil=1+\lceil50{,}75\rceil=52\).
2. Untuk soal 1, berapa total token yang di-embed?
   A) 10.000 · B) 13.264 · C) 13.312 · D) 12.800 — **jawaban: 1**. \(T=D+(N-1)o=10.000+51\cdot64=13.264\).
3. Default OpenAI file search (800/400) pada korpus 1 juta token menghasilkan indeks sekitar …
   A) 1,0× korpus · B) 1,33× · C) 2,0× · D) 0,5× — **jawaban: 2**. Rasio ≈ c/(c−o) = 800/400 = 2; persisnya 1.999.200 token.
4. Lima chunk terambil dengan relevansi [0,1,0,1,0]. Berapa context precision (definisi Ragas)?
   A) 0,40 · B) 0,50 · C) 0,60 · D) 0,75 — **jawaban: 1**. Precision@2 = 1/2, Precision@4 = 2/4; rata-rata atas dua item relevan = (0,5 + 0,5)/2 = 0,5.
5. Jawaban acuan punya 4 klaim; konteks terambil mendukung 3 di antaranya. Context recall = …
   A) 0,25 · B) 0,50 · C) 0,75 · D) 1,0 — **jawaban: 2**. 3/4.
6. Jawaban model punya 5 klaim, 4 didukung konteks, tetapi salah satu klaim yang didukung berasal dari dokumen usang. Faithfulness (Ragas) = …
   A) 0,6 · B) 0,8 · C) 1,0 · D) tidak terdefinisi — **jawaban: 1**. 4/5 = 0,8; faithfulness mengukur kesetiaan pada konteks, bukan kebenaran per hari ini.
7. Sonnet 5.6: input US$2, baca cache US$0,10 per 1M token. RAG mengirim 5 chunk × 400 token. Di atas ukuran korpus berapa konteks panjang ber-cache selalu lebih mahal per pertanyaan (abaikan instruksi)?
   A) 2.000 · B) 20.000 · C) 40.000 · D) 400.000 — **jawaban: 2**. \(D^*=kc\,p_{in}/p_r=2.000\cdot20=40.000\).
8. Mengapa GPT-6.2 Sol jauh lebih mahal untuk memasukkan korpus 800.000 token daripada hitungan memakai tarif US$2/1M?
   A) Cache tidak didukung · B) Input > 272.000 token memakai tarif Long (input dan output lebih mahal untuk seluruh request) · C) Output dibatasi 128K · D) Embedding wajib — **jawaban: 1**. Halaman harga: di atas 272.000 token input, tarif Long berlaku untuk semua token request itu.
9. Pada lab, pertanyaan tak terjawab "Apakah ada parkir sepeda motor?" mendapat logit reranker 3,18. Kesimpulan yang tepat?
   A) Dokumen menjawab pertanyaan · B) Reranker mengukur kedekatan topik; perlu ambang/abstain dan cek dukungan · C) Reranker rusak · D) Harus ganti BM25 — **jawaban: 1**. Chunk parkir mobil/sepeda relevan topiknya tetapi tidak memuat jawaban.
10. Menurut posting contextual retrieval Anthropic (2024), kombinasi contextual embeddings + contextual BM25 + reranking menurunkan kegagalan top-20 dari 5,7% menjadi …
    A) 3,7% · B) 2,9% · C) 1,9% · D) 0,5% — **jawaban: 2**. −67%; 3,7% dan 2,9% adalah dua tahap sebelumnya.
11. RAG-Sequence dengan \(p(z_1|x)=0{,}7\), \(p(z_2|x)=0{,}3\), \(p(y|x,z_1)=0{,}72\), \(p(y|x,z_2)=0{,}10\) memberi \(p(y|x)\) = …
    A) 0,41 · B) 0,49 · C) 0,534 · D) 0,82 — **jawaban: 2**. 0,7·0,72 + 0,3·0,10 = 0,534.
12. Q35 gagal walau chunk renovasi ada di prompt. Dalam tujuh titik gagal Barnett dkk., ini paling cocok …
    A) Missing Content · B) Missed the Top Ranked Documents · C) Not Extracted · D) Wrong Format — **jawaban: 2**. Jawaban ada di konteks tetapi model tidak mengekstraknya.
13. Pertanyaan datang acak 12 kali per jam; cache bertahan 5 menit. Kira-kira berapa peluang pertanyaan berikutnya masih mengenai cache (model Poisson)?
    A) 0,15 · B) 0,37 · C) 0,63 · D) 0,99 — **jawaban: 2**. \(1-e^{-12\cdot5/60}=1-e^{-1}\approx0{,}632\).
14. Apa fungsi HyDE menurut paper aslinya?
    A) Melatih ulang embedder dengan label · B) LLM menulis dokumen hipotetis lalu vektornya dipakai mencari dokumen nyata; detail palsu tersaring oleh "dense bottleneck" encoder · C) Mengganti reranker · D) Memadatkan konteks — **jawaban: 1**. Gao dkk. (2022), retrieval zero-shot tanpa label relevansi.

## 11. Latihan & rancangan kode pendamping

**Latihan.**
1. *Chunking sendiri (kertas + lab).* Hitung N dan T untuk D = 2.988 token (korpus lab), c = 200, o = 50 (jawab: 20 chunk, 3.938 token), lalu cari di `lab-chunking` konfigurasi dengan temuan@3 ≥ 0,9 dan kata prompt paling sedikit. Tulis satu paragraf kompromi yang kamu pilih.
2. *Audit rerank.* Dengan `kandidat_rerank`, cari semua pertanyaan yang peringkat chunk relevannya turun sesudah rerank (jawab: Q19, Q24, Q28; Q17 tetap peringkat 2). Usulkan satu perbaikan berbasis metadata untuk Q17 dan uji dengan mengubah urutan secara manual.
3. *Kalkulator di atas kertas.* Untuk Haiku 5.5 dan korpus 90.000 vs 110.000 token, hitung biaya pertanyaan pertama konteks panjang (s 500, q 50, a 300). Jelaskan lonjakannya (ambang 100.000 token: tarif input 0,10 → 0,50 dan tulis cache 0,125 → 0,625).

**Rancangan berkas.**

`project/llm_mini/rag.py` (pemilik M29; `[dijalankan]` pada korpus Arunika dengan generator tiruan; hanya `torch`/`numpy`/`regex` + `retrieval.py` M28):
```python
from llm_mini.retrieval import BM25, cosine_search, rrf      # antarmuka milik M28 (nama mengikuti stub orchestrator)

def doc_plain(teks: str) -> str: ...
def chunk_tetap(teks: str, c: int, o: int) -> list[str]: ...
def chunk_struktur(teks: str, c: int, judul: bool = False) -> list[str]: ...
def jumlah_chunk(D: int, c: int, o: int) -> int: ...          # 1 + ceil((D-c)/(c-o))
def token_indeks(D: int, c: int, o: int) -> int: ...          # D + (N-1)*o
class IndeksRAG:
    def __init__(self, dokumen: list[dict], c=64, o=0, mode='struktur', judul=True): ...
    def cari(self, query: str, k: int = 3, mode: str = 'bm25') -> list[tuple[str, float]]: ...   # (chunk_id, skor)
def susun_prompt(pertanyaan: str, chunks: list[dict], tanggal: bool = True) -> str: ...   # template §2.6
def generator_tiruan(pertanyaan: str, chunks: list[dict]) -> str:
    """Bukan LLM: memilih kalimat chunk dengan overlap token terbesar dan menambahkan sitasi [ID];
    bila overlap < ambang → 'Tidak ada di dokumen.' Deterministik, untuk smoke test pipeline."""
def cek_dukungan(jawaban: str, chunks: dict[str, str], theta: float = 0.6) -> list[dict]: ...  # §7.4
def jalankan(pertanyaan: str, indeks: IndeksRAG, k: int = 3) -> dict: ...   # {konteks, prompt, jawaban, cek}
```
Keluaran yang diharapkan pada uji: `jumlah_chunk(1_000_000, 800, 400) == 2499`; `token_indeks(...) == 1_999_200`; `chunk_struktur` + judul pada korpus Arunika → 46 chunk; `cek_dukungan` memberi label persis vektor uji §7.4 (θ = 0,6), ditambah aturan abstain (kalimat /tidak (ada|disebut) di dokumen/ → `abstain`; vektor uji §7.4 dihitung tanpa aturan ini dan tidak memuat kalimat abstain). Tes: `project/tests/test_rag.py` (≤ 5 detik).

`modules/m29-rag/code/evaluasi_rag.py` (`[dijalankan]`): memuat sidecar, menghitung hit@k, recall span, MRR, context precision berbasis label, untuk BM25 / dense / RRF / rerank, plus tabel ambang abstain. Keluaran yang diharapkan: tabel §2.5 dan baris ambang §7.3 persis.

`modules/m29-rag/code/rerank_cpu.py` (`[dijalankan]`, ±3 menit CPU termasuk unduh 470 MB): membangun chunk acuan, embedding granite r2 (float32), RRF, 20 kandidat, logit mmarco; menulis bagian `kandidat_rerank` aset `rag-praterhitung`. Resep yang terbukti: `torch.set_num_threads(4)`, `HF_HOME` proyek, `CrossEncoder(..., max_length=512).predict(pairs, batch_size=32, activation_fn=torch.nn.Identity())`. Bila model embedding M28 berbeda, ganti nama model di satu konstanta lalu jalankan ulang.

`modules/m29-rag/code/rag_framework.py` (`[introspeksi]` + `[smoke]`): llama-index-core 0.14.26 dengan `MockEmbedding`/`MockLLM` (tanpa jaringan): `SentenceSplitter`, `VectorStoreIndex`, `as_retriever`, `as_query_engine`, mencetak signature dan default (`Settings.chunk_size` 1024/200), memperlihatkan jebakan "08.00". Komentar menunjukkan baris yang diganti untuk embedding/LLM sungguhan.

Opsional (builder boleh menambah): `modules/m29-rag/code/generasi_cpu.py` yang mereproduksi `jawaban_model` dengan `Qwen/Qwen2.5-0.5B` (bf16, greedy, prompt few-shot dua contoh persis di sidecar `generator`), ±40 detik per jawaban di CPU; jalankan maksimal 5 pertanyaan per proses agar di bawah 3 menit (proses fp32 0,5B gagal alokasi memori di mesin ini).

## 12. Video YouTube terverifikasi

Semua diverifikasi dengan `node tools/yt-verify.mjs` pada 24 Des 2026 (oEmbed 200, playability OK, embeddable). Transkrip tidak tersedia lewat alat ("caption fetch returned empty"), jadi bukti diambil dari judul, deskripsi, dan chapter.

| ID | Judul persis | Kanal | Durasi | Tanggal | Bahasa | Bagian | Alasan cocok | Bukti |
|---|---|---|---|---|---|---|---|---|
| T-D1OfcDW1M | What is Retrieval-Augmented Generation (RAG)? | IBM Technology | 6:35 | 2023-08-23 | Inggris | `s-kenapa-rag` | pengantar pendek: kenapa LLM butuh sumber terkini dan sitasi | deskripsi: "IBM Senior Research Scientist Marina Danilevsky explains the LLM/RAG framework … the model gets the most up-to-date and trustworthy facts, and you can see where the model got its info" |
| rhZgXNdhWDY | Retrieval Augmented Generation (RAG) Explained: Embedding, Sentence BERT, Vector Database (HNSW) | Umar Jamil | 49:24 | 2023-11-26 | Inggris | `s-pipeline-rag` (jembatan ke M28) | pipeline lengkap dari LM, embedding kalimat, sampai vector DB | chapter "10:15 - RAG pipeline (introduction)", "28:10 - RAG pipeline (review)", "31:38 - Vector Database", "45:23 - Hierarchical Navigable Small Worlds" |
| mE7IDf2SmJg | Stanford CS25: V3 I Retrieval Augmented Language Models | Stanford Online | 1:19:26 | 2024-01-25 | Inggris | `s-kenapa-rag`, `s-rag-lanjutan` | kuliah Douwe Kiela (rekan penulis paper RAG 2020) tentang survei literatur retrieval-augmented LM | deskripsi: "December 5, 2023 Douwe Kiela, Contextual AI … I will introduce the topic, survey recent literature on retrieval augmented language models" |
| sVcwVQRHIc8 | Learn RAG From Scratch – Python AI Tutorial from a LangChain Engineer | freeCodeCamp.org | 2:33:11 | 2024-04-17 | Inggris | `s-query`, `s-rag-lanjutan` | satu bab per teknik query: multi-query, RAG-Fusion, dekomposisi, step-back, HyDE, routing, CRAG | chapter deskripsi: "(0:22:14) Query Translation (Multi-Query)", "(0:28:20) … (RAG Fusion)", "(0:47:24) Query Translation (HyDE)", "(1:26:32) CRAG", "(1:44:09) Adaptive RAG"; kursus oleh Lance Martin |
| qN_2fnOPY-M | Local Retrieval Augmented Generation (RAG) from Scratch (step by step tutorial) | Daniel Bourke | 5:40:59 | 2024-03-15 | Inggris | `s-chunking`, `s-pipeline-rag` | membangun RAG lokal tanpa framework, termasuk chunking dan embedding di CPU vs GPU | chapter "1:17:09 - Part 4: Preprocessing our text into chunks (text splitting)", "1:56:38 - Part 5: Embedding creation", "2:25:14 - Part 6: Retrieval (semantic search)" |

Kandidat yang lolos verifikasi tetapi tidak dipilih: `00Q0G84kq3M` "RAG vs. Fine Tuning" (IBM Technology, 8:57, 2024-09-09; topik keputusan RAG vs fine-tuning milik M46) dan `u5Vcrwpzoz8` (AI Jason, 24:01, 2024-04-30; chapter chunk size, rerank, hybrid search, agentic RAG, tetapi bersponsor dan kurang mendalam). Belum ada video terverifikasi tentang contextual retrieval, evaluasi RAG, atau RAG vs konteks panjang 2026; video `v-alur-rag` buatan kursus mengisi celah itu.

## 13. Referensi

**Paper (urut tema)**
- Lewis, P., Perez, E., Piktus, A., Petroni, F., Karpukhin, V., Goyal, N., Küttler, H., Lewis, M., Yih, W., Rocktäschel, T., Riedel, S., Kiela, D. (2020). *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks.* NeurIPS 2020. https://arxiv.org/abs/2005.11401 [dicek] (abstrak + HTML v4: BART-large 400M, Wikipedia Des 2018, potongan 100 kata, 21M dokumen, FAISS, 5 atau 10 dokumen)
- Gao, L., Ma, X., Lin, J., Callan, J. (2022). *Precise Zero-Shot Dense Retrieval without Relevance Labels* (HyDE). ACL 2023. https://arxiv.org/abs/2212.10496 [dicek]
- Barnett, S., Kurniawan, S., Thudumu, S., Brannelly, Z., Abdelrazek, M. (2024). *Seven Failure Points When Engineering a Retrieval Augmented Generation System.* CAIN 2024. https://arxiv.org/abs/2401.05856 [dicek] (HTML: nama FP1–FP7)
- Es, S., James, J., Espinosa-Anke, L., Schockaert, S. (2023). *Ragas: Automated Evaluation of Retrieval Augmented Generation.* EACL 2024 (demo). https://arxiv.org/abs/2309.15217 [dicek]
- Edge, D., Trinh, H., Cheng, N., Bradley, J., Chao, A., Mody, A., Truitt, S., Metropolitansky, D., Ness, R. O., Larson, J. (2024). *From Local to Global: A Graph RAG Approach to Query-Focused Summarization.* https://arxiv.org/abs/2404.16130 [dicek] (v2, 19 Feb 2025)
- Gao, T., Yen, H., Yu, J., Chen, D. (2023). *Enabling Large Language Models to Generate Text with Citations* (ALCE). EMNLP 2023. https://arxiv.org/abs/2305.14627 [dicek]
- Asai, A., Wu, Z., Wang, Y., Sil, A., Hajishirzi, H. (2023). *Self-RAG: Learning to Retrieve, Generate, and Critique through Self-Reflection.* https://arxiv.org/abs/2310.11511 [dicek]
- Jin, B., Zeng, H., Yue, Z., Yoon, J., Arik, S., Wang, D., Zamani, H., Han, J. (2025). *Search-R1: Training LLMs to Reason and Leverage Search Engines with Reinforcement Learning.* https://arxiv.org/abs/2503.09516 [dicek]
- Rackauckas, Z. (2024). *RAG-Fusion: a New Take on Retrieval-Augmented Generation.* IJNLC 13(1). https://arxiv.org/abs/2402.03367 [dicek]
- Qu, R., Tu, R., Bao, F. (2024). *Is Semantic Chunking Worth the Computational Cost?* https://arxiv.org/abs/2410.13070 [dicek]
- Günther, M., Mohr, I., Williams, D. J., Wang, B., Xiao, H. (2024). *Late Chunking: Contextual Chunk Embeddings Using Long-Context Embedding Models.* https://arxiv.org/abs/2409.04701 [dicek]
- Li, Z., Li, C., Zhang, M., Mei, Q., Bendersky, M. (2024). *Retrieval Augmented Generation or Long-Context LLMs? A Comprehensive Study and Hybrid Approach.* EMNLP 2024 industry. https://arxiv.org/abs/2407.16833 [dicek]
- Leng, Q., Portes, J., Havens, S., Zaharia, M., Carbin, M. (2024). *Long Context RAG Performance of Large Language Models.* NeurIPS 2024 workshop AFM. https://arxiv.org/abs/2411.03538 [dicek]
- Jin, B., Yoon, J., Han, J., Arik, S. O. (2024). *Long-Context LLMs Meet RAG: Overcoming Challenges for Long Inputs in RAG.* https://arxiv.org/abs/2410.05983 [dicek]
- Li, K., Zhang, L., Jiang, Y., Xie, P., Huang, F., Wang, S., Cheng, M. (2025). *LaRA: Benchmarking Retrieval-Augmented Generation and Long-Context LLMs — No Silver Bullet for LC or RAG Routing.* https://arxiv.org/abs/2502.09977 [dicek]
- Sen, S., Kasturi, A., Lumer, E., Gulati, A., dkk. (2026). *Is Grep All You Need? How Agent Harnesses Reshape Agentic Search.* https://arxiv.org/abs/2605.15184 [dicek]
- Li, Z., Zhang, H., Wei, C., Lu, P., dkk. (2026). *Beyond Semantic Similarity: Rethinking Retrieval for Agentic Search via Direct Corpus Interaction.* https://arxiv.org/abs/2605.05242 [dicek]

**Tulisan teknis dan dokumentasi vendor (dibuka 24 Des 2026)**
- Anthropic (19 Sep 2024). *Contextual retrieval.* https://www.anthropic.com/news/contextual-retrieval (dialihkan ke /research/contextual-retrieval) [dicek]
- Anthropic. Citations: https://platform.claude.com/docs/en/build-with-claude/citations [dicek]; Search results: https://platform.claude.com/docs/en/build-with-claude/search-results [dicek]; Prompt caching: https://platform.claude.com/docs/en/build-with-claude/prompt-caching [dicek]; Pricing: https://platform.claude.com/docs/en/about-claude/pricing [dicek]; Release notes: https://platform.claude.com/docs/en/release-notes/overview [dicek]
- OpenAI. File search: https://developers.openai.com/api/docs/guides/tools-file-search [dicek]; Retrieval: https://developers.openai.com/api/docs/guides/retrieval [dicek]; Prompt caching: https://developers.openai.com/api/docs/guides/prompt-caching [dicek]; Pricing: https://developers.openai.com/api/docs/pricing [dicek]
- Google. File Search: https://ai.google.dev/gemini-api/docs/file-search [dicek]; Grounding with Google Search: https://ai.google.dev/gemini-api/docs/google-search [dicek]; Pricing: https://ai.google.dev/gemini-api/docs/pricing [dicek]; blog peluncuran File Search (6 Nov 2025): https://blog.google/technology/developers/file-search-gemini-api/ [dicek]; File Search multimodal (5 Mei 2026): https://blog.google/innovation-and-ai/technology/developers-tools/expanded-gemini-api-file-search-multimodal-rag/ [dicek]
- Ragas metrics: https://docs.ragas.io/en/stable/concepts/metrics/available_metrics/context_precision/ (juga `context_recall/`, `faithfulness/`, `answer_relevance/`) [dicek]

**Model dan paket**
- https://huggingface.co/ibm-granite/granite-embedding-97m-multilingual-r2 [dicek]; https://huggingface.co/cross-encoder/mmarco-mMiniLMv2-L12-H384-v1 [dicek]; https://huggingface.co/BAAI/bge-reranker-v2-m3 [dicek API]; https://huggingface.co/Horizon-Labs/multilingual-reranker-small [dicek API]; https://huggingface.co/Qwen/Qwen2.5-0.5B (lisensi dan snapshot via R25)
- PyPI JSON: ragas, llama-index-core, langchain-text-splitters, haystack-ai, bm25s, faiss-cpu, deepeval, graphrag, anthropic, openai, google-genai (https://pypi.org/pypi/<paket>/json) [dicek]
- Repo: https://github.com/langchain-ai/rag-from-scratch (disebut di deskripsi video); https://github.com/princeton-nlp/ALCE (disebut di abstrak ALCE)

**Cara membaca paper terpenting**
- *Lewis dkk. 2020:* baca §2 (dua rumus RAG-Sequence/RAG-Token, persis yang dipakai §2.1) dan bagian setup (retriever DPR, indeks FAISS 21M dokumen). Lewati detail decoding "thorough/fast". Pertanyaan saat membaca: apa yang dilatih (generator + encoder query) dan apa yang dibekukan (encoder dokumen)? Lalu bandingkan dengan praktik 2026 (LLM beku, chunk di prompt).
- *Barnett dkk. 2024:* paper pendek berbentuk laporan pengalaman; bagian terpenting adalah daftar FP1–FP7 dan pelajaran "validation … only feasible during operation". Cocok dibaca utuh; jangan mencari angka kuantitatif, memang hampir tidak ada.
- *Anthropic contextual retrieval 2024:* baca bagian metodologi dulu (metrik 1 − recall@20, rata-rata domain, embedding terbaik) sebelum angka −35/−49/−67%, lalu bagian biaya dengan asumsi chunk 800/dokumen 8k. Ini tulisan vendor yang menjual fitur caching; angkanya bersumber resmi tetapi belum direplikasi independen di catatan ini.
- *Ragas (paper + docs):* paper menjelaskan motivasi reference-free; definisi metrik yang dipakai halaman diambil dari docs versi stable (definisi berubah antar versi, mis. context precision kini berbasis jawaban acuan atau tanpa acuan). Selalu sebut versi.
- *Edge dkk. (GraphRAG):* fokus pada jenis pertanyaan "global sensemaking" dan protokol evaluasi (LLM-juri head-to-head, 125 pertanyaan per perbandingan). Klaim keunggulannya tidak berlaku otomatis untuk pertanyaan fakta tunggal.

## 14. Glosarium modul

**RAG**: Retrieval-Augmented Generation; pola yang mencari potongan teks dari sumber luar saat pertanyaan datang lalu memberikannya ke model sebagai konteks untuk menjawab (istilah dari Lewis dkk., 2020).
**Chunking**: memecah dokumen menjadi potongan (chunk) yang di-indeks dan diambil secara terpisah; ditentukan ukuran c, tumpang-tindih o, dan aturan batas (tetap, struktur, semantik).
**Tumpang-tindih chunk**: jumlah token/kata yang dipakai bersama oleh dua chunk berurutan (overlap); mengurangi bukti yang terbelah, dengan biaya indeks \(T=D+(N-1)o\).
**Query rewriting**: menulis ulang pertanyaan pengguna (biasanya oleh LLM) menjadi bentuk yang lebih cocok untuk pencarian atau mandiri dari riwayat percakapan.
**HyDE**: Hypothetical Document Embeddings; LLM menulis dokumen hipotetis yang menjawab query, lalu embedding dokumen itu dipakai untuk mencari dokumen nyata (Gao dkk., 2022).
**Contextual retrieval**: menambahkan konteks singkat buatan LLM (50–100 token) di depan setiap chunk sebelum embedding dan indeks BM25, agar chunk yang ambigu bisa ditemukan (Anthropic, 2024).
**Grounding**: mengikat jawaban model pada sumber yang diberikan (dokumen, hasil pencarian) sehingga setiap klaim bisa dirunut; juga nama fitur vendor seperti "Grounding with Google Search".
**Sitasi**: penunjuk dari kalimat jawaban ke sumber pendukungnya (ID chunk, rentang karakter, halaman, URL); sitasi valid belum tentu berarti klaimnya didukung.
**Faithfulness**: proporsi klaim pada jawaban yang didukung oleh konteks terambil; mengukur kesetiaan pada konteks, bukan kebenaran dunia.
**Context precision**: metrik retrieval yang menilai apakah chunk relevan berada di peringkat atas; rata-rata Precision@k pada posisi chunk relevan (definisi Ragas).
**Context recall**: proporsi klaim (atau konteks) pada jawaban acuan yang tercakup oleh konteks terambil.
**RAG agentic**: RAG di mana model sendiri memutuskan kapan mencari, query apa yang dipakai, dan kapan berhenti, biasanya lewat loop pemanggilan tool pencarian.
**GraphRAG**: pendekatan Microsoft Research yang membangun graf entitas dari korpus, meringkas komunitas graf, lalu menjawab pertanyaan global dengan map-reduce atas ringkasan komunitas (Edge dkk., 2024).

Istilah tambahan (tidak dimiliki modul lain):
**Chunk**: satu potongan dokumen hasil chunking, satuan yang di-indeks dan dikembalikan retrieval.
**Pertanyaan tak terjawab**: pertanyaan uji yang jawabannya tidak ada di korpus; dipakai mengukur apakah sistem menolak menjawab (konsep abstain milik M30).
**Span bukti**: potongan teks persis dari dokumen yang memuat jawaban; dipakai untuk menghitung label relevansi chunk secara otomatis.
**Konflik versi**: keadaan ketika dua dokumen di korpus memberi fakta berbeda karena salah satu sudah digantikan; ditangani lewat metadata tanggal/status.
**Answer relevancy**: metrik Ragas yang menilai seberapa relevan jawaban terhadap pertanyaan lewat kemiripan embedding antara pertanyaan asli dan pertanyaan yang dibangkitkan dari jawaban.
**Late chunking**: meng-embed seluruh dokumen dulu dengan model konteks panjang, lalu memotong representasi token menjadi chunk sebelum pooling (Günther dkk., 2024).
**RAG terkelola**: layanan vendor yang menangani chunking, embedding, indeks, dan sitasi (OpenAI file search, Gemini File Search).

## 15. Catatan ketidakpastian & koreksi

**Koreksi dan catatan terhadap spesifikasi M29**
1. *Korpus.* Spesifikasi menyebut `korpus-mini-id` (dari M28) untuk lab dan kumpulan uji. Saat riset ini berjalan (paralel dengan R28), korpus itu belum ada. Selain itu `korpus-mini-id` dirancang sebagai ±300 *paragraf pendek* untuk retrieval, sedangkan `lab-chunking` butuh dokumen panjang berstruktur. Riset ini menyediakan korpus RAG sendiri (`korpus_arunika`, fiktif, 10 dokumen ber-heading, 50 pertanyaan) di sidecar, untuk dikemas sebagai bagian aset `rag-praterhitung` (milik M29). **Keputusan untuk orchestrator:** (a) pakai `korpus_arunika` untuk semua lab M29 (rekomendasi; semua angka dan vektor uji di catatan ini berlaku untuknya), atau (b) gabungkan ke `korpus-mini-id` sebagai subset "dokumen panjang". Pertanyaan uji ≥ 40 atas `korpus-mini-id` milik R28 **tidak** dibuat di sini.
2. *Model embedding untuk skor dense.* Dipakai `ibm-granite/granite-embedding-97m-multilingual-r2` (sudah ada di cache, Apache-2.0, Indonesia enhanced). Bila R28 memilih model lain untuk aset M28, builder M29 menjalankan ulang `rerank_cpu.py` dengan model M28; metrik §2.5 akan bergeser sedikit.
3. *"Jawaban contoh per pertanyaan"* (aset `rag-praterhitung`): jawaban model nyata hanya tersedia untuk 10 pertanyaan (inferensi CPU bf16 ±40 dtk/jawaban; proses fp32 gagal alokasi memori). Untuk 40 pertanyaan lain, halaman menampilkan jawaban acuan berlabel "ditulis manusia". Builder boleh menambah jawaban model dengan resep §11 (≤ 5 pertanyaan per proses).
4. *Kartu fungsi:* `meta.fns` kosong sudah tepat; kartu `CrossEncoder`/`SentenceTransformer` milik M28, `bm25s.BM25` milik M28. Di M29 hanya kartu `kind: 'api'` (§4.6).

**Koreksi terhadap pramuka**
- S1 §6 menulis "OpenAI punya panduan citation formatting"; per 24 Des 2026, sitasi OpenAI untuk RAG terwujud sebagai anotasi `file_citation` pada `file_search` (dan `url_citation` untuk web search). Gemini juga punya anotasi `file_citation` di File Search, bukan hanya Grounding with Google Search.
- S1 §6: harga Grounding with Google Search "5.000 request gratis per bulan lalu $14 per 1.000" dikonfirmasi, dengan tambahan "subject to a daily cap of 1,500 requests per day" dan berlaku bersama untuk Gemini 3 ke atas.
- S3 §6: versi Ragas 0.4.4 (2026-11-14) dan llama-index 0.14.26 dikonfirmasi PyPI. Klaim "repo Ragas pindah ke vibrantlabsai/ragas" tidak dicek ulang.

**Belum terverifikasi / batasan**
- Angka harga Claude 3 Haiku 2024 yang dipakai Anthropic untuk klaim "$1.02 per million document tokens" tidak tercantum lagi di halaman harga; riset ini hanya merekonstruksi biaya dengan harga Haiku 5.5 hari ini (±US$0,39), dan itu hitungan sendiri.
- Kecepatan prefill/latensi per model tidak dipublikasikan di halaman yang dibuka; kalkulator memakai slider ilustratif.
- Default ukuran chunk Gemini File Search tidak disebut di dokumentasi.
- Hasil korpus lab berasal dari korpus kecil (1.701 kata) dan satu set pertanyaan buatan sendiri; jangan digeneralisasi sebagai benchmark. Label emas untuk jawaban ditulis satu orang (agent riset), tanpa anotator kedua.
- `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1`: kode bahasa kartu memakai `in` (ISO lama Indonesia); daftar 14 bahasa mMARCO tidak dibuka dari paper mMARCO di riset ini.
- Win-rate angka GraphRAG (persentase) sengaja tidak dikutip karena tidak dibaca lengkap dari tabel/gambar paper.
- Pernyataan bahwa praktik produksi 2023–2026 memakai "LLM beku + chunk di prompt" adalah sintesis/aturan praktis, bukan kutipan.
- `TXT.bm25` di library fondasi belum ada (assets/js/lib/txt.js belum dibuat saat riset); varian BM25 final (dengan atau tanpa \(k_1+1\)) mengikuti keputusan R28/Fase 0B. Vektor uji §7 memberi keduanya.

**Konflik sumber**
- Nilai cosine absolut di dokumentasi vendor sering dijelaskan sebagai "semakin tinggi semakin mirip"; di korpus lab, cosine granite untuk chunk tak relevan 0,85–0,94. Tidak bertentangan, tetapi pembaca harus diberi tahu bahwa hanya urutan yang bermakna.

**Koreksi dan keputusan dari build dan review M29 (26 Des 2026)**
- "Reranker tidak tahu/tidak membaca tanggal" (Aha 3) terlalu kuat. Dengan `chunks_korpus(…, judul=True)`, teks yang dinilai mmarco memuat tanggal di judul dokumen ("berlaku sejak 1 Juli 2024", "diterbitkan 15 November 2026"). Rumusan yang benar: ia tidak **menimbang** tanggal. Halaman M29 sudah dibetulkan 27 Des 2026.
- Prompt generator berisi **dua** contoh kerja (kantin tutup; kolam renang → abstain), jadi few-shot, bukan one-shot. Empat penyebutan "one-shot" di catatan ini sudah dikoreksi di tempat (dicek orchestrator pada `jawaban_contoh.generator.prompt_template`: 3 × "Pertanyaan:"). Reviewer juga mengoreksi halaman: granite-97m 2,4–3,6× lebih cepat di CPU (riset 3,6×, builder M28 2,4–3,3×), bukan 3,6× saja.
- §2.5/§3A: rentang logit reranker −10,61…10,63 (sidecar dan run ulang; mis. Q17 D04-00 = −10,39), bukan −6,4…10,6. §2.6/§7.4: kalimat rancangan berjumlah 18, bukan 19 (10 jawaban rancangan: 3+2+2+2+1+2+1+2+1+2); statistik heuristik vs emas (8/10 lolos, 3/5 tertangkap, 2 usang, 1 abstain) tetap benar.
- Skor dense di sidecar dihitung `ukur_rag.py` dengan bobot bawaan bf16, bertentangan dengan resep §4.3 (float32). Run ulang float32: selisih cosine maksimum 0,0081; semua metrik identik (hit@1 0,841 → 0,886, MRR 0,917 → 0,939); 3 chunk teratas sesudah rerank sama untuk 50/50 pertanyaan; kandidat ke-20 berbeda pada 16/50.
- Cosine chunk tak relevan: riset menulis "sering 0,85–0,94". Terukur (float32): semua pasangan 0,68–0,96; maksimum cosine tak relevan per pertanyaan bermedian 0,875, tertinggi 0,954.
- Temuan baru: jumlah kandidat n tidak monoton. hit@1 sesudah rerank 0,909 pada n = 5 lawan 0,886 pada n = 20 untuk ketiga sumber; n = 3 dari BM25/dense memberi 0,864. Selisihnya satu pertanyaan dari 44, jadi ditulis sebagai hyperparameter yang harus diukur. Q07: mematikan reranker tidak memasukkan kedua chunk emas ke 3 teratas (D02-02 di peringkat RRF 4); baru pada k = 4 span 2/2.
- Pemeriksa dukungan di skrip riset punya keanehan urutan (kandidat ber-recall lebih tinggi bisa menggantikan kandidat "didukung"). Builder memakai aturan spesifikasi (label terbaik dulu, lalu recall); label identik pada 31 kalimat. Aturan abstain diperluas dengan "dokumen tidak menyebut", sehingga 2 kalimat sengaja berbeda dari vektor uji riset.
- Cosine yang dibulatkan 4 desimal menciptakan seri palsu: RRF di browser berbeda dari Python pada 8/50 pertanyaan. Aset menyimpan 8 desimal, dan RRF live kini sama dengan 20 kandidat aset untuk 50/50 pertanyaan.
- Waktu rerank CPU 1.349 pasangan: 78–87 dtk di bawah beban 4 agent, 35,6 dtk pada run reviewer yang lebih senggang.
- **Keputusan orchestrator, korpus fiktif:** `korpus-mini-id` (M28) dan korpus Arunika M29 tidak sinkron soal perpustakaan (M28: Jalan Kenanga 21, buka Selasa–Minggu 08.00–20.00, tutup Senin; M29: Jalan Kenari 12, buka Senin–Jumat 08.00–20.00 dan Sabtu 09.00–15.00, tutup Minggu; aturan perpanjangan dan jadwal dongeng juga berbeda). Keduanya dipertahankan, karena menyelaraskan berarti mengulang embedding atau inferensi dan mengubah angka yang dikutip halaman. Ketidaksinkronan itu dinyatakan terang-terangan di Lab 29.1 (petunjuk query bebas "jam buka perpustakaan" dan keterangan panel pembanding) sebagai contoh dua basis pengetahuan yang tidak sinkron.
- **Keputusan orchestrator, embedder:** M29 tetap memakai granite-97m sesuai spesifikasi, dengan alasan kecepatan CPU yang disebut di halaman; embedder utama M28 adalah granite-311m.

### Log verifikasi (24 December 2026)

Agen verifikasi independen; sumber primer dibuka ulang hari ini, angka penting dihitung ulang dengan Python (`.work/scratch/verifikasi-M29/`).

| Klaim | Verdict | Sumber | Perubahan |
|---|---|---|---|
| Harga Anthropic: Sonnet 5.6 2/10 (tulis 2,50/4,00, baca 0,10); Opus 5.6 4/20; Fable 5.2 8/40 (baca 0,20); Haiku 5.5 0,10/0,50 (≤ 100K) dan 0,50/2,50/tulis 0,625 (> 100K) | benar | platform.claude.com/docs/en/about-claude/pricing | — |
| Claude 4.6+ kecuali Haiku 5.5 harga standar di seluruh 1M; "The 5-minute cache saves money after one read…"; pengali baca 0,025×/0,05×/0,1× | benar | idem (Long context pricing, Prompt caching) | — |
| Harga OpenAI Short/Long, ambang 272.000 untuk semua token request: Astra 8/40 → 16/60 (cached 0,40/0,80); Sol 2/10 → 4/15 (0,10/0,20); Luna 0,10/0,50 → 0,20/0,75 | benar | developers.openai.com/api/docs/pricing | — |
| Cache OpenAI: 30 menit 1,25×, 12 jam 2,5×, prefix minimum 1.024 token untuk GPT-5.6+ | benar (tambahan: baca 0,05× untuk Astra/Sol/Terra, 0,1× untuk Luna, konsisten dengan tabel §5.1) | developers.openai.com/api/docs/guides/prompt-caching | — |
| Harga Gemini 4: Carbon 4/20/0,20; Neon 3/15/0,15; Helium 1,50/7,50/0,075; cache implisit saja; tulis cache 1,25× mulai 12 Jan 2027 | benar | aistudio.google.com/docs/pricing.md | — |
| Grounding with Google Search: 5.000 gratis/bulan (Gemini 3+), lalu US$14/1.000, batas 1.500/hari; anotasi `url_citation` dengan `start_index` | benar | pricing.md + aistudio.google.com/docs/google-search.md | — |
| Tanggal Anthropic: Citations 2025-01-23; web search tool 2025-05-07 (US$10/1.000 pencarian); search result blocks beta 2025-07-03, GA 2025-08-08, Bedrock 2025-11-21 | benar | release notes overview.md + web-search-tool.md | — |
| Citations: `cited_text` tidak dihitung token output; penunjuk valid dijamin; teks/PDF dipecah per kalimat; konvensi indeks 0/1-based, ujung eksklusif; tidak kompatibel dengan structured outputs; header contoh `2026-10-21` | benar | build-with-claude/citations.md | — |
| OpenAI retrieval: default 800/400; berkas ≤ 512 MB dan ≤ 5.000.000 token; hasil default 10, maks 50; `rewrite_query`; `score_threshold` 0–1; `ranker` default auto; pencarian langsung tidak menerima `hybrid_search` | benar | guides/retrieval(.md), guides/tools-file-search | — |
| OpenAI file search: penyimpanan US$0,10/GB/hari (1 GB gratis), US$2,50 per 1.000 panggilan | benar | pricing.md | — |
| Gemini File Search: blog 2025-11-06; multimodal 2026-05-05; penyimpanan dan embedding saat query gratis; tidak bisa digabung dengan Google Search/URL Context; berkas 100 MB; store 1 GB/10 GB/100 GB/1 TB; saran < 20 GB; ≈ 3× input; `gemini-embedding-001`/`-2`; `file_citation` + `page_number`; contoh `max_tokens_per_chunk` 200 | benar | aistudio.google.com/docs/file-search.md + blog.google (meta `datePublished` 2026-05-05) | — |
| Contextual retrieval: < 200.000 token (±500 halaman); konteks 50–100 token; Gemini Text 004; metrik 1 − recall@20; top-150; −35% (5,7% → 3,7%) | benar (angka 2,9%/1,9% dan $1,02 tidak tampil di potongan fetch verifikasi; tidak diubah) | anthropic.com/news/contextual-retrieval | — |
| arXiv 2605.15184 (Sen dkk., 14 Mei 2026; 116 soal LongMemEval; Chronos, Claude Code, Codex, Gemini CLI; kutipan "grep generally yields higher accuracy…") | benar | arXiv abs | — |
| arXiv 2605.05242 (Li dkk., 3 Mei 2026; kutipan "substantially outperforms … BRIGHT and BEIR") | benar | arXiv abs | — |
| Search-R1: +41% (Qwen2.5-7B), +20% (Qwen2.5-3B) | benar (abstrak v5, 5 Agu 2025) | arXiv 2503.09516 | — |
| LaRA: 2.326 kasus uji; 11 LLM (7 terbuka + 4 tertutup); daftar penulis | benar | arXiv 2502.09977 | — |
| Leng dkk.: 20 LLM, 2.000–128.000 token (2 juta bila bisa), kutipan "above 64k tokens", workshop AFM NeurIPS 2024 | benar | arXiv 2411.03538 | — |
| ALCE: "lack complete citation support 50% of the time", EMNLP 2023 | benar | arXiv 2305.14627 | — |
| Kutipan Qu dkk. (2410.13070), Rackauckas (2402.03367; IJNLC Vol. 13 No. 1, Feb 2024), Li dkk. 2024 (2407.16833; EMNLP 2024 industry) | benar | arXiv abs | — |
| GraphRAG v2 19 Feb 2025; late chunking v3 7 Jul 2025 | benar | riwayat versi arXiv | — |
| `granite-embedding-97m-multilingual-r2`: 97.441.152 parameter, Apache-2.0, dibuat 2026-04-20, sha d0638e6, 52 kode bahasa termasuk `id`, safetensors 194.889.568 byte, `max_position_embeddings` 32.768, dtype bawaan bfloat16 | benar | HF API + config.json | — |
| `mmarco-mMiniLMv2-L12-H384-v1`: 117.641.603 parameter, Apache-2.0, safetensors 470.592.698 byte, 14 kode bahasa termasuk `in`, sha 1427fd6 | benar | HF API | — |
| Reranker alternatif: bge-reranker-v2-m3 567.755.777 param/2,27 GB, Apache; Horizon-Labs 140.641.921 param, Apache, 2026-10-01; gte reranker Apache; jina v2 dan v3 CC-BY-NC-4.0; `hindsight-ai/hs-rerank-1` MIT, 8 bahasa tanpa `id` (dibuat 2026-10-28); `nvidia/Nemotron-3.5-Rerank-1B-BF16` lisensi "other" | benar (detail tambahan: lisensi Nemotron bernama openmdw-1.1, daftar bahasanya memuat `id`, dibuat 2026-11-13) | HF API | — |
| Versi PyPI 16 paket beserta tanggal (ragas 0.4.4 2026-11-14, llama-index-core 0.14.26 2026-11-13, graphrag 3.3.0 2026-10-08 MIT, bm25s 0.3.17, deepeval 4.3.7, anthropic 2.25.0, openai 3.76.1, google-genai 3.12.0, dst.) | benar (semuanya versi terbaru per hari ini) | pypi.org/pypi/&lt;paket&gt;/json | — |
| Versi terpasang dan signature: torch 2.16.0+cpu, transformers 5.27.1, sentence-transformers 6.3.0, tiktoken 0.14.0; `CrossEncoder.predict`; `SentenceSplitter`; `TokenTextSplitter` 1024/20; `Settings` 1024/200 | benar | `inspect.signature` di venv | signature `predict` dilengkapi di §4.3 |
| Jebakan "08.00": `SentenceSplitter(chunk_size=32, chunk_overlap=8)` memotong kalimat contoh | **salah sebagaimana ditulis**: kalimat 29 token muat utuh pada `chunk_size=32` (`split_text` → 1 chunk). Potongan `'…sampai 20.'`/`'00 sampai…'` muncul pada `chunk_size` 20–28; potongan `'…pukul 08.'` pada `chunk_size=16` atau pada `Document` bermetadata ±15 token dengan `chunk_size=32` | [dijalankan] llama-index-core 0.14.26 | §2.3 dan §4.5 diperbaiki; fakta lintas modul diberi syarat |
| Statistik korpus: 1.701 kata; 2.988 token o200k (jumlah per dokumen hasil `docPlain`; teks mentah 3.098); 46 chunk acuan 21–69 kata; 50 pertanyaan, 6 tak terjawab | benar | sidecar + tiktoken [dijalankan] | — |
| Hitung ulang Python: tabel rumus chunk (6 baris, cocok dengan simulasi), context precision, tabel biaya §2.9 (7 baris) termasuk Q*, peluang cache hangat, rekonstruksi US$0,39, angka §3B, RAG-Sequence/Token, BM25 mainan §4.2 | benar | [dijalankan] | — |
| Vektor uji lab: BM25 Q17/Q25/"parkir motor", avgdl 42,3913, idf; metrik rerank dan ambang abstain t = −2/0/2/4; grid chunking (16/0, 32/0, 32/16, 64/16, 256/0) dihitung ulang dari pseudo-code §7 | benar (direproduksi persis) | [dijalankan] | — |
| Video T-D1OfcDW1M, rhZgXNdhWDY, mE7IDf2SmJg, sVcwVQRHIc8, qN_2fnOPY-M (+ cadangan 00Q0G84kq3M, u5Vcrwpzoz8) | benar (oEmbed 200, playable, embeddable; judul, kanal, durasi, tanggal cocok) | tools/yt-verify.mjs | — |
| Kalkulator: "dropdown 9 baris `harga_snapshot`" | **tidak konsisten**: sidecar memuat 8 LLM + 1 baris embedding; `gpt-6-luna` dan `gemini-4-carbon` dari §5.1 tidak ada | sidecar | dua baris (harga terverifikasi hari ini) ditambahkan ke `harga_snapshot.model`; §7.5 diubah menjadi 10 model LLM |
| Knowledge cutoff GPT-6.3 Astra 18 Mei 2026, Claude Opus 5.6 Okt 2026 | benar | R00 §cutoff + FACTS-RISET | — |

Catatan untuk builder dan orchestrator dari verifikasi ini:
- Deliverable riset 6 (≥ 40 pertanyaan uji atas `korpus-mini-id` milik M28) tetap tidak dikerjakan; catatan ini memakai `korpus_arunika` (butir 1 di atas). Perlu keputusan orchestrator sebelum build.
- Kunci jawaban kuis §10: 9 dari 14 soal berjawaban indeks 2. Acak urutan opsi saat membangun halaman.
- Tidak dicek ulang di verifikasi ini (tetap seperti ditulis riset): blok `search_result` di Managed Agents hanya lewat tool result; batas bobot `hybrid_search`; daftar model yang didukung File Search; detail Lewis dkk. 2020 dan kutipan Barnett/HyDE/GraphRAG (tidak dibuka ulang); waktu CPU terukur (±102 detik rerank, ±40 detik per jawaban Qwen).

### Fakta lintas modul
- Anthropic (24 Des 2026): tulis cache 5 menit 1,25× dan 1 jam 2× harga input; baca cache 0,025× (Fable 5.2, Mythos 5.2, Fable 5.1, Mythos 5.1), 0,05× (Opus 5.6/5.5, Sonnet 5.6/5.5), 0,1× model lain; Claude 4.6+ kecuali Haiku 5.5 harga standar di seluruh 1M token; Haiku 5.5 tarif lebih tinggi bila prompt > 100.000 token ($0,50/$2,50) — platform.claude.com/docs/en/about-claude/pricing, 2026-12-24
- OpenAI (24 Des 2026): tarif "Long" berlaku untuk semua token request bila input > 272.000 token (GPT-6.3 Astra 16/60, cached 0,80); tulis cache 30 menit 1,25× dan 12 jam 2,5× (tarif total, bukan tambahan); minimum prefix cache 1.024 token untuk GPT-5.6 ke atas — developers.openai.com/api/docs/pricing dan guides/prompt-caching, 2026-12-24
- Gemini 4 (24 Des 2026): hanya cache implisit; Carbon $4/$20 (cache $0,20), Neon $3/$15 ($0,15), Helium $1,50/$7,50 ($0,075); mulai 12 Jan 2027 tulis cache 1,25× dengan TTL minimum 5 menit dan diskon baca 95% — ai.google.dev/gemini-api/docs/pricing, 2026-12-24
- OpenAI vector store: chunk default 800 token, overlap 400; batas 100–4096 dan overlap ≤ setengah; berkas ≤ 512 MB dan ≤ 5.000.000 token; penyimpanan $0,10/GB/hari sesudah 1 GB gratis; file search $2,50 per 1.000 panggilan — developers.openai.com retrieval guide + pricing, 2026-12-24
- Anthropic Citations: rilis API 2025-01-23; teks/PDF dipecah per kalimat; `cited_text` tidak dihitung token output; tidak kompatibel dengan structured outputs (400); search result blocks beta 2025-07-03, GA 2025-08-08 — platform.claude.com docs + release notes, 2026-12-24
- Gemini API File Search diumumkan 2025-11-06 (penyimpanan dan embedding saat query gratis, embedding indeks dibayar); multimodal 2026-05-05; tidak bisa digabung dengan Grounding with Google Search — blog.google + ai.google.dev, 2026-12-24
- Contextual retrieval (Anthropic, 2024-09-19): kegagalan top-20 5,7% → 3,7% (−35%) / 2,9% (−49%, + BM25 kontekstual) / 1,9% (−67%, + rerank top-150→20); konteks 50–100 token; $1,02 per juta token dokumen (asumsi 2024) — anthropic.com/news/contextual-retrieval, 2026-12-24
- Lewis dkk. 2020 (RAG): BART-large 400M, Wikipedia Des 2018 dipotong 100 kata tanpa tumpang-tindih = 21M dokumen, MIPS dengan FAISS, 5 atau 10 dokumen — arXiv 2005.11401v4 HTML, 2026-12-24
- Ragas 0.4.4 (PyPI 2026-11-14): context precision@K = Σ(Precision@k·v_k)/jumlah relevan di top-K; context recall = klaim acuan didukung / total klaim acuan; faithfulness = klaim jawaban didukung / total klaim; answer relevancy = rata-rata cosine N=3 pertanyaan bangkitan — docs.ragas.io, 2026-12-24
- Korpus fiktif Arunika (10 dokumen Indonesia, 1.701 kata) = 2.988 token o200k → 1,757 token per kata (tiktoken 0.14.0) — mesin [dijalankan], 2026-12-24
- bm25s 0.3.17 `method='lucene'` tidak memakai faktor (k1+1): skor = 0,4× versi Robertson pada k1 1,5, peringkat identik — mesin [dijalankan], 2026-12-24
- llama-index-core 0.14.26: `SentenceSplitter` default chunk_size 1024 / overlap 200, `TokenTextSplitter` 1024 / 20; regex sekunder memecah "08.00" pada titik bila kalimat melebihi jatah chunk (kalimat contoh 29 token: terpotong pada chunk_size 20–28, utuh pada 32 tanpa metadata); metadata ikut jatah chunk_size — introspeksi + smoke [mesin], 2026-12-24
- `ibm-granite/granite-embedding-97m-multilingual-r2`: Apache-2.0, 97.441.152 parameter, 384 dimensi, pooling CLS, Indonesia termasuk 52 bahasa enhanced support; termuat bf16 di CPU secara bawaan — README + API HF + mesin, 2026-12-24
- `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1`: Apache-2.0, 117.641.603 parameter, safetensors 470.592.698 byte, dilatih mMARCO (MS MARCO terjemahan mesin, 14 bahasa, kode `in`) — API HF + README, 2026-12-24
- Qwen2.5-0.5B (base) dimuat fp32 di mesin kursus gagal alokasi (batas 3 GB per proses saat agent lain berjalan); bf16 jalan, ±40 detik per jawaban 48–80 token — mesin, 2026-12-24
