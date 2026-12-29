# M29 · Retrieval-Augmented Generation — kode pendamping

Semua skrip dijalankan dari folder modul `modules/m29-rag/` dengan Python venv kursus
(`../../.work/venv/Scripts/python.exe`, Python 3.12, torch 2.16.0+cpu, sentence-transformers 6.3.0,
transformers 5.27.1, llama-index-core 0.14.26). Masukan bersama: sidecar riset `research/data/R29-rag.json`
(korpus fiktif "Perpustakaan Kota Arunika", 50 pertanyaan uji, jawaban contoh, snapshot harga 24 Des 2026).
Chunking memakai `project/llm_mini/rag.py`, fungsi yang sama dengan lab di browser.

Tidak ada training di modul ini. Model hanya dipakai untuk inferensi CPU (embedding, reranker, generator 0,5B).
Keluaran di bawah adalah keluaran nyata dari mesin pembuat kursus (25–26 Des 2026). Waktu CPU adalah satu mesin
dengan beban paralel dari agent lain; tiga run `rerank_cpu.py` memberi 78–87 detik untuk tahap rerank.

| Skrip | Label | Isi |
|---|---|---|
| `rerank_cpu.py` | `[dijalankan]` | BM25 resep R29, dense granite-97m (float32), RRF k = 60, logit cross-encoder mmarco → `out/rerank_cpu.json` |
| `buat_aset.py` | `[dijalankan]` | kemas `assets/models/rag-praterhitung.js` dari sidecar + `out/rerank_cpu.json` |
| `evaluasi_rag.py` | `[dijalankan]` | hit@k, MRR@20, recall span, context precision berbasis label; dampak rerank; tabel ambang abstain |
| `biaya_rag_lc.py` | `[dijalankan]` | biaya RAG vs konteks panjang ber-cache, titik impas Q* dan D*, peluang cache hangat |
| `rag_framework.py` | `[introspeksi]` + `[smoke]` | llama-index-core 0.14.26 dengan `MockEmbedding`/`MockLLM` (tanpa jaringan), jebakan "08.00" |
| `generasi_cpu.py` | `[dijalankan]` | jawaban nyata `Qwen/Qwen2.5-0.5B` (bf16, greedy) untuk ≤ 5 pertanyaan per proses |
| `contoh_prompt.py`, `contoh_proyek.py` | `[dijalankan]` | cuplikan halaman: prompt bersumber, cek dukungan, generator tiruan dari `llm_mini/rag.py` |
| `project/tests/test_rag.py` | `[dijalankan]` | uji proyek `llm_mini/rag.py` (< 1 detik) |

## 1. `rerank_cpu.py` — skor dense dan logit reranker

```bash
HF_HUB_OFFLINE=1 ../../.work/venv/Scripts/python.exe code/rerank_cpu.py
```

```text
chunk 46 · pertanyaan 50 · pasangan rerank 1349 (gabungan 20 teratas BM25/dense/RRF)
embedder torch.float32: 11.5 dtk · reranker torch.float32: 80.8 dtk (satu mesin, beban paralel)
metode                         hit@1   hit@3   hit@5   MRR@20
BM25                           0.8409  0.9318  1.0000  0.9023
dense granite-r2               0.7727  0.9545  1.0000  0.8625
RRF(BM25,dense) k=60           0.8409  1.0000  1.0000  0.9167
RRF top-20 + rerank mmarco     0.8864  1.0000  1.0000  0.9394
vs sidecar R29: kandidat sama 34/50 · 3 teratas sesudah rerank sama 50/50 · selisih maks BM25 0.0000, dense 0.0081, logit 0.0001
Q17 sesudah rerank: [('D03-02', 6.0558), ('D09-00', 5.7574), ('D03-01', -1.4812)]
max logit (20 kandidat RRF) tak terjawab: {'Q45': 3.184, 'Q46': 0.689, 'Q47': 0.318, 'Q48': -4.279, 'Q49': -1.638, 'Q50': 0.243}
total 114.2 dtk · tulis code\out\rerank_cpu.json
```

Catatan: run riset R29 memuat embedder dengan bobot bawaan bf16; skrip ini memakai float32 (lebih cepat di CPU).
Selisih cosine paling besar 0,0081. Untuk 16 pertanyaan, isi kandidat ke-20 sedikit berbeda, tetapi semua metrik dan
3 chunk teratas sesudah rerank identik dengan riset. Cosine disimpan 8 desimal: pembulatan 4 desimal menciptakan
seri palsu sehingga urutan RRF di browser berbeda dari Python pada 8 dari 50 pertanyaan.

## 2. `buat_aset.py` — aset browser

```bash
../../.work/venv/Scripts/python.exe code/buat_aset.py
```

```text
tulis assets\models\rag-praterhitung.js · 213.1 KB · chunk 46 · pertanyaan 50 · logit 1349 pasangan · kalimat ber-cosine 31
```

## 3. `evaluasi_rag.py` — metrik retrieval berbasis label

```bash
../../.work/venv/Scripts/python.exe code/evaluasi_rag.py
```

```text
Korpus: 46 chunk acuan · 50 pertanyaan (44 terjawab, 6 tak terjawab)

metode                  hit@1   hit@3   hit@5   MRR@20  span@3  CP@3    CP@5
BM25                   0.8409  0.9318  1.0000  0.9023  0.9205  0.8826  0.8985
dense granite-r2       0.7727  0.9545  1.0000  0.8625  0.9318  0.8523  0.8568
RRF(BM25,dense) k=60   0.8409  1.0000  1.0000  0.9167  0.9886  0.9129  0.9129
RRF top-20 + rerank    0.8864  1.0000  1.0000  0.9394  0.9886  0.9356  0.9356

Rerank menaikkan chunk relevan pertama: 5 pertanyaan (Q05 2→1, Q07 2→1, Q08 2→1, Q09 3→1, Q14 2→1)
Rerank menurunkannya: 3 pertanyaan (Q19 1→2, Q24 1→3, Q28 1→2)
  multi-bukti Q02: top-3 sesudah rerank ['D01-02', 'D01-03', 'D09-03'] → span tercakup 2/2
  multi-bukti Q07: top-3 sesudah rerank ['D02-02', 'D06-04', 'D02-01'] → span tercakup 1/2
  multi-bukti Q35: top-3 sesudah rerank ['D06-01', 'D09-02', 'D06-00'] → span tercakup 2/2
  multi-bukti Q40: top-3 sesudah rerank ['D08-03', 'D08-01', 'D05-05'] → span tercakup 2/2

Ambang t (abstain bila logit maks < t) · salah-abstain (dari 44 terjawab) · benar-abstain (dari 6 tak terjawab)
  t = -4:  0/44 · 1/6
  t = -2:  4/44 · 1/6
  t =  0: 10/44 · 2/6
  t =  2: 16/44 · 5/6
  t =  4: 22/44 · 6/6
  logit maks terjawab: min -3.964, median 4.315; tak terjawab: Q45 3.184, Q46 0.689, Q47 0.318, Q48 -4.279, Q49 -1.638, Q50 0.243

Context precision (Ragas):
  [1, 0, 1, 0, 0] -> 0.8333
  [0, 0, 1, 0, 1] -> 0.3667
  [1, 1, 0, 0, 0] -> 1.0000
  [0, 1, 0, 0, 0] -> 0.5000
  [0, 1, 0, 1, 0] -> 0.5000
  [0, 0, 0, 0, 0] -> 0.0000
Context recall: 3 klaim, 2 didukung -> 0.6667; 4 klaim, 1 didukung -> 0.2500; 3 klaim, 3 didukung -> 1.0000
Q17 lima chunk teratas sesudah rerank: ['D03-02', 'D09-00', 'D03-01', 'D03-00', 'D03-03'] → relevansi [0, 1, 0, 0, 0] → CP@5 0.5000
```

## 4. `biaya_rag_lc.py` — RAG vs konteks panjang

```bash
../../.work/venv/Scripts/python.exe code/biaya_rag_lc.py
```

```text
model               D        RAG/tanya   LC hangat   LC pertama   Q*      total 100 tanya RAG / LC
claude-sonnet-5-6     20,000  0.008100    0.005150    0.054350     17      0.8104 / 0.5642
claude-sonnet-5-6     50,000  0.008100    0.008150    0.129350     tidak   0.8110 / 0.9362
claude-sonnet-5-6    800,000  0.008100    0.083150    2.004350     tidak   0.8260 / 10.2362
claude-haiku-5-5      20,000  0.000405    0.000360    0.002717     44      0.0409 / 0.0384
claude-haiku-5-5     200,000  0.000405    0.010800    0.126088     tidak   0.0445 / 1.1953
gpt-6.2-sol          800,000  0.008100    0.164800    4.007200     tidak   0.8260 / 20.3224
gemini-4-neon         20,000  0.012150    0.007725    0.066150     14      1.2154 / 0.8309
Q* bentuk tertutup Sonnet 5.6, D = 20.000: X = 16.5424 -> Q* = 17 (brute force 17)
D* claude-sonnet-5-6: k c p_in / p_r = 40,000 token
D* claude-haiku-5-5: k c p_in / p_r = 20,000 token
D* gpt-6.2-sol: k c p_in / p_r = 40,000 token
D* gemini-4-neon: k c p_in / p_r = 40,000 token
D* claude-fable-5-2: k c p_in / p_r = 80,000 token
peluang cache hangat: lambda 2/jam, TTL 5 menit -> 0.1535
peluang cache hangat: lambda 12/jam, TTL 5 menit -> 0.6321
peluang cache hangat: lambda 60/jam, TTL 5 menit -> 0.9933
peluang cache hangat: lambda 2/jam, TTL 60 menit -> 0.8647
Haiku 5.5, D = 90,000: LC pertanyaan pertama = 0.011468 USD
Haiku 5.5, D = 110,000: LC pertanyaan pertama = 0.069837 USD
```

Harga: halaman harga resmi Anthropic, OpenAI, Google, dibuka 24 Des 2026 (sidecar `harga_snapshot`).

## 5. `rag_framework.py` — satu framework aktif (llama-index-core 0.14.26)

```bash
HF_HUB_OFFLINE=1 ../../.work/venv/Scripts/python.exe code/rag_framework.py      # ±14 detik
```

```text
llama-index-core 0.14.26
SentenceSplitter (self, separator: str = ' ', chunk_size: int = 1024, chunk_overlap: int = 200, tokenizer: Optional[Callable] = None, paragraph_separator: str = '\n\n\n', chunking_tokenizer_fn: Optional[Callable[[str], List[str]]] = None, secondary_chunking_regex: Optional[str] = '[^,.;。？！]+[,.;。？！]?|[,.;。？！]', callback_manager: Optional[llama_index.core.callbacks.base.CallbackManager] = None, include_metadata: bool = True, include_prev_next_rel: bool = True, id_func: Optional[Callable] = None)
TokenTextSplitter (self, chunk_size: int = 1024, chunk_overlap: int = 20, tokenizer: Optional[Callable] = None, callback_manager: Optional[llama_index.core.callbacks.base.CallbackManager] = None, separator: str = ' ', backup_separators: Optional[List[str]] = ['\n'], keep_whitespaces: bool = False, include_metadata: bool = True, include_prev_next_rel: bool = True, id_func: Optional[Callable[[int, llama_index.core.schema.Document], str]] = None)
Settings default: 1024 200
chunk_size=32: ['Perpustakaan buka pukul 08.00 sampai 20.00 setiap Senin sampai Jumat.']
chunk_size=24: ['Perpustakaan buka pukul 08.00 sampai 20.', '00 sampai 20.00 setiap Senin sampai Jumat.']
chunk_size=16: ['Perpustakaan buka pukul 08.', '00 sampai 20.00 setiap Senin sampai Jumat.']
node: 22 · hasil retriever: 3 · skor: [1.0]
query engine: Response · node sumber: 3 · teks MockLLM: 'text text text text text text text text '
smoke OK
```

`MockEmbedding` memberi vektor konstan, jadi semua skor 1,0 dan urutan hasil tidak bermakna. Untuk pemakaian nyata,
ganti dua baris `Settings` dengan embedding dan LLM sungguhan (paket integrasi tidak dipasang di venv kursus).

## 6. `generasi_cpu.py` — jawaban nyata Qwen2.5-0.5B

```bash
HF_HUB_OFFLINE=1 ../../.work/venv/Scripts/python.exe code/generasi_cpu.py Q07 Q35 Q45
```

```text
Q07 konteks ['D02-02', 'D06-04', 'D02-01'] · prompt 612 token · 45.6 dtk
  -> Mahasiswa harus membayar untuk menjadi anggota. · sama dengan aset
Q35 konteks ['D06-01', 'D09-02', 'D06-00'] · prompt 528 token · 35.1 dtk
  -> Di ruang anak. · sama dengan aset
Q45 konteks ['D05-05', 'D04-03', 'D08-03'] · prompt 488 token · 30.7 dtk
  -> Tidak ada di dokumen. · sama dengan aset
total 124.5 dtk (satu mesin, beban paralel)
```

Bobot bf16 (float32 0,5B melewati batas memori proses mesin kursus). Generasi berhenti pada baris baru pertama;
token sebelum baris baru identik dengan run tanpa penghentian karena decoding greedy.

## 7. Cuplikan halaman: `contoh_prompt.py` dan `contoh_proyek.py`

```bash
../../.work/venv/Scripts/python.exe code/contoh_prompt.py
```

```text
[instruksi] Jawab hanya berdasarkan sumber. Akhiri setiap kalimat dengan ID sumber dalam kurung siku.
Bila sumber bertentangan, pakai sumber dengan tanggal terbaru dan sebutkan perubahannya.
Bila jawabannya tidak ada di sumber, jawab: "Tidak ada di dokumen."
[sumber]
[D09-00] (2026-11-15) Pengumuman Perubahan Layanan (diterbitkan 15 November 2026) | Denda keterlambatan yang baru Mulai 1 Desember 2026, denda keterlambatan pengembalian buku menjadi Rp500 per buku per hari, dengan batas paling banyak Rp20.000 per buku. Ketentuan ini menggantikan besaran denda dalam peraturan peminjaman tahun 2024. Ketentuan lain dalam peraturan tersebut tetap berlaku.
[D03-02] (2024-07-01) Peraturan Peminjaman, Perpanjangan, dan Denda (berlaku sejak 1 Juli 2024) | Denda keterlambatan Keterlambatan pengembalian dikenai denda Rp1.000 per buku per hari. Denda untuk satu buku paling banyak Rp30.000. Hari Minggu dan hari libur nasional tidak dihitung sebagai hari keterlambatan. Anggota yang memiliki tunggakan denda lebih dari Rp50.000 tidak dapat meminjam buku sampai tunggakannya dilunasi. Denda dapat dibayar tunai di loket atau melalui dompet digital di aplikasi Arunika Baca.
[pertanyaan] Berapa denda keterlambatan per buku per hari saat ini?
didukung 0.9091 D09-00 di_konteks = True
tidak didukung 0.25 D07-01 di_konteks = False
```

```bash
../../.work/venv/Scripts/python.exe code/contoh_proyek.py
```

```text
Q25 -> Wi-Fi gratis tersedia di seluruh gedung dengan nama jaringan Arunika-Publik [D04-03]. | didukung
Q46 -> Perpustakaan Kota Arunika adalah perpustakaan umum milik Pemerintah Kota Arunika [D01-00]. | didukung
Q49 -> Tidak ada di dokumen. | abstain
```

Q46 adalah pertanyaan tak terjawab: generator tiruan (tumpang-tindih leksikal 3/6) tetap "menjawab", dan jawabannya
setia pada chunk, jadi pemeriksa dukungan menilai didukung. Faithfulness tinggi tidak berarti pertanyaan terjawab.

## 8. Uji proyek `llm_mini/rag.py`

```bash
cd ../../project && ../.work/venv/Scripts/python.exe -m pytest tests/test_rag.py -q
```

```text
.......                                                                  [100%]
7 passed in 0.23s
```

Uji `test_indeks_rag_bm25_dense_hybrid` memakai `retrieval.py` milik M28. Dengan BM25 M28 (varian Lucene, token
minimal dua karakter), chunk teratas untuk 44/44 pertanyaan terjawab sama dengan resep R29 yang dipakai lab
(faktor k1 + 1, token satu huruf ikut); hit@1 0,8409 dan hit@3 0,9318 untuk keduanya.
