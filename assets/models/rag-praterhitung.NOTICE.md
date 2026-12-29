# rag-praterhitung

Aset browser untuk lab M29 (Retrieval-Augmented Generation): korpus **fiktif** "Perpustakaan Kota Arunika" beserta skor
retrieval dan jawaban model yang dihitung lebih dulu di CPU. Dimuat sebagai `VAI.assets['rag-praterhitung']`
(format `rag-praterhitung-v1`). Pemilik: M29 (OWNERSHIP.md). Dibuat builder M29, 25 Des 2026.

## Isi

- 10 dokumen ber-heading (1.701 kata; 2.988 token o200k, 1,7566 token per kata), 50 pertanyaan uji (44 terjawab,
  6 sengaja tak terjawab) dengan span bukti persis dan jawaban acuan tulisan manusia.
- 46 chunk acuan: `chunk_struktur(c = 64 kata, judul dokumen di depan)` dari `project/llm_mini/rag.py`
  (identik dengan `research/data/R29-rag.json` → `chunks_acuan`).
- Cosine dense 50 × 46 (8 desimal), 20 kandidat RRF per pertanyaan (BM25, dense, RRF, logit, label relevan),
  urutan sesudah rerank, logit reranker untuk gabungan 20 teratas BM25/dense/RRF (1.349 pasangan), metrik ranking.
- Grid pengukuran chunking BM25 (23 konfigurasi, dari riset R29) untuk validasi lab chunking.
- 10 jawaban nyata `Qwen/Qwen2.5-0.5B` dan 10 jawaban rancangan berlabel emas, cosine setiap kalimat jawaban terhadap
  46 chunk, template prompt one-shot generator.
- Snapshot harga per 1 juta token (USD) untuk kalkulator RAG vs konteks panjang.

## Sumber dan lisensi

| Bagian | Sumber | Lisensi / catatan |
|---|---|---|
| Teks korpus, pertanyaan, jawaban acuan, jawaban rancangan, label emas jawaban | ditulis sendiri oleh agent riset M29 untuk kursus; `research/data/R29-rag.json` (24 Des 2026) | usulan CC0; seluruh isi rekaan; alamat surel memakai TLD `.example` (RFC 2606) |
| Label emas per kalimat untuk 10 jawaban model | builder M29, diturunkan dari label jawaban riset R29 §7.4 | konstanta `EMAS_MODEL` di `modules/m29-rag/labs.js` |
| Skor dense | `ibm-granite/granite-embedding-97m-multilingual-r2`, revisi `d0638e6c9b1f30388df3fd3187951b547c422883` | Apache-2.0; inferensi CPU float32, pooling CLS + normalisasi L2 |
| Logit reranker | `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1`, revisi `1427fd652930e4ba29e8149678df786c240d8825` | Apache-2.0; logit mentah (`activation_fn=torch.nn.Identity()`), bukan peluang |
| 10 jawaban model | `Qwen/Qwen2.5-0.5B` (base), run riset R29 24 Des 2026, bf16, greedy, baris pertama | Apache-2.0; snapshot tidak dicatat run riset (cache HF `refs/main` = `060db6499f32faf8b98477b0a26969ef7d8b9987`); Q07, Q35, Q45 direproduksi identik oleh `code/generasi_cpu.py` (25 Des 2026) |
| Harga | platform.claude.com/docs/en/about-claude/pricing; developers.openai.com/api/docs/pricing; ai.google.dev/gemini-api/docs/pricing | dibuka riset 24 Des 2026; harga vendor berubah, selalu tampilkan tanggalnya |

Library: Python 3.12, torch 2.16.0+cpu, transformers 5.27.1, sentence-transformers 6.3.0.

## Cara membuat ulang

Dari folder `modules/m29-rag/` (model sudah ada di cache `.work/cache/hf`):

```bash
../../.work/venv/Scripts/python.exe code/rerank_cpu.py      # ±2 menit CPU → code/out/rerank_cpu.json
../../.work/venv/Scripts/python.exe code/buat_aset.py       # → assets/models/rag-praterhitung.js
```

## Perubahan terhadap sumber

- Chunk dibangun ulang dengan `rag.py` dan dicocokkan teks demi teks dengan sidecar riset.
- Skor dense dihitung ulang dengan bobot float32 (run riset memakai bobot bawaan bf16). Selisih cosine maksimum 0,0081;
  metrik ranking identik dan 3 chunk teratas sesudah rerank sama untuk 50/50 pertanyaan.
- Logit reranker diperluas dari 20 kandidat RRF ke gabungan 20 teratas BM25, dense, dan RRF, agar lab bisa mengurutkan
  ulang kandidat dari retriever mana pun.
- Angka dibulatkan (cosine 8 desimal, logit 4 desimal, RRF 6 desimal). Ukuran ±210 KB.
