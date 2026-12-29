# korpus-mini-id

Korpus Indonesia **fiktif** tentang "Kota Arunika" untuk lab embedding, vector search, dan RAG (M28, M29). Semua kota, lembaga,
aplikasi, tarif, dan aturan di dalamnya **rekaan**; bukan informasi layanan publik nyata. Karena fiktif, isinya pasti tidak ada di
bobot LLM mana pun, jadi jawaban yang benar hanya bisa datang dari retrieval.

- **Teks:** ditulis sendiri oleh agent riset M28 untuk kursus ini (ditulis sendiri oleh agent riset M28 (korpus_a/b/c.py, pertanyaan_data.py); SELURUHNYA FIKTIF (Kota Arunika)). 30 dokumen, 300 paragraf
  (rata-rata 24.6 kata), 60 pertanyaan uji (5 sengaja tak terjawab) dan 10 query kata kunci.
- **Embedding:** `ibm-granite/granite-embedding-311m-multilingual-r2` revisi `44399559930365213510b1ee2eb15ded83374f0e`, lisensi Apache-2.0, 768 dimensi, pooling CLS + Normalize (L2), dihitung di CPU
  (float32 (bobot asli bf16)) pada 2026-12-24. Format: int8 per vektor: q = round(127 * x / s), s = max|x| (float32); simpan q baris demi baris (urutan sama dengan daftar teks), base64 dari Int8Array berukuran n*768. Dekode: x = q * s / 127, lalu normalisasi L2 sebelum cosine. Maks selisih cosine terhadap float32: 0.0037.
- **Sumber data:** sidecar `research/data/R28-embedding-vector-search.json` → `korpus_mini_id` (FOUNDATION-SPEC §5, aset pra-gelombang 5).
- **Perubahan:** tidak ada; hanya dikemas ulang sehingga `VEC.unpack(asset.par | asset.q | asset.kq)` bisa langsung dipakai.
