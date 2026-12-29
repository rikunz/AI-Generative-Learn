# kalimat-id-emb

400 kalimat Bahasa Indonesia **tulisan sendiri** untuk lab ruang kalimat dan Matryoshka di M28, beserta embedding,
koordinat proyeksi 3D, dan 10 query lab.

- **Teks:** ditulis sendiri oleh agent riset M28 untuk kursus ini (`.work/scratch/riset-M28/kalimat_data.py`); tanpa sumber
  pihak ketiga. Struktur: 8 topik (kuliner, cuaca, transportasi, kesehatan, teknologi, pendidikan, olahraga, ekonomi) ×
  10 kelompok makna × {asli, parafrasa, negasi, terjemahan Inggris}, ditambah 40 kalimat "ganti" (satu detail diganti: angka,
  hari, waktu, antonim) dan 40 kalimat polisemi (20 pasangan kata sama, makna beda) = 400.
- **Embedding:** `ibm-granite/granite-embedding-311m-multilingual-r2`, revisi `44399559930365213510b1ee2eb15ded83374f0e`,
  lisensi **Apache-2.0** (dicek riset R28 di API Hugging Face dan README, 24 Des 2026). 768 dimensi, pooling CLS + Normalize (L2),
  prompt kosong, inferensi CPU float32 (bobot asli bf16) dengan sentence-transformers 6.3.0, transformers 5.27.1, torch 2.16.0+cpu,
  24 Des 2026 (`embed_all.py` riset; versi modul: `code/embed_korpus_cpu.py`).
- **Format:** `vec-int8-v1` (dibaca `VEC.unpack`): per vektor `q = round(127·x/s)`, `s = max|x|`; dekode `x = q·s/127`, lalu
  normalisasi L2. Selisih cosine maksimum terhadap float32: 0,0037 (diukur riset).
- **Proyeksi 3D:** UMAP (umap-learn 0.6.1, `n_components=3, n_neighbors=15, min_dist=0.1, metric='cosine', random_state=42`)
  dan PCA-3D (scikit-learn, 14,6% varians), keduanya dihitung riset pada vektor int8-dequant. Rata-rata 10 tetangga terdekat yang
  bertahan di 3D: PCA 37%, UMAP 65%. Tetangga di lab tetap dihitung di 768 dimensi.
- **Sumber data:** sidecar `research/data/R28-embedding-vector-search.json` → `kalimat_id_emb`.
- **Perubahan:** tidak ada pada angka; hanya dikemas ulang. Koordinat diratakan menjadi array `[x0, y0, z0, x1, …]`
  (UMAP 3 desimal, PCA 4 desimal, sama dengan sidecar). Embedding kalimat di `asset.emb`, query lab di `asset.qemb`.
- **Perintah pembuat:** dari `modules/m28-embedding-vector-search/`: `python code/buat_aset_kalimat.py`
  (Python 3.12 venv kursus, numpy 2.5.5). Skrip memeriksa vektor uji R28 §7.1 sebelum menulis
  (tetangga `kuliner-00-asli`: negasi 0,9945; tetangga-1 dari 80 kalimat asli: negasi 60, ganti 18, parafrasa 1, Inggris 1).
- **Ukuran:** 519,1 kB. Dikemas builder M28, 25 Des 2026.
