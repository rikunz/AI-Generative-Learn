# M28 · Embedding Modern & Vector Search — kode pendamping

Semua perintah dijalankan dari folder modul `modules/m28-embedding-vector-search/` dengan Python venv kursus
(`.work/venv/Scripts/python.exe`, Python 3.12, CPU). Versi: sentence-transformers 6.3.0, transformers 5.27.1,
torch 2.16.0+cpu, faiss-cpu 1.16.1, bm25s 0.3.17, numpy 2.5.5, scikit-learn 1.10.0. Model dari cache Hugging Face
(`HF_HOME=.work/cache/hf`, mode offline). Keluaran di bawah adalah keluaran nyata di mesin pembuat (Windows 11,
i7-12700H, 16 GB, tanpa GPU) pada 25–26 Des 2026; angka waktu bergantung beban mesin (4 agent berjalan paralel).

| Berkas | Isi | Tingkat verifikasi | Waktu |
|---|---|---|---|
| `introspeksi_api.py` | signature `SentenceTransformer`, `encode`, `similarity`, loss, trainer, faiss, bm25s | `[introspeksi]` | ±10 dtk |
| `buat_aset_kalimat.py` | kemas sidecar riset R28 → `assets/models/kalimat-id-emb.js` (dengan cek vektor uji) | `[dijalankan]` | < 2 dtk |
| `encode_contoh.py` | encode 3 kalimat, cosine, `truncate_dim`, `precision="ubinary"`, token | `[dijalankan]` | ±32 dtk |
| `embed_korpus_cpu.py` | embed 400 kalimat + 300 paragraf + 60 pertanyaan + 10 query kata kunci + 10 query lab | `[dijalankan]` | ±80 dtk (311m), ±27 dtk (97m) |
| `infonce_cek.py` | InfoNCE 3 pasangan, cek gradien, hard negative nyata, acuan lab kontrastif 2D | `[dijalankan]` | < 2 dtk |
| `kontrastif_library.py` | pola fine-tuning MNRL + MatryoshkaLoss dengan `SentenceTransformerTrainer` | `[tidak dijalankan: training sungguhan]` | — |
| `matryoshka_cek.py` | potong vs PCA untuk granite-311m (MRL) dan granite-97m (bukan MRL) | `[dijalankan]` | ±5 dtk |
| `hnsw_mainan.py` | HNSW dari nol (Alg. 1, 2, 4, 5 paper), banding brute force dan faiss | `[dijalankan]` | ±2 dtk |
| `faiss_banding.py` | Flat vs HNSW vs IVF-PQ pada 100.000 baris tabel embedding token granite-97m | `[dijalankan]` | ±60 dtk |
| `retrieval_korpus.py` | `project/llm_mini/retrieval.py` pada korpus mini: BM25 = bm25s, dense, RRF, metrik | `[dijalankan]` | < 2 dtk |
| `uji_retrieval.py` | uji pytest untuk `retrieval.py` (contoh tiga dokumen, RRF, metrik korpus mini) | `[dijalankan]` | < 1 dtk |

Berkas proyek milik modul ini: `project/llm_mini/retrieval.py` (`tokenize`, `BM25.scores/search`, `cosine_search`,
`rrf`, plus `rrf_scores` dan `evaluate`). Uji M29 `project/tests/test_rag.py` yang memakainya: `7 passed`.

---

## introspeksi_api.py `[introspeksi]`

```bash
python code/introspeksi_api.py
```

```text
sentence-transformers  6.3.0
transformers           5.27.1
torch                  2.16.0
faiss-cpu              1.16.1
bm25s                  0.3.17
numpy                  2.5.5

# sentence-transformers
SentenceTransformer (self, model_name_or_path: 'str | Path | None' = None, *, modules: 'list[nn.Module] | None' = None, device: 'str | None' = None, prompts: 'dict[str, str] | None' = None, default_prompt_name: 'str | None' = None, cache_folder: 'str | None' = None, trust_remote_code: 'bool' = False, revision: 'str | None' = None, local_files_only: 'bool' = False, token: 'bool | str | None' = None, use_auth_token: 'bool | str | None' = None, model_kwargs: 'dict[str, Any] | None' = None, processor_kwargs: 'dict[str, Any] | None' = None, config_kwargs: 'dict[str, Any] | None' = None, use_kernels: 'bool' = False, kernel_config: 'KernelConfig | None' = None, model_card_data: 'SentenceTransformerModelCardData | None' = None, backend: "Literal['torch', 'onnx', 'openvino']" = 'torch', similarity_fn_name: "Literal['cosine', 'dot', 'euclidean', 'manhattan'] | SimilarityFunction | None" = None, truncate_dim: 'int | None' = None) -> 'None'
SentenceTransformer.encode (self, inputs: 'Sequence[SingleInput] | SingleInput', prompt_name: 'str | None' = None, prompt: 'str | None' = None, batch_size: 'int' = 32, show_progress_bar: 'bool | None' = None, output_value: "Literal['sentence_embedding', 'token_embeddings'] | None" = 'sentence_embedding', precision: "Literal['float32', 'int8', 'uint8', 'binary', 'ubinary']" = 'float32', convert_to_numpy: 'bool' = True, convert_to_tensor: 'bool' = False, device: 'str | list[str | torch.device] | None' = None, normalize_embeddings: 'bool' = False, truncate_dim: 'int | None' = None, pool: "dict[Literal['input', 'output', 'processes'], Any] | None" = None, chunk_size: 'int | None' = None, **kwargs) -> 'list[Tensor] | np.ndarray | Tensor | dict[str, Tensor] | list[dict[str, Tensor]]'
SentenceTransformer.encode_query (… signature sama dengan encode …)
SentenceTransformer.encode_document (… signature sama dengan encode …)
SentenceTransformer.similarity (self, embeddings1: 'Tensor | np.ndarray | list[Tensor] | list[np.ndarray]', embeddings2: 'Tensor | np.ndarray | list[Tensor] | list[np.ndarray]') -> 'Tensor'
kelas asli: sentence_transformers.sentence_transformer.model.SentenceTransformer
MultipleNegativesRankingLoss (self, model: 'SentenceTransformer', scale: 'float' = 20.0, similarity_fct: 'Callable[[Tensor, Tensor], Tensor]' = <function cos_sim at 0x…>, gather_across_devices: 'bool' = False, directions: "tuple[Literal['query_to_doc', 'query_to_query', 'doc_to_query', 'doc_to_doc'], ...]" = ('query_to_doc',), partition_mode: "Literal['joint', 'per_direction']" = 'joint', hardness_mode: "Literal['in_batch_negatives', 'hard_negatives', 'all_negatives'] | None" = None, hardness_strength: 'float' = 0.0) -> 'None'
MatryoshkaLoss (self, model: 'SentenceTransformer', loss: 'nn.Module', matryoshka_dims: 'Sequence[int]', matryoshka_weights: 'Sequence[float] | Sequence[int] | None' = None, n_dims_per_step: 'int' = -1) -> 'None'
SentenceTransformerTrainer (self, model: 'SentenceTransformer | None' = None, args: 'SentenceTransformerTrainingArguments | None' = None, train_dataset: 'Dataset | DatasetDict | IterableDataset | dict[str, Dataset] | None' = None, eval_dataset: … = None, loss: … = None, evaluator: … = None, data_collator: … = None, processing_class: … = None, model_init: … = None, compute_metrics: … = None, callbacks: … = None, optimizers: … = (None, None), optimizer_cls_and_kwargs: … = None, preprocess_logits_for_metrics: … = None) -> 'None'

# faiss (SWIG: signature dibaca dari objek yang dibangun)
IndexFlatIP: d = 64 metric_type = 0 (METRIC_INNER_PRODUCT = 0 )
IndexHNSWFlat(d, 32): efConstruction = 40 efSearch = 16 metric_type = 1 (METRIC_L2 = 1 )
IndexIVFPQ(q, d, nlist=16, M=8, nbits=8, IP): nprobe = 1 code_size = 8 by_residual = True is_trained = False
Index.search (self, x, k, *, params=None, D=None, I=None, numeric_type=0)

# bm25s
BM25 (self, k1=1.5, b=0.75, delta=0.5, method='lucene', idf_method=None, dtype='float32', int_dtype='int32', corpus=None, backend='numpy', csc_backend='numpy', auto_compile=True)
BM25.index (self, corpus: Union[Iterable, Tuple, bm25s.tokenization.Tokenized], create_empty_token=True, show_progress=True, leave_progress=False)
BM25.retrieve (self, query_tokens: Union[List[List[str]], bm25s.tokenization.Tokenized], corpus: List[Any] = None, k: int = 10, sorted: bool = True, return_as: str = 'tuple', show_progress: bool = True, leave_progress: bool = False, n_threads: int = 0, chunksize: int = 50, backend_selection: str = 'auto', weight_mask: numpy.ndarray = None)
BM25.get_scores (self, query_tokens_single: List[str], weight_mask=None) -> numpy.ndarray
tokenize (texts: Union[str, List[str]], lower: bool = True, token_pattern: str = '(?u)\\b\\w\\w+\\b', stopwords: Union[str, List[str]] = 'english', stemmer: Callable = None, return_ids: bool = True, show_progress: bool = True, leave: bool = False, allow_empty: bool = True) -> Union[List[List[str]], bm25s.tokenization.Tokenized]
```

(Baris yang sangat panjang dipangkas dengan `…`; keluaran utuh dicetak skrip.)

## buat_aset_kalimat.py `[dijalankan]`

```bash
python code/buat_aset_kalimat.py
```

```text
kuliner-00-asli -> [('negasi', 0.9945), ('ganti', 0.9902), ('parafrasa', 0.9619), ('inggris', 0.9429)]
tetangga-1 dari 80 kalimat asli: {'negasi': 60, 'ganti': 18, 'parafrasa': 1, 'inggris': 1}
tulis assets\models\kalimat-id-emb.js 519.1 kB
```

## encode_contoh.py `[dijalankan]`

Baris 11–28 skrip sama persis dengan blok kode bagian 1 di halaman.

```bash
python code/encode_contoh.py
```

```text
[[1.     0.9629 0.9952]
 [0.9629 1.     0.9646]
 [0.9952 0.9646 1.    ]]
query (768,) [0.9202 0.9222 0.9139]
0.5341 1.0
(3, 96) uint8
modul: ['Transformer', 'Pooling', 'Normalize'] | dimensi 768 | similarity cosine
encode_query == encode_document (prompt kosong): 0.0
13 token: ['<bos>', 'Kart', 'u', '▁ident', 'itas', '▁saya', '▁ret', 'ak', '▁dan', '▁tidak', '▁terb', 'aca', '.']
total 31.5 s
```

## embed_korpus_cpu.py `[dijalankan]`

Menulis `emb_<model>_<set>.npy` dan `emb_<model>_int8.json` ke `.work/scratch/build-M28/emb` (atau `--out`).
Dengan 311m, skrip membandingkan hasil dengan embedding int8 sidecar riset.

```bash
python code/embed_korpus_cpu.py
```

```text
{'kal': 400, 'qlab': 10, 'par': 300, 'q': 60, 'kq': 10}
model ibm-granite/granite-embedding-311m-multilingual-r2 (311m) · 311,664,384 parameter · dimensi 768 · muat 5.1 s
token per paragraf: rata-rata 40.4, maks 65
kal   (400, 768)   17.2 s
qlab  (10, 768)    0.3 s
par   (300, 768)   51.2 s
q     (60, 768)    4.3 s
kq    (10, 768)    0.6 s
total 78.8 s
cek kal  : cosine(baru float32, sidecar int8) min 0.99972 rata-rata 0.99975
cek qlab : cosine(baru float32, sidecar int8) min 0.99972 rata-rata 0.99975
cek par  : cosine(baru float32, sidecar int8) min 0.99970 rata-rata 0.99976
cek q    : cosine(baru float32, sidecar int8) min 0.99973 rata-rata 0.99976
cek kq   : cosine(baru float32, sidecar int8) min 0.99972 rata-rata 0.99974
tetangga-1 dari 80 kalimat asli (float32 baru): {'negasi': 60, 'ganti': 18, 'parafrasa': 1, 'inggris': 1}
MRR@10 dense pada 55 pertanyaan terjawab (float32 baru): 0.8491
```

Catatan: MRR@10 dense 0,8491 di sini memakai vektor float32; pada vektor int8 aset (yang dipakai lab dan halaman)
nilainya 0,8394. Selisihnya murni efek kuantisasi int8: vektor float32 di atas yang dikuantisasi ke int8 memberi
0,8394, dan peringkat dense query kata kunci "Perda Nomor 5 Tahun 2023" berubah dari 24 (float32) ke 23 (int8).

```bash
python code/embed_korpus_cpu.py --model ibm-granite/granite-embedding-97m-multilingual-r2 --revision d0638e6c9b1f30388df3fd3187951b547c422883
```

```text
{'kal': 400, 'qlab': 10, 'par': 300, 'q': 60, 'kq': 10}
model ibm-granite/granite-embedding-97m-multilingual-r2 (97m) · 97,441,152 parameter · dimensi 384 · muat 2.7 s
token per paragraf: rata-rata 44.4, maks 67
kal   (400, 384)    7.3 s
qlab  (10, 384)    0.1 s
par   (300, 384)   15.3 s
q     (60, 384)    1.6 s
kq    (10, 384)    0.2 s
total 27.2 s
```

## infonce_cek.py `[dijalankan]`

```bash
python code/infonce_cek.py
```

```text
tau 1.0   p_ii [0.5139 0.4392 0.4319]  loss 0.7760  dL/ds12 analitik 0.085065 numerik 0.085065
tau 0.1   p_ii [0.9988 0.9756 0.8801]  loss 0.0512  dL/ds12 analitik 0.003036 numerik 0.003036
tau 0.05  p_ii [1.     0.9996 0.982 ]  loss 0.0062  dL/ds12 analitik 0.000006 numerik 0.000006
ln N: {2: 0.6931, 3: 1.0986, 8: 2.0794, 64: 4.1589, 1024: 6.9315}
16 pasangan nyata, tau 0.05: negatif dalam batch 0.5185 -> + negasi sebagai hard negative 1.4723
16 pasangan nyata, tau 0.1: negatif dalam batch 1.3774 -> + negasi sebagai hard negative 2.1007
kontrastif N 8, tau 0.5, lr 0.5, seed 1 loss per langkah: {0: 2.959765, 1: 2.693399, 10: 1.278287, 50: 0.90887, 100: 0.903576, 200: 0.90346} dL/dphi0 awal -0.195825
kontrastif {'tau': 0.1} loss per langkah: {0: 10.342937, 1: 5.705207, 10: 0.500844, 50: 0.101726, 100: 0.101653, 200: 0.101653} dL/dphi0 awal -0.410099
kontrastif {'tau': 1.0} loss per langkah: {0: 2.336172, 1: 2.271484, 10: 1.757555, 50: 1.344812, 100: 1.318818, 200: 1.315462} dL/dphi0 awal -0.099487
kontrastif {'N': 32} loss per langkah: {0: 4.257736, 1: 4.200652, 10: 3.702106, 50: 2.407507, 100: 2.301841, 200: 2.292124} dL/dphi0 awal -0.036094
```

## kontrastif_library.py `[tidak dijalankan: melatih model embedding sungguhan]`

Pola fine-tuning dengan `MultipleNegativesRankingLoss(scale=20.0)` (τ = 0,05) dibungkus `MatryoshkaLoss`
(`[384, 256, 128, 64]`) dan `SentenceTransformerTrainer`. Baris `trainer.train()` dikomentari; kebijakan kursus
melarang training sungguhan (CURRICULUM §5). Signature loss dan trainer dicek di `introspeksi_api.py`.

## matryoshka_cek.py `[dijalankan]`

Butuh keluaran `embed_korpus_cpu.py` untuk 97m.

```bash
python code/matryoshka_cek.py
```

```text
granite-311m: d | potong nDCG@10 overlap@10 | PCA nDCG@10 overlap@10
    32 | 0.7210 0.5147 | 0.8194 0.7918
    64 | 0.8332 0.6503 | 0.8639 0.8778
   128 | 0.8523 0.8155 | 0.8775 0.9437
   256 | 0.8624 0.8795 | 0.8672 0.9945
   384 | 0.8640 0.9038 | 0.8672 0.9995
   512 | 0.8730 0.9243 | 0.8672 1.0000
   768 | 0.8672 1.0000 | 0.8672 1.0000
granite-97m: d | potong nDCG@10 overlap@10 | PCA nDCG@10 overlap@10
    32 | 0.5765 0.4723 | 0.7260 0.7880
    64 | 0.6687 0.5732 | 0.7883 0.8795
   128 | 0.7384 0.6898 | 0.7889 0.9375
   192 | 0.7683 0.7630 | 0.7859 0.9808
   256 | 0.7788 0.8187 | 0.7845 0.9938
   384 | 0.7845 1.0000 | 0.7845 1.0000
```

Kurva 97m dari embedding yang dihitung ulang builder identik dengan angka praterhitung riset R28 (`uji_matryoshka`).

## hnsw_mainan.py `[dijalankan]`

```bash
python code/hnsw_mainan.py
```

```text
titik 0: [4.758367, -5.695624, -3.684625] | query 0: [4.334441, -6.180765, -0.367983]
lapis 10 titik pertama: [0, 0, 2, 0, 0, 0, 0, 0, 0, 0] | histogram lapis: {0: 217, 1: 59, 2: 18, 3: 6} | entry 101 L = 3
tetangga lapis 0 titik 0: [150, 48, 90, 12, 156, 180, 252, 258]
query 0, ef 16: top-5 [24, 168, 54, 42, 132] dikunjungi 57 | brute force [24, 168, 54, 42, 132]
  jejak lapis 3: [101, 109, 103]
  jejak lapis 2: [109, 73, 19, 199]
  jejak lapis 1: [19, 115, 36, 246, 228, 27]
  jejak lapis 0: [228, 132, 24, 168, 54, 42, 270, 288, 6, 126, 192, 84]
20 query, M 4, ef 16, seleksi heuristik: recall@5 1.00, dikunjungi rata-rata 55.8
20 query, M 4, ef 16, seleksi sederhana: recall@5 0.66, dikunjungi rata-rata 54.4
N   300 (M 8, efC 32, ef 16, k 10): recall@10 1.000, dikunjungi 58.5 = 19.5% dari N, L = 2, bangun 0.0 s
N  1000 (M 8, efC 32, ef 16, k 10): recall@10 1.000, dikunjungi 72.2 = 7.2% dari N, L = 3, bangun 0.2 s
N  3000 (M 8, efC 32, ef 16, k 10): recall@10 1.000, dikunjungi 81.3 = 2.7% dari N, L = 3, bangun 0.8 s
faiss IndexHNSWFlat M 4, efSearch 1: recall@5 0.79
faiss IndexHNSWFlat M 4, efSearch 16: recall@5 1.00
faiss IndexHNSWFlat M 16, efSearch 1: recall@5 0.85
faiss IndexHNSWFlat M 16, efSearch 16: recall@5 1.00
```

## faiss_banding.py `[dijalankan]`

```bash
python code/faiss_banding.py
```

```text
tabel embedding token (180000, 384) -> basis (100000, 384) query (1000, 384)
indeks                                     recall@10  ms/query      MB bangun s
IndexFlatIP (eksak)                            1.000     0.548   153.6      0.0
IndexHNSWFlat M 32, efSearch 16                0.372     0.039   180.8     14.6
IndexHNSWFlat M 32, efSearch 64                0.840     0.219   180.8     14.6
IndexHNSWFlat M 32, efSearch 256               0.925     0.965   180.8     14.6
IndexIVFPQ nlist 1024, m 48, nprobe 1          0.339     0.054     7.6     39.2
IndexIVFPQ nlist 1024, m 48, nprobe 8          0.512     0.071     7.6     39.2
IndexIVFPQ nlist 1024, m 48, nprobe 32         0.563     0.149     7.6     39.2
IndexIVFPQ nlist 1024, m 48, nprobe 128        0.588     0.642     7.6     39.2
byte per vektor: flat 1536.0 | hnsw 1808.2 | ivfpq 75.7
```

Recall identik dengan riset R28 (24 Des 2026); waktu lebih lambat ±1,5× karena mesin dipakai 4 agent paralel
(riset: Flat 0,369 ms, HNSW efSearch 256 0,553 ms, bangun HNSW 10,3 s, IVF-PQ 28,3 s).

## retrieval_korpus.py `[dijalankan]`

```bash
python code/retrieval_korpus.py
```

```text
tiga dokumen: panjang [6, 7, 8] avgdl 7.0 idf(kucing) 0.470004
skor 'kucing kasur': [0.401835, 0.188001, 0.176646]
bm25s get_scores     : [0.401835, 0.188001, 0.176646]
rrf contoh: ['d1', 'd3', 'd4', 'd2'] [('d1', 0.032522), ('d3', 0.032266), ('d4', 0.016129), ('d2', 0.015873)]
token 'F-2.01': ['formulir', '01'] | bm25s: [['formulir', '01']]

korpus: 300 paragraf, avgdl 24.96 token; selisih maks skor BM25 dari nol vs bm25s pada 60 pertanyaan: 8.7e-07
waktu BM25 + dense + RRF untuk 60 pertanyaan: 0.32 s
       recall@1 recall@5 recall@10  MRR@10 nDCG@10   MRR@10 leksikal/semantik/campuran
BM25     0.5636   0.8864    0.9227  0.7071  0.7564   0.8827 / 0.4292 / 0.7333
dense    0.7091   0.9227    0.9773  0.8394  0.8672   0.8580 / 0.7593 / 0.9333
RRF      0.7818   0.9500    0.9727  0.8806  0.9002   0.9074 / 0.8019 / 0.9500
RRF dengan k lain (MRR@10): {1: 0.8658, 10: 0.8808, 60: 0.8806, 200: 0.8808}
q04 peringkat paragraf relevan BM25 / dense / RRF: [1, 3, 1]
q16 peringkat paragraf relevan BM25 / dense / RRF: [12, 1, 1]
q27 peringkat paragraf relevan BM25 / dense / RRF: [8, 1, 1]
q52 peringkat paragraf relevan BM25 / dense / RRF: [20, 13, 10]
k09 'Perda Nomor 5 Tahun 2023' token ['perda', 'nomor', 'tahun', '2023'] -> BM25 / dense / RRF: [1, 23, 1]
k04 'Bukit Pelita' token ['bukit', 'pelita'] -> BM25 / dense / RRF: [1, 4, 2]
k01 'F-2.01' token ['01'] -> BM25 / dense / RRF: [1, 1, 1]
cosine top-1 dense: terjawab rata-rata 0.9282, minimum 0.8512 | tak terjawab: {'q56': 0.9221, 'q57': 0.9492, 'q58': 0.9424, 'q59': 0.8819, 'q60': 0.9473}
```

## uji_retrieval.py `[dijalankan]`

```bash
python -m pytest -q code/uji_retrieval.py
```

```text
.....                                                                    [100%]
5 passed in 0.29s
```

Uji M29 yang memakai `retrieval.py` (dari folder `project/`):

```bash
python -m pytest -q tests/test_rag.py
```

```text
.......                                                                  [100%]
7 passed in 0.28s
```
