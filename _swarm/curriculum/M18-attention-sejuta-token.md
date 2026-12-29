# M18 — Attention untuk Konteks Sejuta Token: Sparse, Linear & Compressed

```json
{
  "code": "M18",
  "slug": "attention-sejuta-token",
  "title": "Attention untuk Konteks Sejuta Token: Sparse, Linear & Compressed",
  "short": "Attention konteks sejuta token",
  "part": "p4",
  "level": "Lanjut",
  "minutes": 180,
  "prereq": ["M17"],
  "wave": 3,
  "scope": "Mixer urutan yang dipakai flagship terbuka 2026 untuk konteks sejuta token: attention jarang dengan indexer, KV terkompresi, dan linear attention berbasis delta rule yang dipasang hibrida dengan attention penuh. Apa gagasannya, apa yang diklaim, dan apa batasnya.",
  "anchors": ["s-kenapa-sejuta", "s-sparse-indexed", "s-compressed", "s-linear-delta", "s-hibrida", "s-pola-layer", "s-biaya-nyata", "s-batas-klaim"],
  "labs": [
    { "id": "lab-pola-sparsity-3d", "title": "Pola Attention: Penuh, Jarang, Terkompresi", "kind": ["3D"] },
    { "id": "lab-indexer", "title": "Indexer Memilih Blok", "kind": ["2D", "simulasi"] },
    { "id": "lab-linear-attention", "title": "Linear Attention sebagai Memori Berukuran Tetap", "kind": ["2D", "simulasi"] },
    { "id": "lab-peta-layer", "title": "Peta Jenis Layer dari Konfigurasi", "kind": ["2D", "aset nyata"] },
    { "id": "lab-biaya-sejuta", "title": "Biaya Sejuta Token", "kind": ["2D", "kalkulator"] }
  ],
  "terms": ["Sparse attention", "Indexed attention", "Indexer", "Compressed attention", "Linear attention", "Delta rule", "Gated DeltaNet", "State berukuran tetap", "Mixer urutan hibrida", "Kompresi KV"],
  "fns": ["transformers.AutoConfig.for_model", "transformers.AutoModelForCausalLM.from_config", "transformers.models.qwen3_5.modeling_qwen3_5.torch_recurrent_gated_delta_rule", "transformers.models.qwen3_5.modeling_qwen3_5.torch_chunk_gated_delta_rule", "torch.linalg.solve_triangular", "torch.cumsum", "torch.nn.functional.softplus"],
  "assets": ["konfig-model"],
  "project": ["project/llm_mini/linear_attention.py"],
  "videos": ["v-attention-jarang"]
}
```

**Pertanyaan pemandu.** Attention penuh atas sejuta token berarti 10¹² pasangan per layer. Bagaimana model 2026 menghindarinya tanpa kehilangan kemampuan?

Catatan penting untuk semua agent: ini wilayah paling baru dan paling cepat berubah di kursus. Nama teknik berganti dalam hitungan bulan, dan sebagian sumbernya baru berupa laporan teknis vendor. Modul ini mengajarkan **tiga gagasan yang tahan lama** (pilih sebagian, mampatkan, ganti dengan state berukuran tetap) dan memperlakukan nama-nama model sebagai contoh bertanggal.

## Tujuan belajar
1. Menjelaskan mengapa konteks sejuta token memaksa perubahan mixer urutan, dengan hitungan memori dan komputasi.
2. Menjelaskan attention jarang dengan indexer: skor murah memilih top-k blok atau token, lalu attention penuh hanya atas yang terpilih.
3. Menjelaskan attention terkompresi: key dan value dimampatkan beberapa kali lipat sebelum dicari.
4. Menjelaskan linear attention berbasis delta rule sebagai RNN berstate matriks: aturan update, gating, kapasitas, dan interferensi.
5. Menjelaskan mengapa layer linear dipasang berselang dengan attention penuh (pola hibrida) dan membaca pola itu dari konfigurasi.
6. Menghitung biaya per skema dan membaca klaim efisiensi vendor dengan kritis.
7. Menyebut apa yang belum dibuktikan pihak independen.

## Outline
1. `s-kenapa-sejuta` Hitungan biaya attention penuh pada 10⁴, 10⁵, 10⁶ token; untuk apa konteks sepanjang itu dipakai.
2. `s-sparse-indexed` Attention jarang: indexer, pemilihan top-k per blok atau per grup, apa yang dilatih dan bagaimana.
3. `s-compressed` Attention terkompresi: pemampatan KV dengan rasio kecil lalu pemilihan, dan rasio besar lalu attention padat; layer berselang. CSA memilih top-k **entri terkompresi**, masing-masing merangkum 4 token dengan jendela bertumpuk, bukan "top-k blok" seperti tulisan pramuka S2 (R18, dicek ke paper dan kode transformers).
4. `s-linear-delta` Linear attention: dari attention sebagai memori asosiatif ke delta rule dan gating; hubungannya dengan state-space model.
5. `s-hibrida` Pola hibrida tiga banding satu; peran layer attention penuh yang tersisa.
6. `s-pola-layer` Membaca `layer_types` dan field sejenis dari konfigurasi beberapa model.
7. `s-biaya-nyata` Biaya memori dan komputasi per skema; klaim vendor ditulis sebagai klaim.
8. `s-batas-klaim` Apa yang sudah dan belum diverifikasi pihak ketiga; pertanyaan terbuka.

## Penurunan & hitungan wajib
- Jumlah pasangan dan memori matriks attention untuk tiga panjang konteks.
- Biaya attention jarang: \(T \times k \times B\) dibanding \(T^2\), untuk ukuran blok B dan k blok terpilih.
- Delta rule: \(S_t = S_{t-1}(I - \beta_t k_t k_t^\top) + \beta_t v_t k_t^\top\); keluaran \(o_t = S_t q_t\). Contoh angka menyimpan dua pasangan lalu mengambilnya kembali.
- Kapasitas: state \(d \times d\) menyimpan paling banyak sekitar d pasangan key **ortogonal** tanpa interferensi. Ini tidak berarti "N ≤ d aman": dengan key acak interferensi sudah mulai pada N = 2, dan delta rule dengan β = 1 pada key acak justru mengenali lebih sedikit pasangan daripada linear attention polos (N = 32: 0,44 vs 0,69; R18).

## Lab interaktif wajib
- **`lab-pola-sparsity-3d` Pola Attention: Penuh, Jarang, Terkompresi** (3D). Matriks attention sebagai permukaan balok di ruang 3D untuk empat skema: penuh, jendela geser, top-k blok, dan terkompresi. Slider panjang konteks; readout jumlah pasangan yang benar-benar dihitung. *Yang harus disadari:* semua skema membuang sebagian besar pasangan; bedanya pada cara memilih yang dipertahankan.
- **`lab-indexer` Indexer Memilih Blok** (2D, simulasi). Tugas pencarian sintetis: jawaban tersembunyi di salah satu blok jauh. Indexer memberi skor per blok, k blok terpilih, attention penuh berjalan di dalamnya. Bandingkan keluaran dengan attention penuh untuk berbagai k dan ukuran blok. Default B = 64, k = 4 (6,25% konteks); preset konfigurasi nyata ditampilkan bersama rasio kB/T, karena pada T yang layak di browser (≤ 4.096) anggaran nyata 2.048 key berarti 50% konteks, jadi tidak jarang lagi (R18). *Yang harus disadari:* selama indexer menemukan blok yang benar, hasilnya hampir sama dengan biaya jauh lebih kecil; bila meleset, informasinya hilang.
- **`lab-linear-attention` Linear Attention sebagai Memori Berukuran Tetap** (2D, simulasi). Simpan pasangan key–value satu per satu ke state matriks dengan delta rule; ambil kembali; lihat error tumbuh saat jumlah pasangan melewati kapasitas, dan efek gating. Ada mode key ortogonal (batas d terlihat jelas) dan mode key acak (interferensi sejak awal). Dibandingkan dengan attention softmax yang menyimpan semuanya. *Yang harus disadari:* memori tetap berarti kapasitas terbatas; karena itu layer linear tidak berdiri sendiri.
- **`lab-peta-layer` Peta Jenis Layer dari Konfigurasi** (2D, aset nyata). Pita berwarna per layer untuk beberapa model nyata, dibaca dari konfigurasi resmi: lokal banding global, linear banding attention, rasio kompresi. Arahkan kursor untuk arti tiap jenis. *Yang harus disadari:* model 2026 adalah susunan beberapa jenis layer, bukan tumpukan blok yang seragam.
- **`lab-biaya-sejuta` Biaya Sejuta Token** (2D, kalkulator). Memori cache dan komputasi per token untuk tiap skema pada panjang konteks yang dipilih. Klaim efisiensi vendor ditampilkan terpisah dengan sumber dan tanggal.

## Gambar & diagram wajib
- G1 Tiga gagasan: pilih sebagian, mampatkan, ganti dengan state.
- G2 Indexer dan attention atas blok terpilih.
- G3 Attention terkompresi dua tingkat.
- G4 Delta rule sebagai tulis–hapus pada memori asosiatif.
- G5 Pola hibrida tiga banding satu.
- G6 Garis waktu teknik 2025–2026 dengan sumber.
- Video kandidat `v-attention-jarang`: dari attention penuh ke indexer + blok terpilih (90 detik).

## Kode & fungsi wajib
- Kartu fungsi: `meta.fns` (pola "model mini acak dari konfigurasi" untuk introspeksi arsitektur modern tanpa mengunduh bobot).
- Proyek benang merah (pemilik): `project/llm_mini/linear_attention.py` (layer delta rule bergating versi rekuren; uji kesetaraan dengan bentuk paralelnya pada sekuens pendek; smoke test).
- Kode pendamping: `code/sparse_attention_mini.py` (indexer + top-k blok; dijalankan pada tugas sintetis), `code/delta_rule.py` (dijalankan), `code/introspeksi_arsitektur.py` (membuat model mini acak dari beberapa konfigurasi modern dan mencetak jenis layernya; label campuran: `[introspeksi]` untuk bagian config resmi, `[dijalankan]` untuk forward model mini bobot acak, yang bukan training).

## Aset nyata & tool eksternal
- `konfig-model`: konfigurasi resmi model yang memakai skema ini.

## Deliverable riset
1. Untuk tiap teknik (attention jarang dengan indexer, attention terkompresi, linear attention delta rule dan variannya): sumber primer, tanggal, definisi matematis yang bisa diturunkan dari sumber itu, model pemakai, dan field konfigurasi terkait. Titik awal: pramuka S2 §1 dan §3B, S1 §2. Yang hanya terbaca dari blog pihak ketiga ditandai.
2. Rumus delta rule dan gating dari paper aslinya; vektor uji simpan–ambil; uji kesetaraan bentuk rekuren dan paralel.
3. Konfigurasi resmi minimal enam model dengan pola layernya (sidecar JSON) dan arti tiap field; field yang artinya belum jelas masuk §15.
4. Klaim efisiensi vendor dengan kutipan persis, kondisi, dan tanggal; bedakan dari pengukuran pihak ketiga bila ada.
5. Spesifikasi tugas sintetis untuk `lab-indexer` dan `lab-linear-attention` dengan vektor uji.
6. Bukti dan kritik tentang kualitas linear attention dibanding attention penuh pada perbandingan yang adil.
7. Survei terbaru tentang evolusi attention (kandidat di S2 §1) sebagai bacaan lanjut.

## Paper & sumber kunci
- Yang, Kautz & Hatamizadeh (2024), Gated DeltaNet.
- Laporan teknis model 2025–2026 yang memperkenalkan attention jarang, terkompresi, dan linear attention (daftar dan ID di pramuka S2 §1; dibuka ulang).
- Katharopoulos dkk. (2020), linear transformers; Schlag, Irie & Schmidhuber (2021) tentang delta rule dan fast weights.
- Gu & Dao (2023), Mamba, sebagai kerabat dekat.
- Raschka, *The Big LLM Architecture Comparison* dan galeri arsitektur (sumber sekunder untuk peta).

## Miskonsepsi wajib dibahas
- "Konteks sejuta token berarti model memperhatikan semua token."
- "Linear attention adalah attention yang dipercepat." Ia mekanisme memori berbeda dengan kapasitas terbatas.
- "Kalau vendor bilang 27% biaya, pasti berlaku di semua beban kerja." Kutipan vendor yang persis adalah "27% of single-token inference FLOPs" (FLOPs setara FP8, pada konteks 1 juta, dibanding V3.2), bukan biaya; pada konteks 4K rasionya sekitar 0,96 (R18).- "Transformer murni masih merupakan arsitektur semua LLM terbaik."

## Batas cakupan
- KV cache, GQA, MLA, FlashAttention: M17. State-space model dan arsitektur non-attention lain: M21. Pengelolaan isi konteks (compaction, caching): M27. Serving konteks panjang: M39.
