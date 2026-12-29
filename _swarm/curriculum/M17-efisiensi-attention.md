# M17 — Efisiensi Attention: KV Cache, GQA, MLA & FlashAttention

```json
{
  "code": "M17",
  "slug": "efisiensi-attention",
  "title": "Efisiensi Attention: KV Cache, GQA, MLA & FlashAttention",
  "short": "Efisiensi attention",
  "part": "p4",
  "level": "Menengah–lanjut",
  "minutes": 165,
  "prereq": ["M12", "M13"],
  "wave": 3,
  "scope": "Teknik 2019–2025 yang membuat attention penuh tetap terjangkau: matematika memori KV cache, MQA dan GQA, MLA (KV laten low-rank), FlashAttention, sliding window lokal–global, dan attention sink. Dasar untuk memahami attention konteks sejuta token.",
  "anchors": ["s-biaya-attention", "s-kv-cache-memori", "s-mqa-gqa", "s-mla", "s-flash", "s-sliding-window", "s-attention-sink", "s-tak-diadopsi"],
  "labs": [
    { "id": "lab-kalkulator-kv", "title": "Kalkulator KV Cache", "kind": ["2D", "kalkulator"] },
    { "id": "lab-gqa-3d", "title": "MHA → GQA → MQA", "kind": ["3D"] },
    { "id": "lab-mla", "title": "KV Laten Low-rank", "kind": ["2D", "aset nyata"] },
    { "id": "lab-sliding-window", "title": "Jendela Lokal & Layer Global", "kind": ["2D"] },
    { "id": "lab-flash", "title": "Hasil Sama, Urutan Hitung Beda", "kind": ["2D", "simulasi"] },
    { "id": "lab-attention-sink", "title": "Ke Mana Attention Dibuang", "kind": ["2D", "aset nyata"] }
  ],
  "terms": ["Multi-query attention", "Grouped-query attention", "Multi-head latent attention", "FlashAttention", "Sliding-window attention", "Attention sink", "KV head", "Bandwidth memori"],
  "fns": ["transformers.DynamicCache", "transformers.StaticCache", "torch.nn.attention.sdpa_kernel", "transformers.LlamaConfig", "transformers.LlamaForCausalLM", "torch.Tensor.repeat_interleave"],
  "assets": ["stories260k", "gpt2-attn", "nanowhale-artefak", "konfig-model"],
  "project": ["project/llm_mini/attention_variants.py"],
  "videos": ["v-kv-cache"]
}
```

**Pertanyaan pemandu.** Attention berbiaya kuadratik dan KV cache memakan memori. Bagaimana model 2019–2025 tetap bisa melayani konteks seratus ribu token?

## Tujuan belajar
1. Menghitung memori KV cache dari konfigurasi model: layer × KV head × dimensi head × panjang konteks × byte.
2. Menjelaskan MQA dan GQA: query tetap banyak, key dan value dibagi; menghitung penghematannya.
3. Menjelaskan MLA: key dan value disimpan sebagai vektor laten berdimensi rendah; mengapa posisi (RoPE) perlu diperlakukan terpisah.
4. Menjelaskan FlashAttention sebagai pengaturan ulang urutan hitung yang hasilnya identik tetapi tidak pernah menyimpan matriks T × T penuh.
5. Menjelaskan pola layer lokal–global (sliding window berselang attention penuh) dan pengaruhnya pada jangkauan dan cache.
6. Menjelaskan attention sink dan mengapa beberapa model memberinya parameter khusus.
7. Menyebut varian yang diusulkan tetapi tidak terlihat di konfigurasi model besar, dan apa arti "tidak terlihat" itu.

## Outline
1. `s-biaya-attention` Dua biaya: komputasi \(O(T^2)\) dan memori KV cache \(O(T)\) per layer. Mengapa inferensi sering dibatasi lebar pita memori, bukan FLOPs.
2. `s-kv-cache-memori` Rumus memori KV cache dan angka untuk model nyata.
3. `s-mqa-gqa` MQA (1 KV head) dan GQA (beberapa KV head); `num_key_value_heads` di konfigurasi; dampak kualitas menurut paper.
4. `s-mla` MLA: proyeksi ke laten, penyimpanan laten, rekonstruksi; pemisahan bagian posisi; penghematan terukur.
5. `s-flash` FlashAttention: pemrosesan per blok dan softmax daring; mengapa lebih cepat walau FLOPs sama.
6. `s-sliding-window` Jendela lokal, pola berselang, dan jangkauan efektif setelah banyak layer.
7. `s-attention-sink` Attention sink: fenomena, penjelasan, dan penerapannya.
8. `s-tak-diadopsi` Kotak ringkas: varian yang tidak terlihat di konfigurasi flagship, dengan kehati-hatian menyimpulkan.

## Penurunan & hitungan wajib
- KV cache per token (bf16) = \(2 \times L \times n_{kv} \times d_{head} \times 2\) byte untuk attention penuh MHA/GQA/MQA; contoh dari konfigurasi resmi, termasuk satu model 8B pada 131.072 token. Varian yang wajib ada (R17): MLA \((d_c + d_R) \cdot L\); layer berjendela \(\min(T, W)\); layer global Gemma 4 (`num_global_key_value_heads`, `global_head_dim`); layer yang berbagi KV (0 byte). Contoh jebakan: "MHA setara" DeepSeek-V3 = 4,77 MiB per token karena \(d_{qk} = 192\) (128 + 64), bukan 128.
- Perbandingan MHA, GQA, dan MQA untuk model yang sama.
- MLA: ukuran laten per token dibanding K dan V penuh.
- Softmax daring: memperbarui maksimum dan penyebut per blok, dengan contoh angka dua blok.
- Jangkauan efektif setelah L layer berjendela W.

## Lab interaktif wajib
- **`lab-kalkulator-kv` Kalkulator KV Cache** (2D, kalkulator). Pilih model (preset dari konfigurasi resmi) dan panjang konteks; lab menampilkan memori cache untuk MHA, GQA, MLA, dan pola sliding window, per dtype. *Yang harus disadari:* pada konteks panjang, cache bisa lebih besar daripada bobot model.
- **`lab-gqa-3d` MHA → GQA → MQA** (3D). Tensor query, key, dan value per head digambar sebagai balok; slider jumlah KV head menggabungkan balok key dan value. Contoh nyata: model 260 ribu parameter memakai 8 head query dan 4 head key-value. *Yang harus disadari:* yang dibagi hanya K dan V, sehingga cache menyusut tanpa mengurangi jumlah pola attention.
- **`lab-mla` KV Laten Low-rank** (2D, aset nyata). Matriks key dan value dari model kecil sungguhan dimampatkan ke rank yang bisa diatur; lab menampilkan error rekonstruksi, perubahan keluaran attention, dan memori. Sumbernya K/V stories260K (titik tangkap `q[l]`, `k_pre[l]`, `k[l]`, `v[l]` di `LM`; bila belum ada, builder menghitungnya dari `resid_pre` dan bobot) dan K (= V) dari aset `nanowhale-artefak`. Halaman jujur menyebut bahwa ini kompresi low-rank **sesudah** training, sedangkan MLA sungguhan melatih proyeksi laten sejak awal, dan bahwa nanowhale-100m sendiri bukan MLA. *Yang harus disadari:* key dan value nyata jauh dari acak, sehingga bisa disimpan lebih ringkas.
- **`lab-sliding-window` Jendela Lokal & Layer Global** (2D). Atur lebar jendela dan pola berselang (preset dari konfigurasi nyata: lima lokal satu global; satu banding satu). Lab menggambar siapa bisa melihat siapa setelah beberapa layer dan ukuran cache.
- **`lab-flash` Hasil Sama, Urutan Hitung Beda** (2D, simulasi). Attention naif vs per blok pada matriks kecil: puncak memori dan hasil yang identik sampai pembulatan. *Yang harus disadari:* FlashAttention bukan pendekatan; ia menghitung hal yang sama dengan cara yang ramah memori.
- **`lab-attention-sink` Ke Mana Attention Dibuang** (2D, aset nyata). Porsi attention ke token pertama per layer dan head pada GPT-2 sungguhan. *Yang harus disadari:* banyak head "memarkir" attention di satu token saat tidak ada yang perlu dicari.

## Gambar & diagram wajib
- G1 Dua biaya attention dan teknik yang menyerang masing-masing.
- G2 MHA, GQA, dan MQA berdampingan.
- G3 MLA: jalur laten dan jalur posisi.
- G4 FlashAttention: pemrosesan per blok.
- G5 Pola layer lokal–global beberapa model.
- G6 Attention sink pada peta attention nyata.
- Video kandidat `v-kv-cache`: KV cache dan GQA dalam 90 detik.

## Kode & fungsi wajib
- Kartu fungsi: `meta.fns`, ditambah kartu `kind: 'config'` untuk `num_key_value_heads` dan `sliding_window`.
- Proyek benang merah (pemilik): `project/llm_mini/attention_variants.py` (GQA, MQA, sliding window sebagai opsi `CausalSelfAttention`; uji: GQA dengan KV head = head sama dengan MHA).
- Kode pendamping: `code/kv_cache_hitung.py` (rumus vs ukuran tensor cache nyata pada model mini; dijalankan), `code/mla_lowrank.py` (SVD key dan value model kecil; dijalankan), `code/flash_blok.py` (softmax daring per blok = softmax biasa; dijalankan).

## Aset nyata & tool eksternal
- `konfig-model`: kumpulan konfigurasi resmi untuk preset (dipakai bersama M12, M18, M19, M20). `nanowhale-artefak`: artefak inferensi dari `HuggingFaceTB/nanowhale-100m` (Apache-2.0), miniatur gaya DeepSeek-V4 yang **bukan** MLA laten (1 KV head dengan K = V, proyeksi Q/O low-rank; R17). Aset dibuat orchestrator dengan forward tulis-ulang R19, tanpa `trust_remote_code` (FOUNDATION-SPEC §5).

## Deliverable riset
1. Rumus KV cache dicek dengan mengukur tensor cache nyata; tabel per model dari konfigurasi resmi (S2 §3C sebagai titik awal, dihitung ulang).
2. MQA, GQA, MLA dari paper asli: definisi, klaim kualitas, penghematan; nilai konfigurasi MLA beberapa model.
3. Algoritma FlashAttention (softmax daring) dengan vektor uji; status backend attention di PyTorch terpasang.
4. Pola sliding window dari konfigurasi resmi minimal empat model (S2 §1 dan §3).
5. Attention sink: sumber primer, pengukuran pada aset `gpt2-attn`, dan cara satu model terbuka menerapkannya sebagai parameter.
6. Resep artefak `nanowhale-artefak`: apa yang diekstrak dengan inferensi CPU, ukuran unduhan dan ukuran artefak.
7. Daftar "tidak terlihat di konfigurasi flagship" beserta batas kesimpulannya.

## Paper & sumber kunci
- Shazeer (2019), MQA; Ainslie dkk. (2023), GQA.
- DeepSeek-AI (2024), DeepSeek-V2 (MLA).
- Dao dkk. (2022), FlashAttention.
- Beltagy dkk. (2020) Longformer; Jiang dkk. (2023) Mistral 7B.
- Xiao dkk. (2023), attention sink.
- Video kandidat (S4 §5b): *The KV Cache* (Efficient NLP), *LLaMA explained* (Umar Jamil), *How DeepSeek Rewrote the Transformer* (Welch Labs).

## Miskonsepsi wajib dibahas
- "GQA mengurangi jumlah head attention."
- "FlashAttention adalah attention pendekatan."
- "KV cache kecil dibanding bobot model."
- "Sliding window membuat model buta terhadap token jauh." Layer global dan kedalaman memperluas jangkauan.

## Batas cakupan
- Dasar KV cache dan generasi: M13. Attention jarang, linear, dan terkompresi untuk sejuta token: M18. Serving dan paged KV: M39. Kuantisasi cache: M38.
