# M12 — Blok Transformer: Residual Stream, Normalisasi & FFN

```json
{
  "code": "M12",
  "slug": "blok-transformer",
  "title": "Blok Transformer: Residual Stream, Normalisasi & FFN",
  "short": "Blok Transformer",
  "part": "p3",
  "level": "Menengah–lanjut",
  "minutes": 195,
  "prereq": ["M05", "M10", "M11"],
  "wave": 2,
  "scope": "Isi satu blok selain attention: residual stream, LayerNorm dan RMSNorm, pre-LN vs post-LN, FFN (GELU sampai SwiGLU) sebagai memori key–value, embedding dan unembedding, lalu menghitung parameter dan FLOPs seluruh model dari konfigurasinya.",
  "anchors": ["s-residual-stream", "s-normalisasi", "s-ffn", "s-dropout", "s-masuk-keluar", "s-hitung-parameter", "s-tiga-keluarga", "s-blok-modern", "s-residual-2026", "s-sepanjang-kedalaman"],
  "labs": [
    { "id": "lab-blok-3d", "title": "Anatomi Satu Blok", "kind": ["3D"] },
    { "id": "lab-menara-llm-3d", "title": "Menara LLM: Peta Parameter", "kind": ["3D", "kalkulator"] },
    { "id": "lab-residual-stream", "title": "Menelusuri Residual Stream", "kind": ["2D", "aset nyata"] },
    { "id": "lab-norm", "title": "LayerNorm vs RMSNorm", "kind": ["2D"] },
    { "id": "lab-ffn-memori", "title": "FFN sebagai Memori", "kind": ["2D", "aset nyata"] },
    { "id": "lab-kalkulator-param", "title": "Kalkulator Parameter & FLOPs", "kind": ["2D", "kalkulator"] },
    { "id": "lab-swiglu", "title": "GELU vs SwiGLU", "kind": ["2D"] }
  ],
  "terms": ["Residual connection", "Residual stream", "Layer normalization", "RMSNorm", "Pre-LN", "Post-LN", "Feed-forward network", "SwiGLU", "Unembedding", "Weight tying", "Encoder-only", "Decoder-only", "d_model", "d_ff", "FLOPs"],
  "fns": ["torch.nn.LayerNorm", "torch.nn.RMSNorm", "torch.nn.TransformerEncoderLayer", "torch.utils.flop_counter.FlopCounterMode", "transformers.GPT2LMHeadModel", "transformers.PreTrainedModel.num_parameters", "safetensors.torch.load_file", "huggingface_hub.get_safetensors_metadata"],
  "assets": ["stories260k"],
  "project": ["project/llm_mini/blocks.py"],
  "videos": ["v-perjalanan-token"]
}
```

**Pertanyaan pemandu.** Selain attention, apa lagi isi satu blok, dan mengapa urutannya begitu?

Modul ini menyelesaikan gambar besar: setelahnya pembaca bisa mengambil `config.json` model apa pun, menggambar bloknya, dan menghitung parameternya sampai cocok dengan angka resmi.

## Tujuan belajar
1. Menjelaskan residual connection sebagai "residual stream": kanal tempat setiap sublayer membaca dan menulis secara aditif.
2. Menulis rumus LayerNorm dan RMSNorm, dan menjelaskan mengapa pre-LN menggantikan post-LN.
3. Menjelaskan FFN: \(d \to d_{ff} \to d\), aktivasi dari ReLU ke GELU ke SwiGLU, penyesuaian \(d_{ff}\) agar parameter setara, dan peran FFN sebagai memori key–value.
4. Menjelaskan dropout dan mengapa LLM besar sering melatih tanpa dropout.
5. Menelusuri jalur masuk (embedding token + posisi) dan jalur keluar (norm akhir, unembedding, logit), termasuk weight tying.
6. Menghitung parameter dan FLOPs per komponen untuk GPT-2 small dan satu model modern, lalu mencocokkannya dengan angka resmi.
7. Membedakan encoder-only, decoder-only, dan encoder–decoder dari sisi blok dan mask.
8. Membandingkan blok 2017 dengan blok LLM modern (pre-RMSNorm, RoPE, SwiGLU, GQA, tanpa bias).
9. Menjelaskan apa yang berubah sepanjang kedalaman dengan data dari model sungguhan.

## Outline
1. `s-residual-stream` \(x \leftarrow x + f(x)\): jalan raya gradien sekaligus kanal komunikasi. Sublayer menulis ke subruang; layer berikutnya membaca.
2. `s-normalisasi` LayerNorm vs BatchNorm; RMSNorm; post-LN vs pre-LN dan kebutuhan warmup; norm akhir; catatan QK-norm (Qwen3 per head; OLMo 2 atas seluruh proyeksi). Jebakan nama: `post_attention_layernorm` di kelas HF Llama sebenarnya norm **sebelum** FFN (pre-norm); hanya OLMo 2 dan Gemma 3 yang benar-benar menaruh norm di keluaran sublayer.
3. `s-ffn` FFN: rasio 4, GELU, SwiGLU dengan tiga matriks; \(d_{ff} = \tfrac{8}{3} d\) hanya untuk kesetaraan parameter, sedangkan config resmi memakai rasio 2,67–4 (SmolLM2 2,67; OLMo 2 dan stories260K 2,69; Qwen3 3,0; Llama-3.1 dan Mistral 3,5; Gemma 4 GeGLU 4,0; R12); neuron FFN sebagai pasangan key → value.
4. `s-dropout` Dropout pada residual, attention, dan embedding; praktik pada LLM besar.
5. `s-masuk-keluar` Embedding token dan posisi, norm akhir, `lm_head`, weight tying, logit.
6. `s-hitung-parameter` Rumus parameter dan FLOPs tiap komponen; rincian GPT-2 small; memori bobot dan aktivasi.
7. `s-tiga-keluarga` Encoder-only, decoder-only, encoder–decoder.
8. `s-blok-modern` Evolusi blok dalam empat generasi: Transformer 2017 → GPT-2 2019 → gaya Llama 2023–2025 (pre-RMSNorm, RoPE, SwiGLU atau GeGLU, GQA, tanpa bias, kadang QK-norm dan logit soft-capping) → flagship terbuka akhir 2026 (mixer urutan hibrida, MoE sangat jarang). Satu tabel yang komponennya bisa dibandingkan baris demi baris.
9. `s-residual-2026` Jalur residual yang tidak lagi polos: hyper-connections terkendala manifold (mHC), Attention Residuals, dan gated residual bercabang. Cukup gagasan, rumus inti, dan di model mana ia dipakai; ini pengetahuan paling baru dan paling mudah berubah di modul ini.
10. `s-sepanjang-kedalaman` Norma residual, kontribusi attention vs FFN, dan perubahan prediksi dari layer ke layer.

## Penurunan & hitungan wajib
- LayerNorm: \(y = \gamma \odot \frac{x - \mu}{\sqrt{\sigma^2 + \epsilon}} + \beta\); RMSNorm: \(y = \gamma \odot \frac{x}{\sqrt{\mathrm{mean}(x^2) + \epsilon}}\). Contoh angka dan sifat invarian skala.
- Parameter satu blok GPT-2: attention \(4d^2 + 4d\), FFN \(8d^2 + 5d\), dua LayerNorm \(4d\). Total model harus cocok dengan angka resmi (dicek saat riset).
- SwiGLU: \(\mathrm{FFN}(x) = W_2\,(\mathrm{SiLU}(W_1 x) \odot W_3 x)\); bukti \(d_{ff} = \tfrac{8}{3} d\) menyamakan jumlah parameter dengan FFN dua matriks rasio 4.
- FLOPs per token untuk forward: suku attention dan suku FFN.

## Lab interaktif wajib
- **`lab-blok-3d` Anatomi Satu Blok** (3D). Satu blok pre-LN digambar sebagai aliran tensor: stream → norm → attention → tambah → norm → FFN → tambah. Klik komponen untuk shape, parameter, dan rumus. Tombol post-LN/pre-LN, LayerNorm/RMSNorm, GELU/SwiGLU mengubah diagram dan hitungan. *Yang harus disadari:* stream tidak pernah diganti, hanya ditambahi.
- **`lab-menara-llm-3d` Menara LLM: Peta Parameter** (3D, kalkulator). Seluruh tumpukan layer sebuah model (preset dari konfigurasi resmi: GPT-2 small dan beberapa model modern) dengan volume tiap komponen sebanding jumlah parameternya, dihitung dari rumus. Total ditampilkan dan dibandingkan dengan angka resmi. *Yang harus disadari:* tabel embedding dan FFN mendominasi; attention bukan bagian terbesar.
- **`lab-residual-stream` Menelusuri Residual Stream** (2D, aset nyata). Pada model stories260K yang berjalan di browser: norma residual per layer per token, kontribusi langsung tiap sublayer ke logit token yang benar, dan tombol untuk mematikan satu sublayer. *Yang harus disadari:* prediksi dibangun bertahap; beberapa sublayer jauh lebih penting daripada yang lain.
- **`lab-norm` LayerNorm vs RMSNorm** (2D). Vektor yang bisa diedit melewati dua normalisasi; rata-rata dan varians sebelum–sesudah; simulasi norma gradien pada tumpukan 24 layer acak untuk pre-LN dan post-LN, diberi label "simulasi mainan": prediksi Xiong dkk. adalah gradien post-LN membesar ke arah keluaran, sedangkan pre-LN di simulasi tidak datar sempurna.
- **`lab-ffn-memori` FFN sebagai Memori** (2D, aset nyata). Pilih neuron FFN stories260K: konteks yang paling mengaktifkannya dan token yang didorongnya di ruang vocabulary. Ketik teks untuk melihat aktivasinya. Neuron pilihan wajib disertai statistik seluruh 860 neuron (median agree10 0,06 vs acak 0,0195): dengan tokenizer 512 token, neuron lapis awal hampir semuanya detektor potongan kata tunggal, dan pola kontekstual baru muncul di lapis 3–4 (R12). Titik tangkap: `mlp_pre[l]` (pre-activation gate) dan `mlp_act[l]` (sesudah perkalian gerbang). *Yang harus disadari:* neuron FFN mengenali pola di input lalu menulis arah tertentu ke stream.
- **`lab-kalkulator-param` Kalkulator Parameter & FLOPs** (2D, kalkulator). Isi V, d, L, h, \(d_{ff}\), T, jenis norm, jenis FFN, bias, tying. Keluaran: parameter per bagian, total, FLOPs per token, memori bobot per dtype. Preset model nyata.
- **`lab-swiglu` GELU vs SwiGLU** (2D). Kurva GELU dan SiLU, permukaan gating \(\mathrm{SiLU}(a) \cdot b\), dan kalkulator kesetaraan parameter.

## Gambar & diagram wajib
- G1 Tiga blok berdampingan: 2017 (post-LN), GPT-2 (pre-LN), LLM modern.
- G2 Residual stream sebagai jalan raya dengan sublayer sebagai jalan masuk dan keluar.
- G3 Kotak rumus LayerNorm dan RMSNorm.
- G4 FFN sebagai memori key–value.
- G5 Weight tying antara embedding dan unembedding.
- G6 Treemap parameter GPT-2 small.
- G7 Tiga keluarga arsitektur dan mask masing-masing.
- G8 Tabel evolusi blok 2017 → 2026.
- Video kandidat `v-perjalanan-token` (video utama kursus): perjalanan satu token menembus seluruh LLM (2–3 menit).

## Kode & fungsi wajib
- Kartu fungsi: `meta.fns`.
- Kode pendamping: `code/blok_transformer.py` (blok pre-LN dari nol; keluarannya dicocokkan dengan implementasi acuan), `code/hitung_parameter.py` (rumus vs jumlah nyata untuk GPT-2 small dan dua konfigurasi modern; dijalankan), `code/residual_stream_stories.py` (inferensi CPU stories260K: norma dan kontribusi logit).
- Proyek benang merah: `project/llm_mini/blocks.py` (`RMSNorm`, `MLP`, `SwiGLU`, `Block`).

## Aset nyata & tool eksternal
- `stories260k`: bobot lengkap dan tokenizer (dipakai bersama M04, M13, dan modul lanjutan).
- Tool yang ditautkan: LLM Visualization, Transformer Explainer, Netron (untuk melihat graf blok).

## Deliverable riset
1. Rumus persis LayerNorm dan RMSNorm seperti di PyTorch dan di implementasi model terbuka populer (letak \(\epsilon\)); vektor uji.
2. Rincian parameter GPT-2 small per tensor dari bobot resmi (tanpa mengunduh bobot penuh bila metadata safetensors cukup) dan minimal tiga model modern dari konfigurasi resmi; total harus cocok **persis** dengan angka resmi. Petunjuk pramuka S2 §3C: GPT-2 small punya 124.439.808 parameter, tetapi metadata safetensors melaporkan 137.022.720 karena ikut menghitung 12 buffer causal mask; jadikan selisih ini jebakan edukatif di `lab-kalkulator-param`. Paper GPT-2 sendiri menulis "117M"; README resmi `openai/gpt-2` mengakui angka itu keliru, jadi halaman yang menyebut 117M wajib memberi catatan. Rumus per layer gaya Llama dan daftar model yang hitungannya sudah cocok juga ada di sana.
8. Varian jalur residual 2026 (mHC, Attention Residuals, gated residual): sumber primer, rumus inti, field konfigurasi terkait, dan apa yang benar-benar diklaim penulisnya. Yang tidak bisa dibaca dari sumber primer ditulis sebagai belum terverifikasi.
3. Bukti dan sumber pre-LN vs post-LN (Xiong dkk. 2020; Wang dkk. 2019).
4. Definisi SwiGLU dan model mana yang memakainya (dari konfigurasi); status weight tying per model.
5. **stories260K**: berkas dan lisensi di repositori resminya, konfigurasi persis, format biner, tokenizer; resep paritas PyTorch ↔ JavaScript dengan vektor uji logit untuk tiga prompt. Artefak praterhitung: aktivasi teratas untuk 24 neuron FFN dan atribusi logit langsung per sublayer.
6. Pengukuran norma residual per layer pada stories260K dan GPT-2 small.
7. Sumber untuk praktik dropout pada LLM besar dan untuk FFN sebagai memori key–value, termasuk kritik terhadap "knowledge neuron".

## Paper & sumber kunci
- Vaswani dkk. (2017); He dkk. (2016) residual learning.
- Ba, Kiros & Hinton (2016) LayerNorm; Zhang & Sennrich (2019) RMSNorm.
- Xiong dkk. (2020), *On Layer Normalization in the Transformer Architecture*.
- Shazeer (2020), *GLU Variants Improve Transformer*; Hendrycks & Gimpel (2016).
- Press & Wolf (2017) weight tying.
- Geva dkk. (2021; 2022) tentang FFN.
- Elhage dkk. (2021) untuk kerangka residual stream; Touvron dkk. (2023) LLaMA untuk blok modern; Radford dkk. (2019) GPT-2.

## Miskonsepsi wajib dibahas
- "Attention mengerjakan hampir semuanya."
- "LayerNorm sama dengan BatchNorm."
- "Residual connection hanya trik agar training stabil."
- "Tiap layer mengolah lalu menyerahkan hasil sepenuhnya ke layer berikutnya."
- "Weight tying selalu dipakai."

## Batas cakupan
- Isi attention: M10. Posisi: M11. Kode model lengkap dan training: M13. MoE sebagai pengganti FFN: M19.
- Varian efisiensi: M17. Metode interpretability: M41–M42. Kuantisasi: M38.
