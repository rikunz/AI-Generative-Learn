# M13 — GPT dari Nol: Model, Training Loop & Sampling

```json
{
  "code": "M13",
  "slug": "gpt-dari-nol",
  "title": "GPT dari Nol: Model, Training Loop & Sampling",
  "short": "GPT dari nol",
  "part": "p3",
  "level": "Menengah–lanjut",
  "minutes": 210,
  "prereq": ["M06", "M12"],
  "wave": 2,
  "scope": "Merakit GPT lengkap dalam beberapa ratus baris: konfigurasi, model, penyiapan data, training loop beranotasi (kode saja, tidak dilatih), generasi dengan KV cache, memuat bobot GPT-2, dan menelusuri setiap tensor model 260 ribu parameter yang berjalan di browser.",
  "anchors": ["s-rakit-model", "s-data-batch", "s-training-loop", "s-sanity-check", "s-hasil-publik", "s-generasi", "s-kv-cache", "s-muat-gpt2", "s-telusur", "s-repo-acuan"],
  "labs": [
    { "id": "lab-telusur-token-3d", "title": "Menelusuri Satu Token Menembus Model", "kind": ["3D", "aset nyata"] },
    { "id": "lab-pembangkit-teks", "title": "Pembangkit Teks 260K", "kind": ["2D", "aset nyata"] },
    { "id": "lab-batch-target", "title": "Dari Teks ke Batch (x, y)", "kind": ["2D"] },
    { "id": "lab-shape-tracer", "title": "Shape Tracer Baris demi Baris", "kind": ["2D", "kalkulator"] },
    { "id": "lab-anatomi-training", "title": "Anatomi Jadwal Training", "kind": ["2D", "kalkulator"] },
    { "id": "lab-kv-cache", "title": "KV Cache: Jangan Hitung Ulang", "kind": ["2D", "aset nyata"] },
    { "id": "lab-gpt-mainan-live", "title": "GPT Mainan Belajar", "kind": ["2D", "training live"] }
  ],
  "terms": ["GPT", "Context window", "Block size", "nanoGPT", "KV cache", "Checkpoint", "Gradient accumulation", "Generasi autoregresif", "Scaled residual init", "TinyStories", "Smoke test"],
  "fns": ["torch.nn.ModuleList", "torch.nn.ModuleDict", "torch.amp.autocast", "torch.compile", "numpy.memmap", "torch.save", "torch.load", "torch.inference_mode", "transformers.GPT2LMHeadModel.from_pretrained", "torch.set_float32_matmul_precision"],
  "assets": ["stories260k"],
  "project": ["project/llm_mini/model.py", "project/llm_mini/train.py", "project/llm_mini/sample.py", "project/llm_mini/prepare_mini.py", "project/tests/test_smoke_pretrain.py"],
  "videos": ["v-training-loop"]
}
```

**Pertanyaan pemandu.** Bisakah kita menulis seluruh GPT dalam ±300 baris dan mengerti setiap barisnya?

Modul puncak gelombang 2. Sesuai permintaan pemilik kursus, langkah training **ditulis lengkap dan dijelaskan baris demi baris, tetapi tidak dijalankan sebagai training**. Kode dibuktikan benar dengan tiga cara: smoke test beberapa detik pada konfigurasi mini, kecocokan logit dengan GPT-2 resmi, dan paritas dengan model 260 ribu parameter yang berjalan di browser.

## Tujuan belajar
1. Merakit model dari komponen M10–M12: konfigurasi, embedding, tumpukan blok, norm akhir, `lm_head`, inisialisasi, weight tying; `forward` mengembalikan `(logits, loss)`.
2. Menyiapkan data: teks → token ID → berkas biner; mengambil batch `(x, y)` dengan y bergeser satu; menjelaskan mengapa satu sekuens sepanjang T memberi T contoh.
3. Membaca training loop produksi mini baris demi baris: kelompok parameter dengan dan tanpa weight decay, warmup + cosine, gradient accumulation, clipping, autocast, evaluasi, checkpoint, logging.
4. Menjalankan pemeriksaan kewarasan: loss awal ≈ \(\ln V\), overfit satu batch, loss smoke test turun.
5. Membaca hasil training yang dipublikasikan (angka dari repositori acuan, dengan tanggal dan perangkat keras).
6. Menulis loop generasi autoregresif dengan pemotongan konteks, temperature, dan top-k.
7. Mengimplementasikan KV cache dan membuktikan keluarannya identik dengan versi tanpa cache.
8. Memuat bobot GPT-2 resmi ke kelas buatan sendiri dan mencocokkan logitnya.
9. Menelusuri setiap tensor pada model kecil sungguhan untuk satu token.
10. Memilih implementasi acuan yang tepat untuk belajar lebih lanjut.

## Outline
1. `s-rakit-model` Konfigurasi dan kelas model. **Satu kelas, dua preset**: gaya GPT-2 (embedding posisi terlatih, LayerNorm, GELU) dan gaya Llama (RoPE, RMSNorm, SwiGLU, GQA). Preset kedua diperlukan untuk memuat model 260 ribu parameter, dan memperlihatkan bahwa "memodernkan" GPT-2 hanya mengganti empat komponen. Inisialisasi (simpangan baku 0,02 dan skala residual). Menelusuri shape dari ID sampai logit.
2. `s-data-batch` Dari teks ke `train.bin`/`val.bin`; `get_batch`; target bergeser; teacher forcing paralel.
3. `s-training-loop` Training loop lengkap beranotasi. Setiap blok kode diberi label tingkat verifikasinya.
4. `s-sanity-check` Pemeriksaan kewarasan dan smoke test: apa yang dibuktikan dan apa yang tidak.
5. `s-hasil-publik` Seperti apa training sungguhan: kurva dan angka dari repositori acuan, biaya, lama.
6. `s-generasi` Loop generasi: konteks dipotong, logit terakhir, sampling. Model tidak punya ingatan di luar konteks.
7. `s-kv-cache` KV cache: apa yang disimpan, penghematan operasi, biaya memori.
8. `s-muat-gpt2` Memuat GPT-2 resmi: pemetaan nama bobot, jebakan transpose pada layer `Conv1D`, melewati 12 buffer `h.N.attn.bias` (sebab angka 137.022.720), pencocokan logit. Untuk stories260K: buang awalan `_orig_mod.` dan abaikan `output.weight` duplikat.
9. `s-telusur` Model 260 ribu parameter di browser: setiap tensor bisa diklik.
10. `s-repo-acuan` Peta implementasi acuan (minGPT, nanoGPT, nanochat, llm.c, buku Raschka, tugas CS336) dan apa yang berubah saat skala naik (jembatan ke M16–M20). Keputusan R13: kode kursus bergaya nanoGPT (preset GPT-2) ditambah `model.py` llama2.c (preset Llama). nanochat dipin di commit `92d63d4` sebagai acuan tahapan dan angka, bukan tulang punggung kode, karena `gpt.py`-nya penuh trik speedrun (value embedding, softcap, QK-norm, ReLU², Muon, dan lain-lain). microgpt menjadi contoh "seluruh algoritma dalam satu berkas".

## Penurunan & hitungan wajib
- Jumlah parameter konfigurasi mini kursus (`mini`: V 88, T 32, L 2, H 2, d 32 = 29.312; `smoke`: d 16, T 16 = 8.256; FOUNDATION-SPEC §3.4) dan stories260K dari rumus M12.
- Loss awal yang diharapkan = \(\ln V\) untuk V kursus.
- Jumlah operasi attention saat membangkitkan N token: tanpa cache \(\propto \sum_{t=1}^{N} t^2\), dengan cache \(\propto \sum_{t=1}^{N} t\).
- Token yang diproses per langkah = batch × panjang konteks × langkah akumulasi; total token training dan jumlah epoch.

## Lab interaktif wajib
- **`lab-telusur-token-3d` Menelusuri Satu Token Menembus Model** (3D, aset nyata). Lab utama kursus. Model stories260K berjalan di browser. Ketik prompt; setiap tahap forward digambar di ruang 3D: embedding, lima blok (pola attention, aktivasi FFN, residual), norm akhir, logit, sampling. Setiap tensor bisa diklik untuk melihat nilainya. Mode langkah demi langkah dan mode berjalan. *Yang harus disadari:* tidak ada langkah tersembunyi; seluruh "kecerdasan" adalah rangkaian perkalian matriks yang bisa diikuti.
- **`lab-pembangkit-teks` Pembangkit Teks 260K** (2D, aset nyata). Generator dengan temperature, top-k, dan seed. Menampilkan sepuluh token teratas beserta probabilitasnya di tiap langkah dan kecepatan token per detik.
- **`lab-batch-target` Dari Teks ke Batch (x, y)** (2D). Teks → ID → jendela acak → matriks x dan y. Sorot satu baris untuk melihat T pasangan konteks → target yang dikandungnya.
- **`lab-shape-tracer` Shape Tracer Baris demi Baris** (2D, kalkulator). Kode `forward` ditampilkan; pilih konfigurasi (GPT-2 small, stories260K, mini kursus, atau isi sendiri). Setiap baris yang disorot menampilkan shape dan jumlah parameter terkait.
- **`lab-anatomi-training` Anatomi Jadwal Training** (2D, kalkulator). Bukan training. Dari batch, panjang konteks, akumulasi, jumlah langkah, dan throughput bersumber, lab menghitung kurva learning rate, token yang dilihat, jumlah epoch, serta perkiraan durasi dan biaya.
- **`lab-kv-cache` KV Cache: Jangan Hitung Ulang** (2D, aset nyata). Membangkitkan N token dengan dan tanpa cache pada stories260K: jumlah operasi kumulatif, waktu terukur, memori cache, dan bukti bahwa token yang dihasilkan identik. Logit hanya sama sampai pembulatan float32 (selisih ≤ 1,9e-5 pada 260K, ≤ 1,8e-4 pada GPT-2; R13), jadi lab dan uji memakai toleransi.
- **`lab-gpt-mainan-live` GPT Mainan Belajar** (2D, training live). GPT konfigurasi `mini` (29.312 parameter) dilatih di browser pada Bahasa Mini dengan aliran `… </s>` tanpa `<s>`; loss turun **mendekati** lantai entropy eksak dan pola attention terbentuk. Rekaman torch CPU butuh 3.000 langkah (±40 detik) untuk mencapai 1,106 dari lantai 1,074, jadi ±30 detik di browser hanya menunjukkan awal kurva; sisa kurva ditampilkan dari rekaman berlabel. Bergantung pada mesin training Fase 0; bila belum tersedia, memakai rekaman run acuan yang diberi label.

## Gambar & diagram wajib
- G1 Arsitektur GPT lengkap dengan nama variabel yang sama dengan kode.
- G2 Jalur data: teks → biner → batch.
- G3 Diagram alir training loop dengan nomor baris.
- G4 Loop generasi autoregresif.
- G5 KV cache: apa yang disimpan per layer.
- G6 Peta repositori acuan dan hubungan antar mereka.
- G7 Apa yang berubah dari 260 ribu ke 124 juta ke miliaran parameter.
- Video kandidat `v-training-loop`: satu iterasi training GPT dari batch sampai update bobot (90–120 detik).

## Kode & fungsi wajib
- Kartu fungsi: `meta.fns`.
- Proyek benang merah (pemilik): `project/llm_mini/model.py`, `train.py`, `sample.py`, `prepare_mini.py`, dan `project/tests/test_smoke_pretrain.py` (konfigurasi `smoke` 8.256 parameter, ±20 langkah di CPU, < 60 detik; memeriksa loss awal ≈ \(\ln V\) dan loss turun). Preset Llama memakai `CausalSelfAttention` M10 dengan GQA, RoPE pasangan bertetangga, dan KV cache (keputusan antarmuka FOUNDATION-SPEC §3.4). `GPT.forward(idx, targets)` memakai `ignore_index=-100` (konvensi PyTorch dan HF/trl), bukan −1 gaya nanoGPT, supaya SFT M22 bisa memakai label −100 langsung.
- Kode pendamping: `code/muat_gpt2.py` (logit kelas sendiri vs `transformers` dalam toleransi; inferensi CPU), `code/stories260k_torch.py` (memuat checkpoint publik di PyTorch dan menghasilkan vektor uji paritas untuk JavaScript), `code/kv_cache_uji.py`.

## Aset nyata & tool eksternal
- `stories260k`: bobot dan tokenizer.
- Tool dan sumber yang ditautkan: LLM Visualization, Transformer Explainer, repositori acuan.

## Deliverable riset
1. Implementasi acuan yang diikuti: lisensi, status pemeliharaan, dan perubahan yang perlu untuk versi PyTorch terpasang (mis. `torch.load` dengan `weights_only`, API `torch.amp`). Petunjuk pramuka S3 §2: nanochat disarankan sebagai tulang punggung (pin commit), microgpt (200 baris Python murni) sebagai "seluruh algoritma dalam satu halaman", buku Raschka untuk urutan pedagogis; README nanoGPT sendiri menyatakan repo itu sudah usang. Cek ulang semuanya.
2. Angka dari README resmi repositori acuan (lama training, perangkat keras, loss, biaya) dengan tanggal akses; ringkasan tahapan nanochat dari repositorinya.
3. stories260K: konfirmasi konfigurasi, format, tokenizer, lisensi (koordinasi dengan R12); vektor uji paritas logit untuk tiga prompt.
4. Detail inisialisasi GPT-2 dari source; daftar jebakan pemetaan bobot Hugging Face → kelas sendiri.
5. Uji KV cache: logit dengan cache = tanpa cache.
6. Konfigurasi smoke test yang andal menurunkan loss dalam < 60 detik di CPU, beserta keluaran nyatanya.
7. Daftar pemeriksaan kewarasan dengan angka yang diharapkan.
8. Konfigurasi `lab-gpt-mainan-live` atau rekaman run acuan.

## Paper & sumber kunci
- Radford dkk. (2018) GPT; Radford dkk. (2019) GPT-2.
- Karpathy: nanoGPT dan llama2.c (gaya kode kursus), nanochat (dipin di commit `92d63d4`; acuan tahapan dan angka), microgpt, minGPT (sejarah); video *Let's build GPT: from scratch, in code, spelled out* dan *Let's reproduce GPT-2 (124M)*.
- Eldan & Li (2023), *TinyStories*.
- Raschka (2024), *Build a Large Language Model (From Scratch)*.
- Stanford CS336, tugas 1.
- Rush (2018), *The Annotated Transformer*.

## Miskonsepsi wajib dibahas
- "Model mengingat percakapan sebelumnya." Model tidak punya state; konteks dikirim ulang.
- "Training berjalan token demi token seperti generasi." Training memprediksi semua posisi sekaligus.
- "Loss training rendah berarti modelnya bagus."
- "KV cache mengubah keluaran." Keluarannya identik; yang berubah hanya biaya.
- "Model sekecil itu tidak relevan." Arsitektur intinya sama dengan model miliaran parameter.

## Batas cakupan
- Strategi decoding lanjut: M26. Training skala besar dan terdistribusi: M16. Pipeline data besar: M15.
- Arsitektur modern: M17–M20. Format chat dan fine-tuning: M22. Interpretability: M41.
