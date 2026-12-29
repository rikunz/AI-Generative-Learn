# M00 — Orientasi, Peta Jalan & Setup

```json
{
  "code": "M00",
  "slug": "orientasi",
  "title": "Orientasi, Peta Jalan & Setup",
  "short": "Orientasi & setup",
  "part": "p1",
  "level": "Semua level",
  "minutes": 90,
  "prereq": [],
  "wave": 1,
  "scope": "Peta kursus dan cara memakainya, siklus hidup sebuah LLM, peta anatomi yang dipakai ulang di semua modul, cara membaca nama dan tier model 2026, setup lingkungan CPU, peta tool viewer untuk melihat isi model, dan cara membaca paper.",
  "anchors": ["s-peta-kursus", "s-siklus-hidup", "s-peta-anatomi", "s-nama-model", "s-toolchain", "s-setup", "s-tool-viewer", "s-baca-paper", "s-cara-belajar"],
  "labs": [
    { "id": "lab-peta-konsep-3d", "title": "Peta Konsep Kursus", "kind": ["3D"] },
    { "id": "lab-peta-tool-viewer", "title": "Ingin Melihat Apa? Peta Tool Viewer", "kind": ["2D"] },
    { "id": "lab-pembaca-nama-model", "title": "Pembaca Nama Model", "kind": ["2D"] },
    { "id": "lab-muat-di-mesinku", "title": "Muat di Mesinku?", "kind": ["2D", "kalkulator"] },
    { "id": "lab-perintah-setup", "title": "Penyusun Perintah Setup", "kind": ["2D"] }
  ],
  "terms": ["LLM", "Generative AI", "Model open-weight", "Model tertutup", "Tier model", "Parameter aktif", "Inference", "Training", "Pretraining", "Post-training", "Model card", "System card", "Virtual environment", "Tingkat verifikasi kode"],
  "fns": ["uv venv", "uv pip install", "torch.__version__", "torch.cuda.is_available", "torch.get_num_threads", "transformers.__version__", "hf download", "huggingface_hub.snapshot_download", "torch.set_num_threads", "packaging.version.Version", "importlib.metadata.version"],
  "assets": [],
  "project": ["project/README.md", "project/check_env.py"],
  "videos": []
}
```

**Pertanyaan pemandu.** Dari mana saya mulai, dan seperti apa peta seluruh wilayah yang akan dijelajahi?

Modul pembuka. Ia juga menjawab satu pertanyaan pemilik kursus secara langsung: "adakah tool atau library untuk melihat isi model?" Jawabannya sebuah peta: ingin melihat apa → pakai tool apa → dipelajari di modul mana → dan apa yang tidak ditunjukkan tool mana pun sehingga lab kursus ini membangunnya sendiri.

## Tujuan belajar
1. Menjelaskan susunan kursus (9 bagian, 47 modul, 6 jalur) dan memilih jalur yang sesuai.
2. Menjelaskan siklus hidup LLM: data → tokenizer → pretraining → post-training → evaluasi → kompresi → serving → produk dan agent.
3. Mengenali "peta anatomi LLM" (token → embedding → blok berulang → logit → sampling) yang muncul di setiap modul dengan bagian aktif disorot.
4. Membaca nama model 2026: keluarga, generasi, tier, dan notasi model terbuka seperti `…T-A…B` (total dan parameter aktif), serta membedakan model card dari system card.
5. Menyiapkan lingkungan kerja CPU dan memverifikasinya dengan satu skrip.
6. Memilih tool viewer yang tepat untuk pertanyaan tertentu.
7. Membaca paper dalam tiga putaran dan mencatatnya.
8. Memahami aturan kursus tentang kode: apa arti label `[dijalankan]`, `[smoke]`, `[introspeksi]`, `[tidak dijalankan]`, dan mengapa training tidak dijalankan di sini.

## Outline
1. `s-peta-kursus` Apa yang akan kamu kuasai; 9 bagian; jalur belajar; prasyarat (Python, matematika SMA).
2. `s-siklus-hidup` Siklus hidup LLM dan modul yang membahas tiap tahap.
3. `s-peta-anatomi` Peta anatomi LLM dalam satu gambar; cara membaca penanda "kamu di sini" di modul lain.
4. `s-nama-model` Cara membaca nama dan tier model; open-weight vs tertutup; lisensi; di mana mencari fakta resmi (dokumentasi vendor, model card, system card, laporan teknis).
5. `s-toolchain` Toolchain kursus dan versinya; perubahan API besar yang mematahkan tutorial lama.
6. `s-setup` Setup langkah demi langkah di Windows, Linux, dan macOS; jalur CPU; Python 3.12 (numpy 2.5.5 yang dipin kursus meminta Python ≥ 3.12); verifikasi dengan `check_env.py`.
7. `s-tool-viewer` Peta tool untuk melihat isi model: struktur dan bobot, attention dan atribusi, aktivasi dan fitur, ruang embedding.
8. `s-baca-paper` Membaca paper tiga putaran; contoh pada satu paper pendek.
9. `s-cara-belajar` Cara memakai lab, kuis, progres; aturan label kode; proyek benang merah `llm_mini`.

## Lab interaktif wajib
- **`lab-peta-konsep-3d` Peta Konsep Kursus** (3D). Graf 3D ±50 konsep (vektor → token → embedding → attention → blok → GPT → pretraining → MoE → post-training → reasoning → RAG → agent → multimodal → serving → interpretability) dengan garis prasyarat. Klik simpul untuk ringkasan dan modul terkait; pilih jalur belajar untuk menyorot rutenya. *Yang harus disadari:* seluruh bidang ini berdiri di atas segelintir gagasan yang saling menopang.
- **`lab-peta-tool-viewer` Ingin Melihat Apa? Peta Tool Viewer** (2D). Pilih pertanyaan ("isi fully connected layer", "pola attention", "aktivasi tiap layer", "fitur dan sirkuit", "ruang embedding", "graf seluruh model"). Lab menampilkan tool yang menjawabnya, masukan yang dibutuhkan, lisensi, status pemeliharaan, bisa offline atau tidak, dan modul yang mengajarkannya. *Yang harus disadari:* tool tersedia banyak, tetapi tidak ada yang menghubungkan angka bobot dengan geometri dan fungsi; itulah yang dibangun lab kursus ini.
- **`lab-pembaca-nama-model` Pembaca Nama Model** (2D). Ketik atau pilih nama model; lab mengurainya menjadi keluarga, generasi, tier, ukuran total dan aktif, lisensi, serta tanggal rilis dari tabel bersumber yang bertanggal. Untuk model tertutup, kolom ukuran berisi "tidak dipublikasikan" karena vendor tidak merilis jumlah parameter; tidak ada tebakan. Termasuk contoh yang diminta pemilik kursus: DeepSeek, GPT-6 Luna, Claude Opus. *Yang harus disadari:* "Luna" adalah tier termurah, bukan model terkuat; arti sebuah tier relatif terhadap lineup pada tanggal tertentu (GPT-5.6 Sol pernah menjadi flagship generasinya, sedangkan di GPT-6 Astra berada di atas Sol); nama memuat lebih banyak informasi daripada kelihatannya, tetapi angka resmi tetap ada di model card dan `config.json`.
- **`lab-muat-di-mesinku` Muat di Mesinku?** (2D, kalkulator). Jumlah parameter × presisi (fp32, bf16, 8-bit, 4-bit) → memori bobot, ditambah perkiraan KV cache; dibandingkan dengan RAM atau VRAM yang diisi pembaca. Diberi label aturan praktis; rinciannya di M17 dan M38.
- **`lab-perintah-setup` Penyusun Perintah Setup** (2D). Pilih sistem operasi × akselerator × pengelola paket; lab menyusun perintah instalasi dan menjelaskan tiap baris.

## Gambar & diagram wajib
- G1 Peta kursus: 9 bagian dan aliran antar bagian.
- G2 Siklus hidup LLM dengan nomor modul di tiap tahap.
- G3 **Peta anatomi LLM** (gambar induk kursus; dipakai ulang di semua modul). Setiap segmen punya id tetap (`seg-tokenizer`, `seg-embedding`, …, `ring-training`, …; daftar lengkap di R00 §8) supaya penanda "kamu di sini" di modul lain cukup menyebut id.
- G4 Anatomi nama model: tiga vendor tertutup dan tiga keluarga terbuka, dengan tanggal lineup tertulis di gambar.
- G5 Empat tingkat verifikasi kode.
- G6 Membaca paper tiga putaran.

## Kode & fungsi wajib
- Kartu fungsi: `meta.fns` (perintah shell memakai `kind: 'CLI'`).
- Proyek benang merah (pemilik): `project/README.md` (peta berkas dan modul pemiliknya) dan `project/check_env.py` (memeriksa versi Python, torch, transformers, jumlah thread, RAM dalam GiB; keluar dengan kode bukan nol bila pemeriksaan inti gagal; dijalankan). Versi awal ditulis orchestrator di Fase 0A; builder M00 melengkapinya. Jelaskan bahwa jumlah thread 4 di mesin pembuat berasal dari `OMP_NUM_THREADS=4` venv kursus, bukan default torch (14 di mesin ini).

## Aset nyata & tool eksternal
- Tool yang dipetakan (status dan lisensi dicek saat riset; pramuka S4 §1 sebagai titik awal): Netron, Model Explorer, torchinfo, torchview, TorchLens, Treescope, TensorBoard, BertViz, CircuitsVis, Captum, Inseq, LIT, TransformerLens, nnsight, SAELens, Neuronpedia, circuit-tracer, Embedding Atlas.
- Explainer yang ditautkan: LLM Visualization, Transformer Explainer, AnimatedLLM, seri 3Blue1Brown.

## Deliverable riset
1. **Sumber lintas modul "Toolchain & API Reference"** sebagai subbagian tersendiri di §4: versi stabil, tanggal rilis, syarat Python, dan perubahan API 2025–2026 yang mematahkan tutorial lama untuk torch, transformers, tokenizers, datasets, accelerate, peft, trl, bitsandbytes, safetensors, sentence-transformers, huggingface_hub, tiktoken, sentencepiece, einops, torchinfo. Pramuka S3 §1 adalah titik awal; setiap baris dicek ulang ke PyPI dan catatan rilis.
2. **Katalog tool viewer** (sidecar JSON): untuk tiap tool: menampilkan apa, masukan, lisensi, rilis terakhir, aktivitas terakhir, offline atau tidak, URL, modul pemakai. Titik awal: S4 §1a–§1f.
3. Tabel nama dan tier model per tanggal riset (sidecar JSON): vendor tertutup utama dan keluarga terbuka utama, dengan tanggal rilis, tier, konteks, lisensi, URL primer. Titik awal: S1 §1–§2. Tabel lengkap lanskap adalah milik M01.
4. Matriks perintah setup yang **dicoba di mesin ini** untuk jalur Windows + CPU; jalur lain dari dokumentasi resmi dan diberi label "tidak dijalankan di mesin pembuat". `check_env.py` dijalankan dan keluarannya dicatat.
5. Dataset graf konsep: 45–55 simpul (id, label, modul, kelompok, ringkasan satu kalimat) dan garis prasyarat.
6. **Kurikulum pembanding** (bagian pramuka S4 §4 yang belum terisi): silabus Stanford CS336, CS224N, CME295; buku Raschka; kursus Hugging Face; Jurafsky & Martin edisi 3. Untuk tiap sumber: URL, edisi terbaru, daftar topik. Lalu matriks cakupan terhadap `_swarm/MODULES.md`; topik yang terlewat dilaporkan di §15 untuk orchestrator.
7. Metode membaca paper tiga putaran (Keshav) dengan satu contoh kerja.

## Paper & sumber kunci
- Keshav (2007), *How to Read a Paper*.
- Dokumentasi resmi: PyTorch (instalasi), Hugging Face Hub (CLI `hf`), panduan migrasi `transformers` v5.
- Karpathy, *[1hr Talk] Intro to Large Language Models* dan *Deep Dive into LLMs like ChatGPT* (video; ID kandidat di S4 §5b, verifikasi ulang).
- 3Blue1Brown, *Large Language Models explained briefly*.
- Dokumentasi model vendor (halaman daftar model) sebagai sumber nama dan tier.

## Miskonsepsi wajib dibahas
- "Model terbesar selalu pilihan terbaik." Tier ada karena kebutuhan berbeda.
- "Butuh GPU mahal untuk mulai belajar." Seluruh kursus bisa diikuti di CPU.
- "Tutorial 2023 masih bisa disalin apa adanya." Beberapa API utama sudah berubah.
- "Open-weight berarti bebas dipakai untuk apa saja." Lisensinya beragam.
- "LLM adalah kotak hitam yang tidak bisa dilihat isinya."

## Batas cakupan
- Sejarah dan lanskap model lengkap: M01. Kalkulator memori rinci: M17 dan M38. Harga dan pemilihan model: M45.
- Cara kerja tiap tool viewer diajarkan di modul pemakainya (M04, M10, M41, M42).
