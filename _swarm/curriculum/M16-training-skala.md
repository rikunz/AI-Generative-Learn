# M16 — Training Skala Besar & Scaling Laws

```json
{
  "code": "M16",
  "slug": "training-skala",
  "title": "Training Skala Besar & Scaling Laws",
  "short": "Training skala besar",
  "part": "p4",
  "level": "Menengah–lanjut",
  "minutes": 210,
  "prereq": ["M13", "M15"],
  "wave": 3,
  "scope": "Apa yang berubah saat training naik dari ribuan ke triliunan parameter: resep optimisasi, presisi, matematika memori, training terdistribusi, FLOPs, scaling laws, biaya, cara membaca kurva loss, dan dinamika training yang ditonton lewat checkpoint publik. Semua kode ditulis dan dijelaskan, tidak dilatih.",
  "anchors": ["s-resep-optimisasi", "s-presisi", "s-memori", "s-distribusi", "s-flops", "s-scaling-laws", "s-biaya", "s-kurva-loss", "s-dinamika-training", "s-kestabilan"],
  "labs": [
    { "id": "lab-chinchilla", "title": "Kalkulator Scaling Law", "kind": ["2D", "kalkulator"] },
    { "id": "lab-memori-training", "title": "Ke Mana Perginya Memori GPU", "kind": ["2D", "kalkulator"] },
    { "id": "lab-topologi-3d", "title": "Training Terdistribusi", "kind": ["3D", "simulasi"] },
    { "id": "lab-biaya-training", "title": "Estimator Biaya Training", "kind": ["2D", "kalkulator"] },
    { "id": "lab-menonton-belajar", "title": "Menonton Model Belajar", "kind": ["2D", "aset nyata"] },
    { "id": "lab-kurva-loss", "title": "Membaca Kurva Loss", "kind": ["2D"] }
  ],
  "terms": ["Scaling law", "Chinchilla", "Compute budget", "MFU", "Mixed precision", "bf16", "FP8", "Gradient checkpointing", "DDP", "FSDP", "Tensor parallelism", "Pipeline parallelism", "Expert parallelism", "Throughput token", "Speedrun", "Pretraining loss"],
  "fns": ["torch.distributed.fsdp.fully_shard", "torch.nn.parallel.DistributedDataParallel", "torch.utils.checkpoint.checkpoint", "torch.amp.GradScaler", "accelerate.Accelerator", "torchrun", "transformers.TrainingArguments", "transformers.Trainer"],
  "assets": ["checkpoint-training"],
  "project": ["project/llm_mini/train_ddp.py", "project/configs/README.md"],
  "videos": []
}
```

**Pertanyaan pemandu.** Apa yang berubah ketika training loop yang sama dijalankan untuk model seribu kali lebih besar, dan berapa harganya?

Pemilik kursus meminta "step-step training dicantumkan, kode saja". Modul ini memenuhi itu untuk skala besar: setiap langkah ditulis sebagai kode beranotasi berlabel `[introspeksi]` atau `[smoke]`, dan semua angka hasil berasal dari sumber yang dikutip. Sebagai ganti menjalankan training, pembaca **menonton** model publik belajar lewat checkpoint yang dirilis pembuatnya.

## Tujuan belajar
1. Menjelaskan resep optimisasi pretraining yang lazim: AdamW atau Muon, warmup, jadwal, clipping, weight decay, ukuran batch dalam token.
2. Menjelaskan presisi campuran (bf16, FP8) dan kapan `GradScaler` diperlukan.
3. Menghitung memori training: bobot, gradien, state optimizer, dan aktivasi; efek gradient checkpointing dan akumulasi.
4. Membedakan DDP, FSDP, tensor, pipeline, dan expert parallelism, dan menyebut kapan masing-masing dipakai.
5. Menghitung FLOPs training dengan aturan \(\approx 6ND\) dan mengubahnya menjadi GPU-jam dan biaya.
6. Menurunkan gagasan scaling law (Kaplan dkk.; Hoffmann dkk.) dan menghitung pembagian optimal antara ukuran model dan data untuk anggaran tertentu.
7. Membaca kurva loss, termasuk kurva pretraining loss antar-generasi yang dipublikasikan lab.
8. Menjelaskan apa yang dipelajari model lebih dulu dan belakangan dengan data checkpoint publik.
9. Mengenali ketidakstabilan training dan cara umum mengatasinya.

## Outline
1. `s-resep-optimisasi` Resep optimisasi pretraining; kelompok parameter; ukuran batch efektif; Muon di skala frontier beserta bantahannya.
2. `s-presisi` fp32, bf16, FP8; autocast; kapan presisi rendah merusak.
3. `s-memori` Matematika memori training; gradient checkpointing; akumulasi gradien.
4. `s-distribusi` Dari satu GPU ke ribuan: DDP, FSDP, tensor/pipeline/expert parallelism; komunikasi sebagai hambatan.
5. `s-flops` FLOPs forward dan backward; \(6ND\); MFU; token per detik.
6. `s-scaling-laws` Hukum pangkat loss terhadap parameter, data, dan compute; alokasi optimal; batas ekstrapolasi.
7. `s-biaya` Biaya training model nyata (bersumber) dan apa yang tidak tercakup angka itu.
8. `s-kurva-loss` Cara membaca kurva loss; rekor speedrun sebagai studi kasus efisiensi; kurva loss antar-generasi.
9. `s-dinamika-training` Apa yang dipelajari lebih dulu: unigram → bigram → sintaks → pola jarak jauh, dilihat dari checkpoint publik.
10. `s-kestabilan` Loss meledak, NaN, plateau; diagnosis dan obat umum.

## Penurunan & hitungan wajib
- Memori: bobot + gradien + dua state Adam; hitungan byte per parameter untuk bf16 dengan state fp32. Hasilnya tetap 16 byte per parameter, sama dengan fp32 murni: mixed precision mempercepat hitungan, tetapi tidak menghemat state (R16).
- FLOPs forward per token ≈ 2N, backward ≈ 4N, sehingga training ≈ 6ND untuk matmul bobot; suku attention ∝ T ikut ditambahkan (GPT-2 small pada T = 1.024: FLOPs terukur 14% di atas 6ND).
- GPU-jam = FLOPs ÷ (FLOP per detik puncak × MFU × 3.600); biaya = GPU-jam × harga sewa.
- Bentuk hukum pangkat \(L(N, D) = E + A/N^{\alpha} + B/D^{\beta}\) dan syarat optimum untuk compute tetap.
- Token per langkah dan jumlah langkah untuk anggaran token tertentu.

## Lab interaktif wajib
- **`lab-chinchilla` Kalkulator Scaling Law** (2D, kalkulator). Isi anggaran compute; lab menghitung pembagian model dan data yang optimal menurut konstanta paper (beberapa preset konstanta: Hoffmann dkk. menulis a = 0,46 untuk Approach 3, padahal β/(α+β) dari konstanta yang dibulatkan = 0,4516, dan Besiroglu dkk. 2024 menunjukkan konstanta Approach 3 tidak konsisten dengan Approach 1–2), menggambar kontur loss, dan menempatkan model nyata (bersumber) pada bidang itu. *Yang harus disadari:* untuk anggaran tetap ada ukuran model terbaik; lebih besar tidak otomatis lebih baik.
- **`lab-memori-training` Ke Mana Perginya Memori GPU** (2D, kalkulator). Parameter, presisi, optimizer, batch, panjang sekuens, checkpointing → batang bertumpuk memori dibanding VRAM.
- **`lab-topologi-3d` Training Terdistribusi** (3D, simulasi). Beberapa GPU sebagai simpul; aliran data, gradien, dan parameter untuk DDP, FSDP, tensor, pipeline, dan expert parallelism. *Yang harus disadari:* setiap skema memindahkan hambatan ke tempat berbeda (memori, komunikasi, atau gelembung pipeline).
- **`lab-biaya-training` Estimator Biaya Training** (2D, kalkulator). Parameter × token → FLOPs → GPU-jam → biaya, dengan MFU dan harga sewa yang bisa diatur. Preset bersumber dari model nyata, dengan peringatan bahwa angka itu biaya run akhir, bukan total riset.
- **`lab-menonton-belajar` Menonton Model Belajar** (2D, aset nyata). Checkpoint publik sebuah model kecil dari langkah 0 sampai akhir: loss pada teks tetap, contoh keluaran, dan statistik sederhana per checkpoint (hasil inferensi CPU). Geser slider langkah training. *Yang harus disadari:* model belajar frekuensi kata dulu, lalu susunan lokal, baru kemudian ketergantungan jarak jauh.
- **`lab-kurva-loss` Membaca Kurva Loss** (2D). Galeri kurva bersumber dan pola bermasalah; pembaca menebak diagnosis lalu melihat jawabannya.

## Gambar & diagram wajib
- G1 Training loop skala besar dengan komponen tambahan dibanding M13.
- G2 Susunan memori GPU saat training.
- G3 Lima skema paralel berdampingan.
- G4 Dari FLOPs ke rupiah: rantai konversi.
- G5 Kontur scaling law dan garis optimum.
- G6 Garis waktu biaya training model terkenal (bersumber).
- G7 Urutan hal yang dipelajari model selama training.

## Kode & fungsi wajib
- Kartu fungsi: `meta.fns`. Untuk `TrainingArguments` cantumkan nama parameter yang sudah dihapus di versi terpasang.
- Proyek benang merah (pemilik): `project/llm_mini/train_ddp.py` (versi terdistribusi dari `train.py`; smoke test dua proses CPU) dan `project/configs/README.md` (konfigurasi berlabel dari mini sampai ukuran GPT-2, dengan sumber angkanya).
- Kode pendamping: `code/hitung_flops.py`, `code/memori_training.py` (rumus vs pengukuran pada model mini; dijalankan), `code/evaluasi_checkpoint.py` (inferensi CPU atas checkpoint publik → sidecar).

## Aset nyata & tool eksternal
- `checkpoint-training`: metrik per checkpoint dari `EleutherAI/pythia-14m` (dipilih R16): 155 cabang (main + 154 langkah) terverifikasi ada walau repo dibuat ulang 2026-02-24, safetensors fp16 28,1 MB per checkpoint (Pythia-70M 166 MB per checkpoint). Resep di `code/evaluasi_checkpoint.py`.

## Deliverable riset
1. Konstanta dan bentuk persis scaling law dari Kaplan dkk. (2020) dan Hoffmann dkk. (2022), termasuk tabel alokasi optimal; vektor uji kalkulator.
2. Tabel compute dan biaya model nyata dari sumber primer (pramuka S3 §4.2 sebagai titik awal; setiap angka dibuka ulang), dengan kondisi dan peringatan cakupan.
3. Muon di skala besar: klaim efisiensi, model yang memakainya, dan hasil yang membantah (S3 §4.1), dari sumber primer.
4. Rumus memori training dicek dengan pengukuran pada model mini; daftar perubahan API (`torch.amp`, FSDP2, `TrainingArguments`) dari introspeksi.
5. Uji smoke `train_ddp.py` dengan dua proses CPU di Windows; catat keluaran nyata.
6. **Aset checkpoint**: model, cabang checkpoint yang tersedia, lisensi; ±10 checkpoint yang diunduh selektif; metrik per checkpoint pada teks tetap; ukuran unduhan dicatat (jaringan mesin lambat).
7. Rekor speedrun dan sumbernya sebagai deret waktu (S3 §2), serta kurva pretraining loss antar-generasi yang dipublikasikan lab pada 2026 (S1 §4.1); bila data mentah tidak tersedia, cukup deskripsi kualitatif bersumber.
8. Temuan bersumber tentang urutan belajar selama training.

## Paper & sumber kunci
- Kaplan dkk. (2020), *Scaling Laws for Neural Language Models*; Hoffmann dkk. (2022), *Training Compute-Optimal Large Language Models*.
- Laporan teknis yang merinci compute (pramuka S3 §4.2).
- Rajbhandari dkk. (2020) ZeRO; Shoeybi dkk. (2019) Megatron-LM.
- Biderman dkk. (2023), Pythia.
- Stanford CS336, bagian systems dan scaling.
- Video kandidat (S4 §5b): *Distributed Data Parallel with PyTorch* (Umar Jamil), *Stanford CS229: Building Large Language Models*.

## Miskonsepsi wajib dibahas
- "Biaya training = harga sewa GPU untuk run terakhir."
- "Scaling law adalah hukum alam." Ia hasil fit pada rentang tertentu.
- "Presisi lebih rendah selalu merusak kualitas."
- "Menambah GPU dua kali membuat training dua kali lebih cepat."
- "Loss pretraining yang hampir sama berarti kemampuan sama." Post-training bisa mengubah banyak tanpa mengubah loss.

## Batas cakupan
- Dasar optimizer dan backprop: M05. Training loop dasar: M13. MoE dan expert parallelism rinci: M19. Fine-tuning dan RL: M22–M24. Serving: M39. Harga inference: M45.
