# M41 — Interpretability I: Lens, Probing, Patching & Circuit

```json
{
  "code": "M41",
  "slug": "interp-dasar",
  "title": "Interpretability I: Lens, Probing, Patching & Circuit",
  "short": "Interpretability I",
  "part": "p9",
  "level": "Lanjut",
  "minutes": 195,
  "prereq": ["M12", "M13"],
  "wave": 7,
  "scope": "Membedah model dari dalam dengan alat yang bisa dijalankan sendiri: residual stream sebagai ruang kerja, logit lens, analisis dan ablasi head, activation patching, probing, induction head, dan sirkuit. Hampir semua lab berjalan langsung pada model 260 ribu parameter di browser.",
  "anchors": ["s-kenapa-interp", "s-ruang-residual", "s-logit-lens", "s-analisis-head", "s-ablasi", "s-patching", "s-probing", "s-induction-head", "s-sirkuit", "s-tool-interp", "s-batas-metode"],
  "labs": [
    { "id": "lab-logit-lens", "title": "Logit Lens", "kind": ["2D", "aset nyata"] },
    { "id": "lab-geometri-residual-3d", "title": "Lintasan Token di Residual Stream", "kind": ["3D", "aset nyata"] },
    { "id": "lab-ablasi-head", "title": "Mematikan Head Satu per Satu", "kind": ["2D", "aset nyata"] },
    { "id": "lab-patching", "title": "Activation Patching", "kind": ["2D", "aset nyata"] },
    { "id": "lab-probing", "title": "Linear Probe & Tugas Kontrol", "kind": ["2D", "training live", "aset nyata"] },
    { "id": "lab-induction", "title": "Mencari Induction Head", "kind": ["2D", "aset nyata"] }
  ],
  "terms": ["Mechanistic interpretability", "Logit lens", "Tuned lens", "Ablasi", "Activation patching", "Causal tracing", "Probing", "Linear probe", "Tugas kontrol", "Induction head", "Sirkuit", "Direct logit attribution", "Hook point", "Jacobian lens", "Self-repair", "Denoising", "Noising", "Logit difference", "Symmetric token replacement", "Path patching", "Attribution patching", "Selektivitas probe", "Previous-token head", "Duplicate-token head", "Skor induction"],
  "fns": ["transformer_lens.model_bridge.TransformerBridge.boot_transformers", "transformer_lens.model_bridge.TransformerBridge.run_with_cache", "transformer_lens.model_bridge.TransformerBridge.run_with_hooks", "nnsight.TransformersModel", "torch.nn.Module.register_forward_pre_hook", "llm_mini.hooks.hooks", "llm_mini.hooks.run_with_cache", "llm_mini.hooks.run_with_hooks", "llm_mini.hooks.patch_from", "llm_mini.hooks.ablate_head", "llm_mini.hooks.capture", "llm_mini.hooks.direct_logit_attribution", "llm_mini.hooks.induction_scores"],
  "assets": ["stories260k", "gpt2-induction", "checkpoint-training"],
  "project": ["project/llm_mini/hooks.py"],
  "videos": []
}
```

**Pertanyaan pemandu.** Kita punya semua bobot dan semua aktivasi. Mengapa kita masih belum tahu bagaimana model sampai pada jawabannya, dan alat apa yang mulai menjawabnya?

Inilah modul "membedah seperti peneliti" yang diminta pemilik kursus. Setiap metode diperkenalkan dengan tiga hal: apa yang dihitung, apa yang boleh disimpulkan, dan apa yang tidak.

## Tujuan belajar
1. Menjelaskan tujuan mechanistic interpretability dan bedanya dari sekadar melihat peta attention.
2. Memakai residual stream sebagai ruang kerja: membaca arah, norma, dan kontribusi tiap sublayer.
3. Menerapkan logit lens: memproyeksikan residual di tiap layer ke vocabulary untuk melihat prediksi yang sedang terbentuk.
4. Menganalisis head attention dengan pola dan dengan ablasi (nol, rata-rata, resampling).
5. Melakukan activation patching: menukar aktivasi antara prompt bersih dan rusak untuk menemukan komponen yang membawa informasi tertentu.
6. Melatih linear probe dan memakai tugas kontrol agar tidak salah menyimpulkan.
7. Menjelaskan induction head dan mendeteksinya dengan sekuens acak berulang.
8. Menjelaskan arti "sirkuit" lewat satu contoh terdokumentasi.
9. Memakai library hook yang umum dan menulis hook sendiri.
10. Menyebut batas tiap metode.

## Outline
1. `s-kenapa-interp` Untuk apa membuka model: sains, debugging, keselamatan.
2. `s-ruang-residual` Residual stream sebagai jumlah kontribusi; basis yang tidak istimewa.
3. `s-logit-lens` Logit lens dan tuned lens; cara membaca; jebakan pada layer awal.
4. `s-analisis-head` Membaca pola attention dengan pertanyaan yang tepat.
5. `s-ablasi` Tiga jenis ablasi dan mengapa pilihan pembanding penting.
6. `s-patching` Activation patching: denoising vs noising; per posisi dan per komponen.
7. `s-probing` Probe linear; korelasi vs pemakaian; tugas kontrol.
8. `s-induction-head` Induction head sebagai mekanisme menyalin pola; kapan muncul selama training.
9. `s-sirkuit` Sirkuit: beberapa komponen yang bersama mengerjakan satu perilaku; contoh identifikasi objek tak langsung.
10. `s-tool-interp` Library dan platform; menulis hook sendiri.
11. `s-batas-metode` Yang ditunjukkan dan tidak ditunjukkan tiap metode.

## Penurunan & hitungan wajib
- Logit token = \(W_U \cdot \mathrm{norm}(x_L)\), dan dekomposisi \(x_L\) menjadi jumlah keluaran sublayer → atribusi logit langsung per komponen.
- Metrik patching: selisih logit jawaban benar dan salah, dinormalkan antara run rusak dan bersih.
- Skor induction: rata-rata attention dari token ke posisi sesudah kemunculan sebelumnya pada sekuens acak yang diulang.
- Selektivitas probe = akurasi tugas asli − akurasi tugas kontrol.

## Lab interaktif wajib
- **`lab-logit-lens` Logit Lens** (2D, aset nyata). Model 260 ribu parameter berjalan di browser. Tabel layer × posisi berisi token teratas hasil proyeksi residual; warna = peluang token akhir yang benar. Ketik prompt sendiri. *Yang harus disadari:* prediksi tidak muncul tiba-tiba di layer terakhir; ia dibentuk bertahap.
- **`lab-geometri-residual-3d` Lintasan Token di Residual Stream** (3D, aset nyata). Vektor residual tiap token di tiap layer diproyeksikan ke 3D; tiap token menjadi lintasan dari embedding ke layer akhir. *Yang harus disadari:* layer menggeser representasi sedikit demi sedikit ke arah token yang akan diprediksi.
- **`lab-ablasi-head` Mematikan Head Satu per Satu** (2D, aset nyata). Kisi layer × head; klik untuk mengablasi (nol atau rata-rata) dan lihat perubahan loss dan keluaran secara langsung. *Yang harus disadari:* sebagian besar head bisa dimatikan tanpa banyak akibat; segelintir sangat menentukan **untuk perilaku tertentu**, dan seberapa penting sebuah head bergantung pada metriknya (R41: pada metrik perilaku she/he efeknya besar, tetapi pada loss korpus head terbesar hanya menambah +0,047 nat, ±3,4%).
- **`lab-patching` Activation Patching** (2D, aset nyata). Pasangan prompt bersih dan rusak; residual run rusak ditambal dari run bersih pada (layer, posisi) pilihan; peta panas pemulihan metrik, dihitung langsung. *Yang harus disadari:* informasi yang menentukan jawaban berpindah dari posisi kata kunci ke posisi akhir pada layer tertentu.
- **`lab-probing` Linear Probe & Tugas Kontrol** (2D, training live, aset nyata). Aktivasi nyata model kecil; probe linear dilatih di browser untuk satu sifat token; lalu probe yang sama pada label acak. *Yang harus disadari:* akurasi probe tinggi belum membuktikan model memakai informasi itu; tugas kontrol memisahkan keduanya.
- **`lab-induction` Mencari Induction Head** (2D, aset nyata). Sekuens acak diulang dua kali; skor induction per head pada model publik (praterhitung dari inferensi CPU), ditambah skor yang sama sepanjang checkpoint training publik. stories260K tidak punya induction head, jadi lab memakai GPT-2 small dan Pythia-14m, dengan panel 260K sebagai kontras (R41). *Yang harus disadari:* kemampuan menyalin pola dari konteks dikerjakan oleh head tertentu yang muncul pada titik tertentu selama training.

## Gambar & diagram wajib
- G1 Residual stream sebagai jumlah kontribusi.
- G2 Logit lens: proyeksi tiap layer ke vocabulary.
- G3 Tiga jenis ablasi.
- G4 Activation patching: run bersih, run rusak, run tambal.
- G5 Mekanisme induction head (dua head bekerja berantai).
- G6 Peta metode: korelasional vs kausal.

## Kode & fungsi wajib
- Kartu fungsi: `meta.fns` (nama dan signature dari versi terpasang di venv terpisah). TransformerLens ≥ 4.0.0 (2026-09-21; terbaru 4.5.0) menghapus `HookedTransformer`; penggantinya `TransformerBridge.boot_transformers(name)` lalu `enable_compatibility_mode()` untuk perilaku lama, dan `run_with_cache`/`run_with_hooks` ada di bridge. `nnsight.LanguageModel` deprecated sejak nnsight 0.8.0 (2026-10-16), diganti `nnsight.TransformersModel(repo_id, task='text-generation')`. Kartu menyebut kedua perubahan ini karena hampir semua tutorial masih memakai API lama (R41).
- Proyek benang merah (pemilik): `project/llm_mini/hooks.py` (hook, cache aktivasi, ablasi, dan patching untuk model proyek; dijalankan; uji: tanpa hook keluaran tidak berubah).
- Kode pendamping: `code/logit_lens_cpu.py`, `code/patching_cpu.py`, `code/induction_cpu.py` (inferensi CPU model publik kecil; dijalankan; menghasilkan vektor uji paritas untuk lab), `code/probe_kontrol.py` (dijalankan).

## Aset nyata & tool eksternal
- `stories260k` (semua lab langsung). `gpt2-induction`: skor induction per head model publik. `checkpoint-training`: skor per checkpoint (dipakai bersama M16).
- Tool yang didemokan dan ditautkan (status dicek saat riset; pramuka S4 §1c): TransformerLens, nnsight, CircuitsVis, Neuronpedia. CircuitsVis ditampilkan sebagai alat visualisasi lama yang stabil (rilis PyPI terakhir 1.43.3, 2024-12-18), bukan alat utama. Video *The Dark Matter of AI* (Welch Labs) terutama tentang SAE dan superposition, jadi di modul ini hanya jembatan ke M42.

## Deliverable riset
1. Definisi persis tiap metode dari sumber primer, dengan pernyataan eksplisit tentang apa yang boleh disimpulkan.
2. Resep dan vektor uji paritas (PyTorch ↔ JavaScript) untuk logit lens, ablasi, dan patching pada model 260 ribu parameter; pasangan prompt bersih dan rusak yang memperlihatkan efek jelas.
3. Apakah model 260 ribu parameter punya head bergaya induction; bila tidak, lab induction sepenuhnya memakai model publik lain dan itu ditulis jelas.
4. Skor induction per head pada model publik kecil dan sepanjang checkpoint training (inferensi CPU), dengan kondisi.
5. Sirkuit terdokumentasi yang dijadikan contoh: komponen, bukti, dan kritik.
6. Status dan API library hook pada tanggal riset (pramuka S4 §1c dan S3 §8.1); perbedaan versi utama.
7. Rancangan probe dan tugas kontrol; hasil pengukuran.
8. Literatur tentang batas metode (ablasi di luar distribusi, patching yang menyesatkan, probe yang terlalu kuat).

## Paper & sumber kunci
- Elhage dkk. (2021), *A Mathematical Framework for Transformer Circuits*.
- Olsson dkk. (2022), induction heads.
- Wang dkk. (2022), sirkuit identifikasi objek tak langsung.
- Meng dkk. (2022), causal tracing dan ROME.
- Belrose dkk. (2023), tuned lens; nostalgebraist (2020), logit lens.
- Hewitt & Liang (2019), tugas kontrol untuk probe.
- Zhang & Nanda (2023), praktik activation patching.
- Video kandidat (S4 §5b): *A Walkthrough of A Mathematical Framework for Transformer Circuits* (Neel Nanda), *The Dark Matter of AI* (Welch Labs).

## Miskonsepsi wajib dibahas
- "Peta attention sudah menjelaskan model."
- "Kalau probe bisa membaca X, model memakai X."
- "Mengablasi dengan nol adalah pembanding yang netral."
- "Sirkuit yang ditemukan pada model kecil pasti berlaku pada model besar."

## Batas cakupan
- Attention dan residual stream dasar: M10 dan M12. Superposition, sparse autoencoder, attribution graph, steering: M42. Keselamatan: M43. Halusinasi dari sisi mekanisme: M30 dan M42.
