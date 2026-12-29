# M34 — Vision–Language Models

```json
{
  "code": "M34",
  "slug": "vision-language",
  "title": "Vision–Language Models",
  "short": "Vision–language models",
  "part": "p7",
  "level": "Menengah–lanjut",
  "minutes": 165,
  "prereq": ["M10", "M14", "M22"],
  "wave": 6,
  "scope": "Bagaimana LLM melihat: gambar menjadi patch dan token, encoder visi dan training kontrastif, projector ke ruang embedding LLM, resolusi dinamis dan kompresi token, posisi 2D dan 3D, model multimodal native dan tanpa encoder, pemahaman dokumen dan video, serta halusinasi visual.",
  "anchors": ["s-gambar-jadi-token", "s-encoder-visi", "s-projector", "s-resolusi-kompresi", "s-posisi-visual", "s-native-encoder-free", "s-dokumen-video", "s-halusinasi-visual", "s-peta-vlm"],
  "labs": [
    { "id": "lab-patch-token", "title": "Gambar → Patch → Token", "kind": ["2D", "kalkulator"] },
    { "id": "lab-projector-3d", "title": "Dua Modalitas, Satu Ruang", "kind": ["3D", "aset nyata"] },
    { "id": "lab-kemiripan-gambar-teks", "title": "Matriks Kemiripan Gambar–Teks", "kind": ["2D", "aset nyata"] },
    { "id": "lab-atensi-lintas-modal", "title": "Kata Ini Melihat Bagian Mana?", "kind": ["2D", "aset nyata"] },
    { "id": "lab-anggaran-gambar", "title": "Anggaran Token Gambar & Video", "kind": ["2D", "kalkulator"] }
  ],
  "terms": ["Vision–language model", "Vision encoder", "Patch gambar", "Vision Transformer", "Projector", "Resampler", "Soft token gambar", "Resolusi dinamis", "Kompresi token visual", "M-RoPE", "Multimodal native", "Encoder-free", "CLIP", "SigLIP", "Grounding visual", "Pixel shuffle", "Ubin gambar", "Modality gap", "Q-Former", "Logit scale", "Optical compression", "Media resolution"],
  "fns": ["transformers.AutoProcessor", "transformers.AutoModelForImageTextToText", "PIL.Image.open", "transformers.ProcessorMixin.apply_chat_template", "transformers.CLIPModel"],
  "assets": ["vlm-artefak", "konfig-model"],
  "project": [],
  "videos": []
}
```

**Pertanyaan pemandu.** LLM hanya mengerti deretan vektor. Bagaimana sebuah foto diubah menjadi sesuatu yang bisa "dibacanya"?

## Tujuan belajar
1. Menjelaskan patchify: gambar dipotong menjadi patch, tiap patch diproyeksikan menjadi vektor, lalu diproses Vision Transformer.
2. Menjelaskan training kontrastif gambar–teks (CLIP, SigLIP) dan zero-shot classification.
3. Menjelaskan pola dasar VLM: encoder visi → projector → LLM; jenis projector (linear atau MLP, resampler dengan query terlatih, cross-attention).
4. Menghitung jumlah token per gambar untuk berbagai resolusi dan skema kompresi, dan biayanya.
5. Menjelaskan posisi untuk gambar dan video (RoPE 2D, M-RoPE dengan sumbu waktu, tinggi, lebar).
6. Menjelaskan pergeseran ke multimodal native dan arsitektur tanpa encoder terpisah.
7. Menjelaskan pemahaman dokumen dan video: mengapa mahal dan cara menekannya.
8. Mengenali halusinasi visual dan cara mengukurnya.

## Outline
1. `s-gambar-jadi-token` Piksel → patch → embedding patch; Vision Transformer secara ringkas.
2. `s-encoder-visi` Encoder visi dan training kontrastif; loss softmax vs sigmoid; mengapa encoder ini dipakai VLM.
3. `s-projector` Menjembatani ke LLM: MLP, resampler, cross-attention; apa yang dilatih di tiap tahap.
4. `s-resolusi-kompresi` Resolusi tetap vs dinamis; ubin; penggabungan patch; jumlah soft token per gambar dari konfigurasi nyata.
5. `s-posisi-visual` Posisi 2D dan 3D; M-RoPE.
6. `s-native-encoder-free` Multimodal sebagai bawaan model besar 2026; model yang menelan patch mentah tanpa encoder terpisah; komprominya.
7. `s-dokumen-video` Dokumen (teks rapat, tabel) dan video (sampling frame, kompresi temporal).
8. `s-halusinasi-visual` Menyebut objek yang tidak ada; salah hitung; salah baca teks; benchmark terkait. `lab-atensi-lintas-modal` diletakkan di bagian ini sebagai alat grounding. Contoh terukur R34: SmolVLM benar mendeskripsikan "a house and the sun", tetapi menghitung 7 titik sebagai 6 dan gagal membaca "HALO 2026" dengan 64 token tanpa ubin (terbaca dengan ubin, 1.088 token). Istilah "Kompresi temporal" milik M36: modul ini memakainya dengan tautan.
9. `s-peta-vlm` Peta model pada tanggal riset: terbuka dan tertutup, ukuran, lisensi.

## Penurunan & hitungan wajib
- Gambar \(H \times W\) dengan patch p → \((H/p)(W/p)\) patch; setelah penggabungan \(2 \times 2\) → seperempatnya; contoh untuk tiga resolusi.
- Token video: frame per detik × detik × token per frame ÷ kompresi temporal.
- Loss kontrastif gambar–teks untuk batch 3 pasangan, versi softmax dan sigmoid.
- Parameter projector MLP dua layer dari dimensi encoder ke dimensi LLM.

## Lab interaktif wajib
- **`lab-patch-token` Gambar → Patch → Token** (2D, kalkulator). Gambar sintetis atau unggahan; kisi patch digambar di atasnya; pilih ukuran patch, resolusi, dan penggabungan; lab menghitung jumlah token dan menampilkan patch sebagai deretan. Preset dari konfigurasi model nyata. *Yang harus disadari:* satu gambar bisa setara ratusan sampai ribuan token teks.
- **`lab-projector-3d` Dua Modalitas, Satu Ruang** (3D, aset nyata). Vektor token gambar (setelah projector) dan vektor token teks dari VLM publik kecil, diproyeksikan ke 3D (hasil inferensi CPU). Sorot patch untuk melihat token teks terdekatnya. Sumber: `HuggingFaceTB/SmolVLM-256M-Instruct` (Apache-2.0, revisi `d039ab0d`). *Yang harus disadari:* setelah projector, patch gambar berada di ruang yang **berdimensi sama** dengan kata tetapi di **wilayah berbeda** (R34: norma token gambar rata-rata 146,6 vs 3,10 untuk embedding kata; cosine maksimum ke vocabulary 0,188; PCA menunjukkan dua klaster), dan baru di layer dalam (layer 28) logit lens membaca " Sun" di sel sekitar matahari, sementara peluang " door" memuncak di sel pintu (koreksi build M34: `hidden_states[30]` transformers 5.27.1 sudah melewati norm akhir, jadi riset yang menormalkan lagi memakai norm ganda). LLM memprosesnya sebagai token, tetapi bukan seolah kata biasa.
- **`lab-kemiripan-gambar-teks` Matriks Kemiripan Gambar–Teks** (2D, aset nyata). Beberapa gambar sederhana dan caption Bahasa Indonesia dan Inggris; matriks kemiripan dari model kontrastif publik (praterhitung); klasifikasi zero-shot dengan mengganti daftar label. Model: `laion/CLIP-ViT-B-32-laion2B-s34B-b79K` (MIT, ±605 MB); jangan memakai `openai/clip-vit-base-patch32` karena repo-nya tanpa field lisensi. Keputusan orchestrator: SigLIP 2 base multilingual (±1,5 GB F32) tidak dipakai karena melewati pedoman unduhan; halaman menampilkan dengan jujur bahwa CLIP lemah untuk label Indonesia (5/7 benar vs 7/7 untuk label Inggris, R34) sebagai pelajaran tentang bahasa data training. *Yang harus disadari:* model bisa mengklasifikasi kategori yang tidak pernah diberi label, hanya dengan membandingkan vektor.
- **`lab-atensi-lintas-modal` Kata Ini Melihat Bagian Mana?** (2D, aset nyata). Untuk jawaban VLM kecil atas sebuah gambar, peta attention dari token jawaban ke patch ditumpuk di atas gambar (praterhitung). Dengan catatan batas tafsir peta attention dari M10.
- **`lab-anggaran-gambar` Anggaran Token Gambar & Video** (2D, kalkulator). Jumlah gambar, resolusi, durasi video, skema kompresi → token dan biaya (harga snapshot bertanggal) dibanding batas konteks.

## Gambar & diagram wajib
- G1 Dari piksel ke token patch.
- G2 Tiga pola menghubungkan visi ke LLM.
- G3 Training kontrastif: matriks pasangan.
- G4 Resolusi dinamis dan penggabungan patch.
- G5 M-RoPE: tiga sumbu posisi.
- G6 Model dengan encoder terpisah vs tanpa encoder.

## Kode & fungsi wajib
- Kartu fungsi: `meta.fns`.
- Kode pendamping: `code/patchify.py` (patch dan hitungan token; dijalankan), `code/vlm_cpu.py` (inferensi CPU VLM publik kecil dengan attention eager → artefak lab; dijalankan), `code/kontrastif_cpu.py` (matriks kemiripan gambar–teks → sidecar), `code/projector_dari_nol.py` (projector MLP + shape; `[introspeksi]`).

## Aset nyata & tool eksternal
- `vlm-artefak`: vektor token gambar dan teks, peta attention, matriks kemiripan. Model sumber dipilih saat riset dengan syarat lisensi jelas dan muat di CPU (kandidat di pramuka S3 §8.4 dan S4 §3a).
- Gambar lab dibuat sendiri (bentuk dan adegan sintetis) supaya bebas hak cipta.

## Deliverable riset
1. Pola desain VLM dengan sumber primer tiap pola (pramuka S2 §5a sebagai titik awal).
2. Jumlah token per gambar, ukuran patch, dan skema penggabungan dari konfigurasi resmi minimal enam model (sidecar).
3. Rumus loss kontrastif softmax dan sigmoid dari paper asli; vektor uji.
4. Model untuk aset: ID, lisensi, ukuran; resep ekstraksi; gambar buatan sendiri dan caption; ukuran artefak.
5. Model multimodal native dan tanpa encoder pada tanggal riset: apa yang diungkap sumber primer.
6. Benchmark halusinasi visual dan pemahaman dokumen yang aktif.
7. Peta VLM pada tanggal riset dengan lisensi (sidecar).
8. Signature kelas pemroses dan model di `transformers` terpasang.

## Paper & sumber kunci
- Dosovitskiy dkk. (2020), ViT.
- Radford dkk. (2021), CLIP; Zhai dkk. (2023), SigLIP.
- Liu dkk. (2023), LLaVA; Li dkk. (2023), BLIP-2; Alayrac dkk. (2022), Flamingo.
- Wang dkk. (2024), Qwen2-VL (resolusi dinamis, M-RoPE).
- Laporan teknis model multimodal 2026 (daftar di pramuka S2 §5a).
- Video kandidat (S4 §5b): *Coding a Multimodal (Vision) Language Model from scratch* (Umar Jamil).

## Miskonsepsi wajib dibahas
- "VLM melihat gambar seperti manusia." Ia menerima deretan vektor patch.
- "Gambar hampir gratis dalam konteks."
- "Encoder visi wajib ada."
- "Kalau model bisa mendeskripsikan gambar, ia pasti bisa menghitung dan membaca teks kecil di dalamnya."

## Batas cakupan
- Attention dan posisi dasar: M10–M11. Embedding dan retrieval multimodal: M28. Audio dan omni: M35. Generasi gambar dan video: M36. Aksi dan robotika: M37. Visi komputer klasik dan diffusion: kursus AI Image.
