# M36 — Generasi Gambar & Video di dalam LLM

```json
{
  "code": "M36",
  "slug": "generasi-multimodal",
  "title": "Generasi Gambar & Video di dalam LLM",
  "short": "Generasi multimodal",
  "part": "p7",
  "level": "Lanjut",
  "minutes": 150,
  "prereq": ["M26", "M34"],
  "wave": 6,
  "scope": "Tiga pola model yang menghasilkan gambar dan video dari sebuah LLM: token gambar diskret autoregresif, autoregresif dengan kepala diffusion atau flow, dan diffusion terpisah yang memakai LLM sebagai text encoder. Apa yang diungkap vendor, apa yang tidak, dan hitungan token video.",
  "anchors": ["s-tiga-pola", "s-token-gambar", "s-ar-gambar", "s-kepala-diffusion", "s-llm-sebagai-encoder", "s-kata-vendor", "s-video-generatif", "s-any-to-any"],
  "labs": [
    { "id": "lab-tiga-pola-3d", "title": "Tiga Pola Generasi Gambar", "kind": ["3D"] },
    { "id": "lab-vq-gambar", "title": "Gambar menjadi Token Diskret", "kind": ["2D"] },
    { "id": "lab-ar-gambar", "title": "Menggambar Token demi Token", "kind": ["2D", "simulasi"] },
    { "id": "lab-kepala-diffusion", "title": "Token Diskret vs Kepala Diffusion", "kind": ["2D", "simulasi"] },
    { "id": "lab-anggaran-video", "title": "Anggaran Token Video", "kind": ["2D", "kalkulator"] }
  ],
  "terms": ["Token gambar diskret", "Tokenizer gambar", "Generasi gambar autoregresif", "Urutan raster", "Kepala diffusion", "Model terpadu", "Any-to-any", "LLM sebagai text encoder", "Kompresi temporal", "Latent video", "Kuantisasi vektor", "Rugi kuantisasi", "Prediksi per skala", "Fusi dini", "Spacetime patch", "VAE causal", "Condition encoder"],
  "fns": ["numpy.argmax", "numpy.minimum", "torch.randn_like", "transformers.JanusVQVAEConfig", "transformers.Emu3VQVAEConfig", "transformers.ChameleonVQVAEConfig", "numpy.array_equal", "inspect.getsource"],
  "assets": ["tabel-generasi"],
  "project": [],
  "videos": []
}
```

**Pertanyaan pemandu.** Model bahasa menghasilkan token teks. Dengan cara apa model yang sama bisa menghasilkan gambar dan video?

Modul ini tidak mengulang teori diffusion; kursus tetangga AI Image membahasnya tuntas. Fokus di sini: bagaimana generasi visual **disambungkan ke LLM**, dan disiplin memisahkan yang dipublikasikan dari yang hanya ditebak.

## Tujuan belajar
1. Menyebut tiga pola dan memberi contoh model terbuka untuk tiap pola.
2. Menjelaskan tokenizer gambar: patch dikuantisasi ke codebook sehingga gambar menjadi deretan token diskret.
3. Menjelaskan generasi gambar autoregresif: token gambar diprediksi satu per satu (atau skala demi skala) oleh Transformer yang sama.
4. Menjelaskan kepala diffusion atau flow: LLM mengeluarkan kondisi, kepala kecil menghasilkan nilai kontinu lewat beberapa langkah denoising.
5. Menjelaskan pola ketiga: model diffusion terpisah yang dikondisikan oleh representasi dari LLM atau VLM.
6. Menyatakan apa yang dipublikasikan vendor tertutup tentang model gambar mereka dan apa yang tidak.
7. Menghitung token untuk video dan menjelaskan mengapa kompresi temporal diperlukan.
8. Menjelaskan arah any-to-any.

## Outline
1. `s-tiga-pola` Peta tiga pola dan komprominya (mutu, kecepatan, kesatuan model).
2. `s-token-gambar` Tokenizer gambar: kuantisasi vektor, ukuran codebook, rasio kompresi.
3. `s-ar-gambar` Autoregresif atas token gambar: urutan raster, prediksi per skala, sampling.
4. `s-kepala-diffusion` Token kontinu dan kepala diffusion atau flow; mengapa menghindari kuantisasi. Pola 2 punya dua varian yang wajib dipisah (R36): b1 kepala kecil per token di atas LLM (MAR, NextStep-1) dan b2 diffusion di dalam backbone bersama (Transfusion, BAGEL, HunyuanImage 3.0, walau judulnya "native autoregressive"). Teori flow matching ditautkan ke M37 dan kursus AI Image.
5. `s-llm-sebagai-encoder` LLM atau VLM sebagai text encoder bagi model diffusion terpisah.
6. `s-kata-vendor` Apa yang benar-benar diungkap vendor; cara menulis tentang arsitektur yang tidak dipublikasikan. Pernyataan resmi tingkat tinggi yang boleh dikutip apa adanya: generasi gambar GPT-4o autoregresif; Veo 3 latent diffusion dengan denoiser Transformer; Sora (2024) diffusion Transformer atas patch ruang-waktu (FACTS §4). ID model dibaca dari dokumentasi resmi: `gemini-3.1-flash-image` dan `gemini-nano-banana-2.1` adalah dua ID berbeda (pemetaan pramuka S2 tidak dipakai).
7. `s-video-generatif` Video: latent spasio-temporal, kompresi temporal, jumlah token, audio bersama.
8. `s-any-to-any` Model any-to-any dan batasnya pada tanggal riset. Contoh Gemini Omni Flash: blog resmi hanya menjamin keluaran video sekarang dan menjanjikan keluaran gambar dan audio "in time"; klaim pramuka "klip video ±10 detik dengan audio" tidak ditemukan di blog, jadi tidak dipakai (R36).

## Penurunan & hitungan wajib
- Gambar \(H \times W\) dengan faktor kompresi f dan codebook K → \((H/f)(W/f)\) token, \(\log_2 K\) bit per token; contoh dua ukuran.
- Jumlah langkah generasi: autoregresif raster (satu per token), per skala, dan kepala diffusion (langkah denoising per token atau per gambar).
- Token video: frame × tinggi × lebar laten ÷ kompresi temporal; contoh klip 5 detik.

## Lab interaktif wajib
- **`lab-tiga-pola-3d` Tiga Pola Generasi Gambar** (3D). Tiga pipeline digambar sebagai rangkaian balok di ruang 3D: (a) token diskret autoregresif, (b) autoregresif + kepala diffusion, (c) LLM sebagai encoder + model diffusion terpisah. Klik komponen untuk peran, shape, dan contoh model terbuka. *Yang harus disadari:* "LLM yang bisa menggambar" bisa berarti tiga rancangan yang sangat berbeda.
- **`lab-vq-gambar` Gambar menjadi Token Diskret** (2D). Gambar sintetis kecil dipecah menjadi patch; codebook dilatih k-means di browser; tiap patch diganti indeks codebook; gambar direkonstruksi. Slider ukuran codebook dan patch; readout error dan bit per gambar. *Yang harus disadari:* setelah kuantisasi, gambar hanyalah deretan bilangan bulat seperti teks.
- **`lab-ar-gambar` Menggambar Token demi Token** (2D, simulasi). Model n-gram kecil atas token gambar (dihitung dari sekumpulan gambar sintetis) menghasilkan gambar baru token demi token dalam urutan raster; slider temperature. *Yang harus disadari:* mekanisme prediksi token berikutnya yang sama menghasilkan gambar; mutu bergantung pada model dan tokenizer, bukan pada mekanisme khusus.
- **`lab-kepala-diffusion` Token Diskret vs Kepala Diffusion** (2D, simulasi). Sasaran berupa distribusi titik 2D kontinu. Bandingkan: mendiskretkan lalu memilih kelas, dengan kepala diffusion yang men-denoise dari derau memakai score eksak. Readout error kuantisasi dan jumlah langkah. *Yang harus disadari:* kepala diffusion menghindari rugi kuantisasi dengan bayaran beberapa langkah tambahan.
- **`lab-anggaran-video` Anggaran Token Video** (2D, kalkulator). Durasi, resolusi, laju frame, kompresi spasial dan temporal → jumlah token dan perkiraan biaya komputasi relatif.

## Gambar & diagram wajib
- G1 Tiga pola berdampingan.
- G2 Tokenizer gambar: encode, kuantisasi, decode.
- G3 Urutan raster dan prediksi per skala.
- G4 Kepala diffusion pada keluaran LLM.
- G5 Tabel "dipublikasikan vs tidak" untuk model gambar tertutup.
- G6 Latent video spasio-temporal.

## Kode & fungsi wajib
- Tidak ada kartu fungsi wajib.
- Kode pendamping: `code/vq_gambar_mainan.py` (dijalankan), `code/ar_token_gambar.py` (n-gram atas token gambar; dijalankan), `code/hitung_token_video.py`.

## Aset nyata & tool eksternal
- `tabel-generasi`: model generasi gambar dan video terbuka dan tertutup dengan pola, lisensi, dan sumber.
- Rujukan silang ke kursus AI Image (VQ, diffusion, flow matching, DiT, model video).

## Deliverable riset
1. Contoh model terbuka untuk tiap pola dengan sumber primer (pramuka S2 §5c sebagai titik awal) dan apa yang membedakannya.
2. **Apa yang diungkap vendor tertutup** tentang model gambar dan video mereka pada tanggal riset: kutipan dokumentasi resmi; semua klaim arsitektur dari pihak ketiga ditandai spekulasi.
3. Rasio kompresi dan ukuran codebook tokenizer gambar pada model terbuka.
4. Model video dan world model terbuka pada tanggal riset: ukuran, lisensi (S2 §5d).
5. Tabel generasi (sidecar).
6. Resep data sintetis dan vektor uji untuk tiga lab simulasi.
7. Fakta yang bisa dipakai ulang dari kursus AI Image (`../AI Image/_swarm/FACTS.md` dan risetnya), dengan rujukan.

## Paper & sumber kunci
- van den Oord, Vinyals & Kavukcuoglu (2017), VQ-VAE; Esser, Rombach & Ommer (2021), VQGAN.
- Chameleon Team (2024); Tian dkk. (2024), VAR.
- Li dkk. (2024), MAR; Zhou dkk. (2024), Transfusion.
- Laporan teknis model gambar terbuka 2025–2026 (ID di pramuka S2 §5c).
- Dokumentasi resmi model gambar vendor tertutup.
- Video kandidat (S4 §5b): *But how do AI images and videos actually work?*.

## Miskonsepsi wajib dibahas
- "Model chat yang menggambar pasti memakai diffusion" atau "pasti autoregresif". Bila vendor tidak menyatakannya, kita tidak tahu.
- "Token gambar sama dengan piksel."
- "Model terpadu selalu lebih baik daripada pipeline terpisah."
- "Video hanyalah banyak gambar." Konsistensi waktu adalah inti kesulitannya.

## Batas cakupan
- Pemahaman gambar: M34. Teori diffusion, flow matching, VAE, dan model video secara rinci: kursus AI Image. World model interaktif dan aksi: M37. Decoding token: M26.
