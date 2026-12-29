# M21 — Di Luar Transformer Autoregresif: SSM, Diffusion LM, Loop & Memori

```json
{
  "code": "M21",
  "slug": "arsitektur-alternatif",
  "title": "Di Luar Transformer Autoregresif: SSM, Diffusion LM, Loop & Memori",
  "short": "Arsitektur alternatif",
  "part": "p4",
  "level": "Lanjut",
  "minutes": 165,
  "prereq": ["M13", "M18"],
  "wave": 3,
  "scope": "Peta arsitektur di luar Transformer autoregresif: state-space model dan RNN generasi baru, diffusion language model, model berulang-kedalaman dan loop, memori saat inferensi, model tingkat byte, dan prediksi di ruang embedding. Mana yang sudah dikirim dalam produk dan mana yang masih riset.",
  "anchors": ["s-peta-alternatif", "s-ssm", "s-rnn-baru", "s-diffusion-lm", "s-loop", "s-memori-inferensi", "s-byte-jepa", "s-status"],
  "labs": [
    { "id": "lab-ar-vs-diffusion-3d", "title": "Kiri-ke-Kanan vs Menyempurnakan Sekaligus", "kind": ["3D", "simulasi"] },
    { "id": "lab-denoise-teks", "title": "Diffusion Teks dengan Denoiser Eksak", "kind": ["2D"] },
    { "id": "lab-ssm-state", "title": "State Selektif", "kind": ["2D", "simulasi"] },
    { "id": "lab-loop-kedalaman", "title": "Kedalaman dari Pengulangan", "kind": ["2D", "kalkulator"] },
    { "id": "lab-peta-status", "title": "Riset atau Sudah Dikirim?", "kind": ["2D", "aset nyata"] }
  ],
  "terms": ["State-space model", "Mamba", "RWKV", "xLSTM", "Diffusion language model", "Masked diffusion", "Generasi non-autoregresif", "Loop Transformer", "Recurrent depth", "Memori saat inferensi", "Model tingkat byte", "JEPA", "Selective scan", "Zero-order hold", "Total correlation", "Sampler entropy-bound", "Uniform diffusion", "Remasking", "Kanvas diffusion", "NFE", "Kedalaman efektif", "Surprise (Titans)", "Patch dinamis", "SSM hibrida"],
  "fns": ["transformers.MambaConfig", "transformers.MambaForCausalLM", "transformers.Mamba2Config", "transformers.Mamba2ForCausalLM", "transformers.RwkvConfig", "transformers.RwkvForCausalLM", "transformers.xLSTMConfig", "transformers.xLSTMForCausalLM", "transformers.JambaConfig", "transformers.JambaForCausalLM", "transformers.NemotronHConfig", "transformers.BltConfig", "transformers.Inkling2LoopTextConfig", "transformers.EntropyBoundSampler", "transformers.EntropyBoundSamplerConfig", "torch.is_tensor", "torch.sort", "torch.Tensor.scatter", "torch.rand", "torch.full_like", "numpy.unique", "numpy.bincount"],
  "assets": ["tabel-alternatif"],
  "project": [],
  "videos": []
}
```

**Pertanyaan pemandu.** Apakah "prediksi token berikutnya dengan attention" satu-satunya jalan, dan apa yang sudah benar-benar menggantikannya?

## Tujuan belajar
1. Memetakan keluarga arsitektur alternatif menurut hal yang diubahnya: mixer urutan, arah generasi, kedalaman, memori, satuan masukan, atau objektif.
2. Menjelaskan state-space model selektif: state berukuran tetap, update bergantung masukan, biaya linear.
3. Menjelaskan diffusion language model: proses masking maju, denoiser, penyempurnaan paralel berulang, dan komprominya terhadap autoregresi.
4. Menjelaskan model berulang-kedalaman dan loop: bobot yang sama dipakai berkali-kali untuk menambah kedalaman efektif.
5. Menjelaskan modul memori yang belajar saat inferensi dan bedanya dari konteks biasa.
6. Menjelaskan model tingkat byte dan pendekatan prediksi di ruang embedding pada tingkat gagasan.
7. Menilai status tiap keluarga dengan bukti: riset, sudah dikirim, atau ditinggalkan.

## Outline
1. `s-peta-alternatif` Enam sumbu perubahan dan letak tiap keluarga.
2. `s-ssm` State-space model: dari sistem linear ke update selektif; hibrida dengan attention dan MoE.
3. `s-rnn-baru` RNN generasi baru (RWKV, xLSTM): apa yang diperbaiki dari LSTM.
4. `s-diffusion-lm` Diffusion untuk teks: mengapa lebih sulit dari gambar, masked diffusion, penyempurnaan per blok, kualitas dan kecepatan terhadap autoregresi. Kotak pembeda wajib: tidak semua diffusion teks adalah masked diffusion; DiffusionGemma memakai uniform/multinomial diffusion ("uses multinomial (or uniform) diffusion rather than masked diffusion", arXiv 2608.00146) dengan kanvas awal berupa token acak.
5. `s-loop` Recurrent depth dan loop: jaringan mungil berulang untuk teka-teki beserta kritiknya; loop di model besar.
6. `s-memori-inferensi` Memori yang diperbarui saat inferensi.
7. `s-byte-jepa` Model tingkat byte dan prediksi di ruang embedding.
8. `s-status` Peta status bertanggal dan cara membaca klaim arsitektur baru.

## Penurunan & hitungan wajib
- Rekurensi state-space diskret \(h_t = A_t h_{t-1} + B_t x_t\), \(y_t = C_t h_t + D x_t\), dengan \(A_t, B_t, C_t\) bergantung masukan (Mamba, arXiv 2312.00752 dan `modeling_mamba.py` transformers 5.27.1); bentuk \(y_t = C h_t\) dengan C tetap hanya berlaku untuk SSM LTI. Memori konstan terhadap panjang.
- Masked diffusion: peluang token ter-mask pada waktu t, objektif rekonstruksi berbobot, dan jumlah evaluasi model untuk menghasilkan N token dalam k langkah dibanding N langkah autoregresif.
- Kedalaman efektif model loop: layer awal + layer loop × jumlah siklus + layer akhir; parameter tidak bertambah.

## Lab interaktif wajib
- **`lab-ar-vs-diffusion-3d` Kiri-ke-Kanan vs Menyempurnakan Sekaligus** (3D, simulasi). Sumbu posisi token, sumbu langkah, dan tinggi = keyakinan. Lintasan autoregresif mengisi satu token per langkah; lintasan diffusion membuka banyak token sekaligus lalu memperbaikinya. Slider jumlah langkah. *Yang harus disadari:* diffusion menukar jumlah langkah dengan paralelisme; sedikit langkah berarti cepat tetapi kurang teliti.
- **`lab-denoise-teks` Diffusion Teks dengan Denoiser Eksak** (2D). Kalimat Bahasa Mini di-mask menurut jadwal; denoiser **eksak** (dihitung dari tata bahasa Bahasa Mini, tanpa model terlatih) mengisi mask dalam k langkah. Bandingkan kualitas untuk k berbeda dan urutan pembukaan berbeda. *Yang harus disadari:* bahkan dengan denoiser sempurna, membuka terlalu banyak token sekaligus merusak koherensi karena token dipilih secara terpisah.
- **`lab-ssm-state` State Selektif** (2D, simulasi). Sekuens masuk ke rekurensi berstate tetap dengan gerbang yang bisa diatur; grafik seberapa lama sebuah token bertahan di state, dibanding attention yang menyimpan semuanya.
- **`lab-loop-kedalaman` Kedalaman dari Pengulangan** (2D, kalkulator). Susun layer awal, blok loop, jumlah siklus, layer akhir; lab menghitung kedalaman efektif, parameter, dan biaya komputasi. Preset utama: Inkling 2 Mini (Thinking Machines, 20 Nov 2026, Apache-2.0), yang semantik loop-nya terverifikasi dari blog resmi dan kode transformers 5.27.1 (R21); preset lain (mis. GLM-5.4) diberi catatan bagian yang belum terverifikasi.
- **`lab-peta-status` Riset atau Sudah Dikirim?** (2D, aset nyata). Tabel keluarga × status × bukti × tanggal, bisa disaring. Setiap baris menaut ke sumber primer.

## Gambar & diagram wajib
- G1 Peta enam sumbu perubahan.
- G2 Rekurensi state-space vs attention.
- G3 Proses maju dan balik diffusion teks.
- G4 Blok loop dan kedalaman efektif.
- G5 Tabel status bertanggal.

## Kode & fungsi wajib
- Tidak ada kartu fungsi wajib; bila riset menemukan kelas arsitektur ini di library terpasang, tambahkan kartunya.
- Kode pendamping: `code/masked_diffusion_mini.py` (jadwal mask + denoiser eksak Bahasa Mini; dijalankan), `code/ssm_rekurensi.py` (dijalankan), `code/introspeksi_alternatif.py` (model mini acak dari konfigurasi arsitektur alternatif yang tersedia di library; label campuran: `[introspeksi]` untuk daftar kelas, `[dijalankan]` untuk ukuran cache dari forward model mini bobot acak).

## Aset nyata & tool eksternal
- `tabel-alternatif`: tabel status bersumber.

## Deliverable riset
1. **Tabel status** (sidecar JSON): untuk tiap keluarga: gagasan inti satu kalimat, paper kunci dengan arXiv ID dan tanggal, status pada tanggal riset (riset, dikirim dalam produk atau bobot terbuka, ditinggalkan), bukti, URL primer. Titik awal: pramuka S2 §4.
2. Diffusion LM: rumus masked diffusion dari paper asli; model terbuka dan komersial yang ada, lisensi, dan angka kualitas terhadap pembanding autoregresif dengan kondisi; cara penyempurnaan per blok bekerja menurut sumber primer.
3. State-space model: rekurensi selektif dari paper asli; model hibrida yang dirilis; hasil perbandingan yang adil.
4. Recurrent depth: klaim, lalu kritik pihak independen (S2 §4) berdampingan; model besar yang memakai loop dan apa yang benar-benar terbaca dari sumber primer.
5. Memori saat inferensi, model tingkat byte, prediksi di ruang embedding: satu paragraf bersumber masing-masing.
6. Algoritma denoiser eksak Bahasa Mini (peluang token ter-mask bersyarat token terbuka) dan vektor uji.
7. Kelas arsitektur alternatif yang tersedia di `transformers` terpasang (introspeksi; S3 §1.3 sebagai petunjuk).

## Paper & sumber kunci
- Gu & Dao (2023), Mamba, dan penerusnya.
- Austin dkk. (2021), D3PM; Lou, Meng & Ermon (2023), SEDD; Sahoo dkk. (2024), MDLM; Nie dkk. (2025), LLaDA.
- Peng dkk., RWKV; Beck dkk. (2024), xLSTM.
- Hao dkk. (2024), Coconut (dirujuk; rincian di M25).
- Paper model berulang-kedalaman dan analisis kritisnya (ID di pramuka S2 §4).
- Pagnoni dkk. (2024), Byte Latent Transformer.
- Video kandidat (S4 §5b): *Mamba and S4 Explained* (Umar Jamil).

## Miskonsepsi wajib dibahas
- "Arsitektur baru X sudah menggantikan Transformer." Yang terjadi adalah hibrida.
- "Diffusion LM selalu lebih cepat." Bergantung pada jumlah langkah dan kualitas yang dituntut.
- "State berukuran tetap berarti mengingat tanpa batas."
- "Kalau belum dipakai flagship, berarti idenya gagal."

## Batas cakupan
- Linear attention dan attention jarang yang sudah arus utama: M18. RNN dan LSTM klasik: M08. Penalaran laten sebagai bagian reasoning: M25. Diffusion untuk gambar: M36 dan kursus AI Image.
