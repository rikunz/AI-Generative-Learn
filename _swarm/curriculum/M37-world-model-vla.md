# M37 — World Model & Vision-Language-Action

```json
{
  "code": "M37",
  "slug": "world-model-vla",
  "title": "World Model & Vision-Language-Action",
  "short": "World model & VLA",
  "part": "p7",
  "level": "Lanjut",
  "minutes": 135,
  "prereq": ["M26", "M34"],
  "wave": 6,
  "scope": "Dari token ke tindakan di dunia fisik dan simulasi: world model yang memprediksi keadaan berikutnya, model vision-language-action yang mengeluarkan aksi robot, token aksi vs action expert kontinu, arsitektur dua sistem, dan status bidang ini pada tanggal riset.",
  "anchors": ["s-dari-token-ke-aksi", "s-world-model", "s-prediksi-laten", "s-vla", "s-token-aksi", "s-action-expert", "s-dua-sistem", "s-data-robot", "s-status-embodied"],
  "labs": [
    { "id": "lab-world-model-grid", "title": "World Model di Dunia Kotak", "kind": ["2D", "simulasi"] },
    { "id": "lab-token-aksi", "title": "Aksi menjadi Token", "kind": ["2D"] },
    { "id": "lab-lengan-3d", "title": "Lengan Robot Mengikuti Aksi", "kind": ["3D", "simulasi"] },
    { "id": "lab-dua-sistem", "title": "Sistem Lambat & Sistem Cepat", "kind": ["2D", "simulasi"] },
    { "id": "lab-peta-embodied", "title": "Peta Model Embodied", "kind": ["2D", "aset nyata"] }
  ],
  "terms": ["World model", "Vision-language-action", "Token aksi", "Action chunking", "Action expert", "Embodied AI", "Galat bertumpuk", "Arsitektur dua sistem", "Sim-to-real", "Teleoperasi", "World action model", "Flow matching"],
  "fns": ["numpy.digitize", "numpy.linspace", "numpy.floor", "scipy.fft.dct", "scipy.fft.idct", "numpy.atleast_2d", "numpy.stack", "numpy.empty_like", "torch.distributions.Beta", "collections.deque"],
  "assets": ["tabel-embodied"],
  "project": [],
  "videos": []
}
```

**Pertanyaan pemandu.** Jika model bisa memprediksi token berikutnya, bisakah ia memprediksi keadaan dunia berikutnya, dan memilih tindakan untuk mengubahnya?

Modul penutup bagian multimodal. Ia pendek dan berupa peta: tujuannya agar pembaca mengenali ke mana gagasan "segala sesuatu adalah token" dibawa, tanpa berpura-pura menjadi kursus robotika.

## Tujuan belajar
1. Menjelaskan world model: model yang memprediksi pengamatan atau keadaan berikutnya bersyarat tindakan, dan kegunaannya untuk perencanaan dan simulasi.
2. Menjelaskan galat bertumpuk pada rollout panjang.
3. Membedakan prediksi di ruang piksel dari prediksi di ruang laten.
4. Menjelaskan model vision-language-action: VLM yang keluarannya tindakan.
5. Menjelaskan dua cara mengeluarkan aksi: token aksi diskret dan action expert kontinu berbasis flow matching.
6. Menjelaskan arsitektur dua sistem: perencana lambat dan pengendali cepat.
7. Menjelaskan dari mana data robot berasal dan mengapa ia langka.
8. Membaca status bidang ini dengan jujur: apa yang sudah bekerja, apa yang masih demo.

## Outline
1. `s-dari-token-ke-aksi` Dari teks ke tindakan: tool call sebagai aksi digital, lalu aksi fisik.
2. `s-world-model` World model: definisi, pemakaian untuk perencanaan, world model interaktif yang dihasilkan model generatif.
3. `s-prediksi-laten` Memprediksi di ruang laten alih-alih piksel; alasan dan contohnya.
4. `s-vla` VLA: masukan kamera dan instruksi, keluaran aksi; hubungan dengan VLM.
5. `s-token-aksi` Aksi kontinu didiskretkan menjadi token; resolusi; potongan aksi.
6. `s-action-expert` Kepala aksi kontinu dengan flow matching; mengapa gerakannya lebih halus.
7. `s-dua-sistem` Penalaran berfrekuensi rendah dan kendali berfrekuensi tinggi.
8. `s-data-robot` Teleoperasi, simulasi, video manusia; masalah sim-to-real.
9. `s-status-embodied` Peta model pada tanggal riset; terbuka vs tertutup; batas klaim.

## Penurunan & hitungan wajib
- Galat bertumpuk: bila galat per langkah ε dan dinamika memperbesarnya dengan faktor λ, galat setelah n langkah tumbuh sebanding \(\varepsilon\,\tfrac{\lambda^n - 1}{\lambda - 1}\); contoh angka.
- Diskretisasi aksi berdimensi D menjadi B bin per dimensi: jumlah token per langkah, galat kuantisasi maksimum.
- Anggaran waktu dua sistem: perencana f₁ Hz dan pengendali f₂ Hz; berapa langkah kendali per satu keputusan perencana.

## Lab interaktif wajib
- **`lab-world-model-grid` World Model di Dunia Kotak** (2D, simulasi). Dunia kotak kecil dengan dinamika sederhana. World model tabular dibangun dari pengamatan (menghitung transisi, tanpa jaringan), lalu dipakai merencanakan lewat rollout. Bandingkan rencana di dalam model dengan hasil di dunia sebenarnya saat jumlah data dan panjang rollout diubah. *Yang harus disadari:* model dunia yang sedikit salah menghasilkan rencana yang makin melenceng seiring panjang rollout.
- **`lab-token-aksi` Aksi menjadi Token** (2D). Lintasan aksi kontinu didiskretkan ke bin lalu dikembalikan; slider jumlah bin dan panjang potongan aksi; grafik galat dan jumlah token per detik. *Yang harus disadari:* aksi bisa diperlakukan sebagai "bahasa" lain, dengan kompromi resolusi terhadap panjang sekuens.
- **`lab-lengan-3d` Lengan Robot Mengikuti Aksi** (3D, simulasi). Lengan tiga sendi di ruang 3D menjalankan lintasan yang sama dari dua sumber: token aksi diskret dan lintasan halus bergaya action expert. Halaman menyatakan bahwa lintasan halus itu simulasi **bentuk keluaran** (potongan kontinu 50 Hz), bukan hasil menjalankan model flow matching (R37). Readout kehalusan dan galat ujung lengan. *Yang harus disadari:* perbedaan cara mengeluarkan aksi terlihat langsung pada gerakan.
- **`lab-dua-sistem` Sistem Lambat & Sistem Cepat** (2D, simulasi). Diagram waktu perencana lambat dan pengendali cepat; slider frekuensi dan latensi perencana; lihat kapan pengendali kehabisan rencana.
- **`lab-peta-embodied` Peta Model Embodied** (2D, aset nyata). Tabel world model dan VLA dengan tanggal, organisasi, desain aksi, ukuran, lisensi, dan sumber primer; bisa disaring terbuka atau tertutup.

## Gambar & diagram wajib
- G1 Spektrum aksi: tool call → kendali komputer → robot.
- G2 World model sebagai prediktor keadaan berikutnya.
- G3 VLA: dari kamera dan instruksi ke aksi.
- G4 Token aksi vs action expert.
- G5 Arsitektur dua sistem.
- G6 Sumber data robot.

## Kode & fungsi wajib
- Tidak ada kartu fungsi wajib.
- Kode pendamping: `code/world_model_tabular.py` (dijalankan), `code/diskretisasi_aksi.py` (dijalankan), `code/kinematika_lengan.py` (kinematika maju tiga sendi untuk lab; dijalankan).

## Aset nyata & tool eksternal
- `tabel-embodied`: tabel bersumber world model dan VLA.

## Deliverable riset
1. **Tabel embodied** (sidecar): world model dan VLA penting sampai tanggal riset dengan organisasi, tanggal, desain, ukuran, lisensi, ketersediaan bobot, URL primer (pramuka S2 §5d–§5e sebagai titik awal; setiap baris dibuka ulang). Koreksi R37 atas pramuka: port LeRobot π0/π0.5 berlabel lisensi `gemma` (bukan Apache-2.0); belum ada bobot π0.7 di README openpi per 24 Des 2026; GR00T N1.7 kini General Availability dengan 16 layer DiT (bukan 32); repo Cosmos3 dibuat 2026-03-10 dan diluncurkan publik 2026-05-31. Istilah "World action model" (DreamZero, GR00T 2, glosarium NVIDIA) dan "Flow matching" kini milik modul ini.
2. Desain token aksi dan action expert dari paper asli; angka frekuensi kendali yang dilaporkan.
3. World model interaktif dan prediktor laten: apa yang diklaim dan ketersediaannya.
4. Istilah baru yang muncul di bidang ini pada tahun riset dan artinya menurut sumber primer.
5. Spesifikasi dunia kotak, lengan tiga sendi, dan vektor uji lab.
6. Sumber data robot terbuka dan ukurannya.

## Paper & sumber kunci
- Ha & Schmidhuber (2018), World Models.
- Brohan dkk. (2023), RT-2; Kim dkk. (2024), OpenVLA.
- Black dkk. (2024), π0, dan penerusnya.
- Bruce dkk. (2024), Genie, dan penerusnya.
- Assran dkk. (2025), V-JEPA 2.
- Laporan dan blog resmi model embodied 2026 (daftar di pramuka S2 §5e).

## Miskonsepsi wajib dibahas
- "Robot humanoid sudah bisa mengerjakan apa saja karena LLM sudah pintar."
- "World model berarti model memahami fisika."
- "VLA hanyalah chatbot yang dipasang di robot."
- "Video demo mencerminkan keandalan sehari-hari."

## Batas cakupan
- Pemahaman visual: M34. Generasi video: M36. Tool use dan agent digital: M31–M33. RL dasar: M24. Robotika klasik, kontrol, dan visi 3D tidak dibahas.
