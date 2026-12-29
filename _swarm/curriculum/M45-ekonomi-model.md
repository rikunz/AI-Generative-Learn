# M45 — Ekonomi LLM & Memilih Model

```json
{
  "code": "M45",
  "slug": "ekonomi-model",
  "title": "Ekonomi LLM & Memilih Model",
  "short": "Ekonomi & pemilihan model",
  "part": "p9",
  "level": "Menengah",
  "minutes": 135,
  "prereq": ["M39", "M40", "M44"],
  "wave": 7,
  "scope": "Uang di balik token: anatomi harga API, biaya per tugas sebagai satuan yang bermakna, tren harga yang tidak selalu turun, perbandingan model terbuka yang di-host sendiri dengan API, gambaran compute dan chip, serta kerangka memilih dan merutekan model.",
  "anchors": ["s-satuan-biaya", "s-anatomi-harga", "s-biaya-per-tugas", "s-tren-harga", "s-terbuka-vs-api", "s-compute-chip", "s-memilih-model", "s-routing"],
  "labs": [
    { "id": "lab-penjelajah-harga", "title": "Penjelajah Harga", "kind": ["2D", "aset nyata", "kalkulator"] },
    { "id": "lab-permukaan-biaya-3d", "title": "Permukaan Biaya", "kind": ["3D", "kalkulator"] },
    { "id": "lab-kapabilitas-vs-biaya", "title": "Kapabilitas vs Biaya per Tugas", "kind": ["2D", "aset nyata"] },
    { "id": "lab-tren-harga", "title": "Harga dari Waktu ke Waktu", "kind": ["2D", "aset nyata"] },
    { "id": "lab-pemilih-model", "title": "Pemilih Model", "kind": ["2D"] }
  ],
  "terms": ["Harga per token", "Biaya per tugas", "Tarif konteks panjang", "Mode batch", "Mode cepat", "Routing model", "Total biaya kepemilikan", "Harga kemampuan setara", "Belanja compute", "Biaya per permintaan", "Tebing harga", "Jendela latar", "Tarif off-peak", "Premi residensi data", "Kaskade model", "Titik impas", "Harga intro"],
  "fns": ["llm_mini.cost.biaya_permintaan", "llm_mini.cost.biaya_per_tugas", "llm_mini.cost.impas_host", "llm_mini.cost.routing_tak_sempurna", "llm_mini.cost.muat_tabel", "numpy.random.Generator.random", "numpy.ndarray.mean", "re.fullmatch", "numpy.where"],
  "assets": ["harga-snapshot", "leaderboard-snapshot"],
  "project": ["project/llm_mini/cost.py"],
  "videos": []
}
```

**Pertanyaan pemandu.** Flagship atau tier terhemat, API atau host sendiri? Bagaimana menghitungnya dengan angka, bukan perasaan?

## Tujuan belajar
1. Menghitung biaya satu permintaan dari komponen harganya: masukan, masukan ter-cache, keluaran, token thinking, tarif konteks panjang.
2. Menjelaskan diskon dan premi yang umum: batch, mode cepat, jendela latar. Nama dan cakupannya berbeda per vendor (R45): jendela latar hanya di OpenAI (background completion 2 jam −30% / 8 jam −40%); mode cepat bernama Fast mode di OpenAI dan Anthropic, Priority (1,8×) di Google, dan OpenAI juga punya Ultrafast.
3. Menjelaskan mengapa biaya per tugas lebih bermakna daripada harga per token, dan mengapa tokenizer berbeda membuat harga per token tidak sebanding.
4. Membaca tren harga: harga flagship bisa naik, sementara harga untuk kemampuan setara turun.
5. Membandingkan API dengan model terbuka yang di-host sendiri: biaya, privasi, kendali, beban operasi.
6. Menyebut fakta dasar compute dan chip yang memengaruhi harga, hanya dari sumber yang kuat.
7. Memilih model untuk suatu kebutuhan dengan kerangka yang transparan.
8. Merancang routing: tugas mudah ke tier hemat, tugas sulit ke tier atas.

## Outline
1. `s-satuan-biaya` Token, permintaan, tugas: tiga satuan dan kapan memakainya.
2. `s-anatomi-harga` Komponen harga dan pengubahnya; contoh hitung.
3. `s-biaya-per-tugas` Biaya per tugas di papan publik; pengaruh effort, panjang keluaran, dan kegagalan yang harus diulang.
4. `s-tren-harga` Deret harga beberapa keluarga; harga kemampuan setara; apa yang mendorongnya.
5. `s-terbuka-vs-api` Host sendiri vs API: titik impas, biaya tersembunyi, lisensi. Bagian ini cukup G4 plus kerangka keputusan TCO, lisensi, privasi, dan risiko vendor, dengan tautan ke lab self-host vs API milik M39 (bagian kapasitas dan biaya) supaya tidak tumpang-tindih.
6. `s-compute-chip` Compute sebagai bahan baku: dari chip ke harga token, secukupnya.
7. `s-memilih-model` Kerangka memilih: mutu yang dibutuhkan, latensi, biaya, privasi, modalitas, konteks, lisensi.
8. `s-routing` Routing dan kaskade; mengukur penghematan tanpa mengorbankan mutu.

## Penurunan & hitungan wajib
- Biaya permintaan = masukan baru × h₁ + masukan ter-cache × h₂ + tulis cache × h_tulis + (thinking + jawaban) × h₃, dengan lompatan tarif di atas ambang konteks bila vendornya punya tebing; tiga contoh. Tarif tulis cache: Anthropic 1,25× (5 menit) / 2× (1 jam), OpenAI 1,25× / 2,5×, Gemini 4 mulai 12 Jan 2027 (R45).
- Biaya per tugas dengan tingkat keberhasilan s dan percobaan ulang: biaya harapan = biaya per percobaan ÷ s.
- Penyesuaian perbandingan harga bila tokenizer menghasilkan x% lebih banyak token untuk teks yang sama.
- Penghematan routing: porsi tugas mudah p ke tier hemat dengan harga r kali lebih murah.

## Lab interaktif wajib
- **`lab-penjelajah-harga` Penjelajah Harga** (2D, aset nyata, kalkulator). Tabel harga bertanggal dari halaman resmi beberapa vendor. Slider token masukan, porsi cache, thinking, keluaran, serta tombol batch dan mode cepat; biaya per permintaan dihitung untuk tiap model berdampingan. *Yang harus disadari:* komponen yang paling menentukan sering token thinking dan keluaran, bukan masukan.
- **`lab-permukaan-biaya-3d` Permukaan Biaya** (3D, kalkulator). Permukaan biaya sebagai fungsi panjang konteks dan level effort untuk model terpilih, dengan tebing pada ambang tarif konteks panjang. Per 24 Des 2026 tebing hanya ada di OpenAI (272K), xAI (200K, inklusif), Claude Haiku 5.5 (100K), dan Gemini 3.1 Pro Preview (200K); Claude 4.6+ lainnya dan Gemini 4 bertarif datar dan ditampilkan sebagai pembanding (R45). *Yang harus disadari:* pada sebagian vendor biaya tidak naik mulus; tebing harga bisa dihindari dengan desain konteks, dan tidak semua vendor masih memakainya.
- **`lab-kapabilitas-vs-biaya` Kapabilitas vs Biaya per Tugas** (2D, aset nyata). Sebar model pada indeks kapabilitas terhadap biaya per tugas dari snapshot papan publik bertanggal; garis depan efisiensi digambar. Papan dengan biaya per tugas model Desember 2026 (Artificial Analysis, ARC Prize) melarang reproduksi, dan beberapa papan lain tidak menyatakan lisensi; mode utama memakai data berlisensi terbuka yang dipilih R45 (mis. Aider Polyglot, Apache-2.0) dan ECI Epoch, sedangkan angka papan lain hanya dikutip di prosa. *Yang harus disadari:* kebanyakan model tidak berada di garis depan; memilih di garis depan sesuai kebutuhan adalah keputusan yang rasional.
- **`lab-tren-harga` Harga dari Waktu ke Waktu** (2D, aset nyata). Deret harga flagship dan tier hemat beberapa keluarga dari halaman harga resmi; tombol "kemampuan setara" menampilkan pembanding bersumber. *Yang harus disadari:* "AI makin murah" benar untuk kemampuan tertentu, tidak untuk model terdepan.
- **`lab-pemilih-model` Pemilih Model** (2D). Pembaca mengisi kebutuhan; lab memberi kandidat tier dan jenis model beserta alasan dari aturan yang ditampilkan terbuka. Bukan rekomendasi merek; hasilnya kategori dan pertanyaan lanjutan.

## Gambar & diagram wajib
- G1 Anatomi harga satu permintaan.
- G2 Dari harga per token ke biaya per tugas.
- G3 Deret harga dua tahun.
- G4 Titik impas host sendiri vs API.
- G5 Rantai nilai: chip → pusat data → model → token.
- G6 Pohon keputusan pemilihan model.

## Kode & fungsi wajib
- Tidak ada kartu fungsi wajib.
- Proyek benang merah (pemilik): `project/llm_mini/cost.py` (kalkulator biaya permintaan dan tugas dari tabel harga berformat data, termasuk cache, thinking, tarif konteks panjang, batch; dijalankan dengan uji).
- Kode pendamping: `code/validasi_harga.py` (setiap baris snapshot punya URL dan tanggal), `code/simulasi_routing.py`.

## Aset nyata & tool eksternal
- `harga-snapshot`: tabel harga resmi bertanggal. `leaderboard-snapshot` (dipakai bersama M40).

## Deliverable riset
1. **Snapshot harga** (sidecar) dari halaman resmi tiap vendor pada tanggal riset: semua komponen harga, ambang konteks panjang, diskon dan premi, dengan URL. Titik awal: pramuka S1 §8.1; setiap angka dibuka ulang.
2. Deret harga historis per keluarga dari halaman resmi atau arsipnya, bertanggal.
3. Biaya per tugas dari papan publik (bertanggal, dengan syarat pemakaian data).
4. Bukti perbedaan jumlah token antar tokenizer dan generasi (dokumentasi resmi).
5. Kajian tren harga untuk kemampuan setara dari sumber primer, dengan metodologinya; angka dari sumber sekunder ditandai.
6. Angka dasar untuk kalkulator host sendiri (harga sewa GPU bertanggal, throughput bersumber atau asumsi berlabel).
7. Fakta compute dan chip hanya yang bersumber kuat; angka belanja modal yang saling bertentangan antar sumber tidak dipakai sebagai fakta.
8. Aturan `lab-pemilih-model` beserta alasan tiap aturan.

## Paper & sumber kunci
- Halaman harga dan dokumentasi resmi vendor.
- Papan publik yang melaporkan biaya per tugas.
- Kajian tren harga inferensi dari lembaga riset yang mempublikasikan datanya.
- Laporan teknis yang merinci biaya training (lihat M16).

## Miskonsepsi wajib dibahas
- "Harga per juta token cukup untuk membandingkan model."
- "Harga AI selalu turun."
- "Model termahal selalu pilihan teraman."
- "Host sendiri gratis karena modelnya terbuka."
- "Token thinking tidak ditagih."

## Batas cakupan
- Biaya training: M16. Biaya serving dan kapasitas: M39. Prompt caching sebagai teknik: M27. Mengapa model kuat: M44. Kontrol biaya dalam operasi: M46.
