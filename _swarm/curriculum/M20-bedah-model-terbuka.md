# M20 — Bedah Model Terbuka: dari config.json ke Diagram

```json
{
  "code": "M20",
  "slug": "bedah-model-terbuka",
  "title": "Bedah Model Terbuka: dari config.json ke Diagram",
  "short": "Bedah model terbuka",
  "part": "p4",
  "level": "Lanjut",
  "minutes": 180,
  "prereq": ["M17", "M18", "M19"],
  "wave": 3,
  "scope": "Keterampilan membedah model nyata: membaca config.json dan model card, menggambar arsitekturnya, menghitung parameter sampai cocok persis dengan angka resmi, lalu menerapkannya pada model terbuka 2019–2026, termasuk komponen baru seperti n-gram embedding dan multi-token prediction.",
  "anchors": ["s-baca-config", "s-hitung-persis", "s-objek-bedah", "s-engram", "s-mtp", "s-lisensi-format", "s-yang-tak-terlihat", "s-latihan-bedah"],
  "labs": [
    { "id": "lab-penampil-config-3d", "title": "Dari config.json ke Menara 3D", "kind": ["3D", "aset nyata", "kalkulator"] },
    { "id": "lab-hitung-persis", "title": "Harus Cocok Sampai Satuan", "kind": ["2D", "kalkulator", "aset nyata"] },
    { "id": "lab-banding-model", "title": "Apa Bedanya Dua Model Ini?", "kind": ["2D", "aset nyata"] },
    { "id": "lab-porsi-embedding", "title": "Porsi Embedding", "kind": ["2D", "aset nyata"] },
    { "id": "lab-tebak-model", "title": "Tebak Model dari Konfigurasinya", "kind": ["2D", "aset nyata"] }
  ],
  "terms": ["config.json", "Metadata safetensors", "Buffer", "N-gram embedding", "Multi-token prediction", "Draft head", "Lisensi model", "Model gated", "Pola jenis layer"],
  "fns": ["transformers.AutoConfig.from_pretrained", "huggingface_hub.model_info", "huggingface_hub.hf_hub_download", "torch.remainder", "transformers.models.qwen4_moe.modeling_qwen4_moe._build_layer_multipliers", "transformers.models.qwen4_moe.modeling_qwen4_moe._find_nth_prime_after"],
  "assets": ["konfig-model"],
  "project": ["project/llm_mini/inspect_config.py"],
  "videos": []
}
```

**Pertanyaan pemandu.** Diberi sebuah `config.json`, bisakah kamu menggambar modelnya dan menghitung parameternya sampai angka terakhir?

Ini modul "membedah" pertama yang diminta pemilik kursus: pembaca diperlakukan seperti peneliti yang menerima model baru dan harus memahaminya dari berkas resmi, bukan dari ringkasan orang lain.

## Tujuan belajar
1. Membaca `config.json`: dimensi, jumlah layer dan head, KV head, ukuran FFN atau expert, vocabulary, panjang konteks, skema posisi, jenis layer.
2. Menghitung parameter per komponen dari konfigurasi dan mencocokkannya persis dengan metadata bobot, termasuk menjelaskan selisih yang muncul (buffer, embedding tersimpan dua kali, bias tersembunyi).
3. Menggambar arsitektur sebuah model dari konfigurasinya.
4. Membedah minimal enam model lintas generasi dan menyebut apa yang benar-benar berbeda di antara mereka.
5. Menjelaskan komponen baru 2026 yang terlihat di konfigurasi: n-gram embedding, multi-token prediction dan draft head, variasi jalur residual.
6. Membaca lisensi dan format rilis (presisi, kuantisasi per modul), dan membedakan repositori resmi dari mirror.
7. Menyatakan dengan jujur apa yang tidak bisa diketahui tentang model tertutup.

## Outline
1. `s-baca-config` Anatomi `config.json` dan model card; field yang selalu ada dan field khas keluarga; konfigurasi vs kode.
2. `s-hitung-persis` Metode hitung: embedding, per layer (attention, FFN atau MoE, norm), norm akhir, kepala keluaran; mencocokkan dengan metadata; daftar jebakan.
3. `s-objek-bedah` Bedah berurutan: GPT-2 small → model kecil gaya Llama → model MoE kecil berlisensi permisif → flagship terbuka 2026 (dipilih saat riset; utamakan lisensi Apache-2.0 atau MIT dan tata letak layer yang dipublikasikan).
4. `s-engram` N-gram embedding di dalam model: tabel lookup besar sebagai "memori bersyarat", pelengkap MoE.
5. `s-mtp` Multi-token prediction sebagai objektif tambahan dan sebagai draft head untuk speculative decoding (rinci di M26 dan M39).
6. `s-lisensi-format` Lisensi (permisif, komunitas, kustom, gated) dan format rilis; mengapa lisensi dicatat per checkpoint.
7. `s-yang-tak-terlihat` Model tertutup: apa yang dipublikasikan, apa yang tidak, dan cara menulisnya tanpa berspekulasi.
8. `s-latihan-bedah` Latihan terpandu: satu model yang belum dibahas, dari berkas resmi sampai diagram dan hitungan.

## Penurunan & hitungan wajib
- Rumus parameter per layer gaya Llama: attention \(d\,(H d_h) + 2 d\,(K d_h) + (H d_h)\,d\), SwiGLU \(3\,d\,d_{ff}\), dua norm \(2d\); ditambah embedding dan norm akhir. Rumus ini hanya cocok untuk model dense klasik; hibrida 2026 (Gated DeltaNet, CSA/HCA, mHC, n-gram embedding, gated residual) diurai dari header safetensors atau kode resmi (R20).
- GPT-2 small sampai 124.439.808 dan penjelasan angka metadata yang lebih besar.
- Satu model MoE: total dan aktif dari konfigurasi, dicocokkan dengan kartu model.
- Porsi embedding terhadap total untuk lima model.

## Lab interaktif wajib
- **`lab-penampil-config-3d` Dari config.json ke Menara 3D** (3D, aset nyata, kalkulator). Pilih preset atau tempel `config.json`. Lab membangun menara layer 3D dengan warna per jenis layer (attention penuh, lokal, linear, jarang, terkompresi seperti HCA DeepSeek-V4, MLA; FFN, MoE, atau MoE ber-hash), menampilkan shape dan parameter per komponen dari rumus, dan total. *Yang harus disadari:* seluruh arsitektur bisa direkonstruksi dari satu berkas teks pendek.
- **`lab-hitung-persis` Harus Cocok Sampai Satuan** (2D, kalkulator, aset nyata). Pembaca menyusun hitungan per komponen; lab menunjukkan selisih terhadap angka resmi sampai nol. Jebakan sengaja disertakan: buffer mask, kepala keluaran yang tersimpan ganda, parameter normalisasi tambahan. *Yang harus disadari:* selisih kecil selalu punya penjelasan, dan mencarinya mengajarkan arsitektur lebih baik daripada membaca ringkasan.
- **`lab-banding-model` Apa Bedanya Dua Model Ini?** (2D, aset nyata). Dua konfigurasi berdampingan; hanya field yang berbeda yang disorot, dikelompokkan (mixer urutan, posisi, FFN atau MoE, tokenizer, konteks).
- **`lab-porsi-embedding` Porsi Embedding** (2D, aset nyata). Batang porsi embedding, attention, FFN atau MoE, dan komponen lain untuk beberapa model; termasuk model yang sepertiga bobot tersimpannya adalah tabel n-gram. Catatan R20: "10 juta" pada n-gram embedding Qwen4 adalah ukuran tabel dasar per head (16 head berukuran bilangan prima, total 160.003.584 baris), bukan jumlah n-gram.
- **`lab-tebak-model` Tebak Model dari Konfigurasinya** (2D, aset nyata). Kuis: potongan konfigurasi tanpa nama; pembaca menebak keluarga dan generasinya, lalu melihat petunjuk yang membedakannya.

## Gambar & diagram wajib
- G1 Peta field `config.json` ke bagian arsitektur.
- G2 Alur hitung parameter dan titik rawan selisih.
- G3 Enam model berdampingan dalam skala yang sama.
- G4 N-gram embedding sebagai jalur lookup di samping jalur token.
- G5 Multi-token prediction dan draft head.
- G6 Peta lisensi model terbuka.

## Kode & fungsi wajib
- Kartu fungsi: `meta.fns`.
- Proyek benang merah (pemilik): `project/llm_mini/inspect_config.py` (konfigurasi → rincian parameter per komponen; dijalankan; hasilnya harus cocok dengan angka resmi untuk model acuan).
- Kode pendamping: `code/unduh_config.py` (mengambil konfigurasi dan metadata tanpa mengunduh bobot; dijalankan), `code/bedah_<model>.py` untuk tiap objek bedah (hitungan langkah demi langkah dengan `assert`).

## Aset nyata & tool eksternal
- `konfig-model`: konfigurasi dan metadata resmi semua preset (sumber dan tanggal unduh tercatat).
- Tool yang ditautkan: Netron dan Model Explorer untuk graf; galeri arsitektur pihak ketiga sebagai pembanding.

## Deliverable riset
1. **Paket konfigurasi** (sidecar JSON): konfigurasi resmi dan metadata bobot untuk 16 model dari 2019 sampai tanggal riset (R20 mengumpulkan 21; lima tambahan opsional), masing-masing dengan URL, tanggal unduh, lisensi, dan keterangan resmi atau mirror. Titik awal: pramuka S2 §3A–§3B.
2. Hitungan parameter yang **cocok persis** untuk minimal enam model, dengan penjelasan tiap selisih (S2 §3C sebagai petunjuk; dihitung ulang).
3. Pemilihan objek bedah utama: dua model berlisensi permisif yang tata letak layernya dipublikasikan, plus dua flagship; alasan pemilihan dan batas informasi tiap model.
4. N-gram embedding: sumber primer, definisi, ukuran pada model pemakai, cara pemasangannya sejauh terbaca dari sumber primer.
5. Multi-token prediction: paper asal, model pemakai, jumlah modul, dan bukti pemakaiannya sebagai draft head (yang hanya tafsir nama repositori ditandai).
6. Tabel lisensi per checkpoint dan format rilis.
7. Arti setiap field konfigurasi yang dipakai lab; field yang artinya belum terverifikasi masuk §15, tidak ditebak.
8. Apa yang dipublikasikan vendor tertutup tentang arsitektur (hampir tidak ada): kutipan dan sumber (S1 §4).

## Paper & sumber kunci
- Model card, `config.json`, dan laporan teknis tiap objek bedah (sumber utama modul ini).
- Radford dkk. (2019) GPT-2; Touvron dkk. (2023) LLaMA.
- Gloeckle dkk. (2024), multi-token prediction.
- Paper n-gram embedding modern (ID di pramuka S2 §1; dibuka ulang).
- Raschka, galeri arsitektur LLM (sekunder, untuk pembanding diagram).

## Miskonsepsi wajib dibahas
- "Jumlah parameter di nama model selalu sama dengan isi berkasnya."
- "Dua model berukuran sama pasti berarsitektur sama."
- "Ringkasan blog cukup; tidak perlu membuka konfigurasi."
- "Arsitektur model tertutup bisa disimpulkan dari perilakunya."

## Batas cakupan
- Rumus dasar blok: M12. KV cache dan attention efisien: M17–M18. MoE: M19. Arsitektur non-autoregresif: M21. Kuantisasi dan format bobot rinci: M38. Mengapa model frontier kuat: M44.
