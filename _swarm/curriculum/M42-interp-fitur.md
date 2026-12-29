# M42 — Interpretability II: Superposition, SAE, Attribution Graph & Steering

```json
{
  "code": "M42",
  "slug": "interp-fitur",
  "title": "Interpretability II: Superposition, SAE, Attribution Graph & Steering",
  "short": "Interpretability II",
  "part": "p9",
  "level": "Lanjut",
  "minutes": 195,
  "prereq": ["M41"],
  "wave": 7,
  "scope": "Dari neuron ke fitur: polisemantik dan superposition, sparse autoencoder, transcoder dan attribution graph, steering dan vektor persona, riset introspeksi, serta kritik dan hasil negatif yang membentuk arah bidang ini pada 2025–2026.",
  "anchors": ["s-polisemantik", "s-superposition", "s-sae", "s-membaca-fitur", "s-transcoder-graf", "s-steering", "s-introspeksi", "s-kritik", "s-tool-fitur", "s-peta-riset"],
  "labs": [
    { "id": "lab-toy-superposition", "title": "Toy Model of Superposition", "kind": ["2D", "training live"] },
    { "id": "lab-fitur-3d", "title": "Fitur sebagai Arah di Ruang 3D", "kind": ["3D", "training live"] },
    { "id": "lab-penjelajah-fitur", "title": "Penjelajah Fitur SAE", "kind": ["2D", "aset nyata"] },
    { "id": "lab-sae-mini", "title": "Melatih SAE Mini", "kind": ["2D", "training live", "aset nyata"] },
    { "id": "lab-steering", "title": "Menyetir Model dengan Sebuah Vektor", "kind": ["2D", "aset nyata"] },
    { "id": "lab-graf-atribusi", "title": "Graf Atribusi Mini", "kind": ["2D", "simulasi"] }
  ],
  "terms": ["Polisemantik", "Superposition", "Fitur", "Sparse autoencoder", "Dictionary learning", "Latent mati", "Transcoder", "Crosscoder", "Attribution graph", "Steering vector", "Vektor persona", "Introspeksi model", "Auto-interpretability"],
  "fns": ["sae_lens.SAE.from_pretrained"],
  "assets": ["stories260k", "sae-fitur-publik", "korpus260k"],
  "project": ["project/llm_mini/sae.py", "project/tests/test_smoke_sae.py"],
  "videos": []
}
```

**Pertanyaan pemandu.** Satu neuron menyala untuk kucing, mobil, dan tanda kurung. Kalau begitu, apa satuan makna di dalam model, dan bisakah kita menemukannya?

## Tujuan belajar
1. Menjelaskan polisemantik dan hipotesis superposition: model menyimpan lebih banyak fitur daripada jumlah dimensinya dengan arah yang hampir ortogonal.
2. Mereproduksi toy model of superposition dan menjelaskan peran kejarangan fitur.
3. Menjelaskan sparse autoencoder: arsitektur, loss rekonstruksi + kejarangan, varian fungsi aktivasi, latent mati, ukuran kamus.
4. Membaca dasbor fitur: contoh pengaktif teratas, token yang didorong, dan batas label otomatis.
5. Menjelaskan transcoder dan attribution graph: dari "fitur apa" ke "fitur mana memengaruhi fitur mana" pada satu prompt.
6. Menjelaskan steering: menambah arah ke residual stream untuk mengubah perilaku, dan vektor persona.
7. Menjelaskan riset introspeksi dan penerjemahan keadaan internal ke bahasa alami pada tingkat gagasan, beserta kehati-hatiannya.
8. Menyebut kritik dan hasil negatif utama, dan mengapa beberapa lab menggeser prioritasnya.
9. Menyebut tool dan aset fitur terbuka yang bisa dipakai.

## Outline
1. `s-polisemantik` Neuron polisemantik: bukti dan mengapa neuron bukan satuan yang tepat.
2. `s-superposition` Superposition: geometri fitur lebih banyak dari dimensi; kaitan dengan hampir-ortogonal di M02.
3. `s-sae` Sparse autoencoder: rumus, training, varian, metrik (rekonstruksi, kejarangan, loss model yang dipulihkan).
4. `s-membaca-fitur` Dasbor fitur dan label otomatis; apa yang bisa salah.
5. `s-transcoder-graf` Transcoder, crosscoder, attribution graph; contoh komputasi bertahap pada satu prompt.
6. `s-steering` Steering dan vektor persona; kekuatan dan efek samping; pembanding sederhana.
7. `s-introspeksi` Model melaporkan keadaan internalnya: apa yang ditunjukkan eksperimen dan apa yang tidak.
8. `s-kritik` Hasil negatif: pembanding acak, tugas hilir, sirkuit di basis neuron; pergeseran ke interpretability pragmatis.
9. `s-tool-fitur` Library, platform, dan aset fitur terbuka.
10. `s-peta-riset` Peta pertanyaan terbuka.

## Penurunan & hitungan wajib
- Toy model: \(\hat x = \mathrm{ReLU}(W^\top W x + b)\) dengan n fitur dan m < n dimensi; loss berbobot kepentingan; apa yang terjadi saat kejarangan naik.
- SAE: \(f = \mathrm{act}(W_e(x - b_d) + b_e)\), \(\hat x = W_d f + b_d\), loss \(\lVert x - \hat x\rVert^2 + \lambda \lVert f \rVert_1\) (atau batas top-k); jumlah parameter untuk kamus berukuran k.
- Steering: \(x \leftarrow x + \alpha v\) dengan \(v\) = selisih rata-rata aktivasi dua kelompok prompt.
- Atribusi sederhana pada jaringan dua lompatan: kontribusi = aktivasi × bobot sepanjang jalur.

## Lab interaktif wajib
- **`lab-toy-superposition` Toy Model of Superposition** (2D, training live). Lima fitur dipaksa masuk dua dimensi; dilatih di browser; slider kejarangan dan kepentingan. Arah fitur digambar di bidang. *Yang harus disadari:* saat fitur jarang aktif, model menjejalkan lebih banyak fitur daripada dimensi, dengan harga interferensi.
- **`lab-fitur-3d` Fitur sebagai Arah di Ruang 3D** (3D, training live). Versi tiga dimensi: fitur membentuk susunan geometris teratur seiring kejarangan diubah. *Yang harus disadari:* "fitur" adalah arah, bukan sumbu; neuron hanyalah bayangan beberapa arah sekaligus.
- **`lab-penjelajah-fitur` Penjelajah Fitur SAE** (2D, aset nyata). Puluhan fitur dari sparse autoencoder publik untuk model kecil: contoh pengaktif teratas, histogram aktivasi, dan token yang didorong (praterhitung dari inferensi CPU). Pembaca menebak label lalu membandingkan. Termasuk fitur yang tidak bisa ditafsirkan. *Yang harus disadari:* banyak fitur jauh lebih bersih daripada neuron, tetapi tidak semuanya, dan label adalah tafsiran.
- **`lab-sae-mini` Melatih SAE Mini** (2D, training live, aset nyata). SAE kecil dilatih di browser pada aktivasi nyata model 260 ribu parameter yang diambil dari teks cerita aset `korpus260k` (milik M01); grafik rekonstruksi, kejarangan, dan latent mati; beberapa fitur hasilnya ditampilkan. Hasil ditulis jujur, termasuk bila fiturnya kurang bermakna pada model sekecil itu.
- **`lab-steering` Menyetir Model dengan Sebuah Vektor** (2D, aset nyata). Vektor selisih rata-rata dua kelompok prompt ditambahkan ke residual model 260 ribu parameter pada layer pilihan, mulai dari posisi tertentu (`opts.steer.start`); slider kekuatan; teks yang dihasilkan berubah langsung. Steering di semua posisi termasuk prompt merusak teks jauh lebih cepat (R42 §4.5), jadi default-nya mulai sesudah prompt. *Yang harus disadari:* perilaku bisa digeser tanpa mengubah satu bobot pun; kekuatan berlebih merusak kefasihan.
- **`lab-graf-atribusi` Graf Atribusi Mini** (2D, simulasi). Jaringan kecil berbobot rancangan tangan yang mengerjakan penalaran dua lompatan; graf simpul dan garis kontribusi untuk satu masukan; matikan satu simpul dan lihat keluaran berubah. *Yang harus disadari:* attribution graph menjawab "lewat jalur mana jawaban ini dihitung" untuk satu prompt, bukan untuk semua.

## Gambar & diagram wajib
- G1 Neuron polisemantik vs fitur.
- G2 Lima fitur dalam dua dimensi.
- G3 Arsitektur sparse autoencoder.
- G4 Dari SAE ke transcoder ke attribution graph.
- G5 Steering pada residual stream.
- G6 Garis waktu riset dan kritik 2022–2026.

## Kode & fungsi wajib
- Kartu fungsi: `meta.fns` (nama dan signature dicek pada versi terpasang; bila berbeda, pakai yang terpasang).
- Proyek benang merah (pemilik): `project/llm_mini/sae.py` (SAE minimal: encoder, decoder, loss, normalisasi decoder, hitung latent mati; smoke test beberapa langkah pada aktivasi model mini).
- Kode pendamping: `code/toy_superposition.py` (dijalankan singkat; hasil geometri dicatat), `code/ekstrak_fitur_sae.py` (inferensi CPU model kecil + SAE publik → sidecar), `code/steering_cpu.py` (dijalankan; vektor uji paritas untuk lab).

## Aset nyata & tool eksternal
- `sae-fitur-publik`: fitur terpilih dari SAE publik berlisensi permisif (kandidat pramuka S4 §3d; yang berukuran ratusan GB tidak diunduh utuh). `stories260k`.
- Tool yang didemokan dan ditautkan (pramuka S4 §1c dan §1f): SAELens, Neuronpedia, pustaka circuit tracing terbuka, dasbor fitur. Status 24 Des 2026 (R42): repo SAELens dan circuit-tracer pindah ke organisasi `decoderesearch`; Neuronpedia v2.27.14; attribution-graphs-frontend diarsipkan; TransformerLens 4.x menghapus `HookedTransformer` (lihat M41). Kode memakai venv terpisah karena TransformerLens dan SAELens bentrok dengan venv bersama. Proyek: `project/llm_mini/sae.py` dan uji `project/tests/test_smoke_sae.py`.

## Deliverable riset
1. Toy model of superposition: persamaan dan konfigurasi dari paper asli; konfigurasi lab yang konvergen di browser dalam ≤ 20 detik; geometri yang diharapkan.
2. SAE: rumus dan varian dari paper asli; metrik evaluasi; SAE publik yang dipakai aset (ID, lisensi, ukuran, hook yang dicakup).
3. Resep ekstraksi 60–80 fitur untuk `lab-penjelajah-fitur`, termasuk fitur yang sulit ditafsirkan; ukuran artefak.
4. Transcoder, crosscoder, attribution graph: sumber primer, apa yang ditunjukkan pada model produksi, dan ketersediaan kode terbuka (pramuka S2 §6).
5. Steering dan vektor persona: sumber primer, pembanding sederhana, dan hasil pembandingan yang tidak memihak SAE.
6. Riset introspeksi dan penerjemahan keadaan internal 2025–2026: apa yang benar-benar diklaim penulisnya.
7. **Kritik dan hasil negatif** (S2 §6): tiap butir dengan sumber primer dan pernyataan intinya; pergeseran prioritas lab.
8. Status tool pada tanggal riset; aset fitur resmi dari vendor model dan lisensinya.
9. Vektor uji steering dan bobot rancangan `lab-graf-atribusi`.

## Paper & sumber kunci
- Elhage dkk. (2022), *Toy Models of Superposition*.
- Cunningham dkk. (2023), sparse autoencoder; Bricken dkk. (2023), *Towards Monosemanticity*; Templeton dkk. (2024), *Scaling Monosemanticity*.
- Gao dkk. (2024), SAE top-k; Rajamanoharan dkk. (2024), JumpReLU.
- Dunefsky dkk. (2024), transcoder; Ameisen dkk. (2025), circuit tracing; Lindsey dkk. (2025), *On the Biology of a Large Language Model*.
- Turner dkk. (2023), activation addition; Chen dkk. (2025), persona vectors.
- Tulisan hasil negatif dan visi pragmatis dari tim interpretability (2025) serta paper kritik 2026 (ID di pramuka S2 §6).
- Sharkey dkk. (2025), *Open Problems in Mechanistic Interpretability*.
- Video kandidat (S4 §5b): *Tracing the thoughts of a large language model*.

## Miskonsepsi wajib dibahas
- "SAE menemukan fitur 'sebenarnya' di dalam model."
- "Label fitur otomatis bisa dipercaya begitu saja."
- "Interpretability sudah bisa menjelaskan seluruh model."
- "Steering adalah cara aman dan presisi untuk mengendalikan model."
- "Model yang melaporkan keadaan internalnya berarti sadar."

## Batas cakupan
- Logit lens, patching, probing, induction head: M41. Geometri dimensi tinggi: M02. Halusinasi: M30. Alignment dan keselamatan: M43.
