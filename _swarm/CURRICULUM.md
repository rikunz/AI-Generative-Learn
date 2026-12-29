# Kurikulum Induk — Generative AI Engineering

> Dokumen induk untuk semua agent (riset, verifikasi, builder, reviewer) dan orchestrator.
> **Rincian tiap modul tidak ada di sini.** Rinciannya di `_swarm/curriculum/MNN-<slug>.md` (satu berkas per modul, sumber kebenaran). Daftar ringkas semua modul: `_swarm/MODULES.md`. Anchor dan id lab tetap: `_swarm/ANCHORS.md`. Kepemilikan istilah, kartu fungsi, dan berkas proyek: `_swarm/OWNERSHIP.md`.

## 1. Kursus ini untuk siapa dan sampai mana

**Pembaca.** AI engineer pemula: bisa Python, matematika setingkat SMA, pernah memakai model lewat API atau library, tetapi belum pernah membangun neural network dari nol. Bahasa pengantar Indonesia; istilah teknis tetap bahasa Inggris dan masuk glosarium.

**Tujuan akhir.** Setelah jalur Full, pembaca mampu:
1. menjelaskan cara kerja LLM dari token sampai jawaban, dan menghitung setiap langkahnya pada contoh kecil;
2. menulis GPT dari nol, membaca training loop produksi, dan memahami setiap tahap dari pretraining sampai post-training;
3. membedah model nyata dari `config.json`, laporan teknis, dan system card, termasuk arsitektur 2026 (attention jarang dan linear, MoE sangat jarang);
4. memakai model dengan benar: decoding, konteks, RAG, tool, agent, evaluasi;
5. membuka isi model dengan alat interpretability dan menilai klaim riset dengan kritis;
6. menjawab dengan bukti mengapa model terdepan kuat, dan memisahkan fakta resmi dari spekulasi.

**Yang tidak diajarkan.** Python dasar. Visi komputer klasik dan teori diffusion (kursus tetangga `../AI Image`). Pengolahan suara (kursus tetangga `../AI Voice`). Robotika dan kontrol.

## 2. Prinsip desain

1. **Dari yang bisa dihitung tangan ke yang berskala triliunan.** Setiap konsep muncul dulu sebagai contoh angka kecil, lalu sebagai lab, lalu pada model nyata.
2. **Intuisi → definisi → penurunan → angka → miskonsepsi.** Urutan ini berlaku untuk setiap konsep.
3. **Lab menghitung sungguhan.** Tidak ada animasi palsu. Sumber angka lab hanya tiga: dihitung di browser, aset nyata hasil inferensi model publik, atau data bersumber dan bertanggal. Data ilustratif diberi label.
4. **Satu fakta, satu tempat.** Setiap konsep, istilah, dan kartu fungsi punya satu modul pemilik. Modul lain menaut.
5. **Sumber primer.** Paper, konfigurasi resmi, kartu model, system card, dokumentasi vendor. Sumber sekunder hanya sebagai penunjuk jalan.
6. **Bertanggal.** Lanskap model, harga, skor, dan versi library selalu disertai tanggal. Bidang ini berganti dalam hitungan bulan.
7. **Jujur terhadap batas.** Hasil yang tidak mendukung klaim ditulis apa adanya. Yang tidak diketahui tentang model tertutup dinyatakan tidak diketahui.

## 3. Struktur

Sembilan bagian, 47 modul (M00–M46), tujuh gelombang pengerjaan. Tabel lengkap dengan prasyarat dan cakupan: `_swarm/MODULES.md`.

| Bagian | Isi | Modul |
|---|---|---|
| I · Orientasi & Fondasi | peta kursus, sejarah, vektor, probabilitas, fully connected layer, backprop | M00–M05 |
| II · Teks menjadi Vektor | tokenisasi, word embedding, RNN/LSTM, seq2seq dan attention pertama | M06–M09 |
| III · Transformer Layer demi Layer | self-attention, posisi, blok, GPT dari nol | M10–M13 |
| IV · Pretraining & Arsitektur Modern | paradigma pretraining, data, skala, efisiensi attention, konteks sejuta token, MoE, bedah model terbuka, arsitektur alternatif | M14–M21 |
| V · Post-training & Reasoning | instruction tuning, LoRA, RLHF/DPO/GRPO, reasoning | M22–M25 |
| VI · Memakai Model | decoding, context engineering, embedding modern, RAG, halusinasi, tool dan MCP, agent, harness | M26–M33 |
| VII · Multimodal | vision–language, audio dan omni, generasi multimodal, world model dan VLA | M34–M37 |
| VIII · Efisiensi & Deployment | kuantisasi dan distilasi, inference dan serving | M38–M39 |
| IX · Evaluasi, Interpretability, Safety & Industri | evaluasi, interpretability I dan II, safety, bedah model frontier, ekonomi, LLMOps dan capstone | M40–M46 |

Jalur belajar (Full, Inti, LLM Researcher, LLM Application Engineer, Multimodal, Inference & Infra) didefinisikan di `_swarm/curriculum/_course.json`.

## 4. Benang merah

Lima hal dipakai lintas modul supaya pembaca melihat dunia yang sama dari sudut berbeda. Spesifikasi teknisnya di `_swarm/FOUNDATION-SPEC.md`.

1. **Peta anatomi LLM.** Satu gambar induk (token → embedding → blok berulang → logit → sampling) muncul di awal setiap modul dengan bagian yang sedang dibahas disorot. Didefinisikan di M00.
2. **Bahasa Mini.** Korpus sintetis Bahasa Indonesia dari automaton berbobot yang deterministik. Karena distribusi aslinya diketahui persis, setiap model bisa dibandingkan dengan kebenaran: lantai perplexity eksak, distribusi token berikutnya yang benar, fakta yang ada dan tidak ada di "dunia". Dipakai sejak M03.
3. **Model 260 ribu parameter.** Checkpoint publik kecil bergaya Llama yang berjalan di browser. Setiap tensornya bisa dilihat, dimatikan, ditambal, dikuantisasi. Dipakai sejak M01 dan menjadi tulang punggung M12, M13, M26, M38, M41, M42.
4. **Proyek `llm_mini`.** Satu basis kode Python di `project/` yang tumbuh modul demi modul: tokenizer → model → training → SFT → LoRA → DPO/GRPO → generasi → retrieval → agent → kuantisasi → serving → evaluasi → interpretability. Tiap berkas punya tepat satu modul pemilik.
5. **Bahasa Indonesia sebagai konteks.** Biaya token, vektor kata, kalimat untuk embedding, korpus RAG, benchmark, dan regulasi memakai contoh Indonesia bila tersedia dan lisensinya jelas.

## 5. Kebijakan kode: ditulis dan dijelaskan, tidak dilatih

Pemilik kursus meminta langkah training dicantumkan sebagai kode, tanpa menjalankan training (mesin pembuat tidak punya GPU). Aturan ini mengikat semua agent.

| Label | Arti | Dipakai untuk |
|---|---|---|
| `[dijalankan]` | Kode non-training dijalankan penuh di CPU; keluaran yang ditampilkan nyata | n-gram, BPE, SVD, hitung parameter, inferensi model publik kecil |
| `[smoke]` | Kode training dijalankan ≤ 60 detik pada model dan data mainan, hanya untuk membuktikan kode berjalan dan loss turun | training loop, SFT, LoRA, DPO, GRPO |
| `[introspeksi]` | Impor, signature, dan shape dicek; kode tidak dijalankan | trainer library, model mini acak dari konfigurasi |
| `[tidak dijalankan]` | Butuh GPU, bobot besar, atau API berbayar; alasannya ditulis | contoh skala nyata, API vendor |

- **Dilarang:** melatih model sungguhan dalam bentuk apa pun yang melebihi smoke test.
- Angka hasil training berasal dari sumber yang dikutip (paper, README resmi, kartu model) lengkap dengan kondisi dan tanggal.
- "Bobot nyata" di lab berasal dari checkpoint publik atau dari **inferensi** model publik kecil.
- Lab berlabel `training live` melatih model mainan (paling banyak puluhan ribu parameter, beberapa detik) **di browser pembaca**. Ini bagian dari interaktivitas, bukan training oleh agent.

## 6. Aturan lintas modul

1. **Satu fakta, satu tempat.** Topik milik modul lain cukup 1–2 kalimat + tautan ke anchor modul itu.
2. **Akurasi di atas kelengkapan.** Angka, tahun, nama paper, arXiv ID, signature API, lisensi, harga, serta nama dan versi model wajib diverifikasi. Bila tidak pasti: tandai atau hilangkan. Jangan mengarang.
3. **Nama model disalin dari sumber resmi.** Lineup berganti cepat. Catatan pramuka dan spesifikasi modul memuat nama per Desember 2026; agent riset wajib mengecek keadaan pada tanggal risetnya.
4. **Model tertutup.** Setiap pernyataan diberi salah satu label: dinyatakan resmi, diukur pihak ketiga, atau spekulasi.
5. **Setiap fungsi dijelaskan** lewat kartu fungsi (signature dari versi terpasang, parameter, return dan shape, jebakan).
6. **Gambar digambar ulang.** Diagram dibuat sebagai SVG sendiri dengan sitasi "diadaptasi dari …". Gambar paper tidak disalin.
7. **Lisensi aset dicatat.** Aset turunan hanya dari sumber berlisensi jelas; aset berlisensi share-alike disimpan terpisah dengan lisensinya.
8. **Etika.** Topik keamanan ditulis dari sudut pertahanan. Tidak ada resep menyerang, menembus pengaman, atau menyalahgunakan model.
9. **Bahasa.** Indonesia yang lugas; kalimat pendek; satu paragraf satu gagasan. Koma desimal dan titik ribuan di prosa; keluaran kode apa adanya.

## 7. Mengubah kurikulum

1. Sunting `_swarm/curriculum/MNN-<slug>.md` (blok JSON = data mesin; isi = spesifikasi) atau `_course.json`.
2. Jalankan `node tools/plan.mjs check`. Pemeriksa menegakkan: minimal 4 lab dan 1 lab 3D per modul, minimal 4 anchor, setiap anchor dan lab dijelaskan di isi, istilah tidak ganda antar modul, prasyarat bernomor lebih kecil dan tidak dari gelombang lebih akhir, gelombang naik mengikuti nomor modul.
3. Jalankan `node tools/plan.mjs sync` untuk membangkitkan ulang `modules.json`, `MODULES.md`, `ANCHORS.md`, `OWNERSHIP.md`, dan skrip workflow.
4. Jangan menyunting berkas turunan dengan tangan.

`id` modul (`m00` … `m46`) dipakai sebagai kunci progres di browser. Setelah modul pertama dirilis ke pembaca, nomor modul tidak boleh digeser.
