# M01 — Sejarah & Evolusi AI Generatif Teks (1948–2026)

```json
{
  "code": "M01",
  "slug": "sejarah-evolusi",
  "title": "Sejarah & Evolusi AI Generatif Teks (1948–2026)",
  "short": "Sejarah & evolusi",
  "part": "p1",
  "level": "Semua level",
  "minutes": 105,
  "prereq": ["M00"],
  "wave": 1,
  "scope": "Dari eksperimen Shannon 1948 sampai lanskap Desember 2026: pergeseran paradigma dan mengapa terjadi (data, compute, algoritma, post-training), empat generasi blok arsitektur, serta jawaban berbasis bukti atas pertanyaan 'mengapa AI makin kuat'.",
  "anchors": ["s-linimasa", "s-era-simbolik-statistik", "s-era-neural", "s-era-transformer", "s-era-llm", "s-era-reasoning-agent", "s-mengapa-kuat", "s-state-2026", "s-pelajaran"],
  "labs": [
    { "id": "lab-rel-waktu-3d", "title": "Rel Waktu 1948–2026", "kind": ["3D"] },
    { "id": "lab-silsilah", "title": "Graf Silsilah Gagasan", "kind": ["2D"] },
    { "id": "lab-paradigma", "title": "Satu Tugas, Tujuh Era", "kind": ["2D"] },
    { "id": "lab-grafik-skala", "title": "Empat Kurva Skala", "kind": ["2D"] },
    { "id": "lab-tiga-generator", "title": "ELIZA vs N-gram vs Model 260K", "kind": ["2D", "aset nyata"] }
  ],
  "terms": ["Statistical language model", "Bitter lesson", "Scaling hypothesis", "Foundation model", "Emergent capability", "Knowledge cutoff", "Musim dingin AI", "ELIZA", "Pergeseran paradigma"],
  "fns": [],
  "assets": ["stories260k", "korpus260k"],
  "project": [],
  "videos": ["v-sejarah-80-tahun"]
}
```

**Pertanyaan pemandu.** Bagaimana mesin penebak huruf tahun 1948 berubah menjadi sistem yang menulis kode dan bekerja berjam-jam, dan mengapa perubahan itu terjadi?

Pemilik kursus meminta alur "dari materi lampau sampai industri sekarang" dan "alasan AI kuat". Modul ini memberi kerangka waktunya; alasan teknis tiap lompatan dibahas di modul masing-masing dan dirangkum ulang di M44.

## Tujuan belajar
1. Menempatkan 80–110 tonggak pada garis waktu dan mengelompokkannya ke garis keturunan gagasan.
2. Menjelaskan setiap pergeseran paradigma dan penyebabnya: aturan → statistik → neural → attention → pretraining skala besar → post-training dan reasoning → agent.
3. Menjelaskan empat generasi blok arsitektur (2017, 2019, 2023–2025, akhir 2026) pada tingkat peta.
4. Membaca empat kurva skala (parameter, token training, panjang konteks, harga per token) beserta sumber dan batasnya.
5. Menyebut alasan kekuatan model modern dengan bukti dari sumber primer, dan membedakannya dari spekulasi.
6. Menggambarkan lanskap pada tanggal riset: vendor tertutup, keluarga terbuka, dan apa yang membedakan keduanya.
7. Menarik pelajaran: bitter lesson, peran data, evaluasi yang cepat usang, terbuka vs tertutup.

## Outline
1. `s-linimasa` Garis waktu interaktif dan cara membacanya.
2. `s-era-simbolik-statistik` 1948–2000: Shannon, ELIZA, perceptron dan musim dingin AI, n-gram, terjemahan mesin statistik.
3. `s-era-neural` 2001–2016: neural language model, word2vec, seq2seq, attention pertama.
4. `s-era-transformer` 2017–2019: Transformer, GPT-1, BERT, GPT-2; lahirnya pretraining lalu fine-tuning.
5. `s-era-llm` 2020–2023: GPT-3 dan in-context learning, scaling laws, instruction tuning dan RLHF, ChatGPT, model terbuka.
6. `s-era-reasoning-agent` 2024–2026: reasoning model, RL dengan reward terverifikasi, agent dan tool, konteks sejuta token, MoE triliunan parameter, multimodal native.
7. `s-mengapa-kuat` Mengapa makin kuat: enam alasan yang didukung sumber primer (pretraining yang masih membaik, post-training berbasis RL, arsitektur efisien untuk konteks panjang, MoE sangat jarang, test-time compute yang bisa diatur, harness dan tool).
8. `s-state-2026` Lanskap pada tanggal riset: tabel vendor tertutup dan keluarga terbuka, tier, lisensi.
9. `s-pelajaran` Pelajaran besar dan pertanyaan yang masih terbuka.

## Lab interaktif wajib
- **`lab-rel-waktu-3d` Rel Waktu 1948–2026** (3D). 80–110 tonggak pada rel 3D; warna per garis keturunan (simbolik, statistik, representasi, arsitektur, pretraining, post-training dan reasoning, agent dan tool, multimodal, efisiensi). Satu-satunya tonggak sebelum 1948 adalah rantai Markov (1913), ditandai sebagai "leluhur" dan diletakkan di ujung rel. Klik tonggak untuk kartu: tahun, penulis atau organisasi, gagasan inti, dampak, tautan primer, modul terkait. *Yang harus disadari:* kemajuan bukan garis lurus; ia berupa beberapa lompatan dengan jeda panjang di antaranya.
- **`lab-silsilah` Graf Silsilah Gagasan** (2D). Garis "memengaruhi" antar tonggak, bisa disaring per garis keturunan. *Yang harus disadari:* attention, embedding, dan prediksi token berikutnya masing-masing punya leluhur puluhan tahun.
- **`lab-paradigma` Satu Tugas, Tujuh Era** (2D). Tugas "lanjutkan kalimat ini" digambar sebagai pipeline per era (aturan, n-gram, neural LM, seq2seq + attention, Transformer pretrained, chat model, reasoning model + tool). Komponen yang hilang atau melebur disorot. *Yang harus disadari:* komponen buatan tangan terus digantikan komponen yang dipelajari.
- **`lab-grafik-skala` Empat Kurva Skala** (2D). Parameter, token training, panjang konteks, dan harga per juta token terhadap tahun; skala log; setiap titik bersumber dan bertanggal; titik tanpa sumber primer tidak ditampilkan. *Yang harus disadari:* skala naik berlipat-lipat, tetapi harga flagship tidak selalu turun; yang turun adalah harga untuk kemampuan setara.
- **`lab-tiga-generator` ELIZA vs N-gram vs Model 260K** (2D, aset nyata). Prompt yang setara dijawab tiga generasi: aturan pola gaya ELIZA, n-gram, dan model 260 ribu parameter yang berjalan di browser. Karena ELIZA berbahasa Indonesia sedangkan model 260K hanya mengenal TinyStories berbahasa Inggris (vocabulary 512 token), lab memakai pasangan prompt Indonesia/Inggris. N-gram dilatih dari aset `korpus260k` (cerita yang dibangkitkan model 260K itu sendiri), sehingga tidak ada kewajiban lisensi share-alike dari teks TinyStories asli. *Yang harus disadari:* perbedaan kualitas berasal dari cara pengetahuan disimpan, bukan dari "trik" baru.

## Gambar & diagram wajib
- G1 Garis waktu ringkas tujuh era.
- G2 Empat generasi blok arsitektur dalam satu tabel bergambar (rinci di M12).
- G3 Enam alasan model makin kuat, masing-masing dengan modul pembahasnya.
- G4 Peta lanskap: vendor tertutup dan keluarga terbuka pada tanggal riset.
- G5 Data, compute, algoritma: tiga pendorong dan contoh lompatan untuk masing-masing.
- Video kandidat `v-sejarah-80-tahun`: 80 tahun dalam dua menit di atas rel waktu.

## Kode & fungsi wajib
- Tidak ada kartu fungsi. Kode pendamping `code/eliza_mini.py` (aturan pola, dijalankan) dan `code/bangun_linimasa.py` (memvalidasi sidecar tonggak: tahun, URL, garis keturunan).

## Aset nyata & tool eksternal
- `stories260k` untuk `lab-tiga-generator`.
- `korpus260k` (aset satu pemakai, dibuat builder M01): 300 cerita yang dibangkitkan model 260K pada T = 1 dengan `numpy.random.default_rng(1948)`, maksimal 200 langkah, berhenti di BOS. Resep, hash SHA-256 yang diharapkan, dan skripnya (`code/korpus_260k.py`, ±68 detik inferensi CPU) ada di R01 §4.4. Bila hash berbeda, vektor uji n-gram dibangkitkan ulang.

## Deliverable riset
1. **Dataset tonggak** (sidecar JSON, 80–110 baris): tahun dan bulan, nama, garis keturunan, penulis atau organisasi, venue atau arXiv ID, gagasan inti (1–2 kalimat), dampak, URL primer. Tahun dan ID dicek satu per satu; baris 2025–2026 hasil pencarian, bukan ingatan.
2. Garis silsilah: 40–60 pasangan "A → B: alasan", masing-masing bersumber.
3. Pipeline tujuh era untuk tugas "lanjutkan kalimat": daftar komponen, fungsi tiap komponen, apa yang hilang dan mengapa.
4. Titik data empat kurva skala, hanya dari paper, model card, atau halaman harga resmi, dengan tanggal dan kondisi. Petunjuk: S3 §4.2 (biaya dan compute), S1 §8.1 (harga), S2 §1 dan §3 (konteks dan vocabulary).
5. **Sumber lintas modul "State of LLM"** sebagai subbagian tersendiri di §6 dan sidecar JSON: model tertutup dan terbuka terpenting sejak Januari 2025 dengan tanggal rilis, organisasi, ukuran (total dan aktif bila MoE), konteks, lisensi, klaim utama, URL primer, tingkat keyakinan. Titik awal: S1 §1–§2 dan S2 §3B; setiap baris dibuka ulang ke sumber primer. Modul M20, M44, dan M45 bersandar pada tabel ini.
6. Enam alasan kekuatan model: dokumen primer pendukung tiap alasan (S1 §4 sebagai titik awal), dengan pemisahan tegas antara pernyataan resmi dan spekulasi.
7. Aturan pola ELIZA yang dipakai lab (±30 aturan dalam Bahasa Indonesia) dan sumber sejarahnya (Weizenbaum 1966).
8. Sumber Indonesia dan Asia Tenggara dalam lanskap (bagian pramuka S4 §6 yang belum terisi): model dan inisiatif regional yang aktif pada tanggal riset, dengan lisensi dan URL.

## Paper & sumber kunci
- Shannon (1948; 1951); Weizenbaum (1966) ELIZA; Rosenblatt (1958); Rumelhart, Hinton & Williams (1986).
- Bengio dkk. (2003); Mikolov dkk. (2013); Sutskever, Vinyals & Le (2014); Bahdanau, Cho & Bengio (2014).
- Vaswani dkk. (2017); Devlin dkk. (2018) BERT; Radford dkk. (2018; 2019); Brown dkk. (2020) GPT-3.
- Kaplan dkk. (2020) scaling laws; Hoffmann dkk. (2022); Ouyang dkk. (2022) InstructGPT.
- DeepSeek-AI (2025), DeepSeek-R1.
- Sutton (2019), *The Bitter Lesson*.
- Laporan teknis dan system card model 2026 yang dirujuk pramuka S1 §4.1 (dibuka ulang saat riset).
- Video kandidat (S4 §5b): *The 35 Year History of ChatGPT* (Art of the Problem).

## Miskonsepsi wajib dibahas
- "AI generatif muncul tiba-tiba pada 2022."
- "Kemajuan hanya karena model makin besar." Post-training dan arsitektur ikut menentukan.
- "Transformer 2017 sama dengan model 2026." Bloknya sudah berganti beberapa kali.
- "Harga AI selalu turun." Harga flagship sempat naik; yang turun harga kemampuan setara.
- "Arsitektur model tertutup diketahui publik." Sebagian besar tidak dipublikasikan.

## Batas cakupan
- Detail teknis tiap tonggak ada di modul masing-masing (M03–M42). Bedah mendalam model frontier: M44. Ekonomi: M45.
