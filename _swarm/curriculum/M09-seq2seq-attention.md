# M09 — Seq2seq & Lahirnya Attention

```json
{
  "code": "M09",
  "slug": "seq2seq-attention",
  "title": "Seq2seq & Lahirnya Attention",
  "short": "Seq2seq & attention pertama",
  "part": "p2",
  "level": "Menengah",
  "minutes": 150,
  "prereq": ["M08"],
  "wave": 2,
  "scope": "Encoder–decoder untuk terjemahan, masalah bottleneck vektor tetap, attention Bahdanau dan Luong sebagai soft alignment, tiga cara memandang attention, beam search, BLEU, dan jalan menuju 'Attention Is All You Need'.",
  "anchors": ["s-seq2seq", "s-bottleneck", "s-bahdanau", "s-luong", "s-cara-pandang", "s-beam-search", "s-bleu", "s-menuju-transformer"],
  "labs": [
    { "id": "lab-bottleneck", "title": "Bottleneck Vektor Tetap", "kind": ["2D"] },
    { "id": "lab-alignment", "title": "Matriks Alignment Terjemahan", "kind": ["2D", "aset nyata"] },
    { "id": "lab-attention-aditif", "title": "Kalkulator Attention Bahdanau & Luong", "kind": ["2D"] },
    { "id": "lab-kernel-attention", "title": "Attention sebagai Rata-rata Berbobot", "kind": ["2D"] },
    { "id": "lab-beam-search-3d", "title": "Pohon Beam Search", "kind": ["3D"] },
    { "id": "lab-bleu", "title": "BLEU Langkah demi Langkah", "kind": ["2D"] }
  ],
  "terms": ["Seq2seq", "Encoder–decoder", "Bottleneck seq2seq", "Attention", "Alignment terjemahan", "Attention aditif", "Attention multiplikatif", "Context vector", "Beam search", "BLEU", "Exposure bias", "Scheduled sampling", "Pointer network"],
  "fns": ["torch.bmm", "torch.topk", "transformers.MarianMTModel", "transformers.MarianTokenizer", "sacrebleu.corpus_bleu", "sacrebleu.sentence_bleu", "sacrebleu.metrics.BLEU"],
  "assets": ["marian-align"],
  "project": [],
  "videos": ["v-attention-lahir"]
}
```

**Pertanyaan pemandu.** Masalah apa yang dipecahkan attention ketika pertama kali ditemukan?

Attention tidak lahir bersama Transformer. Ia lahir hampir tiga tahun lebih awal (arXiv 1 September 2014 vs 12 Juni 2017) sebagai tambalan untuk satu masalah konkret pada terjemahan mesin. Memahami masalah itu membuat rumus self-attention di M10 terasa wajar, bukan ajaib.

## Tujuan belajar
1. Menjelaskan arsitektur encoder–decoder RNN, cara melatihnya (teacher forcing), dan cara membangkitkan keluarannya.
2. Menunjukkan dengan data mengapa memampatkan kalimat ke satu vektor tetap merusak kalimat panjang.
3. Menghitung attention aditif Bahdanau langkah demi langkah: skor, softmax, context vector.
4. Membandingkan skor dot, general, dan concat dari Luong dkk.
5. Menjelaskan attention dengan tiga cara pandang: soft alignment, pencarian kamus yang bisa diturunkan (query–key–value), dan rata-rata berbobot (regresi kernel).
6. Menjalankan beam search dengan tangan, termasuk normalisasi panjang, dan menjelaskan mengapa beam lebih lebar tidak selalu lebih baik.
7. Menghitung BLEU dengan tangan dan menyebut kelemahannya.
8. Menceritakan urutan 2014 → 2017 yang berakhir pada penghapusan rekurensi.

## Outline
1. `s-seq2seq` Tugas sequence-to-sequence. Encoder–decoder (Sutskever dkk. 2014; Cho dkk. 2014a, yang memakai encoder–decoder untuk menilai frasa di dalam sistem SMT, bukan menerjemahkan end-to-end). Training dan inferensi.
2. `s-bottleneck` Satu vektor untuk seluruh kalimat: kurva kualitas terhadap panjang kalimat.
3. `s-bahdanau` Attention aditif: \(e_{ij} = v^\top \tanh(W s_{i-1} + U h_j)\), \(\alpha_{ij} = \mathrm{softmax}_j(e_{ij})\), \(c_i = \sum_j \alpha_{ij} h_j\). Peta attention sebagai matriks alignment.
4. `s-luong` Varian Luong: dot, general, concat; global vs local.
5. `s-cara-pandang` Tiga cara pandang attention dan kamus keras vs kamus lunak. Istilah query, key, value diperkenalkan secara informal di sini; definisi glosariumnya milik M10, jadi teks menautnya ke sana.
6. `s-beam-search` Greedy vs beam search; normalisasi panjang; exposure bias dan scheduled sampling secara singkat.
7. `s-bleu` BLEU: presisi n-gram terpotong, brevity penalty, kelemahan.
8. `s-menuju-transformer` Pointer network, attention untuk gambar, GNMT, lalu "Attention Is All You Need". Tabel apa yang dibuang dan apa yang dipertahankan.

## Penurunan & hitungan wajib
- Satu langkah attention aditif dengan tiga hidden state encoder berdimensi 2 dan angka konkret.
- Attention sebagai regresi Nadaraya–Watson: \(\hat y = \sum_i \mathrm{softmax}(-\tfrac{(x - x_i)^2}{2\sigma^2})\, y_i\).
- Contoh beam search lebar 2 pada model mainan tiga langkah, dibandingkan dengan pencarian menyeluruh.
- BLEU-2 untuk satu pasangan kalimat, termasuk brevity penalty.

## Lab interaktif wajib
- **`lab-bottleneck` Bottleneck Vektor Tetap** (2D). Tugas menyalin atau membalik sekuens dengan panjang yang bisa diatur, pada encoder–decoder mainan tanpa dan dengan attention. Grafik akurasi terhadap panjang. Hasil dihitung di browser bila model cukup kecil; hasil acuan yang direkam diberi label. Jalur yang direkomendasikan R09: rekaman smoke test ditambah model kapasitas yang dihitung di browser, karena training encoder–decoder live bergantung pada `NN.rnn` (prioritas 2). *Yang harus disadari:* tanpa attention akurasi runtuh begitu sekuens melebihi kapasitas vektor.
- **`lab-alignment` Matriks Alignment Terjemahan** (2D, aset nyata). Pasangan kalimat Indonesia–Inggris dengan bobot cross-attention dari model terjemahan publik (hasil inferensi CPU). Arahkan kursor ke kata keluaran untuk melihat kata sumber yang diperhatikan. Catatan jujur: ini cross-attention Transformer, bukan attention RNN 2014, dan bobotnya bukan alignment pasti. *Yang harus disadari:* urutan kata yang berbeda antar bahasa terlihat sebagai pola di luar diagonal.
- **`lab-attention-aditif` Kalkulator Attention Bahdanau & Luong** (2D). State decoder dan hidden state encoder kecil yang bisa diedit; skor, softmax, dan context vector dihitung langkah demi langkah untuk empat jenis skor.
- **`lab-kernel-attention` Attention sebagai Rata-rata Berbobot** (2D). Titik data \((x_i, y_i)\) dan satu query; bobot softmax dan prediksi; slider ketajaman. *Yang harus disadari:* attention adalah rata-rata berbobot yang bobotnya bergantung pada kemiripan query dengan key.
- **`lab-beam-search-3d` Pohon Beam Search** (3D). Pohon kandidat: kedalaman = langkah, cabang = token, ketebalan = probabilitas. Slider lebar beam dan penalti panjang; jalur greedy, beam, dan optimal diberi warna berbeda. *Yang harus disadari:* greedy bisa melewatkan kalimat terbaik, dan beam tanpa normalisasi panjang menyukai kalimat pendek.
- **`lab-bleu` BLEU Langkah demi Langkah** (2D). Kandidat dan referensi yang bisa diedit; presisi 1–4-gram terpotong, brevity penalty, skor akhir. Contoh sinonim yang dihukum.

## Gambar & diagram wajib
- G1 Encoder–decoder dengan satu vektor bottleneck.
- G2 Attention Bahdanau: decoder melihat semua hidden state encoder.
- G3 Contoh matriks alignment.
- G4 Kamus keras vs kamus lunak (query, key, value).
- G5 Beam search dua langkah.
- G6 Garis waktu 2014–2017: seq2seq → attention → GNMT → Transformer.
- G7 Tabel banding attention pada RNN dan self-attention.
- Video kandidat `v-attention-lahir`: dari bottleneck ke soft alignment (90 detik).

## Kode & fungsi wajib
- Kartu fungsi: `meta.fns`.
- Kode pendamping: `code/seq2seq_attention.py` (encoder–decoder GRU + attention Bahdanau, kode lengkap; smoke test saja), `code/beam_search.py` (Python murni pada model mainan, dijalankan), `code/bleu_dari_nol.py` (hasil harus sama dengan `sacrebleu`), `code/ekstrak_alignment.py` (inferensi CPU model terjemahan publik → JSON untuk lab).

## Aset nyata & tool eksternal
- `marian-align`: bobot cross-attention untuk ±20 pasangan kalimat buatan sendiri, dari model terjemahan Indonesia→Inggris publik yang lisensinya dicek. Hasil R09: model `Helsinki-NLP/opus-mt-id-en`, dimuat dengan `revision='refs/pr/2'` (cabang `main` hanya punya `.bin` lama yang ditolak torch ≥ 2.6). Lisensinya bertentangan (apache-2.0 di kartu Hugging Face, CC-BY 4.0 di README OPUS-MT-train), jadi `NOTICE` mencantumkan keduanya; aset tidak share-alike. Pakai head L6-head0 (head guided alignment) atau rata-rata 8 head layer 6; jangan merata-rata lintas layer (rata-rata semua layer×head hanya 44,4% akurat).

## Deliverable riset
1. Persamaan Bahdanau dan Luong persis dari paper, dengan shape tiap tensor.
2. Data "kualitas terhadap panjang kalimat" dari Bahdanau dkk. (2014) atau Cho dkk. (2014). Bila hanya tersedia sebagai gambar, beri label sesuai cara ambilnya: "diekstrak dari Gambar N" bila diambil dari koordinat vektor gambar (seperti R09 untuk Gambar 2), "perkiraan" bila dibaca dengan mata.
3. Model terjemahan Indonesia→Inggris yang dipakai: ID repositori, ukuran, lisensi; resep mengambil cross-attention (layer dan head mana yang dirata-rata) dan 20 pasangan kalimat buatan sendiri; ukuran berkas aset.
4. Definisi BLEU menurut Papineni dkk. (2002) dan signature `sacrebleu` versi terpasang; vektor uji.
5. Pseudo-code beam search dengan normalisasi panjang (rumus GNMT) dan vektor uji pada model mainan.
6. Konfigurasi encoder–decoder mainan untuk `lab-bottleneck`: bisa dilatih di browser ≤ 20 detik, atau hasil acuan yang direkam beserta cara merekamnya.
7. Tanggal, penulis, dan klaim utama setiap paper di garis waktu, dicek ke sumber primer.
8. Ringkasan perdebatan "attention bukan penjelasan" (Jain & Wallace 2019; Wiegreffe & Pinter 2019).

## Paper & sumber kunci
- Sutskever, Vinyals & Le (2014); Cho dkk. (2014a) encoder–decoder RNN; Cho dkk. (2014b, arXiv 1409.1259) untuk analisis kemerosotan kualitas terhadap panjang kalimat.
- Bahdanau, Cho & Bengio (2014), *Neural Machine Translation by Jointly Learning to Align and Translate*.
- Luong, Pham & Manning (2015).
- Xu dkk. (2015) *Show, Attend and Tell*; Vinyals dkk. (2015) pointer networks; Wu dkk. (2016) GNMT.
- Papineni dkk. (2002) BLEU; Post (2018) sacreBLEU.
- Vaswani dkk. (2017).
- Zhang dkk., *Dive into Deep Learning*, edisi web bab 10 "Attention"; Nadaraya–Watson di §10.1.2.

## Miskonsepsi wajib dibahas
- "Attention ditemukan oleh paper Transformer."
- "Bobot attention menjelaskan alasan model." Bobot menunjukkan aliran informasi, bukan sebab.
- "Beam yang lebih lebar selalu menghasilkan terjemahan lebih baik."
- "BLEU tinggi berarti terjemahannya benar."

## Batas cakupan
- Matematika self-attention dan multi-head: M10. Strategi decoding modern: M26. Metrik evaluasi modern: M40.
