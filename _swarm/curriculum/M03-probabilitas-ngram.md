# M03 — Probabilitas, Teori Informasi & Language Model N-gram

```json
{
  "code": "M03",
  "slug": "probabilitas-ngram",
  "title": "Probabilitas, Teori Informasi & Language Model N-gram",
  "short": "Probabilitas & n-gram",
  "part": "p1",
  "level": "Dasar",
  "minutes": 165,
  "prereq": ["M02"],
  "wave": 1,
  "scope": "Probabilitas bersyarat, chain rule, MLE, entropy, cross-entropy, KL, perplexity, softmax dan temperature, lalu language model n-gram ala Shannon lengkap dengan smoothing dan batasnya. Mendefinisikan apa itu 'memprediksi token berikutnya'.",
  "anchors": ["s-probabilitas", "s-chain-rule", "s-mle", "s-entropi", "s-perplexity", "s-softmax", "s-ngram", "s-smoothing", "s-batas-ngram"],
  "labs": [
    { "id": "lab-pohon-kalimat-3d", "title": "Pohon Probabilitas Kalimat", "kind": ["3D"] },
    { "id": "lab-entropi", "title": "Entropy, Cross-Entropy & KL", "kind": ["2D"] },
    { "id": "lab-softmax-temperatur", "title": "Softmax & Temperature", "kind": ["2D"] },
    { "id": "lab-shannon-ngram", "title": "Mesin Shannon: Generator N-gram", "kind": ["2D"] },
    { "id": "lab-prediksi-berikutnya", "title": "Prediksi Berikutnya vs Kebenaran", "kind": ["2D"] },
    { "id": "lab-zipf", "title": "Hukum Zipf & Ekor Panjang", "kind": ["2D"] }
  ],
  "terms": ["Language model", "Probabilitas bersyarat", "Chain rule probabilitas", "Likelihood", "Negative log-likelihood", "Maximum likelihood estimation", "Entropy", "Cross-entropy", "KL divergence", "Perplexity", "Bits per character", "Logit", "Softmax", "Temperature", "N-gram", "Markov assumption", "Smoothing", "Kneser–Ney", "Hukum Zipf", "Autoregresif"],
  "fns": ["torch.softmax", "torch.log_softmax", "torch.logsumexp", "torch.nn.functional.cross_entropy", "torch.multinomial", "torch.distributions.Categorical", "collections.Counter"],
  "assets": ["teks-uu28-2014"],
  "project": [],
  "videos": ["v-prediksi-token"]
}
```

**Pertanyaan pemandu.** Apa arti "memprediksi kata berikutnya", dan bagaimana kita mengukur seberapa bagus sebuah prediksi?

Seluruh LLM, dari n-gram 1948 sampai model 2026, mengoptimalkan besaran yang sama: cross-entropy prediksi token berikutnya. Modul ini membangun besaran itu dari nol dan memperkenalkan **Bahasa Mini**, korpus sintetis kursus yang distribusi aslinya diketahui persis, sehingga pembaca bisa membandingkan model apa pun dengan jawaban yang benar.

## Tujuan belajar
1. Menghitung probabilitas gabungan, marginal, bersyarat, dan aturan Bayes pada tabel kecil.
2. Menurunkan faktorisasi autoregresif \(P(w_1..w_n) = \prod_t P(w_t \mid w_{<t})\) dan menjelaskan mengapa ini definisi language model.
3. Menunjukkan bahwa MLE untuk distribusi kategorikal sama dengan menghitung frekuensi, dan mengapa kita meminimalkan negative log-likelihood.
4. Menghitung entropy, cross-entropy, KL divergence, dan perplexity dengan tangan; menjelaskan bits vs nats dan mengapa perplexity dua tokenizer berbeda tidak bisa dibandingkan.
5. Menghitung softmax dengan temperature secara stabil (log-sum-exp) dan menjelaskan efek temperature pada entropy.
6. Membangun language model n-gram, memberinya smoothing, menghitung perplexity pada data uji, dan membangkitkan teks.
7. Menjelaskan tiga batas n-gram (sparsity, tidak ada generalisasi antar kata, konteks pendek) yang memotivasi embedding dan neural network.

## Outline
1. `s-probabilitas` Distribusi diskret, gabungan, marginal, bersyarat, Bayes. Contoh dengan kata, bukan dadu.
2. `s-chain-rule` Chain rule dan faktorisasi autoregresif. Kalimat sebagai jalur di pohon probabilitas.
3. `s-mle` Likelihood, log-likelihood, MLE = frekuensi relatif (diturunkan dengan pengali Lagrange, versi singkat).
4. `s-entropi` Surprisal, entropy, cross-entropy, KL. Hubungan \(H(p,q) = H(p) + D_{KL}(p\Vert q)\). Eksperimen Shannon menebak huruf.
5. `s-perplexity` Perplexity sebagai jumlah pilihan efektif. Bits per character, per byte, per token. Lantai perplexity = entropy rate sumber.
6. `s-softmax` Logit, softmax, temperature, argmax vs sampling, stabilitas numerik.
7. `s-ngram` Asumsi Markov, menghitung n-gram, membangkitkan teks orde 0 sampai 5 (karakter dan kata).
8. `s-smoothing` Masalah hitungan nol; Laplace/add-k, interpolasi, backoff, intuisi Kneser–Ney (continuation probability).
9. `s-batas-ngram` Hukum Zipf, ledakan jumlah konteks, dan tiga batas n-gram. Jembatan ke M07 dan M08.

## Penurunan & hitungan wajib
- MLE kategorikal; gradien NLL terhadap logit (pratinjau untuk M05: \(p - y\)).
- Contoh hitung lengkap entropy, cross-entropy, KL, perplexity pada distribusi 4 simbol.
- Perplexity model seragam atas V simbol = V; karena itu loss awal model acak ≈ \(\ln V\).
- Rumus interpolated Kneser–Ney untuk bigram dengan contoh korpus mini yang dihitung tangan.
- Jumlah konteks yang mungkin \(V^{n-1}\) dibanding jumlah yang benar-benar muncul di korpus.

## Lab interaktif wajib
- **`lab-pohon-kalimat-3d` Pohon Probabilitas Kalimat** (3D). Pohon bercabang: kedalaman = posisi token, ketebalan cabang = probabilitas bersyarat dari Bahasa Mini. Klik jalur untuk melihat hasil kali probabilitas dan jumlah log-nya. *Yang harus disadari:* probabilitas kalimat adalah hasil kali sepanjang jalur, dan jumlah jalur meledak eksponensial sehingga tidak mungkin ditabelkan.
- **`lab-entropi` Entropy, Cross-Entropy & KL** (2D). Dua distribusi batang yang bisa diseret (p = kenyataan, q = model). Readout H(p), H(p,q), KL dua arah, perplexity. *Yang harus disadari:* KL tidak simetris, dan cross-entropy tidak pernah lebih kecil dari entropy.
- **`lab-softmax-temperatur` Softmax & Temperature** (2D). Slider logit dan temperature. Batang probabilitas, entropy, dan demo overflow implementasi naif dibanding log-sum-exp. *Yang harus disadari:* temperature tidak menambah pengetahuan, hanya meratakan atau menajamkan distribusi yang sama.
- **`lab-shannon-ngram` Mesin Shannon** (2D). Pilih korpus (Bahasa Mini, teks UU 28/2014 bawaan dari aset `teks-uu28-2014`, atau teks Indonesia yang ditempel), tingkat (karakter/kata), orde 0–5, dan smoothing. Menampilkan teks yang dibangkitkan, jumlah konteks unik, ukuran tabel, dan perplexity data uji. *Yang harus disadari:* orde naik membuat teks makin mirip bahasa, tetapi tabel meledak dan model mulai menyalin korpus.
- **`lab-prediksi-berikutnya` Prediksi Berikutnya vs Kebenaran** (2D). Ketik awalan dalam Bahasa Mini. Lab menampilkan distribusi token berikutnya yang **eksak** dari tata bahasanya dan tebakan n-gram orde 1–4 (orde 5 sebagai opsi, karena templat T4 baru tertangkap di orde 5 dan T3/T6 di orde 6–7), lengkap dengan KL terhadap kebenaran. *Yang harus disadari:* ada lantai perplexity yang tidak bisa ditembus model sebaik apa pun, dan n-gram gagal pada ketergantungan jarak jauh.
- **`lab-zipf` Hukum Zipf & Ekor Panjang** (2D). Plot log–log peringkat vs frekuensi, kemiringan hasil fit, dan cakupan k kata teratas. Korpus default teks UU 28/2014, karena Bahasa Mini (77 tipe kata, kemiringan −0,76) tidak mengikuti hukum Zipf; Bahasa Mini tetap tersedia sebagai pembanding. *Yang harus disadari:* sebagian besar kata jarang muncul, jadi hitungan n-gram hampir selalu kekurangan data.

## Gambar & diagram wajib
- G1 Faktorisasi chain rule satu kalimat Indonesia, token demi token.
- G2 Surprisal dan entropy sebagai panjang kode rata-rata.
- G3 Hubungan entropy, cross-entropy, dan KL (diagram batang bertumpuk).
- G4 Jendela n-gram yang bergeser di atas teks.
- G5 Smoothing memindahkan massa probabilitas ke kejadian yang belum terlihat.
- G6 Perplexity sebagai "dadu bersisi k".
- Video kandidat `v-prediksi-token`: dari teks ke distribusi token berikutnya ke satu token terpilih (60–90 detik).

## Kode & fungsi wajib
- Kartu fungsi: `meta.fns`. Untuk `F.cross_entropy` jelaskan bahwa inputnya logit (bukan probabilitas), reduksi `mean`, `ignore_index`, dan `label_smoothing`.
- Kode pendamping `code/ngram_lm.py` (dijalankan penuh di CPU; menghitung, bukan melatih): hitung n-gram, smoothing add-k dan Kneser–Ney, perplexity, sampling. `code/entropy_tools.py`: entropy, cross-entropy, KL, perplexity dengan uji `assert`.

## Aset nyata & tool eksternal
- `teks-uu28-2014` (aset satu pemakai, dibuat builder M03): teks UU No. 28 Tahun 2014 yang sudah dibersihkan (±110 KB) dengan `NOTICE` yang mengutip Pasal 42 dari sumber resmi. Resep dan teks atribusi di R03 §7.4.

## Deliverable riset
1. Angka persis dari Shannon (1948) dan Shannon (1951): contoh aproksimasi orde 0–3 dan estimasi entropy bahasa Inggris, dengan halaman sumber.
2. Rumus interpolated Kneser–Ney dan satu contoh korpus mini yang hasilnya dicek dengan implementasi acuan (mis. NLTK `KneserNeyInterpolated`); catat perbedaan konvensi bila ada.
3. Vektor uji (entropy, cross-entropy, KL, softmax dengan tiga temperature, perplexity, log-sum-exp untuk logit besar) dari NumPy/PyTorch.
4. **Spesifikasi Bahasa Mini untuk modul ini**: pakai definisi di `_swarm/FOUNDATION-SPEC.md`; hitung entropy rate eksak dan perplexity n-gram orde 1–5 pada 20.000 kalimat sebagai angka acuan lab.
5. Sumber teks Indonesia untuk demo Zipf dan n-gram yang lisensinya membolehkan disertakan (ukuran ≤ 300 KB), dengan teks atribusi. Kandidat dari pramuka S4 §3e: teks negara (UUD 1945, peraturan, pidato kenegaraan) yang menurut Pasal 42 UU 28/2014 tidak dilindungi hak cipta; cek bunyi pasalnya di sumber resmi. Bila tidak ada yang pasti, pakai hanya Bahasa Mini dan tempel-teks pengguna.
6. Pengukuran Zipf (kemiringan, cakupan 100/1.000 kata teratas) pada sumber tersebut.
7. Signature fungsi dan jebakannya dari introspeksi.

## Paper & sumber kunci
- Shannon (1948), *A Mathematical Theory of Communication*; Shannon (1951), *Prediction and Entropy of Printed English*.
- Jurafsky & Martin, *Speech and Language Processing* edisi 3 (rilis draf 19 Agustus 2026): bab 3 N-gram Language Models untuk smoothing dasar, interpolasi, backoff, dan perplexity; Kneser–Ney ada di Lampiran C (hanya versi web).
- Chen & Goodman (1999), studi empiris teknik smoothing; Kneser & Ney (1995).
- Zipf (1949); Bengio dkk. (2003) bagian pendahuluan tentang kutukan dimensi pada n-gram.
- Cover & Thomas, *Elements of Information Theory*, bab 2 (rujukan lanjut).

## Miskonsepsi wajib dibahas
- "Perplexity rendah berarti jawabannya benar." Perplexity mengukur kecocokan dengan distribusi teks, bukan kebenaran fakta.
- "KL divergence adalah jarak." Tidak simetris dan tidak memenuhi ketaksamaan segitiga.
- "Temperature tinggi membuat model lebih kreatif karena tahu lebih banyak."
- "Language model menyimpan kalimat." Model menyimpan parameter distribusi bersyarat.
- "Perplexity dua model selalu bisa dibandingkan." Hanya bila tokenizer dan data ujinya sama.

## Batas cakupan
- Detail tokenisasi: M06. Neural language model: M08. Strategi sampling top-k, top-p, dan lainnya: M26.
- Kalibrasi dan halusinasi: M30. Benchmark evaluasi: M40.
