# VIDEO-DETAIL-PLAN — video tambahan yang lebih detail

Permintaan user, 28 Des 2026 pukul 20:03 (diketik di sesi AI Image): "ini gk bisakah videonya ditambah di detail kykCNN jg gpp gtu dr awal lbh bagus gtu kyk AI voice dan kabari untuk yg generative jg".

**Status: selesai 29 Des 2026 pukul 07.11. Ke-37 video terpasang** (114 menit, 177–194 detik per video); tiap modul M00–M46 kini punya minimal satu video dan M02–M13 punya dua. Disetujui user 28 Des 2026 ("oke gas"), naskah dan gambarnya dibuat 4 agent paralel. Daftarnya: tabel "Video detail" di `videos/README.md`; catatan pemasangan: `.work/suara-detail/terima.log`; arahan agent: `_swarm/prompts/video-detail.md`.

- Format: 2,5–3 menit, satu narator yang ceria dan jelas, satu konsep dihitung sampai tuntas dengan angka yang sudah ada di modulnya, teks berjalan di bawah. Panduan: `_swarm/VIDEO-DETAIL-GUIDE.md`. Patokan mutu: `videos/src/v-xor/`.
- 22 video lama (1–2,5 menit) tetap dipakai. Video baru melengkapinya, bukan menggantinya.
- Sasaran: ke-47 modul punya minimal satu video, dan modul dasar M02–M13 punya dua.
- Urutan mengikuti permintaan user: mulai dari modul awal.
- Kolom "dihitung" diambil dari judul bagian modul. Penulis naskah wajib memakai angka di bagian itu dan tidak menambah fakta baru.

## Kelompok 1 — modul awal (13 video)

| Id | Modul | Satu hal yang dibahas tuntas | Bagian modul |
|---|---|---|---|
| **v-xor** (percontohan) | M04 | satu neuron tidak bisa memisahkan XOR, dua neuron ReLU bisa | XOR diselesaikan dua neuron ReLU |
| v-satu-pertanyaan | M00 | perjalanan satu pertanyaan: teks → token → vektor → blok → peluang → kata berikutnya | Shape tensor dari ujung ke ujung |
| v-dimensi-tinggi | M02 | dua vektor acak hampir selalu tegak lurus bila dimensinya besar | Cosine dua vektor acak: varians tepat 1/d |
| v-cross-entropy | M03 | seberapa kaget modelnya: surprisal, cross-entropy, lalu perplexity satu kalimat | Contoh hitung: satu kalimat |
| v-learning-rate | M05 | langkah terlalu kecil lambat, terlalu besar meledak; dihitung dengan tangan | Peran learning rate, dihitung dengan tangan |
| v-hitung-huruf | M06 | mengapa model salah menghitung huruf: yang dibaca token, bukan huruf | Ejaan dan menghitung huruf |
| v-negative-sampling | M07 | satu langkah belajar word2vec dengan angka: yang cocok ditarik, yang acak didorong | Satu langkah dengan angka |
| v-gradien-memudar | M08 | mengapa RNN lupa: perkalian berulang, tiga langkah lalu puluhan | Contoh skalar tiga langkah |
| v-beam-search | M09 | pilihan terbaik sekarang belum tentu kalimat terbaik | Hitungan tangan: model mainan tiga langkah |
| v-akar-dk | M10 | mengapa skor attention dibagi akar d: tanpa itu softmax jenuh | Penurunan: Var(q·k) = d_k |
| v-buta-urutan | M11 | attention tidak tahu urutan; buktinya, lalu obatnya | Cek dengan angka yang bisa dihitung tangan |
| v-residual | M12 | jumlah yang tidak pernah dihapus, dan jalan raya gradien | Jalan raya gradien |
| v-loss-awal | M13 | loss pertama harus dekat ln V; cara menemukan bug sebelum training panjang | (a) Loss awal ≈ ln V, dan mengapa sedikit di atasnya |

## Kelompok 2 — modul tengah yang belum punya video (7 video)

| Id | Modul | Satu hal yang dibahas tuntas | Bagian modul |
|---|---|---|---|
| v-tiga-objektif | M14 | satu kalimat, tiga cara belajar: tebak berikutnya, isi rumpang, tulis ulang | Hitungan wajib: target belajar per sekuens |
| v-minhash | M15 | mencari dokumen kembar tanpa membandingkan semua pasangan | MinHash: tanda tangan pendek yang menyimpan Jaccard |
| v-scaling-law | M16 | anggaran compute yang sama: model lebih besar atau data lebih banyak? | Hoffmann dkk. 2022 (Chinchilla) |
| v-hitung-parameter | M20 | dari config.json ke 124.439.808 parameter, cocok sampai satuan | GPT-2 small sampai 124.439.808 |
| v-diffusion-teks | M21 | menulis dengan membuka banyak kata sekaligus, bukan kiri ke kanan | Proses balik: tebak semua, buka sebagian, ulangi |
| v-label-mask | M22 | token mana yang dilatih saat instruction tuning, dan mengapa akhir giliran wajib ikut | Penurunan wajib: label mask C3 |
| v-suara-terbanyak | M25 | menjawab berkali-kali lalu voting: kapan menolong, kapan tidak | Voting mayoritas: penurunan binomial |

## Kelompok 3 — modul lanjutan dan industri yang belum punya video (17 video)

| Id | Modul | Satu hal yang dibahas tuntas | Bagian modul |
|---|---|---|---|
| v-prompt-cache | M27 | kapan prompt caching untung, dan satu karakter yang membatalkannya | Penurunan biaya: kapan cache untung? |
| v-bilang-tidak-tahu | M30 | mengapa model menebak, dan kapan lebih baik berkata tidak tahu | Penurunan ambang jawab |
| v-tool-call | M31 | satu putaran tool: siapa yang meminta, siapa yang menjalankan | Loop pemanggilan: permintaan, eksekusi, hasil, jawaban |
| v-checkpoint-agent | M33 | seberapa sering agent harus menyimpan pekerjaannya | Penurunan 3: seberapa sering menyimpan (Young 1974) |
| v-patch-gambar | M34 | gambar dipotong menjadi patch lalu menjadi token | Berapa patch, berapa token? |
| v-token-suara | M35 | berapa token satu detik suara | Rumus laju frame dan laju token |
| v-codebook-gambar | M36 | gambar menjadi bilangan bulat, lalu digambar token demi token | Hitungan: berapa token, berapa bit |
| v-token-aksi | M37 | gerakan robot ditulis sebagai token | Hitungan wajib: token, bit, dan galat |
| v-kuantisasi | M38 | membulatkan bobot ke 4 bit: penggaris, galat, dan akibatnya | Kuantisasi seragam: penggaris di atas rentang bobot |
| v-continuous-batching | M39 | melayani banyak permintaan sekaligus tanpa saling menunggu | Dari batch statis ke continuous batching |
| v-selisih-skor | M40 | model A 2 poin lebih tinggi: nyata atau kebetulan? | Uji McNemar: hanya soal diskordan yang penting |
| v-patching | M41 | menukar satu aktivasi untuk menemukan bagian yang membawa jawaban | Activation patching: komponen mana membawa perbedaan |
| v-superposition | M42 | lima fitur dijejalkan ke dua dimensi | Toy model: lima fitur, dua dimensi |
| v-base-rate | M43 | penyaring "99% akurat" yang tetap sering salah blokir | Presisi pada base rate rendah: aturan Bayes |
| v-resmi-atau-spekulasi | M44 | membedah satu klaim tentang model frontier: resmi, terukur, atau spekulasi | Tiga label dan prosedurnya |
| v-biaya-tugas | M45 | model murah bisa lebih mahal per tugas yang selesai | Penurunan biaya harapan |
| v-kanari | M46 | nol keluhan bukan bukti aman: berapa besar kanari yang cukup | Aturan tiga: nol keluhan bukan bukti aman |

## Urutan kerja tiap video

1. Naskah dari bagian modul di atas → `suara.py takar` (150–190 detik) → daftar kalimat ke pelayan suara.
2. Komposisi di `videos/src/<id>/index.html` → `intip.mjs` sampai "tidak ada masalah" dan semua petak dilihat.
3. Suara dan render di Colab, bergantian dengan AI Voice dan AI Image (satu sesi GPU gratis).
4. Pasang di halaman modul dan `pages/sumber-belajar.html`, lalu `check-page.mjs`.

Laju terukur 28 Des 2026: suara ±15 detik per kalimat (±8 menit per video), render ±6,5 menit per video dan bisa berjalan bersamaan dengan suara video berikutnya.
