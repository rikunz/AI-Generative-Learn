# NARASI-GUIDE — naskah suara untuk video kursus

Ke-22 video kursus awalnya tanpa suara. Sekarang tiap video diberi narasi Bahasa Indonesia oleh **satu narator** (keputusan user, 28 Des 2026).
Komposisinya **tidak dirender ulang**. Kalimat ditaruh di adegan yang waktunya sudah tetap; bila ucapannya lebih lama daripada jatahnya, waktu tampil gambar direnggangkan otomatis (`videos/kit/campur.py`).

Penulis naskah hanya menulis `videos/src/<id>/naskah.json`. Suara dibuat belakangan di Google Colab dari berkas itu, oleh orchestrator.

> Versi dua tokoh (Detektif Hening dan satu penanya) sempat dibuat untuk 12 video, lalu dibatalkan user sesudah menontonnya: "ini 2 karakter jelek". Cadangannya di `.work/video-dua-tokoh/`. Jangan kembali ke dialog tanpa permintaan user.

## 1. Narator

- Satu orang yang menjelaskan sendiri: ramah, ceria, dan jelas. Tidak ada dialog, nama tokoh, wajah, atau suara lain.
- Suaranya rancangan VoxCPM2 dari deskripsi teks, bukan tiruan orang nyata. Acuannya `videos/kit/tokoh/narator.flac` (disalin dari video `v-suara-ke-mel` kursus AI Voice), nadanya sekitar 120 Hz, temponya sekitar 13,5 huruf per detik.
- Nada ceria datang dari kalimatnya: pertanyaan pendek yang langsung dijawab ("Kenapa dikecilkan? Supaya …"), ajakan ("Yuk", "Lihat"), dan reaksi singkat ("Ternyata tidak!"). Pakai hemat, sekitar 3–5 kali per video.
- Buka dengan sesuatu yang konkret dari layar, bukan definisi. Tutup dengan inti pelajarannya, atau ajakan mencoba labnya bila layar menyebut lab itu.
- Contoh acuan yang disetujui user: `videos/src/v-self-attention/naskah.json`.

## 2. Isi

1. **Jangan menambah fakta.** Setiap angka, istilah, dan klaim harus ada di layar video itu, di keterangan (`figcaption`) videonya, atau di bagian modul tempat video itu disematkan. Ragu berarti jangan ditulis.
2. **Jangan membacakan takarir.** Teksnya sudah terbaca di layar. Narasi menjelaskan maknanya: apa yang sedang terjadi, kenapa begitu, apa yang harus dilihat.
3. **Selaras dengan gerak.** Sebut sesuatu saat ia sedang tampil atau baru muncul, jangan mendahului. Angka baru boleh diucapkan setelah angkanya terlihat (toleransi 0,5 detik).
4. Pilih **satu atau dua angka kunci** per adegan. Rumus tidak dieja; katakan maksudnya ("skor dibagi akar dimensinya", bukan "ki kali ka dibagi akar de ka").
5. Contoh rancangan, simulasi, atau ilustrasi yang diberi label di layar jangan diceritakan sebagai data nyata.
6. Pembulatan harus jujur: 0,98 boleh "sembilan puluh delapan persen"; 0,117 jangan menjadi "dua belas persen" tanpa kata "hampir" atau "sekitar".

## 3. Bahasa

- Bahasa lisan yang rapi: kalimat pendek, kata kerja aktif, satu gagasan per kalimat. Enak diucapkan dalam satu tarikan napas. Baca dalam hati; kalau tersandung, tulis ulang.
- Hindari kalimat klise ("mari kita selami", "luar biasa", "tahukah kamu") dan pujian kosong.
- **Angka ditulis dengan huruf**: "enam belas ribu", "nol koma satu tujuh". Tidak ada digit dan tidak ada simbol (%, =, +, ×, →, kurung, tanda kutip, tanda pisah panjang).
- Istilah teknis tetap bahasa Inggris seperti di modul (token, reward, attention, router).
- **Singkatan dan istilah yang rawan salah ucap** wajib punya `lafal`, yaitu ejaan untuk model suara. `tulis_naskah.py` mengisinya otomatis dari daftar ini:

| Di `teks` | Di `lafal` | | Di `teks` | Di `lafal` |
|---|---|---|---|---|
| LLM | el el em | | GPT-2, ChatGPT | ji pi ti dua, Chat ji pi ti |
| RAG | rag | | LoRA | lora |
| RoPE | rop | | LSTM, RNN | el es te em, er en en |
| cache | kes | | FFN | ef ef en |
| ReLU | relu | | HNSW | ha en es we |
| key | ki | | merge | merj |
| top-k, top-p | top ka, top pe | | gibibyte, terabyte | gibibait, terabait |

- Hindari pasangan kata yang mudah salah dengar. Yang pernah terjadi: "setelannya" terdengar "setelahnya", "tanggal" terdengar "tangga", "kotak kecil" terdengar "kota kecil", "vektor" terdengar "faktor".

## 4. Waktu

- Jalankan `node tools/naskah.mjs layar <id>` untuk melihat adegan, takarir, dan detik munculnya setiap tulisan di layar.
- `mulai` = detik kalimat mulai. `batas` = detik kalimat seharusnya selesai. Keduanya memakai waktu video senyap. Kalimat yang lebih lama daripada jatahnya tidak dipercepat: gambar di rentang itu melambat, terutama di frame yang diam.
- Lama ucapan kira-kira jumlah huruf dibagi 13,5. Pemeriksa menghitungnya dan menolak kalimat yang akan membuat gambar melambat lebih dari 2,4 kali.
- Mulai ≥ 0,4 detik setelah judul adegan muncul. Selesai sebelum judul berikutnya muncul. Jarak antarkalimat ≥ 0,2 detik.
- Sekitar 12–21 kalimat per video 70–150 detik. Satu kalimat 25–125 huruf. Suara tidak stabil di bawah ±18 huruf, dan yang terlalu panjang sulit diperbaiki.
- Jangan menulis kalimat penutup "dibuat dengan AI". Kalimat itu ditambahkan otomatis sesudah gambar selesai.

## 5. Format berkas

```json
{
  "id": "v-grpo",
  "durasi": 90,
  "narasi": [
    { "mulai": 0.7, "batas": 5.0, "oleh": "narator", "teks": "Tiga tambah empat berapa? Jawabannya kita rahasiakan dari model." },
    { "mulai": 5.2, "batas": 10.0, "oleh": "narator", "teks": "Lalu ia belajar dari mana? Dari nilai yang ia dapatkan nanti." }
  ]
}
```

- `teks` = kalimat yang diharapkan terdengar; Whisper mencocokkan suara dengan ini. `lafal` (opsional) = ejaan khusus untuk model suara, isinya sama tetapi ditulis seperti bunyinya.
- Kunci lain tidak boleh ada. `durasi` = `data-duration` komposisi.

## 6. Urutan kerja per video

1. `node tools/naskah.mjs layar <id>`.
2. Baca bagian modul tempat video disematkan: cari `<id>.mp4` di `modules/*/index.html`, baca `figcaption`-nya dan paragraf di sekitarnya. Baca komposisinya (`videos/src/<id>/index.html`) bila perlu tahu kapan sesuatu bergerak.
3. Tulis `naskah.json`.
4. `node tools/naskah.mjs cek <id>` sampai **LOLOS**. Pertimbangkan setiap catatan; boleh dibiarkan bila memang disengaja.
5. `node tools/naskah.mjs tampil <id>`, lalu baca ulang dari atas seperti penonton yang baru pertama kali melihat topiknya. Periksa:
   - Apakah kalimat berikutnya menyambung dengan kalimat sebelumnya?
   - Apakah setiap angka benar-benar ada di layar dan sudah terlihat saat diucapkan?
   - Apakah ada kalimat yang hanya mengulang takarir?
   - Apakah setiap pertanyaan langsung dijawab?

Penulis naskah **tidak** menyentuh Colab, tidak merender, tidak membuka peramban, dan tidak mengubah berkas lain.
