# Generative AI Engineering: dari vektor kata sampai LLM multimodal dan industri

Kursus interaktif berbahasa Indonesia tentang generative AI untuk teks: dari vektor kata dan attention sampai Transformer, Mixture of Experts, reasoning model, LLM multimodal, dan praktik industri. Semua halaman berupa HTML statis yang berjalan di browser, online maupun offline.

**Buka versi online: https://ai-generative.rikunz.online/**

- 47 modul (M00–M46) dalam 9 bagian, ±132 jam materi.
- 267 lab interaktif (52 di antaranya 3D), 618 soal kuis, 839 istilah glosarium, dan 59 video bernarasi.
- Istilah teknis tetap dalam bahasa Inggris. Pembaca yang dituju: AI engineer pemula yang ingin mampu membangun dan membedah LLM.
- Isi, harga, dan nama model berlaku per **Desember 2026**.

## Mulai

Klik ganda `index.html`. Halaman, lab, dan kuis berjalan dari `file://` tanpa instalasi dan tanpa internet.

Pemutar YouTube tersemat butuh alamat `http://`. Di Windows, jalankan `serve.bat` (butuh Python di `PATH`). Di macOS atau Linux:

```bash
python3 -m http.server 8000 --bind 127.0.0.1
```

Progres belajar disimpan di browser, terpisah untuk tiap alamat. Progres dari `file://` tidak muncul di versi online, dan sebaliknya.

## Isi kursus

| Bagian | Modul |
|---|---|
| I · Orientasi & Fondasi | M00 Orientasi · M01 Sejarah 1948–2026 · M02 Vektor · M03 Probabilitas & n-gram · M04 Fully connected layer · M05 Backprop |
| II · Teks menjadi Vektor | M06 Tokenisasi · M07 Word embedding · M08 RNN & LSTM · M09 Seq2seq & attention pertama |
| III · Transformer | M10 Self-attention · M11 Posisi & RoPE · M12 Blok Transformer · M13 GPT dari nol |
| IV · Pretraining & Arsitektur Modern | M14 Paradigma pretraining · M15 Data · M16 Training skala besar · M17 Efisiensi attention · M18 Attention konteks sejuta token · M19 Mixture of Experts · M20 Bedah model terbuka · M21 Arsitektur alternatif |
| V · Post-training & Reasoning | M22 Instruction tuning · M23 LoRA · M24 RLHF, DPO, GRPO · M25 Reasoning |
| VI · Memakai Model | M26 Decoding · M27 Context engineering · M28 Embedding & vector search · M29 RAG · M30 Halusinasi · M31 Tool use & MCP · M32 Agent · M33 Harness |
| VII · Multimodal | M34 Vision–language · M35 Audio & omni · M36 Generasi multimodal · M37 World model & VLA |
| VIII · Efisiensi & Deployment | M38 Kuantisasi & distilasi · M39 Inference & serving |
| IX · Evaluasi, Interpretability, Safety & Industri | M40 Evaluasi · M41–M42 Interpretability · M43 Safety & regulasi · M44 Bedah model frontier · M45 Ekonomi & pemilihan model · M46 LLMOps & capstone |

## Yang membuatnya berbeda

- **Lab menghitung sungguhan.** Sebuah LLM kecil (260 ribu parameter) berjalan di browser: setiap tensor bisa dilihat, dimatikan, ditambal, dan dikuantisasi.
- **Bahasa Mini.** Korpus sintetis Bahasa Indonesia yang distribusi aslinya diketahui persis, sehingga setiap model bisa dibandingkan dengan jawaban yang benar.
- **Kode dari tokenizer sampai server.** Proyek `llm_mini` tumbuh modul demi modul. Kode training ditulis dan dijelaskan, tetapi tidak dijalankan sampai selesai, karena mesin pembuat tidak punya GPU.
- **Bertanggal dan bersumber.** Harga, skor, dan lineup model disertai sumber dan tanggal.

## Kode Python

Kode pendamping ada di `modules/*/code/`, proyek benang merahnya di [project/](project/README.md). Cara menyiapkan lingkungan dijelaskan di modul M00.

## Video

Video tidak ikut repo ini karena ukurannya 1,4 GB. Versi online memutarnya dari penyimpanan terpisah, yang alamatnya diatur di `HOSTING` dalam [assets/js/core/course.js](assets/js/core/course.js). Komposisi, naskah, dan cara merendernya ada di [videos/](videos/README.md). Suara narator dibuat dengan AI.

## Struktur folder

```text
index.html     beranda kursus
modules/       halaman modul, lab, dan kode pendamping
pages/         glosarium, indeks fungsi, sumber belajar
project/       proyek benang merah llm_mini
assets/        design system, library lab, potongan model publik
research/      catatan riset per modul
videos/        komposisi dan naskah video (tanpa MP4)
tools/         tool pemeriksa dan pembangkit
_swarm/        rencana dan panduan pembuatan kursus
```

## Sumber dan lisensi pihak ketiga

Kursus ini dibuat untuk pemakaian non-komersial. Asal dan lisensi setiap potongan model dan data tercatat di berkas `*.NOTICE.md` di `assets/models/`. KaTeX dan three.js disertakan bersama lisensinya di `assets/vendor/`.
