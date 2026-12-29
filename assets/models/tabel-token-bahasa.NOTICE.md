# NOTICE — aset `tabel-token-bahasa`

- **Isi:** tabel angka untuk `lab-token-indonesia` (M06):
  - jumlah token per bahasa × tokenizer pada korpus paralel NTREX-128 (10 bahasa: Inggris, Indonesia, Melayu, Filipino, Vietnam, Hindi, Arab, Thai, Mandarin, Jepang; 8 tokenizer: GPT-2 `r50k_base`, `cl100k_base`, `o200k_base`, Qwen3.5, Gemma 4, DeepSeek-V4, XLM-R, IndoBERT);
  - jumlah kata (dipisah spasi), karakter (code point tanpa newline), dan byte UTF-8 per bahasa;
  - tingkat `[UNK]` IndoBERT per bahasa (7 bahasa dari sidecar riset; Melayu, Filipino, dan Jepang diukur builder M06 pada 25 Des 2026 dengan `code/bandingkan_tokenizer.py --tokenizer indobert`, yang jumlah tokennya sama persis dengan sidecar);
  - pemecahan 26 kata berimbuhan Indonesia oleh 5 tokenizer (`r50k_base`, `o200k_base`, Qwen3.5, Gemma 4, IndoBERT) dan rata-rata token per kata.
- **Sumber angka:** dihitung riset M06 pada 24 Desember 2026 (`research/R06-tokenisasi.md` §5.1, sidecar `research/data/R06-tokenisasi.json` bagian `tabel_token_bahasa` dan `morfologi_id`; skrip riset `part3.py`; diulang di kursus oleh `modules/m06-tokenisasi/code/bandingkan_tokenizer.py`). Tokenizer: tiktoken 0.14.0 dan `tokenizer.json` resmi `Qwen/Qwen3.5-0.8B`, `google/gemma-4-E2B-it`, `deepseek-ai/DeepSeek-V4-Flash`, model SentencePiece `FacebookAI/xlm-roberta-base`, `vocab.txt` `indobenchmark/indobert-base-p1`. Setiap kalimat di-encode terpisah tanpa special token, lalu dijumlah.
- **Korpus pengukuran:** NTREX-128 (Federmann, Kocmi & Xin 2022, "NTREX-128 – News Test References for MT Evaluation of 128 Languages", SUMEval 2022), 1.997 kalimat berita WMT19 terjemahan manusia dari bahasa Inggris; https://github.com/MicrosoftTranslator/NTREX. Lisensi korpus: **CC BY-SA 4.0** (README dan `LICENSE.md` repositori resmi, dicek riset M06 24 Des 2026).
- **Mengapa tidak disimpan di `assets/models/sa/`:** aset ini **tidak memuat kalimat NTREX** sama sekali, hanya bilangan hasil hitung (jumlah token, kata, karakter, byte) dan potongan 26 kata Indonesia pilihan riset M06 yang bukan cuplikan NTREX. Korpus dikutip sebagai sumber pengukuran.
- **Atribusi yang ditampilkan di lab:** "Diukur pada NTREX-128 (Federmann dkk. 2022, CC BY-SA 4.0); angka hasil hitung riset M06, 24 Des 2026."
- **Tanggal pengemasan:** 25 Desember 2026.
- **Perintah pembuat:** `.work/venv/Scripts/python.exe -I modules/m06-tokenisasi/code/buat_aset_tabel.py` (Python 3.12.10, tanpa dependensi luar).
- **Perubahan terhadap sumber:** angka disalin apa adanya dari sidecar, ditambah tingkat `[UNK]` IndoBERT untuk tiga bahasa yang belum ada di sidecar (msa 16/53.911, fil 16/92.292, jpn 57.044/58.315; diberi field `sumber`). Skrip pengemas menghitung ulang turunan sebagai cek: premium Indonesia o200k 65.935 / 51.860 = 1,27140; GPT-2 106.189 / 52.128 = 2,03708; Qwen3.5 58.613 / 52.831 = 1,10944; Gemma 4 61.128 / 53.048 = 1,15231 (sama dengan vektor uji R06 §7.5).
- **Ukuran berkas:** `tabel-token-bahasa.js` 9.038 byte.
