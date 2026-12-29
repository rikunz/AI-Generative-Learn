# M35 — Audio, Speech & Model Omni Real-time

```json
{
  "code": "M35",
  "slug": "audio-omni",
  "title": "Audio, Speech & Model Omni Real-time",
  "short": "Audio & omni real-time",
  "part": "p7",
  "level": "Menengah–lanjut",
  "minutes": 135,
  "prereq": ["M34"],
  "wave": 6,
  "scope": "Bagaimana LLM mendengar dan berbicara: suara menjadi token lewat codec neural, pipeline berantai vs speech-to-speech, desain Thinker–Talker, model full-duplex, anggaran latensi percakapan, dan API real-time. Rincian pengolahan suara ada di kursus AI Voice.",
  "anchors": ["s-suara-jadi-token", "s-codec-rvq", "s-berantai-vs-langsung", "s-thinker-talker", "s-full-duplex", "s-latensi-percakapan", "s-api-realtime", "s-peta-omni"],
  "labs": [
    { "id": "lab-token-audio", "title": "Berapa Token Satu Detik Suara?", "kind": ["2D", "kalkulator"] },
    { "id": "lab-rvq", "title": "Residual Vector Quantization", "kind": ["2D"] },
    { "id": "lab-duplex-3d", "title": "Aliran Full-duplex", "kind": ["3D", "simulasi"] },
    { "id": "lab-latensi-suara", "title": "Waterfall Latensi Percakapan", "kind": ["2D", "kalkulator"] },
    { "id": "lab-thinker-talker", "title": "Thinker & Talker", "kind": ["2D", "simulasi"] }
  ],
  "terms": ["Speech tokenizer", "Codec audio neural", "Residual vector quantization", "Token semantik", "Token akustik", "Speech LLM", "Pipeline berantai", "Speech-to-speech", "Thinker–Talker", "Full-duplex", "Interupsi", "Time-to-first-audio", "Model omni", "Frame audio", "Codebook", "Bitrate", "Quantizer dropout", "Kode mati", "RQ-Transformer", "Acoustic delay", "Inner monologue", "Half-duplex", "VAD", "Endpointing", "Barge-in", "Backchannel", "Code2Wav", "Delegasi suara"],
  "fns": ["openai.realtime", "transformers.MimiModel.encode", "transformers.MimiModel.decode", "transformers.EncodecModel.encode", "transformers.MimiConfig", "websockets.asyncio.client.connect", "torch.randn", "math.log2", "numpy.zeros", "numpy.array", "base64.b64encode"],
  "assets": ["tabel-omni"],
  "project": [],
  "videos": []
}
```

**Pertanyaan pemandu.** Bagaimana model yang memprediksi token berikutnya bisa bercakap-cakap dengan suara, menyela dan disela, dengan jeda di bawah satu detik?

Modul ini sengaja ringkas. Pengolahan sinyal suara, ASR, TTS, dan codec dibahas tuntas di kursus tetangga AI Voice; di sini fokusnya pada cara suara masuk dan keluar dari sebuah LLM.

## Tujuan belajar
1. Menjelaskan bagaimana gelombang suara menjadi deretan token diskret melalui codec neural dengan residual vector quantization.
2. Membedakan token semantik dari token akustik dan peran masing-masing.
3. Membandingkan pipeline berantai (pengenalan suara → LLM → sintesis) dengan model speech-to-speech dari sisi latensi, mutu, dan kendali.
4. Menjelaskan desain Thinker–Talker: satu bagian bernalar dalam teks, satu bagian menghasilkan token suara secara streaming.
5. Menjelaskan full-duplex: mendengar dan berbicara sekaligus dalam aliran paralel, termasuk penanganan interupsi.
6. Menyusun anggaran latensi percakapan dan menyebut sumber jeda terbesar.
7. Menjelaskan bentuk API real-time dan apa yang dibayar.

## Outline
1. `s-suara-jadi-token` Dari gelombang ke frame ke token; laju token per detik dibanding teks.
2. `s-codec-rvq` Codec neural dan RVQ; lapis pertama membawa isi, lapis berikut membawa detail.
3. `s-berantai-vs-langsung` Tiga arsitektur: berantai, LLM dengan masukan audio, speech-to-speech penuh.
4. `s-thinker-talker` Thinker–Talker dan streaming keluaran suara.
5. `s-full-duplex` Aliran paralel pengguna, model, dan teks batin; giliran bicara tanpa aturan tangan.
6. `s-latensi-percakapan` Anggaran latensi: deteksi akhir ucapan, token pertama, audio pertama, jaringan.
7. `s-api-realtime` API real-time: sesi, event, audio masuk dan keluar, harga token audio dan harga per menit (per 24 Des 2026: GPT-Live $0,05/menit; `gemini-live-duplex-1` $0,09/menit ditambah token thinking; R35).
8. `s-peta-omni` Peta model pada tanggal riset: terbuka dan tertutup, lisensi, kemampuan.

## Penurunan & hitungan wajib
- Token per detik = frame per detik × jumlah codebook (f × Q); contoh dua codec. Delay pattern dan RQ-Transformer **tidak** mengurangi token per detik; yang turun hanya jumlah langkah berurutan model besar (f per detik, ditambah Q−1 langkah ekor pada delay pattern), seperti di paper Moshi (R35).
- Bitrate codec = frame per detik × jumlah codebook × log₂(ukuran codebook).
- Anggaran latensi dua arsitektur dengan angka contoh berlabel aturan praktis.
- Token audio untuk percakapan 10 menit dan biayanya pada satu harga contoh bertanggal.

## Lab interaktif wajib
- **`lab-token-audio` Berapa Token Satu Detik Suara?** (2D, kalkulator). Laju frame, jumlah codebook, ukuran codebook → token per detik, bitrate, dan token untuk durasi tertentu, dibandingkan dengan laju token teks ucapan. *Yang harus disadari:* suara jauh lebih boros token daripada teks dengan isi yang sama.
- **`lab-rvq` Residual Vector Quantization** (2D). Sekumpulan vektor dikuantisasi bertahap: tiap tahap mengkuantisasi sisa tahap sebelumnya (codebook dilatih k-means di browser). Grafik error terhadap jumlah tahap. *Yang harus disadari:* tahap awal menangkap bentuk kasar, tahap berikutnya menambah detail; karena itu token lapis pertama paling bermakna.
- **`lab-duplex-3d` Aliran Full-duplex** (3D, simulasi). Tiga jalur paralel sepanjang sumbu waktu: suara pengguna, suara model, teks batin model. Skenario: giliran biasa, pengguna menyela, model memberi tanda mendengar. *Yang harus disadari:* pada full-duplex tidak ada "giliran" yang kaku; model memodelkan kedua aliran sekaligus.
- **`lab-latensi-suara` Waterfall Latensi Percakapan** (2D, kalkulator). Batang berurutan untuk tiap tahap pada arsitektur berantai dan langsung; slider tiap tahap; garis target kenyamanan percakapan (dilabeli aturan praktis dengan sumber).
- **`lab-thinker-talker` Thinker & Talker** (2D, simulasi). Thinker mengeluarkan token teks; Talker mengubahnya menjadi token suara dengan jeda tertentu; decoder streaming mengeluarkan audio per potongan. Slider ukuran potongan dan jeda melihat pengaruhnya pada audio pertama.

## Gambar & diagram wajib
- G1 Dari gelombang ke token.
- G2 RVQ bertingkat.
- G3 Tiga arsitektur suara berdampingan.
- G4 Thinker–Talker.
- G5 Aliran full-duplex.
- G6 Anggaran latensi.

## Kode & fungsi wajib
- Tidak ada kartu fungsi wajib; kartu `kind: 'api'` untuk API real-time bila dicontohkan, dari dokumentasi resmi pada tanggal riset.
- Kode pendamping: `code/rvq_dari_nol.py` (dijalankan), `code/hitung_token_audio.py`, `code/realtime_contoh.py` (`[tidak dijalankan]`: butuh API berbayar).

## Aset nyata & tool eksternal
- `tabel-omni`: tabel model suara dan omni dengan lisensi dan sumber.
- Rujukan silang ke kursus AI Voice untuk modul codec, model speech-to-speech, dan voice agent.

## Deliverable riset
1. Laju frame, jumlah dan ukuran codebook codec yang dipakai model speech-to-speech terbuka, dari paper atau konfigurasi resmi.
2. Desain Thinker–Talker dan full-duplex dari paper asli (pramuka S2 §5b sebagai titik awal).
3. **Tabel model suara dan omni** pada tanggal riset (sidecar): organisasi, tanggal, desain, lisensi, ketersediaan bobot.
4. API real-time vendor pada tanggal riset: bentuk sesi, harga token audio, batas; dari dokumentasi resmi (S1 §9 butir 12 sebagai petunjuk).
5. Angka latensi dari sumber primer dengan kondisinya; yang berupa aturan praktis diberi label. Kursus AI Voice punya temuan terukur yang bisa dirujuk (`../AI Voice/_swarm/FACTS.md`).
6. Vektor uji RVQ.

## Paper & sumber kunci
- Zeghidour dkk. (2021), SoundStream; Défossez dkk. (2022), EnCodec.
- Défossez dkk. (2024), Moshi.
- Laporan teknis model omni dengan desain Thinker–Talker (ID di pramuka S2 §5b).
- Radford dkk. (2022), Whisper (sebagai encoder audio yang umum).
- Dokumentasi API real-time vendor.

## Miskonsepsi wajib dibahas
- "Model suara hanyalah pengenal suara + LLM + pembaca teks yang digabung."
- "Token audio semurah token teks."
- "Latensi rendah hanya soal model yang cepat." Deteksi akhir ucapan dan jaringan sering lebih menentukan.
- "Semua model omni bisa disela." Diajarkan dalam tiga tingkat: turn-based; half-duplex dengan barge-in lewat VAD (mis. `server_vad` + `interrupt_response` OpenAI); dan full-duplex (Moshi, GPT-Live, `gemini-live-duplex-1`).

## Batas cakupan
- Fisika suara, DSP, ASR, TTS, codec secara rinci, dan voice agent produksi: kursus AI Voice. Visi: M34. Generasi gambar dan video: M36. Serving: M39.
