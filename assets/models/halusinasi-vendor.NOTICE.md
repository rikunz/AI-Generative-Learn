# halusinasi-vendor

Tabel 25 angka halusinasi, faktualitas, dan kejujuran dari dokumen resmi vendor dan satu papan pihak ketiga, masing-masing
dengan definisi metrik, penyebut, data uji, grader, setelan, versi dokumen, arah metrik, tanggal, dan URL. Dipakai M30
`lab-angka-vendor`. Tabel ini sengaja **tidak** berisi peringkat: angka hanya sebanding di dalam tabel atau dokumen yang sama.

- **Pemilik:** M30 Halusinasi & kalibrasi (`_swarm/OWNERSHIP.md`). Dikemas builder M30 pada 26 Des 2026.
- **Sumber:** sidecar riset `research/data/R30-halusinasi.json` → `halusinasi_vendor` (dibaca riset dan diverifikasi agen
  verifikasi M30 pada 24 Des 2026; log verifikasi di R30 §15). Dokumen asal:
  - OpenAI, *GPT-6.3 Astra System Card* §3.4 (11 Des 2026): https://deploymentsafety.openai.com/gpt-6-3-astra/hallucinations
  - OpenAI, *GPT-5 System Card* (PDF 13 Agu 2025): https://cdn.openai.com/gpt-5-system-card.pdf
  - OpenAI, *OpenAI o3 and o4-mini System Card* (16 Apr 2025): https://cdn.openai.com/pdf/2221c875-02dc-4789-800b-e7758f3722c1/o3-and-o4-mini-system-card.pdf
  - Anthropic, *Claude Opus 5.6 and Sonnet 5.6 System Card* (21 Des 2026): https://www.anthropic.com/document/claude-opus-5-6-sonnet-5-6-system-card
  - Anthropic, *Transparency Hub* (2 Okt 2026): https://www.anthropic.com/transparency
  - Google DeepMind, kartu model Gemini 4 Argon (13 Okt 2026) dan Gemini 4 Carbon (10 Nov 2026): https://deepmind.google/models/model-cards/
  - Vectara, *Hallucination Leaderboard* (HHEM-2.3, diperbarui 30 Nov 2026): https://github.com/vectara/hallucination-leaderboard
- **Lisensi:** isi aset berupa angka faktual pendek, nama metrik, dan ringkasan definisi yang ditulis ulang dalam bahasa
  Indonesia, bukan salinan dokumen. Kutipan langsung dibatasi pada frasa pendek yang dibutuhkan untuk definisi. Setiap baris
  menautkan dokumen aslinya.
- **Perubahan terhadap sidecar:** (1) field `k` per baris berisi kunci banding yang dinormalisasi untuk sembilan kolom
  (`model`, `metrik`, `penyebut`, `data`, `grader`, `setelan`, `versi_eval`, `evaluator`/`pengukur`, `arah`), supaya
  variasi penulisan teks yang sama (mis. "grader baru Anthropic" dan "grader baru Anthropic (skor beda dari card lama)") tidak
  dihitung sebagai alasan; (2) field `pengukur` (OpenAI, Anthropic, Google, Vectara) karena kolom `evaluator` sidecar hanya
  membedakan "vendor" dan "pihak ketiga". Nilai, definisi, tanggal, dan URL disalin apa adanya.
- **Perintah pembuat** (dari folder modul):

  ```bash
  ..\..\.work\venv\Scripts\python.exe -I code\buat_aset.py
  ```

  Ukuran keluaran ±23 KB.
- **Batas tafsir:** baris Google tidak memuat angka karena kartu modelnya tidak mencantumkan metrik halusinasi; ketiadaan angka
  itu sendiri adalah informasi. Angka yang di dokumen aslinya hanya ada di gambar (mis. Figure 19 dan Figure 26 system card
  GPT-6.3 Astra) tidak dimasukkan.
