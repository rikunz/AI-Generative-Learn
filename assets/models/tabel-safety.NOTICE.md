# tabel-safety

Tabel bersumber tentang struktur dan angka kunci system card tiga vendor serta kerangka keselamatan frontier,
status per 24 Des 2026. Dipakai modul M43 (lab `#lab-baca-system-card`). Tidak ada bobot model, teks system card
utuh, atau gambar vendor di aset ini; kutipan sumber dibatasi ≤ 25 kata.

- **Pemilik:** M43 Safety, Alignment, Keamanan & Regulasi (`_swarm/OWNERSHIP.md`). Dikemas builder M43 pada 26 Des 2026.
- **Sumber data:** sidecar riset `research/data/R43-safety-regulasi.json` → `tabel_safety` (18 baris, 5 vektor uji),
  ditambah dari catatan riset `research/R43-safety-regulasi.md`: struktur system card (§3.3), empat baris angka
  tambahan (§5.1: overrefusal Sonnet 5.6 dan Haiku 5.5, multi-giliran 32% → 92%, evaluation awareness Opus 5.6 3,5%,
  memakai jawaban bocor 3,3%), dan larik `harmless`/`overrefusal` untuk grafik (§5.1). Semua angka itu tercantum di
  log verifikasi R43 (#4–#8, #12, #14, #17, #18, #24). Dokumen asal:
  - OpenAI, *GPT-6.3 Astra System Card* (11 Des 2026), https://deploymentsafety.openai.com/gpt-6-3-astra
  - Anthropic, *System Card: Claude Opus 5.6 and Claude Sonnet 5.6* (21 Des 2026),
    https://www.anthropic.com/document/claude-opus-5-6-sonnet-5-6-system-card
  - Google DeepMind, *Gemini 4 Carbon model card* (10 Nov 2026), https://deepmind.google/models/model-cards/gemini-4-carbon/
  - Anthropic RSP v3.4 (berlaku 8 Jul 2026), https://www.anthropic.com/responsible-scaling-policy
  - Google DeepMind Frontier Safety Framework v3.1 (17 Apr 2026, PDF)
  - Anthropic, dokumentasi "API and data retention", https://platform.claude.com/docs/en/manage-claude/api-and-data-retention
- **Lisensi aset:** isinya fakta, angka, dan metadata dokumen publik (nama bagian, nilai metrik, tanggal) disertai
  URL sumbernya, bukan salinan karya. Kutipan pendek dipakai untuk rujukan dan kritik. Hak atas dokumen asli tetap
  pada vendor masing-masing.
- **Perubahan terhadap sidecar:** (1) kolom turunan `grid` memetakan `topik` ke baris grid lab (`kerangka` →
  Kerangka keselamatan; `konten_berbahaya`/`overrefusal` → Perilaku dan konten; `injeksi` → Injeksi; `alignment` →
  Alignment; `akses_bergerbang` → Pengaman); (2) kolom `asal` (`sidecar` atau `R43 §5.1`); (3) kolom `peringatan`
  pada dua metrik evaluation awareness yang definisinya berbeda antarvendor (OpenAI 27,26% vs Anthropic 3,5%);
  (4) objek `vendor`, `struktur`, `kosong` (bagian yang tidak ada di model card Google), `harmless`, `overrefusal`.
  Nilai lain disalin apa adanya.
- **Catatan ketidakpastian (R43 §15):** arah tanda angka Gemini 4 Carbon (+1,10 pp Tone dan Unjustified-refusals)
  tidak dinyatakan eksplisit per baris; kartu menyebut keduanya "performing similarly". Angka injeksi OpenAI
  (bagian 3.3) tidak dibaca riset, sehingga baris itu hanya mencatat keberadaan bagiannya.
- **Perintah pembuat:**

  ```bash
  cd modules/m43-safety-regulasi
  ../../.work/venv/Scripts/python.exe code/buat_aset.py
  ```

  Python 3.12, pustaka standar saja. Ukuran keluaran 15.315 byte.
