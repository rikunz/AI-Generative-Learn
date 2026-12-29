# harga-snapshot

Tabel harga resmi LLM API bertanggal dan data pendukung modul M45 Ekonomi LLM & Memilih Model. Disimpan di
`VAI.assets['harga-snapshot']`. Tidak ada bobot model, teks berhak cipta, atau gambar di aset ini.

- **Pemilik:** M45 (`_swarm/OWNERSHIP.md`, baris `harga-snapshot`; satu-satunya pemakai). Dikemas builder M45 pada
  26 Des 2026. Bukan aset pra-gelombang.
- **Sumber:** sidecar riset `research/data/R45-ekonomi-model.json` (riset R45 final, diverifikasi 24 Des 2026). Aset ini
  hanya mengemas sidecar (FOUNDATION-SPEC §5, "aset tabel bersumber"); tidak ada angka yang diubah.
- **Isi:**
  1. `model` — 15 model, tarif Standard per 1 juta token (input, cache read, tulis cache TTL pendek/panjang, output),
     ambang tarif konteks panjang dan jenisnya (`ambang_inklusif`), tarif di atas ambang (`long`), pengali batch, mode
     cepat, jendela latar, tarif off-peak, jendela konteks resmi, URL, dan tanggal baca. Halaman yang dibaca
     24 Des 2026: https://developers.openai.com/api/docs/pricing.md, https://platform.claude.com/docs/en/about-claude/pricing,
     https://ai.google.dev/gemini-api/docs/pricing.md.txt, https://api-docs.deepseek.com/quick_start/pricing,
     https://docs.grok.com/developers/models.md.
  2. `pengubah` — 16 baris diskon/premi per vendor (batch, Flex, jendela latar, Fast/Ultrafast/Priority, residensi,
     contributor tier, off-peak, tarif konteks panjang), masing-masing dengan URL.
  3. `deret` — 7 seri harga ID model pada halaman resmi 24 Des 2026 + tanggal rilis dari changelog OpenAI, release notes
     Anthropic, changelog Gemini API, dan catatan rilis xAI (tanggal grok-4.20-0309 dari nama snapshot, ditandai).
  4. `setara` — deret harga kemampuan setara GPT-4-0314 (GPQA dan MMLU) dari Epoch AI, "LLM inference price trends"
     (12 Mar 2025), https://epoch.ai/data-insights/llm-inference-price-trends, ditambah empat laju bersumber (Epoch 2025,
     Epoch 2026, Gundlach dkk., Du; teks laju dikutip).
  5. `aider` — 69 run papan **Aider LLM Leaderboards, Polyglot** (225 latihan Exercism), dari
     `aider/website/_data/polyglot_leaderboard.yml` di https://github.com/Aider-AI/aider (diunduh riset 24 Des 2026; papan
     berhenti diperbarui 3 Okt 2025). Kolom: `lulus` (= `pass_rate_2`), `usd` (= `total_cost / test_cases`, 223–225 per
     run; `null` bila biaya tidak tercatat), `n` (`test_cases`), `detik` (`seconds_per_case`), `format` (`edit_format`).
  6. `tokenizer` — jumlah token 11 tokenizer × 4 teks milik kursus (diukur riset dengan tiktoken 0.14.0 dan
     tokenizers 0.23.3).
  7. `gpu` — harga sewa GPU on-demand 24 Des 2026 (Modal, Lambda, RunPod; dari riset R39) dan pembanding B200
     28 Mar 2026 (cs336.stanford.edu, riset R16).
  8. `permukaan` — peta effort → token thinking (**asumsi ilustratif R45, bukan angka vendor**) dan grid biaya 5 model ×
     6 effort × 12 konteks (vektor uji Lab Permukaan Biaya).
  9. `pemilih` — aturan R1–R11 (saran, alasan, pertanyaan) dari sidecar, **ditambah syarat mesin** (`syarat`,
     `syarat_teks`) yang disalin builder dari tabel aturan R45 §7.5, serta 6 vektor uji.
  10. `vektor_uji` — salinan apa adanya `vektor_uji` sidecar (biaya permintaan, biaya harapan, tokenizer, routing, impas,
      biaya per 1 juta token host, pangkas konteks), dipakai `VAI.m45.selftest()` dan `test_cost.py`.
- **Lisensi:**
  - Harga, tanggal rilis, dan aturan tagihan adalah fakta dari halaman publik vendor, dicantumkan dengan URL dan tanggal.
  - Data Aider berasal dari repositori berlisensi **Apache-2.0**; aset menyalin subset field apa adanya (hanya pembagian
    dengan `test_cases` dan pembulatan) dengan atribusi di atas. Tidak ada klaim dukungan dari pemilik repositori.
  - Deret Epoch AI 2025 dipakai dengan atribusi atas dasar pernyataan CC BY 4.0 pada data Epoch (catatan ketidakpastian
    R45 §15.1 butir 8: repositori "The plunging price of thought" tanpa berkas LICENSE, jadi data 2026 **tidak** dibundel;
    hanya laju yang dikutip).
  - **Tidak dibundel:** angka Artificial Analysis dan ARC Prize (syarat pemakaiannya melarang reproduksi), DeepSWE dan
    CursorBench (tanpa pernyataan lisensi). Halaman modul hanya mengutip angka-angka itu di prosa dengan tanggal.
- **Koreksi builder terhadap semantik sidecar:** sidecar menulis tulis cache Gemini 4 = 0 ("tulis $0 sampai 11 Jan 2027")
  dan tulis cache DeepSeek/xAI = null. Halaman harga Google menulis "Starting January 12, 2027, cache writes on all Gemini 4
  models cost 1.25x your service tier's base input rate"; sebelum tanggal itu tidak ada *premi* tulis, tetapi token yang
  ditulis tetap token input. Kalkulator kursus (`labs.js`, `project/llm_mini/cost.py`) karena itu menagih token tulis pada
  vendor tanpa tarif tulis terpisah (nilai null atau 0) dengan tarif input biasa, bukan gratis. Angka di aset tidak diubah.
- **Perintah pembuat** (dari root proyek):

  ```bash
  .work\venv\Scripts\python.exe -I modules\m45-ekonomi-model\code\buat_aset.py
  .work\venv\Scripts\python.exe -I modules\m45-ekonomi-model\code\validasi_harga.py      # 15 baris, 0 masalah
  ```

  Python 3.12.10, pustaka standar saja. Keluaran 40.810 byte; SHA-256 JSON berawalan `c88da425649a71b2`.
- **Masa berlaku:** harga dan lineup berubah dalam hitungan minggu (lima harga OpenAI berubah Juli–Desember 2026). Setiap
  angka di halaman menyebut tanggal baca 24 Des 2026; perbarui dengan mengganti sidecar, menjalankan ulang skrip pembuat,
  lalu `validasi_harga.py` dan `test_cost.py`.
