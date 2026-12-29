# reasoning-data

Data bersumber dan bertanggal untuk modul M25 Reasoning Models & Test-time Compute: `lab-error-vs-effort` dan
`lab-ekonomi-thinking` (juga pilihan harga di `lab-self-consistency`). Disimpan di `VAI.assets['reasoning-data']`.
Tidak ada bobot model, teks berhak cipta, atau gambar di aset ini.

- **Pemilik:** M25 (`_swarm/OWNERSHIP.md`, baris `reasoning-data`). Dibuat builder M25 pada 25 Des 2026.
- **Isi dan sumber:**
  1. `aider` — 20 run papan **Aider LLM Leaderboards, Polyglot** (225 latihan Exercism dalam C++, Go, Java, JavaScript,
     Python, Rust): model yang sama pada level reasoning berbeda (GPT-5 low/medium/high; o3 default/high + o3-pro high;
     o3-mini medium/high; Claude 3.7 Sonnet, Claude Sonnet 4, Claude Opus 4 tanpa thinking/32k thinking; Gemini 2.5 Flash
     tanpa thinking/24k thinking; Gemini 2.5 Pro default/32k thinking; DeepSeek-V3.2-Exp chat/reasoner). Sumber:
     `aider/website/_data/polyglot_leaderboard.yml` di https://github.com/Aider-AI/aider, diambil 25 Des 2026 lewat
     `https://raw.githubusercontent.com/Aider-AI/aider/main/aider/website/_data/polyglot_leaderboard.yml`. Run bertanggal
     2025-01-31 sampai 2025-10-03; papan berhenti diperbarui 2025-10-03. Kolom: `lulus` (= `pass_rate_2`), `lulus1`
     (= `pass_rate_1`), `lulus_n` (= `pass_num_2`), `usd` (= `total_cost / test_cases`), `detik` (= `seconds_per_case`),
     `tok_out` / `tok_in` (= `completion_tokens` / `prompt_tokens` dibagi `test_cases`; `null` bila run tidak mencatatnya),
     `perintah` (= `command`). Pasangan Grok 3 Mini Beta (low/high) sengaja tidak dimasukkan karena kedua run memakai
     penyedia berbeda (OpenRouter vs API xAI) dan versi aider berbeda, sehingga biayanya tidak sebanding.
  2. `systemcard` — GPT-6.3 Astra System Card §3.4 (OpenAI, 11 Des 2026), https://deploymentsafety.openai.com/gpt-6-3-astra/hallucinations,
     lewat sidecar riset `research/data/R25-reasoning.json` → `systemcard_error`: empat angka tingkat error (3,4% / 3,5% /
     4,3% pada setelan reasoning standar tertinggi; 2,1% dan 2,5% bila diberi waktu sampai 24 jam) beserta kondisinya
     (1.000 percakapan terpilih, grader otomatis). Kutipan angka dari dokumen publik dengan atribusi.
  3. `harga` — harga per 1 juta token dari halaman harga resmi OpenAI, Anthropic, Google, DeepSeek, dan xAI, dibaca
     24 Des 2026: sidecar `research/data/R45-ekonomi-model.json` → `harga_snapshot` (14 model, termasuk harga cache dan
     ambang tarif konteks panjang) ditambah tarif off-peak DeepSeek dari `research/data/R25-reasoning.json` →
     `harga_snapshot`. Preset token thinking per level effort (`preset_effort_ilustratif`: 2.000 / 6.000 / 15.000 /
     30.000 / 60.000) adalah angka **ilustratif** riset R25, bukan angka vendor.
- **Lisensi:**
  - Data Aider berasal dari repositori berlisensi **Apache-2.0** (LICENSE.txt dicek 25 Des 2026). Aset ini menyalin
    subset field apa adanya (hanya pembagian dengan `test_cases` dan pembulatan) dengan atribusi di atas; tidak ada klaim
    dukungan dari pemilik repositori.
  - Angka system card dan harga adalah fakta yang dikutip dari dokumen publik vendor dengan sumber dan tanggal.
  - **Angka ARC Prize tidak dibundel.** Riset R25 mengusulkan skor ARC Prize per level effort untuk lab ini, tetapi Legal
    Terms ARC Prize (https://arcprize.org/terms) hanya mengizinkan pemakaian pribadi/non-komersial tanpa reproduksi
    (FACTS.md §4, FOUNDATION-SPEC §5). Halaman modul hanya mengutip beberapa angka ARC di prosa dengan tautan ke
    https://arcprize.org/results/….
- **Perintah pembuat** (dari `modules/m25-reasoning/`):

  ```bash
  node ../../tools/fetch-text.mjs "https://raw.githubusercontent.com/Aider-AI/aider/main/aider/website/_data/polyglot_leaderboard.yml" --max 400000 > aider_raw.txt
  ..\..\.work\venv\Scripts\python.exe code\buat_aset.py --yaml aider_raw.txt   # membuat ulang code/data/aider_polyglot_effort.json
  ..\..\.work\venv\Scripts\python.exe code\buat_aset.py                        # tanpa jaringan, dari subset tersimpan
  ```

  Python 3.12.10, pustaka standar + PyYAML 6.0.5 (hanya untuk `--yaml`). Ukuran berkas 13.342 byte;
  SHA-256 isi JSON berawalan `561e54756bf296ba`.
- **Perubahan terhadap sumber:** tidak ada penyuntingan angka. Biaya, waktu, dan token dibagi `test_cases` per run; label
  level ditulis dalam bahasa Indonesia ("tanpa thinking", "32k thinking"); baris harga DeepSeek dipisah peak/off-peak.
- **Masa berlaku:** harga dan lineup model berubah dalam hitungan minggu; setiap angka di halaman menyebut tanggalnya
  (harga 24 Des 2026; run Aider 2025).
