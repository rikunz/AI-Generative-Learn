# template-chat

Render template chat resmi untuk lab M22 (`lab-perender-template`, `lab-loss-mask`, `lab-aliran-percakapan-3d`, hero),
tokenizer SmolLM2 dalam format `TXT.tok`, contoh label mask, dan rekaman tiga giliran. Tidak ada bobot model di aset ini.

- **Pemilik:** M22 Instruction tuning & chat (`_swarm/OWNERSHIP.md`). Dibuat builder M22 pada 25 Des 2026.
- **Perintah pembuat** (dari root proyek, offline dengan cache `.work/cache/hf`):

  ```bash
  .work/venv/Scripts/python.exe modules/m22-instruction-tuning/code/buat_aset_template_chat.py
  ```

  Python 3.12, transformers 5.27.1, trl 1.20.0, tokenizers 0.23.3. Waktu ±19 detik (tanpa antrean). Ukuran keluaran ±447 kB.

## Sumber (repositori resmi Hugging Face, revisi sha yang dipakai riset R22, 24 Des 2026)

| Kunci | Repo | Revisi | Lisensi (metadata HF) | Yang diambil |
|---|---|---|---|---|
| smollm2 | `HuggingFaceTB/SmolLM2-135M-Instruct` | 12fd25f77366 | apache-2.0 | template, tokenizer (vocab + special token) |
| qwen3 | `Qwen/Qwen3-0.6B` | c1899de289a0 | apache-2.0 | template, tokenizer |
| gptoss | `openai/gpt-oss-20b` | 6cee5e81ee83 | apache-2.0 | template (`chat_template.jinja`), tokenizer |
| gemma4 | `google/gemma-4-E2B-it` | 4adf15748de9 | apache-2.0 | template (`chat_template.jinja`), tokenizer |
| phi4mini | `microsoft/Phi-4-mini-instruct` | cfbefacb9925 | mit | template, tokenizer |
| olmo2 | `allenai/OLMo-2-1124-7B-Instruct` | 470b1fba1ae0 | apache-2.0 | template, tokenizer |
| dsv4 | `deepseek-ai/DeepSeek-V4-Flash` | 60d8d70770c6 | mit | vektor uji resmi `encoding/tests/test_input_2.json` + `test_output_2.txt` (dari sidecar riset), tokenizer |

Teks template (Jinja) disalin apa adanya ke field `templates.<kunci>.jinja` untuk ditampilkan di lab. Template dan tokenizer
berlisensi Apache-2.0 atau MIT; atribusi: hak cipta pemilik masing-masing repositori. Untuk repo Apache-2.0, teks lisensi di
https://www.apache.org/licenses/LICENSE-2.0; untuk MIT, teks di berkas `LICENSE` repo masing-masing.

## Isi dan perubahan

1. **`renders`**: untuk 7 percakapan contoh (`C3`, `C3P` = C3 tanpa jawaban, `CMULTI`, `CTHINK`, `CTOOL`, `CMIDSYS`, `CPREFILL`;
   definisi persis dari skrip riset `render_vectors.py`) dan setiap kombinasi `add_generation_prompt` × `continue_final_message`
   (keduanya aktif tidak dibuat, sama dengan transformers yang menolaknya) × `enable_thinking` (hanya Qwen3: bawaan/False; Gemma 4:
   bawaan/True): string hasil `apply_chat_template(..., tokenize=False)`, `input_ids` dari `tokenizer(s, add_special_tokens=False)`,
   dan offset awal karakter tiap token. Error template (mis. `TemplateError`) disimpan sebagai teks error.
   **Perubahan:** template gpt-oss memanggil `strftime_now`; tanggal dibekukan ke 2026-12-24 (tanggal riset) dengan mengganti
   `transformers.utils.chat_template_utils.datetime`, supaya string identik dengan sidecar riset.
2. **Uji paritas di skrip pembuat:** 42 string (7 jenis × 6 template) identik byte demi byte dengan sidecar riset
   `research/data/R22-instruction-tuning.json` → `template_render`, dan `input_ids` C3 identik untuk 6 template.
3. **`tokSmolLM2`**: vocabulary 49.152 token SmolLM2 dalam format `TXT.tok` (panjang byte per token + byte token urut ID, gzip,
   base64). Merge BPE SmolLM2 menghasilkan ID yang naik monoton, sehingga BPE berperingkat (peringkat = ID) setara. Pra-tokenisasi
   memakai regex GPT-2 tanpa pemisah digit, **mengikuti `GPT2Tokenizer` transformers 5.27.1** (yang tidak memakai pre-tokenizer
   `Digits` dari `tokenizer.json`; lihat catatan di bawah). Uji di skrip: 3.484 teks (semua string sidecar + 2.000 string acak berisi
   digit, emoji, aksara CJK), 0 beda dengan `tokenizer(teks, add_special_tokens=False)`.
4. **`maskContoh`**: C3 dan lima percakapan Indonesia buatan riset (`portions.py`), dengan mask asisten dari template training trl
   1.20.0 (`get_training_chat_template(..., require_prefix_preservation=False)` + `return_assistant_tokens_mask=True`).
   Hasil: C3 8/37 target; lima percakapan 99/358 = 27,65% (sama dengan riset).
5. **`aliran`**: percakapan tiga giliran buatan builder (system "Jawab singkat."; 12 + 30, dikali 2, dikurangi 4) dirender dengan
   template SmolLM2 dan Qwen3 (Qwen3 dengan `reasoning_content`). Per giliran: token prompt yang dikirim, awalan identik terpanjang
   dengan render penuh giliran sebelumnya (bisa diambil dari cache), token baru, token jawaban, dan peran tiap token.
   Percakapan riset untuk angka §7.2 (24/56/84 dan 22/50/75) tidak tercatat, jadi angkanya diganti hasil percakapan ini.

## Catatan

- `GPT2Tokenizer` di transformers 5.27.1 memuat SmolLM2 dengan pre-tokenizer `ByteLevel` saja, sedangkan `tokenizer.json` resmi
  memuat `Sequence[Digits(individual_digits=True), ByteLevel]`. Akibatnya beberapa teks (spasi atau baris baru tepat sebelum digit)
  di-token berbeda dari `tokenizers.Tokenizer.from_file(...)`, mis. `"week:\n\n1"` → `[13749, 42, 198, 198, 33]` vs
  `[13749, 42, 1116, 33]`. Aset ini mengikuti transformers 5.27.1 karena semua angka riset dan inferensi lab memakainya.
- Render template bergantung pada revisi repo. Template berubah sesudah rilis (trl 1.20.0 menyimpan 10 revisi template Gemma 4);
  angka di aset berlaku untuk revisi sha di atas.
