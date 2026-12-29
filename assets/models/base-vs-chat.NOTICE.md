# base-vs-chat

Keluaran praterhitung pasangan model kecil SmolLM2-135M (base) dan SmolLM2-135M-Instruct untuk lab M22 (`lab-base-vs-chat`,
`lab-template-salah`), ditambah selisih bobot per tensor dan perbandingan `config.json`. Tidak ada bobot model di aset ini.

- **Pemilik:** M22 Instruction tuning & chat (`_swarm/OWNERSHIP.md`). Dikemas builder M22 pada 25 Des 2026.
- **Model sumber:** `HuggingFaceTB/SmolLM2-135M` (revisi 93efa2f097d5) dan `HuggingFaceTB/SmolLM2-135M-Instruct` (revisi 12fd25f77366),
  keduanya berlisensi Apache-2.0 (metadata Hugging Face dan kartu model). 134.515.008 parameter, 272 tensor, `model.safetensors`
  269.060.552 byte. Atribusi: Hugging Face (HuggingFaceTB). Teks lisensi: https://www.apache.org/licenses/LICENSE-2.0.
- **Keluaran inferensi:** dari sidecar riset `research/data/R22-instruction-tuning.json` (`base_vs_chat`, `template_salah`),
  dihasilkan riset M22 pada 24 Des 2026 dengan inferensi CPU greedy (`do_sample=False`, `max_new_tokens=64`, fp32, transformers 5.27.1).
  20 prompt buatan riset (10 Inggris, 10 Indonesia). Konfigurasi: base dengan teks mentah; Instruct dengan template resmi +
  `add_generation_prompt=True`; base dengan string ChatML yang sama; dan empat varian template pada Instruct (benar, tanpa generation
  prompt, penanda Gemma 4, teks mentah) untuk 10 prompt.
- **Verifikasi builder (25 Des 2026):** `code/base_vs_chat_cpu.py` dijalankan ulang pada 10 sampel (Instruct #0, #8, #10; base #0, #8,
  #13; penanda Gemma 4 #0, #1; teks mentah #0, #2). Hasil: 10/10 keluaran dan jumlah token identik dengan sidecar.
- **Selisih bobot:** sidecar `weight_diff` (‖ΔW‖_F/‖W‖_F dan kosinus per tensor). Dihitung ulang builder dengan
  `base_vs_chat_cpu.py bobot`: global 0,08575, elemen identik 2,327%, tensor terbesar `layers.0.self_attn.v_proj` 0,3278, kosinus
  minimum 0,9477 (sama dengan riset).
- **Config:** 16 field dari `config.json` kedua revisi (cache HF). Semua field arsitektur identik; yang berbeda hanya
  `bos_token_id` (0 → 1), `eos_token_id` (0 → 2), dan `pad_token_id` (null → 2).
- **Perintah pembuat** (dari root proyek):

  ```bash
  .work/venv/Scripts/python.exe modules/m22-instruction-tuning/code/base_vs_chat_cpu.py bobot
  .work/venv/Scripts/python.exe modules/m22-instruction-tuning/code/base_vs_chat_cpu.py inst_chat --idx 0 8 10 --cek
  .work/venv/Scripts/python.exe modules/m22-instruction-tuning/code/buat_aset_base_vs_chat.py
  ```

  Ukuran keluaran ±57 kB.
- **Batas tafsir:** satu pasangan model 135M, greedy 64 token. Kegagalan pada prompt Indonesia adalah sifat model sekecil ini,
  bukan sifat semua chat model.
