# tabel-mesin-inferensi

Tabel bersumber tentang 18 mesin inferensi dan lapisan orkestrasi LLM per 24 Des 2026: versi, tanggal rilis,
lisensi, platform, ketersediaan di Windows, fitur kunci (continuous batching, prefix caching, speculative decoding,
structured output, format kuantisasi), status pemeliharaan, URL sumber, dan catatan. Dipakai modul M39
(tabel interaktif di `#s-mesin-inferensi`, dasar Gambar 39.4). Tidak ada bobot model, kode pihak ketiga, atau teks
berhak cipta di aset ini.

- **Pemilik:** M39 Inference Engine & Serving (`_swarm/OWNERSHIP.md`). Dikemas builder M39 pada 26 Des 2026.
- **Sumber data:** sidecar riset `research/data/R39-inference-serving.json` → `tabel_mesin_inferensi`. Riset R39 membaca
  PyPI JSON API (`https://pypi.org/pypi/<paket>/json`: versi, tanggal unggah, nama berkas wheel per platform), npm registry
  (`@huggingface/transformers`, `@mlc-ai/web-llm`, `@wllama/wllama`), GitHub (API rilis sebelum rate limit, feed Atom,
  halaman rilis llama.cpp b13683 dan v1.2.0), serta dokumentasi resmi (docs.vllm.ai, README SGLang, README TokenSpeed,
  README TGI, docs.ollama.com/faq, README ONNX Runtime GenAI dan OpenVINO GenAI) pada 24 Des 2026, dan diverifikasi
  independen pada hari yang sama (log verifikasi R39 §15). Setiap baris membawa URL sumbernya.
- **Lisensi aset:** isinya fakta dan metadata teknis (nama perangkat lunak, nomor versi, tanggal, nama lisensi, platform),
  bukan karya berhak cipta pihak lain. Lisensi tiap mesin tercantum di kolom `lisensi`; jangan membacanya sebagai nasihat hukum.
- **Perubahan terhadap sidecar:**
  1. kolom `sumber` dipecah dari string bertitik koma menjadi daftar URL;
  2. tiga kolom turunan untuk filter tabel:
     - `zona` — pemetaan eksplisit per mesin di `ZONA` (skrip pembuat): `pusat-data` (vLLM, SGLang, TensorRT-LLM,
       LMDeploy, TokenSpeed), `laptop` (llama.cpp, Ollama, MLX, ONNX Runtime GenAI, OpenVINO GenAI), `tepi` (ExecuTorch),
       `browser` (transformers.js, WebLLM, wllama), `orkestrasi` (NVIDIA Dynamo, llm-d, LMCache), `diarsipkan` (TGI);
     - `os` — dibaca dengan regex dari teks kolom `platform`: `linux` (linux, ubuntu, manylinux), `windows` (windows,
       win_amd64, win_arm64), `macos` (macos, apple silicon), `android`, `browser`. Daftar kosong berarti platform
       tidak disebut sebagai sistem operasi (mis. "klaster GPU");
     - `windows_status` — dibaca dari teks kolom `windows`: `diuji` (dijalankan di mesin kursus), `browser`,
       `tersedia` (biner atau wheel ada, tidak dijalankan), `tidak` (tidak ada build Windows), `tidak dicek`, `—`.
  Nilai lain disalin apa adanya, termasuk keterangan "tidak dicek" dan "pramuka S3, tidak dicek ulang".
- **Catatan ketidakpastian (dari R39 §15):** TokenSpeed tidak punya rilis PyPI, jadi versinya tidak tercatat dan angka
  kinerjanya klaim pengembang; halaman kuantisasi vLLM terbaru tidak memuat GGUF maupun TorchAO; dokumen vLLM "latest"
  dibangun dari cabang utama dan bisa sedikit lebih baru dari rilis 0.35.0; metadata repo `microsoft/onnxruntime-genai`
  dari GitHub API tampak janggal dan tidak dipakai (versi dari PyPI); fungsi wheel `win_amd64` untuk LMDeploy, MLX,
  ExecuTorch, ONNX Runtime GenAI, dan OpenVINO GenAI tidak diuji di mesin kursus. Hanya llama.cpp yang benar-benar
  dijalankan (biner `llama-b13683-bin-win-cpu-x64.zip`).
- **Perintah pembuat:**

  ```bash
  cd modules/m39-inference-serving
  ..\..\.work\venv\Scripts\python.exe code\buat_aset_tabel.py
  ```

  Python 3.12.10, pustaka standar saja. Ukuran keluaran ±13 KB.
