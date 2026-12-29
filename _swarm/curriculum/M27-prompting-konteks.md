# M27 — Prompting & Context Engineering

```json
{
  "code": "M27",
  "slug": "prompting-konteks",
  "title": "Prompting & Context Engineering",
  "short": "Context engineering",
  "part": "p6",
  "level": "Menengah",
  "minutes": 150,
  "prereq": ["M22", "M26"],
  "wave": 5,
  "scope": "Mengisi context window dengan benar: struktur prompt, few-shot, desain system prompt, konteks sebagai anggaran, kegagalan pada konteks panjang, prompt caching, compaction dan context editing, memori di luar konteks, dan optimasi prompt otomatis.",
  "anchors": ["s-prompt-dasar", "s-few-shot", "s-desain-system-prompt", "s-anggaran-konteks", "s-kegagalan-konteks", "s-caching", "s-compaction", "s-memori-luar", "s-optimasi-prompt"],
  "labs": [
    { "id": "lab-anggaran-konteks", "title": "Anggaran Context Window", "kind": ["2D", "kalkulator"] },
    { "id": "lab-posisi-konteks-3d", "title": "Hilang di Tengah", "kind": ["3D", "aset nyata"] },
    { "id": "lab-prompt-caching", "title": "Kalkulator Prompt Caching", "kind": ["2D", "kalkulator"] },
    { "id": "lab-compaction", "title": "Simulator Compaction", "kind": ["2D", "simulasi"] },
    { "id": "lab-sensitivitas-prompt", "title": "Sensitivitas terhadap Format", "kind": ["2D", "aset nyata"] }
  ],
  "terms": ["Prompt", "Few-shot prompting", "Prompt chaining", "Context engineering", "Anggaran konteks", "Prompt caching", "Compaction", "Context editing", "Context rot", "Lost in the middle", "Memori di luar konteks", "Optimasi prompt"],
  "fns": ["anthropic.cache_control", "anthropic.context_management", "anthropic.compaction", "anthropic.memory_tool", "openai.prompt_cache_options", "openai.compaction", "gemini.implicit_caching", "deepseek-xai.prompt_cache", "anthropic.task_budget", "llm_mini.context_budget.budget", "llm_mini.context_budget.truncate_history", "llm_mini.context_budget.compact", "transformers.DynamicCache.batch_repeat_interleave", "torch.cat", "torch.ones", "torch.Tensor.argmax"],
  "assets": ["posisi-konteks-data", "sensitivitas-prompt"],
  "project": ["project/llm_mini/context_budget.py"],
  "videos": []
}
```

**Pertanyaan pemandu.** Context window itu terbatas dan mahal. Apa yang pantas dimasukkan ke dalamnya, di mana letaknya, dan kapan harus dibuang?

## Tujuan belajar
1. Menyusun prompt yang jelas: peran, tugas, konteks, format keluaran, contoh.
2. Memakai few-shot dengan sadar akan sensitivitas terhadap urutan dan format contoh.
3. Merancang system prompt yang bisa diuji dan dipelihara.
4. Memperlakukan konteks sebagai anggaran: menghitung porsi system prompt, definisi tool, riwayat, dokumen, thinking, dan keluaran.
5. Menjelaskan kegagalan konteks panjang: informasi di tengah terabaikan, kualitas menurun saat konteks membesar, gangguan dari isi tidak relevan.
6. Menghitung manfaat prompt caching dan menyusun prompt agar awalannya stabil.
7. Menjelaskan compaction, context editing, dan catatan di luar konteks, serta apa yang hilang pada tiap strategi.
8. Menjelaskan optimasi prompt otomatis pada tingkat gagasan dan kapan layak dipakai.

## Outline
1. `s-prompt-dasar` Anatomi prompt; instruksi positif dan spesifik; memisahkan data dari instruksi.
2. `s-few-shot` Zero-shot, few-shot, dan sensitivitasnya; kapan contoh membantu dan kapan mengunci model.
3. `s-desain-system-prompt` System prompt sebagai spesifikasi perilaku; versi dan pengujian.
4. `s-anggaran-konteks` Apa saja yang memakan konteks; tarif konteks panjang; ruang untuk keluaran.
5. `s-kegagalan-konteks` Hilang di tengah, penurunan pada konteks panjang, distraksi; apa kata bukti terbaru.
6. `s-caching` Prompt caching: cara kerja, syarat awalan identik, harga input ter-cache, masa berlaku. Angka per 24 Des 2026 (R27): baca cache 2,5% (Claude Fable/Mythos 5.1–5.2) sampai 25% (Grok 4.7) harga input, DeepSeek ±2%; tarif tulis 1,25× (Anthropic, OpenAI GPT-5.6+, Gemini 4 mulai 12 Jan 2027); Gemini 4 hanya caching implisit. Beta prompt caching Anthropic dimulai 14 Agustus 2024 (halaman artikelnya menampilkan 2025), dan tabel latensinya berasal dari model 2024.
7. `s-compaction` Memotong, meringkas, menyunting konteks; trade-off. Fitur vendor yang wajib disebut, termasuk OpenAI: compaction server-side (2026-02-10), `/responses/compact` (2025-12-11), dan compaction terkelola di Agents API. Kartu anggaran tugas (task budget) Anthropic: total minimal 20.000 token, tidak tersedia di Claude Code, Cowork, dan Managed Agents (yang memakai anggaran sesi), dan mengubah `remaining` di setiap permintaan merusak awalan cache (R33).
8. `s-memori-luar` Catatan dan berkas di luar konteks; kapan retrieval lebih tepat (jembatan ke M29 dan M33).
9. `s-optimasi-prompt` Optimasi prompt otomatis dan evaluasi prompt (jembatan ke M40).

## Penurunan & hitungan wajib
- Anggaran konteks satu percakapan agentic: jumlah token tiap komponen dan sisa untuk keluaran.
- Biaya n giliran dengan dan tanpa cache untuk awalan P token dan harga input ter-cache c kali harga normal.
- Pertumbuhan token riwayat: tanpa compaction \(O(n^2)\) token masukan kumulatif; dengan ringkasan berkala.

## Lab interaktif wajib
- **`lab-anggaran-konteks` Anggaran Context Window** (2D, kalkulator). Slider untuk system prompt, jumlah dan ukuran definisi tool, riwayat, dokumen, thinking, keluaran; batang bertumpuk terhadap batas model (preset bersumber); peringatan tarif konteks panjang. *Yang harus disadari:* definisi tool dan riwayat sering menghabiskan konteks sebelum dokumen dimasukkan.
- **`lab-posisi-konteks-3d` Hilang di Tengah** (3D, aset nyata). Permukaan akurasi terhadap posisi informasi relevan dan panjang konteks, dari data penelitian yang dikutip (dengan model dan tahun). Permukaan dibuat dari data Liu dkk. (2023); data 2026 yang tersedia (Zhang dkk., arXiv 2605.23170) hanya memuat posisi akhir vs tengah pada 8K/32K/64K, jadi tampil sebagai pita, bukan permukaan (R27). *Yang harus disadari:* letak informasi memengaruhi peluang dipakai; awal dan akhir lebih aman daripada tengah, dan pola ini berubah antar generasi model.
- **`lab-prompt-caching` Kalkulator Prompt Caching** (2D, kalkulator). Panjang awalan stabil, jumlah permintaan, masa berlaku cache, harga (snapshot bertanggal) → biaya dan latensi dengan dan tanpa cache; contoh awalan yang rusak karena satu karakter berubah.
- **`lab-compaction` Simulator Compaction** (2D, simulasi). Percakapan panjang dengan fakta yang ditandai; pilih strategi (potong, ringkas, simpan k terakhir + catatan); lihat fakta mana yang selamat dan pemakaian token per giliran. *Yang harus disadari:* setiap compaction membuang sesuatu; yang penting adalah memilih apa yang dibuang.
- **`lab-sensitivitas-prompt` Sensitivitas terhadap Format** (2D, aset nyata). Tugas yang sama dengan variasi urutan contoh dan format pada model lokal kecil; sebaran akurasi (hasil inferensi CPU, praterhitung). Pengukuran R27 pada model 0,5B hanya memberi sebaran 12,5 poin (42–48 dari 48), jadi halaman menyandingkannya dengan angka literatur (Sclar dkk.: sampai 76 poin; Lu dkk.: dari mendekati SOTA ke tebakan acak) dan menyatakan bahwa besarnya sensitivitas bergantung pada model dan tugas. *Yang harus disadari:* perubahan kecil pada format bisa menggeser hasil; karena itu prompt harus dievaluasi, bukan dikira-kira.

## Gambar & diagram wajib
- G1 Anatomi prompt dan urutan komponennya.
- G2 Isi context window sebuah agent.
- G3 Kurva posisi terhadap akurasi.
- G4 Prompt caching: awalan stabil dan titik putus cache.
- G5 Tiga strategi compaction.
- G6 Konteks, memori berkas, dan retrieval: kapan memakai yang mana.

## Kode & fungsi wajib
- Kartu `kind: 'api'` untuk fitur caching dan pengelolaan konteks pada API vendor, dengan nama parameter dari dokumentasi resmi pada tanggal riset.
- Proyek benang merah (pemilik): `project/llm_mini/context_budget.py` (penghitung anggaran token per komponen, pemotong riwayat, dan compaction sederhana; dijalankan dengan tokenizer proyek).
- Kode pendamping: `code/caching_biaya.py`, `code/sensitivitas_cpu.py` (inferensi CPU → sidecar).

## Aset nyata & tool eksternal
- `posisi-konteks-data`: titik data dari paper yang dikutip. `sensitivitas-prompt`: hasil pengukuran sendiri.

## Deliverable riset
1. Data posisi terhadap akurasi dari paper asli dan studi lanjutan terbaru, dengan model dan kondisi; catat bila model 2026 memperlihatkan pola berbeda.
2. Cara kerja, syarat, masa berlaku, dan harga prompt caching per vendor pada tanggal riset (dokumentasi resmi).
3. Fitur pengelolaan konteks di API dan harness (compaction, context editing, anggaran tugas) pada tanggal riset; pramuka S1 §7.1 sebagai petunjuk.
4. Panduan prompting resmi vendor: prinsip yang konsisten di antara mereka, dengan kutipan.
5. Bukti tentang penurunan kualitas pada konteks panjang dan distraksi.
6. Metode optimasi prompt otomatis yang aktif dan statusnya (pramuka S3 §6).
7. Pengukuran `lab-sensitivitas-prompt`: model, tugas, variasi, jumlah percobaan, interval kepercayaan.
8. Preset batas konteks dan tarif untuk kalkulator (snapshot bertanggal).

## Paper & sumber kunci
- Liu dkk. (2023), *Lost in the Middle*.
- Brown dkk. (2020) untuk few-shot; Lu dkk. (2022) tentang sensitivitas urutan contoh.
- Panduan prompting dan context engineering resmi vendor (dibuka saat riset).
- Khattab dkk. (2023), DSPy.
- Dokumentasi prompt caching vendor.

## Miskonsepsi wajib dibahas
- "Prompt engineering adalah mencari kata ajaib."
- "Konteks sejuta token berarti tinggal masukkan semuanya."
- "Makin banyak contoh makin baik."
- "Model mengingat percakapan kemarin."
- "Cache bekerja selama isi prompt mirip." Awalan harus identik.

## Batas cakupan
- Template chat: M22. Reasoning: M25. RAG: M29. Tool dan skema: M31. Harness agent tugas panjang: M33. Prompt injection dan keamanan: M43. Harga rinci: M45.
