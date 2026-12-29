# M23 — Fine-tuning Efisien: LoRA, QLoRA & Model Merging

```json
{
  "code": "M23",
  "slug": "peft-lora",
  "title": "Fine-tuning Efisien: LoRA, QLoRA & Model Merging",
  "short": "LoRA & fine-tuning efisien",
  "part": "p5",
  "level": "Menengah–lanjut",
  "minutes": 165,
  "prereq": ["M22"],
  "wave": 4,
  "scope": "Menyesuaikan model tanpa melatih semua bobot: LoRA diturunkan dari aproksimasi low-rank, pilihan rank, alpha, dan modul target, QLoRA, varian seperti DoRA, penggabungan adapter dan model, lupa katastrofik, dan kenyataan 2026 bahwa fine-tuning hanya tersedia untuk model terbuka.",
  "anchors": ["s-kenapa-peft", "s-lora", "s-hiperparameter", "s-qlora", "s-varian", "s-merging", "s-lupa", "s-praktik-2026"],
  "labs": [
    { "id": "lab-lora-rank", "title": "Seberapa Low-rank Update Fine-tuning?", "kind": ["2D", "aset nyata"] },
    { "id": "lab-delta-w-3d", "title": "ΔW = B·A di Ruang 3D", "kind": ["3D"] },
    { "id": "lab-memori-peft", "title": "Full vs LoRA vs QLoRA", "kind": ["2D", "kalkulator"] },
    { "id": "lab-merging", "title": "Menggabungkan Dua Adapter", "kind": ["2D"] },
    { "id": "lab-lora-live", "title": "LoRA Belajar, Base Tetap", "kind": ["2D", "training live"] }
  ],
  "terms": ["PEFT", "LoRA", "Rank adaptasi", "Alpha LoRA", "Modul target", "QLoRA", "DoRA", "Adapter", "Task vector", "Model merging", "Catastrophic forgetting", "Parameter terlatih"],
  "fns": ["peft.LoraConfig", "peft.get_peft_model", "peft.PeftModel.from_pretrained", "peft.PeftModel.merge_and_unload", "transformers.BitsAndBytesConfig", "peft.prepare_model_for_kbit_training", "torch.nn.init.kaiming_uniform_", "torch.nn.Parameter", "peft.PeftModel.print_trainable_parameters", "peft.PeftModel.save_pretrained"],
  "assets": ["delta-finetune", "stories260k"],
  "project": ["project/llm_mini/lora.py", "project/tests/test_smoke_lora.py"],
  "videos": ["v-lora"]
}
```

**Pertanyaan pemandu.** Bagaimana mengubah perilaku model miliaran parameter dengan melatih kurang dari satu persennya?

## Tujuan belajar
1. Menjelaskan mengapa fine-tuning penuh mahal (memori gradien dan optimizer, satu salinan model per tugas).
2. Menurunkan LoRA: \(W' = W + \tfrac{\alpha}{r} BA\) dengan \(B\) nol di awal; menghitung parameter terlatih dan menjelaskan mengapa keluaran awal tidak berubah.
3. Memilih rank, alpha, dropout, dan modul target, dan menjelaskan akibat tiap pilihan.
4. Menjelaskan QLoRA: base terkuantisasi 4-bit yang dibekukan + adapter presisi penuh.
5. Menjelaskan satu-dua varian (DoRA, rsLoRA) pada tingkat gagasan.
6. Menggabungkan adapter ke bobot, menggabungkan beberapa adapter, dan menjelaskan konflik saat merging.
7. Menjelaskan lupa katastrofik dan cara mengukurnya.
8. Menyatakan kenyataan 2026 dengan tepat (R23, 24 Des 2026): OpenAI menutup fine-tuning API (15 Des 2026); Google masih menyediakan supervised tuning untuk Gemini 2.5 dan 3.x Flash/Flash-Lite, tetapi tidak untuk Gemini 4; Anthropic hanya Claude 3 Haiku lewat Bedrock; untuk model terbuka ada API LoRA terkelola (mis. Tinker). Jadi keterampilan ini terutama berlaku untuk model terbuka.

## Outline
1. `s-kenapa-peft` Biaya fine-tuning penuh; keluarga PEFT (adapter, prefix, LoRA).
2. `s-lora` LoRA: hipotesis low-rank, rumus, inisialisasi, penggabungan saat inferensi.
3. `s-hiperparameter` Rank, alpha, modul target (proyeksi attention, FFN), learning rate; tanda overfit.
4. `s-qlora` QLoRA: kuantisasi 4-bit base, komputasi di presisi lebih tinggi, hemat memori.
5. `s-varian` DoRA, rsLoRA, dan cara membaca daftar panjang metode PEFT tanpa tersesat.
6. `s-merging` `merge_and_unload`; task vector; penggabungan linear dan penanganan konflik tanda.
7. `s-lupa` Lupa katastrofik; evaluasi sebelum dan sesudah; campuran data.
8. `s-praktik-2026` Jalur praktis model terbuka (library dan toolkit); status fine-tuning di API vendor; kapan fine-tuning bukan jawaban (jembatan ke M27 dan M29).

## Penurunan & hitungan wajib
- Parameter LoRA per matriks \(d_{out} \times d_{in}\): \(r(d_{in} + d_{out})\); contoh untuk proyeksi attention model 8B pada r = 8, 16, 64.
- Bukti keluaran awal sama dengan base karena \(B = 0\).
- Skala efektif update \(\alpha / r\) dan akibat mengubah r tanpa mengubah alpha.
- Memori fine-tuning penuh vs LoRA vs QLoRA untuk satu model contoh.

## Lab interaktif wajib
- **`lab-lora-rank` Seberapa Low-rank Update Fine-tuning?** (2D, aset nyata). Selisih bobot antara sepasang model publik (base dan versi fine-tune-nya) untuk beberapa matriks: spektrum singular value, energi kumulatif, dan error aproksimasi rank-r. Tanpa training: hanya mengurangkan dua checkpoint publik. *Yang harus disadari:* seberapa benar hipotesis low-rank pada update nyata, termasuk bila jawabannya "hanya sebagian".
- **`lab-delta-w-3d` ΔW = B·A di Ruang 3D** (3D). Masukan diproyeksikan A ke subruang berdimensi r lalu dikembalikan B; untuk r = 1 dan 2 digambar sebagai garis dan bidang di ruang 3D. Slider alpha. *Yang harus disadari:* LoRA hanya bisa mengubah keluaran di dalam subruang kecil yang dipilihnya.
- **`lab-memori-peft` Full vs LoRA vs QLoRA** (2D, kalkulator). Preset model; pilih metode, rank, modul target, presisi; batang memori dan jumlah parameter terlatih.
- **`lab-merging` Menggabungkan Dua Adapter** (2D). Dua update mainan untuk dua tugas; gabung linear; lihat interferensi saat arah update bertentangan; coba aturan pemilihan tanda.
- **`lab-lora-live` LoRA Belajar, Base Tetap** (2D, training live). Model mainan beku + adapter LoRA dilatih di browser pada distribusi baru; grafik kinerja tugas baru vs tugas lama untuk beberapa rank, ditambah sakelar "campur data lama". *Yang harus disadari:* rank kecil cukup untuk pergeseran sederhana; pada smoke test R23 (5 seed) rank besar memang belajar dan lupa lebih cepat di langkah awal, tetapi setelah 300 langkah semua rank dan fine-tuning penuh lupa serupa, dan yang paling jelas mencegah lupa adalah mencampur data lama (akurasi tugas lama 0,984). Teks halaman tidak boleh mengklaim lebih dari itu.

## Gambar & diagram wajib
- G1 Fine-tuning penuh vs LoRA: apa yang dibekukan dan apa yang dilatih.
- G2 \(W + BA\) dengan shape.
- G3 Tempat adapter dipasang di dalam blok.
- G4 QLoRA: base 4-bit + adapter.
- G5 Merging dan konflik tanda.
- G6 Pohon keputusan: prompt, RAG, atau fine-tuning.
- Video kandidat `v-lora`: update low-rank dalam 60 detik.

## Kode & fungsi wajib
- Kartu fungsi: `meta.fns`. Untuk `LoraConfig` jelaskan parameter yang sering dipakai dan yang baru di peft 0.22.0 (introspeksi R23: antara lain `astra_config`, `velora_config`, `monteclora_config`, `kasa_config`, `arrow_config`, `qalora_group_size`, `runtime_config`, `megatron_config`, dan opsi init `mica`, `nora`, `astra`, `orthogonal`). Kartu `peft.PeftModel.merge_and_unload` menyebut bahwa metode ini tidak didefinisikan di kelas `PeftModel` (`hasattr` False), tetapi diteruskan ke `LoraModel.merge_and_unload`.
- Proyek benang merah (pemilik): `project/llm_mini/lora.py` (layer `LoRALinear`, pembungkus model, `merge`), `project/tests/test_smoke_lora.py` (keluaran awal = base; hanya parameter adapter yang punya gradien; beberapa langkah; merge = unmerge dalam toleransi).
- Kode pendamping: `code/lora_peft.py` (memasang LoRA pada model publik kecil dengan `peft`, menghitung parameter terlatih; `[introspeksi]` + smoke), `code/delta_bobot.py` (selisih dua checkpoint publik → SVD → sidecar; dijalankan), `code/qlora_config.py` (`[tidak dijalankan]` bila butuh GPU).

## Aset nyata & tool eksternal
- `delta-finetune`: spektrum singular value selisih bobot pasangan model publik kecil. `stories260k` untuk spektrum bobot dan SVD live di browser (bukan selisih: tidak ada pasangan fine-tune publik untuk model 260K).

## Deliverable riset
1. Rumus LoRA dan QLoRA dari paper asli; nilai hyperparameter yang dilaporkan paper dan praktik umum (dilabeli aturan praktis).
2. Signature `LoraConfig`, `get_peft_model`, `merge_and_unload`, `BitsAndBytesConfig` versi terpasang; perubahan sejak tutorial lama.
3. Pasangan checkpoint publik untuk `delta-finetune`: ID, lisensi, ukuran unduhan; matriks yang dianalisis; hasil SVD sebagai sidecar; catatan jujur tentang seberapa low-rank hasilnya.
4. Hitungan memori tiga metode untuk dua model contoh, dicek dengan sumber.
5. Metode merging yang umum dan toolkit-nya (status dan lisensi), dengan satu contoh angka.
6. Status fine-tuning di API vendor pada tanggal riset dari halaman resmi (pramuka S3 §3.4 sebagai petunjuk).
7. Status toolkit fine-tuning model terbuka (pramuka S3 §3.3).
8. Konfigurasi `lab-lora-live` dan smoke test.

## Paper & sumber kunci
- Hu dkk. (2021), LoRA; Dettmers dkk. (2023), QLoRA; Liu dkk. (2024), DoRA.
- Houlsby dkk. (2019), adapter; Aghajanyan dkk. (2020), dimensi intrinsik.
- Ilharco dkk. (2022), task arithmetic; Yadav dkk. (2023), TIES.
- Dokumentasi `peft`.
- Video kandidat (S4 §5b): *LoRA* (Umar Jamil).

## Miskonsepsi wajib dibahas
- "LoRA selalu setara fine-tuning penuh."
- "Rank lebih besar selalu lebih baik."
- "LoRA cocok untuk menanamkan pengetahuan fakta baru dalam jumlah besar."
- "Adapter bisa digabung berapa pun tanpa akibat."
- "Semua model bisa di-fine-tune lewat API."

## Batas cakupan
- SFT dan format data: M22. Kuantisasi rinci: M38. Geometri low-rank dasar: M02. RL dan preferensi: M24.
