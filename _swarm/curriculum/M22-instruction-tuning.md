# M22 — Instruction Tuning & Format Chat

```json
{
  "code": "M22",
  "slug": "instruction-tuning",
  "title": "Instruction Tuning & Format Chat",
  "short": "Instruction tuning & chat",
  "part": "p5",
  "level": "Menengah",
  "minutes": 165,
  "prereq": ["M13", "M14"],
  "wave": 4,
  "scope": "Dari base model yang hanya melanjutkan teks menjadi asisten: supervised fine-tuning, template chat dan special token, loss hanya pada giliran asisten, system prompt, channel thinking, format pemanggilan tool, dan data instruksi. Kode training ditulis lengkap dan hanya di-smoke-test.",
  "anchors": ["s-base-vs-chat", "s-template-chat", "s-token-khusus", "s-sft", "s-loss-mask", "s-data-instruksi", "s-system-prompt", "s-channel-thinking", "s-format-tool"],
  "labs": [
    { "id": "lab-perender-template", "title": "Perender Template Chat", "kind": ["2D", "aset nyata"] },
    { "id": "lab-aliran-percakapan-3d", "title": "Percakapan sebagai Aliran Token", "kind": ["3D"] },
    { "id": "lab-loss-mask", "title": "Token Mana yang Dilatih", "kind": ["2D"] },
    { "id": "lab-base-vs-chat", "title": "Base Model vs Chat Model", "kind": ["2D", "aset nyata"] },
    { "id": "lab-template-salah", "title": "Akibat Template yang Salah", "kind": ["2D", "aset nyata"] }
  ],
  "terms": ["Instruction tuning", "Supervised fine-tuning", "Chat template", "ChatML", "System prompt", "Role", "Giliran", "Loss asisten saja", "Label mask", "Token akhir giliran", "Channel thinking", "Prefill", "Generation prompt"],
  "fns": ["transformers.PreTrainedTokenizerBase.apply_chat_template", "trl.SFTTrainer", "trl.SFTConfig", "trl.clone_chat_template", "transformers.PreTrainedModel.resize_token_embeddings", "trl.chat_template_utils.get_training_chat_template", "datasets.Dataset.from_list", "transformers.PreTrainedTokenizerBase.add_special_tokens", "transformers.PreTrainedTokenizerBase.decode", "torch.empty", "torch.Generator", "dataclasses.replace"],
  "assets": ["template-chat", "base-vs-chat", "tok-modern"],
  "project": ["project/llm_mini/chat_template.py", "project/llm_mini/sft.py", "project/tests/test_smoke_sft.py"],
  "videos": []
}
```

**Pertanyaan pemandu.** Base model hanya bisa melanjutkan teks. Apa yang mengubahnya menjadi asisten yang menjawab, menolak, dan memanggil tool?

## Tujuan belajar
1. Membedakan base model dari chat model dengan contoh keluaran nyata.
2. Menjelaskan template chat: percakapan terstruktur dirender menjadi satu string dengan special token, lalu ditokenisasi.
3. Membaca beberapa template nyata dan menyebut perbedaannya (penanda peran, akhir giliran, channel thinking, blok tool).
4. Menulis supervised fine-tuning: data → template → tokenisasi → label mask → training loop yang sama dengan pretraining.
5. Menjelaskan mengapa loss biasanya hanya dihitung pada token asisten dan bagaimana label mask dibuat.
6. Menjelaskan system prompt, pesan sistem di tengah percakapan, dan mengapa prefill menghilang dari API frontier.
7. Menjelaskan channel thinking dan format pemanggilan tool pada tingkat format token (isi kemampuannya di M25 dan M31).
8. Menjelaskan sumber data instruksi: tulisan manusia, sintetis, distilasi; dan risikonya.

## Outline
1. `s-base-vs-chat` Dua model, satu prompt: melanjutkan vs menjawab.
2. `s-template-chat` Dari daftar pesan ke string: Jinja, `apply_chat_template`, `add_generation_prompt`.
3. `s-token-khusus` Special token peran dan akhir giliran; mengapa harus token tunggal; menambah token baru dan mengubah ukuran embedding.
4. `s-sft` Supervised fine-tuning langkah demi langkah; kode lengkap beranotasi.
5. `s-loss-mask` Label −100 untuk bagian yang tidak dilatih; melatih hanya pada jawaban.
6. `s-data-instruksi` Dataset instruksi dan percakapan; sintetis dan distilasi; kualitas di atas jumlah, dengan nuansa: LIMA (1.000 contoh) dibanding Tulu 3 yang melaporkan skor terus naik dengan data SFT lebih banyak (arXiv 2411.15124); fakta baru dipelajari lebih lambat dan menaikkan halusinasi (Gekhman dkk. 2024).
7. `s-system-prompt` System prompt, hierarki instruksi, pesan sistem di tengah percakapan, prefill. Istilah glosarium "Prefill" milik modul ini mencakup **dua arti**: mengisi awal pesan asisten (ditolak API frontier) dan fase pemrosesan prompt saat inferensi (dipakai M13, M17, M18, M39).
8. `s-channel-thinking` Channel thinking dan cara template memisahkannya dari jawaban akhir.
9. `s-format-tool` Deklarasi tool dan blok pemanggilan tool di dalam template.

## Penurunan & hitungan wajib
- Satu percakapan tiga giliran: string hasil render, jumlah token, dan label mask-nya.
- Porsi token yang menyumbang loss pada dataset contoh, dengan dan tanpa "latih juga pada masukan".
- Dampak menambah k special token pada ukuran tabel embedding.

## Lab interaktif wajib
- **`lab-perender-template` Perender Template Chat** (2D, aset nyata). Sunting daftar pesan (peran dan isi); pilih salah satu dari beberapa template model nyata; lab menampilkan string hasil render dan token berwarna per peran. Tombol `add_generation_prompt`. *Yang harus disadari:* "percakapan" hanyalah satu sekuens token dengan penanda; model tetap memprediksi token berikutnya.
- **`lab-aliran-percakapan-3d` Percakapan sebagai Aliran Token** (3D). Tiap giliran menambah segmen pada pita token; jalur berbeda untuk system, user, thinking, tool, dan asisten. Terlihat apa yang dikirim ulang tiap giliran dan bagian awalan yang bisa dipakai ulang dari cache. *Yang harus disadari:* seluruh riwayat dikirim ulang setiap giliran; model tidak mengingat apa pun di luar itu.
- **`lab-loss-mask` Token Mana yang Dilatih** (2D). Contoh training dirender; token yang menyumbang loss disorot; tombol "latih pada semua" vs "hanya asisten". Readout porsi token berlabel.
- **`lab-base-vs-chat` Base Model vs Chat Model** (2D, aset nyata). Prompt yang sama ke sepasang model publik kecil (base dan versi instruct-nya); keluaran praterhitung dari inferensi CPU, ditampilkan berdampingan untuk ±20 prompt. *Yang harus disadari:* arsitektur identik dan semua bobot hanya bergeser sedikit (SmolLM2-135M vs -Instruct: perubahan global 8,6%, hanya 2,33% elemen yang persis sama; R22); yang berubah adalah kebiasaan yang ditanamkan fine-tuning.
- **`lab-template-salah` Akibat Template yang Salah** (2D, aset nyata). Model yang sama dengan template benar, template model lain, dan tanpa template: keluaran praterhitung berdampingan. *Yang harus disadari:* template yang salah diam-diam menurunkan kualitas tanpa pesan error.

## Gambar & diagram wajib
- G1 Dari daftar pesan ke string ke token.
- G2 Anatomi satu giliran pada empat template.
- G3 Label mask pada contoh training.
- G4 Alur SFT dibanding pretraining: apa yang sama, apa yang beda.
- G5 Sumber data instruksi dan risikonya.
- G6 Channel thinking dan blok tool di dalam sekuens.

## Kode & fungsi wajib
- Kartu fungsi: `meta.fns`. Catat bahwa di `transformers` v5 `apply_chat_template` mengembalikan `BatchEncoding` (petunjuk pramuka S3 §1.2; cek dengan introspeksi).
- Proyek benang merah (pemilik): `project/llm_mini/chat_template.py` (perender template sederhana + special token), `project/llm_mini/sft.py` (SFT dengan label mask di atas `train.py`; label −100 bisa dipakai langsung karena `GPT.forward` memakai `ignore_index=-100`, FOUNDATION-SPEC §3.4; data dari format percakapan Bahasa Mini v1, FOUNDATION-SPEC §4), `project/tests/test_smoke_sft.py` (beberapa langkah pada data percakapan Bahasa Mini; loss asisten turun; < 60 detik).
- Kode pendamping: `code/render_template.py` (merender percakapan dengan template model nyata; dijalankan), `code/sft_trl.py` (SFT dengan `trl`; `[introspeksi]` + smoke bila layak), `code/base_vs_chat_cpu.py` (inferensi CPU → sidecar).

## Aset nyata & tool eksternal
- `template-chat`: template beberapa model terbuka (teks template dan lisensinya dicatat). `base-vs-chat`: keluaran praterhitung pasangan model kecil (kandidat pramuka S4 §3a).

## Deliverable riset
1. Template chat minimal lima model terbuka (teks Jinja dari berkas resmi), dengan penjelasan tiap penanda; termasuk satu yang punya channel thinking dan satu yang punya format tool.
2. Perilaku `apply_chat_template` dan parameter terkait di versi terpasang (introspeksi); jebakan umum.
3. Signature `SFTTrainer` dan `SFTConfig` versi terpasang (pramuka S3 §3.1: introspeksi saat riset, jangan menyalin tutorial lama); perubahan nama parameter.
4. Pasangan model untuk dua lab aset nyata: ID, lisensi, ukuran; daftar prompt buatan sendiri (Indonesia dan Inggris); hasil inferensi sebagai sidecar.
5. Dataset instruksi publik yang penting dan lisensinya; contoh data instruksi Bahasa Indonesia.
6. Status prefill dan pesan sistem di tengah percakapan pada API vendor per tanggal riset (S1 §9 sebagai petunjuk), dari dokumentasi resmi.
7. Konfigurasi smoke test SFT dan keluaran nyatanya.
8. Spesifikasi format percakapan Bahasa Mini (tanya–jawab dari tata bahasanya) untuk data mainan.

## Paper & sumber kunci
- Ouyang dkk. (2022), InstructGPT; Wei dkk. (2021), FLAN; Wang dkk. (2022), Self-Instruct.
- Taori dkk. (2023), Alpaca (sebagai tonggak data sintetis).
- Dokumentasi Hugging Face tentang chat template; dokumentasi `trl`.
- Kartu model yang mendokumentasikan format chat-nya.
- Raschka (2024), bab instruction fine-tuning.

## Miskonsepsi wajib dibahas
- "Chat model punya arsitektur khusus percakapan."
- "System prompt adalah saluran terpisah yang tidak bisa ditimpa." Ia token biasa di awal sekuens.
- "Semua model memakai format chat yang sama."
- "Fine-tuning menambah pengetahuan fakta dengan andal."

## Batas cakupan
- LoRA dan fine-tuning efisien: M23. Pelatihan preferensi dan RL: M24. Reasoning: M25. Prompting dan pengelolaan konteks: M27. Tool use dan MCP: M31.
