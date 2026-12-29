# R22 — Instruction Tuning & Format Chat
> Riset swarm • Tanggal: 2026-12-24 • Modul: modules/m22-instruction-tuning/ • Status: final

## 0. Ringkasan untuk builder

1. **Jawaban pertanyaan pemandu dalam satu kalimat.** Yang mengubah base model menjadi asisten adalah *data dan label*, bukan arsitektur: percakapan dirender menjadi satu sekuens token bertanda peran, lalu model dilatih dengan objektif tebak-token-berikutnya yang sama seperti pretraining, hanya pada token giliran asisten. Menolak dan memanggil tool juga sekadar token yang ditiru dari contoh (preferensi dan RL menyusul di M24).
2. **Aha moment #1 (lab-base-vs-chat, data nyata):** `SmolLM2-135M` dan `SmolLM2-135M-Instruct` punya config identik dan 272 tensor yang sama (134.515.008 parameter). Perubahan bobot global hanya \(\lVert\Delta W\rVert/\lVert W\rVert = 8{,}6\%\) dan semua tensor berkosinus ≥ 0,947 dengan pasangannya, tetapi perilakunya bertolak belakang: base melanjutkan teks, mengulang pertanyaan, berputar ("I'm fine. I'm fine."), bahkan memuntahkan sisa blog ("Tidak ada komentar: Poskan Komentar"); Instruct menjawab "The capital of France is Paris." lalu berhenti dengan `<|im_end|>`. Diukur di mesin pembuat, 24 Des 2026.
3. **Aha moment #2 (lab-perender-template):** "percakapan" hanyalah satu string. Untuk satu percakapan tiga giliran (system, user, assistant), template SmolLM2 menghasilkan **38 token**, Qwen3 40, gpt-oss 94 (karena template menyuntikkan pesan sistem 61 token berisi "Knowledge cutoff: 2024-06" dan tanggal hari ini), Gemma 4 31, Phi-4-mini 23. Semua dihitung dengan `apply_chat_template` di transformers 5.27.1.
4. **Template berbeda antar model dan bisa gagal diam-diam.** Temuan nyata dari template resmi (24 Des 2026): gpt-oss **membuang tanpa pesan** pesan sistem di tengah percakapan; Qwen3.5 justru melempar `TemplateError`; SmolLM2 dan Phi-4-mini membuang `reasoning_content` dan `tool_calls` tanpa peringatan; SmolLM3 merender deklarasi tool dengan repr Python (kutip tunggal, bukan JSON) dan, sejak revisi pertamanya (8 Jul 2025), tidak menutup giliran system dengan `<|im_end|>` bila tidak ada tool; SmolLM3 juga membuang pesan sistem di tengah percakapan tanpa pesan (temuan verifikator).
5. **`apply_chat_template` di transformers v5 mengembalikan `BatchEncoding`** (`return_dict=True` default; kunci `input_ids`, `attention_mask`). Kode lama `model.generate(tok.apply_chat_template(...))` harus menjadi `model.generate(**enc)`. Parameter baru 2026: `sanitize_control_tokens` (token kontrol di dalam pesan dikodekan sebagai teks biasa).
6. **Loss asisten saja = label −100.** `-100` adalah `ignore_index` bawaan `torch.nn.functional.cross_entropy` dan konvensi Hugging Face, trl, serta encoder Qwen4. Pada contoh tiga giliran SmolLM2, hanya 8 dari 37 target (21,6%) yang menyumbang loss. Pada 1.000 percakapan Bahasa Mini 41,3%; pada lima percakapan Indonesia contoh 27,7% (rentang 5,9% sampai 57,1%, tergantung rasio panjang instruksi dan jawaban).
7. **Token akhir giliran wajib ikut dilatih.** Bila `<|im_end|>` jatuh di luar mask, model tidak pernah belajar berhenti. trl 1.20.0 memberi peringatan eksplisit: "the model may not learn to stop. The training loss still looks healthy".
8. **Special token harus satu token.** Contoh tandingan nyata: OLMo-2-Instruct menulis `<|user|>` sebagai teks biasa yang pecah menjadi 5 token (`<`, `|`, `user`, `|`, `>`); trl menolak menambal template itu untuk training. Menambah \(k\) token memperbesar tabel embedding \(k\cdot d\) parameter (embedding terikat) atau \(2k\cdot d\) (tidak terikat). Banyak model sudah menyimpan baris cadangan: Qwen3-0.6B punya 151.669 token di tokenizer tetapi 151.936 baris embedding.
9. **Jebakan resize:** `model.resize_token_embeddings(len(tokenizer))` pada model berbaris cadangan justru **memangkas** tabel (diuji: 1.000 → 900 baris). `trl.clone_chat_template` membulatkan ke kelipatan 64 (default `resize_to_multiple_of=64`), sehingga menambah 1 token ke SmolLM2 menambah 64 baris (36.864 parameter).
10. **trl 1.20.0 (9 Des 2026):** `SFTConfig(max_length=1024, assistant_only_loss=False, completion_only_loss=None, packing=False, packing_strategy='bfd', learning_rate=2e-5, ...)`; `max_seq_length` → `TypeError`; argumen `tokenizer` diganti `processing_class`; `DataCollatorForCompletionOnlyLM` tidak ada. Dengan `assistant_only_loss=True`, trl otomatis mengganti template dengan versi training ber-`{% generation %}` dari koleksi 202 berkas Jinja-nya (203 berkas termasuk README).
11. **Smoke test SFT Bahasa Mini (`[smoke]`, 10 detik):** model `mini` 29.312 → 29.408 parameter setelah menambah 3 special token; loss asisten pada data uji 5,62 → 0,078; exact match 0% → 84% setelah 300 langkah. Varian "latih pada semua token" pada langkah yang sama: 0,238 dan 71%. Ini pengamatan model mainan, bukan klaim umum (Shi dkk. 2024 menemukan kebalikannya pada sebagian kondisi).
12. **Jebakan antarmuka proyek:** `GPT.forward` milik M13 memakai `ignore_index=-1` (gaya nanoGPT). Memberi label −100 ke `forward(idx, targets)` memicu `IndexError: Target -100 is out of bounds.` (diuji). `sft.py` harus menghitung cross-entropy sendiri dengan `ignore_index=-100`.
13. **System prompt bukan saluran terpisah.** Di model terbuka ia token biasa di awal sekuens; prioritasnya hasil training (instruction hierarchy, Wallace dkk. 2024), bukan arsitektur. Di API: Anthropic menerima pesan `role: "system"` di tengah `messages` (diluncurkan 28 Mei 2026; kini di Fable 5.2, Opus 5.6, Sonnet 5.6, Haiku 5.5, dengan aturan posisi); OpenAI memakai peran `developer` di atas `user`; Gemini memakai `system_instruction` terpisah.
14. **Prefill menghilang dari API frontier:** prefill pesan asisten ditolak (HTTP 400) sejak Claude Opus 4.6 (5 Feb 2026); per 24 Des 2026 panduan migrasi resmi menyatakan hal yang sama untuk Fable 5.2 ("unchanged from Claude Fable 5.1"), Opus 5.6, Sonnet 5.6, dan Haiku 5.5 ("even with thinking turned off"); pengganti resmi: structured outputs atau instruksi system prompt. Di model terbuka prefill tetap mudah: `continue_final_message=True`.
15. **Channel thinking dan blok tool hanyalah token.** Qwen3 `<think>…</think>`, gpt-oss `<|channel|>analysis` / `commentary` / `final`, Gemma 4 `<|channel>thought…<channel|>`, DeepSeek-V4 `</think>` langsung sesudah `<｜Assistant｜>` pada mode chat. Membuang thinking dari giliran lama mematahkan pemakaian ulang cache: pada contoh tiga giliran Qwen3 hanya prompt sebelumnya yang bisa dipakai ulang, jawaban beserta thinking-nya diproses ulang.
16. **Tren 2026:** vendor beralih dari template Jinja ke encoder Python bersegmen: DeepSeek-V4 (`encoding_dsv4.py`, Apr 2026), Qwen4 (`encoding_qwen4.py` + Jinja "compat", Des 2026; tiap segmen membawa bendera `allow_special` dan `trainable`), gpt-oss (`openai-harmony`). Alasannya: label mask yang tepat dan mencegah injeksi token kontrol dari data.
17. **Data instruksi: kualitas penting, tetapi "1.000 contoh cukup" bukan hukum.** LIMA (1.000 contoh) mendukung "superficial alignment"; Tulu 3 (939.344 prompt SFT) menemukan skor terus naik dengan data lebih banyak untuk keterampilan seperti GSM8K. Fine-tuning tidak menambah fakta dengan andal (Gekhman dkk. 2024).
18. **Lab paling bernilai:** `lab-loss-mask` (hitungan langsung, tanpa aset) dan `lab-template-salah` (keluaran nyata: dengan template Gemma 4, SmolLM2-Instruct berputar `<|turn>user <|turn>turn …`; tanpa template, 3 dari 10 prompt langsung dijawab `<|im_end|>` kosong).
19. **Jebakan terbesar builder:** (a) menulis ulang template Jinja di JavaScript tanpa uji paritas; vektor uji persis ada di sidecar; (b) memakai "prefill" tanpa menjelaskan dua artinya (prefill jawaban di API vs fase prefill inferensi di M17/M39); (c) menyebut model tertutup memakai format tertentu tanpa label "dinyatakan resmi".

## 1. Urutan pengajaran yang direkomendasikan

Total ±165 menit, mengikuti outline spesifikasi. Tidak ada anchor baru.

| # | Anchor | Isi | Lab / gambar | Menit |
|---|---|---|---|---|
| 0 | (pembuka) | Pertanyaan pemandu; peta anatomi dengan cincin `ring-training` disorot (post-training) dan `seg-token`; janji modul: "asisten = base model + data + label" | — | 5 |
| 1 | `s-base-vs-chat` | Dua model, satu prompt: SmolLM2-135M vs -Instruct; arsitektur identik, bobot bergeser 8,6%; apa yang dipelajari base dari web | `lab-base-vs-chat` | 15 |
| 2 | `s-template-chat` | Daftar pesan → string → token; Jinja; `apply_chat_template`, `add_generation_prompt`, `continue_final_message`, `BatchEncoding`; template menyuntikkan system prompt dan tanggal | G1, `lab-perender-template` | 25 |
| 3 | `s-token-khusus` | Penanda peran dan akhir giliran; mengapa token tunggal; OLMo-2 sebagai contoh tandingan; menambah token dan ukuran embedding; baris cadangan; jebakan resize; injeksi token kontrol | G2 | 20 |
| 4 | `s-sft` | Objektif SFT diturunkan dari MLE bersyarat; alur data → template → token → label → loop yang sama dengan pretraining; kode lengkap beranotasi (`sft.py`, trl); hyperparameter bersumber; sum vs mean loss | G4 | 25 |
| 5 | `s-loss-mask` | Label −100, pergeseran satu posisi, token akhir giliran, porsi token; "latih juga pada masukan" (Shi dkk. 2024) | G3, `lab-loss-mask` | 15 |
| 6 | `s-data-instruksi` | Tulisan manusia, sintetis, distilasi; angka InstructGPT, FLAN, Self-Instruct, Alpaca, LIMA, Tulu 3, SmolTalk; lisensi; data Indonesia; risiko | G5 | 15 |
| 7 | `s-system-prompt` | System prompt = token di awal; system prompt bawaan; hierarki instruksi; pesan sistem di tengah percakapan (template terbuka vs API); prefill dan statusnya di API vendor | `lab-aliran-percakapan-3d` (bagian pertama) | 20 |
| 8 | `s-channel-thinking` | Empat cara menandai thinking; membuang vs mempertahankan thinking lama; dampak pada cache; bendera `enable_thinking` | G6, `lab-aliran-percakapan-3d` (jalur thinking) | 13 |
| 9 | `s-format-tool` | Deklarasi tool (JSON, TypeScript, format Gemma, DSML) dan blok panggilan/hasil; kegagalan diam-diam; tautan ke M31 | G6, `lab-template-salah` sebagai penutup | 12 |

Catatan urutan:
- `lab-template-salah` ditempatkan di akhir `s-format-tool` sebagai rangkuman "semua detail format ini penting", karena pembaca sudah melihat penanda, mask, thinking, dan tool. Bila builder ingin lebih awal, posisi alternatif adalah akhir `s-token-khusus`.
- `lab-aliran-percakapan-3d` dibuka di `s-system-prompt` (seluruh riwayat dikirim ulang) dan dilanjutkan di `s-channel-thinking` (thinking lama dibuang → cache patah).
- Kuis (§10) di akhir halaman; latihan (§11) sesudahnya.

## 2. Penjelasan konsep inti

### 2.1 `s-base-vs-chat` — melanjutkan vs menjawab

**Intuisi.** Base model belajar dari web: diberi "What is the capital of France?", kelanjutan paling mungkin di web bisa berupa jawaban, pertanyaan berikutnya dalam daftar FAQ, atau sisa halaman. Chat model dilatih lagi pada ribuan sampai jutaan contoh percakapan, sehingga kelanjutan paling mungkin sesudah penanda "giliran asisten" adalah jawaban yang diakhiri penanda selesai.

**Definisi.** *Base model* (pretrained) memodelkan \(p_\theta(x_t \mid x_{<t})\) atas teks umum. *Chat/instruct model* adalah base model yang dilanjutkan training-nya (post-training) pada sekuens percakapan berformat; arsitekturnya tetap, hanya bobotnya bergeser. Instruction tuning dikenalkan sebagai "finetuning language models on a collection of tasks described via instructions" (FLAN, Wei dkk. 2021, arXiv 2109.01652).

**Angka nyata (dijalankan di mesin pembuat, 24 Des 2026).**
- Config `SmolLM2-135M` dan `SmolLM2-135M-Instruct` sama (Llama, 30 layer, d 576, 9 head, 3 KV head, vocab 49.152, embedding terikat); kedua berkas `model.safetensors` 269.060.552 byte, 272 tensor, 134.515.008 parameter (bf16).
- \(\lVert W_{inst}-W_{base}\rVert_F / \lVert W_{base}\rVert_F\) seluruh model = **0,0858**; hanya 2,33% elemen yang nilainya persis sama. Perubahan relatif terbesar: `layers.0.self_attn.v_proj` 0,328 dan `layers.0.input_layernorm` 0,323; terkecil `model.norm` 0,007.
- Baris embedding `<|im_start|>` (id 1) dan `<|im_end|>` (id 2) **sudah ada dan bernorma wajar di base** (3,31; median baris 3,13) dan berubah 7,7% dan 9,4% saja, lebih kecil dari median perubahan baris (11,7%). Jadi perbedaan perilaku bukan karena "token baru", melainkan pergeseran kecil di seluruh jaringan. (SmolLM2 menyiapkan token ChatML sejak tokenizer base; sidecar `weight_diff`.)
- Keluaran greedy 64 token (20 prompt, sidecar `base_vs_chat`): base tidak pernah berhenti sendiri pada 18 dari 20 prompt; dua yang berhenti justru menghasilkan sisa blog ("Tidak ada komentar: Poskan Komentar"). Instruct berhenti dengan `<|im_end|>` pada 9 dari 20 prompt (sisanya terpotong di batas 64 token); pada prompt Indonesia ia sering mengulang pertanyaan atau menjawab dalam bahasa Inggris (model 135M, bukan model besar).

**Miskonsepsi.** "Chat model punya arsitektur khusus percakapan." Bantahan langsung: dua config di atas identik, dan `LlamaForCausalLM` yang sama memuat keduanya. Yang khusus hanyalah (1) beberapa token di vocab yang dipakai sebagai penanda, dan (2) bobot yang sedikit bergeser.

### 2.2 `s-template-chat` — dari daftar pesan ke string

**Intuisi.** Aplikasi menyimpan percakapan sebagai daftar `{"role", "content"}`. Model hanya menerima satu deret token. *Chat template* adalah fungsi penerjemah: ia menyambung pesan menjadi satu string dengan penanda peran, lalu tokenizer mengubahnya menjadi ID.

**Definisi formal.** Template adalah fungsi deterministik
$$ s = \mathrm{render}(m_1,\dots,m_n;\ \text{tools},\ \text{flag}) ,\qquad \mathbf{x}=\mathrm{tokenize}(s) $$
dengan flag seperti `add_generation_prompt` (tambahkan pembuka giliran asisten di akhir) atau `continue_final_message` (biarkan pesan terakhir terbuka). Di Hugging Face, template ditulis dalam Jinja dan disimpan di `chat_template.jinja` atau di kunci `chat_template` dalam `tokenizer_config.json`. Generasi kemudian tetap \(x_{t+1}\sim p_\theta(\cdot\mid \mathbf{x}_{\le t})\).

**Contoh angka (wajib: satu percakapan tiga giliran).** Percakapan `C3`: system "Jawab singkat.", user "Apa warna bendera Indonesia?", assistant "Merah dan putih.". Template `SmolLM2-135M-Instruct` (rev `12fd25f`) menghasilkan string persis:
```text
<|im_start|>system\nJawab singkat.<|im_end|>\n<|im_start|>user\nApa warna bendera Indonesia?<|im_end|>\n<|im_start|>assistant\nMerah dan putih.<|im_end|>\n
```
Ditokenisasi menjadi **38 token**:
`<|im_start|> system Ċ J aw ab Ġsing k at . <|im_end|> Ċ <|im_start|> user Ċ A pa Ġwarn a Ġb ender a ĠIndonesia ? <|im_end|> Ċ <|im_start|> ass istant Ċ Mer ah Ġdan Ġput ih . <|im_end|> Ċ` (Ċ = baris baru, Ġ = spasi di depan kata). Tanpa jawaban dan dengan `add_generation_prompt=True`, prompt berakhir di `<|im_start|>assistant\n` dan panjangnya **30 token**. Label mask-nya diturunkan di §2.5.

**Template menulis hal yang tidak kamu kirim.** Tiga contoh resmi (dirender 24 Des 2026):
- SmolLM2: bila pesan pertama bukan system, template menambahkan "You are a helpful AI assistant named SmolLM, trained by Hugging Face". Percakapan empat giliran tanpa system (`CMULTI`: "Halo!" → sapaan balik → "Berapa 2 + 3?" → "2 + 3 = 5.") menjadi 75 token; 21 di antaranya blok system bawaan yang tidak pernah dikirim pengguna.
- gpt-oss-20b: selalu membuat pesan `system` sendiri: "You are ChatGPT, a large language model trained by OpenAI.\nKnowledge cutoff: 2024-06\nCurrent date: 2026-12-24\n\nReasoning: medium\n\n# Valid channels: analysis, commentary, final. …"; system prompt milikmu dipindah menjadi pesan `developer` berawalan "# Instructions".
- SmolLM3-3B: menulis "Knowledge Cutoff Date: June 2025" dan "Today Date: 24 December 2026" (fungsi `strftime_now`). String yang sama dirender berbeda besok, sehingga vektor uji dan prompt cache yang bergantung padanya ikut berubah.

**`add_generation_prompt` dan `continue_final_message`.** Dokumentasi resmi Hugging Face: tanpa token pembuka giliran asisten, "the model may get confused and do something strange, like continuing the user's message instead of replying to it". `continue_final_message=True` (bool atau nama field, mis. `"reasoning_content"`) membiarkan pesan terakhir terbuka tanpa penutup, yaitu prefill; tidak boleh dipakai bersama `add_generation_prompt`. Contoh SmolLM2: pesan asisten "Buah berwarna kuning:" dirender berakhir persis di "…<|im_start|>assistant\nBuah berwarna kuning:" tanpa `<|im_end|>`.

**`BatchEncoding` di transformers v5.** Signature terpasang (5.27.1) memakai `tokenize=True` dan `return_dict=True` sebagai default, sehingga hasilnya `BatchEncoding` berisi `input_ids` dan `attention_mask` (diuji untuk 8 tokenizer). Panggilan aman: `enc = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt"); model.generate(**enc)`.

**Miskonsepsi.** "Semua model memakai format chat yang sama." Tabel G2 (§8) menunjukkan enam format berbeda untuk percakapan yang sama, dan §2.7–§2.9 menunjukkan perilaku berbeda untuk pesan sistem di tengah, thinking, dan tool.

### 2.3 `s-token-khusus` — penanda peran dan akhir giliran

**Intuisi.** Penanda giliran harus mustahil tertukar dengan teks biasa. Jika `<|user|>` hanyalah lima karakter biasa, pengguna bisa mengetiknya di pesannya dan "berpura-pura" menjadi giliran lain; model juga harus memutuskan berhenti dalam lima langkah, bukan satu.

**Definisi.** *Special token* (token kontrol) adalah entri vocab yang (1) tidak pernah dihasilkan dari teks biasa oleh BPE, (2) dikenali utuh sebagai satu ID ketika muncul di template, dan (3) dipakai untuk peran (`<|im_start|>user`), akhir giliran (`<|im_end|>`, `<|end|>`, `<turn|>`, `<｜end▁of▁sentence｜>`), channel, dan tool. ID nyata (tokenizer resmi, 24 Des 2026): SmolLM2 `<|im_start|>`=1, `<|im_end|>`=2; Qwen3 151644/151645, `<think>`=151667; gpt-oss `<|start|>`=200006, `<|end|>`=200007, `<|message|>`=200008, `<|channel|>`=200005, `<|return|>`=200002, `<|call|>`=200012; Gemma 4 `<|turn>`=105, `<turn|>`=106; Phi-4-mini `<|user|>`=200021, `<|assistant|>`=200019, `<|end|>`=200020.

**Contoh tandingan nyata.** Template OLMo-2-1124-7B-Instruct menulis `<|system|>`, `<|user|>`, `<|assistant|>` sebagai teks; tokenizer memecah `<|user|>` menjadi `[27, 91, 882, 91, 29]` = `<`, `|`, `user`, `|`, `>`. Template tetap berfungsi (model dilatih dengan format itu), tetapi tiap penanda memakan 5 token dan trl 1.20.0 menolak menambalnya untuk loss asisten ("The chat template is not training-compatible … patching is not supported for this template").

**Mengapa harus tunggal (ringkas untuk prosa):** (1) keputusan berhenti = satu prediksi token, bukan rangkaian; (2) batas giliran tidak ambigu bagi parser; (3) teks pengguna tidak bisa memalsukannya bila tokenizer tidak mengubah teks pengguna menjadi token kontrol. Butir (3) bergantung pada cara tokenisasi: transformers 5.27.1 menyediakan `sanitize_control_tokens` ("control tokens that appear in messages … are encoded as ordinary text"; default `False` kecuali diset model), dan encoder Qwen4 menandai tiap segmen dengan `allow_special` sehingga "data cannot inject control tokens".

**Penurunan wajib: menambah \(k\) special token.** Tabel embedding berukuran \(V\times d\). Menambah \(k\) token menjadi \((V+k)\times d\):
$$\Delta P_{emb} = k\,d,\qquad \Delta P_{total} = \begin{cases} k\,d & \text{embedding terikat (lm\_head berbagi bobot)}\\ 2k\,d & \text{tidak terikat (lm\_head } d\times V\text{ ikut tumbuh)}\end{cases}$$
Bila ukuran dibulatkan ke kelipatan \(m\) (mis. `pad_to_multiple_of=64`): \(\Delta P = (\lceil (V+k)/m\rceil m - V)\cdot d\cdot(1\text{ atau }2)\).

| Model (config resmi) | V | d | terikat | per token | k = 3 | k = 3, pad 64 |
|---|---|---|---|---|---|---|
| Bahasa Mini `mini` (kursus) | 88 | 32 | ya | 32 | 96 | — |
| SmolLM2-135M-Instruct | 49.152 | 576 | ya | 576 | 1.728 | 36.864 |
| Qwen3-0.6B | 151.936 | 1.024 | ya | 1.024 | 3.072 | 65.536 |
| Qwen3-8B | 151.936 | 4.096 | tidak | 8.192 | 24.576 | 524.288 |
| gpt-oss-20b | 201.088 | 2.880 | tidak | 5.760 | 17.280 | 368.640 |

Contoh hitung: SmolLM2 + 3 token = 3 × 576 = 1.728 parameter (0,0013% dari 134,5 juta). Dengan pembulatan 64: 49.155 → 49.216 baris, 64 × 576 = 36.864.

**Baris cadangan dan jebakan resize.** `len(tokenizer)` tidak selalu sama dengan `config.vocab_size`: SmolLM2 49.152 = 49.152 (tanpa cadangan); Qwen3-0.6B 151.669 vs 151.936 (267 baris cadangan); gpt-oss-20b 200.019 vs 201.088 (1.069 cadangan). Menambah sedikit token ke Qwen3 tidak memerlukan resize. Sebaliknya `resize_token_embeddings(len(tokenizer))` mengatur ukuran persis, sehingga memangkas baris cadangan (diuji pada model mainan: 1.000 → 900 baris). transformers 5.27.1 menginisialisasi baris baru dengan `mean_resizing=True` (pesan pustaka: distribusi normal multivariat dengan mean dan kovarians baris lama); pada uji kami baris baru berjarak ±1,3·10⁻⁶ dari rata-rata baris lama, baris lama tidak berubah, dan ikatan `lm_head` tetap.

**Miskonsepsi.** "Token baru langsung bermakna." Baris baru hanya rata-rata; maknanya muncul dari SFT. Pada smoke test Bahasa Mini, loss asisten awal (5,62) bahkan di atas \(\ln 91 = 4{,}51\) karena model belum pernah melihat `<|asisten|>` dan `<|akhir|>`.

### 2.4 `s-sft` — supervised fine-tuning langkah demi langkah

**Intuisi.** SFT adalah pretraining lanjutan pada teks yang sangat khusus: transkrip percakapan ideal. Loop, optimizer, dan loss sama; yang berubah hanya data, format, dan label mana yang dihitung.

**Penurunan objektif.** Untuk pasangan prompt \(\mathbf{p}\) dan jawaban \(\mathbf{y}=(y_1..y_m)\), MLE bersyarat memaksimalkan \(\log p_\theta(\mathbf{y}\mid\mathbf{p})\). Dengan aturan rantai pada model autoregresif:
$$\log p_\theta(\mathbf{y}\mid\mathbf{p}) = \sum_{t=1}^{m}\log p_\theta(y_t\mid \mathbf{p}, y_{<t}).$$
Bila \(\mathbf{x}=\mathbf{p}\Vert\mathbf{y}\) adalah sekuens hasil render dan \(M\) himpunan posisi target milik jawaban, loss per contoh (rata-rata token) adalah
$$\mathcal{L}(\theta)= -\frac{1}{|M|}\sum_{t\in M}\log p_\theta(x_t\mid x_{<t}).$$
Pretraining adalah kasus khusus \(M = \{2,\dots,T\}\). Di kode, \(M\) diwujudkan dengan label −100 di luar \(M\) (§2.5); `cross_entropy(..., ignore_index=-100)` merata-rata hanya atas posisi berlabel.

**Alur (G4).** data percakapan → render template → tokenisasi → label (salinan `input_ids`, −100 di luar jawaban) → batch dengan padding (label padding −100) → `logits = model(x)` → CE bertopeng → backward → AdamW. Bedanya dengan loop M13 hanya dua baris: sumber batch dan label.

**Contoh angka (smoke test, `[smoke]`).** Model `mini` (V 88, T 32, L 2, H 2, d 32; 29.312 parameter), pretraining asap 300 langkah pada aliran Bahasa Mini (loss akhir 1,28 nat/token; lantai entropi bahasa 1,072), lalu tambah 3 token (29.408 parameter), lalu SFT 300 langkah pada `qa(3000, 7)` (batch 32, AdamW lr 3e-3, clip 1,0). Loss asisten pada 200 percakapan uji `qa(200, 99)`: 5,622 → 0,078; exact match jawaban greedy (100 soal) 0% → 84%. Waktu 10,3 detik di CPU. Soal uji dan latih berasal dari bahasa yang sama dan sangat kecil, jadi angka ini membuktikan kode berjalan, bukan generalisasi.

**Hyperparameter bersumber (untuk prosa dan §5).** InstructGPT: SFT GPT-3 16 epoch, cosine decay, residual dropout 0,2; SFT overfit pada val loss sesudah 1 epoch tetapi epoch tambahan tetap menaikkan skor RM dan preferensi manusia (arXiv 2203.02155 §3.5). SmolLM2-1.7B: 2 epoch SmolTalk, batch global 128, panjang 8.192, lr 3,0·10⁻⁴ (arXiv 2502.02737 §5.2). Tulu 3: 2 epoch, batch efektif 128, panjang maks 4.096, lr 5·10⁻⁶ (8B) dan 2·10⁻⁶ (70B), sum loss (arXiv 2411.15124 §4). Default `SFTConfig.learning_rate` trl 1.20.0: 2·10⁻⁵ (aturan praktis pustaka, bukan hukum).

**Sum loss vs mean loss (Tulu 3).** Dua contoh dengan \(n_1\) dan \(n_2\) token dilatih dan jumlah loss \(l_{n_1}, l_{n_2}\). Satu batch: \(L=(l_{n_1}+l_{n_2})/(n_1+n_2)\) (tiap token berbobot sama). Gradient accumulation per contoh: \(L=\tfrac12(l_{n_1}/n_1 + l_{n_2}/n_2)\) (tiap contoh berbobot sama). Angka: \(n_1=2, l=4{,}0\); \(n_2=8, l=8{,}0\) → batch 12/10 = 1,2; akumulasi (2,0 + 1,0)/2 = 1,5. Tulu 3 memilih sum loss (tanpa penyebut) dan menyetel ulang lr; "a LR of 5e-6 with a sum loss works best" pada eksperimen mereka.

**Miskonsepsi.** "Fine-tuning menambah pengetahuan fakta dengan andal." Gekhman dkk. (2024, arXiv 2405.05904): contoh berisi pengetahuan baru "are learned significantly slower", dan begitu dipelajari "they linearly increase the model's tendency to hallucinate". LIMA (arXiv 2305.11206): "almost all knowledge in large language models is learned during pretraining". Untuk fakta baru: RAG (M29) atau pretraining lanjutan, bukan SFT kecil.

### 2.5 `s-loss-mask` — label −100 dan melatih hanya pada jawaban

**Intuisi.** Kita tidak ingin model belajar menulis pertanyaan pengguna (itu bukan tugasnya, dan isinya sering tidak bisa ditebak). Maka posisi milik system, user, dan penanda peran dibuang dari loss.

**Definisi.** *Label mask* adalah vektor label sepanjang sekuens: label\([t] = x_t\) bila token ke-\(t\) dilatih, selain itu −100. Pergeseran: logit di posisi \(t\) memprediksi label posisi \(t+1\). Model Hugging Face menggeser sendiri bila diberi `labels`; kode kursus menggeser di `collate` (`x = ids[:-1]`, `y = labels[1:]`).

**Penurunan wajib: label mask percakapan tiga giliran `C3` (SmolLM2).** Dengan template training trl (`smollm2_training.jinja`, yang membungkus isi asisten dan `<|im_end|>\n` dengan `{% generation %}`), `return_assistant_tokens_mask=True` memberi mask 1 pada indeks 30–37: `Mer ah Ġdan Ġput ih . <|im_end|> Ċ`. Label:
```text
input_ids = [1, 9690, 198, 58, 912, 369, 1900, 91, 261, 30, 2, 198, 1, 4093, 198, 49, 10905, 7432, 81, 278,
             2461, 81, 12890, 47, 2, 198, 1, 520, 9531, 198, 31180, 1287, 46016, 1830, 7402, 30, 2, 198]
labels    = [-100] * 30 + [31180, 1287, 46016, 1830, 7402, 30, 2, 198]
#            idx 0..29: system, user, "<|im_start|>assistant\n"   idx 30..37: Mer ah Ġdan Ġput ih . <|im_end|> Ċ
```
38 token memberi 37 target; yang menyumbang loss **8/37 = 21,6%**. Token pembuka `<|im_start|>assistant\n` tidak dilatih karena saat inferensi ia ditulis oleh `add_generation_prompt`, bukan oleh model. Versi Bahasa Mini (sidecar, vektor uji `lab-loss-mask`): `<|user|> budi membeli bola . siapa yang membeli bola ? <|asisten|> budi . <|akhir|>` = 14 token, mask `[0×11, 1, 1, 1]`, 3 dari 13 target dilatih.

**Penurunan wajib: porsi token pada dataset contoh.**
$$\rho_{asisten} = \frac{\sum_i |M_i|}{\sum_i (T_i - 1)},\qquad \rho_{semua} = 1.$$
- Bahasa Mini `qa(1000, 7)`: 17.319 target; 7.148 milik asisten → \(\rho = 0{,}4127\). Dengan "latih juga pada masukan": 17.319 target (100%), tambahan 8.553 target user dan 1.618 target penanda.
- Lima percakapan Indonesia contoh (tokenizer SmolLM2, template asli + system bawaan): 358 target, 99 milik asisten → \(\rho = 0{,}2765\). Per contoh: 8/46 (17,4%), 6/102 (5,9%, instruksi panjang + jawaban satu kata), 56/98 (57,1%, instruksi pendek + jawaban panjang), 5/33 (15,2%), 24/79 (30,4%, dua pasang giliran).

**Token akhir giliran.** Mask harus mencakup `<|im_end|>` (atau padanannya). trl 1.20.0 memeriksa ini (`is_chat_template_stop_token_trained`) dan memperingatkan bila tidak. trl juga menambahkan ID token akhir giliran ke `generation_config.eos_token_id` agar generasi berhenti di situ.

**"Latih juga pada masukan".** Shi dkk. (2024, arXiv 2405.14394, *Instruction Modelling*) menerapkan loss pada instruksi juga dan menemukan perbaikan "in many scenarios", terutama "datasets with lengthy instructions paired with brief outputs" dan saat jumlah contoh sedikit; mereka menegaskan "not proposing IM as a replacement". Pada smoke test Bahasa Mini kami, asisten-saja lebih baik (0,078 vs 0,238; 84% vs 71%) karena isi pertanyaan acak (nama dan benda dipilih seragam) sehingga melatihnya menghabiskan kapasitas model mainan. Keduanya benar pada kondisinya masing-masing; halaman harus menyebut kondisinya.

**Miskonsepsi.** "Mask berarti model tidak membaca pertanyaan." Salah: semua token tetap masuk forward dan attention; mask hanya memilih posisi yang dihitung loss-nya.

### 2.6 `s-data-instruksi` — dari mana contoh percakapan berasal

**Intuisi.** Ada tiga sumber: manusia menulis contoh (mahal, beragam), model menulis contoh (murah, mewarisi gaya dan kesalahan pembuatnya), dan distilasi dari model yang lebih kuat (cepat, rawan lisensi dan ilusi kemampuan).

**Tonggak bersumber.**
| Tahun | Data / model | Angka | Sumber |
|---|---|---|---|
| 2021 | FLAN | model 137B di-instruction-tune pada "over 60 NLP tasks verbalized via natural language instruction templates"; mengalahkan GPT-3 175B zero-shot pada 20 dari 25 tugas | arXiv 2109.01652 |
| 2022 | InstructGPT | data SFT ±13k prompt (API + ditulis labeler), RM 33k, PPO 31k; ±40 kontraktor; InstructGPT 1,3B lebih disukai daripada GPT-3 175B | arXiv 2203.02155 |
| 2022 | Self-Instruct | GPT-3 membangkitkan instruksi dari benih; +33% absolut di Super-NaturalInstructions | arXiv 2212.10560 |
| 2023 | Alpaca | 175 benih Self-Instruct → 52K instruksi dari text-davinci-003, biaya API < US$500; fine-tuning LLaMA 7B 3 jam di 8 × A100 80GB (< US$100); hanya riset, komersial dilarang | blog CRFM 13 Mar 2023 |
| 2023 | LIMA | LLaMa 65B + 1.000 contoh terkurasi, tanpa RL; setara atau lebih disukai daripada GPT-4 pada 43% kasus | arXiv 2305.11206 |
| 2023 | Imitasi | model peniru ChatGPT "adept at mimicking ChatGPT's style but not its factuality" | arXiv 2305.15717 |
| 2024 | Tulu 3 | 939.344 prompt dipakai SFT dari 23.327.961 yang dikumpulkan; dekontaminasi benchmark | arXiv 2411.15124 |
| 2025 | SmolTalk (SmolLM2) | 1,1 juta pasangan instruksi–jawaban; versi `smol-smoltalk` tanpa function calling untuk model 135M/360M | arXiv 2502.02737 |

**Lisensi dataset publik (metadata Hugging Face, 24 Des 2026).** Alpaca `tatsu-lab/alpaca` CC BY-NC 4.0; Dolly `databricks/databricks-dolly-15k` CC BY-SA 3.0; OASST1/OASST2 Apache-2.0 (35 bahasa, termasuk `id`); UltraChat 200k MIT; OpenOrca MIT; Tulu 3 SFT mixture ODC-BY; Aya Dataset (`CohereLabs/aya_dataset`) Apache-2.0 (memuat `ind`, `jav`, `sun`, `msa`); Cendol collection v2 (`indonlp/cendol_collection_v2`) Apache-2.0; Bactrian-X CC BY-NC 4.0; LIMA "other" dan bergerbang; Magpie-Pro-300K-Filtered lisensi `llama3`; SmolTalk dan SmolTalk2: metadata tanpa field lisensi, README menyatakan subset baru Apache-2.0 dan subset lama mengikuti lisensi aslinya.

**Contoh data instruksi Bahasa Indonesia.** Aya Dataset (Apache-2.0) adalah titik awal yang lisensinya paling jelas; Cendol (Cahyawijaya dkk. 2024, arXiv 2404.06138) mengumpulkan data instruksi untuk bahasa Indonesia dan bahasa daerah, dan melaporkan "20% improvement" serta kelemahan LoRA untuk adaptasi bahasa. Untuk halaman, builder menulis 3–5 contoh percakapan Indonesia buatan sendiri (lihat lima contoh di sidecar `porsi`) alih-alih menyalin baris dataset berlisensi NC/SA.

**Risiko (bahan G5).** (1) Lisensi turunan: data dari model tertutup terikat ketentuan vendor (alasan Alpaca dilarang komersial); (2) kontaminasi benchmark (Tulu 3 sampai menerbitkan versi terdekontaminasi); (3) imitasi gaya tanpa kemampuan (Gudibande dkk.); (4) halusinasi akibat fakta baru (Gekhman dkk.); (5) bias dan keamanan yang ikut tersalin; (6) data sintetis yang seragam mengurangi keragaman. Kualitas di atas jumlah: LIMA mendukung, tetapi Tulu 3 melaporkan "our models continue to improve on average as more SFT data is included". Ajarkan nuansanya, bukan slogan.

### 2.7 `s-system-prompt` — system prompt, hierarki instruksi, pesan sistem di tengah, prefill

**Intuisi.** System prompt adalah teks yang ditaruh paling awal oleh pembuat aplikasi. Bagi model terbuka ia hanya token di depan sekuens; model menurutinya karena selama SFT dan RL contoh-contohnya memperlihatkan bahwa instruksi di posisi itu dipatuhi.

**Definisi.** *System prompt*: pesan berperan `system` (atau `developer` di OpenAI/Harmony) yang mengatur perilaku seluruh percakapan. *Hierarki instruksi*: aturan prioritas bila instruksi berbeda sumber bertentangan. Wallace dkk. (2024, arXiv 2404.13208) berargumen kerentanan prompt injection terjadi karena model "consider system prompts … to be the same priority as text from untrusted users and third parties", lalu melatih GPT-3.5 dengan data sintetis agar mengabaikan instruksi berprioritas rendah. Prioritas itu dipelajari, bukan dijamin arsitektur.

**Pesan sistem di tengah percakapan, template terbuka (dirender 24 Des 2026, percakapan `CMIDSYS`).**
| Template | Perilaku |
|---|---|
| SmolLM2, Qwen3, Phi-4-mini | dirender di tempatnya sebagai blok system biasa |
| Gemma 4 | dirender sebagai `<|turn>system … <turn|>` di tengah |
| Qwen3.5-0.8B | `TemplateError: System message must be at the beginning.` |
| gpt-oss-20b | **hilang tanpa pesan**: hanya pesan pertama yang menjadi `developer`; pesan system berikutnya tidak dirender |
| SmolLM3-3B | **hilang tanpa pesan** juga: pesan system kedua tidak dirender dan tidak ada error (ditemukan verifikator, 24 Des 2026) |

**Status API vendor per 24 Des 2026 (dokumentasi resmi).**
- *Anthropic (dinyatakan resmi).* Pesan `{"role": "system"}` di dalam `messages` diluncurkan 28 Mei 2026 di Claude Opus 4.8 (release notes), lalu diperluas; per 24 Des 2026 halaman "Mid-conversation system messages" mencantumkan Fable 5.2, Mythos 5.2, Fable 5.1, Mythos 5.1, Fable 5, Mythos 5, Opus 5.6, Opus 5.5, Opus 5, Opus 4.8, Sonnet 5.6, Sonnet 5.5, Haiku 5.5. Aturan: tidak boleh menjadi entri pertama `messages`; harus langsung sesudah giliran `user` (atau `assistant` yang berakhir hasil server tool) dan sebelum giliran `assistant` atau di akhir; "later system messages take precedence over earlier ones"; "Not a place for untrusted content". Alasan resminya cache: mengubah `system` di depan membatalkan cache seluruh riwayat. Nuansa hierarki dari halaman yang sama: Sonnet 5.5 dan Haiku 5.5 "are trained to resist prompt injection through tool results", sehingga pesan system yang langsung sesudah hasil tool bisa diperlakukan sebagai teks tak tepercaya dan diabaikan; pada dua model itu, teks pengguna ditambahkan sebagai blok teks sesudah `tool_result` terakhir di pesan user yang sama.
- *OpenAI (dinyatakan resmi).* Panduan "Text generation": parameter `instructions` dan peran `developer` "prioritized ahead of user messages", merujuk "chain of command" di Model Spec; `instructions` berlaku untuk satu giliran, panduan lintas giliran ditaruh di pesan `developer` pertama; model mulai GPT-6.2 menagih `instructions` pada tarif input tanpa cache.
- *Google (dinyatakan resmi).* Gemini memakai `systemInstruction` terpisah dari `contents` (peran `user`/`model`) pada `generateContent` (klaim bahwa `generateContent` kini berlabel "Legacy" di samping Interactions API belum terverifikasi; halaman dokumentasinya tidak terbaca oleh verifikator, lihat §15.1). Dokumentasi Gemma 4 mencantumkan token `system` di dalam `<|turn>`.

**Prefill.** *Definisi:* menulis awal jawaban asisten sendiri agar model melanjutkannya (mis. memaksa JSON dengan awalan `{`). Di model terbuka: `continue_final_message=True`. Di API Anthropic: Opus 4.6 "does not support prefilling assistant messages" (release notes 5 Feb 2026); Fable 5 dan Mythos 5 juga menolak (9 Jun 2026); Haiku 5.5 "rejects it with a 400 error, even with thinking turned off" (panduan migrasi Haiku 5.5); panduan migrasi Opus 5.6: "A request that ends with a prefilled assistant turn returns a 400 error. Use structured outputs or system prompt instructions instead."; panduan Sonnet 5.6: "Thinking budgets, sampling parameters, prefill, and forced tool use return errors"; panduan Fable 5.2: "Prefilling the assistant message returns a 400 error, unchanged from Claude Fable 5.1". Halaman lama "Prefill Claude's response" kini dialihkan ke ikhtisar prompt engineering. *Mengapa menghilang:* dokumen yang dibaca tidak menyebut alasan. Dugaan yang wajar (spekulasi, bukan pernyataan resmi): thinking selalu aktif pada model ini sehingga awalan jawaban akan mendahului thinking, dan structured outputs menggantikan pemakaian utamanya. OpenAI tidak menyediakan prefill di panduan peran yang dibaca. **Istilah ganda:** "prefill" di M17/M39 berarti fase memproses prompt sebelum decode; glosarium harus menyebut kedua arti.

**Miskonsepsi.** "System prompt adalah saluran terpisah yang tidak bisa ditimpa." Bantahan: (1) pada model terbuka ia token biasa (lihat string `C3`); (2) templat bisa menyuntikkan system prompt bawaan tanpa kamu tahu; (3) prioritasnya hasil training dan bisa dilanggar; (4) bahkan API yang punya field terpisah merendernya menjadi token di depan sekuens.

### 2.8 `s-channel-thinking` — memisahkan thinking dari jawaban akhir

**Intuisi.** Reasoning model menulis "coretan" sebelum menjawab. Template memberi coretan itu penanda sendiri agar aplikasi bisa menyembunyikannya dan template berikutnya bisa membuangnya dari riwayat.

**Empat bentuk nyata (percakapan `CTHINK`: "Berapa 17 x 3?" → thinking "17 x 3 = 51." → "Hasilnya 51.").**
- Qwen3: `<|im_start|>assistant\n<think>\n17 x 3 = 51.\n</think>\n\nHasilnya 51.<|im_end|>`; `enable_thinking=False` menambahkan blok kosong `<think>\n\n</think>\n\n` sesudah generation prompt.
- gpt-oss (Harmony): `<|start|>assistant<|channel|>analysis<|message|>17 x 3 = 51.<|end|><|start|>assistant<|channel|>final<|message|>Hasilnya 51.<|return|>`. Tiga channel resmi: analysis, commentary, final ("Channel must be included for every message"). `<|return|>` hanya muncul di target training giliran terakhir; giliran lama ditutup `<|end|>`.
- Gemma 4: `<|turn>model\n<|channel>thought\n17 x 3 = 51.\n<channel|>Hasilnya 51.<turn|>`; thinking diaktifkan dengan token `<|think|>` di giliran system.
- DeepSeek-V4 (encoder Python resmi): mode chat menaruh `</think>` langsung sesudah `<｜Assistant｜>`; mode thinking `<think>…</think>`.
- SmolLM2 dan Phi-4-mini tidak mengenal thinking: `reasoning_content` dibuang diam-diam.

**Thinking lama: dibuang atau dipertahankan.** Qwen3 hanya merender thinking sesudah pertanyaan user terakhir; gpt-oss "CoT is dropped during all previous turns"; DeepSeek-V4 `drop_thinking=True` tanpa tool, otomatis nonaktif bila ada tool; Qwen4 `preserve_thinking=True` (default) karena re-render yang berbeda "would … drift the prefix the cache keyed on"; Gemma 4 punya opsi `preserve_thinking`.

**Contoh angka (vektor uji 3D).** Tiga giliran, system "Jawab singkat.": SmolLM2 mengirim 24, 56, 84 token; awalan yang bisa diambil dari cache 0, 38, 65 (seluruh prompt + jawaban sebelumnya); token baru diproses 24, 18, 19. Qwen3 dengan thinking dibuang: kirim 22, 50, 75; cache 0, 22, 50, yaitu **hanya prompt sebelumnya**, karena jawaban beserta thinking dirender ulang tanpa thinking; token baru 22, 28, 25.

**Miskonsepsi.** "Thinking adalah mode khusus di dalam arsitektur." Bukan: ia token biasa di antara penanda, dipelajari lewat SFT dan RL (isi kemampuannya di M25).

### 2.9 `s-format-tool` — deklarasi tool dan blok pemanggilan

**Intuisi.** Model tidak menjalankan apa pun. Ia menulis teks berformat (nama fungsi + argumen) di antara penanda; aplikasi mengurai, menjalankan, lalu menyisipkan hasilnya sebagai giliran baru.

**Bentuk nyata (tool `cek_cuaca(kota)`, percakapan `CTOOL`, dirender 24 Des 2026).**
- Qwen3: skema JSON di dalam `<tools></tools>` pada giliran system; panggilan `<tool_call>\n{"name": "cek_cuaca", "arguments": {"kota": "Bandung"}}\n</tool_call>`; hasil sebagai giliran `user` berisi `<tool_response>…</tool_response>`.
- Qwen3.5: panggilan gaya XML `<tool_call>\n<function=cek_cuaca>\n<parameter=kota>\nBandung\n</parameter>\n</function>\n</tool_call>`.
- gpt-oss (Harmony): deklarasi gaya TypeScript di pesan developer, persisnya `# Tools\n\n## functions\n\nnamespace functions {\n\n// Cek cuaca terkini di sebuah kota.\ntype cek_cuaca = (_: {\n// Nama kota\nkota: string,\n}) => any;\n\n} // namespace functions`; panggilan `<|start|>assistant to=functions.cek_cuaca<|channel|>commentary json<|message|>{"kota": "Bandung"}<|call|>`; hasil `<|start|>functions.cek_cuaca to=assistant<|channel|>commentary<|message|>"…"<|end|>`.
- Gemma 4: `<|tool>declaration:cek_cuaca{…}<tool|>`, panggilan `<|tool_call>call:cek_cuaca{kota:<|"|>Bandung<|"|>}<tool_call|>`, hasil `<|tool_response>response:cek_cuaca{value:<|"|>…<|"|>}<tool_response|>`; string dibatasi token `<|"|>`.
- DeepSeek-V4: blok DSML `<｜DSML｜tool_calls><｜DSML｜invoke name="…"><｜DSML｜parameter name="…" string="true">…`; hasil dibungkus `<tool_result>` di giliran user.
- SmolLM2 dan Phi-4-mini (via `tools=`): deklarasi diabaikan dan `tool_calls` dibuang diam-diam; Phi-4-mini hanya membaca tool dari field `tools` di dalam pesan system.

**Miskonsepsi.** "Semua model memakai JSON yang sama untuk tool." Lima bentuk di atas berbeda; parser aplikasi harus cocok dengan template. Skema, loop, dan keamanan tool milik M31.

## 3. Detail arsitektur & layer

Modul ini tidak menambah layer. Yang setara adalah **struktur data sepanjang pipeline SFT** dan **inventaris penanda per template**.

### 3.1 Struktur data pipeline SFT (contoh `C3` SmolLM2 dan batch smoke Bahasa Mini)

| Tahap | Operasi | Parameter / opsi | Bentuk keluaran | Parameter model |
|---|---|---|---|---|
| Pesan | daftar `{"role","content"}` | peran system/user/assistant/tool | 3 pesan | — |
| Render | Jinja `chat_template` / `render_mini` | `add_generation_prompt`, `continue_final_message`, `tools`, `enable_thinking` | string 149 karakter (122 dengan generation prompt tanpa jawaban) | — |
| Tokenisasi | BPE + special token | `add_special_tokens=False` sesudah render | `input_ids` (38,) | — |
| Mask | `{% generation %}` / peran | `return_assistant_tokens_mask=True` | `assistant_masks` (38,), jumlah 8 | — |
| Label | salin + −100 | `ignore_index=-100` | `labels` (38,) | — |
| Collate | potong/pad, geser | `max_length`, label pad −100 | `x`, `y` (B, T) = (32, 32) | — |
| Embedding token | lookup `wte` | V × d = 91 × 32 | (32, 32, 32) | 2.912 (terikat; 2.816 sebelum resize) |
| Embedding posisi | `wpe` terlatih | T × d = 32 × 32 | (32, 32, 32) | 1.024 |
| Blok × 2 | LayerNorm → attention → LayerNorm → MLP (gaya GPT-2, bias) | H 2, d_ff 128 | (32, 32, 32) | 2 × 12.704 = 25.408 |
| Norm akhir | `ln_f` | — | (32, 32, 32) | 64 |
| Logit | `lm_head` (terikat ke `wte`) | — | (32, 32, 91) | 0 tambahan |
| Loss | CE bertopeng | rata-rata atas label ≠ −100 | skalar | — |

Total model `mini` setelah resize: 29.408 = 29.312 + 3 × 32 (dihitung `num_params()`).

### 3.2 Inventaris penanda per template (ID dari tokenizer resmi, 24 Des 2026)

| Model (repo, lisensi) | Pembuka giliran | Akhir giliran | Thinking | Tool | Catatan |
|---|---|---|---|---|---|
| SmolLM2-135M-Instruct (Apache-2.0) | `<|im_start|>`=1 + peran + `\n` | `<|im_end|>`=2 | — | — | system bawaan disisipkan |
| Qwen3-0.6B (Apache-2.0) | `<|im_start|>`=151644 | `<|im_end|>`=151645 | `<think>`=151667 `</think>`=151668 | `<tool_call>`=151657 `<tool_response>`=151665 | thinking lama dibuang |
| gpt-oss-20b (Apache-2.0) | `<|start|>`=200006 peran `<|message|>`=200008 | `<|end|>`=200007; `<|return|>`=200002 (akhir); `<|call|>`=200012 | `<|channel|>`=200005 analysis | `to=functions.X` + channel commentary | eos tokenizer = `<|return|>` |
| gemma-4-E2B-it (Apache-2.0) | `<|turn>`=105 | `<turn|>`=106 | `<|think|>`=98, `<|channel>`=100 `<channel|>`=101 | `<|tool>`=46 … `<tool_response|>`=51, `<|"|>`=52 | `<bos>`=2 di depan |
| Phi-4-mini-instruct (MIT) | `<|user|>`=200021, `<|assistant|>`=200019, `<|system|>`=200022 | `<|end|>`=200020 | — | `<|tool|>`=200023 di system | menambah `<|endoftext|>` bila tanpa generation prompt |
| OLMo-2-1124-7B-Instruct (Apache-2.0) | teks `<|user|>\n` = 5 token | `<|endoftext|>`=100257 sesudah asisten | — | — | penanda bukan special token |
| DeepSeek-V4-Flash (MIT) | `<｜User｜>`, `<｜Assistant｜>` | `<｜end▁of▁sentence｜>` | `<think>`/`</think>` | DSML | tanpa Jinja; `encoding_dsv4.py` |
| Qwen4-35B-A3B (Apache-2.0) | `<|im_start|>` | `<|im_end|>` | `<think>`/`</think>` (dipertahankan) | `<tool_call>` | `encoding_qwen4.py`; Jinja hanya "compat" |

Model tertutup: format internal GPT-6.x, Claude, dan Gemini **tidak dipublikasikan** (tidak ada pernyataan resmi yang ditemukan); yang terlihat hanyalah format API JSON. Harmony dinyatakan OpenAI "designed to mimic the OpenAI Responses API" (README `openai/harmony`), tetapi itu bukan pernyataan bahwa model tertutup memakainya.

## 4. Kode terverifikasi & referensi fungsi

Lingkungan: venv kursus `.work/venv` (Python 3.12, CPU), torch 2.16.0+cpu, **transformers 5.27.1, trl 1.20.0**, datasets 5.2.0, dicek 24 Des 2026. Skrip riset di `.work/scratch/riset-M22/py/` (`introspect*.py`, `render_vectors.py`, `base_vs_chat.py`, `weight_diff.py`, `chat_template_ref.py`, `sft_ref.py`, `test_smoke_sft_ref.py`, `sft_trl_smoke.py`, `portions.py`). Semua signature di bawah dibaca dengan `inspect.signature` pada paket terpasang.

### 4.1 Merender template model nyata `[dijalankan]`

```python
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained("HuggingFaceTB/SmolLM2-135M-Instruct")   # rev 12fd25f, Apache-2.0
msgs = [{"role": "system", "content": "Jawab singkat."},
        {"role": "user", "content": "Apa warna bendera Indonesia?"},
        {"role": "assistant", "content": "Merah dan putih."}]
s = tok.apply_chat_template(msgs, tokenize=False)                 # string
enc = tok.apply_chat_template(msgs[:2], add_generation_prompt=True)  # BatchEncoding (default v5)
print(len(tok(s, add_special_tokens=False)["input_ids"]), type(enc).__name__, list(enc.keys()), len(enc["input_ids"]))
```
Keluaran nyata:
```text
38 BatchEncoding ['input_ids', 'attention_mask'] 30
```
Hasil yang sama untuk delapan tokenizer (SmolLM2, Qwen3-0.6B, gpt-oss-20b, gemma-4-E2B-it, Phi-4-mini-instruct, SmolLM3-3B, OLMo-2-1124-7B-Instruct, Qwen3.5-0.8B) disimpan di sidecar `template_render` (string penuh, string dengan generation prompt, token, mask asisten).

Catatan uji "BOS ganda": dokumentasi HF menyarankan `tokenize=True` agar BOS tidak terduplikasi saat string hasil render ditokenisasi ulang. Pada transformers 5.27.1 kami **tidak** melihat BOS ganda untuk Gemma 4, OLMo-2, dan SmolLM2 (`tok(s)` = `tok(s, add_special_tokens=False)` = hasil `apply_chat_template`), tetapi tokenizer lain bisa berbeda; aturan praktis tetap: tokenisasi dengan `add_special_tokens=False` atau langsung lewat `apply_chat_template`.

### 4.2 Smoke test `trl.SFTTrainer` dengan loss asisten saja `[smoke]`

Model Llama mungil acak (hidden 32, 2 layer, vocab 49.152 → 1.591.456 parameter) dengan tokenizer SmolLM2-Instruct; 32 percakapan Indonesia pendek; 8 langkah.
```python
from datasets import Dataset
from trl import SFTConfig, SFTTrainer
ds = Dataset.from_list([{"messages": [{"role": "user", "content": q}, {"role": "assistant", "content": a}]} for q, a in pasangan])
args = SFTConfig(output_dir="out", max_steps=8, per_device_train_batch_size=4, learning_rate=1e-3, logging_steps=2,
                 assistant_only_loss=True, max_length=128, use_cpu=True, bf16=False, report_to="none", save_strategy="no")
trainer = SFTTrainer(model=model, args=args, train_dataset=ds, processing_class=tok)   # bukan tokenizer=
batch = trainer.data_collator([trainer.train_dataset[0]])
trainer.train()
```
Keluaran nyata (dipangkas):
```text
template diganti trl (training template)? True
kolom dataset terproses: ['messages', 'input_ids', 'labels']
n token: 47 dilatih: 8
token dilatih: ['Mer', 'ah', 'Ġdan', 'Ġput', 'ih', '.', '<|im_end|>', 'Ċ']
log loss: [(2, 10.779), (4, 10.645), (6, 10.641), (8, 10.58)]
selesai 3.5 dtk
```
Tahap praproses yang tercetak trl: "Tokenizing train dataset" → "Building labels" → "Truncating" → "Dropping fully masked examples". Log trl juga memuat `entropy`, `mean_token_accuracy`, `num_tokens`. Loss awal ±10,78 ≈ \(\ln 49.152 = 10{,}80\) (model acak).

### 4.3 Prototipe `project/llm_mini` `[smoke]`

Acuan riset (bukan berkas proyek): `chat_template_ref.py` (format Bahasa Mini + `qa()` + `render_mini` + `render_chatml`), `sft_ref.py` (resize + collate + loop), `test_smoke_sft_ref.py`. Inti `sft_ref.py`:
```python
IGNORE = -100
def resize_vocab(model, new_V):                     # baris lama utuh, baris baru = rata-rata, ikat ulang lm_head
    old = model.transformer.wte.weight.data; V, d = old.shape
    new = torch.empty(new_V, d); new[:V] = old; new[V:] = old.mean(0, keepdim=True)
    model.transformer.wte = nn.Embedding(new_V, d); model.transformer.wte.weight.data.copy_(new)
    model.lm_head = nn.Linear(d, new_V, bias=False); model.lm_head.weight = model.transformer.wte.weight
    model.cfg.vocab_size = new_V
def collate(convs, T, train_on_all=False):           # render -> label -100 -> pad -> geser
    for c in convs:
        ids, _, mask = render_mini(c)
        lab = [t if (m or train_on_all) else IGNORE for t, m in zip(ids, mask)]
        ids, lab = ids[:T + 1], lab[:T + 1]
        pad = T + 1 - len(ids); ids += [PAD] * pad; lab += [IGNORE] * pad
        xs.append(ids[:-1]); ys.append(lab[1:])
def sft_loss(model, x, y):                          # GPT M13: ignore_index=-1 -> jangan pakai forward(idx, targets)
    logits, _ = model(x)
    return F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1), ignore_index=IGNORE)
```
Keluaran nyata `python sft_ref.py` (dua varian, model dan seed sama):
```text
asisten_saja {'params_pre': 29312, 'params_post': 29408, 'pre_loss': 1.2804, 'truncated': 15,
  'eval_asst_loss_before': 5.6222, 'eval_asst_loss_after': 0.0775, 'em_before': 0.0, 'em_after': 0.84,
  'hist': [(0, 6.1072), (50, 0.6974), (100, 0.4303), (150, 0.3007), (200, 0.1961), (250, 0.0584), (299, 0.1252)]} 10.3 dtk
train_on_all {'params_pre': 29312, 'params_post': 29408, 'pre_loss': 1.2804, 'truncated': 15,
  'eval_asst_loss_before': 5.6222, 'eval_asst_loss_after': 0.2375, 'em_before': 0.0, 'em_after': 0.71,
  'hist': [(0, 6.4703), (50, 0.981), (100, 0.789), (150, 0.7254), (200, 0.5996), (250, 0.47), (299, 0.5322)]} 8.0 dtk
```
(`truncated` 15 = percakapan dua pasang terpanjang yang melebihi T + 1 = 33 token.) Uji asap acuan:
```text
LULUS test_render_and_mask
LULUS test_shifted_labels
LULUS test_resize_vocab
LULUS test_ignore_index_trap
LULUS test_assistant_loss_decreases
total 6.18 dtk
```
Bukti jebakan konvensi: `F.cross_entropy(torch.zeros(2,5), torch.tensor([1,-100]), ignore_index=-1)` → `IndexError: Target -100 is out of bounds.`

### 4.4 Inferensi CPU base vs chat `[dijalankan]`

```python
tok = AutoTokenizer.from_pretrained(model_id); model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.float32).eval()
text = prompt if model_id.endswith("135M") else tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True)
enc = tok(text, return_tensors="pt", add_special_tokens=False)
with torch.inference_mode():
    g = model.generate(**enc, max_new_tokens=64, do_sample=False, pad_token_id=tok.pad_token_id or tok.eos_token_id)
```
Waktu nyata (4 thread, prioritas rendah, berbagi mesin): base 20 prompt 88–113 detik, Instruct 20 prompt 83 detik; satu proses per konfigurasi agar ≤ 3 menit. `eos_token_id` base = 0 (`<|endoftext|>`), Instruct = 2 (`<|im_end|>`). Contoh keluaran ada di §7.4 dan sidecar.

### 4.5 Kartu fungsi `transformers.PreTrainedTokenizerBase.apply_chat_template` (transformers 5.27.1)

Signature:
```text
apply_chat_template(self, conversation: list[dict[str, str]] | list[list[dict[str, str]]], tools: list[dict | Callable] | None = None,
    documents: list[dict[str, str]] | None = None, chat_template: str | None = None, add_generation_prompt: bool = False,
    continue_final_message: bool | str = False, tokenize: bool = True, sanitize_control_tokens: bool | None = None,
    padding: bool | str | PaddingStrategy = False, truncation: bool = False, max_length: int | None = None,
    return_tensors: str | TensorType | None = None, return_dict: bool = True, return_assistant_tokens_mask: bool = False,
    tokenizer_kwargs: dict[str, Any] | None = None, **kwargs) -> str | list[int] | list[str] | list[list[int]] | BatchEncoding
```
| Parameter | Tipe | Default | Arti |
|---|---|---|---|
| `conversation` | list of dict / batch | — | pesan `role`/`content` (bisa juga `tool_calls`, `reasoning_content`, `thinking` bila template mengenalnya) |
| `tools` | list dict JSON Schema / callable | `None` | deklarasi tool; tanpa efek bila template tidak mendukung (diabaikan diam-diam, mis. SmolLM2) |
| `documents` | list dict | `None` | dokumen RAG ("title", "text") bila template mendukung |
| `chat_template` | str | `None` | Jinja pengganti (mis. template training trl) |
| `add_generation_prompt` | bool | `False` | tambahkan pembuka giliran asisten |
| `continue_final_message` | bool / str | `False` | pesan terakhir dibiarkan terbuka (prefill); str = nama field yang dilanjutkan; tidak boleh bersama `add_generation_prompt` |
| `tokenize` | bool | `True` | `False` → string |
| `sanitize_control_tokens` | bool / None | `None` → `tokenizer.sanitize_control_tokens` (False) | token kontrol di dalam pesan/tools/dokumen dikodekan sebagai teks biasa; hanya token yang ditulis template sendiri menjadi token kontrol |
| `padding`, `truncation`, `max_length` | — | `False`, `False`, `None` | seperti tokenizer biasa |
| `return_tensors` | `"pt"`/`"np"` | `None` | tipe tensor |
| `return_dict` | bool | **`True`** | → `BatchEncoding`; tanpa efek bila `tokenize=False` |
| `return_assistant_tokens_mask` | bool | `False` | tambahkan `assistant_masks`; **hanya** untuk template yang memakai `{% generation %}` |
| `tokenizer_kwargs` | dict | `None` | diteruskan ke tokenizer |
| `**kwargs` | — | — | variabel template (mis. `enable_thinking`, `reasoning_effort`, `model_identity`, `builtin_tools`) |

- Return: string (bila `tokenize=False`) atau `BatchEncoding` `{"input_ids", "attention_mask"[, "assistant_masks"]}`; dengan `return_tensors="pt"` bentuk `(1, T)` untuk satu percakapan.
- Jebakan: (1) kode lama menganggap hasilnya list id → pakai `**enc`; (2) template yang memakai `strftime_now` (gpt-oss, SmolLM3) bergantung tanggal; (3) `return_assistant_tokens_mask=True` pada template tanpa `{% generation %}` tidak memberi mask yang benar → pakai template training trl; (4) argumen yang tidak dikenal template diabaikan tanpa error; (5) template bisa melempar `TemplateError` (Qwen3.5 untuk system di tengah) atau membuang pesan diam-diam (gpt-oss).
- Metode terkait: `get_chat_template(chat_template=None, tools=None)`, `encode_message_with_chat_template(message, conversation_history=None, **kwargs)` ("not guaranteed to be perfect").
- Dokumentasi: https://huggingface.co/docs/transformers/main/en/chat_templating (dicek 24 Des 2026).

### 4.6 Kartu fungsi `trl.SFTTrainer` (trl 1.20.0)

Signature:
```text
SFTTrainer(model: str | PreTrainedModel | PeftModel, args: SFTConfig | TrainingArguments | None = None,
    data_collator: Callable | None = None, train_dataset: Dataset | IterableDataset | None = None,
    eval_dataset: Dataset | IterableDataset | DatasetDict | IterableDatasetDict | dict | None = None,
    processing_class: PreTrainedTokenizerBase | ProcessorMixin | None = None, compute_loss_func: Callable | None = None,
    compute_metrics: Callable | None = None, callbacks: list[TrainerCallback] | None = None,
    optimizers: tuple[Optimizer | None, LambdaLR | None] = (None, None),
    optimizer_cls_and_kwargs: tuple[type[Optimizer], dict] | None = None,
    preprocess_logits_for_metrics: Callable | None = None, quantization_config: BitsAndBytesConfig | None = None,
    peft_config: PeftConfig | None = None, formatting_func: Callable[[dict], str] | None = None)
```
| Parameter | Tipe | Default | Arti |
|---|---|---|---|
| `model` | str / model / PeftModel | — | ID repo (dimuat dengan `model_init_kwargs`) atau objek model |
| `args` | `SFTConfig` | `None` | konfigurasi (§4.7) |
| `data_collator` | callable | `None` → `DataCollatorForLanguageModeling` milik trl | pad `input_ids`, label pad −100, gabung mask |
| `train_dataset` / `eval_dataset` | `datasets.Dataset` | `None` | format teks (`text`), percakapan (`messages`), atau prompt–completion |
| `processing_class` | tokenizer / processor | `None` (dimuat dari `model`) | **pengganti `tokenizer=`** |
| `peft_config` | `PeftConfig` | `None` | LoRA dsb. (M23) |
| `formatting_func` | callable | `None` | ubah satu contoh menjadi string |
| lainnya | — | — | sama dengan `transformers.Trainer` |

- Perilaku penting (dibaca dari `trl/trainer/sft_trainer.py` terpasang): dengan `assistant_only_loss=True` dan dataset percakapan, trl memanggil `get_training_chat_template(..., require_prefix_preservation=False)` dan memakai template training ber-`{% generation %}`; bila token akhir giliran tidak masuk mask, trl memperingatkan "the model may not learn to stop"; ID token akhir giliran ditambahkan ke `generation_config.eos_token_id`; contoh yang seluruh labelnya −100 dibuang.
- Return `.train()`: `TrainOutput`; riwayat log di `trainer.state.log_history`.
- Jebakan: `tokenizer=` → `TypeError`; dataset bukan percakapan + `assistant_only_loss=True` → `ValueError`; model besar di CPU tidak praktis (smoke saja).
- Dokumentasi: https://huggingface.co/docs/trl/main/en/sft_trainer (tidak dibuka; isi diverifikasi dari paket terpasang).

### 4.7 Kartu fungsi `trl.SFTConfig` (trl 1.20.0)

Turunan `TrainingArguments` (135 field, 114 dari induk). Field khusus SFT dan default yang berbeda:
| Parameter | Tipe | Default | Arti |
|---|---|---|---|
| `learning_rate` | float | **2e-5** (induk 5e-5) | lr AdamW |
| `logging_steps` | float | **10** (induk 500) | interval log |
| `bf16` | bool / None | **None** (otomatis) | presisi campuran |
| `model_init_kwargs` | dict | `None` | argumen `from_pretrained` bila `model` string |
| `trust_remote_code` | bool | `False` | izinkan kode kustom dari Hub |
| `router_aux_loss_coef` | float | `None` | koefisien loss penyeimbang MoE |
| `chat_template_path` | str | `None` | tokenizer atau berkas Jinja sumber template |
| `dataset_text_field` | str | `"text"` | kolom teks untuk format standar |
| `dataset_kwargs` | dict | `None` | hanya `skip_prepare_dataset` |
| `dataset_num_proc` | int | `None` | proses praproses |
| `eos_token` | str | `None` → `processing_class.eos_token` | token akhir |
| `max_length` | int / None | **1024** | panjang maksimum (pengganti `max_seq_length`) |
| `truncation_mode` | str | `"keep_start"` | `"keep_end"` deprecated, dihapus di v2.0.0 |
| `shuffle_dataset` | bool | `False` | acak dataset |
| `packing` | bool | `False` | gabung sekuens ke blok `max_length` |
| `packing_strategy` | str | `"bfd"` | `"bfd"`, `"bfd_split"`, `"wrapped"` |
| `padding_free` | bool | `False` | tanpa padding (butuh FlashAttention 2/3) |
| `pad_to_multiple_of` | int / str | `"auto"` | pad kelipatan 128 hanya di perangkat tertentu |
| `eval_packing` | bool | `None` | ikut `packing` |
| `completion_only_loss` | bool / None | `None` | loss hanya pada completion (dataset prompt–completion); `None` = otomatis |
| `assistant_only_loss` | bool | `False` | loss hanya pada giliran asisten (dataset percakapan) |
| `loss_type` | str | `"nll"` | `"nll"` atau `"dft"` (Dynamic Fine-Tuning, arXiv 2508.05629); `"chunked_nll"` alias deprecated |
| `activation_offloading` | bool | `False` | pindahkan aktivasi ke CPU |
| `pad_token` | str | `None` | **deprecated**: set `tokenizer.pad_token` langsung |

- Perubahan nama yang terverifikasi di versi terpasang: `max_seq_length` tidak ada (`TypeError`); `DataCollatorForCompletionOnlyLM` tidak ada di `trl` maupun `trl.trainer`; `SFTTrainer(tokenizer=...)` tidak ada. MIGRATION.md v1.20.0: `packing="bfd-requeue"` → `"bfd_split"`. Versi persis saat `max_seq_length` dihapus tidak terverifikasi (§15).
- Dokumentasi: https://raw.githubusercontent.com/huggingface/trl/v1.20.0/MIGRATION.md (dicek).

### 4.8 Kartu fungsi `trl.clone_chat_template` (trl 1.20.0)

Signature:
```text
clone_chat_template(model: PreTrainedModel, tokenizer: PreTrainedTokenizerBase, source_tokenizer_path: str,
                    resize_to_multiple_of: int | None = 64) -> tuple[PreTrainedModel, PreTrainedTokenizerBase, list[int]]
```
| Parameter | Tipe | Default | Arti |
|---|---|---|---|
| `model` | PreTrainedModel | — | model yang diperbarui |
| `tokenizer` | tokenizer | — | tokenizer yang diperbarui |
| `source_tokenizer_path` | str | — | ID/path tokenizer sumber template |
| `resize_to_multiple_of` | int / None | `64` | bulatkan ukuran embedding ke kelipatan ini |

- Langkah (dibaca dari `trl/chat_template_utils.py`): salin `get_chat_template()` sumber; tambahkan semua `added_tokens_decoder` sumber yang belum ada; set `eos_token` sumber dan sinkronkan `config.eos_token_id` + `generation_config.eos_token_id`; `resize_token_embeddings(new_num_tokens=len(tokenizer.vocab), pad_to_multiple_of=64)`; tambahkan token dummy `<extra_id_N>` sampai vocab = ukuran embedding; `RuntimeError` bila tetap tidak cocok.
- Return: `(model, tokenizer, added_token_ids)`; `added_token_ids` termasuk token dummy.
- Jebakan: (1) pembulatan 64 menambah baris walau hanya 1 token baru (SmolLM2: +64 baris); (2) target dengan baris cadangan bisa **mengecil** karena ukuran baru dihitung dari `len(tokenizer.vocab)`; (3) baris baru belum bermakna sampai SFT; (4) contoh docstring memakai repo bergerbang (`meta-llama/Llama-3.2-1B`).

### Kartu tambahan dari kode modul (orchestrator, gelombang 4)

**`transformers.PreTrainedTokenizerBase.decode`**: `decode(self, token_ids: int | list[int] | list[list[int]] | np.ndarray | torch.Tensor, skip_special_tokens: bool = False, **kwargs) -> str | list[str]` (signature dicek di venv torch 2.16.0+cpu, transformers 5.27.1, Python 3.12.10; kartu ditambahkan orchestrator 25 Des 2026 setelah builder M22 memakainya). ID → teks. Dengan `skip_special_tokens=False`, token kontrol seperti `<|im_end|>` ikut tampil, sehingga terlihat apakah model berhenti di token yang benar.

**`torch.Generator`**: `torch.Generator(device='cpu')`; `Generator.manual_seed(seed) -> Generator` (docstring kelas kosong di inspect; perilaku dicek builder M22). State RNG terpisah dari RNG global; `manual_seed` mengembalikan generator itu sendiri, sehingga bisa dirangkai.

**`dataclasses.replace`**: `replace(obj, /, **changes)`. Salinan dataclass dengan field tertentu diganti. Dipakai `sft.resize_vocab` supaya preset `CONFIGS` yang dipakai bersama tidak ikut berubah.

## 5. Angka penting & praktik industri

### 5.1 Resep SFT bersumber

| Sumber | Model | Data | Epoch | lr | Batch / panjang | Catatan |
|---|---|---|---|---|---|---|
| InstructGPT (arXiv 2203.02155, 2022) | GPT-3 | ±13k prompt demonstrasi | 16 | cosine decay | — | residual dropout 0,2; overfit val loss sesudah 1 epoch, tetap dipilih via skor RM |
| Alpaca (blog CRFM, 13 Mar 2023) | LLaMA 7B | 52K sintetis | — | — | 8 × A100 80GB, 3 jam | < US$100 compute + < US$500 API |
| LIMA (arXiv 2305.11206, 2023) | LLaMa 65B | 1.000 | — | — | — | tanpa RL |
| Tulu 3 (arXiv 2411.15124, 2024) | Llama 3.1 8B / 70B | 939.344 prompt | 2 | 5e-6 / 2e-6 | efektif 128 / 4.096 | sum loss; skor naik terus dengan data lebih banyak |
| SmolLM2 (arXiv 2502.02737, 2025) | SmolLM2-1.7B | SmolTalk 1,1 juta | 2 | 3,0e-4 | 128 / 8.192 | lalu DPO UltraFeedback |
| trl 1.20.0 (default pustaka) | — | — | 3 (`num_train_epochs` induk) | 2e-5 | `max_length` 1024 | aturan praktis pustaka |

Catatan protokol: lr berbeda karena skala model, sum vs mean loss, dan ukuran batch; angka ini tidak bisa dibandingkan langsung.

### 5.2 Dampak detail template (bersumber)

- Tulu 3 Tabel 13 (Llama 3.0, campuran SFT antara): rata-rata skor 53,0 (Tulu, `\n` diganti eos) · 52,9 (Zephyr) · 52,8 (Tulu 3, tanpa `\n`) · 52,6 (template Tulu 2) · 51,6 (template Llama 3). Selisih 1,4 poin hanya karena format.
- trl 1.20.0 menyimpan 203 berkas di `trl/chat_templates/` (202 template Jinja + README), termasuk 10 revisi template Gemma 4 (`gemma4.jinja`, `gemma4_v2` … `gemma4_v10`) karena "Identity comparison is exact, so when a model repo changes its chat template, the new revision is stored next to the original". Template berubah sesudah rilis; pin revisi.

### 5.3 Angka mesin pembuat (24 Des 2026)

| Besaran | Nilai |
|---|---|
| Token `C3` (system+user+assistant) per template | SmolLM2 38 · Qwen3 40 · gpt-oss 94 · Gemma 4 31 · Phi-4-mini 23 · SmolLM3 68 · OLMo-2 38 · Qwen3.5 36 |
| Token prompt `C3` dengan generation prompt | SmolLM2 30 · Qwen3 28 · gpt-oss 85 · Gemma 4 24 · Phi-4-mini 16 · SmolLM3 60 · OLMo-2 31 · Qwen3.5 29 |
| Token dilatih `C3` (template training trl) | SmolLM2 8 · Qwen3 12 (termasuk blok `<think>` kosong) · gpt-oss 9 · Gemma 4 7 · Phi-4-mini 7 · SmolLM3 8 · Qwen3.5 7 · OLMo-2: tidak didukung |
| Percakapan 2 pasang ("Halo!" + "Berapa 2 + 3?") total / dilatih | SmolLM2 75/25 · Qwen3 57/30 · gpt-oss 107/24 · Gemma 4 48/20 · Phi-4-mini 35/19 · SmolLM3 289/22 (system bawaan mode `/think` panjang) · Qwen3.5 56/21 |
| Perubahan bobot SmolLM2 base → Instruct | 8,58% global; 2,33% elemen identik |
| Smoke SFT Bahasa Mini | 10,3 dtk; loss asisten 5,62 → 0,078; EM 0 → 84% |

### 5.4 Fine-tuning di industri (singkat; rinciannya M23)
- Praktik terbuka 2026: trl + peft, atau pembungkus seperti unsloth dan axolotl (pramuka S3, belum dibuka ulang di riset ini). API vendor besar semakin menutup fine-tuning mandiri; status dan tanggalnya milik M23.
- Aturan praktis: SFT memakai lr jauh lebih kecil daripada pretraining model yang sama, 1–3 epoch, dan selalu menyertakan token akhir giliran dalam loss (trl memperingatkannya).

## 6. Perkembangan terbaru 2025–2026

| Tanggal | Peristiwa | Sumber primer | Mengapa penting |
|---|---|---|---|
| 2025-04-27 | Qwen3 (repo `Qwen/Qwen3-0.6B` dibuat): template ChatML + `<think>` + tool JSON, `enable_thinking`, thinking lama dibuang | HF API + `tokenizer_config.json` | template hybrid thinking pertama yang dipakai luas |
| 2025-07-08 | SmolLM3-3B: `/think`, `/no_think`, `/system_override`; tanggal di system prompt; sejak 15 Des 2026 `{% generation %}` di luar generation prompt | riwayat commit repo | template resmi yang sudah membawa penanda mask |
| 2025-08-04 | gpt-oss (repo `openai/gpt-oss-20b` dibuat) + format Harmony (channel analysis/commentary/final, peran developer) | HF API; README `openai/harmony`; arXiv 2508.10925 | channel thinking dan tool dalam satu format |
| 2026-01-26 | transformers 5.0.0: `apply_chat_template` → `BatchEncoding` | PyPI + MIGRATION_GUIDE_V5 (R00) | memecah kode lama |
| 2026-02-05 | Claude Opus 4.6 tidak menerima prefill pesan asisten | release notes Anthropic | awal hilangnya prefill di API frontier |
| 2026-03-02 | Gemma 4 (repo E2B-it): token kontrol baru `<|turn>`, `<|channel>`, `<|tool_call>`, `<|"|>`; template direvisi (komentar "Published: 2026-07-09") | HF + dokumentasi Gemma | format Gemma 1–3 `<start_of_turn>` ditinggalkan |
| 2026-03-30 | trl 1.0.0 | PyPI (R00) | API post-training stabil |
| 2026-04-22 | DeepSeek-V4: encoder Python `encoding_dsv4.py` + vektor uji, tanpa Jinja | repo HF | template sebagai kode |
| 2026-05-28 | Anthropic: pesan system di tengah percakapan (Opus 4.8) | release notes | operator bisa menambah instruksi tanpa membatalkan cache |
| 2026-06-09 | Fable 5 / Mythos 5: prefill dan budget manual ditolak | release notes | — |
| 2026-10-07 | Haiku 5.5: prefill bisa 400 | release notes | tier termurah ikut |
| 2026-12-03 | Qwen4-35B-A3B: `encoding_qwen4.py` (segmen `allow_special`/`trainable`, label −100), Jinja hanya "compat", `preserve_thinking=True` | repo HF | label mask dan anti-injeksi di level encoder |
| 2026-12-09 | trl 1.20.0 (versi terpasang) memuat 202 template Jinja (+ README), penggantian otomatis template training, peringatan token akhir giliran, `loss_type="dft"`; versi pengenalan tiap fitur tidak dicek | paket terpasang | SFT asisten-saja jadi satu flag |
| 2026-12-11 | transformers 5.27.1 (versi terpasang) punya `sanitize_control_tokens` di `apply_chat_template`; versi pengenalannya tidak dicek | signature terpasang | pertahanan injeksi token kontrol |

## 7. Spesifikasi lab interaktif

Semua angka di bawah dihitung dengan Python di mesin pembuat (24 Des 2026) dan disimpan di sidecar `research/data/R22-instruction-tuning.json`. Lab berjalan di `file://`: renderer template ditulis ulang sebagai fungsi JavaScript murni per keluarga template, **bukan** mesin Jinja; paritasnya dijaga dengan vektor uji.

### 7.1 `lab-perender-template` — Perender Template Chat (2D, aset nyata)

**Tujuan & yang harus disadari.** Pembaca menyunting daftar pesan, memilih template model nyata, dan melihat string hasil render serta token berwarna per peran. "Percakapan" hanyalah satu sekuens token dengan penanda; model tetap memprediksi token berikutnya.

**Data.** Aset `template-chat` (builder M22) berisi, untuk 6 template (SmolLM2-135M-Instruct, Qwen3-0.6B, gpt-oss-20b, gemma-4-E2B-it, Phi-4-mini-instruct, OLMo-2-1124-7B-Instruct) + DeepSeek-V4 (string dari vektor uji resmi `encoding/tests`): repo, revisi (sha), lisensi, potongan teks Jinja asli untuk ditampilkan, daftar special token + ID (§3.2), dan **render praterhitung** untuk 6 percakapan preset (`C3`, `CMULTI`, `CTHINK`, `CTOOL`, `CMIDSYS`, `CPREFILL`): string penuh, string dengan generation prompt, `input_ids`, string token, peran per token. Ukuran perkiraan < 300 KB.

**Algoritma.**
```text
render_<keluarga>(messages, {addGen, contFinal, tools, thinking}) -> segments[]   # {text, role, special}
  smollm2:  bila messages[0].role != system: segmen system bawaan
            tiap pesan: [<|im_start|>(special), role+"\n"(role), content(role), <|im_end|>(special), "\n"]
            addGen: [<|im_start|>, "assistant\n"]
  qwen3:    seperti ChatML; asisten terakhir sesudah user terakhir diberi "<think>\n"+reasoning+"\n</think>\n\n";
            tool: blok system "# Tools ... <tools>{json}</tools> ...", panggilan <tool_call>{json}</tool_call>, hasil user <tool_response>
  gptoss:   system tetap (tanggal DIBEKUKAN 2026-12-24 dan diberi label), system/developer pertama -> developer "# Instructions\n\n"+isi+"\n\n";
            asisten: <|start|>assistant<|channel|>final<|message|>isi + (<|return|> bila terakhir & !addGen, else <|end|>);
            system di tengah: DIBUANG (tampilkan peringatan merah "hilang tanpa pesan")
  gemma4:   <bos>; system -> <|turn>system\n...<turn|>\n; assistant -> role "model"; thinking -> <|channel>thought\n...\n<channel|>
  phi4mini: <|role|>isi<|end|>; addGen -> <|assistant|>, selain itu tambah <|endoftext|>
  olmo2:    <|endoftext|> + "<|user|>\n" sebagai TEKS (5 token, tampilkan sebagai teks biasa, bukan chip special)
tokens = presetCocok ? asset.ids : approxTokenize(segments)
  approxTokenize: special -> 1 token; teks -> TXT.tok (o200k) ; label "perkiraan, tokenizer asli berbeda" (eksak hanya untuk gpt-oss karena vocab gpt-oss = o200k_base, FACTS)
```
**Kontrol.** Daftar pesan (tambah/hapus; peran system/user/assistant/tool; isi teks; field opsional "thinking" dan "tool call"); pilihan template (6 + DeepSeek-V4 hanya preset); sakelar `add_generation_prompt`, `continue_final_message`, `enable_thinking` (Qwen3, Gemma 4); tombol preset (6 percakapan); sakelar "tampilkan string mentah / chip token".

**Visual.** Kiri: editor pesan. Kanan atas: string hasil render dengan `\n` ditampilkan sebagai ↵. Kanan bawah: chip token berwarna per peran (system abu, user biru, asisten hijau, thinking ungu, tool jingga, special token bergaris tebal). Readout: jumlah token, jumlah special token, jumlah token "disuntik template" (tidak berasal dari pesan pengguna). Peringatan kuning/merah untuk perilaku diam-diam (system bawaan disisipkan, pesan dibuang, error template).

**Vektor uji** (render harus identik byte demi byte dengan string di sidecar):
1. SmolLM2, `C3` penuh → string 149 karakter (§2.2), 38 token, ID `[1, 9690, 198, 58, 912, …, 30, 2, 198]`.
2. SmolLM2, `C3[:2]`, `add_generation_prompt=True` → 122 karakter, berakhir `<|im_start|>assistant\n`, 30 token.
3. SmolLM2, `CMULTI` (tanpa system) → diawali `<|im_start|>system\nYou are a helpful AI assistant named SmolLM, trained by Hugging Face<|im_end|>\n`; 75 token.
4. gpt-oss, `C3` penuh → 94 token; memuat `<|start|>developer<|message|># Instructions\n\nJawab singkat.\n\n<|end|>` dan berakhir `<|channel|>final<|message|>Merah dan putih.<|return|>`.
5. Gemma 4, `C3` penuh → `<bos><|turn>system\nJawab singkat.<turn|>\n<|turn>user\nApa warna bendera Indonesia?<turn|>\n<|turn>model\nMerah dan putih.<turn|>\n` (31 token).
6. `CMIDSYS`: Qwen3.5 → error "System message must be at the beginning."; gpt-oss → string tanpa "Mulai sekarang jawab dalam bahasa Inggris."; SmolLM2 → blok `<|im_start|>system\nMulai sekarang…<|im_end|>` di tengah.

**Kasus tepi.** Isi kosong (SmolLM2 merender `<|im_start|>assistant\n<|im_end|>\n` untuk asisten dengan `tool_calls` saja); `add_generation_prompt` dan `continue_final_message` aktif bersamaan → tampilkan error seperti HF ("Cannot be used at the same time"); peran `tool` di template tanpa dukungan tool; teks pengguna yang memuat string `<|im_end|>` (tampilkan dua kemungkinan: dikodekan sebagai special token vs teks bila `sanitize_control_tokens`).

### 7.2 `lab-aliran-percakapan-3d` — Percakapan sebagai Aliran Token (3D)

**Tujuan & yang harus disadari.** Tiap giliran menambah segmen pada pita token; seluruh riwayat dikirim ulang setiap giliran dan model tidak mengingat apa pun di luar itu. Bagian awalan yang identik bisa diambil dari cache; template yang membuang thinking lama mematahkan awalan itu.

**Data.** Dua rekaman nyata (sidecar `aliran`) + model sintetis untuk giliran tambahan.
```text
SmolLM2 (prefix-preserving):  giliran 1: kirim 24, cache 0,  baru 24, jawaban 14
                              giliran 2: kirim 56, cache 38, baru 18, jawaban 9
                              giliran 3: kirim 84, cache 65, baru 19, jawaban 10
Qwen3 (thinking lama dibuang): giliran 1: kirim 22, cache 0,  baru 22, jawaban 21 (termasuk thinking)
                              giliran 2: kirim 50, cache 22, baru 28, jawaban 22
                              giliran 3: kirim 75, cache 50, baru 25, jawaban 23
```
**Algoritma (mode sintetis).** Panjang tiap segmen diatur pembaca: system \(S\), user \(U_k\), thinking \(H_k\), tool \(L_k\), jawaban \(A_k\), overhead penanda \(o\) per pesan.
```text
R_1 = S + o + U_1 + o_gen
R_k = R_{k-1} + (H_{k-1} if keepThinking else 0) + A_{k-1} + o + U_k + o_gen     # yang dikirim pada giliran k
cache_k = keepThinking ? R_{k-1} + H_{k-1} + A_{k-1} : R_{k-1}                  # awalan identik dengan isi KV cache
baru_k  = R_k - cache_k
total_kirim(N) = Σ_k R_k  (tumbuh kuadratik terhadap N bila panjang per giliran tetap)
```
Contoh hitung: \(S=10, U=A=10, o=3, o_{gen}=3\), tanpa thinking: \(R_1=26, R_2=52, R_3=78\); total 3 giliran 156; total 10 giliran \(=26\cdot\frac{10\cdot 11}{2}=1.430\).

**Kontrol.** Tambah giliran; panjang segmen per peran (slider 0–200); sakelar "simpan thinking lama"; sakelar "pakai cache awalan"; pilihan rekaman nyata (SmolLM2/Qwen3) vs sintetis.

**Visual.** `V3.lanes(tracks)`: lima jalur paralel (system, user, thinking, tool, asisten) sepanjang sumbu token; tiap giliran adalah satu "lintasan" pita yang tumbuh. Animasi `v.flow`: paket berjalan dari awal pita sampai akhir setiap giliran (pengiriman ulang). Bagian awalan yang bisa diambil dari cache diberi kubah transparan hijau; bagian yang diproses ulang merah muda. Grafik kecil 2D: \(R_k\) dan total kumulatif per giliran.

**Vektor uji.**
1. Rekaman SmolLM2, giliran 3 → kirim 84, cache 65, baru 19.
2. Rekaman Qwen3, giliran 2 → kirim 50, cache 22, baru 28 (jawaban + thinking giliran 1 tidak bisa dipakai ulang).
3. Sintetis \(S=10,U=A=10,o=3,o_{gen}=3\), tanpa thinking, 3 giliran → \(R=[26,52,78]\), total 156.
4. Sintetis sama, 10 giliran → total 1.430.
5. Sintetis dengan \(H=20\), keepThinking=false, giliran 2 → \(R_2 = 52\), cache 26, baru 26 (jawaban giliran 1 diproses ulang); keepThinking=true → \(R_2=72\), cache 56, baru 16.

**Kasus tepi.** Riwayat melebihi context window (tandai potong kiri; tautan M27); system prompt diubah di tengah → seluruh cache batal (tautan pesan system di tengah, §2.7).

### 7.3 `lab-loss-mask` — Token Mana yang Dilatih (2D)

**Tujuan & yang harus disadari.** Melihat persis token yang menyumbang loss, efek pergeseran satu posisi, dan porsi token berlabel; token akhir giliran ikut dilatih.

**Data.** (1) Bahasa Mini: `TXT.mini.qa(n, seed)` dihitung di browser (spesifikasi persis di bawah, kembar `project/llm_mini/chat_template.py`). (2) Preset nyata praterhitung: `C3` dan lima percakapan Indonesia dengan tokenizer SmolLM2 (sidecar `porsi`).

**Spesifikasi format percakapan Bahasa Mini v1 (Deliverable 8).**
- Token baru (ditambahkan di akhir vocab 88): `<|user|>`=88, `<|asisten|>`=89, `<|akhir|>`=90 → vocab 91.
- Render: per pasang `[<|user|>] + kata pertanyaan + [<|asisten|>] + kata jawaban + [<|akhir|>]`; percakapan = 1 atau 2 pasang; tanpa `<s>`/`</s>` di dalam percakapan. Mask = 1 pada kata jawaban dan `<|akhir|>`; 0 pada `<|user|>`, pertanyaan, `<|asisten|>`.
- `qa(n, seed)`: `r = mulberry32(seed)`; untuk tiap percakapan: `k = 2 if u < 0.3 else 1` (satu `uniform`), lalu k kali `tanya_jawab`. Satu `uniform` per pilihan; seragam = `opts[floor(u·n)]`; berbobot = kumulatif.
```text
jenis ~ [A 0.20, B 0.15, C 0.15, D 0.15, E 0.15, F 0.20]
A (salin konteks, T4):  n~NAMA(8), b~BENDA(8):  "n membeli b . siapa yang membeli b ?"  ->  "n ."
B (dunia, hewan):       n~NAMA_DUNIA(6):        "hewan n apa ?"                       ->  "hewan n adalah HEWAN[n] ."
C (dunia, tempat):      n~NAMA_DUNIA(6):        "n tinggal di mana ?"                 ->  "n tinggal di TEMPAT[n] ."
D (dunia, warna):       n~NAMA_DUNIA(6):        "HEWAN[n] n berwarna apa ?"           ->  "HEWAN[n] n berwarna WARNA[n] ."
E (aturan, T6):         (a,b)~PAIRS(55):        "A tambah B sama dengan apa ?"         ->  "A tambah B sama dengan A+B ."
F (salin objek, T1):    v~[makan, membaca, membeli, membuka, melihat], n~NAMA(8), o~OBJ[v] (multiset):
                                                "n v o . n v apa ?"                    ->  "n v o ."
```
Tabel dunia dan RNG = FOUNDATION-SPEC §4 (WORLD_SEED 1948). `rina` dan `joko` hanya muncul di A dan F (jawaban dari konteks); pertanyaan dunia tentang mereka sengaja tidak dibuat (dipakai M30 untuk menguji halusinasi).

**Algoritma lab.**
```text
conv = qa(1, seed)[0];  ids, roles, mask = render_mini(conv)
if mode == "semua": mask = 1 untuk semua posisi
targets = posisi 1..n-1 ; dilatih = { t : mask[t] == 1 }   # posisi 0 tidak pernah jadi target
porsi = |dilatih| / (n - 1)
tampilkan panah dari token t-1 ke label t untuk t terpilih
dataset: ulangi untuk qa(N, seed), porsi_total = Σ|dilatih| / Σ(n-1)
```
**Kontrol.** Seed (0–9999), jumlah percakapan dataset (10–2000), tombol "hanya asisten" vs "latih pada semua", sakelar "sertakan token akhir giliran" (untuk memperlihatkan kesalahan: bila dimatikan, tampilkan peringatan "model tidak belajar berhenti"), pilihan preset nyata (SmolLM2).

**Visual.** Baris token berwarna peran; token berlabel diberi garis bawah tebal dan angka label; token −100 berwarna pudar dengan teks "−100"; baris kedua menampilkan label tergeser. Readout: jumlah token, jumlah target, jumlah dilatih, porsi (%), porsi dataset.

**Vektor uji.**
1. `qa(5, 22)[2]` → `<|user|> budi membeli bola . siapa yang membeli bola ? <|asisten|> budi . <|akhir|>`; ids `[88, 4, 55, 19, 2, 85, 68, 55, 19, 3, 89, 4, 2, 90]`; mask `[0×11, 1, 1, 1]`; porsi 3/13 = 23,1%.
2. `qa(5, 22)[0]` → `<|user|> hewan sari apa ? <|asisten|> hewan sari adalah kambing . <|akhir|>`; ids `[88, 81, 5, 86, 3, 89, 81, 5, 78, 17, 2, 90]`; porsi 6/11 = 54,5%.
3. `qa(5, 22)[4]` → `<|user|> empat tambah dua sama dengan apa ? <|asisten|> empat tambah dua sama dengan enam . <|akhir|>`; 17 token; porsi 8/16 = 50%.
4. `qa(1000, 7)` → 17.319 target; asisten 7.148 (41,27%); mode "semua" 100%.
5. Preset SmolLM2 `C3` → 38 token, dilatih indeks 30–37, porsi 8/37 = 21,6%.
6. Lima percakapan Indonesia SmolLM2 → 99/358 = 27,65%; per contoh 17,4%, 5,9%, 57,1%, 15,2%, 30,4%.

**Kasus tepi.** Percakapan dua pasang (giliran user kedua tetap −100); mode "semua" tetap tidak melatih posisi 0; sakelar token akhir dimatikan → porsi turun 1 token per pasang.

### 7.4 `lab-base-vs-chat` — Base Model vs Chat Model (2D, aset nyata)

**Tujuan & yang harus disadari.** Prompt yang sama ke base dan Instruct; arsitektur dan hampir semua bobot sama, yang berubah adalah kebiasaan hasil fine-tuning.

**Data (aset `base-vs-chat`, sidecar `base_vs_chat`).** Pasangan model: `HuggingFaceTB/SmolLM2-135M` (rev `93efa2f`) dan `HuggingFaceTB/SmolLM2-135M-Instruct` (rev `12fd25f`), keduanya Apache-2.0, 134.515.008 parameter, `model.safetensors` 269.060.552 byte. 20 prompt buatan sendiri (10 Inggris, 10 Indonesia). Inferensi CPU greedy (`do_sample=False`), `max_new_tokens=64`, fp32. Base menerima prompt mentah; Instruct menerima template resmi + `add_generation_prompt=True` (system bawaan SmolLM disisipkan otomatis). Kolom opsional ketiga: base dengan string ChatML yang sama. Ditambah statistik bobot (§2.1).

**Algoritma lab.** Tampilkan tabel prompt; klik → tiga kartu berdampingan (base mentah, Instruct, opsional base+ChatML) dengan teks keluaran, jumlah token baru, lencana "berhenti sendiri" atau "terpotong 64". Filter bahasa. Panel bawah: config kedua model (identik, diberi tanda =) dan histogram perubahan relatif per tensor (272 batang; skala log).

**Kontrol.** Daftar prompt; sakelar kolom ketiga; filter bahasa; sakelar "tampilkan token kontrol".

**Visual.** Tiga kartu; penanda warna untuk `<|im_end|>` (hijau) dan `<|endoftext|>` (abu); histogram 2D.

**Vektor uji** (string persis di sidecar):
1. Prompt "What is the capital of France?" → base: "\n\nThe capital of France is Paris.\n\nWhat is the capital of France?\n\nThe capital o…" (64 token, tidak berhenti); Instruct: "The capital of France is Paris.<|im_end|>" (8 token, berhenti).
2. "Hi! How are you today?" → base mengulang "I'm fine." sampai 64 token; Instruct: "I'm doing great! How can I help you today?<|im_end|>" (13 token).
3. "Terjemahkan 'terima kasih' ke dalam bahasa Inggris." → base: "\n\nTidak ada komentar:\n\nPoskan Komentar<|endoftext|>" (20 token, berhenti).
4. "Apa ibu kota Jepang?" → Instruct: "Apa ibu kota Jepang?<|im_end|>" (11 token): Instruct 135M gagal pada bahasa Indonesia; tampilkan apa adanya.
5. Ringkasan: base berhenti sendiri 2/20, Instruct 9/20, base+ChatML 0/20; rata-rata token baru 59,6 / 49,4 / 64,0.
6. Statistik bobot: relatif global 0,0858; elemen identik 2,327%; terbesar `model.layers.0.self_attn.v_proj.weight` 0,328.

**Kasus tepi.** Keluaran berisi karakter aneh (base+ChatML menghasilkan potongan seperti "pite", "LEGATO"): tampilkan apa adanya dengan catatan "base tidak dilatih pada format ini"; keluaran mengandung baris baru panjang → batasi tinggi kartu.

### 7.5 `lab-template-salah` — Akibat Template yang Salah (2D, aset nyata)

**Tujuan & yang harus disadari.** Model yang sama dengan template benar, tanpa generation prompt, template model lain, dan tanpa template; template yang salah menurunkan kualitas tanpa pesan error.

**Data (sidecar `template_salah`).** SmolLM2-135M-Instruct, 10 prompt (subset indeks 0, 1, 2, 7, 10, 12, 13, 16, 17, 18 dari daftar `base_vs_chat`), greedy 64 token. Varian: (a) **benar**: template resmi + generation prompt; (b) **tanpa generation prompt**: template resmi, `add_generation_prompt=False`; (c) **template Gemma 4**: `"<bos><|turn>user\n" + p + "<turn|>\n<|turn>model\n"` (penanda itu bukan token SmolLM2, jadi menjadi teks biasa); (d) **teks mentah**: prompt tanpa template.

**Algoritma lab.** Pilih prompt → empat kartu; skor sederhana per varian: berhenti sendiri (ya/tidak), panjang, "mengulang penanda" (regex `<\|turn>` atau `<\|im_start\|>` di keluaran). Ringkasan 10 prompt sebagai batang.

**Kontrol.** Pilih prompt; sakelar tampilkan string input persis yang dikirim ke model (agar pembaca melihat perbedaan template).

**Visual.** Empat kartu 2 × 2; ringkasan batang "berhenti sendiri" per varian.

**Vektor uji.**
1. "What is the capital of France?": (a) "The capital of France is Paris.<|im_end|>" (8 token); (b) "<|im_start|>assistant\nThe capital of France is Paris.<|im_end|>" (12 token: model menulis sendiri pembuka giliran); (c) "<|turn>city\n<|turn>country\n<|turn>language\n…" (64 token, tidak berhenti); (d) "<|im_end|>" (1 token: jawaban kosong).
2. "Give me three tips for staying healthy.": (d) "<|im_end|>" (jawaban kosong); (c) "<|turn>user\n<|turn>turn\n<|turn>turn…".
3. Ringkasan berhenti sendiri: (a) 5/10, (b) 4/10, (c) 0/10, (d) 3/10 tetapi ketiganya jawaban kosong; rata-rata token baru (a) 49,2 (b) 50,8 (c) 64,0 (d) 45,1.
4. "Halo! Apa kabar?": (a) dan (b) mengulang "Apa kabar? (Hello!)" — kegagalan model kecil, bukan template.

**Kasus tepi.** Varian (b) tampak "berhasil" pada model ini karena model menulis sendiri `<|im_start|>assistant\n`; halaman harus menjelaskan bahwa aplikasi lalu menampilkan penanda itu ke pengguna dan parser bisa gagal. Varian (c) di model lain bisa berbeda; ini satu pasangan model saja.

## 8. Spesifikasi gambar, diagram & storyboard video

Semua gambar digambar ulang sebagai SVG sendiri; angka dari §2 dan sidecar. Palet peran konsisten dengan `lab-perender-template`: system abu, user biru, asisten hijau, thinking ungu, tool jingga, special token bergaris tebal.

**G1 — Dari daftar pesan ke string ke token.** Tiga kolom berpanah. Kolom 1 "daftar pesan" (JSON tiga objek `C3`). Kolom 2 "string hasil render (template SmolLM2)" dengan segmen berwarna dan `\n` sebagai ↵; label "149 karakter". Kolom 3 "38 token" sebagai chip; `<|im_start|>` (id 1) dan `<|im_end|>` (id 2) bergaris tebal; tanda kurung di bawah 30 chip pertama "prompt (add_generation_prompt) = 30 token". Panah akhir ke kotak "model: p(token berikutnya | semua token sebelumnya)". Catatan kecil: "template = fungsi Jinja di tokenizer_config.json / chat_template.jinja". Sumber: template resmi SmolLM2-135M-Instruct rev 12fd25f.

**G2 — Anatomi satu giliran pada empat template.** Empat baris horizontal, masing-masing satu pasang user → asisten untuk "Apa warna bendera Indonesia?" / "Merah dan putih.": (1) ChatML (SmolLM2, Qwen): `<|im_start|>` `user` `↵` isi `<|im_end|>` `↵` `<|im_start|>` `assistant` `↵` isi `<|im_end|>`; (2) Harmony (gpt-oss): `<|start|>` `user` `<|message|>` isi `<|end|>` `<|start|>` `assistant` `<|channel|>` `final` `<|message|>` isi `<|return|>`; (3) Gemma 4: `<|turn>` `user` `↵` isi `<turn|>` `↵` `<|turn>` `model` `↵` isi `<turn|>`; (4) Phi-4-mini: `<|user|>` isi `<|end|>` `<|assistant|>` isi `<|end|>`. Kolom label di kanan: "penanda peran", "akhir giliran", "akhir generasi". Inset kecil OLMo-2: `<|user|>` dipecah menjadi 5 chip biasa `<` `|` `user` `|` `>` dengan label "bukan special token". Angka ID di bawah chip (§3.2). Sumber: template resmi masing-masing repo, 24 Des 2026.

**G3 — Label mask pada contoh training.** Satu baris 38 chip `C3`; di bawahnya baris label: 30 kotak "−100" pudar lalu 8 kotak hijau berisi ID (31180, 1287, 46016, 1830, 7402, 30, 2, 198). Panah miring dari token \(t\) ke label \(t+1\) untuk tiga contoh (pergeseran). Kotak `<|im_end|>` diberi bintang "wajib dilatih: model belajar berhenti". Readout: "target 37, dilatih 8 (21,6%)". Panel kecil kanan: versi Bahasa Mini 14 token, 3 dilatih. Diadaptasi dari konsep `return_assistant_tokens_mask` (dokumentasi HF) dan template training trl.

**G4 — Alur SFT dibanding pretraining.** Dua pipa sejajar dengan kotak yang sama diberi warna sama. Pretraining: korpus web → aliran token `… </s> …` → label = semua token → model → CE → AdamW. SFT: percakapan → template + special token → token → label −100 di luar asisten → **model yang sama** → **CE yang sama** (ignore_index) → AdamW (lr lebih kecil, 1–3 epoch). Kotak "berbeda" disorot: data, format, label, lr; kotak "sama": arsitektur, loss, optimizer, loop. Pita bawah angka bersumber: InstructGPT ±13k contoh / 16 epoch; Tulu 3 939.344 prompt / 2 epoch / lr 5e-6; SmolLM2 1,1 juta / 2 epoch / lr 3e-4; trl default lr 2e-5.

**G5 — Sumber data instruksi dan risikonya.** Tiga kolom sumber: **manusia** (InstructGPT ±40 kontraktor, ±13k prompt; OASST Apache-2.0; Dolly CC BY-SA 3.0), **sintetis** (Self-Instruct; Alpaca 175 benih → 52K, < US$600; Magpie), **distilasi** (SmolTalk2 memuat subset dari Qwen3-32B; Alpaca dari text-davinci-003). Di bawahnya lima ikon risiko dengan sumber: lisensi/ketentuan vendor (Alpaca non-komersial), kontaminasi benchmark (Tulu 3 dekontaminasi), imitasi gaya tanpa kemampuan (Gudibande dkk. 2023), halusinasi dari fakta baru (Gekhman dkk. 2024), keragaman menyempit. Kotak pojok "Indonesia": Aya (ind/jav/sun/msa, Apache-2.0), Cendol (Apache-2.0).

**G6 — Channel thinking dan blok tool di dalam sekuens.** Dua pita token panjang. Pita atas Harmony (gpt-oss) untuk `CTOOL`: `system` (disuntik template, tanggal) → `developer` (# Tools, namespace functions) → `user` → `assistant` `to=functions.cek_cuaca` `commentary json` `{"kota": "Bandung"}` `<|call|>` → `functions.cek_cuaca` `to=assistant` hasil → `assistant` `final` jawaban `<|return|>`. Pita bawah Qwen3: `system` (# Tools … `<tools>`) → `user` → `assistant` `<tool_call>{…}</tool_call>` → `user` `<tool_response>…</tool_response>` → `assistant` `<think>\n\n</think>\n\n` jawaban. Tanda: segmen hijau = dilatih; segmen thinking giliran lama dicoret dengan label "dibuang saat giliran berikutnya" (Qwen3, gpt-oss) vs "dipertahankan" (Qwen4). Sumber: template resmi, 24 Des 2026.

**Storyboard video.** Spesifikasi modul tidak mencantumkan kandidat video (`"videos": []`), sehingga tidak ada storyboard. Video luar yang terverifikasi di §12.

## 9. Kesalahan umum, miskonsepsi & tips debugging

| Gejala | Penyebab | Perbaikan |
|---|---|---|
| Model fine-tune tidak pernah berhenti, terus menulis giliran user palsu | token akhir giliran (`<|im_end|>`) tidak masuk label, atau `eos_token_id` generasi tidak memuatnya | masukkan token akhir ke mask; trl memperingatkan dan menambah ID ke `generation_config.eos_token_id` |
| `IndexError: Target -100 is out of bounds.` | label −100 dikirim ke loss dengan `ignore_index=-1` (mis. `GPT.forward` M13) | hitung CE sendiri dengan `ignore_index=-100` |
| Kode generate lama error atau token aneh | `apply_chat_template` v5 mengembalikan `BatchEncoding` | `model.generate(**enc)` |
| Kualitas turun tanpa error setelah ganti model | template model lain dipakai (lab-template-salah) | selalu `tok.apply_chat_template` dari tokenizer model yang sama; pin revisi |
| Prompt cache tidak pernah kena | template menyisipkan tanggal (`strftime_now`) atau thinking lama dibuang sehingga awalan berubah | bekukan variabel template, pilih template yang prefix-preserving |
| Instruksi system kedua "diabaikan" | template membuangnya (gpt-oss, SmolLM3) | render dan baca stringnya; gunakan fitur API yang resmi untuk pesan system di tengah |
| `TemplateError: System message must be at the beginning.` | template Qwen3.5 menolak system di tengah | pindahkan ke awal atau ubah menjadi teks user |
| `return_assistant_tokens_mask` memberi mask semua nol/salah | template tanpa `{% generation %}` | pakai template training trl (`get_training_chat_template`) atau tulis mask manual |
| `TypeError: … unexpected keyword argument 'max_seq_length'` | nama lama trl | `max_length` |
| `TypeError` pada `SFTTrainer(tokenizer=…)` | argumen lama | `processing_class=` |
| Embedding mengecil setelah menambah token | `resize_token_embeddings(len(tokenizer))` pada model berbaris cadangan | bandingkan `len(tokenizer)` vs `config.vocab_size` dulu |
| Ukuran embedding naik 64 baris walau hanya 1 token | `pad_to_multiple_of=64` / `clone_chat_template` | wajar; jelaskan |
| Tool tidak pernah dipanggil | template tidak mendukung `tools=` (SmolLM2) atau membaca tool dari tempat lain (Phi-4-mini) | `trl.supports_tool_calling(tok)`; baca string hasil render |
| Thinking hilang dari riwayat | template sengaja membuangnya | wajar; pilih `preserve_thinking` bila model mendukung |

Miskonsepsi wajib (ringkasan untuk kotak "Mitos vs fakta"):
1. "Chat model punya arsitektur khusus percakapan." → config identik, bobot bergeser 8,6% (§2.1).
2. "System prompt adalah saluran terpisah yang tidak bisa ditimpa." → token biasa di awal; prioritas hasil training (§2.7).
3. "Semua model memakai format chat yang sama." → enam format berbeda (G2), perilaku berbeda untuk system di tengah, thinking, tool.
4. "Fine-tuning menambah pengetahuan fakta dengan andal." → Gekhman dkk. 2024; LIMA; Bahasa Mini: SFT hanya mengajarkan format tanya–jawab atas fakta yang sudah ada di pretraining (pertanyaan tentang `rina`/`joko` tidak punya jawaban benar).
5. Tambahan: "Mask berarti model tidak membaca pertanyaan." → attention tetap melihat semuanya.

Tips debugging (aturan praktis): (1) cetak string hasil render dan token sebelum training; (2) cetak satu batch dari collator dan pastikan token terlatih = isi asisten + token akhir; (3) loss awal SFT sekitar loss model dasar pada teks serupa, bukan \(\ln V\) (kecuali model acak); (4) setelah training, uji generasi dengan template yang sama persis.

## 10. Bank soal kuis

1. Percakapan `C3` dirender template SmolLM2 menjadi 38 token; label mask asisten berisi 8 token. Berapa porsi suku loss yang berasal dari asisten?
   - Opsi: (0) 8/38 = 21,1% · (1) 8/37 = 21,6% · (2) 30/38 = 78,9% · (3) 8/30 = 26,7%
   - Jawaban: **1**. 38 token memberi 37 target (token pertama tidak pernah diprediksi); 8 di antaranya berlabel.
2. Kamu menambah 3 special token ke SmolLM2-135M (V = 49.152, d = 576, embedding terikat) tanpa pembulatan. Berapa parameter bertambah?
   - Opsi: (0) 576 · (1) 1.728 · (2) 3.456 · (3) 36.864
   - Jawaban: **1**. \(k\cdot d = 3\times 576\); terikat sehingga `lm_head` tidak menambah. 36.864 adalah hasil bila dibulatkan ke kelipatan 64.
3. Model yang sama tetapi embedding tidak terikat (mis. Qwen3-8B, d = 4.096). Menambah 2 token tanpa pembulatan menambah berapa parameter?
   - Opsi: (0) 8.192 · (1) 16.384 · (2) 4.096 · (3) 0
   - Jawaban: **1**. \(2k\cdot d = 2\times 2\times 4096\) (embedding masukan dan `lm_head`). Catatan: Qwen3 punya baris cadangan, jadi dalam praktik resize mungkin tidak perlu.
4. Mengapa label untuk token yang tidak dilatih bernilai −100?
   - Opsi: (0) agar loss-nya negatif · (1) itu nilai `ignore_index` bawaan `cross_entropy` PyTorch dan konvensi HF, sehingga posisi itu dilewati saat merata-rata · (2) agar token itu dihapus dari input · (3) karena vocab berukuran < 100
   - Jawaban: **1**. Token tetap masuk input dan attention; hanya suku loss-nya yang diabaikan.
5. Pada percakapan tiga giliran SmolLM2, giliran ke-3 mengirim 84 token dan awalan 65 token sudah ada di cache. Berapa token yang harus diproses baru?
   - Opsi: (0) 84 · (1) 65 · (2) 19 · (3) 149
   - Jawaban: **2**. 84 − 65 = 19; seluruh riwayat tetap dikirim, tetapi awalan identik bisa diambil dari cache.
6. Template gpt-oss diberi pesan system kedua di tengah percakapan. Apa yang terjadi?
   - Opsi: (0) error template · (1) dirender sebagai developer kedua · (2) pesan itu hilang tanpa peringatan · (3) digabung ke pesan user berikutnya
   - Jawaban: **2**. Template hanya memakai pesan pertama sebagai developer; pesan system berikutnya tidak dirender. Qwen3.5 justru melempar error.
7. Kamu men-SFT model dengan `assistant_only_loss=True`, tetapi template menaruh `<|im_end|>` di luar `{% generation %}`. Gejala paling mungkin?
   - Opsi: (0) loss tidak turun · (1) loss turun normal tetapi saat inferensi model tidak berhenti · (2) model menolak menjawab · (3) training error
   - Jawaban: **1**. trl: "The training loss still looks healthy, so this usually only surfaces at inference."
8. Mana pernyataan paling tepat tentang SmolLM2-135M vs SmolLM2-135M-Instruct?
   - Opsi: (0) Instruct punya layer tambahan untuk percakapan · (1) config sama; bobot bergeser ±8,6% secara global · (2) hanya embedding yang berubah · (3) bobotnya identik, hanya tokenizer berbeda
   - Jawaban: **1**. 272 tensor sama; semua bergeser sedikit (terbesar di layer 0), bukan hanya embedding.
9. Per 24 Des 2026, request ke Claude Opus 5.6 yang diakhiri pesan asisten parsial (prefill) menghasilkan …
   - Opsi: (0) jawaban yang melanjutkan prefill · (1) error 400; pengganti resmi structured outputs atau instruksi system prompt · (2) prefill diabaikan diam-diam · (3) hanya berfungsi bila thinking dimatikan
   - Jawaban: **1**. Panduan migrasi Opus 5.6; Haiku 5.5 juga menolak "even with thinking turned off".
10. Gekhman dkk. (2024) menemukan bahwa contoh fine-tuning berisi pengetahuan baru …
    - Opsi: (0) dipelajari lebih cepat · (1) dipelajari lebih lambat dan, setelah dipelajari, menaikkan kecenderungan halusinasi · (2) tidak berpengaruh · (3) menghapus pengetahuan lama sepenuhnya
    - Jawaban: **1**. Mendukung pandangan bahwa fakta terutama berasal dari pretraining.
11. Dua contoh dalam satu langkah: A punya 2 token terlatih dengan jumlah loss 4,0; B punya 8 token dengan jumlah loss 8,0. Berapa loss bila dirata-rata per token (satu batch) dan per contoh (gradient accumulation)?
    - Opsi: (0) 1,2 dan 1,5 · (1) 1,5 dan 1,2 · (2) 6,0 dan 6,0 · (3) 1,2 dan 1,2
    - Jawaban: **0**. (4 + 8)/(2 + 8) = 1,2; (4/2 + 8/8)/2 = 1,5. Inilah alasan Tulu 3 memakai sum loss.
12. Pada dataset Bahasa Mini `qa(1000, 7)` ada 17.319 target dan 7.148 milik asisten. Bila "latih juga pada masukan" diaktifkan, berapa target yang menyumbang loss?
    - Opsi: (0) 7.148 · (1) 10.171 · (2) 17.319 · (3) 24.467
    - Jawaban: **2**. Semua target (100%); porsi asisten-saja 41,3%.

## 11. Latihan & rancangan kode pendamping

### 11.1 Latihan
1. **Render dan hitung.** Tulis satu percakapan Indonesia tiga giliran milikmu, render dengan tiga template (SmolLM2, Qwen3, gpt-oss) memakai `code/render_template.py`, lalu isi tabel: jumlah token, token yang disuntik template, token dilatih. Pertanyaan refleksi: mengapa gpt-oss paling panjang?
2. **Mask manual vs `{% generation %}`.** Tulis fungsi mask manual untuk ChatML (cari `<|im_start|>assistant\n`, tandai sampai dan termasuk `<|im_end|>`), lalu bandingkan dengan `return_assistant_tokens_mask=True` + template training trl pada lima percakapan. Hasil yang diharapkan: identik, termasuk `\n` sesudah `<|im_end|>` (template trl memasukkannya).
3. **Eksperimen Bahasa Mini (smoke).** Jalankan `sft.py` tiga kali: asisten saja, latih semua, dan asisten saja tetapi `<|akhir|>` dikeluarkan dari mask. Catat loss asisten dan exact match; untuk varian ketiga, periksa apakah generasi berhenti. Hipotesis yang diharapkan: varian ketiga tidak menghasilkan `<|akhir|>`.

### 11.2 Rancangan berkas

| Berkas | Tujuan | Antarmuka | Tingkat verifikasi | Keluaran yang diharapkan |
|---|---|---|---|---|
| `code/render_template.py` | merender percakapan dengan template model nyata dan mencetak string, token, mask | `python render_template.py --model HuggingFaceTB/SmolLM2-135M-Instruct --conv c3 [--gen] [--mask]` | `[dijalankan]` | `C3`: 38 token; mask 8; sama dengan sidecar `template_render` |
| `code/sft_trl.py` | contoh SFT dengan `trl` (`assistant_only_loss=True`) | `python sft_trl.py --steps 8` (model Llama mungil acak + tokenizer SmolLM2) | `[smoke]` (8 langkah, ±4 dtk); versi model nyata `[tidak dijalankan: butuh GPU]` | log loss turun dari ±10,78; "dilatih: 8" pada contoh pertama |
| `code/base_vs_chat_cpu.py` | inferensi CPU base vs Instruct → sidecar aset `base-vs-chat` | `python base_vs_chat_cpu.py base_raw|inst_chat|base_chatml|ts_*` (satu konfigurasi per proses, ≤ 3 menit) | `[dijalankan]` | JSON per konfigurasi; ringkasan berhenti 2/20, 9/20, 0/20 |
| `project/llm_mini/chat_template.py` | format percakapan Bahasa Mini + perender sederhana + special token | `SPECIAL`, `VOCAB_CHAT`, `qa(n, seed)`, `render_mini(messages, add_generation_prompt=False) -> (ids, roles, mask)`, `labels_from(ids, mask, ignore_index=-100)`, `render_chatml(messages, add_generation_prompt=False) -> str` | `[dijalankan]` | vektor uji §7.3; `render_chatml` = `apply_chat_template` SmolLM2 untuk lima contoh (diuji) |
| `project/llm_mini/sft.py` | SFT dengan label mask di atas `train.py`/`model.py` M13 | `resize_vocab(model, new_V)`, `collate(convs, T, train_on_all=False) -> (x, y, n_trunc)`, `sft_loss(model, x, y)`, `run(seed=0, pre_iters=300, sft_iters=300, T=32, B=32, d=32, train_on_all=False)`; CLI `python -m llm_mini.sft --ckpt out/ckpt.pt` | `[smoke]` | dari checkpoint `train.py`: loss asisten turun > 50%; tanpa checkpoint: pretraining asap internal |
| `project/tests/test_smoke_sft.py` | uji asap SFT < 60 detik | lima fungsi `test_*` (§4.3) | `[dijalankan]` | 5 LULUS, ±6 detik |

Catatan antarmuka untuk orchestrator: `sft.py` memuat checkpoint `train.py` (kunci `model`, `model_args`), memanggil `resize_vocab(model, 91)`, dan **tidak** memakai `GPT.forward(idx, targets)` karena `ignore_index=-1` di sana. Alternatif yang lebih bersih untuk proyek: M13 menambah argumen `ignore_index` pada `forward`; keputusan ada di orchestrator (§15).

## 12. Video YouTube terverifikasi

Semua lolos `node tools/yt-verify.mjs` pada 24 Des 2026 (`ok: true`, playable).

| ID | Judul persis | Kanal | Durasi | Tanggal | Bahasa | Bagian | Alasan cocok | Bukti |
|---|---|---|---|---|---|---|---|---|
| `7xTGNNLPyMI` | Deep Dive into LLMs like ChatGPT | Andrej Karpathy | 3:31:23 | 2025-02-05 | Inggris | `s-base-vs-chat`, `s-data-instruksi` | segmen base model vs post-training dan contoh data percakapan, sangat cocok untuk pemula | chapter "00:42:52 Llama 3.1 base model inference", "00:59:23 pretraining to post-training", "01:01:06 post-training data (conversations)", "02:07:28 supervised finetuning to reinforcement learning"; embeddable |
| `4yNswvhPWCQ` | Build an LLM from Scratch 7: Instruction Finetuning | Sebastian Raschka | 1:46:03 | 2025-04-11 | Inggris | `s-sft`, `s-loss-mask` | koding instruction fine-tuning dari nol (dataset, batch, loader, training, evaluasi) mengikuti bab 7 buku | chapter "7.2 Preparing a dataset for supervised instruction finetuning" … "7.6 Finetuning the LLM on instruction data", "7.8 Evaluating the finetuned LLM"; embeddable |
| `Dfu7vC9jo4w` | Stanford CS336 Language Modeling from Scratch \| Spring 2025 \| Lecture 15: Alignment - SFT/RLHF | Stanford Online | 1:14:51 | 2025-06-20 | Inggris | `s-sft`, `s-data-instruksi` | kuliah universitas tentang SFT sebelum RLHF; jembatan ke M24 | judul resmi; **tidak bisa di-embed** (hanya tautan keluar) |
| `bZQun8Y4L2A` | State of GPT \| BRK216HFS | Microsoft Developer | 42:40 | 2023-05-25 | Inggris | `s-base-vs-chat`, `s-sft` | Karpathy menjelaskan pipeline asisten: pretraining → SFT → RLHF; konteks historis 2023 | deskripsi: "training pipeline of GPT assistants like ChatGPT, from tokenization to pretraining, supervised finetuning, and Reinforcement Learning from Human Feedback (RLHF)"; embeddable |

Catatan: contoh model di video (ChatGPT, Llama 3.1, GPT-4) sudah usang per Desember 2026; halaman menyebutnya. Tidak ditemukan video berbahasa Indonesia yang membahas template chat atau SFT secara teknis.

## 13. Referensi

### 13.1 Paper
- Ouyang, L., dkk. (2022). *Training language models to follow instructions with human feedback*. arXiv 2203.02155. https://arxiv.org/abs/2203.02155 [dicek]
- Wei, J., dkk. (2021). *Finetuned Language Models Are Zero-Shot Learners* (FLAN). arXiv 2109.01652. https://arxiv.org/abs/2109.01652 [dicek]
- Wang, Y., dkk. (2022). *Self-Instruct: Aligning Language Models with Self-Generated Instructions*. arXiv 2212.10560. https://arxiv.org/abs/2212.10560 [dicek]
- Taori, R., dkk. (2023). *Alpaca: A Strong, Replicable Instruction-Following Model*. Blog Stanford CRFM, 13 Mar 2023. https://crfm.stanford.edu/2023/03/13/alpaca.html [dicek]
- Zhou, C., dkk. (2023). *LIMA: Less Is More for Alignment*. arXiv 2305.11206. https://arxiv.org/abs/2305.11206 [dicek]
- Gudibande, A., dkk. (2023). *The False Promise of Imitating Proprietary LLMs*. arXiv 2305.15717. https://arxiv.org/abs/2305.15717 [dicek]
- Wallace, E., dkk. (2024). *The Instruction Hierarchy: Training LLMs to Prioritize Privileged Instructions*. arXiv 2404.13208. https://arxiv.org/abs/2404.13208 [dicek]
- Shi, Z., dkk. (2024). *Instruction Tuning With Loss Over Instructions*. arXiv 2405.14394. https://arxiv.org/abs/2405.14394 [dicek]
- Gekhman, Z., dkk. (2024). *Does Fine-Tuning LLMs on New Knowledge Encourage Hallucinations?* arXiv 2405.05904. https://arxiv.org/abs/2405.05904 [dicek]
- Lambert, N., dkk. (2024). *Tulu 3: Pushing Frontiers in Open Language Model Post-Training*. arXiv 2411.15124. https://arxiv.org/abs/2411.15124 [dicek]
- Ben Allal, L., dkk. (2025). *SmolLM2: When Smol Goes Big — Data-Centric Training of a Small Language Model*. arXiv 2502.02737. https://arxiv.org/abs/2502.02737 [dicek]
- Cahyawijaya, S., dkk. (2024). *Cendol: Open Instruction-tuned Generative Large Language Models for Indonesian Languages*. arXiv 2404.06138. https://arxiv.org/abs/2404.06138 [dicek]
- Singh, S., dkk. (2024). *Aya Dataset: An Open-Access Collection for Multilingual Instruction Tuning*. arXiv 2402.06619. https://arxiv.org/abs/2402.06619 [dicek]
- Chung, H. W., dkk. (2022). *Scaling Instruction-Finetuned Language Models*. arXiv 2210.11416. https://arxiv.org/abs/2210.11416 [dicek]
- Longpre, S., dkk. (2023). *The Flan Collection*. arXiv 2301.13688. https://arxiv.org/abs/2301.13688 [dicek]
- Köpf, A., dkk. (2023). *OpenAssistant Conversations*. arXiv 2304.07327. https://arxiv.org/abs/2304.07327 [dicek]
- Xu, Z., dkk. (2024). *Magpie: Alignment Data Synthesis from Scratch by Prompting Aligned LLMs with Nothing*. arXiv 2406.08464. https://arxiv.org/abs/2406.08464 [dicek]
- Wu, Y., dkk. (2025). *On the Generalization of SFT: A Reinforcement Learning Perspective with Reward Rectification* (DFT, `loss_type="dft"` di trl). arXiv 2508.05629. https://arxiv.org/abs/2508.05629 [dicek]
- OpenAI (2025). *gpt-oss-120b & gpt-oss-20b Model Card*. arXiv 2508.10925 (FACTS-RISET; tidak dibuka ulang di riset ini).
- Raschka, S. (2024). *Build a Large Language Model (From Scratch)*, Manning, bab 7 "Fine-tuning to follow instructions"; kode https://github.com/rasbt/LLMs-from-scratch (bab dan repo tidak dibuka ulang; video bab 7 dicek di §12). Halaman kursus video: https://sebastianraschka.com/blog/2025/coding-llms-from-the-ground-up-a-complete-course.html [dicek]

### 13.2 Dokumentasi
- Hugging Face, *Chat templates*: https://huggingface.co/docs/transformers/main/en/chat_templating [dicek]
- trl v1.20.0 MIGRATION.md: https://raw.githubusercontent.com/huggingface/trl/v1.20.0/MIGRATION.md [dicek]; kode `trl/chat_template_utils.py`, `trl/trainer/sft_trainer.py`, `trl/chat_templates/README.md` (dibaca dari paket terpasang 1.20.0)
- Anthropic, *Mid-conversation system messages and tool changes*: https://platform.claude.com/docs/en/build-with-claude/mid-conversation-system-messages [dicek]
- Anthropic, *Claude Haiku 5.5 migration guide*: https://platform.claude.com/docs/en/models/haiku-5-5/migration-guide [dicek]; *Claude Opus 5.6 migration guide*: https://platform.claude.com/docs/en/models/opus-5-6/migration-guide [dicek]; *Claude Sonnet 5.6 migration guide*: https://platform.claude.com/docs/en/models/sonnet-5-6/migration-guide [dicek]; *Claude Fable 5.2 migration guide*: https://platform.claude.com/docs/en/models/fable-5-2/migration-guide [dicek]; *Release notes*: https://platform.claude.com/docs/en/release-notes/overview [dicek]
- OpenAI, *Text generation* (message roles and instruction following): https://developers.openai.com/api/docs/guides/text [dicek]; Model Spec chain of command: https://model-spec.openai.com/2025-02-12.html#chain_of_command (ditautkan dari panduan; tidak dibuka)
- OpenAI, *harmony* README: https://raw.githubusercontent.com/openai/harmony/main/README.md [dicek]
- Google, *Gemma prompt formatting* (Gemma 4 control tokens): https://ai.google.dev/gemma/docs/core/prompt-structure (dialihkan ke gemma.ai) [dicek]; Gemini *System instructions*: https://ai.google.dev/gemini-api/docs/system-instructions (dari hasil pencarian, tidak dibuka)

### 13.3 Repositori & berkas model (dibuka lewat API/raw HF pada revisi sha, 24 Des 2026)
- https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct (rev 12fd25f) dan https://huggingface.co/HuggingFaceTB/SmolLM2-135M (rev 93efa2f) [dicek]
- https://huggingface.co/Qwen/Qwen3-0.6B (rev c1899de) [dicek]; https://huggingface.co/Qwen/Qwen3.5-0.8B (rev 2fc0636) [dicek]; https://huggingface.co/Qwen/Qwen4-35B-A3B (rev c93e56b; `encoding_qwen4.py`) [dicek]
- https://huggingface.co/openai/gpt-oss-20b (rev 6cee5e8; `chat_template.jinja`) [dicek]
- https://huggingface.co/google/gemma-4-E2B-it (rev 4adf157) [dicek]
- https://huggingface.co/microsoft/Phi-4-mini-instruct (rev cfbefac) [dicek]
- https://huggingface.co/HuggingFaceTB/SmolLM3-3B (rev fcdab60; riwayat commit dan revisi a169fa4, a07cc9a) [dicek]
- https://huggingface.co/allenai/OLMo-2-1124-7B-Instruct (rev 470b1fb) [dicek]
- https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash (rev 60d8d70; `encoding/README.md`, vektor uji) [dicek]
- Dataset (metadata API): https://huggingface.co/datasets/CohereLabs/aya_dataset, https://huggingface.co/datasets/indonlp/cendol_collection_v2, https://huggingface.co/datasets/tatsu-lab/alpaca, https://huggingface.co/datasets/databricks/databricks-dolly-15k, https://huggingface.co/datasets/OpenAssistant/oasst1, https://huggingface.co/datasets/allenai/tulu-3-sft-mixture, https://huggingface.co/datasets/HuggingFaceTB/smoltalk [dicek]

### 13.4 Cara membaca paper terpenting
- **InstructGPT (2203.02155).** Baca §3.1–3.5 dan Tabel 6: tiga dataset (SFT ±13k, RM 33k, PPO 31k), siapa labeler-nya, dan resep SFT (16 epoch). Bagian RLHF dibaca sekilas lalu ditautkan ke M24. Fokus pertanyaan: mengapa model 1,3B yang di-SFT+RLHF disukai daripada 175B?
- **FLAN (2109.01652).** Baca abstrak, Gambar 1 dan bagian ablation: jumlah dataset, skala model, dan instruksi bahasa alami adalah kunci. Ini definisi "instruction tuning" yang dipakai modul.
- **LIMA (2305.11206).** Baca abstrak dan bagian data (1.000 contoh: dari mana dan bagaimana dikurasi). Bawa pulang "Superficial Alignment Hypothesis", lalu bandingkan dengan Tulu 3 Gambar 4 (skor naik dengan data lebih banyak).
- **Tulu 3 (2411.15124).** Baca §4.1 (komposisi campuran SFT), §4.3 (hyperparameter, sum loss, variasi template Tabel 13) dan Tabel 7 (939.344 prompt). Paper ini adalah resep terbuka paling lengkap.
- **Gekhman dkk. (2405.05904).** Baca desain eksperimen (proporsi contoh "Unknown") dan kurva kecepatan belajar; bahan miskonsepsi "fine-tuning menambah fakta".

## 14. Glosarium modul

- **Instruction tuning**: fine-tuning model bahasa pada kumpulan tugas yang dinyatakan sebagai instruksi berbahasa alami agar model mengikuti perintah yang belum pernah dilihat (istilah FLAN, 2021).
- **Supervised fine-tuning**: (SFT) training lanjutan dengan contoh masukan → keluaran ideal memakai loss tebak-token-berikutnya, biasanya hanya pada token jawaban.
- **Chat template**: fungsi (Jinja di Hugging Face, atau encoder Python) yang merender daftar pesan menjadi satu string bertanda peran sebelum tokenisasi.
- **ChatML**: format percakapan dengan `<|im_start|>peran\n … <|im_end|>`; dipakai SmolLM2, Qwen, SmolLM3, dan banyak model terbuka.
- **System prompt**: pesan paling awal (peran `system`, atau `developer` di Harmony/OpenAI) yang mengatur perilaku seluruh percakapan; bagi model ia token biasa di awal sekuens.
- **Role**: label sumber sebuah pesan (`system`, `developer`, `user`, `assistant`, `tool`); dirender menjadi penanda token.
- **Giliran**: satu pesan dari satu peran di dalam percakapan, lengkap dengan penanda pembuka dan penutupnya.
- **Loss asisten saja**: menghitung loss hanya pada token giliran asisten (termasuk token akhir giliran); di trl `assistant_only_loss=True`.
- **Label mask**: vektor label sepanjang sekuens yang berisi ID token pada posisi yang dilatih dan −100 (`ignore_index`) di posisi lain.
- **Token akhir giliran**: special token penutup giliran (`<|im_end|>`, `<|end|>`, `<turn|>`, `<|return|>`, `<｜end▁of▁sentence｜>`); harus dilatih agar model belajar berhenti.
- **Channel thinking**: bagian sekuens yang ditandai khusus untuk penalaran sebelum jawaban akhir (`<think>…</think>`, channel `analysis` Harmony, `<|channel>thought`).
- **Prefill**: (1) di API: menulis awal jawaban asisten agar model melanjutkannya (di model terbuka `continue_final_message=True`; ditolak API Claude sejak Opus 4.6); (2) di inferensi: fase memproses seluruh prompt sekaligus sebelum decode (dipakai M13, M17, M39).
- **Generation prompt**: token pembuka giliran asisten yang ditambahkan di akhir prompt (`add_generation_prompt=True`) agar model mulai menulis sebagai asisten.

Istilah tambahan (tidak dimiliki modul lain):
- **Template training**: varian template yang membungkus keluaran asisten dengan `{% generation %}`…`{% endgeneration %}` sehingga `return_assistant_tokens_mask` bisa membuat mask; trl 1.20.0 menyimpan koleksinya.
- **Hierarki instruksi**: aturan prioritas antar sumber instruksi (system/developer > user > keluaran tool) yang dilatih ke model (Wallace dkk. 2024).
- **Harmony**: format percakapan gpt-oss dengan peran system/developer/user/assistant/tool dan channel analysis/commentary/final.
- **Encoder percakapan**: pengganti template Jinja berupa kode Python yang menghasilkan segmen bertanda (`allow_special`, `trainable`), seperti `encoding_dsv4.py` dan `encoding_qwen4.py`.
- **Pesan sistem di tengah percakapan**: pesan berperan system yang disisipkan sesudah giliran user; perilakunya bergantung template atau API.

Istilah milik modul lain yang dipakai (tautkan, jangan definisikan ulang): Special token (M06), Base model, Fine-tuning (M14), Data sintetis (M15), Post-training (M00), Prompt caching (M27), Prefix caching (M39), Prompt injection (M32), Structured output (M26), Tool call, Function calling (M31), Chain-of-thought, Reasoning effort (M25), KV cache (M13), Cross-entropy (M03), LoRA (M23), DPO, RLHF (M24).

## 15. Catatan ketidakpastian & koreksi

### 15.1 Belum terverifikasi / batas riset
- Versi trl persis saat `max_seq_length` diganti `max_length` dan saat `DataCollatorForCompletionOnlyLM` dihapus: sumber sekunder menyebut 0.12, 0.16, atau 0.20 (bertentangan). Yang pasti: tidak ada di 1.20.0.
- Versi pengenalan `sanitize_control_tokens` (transformers) dan koleksi template training trl tidak dicek; hanya keberadaannya di versi terpasang.
- Alasan resmi Anthropic menghapus prefill tidak ditemukan di halaman yang dibaca; penjelasan di §2.7 diberi label dugaan.
- Kebijakan pesan `developer` di tengah percakapan OpenAI tidak dijelaskan di panduan yang dibaca; halaman Gemini *system instructions* tidak dibuka langsung (hanya hasil pencarian).
- SmolLM3: template resmi tidak menutup system dengan `<|im_end|>` bila tanpa tool, sejak revisi pertama (a169fa4, 8 Jul 2025) sampai fcdab60 (15 Des 2026). Apakah data SFT SmolLM3 dirender dengan cara yang sama tidak diketahui; halaman menyebutnya "inkonsistensi template resmi", bukan "bug yang pasti merusak".
- Output inferensi lab adalah satu pasangan model 135M dengan greedy 64 token; jangan digeneralisasi ke semua model.
- Format internal model tertutup (GPT-6.x, Claude, Gemini) tidak dipublikasikan; tidak ada pernyataan resmi yang ditemukan.
- Model Spec OpenAI versi 2025-02-12 hanya ditautkan, tidak dibuka.
- (Verifikasi 24 Des 2026) Label "Legacy" pada `generateContent` di samping Interactions API (Gemini) belum terverifikasi: halaman `ai.google.dev/gemini-api/docs/system-instructions` dan `…/text-generation` dialihkan ke aistudio.google.com dan teks yang terbaca tidak memuat istilah itu. Builder jangan menyebut label ini sampai dicek ulang.
- (Verifikasi 24 Des 2026) Dataset HF `allenai/tulu-3-sft-mixture` kini melaporkan 939.343 baris (datasets-server), sedangkan paper Tulu 3 menyebut 939.344 prompt SFT. Halaman memakai angka paper dengan sitasi paper.
- (Verifikasi 24 Des 2026) Resep SFT InstructGPT (16 epoch, cosine decay, residual dropout 0,2; 13k/33k/31k; ±40 kontraktor) tidak bisa dicek ulang verifikator karena PDF arXiv tidak terbaca oleh `fetch-text`; dibiarkan sesuai catatan penulis.

### 15.2 Koreksi dan catatan terhadap spesifikasi, FACTS, dan pramuka
1. **Spesifikasi "Kode & fungsi wajib": `sft.py` "di atas `train.py`".** `GPT.forward` M13 memakai `ignore_index=-1`; label −100 dari SFT memicu `IndexError`. Usul: `sft.py` menghitung loss sendiri (prototipe R22), atau M13 menambah argumen `ignore_index` (keputusan orchestrator; `model.py` milik M13).
2. **Glosarium "Prefill" (milik M22) punya dua arti.** R13, R17, R18, dan spesifikasi M39 memakai "prefill" sebagai fase inferensi; spesifikasi M22 memakainya sebagai prefill jawaban di API. Definisi di §14 mencakup keduanya; builder M13/M17/M39 cukup menaut.
3. **Spesifikasi `lab-base-vs-chat`: "arsitektur dan sebagian besar bobot sama".** Diukur: arsitektur identik, tetapi hanya 2,3% elemen bobot yang persis sama; yang benar "semua bobot bergeser sedikit (8,6% secara global)". Usul ubah kalimat "yang harus disadari" menjadi "arsitektur sama, bobot hanya bergeser sedikit".
4. **"Kualitas di atas jumlah" (outline `s-data-instruksi`)** perlu nuansa: LIMA vs Tulu 3 (skor naik dengan data lebih banyak).
5. **FOUNDATION-SPEC §4 "Bentuk tanya–jawab" dan `TXT.mini.qa(n, seed)`** belum punya definisi persis; §7.3 menetapkannya (format, token 88–90, enam jenis, urutan pengambilan RNG). Bila diadopsi, FOUNDATION-SPEC perlu menautnya dan kembar JS harus lolos vektor `qa(5, 22)`.
6. **Pramuka S3 §1.2** (`apply_chat_template` → `BatchEncoding`): benar, dikonfirmasi introspeksi; tambahan: parameter `sanitize_control_tokens` dan `return_dict=True` default.
7. **Pramuka S3 §3.1**: daftar utilitas trl benar (`clone_chat_template`, `get_training_chat_template`, `add_response_schema`, `supports_tool_calling`, `apply_chat_template`); tambahan: koleksi 202 template Jinja (203 berkas termasuk README) di `trl/chat_templates/`.
8. **Pramuka S1 §9 butir 6** (Haiku 5.5 prefill 400): dikonfirmasi oleh release notes 7 Okt 2026 dan panduan migrasi Haiku 5.5 ("even with thinking turned off").
9. **Petunjuk lintas modul (bukan untuk M22):** README `trl/chat_templates` menyebut template "Muse Spark Open" dari repo `meta-models/Muse-Spark-Open-816B-A42B`. Ini petunjuk untuk FACTS §4 ("Meta beralih ke Muse"), belum dibuka sebagai sumber primer.

### Log verifikasi (24 December 2026)

Verifikator independen; 32 kelompok klaim dicek terhadap sumber primer atau dihitung ulang di mesin pembuat. Hitungan ulang Python: render `C3` dan token per template, porsi loss, ukuran embedding, lab 3D sintetis, sum vs mean loss, jumlah parameter SmolLM2, dan perubahan bobot base→Instruct (safetensors cache).

| # | Klaim | Vonis | Sumber | Perubahan |
|---|---|---|---|---|
| 1 | Versi terpasang transformers 5.27.1, trl 1.20.0, torch 2.16.0, datasets 5.2.0 | benar | `importlib.metadata` di venv | — |
| 2 | Rilis PyPI: trl 1.20.0 (9 Des 2026), trl 1.0.0 (30 Mar 2026), transformers 5.27.1 (11 Des 2026), 5.0.0 (26 Jan 2026) | benar | pypi.org/pypi/<pkg>/json | — |
| 3 | Signature `apply_chat_template` (`tokenize=True`, `return_dict=True`, `sanitize_control_tokens`, `continue_final_message: bool \| str`) | benar | `inspect.signature` (5.27.1) | — |
| 4 | Signature `SFTTrainer` (`processing_class`, tanpa `tokenizer`) | benar | `inspect.signature` (trl 1.20.0) | — |
| 5 | `SFTConfig`: 135 field (114 dari induk); default `max_length` 1024, `learning_rate` 2e-5, `logging_steps` 10, `bf16` None, `assistant_only_loss` False, `completion_only_loss` None, `packing_strategy` 'bfd', `loss_type` 'nll'; `max_seq_length` → TypeError; `DataCollatorForCompletionOnlyLM` tidak ada | benar | `dataclasses.fields` + uji langsung | — |
| 6 | `clone_chat_template(..., resize_to_multiple_of=64)` | benar | `inspect.signature` | — |
| 7 | Kutipan trl "may not learn to stop. The training loss still looks healthy" dan "not training-compatible … patching is not supported" | benar | `sft_trainer.py`, `chat_template_utils.py` terpasang | — |
| 8 | "203 berkas template" di `trl/chat_templates/` | **salah sebagian**: 203 berkas = 202 template Jinja + README.md | `os.listdir` paket terpasang | §0 butir 10, §5.2, §6, §15.2 butir 7, Fakta lintas modul diperjelas |
| 9 | 10 revisi template Gemma 4 dan kutipan README "Identity comparison is exact…" | benar | `trl/chat_templates/` + README | — |
| 10 | Config SmolLM2-135M (30 layer, d 576, 9/3 head, vocab 49.152, terikat); 134.515.008 parameter; 272 tensor; 269.060.552 byte | benar | config.json HF + hitung ulang arsitektur + ukuran berkas | — |
| 11 | Perubahan bobot base→Instruct 0,0858; 2,327% elemen identik; terbesar v_proj L0 0,328 dan input_layernorm L0 0,323; terkecil `model.norm` 0,007 | benar | dihitung ulang dari safetensors (`safe_open`) | — |
| 12 | `C3` SmolLM2: 149 karakter, 38 token, ID persis; 30 token / 122 karakter dengan generation prompt; hasil `BatchEncoding` | benar | `apply_chat_template` ulang (offline) | — |
| 13 | Token `C3`: Qwen3 40, gpt-oss 94, Gemma 4 31, Phi-4-mini 23, OLMo-2 38, SmolLM3 68, Qwen3.5 36 | benar | `apply_chat_template` ulang | — |
| 14 | ID special token (SmolLM2, Qwen3, gpt-oss, Gemma 4, Phi-4-mini); OLMo-2 `<\|user\|>` = [27, 91, 882, 91, 29] | benar | tokenizer resmi (cache HF) | — |
| 15 | `len(tokenizer)` vs `vocab_size` (49.152/49.152; 151.669/151.936; 200.019/201.088; Gemma 4 262.144) dan config Qwen3-0.6B, Qwen3-8B, gpt-oss-20b (d, terikat) | benar | tokenizer cache + raw config.json HF | — |
| 16 | Penurunan tambah \(k\) token: tabel k = 3 dan pad 64, kuis 2–3 | benar | hitung ulang Python | — |
| 17 | Porsi loss 8/37 = 21,6%; 7.148/17.319 = 41,27%; 99/358 = 27,65% dan per contoh | benar | hitung ulang + sidecar `porsi` | — |
| 18 | Sum vs mean loss 1,2 vs 1,5; lab 3D sintetis R = [26, 52, 78], total 156 dan 1.430; vektor H = 20 | benar | hitung ulang Python | — |
| 19 | Pesan system di tengah: gpt-oss hilang tanpa pesan, Qwen3.5 `TemplateError`, SmolLM2/Qwen3/Phi-4-mini/Gemma 4 dirender | benar; **celah**: SmolLM3-3B juga membuangnya tanpa pesan | render ulang percakapan bergaya `CMIDSYS` | baris SmolLM3 ditambah di tabel §2.7, §0 butir 4, §9, Fakta lintas modul |
| 20 | String template: gpt-oss "Knowledge cutoff: 2024-06"; SmolLM3 "Knowledge Cutoff Date: June 2025" dan system tanpa `<\|im_end\|>`; Gemma 4 "Published: 2026-07-09"; system bawaan SmolLM2 | benar | `chat_template.jinja` / `tokenizer_config.json` cache | — |
| 21 | Anthropic: pesan system di tengah diluncurkan 28 Mei 2026 (Opus 4.8); daftar 13 model; aturan posisi; "later system messages take precedence"; "Not a place for untrusted content" | benar | release notes + halaman mid-conversation-system-messages | ditambah nuansa Sonnet 5.5/Haiku 5.5 di §2.7 |
| 22 | Prefill: Opus 4.6 (5 Feb 2026), Fable 5/Mythos 5 (9 Jun 2026), Haiku 5.5 (7 Okt 2026, "even with thinking turned off"); kutipan panduan migrasi Opus 5.6, Sonnet 5.6, Fable 5.2 | benar | release notes + empat panduan migrasi | — |
| 23 | OpenAI: developer "prioritized ahead of user messages"; `instructions` untuk satu giliran; "Models starting with GPT-6.2 bill top-level instructions at the uncached input rate" | benar | developers.openai.com/api/docs/guides/text | — |
| 24 | Google: `generateContent` "kini berlabel Legacy di samping Interactions API" | **tidak terverifikasi** | ai.google.dev dialihkan ke aistudio.google.com; teks tidak memuat istilah itu | dipindah ke §15.1; §2.7 dan sidecar `api_vendor` dilunakkan |
| 25 | Lisensi dan tanggal repo model (Qwen3 2025-04-27, gpt-oss 2025-08-04, SmolLM3 2025-07-08, Gemma 4 E2B-it 2026-03-02 Apache-2.0, DeepSeek-V4-Flash 2026-04-22 MIT, Qwen4-35B-A3B 2026-12-03 Apache-2.0, Phi-4-mini MIT, dll.) dan sha revisi | benar | huggingface.co/api/models | — |
| 26 | Lisensi 13 dataset (Alpaca, Dolly, OASST1/2 35 bahasa termasuk `id`, UltraChat, OpenOrca, Tulu 3, Aya `ind`/`jav`/`sun`/`msa`, Cendol, Bactrian-X, LIMA bergerbang, Magpie, SmolTalk tanpa field) | benar | huggingface.co/api/datasets | — |
| 27 | Tulu 3: 939.344 prompt SFT dari 23.327.961; batch efektif 128; panjang 4.096; lr 2e-6 (70B); "a LR of 5e-6 with a sum loss works best"; "continue to improve…"; Tabel 13 (53,0 … 51,6) | benar (dataset HF kini 939.343 baris) | arXiv html 2411.15124; datasets-server HF | catatan di §15.1 |
| 28 | SmolLM2: SFT 2 epoch, batch global 128, panjang 8.192, lr 3,0e-4; SmolTalk 1,1 juta | benar | arXiv html 2502.02737 §5.2, Tabel 9 | — |
| 29 | FLAN ("over 60 NLP tasks", 137B, "20 of 25 tasks"); LIMA (65B, 1.000, 43%); Self-Instruct (33%); tiga kutipan Shi dkk.; Cendol ("20% improvement"); judul arXiv 2508.05629 (Wu dkk.) dan 2508.10925 | benar | halaman abs arXiv | — |
| 30 | Alpaca: 52K dari text-davinci-003, total < US$600, hanya riset (komersial dilarang) | benar (rincian US$500/US$100/3 jam tidak terlihat di potongan yang dibaca; konsisten dengan total) | blog CRFM 13 Mar 2023 | — |
| 31 | Kutipan dokumentasi HF "the model may get confused and do something strange…"; MIGRATION.md `bfd-requeue` → `bfd_split` | benar | huggingface.co/docs chat_templating; raw GitHub trl v1.20.0 | — |
| 32 | Empat video (`7xTGNNLPyMI`, `4yNswvhPWCQ`, `Dfu7vC9jo4w`, `bZQun8Y4L2A`): judul, kanal, durasi, tanggal, embeddable | benar | `tools/yt-verify.mjs` (ok: true; `Dfu7vC9jo4w` tidak bisa di-embed) | — |
| — | Resep SFT InstructGPT (16 epoch, dropout 0,2, 13k/33k/31k, ±40 kontraktor) | tidak dicek ulang (PDF arXiv tidak terbaca `fetch-text`) | — | dibiarkan; dicatat di §15.1 |

### Fakta lintas modul
- transformers 5.27.1: `apply_chat_template(..., tokenize=True, return_dict=True, ...)` default mengembalikan `BatchEncoding` (`input_ids`, `attention_mask`); punya parameter `sanitize_control_tokens` dan `continue_final_message: bool | str` — introspeksi [mesin], 2026-12-24
- trl 1.20.0 `SFTConfig`: `max_length` 1024, `learning_rate` 2e-5, `assistant_only_loss` False, `completion_only_loss` None, `packing` False, `packing_strategy` 'bfd'; `max_seq_length` → TypeError; `SFTTrainer` memakai `processing_class` (tanpa `tokenizer`); `DataCollatorForCompletionOnlyLM` tidak ada — introspeksi [mesin], 2026-12-24
- trl 1.20.0 dengan `assistant_only_loss=True` otomatis mengganti template dengan versi training ber-`{% generation %}` (202 template Jinja + README di `trl/chat_templates/`) dan memperingatkan bila token akhir giliran tidak dilatih — kode terpasang [mesin], 2026-12-24
- `trl.clone_chat_template(model, tokenizer, source_tokenizer_path, resize_to_multiple_of=64)` membulatkan embedding ke kelipatan 64 dan menambah token dummy `<extra_id_N>` — kode terpasang [mesin], 2026-12-24
- `GPT.forward` M13 memakai `ignore_index=-1`; label −100 memicu `IndexError: Target -100 is out of bounds.` — dijalankan [mesin], 2026-12-24
- SmolLM2-135M vs -Instruct: config identik, 272 tensor, 134.515.008 parameter; perubahan bobot global 8,58%; 2,33% elemen identik — safetensors HF rev 93efa2f/12fd25f [mesin], 2026-12-24
- Token percakapan tiga giliran (system+user+assistant) per template: SmolLM2 38, Qwen3 40, gpt-oss 94, Gemma 4 31, Phi-4-mini 23, SmolLM3 68, OLMo-2 38, Qwen3.5 36 — apply_chat_template [mesin], 2026-12-24
- Template gpt-oss dan SmolLM3-3B membuang pesan system di tengah percakapan tanpa pesan; Qwen3.5 melempar TemplateError; SmolLM2/Qwen3/Phi-4-mini/Gemma 4 merendernya di tempat — dijalankan [mesin], 2026-12-24
- Template gpt-oss menyuntikkan "Knowledge cutoff: 2024-06" dan tanggal hari ini (strftime_now); SmolLM3 menyuntikkan "Knowledge Cutoff Date: June 2025" dan tanggal — chat_template.jinja resmi, 2026-12-24
- OLMo-2-1124-7B-Instruct menulis `<|user|>` sebagai teks biasa (5 token: 27, 91, 882, 91, 29) — tokenizer resmi [mesin], 2026-12-24
- `len(tokenizer)` vs `config.vocab_size`: SmolLM2 49.152/49.152, Qwen3-0.6B 151.669/151.936, gpt-oss-20b 200.019/201.088, Gemma 4 E2B 262.144/262.144 — tokenizer + config.json [mesin], 2026-12-24
- Anthropic: prefill pesan asisten ditolak sejak Claude Opus 4.6 (release notes 2026-02-05), Fable 5/Mythos 5 (2026-06-09), Haiku 5.5 (2026-10-07; "even with thinking turned off"); panduan migrasi Fable 5.2, Opus 5.6, Sonnet 5.6 menyatakan 400 — platform.claude.com, 2026-12-24
- Anthropic: pesan `role: "system"` di dalam `messages` diluncurkan 2026-05-28 (Opus 4.8); per 2026-12-24 didukung Fable 5.2, Mythos 5.2, Fable 5.1, Mythos 5.1, Fable 5, Mythos 5, Opus 5.6, Opus 5.5, Opus 5, Opus 4.8, Sonnet 5.6, Sonnet 5.5, Haiku 5.5; tidak boleh menjadi entri pertama — platform.claude.com, 2026-12-24
- DeepSeek-V4-Flash dan Qwen4-35B-A3B tidak lagi mengandalkan template Jinja: `encoding/encoding_dsv4.py` dan `encoding_qwen4.py` (segmen `allow_special`/`trainable`, label −100; Jinja Qwen4 hanya "compat") — repo HF, 2026-12-24
- Gemma 4 memakai token kontrol baru `<|turn>`(105) `<turn|>`(106), `<|channel>thought`, `<|tool_call>`, `<|"|>`; Gemma 1–3 memakai `<start_of_turn>` — dokumentasi Gemma + tokenizer resmi, 2026-12-24
- Resep SFT bersumber: InstructGPT ±13k prompt SFT, 16 epoch, ±40 kontraktor; Tulu 3 939.344 prompt, 2 epoch, lr 5e-6 (8B), sum loss; SmolLM2-1.7B 2 epoch SmolTalk (1,1 juta), lr 3e-4; LIMA 1.000 contoh; Alpaca 52K, < US$600 — arXiv 2203.02155, 2411.15124, 2502.02737, 2305.11206, blog CRFM, 2026-12-24
- Lisensi dataset instruksi (metadata HF): Alpaca CC BY-NC 4.0; Dolly CC BY-SA 3.0; OASST1/2 Apache-2.0; Aya Apache-2.0 (memuat ind/jav/sun/msa); Cendol collection v2 Apache-2.0; Tulu 3 SFT mixture ODC-BY; Bactrian-X CC BY-NC 4.0 — huggingface.co/api/datasets, 2026-12-24
- Format percakapan Bahasa Mini v1 (usulan R22): token `<|user|>`=88, `<|asisten|>`=89, `<|akhir|>`=90 (vocab 91); `qa(1000, 7)` memberi 17.319 target, 7.148 milik asisten (41,27%) — dijalankan [mesin], 2026-12-24
