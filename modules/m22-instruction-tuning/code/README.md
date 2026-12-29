# M22 · Kode pendamping — Instruction Tuning & Format Chat

Semua skrip memakai venv kursus (`.work/venv`, Python 3.12, CPU) dengan torch 2.16.0+cpu, transformers 5.27.1, trl 1.20.0,
datasets 5.2.0, dan cache Hugging Face lokal (`HF_HOME=.work/cache/hf`, offline). Tidak ada training sungguhan: SFT hanya
dijalankan sebagai smoke test pada model mainan (CURRICULUM §5). Waktu di bawah diukur di mesin pembuat yang sedang dipakai
beberapa agent sekaligus (satu mesin, beban paralel), jadi hanya perkiraan.

| Berkas | Isi | Tingkat verifikasi |
|---|---|---|
| `render_template.py` | render percakapan dengan template resmi 6 model; string, token, `BatchEncoding`, label mask | [dijalankan] |
| `sft_trl.py` | `trl.SFTTrainer` + `assistant_only_loss=True` pada model Llama mungil acak; introspeksi signature | [smoke] + [introspeksi] |
| `base_vs_chat_cpu.py` | inferensi CPU SmolLM2-135M vs -Instruct (greedy 64 token) + selisih bobot | [dijalankan] |
| `buat_aset_template_chat.py` | pembuat aset `assets/models/template-chat.js` | [dijalankan] |
| `buat_aset_base_vs_chat.py` | pengemas aset `assets/models/base-vs-chat.js` | [dijalankan] |
| `../../../project/llm_mini/chat_template.py` | format percakapan v1 Bahasa Mini, label mask, replika ChatML SmolLM2 | [dijalankan] |
| `../../../project/llm_mini/sft.py` | SFT GPT mainan dengan label −100 (resize vocab, collate, loop) | [smoke] |
| `../../../project/tests/test_smoke_sft.py` | 5 uji asap SFT, < 60 detik | [smoke] |
| Versi skala nyata (SmolLM2-135M + `smol-smoltalk`) | blok kode di halaman | [tidak dijalankan: butuh GPU dan berjam-jam] |

## 1. Template chat model nyata — `render_template.py` [dijalankan]

Dari folder modul ini:

```bash
python code/render_template.py --model smollm2 --conv c3 --mask
```

```text
== smollm2 · c3 · add_generation_prompt=False
'<|im_start|>system\nJawab singkat.<|im_end|>\n<|im_start|>user\nApa warna bendera Indonesia?<|im_end|>\n<|im_start|>assistant\nMerah dan putih.<|im_end|>\n'
149 karakter · BatchEncoding ['input_ids', 'attention_mask'] · 38 token
['<|im_start|>', 'system', 'Ċ', 'J', 'aw', 'ab', 'Ġsing', 'k', 'at', '.', '<|im_end|>', 'Ċ', '<|im_start|>', 'user', 'Ċ', 'A', 'pa', 'Ġwarn', 'a', 'Ġb', 'ender', 'a', 'ĠIndonesia', '?', '<|im_end|>', 'Ċ', '<|im_start|>', 'ass', 'istant', 'Ċ', 'Mer', 'ah', 'Ġdan', 'Ġput', 'ih', '.', '<|im_end|>', 'Ċ']
mask asisten: 8 token dilatih dari 38 (target 37; porsi 0.2162)
token dilatih: ['Mer', 'ah', 'Ġdan', 'Ġput', 'ih', '.', '<|im_end|>', 'Ċ']
labels: [-100, -100, -100, -100, -100, -100, -100, -100, -100, -100, -100, -100, -100, -100, -100, -100, -100, -100, -100, -100, -100, -100, -100, -100, -100, -100, -100, -100, -100, -100, 31180, 1287, 46016, 1830, 7402, 30, 2, 198]
```

```bash
python code/render_template.py --model smollm2 --conv c3p --gen
```

```text
== smollm2 · c3p · add_generation_prompt=True
'<|im_start|>system\nJawab singkat.<|im_end|>\n<|im_start|>user\nApa warna bendera Indonesia?<|im_end|>\n<|im_start|>assistant\n'
122 karakter · BatchEncoding ['input_ids', 'attention_mask'] · 30 token
['<|im_start|>', 'system', 'Ċ', 'J', 'aw', 'ab', 'Ġsing', 'k', 'at', '.', '<|im_end|>', 'Ċ', '<|im_start|>', 'user', 'Ċ', 'A', 'pa', 'Ġwarn', 'a', 'Ġb', 'ender', 'a', 'ĠIndonesia', '?', '<|im_end|>', 'Ċ', '<|im_start|>', 'ass', 'istant', 'Ċ']
```

```bash
python code/render_template.py --tabel
```

```text
template     C3 prompt dilatih
smollm2      38     30       8
qwen3        40     28      12
gptoss       94     85       9
gemma4       31     24       7
phi4mini     23     16       7
olmo2        38     31       —
```

(gpt-oss menyisipkan tanggal hari ini; pada 25 Des 2026 jumlah tokennya tetap 94 dan 85, sama dengan riset 24 Des 2026.
OLMo-2: template-nya tidak bisa ditambal trl untuk loss asisten.)

```bash
python code/render_template.py --paritas
```

```text
string sama: True · mask manual == trl {% generation %}: True · dilatih 8
string sama: True · mask manual == trl {% generation %}: True · dilatih 6
string sama: True · mask manual == trl {% generation %}: True · dilatih 56
string sama: True · mask manual == trl {% generation %}: True · dilatih 5
string sama: True · mask manual == trl {% generation %}: True · dilatih 24
paritas llm_mini.chat_template vs SmolLM2 resmi: 5/5
```

## 2. SFT dengan trl — `sft_trl.py` [smoke] + [introspeksi]

Dari root proyek:

```bash
python modules/m22-instruction-tuning/code/sft_trl.py --steps 8
```

```text
parameter: 1591456
template diganti trl (template training)? True
kolom dataset terproses: ['messages', 'input_ids', 'labels']
n token: 47 dilatih: 8
token dilatih: ['Mer', 'ah', 'Ġdan', 'Ġput', 'ih', '.', '<|im_end|>', 'Ċ']
log loss: [(2, 10.779), (4, 10.645), (6, 10.641), (8, 10.58)]
eos generasi: 2
selesai 4.0 dtk
```

(Baris progres dan log per langkah trl dipangkas. Loss awal ±10,78 ≈ ln 49.152 = 10,80: model acak. Angka sama persis dengan
smoke test riset R22 §4.2.)

```bash
python modules/m22-instruction-tuning/code/sft_trl.py --introspeksi
```

```text
trl 1.20.0 · transformers 5.27.1
apply_chat_template (self, conversation: 'list[dict[str, str]] | list[list[dict[str, str]]]', tools: 'list[dict | Callable] | None' = None, documents: 'list[dict[str, str]] | None' = None, chat_template: 'str | None' = None, add_generation_prompt: 'bool' = False, continue_final_message: 'bool | str' = False, tokenize: 'bool' = True, sanitize_control_tokens: 'bool | None' = None, padding: 'bool | str | PaddingStrategy' = False, truncation: 'bool' = False, max_length: 'int | None' = None, return_tensors: 'str | TensorType | None' = None, return_dict: 'bool' = True, return_assistant_tokens_mask: 'bool' = False, tokenizer_kwargs: 'dict[str, Any] | None' = None, **kwargs) -> 'str | list[int] | list[str] | list[list[int]] | BatchEncoding'
SFTTrainer.__init__ punya 'tokenizer'? False · punya 'processing_class'? True
clone_chat_template (model: transformers.modeling_utils.PreTrainedModel, tokenizer: transformers.tokenization_utils_base.PreTrainedTokenizerBase, source_tokenizer_path: str, resize_to_multiple_of: int | None = 64) -> tuple[transformers.modeling_utils.PreTrainedModel, transformers.tokenization_utils_base.PreTrainedTokenizerBase, list[int]]
SFTConfig: 135 field; {'max_length': 1024, 'assistant_only_loss': False, 'completion_only_loss': None, 'packing': False, 'packing_strategy': 'bfd', 'learning_rate': 2e-05, 'num_train_epochs': 3.0, 'loss_type': 'nll'}
max_seq_length ada? False · DataCollatorForCompletionOnlyLM ada? False
```

## 3. Base vs Instruct di CPU — `base_vs_chat_cpu.py` [dijalankan]

Satu konfigurasi per proses (≤ 3 menit). Keluaran lengkap 20 prompt × 3 konfigurasi dan 10 prompt × 4 varian template berasal
dari riset M22 (24 Des 2026, sidecar `research/data/R22-instruction-tuning.json`); builder mengulang 10 sampel dengan `--cek`.

```bash
python modules/m22-instruction-tuning/code/base_vs_chat_cpu.py inst_chat --idx 0 8 10 --cek
```

```text
inst_chat #0 8 token (berhenti): 'The capital of France is Paris.<|im_end|>'
inst_chat #8 13 token (berhenti): "I'm doing great! How can I help you today?<|im_end|>"
inst_chat #10 11 token (berhenti): 'Apa ibu kota Jepang?<|im_end|>'
inst_chat: 3 prompt, 3.3 dtk, eos_token_id [2]
cek vs sidecar riset (base_vs_chat.instruct_template): 3/3 keluaran identik
```

```bash
python modules/m22-instruction-tuning/code/base_vs_chat_cpu.py base_raw --idx 0 8 13 --cek
```

```text
base_raw #0 64 token: '\n\nThe capital of France is Paris.\n\nWhat is the capital of France?\n\nThe'
base_raw #8 64 token: "\n\nI'm fine, I'm fine.\n\nI'm fine.\n\nI'm fine.\n\nI'm fine.\n\nI'm fine.\n\nI'm"
base_raw #13 20 token (berhenti): '\n\nTidak ada komentar:\n\nPoskan Komentar<|endoftext|>'
base_raw: 3 prompt, 25.7 dtk, eos_token_id [0]
cek vs sidecar riset (base_vs_chat.base_mentah): 3/3 keluaran identik
```

```bash
python modules/m22-instruction-tuning/code/base_vs_chat_cpu.py ts_template_gemma4 --idx 0 1 --cek
python modules/m22-instruction-tuning/code/base_vs_chat_cpu.py ts_teks_mentah --idx 0 2 --cek
```

```text
ts_template_gemma4 #0 64 token: '<|turn>city\n<|turn>country\n<|turn>language\n<|turn>culture\n<|turn>count'
ts_template_gemma4 #1 64 token: '<|turn>user\n<|turn>turn\n<|turn>turn\n<|turn>turn\n<|turn>turn\n<|turn>tur'
ts_template_gemma4: 2 prompt, 17.7 dtk, eos_token_id [2]
cek vs sidecar riset (template_salah.template_gemma4): 2/2 keluaran identik
ts_teks_mentah #0 1 token (berhenti): '<|im_end|>'
ts_teks_mentah #2 1 token (berhenti): '<|im_end|>'
ts_teks_mentah: 2 prompt, 0.4 dtk, eos_token_id [2]
cek vs sidecar riset (template_salah.teks_mentah): 2/2 keluaran identik
```

Selisih bobot (membaca kedua `model.safetensors` per tensor, ±14 detik):

```bash
python modules/m22-instruction-tuning/code/base_vs_chat_cpu.py bobot
```

```text
n_tensor 272 · n_param 134515008 · global_rel 0.0857529623651537 · persen_elemen_identik 2.3272005455331795
terbesar: model.layers.0.self_attn.v_proj.weight 0.32778552878506073 (cos 0.9497900009155273)
          model.layers.0.input_layernorm.weight 0.3234725626025766 (cos 0.9477460384368896)
          model.layers.0.self_attn.o_proj.weight 0.23309863689122567 (cos 0.9737073183059692)
terkecil: model.norm.weight 0.007231510177780592 · cos_min 0.9477460384368896
```

(Keluaran asli berupa JSON; di atas diringkas tanpa mengubah angka.)

## 4. Aset lab

```bash
python modules/m22-instruction-tuning/code/buat_aset_template_chat.py
```

```text
smollm2: 21 render, 0.4 dtk
qwen3: 42 render, 1.5 dtk
gptoss: 21 render, 3.1 dtk
gemma4: 42 render, 6.5 dtk
phi4mini: 21 render, 1.9 dtk
olmo2: 21 render, 0.9 dtk
paritas string dengan sidecar riset: 42 render identik; ID C3 identik untuk 6 template
DeepSeek-V4 vektor resmi: 53 token
tokenizer SmolLM2 format TXT.tok: 3484 teks uji, beda 0; gzip+base64 266100 karakter
lab-loss-mask: C3 8/37; lima contoh Indonesia 99/358 = 0.2765
smollm2 aliran: [(31, 0, 31, 13), (65, 44, 21, 12), (94, 77, 17, 12)]
qwen3 aliran: [(29, 0, 29, 51), (58, 29, 29, 36), (85, 58, 27, 26)]
tulis assets/models/template-chat.js: 447.2 kB · total 18.7 dtk
```

(Satu baris peringatan `rope_parameters` dari transformers saat memuat tokenizer Phi-4-mini dihapus dari kutipan; tidak memengaruhi
render.) Tuple aliran = (token dikirim, awalan dari cache, token baru diproses, token jawaban) per giliran.

```bash
python modules/m22-instruction-tuning/code/buat_aset_base_vs_chat.py
```

```text
field config yang berbeda: ['bos_token_id', 'eos_token_id', 'pad_token_id']
tulis assets/models/base-vs-chat.js: 56.9 kB
```

Di browser, `VAI.m22.selftest()` memeriksa perender JavaScript terhadap 168 render resmi di aset (168/168 identik) dan
tokenisasi browser terhadap 63 render SmolLM2, gpt-oss, dan Phi-4-mini (63/63 identik).

## 5. Proyek `llm_mini`

Dari folder `project/`:

```bash
python -m llm_mini.chat_template
```

```text
<|user|> hewan sari apa ? <|asisten|> hewan sari adalah kambing . <|akhir|>
   ids [88, 81, 5, 86, 3, 89, 81, 5, 78, 17, 2, 90] | mask [0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1] | dilatih 6/11
<|user|> agus tinggal di mana ? <|asisten|> agus tinggal di sawah . <|akhir|> <|user|> dewi tinggal di mana ? <|asisten|> dewi tinggal di dapur . <|akhir|>
   ids [88, 9, 80, 70, 87, 3, 89, 9, 80, 70, 35, 2, 90, 88, 8, 80, 70, 87, 3, 89, 8, 80, 70, 32, 2, 90] | mask [0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1] | dilatih 12/25
<|user|> budi membeli bola . siapa yang membeli bola ? <|asisten|> budi . <|akhir|>
   ids [88, 4, 55, 19, 2, 85, 68, 55, 19, 3, 89, 4, 2, 90] | mask [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1] | dilatih 3/13
<|user|> budi tinggal di mana ? <|asisten|> budi tinggal di sawah . <|akhir|> <|user|> kambing sari berwarna apa ? <|asisten|> kambing sari berwarna merah . <|akhir|>
   ids [88, 4, 80, 70, 87, 3, 89, 4, 80, 70, 35, 2, 90, 88, 17, 5, 79, 86, 3, 89, 17, 5, 79, 38, 2, 90] | mask [0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1] | dilatih 12/25
<|user|> empat tambah dua sama dengan apa ? <|asisten|> empat tambah dua sama dengan enam . <|akhir|>
   ids [88, 47, 82, 45, 83, 84, 86, 3, 89, 47, 82, 45, 83, 84, 49, 2, 90] | mask [0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1] | dilatih 8/16
qa(1000, 7): target 17319, dilatih 7148, porsi 0.4127
```

```bash
python -m llm_mini.sft
```

```text
asisten_saja: param 29312 -> 29408 | loss pretrain 1.2948 | loss asisten uji 5.6327 -> 0.0943 | exact match 0.00 -> 0.83 | isi benar 0.83 | berhenti 0.00 -> 1.00 | 18.8 dtk
   loss training per 50 langkah: [(0, 5.3504), (50, 0.7095), (100, 0.4631), (150, 0.1953), (200, 0.0872), (250, 0.1925), (299, 0.0626)]
latih_semua: param 29312 -> 29408 | loss pretrain 1.2948 | loss asisten uji 5.6327 -> 0.2559 | exact match 0.00 -> 0.71 | isi benar 0.71 | berhenti 0.00 -> 1.00 | 14.6 dtk
   loss training per 50 langkah: [(0, 6.1514), (50, 0.9633), (100, 0.7719), (150, 0.7033), (200, 0.5743), (250, 0.6441), (299, 0.5088)]
tanpa_akhir: param 29312 -> 29408 | loss pretrain 1.2948 | loss asisten uji 5.6327 -> 1.482 | exact match 0.00 -> 0.00 | isi benar 0.87 | berhenti 0.00 -> 0.00 | 14.1 dtk
   loss training per 50 langkah: [(0, 4.0978), (50, 0.8214), (100, 0.4937), (150, 0.1869), (200, 0.0615), (250, 0.1584), (299, 0.042)]
```

Model `mini` M13 (V 88, T 32, 2 layer, 2 head, d 32), pretraining asap 300 langkah, tambah 3 special token, SFT 300 langkah pada
`qa(3000, 7)` (batch 32, AdamW lr 3·10⁻³, clip 1,0), evaluasi pada 200 percakapan `qa(200, 99)` (pasangan pertama). Angka riset
R22 dengan prototipe GPT-nya sendiri: 5,622 → 0,0775, EM 84% (asisten saja) dan 0,2375, EM 71% (latih semua); selisih kecil
karena `GPT` proyek (M13) berbeda inisialisasinya dari prototipe riset. Varian `tanpa_akhir` (tidak ada di riset) memperlihatkan
peringatan trl "the model may not learn to stop": loss training sehat, isi benar 87%, tetapi berhenti 0%.

```bash
python tests/test_smoke_sft.py          # atau: python -m pytest -q tests/test_smoke_sft.py
```

```text
LULUS test_render_and_mask
LULUS test_shifted_labels
LULUS test_resize_vocab
LULUS test_ignore_index_minus100
LULUS test_assistant_loss_decreases
total 24.88 dtk
```
