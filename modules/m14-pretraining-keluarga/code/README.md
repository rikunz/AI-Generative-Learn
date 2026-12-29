# M14 · Kode pendamping — Paradigma Pretraining

Semua skrip dijalankan dari folder modul (`modules/m14-pretraining-keluarga/`) dengan Python venv kursus:

```bash
cd "d:/Thoriq/Courses/AI Generative/modules/m14-pretraining-keluarga"
PY=../../.work/venv/Scripts/python.exe        # Python 3.12, torch 2.16.0+cpu, transformers 5.27.1
export PYTHONIOENCODING=utf-8                  # cetak teks non-ASCII ke pipe di Windows
```

Tidak ada training di folder ini. Semua skrip berjalan di CPU: hitungan murni, introspeksi, atau **inferensi** model publik kecil yang bobotnya sudah ada di cache Hugging Face kursus (`HF_HOME=.work/cache/hf`). Skrip yang memuat model memasang `HF_HUB_OFFLINE=1` bila belum diatur, jadi tidak menyentuh jaringan.

| Berkas | Tingkat | Isi | Waktu (satu mesin, beban paralel) |
|---|---|---|---|
| `tiga_objektif.py` | [dijalankan] | contoh training causal LM, masked LM (aturan BERT 80/10/10), span corruption T5; tabel target per sekuens; matriks visibilitas | ±0,4 s, tanpa torch |
| `mlm_loss.py` | [dijalankan] | loss MLM hanya di posisi ter-mask (0,65865 vs 0,43899) dan jumlah target acak `DataCollatorForLanguageModeling` | ±6 s |
| `param_blok.py` | [dijalankan] | 12 blok BERT-base = 12 blok GPT-2 small = 85.054.464 parameter; bobot BERT sebagai `BertLMHeadModel`; porsi embedding mmBERT-small | ±12 s (empat kali memuat model) |
| `pipeline_v5.py` | [dijalankan] | `pipeline("fill-mask")` dan task seq2seq yang sudah dihapus di transformers v5 | ±8 s |
| `fillmask_cpu.py` | [dijalankan] | 10 tebakan teratas BERT-base dan mmBERT-small untuk 40 kalimat + GPT-2 konteks kiri → `out/fillmask.json` | ±20 s dari cache |
| `icl_cpu.py` | [dijalankan] | kurva in-context learning (k = 0, 1, 2, 4, 8) → `out/icl_<model>_<tugas>.json` | GPT-2 ±40 s per dua tugas; SmolLM2 ±2–2,5 menit per tugas |
| `buat_aset.py` | [dijalankan] | kemas `out/*.json` menjadi `assets/models/fillmask-contoh.js` dan `assets/models/icl-kurva.js` | ±0,2 s |

Semua angka di bawah adalah keluaran nyata pada 25 Des 2026 dan sama dengan angka di halaman modul serta vektor uji riset R14.

---

## 1. `tiga_objektif.py` — tiga objektif pada satu kalimat

RNG mulberry32 dari `project/llm_mini/rng.py` (kembar `TXT.rng` di browser), pembulatan `floor(x + 0.5)`. Algoritma mengikuti `create_pretraining_data.py` (BERT) dan `random_spans_noise_mask` (T5, `random_roll=False`). Selftest lab (`VAI.m14.selftest()`) memeriksa vektor yang sama.

```text
$ $PY code/tiga_objektif.py
== Vektor uji (sama dengan selftest lab) ==
T=12 seed=1    MLM 2 {'4': 'MASK', '10': 'MASK'}
         T5 noise 2 span 1 [2]/[10] target: <extra_id_0> tua . </s>
T=12 seed=42   MLM 2 {'0': 'MASK', '2': 'acak:tidur'}
         T5 noise 2 span 1 [2]/[10] target: <extra_id_0> tua . </s>
T=12 seed=2026 MLM 2 {'2': 'MASK', '10': 'MASK'}
         T5 noise 2 span 1 [2]/[10] target: <extra_id_0> tua . </s>
T=11 seed=1    MLM 2 {'8': 'MASK', '9': 'MASK'}
         T5 noise 2 span 1 [2]/[9] target: <extra_id_0> week . </s>
T=11 seed=42   MLM 2 {'0': 'acak:tidur', '9': 'MASK'}
         T5 noise 2 span 1 [2]/[9] target: <extra_id_0> week . </s>
T=23 seed=2026 MLM 3 {'8': 'MASK', '17': 'MASK', '22': 'acak:book'}
         T5 noise 3 span 1 [3]/[20] target: <extra_id_0> menjawab pertanyaan . </s>
T=45 seed=7    MLM 7 {'12': 'acak:small', '19': 'MASK', '22': 'MASK', '31': 'MASK', '36': 'MASK', '38': 'MASK', '43': 'MASK'}
         T5 noise 7 span 2 [6, 1]/[5, 33] target: <extra_id_0> menemukan bahwa model yang dilatih menebak <extra_id_1> . </s>
kucing seed 3, d=0,5, m=2 → input : Kucing hitam <extra_id_0> atas kursi <extra_id_1> yang sudah <extra_id_2> </s>
                           target: <extra_id_0> itu tidur di <extra_id_1> kayu <extra_id_2> tua . </s>
kasus tepi: T=1 MLM {'0': 'MASK'} | T=1 span {'galat': 'butuh minimal 2 token'} | T=2 span <extra_id_0> dunia </s>
pembulatan T=30: floor(4,5 + 0,5) = 5  vs  Python round(4.5) = 4

== Target belajar per sekuens (p = d = 0,15; m = 3) ==
    T   CLM  MLM noise span T5 tgt T5 in
    6     6    1     1    1      3     7
   12    12    2     2    1      4    12
   30    30    5     5    2      8    28
  128   128   19    19    6     26   116
  512   512   77    77   26    104   462
  568   568   85    85   28    114   512
 1024  1024  154   154   51    206   922
BERT dengan max_predictions_per_seq=20 pada T=128 → 19 target

== Matriks visibilitas T = 6 (jumlah sel bernilai 1) ==
encoder  36
decoder  21
encdec   93
prefix   24 baris 0 = [1, 1, 1, 0, 0, 0]
decoder T=12 → 78 | prefix P=T=6 → 36 | encdec S=10, T=4 → cross 40

ditulis: modules/m14-pretraining-keluarga/code/out/tiga_objektif.json
```

Mode coba sendiri (sama dengan lab bila seed dan parameternya sama):

```text
$ $PY code/tiga_objektif.py "Kucing hitam itu tidur di atas kursi kayu yang sudah tua ." --seed 42
T = 12  token: ['Kucing', 'hitam', 'itu', 'tidur', 'di', 'atas', 'kursi', 'kayu', 'yang', 'sudah', 'tua', '.']
CLM  : 12 target; tiga pertama: <bos> → Kucing; <bos> Kucing → hitam; <bos> Kucing hitam → itu
MLM  : 2 target {'0': 'MASK', '2': 'acak:tidur'}
       masukan: [MASK] hitam tidur tidur di atas kursi kayu yang sudah tua .
T5   : noise 2, span 1 (noise [2], bersih [10]); target total 4, input 12
       input : Kucing hitam itu tidur di atas kursi kayu yang sudah <extra_id_0> </s>
       target: <extra_id_0> tua . </s>

$ $PY code/tiga_objektif.py "a b c" --seed 1 --d 0.5 --m 1      # kasus tepi: span lebih banyak dari token bersih
T = 3  token: ['a', 'b', 'c']
CLM  : 3 target; tiga pertama: <bos> → a; <bos> a → b; <bos> a b → c
MLM  : 1 target {'2': 'MASK'}
       masukan: a b [MASK]
T5   : noise 2, span 2 (noise [1, 1], bersih [1, 0]); target total 5, input 4
       input : a <extra_id_0> <extra_id_1> </s>
       target: <extra_id_0> b <extra_id_1> c </s>
```

Pada kasus tepi terakhir, segmen bersih kedua kosong (seperti `_random_segmentation` T5 bila jumlah segmen melebihi jumlah token); lab memakai aturan yang sama.

## 2. `mlm_loss.py` — loss hanya di posisi ter-mask

```text
$ $PY code/mlm_loss.py
softmax posisi 1: [0.141, 0.5175, 0.1559, 0.1155, 0.07]
loss MLM (hanya posisi ter-mask) = 0.65865  (−ln 0,5175 = 0.6587)
loss bila semua posisi dihitung  = 0.43899  ← lebih kecil, tetapi salah ukur

18 token (16 non-spesial)
panggilan 0: 3 posisi berlabel | [CLS] the [MASK] sat on the mat because it was tired and [MASK] to sleep all afternoon [SEP]
panggilan 1: 3 posisi berlabel | [CLS] the cat sat on [MASK] mat because [MASK] was tired and wanted to sleep all afternoon [SEP]
panggilan 2: 5 posisi berlabel | [CLS] the cat sat on [MASK] [MASK] [MASK] it was tired [MASK] wanted to sleep all afternoon [SEP]

T = 512: target 77 → [MASK] 61.6, acak 7.7, tetap 7.7
Bernoulli (collator): rata-rata 76.8, simpangan baku 8.08
```

## 3. `param_blok.py` — blok sama, mask berbeda

```text
$ $PY code/param_blok.py
[transformers] BertForMaskedLM LOAD REPORT from: google-bert/bert-base-uncased
  (cls.seq_relationship.*, bert.pooler.dense.* : UNEXPECTED — kepala NSP dan pooler, aman)
BERT-base   per blok 7,087,872 | 12 blok 85,054,464 | total BertForMaskedLM 109,514,298
            vocab 30522, posisi 512, is_decoder=False (mask penuh, dua arah)
GPT-2 small per blok 7,087,872 | 12 blok 85,054,464 | total GPT2LMHeadModel 124,439,808
            vocab 50257, posisi 1024 (mask kausal, segitiga bawah)
[transformers] BertLMHeadModel LOAD REPORT from: google-bert/bert-base-uncased  (empat kunci UNEXPECTED yang sama)
AutoModelForCausalLM + bobot BERT → BertLMHeadModel, is_decoder=True, 12 blok 85,054,464
mmBERT-small total 140,897,536 | embedding 98,304,384 = 69.8 % (vocab 256,000)
```

(Tabel LOAD REPORT transformers diringkas menjadi satu baris; baris progres "Loading weights" dihilangkan.)

## 4. `pipeline_v5.py` — fill-mask ada, task seq2seq lama dihapus

```text
$ $PY code/pipeline_v5.py
transformers 5.27.1 | 25 task tersedia
  france   0.9509   paris is the capital of france.
  algeria  0.0115   paris is the capital of algeria.
  morocco  0.0032   paris is the capital of morocco.
summarization         KeyError: 'The task summarization has been removed from transformers. Use the `text-generation` pipeline w…
translation           KeyError: 'The task translation has been removed from transformers. Use the `text-generation` pipeline wit…
text2text-generation  KeyError: 'The task text2text-generation has been removed from transformers. Use the `text-generation` pip…
question-answering    KeyError: 'The task question-answering has been removed from transformers. Use the `text-generation` pipel…
conversational        KeyError: "Unknown task conversational, available tasks are ['any-to-any', 'audio-classification', 'automa…
```

## 5. `fillmask_cpu.py` — aset `fillmask-contoh`

Model dan commit (dari `refs/main` cache lokal): `google-bert/bert-base-uncased` `86b5e0934494bd15c9632b12f734a8a67f723594` (Apache-2.0), `jhu-clsp/mmBERT-small` `abc32620dd4f6ab06f5fbe905dc25f310618e09f` (MIT), `openai-community/gpt2` `607a30d783dfa663caf39e06633721c8d4cfcd7e` (MIT). Lisensi disalin dari kartu model yang dicek riset R14 pada 24 Des 2026.

```text
$ $PY code/fillmask_cpu.py
google-bert/bert-base-uncased {'kelas': 'BertForMaskedLM', 'n_param': 109514298, 'mask_token': '[MASK]', 'vocab': 30522, 'sha': '86b5e0934494bd15c9632b12f734a8a67f723594', 'detik': 7.4}
jhu-clsp/mmBERT-small {'kelas': 'ModernBertForMaskedLM', 'n_param': 140897536, 'mask_token': '<mask>', 'vocab': 256000, 'sha': 'abc32620dd4f6ab06f5fbe905dc25f310618e09f', 'detik': 4.7}
BERT  en03: market 0.719, bakery 0.061, store 0.058
BERT  en04: hospital 0.777, bathroom 0.039, clinic 0.034
BERT  en01: dog 0.285, man 0.092, dogs 0.033
BERT  en02: dog 0.210, cat 0.101, bird 0.084
BERT  en11: france 0.951, algeria 0.012, morocco 0.003
GPT-2 en03 (kiri: 'She went to the'): hospital 0.088, police 0.053, doctor 0.031, bathroom 0.015
GPT-2 en04 (kiri: 'She went to the'): hospital 0.088, police 0.053, doctor 0.031, bathroom 0.015
mmBERT id01: supermarket 0.078, rumah 0.075, pasar 0.065
BERT  id01: ##pa 0.049, ##la 0.035, ##man 0.030
mmBERT id02: dokter 0.300, klinik 0.140, doktor 0.068
mmBERT id07: pesawat 0.339, bus 0.116, kereta 0.098
mmBERT id08: kereta 0.195, sepeda 0.192, pesawat 0.131
mmBERT en11: France 0.915, Europe 0.029
ditulis: fillmask.json
```

Latihan 14.2 memakai mode kalimat sendiri: `$PY code/fillmask_cpu.py --kalimat "Rina membeli ___ di apotek." --model jhu-clsp/mmBERT-small`.

## 6. `icl_cpu.py` — aset `icl-kurva`

Protokol: baris `X => Y` tanpa deskripsi tugas; k ∈ {0, 1, 2, 4, 8}; 2 sampel contoh acak per item untuk k > 0 (n = 80), k = 0 → n = 40; skor teacher forcing (argmax di setiap token jawaban); CI bootstrap persentil 95 % atas 40 item (2.000 resample, `numpy.random.default_rng(0)`). Commit: SmolLM2-135M `93efa2f097d58c2a74874c7e644dbc9b0cee75a2` (Apache-2.0), GPT-2 `607a30d…` (MIT).

```text
$ $PY code/icl_cpu.py openai-community/gpt2 ibu-kota,kata-kedua
openai-community/gpt2 ibu-kota [(0, 0.0, [0.0, 0.0]), (1, 0.65, [0.5125, 0.775]), (2, 0.6375, [0.5, 0.7625]), (4, 0.7125, [0.575, 0.8375]), (8, 0.65, [0.5125, 0.775])] 20 s
openai-community/gpt2 kata-kedua [(0, 0.025, [0.0, 0.075]), (1, 0.8, [0.6875, 0.9]), (2, 0.95, [0.9, 0.9875]), (4, 1.0, [1.0, 1.0]), (8, 0.9875, [0.9625, 1.0])] 36 s
ditulis: icl_gpt2_ibu-kota-kata-kedua.json (36.1 s)
$ $PY code/icl_cpu.py openai-community/gpt2 antonim,en-ke-id
openai-community/gpt2 antonim [(0, 0.0, [0.0, 0.0]), (1, 0.0, [0.0, 0.0]), (2, 0.0625, [0.0125, 0.125]), (4, 0.05, [0.0, 0.1125]), (8, 0.1, [0.025, 0.1878])] 19 s
openai-community/gpt2 en-ke-id [(0, 0.0, [0.0, 0.0]), (1, 0.0, [0.0, 0.0]), (2, 0.0, [0.0, 0.0]), (4, 0.0, [0.0, 0.0]), (8, 0.0, [0.0, 0.0])] 37 s
ditulis: icl_gpt2_antonim-en-ke-id.json (37.2 s)
$ $PY code/icl_cpu.py HuggingFaceTB/SmolLM2-135M ibu-kota,kata-kedua
HuggingFaceTB/SmolLM2-135M ibu-kota [(0, 0.0, [0.0, 0.0]), (1, 0.8125, [0.7, 0.9]), (2, 0.8125, [0.7, 0.9]), (4, 0.875, [0.775, 0.9625]), (8, 0.825, [0.7, 0.925])] 156 s
HuggingFaceTB/SmolLM2-135M kata-kedua [(0, 0.0, [0.0, 0.0]), (1, 0.8125, [0.7125, 0.9]), (2, 0.975, [0.9375, 1.0]), (4, 0.9875, [0.9625, 1.0]), (8, 1.0, [1.0, 1.0])] 299 s
ditulis: icl_SmolLM2-135M_ibu-kota-kata-kedua.json (299.1 s)
$ $PY code/icl_cpu.py HuggingFaceTB/SmolLM2-135M antonim,en-ke-id
HuggingFaceTB/SmolLM2-135M antonim [(0, 0.0, [0.0, 0.0]), (1, 0.025, [0.0, 0.0625]), (2, 0.65, [0.5375, 0.7625]), (4, 0.9625, [0.9125, 1.0]), (8, 0.9875, [0.9625, 1.0])] 115 s
HuggingFaceTB/SmolLM2-135M en-ke-id [(0, 0.0, [0.0, 0.0]), (1, 0.0, [0.0, 0.0]), (2, 0.0, [0.0, 0.0]), (4, 0.0, [0.0, 0.0]), (8, 0.0, [0.0, 0.0])] 251 s
ditulis: icl_SmolLM2-135M_antonim-en-ke-id.json (251.1 s)
```

Detik di tiap baris adalah waktu kumulatif sejak proses mulai. Catatan jujur: dua proses SmolLM2 di atas (dua tugas per proses) berjalan 266–306 detik, melewati pedoman ±3 menit per proses kursus; per tugas ±115–156 detik. **Jalankan SmolLM2 satu tugas per proses** (`… SmolLM2-135M kata-kedua`, dst.); hasilnya identik karena setiap prompt dan batch ditentukan seed. Semua angka sama persis dengan sidecar riset R14 (24 Des 2026).

## 7. `buat_aset.py` — kemas aset

```text
$ $PY code/buat_aset.py
assets/models/fillmask-contoh.js: 45,145 byte, sha256 JSON 95e36b302a96910691e3ddf72a0158be2cc4a951a6692bc66d9e703592eb5f4d
assets/models/icl-kurva.js: 26,883 byte, sha256 JSON b68051cdbdd531ef37f1d8f1b739993897c9ec42f600b8ea10581ceea794abba
```

## Fungsi yang dipakai dan kartunya

`AutoModelForMaskedLM`, `AutoModelForCausalLM`, `AutoModelForSeq2SeqLM`, `pipeline`, `DataCollatorForLanguageModeling`, dan `PreTrainedTokenizerBase.encode` dijelaskan di kartu fungsi modul ini (signature dari `inspect.signature`, transformers 5.27.1). Fungsi lain mengikuti kartu modul pemiliknya: tokenizer (M06), `torch.softmax`/`log_softmax`/`F.cross_entropy` (M03), `torch.tensor`/`arange` (M02), `torch.topk` (M09), `torch.inference_mode` (M13), optimizer dan `clip_grad_norm_` (M05), `torch.set_num_threads` (M00). `generate` dipakai `icl_cpu.py` hanya untuk contoh keluaran 6 token; kartunya milik M26.
