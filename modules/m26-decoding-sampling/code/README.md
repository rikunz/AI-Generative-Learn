# M26 · Kode pendamping — Decoding, Sampling & Structured Output

Semua script dijalankan dari folder ini dengan Python venv kursus (Windows, CPU, torch 2.16.0+cpu, transformers 5.27.1,
xgrammar 0.2.9, numpy 2.5.5). Model: `karpathy/tinyllamas` stories260K (lisensi MIT), dimuat dari cache Hugging Face
`.work/cache/hf` (diunduh otomatis bila belum ada, ±1,06 MB). Tidak ada training: semua kode hanya inferensi CPU.

```bash
cd "d:/Thoriq/Courses/AI Generative/modules/m26-decoding-sampling/code"
PY="../../../.work/venv/Scripts/python.exe"
export PYTHONIOENCODING=utf-8      # Windows: vocabulary tok512 memuat karakter non-ASCII
```

| Berkas | Isi | Tingkat verifikasi | Waktu (satu mesin, beban paralel) |
|---|---|---|---|
| `m26_util.py` | pembantu: muat stories260K, tokenizer tok512, GPT kursus, LlamaForCausalLM (permutasi Q/K) | dipakai script lain | — |
| `sampling_dari_nol.py` | sampler numpy vs warper transformers, contoh 8 token, enam vektor paritas JS ↔ Python | [dijalankan] | 2–15 dtk |
| `constrained_json.py` | xgrammar (JSON Schema, regex) + DFA tulis tangan K1–K3 | [dijalankan] | 10–25 dtk |
| `speculative_sim.py` | bukti kesetaraan (eksak + Monte Carlo), 260K + draft bigram | [dijalankan] | 30–60 dtk (+ ±2,5 menit dengan `--bangun-korpus`) |
| `determinisme.py` | float tidak asosiatif, batch variance, perbedaan implementasi, RNG ber-seed | [dijalankan] | < 10 dtk |
| `hf_generate.py` | `model.generate`: default v5, LogitsProcessor kustom, TextStreamer, logprobs, prompt lookup | [dijalankan] | 5–20 dtk |
| `test_generate.py` | uji `project/llm_mini/generate.py` (7 uji) | [dijalankan] | 5–20 dtk |

Angka acuan: `research/R26-decoding-sampling.md` §7 dan sidecar `research/data/R26-decoding-sampling.json`. Lab di
`../labs.js` memakai algoritma yang sama di JavaScript; `VAI.m26.selftest()` di halaman mengecek angka yang sama.

## sampling_dari_nol.py

```bash
$PY sampling_dari_nol.py
```

Keluaran nyata (26 Des 2026):

```text
8 token, T 0,7 → top-k 5 → top-p 0,8 : [0.6961, 0.3039, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
  transformers                         : [0.6961, 0.3039, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0] | selisih maks 5.1e-08
  urutan dibalik (top-p dulu, lalu T)  : [0.609, 0.2659, 0.0675, 0.0577] → 4 token

paritas dengan transformers (512 logit 260K):
  prompt                  T   k     p  min-p  rep  tersisa np/tf  selisih maks
  Once upon a time      0.7  50   0.9    0.0  1.0       1/1            0.0e+00
  Once upon a time      1.3   0  0.95   0.05  1.3       2/2            6.6e-08
  Once upon a time      1.0  20   1.0    0.1  1.0       1/1            0.0e+00
  Once upon a time      0.5   0   0.5    0.0  1.1       1/1            0.0e+00
  Lily and Ben were     0.7  50   0.9    0.0  1.0       5/5            2.6e-07
  Lily and Ben were     1.3   0  0.95   0.05  1.3      18/18           4.8e-08
  Lily and Ben were     1.0  20   1.0    0.1  1.0       5/5            5.3e-08
  Lily and Ben were     0.5   0   0.5    0.0  1.1       1/1            0.0e+00
  Tom had a red ball    0.7  50   0.9    0.0  1.0       3/3            6.5e-08
  Tom had a red ball    1.3   0  0.95   0.05  1.3       9/9            7.5e-08
  Tom had a red ball    1.0  20   1.0    0.1  1.0       2/2            3.9e-09
  Tom had a red ball    0.5   0   0.5    0.0  1.1       1/1            0.0e+00
  selisih maks seluruhnya 2.6e-07 (float64 numpy vs float32 transformers)

vektor paritas R26 §7.1 (sama persis dengan LM.generate di browser):
  'Once upon a time'     seed 1948  {'T': 1.0}  u0 0.2781669179  ids [432, 383, 286, 261, 268, 420, 327, 416, 280, 294]
      ', there was a brown cat named Tiny. Tiny loved to eat golf. One day, they saw a small bo'
  'Once upon a time'     seed 1948  {'T': 0.8, 'k': 20}  u0 0.2781669179  ids [432, 383, 286, 261, 268, 420, 327, 416, 298, 315]
      ', there was a brown girl named Sue. Sue loved to play outside in the park. She had a fac'
  'Once upon a time'     seed 7     {'T': 1.0, 'p': 0.9}  u0 0.0117047532  ids [432, 383, 286, 261, 376, 298, 315, 421, 395, 317]
      ", there was a little girl named Lily. She loved to play with her toys. One day, Lily's m"
  'Lily and Ben were'    seed 42    {'T': 1.2, 'mp': 0.1}  u0 0.6011037519  ids [337, 299, 335, 265, 315, 267, 422, 419, 426, 342]
      ' playing with their toys. They were running and marching a big trees. Ben and Lily wante'
  'Lily and Ben were'    seed 1     {'T': 0}  u0 0.6270739406  ids [337, 299, 322, 265, 282, 295, 433, 426, 342, 397]
      ' playing in the park. They liked to play with their toys and run around the park. They s'
  'Tom had a red ball'   seed 3     {'T': 0.7, 'k': 40, 'p': 0.95, 'mp': 0.05, 'rep': 1.1}  u0 0.7202267838  ids [426, 346, 397, 355, 267, 337, 335, 345, 267, 422]
      '. He liked to play with his toys and make it flowers. One day, he saw a big cat on the g'

selesai dalam 1.7 s
```

Catatan: logit di sini berasal dari kelas GPT kursus (torch), bukan dari forward numpy riset, sehingga selisih
maksimum 12 setelan 2,6·10⁻⁷ (riset R26: 1,5·10⁻⁷). Jumlah token tersisa identik di 12/12 setelan.

## constrained_json.py

```bash
$PY constrained_json.py
```

```text
(1) xgrammar 0.2.9 pada LlamaForCausalLM 260K
   json   : {"nama": "Yes, it'", "umur": 30}
   tanggal: 30-05-2000
   kompilasi skema 0.019 s · bitmask (1, 16) torch.int32 · token sah di awal JSON: ['<0x7B>']
(2) DFA tulis tangan (llm_mini.generate.DFAConstraint) pada GPT kursus, greedy
   K1: ' green.'                        token [298, 420, 411, 411, 416, 426]  final True
       sah di langkah 0: 6 token · massa sah 6 langkah pertama: 1.3e-01 3.6e-01 2.0e-05 5.5e-03 2.8e-06 3.3e-01
       tanpa kekangan: ' a big, red colorf'
   K2: '30-05-2000'                     token [472, 477, 464, 477, 480, 464]…  final True
       sah di langkah 0: 8 token · massa sah 6 langkah pertama: 9.3e-07 2.7e-03 1.5e-04 4.5e-05 9.5e-04 1.0e-03
       tanpa kekangan: ' a big park. It was a'
   K3: '{"nama": "Yes", "umur": 30}'    token [126, 436, 416, 412, 423, 412]…  final True
       sah di langkah 0: 1 token · massa sah 6 langkah pertama: 9.7e-12 2.6e-04 5.1e-07 1.5e-02 3.4e-04 6.3e-03
       tanpa kekangan: ' was a big, red ball. She'
selesai dalam 20.1 s
```

Hasil JSON xgrammar berbeda dari K3 karena skemanya berbeda (`maxLength 8` mengizinkan koma dan apostrof); regex
tanggal memberi string yang sama persis dengan DFA tulis tangan K2.

## speculative_sim.py

```bash
$PY speculative_sim.py                  # tambahkan --bangun-korpus untuk membangkitkan ulang korpus draft (±2,5 menit)
```

```text
V = 5 acak: β = Σ min(p, q) = 0.6984 · selisih maks |keluaran − p| = 1.7e-16
contoh tangan: terima [1.0, 0.5, 1.0] · β 0.7 · keluaran [0.5, 0.3, 0.2]
Monte Carlo 200,000 token (k = 3): selisih maks transisi empiris vs P = 0.0028
draft: 212 konteks, 3,935 entri, 19,997 token korpus

260K + draft bigram, rata-rata 5 prompt (seed 100–104, 60 token):
  mode            k  token/verifikasi   α diterima/dievaluasi
  greedy          1             1.393                   0.393
  greedy          2             1.576                   0.402
  greedy          4             1.673                   0.411
  sampling T 1    1             1.277                   0.277
  sampling T 1    2             1.416                   0.316
  sampling T 1    4             1.502                   0.337
  greedy speculative (k 4) = greedy biasa untuk 60 token: True
  sampling T 1, k 4, seed 100: 40 verifikasi, 60 token → ', in a small, there was a little girl named Lily. She was a very reind'…
  α teoretis E[Σ min(p, q)] (T 1, 5 × 60 token): 0.335 → batas 1/(1 − α) = 1.504
selesai dalam 41.6 s
```

Dengan `--bangun-korpus` (dijalankan 26 Des 2026, total 203,7 dtk, bagian korpus 148 dtk), baris tambahannya:

```text
korpus dibangkitkan ulang: 19,997 token, 212 konteks, sama dengan sidecar: True (148 s)
```

Artinya tabel draft di sidecar riset (dibuat dengan forward numpy) bisa dibangun ulang persis dengan GPT kursus.
Token per verifikasi sama dengan riset R26 dan dengan lab-speculative di browser (tombol "Rata-rata 5 prompt").
Verifikasi memakai satu forward target atas k token draft; di CPU ini waktu jam dinding tidak mencerminkan percepatan
GPU, jadi yang dilaporkan adalah token per forward target.

## determinisme.py

```bash
$PY determinisme.py
```

```text
1. float32 tidak asosiatif:
   ((1e8 + 1) − 1e8) + 1 = 1.0   ·   ((1e8 − 1e8) + 1) + 1 = 2.0
2. jumlah 4.096 angka, urutan terbalik: selisih 7.63e-06 (identik: False)
3. batch variance: baris 0 dari x[:1] @ w vs x @ w (64 × 4.096 · 4.096 × 512): selisih maks 9.54e-05 (identik: False)
4. logit 260K "Once upon a time": numpy run.c vs GPT kursus (torch) selisih maks 8.58e-06; argmax sama: True
5. RNG ber-seed: dua Generator seed 1948 → [0, 1, 0, 1, 2, 2, 1, 0, 0, 0] dan [0, 1, 0, 1, 2, 2, 1, 0, 0, 0] (identik: True)
   torch.use_deterministic_algorithms tersedia: True (torch 2.16.0+cpu)
```

Angka butir 2–4 bergantung pada CPU, versi torch, dan jumlah thread (di sini 4).

## hf_generate.py

```bash
$PY hf_generate.py
```

```text
[transformers] Passing `generation_config` together with generation-related arguments=({'min_new_tokens', 'use_cache', 'max_new_tokens'}) is deprecated and will be removed in future versions. Please pass either a `generation_config` object OR all generation parameters explicitly, but not both.
transformers 5.27.1 · parameter unik 260,032
GenerationConfig(): temperature=None top_k=None top_p=None do_sample=None max_length=None
default efektif: {'do_sample': False, 'max_length': 20, 'temperature': 1.0, 'top_k': 50, 'top_p': 1.0, 'repetition_penalty': 1.0}
do_sample=True saja: entri hingga di scores[0] = 50 (top-k 50 aktif); panjang 25 = prompt 5 + 20; UserWarning max_length: True
greedy 40 token: ', there was a little girl named Lily. She loved to play outside in the park. One day, she saw a big, red ball.'
larang ' there': ', in a small house, a little girl named Lily went to'
TextStreamer stdout: ', there was a little girl named Lily. She loved to play outsid\n'
output_scores[0] hingga: 5 · output_logits[0] hingga: 512
token sampel      : [',', ' there', ' was', ' a', ' little', ' g']
logprob (scores)  : [-0.0066, -0.0172, -0.0017, -0.0, -0.1104, -0.2726] ← distribusi sesudah T 0,7 dan top-k 5
logprob (logits)  : [-0.0317, -0.0684, -0.016, -0.0008, -0.494, -0.4459] ← distribusi asli model
prompt lookup identik dengan greedy: True · assistant_model=m identik (20 token): True
```

Baris peringatan pertama ditulis transformers ke stderr (karena itu tercetak lebih dulu); script ini sendiri tidak
pernah memberi `generation_config` bersama kwargs generasi. Token sampel bergantung pada `torch.manual_seed(0)`;
logprob dari `scores` diukur terhadap distribusi yang sudah dipotong, dari `logits` terhadap distribusi asli.

## test_generate.py

```bash
$PY test_generate.py          # atau: $PY -m pytest -q test_generate.py
```

```text
LOLOS test_process_sama_dengan_transformers: 12 setelan, token tersisa sama, selisih maks 2.6e-07
LOLOS test_delapan_token: [0.6961; 0.3039]
LOLOS test_paritas_js: 6/6 vektor, 10 ID pertama identik
LOLOS test_kekangan: K1 ' green.' · K2 30-05-2000 · K3 {"nama": "Yes", "umur": 30}
LOLOS test_speculative_eksak: 200 pasangan (p, q) acak, selisih maks 2.2e-16
LOLOS test_greedy_speculative_sama: identik untuk 60 token; 1.848 token per verifikasi
LOLOS test_kasus_tepi: T = 0, logit negatif × θ, u = 0, semua termask → ValueError
7/7 lolos dalam 15.9 s
```

Lewat pytest: `7 passed, 7 warnings in 12.65s` (peringatan berasal dari library, bukan kegagalan uji). Uji ini
disimpan di `code/` karena `project/tests/` bukan milik M26.
