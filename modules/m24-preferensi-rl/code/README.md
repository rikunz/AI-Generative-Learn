# M24 · Kode pendamping — Belajar dari Preferensi & Reward: RLHF, DPO, GRPO

Semua skrip dijalankan dari folder modul dengan Python venv kursus (Python 3.12, torch 2.16.0+cpu, transformers 5.27.1,
trl 1.20.0, datasets 5.2.0, numpy 2.5.5) pada **25 Des 2026**. **Tidak ada training sungguhan.** Yang ada hanya
hitungan numpy, introspeksi, dan smoke test pada model mainan (GPT kursus preset `smoke` 8.256 parameter, Llama mini
berbobot acak 3.164.320 parameter) yang masing-masing selesai dalam hitungan detik. Waktu di bawah dari satu mesin
dengan beban paralel (beberapa agent berjalan bersamaan), jadi bisa berbeda di mesinmu. Impor `torch` bisa menunggu
slot (`[antrean] menunggu slot torch …` adalah pesan normal di mesin pembuat kursus).

```powershell
cd "d:\Thoriq\Courses\AI Generative\modules\m24-preferensi-rl"
$env:PYTHONIOENCODING = "utf-8"
..\..\.work\venv\Scripts\python.exe code\<nama>.py
```

| Berkas | Label | Isi | Waktu (dinding) |
|---|---|---|---|
| `reinforce_dari_nol.py` | `[dijalankan]` | contoh tiga aksi (gradien eksak = trik log-derivative = beda hingga), baseline dan varians, bandit REINFORCE dengan RNG mulberry32 yang sama dengan lab | < 1 dtk |
| `dpo_dari_nol.py` | `[dijalankan]` | loss Bradley–Terry, DPO satu pasangan, solusi optimal ber-KL, gradient descent DPO yang mendarat di \(\pi_{ref}e^{r/\beta}/Z\) | ±1 dtk |
| `grpo_mainan.py` | `[dijalankan]` | advantage kelompok (trl / populasi / tanpa skala), P(kelompok seragam), clip PPO, KL k3, GRPO tabular persis lab | < 1 dtk |
| `introspeksi_trl.py` | `[introspeksi]` | daftar trainer trl, default konfigurasi, signature trainer, `F.logsigmoid` vs `log(sigmoid)` | ±25–35 dtk (impor) |
| `dpo_trl.py` | `[smoke]` | `DPOTrainer` pada Llama mini acak: gagal tanpa `ref_model`, loss awal ln 2, lr 1e-6 vs 5e-3 | ±30–45 dtk (impor ±30) |
| `grpo_trl.py` | `[smoke]` | `GRPOTrainer` default (β 0) dan eksplisit (β 0,04 lewat path folder), `RewardTrainer` lr 1e-4 vs 1e-3 | ±30–80 dtk (sebagian besar impor dan pemuatan model; satu mesin, beban paralel) |
| `rl_proyek.py` | `[smoke]` | `project/llm_mini` (dpo.py, grpo.py) pada GPT preset `smoke`, tugas penjumlahan Bahasa Mini T6 | ±25–35 dtk |

Uji proyek milik modul ini: `project/tests/test_smoke_rl.py` (`[smoke]`, 4 uji). Jalankan dari folder `project/`:

```powershell
..\.work\venv\Scripts\python.exe -m pytest tests/test_smoke_rl.py -q -s --durations=0
```

Tokenizer `HuggingFaceTB/SmolLM2-135M-Instruct` dibaca dari cache `.work/cache/hf` dengan `HF_HUB_OFFLINE=1`; tidak ada
bobot yang diunduh. Di CPU, semua konfigurasi trl perlu `bf16=False` (default `bf16=None` berarti True bila fp16 tidak
diisi, dan di mesin tanpa GPU itu berakhir dengan `ValueError: Your setup doesn't support bf16/gpu`).

## reinforce_dari_nol.py `[dijalankan]`

```text
== contoh tiga aksi: theta = [ 1.  0. -1.]  r = [0.2 1.  0.5]
pi                  [0.665241 0.244728 0.090031]
E[R]                0.422792
gradien eksak       [-0.14821   0.141259  0.006951]
E[R grad log pi]    [-0.14821   0.141259  0.006951]
beda hingga         [-0.14821   0.141259  0.006951]

tanpa baseline: gradien per sampel (baris = aksi terpilih)
[[ 0.066952 -0.048946 -0.018006]
 [-0.665241  0.755272 -0.090031]
 [-0.33262  -0.122364  0.454985]]
  rata-rata berbobot pi = [-0.14821   0.141259  0.006951]   trace varians = 0.242657

baseline b = E[R]: gradien per sampel (baris = aksi terpilih)
[[-0.074582  0.054524  0.020058]
 [-0.383982  0.435949 -0.051966]
 [-0.051362 -0.018895  0.070257]]
  rata-rata berbobot pi = [-0.14821   0.141259  0.006951]   trace varians = 0.047946

== ascent dengan gradien eksak, lr 1
langkah  1: pi = [0.606268 0.29791  0.095821]  E[R] = 0.467075
langkah  5: pi = [0.306964 0.599427 0.093609]  E[R] = 0.707624
langkah 50: pi = [0.012157 0.976956 0.010888]  E[R] = 0.984831

== bandit empat jawaban: p = [0.2 0.9 0.5 0.4]  theta0 = [ 1.   0.  -1.   0.5]
pi0 = [0.473991 0.174371 0.064148 0.28749 ]  E[R] = 0.398802
trace varians eksak di theta0: tanpa baseline 0.303737, b = E[R] 0.152943

REINFORCE seed 24, lr 0,5, tanpa baseline
  lima langkah pertama (langkah, u1, jawaban, u2, reward, b): [(0, 0.33202, 'A', 0.963848, 0, 0.0), (1, 0.293911, 'A', 0.087727, 1, 0.0), (2, 0.525155, 'A', 0.116937, 1, 0.0), (3, 0.270736, 'A', 0.459449, 0, 0.0), (4, 0.877478, 'D', 0.783153, 0, 0.0)]
  pi sesudah 400 langkah: [0.002913 0.989694 0.004105 0.003288]  reward rata-rata 100 langkah terakhir: 0.86

REINFORCE seed 24, lr 0,5, baseline EMA 0,9
  lima langkah pertama (langkah, u1, jawaban, u2, reward, b): [(0, 0.33202, 'A', 0.963848, 0, 0.0), (1, 0.293911, 'A', 0.087727, 1, 0.0), (2, 0.525155, 'A', 0.116937, 1, 0.1), (3, 0.270736, 'A', 0.459449, 0, 0.19), (4, 0.877478, 'D', 0.783153, 0, 0.171)]
  pi sesudah 400 langkah: [0.003242 0.992737 0.002028 0.001993]  reward rata-rata 100 langkah terakhir: 0.87
```

Latihan 24.1 memakai opsi `--r`. Contoh `--r 0.2,1,2.0` (keluaran pertama):

```text
== contoh tiga aksi: theta = [ 1.  0. -1.]  r = [0.2 1.  2. ]
pi                  [0.665241 0.244728 0.090031]
E[R]                0.557838
gradien eksak       [-0.238048  0.10821   0.129839]
E[R grad log pi]    [-0.238048  0.10821   0.129839]
beda hingga         [-0.238048  0.10821   0.129839]
```

## dpo_dari_nol.py `[dijalankan]`

```text
== Bradley-Terry
r_w 1.2, r_l 0.4: P(w menang) = 0.689974  loss = 0.371101  dL/dr_w = -0.310026
r_w 0.8, r_l 0.8: P(w menang) = 0.500000  loss = 0.693147  dL/dr_w = -0.500000
r_w 0.4, r_l 1.2: P(w menang) = 0.310026  loss = 1.171101  dL/dr_w = -0.689974

== DPO satu pasangan: log pi_ref (w, l) = (-12; -11), log pi_theta = (-11,5; -11,8)
beta 0.1: z = 0.1300  loss = 0.630258  reward implisit = (0.0500; -0.0800)  bobot gradien sigma(-z) = 0.467546
beta 0.01: z = 0.0130  loss = 0.686668  reward implisit = (0.0050; -0.0080)  bobot gradien sigma(-z) = 0.496750
beta 0.5: z = 0.6500  loss = 0.420055  reward implisit = (0.2500; -0.4000)  bobot gradien sigma(-z) = 0.342990
beta 1.0: z = 1.3000  loss = 0.241008  reward implisit = (0.5000; -0.8000)  bobot gradien sigma(-z) = 0.214165

== kebijakan acuan dan reward tersembunyi
pi_ref = [0.428656 0.259993 0.157694 0.095646 0.058012]  r* = [ 0.   1.   0.5 -0.5  1.5]
beta 0.5: J(pi*) = 0.690491 = beta log Z = 0.690491; terbaik dari 2000 gangguan acak = 0.690442

== label lunak p_ij = sigma(r*_i - r*_j), 3.000 langkah, lr = 1/beta
beta 0.1: pi = [0.000002 0.029309 0.00012  0.       0.970569]  max|pi - pi_ref e^(r/beta)/Z| = 1.5e-11  KL = 2.669455  loss = 0.571344  reward implisit - r* = -1.218277 (sebaran 5.4e-11)
beta 0.5: pi = [0.107735 0.482834 0.107735 0.008843 0.292853]  max|pi - pi_ref e^(r/beta)/Z| = 1.1e-16  KL = 0.562138  loss = 0.571344  reward implisit - r* = -0.690491 (sebaran 1.6e-15)
beta 1.0: pi = [0.25018  0.412478 0.151742 0.033858 0.151742]  max|pi - pi_ref e^(r/beta)/Z| = 2.2e-16  KL = 0.160560  loss = 0.571344  reward implisit - r* = -0.538472 (sebaran 1.2e-15)

== label keras (deterministik)
beta 0.1: pi = [0. 0. 0. 0. 1.]  KL = 2.847102  loss = 0.026775
beta 1.0: pi = [0.000004 0.027969 0.000163 0.       0.971864]  KL = 2.675732  loss = 0.003211

optimum per pasangan dengan label lunak p = 0,7: beta * Delta* = logit(0,7) = 0.8473
  beta 0.1: Delta* = 8.4730 (rasio peluang relatif x4,784)
  beta 0.5: Delta* = 1.6946 (rasio peluang relatif x5)
  beta 1.0: Delta* = 0.8473 (rasio peluang relatif x2)
```

## grpo_mainan.py `[dijalankan]`

```text
== advantage kelompok (trl | populasi | tanpa skala)
[1, 0, 0, 1, 0, 0, 0, 0] 
    [ 1.619835 -0.539945 -0.539945  1.619835 -0.539945 -0.539945 -0.539945
 -0.539945] | [ 1.732051 -0.57735  -0.57735   1.732051 -0.57735  -0.57735  -0.57735
 -0.57735 ] | [ 0.75 -0.25 -0.25  0.75 -0.25 -0.25 -0.25 -0.25]
[1, 1, 1, 1] 
    [0. 0. 0. 0.] | [0. 0. 0. 0.] | [0. 0. 0. 0.]
[0, 0.5, 1] 
    [-0.9998  0.      0.9998] | [-1.224745  0.        1.224745] | [-0.5  0.   0.5]
[1, 0] 
    [ 0.707007 -0.707007] | [ 1. -1.] | [ 0.5 -0.5]
[0.2, 0.9, 0.4, 0.9, 0.1, 0.5] 
    [-0.880572  1.174096 -0.293524  1.174096 -1.174096  0.      ] | [-0.964901  1.286535 -0.321634  1.286535 -1.286535  0.      ] | [-0.3  0.4 -0.1  0.4 -0.4  0. ]

== P(kelompok seragam) = p^G + (1 - p)^G
p = 0.1: G=2: 0.820000  G=4: 0.656200  G=8: 0.430467  G=16: 0.185302  G=64: 0.001179
p = 0.3: G=2: 0.580000  G=4: 0.248200  G=8: 0.057714  G=16: 0.003323  G=64: 0.000000
p = 0.5: G=2: 0.500000  G=4: 0.125000  G=8: 0.007812  G=16: 0.000031  G=64: 0.000000

== objektif ter-clip min(rho*A, clip(rho, 0,8; 1,2)*A)
rho 1.3, A +1: nilai +1.20  gradien mengalir: tidak (cabang clip konstan)
rho 0.7, A +1: nilai +0.70  gradien mengalir: ya
rho 0.7, A -1: nilai -0.80  gradien mengalir: tidak (cabang clip konstan)
rho 1.3, A -1: nilai -1.30  gradien mengalir: ya
rho 1.1, A +1: nilai +1.10  gradien mengalir: ya

== estimator KL k3 = q - log q - 1, q = pi_ref/pi
q=0.5: 0.193147  q=0.9: 0.005361  q=1.0: 0.000000  q=1.1: 0.004690  q=2.0: 0.306853

== GRPO tabular, lr 0,5, seed 24, 60 langkah x 6 soal
G =  2: akurasi harapan sesudah langkah 1/5/10/20/40/60 = 0.1032 0.1158 0.1415 0.2209 0.6030 0.8452 | kelompok tanpa sinyal 236/360
G =  8: akurasi harapan sesudah langkah 1/5/10/20/40/60 = 0.1138 0.1772 0.3772 0.8350 0.9674 0.9814 | kelompok tanpa sinyal 181/360
   langkah 0, soal 3 + 4: jawaban [8, 7, 6, 3, 0, 4, 6, 3] reward [0, 1, 0, 0, 0, 0, 0, 0]
   advantage [-0.353453  2.474174 -0.353453 -0.353453 -0.353453 -0.353453 -0.353453
 -0.353453] 
   gradien theta [-0.044182  0.        0.       -0.088363 -0.044182  0.       -0.088363
  0.309272 -0.044182  0.      ]
G = 16: akurasi harapan sesudah langkah 1/5/10/20/40/60 = 0.1190 0.2295 0.4936 0.8845 0.9737 0.9862 | kelompok tanpa sinyal 154/360
```

## introspeksi_trl.py `[introspeksi]`

```text
trl 1.20.0 | torch 2.16.0+cpu | transformers 5.27.1
trainer level atas: ['AsyncGRPOTrainer', 'DPOTrainer', 'DistillationTrainer', 'GRPOTrainer', 'KTOTrainer', 'RLOOTrainer', 'RewardTrainer', 'SFTTrainer']
config level atas : ['AsyncGRPOConfig', 'DPOConfig', 'DatasetMixtureConfig', 'DistillationConfig', 'GRPOConfig', 'KTOConfig', 'ModelConfig', 'RLOOConfig', 'RewardConfig', 'SFTConfig']
ada PPOTrainer?   : False

DPOConfig: 139 field, 25 di luar TrainingArguments
  beta = 0.1
  loss_type = ['sigmoid']
  label_smoothing = 0.0
  learning_rate = 1e-06
  max_length = 1024
  precompute_ref_log_probs = False
  disable_dropout = True
  logging_steps = 10

GRPOConfig: 191 field, 77 di luar TrainingArguments
  num_generations = 8
  max_completion_length = 512
  beta = 0.0
  epsilon = 0.2
  epsilon_high = None
  num_iterations = 1
  loss_type = 'dapo'
  scale_rewards = 'group'
  importance_sampling_level = 'token'
  temperature = 1.0
  learning_rate = 1e-06
  remove_unused_columns = False
  mask_truncated_completions = False
  use_bias_correction_kl = True
  use_vllm = False
  num_generations_eval = None

RewardConfig: 125 field, 11 di luar TrainingArguments
  learning_rate = 0.0001
  max_length = 1024
  center_rewards_coefficient = None
  disable_dropout = True

DPOTrainer(model, ref_model, args, data_collator, train_dataset, eval_dataset, processing_class, compute_metrics, callbacks, optimizers, quantization_config, peft_config)

GRPOTrainer(model, reward_funcs, args, train_dataset, eval_dataset, processing_class, reward_processing_classes, callbacks, optimizers, quantization_config, peft_config, tools, rollout_func, environment_factory)

RewardTrainer(model, args, data_collator, train_dataset, eval_dataset, processing_class, compute_metrics, callbacks, optimizers, optimizer_cls_and_kwargs, preprocess_logits_for_metrics, quantization_config, peft_config)

logsigmoid logsigmoid(input) -> Tensor
F.logsigmoid     : [-0.6302582025527954, -0.6931471824645996, -30.0, -200.0, -1.9287498933537385e-22]
log(sigmoid(x))  : [-0.6302582025527954, -0.6931471824645996, -30.0, -inf, 0.0]
```

## dpo_trl.py `[smoke]`

```text
impor + tokenizer 31.2 dtk | vocab 49152 | parameter 3,164,320
tanpa ref_model: OSError - Repo id must use alphanumeric chars, '-', '_' or '.'. The name cannot start or end with '-' or '.' and the max

learning_rate=1e-06, 3 langkah (1.8 dtk)
  langkah 1 {'loss': 0.6931, 'rewards/chosen': 0.0, 'rewards/rejected': 0.0, 'rewards/margins': 0.0, 'rewards/accuracies': 0.0, 'logps/chosen': -21.3628}
  langkah 2 {'loss': 0.6931, 'rewards/chosen': -0.0, 'rewards/rejected': 0.0, 'rewards/margins': -0.0, 'rewards/accuracies': 0.5, 'logps/chosen': -21.5069}
  langkah 3 {'loss': 0.6932, 'rewards/chosen': -0.0, 'rewards/rejected': 0.0, 'rewards/margins': -0.0, 'rewards/accuracies': 0.0, 'logps/chosen': -21.777}

learning_rate=0.005, 15 langkah (5.3 dtk)
  langkah 1 {'loss': 0.6931, 'rewards/chosen': 0.0, 'rewards/rejected': 0.0, 'rewards/margins': 0.0, 'rewards/accuracies': 0.0, 'logps/chosen': -21.4729}
  langkah 5 {'loss': 0.6261, 'rewards/chosen': 0.0437, 'rewards/rejected': -0.0976, 'rewards/margins': 0.1414, 'rewards/accuracies': 1.0, 'logps/chosen': -21.0357}
  langkah 10 {'loss': 0.514, 'rewards/chosen': 0.2348, 'rewards/rejected': -0.173, 'rewards/margins': 0.4078, 'rewards/accuracies': 0.8889, 'logps/chosen': -19.125}
  langkah 15 {'loss': 0.4653, 'rewards/chosen': 0.3029, 'rewards/rejected': -0.237, 'rewards/margins': 0.5399, 'rewards/accuracies': 0.8889, 'logps/chosen': -18.444}

TOTAL 40.2 dtk
```

Pelajaran: loss langkah pertama tepat ln 2 karena kebijakan = acuan; learning rate default 1e-6 sengaja kecil untuk
LLM sungguhan sehingga tiga langkah mainan praktis tidak bergerak; lr 5e-3 hanya untuk membuktikan loss bisa turun.

## grpo_trl.py `[smoke]`

```text
GRPO default: beta=0.0 loss_type='dapo' scale_rewards='group' acuan dimuat=False (1.2 dtk)
  langkah 1 {'loss': 0.0, 'reward': 0.0, 'reward_std': 0.0, 'frac_reward_zero_std': 1.0, 'completions/mean_length': 8.0, 'completions/clipped_ratio': 1.0}
  langkah 2 {'loss': 0.0, 'reward': 0.0, 'reward_std': 0.0, 'frac_reward_zero_std': 1.0, 'completions/mean_length': 8.0, 'completions/clipped_ratio': 1.0}
  langkah 3 {'loss': 0.0, 'reward': 0.0, 'reward_std': 0.0, 'frac_reward_zero_std': 1.0, 'completions/mean_length': 8.0, 'completions/clipped_ratio': 1.0}

beta 0.04 + objek model dari config: OSError - Repo id must use alphanumeric chars, '-', '_' or '.'. The name cannot  ...
GRPO eksplisit (model = path folder): beta=0.04 loss_type='grpo' acuan dimuat=True (1.3 dtk)
  langkah 1 {'loss': 0.0, 'reward': 0.0, 'reward_std': 0.0, 'frac_reward_zero_std': 1.0, 'kl': 0.0, 'completions/mean_length': 8.0, 'completions/clipped_ratio': 1.0}
  langkah 2 {'loss': 0.0, 'reward': 0.0, 'reward_std': 0.0, 'frac_reward_zero_std': 1.0, 'kl': 0.0, 'completions/mean_length': 8.0, 'completions/clipped_ratio': 1.0}
  langkah 3 {'loss': 0.0, 'reward': 0.0, 'reward_std': 0.0, 'frac_reward_zero_std': 1.0, 'kl': 0.0, 'completions/mean_length': 8.0, 'completions/clipped_ratio': 1.0}

RewardTrainer learning_rate=0.0001, 15 langkah (1.9 dtk)
  langkah 1 {'loss': 0.7193, 'accuracy': 0.3333, 'margin': -0.0504}
  langkah 5 {'loss': 0.7078, 'accuracy': 0.3333, 'margin': -0.0267}
  langkah 10 {'loss': 0.6986, 'accuracy': 0.3333, 'margin': -0.0072}
  langkah 15 {'loss': 0.6946, 'accuracy': 0.3333, 'margin': 0.0016}

RewardTrainer learning_rate=0.001, 15 langkah (1.8 dtk)
  langkah 1 {'loss': 0.7193, 'accuracy': 0.3333, 'margin': -0.0504}
  langkah 5 {'loss': 0.6216, 'accuracy': 0.5556, 'margin': 0.1649}
  langkah 10 {'loss': 0.5029, 'accuracy': 0.8889, 'margin': 0.4507}
  langkah 15 {'loss': 0.4364, 'accuracy': 0.8889, 'margin': 0.6498}

TOTAL 28.8 dtk
```

Pelajaran: (1) model acak tidak pernah menjawab benar → semua kelompok seragam → `frac_reward_zero_std` = 1, loss 0,
gradien 0. Itu bukan bug. (2) `GRPOTrainer` tidak punya argumen `ref_model`; dengan β > 0 acuan dimuat ulang dari
`model.config._name_or_path`, jadi model dari config harus disimpan ke folder dan diberikan sebagai path.
(3) `completions/clipped_ratio` = 1: semua jawaban terpotong di `max_completion_length` = 8.

## rl_proyek.py `[smoke]`

```text
A. GRPO dari bobot acak (G 8, beta 0, lr 3e-3, 150 langkah)
   parameter 8256 | P(benar) awal 0.0113
   (langkah, P(benar), frac_reward_zero_std): [(0, 0.0113, None), (25, 0.0188, 0.875), (50, 0.0538, 0.5), (75, 0.118, 0.375), (100, 0.1516, 0.375), (125, 0.174, 0.6875), (150, 0.2125, 0.5625)] 7.8 dtk
   jawaban teratas di 55 soal: [('sembilan', 33), ('tujuh', 19), ('lima', 2)]

B. SFT pemanasan 100 langkah lalu GRPO (G 8, beta 0, lr 3e-3, 150 langkah)
   P(benar) sesudah SFT 0.4543 | jawaban teratas [('sembilan', 19), ('enam', 10), ('tujuh', 6)]
   (langkah, P(benar), frac_reward_zero_std): [(0, 0.4543, None), (25, 0.5095, 0.125), (50, 0.6031, 0.0625), (75, 0.6678, 0.125), (100, 0.6569, 0.375), (125, 0.7136, 0.3125), (150, 0.7697, 0.5625)] 5.8 dtk

C. Resep B dengan lr 1e-2 (lebih besar)
   (langkah, P(benar), frac_reward_zero_std): [(0, 0.4543, None), (25, 0.2909, 0.375), (50, 0.2749, 0.375), (75, 0.1415, 0.5625), (100, 0.2034, 0.875), (125, 0.263, 0.5), (150, 0.3141, 0.625)] 7.5 dtk
   jawaban teratas di 55 soal: [('delapan', 20), ('empat', 19), ('enam', 16)]

D. DPO dari bobot acak (256 pasangan benar vs salah, beta 0,1, lr 1e-2, 100 langkah, batch 64)
   (langkah, margin, log-rasio disukai, log-rasio ditolak, akurasi pasangan, P(benar)):
   [(0, 0.0, 0.0, 0.0, 0.0, 0.0113), (25, 1.722, 0.555, -1.167, 0.672, 0.0847), (50, 4.673, 1.412, -3.261, 0.754, 0.1452), (75, 11.762, 1.603, -10.159, 0.875, 0.258), (100, 20.26, 1.589, -18.671, 0.941, 0.3366)] 2.9 dtk

TOTAL 24.1 dtk (tanpa waktu impor)
```

Pelajaran: dari bobot acak, P(benar) awal ≈ 1/88 sehingga hampir semua kelompok seragam salah; GRPO 150 langkah hanya
mencapai 0,2125 dan jawaban teratasnya menumpuk di jumlah yang paling sering benar. Dengan SFT pemanasan lebih dulu,
GRPO yang sama mencapai 0,7697. Learning rate 1e-2 tidak stabil untuk RL pada model ini. Pada DPO, margin terutama
datang dari menurunkan log-rasio jawaban ditolak (−18,671) dibanding menaikkan yang disukai (+1,589); ini pengamatan
model mainan, bukan klaim umum.

## project/tests/test_smoke_rl.py `[smoke]`

```text
..
GRPO: P(benar) acak 0.0113, sesudah SFT 0.4543 -> [(0, 0.4543, None), (25, 0.5095, 0.125), (50, 0.6031, 0.0625), (75, 0.6678, 0.125), (100, 0.6569, 0.375), (125, 0.7136, 0.3125), (150, 0.7697, 0.5625)] 9.4s
.
DPO (step, margin, log-rasio disukai, log-rasio ditolak, akurasi pasangan, P(benar)): [(0, 0.0, 0.0, 0.0, 0.0, 0.0113), (25, 1.722, 0.555, -1.167, 0.672, 0.0847), (50, 4.673, 1.412, -3.261, 0.754, 0.1452), (75, 11.762, 1.603, -10.159, 0.875, 0.258), (100, 20.26, 1.589, -18.671, 0.941, 0.3366)] 2.1s
.
============================== slowest durations ==============================
9.39s call     tests/test_smoke_rl.py::test_grpo_reward_naik
2.08s call     tests/test_smoke_rl.py::test_dpo_margin_naik
0.02s call     tests/test_smoke_rl.py::test_dpo_loss_angka
0.02s call     tests/test_smoke_rl.py::test_grpo_advantage_angka

(8 durations < 0.005s hidden.  Use -vv to show these durations.)
4 passed in 17.48s
```

Waktu sesi pytest di mesin pembuat: 17,5 dtk (mesin lengang) sampai 69 dtk (impor menunggu slot torch karena agent lain).
Komputasi uji sendiri 11–23 dtk.
