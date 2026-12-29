# Kode pendamping M23 — Fine-tuning Efisien: LoRA, QLoRA & Model Merging

Semua skrip dijalankan dari folder ini dengan Python venv kursus (`.work/venv`, Python 3.12, CPU), 25 Des 2026:
torch 2.16.0+cpu, transformers 5.27.1, peft 0.22.0, numpy 2.5.5, safetensors 0.8.0, huggingface_hub 2.8.0.
Model Hugging Face diambil dari cache kursus (`HF_HOME=.work/cache/hf`, `local_files_only=True`); tidak ada unduhan.
**Tidak ada training sungguhan** (CURRICULUM §5): skrip `[smoke]` hanya menjalankan beberapa langkah pada data mainan
atau satu kalimat untuk membuktikan kodenya berjalan. Waktu di bawah diukur di satu mesin dengan beban paralel
(empat agen berbagi CPU), jadi anggap sebagai rentang.

```bash
cd "modules/m23-peft-lora/code"
PY="../../../.work/venv/Scripts/python.exe"
export PYTHONIOENCODING=utf-8      # Windows: tanpa ini, skrip yang mencetak Δ, α, ‖ berhenti dengan UnicodeEncodeError di Git Bash atau saat keluaran dialirkan ke berkas
```

| Skrip | Tingkat verifikasi | Isi | Waktu |
|---|---|---|---|
| `delta_bobot.py` | `[dijalankan]` | selisih SmolLM2-135M → Instruct, SVD 35 matriks, JSON | ±17 dtk |
| `delta_fungsional.py` | `[dijalankan]` | ganti ΔW dengan rank-r, KL ke model instruct (inferensi) | ±80 dtk |
| `buat_aset_delta.py` | `[dijalankan]` | kemas dua JSON menjadi `assets/models/delta-finetune.js` | < 1 dtk |
| `lora_dari_nol.py` | `[smoke]` | `project/llm_mini/lora.py` pada GPT mini kursus | ±10 dtk |
| `lora_peft.py` | `[introspeksi]` + `[smoke]` | LoRA dengan peft pada SmolLM2-135M, merge, muat ulang | ±10–95 dtk |
| `skala_alpha.py` | `[dijalankan]` | langkah Adam pertama: skala α/r vs α/√r | < 1 dtk |
| `qlora_config.py` | `[tidak dijalankan: butuh GPU CUDA dan bitsandbytes]` | resep QLoRA; tanpa CUDA hanya mencetak konfigurasi dan estimasi memori | ±1 dtk + impor |
| `merging_mainan.py` | `[dijalankan]` | rata-rata, task arithmetic, TIES, DARE, Fisher; jebakan LoRA `linear` | < 1 dtk |
| `lora_lupa_mainan.py` | `[smoke]` | lupa katastrofik pada MLP mainan 1.218 parameter, 5 seed | ±40–85 dtk |

Smoke test proyek benang merah: `cd ../../../project && python -m pytest -q tests/test_smoke_lora.py` → `8 passed in 14.37s`.

---

## `delta_bobot.py` — seberapa low-rank update fine-tuning nyata? `[dijalankan]`

```bash
$PY delta_bobot.py            # lapis 0 7 15 22 29 × 7 proyeksi → out/delta.json
```

Keluaran nyata (25 Des 2026):

```text
base HuggingFaceTB/SmolLM2-135M@93efa2f 269,060,552 byte | ft HuggingFaceTB/SmolLM2-135M-Instruct@12fd25f 269,060,552 byte
matriks         shape        |ΔW|/|W|  tak-berubah%  r50  r90  r99 | galat r8  r16   r64 | W r90 | acak r90 galat16
L0.down_proj    [576, 1536]    0.0649     2.90       16  253  491 | 0.764 0.707 0.572 |   388 |   410 0.966
L0.gate_proj    [1536, 576]    0.0837     2.15       14  231  479 | 0.774 0.690 0.535 |   394 |   410 0.966
L0.up_proj      [1536, 576]    0.0701     2.70       12  209  461 | 0.756 0.670 0.513 |   396 |   410 0.966
L0.k_proj       [192, 576]     0.0436     3.77        4   23   94 | 0.550 0.396 0.150 |    31 |   140 0.905
L0.o_proj       [576, 576]     0.2331     0.70        6   52  206 | 0.629 0.496 0.281 |   180 |   294 0.948
L0.q_proj       [576, 576]     0.0590     2.67        5   37  187 | 0.599 0.458 0.234 |    65 |   294 0.949
L0.v_proj       [192, 576]     0.3278     0.44        2   22  106 | 0.464 0.360 0.167 |   130 |   140 0.906
L15.down_proj   [576, 1536]    0.0754     2.70      107  349  526 | 0.963 0.936 0.803 |   364 |   410 0.966
L15.gate_proj   [1536, 576]    0.0994     1.95       98  340  519 | 0.956 0.924 0.785 |   354 |   410 0.966
L15.up_proj     [1536, 576]    0.0796     2.62       97  334  515 | 0.955 0.923 0.782 |   381 |   410 0.966
L15.k_proj      [192, 576]     0.0857     2.27       27   99  162 | 0.881 0.798 0.475 |    92 |   140 0.905
L15.o_proj      [576, 576]     0.0697     2.86       43  194  369 | 0.880 0.831 0.628 |   213 |   294 0.948
L15.q_proj      [576, 576]     0.0942     2.06       48  194  364 | 0.916 0.862 0.641 |   173 |   294 0.948
L15.v_proj      [192, 576]     0.0655     3.03       34  117  176 | 0.885 0.822 0.541 |   135 |   140 0.905
L22.down_proj   [576, 1536]    0.0769     2.71      119  361  529 | 0.972 0.948 0.824 |   356 |   410 0.966
L22.gate_proj   [1536, 576]    0.1070     1.84      106  345  519 | 0.966 0.938 0.803 |   360 |   411 0.966
L22.up_proj     [1536, 576]    0.0835     2.57      104  341  517 | 0.966 0.937 0.799 |   379 |   410 0.966
L22.k_proj      [192, 576]     0.1044     1.93       33  106  164 | 0.906 0.833 0.515 |    91 |   140 0.905
L22.o_proj      [576, 576]     0.0732     2.79       63  221  388 | 0.940 0.898 0.703 |   198 |   294 0.949
L22.q_proj      [576, 576]     0.1057     1.76       57  209  377 | 0.938 0.889 0.678 |   162 |   294 0.948
L22.v_proj      [192, 576]     0.0575     3.54       38  120  177 | 0.908 0.846 0.563 |   125 |   140 0.905
L29.down_proj   [576, 1536]    0.0673     3.84       94  307  489 | 0.963 0.932 0.784 |   369 |   410 0.966
L29.gate_proj   [1536, 576]    0.1032     2.10      106  346  520 | 0.965 0.937 0.802 |   363 |   410 0.966
L29.up_proj     [1536, 576]    0.0763     2.93      108  347  521 | 0.965 0.938 0.805 |   375 |   410 0.966
L29.k_proj      [192, 576]     0.1129     2.19       28   96  158 | 0.881 0.803 0.470 |   111 |   140 0.905
L29.o_proj      [576, 576]     0.0537     4.32       48  189  361 | 0.928 0.872 0.641 |   220 |   294 0.948
L29.q_proj      [576, 576]     0.1136     2.02       50  197  365 | 0.923 0.870 0.652 |   206 |   294 0.948
L29.v_proj      [192, 576]     0.0416     4.95       34  115  175 | 0.904 0.831 0.533 |   137 |   140 0.906
L7.down_proj    [576, 1536]    0.0720     2.68      112  366  533 | 0.942 0.918 0.803 |   382 |   410 0.966
L7.gate_proj    [1536, 576]    0.0806     2.34      108  361  529 | 0.944 0.916 0.796 |   381 |   410 0.966
L7.up_proj      [1536, 576]    0.0706     2.73       97  348  523 | 0.926 0.898 0.776 |   394 |   410 0.966
L7.k_proj       [192, 576]     0.0638     3.10       21   93  160 | 0.846 0.752 0.436 |   109 |   140 0.905
L7.o_proj       [576, 576]     0.0790     2.29       10  142  335 | 0.718 0.658 0.480 |   225 |   294 0.949
L7.q_proj       [576, 576]     0.0751     2.58       38  185  363 | 0.887 0.826 0.604 |   225 |   293 0.948
L7.v_proj       [192, 576]     0.0664     2.82        8   86  164 | 0.698 0.627 0.391 |   123 |   140 0.906
rentang galat rank-16 lapis 15–29: 0.798–0.948 (acak 0.905–0.966)
elemen tak berubah: 0.44–4.95%
tulis out/delta.json (395,700 byte) · 35 matriks · 16.2 detik
```

Identik dengan sidecar riset `research/data/R23-peft-lora.json` (`delta_finetune_smollm2.ringkasan`), termasuk
pembanding acak (urutan matriks dan `default_rng(23)` sama dengan skrip riset). Skrip tidak mengimpor torch:
safetensors dibaca langsung dan bf16 dikonversi dengan geser 16 bit.

## `delta_fungsional.py` — berapa efek yang tersisa pada rank r? `[dijalankan]`

```bash
$PY delta_fungsional.py       # → out/fungsional.json
```

```text
contoh jawaban instruct: 'The capital of France is Paris.'
SVD 210 matriks selesai, 53.1 detik
rank   KL(instruct‖varian) nat/token   top-1 sama   NLL jawaban instruct
0          0.9663                   62.4%         1.7011
1          0.8258                   63.9%         1.5281
4          0.7166                   66.8%         1.4052
16         0.3711                   74.8%         1.0117
64         0.1495                   83.7%         0.7222
128        0.0719                   88.1%         0.6096
256        0.0208                   93.6%         0.5273
full       0.0000                  100.0%         0.4988
base murni 1.1262                   59.4%         1.9181
rank 16 menutup 61.6% celah KL rank 0
rank 64 menutup 84.5% celah KL rank 0
tulis out/fungsional.json · total 79.1 detik
```

Identik dengan sidecar riset (`delta_finetune_fungsional`). Bobot instruct dan base disimpan sebagai bf16 asli
(tanpa rugi) supaya puncak memori ±1,3 GB.

## `buat_aset_delta.py` — kemas aset lab `[dijalankan]`

```bash
$PY buat_aset_delta.py
```

```text
tulis ..\..\..\assets\models\delta-finetune.js · 335.4 kB · 35 matriks · 9 baris fungsional
```

Rincian sumber, lisensi (Apache-2.0), revisi, dan checksum: `assets/models/delta-finetune.NOTICE.md`.

## `lora_dari_nol.py` — LoRALinear buatan sendiri `[smoke]`

```bash
$PY lora_dari_nol.py
```

```text
gpt2 r=1: terlatih=1024 total=30336 (3.38%) · lapis LoRA=8 · init max|Δlogit|=0.0e+00 · langkah 1: max|∂L/∂A|=0.0e+00, min max|∂L/∂B|=5.1e-03, beku bergradien=0 · loss 4.4986→4.3584 · merge vs adapter=3.5e-07 · merge_lora=3.5e-07 · galat W unmerge=7.5e-09
gpt2 r=4: terlatih=4096 total=33408 (12.26%) · lapis LoRA=8 · init max|Δlogit|=0.0e+00 · langkah 1: max|∂L/∂A|=0.0e+00, min max|∂L/∂B|=3.5e-03, beku bergradien=0 · loss 4.4986→4.1983 · merge vs adapter=3.3e-07 · merge_lora=3.3e-07 · galat W unmerge=7.5e-09
gpt2 r=8: terlatih=8192 total=37504 (21.84%) · lapis LoRA=8 · init max|Δlogit|=0.0e+00 · langkah 1: max|∂L/∂A|=0.0e+00, min max|∂L/∂B|=4.0e-03, beku bergradien=0 · loss 4.4986→4.1244 · merge vs adapter=5.1e-07 · merge_lora=5.1e-07 · galat W unmerge=1.4e-08
llama r=1: terlatih=1104 total=29168 (3.78%) · lapis LoRA=10 · init max|Δlogit|=0.0e+00 · langkah 1: max|∂L/∂A|=0.0e+00, min max|∂L/∂B|=7.5e-04, beku bergradien=0 · loss 4.4922→4.3382 · merge vs adapter=3.4e-07 · merge_lora=3.4e-07 · galat W unmerge=7.5e-09
llama r=4: terlatih=4416 total=32480 (13.60%) · lapis LoRA=10 · init max|Δlogit|=0.0e+00 · langkah 1: max|∂L/∂A|=0.0e+00, min max|∂L/∂B|=9.2e-04, beku bergradien=0 · loss 4.4922→4.1749 · merge vs adapter=4.8e-07 · merge_lora=4.8e-07 · galat W unmerge=8.8e-09
llama r=8: terlatih=8832 total=36896 (23.94%) · lapis LoRA=10 · init max|Δlogit|=0.0e+00 · langkah 1: max|∂L/∂A|=0.0e+00, min max|∂L/∂B|=1.3e-03, beku bergradien=0 · loss 4.4922→4.0791 · merge vs adapter=4.5e-07 · merge_lora=4.5e-07 · galat W unmerge=1.4e-08
total 9.5 detik
```

## `lora_peft.py` — LoRA dengan peft `[introspeksi]` + `[smoke]`

```bash
$PY lora_peft.py              # opsi: --r 16 --targets q_proj v_proj · --offline-mini (LlamaConfig acak, tanpa cache)
```

```text
[introspeksi] torch 2.16.0+cpu · transformers 5.27.1 · peft 0.22.0
  get_peft_model (model: 'nn.Module', peft_config: 'PeftConfig', adapter_name: 'str' = 'default', mixed: 'bool' = False, autocast_adapter_dtype: 'bool' = True, revision: 'Optional[str]' = None, low_cpu_mem_usage: 'bool' = False) -> 'PeftModel | PeftMixedModel'
  PeftModel.from_pretrained (model: 'torch.nn.Module', model_id: 'Union[str, os.PathLike]', adapter_name: 'str' = 'default', is_trainable: 'bool' = False, config: 'Optional[PeftConfig]' = None, autocast_adapter_dtype: 'bool' = True, ephemeral_gpu_offload: 'bool' = False, low_cpu_mem_usage: 'bool' = False, key_mapping: 'Optional[dict[str, str]]' = None, strict_adapter_check: "Literal['warn', 'error', 'ignore']" = 'warn', **kwargs: 'Any') -> 'Self'
  LoraModel.merge_and_unload (self, progressbar: 'bool' = False, safe_merge: 'bool' = False, adapter_names: 'Optional[list[str]]' = None) -> 'torch.nn.Module'
  hasattr(PeftModel, 'merge_and_unload') = False
  LoraConfig() default: r=8 lora_alpha=8 lora_dropout=0.0 bias='none' init_lora_weights=True use_rslora=False
model HuggingFaceTB/SmolLM2-135M: 134,515,008 parameter · muat 1.3 s
  q,v r8           terlatih=   460,800  total= 134,975,808  0.3414% (penyebut peft)  0.3426% dari base
  7 proyeksi r8    terlatih= 2,442,240  total= 136,957,248  1.7832% (penyebut peft)  1.8156% dari base
  7 proyeksi r16   terlatih= 4,884,480  total= 139,399,488  3.5039% (penyebut peft)  3.6312% dari base
  7 proyeksi r64   terlatih=19,537,920  total= 154,052,928  12.6826% (penyebut peft)  14.5247% dari base
  "all-linear" r8  terlatih= 2,442,240  total= 136,957,248  1.7832% (penyebut peft)  1.8156% dari base
trainable params: 2,442,240 || all params: 136,957,248 || trainable%: 1.7832
  Linear: lora_A (8, 576) lora_B (576, 8) scaling {'default': 2.0}  |B|max awal 0.0
  init max|Δlogit| vs base: 0.0
  parameter bergradien: 420 · non-LoRA bergradien: 0
  3 langkah loss: [4.7043, 3.5733, 2.7847] · bobot base tidak berubah: True
  berkas adapter: {'README.md': 5206, 'adapter_config.json': 1257, 'adapter_model.safetensors': 9823216}
  merge_and_unload → LlamaForCausalLM, masih ada lora_: False
  max|Δlogit| merge vs adapter: 0.000202178955078125
  muat ulang: ada parameter requires_grad? False
  max|Δlogit| muat ulang vs adapter: 0.0
total 95.1 detik
```

Semua angka sama dengan riset R23 §4.1, kecuali `adapter_config.json` 1.257 byte (riset: 1.255): skrip ini
mencatat revisi base di konfigurasi. "total 95,1 detik" termasuk lima `copy.deepcopy` model 135M di bawah beban
paralel; tiga langkah training sendiri ±1 detik.

## `skala_alpha.py` — mengubah r tanpa mengubah α `[dijalankan]`

```bash
$PY skala_alpha.py
```

```text
r     α/r     α/√r    ‖Δh‖ α/r   ‖Δh‖ α/√r   (rata-rata 50 seed)
1     16      16          0.0905      0.0905
4     4       8           0.1057      0.2114
16    1       4           0.1090      0.4360
64    0.25    2           0.1148      0.9188
256   0.0625  1           0.1172      1.8745
```

Mengulang simulasi riset R23 §2.4 (verifikator riset tidak menjalankannya ulang): identik dengan sidecar `skala_alpha`.

## `qlora_config.py` — resep QLoRA `[tidak dijalankan: butuh GPU CUDA dan bitsandbytes]`

```bash
$PY qlora_config.py           # opsi: --model Qwen/Qwen3-8B --r 64
```

Di mesin pembuat kursus (tanpa GPU, bitsandbytes tidak terpasang) skrip hanya mencetak konfigurasi dan estimasi:

```text
BitsAndBytesConfig: {'bnb_4bit_quant_type': 'nf4', 'bnb_4bit_use_double_quant': 'True', 'bnb_4bit_compute_dtype': 'bfloat16', 'load_in_4bit': 'True'}
Estimasi Qwen/Qwen3-8B (tanpa aktivasi), LoRA r=64 semua linear: terlatih 174,587,904 parameter
  full    122.05 GiB
  lora     17.86 GiB
  qlora     8.26 GiB
lewati training: CUDA=False, bitsandbytes=False (QLoRA butuh GPU CUDA + bitsandbytes)
```

Bagian sesudah pemeriksaan CUDA (`from_pretrained(..., quantization_config=bnb)`, `prepare_model_for_kbit_training`,
`get_peft_model`) tidak pernah dijalankan; signature-nya diintrospeksi.

## `merging_mainan.py` — merging pada task vector mainan `[dijalankan]`

```bash
$PY merging_mainan.py
```

```text
Preset 1 (konflik nyata) — loss tugas 1 / tugas 2 / jumlah
  base θ₀ = 0              1.2923  1.1634  2.4557
  rata-rata (τ1+τ2)/2      0.6288  0.5635  1.1923
  task arithmetic λ=1      0.5673  0.6611  1.2284
  task arithmetic λ=0,6    0.5683  0.5272  1.0956
  TIES density 1,0         0.1243  1.5076  1.6319
  TIES density 0,5         0.1024  1.5164  1.6188
  DARE p=0,5 + rata-rata   0.8247  1.1394  1.9641
  Fisher (oracle)          0.4214  0.5041  0.9255
  spesialis: L1(τ1) = 0.0000, L2(τ1) = 2.2541; L2(τ2) = 0, L1(τ2) = 2.5151
  koordinat berkonflik tanda: 7 dari 12 · trim1 berisi 7 nilai (seri |0,4|)
  tanda terpilih TIES d=0,5: +−++−−+−++++
  θ TIES d=0,5: [ 0.9   -0.45   0.6    0.7   -0.6   -0.9    0.    -0.8    0.     0.475
  0.6    0.4  ]
Preset 4 (premis TIES) — loss tugas 1 / tugas 2
  rata-rata                1.18449  1.03130
  task arithmetic λ=1      0.05491  0.05654
  TIES density 0,3         0.04874  0.05578
  TIES density 1,0         0.42138  0.03623
  Fisher (oracle)          0.04820  0.05485
LoRA 2×2: ΔW eksak (cat) = [[0.5, 0.0], [0.0, 0.5]] | 'linear' (A, B dijumlah terpisah) = [[0.5, 0.5], [0.5, 0.5]]
```

Preset 4: L₂ task arithmetic dan TIES d = 1,0 berbeda 10⁻⁵ dari sidecar (0,05655; 0,03624) karena sidecar menyimpan
h dengan 5 desimal; skrip ini memakai nilai tersimpan itu.

## `lora_lupa_mainan.py` — lupa katastrofik pada model mainan `[smoke]`

```bash
$PY lora_lupa_mainan.py       # opsi: --seeds 1 (±15 detik)
```

```text
base (rata-rata 5 seed): acc A 0.988 · acc B 0.846
mode       terlatih  accB@25  accA@25  accB@300  accA@300  (sd accA@300)
r1              132    0.898    0.918     0.994     0.756  (0.093)
r2              264    0.923    0.870     0.994     0.732  (0.129)
r4              528    0.934    0.839     0.990     0.688  (0.120)
r8             1056    0.960    0.743     0.987     0.721  (0.137)
r16            2112    0.959    0.736     0.988     0.696  (0.129)
full           1218    0.931    0.920     0.994     0.728  (0.061)
r4+mix20        528    0.925    0.966     0.985     0.984  (0.004)
total 82.8 detik
```

Identik dengan rekaman riset (`rekaman_lora_live`). Lab `lab-lora-live` di halaman melatih versi JavaScript
(satu seed, RNG kursus) di browser; rekaman ini ditampilkan sebagai garis putus-putus.
