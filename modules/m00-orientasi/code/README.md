# M00 — kode pendamping

Skrip untuk modul **M00 Orientasi, Peta Jalan & Setup**. Semua dijalankan dari folder ini dengan venv kursus
(`.work/venv`, Python 3.12.10, Windows 11, CPU, torch 2.16.0+cpu, transformers 5.27.1, huggingface_hub 2.8.0)
pada **24 Des 2026**. Keluaran di bawah adalah keluaran nyata; path yang memuat nama folder pengguna dipersingkat
dengan `…`. Waktu CPU ditulis sebagai rentang karena mesin pembuat menjalankan beberapa agent paralel.

```bash
cd modules/m00-orientasi/code
../../../.work/venv/Scripts/python.exe <skrip>.py      # Windows (Git Bash); set PYTHONIOENCODING=utf-8 bila perlu
```

| Skrip | Tingkat verifikasi | Isi | Dipakai di bagian |
|---|---|---|---|
| `../../../project/check_env.py` | `[dijalankan]` | pemeriksaan lingkungan (milik M00, di `project/`) | 6 Setup |
| `cek_versi.py` | `[dijalankan]` | `TorchVersion` vs `str`, jebakan `"5.27.1" < "5.3"` | 5 Toolchain |
| `bukti_api.py` | `[dijalankan]` | API yang hilang di torch 2.16, transformers 5, hub 2, datasets 5 | 5 Toolchain |
| `hitung_param_gpt2.py` | `[dijalankan]` | 124.439.808 parameter GPT-2 small dengan tangan + cek `transformers` | 3 Peta anatomi |
| `ukur_matmul.py` | `[dijalankan]` | GFLOP/s perkalian matriks CPU; biaya 6N vs 2N | 2 Siklus hidup |
| `muat_di_mesinku.py` | `[dijalankan]` | kalkulator memori = lab "Muat di Mesinku?", 7 vektor uji | 4 Nama model |
| `urai_nama_model.py` | `[dijalankan]` | pengurai nama = lab "Pembaca Nama Model", 18 vektor uji | 4 Nama model |
| `unduh_dry_run.py` | `[dijalankan]` (butuh internet, hanya metadata) | `snapshot_download(..., dry_run=True)` | 6 Setup |
| `cek_resolusi_torch.py` | `[dijalankan]` (resolusi saja, butuh uv + internet) | apa yang dipasang `pip install torch` per platform | 6 Setup |
| `contoh_smoke.py` | `[smoke]` (≤ 60 detik) | bigram 7.744 parameter pada Bahasa Mini: loss awal = ln 88, loss turun | 9 Cara belajar |

Tidak ada skrip `[tidak dijalankan]` di modul ini. Training sungguhan tidak dijalankan di kursus ini (CURRICULUM §5).

---

## `project/check_env.py` — `[dijalankan]`

```text
> .work/venv/Scripts/python.exe project/check_env.py
Python      3.12.10  (…\.work\venv\Scripts\python.exe)
Sistem      Windows 11, AMD64
RAM         15.7 GiB total, 4.0 GiB tersedia
CPU logis   20, core fisik 14
OMP_NUM_THREADS 4
HF_HOME     …\.work\cache\hf

Paket:
  torch           2.16.0
  transformers    5.27.1
  tokenizers      0.23.3
  datasets        5.2.0
  accelerate      1.16.0
  peft            0.22.0
  trl             1.20.0
  safetensors     0.8.0
  huggingface_hub 2.8.0
  sentencepiece   0.2.3
  tiktoken        0.14.0
  einops          0.8.2
  torchinfo       1.8.0
  numpy           2.5.5
  scipy           1.18.1
  scikit-learn    1.10.0

torch       2.16.0+cpu, thread 4, CUDA tidak
akselerator tidak ada (CPU)
transformers 5.27.1
CLI hf      …\.work\venv\Scripts\hf.exe
Ruang kosong 145.1 GB di drive cache (D:\)

CATATAN: OMP_NUM_THREADS=4 membatasi thread torch (default tanpa variabel itu = core fisik = 14).

OK: pemeriksaan inti lolos.
```
Kode keluar 0; waktu dinding ±5 detik. "RAM tersedia" dan "Ruang kosong" berubah tiap kali dijalankan.

## `cek_versi.py` — `[dijalankan]`

```text
torch       : 2.16.0+cpu | tipe: TorchVersion
transformers: 5.27.1 | tipe: str
metadata    : torch 2.16.0 (tanpa akhiran +cpu)
torch.__version__ < "2.10"      -> False
"5.27.1" < "5.3" (string)       -> True
Version("5.27.1") < Version("5.3") -> False
torch        2.16.0 >= 2.6? True
transformers 5.27.1 >= 5.0? True
urut string : ['5.10.0', '5.27.1', '5.3', '5.9.2']
urut Version: ['5.3', '5.9.2', '5.10.0', '5.27.1']
komponen    : (2, 16, 0) | lokal: cpu | publik: 2.16.0
```

## `bukti_api.py` — `[dijalankan]`

```text
hasattr(torch.jit, 'script')                         False
hasattr(torch.jit, 'trace')                          False
torch.load(berkas berisi objek kustom)               UnpicklingError: Weights only load failed. This file can ...
torch.load(..., weights_only=False)                  dict
hasattr(transformers, 'AdamW')                       False
hasattr(transformers, 'AutoModelWithLMHead')         False
hasattr(PreTrainedTokenizerBase, 'encode_plus')      False
'evaluation_strategy' di TrainingArguments           False
'eval_strategy' di TrainingArguments                 True
'no_cuda' / 'use_cpu' di TrainingArguments           (False, True)
hasattr(huggingface_hub, 'HfFolder')                 False
hasattr(datasets, 'load_metric')                     False
'trust_remote_code' di load_dataset                  False
```

## `hitung_param_gpt2.py` — `[dijalankan]`

Model dibuat dari `GPT2Config()` bawaan dengan bobot acak (tanpa unduhan); hanya jumlah parameternya yang dihitung.

```text
ln_1 (gamma, beta)           1,536
attn.c_attn (Q,K,V)      1,771,776
attn.c_proj                590,592
ln_2 (gamma, beta)           1,536
mlp.c_fc                 2,362,368
mlp.c_proj               2,360,064
per blok                 7,087,872   x 12 = 85,054,464
wte + wpe + ln_f        39,385,344
total (tangan)         124,439,808
porsi embedding (wte+wpe): 31.65%
total (transformers)   124,439,808   cocok: True
```
Waktu dinding ±16 detik (sebagian besar untuk `import transformers` dan alokasi bobot acak ±500 MB).

## `ukur_matmul.py` — `[dijalankan]`

```text
thread torch 4, matriks 2048x2048 fp32, 10 kali per ronde
GFLOP/s per ronde: 77, 84, 83
pada 77 GFLOP/s: training 6e21 FLOP = 2,459 tahun; jawaban 1.000 token = 25.9 detik
pada 84 GFLOP/s: training 6e21 FLOP = 2,264 tahun; jawaban 1.000 token = 23.8 detik
```
Satu mesin, beban paralel, 4 thread. "Jawaban 1.000 token" adalah batas bawah dari sisi compute saja.
Pengulangan reviewer (24 Des 2026, empat agent berjalan paralel): `GFLOP/s per ronde: 62, 65, 62` → 3,085 dan 2,910
tahun; 32.5 dan 30.6 detik. Halaman menyebut kedua rentang.

## `muat_di_mesinku.py` — `[dijalankan]`

```text
#    bobot GB    KV GB  total GB  total GiB   rasio  putusan
1       0.498    0.000     0.498      0.464   0.031  muat
2       0.498    0.075     0.573      0.534   0.036  muat
3      16.000    1.074    17.074     15.901   1.067  tidak muat
4       4.000    1.074     5.581      5.198   0.349  muat
5      58.500    0.000    58.500     54.482   3.656  tidak muat
6      58.500    0.000    58.500     54.482   0.731  muat
7    3200.000    0.000  3200.000   2980.232 200.000  tidak muat
gpt-oss-120b: bobot 4-bit 58.5 GB; compute ~10.2 GFLOP/token vs dense 117B ~234 GFLOP/token
7/7 vektor uji cocok.
```

## `urai_nama_model.py` — `[dijalankan]`

```text
GPT-6 Luna                  -> keluarga=gpt, generasi=6, tier=Luna
gpt-6.3-astra               -> keluarga=gpt, generasi=6.3, tier=Astra
claude-opus-5-6             -> keluarga=claude, generasi=5.6, tier=Opus
Claude Haiku 5.5            -> keluarga=claude, generasi=5.5, tier=Haiku
gemini-4-carbon             -> keluarga=gemini, generasi=4, tier=Carbon
gemini-helium               -> keluarga=gemini, generasi=(tidak ada di ID; lihat tabel: lineup Gemini 4), tier=Helium
DeepSeek-V4-Pro-0813        -> keluarga=deepseek, generasi=V4, tier=Pro, snapshot=MMDD=0813
DeepSeek-V4.1-Flash-1214    -> keluarga=deepseek, generasi=V4.1, tier=Flash, snapshot=MMDD=1214
Qwen4-35B-A3B               -> keluarga=qwen, generasi=4, total=35B, aktif=3B
Qwen3.8-2.4T-A95B           -> keluarga=qwen, generasi=3.8, total=2.4T, aktif=95B
Mistral-Large-4-1T-A52B     -> keluarga=mistral, generasi=4, tier=Large, total=1T, aktif=52B
gemma-4-26B-A4B-it          -> keluarga=gemma, generasi=4, total=26B, aktif=4B, varian=it
gemma-4-E4B-it              -> keluarga=gemma, generasi=4, efektif=4B, varian=it
gpt-oss-120b                -> keluarga=gpt-oss, total=120B (dibulatkan di nama)
Llama-4-Maverick-17B-128E   -> keluarga=llama, generasi=4, tier=Maverick, aktif=17B, expert=128
Kimi-K3.1-Pro               -> keluarga=kimi, generasi=K3.1, tier=Pro
GLM-5.4                     -> keluarga=glm, generasi=5.4
Phi-4                       -> tidak ada di tabel (keluarga tidak dikenal)
18/18 vektor uji cocok; 'Claude Haiku 5.5' = 'claude-haiku-5-5'.
```

## `unduh_dry_run.py` — `[dijalankan]`

```text
cache hub: …\.work\cache\hf\hub
list 5
stories260K/stories260K.bin        1,056,540 byte  akan diunduh: False
stories260K/tok512.bin                 6,227 byte  akan diunduh: False
stories260K/stories260K.pt         1,061,090 byte  akan diunduh: True
stories260K/readme.md                  2,804 byte  akan diunduh: True
stories260K/tok512.model               7,645 byte  akan diunduh: True
total 2,134,306 byte
```
Ikut tercetak (stderr): `Warning: You are sending unauthenticated requests to the HF Hub...` dan progres
`[dry-run] Fetching 5 files`. Dua berkas pertama sudah ada di cache mesin pembuat (dipakai untuk aset model 260K).
Urutan tiga berkas terakhir bisa berbeda antar-run (metadata diambil paralel); ukuran dan `will_download` sama.
CLI setara:

```text
> hf download karpathy/tinyllamas stories260K/stories260K.bin stories260K/tok512.bin --dry-run --format human
[dry-run] Will download 0 files (out of 2) totalling 0.0.
FILE                        SIZE
--------------------------- ----
stories260K/stories260K.bin -
stories260K/tok512.bin      -
```

## `cek_resolusi_torch.py` — `[dijalankan]`, resolusi saja

`uv pip install --dry-run --python-platform <target>` menyelesaikan dependensi untuk platform lain tanpa mengunduh
bobot wheel maupun memasang apa pun; skrip membuat venv sementara kosong lalu menghapusnya.

```text
Windows, PyPI                  torch 2.16.0         10 paket,  0 paket GPU
Linux, PyPI                    torch 2.16.0         29 paket, 19 paket GPU
Linux, --torch-backend=cpu     torch 2.16.0+cpu     10 paket,  0 paket GPU
Linux, indeks whl/cpu          torch 2.16.0+cpu     10 paket,  0 paket GPU
Windows, indeks whl/cu132      torch 2.16.0+cu132   10 paket,  0 paket GPU
macOS 14 arm64, PyPI           torch 2.16.0         10 paket,  0 paket GPU
macOS 13 arm64, PyPI           torch 2.11.0         10 paket,  0 paket GPU
macOS Intel, torch==2.16.0     GAGAL: tidak ada wheel yang cocok untuk platform ini
```

Resolusi tambahan yang dijalankan manual dengan perintah yang sama (dipakai lab "Penyusun Perintah Setup"):

| Target dan perintah | torch hasil resolusi |
|---|---|
| Windows, `--index-url https://download.pytorch.org/whl/xpu` | 2.16.0+xpu (30 paket) |
| Linux, `--index-url https://download.pytorch.org/whl/cu132` atau `--default-index …/cu132` | 2.16.0+cu132 (29 paket) |
| Linux, `--torch-backend=cu129` (pilihan tertinggi uv 0.8.17) | 2.13.0+cu129 |
| Linux, `torch==2.16.0 --torch-backend=cu129` | gagal: tidak ada torch 2.16.0 di indeks itu |
| Linux, `--torch-backend=auto` di mesin tanpa driver NVIDIA | 2.16.0+cpu |

## Langkah setup Windows + CPU + uv (dicoba di folder scratch)

```text
> uv venv .venv --python 3.12
Using CPython 3.12.10 interpreter at: C:\Users\…\Python312\python.exe
Creating virtual environment at: .venv
Activate with: source .venv/Scripts/activate

> uv pip install --python .venv torch transformers huggingface_hub psutil --dry-run
Resolved 42 packages in 70ms
Would install 42 packages
 + ... huggingface-hub==2.8.0 ... numpy==2.5.5 ... tokenizers==0.23.3 ... torch==2.16.0 ... transformers==5.27.1 ...

> py -3.12 -m venv venv-pip-uji          (venv standar berisi pip 25.0.1)
```
Venv kursus sendiri (`.work/venv`) dipasang penuh oleh orchestrator pada Fase 0A dari `tools/requirements-venv.txt`.

## `contoh_smoke.py` — `[smoke]`

```text
token latih 14,151, parameter 7,744
langkah   0  loss 4.4773
langkah  50  loss 1.5446
langkah 100  loss 1.5186
langkah 150  loss 1.5126
langkah 200  loss 1.5096
langkah 250  loss 1.5079
langkah 300  loss 1.5068
ln V = ln 88 = 4.4773
batas bawah bigram (data latih) 1.5029 nat; entropy rate Bahasa Mini 1.071977 nat
waktu training 4.26 s (satu mesin, beban paralel)
SMOKE LOLOS
```
Waktu dinding ±14 detik termasuk `import torch`. Yang diperiksa (assert): loss awal = ln 88 sampai 1e-4, loss turun
lebih dari 2 nat, loss akhir < batas bawah bigram + 0,05, dan waktu training < 60 detik.
