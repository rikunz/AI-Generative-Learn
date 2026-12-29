# Kode pendamping M12 · Blok Transformer

Semua skrip dijalankan dari folder modul (`modules/m12-blok-transformer/`) dengan Python venv kursus:

```bash
cd "modules/m12-blok-transformer"
PY="../../.work/venv/Scripts/python.exe"        # Windows; di Linux/macOS: ../../.work/venv/bin/python
export PYTHONIOENCODING=utf-8                   # Windows: tanpa ini karakter ×, →, γ, ² memicu UnicodeEncodeError bila keluaran dialirkan
```

Lingkungan saat keluaran di bawah direkam (25 Des 2026): Python 3.12, torch 2.16.0+cpu, transformers 5.27.1,
safetensors 0.8.0, huggingface_hub 2.8.0, numpy 2.5.5; 4 thread torch; satu mesin (i7-12700H, tanpa GPU) dengan beban
paralel dari agent lain, jadi waktu hanya perkiraan. **Tidak ada training sungguhan**: satu-satunya langkah optimasi adalah
smoke test 40 langkah Adam pada model mainan ±59 ribu parameter di `uji_blocks.py` (CURRICULUM §5).

| Berkas | Isi | Tingkat |
|---|---|---|
| `stories260k.py` | pemuat stories260K (aset kursus atau `hf_hub_download`) + forward PyTorch dengan titik tangkap dan ablasi | dipakai skrip lain |
| `norm_dari_rumus.py` | LayerNorm dan RMSNorm dari rumus vs `torch.nn`, invarian, efek ε | [dijalankan] |
| `blok_transformer.py` | blok pre-LN dari nol vs `GPT2Block`, `TransformerEncoderLayer`, `LlamaMLP`/`LlamaRMSNorm` | [dijalankan] |
| `tying_gpt2.py` | weight tying GPT-2 dan jebakan menjumlahkan `state_dict` | [dijalankan] |
| `hitung_parameter.py` | rumus parameter dan FLOPs vs berkas, config, API untuk 8 model; `FlopCounterMode` | [dijalankan] |
| `residual_stream_stories.py` | norma, DLA 11 suku, ablasi, logit lens stories260K; tabel 120 cerita korpus | [dijalankan] |
| `statistik_neuron_ffn.py` | agree10 seluruh 860 neuron FFN + data lab FFN sebagai Memori | [dijalankan] |
| `uji_blocks.py` | smoke test `project/llm_mini/blocks.py` | [smoke] |

Sumber bobot stories260K: `assets/models/stories260k.js` (berkas `.bin` dan `tok512.bin` asli dari `karpathy/tinyllamas`,
lisensi MIT, tanpa perubahan). Pilihan `--sumber hf` mengunduh berkas yang sama (±1,06 MB) lewat `hf_hub_download`.
`hitung_parameter.py` membaca `config.json` dan header safetensors dari cache Hugging Face lokal (`HF_HOME`), karena
huggingface.co tidak terjangkau dari mesin pembuat pada 25 Des 2026; angka resmi `safetensors.total` disalin dari jalan
riset R12 (24 Des 2026). Pakai `--online` bila jaringan tersedia.

---

## `norm_dari_rumus.py` — [dijalankan]

```bash
$PY code/norm_dari_rumus.py
```

```text
LayerNorm [1,2,3,4]: tensor([-1.341635, -0.447212,  0.447212,  1.341635], dtype=torch.float64)
RMSNorm   [1,2,3,4]: tensor([0.365148, 0.730296, 1.095444, 1.460593], dtype=torch.float64)
selisih vs nn.LayerNorm / nn.RMSNorm: 0.0 0.0
keluaran LN: rata-rata 0.0 | rata-rata kuadrat 0.999992
×10 : LN [-1.341641 -0.447214  0.447214  1.341641]  RMS [0.365148 0.730297 1.095445 1.460593]
+10 : LN [-1.341635 -0.447212  0.447212  1.341635]  RMS [0.876501 0.956183 1.035865 1.115547]
konstan: LN [0. 0. 0. 0.]  RMS [0.999999 0.999999 0.999999 0.999999]
dengan γ, β: LN [-1.341635 -0.894424  1.223606  0.341635] | RMS (tanpa β) [0.365148 1.460593 0.547722 1.460593]
RMSNorm float32 eps=1e-05: komponen pertama 0.0316
RMSNorm float32 eps=1e-06: komponen pertama 0.0983
RMSNorm float32 eps=None: komponen pertama 0.2547
torch.finfo(torch.float32).eps = 1.1920928955078125e-07
parameter: LayerNorm(768) = 1536 | LayerNorm(768, bias=False) = 768 | RMSNorm(768) = 768
```

## `blok_transformer.py` — [dijalankan]

```bash
$PY code/blok_transformer.py
```

```text
GPT2Block(+mask causal 4D) vs Block dari nol: max|diff| = 9.5367431640625e-07
GPT2Block(tanpa attention_mask) vs Block dua arah: 9.5367431640625e-07 | vs Block causal: 1.7518808841705322
TransformerEncoderLayer(norm_first=True, causal) vs Block dari nol: max|diff| = 4.76837158203125e-07
LlamaMLP vs SwiGLU dari nol: 0.0 | LlamaRMSNorm vs RMSNorm dari nol: 4.76837158203125e-07 | nn.RMSNorm(eps=1e-5) vs dari nol: 2.384185791015625e-07
params mine 49984 ref 49984 12d^2+13d (dff=4d) 49984
```

Baris kedua adalah jebakan transformers 5.27.1: `GPT2Block` yang dipanggil sendiri tanpa `attention_mask` (backend
eager) cocok dengan blok **dua arah**, bukan causal. Angka selisih berbeda dari catatan riset (3,8 × 10⁻⁶; 12,35) karena
bobot acaknya berbeda; kesimpulannya sama.

## `tying_gpt2.py` — [dijalankan]

```bash
$PY code/tying_gpt2.py
```

```text
124439808 85056000
True
163037184
```

## `hitung_parameter.py` — [dijalankan]

```bash
HF_HUB_OFFLINE=1 $PY code/hitung_parameter.py        # tambahkan --online bila huggingface.co terjangkau
```

```text
== GPT-2 small
model.safetensors: 160 tensor, 137.022.720 elemen tersimpan
  buffer mask causal: 12 × [1, 1, 1024, 1024] = 12.582.912
  tanpa buffer: 124.439.808
rumus 12d²+13d per blok: 7.087.872; total Vd + Td + 12·blok + 2d = 124.439.808
num_parameters() = 124.439.808 · exclude_embeddings=True → 85.056.000 · Kaplan 12·L·d² = 84.934.656
lm_head berbagi tensor dengan wte: True · Σ state_dict = 163.037.184 (bobot tied terhitung dua kali)

== Rumus vs angka resmi (API HF, 24 Des 2026)
repo                                     rumus           resmi  cocok  emb%  attn%  ffn%
openai-community/gpt2              124.439.808     124.439.808  ✓  31.6   22.8  45.5
HuggingFaceTB/SmolLM2-135M         134.515.008     134.515.008  ✓  21.0   19.7  59.2
Qwen/Qwen3-0.6B                    596.049.920     596.049.920  ✓  26.1   29.6  44.3
unsloth/Meta-Llama-3.1-8B        8.030.261.248   8.030.261.248  ✓  13.1   16.7  70.2
mistralai/Mistral-7B-v0.3        7.248.023.552   7.248.023.552  ✓   3.7   18.5  77.8
allenai/OLMo-2-1124-7B           7.298.617.344   7.298.617.344  ✓  11.3   29.4  59.3
Qwen/Qwen3-8B                    8.190.735.360   8.190.735.360  ✓  15.2   18.4  66.4
  unsloth/Meta-Llama-3.1-8B: index total_size 16.060.522.496 byte bf16 → 8.030.261.248 parameter
  mistralai/Mistral-7B-v0.3: index total_size 14.496.047.104 byte bf16 → 7.248.023.552 parameter
  SmolLM2-135M model.safetensors: 272 tensor, 134.515.008 elemen (lm_head tidak disimpan karena tied)

== stories260K: header dim 64, hidden 172, L 5, H 8, KV 4, V 512, T 512
per lapis 45.440 · total 260.032 · float di berkas 264.128 (termasuk 4.096 float tabel freq_cis lama)

== FLOPs forward GPT-2 small (bobot acak, batch 1, attention eager)
T=128: total 32.228.179.968 = addmm 21.743.271.936 + mm 9.880.928.256 + bmm 603.979.776
       per token 251.782.656 · rumus 251.782.656 (linear 169.869.312 + unembedding 77.194.752 + attention 4.718.592)
T=1024: total 291.648.307.200 = addmm 173.946.175.488 + mm 79.047.426.048 + bmm 38.654.705.664
       per token 284.812.800 · rumus 284.812.800 (linear 169.869.312 + unembedding 77.194.752 + attention 37.748.736)

selesai 8.3 s (satu mesin, beban paralel)
```

## `residual_stream_stories.py` — [dijalankan]

```bash
$PY code/residual_stream_stories.py --prompt "Once upon a time" --korpus 120
```

```text
stories260K: d 64, L 5, H 8/4 KV, d_ff 172, V 512, tied True
prompt 'Once upon a time' → ids [1, 403, 407, 261, 378]
top-5: ',' 0.9688 (logit 17.7994), ' there' 0.0287 (logit 14.2813), ' in' 0.0003 (logit 9.7097), ' on' 0.0003 (logit 9.5873), 'ut' 0.0002 (logit 9.1342)
DLA ke ',': emb 0.428 · attn0 0.513 · mlp0 1.387 · attn1 0.201 · mlp1 3.003 · attn2 0.786 · mlp2 1.965 · attn3 1.119 · mlp3 4.175 · attn4 -0.249 · mlp4 4.472
  jumlah 11 suku 17.7994 vs logit 17.7994 (selisih 1.5e-07)
ablasi (nolkan satu sublayer) → P(target): attn0 0.9164 · mlp0 0.0392 · attn1 0.9868 · mlp1 0.9253 · attn2 0.9698 · mlp2 0.9460 · attn3 0.9188 · mlp3 0.6056 · attn4 0.9873 · mlp4 0.7958
  tanpa mlp0: top-1 ' a' p 0.3918
norma stream posisi terakhir: 2.736 → 4.019 → 5.484 → 7.332 → 10.628 → 12.686
logit lens P(target): 0.0000 · 0.0000 · 0.0001 · 0.6643 · 0.8874 · 0.9688 | top-1: [' time', ' time', ' time', ',', ',', ',']
korpus: 120 cerita, 23,872 posisi (BOS dikecualikan) · 34.5 s
norma stream rata-rata (emb, post0..post4): [1.993, 3.511, 5.082, 6.935, 9.558, 12.749]
norma keluaran rata-rata: emb 1.99 · attn0 1.29 · mlp0 1.67 · attn1 1.17 · mlp1 2.20 · attn2 1.32 · mlp2 2.86 · attn3 2.03 · mlp3 4.06 · attn4 2.59 · mlp4 6.18
DLA rata-rata ke token benar: emb 0.697 · attn0 0.706 · mlp0 0.936 · attn1 0.322 · mlp1 1.323 · attn2 0.540 · mlp2 1.782 · attn3 0.656 · mlp3 2.839 · attn4 0.734 · mlp4 4.277
  total 14.81: FFN 11.16 (75%) · attention 2.96 (20%) · embedding 0.70
loss dasar 1.2856; bila dinolkan: attn0 1.6023 · mlp0 1.9894 · attn1 1.7175 · mlp1 2.0888 · attn2 1.4362 · mlp2 1.8259 · attn3 1.5089 · mlp3 1.9025 · attn4 1.5063 · mlp4 2.0291
selesai 34.5 s (satu mesin, beban paralel)
```

Catatan selisih dengan riset R12 §2.10 (tabel korpus): riset memakai id korpus yang berbeda dari aset `korpus260k` di
3 dari 300 cerita (47, 52, 68: sampling menyimpang di satu langkah karena urutan pembulatan float32 berbeda), dan
tampaknya menghitung di semua posisi non-BOS (23.992 = 23.872 + 120, satu posisi per cerita). Skrip ini memakai
korpus kanonik (hash teks = aset) dan hanya posisi yang punya token berikutnya (23.872). Hasil prompt identik; angka korpus bergeser di digit ketiga (mis. loss dasar
1,2856 vs 1,2815, DLA mlp0 0,936 vs 0,96); urutan dan kesimpulan sama (FFN 75%, attention 20%, embedding 5%; ablasi
FFN selalu lebih merusak; terpenting mlp1, mlp4, mlp0; paling tidak penting attn2).

## `statistik_neuron_ffn.py` — [dijalankan]

```bash
$PY code/statistik_neuron_ffn.py --json ../../.work/scratch/build-M12/ffn_neuron_readme.json
```

```text
korpus: 300 cerita, 59,723 token model, sha256 e4e0e9649003cf41… = aset korpus260k | 29.9 s
posisi: 59,423 | neuron: 860
agree10 semua neuron: median 0.06 · rata-rata 0.1819 · persentil 90 0.58 · peluang acak 0.0195
median per lapis: [0.0, 0.04, 0.04, 0.12, 0.19]
neuron agree10 ≥ 0,5 per lapis: [16, 11, 14, 27, 41]
median jumlah token pemicu berbeda di 50 posisi teraktif, per lapis: [2.0, 4.5, 7.0, 8.0, 9.0]
aturan seleksi di korpus kanonik: [['L0 n132', 'L0 n66', 'L0 n79', 'L0 n157', 'L0 n140'], ['L1 n23', 'L1 n41', 'L1 n22', 'L1 n162', 'L1 n114'], ['L2 n121', 'L2 n16', 'L2 n171', 'L2 n10', 'L2 n160'], ['L3 n73', 'L3 n75', 'L3 n133', 'L3 n14', 'L3 n71'], ['L4 n53', 'L4 n98', 'L4 n16', 'L4 n97']]
  L0 n132: agree10 1.00 · maks 2.747 · konteks teratas 'nd, a dog, f'+[ou]→'nd' · value ↑ ['ou', '9', 'se', 'nd']
  L0 n66: agree10 0.98 · maks 1.684 · konteks teratas 'y every day.'+[ Once]→' upon' · value ↑ [' Once', ' One', '\n<s>\n', ' named']
  L0 n79: agree10 0.96 · maks 4.281 · konteks teratas 'med Spot and'+[ S]→'p' · value ↑ [' S', 'S', 'N', 'am']
  L0 n157: agree10 0.90 · maks 1.497 · konteks teratas 'The tiger st'+[ar]→'t' · value ↑ ['her', 't', 'ily', ' They']
  L0 n140: agree10 0.84 · maks 3.394 · konteks teratas 'w a big bird'+[ named]→' Tim' · value ↑ [' named', ' upon', ' ', ' S']
  L1 n23: agree10 0.94 · maks 2.459 · konteks teratas 'hen, a big s'+[q]→'u' · value ↑ ['id', '“', 'ith', 'ay']
  L1 n22: agree10 0.86 · maks 2.989 · konteks teratas ' Tim! to wor'+[r]→'y' · value ↑ ['n', 'un', 'ing', 'm']
  L1 n41: agree10 0.88 · maks 3.782 · konteks teratas 's very herth'+[ou]→'r' · value ↑ ['ay', 'is', 'nd', 'id']
  L1 n162: agree10 0.74 · maks 2.475 · konteks teratas ", don't! I p"+[oo]→'l' · value ↑ ['ked', 'ri', 'k', 's']
  L1 n114: agree10 0.72 · maks 2.415 · konteks teratas 'side, Fred'+[d]→'y' · value ↑ ['i', 'y', 'her', 'or']
  L2 n121: agree10 0.96 · maks 3.098 · konteks teratas 'all helped M'+[a]→'x' · value ↑ ['ver', '’', '3', 'x']
  L2 n16: agree10 0.90 · maks 6.131 · konteks teratas 'ith money. H'+[er]→' mom' · value ↑ [' mom', ' her', ' c', ' p']
  L2 n171: agree10 0.84 · maks 5.546 · konteks teratas 'is friends s'+[at]→' in' · value ↑ ['.', ' with', ' a', ' on']
  L2 n10: agree10 0.74 · maks 3.941 · konteks teratas ' Lily was sa'+[d]→' be' · value ↑ [' that', ' and', ' for', 'u']
  L2 n160: agree10 0.70 · maks 5.962 · konteks teratas ' my fish wil'+[l]→' be' · value ↑ [' f', ' play', ' be', ' l']
  L3 n73: agree10 1.00 · maks 12.037 · konteks teratas ' one." \n"O'+[k]→'ay' · value ↑ ['a', 'ay', ' up', 'ith']
  L3 n75: agree10 1.00 · maks 9.888 · konteks teratas ' getting bro'+[k]→'en' · value ↑ ['en', 'ily', 'in', 'ld']
  L3 n133: agree10 1.00 · maks 12.271 · konteks teratas 't then, brig'+[h]→'t' · value ↑ ['t', 'n', 'f', 'ver']
  L3 n14: agree10 0.98 · maks 9.387 · konteks teratas ', Lily remem'+[b]→'er' · value ↑ ['et', 'er', 'ime', 'le']
  L3 n71: agree10 0.98 · maks 4.889 · konteks teratas 'omething dis'+[g]→'u' · value ↑ ['an', 'o', 'p', 'ut']
  L4 n53: agree10 1.00 · maks 7.595 · konteks teratas 'ade a beauti'+[f]→'u' · value ↑ ['u', '$', 'z', 'id']
  L4 n98: agree10 1.00 · maks 13.610 · konteks teratas 'd run and ju'+[m]→'p' · value ↑ ['p', 're', 'ed', 'pp']
  L4 n16: agree10 0.98 · maks 7.623 · konteks teratas ' to play out'+[s]→'id' · value ↑ ['9', 'id', '<0x81>', '<0xB7>']
  L4 n97: agree10 0.98 · maks 5.866 · konteks teratas 'est felt lon'+[e]→'l' · value ↑ ['l', 'r', '“', 'et']
selesai 33.4 s (satu mesin, beban paralel)
ditulis: ../../.work/scratch/build-M12/ffn_neuron_readme.json
```

Isi JSON-nya (agree10 × 50 untuk 860 neuron, 24 neuron contoh dengan 8 konteks, 8 value ↑ dan 5 value ↓) disematkan ke
`labs.js` sebagai data praterhitung lab FFN sebagai Memori. Generasi korpus memakai einsum per kelompok head; teksnya
identik dengan aset `korpus260k` (hash dicek), sehingga id token = id hasil sampling resep R01 §4.4. Selisih dengan
riset R12: median agree10 lapis 0 = 0,00 (riset 0,01) dan rata-rata 0,1819 (riset 0,1822), karena korpus riset
berbeda di 3 cerita (lihat catatan di atas); median 0,06, persentil 90 0,58, dan pilihan 24 neuron sama.

## `uji_blocks.py` — [smoke]

```bash
cd ../..                                          # dari root kursus
.work/venv/Scripts/python.exe modules/m12-blok-transformer/code/uji_blocks.py
```

```text
[LOLOS] Block llama: bentuk (2, 10, 64) dipertahankan — (2, 10, 64)
[LOLOS] Block llama tanpa attention = 33.024 + 128 — 33,152
[LOLOS] attention GQA 8/4 head (d 64) = 12.288 parameter (stories260K) — 12,288
[LOLOS] RMSNorm = F.rms_norm dan nn.RMSNorm(eps=1e-5) — max|selisih| 0.0e+00
[LOLOS] RMSNorm bf16 → bf16, nilai ≈ [0,3651; 0,7303; 1,0954; 1,4606] — [0.3652, 0.7305, 1.0938, 1.4609]
[LOLOS] SwiGLU(64).w1.weight.shape == (172, 64)
[LOLOS] SwiGLU(768, multiple_of=256): d_ff = 2.048 (8d/3 tepat)
[LOLOS] SwiGLU(4096, multiple_of=256): d_ff = 11.008
[LOLOS] Block gpt2 d=768 = 12d² + 13d = 7.087.872 — 7,087,872
[LOLOS] MLP(768) = 8d² + 5d = 4.722.432
[LOLOS] x + SwiGLU(RMSNorm(x)) = resid_post lapis 0 stories260K — max|selisih| 4.8e-07
[LOLOS] proyeksi keluaran nol → Block(x) == x (jalur identitas)
[LOLOS] causal: posisi 0..T−2 tidak berubah saat token terakhir diubah — 0.0
[LOLOS] loss awal ≈ ln V = 3.466 — 3.475
[LOLOS] loss turun setelah 40 langkah Adam (model mainan) — 3.475 → 0.264 · 58,944 parameter
15/15 lolos · 3.2 s (satu mesin, beban paralel)
```

`Block` memakai `CausalSelfAttention` dari `project/llm_mini/attention.py` (milik M10). Uji ini tidak memakai RoPE,
karena `project/llm_mini/rope.py` (milik M11) masih stub saat modul ini dibangun; `Block.forward` meneruskan argumen
`rope` apa adanya ke attention.
