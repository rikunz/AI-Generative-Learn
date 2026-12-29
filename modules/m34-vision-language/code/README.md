# M34 · Kode pendamping — Vision–Language Models

Skrip Python untuk semua angka di halaman modul dan untuk membuat aset `assets/models/vlm-artefak.js`.
Jalankan dari folder modul (`modules/m34-vision-language/`) dengan Python venv kursus.

```text
Python 3.12.10 · torch 2.16.0+cpu · transformers 5.27.1 · Pillow 13.0.0 · numpy 2.5.5 · tanpa torchvision
torch.set_num_threads(4) · CPU i7-12700H, 16 GB RAM, tanpa GPU · dijalankan 26 Des 2026 dengan empat agent paralel
```

| Berkas | Isi | Tingkat verifikasi |
|---|---|---|
| `patchify.py` | patch, penggabungan, dan semua kalkulator token: manual, Qwen3.5/Qwen4, Gemma 4, SmolVLM, Pixtral, CLIP, Claude, OpenAI, Gemini, video; 53 vektor uji | [dijalankan] (< 1 detik, tanpa torch) |
| `gambar_lab.py` | tujuh gambar sintetis 512 × 512 buatan sendiri + komposisi wilayah per sel | [dijalankan] (dipakai skrip lain) |
| `kontrastif_cpu.py` | vektor CLIP LAION ViT-B/32 untuk 7 gambar × 29 label, zero-shot, vektor uji loss softmax dan sigmoid | [dijalankan] |
| `vlm_cpu.py` | SmolVLM-256M: token gambar dari connector, hidden state 31 layer, PCA, logit lens, attention eager, jawaban greedy | [dijalankan] |
| `projector_dari_nol.py` | `ProjectorMLP`, `MiniResampler`, `CrossAttnBlock` di device `meta`; pembanding merger Qwen3.5-0.8B resmi; resep dua tahap LLaVA | [introspeksi]; resep training [tidak dijalankan: kebijakan kursus] |
| `uji_tahap_latih.py` | uji resep dua tahap pada VLM mainan (beku vs dilatih, loss turun) | [smoke] (< 60 detik) |
| `mrope_ids.py` | ID posisi M-RoPE (t, h, w) dari nol, dicocokkan dengan `get_rope_index` resmi | [dijalankan] |
| `buat_aset.py` | kemas keluaran menjadi `assets/models/vlm-artefak.js` dan cek ulang angka uji dari data terkompresi | [dijalankan] |

Keluaran antara (JSON dan PNG, ±5,9 MB) ditulis ke `.work/scratch/build-M34/keluaran/` supaya folder modul tetap ringan;
bila folder `.work` tidak ada (salinan di luar proyek), skrip memakai `code/keluaran/`; atur dengan env `M34_KELUARAN`.

Model diunduh sekali ke `.work/cache/hf` (`HF_HOME`), lalu dijalankan dengan `HF_HUB_OFFLINE=1`:
SmolVLM-256M-Instruct (Apache-2.0, revisi `d039ab0d4b9311b617e8ffec1d06c8464364aeb3`, 513 MB) dan
`laion/CLIP-ViT-B-32-laion2B-s34B-b79K` (MIT, sha `1a25a446712ba5ee05982a381eed697ef9b435cf`, ±605 MB).
Di Windows, cetak dengan `PYTHONIOENCODING=utf-8` agar token BPE dan karakter § tampil benar.

## 1. `python code/patchify.py` [dijalankan]

```text
Token per gambar (setara kata = token / 1,46; tokenizer Qwen3.5, teks Indonesia NTREX)
skema                           512x512   1024x768  1920x1080  3840x2160    300x200
CLIP ViT-B/32 (encoder)              50         50         50         50         50
SmolVLM tanpa ubin                   64         64         64         64         64
SmolVLM ubin (default)            1.088        832        832        832        832
Qwen3.5 / Qwen4                     256        768      2.040      8.160         70
Gemma 4 anggaran 280                256        266        264        264        260
Pixtral (Mistral)                   380      1.064      1.736      1.736         96
Claude tier standar                 361      1.036      1.560      1.560         88
Claude resolusi tinggi              361      1.036      2.691      4.784         88
GPT-6.3 Astra detail high           308        922      2.448      2.931         84
Gemini default                    1.120      1.120      1.120      1.120      1.120

Vektor uji lab-patch-token (R34 §7.1; Pixtral dikoreksi builder):
  OK  manual 512x512 p16 -> patch: 1024
  OK  manual 512x512 p16 m2 -> token: 256
  OK  qwen 1920x1080: ((1920, 1088), 2040)
  ...                                   (53 baris)
  OK  600 gambar 1920x1080 Claude standar: 936000
Lolos 53/53
```

`python code/patchify.py --w 1920 --h 1080`:

```text
CLIP ViT-B/32 (encoder)           50 token  ~      34 kata Indonesia
SmolVLM tanpa ubin                64 token  ~      44 kata Indonesia
SmolVLM ubin (default)           832 token  ~     570 kata Indonesia
Qwen3.5 / Qwen4                2.040 token  ~   1.397 kata Indonesia
Gemma 4 anggaran 280             264 token  ~     181 kata Indonesia
Pixtral (Mistral)              1.736 token  ~   1.189 kata Indonesia
Claude tier standar            1.560 token  ~   1.068 kata Indonesia
Claude resolusi tinggi         2.691 token  ~   1.843 kata Indonesia
GPT-6.3 Astra detail high      2.448 token  ~   1.677 kata Indonesia
Gemini default                 1.120 token  ~     767 kata Indonesia
```

Kalkulator Gemma 4 juga dicocokkan dengan 25 pengukuran `Gemma4ImageProcessorPil` di sidecar riset, dan `smart_resize`
dengan 10 hasil `Qwen2VLImageProcessorPil`: semuanya sama.

**Catatan Pixtral (koreksi terhadap riset R34).** `PixtralProcessor` (transformers 5.27.1, `processing_pixtral.py`
baris 87–99) memberi `patch_size × spatial_merge_size` = 14 × 2 = 28 ke image processor, jadi sisi gambar dibulatkan ke
kelipatan 28, bukan 14. Riset memanggil `PixtralImageProcessorPil` dengan patch 14, sehingga untuk 512² mendapat
518 → 18 × 18 + 18 = 342 token; logika processor yang benar memberi 532 → 19 × 19 + 19 = **380**. Begitu pula
1024 × 768: 1.026 → **1.064**; 300 × 200: 84 → **96**; 1920 × 1080 tetap 1.736. `PixtralProcessor` sendiri butuh
torchvision (tidak terpasang), jadi logikanya direplikasi dari source dan dicek dengan image processor ber-patch 28
(`.work/scratch/build-M34/pixtral_cek2.py`). Mistral resmi memakai `mistral-common`, yang tidak dijalankan.

## 2. `python code/kontrastif_cpu.py` [dijalankan]

```text
processor CLIPProcessor / CLIPImageProcessorPil | pixel_values (7, 3, 224, 224) | fitur (7, 512) (29, 512)
logit_scale.exp() = 100.0000 | patch 32, image_size 224
diagonal cosine label Inggris: 0.360 0.362 0.387 0.335 0.394 0.417 0.341
zero-shot Inggris: 7/7 benar | argmax: ['a red circle', 'a blue square', 'a green triangle', 'a house and the sun', 'seven blue dots', 'the text HALO 2026', 'a bar chart']
   p(benar): [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]
zero-shot Indonesia: 5/7 benar | argmax: ['lingkaran merah', 'kotak biru', 'segitiga hijau', 'lingkaran merah', 'kotak biru', 'tulisan HALO 2026', 'diagram batang']
   p(benar): [0.998, 0.886, 0.99, 0.138, 0.036, 1.0, 1.0]
zero-shot Campur + pengecoh (18): 7/7 benar | argmax: ['a red circle', 'a blue square', 'a green triangle', 'a house and the sun', 'seven blue dots', 'the text HALO 2026', 'a bar chart']
zero-shot warna Inggris: ['red', 'blue', 'green', 'red', 'blue', 'blue', 'orange'] | p maks [0.997, 0.999, 1.0, 0.586, 0.999, 0.658, 0.995]
zero-shot warna Indonesia: ['merah', 'biru', 'hijau', 'biru', 'biru', 'hijau', 'hijau'] | p maks [0.991, 0.999, 0.985, 0.881, 0.993, 1.0, 0.67]
zero-shot bentuk: ['a circle', 'a square', 'a triangle', 'a square', 'a circle', 'a square', 'a square'] | p maks [0.968, 1.0, 0.999, 0.984, 0.619, 0.958, 0.702]
contoh sel: S(teks_halo, 'the text HALO 2026') = 0.417; S(teks_halo, 'tulisan HALO 2026') = 0.375; S(lingkaran_merah, 'a cat') = 0.181
R28_mainan {"S": [[0.9, 0.2, 0.1], [0.3, 0.8, 0.4], [0.0, 0.5, 0.7]], "softmax_s1": [0.776024, 0.775789, 0.775906], "softmax_s10": [0.051241, 0.03483, 0.043035], "softmax_s100": [0.0, 0.0, 0.0], "sigmoid_t1_b0": 2.030857, "sigmoid_t10_b-10": 2.166461, "sigmoid_t10_b-5": 0.466818}
clip_nyata_3 {"S": [[0.3604, 0.1674, 0.1508], [0.1744, 0.3619, 0.1747], [0.1572, 0.1793, 0.3869]], "softmax_s1": [0.968346, 0.968361, 0.968354], "softmax_s10": [0.236377, 0.237201, 0.236789], "softmax_s100": [0.0, 0.0, 0.0], "sigmoid_t1_b0": 2.085899, "sigmoid_t10_b-10": 6.304996, "sigmoid_t10_b-5": 1.615251}
waktu: muat 1.2 s, hitung 0.5 s | tersimpan D:\Thoriq\Courses\AI Generative\.work\scratch\build-M34\keluaran/clip_artefak.json
```

18 label pertama sama dengan bank label riset (selisih cosine maksimum 4,95·10⁻⁶ terhadap sidecar); 11 label warna dan
bentuk adalah tambahan builder. Sel (1,2) matriks 3 × 3 bernilai 0,174747 → 4 desimal **0,1747**; riset menulis 0,1748
karena membulatkan dua kali (0,17475 → 0,1748), sehingga loss skala 10 riset 0,236825 menjadi **0,236789** di sini.

## 3. `python code/vlm_cpu.py --bagian ekstraksi` [dijalankan]

```text
model Idefics3ForConditionalGeneration | parameter 256,484,928 | muat 1.7 s
pixel shuffle: token 0 <- patch [0, 1, 2, 3, 32, 33, 34, 35, 64, 65, 66, 67, 96, 97, 98, 99] | token 1 baris [0, 1, 2, 3] kolom [4, 5, 6, 7]
input_ids (1, 94) | pixel_values (1, 1, 3, 512, 512) | posisi <image> 5..68 (64) | teks sesudah gambar 24 posisi
connector (1, 64, 576) | hidden_states 31 x (1, 94, 576) | attentions 30 x (1, 9, 94, 94) | forward 1.8 s
maks |h0[<image>] - keluaran connector| = 0.0
norma token gambar: rata2 146.636 min 84.296 maks 289.217 | norma embedding vocabulary: rata2 3.103 median 3.058
cosine token gambar -> vocabulary: rata2 maksimum per token 0.1580, maksimum global 0.1876 | teks-teks acak 0.4421 | gambar-gambar 0.6505
layer | norma gambar | norma teks | cos gambar-teks | cos teks-teks | cos gambar-gambar
   [0, 146.6357, 2.6045, -0.0093, 0.1482, 0.6559]
   [5, 169.7475, 47.3558, 0.3766, 0.4456, 0.71]
   [10, 161.482, 72.6026, 0.4203, 0.4666, 0.6704]
   [15, 148.2709, 85.0122, 0.3317, 0.4508, 0.5535]
   [20, 165.4783, 122.269, 0.3266, 0.4745, 0.5517]
   [25, 240.6094, 237.1242, 0.401, 0.4851, 0.5272]
   [30, 44.0481, 43.5829, 0.1422, 0.2791, 0.2867]
PCA 0_mentah: rasio varians [0.3453, 0.1125, 0.0916] | jarak pusat 114.337 | sebaran gambar 51.829 vs kata 0.119
PCA 0_dinormalisasi: rasio varians [0.2707, 0.0901, 0.0554] | jarak pusat 0.909 | sebaran gambar 0.218 vs kata 0.364
hidden_states[30] sudah melewati norm akhir (logits = lm_head(h30))? True
logit lens L28 top-1 (kata isi): [(1, 0, 1, ' Sky'), (5, 0, 5, ' Sun'), (15, 1, 7, ' Sun'), (21, 2, 5, ' Sun')]
logit lens L30 top-1 (kata isi): [(21, 2, 5, ' Sun')]
logit lens L30 bila norm akhir diterapkan dua kali (cara riset): [(1, 0, 1, ' yellow'), (3, 0, 3, ' yellow'), (14, 1, 6, 'sun'), (21, 2, 5, ' sun'), (34, 4, 2, 'house'), (42, 5, 2, 'house'), (43, 5, 3, ' door'), (45, 5, 5, ' door')]
peluang logit lens L25: 'sun' maks 0.0078 di sel 21 (2,5), 'Sun' maks 0.0470 di sel 21 (2,5), 'door' maks 0.0009 di sel 52 (6,4), 'house' maks 0.0000 di sel 20 (2,4), 'roof' maks 0.0023 di sel 28 (3,4), 'grass' maks 0.0000 di sel 50 (6,2), 'sky' maks 0.0026 di sel 1 (0,1), 'Sky' maks 0.0449 di sel 1 (0,1), 'yellow' maks 0.0000 di sel 1 (0,1)
peluang logit lens L28: 'sun' maks 0.2076 di sel 14 (1,6), 'Sun' maks 0.5000 di sel 21 (2,5), 'door' maks 0.1565 di sel 43 (5,3), 'house' maks 0.0049 di sel 42 (5,2), 'roof' maks 0.0199 di sel 28 (3,4), 'grass' maks 0.0095 di sel 57 (7,1), 'sky' maks 0.0293 di sel 5 (0,5), 'Sky' maks 0.1838 di sel 1 (0,1), 'yellow' maks 0.0015 di sel 1 (0,1)
peluang logit lens L30: 'sun' maks 0.3846 di sel 21 (2,5), 'Sun' maks 0.4394 di sel 21 (2,5), 'door' maks 0.1239 di sel 43 (5,3), 'house' maks 0.0357 di sel 34 (4,2), 'roof' maks 0.0158 di sel 29 (3,5), 'grass' maks 0.0129 di sel 53 (6,5), 'sky' maks 0.0438 di sel 9 (1,1), 'Sky' maks 0.0062 di sel 1 (0,1), 'yellow' maks 0.1167 di sel 1 (0,1)
Ġhouse [prediktor pos 88 'Ġa'] massa ke gambar 0.1194 | puncak sel 32 = (4,0) | tiga teratas [32, 36, 7] | massa ke token pertama 0.3975
Ġhouse [kata pos 89 'Ġhouse'] massa ke gambar 0.1041 | puncak sel 36 = (4,4) | tiga teratas [36, 7, 38] | massa ke token pertama 0.4058
Ġsun [prediktor pos 91 'Ġthe'] massa ke gambar 0.0955 | puncak sel 6 = (0,6) | tiga teratas [6, 22, 23] | massa ke token pertama 0.3605
Ġsun [kata pos 92 'Ġsun'] massa ke gambar 0.0973 | puncak sel 6 = (0,6) | tiga teratas [6, 22, 63] | massa ke token pertama 0.3564
total 6.1 s | tersimpan vlm_ekstraksi.json dan gambar/ di D:\Thoriq\Courses\AI Generative\.work\scratch\build-M34\keluaran
```

**Catatan logit lens (koreksi terhadap riset R34).** Di transformers 5.27.1 elemen terakhir `hidden_states` SmolVLM sudah
melewati norm akhir (`logits == lm_head(hidden_states[30])` → `True`). Riset menerapkan norm akhir lagi pada layer 30,
sehingga mendapat " house" di sel (4,2) dan (5,2) serta " door" di (5,3) sebagai token teratas. Logit lens yang benar
(layer 30 = logit model) hanya membaca " Sun" di sel (2,5); di layer 28, " Sun" di sel (0,5), (1,7), (2,5) dan " Sky" di
(0,1). Peluang kata isi tetap terlokalisasi: " door" memuncak di sel pintu (5,3) pada layer 28–30, " sun" di sel (1,6)
yang 97% matahari pada layer 28. Halaman dan aset memakai versi yang benar. Juga: posisi teks sesudah gambar = 24,
bukan 25 seperti ditulis riset (angka cosine per layer riset memang dihitung dengan 24 posisi dan sama persis).

Waktu di mesin ini dengan beban paralel (tiga kali jalan, 26 Des 2026): muat 1,5–1,7 detik, forward eager 1,8 detik, total 5,7–6,3 detik, RAM ±1 GB; riset mencatat muat 4,6 detik dan ekstraksi 8 detik.

## 4. `python code/vlm_cpu.py --bagian jawaban` [dijalankan]

```text
muat 1.3 s
[rumah_matahari | ubin=False | 64 token gambar | 1.7 s] Describe this image in one sentence.
    -> 'In this image we can see a house and the sun.'
[rumah_matahari | ubin=False | 64 token gambar | 1.4 s] Is there a cat in the image? Answer yes or no.
    -> 'No.'
[rumah_matahari | ubin=False | 64 token gambar | 1.5 s] Is there a house in the image? Answer yes or no.
    -> 'Yes.'
[tujuh_titik | ubin=False | 64 token gambar | 1.5 s] How many blue circles are in the image? Answer with a number.
    -> '6'
[teks_halo | ubin=False | 64 token gambar | 1.9 s] What text is written in the image?
    -> 'The image contains a text. The text is written in a language that is'
[teks_halo | ubin=True | 1088 token gambar | 24.1 s] What text is written in the image?
    -> 'The text in the image is "HALO 2026'
[grafik_batang | ubin=False | 64 token gambar | 1.6 s] What is the value of bar B in the chart? Answer with a number.
    -> '7.'
[lingkaran_merah | ubin=False | 64 token gambar | 1.5 s] What shape and color is in the image?
    -> 'The image contains a red circle.'
total 37.8 s | tersimpan vlm_jawaban.json di D:\Thoriq\Courses\AI Generative\.work\scratch\build-M34\keluaran
```

Kedelapan jawaban sama persis dengan riset (24 Des 2026) pada ketiga kali jalan; jawaban dengan ubin butuh 22,0–24,1 detik, tanpa ubin 1,3–1,9 detik. Generasi memakai `sdpa`; attention eager dengan 17 ubin
butuh 855.638.016 byte per matriks dan kehabisan memori.

## 5. `python code/projector_dari_nol.py` [introspeksi]

```text
ProjectorMLP (Qwen3.5-0.8B)  :   12,588,544 parameter | grid 48 x 64 = 3.072 patch -> (768, 1024)
ProjectorMLP (LLaVA-1.5 7B)  :   20,979,712 parameter
Linear SmolVLM connector     :    7,077,888 parameter
MiniResampler K = 64         :   13,447,168 parameter | 3.072 patch -> (64, 1024); 256 patch -> (64, 1024)
CrossAttnBlock               :    4,987,905 parameter | teks (1, 20, 1024) + gambar 3.072 patch -> (1, 20, 1024)
Qwen3.5-0.8B resmi: Qwen3_5ForConditionalGeneration | model.visual.merger 12,588,544 parameter | vision_config hidden 768, spatial_merge_size 2, out_hidden_size 1024
# [tidak dijalankan: kebijakan kursus; resep LLaVA butuh GPU, encoder CLIP dan LLM 7B nyata]
```

## 6. `python code/uji_tahap_latih.py` [smoke]

```text
pra-latih LLM (teks saja): 2.596 -> 0.732 (batas tanpa gambar = (2 ln 3)/3 = 0.732)
tahap 1 (projector saja): loss 0.747 -> 0.360
tahap 2 (projector + LLM): loss 0.360 -> 0.000
parameter: encoder 2,624 | projector 10,336 | LLM 13,866
OK    loss awal LLM acak 2.596 ~ ln V = 2.303
OK    shape soft token (1, 4, 32) = (1, 4, 32)
OK    tahap 1: encoder identik
OK    tahap 1: LLM identik
OK    tahap 1: projector berubah
OK    tahap 1: loss turun 0.747 -> 0.360
OK    tahap 2: encoder identik
OK    tahap 2: LLM berubah
OK    tahap 2: loss turun 0.360 -> 0.000
9/9 cek lolos | waktu 2.6 s
```

Model mainan dan data 9 kombinasi bentuk × warna; ini bukan training sungguhan, hanya bukti bahwa logika beku/dilatih benar.

## 7. `python code/mrope_ids.py` [dijalankan]

```text
t: [0, 1, 2, 3, 4, 4, 4, 4, 4, 4, 7, 8, 9]
h: [0, 1, 2, 3, 4, 4, 4, 5, 5, 5, 7, 8, 9]
w: [0, 1, 2, 3, 4, 5, 6, 4, 5, 6, 7, 8, 9]
sama dengan get_rope_index resmi (R34): True | rope_deltas = -3
gambar 34 x 60 = 2040 token: ID posisi dipakai gambar = 60, teks sesudahnya mulai dari ID 61
```

## 8. `python code/buat_aset.py` [dijalankan]

```text
uji dari data terkompresi: {"house_prediktor": {"massa": 0.1194, "puncak": 32, "top3": [32, 36, 7]}, "house_kata": {"massa": 0.1041, "puncak": 36, "top3": [36, 7, 38]}, "sun_prediktor": {"massa": 0.0955, "puncak": 6, "top3": [6, 22, 23]}, "sun_kata": {"massa": 0.0973, "puncak": 6, "top3": [6, 22, 63]}}
galat kuantisasi attention maks: 0.0012445491629050056 | relatif terhadap maks baris: 0.001960784313725518
tersimpan D:\Thoriq\Courses\AI Generative\assets\models\vlm-artefak.js | 728.5 KB
  gambar: 35.5 KB
  smol: 609.3 KB
  clip: 97.5 KB
```

Aset dipakai lab 34.2–34.5 dan hero; `VAI.m34.selftest()` di halaman menghitung ulang 116 angka uji riset dan skrip ini
dari aset yang sama.
