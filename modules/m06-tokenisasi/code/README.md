# M06 · Kode pendamping — Tokenisasi: dari Karakter ke BPE

Semua skrip dijalankan dari **root proyek** dengan Python venv kursus (3.12.10, CPU), tanpa GPU dan tanpa training neural.
Versi terpasang (introspeksi 25 Des 2026): tiktoken 0.14.0, tokenizers **0.23.3** (jangan 1.0.0: modul `trainers` dihapus),
transformers 5.27.1, sentencepiece 0.2.3, regex 2026.12.23, torch 2.16.0+cpu.

```bash
cd "d:/Thoriq/Courses/AI Generative"
export HF_HUB_OFFLINE=1          # berkas tokenizer sudah ada di .work/cache/hf; skrip menyetel HF_HOME/TIKTOKEN_CACHE_DIR sendiri
PY=.work/venv/Scripts/python.exe
```

Di Windows, skrip memanggil `sys.stdout.reconfigure(encoding="utf-8")` agar emoji dan aksara bisa dicetak (opsi `-I` mengabaikan `PYTHONIOENCODING`).

| Berkas | Isi | Tingkat verifikasi | Waktu (satu mesin, beban paralel) |
|---|---|---|---|
| `unicode_dasar.py` | code point, UTF-8, normalisasi NFC/NFD/NFKC, efek ke token o200k | [dijalankan] | < 1 s |
| `bpe_dari_nol.py` | BPE byte-level dari nol + cek identik dengan `tokenizers` 0.23.3 | [dijalankan] | < 2 s |
| `pakai_tokenizer_llm_mini.py` | memakai `project/llm_mini/tokenizer.py` (train, encode, decode, save, load) | [dijalankan] | < 1 s |
| `test_tokenizer.py` | uji `project/llm_mini/tokenizer.py` (5 uji; juga jalan dengan pytest) | [dijalankan] | ±1 s |
| `latih_tokenizer.py` | pipeline `tokenizers`: NFC → ByteLevel → BPE → TemplateProcessing, latih 2.000 token pada teks UU | [dijalankan] | < 1 s |
| `sentencepiece_unigram.py` | Unigram SentencePiece: training kecil, n-best, sampling, Viterbi XLM-R | [dijalankan] | < 5 s |
| `tiktoken_transformers.py` | tiktoken + `AutoTokenizer`: special token, padding kiri/kanan, mask, truncation | [dijalankan] | ±5–15 s (impor torch) |
| `embedding_lookup.py` | lookup = one-hot × W; `nn.Embedding`; ukuran V×d | [dijalankan] | ±5–15 s (impor torch) |
| `bandingkan_tokenizer.py` | token per kata, per karakter, premium lintas 10 bahasa × 8 tokenizer (NTREX-128) | [dijalankan] | ±15–45 s |
| `buat_aset_tokenizer.py` | membuat aset `tok-gpt2` dan `tok-modern` dari berkas berlisensi + cek vs tiktoken | [dijalankan] | ±2 s |
| `buat_aset_tabel.py` | mengemas aset `tabel-token-bahasa` dari sidecar riset + cek turunan | [dijalankan] | < 1 s |

---

## 1. `unicode_dasar.py` — teks adalah byte

```bash
$PY -I modules/m06-tokenisasi/code/unicode_dasar.py
```
```text
'A'          code point: U+0041               len=1  byte=1  41
'é'          code point: U+00E9               len=1  byte=2  C3 A9
'é'         code point: U+0065 U+0301        len=2  byte=3  65 CC 81
'€'          code point: U+20AC               len=1  byte=3  E2 82 AC
'ꦲ'          code point: U+A9B2               len=1  byte=3  EA A6 B2
'😀'          code point: U+1F600              len=1  byte=4  F0 9F 98 80
'👍🏽'         code point: U+1F44D U+1F3FD      len=2  byte=8  F0 9F 91 8D F0 9F 8F BD
'🇮🇩'         code point: U+1F1EE U+1F1E9      len=2  byte=8  F0 9F 87 AE F0 9F 87 A9
False 4 5 fi2A
o200k NFC: [74, 103112]  NFD: [74, 6903, 13430]
UnicodeEncodeError: 'ascii' codec can't encode character '\xe9' in position 0: ordinal not in range(128)
�
```

## 2. `bpe_dari_nol.py` — BPE byte-level dari nol, dicocokkan dengan `tokenizers`

Aturan seri sama dengan `BpeTrainer`: hitungan terbesar, lalu pasangan (ID kiri, ID kanan) terkecil; ID dasar = 256 karakter
`bytes_to_unicode` urut code point (`Ġ` = 220). Opsi: `--korpus mini|bahasa-mini|<berkas.txt> --merges N --encode " kata" --tabel K`.

```bash
$PY -I modules/m06-tokenisasi/code/bpe_dari_nol.py
```
```text
korpus: 236 byte, 37 pra-token, 21 pra-token unik
merge 1: a + n -> 'an' (16)  seri 1  ID 256  token 220  byte/token 1.0727
merge 2: k + an -> 'kan' (10)  seri 2  ID 257  token 210  byte/token 1.1238
merge 3: Ġ + m -> 'Ġm' (10)  seri 1  ID 258  token 200  byte/token 1.1800
merge 4: i + n -> 'in' (7)  seri 2  ID 259  token 193  byte/token 1.2228
merge 5: n + y -> 'ny' (7)  seri 1  ID 260  token 186  byte/token 1.2688
merge 6: Ġm + e -> 'Ġme' (6)  seri 1  ID 261  token 180  byte/token 1.3111
merge 7: a + in -> 'ain' (5)  seri 5  ID 262  token 175  byte/token 1.3486
merge 8: d + i -> 'di' (5)  seri 3  ID 263  token 170  byte/token 1.3882
merge 9: i + t -> 'it' (5)  seri 2  ID 264  token 165  byte/token 1.4303
merge 10: ny + a -> 'nya' (5)  seri 1  ID 265  token 160  byte/token 1.4750
rasio akhir 1.4750 byte/token · vocab 266 · 0.002 s
encode ' dimainkannya' -> [220, 263, 76, 262, 257, 265]  ['Ġ', 'di', 'm', 'ain', 'kan', 'nya']
decode -> ' dimainkannya'
cocok dengan tokenizers: True  (merge 10, ID [220, 263, 76, 262, 257, 265])
```

```bash
$PY -I modules/m06-tokenisasi/code/bpe_dari_nol.py --korpus bahasa-mini --merges 120
```
```text
korpus: 9423 byte, 1827 pra-token, 78 pra-token unik
merge 20: a + m -> 'am' (94)  seri 1  ID 275  token 6238  byte/token 1.5106
merge 40: Ġmeng + e -> 'Ġmenge' (46)  seri 1  ID 295  token 4999  byte/token 1.8850
merge 60: Ġbu + ku -> 'Ġbuku' (31)  seri 1  ID 315  token 4294  byte/token 2.1945
merge 80: Ġ + jok -> 'Ġjok' (25)  seri 5  ID 335  token 3740  byte/token 2.5195
merge 100: Ġs + ari -> 'Ġsari' (21)  seri 1  ID 355  token 3277  byte/token 2.8755
merge 120: n + ci -> 'nci' (17)  seri 6  ID 375  token 2899  byte/token 3.2504
rasio akhir 3.2504 byte/token · vocab 376 · 0.034 s
encode ' dimainkannya' -> [268, 76, 64, 72, 77, 301, 77, 88, 64]  ['Ġdi', 'm', 'a', 'i', 'n', 'kan', 'n', 'y', 'a']
decode -> ' dimainkannya'
cocok dengan tokenizers: True  (merge 120, ID [268, 76, 64, 72, 77, 301, 77, 88, 64])
```
(`78 pra-token unik` = 77 kata Bahasa Mini + kata pertama korpus yang tidak didahului spasi.)

## 3. `pakai_tokenizer_llm_mini.py` — tokenizer proyek `llm_mini`

ID 0–255 = nilai byte (seperti minbpe); aturan seri memakai urutan `tokenizers`, jadi daftar merge identik dengan library.

```bash
$PY -I modules/m06-tokenisasi/code/pakai_tokenizer_llm_mini.py
```
```text
287 {'<|endoftext|>': 286} [b' .', b' m', b'ng', b' me', b' d', b'mb']
[98, 117, 100, 105, 274, 97, 99, 97, 279, 107, 117, 256, 286] [b'b', b'u', b'd', b'i', b' memb', b'a', b'c', b'a', b' bu', b'k', b'u', b' .', b'<special>']
'budi membaca buku .<|endoftext|>'
True
```

## 4. `test_tokenizer.py` — uji `project/llm_mini/tokenizer.py`

```bash
$PY -I modules/m06-tokenisasi/code/test_tokenizer.py
# atau: $PY -m pytest -q modules/m06-tokenisasi/code/test_tokenizer.py   → 5 passed
```
```text
lolos  test_bahasa_mini_120_merge_sama_dengan_tokenizers  (0.06 s)
lolos  test_from_gpt2_sama_dengan_tiktoken  (0.72 s)
lolos  test_korpus_mini_10_merge  (0.00 s)
lolos  test_round_trip_200_string_acak  (0.03 s)
lolos  test_save_load_dan_special_token  (0.02 s)
5/5 uji lolos dalam 0.8 s
```
Uji: (1) korpus mini 10 merge = jejak riset (bentuk byte) dan ID ` dimainkannya` = `[32, 263, 109, 262, 257, 265]`;
(2) Bahasa Mini 120 merge = `tokenizers` 0.23.3; (3) 200 string acak Unicode (seed 1948, `llm_mini.rng`) round-trip;
(4) save/load dan perilaku special token `"none"`/`"all"`/`"none_raise"`; (5) `from_gpt2` = tiktoken r50k untuk 16 string uji R06 §4.2.

## 5. `latih_tokenizer.py` — melatih tokenizer dengan pipeline `tokenizers`

```bash
$PY -I modules/m06-tokenisasi/code/latih_tokenizer.py
```
```text
vocab 2000 · 0.16 s · ID <|bos|> = 1
['<|bos|>', 'H', 'ak', 'ĠCipta', 'Ġadalah', 'Ġhak', 'Ġeksklusif', 'Ġpencipta', '.', '<|eos|>']
[1, 42, 263, 297, 455, 396, 1437, 1378, 16, 2]
'Hak Cipta adalah hak eksklusif pencipta.'
123923 byte; ['version', 'truncation', 'padding', 'added_tokens', 'normalizer', 'pre_tokenizer', 'post_processor', 'decoder', 'model'] ; merge pertama: [['a', 'n'], ['Ġ', 'd'], ['e', 'n']]
```

## 6. `sentencepiece_unigram.py` — Unigram, n-best, sampling, Viterbi

```bash
$PY -I modules/m06-tokenisasi/code/sentencepiece_unigram.py
```
```text
1103 kalimat; terpanjang 608 byte
1000 ['<unk>', '<s>', '</s>']
['▁ke', 'ti', 'dak', 'a', 'd', 'il', 'an', '▁pencipta']
[['▁pencipta', 'an'], ['▁pencipta', 'a', 'n'], ['▁pen', 'c', 'i', 'p', 'ta', 'an']]
['▁', '<0xEA>', '<0xA6>', '<0xB2>']
['▁pencipta', 'a', 'n']
['▁pencipta', 'a', 'n']
['▁pencipta', 'an']
['▁membaca', 'kan'] [-12.2611, -8.457] -20.7181
['▁membaca', 'ka', 'n'] [-12.2611, -7.8713, -6.0935] -26.2259
['▁membaca', 'k', 'an'] [-12.2611, -7.4716, -7.2058] -26.9385
['▁memba', 'ca', 'kan'] [-12.6548, -8.6312, -8.457] -29.743
```
Tiga baris sampel (`enable_sampling=True`) berbeda di setiap jalan; `spm.set_random_generator_seed` tidak membuatnya bisa diulang di
mesin ini (dicek dengan beberapa jalan, juga dengan `num_threads=1`). Baris lain deterministik.

## 7. `tiktoken_transformers.py` — special token, padding, mask, truncation

```bash
$PY -I modules/m06-tokenisasi/code/tiktoken_transformers.py
```
```text
[28059, 16873, 154622, 11, 24664, 0] 'Selamat pagi, Indonesia!'
[b'Sel', b'amat', b' pagi']
o200k_base
KeyError: 'Could not automatically map gpt-6.3-astra to a tokeniser. P …
ValueError: Encountered text corresponding to disallowed special token '<|endoftext|>'. …
[199999] 7
� 😀
GPT2Tokenizer 50257 None
right (2, 7) [39, 7335, 50256, 50256, 50256, 50256, 50256] [1, 1, 0, 0, 0, 0, 0]
left (2, 7) [50256, 50256, 50256, 50256, 50256, 39, 7335] [0, 0, 0, 0, 0, 1, 1]
['ĠIndonesia', 'Ġ', '<|endoftext|>']
[' Indonesia', 'Hello world']
['Sel', 'am', 'at', 'Ġp']
```

## 8. `embedding_lookup.py` — lookup = one-hot × W

```bash
$PY -I modules/m06-tokenisasi/code/embedding_lookup.py
```
```text
[[0.0, 0.0, 0.0, 1.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0, 0.0, 0.0]]
[[0.2, 0.3, 0.4, 0.5], [-1.0, -0.9, -0.8, -0.7], [0.2, 0.3, 0.4, 0.5]]
True
torch.Size([3, 4]) True 24
IndexError: index out of range in self
GPT-2 small  V×d = 38,597,376  · FLOP one-hot×W per token = 2·V·d = 77,194,752
Qwen3-0.6B   V×d = 155,582,464  · FLOP one-hot×W per token = 2·V·d = 311,164,928
Gemma 4 31B  V×d = 1,409,286,144  · FLOP one-hot×W per token = 2·V·d = 2,818,572,288
```

## 9. `bandingkan_tokenizer.py` — premium token lintas bahasa (NTREX-128)

Tanpa `--ntrex`, skrip mengunduh 10 berkas NTREX-128 (±3,7 MB, CC BY-SA 4.0, tidak dibundel) dari repo resmi
`MicrosoftTranslator/NTREX` ke `.work/cache/ntrex`. Saat build, salinan riset M06 dipakai agar tidak mengunduh ulang:

```bash
$PY -I modules/m06-tokenisasi/code/bandingkan_tokenizer.py --ntrex .work/scratch/riset-M06/dl/ntrex
```
```text
1997 kalimat per bahasa · kata (spasi): {'eng': 42034, 'ind': 40159, 'msa': 38884, 'fil': 47525, 'vie': 59475, 'hin': 51954, 'arb': 38683, 'tha': 10763, 'zho': 3403, 'jpn': 2804} · karakter: {'eng': 247720, 'ind': 286972, 'msa': 277183, 'fil': 293420, 'vie': 271121, 'hin': 261575, 'arb': 231181, 'tha': 237468, 'zho': 84961, 'jpn': 111626}
  gpt2_r50k      0.6 s  {'eng': 52128, 'ind': 106189, 'msa': 102794, 'fil': 103036, 'vie': 231947, 'hin': 398023, 'arb': 235249, 'tha': 429076, 'zho': 167852, 'jpn': 149989}
  cl100k         0.6 s  {'eng': 52250, 'ind': 82027, 'msa': 81612, 'fil': 94330, 'vie': 128217, 'hin': 256489, 'arb': 164731, 'tha': 209121, 'zho': 99489, 'jpn': 119873}
  o200k          0.7 s  {'eng': 51860, 'ind': 65935, 'msa': 65707, 'fil': 77442, 'vie': 77250, 'hin': 83875, 'arb': 74306, 'tha': 94997, 'zho': 65290, 'jpn': 87927}
  qwen3.5        3.5 s  {'eng': 52831, 'ind': 58613, 'msa': 61101, 'fil': 89891, 'vie': 69849, 'hin': 109513, 'arb': 71881, 'tha': 62038, 'zho': 49188, 'jpn': 62641}
  gemma4         2.5 s  {'eng': 53048, 'ind': 61128, 'msa': 62257, 'fil': 83830, 'vie': 71768, 'hin': 71327, 'arb': 80423, 'tha': 79956, 'zho': 58051, 'jpn': 64437}
  deepseek_v4    2.3 s  {'eng': 52498, 'ind': 72242, 'msa': 72282, 'fil': 92305, 'vie': 111656, 'hin': 152649, 'arb': 89168, 'tha': 90189, 'zho': 49960, 'jpn': 77074}
  xlmr           0.9 s  {'eng': 59156, 'ind': 56890, 'msa': 55143, 'fil': 75798, 'vie': 70003, 'hin': 76361, 'arb': 71256, 'tha': 62542, 'zho': 57396, 'jpn': 67286}
  indobert       3.1 s  {'eng': 68621, 'ind': 51437, 'msa': 53911, 'fil': 92292, 'vie': 96553, 'hin': 58383, 'arb': 44167, 'tha': 15344, 'zho': 79635, 'jpn': 58315}

Premium terhadap eng (token bahasa / token acuan, tokenizer sama)
bahasa     gpt2_r50k      cl100k       o200k     qwen3.5      gemma4 deepseek_v4        xlmr    indobert
eng            1.000       1.000       1.000       1.000       1.000       1.000       1.000       1.000
ind            2.037       1.570       1.271       1.109       1.152       1.376       0.962       0.750
msa            1.972       1.562       1.267       1.157       1.174       1.377       0.932       0.786
fil            1.977       1.805       1.493       1.701       1.580       1.758       1.281       1.345
vie            4.450       2.454       1.490       1.322       1.353       2.127       1.183       1.407
hin            7.635       4.909       1.617       2.073       1.345       2.908       1.291       0.851
arb            4.513       3.153       1.433       1.361       1.516       1.699       1.205       0.644
tha            8.231       4.002       1.832       1.174       1.507       1.718       1.057       0.224
zho            3.220       1.904       1.259       0.931       1.094       0.952       0.970       1.161
jpn            2.877       2.294       1.695       1.186       1.215       1.468       1.137       0.850

Token per kata (dipisah spasi; tidak bermakna untuk tha/zho/jpn)
bahasa     gpt2_r50k      cl100k       o200k     qwen3.5      gemma4 deepseek_v4        xlmr    indobert
eng            1.240       1.243       1.234       1.257       1.262       1.249       1.407       1.633
ind            2.644       2.043       1.642       1.460       1.522       1.799       1.417       1.281
msa            2.644       2.099       1.690       1.571       1.601       1.859       1.418       1.386
fil            2.168       1.985       1.630       1.891       1.764       1.942       1.595       1.942
vie            3.900       2.156       1.299       1.174       1.207       1.877       1.177       1.623
hin            7.661       4.937       1.614       2.108       1.373       2.938       1.470       1.124
arb            6.081       4.258       1.921       1.858       2.079       2.305       1.842       1.142
tha           39.866      19.430       8.826       5.764       7.429       8.380       5.811       1.426
zho           49.325      29.236      19.186      14.454      17.059      14.681      16.866      23.401
jpn           53.491      42.751      31.358      22.340      22.980      27.487      23.996      20.797

Token per karakter
bahasa     gpt2_r50k      cl100k       o200k     qwen3.5      gemma4 deepseek_v4        xlmr    indobert
eng           0.2104      0.2109      0.2093      0.2133      0.2141      0.2119      0.2388      0.2770
ind           0.3700      0.2858      0.2298      0.2042      0.2130      0.2517      0.1982      0.1792
msa           0.3709      0.2944      0.2371      0.2204      0.2246      0.2608      0.1989      0.1945
fil           0.3512      0.3215      0.2639      0.3064      0.2857      0.3146      0.2583      0.3145
vie           0.8555      0.4729      0.2849      0.2576      0.2647      0.4118      0.2582      0.3561
hin           1.5216      0.9806      0.3207      0.4187      0.2727      0.5836      0.2919      0.2232
arb           1.0176      0.7126      0.3214      0.3109      0.3479      0.3857      0.3082      0.1910
tha           1.8069      0.8806      0.4000      0.2612      0.3367      0.3798      0.2634      0.0646
zho           1.9756      1.1710      0.7685      0.5789      0.6833      0.5880      0.6756      0.9373
jpn           1.3437      1.0739      0.7877      0.5612      0.5773      0.6905      0.6028      0.5224

Tingkat [UNK] IndoBERT: {'eng': '16/68621 = 0.02%', 'ind': '16/51437 = 0.03%', 'msa': '16/53911 = 0.03%', 'fil': '16/92292 = 0.02%', 'vie': '5403/96553 = 5.60%', 'hin': '53126/58383 = 91.00%', 'arb': '39775/44167 = 90.06%', 'tha': '7214/15344 = 47.02%', 'zho': '75303/79635 = 94.56%', 'jpn': '57044/58315 = 97.82%'}
selesai 14.3 s
```
Angka sama persis dengan sidecar riset (`tabel_token_bahasa`). Tingkat `[UNK]` IndoBERT untuk tiga bahasa yang belum ada di
sidecar (msa, fil, jpn) diambil dari keluaran ini dan ditambahkan ke aset `tabel-token-bahasa`. Waktu bervariasi (14–42 s) tergantung beban mesin.

Untuk teks sendiri (Latihan 6.2): `--paralel id.txt en.txt --tokenizer gpt2_r50k,o200k,qwen3.5` (berkas terakhir = acuan).

## 10. `buat_aset_tokenizer.py` — aset `tok-gpt2` dan `tok-modern`

```bash
$PY -I modules/m06-tokenisasi/code/buat_aset_tokenizer.py
```
```text
python 3.12.10 | tiktoken 0.14.0 | tokenizers 0.23.3
gpt2 vocab.json entri: 50257 | ID <|endoftext|>: 50256
selisih vs tiktoken r50k_base: 0
tok-gpt2: {'n_ranks': 50256, 'raw_bytes': 371070, 'gzip_bytes': 201541, 'b64_bytes': 268724, 'sha256_gzip': '086b4b4b2ceee7038ce39266f7d48abc27de87da1ad5b1290478933734e4f2aa', 'max_len': 128, 'file_bytes': 270152}
gpt-oss vocab: 199998 | added token: 21 | ID terkecil added: 199998
selisih vs tiktoken o200k_base: 0
tok-modern: {'n_ranks': 199998, 'raw_bytes': 1597668, 'gzip_bytes': 993632, 'b64_bytes': 1324844, 'sha256_gzip': '84eca81c03d9f8404048640457998765ca778515ccb42fd52eb83beaa47572e4', 'max_len': 128, 'file_bytes': 1326939}
r50k_base Selamat pagi, Indonesia! -> [48767, 321, 265, 279, 18013, 11, 16256, 0]
o200k_base Selamat pagi, Indonesia! -> [28059, 16873, 154622, 11, 24664, 0]
selesai 2.2 s
```
Hasil diuji di Node: `node tools/lib-tests/txt_check.cjs` → paritas `TXT.tok` vs tiktoken pada 1.513 baris 10 bahasa: beda 0
(r50k 148.988 token, o200k 55.778 token). Lisensi dan rincian: `assets/models/tok-gpt2.NOTICE.md`, `tok-modern.NOTICE.md`.

## 11. `buat_aset_tabel.py` — aset `tabel-token-bahasa`

```bash
$PY -I modules/m06-tokenisasi/code/buat_aset_tabel.py
```
```text
o200k        premium ind = 65935 / 51860 = 1.27140 | konteks 1.000.000 → setara 786532 token Inggris
gpt2_r50k    premium ind = 106189 / 52128 = 2.03708 | konteks 1.000.000 → setara 490898 token Inggris
qwen3.5      premium ind = 58613 / 52831 = 1.10944 | konteks 1.000.000 → setara 901352 token Inggris
gemma4       premium ind = 61128 / 53048 = 1.15231 | konteks 1.000.000 → setara 867818 token Inggris
gpt2_r50k    1.000 kata Indonesia → 2644.2 token
cl100k       1.000 kata Indonesia → 2042.6 token
o200k        1.000 kata Indonesia → 1641.8 token
qwen3.5      1.000 kata Indonesia → 1459.5 token
gemma4       1.000 kata Indonesia → 1522.1 token
deepseek_v4  1.000 kata Indonesia → 1798.9 token
rata-rata token per kata berimbuhan (26 kata): {'r50k_base': 4.38, 'o200k_base': 2.81, 'qwen3.5': 1.92, 'gemma4': 2.38, 'indobert': 1.35}
ditulis assets/models/tabel-token-bahasa.js 9038 byte
```
