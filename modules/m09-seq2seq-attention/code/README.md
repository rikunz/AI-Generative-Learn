# Kode pendamping M09 — Seq2seq & Lahirnya Attention

Semua perintah dijalankan dari folder modul `modules/m09-seq2seq-attention/` dengan Python venv kursus
(`..\..\.work\venv\Scripts\python.exe`; Python 3.12.10, torch 2.16.0+cpu, transformers 5.27.1,
sacrebleu 2.6.0, sentencepiece 0.2.3, numpy 2.5.5). Keluaran di bawah adalah keluaran nyata dari mesin pembuat
kursus (Windows 11, CPU, 25 Des 2026; satu mesin dengan beban paralel, jadi angka waktu hanya perkiraan).
Di Windows, set `PYTHONIOENCODING=utf-8` bila mencetak ke pipe.

| Berkas | Tingkat verifikasi | Isi |
|---|---|---|
| `angka_attention.py` | dijalankan | hitungan tangan attention aditif/dot/general/concat dan Nadaraya–Watson (s-bahdanau, s-luong, s-cara-pandang) |
| `seq2seq_attention.py` | smoke (≤ 25 detik) | encoder–decoder BiGRU + `AdditiveAttention` Bahdanau, kode lengkap; training dibatasi waktu pada tugas mainan |
| `beam_search.py` | dijalankan | greedy, beam, pencarian menyeluruh, normalisasi panjang pada model mainan (+ `--latihan p`) |
| `topk_bmm_demo.py` | dijalankan | satu langkah beam dengan `torch.topk`, context vector dengan `torch.bmm`, dan jebakannya |
| `bleu_dari_nol.py` | dijalankan | BLEU dari nol, dibandingkan dengan sacreBLEU untuk 9 vektor uji dan korpus 20 kalimat |
| `kapasitas_vektor.py` | dijalankan | model kapasitas "satu vektor" (numpy) untuk lab-bottleneck mode B |
| `ekstrak_alignment.py` | dijalankan (inferensi CPU) | opus-mt-id-en → aset `assets/models/marian-align.js` + NOTICE |
| `introspeksi_fns.py` | introspeksi | signature kartu fungsi dari venv |

Tidak ada training sungguhan. `seq2seq_attention.py` adalah smoke test: ia membuktikan kode berjalan, shape benar,
masker bekerja, dan loss turun. Rekaman lab-bottleneck mode A berasal dari riset R09 (`bottleneck_gru2.py`,
38 detik per model) dan tidak diulang di sini.

## angka_attention.py `[dijalankan]`

```text
python code\angka_attention.py
```
```text
== Bahdanau (aditif): e_j = v^T tanh(W s + U h_j) ==
W s = [ 0.5 -1. ]
j=1: U h = [2. 0.], z = [ 2.5 -1. ], tanh z = [ 0.9866 -0.7616], e = 1.7482
j=2: U h = [0. 1.], z = [0.5 0. ], tanh z = [0.4621 0.    ], e = 0.4621
j=3: U h = [2. 1.], z = [2.5 0. ], tanh z = [0.9866 0.    ], e = 0.9866
exp(e) = [5.7443 1.5874 2.6821] jumlah 10.014
alpha = [0.5736 0.1585 0.2678] | jumlah 1.0
c = [0.8415 0.4264]

== Luong pada vektor yang sama (q = s diperlakukan sebagai h_t) ==
dot     : skor [ 0.5 -1.  -0.5] alpha [0.6285 0.1402 0.2312] c [0.8598 0.3715]
general : skor [ 0.5  -1.75 -1.25] alpha [0.7818 0.0824 0.1358] c [0.9176 0.2182]
concat  : skor [1.7482 0.4621 0.9866] alpha [0.5736 0.1585 0.2678] (identik dengan aditif)
scaled dot (pratinjau M10): skor [ 0.3536 -0.7071 -0.3536] alpha [0.5437 0.1882 0.2681]

== Uji tepi skor dot ==
s = [0. 0.] -> alpha [0.3333333 0.3333333 0.3333333] c [0.6667 0.6667]
s = [  5. -10.] -> alpha [0.9999543 0.0000003 0.0000454] c [1. 0.]

== Nadaraya–Watson: y_hat = sum softmax(-(q - x_i)^2 / 2 sigma^2) y_i ==
q=2.6, sigma=0.5: skor=[ -5.12  -0.72  -0.32  -3.92 -11.52], bobot=[0.0048 0.3929 0.5862 0.016  0.    ], y_hat=2.4362
q=2.6, sigma=1.0: skor=[-1.28 -0.18 -0.08 -0.98 -2.88], bobot=[0.1127 0.3385 0.3741 0.1521 0.0227], y_hat=2.7275
q=2.6, sigma=0.1: skor=[-128.  -18.   -8.  -98. -288.], bobot=[0. 0. 1. 0. 0.], y_hat=2.0000
q=2.6, sigma=100.0: skor=[-0.0001 -0.     -0.     -0.0001 -0.0003], bobot=[0.2 0.2 0.2 0.2 0.2], y_hat=3.0000
q=4.5, sigma=0.5: skor=[-24.5 -12.5  -4.5  -0.5  -0.5], bobot=[0.     0.     0.0091 0.4955 0.4955], y_hat=4.4773
selisih maks bobot (kuadrat vs dot + bias kunci): 5.551115123125783e-16
dot saja (tanpa -k^2/2s^2): bobot [0. 0. 0. 0. 1.] y_hat 4.0
kuis 6: titik (1,2) dan (3,6), q = 2 -> 4.0
```

## seq2seq_attention.py `[smoke]`

```text
set NT=1 && python code\seq2seq_attention.py 20
```
```text
contoh tangan: alpha = [0.5736, 0.1585, 0.2678] c = [0.8415, 0.4264]
parameter: 26299 | loss acak yang diharapkan ≈ ln 11 = 2.3979
shape src (64, 10) logits (64, 11, 11) alphas (64, 11, 10) | sum alpha baris pertama = 1.0 | alpha pada PAD = 0.0
  langkah    0  loss 2.4302  (0.2 s)
  langkah  100  loss 0.1257  (6.1 s)
  langkah  200  loss 0.0191  (12.3 s)
  langkah  300  loss 0.0152  (18.3 s)
selesai: 331 langkah, 20.0 detik; loss awal 2.4302 -> akhir 0.0032
sumber   : [3, 4, 5, 6, 7, 8] 
keluaran : [8, 7, 6, 5, 4, 3, 2] (2 = </s>)
argmax alpha per langkah: [5, 4, 3, 2, 1, 0, 0] <- tugas membalik: 5, 4, 3, 2, 1, 0 = anti-diagonal
SMOKE LOLOS
```
Waktu dinding total ±32 detik termasuk impor torch. Jumlah langkah per 20 detik bergantung pada beban mesin
(riset R09: 588 langkah per 22 detik); loss pada langkah 0 dan 100 deterministik karena seed tetap.

## beam_search.py `[dijalankan]`

```text
python code\beam_search.py
```
```text
Tujuh kalimat lengkap (tanpa normalisasi):
  </s>       P=0.25000  logP=-1.3863
  b a </s>   P=0.21600  logP=-1.5325
  a </s>     P=0.18000  logP=-1.7148
  a a </s>   P=0.07875  logP=-2.5415
  a b </s>   P=0.06750  logP=-2.6956
  b </s>     P=0.03000  logP=-3.5066
  b b </s>   P=0.01500  logP=-4.1997

Beam B=1 (tanpa normalisasi):
  langkah 1: kandidat = [('a', 0.45), ('b', 0.3), ('</s>', 0.25)] 
             simpan  = [('a', 0.45)]
  langkah 2: kandidat = [('a </s>', 0.18), ('a a', 0.1575), ('a b', 0.1125)] 
             simpan  = [('a </s>', 0.18)]
  selesai: [('a </s>', 0.18)] -> pilih a </s>

Beam B=2 (tanpa normalisasi):
  langkah 1: kandidat = [('a', 0.45), ('b', 0.3), ('</s>', 0.25)] 
             simpan  = [('a', 0.45), ('b', 0.3)]
  langkah 2: kandidat = [('b a', 0.24), ('a </s>', 0.18), ('a a', 0.1575), ('a b', 0.1125), ('b b', 0.03), ('b </s>', 0.03)] 
             simpan  = [('b a', 0.24), ('a </s>', 0.18)]
  langkah 3: kandidat = [('b a </s>', 0.216)] 
             simpan  = [('b a </s>', 0.216)]
  selesai: [('b a </s>', 0.216), ('a </s>', 0.18)] -> pilih b a </s>

Beam B=3 (tanpa normalisasi):
  langkah 1: kandidat = [('a', 0.45), ('b', 0.3), ('</s>', 0.25)] 
             simpan  = [('a', 0.45), ('b', 0.3), ('</s>', 0.25)]
  langkah 2: kandidat = [('b a', 0.24), ('a </s>', 0.18), ('a a', 0.1575), ('a b', 0.1125), ('b b', 0.03), ('b </s>', 0.03)] 
             simpan  = [('b a', 0.24), ('a </s>', 0.18), ('a a', 0.1575)]
  langkah 3: kandidat = [('b a </s>', 0.216), ('a a </s>', 0.0787)] 
             simpan  = [('b a </s>', 0.216), ('a a </s>', 0.0787)]
  selesai: [('</s>', 0.25), ('b a </s>', 0.216), ('a </s>', 0.18), ('a a </s>', 0.0787)] -> pilih </s>

Tabel vektor uji lab (pemenang dan skor):
  tanpa    : B=1 a </s> (-1.7148) | B=2 b a </s> (-1.5325) | B=3 </s> (-1.3863) | menyeluruh </s>
  |Y|^1    : B=1 a </s> (-0.8574) | B=2 b a </s> (-0.5108) | B=3 b a </s> (-0.5108) | menyeluruh b a </s>
  GNMT 0.6 : B=1 a </s> (-1.5633) | B=2 b a </s> (-1.2895) | B=3 b a </s> (-1.2895) | menyeluruh b a </s>
  GNMT 0.2 : B=1 a </s> (-1.6627) | B=2 b a </s> (-1.4468) | B=3 </s> (-1.3863) | menyeluruh </s>
  GNMT 1.0 : B=1 a </s> (-1.4698) | B=2 b a </s> (-1.1494) | B=3 b a </s> (-1.1494) | menyeluruh b a </s>

lp GNMT alpha=0.6: lp(1) = 1.0 lp(3) = 1.1884 lp(10) = 1.7329 lp(20) = 2.3544
ambang alpha GNMT (b a </s> mengalahkan </s>): 0.3485
ruang pencarian V^T untuk V = 30.000, T = 20: 3.487e+89
```

Latihan 9.2:
```text
python code\beam_search.py --latihan 0.15
```
```text
Latihan 9.2: P(</s>|<s>) = 0.15, P(a|<s>) = 0.5100, P(b|<s>) = 0.3400
  B=1: a </s>  P=0.2040
  B=2: b a </s>  P=0.2448
  B=3: b a </s>  P=0.2448
  menyeluruh: b a </s>  P=0.2448
  ambang p (keluaran kosong menang): 0.288/1.288 = 0.2236
```

## topk_bmm_demo.py `[dijalankan]`

```text
python code\topk_bmm_demo.py
```
```text
values  [-1.4271, -1.7148] -> P [0.24, 0.18]
indices [3, 2] -> (beam, token) = [(1, 0), (0, 2)]
tipe hasil: topk
bmm: (4, 1, 7) @ (4, 7, 16) -> (4, 1, 16)
cocok dengan jumlah berbobot manual: True
bmm tanpa unsqueeze -> batch1 must be a 3D tensor
bmm dengan 2D -> batch2 must be a 3D tensor
matmul (broadcast): (4, 1, 16)
```

## bleu_dari_nol.py `[dijalankan]`

```text
python code\bleu_dari_nol.py
```
```text
BLEU-2 kucing        ours=69.7675 sacre=69.7675 BP=0.8825 counts=[7, 5]/[8, 7] len=8/9
BLEU-4 kucing        ours=44.1248 sacre=44.1248 BP=0.8825 counts=[7, 5, 3, 1]/[8, 7, 6, 5] len=8/9
sinonim Mom/Mother   ours=80.9107 sacre=80.9107 BP=1.0000 counts=[6, 5, 4, 3]/[7, 6, 5, 4] len=7/7
identik              ours=100.0000 sacre=100.0000 BP=1.0000 counts=[7, 6, 5, 4]/[7, 6, 5, 4] len=7/7
salah makna Dewi     ours=26.2691 sacre=26.2691 BP=1.0000 counts=[4, 2, 1, 0]/[7, 6, 5, 4] len=7/7
Papineni the x7      ours=7.8098 sacre=7.8098 BP=1.0000 counts=[2, 0, 0, 0]/[7, 6, 5, 4] len=7/7
urutan acak          ours=7.9271 sacre=7.9271 BP=0.8825 counts=[7, 0, 0, 0]/[8, 7, 6, 5] len=8/9
pendek benar         ours=6.0230 sacre=6.0230 BP=0.2865 counts=[3, 0, 0, 0]/[4, 3, 2, 1] len=4/9
kuis 7 (BLEU-2)      ours=30.3265 sacre=30.3265 BP=0.6065 counts=[3, 1]/[4, 3] len=4/6
korpus beam 6: ours 51.4037 | sacre 51.4037 (corpus_bleu 51.4037) | BLEU = 51.40 81.9/64.4/49.0/37.2 (BP = 0.923 ratio = 0.926 hyp_len = 138 ref_len = 149)
  signature: nrefs:1|case:mixed|eff:no|tok:13a|smooth:exp|version:2.6.0
  chrF2: chrF2 = 72.57
korpus greedy: ours 53.2787 | sacre 53.2787 (corpus_bleu 53.2787) | BLEU = 53.28 82.7/66.4/51.5/38.0 (BP = 0.931 ratio = 0.933 hyp_len = 139 ref_len = 149)
rata-rata sentence_bleu (beam 6) = 50.4849  <- bukan BLEU korpus
per kalimat (beam 6):
   44.12  The black cat sleeps in the kitchen.  ||  The black cat is sleeping in the kitchen.
  100.00  Budi bought a new book at the market.  ||  Budi bought a new book at the market.
   20.55  My home is near school.  ||  My house is near the school.
   25.85  The sari is reading the red book.  ||  Sari is reading a red book.
   30.74  The big dog's chasing the ball.  ||  The big dog chased the ball.
   45.48  I don't like hot coffee.  ||  I do not like hot coffee.
  100.00  They went to the beach yesterday.  ||  They went to the beach yesterday.
   26.27  It was read by a goddess.  ||  The book was read by Dewi.
   80.91  Mom cooked fried rice for us.  ||  Mother cooked fried rice for us.
   64.32  Where's the nearest train station?  ||  Where is the nearest train station?
    8.64  My sister likes to play soccer.  ||  My little brother likes playing football.
   16.58  The door was red.  ||  The door of the house is red.
   33.28  Three goats eating grass in the fields.  ||  Three goats are eating grass in the rice field.
   27.22  It's been raining since morning.  ||  It has been raining since the morning.
   53.73  We learned English every day.  ||  We study English every day.
   49.76  Have you eaten?  ||  Have you eaten yet?
   50.00  The red car belonged to my father.  ||  The red car belongs to my father.
  100.00  Our new teacher is very friendly.  ||  Our new teacher is very friendly.
   51.33  He wrote a long letter to a friend.  ||  She wrote a long letter to her friend.
   80.91  That little bird sings every morning.  ||  The little bird sings every morning.
tok13a: ['I', "don't", 'like', 'hot', 'coffee', ',', 'Mr', '.', "Budi's", '3.5', '-', 'km', 'run', '.']
```

## kapasitas_vektor.py `[dijalankan]`

```text
python code\kapasitas_vektor.py
```
```text
V = 8; 4000 percobaan untuk T < 16, 1500 untuk T >= 16
d \ T       1      2      4      8     12     16     24     32
d = 8    1.000  0.791  0.517  0.368  0.307  0.279  0.245  0.227
d = 16   1.000  0.970  0.720  0.500  0.412  0.360  0.306  0.276
d = 32   1.000  0.999  0.902  0.682  0.560  0.488  0.403  0.358
d = 64   1.000  1.000  0.987  0.872  0.750  0.666  0.553  0.482
d = 4    1.000  0.494  0.367  0.276  0.238  0.223  0.204  0.186 (seed terpisah)
simpangan derau ~ sqrt((T-1)/d), d = 32: [0.306, 0.468, 0.685]
tebakan acak 1/V untuk V = 8: 0.125
```
Waktu ±26 detik. Selisih dengan tabel riset R09: d = 8, T = 2 memberi 0.791 (riset 0,792); sel lain sama.
Lab di browser memakai algoritme yang sama dengan RNG mulberry32, sehingga cocok dalam galat Monte Carlo
(selftest: d = 32 → 0,9017 / 0,6829 / 0,4898 untuk T = 4 / 8 / 16).

## ekstrak_alignment.py `[dijalankan]`

```text
set HF_HUB_OFFLINE=1 && python code\ekstrak_alignment.py
```
(`HF_HUB_OFFLINE=1` opsional; dipakai karena model sudah ada di cache `.work/cache/hf`. Unduhan pertama ±291 MB
untuk `model.safetensors` revisi `refs/pr/2`.)
```text
model dimuat 3.8 s | parameter 72,718,336 | commit b7a06a6a2bb269a4de8cdad71940035eae97cea7 | transformers 5.27.1 | torch 2.16.0+cpu
inferensi 20 kalimat (beam 6 + greedy + forward): 17.9 s
Kucing hitam itu tidur di dapur.  ->  The black cat sleeps in the kitchen.   (greedy: The black cat sleeps in the kitchen.)
Budi membeli buku baru di pasar.  ->  Budi bought a new book at the market.   (greedy: Budi bought a new book at the market.)
Rumah saya dekat sekolah.  ->  My home is near school.   (greedy: My house is near school.)
Sari sedang membaca buku merah.  ->  The sari is reading the red book.   (greedy: The sari is reading the red book.)
Anjing besar itu mengejar bola.  ->  The big dog's chasing the ball.   (greedy: The big dog is chasing the ball.)
Saya tidak suka kopi panas.  ->  I don't like hot coffee.   (greedy: I don't like hot coffee.)
Mereka pergi ke pantai kemarin.  ->  They went to the beach yesterday.   (greedy: They went to the beach yesterday.)
Buku itu dibaca oleh Dewi.  ->  It was read by a goddess.   (greedy: It was read by the Goddess.)
Ibu memasak nasi goreng untuk kami.  ->  Mom cooked fried rice for us.   (greedy: Mom cooked fried rice for us.)
Di mana stasiun kereta terdekat?  ->  Where's the nearest train station?   (greedy: Where's the nearest train station?)
Adik saya suka bermain sepak bola.  ->  My sister likes to play soccer.   (greedy: My sister likes to play soccer.)
Pintu rumah itu berwarna merah.  ->  The door was red.   (greedy: The door was red.)
Tiga ekor kambing makan rumput di sawah.  ->  Three goats eating grass in the fields.   (greedy: Three goats eating grass in the fields.)
Hujan turun sejak pagi.  ->  It's been raining since morning.   (greedy: It's been raining since morning.)
Kami belajar bahasa Inggris setiap hari.  ->  We learned English every day.   (greedy: We learned English every day.)
Apakah kamu sudah makan?  ->  Have you eaten?   (greedy: Have you eaten?)
Mobil merah itu milik ayah saya.  ->  The red car belonged to my father.   (greedy: The red car belonged to my father.)
Guru baru kami sangat ramah.  ->  Our new teacher is very friendly.   (greedy: Our new teacher is very friendly.)
Dia menulis surat panjang kepada temannya.  ->  He wrote a long letter to a friend.   (greedy: He wrote a long letter to a friend.)
Burung kecil itu bernyanyi setiap pagi.  ->  That little bird sings every morning.   (greedy: That little bird sings every morning.)
akurasi argmax vs tautan emas: {"keluaran": {"L1": 0.175, "L2": 0.206, "L3": 0.238, "L4": 0.762, "L5": 0.81, "L6": 0.889, "L6_head0": 0.905, "L5_head7": 0.841}, "masukan": {"L1": 0.984, "L2": 0.984, "L3": 0.968, "L4": 0.365, "L5": 0.222, "L6": 0.206}, "massa_eos": {"L1": 0.496, "L2": 0.368, "L3": 0.245, "L4": 0.344, "L5": 0.334, "L6": 0.422}, "n_tautan": 63}
ditulis D:\Thoriq\Courses\AI Generative\assets\models\marian-align.js: 59,047 byte | sha256(JSON) 6c9116b59e96e6452eb99f0e83a2d5ec02a29ef45fb8ce1e1fbb24db9b9eaa94
uji: black-hitam 0.956 | cat-Kucing 0.969 | The-(Kucing, hitam, itu) [0.416, 0.204, 0.232]
uji: nearest-terdekat 0.817 | train-kereta 0.923 | station-stasiun 0.873
uji: goddess-Dewi 0.939 | It-(Buku, itu) [0.48, 0.353]
normalisasi ulang tanpa </s> (black-hitam): 0.957
total waktu 22.1 s
```
Hasilnya ditulis ke `assets/models/marian-align.js` dan `assets/models/marian-align.NOTICE.md`. Dibandingkan dengan
prototipe di sidecar riset R09: teks keluaran identik, matriks berbeda paling banyak 0,001 (pembulatan 3 desimal
pada operasi floating-point multithread).

## introspeksi_fns.py `[introspeksi]`

```text
python code\introspeksi_fns.py
```
```text
torch 2.16.0+cpu | transformers 5.27.1 | sacrebleu 2.6.0
bmm(input, mat2, *, out=None) -> Tensor
topk(input, k, dim=None, largest=True, sorted=True, *, out=None) -> (Tensor, LongTensor)
MarianMTModel.from_pretrained (pretrained_model_name_or_path: str | os.PathLike | None, *model_args, config: transformers.configuration_utils.PreTrainedConfig | str | os.PathLike | None = None, cache_dir: str | os.PathLike | None = None, ignore_mismatched_sizes: bool = False, force_download: bool = False, local_files_only: bool = False, token: str | bool | None = None, revision: str = 'main', use_safetensors: bool | None = None, weights_only: bool = True, fusion_config: dict[str, bool | dict[str, typing.Any]] | None = None, disable_mmap: bool | None = None, **kwargs) -> ~SpecificPreTrainedModelType
MarianMTModel.forward (self, input_ids: torch.LongTensor | None = None, attention_mask: torch.Tensor | None = None, decoder_input_ids: torch.LongTensor | None = None, decoder_attention_mask: torch.Tensor | None = None, encoder_outputs: tuple[torch.Tensor] | transformers.modeling_outputs.BaseModelOutput | None = None, cache: transformers.cache_utils.Cache | None = None, inputs_embeds: torch.Tensor | None = None, decoder_inputs_embeds: torch.Tensor | None = None, labels: torch.LongTensor | None = None, use_cache: bool | None = None, **kwargs: Unpack[transformers.utils.generic.TransformersKwargs]) -> transformers.modeling_outputs.Seq2SeqLMOutput
MarianTokenizer (self, source_spm, target_spm, vocab, target_vocab_file=None, source_lang=None, target_lang=None, unk_token='<unk>', eos_token='</s>', pad_token='<pad>', model_max_length=512, sp_model_kwargs: dict[str, typing.Any] | None = None, separate_vocabs=False, **kwargs) -> None
MRO tokenizer: MarianTokenizer -> PythonBackend -> PreTrainedTokenizerBase
sacrebleu.corpus_bleu (hypotheses: Sequence[str], references: Sequence[Sequence[str]], smooth_method='exp', smooth_value=None, force=False, lowercase=False, tokenize='13a', use_effective_order=False) -> sacrebleu.metrics.bleu.BLEUScore
sacrebleu.sentence_bleu (hypothesis: str, references: Sequence[str], smooth_method: str = 'exp', smooth_value: Optional[float] = None, lowercase: bool = False, tokenize='13a', use_effective_order: bool = True) -> sacrebleu.metrics.bleu.BLEUScore
sacrebleu.metrics.BLEU (self, lowercase: bool = False, force: bool = False, tokenize: Optional[str] = None, smooth_method: str = 'exp', smooth_value: Optional[float] = None, max_ngram_order: int = 4, effective_order: bool = False, trg_lang: str = '', references: Optional[Sequence[Sequence[str]]] = None)
BLEU.corpus_score (self, hypotheses: Sequence[str], references: Optional[Sequence[Sequence[str]]], n_bootstrap: int = 1) -> Any
BLEU.sentence_score (self, hypothesis: str, references: Sequence[str]) -> sacrebleu.metrics.bleu.BLEUScore
get_signature() sebelum evaluasi -> ValueError: Number of references unknown, please evaluate the metric first.
```
