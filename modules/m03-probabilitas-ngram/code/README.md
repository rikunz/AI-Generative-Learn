# Kode pendamping M03 — Probabilitas, Teori Informasi & Language Model N-gram

Semua skrip di folder ini **[dijalankan]** di mesin pembuat kursus (Windows 11, CPU, Python 3.12.10, torch 2.16.0+cpu, numpy 2.5.5, nltk 3.10.4, pypdf 7.4.2; venv `.work/venv`) pada 24 Desember 2026. Tidak ada training: semuanya hitungan frekuensi, enumerasi, atau satu perhitungan maju dengan angka acak. Keluaran di bawah disalin apa adanya.

Jalankan dari folder modul (`modules/m03-probabilitas-ngram/`):

```bash
../../.work/venv/Scripts/python.exe code/<nama>.py
```

Di Windows, bila mencetak karakter non-ASCII ke pipe, set `PYTHONIOENCODING=utf-8`.

| Berkas | Isi | Waktu (satu mesin, beban paralel) |
|---|---|---|
| `entropy_tools.py` | surprisal, entropy, cross-entropy, KL, perplexity, softmax, log-sum-exp + `assert` vektor uji R03 §7.2–7.3 + `demo_torch()` | ±5–15 detik (termasuk antrean torch) |
| `ngram_lm.py` | kelas `NGramLM` (MLE, add-k, Kneser–Ney terinterpolasi SLP3 C.6–C.11), perplexity, sampling; `--bahasa-mini`, `--sampel`, `--nltk-check` | ±3–25 detik |
| `bahasa_mini_angka.py` | angka eksak Bahasa Mini v1: chain rule, entropy rate, awalan per kedalaman, F_n, KL per awalan | ±10–20 detik |
| `statistik_uu.py` | hukum Zipf, ledakan konteks, F_n karakter pada teks UU 28/2014 | ±2–5 detik |
| `buat_aset_uu28.py` | membuat `assets/models/teks-uu28-2014.js` dari PDF resmi (jalankan dengan `-I`) | ±2–10 detik (tergantung unduhan) |
| `cuplikan_*.py` | lima cuplikan yang ditampilkan di halaman, persis sama isinya | < 10 detik masing-masing |

Skrip `ngram_lm.py --bahasa-mini`, `--sampel`, dan `bahasa_mini_angka.py` memakai `project/llm_mini/bahasa_mini.py` (kembar Python dari `TXT.mini` di browser).

## entropy_tools.py

```text
entropy_tools: semua assert lolos

# contoh 4 simbol (nasi, roti, sate, ikan)
surprisal p (bit): [1.0, 2.0, 3.0, 3.0]
surprisal q (bit): [0.5146, 3.3219, 3.3219, 3.3219]
H(p)      = 1.750000 bit = 1.213008 nat
H(q)      = 1.356780 bit = 0.940448 nat
H(p,q)    = 1.918251 bit = 1.329630 nat
H(q,p)    = 1.500000 bit = 1.039721 nat
KL(p||q)  = 0.168251 bit = 0.116622 nat
KL(q||p)  = 0.143220 bit = 0.099273 nat
H(p,u)    = 2.000000 bit = 1.386294 nat
KL(p||u)  = 0.250000 bit = 0.173287 nat
KL(u||p)  = 0.250000 bit = 0.173287 nat
PPL(p) = 3.363586   PPL model q pada data p = 3.779645
segitiga: KL(A||C) = 2.5359 > KL(A||B) + KL(B||C) = 0.5310 + 0.7370 = 1.2680

# MLE: setelah 'makan' teramati nasi 4, roti 3, sate 2, ikan 1
NLL MLE (0,4 0,3 0,2 0,1)  = 12.7985 nat (1.2799 per token)
NLL seragam                = 13.8629 nat (1.3863 per token)
NLL (0,3 0,3 0,2 0,2)      = 13.2561 nat (1.3256 per token)

# softmax logit [2, 1, 0,1] pada beberapa temperature
T =  0.1: p = [0.999955, 4.5e-05, 0.0]  H = 0.000499 nat  PPL = 1.0005
T =  0.5: p = [0.863777, 0.1169, 0.019323]  H = 0.453668 nat  PPL = 1.5741
T =  1.0: p = [0.659001, 0.242433, 0.098566]  H = 0.846738 nat  PPL = 2.3320
T =  2.0: p = [0.501688, 0.304289, 0.194023]  H = 1.026244 nat  PPL = 2.7906
T = 10.0: p = [0.366059, 0.331224, 0.302716]  H = 1.095598 nat  PPL = 2.9910

# log-sum-exp dan batas overflow
ambang exp float32 = ln(max float32) = 88.7228
ambang exp float64 = ln(max float64) = 709.7827
naif: exp(z) = [inf inf inf]  softmax naif = [nan nan nan]
stabil: lse = 1002.4076059644  softmax = [0.090031, 0.244728, 0.665241]
lse([-1000, -1001, -1002]) = -999.5923940356
lse([88, 89]) = 89.3132616875

# loss awal model seragam = ln V
V =      4: ln V = 1.3863 nat (PPL = V)
V =     27: ln V = 3.2958 nat (PPL = V)
V =     87: ln V = 4.4659 nat (PPL = V)
V =    512: ln V = 6.2383 nat (PPL = V)
V =  50257: ln V = 10.8249 nat (PPL = V)

# PyTorch 2.16.0+cpu
cross_entropy none : tensor([0.4170, 0.2200, 0.2038])
cross_entropy mean : 0.280308
cross_entropy sum  : 0.840925
nll(log_softmax)   : 0.280308
ignore_index -100  : 0.310438
label_smoothing 0,1: 0.410308
JEBAKAN softmax dulu: 0.72287
grad logit         : [-0.340999, 0.242433, 0.098566]  softmax - onehot: [-0.340999, 0.242433, 0.098566]
logsumexp [1000..] : 1002.4075927734375
exp(89) float32    : inf
log(softmax([0,120])): [-inf, 0.0]
log_softmax([0,120]) : [-120.0, 0.0]
multinomial 10.000 : [0.4961, 0.25, 0.1267, 0.1272]
Categorical        : entropy 1.213008 nat, perplexity 3.363586 , log_prob(0) -0.693147
```

## ngram_lm.py --bahasa-mini --sampel --nltk-check

Tanpa flag, skrip hanya mencetak lima baris pertama (korpus mini lima kalimat dan assert).

```text
P(w | melihat): {'</s>': 0.15, 'ayam': 0.05, 'budi': 0.05, 'dewi': 0.05, 'kucing': 0.35, 'makan': 0.15, 'melihat': 0.05, 'sari': 0.05, 'sate': 0.05, 'tidur': 0.05}
continuation N1+(• w): {('</s>',): 3, ('ayam',): 1, ('budi',): 1, ('dewi',): 1, ('kucing',): 2, ('makan',): 3, ('melihat',): 1, ('sari',): 1, ('sate',): 1, ('tidur',): 1}
PPL uji  MLE: inf  add-1: 5.3924  KN: 3.7199
statistik trigram: {'orde': 3, 'konteks_unik': 13, 'ngram_unik': 17, 'konteks_mungkin': 100, 'V': 10}
ngram_lm: semua assert lolos
latih corpus(20000, 1): 142615 token terprediksi; uji corpus(2000, 2): 14229
orde | KN d=0,75 | add-1 | add-0,1 | add-0,01 | token uji MLE=0 | PPL latih KN | konteks unik | n-gram unik
   1 |    39.297 | 39.298 |  39.296 |   39.296 |           0.00% |       39.648 |            1 |          78
   2 |     4.583 | 4.768 |   4.594 |    4.576 |           0.00% |        4.584 |           78 |         562
   3 |     3.572 | 4.377 |   3.673 |    3.588 |           0.11% |        3.526 |          562 |        2520
   4 |     3.396 | 5.343 |   3.804 |    3.603 |           1.72% |        3.256 |         2471 |        7503
   5 |     3.245 | 6.668 |   4.199 |    3.767 |           4.17% |        3.044 |         7210 |       12675
lantai (entropy rate eksak v1): PPL 2.9211; V = 87; waktu 4.4 s
sampel MLE 1000 kalimat per orde, rng mulberry32 seed 7 (satu rng per orde)
orde 1: valid 0.0%  salinan persis korpus latih 0.0%  contoh ['. . ucok melihat hewan burung di', 'itu membaca', '. membuka enam']
orde 2: valid 36.2%  salinan persis korpus latih 28.9%  contoh ['agus adalah kucing yang melihat kursi baru .', 'made lari .', 'joko melihat kunci .']
orde 3: valid 50.9%  salinan persis korpus latih 45.2%  contoh ['agus lari ke sekolah .', 'hewan budi adalah anjing .', 'rina membeli buku .']
orde 4: valid 61.1%  salinan persis korpus latih 55.8%  contoh ['agus lari ke taman .', 'hewan budi adalah anjing .', 'rina membeli buku . dia membaca buku itu .']
orde 5: valid 79.2%  salinan persis korpus latih 76.8%  contoh ['agus lari ke taman .', 'hewan budi adalah anjing .', 'rina membeli buku . dia membaca buku itu .']
n=2 P(kucing | melihat): NGramLM 0.350000  nltk 0.350000
n=2 P(ayam | melihat): NGramLM 0.050000  nltk 0.050000
n=2 P(makan | melihat): NGramLM 0.150000  nltk 0.150000
n=2 P(</s> | melihat): NGramLM 0.150000  nltk 0.150000
n=3 P(ayam | makan sate): NGramLM 0.825000  nltk 0.825000
n=3 P(kucing | budi melihat): NGramLM 0.512500  nltk 0.512500
n=3 P(tidur | <s> kucing): NGramLM 0.381250  nltk 0.381250
n=3 P(</s> | melihat kucing): NGramLM 0.456250  nltk 0.456250
padded_everygram_pipeline(3): P(</s> | melihat kucing) = 0.476103 (menambah n−1 </s>)
default discount nltk: 0.1 · len(vocab) = 12
```

Catatan: angka sampel (valid / salinan) bergantung pada sampler. Sampler di sini sama persis dengan `TXT.ngram.sample` di browser (mulberry32 seed 7, kumulatif menurut urutan vocab, ambil indeks pertama dengan akumulasi > u·S), sehingga lab Mesin Shannon menampilkan angka yang sama. Riset R03 memakai sampler lain dan melaporkan 31,8/25,3; 48,9/42,1; 63,4/58,5; 78,5/77,5 (%) untuk orde 2–5: pola sama, angka berbeda.

## bahasa_mini_angka.py

```text
# 1. chain rule (peluang eksak token demi token)
budi makan nasi .                          P = 0.000457333  ln P = -7.690098  log2 P = -11.094466
    budi 0.071726; makan 0.081328; nasi 0.200000; . 0.392000; </s> 1.000000
kucing yang makan nasi itu mengeong .      P = 0.001400000  ln P = -6.571283  log2 P = -9.480357
    kucing 0.053810; yang 0.557522; makan 0.333333; nasi 0.200000; itu 0.700000; mengeong 1.000000; . 1.000000; </s> 1.000000
dua tambah tiga sama dengan lima .         P = 0.001818182  ln P = -6.309918  log2 P = -9.103288
    dua 0.014545; tambah 1.000000; tiga 0.125000; sama 1.000000; dengan 1.000000; lima 1.000000; . 1.000000; </s> 1.000000
hewan budi adalah anjing .                 P = 0.008333333  ln P = -4.787492  log2 P = -6.906891
    hewan 0.050000; budi 0.166667; adalah 1.000000; anjing 1.000000; . 1.000000; </s> 1.000000
budi membeli buku . dia membaca buku itu . P = 0.001171875  ln P = -6.749150  log2 P = -9.736966
    budi 0.071726; membeli 0.342739; buku 0.113592; . 0.902301; dia 0.930190; membaca 0.500000; buku 1.000000; itu 1.000000; . 1.000000; </s> 1.000000
P(· | budi membeli): {'buku': 0.1136, 'bola': 0.1136, 'kursi': 0.1136, 'meja': 0.1136, 'pintu': 0.1136, 'kunci': 0.1136, 'sepeda': 0.1136, 'payung': 0.1136, 'ikan': 0.0183, 'nasi': 0.0183, 'roti': 0.0183, 'pisang': 0.0183, 'sate': 0.0183}

# 2. ukuran bahasa dan entropy rate eksak
kalimat berbeda = 120377; Σp = 1.000000000000
H(kalimat) = 7.629720 nat = 11.007359 bit; setara 2058.5 kalimat seragam
E[token terprediksi] = 7.117429; entropy rate = 1.071977 nat = 1.546536 bit/token; PPL lantai = 2.921149
E[karakter] = 31.760855; lantai = 0.346570 bit/karakter; PPL per karakter = 1.2715
entropy_rate() di bahasa_mini.py: {'nats': 1.0719769884072563, 'bits': 1.5465358851222346, 'sentence_nats': 7.6297196452037594, 'tokens_per_sentence': 7.1174285714285705, 'sentences': 120377, 'version': 'v1'}
MC corpus(20000, 1): 1.072125 nat/token (+0.014% dari nilai eksak)
MC corpus(2000, 2): 1.074170 nat/token (+0.205% dari nilai eksak)
MC corpus(20000, 2): 1.077454 nat/token (+0.511% dari nilai eksak)

# 3. jumlah prefiks berbeda per kedalaman t (token sesudah <s>, termasuk </s>)
[25, 191, 884, 5635, 19391, 48179, 79805, 95735, 78544, 40660, 12348]

# 4. F_n ideal (entropy bersyarat token berikutnya diberi n−1 token sebelumnya, data tak hingga)
n = 1: F_n = 3.673534 nat = 5.2998 bit, PPL 39.391, konteks mungkin di bahasa 1
n = 2: F_n = 1.520405 nat = 2.1935 bit, PPL 4.574, konteks mungkin di bahasa 78
n = 3: F_n = 1.257896 nat = 1.8148 bit, PPL 3.518, konteks mungkin di bahasa 562
n = 4: F_n = 1.193386 nat = 1.7217 bit, PPL 3.298, konteks mungkin di bahasa 2535
n = 5: F_n = 1.135238 nat = 1.6378 bit, PPL 3.112, konteks mungkin di bahasa 11524
n = 6: F_n = 1.082153 nat = 1.5612 bit, PPL 2.951, konteks mungkin di bahasa 35169
n = 7: F_n = 1.071977 nat = 1.5465 bit, PPL 2.921, konteks mungkin di bahasa 82185
n = 8: F_n = 1.071977 nat = 1.5465 bit, PPL 2.921, konteks mungkin di bahasa 151093

# 5. KL(kebenaran || KN orde n), bit; latih corpus(20000, 1), d = 0,75, V = 87
<s>                                    KL1..5 = [2.356, 0.0021, 0.0018, 0.0015, 0.0014]  benar: budi 0.0717  KN-4: 0.0725
<s> kucing yang makan nasi itu         KL1..5 = [7.8136, 3.5815, 2.4746, 2.2919, 2.0605]  benar: mengeong 1.0000  KN-4: 0.2042
<s> budi membeli buku . dia            KL1..5 = [4.9963, 1.1268, 1.1261, 0.0016, 0.0012]  benar: membaca 0.5000  KN-4: 0.5047
<s> budi membeli buku . dia melihat    KL1..5 = [6.2615, 3.9591, 3.7076, 3.7069, 0.0052]  benar: buku 1.0000  KN-4: 0.0766
<s> tiga tambah empat sama dengan      KL1..5 = [8.2986, 3.021, 3.02, 3.5962, 3.5933]  benar: tujuh 1.0000  KN-4: 0.0827
<s> hewan budi adalah                  KL1..5 = [6.146, 1.5584, 0.0046, 0.0035, 0.0026]  benar: anjing 1.0000  KN-4: 0.9976
<s> sari tinggal di                    KL1..5 = [7.0068, 2.0587, 1.0258, 0.0045, 0.0034]  benar: sawah 1.0000  KN-4: 0.9969
<s> budi pergi                         KL1..5 = [7.0517, 0.0013, 0.0005, 0.0004, 0.0003]  benar: ke 1.0000  KN-4: 0.9997

waktu 16.8 s
```

## statistik_uu.py

```text
teks: 110164 byte, 109916 code point; 14327 token kata; 103748 karakter (V = 27)

# Zipf — UU 28/2014, kata huruf kecil
N = 14327, V = 1547; kemiringan semua -1.2131, 1–1.000 -1.169, 10–1.000 -1.2267
cakupan 10/100/1.000 teratas = 0.2412 / 0.6192 / 0.9618
hapax = 633 (0.4092 tipe, 0.0442 token); frekuensi peringkat 1/2/3/10/100 = [505, 487, 479, 227, 29]
teratas: [('hak', 505), ('yang', 487), ('atau', 479), ('dan', 443), ('pasal', 348), ('dalam', 252), ('ayat', 249), ('dengan', 237), ('ciptaan', 229), ('dimaksud', 227), ('cipta', 211), ('cukup', 191)]
sintetis 120, 60, 40, 30: kemiringan -1.0000; cakupan 1 = 0.4800, cakupan 2 = 0.7200
sintetis 8, 4, 2, 1: kemiringan -1.4590; cakupan 1 = 0.5333, cakupan 2 = 0.8000

# konteks mungkin V^(n−1) vs konteks unik yang muncul — UU kata (V = 1547)
n = 1: konteks mungkin                      1 | konteks unik      1 | n-gram unik   1547
n = 2: konteks mungkin                  1,547 | konteks unik   1547 | n-gram unik   6404
n = 3: konteks mungkin              2,393,209 | konteks unik   6404 | n-gram unik   9218
n = 4: konteks mungkin          3,702,294,323 | konteks unik   9218 | n-gram unik  10738
n = 5: konteks mungkin      5,727,449,317,681 | konteks unik  10738 | n-gram unik  11702

# konteks mungkin V^(n−1) vs konteks unik yang muncul — UU karakter (V = 27)
n = 1: konteks mungkin                      1 | konteks unik      1 | n-gram unik     27
n = 2: konteks mungkin                     27 | konteks unik     27 | n-gram unik    373
n = 3: konteks mungkin                    729 | konteks unik    373 | n-gram unik   2311
n = 4: konteks mungkin                 19,683 | konteks unik   2311 | n-gram unik   6681
n = 5: konteks mungkin                531,441 | konteks unik   6681 | n-gram unik  12440
n = 6: konteks mungkin             14,348,907 | konteks unik  12440 | n-gram unik  18893

# F_n empiris karakter (MLE in-sample: dihitung pada data latih sendiri, jadi terlalu optimistis)
orde 1: 4.004 bit/karakter
orde 2: 3.075 bit/karakter
orde 3: 2.273 bit/karakter
orde 4: 1.480 bit/karakter
orde 5: 0.968 bit/karakter
orde 6: 0.715 bit/karakter
```

## buat_aset_uu28.py

```bash
../../.work/venv/Scripts/python.exe -I code/buat_aset_uu28.py
```

```text
{"byte_utf8": 110164, "code_point": 109916, "token_kata": 14327, "tipe_kata": 1547, "hapax": 633, "cakupan_100": 0.6192, "top5": [["hak", 505], ["yang", 487], ["atau", 479], ["dan", 443], ["pasal", 348]], "pasal42_ada": true, "cukup_jelas": 189}
sha256 PDF: {'batang_tubuh': '26b7f77332ec343e12585349143c7d3ba42aba5d2675498524504c93d81f7c9a', 'penjelasan': '9c28a18ffc8b199b4605b987ff59ec6d2767227b5580ce6eff7255d8b63a9e53'}
awal: LEMBARAN NEGARA REPUBLIK INDONESIA No.266, 2014 HUKUM. Hak Cipta. Perlindungan. Jaminan Kepastian. Pencabutan. (Penjelasan Dalam Tambahan Lembaran Negara Republ
akhir: elas. Pasal 122 Cukup jelas. Pasal 123 Cukup jelas. Pasal 124 Cukup jelas. Pasal 125 Cukup jelas. Pasal 126 Cukup jelas.
tulis assets\models\teks-uu28-2014.js: 112336 byte
cocok dengan R03 (110.164 byte, 14.327 token, 1.547 tipe, Pasal 42): True
```

## Cuplikan halaman

### cuplikan_entropi.py
```text
1.75 1.91825063385856 0.1682506338585601 0.14322035055296034
2.5359400011538495 1.2679700005769248
```

### cuplikan_torch.py
```text
tensor([0.4170, 0.2200, 0.2038])
tensor(0.2803)
tensor(0.3104)
tensor(0.4103)
tensor(0.7229)
tensor([-0.3410,  0.2424,  0.0986])
tensor(1002.4076)
tensor([-inf, 0.])
tensor([-120.,    0.])
```

### cuplikan_sampling.py
```text
[0.4988, 0.4988, 0.0012, 0.0012]
membaca
['membaca', 'membaca', 'melihat', 'melihat', 'melihat', 'melihat', 'membaca', 'melihat', 'melihat', 'melihat']
1.025 bit
```

### cuplikan_loss_awal.py
```text
4.4654 4.4659
True
86.96
```

### cuplikan_counter.py
```text
20 10 [('<s>', 3), ('makan', 3), ('.', 3)]
1.0 0.6666666666666666 0.3333333333333333
0 False
```
