# Kode pendamping M38 · Kuantisasi, Distilasi & Model Kecil

Semua skrip dijalankan dari folder ini dengan Python venv kursus (`.work/venv/Scripts/python.exe`, Python 3.12,
numpy 2.5.5, torch 2.16.0+cpu, transformers 5.27.1, gguf 0.19.0) di mesin pembuat kursus (Windows 11, CPU, tanpa GPU),
26 Des 2026. Bobot stories260K (karpathy/tinyllamas, lisensi MIT) diambil dari cache Hugging Face (`.work/cache/hf`);
bila belum ada, skrip mengunduhnya (±1,06 MB + 6,2 KB). Waktu yang disebut adalah satu mesin dengan beban paralel.

**Tidak ada skrip yang melatih model.** Satu-satunya training adalah murid mainan 18 parameter (`distilasi_mainan.py`, < 1 detik),
yang sama dengan lab di halaman. Berkas di `out/` dibuat ulang oleh skrip dan tidak ikut didistribusikan.

| Berkas | Tingkat verifikasi | Isi |
|---|---|---|
| `kuantisasi_dari_nol.py` | [dijalankan] | tabel vektor 6 angka (asim/sim 8, 4, 3 bit), per tensor vs per kanal, ternary absmean, memori Llama 3.1 8B, loss distilasi |
| `qat_ste.py` | [dijalankan] | fake quantization dan straight-through estimator |
| `distilasi_loss.py` | [dijalankan] | T²·KL(guru ‖ murid) dan gradiennya dengan autograd |
| `gguf_baca.py` | [dijalankan] | menulis GGUF F32 dan Q8_0 stories260K dengan paket `gguf`, lalu membacanya |
| `ukur_260k.py` | [dijalankan] | `project/llm_mini/quantize.py` pada stories260K: KL, perplexity, top-1, pemindaian kepekaan |
| `paritas_kuantisasi.py` + `paritas_js.cjs` | [dijalankan] | paritas kode q Python ↔ JavaScript (labs.js) pada bobot yang sama |
| `distilasi_mainan.py` | [smoke] | training mainan di balik lab distilasi; `--n` untuk Latihan 38.3 |
| `test_quantize.py` | [smoke] | 20 uji pytest untuk `project/llm_mini/quantize.py` (dibungkus `project/tests/test_quantize.py` agar ikut `pytest project/tests`) |

## kuantisasi_dari_nol.py · [dijalankan] · < 1 detik

```text
$ python kuantisasi_dari_nol.py
== 1. Kuantisasi seragam ==
asym 8 bit s=0.014510 z=90 q=[0, 59, 95, 116, 153, 255] galat=0.005882 s/2=0.007255
    x_hat = [-1.305882, -0.449804, 0.072549, 0.377255, 0.914118, 2.394118]
asym 4 bit s=0.246667 z=5 q=[0, 3, 5, 7, 9, 15] galat=0.113333 s/2=0.123333
    x_hat = [-1.233333, -0.493333, 0.0, 0.493333, 0.986667, 2.466667]
asym 3 bit s=0.528571 z=2 q=[0, 1, 2, 3, 4, 7] galat=0.242857 s/2=0.264286
    x_hat = [-1.057143, -0.528571, 0.0, 0.528571, 1.057143, 2.642857]
sym 8 bit s=0.018898 z=0 q=[-69, -24, 4, 20, 48, 127] galat=0.005591 s/2=0.009449
    x_hat = [-1.303937, -0.453543, 0.075591, 0.377953, 0.907087, 2.4]
sym 4 bit s=0.342857 z=0 q=[-4, -1, 0, 1, 3, 7] galat=0.118571 s/2=0.171429
    x_hat = [-1.371429, -0.342857, 0.0, 0.342857, 1.028571, 2.4]
sym 3 bit s=0.800000 z=0 q=[-2, -1, 0, 0, 1, 3] galat=0.380000 s/2=0.400000
    x_hat = [-1.6, -0.8, 0.0, 0.0, 0.8, 2.4]
[ 2. -2.  4.]

== 2. Per tensor vs per kanal (4 bit simetris) ==
per tensor: s=[0.2857143] q=[[0, 0, 0, 0], [4, -1, 3, -7]]
    galat relatif per baris = [1.0, 0.056]
per kanal: s=[0.0071429, 0.2857143] q=[[3, -7, 4, 1], [4, -1, 3, -7]]
    galat relatif per baris = [0.056, 0.056]

== 3. Ternary absmean (BitNet b1.58) ==
gamma=0.215000 q=[1, 0, -1, 0, 1, -1] w_hat=[0.215, 0.0, -0.215, 0.0, 0.215, -0.215]
log2(3) = 1.584963 bit; 5 trit per byte (3^5 = 243) -> 1.6 bit per bobot

== 4. Memori bobot Llama 3.1 8B (8.030.261.248 parameter) ==
FP32                       bpw=32      byte=32,121,044,992  32.12 GB  29.92 GiB
BF16                       bpw=16      byte=16,060,522,496  16.06 GB  14.96 GiB
Q8_0                       bpw=8.5     byte=8,532,152,576  8.53 GB  7.95 GiB
Q4_K_M (rata-rata berkas)  bpw=4.8944  byte=4,912,913,832  4.91 GB  4.58 GiB
TQ1_0                      bpw=1.6875  byte=1,693,883,232  1.69 GB  1.58 GiB
rasio BF16 / Q4_K_M = 3.27x

== 5. Loss distilasi T^2 * KL(guru || murid) ==
T=1: p_guru=[0.7936, 0.1771, 0.024, 0.0053] p_murid=[0.7573, 0.1025, 0.1025, 0.0377]
    KL=0.08871  T^2*KL=0.08871  grad=[-0.0363, -0.0746, 0.0785, 0.0324]
T=2: p_guru=[0.5786, 0.2733, 0.1006, 0.0475] p_murid=[0.5105, 0.1878, 0.1878, 0.1139]
    KL=0.07070  T^2*KL=0.28282  grad=[-0.1363, -0.171, 0.1745, 0.1328]
T=4: p_guru=[0.4183, 0.2875, 0.1744, 0.1198] p_murid=[0.3724, 0.2259, 0.2259, 0.1759]
    KL=0.02690  T^2*KL=0.43036  grad=[-0.1837, -0.2465, 0.206, 0.2242]
CE label keras (kelas 0, T=1) = 0.27798
```

Latihan 38.1:

```text
$ python kuantisasi_dari_nol.py --x 0.12,-0.80,0.33,1.45,-0.07,0.60 --bits 4
== 1. Kuantisasi seragam ==
asym 4 bit s=0.150000 z=5 q=[6, 0, 7, 15, 5, 9] galat=0.070000 s/2=0.075000
    x_hat = [0.15, -0.75, 0.3, 1.5, 0.0, 0.6]
sym 4 bit s=0.207143 z=0 q=[1, -4, 2, 7, 0, 3] galat=0.087143 s/2=0.103571
    x_hat = [0.207143, -0.828571, 0.414286, 1.45, 0.0, 0.621429]
[ 2. -2.  4.]
```

## qat_ste.py · [dijalankan] · < 1 detik

```text
$ python qat_ste.py
w_hat = [[0.335714, 0.0, -0.47, 0.067143], [1.142857, -0.285714, 0.857143, -2.0]]
grad dengan STE = [[1.0, 2.0, 3.0, 4.0], [1.0, 2.0, 3.0, 4.0]]
grad tanpa STE  = [[0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]]
torch.round([2.5, -2.5, 3.5]) = [2.0, -2.0, 4.0]
```

## distilasi_loss.py · [dijalankan] · < 1 detik

```text
$ python distilasi_loss.py
T=1  T^2*KL=0.08871  grad=[-0.0363, -0.0746, 0.0785, 0.0324]
T=2  T^2*KL=0.28282  grad=[-0.1363, -0.171, 0.1745, 0.1328]
T=4  T^2*KL=0.43036  grad=[-0.1837, -0.2465, 0.206, 0.2242]
CE label keras = 0.27798
```

## gguf_baca.py · [dijalankan] · < 5 detik

Menulis `out/stories260K-F32.gguf` (1.053.984 byte) dan `out/stories260K-Q8_0.gguf` (454.112 byte) bila belum ada.
Berkas ini contoh struktur GGUF, **bukan model siap pakai**: belum diuji dengan runtime llama.cpp.

```text
$ python gguf_baca.py
tensor yang tetap F32 di berkas Q8_0 (baris bukan kelipatan 32): ['blk.0.ffn_down.weight', 'blk.1.ffn_down.weight', 'blk.2.ffn_down.weight', 'blk.3.ffn_down.weight', 'blk.4.ffn_down.weight']
stories260K-F32.gguf: 1053984 byte, magic GGUF, versi 3, tensor 47, metadata 18, alignment 32, data mulai 13856
  arsitektur: llama | block_count: 5 | token: 512
  token_embd.weight          F32   [64, 512]  131072 byte  offset 13856
  blk.0.attn_norm.weight     F32   [64]          256 byte  offset 144928
  blk.0.attn_q.weight        F32   [64, 64]    16384 byte  offset 145184
  blk.0.attn_k.weight        F32   [64, 32]     8192 byte  offset 161568
  bobot per tipe: {'F32': 260032}; data tensor 1040128 byte = 32.000 bit per bobot
stories260K-Q8_0.gguf: 454112 byte, magic GGUF, versi 3, tensor 47, metadata 19, alignment 32, data mulai 13920
  arsitektur: llama | block_count: 5 | token: 512
  token_embd.weight          Q8_0  [64, 512]   34816 byte  offset 13920
  blk.0.attn_norm.weight     F32   [64]          256 byte  offset 48736
  blk.0.attn_q.weight        Q8_0  [64, 64]     4352 byte  offset 48992
  blk.0.attn_k.weight        Q8_0  [64, 32]     2176 byte  offset 53344
  bobot per tipe: {'Q8_0': 204288, 'F32': 55744}; data tensor 440032 byte = 13.538 bit per bobot
cek Q8_0 blk.0.attn_q: galat maks 0.00617; galat / (d/2) maks 1.07
```

## ukur_260k.py · [dijalankan] · ±5–40 detik

Teks evaluasi = 3 cerita pertama korpus260k (594 token yang diprediksi), sama dengan lab. Angka sama dengan acuan numpy R38
sampai digit yang dicetak (forward torch vs numpy); ternary 187,2178 vs 187,2179.

```text
$ python ukur_260k.py
fp32: ppl 3.6940
sym 8 bit  channel  kl 0.00058  ppl   3.6857  top1 0.981
sym 8 bit  tensor   kl 0.00306  ppl   3.6954  top1 0.965
sym 4 bit  channel  kl 0.22201  ppl   4.5015  top1 0.764
asym 4 bit channel  kl 0.15283  ppl   4.3884  top1 0.803
sym 4 bit  tensor   kl 2.29604  ppl  36.7109  top1 0.279
sym 3 bit  channel  kl 2.28500  ppl  36.3592  top1 0.258
ternary    channel  kl 3.94157  ppl 187.2178  top1 0.067
paling peka : [('emb', 1.6966), ('w20', 0.3087), ('w24', 0.2487)]
paling tahan: [('wo4', 0.0253), ('wo2', 0.0242), ('wv0', 0.023)]
```

## paritas_kuantisasi.py + paritas_js.cjs · [dijalankan] · < 10 detik

```text
$ python paritas_kuantisasi.py
setengah (sym 4 bit per tensor, s = 1): q = [2, -2, 4, -4, 7] (Math.round memberi [3, -2, 4, -3, 7])
wq0  sym8_tensor      fnv=1373674247  jumlah q=  -1885  jumlah x^=-23.654251901
wq0  sym8_channel     fnv=2186887632  jumlah q=  -3636  jumlah x^=-23.738736356
wq0  sym4_tensor      fnv= 829945485  jumlah q=   -107  jumlah x^=-24.360563023
wq0  sym4_channel     fnv=1280975620  jumlah q=   -215  jumlah x^=-24.314040466
wq0  sym3_channel     fnv= 486013998  jumlah q=    -89  jumlah x^=-25.515708879
wq0  asym4_channel    fnv=1921551243  jumlah q=  30112  jumlah x^=-24.463196963
wq0  asym4_tensor     fnv= 770321308  jumlah q=  32649  jumlah x^=-22.402057513
wq0  ternary2_channel fnv= 345173916  jumlah q=    -73  jumlah x^=-17.910479473
w20  sym8_tensor      fnv=2646127106  jumlah q=    369  jumlah x^=2.059500945
w20  sym8_channel     fnv=2766117379  jumlah q=    565  jumlah x^=2.321475631
w20  sym4_tensor      fnv=3858933154  jumlah q=     23  jumlah x^=2.328998165
w20  sym4_channel     fnv=2309970736  jumlah q=     53  jumlah x^=3.501467592
w20  sym3_channel     fnv=3000458849  jumlah q=     21  jumlah x^=3.849085420
w20  asym4_channel    fnv=3666076456  jumlah q=  81779  jumlah x^=3.118144716
w20  asym4_tensor     fnv=3092344575  jumlah q=  88146  jumlah x^=7.413230467
w20  ternary2_channel fnv=3115048129  jumlah q=    -19  jumlah x^=-2.108928976
ditulis: out\paritas_vektor.json

$ node paritas_js.cjs
ok   vektor6  sym8_tensor      kode beda 0/6  |Δx^| maks 0.0e+0  fnv 1559836633
ok   vektor6  sym8_channel     kode beda 0/6  |Δx^| maks 0.0e+0  fnv 1559836633
ok   vektor6  sym4_tensor      kode beda 0/6  |Δx^| maks 0.0e+0  fnv 4124272315
ok   vektor6  sym4_channel     kode beda 0/6  |Δx^| maks 0.0e+0  fnv 4124272315
ok   vektor6  sym3_channel     kode beda 0/6  |Δx^| maks 0.0e+0  fnv 2422086254
ok   vektor6  asym4_channel    kode beda 0/6  |Δx^| maks 0.0e+0  fnv 2718385618
ok   vektor6  asym4_tensor     kode beda 0/6  |Δx^| maks 0.0e+0  fnv 2718385618
ok   vektor6  ternary2_channel kode beda 0/6  |Δx^| maks 1.1e-16  fnv 3474975729
ok   setengah sym8_tensor      kode beda 0/5  |Δx^| maks 0.0e+0  fnv 1739889108
ok   setengah sym8_channel     kode beda 0/5  |Δx^| maks 0.0e+0  fnv 1739889108
ok   setengah sym4_tensor      kode beda 0/5  |Δx^| maks 0.0e+0  fnv 400463334
ok   setengah sym4_channel     kode beda 0/5  |Δx^| maks 0.0e+0  fnv 400463334
ok   setengah sym3_channel     kode beda 0/5  |Δx^| maks 0.0e+0  fnv 411214220
ok   setengah asym4_channel    kode beda 0/5  |Δx^| maks 0.0e+0  fnv 693864888
ok   setengah asym4_tensor     kode beda 0/5  |Δx^| maks 0.0e+0  fnv 693864888
ok   setengah ternary2_channel kode beda 0/5  |Δx^| maks 0.0e+0  fnv 1252431452
ok   wq0      sym8_tensor      kode beda 0/4096  |Δx^| maks 0.0e+0  fnv 1373674247
ok   wq0      sym8_channel     kode beda 0/4096  |Δx^| maks 0.0e+0  fnv 2186887632
ok   wq0      sym4_tensor      kode beda 0/4096  |Δx^| maks 0.0e+0  fnv 829945485
ok   wq0      sym4_channel     kode beda 0/4096  |Δx^| maks 0.0e+0  fnv 1280975620
ok   wq0      sym3_channel     kode beda 0/4096  |Δx^| maks 0.0e+0  fnv 486013998
ok   wq0      asym4_channel    kode beda 0/4096  |Δx^| maks 0.0e+0  fnv 1921551243
ok   wq0      asym4_tensor     kode beda 0/4096  |Δx^| maks 0.0e+0  fnv 770321308
ok   wq0      ternary2_channel kode beda 0/4096  |Δx^| maks 0.0e+0  fnv 345173916
ok   w20      sym8_tensor      kode beda 0/11008  |Δx^| maks 0.0e+0  fnv 2646127106
ok   w20      sym8_channel     kode beda 0/11008  |Δx^| maks 0.0e+0  fnv 2766117379
ok   w20      sym4_tensor      kode beda 0/11008  |Δx^| maks 0.0e+0  fnv 3858933154
ok   w20      sym4_channel     kode beda 0/11008  |Δx^| maks 0.0e+0  fnv 2309970736
ok   w20      sym3_channel     kode beda 0/11008  |Δx^| maks 0.0e+0  fnv 3000458849
ok   w20      asym4_channel    kode beda 0/11008  |Δx^| maks 0.0e+0  fnv 3666076456
ok   w20      asym4_tensor     kode beda 0/11008  |Δx^| maks 0.0e+0  fnv 3092344575
ok   w20      ternary2_channel kode beda 0/11008  |Δx^| maks 0.0e+0  fnv 3115048129

32/32 konfigurasi identik; |Δx^| maks keseluruhan 1.1e-16
```

FNV-1a kode q untuk `wq0` dan `w20` juga disalin ke `VAI.m38.selftest()` di `labs.js`, sehingga paritas diuji ulang di browser.

## distilasi_mainan.py · [smoke] · < 1 detik

```text
$ python distilasi_mainan.py
24 titik latih; titik pertama [1.795, 0.076] kelas 0; batas Bayes 0.64197
soft label titik pertama: T=1 [0.904443, 0.057856, 0.000153, 6e-06, 9.9e-05, 0.037442]
                          T=4 [0.450075, 0.226348, 0.051347, 0.023161, 0.046054, 0.203016]
label keras          [10] acc 0.4999 kl 0.4851  [50] acc 0.5402 kl 0.2164  [100] acc 0.5469 kl 0.1832  [200] acc 0.5437 kl 0.2095  [400] acc 0.5371 kl 0.2953   |W|=9.92
soft T=1             [10] acc 0.5057 kl 0.4615  [50] acc 0.6260 kl 0.1304  [100] acc 0.6370 kl 0.0537  [200] acc 0.6406 kl 0.0157  [400] acc 0.6418 kl 0.0025   |W|=7.50
soft T=4             [10] acc 0.6142 kl 0.1847  [50] acc 0.6412 kl 0.0053  [100] acc 0.6420 kl 0.0002  [200] acc 0.6420 kl 0.0000  [400] acc 0.6420 kl 0.0000   |W|=8.10
campuran T=4 a=0.5   [10] acc 0.6278 kl 0.2913  [50] acc 0.6335 kl 0.0362  [100] acc 0.6325 kl 0.0208  [200] acc 0.6321 kl 0.0212  [400] acc 0.6320 kl 0.0218   |W|=8.09

$ python distilasi_mainan.py --n 40
240 titik latih; titik pertama [1.795, 0.076] kelas 0; batas Bayes 0.64197
soft label titik pertama: T=1 [0.904443, 0.057856, 0.000153, 6e-06, 9.9e-05, 0.037442]
                          T=4 [0.450075, 0.226348, 0.051347, 0.023161, 0.046054, 0.203016]
label keras          [10] acc 0.6151 kl 0.4516  [50] acc 0.6283 kl 0.1266  [100] acc 0.6285 kl 0.0627  [200] acc 0.6274 kl 0.0394  [400] acc 0.6254 kl 0.0421   |W|=8.01
soft T=1             [10] acc 0.6287 kl 0.4493  [50] acc 0.6410 kl 0.1154  [100] acc 0.6417 kl 0.0447  [200] acc 0.6419 kl 0.0116  [400] acc 0.6420 kl 0.0014   |W|=7.56
soft T=4             [10] acc 0.6401 kl 0.1688  [50] acc 0.6419 kl 0.0028  [100] acc 0.6420 kl 0.0000  [200] acc 0.6420 kl 0.0000  [400] acc 0.6420 kl 0.0000   |W|=8.10
campuran T=4 a=0.5   [10] acc 0.6368 kl 0.2771  [50] acc 0.6407 kl 0.0199  [100] acc 0.6410 kl 0.0040  [200] acc 0.6410 kl 0.0028  [400] acc 0.6410 kl 0.0028   |W|=8.11
```

## test_quantize.py · [smoke] · ±5 detik

Dijalankan dari root kursus:

```text
$ .work/venv/Scripts/python.exe -m pytest -q modules/m38-kuantisasi-distilasi/code/test_quantize.py
....................                                                     [100%]
20 passed in 3.60s
```

## Kunci Latihan 38.2 (campuran presisi)

Dua kali `quantize_model` dengan `skip` (emb dan semua wk 8 bit per kanal, sisanya 4 bit per kanal), bpw = kode + 16 bit skala per baris:

```text
campuran emb+wk 8b, sisanya 4b per kanal: bpw 4.880  kl 0.13647  ppl 4.2109  top1 0.820
seragam 4 bit per kanal:                  bpw 4.217  kl 0.22201  ppl 4.5015  top1 0.764
seragam 5 bit per kanal:                  bpw 5.217  kl 0.04121  ppl 3.8595  top1 0.882
campuran emb 8b saja:                     bpw 4.722  kl 0.17681  ppl 4.3441  top1 0.800
```
