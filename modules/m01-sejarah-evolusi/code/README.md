# Kode pendamping M01 · Sejarah & Evolusi AI Generatif Teks

Semua skrip di folder ini berlabel **[dijalankan]**: dijalankan penuh di CPU pada 24 Desember 2026 dengan
`.work/venv/Scripts/python.exe` (Python 3.12.10, numpy 2.5.5). Tidak ada training; model 260K hanya dipakai untuk inferensi.
Keluaran di bawah adalah keluaran nyata, sama dengan yang ditempel di halaman modul.

Di Windows, jalankan dengan `PYTHONIOENCODING=utf-8` agar karakter non-ASCII (misalnya U+200A di vocabulary `tok512`) tercetak.

| Berkas | Isi | Tingkat | Waktu |
|---|---|---|---|
| `eliza_mini.py` | ELIZA berbahasa Indonesia (33 aturan, mekanisme skrip DOCTOR Weizenbaum 1966); `--uji` = 15 vektor uji | dijalankan | < 1 dtk |
| `bangun_linimasa.py` | validator sidecar tonggak + silsilah; `--js` mengemas data lab ke `data.js` | dijalankan | < 1 dtk |
| `ngram_korpus.py` | n-gram kata dari aset `korpus260k`: hitungan, peluang bersyarat, greedy (logika sama dengan Lab 1.2) | dijalankan | < 1 dtk |
| `model_260k.py` | inferensi stories260K dengan numpy (rincian parameter, token, top-5, greedy 96 langkah) | dijalankan | 0,1–0,2 dtk |
| `korpus_260k.py` | pembangkit aset `korpus260k` (300 cerita, seed 1948) | dijalankan | ±110–155 dtk |

Waktu CPU diukur pada satu mesin dengan beban paralel (agent lain berjalan bersamaan), jadi baca sebagai rentang.

## 1. `eliza_mini.py`

```text
$ python eliza_mini.py --uji
--- dialog_weizenbaum_id
ok  Semua laki-laki sama saja.                   => Kemiripan apa yang kamu lihat? [sama/0]
ok  Mereka selalu mengganggu kami soal sesuatu.  => Bisakah kamu memberi contoh yang spesifik? [selalu/0]
ok  Pacarku yang menyuruhku datang ke sini.      => Pacarmu yang menyuruhmu datang ke sini? [milik/0]
ok  Dia bilang aku sering murung.                => Aku turut prihatin mendengar kamu merasa begitu. [sedih/0]
ok  Itu benar. Aku tidak bahagia.                => Menurutmu, apakah datang ke sini akan membantumu agar tidak lagi merasa begitu? [senang/0]
ok  Aku butuh bantuan, itu pasti.                => Mari kita bahas lebih jauh mengapa pacarmu yang menyuruhmu datang ke sini. [memori]
ok  Cuaca hari ini cerah.                        => Silakan lanjutkan. [default]
--- refleksi_dan_peringkat
ok  Saya merasa kamu tidak mendengarkan saya.    => Apakah kamu sering merasa saya tidak mendengarkan kamu? [merasa/0]
ok  Aku ingin membeli sepeda baru.               => Apa artinya bagimu jika kamu bisa membeli sepeda baru? [ingin/0]
ok  Komputer itu mirip otak manusia.             => Apakah komputer membuatmu khawatir? [komputer/0]
ok  Saya punya kucing hitam.                     => Mengapa kamu bilang kamu punya kucing hitam? [punya/0]
ok  Hari ini hujan.                              => Tadi kamu bilang kamu punya kucing hitam. Ceritakan lagi. [memori]
ok  Halo!                                        => Halo. Ceritakan apa yang sedang kamu pikirkan. [halo/0]
ok  Aku tidak bisa tidur.                        => Bagaimana kamu tahu kamu tidak bisa tidur? [bisa/0]
ok  Kalau besok libur, aku senang.               => Apa yang membuatmu merasa begitu? [senang/1]
33 aturan | 15/15 cocok
```

Mode interaktif (`python eliza_mini.py`, ketik `keluar` untuk berhenti):

```text
ELIZA mini (ketik "keluar" untuk berhenti)
> Saya merasa lelah
Apakah kamu sering merasa lelah?   [merasa/0]
```

Aturan di `RULES` identik dengan sidecar riset `eliza_aturan.aturan` (urutan sama; urutan dipakai sebagai pemecah seri).
Port JavaScript di `labs.js` (`makeEliza`) lolos 15/15 vektor yang sama lewat `VAI.m01.selftest()`.

## 2. `bangun_linimasa.py`

```text
$ python bangun_linimasa.py ../../../research/data/R01-sejarah-evolusi.json
{"tonggak": 109, "silsilah": 60, "per_garis": {"statistik": 7, "simbolik": 6, "representasi": 7, "arsitektur": 18, "efisiensi": 13, "pretraining": 20, "posttraining": 20, "agent": 10, "multimodal": 8}, "rentang": [1913, 2026], "tanpa_bulan": 12}
PERINGATAN dartmouth1955: URL http (bukan https)
PERINGATAN lighthill1973: URL http (bukan https)
PERINGATAN bitter2019: URL http (bukan https)
LOLOS
```

Dengan `--js ../data.js`, sesudah validasi lolos, blok di antara penanda `/* <DATA-SIDECAR> */ … /* </DATA-SIDECAR> */`
di `data.js` ditulis ulang dari sidecar (tonggak, silsilah, pipeline tujuh era, kurva skala, aturan ELIZA, vektor uji generator):

```text
$ python bangun_linimasa.py ../../../research/data/R01-sejarah-evolusi.json --js ../data.js
… (ringkasan dan peringatan yang sama) …
LOLOS
data.js ditulis ulang: 125.2 kB
```

## 3. `ngram_korpus.py`

```text
$ python ngram_korpus.py ../../../assets/models/korpus260k.js
cerita 300 | kata 31,558 | unigram unik 2,164 | bigram unik 10,642 | trigram unik 19,625
trigram mungkin 10,133,786,944 | terlihat 0.0002%
P(· | once upon) [3-gram, 221 kemunculan]: a 217/221=0.9819, are 1/221=0.0045, e 1/221=0.0045
P(· | upon a) [3-gram, 221 kemunculan]: time 221/221=1.0000
P(· | named lily) [3-gram, 92 kemunculan]: . 71/92=0.7717, went 9/92=0.0978, who 5/92=0.0543
P(· | lily was) [3-gram, 43 kemunculan]: so 11/43=0.2558, happy 6/43=0.1395, sad 4/43=0.0930
greedy "Once upon a time" -> once upon a time , there was a little girl named lily . she loved to play with his friends . one day , a little girl named lily . she loved to play
greedy "Tom had a red ball" -> tom had a red ball . the bird was curious and did not know what to do . she loved to play with his friends . one day , a little girl named lily .
```

Semua angka sama dengan vektor uji riset R01 §7.5 dan dengan kolom n-gram Lab 1.2.

## 4. `model_260k.py`

```text
$ python model_260k.py ../../../assets/models/stories260k.js
dim 64 | hidden 172 | lapis 5 | head 8 | KV head 4 | vocab 512
embedding 32,768 + 5 x 45,440 per lapis + norm akhir 64 = 260,032 (pemuat: 260,032)
token "Once upon a time": [1, 403, 407, 261, 378]
top-5 berikutnya: ',' 0.9688, ' there' 0.0287, ' in' 0.0003, ' on' 0.0003, 'ut' 0.0002
greedy: Once upon a time, there was a little girl named Lily. She loved to play outside in the park. One day, she saw a big, red ball. She wanted to play with it, but it was too high.
Lily's mom said, "Lily, let's go to the park." Lily was sad and didn't
waktu 0.08 detik (satu mesin, beban paralel)
```

Run berikutnya mencatat 0,15 detik; selebihnya identik. "96 langkah" mengikuti `run.c`: posisi prompt ikut dihitung,
jadi prompt 5 token (termasuk BOS) menghasilkan 96 − 5 + 1 = 92 token baru. `LM.generate` di browser memberi teks yang sama
dengan `steps = 92` (diuji di selftest).

## 5. `korpus_260k.py` — pembangkit aset `korpus260k`

```text
$ python korpus_260k.py --dari-aset ../../../assets/models/stories260k.js --aset ../../../assets/models/korpus260k.js
model sha256 b0a507e7ad0f6266… | parameter terlatih 260,032
cerita 300 | token model 59,723 | karakter 129,361 | 132.4 detik
sha256 korpus e4e0e9649003cf41bac16a039585cd077963dbf799e33d74b4d4d05389579b71
sama dengan acuan R01: True
kata 31,558 | unigram unik 2,164 | bigram unik 10,642 | trigram unik 19,625
P(· | "once upon") = [('a', 217, 0.9819), ('are', 1, 0.0045)] dari 221
P(· | "named lily") = [('.', 71, 0.7717), ('went', 9, 0.0978)] dari 92
cerita pertama: One day, there was a boy named Timmy who loved to cow in the room. He saw a tall house in a stair with poor animals named Joe. But he wanted to find the house t …
aset ditulis: ../../../assets/models/korpus260k.js (128.9 kB)
```

Run pertama di scratch memakan 109,4 detik dengan hash yang sama. Run ulang reviewer (24 Des 2026, empat agent paralel) memakan 153,4 detik; hash dan isi aset identik byte demi byte. Alternatif sumber bobot: `--model <folder>` berisi
`stories260K.bin` dan `tok512.bin` dari repositori Hugging Face `karpathy/tinyllamas` (lisensi MIT).
Rincian lisensi dan resep: `assets/models/korpus260k.NOTICE.md`.
