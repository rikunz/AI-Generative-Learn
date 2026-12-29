# VIDEO-DETAIL-GUIDE — membuat video yang lebih detail

Berlaku untuk daftar di `_swarm/VIDEO-DETAIL-PLAN.md`: 2,5–3 menit, satu narator, satu konsep dihitung sampai tuntas. **Patokan mutunya `videos/src/v-xor/`**: baca `naskah.json` dan `index.html`-nya dulu. Diadaptasi dari `../AI Voice/_swarm/VIDEO-GUIDE.md`. Dua puluh dua video lama (`videos/src/v-*/naskah.json` dengan kunci `narasi`) memakai alat lain (`videos/kit/`, `_swarm/NARASI-GUIDE.md`); jangan ditiru cara kerjanya.

## 1. Keputusan user

- **Satu narator yang menjelaskan sendiri**: ceria, edukatif, kalimat pendek, artikulasi jelas. Tanpa tokoh, avatar, dialog, atau label nama (28 Des 2026).
- "ditambah di detail … dr awal lbh bagus gtu kyk AI voice": lebih detail, mulai dari modul awal, seperti AI Voice.
- Pekerjaan berat (suara, render) di Google Colab. Suara dibuat lewat sesi AI Voice, karena akun gratis hanya punya satu sesi GPU.
- Satu percontohan disetujui dulu, baru produksi massal.

## 2. Isi yang diharapkan

1. **Pembuka yang membuat penasaran**: tantangan, tebakan yang salah, atau hasil yang janggal, lalu dicari sebabnya.
2. **Dihitung sampai selesai** dengan angka sungguhan di layar, langkah demi langkah. Pakai contoh angka yang sudah ada di modul, supaya video dan halaman saling menguatkan.
3. **Satu hal diubah, lalu akibatnya dilihat.**
4. **Dipakai di mana**, dengan angka dari modul atau `_swarm/FACTS.md`.
5. **Tiga hal yang perlu diingat** dan nama lab di modul itu yang bisa dicoba.

28–34 kalimat, 7–10 adegan, 150–190 detik. Penonton: pemula yang serius. Jangan menambah fakta baru, dan jangan mengarang angka, tahun, atau nama.

## 3. Berkas dan urutan kerja

| Berkas di `videos/src/<id>/` | Isi |
|---|---|
| `naskah.json` | kalimat, efek, sampul, letak di halaman |
| `index.html` | komposisi |
| `dialog.js`, `contoh.js` | dibuat `suara.py`; jangan diedit |

```bash
cd "d:/Thoriq/Courses/AI Generative"; P=.work/venv/Scripts/python.exe
$P -X utf8 tools/video/suara.py takar <id>        # tabel waktu perkiraan
$P -X utf8 tools/video/suara.py pratinjau <id>    # dialog.js + contoh.js; ulangi tiap kali naskah berubah
node tools/video/intip.mjs <id>                   # lembar potret + daftar masalah
```

Perkiraan waktunya meleset kurang dari 1% untuk seluruh video, tetapi tiap kalimat bisa meleset ±0,3 detik. Mengubah kalimat sesudah suaranya dibuat berarti kalimat itu harus disuarakan ulang.

## 4. Naskah

```json
{
  "judul": "…", "modul": "mNN-…", "akar": 0,
  "sampul": [11, 0.7],
  "halaman": [{ "modul": "mNN-…", "setelah": "<h3>…</h3>", "teks": "…" }],
  "ringkas": "…",
  "lafal": { "&": "and" },
  "contoh": { "asli": { "berkas": "suara/asli.wav", "label": "nada asli", "lufs": -27 } },
  "adegan": [ { "kalimat": ["narator: Dengar nada ini baik-baik. [putar asli]", "narator: … [+0.4]"], "jeda": 0.9 } ],
  "efek": [ { "k": 9, "u": 0.72, "jenis": "denting", "nada": 4 } ]
}
```

- `akar` = nada dasar musik (−4..4), beda tiap video. `ringkas` = satu kalimat untuk halaman Sumber Belajar.
- `sampul` = [nomor kalimat, bagian 0..1] atau ["nama contoh", bagian 0..1]: frame paling menarik, yang judulnya masih menjelaskan isinya.
- `halaman[].setelah` = potongan HTML yang muncul **tepat satu kali** di `modules/<modul>/index.html`; videonya disisipkan persis sesudahnya, di hitungan yang sama. `teks` = satu atau dua kalimat keterangan. Halaman modulnya sendiri dipasang orchestrator.
- **Penanda di akhir kalimat**, boleh lebih dari satu dan dijalankan berurutan: `[+0.4]` = diam 0,4 detik supaya penonton sempat membaca (sesudah angka penting); `[putar nama]` = jeda 0,35 detik lalu contoh suara diputar.
- `efek` 5–10 buah: `petik` untuk langkah, `denting` untuk hasil; `nada` = tangga nada pentatonik, 0 = nada dasar; `banyak`, `tiap`, `naik` untuk deretan. Desir pindah adegan otomatis. Jangan menaruh efek di dekat contoh suara.

**Kalimat ditulis untuk diucapkan.**
- Paling panjang ±110 huruf (dua baris). Satu gagasan per kalimat.
- **Semua angka ditulis dengan huruf** ("dua koma lima"). Angkanya sendiri tampil di gambar.
- **Jangan memulai kalimat dengan singkatan atau istilah asing** ("VAD …", "Decoder …"): model suaranya menambah bunyi aneh di depannya. Mulai dengan kata Indonesia.
- Istilah yang rawan salah ucap diberi `lafal`, yaitu ejaan seperti dibaca orang Indonesia. Yang umum sudah ada di `videos/narasi.json`; yang baru ditulis di naskahmu. Huruf besar-kecil berpengaruh. Di layar tetap tertulis istilahnya.
- Bahasa sehari-hari yang rapi. Tanpa "mari kita selami", "luar biasa", atau pujian kosong.
- Pernyataan harus benar **dan cocok dengan yang terlihat dan terdengar saat itu**. Beri tahu apa yang harus diperhatikan sebelum contohnya diputar, bukan sesudahnya.

## 5. Contoh suara

Kebanyakan video kursus ini tidak butuh contoh suara; hapus kunci `contoh` dan penanda `[putar …]`. Bila perlu (misalnya M35), aturannya di `../AI Voice/_swarm/VIDEO-GUIDE.md` §5. Narator semua video sama: `videos/kit/tokoh/narator.flac`, nama acuannya `narator-m03`.

## 6. Komposisi `index.html`

Salin kerangka dari `v-xor`. Pustakanya di `videos/src/papan/`. Yang tetap: `data-duration="ucap"`, satu `<canvas id="cv">`, chip modul di `.kick`, urutan skrip `gsap → katex → pustaka lab dari assets/js/lib bila perlu → dialog.js → contoh.js → papan/takarir.js → papan/kit.js → papan/papan.js`, dan `Kit.done()` di akhir. Data hitungan yang besar ditaruh di `data.js` (`window.DATA = …`), dibuat skrip yang ikut disimpan.

- Gambar = fungsi waktu. Tanpa `Date.now()`, timer, jaringan, `Math.random()`, WebGL, atau `fetch`.
- **Tidak ada detik yang diketik.** Waktu selalu dari `S(i)`, `E(i)`, `p`, `pada`, `saat`, `waktuPutar`, karena suara yang sebenarnya lebih panjang atau pendek dari perkiraan.
- **Hitungan berat sekali saja saat dimuat**, bukan di dalam `lapis`. Waktu muat seluruhnya ≤ 10 detik; satu frame ≤ 40 ms.
- **Tidak ada data karangan.** Yang skematis diberi tulisan "skema".
- Angka yang tampil atau diucapkan dikumpulkan di `window.UJI`, supaya bisa dicocokkan (`intip.mjs <id> --uji`).
- Jangan mengubah berkas bersama. Kalau butuh sesuatu yang belum ada, tulis di komposisimu.

### API `Papan`

Kalimat dinomori dari 0. `u` dan `al` bernilai 0..1.

**Waktu**

| Fungsi | Guna |
|---|---|
| `S(i)`, `E(i)` | detik awal dan akhir ucapan kalimat i |
| `lapis(i, j, f)` | gambar `f(t)` dari awal kalimat i sampai kalimat sesudah j hampir mulai, termasuk selama jeda dan contoh suara; tepinya halus. Satu benda yang berubah terus = **satu** `lapis`, dengan fase di dalamnya |
| `judul(html, i, j)` | judul adegan. Dengan detik: `Kit.title(html, a, b)` |
| `rumus(tex, i, j, {x, y, sz, sorot})` | rumus KaTeX; warna dengan `\textcolor{#ff6a3d}{…}`; `\htmlClass{h-a}{…}` menyala selama `sorot.a = [i, j, warna]` |
| `p(i, a, b)` | 0→1 selama bagian a..b dari kalimat i |
| `pada(i, 'kata', lama, ke)` | 0→1 sejak **kata itu diucapkan**; angka muncul tepat saat disebut |
| `saat(i, 'kata', ke)` | detik kata itu diucapkan |
| `saatini(i, j)` | 1 selama kalimat i..j; untuk menyorot |
| `seg(t, a, b)` | 0→1 halus di antara dua detik |
| `redup(al, f)` | jalankan f dengan kejernihan al |

**Contoh suara** (`ke` = pemutaran ke-berapa, bawaannya 1)

| Fungsi | Guna |
|---|---|
| `putar('nama', ke)` | 0→1 lurus selama contoh diputar |
| `detikPutar('nama', ke)` | detik di dalam contohnya: untuk jarum dan gelombang yang bergerak bersama suaranya |
| `sedang('nama', ke)` | 1 selama terdengar, tepinya halus: untuk menyorot |
| `waktuPutar('nama', ke)` | `{mulai, akhir}` |
| `suara('nama')` | `{x, sr, lama}`: isi WAV-nya |
| `nilai(x, sr, t)` | nilai di antara sampel (interpolasi sinc) |
| `gelombang(x, sr, {x, y, w, h, dari, sampai, jarum, titik, tiang, skala, col})` | bentuk gelombang di jendela waktu mana pun; `jarum` = detik yang sedang diputar (sesudahnya gelap); `titik` = tanda sampel bila diperbesar |
| `spektrogram(x, sr, {nFft, hop, fmaks, rentang, acuan})` | hitung sekali saat dimuat; hasilnya untuk `peta`. Beri `acuan: P.maks` yang sama untuk contoh yang dibandingkan |
| `peta(P, {x, y, w, h, u, f0, f1})` | gambar spektrogram; `u` = bagian yang sudah tampak |
| `sumbuF(kotak, [0, 4, 8])`, `jarum(x, y1, y2)` | sumbu kHz di kiri kotak; jarum putar |

**Bentuk**

| Fungsi | Guna |
|---|---|
| `txt(s, x, y, {sz, w, col, a, mono, al, maks})` | teks; `maks` = lebar terbesar, hurufnya mengecil sendiri |
| `txt2([[teks, warna], …], x, y, {…})` | satu baris berwarna-warni |
| `kotak`, `garis`, `bulat`, `alur(titik, …)`, `panah(x1, y1, x2, y2, {u, lengkung})` | bentuk dasar |
| `kurung(x1, x2, y, tulisan, {arah})`, `pil(s, x, y, …)` | ukuran berkurung; label berbingkai |
| `matriks(M, x, y, sel, {d, warna, teks, buka, sorot, nama, baris, kolom, tinggi, sz})` | matriks angka |
| `tensor(x, y, w, h, n, {nama, bentuk})` | tumpukan kanal |
| `grafik({x, y, w, h, xr, yr, xt, yt, xl, yl})` | sumbu; hasilnya punya `X, Y, kurva, luas, titik, tegak, datar, dalam` |
| `batang(V, x, y, w, {maks, d, satuan})` | batang mendatar |
| `pembuka(baris1, baris2, sampai)` | judul besar selama kalimat pertama |
| `penutup(i, [[k, teks, 'kata'], …], 'Coba di MNN: …')` | adegan terakhir |
| `C`, `dua(v, maks)`, `satu(u, warna)`, `panas(u)`, `pudar(warna, al)`, `campur(a, b, u)` | warna |
| `lerp`, `clamp`, `id(v, desimal)`, `g` | hitungan; `id` menulis angka dengan koma; `g` = canvas mentah |

## 7. Tata letak dan gaya

- Area aman x 96–1824, y 215–810. Judul y 110–200. Di bawah y 830 milik teks berjalan dan keterangan contoh.
- Huruf ≥ 22 px, angka penting ≥ 40 px. Video sering ditonton kecil di halaman.
- **Satu benda yang sama berubah terus dari adegan ke adegan** (gelombang → titik → gelombang lain), bukan slide yang saling ganti. Panel dan sumbu yang sama dipakai lagi.
- Warna punya arti tetap sepanjang video; tulis artinya di atas skripmu. Merah muda `C.acc` = tokoh utamanya.
- Satu pusat perhatian per kalimat. Yang tidak dibicarakan diredupkan atau belum muncul.
- Isi bidangnya: jangan ada separuh layar yang kosong lebih dari satu kalimat.
- Label tidak menimpa garis atau kurva. `intip.mjs` hanya tahu teks lawan teks; garis yang melewati teks harus **kamu lihat sendiri**, juga di posisi lain bila garisnya bergerak.

- **Kalimat pertama sebuah adegan jangan berlayar kosong:** tampilkan benda berikutnya dalam keadaan redup, atau pakai lagi benda adegan sebelumnya.

## 8. Memeriksa

```bash
node tools/video/intip.mjs <id>                          # semua kalimat dan contoh suara, plus pergantian adegan
node tools/video/intip.mjs <id> --kalimat 7,8            # sebagian saja
node tools/video/intip.mjs <id> --pindah                 # lembar pergantian adegan
node tools/video/intip.mjs <id> --besar k14,k9@0.5,132.9          # frame penuh
node tools/video/intip.mjs <id> --uji                    # angka di window.UJI
```

**Lihat** hasilnya di `.work/qa/video/` dengan Read, minimal dua putaran. Selesai bila:
- `intip.mjs` melaporkan "tidak ada masalah";
- setiap petak terbaca, tidak bertumpuk, terpotong, atau kosong, dan cocok dengan kalimatnya, termasuk saat contoh diputar, di tengah animasi, dan saat pindah adegan;
- setiap angka yang diucapkan atau tampil sama dengan `window.UJI` atau modulnya;
- panjangnya 150–190 detik.

**Batas laptop:** RAM bebas 1–2 GB dan dipakai beberapa agent. Satu proses berat pada satu waktu. Tanpa Chrome, Playwright, render penuh, atau pemasangan paket. Hapus frame `--besar` yang sudah tidak dipakai.

## 9. Laporan

Id, panjang perkiraan, jumlah kalimat, letak di halaman, jalur lembar potret, angka penting beserta sumbernya (bagian modul atau dihitung), dan hal yang belum sempurna. Jangan mengubah halaman modul, `pages/`, `CLAUDE.md`, `PLAN.md`, berkas bersama, atau video agent lain.

## 10. Suara dan render di Colab (orchestrator)

1. `suara.py daftar <id>` menulis `.work/suara-detail/aigen-suara.txt` (`kunci|narator||teks|lafal`); kirim jalurnya ke sesi AI Voice.
2. `kemas_render.py --lengkap <id> aigen-<nama>.zip` membuat ZIP di `.work/colab/`; ekstrak ke `/content/v/`.
3. Suaranya: `/content/v/aigen-suara/<bebas>/<kunci>.wav` dan `hasil.json`.
4. `python aigen/tools/video/buat_video.py siap <id>` (campur + potret), lalu `… penuh <id>` → `out/aigen-<id>.zip`.
5. Di laptop: `node tools/video/cuplik.mjs <zip>` membandingkan MP4 dengan potretnya sebelum dipasang.

Suara AI selalu disebut: labelnya di samping chip modul sepanjang video, dan di keterangan halaman.

## 11. Pelajaran

- Skor Whisper hanya mengukur kejelasan ucapan, bukan apakah suaranya enak didengar. Istilah kunci dicek satu per satu.
- Tulis naskah sampai rapi dulu, baru komposisinya. Setelah lembar pertama, periksa ulang hanya petak yang diubah.
- Label harus sama cakupannya dengan angkanya. Telusuri tiap angka sampai ke tabel asalnya.
- Menjumlahkan gambar (`globalCompositeOperation = 'lighter'`): pakai gambar berdasar hitam dan potong tepat di panelnya, kalau tidak muncul pita abu-abu atau kotak hitam.
- Contoh acak dipilih yang mewakili rata-rata, bukan yang paling dramatis, dan diberi tulisan "satu contoh acak".
- `lapis(i, j)` dan `judul` mulai memudar sekitar 0,4 detik sebelum contoh suara di akhir kalimat j selesai, bila kalimat berikutnya masih satu adegan. Panjangkan lapisnya satu kalimat.
- `garis({ putus })` harus `true` atau larik; angka `1` membuatnya gagal. Hasil `campur()` berupa `rgb()`, jadi jangan dicampur lagi atau dimasukkan ke `pudar`. Ujung `panah` tumpul bila garisnya tebal.
- Kata asing di awal kalimat rawan salah ucap ("LoRA …" terdengar "Laura"); dahului dengan kata Indonesia ("Nah, LoRA …").
- Whisper memberi skor 98% walau satu kata berubah arti ("vektor" menjadi "faktor", "sebelas" menjadi "sebelah"). Bandingkan kata per kata, terutama angka.
- Contoh angka: sebut dulu apa yang dihitung, baru hasilnya muncul tepat saat diucapkan (`pada`).
