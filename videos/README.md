# Video penjelasan kursus

Video pendek untuk konsep yang paling terbantu animasi (MEDIA-PLAN §5). Dibuat **orchestrator**, satu per satu, sesudah modulnya
lolos QA; bukan oleh swarm. Penjelasannya berupa teks Indonesia di layar, ditambah narasi suara (bagian "Narasi suara"). Pipeline diadaptasi dari kursus AI Image
(komposisi berkontrak HyperFrames → MP4 oleh renderer Rust + Chromium, tanpa FFmpeg).

```text
src/<id>/index.html     komposisi (HTML + canvas + timeline GSAP yang dijeda)
src/common/kit.js       alat bersama: timeline, adegan teks, persamaan KaTeX, onFrame(t)
src/common/video.css    gaya bersama (1920 × 1080)
src/common/kanvas.js    alat gambar canvas 2D bersama (teks berwarna, kotak, panah, format angka Indonesia)
vendor/gsap.min.js      GSAP 3.15.1 (GreenSock Standard License, lihat kepala berkas)
src/<id>/naskah.json    naskah narasi: kalimat, detik mulai, batas selesai
kit/                    pelayan.py (Colab), campur.py dan tokoh.html (laptop), tokoh/narator.* (suara acuan)
<id>.mp4                hasil render, 1920 × 1080, H.264
poster/<id>.png         poster untuk elemen <video>
```

## Aturan komposisi

- Akar punya `data-composition-id`, `data-width="1920"`, `data-height="1080"`, `data-duration` (detik).
- Elemen berwaktu memakai `class="clip"` + `data-start` + `data-duration`.
- Semua gerak berasal dari satu timeline yang dijeda dan didaftarkan: `window.__timelines["<id>"] = tl` (lewat `Kit.done()`).
- Tidak ada `Date.now()`, `Math.random()` tanpa seed, timer, atau jaringan: setiap frame adalah fungsi waktu.
- Visual memakai library lab kursus (`assets/js/lib/*.js`) dan aset (`assets/models/*.js`), jadi angkanya hasil hitungan sungguhan,
  dengan angka acuan yang sama dengan catatan riset modul (storyboard di §8 catatan riset).

## Memeriksa dan merender

```bash
cd "d:/Thoriq/Courses/AI Generative"
tools/video-rs/target/release/video-rs.exe videos/src/<id>/index.html videos/<id>.mp4 --shot 2,10,25   # beberapa frame PNG
tools/video-rs/target/release/video-rs.exe videos/src/<id>/index.html videos/<id>.mp4                  # render penuh
```

Renderer dibangun ulang (bila perlu) dengan `cargo build --release` di `tools/video-rs`.

## Narasi suara

**Satu narator** menjelaskan sendiri, ceria dan jelas, tanpa tokoh dan tanpa dialog (keputusan user, 28 Des 2026). Suaranya dirancang dari
deskripsi teks dengan VoxCPM2 (Apache-2.0), bukan tiruan orang nyata; acuannya `kit/tokoh/narator.flac`, sama dengan video `v-suara-ke-mel` di
kursus AI Voice. Aturan naskah: `_swarm/NARASI-GUIDE.md`. Versi dua tokoh yang dibatalkan user disimpan di `.work/video-dua-tokoh/`; alatnya
(`--tokoh`, `kit/tokoh.html`) masih ada, tetapi tidak dipakai.

Suara tiap kalimat dibuat di Google Colab (T4). Di laptop suara itu dicampur, lalu dipasang ke MP4: waktu tampil frame direnggangkan supaya gambar
menunggu ucapan (tabel `stts`, gambarnya identik per byte), dan frame terakhir ditahan untuk kalimat "Suara di video ini dibuat dengan AI."

```bash
node tools/naskah.mjs layar <id>              # isi layar beserta detiknya, bahan menulis naskah
node tools/naskah.mjs cek                     # periksa semua naskah: angka, singkatan, waktu, tumpang tindih
python tools/colab/narasi.py daftar           # daftar kalimat untuk pelayan suara (juga bisa: siapkan, kirim, ambil di notebook proyek ini)
python tools/colab/narasi.py periksa          # mutu suara mentah di .work/suara-mentah/<id>-narator/
python tools/colab/narasi.py terima <id> <nomor> <alasan>    # loloskan satu kalimat bertanda yang sudah dinilai layak
python tools/colab/narasi.py pasang [id …]    # campur + pasang ke videos/<id>.mp4, +-20 detik per video
node tools/cek-sinkron.mjs <senyap.mp4> <baru.mp4> <campur.json> <naskah.json>    # frame di awal tiap kalimat sama dengan aslinya?
node tools/poster.mjs [id …]                  # poster baru dari adegan yang sama dengan poster lama
python tools/colab/halaman.py --tulis         # perbarui keterangan video di halaman
```

- Colab gratis hanya memberi satu sesi GPU, dipakai bergantian dengan AI Voice dan AI Image. Tipe runtime (T4) harus dipilih sendiri di Colab.
- Notebook proyek ini tercatat di `tools/colab/notebook.json`; port 47046 (Colab), 47047 (kontrol), 47048 (server MCP `colab-ai-generative`).
- Mutu: Whisper harus mendengar ≥ 95% tiap kalimat, nada harus dekat dengan suara acuan, dan tiap kalimat harus utuh di campuran akhir. Kata yang terdengar
  sebagai kata lain dicari terpisah (`narasi.beda`), karena "vektor" yang terdengar "faktor" pun masih 98% cocok.
- Versi senyap disimpan di `.work/video-senyap/`. Suara bisa diganti kapan saja: `narasi.py pasang` selalu berangkat dari versi senyap.

## Sematan di halaman modul

```html
<figure class="fig">
  <video controls preload="none" playsinline poster="../../videos/poster/<id>.png" src="../../videos/<id>.mp4" aria-label="Video: …"></video>
  <figcaption><b>Video NN detik, bernarasi.</b> … Suara narator dibuat dengan AI (VoxCPM2).</figcaption>   <!-- detik dan keterangan suara ditulis oleh halaman.py -->
</figure>
```

## Daftar video (MEDIA-PLAN §5)

| Prioritas | Id (modul) | Status |
|---|---|---|
| 1 | `v-perjalanan-token` (M12), `v-self-attention` (M10), `v-fc-layer` (M04), `v-bpe` (M06) | `v-perjalanan-token` (150 dtk, M12 `s-sepanjang-kedalaman`; stories260K dijalankan di halaman komposisi dengan LM), `v-fc-layer` (90 dtk, M04 `s-pengantar`), `v-bpe` (90 dtk, M06 `s-bpe`), dan `v-self-attention` (100 dtk, M10 `s-qkv`; angka dicocokkan dengan sidecar R10 `contoh_qkv` di halaman komposisi) selesai 25 Des 2026; lainnya belum |
| 2 | `v-backprop` (M05), `v-rope` (M11), `v-training-loop` (M13), `v-prediksi-token` (M03), `v-word2vec` (M07), `v-router-moe` (M19), `v-kv-cache` (M17), `v-attention-jarang` (M18) | `v-backprop` (90 dtk, M05 `s-backprop`), `v-prediksi-token` (80 dtk, M03 `s-gambaran`), `v-rope` (90 dtk, M11 `s-rope`; storyboard dikoreksi ke (3, 2) → (13, 12)), `v-training-loop` (115 dtk, M13 `s-training-loop`; rekaman run acuan R13 dari data.js M13, adegan 8 dikoreksi), `v-kv-cache` (90 dtk, M17 `s-kv-cache-memori`; dicocokkan dengan readout Lab 17.1), `v-router-moe` (90 dtk, M19 `s-router`; routing nyata nanowhale-100m kalimat uji 2 dari aset `nanowhale-artefak`; adegan 2–4 memakai token " harga" karena "Kucing" dipecah menjadi "K" + "ucing"), `v-attention-jarang` (90 dtk, M18 `s-sparse-indexed`; dicocokkan dengan vektor uji Lab 18.2; adegan 6 storyboard dikoreksi ke pasangan sebanding 488× → 30× per query dan 244× → 28,3× rata-rata prefill), dan `v-word2vec` (75 dtk, M07 `s-word2vec`; SGNS dihitung ulang di halaman komposisi) selesai 25 Des 2026; lainnya belum |
| 3 | `v-grpo` (M24), `v-lora` (M23), `v-sampling` (M26), `v-hnsw` (M28), `v-alur-rag` (M29), `v-loop-agent` (M32), `v-sejarah-80-tahun` (M01), `v-dot-product` (M02), `v-lstm-gate` (M08), `v-attention-lahir` (M09) | `v-sejarah-80-tahun` (120 dtk, M01 `s-linimasa`), `v-dot-product` (90 dtk, M02 `s-dot-cosine`), `v-attention-lahir` (90 dtk, M09 `s-bottleneck`; data dari sidecar R09 lewat `buat_data.cjs`), `v-lstm-gate` (90 dtk, M08 `s-lstm`; forward disalin dari `VAI.m08.core.gate`), `v-lora` (75 dtk, M23 `s-lora`; Lab 23.1 dan aset delta-finetune; storyboard 60 dtk diperpanjang ke 75 dtk supaya teks terbaca), `v-grpo` (90 dtk, M24 `s-grpo-rlvr`; `SIM.grpo` Lab 24.4 seed 24, advantage gaya trl) selesai 25 Des 2026; `v-sampling` (80 dtk, M26 `s-sampling`; `LM.sample` pada logit top-8 R26 §2.2, seed 1948; storyboard 60 dtk diperpanjang dan ditambah adegan urutan prosesor) selesai 26 Des 2026; `v-hnsw` (68 dtk, M28 `s-ann`; `VEC.hnsw` graf Lab 28.4, query 0; angka skala dengan setelan lab, bukan "±81" storyboard yang memakai M 8/k 10) selesai 26 Des 2026; `v-alur-rag` (90 dtk, M29 `s-pipeline-rag`; aset `rag-praterhitung` + BM25 `TXT.bm25` resep M29, Q17; jawaban nyata Qwen dan jawaban rancangan berlabel terpisah) selesai 26 Des 2026; `v-loop-agent` (90 dtk, M32 `s-loop-agent`; jejak ilustratif B2 apa adanya, tanpa putaran yang dikarang; kondisi berhenti dari `agent.py`) selesai 26 Des 2026; lainnya belum |

<!-- video-detail:mulai -->
## Video detail (37 video, 28–29 Des 2026)

Permintaan user: penjelasan yang lebih rinci, dimulai dari modul awal, seperti di kursus AI Voice. Tiap video 2,5–3 menit, satu narator, dan **satu
hitungan diselesaikan sampai tuntas** dengan angka dari modulnya. Rencana: `_swarm/VIDEO-DETAIL-PLAN.md`; standar isi, naskah, dan gambar:
`_swarm/VIDEO-DETAIL-GUIDE.md`; arahan agent: `_swarm/prompts/video-detail.md`.

Bedanya dengan video lama di atas: **gambar mengikuti ucapan**. Komposisinya canvas 2D murni (`src/papan/`), jadi digambar Node + Skia tanpa
peramban, dan waktunya diambil dari suara yang sudah jadi (`src/<id>/dialog.js`), bukan sebaliknya.

```text
src/papan/              kit.js, takarir.js, papan.js, video.css: alat gambar dan garis waktu bersama
src/<id>/naskah.json    adegan dan kalimat, ejaan ucapan (lafal), letak di halaman, sampul
src/<id>/index.html     komposisi; semua angkanya dihitung di situ dan dikumpulkan di window.UJI
src/<id>/dialog.js      waktu tiap kalimat dan kata; dibuat suara.py, jangan disunting
```

```bash
# laptop: naskah dan gambar
python -X utf8 tools/video/suara.py takar <id>        # panjang dan aturan naskah
python -X utf8 tools/video/periksa_ucap.py <id>       # kalimat yang rawan salah ucap
python -X utf8 tools/video/suara.py pratinjau <id>    # garis waktu perkiraan
node tools/video/intip.mjs <id> [--uji|--pindah]      # lembar potret + pemeriksaan tata letak
node tools/video/hitung.mjs <id>                      # hitung ulang setiap "a × b = c" di layar
node tools/video/sapu.mjs <id> 0.15                   # tulisan yang bertumpuk di seluruh durasi
# Colab (T4): suara dan render
python -X utf8 tools/video/suara.py daftar <id …> && python -X utf8 tools/video/kemas_render.py --lengkap <id …> <nama>.zip
python tools/colab/jembatan.py layani --baru          # buka notebook proyek ini; user memilih T4 dan mengizinkan sambungannya
python -X utf8 tools/colab/jaga.py mulai .work/colab/<nama>.zip   # kirim, siapkan model, mulai antrean
python -X utf8 tools/colab/jaga.py jaga <jumlah>       # tarik hasil ke Downloads sampai semuanya jadi
#   menumpang di sesi AI Image atau AI Voice: tools/video/colab/tumpang.py (cara pakai di kepala berkasnya)
# laptop: terima
python -X utf8 tools/video/terima.py <id …>           # menunggu ZIP di Downloads, membandingkan dengan potret Colab, memasang, menguji halaman
```

| Modul | Id | Judul | Panjang |
|---|---|---|---|
| M00 | `v-satu-pertanyaan` | Perjalanan satu teks sampai menjadi kata berikutnya | 3:07 |
| M02 | `v-dimensi-tinggi` | Dimensi tinggi: panah acak hampir selalu tegak lurus | 3:07 |
| M03 | `v-cross-entropy` | Perplexity 4,66: sebingung apa modelnya? | 3:09 |
| M04 | `v-xor` | XOR: pola kecil yang mengalahkan satu neuron | 3:08 |
| M05 | `v-learning-rate` | Learning rate: satu angka yang menentukan nasib bola | 3:09 |
| M06 | `v-hitung-huruf` | Mengapa model bahasa bisa salah menghitung huruf | 2:59 |
| M07 | `v-negative-sampling` | word2vec: satu langkah belajar, dihitung sendiri | 3:07 |
| M08 | `v-gradien-memudar` | Gradien memudar: kenapa RNN lupa kata yang jauh | 3:07 |
| M09 | `v-beam-search` | Beam search: terbaik sekarang belum tentu terbaik di akhir | 3:02 |
| M10 | `v-akar-dk` | Mengapa skor attention dibagi akar d | 3:04 |
| M11 | `v-buta-urutan` | Attention tidak tahu urutan kata | 3:00 |
| M12 | `v-residual` | Residual connection: satu tanda tambah penyelamat gradien | 3:04 |
| M13 | `v-loss-awal` | Loss pertama sudah bisa ditebak | 2:57 |
| M14 | `v-tiga-objektif` | Satu kalimat, tiga cara belajar: GPT, BERT, dan T5 | 3:06 |
| M15 | `v-minhash` | MinHash: mengenali teks kembar dari tanda tangannya | 3:04 |
| M16 | `v-scaling-law` | Scaling law: model lebih besar atau data lebih banyak? | 3:07 |
| M20 | `v-hitung-parameter` | 124.439.808: menghitung isi GPT-2 sampai satuan terakhir | 3:14 |
| M21 | `v-diffusion-teks` | Model bahasa yang tidak menulis dari kiri ke kanan | 3:07 |
| M22 | `v-label-mask` | Label mask: satu token lupa dilatih, model tidak pernah berhenti | 2:59 |
| M25 | `v-suara-terbanyak` | Suara terbanyak: kapan menolong, kapan merusak | 3:02 |
| M27 | `v-prompt-cache` | Prompt caching: satu karakter yang membatalkan semuanya | 3:04 |
| M30 | `v-bilang-tidak-tahu` | Mengapa model menebak, bukan bilang tidak tahu | 3:06 |
| M31 | `v-tool-call` | Tool call: model meminta, aplikasi yang menjalankan | 3:08 |
| M33 | `v-checkpoint-agent` | Checkpoint: seberapa sering agent harus menyimpan? | 2:58 |
| M34 | `v-patch-gambar` | Satu tangkapan layar, 2.040 token: cara model membaca gambar | 3:04 |
| M35 | `v-token-suara` | Satu detik suara, 104 token: mengapa jauh lebih banyak dari teksnya | 3:06 |
| M36 | `v-codebook-gambar` | 64 angka yang ternyata gambar: codebook, token, dan bit | 3:04 |
| M37 | `v-token-aksi` | Token aksi: gerakan robot yang ditulis model bahasa | 3:07 |
| M38 | `v-kuantisasi` | Kuantisasi: bobot model dibulatkan ke garis penggaris | 3:12 |
| M39 | `v-continuous-batching` | Continuous batching: berhenti menunggu yang paling lama | 3:06 |
| M40 | `v-selisih-skor` | Menang 0,8 poin: nyata atau kebetulan? | 3:10 |
| M41 | `v-patching` | Tukar satu catatan, temukan di mana jawabannya | 3:07 |
| M42 | `v-superposition` | Lima fitur di kertas dua arah: superposition | 3:05 |
| M43 | `v-base-rate` | Penyaring 99% akurat yang lebih sering salah blokir | 3:02 |
| M44 | `v-resmi-atau-spekulasi` | Resmi, terukur, atau spekulasi? | 3:02 |
| M45 | `v-biaya-tugas` | Model murah, tugas mahal: di mana titik impasnya? | 3:02 |
| M46 | `v-kanari` | Nol keluhan dari 300 permintaan: sudah aman? | 3:04 |
<!-- video-detail:akhir -->

## Catatan pembuatan

- Angka di layar dihitung di komposisi dari library dan data yang sama dengan lab modulnya (mis. `TXT.mini`, `VEC.rng`, `modules/m01-sejarah-evolusi/data.js` dimuat lewat stub `VAI.registerModule`). Simulasi yang memakai RNG kursus boleh berbeda sedikit dari simulasi NumPy di catatan riset; tampilkan angka hasil hitungan sendiri dan sebut perbedaannya di keterangan.
- Proyeksi 3D digambar sendiri di canvas 2D (bukan `V3`) supaya setiap frame murni fungsi waktu; pilih lintasan kamera yang tidak pernah melihat bidang tepat dari samping.
- Periksa frame dengan `--shot` dan lihat PNG-nya sebelum render penuh: tabrakan label, teks dua baris yang terlalu panjang, dan persamaan KaTeX bertumpuk adalah kesalahan yang paling sering.
- Video baru juga dicantumkan di `pages/sumber-belajar.html` (bagian "Video buatan kursus").
- Storyboard riset adalah rencana, bukan fakta. Ukur ulang setiap klaim adegan sebelum ditulis di layar. Contoh `v-word2vec`: storyboard R07 menulis "K = 0 → semua titik searah". Pengukuran ulang menunjukkan kata hitungan membentuk kelompok terpisah dengan arahnya sendiri (seed 42: hampir berlawanan), jadi teks layar memakai hasil ukur.
- Label adegan ("pill") ditaruh di atas bidang plot, bukan di dalamnya, supaya tidak menutupi titik data.
