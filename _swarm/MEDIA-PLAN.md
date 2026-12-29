# Rencana Media — gambar, lab 2D/3D, dan video

> Menjawab "mau pakai gambar apa saja" untuk seluruh kursus. Daftar gambar, lab, dan video **per modul** ada di spesifikasi modul (bagian "Gambar & diagram wajib" dan "Lab interaktif wajib"). Dokumen ini menetapkan aturan bersama supaya 47 modul terlihat sebagai satu kursus.
> Angka saat ini: 260 lab (52 lab 3D, 85 beraset nyata, 47 simulasi, 39 kalkulator, 17 training live), 292 diagram, 22 kandidat video.

## 1. Empat jenis media dan kapan dipakai

| Media | Dipakai untuk | Aturan |
|---|---|---|
| **Diagram SVG** (`figure.fig > svg.dg`) | struktur dan alur yang tidak berubah: arsitektur, pipeline, penurunan rumus, taksonomi | digambar sendiri; teks bisa disalin dan dicari; ikut tema gelap dan terang; setiap diagram punya `figcaption` bernomor |
| **Lab 2D** (kanvas `Plot`) | hitungan yang berubah saat kontrol digeser: distribusi, matriks, kurva, tabel token | satu insight per lab; readout angka; 2–6 kontrol |
| **Lab 3D** (`V3`, three.js) | hal yang memang punya dimensi ketiga: vektor, permukaan, tumpukan layer, graf, aliran sepanjang waktu | minimal satu per modul; harus tetap terbaca tanpa diputar; ada tombol kembali ke sudut awal |
| **Video penjelasan** (opsional) | proses berurutan yang paling terbantu oleh animasi dengan narasi teks | dibuat setelah modulnya selesai; lihat §5 |

Larangan: animasi yang tidak menghitung apa pun; gambar hias; tangkapan layar tool pihak ketiga (gambar ulang sebagai diagram); gambar hasil model generatif sebagai ilustrasi konsep.

## 2. Bahasa visual tetap

Satu arti, satu warna, di semua diagram dan lab. Warna diambil dari variabel tema, bukan kode warna keras.

| Arti | Kelas warna | Contoh pemakaian |
|---|---|---|
| Token dan teks | kuning | pita token, ID, special token |
| Embedding dan residual stream | cyan | vektor token, kanal utama di diagram blok |
| Attention (mixer urutan) | ungu | pola attention, busur, head; varian jarang dan linear memakai ungu bergaris |
| FFN, MLP, expert MoE | hijau | neuron, layer linear, expert; router MoE hijau tua |
| Normalisasi dan posisi | abu bergaris | LayerNorm, RMSNorm, RoPE |
| Logit dan probabilitas | aksen (`--accent`, merah muda; tema terang magenta tua) | batang distribusi, token terpilih |
| Gradien dan error | merah | arah backward, galat kuantisasi, halusinasi |
| Dibekukan vs dilatih | arsir vs penuh | LoRA, SFT |
| Data eksternal dan tool | biru keabu-abuan | dokumen RAG, hasil tool, server MCP |
| Thinking | ungu muda bergaris | channel thinking pada aliran percakapan |

Konvensi lain:
- **Shape tensor** selalu ditulis `(B, T, d)` dengan huruf yang sama di semua modul: B batch, T panjang sekuens, d dimensi model, h head, V vocabulary, L layer.
- **Arah aliran**: bawah ke atas untuk kedalaman layer, kiri ke kanan untuk posisi token dan waktu.
- **Angka di prosa** memakai koma desimal dan titik ribuan; keluaran kode apa adanya.
- **Data bertanggal** selalu disertai kotak kecil "sumber · tanggal".

## 3. Peta anatomi LLM

Gambar induk kursus (didefinisikan di M00, G3): `teks → tokenizer → ID → embedding (+ posisi) → [blok × L: norm → mixer urutan → + → norm → FFN/MoE → +] → norm akhir → unembedding → logit → sampling → token`. Di sekelilingnya ada tiga lingkar: **training** (data, loss, optimizer, post-training), **inferensi** (KV cache, kuantisasi, serving), dan **pemakaian** (konteks, retrieval, tool, agent).

Setiap modul memuat versi kecil peta ini di bagian atas dengan bagian yang dibahas disorot ("kamu di sini"). Komponen template menyediakannya; builder hanya menyebut bagian mana yang disorot.

## 4. Pola lab 3D

52 lab 3D kursus ini jatuh ke delapan pola. Tiap pola punya pembantu `V3` sendiri (lihat FOUNDATION-SPEC §3.3), sehingga builder menyusun, bukan menulis grafis dari nol.

| Pola | Pembantu | Contoh lab |
|---|---|---|
| Panah dan titik di ruang | `v.arrows`, `v.points` | vektor (M02), ruang embedding (M07), ruang kalimat (M28), fitur sebagai arah (M42) |
| Permukaan | `v.surface` | lanskap loss (M05), lanskap reward (M24), risiko–cakupan (M30), permukaan biaya (M45) |
| Menara dan tumpukan layer | `v.tower`, `v.layerStack` | anatomi blok dan menara LLM (M12), menara dari konfigurasi (M20) |
| Bidang matriks | `v.heatPlane` | anatomi fully connected layer (M04), lookup embedding (M06), pola attention jarang (M18) |
| Busur dan graf | `v.arcs`, `v.graph` | busur attention (M10), peta konsep (M00), graf HNSW (M28), topologi agent (M33) |
| Pohon | `v.tree` | pohon kalimat (M03), beam search (M09), pohon generasi (M26), pohon penalaran (M25) |
| Aliran paket | `v.flow` | pipeline data (M15), router MoE (M19), pipeline RAG (M29), pesan MCP (M31), topologi serving (M39) |
| Jalur sepanjang waktu | `v.lanes`, rel | rel waktu (M01), RNN terbentang (M08), aliran percakapan (M22), full-duplex (M35) |

Aturan lab 3D: (1) langsung menampilkan sesuatu yang bermakna tanpa klik; (2) label tidak bertumpuk pada lebar 390 px; (3) animasi berhenti saat lab keluar layar; (4) ada fallback teks bila WebGL tidak tersedia.

## 5. Video penjelasan

Format dan alat sama dengan kursus AI Image: komposisi HTML + GSAP dengan timeline deterministik, dirender ke MP4 1080p oleh renderer Rust + Chromium (`../AI Image/_swarm/tools/video-rs`, disalin ke `tools/video-rs` saat diperlukan). Penjelasannya berupa teks Indonesia di layar; ke-22 video sudah diberi narasi suara oleh satu narator (28 Des 2026; lihat `videos/README.md` bagian "Narasi suara"). Visual memakai library lab yang sama, sehingga angkanya hasil hitungan sungguhan.

Riset modul menulis **storyboard** tiap kandidat (§8 catatan riset). Video dibuat orchestrator setelah modulnya lolos QA, satu per satu, tidak oleh swarm.

| Prioritas | Id (modul) | Isi |
|---|---|---|
| 1 | `v-perjalanan-token` (M12) | perjalanan satu token menembus seluruh LLM: video utama kursus |
| 1 | `v-self-attention` (M10) | satu langkah self-attention, angka demi angka |
| 1 | `v-fc-layer` (M04) | satu layer linear dari dot product sampai lipatan ruang |
| 1 | `v-bpe` (M06) | BPE merge demi merge |
| 2 | `v-backprop` (M05), `v-rope` (M11), `v-training-loop` (M13), `v-prediksi-token` (M03), `v-word2vec` (M07) | fondasi |
| 2 | `v-router-moe` (M19), `v-kv-cache` (M17), `v-attention-jarang` (M18) | arsitektur modern |
| 3 | `v-grpo` (M24), `v-lora` (M23), `v-sampling` (M26), `v-hnsw` (M28), `v-alur-rag` (M29), `v-loop-agent` (M32) | post-training dan pemakaian |
| 3 | `v-sejarah-80-tahun` (M01), `v-dot-product` (M02), `v-lstm-gate` (M08), `v-attention-lahir` (M09) | pelengkap |

Video pihak lain (YouTube) hanya dicantumkan setelah lolos `tools/yt-verify.mjs`. Pramuka S4 §5 sudah memverifikasi 61 video dan 10 seri kuliah per 24 Des 2026 sebagai titik awal; agent riset wajib memverifikasi ulang yang dipakainya. Catatan S4: belum ditemukan seri video teknis berbahasa Indonesia yang membedah Transformer, jadi kursus ini mengisi kekosongan itu dengan videonya sendiri.

## 6. Sumber gambar dan lisensi

- Diagram dibuat sendiri. Bila mengikuti gambar paper, tulis "diadaptasi dari <penulis, tahun, nomor gambar>".
- Gambar paper tidak disalin, kecuali berlisensi CC BY atau CC0 yang dicek di sumbernya; itu pun disimpan lokal dengan atribusi.
- Gambar untuk lab multimodal (M34, M36) dibuat sendiri dari bentuk sintetis.
- Teks contoh ditulis sendiri atau dari sumber yang bebas dipakai (pramuka S4 §3e: teks negara menurut ketentuan hak cipta Indonesia; cek ulang).
- Explainer pihak lain ditautkan, tidak disalin. Lisensinya berbeda-beda (S4 §2): ada yang MIT, ada yang non-komersial.

## 7. Tool viewer: jawaban atas "adakah tool untuk melihat isi model?"

Ada banyak. Peta ringkasnya (status dan lisensi per 24 Des 2026 dari pramuka S4 §1; dicek ulang oleh riset M00 dan modul pemakainya):

| Ingin melihat | Tool | Diajarkan di |
|---|---|---|
| Graf arsitektur dan bobot dari berkas model | Netron, Model Explorer | M04, M20 |
| Daftar layer, shape, jumlah parameter | torchinfo, torchview | M04, M12 |
| Matriks bobot sebagai heatmap di notebook | Treescope | M04 |
| Semua aktivasi antara | TorchLens, hook PyTorch | M04, M41 |
| Histogram bobot dan gradien selama training | TensorBoard | M05, M16 |
| Ruang embedding | TensorBoard Embedding Projector, Embedding Atlas | M07, M28 |
| Pola attention | BertViz, CircuitsVis | M10 |
| Atribusi masukan ke keluaran | Captum, Inseq, LIT | M41 |
| Aktivasi, ablasi, patching | TransformerLens, nnsight | M41 |
| Fitur sparse autoencoder dan dasbor fitur | SAELens, Neuronpedia | M42 |
| Graf atribusi (jalur komputasi satu prompt) | pustaka circuit tracing terbuka, penampil di Neuronpedia | M42 |

**Yang belum disediakan tool mana pun** (S4 §1e), dan karena itu dibangun lab kursus ini:
1. hubungan angka bobot → geometri → fungsi pada satu fully connected layer (M04);
2. dekomposisi QK dan OV serta pola attention modern (RoPE, GQA, jendela geser) pada model nyata (M10, M17);
3. penampil 3D arsitektur **modern** (RMSNorm, RoPE, GQA, SwiGLU, router MoE, KV cache): explainer 3D yang ada berhenti di era GPT-2 (M12, M19, M20);
4. dinamika training pada language model nyata lintas checkpoint (M16);
5. jembatan dari explainer ke interpretability pada model kecil yang sama (M13 → M41 → M42).

## 8. Explainer pihak lain yang ditautkan

LLM Visualization, Transformer Explainer, AnimatedLLM, seri visual esai Transformer, seri 3Blue1Brown, TensorFlow Playground, playground tokenizer, Embedding Projector (rincian dan lisensi di S4 §2). Tiap modul menaut yang relevan di bagian referensi dan menyebut apa yang ditambahkan lab kita.

## 9. Aksesibilitas dan kinerja

- Kanvas punya `aria-label`; tombol punya teks; warna tidak menjadi satu-satunya pembeda (pakai juga garis putus atau bentuk).
- Interaksi < 100 ms; kerja panjang dipecah per frame dan bisa dibatalkan.
- Halaman tetap berfungsi tanpa internet dan dari `file://`; total skrip aset per modul ≤ 4 MB.
- Diuji di lebar 390 px dan desktop, tema gelap dan terang.
