# PLAN — Generative AI Engineering

> **Status (26 Des 2026):** **build ketujuh gelombang selesai; ke-47 modul lolos review dan QA orchestrator** (screenshot dilihat semua; test suite proyek `204 passed`; lihat `_swarm/LOG.md` dan `node tools/status.mjs`). Riwayat: perencanaan selesai; **Fase 0A selesai**; **riset seluruh 47 modul selesai** (7 gelombang, final, terverifikasi, lolos lint); **Fase 0B selesai** (library TXT/LM/VEC/SIM + tambahan NN/V3/Plot teruji `node tools/lib-tests/run-all.cjs`; komponen baru course.js/css; template modul lolos check-page dan selftest; `curriculum.js`; kerangka `project/` 45 stub; AUTHORING-GUIDE §6–§7). Build dijalankan per gelombang dengan **4 jalur** (permintaan user, LOG 24 Des 21:48). Aset pra-gelombang (`konfig-model`, `nanowhale-artefak`) dibuat orchestrator sebelum build gelombang 3, `korpus-mini-id` sebelum gelombang 5. Sesudah setiap gelombang: QA orchestrator (tool QA + screenshot), lalu gelombang berikutnya.
> Swarm dijalankan **user sendiri**, di sesi dan model pilihannya. Dokumen ini adalah buku petunjuknya.
> Status terkini dihitung dari artefak: `node tools/status.mjs` (tabelnya di `_swarm/STATUS.md`). Kejadian dicatat di `_swarm/LOG.md`.

Kursus: **Generative AI Engineering — dari vektor kata sampai LLM multimodal dan industri**. 47 modul (M00–M46), 9 bagian, ±132 jam materi, 260 lab (52 lab 3D), 292 diagram, 22 kandidat video. Lokal, offline, Bahasa Indonesia. Pembaca: AI engineer pemula yang ingin sampai mampu membangun dan membedah LLM.

## 1. Peta dokumen

| Berkas | Untuk apa | Siapa menyunting |
|---|---|---|
| `_swarm/PLAN.md` | aturan, urutan kerja, cara menjalankan | orchestrator |
| `_swarm/STATUS.md` | status per modul dan fondasi | **turunan** (`status.mjs --write`) |
| `_swarm/LOG.md` | jurnal kejadian, hanya-tambah | orchestrator |
| `_swarm/CURRICULUM.md` | profil pembaca, prinsip, benang merah, kebijakan kode, aturan lintas modul | orchestrator |
| `_swarm/curriculum/` | **sumber kebenaran**: `_course.json` + satu spesifikasi per modul | orchestrator |
| `_swarm/modules.json`, `MODULES.md`, `ANCHORS.md`, `OWNERSHIP.md`, `workflows/*.js` | **turunan** (`plan.mjs sync`) | tool |
| `_swarm/RESEARCH-BRIEF.md` | brief agent riset dan template catatan riset | orchestrator |
| `_swarm/AUTHORING-GUIDE.md` | spesifikasi builder (§6–§7 diisi setelah Fase 0B) | orchestrator |
| `_swarm/FOUNDATION-SPEC.md` | Fase 0: library, Bahasa Mini, registri aset | orchestrator |
| `_swarm/MEDIA-PLAN.md` | bahasa visual, pola lab 3D, video, tool viewer | orchestrator |
| `_swarm/FACTS.md` / `FACTS-RISET.md` | fakta lintas modul / kumpulan dari riset (turunan) | orchestrator / tool |
| `_swarm/prompts/` | template prompt: riset, verifikasi, builder, review | orchestrator |
| `_swarm/scout/` | catatan pramuka riset perencanaan (petunjuk, bukan sumber) | — |
| `tools/` | `plan`, `status`, `lint-research`, `collect-facts`, `test-workflows`, `fetch-text`, `yt-verify` | orchestrator |

## 2. Aturan eksekusi

1. **Riset: 4 agent paralel. Build: 2 agent paralel.** Permintaan user. Jangan dinaikkan tanpa diminta. Alasannya nyata: 20 agent riset sekaligus pernah menghabiskan limit 5 jam akun dalam ±45 menit, dan 8 agent menghabiskan RAM 16 GB.
2. **Per gelombang.** Riset gelombang N → aset pra-gelombang N → build gelombang N → QA → gelombang N+1. Riset tidak dikerjakan jauh di depan, supaya fakta tidak basi.
3. **Dua tahap per modul di tiap jalur.** Riset → verifikasi. Build → review (→ perbaikan sekali bila ada temuan pemblokir). Tahap kedua selalu agent lain.
4. **QA orchestrator** untuk setiap modul yang selesai, sebelum dianggap lolos: jalankan tool QA, **lihat screenshot**, catat pelajaran.
5. **Tahan terputus.** Agent menulis bertahap dan idempoten; langkah yang terputus dilanjutkan, bukan diulang dari nol. Workflow berhenti sendiri setelah gagal beruntun (tanda limit pemakaian).
6. **Kode training tidak dijalankan** (`CURRICULUM.md` §5). Agent yang melanggar harus dihentikan.
7. **Akurasi di atas kelengkapan.** Tidak ada angka, tanggal, versi, lisensi, atau nama model karangan.
8. **Subagent tidak men-spawn agent lain** dan hanya menulis berkas yang disebut prompt-nya.

## 3. Urutan kerja

### Langkah 0 — sekali saja
1. Baca dokumen ini, `CURRICULUM.md`, dan `MODULES.md`. Ubah spesifikasi bila perlu, lalu `node tools/plan.mjs sync`.
2. `node tools/plan.mjs check` → 0 error. `node tools/test-workflows.mjs` → semua lolos.
3. **Fase 0A** (`FOUNDATION-SPEC.md` §2): venv `.work/venv`, pembatas proses torch, cache Hugging Face. ±30 menit.

### Langkah 1 — riset gelombang N
Ketik di sesi Claude Code (folder proyek ini): **"jalankan workflow riset gelombang N"**.
Orchestrator lalu memanggil:
```text
Workflow({ scriptPath: "d:/Thoriq/Courses/AI Generative/_swarm/workflows/research.workflow.js",
           args: { date: "<tanggal hari ini, mis. 26 December 2026>", wave: N } })
```
Sesudah selesai:
```bash
node tools/status.mjs --write                      # riset mana yang final dan terverifikasi
node tools/collect-facts.mjs                       # kumpulkan fakta lintas modul
node tools/status.mjs --pending research --wave N  # yang belum: jalankan ulang dengan args.codes
```
Orchestrator membaca ringkasan tiap agent: koreksi terhadap spesifikasi diterapkan ke `_swarm/curriculum/` (lalu `sync`), fakta yang bertentangan diputuskan di `FACTS.md`, kejadian dicatat di `LOG.md`.

### Langkah 2 — fondasi dan aset
- **Fase 0B** (sekali, sebelum build gelombang 1; boleh dikerjakan saat riset gelombang 1 berjalan): `FOUNDATION-SPEC.md` §3. Selesai bila semua butir Fondasi di `STATUS.md` ✅.
- **Aset pra-gelombang** (`FOUNDATION-SPEC.md` §5): `konfig-model` dan `nanowhale-artefak` sebelum build gelombang 3; `korpus-mini-id` sebelum build gelombang 5. Dibuat orchestrator dari resep di riset.

### Langkah 3 — build gelombang N
Ketik: **"jalankan workflow build gelombang N"**.
```text
Workflow({ scriptPath: "d:/Thoriq/Courses/AI Generative/_swarm/workflows/build.workflow.js",
           args: { date: "<tanggal hari ini>", wave: N } })
```
Builder berhenti sendiri dengan status `fondasi-belum-siap`, `riset-belum-final`, atau `aset-belum-ada` bila prasyaratnya belum ada.

### Langkah 4 — QA orchestrator per modul
```bash
node tools/check-page.mjs modules/<folder> --shots --click
node tools/probe.mjs modules/<folder> "VAI.missing"                                            # harus []
node tools/probe.mjs modules/<folder> "VAI.mNN.selftest().filter(r=>!r.pass)" --wait 3000      # harus []
```
Lihat screenshot di `.work/qa/screenshots/`. Baca `_swarm/reviews/MNN.md`. Jalankan ulang skrip `[dijalankan]` dan uji `[smoke]`. Setelah lolos: `node tools/build-index.mjs`, tambahkan pelajaran ke `AUTHORING-GUIDE.md` §12, perbarui `FACTS.md`, `node tools/status.mjs --write`, catat di `LOG.md`.

### Langkah 5 — integrasi (setelah gelombang 7, atau kapan pun kursus mau dipakai sebagian)
Hub `index.html`, `pages/` (glosarium, indeks fungsi, sumber belajar), `README.md` untuk pembaca, `serve.bat`, pemeriksaan anchor silang, QA akhir dua tema dan dua lebar layar. Video penjelasan dibuat orchestrator satu per satu menurut prioritas di `MEDIA-PLAN.md` §5.

### Bila user bilang "lanjut"
1. `node tools/status.mjs --write`, baca `STATUS.md` dan ekor `LOG.md`.
2. Cari langkah pertama yang belum selesai menurut urutan di atas.
3. Untuk workflow yang terputus: jalankan ulang dengan `args.codes` = keluaran `status.mjs --pending …`. Agent memeriksa berkas yang sudah ada, jadi kerja yang sudah final tidak diulang.

## 4. Gelombang

| Gel. | Isi | Modul | Jumlah | Yang didapat pembaca bila berhenti di sini |
|---|---|---|---|---|
| 1 | Fondasi | M00–M05 | 6 | peta, sejarah, matematika, neural network dari nol |
| 2 | Dari teks ke Transformer | M06–M13 | 8 | bisa menulis dan menelusuri GPT: **inti kursus** |
| 3 | Pretraining & arsitektur modern | M14–M21 | 8 | bisa membedah model terbuka 2026, termasuk MoE |
| 4 | Post-training & reasoning | M22–M25 | 4 | paham dari base model ke asisten bernalar |
| 5 | Memakai model | M26–M33 | 8 | decoding, RAG, halusinasi, tool, agent, harness |
| 6 | Multimodal & efisiensi | M34–M39 | 6 | VLM, omni, kuantisasi, serving |
| 7 | Evaluasi, interpretability, safety & industri | M40–M46 | 7 | evaluasi, membedah isi model, model frontier, capstone |

Setiap gelombang menghasilkan potongan kursus yang utuh. Bila kuota terbatas, gelombang 1–2 (14 modul) sudah memberi jalur Inti hampir lengkap.

## 5. Perkiraan ukuran

Angka terukur dari kursus AI Voice (20 modul, Desember 2026): riset ±25–40 menit, 45–90 tool call per modul; build ±90–210 menit, 380–850 tool call per modul.

| | Per modul | 47 modul, jam-dinding |
|---|---|---|
| Riset (4 jalur) + verifikasi | ±30 mnt + ±25 mnt | ±11 jam |
| Build (2 jalur) + review | ±140 mnt + ±40 mnt | ±70 jam |
| QA orchestrator | ±20–40 mnt | ±25 jam (sebagian bersamaan dengan build) |
| Fase 0B | — | ±1–2 hari kerja orchestrator |

Ini perkiraan kasar dari proyek sebelumnya, bukan janji; modul kursus ini lebih padat aset nyata. Tahap verifikasi dan review menambah ±40% dan ±30% biaya, dan bisa dimatikan dengan `verify: false` atau `review: false` bila kuota sempit, dengan risiko mutu yang ditanggung QA orchestrator.

## 6. Keputusan yang menunggu user

1. **Smoke test dan lab training live.** "Jangan dijalankan trainingnya" ditafsirkan: tidak ada training sungguhan, tetapi (a) uji ≤ 60 detik pada model mainan untuk membuktikan kode training berjalan, dan (b) lab yang melatih model mainan beberapa detik di browser pembaca, tetap dipakai. Bila keduanya juga tidak boleh, ubah `CURRICULUM.md` §5; 17 lab berlabel `training live` lalu memakai rekaman run acuan.
2. **Cakupan 47 modul.** Bila terlalu besar, kandidat pertama untuk ditunda: M37 (world model & VLA), M21 (arsitektur alternatif), M35 (audio; sudah ada kursus AI Voice). Cara termudah menunda: jangan jalankan modul itu, yaitu pakai `args.codes` tanpa kodenya; rencana tidak perlu diubah dan tautan ke modul itu tetap berstatus tertunda. Menghapus modul dari kurikulum berarti menomori ulang semua modul sesudahnya (nama berkas, blok JSON, dan rujukan `MNN` di spesifikasi lain) secara manual; bila mau, lakukan sebelum riset pertama.
3. **Model untuk swarm.** Skrip mengikuti model sesi. Untuk memaksa model tertentu: `args.model`. Prompt ditulis lengkap supaya model yang lebih kecil pun punya petunjuk eksplisit, tetapi tahap verifikasi dan review paling berharga justru saat model pelaksananya lebih lemah.

## 7. Batas pengetahuan rencana ini

- Lanskap model dan toolchain di spesifikasi berasal dari empat catatan pramuka bertanggal 24 Des 2026. Dua di antaranya (S3, S4) tidak selesai; bagian yang kosong dialihkan menjadi deliverable riset M00, M01, M15, M40, M43.
- Nama model, harga, dan skor di spesifikasi adalah **petunjuk**. Agent riset wajib membuka sumber primer pada tanggal risetnya.
- Skrip workflow diuji dengan agent tiruan (217 pemeriksaan: batas jalur, urutan tahap, ulang, penghentian, status terblokir). Belum pernah dijalankan dengan agent sungguhan; run pertama sebaiknya satu gelombang kecil dengan `lanes: 2` untuk melihat perilakunya.
