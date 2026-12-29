# capstone/ — tiga proyek akhir kursus

Pemilik: **M46 LLMOps, Produk, Karier Riset & Capstone** (`modules/m46-llmops-capstone/`, bagian `#s-capstone`).
Ditulis builder M46, 26 Des 2026, dari rancangan `research/R46-llmops-capstone.md` §11.3. Perencana interaktif:
`lab-perencana-capstone` di halaman M46 (rencana tersimpan di browser, bisa diekspor ke Markdown).

Pilih **satu** dari tiga capstone. Ketiganya bisa diselesaikan di laptop tanpa GPU (jalur CPU). Jalur GPU
memperbesar model atau mempercepat eksperimen, tetapi tidak menjadi syarat.

| | Capstone | Inti pekerjaan | Jalur CPU | Jalur GPU |
|---|---|---|---|---|
| A | GPT mini Bahasa Indonesia | tokenizer → model → training → evaluasi → kuantisasi → server | ±2,4 jam training (1,87 juta parameter, 40 juta token) | GPT-2 small 124M, 2,5 miliar token: ±1,3 jam di 1×H100 |
| B | Asisten RAG + agent | retrieval, tool, guardrail, evaluasi + gerbang regresi, observability, gateway, rilis | ±27,5 menit per run eval 200 soal (llama.cpp + Qwen3-0.6B Q4_0) | mesin inferensi seperti vLLM atau API |
| C | Riset interpretability | pertanyaan sempit, baseline adil, ablation, statistik, laporan bergaya paper | cukup (stories260K, GPT-2 small + SAE publik) | melatih SAE sendiri: ±8,5 menit di 1×A100 (estimasi) |

> **Catatan kebijakan kode kursus.** Kursus ini menulis dan menjelaskan kode training, tetapi agent pembuat kursus
> tidak menjalankan training sungguhan (CURRICULUM §5). Angka waktu di bawah adalah **estimasi** dari rumus dan
> pengukuran throughput singkat; kamulah yang menjalankan training saat mengerjakan capstone.

---

## Rubrik (berlaku untuk ketiga capstone)

Rubrik di bawah adalah **rancangan kursus**, bukan standar eksternal. Setiap kriteria dinilai pada skala 1–4:

| Level | Arti |
|---|---|
| 1 | belum ada bukti |
| 2 | ada, tetapi tanpa angka atau tanpa interval |
| 3 | lengkap dengan angka dan interval kepercayaan |
| 4 | level 3 + analisis kegagalan + reproduksi dengan satu perintah |

**Nilai = Σ bobot × (level / 4).** Contoh: kriteria berbobot 20 di level 3 menyumbang 20 × 3/4 = 15 poin.

**Untuk semua capstone:** catat tanggal, versi paket, dan ID model; simpan keluaran mentah setiap run;
isi bagian "batasan" dan "yang tidak berhasil"; jangan mengklaim lebih dari yang diukur.

---

## Capstone A — GPT mini Bahasa Indonesia, dari tokenizer sampai server

**Tahapan**

1. **A1 Data.** Ambil subset FineWeb-2 `ind_Latn` (ODC-By; seluruhnya ±60,26 miliar kata, R15) lewat streaming
   `datasets`. Dedup dan filter dengan `data.py` (M15). Tulis datasheet singkat dan catat lisensinya.
2. **A2 Tokenizer.** Latih BPE dengan `tokenizer.py` (M06): vocab 8.192 (CPU) atau 32.768 (GPU). Bandingkan
   jumlah token per kata dengan `o200k_base`.
3. **A3 Model.** `model.py` (M13) preset bergaya Llama: `rope.py` (M11), `blocks.py` (M12).
4. **A4 Training.** `train.py` (M13). Simpan kurva loss train dan validasi.
5. **A5 Evaluasi.** `eval.py` (M40): perplexity + 50–200 soal pilihan ganda Bahasa Indonesia buatan sendiri,
   interval Wilson, pembanding n-gram.
6. **A6 Generasi dan kuantisasi.** `generate.py` (M26) dan kuantisasi int8 `quantize.py` (M38). Bandingkan fp32 vs
   int8 dengan gerbang tiga hasil (`tests/test_eval_gate.py`).
7. **A7 Serving.** `serve.py` (M39) di belakang `gateway_mini.py` (M46), dengan jejak per permintaan (`jejak_contoh.py`).

Opsional: SFT dengan `sft.py` + `chat_template.py` (M22), LoRA `lora.py` (M23), `train_ddp.py` (M16) untuk multi-GPU.

**Bukti selesai:** grafik loss, tabel evaluasi ber-CI, 10 sampel teks lengkap dengan seed, endpoint streaming yang
berjalan, laporan 2–4 halaman.

**Kebutuhan compute** (jam = 6·N·D / F, F = FLOP/detik efektif; rumus M16):

| Jalur | N parameter | D token | F efektif | Estimasi |
|---|---|---|---|---|
| CPU (mesin kursus, 4 thread, fp32) | 1.874.688 | 40 juta | 52,7 GFLOP/s (terukur, 4.686 token/dtk) | ±2,37 jam |
| CPU, model lebih besar | 6.901.760 | 30 juta | 69,9 GFLOP/s (terukur, 1.688 token/dtk) | ±4,94 jam |
| GPU 1×H100 SXM (MFU 40%) | 124.439.808 | 2,5 miliar | 989 TFLOPS × 0,40 | ±1,31 jam, $5,62–6,28 (H100 $4,29–4,79/jam, 24 Des 2026) |
| GPU 1×A100 (MFU 40%) | 124.439.808 | 2,5 miliar | 312 TFLOPS × 0,40 | ±4,15 jam |

Throughput CPU diukur dengan Transformer `torch.nn` berbobot acak (smoke 6 langkah, torch 2.16.0+cpu); `llm_mini`
sungguhan bisa berbeda (RoPE, SwiGLU, pemuatan data), jadi anggap ini orde besaran.
Pembanding publik bertanggal: llm.c melatih GPT-2 124M ±90 menit di 8×A100 seharga ±$20 (2024-05-28);
"time to GPT-2" nanochat 1,65 jam di 8×H100 (Mar 2026, ±$48).

**Rubrik A (100):** kebenaran pipeline 25 · evaluasi & statistik 20 · reproduksibilitas (seed, konfigurasi,
satu perintah) 15 · laporan compute & efisiensi 10 · serving & operasi 15 · laporan & kejujuran (batasan, hasil negatif) 15.

---

## Capstone B — Asisten RAG + agent dengan evaluasi dan pengaman

**Tahapan**

1. **B1 Spesifikasi + 200 soal uji berlabel** (jawaban acuan + sumber), termasuk ±20 pertanyaan yang tidak terjawab
   dari korpus (uji abstain, M30) dan dokumen beracun buatan sendiri untuk uji prompt injection (M43, sudut
   pertahanan). Korpus: aset fiktif "Kota Arunika" atau dokumen sendiri berlisensi jelas. **Perhatian:** korpus
   Arunika M28 (`korpus-mini-id`) dan M29 (`rag-praterhitung`) tidak sinkron (contoh: alamat dan jam buka
   perpustakaan berbeda). Pilih satu dan sebutkan di laporan.
2. **B2 Retrieval.** `retrieval.py` (M28) + `rag.py` (M29): chunking, embedding granite-embedding-97m di CPU,
   hibrida dengan BM25.
3. **B3 Tool + agent.** `tools.py` (M31), `agent.py` (M32) dengan batas langkah, `harness.py` (M33) opsional,
   `context_budget.py` (M27).
4. **B4 Guardrail.** `guardrail.py` (M43) di masukan dan keluaran; sitasi wajib.
5. **B5 Evaluasi.** `eval.py` (M40) + gerbang tiga hasil di CI (`tests/test_eval_gate.py` sebagai pola),
   kalibrasi `calibration.py` (M30); juri model dikalibrasi terhadap label manusia bila dipakai.
6. **B6 Observability.** Jejak OTel GenAI per permintaan (pola `jejak_contoh.py`), biaya dengan `cost.py` (M45),
   laporan mingguan.
7. **B7 Rilis.** Gateway (routing hemat/kuat, fallback; pola `gateway_mini.py`), versi prompt, kanari simulasi,
   uji rollback, `serve.py` (M39).

**Bukti selesai:** laporan evaluasi ber-CI (sebelum/sesudah setiap perubahan), 3 jejak contoh, biaya per 1.000
permintaan, ekspor `lab-kesiapan-produksi` dengan semua butir penghambat (★) dicentang, catatan insiden simulasi
(penyedia mati, dokumen beracun).

**Kebutuhan compute**

- **Jalur CPU:** llama.cpp `llama-server` + Qwen3-0.6B Q4_0. Ukuran R39 (24 Des 2026, mesin dibebani proses lain):
  TTFT 4,09 dtk untuk prompt 794 token, TPOT 27,7 ms. Per soal 4,09 + 150 × 0,0277 = ±8,25 dtk, jadi ±27,5 menit per
  run 200 soal (±55 menit untuk dasar + kandidat). Saat mesin sepi M39 mengukur TTFT 3,08 dtk, jadi anggap ±24–28 menit.
- **Jalur GPU/API:** mesin inferensi seperti vLLM dengan model terbuka lebih besar, atau API. Contoh API:
  200 soal × (1.000 token masuk, 200 keluar) ≈ $0,04 per run dengan Haiku 5.5 atau $1,60 dengan Opus 5.6
  (harga daftar 24 Des 2026).

**Rubrik B (100):** mutu jawaban & evaluasi 25 · keselamatan & guardrail 20 · observability & biaya 15 ·
rilis & keandalan (gateway, rollback) 15 · desain & kode 10 · laporan 15.

---

## Capstone C — Riset interpretability pada model kecil, laporan bergaya paper

**Contoh pertanyaan** (pilih satu, atau buat sendiri yang sama sempitnya):

1. Apakah stories260K punya induction head, dan seberapa besar efek ablasinya pada menyalin nama tokoh?
2. Fitur SAE publik GPT-2 small lapis 8 (`jbloom/GPT2-Small-SAEs-Reformatted`, MIT; R42) mana yang mewakili
   "nama orang", dan apakah steering dengan fitur itu mengubah keluaran lebih dari arah acak?
3. Pada model mini Bahasa Mini yang kamu latih sendiri, kapan aturan T6 (penjumlahan) dipelajari dibanding fakta
   dunia T5?

**Tahapan**

1. **C1** Pertanyaan + hipotesis + prediksi yang bisa dibantah, ditulis **sebelum** eksperimen.
2. **C2** Baseline adil: probe linear, ablasi acak, arah steering acak.
3. **C3** Eksperimen dengan `hooks.py` (M41) dan `sae.py` (M42) atau SAE publik. TransformerLens/SAELens dipasang di
   venv terpisah (FACTS §2: TransformerLens 4.5.0 meminta transformers < 5.24).
4. **C4** Kontrol dan ablation satu faktor setiap kali.
5. **C5** Statistik: bootstrap CI atas himpunan prompt (`eval.py`), beberapa seed.
6. **C6** Laporan 4–8 halaman bergaya paper: abstrak, metode, hasil, batasan, hasil negatif, compute, lisensi
   (subset NeurIPS Paper Checklist).
7. **C7** Rilis kode yang mereproduksi semua angka dengan satu perintah.

**Kebutuhan compute:** jalur CPU cukup (stories260K berjalan di browser dan Python; GPT-2 small + SAE publik diuji
ujung ke ujung di CPU oleh riset M42). Jalur GPU: melatih SAE sendiri pada GPT-2 small, 10⁸ token, d 768,
24.576 latent ≈ 6 · (2 · 768 · 24.576) · 10⁸ + 2 · 124.439.808 · 10⁸ ≈ 4,75·10¹⁶ FLOP → ±8,5 menit di 1×A100 pada
MFU 30%, belum termasuk I/O (estimasi).

**Rubrik C (100):** pertanyaan & hipotesis 15 · metode & baseline 20 · kontrol & ablation 15 ·
statistik & reproduksibilitas 20 · penulisan & hasil negatif 20 · etika & lisensi 10.

---

## Peta berkas `llm_mini` per capstone

| Capstone | Berkas (modul pemilik) |
|---|---|
| A | `tokenizer.py` (M06), `data.py` (M15), `model.py` + `train.py` + `sample.py` (M13), `rope.py` (M11), `blocks.py` (M12), `generate.py` (M26), `eval.py` (M40), `quantize.py` (M38), `serve.py` (M39); opsional `sft.py` + `chat_template.py` (M22), `lora.py` (M23), `train_ddp.py` (M16) |
| B | `retrieval.py` (M28), `rag.py` (M29), `tools.py` (M31), `agent.py` (M32), `harness.py` (M33), `context_budget.py` (M27), `guardrail.py` (M43), `eval.py` (M40), `calibration.py` (M30), `cost.py` (M45), `serve.py` (M39) |
| C | `model.py` (M13), `hooks.py` (M41), `sae.py` (M42), `eval.py` (M40); aset `stories260k`; venv terpisah untuk TransformerLens/SAELens |

`cost.py` (M45) membaca tabel harga bertanggal dari aset `assets/models/harga-snapshot.js` (`muat_tabel`, `biaya_permintaan`); angka contoh biaya di M46 `#s-kontrol-biaya` identik dengan kalkulator itu.

## Gerbang evaluasi

`tests/test_eval_gate.py` berisi gerbang tiga hasil (LOLOS / RAGU / GAGAL) dengan interval kepercayaan berpasangan,
diuji pada n-gram Bahasa Mini. Pakai pola yang sama untuk setiap perubahan prompt, model, indeks, atau kode di
capstone-mu: jalankan dasar dan kandidat pada soal yang sama, simpan skor per soal, lalu panggil `gate3(kandidat, dasar)`.

```bash
cd project
python -m pytest -q tests/test_eval_gate.py
```
